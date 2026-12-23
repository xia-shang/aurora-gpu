"""Independent model for the A3.4b opt-in 64-GPR physical RF and wave64 slice.

This module is intentionally independent of ``sw/aurora_asm/emu.py``.  It
models the bounded profile contract implemented by ``SIMTCore``/``RegisterFile``:

* configuration validation/negative-profile matrix for 32/64 GPRs and
  32/64 lanes, banked RF, operand collector and the incompatible classic paths;
* the deterministic ``addr % banks`` role arbiter and operand collector
  scheduling/statistics for 64 GPRs x 64 lanes;
* per-lane physical storage of R0..R63 (R0 hardwired zero), bank-port ordered
  multi-register writes, and a small wave64 interpreter for the AISA v1 subset
  used by the directed kernel plus the bounded AISA v2-L scalar/vector subset
  (IADD/ISUB/IMUL/MOV.S32 and VMOV/VADD/VSUB/VAND/VOR/VXOR on V0..V15).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "sw") not in sys.path:
    sys.path.insert(0, str(ROOT / "sw"))

from aurora_asm import assembler, isa  # noqa: E402

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
VALID_BANKS = (1, 2, 4, 8)
VALID_ENTRIES = (0, 1, 2, 4)


def validate_profile(*, gprs: int = 32, lanes: int = 32,
                     rf_banks: int = 1, collector_entries: int = 0,
                     wave64: bool = False, use_mmu: bool = False,
                     scalar_export: bool = False, use_mma: bool = True,
                     schedulers: int = 1, warps_per_cu: int = 2) -> None:
    """Mirror ``AuroraConfig``'s A3.4b acceptance/rejection rules."""
    if gprs not in (32, 64, 128):
        raise ValueError("gprs must be 32, 64 or 128")
    if lanes not in (32, 64):
        raise ValueError("lanes must be 32 or 64")
    if rf_banks not in VALID_BANKS:
        raise ValueError("rf_banks must be 1, 2, 4 or 8")
    if collector_entries not in VALID_ENTRIES:
        raise ValueError("collector_entries must be 0, 1, 2 or 4")
    if schedulers not in (1, 2, 4):
        raise ValueError("schedulers must be 1, 2 or 4")
    if warps_per_cu < 1 or warps_per_cu % schedulers != 0 or \
            warps_per_cu < schedulers:
        raise ValueError("warps_per_cu must be a multiple of schedulers")
    if wave64 != (lanes == 64):
        raise ValueError("rfWave64 selects 64 lanes (and vice versa)")
    if gprs > 32 and rf_banks == 1:
        raise ValueError("64/128-GPR physical RF requires banked RF")
    if wave64 and (gprs not in (64, 128) or rf_banks == 1):
        raise ValueError("rfWave64 requires gprs=64/128 and banked RF")
    if gprs > 32 and use_mmu:
        raise ValueError("64/128-GPR/wave64 profile does not support useMmu")
    if wave64 and use_mma:
        raise ValueError("rfWave64 does not support useMMA (32-lane unit)")
    if gprs == 128 and use_mma:
        raise ValueError("128-GPR RF does not support useMMA (32-lane unit)")
    if collector_entries and rf_banks == 1:
        raise ValueError("collector entries require banked RF")
    if collector_entries and use_mmu:
        raise ValueError("collector does not support useMmu")
    if scalar_export and use_mmu:
        raise ValueError("scalarExport does not support useMmu")
    if scalar_export and (rf_banks != 1 or collector_entries != 0):
        raise ValueError("scalarExport does not support banked RF/collector")
    if scalar_export and schedulers != 1:
        raise ValueError("schedulers>1 does not support scalarExport")


def role_bank_grants(pending: list[tuple[int, bool]], banks: int):
    """Return (grants, conflict, conflict_cycles) for one collection cycle.

    ``pending`` entries are ``(addr, banked)`` in role order.  Banked roles map
    to ``addr % banks``; the lowest-numbered pending role on a bank is granted,
    non-banked roles complete immediately.
    """
    grants = [False] * len(pending)
    used = set()
    conflict = False
    for r, (addr, banked) in enumerate(pending):
        if not banked:
            grants[r] = True
            continue
        b = addr % banks
        if b in used:
            conflict = True
        else:
            used.add(b)
            grants[r] = True
    return grants, conflict


def collect_roles(needed: int, addr: list[int], uni: list[bool],
                  banks: int) -> dict:
    """Deterministic collector read schedule/statistics for one request."""
    pending = [(bool(needed & (1 << r)) and not uni[r] and addr[r] != 0)
               for r in range(len(addr))]
    roles_needed = [bool(needed & (1 << r)) for r in range(len(addr))]
    reads = uniform = conflicts = conflict_cycles = cycles = 0
    granted_counts = [0] * len(addr)
    while any(roles_needed):
        banked = [r and p for r, p in zip(roles_needed, pending)]
        grants, conflict = role_bank_grants(
            [(addr[r], banked[r]) for r in range(len(addr))], banks)
        any_grant = False
        for r in range(len(addr)):
            if not roles_needed[r] or not grants[r]:
                continue
            any_grant = True
            if banked[r]:
                reads += 1
                granted_counts[r] += 1
            else:
                uniform += 1
                granted_counts[r] += 1
            roles_needed[r] = False
            pending[r] = False
        if any_grant:
            cycles += 1
        if conflict:
            conflicts += sum(1 for r in range(len(addr))
                             if roles_needed[r] and banked[r])
            conflict_cycles += 1
        if not any_grant and any(roles_needed):
            raise RuntimeError("collector made no progress")
    return {
        "reads": reads, "uniform": uniform, "conflicts": conflicts,
        "conflict_cycles": conflict_cycles, "collect_cycles": cycles,
        "granted": granted_counts,
    }


class WaveRF:
    """Physical 64-lane x 64-GPR banked register file model."""

    def __init__(self, lanes: int = 64, gprs: int = 64, banks: int = 2,
                 warps: int = 1, uniform_regs: int = 16):
        validate_profile(gprs=gprs, lanes=lanes, rf_banks=banks,
                         wave64=(lanes == 64),
                         use_mma=not (lanes == 64 or gprs == 128))
        self.lanes = lanes
        self.gprs = gprs
        self.banks = banks
        self.warps = warps
        self.uniform_regs = uniform_regs
        self.regs = [[[0] * gprs for _ in range(lanes)]
                     for _ in range(warps)]
        self.uregs = [[0] * uniform_regs for _ in range(warps)]
        self.high_reads = 0
        self.high_writes = 0
        self.banked_writes = 0
        self.collector = RfWaveCollectorModel(banks=banks, entries=2,
                                              gprs=gprs, lanes=lanes)

    def read(self, lane: int, addr: int, uniform: bool = False,
             warp: int = 0) -> int:
        if uniform:
            if addr >= self.uniform_regs:
                raise ValueError("uniform register out of range")
            return 0 if addr == 0 else self.uregs[warp][addr]
        if addr >= self.gprs:
            raise ValueError(f"GPR R{addr} out of range")
        if addr == 0:
            return 0
        if addr >= 32:
            self.high_reads += 1
        return self.regs[warp][lane][addr]

    def write(self, lane: int, addr: int, value: int,
              uniform: bool = False, warp: int = 0) -> None:
        value &= MASK32
        if uniform:
            if addr >= self.uniform_regs:
                raise ValueError("uniform register out of range")
            if addr != 0:
                self.uregs[warp][addr] = value
            return
        if addr >= self.gprs:
            raise ValueError(f"GPR R{addr} out of range")
        if addr == 0:
            return
        self.regs[warp][lane][addr] = value
        if addr >= 32:
            self.high_writes += 1

    def write_pair(self, lane: int, base: int, value: int,
                   warp: int = 0) -> int:
        if base & 1 or base + 1 >= self.gprs:
            raise ValueError("unaligned/out-of-range GPR pair")
        value &= MASK64
        self.write(lane, base, value & MASK32, warp=warp)
        self.write(lane, base + 1, (value >> 32) & MASK32, warp=warp)
        if self.banks > 1:
            self.banked_writes += 1
            return 1
        return 2

    def write_group(self, lane: int, base: int, words: Iterable[int],
                    warp: int = 0) -> int:
        words = [w & MASK32 for w in words]
        if base & 3 or base + 3 >= self.gprs:
            raise ValueError("unaligned/out-of-range vector register group")
        pending = {base + k: words[k] for k in range(4)}
        cycles = 0
        while pending:
            used = set()
            for idx in sorted(pending):
                b = idx % self.banks
                if b not in used:
                    used.add(b)
                    self.write(lane, idx, pending[idx], warp=warp)
                    del pending[idx]
            cycles += 1
            self.banked_writes += len(used)
        return cycles


class RfWaveCollectorModel:
    """Bounded queue/collector model matching ``RfWaveCollectorUnit``."""

    def __init__(self, banks: int = 2, entries: int = 2,
                 gprs: int = 64, lanes: int = 64):
        validate_profile(gprs=gprs, lanes=lanes, rf_banks=banks,
                         collector_entries=entries,
                         wave64=(lanes == 64),
                         use_mma=not (lanes == 64 or gprs == 128))
        self.banks = banks
        self.entries = entries
        self.gprs = gprs
        self.lanes = lanes
        self.regs = [[0] * gprs for _ in range(lanes)]
        self.uregs = [0] * 16
        self.queue: list[dict] = []
        self.high_reads = 0
        self.high_writes = 0

    def write(self, lane: int, addr: int, value: int,
              uniform: bool = False) -> None:
        value &= MASK32
        if uniform:
            if addr != 0:
                self.uregs[addr & 15] = value
            return
        if addr == 0 or addr >= self.gprs:
            return
        self.regs[lane][addr] = value
        if addr >= 32:
            self.high_writes += 1

    def read(self, lane: int, addr: int, uniform: bool) -> int:
        if uniform:
            return self.uregs[addr & 15]
        if addr == 0:
            return 0
        if addr >= self.gprs:
            raise ValueError(f"GPR R{addr} out of range")
        return self.regs[lane][addr]

    def can_accept(self) -> bool:
        return len(self.queue) < self.entries

    def submit(self, warp: int, lane: int, needed: int, addr: list[int],
               uni: list[bool]) -> bool:
        if not self.can_accept():
            return False
        self.queue.append({
            "warp": warp, "lane": lane, "needed": needed,
            "addr": list(addr), "uni": list(uni), "pending": needed,
            "cap": [0] * len(addr), "ready": False, "cycles": 0,
            "conflicts": 0, "reads": 0, "uniform": 0,
        })
        return True

    def step(self):
        """Service the lowest-index pending entry one collection cycle."""
        for e in self.queue:
            if e["ready"] or e["pending"] == 0:
                continue
            banked = []
            for r in range(len(e["addr"])):
                need = bool(e["pending"] & (1 << r))
                banked.append(need and not e["uni"][r] and e["addr"][r] != 0)
            grants, conflict = role_bank_grants(
                [(e["addr"][r], banked[r]) for r in range(len(e["addr"]))],
                self.banks)
            for r in range(len(e["addr"])):
                if bool(e["pending"] & (1 << r)) and grants[r]:
                    e["cap"][r] = self.read(e["lane"], e["addr"][r],
                                            e["uni"][r])
                    e["pending"] &= ~(1 << r)
                    if banked[r]:
                        e["reads"] += 1
                        if e["addr"][r] >= 32:
                            self.high_reads += 1
                    else:
                        e["uniform"] += 1
            e["cycles"] += 1
            if conflict:
                lost = sum(1 for r in range(len(e["addr"]))
                           if (e["pending"] & (1 << r)) and banked[r])
                e["conflicts"] += lost
            if e["pending"] == 0:
                e["ready"] = True
            return e
        return None

    def pop(self):
        if not self.queue or not self.queue[0]["ready"]:
            return None
        return self.queue.pop(0)


# ---------------------------------------------------------------------------
# Wave64 interpreter (independent of sw/aurora_asm/emu.py)
# ---------------------------------------------------------------------------


class WaveFault(RuntimeError):
    def __init__(self, code: int, message: str, pc: int = 0):
        super().__init__(message)
        self.code = code
        self.message = message
        self.pc = pc


@dataclasses.dataclass
class WaveWarp:
    warp_id: int
    lane_base: int
    nlanes: int
    active: int
    predicates: list[int]
    pc: int = 0
    done: bool = False
    waiting: bool = False
    resume_pc: int = 0
    exited: int = 0


class Wave64Executor:
    """Bounded independent wave64 executor for the A3.4b differential."""

    def __init__(self, words: list[int], memory: bytearray, *,
                 block: int = 64, grid: tuple[int, int, int] = (1, 1, 1),
                 gprs: int = 64, lanes: int = 64, banks: int = 2,
                 entry: int = 0, max_steps: int = 500000,
                 uniform_regs: int = 16):
        if lanes != 64 or gprs not in (64, 128):
            raise ValueError("Wave64Executor models 64/128 GPR x 64 lanes")
        if uniform_regs not in (16, 64, 128):
            raise ValueError("uniform_regs must be 16, 64 or 128")
        if block < 1 or block > 128:
            raise ValueError("block must be 1..128")
        self.words = list(words)
        self.code_bytes = len(self.words) * 8
        self.memory = memory
        self.block = (block, 1, 1)
        self.grid = grid
        self.gprs = gprs
        self.lanes = lanes
        self.uniform_regs = uniform_regs
        self.banks = banks
        self.entry = entry
        self.max_steps = max_steps
        self.cycles = 0
        self.instructions = 0
        self.fault: WaveFault | None = None
        nthreads = block
        nwarps = (nthreads + lanes - 1) // lanes
        self.rf = WaveRF(lanes=lanes, gprs=gprs, banks=banks,
                         warps=max(1, nwarps), uniform_regs=uniform_regs)
        self.warps: list[WaveWarp] = []
        for w in range(nwarps):
            lane_base = w * lanes
            nlanes = min(lanes, nthreads - lane_base)
            mask = (1 << nlanes) - 1 if nlanes > 0 else 0
            # All predicate bits start true (only active lanes matter).
            preds = [0xFF for _ in range(lanes)]
            self.warps.append(WaveWarp(w, lane_base, nlanes, mask, preds,
                                       pc=entry,
                                       done=(mask == 0)))
        # R0 hardwired zero, all other regs zero.
        for warp in range(max(1, nwarps)):
            for lane in range(lanes):
                for reg in range(gprs):
                    self.rf.regs[warp][lane][reg] = 0

    # -- helpers ----------------------------------------------------------
    def _warp_lane_mask(self, mask: int) -> list[int]:
        lanes = []
        while mask:
            lsb = mask & -mask
            lanes.append(lsb.bit_length() - 1)
            mask ^= lsb
        return lanes

    def _exec_mask(self, w: WaveWarp, pe: bool, pi: bool, pred: int,
                   pred_writer: bool = False) -> int:
        if not pe or pred_writer:
            return w.active
        pbit = 1 << pred
        out = 0
        for lane in self._warp_lane_mask(w.active):
            if bool(w.predicates[lane] & pbit) ^ pi:
                out |= 1 << lane
        return out

    def _read(self, w: WaveWarp, lane: int, addr: int,
              uniform: bool = False) -> int:
        if uniform:
            if addr >= self.uniform_regs:
                raise WaveFault(1, f"UR{addr} out of range", w.pc)
            if addr == 0:
                return 0
            return self.rf.uregs[w.warp_id][addr]
        if addr >= self.gprs:
            raise WaveFault(1, f"R{addr} out of range", w.pc)
        if addr == 0:
            return 0
        if addr >= 32:
            self.rf.high_reads += 1
        return self.rf.regs[w.warp_id][lane][addr]

    def _write(self, w: WaveWarp, lane: int, addr: int, value: int,
               uniform: bool = False) -> None:
        value &= MASK32
        if uniform:
            if addr >= self.uniform_regs:
                raise WaveFault(1, f"UR{addr} out of range", w.pc)
            if addr != 0:
                self.rf.uregs[w.warp_id][addr] = value
            return
        if addr >= self.gprs:
            raise WaveFault(1, f"R{addr} out of range", w.pc)
        if addr == 0:
            return
        self.rf.regs[w.warp_id][lane][addr] = value
        if addr >= 32:
            self.rf.high_writes += 1

    def _read_pair(self, w: WaveWarp, lane: int, base: int,
                   uniform: bool = False) -> int:
        if base & 1:
            raise WaveFault(1, f"unaligned register pair R{base}", w.pc)
        if uniform:
            if base + 1 >= self.uniform_regs:
                raise WaveFault(1, f"UR pair R{base} out of range", w.pc)
        elif base + 1 >= self.gprs:
            raise WaveFault(1, f"R pair R{base} out of range", w.pc)
        lo = self._read(w, lane, base, uniform)
        hi = self._read(w, lane, base + 1, uniform)
        return (lo | (hi << 32)) & MASK64

    def _write_pair(self, w: WaveWarp, lane: int, base: int, value: int,
                    uniform: bool = False) -> None:
        if base & 1:
            raise WaveFault(1, f"unaligned register pair R{base}", w.pc)
        value &= MASK64
        self._write(w, lane, base, value & MASK32, uniform)
        self._write(w, lane, base + 1, (value >> 32) & MASK32, uniform)
        if self.banks > 1:
            self.rf.banked_writes += 1

    def _special(self, w: WaveWarp, lane: int, sr: int) -> int:
        tid = w.lane_base + lane
        bx, by, bz = self.block
        gx, gy, gz = self.grid
        if sr == 0:
            return lane & 63
        if sr == 1:
            return w.warp_id
        if sr == 2:
            return tid % bx
        if sr == 3:
            return (tid // bx) % by
        if sr == 4:
            return tid // (bx * by)
        if sr == 8:
            return bx
        if sr == 9:
            return by
        if sr == 10:
            return bz
        if sr == 11:
            return gx
        if sr == 12:
            return gy
        if sr == 13:
            return gz
        if sr == 24:
            return w.active & MASK32
        return 0

    def _fetch(self, w: WaveWarp):
        pc = w.pc
        if pc < 0 or pc + 8 > self.code_bytes or (pc & 7):
            raise WaveFault(1, f"bad instruction PC 0x{pc:x}", pc)
        word = self.words[pc // 8]
        if isa.is_long_word(word):
            if pc & 15:
                raise WaveFault(1, f"misaligned v2-L PC 0x{pc:x}", pc)
            if pc + 16 > self.code_bytes:
                raise WaveFault(1, "truncated v2-L instruction", pc)
            hi = self.words[pc // 8 + 1]
            try:
                inst = isa.decode_long(word, hi)
            except ValueError as exc:
                raise WaveFault(1, str(exc), pc) from exc
            return inst
        try:
            inst = isa.decode(word)
        except ValueError as exc:
            raise WaveFault(1, str(exc), pc) from exc
        return inst

    # -- v2-L -------------------------------------------------------------
    def _exec_long(self, w: WaveWarp, inst: isa.LongInstruction,
                   mask: int) -> None:
        if inst.round or inst.cacheop or inst.aux or inst.absneg:
            raise WaveFault(1, "reserved v2-L field is non-zero", w.pc)
        if inst.vcls != isa.V2L_CLASS_UNIFORM:
            for name, idx in (("rd", inst.rd), ("ra", inst.ra),
                              ("rb", inst.rb), ("rc", inst.rc)):
                if idx >= self.gprs:
                    raise WaveFault(1, f"v2-L {name} R{idx} out of range", w.pc)
        if inst.vcls == isa.V2L_CLASS_ALU:
            if inst.scope or inst.flags or inst.typ != 0 or inst.rc != 0:
                raise WaveFault(1, "bad v2-L ALU fields", w.pc)
            if inst.vop == 3:  # MOV.S32 immediate
                if inst.ra or inst.rb or inst.rc:
                    raise WaveFault(1, "reserved MOV.S32 fields", w.pc)
                for lane in self._warp_lane_mask(mask):
                    self._write(w, lane, inst.rd, inst.imm32)
                return
            if inst.vop not in (0, 1, 2):
                raise WaveFault(1, f"unsupported v2-L ALU op {inst.vop}", w.pc)
            for lane in self._warp_lane_mask(mask):
                a = self._read(w, lane, inst.ra)
                b = self._read(w, lane, inst.rb)
                if inst.vop == 0:
                    val = (a + b) & MASK32
                elif inst.vop == 1:
                    val = (a - b) & MASK32
                else:
                    val = (a * b) & MASK32
                self._write(w, lane, inst.rd, val)
            return
        if inst.vcls == isa.V2L_CLASS_VECTOR:
            if inst.scope or inst.flags or inst.rc != 0:
                raise WaveFault(1, "bad v2-L vector fields", w.pc)
            if inst.vop > 5:
                raise WaveFault(1, f"unsupported v2-L vector op {inst.vop}",
                                w.pc)
            for name, idx in (("rd", inst.rd), ("ra", inst.ra),
                              ("rb", inst.rb)):
                if idx & 3 or idx > self.gprs - 4:
                    raise WaveFault(1, f"unaligned vector base {name}", w.pc)
            if inst.vop in (1, 2):
                if inst.typ != 0:
                    raise WaveFault(1, "bad S32x4 vector type", w.pc)
            elif inst.typ != isa.TYP_128:
                raise WaveFault(1, "bad 128-bit vector type", w.pc)
            for lane in self._warp_lane_mask(mask):
                a = [self._read(w, lane, inst.ra + k) for k in range(4)]
                b = [self._read(w, lane, inst.rb + k) for k in range(4)]
                out = []
                for k in range(4):
                    if inst.vop == 0:
                        val = a[k]
                    elif inst.vop == 1:
                        val = (a[k] + b[k]) & MASK32
                    elif inst.vop == 2:
                        val = (a[k] - b[k]) & MASK32
                    elif inst.vop == 3:
                        val = a[k] & b[k]
                    elif inst.vop == 4:
                        val = a[k] | b[k]
                    else:
                        val = a[k] ^ b[k]
                    out.append(val)
                for k in range(4):
                    self._write(w, lane, inst.rd + k, out[k])
                if self.banks > 1:
                    self.rf.banked_writes += 1
            return
        if inst.vcls == isa.V2L_CLASS_MEM:
            if inst.typ != isa.TYP_128:
                raise WaveFault(1, "v2-L memory requires .128", w.pc)
            if inst.scope > 2:
                raise WaveFault(1, "v2-L memory scope invalid", w.pc)
            if inst.ra & 1 or inst.ra > self.gprs - 2:
                raise WaveFault(1, "v2-L memory base pair invalid", w.pc)
            if inst.rc or inst.round or inst.cacheop or inst.aux or inst.absneg:
                raise WaveFault(1, "reserved v2-L memory field", w.pc)
            if inst.vop not in (0, 1):
                raise WaveFault(1, "unsupported v2-L memory op", w.pc)
            if inst.vop == 0:
                if inst.rb or inst.flags not in (isa.ORDER_RELAXED, isa.ORDER_ACQ):
                    raise WaveFault(1, "bad VLD.128 fields", w.pc)
                base_reg = inst.rd
            else:
                if inst.rd or inst.flags not in (isa.ORDER_RELAXED, isa.ORDER_REL):
                    raise WaveFault(1, "bad VST.128 fields", w.pc)
                base_reg = inst.rb
            if base_reg & 3 or base_reg > self.gprs - 4:
                raise WaveFault(1, "unaligned v2-L vector base", w.pc)
            for lane in self._warp_lane_mask(mask):
                off = (self._read_pair(w, lane, inst.ra) +
                       isa.sign_extend(inst.imm32, 32)) & MASK64
                if off % 16 or off + 16 > len(self.memory):
                    raise WaveFault(3 if off + 16 > len(self.memory) else 2,
                                    f"v2-L memory out of range/misaligned 0x{off:x}",
                                    w.pc)
                if inst.vop == 0:
                    raw = int.from_bytes(self.memory[off:off + 16], "little")
                    for k in range(4):
                        self._write(w, lane, inst.rd + k,
                                    (raw >> (32 * k)) & MASK32)
                else:
                    raw = 0
                    for k in range(4):
                        raw |= (self._read(w, lane, inst.rb + k) << (32 * k))
                    self.memory[off:off + 16] = raw.to_bytes(16, "little")
            return
        if inst.vcls == isa.V2L_CLASS_UNIFORM:
            if self.uniform_regs < 64:
                raise WaveFault(1, "v2-L UNIFORM requires 64+ uniform file", w.pc)
            if inst.pe or inst.pi or inst.pred or inst.scope or inst.flags \
                    or inst.typ != 0 or inst.round or inst.cacheop \
                    or inst.aux or inst.absneg:
                raise WaveFault(1, "reserved v2-L UNIFORM field", w.pc)
            if inst.vop > 9:
                raise WaveFault(1, "unsupported v2-L UNIFORM op", w.pc)
            if inst.rc != 0:
                raise WaveFault(1, "reserved UNIFORM rc", w.pc)
            for name, idx in (("rd", inst.rd), ("ra", inst.ra),
                              ("rb", inst.rb)):
                if idx >= self.uniform_regs:
                    raise WaveFault(1, f"UNIFORM {name} out of range", w.pc)
            if inst.vop == 0:
                if inst.ra or inst.rb:
                    raise WaveFault(1, "reserved UMOV field", w.pc)
                if inst.rd:
                    self.rf.uregs[w.warp_id][inst.rd] = inst.imm32 & MASK32
                return
            if inst.vop == 9:
                if inst.rb:
                    raise WaveFault(1, "reserved UCOPY field", w.pc)
                if inst.rd:
                    self.rf.uregs[w.warp_id][inst.rd] = self._read(
                        w, 0, inst.ra, uniform=True)
                return
            a = self._read(w, 0, inst.ra, uniform=True)
            b = self._read(w, 0, inst.rb, uniform=True)
            if inst.vop == 1: val = (a + b) & MASK32
            elif inst.vop == 2: val = (a - b) & MASK32
            elif inst.vop == 3: val = a & b
            elif inst.vop == 4: val = a | b
            elif inst.vop == 5: val = a ^ b
            elif inst.vop == 6: val = (a << (b & 31)) & MASK32
            elif inst.vop == 7: val = (a & MASK32) >> (b & 31)
            else: val = (isa.sign_extend(a, 32) >> (b & 31)) & MASK32
            if inst.rd:
                self.rf.uregs[w.warp_id][inst.rd] = val
            return
        raise WaveFault(1, f"unsupported v2-L class {inst.vcls}", w.pc)

    # -- v1 subset used by the wave64 kernel ------------------------------
    def _exec_v1(self, w: WaveWarp, inst: isa.Instruction,
                 mask: int, pred_writer: bool) -> None:
        cls = inst.cls
        if cls == isa.CLS_ALU:
            op = inst.op_base
            if op in (10, 11, 12, 13, 14, 15):
                for lane in self._warp_lane_mask(mask):
                    a = self._read(w, lane, inst.ra, inst.ra_uni)
                    if inst.imm_form:
                        b = inst.simm18 & MASK32
                    else:
                        b = self._read(w, lane, inst.rb, inst.rb_uni)
                    if op == 10:
                        res = (a & MASK32) == (b & MASK32)
                    elif op == 14:
                        res = (a & MASK32) != (b & MASK32)
                    else:
                        unsigned = bool(inst.typ & 1)
                        sa = a if unsigned else isa.sign_extend(a, 32)
                        sb = b if unsigned else isa.sign_extend(b, 32)
                        res = {11: sa < sb, 12: sa <= sb, 13: sa > sb,
                               15: sa >= sb}[op]
                    pbit = 1 << inst.rd
                    if res:
                        w.predicates[lane] |= pbit
                    else:
                        w.predicates[lane] &= ~pbit
                return
            if op in (25, 26, 27, 28):
                if inst.imm_form or inst.rd_uni:
                    raise WaveFault(1, "bad 64-bit ALU form", w.pc)
                if op == 25:
                    for lane in self._warp_lane_mask(mask):
                        a = self._read(w, lane, inst.ra, inst.ra_uni)
                        b = self._read(w, lane, inst.rb, inst.rb_uni)
                        c = self._read_pair(w, lane, inst.rc)
                        prod = (isa.sign_extend(a, 32) *
                                isa.sign_extend(b, 32) + c) & MASK64
                        self._write_pair(w, lane, inst.rd, prod)
                elif op in (26, 27):
                    for lane in self._warp_lane_mask(mask):
                        a = self._read_pair(w, lane, inst.ra, inst.ra_uni)
                        b = self._read_pair(w, lane, inst.rb, inst.rb_uni)
                        val = (a + b) if op == 26 else (a - b)
                        self._write_pair(w, lane, inst.rd, val)
                else:
                    raise WaveFault(1, "SETP.EQ64 unsupported in model", w.pc)
                return
            if op == 31:
                return
            for lane in self._warp_lane_mask(mask):
                a = self._read(w, lane, inst.ra, inst.ra_uni)
                if inst.imm_form:
                    b = inst.simm18 & MASK32
                else:
                    b = self._read(w, lane, inst.rb, inst.rb_uni)
                c = self._read(w, lane, inst.rc)
                shift = b & 31
                if op == 0:
                    val = a + b
                elif op == 1:
                    val = a - b
                elif op == 2:
                    val = a * b
                elif op == 3:
                    val = a * b + c
                elif op == 4:
                    val = a & b
                elif op == 5:
                    val = a | b
                elif op == 6:
                    val = a ^ b
                elif op == 7:
                    val = (a << shift) & MASK32
                elif op == 8:
                    val = (a & MASK32) >> shift
                elif op == 9:
                    val = (isa.sign_extend(a, 32) >> shift) & MASK32
                else:
                    raise WaveFault(1, f"unsupported ALU op {op}", w.pc)
                self._write(w, lane, inst.rd, val)
            return
        if cls == isa.CLS_MISC:
            op = inst.op_base
            if op == 0:  # MOV
                if inst.rd_uni:
                    raise WaveFault(1, "MOV with uniform dest", w.pc)
                for lane in self._warp_lane_mask(mask):
                    val = (inst.imm18 if inst.imm_form else
                           self._read(w, lane, inst.ra, inst.ra_uni))
                    self._write(w, lane, inst.rd, val)
                return
            if op == 1:  # S2R
                for lane in self._warp_lane_mask(mask):
                    self._write(w, lane, inst.rd,
                                self._special(w, lane, inst.imm18))
                return
            if op == 14:  # MOV.U
                val = (inst.imm18 if inst.imm_form else
                       self._read(w, 0, inst.ra, inst.ra_uni))
                self._write(w, 0, inst.rd, val, uniform=True)
                return
            raise WaveFault(1, f"unsupported MISC op {op}", w.pc)
        if cls == isa.CLS_CTRL:
            op = inst.op_base
            if op == 13:  # NOP
                return
            if op == 3:  # EXIT
                rem = w.active & ~mask
                w.exited |= mask
                w.active = rem
                if w.active == 0:
                    w.done = True
                return
            if op in (4, 5):  # BAR.SYNC / ARRIVE
                w.waiting = True
                w.resume_pc = w.pc
                return
            raise WaveFault(1, f"unsupported CTRL op {op}", w.pc)
        if cls == isa.CLS_MEM:
            op = inst.op_base
            if op in (0, 1, 2, 3):  # LDG/STG/LD/ST (32-bit in this slice)
                if inst.typ not in (isa.TYP_U32, isa.TYP_S32):
                    raise WaveFault(1, "model supports 32-bit global memory",
                                    w.pc)
                if inst.ra & 1 or inst.ra > self.gprs - 2:
                    raise WaveFault(1, "global base pair not aligned", w.pc)
                for lane in self._warp_lane_mask(mask):
                    base = self._read_pair(w, lane, inst.ra, inst.ra_uni)
                    addr = (base + inst.simm18) & MASK64
                    if addr + 4 > len(self.memory):
                        raise WaveFault(3, f"memory out of range 0x{addr:x}",
                                        w.pc)
                    if op in (0, 2):  # load
                        raw = int.from_bytes(
                            self.memory[addr:addr + 4], "little")
                        if inst.typ == isa.TYP_S32 and raw & 0x80000000:
                            raw |= 0xFFFFFFFF00000000
                        self._write(w, lane, inst.rd, raw & MASK32)
                    else:  # store
                        val = self._read(w, lane, inst.rb)
                        self.memory[addr:addr + 4] = val.to_bytes(4, "little")
                return
            raise WaveFault(1, f"unsupported MEM op {op}", w.pc)
        raise WaveFault(1, f"unsupported instruction class {cls}", w.pc)

    def _step_warp(self, w: WaveWarp) -> None:
        inst = self._fetch(w)
        if isinstance(inst, isa.LongInstruction):
            mask = self._exec_mask(w, inst.pe, inst.pi, inst.pred, False)
            w.pc += 16
            self._exec_long(w, inst, mask)
            return
        pred_writer = ((inst.cls == isa.CLS_ALU and
                        inst.op_base in (10, 11, 12, 13, 14, 15, 28)) or
                       (inst.cls == isa.CLS_FP and
                        inst.op_base in (14, 15, 16, 17, 18, 19, 28)) or
                       (inst.cls == isa.CLS_MISC and
                        inst.op_base in (3, 4, 5, 11)))
        mask = self._exec_mask(w, inst.pe, inst.pi, inst.pred, pred_writer)
        if inst.cls == isa.CLS_CTRL and inst.op_base != 0:
            w.pc += 8
        elif inst.cls == isa.CLS_CTRL:
            raise WaveFault(1, "branches unsupported in independent model",
                            w.pc)
        else:
            w.pc += 8
        self._exec_v1(w, inst, mask, pred_writer)

    def _release_barrier(self) -> None:
        live = [w for w in self.warps if not w.done]
        if live and all(w.waiting for w in live):
            for w in live:
                w.pc = w.resume_pc
                w.waiting = False

    def run(self) -> bytearray:
        try:
            while True:
                if all(w.done for w in self.warps):
                    break
                if self.cycles >= self.max_steps:
                    raise WaveFault(7, "max_steps exceeded")
                progressed = False
                for w in self.warps:
                    if w.done or w.waiting:
                        continue
                    self._step_warp(w)
                    self.cycles += 1
                    self.instructions += 1
                    self._release_barrier()
                    progressed = True
                if not progressed:
                    # All live warps waiting; release if possible else fault.
                    before = sum(1 for w in self.warps if w.waiting)
                    self._release_barrier()
                    if any(w.waiting and not w.done for w in self.warps):
                        raise WaveFault(5, "barrier deadlock")
                    if before == 0 and not all(w.done for w in self.warps):
                        raise WaveFault(7, "no progress")
        except WaveFault as exc:
            self.fault = exc
        return self.memory


def run_wave64(source_or_words, *, block: int = 64,
               memory_size: int = 0x10000, grid=(1, 1, 1)) -> Wave64Executor:
    words = (assembler.assemble_file(source_or_words, isa="v2").words
             if isinstance(source_or_words, (str, Path))
             else list(source_or_words))
    ex = Wave64Executor(words, bytearray(memory_size), block=block, grid=grid)
    ex.run()
    if ex.fault is not None:
        raise SystemExit(f"FAIL wave64 model: {ex.fault}")
    return ex
