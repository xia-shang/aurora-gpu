"""Independent models for the A3.4c scale-out completion slices.

Clean-room reference logic (no RTL/host dependency):
  * configuration validation matrix for 64/128-GPR banked RF, wave64,
    physical multi-scheduler SIMD issue and dedicated scalar/uniform profiles;
  * banked register-file role arbitration/conflict policy;
  * a 4-scheduler physical issue/scoreboard/operand-collector/hazard model with
    per-scheduler fetch/decode/issue state, memory-port hazards and RR/GTO
    arbitration;
  * a dedicated scalar/uniform scheduler model with 64/128 uniform-register
    validation, round-robin/GTO selection, export handshake and conflict rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random

MASK32 = 0xFFFFFFFF
VALID_BANKS = (1, 2, 4, 8)
VALID_COLLECTOR = (0, 1, 2, 4)
VALID_UREGS = (16, 64, 128)


def validate_config(*, gprs: int = 32, lanes: int = 32,
                    rf_banks: int = 1, collector_entries: int = 0,
                    wave64: bool = False, schedulers: int = 1,
                    warps: int = 2, scheduler_simd: bool = False,
                    uniform_scheduler: bool = False, uniform_regs: int = 16,
                    use_mmu: bool = False, use_mma: bool = False,
                    scalar_export: bool = False, weak_memory: bool = False) -> None:
    if gprs not in (32, 64, 128):
        raise ValueError("gprs must be 32, 64 or 128")
    if lanes not in (32, 64):
        raise ValueError("lanes must be 32 or 64")
    if rf_banks not in VALID_BANKS:
        raise ValueError("rf_banks must be 1, 2, 4 or 8")
    if collector_entries not in VALID_COLLECTOR:
        raise ValueError("collector_entries must be 0, 1, 2 or 4")
    if uniform_regs not in VALID_UREGS:
        raise ValueError("uniform_regs must be 16, 64 or 128")
    if schedulers not in (1, 2, 4):
        raise ValueError("schedulers must be 1, 2 or 4")
    if warps < 1 or warps % schedulers != 0 or warps < schedulers:
        raise ValueError("warps must be a multiple of schedulers with >= 1 each")
    if wave64 != (lanes == 64):
        raise ValueError("wave64 requires lanes=64")
    if gprs > 32 and rf_banks == 1:
        raise ValueError("64/128-GPR physical RF requires banked RF")
    if wave64 and (gprs not in (64, 128) or rf_banks == 1):
        raise ValueError("wave64 requires gprs=64/128 and banked RF")
    if gprs > 32 and use_mmu:
        raise ValueError("64/128-GPR RF profile rejects the classic MMU path")
    if wave64 and use_mma:
        raise ValueError("wave64 rejects the 32-lane MMA fragment unit")
    if gprs == 128 and use_mma:
        raise ValueError("128-GPR RF rejects the 32-lane MMA fragment unit")
    if collector_entries and rf_banks == 1:
        raise ValueError("collector entries require banked RF")
    if collector_entries and use_mmu:
        raise ValueError("collector rejects useMmu")
    if scheduler_simd and schedulers not in (2, 4):
        raise ValueError("scheduler_simd requires schedulers=2 or 4")
    if scheduler_simd and (warps < schedulers or warps % schedulers != 0):
        raise ValueError("scheduler_simd requires warps to be a multiple of schedulers")
    if scheduler_simd and use_mmu:
        raise ValueError("scheduler_simd rejects useMmu")
    if uniform_scheduler and use_mmu:
        raise ValueError("uniform_scheduler rejects useMmu")
    if uniform_scheduler and scalar_export:
        raise ValueError("uniform_scheduler and scalar_export are separate")
    if uniform_regs > 16 and not uniform_scheduler:
        raise ValueError("64/128 uniform file requires uniform_scheduler")
    if uniform_scheduler and uniform_regs < 64:
        raise ValueError("uniform_scheduler requires a 64/128 uniform file")
    if uniform_scheduler and schedulers > 1 and not scheduler_simd:
        raise ValueError("uniform_scheduler with schedulers>1 requires scheduler_simd")
    if scalar_export and (rf_banks != 1 or collector_entries != 0 or
                          schedulers != 1 or use_mmu):
        raise ValueError("legacy scalar_export rejects banked RF/schedulers/MMU")
    if weak_memory and (scheduler_simd or uniform_scheduler):
        raise ValueError("weak_memory rejects scale-out profiles")


def bank_grants(pending: list[tuple[int, bool]], banks: int):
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


@dataclass
class SliceWarp:
    warp_id: int
    pc: int = 0
    active: bool = True
    fetched: str | None = None
    decoded: str | None = None
    scoreboard: int = 0
    operands_ready: int = 0
    age: int = 0
    issued: int = 0
    mem_ops: int = 0
    collector_entries: int = 0
    last_hazard: str | None = None
    slice_id: int = 0
    slice_local: int = 0


class SimdSchedulerModel:
    """Physical N-slice issue model with one or more resident warps per slice.

    Warps are interleaved across slices (`slice = warp_id % slices`), matching
    the A3.4a shell and the physical wrapper. Each slice issues at most one
    instruction per cycle via its local RR/GTO picker; the shared memory port
    still accepts at most one memory instruction across all slices per cycle.
    """

    def __init__(self, slices: int, *, policy: str = "rr", collector: bool = True,
                 coalesce_ports: int = 1, warps_per_slice: int = 1):
        if slices not in (2, 4):
            raise ValueError("slices must be 2 or 4")
        if policy not in ("rr", "gto"):
            raise ValueError("policy must be rr or gto")
        if warps_per_slice < 1:
            raise ValueError("warps_per_slice must be >= 1")
        self.slices = slices
        self.warps_per_slice = warps_per_slice
        self.policy = policy
        self.collector = collector
        self.coalesce_ports = coalesce_ports
        self.warps = [SliceWarp(i, slice_id=i % slices,
                                slice_local=i // slices)
                      for i in range(slices * warps_per_slice)]
        self.rr = [0] * slices
        self.top_rr = 0
        self.cycles = 0
        self.port_rr = 0
        self.port_owner_history: list[int] = []
        self.traces: list[dict] = []

    def _pick_local(self, slice_id: int, ids: list[int]) -> int | None:
        if not ids:
            return None
        if self.policy == "rr":
            local_ids = sorted(ids, key=lambda w: self.warps[w].slice_local)
            cur = self.rr[slice_id]
            for off in range(self.warps_per_slice):
                p = (cur + off) % self.warps_per_slice
                for w in local_ids:
                    if self.warps[w].slice_local == p:
                        return w
            return None
        max_age = max(self.warps[w].age for w in ids)
        return min(ids, key=lambda w: (self.warps[w].age != max_age, w))

    def _port_arb(self, mem_slices: list[int]) -> int | None:
        if not mem_slices:
            return None
        for off in range(self.slices):
            s = (self.port_rr + off) % self.slices
            if s in mem_slices:
                return s
        return None

    def step(self, program: list[list[str]]) -> dict:
        """Run one cycle. ``program[i]`` is global warp i's stream."""
        if len(program) < len(self.warps):
            raise ValueError("program needs one stream per global warp")
        self.cycles += 1
        for w in self.warps:
            if w.operands_ready > 0:
                w.operands_ready -= 1
        # Fetch stage: decoded becomes issue-ready, fetched decodes.
        for w in self.warps:
            if not w.active:
                continue
            if w.decoded is None and w.fetched is not None:
                w.decoded = w.fetched
                w.fetched = None
                if w.decoded in ("M0", "M1") and self.collector:
                    w.operands_ready = max(1, w.collector_entries)
            if w.fetched is None and w.pc < len(program[w.warp_id]):
                w.fetched = program[w.warp_id][w.pc]
                w.pc += 1
        # Decrement scoreboard after one cycle of latency.
        for w in self.warps:
            if w.scoreboard > 0:
                w.scoreboard -= 1
        candidates = []
        for w in self.warps:
            if not w.active or w.decoded is None or w.scoreboard > 0:
                if w.active and w.decoded is not None and w.scoreboard > 0:
                    w.last_hazard = "scoreboard"
                continue
            if self.collector and w.decoded in ("M0", "M1") and w.operands_ready > 0:
                w.last_hazard = "collector"
                continue
            candidates.append(w)
        # One local scheduler pick per physical slice.
        picked: list[SliceWarp] = []
        by_slice: dict[int, list[int]] = {s: [] for s in range(self.slices)}
        for w in candidates:
            by_slice[w.slice_id].append(w.warp_id)
        for s in range(self.slices):
            wid = self._pick_local(s, by_slice[s])
            if wid is not None:
                picked.append(self.warps[wid])
        mem_cands = [w for w in picked if w.decoded in ("M0", "M1")]
        port_s = None
        if mem_cands:
            port_s = self._port_arb([w.slice_id for w in mem_cands])
            self.port_rr = (port_s + 1) % self.slices
            self.port_owner_history.append(port_s)
        issued: list[int] = []
        for w in picked:
            if w.decoded in ("M0", "M1") and w.slice_id != port_s:
                w.last_hazard = "port_order"
                continue
            op = w.decoded
            w.decoded = None
            w.issued += 1
            issued.append(w.warp_id)
            if op in ("M0", "M1"):
                w.mem_ops += 1
                w.scoreboard = 2
            elif op == "C":
                w.active = False
            w.last_hazard = None

        for w in self.warps:
            if w.active and w.warp_id not in issued:
                w.age = min(w.age + 1, 255)
            else:
                w.age = 0
        for s in range(self.slices):
            locals_issued = [w for w in picked
                             if w.slice_id == s and w.warp_id in issued]
            if self.policy == "rr" and locals_issued:
                p = locals_issued[0].slice_local
                self.rr[s] = 0 if p + 1 >= self.warps_per_slice else p + 1
        self.top_rr = (self.top_rr + 1) % self.slices
        rec = {"cycle": self.cycles, "issued": issued, "port_slice": port_s}
        self.traces.append(rec)
        return rec


class UniformSchedulerModel:
    """Independent model of the dedicated scalar/uniform scheduler."""

    def __init__(self, requesters: int = 2, *, policy: str = "rr",
                 uniform_regs: int = 64, export_enable: bool = True):
        if requesters not in (1, 2, 4):
            raise ValueError("requesters must be 1, 2 or 4")
        if policy not in ("rr", "gto"):
            raise ValueError("policy must be rr or gto")
        if uniform_regs not in (64, 128):
            raise ValueError("uniform_regs must be 64 or 128 for the model")
        self.n = requesters
        self.policy = policy
        self.uniform_regs = uniform_regs
        self.export_enable = export_enable
        self.rr = 0
        self.ages = [0] * requesters
        self.busy = [None] * requesters
        self.pending = None
        self.pending_src = 0
        self.export_held = None
        self.export_ready = False
        self.stats = dict(insts=0, reads=0, exports=0, export_stalls=0,
                          rejects=0, conflicts=0)
        self.eligible = [0] * requesters
        self.grants = [0] * requesters
        self.issues = [0] * requesters
        self.stalls = [0] * requesters

    def _bad(self, req: dict) -> bool:
        op = req["op"]
        if op != 0 and op != 22 and not (23 <= op <= 31):
            return True
        if req["rd"] >= self.uniform_regs:
            return True
        if req["isExport"] and (op != 31 or req["rd"] != 0):
            return True
        if not req["isExport"] and op == 31:
            return True
        return False

    def _compute(self, req: dict) -> int:
        op = req["op"]
        a, b = req["a"] & MASK32, req["b"] & MASK32
        if op in (0, 22):
            return a
        if op == 23:
            return (a + b) & MASK32
        if op == 24:
            return (a - b) & MASK32
        if op == 25:
            return a & b
        if op == 26:
            return a | b
        if op == 27:
            return a ^ b
        if op == 28:
            return (a << (b & 31)) & MASK32
        if op == 29:
            return a >> (b & 31)
        if op == 30:
            sa = a - (1 << 32) if a & (1 << 31) else a
            return (sa >> (b & 31)) & MASK32
        return 0

    def _select(self, valid: list[bool]) -> int | None:
        elig = [i for i, v in enumerate(valid) if v and self.busy[i] is None]
        if not elig:
            return None
        if self.policy == "rr":
            for off in range(self.n):
                i = (self.rr + off) % self.n
                if i in elig:
                    return i
            return None
        max_age = max(self.ages[i] for i in elig)
        return min(i for i in elig if self.ages[i] == max_age)

    def step(self, reqs: list[dict | None]) -> dict:
        """One cycle. ``reqs[i]`` is the requested op or None."""
        resp = [None] * self.n
        valid = [r is not None for r in reqs]
        for i in range(self.n):
            if valid[i] and self.busy[i] is not None:
                self.stats["conflicts"] += 1
        # Complete the previously accepted request first (registered response).
        if self.pending is not None:
            req = self.pending
            src = self.pending_src
            if req["isExport"]:
                if not self.export_enable:
                    resp[src] = {"fault": True, "code": 8, "result": 0,
                                 "exported": False}
                    self.stats["rejects"] += 1
                    self.busy[src] = None
                    self.pending = None
                elif self.export_ready:
                    resp[src] = {"fault": False, "code": 0, "result": 0,
                                 "exported": True}
                    self.stats["exports"] += 1
                    self.busy[src] = None
                    self.pending = None
                    self.export_ready = False
                else:
                    self.stats["export_stalls"] += 1
                    self.export_held = (src, req)
            else:
                if self._bad(req):
                    resp[src] = {"fault": True, "code": 1, "result": 0,
                                 "exported": False}
                    self.stats["rejects"] += 1
                else:
                    resp[src] = {"fault": False, "code": 0,
                                 "result": self._compute(req),
                                 "exported": False}
                    self.stats["insts"] += 1
                    self.stats["reads"] += req["reads"]
                self.busy[src] = None
                self.pending = None
                self.issues[src] += 1
        sel = self._select(valid) if self.pending is None else None
        if sel is not None:
            self.eligible[sel] += 1
            self.grants[sel] += 1
            self.busy[sel] = reqs[sel]
            self.pending = reqs[sel]
            self.pending_src = sel
            self.rr = (sel + 1) % self.n
            self.ages[sel] = 0
        for i in range(self.n):
            if valid[i] and i != sel and self.busy[i] is None:
                if self.pending is not None:
                    self.stalls[i] += 1
                self.ages[i] = min(self.ages[i] + 1, 255)
        return {"resp": resp, "selected": sel}
