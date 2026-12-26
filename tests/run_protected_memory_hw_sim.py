#!/usr/bin/env python3
"""Full-RTL differential for the hardware ProtectedMemory engine.

Drives the top-level MMIO window (0x2f00..0x2f3f) in ``aurora_sim`` with a
directed script and compares every register read against the independent
``tests/protected_memory_hw.py`` model:

* reset defaults (CAP/CTL/STATUS/FAULTS/range/selector/staging/mask);
* configuration fault matrix (reserved CTL bits, bad selector, range command
  reserved/both, bad base alignment/range, zero/misaligned/overflowing size,
  overlapping ranges) with exact last-fault/master/detail/data evidence and
  active-table non-mutation;
* valid 64-byte-aligned ranges, upper-32-bit base writes, selectors/staging
  reload, range clear and W1C fault clearing;
* context protection mask readback and reserved/RO-write inertness;
* every check executes on the actual Verilator RTL model through the newly
  built ``ProtectedMemory`` module in ``AuroraTop``.

Exit 0 pass, 1 fail, 77 skip (simulator absent).
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "sw"))

import protected_memory_hw as pm  # noqa: E402

DEFAULT_SIM = ROOT / "build" / "obj_dir" / "aurora_sim"
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CODE_BASE = 0x100000
CONST_BASE = 0x180000


class Rig:
    def __init__(self, model: pm.ProtectedMemoryModel):
        self.m = model
        self.lines: list[str] = []
        self.reads: list[tuple[int, int, int]] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")
        self.m.write(addr, value)

    def r(self, addr: int, label: str = "") -> None:
        self.lines.append(f"RG 0x{addr:x}")
        self.reads.append((addr, self.m.read(addr), hash(label) & 0xFFFFFFFF))

    def expect(self, addr: int, value: int) -> None:
        self.r(addr)

    def script(self) -> str:
        return "\n".join(self.lines) + "\n"


def build_image(path: Path) -> None:
    # EXIT kernel at 1 MiB so the script finishes with STATUS.done.
    from aurora_asm import assembler
    exit_word = assembler.assemble("EXIT").words[0]
    size = CONST_BASE + 0x1000
    image = bytearray(size)
    struct.pack_into("<Q", image, CODE_BASE, exit_word)
    path.write_bytes(image)


def build_rig() -> Rig:
    rig = Rig(pm.ProtectedMemoryModel())
    m = rig.m
    # Defaults.
    for addr in (pm.CAP, pm.CTL, pm.STATUS, pm.FAULTS, pm.LAST_FAULT,
                 pm.FAULT_ADDR_LO, pm.FAULT_ADDR_HI, pm.FAULT_DATA,
                 pm.RANGE_SEL, pm.RANGE_BASE_LO, pm.RANGE_BASE_HI,
                 pm.RANGE_SIZE, pm.RANGE_CMD, pm.RANGE_STATE,
                 pm.CTX_PROT_MASK, pm.RESERVED):
        rig.r(addr, "default")

    # Reserved CTL bits reject without changing state.
    rig.w(pm.CTL, 0x10)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.FAULT_DATA)
    rig.r(pm.CTL)
    rig.w(pm.CTL, 0x8)  # clear faults
    rig.r(pm.FAULTS)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.STATUS)

    # Bad selector.
    rig.w(pm.RANGE_SEL, 64)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.FAULT_DATA)
    rig.r(pm.RANGE_SEL)
    rig.w(pm.CTL, 0x8)

    # Range command reserved/both bits.
    rig.w(pm.RANGE_CMD, 4)
    rig.r(pm.LAST_FAULT)
    rig.w(pm.CTL, 0x8)
    rig.w(pm.RANGE_CMD, 3)
    rig.r(pm.LAST_FAULT)
    rig.w(pm.CTL, 0x8)

    # Range 0 bad base/size/commit validation.
    rig.w(pm.RANGE_SEL, 0)
    rig.w(pm.RANGE_BASE_LO, 0x20040)  # misaligned
    rig.w(pm.RANGE_BASE_HI, 0)
    rig.w(pm.RANGE_SIZE, 0x100)
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.FAULT_ADDR_LO)
    rig.r(pm.FAULT_DATA)
    rig.r(pm.RANGE_BASE_LO)
    rig.r(pm.RANGE_STATE)
    rig.w(pm.CTL, 0x8)

    rig.w(pm.RANGE_BASE_LO, 0)  # base 0 allowed? base 0 aligned and in range
    rig.w(pm.RANGE_SIZE, 0)     # zero size reject
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.LAST_FAULT)
    rig.w(pm.CTL, 0x8)

    rig.w(pm.RANGE_BASE_LO, 0x20000)
    rig.w(pm.RANGE_BASE_HI, 0)
    rig.w(pm.RANGE_SIZE, 0x84)  # size not 64B multiple
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.LAST_FAULT)
    rig.w(pm.CTL, 0x8)

    rig.w(pm.RANGE_SIZE, 0x100)
    rig.w(pm.RANGE_BASE_HI, 0x100)  # > 40-bit limit (bad base)
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.FAULT_DATA)
    rig.w(pm.CTL, 0x8)

    # In-range 40-bit base whose 64-byte-aligned size crosses 2^40:
    # rejected as bad/overflowing size (config fault detail 4).
    rig.w(pm.RANGE_BASE_LO, 0xFFFFFF80)
    rig.w(pm.RANGE_BASE_HI, 0xFE)
    rig.w(pm.RANGE_SIZE, 0x100)
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.FAULT_DATA)
    rig.w(pm.CTL, 0x8)

    # Valid range 0: base 0x20000 size 0x1000.
    rig.w(pm.RANGE_BASE_LO, 0x20000)
    rig.w(pm.RANGE_BASE_HI, 0)
    rig.w(pm.RANGE_SIZE, 0x1000)
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.RANGE_STATE)
    rig.r(pm.STATUS)
    rig.r(pm.RANGE_BASE_LO)
    rig.r(pm.RANGE_BASE_HI)
    rig.r(pm.RANGE_SIZE)

    # Overlap rejected on range 1, then adjacent ranges accepted.
    rig.w(pm.RANGE_SEL, 1)
    rig.w(pm.RANGE_BASE_LO, 0x20400)
    rig.w(pm.RANGE_BASE_HI, 0)
    rig.w(pm.RANGE_SIZE, 0x100)
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.RANGE_STATE)
    rig.r(pm.STATUS)
    rig.w(pm.CTL, 0x8)

    rig.w(pm.RANGE_BASE_LO, 0x21000)
    rig.w(pm.RANGE_SIZE, 0x1000)
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.RANGE_STATE)
    rig.r(pm.STATUS)

    # High 32-bit base write/readback and upper range.
    rig.w(pm.RANGE_SEL, 2)
    rig.w(pm.RANGE_BASE_LO, 0x00030000)
    rig.w(pm.RANGE_BASE_HI, 0x00000002)
    rig.w(pm.RANGE_SIZE, 0x200)
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.RANGE_STATE)
    rig.r(pm.RANGE_BASE_LO)
    rig.r(pm.RANGE_BASE_HI)
    rig.r(pm.STATUS)

    # Selector reload gives committed values; clearing range 1 frees overlap.
    rig.w(pm.RANGE_SEL, 1)
    rig.r(pm.RANGE_BASE_LO)
    rig.r(pm.RANGE_BASE_HI)
    rig.r(pm.RANGE_SIZE)
    rig.w(pm.RANGE_CMD, 2)
    rig.r(pm.RANGE_STATE)
    rig.r(pm.STATUS)
    rig.w(pm.RANGE_SEL, 3)
    rig.w(pm.RANGE_BASE_LO, 0x21000)
    rig.w(pm.RANGE_BASE_HI, 0)
    rig.w(pm.RANGE_SIZE, 0x1000)
    rig.w(pm.RANGE_CMD, 1)
    rig.r(pm.RANGE_STATE)
    rig.r(pm.STATUS)

    # CTL modes and context mask readback / reserved writes ignored.
    rig.w(pm.CTX_PROT_MASK, 0xA5A5000F)
    rig.r(pm.CTX_PROT_MASK)
    rig.w(pm.CTL, 0x7)
    rig.r(pm.CTL)
    rig.r(pm.STATUS)
    rig.w(pm.RESERVED, 0xDEADBEEF)
    rig.r(pm.RESERVED)
    rig.w(pm.CAP, 0x12345678)
    rig.r(pm.CAP)
    rig.w(pm.FAULTS, 0)
    # FAULTS is RO: still previous count from earlier config faults (cleared earlier).
    rig.r(pm.FAULTS)

    # Clear faults clear bit and disable.
    rig.w(pm.CTL, 0x8)
    rig.r(pm.STATUS)
    rig.r(pm.FAULTS)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.FAULT_ADDR_LO)
    rig.r(pm.FAULT_DATA)

    # Fill all 64 table entries with adjacent 64-byte ranges (overwrites the
    # earlier entries), proving the full range-table capacity and count.
    for i in range(pm.NUM_RANGES):
        rig.w(pm.RANGE_SEL, i)
        rig.w(pm.RANGE_BASE_LO, 0x40000 + i * pm.LINE)
        rig.w(pm.RANGE_BASE_HI, 0)
        rig.w(pm.RANGE_SIZE, pm.LINE)
        rig.w(pm.RANGE_CMD, 1)
        rig.r(pm.RANGE_STATE)
    rig.r(pm.STATUS)  # valid range count 64 (0x40 at [15:8])
    rig.r(pm.FAULTS)
    rig.w(pm.RANGE_SEL, pm.NUM_RANGES - 1)
    rig.r(pm.RANGE_SEL)
    rig.r(pm.RANGE_BASE_LO)
    rig.r(pm.RANGE_BASE_HI)
    rig.r(pm.RANGE_SIZE)
    rig.r(pm.RANGE_STATE)
    # A 65th selector is rejected without changing the selected range.
    rig.w(pm.RANGE_SEL, pm.NUM_RANGES)
    rig.r(pm.RANGE_SEL)
    rig.r(pm.LAST_FAULT)
    rig.r(pm.FAULT_DATA)
    rig.w(pm.CTL, 0x8)
    rig.r(pm.FAULTS)
    rig.r(pm.STATUS)
    return rig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=str(DEFAULT_SIM))
    ap.add_argument("--work", default=str(ROOT / "build" / "protected_memory_hw"))
    args = ap.parse_args()
    sim = Path(args.sim)
    if not sim.is_file() or not os.access(sim, os.X_OK):
        print(f"skip: simulator not found: {sim}")
        return 77
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    image = work / "hw.img"
    script_path = work / "hw.sim"
    log_path = work / "hw.log"
    build_image(image)

    rig = build_rig()
    text = rig.script()
    # Finish with a simple kernel so the harness observes STATUS.done.
    text += f"L 0x{CODE_BASE:x} 1 1 0x{CONST_BASE:x} 0\n"
    script_path.write_text(text)

    proc = subprocess.run(
        [str(sim), "--image", str(image), "--script", str(script_path)],
        capture_output=True, text=True, timeout=300)
    log = proc.stdout + proc.stderr
    log_path.write_text(log)
    if proc.returncode != 0:
        print(log, file=sys.stderr)
        raise SystemExit(f"FAIL simulator exited {proc.returncode}")

    got_reads: list[int] = []
    for m in REG_RE.finditer(log):
        got_reads.append(int(m.group(2), 16))
    # The scripted RG reads appear in order; the host_write path may also
    # produce none, so compare exactly the read count.
    if len(got_reads) != len(rig.reads):
        print(log[-4000:], file=sys.stderr)
        raise SystemExit(
            f"FAIL read count {len(got_reads)} != {len(rig.reads)}")
    failures = 0
    for i, (got, (addr, want, _label)) in enumerate(zip(got_reads, rig.reads)):
        if got != want:
            print(f"FAIL check {i}: reg[0x{addr:04x}] RTL=0x{got:08x} "
                  f"model=0x{want:08x}", file=sys.stderr)
            failures += 1
            if failures > 20:
                break
    if failures:
        raise SystemExit(f"FAIL protected_memory_hw_rtl: {failures} mismatch")
    print(f"PASS protected_memory_hw_rtl: checks={len(rig.reads)} "
          f"faults={rig.m.faults} ranges={sum(rig.m.valid)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
