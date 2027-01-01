#!/usr/bin/env python3
"""Raw AISA differential for TLD explicit integer Lod (OpImageFetch Lod).

Runs tests/programs/tex_tld_lod.s with the TLD instruction patched to carry an
imm18 explicit-Lod GPR (0x20 | 23) and compares the Python emulator against
the full RTL simulator (`aurora_sim`) word-for-word.  Also checks the legacy
imm18 == 0 mip-0 encoding, out-of-range Lod faults (code 3), selected-mip
dimension bounds, and reserved imm18 faults (code 1).

Usage:
    python3 tests/run_tld_lod_sim.py --emulator-only
    python3 tests/run_tld_lod_sim.py --sim build/obj_dir/aurora_sim
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
from aurora_asm import assembler, emu, isa  # noqa: E402

SRC = ROOT / "tests/programs/tex_tld_lod.s"
DESC_IMAGE = 0x1000
DESC_BANK = 0x900
XY_ADDR = 0x1100
LOD_ADDR = 0x1300
TEX_ADDR = 0x1400
OUT_ADDR = 0x2400
OUT_SIZE = 0x200
TLD_LOD_REG = 23
CONST_RTL = 0x700
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
FAULT_RE = re.compile(r"fault: code=(\d+)")


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def patch_tld(prog: assembler.AssembledProgram, imm18: int):
    out = copy.copy(prog)
    words = list(prog.text_words)
    found = 0
    for i, word in enumerate(words):
        inst = isa.decode(word)
        if inst.cls == isa.CLS_TEX and inst.op_base == 3:
            words[i] = inst.replace(imm18=imm18).encode()
            found += 1
    if found != 1:
        raise SystemExit(f"FAIL expected one TLD in kernel, found {found}")
    out.text_words = words
    return out


def coords_for_lod(lod: int) -> tuple[int, int]:
    return {0: (5, 2), 1: (2, 3), 2: (1, 0), 3: (0, 0)}[lod]


def make_case(prog, lods, xys=None, *, imm18=0x20 | TLD_LOD_REG):
    mem = bytearray(0x8000)
    levels = [(8, 8, 32, 0), (4, 4, 16, 256), (2, 2, 8, 320),
              (1, 1, 4, 336)]
    for mip, (w, h, pitch, off) in enumerate(levels):
        base = TEX_ADDR + off
        for y in range(h):
            for x in range(w):
                p = base + y * pitch + x * 4
                mem[p + 0] = (20 + mip * 50 + x * 4 + y * 2) & 0xFF
                mem[p + 1] = (200 - mip * 40 - x * 3 - y) & 0xFF
                mem[p + 2] = (60 + mip * 30 + x * 16 + y * 8) & 0xFF
                mem[p + 3] = (255 - mip * 20) & 0xFF
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 1024)
    desc = bytearray(48)
    struct.pack_into("<QIIIIIIIIII", desc, 0, TEX_ADDR, 8, 8, 32, 0, 0,
                     0, 0, 4, 0, 0)
    mem[DESC_IMAGE:DESC_IMAGE + 48] = desc
    bank[DESC_BANK:DESC_BANK + 48] = desc
    for lane in range(32):
        x, y = xys[lane] if xys is not None else coords_for_lod(lods[lane])
        struct.pack_into("<ii", mem, XY_ADDR + lane * 8, x, y)
        struct.pack_into("<i", mem, LOD_ADDR + lane * 4, lods[lane])
    p = patch_tld(prog, imm18)
    p.write_image(mem)
    # Kernel derives its descriptor from bank offset 0x900; the simulator is
    # launched with --const 0x700, so bank 0x900 maps to image 0x1000, while
    # the emulator's constant bank starts at 0x900 inside the same overlay.
    return p, mem, bank


def run_emu(prog, mem, bank):
    m = bytearray(mem)
    return emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1), memory=m,
                   const=bytes(bank), load_image=False)


def run_rtl(sim: str, mem, tmp: Path, tag: str):
    img = tmp / f"tld_lod_{tag}.img"
    dump = tmp / f"tld_lod_{tag}.dump"
    img.write_bytes(mem)
    cmd = [sim, "--image", str(img), "--grid", "1", "--block", "32",
           "--const", hex(CONST_RTL), "--max-cycles", "200000",
           "--dump", str(dump), "--dump-addr", hex(OUT_ADDR),
           "--dump-size", hex(OUT_SIZE)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse simulator status line")
    status = int(m.group(2), 16)
    f = FAULT_RE.search(out)
    code = int(f.group(1)) if f else -1
    dump_bytes = dump.read_bytes() if dump.exists() else b""
    return int(m.group(1)), status, code, dump_bytes, out


def check(name: str, ok: bool, detail: str) -> None:
    if not ok:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=str(ROOT / "build/obj_dir/aurora_sim"))
    ap.add_argument("--emulator-only", action="store_true")
    ap.add_argument("--tmp", default=str(ROOT / "build/tld_lod_sim"))
    args = ap.parse_args()
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    prog = assembler.assemble_file(SRC)

    total_cycles = 0
    positives = []
    lods = [lane % 4 for lane in range(32)]
    positives.append(("dynamic Lod 0..3 mip/address selection", lods,
                      0x20 | TLD_LOD_REG))
    positives.append(("legacy imm18=0 mip-0 encoding",
                      [lane % 4 for lane in range(32)], 0))
    positives.append(("mip1 coordinate bounds valid",
                      [1] * 32, 0x20 | TLD_LOD_REG, [(1, 0)] * 32))
    for item in positives:
        name, lods_v, imm18 = item[0], item[1], item[2]
        xys = item[3] if len(item) > 3 else None
        p, mem, bank = make_case(prog, lods_v, xys, imm18=imm18)
        ref = run_emu(p, mem, bank)
        if not ref.ok:
            raise SystemExit(f"FAIL emulator faulted on {name}: {ref.fault}")
        want = bytes(ref.memory[OUT_ADDR:OUT_ADDR + OUT_SIZE])
        if args.emulator_only:
            print(f"ok   {name}: emulator exact ({len(want)} bytes)")
            continue
        cycles, status, _code, dump, out = run_rtl(
            args.sim, mem, tmp, str(len(positives)))
        total_cycles += cycles
        done_ok = (status & 0x2) != 0 and (status & 0x4) == 0
        check(name, done_ok and dump == want,
              f"{cycles} cycles, status=0x{status:x}, {len(dump)} bytes, "
              f"{sum(a != b for a, b in zip(dump, want))} diffs")

    faults = [
        ("TLD Lod 4 out of range faults code 3", [4] * 32,
         [(0, 0)] * 32, 0x20 | TLD_LOD_REG, 3),
        ("TLD Lod -1 out of range faults code 3", [-1] * 32,
         [(0, 0)] * 32, 0x20 | TLD_LOD_REG, 3),
        ("TLD mip3 bounds reject (1,0) code 3", [3] * 32, [(1, 0)] * 32,
         0x20 | TLD_LOD_REG, 3),
        ("TLD reserved imm18 bit 6 faults code 1", [0] * 32, None,
         0x40, 1),
    ]
    for i, (name, lods_v, xys, imm18, want_code) in enumerate(faults):
        p, mem, bank = make_case(prog, lods_v, xys, imm18=imm18)
        ref = run_emu(p, mem, bank)
        if ref.ok or ref.fault.code != want_code:
            raise SystemExit(
                f"FAIL emulator fault mismatch on {name}: "
                f"{'ok' if ref.ok else ref.fault}")
        if args.emulator_only:
            print(f"ok   {name}: emulator fault code {want_code}")
            continue
        cycles, status, code, _dump, out = run_rtl(
            args.sim, mem, tmp, f"fault{i}")
        total_cycles += cycles
        check(name, (status & 0x4) != 0 and code == want_code,
              f"{cycles} cycles, status=0x{status:x}, fault={code}")

    if not args.emulator_only:
        print(f"tld-lod-sim summary: {len(positives)} positive exact, "
              f"{len(faults)} faults, cycles={total_cycles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
