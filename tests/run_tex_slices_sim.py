#!/usr/bin/env python3
"""G6.6s full-RTL raw differential for the opt-in multi-slice texture unit.

Runs against the opt-in simulator built with `AURORA_TMU4=1 scripts/build_sim.sh`
(default `build/obj_dir_tmu4/aurora_sim`).  The kernel launches two warps
(block 64) on the default 2-warp fast CU; TEX, TLD and TXL per lane rotate
through the four bounded requester slots (six requests total, all four slots
used).  Each positive case compares the full 10 KiB output region word-for-word
against the fixed-point emulator and checks the `TMU_SLICE_*` host window
(four requester contexts, exact aggregate/per-slot requester and responder
counts, texel attribution and arbitration/wait evidence).  Negative cases check
deterministic fault codes.

Exit code 77 when the requested simulator is absent.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import run_tex_sim as rt  # noqa: E402
from aurora_asm import assembler, emu  # noqa: E402

SRC = os.path.join(ROOT, "tests/programs/tex_slices.s")
UV_ADDR = 0x1100
XY_ADDR = 0x1200
LOD_ADDR = 0x1300
TEX_BASE = 0x1800
OUT_BASE = 0x2000
OUT_SIZE = 0x2800
CONST_RTL = 0x700
DESC_IMAGE = rt.DESC_IMAGE
DESC_BANK = rt.DESC_BANK
MASK32 = 0xFFFFFFFF

TMU_SLICE_BASE = 0x2160
TMU_SLICE_CTL = 0x2160
TMU_SLICE_SLICES = 0x2164
TMU_SLICE_CUS = 0x2168
TMU_SLICE_REQS = 0x216C
TMU_SLICE_RESPS = 0x2170
TMU_SLICE_TEXELS = 0x2174
TMU_SLICE_FAULTS = 0x2178
TMU_SLICE_STALLS = 0x217C
TMU_SLICE_PORT_BASE = 0x2180
TMU_SLICE_PORT_STRIDE = 0x10
PERF_CU_TMU_REQS = 0x03F0  # PERF_CU_BASE (0x0300) + offset 0x00f0
PERF_CU_TMU_HITS = 0x03F4
PERF_CU_TMU_MISSES = 0x03F8

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def fill_slice_mips(image: bytearray) -> None:
    levels = [(8, 8, 32), (4, 4, 16), (2, 2, 8), (1, 1, 4)]
    off = 0
    for level, (w, h, pitch) in enumerate(levels):
        base = TEX_BASE + off
        for y in range(h):
            for x in range(w):
                r = (20 + level * 47 + x * 13 + y * 5) & 0xFF
                g = (210 - level * 37 - x * 7 + y * 11) & 0xFF
                b = (40 + level * 29 + x * 17 + y * 19) & 0xFF
                a = (255 - level * 21 - x * 3 - y * 7) & 0xFF
                p = base + y * pitch + x * 4
                image[p:p + 4] = bytes((r, g, b, a))
        off += pitch * h


def build_common() -> tuple[object, bytearray, bytearray]:
    prog = assembler.assemble_file(SRC)
    image = bytearray(prog.image())
    if len(image) < 0x5000:
        image.extend(b"\0" * (0x5000 - len(image)))
    fill_slice_mips(image)
    uvs = [(0.0, 0.0), (0.125, 0.125), (0.25, 0.75), (0.5, 0.5),
           (0.75, 0.25), (0.999, 0.999), (-0.25, 1.25), (1.4, -0.3),
           (0.31, 0.67), (0.62, 0.29), (0.17, 0.53), (0.83, 0.11),
           (0.44, 0.72), (0.55, 0.39), (0.05, 0.95), (0.95, 0.05),
           (0.2, 0.4), (0.4, 0.2), (0.6, 0.8), (0.8, 0.6),
           (0.33, 0.66), (0.66, 0.33), (0.11, 0.22), (0.22, 0.11),
           (0.77, 0.88), (0.88, 0.77), (0.49, 0.51), (0.51, 0.49),
           (0.1, 0.9), (0.9, 0.1), (0.37, 0.63), (0.63, 0.37)]
    for i, (u, v) in enumerate(uvs):
        struct.pack_into("<II", image, UV_ADDR + i * 8,
                         f32_bits(u), f32_bits(v))
    for i in range(32):
        x = (i * 3) % 8
        y = (i * 5 + 1) % 8
        struct.pack_into("<ii", image, XY_ADDR + i * 8, x, y)
    lods = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5,
            3.0, 3.4, 0.1, 0.9, 1.1, 1.9, 2.9, 3.9,
            0.4, 0.6, 1.4, 1.6, 2.4, 2.6, 0.33, 0.66,
            1.33, 1.66, 2.33, 2.66, 0.05, 0.95, 1.95, 2.95]
    for i, lod in enumerate(lods):
        struct.pack_into("<I", image, LOD_ADDR + i * 4, f32_bits(lod))
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 64, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    return prog, image, bank


def run_case(sim: str, tmp: str, tag: str, prog, image: bytes,
             bank: bytearray, expect_fault: bool):
    img_path = os.path.join(tmp, f"slice_{tag}.img")
    dump_path = os.path.join(tmp, f"slice_{tag}.bin")
    script_path = os.path.join(tmp, f"slice_{tag}.script")
    reads = [
        ("ctl", TMU_SLICE_CTL), ("slices", TMU_SLICE_SLICES),
        ("cus", TMU_SLICE_CUS), ("reqs", TMU_SLICE_REQS),
        ("resps", TMU_SLICE_RESPS), ("texels", TMU_SLICE_TEXELS),
        ("faults", TMU_SLICE_FAULTS), ("stalls", TMU_SLICE_STALLS),
        ("perf_reqs", PERF_CU_TMU_REQS), ("perf_hits", PERF_CU_TMU_HITS),
        ("perf_misses", PERF_CU_TMU_MISSES),
    ]
    lines = [f"L 0 1 64 0x{CONST_RTL:x} 0"]
    if not expect_fault:
        lines.append(f"D 0x{OUT_BASE:x} 0x{OUT_SIZE:x} {dump_path}")
    for name, addr in reads:
        lines.append(f"RG 0x{addr:x}")
    for s in range(4):
        base = TMU_SLICE_PORT_BASE + s * TMU_SLICE_PORT_STRIDE
        for field, off in (("reqs", 0), ("resps", 4), ("texels", 8),
                           ("faults", 12)):
            reads.append((f"s{s}_{field}", base + off))
            lines.append(f"RG 0x{base + off:x}")
    with open(img_path, "wb") as fh:
        fh.write(image)
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    cmd = [sim, "--image", img_path, "--script", script_path,
           "--max-cycles", "2000000"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    got = dict()
    if len(vals) == len(reads):
        got = dict(zip([n for n, _a in reads], vals))
    # Emulator reference.
    memory = bytearray(0x40000)
    memory[:len(image)] = image
    if expect_fault:
        ref = emu.run(prog, grid=(1, 1, 1), block=(64, 1, 1),
                      memory=memory, const=bytes(bank), load_image=False)
        return out, got, proc.returncode, ref, None
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode} ({tag})")
    ref = emu.run(prog, grid=(1, 1, 1), block=(64, 1, 1),
                  memory=memory, const=bytes(bank), load_image=False)
    if not ref.ok:
        raise SystemExit(f"FAIL emulator faulted on positive case {tag}: {ref.fault}")
    with open(dump_path, "rb") as fh:
        dumped = fh.read()
    return out, got, proc.returncode, ref, dumped


def check(label: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise SystemExit(f"FAIL {label}: {detail}")
    print(f"ok   {label}" + (f": {detail}" if detail else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build", "obj_dir_tmu4", "aurora_sim"))
    args = ap.parse_args()
    if not (os.path.isfile(args.sim) and os.access(args.sim, os.X_OK)):
        print(f"SKIP: multi-slice simulator not available at {args.sim} "
              "(run AURORA_TMU4=1 scripts/build_sim.sh)")
        return 77
    tmp = os.path.join(ROOT, "build", "tmu_slices_sim")
    os.makedirs(tmp, exist_ok=True)
    prog, base_image, base_bank = build_common()

    cases = [
        ("rgba8_nearest", dict(filt=0, wu=0, wv=0, fmt=0, mip_count=1)),
        ("rgba8_linear", dict(filt=1, wu=0, wv=0, fmt=0, mip_count=1)),
        ("srgb_trilinear", dict(filt=1, wu=0, wv=0, fmt=1, mip_count=4,
                                flags=2)),
    ]
    total_cycles = 0
    for tag, desc in cases:
        image = bytearray(base_image)
        bank = bytearray(base_bank)
        rt.put_desc(image, bank, base=TEX_BASE, width=8, height=8, pitch=32,
                    **desc)
        out, got, rc, ref, dumped = run_case(args.sim, tmp, tag, prog,
                                             bytes(image), bank, False)
        cycles = int(re.search(r"kernel done in (\d+) cycles", out).group(1))
        total_cycles += cycles
        check(f"{tag} RTL positive launch completes", True,
              f"cycles={cycles}")
        want = bytes(ref.memory[OUT_BASE:OUT_BASE + OUT_SIZE])
        if dumped != want:
            for off in range(0, OUT_SIZE, 4):
                g = int.from_bytes(dumped[off:off + 4], "little")
                w = int.from_bytes(want[off:off + 4], "little")
                if g != w:
                    raise SystemExit(
                        f"FAIL {tag}: mismatch at 0x{OUT_BASE + off:04x}: "
                        f"{g:08x} != {w:08x}")
        check(f"{tag} two-warp output matches emulator word-for-word",
              True, f"0x{len(dumped):x} bytes")
        check(f"{tag} slice window geometry enabled/4 slices/1 CU",
              got.get("ctl") == 0x1041 and got.get("slices") == 4 and
              got.get("cus") == 1,
              f"ctl=0x{got.get('ctl', 0):x} slices={got.get('slices')} "
              f"cus={got.get('cus')}")
        check(f"{tag} aggregate requests/responses exact",
              got.get("reqs") == 6 and got.get("resps") == 6 and
              got.get("faults") == 0,
              f"reqs={got.get('reqs')} resps={got.get('resps')} "
              f"faults={got.get('faults')}")
        per_reqs = [got.get(f"s{s}_reqs") for s in range(4)]
        per_resps = [got.get(f"s{s}_resps") for s in range(4)]
        per_texels = [got.get(f"s{s}_texels") for s in range(4)]
        check(f"{tag} all four requester slots used with exact sums",
              all((v or 0) > 0 for v in per_reqs) and
              all(per_reqs[s] == per_resps[s] for s in range(4)) and
              sum(per_reqs) == 6,
              f"reqs={per_reqs} resps={per_resps}")
        check(f"{tag} per-slice texel attribution non-zero",
              all((v or 0) > 0 for v in per_texels),
              f"texels={per_texels}")
        check(f"{tag} arbitration wait evidence non-zero",
              (got.get("stalls") or 0) > 0,
              f"stalls={got.get('stalls')}")
        check(f"{tag} per-CU cache counters non-zero",
              (got.get("perf_reqs") or 0) > 0 and
              (got.get("perf_hits") or 0) > 0,
              f"reqs={got.get('perf_reqs')} hits={got.get('perf_hits')} "
              f"misses={got.get('perf_misses')}")

    # Negative: invalid descriptor (width 0) must fault code 1.
    image = bytearray(base_image)
    bank = bytearray(base_bank)
    rt.put_desc(image, bank, base=TEX_BASE, width=0, height=8, pitch=32,
                filt=0, wu=0, wv=0, fmt=0, mip_count=1)
    img_path = os.path.join(tmp, "slice_bad_desc.img")
    with open(img_path, "wb") as fh:
        fh.write(image)
    cmd = [args.sim, "--image", img_path, "--grid", "1", "--block", "64",
           "--const", hex(CONST_RTL), "--max-cycles", "2000000"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = re.search(r"fault: code=(\d+)", out)
    rtl_code = int(m.group(1)) if m else -1
    memory = bytearray(0x40000)
    memory[:len(image)] = image
    ref = emu.run(prog, grid=(1, 1, 1), block=(64, 1, 1),
                  memory=memory, const=bytes(bank), load_image=False)
    emu_code = int(ref.fault.code) if ref.fault is not None else -1
    check("invalid descriptor faults with matching code 1",
          emu_code == 1 and rtl_code == 1,
          f"emu={emu_code} rtl={rtl_code}")

    print(f"PASS TMU slice raw RTL test cycles={total_cycles}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
