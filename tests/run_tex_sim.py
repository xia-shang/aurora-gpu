#!/usr/bin/env python3
"""Raw-kernel differential for the G6.6b/c RTL texture unit.

`tests/programs/tex_sample.s` executes one TEX and one TLD per lane;
`tests/programs/tex_mip.s` executes one TEX and one TXL per lane over a packed
or strided mip ladder (nearest-mip, trilinear, descriptor bias, sRGB).  The
runner fills the image/constant-bank descriptor and texels, runs the same
kernel in the fixed-point Python emulator (the normative model) and on
`aurora_sim`, and compares the 32-lane RGBA result records word-for-word.
TLD out-of-range, invalid descriptors and unsupported mip/format/flag cases
must fault.

Usage (after `scripts/build_sim.sh`)::

    python3 tests/run_tex_sim.py
    python3 tests/run_tex_sim.py --sim build/obj_dir/aurora_sim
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

from aurora_asm import assembler, emu, srgb  # noqa: E402

SRC = os.path.join(ROOT, "tests/programs/tex_sample.s")
MIP_SRC = os.path.join(ROOT, "tests/programs/tex_mip.s")
NONUNIF_SRC = os.path.join(ROOT, "tests/programs/tex_nonuniform.s")
DESC_IMAGE = 0x1000       # descriptor address in the flat image
DESC_BANK = 0x900         # rb value (const+0x900)
CONST_RTL = 0x700         # --const so 0x700 + 0x900 == DESC_IMAGE
UV_ADDR = 0x1100
XY_ADDR = 0x1200
LOD_ADDR = 0x1300
TEX_ADDR = 0x1400
STRIDED_BASE = 0x1600     # level 1 of the strided ladder (stride 0x200)
MIP_STRIDE = 0x200
OUT_TEX = 0x2000
OUT_TLD = 0x2400          # also the TXL record for tex_mip.s
DUMP_SIZE = 0x800
M32 = 0xFFFFFFFF

CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
FAULT_RE = re.compile(r"fault: code=(\d+)")


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def build_data() -> tuple[assembler.AssembledProgram, bytes, bytes]:
    """Return (flat image bytes, emulator constant bank)."""
    prog = assembler.assemble_file(SRC)
    image = bytearray(prog.image())
    if len(image) < TEX_ADDR + 8 * 8 * 4:
        image.extend(b"\0" * (TEX_ADDR + 8 * 8 * 4 - len(image)))

    # 8x8 RGBA8 texture; every texel is distinct.
    for y in range(8):
        for x in range(8):
            off = TEX_ADDR + (y * 8 + x) * 4
            image[off + 0] = (x * 32 + y * 3) & 0xFF
            image[off + 1] = (y * 32 + x * 3) & 0xFF
            image[off + 2] = (x * 16 + y * 16) & 0xFF
            image[off + 3] = 255 - x - y

    uvs = [
        (-0.25, 0.0), (0.0, 0.0), (0.125, 0.125), (0.25, 0.25),
        (0.375, 0.5), (0.5, 0.5), (0.625, 0.75), (0.75, 0.875),
        (0.999, 0.999), (1.0, 1.0), (1.25, -0.5), (-1.0, 1.5),
        (0.1, 0.9), (0.9, 0.1), (0.333, 0.666), (0.777, 0.222),
        (2.75, 0.5), (-3.5, -2.25), (0.02, 0.98), (0.98, 0.02),
        (0.4, 0.6), (0.6, 0.4), (0.05, 0.05), (0.95, 0.95),
        (1.5, 1.5), (-1.5, -1.5), (0.3, 0.7), (0.7, 0.3),
        (0.499, 0.501), (0.501, 0.499), (0.24, 0.76), (0.76, 0.24),
    ]
    for i, (u, v) in enumerate(uvs):
        off = UV_ADDR + i * 8
        struct.pack_into("<II", image, off, f32_bits(u), f32_bits(v))

    for i in range(32):
        x = i % 8
        y = (i * 3) % 8
        struct.pack_into("<ii", image, XY_ADDR + i * 8, x, y)

    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    return prog, bytes(image), bank


def put_desc(image: bytearray, bank: bytearray, *, filt: int, wu: int, wv: int,
             width: int = 8, height: int = 8, pitch: int = 32,
             fmt: int = 0, mip_count: int = 0, mip_stride: int = 0,
             flags: int = 0, base: int = TEX_ADDR) -> None:
    d = bytearray(48)
    struct.pack_into("<QIIIIIIIIII", d, 0, base, width, height, pitch, filt,
                     wu, wv, fmt, mip_count, mip_stride, flags)
    image[DESC_IMAGE:DESC_IMAGE + 48] = d
    bank[DESC_BANK:DESC_BANK + 48] = d


def put_rgba(image: bytearray, addr: int, pitch: int, x: int, y: int,
             r: int, g: int, b: int, a: int) -> None:
    off = addr + y * pitch + 4 * x
    image[off:off + 4] = bytes((r & 0xFF, g & 0xFF, b & 0xFF, a & 0xFF))


def fill_mips(image: bytearray) -> None:
    """Level 0 at TEX_ADDR (8x8, pitch 32); packed and strided ladders above."""
    levels = [(8, 8, 32), (4, 4, 16), (2, 2, 8), (1, 1, 4)]
    off = 0
    for level, (w, h, pitch) in enumerate(levels):
        base = TEX_ADDR + off
        for y in range(h):
            for x in range(w):
                put_rgba(image, base, pitch, x, y,
                         20 + level * 50 + x * 4 + y * 2,
                         200 - level * 40 - x * 3 - y,
                         60 + level * 30 + x * 16 + y * 8,
                         255 - level * 20)
        off += pitch * h
    for level in range(4):
        w = max(1, 8 >> level)
        h = max(1, 8 >> level)
        pitch = w * 4
        base = TEX_ADDR + level * MIP_STRIDE
        for y in range(h):
            for x in range(w):
                put_rgba(image, base, pitch, x, y,
                         240 - level * 50 - x,
                         20 + level * 40 + y,
                         80 + level * 30, 128 + level)


def build_mip_data() -> tuple[assembler.AssembledProgram, bytes, bytes]:
    prog = assembler.assemble_file(MIP_SRC)
    image = bytearray(prog.image())
    need = max(OUT_TEX + DUMP_SIZE, TEX_ADDR + 3 * MIP_STRIDE + 16)
    if len(image) < need:
        image.extend(b"\0" * (need - len(image)))
    fill_mips(image)
    uvs = [(0.0, 0.0), (0.125, 0.125), (0.25, 0.75), (0.5, 0.5),
           (0.75, 0.25), (0.999, 0.999), (0.3, 0.7), (0.9, 0.1)] * 4
    for i, (u, v) in enumerate(uvs[:32]):
        struct.pack_into("<II", image, UV_ADDR + i * 8, f32_bits(u),
                         f32_bits(v))
    lods = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.4, 0.1, 0.9,
            1.1, 1.9, 2.9, 3.9, 0.4, 0.6, 1.4, 1.6, 2.4, 2.6, 0.33, 0.66,
            1.33, 1.66, 2.33, 2.66, 0.05, 0.95, 1.95, 2.95]
    for i, lod in enumerate(lods):
        struct.pack_into("<I", image, LOD_ADDR + i * 8, f32_bits(lod))
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    return prog, bytes(image), bank


def run_emulator(prog, image: bytes, bank: bytearray, *, expect_fault: bool,
                 tld_oob: bool):
    memory = bytearray(0x8000)
    memory[:len(image)] = image
    if tld_oob:
        struct.pack_into("<ii", memory, XY_ADDR, 8, 0)
    result = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1), memory=memory,
                     const=bytes(bank), load_image=False)
    if expect_fault:
        if result.ok:
            raise SystemExit("FAIL emulator did not fault on the negative case")
        return result
    if not result.ok:
        raise SystemExit(f"FAIL emulator faulted: {result.fault}")
    return result


def run_rtl(sim: str, image: bytes, dump: str, tmp: str) -> tuple[int, int, int, str]:
    img = os.path.join(tmp, "tex_sample.img")
    with open(img, "wb") as fh:
        fh.write(image)
    cmd = [sim, "--image", img, "--grid", "1", "--block", "32",
           "--const", hex(CONST_RTL), "--max-cycles", "200000",
           "--dump", dump, "--dump-addr", hex(OUT_TEX),
           "--dump-size", hex(DUMP_SIZE)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse simulator status line")
    status = int(m.group(2), 16)
    f = FAULT_RE.search(out)
    code = int(f.group(1)) if f else -1
    return int(m.group(1)), status, code if proc.returncode != 0 or f else -1, out


def check(name: str, ok: bool, detail: str) -> None:
    if not ok:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def check_srgb_tables() -> None:
    """The Python, C++ and RTL copies of the sRGB ROM must agree exactly."""
    import re
    header = open(os.path.join(ROOT, "sw/vulkan/src/backend/srgb_lut.h"),
                  encoding="utf-8").read()
    hvals = [int(v, 16) for v in re.findall(r"0x([0-9a-fA-F]{8})u", header)]
    rtl = open(os.path.join(ROOT, "hw/src/main/scala/aurora/TextureUnit.scala"),
               encoding="utf-8").read()
    block = rtl.split("val srgbToF32 = VecInit(Seq(", 1)[1].split(").map", 1)[0]
    rvals = [int(v, 16) for v in re.findall(r"0x([0-9a-fA-F]{8})L", block)]
    pyvals = list(srgb.SRGB8_TO_LINEAR_BITS)
    check("sRGB ROM tables agree",
          len(hvals) == len(rvals) == len(pyvals) == 256 and
          hvals == rvals == pyvals,
          "Python/C++/RTL 256-entry decode tables are identical")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        raise SystemExit(f"FAIL simulator not found: {args.sim} "
                         "(run scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)

    prog, base_image, base_bank = build_data()
    cases = [
        ("nearest clamp", dict(filt=0, wu=0, wv=0), False, 0),
        ("nearest repeat", dict(filt=0, wu=1, wv=1), False, 0),
        ("bilinear clamp", dict(filt=1, wu=0, wv=0), False, 0),
        ("bilinear repeat", dict(filt=1, wu=1, wv=1), False, 0),
        ("TLD integer fetch", dict(filt=0, wu=0, wv=0), False, 0),
    ]

    total_cycles = 0
    for name, desc, tld_oob, _ in cases:
        image = bytearray(base_image)
        bank = bytearray(base_bank)
        put_desc(image, bank, **desc)
        ref = run_emulator(prog, bytes(image), bank, expect_fault=tld_oob,
                           tld_oob=bool(tld_oob))
        dump = os.path.join(build, "tex_sample.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
        total_cycles += cycles
        check(name + " RTL completes", status & 0x2 != 0 and status & 0x4 == 0,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        with open(dump, "rb") as fh:
            got = fh.read()
        want = bytes(ref.memory[OUT_TEX:OUT_TEX + DUMP_SIZE])
        if got != want:
            for off in range(0, DUMP_SIZE, 4):
                g = int.from_bytes(got[off:off + 4], "little")
                w = int.from_bytes(want[off:off + 4], "little")
                if g != w:
                    raise SystemExit(
                        f"FAIL {name}: RTL/emulator mismatch at "
                        f"0x{OUT_TEX + off:04x}: {g:08x} != {w:08x}")
        check(name + " exact", True, f"0x{len(got):x} bytes match the fixed model")

    # G6.6c: mip/LOD/trilinear/sRGB differential on the raw TXL/TEX kernel.
    check_srgb_tables()
    mprog, mbase_image, mbase_bank = build_mip_data()
    mip_cases = [
        ("mip nearest selection", dict(filt=0, mip_count=4)),
        ("mip trilinear blend", dict(filt=1, mip_count=4, flags=2)),
        ("mip strided ladder", dict(filt=0, mip_count=4,
                                    mip_stride=MIP_STRIDE)),
        ("mip descriptor LOD bias", dict(filt=0, mip_count=4,
                                         flags=(0x10 << 8))),
        ("sRGB nearest mip decode", dict(filt=0, mip_count=4, fmt=1)),
        ("sRGB trilinear decode", dict(filt=1, mip_count=4, fmt=1, flags=2)),
    ]
    for name, desc in mip_cases:
        image = bytearray(mbase_image)
        bank = bytearray(mbase_bank)
        put_desc(image, bank, wu=0, wv=0, **desc)
        ref = run_emulator(mprog, bytes(image), bank, expect_fault=False,
                           tld_oob=False)
        dump = os.path.join(build, "tex_mip.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
        total_cycles += cycles
        check(name + " RTL completes",
              status & 0x2 != 0 and status & 0x4 == 0,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        with open(dump, "rb") as fh:
            got = fh.read()
        want = bytes(ref.memory[OUT_TEX:OUT_TEX + DUMP_SIZE])
        if got != want:
            for off in range(0, DUMP_SIZE, 4):
                g = int.from_bytes(got[off:off + 4], "little")
                w = int.from_bytes(want[off:off + 4], "little")
                if g != w:
                    raise SystemExit(
                        f"FAIL {name}: RTL/emulator mismatch at "
                        f"0x{OUT_TEX + off:04x}: {g:08x} != {w:08x}")
        check(name + " exact", True,
              f"0x{len(got):x} bytes match the fixed model")

    # Negative mip/format descriptors must fault loudly (code 1).
    bad_mip = [
        ("unsupported integer format", dict(filt=0, fmt=2)),
        ("mip count above 13", dict(filt=0, mip_count=14)),
        ("reserved descriptor flags", dict(filt=0, flags=4)),
        ("unaligned mip stride", dict(filt=0, mip_stride=2)),
    ]
    for name, desc in bad_mip:
        image = bytearray(mbase_image)
        bank = bytearray(mbase_bank)
        put_desc(image, bank, wu=0, wv=0, **desc)
        run_emulator(mprog, bytes(image), bank, expect_fault=True,
                     tld_oob=False)
        dump = os.path.join(build, "tex_mip_bad.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
        total_cycles += cycles
        check(name + " faults", status & 0x4 != 0 and code == 1,
              f"cycles={cycles} status=0x{status:x} fault={code}")

    # Negative cases: TLD (8,0) is out of range; filter=2 is invalid.
    image = bytearray(base_image)
    bank = bytearray(base_bank)
    put_desc(image, bank, filt=0, wu=0, wv=0)
    struct.pack_into("<ii", image, XY_ADDR, 8, 0)
    run_emulator(prog, bytes(image), bank, expect_fault=True, tld_oob=True)
    dump = os.path.join(build, "tex_sample_oob.dump")
    cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
    total_cycles += cycles
    check("TLD out-of-range faults", status & 0x4 != 0 and code == 3,
          f"cycles={cycles} status=0x{status:x} fault={code}")

    image = bytearray(base_image)
    bank = bytearray(base_bank)
    put_desc(image, bank, filt=2, wu=0, wv=0)
    run_emulator(prog, bytes(image), bank, expect_fault=True, tld_oob=False)
    dump = os.path.join(build, "tex_sample_bad.dump")
    cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
    total_cycles += cycles
    check("invalid descriptor faults", status & 0x4 != 0 and code == 1,
          f"cycles={cycles} status=0x{status:x} fault={code}")

    # Non-uniform descriptor offset: the AISA v1 TEX operand is warp-uniform.
    nprog = assembler.assemble_file(NONUNIF_SRC)
    nimage = bytearray(nprog.image())
    if len(nimage) < UV_ADDR + 8 * 32:
        nimage.extend(b"\0" * (UV_ADDR + 8 * 32 - len(nimage)))
    nimage[UV_ADDR:UV_ADDR + 8 * 32] = base_image[UV_ADDR:UV_ADDR + 8 * 32]
    nbank = bytearray(base_bank)
    put_desc(nimage, nbank, filt=0, wu=0, wv=0)
    nmem = bytearray(0x8000)
    nmem[:len(nimage)] = nimage
    nref = emu.run(nprog, grid=(1, 1, 1), block=(32, 1, 1), memory=nmem,
                   const=bytes(nbank), load_image=False)
    if nref.ok or nref.fault.code != 1:
        raise SystemExit("FAIL emulator accepted a non-uniform TEX descriptor")
    dump = os.path.join(build, "tex_nonuniform.dump")
    cycles, status, code, out = run_rtl(args.sim, bytes(nimage), dump, build)
    total_cycles += cycles
    check("non-uniform descriptor faults", status & 0x4 != 0 and code == 1,
          f"cycles={cycles} status=0x{status:x} fault={code}")

    print(f"tex-sim summary: 11 positive cases exact, 7 fault cases, "
          f"cycles={total_cycles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
