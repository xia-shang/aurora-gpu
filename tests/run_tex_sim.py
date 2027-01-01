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
import math
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, astc, bc, emu, srgb  # noqa: E402

SRC = os.path.join(ROOT, "tests/programs/tex_sample.s")
MIP_SRC = os.path.join(ROOT, "tests/programs/tex_mip.s")
GRAD_SRC = os.path.join(ROOT, "tests/programs/tex_grad.s")
ANISO_SRC = os.path.join(ROOT, "tests/programs/tex_aniso.s")
DREF_SRC = os.path.join(ROOT, "tests/programs/tex_dref.s")
TLD_RAWDEPTH_SRC = os.path.join(ROOT, "tests/programs/tex_tld_rawdepth.s")
NONUNIF_SRC = os.path.join(ROOT, "tests/programs/tex_nonuniform.s")
ARRAY_SRC = os.path.join(ROOT, "tests/programs/tex_array.s")
ARRAY_BASIC_SRC = os.path.join(ROOT, "tests/programs/tex_array_basic.s")
ARRAY_DREF_SRC = os.path.join(ROOT, "tests/programs/tex_array_dref.s")
ARRAY_ANISO_SRC = os.path.join(ROOT, "tests/programs/tex_array_aniso.s")
CUBE_SRC = os.path.join(ROOT, "tests/programs/tex_cube.s")
CUBE_BASIC_SRC = os.path.join(ROOT, "tests/programs/tex_cube_basic.s")
CUBE_DREF_SRC = os.path.join(ROOT, "tests/programs/tex_cube_dref.s")
CUBE_TLD_SRC = os.path.join(ROOT, "tests/programs/tex_cube_tld.s")
CUBE_SHADOW_SRC = os.path.join(ROOT, "tests/programs/tex_cube_shadow.s")
ANISO3D_SRC = os.path.join(ROOT, "tests/programs/tex_aniso3d.s")
DESC_IMAGE = 0x1000       # descriptor address in the flat image
DESC_BANK = 0x900         # rb value (const+0x900)
CONST_RTL = 0x700         # --const so 0x700 + 0x900 == DESC_IMAGE
UV_ADDR = 0x1100
XY_ADDR = 0x1200
LOD_ADDR = 0x1300
REF_ADDR = 0x1280
DEPTH_BASES = {12: 0x4200, 13: 0x4300, 14: 0x4000, 15: 0x4100}
TEX_ADDR = 0x1400
STRIDED_BASE = 0x1600     # level 1 of the strided ladder (stride 0x200)
MIP_STRIDE = 0x200
OUT_TEX = 0x2000
OUT_TLD = 0x2400          # also the TXL record for tex_mip.s
GRAD_UV = 0x1100          # {u,v} F32 bits
GRAD_DX = 0x1300          # {ddx_u, ddx_v} F32 bits
GRAD_DY = 0x1400          # {ddy_u, ddy_v} F32 bits
GRAD_DW = 0x1500          # {ddx_w, ddy_w} F32 bits (G6.6p volume/3D)
GRAD_TEX = 0x1800         # packed 8x8..1x1 solid-colour ladder
GRAD_DESC = 0x1000        # first of five 48-byte descriptors in the image
GRAD_BANK = 0x900         # matching constant-bank offsets
GRAD_OUT = 0x2000         # five 16-byte records per lane (80 B/lane)
ANISO_OUT = 0x2000        # one 16-byte record per lane (512 B total)
DUMP_SIZE = 0xC00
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
             flags: int = 0, base: int = TEX_ADDR, layer_count: int = 0,
             desc_image: int = DESC_IMAGE, desc_bank: int = DESC_BANK,
             layer_stride_mode: bool = False) -> None:
    # Low 16 bits of MIP_COUNT hold the mip count (bit 15 selects the
    # additive layer-stride mode where MIP_STRIDE is the absolute layer
    # stride); high 16 bits hold the array layer count (flag bit 7).
    mip_word = ((mip_count & 0x7FFF) |
                (0x8000 if layer_stride_mode else 0) |
                ((layer_count & 0xFFFF) << 16))
    d = bytearray(48)
    struct.pack_into("<QIIIIIIIIII", d, 0, base, width, height, pitch, filt,
                     wu, wv, fmt, mip_word, mip_stride, flags)
    image[desc_image:desc_image + 48] = d
    bank[desc_bank:desc_bank + 48] = d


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




def fill_depth(image: bytearray) -> None:
    """4x4 depth images for R8/R16/D16/D32 at the DEPTH_BASES addresses."""
    for y in range(4):
        for x in range(4):
            raw16 = 1000 + x * 4000 + y * 8000
            image[DEPTH_BASES[12] + y * 4 + x] = (10 + x * 40 + y * 80) & 0xFF
            off = DEPTH_BASES[13] + y * 8 + 2 * x
            struct.pack_into("<H", image, off, raw16)
            off = DEPTH_BASES[14] + y * 8 + 2 * x
            struct.pack_into("<H", image, off, raw16)
            off = DEPTH_BASES[15] + y * 16 + 4 * x
            struct.pack_into("<f", image, off,
                             0.05 + 0.10 * x + 0.20 * y)
    # NaN texel for the unordered compare contract.
    struct.pack_into("<I", image, DEPTH_BASES[15] + 3 * 16 + 4 * 3,
                     0x7FC00000)


def build_dref_data() -> tuple[assembler.AssembledProgram, bytes, bytes]:
    prog = assembler.assemble_file(DREF_SRC)
    image = bytearray(prog.image())
    need = max(OUT_TEX + DUMP_SIZE, max(DEPTH_BASES.values()) + 0x100)
    if len(image) < need:
        image.extend(b"\0" * (need - len(image)))
    uvs = [(0.05, 0.1), (0.2, 0.3), (0.35, 0.5), (0.5, 0.7),
           (0.65, 0.9), (0.8, 0.2), (0.95, 0.6), (0.99, 0.4)] * 4
    refs = [0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 0.333] * 4
    for i, ((u, v), ref) in enumerate(zip(uvs[:32], refs[:32])):
        struct.pack_into("<II", image, UV_ADDR + i * 8, f32_bits(u),
                         f32_bits(v))
        struct.pack_into("<I", image, REF_ADDR + i * 4, f32_bits(ref))
    struct.pack_into("<I", image, REF_ADDR + 6 * 4, 0x7FC00000)  # NaN ref
    fill_depth(image)
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    return prog, bytes(image), bank


ARRAY_TEX = 0x3000
ARRAY_INT = 0x4000
ARRAY_DEPTH = 0x4400
ARRAY_BC = 0x4800
ARRAY_ASTC = 0x4A00
ARRAY_D16 = 0x4B00
LAYER_F = 0x1600
LAYER_I = 0x1680
ARRAY_REF = 0x1700
DX_ADDR = 0x1400
DY_ADDR = 0x1500
# G6.6k cube/cube-array raw differential layout (all within the 0x8000 flat
# emulator image; descriptors at 0x1000, outputs 0x2000..0x2c00).
CUBE_FLAG = 1 << 27
CUBE_XY = 0x1100
CUBE_Z = 0x1200
CUBE_LAYER = 0x1300
CUBE_LOD = 0x1400
CUBE_DX = 0x1500
CUBE_DY = 0x1600
CUBE_REF = 0x1700
CUBE_TEX = 0x3000
CUBE_ARRAY_TEX = 0x4000
CUBE_BC = 0x5000
CUBE_ASTC = 0x5100
CUBE_INT_U = 0x5200
CUBE_INT_I = 0x5400
CUBE_INT_ARRAY_U = 0x5800
CUBE_INT_ARRAY_I = 0x5C00
CUBE_DEPTH = {12: 0x6000, 13: 0x6200, 14: 0x6400, 15: 0x6800}
CUBE_DEPTH_PITCH = {12: 4, 13: 8, 14: 8, 15: 16}
CUBE_STRIDE = 336         # 8x8 + 4x4 + 2x2 RGBA8 packed layer ladder
CUBE_DIRS = [
    (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
    (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, 1.0, 0.0),
    (-1.0, -1.0, 0.0), (1.0, 0.0, 1.0), (1.0, 0.0, -1.0),
    (-1.0, 0.0, 1.0), (-1.0, 0.0, -1.0), (0.0, 1.0, 1.0),
    (0.0, 1.0, -1.0), (0.0, -1.0, 1.0), (0.0, -1.0, -1.0),
    (1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (1.0, -1.0, 1.0),
    (-1.0, 1.0, 1.0), (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0),
    (0.25, 0.5, 0.125), (-2.5, 1.25, 0.75), (0.5, 0.5, 0.25),
    (0.25, 0.5, 0.5), (0.5, 0.25, 0.5), (3.0, 2.0, 1.0),
    (-0.75, -0.5, 1.0), (0.125, 0.25, 0.5),
]
CUBE_LAYERS = [0.0, 1.0, 0.49, 0.5, 1.49, -0.5, 0.75, 1.0] * 4


def array_layer_stride(width: int, height: int, pitch: int, mips: int,
                       bpp: int = 4) -> int:
    total = 0
    for i in range(mips):
        w = max(1, width >> i)
        h = max(1, height >> i)
        p = pitch if i == 0 else w * bpp
        total += p * h
    return total


VOLUME_TEX = 0x3000
VOLUME_INT = 0x4000
VOLUME_SHADOW = 0x4400
VOLUME_DEPTH_PITCH = {12: 4, 13: 8, 14: 8, 15: 16}


def fill_volume_color(image: bytearray) -> None:
    """8x8x4 RGBA8 volume, 3 mips (depths 4,2,1), tightly packed slices."""
    levels = [(8, 8, 4, 32), (4, 4, 2, 16), (2, 2, 1, 8)]
    off = 0
    for mip, (w, h, d, pitch) in enumerate(levels):
        for z in range(d):
            for y in range(h):
                for x in range(w):
                    put_rgba(image, VOLUME_TEX + off + z * pitch * h, pitch,
                             x, y,
                             15 + z * 53 + mip * 17 + x * 7 + y * 3,
                             210 - z * 29 - mip * 9 - x * 5 + y * 11,
                             40 + z * 19 + mip * 23 + x * 13 + y * 2,
                             255 - z * 25 - mip * 10)
        off += pitch * h * d


def fill_volume_int(image: bytearray) -> None:
    for z in range(3):
        lb = VOLUME_INT + z * 64
        for y in range(4):
            for x in range(4):
                put_rgba(image, lb, 16, x, y,
                         10 + z * 70 + x * 11,
                         200 - z * 40 - y * 9,
                         30 + x * 30 + z * 5,
                         250 - z * 20 - y * 3)


def fill_volume_shadow(image: bytearray) -> None:
    for z in range(2):
        lb = VOLUME_SHADOW + z * 16
        for y in range(4):
            for x in range(4):
                image[lb + y * 4 + x] = (
                    (10 + x * 40 + y * 80) if z == 0 else
                    (230 - x * 40 - y * 80)) & 0xFF


def set_volume_w(image: bytearray, vals) -> None:
    vals = list(vals)
    while len(vals) < 32:
        vals = vals * 2
    for i in range(32):
        struct.pack_into("<I", image, LAYER_F + i * 4, f32_bits(vals[i]))


def build_array_data():
    prog = assembler.assemble_file(ARRAY_SRC)
    image = bytearray(prog.image())
    if len(image) < 0x5000:
        image.extend(b"\0" * (0x5000 - len(image)))
    # 8x8 RGBA8, 3 mips, 4 layers at ARRAY_TEX; every layer/mip distinct.
    stride = array_layer_stride(8, 8, 32, 3)
    levels = [(8, 8, 32), (4, 4, 16), (2, 2, 8)]
    for layer in range(4):
        off = 0
        for mip, (w, h, pitch) in enumerate(levels):
            base = ARRAY_TEX + layer * stride + off
            for y in range(h):
                for x in range(w):
                    put_rgba(image, base, pitch, x, y,
                             20 + layer * 53 + mip * 17 + x * 7 + y * 3,
                             210 - layer * 31 - mip * 9 - x * 5 + y * 11,
                             40 + layer * 19 + mip * 23 + x * 13 + y * 2,
                             255 - layer * 20 - mip * 10)
            off += pitch * h
    uvs = [(-0.25, 0.3), (1.25, 0.5), (0.4, -0.2), (0.5, 1.2),
           (0.31, 0.67), (0.62, 0.29), (0.17, 0.53), (0.83, 0.11),
           (0.44, 0.72), (0.55, 0.39), (0.28, 0.81), (0.71, 0.24),
           (0.05, 0.95), (0.95, 0.05), (0.5, 0.5), (0.33, 0.66)] * 2
    for i, (u, v) in enumerate(uvs[:32]):
        struct.pack_into("<II", image, UV_ADDR + i * 8, f32_bits(u),
                         f32_bits(v))
    for i in range(32):
        x = (i * 3) % 8
        y = (i * 5) % 8
        struct.pack_into("<ii", image, XY_ADDR + i * 8, x, y)
    lods = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 0.25, 1.75] * 4
    for i, lod in enumerate(lods[:32]):
        struct.pack_into("<I", image, LOD_ADDR + i * 4, f32_bits(lod))
    layer_f = [0.0, 1.0, 2.0, 3.0, 0.49, 0.5, 1.5, 2.5,
               -0.5, 0.75, 1.49, 2.51, 3.49, 1.0, 2.0, 0.0] * 2
    for i, l in enumerate(layer_f[:32]):
        struct.pack_into("<I", image, LAYER_F + i * 4, f32_bits(l))
        struct.pack_into("<i", image, LAYER_I + i * 4, i % 4)
    # Gradients whose texel-space rho selects LOD 0/0.5/1/1.5/2/2.5/3.
    mags = [0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0]
    for i in range(32):
        struct.pack_into("<II", image, DX_ADDR + i * 8,
                         f32_bits(mags[i % 8]), f32_bits(0.0))
        struct.pack_into("<II", image, DY_ADDR + i * 8,
                         f32_bits(0.0), f32_bits(mags[(i + 3) % 8]))
    # Integer RGBA8 arrays: 4x4, one mip, 3 layers per format at ARRAY_INT.
    for fmt, base in ((2, ARRAY_INT), (3, ARRAY_INT + 0x100)):
        for layer in range(3):
            lb = base + layer * 64
            for y in range(4):
                for x in range(4):
                    put_rgba(image, lb, 16, x, y,
                             10 + layer * 70 + x * 11,
                             200 - layer * 40 - y * 9,
                             30 + x * 30 + layer * 5,
                             250 - layer * 20 - y * 3)
    # R8 depth array: 4x4, 2 layers at ARRAY_DEPTH (16 bytes/layer).
    for layer in range(2):
        lb = ARRAY_DEPTH + layer * 16
        for y in range(4):
            for x in range(4):
                v = (10 + x * 40 + y * 80) if layer == 0 else \
                    (230 - x * 40 - y * 80)
                image[lb + y * 4 + x] = v & 0xFF
    refs = [0.0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 0.333] * 4
    for i, ref in enumerate(refs[:32]):
        struct.pack_into("<I", image, ARRAY_REF + i * 4, f32_bits(ref))
    # BC1 array: 8x8, 2 layers (32 bytes each) at ARRAY_BC.
    for layer in range(2):
        blk = bc1_block(0xF800 if layer == 0 else 0x001F,
                        0x07FF if layer == 0 else 0xFFE0,
                        0xE4E4E4E4 if layer == 0 else 0x9C9C9C9C)
        for by in range(2):
            for bx in range(2):
                off = ARRAY_BC + layer * 32 + by * 16 + bx * 8
                image[off:off + 8] = blk
    # ASTC 4x4 void-extent array: 2 layers of 16 bytes at ARRAY_ASTC.
    for layer in range(2):
        r, g, b, a = (0x30, 0x60, 0x90, 0xFF) if layer == 0 else \
                     (0xC0, 0x90, 0x60, 0x80)
        block = (0x1FC | (1 << 10) | (1 << 11) | (0x1FFF << 12) |
                 (0x1FFF << 25) | (0x1FFF << 38) | (0x1FFF << 51) |
                 ((r * 0x101) << 64) | ((g * 0x101) << 80) |
                 ((b * 0x101) << 96) | ((a * 0x101) << 112))
        image[ARRAY_ASTC + layer * 16:ARRAY_ASTC + layer * 16 + 16] = \
            block.to_bytes(16, "little")
    # D16 array: 4x4, 2 layers (32 bytes per layer at pitch 8).
    for layer in range(2):
        lb = ARRAY_D16 + layer * 32
        for y in range(4):
            for x in range(4):
                v16 = (1000 + x * 4000 + y * 8000) if layer == 0 else \
                      (60000 - x * 4000 - y * 8000)
                struct.pack_into("<H", image, lb + y * 8 + 2 * x, v16)
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    return prog, bytes(image), bank


def make_array_files(src: str) -> tuple[assembler.AssembledProgram, bytes, bytearray]:
    prog = assembler.assemble_file(src)
    image = bytearray(prog.image())
    if len(image) < 0x5000:
        image.extend(b"\0" * (0x5000 - len(image)))
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    return prog, bytes(image), bank


def build_cube_data():
    """Fill cube/cube-array/cube-format test images and per-lane inputs."""
    prog = assembler.assemble_file(CUBE_SRC)
    image = bytearray(prog.image())
    if len(image) < 0x8000:
        image.extend(b"\0" * (0x8000 - len(image)))

    def face_pixel(layer, mip, x, y, c):
        return (17 + layer * 29 + mip * 11 + x * 7 + y * 5 + c * 47) & 0xFF

    for base, layers, tag in ((CUBE_TEX, 6, 0),
                              (CUBE_ARRAY_TEX, 12, 1)):
        for layer in range(layers):
            off = 0
            for mip, (w, h, pitch) in enumerate(
                    [(8, 8, 32), (4, 4, 16), (2, 2, 8)]):
                lb = base + layer * CUBE_STRIDE + off
                cube_i = layer // 6
                face = layer % 6
                for y in range(h):
                    for x in range(w):
                        put_rgba(image, lb, pitch, x, y,
                                 face_pixel(face + cube_i * 6 + tag * 13,
                                            mip, x, y, 0),
                                 face_pixel(face + cube_i * 6 + tag * 13,
                                            mip, x, y, 1),
                                 face_pixel(face + cube_i * 6 + tag * 13,
                                            mip, x, y, 2),
                                 face_pixel(face + cube_i * 6 + tag * 13,
                                            mip, x, y, 3))
                off += pitch * h

    # BC1 8x8 per face (32 bytes/layer).
    for face in range(6):
        blk = bc1_block(0xF800 if (face & 1) == 0 else 0x07E0,
                        0x001F if (face & 2) == 0 else 0xFFFF,
                        0xE4E4E4E4 if face < 3 else 0x9C9C9C9C)
        for by in range(2):
            for bx in range(2):
                off = CUBE_BC + face * 32 + by * 16 + bx * 8
                image[off:off + 8] = blk

    # ASTC 4x4 void-extent per face (16 bytes/layer).
    for face in range(6):
        r, g, b, a = (0x20 + face * 0x25) & 0xFF, \
            (0xE0 - face * 0x1D) & 0xFF, (0x40 + face * 0x13) & 0xFF, \
            (0xFF - face * 5) & 0xFF
        block = (0x1FC | (1 << 10) | (1 << 11) | (0x1FFF << 12) |
                 (0x1FFF << 25) | (0x1FFF << 38) | (0x1FFF << 51) |
                 ((r * 0x101) << 64) | ((g * 0x101) << 80) |
                 ((b * 0x101) << 96) | ((a * 0x101) << 112))
        image[CUBE_ASTC + face * 16:CUBE_ASTC + face * 16 + 16] = \
            block.to_bytes(16, "little")

    # RGBA8 UINT/SINT cube and cube-array faces (4x4, 64 bytes/layer).
    for base, layers in ((CUBE_INT_U, 6), (CUBE_INT_I, 6),
                         (CUBE_INT_ARRAY_U, 12),
                         (CUBE_INT_ARRAY_I, 12)):
        for layer in range(layers):
            lb = base + layer * 64
            for y in range(4):
                for x in range(4):
                    put_rgba(image, lb, 16, x, y,
                             (10 + layer * 13 + x * 11) & 0xFF,
                             (200 - layer * 7 - y * 9) & 0xFF,
                             (30 + x * 17 + layer * 5) & 0xFF,
                             (250 - layer * 3 - y * 5) & 0xFF)

    # Depth cube/cube-array faces for R8/R16/D16/D32 (12 layers, 4x4).
    for fmt, base in CUBE_DEPTH.items():
        pitch = CUBE_DEPTH_PITCH[fmt]
        bpp = 1 if fmt == 12 else (2 if fmt in (13, 14) else 4)
        for layer in range(12):
            lb = base + layer * pitch * 4
            for y in range(4):
                for x in range(4):
                    if bpp == 1:
                        image[lb + y * pitch + x] = (
                            10 + layer * 9 + x * 31 + y * 53) & 0xFF
                    elif bpp == 2:
                        v = (1000 + layer * 1777 + x * 4000 + y * 8000) \
                            & 0xFFFF
                        struct.pack_into("<H", image,
                                         lb + y * pitch + 2 * x, v)
                    else:
                        v = float((layer + 1) * 0.07 +
                                  x * 0.11 + y * 0.09)
                        struct.pack_into("<f", image,
                                         lb + y * pitch + 4 * x, v)

    for i, (x, y, z) in enumerate(CUBE_DIRS[:32]):
        struct.pack_into("<II", image, CUBE_XY + i * 8,
                         f32_bits(x), f32_bits(y))
        struct.pack_into("<I", image, CUBE_Z + i * 4, f32_bits(z))
        struct.pack_into("<I", image, CUBE_LAYER + i * 4,
                         f32_bits(CUBE_LAYERS[i % len(CUBE_LAYERS)]))
    lods = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75,
            2.0, 2.25, 2.5, 2.75, 3.0, 3.4, 0.1, 0.9] * 2
    for i, l in enumerate(lods[:32]):
        struct.pack_into("<I", image, CUBE_LOD + i * 4, f32_bits(l))
    mags = [0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0]
    for i in range(32):
        m = mags[i % 8]
        axis = (i // 8) % 4
        dxu = m if axis == 0 else 0.0
        ddyv = -m if axis == 1 else 0.0
        dxv = m if axis == 2 else 0.0
        ddyu = -m if axis == 3 else 0.0
        struct.pack_into("<II", image, CUBE_DX + i * 8, f32_bits(dxu),
                         f32_bits(dxv))
        struct.pack_into("<II", image, CUBE_DY + i * 8, f32_bits(ddyu),
                         f32_bits(ddyv))
        ref = [0.05, 0.25, 0.5, 0.75, 0.95, 0.33, 0.66, 1.241][i % 8]
        struct.pack_into("<I", image, CUBE_REF + i * 4, f32_bits(ref))

    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    return prog, bytes(image), bank


def bc1_block(c0: int, c1: int, indices: int) -> bytes:
    return struct.pack("<HHI", c0, c1, indices)


def fill_bc_texture(image: bytearray, fmt: int) -> None:
    """Fill an 8x8 BC image at TEX_ADDR (2x2 blocks)."""
    bb = 16 if fmt in (6, 7, 8, 9, 11) else 8
    pitch = 2 * bb
    blocks = {}
    if fmt in (4, 5):
        blocks[(0, 0)] = bc1_block(0xF800, 0x001F, 0xE4E4E4E4)
        blocks[(1, 0)] = bc1_block(0x07E0, 0xFFFF, 0xFFFFFFFF)
        blocks[(0, 1)] = bc1_block(0x8410, 0x8410, 0x39393939)
        blocks[(1, 1)] = bc1_block(0x0000, 0xFFFF, 0x1B1B1B1B)
    else:
        alpha = bytearray(8)
        alpha[0], alpha[1] = 200, 50
        aidx = 0
        for t in range(16):
            aidx |= (t & 7) << (3 * t)
        alpha[2:8] = aidx.to_bytes(6, "little")
        color = bc1_block(0xF800, 0x001F, 0xE4E4E4E4)
        if fmt in (6, 7):
            nib = bytearray(8)
            for i in range(8):
                nib[i] = (0x21 + i * 0x11) & 0xFF
            blocks[(0, 0)] = bytes(nib) + bc1_block(
                0x07E0, 0xFFFF, 0xE4E4E4E4)
        elif fmt in (8, 9):
            blocks[(0, 0)] = bytes(alpha) + color
        elif fmt == 10:
            blocks[(0, 0)] = bytes(alpha)
        elif fmt == 11:
            alpha2 = bytearray(alpha)
            alpha2[0], alpha2[1] = 30, 220
            blocks[(0, 0)] = bytes(alpha) + bytes(alpha2)
        blocks[(1, 0)] = blocks[(0, 0)]
        blocks[(0, 1)] = blocks[(0, 0)]
        blocks[(1, 1)] = blocks[(0, 0)]
    for by in range(2):
        for bx in range(2):
            off = TEX_ADDR + by * pitch + bx * bb
            image[off:off + bb] = blocks[(bx, by)]


def fill_bc1_mips(image: bytearray) -> None:
    """BC1 ladder: 8x8 (32 bytes) then a packed 4x4 block at TEX_ADDR+32."""
    fill_bc_texture(image, 4)
    image[TEX_ADDR + 32:TEX_ADDR + 40] = bc1_block(
        0x07FF, 0xF800, 0xE4E4E4E4)


GRAD_LEVELS = [
    (200, 10, 10, 255), (100, 150, 200, 255),
    (30, 60, 90, 255), (250, 240, 230, 255)]

#: Derivative magnitudes (normalized UV per pixel) whose texel-space rho is
#: 0.5, 1, 1.5, 2, 3, 4, 6 and 8: LOD -1(->0), 0, 0.5, 1, 1.5, 2, 2.5, 3.
GRAD_MAGS = [0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0]


def build_grad_data() -> tuple[assembler.AssembledProgram, bytes, bytes]:
    """G6.6f gradient kernel: five descriptors over one solid mip ladder."""
    prog = assembler.assemble_file(GRAD_SRC)
    image = bytearray(prog.image())
    need = GRAD_OUT + 32 * 5 * 16 + 0x100
    if len(image) < need:
        image.extend(b"\0" * (need - len(image)))

    # Solid-colour packed ladder: 8x8, 4x4, 2x2, 1x1.
    off = 0
    for level, (w, h, pitch) in enumerate(
            [(8, 8, 32), (4, 4, 16), (2, 2, 8), (1, 1, 4)]):
        base = GRAD_TEX + off
        for y in range(h):
            for x in range(w):
                put_rgba(image, base, pitch, x, y, *GRAD_LEVELS[level])
        off += pitch * h

    uvs = [(0.05 + 0.03 * i, 0.9 - 0.025 * i) for i in range(32)]
    for i, (u, v) in enumerate(uvs):
        struct.pack_into("<II", image, GRAD_UV + i * 8, f32_bits(u),
                         f32_bits(v))
        mag = GRAD_MAGS[i % 8]
        axis = (i // 8) % 4
        dxu = mag if axis == 0 else 0.0
        ddyv = -mag if axis == 1 else 0.0
        dxv = mag if axis == 2 else 0.0
        ddyu = -mag if axis == 3 else 0.0
        struct.pack_into("<II", image, GRAD_DX + i * 8, f32_bits(dxu),
                         f32_bits(dxv))
        struct.pack_into("<II", image, GRAD_DY + i * 8, f32_bits(ddyu),
                         f32_bits(ddyv))

    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)

    descs = [
        dict(filt=0, flags=0 | (15 << 23)),
        dict(filt=1, flags=2 | (15 << 23)),
        dict(filt=1, flags=2 | (8 << 8) | (15 << 23)),
        dict(filt=1, flags=2 | ((-8 & 0xFF) << 8) | (15 << 23)),
        dict(filt=1, flags=2 | (1 << 19) | (2 << 23)),
    ]
    for k, desc in enumerate(descs):
        put_desc(image, bank, wu=0, wv=0, width=8, height=8, pitch=32,
                 mip_count=4, base=GRAD_TEX,
                 desc_image=GRAD_DESC + 48 * k, desc_bank=GRAD_BANK + 48 * k,
                 **desc)
    return prog, bytes(image), bank


def grad_sample_mip(desc: int, mag_index: int) -> tuple[int, int]:
    """Expected (mip_a, weight Q16) for the fixed-point G6.6f contract.

    GRAD_MAGS are normalized per-pixel derivatives over an 8-texel ladder,
    so rho = mag * 8 * 65536 in Q16.16."""
    rho = int(round(GRAD_MAGS[mag_index] * 8 * 65536))
    lod_q = _ref_lod_from_rho(rho)
    if desc == 2:              # +0.5 Q4.4 bias
        lod_q += 0x8000
    elif desc == 3:            # -0.5 Q4.4 bias
        lod_q -= 0x8000
    if desc == 4:              # minLod=1, maxLod=2
        lod_q = min(max(lod_q, 1 << 16), 2 << 16)
    else:
        lod_q = min(max(lod_q, 0), 3 << 16)
    if desc == 0:              # nearest mip (no trilinear blend)
        return min((lod_q + 0x8000) >> 16, 3), 0
    a = lod_q >> 16
    frac = lod_q & 0xFFFF
    if a >= 3:
        return 3, 0
    return a, frac


def encode_grad(level: int, weight: int) -> tuple[int, int, int, int]:
    a = int(level)
    ca = GRAD_LEVELS[a]
    if weight == 0 or a >= 3:
        c = ca
    else:
        cb = GRAD_LEVELS[a + 1]
        f = weight
        c = tuple((ca[k] * (65536 - f) + cb[k] * f + 32768) >> 16
                  for k in range(4))
    return tuple(struct.unpack("<I", struct.pack("<f", c[k] / 255.0))[0]
                 for k in range(4))


def build_aniso_data() -> tuple[assembler.AssembledProgram, bytes, bytes]:
    """TEX.GRAD anisotropy kernel over a patterned 4-level ladder."""
    prog = assembler.assemble_file(ANISO_SRC)
    image = bytearray(prog.image())
    need = max(ANISO_OUT + DUMP_SIZE, GRAD_TEX + 0x200)
    if len(image) < need:
        image.extend(b"\0" * (need - len(image)))
    off = 0
    for level, (w, h, pitch) in enumerate(
            [(8, 8, 32), (4, 4, 16), (2, 2, 8), (1, 1, 4)]):
        base = GRAD_TEX + off
        for y in range(h):
            for x in range(w):
                put_rgba(image, base, pitch, x, y,
                         20 + level * 55 + x * 21 + y * 3,
                         210 - level * 35 - x * 5 - y * 17,
                         40 + level * 40 + x * 7 + y * 23,
                         255 - level * 20 - x * 2)
        off += pitch * h
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    return prog, bytes(image), bank


# Derivative scenarios for the raw TEX.GRAD anisotropy cases:
# (ddx_u, ddx_v, ddy_u, ddy_v).  On the 8x8 level these cover U/V-major,
# ratio tiers, isotropic, rank-1 diagonal and rotated covariance footprints.
ANISO_DERIVS = [
    (0.125, 0.0, 0.0, 0.03125),    # U-major, ratio 4
    (0.0, 0.125, 0.03125, 0.0),    # V-major, ratio 4
    (0.125, 0.0, 0.0, 0.0625),     # U-major, ratio 2
    (0.0, 0.125, 0.0625, 0.0),     # V-major, ratio 2
    (0.125, 0.0, 0.0, 0.125),      # isotropic -> 1 tap
    (0.125, 0.125, 0.125, 0.125),  # rank-1 diagonal -> max taps at 45 deg
    (0.125, 0.03125, 0.125, 0.03125),  # diagonal rank-1 mix
    (0.125, 0.0, 0.0, 0.0),        # zero minor axis -> sampler maximum
    (0.25, 0.25, 0.0, 0.5),        # rotated covariance with nonzero minor
    (0.25, 0.25, 0.0, 0.0),        # 45-degree rank-1 -> max taps rotated
    (0.25, -0.25, 0.0, 0.0),       # -45-degree rank-1 (negative sin/xy)
]


def fill_aniso_lanes(image: bytearray, derivs, uvs=None, scale=1.0):
    """Fill 32 lane UVs and derivatives (scenario cycles every 8 lanes)."""
    if uvs is None:
        uvs = [(0.31, 0.67), (0.63, 0.29), (0.47, 0.81), (0.83, 0.43)]
    for i in range(32):
        u, v = uvs[i % len(uvs)]
        struct.pack_into("<II", image, GRAD_UV + i * 8, f32_bits(u),
                         f32_bits(v))
        dxu, dxv, dyu, dyv = derivs[i % len(derivs)]
        struct.pack_into("<II", image, GRAD_DX + i * 8,
                         f32_bits(dxu * scale), f32_bits(dxv * scale))
        struct.pack_into("<II", image, GRAD_DY + i * 8,
                         f32_bits(dyu * scale), f32_bits(dyv * scale))


# Independent integer contract used by the directed raw-anisotropy check.
ANISO_CAP = 0x7FFFFFFF


def _ref_deriv_mag(bits: int) -> int:
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        return 0 if frac else 0x400000
    mant = frac if exp == 0 else (frac | 0x800000)
    shift = -133 if exp == 0 else exp - 134
    val = mant << shift if shift >= 0 else mant >> -shift
    return min(val, 0x400000)


def _ref_scaled_signed(bits: int, dim: int) -> int:
    v = min(_ref_deriv_mag(bits) * dim, ANISO_CAP)
    return -v if ((bits >> 31) and v != 0) else v


def _ref_ellipse(a: int, b: int, c: int, d: int,
                 max_aniso: int) -> tuple[int, int, int, int]:
    xx = min((a * a + c * c) >> 16, ANISO_CAP)
    yy = min((b * b + d * d) >> 16, ANISO_CAP)
    xy = max(-ANISO_CAP, min(ANISO_CAP, (a * b + c * d) >> 16))

    def qm(u: int, v: int) -> int:
        return min((u * v) >> 16, ANISO_CAP)

    dx = abs(xx - yy)
    term2 = min(qm(abs(xy), abs(xy)) * 4, ANISO_CAP)
    disc_sq = min(qm(dx, dx) + term2, ANISO_CAP)
    disc = min(math.isqrt(disc_sq << 16), 0xFFFFFFFF)
    lam_max = min((xx + yy + disc) >> 1, 0xFFFFFFFF)
    lam_min = (min((xx + yy - disc) >> 1, 0xFFFFFFFF)
               if xx + yy > disc else 0)
    minor_len = min(math.isqrt(lam_min << 16), 0xFFFFFFFF)
    if max_aniso <= 1 or lam_max == 0:
        taps = 1
    elif lam_min == 0:
        taps = max_aniso
    elif max_aniso >= 8 and lam_max >= 64 * lam_min:
        taps = 8
    elif max_aniso >= 4 and lam_max >= 16 * lam_min:
        taps = 4
    elif max_aniso >= 2 and lam_max >= 4 * lam_min:
        taps = 2
    else:
        taps = 1
    vx = lam_max - yy if lam_max > yy else 0
    vy = xy
    if vx == 0 and vy == 0:
        return taps, 65536, 0, minor_len
    len_sq = min(qm(vx, vx) + qm(abs(vy), abs(vy)), ANISO_CAP)
    vlen = min(math.isqrt(len_sq << 16), 0xFFFFFFFF)
    if vlen == 0:
        return taps, 65536, 0, minor_len
    cos_q = min((vx << 16) // vlen, 65536)
    sin_abs = min((abs(vy) << 16) // vlen, 65536)
    return taps, cos_q, (-sin_abs if vy < 0 else sin_abs), minor_len


_REF_LOG2_Q16 = [
    0, 736, 1466, 2190, 2909, 3623, 4331, 5034, 5732, 6425, 7112, 7795,
    8473, 9146, 9814, 10477, 11136, 11791, 12440, 13086, 13727, 14363, 14996, 15624,
    16248, 16868, 17484, 18096, 18704, 19308, 19909, 20505, 21098, 21687, 22272, 22854,
    23433, 24007, 24579, 25146, 25711, 26272, 26830, 27384, 27936, 28484, 29029, 29571,
    30109, 30645, 31178, 31707, 32234, 32758, 33279, 33797, 34312, 34825, 35334, 35841,
    36346, 36847, 37346, 37842, 38336, 38827, 39316, 39802, 40286, 40767, 41246, 41722,
    42196, 42667, 43137, 43603, 44068, 44530, 44990, 45448, 45904, 46357, 46809, 47258,
    47705, 48150, 48593, 49034, 49472, 49909, 50344, 50776, 51207, 51636, 52063, 52488,
    52911, 53332, 53751, 54169, 54584, 54998, 55410, 55820, 56229, 56635, 57040, 57443,
    57845, 58245, 58643, 59039, 59434, 59827, 60219, 60609, 60997, 61384, 61769, 62152,
    62534, 62915, 63294, 63671, 64047, 64421, 64794, 65166, 65536,
]


def _ref_lod_from_rho(rho: int) -> int:
    if rho == 0:
        return -(128 << 16)
    msb = rho.bit_length() - 1
    shift = msb - 16
    norm = rho >> shift if shift >= 0 else ((rho << -shift) & 0x1FFFF)
    x = norm - (1 << 16)
    idx = x >> 9
    rem = x & 0x1FF
    base = _REF_LOG2_Q16[idx]
    diff = _REF_LOG2_Q16[idx + 1] - base
    frac = base + ((diff * rem + 256) >> 9)
    if frac > 65535:
        frac = 65535
    return shift * 65536 + frac


def _ref_aniso_volume(a: int, b: int, c: int, d: int, e: int, f: int,
                      max_aniso: int, budget: int) -> tuple[int, int, int, int, int, int]:
    """Independent mirror of backend.hpp texture_aniso_volume()."""
    taps, cos_q, sin_q, minor_len = _ref_ellipse(a, b, c, d, max_aniso)
    wlen = min(max(abs(e), abs(f)), ANISO_CAP)
    wt = 1
    if max_aniso > 1 and wlen != 0:
        if minor_len == 0:
            wt = max_aniso
        elif max_aniso >= 8 and wlen >= 8 * minor_len:
            wt = 8
        elif max_aniso >= 4 and wlen >= 4 * minor_len:
            wt = 4
        elif max_aniso >= 2 and wlen >= 2 * minor_len:
            wt = 2
    wt = min(wt, budget)
    uv = max(1, min(taps, max(1, budget // wt)))
    minor = min(minor_len, wlen) if wlen != 0 else minor_len
    return uv, wt, uv * wt, cos_q, sin_q, minor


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


def check_bc_decode() -> None:
    """Directed checks pin the exact BC1..BC5 integer decode contract."""
    four = bc1_block(0xF800, 0x001F, 0xE4E4E4E4)
    want = [(255, 0, 0, 255), (0, 0, 255, 255), (170, 0, 85, 255),
            (85, 0, 170, 255)]
    got = [bc.decode(4, four, t) for t in range(4)]
    check("BC1 four-colour decode", got == want,
          "endpoints 0xF800/0x001F expand and interpolate as (2*c0+c1)/3")

    three = bc1_block(0x8410, 0x8410, 0x39393939)
    got = [bc.decode(4, three, t) for t in range(4)]
    check("BC1 three-colour transparency",
          got[2] == (0, 0, 0, 0) and got[3] == (132, 130, 132, 255),
          "index 3 in three-colour mode is transparent black; index 0 keeps "
          "the endpoint")

    alpha = bytearray(8)
    alpha[0], alpha[1] = 200, 50
    aidx = 0
    for t in range(16):
        aidx |= (t & 7) << (3 * t)
    alpha[2:8] = aidx.to_bytes(6, "little")
    color = bc1_block(0xF800, 0x001F, 0xE4E4E4E4)
    got = [bc.decode(8, bytes(alpha) + color, t)[3] for t in range(3)]
    check("BC3 alpha table", got == [200, 50, (6 * 200 + 50) // 7],
          "8-value alpha endpoints use truncating /7 interpolation")

    nib = bytes([0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0F])
    bc2 = nib + bc1_block(0xF800, 0x001F, 0)
    check("BC2 nibble alpha", bc.decode(6, bc2, 0)[3] == 17,
          "four-bit alpha expands as a*17")

    bc4 = bc.decode(10, bytes(alpha), 0)
    bc5 = bc.decode(11, bytes(alpha) + bytes(alpha), 2)
    check("BC4/BC5 channel mapping",
          bc4 == (200, 0, 0, 255) and bc5 == (178, 178, 0, 255),
          "BC4 writes R, BC5 writes R/G from two alpha blocks")


ASTC_HDR = os.path.join(ROOT, "tests/astc_test_blocks.h")


def load_astc_blocks():
    """Parse the directed spec-derived ASTC blocks shared with the C++ TBs."""
    import re
    text = open(ASTC_HDR, encoding="utf-8").read()
    pat = re.compile(
        r'\{"([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*"([0-9a-f]+)",'
        r'\s*(true|false)\}')
    out = []
    for m in pat.finditer(text):
        name, fmt, bw, bh, hx, neg = m.groups()
        out.append((name, int(fmt), int(bw), int(bh), bytes.fromhex(hx),
                    neg == "true"))
    return out


def fill_astc_block(image: bytearray, block: bytes) -> None:
    image[TEX_ADDR:TEX_ADDR + 16] = block


def check_astc_decode() -> None:
    """Directed checks pin the bounded ASTC LDR integer decode contract."""
    # Void-extent: 4x4 LDR constant colour with all-ones ignored extent.
    vb = (0x1FC | (1 << 10) | (1 << 11) | (0x1FFF << 12) | (0x1FFF << 25) |
          (0x1FFF << 38) | (0x1FFF << 51) | (0x1234 << 64) |
          (0x5678 << 80) | (0x9ABC << 96) | (0xDEF0 << 112))
    got = astc.decode(16, vb.to_bytes(16, "little"), 2, 3)
    check("ASTC void-extent decode", got == (0x12, 0x56, 0x9A, 0xDE),
          "UNORM16 colour top bytes decode to RGBA8")

    # Single-partition CEM8 direct: all-zero and all-max weights.
    z = bytes.fromhex("530015903db865e00100000000000000")
    check("ASTC CEM8 all-zero weights",
          astc.decode(16, z, 0, 0) == (10, 30, 50, 255),
          "raw weight 0 selects endpoint e0 exactly")
    mx = bytes.fromhex("530015903db865e00100ffffffffffff")
    check("ASTC CEM8 all-up weights",
          astc.decode(16, mx, 3, 3) == (200, 220, 240, 255),
          "max weight 64 selects endpoint e1 exactly")

    # sRGB endpoint expansion differs from linear bit replication when 0<w<64.
    mixed = None
    for name, _fmt, _bw, _bh, blk, neg in load_astc_blocks():
        if name == "cem8_mixed_4x4":
            mixed = blk
    if mixed is not None:
        lin = astc.decode(16, mixed, 2, 0)
        srgb = astc.decode(17, mixed, 2, 0)
        check("ASTC sRGB endpoint expansion",
              lin == (49, 221, 181, 255) and
              srgb == (50, 220, 180, 255),
              "sRGB RGB endpoints use (c<<8)|0x80 instead of bit replication")

    # G6.6r.2: 3-partition, bounded non-standard footprints and the opt-in
    # bounded HDR profile decode to exact shared integer bytes.
    by_name = {b[0]: b for b in load_astc_blocks()}
    if "three_part_4x4" in by_name:
        _n, fmt, _bw, _bh, blk, _neg = by_name["three_part_4x4"]
        check("ASTC 3-partition decode",
              astc.decode(fmt, blk, 0, 0) == (153, 0, 97, 255),
              "3-partition block selects partition 0 CEM0 exactly")
        _n, sf, _bw, _bh, sblk, _neg = by_name["three_part_4x4_srgb"]
        check("ASTC 3-partition sRGB decode",
              astc.decode(sf, sblk, 0, 0) == (153, 0, 97, 255),
              "3-partition sRGB block decodes via the shared protocol")
    if "cem8_mixed_4x4" in by_name:
        _n, _f, _bw, _bh, mixed_blk, _neg = by_name["cem8_mixed_4x4"]
        check("ASTC non-standard footprint dimensions",
              astc.block_dims(44) == (6, 4) and
              astc.block_dims(59) == (11, 11),
              "8 bounded non-standard footprints map to distinct block dims")
        # Width 7/9/11 change the infill scale, so pixel decode differs from
        # the 4x4 footprint on the same block bytes.
        check("ASTC non-standard footprint infill",
              astc.decode(48, mixed_blk, 4, 3) !=
              astc.decode(16, mixed_blk, 0, 0),
              "non-standard footprint uses its own Dw/Dh infill scaling")
    for hname in ("hdr_cem2_4x4", "hdr_cem3_4x4", "hdr_cem7_4x4",
                  "hdr_cem11_4x4", "hdr_cem14_4x4", "hdr_cem15_4x4",
                  "hdr_cem15_alpha_4x4", "hdr_void_4x4"):
        if hname not in by_name:
            continue
        _n, hfmt, _bw, _bh, hblk, _neg = by_name[hname]
        try:
            astc.decode(hfmt, hblk, 0, 0)
            ldr_reject = False
        except astc.AstcError:
            ldr_reject = True
        check(f"ASTC HDR-block LDR rejection {hname}", ldr_reject,
              "HDR blocks reject when hdr=False")
        astc.decode(hfmt, hblk, 0, 0, hdr=True)
    if "hdr_void_4x4" in by_name:
        _n, hfmt, _bw, _bh, hblk, _neg = by_name["hdr_void_4x4"]
        check("ASTC HDR void-extent decode",
              astc.decode(hfmt, hblk, 0, 0, hdr=True) == (255, 128, 64, 0),
              "FP16 void-extent colours saturate/round to UNORM8")
    if "four_part_shared_4x4" in by_name:
        _n, ffmt, _bw, _bh, fblk, _neg = by_name["four_part_shared_4x4"]
        check("ASTC 4-partition shared CEM decode",
              astc.decode(ffmt, fblk, 0, 0) == (20, 20, 20, 255) and
              astc.decode(ffmt, fblk, 0, 1) == (201, 201, 201, 255),
              "all four partitions select per-texel endpoints")
    if "four_part_class_4x4" in by_name:
        _n, ffmt, _bw, _bh, fblk, _neg = by_name["four_part_class_4x4"]
        check("ASTC 4-partition class/M CEM decode",
              astc.decode(ffmt, fblk, 0, 1) == (85, 85, 85, 170) and
              astc.decode(ffmt, fblk, 1, 1) == (230, 230, 230, 247),
              "class bits and M bits decode CEM0/1/4/5 per partition")
    if "hdr_four_part_4x4" in by_name:
        _n, ffmt, _bw, _bh, fblk, _neg = by_name["hdr_four_part_4x4"]
        check("ASTC 4-partition HDR profile decode",
              astc.decode(ffmt, fblk, 2, 1, hdr=True) == (46, 46, 46, 255)
              and astc.decode(ffmt, fblk, 0, 1, hdr=True) ==
              (255, 255, 255, 255),
              "HDR-profile flag supports four-partition endpoint modes")
    # Every negative directed block is rejected deterministically.
    negs = [b for b in load_astc_blocks() if b[5]]
    for name, fmt, bw, bh, blk, _neg in negs:
        try:
            astc.decode(fmt, blk, 0, 0)
            ok = False
        except astc.AstcError:
            ok = True
        check(f"ASTC negative {name}", ok,
              "out-of-subset/illegal block raises AstcError")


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
        # VK_EXT_sampler_filter_minmax: MIN/MAX reduction in bits 16..17 when
        # compare is disabled (nearest identity and 2x2 linear footprints).
        ("nearest MIN reduction", dict(filt=0, wu=0, wv=0,
                                       flags=1 << 16), False, 0),
        ("nearest MAX reduction", dict(filt=0, wu=0, wv=0,
                                       flags=2 << 16), False, 0),
        ("bilinear MIN reduction", dict(filt=1, wu=2, wv=2,
                                        flags=1 << 16), False, 0),
        ("bilinear MAX reduction", dict(filt=1, wu=2, wv=2,
                                        flags=2 << 16), False, 0),
        ("sRGB bilinear MIN reduction", dict(filt=1, wu=0, wv=0, fmt=1,
                                             flags=1 << 16), False, 0),
        ("RGBA8_UINT nearest MAX reduction",
         dict(filt=0, wu=0, wv=0, fmt=2, flags=2 << 16), False, 0),
        ("TLD integer fetch", dict(filt=0, wu=0, wv=0), False, 0),
        # G6.6d: address modes and integer formats on the RGBA8 image.
        ("mirrored repeat nearest", dict(filt=0, wu=2, wv=2), False, 0),
        ("mirrored repeat bilinear", dict(filt=1, wu=2, wv=2), False, 0),
        # MIRROR_CLAMP_TO_EDGE: |x| mirror once then clamp to the edge.
        ("mirror clamp nearest", dict(filt=0, wu=4, wv=4), False, 0),
        ("mirror clamp bilinear", dict(filt=1, wu=4, wv=4), False, 0),
        ("mirror clamp RGBA8_UINT nearest",
         dict(filt=0, wu=4, wv=4, fmt=2), False, 0),
        ("mirror clamp RGBA8_SINT nearest",
         dict(filt=0, wu=4, wv=4, fmt=3), False, 0),
        ("clamp to transparent border", dict(filt=0, wu=3, wv=3), False, 0),
        ("clamp to opaque black border",
         dict(filt=0, wu=3, wv=3, flags=1 << 2), False, 0),
        ("clamp to opaque white border",
         dict(filt=0, wu=3, wv=3, flags=2 << 2), False, 0),
        ("RGBA8_UINT nearest sample", dict(filt=0, wu=0, wv=0, fmt=2),
         False, 0),
        ("RGBA8_SINT nearest sample", dict(filt=0, wu=0, wv=0, fmt=3),
         False, 0),
        ("RGBA8_UINT transparent border",
         dict(filt=0, wu=3, wv=3, fmt=2), False, 0),
        ("RGBA8_SINT opaque black border",
         dict(filt=0, wu=3, wv=3, fmt=3, flags=1 << 2), False, 0),
        ("RGBA8_SINT opaque white border",
         dict(filt=0, wu=3, wv=3, fmt=3, flags=2 << 2), False, 0),
    ]

    total_cycles = 0
    positive = 0
    faults = 0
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
        positive += 1

    # G6.6d: BC1..BC5 compressed-image differential (TEX + TLD per lane).
    bc_cases = [
        ("BC1 nearest", 4, dict(filt=0)),
        ("BC1 bilinear", 4, dict(filt=1)),
        ("BC1 bilinear MIN reduction", 4, dict(filt=1, flags=1 << 16)),
        ("BC1 bilinear MAX reduction", 4, dict(filt=1, flags=2 << 16)),
        ("BC1 sRGB nearest", 5, dict(filt=0)),
        ("BC2 nearest", 6, dict(filt=0)),
        ("BC2 bilinear", 6, dict(filt=1)),
        ("BC3 nearest", 8, dict(filt=0)),
        ("BC3 bilinear", 8, dict(filt=1)),
        ("BC3 sRGB nearest", 9, dict(filt=0)),
        ("BC4 nearest", 10, dict(filt=0)),
        ("BC5 nearest", 11, dict(filt=0)),
    ]
    for name, fmt, desc in bc_cases:
        image = bytearray(base_image)
        bank = bytearray(base_bank)
        fill_bc_texture(image, fmt)
        bb = 16 if fmt in (6, 7, 8, 9, 11) else 8
        put_desc(image, bank, wu=0, wv=0, fmt=fmt, pitch=2 * bb, **desc)
        ref = run_emulator(prog, bytes(image), bank, expect_fault=False,
                           tld_oob=False)
        dump = os.path.join(build, "tex_bc.dump")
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
        positive += 1

    # G6.6h: ASTC LDR differential on the raw TEX/TLD kernel.  Directed
    # blocks cover void-extent, 4x4/6x6/8x8, single/two partitions, dual
    # plane, sRGB, endpoint modes and key weight ranges; every negative block
    # must fault deterministically (code 1).
    astc_blocks = load_astc_blocks()
    astc_positive = [
        "void_4x4", "void_ext_6x6", "cem8_zero_4x4", "cem8_mixed_4x4",
        "cem8_mixed_4x4_srgb", "cem12_dualplane_4x4", "cem5_4x4",
        "cem9_4x4", "cem13_4x4", "two_part_sel0_4x4",
        "two_part_sel1_4x4", "two_part_dualplane_4x4", "cem8_6x6",
        "cem8_6x6_srgb", "cem12_6x6_grid5", "cem8_8x8_grid4",
        "cem8_8x8_grid4_srgb", "cem12_8x8_dual", "luma8_8x8_grid4_p1",
        # G6.6r.2: 3-partition, bounded non-standard footprints, HDR profile.
        "three_part_4x4", "three_part_alt_4x4", "three_part_4x4_srgb",
        "three_part_6x4", "fp_6x4_cem8_44", "fp_4x6_srgb_cem8_47",
        "fp_7x5_cem8_48", "fp_8x7_srgb_cem8_51", "fp_9x8_cem8_52",
        "fp_9x9_cem8_54", "fp_11x9_srgb_cem8_57", "fp_11x11_cem8_58",
        "hdr_cem2_4x4", "hdr_cem3_4x4", "hdr_cem7_4x4", "hdr_cem11_4x4",
        "hdr_cem14_4x4", "hdr_cem15_4x4", "hdr_void_4x4",
        # G6.6r.3: four partitions (shared, class/M, HDR profile, 6x4).
        "four_part_shared_4x4", "four_part_shared_4x4_srgb",
        "four_part_class_4x4", "four_part_shared_6x4", "hdr_four_part_4x4",
    ]
    by_name = {b[0]: b for b in astc_blocks}
    astc_cases = []
    for nm in astc_positive:
        if nm in by_name:
            name, fmt, bw, bh, blk, _neg = by_name[nm]
            desc = dict(filt=0)
            if name.startswith("hdr_"):
                desc["flags"] = 1 << 31
            astc_cases.append((name, name, fmt, bw, bh, blk, dict(desc)))
            if nm in ("cem8_mixed_4x4", "cem12_dualplane_4x4",
                      "cem8_8x8_grid4", "hdr_void_4x4",
                      "four_part_class_4x4"):
                bdesc = dict(desc)
                bdesc["filt"] = 1
                astc_cases.append((name + " bilinear", name, fmt, bw, bh,
                                   blk, bdesc))
    for cname, bname, fmt, bw, bh, blk, desc in astc_cases:
        image = bytearray(base_image)
        bank = bytearray(base_bank)
        fill_astc_block(image, blk)
        for i in range(32):
            x = i % bw
            y = (i // bw) % bh
            struct.pack_into("<ii", image, XY_ADDR + i * 8, x, y)
        put_desc(image, bank, wu=0, wv=0, width=bw, height=bh,
                 pitch=16, fmt=fmt, **desc)
        ref = run_emulator(prog, bytes(image), bank, expect_fault=False,
                           tld_oob=False)
        dump = os.path.join(build, "tex_astc.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump,
                                            build)
        total_cycles += cycles
        check(cname + " RTL completes",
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
                        f"FAIL {cname}: RTL/emulator mismatch at "
                        f"0x{OUT_TEX + off:04x}: {g:08x} != {w:08x}")
        check(cname + " exact", True,
              f"0x{len(got):x} bytes match the fixed model")
        positive += 1

    for name, fmt, bw, bh, blk, neg in astc_blocks:
        if not neg:
            continue
        image = bytearray(base_image)
        bank = bytearray(base_bank)
        fill_astc_block(image, blk)
        for i in range(32):
            struct.pack_into("<ii", image, XY_ADDR + i * 8, 0, 0)
            struct.pack_into("<II", image, UV_ADDR + i * 8,
                             f32_bits(0.0), f32_bits(0.0))
        put_desc(image, bank, wu=0, wv=0, width=bw, height=bh,
                 pitch=16, fmt=fmt, filt=0)
        run_emulator(prog, bytes(image), bank, expect_fault=True,
                     tld_oob=False)
        dump = os.path.join(build, "tex_astc_bad.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump,
                                            build)
        total_cycles += cycles
        check(f"ASTC negative {name} faults",
              status & 0x4 != 0 and code == 1,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        faults += 1

    # G6.6c: mip/LOD/trilinear/sRGB differential on the raw TXL/TEX kernel.
    check_srgb_tables()
    check_bc_decode()
    check_astc_decode()
    mprog, mbase_image, mbase_bank = build_mip_data()
    mip_cases = [
        ("mip nearest selection", dict(filt=0, mip_count=4,
                                       flags=15 << 23)),
        ("mip trilinear blend", dict(filt=1, mip_count=4,
                                     flags=2 | (15 << 23))),
        ("mip strided ladder", dict(filt=0, mip_count=4,
                                    flags=15 << 23,
                                    mip_stride=MIP_STRIDE)),
        ("mip descriptor LOD bias", dict(filt=0, mip_count=4,
                                         flags=(0x10 << 8) | (15 << 23))),
        ("sRGB nearest mip decode", dict(filt=0, mip_count=4, fmt=1,
                                         flags=15 << 23)),
        ("sRGB trilinear decode", dict(filt=1, mip_count=4, fmt=1,
                                       flags=2 | (15 << 23))),
        ("aniso 1x nearest", dict(filt=0, mip_count=1, wu=0, wv=0,
                                  flags=0)),
        ("aniso 2x nearest", dict(filt=0, mip_count=1, wu=0, wv=0,
                                  flags=1 << 4)),
        ("aniso 4x nearest repeat", dict(filt=0, mip_count=1, wu=1, wv=1,
                                         flags=2 << 4)),
        ("aniso 2x linear", dict(filt=1, mip_count=1, wu=0, wv=0,
                                 flags=1 << 4)),
        ("aniso 4x linear", dict(filt=1, mip_count=1, wu=0, wv=0,
                                 flags=2 << 4)),
        ("aniso 4x border white", dict(filt=0, mip_count=1, wu=3, wv=3,
                                       flags=(2 << 4) | (2 << 2))),
        ("mip mirror clamp trilinear",
         dict(filt=1, mip_count=4, wu=4, wv=4,
              flags=2 | (15 << 23))),
        ("aniso 2x trilinear", dict(filt=1, mip_count=4,
                                    flags=2 | (1 << 4) | (15 << 23))),
        ("aniso 4x trilinear", dict(filt=1, mip_count=4,
                                    flags=2 | (2 << 4) | (15 << 23))),
        # MIN/MAX reduction with mip selection and linear mipmap blending
        # (including nearest-filter footprints across mip levels).
        ("mip nearest MIN reduction", dict(filt=0, mip_count=4,
                                           flags=(1 << 16) | (15 << 23))),
        ("mip nearest MAX reduction", dict(filt=0, mip_count=4,
                                           flags=(2 << 16) | (15 << 23))),
        ("mip trilinear MIN reduction", dict(filt=1, mip_count=4,
                                             flags=2 | (1 << 16) | (15 << 23))),
        ("mip trilinear MAX reduction", dict(filt=1, mip_count=4,
                                             flags=2 | (2 << 16) | (15 << 23))),
        ("mip nearest-filter linear-mip MIN",
         dict(filt=0, mip_count=4,
              flags=2 | (1 << 16) | (15 << 23))),
        ("aniso 4x linear MIN reduction",
         dict(filt=1, mip_count=1, wu=0, wv=0, flags=(2 << 4) | (1 << 16))),
        ("aniso 4x linear MAX reduction",
         dict(filt=1, mip_count=1, wu=0, wv=0, flags=(2 << 4) | (2 << 16))),
        # Multi-mip integer RGBA8 UINT/SINT: nearest filtering with nearest
        # mipmapMode selects the mip via the existing TEX/TXL path; TEX stays
        # level 0 and TXL follows the per-lane explicit Lod.
        ("integer RGBA8_UINT TXL mip ladder",
         dict(filt=0, mip_count=4, fmt=2, flags=15 << 23)),
        ("integer RGBA8_SINT TXL mip ladder",
         dict(filt=0, mip_count=4, fmt=3, flags=15 << 23)),
    ]
    for name, desc in mip_cases:
        image = bytearray(mbase_image)
        bank = bytearray(mbase_bank)
        kw = dict(wu=0, wv=0)
        kw.update(desc)
        put_desc(image, bank, **kw)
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
        positive += 1

    # G6.6f: implicit LOD from the fragment UV gradients.  Five descriptors
    # over one solid-colour 8x8..1x1 ladder: nearest, trilinear, +0.5 and
    # -0.5 Q4.4 bias, and a minLod=1/maxLod=2 clamp.  The kernel stores five
    # RGBA records per lane, so the whole mip selection is word-exact.
    gprog, gbase_image, gbase_bank = build_grad_data()
    image = bytearray(gbase_image)
    bank = bytearray(gbase_bank)
    ref = run_emulator(gprog, bytes(image), bank, expect_fault=False,
                       tld_oob=False)
    dump = os.path.join(build, "tex_grad.dump")
    cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
    total_cycles += cycles
    check("implicit LOD RTL completes",
          status & 0x2 != 0 and status & 0x4 == 0,
          f"cycles={cycles} status=0x{status:x} fault={code}")
    with open(dump, "rb") as fh:
        got = fh.read()
    want = bytes(ref.memory[GRAD_OUT:GRAD_OUT + DUMP_SIZE])
    if got != want:
        for off in range(0, DUMP_SIZE, 4):
            g = int.from_bytes(got[off:off + 4], "little")
            w = int.from_bytes(want[off:off + 4], "little")
            if g != w:
                raise SystemExit(
                    f"FAIL implicit LOD: RTL/emulator mismatch at "
                    f"0x{GRAD_OUT + off:04x}: {g:08x} != {w:08x}")
    check("implicit LOD exact", True,
          f"0x{len(got):x} bytes match the fixed model")

    # Independent directed check of the documented LOD/mip contract: the
    # expected record is derived from GRAD_MAGS and the descriptor bias/clamp,
    # not from the emulator.
    names = ["nearest", "trilinear", "+0.5 bias", "-0.5 bias", "min/max clamp"]
    for desc in range(5):
        for lane in range(32):
            level, weight = grad_sample_mip(desc, lane % 8)
            exp = encode_grad(level, weight)
            off = lane * 80 + desc * 16
            words = struct.unpack_from("<IIII", got, off)
            if words != exp:
                raise SystemExit(
                    f"FAIL implicit LOD {names[desc]} lane {lane}: "
                    f"{words} != {exp} (mip {level} weight {weight})")
    check("implicit LOD directed mip levels", True,
          "nearest 0/1/2/3, trilinear 0.5/1.5/2.5, +0.5 and -0.5 bias, "
          "minLod=1/maxLod=2 clamp all match the fixed-point contract")
    positive += 1

    # A descriptor with minLod > maxLod must fault at decode.
    image = bytearray(gbase_image)
    bank = bytearray(gbase_bank)
    put_desc(image, bank, wu=0, wv=0, width=8, height=8, pitch=32,
             mip_count=4, base=GRAD_TEX, filt=1,
             flags=2 | (2 << 19) | (1 << 23))
    run_emulator(gprog, bytes(image), bank, expect_fault=True, tld_oob=False)
    dump = os.path.join(build, "tex_grad_bad.dump")
    cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
    total_cycles += cycles
    check("minLod above maxLod faults", status & 0x4 != 0 and code == 1,
          f"cycles={cycles} status=0x{status:x} fault={code}")
    faults += 1

    # G6.6o: raw TEX.GRAD rotated elliptical anisotropy differential.  The kernel
    # runs one TEX.GRAD per lane over the patterned 4-level ladder; each case
    # varies descriptor state and the per-lane derivative scenarios.  Every
    # result word must match the fixed-point emulator (and therefore the RTL
    # TMU contract).
    aprog, abase_image, abase_bank = build_aniso_data()
    aniso_cases = [
        ("aniso 8x rotated nearest",
         dict(filt=0, wu=0, wv=0, flags=(3 << 4) | (15 << 23)),
         ANISO_DERIVS, None, 1.0),
        ("aniso 8x rotated linear",
         dict(filt=1, wu=0, wv=0, flags=(3 << 4) | (15 << 23)),
         ANISO_DERIVS, None, 1.0),
        ("aniso 4x nearest U/V/ratio/diag",
         dict(filt=0, wu=0, wv=0, flags=(2 << 4) | (15 << 23)),
         ANISO_DERIVS, None, 1.0),
        ("aniso 2x cap nearest",
         dict(filt=0, wu=0, wv=0, flags=(1 << 4) | (15 << 23)),
         ANISO_DERIVS, None, 1.0),
        ("aniso 4x linear U/V/ratio/diag",
         dict(filt=1, wu=0, wv=0, flags=(2 << 4) | (15 << 23)),
         ANISO_DERIVS, None, 1.0),
        ("aniso 4x repeat",
         dict(filt=0, wu=1, wv=1, flags=(2 << 4) | (15 << 23)),
         ANISO_DERIVS,
         [(-0.25, 0.5), (1.25, 0.5), (0.5, -0.25), (0.5, 1.25)], 1.0),
        ("aniso 4x border white",
         dict(filt=0, wu=3, wv=3,
              flags=(2 << 4) | (2 << 2) | (15 << 23)),
         ANISO_DERIVS,
         [(-0.2, 0.5), (1.2, 0.5), (0.5, -0.2), (0.5, 1.2)], 1.0),
        ("aniso 8x rotated mirror clamp",
         dict(filt=0, wu=4, wv=4, flags=(3 << 4) | (15 << 23)),
         ANISO_DERIVS,
         [(-0.25, 0.5), (1.25, 0.5), (0.5, -0.25), (0.5, 1.25)], 1.0),
        ("aniso 1x ratio ignored",
         dict(filt=0, wu=0, wv=0, flags=(15 << 23)),
         ANISO_DERIVS, None, 1.0),
        ("aniso 4x trilinear LOD 0.585",
         dict(filt=1, wu=0, wv=0,
              mip_count=4, flags=2 | (2 << 4) | (15 << 23)),
         ANISO_DERIVS, None, 1.5),
        ("aniso 4x trilinear LOD 1.585",
         dict(filt=1, wu=0, wv=0,
              mip_count=4, flags=2 | (2 << 4) | (15 << 23)),
         ANISO_DERIVS, None, 3.0),
        ("aniso 8x linear MIN reduction",
         dict(filt=1, wu=0, wv=0,
              flags=(3 << 4) | (15 << 23) | (1 << 16)),
         ANISO_DERIVS, None, 1.0),
        ("aniso 8x linear MAX reduction",
         dict(filt=1, wu=0, wv=0,
              flags=(3 << 4) | (15 << 23) | (2 << 16)),
         ANISO_DERIVS, None, 1.0),
    ]
    for cname, desc, derivs, uvs, scale in aniso_cases:
        image = bytearray(abase_image)
        bank = bytearray(abase_bank)
        fill_aniso_lanes(image, derivs, uvs, scale)
        kw = dict(width=8, height=8, pitch=32, mip_count=4, base=GRAD_TEX)
        kw.update(desc)
        put_desc(image, bank, **kw)
        ref = run_emulator(aprog, bytes(image), bank, expect_fault=False,
                           tld_oob=False)
        dump = os.path.join(build, "tex_aniso.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump,
                                            build)
        total_cycles += cycles
        check(cname + " RTL completes",
              status & 0x2 != 0 and status & 0x4 == 0,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        with open(dump, "rb") as fh:
            got = fh.read()
        want = bytes(ref.memory[ANISO_OUT:ANISO_OUT + DUMP_SIZE])
        if got != want:
            for off in range(0, DUMP_SIZE, 4):
                g = int.from_bytes(got[off:off + 4], "little")
                w = int.from_bytes(want[off:off + 4], "little")
                if g != w:
                    raise SystemExit(
                        f"FAIL {cname}: RTL/emulator mismatch at "
                        f"0x{ANISO_OUT + off:04x}: {g:08x} != {w:08x}")
        check(cname + " exact", True,
              f"0x{len(got):x} bytes match the fixed model")
        positive += 1

    # Directed contract checks on the first (8x rotated) case's emulator
    # output: independent covariance/eigenvector/minor-LOD/rotated-tap model.
    image = bytearray(abase_image)
    bank = bytearray(abase_bank)
    fill_aniso_lanes(image, ANISO_DERIVS)
    put_desc(image, bank, wu=0, wv=0, width=8, height=8, pitch=32,
             mip_count=4, base=GRAD_TEX, filt=0,
             flags=(3 << 4) | (15 << 23))
    ref = run_emulator(aprog, bytes(image), bank, expect_fault=False,
                       tld_oob=False)
    level_base = [GRAD_TEX, GRAD_TEX + 0x100, GRAD_TEX + 0x140,
                  GRAD_TEX + 0x150]
    level_dims = [(8, 8, 32), (4, 4, 16), (2, 2, 8), (1, 1, 4)]
    for lane in range(32):
        scenario = lane % len(ANISO_DERIVS)
        u, v = [(0.31, 0.67), (0.63, 0.29), (0.47, 0.81),
                (0.83, 0.43)][lane % 4]
        qu = int(u * 65536.0)
        qv = int(v * 65536.0)
        dxu, dxv, dyu, dyv = ANISO_DERIVS[scenario]
        a = _ref_scaled_signed(f32_bits(dxu), 8)
        b = _ref_scaled_signed(f32_bits(dxv), 8)
        c = _ref_scaled_signed(f32_bits(dyu), 8)
        d = _ref_scaled_signed(f32_bits(dyv), 8)
        n, cos_q, sin_q, minor_len = _ref_ellipse(a, b, c, d, 8)
        lod_q = _ref_lod_from_rho(minor_len)
        lod_q = min(max(lod_q, 0), 3 << 16)
        mip = min((lod_q + 0x8000) >> 16, 3)
        lw, lh, lp = level_dims[mip]
        lbase = level_base[mip]
        acc = [0, 0, 0, 0]
        for idx in range(n):
            off = (2 * idx + 1 - n) * 32768 if n > 1 else 0
            du = (cos_q * off) >> 16
            dv = (sin_q * off) >> 16
            sx = qu * lw + du
            sy = qv * lh + dv
            x = min(max(sx >> 16, 0), lw - 1)
            y = min(max(sy >> 16, 0), lh - 1)
            acc[0] += 20 + mip * 55 + x * 21 + y * 3
            acc[1] += 210 - mip * 35 - x * 5 - y * 17
            acc[2] += 40 + mip * 40 + x * 7 + y * 23
            acc[3] += 255 - mip * 20 - x * 2
        want_c = ((acc[0] + n // 2) // n, (acc[1] + n // 2) // n,
                  (acc[2] + n // 2) // n, (acc[3] + n // 2) // n)
        words = struct.unpack_from("<IIII", ref.memory,
                                   ANISO_OUT + lane * 16)
        want_words = tuple(
            struct.unpack("<I", struct.pack("<f", c0 / 255.0))[0]
            for c0 in want_c)
        if words != want_words:
            raise SystemExit(
                f"FAIL anisotropic directed lane {lane} scenario {scenario}: "
                f"{words} != {want_words} (want {want_c}, mip {mip}, n {n})")
    check("aniso directed rotated ellipse contract", True,
          "covariance eigenvector rotation, minor-axis LOD and 1/2/4/8 tap "
          "budget (ratio tiers, zero minor, rank-1 diagonal) pinned")

    # TEX.GRAD negatives: integer formats and reserved flags.  Compare with
    # anisotropy is supported (G6.6p) and exercised by the dedicated cases.
    for bname, desc in [
        ("TEX.GRAD anisotropy on integer",
         dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=32, fmt=2,
              flags=3 << 4)),
        ("TEX.GRAD reserved descriptor flags",
         dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=32,
              flags=1 << 27)),
    ]:
        image = bytearray(abase_image)
        bank = bytearray(abase_bank)
        fill_aniso_lanes(image, ANISO_DERIVS)
        if desc.get("fmt") == 14:
            if len(image) < max(DEPTH_BASES.values()) + 0x100:
                image.extend(b"\0" * (max(DEPTH_BASES.values()) + 0x100 -
                                       len(image)))
            fill_depth(image)
        put_desc(image, bank, **desc)
        run_emulator(aprog, bytes(image), bank, expect_fault=True,
                     tld_oob=False)
        dump = os.path.join(build, "tex_aniso_bad.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump,
                                            build)
        total_cycles += cycles
        check(bname + " faults", status & 0x4 != 0 and code == 1,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        faults += 1

    # Integer RGBA8 UINT/SINT implicit LOD (TEX.GRAD) selects the nearest
    # mip level exactly like the float path but returns raw integer words.
    for int_fmt in (2, 3):
        image = bytearray(gbase_image)
        bank = bytearray(gbase_bank)
        put_desc(image, bank, wu=0, wv=0, width=8, height=8, pitch=32,
                 mip_count=4, base=GRAD_TEX, filt=0, fmt=int_fmt,
                 flags=15 << 23,
                 desc_image=GRAD_DESC, desc_bank=GRAD_BANK)
        ref = run_emulator(gprog, bytes(image), bank, expect_fault=False,
                           tld_oob=False)
        dump = os.path.join(build, f"tex_grad_int_{int_fmt}.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump,
                                            build)
        total_cycles += cycles
        label = "RGBA8_UINT" if int_fmt == 2 else "RGBA8_SINT"
        check(f"integer implicit LOD {label} RTL completes",
              status & 0x2 != 0 and status & 0x4 == 0,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        with open(dump, "rb") as fh:
            got = fh.read()
        want = bytes(ref.memory[GRAD_OUT:GRAD_OUT + DUMP_SIZE])
        if got != want:
            for off in range(0, DUMP_SIZE, 4):
                g = int.from_bytes(got[off:off + 4], "little")
                w = int.from_bytes(want[off:off + 4], "little")
                if g != w:
                    raise SystemExit(
                        f"FAIL integer implicit LOD {label}: RTL/emulator "
                        f"mismatch at 0x{GRAD_OUT + off:04x}: "
                        f"{g:08x} != {w:08x}")
        # Independent directed check: descriptor 0 is nearest-mip integer
        # sampling, so each lane must return the raw bytes of the selected
        # GRAD_LEVELS mip (zero- or sign-extended to 32-bit words).
        for lane in range(32):
            level, _weight = grad_sample_mip(0, lane % 8)
            c = GRAD_LEVELS[level]
            exp = tuple(
                (b - 256) & M32 if int_fmt == 3 and b >= 128 else b
                for b in c)
            words = struct.unpack_from("<IIII", got, lane * 80)
            if words != exp:
                raise SystemExit(
                    f"FAIL integer implicit LOD {label} lane {lane}: "
                    f"{words} != {exp} (mip {level})")
        check(f"integer implicit LOD {label} exact", True,
              "0x%x bytes match the fixed model and directed mip words" %
              len(got))
        positive += 1

    image = bytearray(mbase_image)
    bank = bytearray(mbase_bank)
    fill_bc1_mips(image)
    put_desc(image, bank, wu=0, wv=0, filt=0, fmt=4, pitch=16, mip_count=2)
    ref = run_emulator(mprog, bytes(image), bank, expect_fault=False,
                       tld_oob=False)
    dump = os.path.join(build, "tex_bc_mip.dump")
    cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
    total_cycles += cycles
    check("BC1 mip ladder RTL completes",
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
                    f"FAIL BC1 mip ladder: RTL/emulator mismatch at "
                    f"0x{OUT_TEX + off:04x}: {g:08x} != {w:08x}")
    check("BC1 mip ladder exact", True,
          f"0x{len(got):x} bytes match the fixed model")
    positive += 1

    # G6.6e: depth-compare differential (R8/R16/D16/D32, all compare ops,
    # nearest and 2x2 weighted linear PCF, border interaction).
    dprog, dbase_image, dbase_bank = build_dref_data()
    depth_pitch = {12: 4, 13: 8, 14: 8, 15: 16}
    dref_cases = []
    for fmt in (12, 13, 14, 15):
        for op in (1, 3, 6, 7):
            dref_cases.append((f"format {fmt} cmp{op} nearest",
                               dict(filt=0, wu=0, wv=0, fmt=fmt,
                                    width=4, height=4,
                                    base=DEPTH_BASES[fmt],
                                    pitch=depth_pitch[fmt],
                                    flags=(1 << 6) | (op << 16))))
    for fmt in (14, 15):
        for op in (1, 3, 4, 5):
            dref_cases.append((f"format {fmt} cmp{op} linear",
                               dict(filt=1, wu=0, wv=0, fmt=fmt,
                                    width=4, height=4,
                                    base=DEPTH_BASES[fmt],
                                    pitch=depth_pitch[fmt],
                                    flags=(1 << 6) | (op << 16))))
    for border in (0, 1, 2):
        dref_cases.append((f"compare border {border}",
                           dict(filt=0, wu=3, wv=3, fmt=14,
                                width=4, height=4,
                                base=DEPTH_BASES[14], pitch=8,
                                flags=(1 << 6) | (border << 2) | (3 << 16))))
    dref_cases.append(("R8 compare LEQUAL mirror clamp nearest",
                       dict(filt=0, wu=4, wv=4, fmt=12, width=4, height=4,
                            base=DEPTH_BASES[12], pitch=4,
                            flags=(1 << 6) | (3 << 16))))
    dref_cases.append(("R8 compare LEQUAL mirror clamp linear",
                       dict(filt=1, wu=4, wv=4, fmt=12, width=4, height=4,
                            base=DEPTH_BASES[12], pitch=4,
                            flags=(1 << 6) | (3 << 16))))
    for name, desc in dref_cases:
        image = bytearray(dbase_image)
        bank = bytearray(dbase_bank)
        put_desc(image, bank, **desc)
        ref = run_emulator(dprog, bytes(image), bank, expect_fault=False,
                           tld_oob=False)
        dump = os.path.join(build, "tex_dref.dump")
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
        positive += 1

    dref_bad = [
        ("depth without compare", dict(filt=0, fmt=14, width=4, height=4,
                                       base=DEPTH_BASES[14], pitch=8)),
        ("linear depth without compare", dict(filt=1, fmt=14, width=4,
                                              height=4,
                                              base=DEPTH_BASES[14],
                                              pitch=8)),
        ("compare on RGBA8", dict(filt=0, flags=1 << 6)),
        ("anisotropy on integer", dict(filt=0, fmt=2, flags=1 << 4)),
    ]
    for name, desc in dref_bad:
        image = bytearray(dbase_image)
        bank = bytearray(dbase_bank)
        put_desc(image, bank, wu=0, wv=0, **desc)
        run_emulator(dprog, bytes(image), bank, expect_fault=True,
                     tld_oob=False)
        dump = os.path.join(build, "tex_dref_bad.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
        total_cycles += cycles
        check(name + " faults", status & 0x4 != 0 and code == 1,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        faults += 1

    # Bounded B1 raw-depth TLD: compare-enabled D32_SFLOAT 2D/2D-array
    # descriptors accept TLD and return raw depth in channel 0.
    tld_raw_prog = assembler.assemble_file(TLD_RAWDEPTH_SRC)
    raw_image = bytearray(tld_raw_prog.image())
    need_raw = max(OUT_TEX + DUMP_SIZE, max(DEPTH_BASES.values()) + 0x100)
    if len(raw_image) < need_raw:
        raw_image.extend(b"\0" * (need_raw - len(raw_image)))
    for i in range(32):
        struct.pack_into("<ii", raw_image, XY_ADDR + i * 8,
                         i % 4, (i // 4) % 4)
    fill_depth(raw_image)
    for op, opname in ((1, "less"), (3, "lequal"), (5, "notequal")):
        image = bytearray(raw_image)
        bank = bytearray(0x10000)
        struct.pack_into("<III", bank, 0x00, 1, 1, 1)
        struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
        struct.pack_into("<I", bank, 0x20, 32 * 1024)
        put_desc(image, bank, filt=0, wu=0, wv=0, fmt=15, width=4, height=4,
                 base=DEPTH_BASES[15], pitch=16,
                 flags=(1 << 6) | (op << 16))
        ref = run_emulator(tld_raw_prog, bytes(image), bank,
                           expect_fault=False, tld_oob=False)
        dump = os.path.join(build, "tex_tld_rawdepth.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump,
                                            build)
        total_cycles += cycles
        check(f"D32 raw-depth TLD {opname} RTL completes",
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
                        f"FAIL D32 raw-depth TLD {opname}: RTL/emulator "
                        f"mismatch at 0x{OUT_TEX + off:04x}: "
                        f"{g:08x} != {w:08x}")
        # Every lane returns the raw depth word, zero G/B and alpha 1.0.
        for i in range(32):
            x, y = i % 4, (i // 4) % 4
            raw = int.from_bytes(
                ref.memory[DEPTH_BASES[15] + y * 16 + x * 4:
                           DEPTH_BASES[15] + y * 16 + x * 4 + 4], "little")
            if raw == 0x7FC00000:
                raw = 0x7FC00000
            words = struct.unpack_from("<IIII", got, i * 16)
            if words != (raw, 0, 0, 0x3F800000):
                raise SystemExit(
                    f"FAIL D32 raw-depth TLD {opname} lane {i}: "
                    f"{words} != ({raw:08x}, 0, 0, 3f800000)")
        check(f"D32 raw-depth TLD {opname} exact", True,
              "raw depth channel 0, zero G/B, alpha 1.0")
        positive += 1

    # Bounded depth/stencil input-attachment TLD differential (additive
    # format IDs 120..127): D16/D32/X8D24/D24S8/D32S8 depth and S8/D24S8/
    # D32S8 stencil aspects against the fixed-point emulator.
    ds_base = 0x5000
    ds_bpp = {120: 2, 121: 4, 122: 4, 123: 1, 124: 4, 125: 4, 126: 8,
              127: 8}
    ds_names = {
        120: "input D16 depth", 121: "input D32 depth",
        122: "input X8D24 depth", 123: "input S8 stencil",
        124: "input D24S8 depth", 125: "input D24S8 stencil",
        126: "input D32S8 depth", 127: "input D32S8 stencil",
    }

    def fill_ds_image(fmt, template):
        img = bytearray(template)
        need = max(ds_base + 4 * 32, OUT_TEX + DUMP_SIZE,
                   XY_ADDR + 32 * 8)
        if len(img) < need:
            img.extend(b"\0" * (need - len(img)))
        for i in range(32):
            struct.pack_into("<ii", img, XY_ADDR + i * 8, i % 4,
                             (i // 4) % 4)
        for y in range(4):
            for x in range(4):
                i = y * 4 + x
                if fmt == 120:
                    raw = (0 if i == 0 else 65535 if i == 1 else
                           0x8000 if i == 2 else
                           (0x1234 + i * 0x1111) & 0xFFFF)
                    struct.pack_into("<H", img,
                                     ds_base + y * 8 + x * 2, raw)
                elif fmt in (121, 126, 127):
                    bits = (0 if i == 0 else 0x3F800000 if i == 1 else
                            0x3E800000 if i == 2 else
                            0x7FC00000 if i == 3 else
                            f32_bits(0.01 * i) if fmt == 121 else
                            f32_bits(0.0625 * i))
                    struct.pack_into("<I", img,
                                     ds_base + y * 32 + x * 8
                                     if fmt in (126, 127)
                                     else ds_base + y * 16 + x * 4, bits)
                    if fmt in (126, 127):
                        img[ds_base + y * 32 + x * 8 + 4] = (
                            i * 23 + 5) & 0xFF
                        for z in range(5, 8):
                            img[ds_base + y * 32 + x * 8 + z] = 0x5A
                elif fmt == 122:
                    d24 = (0 if i == 0 else 0xFFFFFF if i == 1 else
                           (0x012345 + i * 0x020305) & 0xFFFFFF)
                    struct.pack_into("<I", img,
                                     ds_base + y * 16 + x * 4,
                                     (0xA5 << 24) | d24)
                elif fmt == 123:
                    img[ds_base + y * 4 + x] = (
                        0 if i == 0 else 255 if i == 1 else
                        (i * 17 + 3) & 0xFF)
                elif fmt in (124, 125):
                    d24 = (0x040201 * (i + 1)) & 0xFFFFFF
                    st = (i * 19 + 7) & 0xFF
                    struct.pack_into("<I", img,
                                     ds_base + y * 16 + x * 4,
                                     (st << 24) | d24)
        return img

    def ds_bank():
        bank = bytearray(0x10000)
        struct.pack_into("<III", bank, 0x00, 1, 1, 1)
        struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
        struct.pack_into("<I", bank, 0x20, 32 * 1024)
        return bank

    tld_raw_prog = assembler.assemble_file(TLD_RAWDEPTH_SRC)
    ds_template = bytearray(tld_raw_prog.image())
    for fmt in (120, 121, 122, 123, 124, 125, 126, 127):
        image = fill_ds_image(fmt, ds_template)
        bank = ds_bank()
        bpp = ds_bpp[fmt]
        put_desc(image, bank, filt=0, wu=0, wv=0, fmt=fmt, width=4,
                 height=4, base=ds_base, pitch=4 * bpp, mip_count=1)
        ref = run_emulator(tld_raw_prog, bytes(image), bank,
                           expect_fault=False, tld_oob=False)
        dump = os.path.join(build, "tex_ds_input.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump,
                                            build)
        total_cycles += cycles
        check(ds_names[fmt] + " RTL completes",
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
                        f"FAIL {ds_names[fmt]}: RTL/emulator mismatch at "
                        f"0x{OUT_TEX + off:04x}: {g:08x} != {w:08x}")
        check(ds_names[fmt] + " exact", True,
              "0x200 bytes match the fixed model")
        positive += 1

    # Unsupported depth/stencil input forms stay loud code 1.
    ds_bad = [
        ("input D16 TEX rejected",
         dict(fmt=120, pitch=8), True),
        ("input D16 compare flag rejected",
         dict(fmt=120, pitch=8, flags=1 << 6), False),
        ("input D16 mip count 2 rejected",
         dict(fmt=120, pitch=8, mip_count=2), False),
        ("input D16 layer count 4 rejected",
         dict(fmt=120, pitch=8, layer_count=4), False),
        ("input D16 linear filter rejected",
         dict(fmt=120, pitch=8, filt=1), False),
        ("input D16 repeat wrap rejected",
         dict(fmt=120, pitch=8, wu=1), False),
        ("input D16 unaligned base rejected",
         dict(fmt=120, pitch=8, base=ds_base + 1), False),
        ("input D16 unaligned pitch rejected",
         dict(fmt=120, pitch=6), False),
        ("input D32S8 unaligned base rejected",
         dict(fmt=127, pitch=32, base=ds_base + 4), False),
        ("format 167 rejected",
         dict(fmt=167, pitch=8), False),
    ]
    for name, desc, use_tex in ds_bad:
        prog_i = prog if use_tex else tld_raw_prog
        image = fill_ds_image(120, base_image if use_tex else ds_template)
        bank = bytearray(base_bank) if use_tex else ds_bank()
        kw = dict(width=4, height=4, base=ds_base, mip_count=1, wu=0,
                  wv=0, filt=0)
        kw.update(desc)
        put_desc(image, bank, **kw)
        run_emulator(prog_i, bytes(image), bank, expect_fault=True,
                     tld_oob=False)
        dump = os.path.join(build, "tex_ds_bad.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump,
                                            build)
        total_cycles += cycles
        check(name + " faults", status & 0x4 != 0 and code == 1,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        faults += 1

    # Compare+TLD on a volume descriptor stays a loud decode fault (TEX-only
    # compare for 3D); 2D/array/cube R8/R16/D16/D32 use raw-depth TLD.
    image = bytearray(tld_raw_prog.image())
    need_vol = max(OUT_TEX + DUMP_SIZE, DEPTH_BASES[14] + 0x100)
    if len(image) < need_vol:
        image.extend(b"\0" * (need_vol - len(image)))
    fill_depth(image)
    for i in range(32):
        struct.pack_into("<ii", image, XY_ADDR + i * 8, i % 4, (i // 4) % 4)
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    put_desc(image, bank, filt=0, wu=0, wv=0, fmt=14, width=4, height=4,
             base=DEPTH_BASES[14], pitch=8, mip_count=1, layer_count=4,
             flags=(1 << 6) | (1 << 28))
    run_emulator(tld_raw_prog, bytes(image), bank, expect_fault=True,
                 tld_oob=False)
    dump = os.path.join(build, "tex_cmp_tld.dump")
    cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
    total_cycles += cycles
    check("volume D16 compare with TLD faults",
          status & 0x4 != 0 and code == 1,
          f"cycles={cycles} status=0x{status:x} fault={code}")
    faults += 1

    # Negative mip/format descriptors must fault loudly (code 1).
    bad_mip = [
        ("unsupported format", dict(filt=0, fmt=12)),
        ("integer format with linear filtering", dict(filt=1, fmt=2)),
        ("integer format with trilinear flag", dict(filt=0, fmt=3, flags=2)),
        ("BC unaligned row pitch", dict(filt=0, fmt=4, pitch=20)),
        ("ASTC unaligned row pitch", dict(filt=0, fmt=16, pitch=20)),
        ("reserved format 60", dict(filt=0, fmt=60)),
        ("format 92 outside bounded subset", dict(filt=0, fmt=92)),
        ("mip count above 13", dict(filt=0, mip_count=14)),
        ("reserved descriptor flags", dict(filt=0, flags=1 << 27)),
        ("reserved reduction mode 3 faults", dict(filt=0, flags=3 << 16)),
        ("reserved flag bit 18 without compare faults",
         dict(filt=0, flags=1 << 18)),
        ("invalid wrap_u 5", dict(filt=0, wu=5, wv=0)),
        ("invalid wrap_v 5", dict(filt=0, wu=0, wv=5)),
        ("unaligned mip stride", dict(filt=0, mip_stride=2)),
    ]
    for name, desc in bad_mip:
        image = bytearray(mbase_image)
        bank = bytearray(mbase_bank)
        kw = dict(wu=0, wv=0)
        kw.update(desc)
        put_desc(image, bank, **kw)
        run_emulator(mprog, bytes(image), bank, expect_fault=True,
                     tld_oob=False)
        dump = os.path.join(build, "tex_mip_bad.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
        total_cycles += cycles
        check(name + " faults", status & 0x4 != 0 and code == 1,
              f"cycles={cycles} status=0x{status:x} fault={code}")
        faults += 1

    # ------------------------------------------------------------------
    # G6.6j: bounded 2D array differential (TEX/TXL/TEX.GRAD/TLD with the
    # layer operand in ra+7, layer-major mip ladders, layer rounding and
    # deterministic out-of-range layer faults).
    # ------------------------------------------------------------------
    def set_array_layers(img, n):
        vals = [0.0, 1.0, 2.0, 3.0, 0.49, 0.5, 1.5, 2.5,
                -0.5, 0.75, 1.49, 2.51, 3.49, 1.0, 2.0, 0.0] * 2
        for i in range(32):
            lf = vals[i] if vals[i] < n - 0.5 else float(i % n)
            struct.pack_into("<I", img, LAYER_F + i * 4, f32_bits(lf))
            struct.pack_into("<i", img, LAYER_I + i * 4, i % n)

    def overlay_array_data(prog, data_image):
        img = bytearray(prog.image())
        if len(img) < len(data_image):
            img.extend(b"\0" * (len(data_image) - len(img)))
        img[0x1000:] = data_image[0x1000:]
        return img

    def diff_array_case(cname, prog, img, bank):
        ref = run_emulator(prog, bytes(img), bank, expect_fault=False,
                           tld_oob=False)
        dump = os.path.join(build, "tex_array.dump")
        cycles, status, code, out = run_rtl(args.sim, bytes(img), dump, build)
        check(cname + " RTL completes",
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
                        f"FAIL {cname}: RTL/emulator mismatch at "
                        f"0x{OUT_TEX + off:04x}: {g:08x} != {w:08x}")
        check(cname + " exact", True,
              f"0x{len(got):x} bytes match the fixed model")
        return cycles

    aprog, aimage, abank = build_array_data()
    array_cases = [
        ("array rgba8 nearest", dict(filt=0, wu=0, wv=0, width=8,
                                     height=8, pitch=32, mip_count=3,
                                     layer_count=4, base=ARRAY_TEX,
                                     flags=(1 << 7) | (15 << 23))),
        ("array rgba8 linear", dict(filt=1, wu=0, wv=0, width=8,
                                    height=8, pitch=32, mip_count=3,
                                    layer_count=4, base=ARRAY_TEX,
                                    flags=(1 << 7) | (15 << 23))),
        ("array rgba8 trilinear", dict(filt=1, wu=0, wv=0, width=8,
                                       height=8, pitch=32, mip_count=3,
                                       layer_count=4, base=ARRAY_TEX,
                                       flags=(1 << 7) | 2 | (15 << 23))),
        ("array rgba8 linear repeat", dict(filt=1, wu=1, wv=1, width=8,
                                           height=8, pitch=32, mip_count=3,
                                           layer_count=4, base=ARRAY_TEX,
                                           flags=(1 << 7) | (15 << 23))),
        ("array rgba8 border white", dict(filt=0, wu=3, wv=3, width=8,
                                          height=8, pitch=32, mip_count=3,
                                          layer_count=4, base=ARRAY_TEX,
                                          flags=(1 << 7) | (2 << 2) |
                                                (15 << 23))),
        ("array rgba8 linear mirror clamp",
         dict(filt=1, wu=4, wv=4, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=ARRAY_TEX,
              flags=(1 << 7) | (15 << 23))),
        ("array rgba8 linear MIN reduction",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=ARRAY_TEX,
              flags=(1 << 7) | (15 << 23) | (1 << 16))),
        ("array rgba8 linear MAX reduction",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=ARRAY_TEX,
              flags=(1 << 7) | (15 << 23) | (2 << 16))),
        ("array rgba8 trilinear MIN reduction",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=ARRAY_TEX,
              flags=(1 << 7) | 2 | (15 << 23) | (1 << 16))),
    ]
    array_cycles = 0
    for cname, desc in array_cases:
        image = bytearray(aimage)
        bank = bytearray(abank)
        set_array_layers(image, 4)
        put_desc(image, bank, **desc)
        array_cycles += diff_array_case(cname, aprog, image, bank)
        positive += 1

    # Sampled array view with baseMipLevel=1 / levelCount=2: descriptor base
    # is the view's base mip (ARRAY_TEX + mip0 layer size 256) and the marker
    # makes MIP_STRIDE carry the full-image layer stride (336 bytes).
    image = bytearray(aimage)
    bank = bytearray(abank)
    set_array_layers(image, 4)
    for i in range(32):
        struct.pack_into("<ii", image, XY_ADDR + i * 8,
                         (i * 3) % 4, (i * 5) % 4)
    put_desc(image, bank, filt=1, wu=0, wv=0, width=4, height=4, pitch=16,
             mip_count=2, layer_count=4, base=ARRAY_TEX + 256,
             flags=(1 << 7) | 2 | (15 << 23), layer_stride_mode=True,
             mip_stride=336)
    array_cycles += diff_array_case("array baseMip=1 levelCount=2", aprog,
                                    image, bank)
    positive += 1

    aprog_aniso = assembler.assemble_file(ARRAY_ANISO_SRC)
    image = bytearray(aprog_aniso.image())
    if len(image) < len(aimage):
        image.extend(b"\0" * (len(aimage) - len(image)))
    image[0x1000:] = aimage[0x1000:]
    bank = bytearray(abank)
    set_array_layers(image, 4)
    put_desc(image, bank, filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
             mip_count=3, layer_count=4, base=ARRAY_TEX,
             flags=(1 << 7) | (2 << 4) | (15 << 23))
    array_cycles += diff_array_case("array rgba8 aniso grad", aprog_aniso,
                                    image, bank)
    positive += 1

    # Integer arrays (RGBA8_UINT/SINT): TEX nearest + TLD per layer.
    bprog, _bimage, bbank = make_array_files(ARRAY_BASIC_SRC)
    for fmt, base, label in ((2, ARRAY_INT, "UINT"),
                             (3, ARRAY_INT + 0x100, "SINT")):
        image = bytearray(bprog.image())
        if len(image) < len(aimage):
            image.extend(b"\0" * (len(aimage) - len(image)))
        image[0x1000:] = aimage[0x1000:]
        set_array_layers(image, 3)
        for i in range(32):
            struct.pack_into("<ii", image, XY_ADDR + i * 8, i % 4, (i // 4) % 4)
        bank = bytearray(bbank)
        put_desc(image, bank, filt=0, wu=0, wv=0, width=4, height=4,
                 pitch=16, fmt=fmt, mip_count=1, layer_count=3, base=base,
                 flags=1 << 7)
        array_cycles += diff_array_case("array RGBA8_%s tex/tld" % label,
                                        bprog, image, bank)
        positive += 1

    # Depth compare array: TEX only (dref in ra+2), nearest + linear PCF.
    dprog, _dimage, dbank = make_array_files(ARRAY_DREF_SRC)
    for filt, label in ((0, "nearest"), (1, "linear")):
        image = bytearray(dprog.image())
        if len(image) < len(aimage):
            image.extend(b"\0" * (len(aimage) - len(image)))
        image[0x1000:] = aimage[0x1000:]
        set_array_layers(image, 2)
        bank = bytearray(dbank)
        put_desc(image, bank, filt=filt, wu=0, wv=0, width=4, height=4,
                 pitch=4, fmt=12, mip_count=1, layer_count=2,
                 base=ARRAY_DEPTH,
                 flags=(1 << 7) | (1 << 6) | (3 << 16))
        array_cycles += diff_array_case("array R8 compare " + label, dprog,
                                        image, bank)
        positive += 1
    for filt, label in ((0, "nearest"), (1, "linear")):
        image = bytearray(dprog.image())
        if len(image) < len(aimage):
            image.extend(b"\0" * (len(aimage) - len(image)))
        image[0x1000:] = aimage[0x1000:]
        set_array_layers(image, 2)
        bank = bytearray(dbank)
        put_desc(image, bank, filt=filt, wu=0, wv=0, width=4, height=4,
                 pitch=8, fmt=13, mip_count=1, layer_count=2,
                 base=ARRAY_D16,
                 flags=(1 << 7) | (1 << 6) | (3 << 16))
        array_cycles += diff_array_case("array D16 compare " + label, dprog,
                                        image, bank)
        positive += 1

    # BC1 and ASTC array: basic TEX/TLD kernel proves compressed layer bases.
    for filt, label in ((0, "nearest"), (1, "linear")):
        image = bytearray(bprog.image())
        if len(image) < len(aimage):
            image.extend(b"\0" * (len(aimage) - len(image)))
        image[0x1000:] = aimage[0x1000:]
        set_array_layers(image, 2)
        bank = bytearray(bbank)
        put_desc(image, bank, filt=filt, wu=0, wv=0, width=8, height=8,
                 pitch=16, fmt=4, mip_count=1, layer_count=2,
                 base=ARRAY_BC, flags=1 << 7)
        array_cycles += diff_array_case("array BC1 " + label, bprog, image,
                                        bank)
        positive += 1
    for filt, label in ((0, "nearest"), (1, "linear")):
        image = bytearray(bprog.image())
        if len(image) < len(aimage):
            image.extend(b"\0" * (len(aimage) - len(image)))
        image[0x1000:] = aimage[0x1000:]
        set_array_layers(image, 2)
        for i in range(32):
            struct.pack_into("<ii", image, XY_ADDR + i * 8, i % 4, (i // 4) % 4)
        bank = bytearray(bbank)
        put_desc(image, bank, filt=filt, wu=0, wv=0, width=4, height=4,
                 pitch=16, fmt=16, mip_count=1, layer_count=2,
                 base=ARRAY_ASTC, flags=1 << 7)
        array_cycles += diff_array_case("array ASTC 4x4 " + label, bprog,
                                        image, bank)
        positive += 1

    # Array validation and out-of-range layer faults (code 1 descriptors,
    # code 3 layer coordinates).
    def expect_array_fault(label, prog, image, bank, code, dump_name):
        run_emulator(prog, bytes(image), bank, expect_fault=True,
                     tld_oob=False)
        dump = os.path.join(build, dump_name)
        cycles, status, fault_code, out = run_rtl(args.sim, bytes(image),
                                                  dump, build)
        check(label, status & 0x4 != 0 and fault_code == code,
              f"cycles={cycles} status=0x{status:x} fault={fault_code}")
        return cycles

    base_img = bytearray(aimage)
    base_bank = bytearray(abank)
    set_array_layers(base_img, 4)
    base_desc = dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=32,
                     mip_count=1, layer_count=4, base=ARRAY_TEX,
                     flags=1 << 7)
    bad_desc_cases = [
        ("array layer count 0 faults code 1", dict(layer_count=0)),
        ("array layer count 257 faults code 1", dict(layer_count=257)),
        ("non-array descriptor with layer count faults code 1",
         dict(layer_count=2, flags=0)),
        ("layer-stride mode without array faults code 1",
         dict(layer_stride_mode=True, mip_stride=336, flags=0,
              layer_count=0)),
        ("layer-stride mode without stride faults code 1",
         dict(layer_stride_mode=True, mip_stride=0, flags=1 << 7,
              layer_count=4)),
    ]
    for label, over in bad_desc_cases:
        image = bytearray(base_img)
        bank = bytearray(base_bank)
        desc = dict(base_desc)
        desc.update(over)
        put_desc(image, bank, **desc)
        array_cycles += expect_array_fault(label, aprog, image, bank, 1,
                                           "tex_array_bad_desc.dump")
        faults += 1
    layer_bad = [
        ("sample layer 4 of 4 faults code 3", "f", f32_bits(4.0)),
        ("sample layer -1 faults code 3", "f", f32_bits(-1.0)),
        ("sample NaN layer faults code 3", "f", 0x7FC00000),
        ("sample inf layer faults code 3", "f", 0x7F800000),
        ("TLD layer 4 of 4 faults code 3", "i", 4),
        ("TLD layer -1 faults code 3", "i", 0xFFFFFFFF),
    ]
    for label, kind, bits in layer_bad:
        image = bytearray(base_img)
        bank = bytearray(base_bank)
        set_array_layers(image, 4)
        if kind == "f":
            struct.pack_into("<I", image, LAYER_F, bits)
        else:
            struct.pack_into("<I", image, LAYER_I, bits & 0xFFFFFFFF)
        put_desc(image, bank, **base_desc)
        array_cycles += expect_array_fault(label, bprog, image, bank, 3,
                                           "tex_array_bad_layer.dump")
        faults += 1
    # Compare array layer boundary: layer 2 of 2 faults code 3.
    image = bytearray(dprog.image())
    if len(image) < len(aimage):
        image.extend(b"\0" * (len(aimage) - len(image)))
    image[0x1000:] = aimage[0x1000:]
    set_array_layers(image, 2)
    struct.pack_into("<I", image, LAYER_F, f32_bits(2.0))
    bank = bytearray(dbank)
    put_desc(image, bank, filt=0, wu=0, wv=0, width=4, height=4, pitch=4,
             fmt=12, mip_count=1, layer_count=2, base=ARRAY_DEPTH,
             flags=(1 << 7) | (1 << 6) | (3 << 16))
    array_cycles += expect_array_fault("compare array layer out of range faults code 3",
                                       dprog, image, bank, 3,
                                       "tex_array_bad_cmp_layer.dump")
    faults += 1
    print(f"info: array differential cycles={array_cycles}")

    # ------------------------------------------------------------------
    # G6.6l: bounded 3D/volume differential (flag bit 28, depth in the high
    # 16 bits of MIP_COUNT, W in ra+7, W address mode in flags bits 29..30).
    # The same raw kernels are reused: ra+7 carries W/z instead of a layer.
    # ------------------------------------------------------------------
    vimage = bytearray(aimage)
    fill_volume_color(vimage)
    fill_volume_int(vimage)
    fill_volume_shadow(vimage)
    volume_cases = [
        ("volume rgba8 nearest slices",
         dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (15 << 23))),
        ("volume rgba8 trilinear U/V/W",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (15 << 23))),
        ("volume rgba8 trilinear mip depth halving",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | 2 | (15 << 23))),
        ("volume rgba8 W repeat",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (1 << 29) | (15 << 23))),
        ("volume rgba8 W mirror",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (2 << 29) | (15 << 23))),
        ("volume rgba8 W mirror clamp",
         dict(filt=1, wu=4, wv=4, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (1 << 31) | (2 << 29) | (15 << 23))),
        ("volume rgba8 W border white",
         dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (3 << 29) | (2 << 2) | (15 << 23))),
        ("volume rgba8 linear MIN reduction",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (15 << 23) | (1 << 16))),
        ("volume rgba8 linear MAX reduction",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (15 << 23) | (2 << 16))),
        ("volume rgba8 trilinear MIN reduction",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | 2 | (15 << 23) | (1 << 16))),
    ]
    w_clamp = [0.0, 0.24, 0.25, 0.49, 0.51, 0.75, 0.99, 1.0,
               0.13, 0.37, 0.61, 0.84, 0.22, 0.48, 0.71, 0.93]
    w_wrap = [-0.25, 1.25, 0.5, 2.75, -1.75, 3.5, 0.125, 1.875,
              0.33, 0.66, 0.17, 0.83, 1.4, -0.6, 2.2, 0.9]
    w_border = [-0.2, 1.2, 0.4, 0.6, -0.2, 1.2, 0.4, 0.6,
                0.1, 0.9, 1.05, -0.05, 0.5, 0.5, 0.25, 0.75]
    volume_cycles = 0
    for cname, desc in volume_cases:
        image = bytearray(vimage)
        bank = bytearray(abank)
        ww = (desc["flags"] >> 29) & 3
        if ww == 1 or ww == 2:
            set_volume_w(image, w_wrap)
        elif ww == 3:
            set_volume_w(image, w_border)
        else:
            set_volume_w(image, w_clamp)
        put_desc(image, bank, **desc)
        volume_cycles += diff_array_case(cname, aprog, image, bank)
        positive += 1

    # Integer volume (RGBA8_UINT) nearest TEX + TLD z fetch.
    vint_desc = dict(filt=0, wu=0, wv=0, width=4, height=4, pitch=16,
                     fmt=2, mip_count=1, layer_count=3, base=VOLUME_INT,
                     flags=1 << 28)
    image = bytearray(bprog.image())
    if len(image) < len(vimage):
        image.extend(b"\0" * (len(vimage) - len(image)))
    image[0x1000:] = vimage[0x1000:]
    set_volume_w(image, w_clamp)
    for i in range(32):
        struct.pack_into("<ii", image, XY_ADDR + i * 8, i % 4, (i // 4) % 4)
        struct.pack_into("<i", image, LAYER_I + i * 4, i % 3)
    bank = bytearray(bbank)
    put_desc(image, bank, **vint_desc)
    volume_cycles += diff_array_case("volume RGBA8_UINT nearest/tld", bprog,
                                     image, bank)
    positive += 1

    # 3D shadow compare (R8 volume, nearest + trilinear PCF).
    for filt, label in ((0, "nearest"), (1, "linear")):
        image = bytearray(dprog.image())
        if len(image) < len(vimage):
            image.extend(b"\0" * (len(vimage) - len(image)))
        image[0x1000:] = vimage[0x1000:]
        set_volume_w(image, w_clamp)
        bank = bytearray(dbank)
        put_desc(image, bank, filt=filt, wu=0, wv=0, width=4, height=4,
                 pitch=4, fmt=12, mip_count=1, layer_count=2,
                 base=VOLUME_SHADOW,
                 flags=(1 << 28) | (1 << 6) | (3 << 16))
        volume_cycles += diff_array_case("volume R8 compare " + label, dprog,
                                         image, bank)
        positive += 1

    # Volume descriptor validation and deterministic z faults.
    vbase = dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=32,
                 fmt=0, mip_count=1, layer_count=4, base=VOLUME_TEX,
                 flags=1 << 28)
    for label, over in [
        ("volume depth 0 faults code 1", dict(layer_count=0)),
        ("volume depth 257 faults code 1", dict(layer_count=257)),
        ("volume unsupported format faults code 1", dict(fmt=92)),
        ("volume arrayed flag faults code 1",
         dict(flags=(1 << 28) | (1 << 7))),
        ("volume cube flag faults code 1", dict(flags=(1 << 28) | (1 << 27))),
        ("volume reserved W bits on 2D faults code 1",
         dict(flags=(1 << 29))),
        ("volume reserved W bit31 with W clamp faults code 1",
         dict(flags=(1 << 28) | (1 << 31))),
        ("volume reserved W bit31 with W repeat faults code 1",
         dict(flags=(1 << 28) | (1 << 31) | (1 << 29))),
        ("volume reserved W bit31 with W border faults code 1",
         dict(flags=(1 << 28) | (1 << 31) | (3 << 29))),
    ]:
        image = bytearray(vimage)
        bank = bytearray(abank)
        desc = dict(vbase)
        desc.update(over)
        put_desc(image, bank, **desc)
        volume_cycles += expect_array_fault(label, aprog, image, bank, 1,
                                            "tex_volume_bad_desc.dump")
        faults += 1
    for label, zbits in [("volume TLD z 4 of 4 faults code 3", 4),
                         ("volume TLD z -1 faults code 3", 0xFFFFFFFF)]:
        image = bytearray(bprog.image())
        if len(image) < len(vimage):
            image.extend(b"\0" * (len(vimage) - len(image)))
        image[0x1000:] = vimage[0x1000:]
        set_volume_w(image, w_clamp)
        struct.pack_into("<i", image, XY_ADDR, 1)
        struct.pack_into("<i", image, XY_ADDR + 4, 2)
        struct.pack_into("<I", image, LAYER_I, zbits & 0xFFFFFFFF)
        bank = bytearray(bbank)
        put_desc(image, bank, filt=0, wu=0, wv=0, width=8, height=8,
                 pitch=32, fmt=0, mip_count=1, layer_count=4,
                 base=VOLUME_TEX, flags=1 << 28)
        volume_cycles += expect_array_fault(label, bprog, image, bank, 3,
                                            "tex_volume_bad_z.dump")
        faults += 1
    print(f"info: volume differential cycles={volume_cycles}")

    # ------------------------------------------------------------------
    # G6.6p: bounded 3D/volume anisotropy and shadow-compare anisotropy.
    # The shared kernel places W gradients in rc/rc+1, the compare reference
    # in ra+6 and W/layer in ra+7; volume lanes exercise UV+W tap budgeting
    # (linear budget 4 sub-samples = 8 raw fetches each, nearest budget 8)
    # and compare-enabled ellipse/PCF averaging; 2D depth lanes exercise
    # compare anisotropy through TEX (fixed U axis) and TEX.GRAD.
    # ------------------------------------------------------------------
    aniso3d_prog = assembler.assemble_file(ANISO3D_SRC)

    def overlay_aniso3d(data_image):
        img = bytearray(aniso3d_prog.image())
        if len(img) < len(data_image):
            img.extend(b"\0" * (len(data_image) - len(img)))
        img[0x1000:] = data_image[0x1000:]
        return img

    def fill_aniso3d_lanes(img, uvs, derivs, wderivs, wvals=None, refs=None):
        for i in range(32):
            u, v = uvs[i % len(uvs)]
            struct.pack_into("<II", img, GRAD_UV + i * 8,
                             f32_bits(u), f32_bits(v))
            dxu, dxv, dyu, dyv = derivs[i % len(derivs)]
            struct.pack_into("<II", img, GRAD_DX + i * 8,
                             f32_bits(dxu), f32_bits(dxv))
            struct.pack_into("<II", img, GRAD_DY + i * 8,
                             f32_bits(dyu), f32_bits(dyv))
            dxw, dyw = wderivs[i % len(wderivs)]
            struct.pack_into("<II", img, GRAD_DW + i * 8,
                             f32_bits(dxw), f32_bits(dyw))
            wv = wvals[i % len(wvals)] if wvals else 0.0
            rf = refs[i % len(refs)] if refs else 0.5
            struct.pack_into("<I", img, LAYER_F + i * 4, f32_bits(wv))
            struct.pack_into("<I", img, REF_ADDR + i * 4, f32_bits(rf))

    vol_uvs = [(0.17, 0.63), (0.41, 0.28), (0.72, 0.81), (0.53, 0.12)]
    vol_derivs_8 = [(0.25, 0.0, 0.0, 0.0), (0.0, 0.25, 0.0, 0.0),
                    (0.25, 0.25, 0.0, 0.5), (0.25, 0.0, 0.0, 0.125)]
    vol_w_derivs_big = [(0.5, 0.0), (0.0, -0.5), (0.25, 0.25), (0.1, 0.4)]
    vol_w_derivs_small = [(0.01, 0.0), (0.0, 0.02), (0.01, 0.01), (0.0, 0.0)]
    vol_w_clamp = [0.0, 0.24, 0.25, 0.49, 0.51, 0.75, 0.99, 1.0,
                   0.13, 0.37, 0.61, 0.84, 0.22, 0.48, 0.71, 0.93]
    vol_refs = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.33, 0.66]

    # Directed 3D/W contract checks (bounded budget, W slice tiers).
    uv, wt, subs, _, _, _ = _ref_aniso_volume(
        _ref_scaled_signed(f32_bits(0.25), 8), 0, 0,
        _ref_scaled_signed(f32_bits(0.125), 8),
        _ref_scaled_signed(f32_bits(0.5), 4), 0, 8, 4)
    check("aniso directed volume linear budget",
          subs <= 4 and uv >= 1 and wt >= 1 and wt <= 4,
          f"uv={uv} w={wt} subs={subs} <= 4 (32 raw taps)")
    uv, wt, subs, _, _, _ = _ref_aniso_volume(
        _ref_scaled_signed(f32_bits(0.25), 8), 0, 0,
        _ref_scaled_signed(f32_bits(0.125), 8),
        _ref_scaled_signed(f32_bits(0.5), 4), 0, 8, 8)
    check("aniso directed volume nearest budget",
          subs <= 8 and wt <= 8,
          f"uv={uv} w={wt} subs={subs} <= 8")
    uv, wt, subs, _, _, _ = _ref_aniso_volume(
        _ref_scaled_signed(f32_bits(0.25), 8), 0, 0,
        _ref_scaled_signed(f32_bits(0.125), 8), 0, 0, 8, 4)
    check("aniso directed volume zero W derivative",
          wt == 1 and subs <= 4,
          f"wLen=0 keeps one W slice (uv={uv}, subs={subs})")

    aniso3d_cases = [
        ("volume aniso 8x nearest W-slices budget",
         dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (3 << 4) | (15 << 23)),
         vol_derivs_8, vol_w_derivs_big, vol_w_clamp, None),
        ("volume aniso 8x linear W/UV budget",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (3 << 4) | (15 << 23)),
         vol_derivs_8, vol_w_derivs_big, vol_w_clamp, None),
        ("volume aniso 4x linear small-W cap",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (2 << 4) | 2 | (15 << 23)),
         vol_derivs_8, vol_w_derivs_small, vol_w_clamp, None),
        ("volume aniso 2x nearest trilinear-mips",
         dict(filt=0, wu=1, wv=1, width=8, height=8, pitch=32,
              mip_count=3, layer_count=4, base=VOLUME_TEX,
              flags=(1 << 28) | (1 << 4) | 2 | (15 << 23)),
         vol_derivs_8, vol_w_derivs_big, vol_w_clamp, None),
    ]
    aniso3d_cycles = 0
    for cname, desc, derivs, wderivs, wvals, refs in aniso3d_cases:
        image = overlay_aniso3d(vimage)
        fill_aniso3d_lanes(image, vol_uvs, derivs, wderivs, wvals, refs)
        bank = bytearray(abank)
        put_desc(image, bank, **desc)
        aniso3d_cycles += diff_array_case(cname, aniso3d_prog, image, bank)
        positive += 1

    # 3D shadow compare anisotropy (R8 volume compare + aniso, nearest/linear).
    for filt, label in ((0, "nearest"), (1, "linear")):
        image = overlay_aniso3d(vimage)
        fill_aniso3d_lanes(image, vol_uvs, vol_derivs_8,
                           vol_w_derivs_big, vol_w_clamp, vol_refs)
        bank = bytearray(abank)
        put_desc(image, bank, filt=filt, wu=0, wv=0, width=4, height=4,
                 pitch=4, fmt=12, mip_count=1, layer_count=2,
                 base=VOLUME_SHADOW,
                 flags=(1 << 28) | (1 << 6) | (3 << 16) | (3 << 4))
        aniso3d_cycles += diff_array_case(
            "volume R8 compare aniso " + label, aniso3d_prog, image, bank)
        positive += 1

    # 2D shadow-compare anisotropy: explicit TEX fixed U-axis (existing
    # tex_dref kernel) and implicit-LOD TEX.GRAD (shared kernel).
    for filt, label in ((0, "nearest"), (1, "linear")):
        image = bytearray(dprog.image())
        if len(image) < len(dbase_image):
            image.extend(b"\0" * (len(dbase_image) - len(image)))
        image[0x1000:] = dbase_image[0x1000:]
        bank = bytearray(dbase_bank)
        put_desc(image, bank, filt=filt, wu=0, wv=0, width=4, height=4,
                 pitch=4, fmt=12, mip_count=1, base=DEPTH_BASES[12],
                 flags=(1 << 6) | (3 << 16) | (3 << 4))
        aniso3d_cycles += diff_array_case(
            "2D R8 compare aniso TEX " + label, dprog, image, bank)
        positive += 1
        image = overlay_aniso3d(dbase_image)
        fill_aniso3d_lanes(image, vol_uvs, vol_derivs_8,
                           vol_w_derivs_small, vol_w_clamp, vol_refs)
        bank = bytearray(dbase_bank)
        put_desc(image, bank, filt=filt, wu=0, wv=0, width=4, height=4,
                 pitch=4, fmt=12, mip_count=1, base=DEPTH_BASES[12],
                 flags=(1 << 6) | (3 << 16) | (2 << 4))
        aniso3d_cycles += diff_array_case(
            "2D R8 compare aniso TEX.GRAD " + label, aniso3d_prog, image,
            bank)
        positive += 1

    # 2D array shadow-compare anisotropy (D16 two layers at ARRAY_D16).
    image = overlay_aniso3d(aimage)
    fill_aniso3d_lanes(image, vol_uvs, vol_derivs_8,
                       vol_w_derivs_small, None, vol_refs)
    # Layer F32 values select per-layer compare texels; reuse array layer data.
    layer_vals = [0.0, 1.0, 0.0, 1.0] * 8
    for i, lv in enumerate(layer_vals):
        struct.pack_into("<I", image, LAYER_F + i * 4, f32_bits(lv))
    bank = bytearray(abank)
    put_desc(image, bank, filt=0, wu=0, wv=0, width=4, height=4, pitch=8,
             fmt=14, mip_count=1, layer_count=2, base=ARRAY_D16,
             flags=(1 << 7) | (1 << 6) | (3 << 16) | (2 << 4))
    aniso3d_cycles += diff_array_case(
        "2D array D16 compare aniso TEX.GRAD", aniso3d_prog, image, bank)
    positive += 1
    print(f"info: anisotropy 3D/compare differential cycles={aniso3d_cycles}")

    # ------------------------------------------------------------------
    # G6.6k: bounded cube / cube-array differential.  Directions cover all
    # six faces, edges, corners, tie ordering and scaled magnitudes; cube
    # arrays use two cubes (12 face layers) with layer rounding.  The
    # RefBackend/TMU contract is face-local exact Q16.16 S/T mapping.
    # ------------------------------------------------------------------
    cprog, cimage, cbank = build_cube_data()
    cbprog = assembler.assemble_file(CUBE_BASIC_SRC)
    cdprog = assembler.assemble_file(CUBE_DREF_SRC)
    ctprog = assembler.assemble_file(CUBE_TLD_SRC)
    cshprog = assembler.assemble_file(CUBE_SHADOW_SRC)

    def overlay_cube(program):
        img = bytearray(program.image())
        if len(img) < 0x8000:
            img.extend(b"\0" * (0x8000 - len(img)))
        img[0x1000:] = cimage[0x1000:]
        return img

    def cube_desc(**kw):
        base = dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=32,
                    fmt=0, mip_count=3, mip_stride=0, flags=0,
                    base=CUBE_TEX, layer_count=6)
        base.update(kw)
        return base

    single_nearest = cube_desc(flags=CUBE_FLAG | (15 << 23))
    single_linear = cube_desc(filt=1, flags=CUBE_FLAG | (15 << 23))
    single_trilinear = cube_desc(
        filt=1, flags=CUBE_FLAG | 2 | (15 << 23))
    array_base = dict(base=CUBE_ARRAY_TEX, layer_count=12)
    array_nearest = cube_desc(
        flags=CUBE_FLAG | (1 << 7) | (15 << 23), **array_base)
    array_linear = cube_desc(
        filt=1, flags=CUBE_FLAG | (1 << 7) | (15 << 23), **array_base)
    array_trilinear = cube_desc(
        filt=1, flags=CUBE_FLAG | (1 << 7) | 2 | (15 << 23), **array_base)
    array_aniso = cube_desc(
        filt=0, flags=CUBE_FLAG | (1 << 7) | (2 << 4) | (15 << 23),
        **array_base)

    cube_cases = [
        ("cube rgba8 nearest", single_nearest, "cube"),
        ("cube rgba8 linear", single_linear, "cube"),
        ("cube rgba8 linear repeat", cube_desc(
            filt=1, wu=1, wv=1, flags=CUBE_FLAG | (15 << 23)), "cube"),
        ("cube rgba8 linear mirror clamp", cube_desc(
            filt=1, wu=4, wv=4, flags=CUBE_FLAG | (15 << 23)), "cube"),
        ("cube rgba8 trilinear txl/grad", single_trilinear, "cube"),
        ("cube array rgba8 nearest", array_nearest, "cube"),
        ("cube array rgba8 linear", array_linear, "cube"),
        ("cube array rgba8 trilinear", array_trilinear, "cube"),
        ("cube array rgba8 grad aniso", array_aniso, "cube"),
        ("cube rgba8 linear MIN reduction",
         cube_desc(filt=1, flags=CUBE_FLAG | (15 << 23) | (1 << 16)),
         "cube"),
        ("cube rgba8 linear MAX reduction",
         cube_desc(filt=1, flags=CUBE_FLAG | (15 << 23) | (2 << 16)),
         "cube"),
        ("cube rgba8 trilinear MIN reduction",
         cube_desc(filt=1,
                   flags=CUBE_FLAG | 2 | (15 << 23) | (1 << 16)),
         "cube"),
        ("cube BC1 nearest", cube_desc(
            filt=0, width=8, height=8, pitch=16, fmt=4, mip_count=1,
            base=CUBE_BC, flags=CUBE_FLAG), "basic"),
        ("cube BC1 linear", cube_desc(
            filt=1, width=8, height=8, pitch=16, fmt=4, mip_count=1,
            base=CUBE_BC, flags=CUBE_FLAG), "basic"),
        ("cube ASTC 4x4 nearest", cube_desc(
            filt=0, width=4, height=4, pitch=16, fmt=16, mip_count=1,
            base=CUBE_ASTC, flags=CUBE_FLAG), "basic"),
        ("cube ASTC 4x4 linear", cube_desc(
            filt=1, width=4, height=4, pitch=16, fmt=16, mip_count=1,
            base=CUBE_ASTC, flags=CUBE_FLAG), "basic"),
        ("cube RGBA8_UINT nearest", cube_desc(
            filt=0, width=4, height=4, pitch=16, fmt=2, mip_count=1,
            base=CUBE_INT_U, flags=CUBE_FLAG), "basic"),
        ("cube RGBA8_SINT nearest", cube_desc(
            filt=0, width=4, height=4, pitch=16, fmt=3, mip_count=1,
            base=CUBE_INT_I, flags=CUBE_FLAG), "basic"),
        ("cube array RGBA8_UINT nearest", cube_desc(
            filt=0, width=4, height=4, pitch=16, fmt=2, mip_count=1,
            base=CUBE_INT_ARRAY_U, layer_count=12,
            flags=CUBE_FLAG | (1 << 7)), "basic"),
        ("cube array RGBA8_SINT nearest", cube_desc(
            filt=0, width=4, height=4, pitch=16, fmt=3, mip_count=1,
            base=CUBE_INT_ARRAY_I, layer_count=12,
            flags=CUBE_FLAG | (1 << 7)), "basic"),
    ]
    for fmt in (12, 13, 14, 15):
        for filt, label in ((0, "nearest"), (1, "linear")):
            cube_cases.append((
                "cube format %d compare %s" % (fmt, label),
                cube_desc(filt=filt, width=4, height=4,
                          pitch=CUBE_DEPTH_PITCH[fmt], fmt=fmt, mip_count=1,
                          base=CUBE_DEPTH[fmt], layer_count=6,
                          flags=CUBE_FLAG | (1 << 6) | (3 << 16)),
                "dref"))
    cube_cases.append((
        "cube array R8 compare linear",
        cube_desc(filt=1, width=4, height=4, pitch=4, fmt=12, mip_count=1,
                  base=CUBE_DEPTH[12], layer_count=12,
                  flags=CUBE_FLAG | (1 << 7) | (1 << 6) | (3 << 16)),
        "dref"))
    cube_cases.append((
        "cube R8 implicit-LOD compare nearest",
        cube_desc(filt=0, width=4, height=4, pitch=4, fmt=12, mip_count=1,
                  base=CUBE_DEPTH[12], layer_count=6,
                  flags=CUBE_FLAG | (1 << 6) | (3 << 16)),
        "shadow"))
    cube_cases.append((
        "cube seamless R8 implicit-LOD compare linear",
        cube_desc(filt=1, width=4, height=4, pitch=4, fmt=12, mip_count=1,
                  base=CUBE_DEPTH[12], layer_count=6,
                  flags=CUBE_FLAG | (1 << 6) | (3 << 16)),
        "shadow"))
    cube_cases.append((
        "cube array R8 implicit-LOD compare linear",
        cube_desc(filt=1, width=4, height=4, pitch=4, fmt=12, mip_count=1,
                  base=CUBE_DEPTH[12], layer_count=12,
                  flags=CUBE_FLAG | (1 << 7) | (1 << 6) | (3 << 16)),
        "shadow"))
    # G6.6p: shadow-compare anisotropy on cube/cube-array (explicit TEX and
    # implicit-LOD TEX.CUBE).
    cube_cases.append((
        "cube R8 compare aniso explicit",
        cube_desc(filt=0, width=4, height=4, pitch=4, fmt=12, mip_count=1,
                  base=CUBE_DEPTH[12], layer_count=6,
                  flags=CUBE_FLAG | (1 << 6) | (3 << 16) | (3 << 4)),
        "dref"))
    cube_cases.append((
        "cube R8 implicit-LOD compare aniso nearest",
        cube_desc(filt=0, width=4, height=4, pitch=4, fmt=12, mip_count=1,
                  base=CUBE_DEPTH[12], layer_count=6,
                  flags=CUBE_FLAG | (1 << 6) | (3 << 16) | (3 << 4)),
        "shadow"))
    cube_cases.append((
        "cube seamless R8 implicit-LOD compare aniso linear",
        cube_desc(filt=1, width=4, height=4, pitch=4, fmt=12, mip_count=1,
                  base=CUBE_DEPTH[12], layer_count=6,
                  flags=CUBE_FLAG | (1 << 6) | (3 << 16) | (2 << 4)),
        "shadow"))
    cube_cases.append((
        "cube array R8 implicit-LOD compare aniso linear",
        cube_desc(filt=1, width=4, height=4, pitch=4, fmt=12, mip_count=1,
                  base=CUBE_DEPTH[12], layer_count=12,
                  flags=CUBE_FLAG | (1 << 7) | (1 << 6) | (3 << 16) |
                        (3 << 4)),
        "shadow"))

    cube_cycles = 0
    for cname, desc, pkind in cube_cases:
        if pkind == "cube":
            prog_i, image = cprog, bytearray(cimage)
        elif pkind == "basic":
            prog_i, image = cbprog, overlay_cube(cbprog)
        elif pkind == "shadow":
            prog_i, image = cshprog, overlay_cube(cshprog)
        else:
            prog_i, image = cdprog, overlay_cube(cdprog)
        bank = bytearray(cbank)
        put_desc(image, bank, **desc)
        cube_cycles += diff_array_case(cname, prog_i, image, bank)
        positive += 1

    # Direct face mapping evidence: +X,-X,+Y,-Y,+Z,-Z axis directions sample
    # the exact center texel (4,4) of their face layer at mip 0.
    def face_pixel(layer, mip, x, y, c):
        return (17 + layer * 29 + mip * 11 + x * 7 + y * 5 + c * 47) & 0xFF
    image = bytearray(cimage)
    bank = bytearray(cbank)
    put_desc(image, bank, **single_nearest)
    ref = run_emulator(cprog, bytes(image), bank, expect_fault=False,
                       tld_oob=False)
    face_ok = True
    for face in range(6):
        for ch in range(4):
            got = int.from_bytes(
                ref.memory[OUT_TEX + face * 16 + ch * 4:
                           OUT_TEX + face * 16 + ch * 4 + 4], "little")
            want = f32_bits(face_pixel(face, 0, 4, 4, ch) / 255.0)
            if got != want:
                face_ok = False
    check("cube six face axis mapping centers exact", face_ok,
          "faces 0..5 (+X,-X,+Y,-Y,+Z,-Z) sample texel (4,4) of layer 0..5")

    # Direct cube-array layer selection: cube index 0.0/0.5/1.0/-0.5 rounds
    # to faces 0/6/6/0 for the +X direction.
    image = bytearray(cimage)
    bank = bytearray(cbank)
    dirs_idx = [(1.0, 0.0, 0.0)] * 32
    layers_idx = [0.0, 0.5, 1.0, -0.5] + [0.0] * 28
    for i, (x, y, z) in enumerate(dirs_idx):
        struct.pack_into("<II", image, CUBE_XY + i * 8,
                         f32_bits(x), f32_bits(y))
        struct.pack_into("<I", image, CUBE_Z + i * 4, f32_bits(z))
        struct.pack_into("<I", image, CUBE_LAYER + i * 4,
                         f32_bits(layers_idx[i]))
    put_desc(image, bank, **array_nearest)
    ref = run_emulator(cprog, bytes(image), bank, expect_fault=False,
                       tld_oob=False)
    want_layers = [0, 6, 6, 0]
    layer_ok = True
    for lane, layer in enumerate(want_layers):
        for ch in range(4):
            got = int.from_bytes(
                ref.memory[OUT_TEX + lane * 16 + ch * 4:
                           OUT_TEX + lane * 16 + ch * 4 + 4], "little")
            # Array-image fill used the tag=1 face offset (layer + 13).
            want = f32_bits(face_pixel(layer + 13, 0, 4, 4, ch) / 255.0)
            if got != want:
                layer_ok = False
    check("cube array layer = face + cubeIndex*6 exact", layer_ok,
          "cube indices 0.0/0.5/1.0/-0.5 select layers 0/6/6/0")

    # G6.6n seamless cross-face cube differential and directed expected taps.
    seam_dirs = [(0.9, 0.0, 1.0), (0.9, 0.9, 1.0),
                 (-0.9, 0.0, 1.0), (0.0, 0.9, 1.0)] * 8
    image = bytearray(cimage)
    bank = bytearray(cbank)
    for i, (sx, sy, sz) in enumerate(seam_dirs):
        struct.pack_into("<II", image, CUBE_XY + i * 8,
                         f32_bits(sx), f32_bits(sy))
        struct.pack_into("<I", image, CUBE_Z + i * 4, f32_bits(sz))
        struct.pack_into("<I", image, CUBE_LAYER + i * 4, f32_bits(0.0))
    put_desc(image, bank, **single_linear)
    cube_cycles += diff_array_case("cube rgba8 seamless edges/corners",
                                    cprog, image, bank)
    positive += 1

    def seam_blend(p00, p10, p01, p11, txv, tyv):
        h0 = p00 * (65536 - txv) + p10 * txv
        h1 = p01 * (65536 - txv) + p11 * txv
        return ((h0 * (65536 - tyv) + h1 * tyv + (1 << 31)) >> 32) & 0xFF

    def check_seam_lane(label, prog_i, image, bank, lane, want):
        ref = run_emulator(prog_i, bytes(image), bank, expect_fault=False,
                           tld_oob=False)
        ok = True
        for ch in range(4):
            got = int.from_bytes(
                ref.memory[OUT_TEX + lane * 16 + ch * 4:
                           OUT_TEX + lane * 16 + ch * 4 + 4], "little")
            if got != f32_bits(want[ch] / 255.0):
                ok = False
        check(label, ok, "seam taps cross faces with exact blend")

    image = bytearray(cimage)
    bank = bytearray(cbank)
    for i, (sx, sy, sz) in enumerate(seam_dirs):
        struct.pack_into("<II", image, CUBE_XY + i * 8,
                         f32_bits(sx), f32_bits(sy))
        struct.pack_into("<I", image, CUBE_Z + i * 4, f32_bits(sz))
        struct.pack_into("<I", image, CUBE_LAYER + i * 4, f32_bits(0.0))
    put_desc(image, bank, **single_linear)
    # (0.9,0,1) -> +Z face, tx=6552, ty=32768; Vulkan face table tc=-y
    # keeps the +X seam tap at (0,3)/(0,4) without vertical flip, and the
    # (0.9,0.9,1) corner maps its x0+1/y0-1 taps to +Y/+X corners with
    # ty=(tq*8 - 32768) & 0xffff = 58984.
    edge_want = [seam_blend(face_pixel(4, 0, 7, 3, c),
                            face_pixel(0, 0, 0, 3, c),
                            face_pixel(4, 0, 7, 4, c),
                            face_pixel(0, 0, 0, 4, c),
                            6552, 32768) for c in range(4)]
    corner_want = [seam_blend(face_pixel(2, 0, 7, 7, c),
                              face_pixel(2, 0, 7, 7, c),
                              face_pixel(4, 0, 7, 0, c),
                              face_pixel(0, 0, 0, 0, c),
                              6552, 58984) for c in range(4)]
    check_seam_lane("cube seamless edge tap blend exact", cprog, image,
                    bank, 0, edge_want)
    check_seam_lane("cube seamless corner tap blend exact", cprog, image,
                    bank, 1, corner_want)

    # Cube array layer 1.0 (cube 1): taps stay on cube 1 layers 6..11.
    image = bytearray(cimage)
    bank = bytearray(cbank)
    for i, (sx, sy, sz) in enumerate(seam_dirs):
        struct.pack_into("<II", image, CUBE_XY + i * 8,
                         f32_bits(sx), f32_bits(sy))
        struct.pack_into("<I", image, CUBE_Z + i * 4, f32_bits(sz))
        struct.pack_into("<I", image, CUBE_LAYER + i * 4, f32_bits(1.0))
    put_desc(image, bank, **array_linear)
    array_want = [seam_blend(face_pixel(23, 0, 7, 3, c),
                             face_pixel(19, 0, 0, 3, c),
                             face_pixel(23, 0, 7, 4, c),
                             face_pixel(19, 0, 0, 4, c),
                             6552, 32768) for c in range(4)]
    check_seam_lane("cube array seamless edge same-cube exact", cprog,
                    image, bank, 0, array_want)

    def expect_cube_fault(label, prog_i, image, bank, code, dump_name):
        run_emulator(prog_i, bytes(image), bank, expect_fault=True,
                     tld_oob=False)
        dump = os.path.join(build, dump_name)
        cyc, status, fc, out = run_rtl(args.sim, bytes(image), dump, build)
        check(label, status & 0x4 != 0 and fc == code,
              f"cycles={cyc} status=0x{status:x} fault={fc}")
        return cyc

    cube_bad_desc = [
        ("cube single layer count 0", dict(layer_count=0)),
        ("cube single layer count 5", dict(layer_count=5)),
        ("cube single layer count 7", dict(layer_count=7)),
        ("cube single layer count 12", dict(layer_count=12)),
        ("cube array layer count 5",
         dict(layer_count=5, flags=CUBE_FLAG | (1 << 7))),
        ("cube array layer count 7",
         dict(layer_count=7, flags=CUBE_FLAG | (1 << 7))),
        ("cube array layer count 64",
         dict(layer_count=64, flags=CUBE_FLAG | (1 << 7))),
        ("non-cube descriptor with layer count",
         dict(layer_count=6, flags=0)),
        ("cube non-square faces", dict(width=8, height=4, pitch=32)),
    ]
    for label, over in cube_bad_desc:
        image = bytearray(cimage)
        bank = bytearray(cbank)
        desc = single_nearest.copy()
        desc.update(over)
        put_desc(image, bank, **desc)
        cube_cycles += expect_cube_fault(label, cprog, image, bank, 1,
                                         "tex_cube_bad_desc.dump")
        faults += 1
    # Bounded cube TLD gather taps (OpImageGather lowers to four TLD fetches
    # with tap selector 0..3 in ra+2, signed cube index in ra+7).
    def tld_cube_image(layer_i32=None, taps=None):
        img = overlay_cube(ctprog)
        for i in range(32):
            tv = (i & 3) if taps is None else taps[i]
            struct.pack_into("<I", img, CUBE_LOD + i * 4, tv & 0xFFFFFFFF)
            if layer_i32 is not None:
                struct.pack_into("<i", img, CUBE_LAYER + i * 4,
                                 layer_i32[i])
        return img
    tld_layers = [(i & 1) for i in range(32)]
    for label, desc, img in [
            ("cube rgba8 TLD gather taps", single_nearest,
             tld_cube_image()),
            ("cube array rgba8 TLD gather taps", array_nearest,
             tld_cube_image(layer_i32=tld_layers)),
            ("cube rgba8 TLD gather tap xor", single_nearest,
             tld_cube_image(taps=[(i * 3) & 3 for i in range(32)])),
            ("cube D32 raw-depth TLD gather taps",
             cube_desc(width=4, height=4, pitch=16, fmt=15, mip_count=1,
                       base=CUBE_DEPTH[15], layer_count=6,
                       flags=CUBE_FLAG | (1 << 6) | (3 << 16)),
             tld_cube_image()),
            ("cube array D32 raw-depth TLD gather taps",
             cube_desc(width=4, height=4, pitch=16, fmt=15, mip_count=1,
                       base=CUBE_DEPTH[15], layer_count=12,
                       flags=CUBE_FLAG | (1 << 7) | (1 << 6) | (3 << 16)),
             tld_cube_image(layer_i32=tld_layers))]:
        bank = bytearray(cbank)
        put_desc(img, bank, **desc)
        cube_cycles += diff_array_case(label, ctprog, img, bank)
        positive += 1
    # Invalid cube TLD tap selector (5; selector 4 is the bounded cube
    # integer texel-fetch encoding) faults code 1.
    image = tld_cube_image(taps=[5] * 32)
    bank = bytearray(cbank)
    put_desc(image, bank, **single_nearest)
    cube_cycles += expect_cube_fault("cube TLD tap selector 5 faults code 1",
                                     ctprog, image, bank, 1,
                                     "tex_cube_tld_tap.dump")
    faults += 1
    # Out-of-range cube-array index (2 of 2) faults code 3.
    image = tld_cube_image(layer_i32=[2] * 32)
    bank = bytearray(cbank)
    put_desc(image, bank, **array_nearest)
    cube_cycles += expect_cube_fault("cube TLD layer 2 of 2 faults code 3",
                                     ctprog, image, bank, 3,
                                     "tex_cube_tld_layer.dump")
    faults += 1
    # TEX.CUBE on a non-cube descriptor and legacy TEX.GRAD cube compare are
    # rejected loudly.
    image = overlay_cube(cshprog)
    bank = bytearray(cbank)
    put_desc(image, bank, **cube_desc(
        filt=0, width=4, height=4, pitch=4, fmt=12, mip_count=1,
        base=CUBE_DEPTH[12], layer_count=0,
        flags=(1 << 6) | (3 << 16)))
    cube_cycles += expect_cube_fault(
        "TEX.CUBE non-cube descriptor faults code 1", cshprog, image, bank,
        1, "tex_cube_shadow_2d.dump")
    faults += 1
    # Legacy TEX.GRAD cube compare (reference slot conflicts with z) faults.
    gprog_c = assembler.assemble_file(GRAD_SRC)
    image = bytearray(gprog_c.image())
    if len(image) < 0x8000:
        image.extend(b"\0" * (0x8000 - len(image)))
    image[0x1000:] = cimage[0x1000:]
    bank = bytearray(cbank)
    put_desc(image, bank, **cube_desc(
        filt=0, width=4, height=4, pitch=4, fmt=12, mip_count=1,
        base=CUBE_DEPTH[12], layer_count=6,
        flags=CUBE_FLAG | (1 << 6) | (3 << 16)))
    cube_cycles += expect_cube_fault(
        "cube compare implicit-LOD TEX.GRAD faults code 1",
        gprog_c, image, bank, 1, "tex_cube_cmp_grad.dump")
    faults += 1
    # Zero/NaN directions and out-of-range cube array indices fault code 3.
    image = bytearray(cimage)
    bank = bytearray(cbank)
    struct.pack_into("<II", image, CUBE_XY, f32_bits(0.0), f32_bits(0.0))
    struct.pack_into("<I", image, CUBE_Z, f32_bits(0.0))
    put_desc(image, bank, **single_nearest)
    cube_cycles += expect_cube_fault("cube zero direction faults code 3",
                                     cprog, image, bank, 3,
                                     "tex_cube_zero.dump")
    faults += 1
    image = bytearray(cimage)
    bank = bytearray(cbank)
    struct.pack_into("<I", image, CUBE_XY, 0x7FC00000)  # NaN x
    struct.pack_into("<I", image, CUBE_XY + 4, 0)
    struct.pack_into("<I", image, CUBE_Z, 0)
    put_desc(image, bank, **single_nearest)
    cube_cycles += expect_cube_fault("cube NaN direction faults code 3",
                                     cprog, image, bank, 3,
                                     "tex_cube_nan_dir.dump")
    faults += 1
    cube_layer_bad = [
        ("cube array index 2 of 2 faults code 3", f32_bits(2.0)),
        ("cube array index -1 faults code 3", f32_bits(-1.0)),
        ("cube array index NaN faults code 3", 0x7FC00000),
        ("cube array index inf faults code 3", 0x7F800000),
    ]
    for label, bits in cube_layer_bad:
        image = bytearray(cimage)
        bank = bytearray(cbank)
        struct.pack_into("<I", image, CUBE_LAYER, bits)
        put_desc(image, bank, **array_nearest)
        cube_cycles += expect_cube_fault(label, cprog, image, bank, 3,
                                         "tex_cube_bad_layer.dump")
        faults += 1
    print(f"info: cube differential cycles={cube_cycles}")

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

    # Anisotropy does not apply to TLD: the TEX kernel faults when the same
    # descriptor is used by the unfiltered texel fetch.
    image = bytearray(base_image)
    bank = bytearray(base_bank)
    put_desc(image, bank, filt=0, wu=0, wv=0, flags=1 << 4)
    run_emulator(prog, bytes(image), bank, expect_fault=True, tld_oob=False)
    dump = os.path.join(build, "tex_aniso_tld.dump")
    cycles, status, code, out = run_rtl(args.sim, bytes(image), dump, build)
    total_cycles += cycles
    check("anisotropy with TLD faults", status & 0x4 != 0 and code == 1,
          f"cycles={cycles} status=0x{status:x} fault={code}")
    faults += 1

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

    faults += 3  # TLD out-of-range, invalid descriptor, non-uniform rb
    total_cycles += array_cycles + cube_cycles
    print(f"tex-sim summary: {positive} positive cases exact, {faults} "
          f"fault cases, cycles={total_cycles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
