#!/usr/bin/env python3
"""Bounded raw RTL differential for G6.6r (volume TXL + ASTC footprints).

Exercises raw AISA TEX/TLD/TXL records against the fixed-point Python emulator
and the Verilator RTL simulator, word-for-word, printing the compared byte
counts and measured cycles.  Cases:
  * 3D volume TXL colour nearest/linear (mip depth halving, W clamp/repeat)
  * (3D volume shadow compare is covered by the ICD/RTL draw row; compare+TXL
    is loudly rejected by the descriptor contract)
  * ASTC 5x4 footprint image (7x6, 2x2 blocks) TEX/TLD nearest/linear
  * ASTC 4x4 partial-footprint image (6x5, 2x2 blocks) TEX/TLD nearest
  * G6.6r.4 bounded compressed 3D ASTC volumes: 4x4/6x6/8x8 UNORM/sRGB,
    mips/nearest/linear/trilinear z-slice sampling, padded edge blocks and
    loud rejection of non-standard/reserved/HDR/dual-plane combinations.
  * G6.6r.4/Batch14 X1 bounded compressed 3D BC1..BC5 volumes (4x4 blocks) and
    standard 2D-slice ASTC footprints: mips/nearest/linear/trilinear z-slice
    sampling, padded edge blocks and loud rejection of non-standard/reserved/
    HDR/dual-plane combinations.
  * G6.9g/rptmux S3.3 additive ASTC HDR RGBA16F internal formats 64..77
    (2D) and 78..91 (2D-slice volumes): exact half->float32 TEX/TLD output
    vs the emulator plus loud rejection of linear filtering, flags, mips,
    wrong volume IDs, reserved/BC6H/BC7 and non-standard footprint forms.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "sw"))

import run_tex_sim as rt  # noqa: E402
from aurora_asm import assembler, astc, bc  # noqa: E402

TXL3D_SRC = os.path.join(ROOT, "tests/programs/tex_txl3d.s")
ASTC_HEX = {
    "mixed": "5300cd2950f479900100a86e5433ca19",
    "zero": "530015903db865e00100000000000000",
    "dual": "418491293ca451b865cc01c0cc33cc33",
    "part": "afc91930c31873711e042e2017118410",
}


def blk(name: str) -> bytes:
    return bytes.fromhex(ASTC_HEX.get(name, ASTC_HEX["mixed"]))


def run_diff(sim, name, prog, image, bank, tmp, dump_size=rt.DUMP_SIZE):
    ref = rt.run_emulator(prog, bytes(image), bank, expect_fault=False,
                          tld_oob=False)
    dump = os.path.join(tmp, "volsurf.dump")
    cycles, status, code, out = rt.run_rtl(sim, bytes(image), dump, tmp)
    if status & 0x2 == 0 or status & 0x4 != 0:
        raise SystemExit(f"FAIL {name}: status=0x{status:x} fault={code}\n{out}")
    with open(dump, "rb") as fh:
        got = fh.read()
    want = bytes(ref.memory[rt.OUT_TEX:rt.OUT_TEX + dump_size])
    if got != want:
        for off in range(0, len(got), 4):
            g = int.from_bytes(got[off:off + 4], "little")
            w = int.from_bytes(want[off:off + 4], "little")
            if g != w:
                raise SystemExit(
                    f"FAIL {name}: mismatch at 0x{rt.OUT_TEX + off:04x}: "
                    f"{g:08x} != {w:08x}")
    rt.check(name + " RTL exact", True,
             f"{len(got)} bytes match, cycles={cycles}")
    return cycles


def fill_uv_lod_ref_w(image, uvs, lods, refs, ws):
    for i in range(32):
        u, v = uvs[i % len(uvs)]
        struct.pack_into("<II", image, rt.UV_ADDR + i * 8, rt.f32_bits(u),
                         rt.f32_bits(v))
        struct.pack_into("<I", image, rt.LOD_ADDR + i * 4,
                         rt.f32_bits(lods[i % len(lods)]))
        struct.pack_into("<I", image, rt.REF_ADDR + i * 4,
                         rt.f32_bits(refs[i % len(refs)]))
        struct.pack_into("<I", image, rt.LAYER_F + i * 4,
                         rt.f32_bits(ws[i % len(ws)]))


def run_volume_txl(sim, tmp):
    prog = assembler.assemble_file(TXL3D_SRC)
    base_img = bytearray(prog.image())
    if len(base_img) < 0x5000:
        base_img.extend(b"\0" * (0x5000 - len(base_img)))
    rt.fill_volume_color(base_img)
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    uvs = [(0.0, 0.0), (0.29, 0.71), (0.5, 0.5), (0.95, 0.14),
           (-0.25, 1.25), (0.37, 0.83)]
    lods = [0.0, 0.5, 1.0, 1.5, 2.0, 0.25]
    refs = [0.05, 0.25, 0.5, 0.75, 0.95, 0.333]
    ws = [-0.25, 0.0, 0.24, 0.51, 1.25, 2.75]
    cycles = 0
    for filt, label in ((0, "nearest"), (1, "linear")):
        image = bytearray(base_img)
        fill_uv_lod_ref_w(image, uvs, lods, refs, ws)
        b = bytearray(bank)
        rt.put_desc(image, b, filt=filt, wu=0, wv=0, width=8, height=8,
                    pitch=32, mip_count=3, layer_count=4,
                    base=rt.VOLUME_TEX,
                    flags=(1 << 28) | (1 << 29) | (15 << 23))
        cycles += run_diff(sim, "volume TXL colour " + label, prog, image, b,
                           tmp)
    return cycles


def run_astc_case(sim, tmp, label, fmt, width, height, pitch, blocks,
                  filts, flags=0):
    prog = assembler.assemble_file(rt.SRC)
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    uvs = [(0.0, 0.0), (0.13, 0.21), (0.33, 0.5), (0.61, 0.77),
           (0.95, 0.08), (0.5, 0.95), (0.77, 0.33), (1.0, 1.0)]
    cycles = 0
    for filt in filts:
        image = bytearray(prog.image())
        if len(image) < 0x3000:
            image.extend(b"\0" * (0x3000 - len(image)))
        base = 0x2800
        image[base:base + len(blocks)] = blocks
        for i in range(32):
            u, v = uvs[i % len(uvs)]
            struct.pack_into("<II", image, rt.UV_ADDR + i * 8,
                             rt.f32_bits(u), rt.f32_bits(v))
            struct.pack_into("<ii", image, rt.XY_ADDR + i * 8,
                             i % width, (i // width) % height)
        b = bytearray(bank)
        rt.put_desc(image, b, filt=filt, wu=0, wv=0, width=width,
                    height=height, pitch=pitch, fmt=fmt, mip_count=1,
                    base=base, flags=flags)
        cycles += run_diff(
            sim, f"ASTC {label} {'linear' if filt else 'nearest'}", prog,
            image, b, tmp)
    return cycles



def fill_astc_volume(image, base, fmt, width, height, depth, mips, blocks):
    """Write packed 2D-slice ASTC volume mip levels; return bytes used."""
    bw, bh = rt.astc.block_dims(fmt)
    off = base
    for mip in range(mips):
        w = max(1, width >> mip)
        h = max(1, height >> mip)
        d = max(1, depth >> mip)
        nxb = (w + bw - 1) // bw
        nyb = (h + bh - 1) // bh
        pitch = nxb * 16
        slice_bytes = pitch * nyb
        for z in range(d):
            for by in range(nyb):
                for bx in range(nxb):
                    blk_data = blocks[(mip * 3 + z * 2 + by + bx) %
                                      len(blocks)]
                    pos = off + z * slice_bytes + by * pitch + bx * 16
                    image[pos:pos + 16] = blk_data
        off += slice_bytes * d
    return off - base


def run_astc_volume(sim, tmp):
    prog = assembler.assemble_file(TXL3D_SRC)
    blocks = [blk("mixed"), blk("zero"), blk("part")]
    image_base = bytearray(prog.image())
    if len(image_base) < 0x5000:
        image_base.extend(b"\0" * (0x5000 - len(image_base)))
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    uvs = [(0.0, 0.0), (0.17, 0.29), (0.5, 0.5), (0.83, 0.71),
           (0.99, 0.03), (0.04, 0.97), (0.31, 0.67), (0.68, 0.12),
           (0.22, 0.43), (0.57, 0.88), (0.91, 0.36), (0.41, 0.74)]
    lods = [0.0, 0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 0.25, 1.1, 0.9]
    ws = [-0.25, 0.0, 0.13, 0.24, 0.26, 0.49, 0.51, 0.74, 0.76, 0.99, 1.0,
          1.25]
    refs = [0.0] * len(ws)
    cases = [
        ("ASTC 4x4 volume nearest", dict(filt=0, wu=0, wv=0, width=8,
                                         height=8, pitch=32, mip_count=3,
                                         layer_count=4, fmt=16, base=0x3000,
                                         flags=(1 << 28) | (15 << 23))),
        ("ASTC 4x4 volume linear", dict(filt=1, wu=0, wv=0, width=8,
                                        height=8, pitch=32, mip_count=3,
                                        layer_count=4, fmt=16, base=0x3000,
                                        flags=(1 << 28) | (15 << 23))),
        ("ASTC 4x4 volume trilinear mips", dict(filt=1, wu=1, wv=1, width=8,
                                                height=8, pitch=32,
                                                mip_count=3, layer_count=4,
                                                fmt=16, base=0x3000,
                                                flags=(1 << 28) | 2 |
                                                      (15 << 23))),
        ("ASTC 4x4 sRGB volume linear", dict(filt=1, wu=0, wv=0, width=8,
                                             height=8, pitch=32, mip_count=3,
                                             layer_count=4, fmt=17,
                                             base=0x3000,
                                             flags=(1 << 28) | (15 << 23))),
        ("ASTC 6x6 volume linear", dict(filt=1, wu=0, wv=0, width=12,
                                        height=12, pitch=32, mip_count=2,
                                        layer_count=3, fmt=18, base=0x3000,
                                        flags=(1 << 28) | (15 << 23))),
        ("ASTC 8x8 padded volume trilinear",
         dict(filt=1, wu=0, wv=0, width=10, height=10, pitch=32,
              mip_count=2, layer_count=2, fmt=20, base=0x3000,
              flags=(1 << 28) | 2 | (15 << 23))),
    ]
    cycles = 0
    for label, desc in cases:
        image = bytearray(image_base)
        fmt = desc["fmt"]
        fill_astc_volume(image, desc["base"], fmt, desc["width"],
                         desc["height"], desc["layer_count"],
                         desc["mip_count"], blocks)
        fill_uv_lod_ref_w(image, uvs, lods, refs[:len(lods)], ws)
        b = bytearray(bank)
        rt.put_desc(image, b, **desc)
        cycles += run_diff(sim, label, prog, image, b, tmp)
    # Loud rejection cases: BC volume, non-standard/reserved ASTC footprint,
    # HDR-profile volume and dual-plane block in a volume.
    def expect_fault(label, image, bank, code):
        rt.run_emulator(prog, bytes(image), bank, expect_fault=True,
                        tld_oob=False)
        dump = os.path.join(tmp, "volsurf_fault.dump")
        cyc, status, fcode, out = rt.run_rtl(sim, bytes(image), dump, tmp)
        if not (status & 0x4 != 0 and fcode == code):
            raise SystemExit(
                f"FAIL {label}: status=0x{status:x} fault={fcode} want {code}\n"
                f"{out}")
        rt.check(label, True, f"cycles={cyc} fault={fcode}")
        return cyc

    base_image = bytearray(image_base)
    fill_uv_lod_ref_w(base_image, uvs, lods, refs[:len(lods)], ws)
    for label, over, code in [
        ("ASTC volume non-standard footprint faults code 1",
         dict(fmt=44, width=6, height=4, pitch=16, mip_count=1,
              layer_count=1, base=0x3000, flags=1 << 28), 1),
        ("ASTC volume reserved 3D footprint faults code 1",
         dict(fmt=60, width=4, height=4, pitch=16, mip_count=1,
              layer_count=1, base=0x3000, flags=1 << 28), 1),
        ("ASTC volume HDR profile faults code 1",
         dict(fmt=16, width=4, height=4, pitch=16, mip_count=1,
              layer_count=1, base=0x3000,
              flags=(1 << 28) | (1 << 31)), 1),
    ]:
        image = bytearray(base_image)
        b = bytearray(bank)
        desc = dict(filt=0, wu=0, wv=0, width=4, height=4, pitch=16,
                    mip_count=1, layer_count=1, fmt=16, base=0x3000,
                    flags=1 << 28)
        desc.update(over)
        rt.put_desc(image, b, **desc)
        cycles += expect_fault(label, image, b, code)
    # Dual-plane block inside a volume faults at decode time.
    image = bytearray(base_image)
    image[0x3000:0x3010] = blk("dual")
    b = bytearray(bank)
    rt.put_desc(image, b, filt=0, wu=0, wv=0, width=4, height=4, pitch=16,
                mip_count=1, layer_count=1, fmt=16, base=0x3000,
                flags=1 << 28)
    cycles += expect_fault("ASTC volume dual-plane block faults code 1",
                           image, b, 1)
    return cycles




def fill_bc_volume(image, base, fmt, width, height, depth, mips, blocks):
    """Write packed 2D-slice BC1..BC5 volume mip levels; return bytes used."""
    bb = bc.block_bytes(fmt)
    off = base
    for mip in range(mips):
        w = max(1, width >> mip)
        h = max(1, height >> mip)
        d = max(1, depth >> mip)
        nxb = (w + 3) // 4
        nyb = (h + 3) // 4
        pitch = nxb * bb
        slice_bytes = pitch * nyb
        for z in range(d):
            for by in range(nyb):
                for bx in range(nxb):
                    blk = blocks[(mip * 3 + z * 2 + by + bx) % len(blocks)]
                    pos = off + z * slice_bytes + by * pitch + bx * bb
                    image[pos:pos + bb] = blk
        off += slice_bytes * d
    return off - base


def run_bc_volume(sim, tmp):
    prog = assembler.assemble_file(TXL3D_SRC)
    image_base = bytearray(prog.image())
    if len(image_base) < 0x5000:
        image_base.extend(b"\0" * (0x5000 - len(image_base)))
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    uvs = [(0.0, 0.0), (0.17, 0.29), (0.5, 0.5), (0.83, 0.71),
           (0.99, 0.03), (0.04, 0.97), (0.31, 0.67), (0.68, 0.12),
           (0.22, 0.43), (0.57, 0.88), (0.91, 0.36), (0.41, 0.74)]
    lods = [0.0, 0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 0.25, 1.1, 0.9]
    ws = [-0.25, 0.0, 0.13, 0.24, 0.26, 0.49, 0.51, 0.74, 0.76, 0.99, 1.0,
          1.25]
    refs = [0.0] * len(ws)

    def blocks_for(fmt):
        bb = bc.block_bytes(fmt)
        return [bytes((seed * 37 + i * 53 + 11) & 0xFF for i in range(bb))
                for seed in range(3)]

    cases = [
        ("BC1 volume nearest z slices",
         dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=16, mip_count=1,
              layer_count=3, fmt=4, base=0x3000,
              flags=(1 << 28) | (15 << 23))),
        ("BC1 volume linear U/V/W",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=16, mip_count=1,
              layer_count=3, fmt=4, base=0x3000,
              flags=(1 << 28) | (15 << 23))),
        ("BC1 volume trilinear mip depth",
         dict(filt=1, wu=1, wv=1, width=8, height=8, pitch=16, mip_count=2,
              layer_count=3, fmt=4, base=0x3000,
              flags=(1 << 28) | 2 | (15 << 23))),
        ("BC2 volume linear 16-byte blocks",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32, mip_count=1,
              layer_count=2, fmt=6, base=0x3000,
              flags=(1 << 28) | (15 << 23))),
        ("BC4 volume nearest single channel",
         dict(filt=0, wu=0, wv=0, width=8, height=8, pitch=16, mip_count=1,
              layer_count=2, fmt=10, base=0x3000,
              flags=(1 << 28) | (15 << 23))),
        ("BC5 volume linear two channels",
         dict(filt=1, wu=0, wv=0, width=8, height=8, pitch=32, mip_count=1,
              layer_count=2, fmt=11, base=0x3000,
              flags=(1 << 28) | (15 << 23))),
    ]
    cycles = 0
    for label, desc in cases:
        image = bytearray(image_base)
        fmt = desc["fmt"]
        fill_bc_volume(image, desc["base"], fmt, desc["width"],
                       desc["height"], desc["layer_count"],
                       desc["mip_count"], blocks_for(fmt))
        fill_uv_lod_ref_w(image, uvs, lods, refs[:len(lods)], ws)
        b = bytearray(bank)
        rt.put_desc(image, b, **desc)
        cycles += run_diff(sim, label, prog, image, b, tmp)
    return cycles


def expect_fault(sim, tmp, label, prog, image, bank, code):
    rt.run_emulator(prog, bytes(image), bank, expect_fault=True, tld_oob=False)
    dump = os.path.join(tmp, "volsurf_fault.dump")
    cyc, status, fcode, out = rt.run_rtl(sim, bytes(image), dump, tmp)
    if not (status & 0x4 != 0 and fcode == code):
        raise SystemExit(
            f"FAIL {label}: status=0x{status:x} fault={fcode} want {code}\n"
            f"{out}")
    rt.check(label, True, f"cycles={cyc} fault={fcode}")
    return cyc


def run_astc_hdr_f16(sim, tmp):
    """G6.9g/rptmux S3.3 ASTC HDR RGBA16F additive IDs 64..91."""
    hdr7 = bytes.fromhex("53e03e9af9ad02fb5e381fcdfc56817d")
    hdrvoid = bytes.fromhex("fcffffffffffffff003c003800340000")
    ldr_mixed = blk("mixed")
    four = bytes.fromhex("435800404191f1c86efc1f0000000000")
    grid4_8x8 = bytes.fromhex("530059e0439d2b120100af19617cbd08")
    # Footprint-compatible block sets (HDR CEM7/void-extent, LDR mixed,
    # four-partition for 4x4; valid 8x6 and 12x12 blocks per tests header).
    blocks_by_fp = {
        64: [hdr7, hdrvoid, ldr_mixed, four],
        71: [grid4_8x8, hdrvoid],
        77: [ldr_mixed, hdrvoid],
    }
    cycles = 0
    # 2D additive RGBA16F formats: 4x4 (64), 8x6 (71), 12x12 (77).
    for fmt, width, height, pitch in (
        (64, 8, 8, 32),
        (71, 16, 16, 32),
        (77, 24, 12, 32),
    ):
        blocks = blocks_by_fp[fmt]
        bw, bh = rt.astc.block_dims(fmt)
        nblocks = ((width + bw - 1) // bw) * ((height + bh - 1) // bh)
        b = b"".join(blocks * ((nblocks + len(blocks) - 1) //
                               len(blocks)))
        cycles += run_astc_case(
            sim, tmp, f"HDR RGBA16F fmt{fmt}", fmt, width, height, pitch,
            b[:nblocks * 16], (0,), flags=0)

    # Volume additive RGBA16F formats: 4x4 (78), 8x6 (85), 12x12 (91).
    prog = assembler.assemble_file(rt.ARRAY_BASIC_SRC)
    base_image = bytearray(prog.image())
    if len(base_image) < 0x5000:
        base_image.extend(b"\0" * (0x5000 - len(base_image)))
    bank = bytearray(0x10000)
    struct.pack_into("<III", bank, 0x00, 1, 1, 1)
    struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
    struct.pack_into("<I", bank, 0x20, 32 * 1024)
    uvs = [(0.0, 0.0), (0.11, 0.23), (0.37, 0.61), (0.73, 0.19),
           (0.91, 0.87), (0.49, 0.52), (0.27, 0.79), (0.83, 0.41)]
    ws = [0.0, 0.25, 0.49, 0.51, 0.75, 0.99, 0.34, 0.66]
    for fmt, width, height, pitch, depth, base in (
        (78, 8, 8, 32, 3, 0x3000),
        (85, 16, 16, 32, 2, 0x4000),
        (91, 24, 12, 32, 2, 0x3000),
    ):
        image = bytearray(base_image)
        blocks = blocks_by_fp[fmt - 14]
        fill_astc_volume(image, base, fmt, width, height, depth, 1, blocks)
        for i in range(32):
            u, v = uvs[i % len(uvs)]
            struct.pack_into("<II", image, rt.UV_ADDR + i * 8,
                             rt.f32_bits(u), rt.f32_bits(v))
            struct.pack_into("<ii", image, rt.XY_ADDR + i * 8,
                             (i * 3) % width, (i * 5) % height)
            struct.pack_into("<I", image, rt.LAYER_F + i * 4,
                             rt.f32_bits(ws[i % len(ws)]))
            struct.pack_into("<i", image, rt.LAYER_I + i * 4,
                             i % depth)
        b = bytearray(bank)
        rt.put_desc(image, b, filt=0, wu=0, wv=0, width=width,
                    height=height, pitch=pitch, fmt=fmt, mip_count=1,
                    layer_count=depth, base=base,
                    flags=(1 << 28) | (15 << 23))
        cycles += run_diff(
            sim, f"HDR RGBA16F volume fmt{fmt}", prog, image, b, tmp)

    # Loud rejection matrix (descriptor/flag/format scope).
    def expect_fault(label, image, bank, code=1, prog_src=None):
        p = prog if prog_src is None else assembler.assemble_file(prog_src)
        rt.run_emulator(p, bytes(image), bank, expect_fault=True,
                        tld_oob=False)
        dump = os.path.join(tmp, "volsurf_hdr_bad.dump")
        cyc, status, fcode, out = rt.run_rtl(sim, bytes(image), dump, tmp)
        if not (status & 0x4 != 0 and fcode == code):
            raise SystemExit(
                f"FAIL {label}: status=0x{status:x} fault={fcode} want "
                f"{code}\n{out}")
        rt.check(label, True, f"cycles={cyc} fault={fcode}")
        return cyc

    bad2d_prog = assembler.assemble_file(rt.SRC)
    bad2d_image = bytearray(bad2d_prog.image())
    if len(bad2d_image) < 0x3000:
        bad2d_image.extend(b"\0" * (0x3000 - len(bad2d_image)))
    bad2d_image[0x2800:0x2810] = hdr7
    for i in range(32):
        struct.pack_into("<II", bad2d_image, rt.UV_ADDR + i * 8,
                         rt.f32_bits(0.0), rt.f32_bits(0.0))
        struct.pack_into("<ii", bad2d_image, rt.XY_ADDR + i * 8, 0, 0)
    bad_cases = [
        ("ASTC HDR RGBA16F linear filter faults code 1",
         dict(filt=1), 0x4000 | (1 << 31)),
        ("ASTC HDR RGBA16F sRGB flag faults code 1",
         dict(filt=0), 1),
        ("ASTC HDR RGBA16F mipCount>1 faults code 1",
         dict(filt=0, mip_count=2), 1),
        ("ASTC HDR RGBA16F ASTC_HDR profile flag faults code 1",
         dict(filt=0), 1 << 31),
        ("ASTC HDR RGBA16F 2D ID with volume flag faults code 1",
         dict(filt=0, flags=1 << 28, layer_count=2), 1),
        ("ASTC HDR RGBA16F volume ID without volume flag faults code 1",
         dict(filt=0, fmt=78), 1),
        ("ASTC HDR RGBA16F BC6H ID 92 faults code 1",
         dict(filt=0, fmt=92), 1),
        ("ASTC HDR RGBA16F BC7 ID 95 faults code 1",
         dict(filt=0, fmt=95), 1),
        ("ASTC HDR RGBA16F reserved ID 60 faults code 1",
         dict(filt=0, fmt=60), 1),
        ("ASTC HDR RGBA16F reserved ID 63 faults code 1",
         dict(filt=0, fmt=63), 1),
    ]
    for label, over, flags in bad_cases:
        image = bytearray(bad2d_image)
        b = bytearray(bank)
        desc = dict(filt=0, wu=0, wv=0, width=4, height=4, pitch=16,
                    fmt=64, mip_count=1, base=0x2800, flags=flags)
        desc.update(over)
        rt.put_desc(image, b, **desc)
        cycles += expect_fault(label, image, b, 1, rt.SRC)
    # Volume-scope negative forms use the volume raw kernel.
    badvol_image = bytearray(base_image)
    fill_astc_volume(badvol_image, 0x3000, 78, 8, 8, 2, 1,
                     blocks_by_fp[64])
    for label, fmt, flags in (
        ("ASTC HDR RGBA16F volume HDR-profile flag faults code 1",
         78, (1 << 28) | (1 << 31) | (15 << 23)),
        ("ASTC HDR RGBA16F volume non-standard ID 44 faults code 1",
         44, (1 << 28) | (15 << 23)),
        ("ASTC HDR RGBA16F volume 2D ID 64 faults code 1",
         64, (1 << 28) | (15 << 23)),
    ):
        image = bytearray(badvol_image)
        b = bytearray(bank)
        rt.put_desc(image, b, filt=0, wu=0, wv=0, width=8, height=8,
                    pitch=32, fmt=fmt, mip_count=1, layer_count=2,
                    base=0x3000, flags=flags)
        cycles += expect_fault(label, image, b, 1, rt.ARRAY_BASIC_SRC)
    return cycles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--build", default=os.path.join(ROOT, "build",
                                                     "volsurf_sim"))
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        print(f"skip: simulator not found: {args.sim}")
        return 77
    os.makedirs(args.build, exist_ok=True)
    cycles = 0
    cycles += run_volume_txl(args.sim, args.build)
    # ASTC 5x4 footprint: 7x6 image -> 2x2 blocks (64 bytes, pitch 32).
    five_blocks = blk("mixed") + blk("zero") + blk("dual") + blk("part")
    cycles += run_astc_case(args.sim, args.build, "5x4 footprint", 22, 7, 6,
                            32, five_blocks, (0, 1))
    # ASTC 4x4 partial footprint: 6x5 image -> 2x2 blocks (64 bytes, pitch 32).
    part_blocks = blk("mixed") + blk("zero") + blk("dual") + blk("part")
    cycles += run_astc_case(args.sim, args.build, "4x4 partial", 16, 6, 5,
                            32, part_blocks, (0,))
    # G6.6r.2 bounded breadth: 3-partition, non-standard footprints and the
    # bounded HDR-profile flag path; all compare exact emulator/RTL bytes.
    three = bytes.fromhex("53b0aa2c051a1e36be9329d0f0b0f1dd")
    cycles += run_astc_case(args.sim, args.build, "3-part 4x4", 16, 4, 4,
                            16, three, (0,))
    # Non-standard 6x4 footprint with a padded 11x7 image (2x2 blocks).
    cycles += run_astc_case(args.sim, args.build, "6x4 footprint", 44, 11, 7,
                            32, five_blocks, (0, 1))
    # Non-standard 7x5 footprint with a padded 15x11 image (3x3 blocks).
    nine_blocks = (five_blocks * 3)[:9 * 16]
    cycles += run_astc_case(args.sim, args.build, "7x5 footprint", 48, 15, 11,
                            48, nine_blocks, (0,))
    # Bounded HDR profile: HDR mode 7 and HDR void-extent with flag bit31.
    hdr7 = bytes.fromhex("53e03e9af9ad02fb5e381fcdfc56817d")
    cycles += run_astc_case(args.sim, args.build, "HDR CEM7", 16, 4, 4, 16,
                            hdr7, (0,), flags=1 << 31)
    hdrvoid = bytes.fromhex("fcffffffffffffff003c003800340000")
    cycles += run_astc_case(args.sim, args.build, "HDR void", 16, 4, 4, 16,
                            hdrvoid, (0,), flags=1 << 31)
    # G6.6r.3: four-partition shared and class/M CEM blocks (byte-exact raw
    # emulator/RTL TEX/TLD differential).
    four_shared = bytes.fromhex("435800404191f1c86efc1f0000000000")
    cycles += run_astc_case(args.sim, args.build, "4-part shared", 16, 4, 4,
                            16, four_shared, (0,))
    four_class = bytes.fromhex("435880385ea65297db1f110000000000")
    cycles += run_astc_case(args.sim, args.build, "4-part class", 16, 4, 4,
                            16, four_class, (0, 1))
    # G6.6r.4/Batch14 X1: bounded compressed 3D BC and ASTC volumes through
    # raw TXL/TLD.
    cycles += run_bc_volume(args.sim, args.build)
    cycles += run_astc_volume(args.sim, args.build)
    # G6.9g/rptmux S3.3: ASTC HDR RGBA16F 2D/volume differential + rejects.
    cycles += run_astc_hdr_f16(args.sim, args.build)
    print(f"volsurf_sim: PASS cycles={cycles}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
