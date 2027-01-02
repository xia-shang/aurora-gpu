"""Python emulator tests for bounded TLD explicit integer Lod.

OpImageFetch dynamic/nonzero Lod lowers to the existing class-5 TLD with
imm18 bit 5 + GPR index naming a signed i32 Lod.  imm18 == 0 keeps the legacy
mip-0 encoding unchanged.  The raw kernel tests/tex_tld_lod.s loads x/y/lod
per lane and stores the RGBA result; this test patches the TLD imm18 field and
checks emulator mip selection, bounds, out-of-range faults and the legacy
compatibility path.

The cube/cube-array sections cover bounded cube OpImageFetch (TLD selector 4)
and explicit-Lod cube shadow compare through the class-5 TEX.CUBE encoding
(isotropic synthesized gradients in ra+2..ra+5, compare reference in rc,
cube-array layer selection, nearest/2x2-PCF compare filtering and faults).
"""

from __future__ import annotations

import copy
import os
import struct
import sys
import unittest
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
TLD_LOD_REG = 23
M32 = 0xFFFFFFFF


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def build_descriptor(width=8, height=8, pitch=32, mip_count=4):
    d = bytearray(48)
    struct.pack_into("<QIIIIIIIIII", d, 0, TEX_ADDR, width, height, pitch,
                     0, 0, 0, 0, mip_count, 0, 0)
    return d


def patch_tld_lod(prog: assembler.AssembledProgram, imm18: int):
    out = copy.copy(prog)
    words = list(prog.text_words)
    found = 0
    # Find the single TLD instruction (class-5 opcode 3).
    for i, word in enumerate(words):
        inst = isa.decode(word)
        if inst.cls == isa.CLS_TEX and inst.op_base == 3:
            words[i] = inst.replace(imm18=imm18).encode()
            found += 1
    if found != 1:
        raise AssertionError(f"expected one TLD, found {found}")
    out.text_words = words
    return out


class TldLodEmulatorTests(unittest.TestCase):
    def setUp(self):
        self.prog = assembler.assemble_file(SRC)
        self.mem = bytearray(0x8000)
        # Packed RGBA8 mip ladder: 8x8(32), 4x4(16), 2x2(8), 1x1(4).
        self.levels = [(8, 8, 32, 0), (4, 4, 16, 256), (2, 2, 8, 320),
                       (1, 1, 4, 336)]
        for mip, (w, h, pitch, off) in enumerate(self.levels):
            base = TEX_ADDR + off
            for y in range(h):
                for x in range(w):
                    p = base + y * pitch + x * 4
                    self.mem[p + 0] = (20 + mip * 50 + x * 4 + y * 2) & 0xFF
                    self.mem[p + 1] = (200 - mip * 40 - x * 3 - y) & 0xFF
                    self.mem[p + 2] = (60 + mip * 30 + x * 16 + y * 8) & 0xFF
                    self.mem[p + 3] = (255 - mip * 20) & 0xFF
        self.bank = bytearray(0x10000)
        struct.pack_into("<III", self.bank, 0x00, 1, 1, 1)
        struct.pack_into("<III", self.bank, 0x0C, 32, 1, 1)
        struct.pack_into("<I", self.bank, 0x20, 1024)
        desc = build_descriptor()
        self.mem[DESC_IMAGE:DESC_IMAGE + 48] = desc
        self.bank[DESC_BANK:DESC_BANK + 48] = desc

    def _write_lanes(self, lods, xys=None):
        for lane in range(32):
            if xys is None:
                # Coordinates valid for the lane's selected level, distinct
                # within each mip so the address (not just base) is checked.
                x, y = self._coords_for_lod(lods[lane])
            else:
                x, y = xys[lane]
            self.mem[XY_ADDR + lane * 8:XY_ADDR + lane * 8 + 8] = \
                struct.pack("<ii", x, y)
            self.mem[LOD_ADDR + lane * 4:LOD_ADDR + lane * 4 + 4] = \
                struct.pack("<i", lods[lane])

    def _coords_for_lod(self, lod):
        if lod == 0:
            return 5, 2
        if lod == 1:
            return 2, 3
        if lod == 2:
            return 1, 0
        return 0, 0

    def _expected_xy(self, lod, x, y):
        _w, _h, pitch, off = self.levels[lod]
        p = TEX_ADDR + off + y * pitch + x * 4
        vals = [self.mem[p + c] / 255.0 for c in range(4)]
        # The emulator's RGBA8 UNORM encode is IEEE f32(byte / 255.0).
        return tuple(f32_bits(v) for v in vals)

    def _run(self, prog, mem=None, bank=None):
        m = bytearray(self.mem if mem is None else mem)
        b = bytearray(self.bank if bank is None else bank)
        prog.write_image(m)
        return emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1), memory=m,
                       const=bytes(b), load_image=False)

    def test_dynamic_tld_lod_selects_mip_base_and_address(self):
        lods = [lane % 4 for lane in range(32)]
        self._write_lanes(lods)
        prog = patch_tld_lod(self.prog, 0x20 | TLD_LOD_REG)
        res = self._run(prog)
        self.assertTrue(res.ok, str(res.fault) if res.fault else "")
        for lane, lod in enumerate(lods):
            got = struct.unpack_from("<IIII", res.memory,
                                     OUT_ADDR + lane * 16)
            x, y = self._coords_for_lod(lod)
            self.assertEqual(got, self._expected_xy(lod, x, y),
                             f"lane {lane} lod {lod}")
        # The same multi-mip TLD ladder is valid for legacy RGBA8_UINT/SINT
        # descriptors and returns raw zero-/sign-extended integer words.
        for ifmt in (2, 3):
            bank = bytearray(self.bank)
            struct.pack_into("<I", bank, DESC_BANK + 32, ifmt)
            prog = patch_tld_lod(self.prog, 0x20 | TLD_LOD_REG)
            res = self._run(prog, bank=bank)
            self.assertTrue(res.ok, str(res.fault) if res.fault else "")
            for lane, lod in enumerate(lods):
                got = struct.unpack_from("<IIII", res.memory,
                                         OUT_ADDR + lane * 16)
                x, y = self._coords_for_lod(lod)
                _w, _h, pitch, off = self.levels[lod]
                p = TEX_ADDR + off + y * pitch + x * 4
                raw = [self.mem[p + c] for c in range(4)]
                want = tuple(
                    (v - 256) & M32 if ifmt == 3 and v >= 128 else v
                    for v in raw)
                self.assertEqual(got, want,
                                 f"ifmt {ifmt} lane {lane} lod {lod}")

    def test_all_levels_distinct_colors(self):
        # Every lane runs one mip level; output differs per level.
        lods = [lane % 4 for lane in range(32)]
        self._write_lanes(lods)
        prog = patch_tld_lod(self.prog, 0x20 | TLD_LOD_REG)
        res = self._run(prog)
        self.assertTrue(res.ok)
        got_l0 = struct.unpack_from("<IIII", res.memory, OUT_ADDR)
        for lod in (1, 2, 3):
            idx = lods.index(lod)
            got = struct.unpack_from("<IIII", res.memory,
                                     OUT_ADDR + idx * 16)
            self.assertNotEqual(got, got_l0)
            x, y = self._coords_for_lod(lod)
            self.assertEqual(got, self._expected_xy(lod, x, y))

    def test_legacy_encoding_ignores_lod_register(self):
        lods = [lane % 4 for lane in range(32)]
        self._write_lanes(lods)
        # Unpatched imm18 == 0: legacy TLD always fetches mip 0.
        res = self._run(self.prog)
        self.assertTrue(res.ok)
        for lane, lod in enumerate(lods):
            x, y = self._coords_for_lod(lod)
            got = struct.unpack_from("<IIII", res.memory,
                                     OUT_ADDR + lane * 16)
            self.assertEqual(got, self._expected_xy(0, x, y),
                             f"legacy lane {lane}")

    def test_out_of_range_lod_faults_code_3(self):
        prog = patch_tld_lod(self.prog, 0x20 | TLD_LOD_REG)
        for bad_lod in (4, -1, 0x7FFFFFFF, -0x80000000):
            lods = [0] * 32
            lods[0] = bad_lod
            self._write_lanes(lods)
            res = self._run(prog)
            self.assertFalse(res.ok, f"lod {bad_lod} should fault")
            self.assertEqual(res.fault.code, 3, f"lod {bad_lod}: {res.fault}")

    def test_mip_bounds_use_selected_level(self):
        # (1,0) is valid at mip 0/1 but out of range at mip 3 (1x1), and the
        # selected level's dimensions are used for the bounds check.
        lods = [3] * 32
        self._write_lanes(lods, xys=[(1, 0)] * 32)
        prog = patch_tld_lod(self.prog, 0x20 | TLD_LOD_REG)
        res = self._run(prog)
        self.assertFalse(res.ok)
        self.assertEqual(res.fault.code, 3)
        # Same coordinate at mip 1 is valid.
        lods = [1] * 32
        self._write_lanes(lods, xys=[(1, 0)] * 32)
        res = self._run(prog)
        self.assertTrue(res.ok, str(res.fault) if res.fault else "")
        want = self._expected_xy(1, 1, 0)
        for lane in range(32):
            got = struct.unpack_from("<IIII", res.memory,
                                     OUT_ADDR + lane * 16)
            self.assertEqual(got, want)

    def test_reserved_imm18_faults_code_1(self):
        for bad in (0x40, 0x20 | 0x40):
            prog = patch_tld_lod(self.prog, bad)
            self._write_lanes([0] * 32)
            res = self._run(prog)
            self.assertFalse(res.ok, f"imm18 {bad:#x}")
            self.assertEqual(res.fault.code, 1, f"imm18 {bad:#x}")


if __name__ == "__main__":
    unittest.main()


CUBE_FETCH_SRC = ROOT / "tests/programs/tex_cube_fetch.s"
CUBE_DESC_IMAGE = 0x1000
CUBE_TEX_ADDR = 0x1500
CUBE_UV_ADDR = 0x1100
CUBE_LAYER_ADDR = 0x1200
CUBE_LOD_ADDR = 0x1300
CUBE_SEL_ADDR = 0x1400
CUBE_OUT_ADDR = 0x3000


def build_cube_descriptor(width=8, height=8, pitch=32, mip_count=3,
                          layer_count=6, flags=1 << 27, fmt=0):
    d = bytearray(48)
    struct.pack_into("<QIIIIIIIIII", d, 0, CUBE_TEX_ADDR, width, height,
                     pitch, 0, 0, 0, fmt, mip_count, 0, flags)
    struct.pack_into("<I", d, 36, mip_count | (layer_count << 16))
    return d


class CubeFetchEmulatorTests(unittest.TestCase):
    """Bounded cube/cube-array OpImageFetch through TLD selector 4."""

    M32 = 0xFFFFFFFF

    def _make_image(self, layers, mips=3):
        out = {}
        off = 0
        for layer in range(layers):
            for mip in range(mips):
                w = max(1, 8 >> mip)
                pitch = w * 4
                base = CUBE_TEX_ADDR + off
                for y in range(w):
                    for x in range(w):
                        p = base + y * pitch + x * 4
                        vals = [
                            (layer * 29 + mip * 11 + x * 7 + y * 5 + c * 47)
                            & 0xFF
                            for c in range(4)
                        ]
                        out[p] = vals
                off += pitch * w
        return out

    def _run(self, prog, desc, lanes, *, imm18=0x20 | 23,
             markers=None, image=None):
        mem = bytearray(0x4000)
        bank = bytearray(0x10000)
        struct.pack_into("<III", bank, 0, 1, 1, 1)
        struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
        struct.pack_into("<I", bank, 0x20, 1024)
        mem[CUBE_DESC_IMAGE:CUBE_DESC_IMAGE + 48] = desc
        bank[DESC_BANK:DESC_BANK + 48] = desc
        layers = (len(desc) and struct.unpack_from("<I", desc, 36)[0] >> 16)
        for p, vals in (image or {}).items():
            mem[p:p + 4] = bytes(vals)
        for lane in range(32):
            x, y, layer, lod = lanes[lane]
            struct.pack_into("<ii", mem, CUBE_UV_ADDR + lane * 8, x, y)
            struct.pack_into("<i", mem, CUBE_LAYER_ADDR + lane * 4, layer)
            struct.pack_into("<i", mem, CUBE_LOD_ADDR + lane * 4, lod)
            marker = 4 if markers is None else markers[lane]
            struct.pack_into("<i", mem, CUBE_SEL_ADDR + lane * 4, marker)
        if imm18 is not None:
            p = patch_tld_lod(prog, imm18)
        else:
            p = prog
        p.write_image(mem)
        return emu.run(p, grid=(1, 1, 1), block=(32, 1, 1), memory=mem,
                       const=bytes(bank), load_image=False), mem

    def test_cube_float_fetch_faces_mips_and_lod(self):
        prog = assembler.assemble_file(CUBE_FETCH_SRC)
        desc = build_cube_descriptor()
        image = self._make_image(6)
        lanes = []
        for lane in range(32):
            mip = lane % 3
            dim = max(1, 8 >> mip)
            lanes.append(((lane * 3) % dim, (lane * 5) % dim, lane % 6, mip))
        for imm in (0x20 | 23, 0):
            res, _ = self._run(prog, desc, lanes, imm18=imm, image=image)
            self.assertTrue(res.ok, str(res.fault) if res.fault else "")
            for lane, (x, y, layer, lod) in enumerate(lanes):
                use_lod = lod if imm is not None else 0
                # imm18=0 uses mip 0 and ignores the Lod input register.
                if imm == 0:
                    use_lod = 0
                    dim = 8
                    x, y, layer, _ = lanes[lane]
                    x %= dim
                    y %= dim
                got = struct.unpack_from("<IIII", res.memory,
                                         CUBE_OUT_ADDR + lane * 16)
                w = max(1, 8 >> use_lod)
                pitch = w * 4
                off = 0
                for m in range(use_lod):
                    mw = max(1, 8 >> m)
                    off += mw * 4 * mw
                layer_off = 0
                for l in range(layer):
                    for m in range(3):
                        mw = max(1, 8 >> m)
                        layer_off += mw * 4 * mw
                p = CUBE_TEX_ADDR + layer_off + off + y * pitch + x * 4
                want = tuple(f32_bits(v / 255.0) for v in image[p])
                self.assertEqual(got, want,
                                 f"imm={imm} lane={lane} mip={use_lod} "
                                 f"layer={layer} ({x},{y})")

    def test_cube_array_float_fetch_flat_layers(self):
        prog = assembler.assemble_file(CUBE_FETCH_SRC)
        desc = build_cube_descriptor(layer_count=12,
                                     flags=(1 << 27) | (1 << 7))
        image = self._make_image(12)
        lanes = []
        for lane in range(32):
            mip = lane % 3
            dim = max(1, 8 >> mip)
            lanes.append(((lane * 7) % dim, (lane * 11) % dim, lane % 12,
                          mip))
        res, _ = self._run(prog, desc, lanes, image=image)
        self.assertTrue(res.ok, str(res.fault) if res.fault else "")
        for lane, (x, y, layer, lod) in enumerate(lanes):
            got = struct.unpack_from("<IIII", res.memory,
                                     CUBE_OUT_ADDR + lane * 16)
            w = max(1, 8 >> lod)
            pitch = w * 4
            off = sum(max(1, 8 >> m) * 4 * max(1, 8 >> m)
                      for m in range(lod))
            layer_off = sum(max(1, 8 >> m) * 4 * max(1, 8 >> m)
                            for l in range(layer) for m in range(3))
            p = CUBE_TEX_ADDR + layer_off + off + y * pitch + x * 4
            want = tuple(f32_bits(v / 255.0) for v in image[p])
            self.assertEqual(got, want, f"lane={lane}")

    def test_integer_cube_fetch_raw_words(self):
        prog = assembler.assemble_file(CUBE_FETCH_SRC)
        image = self._make_image(6)
        lanes = []
        for lane in range(32):
            mip = lane % 3
            dim = max(1, 8 >> mip)
            lanes.append((lane % dim, (lane // dim) % dim, lane % 6, mip))
        for fmt in (2, 3):
            desc = build_cube_descriptor(fmt=fmt)
            res, _ = self._run(prog, desc, lanes, image=image)
            self.assertTrue(res.ok, str(res.fault) if res.fault else "")
            for lane, (x, y, layer, lod) in enumerate(lanes):
                got = struct.unpack_from("<IIII", res.memory,
                                         CUBE_OUT_ADDR + lane * 16)
                w = max(1, 8 >> lod)
                off = sum(max(1, 8 >> m) * 4 * max(1, 8 >> m)
                          for m in range(lod))
                layer_off = sum(max(1, 8 >> m) * 4 * max(1, 8 >> m)
                                for l in range(layer) for m in range(3))
                p = CUBE_TEX_ADDR + layer_off + off + y * w * 4 + x * 4
                raw = [image[p][c] for c in range(4)]
                want = tuple(
                    ((v - 256) & self.M32) if fmt == 3 and v >= 128 else v
                    for v in raw)
                self.assertEqual(got, want, f"fmt={fmt} lane={lane}")

    def test_cube_fetch_bounds_and_selector_faults(self):
        prog = assembler.assemble_file(CUBE_FETCH_SRC)
        desc = build_cube_descriptor()
        base = [(0, 0, 0, 0)] * 32

        def fault_code(lanes, *, imm=0x20 | 23, markers=None, d=desc):
            res, _ = self._run(prog, d, lanes, imm18=imm,
                               markers=markers)
            self.assertFalse(res.ok, "expected cube fetch fault")
            return res.fault.code

        # Layer 6 of 6 and negative layer.
        bad = list(base); bad[0] = (0, 0, 6, 0)
        self.assertEqual(fault_code(bad), 3)
        bad[0] = (0, 0, -1, 0)
        self.assertEqual(fault_code(bad), 3)
        # u/v out of range at the selected mip (mip 2 is 2x2).
        bad = list(base); bad[0] = (2, 0, 0, 2)
        self.assertEqual(fault_code(bad), 3)
        bad[0] = (0, 2, 0, 2)
        self.assertEqual(fault_code(bad), 3)
        bad[0] = (-1, 0, 0, 0)
        self.assertEqual(fault_code(bad), 3)
        bad[0] = (8, 0, 0, 0)
        self.assertEqual(fault_code(bad), 3)
        # Out-of-range and negative Lod.
        for lod in (3, -1):
            bad = list(base); bad[0] = (0, 0, 0, lod)
            self.assertEqual(fault_code(bad), 3, f"lod {lod}")
        # Invalid selectors (5 and negative) fault code 1.
        for sel in (5, -1, 0x100):
            markers = [4] * 32; markers[0] = sel
            self.assertEqual(fault_code(base, markers=markers), 1,
                             f"selector {sel}")
        # Cube array flattened layer 12 of 12 faults code 3.
        da = build_cube_descriptor(layer_count=12,
                                   flags=(1 << 27) | (1 << 7))
        bad = list(base); bad[0] = (0, 0, 12, 0)
        self.assertEqual(fault_code(bad, d=da), 3)


CUBE_SHADOW_SRC = ROOT / "tests/programs/tex_cube_shadow.s"
SH_DESC_BANK = 0x900
SH_DESC_IMAGE = 0x1000
SH_XY_ADDR = 0x1100
SH_Z_ADDR = 0x1200
SH_LAYER_ADDR = 0x1300
SH_DDX_ADDR = 0x1500
SH_DDY_ADDR = 0x1600
SH_REF_ADDR = 0x1700
SH_OUT_ADDR = 0x2000
SH_TEX_ADDR = 0x5000


def build_shadow_cube_descriptor(width=8, height=8, pitch=8, mip_count=3,
                                 layers=6, flags=0, filt=0, wu=0, wv=0):
    d = bytearray(48)
    struct.pack_into("<QIIIIIII", d, 0, SH_TEX_ADDR, width, height, pitch,
                     filt, wu, wv, 12)
    struct.pack_into("<I", d, 36, mip_count | (layers << 16))
    struct.pack_into("<I", d, 40, 0)
    struct.pack_into("<I", d, 44, flags)
    return d


class CubeShadowLodEmulatorTests(unittest.TestCase):
    """Cube/CubeArray explicit-Lod depth compare through TEX.CUBE.

    The compiler lowers nonzero/dynamic OpImageSampleDrefExplicitLod on cube
    and cube-array shadow samplers to compare TEX.CUBE (opcode 9) with a
    synthesized isotropic LOD footprint in ra+2..ra+5 and the compare
    reference in rc.  tex_cube_shadow.s drives that encoding; these tests
    cover per-lane Lod 0/1/2, cube-array cube-index layers, all six faces,
    nearest and 2x2-PCF compare filtering, compare ops, and loud faults.
    The directions are the six face axes so face-local S/T is 0.5 and linear
    PCF stays inside one face (no cross-face seam dependency here; the TMU
    bench covers the shared seamless path).
    """

    M32 = 0xFFFFFFFF
    DIRS = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]

    def _depth(self, layer, mip, x, y):
        return (17 + layer * 43 + mip * 67 + x * 17 + y * 31) & 0xFF

    def _make_image(self, layers, mips=3):
        out = bytearray(layers * (64 + 16 + 4))
        off = 0
        for layer in range(layers):
            for mip in range(mips):
                w = 8 >> mip
                for y in range(w):
                    for x in range(w):
                        out[off + y * w + x] = self._depth(layer, mip, x, y)
                off += w * w
        return out

    def _ref_quant(self, ref):
        q = (0 if ref <= 0.0 else
             65536 if ref >= 1.0 else int(ref * 65536.0))
        return (q * 255 + 32768) >> 16

    def _compare(self, op, refi, raw):
        if op == 1:
            return refi < raw
        if op == 2:
            return refi == raw
        if op == 3:
            return refi <= raw
        if op == 4:
            return refi > raw
        if op == 5:
            return refi != raw
        if op == 6:
            return refi >= raw
        if op == 7:
            return True
        return False

    def _expected(self, layer, mip, ref, linear, op):
        w = 8 >> mip
        refi = self._ref_quant(ref)
        if not linear:
            x = (32768 * w) >> 16
            y = x
            bit = 255 if self._compare(
                op, refi, self._depth(layer, mip, x, y)) else 0
            return tuple(f32_bits(bit / 255.0) for _ in range(4))
        # Face-axis direction => q16 s=t=32768.  For even mip widths 8/4/2
        # the centered bilinear footprint is x0=y0=w/2-1 with 0.5 weights.
        x0 = (32768 * w - 32768) >> 16
        y0 = x0
        tx = ty = 32768
        inv = 65536 - tx
        c00 = 255 if self._compare(
            op, refi, self._depth(layer, mip, x0, y0)) else 0
        c10 = 255 if self._compare(
            op, refi, self._depth(layer, mip, x0 + 1, y0)) else 0
        c01 = 255 if self._compare(
            op, refi, self._depth(layer, mip, x0, y0 + 1)) else 0
        c11 = 255 if self._compare(
            op, refi, self._depth(layer, mip, x0 + 1, y0 + 1)) else 0
        invy = 65536 - ty
        h0 = c00 * inv + c10 * tx
        h1 = c01 * inv + c11 * tx
        val = h0 * invy + h1 * ty
        blended = (val + (1 << 31)) >> 32
        return tuple(f32_bits(blended / 255.0) for _ in range(4))

    def _run(self, desc, lanes, image):
        prog = assembler.assemble_file(CUBE_SHADOW_SRC)
        mem = bytearray(0x10000)
        prog.write_image(mem)
        bank = bytearray(0x10000)
        struct.pack_into("<III", bank, 0x00, 1, 1, 1)
        struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
        struct.pack_into("<I", bank, 0x20, 1024)
        mem[SH_DESC_IMAGE:SH_DESC_IMAGE + 48] = desc
        bank[SH_DESC_BANK:SH_DESC_BANK + 48] = desc
        mem[SH_TEX_ADDR:SH_TEX_ADDR + len(image)] = image
        for lane, rec in enumerate(lanes):
            x, y, z, layer, mip, ref = rec[:6]
            ddx = rec[6] if len(rec) > 6 else (2.0 ** mip) / 8.0
            struct.pack_into("<I", mem, SH_XY_ADDR + lane * 8, f32_bits(x))
            struct.pack_into("<I", mem, SH_XY_ADDR + lane * 8 + 4,
                             f32_bits(y))
            struct.pack_into("<I", mem, SH_Z_ADDR + lane * 4, f32_bits(z))
            struct.pack_into("<I", mem, SH_LAYER_ADDR + lane * 4,
                             f32_bits(layer))
            struct.pack_into("<I", mem, SH_DDX_ADDR + lane * 8,
                             f32_bits(ddx))
            struct.pack_into("<I", mem, SH_DDX_ADDR + lane * 8 + 4,
                             f32_bits(0.0))
            struct.pack_into("<I", mem, SH_DDY_ADDR + lane * 8,
                             f32_bits(0.0))
            struct.pack_into("<I", mem, SH_DDY_ADDR + lane * 8 + 4,
                             f32_bits(ddx))
            struct.pack_into("<I", mem, SH_REF_ADDR + lane * 4,
                             f32_bits(ref))
        res = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1), memory=mem,
                      const=bytes(bank), load_image=False)
        return res

    def _run_expect(self, arrayed, linear, cmp_op=3, trilinear=False,
                    layers=6):
        desc = build_shadow_cube_descriptor(
            layers=layers,
            flags=((1 << 27) | (1 << 6) | (cmp_op << 16) | (15 << 23) |
                   (1 << 7 if arrayed else 0) |
                   (2 if trilinear else 0)),
            filt=(1 if linear else 0))
        image = self._make_image(layers)
        lanes = []
        for lane in range(32):
            face = lane % 6
            mip = (lane // 6) % 3
            cube_idx = ((lane // 2) & 1) if arrayed else 0
            layer_f = float(cube_idx) if arrayed else 0.0
            ref = (0.25, 0.5, 0.75)[lane % 3]
            dx, dy, dz = self.DIRS[face]
            lanes.append((dx, dy, dz, layer_f, mip, ref))
        res = self._run(desc, lanes, image)
        self.assertTrue(res.ok, str(res.fault) if res.fault else "")
        for lane, rec in enumerate(lanes):
            face = lane % 6
            mip = (lane // 6) % 3
            cube_idx = ((lane // 2) & 1) if arrayed else 0
            ref = rec[5]
            got = struct.unpack_from("<IIII", res.memory,
                                     SH_OUT_ADDR + lane * 16)
            layer = face + cube_idx * 6
            want = self._expected(layer, mip, ref, linear, cmp_op)
            self.assertEqual(got, want,
                             f"array={arrayed} lin={linear} tri={trilinear} "
                             f"op={cmp_op} face={face} mip={mip} "
                             f"cube={cube_idx} ref={ref}")

    def test_cube_explicit_lod_compare_nearest(self):
        self._run_expect(arrayed=False, linear=False, cmp_op=3)

    def test_cube_explicit_lod_compare_linear_pcf(self):
        self._run_expect(arrayed=False, linear=True, cmp_op=3)
        # VK_EXT_non_seamless_cube_map (descriptor flag bit 29): linear PCF
        # taps stay on the selected face and apply sampler U/V address modes
        # (clamp/repeat/border) instead of seamless cross-face mapping.
        image = self._make_image(6)
        dirs = [(0.9375, 0.0, 1.0), (-0.9375, 0.0, 1.0),
                (0.0, 0.9375, 1.0), (0.0, -0.9375, 1.0),
                (0.9375, -0.9375, 1.0), (-0.9375, 0.9375, 1.0)]
        for wrap, border_sel in ((0, 0), (1, 0), (3, 2)):
            desc = build_shadow_cube_descriptor(
                layers=6,
                flags=((1 << 27) | (1 << 29) | (1 << 6) | (3 << 16) |
                       (15 << 23) | (border_sel << 2)),
                filt=1, wu=wrap, wv=wrap)
            lanes = []
            for lane in range(32):
                x, y, z = dirs[lane % len(dirs)]
                ref = (0.25, 0.5, 0.75)[lane % 3]
                lanes.append((x, y, z, 0.0, 0, ref))
            res = self._run(desc, lanes, image)
            self.assertTrue(res.ok, str(res.fault) if res.fault else "")
            for lane, (x, y, z, _lf, mip, ref) in enumerate(lanes):
                got = struct.unpack_from("<IIII", res.memory,
                                         SH_OUT_ADDR + lane * 16)
                # +Z face: s = (1+x)/2, t = (1-y)/2 with exact binary values.
                squ = (65536 + int(round(x * 65536))) // 2
                tqu = (65536 - int(round(y * 65536))) // 2
                w = 8 >> mip
                sx, sy = squ * w, tqu * w
                fxs, fys = sx - 32768, sy - 32768
                x0, y0 = fxs >> 16, fys >> 16
                tx, ty = fxs & 0xFFFF, fys & 0xFFFF
                refi = (0.25, 0.5, 0.75)[lane % 3]
                refi = (int(refi * 65536.0) * 255 + 32768) >> 16

                def tap_byte(qx, qy):
                    if wrap == 3 and (qx < 0 or qx >= w or
                                      qy < 0 or qy >= w):
                        raw = 255 if border_sel == 2 else 0
                    else:
                        if wrap == 1:
                            qx %= w
                            qy %= w
                        qx = min(max(qx, 0), w - 1)
                        qy = min(max(qy, 0), w - 1)
                        raw = self._depth(4, mip, qx, qy)
                    return 255 if refi <= raw else 0

                invx, invy = 65536 - tx, 65536 - ty
                b00, b10 = tap_byte(x0, y0), tap_byte(x0 + 1, y0)
                b01, b11 = tap_byte(x0, y0 + 1), tap_byte(x0 + 1, y0 + 1)
                h0 = b00 * invx + b10 * tx
                h1 = b01 * invx + b11 * tx
                val = (h0 * invy + h1 * ty + (1 << 31)) >> 32
                want = tuple(f32_bits(val / 255.0) for _ in range(4))
                self.assertEqual(got, want,
                                 f"non-seamless wrap={wrap} lane={lane}")

    def test_cube_explicit_lod_compare_trilinear_mip_nearest(self):
        self._run_expect(arrayed=False, linear=False, cmp_op=4,
                         trilinear=True)

    def test_cube_array_explicit_lod_compare_nearest_and_linear(self):
        self._run_expect(arrayed=True, linear=False, cmp_op=3, layers=12)
        self._run_expect(arrayed=True, linear=True, cmp_op=4, layers=12)
        self._run_expect(arrayed=True, linear=True, cmp_op=3, layers=12,
                         trilinear=True)

    def test_cube_explicit_lod_zero_and_nonzero_match_registry(self):
        # Direct value check: uniform face-per-mip depth makes the result
        # depend only on the selected mip level, isolating synthesized Lod
        # 0/1/2 selection from the face/texel patterning above.
        layers = 6
        desc = build_shadow_cube_descriptor(
            layers=layers,
            flags=(1 << 27) | (1 << 6) | (3 << 16) | (15 << 23))
        image = bytearray(layers * (64 + 16 + 4))
        off = 0
        for layer in range(layers):
            for mip in range(3):
                w = 8 >> mip
                val = (40, 140, 240)[mip]
                for i in range(w * w):
                    image[off + i] = val
                off += w * w
        lanes = []
        for lane in range(32):
            mip = lane % 3
            ref = 0.5 if (lane & 1) == 0 else 0.75
            lanes.append((1.0, 0.0, 0.0, 0.0, mip, ref))
        res = self._run(desc, lanes, image)
        self.assertTrue(res.ok, str(res.fault) if res.fault else "")
        for lane, rec in enumerate(lanes):
            mip = lane % 3
            ref = rec[5]
            refi = self._ref_quant(ref)
            raw = (40, 140, 240)[mip]
            pass_ = self._compare(3, refi, raw)
            want = tuple(f32_bits(1.0 if pass_ else 0.0) for _ in range(4))
            got = struct.unpack_from("<IIII", res.memory,
                                     SH_OUT_ADDR + lane * 16)
            self.assertEqual(got, want, f"lane {lane} mip {mip} ref {ref}")

        # Native compare TXL (non-cube, reference in ra+3, explicit Lod in
        # ra+2): exercise 2D mips/Lod clamping, 2x2 linear PCF, 2D-array
        # layers and 3D volume W slices through the shared tex_txl3d.s raw
        # kernel (ra=R4: u,v,lod,ref, W/layer at ra+7).  Cube raw compare+TXL
        # remains a loud code-1 fault (cube explicit Lod uses TEX.CUBE).
        txl_prog = assembler.assemble_file(
            ROOT / "tests/programs/tex_txl3d.s")

        def run_txl(desc, img, lanes):
            mem = bytearray(0x8000)
            txl_prog.write_image(mem)
            bank = bytearray(0x10000)
            struct.pack_into("<III", bank, 0x00, 1, 1, 1)
            struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
            struct.pack_into("<I", bank, 0x20, 32 * 1024)
            mem[SH_DESC_IMAGE:SH_DESC_IMAGE + 48] = desc
            bank[SH_DESC_BANK:SH_DESC_BANK + 48] = desc
            base = struct.unpack_from("<Q", desc, 0)[0]
            mem[base:base + len(img)] = img
            for lane, (u, v, lod, ref, w) in enumerate(lanes):
                struct.pack_into("<II", mem, SH_XY_ADDR + lane * 8,
                                 f32_bits(u), f32_bits(v))
                if isinstance(lod, int):
                    struct.pack_into("<I", mem, SH_LAYER_ADDR + lane * 4,
                                     lod)
                else:
                    struct.pack_into("<I", mem, SH_LAYER_ADDR + lane * 4,
                                     f32_bits(lod))
                struct.pack_into("<I", mem, SH_Z_ADDR + 0x80 + lane * 4,
                                 f32_bits(ref))
                struct.pack_into("<I", mem, SH_DDY_ADDR + lane * 4,
                                 f32_bits(w))
            return emu.run(txl_prog, grid=(1, 1, 1), block=(32, 1, 1),
                           memory=mem, const=bytes(bank), load_image=False)

        # 2D R8 4x4+2x2+1x1 uniform per-mip depth (mip0=40 fail, mip1=140,
        # mip2=240 pass against ref 0.5, LEQUAL) with explicit Lod values.
        def desc_2d(fmt=12, w=4, h=4, pitch=4, mips=3, layers=0,
                    flags=0, filt=0):
            d = bytearray(48)
            struct.pack_into("<QIIIIIIIIII", d, 0, SH_TEX_ADDR, w, h,
                             pitch, filt, 0, 0, fmt,
                             mips | (layers << 16), 0,
                             flags | (1 << 6) | (3 << 16) | (15 << 23))
            return d

        img_2d = bytearray(21)
        img_2d[0:16] = bytes([40]) * 16
        img_2d[16:20] = bytes([140]) * 4
        img_2d[20] = 240
        lods = [0.0, 1.0, 2.0, -2.0, 40.0, 0x7FC00000, 0x7F800000, 0.5]
        want_2d = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        lanes = [(0.5, 0.5, lods[l], 0.5, 0.0) for l in range(8)]
        for filt in (0, 1):
            d = desc_2d(filt=filt)
            res = run_txl(d, img_2d, lanes)
            self.assertTrue(res.ok, str(res.fault) if res.fault else "")
            for lane in range(8):
                w = f32_bits(1.0 if want_2d[lane] else 0.0)
                got = struct.unpack_from("<IIII", res.memory,
                                         SH_OUT_ADDR + lane * 16)
                self.assertEqual(got, (w, w, w, w),
                                 f"2D compare TXL filt={filt} lane {lane}")

        # 2D linear PCF exact 2x2 blend at u=v=0.25: fail(0)+pass*3 ->
        # 191/255.
        pcf = bytearray(16)
        pcf[0] = 10
        pcf[1] = pcf[4] = pcf[5] = 255
        res = run_txl(desc_2d(mips=1, filt=1), pcf,
                      [(0.25, 0.25, 0.25, 0.5, 0.0)] * 32)
        self.assertTrue(res.ok, str(res.fault) if res.fault else "")
        want_pcf = f32_bits(191.0 / 255.0)
        for lane in range(32):
            got = struct.unpack_from("<IIII", res.memory,
                                     SH_OUT_ADDR + lane * 16)
            self.assertEqual(got, (want_pcf,) * 4,
                             f"2D compare TXL PCF lane {lane}")

        # 2D-array R8: layer 0 fail, layer 1 pass (uniform per layer).
        img_arr = bytes([10]) * 16 + bytes([240]) * 16
        d_arr = desc_2d(mips=1, layers=2, flags=(1 << 7))
        arr_lanes = [(0.5, 0.5, 0.5, 0.5, float(l & 1))
                     for l in range(32)]
        res = run_txl(d_arr, img_arr, arr_lanes)
        self.assertTrue(res.ok, str(res.fault) if res.fault else "")
        for lane in range(32):
            w = f32_bits(1.0 if (lane & 1) else 0.0)
            got = struct.unpack_from("<IIII", res.memory,
                                     SH_OUT_ADDR + lane * 16)
            self.assertEqual(got, (w, w, w, w),
                             f"2D-array compare TXL lane {lane}")

        # 3D volume R8 (depth 2): W=0.25 slice 0 fail, W=0.75 slice 1 pass.
        img_vol = bytes([10]) * 16 + bytes([240]) * 16
        d_vol = desc_2d(mips=1, layers=2, flags=(1 << 28))
        vol_lanes = [(0.5, 0.5, 0.5, 0.5, 0.25 if (l & 1) == 0 else 0.75)
                     for l in range(32)]
        res = run_txl(d_vol, img_vol, vol_lanes)
        self.assertTrue(res.ok, str(res.fault) if res.fault else "")
        for lane in range(32):
            w = f32_bits(1.0 if (lane & 1) else 0.0)
            got = struct.unpack_from("<IIII", res.memory,
                                     SH_OUT_ADDR + lane * 16)
            self.assertEqual(got, (w, w, w, w),
                             f"3D volume compare TXL lane {lane}")

        # Cube raw compare+TXL rejects loudly with code 1.
        d_cube = bytearray(48)
        struct.pack_into("<QIIIIIIIIII", d_cube, 0, SH_TEX_ADDR, 4, 4, 4,
                         0, 0, 0, 12, 1 | (6 << 16), 0,
                         (1 << 27) | (1 << 6) | (3 << 16) | (15 << 23))
        res = run_txl(d_cube, bytes([10]) * 96,
                      [(1.0, 0.0, 0.5, 0.5, 0.0)] * 32)
        self.assertFalse(res.ok, "cube compare+TXL should fault")
        self.assertEqual(res.fault.code, 1)
        self.assertIn("TEX.CUBE", str(res.fault))

    def test_cube_shadow_negative_faults(self):
        desc = build_shadow_cube_descriptor(
            layers=6,
            flags=(1 << 27) | (1 << 6) | (3 << 16) | (15 << 23))
        image = self._make_image(6)
        base = (1.0, 0.0, 0.0, 0.0, 0, 0.5)
        lanes = [base] * 32

        def fault_code(d, ls, img=image):
            res = self._run(d, ls, img)
            self.assertFalse(res.ok, "expected TEX.CUBE fault")
            return res.fault.code

        # Zero direction faults code 3.
        bad = list(lanes)
        bad[0] = (0.0, 0.0, 0.0, 0.0, 0, 0.5)
        self.assertEqual(fault_code(desc, bad), 3)
        # TEX.CUBE on a non-cube descriptor faults code 1.
        dnocube = bytearray(desc)
        struct.pack_into("<I", dnocube, 44,
                         (1 << 6) | (3 << 16) | (15 << 23))
        self.assertEqual(fault_code(dnocube, lanes), 1)
        # TEX.CUBE on a cube descriptor without compareEnable faults code 1.
        dnocmp = bytearray(desc)
        struct.pack_into("<I", dnocmp, 44,
                         (1 << 27) | (3 << 16) | (15 << 23))
        self.assertEqual(fault_code(dnocmp, lanes), 1)
        # Cube-array out-of-range/NaN/inf cube index faults code 3.
        darr = build_shadow_cube_descriptor(
            layers=12,
            flags=(1 << 27) | (1 << 7) | (1 << 6) | (3 << 16) |
                  (15 << 23))
        img12 = self._make_image(12)
        for bad_layer in (2.0, -1.0, float("nan"), float("inf")):
            bad = [(1.0, 0.0, 0.0, bad_layer, 0, 0.5)] + [lanes[0]] * 31
            self.assertEqual(fault_code(darr, bad, img12), 3,
                             f"cube array layer {bad_layer}")


RAW_DEPTH_SRC = ROOT / "tests/programs/tex_tld_rawdepth.s"
RAW_DESC_IMAGE = 0x1000
RAW_DESC_BANK = 0x900
RAW_XY_ADDR = 0x1200
RAW_OUT_ADDR = 0x2000
RAW_TEX_ADDR = 0x5000


class ShadowRawDepthTldEmulatorTests(unittest.TestCase):
    """Bounded B1 raw-depth TLD for R8/R16/D16/D32 shadow descriptors.

    The compiler's OpImageDrefGather lowering issues four TLD raw-depth taps
    and compares the descriptor's reference in the shader.  The emulator
    returns the unswizzled raw depth word in channel 0 (zero-extended for
    narrow UNORM formats, F32 bits for D32), zero G/B and alpha 1.0.  Volume
    compare+TLD remains a loud code-1 fault.
    """

    BPP = {12: 1, 13: 2, 14: 2, 15: 4}
    MAXV = {12: 255, 13: 65535, 14: 65535, 15: None}

    def _run_raw(self, fmt, bpp, swizzle=0, flags=None, layer_count=0,
                 width=4, height=4, base=RAW_TEX_ADDR):
        prog = assembler.assemble_file(RAW_DEPTH_SRC)
        mem = bytearray(0x8000)
        prog.write_image(mem)
        pitch = width * bpp
        raw = {}
        for y in range(height):
            for x in range(width):
                if fmt == 15:
                    val = f32_bits(0.05 + 0.1 * x + 0.2 * y)
                elif fmt == 12:
                    val = (7 + x * 37 + y * 53) & 0xFF
                else:
                    val = (1000 + x * 4000 + y * 8000) & 0xFFFF
                raw[(x, y)] = val
                off = base + y * pitch + x * bpp
                mem[off:off + bpp] = val.to_bytes(bpp, "little")
        for lane in range(32):
            struct.pack_into("<ii", mem, RAW_XY_ADDR + lane * 8,
                             lane % width, (lane // width) % height)
        if flags is None:
            flags = (1 << 6) | (3 << 16)
        desc = bytearray(48)
        struct.pack_into("<QIIIIIIIIII", desc, 0, base, width, height,
                         pitch, 0, 0 | (swizzle << 16), 0, fmt,
                         1 | (layer_count << 16), 0, flags)
        mem[RAW_DESC_IMAGE:RAW_DESC_IMAGE + 48] = desc
        bank = bytearray(0x10000)
        struct.pack_into("<III", bank, 0x00, 1, 1, 1)
        struct.pack_into("<III", bank, 0x0C, 32, 1, 1)
        struct.pack_into("<I", bank, 0x20, 32 * 1024)
        bank[RAW_DESC_BANK:RAW_DESC_BANK + 48] = desc
        res = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1),
                      memory=mem, const=bytes(bank), load_image=False)
        return res, raw

    def test_narrow_raw_depth_tld_exact(self):
        for fmt in (12, 13, 14, 15):
            with self.subTest(fmt=fmt):
                bpp = self.BPP[fmt]
                res, raw = self._run_raw(fmt, bpp)
                self.assertTrue(res.ok, str(res.fault) if res.fault else "")
                for lane in range(32):
                    x, y = lane % 4, (lane // 4) % 4
                    got = struct.unpack_from(
                        "<IIII", res.memory, RAW_OUT_ADDR + lane * 16)
                    self.assertEqual(
                        got, (raw[(x, y)], 0, 0, f32_bits(1.0)),
                        f"fmt {fmt} lane {lane}")

    def test_raw_depth_tld_bypasses_view_swizzle(self):
        # Non-identity depth view swizzle (R=B, G=R, B=G, A=ONE) must not
        # move the raw depth word out of channel 0; the compiler applies the
        # view swizzle to the compare result instead.
        swz = 5 | (3 << 3) | (4 << 6) | (2 << 9)
        for fmt in (12, 13, 14):
            with self.subTest(fmt=fmt):
                bpp = self.BPP[fmt]
                res, raw = self._run_raw(fmt, bpp, swizzle=swz)
                self.assertTrue(res.ok, str(res.fault) if res.fault else "")
                for lane in range(32):
                    x, y = lane % 4, (lane // 4) % 4
                    got = struct.unpack_from(
                        "<IIII", res.memory, RAW_OUT_ADDR + lane * 16)
                    self.assertEqual(
                        got, (raw[(x, y)], 0, 0, f32_bits(1.0)),
                        f"fmt {fmt} lane {lane}")

    def test_volume_compare_tld_faults_code_1(self):
        # Volume descriptors still reject compare+TLD loudly (no 3D
        # DrefGather slice).
        res, _ = self._run_raw(
            14, 2, flags=(1 << 6) | (1 << 28) | (3 << 16),
            layer_count=4)
        self.assertFalse(res.ok, "volume compare+TLD should fault")
        self.assertEqual(res.fault.code, 1)
