"""Python emulator tests for bounded TLD explicit integer Lod.

OpImageFetch dynamic/nonzero Lod lowers to the existing class-5 TLD with
imm18 bit 5 + GPR index naming a signed i32 Lod.  imm18 == 0 keeps the legacy
mip-0 encoding unchanged.  The raw kernel tests/tex_tld_lod.s loads x/y/lod
per lane and stores the RGBA result; this test patches the TLD imm18 field and
checks emulator mip selection, bounds, out-of-range faults and the legacy
compatibility path.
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
