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
