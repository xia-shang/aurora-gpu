"""Python model/emulator tests for sampler MIRROR_CLAMP_TO_EDGE addressing.

The independent fixed-point reference below computes clamp01(|x|) directly
from F32 bits and implements nearest/linear/mip sampling over RGBA8 texels.
It is compared against the AISA reference emulator for 2D nearest/linear and
TXL/trilinear mirror-clamp descriptors, plus loud descriptor rejection for
invalid wrap values and reserved volume W bit-31 combinations.
"""

from __future__ import annotations

import math
import os
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(TESTS))

from aurora_asm import emu  # noqa: E402

try:
    import run_tex_sim as rts  # noqa: E402
except Exception:  # pragma: no cover
    rts = None


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def warp_mirror_clamp_q16(bits: int) -> int:
    """Independent clamp01(|x|) fixed-point coordinate contract."""
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF and frac != 0:
        return 0
    mag = bits & 0x7FFFFFFF
    if mag >= 0x7F800000 or mag > 0x3F800000:
        return 1 << 16
    x = bits_f32(mag)
    if x <= 0.0:
        return 0
    if x >= 1.0:
        return 1 << 16
    return int(math.floor(x * 65536.0))


def clampi(i: int, n: int) -> int:
    return 0 if i < 0 else (n - 1 if i >= n else i)


class RefTex:
    def __init__(self, image: bytes, base: int, width: int, height: int,
                 pitch: int, mips: int = 1):
        self.image = image
        self.base = base
        self.width = width
        self.height = height
        self.pitch = pitch
        self.mips = mips
        self.offsets = []
        off = 0
        for m in range(mips):
            w, h = max(1, width >> m), max(1, height >> m)
            p = pitch if m == 0 else w * 4
            self.offsets.append((w, h, p, off))
            off += p * h

    def fetch(self, mip: int, x: int, y: int) -> tuple[int, int, int, int]:
        w, h, p, off = self.offsets[mip]
        x, y = clampi(x, w), clampi(y, h)
        a = self.base + off + y * p + x * 4
        return tuple(self.image[a:a + 4])

    def level(self, mip: int, qu: int, qv: int,
              linear: bool) -> tuple[int, int, int, int]:
        w, h, _p, _o = self.offsets[mip]
        if not linear:
            return self.fetch(mip, (qu * w) >> 16, (qv * h) >> 16)
        sx = qu * w
        sy = qv * h
        fxs = sx - 32768
        fys = sy - 32768
        x0 = fxs >> 16
        y0 = fys >> 16
        tx = fxs & 0xFFFF
        ty = fys & 0xFFFF
        c00 = self.fetch(mip, x0, y0)
        c10 = self.fetch(mip, x0 + 1, y0)
        c01 = self.fetch(mip, x0, y0 + 1)
        c11 = self.fetch(mip, x0 + 1, y0 + 1)
        out = []
        invx, invy = 65536 - tx, 65536 - ty
        for c in range(4):
            h0 = c00[c] * invx + c10[c] * tx
            h1 = c01[c] * invx + c11[c] * tx
            v = h0 * invy + h1 * ty
            out.append((v + (1 << 31)) >> 32)
        return tuple(out)

    def sample(self, qu: int, qv: int, lod: float, linear: bool,
               trilinear: bool) -> tuple[int, int, int, int]:
        lq = int(math.floor(lod * 65536.0))
        lq = min(max(lq, 0), (self.mips - 1) << 16)
        if trilinear and self.mips > 1:
            a = lq >> 16
            wgt = lq & 0xFFFF
            b = min(a + 1, self.mips - 1)
            if a == b:
                wgt = 0
            ca = self.level(a, qu, qv, linear)
            if wgt == 0:
                return ca
            cb = self.level(b, qu, qv, linear)
            return tuple((ca[c] * (65536 - wgt) + cb[c] * wgt + 32768) >> 16
                         for c in range(4))
        mip = min((lq + 0x8000) >> 16, self.mips - 1)
        return self.level(mip, qu, qv, linear)


def words_of_bytes(rgba) -> tuple[int, int, int, int]:
    return tuple(f32_bits(v / 255.0) for v in rgba)


class EmulatorMirrorClampTests(unittest.TestCase):
    def setUp(self):
        if rts is None:
            self.skipTest("run_tex_sim helper module unavailable")

    def _run(self, prog, image: bytes, bank: bytearray):
        return rts.run_emulator(prog, image, bank, expect_fault=False,
                                tld_oob=False)

    def test_2d_nearest_linear_matches_independent_reference(self):
        prog, base_image, base_bank = rts.build_data()
        tex = RefTex(base_image, rts.TEX_ADDR, 8, 8, 32)
        for filt in (0, 1):
            image = bytearray(base_image)
            bank = bytearray(base_bank)
            rts.put_desc(image, bank, filt=filt, wu=4, wv=4)
            ref = self._run(prog, bytes(image), bank)
            for lane in range(32):
                ub, vb = struct.unpack_from("<II", image, 0x1100 + lane * 8)
                qu = warp_mirror_clamp_q16(ub)
                qv = warp_mirror_clamp_q16(vb)
                want = words_of_bytes(tex.sample(qu, qv, 0.0, bool(filt),
                                                 False))
                got = struct.unpack_from("<IIII", ref.memory,
                                         rts.OUT_TEX + lane * 16)
                self.assertEqual(got, want, f"filt {filt} lane {lane}")

    def test_mip_trilinear_mirror_clamp_matches_reference(self):
        prog, base_image, base_bank = rts.build_mip_data()
        image = bytearray(base_image)
        uvs = [(-0.25, 0.1), (1.25, 0.3), (-1.5, 2.0), (0.5, -0.75),
               (-0.01, 1.01), (2.0, -2.0), (0.3, 0.7), (-0.9, -0.1)] * 4
        for i, (u, v) in enumerate(uvs[:32]):
            struct.pack_into("<II", image, rts.UV_ADDR + i * 8,
                             f32_bits(u), f32_bits(v))
        bank = bytearray(base_bank)
        rts.put_desc(image, bank, filt=1, wu=4, wv=4, mip_count=4,
                     flags=2 | (15 << 23))
        ref = self._run(prog, bytes(image), bank)
        tex = RefTex(base_image, rts.TEX_ADDR, 8, 8, 32, mips=4)
        for lane in range(32):
            ub, vb = struct.unpack_from("<II", image, rts.UV_ADDR + lane * 8)
            lod = bits_f32(struct.unpack_from(
                "<I", image, rts.LOD_ADDR + lane * 8)[0])
            qu = warp_mirror_clamp_q16(ub)
            qv = warp_mirror_clamp_q16(vb)
            want_tex = words_of_bytes(tex.sample(qu, qv, 0.0, True, False))
            want_txl = words_of_bytes(tex.sample(qu, qv, lod, True, True))
            got_tex = struct.unpack_from("<IIII", ref.memory,
                                         rts.OUT_TEX + lane * 16)
            got_txl = struct.unpack_from("<IIII", ref.memory,
                                         rts.OUT_TLD + lane * 16)
            self.assertEqual(got_tex, want_tex, f"TEX lane {lane}")
            self.assertEqual(got_txl, want_txl, f"TXL lane {lane}")

    def test_mirror_clamp_descriptor_negatives_fault(self):
        prog, base_image, base_bank = rts.build_data()
        cases = [
            dict(filt=0, wu=5, wv=0),
            dict(filt=0, wu=0, wv=5),
            dict(filt=0, wu=0x80000000, wv=0),
            dict(filt=0, wu=0, wv=0, flags=(1 << 27)),
        ]
        for desc in cases:
            image = bytearray(base_image)
            bank = bytearray(base_bank)
            rts.put_desc(image, bank, **desc)
            mem = bytearray(0x8000)
            mem[:len(image)] = image
            result = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1),
                             memory=mem, const=bytes(bank), load_image=False)
            self.assertFalse(result.ok, desc)
            self.assertEqual(result.fault.code, 1, desc)

    def test_volume_reserved_w_bit31_combinations_fault(self):
        prog, base_image, base_bank = rts.build_data()
        for code in (0, 1, 3):
            image = bytearray(base_image)
            bank = bytearray(base_bank)
            rts.put_desc(
                image, bank, filt=0, wu=0, wv=0, width=4, height=4,
                pitch=16, fmt=0, mip_count=1, layer_count=4,
                flags=(1 << 28) | (1 << 31) | (code << 29))
            mem = bytearray(0x8000)
            mem[:len(image)] = image
            result = emu.run(prog, grid=(1, 1, 1), block=(32, 1, 1),
                             memory=mem, const=bytes(bank), load_image=False)
            self.assertFalse(result.ok, f"code {code}")
            self.assertEqual(result.fault.code, 1, f"code {code}")


if __name__ == "__main__":
    unittest.main()
