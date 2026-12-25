#!/usr/bin/env python3
"""Standalone model tests for the new RTL ROP depth/stencil attachment
formats: D16_UNORM (encoding 3), X8_D24_UNORM_PACK32 (encoding 4) and
S8_UINT (encoding 5).  Kept under tests/rop/ so the bounded discovery
inventory in docs/17 / release_gate stays at its checked-in denominator.

Run from the repository root::

    PYTHONPATH=sw:tests python3 tests/rop/test_depthfmts_model.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "tests"))

from test_rop_model import (  # noqa: E402
    DEPTH_D16,
    DEPTH_S8,
    DEPTH_X8D24,
    FAULT_BAD_CONFIG,
    FAULT_NONE,
    FAULT_UNSUPPORTED,
    DEPTH_LESS,
    RESOLVE_MIN,
    STENCIL_ALWAYS,
    STENCIL_EQUAL,
    STENCIL_INCR_SAT,
    STENCIL_KEEP,
    STENCIL_REPLACE,
    Fragment,
    RopResult,
    _cfg,
    _get_u32,
    _put_u32,
    get_pixel_depth,
    put_pixel_depth,
    run_rop,
    write_fragments,
)


class TestDepthStencilAttachmentFormats(unittest.TestCase):
    """D16_UNORM, X8_D24_UNORM_PACK32 and S8_UINT ROP contracts."""

    def _pattern(self, size: int) -> bytearray:
        return bytearray(((i * 37 + 11) & 0xFF) for i in range(size))

    def test_d16_clear_layout_and_preservation(self):
        mem = self._pattern(0x6000)
        before = bytes(mem)
        cfg = _cfg(width=5, height=3, depth_format=DEPTH_D16,
                   depth_base=0x2000, clear_mask=0x2, clear_depth=0xABCD)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_NONE, cleared=15,
                                        clear_lines=1))
        for i in range(15):
            self.assertEqual(mem[0x2000 + 2 * i], 0xCD)
            self.assertEqual(mem[0x2000 + 2 * i + 1], 0xAB)
        self.assertEqual(bytes(mem[:0x2000]), before[:0x2000])
        self.assertEqual(bytes(mem[0x2000 + 30:]), before[0x2000 + 30:])

    def test_d16_depth_test_write_preserves_neighbor_halfword(self):
        mem = self._pattern(0x6000)
        cfg = _cfg(frag_count=4, width=8, height=2, depth_format=DEPTH_D16,
                   depth_base=0x2000, depth_enable=True, depth_write=True,
                   depth_func=DEPTH_LESS, write_mask=0)
        before = bytes(mem)
        for x in range(8):
            put_pixel_depth(mem, cfg, x, 0, 0x0200)
        ref = bytes(mem)
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=0x01FF),
            Fragment(1, 0, depth=0x0200),
            Fragment(2, 0, depth=0x0201),
            Fragment(7, 1, depth=0x0000),
        ])
        before = bytes(mem)
        # Row 1 was never seeded: zero depth, so LESS 0 passes and writes.
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0x01FF)
        self.assertEqual(get_pixel_depth(mem, cfg, 1, 0), 0x0200)
        self.assertEqual(get_pixel_depth(mem, cfg, 2, 0), 0x0200)
        self.assertEqual(get_pixel_depth(mem, cfg, 7, 1), 0x0000)
        # Only the two addressed 16-bit halfwords changed; the other 16-bit
        # slots and all bytes outside the depth rows are untouched.
        self.assertEqual(mem[0x2002:0x201E], ref[0x2002:0x201E])
        self.assertEqual(mem[0x201E:0x2020], b"\x00\x00")
        self.assertEqual(bytes(mem[:0x2000]), before[:0x2000])
        self.assertEqual(bytes(mem[0x2020:]), ref[0x2020:])

    def test_d16_hiz_early_z_and_bias(self):
        mem = bytearray(0x6000)
        seed = _cfg(width=8, height=8, depth_format=DEPTH_D16,
                    depth_base=0x2000, clear_mask=0x2, clear_depth=100)
        self.assertEqual(run_rop(mem, seed).fault, FAULT_NONE)
        frags = [Fragment(0, 0, depth=150), Fragment(1, 0, depth=50),
                 Fragment(2, 0, depth=100)]
        write_fragments(mem, 0, frags)
        # Bias -1 makes 100 -> 99 (passes LESS 100), 50 -> 49 (passes) and
        # 150 -> 149 (rejects in the fully-occluded Hi-Z tile).
        cfg = _cfg(frag_count=3, width=8, height=8, depth_format=DEPTH_D16,
                   depth_base=0x2000, depth_enable=True, depth_write=False,
                   depth_func=DEPTH_LESS, depth_bias=-1, early_z=True,
                   hiz_enable=True, count_out=0x900)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertEqual((res.passed, res.z_rejected, res.z_shaded), (2, 1, 2))
        self.assertEqual(_get_u32(mem, 0x900), 2)
        self.assertEqual(get_pixel_depth(mem, seed, 0, 0), 100)

    def test_x8_clear_preserves_top_byte(self):
        mem = self._pattern(0x6000)
        before = bytes(mem)
        width, height = 7, 5
        for i in range(width * height):
            top = (i * 13 + 5) & 0xFF
            _put_u32(mem, 0x2000 + 4 * i, (top << 24) | 0x00FFFFFF)
        ref = bytes(mem)
        cfg = _cfg(width=width, height=height, depth_format=DEPTH_X8D24,
                   depth_base=0x2000, clear_mask=0x2, clear_depth=0x123456)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertEqual(res.cleared, width * height)
        for i in range(width * height):
            word = _get_u32(mem, 0x2000 + 4 * i)
            self.assertEqual(word & 0xFFFFFF, 0x123456)
            self.assertEqual(word >> 24, (i * 13 + 5) & 0xFF)
        self.assertEqual(bytes(mem[:0x2000]), before[:0x2000])
        self.assertEqual(bytes(mem[0x2000 + 4 * width * height:]),
                         ref[0x2000 + 4 * width * height:])

    def test_x8_depth_compare_write_preserves_top_byte(self):
        mem = bytearray(0x6000)
        cfg = _cfg(frag_count=3, width=4, height=1,
                   depth_format=DEPTH_X8D24, depth_base=0x2000,
                   depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                   write_mask=0)
        _put_u32(mem, 0x2000, 0xAA000100)
        _put_u32(mem, 0x2004, 0xFF000200)
        _put_u32(mem, 0x2008, 0x12000100)
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=0x80),       # < 0x100, pass
            Fragment(1, 0, depth=0x1FF),      # < 0x200 ignoring top 0xFF
            Fragment(2, 0, depth=0x100),      # equal: fails LESS
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 2)
        self.assertEqual(_get_u32(mem, 0x2000), 0xAA000080)
        self.assertEqual(_get_u32(mem, 0x2004), 0xFF0001FF)
        self.assertEqual(_get_u32(mem, 0x2008), 0x12000100)

    def test_s8_clear_and_stencil_ops(self):
        mem = self._pattern(0x6000)
        before = bytes(mem)
        width, height = 9, 4
        cfg = _cfg(width=width, height=height, depth_format=DEPTH_S8,
                   stencil_base=0x3000, clear_mask=0x4, clear_stencil=0x11)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertEqual(res.cleared, width * height)
        for i in range(width * height):
            self.assertEqual(mem[0x3000 + i], 0x11)
        self.assertEqual(bytes(mem[:0x3000]), before[:0x3000])
        self.assertEqual(bytes(mem[0x3000 + width * height:]),
                         before[0x3000 + width * height:])
        # REPLACE two pixels, then EQUAL/INCR_SAT with a write mask.
        draw = _cfg(frag_count=2, width=width, height=height,
                    depth_format=DEPTH_S8, stencil_base=0x3000,
                    depth_enable=False, depth_write=False, stencil_enable=True,
                    stencil_func=STENCIL_ALWAYS, stencil_ref=0x22,
                    stencil_zpass=STENCIL_REPLACE, stencil_write_mask=0xFF,
                    write_mask=0)
        write_fragments(mem, 0, [Fragment(0, 0), Fragment(2, 1)])
        res = run_rop(mem, draw)
        self.assertEqual(res.passed, 2)
        self.assertEqual(mem[0x3000], 0x22)
        self.assertEqual(mem[0x3000 + 1 * width + 2], 0x22)
        self.assertEqual(mem[0x3000 + 1], 0x11)
        cfg2 = _cfg(frag_count=2, width=width, height=height,
                    depth_format=DEPTH_S8, stencil_base=0x3000,
                    depth_enable=False, depth_write=False, stencil_enable=True,
                    stencil_func=STENCIL_EQUAL, stencil_ref=0x22,
                    stencil_read_mask=0xFF, stencil_write_mask=0x0F,
                    stencil_sfail=STENCIL_INCR_SAT,
                    stencil_zfail=STENCIL_KEEP,
                    stencil_zpass=STENCIL_KEEP, write_mask=0)
        write_fragments(mem, 0, [Fragment(0, 0), Fragment(1, 0)])
        res = run_rop(mem, cfg2)
        self.assertEqual(res.passed, 1)
        self.assertEqual(mem[0x3000], 0x22)          # EQUAL pass, KEEP
        self.assertEqual(mem[0x3000 + 1], 0x12)      # fail -> INCR_SAT

    def test_new_format_unsupported_and_alignment_matrix(self):
        cases = [
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_D16, stencil_enable=True)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_D16, clear_mask=0x4)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_X8D24, stencil_enable=True)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_X8D24, clear_mask=0x4)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_S8, depth_enable=True)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_S8, depth_write=True)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_S8, clear_mask=0x2)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_D16, samples=4)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_X8D24, samples=4)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_S8, samples=4)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_D16, resolve_depth_mode=RESOLVE_MIN)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_D16, wide_mode=1)),
            (FAULT_UNSUPPORTED,
             dict(depth_format=DEPTH_D16, atom_mode=1)),
            (FAULT_UNSUPPORTED, dict(depth_format=6)),
            (FAULT_UNSUPPORTED, dict(depth_format=7)),
            (FAULT_BAD_CONFIG,
             dict(depth_format=DEPTH_D16, clear_mask=0x2,
                  depth_base=0x2001)),
        ]
        for expected, kw in cases:
            with self.subTest(**kw):
                mem = self._pattern(0x6000)
                base = dict(frag_count=1, width=8, height=4,
                            depth_base=0x2000, stencil_base=0x3000,
                            color_base=0x1000, write_mask=0)
                base.update(kw)
                cfg = _cfg(**base)
                write_fragments(mem, 0, [Fragment(0, 0)])
                before = bytes(mem)
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, expected)
                self.assertEqual(bytes(mem), before)



if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
