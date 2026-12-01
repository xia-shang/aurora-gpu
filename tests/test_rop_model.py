"""Independent reference model for the Aurora ROP (depth test + blending).

This module re-implements the ROP contract from scratch in Python (standard
library only) and is used by the unit tests and by the Verilator ROP
testbench runner (``tests/rop/run_rop.py``). It does not import or parse the
RTL; it is the behavioural reference.

Contract reproduced here (see ``hw/src/main/scala/aurora/ROP.scala``):

* one fragment per 64-byte record at ``frag_base + i*64``; little-endian
  ``u32`` words:
  ``x, y, depth24, tri, vertex_colorRGBA8, invw, shaded_colorRGBA8, unused[9]``;
  the ROP blends the **shaded** color in word 6 (byte offset 24) and ignores
  the vertex color in word 4;
* color and depth buffers hold one little-endian u32 per pixel at
  ``base + 4*(y*width + x)``; color is ``A<<24 | B<<16 | G<<8 | R``, depth is
  an unsigned 24-bit value in bits 23:0 and bits 31:24 are preserved;
* depth functions: 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER (24-bit unsigned);
  fragments that fail the depth test are discarded (no color read/write);
* blend modes: 0 none, 1 src-alpha, 2 additive (reserved 3 behaves as none);
  src-alpha blends every channel (including alpha) as
  ``(src*a + dst*(255-a) + 127) // 255``;
* ``write_mask`` bit0/1/2/3 selects R/G/B/A writes;
* ``passed`` counts fragments that pass the depth test (all in-range
  fragments when depth is disabled);
* fault 1 = bad config (width/height outside 1..4096, misaligned bases,
  ``frag_base`` not 64-byte aligned), no memory touched;
* fault 2 = fragment x >= width or y >= height; processing stops but earlier
  fragments stay applied;
* ``frag_count == 0`` completes with ``passed = 0`` and no fault.

Run from the repository root::

    python3 -m unittest tests.test_rop_model
"""

from __future__ import annotations

import struct
import unittest
from dataclasses import dataclass

FRAG_STRIDE = 64
FRAG_WORDS = FRAG_STRIDE // 4
MAX_DIM = 4096

FAULT_NONE = 0
FAULT_BAD_CONFIG = 1
FAULT_OUT_OF_RANGE = 2

DEPTH_LESS = 0
DEPTH_LEQUAL = 1
DEPTH_ALWAYS = 2
DEPTH_NEVER = 3

BLEND_NONE = 0
BLEND_SRC_ALPHA = 1
BLEND_ADDITIVE = 2

_M32 = (1 << 32) - 1


def rgba(r: int, g: int, b: int, a: int = 0xFF) -> int:
    """Pack one RGBA8 pixel the same way the hardware fragment words do."""
    return ((r & 0xFF) | ((g & 0xFF) << 8) | ((b & 0xFF) << 16) | ((a & 0xFF) << 24))


def unpack_rgba(word: int) -> tuple[int, int, int, int]:
    return (word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF, (word >> 24) & 0xFF)


@dataclass(frozen=True)
class Fragment:
    """One 64-byte fragment record (only the words the ROP uses)."""

    x: int
    y: int
    depth: int = 0
    tri: int = 0
    vertex_color: int = 0
    invw: int = 0
    color: int = 0  # shaded RGBA8, word 6

    def words(self) -> list[int]:
        words = [self.x, self.y, self.depth, self.tri,
                 self.vertex_color, self.invw, self.color]
        return [w & _M32 for w in words] + [0] * (FRAG_WORDS - len(words))

    def record(self) -> bytes:
        return b"".join(w.to_bytes(4, "little") for w in self.words())


def fragment_from_record(record: bytes) -> Fragment:
    if len(record) < FRAG_STRIDE:
        raise ValueError("fragment record must be 64 bytes")
    words = struct.unpack_from("<16I", record)
    return Fragment(words[0], words[1], words[2] & 0xFFFFFF, words[3],
                    words[4], words[5], words[6])


@dataclass
class RopConfig:
    frag_base: int = 0x0000
    color_base: int = 0x1000
    depth_base: int = 0x2000
    frag_count: int = 0
    width: int = 16
    height: int = 8
    depth_enable: bool = False
    depth_write: bool = False
    depth_func: int = DEPTH_LESS
    blend_mode: int = BLEND_NONE
    write_mask: int = 0xF


@dataclass
class RopResult:
    passed: int
    fault: int


def valid_config(cfg: RopConfig) -> bool:
    if not (0 < cfg.width <= MAX_DIM and 0 < cfg.height <= MAX_DIM):
        return False
    if cfg.frag_base & 0x3F:
        return False
    if cfg.color_base & 0x3:
        return False
    if cfg.depth_enable and (cfg.depth_base & 0x3):
        return False
    return True


def depth_passes(mode: int, src: int, dst: int) -> bool:
    src &= 0xFFFFFF
    dst &= 0xFFFFFF
    if mode == DEPTH_LESS:
        return src < dst
    if mode == DEPTH_LEQUAL:
        return src <= dst
    if mode == DEPTH_ALWAYS:
        return True
    return False  # DEPTH_NEVER and any reserved encoding


def blend_channel(mode: int, src: int, dst: int, src_a: int) -> int:
    if mode == BLEND_SRC_ALPHA:
        return (src * src_a + dst * (255 - src_a) + 127) // 255
    if mode == BLEND_ADDITIVE:
        return min(255, src + dst)
    return src  # BLEND_NONE and reserved encodings


def blend_color(mode: int, src: int, dst: int, write_mask: int) -> int:
    """Blend packed RGBA8 words and apply the per-channel write mask."""
    a = (src >> 24) & 0xFF
    out = 0
    for channel in range(4):
        s = (src >> (8 * channel)) & 0xFF
        d = (dst >> (8 * channel)) & 0xFF
        b = blend_channel(mode, s, d, a)
        out |= ((b if (write_mask >> channel) & 1 else d) & 0xFF) << (8 * channel)
    return out


def _get_u32(mem: bytearray, addr: int) -> int:
    return struct.unpack_from("<I", mem, addr)[0]


def _put_u32(mem: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<I", mem, addr, value & _M32)


def write_fragments(mem: bytearray, frag_base: int, fragments: list[Fragment]) -> None:
    for i, frag in enumerate(fragments):
        mem[frag_base + i * FRAG_STRIDE:frag_base + (i + 1) * FRAG_STRIDE] = frag.record()


def get_pixel_color(mem: bytearray, cfg: RopConfig, x: int, y: int) -> int:
    return _get_u32(mem, cfg.color_base + 4 * (y * cfg.width + x))


def put_pixel_color(mem: bytearray, cfg: RopConfig, x: int, y: int, value: int) -> None:
    _put_u32(mem, cfg.color_base + 4 * (y * cfg.width + x), value)


def get_pixel_depth(mem: bytearray, cfg: RopConfig, x: int, y: int) -> int:
    return _get_u32(mem, cfg.depth_base + 4 * (y * cfg.width + x))


def put_pixel_depth(mem: bytearray, cfg: RopConfig, x: int, y: int, value: int) -> None:
    _put_u32(mem, cfg.depth_base + 4 * (y * cfg.width + x), value)


def run_rop(mem: bytearray, cfg: RopConfig) -> RopResult:
    """Apply one ROP job to ``mem`` in place; returns passed/fault."""
    if not valid_config(cfg):
        return RopResult(0, FAULT_BAD_CONFIG)

    passed = 0
    for i in range(cfg.frag_count):
        record = mem[cfg.frag_base + i * FRAG_STRIDE:
                     cfg.frag_base + (i + 1) * FRAG_STRIDE]
        if len(record) < FRAG_STRIDE:
            raise ValueError("fragment buffer truncated")
        frag = fragment_from_record(record)

        if frag.x >= cfg.width or frag.y >= cfg.height:
            return RopResult(passed, FAULT_OUT_OF_RANGE)

        pixel = frag.y * cfg.width + frag.x
        addr = 4 * pixel
        passes = True

        if cfg.depth_enable:
            depth_addr = cfg.depth_base + addr
            dst_depth = _get_u32(mem, depth_addr)
            passes = depth_passes(cfg.depth_func, frag.depth, dst_depth)
            if passes and cfg.depth_write:
                # Write the low 24 bits; preserve the unused top byte.
                _put_u32(mem, depth_addr, (dst_depth & 0xFF000000) | (frag.depth & 0xFFFFFF))

        if not passes:
            continue
        passed += 1

        color_addr = cfg.color_base + addr
        dst_color = _get_u32(mem, color_addr)
        out_color = blend_color(cfg.blend_mode, frag.color, dst_color, cfg.write_mask)
        if cfg.write_mask:
            _put_u32(mem, color_addr, out_color)

    return RopResult(passed, FAULT_NONE)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _mem(size: int = 0x4000) -> bytearray:
    return bytearray(size)


def _cfg(**kwargs) -> RopConfig:
    base = RopConfig()
    for key, value in kwargs.items():
        if not hasattr(base, key):
            raise AttributeError(key)
        setattr(base, key, value)
    return base


def _run(fragments: list[Fragment], **kwargs) -> tuple[bytearray, RopConfig, RopResult]:
    cfg = _cfg(frag_count=len(fragments), **kwargs)
    mem = _mem()
    write_fragments(mem, cfg.frag_base, fragments)
    result = run_rop(mem, cfg)
    return mem, cfg, result


class TestFragmentContract(unittest.TestCase):
    def test_word_layout_and_shaded_color_offset(self) -> None:
        frag = Fragment(x=3, y=4, depth=0x123456, tri=7,
                        vertex_color=0x11223344, invw=0x00010000,
                        color=0xAABBCCDD)
        words = frag.words()
        self.assertEqual(len(words), 16)
        self.assertEqual(words[0], 3)
        self.assertEqual(words[1], 4)
        self.assertEqual(words[2], 0x123456)
        self.assertEqual(words[3], 7)
        self.assertEqual(words[4], 0x11223344)  # vertex color, ignored by ROP
        self.assertEqual(words[5], 0x00010000)
        self.assertEqual(words[6], 0xAABBCCDD)  # shaded color, ROP source
        record = frag.record()
        self.assertEqual(len(record), FRAG_STRIDE)
        self.assertEqual(record[16:20], b"\x44\x33\x22\x11")
        self.assertEqual(struct.unpack_from("<I", record, 24)[0], 0xAABBCCDD)

    def test_decode_from_memory(self) -> None:
        mem = _mem()
        frag = Fragment(5, 6, 0x00ABCDEF, 2, 0x01020304, 0x00008000, 0x8899AABB)
        write_fragments(mem, 0, [frag])
        self.assertEqual(fragment_from_record(bytes(mem[0:64])), frag)


class TestDepthFunctions(unittest.TestCase):
    def test_less_pass(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True, depth_func=DEPTH_LESS)
        write_fragments(mem, 0, [Fragment(0, 0, depth=10, color=rgba(1, 2, 3))])
        put_pixel_depth(mem, cfg, 0, 0, 0x100)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(1, 2, 3))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 10)

    def test_less_fail(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True, depth_func=DEPTH_LESS)
        write_fragments(mem, 0, [Fragment(0, 0, depth=10, color=rgba(1, 2, 3))])
        put_pixel_color(mem, cfg, 0, 0, rgba(9, 9, 9))
        put_pixel_depth(mem, cfg, 0, 0, 5)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(9, 9, 9))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 5)

    def test_lequal_equal_passes(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=False,
                   depth_func=DEPTH_LEQUAL, blend_mode=BLEND_NONE, write_mask=0x1)
        write_fragments(mem, 0, [Fragment(2, 1, depth=77, color=rgba(0x10, 0x20, 0x30))])
        put_pixel_depth(mem, cfg, 2, 1, 77)
        put_pixel_color(mem, cfg, 2, 1, rgba(1, 1, 1))
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        # only the R channel is written
        self.assertEqual(get_pixel_color(mem, cfg, 2, 1), rgba(0x10, 1, 1))

    def test_always(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True,
                   depth_func=DEPTH_ALWAYS)
        write_fragments(mem, 0, [Fragment(1, 1, depth=0x000001, color=rgba(4, 5, 6))])
        put_pixel_depth(mem, cfg, 1, 1, 0xFFFFFF)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_depth(mem, cfg, 1, 1), 0x000001)

    def test_never(self) -> None:
        mem, cfg, res = _run([Fragment(0, 0, depth=0, color=rgba(4, 5, 6))],
                             depth_enable=True, depth_write=True, depth_func=DEPTH_NEVER)
        self.assertEqual(res, RopResult(0, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), 0)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0)

    def test_reserved_depth_func_fails(self) -> None:
        mem, cfg, res = _run([Fragment(0, 0, depth=0, color=rgba(4, 5, 6))],
                             depth_enable=True, depth_func=3)
        # 3 is documented NEVER, so covered by test_never; a second check that
        # the ROP treats it as fail rather than crash.
        self.assertEqual(res.passed, 0)


class TestDepthState(unittest.TestCase):
    def test_depth_disabled_passes_all_and_keeps_depth(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=2, depth_enable=False, depth_write=True)
        write_fragments(mem, 0, [Fragment(0, 0, depth=1), Fragment(1, 0, depth=2)])
        put_pixel_depth(mem, cfg, 0, 0, 0xAAAAAAAA)
        put_pixel_depth(mem, cfg, 1, 0, 0xBBBBBBBB)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0xAAAAAAAA)
        self.assertEqual(get_pixel_depth(mem, cfg, 1, 0), 0xBBBBBBBB)

    def test_depth_write_preserves_top_byte(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True, depth_func=DEPTH_ALWAYS)
        write_fragments(mem, 0, [Fragment(0, 0, depth=0x00ABCDEF)])
        put_pixel_depth(mem, cfg, 0, 0, 0x5AFFFFFF)
        run_rop(mem, cfg)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0x5AABCDEF)

    def test_depth_write_disabled_keeps_depth(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=False, depth_func=DEPTH_ALWAYS)
        write_fragments(mem, 0, [Fragment(0, 0, depth=7)])
        put_pixel_depth(mem, cfg, 0, 0, 0x12345678)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0x12345678)

    def test_passed_counts_only_depth_passes(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=4, depth_enable=True, depth_write=False, depth_func=DEPTH_LESS)
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=1),  # < 100 -> pass
            Fragment(1, 0, depth=100),  # not < -> fail
            Fragment(2, 0, depth=99),  # pass
            Fragment(3, 0, depth=101),  # fail
        ])
        for x in range(4):
            put_pixel_depth(mem, cfg, x, 0, 100)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))


class TestBlending(unittest.TestCase):
    def test_blend_none_copies_source(self) -> None:
        mem, cfg, _ = _run([Fragment(0, 0, color=rgba(10, 20, 30, 40))])
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(10, 20, 30, 40))

    def test_src_alpha_math(self) -> None:
        # a = 0 -> destination, a = 255 -> source, a = 128 -> round(a*s/255)
        cases = [
            (rgba(200, 100, 50, 0), rgba(1, 2, 3), rgba(1, 2, 3)),
            (rgba(200, 100, 50, 255), rgba(1, 2, 3), rgba(200, 100, 50)),
            (rgba(0, 255, 0, 128), rgba(0, 0, 255), rgba(0, 128, 127, 191)),
        ]
        for src, dst, expected in cases:
            with self.subTest(src=src, dst=dst):
                mem = _mem()
                cfg = _cfg(frag_count=1, blend_mode=BLEND_SRC_ALPHA)
                write_fragments(mem, 0, [Fragment(0, 0, color=src)])
                put_pixel_color(mem, cfg, 0, 0, dst)
                run_rop(mem, cfg)
                self.assertEqual(get_pixel_color(mem, cfg, 0, 0), expected)

    def test_additive_saturates(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, blend_mode=BLEND_ADDITIVE)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(200, 100, 1, 250))])
        put_pixel_color(mem, cfg, 0, 0, rgba(100, 200, 1, 10))
        run_rop(mem, cfg)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(255, 255, 2, 255))

    def test_additive_over_black(self) -> None:
        mem, cfg, _ = _run([Fragment(0, 0, color=rgba(1, 2, 3, 4))],
                           blend_mode=BLEND_ADDITIVE)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(1, 2, 3, 4))

    def test_write_mask(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, blend_mode=BLEND_NONE, write_mask=0b0101)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(0x11, 0x22, 0x33, 0x44))])
        put_pixel_color(mem, cfg, 0, 0, rgba(0xAA, 0xBB, 0xCC, 0xDD))
        run_rop(mem, cfg)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(0x11, 0xBB, 0x33, 0xDD))

    def test_zero_write_mask_keeps_color(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, blend_mode=BLEND_NONE, write_mask=0x0)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(1, 2, 3, 4))])
        put_pixel_color(mem, cfg, 0, 0, rgba(9, 8, 7, 6))
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(9, 8, 7, 6))

    def test_reserved_blend_mode_is_none(self) -> None:
        mem, cfg, _ = _run([Fragment(0, 0, color=rgba(1, 2, 3, 4))], blend_mode=3)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(1, 2, 3, 4))


class TestMemoryPreservation(unittest.TestCase):
    def test_multiple_pixels_share_a_line(self) -> None:
        # width 16 means each row of 16 RGBA8 pixels is exactly one 64-byte line.
        mem = _mem()
        cfg = _cfg(frag_count=3, width=16, height=8,
                   depth_enable=True, depth_write=True, depth_func=DEPTH_ALWAYS,
                   blend_mode=BLEND_NONE)
        original = [rgba(0x10 + i, 0x20 + i, 0x30 + i, 0x40 + i) for i in range(16)]
        for x in range(16):
            put_pixel_color(mem, cfg, x, 0, original[x])
            put_pixel_depth(mem, cfg, x, 0, 0x1000 + x)
        targets = {
            0: (1, rgba(1, 1, 1)),
            7: (2, rgba(2, 2, 2)),
            15: (3, rgba(3, 3, 3)),
        }
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=1, color=rgba(1, 1, 1)),
            Fragment(7, 0, depth=2, color=rgba(2, 2, 2)),
            Fragment(15, 0, depth=3, color=rgba(3, 3, 3)),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(3, FAULT_NONE))
        for x in range(16):
            if x in targets:
                depth, color = targets[x]
                self.assertEqual(get_pixel_color(mem, cfg, x, 0), color)
                self.assertEqual(get_pixel_depth(mem, cfg, x, 0), depth)
            else:
                self.assertEqual(get_pixel_color(mem, cfg, x, 0), original[x])
                self.assertEqual(get_pixel_depth(mem, cfg, x, 0), 0x1000 + x)

    def test_adjacent_rows_preserved(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, width=4, height=4, blend_mode=BLEND_NONE)
        snapshot = {}
        for y in range(4):
            for x in range(4):
                c = rgba(x, y, x ^ y, 0x80)
                put_pixel_color(mem, cfg, x, y, c)
                snapshot[(x, y)] = c
        write_fragments(mem, 0, [Fragment(2, 2, color=rgba(0xEE, 0xEE, 0xEE, 0xEE))])
        run_rop(mem, cfg)
        for y in range(4):
            for x in range(4):
                expected = rgba(0xEE, 0xEE, 0xEE, 0xEE) if (x, y) == (2, 2) else snapshot[(x, y)]
                self.assertEqual(get_pixel_color(mem, cfg, x, y), expected)

    def test_sequential_fragments_same_pixel(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=2, blend_mode=BLEND_ADDITIVE)
        write_fragments(mem, 0, [
            Fragment(0, 0, color=rgba(10, 20, 30, 40)),
            Fragment(0, 0, color=rgba(1, 2, 3, 4)),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(11, 22, 33, 44))


class TestBounds(unittest.TestCase):
    def test_edge_pixels(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=4, width=16, height=8)
        pixels = [(0, 0), (15, 0), (0, 7), (15, 7)]
        write_fragments(mem, 0, [Fragment(x, y, color=rgba(x, y, 7, 8)) for x, y in pixels])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(4, FAULT_NONE))
        for x, y in pixels:
            self.assertEqual(get_pixel_color(mem, cfg, x, y), rgba(x, y, 7, 8))

    def test_non_square_non_power_of_two_viewport(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=2, width=10, height=7, blend_mode=BLEND_NONE)
        write_fragments(mem, 0, [
            Fragment(9, 6, color=rgba(1, 2, 3, 4)),
            Fragment(3, 4, color=rgba(5, 6, 7, 8)),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 9, 6), rgba(1, 2, 3, 4))
        self.assertEqual(get_pixel_color(mem, cfg, 3, 4), rgba(5, 6, 7, 8))
        self.assertEqual(get_pixel_color(mem, cfg, 6, 9), 0)  # different y*width+x

    def test_out_of_range_fragment_stops_after_prior_writes(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=3, width=16, height=8)
        write_fragments(mem, 0, [
            Fragment(1, 1, color=rgba(1, 1, 1)),
            Fragment(16, 1, color=rgba(2, 2, 2)),  # x == width
            Fragment(3, 3, color=rgba(3, 3, 3)),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_OUT_OF_RANGE))
        self.assertEqual(get_pixel_color(mem, cfg, 1, 1), rgba(1, 1, 1))
        self.assertEqual(get_pixel_color(mem, cfg, 3, 3), 0)

    def test_y_out_of_range(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, width=16, height=8)
        write_fragments(mem, 0, [Fragment(0, 8, color=rgba(2, 2, 2))])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_OUT_OF_RANGE))

    def test_huge_fragment_coordinates(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, width=16, height=8)
        write_fragments(mem, 0, [Fragment(0xFFFFFFF0, 0, color=rgba(2, 2, 2))])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_OUT_OF_RANGE))


class TestConfigAndCompletion(unittest.TestCase):
    def test_bad_dimensions(self) -> None:
        for width, height in ((0, 8), (8, 0), (4097, 8), (8, 4097)):
            with self.subTest(width=width, height=height):
                mem = bytearray(b"\xAA" * 0x4000)
                cfg = _cfg(frag_count=1, width=width, height=height)
                res = run_rop(mem, cfg)
                self.assertEqual(res, RopResult(0, FAULT_BAD_CONFIG))
                self.assertEqual(mem, bytearray(b"\xAA" * 0x4000))

    def test_bad_alignment(self) -> None:
        for field in ("frag_base", "color_base"):
            with self.subTest(field=field):
                mem = bytearray(b"\xAA" * 0x4000)
                cfg = _cfg(frag_count=1, depth_enable=True, **{field: 0x1002})
                res = run_rop(mem, cfg)
                self.assertEqual(res, RopResult(0, FAULT_BAD_CONFIG))
                self.assertEqual(mem, bytearray(b"\xAA" * 0x4000))

    def test_bad_depth_base_only_when_depth_enabled(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_base=0x2003)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_BAD_CONFIG))

        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=False, depth_base=0x2003)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))

    def test_zero_fragments_completes_cleanly(self) -> None:
        mem = bytearray(b"\x5A" * 0x4000)
        before = bytes(mem)
        cfg = _cfg(frag_count=0, depth_enable=True, depth_write=True)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_NONE))
        self.assertEqual(bytes(mem), before)

    def test_vertex_color_word_ignored(self) -> None:
        mem, cfg, _ = _run([Fragment(0, 0, vertex_color=rgba(9, 9, 9, 9),
                                     color=rgba(1, 2, 3, 4))])
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(1, 2, 3, 4))


if __name__ == "__main__":
    unittest.main()
