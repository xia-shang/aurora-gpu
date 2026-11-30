"""Independent reference model for the Aurora fixed-function rasterizer.

This module re-implements the rasterizer contract from scratch in Python
(standard library only) and is used by the unit tests. It deliberately does
not import or parse the RTL; it is a behavioural reference for the
edge/bbox/coverage math.

Contract reproduced here (see ``hw/src/main/scala/aurora/Rasterizer.scala``):

* vertex buffer: 128 bytes per triangle, three 32-byte records
  ``u32 sx16.16, u32 sy16.16, u32 depth24, u32 invw16.16, u32 colorRGBA8,
  u32 pad[3]``;
* positions are signed 16.16 fixed point, pixel centers are
  ``(x << 16) + 0x8000``;
* bounding box is ``floor(sx), floor(sy)`` clamped to the viewport;
* a pixel is covered when all three edge values are ``>= 0`` or all are
  ``<= 0`` (both windings fill, no top-left rule);
* fragments are scanned row-major and carry ``x, y, depth, tri, color,
  invw`` with ``depth/color/invw`` taken from v0;
* fragment writes stop with fault 1 when the ``2**20`` fragment cap is hit;
* width/height of 0 or greater than 4096 are fault 2.

The edge function uses two's-complement wrapping at 64 bits to match the
``SInt(64)`` datapath.

Run from the repository root::

    python3 -m unittest tests.test_rasterizer_model
"""

from __future__ import annotations

import random
import struct
import unittest
from dataclasses import dataclass

TRI_STRIDE = 128
VERT_STRIDE = 32
FRAG_STRIDE = 64
FRAG_WORDS = FRAG_STRIDE // 4

MAX_FRAGMENTS = 1 << 20
MAX_DIM = 4096

FAULT_NONE = 0
FAULT_OVERFLOW = 1
FAULT_BAD_CONFIG = 2

_M32 = (1 << 32) - 1
_M64 = (1 << 64) - 1


def _s32(value: int) -> int:
    value &= _M32
    return value - (1 << 32) if value & (1 << 31) else value


def _s64(value: int) -> int:
    value &= _M64
    return value - (1 << 64) if value & (1 << 63) else value


def fixed(pixels: float) -> int:
    """Convert a pixel value to 16.16 (exact for typical test inputs)."""
    return int(round(pixels * 65536.0))


# ---------------------------------------------------------------------------
# Vertex records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Vertex:
    sx: int
    sy: int
    depth: int = 0
    invw: int = 0
    color: int = 0


def vertex_from_record(record: bytes) -> Vertex:
    """Decode one 32-byte vertex record (little-endian u32 words)."""
    if len(record) < VERT_STRIDE:
        raise ValueError("vertex record must be at least 32 bytes")
    sx, sy, depth, invw, color, _p0, _p1, _p2 = struct.unpack_from("<8I", record)
    return Vertex(_s32(sx), _s32(sy), depth, invw, color)


def load_triangles(buffer: bytes, base: int = 0, count: int = 1) -> list[tuple[Vertex, Vertex, Vertex]]:
    """Decode ``count`` triangles from a packed vertex buffer."""
    triangles = []
    for tri in range(count):
        off = base + tri * TRI_STRIDE
        triangles.append((
            vertex_from_record(buffer[off:off + VERT_STRIDE]),
            vertex_from_record(buffer[off + VERT_STRIDE:off + 2 * VERT_STRIDE]),
            vertex_from_record(buffer[off + 2 * VERT_STRIDE:off + 3 * VERT_STRIDE]),
        ))
    return triangles


# ---------------------------------------------------------------------------
# Edge, bounding box and coverage math
# ---------------------------------------------------------------------------


def pixel_center(x: int, y: int) -> tuple[int, int]:
    return (x << 16) + 0x8000, (y << 16) + 0x8000


def edge(ax: int, ay: int, bx: int, by: int, px: int, py: int) -> int:
    """Signed 16.16 edge function with 64-bit wrapping, as in the RTL."""
    dx = _s64(bx - ax)
    dy = _s64(by - ay)
    t0 = _s64(dx * _s64(py - ay))
    t1 = _s64(dy * _s64(px - ax))
    return _s64(t0 - t1)


def triangle_bbox(
    v0: Vertex, v1: Vertex, v2: Vertex, width: int, height: int
) -> tuple[int, int, int, int] | None:
    """Clamped bounding box, or None when it does not intersect the viewport."""
    if not (0 < width <= MAX_DIM and 0 < height <= MAX_DIM):
        raise ValueError("viewport dimensions must be in 1..4096")
    xs = (v0.sx >> 16, v1.sx >> 16, v2.sx >> 16)
    ys = (v0.sy >> 16, v1.sy >> 16, v2.sy >> 16)
    min_x = max(min(xs), 0)
    max_x = min(max(xs), width - 1)
    min_y = max(min(ys), 0)
    max_y = min(max(ys), height - 1)
    if min_x > max_x or min_y > max_y:
        return None
    return min_x, max_x, min_y, max_y


def edge_values(v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int) -> tuple[int, int, int]:
    px, py = pixel_center(x, y)
    return (
        edge(v0.sx, v0.sy, v1.sx, v1.sy, px, py),
        edge(v1.sx, v1.sy, v2.sx, v2.sy, px, py),
        edge(v2.sx, v2.sy, v0.sx, v0.sy, px, py),
    )


def covered(v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int) -> bool:
    e0, e1, e2 = edge_values(v0, v1, v2, x, y)
    return (e0 >= 0 and e1 >= 0 and e2 >= 0) or (
        e0 <= 0 and e1 <= 0 and e2 <= 0
    )


# ---------------------------------------------------------------------------
# Fragment scan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fragment:
    x: int
    y: int
    depth: int
    tri: int
    color: int
    invw: int


@dataclass
class RasterResult:
    fragments: list[Fragment]
    fault: int

    @property
    def frag_count(self) -> int:
        return len(self.fragments)


def rasterize(
    triangles: list[tuple[Vertex, Vertex, Vertex]],
    width: int,
    height: int,
    *,
    max_fragments: int = MAX_FRAGMENTS,
) -> RasterResult:
    """Reference fragment scan. Fragments are produced in row-major order."""
    if width <= 0 or width > MAX_DIM or height <= 0 or height > MAX_DIM:
        return RasterResult([], FAULT_BAD_CONFIG)

    fragments: list[Fragment] = []
    for tri_index, (v0, v1, v2) in enumerate(triangles):
        box = triangle_bbox(v0, v1, v2, width, height)
        if box is None:
            continue
        min_x, max_x, min_y, max_y = box
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                if not covered(v0, v1, v2, x, y):
                    continue
                if len(fragments) >= max_fragments:
                    return RasterResult(fragments, FAULT_OVERFLOW)
                fragments.append(
                    Fragment(x, y, v0.depth, tri_index, v0.color, v0.invw)
                )
    return RasterResult(fragments, FAULT_NONE)


def fragment_words(fragment: Fragment) -> list[int]:
    """16 little-endian u32 words of the 64-byte fragment record."""
    words = [
        fragment.x,
        fragment.y,
        fragment.depth,
        fragment.tri,
        fragment.color,
        fragment.invw,
    ]
    return words + [0] * (FRAG_WORDS - len(words))


def fragment_record(fragment: Fragment) -> bytes:
    return b"".join(w.to_bytes(4, "little") for w in fragment_words(fragment))


def count_word(frag_count: int) -> bytes:
    """Little-endian u32 written to ``countAddr`` with strb 0xF."""
    return (frag_count & _M32).to_bytes(4, "little")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _v(x: float, y: float, *, depth: int = 0, invw: int = 0, color: int = 0) -> Vertex:
    return Vertex(fixed(x), fixed(y), depth, invw, color)


def _pixels(result: RasterResult) -> list[tuple[int, int]]:
    return [(f.x, f.y) for f in result.fragments]


class TestVertexLayout(unittest.TestCase):
    def test_parse_vertex_record(self) -> None:
        record = struct.pack(
            "<8I",
            0x00010000,
            (-0x00010000) & _M32,
            0x00ABCDEF,
            0x00008000,
            0xAABBCCDD,
            1,
            2,
            3,
        )
        v = vertex_from_record(record)
        self.assertEqual(v.sx, 0x00010000)
        self.assertEqual(v.sy, -0x00010000)
        self.assertEqual(v.depth, 0x00ABCDEF)
        self.assertEqual(v.invw, 0x00008000)
        self.assertEqual(v.color, 0xAABBCCDD)

    def test_record_stride_and_signed_positions(self) -> None:
        buffer = bytearray(TRI_STRIDE * 2)
        # Triangle 1 lives at byte offset 128.
        struct.pack_into("<8I", buffer, 128, fixed(3.0), fixed(4.0), 7, 8, 9, 0, 0, 0)
        struct.pack_into("<8I", buffer, 160, fixed(-2.0) & _M32, fixed(5.0), 0, 0, 0, 0, 0, 0)
        struct.pack_into("<8I", buffer, 192, fixed(1.0), fixed(-1.0) & _M32, 0, 0, 0, 0, 0, 0)
        triangles = load_triangles(bytes(buffer), base=TRI_STRIDE, count=1)
        self.assertEqual(len(triangles), 1)
        v0, v1, v2 = triangles[0]
        self.assertEqual((v0.sx >> 16, v0.sy >> 16), (3, 4))
        self.assertEqual((v1.sx >> 16, v1.sy >> 16), (-2, 5))
        self.assertEqual((v2.sx >> 16, v2.sy >> 16), (1, -1))
        self.assertEqual((v0.depth, v0.invw, v0.color), (7, 8, 9))


class TestBoundingBox(unittest.TestCase):
    def test_simple_bbox(self) -> None:
        box = triangle_bbox(_v(0, 0), _v(2, 0), _v(0, 2), 8, 8)
        self.assertEqual(box, (0, 2, 0, 2))

    def test_bbox_uses_floor(self) -> None:
        # 1.75 floors to 1, -0.25 floors to -1 (then clamps to 0).
        v0 = Vertex(fixed(1.75), fixed(-0.25))
        v1 = Vertex(fixed(4.5), fixed(2.0))
        v2 = Vertex(fixed(2.0), fixed(3.75))
        box = triangle_bbox(v0, v1, v2, 16, 16)
        self.assertEqual(box, (1, 4, 0, 3))

    def test_bbox_clips_to_viewport(self) -> None:
        box = triangle_bbox(_v(-4, -4), _v(2, -4), _v(-4, 2), 8, 8)
        self.assertEqual(box, (0, 2, 0, 2))

    def test_bbox_fully_outside(self) -> None:
        self.assertIsNone(triangle_bbox(_v(10, 10), _v(12, 10), _v(10, 12), 8, 8))
        self.assertIsNone(triangle_bbox(_v(-10, -10), _v(-8, -10), _v(-10, -8), 8, 8))


class TestCoverage(unittest.TestCase):
    def test_expected_pixels(self) -> None:
        v0, v1, v2 = _v(0, 0), _v(2, 0), _v(0, 2)
        result = rasterize([(v0, v1, v2)], 8, 8)
        self.assertEqual(result.fault, FAULT_NONE)
        self.assertEqual(_pixels(result), [(0, 0), (1, 0), (0, 1)])

    def test_both_windings_fill(self) -> None:
        tri = (_v(0, 0), _v(3, 0), _v(0, 3))
        cw = rasterize([tri], 8, 8)
        ccw = rasterize([(tri[0], tri[2], tri[1])], 8, 8)
        self.assertEqual(cw.fault, FAULT_NONE)
        self.assertEqual(ccw.fault, FAULT_NONE)
        self.assertEqual(_pixels(cw), _pixels(ccw))
        self.assertGreater(cw.frag_count, 0)

    def test_pixel_center_on_edge_is_covered(self) -> None:
        # Hypotenuse x + y = 1 passes exactly through pixel (0, 0)'s center
        # (0.5, 0.5): the >= 0 test must include it, and the adjacent center
        # (1.5, 0.5) is outside.
        result = rasterize([(_v(0, 0), _v(1, 0), _v(0, 1))], 8, 8)
        self.assertEqual(_pixels(result), [(0, 0)])

    def test_degenerate_triangle_covers_its_bbox(self) -> None:
        # A zero-area triangle has all edge values 0 inside the bbox; v1
        # accepts it (documented absence of degeneracy rejection).
        result = rasterize([(_v(1, 1), _v(1, 1), _v(1, 1))], 4, 4)
        self.assertEqual(_pixels(result), [(1, 1)])

    def test_row_major_scan_order(self) -> None:
        result = rasterize([(_v(0, 0), _v(3, 0), _v(0, 3))], 8, 8)
        coords = _pixels(result)
        self.assertEqual(coords, sorted(coords, key=lambda p: (p[1], p[0])))

    def test_random_triangles_windings_agree(self) -> None:
        rng = random.Random(1234)
        for _ in range(40):
            v0 = _v(rng.uniform(-4, 12), rng.uniform(-4, 12))
            v1 = _v(rng.uniform(-4, 12), rng.uniform(-4, 12))
            v2 = _v(rng.uniform(-4, 12), rng.uniform(-4, 12))
            a = rasterize([(v0, v1, v2)], 16, 16)
            b = rasterize([(v0, v2, v1)], 16, 16)
            self.assertEqual(a.fault, FAULT_NONE)
            self.assertEqual(_pixels(a), _pixels(b))
            for frag in a.fragments:
                self.assertIsNotNone(triangle_bbox(v0, v1, v2, 16, 16))
                self.assertTrue(covered(v0, v1, v2, frag.x, frag.y))


class TestFragmentRecords(unittest.TestCase):
    def test_fields_come_from_v0(self) -> None:
        v0 = _v(0, 0, depth=0x123456, invw=0x00008000, color=0x11223344)
        v1 = _v(4, 0, depth=1, invw=2, color=3)
        v2 = _v(0, 4, depth=4, invw=5, color=6)
        result = rasterize([(v0, v1, v2)], 8, 8)
        self.assertGreater(result.frag_count, 0)
        first = result.fragments[0]
        self.assertEqual((first.x, first.y), (0, 0))
        self.assertEqual(first.depth, 0x123456)
        self.assertEqual(first.color, 0x11223344)
        self.assertEqual(first.invw, 0x00008000)
        self.assertEqual(first.tri, 0)

    def test_multiple_triangles_indices(self) -> None:
        tri0 = (_v(0, 0), _v(2, 0), _v(0, 2))
        tri1 = (_v(4, 4), _v(6, 4), _v(4, 6))
        result = rasterize([tri0, tri1], 8, 8)
        self.assertEqual(result.frag_count, 6)
        self.assertEqual([f.tri for f in result.fragments], [0, 0, 0, 1, 1, 1])

    def test_fragment_record_bytes(self) -> None:
        frag = Fragment(3, 7, 0xAABBCCDD, 2, 0x01020304, 0x00010000)
        words = fragment_words(frag)
        self.assertEqual(len(words), 16)
        self.assertEqual(words[:6], [3, 7, 0xAABBCCDD, 2, 0x01020304, 0x00010000])
        self.assertEqual(words[6:], [0] * 10)
        record = fragment_record(frag)
        self.assertEqual(len(record), FRAG_STRIDE)
        self.assertEqual(record[:4], b"\x03\x00\x00\x00")
        self.assertEqual(record[8:12], b"\xdd\xcc\xbb\xaa")  # depth
        self.assertEqual(record[16:20], b"\x04\x03\x02\x01")  # color

    def test_count_word_little_endian(self) -> None:
        self.assertEqual(count_word(0), b"\x00\x00\x00\x00")
        self.assertEqual(count_word(0x01020304), b"\x04\x03\x02\x01")
        self.assertEqual(count_word((1 << 32) + 5), b"\x05\x00\x00\x00")


class TestFaults(unittest.TestCase):
    def test_bad_config(self) -> None:
        tri = [_v(0, 0), _v(2, 0), _v(0, 2)]
        for width, height in ((0, 8), (8, 0), (4097, 8), (8, 4097), (-1, 8)):
            with self.subTest(width=width, height=height):
                result = rasterize([tri], width, height)
                self.assertEqual(result.fault, FAULT_BAD_CONFIG)
                self.assertEqual(result.frag_count, 0)

    def test_fragment_cap(self) -> None:
        tri = (_v(0, 0), _v(8, 0), _v(0, 8))
        result = rasterize([tri], 16, 16, max_fragments=5)
        self.assertEqual(result.fault, FAULT_OVERFLOW)
        self.assertEqual(result.frag_count, 5)

    def test_offscreen_triangle_is_not_a_fault(self) -> None:
        result = rasterize([(_v(20, 20), _v(22, 20), _v(20, 22))], 8, 8)
        self.assertEqual(result.fault, FAULT_NONE)
        self.assertEqual(result.frag_count, 0)


if __name__ == "__main__":
    unittest.main()
