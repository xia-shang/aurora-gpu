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
* bounding box is ``floor(sx), floor(sy)`` clamped to the viewport and
  intersected with the optional scissor rectangle
  (signed ``x``/``y`` offset, non-negative width/height);
* a pixel is covered when all three edge values are inside under the Vulkan
  top-left rule, evaluated in the canonical positive-area direction; both
  windings produce the same coverage and a shared edge is owned exactly once;
* the scan visits 2x2 quads and defines an explicit partial-quad mask: bits
  outside the clamped bounding box are cleared, so edge quads cover exactly
  the same pixels as a per-pixel row-major scan (which remains the emission
  order);
* fragments carry ``x, y, depth, tri, color, invw``; depth is the RTL-
  interpolated 24-bit viewport depth, ``invw`` is v0 in legacy mode and the
  perspective-correct interpolated 1/w in ``interpolate`` mode, and words 8..11
  are four Q8.24 attributes, computed with area-scaled barycentrics exactly as
  the RTL does.  ``interpolate2`` adds a second block in words 12..15, and
  G6.2e ``interpolate3``/``interpolate4`` add blocks 2/3 in a final 64-byte
  extension line (bytes 0..15 block 2, bytes 16..31 block 3, zero padding;
  256-byte triangle records, centroid on all four blocks);
  ``varying_modes`` selects 0 = perspective, 2 = noperspective per slot;
  ``derivatives`` adds the 64-byte derivative line for blocks 0/1 as forward
  differences of the unqualified interpolation plane to the
  helper-extrapolated ``(x+1, y)`` and ``(x, y+1)`` anchors (pixel centre, or
  selected sample under sample shading); centroid uses the G6.5i averaged
  covered-sample position;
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


def _s128(value: int) -> int:
    value &= (1 << 128) - 1
    return value - (1 << 128) if value & (1 << 127) else value


def _trunc_div(a: int, b: int) -> int:
    """Chisel SInt '/' truncates toward zero (Python // floors)."""
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def _sat_u32(value: int) -> int:
    return max(0, min(_M32, value))


def _sat_s32(value: int) -> int:
    return max(-(1 << 31), min((1 << 31) - 1, value))


def _sat_u24(value: int) -> int:
    return max(0, min(0xFFFFFF, value))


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
    # G6.2 interpolation mode: per-vertex Q8.24 varying components.
    attrs: tuple[int, int, int, int] = (0, 0, 0, 0)
    # Extended layout: a second four-component Q8.24 varying block.
    attrs2: tuple[int, int, int, int] = (0, 0, 0, 0)
    # G6.2e 256-byte layout: third and fourth blocks.
    attrs3: tuple[int, int, int, int] = (0, 0, 0, 0)
    attrs4: tuple[int, int, int, int] = (0, 0, 0, 0)


def vertex_from_record(record: bytes, interpolate: bool = False) -> Vertex:
    """Decode one 32-byte vertex record (little-endian u32 words).

    With ``interpolate`` the words 4..7 are Q8.24 attributes (the G6.2
    triangle-record layout) instead of the legacy flat payload/primitive id.
    """
    if len(record) < VERT_STRIDE:
        raise ValueError("vertex record must be at least 32 bytes")
    sx, sy, depth, invw, w4, w5, w6, w7 = struct.unpack_from("<8I", record)
    if interpolate:
        return Vertex(_s32(sx), _s32(sy), depth, invw, 0,
                      (_s32(w4), _s32(w5), _s32(w6), _s32(w7)))
    return Vertex(_s32(sx), _s32(sy), depth, invw, w4)


def load_triangles(buffer: bytes, base: int = 0, count: int = 1,
                   interpolate: bool = False) -> list[tuple[Vertex, Vertex, Vertex]]:
    """Decode ``count`` triangles from a packed vertex buffer."""
    triangles = []
    for tri in range(count):
        off = base + tri * TRI_STRIDE
        triangles.append((
            vertex_from_record(buffer[off:off + VERT_STRIDE], interpolate),
            vertex_from_record(buffer[off + VERT_STRIDE:off + 2 * VERT_STRIDE],
                               interpolate),
            vertex_from_record(buffer[off + 2 * VERT_STRIDE:off + 3 * VERT_STRIDE],
                               interpolate),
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
    v0: Vertex,
    v1: Vertex,
    v2: Vertex,
    width: int,
    height: int,
    scissor: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int] | None:
    """Clamped bounding box, or None when it does not intersect the viewport.

    ``scissor`` is ``(x, y, width, height)`` in framebuffer coordinates: the
    offset may be negative and the extent may be zero, matching VkRect2D after
    the explicit Vulkan extent validation. The rectangle is intersected with
    the viewport.
    """
    if not (0 < width <= MAX_DIM and 0 < height <= MAX_DIM):
        raise ValueError("viewport dimensions must be in 1..4096")
    xs = (v0.sx >> 16, v1.sx >> 16, v2.sx >> 16)
    ys = (v0.sy >> 16, v1.sy >> 16, v2.sy >> 16)
    min_x = max(min(xs), 0)
    max_x = min(max(xs), width - 1)
    min_y = max(min(ys), 0)
    max_y = min(max(ys), height - 1)
    if scissor is not None:
        sx, sy, sw, sh = scissor
        if sw <= 0 or sh <= 0:
            return None
        min_x = max(min_x, max(sx, 0))
        max_x = min(max_x, min(sx + sw - 1, width - 1))
        min_y = max(min_y, max(sy, 0))
        max_y = min(max_y, min(sy + sh - 1, height - 1))
    if min_x > max_x or min_y > max_y:
        return None
    return min_x, max_x, min_y, max_y


def edge_values(v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int,
                ox: int = 0x8000, oy: int = 0x8000) -> tuple[int, int, int]:
    px, py = (x << 16) + ox, (y << 16) + oy
    return (
        edge(v0.sx, v0.sy, v1.sx, v1.sy, px, py),
        edge(v1.sx, v1.sy, v2.sx, v2.sy, px, py),
        edge(v2.sx, v2.sy, v0.sx, v0.sy, px, py),
    )


# G6.5 fixed sample positions in Q16.16, matching the RTL rasterizer.
SAMPLE_OFFSETS4 = (
    (0x6000, 0x2000), (0xE000, 0x6000),
    (0x2000, 0xA000), (0xA000, 0xE000),
)
SAMPLE_OFFSETS8 = (
    (0x9000, 0x5000), (0x7000, 0xB000),
    (0xD000, 0x9000), (0x5000, 0x3000),
    (0x3000, 0xD000), (0x1000, 0x7000),
    (0xB000, 0xF000), (0xF000, 0x1000),
)


def averaged_centroid_offset(samples: int, coverage: int) -> tuple[int, int]:
    """G6.5i averaged centroid offset in Q16.16 (round nearest, ties up)."""
    offsets = SAMPLE_OFFSETS8 if samples == 8 else SAMPLE_OFFSETS4
    sx = sy = count = 0
    for s in range(samples):
        if (coverage >> s) & 1:
            sx += offsets[s][0]
            sy += offsets[s][1]
            count += 1
    if count == 0:
        return 0x8000, 0x8000
    return (sx + count // 2) // count, (sy + count // 2) // count


def select_lowest(mask: int, n: int, samples: int) -> int:
    sel = 0
    picked = 0
    for s in range(samples):
        if (mask >> s) & 1 and picked < n:
            sel |= 1 << s
            picked += 1
    return sel


def lowest_bit(mask: int, samples: int) -> int:
    for s in range(samples):
        if (mask >> s) & 1:
            return s
    return 0


def top_left(ax: int, ay: int, bx: int, by: int) -> bool:
    """Vulkan top-left rule for a canonical positive-area (clockwise) edge.

    The screen coordinate system is x right / y down as in the RTL. A
    horizontal edge that advances to the right is a top edge; an edge that
    advances upward (``by < ay``) is a left edge.
    """
    dx = _s64(bx - ax)
    dy = _s64(by - ay)
    return (dy == 0 and dx > 0) or dy < 0


def edge_inside(e: int, ax: int, ay: int, bx: int, by: int) -> bool:
    return e > 0 or (e == 0 and top_left(ax, ay, bx, by))


def covered_at(v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int,
               ox: int = 0x8000, oy: int = 0x8000) -> bool:
    e0, e1, e2 = edge_values(v0, v1, v2, x, y, ox, oy)
    positive = (
        edge_inside(e0, v0.sx, v0.sy, v1.sx, v1.sy)
        and edge_inside(e1, v1.sx, v1.sy, v2.sx, v2.sy)
        and edge_inside(e2, v2.sx, v2.sy, v0.sx, v0.sy)
    )
    if positive:
        return True
    negative = (
        edge_inside(-e0, v1.sx, v1.sy, v0.sx, v0.sy)
        and edge_inside(-e1, v2.sx, v2.sy, v1.sx, v1.sy)
        and edge_inside(-e2, v0.sx, v0.sy, v2.sx, v2.sy)
    )
    return negative


def covered(v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int) -> bool:
    return covered_at(v0, v1, v2, x, y)


def sample_mask(v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int,
                samples: int) -> int:
    if samples == 1:
        return 1 if covered(v0, v1, v2, x, y) else 0
    offsets = SAMPLE_OFFSETS8 if samples == 8 else SAMPLE_OFFSETS4
    mask = 0
    for s in range(samples):
        if covered_at(v0, v1, v2, x, y, offsets[s][0], offsets[s][1]):
            mask |= 1 << s
    return mask


# ---------------------------------------------------------------------------
# Points and lines (G6.11)
# ---------------------------------------------------------------------------


def _clamp_t(value: int) -> int:
    limit = 1 << 33
    return max(-limit, min(limit, value))


def _s_bits(value: int, bits: int) -> int:
    mask = (1 << bits) - 1
    value &= mask
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def _box(min_x: int, max_x: int, min_y: int, max_y: int,
         width: int, height: int,
         scissor: tuple[int, int, int, int] | None) -> (
             tuple[int, int, int, int] | None):
    min_x = max(min_x, 0)
    max_x = min(max_x, width - 1)
    min_y = max(min_y, 0)
    max_y = min(max_y, height - 1)
    if scissor is not None:
        sx, sy, sw, sh = scissor
        if sw <= 0 or sh <= 0:
            return None
        min_x = max(min_x, max(sx, 0))
        max_x = min(max_x, min(sx + sw - 1, width - 1))
        min_y = max(min_y, max(sy, 0))
        max_y = min(max_y, min(sy + sh - 1, height - 1))
    if min_x > max_x or min_y > max_y:
        return None
    return min_x, max_x, min_y, max_y


def point_bbox(v0: Vertex, point_size: int, width: int, height: int,
               scissor: tuple[int, int, int, int] | None = None,
               ) -> tuple[int, int, int, int] | None:
    half = point_size >> 1
    return _box((v0.sx - half) >> 16, (v0.sx + half) >> 16,
                (v0.sy - half) >> 16, (v0.sy + half) >> 16,
                width, height, scissor)


def line_bbox(v0: Vertex, v1: Vertex, width: int, height: int,
              scissor: tuple[int, int, int, int] | None = None,
              line_width: int = 1 << 16,
              ) -> tuple[int, int, int, int] | None:
    if line_width == (1 << 16):
        return _box((min(v0.sx, v1.sx) >> 16) - 1,
                    (max(v0.sx, v1.sx) >> 16) + 1,
                    (min(v0.sy, v1.sy) >> 16) - 1,
                    (max(v0.sy, v1.sy) >> 16) + 1,
                    width, height, scissor)
    half = line_width >> 1
    return _box((min(v0.sx, v1.sx) - half) >> 16,
                (max(v0.sx, v1.sx) + half) >> 16,
                (min(v0.sy, v1.sy) - half) >> 16,
                (max(v0.sy, v1.sy) + half) >> 16,
                width, height, scissor)


def point_covered(v0: Vertex, x: int, y: int, point_size: int) -> bool:
    px, py = pixel_center(x, y)
    half = point_size >> 1
    dx = v0.sx - px
    dy = v0.sy - py
    return (-half < dx <= half) and (-half < dy <= half)


def line_diamond(v0: Vertex, v1: Vertex, x: int, y: int) -> tuple[bool, int]:
    """Vulkan diamond-exit interval test, mirroring Rasterizer.scala.

    Returns (covered, t) where t is the Q32.32 projection of the pixel centre
    onto the segment. A pixel is covered when the segment intersects its
    diamond in a positive-length parameter interval that does not reach the
    final endpoint (the half-open diamond-exit rule).
    """
    px, py = pixel_center(x, y)
    dx = _s64(v1.sx - v0.sx)
    dy = _s64(v1.sy - v0.sy)
    qx = _s64(v0.sx - px)
    qy = _s64(v0.sy - py)
    a = [_s128(dx + dy), _s128(dx - dy), _s128(-dx + dy), _s128(-dx - dy)]
    h = 0x8000
    b = [_s128(h - qx - qy), _s128(h - qx + qy),
         _s128(h + qx - qy), _s128(h + qx + qy)]
    t0, t1 = 0, 1 << 32
    bad = False
    for ai, bi in zip(a, b):
        if ai == 0:
            if bi < 0:
                bad = True
            q = 0
        else:
            q = _clamp_t(_trunc_div(bi << 32, ai))
        if ai < 0:
            t0 = max(t0, q)
        elif ai > 0:
            t1 = min(t1, q)
    v = _s128(dx * dx + dy * dy)
    u = _s128((px - v0.sx) * dx + (py - v0.sy) * dy)
    tq = _clamp_t(_trunc_div(u << 32, v)) if v else 0
    ok = (v > 0 and not bad and t0 < t1 and t0 < (1 << 32)
          and t1 >= 0 and t1 < (1 << 32))
    return ok, tq


def wide_line(v0: Vertex, v1: Vertex, x: int, y: int,
              line_width: int) -> tuple[bool, int]:
    """Fixed-point wide-line rectangle test and projection parameter.

    Mirrors ``wideLineCoveredAt`` in ``Rasterizer.scala``: the segment is the
    butt-capped rectangle of ``line_width`` (Q16.16) centred on A-B. With
    ``d = B - A`` and ``q = P - A`` in signed 128-bit arithmetic:

    * ``L2 = d.d`` > 0,
    * ``0 <= U = q.d < L2`` (longitudinal interval, half-open final cap),
    * ``4*V*V <= L2 * w*w`` where ``V = d x q`` (inclusive lateral edges).

    ``tq`` is the same clamped Q32.32 projection of the pixel centre used by
    the width-1 path (unclamped along the line for interpolation).
    """
    px, py = pixel_center(x, y)
    dx = _s64(v1.sx - v0.sx)
    dy = _s64(v1.sy - v0.sy)
    qx = _s64(px - v0.sx)
    qy = _s64(py - v0.sy)
    l2 = _s128(_s128(dx * dx) + _s128(dy * dy))
    u = _s128(_s128(qx * dx) + _s128(qy * dy))
    v = _s128(_s128(dx * qy) - _s128(dy * qx))
    w = line_width
    w2 = _s128(w * w)
    lhs = _s128(_s128(v * v) << 2)
    rhs = _s128(l2 * w2)
    covered = l2 > 0 and u >= 0 and u < l2 and lhs <= rhs
    tq = 0
    if l2:
        tq = _clamp_t(_trunc_div(_s128(u << 32), l2))
    elif True:
        # Match the width-1 model's fallback when dx == dy == 0.
        tq = 0
    return covered, tq


def _line_values_all(v0: Vertex, v1: Vertex, tq: int, modes) -> tuple[
        int, int, tuple[int, int, int, int], tuple[int, int, int, int],
        tuple[int, int, int, int], tuple[int, int, int, int]]:
    """RTL point/line record values for a line projection ``tq``.

    Weights are normalised to Q16.16 after the parameter multiply, exactly as
    the RTL does; perspective-correct attributes divide by the weight sum,
    noperspective ones are linear in t, and depth is linear in t.
    """
    t35 = _s_bits(tq, 35)
    w0 = _s128((1 << 32) - t35)
    w1 = _s128(t35)
    w0q = _s128(_s128(w0 * v0.invw) >> 32)
    w1q = _s128(_s128(w1 * v1.invw) >> 32)
    s = _s128(w0q + w1q)
    invw = _sat_u32(s)
    depth = _sat_u24(_s128(_trunc_div(
        _s128(w0 * v0.depth + w1 * v1.depth), 1 << 32)))

    def slot(a0, a1, mode: int):
        out = []
        for k in range(4):
            if mode == 2:
                num = _s128(w0 * a0[k] + w1 * a1[k])
                q = _trunc_div(num, 1 << 32)
            else:
                num = _s128(w0q * a0[k] + w1q * a1[k])
                q = _trunc_div(num, s) if s else 0
            out.append(_sat_s32(q))
        return tuple(out)

    def mode_at(i: int) -> int:
        return modes[i] if i < len(modes) else 0

    return (depth, invw, slot(v0.attrs, v1.attrs, mode_at(0)),
            slot(v0.attrs2, v1.attrs2, mode_at(1)),
            slot(v0.attrs3, v1.attrs3, mode_at(2)),
            slot(v0.attrs4, v1.attrs4, mode_at(3)))


def _line_values(v0: Vertex, v1: Vertex, tq: int,
                 modes: tuple[int, int] = (0, 0)) -> tuple[
                     int, int, tuple[int, int, int, int],
                     tuple[int, int, int, int]]:
    return _line_values_all(v0, v1, tq, modes)[:4]


def quad_mask(
    v0: Vertex,
    v1: Vertex,
    v2: Vertex,
    qx: int,
    qy: int,
    width: int,
    height: int,
    scissor: tuple[int, int, int, int] | None = None,
) -> int:
    """Coverage bits of the 2x2 quad at even origin ``(qx, qy)``.

    Bit 0 is ``(qx, qy)``, bit 1 ``(qx+1, qy)``, bit 2 ``(qx, qy+1)`` and
    bit 3 ``(qx+1, qy+1)``. A bit is set only when the pixel is inside the
    clamped bounding box (the partial-quad mask) *and* covered by the
    top-left rule. This is the per-quad mask the RTL scan evaluates.
    """
    box = triangle_bbox(v0, v1, v2, width, height, scissor)
    if box is None:
        return 0
    min_x, max_x, min_y, max_y = box
    mask = 0
    for bit, (x, y) in enumerate(((qx, qy), (qx + 1, qy),
                                  (qx, qy + 1), (qx + 1, qy + 1))):
        if min_x <= x <= max_x and min_y <= y <= max_y and covered(
                v0, v1, v2, x, y):
            mask |= 1 << bit
    return mask


def _interpolate_all(v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int,
                     modes=(0, 0), ox: int = 0x8000, oy: int = 0x8000
                     ) -> tuple[int, int, tuple[int, int, int, int],
                                tuple[int, int, int, int],
                                tuple[int, int, int, int],
                                tuple[int, int, int, int]]:
    """RTL depth, 1/w and both varying slots at an anchor offset.

    Barycentric weights stay scaled by the signed area, exactly like the
    hardware: E_i are canonicalised to the positive-area direction, then
    ``S = E1*iw0 + E2*iw1 + E0*iw2`` and ``N_k`` use the same weights;
    ``N_k/S`` is the perspective-correct attribute and ``S/area`` is 1/w.
    Viewport depth is affine in screen space, so it uses the plain
    area-scaled weights ``E1*d0 + E2*d1 + E0*d2``.  All arithmetic is
    128-bit two's-complement with truncating division.  ``ox``/``oy`` are
    Q16.16 offsets from the pixel origin (0x8000,0x8000 = pixel centre).
    """
    e0, e1, e2 = edge_values(v0, v1, v2, x, y, ox, oy)
    # The orientation is the sign of the triangle's signed area, which is
    # constant at every point; this also canonicalises helper pixels outside
    # the triangle, where the coverage-based test does not apply.
    area2 = e0 + e1 + e2
    sign = 1 if area2 > 0 else -1
    E0, E1, E2 = _s64(sign * e0), _s64(sign * e1), _s64(sign * e2)
    area = _s128(E0 + E1 + E2)
    iw = [v0.invw, v1.invw, v2.invw]
    S = _s128(E1 * iw[0] + E2 * iw[1] + E0 * iw[2])
    invw = _sat_u32(_trunc_div(S, area)) if area else 0
    depth_num = _s128(E1 * v0.depth + E2 * v1.depth + E0 * v2.depth)
    depth = max(0, min(0xFFFFFF, _trunc_div(depth_num, area))) if area else 0

    def slot(a0, a1, a2, mode: int):
        out = []
        for k in range(4):
            if mode == 2:
                num = _s128(E1 * a0[k] + E2 * a1[k] + E0 * a2[k])
                q = _trunc_div(num, area) if area else 0
            else:
                num = _s128(E1 * iw[0] * a0[k] + E2 * iw[1] * a1[k] +
                            E0 * iw[2] * a2[k])
                q = _trunc_div(num, S) if S else 0
            out.append(_sat_s32(q))
        return tuple(out)

    def mode_at(i: int) -> int:
        return modes[i] if i < len(modes) else 0

    return (depth, invw, slot(v0.attrs, v1.attrs, v2.attrs, mode_at(0)),
            slot(v0.attrs2, v1.attrs2, v2.attrs2, mode_at(1)),
            slot(v0.attrs3, v1.attrs3, v2.attrs3, mode_at(2)),
            slot(v0.attrs4, v1.attrs4, v2.attrs4, mode_at(3)))


def _interpolate(v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int,
                 modes=(0, 0), ox: int = 0x8000, oy: int = 0x8000
                 ) -> tuple[int, int, tuple[int, int, int, int],
                            tuple[int, int, int, int]]:
    return _interpolate_all(v0, v1, v2, x, y, modes, ox, oy)[:4]


def perspective_interpolate(
    v0: Vertex, v1: Vertex, v2: Vertex, x: int, y: int,
    *, noperspective: bool = False,
) -> tuple[int, tuple[int, int, int, int]]:
    """RTL perspective-correct 1/w and first-slot attribute interpolation.

    Kept as a wrapper for the original callers/tests; ``noperspective``
    selects screen-linear weights for the first slot.
    """
    e0, e1, e2 = edge_values(v0, v1, v2, x, y)
    positive = (
        edge_inside(e0, v0.sx, v0.sy, v1.sx, v1.sy)
        and edge_inside(e1, v1.sx, v1.sy, v2.sx, v2.sy)
        and edge_inside(e2, v2.sx, v2.sy, v0.sx, v0.sy)
    )
    sign = 1 if positive else -1
    E0, E1, E2 = _s64(sign * e0), _s64(sign * e1), _s64(sign * e2)
    area = _s128(E0 + E1 + E2)
    iw = [v0.invw, v1.invw, v2.invw]
    S = _s128(E1 * iw[0] + E2 * iw[1] + E0 * iw[2])
    invw = _sat_u32(_trunc_div(S, area)) if area else 0
    attrs = []
    for k in range(4):
        a = (v0.attrs[k], v1.attrs[k], v2.attrs[k])
        if noperspective:
            num = _s128(E1 * a[0] + E2 * a[1] + E0 * a[2])
            q = _trunc_div(num, area) if area else 0
        else:
            num = _s128(E1 * iw[0] * a[0] + E2 * iw[1] * a[1] +
                        E0 * iw[2] * a[2])
            q = _trunc_div(num, S) if S else 0
        attrs.append(_sat_s32(q))
    return invw, tuple(attrs)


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
    # G6.2 interpolation mode: RTL-interpolated 1/w and attribute vectors.
    interp_invw: int | None = None
    attrs: tuple[int, int, int, int] | None = None
    attrs2: tuple[int, int, int, int] | None = None
    # G6.2d: ddx/ddy of both blocks (forward difference to (x+1, y) and
    # (x, y+1), Q8.24, helper-extrapolated outside the triangle).
    deriv0: tuple[int, int, int, int] | None = None
    deriv0y: tuple[int, int, int, int] | None = None
    deriv1: tuple[int, int, int, int] | None = None
    deriv1y: tuple[int, int, int, int] | None = None
    # G6.5/G6.5i MSAA side record fields.
    coverage: int | None = None
    sample_depths: tuple[int, ...] | None = None
    sample_id: int | None = None
    full_coverage: int | None = None
    # G6.2e extension line fields for blocks 2/3 (None = extension absent).
    attrs3: tuple[int, int, int, int] | None = None
    attrs4: tuple[int, int, int, int] | None = None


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
    scissor: tuple[int, int, int, int] | None = None,
    interpolate: bool = False,
    interpolate2: bool = False,
    interpolate3: bool = False,
    interpolate4: bool = False,
    varying_modes=(0, 0),
    derivatives: bool = False,
    prim_kind: int = 0,
    point_size: int = 1 << 16,
    line_width: int = 1 << 16,
    samples: int = 1,
    centroid=(0, 0),
    sample_shading: bool = False,
    shaded_samples: int = 0,
    per_triangle_scissors: list[tuple[int, int, int, int] | None] | None = None,
) -> RasterResult:
    """Reference fragment scan. Fragments are produced in row-major order.

    Depth is always interpolated by the rasterizer (Vulkan viewport depth is
    affine in screen space).  ``interpolate`` additionally carries the
    interpolated 1/w (word 5) and four Q8.24 attributes (words 8..11);
    ``interpolate2`` carries a second four-component block (words 12..15);
    ``interpolate3``/``interpolate4`` add blocks 2/3 in a final 64-byte
    extension line (bytes 0..15 and 16..31 of that line).
    ``varying_modes`` selects 0 = perspective, 2 = noperspective per slot.
    ``derivatives`` appends the derivative line: ddx0/ddy0/ddx1/ddy1, the
    Q8.24 forward differences of the unqualified interpolation plane to
    (x+1, y) and (x, y+1) at the fragment anchor (pixel centre, or the
    selected sample position under sample shading), helper-extrapolated
    outside the triangle.  ``samples`` selects 1/4/8x MSAA with the fixed
    patterns; ``centroid`` flags upgrade blocks 0/1 to the G6.5i averaged
    centroid; ``sample_shading``/``shaded_samples`` select the per-sample
    record rows.

    ``prim_kind`` 1 or 2 selects point/line rasterization: each input triple
    is one point (vertex 0) or one line (vertices 0/1, vertex 2 is the
    duplicated endpoint). Point size is 16.16 with a 1/16-pixel granularity.
    """
    if width <= 0 or width > MAX_DIM or height <= 0 or height > MAX_DIM:
        return RasterResult([], FAULT_BAD_CONFIG)
    if prim_kind not in (0, 1, 2):
        return RasterResult([], FAULT_BAD_CONFIG)
    if samples not in (1, 4, 8):
        return RasterResult([], FAULT_BAD_CONFIG)
    if prim_kind != 0 and (derivatives or samples != 1):
        return RasterResult([], FAULT_BAD_CONFIG)
    if sample_shading and samples not in (4, 8):
        return RasterResult([], FAULT_BAD_CONFIG)
    if shaded_samples != 0 and not sample_shading:
        return RasterResult([], FAULT_BAD_CONFIG)
    if sample_shading and shaded_samples > samples:
        return RasterResult([], FAULT_BAD_CONFIG)
    if interpolate2 and not interpolate:
        return RasterResult([], FAULT_BAD_CONFIG)
    if interpolate3 and not interpolate2:
        return RasterResult([], FAULT_BAD_CONFIG)
    if interpolate4 and not interpolate3:
        return RasterResult([], FAULT_BAD_CONFIG)
    if len(varying_modes) > 4 or len(centroid) > 4:
        return RasterResult([], FAULT_BAD_CONFIG)
    if derivatives and not interpolate and not interpolate2:
        return RasterResult([], FAULT_BAD_CONFIG)
    if centroid[0] and not interpolate:
        return RasterResult([], FAULT_BAD_CONFIG)
    if centroid[1] and not interpolate2:
        return RasterResult([], FAULT_BAD_CONFIG)
    if (len(centroid) > 2 and centroid[2]) and not interpolate3:
        return RasterResult([], FAULT_BAD_CONFIG)
    if (len(centroid) > 3 and centroid[3]) and not interpolate4:
        return RasterResult([], FAULT_BAD_CONFIG)
    if prim_kind == 1 and (point_size < (1 << 16) or
                           point_size > (64 << 16) or
                           (point_size & 0xFFF) != 0):
        return RasterResult([], FAULT_BAD_CONFIG)
    if prim_kind == 2 and (line_width < (1 << 16) or
                           line_width > (8 << 16) or
                           (line_width & 0xFFF) != 0):
        return RasterResult([], FAULT_BAD_CONFIG)

    def diff(cur, other):
        return tuple(_sat_s32(o - c) for c, o in zip(cur, other))

    def deriv_fields(x: int, y: int, ox: int, oy: int,
                     plane_attrs, plane_attrs2):
        d0 = d0y = d1 = d1y = None
        if derivatives:
            right = _interpolate(v0, v1, v2, x + 1, y, varying_modes, ox, oy)
            below = _interpolate(v0, v1, v2, x, y + 1, varying_modes, ox, oy)
            if interpolate:
                d0 = diff(plane_attrs, right[2])
                d0y = diff(plane_attrs, below[2])
            if interpolate2:
                d1 = diff(plane_attrs2, right[3])
                d1y = diff(plane_attrs2, below[3])
        return d0, d0y, d1, d1y

    fragments: list[Fragment] = []
    for tri_index, (v0, v1, v2) in enumerate(triangles):
        tri_scissor = scissor
        if per_triangle_scissors is not None:
            if tri_index >= len(per_triangle_scissors):
                return RasterResult([], FAULT_BAD_CONFIG)
            tri_scissor = per_triangle_scissors[tri_index]
        if prim_kind == 1:
            box = point_bbox(v0, point_size, width, height, tri_scissor)
        elif prim_kind == 2:
            box = line_bbox(v0, v1, width, height, tri_scissor,
                            line_width=line_width)
        else:
            box = triangle_bbox(v0, v1, v2, width, height, tri_scissor)
        if box is None:
            continue
        min_x, max_x, min_y, max_y = box
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                if prim_kind == 1:
                    if not point_covered(v0, x, y, point_size):
                        continue
                    depth = v0.depth
                    invw = v0.invw
                    attrs = v0.attrs if interpolate else None
                    attrs2 = v0.attrs2 if interpolate2 else None
                    attrs3 = v0.attrs3 if interpolate3 else None
                    attrs4 = v0.attrs4 if interpolate4 else None
                    interp_invw = v0.invw
                    if len(fragments) >= max_fragments:
                        return RasterResult(fragments, FAULT_OVERFLOW)
                    fragments.append(
                        Fragment(x, y, depth, tri_index, v0.color, v0.invw,
                                 interp_invw, attrs, attrs2,
                                 attrs3=attrs3, attrs4=attrs4))
                    continue
                if prim_kind == 2:
                    if line_width == (1 << 16):
                        ok, tq = line_diamond(v0, v1, x, y)
                    else:
                        ok, tq = wide_line(v0, v1, x, y, line_width)
                    if not ok:
                        continue
                    (depth, interp_invw, attrs, attrs2,
                     attrs3, attrs4) = _line_values_all(
                        v0, v1, tq, varying_modes)
                    invw = v0.invw
                    if len(fragments) >= max_fragments:
                        return RasterResult(fragments, FAULT_OVERFLOW)
                    if not interpolate:
                        attrs = None
                    if not interpolate2:
                        attrs2 = None
                    attrs3 = attrs3 if interpolate3 else None
                    attrs4 = attrs4 if interpolate4 else None
                    fragments.append(
                        Fragment(x, y, depth, tri_index, v0.color, invw,
                                 interp_invw, attrs, attrs2,
                                 attrs3=attrs3, attrs4=attrs4))
                    continue

                cov = sample_mask(v0, v1, v2, x, y, samples)
                if cov == 0:
                    continue

                if sample_shading:
                    n_shade = (samples if shaded_samples == 0 or
                               shaded_samples >= samples else shaded_samples)
                    sel = select_lowest(cov, n_shade, samples)
                    first = lowest_bit(sel, samples)
                    unshaded = cov & ~sel
                    sample_depths = []
                    for s in range(8):
                        if samples == 4 and s >= 4:
                            off = (0, 0)
                        else:
                            off = (SAMPLE_OFFSETS8 if samples == 8
                                   else SAMPLE_OFFSETS4)[s]
                        sd, _, _, _ = _interpolate(
                            v0, v1, v2, x, y, varying_modes,
                            off[0], off[1])
                        sample_depths.append(sd)
                    for s in range(samples):
                        if (unshaded >> s) & 1:
                            sample_depths[s] = sample_depths[first]
                    sample_depths_t = tuple(sample_depths)
                    for s in range(samples):
                        if ((sel >> s) & 1) == 0:
                            continue
                        off = (SAMPLE_OFFSETS8 if samples == 8
                               else SAMPLE_OFFSETS4)[s]
                        (depth, invw, plane_attrs, plane_attrs2,
                         plane_attrs3, plane_attrs4) = _interpolate_all(
                            v0, v1, v2, x, y, varying_modes, off[0], off[1])
                        # Sample shading overrides centroid with the selected
                        # sample position.
                        attrs = plane_attrs if interpolate else None
                        attrs2 = plane_attrs2 if interpolate2 else None
                        attrs3 = plane_attrs3 if interpolate3 else None
                        attrs4 = plane_attrs4 if interpolate4 else None
                        d0, d0y, d1, d1y = deriv_fields(
                            x, y, off[0], off[1], plane_attrs, plane_attrs2)
                        if len(fragments) >= max_fragments:
                            return RasterResult(fragments, FAULT_OVERFLOW)
                        cov_write = (1 << s) | (unshaded if s == first else 0)
                        fragments.append(
                            Fragment(x, y, depth, tri_index, v0.color,
                                     v0.invw, invw if interpolate else None,
                                     attrs, attrs2, d0, d0y, d1, d1y,
                                     cov_write, sample_depths_t, s, cov,
                                     attrs3=attrs3, attrs4=attrs4))
                    continue

                # Non-sample-shaded (one fragment per covered pixel).  The
                # anchor is the pixel centre; centroid blocks switch to the
                # averaged covered-sample centroid.
                (depth, invw, plane_attrs, plane_attrs2,
                 plane_attrs3, plane_attrs4) = _interpolate_all(
                    v0, v1, v2, x, y, varying_modes)
                attrs = plane_attrs
                attrs2 = plane_attrs2
                attrs3 = plane_attrs3
                attrs4 = plane_attrs4
                def cent_at(i: int) -> int:
                    return centroid[i] if i < len(centroid) else 0
                any_centroid = any(cent_at(i) for i in range(4))
                if samples != 1 and any_centroid:
                    cox, coy = averaged_centroid_offset(samples, cov)
                    (_, _, c_attrs, c_attrs2,
                     c_attrs3, c_attrs4) = _interpolate_all(
                        v0, v1, v2, x, y, varying_modes, cox, coy)
                    if cent_at(0):
                        attrs = c_attrs
                    if cent_at(1):
                        attrs2 = c_attrs2
                    if cent_at(2):
                        attrs3 = c_attrs3
                    if cent_at(3):
                        attrs4 = c_attrs4
                d0, d0y, d1, d1y = deriv_fields(
                    x, y, 0x8000, 0x8000, plane_attrs, plane_attrs2)
                if len(fragments) >= max_fragments:
                    return RasterResult(fragments, FAULT_OVERFLOW)
                if not interpolate:
                    attrs = None
                if not interpolate2:
                    attrs2 = None
                if not interpolate3:
                    attrs3 = None
                if not interpolate4:
                    attrs4 = None
                if samples == 1:
                    fragments.append(
                        Fragment(x, y, depth, tri_index, v0.color, v0.invw,
                                 invw if interpolate else None, attrs,
                                 attrs2, d0, d0y, d1, d1y,
                                 attrs3=attrs3, attrs4=attrs4))
                else:
                    sample_depths = []
                    for s in range(8):
                        if samples == 4 and s >= 4:
                            off = (0, 0)
                        else:
                            off = (SAMPLE_OFFSETS8 if samples == 8
                                   else SAMPLE_OFFSETS4)[s]
                        sd, _, _, _ = _interpolate(
                            v0, v1, v2, x, y, varying_modes,
                            off[0], off[1])
                        sample_depths.append(sd)
                    fragments.append(
                        Fragment(x, y, depth, tri_index, v0.color, v0.invw,
                                 invw if interpolate else None, attrs,
                                 attrs2, d0, d0y, d1, d1y, cov,
                                 tuple(sample_depths), 0, 0,
                                 attrs3=attrs3, attrs4=attrs4))
    return RasterResult(fragments, FAULT_NONE)


def fragment_words(fragment: Fragment) -> list[int]:
    """16 little-endian u32 words of the 64-byte fragment record."""
    words = [
        fragment.x,
        fragment.y,
        fragment.depth,
        fragment.tri,
        fragment.color,
        fragment.invw if fragment.interp_invw is None else fragment.interp_invw,
    ]
    if fragment.attrs is None:
        return words + [0] * (FRAG_WORDS - len(words))
    attrs2 = fragment.attrs2 if fragment.attrs2 is not None else (0, 0, 0, 0)
    return words + [0, 0] + list(fragment.attrs) + list(attrs2)


def fragment_ext_words(fragment: Fragment) -> list[int] | None:
    """16 u32 words of the G6.2e block2/3 extension line (None if absent)."""
    if fragment.attrs3 is None and fragment.attrs4 is None:
        return None
    a3 = fragment.attrs3 if fragment.attrs3 is not None else (0, 0, 0, 0)
    a4 = fragment.attrs4 if fragment.attrs4 is not None else (0, 0, 0, 0)
    return [int(v) & _M32 for v in a3] + [int(v) & _M32 for v in a4] + \
        [0] * 8


def fragment_derivative_words(fragment: Fragment) -> list[int]:
    """16 u32 words of the G6.2d derivative line (fragment words 16..31)."""
    zero = (0, 0, 0, 0)
    words: list[int] = []
    for block in (fragment.deriv0 or zero, fragment.deriv0y or zero,
                  fragment.deriv1 or zero, fragment.deriv1y or zero):
        words.extend(int(v) & _M32 for v in block)
    return words


def fragment_msaa_words(fragment: Fragment, samples: int) -> list[int]:
    """16 u32 words of the G6.5 MSAA side line (line 1 of a 128-byte record)."""
    depths = fragment.sample_depths or (0,) * 8
    words: list[int] = [(fragment.coverage or 0) & _M32]
    for s in range(8):
        if s < 4 or samples == 8:
            words.append(int(depths[s]) & _M32)
        else:
            words.append(0)
    per_sample = fragment.sample_id is not None and fragment.full_coverage
    words.append((fragment.sample_id or 0) & _M32 if per_sample else 0)
    words.append((fragment.full_coverage or 0) & _M32 if per_sample else 0)
    words.extend([0] * 5)
    return words


def fragment_record(fragment: Fragment) -> bytes:
    return b"".join(w.to_bytes(4, "little") for w in fragment_words(fragment))


def count_word(frag_count: int) -> bytes:
    """Little-endian u32 written to ``countAddr`` with strb 0xF."""
    return (frag_count & _M32).to_bytes(4, "little")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _v(x: float, y: float, *, depth: int = 0, invw: int = 0, color: int = 0,
       attrs: tuple[int, int, int, int] | None = None,
       attrs2: tuple[int, int, int, int] | None = None,
       attrs3: tuple[int, int, int, int] | None = None,
       attrs4: tuple[int, int, int, int] | None = None) -> Vertex:
    return Vertex(fixed(x), fixed(y), depth, invw, color,
                  attrs if attrs is not None else (0, 0, 0, 0),
                  attrs2 if attrs2 is not None else (0, 0, 0, 0),
                  attrs3 if attrs3 is not None else (0, 0, 0, 0),
                  attrs4 if attrs4 is not None else (0, 0, 0, 0))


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
        v0, v1, v2 = _v(0, 0), _v(3, 0), _v(0, 3)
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

    def test_top_left_edge_excludes_non_owner(self) -> None:
        # The hypotenuse x + y = 1 passes exactly through pixel (0, 0)'s
        # centre (0.5, 0.5). It is a bottom/right edge of this triangle, so
        # the top-left rule leaves it to the triangle on the other side.
        result = rasterize([(_v(0, 0), _v(1, 0), _v(0, 1))], 8, 8)
        self.assertEqual(_pixels(result), [])

    def test_top_left_edge_owner_and_complement(self) -> None:
        # The quad [0,4)x[0,4) split along y = x: the lower-right triangle
        # owns the diagonal centres, the upper-left triangle excludes them.
        owner = (_v(0, 0), _v(4, 0), _v(4, 4))
        result = rasterize([owner], 8, 8)
        for p in ((0, 0), (1, 1), (2, 2), (3, 3)):
            self.assertIn(p, _pixels(result))
        other = rasterize([(_v(0, 0), _v(4, 4), _v(0, 4))], 8, 8)
        for p in ((0, 0), (1, 1), (2, 2), (3, 3)):
            self.assertNotIn(p, _pixels(other))

    def test_degenerate_triangle_covers_nothing(self) -> None:
        # Zero-area triangles have no top/left-directed boundary at a sample,
        # so they produce no fragments (Vulkan does not rasterize them).
        result = rasterize([(_v(1, 1), _v(1, 1), _v(1, 1))], 4, 4)
        self.assertEqual(_pixels(result), [])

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


class TestQuads(unittest.TestCase):
    """The 2x2 quad scan, including partial quads at box and viewport edges."""

    def test_full_and_partial_quad_masks(self) -> None:
        tri = (_v(0, 0), _v(4, 0), _v(0, 4))
        # Interior quad, then the quad cut by the hypotenuse x + y = 4
        # (pixel centres exactly on it are not top-left owned).
        self.assertEqual(quad_mask(*tri, 0, 0, 8, 8), 0b1111)
        self.assertEqual(quad_mask(*tri, 2, 0, 8, 8), 0b0001)
        self.assertEqual(quad_mask(*tri, 0, 2, 8, 8), 0b0001)
        self.assertEqual(quad_mask(*tri, 2, 2, 8, 8), 0b0000)

    def test_partial_quad_on_bbox_edges(self) -> None:
        # The bounding box is (1..3, 1..3), so quad (0,0) retains only its
        # lower-right pixel even though the other three are covered.
        tri = (_v(1, 1), _v(3, 1), _v(1, 3))
        self.assertEqual(quad_mask(*tri, 0, 0, 8, 8), 0b1000)
        # A one-pixel bounding box (1..1 x 1..1) has a single-bit mask.
        tri1 = (_v(1.1, 1.1), _v(1.95, 1.1), _v(1.1, 1.95))
        self.assertEqual(quad_mask(*tri1, 0, 0, 8, 8), 0b1000)

    def test_viewport_and_scissor_partial_quads(self) -> None:
        tri = (_v(-8, -8), _v(24, -8), _v(-8, 24))
        self.assertEqual(quad_mask(*tri, 0, 0, 8, 8), 0b1111)
        # The scissor [1,3)x[1,3) retains one pixel in each overlapping quad.
        self.assertEqual(quad_mask(*tri, 0, 0, 8, 8, (1, 1, 2, 2)), 0b1000)
        self.assertEqual(quad_mask(*tri, 2, 0, 8, 8, (1, 1, 2, 2)), 0b0100)
        self.assertEqual(quad_mask(*tri, 2, 2, 8, 8, (1, 1, 2, 2)), 0b0001)
        self.assertEqual(quad_mask(*tri, 4, 4, 8, 8, (1, 1, 2, 2)), 0)
        # An empty scissor masks every bit.
        self.assertEqual(quad_mask(*tri, 0, 0, 8, 8, (0, 0, 0, 0)), 0)

    def test_random_quad_masks_match_pixel_scan(self) -> None:
        rng = random.Random(0x0AD)
        for _ in range(80):
            x0 = rng.uniform(-4, 10)
            y0 = rng.uniform(-4, 10)
            x1 = rng.uniform(-4, 14)
            y1 = rng.uniform(-4, 14)
            x2 = rng.uniform(-4, 14)
            y2 = rng.uniform(-4, 14)
            tri = (_v(x0, y0), _v(x1, y1), _v(x2, y2))
            scissor = None
            if rng.random() < 0.5:
                scissor = (rng.randrange(-4, 12), rng.randrange(-4, 12),
                           rng.randrange(0, 12), rng.randrange(0, 12))
            pixels = set(_pixels(rasterize([tri], 16, 16, scissor=scissor)))
            from_masks = set()
            for qy in range(0, 16, 2):
                for qx in range(0, 16, 2):
                    m = quad_mask(*tri, qx, qy, 16, 16, scissor)
                    for bit, (x, y) in enumerate(((qx, qy), (qx + 1, qy),
                                                  (qx, qy + 1),
                                                  (qx + 1, qy + 1))):
                        if m & (1 << bit):
                            from_masks.add((x, y))
            with self.subTest(tri=tri, scissor=scissor):
                self.assertEqual(from_masks, pixels)

    def test_quad_mask_top_left_ownership(self) -> None:
        owner = (_v(0, 0), _v(4, 0), _v(4, 4))
        other = (_v(0, 0), _v(4, 4), _v(0, 4))
        for qy in range(0, 4, 2):
            for qx in range(0, 4, 2):
                a = quad_mask(*owner, qx, qy, 8, 8)
                b = quad_mask(*other, qx, qy, 8, 8)
                self.assertEqual(a & b, 0)
                # pixels on the diagonal (x == y) belong to `owner`
                for bit, (x, y) in enumerate(((qx, qy), (qx + 1, qy),
                                              (qx, qy + 1),
                                              (qx + 1, qy + 1))):
                    if x == y:
                        self.assertTrue(a & (1 << bit))
                        self.assertFalse(b & (1 << bit))


class TestPerspectiveInterpolation(unittest.TestCase):
    """G6.2 RTL interpolation: 1/w and per-vertex Q8.24 attributes."""

    V0 = _v(0, 0, invw=0x10000, attrs=(0, 0x1000000, 0, 0))
    V1 = _v(8, 0, invw=0x08000, attrs=(0x1000000, 0, 0, 0))
    V2 = _v(0, 8, invw=0x04000, attrs=(0, 0, 0x800000, 0x1000000))

    def test_record_words(self) -> None:
        result = rasterize([(self.V0, self.V1, self.V2)], 8, 8,
                           interpolate=True)
        self.assertGreater(result.frag_count, 0)
        f = result.fragments[0]
        words = fragment_words(f)
        self.assertEqual(len(words), 16)
        self.assertEqual(words[5], f.interp_invw)
        self.assertEqual(words[8:12], list(f.attrs))
        self.assertEqual(words[12:], [0, 0, 0, 0])

    def test_perspective_differs_from_screen_linear(self) -> None:
        x, y = 1, 1
        e0, e1, e2 = edge_values(self.V0, self.V1, self.V2, x, y)
        # Positive-area triangle, so lambda0 = E1/area, lambda1 = E2/area,
        # lambda2 = E0/area.
        area2 = e0 + e1 + e2
        lam0, lam1, lam2 = e1 / area2, e2 / area2, e0 / area2
        screen = lam0 * 1.0 + lam1 * 0.0 + lam2 * 0.0
        _, attrs = perspective_interpolate(self.V0, self.V1, self.V2, x, y)
        got = attrs[0] / 16777216.0
        self.assertGreater(abs(got - screen), 0.01,
                           "the perspective-correct value must differ "
                           "measurably from screen-linear interpolation")

    def test_random_corpus_matches_float_formula(self) -> None:
        rng = random.Random(0x6_2B)
        for _ in range(60):
            verts = []
            invws = []
            attrs = []
            for _k in range(3):
                verts.append(_v(rng.uniform(-4, 12), rng.uniform(-4, 12)))
                invws.append(rng.randrange(0x1000, 0x40000))
                attrs.append(tuple(rng.randrange(0, 0x1000000) for _ in range(4)))
            v = [Vertex(a.sx, a.sy, 0, iw, 0, at)
                 for a, iw, at in zip(verts, invws, attrs)]
            tri = (v[0], v[1], v[2])
            result = rasterize([tri], 16, 16, interpolate=True)
            for frag in result.fragments:
                iwq, aq = perspective_interpolate(*tri, frag.x, frag.y)
                self.assertEqual(frag.interp_invw, iwq)
                self.assertEqual(frag.attrs, aq)
                e0, e1, e2 = edge_values(*tri, frag.x, frag.y)
                # The model canonicalises by the winding, which is the sign
                # of the signed area.
                sign = 1.0 if (e0 + e1 + e2) > 0 else -1.0
                E = [sign * e for e in (e0, e1, e2)]
                area2 = E[0] + E[1] + E[2]
                lam = [E[1] / area2, E[2] / area2, E[0] / area2]
                den = sum(lam[i] * invws[i] / 65536.0 for i in range(3))
                self.assertAlmostEqual(iwq / 65536.0, den, places=3)
                for k in range(4):
                    num = sum(lam[i] * invws[i] / 65536.0 *
                              attrs[i][k] / 16777216.0 for i in range(3))
                    want = num / den * 16777216.0
                    self.assertLessEqual(abs(aq[k] - want), 2.0)

    def test_interpolation_does_not_change_coverage(self) -> None:
        tri = (_v(0, 0), _v(5, 1), _v(1, 6))
        plain = rasterize([tri], 8, 8)
        interp = rasterize([tri], 8, 8, interpolate=True)
        self.assertEqual(_pixels(plain), _pixels(interp))

    def test_second_slot_and_depth(self) -> None:
        tri = (_v(0, 0, depth=0x100000, invw=0x10000,
                  attrs=(0, 0, 0, 0), attrs2=(0x1000000, 0, 0, 0)),
               _v(8, 0, depth=0x300000, invw=0x08000,
                  attrs=(0x1000000, 0, 0, 0), attrs2=(0, 0x1000000, 0, 0)),
               _v(0, 8, depth=0x500000, invw=0x04000,
                  attrs=(0, 0x1000000, 0, 0), attrs2=(0, 0, 0x1000000, 0)))
        result = rasterize([tri], 8, 8, interpolate=True, interpolate2=True)
        self.assertGreater(result.frag_count, 0)
        for f in result.fragments:
            words = fragment_words(f)
            self.assertEqual(len(words), 16)
            self.assertIsNotNone(f.attrs2)
            self.assertEqual(words[8:12], list(f.attrs))
            self.assertEqual(words[12:16], list(f.attrs2))
        second = {f.attrs2[0] for f in result.fragments}
        self.assertGreater(len(second), 1,
                           "the second slot must vary across the triangle")

    def test_noperspective_slot_is_screen_linear(self) -> None:
        tri = (_v(0, 0, invw=0x10000, attrs=(0, 0, 0, 0)),
               _v(8, 0, invw=0x08000, attrs=(0x1000000, 0, 0, 0)),
               _v(0, 8, invw=0x04000, attrs=(0, 0x1000000, 0, 0)))
        x, y = 1, 1
        persp = rasterize([tri], 8, 8, interpolate=True,
                          varying_modes=(0, 0)).fragments
        linear = rasterize([tri], 8, 8, interpolate=True,
                           varying_modes=(2, 0)).fragments
        self.assertEqual(len(persp), len(linear))
        for p, l in zip(persp, linear):
            self.assertEqual((p.x, p.y), (l.x, l.y))
            self.assertEqual(p.interp_invw, l.interp_invw)
        # Screen-linear value differs measurably from the perspective one for
        # this strongly foreshortened triangle.
        p = next(f for f in persp if (f.x, f.y) == (x, y))
        l = next(f for f in linear if (f.x, f.y) == (x, y))
        self.assertGreater(abs(p.attrs[0] - l.attrs[0]), 0x10000)
        e0, e1, e2 = edge_values(*tri, x, y)
        sign = 1 if (e0 + e1 + e2) > 0 else -1
        E0, E1, E2 = _s64(sign * e0), _s64(sign * e1), _s64(sign * e2)
        area = _s128(E0 + E1 + E2)
        want = _sat_s32(_trunc_div(_s128(E1 * tri[0].attrs[0] +
                                         E2 * tri[1].attrs[0] +
                                         E0 * tri[2].attrs[0]), area))
        self.assertEqual(l.attrs[0], want)


class TestVary4Interpolation(unittest.TestCase):
    """G6.2e third/fourth Q8.24 varying blocks and extension line."""

    TRI = (
        _v(0, 0, invw=0x10000,
           attrs=(0x100000, 0x200000, 0x300000, 0x400000),
           attrs2=(0x500000, 0x600000, 0x700000, 0x800000),
           attrs3=(0x900000, 0xA00000, 0xB00000, 0xC00000),
           attrs4=(0xD00000, 0xE00000, 0xF00000, 0x100000)),
        _v(8, 0, invw=0x08000,
           attrs=(0x200000, 0x400000, 0x600000, 0x800000),
           attrs2=(0xA00000, 0xC00000, 0xE00000, 0x100000),
           attrs3=(0x120000, 0x140000, 0x160000, 0x180000),
           attrs4=(0x1A0000, 0x1C0000, 0x1E0000, 0x200000)),
        _v(0, 8, invw=0x04000,
           attrs=(0x300000, 0x600000, 0x900000, 0xC00000),
           attrs2=(0xF00000, 0x120000, 0x150000, 0x180000),
           attrs3=(0x1B0000, 0x1E0000, 0x210000, 0x240000),
           attrs4=(0x270000, 0x2A0000, 0x2D0000, 0x300000)),
    )

    def test_three_and_four_blocks_extension_line(self) -> None:
        for interp4 in (False, True):
            res = rasterize([self.TRI], 8, 8, interpolate=True,
                            interpolate2=True, interpolate3=True,
                            interpolate4=interp4,
                            varying_modes=(0, 2, 2, 0),
                            samples=1)
            self.assertEqual(res.fault, FAULT_NONE)
            self.assertGreater(res.frag_count, 0)
            for f in res.fragments:
                words = fragment_words(f)
                self.assertEqual(len(words), 16)
                self.assertEqual(words[8:12], list(f.attrs))
                self.assertEqual(words[12:16], list(f.attrs2))
                self.assertIsNotNone(f.attrs3)
                self.assertEqual(f.attrs4 is not None, interp4)
                ext = fragment_ext_words(f)
                self.assertIsNotNone(ext)
                self.assertEqual(len(ext), 16)
                self.assertEqual(ext[:4], list(f.attrs3))
                self.assertEqual(ext[4:8],
                                 list(f.attrs4) if interp4 else [0, 0, 0, 0])
                self.assertEqual(ext[8:], [0] * 8)
                want = _interpolate_all(*self.TRI, f.x, f.y,
                                        (0, 2, 2, 0))
                self.assertEqual(f.attrs3, want[4])
                if interp4:
                    self.assertEqual(f.attrs4, want[5])

    def test_centroid_and_sample_shading_cover_new_blocks(self) -> None:
        attr = _v(0, 0, invw=0x10000,
                  attrs=(0x100000,) * 4, attrs2=(0x180000,) * 4,
                  attrs3=(0x280000,) * 4, attrs4=(0x300000,) * 4)
        v0 = attr
        v1 = Vertex(4 << 16, 0, 0x800000, 0x08000, 0,
                    (0x180000,) * 4, (0x900000,) * 4,
                    (0x800000,) * 4, (0xF00000,) * 4)
        v2 = Vertex(0, 4 << 16, 0x800000, 0x04000, 0,
                    (0x880000,) * 4, (0x480000,) * 4,
                    (0xD80000,) * 4, (0x700000,) * 4)
        tri = (v0, v1, v2)
        for samples in (4, 8):
            res = rasterize([tri], 8, 8, interpolate=True,
                            interpolate2=True, interpolate3=True,
                            interpolate4=True,
                            varying_modes=(0, 2, 0, 2),
                            centroid=(0, 0, 1, 1), samples=samples,
                            derivatives=True)
            self.assertEqual(res.fault, FAULT_NONE)
            full = (1 << samples) - 1
            partial_diff = 0
            for f in res.fragments:
                self.assertIsNotNone(f.deriv0)
                self.assertIsNotNone(f.deriv1)
                if f.coverage == full:
                    centre = _interpolate_all(*tri, f.x, f.y,
                                              (0, 2, 0, 2))
                    self.assertEqual(f.attrs3, centre[4])
                    self.assertEqual(f.attrs4, centre[5])
                elif f.coverage not in (None, 0):
                    plane = _interpolate_all(*tri, f.x, f.y,
                                             (0, 2, 0, 2))
                    if f.attrs3 != plane[4] or f.attrs4 != plane[5]:
                        partial_diff += 1
            self.assertGreater(partial_diff, 0)
        shaded = rasterize([tri], 8, 8, interpolate=True,
                           interpolate2=True, interpolate3=True,
                           interpolate4=True, varying_modes=(0, 2, 0, 2),
                           centroid=(0, 0, 1, 1), samples=4,
                           sample_shading=True, shaded_samples=1)
        self.assertEqual(shaded.fault, FAULT_NONE)
        for f in shaded.fragments:
            off = SAMPLE_OFFSETS4[f.sample_id]
            want = _interpolate_all(*tri, f.x, f.y, (0, 2, 0, 2),
                                    off[0], off[1])
            self.assertEqual(f.attrs3, want[4])
            self.assertEqual(f.attrs4, want[5])

    def test_missing_block_negative_matrix(self) -> None:
        tri = (self.TRI,)
        for kwargs in (
            dict(interpolate2=True),
            dict(interpolate=True, interpolate3=True),
            dict(interpolate=True, interpolate2=True, interpolate4=True),
            dict(interpolate=True, interpolate2=True, samples=4,
                 centroid=(0, 0, 1, 0)),
            dict(interpolate=True, interpolate2=True, interpolate3=True,
                 samples=4, centroid=(0, 0, 0, 1)),
        ):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(rasterize(tri, 8, 8, **kwargs).fault,
                                 FAULT_BAD_CONFIG)

    def test_line_four_blocks_match_model(self) -> None:
        v0 = _v(2.5, 2.5, depth=0x100000, invw=0x10000,
                attrs=(0x100000,) * 4, attrs2=(0x200000,) * 4,
                attrs3=(0x300000,) * 4, attrs4=(0x400000,) * 4)
        v1 = _v(6.5, 2.5, depth=0x300000, invw=0x08000,
                attrs=(0x500000,) * 4, attrs2=(0x600000,) * 4,
                attrs3=(0x700000,) * 4, attrs4=(0x800000,) * 4)
        res = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2,
                        interpolate=True, interpolate2=True,
                        interpolate3=True, interpolate4=True,
                        varying_modes=(0, 2, 0, 2))
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertGreater(res.frag_count, 0)
        for f in res.fragments:
            _, tq = line_diamond(v0, v1, f.x, f.y)
            want = _line_values_all(v0, v1, tq, (0, 2, 0, 2))
            self.assertEqual(f.attrs3, want[4])
            self.assertEqual(f.attrs4, want[5])


class TestDerivatives(unittest.TestCase):
    """G6.2d forward-difference derivatives for both varying blocks."""

    def test_full_quad_plane_derivatives(self) -> None:
        # A 4x4 right triangle with an exactly linear varying: v1's attribute
        # is 0.25 over four pixels, so ddx/ddy are 0.0625 per pixel in Q8.24.
        step = 0x040000  # 0.25 in Q8.24
        tri = (_v(0, 0, attrs=(0, 0, 0, 0), attrs2=(0, 0, 0, 0)),
               _v(4, 0, attrs=(step, 0, 0, 0), attrs2=(step, 0, 0, 0)),
               _v(0, 4, attrs=(0, step, 0, 0), attrs2=(0, step, 0, 0)))
        result = rasterize([tri], 8, 8, interpolate=True, interpolate2=True,
                           varying_modes=(2, 2), derivatives=True)
        self.assertGreater(result.frag_count, 0)
        want = 0x010000  # step / 4 pixels
        for f in result.fragments:
            self.assertIsNotNone(f.deriv0)
            self.assertEqual(f.deriv0[0], want)
            self.assertEqual(f.deriv0[1], 0)
            self.assertEqual(f.deriv0y[1], want)
            self.assertEqual(f.deriv1[0], want)
            self.assertEqual(f.deriv1y[1], want)
            words = fragment_derivative_words(f)
            self.assertEqual(len(words), 16)
            self.assertEqual(words[0], want & _M32)
            self.assertEqual(words[5], want & _M32)   # ddy0 component 1
            self.assertEqual(words[8], want & _M32)   # ddx1 component 0
            self.assertEqual(words[13], want & _M32)  # ddy1 component 1

    def test_partial_quad_helper_extrapolation(self) -> None:
        # Bounding box is exactly one pixel, so the 2x2 quad has one covered
        # pixel. The right/below neighbours are helper invocations: the
        # plane is extrapolated rather than returning zero.
        tri = (_v(1.1, 1.1, attrs=(0, 0, 0, 0)),
               _v(1.9, 1.2, attrs=(0x800000, 0, 0, 0)),
               _v(1.2, 1.9, attrs=(0, 0x800000, 0, 0)))
        result = rasterize([tri], 8, 8, interpolate=True,
                           varying_modes=(2, 0), derivatives=True)
        self.assertEqual(result.frag_count, 1)
        f = result.fragments[0]
        self.assertEqual((f.x, f.y), (1, 1))
        self.assertIsNotNone(f.deriv0)
        self.assertNotEqual(f.deriv0[0], 0,
                            "helper neighbour must extrapolate the plane")
        self.assertNotEqual(f.deriv0y[1], 0)
        # The difference equals an independent evaluation at (x+1, y)/(x, y+1).
        right = _interpolate(*tri, 2, 1, (2, 0))[2]
        below = _interpolate(*tri, 1, 2, (2, 0))[2]
        self.assertEqual(f.deriv0, tuple(_sat_s32(o - c)
                                         for c, o in zip(f.attrs, right)))
        self.assertEqual(f.deriv0y, tuple(_sat_s32(o - c)
                                          for c, o in zip(f.attrs, below)))

    def test_perspective_derivative_is_neighbour_difference(self) -> None:
        tri = (_v(0, 0, invw=0x10000, attrs=(0, 0x1000000, 0, 0)),
               _v(8, 0, invw=0x08000, attrs=(0x1000000, 0, 0, 0)),
               _v(0, 8, invw=0x04000, attrs=(0, 0, 0x800000, 0)))
        result = rasterize([tri], 8, 8, interpolate=True, derivatives=True)
        self.assertGreater(result.frag_count, 0)
        for f in result.fragments:
            right = _interpolate(*tri, f.x + 1, f.y)[2]
            below = _interpolate(*tri, f.x, f.y + 1)[2]
            self.assertEqual(f.deriv0, tuple(_sat_s32(o - c)
                                             for c, o in zip(f.attrs, right)))
            self.assertEqual(f.deriv0y, tuple(_sat_s32(o - c)
                                              for c, o in zip(f.attrs, below)))

    def test_derivatives_do_not_change_coverage(self) -> None:
        tri = (_v(0, 0), _v(5, 1), _v(1, 6))
        plain = rasterize([tri], 8, 8, interpolate=True)
        deriv = rasterize([tri], 8, 8, interpolate=True, derivatives=True)
        self.assertEqual(_pixels(plain), _pixels(deriv))


class TestMsaACentroidDerivatives(unittest.TestCase):
    """G6.5i averaged centroid and bounded 4x/8x derivative contract."""

    TRI = (
        _v(0, 0, invw=0x10000,
           attrs=(0x300000, 0x500000, 0x700000, 0x900000),
           attrs2=(0x300000, 0x500000, 0x700000, 0x900000)),
        _v(8, 0, invw=0x08000,
           attrs=(0xF00000, 0x100000, 0xB00000, 0xD00000),
           attrs2=(0xF00000, 0x100000, 0xB00000, 0xD00000)),
        _v(0, 8, invw=0x04000,
           attrs=(0xB00000, 0xD00000, 0x300000, 0xF00000),
           attrs2=(0xB00000, 0xD00000, 0x300000, 0xF00000)),
    )

    def test_averaged_centroid_rounding_contract(self) -> None:
        for samples in (4, 8):
            self.assertEqual(averaged_centroid_offset(samples, (1 << samples) - 1),
                             (0x8000, 0x8000))
        # 4x samples 0 (3/8,1/8) + 2 (1/8,5/8): mean (1/4,3/8).
        self.assertEqual(averaged_centroid_offset(4, 0b0101),
                         (0x4000, 0x6000))
        # 4x three samples: sum 0x16000/3 = 0x7555.55 -> rounded 0x7555
        # with the integer ((sum + count//2) // count) contract.
        self.assertEqual(averaged_centroid_offset(4, 0b0111),
                         (0x7555, 0x6000))

    def test_full_coverage_centroid_equals_pixel_centre(self) -> None:
        for samples in (4, 8):
            plain = rasterize([self.TRI], 8, 8, interpolate=True,
                              interpolate2=True, varying_modes=(0, 2),
                              derivatives=True, samples=samples)
            cent = rasterize([self.TRI], 8, 8, interpolate=True,
                             interpolate2=True, varying_modes=(0, 2),
                             derivatives=True, samples=samples,
                             centroid=(1, 1))
            self.assertEqual(plain.fault, FAULT_NONE)
            self.assertEqual(len(plain.fragments), len(cent.fragments))
            full = (1 << samples) - 1
            partial_diffs = 0
            full_checked = 0
            for p, c in zip(plain.fragments, cent.fragments):
                self.assertEqual((p.x, p.y), (c.x, c.y))
                # Centroid does not alter the derivative plane.
                self.assertEqual(p.deriv0, c.deriv0)
                self.assertEqual(p.deriv0y, c.deriv0y)
                self.assertEqual(p.deriv1, c.deriv1)
                self.assertEqual(p.deriv1y, c.deriv1y)
                if p.coverage == full:
                    full_checked += 1
                    center = _interpolate(*self.TRI, p.x, p.y, (0, 2))
                    self.assertEqual(c.attrs, center[2])
                    self.assertEqual(c.attrs2, center[3])
                elif p.coverage != 0:
                    if c.attrs != p.attrs or c.attrs2 != p.attrs2:
                        partial_diffs += 1
            self.assertGreater(full_checked, 0)
            self.assertGreater(partial_diffs, 0)

    def test_sample_shaded_derivative_uses_sample_anchor(self) -> None:
        samples = 4
        res = rasterize([self.TRI], 8, 8, interpolate=True,
                        interpolate2=True, varying_modes=(0, 2),
                        derivatives=True, samples=samples,
                        sample_shading=True, shaded_samples=1)
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertGreater(len(res.fragments), 0)
        anchor = SAMPLE_OFFSETS4[0]
        for f in res.fragments:
            if f.sample_id != 0:
                continue
            base = _interpolate(*self.TRI, f.x, f.y, (0, 2),
                                anchor[0], anchor[1])
            right = _interpolate(*self.TRI, f.x + 1, f.y, (0, 2),
                                 anchor[0], anchor[1])
            below = _interpolate(*self.TRI, f.x, f.y + 1, (0, 2),
                                 anchor[0], anchor[1])
            want0 = tuple(_sat_s32(o - c)
                          for c, o in zip(base[2], right[2]))
            want0y = tuple(_sat_s32(o - c)
                           for c, o in zip(base[2], below[2]))
            self.assertEqual(f.deriv0, want0)
            self.assertEqual(f.deriv0y, want0y)

    def test_msaa_bad_config_negative_matrix(self) -> None:
        # centroid requires its interpolation block.
        self.assertEqual(rasterize([self.TRI], 8, 8, interpolate=True,
                                   samples=4, centroid=(0, 1)).fault,
                         FAULT_BAD_CONFIG)
        # derivatives require at least one interpolated block.
        self.assertEqual(rasterize([self.TRI], 8, 8, derivatives=True,
                                   samples=4).fault, FAULT_BAD_CONFIG)
        # MSAA requires 1/4/8 and sample shading requires 4x/8x.
        self.assertEqual(rasterize([self.TRI], 8, 8, samples=2).fault,
                         FAULT_BAD_CONFIG)
        self.assertEqual(rasterize([self.TRI], 8, 8, samples=1,
                                   sample_shading=True).fault,
                         FAULT_BAD_CONFIG)


class TestSharedEdges(unittest.TestCase):
    """A quad split along a diagonal: the diagonal is owned exactly once."""

    A = (_v(0, 0), _v(4, 0), _v(4, 4))  # lower-right half
    B = (_v(0, 0), _v(4, 4), _v(0, 4))  # upper-left half
    DIAGONAL = {(0, 0), (1, 1), (2, 2), (3, 3)}

    def test_diagonal_owned_by_exactly_one_triangle(self) -> None:
        a = _pixels(rasterize([self.A], 8, 8))
        b = _pixels(rasterize([self.B], 8, 8))
        self.assertEqual(set(a) & set(b), set(), "no pixel is shaded twice")
        self.assertEqual(self.DIAGONAL & set(a), self.DIAGONAL)
        self.assertEqual(self.DIAGONAL & set(b), set())
        union = rasterize([self.A, self.B], 8, 8)
        self.assertEqual(len(_pixels(union)), 16, "no cracks in the 4x4 quad")

    def test_both_windings_own_the_same_diagonal(self) -> None:
        for a in (self.A, tuple(reversed(self.A))):
            for b in (self.B, tuple(reversed(self.B))):
                with self.subTest(a=a, b=b):
                    pa = set(_pixels(rasterize([a], 8, 8)))
                    pb = set(_pixels(rasterize([b], 8, 8)))
                    self.assertEqual(pa & pb, set())
                    self.assertEqual(self.DIAGONAL & pa, self.DIAGONAL)
                    union = rasterize([a, b], 8, 8)
                    self.assertEqual(len(_pixels(union)), 16)

    def test_random_quads_shared_edge_owned_once(self) -> None:
        rng = random.Random(0x6_62)
        for _ in range(60):
            x0 = rng.randrange(0, 16)
            y0 = rng.randrange(0, 16)
            w = rng.randrange(1, 16 - x0 + 1)
            h = rng.randrange(1, 16 - y0 + 1)
            a = (_v(x0, y0), _v(x0 + w, y0), _v(x0 + w, y0 + h))
            b = (_v(x0, y0), _v(x0 + w, y0 + h), _v(x0, y0 + h))
            if rng.random() < 0.5:
                a = tuple(reversed(a))
            if rng.random() < 0.5:
                b = tuple(reversed(b))
            with self.subTest(x0=x0, y0=y0, w=w, h=h):
                pa = set(_pixels(rasterize([a], 16, 16)))
                pb = set(_pixels(rasterize([b], 16, 16)))
                self.assertEqual(pa & pb, set())
                self.assertEqual(len(pa | pb), w * h)


class TestScissor(unittest.TestCase):
    TRI = (_v(0, 0), _v(8, 0), _v(0, 8))

    def _coords(self, scissor):
        # Use a triangle that covers the whole 8x8 target.
        tri = (_v(-8, -8), _v(24, -8), _v(-8, 24))
        return set(_pixels(rasterize([tri], 8, 8, scissor=scissor)))

    def test_scissor_intersection(self) -> None:
        got = self._coords((2, 3, 4, 2))
        self.assertEqual(got, {(x, y) for y in (3, 4) for x in range(2, 6)})

    def test_negative_offset_clips_to_viewport(self) -> None:
        got = self._coords((-2, -3, 5, 6))
        self.assertEqual(got, {(x, y) for y in range(0, 3) for x in range(0, 3)})

    def test_empty_extent_draws_nothing(self) -> None:
        self.assertEqual(self._coords((2, 2, 0, 4)), set())
        self.assertEqual(self._coords((2, 2, 4, 0)), set())

    def test_offscreen_scissor_draws_nothing(self) -> None:
        self.assertEqual(self._coords((8, 0, 4, 4)), set())
        self.assertEqual(self._coords((-4, 0, 4, 4)), set())
        self.assertEqual(self._coords((0, 8, 4, 4)), set())

    def test_scissor_does_not_change_unclipped_pixels(self) -> None:
        tri = (_v(0, 0), _v(4, 0), _v(0, 4))
        full = rasterize([tri], 8, 8)
        clipped = rasterize([tri], 8, 8, scissor=(0, 0, 2, 2))
        self.assertEqual(
            _pixels(clipped),
            [p for p in _pixels(full) if p[0] < 2 and p[1] < 2],
        )

    def test_random_scissors_match_rectangle_intersection(self) -> None:
        rng = random.Random(0x5C1)
        tri = (_v(-8, -8), _v(24, -8), _v(-8, 24))
        full = [(f.x, f.y) for f in rasterize([tri], 8, 8).fragments]
        for _ in range(80):
            sx = rng.randrange(-8, 12)
            sy = rng.randrange(-8, 12)
            sw = rng.randrange(0, 16)
            sh = rng.randrange(0, 16)
            got = _pixels(rasterize([tri], 8, 8, scissor=(sx, sy, sw, sh)))
            want = [
                (x, y) for x, y in full
                if sw > 0 and sh > 0
                and sx <= x < sx + sw and sy <= y < sy + sh
            ]
            with self.subTest(scissor=(sx, sy, sw, sh)):
                self.assertEqual(got, want)


class TestFragmentRecords(unittest.TestCase):
    def test_fields_come_from_constant_vertices(self) -> None:
        v0 = _v(0, 0, depth=0x123456, invw=0x00008000, color=0x11223344)
        v1 = _v(4, 0, depth=0x123456, invw=2, color=3)
        v2 = _v(0, 4, depth=0x123456, invw=5, color=6)
        result = rasterize([(v0, v1, v2)], 8, 8)
        self.assertGreater(result.frag_count, 0)
        first = result.fragments[0]
        self.assertEqual((first.x, first.y), (0, 0))
        self.assertEqual(first.depth, 0x123456)
        self.assertEqual(first.color, 0x11223344)
        self.assertEqual(first.invw, 0x00008000)
        self.assertEqual(first.tri, 0)

    def test_depth_gradient_is_interpolated(self) -> None:
        # RTL-interpolated viewport depth: affine in screen space.  At the
        # centroid the depth is the average of the three per-vertex 24-bit
        # values, exactly (E1 + E2 + E0 == area).
        v0 = _v(0, 0, depth=0x100000)
        v1 = _v(4, 0, depth=0x300000)
        v2 = _v(0, 4, depth=0x500000)
        result = rasterize([(v0, v1, v2)], 8, 8)
        self.assertGreater(result.frag_count, 0)
        depths = {f.depth for f in result.fragments}
        self.assertGreater(len(depths), 1,
                           "a sloped plane must not collapse to v0 depth")
        for f in result.fragments:
            # Recompute the area-scaled interpolation independently.
            e0, e1, e2 = edge_values(v0, v1, v2, f.x, f.y)
            positive = (
                edge_inside(e0, v0.sx, v0.sy, v1.sx, v1.sy)
                and edge_inside(e1, v1.sx, v1.sy, v2.sx, v2.sy)
                and edge_inside(e2, v2.sx, v2.sy, v0.sx, v0.sy))
            sign = 1 if positive else -1
            E0, E1, E2 = _s64(sign * e0), _s64(sign * e1), _s64(sign * e2)
            area = _s128(E0 + E1 + E2)
            want = _trunc_div(
                _s128(E1 * v0.depth + E2 * v1.depth + E0 * v2.depth), area)
            self.assertEqual(f.depth, max(0, min(0xFFFFFF, want)))

    def test_multiple_triangles_indices(self) -> None:
        tri0 = (_v(0, 0), _v(3, 0), _v(0, 3))
        tri1 = (_v(4, 4), _v(7, 4), _v(4, 7))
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


class TestPointsLines(unittest.TestCase):
    """G6.11 point square coverage and width-1 diamond-exit lines."""

    def test_point_at_pixel_centre(self) -> None:
        p = _v(8.5, 8.5)
        result = rasterize([(p, p, p)], 16, 16, prim_kind=1)
        self.assertEqual(_pixels(result), [(8, 8)])

    def test_point_on_pixel_corner_covers_lower_left_pixel(self) -> None:
        p = _v(8.0, 8.0)
        result = rasterize([(p, p, p)], 16, 16, prim_kind=1)
        self.assertEqual(set(_pixels(result)), {(7, 7)})

    def test_point_size_4(self) -> None:
        p = _v(8.0, 8.0)
        result = rasterize([(p, p, p)], 16, 16, prim_kind=1,
                           point_size=4 << 16)
        want = {(x, y) for x in range(6, 10) for y in range(6, 10)}
        self.assertEqual(set(_pixels(result)), want)

    def test_horizontal_line_is_half_open(self) -> None:
        v0, v1 = _v(1.5, 5.5), _v(6.5, 5.5)
        result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2)
        self.assertEqual(_pixels(result),
                         [(x, 5) for x in range(1, 6)])

    def test_vertical_line_is_half_open(self) -> None:
        v0, v1 = _v(10.5, 2.5), _v(10.5, 7.5)
        result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2)
        self.assertEqual(_pixels(result),
                         [(10, y) for y in range(2, 7)])

    def test_diagonal_line_is_half_open(self) -> None:
        v0, v1 = _v(2.5, 2.5), _v(7.5, 7.5)
        result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2)
        self.assertEqual(_pixels(result),
                         [(x, x) for x in range(2, 7)])

    def test_line_on_pixel_boundary_draws_nothing(self) -> None:
        # y = 4.0 is exactly the diamond top/bottom vertex of every pixel, so
        # the documented non-strict tie produces no fragment.
        v0, v1 = _v(2.0, 4.0), _v(8.0, 4.0)
        result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2)
        self.assertEqual(_pixels(result), [])

    def test_line_interpolation_matches_rtl_formula(self) -> None:
        v0 = _v(2.5, 2.5, depth=0x100000, invw=0x10000,
                attrs=(0, 0x1000000, 0, 0), color=0x11)
        v1 = _v(6.5, 2.5, depth=0x300000, invw=0x08000,
                attrs=(0x1000000, 0, 0, 0), color=0x22)
        result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2,
                           interpolate=True)
        self.assertGreater(result.frag_count, 0)
        for f in result.fragments:
            px = (f.x << 16) + 0x8000
            u = (px - v0.sx) * (v1.sx - v0.sx)
            vv = (v1.sx - v0.sx) ** 2
            tq = (u << 32) // vv
            want_depth, want_invw, want_attrs, _ = _line_values(
                v0, v1, tq, (0, 0))
            self.assertEqual(f.depth, want_depth)
            self.assertEqual(f.interp_invw, want_invw)
            self.assertEqual(f.attrs, want_attrs)

    def test_wide_horizontal_width_2(self) -> None:
        v0, v1 = _v(1.5, 5.0), _v(6.5, 5.0)
        result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2,
                           line_width=2 << 16)
        want = {(x, y) for x in range(1, 6) for y in range(4, 6)}
        self.assertEqual(set(_pixels(result)), want)
        self.assertEqual(result.frag_count, 10)

    def test_wide_vertical_width_3_5(self) -> None:
        v0, v1 = _v(5.5, 2.5), _v(5.5, 7.5)
        result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2,
                           line_width=0x38000)
        want = {(x, y) for x in range(4, 7) for y in range(2, 7)}
        self.assertEqual(set(_pixels(result)), want)
        self.assertEqual(result.frag_count, 15)

    def test_wide_diagonal_and_steep_grow(self) -> None:
        for a, b in (((2.5, 2.5), (7.5, 7.5)),
                     ((5.5, 1.5), (6.5, 9.5))):
            v0, v1 = _v(*a), _v(*b)
            narrow = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2)
            wide = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2,
                             line_width=3 << 16)
            self.assertEqual(narrow.fault, FAULT_NONE)
            self.assertEqual(wide.fault, FAULT_NONE)
            self.assertGreater(wide.frag_count, narrow.frag_count)
            self.assertTrue(all(0 <= x < 16 and 0 <= y < 16
                                for x, y in _pixels(wide)))

    def test_wide_width_8_and_half_open_shared_endpoint(self) -> None:
        a, b, c = _v(2.5, 3.0), _v(5.5, 3.0), _v(8.5, 3.0)
        one = rasterize([(a, b, b)], 16, 16, prim_kind=2,
                        line_width=8 << 16)
        self.assertGreater(one.frag_count, 0)
        both = rasterize([(a, b, b), (b, c, c)], 16, 16, prim_kind=2,
                         line_width=2 << 16)
        pixels = _pixels(both)
        self.assertEqual(len(pixels), len(set(pixels)))
        self.assertEqual(set(pixels),
                         {(x, y) for x in range(2, 8) for y in range(2, 4)})

    def test_wide_line_interpolation_matches_model(self) -> None:
        v0 = _v(2.5, 2.5, depth=0x100000, invw=0x10000,
                attrs=(0, 0x1000000, 0, 0),
                attrs2=(0x1000, 0, 0x2000, 0), color=0x11)
        v1 = _v(6.5, 2.5, depth=0x300000, invw=0x08000,
                attrs=(0x1000000, 0, 0, 0),
                attrs2=(0, 0x3000, 0, 0x4000), color=0x22)
        for width in (1 << 16, 2 << 16, 0x38000, 8 << 16):
            result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2,
                               interpolate=True, interpolate2=True,
                               varying_modes=(0, 2), line_width=width)
            self.assertEqual(result.fault, FAULT_NONE)
            self.assertGreater(result.frag_count, 0)
            for f in result.fragments:
                if width == (1 << 16):
                    tq = line_diamond(v0, v1, f.x, f.y)[1]
                else:
                    tq = wide_line(v0, v1, f.x, f.y, width)[1]
                want = _line_values(v0, v1, tq, (0, 2))
                self.assertEqual(f.depth, want[0])
                self.assertEqual(f.interp_invw, want[1])
                self.assertEqual(f.attrs, want[2])
                self.assertEqual(f.attrs2, want[3])
                self.assertEqual(f.color, v0.color)

    def test_line_width_validation(self) -> None:
        v0, v1 = _v(2.5, 2.5), _v(6.5, 2.5)
        for width in (0, -0x1000, (1 << 16) - 0x1000,
                      (1 << 16) + 0x800, (8 << 16) + 0x1000,
                      (9 << 16)):
            with self.subTest(width=width):
                result = rasterize([(v0, v1, v1)], 16, 16, prim_kind=2,
                                   line_width=width)
                self.assertEqual(result.fault, FAULT_BAD_CONFIG)
                self.assertEqual(result.frag_count, 0)
        for width in (1 << 16, 2 << 16, 0x38000, 8 << 16):
            self.assertEqual(rasterize([(v0, v1, v1)], 16, 16, prim_kind=2,
                                       line_width=width).fault, FAULT_NONE)

    def test_point_rejects_msaa_and_derivatives(self) -> None:
        p = _v(8.5, 8.5)
        self.assertEqual(rasterize([(p, p, p)], 16, 16, prim_kind=1,
                                   varying_modes=(0, 0)).fault, FAULT_NONE)
        self.assertEqual(rasterize([(p, p, p)], 16, 16, prim_kind=1,
                                   point_size=1 << 16,
                                   derivatives=True).fault,
                         FAULT_BAD_CONFIG)
        self.assertEqual(rasterize([(p, p, p)], 16, 16, prim_kind=1,
                                   point_size=1 << 16,
                                   scissor=(0, 0, 0, 0)).fault,
                         FAULT_NONE)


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


class TestPerTriangleScissor(unittest.TestCase):
    def test_scissor_slot_selects_per_triangle(self) -> None:
        tri = (_v(0, 0), _v(8, 0), _v(0, 8))
        base = rasterize([tri, tri], 16, 16)
        sc0 = (0, 0, 2, 2)
        sc1 = (4, 4, 2, 2)
        diff = rasterize([tri, tri], 16, 16,
                         per_triangle_scissors=[sc0, sc1])
        self.assertEqual(diff.fault, FAULT_NONE)
        self.assertEqual(
            set(_pixels(diff)),
            set(_pixels(rasterize([tri], 16, 16, scissor=sc0))) |
            set(_pixels(rasterize([tri], 16, 16, scissor=sc1))))
        # Empty / off-screen per-triangle scissors produce no fragments.
        empty = rasterize([tri], 16, 16,
                          per_triangle_scissors=[(0, 0, 0, 0)])
        self.assertEqual(empty.frag_count, 0)
        self.assertEqual(base.frag_count > diff.frag_count, True)
        # Missing slot entry is a loud bad-config fault.
        bad = rasterize([tri, tri], 16, 16, per_triangle_scissors=[sc0])
        self.assertEqual(bad.fault, FAULT_BAD_CONFIG)


if __name__ == "__main__":
    unittest.main()
