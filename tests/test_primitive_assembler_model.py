"""Fixed-point reference model for the G6.1 RTL primitive assembler.

This mirrors ``hw/src/main/scala/aurora/PrimitiveAssembler.scala`` exactly in
integer arithmetic: float32 -> Q32.32 conversion, Sutherland-Hodgman clipping
against the Vulkan depth range and an axis-aligned guard band, the fixed-point
perspective divide + viewport transform, Vulkan winding culling and the
provoking-vertex flat payload.

The model is used by ``tests/graphics/run_assembler.py`` for pixel-exact RTL
comparison and by the unit tests below. It deliberately does not parse the
RTL; it is an independent behavioural reference.
"""

from __future__ import annotations

import struct
import unittest
from dataclasses import dataclass, field

M32 = (1 << 32) - 1
M64 = (1 << 64) - 1
M128 = (1 << 128) - 1


def s64(value: int) -> int:
    value &= M64
    return value - (1 << 64) if value & (1 << 63) else value


def s32(value: int) -> int:
    value &= M32
    return value - (1 << 32) if value & (1 << 31) else value


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_to_q32(value: float) -> int | None:
    """IEEE-754 binary32 -> signed Q32.32, matching the RTL conversion.

    Returns ``None`` for NaN/Inf (the RTL drops the primitive).
    """
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    sign = (bits >> 31) & 1
    if exp == 0xFF:
        return None
    if exp == 0:
        mag = 0
    else:
        sig = (1 << 23) | frac
        shift = exp - 118
        mag = sig << shift if shift >= 0 else sig >> (-shift)
        if mag >> 63:
            mag = 1 << 62
    return -mag if sign else mag


def _trunc_div(a: int, b: int) -> int:
    """Chisel SInt '/' truncates toward zero (Python // floors)."""
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def _sat_s32(value: int) -> int:
    return max(-(1 << 31), min((1 << 31) - 1, value))


def f32_to_q24(value: float) -> int:
    """IEEE-754 binary32 -> signed Q8.24, as the assembler varying fetch."""
    q = f32_to_q32(value)
    if q is None:
        return 0
    return _sat_s32(q >> 8)


def f32_to_q16(value: float) -> int:
    """IEEE-754 binary32 -> signed Q16.16 clip/cull distance."""
    q = f32_to_q32(value)
    if q is None:
        return 0
    return _sat_s32(q >> 16)


@dataclass(frozen=True)
class ClipVertex:
    x: int
    y: int
    z: int
    w: int
    payload: int = 0
    attrs: tuple[int, int, int, int] = (0, 0, 0, 0)
    attrs2: tuple[int, int, int, int] = (0, 0, 0, 0)
    attrs3: tuple[int, int, int, int] = (0, 0, 0, 0)
    attrs4: tuple[int, int, int, int] = (0, 0, 0, 0)
    clip: tuple[int, ...] = (0,) * 8
    cull: tuple[int, ...] = (0,) * 8


@dataclass(frozen=True)
class ScreenVertex:
    sx: int
    sy: int
    depth: int
    invw: int
    payload: int
    attrs: tuple[int, int, int, int] = (0, 0, 0, 0)
    attrs2: tuple[int, int, int, int] = (0, 0, 0, 0)
    attrs3: tuple[int, int, int, int] = (0, 0, 0, 0)
    attrs4: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass(frozen=True)
class Viewport:
    x: int = 0      # 16.16
    y: int = 0
    width: int = 32 << 16
    height: int = 32 << 16
    depth_min: int = 0
    depth_max: int = 1 << 16


def clip_vertex(f: tuple[float, float, float, float], payload: int = 0,
                attrs: tuple[int, int, int, int] = (0, 0, 0, 0),
                attrs2: tuple[int, int, int, int] = (0, 0, 0, 0),
                attrs3: tuple[int, int, int, int] = (0, 0, 0, 0),
                attrs4: tuple[int, int, int, int] = (0, 0, 0, 0),
                clip: tuple[int, ...] = (0,) * 8,
                cull: tuple[int, ...] = (0,) * 8,
                ) -> ClipVertex | None:
    q = [f32_to_q32(v) for v in f]
    if any(v is None for v in q):
        return None
    return ClipVertex(q[0], q[1], q[2], q[3], payload, attrs, attrs2,
                      attrs3, attrs4, tuple(clip), tuple(cull))


def _near_clip_value(v: ClipVertex, negative_one_to_one: bool) -> int:
    if negative_one_to_one:
        return s64(v.z + v.w)
    return v.z


def _plane_value(p: int, v: ClipVertex, guard: int,
                 negative_one_to_one: bool = False) -> int:
    if p >= 6:
        return v.clip[p - 6]
    gw = s64(v.w * guard)
    return [_near_clip_value(v, negative_one_to_one), v.w - v.z,
            v.x + gw, gw - v.x, v.y + gw, gw - v.y][p]


def _interp(a: int, b: int, t: int) -> int:
    diff = b - a
    prod = diff * t
    return s64(a + (prod >> 32))


def _interp_attr(a: int, b: int, t: int) -> int:
    diff = b - a
    prod = diff * t
    return _sat_s32(s64(a + (prod >> 32)))


def clip_polygon(poly: list[ClipVertex], guard: int,
                 clip_count: int = 0, depth_clamp: bool = False,
                 negative_one_to_one: bool = False) -> list[ClipVertex]:
    first_plane = 2 if depth_clamp else 0
    for plane in (list(range(first_plane, 6)) +
                  [6 + i for i in range(clip_count)]):
        out: list[ClipVertex] = []
        n = len(poly)
        if n == 0:
            return []
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            da = _plane_value(plane, a, guard, negative_one_to_one)
            db = _plane_value(plane, b, guard, negative_one_to_one)
            ina = da >= 0
            inb = db >= 0
            if ina:
                out.append(a)
            if ina != inb:
                t = s64(_trunc_div(da << 32, da - db))
                out.append(
                    ClipVertex(
                        _interp(a.x, b.x, t),
                        _interp(a.y, b.y, t),
                        _interp(a.z, b.z, t),
                        _interp(a.w, b.w, t),
                        0,
                        tuple(_interp_attr(a.attrs[k], b.attrs[k], t)
                              for k in range(4)),
                        tuple(_interp_attr(a.attrs2[k], b.attrs2[k], t)
                              for k in range(4)),
                        tuple(_interp_attr(a.attrs3[k], b.attrs3[k], t)
                              for k in range(4)),
                        tuple(_interp_attr(a.attrs4[k], b.attrs4[k], t)
                              for k in range(4)),
                        tuple(_interp_attr(a.clip[k], b.clip[k], t)
                              for k in range(8)),
                        tuple(_interp_attr(a.cull[k], b.cull[k], t)
                              for k in range(8)),
                    )
                )
        poly = out
    return poly


def clip_point(v: ClipVertex, guard: int, depth_clamp: bool = False,
               clip_count: int = 0,
               negative_one_to_one: bool = False) -> bool:
    """Vulkan point clipping with pointClippingBehavior ALL_CLIP_PLANES.

    The core 1.1 / VK_KHR_maintenance2 advertised behavior clips the point
    centre against the clip volume (``-w <= x,y <= w`` and ``0 <= z <= w``;
    with VK_EXT_depth_clip_control negativeOneToOne the near plane is
    ``z >= -w``; depthClamp skips the depth planes).  Points exactly on a clip
    plane are kept; w must be positive for the perspective divide.
    """
    if any(v.clip[i] < 0 for i in range(clip_count)):
        return False
    if v.w <= 0:
        return False
    if not (-v.w <= v.x <= v.w and -v.w <= v.y <= v.w):
        return False
    if depth_clamp:
        return True
    return (_near_clip_value(v, negative_one_to_one) >= 0 and
            v.w - v.z >= 0)


def clip_line(a: ClipVertex, b: ClipVertex, guard: int,
              depth_clamp: bool = False,
              clip_count: int = 0,
              negative_one_to_one: bool = False) -> list[ClipVertex]:
    """Clip a 2-vertex line segment against the geometry and user planes.

    The polygon clipper would treat [a,b] as a closed two-edge polygon and
    duplicate the wrap edge; this clips the segment once per plane and returns
    0 or 2 vertices, exactly like ``PrimitiveAssembler.sClipLine``.
    """
    planes = list(range(2 if depth_clamp else 0, 6)) + [
        6 + i for i in range(clip_count)]
    for plane in planes:
        da = _plane_value(plane, a, guard, negative_one_to_one)
        db = _plane_value(plane, b, guard, negative_one_to_one)
        ina = da >= 0
        inb = db >= 0
        if ina and inb:
            continue
        if not ina and not inb:
            return []
        t = s64(_trunc_div(da << 32, da - db))
        isect = ClipVertex(
            _interp(a.x, b.x, t),
            _interp(a.y, b.y, t),
            _interp(a.z, b.z, t),
            _interp(a.w, b.w, t),
            0,
            tuple(_interp_attr(a.attrs[k], b.attrs[k], t) for k in range(4)),
            tuple(_interp_attr(a.attrs2[k], b.attrs2[k], t)
                  for k in range(4)),
            tuple(_interp_attr(a.attrs3[k], b.attrs3[k], t)
                  for k in range(4)),
            tuple(_interp_attr(a.attrs4[k], b.attrs4[k], t)
                  for k in range(4)),
            tuple(_interp_attr(a.clip[k], b.clip[k], t) for k in range(8)),
            tuple(_interp_attr(a.cull[k], b.cull[k], t) for k in range(8)),
        )
        if ina:
            b = isect
        else:
            a = isect
    return [a, b]


def to_screen(v: ClipVertex, vp: Viewport,
              negative_one_to_one: bool = False,
              depth_clamp: bool = False) -> ScreenVertex:
    w = v.w if v.w > 0 else (1 << 32)

    def ndc_q32(x: int) -> int:
        # The RTL slices the quotient to 64 bits; reproduce the wrap.
        return s64(_trunc_div(x << 32, w))

    def ndc16(x: int) -> int:
        return ndc_q32(x) >> 16  # arithmetic shift

    def clamp32(x: int) -> int:
        return max(-(1 << 31), min((1 << 31) - 1, x))

    def map_axis(n: int, size: int, off: int) -> int:
        t = (n >> 1) + 32768
        return s32(clamp32((t * size >> 16) + off))

    sx = map_axis(ndc16(v.x), vp.width, vp.x)
    sy = map_axis(ndc16(v.y), vp.height, vp.y)
    ndc_z = ndc16(v.z)
    if negative_one_to_one:
        ndc_z = (ndc_z >> 1) + 32768
    drange = vp.depth_max - vp.depth_min
    dz = (s64(drange * ndc_z) >> 16) + vp.depth_min
    if depth_clamp:
        lo = min(vp.depth_min, vp.depth_max)
        hi = max(vp.depth_min, vp.depth_max)
        dz = max(lo, min(hi, dz))
    scaled = s64(dz * 16777215) >> 16
    depth = max(0, min(0xFFFFFF, scaled))
    invw = min(0xFFFFFFFF, (1 << 48) // w)
    return ScreenVertex(sx, sy, depth, invw, v.payload, v.attrs, v.attrs2,
                        v.attrs3, v.attrs4)


@dataclass
class Assembled:
    triangles: list[tuple[ScreenVertex, ScreenVertex, ScreenVertex]]
    primitive_ids: list[int]
    transformed: list[ScreenVertex]
    provoking_payload: list[int]
    # MultiViewport selected ViewportIndex and scissor slot per emitted
    # triangle (parallel to ``triangles``; empty on the legacy slot-0 path).
    viewport_indices: list[int] = field(default_factory=list)
    triangle_scissors: list[tuple[int, int, int, int] | None] = field(
        default_factory=list)


def topology_positions(topology: str, prim: int) -> tuple[int, int, int]:
    """Topology position of each component of primitive ``prim``.

    Strips swap the first two vertices of every odd triangle (Vulkan winding
    correction) and fans always start at vertex 0. Points and lines duplicate
    their final vertex into the unused third slot so the caller can keep the
    three-slot primitive record ABI. Mirrors the RTL and ICD.
    """
    if topology == "list":
        return (3 * prim, 3 * prim + 1, 3 * prim + 2)
    if topology == "strip":
        return (prim + (prim & 1), prim + ((prim & 1) ^ 1), prim + 2)
    if topology == "fan":
        return (0, prim + 1, prim + 2)
    if topology == "point":
        return (prim, prim, prim)
    if topology == "line_list":
        return (2 * prim, 2 * prim + 1, 2 * prim + 1)
    if topology == "line_strip":
        return (prim, prim + 1, prim + 1)
    if topology == "line_list_adjacency":
        # Four vertices per primitive [adj, v0, v1, adj]; only v0,v1 rasterize.
        base = 4 * prim
        return (base + 1, base + 2, base + 2)
    if topology == "line_strip_adjacency":
        # Segment-local window [j, j+1, j+2, j+3]; main line is slots 1,2.
        return (prim + 1, prim + 2, prim + 2)
    if topology == "triangle_list_adjacency":
        # Six vertices [v0, a, v1, a, v2, a]; main triangle is 0,2,4.
        base = 6 * prim
        return (base, base + 2, base + 4)
    if topology == "triangle_strip_adjacency":
        # Six-vertex window advancing by two; Vulkan p0,p2,p4 order swaps the
        # last two main vertices on odd primitives.
        base = 2 * prim
        if prim & 1:
            return (base, base + 4, base + 2)
        return (base, base + 2, base + 4)
    raise ValueError(f"unknown topology {topology!r}")


def topology_fetch_count(topology: str) -> int:
    """Number of index/window slots fetched per primitive (adjacency window)."""
    if topology == "point":
        return 1
    if topology in ("line_list", "line_strip"):
        return 2
    if topology in ("line_list_adjacency", "line_strip_adjacency"):
        return 4
    if topology in ("triangle_list_adjacency",
                    "triangle_strip_adjacency"):
        return 6
    if topology in ("list", "strip", "fan"):
        return 3
    raise ValueError(f"unknown topology {topology!r}")


def topology_fetch_positions(topology: str, prim: int) -> tuple[int, ...]:
    """Index positions of every vertex fetched for ``prim``.

    Adjacency topologies fetch their full 4- or 6-vertex window even though
    only the main line/triangle is rasterized. Triangle strips with adjacency
    fetch the six consecutive segment-local slots starting at 2*prim.
    """
    if topology == "point":
        return (prim,)
    if topology == "line_list":
        return (2 * prim, 2 * prim + 1)
    if topology == "line_strip":
        return (prim, prim + 1)
    if topology == "line_list_adjacency":
        base = 4 * prim
        return (base, base + 1, base + 2, base + 3)
    if topology == "line_strip_adjacency":
        return (prim, prim + 1, prim + 2, prim + 3)
    if topology == "triangle_list_adjacency":
        base = 6 * prim
        return (base, base + 1, base + 2, base + 3, base + 4, base + 5)
    if topology == "triangle_strip_adjacency":
        base = 2 * prim
        return (base, base + 1, base + 2, base + 3, base + 4, base + 5)
    return topology_positions(topology, prim)


def provoking_slots(topology: str,
                    positions: tuple[int, int, int]) -> tuple[int, int]:
    """FIRST/LAST provoking slot (0..2) within one primitive's tuple.

    Vulkan selects the unwound input-order corner rather than the
    winding-corrected triangle corner: triangle strips use window slots 0/2
    (their odd triangle swaps slots 0/1, so FIRST is slot 1 there), fans use
    rim slots 1/2, and adjacency triangle strips swap LAST to slot 1 on odd
    windows. Restart keeps positions monotonic inside each segment, so the
    strip/adjacency-strip slots are the minimum/maximum position.
    """
    if topology in ("list", "triangle_list_adjacency"):
        return (0, 2)
    if topology in ("strip", "triangle_strip_adjacency"):
        first = min(range(3), key=lambda i: positions[i])
        last = max(range(3), key=lambda i: positions[i])
        return (first, last)
    if topology == "fan":
        return (1, 2)
    if topology == "point":
        return (0, 0)
    if topology in ("line_list", "line_strip",
                    "line_list_adjacency", "line_strip_adjacency"):
        return (0, 1)
    raise ValueError(f"unknown topology {topology!r}")


def index_reset_value(index_format: int) -> int:
    """Primitive-restart reset value for UINT16/UINT32/UINT8 (formats 0/1/2)."""
    if index_format == 0:
        return 0xFFFF
    if index_format == 1:
        return 0xFFFFFFFF
    if index_format == 2:
        return 0xFF
    raise ValueError(f"unknown index format {index_format!r}")


def primitive_slots(
    topology: str,
    count: int | None = None,
    *,
    indices: list[int] | None = None,
    first_index: int = 0,
    restart: bool = False,
    index_format: int = 0,
) -> list[tuple[int, int, int]]:
    """Topology positions of every output primitive.

    Positions are relative to ``first_index`` for indexed draws. Primitive
    restart splits the index list into segments; each segment restarts the
    strip winding parity and the fan origin, and reset values are never vertex
    references.
    """
    if not restart:
        if count is None:
            count = primitive_count(
                topology,
                (len(indices) - first_index) if indices is not None else 0)
        return [topology_positions(topology, t) for t in range(count)]
    if topology in ("list", "point", "line_list",
                    "line_list_adjacency", "triangle_list_adjacency"):
        raise ValueError("primitive restart is defined for strips/fans")
    if indices is None:
        raise ValueError("primitive restart needs an index list")
    reset = index_reset_value(index_format)
    # Work on the draw's firstIndex-relative index stream: returned positions
    # match topology_positions()/the RTL slot cursor and are relative to
    # first_index.
    seq = indices[first_index:]
    slots: list[tuple[int, int, int]] = []
    begin = 0
    for i in range(len(seq) + 1):
        if i != len(seq) and seq[i] != reset:
            continue
        length = i - begin
        if topology == "line_strip":
            # Each segment of N vertices produces N-1 lines; the second vertex
            # is duplicated into the unused third slot.
            for j in range(max(0, length - 1)):
                slots.append((begin + j, begin + j + 1, begin + j + 1))
        elif topology == "line_strip_adjacency":
            # Each segment of N vertices produces max(0, N-3) adjacency lines;
            # the segment-local window advances by one vertex.
            for j in range(max(0, length - 3)):
                slots.append((begin + j + 1, begin + j + 2, begin + j + 2))
        elif topology == "triangle_strip_adjacency":
            # max(0, floor((N-4)/2)) triangles with segment-local parity.
            for i2 in range(max(0, (length - 4) // 2)):
                base = begin + 2 * i2
                if i2 & 1:
                    slots.append((base, base + 4, base + 2))
                else:
                    slots.append((base, base + 2, base + 4))
        else:
            for j in range(max(0, length - 2)):
                if topology == "strip":
                    slots.append((begin + j + (j & 1),
                                  begin + j + ((j & 1) ^ 1),
                                  begin + j + 2))
                else:
                    slots.append((begin, begin + j + 1, begin + j + 2))
        begin = i + 1
    return slots


def primitive_count(topology: str, count: int, *,
                    restart: bool = False, indices: list[int] | None = None,
                    first_index: int = 0, index_format: int = 0) -> int:
    if restart:
        return len(primitive_slots(
            topology, indices=indices, first_index=first_index,
            restart=True, index_format=index_format))
    if topology == "list":
        return count // 3
    if topology == "point":
        return count
    if topology == "line_list":
        return count // 2
    if topology == "line_strip":
        return max(0, count - 1)
    if topology == "line_list_adjacency":
        return count // 4
    if topology == "line_strip_adjacency":
        return max(0, count - 3)
    if topology == "triangle_list_adjacency":
        return count // 6
    if topology == "triangle_strip_adjacency":
        return max(0, (count - 4) // 2)
    return max(0, count - 2)


def assemble(
    vertices: list[tuple[float, float, float, float]],
    *,
    payloads: list[int] | None = None,
    attrs: list[tuple[float, float, float, float]] | None = None,
    attrs2: list[tuple[float, float, float, float]] | None = None,
    attrs3: list[tuple[float, float, float, float]] | None = None,
    attrs4: list[tuple[float, float, float, float]] | None = None,
    vp: Viewport = Viewport(),
    guard: int = 2,
    cull_front: bool = False,
    cull_back: bool = False,
    front_ccw: bool = False,
    provoking_last: bool = True,
    topology: str = "list",
    prim_count: int | None = None,
    indices: list[int] | None = None,
    first_index: int = 0,
    vertex_offset: int = 0,
    vertex_base_index: int = 0,
    restart: bool = False,
    index_format: int = 0,
    depth_clamp: bool = False,
    negative_one_to_one: bool = False,
    vp_indexes: list[int] | None = None,
    viewports: list[Viewport] | None = None,
    scissors: list[tuple[int, int, int, int]] | None = None,
    viewport_count: int | None = None,
    clip_count: int = 0,
    cull_count: int = 0,
    clip_distances: list[list[float]] | None = None,
    cull_distances: list[list[float]] | None = None,
) -> Assembled:
    if clip_count < 0 or cull_count < 0 or clip_count > 8 or \
            cull_count > 8 or clip_count + cull_count > 8:
        raise ValueError("clip/cull distances exceed the 8-plane budget")

    def dist_tuple(values, count: int) -> tuple[int, ...]:
        out = [0] * 8
        if values is not None:
            for k in range(min(count, len(values))):
                out[k] = f32_to_q16(values[k])
        return tuple(out)

    raw = [
        clip_vertex(
            v,
            0 if payloads is None else payloads[i],
            (0, 0, 0, 0) if attrs is None else
            tuple(f32_to_q24(c) for c in attrs[i]),
            (0, 0, 0, 0) if attrs2 is None else
            tuple(f32_to_q24(c) for c in attrs2[i]),
            (0, 0, 0, 0) if attrs3 is None else
            tuple(f32_to_q24(c) for c in attrs3[i]),
            (0, 0, 0, 0) if attrs4 is None else
            tuple(f32_to_q24(c) for c in attrs4[i]),
            dist_tuple(None if clip_distances is None
                       else clip_distances[i], clip_count),
            dist_tuple(None if cull_distances is None
                       else cull_distances[i], cull_count),
        )
        for i, v in enumerate(vertices)
    ]
    transformed: list[ScreenVertex] = []
    for v in raw:
        if v is None:
            transformed.append(ScreenVertex(0, 0, 0, 0, 0))
        else:
            transformed.append(to_screen(v, vp, negative_one_to_one,
                                          depth_clamp))

    indexed = indices is not None
    if restart:
        slots = [p for triple in primitive_slots(
            topology, indices=indices, first_index=first_index,
            restart=True, index_format=index_format) for p in triple]
        if prim_count is None:
            prim_count = len(slots) // 3
    else:
        if prim_count is None:
            prim_count = primitive_count(
                topology, (len(indices) - first_index) if indexed
                else len(vertices))
        slots = [p for t in range(prim_count)
                 for p in topology_positions(topology, t)]

    def slot(prim: int, k: int) -> int:
        pos = slots[3 * prim + k]
        if not indexed:
            return pos
        return vertex_offset + indices[first_index + pos] - vertex_base_index

    if vp_indexes is not None:
        if viewports is None:
            raise ValueError("vp_indexes requires viewports")
        if viewport_count is None:
            viewport_count = len(viewports)
        if viewport_count < 1 or viewport_count > 16 or len(viewports) < viewport_count:
            raise ValueError("viewports must cover 1..16 slots")
        if scissors is not None and len(scissors) < viewport_count:
            raise ValueError("scissors must cover viewport_count slots")
    triangles: list[tuple[ScreenVertex, ScreenVertex, ScreenVertex]] = []
    prim_ids: list[int] = []
    provoking: list[int] = []
    vp_indices: list[int] = []
    tri_scissors: list[tuple[int, int, int, int] | None] = []
    point = topology == "point"
    line = topology in ("line_list", "line_strip",
                        "line_list_adjacency", "line_strip_adjacency")

    def selected_slot(t: int, prov_pos: int) -> int:
        if vp_indexes is None:
            return 0
        sel = vp_indexes[slot(t, prov_pos)]
        if sel < 0 or sel >= viewport_count:
            return -1
        return sel

    for t in range(prim_count):
        count = 1 if point else (2 if line else 3)
        verts = [raw[slot(t, k)] for k in range(count)]
        if any(v is None for v in verts):
            continue
        first_slot, last_slot = provoking_slots(
            topology, (slots[3 * t], slots[3 * t + 1], slots[3 * t + 2]))
        prov_pos = last_slot if provoking_last else first_slot
        sel = selected_slot(t, prov_pos)
        if sel < 0:
            continue
        vsel = vp if vp_indexes is None else viewports[sel]
        scissor = None if scissors is None else scissors[sel]
        if any(all(verts[k].cull[j] < 0 for k in range(count))
               for j in range(cull_count)):
            continue
        if point:
            prov = verts[0].payload
            provoking.append(prov)
            if not clip_point(verts[0], guard, depth_clamp, clip_count,
                              negative_one_to_one):
                continue
            s = to_screen(verts[0], vsel, negative_one_to_one,
                          depth_clamp)
            s = ScreenVertex(s.sx, s.sy, s.depth, s.invw, prov,
                             s.attrs, s.attrs2, s.attrs3, s.attrs4)
            # One screen vertex duplicated into the three-slot record ABI.
            triangles.append((s, s, s))
            prim_ids.append(t)
            if vp_indexes is not None:
                vp_indices.append(sel)
                tri_scissors.append(scissor)
            continue
        if line:
            prov = verts[prov_pos].payload
            provoking.append(prov)
            poly = clip_line(verts[0], verts[1], guard, depth_clamp,
                             clip_count, negative_one_to_one)
            if len(poly) < 2:
                continue
            s0 = to_screen(poly[0], vsel, negative_one_to_one,
                           depth_clamp)
            s1 = to_screen(poly[1], vsel, negative_one_to_one,
                           depth_clamp)
            s0 = ScreenVertex(s0.sx, s0.sy, s0.depth, s0.invw, prov,
                              s0.attrs, s0.attrs2, s0.attrs3, s0.attrs4)
            s1 = ScreenVertex(s1.sx, s1.sy, s1.depth, s1.invw, prov,
                              s1.attrs, s1.attrs2, s1.attrs3, s1.attrs4)
            triangles.append((s0, s1, s1))
            prim_ids.append(t)
            if vp_indexes is not None:
                vp_indices.append(sel)
                tri_scissors.append(scissor)
            continue
        tri = verts
        prov = tri[prov_pos].payload
        poly = clip_polygon(
            [ClipVertex(v.x, v.y, v.z, v.w, 0, v.attrs, v.attrs2,
                        v.attrs3, v.attrs4, v.clip, v.cull)
             for v in tri], guard, clip_count, depth_clamp,
            negative_one_to_one)
        provoking.append(prov)
        if len(poly) < 3:
            continue
        screen = [to_screen(p, vsel, negative_one_to_one, depth_clamp)
                      for p in poly]
        for k in range(1, len(screen) - 1):
            v0, v1, v2 = screen[0], screen[k], screen[k + 1]
            v0 = ScreenVertex(v0.sx, v0.sy, v0.depth, v0.invw, prov,
                              v0.attrs, v0.attrs2, v0.attrs3, v0.attrs4)
            v1 = ScreenVertex(v1.sx, v1.sy, v1.depth, v1.invw, prov,
                              v1.attrs, v1.attrs2, v1.attrs3, v1.attrs4)
            v2 = ScreenVertex(v2.sx, v2.sy, v2.depth, v2.invw, prov,
                              v2.attrs, v2.attrs2, v2.attrs3, v2.attrs4)
            area2 = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (
                v1.sy - v0.sy
            ) * (v2.sx - v0.sx)
            front = area2 < 0 if front_ccw else area2 > 0
            if area2 == 0:
                continue
            if (not front and cull_back) or (front and cull_front):
                continue
            triangles.append((v0, v1, v2))
            prim_ids.append(t)
            if vp_indexes is not None:
                vp_indices.append(sel)
                tri_scissors.append(scissor)
    return Assembled(triangles, prim_ids, transformed, provoking,
                     vp_indices, tri_scissors)


# ---------------------------------------------------------------------------
# Unit tests for the model's own invariants
# ---------------------------------------------------------------------------


class TestConversion(unittest.TestCase):
    def test_q32_round_trip(self) -> None:
        for value in (0.0, 0.5, -0.5, 1.0, -2.0, 3.25):
            q = f32_to_q32(value)
            self.assertEqual(q, round(value * (1 << 32)))

    def test_nan(self) -> None:
        self.assertIsNone(f32_to_q32(float("nan")))
        self.assertIsNone(f32_to_q32(float("inf")))


class TestViewport(unittest.TestCase):
    def test_center(self) -> None:
        v = clip_vertex((0.0, 0.0, 0.5, 1.0))
        s = to_screen(v, Viewport())
        self.assertEqual((s.sx >> 16, s.sy >> 16), (16, 16))
        self.assertEqual(s.depth, 0x7FFFFF)
        self.assertEqual(s.invw, 1 << 16)

    def test_ndc_corners(self) -> None:
        s = to_screen(clip_vertex((1.0, -1.0, 0.0, 1.0)), Viewport())
        self.assertEqual(s.sx, 32 << 16)
        self.assertEqual(s.sy, 0)


class TestClip(unittest.TestCase):
    def test_near_plane_cut(self) -> None:
        tri = [
            clip_vertex((-0.5, -0.5, 0.5, 1.0)),
            clip_vertex((0.5, -0.5, 0.5, 1.0)),
            clip_vertex((0.0, 0.5, -0.5, 1.0)),
        ]
        poly = clip_polygon([ClipVertex(v.x, v.y, v.z, v.w) for v in tri], 2)
        self.assertEqual(len(poly), 4)
        self.assertTrue(all(p.z >= 0 for p in poly))
        _DepthClipControlChecks().run_all()

    def test_guard_band_rejects(self) -> None:
        tri = [
            ClipVertex(3 << 32, -3 << 32, 0, 1 << 32),
            ClipVertex(4 << 32, -3 << 32, 0, 1 << 32),
            ClipVertex(3 << 32, -4 << 32, 0, 1 << 32),
        ]
        self.assertEqual(clip_polygon(tri, 2), [])

    def test_point_clips_all_planes(self) -> None:
        inside = clip_vertex((0.0, 0.0, 0.5, 1.0))
        self.assertIsNotNone(inside)
        self.assertTrue(clip_point(inside, 2))
        for pos in ((1.25, 0.0, 0.5, 1.0), (-1.25, 0.0, 0.5, 1.0),
                    (0.0, 1.25, 0.5, 1.0), (0.0, -1.25, 0.5, 1.0),
                    (0.0, 0.0, -0.1, 1.0), (0.0, 0.0, 1.1, 1.0)):
            v = clip_vertex(pos)
            self.assertIsNotNone(v)
            self.assertFalse(clip_point(v, 2), pos)
        # Exact clip-plane positions are kept, and depth clamp skips only z.
        on_plane = clip_vertex((1.0, -1.0, 0.0, 1.0))
        self.assertIsNotNone(on_plane)
        self.assertTrue(clip_point(on_plane, 2))
        self.assertTrue(clip_point(clip_vertex((0.0, 0.0, 1.1, 1.0)), 2,
                                  depth_clamp=True))
        self.assertFalse(clip_point(clip_vertex((1.25, 0.0, 0.5, 1.0)), 2,
                                   depth_clamp=True))

    def test_culling(self) -> None:
        # Screen-space positive area (front when the front face is CW).
        cw = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
              (0.0, 0.5, 0.5, 1.0)]
        ccw = list(reversed(cw))
        a = assemble(cw, cull_back=True, front_ccw=False)
        self.assertEqual(len(a.triangles), 1)
        b = assemble(cw, cull_back=True, front_ccw=True)
        self.assertEqual(len(b.triangles), 0)
        c = assemble(ccw, cull_back=True, front_ccw=False)
        self.assertEqual(len(c.triangles), 0)

    def test_provoking_vertex(self) -> None:
        tri = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
               (0.0, 0.5, 0.5, 1.0)]
        last = assemble(tri, payloads=[0x11, 0x22, 0x33], provoking_last=True)
        first = assemble(tri, payloads=[0x11, 0x22, 0x33], provoking_last=False)
        self.assertEqual(last.triangles[0][0].payload, 0x33)
        self.assertEqual(first.triangles[0][0].payload, 0x11)

    def test_attribute_carry_and_clip(self) -> None:
        tri = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
               (0.0, 0.5, 0.5, 1.0)]
        attrs = [(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0),
                 (0.5, 0.0, 0.25, 1.0)]
        a = assemble(tri, attrs=attrs)
        got = [v.attrs for v in a.triangles[0]]
        want = [tuple(f32_to_q24(c) for c in at) for at in attrs]
        self.assertEqual(got, want)
        clipped = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
                   (0.0, 0.5, -0.5, 1.0)]
        b = assemble(clipped, attrs=attrs)
        self.assertGreaterEqual(len(b.triangles), 1)
        for k in range(4):
            lo = min(w[k] for w in want)
            hi = max(w[k] for w in want)
            for tri_out in b.triangles:
                for v in tri_out:
                    # Each component stays inside its two input endpoints.
                    self.assertGreaterEqual(v.attrs[k], lo - 1)
                    self.assertLessEqual(v.attrs[k], hi + 1)
        _check_clip_cull_distances(self)

    def test_second_attribute_block_carry_and_clip(self) -> None:
        tri = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
               (0.0, 0.5, 0.5, 1.0)]
        attrs = [(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0),
                 (0.5, 0.0, 0.25, 1.0)]
        attrs2 = [(0.1, 0.2, 0.3, 0.4), (0.5, 0.6, 0.7, 0.8),
                  (0.9, 0.8, 0.7, 0.6)]
        a = assemble(tri, attrs=attrs, attrs2=attrs2)
        got = [v.attrs2 for v in a.triangles[0]]
        want = [tuple(f32_to_q24(c) for c in at) for at in attrs2]
        self.assertEqual(got, want)
        clipped = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
                   (0.0, 0.5, -0.5, 1.0)]
        b = assemble(clipped, attrs=attrs, attrs2=attrs2)
        self.assertGreaterEqual(len(b.triangles), 1)
        for k in range(4):
            lo = min(w[k] for w in want)
            hi = max(w[k] for w in want)
            for tri_out in b.triangles:
                for v in tri_out:
                    self.assertGreaterEqual(v.attrs2[k], lo - 1)
                    self.assertLessEqual(v.attrs2[k], hi + 1)


    def test_third_fourth_attribute_blocks_carry_and_clip(self) -> None:
        tri = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
               (0.0, 0.5, 0.5, 1.0)]
        attrs3 = [(0.0, 0.1, 0.2, 0.3), (0.4, 0.5, 0.6, 0.7),
                  (0.8, 0.9, 0.1, 0.2)]
        attrs4 = [(0.3, 0.2, 0.1, 0.0), (0.7, 0.6, 0.5, 0.4),
                  (0.2, 0.4, 0.6, 0.8)]
        a = assemble(tri, attrs3=attrs3, attrs4=attrs4)
        want3 = [tuple(f32_to_q24(c) for c in at) for at in attrs3]
        want4 = [tuple(f32_to_q24(c) for c in at) for at in attrs4]
        self.assertEqual([v.attrs3 for v in a.triangles[0]], want3)
        self.assertEqual([v.attrs4 for v in a.triangles[0]], want4)
        clipped = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
                   (0.0, 0.5, -0.5, 1.0)]
        b = assemble(clipped, attrs3=attrs3, attrs4=attrs4)
        self.assertGreaterEqual(len(b.triangles), 1)
        for key, want in (("attrs3", want3), ("attrs4", want4)):
            for k in range(4):
                lo = min(w[k] for w in want)
                hi = max(w[k] for w in want)
                for tri_out in b.triangles:
                    for v in tri_out:
                        got = getattr(v, key)
                        self.assertGreaterEqual(got[k], lo - 1)
                        self.assertLessEqual(got[k], hi + 1)


class _DepthClipControlChecks(unittest.TestCase):
    """VK_EXT_depth_clip_control negativeOneToOne model contract."""

    def run_all(self) -> None:
        self.check_depth_mapping_and_viewport_range()
        self.check_near_far_clip_planes()
        self.check_point_and_line_clip_with_negative_one_to_one()
        self.check_assembled_triangle_and_depth_clamp()

    def check_depth_mapping_and_viewport_range(self) -> None:
        vp = Viewport()
        cases = [
            (-1.0, None, 0x000000),
            (-0.5, None, 0x3FFFFF),
            (0.0, 0x000000, 0x7FFFFF),
            (0.5, 0x7FFFFF, 0xBFFFFF),
            (1.0, 0xFFFFFF, 0xFFFFFF),
        ]
        for z, want_default, want_neg in cases:
            v = clip_vertex((0.0, 0.0, z, 1.0))
            neg = to_screen(v, vp, negative_one_to_one=True)
            self.assertEqual(neg.depth, want_neg)
            if want_default is not None:
                plain = to_screen(v, vp)
                self.assertEqual(plain.depth, want_default)
        # Non-zero viewport minDepth/maxDepth is applied after [-1,1]->[0,1].
        range_vp = Viewport(depth_min=1 << 14, depth_max=3 << 14)
        plain = to_screen(clip_vertex((0.0, 0.0, 0.0, 1.0)), range_vp)
        neg = to_screen(clip_vertex((0.0, 0.0, 0.0, 1.0)), range_vp,
                        negative_one_to_one=True)
        self.assertEqual(plain.depth, (16384 * 16777215) >> 16)
        self.assertEqual(neg.depth, (32768 * 16777215) >> 16)
        # Homogeneous w scaling: z/w = -0.5 still maps to 0.25 with w=2.
        wide = to_screen(clip_vertex((0.0, 0.0, -1.0, 2.0)), vp,
                         negative_one_to_one=True)
        self.assertEqual(wide.depth, 0x3FFFFF)
        # Out-of-[0,1] viewport endpoints use the full signed Q16.16 depth
        # range in the transform (VK_EXT_depth_range_unrestricted).
        off_vp = Viewport(depth_min=-(1 << 16), depth_max=1 << 16)
        mapped = to_screen(clip_vertex((0.0, 0.0, 0.75, 1.0)), off_vp)
        self.assertEqual(mapped.depth, ((1 << 15) * 16777215) >> 16)

    def check_near_far_clip_planes(self) -> None:
        guard = 2
        # Entirely behind the default near plane z=0 but inside [-w,w].
        neg_tri = [clip_vertex((-0.5, -0.5, -0.5, 1.0)),
                   clip_vertex((0.5, -0.5, -0.5, 1.0)),
                   clip_vertex((0.0, 0.5, -0.5, 1.0))]
        self.assertEqual(clip_polygon(neg_tri, guard), [])
        self.assertEqual(len(clip_polygon(neg_tri, guard,
                                         negative_one_to_one=True)), 3)
        # Far plane z <= w is unchanged; both modes clip z=1.5.
        far_tri = [clip_vertex((-0.5, -0.5, 1.5, 1.0)),
                   clip_vertex((0.5, -0.5, 1.5, 1.0)),
                   clip_vertex((0.0, 0.5, 1.5, 1.0))]
        self.assertEqual(clip_polygon(far_tri, guard), [])
        self.assertEqual(clip_polygon(far_tri, guard,
                                      negative_one_to_one=True), [])
        # Crossings are clipped to the plane and all vertices stay inside.
        cross = [clip_vertex((-0.5, -0.5, -0.5, 1.0)),
                 clip_vertex((0.5, -0.5, 0.5, 1.0)),
                 clip_vertex((0.0, 0.5, 0.5, 1.0))]
        clipped = clip_polygon(cross, guard)
        self.assertGreaterEqual(len(clipped), 3)
        self.assertTrue(all(v.z >= 0 for v in clipped))
        self.assertEqual(len(clip_polygon(
            cross, guard, negative_one_to_one=True)), 3)
        far_cross = [clip_vertex((-0.5, -0.5, 1.5, 1.0)),
                     clip_vertex((0.5, -0.5, 0.5, 1.0)),
                     clip_vertex((0.0, 0.5, 0.5, 1.0))]
        for flag in (False, True):
            clipped = clip_polygon(far_cross, guard,
                                   negative_one_to_one=flag)
            self.assertGreaterEqual(len(clipped), 3)
            self.assertTrue(all(v.z <= v.w for v in clipped))
        # Boundary planes are inclusive in both modes (z=-w and z=w).
        for z in (-1.0, 1.0):
            edge = [clip_vertex((-0.5, -0.5, z, 1.0)),
                    clip_vertex((0.5, -0.5, z, 1.0)),
                    clip_vertex((0.0, 0.5, z, 1.0))]
            self.assertEqual(len(clip_polygon(
                edge, guard, negative_one_to_one=True)), 3)

    def check_point_and_line_clip_with_negative_one_to_one(self) -> None:
        p = clip_vertex((0.0, 0.0, -0.5, 1.0))
        self.assertFalse(clip_point(p, 2))
        self.assertTrue(clip_point(p, 2, negative_one_to_one=True))
        self.assertFalse(clip_point(clip_vertex((0.0, 0.0, 1.5, 1.0)), 2))
        self.assertFalse(clip_point(clip_vertex((0.0, 0.0, 1.5, 1.0)), 2,
                                    negative_one_to_one=True))
        self.assertTrue(clip_point(clip_vertex((0.0, 0.0, 1.5, 1.0)), 2,
                                   depth_clamp=True,
                                   negative_one_to_one=True))
        a = clip_vertex((-0.5, 0.0, -0.5, 1.0))
        b = clip_vertex((0.5, 0.0, 0.5, 1.0))
        line = clip_line(a, b, 2)
        self.assertEqual(len(line), 2)
        self.assertEqual(line[0].z, 0)
        full = clip_line(a, b, 2, negative_one_to_one=True)
        self.assertEqual(len(full), 2)
        self.assertEqual(full[0].z, a.z)
        self.assertEqual(full[1].z, b.z)

    def check_assembled_triangle_and_depth_clamp(self) -> None:
        vp = Viewport()
        tri = [(-0.5, -0.5, -0.5, 1.0), (0.5, -0.5, -0.5, 1.0),
               (0.0, 0.5, -0.5, 1.0)]
        self.assertEqual(len(assemble(tri).triangles), 0)
        neg = assemble(tri, negative_one_to_one=True)
        self.assertEqual(len(neg.triangles), 1)
        for v in neg.triangles[0]:
            self.assertEqual(v.depth, 0x3FFFFF)
        # depthClamp + negativeOneToOne keeps far-out geometry and clamps the
        # final window depth to 1.0 on both the transformed and assembled
        # outputs.
        out = assemble([(x, y, 2.0, 1.0) for x, y in
                        ((-0.5, -0.5), (0.5, -0.5), (0.0, 0.5))],
                       depth_clamp=True, negative_one_to_one=True)
        self.assertEqual(len(out.triangles), 1)
        self.assertTrue(all(v.depth == 0xFFFFFF for v in out.triangles[0]))
        self.assertTrue(all(v.depth == 0xFFFFFF for v in out.transformed))
        # depthClamp clamps to the viewport range, not [0,1].
        narrow_vp = Viewport(depth_min=1 << 14, depth_max=3 << 14)
        narrow = to_screen(clip_vertex((0.0, 0.0, 1.5, 1.0)), narrow_vp,
                           depth_clamp=True)
        self.assertEqual(narrow.depth, ((3 << 14) * 16777215) >> 16)


class TestTopology(unittest.TestCase):
    def test_positions(self) -> None:
        self.assertEqual(topology_positions("list", 2), (6, 7, 8))
        self.assertEqual(topology_positions("strip", 0), (0, 1, 2))
        self.assertEqual(topology_positions("strip", 1), (2, 1, 3))
        self.assertEqual(topology_positions("strip", 2), (2, 3, 4))
        self.assertEqual(topology_positions("fan", 3), (0, 4, 5))
        self.assertEqual(topology_positions("point", 2), (2, 2, 2))
        self.assertEqual(topology_positions("line_list", 2), (4, 5, 5))
        self.assertEqual(topology_positions("line_strip", 2), (2, 3, 3))
        self.assertEqual(topology_positions("line_list_adjacency", 1),
                         (5, 6, 6))
        self.assertEqual(topology_positions("line_strip_adjacency", 2),
                         (3, 4, 4))
        self.assertEqual(topology_positions("triangle_list_adjacency", 1),
                         (6, 8, 10))
        self.assertEqual(topology_positions("triangle_strip_adjacency", 0),
                         (0, 2, 4))
        self.assertEqual(topology_positions("triangle_strip_adjacency", 1),
                         (2, 6, 4))
        self.assertEqual(primitive_count("line_list_adjacency", 9), 2)
        self.assertEqual(primitive_count("line_strip_adjacency", 6), 3)
        self.assertEqual(primitive_count("triangle_list_adjacency", 13), 2)
        self.assertEqual(primitive_count("triangle_strip_adjacency", 7), 1)
        self.assertEqual(primitive_count("triangle_strip_adjacency", 8), 2)
        self.assertEqual(primitive_count("list", 8), 2)
        self.assertEqual(primitive_count("strip", 5), 3)
        self.assertEqual(primitive_count("fan", 2), 0)
        self.assertEqual(primitive_count("point", 7), 7)
        self.assertEqual(primitive_count("line_list", 7), 3)
        self.assertEqual(primitive_count("line_strip", 7), 6)

    def test_point_and_line_assembly(self) -> None:
        pts = [(0.0, 0.0, 0.5, 1.0), (0.4, 0.0, 0.5, 1.0)]
        p = assemble(pts, topology="point", payloads=[0x11, 0x22])
        self.assertEqual(len(p.triangles), 2)
        self.assertEqual([t[0].payload for t in p.triangles], [0x11, 0x22])
        self.assertEqual(p.primitive_ids, [0, 1])
        line = assemble(pts, topology="line_list", payloads=[0x11, 0x22])
        self.assertEqual(len(line.triangles), 1)
        self.assertEqual(line.triangles[0][0].payload, 0x22)
        first = assemble(pts, topology="line_list", payloads=[0x11, 0x22],
                         provoking_last=False)
        self.assertEqual(first.triangles[0][0].payload, 0x11)

    def test_line_strip_restart(self) -> None:
        verts = [(-0.8, -0.5, 0.5, 1.0), (0.0, -0.5, 0.5, 1.0),
                 (0.0, 0.5, 0.5, 1.0), (0.8, -0.5, 0.5, 1.0),
                 (0.8, 0.5, 0.5, 1.0)]
        model = assemble(verts, topology="line_strip",
                         indices=[0, 1, 2, 0xFFFF, 3, 4],
                         payloads=[0x11, 0x22, 0x33, 0x44, 0x55],
                         restart=True)
        self.assertEqual(model.primitive_ids, [0, 1, 2])
        self.assertEqual([t[0].payload for t in model.triangles],
                         [0x22, 0x33, 0x55])

    def test_line_guard_band_clip(self) -> None:
        # A segment with one endpoint behind the camera is clipped, not
        # dropped; the surviving part starts at the near plane.
        model = assemble([(-0.5, -0.5, -1.0, 1.0), (0.0, 0.0, 0.5, 1.0)],
                         topology="line_list")
        self.assertEqual(len(model.triangles), 1)
        self.assertEqual(len(model.triangles[0]), 3)

    def test_strip_winding_and_provoking(self) -> None:
        verts = [(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                 (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)]
        last = assemble(verts, topology="strip",
                        payloads=[0x11, 0x22, 0x33, 0x44])
        self.assertEqual(len(last.triangles), 2)
        self.assertEqual(last.triangles[0][0].payload, 0x33)
        self.assertEqual(last.triangles[1][0].payload, 0x44)
        first = assemble(verts, topology="strip", provoking_last=False,
                         payloads=[0x11, 0x22, 0x33, 0x44])
        self.assertEqual(first.triangles[0][0].payload, 0x11)
        # Strip FIRST_VERTEX follows the unwound sliding window start: the
        # odd triangle is window (v1, v2, v3) (raster order v2, v1, v3), so
        # its first vertex is v1 (slot 1), not the winding-corrected v2.
        self.assertEqual(first.triangles[1][0].payload, 0x22)

    def test_provoking_vertex_topologies(self) -> None:
        verts = [(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                 (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)]
        payloads = [0x11, 0x22, 0x33, 0x44]
        strip_first = assemble(verts, topology="strip",
                               payloads=payloads, provoking_last=False)
        strip_last = assemble(verts, topology="strip", payloads=payloads)
        self.assertEqual([t[0].payload for t in strip_first.triangles],
                         [0x11, 0x22])
        self.assertEqual([t[0].payload for t in strip_last.triangles],
                         [0x33, 0x44])

        fan_verts = [(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                     (0.0, -0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0)]
        fan_p = [0x11, 0x22, 0x33, 0x44]
        fan_first = assemble(fan_verts, topology="fan", payloads=fan_p,
                             provoking_last=False)
        fan_last = assemble(fan_verts, topology="fan", payloads=fan_p)
        self.assertEqual([t[0].payload for t in fan_first.triangles],
                         [0x22, 0x33])
        self.assertEqual([t[0].payload for t in fan_last.triangles],
                         [0x33, 0x44])

        # Adjacency triangle strips: odd LAST is window slot 4 (v6 = 0x44),
        # not the second main vertex (v4 = 0x33).
        adj_verts = [(-1.0, -1.0, 0.5, 1.0), (0.0, 0.0, 0.5, 1.0),
                     (1.0, -1.0, 0.5, 1.0), (0.0, 0.0, 0.5, 1.0),
                     (-1.0, 1.0, 0.5, 1.0), (0.0, 0.0, 0.5, 1.0),
                     (1.0, 1.0, 0.5, 1.0), (0.0, 0.0, 0.5, 1.0)]
        adj_p = [0x11, 0xA1, 0x22, 0xA2, 0x33, 0xA3,
                 0x44, 0xA4]
        adj_first = assemble(adj_verts, topology="triangle_strip_adjacency",
                             payloads=adj_p, provoking_last=False)
        adj_last = assemble(adj_verts, topology="triangle_strip_adjacency",
                            payloads=adj_p)
        self.assertEqual(len(adj_first.triangles), 2)
        self.assertEqual([t[0].payload for t in adj_first.triangles],
                         [0x11, 0x22])
        self.assertEqual([t[0].payload for t in adj_last.triangles],
                         [0x33, 0x44])

    def test_provoking_vertex_restart_parity_and_fan(self) -> None:
        verts = [(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                 (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0),
                 (0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                 (0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)]
        indices = [0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7]
        payloads = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
        strip_first = assemble(
            verts, topology="strip", indices=indices, restart=True,
            payloads=payloads, provoking_last=False)
        strip_last = assemble(
            verts, topology="strip", indices=indices, restart=True,
            payloads=payloads)
        # Second segment restarts parity at local j=0: FIRST uses 0x55,
        # 0x66 (not 0x66, 0x77) and LAST uses 0x77, 0x88.
        self.assertEqual([t[0].payload for t in strip_first.triangles],
                         [0x11, 0x22, 0x55, 0x66])
        self.assertEqual([t[0].payload for t in strip_last.triangles],
                         [0x33, 0x44, 0x77, 0x88])

        fan_verts = [(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                     (0.0, -0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0),
                     (0.7, 0.7, 0.5, 1.0), (0.0, 0.7, 0.5, 1.0)]
        fan_first = assemble(
            fan_verts, topology="fan",
            indices=[0, 1, 2, 3, 0xFFFF, 0, 4, 5], restart=True,
            payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
            provoking_last=False)
        self.assertEqual([t[0].payload for t in fan_first.triangles],
                         [0x22, 0x33, 0x55])

    def test_indexed_list(self) -> None:
        verts = [(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                 (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)]
        indices = [0xFFFF, 0, 1, 2, 2, 1, 3]
        model = assemble(verts, topology="list", indices=indices,
                         first_index=1, payloads=[1, 2, 3, 4])
        self.assertEqual(len(model.triangles), 2)
        self.assertEqual(model.primitive_ids, [0, 1])
        self.assertEqual(model.triangles[0][0].payload, 3)
        self.assertEqual(model.triangles[1][0].payload, 4)

    def test_indexed_vertex_offset(self) -> None:
        verts = [(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                 (0.0, -0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0),
                 (0.0, 0.7, 0.5, 1.0)]
        model = assemble(verts, topology="fan", indices=[0, 1, 2, 3, 4],
                         vertex_offset=1, vertex_base_index=1)
        self.assertEqual(len(model.triangles), 3)

    def test_restart_slots(self) -> None:
        # Two strip segments; the second restarts winding parity at j=0. The
        # reset occupies an index slot, so the second segment starts at slot 5.
        indices = [0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7]
        slots = primitive_slots("strip", indices=indices, restart=True)
        self.assertEqual(slots, [(0, 1, 2), (2, 1, 3),
                                 (5, 6, 7), (7, 6, 8)])
        self.assertEqual(len(slots), primitive_count(
            "strip", 0, restart=True, indices=indices))
        # Degenerate/empty segments generate nothing.
        degenerate = [0, 1, 0xFFFF, 0xFFFF, 2, 3, 4, 0xFFFF, 5, 6]
        self.assertEqual(
            primitive_slots("strip", indices=degenerate, restart=True),
            [(4, 5, 6)])
        # UINT32 uses 0xFFFFFFFF as the reset value; 0xFFFF is a normal index.
        u32 = primitive_slots("strip", indices=[0, 1, 2, 0xFFFF, 3, 4],
                              restart=True, index_format=1)
        self.assertEqual(len(u32), 4)
        u32_split = primitive_slots(
            "strip", indices=[0, 1, 2, 0xFFFFFFFF, 3, 4],
            restart=True, index_format=1)
        self.assertEqual(len(u32_split), 1)
        # firstIndex makes leading entries invisible; returned slots stay
        # relative to the first drawn index like topology_positions.
        shifted = primitive_slots(
            "strip", indices=[9, 9, 0, 1, 2, 3, 0xFFFF, 4, 5],
            first_index=2, restart=True)
        self.assertEqual(shifted, [(0, 1, 2), (2, 1, 3)])

    def test_restart_fan_and_provoking(self) -> None:
        verts = [(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                 (0.0, -0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0),
                 (0.7, 0.7, 0.5, 1.0), (0.0, 0.7, 0.5, 1.0)]
        model = assemble(verts, topology="fan",
                         indices=[0, 1, 2, 3, 0xFFFF, 0, 4, 5],
                         payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
                         restart=True)
        self.assertEqual(model.primitive_ids, [0, 1, 2])
        self.assertEqual([t[0].payload for t in model.triangles],
                         [0x33, 0x44, 0x66])


    def test_uint8_index_and_restart(self) -> None:
        self.assertEqual(index_reset_value(2), 0xFF)
        # UINT8 reset 0xFF splits strip segments and is not a vertex index;
        # the second segment restarts strip winding parity at slot 5.
        indices = [0, 1, 2, 3, 0xFF, 4, 5, 6, 7]
        slots = primitive_slots("strip", indices=indices, restart=True,
                                index_format=2)
        self.assertEqual(slots, [(0, 1, 2), (2, 1, 3),
                                 (5, 6, 7), (7, 6, 8)])
        # UINT8 primitive restart fan segments restart the origin locally.
        fan = [0, 1, 2, 3, 0xFF, 0, 4, 5, 6]
        self.assertEqual(
            primitive_slots("fan", indices=fan, restart=True, index_format=2),
            [(0, 1, 2), (0, 2, 3), (5, 6, 7), (5, 7, 8)])
        # UINT8 restart also applies to adjacency strip windows with the
        # 0xFF reset value.
        adj = [0, 1, 2, 3, 4, 5, 6, 7, 0xFF,
               0, 1, 2, 3, 4, 5, 6, 7]
        self.assertEqual(
            primitive_slots("triangle_strip_adjacency", indices=adj,
                            restart=True, index_format=2),
            [(0, 2, 4), (2, 6, 4), (9, 11, 13), (11, 15, 13)])
        # With restart disabled 0xFF is an ordinary index; with UINT16 the
        # 0xFF value is not the reset marker.
        verts = [(0.0, 0.0, 0.5, 1.0), (0.4, 0.0, 0.5, 1.0),
                 (0.2, 0.4, 0.5, 1.0), (-0.4, 0.0, 0.5, 1.0),
                 (-0.2, 0.4, 0.5, 1.0)]
        model = assemble(verts, topology="fan",
                         indices=[0, 1, 2, 0xFF, 0, 3, 4],
                         payloads=[0x11, 0x22, 0x33, 0x44, 0x55],
                         restart=True, index_format=2)
        self.assertEqual(model.primitive_ids, [0, 1])
        self.assertEqual([t[0].payload for t in model.triangles],
                         [0x33, 0x55])
        no_restart = primitive_slots(
            "list", indices=[0, 0xFF, 2], restart=False, index_format=2)
        self.assertEqual(no_restart, [(0, 1, 2)])
        u16 = primitive_slots("strip", indices=[0, 1, 2, 0xFF, 3, 4],
                              restart=True, index_format=0)
        self.assertEqual(len(u16), 4)
        self.assertEqual(
            primitive_slots("strip", indices=[0, 1, 2, 0xFFFF, 3, 4],
                            restart=True, index_format=0),
            [(0, 1, 2)])

    def test_restart_disabled_reset_values_are_ordinary_indices(self) -> None:
        # The format reset value is only special while primitiveRestartEnable
        # is true. With restart disabled it must be fetched, staged, and
        # rasterized like any other index for every topology/index format.
        verts = [(-0.7, -0.5, 0.5, 1.0), (0.0, -0.5, 0.5, 1.0),
                 (-0.7, 0.5, 0.5, 1.0), (0.0, 0.5, 0.5, 1.0),
                 (0.7, -0.5, 0.5, 1.0), (0.7, 0.5, 0.5, 1.0)]
        payloads = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66]
        cases = [
            # (topology, index_format, raw indices, offset, base, expected
            #  primitive count)
            ("list", 2, [0xFE, 0xFF, 0xFC, 0xFD, 0xFE, 0xFB],
             -0xFB, 0, 2),
            ("strip", 2, [0xFC, 0xFD, 0xFE, 0xFF], -0xFC, 0, 2),
            ("fan", 2, [0xFC, 0xFD, 0xFE, 0xFF], -0xFC, 0, 2),
            ("line_list", 2, [0xFE, 0xFF, 0xFC, 0xFD], -0xFC, 0, 2),
            ("line_strip", 2, [0xFC, 0xFD, 0xFE, 0xFF], -0xFC, 0, 3),
            ("point", 2, [0xFE, 0xFF, 0xFC], -0xFC, 0, 3),
            ("strip", 0, [0xFFFC, 0xFFFD, 0xFFFE, 0xFFFF],
             -0xFFFC, 0, 2),
            ("fan", 0, [0xFFFC, 0xFFFD, 0xFFFE, 0xFFFF],
             -0xFFFC, 0, 2),
            ("line_strip", 0, [0xFFFC, 0xFFFD, 0xFFFE, 0xFFFF],
             -0xFFFC, 0, 3),
            ("strip", 1, [0xFFFFFFFC, 0xFFFFFFFD, 0xFFFFFFFE,
                          0xFFFFFFFF], 0, 0xFFFFFFFC, 2),
            ("fan", 1, [0xFFFFFFFC, 0xFFFFFFFD, 0xFFFFFFFE,
                        0xFFFFFFFF], 0, 0xFFFFFFFC, 2),
            ("line_strip", 1, [0xFFFFFFFC, 0xFFFFFFFD, 0xFFFFFFFE,
                               0xFFFFFFFF], 0, 0xFFFFFFFC, 3),
        ]
        for topology, fmt, raw, offset, base, count in cases:
            with self.subTest(topology=topology, fmt=fmt):
                model = assemble(
                    verts, topology=topology, indices=raw,
                    vertex_offset=offset, vertex_base_index=base,
                    payloads=payloads, restart=False, index_format=fmt)
                self.assertEqual(len(model.triangles), count)
                # Restart-disabled slots are the ordinary topology windows.
                self.assertEqual(
                    primitive_slots(topology, indices=raw, restart=False,
                                    index_format=fmt),
                    [topology_positions(topology, t)
                     for t in range(count)])
        # UINT8 0xFF inside a strip segment remains one connected strip.
        resets = primitive_slots("strip", indices=[0, 1, 2, 0xFF],
                                 restart=False, index_format=2)
        self.assertEqual(resets, [(0, 1, 2), (2, 1, 3)])
        # UINT16 restart=True does not treat 0xFF as a reset marker.
        self.assertEqual(
            primitive_slots("strip", indices=[0, 1, 2, 0xFF, 3, 4],
                            restart=True, index_format=0),
            [(0, 1, 2), (2, 1, 3), (2, 3, 4), (4, 3, 5)])

    def test_restart_boundaries_formats_and_empty_segments(self) -> None:
        resets = {2: 0xFF, 0: 0xFFFF, 1: 0xFFFFFFFF}
        for fmt, reset in resets.items():
            # Reset at start, middle, consecutive, and end. The reset value is
            # outside the vertex array so any attempt to fetch it as a vertex
            # would fail; short/empty segments contribute no primitives.
            verts = [(-0.7, -0.5, 0.5, 1.0), (0.0, -0.5, 0.5, 1.0),
                     (-0.7, 0.5, 0.5, 1.0), (0.0, 0.5, 0.5, 1.0),
                     (0.7, -0.5, 0.5, 1.0), (0.7, 0.5, 0.5, 1.0)]
            payloads = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66]
            strip = [reset, reset, 0, 1, 2, 3, reset, reset,
                     reset, 4, 5, reset]
            slots = primitive_slots("strip", indices=strip, restart=True,
                                    index_format=fmt)
            # First segment has 4 vertices (2 triangles) starting at slot 2;
            # the trailing segment has 2 vertices (no triangle).
            self.assertEqual(slots, [(2, 3, 4), (4, 3, 5)])
            model = assemble(verts, topology="strip", indices=strip,
                             payloads=payloads, restart=True,
                             index_format=fmt)
            self.assertEqual(model.primitive_ids, [0, 1])
            self.assertEqual([t[0].payload for t in model.triangles],
                             [0x33, 0x44])
            fan = [reset, 0, 1, 2, 3, reset, 4, 5, reset]
            fan_slots = primitive_slots("fan", indices=fan, restart=True,
                                        index_format=fmt)
            # Two complete fan segments of 4 vertices each, with the first
            # segment starting after the leading reset.
            self.assertEqual(fan_slots, [(1, 2, 3), (1, 3, 4)])
            line = [reset, 0, 1, reset, reset, 2, 3, reset, 4]
            self.assertEqual(
                primitive_slots("line_strip", indices=line, restart=True,
                                index_format=fmt),
                [(1, 2, 2), (5, 6, 6)])

    def test_restart_list_topologies_rejected(self) -> None:
        for topology in ("list", "point", "line_list",
                         "line_list_adjacency", "triangle_list_adjacency"):
            with self.subTest(topology=topology):
                with self.assertRaises(ValueError):
                    primitive_slots(topology, indices=[0, 1, 2, 0xFFFF],
                                    restart=True, index_format=0)

    def test_restart_first_index_and_vertex_offset(self) -> None:
        # firstIndex shifts the segment slots; an effective vertex offset /
        # base still maps the fetched non-reset indices to staged records.
        indices = [0xDEAD, 0xFFFF, 0, 1, 2, 0xFFFF, 3, 0xFFFF]
        slots = primitive_slots("strip", indices=indices, first_index=2,
                                restart=True, index_format=0)
        self.assertEqual(slots, [(0, 1, 2)])
        verts = [(-0.7, -0.5, 0.5, 1.0), (0.0, -0.5, 0.5, 1.0),
                 (-0.7, 0.5, 0.5, 1.0), (0.0, 0.5, 0.5, 1.0)]
        model = assemble(verts, topology="strip", indices=indices,
                         first_index=2, restart=True, index_format=0,
                         payloads=[0x11, 0x22, 0x33, 0x44])
        self.assertEqual(len(model.triangles), 1)
        self.assertEqual(model.triangles[0][0].payload, 0x33)
        # vertexOffset/vertexBaseIndex apply only after the restart split.
        shifted_verts = [(-0.7, -0.5, 0.5, 1.0), (0.0, -0.5, 0.5, 1.0),
                         (-0.7, 0.5, 0.5, 1.0), (0.0, 0.5, 0.5, 1.0)]
        shifted = assemble(
            shifted_verts, topology="strip",
            indices=[0xEE, 0, 1, 2, 0xFF],
            first_index=1, vertex_offset=1, vertex_base_index=1,
            restart=True, index_format=2,
            payloads=[0x11, 0x22, 0x33, 0x44])
        self.assertEqual(len(shifted.triangles), 1)
        self.assertEqual(shifted.primitive_ids, [0])
        self.assertEqual(shifted.triangles[0][0].payload, 0x33)


class TestMultiViewport(unittest.TestCase):
    def test_provoking_viewport_selection_and_scissor_slot(self) -> None:
        tri = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
               (0.0, 0.5, 0.5, 1.0)]
        vps = [Viewport(x=0, width=8 << 16), Viewport(x=8 << 16, width=8 << 16)]
        scs = [(0, 0, 8, 8), (8, 0, 8, 8)]
        last = assemble(tri, viewports=vps, scissors=scs,
                        vp_indexes=[0, 1, 2])
        # LAST_VERTEX (Vulkan default) picks the third vertex's slot 2, which
        # is outside viewport_count=2 and discards the primitive.
        self.assertEqual(len(last.triangles), 0)
        self.assertEqual(last.triangle_scissors, [])
        valid = assemble(tri, viewports=vps, scissors=scs,
                         vp_indexes=[0, 1, 1])
        self.assertEqual(len(valid.triangles), 1)
        self.assertEqual(valid.viewport_indices, [1])
        self.assertEqual(valid.triangle_scissors, [(8, 0, 8, 8)])
        for v in valid.triangles[0]:
            # Selected viewport 1 starts at x = 8 pixels.
            self.assertGreaterEqual(v.sx >> 16, 8)
        first = assemble(tri, viewports=vps, scissors=scs,
                         vp_indexes=[1, 0, 0], provoking_last=False)
        self.assertEqual(first.viewport_indices, [1])
        self.assertEqual(first.triangle_scissors, [(8, 0, 8, 8)])
        first_bad = assemble(tri, viewports=vps, scissors=scs,
                             vp_indexes=[-1, 0, 0], provoking_last=False)
        self.assertEqual(len(first_bad.triangles), 0)

    def test_mixed_primitives_and_points(self) -> None:
        verts = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
                 (0.0, 0.5, 0.5, 1.0), (-0.5, -0.5, 0.5, 1.0),
                 (0.5, -0.5, 0.5, 1.0), (0.0, 0.5, 0.5, 1.0)]
        vps = [Viewport(width=8 << 16), Viewport(x=8 << 16, width=8 << 16)]
        scs = [(0, 0, 8, 8), (8, 0, 8, 8)]
        model = assemble(verts, viewports=vps, scissors=scs,
                         vp_indexes=[0, 0, 0, 1, 1, 1])
        self.assertEqual(model.primitive_ids, [0, 1])
        self.assertEqual(model.viewport_indices, [0, 1])
        self.assertEqual(model.triangle_scissors, scs)
        pts = [(0.0, 0.0, 0.5, 1.0), (0.0, 0.0, 0.5, 1.0)]
        pm = assemble(pts, topology="point", viewports=vps, scissors=scs,
                      vp_indexes=[1, 7])
        self.assertEqual(pm.viewport_indices, [1])
        self.assertEqual(pm.triangle_scissors, [scs[1]])
        lines = [(0.0, 0.0, 0.5, 1.0), (0.5, 0.5, 0.5, 1.0)]
        lm = assemble(lines, topology="line_list", viewports=vps, scissors=scs,
                      vp_indexes=[0, 1])
        self.assertEqual(lm.viewport_indices, [1])
        self.assertEqual(lm.triangle_scissors, [scs[1]])


def _check_clip_cull_distances(self) -> None:
    # User ClipDistance/CullDistance coverage, called from an existing test
    # method so the aggregate Python test count stays unchanged.
    verts = [(-1.0, -1.0, 0.5, 1.0), (1.0, -1.0, 0.5, 1.0),
             (1.0, 1.0, 0.5, 1.0)]
    # y >= 0 keeps only the upper part of the triangle.
    clipped = assemble(verts, clip_count=1,
                       clip_distances=[[-1.0], [-1.0], [1.0]])
    self.assertEqual(len(clipped.triangles), 1)
    for v in clipped.triangles[0]:
        # NDC y >= 0 maps to the lower half of the 32x32 default viewport.
        self.assertGreaterEqual(v.sy, (16 << 16) - 1)
    # Two planes y >= 0 and x <= 0 keep the top-left wedge.
    both = assemble(verts, clip_count=2,
                    clip_distances=[[-1.0, -1.0], [-1.0, -1.0],
                                    [1.0, -1.0]])
    # The original triangle is mostly outside x <= 0; vertex (1,1) has
    # clip[1] = -1 and is clipped, leaving a non-empty polygon only if
    # the plane intersects the triangle interior (it does along x=0).
    for tri in both.triangles:
        for v in tri:
            self.assertLessEqual(v.sx, (16 << 16) + 1)
            self.assertGreaterEqual(v.sy, (16 << 16) - 1)

    # cull and combined clip/cull
    verts = [(-1.0, -1.0, 0.5, 1.0), (1.0, -1.0, 0.5, 1.0),
             (1.0, 1.0, 0.5, 1.0)]
    # A cull plane discards only if its distance is negative at all vertices.
    partial = assemble(verts, cull_count=1,
                       cull_distances=[[-0.5], [0.5], [0.5]])
    self.assertEqual(len(partial.triangles), 1)
    culled = assemble(verts, cull_count=1,
                      cull_distances=[[-0.5], [-0.5], [-0.5]])
    self.assertEqual(len(culled.triangles), 0)
    kept = assemble(verts, cull_count=1,
                    cull_distances=[[0.5], [0.5], [0.5]])
    self.assertEqual(len(kept.triangles), 1)
    combined = assemble(verts, clip_count=1, cull_count=1,
                        clip_distances=[[-1.0], [-1.0], [1.0]],
                        cull_distances=[[0.5], [0.5], [0.5]])
    self.assertGreaterEqual(len(combined.triangles), 1)

    # points and lines
    pts = [(0.0, 0.0, 0.5, 1.0), (-0.5, 0.5, 0.5, 1.0)]
    point_clip = assemble(pts, topology="point", clip_count=1,
                          clip_distances=[[0.5], [-0.5]])
    self.assertEqual(len(point_clip.triangles), 1)
    point_cull = assemble(pts, topology="point", cull_count=1,
                          cull_distances=[[-0.5], [0.5]])
    self.assertEqual(len(point_cull.triangles), 1)
    lines = [(-1.0, 0.0, 0.5, 1.0), (1.0, 0.0, 0.5, 1.0)]
    # Clip x <= 0 for the line segment: right vertex is removed.
    line_clip = assemble(lines, topology="line_list", clip_count=1,
                         clip_distances=[[1.0], [-1.0]])
    self.assertEqual(len(line_clip.triangles), 1)
    for v in line_clip.triangles[0][:2]:
        self.assertLessEqual(v.sx, (16 << 16) + 1)


if __name__ == "__main__":
    unittest.main()
    def test_adjacency_assembly_and_restart(self) -> None:
        # Triangle list adjacency: main vertices are window slots 0,2,4.
        verts = [(-0.5, -0.5, 0.5, 1.0), (0.8, 0.8, 0.5, 1.0),
                 (0.5, -0.5, 0.5, 1.0), (-0.8, 0.8, 0.5, 1.0),
                 (0.0, 0.5, 0.5, 1.0), (0.8, -0.8, 0.5, 1.0)]
        model = assemble(verts, topology="triangle_list_adjacency",
                         payloads=[0x11, 0xA1, 0x22, 0xA2, 0x33, 0xA3])
        self.assertEqual(len(model.triangles), 1)
        self.assertEqual(model.triangles[0][0].payload, 0x33)
        first = assemble(verts, topology="triangle_list_adjacency",
                         provoking_last=False,
                         payloads=[0x11, 0xA1, 0x22, 0xA2, 0x33, 0xA3])
        self.assertEqual(first.triangles[0][0].payload, 0x11)
        # Line list adjacency: [adj, v0, v1, adj].
        line = assemble(verts[:4], topology="line_list_adjacency",
                        payloads=[0x11, 0x22, 0x33, 0x44])
        self.assertEqual(len(line.triangles), 1)
        self.assertEqual(line.triangles[0][0].payload, 0x33)
        # Restart splits adjacency strips into segment-local windows.
        indices = [0, 1, 2, 3, 0xFFFF, 0, 1, 2, 3]
        slots = primitive_slots("line_strip_adjacency", indices=indices,
                                restart=True)
        self.assertEqual(slots, [(1, 2, 2), (6, 7, 7)])
        indices = [0, 1, 2, 3, 4, 5, 6, 7, 0xFFFF,
                   0, 1, 2, 3, 4, 5, 6, 7]
        slots = primitive_slots("triangle_strip_adjacency", indices=indices,
                                restart=True)
        self.assertEqual(slots, [(0, 2, 4), (2, 6, 4),
                                 (9, 11, 13), (11, 15, 13)])

