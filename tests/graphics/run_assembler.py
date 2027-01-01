#!/usr/bin/env python3
"""Directed RTL test for the G6.1 primitive assembler + rasterizer.

Runs one ``aurora_sim`` script that exercises the ``A`` (assemble + raster)
command for: front/back culling under both Vulkan front-face conventions, a
triangle crossing the near plane, a triangle outside the guard band, a
partially guard-band-clipped triangle, and first/last provoking-vertex
payloads.

The packed triangle records, transformed vertices and fragment stream are
compared word-for-word / pixel-for-pixel against the integer reference model
in ``tests/test_primitive_assembler_model.py`` and the independent rasterizer
model in ``tests/test_rasterizer_model.py``.  G6.2d adds derivative cases: the
model checks the second 64-byte line (ddx/ddy) including a one-pixel quad whose
neighbours are helper invocations.

Usage: PYTHONPATH=sw:tests python3 tests/graphics/run_assembler.py [--sim PATH]
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_primitive_assembler_model import (  # noqa: E402
    Assembled,
    ScreenVertex,
    Viewport,
    assemble,
    primitive_count,
)
from test_rasterizer_model import (  # noqa: E402
    Vertex,
    fragment_derivative_words,
    fragment_words,
    rasterize,
)

WIDTH = 32
HEIGHT = 32

CODE = 0x0000
CONST = 0x0800
VERTEX_IN = 0x1000
VERTEX_CASE_STRIDE = 0x300  # 19 cases must clear PRIM_COUNT at 0x3000
PRIM_COUNT = 0x3000
FRAG_COUNT = 0x3004
# Index records live between the vertex-input cases and TV_BASE so later jobs
# writing triangle records at TRI_BASE cannot overwrite a pending case's
# index buffer (the simulator memory persists across A jobs).
INDEX_BASE = 0x18000
INDEX_CASE_STRIDE = 0x100
TRI_BASE = 0x30000
TV_BASE = 0x20000
FRAG_BASE = 0x40000
IMAGE_BYTES = FRAG_BASE + (24 * WIDTH * HEIGHT * 64)

EXIT_WORD = 0x30C0000000000000
IN_STRIDE = 64
PAYLOAD_OFFSET = 16
ATTR_OFFSET = 32
M32 = 0xFFFFFFFF

VP = Viewport(width=WIDTH << 16, height=HEIGHT << 16)


def image_vertex(record: tuple[float, float, float, float], payload: int,
                 attrs: tuple[float, float, float, float] | None = None,
                 attr_offset: int = ATTR_OFFSET,
                 attrs2: tuple[float, float, float, float] | None = None,
                 attr2_offset: int = 0) -> bytes:
    raw = bytearray(IN_STRIDE)
    struct.pack_into("<4fI", raw, 0, *record, payload)
    if attrs is not None:
        struct.pack_into("<4f", raw, attr_offset, *attrs)
    if attrs2 is not None:
        struct.pack_into("<4f", raw, attr2_offset, *attrs2)
    return bytes(raw)


def record_words(v: ScreenVertex, prim: int, interp: bool) -> list[int]:
    if interp:
        return [v.sx & M32, v.sy & M32, v.depth, v.invw,
                v.attrs[0] & M32, v.attrs[1] & M32,
                v.attrs[2] & M32, v.attrs[3] & M32]
    return [v.sx & M32, v.sy & M32, v.depth, v.invw, v.payload, prim, 0, 0]


def attr2_words(v: ScreenVertex) -> list[int]:
    return [v.attrs2[0] & M32, v.attrs2[1] & M32,
            v.attrs2[2] & M32, v.attrs2[3] & M32]


def tri_bytes(model: Assembled, index: int, interp: bool = False,
              interp2: bool = False) -> bytes:
    tri = model.triangles[index]
    prim = model.primitive_ids[index]
    if not interp2:
        out = bytearray(128)
        for k, v in enumerate(tri):
            out[k * 32 : k * 32 + 32] = struct.pack(
                "<8I", *record_words(v, prim, interp))
        if interp:
            trailer = [tri[0].payload, prim, 0, 0, 0, 0, 0, 0]
            out[96:128] = struct.pack("<8I", *trailer)
        return bytes(out)
    # Extended 192-byte layout: base records at 0/32/64, the second block at
    # 96/112/128, and the flat payload/primitive trailer at 144.
    out = bytearray(192)
    for k, v in enumerate(tri):
        out[k * 32 : k * 32 + 32] = struct.pack(
            "<8I", *record_words(v, prim, True))
        out[96 + k * 16 : 96 + k * 16 + 16] = struct.pack(
            "<4I", *attr2_words(v))
    out[144:176] = struct.pack(
        "<8I", tri[0].payload, prim, 0, 0, 0, 0, 0, 0)
    return bytes(out)


def tv_bytes(model: Assembled, count: int) -> bytes:
    out = bytearray(count * 32)
    for i in range(count):
        v = model.transformed[i]
        out[i * 32 : i * 32 + 32] = struct.pack(
            "<4I4I", v.sx & M32, v.sy & M32, v.depth, v.invw, 0, 0, 0, 0
        )
    return bytes(out)


def model_fragments(model: Assembled,
                    scissor: tuple[int, int, int, int] | None = None,
                    interp: bool = False,
                    interp2: bool = False,
                    modes: tuple[int, int] = (0, 0),
                    derivatives: bool = False,
                    prim_kind: int = 0,
                    point_size: int = 1 << 16,
                    line_width: int = 1 << 16,
                    ) -> tuple[list[tuple[int, int, int]], list[list[int]]]:
    verts = [
        (Vertex(sx=a.sx, sy=a.sy, depth=a.depth, invw=a.invw,
                color=a.payload, attrs=a.attrs, attrs2=a.attrs2),
         Vertex(sx=b.sx, sy=b.sy, depth=b.depth, invw=b.invw,
                color=b.payload, attrs=b.attrs, attrs2=b.attrs2),
         Vertex(sx=c.sx, sy=c.sy, depth=c.depth, invw=c.invw,
                color=c.payload, attrs=c.attrs, attrs2=c.attrs2))
        for a, b, c in model.triangles
    ]
    result = rasterize(verts, WIDTH, HEIGHT, scissor=scissor,
                       interpolate=interp, interpolate2=interp2,
                       varying_modes=modes, derivatives=derivatives,
                       prim_kind=prim_kind, point_size=point_size,
                       line_width=line_width)
    frags = [(f.x, f.y, model.primitive_ids[f.tri]) for f in result.fragments]
    records = []
    for f in result.fragments:
        words = fragment_words(f)
        if derivatives:
            words += fragment_derivative_words(f)
        words[7] = model.primitive_ids[f.tri]
        records.append(words)
    return frags, records


def read_u32(path: str) -> int:
    return struct.unpack("<I", open(path, "rb").read())[0]


def check(name: str, cond: bool, detail: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build/obj_dir/aurora_sim")))
    ap.add_argument("--out", default=os.path.join(ROOT, "build/assembler"))
    ap.add_argument("--max-cycles", default="4000000")
    args = ap.parse_args()
    if not os.access(args.sim, os.X_OK):
        print(f"skip: simulator {args.sim} is not executable")
        return 77
    os.makedirs(args.out, exist_ok=True)

    cw = [(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0), (0.0, 0.5, 0.5, 1.0)]
    ccw = list(reversed(cw))
    cases = [
        dict(name="cull_back_cw", verts=cw, cull_back=True, front_ccw=False),
        dict(name="cull_back_ccw", verts=cw, cull_back=True, front_ccw=True),
        dict(name="cull_front_ccw", verts=cw, cull_front=True, front_ccw=True),
        dict(name="near_cross", verts=[
            (-0.5, -0.5, 0.5, 1.0),
            (0.5, -0.5, 0.5, 1.0),
            (0.0, 0.5, -0.5, 1.0),
        ]),
        dict(name="far_cross", verts=[
            (-0.5, -0.5, 1.5, 1.0),
            (0.5, -0.5, 1.5, 1.0),
            (0.0, 0.5, 0.5, 1.0),
        ]),
        # VK_EXT_depth_clip_control negativeOneToOne: z=-0.5 is clipped by
        # the default near plane z>=0 but kept with depth 0.25 when the near
        # plane is z>=-w and NDC z [-1,1] maps to [0,1].
        dict(name="depth_clip_neg_inside", topology="list",
             negative_one_to_one=True, payloads=[0x11, 0x22, 0x33],
             verts=[(-0.5, -0.5, -0.5, 1.0),
                    (0.5, -0.5, -0.5, 1.0),
                    (0.0, 0.5, -0.5, 1.0)]),
        dict(name="depth_clip_default_near_drop", topology="list",
             payloads=[0x11, 0x22, 0x33],
             verts=[(-0.5, -0.5, -0.5, 1.0),
                    (0.5, -0.5, -0.5, 1.0),
                    (0.0, 0.5, -0.5, 1.0)]),
        dict(name="depth_clip_neg_far_cross", topology="list",
             negative_one_to_one=True, payloads=[0x11, 0x22, 0x33],
             verts=[(-0.5, -0.5, 1.5, 1.0),
                    (0.5, -0.5, 0.5, 1.0),
                    (0.0, 0.5, 0.5, 1.0)]),
        dict(name="behind_camera", verts=[
            (-0.5, -0.5, 0.5, 1.0),
            (0.5, -0.5, 0.5, 1.0),
            (0.0, 0.5, 0.5, -1.0),
        ]),
        dict(name="guard_out", verts=[
            (3.0, -0.5, 0.5, 1.0),
            (4.0, -0.5, 0.5, 1.0),
            (3.0, 0.5, 0.5, 1.0),
        ]),
        dict(name="guard_partial", verts=[
            (3.0, -1.0, 0.5, 1.0),
            (-1.0, -1.0, 0.5, 1.0),
            (-1.0, 1.0, 0.5, 1.0),
            (0.0, 0.5, 0.5, 1.0),
        ]),
        dict(name="prov_last", verts=cw, payloads=[0x11, 0x22, 0x33],
             provoking_last=True),
        dict(name="prov_first", verts=cw, payloads=[0x11, 0x22, 0x33],
             provoking_last=False),
        dict(name="two_tri_cull_one", verts=cw + ccw, cull_back=True,
             front_ccw=False),
        # G6.2 pixels exactly on the shared diagonal: the top-left rule must
        # give each of the four pixels to exactly one triangle.
        dict(name="shared_edge_lower",
             verts=[(-0.5, -0.5, 0.5, 1.0), (0.5, -0.5, 0.5, 1.0),
                    (0.5, 0.5, 0.5, 1.0)]),
        dict(name="shared_edge_upper",
             verts=[(-0.5, -0.5, 0.5, 1.0), (-0.5, 0.5, 0.5, 1.0),
                    (0.5, 0.5, 0.5, 1.0)]),
        # G6.2 scissor rectangle, including a negative offset and an empty
        # extent. The rasterizer, not the host, clips the fragment stream.
        dict(name="scissor_subrect", verts=cw,
             scissor=(4, 5, 20, 10)),
        dict(name="scissor_negative", verts=cw,
             scissor=(-4, -5, 20, 20)),
        dict(name="scissor_empty", verts=cw, scissor=(4, 5, 0, 10)),
        # G6.2 perspective-correct interpolation: strong per-vertex 1/w
        # variation plus a four-component Q8.24 attribute block. The fragment
        # records carry the RTL-interpolated 1/w and attribute words, checked
        # against the independent rasterizer model.
        dict(name="persp_attrs",
             verts=[(-0.8, -0.8, 0.2, 1.0), (0.8, -0.8, 0.5, 2.0),
                    (0.0, 0.8, 0.8, 4.0)],
             attrs=[(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0),
                    (0.5, 0.0, 0.25, 1.0)]),
        dict(name="persp_attrs_clip",
             verts=[(-0.6, -0.6, 0.5, 1.0), (0.6, -0.6, 0.5, 1.0),
                    (0.0, 0.6, -0.5, 1.0)],
             attrs=[(0.0, 0.0, 0.0, 1.0), (1.0, 0.5, 0.0, 1.0),
                    (0.25, 0.75, 1.0, 1.0)]),
        dict(name="persp_attrs_off48",
             verts=[(-0.7, -0.7, 0.3, 1.0), (0.7, -0.7, 0.4, 3.0),
                    (0.0, 0.7, 0.6, 2.0)],
             attrs=[(0.1, 0.2, 0.3, 1.0), (0.9, 0.6, 0.4, 0.0),
                    (0.4, 0.8, 0.2, 1.0)],
             attr_offset=48),
        # G6.2 extended ABI: a second four-component block in the 192-byte
        # triangle record, interpolated into fragment words 12..15. The depth
        # varies per vertex, so the same cases also exercise RTL depth.
        dict(name="persp_attrs2",
             verts=[(-0.8, -0.8, 0.2, 1.0), (0.8, -0.8, 0.5, 2.0),
                    (0.0, 0.8, 0.8, 4.0)],
             attrs=[(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0),
                    (0.5, 0.0, 0.25, 1.0)],
             attrs2=[(0.1, 0.2, 0.3, 0.4), (0.5, 0.6, 0.7, 0.8),
                     (0.9, 0.8, 0.7, 0.6)],
             attr2_offset=48),
        dict(name="persp_attrs2_clip",
             verts=[(-0.6, -0.6, 0.5, 1.0), (0.6, -0.6, 0.6, 1.5),
                    (0.0, 0.6, -0.5, 1.0)],
             attrs=[(0.0, 0.0, 0.0, 1.0), (1.0, 0.5, 0.0, 1.0),
                    (0.25, 0.75, 1.0, 1.0)],
             attrs2=[(0.5, 0.25, 0.0, 1.0), (0.0, 0.5, 1.0, 0.0),
                     (0.75, 0.0, 0.5, 1.0)],
             attr2_offset=48),
        # Noperspective (screen-linear) interpolation for block 0 / block 1.
        # 1/w still uses the perspective-correct weights.
        dict(name="persp_nopersp",
             verts=[(-0.8, -0.8, 0.2, 1.0), (0.8, -0.8, 0.5, 2.0),
                    (0.0, 0.8, 0.8, 4.0)],
             attrs=[(0.0, 0.3, 0.6, 1.0), (1.0, 0.6, 0.2, 0.0),
                    (0.4, 0.0, 0.8, 1.0)],
             mode=1),
        dict(name="persp_attrs2_nopersp",
             verts=[(-0.8, -0.8, 0.2, 1.0), (0.8, -0.8, 0.5, 2.0),
                    (0.0, 0.8, 0.8, 4.0)],
             attrs=[(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0),
                    (0.5, 0.0, 0.25, 1.0)],
             attrs2=[(0.1, 0.2, 0.3, 0.4), (0.5, 0.6, 0.7, 0.8),
                     (0.9, 0.8, 0.7, 0.6)],
             attr2_offset=48, mode=3),
        # G6.2d derivatives: the rasterizer appends line 1 with ddx/ddy for
        # both blocks. The model uses the same forward difference to the
        # helper-extrapolated (x+1, y) and (x, y+1) pixel centres.
        dict(name="deriv_persp",
             verts=[(-0.8, -0.8, 0.2, 1.0), (0.8, -0.8, 0.5, 2.0),
                    (0.0, 0.8, 0.8, 4.0)],
             attrs=[(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0),
                    (0.5, 0.0, 0.25, 1.0)],
             attrs2=[(0.1, 0.2, 0.3, 0.4), (0.5, 0.6, 0.7, 0.8),
                     (0.9, 0.8, 0.7, 0.6)],
             attr2_offset=48, deriv=True),
        dict(name="deriv_nopersp",
             verts=[(-0.8, -0.8, 0.2, 1.0), (0.8, -0.8, 0.5, 2.0),
                    (0.0, 0.8, 0.8, 4.0)],
             attrs=[(0.0, 0.3, 0.6, 1.0), (1.0, 0.6, 0.2, 0.0),
                    (0.4, 0.0, 0.8, 1.0)],
             mode=1, deriv=True, topology="list"),
        # One-pixel bounding box: the quad has a single covered pixel, so the
        # derivative's right/below neighbours are helper invocations.
        dict(name="deriv_partial",
             verts=[(0.0, 0.0, 0.5, 1.0), (0.055, 0.01, 0.5, 1.0),
                    (0.01, 0.055, 0.5, 1.0)],
             attrs=[(0.0, 0.0, 0.0, 1.0), (0.5, 0.25, 0.0, 0.0),
                    (0.0, 0.5, 0.25, 1.0)],
             deriv=True, topology="list"),
        # G6.1b input assembly: strips and fans share vertices. The strip
        # cases exercise the odd-triangle winding swap and both provoking
        # vertices; the fan cases exercise the fixed vertex 0.
        dict(name="strip_quad", topology="strip",
             verts=[(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44]),
        dict(name="strip_quad_cull", topology="strip", cull_back=True,
             front_ccw=False,
             verts=[(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)]),
        dict(name="strip_prov_first", topology="strip", provoking_last=False,
             verts=[(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44]),
        dict(name="fan_quad", topology="fan",
             verts=[(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                    (0.0, -0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0),
                    (0.0, 0.7, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55]),
        # Indexed lists: a shared-vertex quad with a leading dummy index so
        # firstIndex is non-zero; the same mesh is drawn through UINT16 and
        # UINT32 index buffers.
        dict(name="indexed_list_u16", topology="list", index_format=0,
             first_index=1,
             verts=[(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)],
             indices=[0xFFFF, 0, 1, 2, 2, 1, 3],
             payloads=[0x11, 0x22, 0x33, 0x44]),
        dict(name="indexed_list_u32", topology="list", index_format=1,
             first_index=1,
             verts=[(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)],
             indices=[0xFFFFFFFF, 0, 1, 2, 2, 1, 3]),
        # UINT8 (format 2): the index at line offset 63 exercises the final
        # byte of a 64-byte fetch line; the 63 leading dummy bytes are skipped
        # by firstIndex=63.
        dict(name="indexed_list_u8_line63", topology="list", index_format=2,
             first_index=63,
             verts=[(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)],
             indices=[0xEE] + [0xFE] * 62 + [0, 1, 2, 2, 1, 3]),
        dict(name="indexed_strip_u8", topology="strip", index_format=2,
             verts=[(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)],
             indices=[0, 1, 2, 3]),
        dict(name="indexed_strip_u16", topology="strip", index_format=0,
             verts=[(-0.7, -0.6, 0.5, 1.0), (0.0, -0.6, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0), (0.0, 0.6, 0.5, 1.0)],
             indices=[0, 1, 2, 3]),
        # vertexOffset shifts the effective index; the host stages the
        # referenced range [1,5] as records 0..4.
        dict(name="indexed_fan_voffset", topology="fan", index_format=1,
             vertex_offset=1, vertex_base_index=1,
             verts=[(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                    (0.0, -0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0),
                    (0.0, 0.7, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 4]),
        # G6.1c primitive restart: two shared-vertex strip segments per draw,
        # with UINT16/UINT32 reset values, degenerate/empty segments, a reset
        # at the end, and a segment-local provoking vertex. The second segment
        # must restart its winding parity, not continue the first's.
        dict(name="restart_strip_u16", topology="strip", index_format=0,
             restart=True,
             verts=[(-0.8, -0.6, 0.5, 1.0), (-0.1, -0.6, 0.5, 1.0),
                    (-0.8, 0.6, 0.5, 1.0), (-0.1, 0.6, 0.5, 1.0),
                    (0.1, -0.6, 0.5, 1.0), (0.8, -0.6, 0.5, 1.0),
                    (0.1, 0.6, 0.5, 1.0), (0.8, 0.6, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]),
        dict(name="restart_strip_u32", topology="strip", index_format=1,
             restart=True,
             verts=[(-0.8, -0.6, 0.5, 1.0), (-0.1, -0.6, 0.5, 1.0),
                    (-0.8, 0.6, 0.5, 1.0), (-0.1, 0.6, 0.5, 1.0),
                    (0.1, -0.6, 0.5, 1.0), (0.8, -0.6, 0.5, 1.0),
                    (0.1, 0.6, 0.5, 1.0), (0.8, 0.6, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 0xFFFFFFFF, 4, 5, 6, 7]),
        dict(name="restart_strip_u8", topology="strip", index_format=2,
             restart=True,
             verts=[(-0.8, -0.6, 0.5, 1.0), (-0.1, -0.6, 0.5, 1.0),
                    (-0.8, 0.6, 0.5, 1.0), (-0.1, 0.6, 0.5, 1.0),
                    (0.1, -0.6, 0.5, 1.0), (0.8, -0.6, 0.5, 1.0),
                    (0.1, 0.6, 0.5, 1.0), (0.8, 0.6, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 0xFF, 4, 5, 6, 7],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]),
        dict(name="restart_strip_degenerate", topology="strip",
             index_format=0, restart=True,
             verts=[(-0.8, -0.6, 0.5, 1.0), (-0.1, -0.6, 0.5, 1.0),
                    (-0.8, 0.6, 0.5, 1.0), (-0.1, 0.6, 0.5, 1.0),
                    (0.1, -0.6, 0.5, 1.0), (0.8, -0.6, 0.5, 1.0)],
             indices=[0, 1, 0xFFFF, 0xFFFF, 0, 1, 2, 3, 0xFFFF, 4, 5],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]),
        dict(name="restart_strip_prov_first", topology="strip",
             index_format=0, restart=True, provoking_last=False,
             verts=[(-0.8, -0.6, 0.5, 1.0), (-0.1, -0.6, 0.5, 1.0),
                    (-0.8, 0.6, 0.5, 1.0), (-0.1, 0.6, 0.5, 1.0),
                    (0.1, -0.6, 0.5, 1.0), (0.8, -0.6, 0.5, 1.0),
                    (0.1, 0.6, 0.5, 1.0), (0.8, 0.6, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]),
        dict(name="restart_fan_u16", topology="fan", index_format=0,
             restart=True,
             verts=[(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                    (0.0, -0.7, 0.5, 1.0), (0.0, 0.0, 0.5, 1.0),
                    (0.7, 0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0),
                    (0.0, 0.7, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 0xFFFF, 0, 4, 5, 6],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77]),
        dict(name="restart_fan_u32_end", topology="fan", index_format=1,
             restart=True,
             verts=[(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                    (0.0, -0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 0xFFFFFFFF],
             payloads=[0x11, 0x22, 0x33, 0x44]),
        dict(name="restart_fan_u8", topology="fan", index_format=2,
             restart=True,
             verts=[(-0.7, 0.0, 0.5, 1.0), (-0.7, -0.7, 0.5, 1.0),
                    (0.0, -0.7, 0.5, 1.0), (0.0, 0.0, 0.5, 1.0),
                    (0.7, 0.7, 0.5, 1.0), (0.7, 0.0, 0.5, 1.0),
                    (0.0, 0.7, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 0xFF, 0, 4, 5, 6],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77]),
        # G6.11 points: a point at a pixel centre covers exactly that pixel for
        # PointSize 1; a point on an integer pixel coordinate uses the
        # half-open square [-half, +half) and selects the single lower-left
        # adjacent pixel centre. A size-4 point is a 4x4 square on pixel
        # boundaries. Near/far clip drops the point, the exact plane is kept.
        dict(name="point_center", topology="point",
             verts=[(-0.46875, -0.46875, 0.5, 1.0)], payloads=[0x11]),
        dict(name="point_edge", topology="point",
             verts=[(-0.5, -0.5, 0.5, 1.0)], payloads=[0x22]),
        dict(name="point_multiple", topology="point",
             verts=[(-0.46875, -0.46875, 0.5, 1.0),
                    (-0.21875, 0.28125, 0.5, 1.0),
                    (0.28125, -0.21875, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33]),
        dict(name="point_size4", topology="point", point_size=4.0,
             verts=[(-0.25, -0.25, 0.5, 1.0)], payloads=[0x44]),
        dict(name="point_near", topology="point",
             verts=[(-0.46875, -0.46875, -0.5, 1.0),
                    (-0.21875, -0.46875, 0.0, 1.0)], payloads=[0x11, 0x22]),
        dict(name="point_far", topology="point",
             verts=[(-0.46875, -0.46875, 1.5, 1.0),
                    (-0.21875, -0.46875, 0.5, 1.0)], payloads=[0x11, 0x22]),
        dict(name="point_attrs", topology="point",
             verts=[(-0.46875, -0.46875, 0.25, 1.0)],
             attrs=[(0.25, 0.5, 0.75, 1.0)], payloads=[0x11]),
        # Scissor still clips point/line coverage (the scan bbox is the
        # intersection of the point square/line bbox with the rectangle).
        dict(name="point_scissor", topology="point", point_size=4.0,
             scissor=(10, 10, 2, 2),
             verts=[(-0.25, -0.25, 0.5, 1.0)], payloads=[0x44]),
        # G6.11 width-1 lines: the diamond-exit rule is half-open, so the
        # final endpoint pixel is not produced. The shared line-strip vertex is
        # produced exactly once (by the segment that starts there).
        dict(name="line_horizontal", topology="line_list",
             verts=[(-0.90625, -0.65625, 0.5, 1.0),
                    (-0.59375, -0.65625, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="line_vertical", topology="line_list",
             verts=[(-0.34375, -0.84375, 0.5, 1.0),
                    (-0.34375, -0.53125, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="line_diagonal", topology="line_list",
             verts=[(-0.84375, -0.84375, 0.5, 1.0),
                    (-0.53125, -0.53125, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="line_steep", topology="line_list",
             verts=[(-0.78125, -0.90625, 0.5, 1.0),
                    (-0.71875, -0.53125, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="line_strip_shared", topology="line_strip",
             verts=[(-0.84375, -0.84375, 0.5, 1.0),
                    (-0.71875, -0.84375, 0.5, 1.0),
                    (-0.71875, -0.71875, 0.5, 1.0),
                    (-0.59375, -0.71875, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44]),
        dict(name="line_restart", topology="line_strip", index_format=0,
             restart=True,
             verts=[(-0.84375, -0.84375, 0.5, 1.0),
                    (-0.71875, -0.84375, 0.5, 1.0),
                    (-0.71875, -0.71875, 0.5, 1.0),
                    (0.15625, 0.15625, 0.5, 1.0),
                    (0.28125, 0.15625, 0.5, 1.0)],
             indices=[0, 1, 2, 0xFFFF, 3, 4],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55]),
        dict(name="line_clip_near", topology="line_list",
             verts=[(-0.84375, -0.84375, -1.0, 1.0),
                    (0.15625, 0.15625, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        # Guard-band clipping shortens the segment before the viewport/scissor
        # test; the surviving span and the scissor rectangle still clip
        # coverage exactly.
        dict(name="line_guard_clip", topology="line_list",
             verts=[(3.0, -0.46875, 0.5, 1.0),
                    (-1.0, -0.46875, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="line_scissor", topology="line_list",
             scissor=(2, 4, 3, 3),
             verts=[(-0.90625, -0.65625, 0.5, 1.0),
                    (-0.59375, -0.65625, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="line_prov_first", topology="line_list",
             provoking_last=False,
             verts=[(-0.84375, -0.84375, 0.5, 1.0),
                    (-0.53125, -0.53125, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="line_attrs", topology="line_list",
             verts=[(-0.84375, -0.84375, 0.25, 1.0),
                    (-0.53125, -0.53125, 0.5, 2.0)],
             attrs=[(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0)],
             payloads=[0x11, 0x22]),
        dict(name="line_attrs_nopersp", topology="line_list", mode=1,
             verts=[(-0.84375, -0.84375, 0.25, 1.0),
                    (-0.53125, -0.53125, 0.5, 2.0)],
             attrs=[(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0)],
             payloads=[0x11, 0x22]),
        # G6.11 wide lines: butt-capped fixed-point rectangles for widths
        # 2.0, 3.5 and 8.0, horizontal/vertical/diagonal/steep, a shared
        # collinear strip vertex, indexed strip restart, near/guard-band clip,
        # both varying blocks, FIRST provoking and wide adjacency lines.
        dict(name="wide_line_h_w2", topology="line_list", line_width=2.0,
             verts=[(-0.90625, -0.6875, 0.5, 1.0),
                    (-0.59375, -0.6875, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="wide_line_v_w3_5", topology="line_list", line_width=3.5,
             verts=[(-0.65625, -0.84375, 0.5, 1.0),
                    (-0.65625, -0.53125, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="wide_line_diag_w3", topology="line_list", line_width=3.0,
             verts=[(-0.71875, -0.71875, 0.5, 1.0),
                    (-0.28125, -0.28125, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="wide_line_steep_w8", topology="line_list", line_width=8.0,
             verts=[(-0.59375, -0.71875, 0.5, 1.0),
                    (-0.46875, -0.28125, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="wide_line_strip_shared_w2", topology="line_strip",
             line_width=2.0,
             verts=[(-0.90625, -0.5, 0.5, 1.0),
                    (-0.59375, -0.5, 0.5, 1.0),
                    (-0.28125, -0.5, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33]),
        dict(name="wide_line_restart_w3_5", topology="line_strip",
             index_format=0, restart=True, line_width=3.5,
             verts=[(-0.84375, -0.84375, 0.5, 1.0),
                    (-0.71875, -0.84375, 0.5, 1.0),
                    (-0.71875, -0.71875, 0.5, 1.0),
                    (0.15625, 0.15625, 0.5, 1.0),
                    (0.28125, 0.15625, 0.5, 1.0)],
             indices=[0, 1, 2, 0xFFFF, 3, 4],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55]),
        dict(name="wide_line_clip_near_w2", topology="line_list",
             line_width=2.0,
             verts=[(-0.84375, -0.84375, -1.0, 1.0),
                    (0.15625, 0.15625, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="wide_line_guard_clip_w2", topology="line_list",
             line_width=2.0,
             verts=[(3.0, -0.6875, 0.5, 1.0),
                    (-1.0, -0.6875, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="wide_line_attrs2_w2", topology="line_list",
             line_width=2.0,
             verts=[(-0.84375, -0.84375, 0.25, 1.0),
                    (-0.59375, -0.84375, 0.5, 2.0)],
             attrs=[(0.0, 0.25, 0.5, 1.0), (1.0, 0.75, 0.5, 0.0)],
             attrs2=[(0.1, 0.2, 0.3, 0.4), (0.5, 0.6, 0.7, 0.8)],
             attr2_offset=48, payloads=[0x11, 0x22]),
        dict(name="wide_line_prov_first_w2", topology="line_list",
             line_width=2.0, provoking_last=False,
             verts=[(-0.84375, -0.84375, 0.5, 1.0),
                    (-0.53125, -0.53125, 0.5, 1.0)],
             payloads=[0x11, 0x22]),
        dict(name="wide_line_adjacency_w2",
             topology="line_list_adjacency", line_width=2.0,
             verts=[(0.75, 0.75, 0.5, 1.0),
                    (-0.90625, -0.6875, 0.5, 1.0),
                    (-0.59375, -0.6875, 0.5, 1.0),
                    (-0.75, -0.75, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44]),
        # G6.1 adjacency topologies. Adjacency vertices are fetched/validated
        # but never rasterized: the main line/triangle geometry matches the
        # base topology exactly while payloads prove the main primitive's
        # provoking vertex.
        dict(name="line_list_adjacency", topology="line_list_adjacency",
             verts=[(0.75, 0.75, 0.5, 1.0),
                    (-0.90625, -0.65625, 0.5, 1.0),
                    (-0.59375, -0.65625, 0.5, 1.0),
                    (-0.75, -0.75, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44]),
        dict(name="line_strip_adjacency", topology="line_strip_adjacency",
             verts=[(0.8, 0.8, 0.5, 1.0),
                    (-0.84375, -0.84375, 0.5, 1.0),
                    (-0.71875, -0.84375, 0.5, 1.0),
                    (-0.71875, -0.71875, 0.5, 1.0),
                    (-0.59375, -0.71875, 0.5, 1.0),
                    (-0.8, 0.8, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]),
        dict(name="triangle_list_adjacency",
             topology="triangle_list_adjacency",
             verts=[(-0.5, -0.5, 0.5, 1.0),
                    (0.75, 0.75, 0.5, 1.0),
                    (0.5, -0.5, 0.5, 1.0),
                    (-0.75, 0.75, 0.5, 1.0),
                    (0.0, 0.5, 0.5, 1.0),
                    (0.75, -0.75, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]),
        dict(name="triangle_list_adjacency_prov_first",
             topology="triangle_list_adjacency", provoking_last=False,
             verts=[(-0.5, -0.5, 0.5, 1.0),
                    (0.75, 0.75, 0.5, 1.0),
                    (0.5, -0.5, 0.5, 1.0),
                    (-0.75, 0.75, 0.5, 1.0),
                    (0.0, 0.5, 0.5, 1.0),
                    (0.75, -0.75, 0.5, 1.0)],
             payloads=[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]),
        dict(name="triangle_strip_adjacency",
             topology="triangle_strip_adjacency",
             verts=[(-0.7, -0.6, 0.5, 1.0),
                    (0.9, 0.9, 0.5, 1.0),
                    (0.0, -0.6, 0.5, 1.0),
                    (-0.9, 0.9, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0),
                    (0.9, -0.9, 0.5, 1.0),
                    (0.0, 0.6, 0.5, 1.0),
                    (-0.9, -0.9, 0.5, 1.0)],
             payloads=[0x11, 0xA1, 0x22, 0xA2, 0x33, 0xA3, 0x44, 0xA4]),
        dict(name="triangle_strip_adjacency_cull",
             topology="triangle_strip_adjacency", cull_back=True,
             front_ccw=False,
             verts=[(-0.7, -0.6, 0.5, 1.0),
                    (0.9, 0.9, 0.5, 1.0),
                    (0.0, -0.6, 0.5, 1.0),
                    (-0.9, 0.9, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0),
                    (0.9, -0.9, 0.5, 1.0),
                    (0.0, 0.6, 0.5, 1.0),
                    (-0.9, -0.9, 0.5, 1.0)],
             payloads=[0x11, 0xA1, 0x22, 0xA2, 0x33, 0xA3, 0x44, 0xA4]),
        # Indexed adjacency with vertexOffset/vertexBaseIndex/firstIndex and a
        # shared adjacency index. Main slots (0,2,4) resolve to raw records
        # 1,3,5; raw[0] is unused, raw[2/4/6] are adjacency only.
        dict(name="indexed_tri_adj_voffset",
             topology="triangle_list_adjacency", index_format=1,
             first_index=1, vertex_offset=2, vertex_base_index=1,
             verts=[(0.75, 0.75, 0.5, 1.0),
                    (-0.5, -0.5, 0.5, 1.0),
                    (0.8, 0.8, 0.5, 1.0),
                    (0.5, -0.5, 0.5, 1.0),
                    (-0.8, 0.8, 0.5, 1.0),
                    (0.0, 0.5, 0.5, 1.0),
                    (0.8, -0.8, 0.5, 1.0)],
             indices=[0xDEADBEEF, 0, 1, 2, 3, 4, 1],
             payloads=[0x99, 0x11, 0xA1, 0x22, 0xA2, 0x33, 0xA3]),
        # Line-strip-with-adjacency restart: two segments (4 and 5 indices)
        # with segment-local windows and reset values never fetched.
        dict(name="restart_line_adjacency",
             topology="line_strip_adjacency", index_format=0,
             restart=True,
             verts=[(0.8, 0.8, 0.5, 1.0),
                    (-0.90625, -0.65625, 0.5, 1.0),
                    (-0.59375, -0.65625, 0.5, 1.0),
                    (-0.75, -0.75, 0.5, 1.0),
                    (0.75, -0.75, 0.5, 1.0),
                    (0.75, 0.75, 0.5, 1.0),
                    (-0.34375, 0.34375, 0.5, 1.0),
                    (-0.34375, 0.59375, 0.5, 1.0),
                    (-0.09375, 0.59375, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7, 8],
             payloads=[0x01, 0x11, 0x22, 0x02, 0x03,
                       0x33, 0x44, 0x55, 0x66]),
        # Triangle-strip-with-adjacency restart: each segment has 8 indices
        # (two primitives); the second segment restarts at even parity.
        dict(name="restart_triangle_strip_adjacency",
             topology="triangle_strip_adjacency", index_format=0,
             restart=True, cull_back=True, front_ccw=False,
             verts=[(-0.7, -0.6, 0.5, 1.0),
                    (0.9, 0.9, 0.5, 1.0),
                    (0.0, -0.6, 0.5, 1.0),
                    (-0.9, 0.9, 0.5, 1.0),
                    (-0.7, 0.6, 0.5, 1.0),
                    (0.9, -0.9, 0.5, 1.0),
                    (0.0, 0.6, 0.5, 1.0),
                    (-0.9, -0.9, 0.5, 1.0)],
             indices=[0, 1, 2, 3, 4, 5, 6, 7, 0xFFFF,
                      0, 1, 2, 3, 4, 5, 6, 7],
             payloads=[0x11, 0xA1, 0x22, 0xA2, 0x33, 0xA3, 0x44, 0xA4]),
    ]

    image = bytearray(IMAGE_BYTES)
    struct.pack_into("<Q", image, CODE, EXIT_WORD)
    script = [
        f"# G6.1 directed assembler cases",
        f"L 0x0 0x1 0x1 0x{CONST:x} 0x0",
    ]
    expected = {}
    for ci, case in enumerate(cases):
        verts = case["verts"]
        n = len(verts)
        payloads = case.get("payloads")
        attrs = case.get("attrs")
        attrs2 = case.get("attrs2")
        attr_offset = case.get("attr_offset", ATTR_OFFSET if attrs else 0)
        attr2_offset = case.get("attr2_offset", 0)
        mode_bits = case.get("mode", 0)
        deriv = bool(case.get("deriv", False))
        modes = (2 if mode_bits & 1 else 0, 2 if mode_bits & 2 else 0)
        vert_base = VERTEX_IN + ci * VERTEX_CASE_STRIDE
        for i, v in enumerate(verts):
            off = vert_base + i * IN_STRIDE
            image[off : off + IN_STRIDE] = image_vertex(
                v, 0 if payloads is None else payloads[i],
                None if attrs is None else attrs[i], attr_offset,
                None if attrs2 is None else attrs2[i], attr2_offset
            )
        topology = case.get("topology", "list")
        prim_kind = {"point": 1, "line_list": 2, "line_strip": 2,
                     "line_list_adjacency": 2,
                     "line_strip_adjacency": 2}.get(topology, 0)
        point_size = int(round(case.get("point_size", 1.0) * 65536.0))
        line_width = int(round(case.get("line_width", 1.0) * 65536.0))
        indices = case.get("indices")
        indexed = indices is not None
        index_format = case.get("index_format", 0)
        first_index = case.get("first_index", 0)
        vertex_offset = case.get("vertex_offset", 0)
        vertex_base_index = case.get("vertex_base_index", 0)
        restart = bool(case.get("restart", False))
        if restart:
            prim_count = case["prim_count"] if "prim_count" in case else \
                primitive_count(topology, 0, restart=True, indices=indices,
                                first_index=first_index,
                                index_format=index_format)
        else:
            prim_count = case.get(
                "prim_count",
                primitive_count(topology,
                                len(indices) - first_index if indexed else n))
        index_base = INDEX_BASE + ci * INDEX_CASE_STRIDE
        if indexed:
            if index_format == 2:
                fmt, size, mask = "<B", 1, 0xFF
            elif index_format == 0:
                fmt, size, mask = "<H", 2, 0xFFFF
            else:
                fmt, size, mask = "<I", 4, M32
            for i, value in enumerate(indices):
                struct.pack_into(fmt, image, index_base + i * size,
                                 value & mask)
        new_input = "topology" in case or indexed or deriv
        model = assemble(
            verts,
            payloads=payloads,
            attrs=attrs,
            attrs2=attrs2,
            vp=VP,
            guard=2,
            cull_front=case.get("cull_front", False),
            cull_back=case.get("cull_back", False),
            front_ccw=case.get("front_ccw", False),
            provoking_last=case.get("provoking_last", True),
            topology=topology,
            prim_count=prim_count,
            indices=indices,
            first_index=first_index,
            vertex_offset=vertex_offset,
            vertex_base_index=vertex_base_index,
            restart=restart,
            index_format=index_format,
            depth_clamp=bool(case.get("depth_clamp", False)),
            negative_one_to_one=bool(
                case.get("negative_one_to_one", False)),
        )
        scissor = case.get("scissor")
        frags, frag_records = model_fragments(
            model, scissor, interp=attrs is not None,
            interp2=attrs2 is not None, modes=modes, derivatives=deriv,
            prim_kind=prim_kind, point_size=point_size,
            line_width=line_width)
        expected[case["name"]] = (model, frags, n, frag_records, prim_count)
        cull = (1 if case.get("cull_front") else 0) | (
            2 if case.get("cull_back") else 0
        )
        # The dump happens immediately after each A job, so the staging
        # buffers can be reused; only records below the reported count are
        # compared.
        tri_base = TRI_BASE
        frag_base = FRAG_BASE
        cname = case["name"]
        script.append(
            "A "
            f"0x{vert_base:x} {n} {IN_STRIDE} 0x{tri_base:x} "
            f"0x{PRIM_COUNT:x} 0x{TV_BASE:x} "
            f"{VP.x} {VP.y} {VP.width} {VP.height} "
            f"{VP.depth_min} {VP.depth_max} {cull} "
            f"{1 if case.get('front_ccw') else 0} "
            f"{1 if case.get('provoking_last', True) else 0} 2 {PAYLOAD_OFFSET} "
            f"0x{frag_base:x} 0x{FRAG_COUNT:x} {WIDTH} {HEIGHT}"
        )
        tail: list[object] = []
        if new_input:
            # Fill every optional group so the parser reaches the P block.
            tail += list(scissor) if scissor is not None else [0, 0, WIDTH,
                                                              HEIGHT]
            if attrs is not None:
                tail += [attr_offset, attr2_offset, mode_bits, 1]
                if deriv:
                    tail += [1]
            else:
                tail += [0, 0, 0, 1]
            if prim_kind != 0:
                tail += ["K", prim_kind, point_size, line_width]
            tail += ["P", {"list": 0, "strip": 1, "fan": 2, "point": 3,
                           "line_list": 4, "line_strip": 5,
                           "line_list_adjacency": 6,
                           "line_strip_adjacency": 7,
                           "triangle_list_adjacency": 8,
                           "triangle_strip_adjacency": 9}[topology],
                     prim_count, 1 if indexed else 0,
                     f"0x{index_base:x}" if indexed else 0,
                     index_format, first_index, vertex_offset,
                     vertex_base_index, 1 if restart else 0]
            depth_word = ((1 if case.get("depth_clamp") else 0) |
                          (2 if case.get("negative_one_to_one") else 0))
            if depth_word:
                tail += [depth_word]
        else:
            if scissor is not None:
                tail += list(scissor)
            elif attrs is not None:
                # The A grammar takes the attribute offset after the optional
                # scissor words; emit the full-viewport rectangle explicitly.
                tail += [0, 0, WIDTH, HEIGHT]
            if attrs is not None:
                tail += [attr_offset, attr2_offset, mode_bits]
        if tail:
            script[-1] += " " + " ".join(str(v) for v in tail)
        script.append(f"D 0x{PRIM_COUNT:x} 4 {args.out}/{cname}_tris.bin")
        tri_stride = 192 if attrs2 is not None else 128
        script.append(f"D 0x{tri_base:x} {max(1, prim_count * 8) * tri_stride} "
                      f"{args.out}/{cname}_records.bin")
        script.append(f"D 0x{TV_BASE:x} {n * 32} {args.out}/{cname}_tv.bin")
        script.append(f"D 0x{FRAG_COUNT:x} 4 {args.out}/{cname}_count.bin")
        if frags:
            script.append(f"D 0x{frag_base:x} "
                          f"{len(frags) * (128 if deriv else 64)} "
                          f"{args.out}/{cname}_frags.bin")
    script_path = os.path.join(args.out, "assembler.sim")
    open(script_path, "w").write("\n".join(script) + "\n")
    image_path = os.path.join(args.out, "assembler.img")
    open(image_path, "wb").write(image)

    cmd = [args.sim, "--image", image_path, "--script", script_path,
           "--max-cycles", args.max_cycles, "--quiet"]
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"simulator exited {proc.returncode}")

    for case in cases:
        name = case["name"]
        model, frags, n, frag_records, prim_count = expected[name]
        interp = case.get("attrs") is not None
        interp2 = case.get("attrs2") is not None
        derivc = bool(case.get("deriv", False))
        count = read_u32(f"{args.out}/{name}_tris.bin")
        check(f"{name} triangle count", count == len(model.triangles),
              f"rtl {count} == model {len(model.triangles)}")
        got = open(f"{args.out}/{name}_records.bin", "rb").read()
        want = b"".join(tri_bytes(model, t, interp, interp2)
                        for t in range(len(model.triangles)))
        check(f"{name} packed records",
              got[: len(want)] == want,
              f"{len(model.triangles)} record(s) word-exact")
        tv_got = open(f"{args.out}/{name}_tv.bin", "rb").read()
        check(f"{name} transformed vertices", tv_got == tv_bytes(model, n),
              f"{n} 32-byte record(s) exact")
        fcount = read_u32(f"{args.out}/{name}_count.bin")
        check(f"{name} fragment count", fcount == len(frags),
              f"rtl {fcount} == model {len(frags)}")
        if frags:
            data = open(f"{args.out}/{name}_frags.bin", "rb").read()
            stride = 128 if derivc else 64
            words_per = stride // 4
            got_frags = []
            got_records = []
            for i in range(fcount):
                rec = data[i * stride : (i + 1) * stride]
                words = list(struct.unpack_from(f"<{words_per}I", rec))
                got_records.append(words)
                got_frags.append((words[0], words[1], words[7]))
            if interp:
                check(f"{name} interpolated fragments word-exact",
                      got_records == frag_records,
                      f"{len(frags)} fragment(s) x/y/depth/flat/1/w/"
                      f"primitive/attributes"
                      f"{'/ddx/ddy' if derivc else ''} exact")
            else:
                check(f"{name} fragments pixel-exact", got_frags == frags,
                      f"{len(frags)} fragment(s) (x,y,primitive) exact")

    # Near-plane clipping must retain a non-empty fragment stream. The old
    # host path dropped such a triangle, so this is the G6.1 regression.
    check("near-plane crossing is clipped, not dropped",
          read_u32(f"{args.out}/near_cross_count.bin") > 0,
          "near-crossing triangle produced fragments")
    check("far-plane crossing is clipped, not dropped",
          read_u32(f"{args.out}/far_cross_tris.bin") > 0,
          "far-crossing triangle produced records")
    check("guard-band rejection", read_u32(f"{args.out}/guard_out_tris.bin") == 0,
          "triangle outside the guard band produced no records")
    check("negativeOneToOne keeps z=-w/2 and maps it to depth 0.25",
          read_u32(f"{args.out}/depth_clip_neg_inside_tris.bin") == 1
          and struct.unpack_from(
              "<I",
              open(f"{args.out}/depth_clip_neg_inside_records.bin", "rb").read(),
              8)[0] == 0x3FFFFF,
          "z=-0.5 kept with 24-bit depth 0x3fffff")
    check("default depth range drops z=-w/2 at the near plane",
          read_u32(
              f"{args.out}/depth_clip_default_near_drop_tris.bin") == 0,
          "z=-0.5 clipped without negativeOneToOne")
    check("negativeOneToOne far crossing still clips partially",
          read_u32(
              f"{args.out}/depth_clip_neg_far_cross_tris.bin") > 0,
          "z=1.5 vertex clipped against the far plane z<=w")
    last = open(f"{args.out}/prov_last_records.bin", "rb").read()
    first = open(f"{args.out}/prov_first_records.bin", "rb").read()
    check("provoking vertex last", struct.unpack_from("<I", last, 16)[0] == 0x33,
          "flat payload comes from the last vertex")
    check("provoking vertex first", struct.unpack_from("<I", first, 16)[0] == 0x11,
          "flat payload comes from the first vertex")
    strip_last = open(f"{args.out}/strip_quad_records.bin", "rb").read()
    strip_first = open(f"{args.out}/strip_prov_first_records.bin", "rb").read()
    check("strip provoking vertex last",
          struct.unpack_from("<I", strip_last, 16)[0] == 0x33
          and struct.unpack_from("<I", strip_last, 128 + 16)[0] == 0x44,
          "each strip triangle takes its newly added vertex")
    check("strip provoking vertex first (unwound window start)",
          struct.unpack_from("<I", strip_first, 16)[0] == 0x11
          and struct.unpack_from("<I", strip_first, 128 + 16)[0] == 0x22,
          "the odd strip triangle's first vertex is window v1")
    restart_last = open(f"{args.out}/restart_strip_u16_records.bin",
                        "rb").read()
    restart_first = open(f"{args.out}/restart_strip_prov_first_records.bin",
                         "rb").read()
    restart_fan = open(f"{args.out}/restart_fan_u16_records.bin",
                       "rb").read()
    check("restart strip resets winding and provoking per segment",
          struct.unpack_from("<I", restart_last, 16)[0] == 0x33
          and struct.unpack_from("<I", restart_last, 2 * 128 + 16)[0] == 0x77
          and struct.unpack_from("<I", restart_first, 16)[0] == 0x11
          and struct.unpack_from("<I", restart_first, 128 + 16)[0] == 0x22
          and struct.unpack_from("<I", restart_first,
                                 2 * 128 + 16)[0] == 0x55,
          "second segment is an even-parity strip again")
    check("restart fan resets the origin per segment",
          struct.unpack_from("<I", restart_fan, 16)[0] == 0x33
          and struct.unpack_from("<I", restart_fan, 2 * 128 + 16)[0] == 0x66,
          "the segment's first index is the new fan origin")
    # G6.11 point/line directed evidence beyond the record/pixel equality.
    point_edge_px = {(x, y) for x, y, _ in expected["point_edge"][1]}
    check("point on a pixel corner covers the lower-left pixel",
          point_edge_px == {(7, 7)},
          f"{len(point_edge_px)} pixels around (8,8)")
    point4 = {(x, y) for x, y, _ in expected["point_size4"][1]}
    check("PointSize 4.0 covers a 4x4 square",
          point4 == {(x, y) for x in range(10, 14)
                     for y in range(10, 14)},
          f"{len(point4)} pixels")
    check("points clip at near/far only",
          read_u32(f"{args.out}/point_near_tris.bin") == 1
          and read_u32(f"{args.out}/point_far_tris.bin") == 1,
          "one surviving point in each clip case")
    line_h = {(x, y) for x, y, _ in expected["line_horizontal"][1]}
    check("horizontal line uses the diamond-exit rule",
          line_h == {(x, 5) for x in range(1, 6)},
          f"{sorted(line_h)}")
    line_diag = {(x, y) for x, y, _ in expected["line_diagonal"][1]}
    check("diagonal line is half-open at the final endpoint",
          line_diag == {(x, x) for x in range(2, 7)},
          f"{sorted(line_diag)}")
    strip_px = [(x, y) for x, y, _ in expected["line_strip_shared"][1]]
    check("line strip shares vertices without duplicate fragments",
          len(strip_px) == len(set(strip_px)) and len(strip_px) > 0,
          f"{len(strip_px)} unique fragments")
    restart_recs = open(f"{args.out}/line_restart_records.bin",
                        "rb").read()
    restart_payloads = [struct.unpack_from("<I", restart_recs,
                                           t * 128 + 16)[0]
                        for t in range(3)]
    check("line-strip restart begins a fresh segment",
          restart_payloads == [0x22, 0x33, 0x55],
          f"provoking payloads {[hex(p) for p in restart_payloads]}")
    line_h_rec = open(f"{args.out}/line_horizontal_records.bin", "rb").read()
    line_f_rec = open(f"{args.out}/line_prov_first_records.bin",
                      "rb").read()
    check("line provoking vertex is the second vertex by default",
          struct.unpack_from("<I", line_h_rec, 16)[0] == 0x22
          and struct.unpack_from("<I", line_f_rec, 16)[0] == 0x11,
          "LAST_VERTEX uses v1, FIRST_VERTEX uses v0")
    point_scr = {(x, y) for x, y, _ in expected["point_scissor"][1]}
    check("scissor clips a PointSize square",
          point_scr == {(10, 10), (11, 10), (10, 11), (11, 11)},
          f"{sorted(point_scr)}")
    line_scr = {(x, y) for x, y, _ in expected["line_scissor"][1]}
    check("scissor clips line coverage",
          line_scr == {(2, 5), (3, 5), (4, 5)},
          f"{sorted(line_scr)}")
    guard = read_u32(f"{args.out}/line_guard_clip_tris.bin")
    guard_px = {(x, y) for x, y, _ in expected["line_guard_clip"][1]}
    check("guard-band line clip keeps the in-viewport span",
          guard == 1 and len(guard_px) > 0
          and all(0 <= x < WIDTH and 0 <= y < HEIGHT
                  for x, y in guard_px),
          f"{len(guard_px)} fragments after clipping")
    # G6.11 wide-line directed evidence: the exact fixed-point butt-capped
    # rectangle coverage model is checked word/byte-exact above; also assert
    # the geometric shapes of the horizontal/vertical/strip/restart cases.
    wide_h = {(x, y) for x, y, _ in expected["wide_line_h_w2"][1]}
    check("wide line width 2 horizontal is a 5x2 rectangle",
          wide_h == {(x, y) for x in range(1, 6) for y in range(4, 6)},
          f"{sorted(wide_h)}")
    wide_v = {(x, y) for x, y, _ in expected["wide_line_v_w3_5"][1]}
    check("wide line width 3.5 vertical is a 3x5 rectangle",
          wide_v == {(x, y) for x in range(4, 7) for y in range(2, 7)},
          f"{sorted(wide_v)}")
    wide_diag = {(x, y) for x, y, _ in expected["wide_line_diag_w3"][1]}
    narrow_diag = {(x, y) for x, y, _ in expected["line_diagonal"][1]}
    check("wide diagonal line covers more pixels than width 1",
          len(wide_diag) > len(narrow_diag) and len(wide_diag) > 0,
          f"{len(narrow_diag)} -> {len(wide_diag)} fragments")
    wide_steep = {(x, y) for x, y, _ in expected["wide_line_steep_w8"][1]}
    narrow_steep = {(x, y) for x, y, _ in expected["line_steep"][1]}
    check("wide steep line width 8 covers more pixels than width 1",
          len(wide_steep) > len(narrow_steep) and len(wide_steep) > 0,
          f"{len(narrow_steep)} -> {len(wide_steep)} fragments")
    strip_w = [(x, y) for x, y, _ in
               expected["wide_line_strip_shared_w2"][1]]
    check("wide line strip shares a collinear vertex without duplicates",
          len(strip_w) == len(set(strip_w)) and len(strip_w) == 20,
          f"{len(strip_w)} unique fragments")
    wl_restart = open(f"{args.out}/wide_line_restart_w3_5_records.bin",
                      "rb").read()
    wl_payloads = [struct.unpack_from("<I", wl_restart, t * 128 + 16)[0]
                   for t in range(3)]
    check("wide line-strip restart begins fresh segments",
          wl_payloads == [0x22, 0x33, 0x55],
          f"provoking payloads {[hex(p) for p in wl_payloads]}")
    wide_adj = {(x, y) for x, y, _ in
                expected["wide_line_adjacency_w2"][1]}
    check("wide line adjacency rasterizes the same main line",
          wide_adj == wide_h and len(wide_adj) > 0,
          f"{len(wide_adj)} pixels match the base wide line list")
    check("wide line near/guard clip keeps in-viewport fragments",
          read_u32(f"{args.out}/wide_line_clip_near_w2_tris.bin") == 1
          and read_u32(f"{args.out}/wide_line_guard_clip_w2_tris.bin") == 1
          and len(expected["wide_line_clip_near_w2"][1]) > 0
          and len(expected["wide_line_guard_clip_w2"][1]) > 0,
          "clipped wide segments rasterize")
    lower = {(x, y) for x, y, _ in expected["shared_edge_lower"][1]}
    upper = {(x, y) for x, y, _ in expected["shared_edge_upper"][1]}
    diagonal = {(i, i) for i in range(8, 24)}
    check("shared edge owned once", lower & upper == set(),
          f"{len(lower)} + {len(upper)} fragments, no overlap")
    check("shared edge has no cracks", len(lower | upper) == 16 * 16,
          f"union covers {len(lower | upper)}/256 pixels")
    check("shared edge belongs to the top-left owner",
          diagonal <= lower and diagonal & upper == set(),
          "diagonal pixels emitted by one winding only")
    sub = {(x, y) for x, y, _ in expected["scissor_subrect"][1]}
    check("scissor subrect clips the fragment stream",
          len(sub) > 0 and all(4 <= x < 24 and 5 <= y < 15 for x, y in sub),
          f"{len(sub)} fragments inside [4,24)x[5,15)")
    neg = {(x, y) for x, y, _ in expected["scissor_negative"][1]}
    check("negative scissor offset still clips",
          len(neg) > 0 and all(0 <= x < 16 and 0 <= y < 15 for x, y in neg),
          f"{len(neg)} fragments inside the clamped rectangle")
    check("empty scissor emits no fragments",
          expected["scissor_empty"][1] == []
          and read_u32(f"{args.out}/scissor_empty_count.bin") == 0,
          "zero-width scissor produced an empty fragment stream")
    # G6.1 adjacency evidence: main geometry matches the corresponding base
    # topology and provoking payloads come only from main vertices.
    adj_line = {(x, y) for x, y, _ in expected["line_list_adjacency"][1]}
    base_line = {(x, y) for x, y, _ in expected["line_horizontal"][1]}
    check("line-list adjacency rasterizes only the main line",
          adj_line == base_line and len(adj_line) > 0,
          f"{len(adj_line)} pixels match the base line list")
    adj_lstrip = {(x, y) for x, y, _ in
                  expected["line_strip_adjacency"][1]}
    base_lstrip = {(x, y) for x, y, _ in expected["line_strip_shared"][1]}
    check("line-strip adjacency rasterizes only main segments",
          adj_lstrip == base_lstrip and len(adj_lstrip) > 0,
          f"{len(adj_lstrip)} pixels match the base line strip")
    adj_tri = {(x, y) for x, y, _ in
               expected["triangle_list_adjacency"][1]}
    base_tri = {(x, y) for x, y, _ in expected["prov_last"][1]}
    check("triangle-list adjacency main triangle matches base topology",
          adj_tri == base_tri and len(adj_tri) > 0,
          f"{len(adj_tri)} pixels match the base triangle list")
    adj_strip = {(x, y) for x, y, _ in
                 expected["triangle_strip_adjacency"][1]}
    base_strip = {(x, y) for x, y, _ in expected["strip_quad"][1]}
    check("triangle-strip adjacency main triangles match base strip",
          adj_strip == base_strip and len(adj_strip) > 0,
          f"{len(adj_strip)} pixels match the base triangle strip")
    adj_strip_cull = {(x, y) for x, y, _ in
                      expected["triangle_strip_adjacency_cull"][1]}
    base_strip_cull = {(x, y) for x, y, _ in
                       expected["strip_quad_cull"][1]}
    check("triangle-strip adjacency winding/culling matches base strip",
          adj_strip_cull == base_strip_cull,
          f"{len(adj_strip_cull)} pixels after culling")
    adj_list_records = open(
        f"{args.out}/triangle_list_adjacency_records.bin", "rb").read()
    adj_list_first_records = open(
        f"{args.out}/triangle_list_adjacency_prov_first_records.bin",
        "rb").read()
    check("triangle-list adjacency provoking comes from main p4/p0",
          struct.unpack_from("<I", adj_list_records, 16)[0] == 0x55
          and struct.unpack_from("<I", adj_list_first_records, 16)[0] == 0x11,
          "LAST=p4 (fifth window vertex), FIRST=p0 (first)")
    lstrip_records = open(
        f"{args.out}/line_strip_adjacency_records.bin", "rb").read()
    lstrip_payloads = [struct.unpack_from("<I", lstrip_records,
                                          t * 128 + 16)[0]
                       for t in range(3)]
    check("line-strip adjacency provoking uses main slots 1,2",
          lstrip_payloads == [0x33, 0x44, 0x55],
          f"provoking payloads {[hex(p) for p in lstrip_payloads]}")
    idx_adj = {(x, y) for x, y, _ in
               expected["indexed_tri_adj_voffset"][1]}
    check("indexed adjacency firstIndex/vertexOffset/base is exact",
          idx_adj == base_tri and len(idx_adj) > 0,
          f"{len(idx_adj)} pixels match the base triangle list")
    rl_records = open(
        f"{args.out}/restart_line_adjacency_records.bin", "rb").read()
    rl_payloads = [struct.unpack_from("<I", rl_records,
                                      t * 128 + 16)[0]
                   for t in range(3)]
    check("line-strip adjacency restart resets segment windows",
          rl_payloads == [0x22, 0x44, 0x55],
          f"provoking payloads {[hex(p) for p in rl_payloads]}")
    rt_count = read_u32(
        f"{args.out}/restart_triangle_strip_adjacency_tris.bin")
    rt_ids = expected["restart_triangle_strip_adjacency"][0].primitive_ids
    check("triangle-strip adjacency restart resets winding parity",
          rt_count == 4 and rt_ids == [0, 1, 2, 3],
          f"{rt_count} triangles, primitive ids {rt_ids}")

    # Directed out-of-range adjacency vertex fault: the main slots point at
    # valid staged records 0,2,4 but the trailing adjacency index 9 is past
    # vertex_count=5. Fetching only the main triangle would not fault.
    fault_script = os.path.join(args.out, "assembler_fault.sim")
    open(fault_script, "w").write(
        f"L 0x0 0x1 0x1 0x{CONST:x} 0x0\n"
        f"A 0x18000 5 {IN_STRIDE} 0x{0x1c000:x} 0x1b000 0x1d000 "
        f"{VP.x} {VP.y} {VP.width} {VP.height} "
        f"{VP.depth_min} {VP.depth_max} 0 0 1 2 {PAYLOAD_OFFSET} "
        f"0x{0x1e000:x} 0x1b004 {WIDTH} {HEIGHT} "
        f"0 0 {WIDTH} {HEIGHT} 0 0 0 1 K 0 65536 "
        f"P 8 1 1 0x1a000 0 0 0 0 0\n")
    fault_image = bytearray(image)
    for i in range(5):
        off = 0x18000 + i * IN_STRIDE
        if off + IN_STRIDE <= len(fault_image):
            fault_image[off:off + IN_STRIDE] = image_vertex(
                (-0.5 + 0.25 * i, -0.5, 0.5, 1.0), 0x10 + i)
    # out-of-range trailing adjacency index at slot 5 of the 6-index window
    fault_indices = [0, 1, 2, 3, 4, 9]
    for i, value in enumerate(fault_indices):
        struct.pack_into("<H", fault_image, 0x1a000 + i * 2, value)
    fault_image_path = os.path.join(args.out, "assembler_fault.img")
    open(fault_image_path, "wb").write(fault_image)
    fproc = subprocess.run(
        [args.sim, "--image", fault_image_path, "--script", fault_script,
         "--max-cycles", "200000", "--quiet"],
        capture_output=True, text=True)
    fault_log = fproc.stderr + fproc.stdout
    check("out-of-range adjacency vertex faults the assembler",
          fproc.returncode != 0 and "assemble FAULT" in fault_log,
          "full 6-vertex adjacency window is validated")
    # Defensive rasterizer fault: lineWidth 0 is rejected with fault 2 rather
    # than silently treated as a width-1 line.
    lw_script = os.path.join(args.out, "assembler_lw_fault.sim")
    open(lw_script, "w").write(
        f"L 0x0 0x1 0x1 0x{CONST:x} 0x0\n"
        f"A 0x18000 2 {IN_STRIDE} 0x{0x1c000:x} 0x1b008 0x1d000 "
        f"{VP.x} {VP.y} {VP.width} {VP.height} "
        f"{VP.depth_min} {VP.depth_max} 0 0 1 2 {PAYLOAD_OFFSET} "
        f"0x{0x1e000:x} 0x1b004 {WIDTH} {HEIGHT} "
        f"0 0 {WIDTH} {HEIGHT} 0 0 0 1 K 2 65536 0 "
        f"P 4 1 0 0 0 0 0 0 0\n")
    lw_image = bytearray(image)
    for i in range(2):
        off = 0x18000 + i * IN_STRIDE
        lw_image[off:off + IN_STRIDE] = image_vertex(
            (-0.5 + 0.5 * i, -0.5, 0.5, 1.0), 0x10 + i)
    lw_image_path = os.path.join(args.out, "assembler_lw_fault.img")
    open(lw_image_path, "wb").write(lw_image)
    lw_proc = subprocess.run(
        [args.sim, "--image", lw_image_path, "--script", lw_script,
         "--max-cycles", "200000", "--quiet"],
        capture_output=True, text=True)
    lw_log = lw_proc.stderr + lw_proc.stdout
    check("lineWidth outside 1..8/granularity faults the rasterizer",
          lw_proc.returncode != 0 and "raster FAULT" in lw_log,
          "bad wide-line configuration rejected with fault 2")
    print("assembler_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
