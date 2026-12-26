#!/usr/bin/env python3
"""Directed RTL differential for index formats and primitive restart semantics.

Exercises ``PrimitiveAssembler`` through the simulator ``A`` command for:

  * primitiveRestartEnable=false with the format reset value (0xFF, 0xFFFF,
    0xFFFFFFFF) used as an ordinary vertex index across point, line list,
    line strip, triangle list, strip and fan topologies;
  * primitiveRestartEnable=true with reset markers at start/middle/end and
    consecutive positions, plus an all-reset draw that must produce zero
    primitives, for strip/fan/line-strip and adjacency strips;
  * firstIndex / vertexOffset / vertexBaseIndex mapping under restart;
  * loud RTL fault rejection for restart on list topologies, an ordinary
    out-of-range reset index while restart is disabled, and unaligned
    UINT16 index base.

Every packed triangle record, transformed vertex and fragment is compared
word-exact against ``test_primitive_assembler_model``.  The negative jobs run
in separate simulator invocations and require an assembler FAULT.

Usage: PYTHONPATH=sw:tests python3 tests/graphics/run_index_restart.py [--sim PATH]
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
sys.path.insert(0, os.path.dirname(__file__))

import run_assembler as ra  # noqa: E402
from test_primitive_assembler_model import (  # noqa: E402
    assemble,
    primitive_count,
)

WIDTH = ra.WIDTH
HEIGHT = ra.HEIGHT

CODE = ra.CODE
CONST = ra.CONST
EXIT_WORD = ra.EXIT_WORD
IN_STRIDE = ra.IN_STRIDE
PAYLOAD_OFFSET = ra.PAYLOAD_OFFSET
VP = ra.VP

VERTEX_IN = 0x1000
VERTEX_CASE_STRIDE = 0x400
PRIM_COUNT = 0x18000
FRAG_COUNT = 0x18004
INDEX_BASE = 0x20000
INDEX_CASE_STRIDE = 0x100
TV_BASE = 0x50000
TRI_BASE = 0x80000
FRAG_BASE = 0xA0000
IMAGE_BYTES = FRAG_BASE + (24 * WIDTH * HEIGHT * 64)

TOPO_CODE = {
    "list": 0, "strip": 1, "fan": 2, "point": 3,
    "line_list": 4, "line_strip": 5,
    "line_list_adjacency": 6, "line_strip_adjacency": 7,
    "triangle_list_adjacency": 8, "triangle_strip_adjacency": 9,
}
PRIM_KIND = {
    "point": 1, "line_list": 2, "line_strip": 2,
    "line_list_adjacency": 2, "line_strip_adjacency": 2,
}
RESET = {2: 0xFF, 0: 0xFFFF, 1: 0xFFFFFFFF}

# Four vertices forming two small triangles near the middle of the viewport.
TRI_VERTS = [
    (-0.35, -0.30, 0.5, 1.0),
    (0.05, -0.30, 0.5, 1.0),
    (-0.35, 0.10, 0.5, 1.0),
    (0.05, 0.10, 0.5, 1.0),
]
# Eight-vertex adjacency strip/triangle window with non-collinear main
# vertices (window slots 0/2/4 in each segment).
ADJ_VERTS = [
    (-0.30, -0.25, 0.5, 1.0),
    (0.20, 0.30, 0.5, 1.0),
    (-0.05, -0.25, 0.5, 1.0),
    (0.30, -0.30, 0.5, 1.0),
    (0.15, 0.25, 0.5, 1.0),
    (0.00, 0.30, 0.5, 1.0),
    (-0.25, 0.25, 0.5, 1.0),
    (0.30, 0.00, 0.5, 1.0),
]
LINE_VERTS = [
    (-0.30, -0.20, 0.5, 1.0),
    (-0.05, -0.20, 0.5, 1.0),
    (0.05, -0.10, 0.5, 1.0),
    (0.30, -0.10, 0.5, 1.0),
    (-0.20, 0.05, 0.5, 1.0),
    (0.00, 0.15, 0.5, 1.0),
    (0.15, 0.05, 0.5, 1.0),
    (0.30, 0.15, 0.5, 1.0),
    (-0.30, 0.25, 0.5, 1.0),
    (0.30, 0.25, 0.5, 1.0),
]
PAYLOADS = [0x10 + i for i in range(16)]


def build_cases():
    cases = []
    # Restart disabled: the reset value is an ordinary index. Near-reset raw
    # values are remapped onto a small staged vertex range with vertexOffset
    # (UINT8/UINT16) or vertexBaseIndex (UINT32).
    for fmt in (2, 0, 1):
        reset = RESET[fmt]
        if fmt == 2:
            base, offset, vbase = 0xFC, -0xFC, 0
        elif fmt == 0:
            base, offset, vbase = 0xFFFC, -0xFFFC, 0
        else:
            base, offset, vbase = 0xFFFFFFFC, 0, 0xFFFFFFFC
        r = reset
        cases += [
            dict(name=f"disabled_point_u{fmt}", topology="point",
                 index_format=fmt, restart=False,
                 indices=[base, base + 1, r], vertex_offset=offset,
                 vertex_base_index=vbase, verts=TRI_VERTS),
            dict(name=f"disabled_line_list_u{fmt}", topology="line_list",
                 index_format=fmt, restart=False,
                 indices=[base + 0, base + 1, base + 2, r],
                 vertex_offset=offset, vertex_base_index=vbase,
                 verts=LINE_VERTS[:4]),
            dict(name=f"disabled_line_strip_u{fmt}", topology="line_strip",
                 index_format=fmt, restart=False,
                 indices=[base + 0, base + 1, base + 2, r],
                 vertex_offset=offset, vertex_base_index=vbase,
                 verts=LINE_VERTS[:4]),
            dict(name=f"disabled_list_u{fmt}", topology="list",
                 index_format=fmt, restart=False,
                 indices=[base + 0, base + 1, r,
                          base + 2, base + 1, base + 0],
                 vertex_offset=offset, vertex_base_index=vbase,
                 verts=TRI_VERTS),
            dict(name=f"disabled_strip_u{fmt}", topology="strip",
                 index_format=fmt, restart=False,
                 indices=[base + 0, base + 1, base + 2, r],
                 vertex_offset=offset, vertex_base_index=vbase,
                 verts=TRI_VERTS),
            dict(name=f"disabled_fan_u{fmt}", topology="fan",
                 index_format=fmt, restart=False,
                 indices=[base + 0, base + 1, base + 2, r],
                 vertex_offset=offset, vertex_base_index=vbase,
                 verts=TRI_VERTS),
        ]

    # Restart enabled: resets at start/middle/end and consecutive markers.
    # Reset values are outside the staged vertex range so fetching one faults.
    for fmt in (2, 0, 1):
        r = RESET[fmt]
        cases += [
            dict(name=f"enabled_strip_bounds_u{fmt}", topology="strip",
                 index_format=fmt, restart=True,
                 indices=[r, 0, 1, 2, r, r, 3, 4, 5, r],
                 verts=TRI_VERTS[:4] + ADJ_VERTS[:2]),
            dict(name=f"enabled_fan_bounds_u{fmt}", topology="fan",
                 index_format=fmt, restart=True,
                 indices=[r, 0, 1, 2, r, r, 3, 4, 5, r],
                 verts=TRI_VERTS[:4] + ADJ_VERTS[:2]),
            dict(name=f"enabled_line_strip_bounds_u{fmt}",
                 topology="line_strip", index_format=fmt, restart=True,
                 indices=[r, 0, 1, 2, r, r, 3, 4, r],
                 verts=LINE_VERTS[:5]),
            dict(name=f"enabled_line_strip_adj_u{fmt}",
                 topology="line_strip_adjacency", index_format=fmt,
                 restart=True,
                 indices=[r, 0, 1, 2, 3, 4, r, 5, 6, 7, 8, 9, r],
                 verts=LINE_VERTS),
            dict(name=f"enabled_triangle_strip_adj_u{fmt}",
                 topology="triangle_strip_adjacency", index_format=fmt,
                 restart=True,
                 indices=[r, 0, 1, 2, 3, 4, 5, 6, 7, r,
                          0, 1, 2, 3, 4, 5, r],
                 verts=ADJ_VERTS),
            dict(name=f"enabled_all_resets_u{fmt}", topology="strip",
                 index_format=fmt, restart=True,
                 indices=[r, r, r, r], verts=TRI_VERTS[:3]),
        ]

    # firstIndex / vertexOffset / vertexBaseIndex under restart.
    cases += [
        dict(name="enabled_offsets_fi_u8", topology="strip",
             index_format=2, restart=True, first_index=2,
             indices=[0xEE, 0xEE, 0xFC, 0xFD, 0xFE, 0xFF,
                      0xFC, 0xFD, 0xFE],
             vertex_offset=-0xFC, vertex_base_index=0, verts=TRI_VERTS),
        dict(name="enabled_offsets_fi_u16", topology="strip",
             index_format=0, restart=True, first_index=2,
             indices=[0xEE, 0xEE, 0xFFFC, 0xFFFD, 0xFFFE, 0xFFFF,
                      0xFFFC, 0xFFFD, 0xFFFE],
             vertex_offset=-0xFFFC, vertex_base_index=0, verts=TRI_VERTS),
        dict(name="enabled_offsets_fi_u32", topology="strip",
             index_format=1, restart=True, first_index=2,
             indices=[0xEE, 0xEE, 0xFFFFFFFC, 0xFFFFFFFD, 0xFFFFFFFE,
                      0xFFFFFFFF, 0xFFFFFFFC, 0xFFFFFFFD, 0xFFFFFFFE],
             vertex_offset=0, vertex_base_index=0xFFFFFFFC,
             verts=TRI_VERTS),
    ]
    return cases


def a_line(case, ci, index_base, prim_count):
    vert_base = VERTEX_IN + ci * VERTEX_CASE_STRIDE
    topo = case["topology"]
    fmt = case.get("index_format", 0)
    restart = bool(case.get("restart", False))
    first_index = case.get("first_index", 0)
    vertex_offset = case.get("vertex_offset", 0)
    vertex_base_index = case.get("vertex_base_index", 0)
    prim_kind = PRIM_KIND.get(topo, 0)
    indexed = "indices" in case
    tail = [0, 0, WIDTH, HEIGHT, 0, 0, 0, 1]
    if prim_kind:
        tail += ["K", prim_kind, 65536, 65536]
    tail += [
        "P", TOPO_CODE[topo], prim_count, 1 if indexed else 0,
        f"0x{index_base:x}" if indexed else 0, fmt, first_index,
        vertex_offset, vertex_base_index, 1 if restart else 0,
    ]
    return (
        f"A 0x{vert_base:x} {len(case['verts'])} {IN_STRIDE} "
        f"0x{TRI_BASE:x} 0x{PRIM_COUNT:x} 0x{TV_BASE:x} "
        f"{VP.x} {VP.y} {VP.width} {VP.height} "
        f"{VP.depth_min} {VP.depth_max} 0 0 1 2 {PAYLOAD_OFFSET} "
        f"0x{FRAG_BASE:x} 0x{FRAG_COUNT:x} {WIDTH} {HEIGHT} "
        + " ".join(str(v) for v in tail)
    )


def write_index(image, index_base, fmt, values):
    if fmt == 2:
        for i, value in enumerate(values):
            image[index_base + i] = value & 0xFF
    elif fmt == 0:
        for i, value in enumerate(values):
            struct.pack_into("<H", image, index_base + i * 2, value & 0xFFFF)
    else:
        for i, value in enumerate(values):
            struct.pack_into("<I", image, index_base + i * 4,
                             value & 0xFFFFFFFF)


def run_fault(sim, work, name, image_bytes, script_text):
    image_path = os.path.join(work, f"{name}.img")
    script_path = os.path.join(work, f"{name}.sim")
    open(image_path, "wb").write(image_bytes)
    open(script_path, "w").write(script_text)
    proc = subprocess.run(
        [sim, "--image", image_path, "--script", script_path,
         "--max-cycles", "200000", "--quiet"],
        capture_output=True, text=True)
    log = proc.stderr + proc.stdout
    return proc.returncode, log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build/obj_dir/aurora_sim")))
    ap.add_argument("--out", default=os.path.join(ROOT, "build/index_restart"))
    ap.add_argument("--max-cycles", default="4000000")
    args = ap.parse_args()
    if not os.access(args.sim, os.X_OK):
        print(f"skip: simulator {args.sim} is not executable")
        return 77
    os.makedirs(args.out, exist_ok=True)

    cases = build_cases()
    image = bytearray(IMAGE_BYTES)
    struct.pack_into("<Q", image, CODE, EXIT_WORD)
    script = ["# directed index/primitive-restart RTL differential",
              f"L 0x0 0x1 0x1 0x{CONST:x} 0x0"]
    expected = {}
    for ci, case in enumerate(cases):
        name = case["name"]
        verts = case["verts"]
        payloads = PAYLOADS[:len(verts)]
        vert_base = VERTEX_IN + ci * VERTEX_CASE_STRIDE
        for i, v in enumerate(verts):
            off = vert_base + i * IN_STRIDE
            image[off:off + IN_STRIDE] = ra.image_vertex(
                v, payloads[i])
        index_base = INDEX_BASE + ci * INDEX_CASE_STRIDE
        indices = case.get("indices", [])
        indexed = "indices" in case
        fmt = case.get("index_format", 0)
        first_index = case.get("first_index", 0)
        vertex_offset = case.get("vertex_offset", 0)
        vertex_base_index = case.get("vertex_base_index", 0)
        restart = bool(case.get("restart", False))
        if indexed:
            write_index(image, index_base, fmt, indices)
        if restart:
            prim_count = primitive_count(
                case["topology"], 0, restart=True, indices=indices,
                first_index=first_index, index_format=fmt)
        else:
            prim_count = primitive_count(
                case["topology"],
                (len(indices) - first_index) if indexed else len(verts))
        model = assemble(
            verts, payloads=payloads, vp=VP, guard=2,
            topology=case["topology"], prim_count=prim_count,
            indices=indices if indexed else None,
            first_index=first_index, vertex_offset=vertex_offset,
            vertex_base_index=vertex_base_index, restart=restart,
            index_format=fmt,
        )
        prim_kind = PRIM_KIND.get(case["topology"], 0)
        point_size = 65536
        line_width = 65536
        frags, frag_records = ra.model_fragments(
            model, prim_kind=prim_kind, point_size=point_size,
            line_width=line_width)
        expected[name] = (model, frags, len(verts), frag_records)
        script.append(a_line(case, ci, index_base, prim_count))
        script.append(f"D 0x{PRIM_COUNT:x} 4 {args.out}/{name}_tris.bin")
        script.append(
            f"D 0x{TRI_BASE:x} {max(1, prim_count * 8) * 128} "
            f"{args.out}/{name}_records.bin")
        script.append(
            f"D 0x{TV_BASE:x} {len(verts) * 32} "
            f"{args.out}/{name}_tv.bin")
        script.append(f"D 0x{FRAG_COUNT:x} 4 {args.out}/{name}_count.bin")
        if frags:
            script.append(
                f"D 0x{FRAG_BASE:x} {len(frags) * 64} "
                f"{args.out}/{name}_frags.bin")

    script_path = os.path.join(args.out, "index_restart.sim")
    open(script_path, "w").write("\n".join(script) + "\n")
    image_path = os.path.join(args.out, "index_restart.img")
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
        model, frags, n, frag_records = expected[name]
        count = ra.read_u32(f"{args.out}/{name}_tris.bin")
        ra.check(f"{name} triangle count", count == len(model.triangles),
                 f"rtl {count} == model {len(model.triangles)}")
        got = open(f"{args.out}/{name}_records.bin", "rb").read()
        want = b"".join(ra.tri_bytes(model, t)
                        for t in range(len(model.triangles)))
        ra.check(f"{name} packed records", got[:len(want)] == want,
                 f"{len(model.triangles)} record(s) word-exact")
        tv_got = open(f"{args.out}/{name}_tv.bin", "rb").read()
        ra.check(f"{name} transformed vertices", tv_got == ra.tv_bytes(model, n),
                 f"{n} 32-byte record(s) exact")
        fcount = ra.read_u32(f"{args.out}/{name}_count.bin")
        ra.check(f"{name} fragment count", fcount == len(frags),
                 f"rtl {fcount} == model {len(frags)}")
        if frags:
            data = open(f"{args.out}/{name}_frags.bin", "rb").read()
            got_frags = []
            got_records = []
            for i in range(fcount):
                rec = data[i * 64:(i + 1) * 64]
                words = list(struct.unpack_from("<16I", rec))
                got_records.append(words)
                got_frags.append((words[0], words[1], words[7]))
            ra.check(f"{name} fragments pixel-exact", got_frags == frags,
                     f"{len(frags)} fragment(s) (x,y,primitive) exact")
            ra.check(f"{name} fragment records exact",
                     got_records == frag_records,
                     f"{len(frags)} 64-byte record(s) exact")

    # Negative raw jobs: RTL must fault loudly instead of silently treating a
    # restart value as data or accepting a malformed index configuration.
    def make_single_image(verts, payloads, index_bytes):
        img = bytearray(IMAGE_BYTES)
        struct.pack_into("<Q", img, CODE, EXIT_WORD)
        for i, v in enumerate(verts):
            off = 0x1000 + i * IN_STRIDE
            img[off:off + IN_STRIDE] = ra.image_vertex(v, payloads[i])
        img[0x20000:0x20000 + len(index_bytes)] = index_bytes
        return img

    fault_tests = []
    # Restart enabled on a triangle list is rejected by the assembler config.
    v3 = TRI_VERTS[:3]
    img_list = make_single_image(v3, [1, 2, 3], struct.pack("<3H", 0, 1, 2))
    line_list = a_line(
        dict(name="fault", topology="list", index_format=0, restart=True,
             indices=[0, 1, 2], verts=v3), 0, 0x20000, 1)
    fault_tests.append((
        "restart_on_list_faults",
        img_list, f"L 0x0 0x1 0x1 0x{CONST:x} 0x0\n{line_list}\n",
        "restart enabled on a list topology faults loudly"))
    # Restart disabled: 0xFF is an ordinary index and out-of-range here.
    img_oob = make_single_image(v3, [1, 2, 3], bytes([0, 1, 0xFF]))
    line_oob = a_line(
        dict(name="fault", topology="strip", index_format=2, restart=False,
             indices=[0, 1, 0xFF], verts=v3), 0, 0x20000, 1)
    fault_tests.append((
        "disabled_reset_oob_faults",
        img_oob, f"L 0x0 0x1 0x1 0x{CONST:x} 0x0\n{line_oob}\n",
        "restart-disabled 0xFF is range-checked as an ordinary index"))
    # Unaligned UINT16 index base is a loud configuration fault.
    img_align = make_single_image(
        v3, [1, 2, 3], struct.pack("<4H", 0, 1, 2, 0))
    line_align = a_line(
        dict(name="fault", topology="list", index_format=0, restart=False,
             indices=[0, 1, 2], verts=v3), 0, 0x20001, 1)
    fault_tests.append((
        "unaligned_u16_base_faults",
        img_align, f"L 0x0 0x1 0x1 0x{CONST:x} 0x0\n{line_align}\n",
        "unaligned UINT16 index base faults loudly"))
    # Restart enabled on points is likewise outside the supported strip scope.
    img_point = make_single_image(v3, [1, 2, 3], bytes([0, 1, 0xFF]))
    line_point = a_line(
        dict(name="fault", topology="point", index_format=2, restart=True,
             indices=[0, 1, 0xFF], verts=v3), 0, 0x20000, 1)
    fault_tests.append((
        "restart_on_point_faults",
        img_point, f"L 0x0 0x1 0x1 0x{CONST:x} 0x0\n{line_point}\n",
        "restart enabled on a point list faults loudly"))

    for name, img, text, label in fault_tests:
        rc, log = run_fault(args.sim, args.out, name, img, text)
        ra.check(name, rc != 0 and "assemble FAULT" in log, label)

    print("index_restart_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
