#!/usr/bin/env python3
"""Render the Aurora cube on the A20 Verilator graphics pipeline (no ICD).

This is the optional RTL cross-check for ``demos/cube``: the same 36-vertex
cube, the same 3/4 perspective camera and the same six face colours are fed
through the *hardware* path

    vertex shader -> hardware rasterizer -> fragment shader -> ROP -> PPM/PNG

at 128x128, using the existing ``gfx_triangle_vs.s`` / ``gfx_triangle_fs.s``
programs and ``build/obj_dir/aurora_sim`` (Verilator).  It is deliberately
independent of ``libvulkan_aurora.so`` and the Vulkan loader.

The A20 rasterizer forwards only the first vertex's 24-bit depth for the whole
triangle (``hw/src/main/scala/aurora/Rasterizer.scala``: *no perspective-correct
interpolation in hardware; depth is forwarded from v0*).  A depth-tested 3D cube
would therefore be mis-sorted.  Instead the cube is submitted with painter's
ordering: the three hidden faces first, then the three camera-facing faces last,
with the ROP depth test disabled.  For this convex cube that is exactly correct
(each visible face is in front wherever it overlaps a hidden one).  The
depth-tested path is exercised by the Vulkan ICD demo ``demo_cube``.

Every pixel, the packed VS output and the ROP pass count are compared against
``tests/test_rasterizer_model.py`` + ``tests/test_rop_model.py``.

Usage: PYTHONPATH=sw python3 tests/graphics/run_cube.py [--sim PATH]
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, HERE)

from run_triangle import (  # noqa: E402
    COLOR_BASE,
    COUNT_ADDR,
    FRAG_BASE,
    HEIGHT,
    VS_CONSTS,
    WIDTH,
    assemble,
    build_triangles,
    expected_memory,
    flat_shaded,
    model_fragments,
    packed_vertices,
    pixel,
    ppm_to_png,
    read_ppm,
    run_sim,
    check,
)
from test_rop_model import (  # noqa: E402
    BLEND_NONE,
    DEPTH_LESS,
    RopConfig,
)

# Memory layout.  The fragment shader hard-codes the fragment base (0x10000)
# and the fragment count address (0x3000), so those stay as in run_triangle.
VS_CONST_BASE = 0x1000          # 12 triangles * 64-byte constant block
FS_CONST_BASE = 0x1400          # fragment-shader mode word
VERTEX_IN = 0x2000              # 12 * 48-byte attribute records
VERTEX_OUT = 0x4000             # 12 * 128-byte packed triangle slots
IMAGE_SIZE = COLOR_BASE + WIDTH * HEIGHT * 4

# Face colours as 0xAABBGGRR words (the VS copies this word verbatim).
FACE_COLOR = {
    # Same per-face colours as demos/cube/cube.c (0xAABBGGRR).
    "+X": 0xFF2626FF,  # (255, 38, 38)
    "+Y": 0xFF33E626,  # (38, 230, 51)
    "+Z": 0xFFFF4D33,  # (51, 77, 255)
    "-X": 0xFFCCCC1A,
    "-Y": 0xFFE633E6,
    "-Z": 0xFF33E6F2,
}
# Painter's order: hidden faces first, camera-facing faces last.
DRAW_FACES = ("-X", "-Y", "-Z", "+X", "+Y", "+Z")

# Cube faces in world space.  Each is a quad given as four corners and a name.
FACES = {
    "+X": ((1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1)),
    "+Y": ((-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)),
    "+Z": ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)),
    "-X": ((-1, -1, 1), (-1, -1, -1), (-1, 1, -1), (-1, 1, 1)),
    "-Y": ((-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)),
    "-Z": ((1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)),
}


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def mat_apply(m, p):
    return [sum(m[i][k] * p[k] for k in range(3)) + m[i][3] for i in range(4)]


def look_at(eye, target, up):
    def sub(a, b):
        return [a[i] - b[i] for i in range(3)]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0]]

    def dot(a, b):
        return sum(a[i] * b[i] for i in range(3))

    def norm(a):
        length = math.sqrt(dot(a, a))
        return [x / length for x in a]

    f = norm(sub(target, eye))
    s = norm(cross(f, up))
    u = cross(s, f)
    return [[s[0], s[1], s[2], -dot(s, eye)],
            [u[0], u[1], u[2], -dot(u, eye)],
            [-f[0], -f[1], -f[2], dot(f, eye)],
            [0.0, 0.0, 0.0, 1.0]]


def perspective(fovy, aspect, znear, zfar):
    # OpenGL-style Y (the RTL VS applies its own -0.5 Y scale), Vulkan-style
    # [0, 1] clip-space Z so the 24-bit depth matches the Vulkan demo.
    f = 1.0 / math.tan(fovy * 0.5)
    return [[f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, zfar / (znear - zfar), zfar * znear / (znear - zfar)],
            [0.0, 0.0, -1.0, 0.0]]


def build_specs():
    eye = (3.2, 2.4, 4.0)
    mvp = mat_mul(perspective(math.radians(40.0), 1.0, 1.0, 20.0),
                  look_at(eye, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    specs = []
    for name in DRAW_FACES:
        a, b, c, d = FACES[name]
        color = FACE_COLOR[name]
        for (p0, p1, p2) in ((a, b, c), (a, c, d)):
            tri = []
            for p in (p0, p1, p2):
                clip = mat_apply(mvp, p)
                ndc_x = clip[0] / clip[3]
                ndc_y = clip[1] / clip[3]
                ndc_z = clip[2] / clip[3]
                tri.append((ndc_x, ndc_y, color, ndc_z))
            specs.append(tri)
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--out", default=os.path.join(ROOT, "build/rtl_cube.ppm"))
    ap.add_argument("--max-cycles", default="8000000")
    args = ap.parse_args()

    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    assemble(os.path.join(ROOT, "tests/programs/gfx_triangle_vs.s"),
             os.path.join(build, "cube_vs.hex"),
             os.path.join(build, "cube_vs.img"))
    assemble(os.path.join(ROOT, "tests/programs/gfx_triangle_fs.s"),
             os.path.join(build, "cube_fs.hex"),
             os.path.join(build, "cube_fs.img"))
    vs = open(os.path.join(build, "cube_vs.img"), "rb").read()
    fs = open(os.path.join(build, "cube_fs.img"), "rb").read()
    check("shader image size", len(vs) < 0x800 and len(fs) < 0x800,
          f"VS {len(vs)} B, FS {len(fs)} B fit the 0x800 code windows")

    specs = build_specs()
    check("cube triangles", len(specs) == 12, "12 triangles")

    img = bytearray(IMAGE_SIZE)
    img[0:len(vs)] = vs
    img[0x800:0x800 + len(fs)] = fs
    for t, tri in enumerate(specs):
        base = VS_CONST_BASE + 0x40 * t
        struct.pack_into("<6f", img, base, *VS_CONSTS)
        struct.pack_into("<II", img, base + 24,
                         VERTEX_IN + 0x30 * t, VERTEX_OUT + 0x80 * t)
        for i, (x, y, color, z) in enumerate(tri):
            struct.pack_into("<ffIf", img, VERTEX_IN + 0x30 * t + 16 * i,
                             x, y, color, z)
    struct.pack_into("<I", img, FS_CONST_BASE, 1)  # flat shading
    img_path = os.path.join(build, "cube_rtl.img")
    open(img_path, "wb").write(img)

    lines = ["# Aurora RTL cube: 12 VS launches -> raster -> FS -> ROP -> PPM"]
    for t in range(12):
        lines.append(f"L 0x0 0x1 0x3 {VS_CONST_BASE + 0x40 * t} 0x0")
    lines += [
        f"R {VERTEX_OUT} 0xc {FRAG_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT}",
        f"LF 0x800 0x20 {FS_CONST_BASE} 0x0 0xa8",
        # Painter's order: depth disabled; replace writes.
        f"O {FRAG_BASE} {COLOR_BASE} 0x0 {COUNT_ADDR} {WIDTH} {HEIGHT} "
        f"0 0 {DEPTH_LESS} {BLEND_NONE} 0xf",
        f"D {VERTEX_OUT} {12 * 96 + 11 * 32} "
        f"{os.path.join(build, 'cube_rtl_vertices.bin')}",
        f"D {COUNT_ADDR} 4 {os.path.join(build, 'cube_rtl_count.bin')}",
        f"P {COLOR_BASE} {WIDTH} {HEIGHT} {args.out}",
    ]
    script_path = os.path.join(build, "cube_rtl.sim")
    open(script_path, "w").write("\n".join(lines) + "\n")

    triangles = build_triangles(specs)
    frags = model_fragments(triangles, flat_shaded)
    cfg = RopConfig(frag_base=FRAG_BASE, color_base=COLOR_BASE, depth_base=0,
                    frag_count=len(frags), width=WIDTH, height=HEIGHT,
                    depth_enable=False, depth_write=False,
                    depth_func=DEPTH_LESS, blend_mode=BLEND_NONE,
                    write_mask=0xF)
    mem, res = expected_memory(frags, cfg, IMAGE_SIZE)

    stats = run_sim(args.sim, img_path, script_path, args.max_cycles)
    verts = open(os.path.join(build, "cube_rtl_vertices.bin"), "rb").read()
    check("VS packed output", verts == packed_vertices(specs),
          "all 12 triangles' packed vertex records match the model")
    check("raster fragment count", stats.get("frags") == len(frags),
          f"hardware {stats.get('frags')} == model {len(frags)}")
    check("ROP passed", stats.get("passed") == res.passed,
          f"hardware {stats.get('passed')}/{stats.get('total')} == "
          f"model {res.passed} (no depth test)")
    # Pixel-exact comparison with the ROP model.
    w, h, pixels = read_ppm(args.out)
    check("dimensions", (w, h) == (WIDTH, HEIGHT), f"{w}x{h}")
    bad = 0
    first = None
    for i in range(WIDTH * HEIGHT):
        exp = mem[COLOR_BASE + 4 * i:COLOR_BASE + 4 * i + 3]
        got = pixels[3 * i:3 * i + 3]
        if got != exp:
            bad += 1
            if first is None:
                first = (i % WIDTH, i // WIDTH, tuple(got), tuple(exp))
    check("pixels", bad == 0,
          f"all {WIDTH * HEIGHT} RGB pixels match the ROP model"
          if bad == 0 else f"{bad} mismatches, first {first}")

    # Face-colour audit: only the three camera-facing colours may survive.
    visible = {"+X": (255, 38, 38), "+Y": (38, 230, 51), "+Z": (51, 77, 255)}
    hidden = {"-X": (26, 204, 204), "-Y": (230, 51, 230), "-Z": (242, 230, 51)}
    counts = {name: 0 for name in visible}
    hidden_px = 0
    covered = 0
    for i in range(WIDTH * HEIGHT):
        px = tuple(pixels[3 * i:3 * i + 3])
        if px == (0, 0, 0):
            continue
        covered += 1
        for name, color in visible.items():
            if px == color:
                counts[name] += 1
        if px in hidden.values():
            hidden_px += 1
    check("coverage", covered > 2000, f"{covered} covered pixels")
    for name, color in visible.items():
        check(f"visible face {name}", counts[name] > 300,
              f"colour {color} appears {counts[name]} times")
    check("hidden faces", hidden_px == 0,
          f"no hidden-face colour wins a pixel ({hidden_px})")
    cx, cy = WIDTH // 2, HEIGHT // 2
    centre = pixel(pixels, cx, cy)
    check("centre pixel", centre in visible.values(),
          f"centre {centre} is a camera-facing face colour")
    check("corner pixel", pixel(pixels, 0, 0) == (0, 0, 0),
          "background corner is black")

    png = os.path.splitext(args.out)[0] + ".png"
    ppm_to_png(args.out, png)
    print(f"info cube: VS {stats.get('vs_cycles')} cycles, "
          f"raster {stats.get('raster_cycles')} cycles, "
          f"FS {stats.get('fs_cycles')} cycles, "
          f"ROP {stats.get('rop_cycles')} cycles, {stats.get('frags')} fragments")
    print(f"png: {png}")
    print("rtl_cube: PASS")


if __name__ == "__main__":
    main()
