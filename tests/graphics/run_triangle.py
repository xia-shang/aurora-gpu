#!/usr/bin/env python3
"""Assemble the triangle shaders and drive the full RTL graphics pipeline.

Pipeline: vertex shader (3 threads per triangle) -> hardware rasterizer ->
fragment shader -> **ROP** (depth test + blending) -> final color buffer PPM.

Three demos are produced:

* ``build/triangle.ppm`` / ``.png`` -- one gradient triangle. The fragment
  shader writes its shaded RGBA8 color to fragment record word 6 and the ROP
  copies it into the color buffer (depth and blending disabled).
* ``build/triangle_depth.ppm`` / ``.png`` -- two overlapping triangles with
  depth test (LESS) and src-alpha blending:
    - triangle 0: small opaque blue triangle, z = 0.1 (near),
    - triangle 1: large red triangle, alpha 128, z = 0.9 (far, submitted
      second so the depth test has to reject it in the overlap).

  The large triangle is drawn second and is half transparent. In the overlap
  its fragments fail ``LESS`` against the blue depth, so the overlap stays
  pure blue: this distinguishes a working depth test from no depth test (with
  depth disabled the far red triangle would blend over the blue and produce
  roughly (128,0,128)). Where the far triangle is not covered by the near one
  it survives and blends 50% red over black, giving the alpha midpoint
  (128,0,0). The final depth buffer is dumped too and checked against the
  reference model.
* ``build/triangle_earlyz.ppm`` / ``.png`` -- G6.3 early-Z: a near draw then a
  far draw at 32x32. A depth-test-only ROP pass compacts the far fragment
  stream before the fragment shader; the final colour/depth buffers must match
  the independent late-Z ROP model. The 32x32 size keeps this directed stage
  to a few minutes on the ~400-800 cycles/s -O0 Verilator model; the 128x128
  base demos are unchanged.

Every pixel of every color buffer, the depth buffers and the packed vertex
buffer is compared against the independent models in
``tests/test_rasterizer_model.py`` and ``tests/test_rop_model.py``.

Usage: PYTHONPATH=sw python3 tests/graphics/run_triangle.py [--sim PATH]
       [--only earlyz] [--max-cycles N]
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_rasterizer_model import Vertex, rasterize  # noqa: E402
from test_rop_model import (  # noqa: E402
    BLEND_NONE,
    BLEND_SRC_ALPHA,
    DEPTH_LESS,
    Fragment as RopFragment,
    RopConfig,
    run_rop,
    write_fragments,
)

WIDTH = 128
HEIGHT = 128
FRAG_BASE = 0x10000
COUNT_ADDR = 0x3000
COLOR_BASE = 0x200000
DEPTH_BASE = 0x210000
VERTEX_IN = 0x1000
VERTEX_OUT = 0x2000
CONST_BASE = 0x1400
FS_CONST_BASE = 0x1480

M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1

# Vertex shader constants (see tests/programs/gfx_triangle_vs.s).
VS_CONSTS = [0.5, -0.5, float(WIDTH), 65536.0, 16777215.0, 1.0]


def f32(value):
    """Round a Python float to IEEE-754 binary32 (round-to-nearest-even)."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def vs_transform(ndc_x, ndc_y, z):
    """Replicate gfx_triangle_vs.s: NDC -> 16.16 pixel position + 24-bit depth."""
    x = f32(f32(f32(f32(ndc_x) * 0.5) + 0.5) * float(WIDTH))
    x = f32(x * 65536.0)
    y = f32(f32(f32(f32(ndc_y) * -0.5) + 0.5) * float(HEIGHT))
    y = f32(y * 65536.0)
    depth = f32(f32(z) * 16777215.0)
    # F2I.S32 truncates toward zero.
    return int(x), int(y), int(depth)


def assemble(src, out_hex, out_img):
    subprocess.check_call([sys.executable, "-m", "aurora_asm.assembler", src,
                           "-o", out_hex, "--image", out_img],
                          cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def ppm_to_png(ppm_path, png_path):
    data = open(ppm_path, "rb").read()
    header, rest = data.split(b"\n", 1)
    dims, rest = rest.split(b"\n", 1)
    maxv, pixels = rest.split(b"\n", 1)
    w, h = map(int, dims.split())
    raw = b"".join(b"\x00" + pixels[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & M32)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    open(png_path, "wb").write(png)


def read_ppm(path):
    data = open(path, "rb").read()
    _, rest = data.split(b"\n", 1)
    dims, rest = rest.split(b"\n", 1)
    _, pixels = rest.split(b"\n", 1)
    w, h = map(int, dims.split())
    return w, h, pixels


def build_triangles(specs):
    """specs: list of triangles, each a list of (ndc_x, ndc_y, colorRGBA8, z)."""
    triangles = []
    for tri in specs:
        verts = []
        for ndc_x, ndc_y, color, z in tri:
            sx, sy, depth = vs_transform(ndc_x, ndc_y, z)
            verts.append(Vertex(sx=sx, sy=sy, depth=depth & 0xFFFFFF,
                                invw=0x10000, color=color & M32))
        triangles.append(tuple(verts))
    return triangles


def packed_vertices(specs):
    """Expected 0x2000 vertex buffer: 128-byte stride with a 32-byte gap."""
    buf = bytearray()
    for tri_index, tri in enumerate(specs):
        if tri_index:
            buf += b"\x00" * 32  # rasterizer triangle stride is 128 bytes
        records = bytearray()
        for ndc_x, ndc_y, color, z in tri:
            sx, sy, depth = vs_transform(ndc_x, ndc_y, z)
            records += struct.pack("<8I", sx & M32, sy & M32, depth & M32,
                                   0x10000, color & M32, 0, 0, 0)
        assert len(records) == 3 * 32
        buf += records
    return bytes(buf)


def gradient_shaded(frag):
    """Legacy fragment-shader shading (x/y gradient, vertex low byte -> blue)."""
    return ((0xFF << 24) | ((frag.color & 0xFF) << 16)
            | (((frag.y * 2) & 0xFF) << 8) | ((frag.x * 2) & 0xFF))


def flat_shaded(frag):
    """Flat mode: the vertex RGBA8 word is the shaded color."""
    return frag.color & M32


def model_fragments(triangles, shaded):
    result = rasterize(triangles, WIDTH, HEIGHT)
    frags = [RopFragment(x=f.x, y=f.y, depth=f.depth, tri=f.tri,
                         vertex_color=f.color, invw=f.invw,
                         color=shaded(f))
             for f in result.fragments]
    return frags


def expected_memory(frags, cfg, size, depth_clear=None):
    mem = bytearray(size)
    if depth_clear is not None:
        start, end = depth_clear
        for addr in range(start, end, 4):
            mem[addr:addr + 4] = b"\xff\xff\xff\xff"
    write_fragments(mem, cfg.frag_base, frags)
    result = run_rop(mem, cfg)
    return mem, result


def run_sim(sim, image, script, max_cycles, perf_trace=None):
    cmd = [sim, "--image", image, "--script", script,
           "--max-cycles", str(max_cycles), "--quiet"]
    if perf_trace:
        cmd += ["--perf-trace", perf_trace]
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-6:])
        raise SystemExit(
            f"simulator exited {proc.returncode} for {os.path.basename(script)} "
            f"(cap {max_cycles} cycles per script wait)\n{tail}")
    stats = {}
    m = re.search(r"^cycles=(\d+) status=0x([0-9a-fA-F]+)", proc.stderr,
                  re.MULTILINE)
    if m:
        stats["cycles"] = int(m.group(1))
        stats["status"] = int(m.group(2), 16)
    m = re.search(r"script: raster done in (\d+) cycles, frags=(\d+)", proc.stderr)
    if m:
        stats["raster_cycles"] = int(m.group(1))
        stats["frags"] = int(m.group(2))
    m = re.search(r"script: rop done in (\d+) cycles, passed=(\d+)/(\d+)", proc.stderr)
    if m:
        stats["rop_cycles"] = int(m.group(1))
        stats["passed"] = int(m.group(2))
        stats["total"] = int(m.group(3))
    rops = []
    for m in re.finditer(
            r"script: rop done in (\d+) cycles, passed=(\d+)/(\d+), "
            r"cleared=(\d+) lines=(\d+), ez=(\d+)/(\d+)/(\d+) ezcycles=(\d+)",
            proc.stderr):
        rops.append({
            "cycles": int(m.group(1)), "passed": int(m.group(2)),
            "total": int(m.group(3)), "cleared": int(m.group(4)),
            "lines": int(m.group(5)), "tested": int(m.group(6)),
            "rejected": int(m.group(7)), "shaded": int(m.group(8)),
            "ez_cycles": int(m.group(9)),
        })
    stats["rops"] = rops
    for key, pattern in (("vs_cycles", r"script: kernel done in (\d+) cycles"),
                         ("fs_cycles", r"script: fragment kernel done in (\d+) cycles")):
        m = re.search(pattern, proc.stderr)
        if m:
            stats[key] = int(m.group(1))
    return stats


def check(name, condition, detail):
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def compare_image(name, ppm_path, expected_mem):
    w, h, pixels = read_ppm(ppm_path)
    check(name + " dimensions", (w, h) == (WIDTH, HEIGHT), f"{w}x{h}")
    bad = 0
    first = None
    for i in range(WIDTH * HEIGHT):
        exp = expected_mem[COLOR_BASE + 4 * i:COLOR_BASE + 4 * i + 3]
        got = pixels[3 * i:3 * i + 3]
        if got != exp:
            bad += 1
            if first is None:
                first = (i % WIDTH, i // WIDTH, tuple(got), tuple(exp))
    check(name + " pixels", bad == 0,
          f"all {WIDTH * HEIGHT} RGB pixels match the ROP model"
          if bad == 0 else f"{bad} mismatches, first {first}")
    nonzero = sum(1 for i in range(WIDTH * HEIGHT)
                  if expected_mem[COLOR_BASE + 4 * i:COLOR_BASE + 4 * i + 3] != b"\x00\x00\x00")
    print(f"info {name}: {nonzero} covered pixels")
    return nonzero


def pixel(pixels, x, y):
    off = 3 * (y * WIDTH + x)
    return tuple(pixels[off:off + 3])


def main():
    global WIDTH, HEIGHT
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--out", default=os.path.join(ROOT, "build/triangle.ppm"))
    ap.add_argument("--out-depth", default=os.path.join(ROOT, "build/triangle_depth.ppm"))
    ap.add_argument("--max-cycles", default="500000",
                    help="cycle cap per script wait (a stuck job fails with a "
                         "TIMEOUT instead of running for hours); the slowest "
                         "128x128 wait is ~0.31M and the 32x32 early-Z stage "
                         "~0.06M total")
    ap.add_argument("--only", choices=("all", "triangle", "depth", "earlyz"),
                    default="all",
                    help="run one demo stage: the 32x32 early-Z pair alone "
                         "(~2-3 min on the -O0 model) or a 128x128 base demo")
    ap.add_argument("--perf-trace", default=None,
                    help="write the single-triangle perf trace JSON here "
                         "(the depth demo gets a *_depth suffix)")
    args = ap.parse_args()
    run_triangle = args.only in ("all", "triangle")
    run_depth = args.only in ("all", "depth")
    run_earlyz = args.only in ("all", "earlyz")

    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    vs_src = os.path.join(ROOT, "tests/programs/gfx_triangle_vs.s")
    fs_src = os.path.join(ROOT, "tests/programs/gfx_triangle_fs.s")
    assemble(vs_src, os.path.join(build, "triangle_vs.hex"), os.path.join(build, "triangle_vs.img"))
    assemble(fs_src, os.path.join(build, "triangle_fs.hex"), os.path.join(build, "triangle_fs.img"))
    vs = open(os.path.join(build, "triangle_vs.img"), "rb").read()
    fs = open(os.path.join(build, "triangle_fs.img"), "rb").read()

    # ---------------------------------------------------------------- demo 1
    # One gradient triangle, exactly the original demo geometry/colors.
    single = [[
        (-0.85, -0.85, 0x0000FF, 0.0),
        (0.85, -0.85, 0x00FF00, 0.0),
        (0.0, 0.85, 0xFF0000, 0.0),
    ]]
    img = bytearray(0x1500)
    img[0:len(vs)] = vs
    img[0x800:0x800 + len(fs)] = fs
    struct.pack_into("<6f", img, CONST_BASE, *VS_CONSTS)
    # Constant words 6/7 are loaded with LDC and used as integers by the VS.
    struct.pack_into("<II", img, CONST_BASE + 24, VERTEX_IN, VERTEX_OUT)
    # Fragment-shader constant word 0: 0 = gradient shading.
    struct.pack_into("<I", img, FS_CONST_BASE, 0)
    for i, (x, y, c, z) in enumerate(single[0]):
        struct.pack_into("<ffIf", img, VERTEX_IN + 16 * i, x, y, c, z)
    img_path = os.path.join(build, "triangle.img")
    open(img_path, "wb").write(img)

    single_script = f"""# Aurora triangle demo: VS -> raster -> FS -> ROP -> PPM
L 0x0 0x1 0x3 {CONST_BASE} 0x0
R {VERTEX_OUT} 0x1 {FRAG_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT}
LF 0x800 0x20 {FS_CONST_BASE} 0x0 0xa8
O {FRAG_BASE} {COLOR_BASE} 0x0 {COUNT_ADDR} {WIDTH} {HEIGHT} 0 0 0 0 0xf
D {VERTEX_OUT} 96 {os.path.join(build, 'triangle_vertices.bin')}
D {COUNT_ADDR} 4 {os.path.join(build, 'triangle_count.bin')}
P {COLOR_BASE} {WIDTH} {HEIGHT} {args.out}
"""
    script_path = os.path.join(build, "triangle.sim")
    open(script_path, "w").write(single_script)

    single_tris = build_triangles(single)
    single_frags = model_fragments(single_tris, gradient_shaded)
    single_cfg = RopConfig(frag_base=FRAG_BASE, color_base=COLOR_BASE,
                           depth_base=0, frag_count=len(single_frags),
                           width=WIDTH, height=HEIGHT, depth_enable=False,
                           depth_write=False, depth_func=DEPTH_LESS,
                           blend_mode=BLEND_NONE, write_mask=0xF)
    single_mem, single_res = expected_memory(
        single_frags, single_cfg, COLOR_BASE + WIDTH * HEIGHT * 4)

    if run_triangle:
        stats = run_sim(args.sim, img_path, script_path, args.max_cycles, args.perf_trace)
        check("single VS output", open(os.path.join(build, "triangle_vertices.bin"), "rb").read()
              == packed_vertices(single), "packed vertex records match the model")
        check("single raster count", stats.get("frags") == len(single_frags),
              f"hardware {stats.get('frags')} == model {len(single_frags)}")
        check("single ROP passed", stats.get("passed") == single_res.passed,
              f"hardware {stats.get('passed')}/{stats.get('total')} == model {single_res.passed}")
        covered = compare_image("single", args.out, single_mem)
        check("single coverage", covered > 1000, f"{covered} covered pixels")
        w, h, pixels = read_ppm(args.out)
        check("single center pixel", pixel(pixels, 64, 64) == (128, 128, 255),
              f"center RGB {pixel(pixels, 64, 64)}")
        check("single background pixel", pixel(pixels, 0, 0) == (0, 0, 0),
              f"corner RGB {pixel(pixels, 0, 0)}")
        print(f"info single: VS {stats.get('vs_cycles')} cycles, raster {stats.get('raster_cycles')} "
              f"cycles, FS {stats.get('fs_cycles')} cycles, ROP {stats.get('rop_cycles')} cycles, "
              f"{stats.get('frags')} fragments, {stats.get('cycles')} total cycles")
        ppm_to_png(args.out, os.path.splitext(args.out)[0] + ".png")
        print(f"png: {os.path.splitext(args.out)[0] + '.png'}")

    # ---------------------------------------------------------------- demo 2
    # Near opaque blue triangle first, then a far half-transparent red triangle.
    near_blue = (0xFFFF0000, 0.1)      # RGBA8 blue, opaque
    far_red = (0x800000FF, 0.9)        # RGBA8 red, alpha 128
    depth_tris_spec = [
        [(-0.25, 0.10, near_blue[0], near_blue[1]),
         (0.25, 0.10, near_blue[0], near_blue[1]),
         (0.0, -0.45, near_blue[0], near_blue[1])],
        [(-0.85, -0.85, far_red[0], far_red[1]),
         (0.85, -0.85, far_red[0], far_red[1]),
         (0.0, 0.85, far_red[0], far_red[1])],
    ]
    depth_img = bytearray(DEPTH_BASE + WIDTH * HEIGHT * 4)
    depth_img[0:len(vs)] = vs
    depth_img[0x800:0x800 + len(fs)] = fs
    # Per-triangle vertex-shader constants: gradient inputs + in/out base.
    for base, vin, vout in (
            (CONST_BASE, VERTEX_IN, VERTEX_OUT),
            (CONST_BASE + 0x40, VERTEX_IN + 0x60, VERTEX_OUT + 0x80)):
        struct.pack_into("<6f", depth_img, base, *VS_CONSTS)
        struct.pack_into("<II", depth_img, base + 24, vin, vout)
    struct.pack_into("<I", depth_img, FS_CONST_BASE, 1)  # flat shading
    for i, (x, y, c, z) in enumerate(depth_tris_spec[0]):
        struct.pack_into("<ffIf", depth_img, VERTEX_IN + 16 * i, x, y, c, z)
    for i, (x, y, c, z) in enumerate(depth_tris_spec[1]):
        struct.pack_into("<ffIf", depth_img, VERTEX_IN + 0x60 + 16 * i, x, y, c, z)
    # Clear the 24-bit depth buffer to the far plane (top byte 0xFF stays as is).
    for addr in range(DEPTH_BASE, DEPTH_BASE + WIDTH * HEIGHT * 4, 4):
        depth_img[addr:addr + 4] = b"\xff\xff\xff\xff"
    depth_img_path = os.path.join(build, "triangle_depth.img")
    open(depth_img_path, "wb").write(depth_img)

    depth_script = f"""# Aurora depth/blend demo: two triangles, ROP depth LESS + src-alpha
L 0x0 0x1 0x3 {CONST_BASE} 0x0
L 0x0 0x1 0x3 {CONST_BASE + 0x40} 0x0
R {VERTEX_OUT} 0x2 {FRAG_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT}
LF 0x800 0x20 {FS_CONST_BASE} 0x0 0xa8
O {FRAG_BASE} {COLOR_BASE} {DEPTH_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT} 1 1 0 1 0xf
D {VERTEX_OUT} 224 {os.path.join(build, 'triangle_depth_vertices.bin')}
D {COUNT_ADDR} 4 {os.path.join(build, 'triangle_depth_count.bin')}
D {DEPTH_BASE} {WIDTH * HEIGHT * 4} {os.path.join(build, 'triangle_depth_depth.bin')}
P {COLOR_BASE} {WIDTH} {HEIGHT} {args.out_depth}
"""
    depth_script_path = os.path.join(build, "triangle_depth.sim")
    open(depth_script_path, "w").write(depth_script)

    depth_tris = build_triangles(depth_tris_spec)
    depth_frags = model_fragments(depth_tris, flat_shaded)
    depth_cfg = RopConfig(frag_base=FRAG_BASE, color_base=COLOR_BASE,
                          depth_base=DEPTH_BASE, frag_count=len(depth_frags),
                          width=WIDTH, height=HEIGHT, depth_enable=True,
                          depth_write=True, depth_func=DEPTH_LESS,
                          blend_mode=BLEND_SRC_ALPHA, write_mask=0xF)
    depth_mem, depth_res = expected_memory(
        depth_frags, depth_cfg, DEPTH_BASE + WIDTH * HEIGHT * 4,
        depth_clear=(DEPTH_BASE, DEPTH_BASE + WIDTH * HEIGHT * 4))

    if run_depth:
        depth_perf = None
        if args.perf_trace:
            stem, ext = os.path.splitext(args.perf_trace)
            depth_perf = stem + "_depth" + (ext or ".json")
        stats = run_sim(args.sim, depth_img_path, depth_script_path, args.max_cycles, depth_perf)
        check("depth VS output", open(os.path.join(build, "triangle_depth_vertices.bin"), "rb").read()
              == packed_vertices(depth_tris_spec), "both triangles' packed records match the model")
        check("depth raster count", stats.get("frags") == len(depth_frags),
              f"hardware {stats.get('frags')} == model {len(depth_frags)}")
        check("depth ROP passed", stats.get("passed") == depth_res.passed,
              f"hardware {stats.get('passed')}/{stats.get('total')} == model {depth_res.passed} "
              f"({len(depth_frags) - depth_res.passed} fragments depth-rejected)")
        covered = compare_image("depth", args.out_depth, depth_mem)
        check("depth coverage", covered > 1000, f"{covered} covered pixels")

        depth_words = struct.unpack_from(
            f"<{WIDTH * HEIGHT}I",
            open(os.path.join(build, "triangle_depth_depth.bin"), "rb").read())
        expected_depth = struct.unpack_from(
            f"<{WIDTH * HEIGHT}I", depth_mem, DEPTH_BASE)
        bad_depth = sum(1 for got, exp in zip(depth_words, expected_depth) if got != exp)
        check("depth buffer", bad_depth == 0,
              f"all {WIDTH * HEIGHT} depth words match the ROP model"
              if bad_depth == 0 else f"{bad_depth} depth mismatches")

        w, h, pixels = read_ppm(args.out_depth)
        near_px = pixel(pixels, 64, 64)
        # A pixel covered only by the large triangle: below the small triangle's
        # lowest point and near the middle of the large triangle.
        back_px = pixel(pixels, 64, 110)
        near_depth = vs_transform(0.0, 0.0, near_blue[1])[2] & 0xFFFFFF
        back_depth = vs_transform(0.0, 0.0, far_red[1])[2] & 0xFFFFFF
        pix_near = 64 + 64 * WIDTH
        pix_back = 64 + 110 * WIDTH
        check("depth=0.1 near triangle wins overlap (depth rejects far red)",
              near_px == (0, 0, 255) and (depth_words[pix_near] & 0xFFFFFF) == near_depth,
              f"overlap RGB {near_px} depth 0x{depth_words[pix_near]:08x} (near 0x{near_depth:06x})")
        check("back triangle visible where uncovered",
              back_px == (128, 0, 0) and (depth_words[pix_back] & 0xFFFFFF) == back_depth,
              f"back-only RGB {back_px} depth 0x{depth_words[pix_back]:08x} (far 0x{back_depth:06x})")
        check("alpha midpoint in uncovered far triangle", back_px == (128, 0, 0),
              "RGBA (255,0,0,128) over black -> (128,0,0)")
        print(f"info depth: VS {stats.get('vs_cycles')} cycles, raster {stats.get('raster_cycles')} "
              f"cycles, FS {stats.get('fs_cycles')} cycles, ROP {stats.get('rop_cycles')} cycles, "
              f"{stats.get('frags')} fragments, {stats.get('passed')} passed, "
              f"{stats.get('cycles')} total cycles")
        ppm_to_png(args.out_depth, os.path.splitext(args.out_depth)[0] + ".png")
        print(f"png: {os.path.splitext(args.out_depth)[0] + '.png'}")

    # ---------------------------------------------------------------- demo 3
    # G6.3 early-Z: draw a near triangle first (writes depth), then a far
    # triangle as a second draw. A depth-test-only ROP pass compacts the far
    # fragment stream before the FS, so occluded fragments never launch FS
    # work. The final colour/depth buffers must be identical to the plain
    # late-Z model for the same scene.
    #
    # This stage runs 32x32: the full-GPU RTL model runs at a few hundred
    # cycles/s, and the 128x128 pair would take tens of minutes. The base
    # 128x128 demos above are unchanged.
    if not run_earlyz:
        return 0
    WIDTH = HEIGHT = 32
    ez_specs = [
        [(-0.5, -0.5, near_blue[0], 0.25),
         (0.5, -0.5, near_blue[0], 0.25),
         (0.0, 0.5, near_blue[0], 0.25)],
        [(-0.95, -0.95, far_red[0], 0.75),
         (0.95, -0.95, far_red[0], 0.75),
         (0.0, 0.95, far_red[0], 0.75)],
    ]
    ez_out = os.path.join(build, "triangle_earlyz.ppm")
    ez_script = f"""# Aurora early-Z demo: near draw, then far draw with an early-Z pass
L 0x0 0x1 0x3 {CONST_BASE} 0x0
R {VERTEX_OUT} 0x1 {FRAG_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT}
LF 0x800 0x20 {FS_CONST_BASE} 0x0 0xa8
O {FRAG_BASE} {COLOR_BASE} {DEPTH_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT} 1 1 0 1 0xf
L 0x0 0x1 0x3 {CONST_BASE + 0x40} 0x0
R {VERTEX_OUT + 0x80} 0x1 {FRAG_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT}
O {FRAG_BASE} {COLOR_BASE} {DEPTH_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT} 1 0 0 1 0xf \
0 0 0 7 0 255 255 0 0 0 0 0 0 0 0 0 1 15 0 0 1 {COUNT_ADDR}
LF 0x800 0x20 {FS_CONST_BASE} 0x0 0x174
O {FRAG_BASE} {COLOR_BASE} {DEPTH_BASE} {COUNT_ADDR} {WIDTH} {HEIGHT} 1 1 0 1 0xf
D {COUNT_ADDR} 4 {os.path.join(build, 'triangle_earlyz_count.bin')}
D {DEPTH_BASE} {WIDTH * HEIGHT * 4} {os.path.join(build, 'triangle_earlyz_depth.bin')}
P {COLOR_BASE} {WIDTH} {HEIGHT} {ez_out}
"""
    ez_script_path = os.path.join(build, "triangle_earlyz.sim")
    open(ez_script_path, "w").write(ez_script)

    ez_img = bytearray(DEPTH_BASE + WIDTH * HEIGHT * 4)
    ez_img[0:len(vs)] = vs
    ez_img[0x800:0x800 + len(fs)] = fs
    ez_vs_consts = [0.5, -0.5, float(WIDTH), 65536.0, 16777215.0, 1.0]
    for base, vin, vout in (
            (CONST_BASE, VERTEX_IN, VERTEX_OUT),
            (CONST_BASE + 0x40, VERTEX_IN + 0x60, VERTEX_OUT + 0x80)):
        struct.pack_into("<6f", ez_img, base, *ez_vs_consts)
        struct.pack_into("<II", ez_img, base + 24, vin, vout)
    struct.pack_into("<I", ez_img, FS_CONST_BASE, 1)  # flat shading
    for i, (x, y, c, z) in enumerate(ez_specs[0]):
        struct.pack_into("<ffIf", ez_img, VERTEX_IN + 16 * i, x, y, c, z)
    for i, (x, y, c, z) in enumerate(ez_specs[1]):
        struct.pack_into("<ffIf", ez_img, VERTEX_IN + 0x60 + 16 * i, x, y, c, z)
    for addr in range(DEPTH_BASE, DEPTH_BASE + WIDTH * HEIGHT * 4, 4):
        ez_img[addr:addr + 4] = b"\xff\xff\xff\xff"
    ez_img_path = os.path.join(build, "triangle_earlyz.img")
    open(ez_img_path, "wb").write(ez_img)

    # Independent late-Z model for the 32x32 pair, then the early-Z model:
    # seed the depth buffer with the near draw and reject far fragments that
    # fail LESS before shading.
    ez_tris = build_triangles(ez_specs)
    ez_frags = model_fragments(ez_tris, flat_shaded)
    ez_cfg = RopConfig(frag_base=FRAG_BASE, color_base=COLOR_BASE,
                       depth_base=DEPTH_BASE, frag_count=len(ez_frags),
                       width=WIDTH, height=HEIGHT, depth_enable=True,
                       depth_write=True, depth_func=DEPTH_LESS,
                       blend_mode=BLEND_SRC_ALPHA, write_mask=0xF)
    ez_mem, ez_res = expected_memory(
        ez_frags, ez_cfg, DEPTH_BASE + WIDTH * HEIGHT * 4,
        depth_clear=(DEPTH_BASE, DEPTH_BASE + WIDTH * HEIGHT * 4))
    ez_expected_depth = struct.unpack_from(
        f"<{WIDTH * HEIGHT}I", ez_mem, DEPTH_BASE)

    near_by_pixel = {}
    far_frags = []
    for frag in ez_frags:
        if frag.tri == 0:
            near_by_pixel[frag.y * WIDTH + frag.x] = frag.depth & 0xFFFFFF
        else:
            far_frags.append(frag)
    rejected = sum(
        1 for frag in far_frags
        if frag.y * WIDTH + frag.x in near_by_pixel and
        not ((frag.depth & 0xFFFFFF) < near_by_pixel[frag.y * WIDTH + frag.x]))
    ez_shaded = len(far_frags) - rejected
    ez_perf = None
    if args.perf_trace:
        stem, ext = os.path.splitext(args.perf_trace)
        ez_perf = stem + "_earlyz" + (ext or ".json")
    stats = run_sim(args.sim, ez_img_path, ez_script_path, args.max_cycles, ez_perf)
    # The z* counters are read-only and persist across the following normal
    # ROP job, so both the early-Z job and the late-Z job print the same
    # values. The first match is the actual early-Z pass.
    find_ez = [r for r in stats.get("rops", [])
               if r["tested"] > 0 and r["rejected"] > 0]
    check("early-Z pass ran", len(find_ez) >= 1,
          "the early-Z job reported rejected fragments (the late-Z job "
          "repeats the read-only counters)")
    ez = find_ez[0] if find_ez else {"tested": 0, "rejected": 0, "shaded": 0,
                                     "ez_cycles": 0}
    check("early-Z tested count", ez["tested"] == len(far_frags),
          f"tested {ez['tested']} == far fragments {len(far_frags)}")
    check("early-Z rejects occluded far fragments",
          ez["rejected"] == rejected and rejected > 0,
          f"rejected {ez['rejected']} == model {rejected}")
    check("early-Z survivors", ez["shaded"] == ez_shaded,
          f"shaded {ez['shaded']} == model {ez_shaded}")
    grid_early = (ez_shaded + 31) // 32
    grid_none = (len(far_frags) + 31) // 32
    check("early-Z drops FS workgroups", grid_early < grid_none,
          f"FS grid {grid_early} < {grid_none} without early-Z "
          f"({ez_shaded}/{len(far_frags)} fragments shaded)")
    covered = compare_image("early-z", ez_out, ez_mem)
    check("early-Z coverage matches the late-Z model", covered > 300,
          f"{covered} covered pixels")
    ez_depth = struct.unpack_from(
        f"<{WIDTH * HEIGHT}I",
        open(os.path.join(build, "triangle_earlyz_depth.bin"), "rb").read())
    bad_ez_depth = sum(1 for got, exp in zip(ez_depth, ez_expected_depth)
                       if got != exp)
    check("early-Z depth buffer identical",
          bad_ez_depth == 0,
          f"all {WIDTH * HEIGHT} depth words match the late-Z model"
          if bad_ez_depth == 0 else f"{bad_ez_depth} depth mismatches")
    ez_count = struct.unpack(
        "<I", open(os.path.join(build, "triangle_earlyz_count.bin"), "rb").read())[0]
    check("early-Z count word", ez_count == ez_shaded,
          f"count {ez_count} == shaded {ez_shaded}")
    check("early-Z late-Z ROP passed model", ez_res.passed > 0,
          f"late-Z model {ez_res.passed} passed")
    print(f"info early-z: tested {ez['tested']}, rejected {ez['rejected']}, "
          f"shaded {ez['shaded']}, {ez['ez_cycles']} early-Z cycles, "
          f"FS grid {grid_early} vs {grid_none}, "
          f"{stats.get('cycles')} total cycles")
    ppm_to_png(ez_out, os.path.splitext(ez_out)[0] + ".png")
    print(f"png: {os.path.splitext(ez_out)[0] + '.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
