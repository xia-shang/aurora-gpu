#!/usr/bin/env python3
"""Directed RTL G6.5 4x MSAA test (edge/interior/depth/resolve).

Runs one ``aurora_sim`` script that drives the raw ``R`` (raster) and ``O``
(ROP) commands.  Two rectangles overlap at a vertical edge at screen
``x = 32.5``: a far full-screen red rectangle followed by a near left green
rectangle.  The fixed 4x sample pattern is the same one the host reference
rasterizer uses, so column 32 owns samples 0 and 2 of the near rectangle and
samples 1 and 3 of the far one.  The ROP performs the per-sample depth test /
depth write / colour write and then resolves 4x to 1x with the exact average.

The test compares every byte of the 4x colour attachment, the 4x depth
attachment (the depth-resolve evidence) and the 1x resolve against an
independent model of the fixed pattern and the per-sample ROP.  It also checks
that the rasterizer and ROP reject unsupported 2x/8x sample counts loudly.

Usage: PYTHONPATH=sw:tests python3 tests/graphics/run_msaa.py [--sim PATH]
Exit codes: 0 pass, 1 failure, 77 skip (no simulator).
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

WIDTH = 64
HEIGHT = 64
M32 = 0xFFFFFFFF

CODE_BASE = 0x0
CONST_BASE = 0x700
VBASE = 0x1000
COUNT = 0x800
FRAG_BASE = 0x10000
COLOR_BASE = 0x200000
DEPTH_BASE = 0x220000
RESOLVE_BASE = 0x240000

# Fixed D3D/Vulkan 4x positions, identical to the host rasterizer.
SAMPLES = ((0.375, 0.125), (0.875, 0.375),
           (0.125, 0.625), (0.625, 0.875))

DEPTH_FAR = 0xC00000
DEPTH_NEAR = 0x400000
RED = 0xFF0000FF       # A<<24|B<<16|G<<8|R, opaque red
GREEN = 0xFF00FF00     # opaque green
BLACK_OPAQUE = 0xFF000000


def fixed(px: float) -> int:
    return int(round(px * 65536.0))


def vertex_record(x: float, y: float, depth: int, color: int) -> bytes:
    return struct.pack("<8I", fixed(x) & M32, fixed(y) & M32,
                       depth & 0xFFFFFF, 0x10000, color & M32, 0, 0, 0)


def triangle_record(vertices: list[tuple[float, float, int, int]]) -> bytes:
    return b"".join(vertex_record(*v) for v in vertices)


def edge(ax: float, ay: float, bx: float, by: float,
         px: float, py: float) -> float:
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def is_top_left(ax: float, ay: float, bx: float, by: float) -> bool:
    dx = bx - ax
    dy = by - ay
    return (dy == 0.0 and dx > 0.0) or dy < 0.0


def edge_inside(e: float, ax: float, ay: float, bx: float, by: float) -> bool:
    return e > 0.0 or (e == 0.0 and is_top_left(ax, ay, bx, by))


def shaped_triangle(v0, v1, v2, px: float, py: float) -> bool:
    """Coverage of one sample under the canonical top-left rule."""
    e0 = edge(v0[0], v0[1], v1[0], v1[1], px, py)
    e1 = edge(v1[0], v1[1], v2[0], v2[1], px, py)
    e2 = edge(v2[0], v2[1], v0[0], v0[1], px, py)
    pos = (edge_inside(e0, v0[0], v0[1], v1[0], v1[1]) and
           edge_inside(e1, v1[0], v1[1], v2[0], v2[1]) and
           edge_inside(e2, v2[0], v2[1], v0[0], v0[1]))
    if pos:
        return True
    return (edge_inside(-e0, v1[0], v1[1], v0[0], v0[1]) and
            edge_inside(-e1, v2[0], v2[1], v1[0], v1[1]) and
            edge_inside(-e2, v0[0], v0[1], v2[0], v2[1]))


def triangles():
    # (x, y, depth, color) in 16.16 screen coordinates.
    far = [
        [(0, 0, DEPTH_FAR, RED), (64, 0, DEPTH_FAR, RED),
         (64, 64, DEPTH_FAR, RED)],
        [(0, 0, DEPTH_FAR, RED), (64, 64, DEPTH_FAR, RED),
         (0, 64, DEPTH_FAR, RED)],
    ]
    near = [
        [(0, 0, DEPTH_NEAR, GREEN), (32.5, 0, DEPTH_NEAR, GREEN),
         (32.5, 64, DEPTH_NEAR, GREEN)],
        [(0, 0, DEPTH_NEAR, GREEN), (32.5, 64, DEPTH_NEAR, GREEN),
         (0, 64, DEPTH_NEAR, GREEN)],
    ]
    return far, near


def expected_fragments():
    """Fragment sequence and per-sample coverage/depth in raster order."""
    far, near = triangles()
    frags = []  # (coverage, depth[4], color)
    for tri in far + near:
        depth = tri[0][2]
        color = tri[0][3]
        for y in range(HEIGHT):
            for x in range(WIDTH):
                mask = 0
                fills = []
                for s, (ox, oy) in enumerate(SAMPLES):
                    if shaped_triangle(tri[0], tri[1], tri[2],
                                       x + ox, y + oy):
                        mask |= 1 << s
                        fills.append(depth)
                    else:
                        fills.append(0)
                if mask:
                    frags.append((mask, fills, color))
    return frags


def expected_memory():
    frags = expected_fragments()
    color = bytearray(WIDTH * HEIGHT * 16)
    depth = bytearray(WIDTH * HEIGHT * 16)
    for i in range(WIDTH * HEIGHT):
        for s in range(4):
            struct.pack_into("<I", color, i * 16 + 4 * s, BLACK_OPAQUE)
            struct.pack_into("<I", depth, i * 16 + 4 * s, 0xFFFFFF)
    # Replay the fragment sequence in the same (triangle, row, column) order
    # used to build frags; a fragment index alone does not carry x/y.
    for tri in sum(triangles(), []):
        src_color = tri[0][3]
        for y in range(HEIGHT):
            for x in range(WIDTH):
                mask = 0
                for s, (ox, oy) in enumerate(SAMPLES):
                    if shaped_triangle(tri[0], tri[1], tri[2],
                                       x + ox, y + oy):
                        mask |= 1 << s
                if not mask:
                    continue
                pixel = y * WIDTH + x
                for s in range(4):
                    if not (mask >> s) & 1:
                        continue
                    off = pixel * 16 + 4 * s
                    dst_depth = struct.unpack_from("<I", depth, off)[0] & 0xFFFFFF
                    if tri[0][2] < dst_depth:
                        struct.pack_into("<I", depth, off, tri[0][2])
                        struct.pack_into("<I", color, off, src_color)
    resolve = bytearray(WIDTH * HEIGHT * 4)
    for p in range(WIDTH * HEIGHT):
        for c in range(4):
            total = 0
            for s in range(4):
                total += color[p * 16 + 4 * s + c]
            resolve[p * 4 + c] = (total + 2) // 4
    return frags, color, depth, resolve


def assemble(src: str, out_hex: str, out_img: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src, "-o", out_hex,
         "--image", out_img],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def build_image(fs_code: bytes) -> tuple[bytearray, int]:
    far, near = triangles()
    image = bytearray(RESOLVE_BASE + WIDTH * HEIGHT * 4)
    image[CODE_BASE:CODE_BASE + len(fs_code)] = fs_code
    off = VBASE
    for tri in far + near:
        image[off:off + 128] = triangle_record(tri)
        off += 128
    for p in range(WIDTH * HEIGHT):
        for s in range(4):
            struct.pack_into("<I", image, COLOR_BASE + p * 16 + 4 * s,
                             BLACK_OPAQUE)
            struct.pack_into("<I", image, DEPTH_BASE + p * 16 + 4 * s,
                             0xFFFFFF)
    return image, off - VBASE


def run_sim(sim: str, image: bytes, script: str, outdir: str,
            name: str, max_cycles: str) -> subprocess.CompletedProcess:
    os.makedirs(outdir, exist_ok=True)
    image_path = os.path.join(outdir, f"{name}.img")
    script_path = os.path.join(outdir, f"{name}.sim")
    open(image_path, "wb").write(image)
    open(script_path, "w").write(script)
    cmd = [sim, "--image", image_path, "--script", script_path,
           "--max-cycles", max_cycles, "--quiet"]
    print("running:", " ".join(cmd))
    return subprocess.run(cmd, capture_output=True, text=True)


def read_u32(path: str) -> int:
    return struct.unpack("<I", open(path, "rb").read(4))[0]


def check(name: str, cond: bool, detail: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "msaa"))
    ap.add_argument("--max-cycles", default="30000000")
    args = ap.parse_args()
    if not args.sim:
        args.sim = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
    if not os.access(args.sim, os.X_OK):
        skip(f"simulator '{args.sim}' is not executable")

    frags, want_color, want_depth, want_resolve = expected_memory()
    os.makedirs(args.out, exist_ok=True)
    fs_src = os.path.join(ROOT, "tests/programs/gfx_msaa_fs.s")
    fs_img = os.path.join(args.out, "msaa_fs.img")
    assemble(fs_src, os.path.join(args.out, "msaa_fs.hex"), fs_img)
    fs_code = open(fs_img, "rb").read()
    image, vb_bytes = build_image(fs_code)
    fs_grid = (len(frags) + 31) // 32

    # O fields: 11 legacy fields + colorFormat depthFormat stencilEnable
    # stencilFunc ref readMask writeMask sfail zfail zpass stencilBase
    # clearMask color0 color1 depth stencil + samples sampleMask resolveBase
    # resolveEnable.
    rop_fields = [FRAG_BASE, COLOR_BASE, DEPTH_BASE, COUNT, WIDTH, HEIGHT,
                  1, 1, 0, 0, 0xF,
                  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                  4, 0xF, RESOLVE_BASE, 1]
    rop = " ".join(f"0x{v:x}" if i in (0, 1, 2, 3, 29) else str(v)
                   for i, v in enumerate(rop_fields))
    script = f"""# G6.5 4x MSAA: far full rect, then near left rect (edge x=32.5)
R 0x{VBASE:x} 4 0x{FRAG_BASE:x} 0x{COUNT:x} {WIDTH} {HEIGHT} \
0 0 {WIDTH} {HEIGHT} 0 0 0 4
L 0x{CODE_BASE:x} {fs_grid} 32 0x{CONST_BASE:x} 0x0
O {rop}
D 0x{COUNT:x} 4 {args.out}/msaa_count.bin
D 0x{COLOR_BASE:x} {len(want_color)} {args.out}/msaa_color.bin
D 0x{DEPTH_BASE:x} {len(want_depth)} {args.out}/msaa_depth.bin
D 0x{RESOLVE_BASE:x} {len(want_resolve)} {args.out}/msaa_resolve.bin
"""
    proc = run_sim(args.sim, image, script, args.out, "msaa", args.max_cycles)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"simulator exited {proc.returncode}")

    count = read_u32(os.path.join(args.out, "msaa_count.bin"))
    check("fragment count", count == len(frags),
          f"rtl {count} == model {len(frags)}")
    got_color = open(os.path.join(args.out, "msaa_color.bin"), "rb").read()
    got_depth = open(os.path.join(args.out, "msaa_depth.bin"), "rb").read()
    got_resolve = open(os.path.join(args.out, "msaa_resolve.bin"), "rb").read()
    check("4x colour attachment", got_color == bytes(want_color),
          "every per-sample RGBA8 byte matches the model")
    check("4x depth attachment", got_depth == bytes(want_depth),
          "every per-sample D24 word matches the model")
    check("1x resolve", got_resolve == bytes(want_resolve),
          "resolve is round((s0+s1+s2+s3)/4) for every channel")

    # Directed evidence: the edge column, an interior column and an exterior
    # column of the resolved image, and the per-sample depth split at x=32.
    def res(x: int, y: int) -> tuple[int, int, int, int]:
        off = (y * WIDTH + x) * 4
        return tuple(got_resolve[off:off + 4])

    def sample(x: int, y: int, s: int) -> tuple[int, int, int, int]:
        off = (y * WIDTH + x) * 16 + s * 4
        return tuple(got_color[off:off + 4])

    green = (0, 255, 0, 255)
    red = (255, 0, 0, 255)
    for y in (0, 31, 63):
        check(f"interior column x=31 y={y}", res(31, y) == green,
              f"{res(31, y)}")
        check(f"edge column x=32 y={y}", res(32, y) == (128, 128, 0, 255),
              f"{res(32, y)}")
        check(f"exterior column x=33 y={y}", res(33, y) == red,
              f"{res(33, y)}")
        for s in range(4):
            want = green if s in (0, 2) else red
            check(f"edge colour sample {s} y={y}", sample(32, y, s) == want,
                  f"{sample(32, y, s)}")
            dw = struct.unpack_from(
                "<I", got_depth, ((y * WIDTH + 32) * 16) + 4 * s)[0] & 0xFFFFFF
            want_d = DEPTH_NEAR if s in (0, 2) else DEPTH_FAR
            check(f"edge depth sample {s} y={y}", dw == want_d,
                  f"0x{dw:06x}")

    # Negative cases: unsupported sample counts must fault, never fall back.
    bad_r = f"R 0x{VBASE:x} 1 0x{FRAG_BASE:x} 0x{COUNT:x} {WIDTH} {HEIGHT} " \
            f"0 0 {WIDTH} {HEIGHT} 0 0 0 8\n"
    proc = run_sim(args.sim, image, bad_r, args.out, "msaa_bad_raster",
                   args.max_cycles)
    check("rasterizer rejects 8x", proc.returncode != 0 and
          "raster FAULT" in proc.stderr, "fault reported, no silent 1x")
    bad_fields = list(rop_fields)
    bad_fields[27] = 2
    bad_o = "O " + " ".join(
        f"0x{v:x}" if i in (0, 1, 2, 3, 29) else str(v)
        for i, v in enumerate(bad_fields)) + "\n"
    proc = run_sim(args.sim, image, bad_o, args.out, "msaa_bad_rop",
                   args.max_cycles)
    check("ROP rejects 2x", proc.returncode != 0 and
          "rop FAULT" in proc.stderr, "fault reported, no silent 1x")

    print(f"info msaa: {count} fragments, {len(want_color)} colour bytes, "
          f"{len(want_depth)} depth bytes, {len(want_resolve)} resolve bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
