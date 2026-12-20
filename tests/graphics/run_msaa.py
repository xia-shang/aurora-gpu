#!/usr/bin/env python3
"""Directed RTL G6.5 4x/8x MSAA test (edge/interior/depth/resolve).

Runs one ``aurora_sim`` script per sample count that drives the raw ``R``
(raster) and ``O`` (ROP) commands.  Two rectangles overlap at a vertical edge
at screen ``x = 32.5``: a far full-screen red rectangle followed by a near left
green rectangle.  The fixed 4x/8x sample patterns are the same ones the host
reference rasterizer uses, so column 32 owns a deterministic split of near
and far samples at each count.  The ROP performs the per-sample depth test /
depth write / colour write and then resolves Nx to 1x with the exact average.

The test compares every byte of the Nx colour attachment, the Nx depth
attachment (the depth-resolve evidence) and the 1x resolve against an
independent model of the fixed pattern and the per-sample ROP.  It also checks
that the rasterizer and ROP reject unsupported sample counts, derivatives
without an interpolation block, MSAA+stencil, bounded 4x/8x MSAA per-sample
early-Z/Hi-Z and unsupported
resolve modes/RGBA16
secondary targets loudly, and it re-runs the whole 4x case as a regression
while 8x is added alongside it. G6.5c non-RGBA8 MSAA colour and depth/stencil
resolve breadth are covered by `test_msaa_breadth`/`run_msaa_breadth_rtl.py`
and the host-window `run_rop_v2.py` cases.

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
SAMPLES4 = ((0.375, 0.125), (0.875, 0.375),
            (0.125, 0.625), (0.625, 0.875))
# Standard Vulkan/D3D 8x positions, identical to the host rasterizer.
SAMPLES8 = ((0.5625, 0.3125), (0.4375, 0.6875),
            (0.8125, 0.5625), (0.3125, 0.1875),
            (0.1875, 0.8125), (0.0625, 0.4375),
            (0.6875, 0.9375), (0.9375, 0.0625))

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


def sample_mask(tri, x: int, y: int, positions) -> int:
    mask = 0
    for s, (ox, oy) in enumerate(positions):
        if shaped_triangle(tri[0], tri[1], tri[2], x + ox, y + oy):
            mask |= 1 << s
    return mask


def expected_fragments(positions):
    """Fragment sequence and per-sample coverage in raster order."""
    far, near = triangles()
    frags = []  # (coverage, depth, color)
    for tri in far + near:
        depth = tri[0][2]
        color = tri[0][3]
        for y in range(HEIGHT):
            for x in range(WIDTH):
                mask = sample_mask(tri, x, y, positions)
                if mask:
                    frags.append((mask, depth, color))
    return frags


def expected_memory(positions):
    samples = len(positions)
    frags = expected_fragments(positions)
    color = bytearray(WIDTH * HEIGHT * 4 * samples)
    depth = bytearray(WIDTH * HEIGHT * 4 * samples)
    for i in range(WIDTH * HEIGHT):
        for s in range(samples):
            struct.pack_into("<I", color, i * 4 * samples + 4 * s,
                             BLACK_OPAQUE)
            struct.pack_into("<I", depth, i * 4 * samples + 4 * s, 0xFFFFFF)
    # Replay the fragment sequence in the same (triangle, row, column) order
    # used to build frags; a fragment index alone does not carry x/y.
    for tri in sum(triangles(), []):
        src_color = tri[0][3]
        for y in range(HEIGHT):
            for x in range(WIDTH):
                mask = sample_mask(tri, x, y, positions)
                if not mask:
                    continue
                pixel = y * WIDTH + x
                for s in range(samples):
                    if not (mask >> s) & 1:
                        continue
                    off = pixel * 4 * samples + 4 * s
                    dst_depth = struct.unpack_from("<I", depth, off)[0] & 0xFFFFFF
                    if tri[0][2] < dst_depth:
                        struct.pack_into("<I", depth, off, tri[0][2])
                        struct.pack_into("<I", color, off, src_color)
    resolve = bytearray(WIDTH * HEIGHT * 4)
    for p in range(WIDTH * HEIGHT):
        for c in range(4):
            total = 0
            for s in range(samples):
                total += color[p * 4 * samples + 4 * s + c]
            resolve[p * 4 + c] = (total + samples // 2) // samples
    return frags, color, depth, resolve


def assemble(src: str, out_hex: str, out_img: str) -> None:
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src, "-o", out_hex,
         "--image", out_img],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def build_image(fs_code: bytes, samples: int) -> tuple[bytearray, int]:
    far, near = triangles()
    image = bytearray(RESOLVE_BASE + WIDTH * HEIGHT * 4)
    image[CODE_BASE:CODE_BASE + len(fs_code)] = fs_code
    off = VBASE
    for tri in far + near:
        image[off:off + 128] = triangle_record(tri)
        off += 128
    for p in range(WIDTH * HEIGHT):
        for s in range(samples):
            struct.pack_into("<I", image, COLOR_BASE + p * 4 * samples + 4 * s,
                             BLACK_OPAQUE)
            struct.pack_into("<I", image, DEPTH_BASE + p * 4 * samples + 4 * s,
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


def rop_script(fields: list[int]) -> str:
    addr_fields = (0, 1, 2, 3, 29, 39, 43, 47, 51, 52, 53)
    return "O " + " ".join(
        f"0x{v:x}" if i in addr_fields else str(v)
        for i, v in enumerate(fields))


def rop_fields(samples: int) -> list[int]:
    # O fields: 11 legacy fields + colorFormat depthFormat stencilEnable
    # stencilFunc ref readMask writeMask sfail zfail zpass stencilBase
    # clearMask color0 color1 depth stencil + samples sampleMask resolveBase
    # resolveEnable.
    mask = 0xFF if samples == 8 else 0xF
    return [FRAG_BASE, COLOR_BASE, DEPTH_BASE, COUNT, WIDTH, HEIGHT,
            1, 1, 0, 0, 0xF,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            samples, mask, RESOLVE_BASE, 1]


def run_case(sim: str, args: argparse.Namespace, fs_code: bytes,
             samples: int, positions) -> tuple[int, int, int, int]:
    """Run one Nx draw and check every attachment byte against the model."""
    frags, want_color, want_depth, want_resolve = expected_memory(positions)
    image, _vb_bytes = build_image(fs_code, samples)
    fs_grid = (len(frags) + 31) // 32
    tag = f"msaa{samples}x"
    raster = (f"R 0x{VBASE:x} 4 0x{FRAG_BASE:x} 0x{COUNT:x} {WIDTH} {HEIGHT} "
              f"0 0 {WIDTH} {HEIGHT} 0 0 0 {samples}\n")
    script = f"""# G6.5 {samples}x MSAA: far full rect, then near left rect (edge x=32.5)
{raster}L 0x{CODE_BASE:x} {fs_grid} 32 0x{CONST_BASE:x} 0x0
{rop_script(rop_fields(samples))}
D 0x{COUNT:x} 4 {args.out}/{tag}_count.bin
D 0x{COLOR_BASE:x} {len(want_color)} {args.out}/{tag}_color.bin
D 0x{DEPTH_BASE:x} {len(want_depth)} {args.out}/{tag}_depth.bin
D 0x{RESOLVE_BASE:x} {len(want_resolve)} {args.out}/{tag}_resolve.bin
"""
    proc = run_sim(args.sim, image, script, args.out, tag, args.max_cycles)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"simulator exited {proc.returncode}")

    count = read_u32(os.path.join(args.out, f"{tag}_count.bin"))
    check(f"{samples}x fragment count", count == len(frags),
          f"rtl {count} == model {len(frags)}")
    got_color = open(os.path.join(args.out, f"{tag}_color.bin"), "rb").read()
    got_depth = open(os.path.join(args.out, f"{tag}_depth.bin"), "rb").read()
    got_resolve = open(os.path.join(args.out, f"{tag}_resolve.bin"), "rb").read()
    check(f"{samples}x colour attachment", got_color == bytes(want_color),
          f"every per-sample RGBA8 byte matches the model "
          f"({len(want_color)} B)")
    check(f"{samples}x depth attachment", got_depth == bytes(want_depth),
          f"every per-sample D24 word matches the model "
          f"({len(want_depth)} B)")
    check(f"{samples}x 1x resolve", got_resolve == bytes(want_resolve),
          f"resolve is round((s0+...+s{samples - 1})/{samples}) for every "
          f"channel ({len(want_resolve)} B)")

    # Directed evidence: the edge column, an interior column and an exterior
    # column of the resolved image, plus the per-sample split at x=32.
    def res(x: int, y: int) -> tuple[int, ...]:
        off = (y * WIDTH + x) * 4
        return tuple(got_resolve[off:off + 4])

    def sample(x: int, y: int, s: int) -> tuple[int, ...]:
        off = (y * WIDTH + x) * 4 * samples + s * 4
        return tuple(got_color[off:off + 4])

    near_mask = [1 if (32 + ox) < 32.5 else 0 for ox, oy in positions]
    check(f"{samples}x edge split", 0 < sum(near_mask) < samples,
          f"near samples {[s for s, v in enumerate(near_mask) if v]} of "
          f"0..{samples - 1}")
    green = (0, 255, 0, 255)
    red = (255, 0, 0, 255)
    for y in (0, 31, 63):
        check(f"{samples}x interior column x=31 y={y}", res(31, y) == green,
              f"{res(31, y)}")
        check(f"{samples}x edge column x=32 y={y}",
              res(32, y) == (128, 128, 0, 255), f"{res(32, y)}")
        check(f"{samples}x exterior column x=33 y={y}", res(33, y) == red,
              f"{res(33, y)}")
        for s in range(samples):
            want = green if near_mask[s] else red
            check(f"{samples}x edge colour sample {s} y={y}",
                  sample(32, y, s) == want, f"{sample(32, y, s)}")
            dw = struct.unpack_from(
                "<I", got_depth,
                ((y * WIDTH + 32) * 4 * samples) + 4 * s)[0] & 0xFFFFFF
            want_d = DEPTH_NEAR if near_mask[s] else DEPTH_FAR
            check(f"{samples}x edge depth sample {s} y={y}", dw == want_d,
                  f"0x{dw:06x}")

    print(f"info {samples}x: {count} fragments, {len(want_color)} colour "
          f"bytes, {len(want_depth)} depth bytes, "
          f"{len(want_resolve)} resolve bytes")
    return count, len(want_color), len(want_depth), len(want_resolve)


# ---------------------------------------------------------------------------
# G6.5 raw RTL sample-rate shading (per-sample records at 4x and 8x)
# ---------------------------------------------------------------------------

SAMP_W = 16
SAMP_H = 16
SAMP_EDGE = 8.5
SAMP_FRAG_BASE = 0x10000
SAMP_COLOR_BASE = 0x200000
SAMP_DEPTH_BASE = 0x220000
SAMP_RESOLVE_BASE = 0x240000


def samp_triangles():
    w, h = float(SAMP_W), float(SAMP_H)
    far = [
        [(0, 0, DEPTH_FAR, RED), (w, 0, DEPTH_FAR, RED),
         (w, h, DEPTH_FAR, RED)],
        [(0, 0, DEPTH_FAR, RED), (w, h, DEPTH_FAR, RED),
         (0, h, DEPTH_FAR, RED)],
    ]
    near = [
        [(0, 0, DEPTH_NEAR, GREEN), (SAMP_EDGE, 0, DEPTH_NEAR, GREEN),
         (SAMP_EDGE, h, DEPTH_NEAR, GREEN)],
        [(0, 0, DEPTH_NEAR, GREEN), (SAMP_EDGE, h, DEPTH_NEAR, GREEN),
         (0, h, DEPTH_NEAR, GREEN)],
    ]
    return far, near


def samp_expected(positions, shaded_samples: int = 0):
    samples = len(positions)
    far, near = samp_triangles()
    pixels = SAMP_W * SAMP_H
    color = bytearray(pixels * 4 * samples)
    depth = bytearray(pixels * 4 * samples)
    for p in range(pixels):
        for s in range(samples):
            struct.pack_into("<I", color, (p * samples + s) * 4,
                             BLACK_OPAQUE)
            struct.pack_into("<I", depth, (p * samples + s) * 4, 0xFFFFFF)
    n_shade = samples if shaded_samples == 0 else shaded_samples
    frag_count = 0
    for tri in far + near:
        tri_depth = tri[0][2]
        base_color = tri[0][3]
        for y in range(SAMP_H):
            for x in range(SAMP_W):
                mask = sample_mask(tri, x, y, positions)
                if not mask:
                    continue
                sel = 0
                picked = 0
                for s in range(samples):
                    if (mask >> s) & 1 and picked < n_shade:
                        sel |= 1 << s
                        picked += 1
                first = (sel & -sel).bit_length() - 1
                unshaded = mask & ~sel
                pixel = y * SAMP_W + x
                for s in range(samples):
                    if not (sel >> s) & 1:
                        continue
                    frag_count += 1
                    src = (base_color ^ ((s * 0x010101) & M32)) & M32
                    write = (1 << s) | (unshaded if s == first else 0)
                    for t in range(samples):
                        if not (write >> t) & 1:
                            continue
                        off = (pixel * samples + t) * 4
                        dst_depth = struct.unpack_from("<I", depth, off)[0] & 0xFFFFFF
                        if tri_depth < dst_depth:
                            struct.pack_into("<I", depth, off, tri_depth)
                            struct.pack_into("<I", color, off, src)
    resolve = bytearray(pixels * 4)
    for p in range(pixels):
        for c in range(4):
            total = 0
            for s in range(samples):
                total += color[(p * samples + s) * 4 + c]
            resolve[p * 4 + c] = (total + samples // 2) // samples
    return frag_count, color, depth, resolve


def samp_build_image(fs_code: bytes, samples: int) -> bytearray:
    far, near = samp_triangles()
    image = bytearray(SAMP_RESOLVE_BASE + SAMP_W * SAMP_H * 4)
    image[CODE_BASE:CODE_BASE + len(fs_code)] = fs_code
    off = VBASE
    for tri in far + near:
        image[off:off + 128] = triangle_record(tri)
        off += 128
    for p in range(SAMP_W * SAMP_H):
        for s in range(samples):
            struct.pack_into("<I", image,
                             SAMP_COLOR_BASE + (p * samples + s) * 4,
                             BLACK_OPAQUE)
            struct.pack_into("<I", image,
                             SAMP_DEPTH_BASE + (p * samples + s) * 4, 0xFFFFFF)
    return image


def samp_rop_fields(samples: int) -> list[int]:
    mask = 0xFF if samples == 8 else 0xF
    return [SAMP_FRAG_BASE, SAMP_COLOR_BASE, SAMP_DEPTH_BASE, COUNT,
            SAMP_W, SAMP_H, 1, 1, 0, 0, 0xF,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            samples, mask, SAMP_RESOLVE_BASE, 1]


def run_sample_case(sim: str, args: argparse.Namespace, fs_code: bytes,
                    samples: int, positions,
                    shaded_samples: int = 0) -> tuple[int, int, int, int]:
    frag_count, want_color, want_depth, want_resolve = samp_expected(
        positions, shaded_samples)
    image = samp_build_image(fs_code, samples)
    fs_grid = (frag_count + 31) // 32
    tag = f"samp{samples}x" + (f"_n{shaded_samples}" if shaded_samples else "")
    # attr=0 interp2=0 mode=0 samples=N deriv=0 sampleShading=1 [shaded=N]
    raster = (f"R 0x{VBASE:x} 4 0x{SAMP_FRAG_BASE:x} 0x{COUNT:x} "
              f"{SAMP_W} {SAMP_H} 0 0 {SAMP_W} {SAMP_H} "
              f"0 0 0 {samples} 0 1 {shaded_samples}\n")
    script = f"""# G6.5 {samples}x per-sample shading raw RTL case
{raster}L 0x{CODE_BASE:x} {fs_grid} 32 0x{CONST_BASE:x} 0x0
{rop_script(samp_rop_fields(samples))}
D 0x{COUNT:x} 4 {args.out}/{tag}_count.bin
D 0x{SAMP_COLOR_BASE:x} {len(want_color)} {args.out}/{tag}_color.bin
D 0x{SAMP_DEPTH_BASE:x} {len(want_depth)} {args.out}/{tag}_depth.bin
D 0x{SAMP_RESOLVE_BASE:x} {len(want_resolve)} {args.out}/{tag}_resolve.bin
"""
    proc = run_sim(args.sim, image, script, args.out, tag, args.max_cycles)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"simulator exited {proc.returncode}")
    count = read_u32(os.path.join(args.out, f"{tag}_count.bin"))
    check(f"{samples}x sample-shaded record count",
          count == frag_count,
          f"rtl {count} == model {frag_count} (one record per selected sample)")
    got_color = open(os.path.join(args.out, f"{tag}_color.bin"), "rb").read()
    got_depth = open(os.path.join(args.out, f"{tag}_depth.bin"), "rb").read()
    got_resolve = open(os.path.join(args.out, f"{tag}_resolve.bin"), "rb").read()
    check(f"{samples}x sample-shaded colour", got_color == bytes(want_color),
          f"per-sample sample-id colours match ({len(want_color)} B)")
    check(f"{samples}x sample-shaded depth", got_depth == bytes(want_depth),
          f"per-sample depths match ({len(want_depth)} B)")
    check(f"{samples}x sample-shaded resolve",
          got_resolve == bytes(want_resolve),
          f"exact average resolve matches ({len(want_resolve)} B)")
    # Directed evidence only for the full-sample case: the edge pixel split.
    if shaded_samples == 0:
        near_mask = [1 if (int(SAMP_EDGE) + ox) < SAMP_EDGE else 0
                     for ox, _ in positions]
        check(f"{samples}x sample-shaded edge split",
              0 < sum(near_mask) < samples,
              f"near samples {[s for s, v in enumerate(near_mask) if v]}")
        for s in range(samples):
            off = ((SAMP_H // 2) * SAMP_W + int(SAMP_EDGE)) * samples * 4 + s * 4
            base = GREEN if near_mask[s] else RED
            want = (base ^ (s * 0x010101)) & M32
            got = struct.unpack_from("<I", got_color, off)[0]
            check(f"{samples}x sample {s} id-dependent colour", got == want,
                  f"0x{got:08x} == 0x{want:08x}")
    print(f"info {samples}x sample shading n={shaded_samples}: {count} sample "
          f"records, {len(want_color)} colour bytes, {len(want_depth)} depth "
          f"bytes, {len(want_resolve)} resolve bytes")
    return count, len(want_color), len(want_depth), len(want_resolve)


# ---------------------------------------------------------------------------
# G6.12 raw RTL MRT + MSAA (2 and 4 RGBA8 targets at 4x and 8x)
# ---------------------------------------------------------------------------

MRT_W = 16
MRT_H = 8
MRT_EDGE = 8.5
MRT_FRAG_BASE = 0x10000
MRT_COLOR_BASE = 0x200000
MRT_COLOR_STRIDE = 0x10000
MRT_DEPTH_BASE = 0x240000
MRT_RESOLVE_BASE = 0x250000
MRT_RESOLVE_STRIDE = 0x10000

# Per-target blend modes and channel masks exercised in the batched job.
MRT_TARGET_STATE = [
    (0, 0xF),  # RGBA8 replace
    (1, 0x7),  # src-alpha, RGB only (alpha keeps destination)
    (2, 0xB),  # additive, R/G/A only (B keeps destination)
    (3, 0x5),  # min, R/B only (G/A keep destination)
]


def mrt_triangles():
    w, h = float(MRT_W), float(MRT_H)
    far = [
        [(0, 0, DEPTH_FAR, RED), (w, 0, DEPTH_FAR, RED),
         (w, h, DEPTH_FAR, RED)],
        [(0, 0, DEPTH_FAR, RED), (w, h, DEPTH_FAR, RED),
         (0, h, DEPTH_FAR, RED)],
    ]
    near = [
        [(0, 0, DEPTH_NEAR, GREEN), (MRT_EDGE, 0, DEPTH_NEAR, GREEN),
         (MRT_EDGE, h, DEPTH_NEAR, GREEN)],
        [(0, 0, DEPTH_NEAR, GREEN), (MRT_EDGE, h, DEPTH_NEAR, GREEN),
         (0, h, DEPTH_NEAR, GREEN)],
    ]
    return far, near


def mrt_source_words(vertex_color: int, color_count: int) -> list[int]:
    # Mirrors tests/programs/gfx_msaa_mrt_fs.s.
    words = [
        vertex_color & M32,
        (vertex_color ^ 0x00FF00) & M32,
        (vertex_color << 1) & M32,
        (vertex_color ^ 0x010101) & M32,
    ]
    return words[:color_count]


def mrt_prefill(t: int, pixel: int, s: int) -> int:
    r = (pixel * 37 + s * 53 + t * 17 + 11) & 0xFF
    g = (pixel * 11 + s * 29 + t * 23 + 97) & 0xFF
    b = (pixel * 7 + s * 61 + t * 31 + 151) & 0xFF
    a = (pixel * 5 + s * 13 + t * 41 + 199) & 0xFF
    return (a << 24) | (b << 16) | (g << 8) | r


def mrt_expected(positions, color_count: int):
    from test_rop_model import COLOR_RGBA8, blend_color
    samples = len(positions)
    far, near = mrt_triangles()
    tri_list = far + near
    pixels = MRT_W * MRT_H
    colors = []
    for t in range(color_count):
        buf = bytearray(pixels * 4 * samples)
        for p in range(pixels):
            for s in range(samples):
                struct.pack_into("<I", buf, (p * samples + s) * 4,
                                 mrt_prefill(t, p, s))
        colors.append(buf)
    depth = bytearray(pixels * 4 * samples)
    for p in range(pixels):
        for s in range(samples):
            struct.pack_into("<I", depth, (p * samples + s) * 4, 0xFFFFFF)
    frag_count = 0
    for tri in tri_list:
        tri_depth = tri[0][2]
        tri_color = tri[0][3]
        src_words = mrt_source_words(tri_color, color_count)
        for y in range(MRT_H):
            for x in range(MRT_W):
                mask = sample_mask(tri, x, y, positions)
                if not mask:
                    continue
                frag_count += 1
                pixel = y * MRT_W + x
                for s in range(samples):
                    if not (mask >> s) & 1:
                        continue
                    off = (pixel * samples + s) * 4
                    dst_depth = struct.unpack_from("<I", depth, off)[0] & 0xFFFFFF
                    if tri_depth < dst_depth:
                        struct.pack_into("<I", depth, off, tri_depth)
                        for t in range(color_count):
                            dst = struct.unpack_from("<I", colors[t], off)[0]
                            mode, wmask = MRT_TARGET_STATE[t]
                            out = blend_color(mode, src_words[t], dst, wmask,
                                              COLOR_RGBA8)
                            struct.pack_into("<I", colors[t], off, out)
    resolves = []
    for t in range(color_count):
        res = bytearray(pixels * 4)
        for p in range(pixels):
            for c in range(4):
                total = 0
                for s in range(samples):
                    total += colors[t][(p * samples + s) * 4 + c]
                res[p * 4 + c] = (total + samples // 2) // samples
        resolves.append(res)
    return frag_count, colors, depth, resolves


def mrt_rop_fields(samples: int, color_count: int) -> list[int]:
    mask = 0xFF if samples == 8 else 0xF
    f = [0] * 57
    f[0] = MRT_FRAG_BASE
    f[1] = MRT_COLOR_BASE
    f[2] = MRT_DEPTH_BASE
    f[3] = COUNT
    f[4] = MRT_W
    f[5] = MRT_H
    f[6] = 1          # depth enable
    f[7] = 1          # depth write
    f[8] = 0          # LESS
    f[9] = 0          # target 0 blend none
    f[10] = 0xF       # target 0 mask
    f[11] = 0         # RGBA8
    f[12] = 0         # D24 storage
    f[27] = samples
    f[28] = mask
    f[29] = MRT_RESOLVE_BASE
    f[30] = 1         # resolve enable
    f[38] = color_count
    for t in range(1, 4):
        base_idx = 39 + (t - 1) * 4
        f[base_idx] = MRT_COLOR_BASE + t * MRT_COLOR_STRIDE
        f[base_idx + 1] = 0
        mode, wmask = MRT_TARGET_STATE[t]
        f[base_idx + 2] = mode
        f[base_idx + 3] = wmask
        f[50 + t] = MRT_RESOLVE_BASE + t * MRT_RESOLVE_STRIDE
    return f


def mrt_build_image(fs_code: bytes, samples: int) -> tuple[bytearray, int]:
    far, near = mrt_triangles()
    image = bytearray(MRT_RESOLVE_BASE + 4 * MRT_RESOLVE_STRIDE)
    image[CODE_BASE:CODE_BASE + len(fs_code)] = fs_code
    off = VBASE
    for tri in far + near:
        image[off:off + 128] = triangle_record(tri)
        off += 128
    for t in range(4):
        for p in range(MRT_W * MRT_H):
            for s in range(samples):
                struct.pack_into(
                    "<I", image,
                    MRT_COLOR_BASE + t * MRT_COLOR_STRIDE +
                    (p * samples + s) * 4, mrt_prefill(t, p, s))
                struct.pack_into(
                    "<I", image, MRT_DEPTH_BASE + (p * samples + s) * 4,
                    0xFFFFFF)
    return image, off - VBASE


def run_mrt_case(sim: str, args: argparse.Namespace, fs_code: bytes,
                 samples: int, color_count: int, positions) -> None:
    frags, want_colors, want_depth, want_resolves = mrt_expected(
        positions, color_count)
    image, _ = mrt_build_image(fs_code, samples)
    fs_grid = (frags + 31) // 32
    tag = f"mrt_s{samples}_t{color_count}"
    raster = (f"R 0x{VBASE:x} 4 0x{MRT_FRAG_BASE:x} 0x{COUNT:x} "
              f"{MRT_W} {MRT_H} 0 0 {MRT_W} {MRT_H} 0 0 0 {samples}\n")
    script = f"""# G6.12 {samples}x MSAA MRT ({color_count} RGBA8 targets)
{raster}L 0x{CODE_BASE:x} {fs_grid} 32 0x{CONST_BASE:x} 0x0
{rop_script(mrt_rop_fields(samples, color_count))}
D 0x{COUNT:x} 4 {args.out}/{tag}_count.bin
D 0x{MRT_DEPTH_BASE:x} {len(want_depth)} {args.out}/{tag}_depth.bin
"""
    for t in range(color_count):
        script += (f"D 0x{MRT_COLOR_BASE + t * MRT_COLOR_STRIDE:x} "
                   f"{len(want_colors[t])} {args.out}/{tag}_color{t}.bin\n")
        script += (f"D 0x{MRT_RESOLVE_BASE + t * MRT_RESOLVE_STRIDE:x} "
                   f"{len(want_resolves[t])} {args.out}/{tag}_resolve{t}.bin\n")
    proc = run_sim(args.sim, image, script, args.out, tag, args.max_cycles)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"simulator exited {proc.returncode}")

    count = read_u32(os.path.join(args.out, f"{tag}_count.bin"))
    check(f"{tag} fragment count", count == frags,
          f"rtl {count} == model {frags}")
    got_depth = open(os.path.join(args.out, f"{tag}_depth.bin"), "rb").read()
    check(f"{tag} depth attachment", got_depth == bytes(want_depth),
          f"every per-sample 24-bit depth matches the model "
          f"({len(want_depth)} B)")
    for t in range(color_count):
        got_color = open(os.path.join(args.out,
                                      f"{tag}_color{t}.bin"), "rb").read()
        check(f"{tag} colour target {t}", got_color == bytes(want_colors[t]),
              f"per-sample RGBA8 bytes match the model "
              f"({len(want_colors[t])} B)")
        got_res = open(os.path.join(args.out,
                                    f"{tag}_resolve{t}.bin"), "rb").read()
        check(f"{tag} resolve target {t}", got_res == bytes(want_resolves[t]),
              f"exact Nx->1x average ({len(want_resolves[t])} B)")
    # Directed evidence: target 0 has replace blending, so its resolved edge
    # must split near/far evenly at x=8.5 and its interior/exterior columns
    # must be pure near/far.
    res0 = open(os.path.join(args.out, f"{tag}_resolve0.bin"), "rb").read()
    def res0_at(x: int, y: int):
        off = (y * MRT_W + x) * 4
        return tuple(res0[off:off + 4])
    near_count = sum(1 for ox, oy in positions if (8 + ox) < MRT_EDGE)
    check(f"{tag} edge split", 0 < near_count < samples,
          f"near samples {near_count} of {samples}")
    for y in (0, MRT_H // 2, MRT_H - 1):
        check(f"{tag} interior x=7 y={y}", res0_at(7, y) == (0, 255, 0, 255),
              f"{res0_at(7, y)}")
        check(f"{tag} edge x=8 y={y}", res0_at(8, y) == (128, 128, 0, 255),
              f"{res0_at(8, y)}")
        check(f"{tag} exterior x=9 y={y}", res0_at(9, y) == (255, 0, 0, 255),
              f"{res0_at(9, y)}")
    print(f"info {tag}: {frags} fragments, {color_count} colour targets, "
          f"{len(want_colors[0]) * color_count} colour bytes, "
          f"{len(want_resolves[0]) * color_count} resolve bytes")


def expect_fault(sim: str, image: bytes, script: str, args: argparse.Namespace,
                 name: str, block: str) -> None:
    proc = run_sim(args.sim, image, script, args.out, name, args.max_cycles)
    check(block, proc.returncode != 0 and f"{block} FAULT" in proc.stderr,
          "fault reported, no silent fallback")


def run_earlyz_msaa_raw(sim: str, args: argparse.Namespace) -> None:
    """Bounded raw 4x/8x MSAA early-Z/Hi-Z jobs through the host ROP window.

    Prefills 128-byte fragment records and per-sample depth/stencil words,
    runs early-Z-only ``O`` jobs in one script per sample count, and compares
    the fragment compaction, attachments and survivor count against the
    independent model.
    """
    from test_rop_model import (
        COLOR_RGBA8, DEPTH_ALWAYS, DEPTH_D24, DEPTH_D24S8, DEPTH_D32,
        DEPTH_EQUAL, DEPTH_LESS, DEPTH_NEVER, DEPTH_NOTEQUAL,
        STENCIL_ALWAYS, STENCIL_EQUAL, STENCIL_INVERT, STENCIL_KEEP,
        STENCIL_LESS, STENCIL_REPLACE, STENCIL_ZERO, Fragment, RopConfig,
        rgba, run_rop,
    )
    W, H = 8, 4
    HZ_W, HZ_H = 32, 32
    EB_COLOR = 0x200000
    EB_DEPTH = 0x210000
    EB_STENCIL = 0x230000
    EB_IMAGE = 0x240000
    exit_word = 0x30C0000000000000

    def fields_of(cfg: RopConfig, count_addr: int) -> list[int]:
        f = [0] * 64
        f[0] = cfg.frag_base
        f[1] = cfg.color_base
        f[2] = cfg.depth_base
        f[3] = count_addr
        f[4] = cfg.width
        f[5] = cfg.height
        f[6] = int(cfg.depth_enable)
        f[7] = int(cfg.depth_write)
        f[8] = cfg.depth_func
        f[9] = cfg.blend_mode
        f[10] = cfg.write_mask
        f[11] = cfg.color_format
        f[12] = cfg.depth_format
        f[13] = int(cfg.stencil_enable)
        f[14] = cfg.stencil_func
        f[15] = cfg.stencil_ref
        f[16] = cfg.stencil_read_mask
        f[17] = cfg.stencil_write_mask
        f[18] = cfg.stencil_sfail
        f[19] = cfg.stencil_zfail
        f[20] = cfg.stencil_zpass
        f[21] = cfg.stencil_base
        f[22] = cfg.clear_mask
        f[23] = cfg.clear_color0
        f[24] = cfg.clear_color1
        f[25] = cfg.clear_depth
        f[26] = cfg.clear_stencil
        f[27] = cfg.samples
        f[28] = cfg.sample_mask
        f[29] = cfg.resolve_base
        f[30] = int(cfg.resolve_enable)
        f[31] = int(cfg.early_z)
        f[32] = cfg.count_out
        f[33] = int(cfg.depth_bounds_enable)
        f[34] = cfg.depth_bounds_min
        f[35] = cfg.depth_bounds_max
        f[36] = cfg.depth_bias & 0xFFFFFFFF
        f[37] = int(cfg.hiz_enable)
        f[38] = 1
        f[58] = cfg.resolve_depth_mode
        f[59] = cfg.resolve_stencil_mode
        f[60] = cfg.resolve_depth_base
        f[61] = cfg.resolve_stencil_base
        return f

    for samples in (4, 8):
        full = (1 << samples) - 1
        image = bytearray(EB_IMAGE)
        struct.pack_into("<Q", image, 0x8000, exit_word)
        seed = [100 * (s + 1) for s in range(samples)]
        jobs: list[tuple[str, RopConfig, list[Fragment], bytes]] = []

        # Job 0: mixed per-sample depth with coverage masks; two survivors.
        cfg0 = RopConfig(
            frag_base=0x10000, color_base=EB_COLOR, depth_base=EB_DEPTH,
            width=W, height=H, samples=samples, sample_mask=full,
            color_format=COLOR_RGBA8, depth_format=DEPTH_D24,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            early_z=True, count_out=0x900)
        for s in range(samples):
            struct.pack_into("<I", image, EB_DEPTH + 4 * s, seed[s])
            struct.pack_into("<I", image, EB_DEPTH + 4 * (W + s), 500)
            struct.pack_into("<I", image, EB_DEPTH + 4 * (2 * W + s), 200)
        frags0 = [
            Fragment(0, 0, color=rgba(1, 2, 3, 4), coverage=full,
                     sample_depths=tuple([50] + seed[1:])),
            Fragment(0, 0, color=rgba(5, 6, 7, 8), coverage=0x2,
                     sample_depths=tuple([50] + seed[1:])),
            Fragment(0, 0, color=rgba(9, 10, 11, 12), coverage=full,
                     sample_depths=tuple(seed)),
            Fragment(1, 0, color=rgba(13, 14, 15, 16), coverage=full,
                     sample_depths=tuple([10] * samples)),
            # Uncovered sample 0 would pass; covered sample 2 fails -> reject.
            Fragment(2, 0, color=rgba(17, 18, 19, 20), coverage=1 << 2,
                     sample_depths=tuple([50] + seed[1:])),
        ]
        jobs.append(("earlyz_mixed", cfg0, frags0,
                     bytes(image[EB_COLOR:EB_COLOR + W * H * 4 * samples]) +
                     bytes(image[EB_DEPTH:EB_DEPTH + W * H * 4 * samples])))

        # Job 1: sample-mask intersection (pipeline mask 0x1).
        cfg1 = RopConfig(
            frag_base=0x10400, color_base=EB_COLOR, depth_base=EB_DEPTH,
            width=W, height=H, samples=samples, sample_mask=0x1,
            color_format=COLOR_RGBA8, depth_format=DEPTH_D24,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            early_z=True, count_out=0x904)
        frags1 = [
            Fragment(0, 0, color=rgba(1, 0, 0, 0xFF), coverage=0x2,
                     sample_depths=tuple([10] * samples)),
            Fragment(0, 0, color=rgba(2, 0, 0, 0xFF), coverage=0x1,
                     sample_depths=tuple([10] * samples)),
        ]
        jobs.append(("earlyz_mask", cfg1, frags1, b""))

        # Jobs 2/3: D24S8 and D32S8 per-sample stencil-aware early-Z.
        for idx, (fmt, label) in enumerate(
                ((DEPTH_D24S8, "d24s8"), (DEPTH_D32, "d32s8"))):
            dbase = EB_DEPTH + (0x1000 if idx == 0 else 0x2000)
            stbase = EB_STENCIL + idx * 0x100
            cfg = RopConfig(
                frag_base=0x10600 + idx * 0x200,
                color_base=EB_COLOR, depth_base=dbase,
                stencil_base=stbase, width=W, height=H,
                samples=samples, sample_mask=full,
                color_format=COLOR_RGBA8, depth_format=fmt,
                depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                stencil_enable=True, stencil_func=STENCIL_EQUAL,
                stencil_ref=0x02, stencil_read_mask=0xFF,
                stencil_write_mask=0x00, stencil_sfail=STENCIL_REPLACE,
                stencil_zfail=STENCIL_INVERT, stencil_zpass=STENCIL_ZERO,
                early_z=True, count_out=0x908 + 4 * idx)
            for p in range(2):
                for s in range(samples):
                    d = 200
                    sv = (0x02 if (p == 0 and s == 1) else 0x01)
                    addr = dbase + 4 * (p * samples + s)
                    if fmt == DEPTH_D24S8:
                        struct.pack_into("<I", image, addr,
                                         d | (sv << 24))
                    else:
                        struct.pack_into("<I", image, addr, d)
                        image[stbase + p * samples + s] = sv
            frags = [
                Fragment(0, 0, color=rgba(10, 20, 30, 40),
                         coverage=full,
                         sample_depths=tuple([50] * samples)),
                Fragment(1, 0, color=rgba(50, 60, 70, 80),
                         coverage=full,
                         sample_depths=tuple([50] * samples)),
            ]
            jobs.append((f"earlyz_{label}", cfg, frags, b""))

        # Job 4: inclusive depth bounds + constant bias (saturating both ends).
        cfg4 = RopConfig(
            frag_base=0x10C00, color_base=EB_COLOR,
            depth_base=EB_DEPTH + 0x3000, width=W, height=H,
            samples=samples, sample_mask=full,
            color_format=COLOR_RGBA8, depth_format=DEPTH_D24,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            depth_bounds_enable=True, depth_bounds_min=100,
            depth_bounds_max=150, depth_bias=-50, early_z=True,
            count_out=0x910)
        for p in range(W * H):
            for s in range(samples):
                struct.pack_into("<I", image, EB_DEPTH + 0x3000 +
                                 4 * (p * samples + s), 1000)
        src = [150, 200, 250, 300, 350, 400, 450, 500][:samples]
        frags4 = [
            Fragment(0, 0, color=rgba(1, 1, 1, 0xFF), coverage=full,
                     sample_depths=tuple(src)),
            Fragment(1, 0, color=rgba(2, 2, 2, 0xFF), coverage=full,
                     sample_depths=tuple([150] * samples)),
            Fragment(2, 0, color=rgba(3, 3, 3, 0xFF), coverage=full,
                     sample_depths=tuple([100] * samples)),
        ]
        jobs.append(("earlyz_bounds_bias", cfg4, frags4, b""))

        # Job 5: 32x32 per-sample multi-level Hi-Z all-reject at L2.
        dbase5 = EB_DEPTH - 0x0  # 0x210000..0x218000 for 8x 32x32
        # Move depth for job 0..4 out of Hi-Z's 0x8000 window? They run in
        # order and Hi-Z only reads its own attachment; reuse is fine because
        # later jobs do not touch earlier output. Use a dedicated offset for
        # job5 depth to keep seeds deterministic across files.
        dbase5 = EB_DEPTH + 0x4000
        hz_bytes = HZ_W * HZ_H * 4 * samples
        if dbase5 + hz_bytes > EB_STENCIL:
            # 8x 32x32 needs 0x8000 bytes; place it at 0x218000 if needed.
            dbase5 = 0x218000
        for p in range(HZ_W * HZ_H):
            for s in range(samples):
                struct.pack_into("<I", image, dbase5 +
                                 4 * (p * samples + s), 50)
        cfg5 = RopConfig(
            frag_base=0x11000, color_base=EB_COLOR, depth_base=dbase5,
            width=HZ_W, height=HZ_H, samples=samples, sample_mask=full,
            color_format=COLOR_RGBA8, depth_format=DEPTH_D24,
            depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
            early_z=True, hiz_enable=True, count_out=0x914)
        frags5 = [
            Fragment(x, y, color=rgba(9, 0, 0, 0xFF), coverage=full,
                     sample_depths=tuple([80] * samples))
            for x, y in ((0, 0), (HZ_W - 1, 0), (0, HZ_H - 1),
                         (HZ_W - 1, HZ_H - 1))
        ]
        jobs.append(("earlyz_hiz", cfg5, frags5, b""))

        # G6.3f: non-monotone early-Z compares are exact point tests (no
        # Hi-Z). Seed a dedicated 8x4 depth region to 100 for all samples.
        nm_depth = EB_DEPTH + 0x10000
        nm_bounds = EB_DEPTH + 0x10800
        for p in range(W * H):
            for s in range(samples):
                struct.pack_into("<I", image, nm_depth +
                                 4 * (p * samples + s), 100)
                struct.pack_into("<I", image, nm_bounds +
                                 4 * (p * samples + s), 1000)
        nm_frags = [
            Fragment(0, 0, color=rgba(11, 0, 0, 0xFF), coverage=full,
                     sample_depths=tuple([100] * samples)),
            Fragment(1, 0, color=rgba(12, 0, 0, 0xFF), coverage=full,
                     sample_depths=tuple([99] * samples)),
        ]
        for label, func in (("equal", DEPTH_EQUAL), ("notequal", DEPTH_NOTEQUAL),
                            ("never", DEPTH_NEVER)):
            cfg = RopConfig(
                frag_base=0x12000 + 0x200 * len(jobs),
                color_base=EB_COLOR, depth_base=nm_depth, width=W, height=H,
                samples=samples, sample_mask=full, color_format=COLOR_RGBA8,
                depth_format=DEPTH_D24, depth_enable=True, depth_write=False,
                depth_func=func, early_z=True, hiz_enable=False,
                count_out=0x920 + 4 * len(jobs))
            jobs.append((f"earlyz_nonmono_{label}", cfg, nm_frags, b""))
        nm_bounds_frags = [
            Fragment(0, 0, color=rgba(13, 0, 0, 0xFF), coverage=full,
                     sample_depths=tuple(
                         [150 + 50 * s for s in range(samples)])),
            Fragment(1, 0, color=rgba(14, 0, 0, 0xFF), coverage=full,
                     sample_depths=tuple([150] * samples)),
            Fragment(2, 0, color=rgba(15, 0, 0, 0xFF), coverage=full,
                     sample_depths=tuple([100] * samples)),
        ]
        cfg_nb = RopConfig(
            frag_base=0x12000 + 0x200 * len(jobs),
            color_base=EB_COLOR, depth_base=nm_bounds, width=W, height=H,
            samples=samples, sample_mask=full, color_format=COLOR_RGBA8,
            depth_format=DEPTH_D24, depth_enable=True, depth_write=False,
            depth_func=DEPTH_ALWAYS, early_z=True, hiz_enable=False,
            depth_bounds_enable=True, depth_bounds_min=100,
            depth_bounds_max=150, depth_bias=-50,
            count_out=0x920 + 4 * len(jobs))
        jobs.append(("earlyz_nonmono_always_bounds_bias", cfg_nb,
                     nm_bounds_frags, b""))

        # Stencil-aware Hi-Z at 4x/8x: all-fail stencil tile (depth passes),
        # all-pass stencil tile with depth failure, and a partial per-sample
        # stencil tile falling back to exact per-sample tests.
        scene_idx = 0
        for fmt, flabel in ((DEPTH_D24S8, "d24s8"), (DEPTH_D32, "d32s8")):
            for kind in ("fail", "pass_depthfail", "partial"):
                dbase = EB_DEPTH + 0x14000 + scene_idx * 0x800
                stbase = EB_STENCIL + scene_idx * 0x200
                scene_idx += 1
                for p in range(W * H):
                    for s in range(samples):
                        d = 100
                        sv = 0x40
                        if kind == "fail":
                            sv = 0x41
                        elif kind == "partial" and p == 0 and s == 1:
                            sv = 0x50
                        addr = dbase + 4 * (p * samples + s)
                        if fmt == DEPTH_D24S8:
                            struct.pack_into("<I", image, addr,
                                             d | (sv << 24))
                        else:
                            struct.pack_into("<I", image, addr, d)
                            image[stbase + p * samples + s] = sv
                if kind == "fail":
                    frags = [
                        Fragment(p, 0, color=rgba(20 + p, 0, 0, 0xFF),
                                 coverage=full,
                                 sample_depths=tuple([50] * samples))
                        for p in range(2)
                    ]
                    cfg = RopConfig(
                        frag_base=0x12000 + 0x200 * len(jobs),
                        color_base=EB_COLOR, depth_base=dbase,
                        stencil_base=stbase, width=W, height=H,
                        samples=samples, sample_mask=full,
                        color_format=COLOR_RGBA8, depth_format=fmt,
                        depth_enable=True, depth_write=False,
                        depth_func=DEPTH_LESS, stencil_enable=True,
                        stencil_func=STENCIL_LESS, stencil_ref=0x50,
                        stencil_read_mask=0xFF, stencil_write_mask=0x00,
                        early_z=True, hiz_enable=True,
                        count_out=0x920 + 4 * len(jobs))
                elif kind == "pass_depthfail":
                    frags = [
                        Fragment(p, 0, color=rgba(30 + p, 0, 0, 0xFF),
                                 coverage=full,
                                 sample_depths=tuple([150] * samples))
                        for p in range(2)
                    ]
                    cfg = RopConfig(
                        frag_base=0x12000 + 0x200 * len(jobs),
                        color_base=EB_COLOR, depth_base=dbase,
                        stencil_base=stbase, width=W, height=H,
                        samples=samples, sample_mask=full,
                        color_format=COLOR_RGBA8, depth_format=fmt,
                        depth_enable=True, depth_write=False,
                        depth_func=DEPTH_LESS, stencil_enable=True,
                        stencil_func=STENCIL_EQUAL, stencil_ref=0x40,
                        stencil_read_mask=0xFF, stencil_write_mask=0x00,
                        early_z=True, hiz_enable=True,
                        count_out=0x920 + 4 * len(jobs))
                else:
                    frags = [
                        Fragment(0, 0, color=rgba(40, 0, 0, 0xFF),
                                 coverage=0x2,
                                 sample_depths=tuple([50] * samples)),
                        Fragment(0, 0, color=rgba(41, 0, 0, 0xFF),
                                 coverage=0x1,
                                 sample_depths=tuple([50] * samples)),
                    ]
                    cfg = RopConfig(
                        frag_base=0x12000 + 0x200 * len(jobs),
                        color_base=EB_COLOR, depth_base=dbase,
                        stencil_base=stbase, width=W, height=H,
                        samples=samples, sample_mask=full,
                        color_format=COLOR_RGBA8, depth_format=fmt,
                        depth_enable=True, depth_write=False,
                        depth_func=DEPTH_LESS, stencil_enable=True,
                        stencil_func=STENCIL_EQUAL, stencil_ref=0x50,
                        stencil_read_mask=0xFF, stencil_write_mask=0x00,
                        early_z=True, hiz_enable=True,
                        count_out=0x920 + 4 * len(jobs))
                jobs.append((f"earlyz_hiz_{flabel}_{kind}", cfg, frags, b""))

        # Stage fragments + count words, emit one script, then run the model.
        script_lines = []
        dump_specs = []
        for i, (label, cfg, frags, _) in enumerate(jobs):
            count_addr = 0x800 + 4 * i
            struct.pack_into("<I", image, count_addr, len(frags))
            for j, frag in enumerate(frags):
                base = cfg.frag_base + j * 128
                image[base:base + 128] = frag.msaa_record(samples)
            cfg_copy = RopConfig(**{**cfg.__dict__,
                                    "frag_count": len(frags)})
            jobs[i] = (label, cfg_copy, frags, b"")
        # ROP O lines execute sequentially; dump each job's results right
        # after it so the model can compare the same snapshot.
        for i, (label, cfg, frags, _) in enumerate(jobs):
            count_addr = 0x800 + 4 * i
            script_lines.append(rop_script(fields_of(cfg, count_addr)))
            frag_bytes = len(frags) * 128
            specs = [
                ("frag", cfg.frag_base, frag_bytes),
                ("count", cfg.count_out, 4),
                ("color", EB_COLOR, cfg.width * cfg.height * 4 * samples),
                ("depth", cfg.depth_base,
                 cfg.width * cfg.height * 4 * samples),
            ]
            if cfg.depth_format == DEPTH_D32:
                specs.append(("stencil", cfg.stencil_base,
                              cfg.width * cfg.height * samples))
            for name, addr, size in specs:
                path = os.path.join(args.out,
                                    f"ezraw_{samples}_{i}_{label}_{name}.bin")
                script_lines.append(f"D 0x{addr:x} {size} {path}")
                dump_specs.append((i, label, name, path, addr, size))
        script_lines.append("L 0x8000 1 1 0x1000 0")
        proc = run_sim(sim, bytes(image), "\n".join(script_lines) + "\n",
                       args.out, f"ezraw_{samples}", args.max_cycles)
        sys.stdout.write(proc.stderr)
        if proc.returncode != 0:
            raise SystemExit(f"simulator exited {proc.returncode}")

        expected = bytearray(image)
        model_results = []
        snapshots: list[bytes] = []
        for label, cfg, _, _ in jobs:
            model_results.append(run_rop(expected, cfg))
            snapshots.append(bytes(expected))
        failures: list[str] = []
        for i, label, name, path, addr, size in dump_specs:
            actual = open(path, "rb").read() if os.path.exists(path) else b""
            want = snapshots[i][addr:addr + size]
            if actual != want:
                failures.append(
                    f"{samples}x {label} {name}: dump mismatch "
                    f"({len(actual)} vs {len(want)})")
        for res, cfg in zip(model_results, [j[1] for j in jobs]):
            if res.fault != 0:
                failures.append(f"{samples}x {cfg.frag_base:#x}: model "
                                f"fault {res.fault}")
        if failures:
            for message in failures:
                print(f"FAIL: {message}")
            raise SystemExit(1)
        counts = ",".join(
            f"{label}={res.passed}/{res.z_rejected}/{res.z_shaded}"
            + (f",hz={res.hz_tiles_rejected}/L2={res.hz_l2_tiles_rejected}/"
               f"skip={res.hz_frags_skipped}" if cfg.hiz_enable else "")
            for (label, cfg, _, _), res in zip(jobs, model_results))
        print(f"ok   {samples}x MSAA raw early-Z/Hi-Z: {counts}")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", ""))
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "msaa"))
    ap.add_argument("--max-cycles", default="40000000")
    ap.add_argument("--skip-fractional-raw", action="store_true")
    ap.add_argument("--only-fractional-raw", action="store_true")
    ap.add_argument("--only-earlyz-raw", action="store_true")
    args = ap.parse_args()
    if not args.sim:
        args.sim = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
    if not os.access(args.sim, os.X_OK):
        skip(f"simulator '{args.sim}' is not executable")

    os.makedirs(args.out, exist_ok=True)
    fs_src = os.path.join(ROOT, "tests/programs/gfx_msaa_fs.s")
    fs_img = os.path.join(args.out, "msaa_fs.img")
    assemble(fs_src, os.path.join(args.out, "msaa_fs.hex"), fs_img)
    fs_code = open(fs_img, "rb").read()

    only_frac = args.only_fractional_raw
    if args.only_earlyz_raw:
        run_earlyz_msaa_raw(args.sim, args)
        return 0
    # 4x regression first, then the new 8x case, both byte-exact.
    if not only_frac:
        run_case(args.sim, args, fs_code, 4, SAMPLES4)
        run_case(args.sim, args, fs_code, 8, SAMPLES8)

    # G6.5 sample-rate shading: one 128-byte record per covered sample with
    # sample-position depth and sample id in side-record word 25.
    sample_src = os.path.join(ROOT, "tests/programs/gfx_msaa_sample_fs.s")
    sample_img = os.path.join(args.out, "msaa_sample_fs.img")
    assemble(sample_src, os.path.join(args.out, "msaa_sample_fs.hex"),
             sample_img)
    sample_code = open(sample_img, "rb").read()
    if not only_frac:
        run_sample_case(args.sim, args, sample_code, 4, SAMPLES4)
        run_sample_case(args.sim, args, sample_code, 8, SAMPLES8)
    if not args.skip_fractional_raw:
        for samples, positions, nlist in (
            (4, SAMPLES4, (1, 2, 3)),
            (8, SAMPLES8, (2, 4, 6)),
        ):
            for n in nlist:
                run_sample_case(args.sim, args, sample_code, samples,
                                positions, n)
    if only_frac:
        bad_shaded = (f"R 0x{VBASE:x} 4 0x{SAMP_FRAG_BASE:x} 0x{COUNT:x} "
                      f"{SAMP_W} {SAMP_H} 0 0 {SAMP_W} {SAMP_H} "
                      f"0 0 0 4 0 1 5\n")
        expect_fault(args.sim, samp_build_image(sample_code, 4), bad_shaded,
                     args, "sample_shading_bad_count", "raster")
        bad_shaded_off = (f"R 0x{VBASE:x} 4 0x{SAMP_FRAG_BASE:x} 0x{COUNT:x} "
                          f"{SAMP_W} {SAMP_H} 0 0 {SAMP_W} {SAMP_H} "
                          f"0 0 0 4 0 0 1\n")
        expect_fault(args.sim, samp_build_image(sample_code, 4),
                     bad_shaded_off, args, "sample_shading_count_off",
                     "raster")
        return 0

    # G6.12 raw MRT + MSAA: 2 and 4 RGBA8 targets at 4x and 8x. The shader
    # writes four distinct target source words so per-target blend/mask makes
    # every attachment and its per-attachment resolve independently checkable.
    mrt_src = os.path.join(ROOT, "tests/programs/gfx_msaa_mrt_fs.s")
    mrt_img = os.path.join(args.out, "msaa_mrt_fs.img")
    assemble(mrt_src, os.path.join(args.out, "msaa_mrt_fs.hex"), mrt_img)
    mrt_code = open(mrt_img, "rb").read()
    if not only_frac:
        for samples, positions in ((4, SAMPLES4), (8, SAMPLES8)):
            for color_count in (2, 4):
                run_mrt_case(args.sim, args, mrt_code, samples, color_count,
                             positions)

    image4, _ = build_image(fs_code, 4)
    image8, _ = build_image(fs_code, 8)

    if not only_frac:
        run_earlyz_msaa_raw(args.sim, args)

    # Negative cases: unsupported sample counts/combinations must fault,
    # never fall back to 1x.  G6.5i supports derivative+MSAA records; the
    # derivative bit here is rejected because the attributes block is absent.
    bad_r = (f"R 0x{VBASE:x} 1 0x{FRAG_BASE:x} 0x{COUNT:x} {WIDTH} {HEIGHT} "
             f"0 0 {WIDTH} {HEIGHT} 0 0 0 2\n")
    expect_fault(args.sim, image4, bad_r, args, "msaa_bad_raster", "raster")
    # G6.5i: derivatives with MSAA are supported (third record line), but a
    # derivative request without any interpolation block still faults loudly.
    bad_r8 = (f"R 0x{VBASE:x} 1 0x{FRAG_BASE:x} 0x{COUNT:x} {WIDTH} {HEIGHT} "
              f"0 0 {WIDTH} {HEIGHT} 0 0 0 8 1\n")
    expect_fault(args.sim, image8, bad_r8, args,
                 "msaa_bad_raster_deriv_no_interp", "raster")
    # Per-sample shading is defined for 4x/8x only; 1x must fault loudly.
    bad_rs = (f"R 0x{VBASE:x} 1 0x{SAMP_FRAG_BASE:x} 0x{COUNT:x} "
              f"{SAMP_W} {SAMP_H} 0 0 {SAMP_W} {SAMP_H} 0 0 0 1 0 1\n")
    expect_fault(args.sim, samp_build_image(sample_code, 4), bad_rs, args,
                 "sample_shading_1x", "raster")

    # Fractional sample shading configuration validation: a count above the
    # sample count or a non-zero count without sample shading must fault.
    bad_shaded = (f"R 0x{VBASE:x} 4 0x{SAMP_FRAG_BASE:x} 0x{COUNT:x} "
                  f"{SAMP_W} {SAMP_H} 0 0 {SAMP_W} {SAMP_H} "
                  f"0 0 0 4 0 1 5\n")
    expect_fault(args.sim, samp_build_image(sample_code, 4), bad_shaded, args,
                 "sample_shading_bad_count", "raster")
    bad_shaded_off = (f"R 0x{VBASE:x} 4 0x{SAMP_FRAG_BASE:x} 0x{COUNT:x} "
                      f"{SAMP_W} {SAMP_H} 0 0 {SAMP_W} {SAMP_H} "
                      f"0 0 0 4 0 0 1\n")
    expect_fault(args.sim, samp_build_image(sample_code, 4), bad_shaded_off,
                 args, "sample_shading_count_off", "raster")

    fields2 = rop_fields(4)
    fields2[27] = 2
    expect_fault(args.sim, image4, rop_script(fields2) + "\n", args,
                 "msaa_bad_rop2x", "rop")
    fields16 = rop_fields(8)
    fields16[27] = 3  # 2x is rejected; 3/5/6/7/16 are also invalid counts.
    expect_fault(args.sim, image8, rop_script(fields16) + "\n", args,
                 "msaa_bad_rop3x", "rop")

    # 8x + stencil with the stencil-less D24 format, 8x + early-Z and the
    # unsupported RGBA16 secondary MRT target must still report fault 3.
    stencil8 = rop_fields(8)
    stencil8[13] = 1
    expect_fault(args.sim, image8, rop_script(stencil8) + "\n", args,
                 "msaa8_stencil", "rop")
    # G6.12/G6.5c: RGBA16 is target-0 only in the batched ROP path.
    mrt_fmt = mrt_rop_fields(4, 2)
    mrt_fmt[40] = 3  # target 1 RGBA16 with 4x MSAA
    mrt_bad_img, _ = mrt_build_image(mrt_code, 4)
    expect_fault(args.sim, mrt_bad_img, rop_script(mrt_fmt) + "\n", args,
                 "mrt_msaa_rgba16_secondary", "rop")
    # G6.3e: 4x/8x MSAA early-Z, per-sample stencil-aware early-Z and
    # multi-level Hi-Z are supported on the ROP host window (see
    # run_earlyz_msaa_raw below); clear/resolve/non-monotone combinations
    # still fault 3.
    bad_ez = rop_fields(8)
    bad_ez += [1, 0, 0, 0, 0xFFFFFFFF, 0, 0]  # earlyZ + depth func EQUAL
    bad_ez[8] = 6
    expect_fault(args.sim, image8, rop_script(bad_ez) + "\n", args,
                 "msaa8_earlyz_equal", "rop")
    # G6.5c resolve validation: stencil AVERAGE, out-of-range depth mode and
    # depth resolve on a non-MSAA job are loud configuration faults.
    res_avg = rop_fields(4)
    res_avg += [0] * (62 - len(res_avg))
    res_avg[59] = 2  # stencil resolve AVERAGE
    expect_fault(args.sim, image4, rop_script(res_avg) + "\n", args,
                 "msaa_stencil_resolve_average", "rop")
    res_bad = rop_fields(4)
    res_bad += [0] * (62 - len(res_bad))
    res_bad[58] = 5  # unsupported depth resolve mode encoding
    expect_fault(args.sim, image4, rop_script(res_bad) + "\n", args,
                 "msaa_depth_resolve_mode", "rop")
    res_1x = rop_fields(4)
    res_1x[27] = 1
    res_1x += [0] * (62 - len(res_1x))
    res_1x[58] = 2
    res_1x[60] = RESOLVE_BASE
    expect_fault(args.sim, image4, rop_script(res_1x) + "\n", args,
                 "depth_resolve_1x", "rop")

    return 0


if __name__ == "__main__":
    sys.exit(main())
