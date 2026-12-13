#!/usr/bin/env python3
"""CTest driver for the 64x64 RTL graphics demos (demo_triangle_rtl / _cube_rtl).

Runs the same demo twice through the system Vulkan loader:

* ``AURORA_VK_BACKEND=ref`` -- the host AISA interpreter + software rasterizer,
  i.e. the reference model for every pixel;
* ``AURORA_VK_BACKEND=sim`` -- the RTL path: vertex shader, A20 rasterizer,
  fragment shader and ROP all execute in ``aurora_sim``.

The demo itself asserts its internal consistency (triangle: vertex colours at
sampled points; cube: CPU reference coverage, face colours, hidden-face
rejection and the depth buffer).  This driver additionally requires that the
simulator run really used the SimBackend and drove the RTL raster/FS/ROP, and
compares the two PNGs pixel for pixel at 64x64.

Usage: run_graphics_rtl.py <demo> <icd.json> <outdir> <triangle|cube>

Exit codes: 0 pass, 1 failure, 77 skipped (no AURORA_SIM).
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import time
import zlib

SIZE = 64
TIMEOUT = 1500  # seconds per demo run; a -O0 Verilator build is slow


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def read_png(path: str):
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{path}: not a PNG")
    pos = 8
    width = height = 0
    color_type = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        chunk = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if chunk == b"IHDR":
            width, height, _, color_type, _, _, _ = struct.unpack(
                ">IIBBBBB", payload)
        elif chunk == b"IDAT":
            idat += payload
        elif chunk == b"IEND":
            break
    channels = 4 if color_type == 6 else 3
    stride = width * channels
    raw = zlib.decompress(bytes(idat))
    pixels = bytearray(height * stride)
    previous = bytes(stride)
    at = 0
    for y in range(height):
        ftype = raw[at]
        at += 1
        line = bytearray(raw[at:at + stride])
        at += stride
        if ftype == 1:  # Sub
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                line[i] = (line[i] + previous[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((a + previous[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = previous[i]
                c = previous[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        pixels[y * stride:(y + 1) * stride] = line
        previous = bytes(line)
    return width, height, channels, bytes(pixels)


def rgb(pixels: bytes, channels: int, width: int, x: int, y: int):
    off = (y * width + x) * channels
    return tuple(pixels[off:off + 3])


def run_demo(demo: str, icd: str, backend: str, png: str, ppm: str,
             log_path: str) -> str:
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_GRAPHICS_SIZE": str(SIZE),
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
    })
    start = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.run([demo, png, ppm], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    elapsed = time.time() - start
    text = open(log_path).read()
    if proc.returncode != 0:
        sys.stdout.write(text)
        raise SystemExit(
            f"FAIL: {backend} run exited {proc.returncode} after "
            f"{elapsed:.1f}s (log {log_path})")
    print(f"ok: {backend} run {elapsed:.1f}s (log {log_path})")
    return text


def main() -> int:
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    demo, icd, outdir, name = sys.argv[1:5]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")

    if name not in ("triangle", "cube", "textured_cube"):
        raise SystemExit(f"unknown demo kind {name!r}")
    os.makedirs(outdir, exist_ok=True)
    os.environ.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")
    if name == "textured_cube":
        # The RTL TMU is bit-exact in its fixed-point domain; against this
        # host float reference only bilinear edges may differ by one LSB.
        os.environ["AURORA_VK_TEXTURE_LSB"] = "1"
    ref_png = os.path.join(outdir, f"{name}_rtl_ref.png")
    rtl_png = os.path.join(outdir, f"{name}_rtl.png")
    ref_ppm = os.path.join(outdir, f"{name}_rtl_ref.ppm")
    rtl_ppm = os.path.join(outdir, f"{name}_rtl.ppm")

    ref_log = run_demo(demo, icd, "ref", ref_png, ref_ppm,
                       os.path.join(outdir, f"{name}_rtl_ref.log"))
    rtl_log = run_demo(demo, icd, "sim", rtl_png, rtl_ppm,
                       os.path.join(outdir, f"{name}_rtl.log"))

    failures = []

    # ---- the simulator path really ran -------------------------------------
    if "physical device: Aurora GPU (AISA SimBackend)" not in rtl_log:
        failures.append("the sim run did not report the SimBackend device")
    draws = rtl_log.count("aurora-gfx-rtl: draw")
    rasters = rtl_log.count("aurora-rtl: raster")
    shades = rtl_log.count("aurora-rtl: shade")
    rops = rtl_log.count("aurora-rtl: rop")
    rop_frag = sum(1 for line in rtl_log.splitlines()
                   if "aurora-rtl: rop " in line
                   and "rop 0 fragment" not in line)
    print(f"info: {draws} RTL draw(s), raster={rasters} shade={shades} "
    print(f"info: {draws} RTL draw(s), raster={rasters} shade={shades} "
          f"rop={rops} (fragment rops={rop_frag})")
    # G6.3 early-Z inserts a depth-test-only ROP job before the normal one,
    # and a draw whose fragments are all rejected by that pass launches no FS
    # and skips the normal ROP (it still logs one draw line).  So the stable
    # invariants are: one raster per draw, at least one ROP per draw, and no
    # more FS launches than draws.
    if draws == 0 or rasters != draws or rops < draws or shades > draws:
        failures.append("the RTL graphics stages did not all run once per draw")

    # ---- the feature gate fails loudly (no host fallback) ------------------
    if name == "triangle":
        env = dict(os.environ)
        env.update({
            "AURORA_VK_BACKEND": "sim",
            "AURORA_VK_GRAPHICS_SIZE": "256",
            "VK_ICD_FILENAMES": icd,
            "VK_LOADER_DEBUG": "error",
        })
        big_log = os.path.join(outdir, "triangle_rtl_oversize.log")
        with open(big_log, "w") as log:
            big = subprocess.run([demo, os.path.join(outdir, "oversize.png")],
                                 env=env, stdout=log,
                                 stderr=subprocess.STDOUT, timeout=120)
        big_text = open(big_log).read()
        if big.returncode == 0:
            failures.append("a 256x256 draw on the RTL backend did not fail")
        elif "limited to 128x128" not in big_text:
            failures.append("the oversize draw did not name the RTL limit")
        else:
            print("ok: oversize framebuffer rejected by the RTL feature gate")

    # ---- pixel comparison against the host reference model -----------------
    w, h, ref_channels, ref = read_png(ref_png)
    w2, h2, rtl_channels, rtl = read_png(rtl_png)
    if (w, h) != (SIZE, SIZE) or (w2, h2) != (SIZE, SIZE):
        failures.append(f"PNG dimensions {w}x{h} / {w2}x{h2} != {SIZE}x{SIZE}")
    covered = mismatches = 0
    max_delta = 0
    first = None
    for i in range(SIZE * SIZE):
        x, y = i % SIZE, i // SIZE
        a = rgb(ref, ref_channels, SIZE, x, y)
        b = rgb(rtl, rtl_channels, SIZE, x, y)
        if any(a):
            covered += 1
        if a != b:
            mismatches += 1
            max_delta = max(max_delta, max(abs(p - q) for p, q in zip(a, b)))
            if first is None:
                first = ((x, y), b, a)
    if name == "textured_cube":
        # Every pixel may differ by <=1 LSB from the float reference; the
        # fixed-point exactness is covered by tests/run_tex_sim.py.
        allowed = SIZE * SIZE
        delta_limit = 1
    elif name == "triangle":
        # Varying interpolation now runs in the RTL rasterizer and uses its
        # 16.16 screen positions, while the RefBackend interpolates at double
        # precision. A smooth gradient therefore differs by at most one 8-bit
        # LSB on ~4% of pixels (52/1352 at 64x64); the perspective_rtl test
        # uses exactly representable positions and is byte-exact.
        allowed = max(16, covered // 10)
        delta_limit = 1
    else:
        allowed = max(8, covered // 100)
        delta_limit = 8
    print(f"info: {covered} covered pixels, {mismatches} mismatches vs the "
          f"host model (allowed {allowed}), max channel delta {max_delta}")
    if mismatches > allowed:
        failures.append(f"{mismatches} pixel mismatches at {first}")
    if max_delta > delta_limit:
        failures.append(
            f"max channel delta {max_delta} > {delta_limit} at {first}")

    # Sampled points reported explicitly: corners, thirds and the centre.
    for (x, y) in ((0, 0), (SIZE // 2, SIZE // 2), (SIZE // 4, SIZE // 4),
                   (3 * SIZE // 4, SIZE // 4), (SIZE // 2, 3 * SIZE // 4),
                   (SIZE // 2, SIZE // 8), (SIZE // 8, SIZE // 2)):
        a = rgb(ref, ref_channels, SIZE, x, y)
        b = rgb(rtl, rtl_channels, SIZE, x, y)
        print(f"info: sample ({x:2d},{y:2d}) rtl={b} model={a}")
        if a != b and name != "textured_cube":
            failures.append(f"sampled point ({x},{y}) {b} != model {a}")

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print(f"png: {rtl_png}")
    print(f"{name}_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
