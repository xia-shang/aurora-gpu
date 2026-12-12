#!/usr/bin/env python3
"""Vulkan-level culling/winding check on the RTL graphics path (G6.1).

Runs ``aurora_vk_triangle`` at 64x64 with ``AURORA_VK_CULL`` /
``AURORA_VK_FRONT`` set, once on the host reference and once on the RTL
backend:

* clockwise front face + cull back: the triangle is front-facing, both
  backends draw it and the images must match;
* counter-clockwise front face + cull back: the same triangle is back-facing,
  the RTL assembler must emit zero triangles and both backends report the
  empty draw.

This exercises the Vulkan front-face/winding rule end to end through the ICD
(no host culling remains).

Usage: run_cull_rtl.py <triangle-demo> <icd.json> <outdir>
Exit: 0 pass, 1 failure, 77 skip (no simulator).
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import zlib

SIZE = 64
TIMEOUT = 1800


def skip(message: str) -> "None":
    print(f"skip: {message}")
    sys.exit(77)


def read_png(path: str):
    data = open(path, "rb").read()
    pos = 8
    width = height = channels = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        chunk = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk == b"IHDR":
            width, height, _, color_type, _, _, _ = struct.unpack(
                ">IIBBBBB", payload
            )
            channels = 4 if color_type == 6 else 3
        elif chunk == b"IDAT":
            idat += payload
        elif chunk == b"IEND":
            break
    stride = width * channels
    raw = zlib.decompress(bytes(idat))
    pixels = bytearray(height * stride)
    prev = bytes(stride)
    at = 0
    for y in range(height):
        ftype = raw[at]
        at += 1
        line = bytearray(raw[at : at + stride])
        at += stride
        if ftype == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        pixels[y * stride : (y + 1) * stride] = line
        prev = bytes(line)
    return width, height, channels, bytes(pixels)


def run(demo, icd, backend, png, log_path, cull, front):
    env = dict(os.environ)
    env.update({
        "AURORA_VK_BACKEND": backend,
        "AURORA_VK_GRAPHICS_SIZE": str(SIZE),
        "VK_ICD_FILENAMES": icd,
        "VK_LOADER_DEBUG": "error",
        "AURORA_VK_CULL": cull,
        "AURORA_VK_FRONT": front,
    })
    with open(log_path, "w") as log:
        proc = subprocess.run([demo, png], env=env, stdout=log,
                              stderr=subprocess.STDOUT, timeout=TIMEOUT)
    return proc.returncode, open(log_path).read()


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    demo, icd, outdir = sys.argv[1:4]
    sim = os.environ.get("AURORA_SIM", "")
    if not sim or not os.access(sim, os.X_OK):
        skip(f"AURORA_SIM='{sim}' is not an executable simulator")
    os.makedirs(outdir, exist_ok=True)
    os.environ.setdefault("AURORA_SIM_TIMEOUT_MS", "900000")

    failures = []
    configs = [
        # name, cull, front, expect_draw
        ("keep_cw_front_cull_back", "back", "cw", True),
        ("drop_ccw_back_cull_back", "back", "ccw", False),
    ]
    for name, cull, front, keep in configs:
        ref_png = os.path.join(outdir, f"cull_{name}_ref.png")
        rtl_png = os.path.join(outdir, f"cull_{name}_rtl.png")
        ref_rc, ref_log = run(demo, icd, "ref", ref_png,
                              os.path.join(outdir, f"cull_{name}_ref.log"),
                              cull, front)
        rtl_rc, rtl_log = run(demo, icd, "sim", rtl_png,
                              os.path.join(outdir, f"cull_{name}_rtl.log"),
                              cull, front)
        print(f"info: {name}: ref exit {ref_rc}, rtl exit {rtl_rc}")
        if keep:
            if ref_rc != 0 or rtl_rc != 0:
                failures.append(f"{name}: expected both runs to draw")
                continue
            if "physical device: Aurora GPU (AISA SimBackend)" not in rtl_log:
                failures.append(f"{name}: the sim run did not use SimBackend")
            w, h, rc, ref = read_png(ref_png)
            w2, h2, rtc, rtl = read_png(rtl_png)
            if (w, h) != (SIZE, SIZE) or (w2, h2) != (SIZE, SIZE):
                failures.append(f"{name}: image size {w}x{h} / {w2}x{h2}")
                continue
            bad = 0
            max_delta = 0
            for i in range(SIZE * SIZE):
                a = ref[i * rc : i * rc + 3]
                b = rtl[i * rtc : i * rtc + 3]
                if a != b:
                    bad += 1
                    max_delta = max(max_delta,
                                    max(abs(p - q) for p, q in zip(a, b)))
            covered = sum(
                1 for i in range(SIZE * SIZE)
                if any(ref[i * rc : i * rc + 3])
            )
            print(f"info: {name}: {bad}/{covered} pixel mismatches, max "
                  f"channel delta {max_delta}")
            # RTL varying interpolation uses the rasterizer's 16.16 screen
            # positions; a smooth gradient may therefore differ from the
            # double-precision host reference by one 8-bit LSB.
            if max_delta > 1 or bad > max(8, covered // 10):
                failures.append(
                    f"{name}: {bad} ref/RTL pixel mismatches, max delta "
                    f"{max_delta}")
        else:
            if ref_rc == 0 or rtl_rc == 0:
                failures.append(f"{name}: expected the culled draw to be empty")
            if "raster 0 triangle(s)" not in rtl_log:
                failures.append(
                    f"{name}: the RTL log does not report an empty triangle list"
                )

    if failures:
        for message in failures:
            print(f"FAIL: {message}", file=sys.stderr)
        return 1
    print("cull_rtl: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
