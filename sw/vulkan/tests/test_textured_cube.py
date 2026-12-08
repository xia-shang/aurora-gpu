#!/usr/bin/env python3
"""CTest driver for the Aurora textured-cube demo (TEX / sampler2D).

Runs ``aurora_vk_textured_cube`` through the **system Vulkan loader** with
``VK_ICD_FILENAMES`` pointing at the freshly built ICD manifest, then parses
the PNG it writes (pure Python: signature/IHDR/IDAT/zlib) and checks:

* the PNG is valid, RGBA8, 512x512;
* the cube covers 20%..85% of the frame;
* the two checker tones both appear, and enough pixels lie between them to
  prove the sampler really interpolates (linear filtering) rather than
  returning a flat face colour;
* the demo's own CPU-reference comparison reports zero mismatches;
* every covered pixel is opaque.

Usage: test_textured_cube.py <aurora_vk_textured_cube> <icd.json> <outdir>
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import zlib

WIDTH = 512
HEIGHT = 512


def read_png(path: str) -> tuple[int, int, bytes]:
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "PNG signature"
    pos = 8
    width = height = 0
    idat = bytearray()
    saw_ihdr = saw_iend = False
    while pos + 8 <= len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        crc = struct.unpack_from(">I", data, pos + 8 + length)[0]
        assert (zlib.crc32(ctype + payload) & 0xFFFFFFFF) == crc, (
            f"chunk {ctype!r} CRC"
        )
        pos += 12 + length
        if ctype == b"IHDR":
            saw_ihdr = True
            width, height, depth, color_type, comp, filt, inter = struct.unpack(
                ">IIBBBBB", payload
            )
            assert (width, height) == (WIDTH, HEIGHT), "PNG dimensions"
            assert depth == 8 and color_type == 6, "PNG is 8-bit RGBA"
            assert comp == 0 and filt == 0 and inter == 0, "PNG format"
        elif ctype == b"IDAT":
            idat += payload
        elif ctype == b"IEND":
            saw_iend = True
    assert saw_ihdr and saw_iend and idat, "PNG chunk structure"

    raw = zlib.decompress(bytes(idat))
    stride = WIDTH * 4
    assert len(raw) == HEIGHT * (1 + stride), "decompressed PNG size"
    pixels = bytearray(WIDTH * HEIGHT * 4)
    for y in range(HEIGHT):
        row = raw[y * (1 + stride):(y + 1) * (1 + stride)]
        ftype = row[0]
        line = bytearray(row[1:])
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(4, stride):
                line[i] = (line[i] + line[i - 4]) & 0xFF
        elif ftype == 2:
            prev = pixels[(y - 1) * stride:y * stride] if y else bytes(stride)
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:
            prev = pixels[(y - 1) * stride:y * stride] if y else bytes(stride)
            for i in range(stride):
                a = line[i - 4] if i >= 4 else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            prev = pixels[(y - 1) * stride:y * stride] if y else bytes(stride)
            for i in range(stride):
                a = line[i - 4] if i >= 4 else 0
                b = prev[i]
                c = prev[i - 4] if i >= 4 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 0xFF
        else:
            raise AssertionError(f"unsupported PNG filter {ftype}")
        pixels[y * stride:(y + 1) * stride] = line
    return width, height, bytes(pixels)


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    demo, manifest, outdir = sys.argv[1:4]
    png_path = os.path.join(outdir, "textured_cube.png")
    ppm_path = os.path.join(outdir, "textured_cube.ppm")
    env = dict(os.environ)
    env["VK_ICD_FILENAMES"] = os.path.abspath(manifest)
    env["VK_LOADER_DEBUG"] = "error"
    print(f"demo_textured_cube: running {demo} through the Vulkan loader")
    proc = subprocess.run([demo, png_path, ppm_path], env=env,
                          capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print("demo_textured_cube: FAIL: demo exited nonzero", file=sys.stderr)
        return 1
    if "textured_cube: PASS" not in proc.stdout:
        print("demo_textured_cube: FAIL: demo did not report PASS",
              file=sys.stderr)
        return 1
    m = re.search(r"reference mismatches (\d+) / (\d+) covered", proc.stdout)
    if not m or int(m.group(1)) != 0:
        print("demo_textured_cube: FAIL: CPU reference mismatches",
              file=sys.stderr)
        return 1
    if not os.path.exists(ppm_path) or os.path.getsize(png_path) < 1000:
        print("demo_textured_cube: FAIL: output files missing", file=sys.stderr)
        return 1

    width, height, pixels = read_png(png_path)
    total = width * height
    background = tuple(pixels[0:3])
    light = dark = mid = covered = nonopaque = 0
    seen = set()
    for i in range(total):
        r, g, b, a = pixels[4 * i:4 * i + 4]
        px = (r, g, b)
        if px == background:
            continue
        covered += 1
        if a != 255:
            nonopaque += 1
        if r >= 150:
            light += 1
        elif b >= 120:
            dark += 1
        else:
            mid += 1
        if len(seen) < 64 and i % 7919 == 0:
            seen.add(px)
    frac = covered / total
    if not (0.20 <= frac <= 0.85):
        print(f"demo_textured_cube: FAIL: coverage {100.0 * frac:.1f}%",
              file=sys.stderr)
        return 1
    if light < 1000 or dark < 1000:
        print("demo_textured_cube: FAIL: checker tones missing", file=sys.stderr)
        return 1
    if mid < 500:
        print("demo_textured_cube: FAIL: no filtered (bilinear) pixels",
              file=sys.stderr)
        return 1
    if nonopaque:
        print("demo_textured_cube: FAIL: non-opaque pixels", file=sys.stderr)
        return 1
    print(f"demo_textured_cube: coverage={covered}/{total} "
          f"({100.0 * frac:.1f}%), light={light} dark={dark} filtered={mid}")
    print(f"demo_textured_cube: {len(seen)} distinct sampled colours, "
          f"0 CPU-reference mismatches")
    print("demo_textured_cube: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
