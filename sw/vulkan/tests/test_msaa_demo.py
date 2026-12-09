#!/usr/bin/env python3
"""CTest driver for the Aurora 4x MSAA triangle demo (G6.5).

Runs ``aurora_vk_msaa_triangle`` through the **system Vulkan loader** with
``VK_ICD_FILENAMES`` pointing at the freshly built ICD manifest, then parses
the PNGs it writes (pure Python: signature/IHDR/IDAT/zlib) and checks:

* both PNGs are valid RGBA8 256x256 and the comparison PNG is 512x256;
* the 1x image contains only the background and exact triangle colour -- no
  intermediate edge colours;
* the 4x resolved image contains many intermediate edge colours (>= 50);
* 4x coverage (pixels with at least one sample) is at least 1x coverage;
* the demo's own resolve-average and "interior equals 1x" checks passed;
* the comparison PNG is exactly the 1x image | the 4x image.

Usage: test_msaa_demo.py <aurora_vk_msaa_triangle> <icd.json> <outdir>
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import zlib

WIDTH = 256
HEIGHT = 256
BG = (11, 13, 18)          # unorm8(0.045, 0.05, 0.07)
TRI = (51, 204, 255)       # unorm8(0.2, 0.8, 1.0)

failures: list[str] = []


def check(cond: bool, message: str) -> None:
    if cond:
        print(f"demo_msaa: ok: {message}")
    else:
        print(f"demo_msaa: FAIL: {message}", file=sys.stderr)
        failures.append(message)


def read_png(path: str, width: int, height: int) -> bytes:
    data = open(path, "rb").read()
    check(data[:8] == b"\x89PNG\r\n\x1a\n", f"{path}: PNG signature")
    pos = 8
    idat = bytearray()
    saw_ihdr = saw_iend = False
    while pos + 8 <= len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        crc = struct.unpack_from(">I", data, pos + 8 + length)[0]
        check((zlib.crc32(ctype + payload) & 0xFFFFFFFF) == crc,
              f"{path}: chunk {ctype!r} CRC")
        pos += 12 + length
        if ctype == b"IHDR":
            saw_ihdr = True
            w, h, depth, color_type, comp, filt, inter = struct.unpack(
                ">IIBBBBB", payload)
            check((w, h) == (width, height),
                  f"{path}: dimensions {w}x{h} == {width}x{height}")
            check(depth == 8 and color_type == 6, f"{path}: 8-bit RGBA")
            check(comp == 0 and filt == 0 and inter == 0, f"{path}: PNG format")
        elif ctype == b"IDAT":
            idat += payload
        elif ctype == b"IEND":
            saw_iend = True
    check(saw_ihdr and saw_iend and idat, f"{path}: PNG chunk structure")

    raw = zlib.decompress(bytes(idat))
    stride = width * 4
    check(len(raw) == height * (1 + stride), f"{path}: decompressed size")
    pixels = bytearray(width * height * 4)
    for y in range(height):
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
            raise AssertionError(f"{path}: unsupported PNG filter {ftype}")
        pixels[y * stride:(y + 1) * stride] = line
    return bytes(pixels)


def classify(pixels: bytes) -> tuple[int, int, int]:
    covered = 0
    intermediate = 0
    exact = 0
    for i in range(WIDTH * HEIGHT):
        p = tuple(pixels[4 * i:4 * i + 3])
        if p == BG:
            continue
        covered += 1
        if p == TRI:
            exact += 1
        else:
            intermediate += 1
    return covered, exact, intermediate


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    demo, manifest, outdir = sys.argv[1:4]
    png_1x = os.path.join(outdir, "msaa_triangle_1x.png")
    png_4x = os.path.join(outdir, "msaa_triangle_4x.png")
    png_cmp = os.path.join(outdir, "msaa_triangle_compare.png")
    env = dict(os.environ)
    env["VK_ICD_FILENAMES"] = os.path.abspath(manifest)
    env["VK_LOADER_DEBUG"] = "error"
    print(f"demo_msaa: running {demo} through the Vulkan loader")
    proc = subprocess.run([demo, outdir], env=env, capture_output=True,
                          text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print("demo_msaa: FAIL: demo exited nonzero", file=sys.stderr)
        return 1
    if "msaa_triangle: PASS" not in proc.stdout:
        print("demo_msaa: FAIL: demo did not report PASS", file=sys.stderr)
        return 1

    px1 = read_png(png_1x, WIDTH, HEIGHT)
    px4 = read_png(png_4x, WIDTH, HEIGHT)
    cmp = read_png(png_cmp, WIDTH * 2, HEIGHT)

    c1, e1, i1 = classify(px1)
    c4, e4, i4 = classify(px4)
    check(i1 == 0, "1x image has no intermediate edge colours")
    check(c1 > (WIDTH * HEIGHT) // 5, "1x triangle covers a plausible area")
    check(i4 >= 50, f"4x image has many intermediate edge colours ({i4})")
    check(c4 >= c1, f"4x coverage {c4} >= 1x coverage {c1}")
    changed = 0
    changed_intermediate = True
    for i in range(WIDTH * HEIGHT):
        a = px1[4 * i:4 * i + 4]
        b = px4[4 * i:4 * i + 4]
        if a != b:
            changed += 1
            if tuple(b[:3]) in (BG, TRI):
                changed_intermediate = False
    check(changed_intermediate,
          "every pixel changed by 4x is an intermediate edge colour")
    check(changed >= 50, f"4x differs from 1x at {changed} edge pixels")

    stride_cmp = WIDTH * 2 * 4
    left_ok = right_ok = True
    for y in range(HEIGHT):
        left = cmp[y * stride_cmp:y * stride_cmp + WIDTH * 4]
        right = cmp[y * stride_cmp + WIDTH * 4:(y + 1) * stride_cmp]
        if left != px1[y * WIDTH * 4:(y + 1) * WIDTH * 4]:
            left_ok = False
        if right != px4[y * WIDTH * 4:(y + 1) * WIDTH * 4]:
            right_ok = False
    check(left_ok and right_ok, "comparison PNG is exactly 1x | 4x")

    print(f"demo_msaa: 1x covered={c1} intermediate={i1}; "
          f"4x covered={c4} intermediate={i4}; changed={changed}")
    if failures:
        print(f"demo_msaa: {len(failures)} failure(s)", file=sys.stderr)
        return 1
    print("demo_msaa: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
