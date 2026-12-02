#!/usr/bin/env python3
"""CTest driver for the Aurora cube demo (depth-tested Vulkan graphics).

Runs ``aurora_vk_cube`` through the **system Vulkan loader** with
``VK_ICD_FILENAMES`` pointing at the freshly built ICD manifest, then parses
the PNG it writes (pure Python: signature/IHDR/IDAT/zlib) and checks:

* the PNG is valid, RGBA8, 512x512;
* the cube covers a sensible number of pixels (20%..85% of the frame);
* exactly the three camera-facing face colours appear, each with a large
  pixel count;
* none of the three hidden-face colours appears anywhere -- a depth-testing
  failure would show a back face bleeding through;
* every pixel is either the render-pass background or one of the six flat
  face colours (the fragment shader writes flat per-face colours).

Usage: test_cube.py <aurora_vk_cube> <aurora_icd.x86_64.json> <output-dir>
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import zlib

WIDTH = 512
HEIGHT = 512

# Colors are the float face colors in cube.c converted with the ICD's
# round(value * 255) UNORM conversion.
FACE_COLORS = {
    "+X": (255, 38, 38),
    "+Y": (38, 230, 51),
    "+Z": (51, 77, 255),
    "-X": (26, 204, 204),
    "-Y": (230, 51, 230),
    "-Z": (242, 230, 51),
}
VISIBLE = ("+X", "+Y", "+Z")
HIDDEN = ("-X", "-Y", "-Z")

failures: list[str] = []


def check(cond: bool, message: str) -> None:
    if cond:
        print(f"demo_cube: ok: {message}")
    else:
        print(f"demo_cube: FAIL: {message}", file=sys.stderr)
        failures.append(message)


def read_png(path: str) -> tuple[int, int, bytes]:
    data = open(path, "rb").read()
    check(data[:8] == b"\x89PNG\r\n\x1a\n", "PNG signature")
    pos = 8
    width = height = 0
    idat = bytearray()
    saw_ihdr = saw_iend = False
    while pos + 8 <= len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        ctype = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        crc = struct.unpack_from(">I", data, pos + 8 + length)[0]
        check(
            (zlib.crc32(ctype + payload) & 0xFFFFFFFF) == crc,
            f"PNG chunk {ctype!r} CRC",
        )
        pos += 12 + length
        if ctype == b"IHDR":
            saw_ihdr = True
            width, height, depth, color_type, comp, filt, inter = struct.unpack(
                ">IIBBBBB", payload
            )
            check((width, height) == (WIDTH, HEIGHT),
                  f"PNG dimensions {width}x{height} == {WIDTH}x{HEIGHT}")
            check(depth == 8 and color_type == 6,
                  "PNG is 8-bit RGBA (colour type 6)")
            check(comp == 0 and filt == 0 and inter == 0,
                  "PNG uses standard compression/filter and no interlace")
        elif ctype == b"IDAT":
            idat += payload
        elif ctype == b"IEND":
            saw_iend = True
    check(saw_ihdr, "PNG has IHDR")
    check(saw_iend, "PNG has IEND")
    check(len(idat) > 0, "PNG has IDAT data")

    raw = zlib.decompress(bytes(idat))
    stride = WIDTH * 4
    check(len(raw) == HEIGHT * (1 + stride),
          "decompressed PNG scanline size")
    pixels = bytearray(WIDTH * HEIGHT * 4)
    for y in range(HEIGHT):
        row = raw[y * (1 + stride):(y + 1) * (1 + stride)]
        ftype = row[0]
        line = bytearray(row[1:])
        if ftype == 0:
            pass
        elif ftype == 1:  # Sub
            for i in range(4, stride):
                line[i] = (line[i] + line[i - 4]) & 0xFF
        elif ftype == 2:  # Up
            if y:
                prev = pixels[(y - 1) * stride:y * stride]
                for i in range(stride):
                    line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            prev = pixels[(y - 1) * stride:y * stride] if y else bytes(stride)
            for i in range(stride):
                a = line[i - 4] if i >= 4 else 0
                line[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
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
            check(False, f"PNG scanline {y} uses unsupported filter {ftype}")
        pixels[y * stride:(y + 1) * stride] = line
    return width, height, bytes(pixels)


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    demo, manifest, outdir = sys.argv[1:4]
    png_path = os.path.join(outdir, "cube.png")
    ppm_path = os.path.join(outdir, "cube.ppm")
    env = dict(os.environ)
    env["VK_ICD_FILENAMES"] = os.path.abspath(manifest)
    env["VK_LOADER_DEBUG"] = "error"
    print(f"demo_cube: running {demo} through the system Vulkan loader")
    proc = subprocess.run(
        [demo, png_path, ppm_path], env=env, capture_output=True, text=True
    )
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    check(proc.returncode == 0, "demo exits 0")
    check("cube: PASS" in proc.stdout, "demo reports PASS")
    check(os.path.getsize(png_path) > 1000, "PNG file is non-trivial")
    check(os.path.exists(ppm_path), "PPM file was written")

    width, height, pixels = read_png(png_path)
    total = width * height
    background = tuple(pixels[0:3])  # corner pixel is the clear colour
    counts = {name: 0 for name in FACE_COLORS}
    other = 0
    for i in range(total):
        px = (pixels[4 * i], pixels[4 * i + 1], pixels[4 * i + 2])
        matched = False
        for name, color in FACE_COLORS.items():
            if px == color:
                counts[name] += 1
                matched = True
                break
        if not matched and px != background:
            other += 1
    covered = total - sum(1 for i in range(total)
                          if (pixels[4 * i], pixels[4 * i + 1],
                              pixels[4 * i + 2]) == background)
    frac = covered / total
    check(0.20 <= frac <= 0.85,
          f"cube coverage {covered} px = {100.0 * frac:.1f}% in [20%, 85%]")
    for name in VISIBLE:
        check(counts[name] > 2000,
              f"visible face {name} colour appears ({counts[name]} px)")
    for name in HIDDEN:
        check(counts[name] == 0,
              f"hidden face {name} colour never appears ({counts[name]} px)")
    check(other == 0, f"no pixels outside the flat face palette ({other})")

    # Sampled face colours: the centre must be a camera-facing face colour and
    # a set of deterministic samples must all match the palette.
    cx, cy = width // 2, height // 2
    centre = tuple(pixels[4 * (cy * width + cx):4 * (cy * width + cx) + 3])
    check(centre in (FACE_COLORS["+X"], FACE_COLORS["+Y"], FACE_COLORS["+Z"]),
          f"centre pixel {centre} is a visible face colour")
    sample_points = [(x, y) for y in range(64, height, 97)
                     for x in range(64, width, 89)]
    sampled_visible = 0
    for x, y in sample_points:
        px = tuple(pixels[4 * (y * width + x):4 * (y * width + x) + 3])
        check((px == background or px in FACE_COLORS.values()),
              f"sample ({x},{y}) is background or a flat face colour")
        if px in (FACE_COLORS["+X"], FACE_COLORS["+Y"], FACE_COLORS["+Z"]):
            sampled_visible += 1
    check(sampled_visible >= 3,
          f"sampled {sampled_visible} visible-face pixels")
    print(f"demo_cube: coverage={covered}/{total} ({100.0 * frac:.2f}%), "
          f"visible pixel counts="
          + ", ".join(f"{n}:{counts[n]}" for n in VISIBLE))
    if failures:
        print(f"demo_cube: {len(failures)} failure(s)", file=sys.stderr)
        return 1
    print("demo_cube: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
