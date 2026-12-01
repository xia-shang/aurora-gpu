#!/usr/bin/env python3
"""Assemble the triangle shaders and drive the RTL pipeline end-to-end.

Sequence: vertex shader (3 threads) -> hardware rasterizer -> fragment shader
(one thread per covered pixel) -> framebuffer PPM.

Usage: PYTHONPATH=sw python3 tests/graphics/run_triangle.py [--sim PATH]
"""
import argparse
import os
import struct
import subprocess
import sys
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))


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
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    open(png_path, "wb").write(png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--out", default=os.path.join(ROOT, "build/triangle.ppm"))
    ap.add_argument("--max-cycles", default="4000000")
    args = ap.parse_args()

    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)
    vs_src = os.path.join(ROOT, "tests/programs/gfx_triangle_vs.s")
    fs_src = os.path.join(ROOT, "tests/programs/gfx_triangle_fs.s")
    assemble(vs_src, os.path.join(build, "triangle_vs.hex"), os.path.join(build, "triangle_vs.img"))
    assemble(fs_src, os.path.join(build, "triangle_fs.hex"), os.path.join(build, "triangle_fs.img"))

    img = bytearray(0x3004)
    vs = open(os.path.join(build, "triangle_vs.img"), "rb").read()
    fs = open(os.path.join(build, "triangle_fs.img"), "rb").read()
    img[0:len(vs)] = vs
    img[0x800:0x800 + len(fs)] = fs

    # Three vertices: (ndc x, y), RGBA8 color, z
    verts = [
        (-0.85, -0.85, 0x0000FF, 0.0),
        (0.85, -0.85, 0x00FF00, 0.0),
        (0.0, 0.85, 0xFF0000, 0.0),
    ]
    for i, (x, y, c, z) in enumerate(verts):
        off = 0x1000 + 16 * i
        struct.pack_into("<ffIf", img, off, x, y, c, z)

    consts = [0.5, -0.5, 128.0, 65536.0, 16777215.0, 1.0]
    for i, f in enumerate(consts):
        struct.pack_into("<f", img, 0x1400 + 4 * i, f)

    img_path = os.path.join(build, "triangle.img")
    open(img_path, "wb").write(img)

    script = f"""# Aurora triangle demo
L 0x0 0x1 0x3 0x1400 0x0
R 0x2000 0x1 0x10000 0x3000 128 128
LF 0x800 0x20 0x1400 0x0 0xa8
D 0x3000 4 {os.path.join(build, 'triangle_count.bin')}
P 0x200000 128 128 {args.out}
"""
    script_path = os.path.join(build, "triangle.sim")
    open(script_path, "w").write(script)

    cmd = [args.sim, "--image", img_path, "--script", script_path,
           "--max-cycles", args.max_cycles, "--quiet"]
    print("running:", " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"simulator exited {rc}")
        return rc
    print(f"framebuffer: {args.out}")
    try:
        ppm_to_png(args.out, os.path.splitext(args.out)[0] + ".png")
        print(f"png: {os.path.splitext(args.out)[0] + '.png'}")
    except Exception as e:
        print(f"(png conversion skipped: {e})")
    count = struct.unpack("<I", open(os.path.join(build, "triangle_count.bin"), "rb").read())[0]
    print(f"fragments: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
