#!/usr/bin/env python3
"""Convert a binary PPM (P6) to PNG without external dependencies."""
import struct
import sys
import zlib


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} in.ppm out.png", file=sys.stderr)
        return 2
    data = open(argv[1], "rb").read()
    header, rest = data.split(b"\n", 1)
    dims, rest = rest.split(b"\n", 1)
    maxv, pixels = rest.split(b"\n", 1)
    if header != b"P6" or int(maxv) != 255:
        print("error: only 8-bit binary RGB PPM is supported", file=sys.stderr)
        return 1
    w, h = map(int, dims.split())
    if len(pixels) < w * h * 3:
        print("error: truncated pixel data", file=sys.stderr)
        return 1
    raw = b"".join(b"\x00" + pixels[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + \
            struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, 9)) +
           chunk(b"IEND", b""))
    open(argv[2], "wb").write(png)
    print(f"wrote {argv[2]} ({w}x{h})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
