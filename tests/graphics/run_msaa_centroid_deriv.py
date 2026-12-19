#!/usr/bin/env python3
"""Bounded raw RTL G6.5i averaged-centroid + MSAA-derivative differential.

Drives the raw ``R`` rasterizer command at 4x/8x MSAA over an 8x8 target and
compares every fragment record (line 0 + MSAA side line + derivative line)
byte-for-byte against the independent integer model in
``tests/test_rasterizer_model.py``.  Covers:

  * 4x and 8x averaged centroid smooth/noperspective records (partial masks,
    full coverage == pixel centre, and a directed check that the averaged
    centroid differs from both the pixel centre and the old lowest-sample
    rule on partial pixels);
  * 4x/8x derivative lines with and without centroid qualifiers (the
    derivative plane is independent of centroid), non-sample and
    sample-shaded/fractional anchors;
  * negative matrix: centroid without its interpolation block and derivatives
    without an interpolation block (plus point/line derivative rejection)
    fault the rasterizer loudly with code 2.

Usage: PYTHONPATH=sw:tests python3 tests/graphics/run_msaa_centroid_deriv.py
       [--sim PATH]
Exit: 0 pass, 1 failure, 77 skip (no simulator).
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

from test_rasterizer_model import (  # noqa: E402
    Fragment,
    Vertex,
    averaged_centroid_offset,
    fragment_derivative_words,
    fragment_msaa_words,
    fragment_words,
    rasterize,
)

WIDTH = 8
HEIGHT = 8
M32 = 0xFFFFFFFF
VBASE = 0x1000
CONST_BASE = 0x700
COUNT_BASE = 0x900
FRAG_BASE = 0x20000
FRAG_SLOT = 0x20000
EXIT_WORD = 0x30C0000000000000


def q824(v: float) -> int:
    return int(round(v * 16777216.0)) & M32


def vertex_words(x: int, y: int, w: float, attrs: tuple[float, ...]) -> list[int]:
    return [
        (x << 16) & M32,
        (y << 16) & M32,
        0x800000,
        int(round(65536.0 / w)) & M32,
    ] + [q824(a) for a in attrs]


def triangle_record(attrs: list[tuple[float, ...]], ws: list[float]) -> bytes:
    pos = [(0, 0), (8, 0), (0, 8)]
    out = bytearray(192)
    for k in range(3):
        words = vertex_words(pos[k][0], pos[k][1], ws[k], attrs[k])
        out[k * 32 : k * 32 + 32] = struct.pack("<8I", *words)
        out[96 + k * 16 : 96 + k * 16 + 16] = struct.pack(
            "<4I", *[q824(a) for a in attrs[k]])
    # Flat trailer left zero (primitive id 0), matching the model's
    # default Vertex.color=0.
    return bytes(out)


ATTRS = [
    (0.1875, 0.3125, 0.4375, 0.5625),
    (0.9375, 0.0625, 0.6875, 0.8125),
    (0.6875, 0.8125, 0.1875, 0.9375),
]
WS = [1.0, 2.0, 4.0]


def model_vertices() -> tuple[Vertex, Vertex, Vertex]:
    pos = [(0, 0), (8, 0), (0, 8)]
    verts = []
    for (x, y), w, at in zip(pos, WS, ATTRS):
        attrs = tuple(q824(a) for a in at)
        verts.append(Vertex(x << 16, y << 16, 0x800000,
                            int(round(65536.0 / w)) & M32, 0,
                            attrs, attrs))
    return verts[0], verts[1], verts[2]


def record_bytes(f: Fragment, samples: int, deriv: bool) -> bytes:
    words = fragment_words(f)
    if samples in (4, 8):
        words += fragment_msaa_words(f, samples)
    if deriv:
        words += fragment_derivative_words(f)
    return struct.pack(f"<{len(words)}I",
                       *[w & M32 for w in words])


def check(name: str, cond: bool, detail: str) -> None:
    if not cond:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def skip(message: str) -> None:
    print(f"skip: {message}")
    sys.exit(77)


def run_sim(sim: str, image: bytes, script: str, outdir: str,
            name: str, max_cycles: str) -> subprocess.CompletedProcess:
    os.makedirs(outdir, exist_ok=True)
    image_path = os.path.join(outdir, f"{name}.img")
    script_path = os.path.join(outdir, f"{name}.sim")
    open(image_path, "wb").write(image)
    open(script_path, "w").write(script)
    cmd = [sim, "--image", image_path, "--script", script_path,
           "--max-cycles", max_cycles, "--quiet"]
    return subprocess.run(cmd, capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build/obj_dir/aurora_sim")))
    ap.add_argument("--out", default=os.path.join(ROOT, "build",
                                                  "msaa_centroid_deriv_raw"))
    ap.add_argument("--max-cycles", default="20000000")
    args = ap.parse_args()
    sim = args.sim
    if not os.access(sim, os.X_OK):
        skip(f"simulator '{sim}' is not executable")
    os.makedirs(args.out, exist_ok=True)

    cases = [
        # tag, samples, mode bits (1=noPersp0,2=noPersp1,4=centroid0,
        # 8=centroid1), deriv, sample_shading, shaded_samples
        ("cent4", 4, 2 | 4 | 8, 0, 0, 0),
        ("cent8", 8, 2 | 4 | 8, 0, 0, 0),
        ("deriv4_nocent", 4, 2, 1, 0, 0),
        ("deriv4_cent", 4, 2 | 4 | 8, 1, 0, 0),
        ("deriv8_cent", 8, 2 | 4 | 8, 1, 0, 0),
        ("deriv4_sample", 4, 2 | 4 | 8, 1, 1, 2),
        ("deriv8_sample", 8, 2, 1, 1, 0),
    ]

    image = bytearray(FRAG_BASE + len(cases) * FRAG_SLOT + 0x1000)
    struct.pack_into("<Q", image, 0x8000, EXIT_WORD)
    image[VBASE:VBASE + 192] = triangle_record(ATTRS, WS)

    tri = model_vertices()
    script_lines = []
    expectations = []
    for i, (tag, samples, mode, deriv, shading, shaded) in enumerate(cases):
        fb = FRAG_BASE + i * FRAG_SLOT
        ca = COUNT_BASE + 4 * i
        modes = (2 if mode & 1 else 0, 2 if mode & 2 else 0)
        centroid = (1 if mode & 4 else 0, 1 if mode & 8 else 0)
        res = rasterize([tri], WIDTH, HEIGHT, interpolate=True,
                        interpolate2=True, varying_modes=modes,
                        derivatives=bool(deriv), samples=samples,
                        centroid=centroid, sample_shading=bool(shading),
                        shaded_samples=shaded)
        check(f"{tag} model", res.fault == 0,
              f"fault={res.fault}, fragments={len(res.fragments)}")
        stride = (192 if deriv else 128) if samples in (4, 8) else (
            128 if deriv else 64)
        max_bytes = max(1, 512 * stride)
        # R <vb> <tc> <fb> <ca> <w> <h> <scx> <scy> <scw> <sch>
        #   <attr> <attr2> <mode> <samples> <deriv> <sampleShading>
        #   <shadedSamples>
        raster = (f"R 0x{VBASE:x} 1 0x{fb:x} 0x{ca:x} {WIDTH} {HEIGHT} "
                  f"0 0 {WIDTH} {HEIGHT} 32 48 {mode} {samples} {deriv} "
                  f"{shading} {shaded}\n")
        script_lines.append(raster)
        script_lines.append(f"D 0x{ca:x} 4 {args.out}/{tag}_count.bin")
        script_lines.append(
            f"D 0x{fb:x} {max_bytes} {args.out}/{tag}_frag.bin")
        expectations.append((tag, samples, mode, res, stride, fb, ca))
    script_lines.append(f"L 0x8000 1 1 0x{CONST_BASE:x} 0")
    proc = run_sim(sim, bytes(image), "\n".join(script_lines) + "\n",
                   args.out, "msaa_centroid_deriv_raw", args.max_cycles)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"simulator exited {proc.returncode}")

    outputs = {}
    for tag, samples, mode, res, stride, fb, ca in expectations:
        count = struct.unpack(
            "<I", open(os.path.join(args.out, f"{tag}_count.bin"),
                       "rb").read(4))[0]
        check(f"{tag} fragment count", count == len(res.fragments),
              f"rtl {count} == model {len(res.fragments)}")
        deriv = 1 if tag.startswith("deriv") else 0
        want = b"".join(record_bytes(f, samples, bool(deriv))
                        for f in res.fragments)
        got = open(os.path.join(args.out, f"{tag}_frag.bin"), "rb").read()
        got = got[:len(want)]
        if got != want:
            first = next((i for i, (a, b) in enumerate(zip(got, want))
                          if a != b), min(len(got), len(want)))
            raise SystemExit(
                f"FAIL {tag} records: first byte mismatch at {first}: "
                f"got 0x{got[first] if first < len(got) else 0:02x} "
                f"want 0x{want[first] if first < len(want) else 0:02x}")
        print(f"ok   {tag} records: {len(want)} bytes byte-exact "
              f"({len(res.fragments)} x {len(want) // max(1, count)} B)")
        outputs[tag] = (res, got, stride)

        if tag.startswith("cent"):
            full = (1 << samples) - 1
            partial = 0
            full_count = 0
            avg_vs_center = 0
            avg_vs_first = 0
            for idx, f in enumerate(res.fragments):
                # sample coverage mask is in the side-line word 0.
                cov = struct.unpack_from(
                    "<I", got, (idx * stride) + 64)[0]
                m = cov
                if m != 0 and m != full:
                    partial += 1
                    ox, oy = averaged_centroid_offset(samples, m)
                    first = (m & -m).bit_length() - 1
                    offs = ((0x6000, 0x2000), (0xE000, 0x6000),
                            (0x2000, 0xA000), (0xA000, 0xE000)) if samples == 4 \
                        else ((0x9000, 0x5000), (0x7000, 0xB000),
                              (0xD000, 0x9000), (0x5000, 0x3000),
                              (0x3000, 0xD000), (0x1000, 0x7000),
                              (0xB000, 0xF000), (0xF000, 0x1000))
                    if (ox, oy) != (0x8000, 0x8000):
                        avg_vs_center += 1
                    if (ox, oy) != offs[first]:
                        avg_vs_first += 1
                elif m == full:
                    full_count += 1
            fox, foy = averaged_centroid_offset(samples, full)
            check(f"{tag} full coverage centroid",
                  full_count > 0 and (fox, foy) == (0x8000, 0x8000),
                  f"{full_count} full pixels average to pixel centre exactly")
            check(f"{tag} partial masks",
                  partial > 0 and avg_vs_center > 0 and avg_vs_first > 0,
                  f"{partial} partial pixels, avg!=center {avg_vs_center}, "
                  f"avg!=lowest {avg_vs_first}")

    # Derivative plane must be independent of the centroid qualifier: the
    # deriv4_nocent and deriv4_cent records share geometry and order, so the
    # derivative line (line 2, bytes 128..191) must be byte-identical while
    # the shaded varying line (bytes 32..63) differs on partial pixels.
    _, got_a, _ = outputs["deriv4_nocent"]
    _, got_b, _ = outputs["deriv4_cent"]
    if len(got_a) == len(got_b) and len(got_a) > 0:
        same_deriv = all(got_a[i * 192 + 128:i * 192 + 192] ==
                         got_b[i * 192 + 128:i * 192 + 192]
                         for i in range(len(got_a) // 192))
        diff_val = any(got_a[i * 192 + 32:i * 192 + 64] !=
                       got_b[i * 192 + 32:i * 192 + 64]
                       for i in range(len(got_a) // 192))
        check("centroid derivative plane independent", same_deriv and diff_val,
              "derivative line identical; centroid varying words differ")
    else:
        raise SystemExit("FAIL centroid derivative comparison: record sizes")

    # Negative matrix: separate invocations because a fault aborts the script.
    def expect_fault(name: str, raster: str, block: str) -> None:
        bad_image = bytearray(image)
        script = raster + f"\nL 0x8000 1 1 0x{CONST_BASE:x} 0\n"
        proc = run_sim(sim, bytes(bad_image), script, args.out, name,
                       args.max_cycles)
        check(name, proc.returncode != 0 and f"{block} FAULT" in proc.stderr,
              "fault reported, no silent fallback")

    # centroid1 without interp2 block
    expect_fault(
        "neg_centroid_no_block",
        f"R 0x{VBASE:x} 1 0x{FRAG_BASE:x} 0x{COUNT_BASE:x} "
        f"{WIDTH} {HEIGHT} 0 0 {WIDTH} {HEIGHT} 32 0 8 4 0 0 0",
        "raster")
    # derivatives without any interpolation block
    expect_fault(
        "neg_deriv_no_interp",
        f"R 0x{VBASE:x} 1 0x{FRAG_BASE:x} 0x{COUNT_BASE:x} "
        f"{WIDTH} {HEIGHT} 0 0 {WIDTH} {HEIGHT} 0 0 0 4 1 0 0",
        "raster")
    # point/line primitive with derivatives (1x line, K 2)
    expect_fault(
        "neg_line_deriv",
        f"R 0x{VBASE:x} 1 0x{FRAG_BASE:x} 0x{COUNT_BASE:x} "
        f"{WIDTH} {HEIGHT} 0 0 {WIDTH} {HEIGHT} 32 0 0 1 1 0 0 "
        f"K 2 65536",
        "raster")
    # sample shading 1x (regression of existing contract)
    expect_fault(
        "neg_sample_shading_1x",
        f"R 0x{VBASE:x} 1 0x{FRAG_BASE:x} 0x{COUNT_BASE:x} "
        f"{WIDTH} {HEIGHT} 0 0 {WIDTH} {HEIGHT} 32 0 0 1 0 1 0",
        "raster")

    print("msaa_centroid_deriv_raw: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
