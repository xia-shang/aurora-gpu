#!/usr/bin/env python3
"""Bounded raw RTL G6.2e 3/4 varying-location differential.

Drives the raw ``A`` (assemble + raster) command for 3 and 4 non-flat
smooth/noperspective varying blocks over an 8x8 target at 1x/4x/8x and
compares every packed 256-byte triangle record and every fragment record
line (line 0, MSAA side line, derivative line, block2/3 extension line)
byte-for-byte against the independent integer models in
``tests/test_primitive_assembler_model.py`` and
``tests/test_rasterizer_model.py``.  Covers perspective, noperspective,
averaged-centroid, per-sample 4x/8x, flat provoking payload and the
derivative line staying at its legacy offset with the extension line last.
The negative matrix drives raw ``R`` jobs with ``V`` block bits and expects
fault 2 for missing interpolation blocks/qualifiers (interp3 without interp2,
interp4 without interp3, centroid2/3 or noperspective2 without their block).

Usage: PYTHONPATH=sw:tests python3 tests/graphics/run_vary4.py [--sim PATH]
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

from test_primitive_assembler_model import (  # noqa: E402
    Assembled,
    ScreenVertex,
    Viewport,
    assemble,
)
from test_rasterizer_model import (  # noqa: E402
    Vertex,
    fragment_derivative_words,
    fragment_ext_words,
    fragment_msaa_words,
    fragment_words,
    rasterize,
)

WIDTH = 8
HEIGHT = 8
M32 = 0xFFFFFFFF
VBASE = 0x1000
TRI_BASE = 0x22000
TV_BASE = 0x20000
PRIM_COUNT = 0x9000
FRAG_BASE = 0x30000
COUNT_BASE = 0xA000
EXIT_WORD = 0x30C0000000000000
IN_STRIDE = 96
ATTR_OFF = 16
ATTR2_OFF = 32
ATTR3_OFF = 48
ATTR4_OFF = 64
PAYLOAD_OFF = 80
VP = Viewport(width=WIDTH << 16, height=HEIGHT << 16)


def q824(v: float) -> int:
    return int(round(v * 16777216.0)) & M32


def record_words(v: ScreenVertex, prim: int) -> list[int]:
    return [v.sx & M32, v.sy & M32, v.depth, v.invw,
            v.attrs[0] & M32, v.attrs[1] & M32,
            v.attrs[2] & M32, v.attrs[3] & M32]


def attr_words(a: tuple[int, int, int, int]) -> list[int]:
    return [x & M32 for x in a]


def tri_bytes_256(model: Assembled, index: int) -> bytes:
    tri = model.triangles[index]
    prim = model.primitive_ids[index]
    out = bytearray(256)
    for k, v in enumerate(tri):
        out[k * 32 : k * 32 + 32] = struct.pack(
            "<8I", *record_words(v, prim))
        out[96 + k * 16 : 96 + k * 16 + 16] = struct.pack(
            "<4I", *attr_words(v.attrs2))
        out[144 + k * 16 : 144 + k * 16 + 16] = struct.pack(
            "<4I", *attr_words(v.attrs3))
        out[192 + k * 16 : 192 + k * 16 + 16] = struct.pack(
            "<4I", *attr_words(v.attrs4))
    out[240:256] = struct.pack("<4I", tri[0].payload, prim, 0, 0)
    return bytes(out)


def tv_bytes(model: Assembled, count: int) -> bytes:
    out = bytearray(count * 32)
    for i in range(count):
        v = model.transformed[i]
        out[i * 32 : i * 32 + 32] = struct.pack(
            "<4I4I", v.sx & M32, v.sy & M32, v.depth, v.invw,
            0, 0, 0, 0)
    return bytes(out)


def record_bytes(f, samples: int, deriv: bool) -> bytes:
    words = fragment_words(f)
    if samples in (4, 8):
        words += fragment_msaa_words(f, samples)
    if deriv:
        words += fragment_derivative_words(f)
    ext = fragment_ext_words(f)
    if ext is not None:
        words += ext
    return struct.pack(f"<{len(words)}I", *[w & M32 for w in words])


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


ATTR_BLOCKS = [
    [
        (0.1875, 0.3125, 0.4375, 0.5625),
        (0.9375, 0.0625, 0.6875, 0.8125),
        (0.6875, 0.8125, 0.1875, 0.9375),
    ],
    [
        (0.0625, 0.1875, 0.6875, 0.3125),
        (0.8125, 0.9375, 0.0625, 0.4375),
        (0.4375, 0.5625, 0.8125, 0.1875),
    ],
    [
        (0.25, 0.5, 0.75, 0.0625),
        (0.5, 0.75, 0.25, 0.9375),
        (0.75, 0.25, 0.5, 0.4375),
    ],
    [
        (0.125, 0.375, 0.625, 0.875),
        (0.875, 0.125, 0.375, 0.625),
        (0.625, 0.875, 0.125, 0.375),
    ],
]
CLIP_VERTS = [
    (-0.9, -0.9, 0.25, 1.0),
    (0.9, -0.9, 0.5, 2.0),
    (-0.9, 0.9, 0.75, 4.0),
]
PAYLOADS = [0x11, 0x22, 0x33]


def mode_bits(nopersp: list[str], centroid: list[str]) -> int:
    bits = 0
    n_map = {"b0": 1, "b1": 2, "b2": 16, "b3": 32}
    c_map = {"b0": 4, "b1": 8, "b2": 64, "b3": 128}
    for b in nopersp:
        bits |= n_map[b]
    for b in centroid:
        bits |= c_map[b]
    return bits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build/obj_dir/aurora_sim")))
    ap.add_argument("--out", default=os.path.join(ROOT, "build",
                                                  "vary4_raw"))
    ap.add_argument("--max-cycles", default="20000000")
    args = ap.parse_args()
    sim = args.sim
    if not os.access(sim, os.X_OK):
        skip(f"simulator '{sim}' is not executable")
    os.makedirs(args.out, exist_ok=True)

    # tag, blocks, mode tuple, centroid tuple, samples, derivatives,
    # noperspective block names for raw mode bits, centroid names.
    cases = [
        ("vary3_1x", 3, (0, 2, 0, 0), (0, 0, 0, 0), 1, False,
         ["b1"], []),
        ("vary3_4x_cent", 3, (0, 2, 0, 0), (0, 0, 1, 0), 4, False,
         ["b1"], ["b2"]),
        ("vary4_1x", 4, (0, 2, 2, 0), (0, 0, 0, 0), 1, False,
         ["b1", "b2"], []),
        ("vary4_4x_cent", 4, (0, 2, 0, 2), (0, 0, 1, 1), 4, False,
         ["b1", "b3"], ["b2", "b3"]),
        ("vary4_4x_deriv", 4, (0, 2, 0, 2), (0, 0, 1, 1), 4, True,
         ["b1", "b3"], ["b2", "b3"]),
        ("vary4_8x_cent", 4, (0, 2, 0, 2), (0, 0, 1, 1), 8, False,
         ["b1", "b3"], ["b2", "b3"]),
    ]

    image = bytearray(FRAG_BASE + len(cases) * 0x20000 + 0x1000)
    struct.pack_into("<Q", image, 0x8000, EXIT_WORD)

    script_lines = []
    expectations = []
    for i, (tag, nblocks, modes, cent, samples, deriv,
            nopersp_list, cent_list) in enumerate(cases):
        blocks_used = [ATTR_BLOCKS[b] for b in range(nblocks)]
        model = assemble(
            CLIP_VERTS, payloads=PAYLOADS,
            attrs=blocks_used[0], attrs2=blocks_used[1],
            attrs3=blocks_used[2] if nblocks >= 3 else None,
            attrs4=blocks_used[3] if nblocks >= 4 else None,
            vp=VP, guard=2, provoking_last=True, topology="list",
            prim_count=1,
        )
        mverts = []
        for a, b, c in model.triangles:
            mverts.append((
                Vertex(a.sx, a.sy, a.depth, a.invw, a.payload,
                       a.attrs, a.attrs2, a.attrs3, a.attrs4),
                Vertex(b.sx, b.sy, b.depth, b.invw, b.payload,
                       b.attrs, b.attrs2, b.attrs3, b.attrs4),
                Vertex(c.sx, c.sy, c.depth, c.invw, c.payload,
                       c.attrs, c.attrs2, c.attrs3, c.attrs4),
            ))
        res = rasterize(
            mverts, WIDTH, HEIGHT,
            interpolate=True, interpolate2=True,
            interpolate3=nblocks >= 3, interpolate4=nblocks >= 4,
            varying_modes=modes, derivatives=deriv, samples=samples,
            centroid=cent, sample_shading=False, shaded_samples=0,
        )
        check(f"{tag} model config", res.fault == 0,
              f"fault={res.fault}, fragments={len(res.fragments)}")
        stride = 64 + (64 if samples in (4, 8) else 0) + \
            (64 if deriv else 0) + (64 if nblocks >= 3 else 0)

        case_vb = VBASE + i * 0x600
        for k in range(3):
            raw = bytearray(IN_STRIDE)
            struct.pack_into("<4f", raw, 0, *CLIP_VERTS[k])
            for b in range(4):
                off = [ATTR_OFF, ATTR2_OFF, ATTR3_OFF, ATTR4_OFF][b]
                if b < nblocks:
                    struct.pack_into("<4f", raw, off, *blocks_used[b][k])
            struct.pack_into("<I", raw, PAYLOAD_OFF, PAYLOADS[k])
            off = case_vb + k * IN_STRIDE
            image[off : off + IN_STRIDE] = bytes(raw)

        tri_base = TRI_BASE + i * 0x100
        tv_base = TV_BASE + i * 0x100
        prim_ca = PRIM_COUNT + 4 * i
        fb = FRAG_BASE + i * 0x20000
        ca = COUNT_BASE + 4 * i
        mbits = mode_bits(nopersp_list, cent_list)
        a3 = ATTR3_OFF if nblocks >= 3 else 0
        a4 = ATTR4_OFF if nblocks >= 4 else 0
        raster = (
            f"A 0x{case_vb:x} 3 {IN_STRIDE} 0x{tri_base:x} "
            f"0x{prim_ca:x} 0x{tv_base:x} "
            f"{VP.x} {VP.y} {VP.width} {VP.height} "
            f"{VP.depth_min} {VP.depth_max} 0 0 1 2 {PAYLOAD_OFF} "
            f"0x{fb:x} 0x{ca:x} {WIDTH} {HEIGHT} "
            f"0 0 {WIDTH} {HEIGHT} "
            f"{ATTR_OFF} {ATTR2_OFF} {mbits} {samples} "
            f"{1 if deriv else 0} 0 0 V {a3} {a4}\n"
        )
        script_lines.append(raster)
        script_lines.append(f"D 0x{prim_ca:x} 4 {args.out}/{tag}_tris.bin")
        script_lines.append(
            f"D 0x{tri_base:x} {len(model.triangles) * 256} "
            f"{args.out}/{tag}_records.bin")
        script_lines.append(
            f"D 0x{tv_base:x} {3 * 32} {args.out}/{tag}_tv.bin")
        script_lines.append(f"D 0x{ca:x} 4 {args.out}/{tag}_count.bin")
        max_bytes = max(1, len(res.fragments)) * stride
        script_lines.append(
            f"D 0x{fb:x} {max_bytes} {args.out}/{tag}_frags.bin")
        expectations.append((tag, nblocks, samples, deriv, res, stride,
                             model))
    script_lines.append("L 0x8000 1 1 0x800 0")
    proc = run_sim(sim, bytes(image), "\n".join(script_lines) + "\n",
                   args.out, "vary4_raw", args.max_cycles)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"simulator exited {proc.returncode}")

    total_bytes = 0
    for (tag, nblocks, samples, deriv, res, stride, model) in expectations:
        tri_count = struct.unpack(
            "<I", open(os.path.join(args.out, f"{tag}_tris.bin"),
                       "rb").read(4))[0]
        check(f"{tag} triangle count", tri_count == len(model.triangles),
              f"rtl {tri_count} == model {len(model.triangles)}")
        got_tri = open(os.path.join(args.out, f"{tag}_records.bin"),
                       "rb").read()
        want_tri = b"".join(tri_bytes_256(model, t)
                            for t in range(len(model.triangles)))
        check(f"{tag} 256-byte records", got_tri[:len(want_tri)] == want_tri,
              f"{len(model.triangles)} x 256-byte record(s) word-exact")
        got_tv = open(os.path.join(args.out, f"{tag}_tv.bin"), "rb").read()
        check(f"{tag} transformed vertices",
              got_tv == tv_bytes(model, 3), "3 x 32-byte record(s) exact")
        count = struct.unpack(
            "<I", open(os.path.join(args.out, f"{tag}_count.bin"),
                       "rb").read(4))[0]
        check(f"{tag} fragment count", count == len(res.fragments),
              f"rtl {count} == model {len(res.fragments)}")
        want = b"".join(record_bytes(f, samples, deriv)
                        for f in res.fragments)
        got_full = open(os.path.join(args.out, f"{tag}_frags.bin"),
                        "rb").read()
        got = got_full[:len(want)]
        if got != want:
            first = next((j for j, (a, b) in enumerate(zip(got, want))
                          if a != b), min(len(got), len(want)))
            raise SystemExit(
                f"FAIL {tag} records: first byte mismatch at {first}: "
                f"got 0x{got[first] if first < len(got) else 0:02x} "
                f"want 0x{want[first] if first < len(want) else 0:02x}")
        print(f"ok   {tag} records: {len(want)} bytes byte-exact "
              f"({len(res.fragments)} x {stride} B, {nblocks} blocks, "
              f"{samples}x{' +deriv' if deriv else ''})")
        total_bytes += len(want)
    print(f"vary4_raw: {total_bytes} fragment record bytes byte-exact")

    def expect_fault(name: str, raster: str) -> None:
        bad_image = bytearray(image)
        script = raster + "\nL 0x8000 1 1 0x800 0\n"
        proc_bad = run_sim(sim, bytes(bad_image), script, args.out, name,
                           args.max_cycles)
        check(name, proc_bad.returncode != 0 and "FAULT" in proc_bad.stderr,
              "fault reported, no silent fallback")

    base = (f"R 0x0 1 0x{FRAG_BASE:x} 0x{COUNT_BASE:x} "
            f"{WIDTH} {HEIGHT} 0 0 {WIDTH} {HEIGHT}")
    # attr bits, interp2 bit, mode, samples, deriv, shading, shaded, V i3 i4
    expect_fault("neg_interp3_no_interp2",
                 base + " 1 0 0 1 0 0 0 V 1 0")
    expect_fault("neg_interp4_no_interp3",
                 base + " 1 1 0 1 0 0 0 V 0 1")
    expect_fault("neg_centroid2_no_block",
                 base + " 1 1 64 4 0 0 0 V 0 0")
    expect_fault("neg_centroid3_no_block",
                 base + " 1 1 128 4 0 0 0 V 1 0")
    expect_fault("neg_nopersp2_no_block",
                 base + " 1 1 16 1 0 0 0 V 0 0")

    print("vary4_raw: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
