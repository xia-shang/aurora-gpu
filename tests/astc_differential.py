#!/usr/bin/env python3
"""Python/C++ exact ASTC decoder differential (G6.6r.3).

Builds a tiny driver around ``sw/vulkan/src/backend/astc_decode.h`` and
compares its accept/reject result and RGBA8 bytes with ``astc.py`` over a
deterministic corpus:

* all shared directed blocks from ``tests/astc_test_blocks.h`` (edge/fault
  matrix, including the G6.6r.3 four-partition forms);
* the fixed 256-block corpus in ``tests/astc_random_blocks.h`` shared with
  the standalone TMU bench's C++-model-vs-Scala-RTL random sweep;
* structured four-partition blocks over the supported footprints, partition
  indices, shared/class-M CEM selectors and opt-in HDR profile;
* uniformly random 128-bit blocks across descriptor formats 16..59.

The same fixed corpus is consumed verbatim by ``tests/tmu/tmu_tb.cpp`` for
the C++-vs-Scala comparison; this script checks Python vs C++ (and therefore
the transitive Python-vs-RTL contract).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))

from aurora_asm import astc  # noqa: E402

CPP_SOURCE = r"""
#include "astc_decode.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
int main() {
  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    unsigned fmt = 0, x = 0, y = 0, hdr = 0, volume = 0, f16 = 0;
    char hex[128] = {0};
    if (std::sscanf(line.c_str(), "%u %u %u %u %u %u %64s", &fmt, &x, &y,
                    &hdr, &volume, &f16, hex) != 7)
      continue;
    unsigned char blk[16];
    bool hex_ok = std::strlen(hex) == 32;
    for (int i = 0; hex_ok && i < 16; ++i) {
      unsigned v = 0;
      if (std::sscanf(hex + 2 * i, "%2x", &v) != 1) { hex_ok = false; break; }
      blk[i] = static_cast<unsigned char>(v);
    }
    if (f16) {
      aurora::tex::AstcF16 c{};
      if (!hex_ok ||
          !aurora::tex::decode_astc_hdr_f16(fmt, blk, x, y, &c,
                                             volume != 0)) {
        std::printf("ERR\n");
      } else {
        std::printf("F %u %u %u %u\n", c.r, c.g, c.b, c.a);
      }
      continue;
    }
    aurora::tex::Rgba8 c{};
    if (!hex_ok ||
        !aurora::tex::decode_astc(fmt, blk, x, y, &c, hdr != 0,
                                  volume != 0)) {
      std::printf("ERR\n");
    } else {
      std::printf("%u %u %u %u\n", c.r, c.g, c.b, c.a);
    }
  }
  return 0;
}
"""


class XorShift32:
    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF or 1

    def next(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.state = x & 0xFFFFFFFF
        return self.state

    def bytes16(self) -> bytes:
        return b"".join(self.next().to_bytes(4, "little") for _ in range(4))


def parse_directed():
    text = (ROOT / "tests/astc_test_blocks.h").read_text(encoding="utf-8")
    pat = re.compile(
        r'\{"([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*"([0-9a-f]+)",'
        r'\s*(true|false)\}')
    out = []
    for m in pat.finditer(text):
        name, fmt, bw, bh, hx, neg = m.groups()
        out.append((name, int(fmt), int(bw), int(bh), bytes.fromhex(hx),
                    neg == "true"))
    return out


def parse_random():
    text = (ROOT / "tests/astc_random_blocks.h").read_text(encoding="utf-8")
    pat = re.compile(r'\{(\d+),\s*(\d+),\s*"([0-9a-f]+)"\}')
    return [(int(fmt), int(hdr), bytes.fromhex(hx))
            for fmt, hdr, hx in pat.findall(text)]


def make_cases(n_random: int, n_structured: int, n_volume: int = 1024):
    cases = []  # (fmt, x, y, hdr, volume, block)
    # Directed header matrix: every texel coordinate class plus negatives.
    directed = parse_directed()
    for _name, fmt, bw, bh, blk, neg in directed:
        hdr = _name.startswith("hdr_")
        if neg:
            cases.append((fmt, 0, 0, False, False, blk))
        else:
            for y in range(bh):
                for x in range(bw):
                    cases.append((fmt, x, y, hdr, False, blk))

    # Fixed random corpus shared verbatim with the RTL TMU random sweep.
    random_corpus = parse_random()
    for fmt, hdr, blk in random_corpus:
        bw, bh = astc.block_dims(fmt)
        for x, y in ((0, 0), (bw - 1, 0), (0, bh - 1),
                     (bw - 1, bh - 1), (bw // 2, bh // 2)):
            cases.append((fmt, x, y, hdr != 0, False, blk))

    rng = XorShift32(0x9E3779B9)
    # Structured four-partition blocks: fixed valid block-mode headers but
    # randomized selector/class-M/CEM payload, weights and endpoints.
    footprints = [16, 17, 22, 23, 30, 31, 42, 43, 44, 45, 48, 49, 54, 55,
                  58, 59]
    for _ in range(n_structured):
        fmt = footprints[rng.next() % len(footprints)]
        hdr = (fmt & 1) == 0 and (rng.next() & 1) != 0
        mode = 0x43 if (rng.next() & 1) == 0 else 0x53
        selector = rng.next() & 3
        payload = bytearray(rng.bytes16())
        b = int.from_bytes(payload, "little")
        # Clear header bits 0..28 and install a four-partition block mode,
        # random partition index and selector.  Weight/endpoint payload bits
        # remain random so every BISE/endpoint path is exercised.
        b &= ~((1 << 29) - 1)
        b |= mode | (3 << 11)
        b |= (rng.next() & 0x3FF) << 13
        b |= selector << 23
        if selector == 0:
            cem_choices = [0, 1, 4, 5, 6]
            if hdr:
                cem_choices += [2, 3, 7]
            cem = cem_choices[rng.next() % len(cem_choices)]
            b |= cem << 25
        else:
            # Per-partition class bits in 25..28 and M bits below the weight
            # stream stay random from the payload (extra 8 bits for 4 parts).
            b |= rng.next() & (0xF << 25)
        cases.append((fmt, rng.next() % 12, rng.next() % 12, hdr, False,
                      b.to_bytes(16, "little")))

    # Uniform random 128-bit blocks across formats 16..59 and HDR profile.
    for _ in range(n_random):
        fmt = 16 + (rng.next() % 44)
        hdr = (fmt & 1) == 0 and (rng.next() & 1) != 0
        if hdr and (fmt & 1):
            hdr = False
        x = rng.next() % 12
        y = rng.next() % 12
        cases.append((fmt, x, y, hdr, False, rng.bytes16()))

    # Bounded compressed-volume slice contract (G6.6r.4): directed standard
    # and out-of-subset footprints, fixed random corpus, plus a deterministic
    # random standard-footprint sweep.  volume=True exercises rejection of
    # non-standard footprints/HDR/dual-plane blocks and the accepted standard
    # 2D footprints (16..43).
    for _name, fmt, bw, bh, blk, neg in directed:
        hdr = _name.startswith("hdr_")
        cases.append((fmt, 0, 0, hdr, True, blk))
        if not neg and bw > 1 and bh > 1:
            cases.append((fmt, bw - 1, bh - 1, hdr, True, blk))
    for fmt, hdr, blk in random_corpus:
        if 16 <= fmt <= 43 and not hdr:
            bw, bh = astc.block_dims(fmt)
            cases.append((fmt, 0, 0, False, True, blk))
            cases.append((fmt, bw - 1, bh - 1, False, True, blk))
    vrng = XorShift32(0x51A7C0DE)
    for _ in range(n_volume):
        fmt = 16 + (vrng.next() % 28)
        bw, bh = astc.block_dims(fmt)
        x = vrng.next() % bw
        y = vrng.next() % bh
        cases.append((fmt, x, y, False, True, vrng.bytes16()))
    # G6.9g ASTC HDR RGBA16F additive 2D (64..77) and 2D-slice volume
    # (78..91) cases: HDR/LDR/void directed blocks plus seeded random blocks.
    hdr_blks = [
        bytes.fromhex("5340c0341ed3cf4d847d601a8fe9e726"),
        bytes.fromhex("536048fd9e179b7d3c31a47ecf8bcd3e"),
        bytes.fromhex("53e03e9af9ad02fb5e381fcdfc56817d"),
        bytes.fromhex("53c03f9af9ad02fb5e381fcdfc56817d"),
        bytes.fromhex("53e03f9af9ed02fb56281fcdfc56817d"),
        bytes.fromhex("fcffffffffffffff003c003800340000"),
        bytes.fromhex("5300cd2950f479900100a86e5433ca19"),
        bytes.fromhex("435800404191f1c86efc1f0000000000"),
    ]
    frng = XorShift32(0xA57CF16)
    for base in (64, 78):
        volume = base == 78
        for off in range(14):
            fmt = base + off
            bw, bh = astc.block_dims(fmt)
            for hx in hdr_blks:
                cases.append((fmt, 0, 0, False, volume, hx))
                cases.append((fmt, bw - 1, bh - 1, False, volume, hx))
            for _ in range(16):
                cases.append((fmt, frng.next() % bw, frng.next() % bh,
                              False, volume, frng.bytes16()))
    # Wrong volume flag combinations and out-of-subset BC6/BC7 IDs.
    for fmt in (64, 77, 16, 43, 92, 93, 94, 95):
        cases.append((fmt, 0, 0, False, True, bytes.fromhex(
            "5340c0341ed3cf4d847d601a8fe9e726")))
    for fmt in (78, 91, 92, 93, 94, 95):
        cases.append((fmt, 0, 0, False, False, bytes.fromhex(
            "5340c0341ed3cf4d847d601a8fe9e726")))
    return cases


def build_helper(tmp: Path) -> Path:
    cpp = tmp / "astc_diff_cli.cpp"
    exe = tmp / "astc_diff_cli"
    cpp.write_text(CPP_SOURCE, encoding="utf-8")
    cxx = os.environ.get("CXX", "g++")
    subprocess.run(
        [cxx, "-O2", "-std=c++17", f"-I{ROOT / 'sw/vulkan/src/backend'}",
         str(cpp), "-o", str(exe)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return exe


def run_differential(n_random: int = 4000, n_structured: int = 512,
                     n_volume: int = 1024) -> dict:
    cases = make_cases(n_random, n_structured, n_volume)
    with tempfile.TemporaryDirectory(prefix="astc_diff_") as td:
        exe = build_helper(Path(td))
        stdin = "".join(
            f"{fmt} {x} {y} {1 if hdr else 0} {1 if volume else 0} "
            f"{1 if fmt >= 64 else 0} {blk.hex()}\n"
            for fmt, x, y, hdr, volume, blk in cases)
        proc = subprocess.run([str(exe)], input=stdin, text=True,
                              stdout=subprocess.PIPE, check=True)
    out_lines = proc.stdout.splitlines()
    if len(out_lines) != len(cases):
        raise RuntimeError(
            f"C++ helper returned {len(out_lines)} for {len(cases)} cases")
    mismatches = 0
    valid = 0
    rejected = 0
    volume_cases = 0
    volume_valid = 0
    volume_rejected = 0
    f16_cases = 0
    f16_valid = 0
    f16_rejected = 0
    for case, got in zip(cases, out_lines):
        fmt, x, y, hdr, volume, blk = case
        if volume:
            volume_cases += 1
        f16 = fmt >= 64
        if f16:
            f16_cases += 1
        try:
            if f16:
                want = astc.decode_hdr_f16(fmt, blk, x, y, volume=volume)
                want_s = "F %d %d %d %d" % want
            else:
                want = astc.decode(fmt, blk, x, y, hdr=hdr, volume=volume)
                want_s = "%d %d %d %d" % want
            valid += 1
            if volume:
                volume_valid += 1
            if f16:
                f16_valid += 1
        except (astc.AstcError, ValueError):
            want_s = "ERR"
            rejected += 1
            if volume:
                volume_rejected += 1
            if f16:
                f16_rejected += 1
        if want_s != got:
            mismatches += 1
            if mismatches <= 8:
                print(f"mismatch fmt={fmt} x={x} y={y} hdr={hdr} "
                      f"volume={volume} blk={blk.hex()} "
                      f"python={want_s} cpp={got}")
    return {"cases": len(cases), "valid": valid, "rejected": rejected,
            "volume_cases": volume_cases, "volume_valid": volume_valid,
            "volume_rejected": volume_rejected,
            "f16_cases": f16_cases, "f16_valid": f16_valid,
            "f16_rejected": f16_rejected, "mismatches": mismatches}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=4000)
    ap.add_argument("--structured", type=int, default=512)
    args = ap.parse_args()
    if shutil.which(os.environ.get("CXX", "g++")) is None:
        print("skip: no C++ compiler")
        return 77
    r = run_differential(args.random, args.structured)
    print(f"astc_differential: {r['cases']} cases, {r['valid']} valid, "
          f"{r['rejected']} rejected, {r['mismatches']} mismatches "
          f"(volume {r['volume_cases']}: {r['volume_valid']} valid / "
          f"{r['volume_rejected']} rejected; HDR F16 {r['f16_cases']}: "
          f"{r['f16_valid']} valid / {r['f16_rejected']} rejected)")
    return 0 if r["mismatches"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
