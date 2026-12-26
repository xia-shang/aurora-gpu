#!/usr/bin/env python3
"""Python compiler test for VK_KHR_relaxed_block_layout gating and rules.

Runs the spirv2aisa CLI on the shader suite's relaxed-layout and
scalar-layout SPIR-V modules, checks the default loud rejection, the
--relaxed-block-layout acceptance, the improper-straddle rejection after
patching a vector offset, and scalarBlockLayout precedence.

Usage: test_relaxed_layout.py <spirv2aisa> <spv_dir> <out_dir>
Exit: 0 pass, 1 failure.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys


def run(tool: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([tool] + args, capture_output=True, text=True,
                          timeout=120)


def patch_member_offset(blob: bytes, old: int, new: int) -> bytes:
    words = list(struct.unpack("<%dI" % (len(blob) // 4), blob))
    i = 5
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc == 0:
            raise ValueError("malformed SPIR-V word count")
        if op == 72 and wc >= 5 and words[i + 3] == 35 and words[i + 4] == old:
            words[i + 4] = new
            return struct.pack("<%dI" % len(words), *words)
        i += wc
    raise ValueError("no matching OpMemberDecorate Offset found")


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    tool, spv_dir, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    relaxed = os.path.join(spv_dir, "relaxed_layout.spv")
    scalar = os.path.join(spv_dir, "scalar_layout.spv")
    for p in (relaxed, scalar):
        if not os.path.exists(p):
            print(f"FAIL: missing shader {p}", file=sys.stderr)
            return 1

    failures: list[str] = []

    def expect(name: str, proc: subprocess.CompletedProcess[str],
               want_rc: int, needles: tuple[str, ...] = ()) -> None:
        text = proc.stdout + proc.stderr
        if proc.returncode != want_rc:
            failures.append(f"{name}: rc {proc.returncode}, want {want_rc}: "
                            f"{text.strip()}")
            return
        for needle in needles:
            if needle not in text:
                failures.append(f"{name}: missing diagnostic/needle "
                                f"{needle!r}: {text.strip()}")
        print(f"info: {name}: rc={proc.returncode}")

    common = ["--quiet", "-o", os.path.join(out_dir, "out.aisa")]
    proc = run(tool, [relaxed] + common)
    expect("relaxed default rejection", proc, 2,
           ("Offset 4", "relaxedBlockLayout"))
    proc = run(tool, [relaxed] + common + ["--relaxed-block-layout"])
    expect("relaxed accepted with extension", proc, 0)
    if proc.returncode == 0:
        size = os.path.getsize(os.path.join(out_dir, "out.aisa"))
        if size == 0 or size % 8 != 0:
            failures.append(f"relaxed output size invalid: {size}")
        else:
            print(f"info: relaxed AISA words: {size // 8}")
    proc = run(tool, [relaxed] + common +
               ["--uniform-buffer-standard-layout"])
    expect("relaxed rejected with only UBSL", proc, 2,
           ("relaxedBlockLayout",))
    proc = run(tool, [relaxed] + common +
               ["--relaxed-block-layout", "--scalar-block-layout"])
    expect("relaxed accepted with scalar precedence", proc, 0)
    proc = run(tool, [scalar] + common + ["--relaxed-block-layout"])
    expect("scalar layout rejected by relaxed-only rules", proc, 2,
           ("improperly straddle", "relaxed layout rules"))
    proc = run(tool, [scalar] + common +
               ["--relaxed-block-layout", "--scalar-block-layout"])
    expect("scalar layout accepted with scalar feature", proc, 0)

    with open(relaxed, "rb") as f:
        blob = f.read()
    patched = os.path.join(out_dir, "relaxed_bad_offset.spv")
    try:
        bad = patch_member_offset(blob, 4, 8)
    except ValueError as exc:
        failures.append(f"SPIR-V patch failed: {exc}")
    else:
        with open(patched, "wb") as f:
            f.write(bad)
        proc = run(tool, [patched] + common + ["--relaxed-block-layout"])
        expect("improperly straddling vector rejected", proc, 2,
               ("improperly straddle",))

    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("test_relaxed_layout: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
