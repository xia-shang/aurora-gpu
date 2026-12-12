#!/usr/bin/env python3
"""Validate compiler-emitted AISA divergence structure with the reference
static checker (`sw.aurora_asm.assembler.validate_divergence`).

The C++ LLVM tests check the same invariants directly; this test additionally
feeds the actual `spirv2aisa` binary output to the source-of-truth Python
assembler so the two encodings/checkers cannot drift.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys


def fail(message: str) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("spirv2aisa")
    ap.add_argument("shader_dir")
    ap.add_argument("work_dir")
    args = ap.parse_args()

    repo = pathlib.Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo / "sw"))
    from aurora_asm import assembler  # noqa: E402

    cli = pathlib.Path(args.spirv2aisa)
    shaders = pathlib.Path(args.shader_dir)
    work = pathlib.Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    cases = [
        "vecadd",
        "divergent_nested",
        "divergent_loop",
        "divergent_phi",
        "guard_loop_restructured",
    ]
    for name in cases:
        out = work / f"{name}.structure.bin"
        r = subprocess.run(
            [str(cli), str(shaders / f"{name}.spv"), "-o", str(out),
             "--quiet"],
            text=True, capture_output=True)
        if r.returncode != 0:
            return fail(f"{name}: spirv2aisa failed: {r.stderr.strip()}")
        data = out.read_bytes()
        if not data or len(data) % 8 != 0:
            return fail(f"{name}: output is not a non-empty 8-byte word stream")
        words = [int.from_bytes(data[i:i + 8], "little")
                 for i in range(0, len(data), 8)]
        records = [
            assembler.InstructionRecord(
                addr=i * 8, word=word, source="", filename=f"{name}.spv",
                lineno=1)
            for i, word in enumerate(words)
        ]
        try:
            assembler.validate_divergence(records, len(words) * 8)
        except assembler.AssemblyError as exc:
            return fail(f"{name}: {exc}")

    # The conditional-guard loop must be rejected before any words are emitted.
    r = subprocess.run(
        [str(cli), str(shaders / "guard_loop.spv"), "-o",
         str(work / "guard_loop.structure.bin")],
        text=True, capture_output=True)
    if r.returncode == 0:
        return fail("guard_loop.spv was compiled despite a conditional preheader")
    if "preheader" not in r.stderr and "unconditional" not in r.stderr:
        return fail(f"guard_loop.spv diagnostic does not name the preheader "
                    f"restriction: {r.stderr.strip()}")

    print(f"divergence_structure: PASS ({len(cases)} compiled programs + "
          f"guard-loop rejection)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
