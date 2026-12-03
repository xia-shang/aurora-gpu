#!/usr/bin/env python3
"""Run the AISA v2 litmus corpus under the reference emulator.

This is the G1.4 reader for ``tests/litmus/corpus.py``.  It executes every
(test, style, scope) variant, decodes the observed outcome from the result
window, and checks it against the allowed set frozen in the corpus.

Because the reference emulator and the gem5 interpreter are sequentially
consistent today, the default ``--model sc`` additionally requires the
observed outcome to be one the SC model can produce.  ``--model weak`` is the
mode a future TSO/weak model will use: it accepts any permitted outcome and
still rejects a forbidden one.

Usage::

    PYTHONPATH=sw python3 tests/litmus/run_litmus.py
    PYTHONPATH=sw python3 tests/litmus/run_litmus.py --gem5
    PYTHONPATH=sw python3 tests/litmus/run_litmus.py --emit-programs
    PYTHONPATH=sw python3 tests/litmus/run_litmus.py --check-programs

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(HERE))

from aurora_asm import assembler, emu  # noqa: E402
import corpus  # noqa: E402

MEMORY_BYTES = 0x80000


def run_variant(variant: corpus.Variant) -> tuple[tuple[int, ...], int, int]:
    """Assemble and run one variant; return (outcome, steps, lane steps)."""
    program = assembler.assemble(variant.source,
                                 filename=f"<litmus:{variant.name}>")
    memory = bytearray(MEMORY_BYTES)
    result = emu.run(program, grid=(1, 1, 1), block=corpus.LITMUS_BLOCK,
                     memory=memory, max_steps=100000, load_image=True)
    if not result.ok:
        raise RuntimeError(f"{variant.name}: emulator fault: {result.fault}")
    return (corpus.read_outcome(memory, variant.test),
            result.instructions, result.lane_instructions)


def check_programs() -> list[str]:
    """Verify the checked-in arch-gate programs match the corpus templates."""
    errors: list[str] = []
    for variant in corpus.GATE_VARIANTS:
        path = corpus.program_path(variant)
        if not path.exists():
            errors.append(f"missing checked-in program {path}")
            continue
        expected = variant.source
        actual = path.read_text()
        if actual != expected:
            errors.append(f"{path} is stale; re-run --emit-programs")
    return errors


def emit_programs() -> None:
    corpus.PROGRAM_DIR.mkdir(parents=True, exist_ok=True)
    for variant in corpus.GATE_VARIANTS:
        path = corpus.program_path(variant)
        path.write_text(variant.source)
        print(f"wrote {path.relative_to(ROOT)}")


def self_check() -> list[str]:
    """Corpus invariants: weak outcomes are permitted only when relaxed."""
    errors: list[str] = []
    for test in corpus.TESTS:
        if test.sc_outcomes & test.weak_outcomes:
            errors.append(f"{test.name}: weak and SC outcome sets overlap")
        if not test.weak_outcomes:
            errors.append(f"{test.name}: no weak witness outcome")
        for weak in test.weak_outcomes:
            variant = corpus.Variant(test, "GPU", "acqrel")
            if corpus.check_outcome(variant, weak) is None:
                errors.append(f"{test.name}: acqrel accepts weak outcome {weak}")
            relaxed = corpus.Variant(test, "GPU", "relaxed")
            if corpus.check_outcome(relaxed, weak) is None:
                errors.append(f"{test.name}: relaxed rejects weak outcome {weak}")
    return errors


def run_gem5_gate() -> int:
    """Run the mandatory gem5 L0 gate; it executes the checked-in litmus
    vectors and compares every result word against the SC reference image."""
    env = dict(os.environ)
    shared = Path("/home/aq/ws/gpu")
    gem5_opt = env.get("GEM5_OPT") or str(
        shared / "thirdparty/gem5/build/RISCV/gem5.opt")
    riscv = env.get("RISCV") or str(shared / ".tools/riscv/usr/bin")
    env.setdefault("GEM5_OPT", gem5_opt)
    env.setdefault("RISCV", riscv)
    env.setdefault("OUTDIR", str(ROOT / "build/gem5"))
    command = [str(ROOT / "thirdparty/aurora-gem5/tests/run_arch_gate.sh"),
               "--strict"]
    print("== gem5 L0 gate:", " ".join(command))
    return subprocess.call(command, cwd=ROOT, env=env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("sc", "weak"), default="sc",
                        help="sc (default) requires an SC-only outcome; weak "
                             "accepts any permitted outcome")
    parser.add_argument("--styles", default=",".join(corpus.STYLES),
                        help="comma-separated relaxed,acqrel,fence")
    parser.add_argument("--scopes", default=",".join(corpus.SCOPES),
                        help="comma-separated CTA,GPU,SYS")
    parser.add_argument("--emit-programs", action="store_true",
                        help="write the arch-gate litmus programs")
    parser.add_argument("--check-programs", action="store_true",
                        help="verify the arch-gate programs match the corpus")
    parser.add_argument("--gem5", action="store_true",
                        help="run the gem5 L0 arch gate after the emulator run")
    parser.add_argument("--json", default="",
                        help="write a JSON result table to this path")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    if args.emit_programs:
        emit_programs()
        return 0

    errors = self_check()
    if args.check_programs:
        errors += check_programs()
    styles = tuple(s for s in args.styles.split(",") if s)
    scopes = tuple(s for s in args.scopes.split(",") if s)
    variants = corpus.variants(styles, scopes)
    rows: list[dict[str, object]] = []

    print(f"litmus model={args.model} variants={len(variants)}")
    for variant in variants:
        try:
            outcome, steps, lane_steps = run_variant(variant)
        except Exception as exc:  # noqa: BLE001 - report, do not abort the run
            rows.append({"name": variant.name, "ok": False,
                         "error": str(exc)})
            print(f"FAIL {variant.name}: {exc}")
            continue
        reason = corpus.check_outcome(variant, outcome, model=args.model)
        ok = reason is None
        weak = outcome in variant.test.weak_outcomes
        rows.append({
            "name": variant.name,
            "test": variant.test.name,
            "style": variant.style,
            "scope": variant.scope,
            "outcome": list(outcome),
            "ok": ok,
            "weak_outcome": weak,
            "permitted": [list(o) for o in sorted(variant.allowed)],
            "forbidden": [list(o) for o in sorted(variant.forbidden)],
            "steps": steps,
            "lane_steps": lane_steps,
            "error": reason,
        })
        marker = "PASS" if ok else "FAIL"
        note = " weak-outcome" if weak else ""
        print(f"{marker} {variant.name:24s} outcome={outcome} "
              f"permitted={sorted(variant.allowed)}{note}")
        if args.verbose:
            print(f"     source: {variant.source.splitlines()[2].strip()}")
        if not ok:
            print(f"     {reason}")

    failed = [row for row in rows if not row["ok"]]
    if errors:
        for error in errors:
            print(f"FAIL corpus: {error}")
    if failed or errors:
        print(f"FAIL: {len(failed)} variant(s) and {len(errors)} corpus "
              f"error(s)")
        return 1

    weak_seen = sum(1 for row in rows if row.get("weak_outcome"))
    print(f"PASS: {len(rows)} litmus variants, only permitted outcomes "
          f"({weak_seen} weak-only outcome(s) observed)")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({
            "model": args.model,
            "variants": rows,
        }, indent=2) + "\n")
        print(f"wrote {args.json}")

    if args.gem5:
        return run_gem5_gate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
