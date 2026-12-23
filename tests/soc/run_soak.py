#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic bounded SoC board/fault/soak-proxy matrix orchestrator.

This is a host-side orchestration and evidence-aggregation script only.  It
runs the full-system Verilator ``AuroraSoC`` matrix row runner repeatedly for a
bounded number of deterministic iterations under an overall wall-time budget,
requires byte-identical per-row evidence/cycles across iterations, and records
a canonical evidence digest.  It is not a substitute for a 24 h hardware/board
soak, arbitrary hardware fault injection, FPGA or CTS run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "soc"))

import run_matrix as matrix  # noqa: E402

DEFAULT_JSON = "build/soc/board_soak.json"
DEFAULT_LOG_DIR = "build/soc/board_soak_logs"
DEFAULT_ITERATIONS = 2
DEFAULT_MAX_WALL_SECONDS = 1800.0
DEFAULT_ROW_TIMEOUT = 600.0
MAX_ITERATIONS = 64


class SoakError(RuntimeError):
    """Raised when bounded soak evidence is invalid or non-deterministic."""


def evidence_digest(summaries: list[dict]) -> str:
    """Canonical SHA-256 over the ordered per-iteration row evidence."""
    blob = json.dumps(summaries, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def validate_iteration(summary: dict, selected: list[str]) -> None:
    if not isinstance(summary, dict):
        raise SoakError("iteration summary is not an object")
    if summary.get("failures") != 0:
        raise SoakError(f"iteration summary reports failures={summary.get('failures')!r}")
    rows = summary.get("rows")
    if not isinstance(rows, list):
        raise SoakError("iteration summary has no rows list")
    names = [row.get("row") for row in rows if isinstance(row, dict)]
    if names != selected:
        raise SoakError(f"iteration row order/set mismatch: {names} != {selected}")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("cycles"), int):
            raise SoakError("iteration row missing positive cycle evidence")
        if row["cycles"] <= 0 or row.get("words_checked", 0) <= 0:
            raise SoakError(f"iteration row has invalid evidence: {row!r}")


def validate_soak(
    summaries: list[dict], selected: list[str], iterations: int
) -> dict:
    if iterations < 1 or iterations > MAX_ITERATIONS:
        raise SoakError(f"iterations must be in 1..{MAX_ITERATIONS}")
    if len(summaries) != iterations:
        raise SoakError(f"expected {iterations} iterations, got {len(summaries)}")
    digests: list[str] = []
    total_cycles = 0
    total_words = 0
    for idx, summary in enumerate(summaries):
        validate_iteration(summary, selected)
        rows = summary["rows"]
        blob = json.dumps(rows, sort_keys=True, separators=(",", ":"))
        digests.append(hashlib.sha256(blob.encode("utf-8")).hexdigest())
        total_cycles += sum(int(row["cycles"]) for row in rows)
        total_words += sum(int(row["words_checked"]) for row in rows)
    deterministic = len(set(digests)) == 1
    if not deterministic:
        raise SoakError("iteration evidence/cycle digests differ (non-deterministic)")
    return {
        "deterministic": True,
        "iterations": iterations,
        "rows": selected,
        "per_iteration_sha256": digests,
        "evidence_sha256": evidence_digest(summaries),
        "total_runs": iterations * len(selected),
        "total_cycles": total_cycles,
        "total_words": total_words,
        "all_ok": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", default=matrix.DEFAULT_SIM)
    ap.add_argument("--firmware-dir", default=matrix.DEFAULT_FW_DIR)
    ap.add_argument("--mcu-fw", default=matrix.DEFAULT_MCU_FW)
    ap.add_argument("--rows", default="all",
                    help="comma-separated matrix rows or 'all' (default)")
    ap.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    ap.add_argument("--max-wall-seconds", type=float,
                    default=DEFAULT_MAX_WALL_SECONDS)
    ap.add_argument("--row-timeout", type=float, default=DEFAULT_ROW_TIMEOUT)
    ap.add_argument("--out", default=DEFAULT_JSON,
                    help="soak JSON output (empty disables writing)")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    ap.add_argument("--sim-only-check", action="store_true",
                    help="validate configuration/rows without running")
    args = ap.parse_args(argv)

    if args.iterations < 1 or args.iterations > MAX_ITERATIONS:
        print(f"SOAK FAIL iterations must be in 1..{MAX_ITERATIONS}", file=sys.stderr)
        return 2
    if args.max_wall_seconds <= 0 or args.row_timeout <= 0:
        print("SOAK FAIL wall/timeout budgets must be positive", file=sys.stderr)
        return 2
    if args.rows == "all":
        selected = [row.name for row in matrix.ROWS]
    else:
        wanted = [r.strip() for r in args.rows.split(",") if r.strip()]
        unknown = [r for r in wanted if r not in matrix.ROW_BY_NAME]
        if not wanted or unknown:
            print(f"SOAK FAIL unknown/empty rows: {', '.join(unknown) or '<empty>'}",
                  file=sys.stderr)
            return 2
        selected = wanted
    sim = (ROOT / args.sim).resolve()
    fw_dir = (ROOT / args.firmware_dir).resolve()
    mcu_fw = (ROOT / args.mcu_fw).resolve()
    if args.sim_only_check:
        print(f"SOAK PLAN rows={len(selected)} iterations={args.iterations} "
              f"runs={len(selected) * args.iterations} "
              f"max_wall_seconds={args.max_wall_seconds:g} "
              f"row_timeout={args.row_timeout:g}")
        return 0
    if not sim.is_file():
        print(f"SOAK FAIL simulator not found: {sim}", file=sys.stderr)
        return 1
    for name in selected:
        fw = fw_dir / matrix.ROW_BY_NAME[name].firmware
        if not fw.is_file():
            print(f"SOAK FAIL firmware not found: {fw}", file=sys.stderr)
            return 1
        if name in ("boot-mcu", "fault-mcu", "fault-iommu") and not mcu_fw.is_file():
            print(f"SOAK FAIL MCU firmware not found: {mcu_fw}", file=sys.stderr)
            return 1

    out = (ROOT / args.out).resolve() if args.out else None
    log_dir = (ROOT / args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    summaries: list[dict] = []
    for idx in range(args.iterations):
        remaining = args.max_wall_seconds - (time.monotonic() - started)
        if remaining <= 0:
            print(f"SOAK FAIL wall budget {args.max_wall_seconds}s exceeded",
                  file=sys.stderr)
            return 1
        iter_json = log_dir / f"iteration-{idx}.json"
        cmd = [
            sys.executable, str(ROOT / "tests" / "soc" / "run_matrix.py"),
            "--sim", str(sim),
            "--firmware-dir", str(fw_dir),
            "--mcu-fw", str(mcu_fw),
            "--only", ",".join(selected),
            "--json", str(iter_json),
            "--log-dir", str(log_dir / f"iteration-{idx}"),
            "--timeout", str(min(args.row_timeout, remaining)),
        ]
        try:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,
                                  timeout=remaining)
        except subprocess.TimeoutExpired:
            print(f"SOAK FAIL wall budget {args.max_wall_seconds}s exceeded "
                  f"during iteration {idx}", file=sys.stderr)
            return 1
        if proc.returncode != 0:
            print(f"SOAK FAIL iteration {idx} matrix exit={proc.returncode}",
                  file=sys.stderr)
            print(proc.stdout[-3000:], file=sys.stderr)
            return 1
        try:
            summary = json.loads(iter_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"SOAK FAIL cannot read iteration summary: {exc}", file=sys.stderr)
            return 1
        summaries.append(summary)
        print(f"soak: iteration {idx + 1}/{args.iterations} rows={len(selected)} OK")

    try:
        report = validate_soak(summaries, selected, args.iterations)
    except SoakError as exc:
        print(f"SOAK FAIL {exc}", file=sys.stderr)
        return 1
    wall = round(time.monotonic() - started, 3)
    if wall > args.max_wall_seconds:
        print(f"SOAK FAIL wall budget {args.max_wall_seconds}s exceeded "
              f"({wall}s)", file=sys.stderr)
        return 1
    document = {
        "schema": "aurora-soc-board-soak/1",
        "scope": "bounded full-system Verilator board/fault/soak-proxy matrix; "
                 "not a 24 h hardware/board soak, CTS or FPGA evidence",
        "iterations": args.iterations,
        "rows": selected,
        "total_runs": report["total_runs"],
        "total_cycles": report["total_cycles"],
        "total_words": report["total_words"],
        "per_iteration_sha256": report["per_iteration_sha256"],
        "evidence_sha256": report["evidence_sha256"],
        "deterministic": report["deterministic"],
        "all_ok": report["all_ok"],
        "budgets": {
            "max_wall_seconds": args.max_wall_seconds,
            "row_timeout_seconds": args.row_timeout,
        },
        "wall_seconds": wall,
    }
    if out is not None:
        out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
    print(f"SOAK PASS rows={len(selected)} iterations={args.iterations} "
          f"runs={report['total_runs']} total_cycles={report['total_cycles']} "
          f"digest={report['evidence_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
