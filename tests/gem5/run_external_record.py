#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Explicit deferred external-integration record for gem5 (V3, batch 15 E3).

The offline v1-v6 timing models and the bounded event-queue/coherence model
live in ``thirdparty/aurora-gem5/tests``.  They are not wired into gem5's
C++/Python event queue, classic/Ruby cache hierarchy or a built gem5 binary in
this environment.  This tool records that boundary honestly and exits 77
(SKIP): it makes no integrated timing, calibration-generalization or full
system claim.  It never fabricates a gem5 run or a conformance result.

Typical use::

    python3 tests/gem5/run_external_record.py \
        --out build/gem5/gem5_external_record.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = "aurora-gem5-external-record/1"
DEFAULT_OUT = "build/gem5/gem5_external_record.json"
DEFAULT_ROOT = Path(__file__).resolve().parents[2]

OFFLINE_ARTIFACTS = {
    "timing_v6": "thirdparty/aurora-gem5/tests/timing_v6.py",
    "test_timing_v6": "tests/test_timing_v6.py",
    "timing_baseline_v5_coh":
        "thirdparty/aurora-gem5/tests/timing_baseline_v5_coh.json",
}

REMAINING_SCOPE = [
    "wire the offline event-queue/coherence model into gem5's C++/Python "
    "event queue and classic/Ruby cache hierarchy instead of synthetic "
    "recorded fixtures",
    "build gem5 with the pinned Aurora overlay and firmware at the release "
    "revision, then run full-system smoke and the architecture gate",
    "record integrated calibration and held-out error bounds from fresh RTL, "
    "including model-vN-to-RTL-revision provenance and generalization limits",
    "model DRAM protocol/refresh/bank parallelism, sector-fill/ECC/"
    "compression/cache-policy interactions, MSHR/coherence races, two-stage "
    "MMU timing and multi-CU/scanout engine timing in the integrated event "
    "queue",
    "capture and replay real gem5/RTL workload traces rather than structural "
    "fixtures; no CTS, FPGA/board, performance or conformance claim follows "
    "from this deferred record",
]

PREREQUISITES = [
    "thirdparty/gem5 submodule checked out at the pinned gitlink",
    "gem5.opt built from that checkout with thirdparty/aurora-gem5 synced",
    "integrated event-queue/coherence implementation and recorded run logs",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def detect(root: Path, gem5_opt: str | None = None) -> dict:
    src = root / "thirdparty" / "gem5"
    submodule_checked_out = (src / "SConstruct").is_file() or (
        src / "src").is_dir()
    candidates: list[Path] = []
    if gem5_opt:
        candidates.append(Path(gem5_opt).expanduser())
    candidates.append(src / "build" / "RISCV" / "gem5.opt")
    opt = next((p for p in candidates if p.is_file()), None)
    overlay = root / "thirdparty" / "aurora-gem5" / "tests" / "run_arch_gate.sh"
    return {
        "submodule_dir": _rel(root, src),
        "submodule_checked_out": submodule_checked_out,
        "gem5_opt": {
            "path": _rel(root, opt) if opt else None,
            "present": opt is not None,
            "size_bytes": opt.stat().st_size if opt else None,
        },
        "overlay_arch_gate_present": overlay.is_file(),
    }


def build_record(root: Path, gem5_opt: str | None = None) -> dict:
    offline = {}
    for key, rel in OFFLINE_ARTIFACTS.items():
        path = root / rel
        offline[key] = {
            "path": rel,
            "present": path.is_file(),
            "sha256": _sha256(path) if path.is_file() else None,
        }
    return {
        "schema": SCHEMA,
        "status": "deferred-external",
        "scope": "full gem5/event-queue external integration status record; "
                 "not an integrated gem5 timing or conformance result",
        "conformance_claim": False,
        "evidence_provided": False,
        "external_blocker": (
            "full gem5 event-queue/cache integration is not wired or built; "
            "the offline v6 event-queue/coherence model is bounded and "
            "synthetic/recorded-fixture evidence only"),
        "detection": detect(root, gem5_opt),
        "offline_model": offline,
        "prerequisites": list(PREREQUISITES),
        "remaining_scope": list(REMAINING_SCOPE),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="output JSON record (empty string disables writing)")
    ap.add_argument("--gem5-opt", default=None,
                    help="optional external gem5.opt path for detection only")
    ap.add_argument("--root", default=str(DEFAULT_ROOT),
                    help="repository root for artifact/detection paths")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    record = build_record(root, args.gem5_opt)
    out = (root / args.out).resolve() if args.out else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
    det = record["detection"]
    print("GEM5 EXTERNAL RECORD: SKIP deferred-external "
          f"conformance_claim=false evidence_provided=false "
          f"submodule_checked_out={str(det['submodule_checked_out']).lower()} "
          f"gem5_opt={str(det['gem5_opt']['present']).lower()} "
          f"remaining_scope={len(record['remaining_scope'])}"
          + (f" out={out}" if out else ""))
    return 77


if __name__ == "__main__":
    sys.exit(main())
