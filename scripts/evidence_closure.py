#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic G8 external-evidence closure ledger.

This tool records the bounded residual scope and external prerequisites of the
Aurora G8 verification/release matrix.  It is an offline evidence-closure
ledger only: it never runs CTS, FPGA synthesis, gem5 or a board soak and it
never upgrades an external blocker into a pass.  Missing prerequisites are
recorded as ``external-blocked`` / ``deferred-bounded-proxy`` and every
conformance/hardware/synthesis claim stays ``false``.

Usage:
  python3 scripts/evidence_closure.py
  python3 scripts/evidence_closure.py --out build/release/evidence-closure.json
  python3 scripts/evidence_closure.py --verify-report <file.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "aurora-g8-external-closure/1"

DEFAULT_CONTRACTS = {
    "smoke_vecadd_cycles": 1018,
    "smoke_saxpy_cycles": 6138,
    "smoke_shared_reduce_cycles": 3066,
    "g3_dual_mem_grid_cycles": 297,
    "g3_dual_mem_max_pending": 2,
    "l1d_cycles": 410,
    "l1i_cycles": 306,
    "l2_cycles": 1064,
}

EXTERNAL_IDS = ("deqp-vk-cts", "fpga-board-trial", "gem5-full-integration")
DEFERRED_PROXY_IDS = ("board-24h-soak",)
DEFERRED_SCOPE_IDS = (
    "flat-dram-controller",
    "arbitrary-hardware-fault-injection",
    "full-mesi-coherence-fabric",
)
ALL_IDS = EXTERNAL_IDS + DEFERRED_PROXY_IDS + DEFERRED_SCOPE_IDS
VALID_STATUSES = {
    "external-blocked",
    "available-not-run",
    "deferred-bounded-proxy",
    "deferred",
}


class ClosureError(RuntimeError):
    """Raised when the closure ledger is malformed or overclaims evidence."""


def canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"


def canonical_digest(obj: object) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _exists_under(root: Path, rel: str) -> bool:
    return (root / rel).is_file()


def _marker_ok(root: Path, rel: str, markers: tuple[str, ...]) -> bool:
    path = root / rel
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    return all(m in text for m in markers)


def _executable(value: str | None) -> bool:
    if not value:
        return False
    p = Path(value)
    if p.is_file():
        return os.access(p, os.X_OK)
    return shutil.which(value) is not None


def _item(item_id: str, dependency: str, status: str, present: bool,
          claim: bool, command: str, gap: str, docs: list[str],
          **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": item_id,
        "dependency": dependency,
        "prerequisite_present": present,
        "status": status,
        "claim": claim,
        "command": command,
        "gap": gap,
        "docs": docs,
    }
    out.update(extra)
    return out


def build_report(root: Path | None = None, env: dict[str, str] | None = None,
                 gem5_opt: Path | None = None) -> dict[str, Any]:
    root = Path(root or ROOT)
    env = dict(os.environ if env is None else env)
    if gem5_opt is None:
        gem5_opt = root / "thirdparty" / "gem5" / "build" / "RISCV" / "gem5.opt"

    cts_present = _executable(env.get("DEQP_VK_BIN"))
    fpga_present = bool(env.get("AURORA_FPGA_SYNTH") and
                        env.get("AURORA_FPGA_BOARD"))
    gem5_present = Path(gem5_opt).is_file()

    external_items = [
        _item(
            "deqp-vk-cts", "DEQP_VK_BIN",
            "available-not-run" if cts_present else "external-blocked",
            cts_present, False,
            "python3 tests/cts/run_cts.py --backend all",
            "no pinned dEQP-VK binary/validation-layer result; tracked "
            "43-case subset SKIPs (exit 77) without DEQP_VK_BIN and never "
            "makes a conformance claim",
            ["docs/06-verification.md", "docs/17-conformance.md"],
            conformance_claim=False, evidence_status="not-run",
        ),
        _item(
            "fpga-board-trial", "AURORA_FPGA_SYNTH + AURORA_FPGA_BOARD",
            "available-not-run" if fpga_present else "external-blocked",
            fpga_present, False,
            "python3 tests/fpga/run_fpga_trial.py",
            "no synthesis/place-and-route toolchain or FPGA board supplied; "
            "the harness records a portable RTL audit and explicit gap list "
            "and exits 77 without claiming synthesis, timing, power or board",
            ["docs/06-verification.md", "docs/soc.md"],
            synthesis_claim=False, board_claim=False,
        ),
        _item(
            "gem5-full-integration", "thirdparty/gem5 gem5.opt binary",
            "available-not-run" if gem5_present else "external-blocked",
            gem5_present, False,
            "python3 thirdparty/aurora-gem5/tests/timing_v6.py",
            "full gem5 C++ event-queue/cache-hierarchy integration and a "
            "fresh gem5 workload run are not executed here; only bounded "
            "offline structural/replay models over recorded RTL tables exist",
            ["docs/10-gem5.md", "docs/06-verification.md"],
            integration_claim=False,
            offline_evidence=[
                "thirdparty/aurora-gem5/tests/timing_v5.py",
                "thirdparty/aurora-gem5/tests/timing_v5_coh.py",
                "thirdparty/aurora-gem5/tests/timing_v6.py",
            ],
        ),
    ]

    deferred_proxy = [
        _item(
            "board-24h-soak", "physical board/emulator 24 h soak",
            "deferred-bounded-proxy", False, False,
            "python3 tests/soc/run_soak.py --iterations 2",
            "bounded deterministic proxy repeats matrix rows for identical "
            "evidence digests; it is not a 24 h hardware/board soak",
            ["docs/soc.md", "docs/06-verification.md"],
            soak_24h_claim=False,
            proxy_evidence=[
                "tests/soc/run_matrix.py",
                "tests/soc/run_soak.py",
            ],
        ),
    ]

    deferred_scope = [
        _item(
            "flat-dram-controller", "real DDR controller/PHY",
            "deferred", False, False,
            "python3 tests/soc/run_matrix.py --only uma-dram",
            "the 16 MiB UMA/DRAM aperture is a flat fixed-latency model; "
            "banks, refresh, ECC, compression, FR-FCFS and QoS are deferred",
            ["docs/soc.md", "docs/03-memory-model.md"],
            hardware_claim=False,
        ),
        _item(
            "arbitrary-hardware-fault-injection",
            "AXI bus-error/arbitrary fault channel",
            "deferred", False, False,
            "python3 tests/soc/run_matrix.py --only fault-cp,fault-dma",
            "fault rows are explicit scripted firmware/MMIO/descriptor "
            "injections with bounded polls and clean reruns, not arbitrary "
            "hardware fault injection",
            ["docs/soc.md", "docs/06-verification.md"],
            hardware_claim=False,
        ),
        _item(
            "full-mesi-coherence-fabric",
            "hardware coherent fabric + CPU data cache",
            "deferred", False, False,
            "python3 tests/run_fence_sim.py",
            "shared-buffer correctness uses maintenance-based coherence "
            "at submission boundaries; no MESI/MOESI fabric or CPU cache "
            "claim is made",
            ["docs/03-memory-model.md", "docs/soc.md"],
            hardware_claim=False,
        ),
    ]

    evidence_audit = {
        "required_paths": {
            rel: _exists_under(root, rel) for rel in (
                "tests/cts/run_cts.py",
                "tests/fpga/run_fpga_trial.py",
                "tests/soc/run_matrix.py",
                "tests/soc/run_soak.py",
                "thirdparty/aurora-gem5/tests/timing_v5.py",
                "thirdparty/aurora-gem5/tests/timing_v5_coh.py",
                "thirdparty/aurora-gem5/tests/timing_v6.py",
                "docs/06-verification.md",
                "docs/10-gem5.md",
                "docs/soc.md",
                "docs/17-conformance.md",
                "docs/03-memory-model.md",
            )
        },
        "harness_markers": {
            "cts_no_conformance_claim": _marker_ok(
                root, "tests/cts/run_cts.py",
                ("conformance_claim", "external-blocked", "DEQP_VK_BIN")),
            "fpga_external_blocked": _marker_ok(
                root, "tests/fpga/run_fpga_trial.py",
                ("external-blocked", "conformance_claim")),
            "soc_matrix_honest_scope": _marker_ok(
                root, "tests/soc/run_matrix.py",
                ("host-side orchestrator only", "hardware fault injection",
                 "24 h hardware/board soak")),
            "soc_docs_honest_scope": _marker_ok(
                root, "docs/soc.md",
                ("not a 24 h hardware/board soak", "not an arbitrary hardware "
                 "fault model")),
        },
        "default_contracts": dict(DEFAULT_CONTRACTS),
    }

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "scope": "offline G8 external-evidence closure ledger; does not "
                 "execute CTS/FPGA/gem5/board soak and makes no conformance, "
                 "synthesis, timing, power or hardware claim",
        "claims": {
            "conformance_claim": False,
            "hardware_claim": False,
            "synthesis_claim": False,
            "board_claim": False,
            "soak_24h_claim": False,
        },
        "external_items": external_items,
        "deferred_proxy_items": deferred_proxy,
        "deferred_scope": deferred_scope,
        "evidence_audit": evidence_audit,
    }
    issues = validate_report(report, root=root, check_paths=True)
    if issues:
        raise ClosureError("; ".join(issues))
    return report


def validate_report(report: object, root: Path | None = None,
                    check_paths: bool = True) -> list[str]:
    root = Path(root or ROOT)
    issues: list[str] = []
    if not isinstance(report, dict):
        return ["report is not a JSON object"]
    if report.get("schema") != SCHEMA:
        issues.append(f"unexpected schema {report.get('schema')!r}")
    claims = report.get("claims")
    if not isinstance(claims, dict):
        issues.append("missing claims object")
    else:
        for key in ("conformance_claim", "hardware_claim", "synthesis_claim",
                    "board_claim", "soak_24h_claim"):
            if claims.get(key) is not False:
                issues.append(f"claims.{key} must stay false")
        if set(claims) != {
            "conformance_claim", "hardware_claim", "synthesis_claim",
            "board_claim", "soak_24h_claim",
        }:
            issues.append("unexpected claims keys")

    groups = (
        ("external_items", EXTERNAL_IDS),
        ("deferred_proxy_items", DEFERRED_PROXY_IDS),
        ("deferred_scope", DEFERRED_SCOPE_IDS),
    )
    seen: list[str] = []
    for group_name, required in groups:
        items = report.get(group_name)
        if not isinstance(items, list):
            issues.append(f"{group_name} is not a list")
            continue
        ids = [item.get("id") if isinstance(item, dict) else None
               for item in items]
        if tuple(ids) != required:
            issues.append(f"{group_name} ids {ids!r} != {list(required)!r}")
        for item in items:
            if not isinstance(item, dict):
                issues.append(f"{group_name} item is not an object")
                continue
            item_id = item.get("id")
            seen.append(str(item_id))
            status = item.get("status")
            if status not in VALID_STATUSES:
                issues.append(f"{item_id}: invalid status {status!r}")
            if item.get("claim") is not False:
                issues.append(f"{item_id}: claim must stay false")
            for flag in ("conformance_claim", "hardware_claim",
                         "synthesis_claim", "board_claim",
                         "soak_24h_claim", "integration_claim"):
                if flag in item and item.get(flag) is not False:
                    issues.append(f"{item_id}: {flag} must stay false")
            present = item.get("prerequisite_present")
            if not isinstance(present, bool):
                issues.append(f"{item_id}: prerequisite_present must be bool")
            elif group_name == "external_items":
                want = "available-not-run" if present else "external-blocked"
                if status != want:
                    issues.append(f"{item_id}: status {status!r} conflicts "
                                  f"with prerequisite_present={present}")
            elif group_name == "deferred_proxy_items":
                if status != "deferred-bounded-proxy":
                    issues.append(f"{item_id}: expected deferred-bounded-proxy")
            elif status != "deferred":
                issues.append(f"{item_id}: expected deferred")
            for key in ("dependency", "command", "gap", "docs"):
                if not item.get(key):
                    issues.append(f"{item_id}: missing {key}")
            docs = item.get("docs")
            if not isinstance(docs, list) or not docs:
                issues.append(f"{item_id}: docs must be a non-empty list")
            elif check_paths:
                for rel in docs:
                    if not isinstance(rel, str) or not _exists_under(root, rel):
                        issues.append(f"{item_id}: missing doc {rel!r}")
            if check_paths and item_id == "gem5-full-integration":
                for rel in item.get("offline_evidence", []):
                    if not _exists_under(root, str(rel)):
                        issues.append(f"missing offline evidence {rel!r}")
            if check_paths and item_id == "board-24h-soak":
                for rel in item.get("proxy_evidence", []):
                    if not _exists_under(root, str(rel)):
                        issues.append(f"missing proxy evidence {rel!r}")
    if len(seen) != len(set(seen)):
        issues.append("duplicate item ids")

    audit = report.get("evidence_audit")
    if not isinstance(audit, dict):
        issues.append("missing evidence_audit")
    else:
        contracts = audit.get("default_contracts")
        if contracts != DEFAULT_CONTRACTS:
            issues.append("default contract anchors changed")
        paths = audit.get("required_paths")
        markers = audit.get("harness_markers")
        if not isinstance(paths, dict) or not paths or not all(
                v is True for v in paths.values()):
            issues.append("required evidence path audit failed")
        if not isinstance(markers, dict) or not markers or not all(
                v is True for v in markers.values()):
            issues.append("harness honesty marker audit failed")
        if check_paths:
            for rel, ok in (paths or {}).items():
                if not _exists_under(root, rel):
                    issues.append(f"missing required path {rel!r}")
    return issues


def _emit(report: dict[str, Any], out_path: str | None) -> None:
    text = canonical_json(report)
    if out_path:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        n_ext = sum(1 for x in report["external_items"]
                    if x["status"] == "external-blocked")
        print(f"EVIDENCE CLOSURE PASS items={len(ALL_IDS)} "
              f"external_blocked={n_ext} claims=false "
              f"sha256={hashlib.sha256(text.encode()).hexdigest()}")
    else:
        sys.stdout.write(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None,
                    help="write canonical closure ledger JSON to this path")
    ap.add_argument("--verify-report", default=None,
                    help="validate a previously written closure ledger")
    args = ap.parse_args(argv)

    try:
        if args.verify_report:
            path = Path(args.verify_report)
            report = json.loads(path.read_text(encoding="utf-8"))
            issues = validate_report(report)
            if issues:
                for issue in issues:
                    print(f"EVIDENCE CLOSURE FAIL: {issue}", file=sys.stderr)
                return 1
            print(f"EVIDENCE CLOSURE VERIFY PASS items={len(ALL_IDS)} "
                  "claims=false")
            return 0
        report = build_report()
        issues = validate_report(report)
        if issues:
            for issue in issues:
                print(f"EVIDENCE CLOSURE FAIL: {issue}", file=sys.stderr)
            return 1
        _emit(report, args.out)
        return 0
    except (OSError, json.JSONDecodeError, ClosureError) as exc:
        print(f"EVIDENCE CLOSURE FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
