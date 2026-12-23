#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aurora FPGA/emulation feasibility and porting trial record (V4).

This tool is an honest offline feasibility/audit harness.  It always performs
a deterministic portable SoC/RTL constraints audit of the tracked RTL sources.
When no real synthesis/place-and-route toolchain and target board/emulator are
supplied (via ``AURORA_FPGA_SYNTH`` and ``AURORA_FPGA_BOARD`` or equivalent
CLI flags), it writes an explicit external-blocked record with a gap list and
exits 77 (SKIP).  An external-blocked record is not a pass and makes no FPGA,
synthesis, timing, power, bitstream or board-soak claim.

If both an explicit synthesis command and target identifier are supplied, the
command is run under a bounded timeout and its exit status/log fingerprint are
recorded; no success claim is made unless the command exits 0 and prints the
explicit ``SYNTHESIS OK`` marker.  Regardless of tool availability, physical
board validation/24 h soak remains external.

Typical use::

    python3 tests/fpga/run_fpga_trial.py --out build/fpga/fpga_trial.json
    AURORA_FPGA_SYNTH='<synth command>' AURORA_FPGA_BOARD='<target-id>' \\
        python3 tests/fpga/run_fpga_trial.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import release_manifest as rm  # noqa: E402

SCHEMA = "aurora-fpga-trial/1"
DEFAULT_OUT = "build/fpga/fpga_trial.json"
SOURCE_ROOTS = ("hw/src/main/scala/aurora", "hw/rtl")
SOURCE_SUFFIXES = (".scala", ".sv", ".v")
SIM_ONLY_PATTERNS = (
    r"\$display\b", r"\$finish\b", r"\$fatal\b", r"\$random\b",
    r"^\s*initial\b",
)
GAP_LIST = [
    "no FPGA synthesis/place-and-route flow, pin/clock constraints or "
    "bitstream generation supplied",
    "no target board/emulation hardware or vendor-neutral emulator supplied",
    "large SoC memory models (4 MiB shared SRAM and 16 MiB DRAM/UMA aperture) "
    "have no target memory/BRAM/DDR mapping or inference constraints",
    "no static timing, clock-domain-crossing, reset-synchronizer or power "
    "analysis; no maximum-frequency/utilization report",
    "testbench debug port, UART and simulation-exit registers are simulation "
    "aids without physical peripheral pin mapping",
    "no FPGA/emulation fault-injection, board boot or 24 h hardware soak "
    "evidence and no conformance claim",
]
REQUIREMENTS = [
    {
        "id": "synthesis-flow",
        "require": "an explicit synthesis/place-and-route command or open "
                   "flow with captured tool versions and run logs",
    },
    {
        "id": "target-hardware",
        "require": "a target FPGA/emulation device and board identifier "
                   "(or portable board/emulator selection) with resource "
                   "budget for the GPU and MCU",
    },
    {
        "id": "memory-constraints",
        "require": "tested clock/pin/reset constraints plus BRAM/DDR/UMA "
                   "mapping for the 4 MiB SRAM and 16 MiB DRAM/UMA model",
    },
    {
        "id": "timing-power-report",
        "require": "static timing/CDC/reset review and frequency, "
                   "utilization and power reports from the supplied flow",
    },
    {
        "id": "board-validation",
        "require": "board/emulator boot, scripted fault-injection/recovery "
                   "and bounded long-soak evidence from the physical target",
    },
]
ALWAYS_EXTERNAL_REQUIREMENTS = (
    "memory-constraints", "timing-power-report", "board-validation",
)


def requirements_record(synth_cmd: str, target: str) -> dict:
    """Explicit resource/flow requirements for a real FPGA/emulation trial."""
    missing = []
    if not synth_cmd:
        missing.append("synthesis-flow")
    if not target:
        missing.append("target-hardware")
    missing.extend(ALWAYS_EXTERNAL_REQUIREMENTS)
    return {
        "items": [dict(item) for item in REQUIREMENTS],
        "supplied": {
            "synthesis_command": bool(synth_cmd),
            "target_identifier": bool(target),
        },
        "missing": missing,
        "physical_evidence_claimed": False,
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _walk_sources() -> list[Path]:
    files: list[Path] = []
    for rel in SOURCE_ROOTS:
        base = ROOT / rel
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                files.append(path)
    return sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())


def static_constraints_audit() -> dict:
    """Deterministic source/portability audit with no synthesis claim."""
    files = []
    for rel in SOURCE_ROOTS:
        base = ROOT / rel
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not (path.is_file() and path.suffix in SOURCE_SUFFIXES):
                continue
            repo_rel = path.relative_to(ROOT).as_posix()
            if rm.is_legacy_excluded(repo_rel):
                continue
            files.append((repo_rel, path))
    files.sort(key=lambda item: item[0])
    all_count = sum(
        1 for rel in SOURCE_ROOTS for p in (ROOT / rel).rglob("*")
        if p.is_file() and p.suffix in SOURCE_SUFFIXES
    ) if all((ROOT / rel).is_dir() for rel in SOURCE_ROOTS) else 0
    total_bytes = 0
    total_lines = 0
    simulation_only: list[dict] = []
    forbidden_paths: list[str] = []
    memories = 0
    headers = 0
    for rel, path in files:
        tokens = rm._tokenize_path(rel)
        bad = sorted(tokens & (rm.FORBIDDEN_VENDOR_TOKENS |
                               rm.FORBIDDEN_LEGACY_TOKENS))
        if bad:
            forbidden_paths.append(f"{rel}:{','.join(bad)}")
        data = path.read_text(encoding="utf-8", errors="replace")
        total_bytes += len(data.encode("utf-8"))
        lines = data.splitlines()
        total_lines += len(lines)
        if rel.endswith(".sv") or rel.endswith(".v"):
            for lineno, line in enumerate(lines, 1):
                for pat in SIM_ONLY_PATTERNS:
                    if re.search(pat, line):
                        simulation_only.append(
                            f"{rel}:{lineno}:{pat}")
                        break
        if "Mem(" in data or "SyncReadMem(" in data or "reg [" in data:
            memories += data.count("Mem(") + data.count("SyncReadMem(")
        if "Input(Clock())" in data or "input logic clk" in data or \
                "input wire clk" in data:
            headers += 1
    tree_hash = hashlib.sha256()
    for rel, path in files:
        tree_hash.update(rel.encode("utf-8"))
        tree_hash.update(b"\x00")
        tree_hash.update(_sha256(path).encode("ascii"))
        tree_hash.update(b"\n")
    return {
        "source_roots": list(SOURCE_ROOTS),
        "file_count": len(files),
        "legacy_excluded_count": max(0, all_count - len(files)),
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "source_tree_sha256": tree_hash.hexdigest(),
        "clock_or_header_files": headers,
        "memory_declarations": memories,
        "simulation_only_constructs": simulation_only[:64],
        "simulation_only_count": len(simulation_only),
        "forbidden_path_tokens": forbidden_paths,
        "portable_source_ok": not forbidden_paths,
        "synthesis_run": False,
        "notes": [
            "Static source/path audit only; no elaboration, synthesis, timing "
            "or hardware run is claimed.",
            "Legacy out-of-product assets are excluded from the portable "
            "audit, matching the release-bundle legacy exclude list.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="output JSON record (empty string disables writing)")
    ap.add_argument("--synth-cmd", default=os.environ.get("AURORA_FPGA_SYNTH", ""),
                    help="explicit synthesis command (external toolchain)")
    ap.add_argument("--target", default=os.environ.get("AURORA_FPGA_BOARD", ""),
                    help="target board/emulator identifier")
    ap.add_argument("--synth-timeout", type=float, default=600.0)
    args = ap.parse_args(argv)

    audit = static_constraints_audit()
    out = (ROOT / args.out).resolve() if args.out else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    synth_cmd = args.synth_cmd.strip()
    target = args.target.strip()

    document: dict = {
        "schema": SCHEMA,
        "scope": "FPGA/emulation feasibility trial; no conformance, "
                 "synthesis, timing, power or board-soak claim",
        "status": "external-blocked",
        "external_blocker": "synthesis toolchain and target board/emulator not supplied",
        "conformance_claim": False,
        "target": target or None,
        "toolchain_supplied": bool(synth_cmd),
        "constraints_audit": audit,
        "requirements": requirements_record(synth_cmd, target),
        "gaps": list(GAP_LIST),
        "all_ok": False,
    }
    if not synth_cmd or not target:
        if out is not None:
            out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
        print("FPGA TRIAL: SKIP external-blocked "
              "(no synthesis toolchain and/or target board supplied); "
              f"portable_source_ok={audit['portable_source_ok']} "
              f"files={audit['file_count']} "
              f"source_tree_sha256={audit['source_tree_sha256']}")
        print(f"  gaps={len(document['gaps'])}")
        return 77

    log_dir = out.parent if out is not None else ROOT / "build" / "fpga"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "synth.log"
    timed_out = False
    try:
        proc = subprocess.run(
            ["bash", "-c", synth_cmd], cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=args.synth_timeout,
        )
        rc = proc.returncode
        output = proc.stdout
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = 124
        output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
    log_path.write_text(output, encoding="utf-8")
    marker_ok = "SYNTHESIS OK" in output
    try:
        log_rel = str(log_path.relative_to(ROOT))
    except ValueError:
        log_rel = str(log_path)
    audit["synthesis_run"] = True
    document.update({
        "status": "synthesis-attempted",
        "external_blocker": None if rc == 0 and marker_ok else
        "synthesis command did not complete with explicit SYNTHESIS OK",
        "synthesis": {
            "command": synth_cmd,
            "exit_code": rc,
            "timed_out": timed_out,
            "log": log_rel,
            "log_sha256": _sha256(log_path),
            "marker_ok": marker_ok,
        },
        "all_ok": bool(rc == 0 and marker_ok and audit["portable_source_ok"]),
    })
    if document["all_ok"]:
        document["status"] = "feasibility-evidence-recorded"
        # Board validation/soak remains an explicit gap even after synthesis.
        document["gaps"] = [
            g for g in document["gaps"]
            if not g.startswith("no FPGA synthesis")
            and not g.startswith("no target board")
        ]
    else:
        document["gaps"].append(
            "supplied synthesis command failed or lacked SYNTHESIS OK")
    if out is not None:
        out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
    print(f"FPGA TRIAL: {document['status']} "
          f"rc={rc} marker_ok={marker_ok} "
          f"portable_source_ok={audit['portable_source_ok']} "
          f"log={log_path}")
    return 0 if document["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
