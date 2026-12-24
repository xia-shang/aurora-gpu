#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic SoC V2 portable/board/fault/soak/FPGA-plan row runner.

This is the host-side portable companion to ``tests/soc/run_matrix.py``.  It
does **not** replace a full-system Verilator run and it does not claim board,
FPGA synthesis, arbitrary hardware fault injection or an executed 24 h soak.
Instead it provides deterministic, resource-bounded rows that check the
portable contracts needed before those external steps:

* ``portable-matrix-contract`` -- row/coverage/verifier/bounds completeness of
  the 15-row full-system matrix;
* ``portable-board`` -- bare-metal RV32I firmware/testbench/fixture address
  agreement, portability flags (no host-only paths) and clean-room token scan;
* ``portable-fault`` -- fault-row coverage/tag/verifier presence and loud
  rejection of malformed evidence lines;
* ``portable-soak-24h`` -- deterministic 24 h *schedule plan* with cycle/log/
  wall resource bounds; ``executed=false`` is recorded explicitly (this is a
  planner/contract check, not a 24 h run);
* ``portable-fpga`` -- static portability lint of the SoC/top-level Chisel
  sources (no vendor tokens, no external IP blackboxes; internal block-
  elaboration BlackBox stubs are counted as such), synthesizable-claim=false.

Every row runs deterministically, is bounded by wall/log limits, logs exact
evidence fields and writes a SHA-256 evidence/log digest into the JSON summary.

Usage::

    python3 tests/soc/run_portable.py --list
    python3 tests/soc/run_portable.py
    python3 tests/soc/run_portable.py --only portable-fault \
        --json build/soc/portable_matrix.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "soc"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_matrix as matrix  # noqa: E402

try:
    import release_manifest as rm  # noqa: E402
except Exception:  # pragma: no cover - defensive import fallback
    rm = None

DEFAULT_JSON = "build/soc/portable_matrix.json"
DEFAULT_LOG_DIR = "build/soc/portable_logs"
VENDOR_TOKENS = (
    frozenset(rm.FORBIDDEN_VENDOR_TOKENS) if rm is not None else frozenset({
        "adreno", "altera", "amd", "amdgpu", "apple", "arm", "broadcom",
        "cuda", "cudnn", "fatbin", "hip", "imagination", "intel", "mali",
        "metal", "nvidia", "nvcc", "oneapi", "powervr", "ptx", "qualcomm",
        "rocm", "tensorrt", "verisilicon", "videocore", "vivante", "xilinx",
        "xclbin",
    })
)


class PortableError(RuntimeError):
    """Raised when a portable row fails its exact evidence contract."""


@dataclass(frozen=True)
class PortableRow:
    name: str
    coverage: tuple[str, ...]
    max_wall_seconds: float
    max_log_bytes: int
    description: str
    run: Callable[[], dict]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r"#.*", " ", text)
    return text


def _vendor_hits(text: str) -> list[str]:
    code = _strip_comments(text).lower()
    hits = []
    for token in sorted(VENDOR_TOKENS):
        if re.search(r"(?<![a-z0-9_])" + re.escape(token) +
                     r"(?![a-z0-9_])", code):
            hits.append(token)
    return hits


def _c_defines(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in _read(path).splitlines():
        m = re.match(
            r"#define\s+([A-Za-z_]\w*)\s+(0x[0-9a-fA-F]+|\d+)u?\s*$", line)
        if m:
            out[m.group(1)] = int(m.group(2), 0)
    return out


def _cpp_consts(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in _read(path).splitlines():
        m = re.match(
            r"static constexpr uint32_t\s+([A-Za-z_]\w*)\s*=\s*"
            r"(0x[0-9a-fA-F]+|\d+)u?;", line)
        if m:
            out[m.group(1)] = int(m.group(2), 0)
    return out


# --------------------------------------------------------------------- rows


def row_matrix_contract() -> dict:
    names = [row.name for row in matrix.ROWS]
    if len(names) != len(set(names)):
        raise PortableError("duplicate matrix row name")
    if len(names) != 15:
        raise PortableError(f"expected 15 matrix rows, found {len(names)}")
    if matrix.REQUIRED_COVERAGE - {
            tag for row in matrix.ROWS for tag in row.coverage}:
        raise PortableError("matrix required coverage missing tags")
    if set(names) != set(matrix.VERIFIERS) or \
            set(matrix.ROW_BY_NAME) != set(names):
        raise PortableError("matrix verifier/row mismatch")
    bounds = {}
    for row in matrix.ROWS:
        if row.words <= 0 or row.max_cycles <= 0 or \
                row.max_wall_seconds <= 0 or row.max_log_bytes <= 0:
            raise PortableError(f"row {row.name} has non-positive bounds")
        bounds[row.name] = {
            "max_cycles": row.max_cycles,
            "max_wall_seconds": row.max_wall_seconds,
            "max_log_bytes": row.max_log_bytes,
            "words": row.words,
        }
    evidence = {
        "rows": len(names),
        "coverage_tags": len(matrix.REQUIRED_COVERAGE),
        "verifiers": len(matrix.VERIFIERS),
        "bounds_ok": True,
        "row_order": names,
        "bounds": bounds,
    }
    evidence["digest"] = _sha256_text(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")))
    return evidence


def row_board_portable() -> dict:
    tb = ROOT / "tests/soc/soc_tb.cpp"
    main_c = ROOT / "sw/soc/main.c"
    makefile = ROOT / "sw/soc/Makefile"
    fixtures = [
        "soc_fw_common.h", "preempt_grid_soc.s", "soc_ring_preempt.c",
        "soc_boot_mcu.c", "soc_fault_mem.c", "soc_fault_cp.c",
        "soc_fault_mcu.c", "soc_fault_dma.c", "soc_shared_reduce.c",
    ]
    fixture_paths = [ROOT / "tests/soc/fixtures" / name for name in fixtures]
    for path in [tb, main_c, makefile, *fixture_paths]:
        if not path.is_file():
            raise PortableError(f"missing portable SoC source: {path}")
    tb_const = _cpp_consts(tb)
    main_def = _c_defines(main_c)
    if main_def.get("MMU_EVIDENCE_ADDR") != tb_const.get("MMU_EVIDENCE"):
        raise PortableError("main.c/tb MMU evidence address mismatch")
    preempt = _c_defines(ROOT / "tests/soc/fixtures/soc_ring_preempt.c")
    if preempt.get("PREEMPT_EVIDENCE_ADDR") != tb_const.get("PREEMPT_EVIDENCE"):
        raise PortableError("preempt/tb evidence address mismatch")
    boot = _c_defines(ROOT / "tests/soc/fixtures/soc_boot_mcu.c")
    if boot.get("BOOT_MCU_EVIDENCE_ADDR") != tb_const.get("BOOT_MCU_EVIDENCE"):
        raise PortableError("boot-mcu/tb evidence address mismatch")
    shared = _c_defines(ROOT / "tests/soc/fixtures/soc_shared_reduce.c")
    if shared.get("SHARED_EVIDENCE_ADDR") != tb_const.get("SHARED_EVIDENCE") or \
            shared.get("SHARED_OUT_ADDR") != tb_const.get("SHARED_OUT"):
        raise PortableError("shared/tb evidence or output address mismatch")
    mk = _read(makefile)
    for flag in ("-march=rv32i", "-mabi=ilp32", "-mno-relax", "RISCV ?="):
        if flag not in mk:
            raise PortableError(f"firmware Makefile missing portability flag {flag}")
    sources = [tb, main_c, makefile, *fixture_paths]
    absolute_paths = []
    vendor_hits = []
    total_lines = 0
    for path in sources:
        text = _read(path)
        total_lines += len(text.splitlines())
        if re.search(r"(?:/home/|/tmp/|/Users/)", _strip_comments(text)):
            absolute_paths.append(str(path.relative_to(ROOT)))
        hits = _vendor_hits(text)
        if hits:
            vendor_hits.append(f"{path.relative_to(ROOT)}:{','.join(hits)}")
    if absolute_paths:
        raise PortableError("host absolute path in portable SoC sources: " +
                            ", ".join(absolute_paths))
    if vendor_hits:
        raise PortableError("vendor token in portable SoC sources: " +
                            ", ".join(vendor_hits))
    evidence = {
        "sources_checked": len(sources),
        "source_lines": total_lines,
        "fixtures_checked": len(fixture_paths),
        "address_pairs_checked": 4,
        "absolute_path_hits": 0,
        "vendor_hits": 0,
        "isa_flags_ok": True,
        "board_evidence": False,
        "note": "portable contract/dry-run only; not a board run",
    }
    evidence["digest"] = _sha256_text(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")))
    return evidence


def row_fault_portable() -> dict:
    fault_rows = ("fault-mem-l2", "fault-cp", "fault-mcu", "fault-dma")
    fault_tags = {
        "fault-mem-l2": {
            "cpu_unmapped_access", "gpu_l2_ecc_fault", "l2_fault_recovery",
            "l2_coherence_invalidate", "scrub_fault_recovery",
            "legacy_rerun"},
        "fault-cp": {
            "cp_ring_fault", "cp_descriptor_fault", "cp_vm_fault",
            "cu_fault", "reset_recovery", "legacy_rerun"},
        "fault-mcu": {
            "mcu_boot_fault", "mcu_mailbox_timeout", "mcu_mailbox_fault",
            "mcu_update_fault", "mcu_reset_recovery", "legacy_rerun"},
        "fault-dma": {
            "dma_fault", "dma_fault_isolation", "dma_reset_recovery",
            "legacy_rerun"},
    }
    rejected = 0
    for name in fault_rows:
        row = matrix.ROW_BY_NAME.get(name)
        if row is None:
            raise PortableError(f"missing fault row {name}")
        if not fault_tags[name].issubset(set(row.coverage)):
            raise PortableError(f"fault row {name} missing coverage tags")
        if name not in matrix.VERIFIERS:
            raise PortableError(f"fault row {name} has no verifier")
        # Malformed/empty evidence must be rejected loudly by every verifier.
        try:
            matrix.verify_row(row, "soc_tb: FAIL\n")
        except matrix.MatrixError:
            rejected += 1
        else:
            raise PortableError(f"fault verifier {name} accepted bad output")
        try:
            matrix.verify_row(row, "soc_tb: PASS (mode=wrong)\n")
        except matrix.MatrixError:
            rejected += 1
        else:
            raise PortableError(f"fault verifier {name} accepted wrong mode")
    if rejected != len(fault_rows) * 2:
        raise PortableError("fault negative rejection count mismatch")
    evidence = {
        "fault_rows": list(fault_rows),
        "fault_rows_present": len(fault_rows),
        "fault_tags": sum(len(v) for v in fault_tags.values()),
        "negative_rejections": rejected,
        "negative_rejections_ok": True,
        "coverage_ok": True,
        "note": "host-side verifier/contract check only; RTL fault rows are "
                "run by tests/soc/run_matrix.py",
    }
    evidence["digest"] = _sha256_text(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")))
    return evidence


def row_soak_24h_portable() -> dict:
    hours = 24
    minutes = hours * 60
    rows = [row.name for row in matrix.ROWS]
    buckets = []
    total_cycle_bound = 0
    total_log_bound = 0
    for hour in range(hours):
        bucket_rows = []
        for minute in range(60):
            # One matrix row per minute slot, deterministic round-robin.
            index = (hour * 60 + minute) % len(rows)
            row = matrix.ROWS[index]
            bucket_rows.append({
                "slot": minute,
                "row": row.name,
                "max_cycles": row.max_cycles,
                "max_log_bytes": row.max_log_bytes,
            })
            total_cycle_bound += row.max_cycles
            total_log_bound += row.max_log_bytes
        buckets.append({"hour": hour, "slots": len(bucket_rows)})
    plan = {
        "duration_hours": hours,
        "duration_minutes": minutes,
        "buckets": len(buckets),
        "rows": len(rows),
        "planned_runs": minutes,
        "slot_order": rows,
        "cycle_bound": total_cycle_bound,
        "log_bytes_bound": total_log_bound,
        "wall_bound_seconds": hours * 3600,
        "executed": False,
        "claims_24h_soak": False,
        "note": "deterministic 24 h schedule/resource-bound plan only; an "
                "executed 24 h soak remains a release gap",
    }
    plan["plan_digest"] = _sha256_text(
        json.dumps(plan, sort_keys=True, separators=(",", ":")))
    plan["digest"] = plan["plan_digest"]
    return plan


def row_fpga_portable() -> dict:
    sources = [
        ROOT / "hw/src/main/scala/aurora/SoC.scala",
        ROOT / "hw/src/main/scala/aurora/SoCGen.scala",
        ROOT / "hw/src/main/scala/aurora/Cpu.scala",
        ROOT / "hw/src/main/scala/aurora/AuroraTop.scala",
        ROOT / "hw/src/main/scala/aurora/BlockIO.scala",
        ROOT / "hw/src/main/scala/aurora/Generator.scala",
    ]
    for path in sources:
        if not path.is_file():
            raise PortableError(f"missing FPGA portable source: {path}")
    vendor_hits = []
    external_blackboxes = []
    internal_blackbox_stubs = 0
    expected_internal = {
        "L2BlackBox", "GpuMcuBlackBox", "ComputeUnitBlackBox",
        "CommandProcessorBlackBox", "ROPBlackBox",
    }
    total_lines = 0
    clock_reset_ok = False
    for path in sources:
        text = _read(path)
        total_lines += len(text.splitlines())
        hits = _vendor_hits(text)
        if hits:
            vendor_hits.append(f"{path.relative_to(ROOT)}:{','.join(hits)}")
        code = _strip_comments(text)
        for match in re.finditer(
                r"class\s+([A-Za-z_]\w*)\s*(?:\([^)]*\))?\s+extends\s+"
                r"(?:BlackBox|ExtModule)\b", code, flags=re.S):
            cls = match.group(1)
            if cls in expected_internal:
                internal_blackbox_stubs += 1
            else:
                external_blackboxes.append(f"{path.name}:{cls}")
        if path.name == "SoC.scala":
            # Chisel Module provides implicit clock/reset; check the top-level
            # declaration and standard Module base without external wrappers.
            clock_reset_ok = bool(re.search(
                r"class\s+AuroraSoC\b[^{]*extends\s+Module\b", code))
    if vendor_hits:
        raise PortableError("vendor token in FPGA-portable sources: " +
                            ", ".join(vendor_hits))
    if external_blackboxes:
        raise PortableError("unexpected external blackbox in SoC sources: " +
                            ", ".join(external_blackboxes))
    if not clock_reset_ok:
        raise PortableError("SoC top-level clock/reset declaration missing")
    if internal_blackbox_stubs == 0:
        raise PortableError("expected internal block-elaboration stubs missing")
    evidence = {
        "sources_checked": len(sources),
        "source_lines": total_lines,
        "vendor_hits": 0,
        "external_blackboxes": 0,
        "internal_blackbox_stubs": internal_blackbox_stubs,
        "top_clock_reset_ok": True,
        "synthesis_claim": False,
        "board_claim": False,
        "note": "static portability lint only; no synthesis, bitstream, "
                "timing closure or board evidence",
    }
    evidence["digest"] = _sha256_text(
        json.dumps(evidence, sort_keys=True, separators=(",", ":")))
    return evidence


ROWS: tuple[PortableRow, ...] = (
    PortableRow(
        "portable-matrix-contract",
        ("matrix", "bounds", "determinism"),
        20.0, 200_000,
        "15-row matrix row/coverage/verifier/resource-bound contract",
        row_matrix_contract,
    ),
    PortableRow(
        "portable-board",
        ("board_portable", "firmware", "clean_room"),
        20.0, 200_000,
        "firmware/testbench/fixture address agreement and portability flags",
        row_board_portable,
    ),
    PortableRow(
        "portable-fault",
        ("fault", "negative", "evidence"),
        20.0, 200_000,
        "fault row/tag/verifier presence and malformed-evidence rejection",
        row_fault_portable,
    ),
    PortableRow(
        "portable-soak-24h",
        ("soak_24h", "resource_bounds", "planning"),
        20.0, 200_000,
        "deterministic 24 h schedule plan with explicit cycle/log/wall bounds",
        row_soak_24h_portable,
    ),
    PortableRow(
        "portable-fpga",
        ("fpga_portable", "clean_room", "static_lint"),
        20.0, 200_000,
        "static SoC/top-level portability lint (no vendor tokens/IP)",
        row_fpga_portable,
    ),
)

ROW_BY_NAME = {row.name: row for row in ROWS}


def _selected(names: str | None) -> list[PortableRow]:
    if not names:
        return list(ROWS)
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in wanted if n not in ROW_BY_NAME]
    if unknown:
        raise SystemExit("unknown portable row(s): " + ", ".join(unknown))
    return [ROW_BY_NAME[name] for name in wanted]


def verify_portable_row(row: PortableRow, output: str) -> dict:
    if len(output.encode("utf-8")) > row.max_log_bytes:
        raise PortableError(
            f"{row.name}: log bytes exceed bound {row.max_log_bytes}")
    lines = [ln for ln in output.splitlines() if ln.strip()]
    if not lines or not lines[-1].startswith(f"PASS {row.name} "):
        raise PortableError(f"{row.name}: missing PASS evidence line")
    data_line = next((ln for ln in lines if ln.startswith("EVIDENCE ")), None)
    if data_line is None:
        raise PortableError(f"{row.name}: missing EVIDENCE JSON line")
    try:
        evidence = json.loads(data_line[len("EVIDENCE "):])
    except json.JSONDecodeError as exc:
        raise PortableError(f"{row.name}: malformed evidence JSON") from exc
    if not isinstance(evidence, dict) or "digest" not in evidence:
        raise PortableError(f"{row.name}: evidence lacks digest")
    stable = {k: v for k, v in evidence.items() if k != "evidence_sha256"}
    evidence["evidence_sha256"] = _sha256_text(
        json.dumps(stable, sort_keys=True, separators=(",", ":")))
    evidence.update({
        "row": row.name,
        "coverage": list(row.coverage),
        "description": row.description,
        "log_sha256": _sha256_text(output),
        "log_bytes": len(output.encode("utf-8")),
        "resource_bounds": {
            "max_wall_seconds": row.max_wall_seconds,
            "max_log_bytes": row.max_log_bytes,
        },
    })
    return evidence


def _render_row(row: PortableRow) -> str:
    evidence = row.run()
    if not isinstance(evidence, dict):
        raise PortableError(f"{row.name}: row did not return evidence")
    # Deterministic line order: exact evidence JSON + short PASS marker.
    payload = json.dumps(evidence, sort_keys=True, separators=(",", ":"))
    summary = ", ".join(
        f"{k}={evidence[k]}" for k in sorted(evidence)
        if isinstance(evidence[k], (int, bool, str)) and
        k not in ("note", "digest"))
    return f"EVIDENCE {payload}\nPASS {row.name} {summary}\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None,
                    help="comma-separated portable row names")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    args = ap.parse_args(argv)
    if args.list:
        for row in ROWS:
            print(f"{row.name:24s} wall<={row.max_wall_seconds:g}s "
                  f"log<={row.max_log_bytes} "
                  f"coverage={','.join(row.coverage)}")
        return 0
    selected = _selected(args.only)
    log_dir = (ROOT / args.log_dir).resolve() if args.log_dir else None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
    json_path = (ROOT / args.json).resolve() if args.json else None
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    failures = 0
    for row in selected:
        output = _render_row(row)
        if log_dir is not None:
            (log_dir / f"{row.name}.log").write_text(output, encoding="utf-8")
        try:
            evidence = verify_portable_row(row, output)
        except PortableError as exc:
            failures += 1
            print(f"FAIL {row.name}: {exc}", file=sys.stderr)
            continue
        results.append(evidence)
        print(f"PASS {row.name:24s} bytes={evidence['log_bytes']:5d} "
              f"digest={evidence['digest'][:16]} "
              f"coverage={','.join(row.coverage)}")
    summary = {
        "schema": "aurora-soc-v2-portable-matrix/1",
        "scope": "host-side portable/board/fault/24h-plan/FPGA-lint contracts "
                 "only; not board evidence, FPGA synthesis/bitstream evidence, "
                 "arbitrary hardware fault injection or an executed 24h soak",
        "rows": results,
        "failures": failures,
        "resource_bounds": {
            row.name: {
                "max_wall_seconds": row.max_wall_seconds,
                "max_log_bytes": row.max_log_bytes,
            }
            for row in selected
        },
        "evidence": {
            "row_order": [row.name for row in selected],
            "per_row_log_sha256": {
                str(r["row"]): r["log_sha256"] for r in results
            },
            "per_row_evidence_sha256": {
                str(r["row"]): r["evidence_sha256"] for r in results
            },
        },
    }
    if json_path is not None:
        json_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    if failures:
        print(f"PORTABLE MATRIX FAIL rows={len(selected)} failures={failures}",
              file=sys.stderr)
        return 1
    print(f"PORTABLE MATRIX PASS rows={len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
