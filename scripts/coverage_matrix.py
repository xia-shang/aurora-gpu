#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Structured feature coverage/regression matrix reporter (G5).

The report is assembled from the checked-in test inventory, not from guessed
percentages:

* Python unit/model tests are discovered from ``tests/test_*.py`` and
  ``tests/*/test_*.py`` by scanning ``def test_*`` methods;
* Vulkan/host/RTL CTest rows are discovered from ``add_test(NAME ...)`` in
  ``sw/vulkan/CMakeLists.txt``;
* each feature lists explicit file/CTest selectors and an honest non-empty
  list of remaining gaps.

Every discovered test is classified as positive, negative or combo by a
transparent name heuristic (negative keywords first, combo keywords next,
otherwise positive).  The heuristic is reported alongside the counts and is
not claimed to be structural code coverage: it is an inventory/reporting tool
so missing negative/combo breadth and unrun/opt-in gaps remain visible.

Usage::

    python3 scripts/coverage_matrix.py --check
    python3 scripts/coverage_matrix.py --json-out build/coverage-matrix.json
    python3 scripts/coverage_matrix.py --only g1_event_queue_trace
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "aurora-coverage-matrix/1"

NEGATIVE_RE = re.compile(
    r"(neg|reject|invalid|bad|fail|fault|error|unsupported|illegal|"
    r"den(?:y|ied)|mismatch|overflow|forbid|negative|drift|tamper|"
    r"stale|exhaust|missing)", re.IGNORECASE)
COMBO_RE = re.compile(
    r"(combo|mix|interaction|pair|end_to_end|equival|all_components|"
    r"full_validation|order|sequenc|trace|matrix|contract|coherence|"
    r"merge|concurrent|overlap|schedule|dependency|depend|multi|"
    r"determin|replay|bound|fixture|wide|breadth)", re.IGNORECASE)


@dataclass(frozen=True)
class Feature:
    name: str
    description: str
    python_modules: tuple[str, ...] = ()
    ctest_patterns: tuple[str, ...] = ()
    scripts: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()


FEATURES: tuple[Feature, ...] = (
    Feature(
        "g1_event_queue_trace",
        "G1 gem5-style event queue, coherence trace and replay equivalence",
        python_modules=(
            "tests/test_timing_v7.py",
            "tests/test_timing_v6.py",
            "tests/test_timing_v5_coh.py",
            "tests/test_timing_v5.py",
        ),
        scripts=("thirdparty/aurora-gem5/tests/timing_v7.py",),
        gaps=(
            "offline Python adapter only; no gem5 binary/C++ eventq build or "
            "full-system gem5 run at this slice",
            "no Ruby/classic cache model, host-device fabric or DRAM PHY",
        ),
    ),
    Feature(
        "g2_calibration_holdout",
        "G2 cross-engine calibration/holdout, error bounds and seed stability",
        python_modules=(
            "tests/test_calibration_v7.py",
            "tests/test_timing_v4.py",
            "tests/test_timing_fit.py",
            "tests/test_gem5_holdout.py",
            "tests/test_timing_v3.py",
        ),
        scripts=("thirdparty/aurora-gem5/tests/calibration_v7.py",),
        gaps=(
            "CU/DMA/MCU engine timings remain structural/fixture-anchored; "
            "no fitted RTL cycle error bound is claimed for those engines",
            "held-out tables are recorded rather than freshly measured in "
            "this offline slice",
        ),
    ),
    Feature(
        "g3_soc_matrix",
        "G3 SoC V2 deterministic row/portable/fault/soak/FPGA-plan contracts",
        python_modules=(
            "tests/test_soc_matrix.py",
            "tests/test_soc_portable.py",
            "tests/test_soc_mmu_layout.py",
        ),
        scripts=(
            "tests/soc/run_matrix.py",
            "tests/soc/run_portable.py",
            "tests/soc/soc_tb.cpp",
            "tests/soc/fixtures/soc_fw_common.h",
        ),
        gaps=(
            "portable board/24h/FPGA rows are host-side contracts/plans; no "
            "board run, executed 24h soak, synthesis or bitstream evidence",
            "fault rows are bounded scripted injections, not arbitrary "
            "hardware fault injection or full AXI error-channel coverage",
            "full 12-row SoC matrix rebuild/rerun not repeated in this "
            "no-RTL-change slice",
        ),
    ),
    Feature(
        "g4_release_gate",
        "G4 release-gate V0-V5 orchestration, counts, skips, manifest proof",
        python_modules=(
            "tests/test_release_manifest.py",
            "tests/test_release_gate_v7.py",
        ),
        scripts=(
            "scripts/release_gate.py",
            "scripts/release_manifest.py",
            "scripts/run_release_gate.sh",
            "scripts/g0_gate.py",
        ),
        gaps=(
            "full strict PASS still requires fresh in-tree simulator/SoC/"
            "Vulkan/gem5 artifacts and pinned submodules",
            "V3/V4/V5 meta rows remain open (full gem5, FPGA/board, CTS)",
        ),
    ),
    Feature(
        "g5_coverage_matrix",
        "G5 structured per-feature positive/negative/combo coverage report",
        python_modules=("tests/test_coverage_matrix.py",),
        scripts=("scripts/coverage_matrix.py",),
        gaps=(
            "category counts are transparent name-derived inventory counts, "
            "not line/branch/toggle structural coverage",
            "optional/opt-in simulator builds and external CTS remain "
            "explicit gaps rather than counted passes",
        ),
    ),
    Feature(
        "isa_emulator_gem5_gate",
        "ISA encoding, emulator/reference model and gem5 architecture gate",
        python_modules=(
            "tests/test_asm_sim.py",
            "tests/test_aisa_v2.py",
            "tests/test_arch_gate.py",
        ),
        ctest_patterns=(r"^(aisa_encoding|spirv_compiler|"
                        r"spirv2aisa_cli|spirv2aisa_rejects_unsupported)$",),
        gaps=(
            "native gem5 L0 gate requires the pinned gem5 binary/toolchain "
            "and is not rebuilt here",
        ),
    ),
    Feature(
        "memory_l1_l2_controller",
        "L1/L2 sector-fill, policy hints, ECC/repair and memory controller",
        python_modules=(
            "tests/test_sector_fill.py",
            "tests/test_mem_policy_hints.py",
            "tests/test_l1_line128.py",
            "tests/test_l2_line128.py",
        ),
        scripts=(
            "tests/l1/run.sh",
            "tests/l1i/run.sh",
            "tests/l2/run.sh",
            "tests/memctl/run.sh",
        ),
        gaps=(
            "full RTL bench reruns require a fresh simulator build; default "
            "contracts are recorded 410/306/1064",
        ),
    ),
    Feature(
        "mmu_iommu_ats",
        "MMU/IOMMU, two-stage, TLB invalidation and ATS/PRI breadth",
        python_modules=(
            "tests/test_mmu_model.py",
            "tests/test_iommu_model.py",
            "tests/test_two_stage_mmu_model.py",
            "tests/test_tlb_invalidation_model.py",
            "tests/test_mcu_shared_mmu_model.py",
            "tests/test_atspr.py",
        ),
        gaps=(
            "bounded local ATS/PRI service, no PCIe TLPs or 48-bit "
            "four-level container",
        ),
    ),
    Feature(
        "coherence_atomics_order",
        "Coherence/IO broadcast, atomics and weak/scoped ordering models",
        python_modules=(
            "tests/test_coh_io_model.py",
            "tests/test_atomics.py",
            "tests/test_litmus.py",
            "tests/test_mem64.py",
            "tests/test_mem128.py",
        ),
        gaps=(
            "weak-memory profile is bounded single-CU and not a production "
            "multi-CU memory model",
        ),
    ),
    Feature(
        "cp_dma_mcu_driver",
        "CP rings, async DMA/DMA queues, MCU firmware, driver/IOCTL and IRQ",
        python_modules=(
            "tests/test_packet_builder.py",
            "tests/test_dma_async.py",
            "tests/test_dma_queues.py",
            "tests/test_copy_engine.py",
            "tests/test_gpu_mcu.py",
            "tests/test_service_split.py",
            "tests/test_multi_vector_irq.py",
            "tests/test_protected_doorbell.py",
            "tests/test_host_regs.py",
        ),
        scripts=(
            "tests/cp/run.sh",
            "tests/cp/run_ctx.sh",
            "tests/cp/run_preempt.sh",
            "tests/cp/run_vm.sh",
            "tests/cp/run_pkt.sh",
            "tests/cp/run_copy.sh",
        ),
        gaps=(
            "full 202-stage MCU/SoC reruns are heavy and not repeated here; "
            "no kernel module/DRM syscall path",
        ),
    ),
    Feature(
        "rop_msaa_graphics",
        "Rasterizer/ROP/MSAA/early-Z/Hi-Z graphics breadth",
        python_modules=(
            "tests/test_rop_model.py",
            "tests/test_rop_wide.py",
            "tests/test_primitive_assembler_model.py",
            "tests/test_rasterizer_model.py",
            "tests/test_overlap.py",
        ),
        ctest_patterns=(
            r"^(rop_v2_host|earlyz_stencil_host|hiz_multi_host|"
            r"earlyz_msaa_host|mrt_host|msaa_pipeline|msaa_stencil_host|"
            r"msaa_breadth_host|graphics_pipeline|dynamic_rendering_host|"
            r"dynamic_rendering_mrt_host|dynamic_rendering_resolve_host|"
            r"sample_shading_host|alpha_coverage_host|centroid_fractional_host|"
            r"msaa_centroid_deriv_host|vary4_host)$",),
        gaps=(
            "RTL graphics demos and full CTest RTL rows require a fresh "
            "Vulkan/simulator build and are opt-in/heavy",
        ),
    ),
    Feature(
        "tmu_texture_astc",
        "TMU/texture cache, ASTC/BC breadth and sampled-image models",
        python_modules=(
            "tests/test_tmu_l0.py",
            "tests/test_tmu_slices.py",
            "tests/test_texmmu.py",
            "tests/test_astc_model.py",
            "tests/test_astc_differential.py",
        ),
        ctest_patterns=(
            r"^(texture_sampling|texture_lod|texture_anisotropy_host|"
            r"texture_astc_host|texture_array_host|texture_cube_host|"
            r"texture_volume_host|texture_bcpartial_host)$",),
        scripts=("tests/tmu/run.sh",),
        gaps=(
            "TMU module bench rebuild is heavy; no full 4-TMU/SM hardware "
            "replication claim",
        ),
    ),
    Feature(
        "vulkan_host_compute_graphics",
        "Vulkan host API, compiler, graphics/compute/storage/descriptor paths",
        python_modules=(
            "tests/test_storage_images_model.py",
            "tests/test_scalar_uniform.py",
            "tests/test_dispatch3d.py",
            "tests/test_scheduler_shell.py",
            "tests/rf/test_rfwave.py",
        ),
        ctest_patterns=(
            r"^(spirv_compiler|spirv2aisa_cli|llvm_compiler|icd_lifetime|"
            r"loader_enumeration|demo_vecadd|demo_saxpy|demo_matmul|"
            r"storage_images|robust_descriptor_host|bda_host|"
            r"copy_commands2_host|copy_commands2_negative_host|"
            r"secondary_commands_host|multi_subpass_host|dispatch3d_host)$",),
        gaps=(
            "host CTests are exercise coverage, not a pinned Khronos-style "
            "conformance result; external dEQP binary remains SKIP",
        ),
    ),
    Feature(
        "vulkan_rtl_sim_rows",
        "Vulkan RTL SimBackend/differential CTest rows",
        ctest_patterns=(
            r"^(demo_vecadd_sim|demo_saxpy_sim|demo_matmul_sim|"
            r"sim_backend_unit|demo_triangle_rtl|demo_cube_rtl|"
            r"derivatives_rtl|demo_textured_cube_rtl|texture_sampling_sim|"
            r"storage_images_rtl|storage_images_r32_rtl|alu64_rtl|mem64_rtl|"
            r"mem128_rtl|atomic64_rtl|preempt_rtl)$",),
        gaps=(
            "RTL CTest rows require a built simulator/Vulkan tree; they are "
            "not all rerun in this no-RTL-change slice",
        ),
    ),
)

FEATURE_BY_NAME = {feature.name: feature for feature in FEATURES}


class MatrixError(RuntimeError):
    """Raised when the coverage inventory contract is not satisfied."""


def _scan_python_tests() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    paths = sorted((ROOT / "tests").glob("test_*.py"))
    paths += sorted((ROOT / "tests").glob("*/test_*.py"))
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        names = re.findall(r"^\s+def\s+(test_\w+)\s*\(", text, re.M)
        out[rel] = [f"{rel}::{name}" for name in sorted(names)]
    return out


def _scan_ctests() -> list[str]:
    path = ROOT / "sw" / "vulkan" / "CMakeLists.txt"
    text = path.read_text(encoding="utf-8", errors="replace")
    return sorted(set(re.findall(r"add_test\(NAME\s+(\S+)", text)))


def classify_test(name: str) -> str:
    leaf = name.rsplit("::", 1)[-1]
    if NEGATIVE_RE.search(leaf):
        return "negative"
    if COMBO_RE.search(leaf):
        return "combo"
    return "positive"


def build_feature_row(feature: Feature, py_tests: dict[str, list[str]],
                      ctests: list[str]) -> dict:
    python_ids: list[str] = []
    missing_modules: list[str] = []
    for module in feature.python_modules:
        if module not in py_tests:
            missing_modules.append(module)
            continue
        python_ids.extend(py_tests[module])
    ctest_ids: list[str] = []
    missing_patterns: list[str] = []
    for pattern in feature.ctest_patterns:
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise MatrixError(
                f"{feature.name}: bad CTest regex {pattern!r}: {exc}") from exc
        matched = sorted(name for name in ctests if regex.search(name))
        if not matched:
            missing_patterns.append(pattern)
        ctest_ids.extend(matched)
    missing_scripts = [
        path for path in feature.scripts if not (ROOT / path).is_file()
    ]
    ids = sorted(set(python_ids + ctest_ids))
    categories = {"positive": [], "negative": [], "combo": []}
    for item in ids:
        categories[classify_test(item)].append(item)
    gaps = [gap.strip() for gap in feature.gaps if gap.strip()]
    if not gaps:
        raise MatrixError(f"{feature.name}: explicit gaps list is empty")
    if not ids:
        raise MatrixError(f"{feature.name}: no tests matched selectors")
    if missing_modules or missing_patterns or missing_scripts:
        raise MatrixError(
            f"{feature.name}: missing selectors modules={missing_modules} "
            f"ctest={missing_patterns} scripts={missing_scripts}")
    return {
        "feature": feature.name,
        "description": feature.description,
        "selectors": {
            "python_modules": list(feature.python_modules),
            "ctest_patterns": list(feature.ctest_patterns),
            "scripts": list(feature.scripts),
        },
        "tests": {
            "total": len(ids),
            "positive": len(categories["positive"]),
            "negative": len(categories["negative"]),
            "combo": len(categories["combo"]),
            "ids": categories,
        },
        "category_gaps": [
            category for category in ("positive", "negative", "combo")
            if not categories[category]
        ],
        "gaps": gaps,
    }


def build_matrix() -> dict:
    py_tests = _scan_python_tests()
    ctests = _scan_ctests()
    rows = [build_feature_row(feature, py_tests, ctests)
            for feature in FEATURES]
    if len({row["feature"] for row in rows}) != len(rows):
        raise MatrixError("duplicate feature name in coverage matrix")
    totals = {
        "features": len(rows),
        "python_test_files": len(py_tests),
        "python_tests_discovered": sum(len(v) for v in py_tests.values()),
        "ctest_rows_discovered": len(ctests),
        "matched_test_entries": sum(row["tests"]["total"] for row in rows),
        "positive": sum(row["tests"]["positive"] for row in rows),
        "negative": sum(row["tests"]["negative"] for row in rows),
        "combo": sum(row["tests"]["combo"] for row in rows),
        "features_with_positive": sum(
            1 for row in rows if row["tests"]["positive"] > 0),
        "features_with_negative": sum(
            1 for row in rows if row["tests"]["negative"] > 0),
        "features_with_combo": sum(
            1 for row in rows if row["tests"]["combo"] > 0),
        "gaps": sum(len(row["gaps"]) for row in rows),
        "missing_selectors": 0,
    }
    matrix = {
        "schema": SCHEMA,
        "method": (
            "inventory report: Python test methods and CTest names matched "
            "by explicit per-feature selectors; categories are name-derived "
            "positive/negative/combo labels (not structural code coverage)"
        ),
        "summary": totals,
        "features": rows,
    }
    matrix["matrix_digest"] = hashlib.sha256(
        json.dumps(matrix, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return matrix


def format_report(matrix: dict) -> None:
    print("feature                      total pos neg combo gaps")
    for row in matrix["features"]:
        t = row["tests"]
        print(f"{row['feature']:28s} {t['total']:5d} "
              f"{t['positive']:3d} {t['negative']:3d} {t['combo']:5d} "
              f"{len(row['gaps']):4d}")
        if row["category_gaps"]:
            print(f"  missing categories: {', '.join(row['category_gaps'])}")
        for gap in row["gaps"]:
            print(f"  gap: {gap}")
    s = matrix["summary"]
    print(f"summary features={s['features']} matched={s['matched_test_entries']} "
          f"positive={s['positive']} negative={s['negative']} "
          f"combo={s['combo']} gaps={s['gaps']} "
          f"missing_selectors={s['missing_selectors']}")
    print(f"digest {matrix['matrix_digest']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="validate selectors/gaps and require a non-empty matrix")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--only", default=None)
    args = ap.parse_args(argv)
    try:
        matrix = build_matrix()
    except MatrixError as exc:
        print(f"FAIL coverage matrix: {exc}", file=sys.stderr)
        return 1
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        unknown = sorted(wanted - set(FEATURE_BY_NAME))
        if unknown:
            print("FAIL unknown feature(s): " + ", ".join(unknown),
                  file=sys.stderr)
            return 1
        matrix = dict(matrix)
        matrix["features"] = [row for row in matrix["features"]
                              if row["feature"] in wanted]
        matrix["summary"] = dict(matrix["summary"])
        matrix["summary"]["features"] = len(matrix["features"])
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(matrix, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    format_report(matrix)
    if args.check and matrix["summary"]["missing_selectors"]:
        return 1
    if args.check and matrix["summary"]["features"] == 0:
        print("FAIL coverage matrix has no features", file=sys.stderr)
        return 1
    print("PASS coverage matrix "
          f"({matrix['summary']['features']} features, "
          f"{matrix['summary']['gaps']} explicit gaps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
