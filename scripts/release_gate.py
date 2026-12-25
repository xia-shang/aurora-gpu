#!/usr/bin/env python3
"""Aurora G8.1 release/verification gate driver.

This is the implementation behind ``scripts/run_release_gate.sh``.  It does
three things:

1. runs the G0 matrix (or reuses an existing G0 manifest) with
   ``scripts/g0_gate.py``;
2. adds the release-only rows that G0 does not own: the split host/RTL Vulkan
   CTest runs, the explicit LLVM-compiler gate, the litmus outcome-set gate,
   the G3/L2 RTL slices, the gem5 L0 architecture gate and the level meta rows
   for V3/V4/V5;
3. writes ``build/release/<UTC timestamp>/manifest.json`` with a V0–V5 level
   mapping, per-row PASS/FAIL/SKIP, expected-count checks and artifact
   provenance.

The default run is deliberately non-destructive and never rebuilds:

* no build steps run; the GPU firmware is treated as an artifact (the MCU row
  uses ``--skip-build`` unless ``--build-firmware`` is passed);
* stale artifacts are **not** counted as evidence.  The row is a SKIP with the
  stale path, its mtime and the commit it predates.  ``--run-stale`` executes
  such rows for diagnosis but still records them as SKIP;
* the two ~15 min RTL graphics demos (triangle/cube) are **required** rows and
  run whenever `build/obj_dir/aurora_sim` is present;
* the standalone module testbenches rebuild RTL and are SKIP unless
  ``--module-tbs`` is passed;
* no dEQP-VK binary is downloaded.  The tracked subset runs only when the
  operator supplies ``DEQP_VK_BIN``; otherwise the rows are SKIPs that point at
  ``docs/17-conformance.md``.  A SKIP is never a pass;
* legacy tensor/LLM/MMA/cooperative-matrix rows are listed as ``legacy`` and
  excluded from the required denominator and from ``--strict``.

``--strict`` turns every non-legacy SKIP (including in-suite skipped Python
tests, the optional rows and the meta rows) into a failure.  A strict release
run therefore needs fresh in-tree artifacts, the pinned submodules and a system
that can build the optional rows.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import g0_gate  # noqa: E402  (same tree; reuses the G0 artifact/tool helpers)

SCHEMA = "aurora-release-manifest/1"
LEVELS = ("V0", "V1", "V2", "V3", "V4", "V5")

# G0 rows that the release gate replaces with a more precise row.
G0_REPLACED = {"python-suite", "vulkan-ctest", "gem5-arch-gate"}

LEVEL_SCOPE = {
    "V0": "unit/block testbenches: Python ISA suite, libaurora, module TBs",
    "V1": "subsystems: CU/L2/MMU/IOMMU/CP/ROP/TMU interaction and ordering",
    "V2": "SoC full-system RTL: CPU+GPU+firmware workload/fault matrix",
    "V3": "calibrated gem5 timing model (L0 architecture gate is not V3)",
    "V4": "FPGA/emulation: synthesis, timing, board soak",
    "V5": "Vulkan 1.3 graphics + general-compute CTS subset, validation layers",
}

LEVEL_MISSING = {
    "V0": [
        "module-level Verilator TBs are opt-in (--module-tbs) and not part of "
        "the default release run",
        "no formal properties checked in",
        "coverage disabled (VM_COVERAGE=0)",
        "ALU/FPU, LSU/coalescer random, L1I/L1D, L2 and scheduler/RF benches",
    ],
    "V1": [
        "CU pipeline, L2 and IOMMU/TMU subsystem TBs",
        "constrained-random and formal",
        "RTL memory-model litmus (MEMBAR is a no-op in RTL)",
    ],
    "V2": [
        "full-system UMA/DRAM and IOMMU",
        "contexts/preemption in the full SoC workload matrix",
        "AXI/ECC/IOMMU/hang fault injection",
        "24 h soak",
    ],
    "V3": [
        "L1/L2 timing model",
        "calibration report model vN <-> RTL commit and a held-out error table",
        "no calibrated timing number is claimed",
    ],
    "V4": [
        "synthesis target, FPGA flow, bitstream, frequency/utilization/power",
        "24 h board soak",
    ],
    "V5": [
        "tracked dEQP-VK Vulkan 1.3 graphics + general-compute subset with an "
        "expected-failure list",
        "validation-layer run (errors as failures)",
        "RTL graphics/texture/MSAA coverage beyond the current ICD demos",
    ],
}

# Extra per-artifact files whose mtime is checked in addition to the primary
# marker file.  A fresh CTestTestfile with a stale library is still stale.
ARTIFACT_FILES = {
    "sim": ["obj_dir/aurora_sim"],
    "vulkan": [
        "vulkan/libvulkan_aurora.so",
        "vulkan/test_llvm_compiler",
    ],
    "soc_sim": ["soc_obj/aurora_soc_sim"],
    "soc_fw": ["soc/soc_firmware.bin", "soc/soc_shared_reduce.bin"],
    "soc_ring": ["soc/soc_ring.bin"],
    "soc_mmu": ["soc/soc_mmu.bin"],
    "gpu_fw": ["gpu-fw/gpu_fw.bin"],
}

ARTIFACT_SOURCES = {
    **{k: v["sources"] for k, v in g0_gate.ARTIFACTS.items()},
}


# ---------------------------------------------------------------------------
# small helpers


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path, max_size: int | None = 128 * 1024 * 1024) -> str | None:
    if not path.is_file():
        return None
    if max_size is not None and path.stat().st_size > max_size:
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def int_auto(text: str) -> int:
    return int(text, 0)


def commit_ts_for(sources: list[str]) -> int | None:
    out = g0_gate.git("log", "-1", "--format=%ct", "--", *sources)
    return int(out) if out else None


def file_meta(path: Path, commit_ts: int | None) -> dict:
    info = {
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": None,
        "mtime_utc": None,
        "sha256": None,
        "stale": False,
    }
    if path.is_file():
        st = path.stat()
        info["size_bytes"] = st.st_size
        info["mtime_utc"] = iso(dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc))
        info["sha256"] = sha256(path)
        if commit_ts is not None:
            info["stale"] = st.st_mtime < commit_ts
    return info


def artifact_meta(build_dir: Path, key: str, commit_ts: int) -> dict:
    info = g0_gate.artifact_meta(build_dir, key, commit_ts, {})
    cts = commit_ts_for(ARTIFACT_SOURCES[key])
    extra = []
    stale = info["stale"]
    for rel in ARTIFACT_FILES.get(key, []):
        meta = file_meta(build_dir / rel, cts)
        extra.append(meta)
        stale = stale or bool(meta["stale"])
    if info["path"]:
        p = Path(info["path"])
        p = p if p.is_absolute() else ROOT / p
        info["external"] = not p.resolve().is_relative_to(ROOT)
    else:
        info["external"] = False
    info["files"] = extra
    info["stale"] = stale
    return info


def gem5_artifact(opt: Path | None, commit_ts: int) -> dict:
    sub_path = g0_gate.git("ls-tree", "HEAD", "thirdparty/gem5")
    sub_sha = None
    if sub_path:
        parts = sub_path.split()
        if len(parts) >= 3:
            sub_sha = parts[2]
    src_head = None
    src = ROOT / "thirdparty" / "gem5"
    if (src / ".git").exists():
        src_head = g0_gate.git("-C", str(src), "rev-parse", "HEAD")
    info = {
        "key": "gem5_opt",
        "path": str(opt) if opt else None,
        "exists": bool(opt and opt.is_file()),
        "size_bytes": None,
        "mtime_utc": None,
        "sha256": None,
        "stale": False,
        "stale_against": None,
        "external": bool(opt and not opt.is_relative_to(ROOT)),
        "submodule_sha": sub_sha,
        "submodule_checked_out": src_head is not None,
        "source_head": src_head,
        "files": [],
    }
    if opt and opt.is_file():
        st = opt.stat()
        info["size_bytes"] = st.st_size
        info["mtime_utc"] = iso(dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc))
        # gem5.opt is ~1.1 GiB; hash it anyway so the external tool is
        # identified by content, not only by mtime/size.
        info["sha256"] = sha256(opt, max_size=None)
        info["files"] = [file_meta(opt, commit_ts)]
        info["files"][0]["sha256"] = info["sha256"]
        info["stale"] = st.st_mtime < commit_ts
        info["stale_against"] = {
            "sha": g0_gate.git("log", "-1", "--format=%H", "--", "thirdparty/gem5"),
            "commit_mtime_utc": iso(
                dt.datetime.fromtimestamp(commit_ts, dt.timezone.utc)
            ),
        }
    return info


# ---------------------------------------------------------------------------
# rows


@dataclass
class Spec:
    id: str
    title: str
    levels: tuple[str, ...]
    cmd: str | None = None
    g0_key: str | None = None
    requires: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    timeout: int = 900
    kind: str = "core"  # core | slow | optional | meta
    parse: tuple = ()
    collect: tuple = ()
    note: tuple = ()
    skip_markers: tuple = ()
    skip_return_codes: tuple = ()
    expect: dict = field(default_factory=dict)
    expect_min: dict = field(default_factory=dict)
    expect_text: tuple[str, ...] = ()
    expect_regex: tuple[tuple[str, str], ...] = ()
    forbid_regex: tuple[tuple[str, str], ...] = ()
    allow_skips: int | None = None
    sub_skips_note: str | None = None
    informational: bool = False
    reason: str | None = None


def spec_from_g0(base: dict, key: str, levels: tuple[str, ...], **overrides) -> Spec:
    s = base[key]
    values = dict(
        title=s.title,
        cmd=s.cmd,
        g0_key=key,
        requires=tuple(s.requires),
        tools=tuple(s.tools),
        timeout=s.timeout,
        kind=s.kind,
        parse=tuple(s.parse or ()),
        collect=tuple(s.collect or ()),
        note=tuple(s.note or ()),
        skip_markers=tuple(s.skip_markers or ()),
    )
    values.update(overrides)
    return Spec(key, levels=levels, **values)


def build_specs(args: argparse.Namespace) -> tuple[list[Spec], dict]:
    base = {s.key: s for s in g0_gate.build_steps(False)}
    py = '"$G0_PYTHON"'
    specs: list[Spec] = []

    py_modules = (
        'MODULES=(); for f in tests/test_*.py; do '
        'b="$(basename "$f" .py)"; '
        'case "$b" in test_mma_model) continue ;; esac; '
        'MODULES+=("tests.$b"); done; '
        'for d in tests/*/; do [ -f "${d}__init__.py" ] || continue; '
        'pkg="$(basename "$d")"; '
        'for f in "${d}"test_*.py; do [ -f "$f" ] || continue; '
        'b="$(basename "$f" .py)"; '
        'case "$b" in test_mma_model) continue ;; esac; '
        'MODULES+=("tests.$pkg.$b"); done; done; '
        '"$G0_PYTHON" -m unittest "${MODULES[@]}"'
    )
    specs.append(Spec(
        "python-suite", "Python ISA/emulator/model suite (legacy MMA excluded)",
        ("V0",),
        cmd=py_modules,
        timeout=900,
        parse=(
            ("tests", r"Ran (\d+) tests", int),
            ("failures", r"failures=(\d+)", int),
            ("errors", r"errors=(\d+)", int),
            ("skipped", r"skipped=(\d+)", int),
        ),
        expect={"tests": 1271},
        expect_text=("OK",),
        allow_skips=0,
        sub_skips_note="the legacy MMA model suite (tests/test_mma_model.py) "
                       "is excluded from the required denominator",
    ))
    specs.append(Spec(
        "release-bundle",
        "Deterministic source/document/licence release bundle, canonical "
        "manifest and reproducible archive digests verified twice "
        "(skips on a dirty worktree)",
        ("V5",),
        cmd=('python3 scripts/release_manifest.py bundle '
             '--out-dir "$OUT/release-bundle" '
             '--archive "$OUT/release-bundle.tar" '
             '--verify-twice --skip-if-dirty'),
        timeout=300,
        skip_return_codes=(77,),
        skip_markers=("RELEASE-BUNDLE: SKIP",),
        parse=(
            ("files", r"release bundle: .*\((\d+) files", int),
            ("archive_entries", r"bundle archive: sha256=[^ ]+ entries=(\d+)",
             int),
        ),
        expect_min={"files": 1, "archive_entries": 2},
        expect_text=("bundle archive: sha256=", "manifest_sha256="),
    ))
    specs.append(spec_from_g0(
        base, "libaurora-unit", ("V0",),
        expect={"checks": 415},
    ))
    specs.append(Spec(
        "litmus-emulator", "Litmus outcome-set gate on the reference emulator",
        ("V1",),
        cmd="tests/litmus/run_litmus.sh",
        timeout=600,
        parse=(("variants", r"PASS: (\d+) litmus variants", int),),
        expect={"variants": 54},
        note=(("scope", r"(PASS: \d+ litmus variants[^\n]*)"),),
    ))
    specs.append(Spec(
        "vulkan-ctest-host",
        "Vulkan CTest: host API + general-compute entries (12; graphics, RTL "
        "and legacy tensor entries excluded)",
        ("V5",),
        cmd='ctest --test-dir "$BUILD/vulkan" --output-on-failure -R '
            '"^(aisa_encoding|spirv_compiler|spirv2aisa_cli|'
            'spirv2aisa_rejects_unsupported|llvm_compiler|icd_lifetime|'
            'loader_enumeration|demo_vecadd|demo_saxpy|demo_matmul|'
            'divergence_structure|api_trace)$"',
        requires=("vulkan",),
        tools=("ctest",),
        timeout=900,
        parse=(
            ("total", r"out of (\d+)\n", int),
            ("percent_passed", r"(\d+)% tests passed", int),
        ),
        expect={"total": 12, "percent_passed": 100},
        expect_text=("100% tests passed",),
    ))
    specs.append(Spec(
        "vulkan-ctest-graphics",
        "Vulkan CTest: required host graphics/texture/MSAA entries (7)",
        ("V5",),
        cmd='ctest --test-dir "$BUILD/vulkan" --output-on-failure -R '
            '"^(graphics_pipeline|msaa_pipeline|texture_sampling|'
            'demo_triangle|demo_cube|demo_textured_cube|demo_msaa)$"',
        requires=("vulkan",),
        tools=("ctest",),
        timeout=1800,
        parse=(
            ("total", r"out of (\d+)\n", int),
            ("percent_passed", r"(\d+)% tests passed", int),
        ),
        expect={"total": 7, "percent_passed": 100},
        expect_text=("100% tests passed",),
    ))
    specs.append(Spec(
        "vulkan-ctest-rtl",
        "Vulkan CTest: required RTL SimBackend compute/graphics/TMU entries (9)",
        ("V5",),
        cmd='ctest --test-dir "$BUILD/vulkan" --output-on-failure -R '
            '"^(demo_vecadd_sim|demo_saxpy_sim|demo_matmul_sim|'
            'sim_backend_unit|demo_triangle_rtl|demo_cube_rtl|'
            'derivatives_rtl|demo_textured_cube_rtl|texture_sampling_sim)$"',
        requires=("vulkan", "sim"),
        tools=("ctest",),
        timeout=3600,
        parse=(
            ("total", r"out of (\d+)\n", int),
            ("percent_passed", r"(\d+)% tests passed", int),
        ),
        expect={"total": 9, "percent_passed": 100},
        expect_text=("100% tests passed",),
    ))
    specs.append(Spec(
        "llvm-compiler",
        "LLVM-only compiler CTest gate (4 tests; a skipped llvm_compiler is "
        "not a pass)",
        ("V5",),
        cmd='ctest --test-dir "$BUILD/vulkan" --output-on-failure -R '
            '"^(llvm_compiler|spirv_compiler|spirv2aisa_cli|'
            'spirv2aisa_rejects_unsupported)$"',
        requires=("vulkan",),
        tools=("ctest",),
        timeout=900,
        parse=(
            ("total", r"out of (\d+)\n", int),
            ("percent_passed", r"(\d+)% tests passed", int),
        ),
        expect={"total": 4, "percent_passed": 100},
        expect_text=("100% tests passed",),
        expect_regex=(("llvm_compiler_passed", r"llvm_compiler\s+\.*\s*Passed"),),
        forbid_regex=(("llvm_compiler_skipped", r"llvm_compiler.*Skipped"),),
    ))
    specs.append(spec_from_g0(
        base, "libaurora-integration", ("V2",),
        expect={"checks": 109},
    ))
    specs.append(spec_from_g0(
        base, "rtl-vecadd", ("V2",),
        expect={"words": 32},
    ))
    specs.append(spec_from_g0(
        base, "rtl-atomics", ("V1", "V2"),
        expect={"words": 1344},
    ))
    specs.append(spec_from_g0(
        base, "rtl-coalesce", ("V1", "V2"),
        expect={"kernels": 7},
    ))
    specs.append(spec_from_g0(
        base, "rtl-mcu", ("V1", "V2"),
        tools=("riscv64-unknown-elf-gcc",) if args.build_firmware else (),
        expect={"stages": 48},
        cmd=(
            f'{py} tests/run_gpu_mcu_sim.py --sim "$SIM"'
            + ("" if args.build_firmware else " --skip-build")
        ),
    ))
    specs.append(Spec(
        "g3-rtl", "G3 two-warp scoreboard, shared-bank and divergence RTL slice",
        ("V2",),
        cmd=f'{py} tests/run_g3_sim.py --sim "$SIM"',
        requires=("sim",),
        timeout=1800,
        parse=(
            ("cycles_dual", r"g3_warp_dual \((\d+) cycles\)", int),
            ("cycles_bank", r"g3_smem_bank \((\d+) cycles\)", int),
            ("cycles_divergence", r"g3_divergence \((\d+) cycles\)", int),
            ("cycles_divergence_peel",
             r"g3_divergence_peel \((\d+) cycles\)", int),
        ),
        expect_text=("PASS G3 RTL slice",),
    ))
    specs.append(Spec(
        "random-isa", "G8.2 seeded random ISA differential (ALU/SETP/MISC)",
        ("V0", "V2"),
        cmd=(f'{py} tests/random_isa/run_random_isa.py --sim "$SIM" '
             "--seeds 32 --instructions 200"),
        requires=("sim",),
        timeout=1800,
        parse=(("seeds", r"PASS random int ISA differential: (\d+) seeds", int),),
        expect={"seeds": 32},
        expect_text=("all register/predicate words match",),
    ))
    specs.append(Spec(
        "random-isa-fp", "G8.2 seeded random FP32 differential (finite normals)",
        ("V0", "V2"),
        cmd=(f'{py} tests/random_isa/run_random_isa.py --sim "$SIM" '
             "--seeds 32 --instructions 200 --kind fp"),
        requires=("sim",),
        timeout=1800,
        parse=(("seeds", r"PASS random fp ISA differential: (\d+) seeds", int),),
        expect={"seeds": 32},
        expect_text=("all register/predicate words match",),
    ))
    specs.append(Spec(
        "random-isa-mem", "G8.2c seeded random global-memory differential "
        "(LDG/STG U32/S32)",
        ("V0", "V2"),
        cmd=(f'{py} tests/random_isa/run_random_isa.py --sim "$SIM" '
             "--seeds 32 --instructions 200 --kind mem"),
        requires=("sim",),
        timeout=3600,
        parse=(("seeds", r"PASS random mem ISA differential: (\d+) seeds", int),),
        expect={"seeds": 32},
        expect_text=("all register/predicate and memory words match",),
    ))
    specs.append(Spec(
        "l2-rtl", "G4/L2 integration RTL differential",        ("V2",),
        cmd=f'{py} tests/run_l2_sim.py --sim "$SIM"',
        requires=("sim",),
        timeout=1200,
        parse=(("kernels", r"PASS L2 integration: (\d+) kernels", int),),
        expect={"kernels": 7},
        expect_text=("PASS L2 integration",),
    ))
    specs.append(spec_from_g0(
        base, "rtl-triangle", ("V2",),
        kind="core",
        expect={"pixels": 16384},
    ))
    specs.append(spec_from_g0(
        base, "rtl-cube", ("V2",),
        kind="core",
        expect={"pixels": 16384},
    ))
    specs.append(Spec(
        "rtl-tex",
        "RTL texture unit differential (TEX/TLD vs the fixed-point model)",
        ("V1", "V2"),
        cmd=f'{py} tests/run_tex_sim.py --sim "$SIM"',
        requires=("sim",),
        timeout=900,
        parse=(("positive", r"tex-sim summary: (\d+) positive cases exact", int),),
        expect={"positive": 5},
        expect_text=("tex-sim summary: 5 positive cases exact, 3 fault cases",),
    ))
    specs.append(Spec(
        "tmu-unit",
        "RTL texture-unit and texture-cache module TBs (tests/tmu/run.sh)",
        ("V0", "V1"),
        cmd="tests/tmu/run.sh",
        tools=("sbt", "verilator"),
        timeout=3600,
        expect_text=("tmu-tb summary:", "cache-tb summary:"),
    ))
    for key in ("soc-default", "soc-ring", "soc-mmu"):
        specs.append(spec_from_g0(
            base, key, ("V2",),
            expect_min={"cycles": 1},
            expect_text=("soc_tb: PASS",),
        ))
    specs.append(Spec(
        "soc-shared-rtl",
        "SoC V2 boundary shared-memory barrier reduction full-system RTL row "
        "(legacy-shared; 8 evidence + 1 output word, SKIP when absent)",
        ("V2",),
        cmd=('if [ ! -f "$BUILD/soc/soc_shared_reduce.bin" ]; then '
             'msg="SOC SHARED"; '
             'echo "$msg SKIP missing build/soc/soc_shared_reduce.bin"; '
             'exit 77; fi; '
             f'{py} tests/soc/run_matrix.py --only legacy-shared '
             '--sim "$SOC_SIM" --firmware-dir "$BUILD/soc" '
             '--json "$OUT/soc-shared/matrix.json" '
             '--log-dir "$OUT/soc-shared/logs" && '
             f'{py} tests/soc/run_matrix.py '
             '--verify-summary "$OUT/soc-shared/matrix.json"'),
        requires=("soc_sim", "soc_fw"),
        timeout=900,
        skip_return_codes=(77,),
        skip_markers=("SOC SHARED SKIP",),
        parse=(
            ("rows", r"SOC MATRIX PASS rows=(\d+)", int),
            ("total_cycles", r"SOC MATRIX PASS rows=\d+ total_cycles=(\d+)", int),
            ("total_words", r"SOC MATRIX PASS rows=\d+ total_cycles=\d+ "
                            r"total_words=(\d+)", int),
        ),
        expect={"rows": 1},
        expect_min={"total_cycles": 1, "total_words": 9},
        expect_text=("PASS legacy-shared", "SOC MATRIX SUMMARY PASS rows=1"),
        collect=("build/release/*/soc-shared/matrix.json",),
    ))
    specs.append(Spec(
        "gem5-arch-gate", "gem5 architecture gate L0 (32 golden vectors)",
        ("V3",),
        cmd='OUTDIR="$OUT/gem5" "$ROOT/thirdparty/aurora-gem5/tests/run_arch_gate.sh"',
        requires=("gem5_opt",),
        tools=("riscv64-unknown-elf-gcc",),
        timeout=3000,
        parse=(("vectors", r"GATE PASS all (0x[0-9a-fA-F]+|\d+) vectors", int_auto),),
        expect={"vectors": 32},
        expect_text=("PASS: gem5 architecture gate",),
    ))
    specs.append(Spec(
        "timing-v7-trace",
        "Offline v7 gem5-style event-queue trace/replay integration",
        ("V3",),
        cmd=("python3 thirdparty/aurora-gem5/tests/timing_v7.py "
             "--baseline thirdparty/aurora-gem5/tests/timing_baseline_v7.json"),
        timeout=300,
        expect_text=("PASS: v7 gem5-style event-queue trace/replay integration",
                     "gem5 adapter checks="),
    ))
    specs.append(Spec(
        "calibration-v7",
        "Offline v7 cross-engine calibration/holdout annotations and bounds",
        ("V3",),
        cmd=("python3 thirdparty/aurora-gem5/tests/calibration_v7.py "
             "--strict"),
        timeout=300,
        expect_text=("PASS: v7 calibration/holdout report",),
    ))
    specs.append(Spec(
        "soc-portable-matrix",
        "Host-side SoC V2 portable/board/fault/24h-plan/FPGA-lint contracts",
        ("V2",),
        cmd=('python3 tests/soc/run_portable.py --json "$OUT/portable_matrix.json" '
             '--log-dir "$OUT/portable_logs"'),
        timeout=120,
        parse=(("rows", r"PORTABLE MATRIX PASS rows=(\d+)", int),),
        expect={"rows": 5},
        expect_text=("PORTABLE MATRIX PASS",),
    ))
    specs.append(Spec(
        "coverage-matrix",
        "Structured per-feature positive/negative/combo coverage/gap report",
        ("V0", "V5"),
        cmd=('python3 scripts/coverage_matrix.py --check '
             '--json-out "$OUT/coverage-matrix.json"'),
        timeout=120,
        parse=(("features", r"PASS coverage matrix \((\d+) features,", int),),
        expect={"features": 14},
        expect_text=("PASS coverage matrix",),
    ))
    specs.append(Spec(
        "module-tbs",
        "Standalone module Verilator TBs (SharedMem, MMU, ROP, CP, CP contexts); "
        "opt-in, rebuilds RTL",
        ("V1",),
        cmd="python3 tests/atomics/run_smem.py && "
            "python3 tests/mmu/run_mmu.py && "
            "python3 tests/rop/run_rop.py && "
            "tests/cp/run.sh && tests/cp/run_ctx.sh",
        tools=("sbt", "verilator"),
        timeout=5400,
        kind="optional",
        expect_text=("PASS",),
        informational=True,
        reason="module TBs rebuild RTL; pass --module-tbs to include them",
    ))
    # Legacy tensor/LLM/MMA assets are kept visible but are explicitly not
    # part of the graphics+general-compute release denominator (docs/21).
    specs.append(Spec(
        "python-suite-legacy-mma",
        "Legacy MMA model/coopmat suite (out of scope; not a release row)",
        ("V0",),
        kind="legacy",
        informational=True,
        reason="legacy tensor/MMA path: excluded from the required Python "
               "denominator and from the graphics GPU product scope (docs/21)",
    ))
    specs.append(Spec(
        "vulkan-ctest-legacy",
        "Legacy LLM/cooperative-matrix CTest entries (llm_extensions, "
        "coopmat_lowering, demo_llm, demo_coopmat)",
        ("V5",),
        kind="legacy",
        informational=True,
        reason="legacy LLM/cooperative-matrix CTest entries: out of scope and "
               "excluded from the required Vulkan CTest denominator (docs/21)",
    ))
    specs.append(Spec(
        "g5-mma-system",
        "Legacy G5 MMA-enabled system differential (out of scope; not run)",
        ("V2", "V5"),
        kind="legacy",
        informational=True,
        reason="legacy tensor/MMA system path: out of scope; no MMA build is "
               "required for the graphics GPU (docs/21)",
    ))
    specs.append(Spec(
        "v3-calibrated-timing", "V3 calibrated gem5 timing model", ("V3",),
        kind="meta",
        reason="partial: g8timing-v2 refit on the current RTL (8 fit "
               "kernels, worst 7.7%) and a 5-kernel held-out validation "
               "(4 PASS / 1 WARN / 0 FAIL, MAPE 6.7%, worst -14.2%); "
               "g8timing-v3 queued hierarchy (8-kernel fit worst 7.9%, "
               "held-out worst -13.2%); g8timing-v4-breadth offline model "
               "over recorded L2/controller/sector-fill/atomic/COPY/TMU/ROP/"
               "RF tables (L2 fit MAPE 1.35% / held-out 3.15%, TMU held-out "
               "worst -4.80%, exact contract checks); g8timing-v5-structural "
               "offline discrete-event hierarchy (L2 burst fit MAPE 0.88% / "
               "held-out exact, peak-outstanding exact, controller contract "
               "exact, deterministic synthetic L1/L2-bank-MSHR/controller/DRAM "
               "trace); g8timing-v6-integrated offline engine/CQ event "
               "ordering, recorded-trace replay (749 cycles/523 events) and "
               "16-seed deterministic sweep with MSHR-waiter fix. V3 stays "
               "open on a full gem5 cache event hierarchy/integration, "
               "coherence/write-back DRAM protocol, bank-aware shared timing "
               "(the RTL probe is observational), divergent-branch coverage, "
               "direction checks and the wider coverage matrix "
               "(docs/10 sections 5.4-5.12); tests/gem5/run_external_record.py "
               "records the explicit deferred-external integration scope and "
               "exits 77 without a built/wired gem5",
    ))
    specs.append(Spec(
        "fpga-emulation", "V4 FPGA/emulation feasibility trial", ("V4",),
        kind="meta",
        reason="external-blocked: no synthesis/place-and-route toolchain or "
               "FPGA board supplied; tests/fpga/run_fpga_trial.py records the "
               "portable SoC/RTL constraints audit, 5-item resource/flow "
               "requirements/missing list and 6-item gap list; no synthesis, "
               "bitstream, timing, power or board-soak evidence",
    ))
    specs.append(Spec(
        "deqp-vk-api",
        "V5 dEQP-VK tracked API/general-compute subset (host RefBackend); "
        "SKIP without user-supplied DEQP_VK_BIN (optional SHA-256 pin)",
        ("V5",),
        cmd=(f'{py} tests/cts/run_cts.py --backend host '
             '--icd "$BUILD/vulkan/aurora_icd.x86_64.json" '
             '--out "$OUT/cts-api"'),
        requires=("vulkan",),
        timeout=7200,
        skip_return_codes=(77,),
        skip_markers=("CTS: SKIP",),
        parse=(
            ("selected", r"CTS: (?:PASS|FAIL) selected=(\d+)", int),
            ("passed", r"CTS: (?:PASS|FAIL) .*?passed=(\d+)", int),
        ),
        expect={"selected": 357},
        expect_min={"passed": 1},
        expect_text=("CTS: PASS",),
        collect=("build/release/*/cts-api/report.json",),
    ))
    specs.append(Spec(
        "deqp-vk-sim",
        "V5 dEQP-VK tracked graphics/compute subset (RTL SimBackend); SKIP "
        "without DEQP_VK_BIN/aurora_sim (optional SHA-256 pin)",
        ("V5",),
        cmd=(f'{py} tests/cts/run_cts.py --backend sim '
             '--sim "$SIM" '
             '--icd "$BUILD/vulkan/aurora_icd.x86_64.json" '
             '--out "$OUT/cts-sim"'),
        requires=("vulkan", "sim"),
        timeout=7200,
        skip_return_codes=(77,),
        skip_markers=("CTS: SKIP",),
        parse=(
            ("selected", r"CTS: (?:PASS|FAIL) selected=(\d+)", int),
            ("passed", r"CTS: (?:PASS|FAIL) .*?passed=(\d+)", int),
        ),
        expect={"selected": 21},
        expect_min={"passed": 1},
        expect_text=("CTS: PASS",),
        collect=("build/release/*/cts-sim/report.json",),
    ))
    return specs, base


# ---------------------------------------------------------------------------
# runner


def run_row(spec: Spec, env: dict, out_dir: Path, seq: int) -> dict:
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{seq:02d}-{spec.id}.log"
    entry = {
        "id": spec.id,
        "title": spec.title,
        "levels": list(spec.levels),
        "kind": spec.kind,
        "informational": spec.informational,
        "status": "SKIP",
        "observed_status": None,
        "command": spec.cmd,
        "requires": list(spec.requires),
        "timeout_s": spec.timeout,
        "started_utc": None,
        "finished_utc": None,
        "duration_s": None,
        "exit_code": None,
        "log": str(log_path),
        "counts": {},
        "notes": [],
        "reason": None,
        "artifacts": [],
        "count_check": None,
        "sub_skips": 0,
    }
    started = utc_now()
    entry["started_utc"] = iso(started)
    t0 = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"# step: {spec.id}\n# command: {spec.cmd}\n")
        log.write(f"# cwd: {ROOT}\n# timeout_s: {spec.timeout}\n")
        log.write(f"# started: {entry['started_utc']}\n\n")
        log.flush()
        proc = subprocess.Popen(
            ["bash", "-c", "set -o pipefail\n" + (spec.cmd or "")],
            cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, text=True,
        )
        timed_out = False
        try:
            rc = proc.wait(timeout=spec.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = proc.wait()
            log.write(f"\n[release] TIMEOUT after {spec.timeout}s; process group killed\n")
        duration = round(time.monotonic() - t0, 2)
        log.write(f"\n[release] exit={rc} duration={duration}s\n")

    entry["duration_s"] = duration
    entry["finished_utc"] = iso(utc_now())
    entry["exit_code"] = rc
    text = log_path.read_text(errors="replace")[-2_000_000:]
    entry["counts"] = g0_gate.parse_counts(spec.parse, text)
    if spec.note:
        for name, pattern in spec.note:
            m = re.search(pattern, text)
            if m:
                entry["notes"].append(f"{name}={m.group(1)}")

    artifact_dir = out_dir / "artifacts"
    for pattern in spec.collect:
        for src in sorted(ROOT.glob(pattern)):
            if not src.is_file():
                continue
            artifact_dir.mkdir(parents=True, exist_ok=True)
            dst = artifact_dir / src.name
            try:
                shutil.copy2(src, dst)
                entry["artifacts"].append(str(dst.relative_to(out_dir)))
            except OSError:
                pass

    entry["status"] = "SKIP" if (timed_out or rc in spec.skip_return_codes) else (
        "PASS" if rc == 0 else "FAIL")
    marker = next((m for m in spec.skip_markers if m in text), None)
    if timed_out:
        entry["reason"] = f"timeout after {spec.timeout}s"
    elif rc != 0 and rc not in spec.skip_return_codes:
        entry["reason"] = f"exit code {rc}"
    elif marker:
        reason_lines = [line.strip() for line in text.splitlines()
                        if marker in line]
        entry["reason"] = reason_lines[-1] if reason_lines else marker
        if entry["status"] != "SKIP":
            entry["status"] = "SKIP"
    return entry


def skip_category(spec: Spec, reason: str) -> str:
    """Stable machine-readable reason category for every SKIP row."""
    text = (reason or "").lower()
    if spec.kind == "legacy":
        return "legacy_excluded"
    if spec.kind == "meta":
        return "meta_open"
    if "not selected by --only" in text:
        return "not_selected"
    if "not included in the g0 sub-run" in text:
        return "g0_not_included"
    if "slow rtl row" in text:
        return "slow_opt_in"
    if "opt-in heavy row" in text or "module-tbs" in text:
        return "opt_in"
    if "count contract:" in text:
        return "count_contract"
    if "outside this worktree" in text:
        return "external_artifact"
    if "missing artifact" in text:
        return "artifact_missing"
    if "stale artifact" in text:
        return "artifact_stale"
    if "missing tool" in text:
        return "missing_tool"
    if "strict:" in text:
        return "strict_policy"
    return "other"


def skip_category_by_reason(entry: dict) -> str:
    """Classify a SKIP entry after late stale/strict status rewrites."""
    reason = (entry.get("reason") or "").lower()
    if entry.get("kind") == "legacy":
        return "legacy_excluded"
    if entry.get("kind") == "meta":
        return "meta_open"
    if "not selected by --only" in reason:
        return "not_selected"
    if "not included in the g0 sub-run" in reason:
        return "g0_not_included"
    if "slow rtl row" in reason:
        return "slow_opt_in"
    if "opt-in heavy row" in reason or "module-tbs" in reason:
        return "opt_in"
    if "count contract:" in reason:
        return "count_contract"
    if "outside this worktree" in reason:
        return "external_artifact"
    if "missing artifact" in reason:
        return "artifact_missing"
    if "stale artifact" in reason:
        return "artifact_stale"
    if "missing tool" in reason:
        return "missing_tool"
    if "strict:" in reason:
        return "strict_policy"
    return "other"


def skip_entry(spec: Spec, reason: str) -> dict:
    return {
        "id": spec.id,
        "title": spec.title,
        "levels": list(spec.levels),
        "kind": spec.kind,
        "informational": spec.informational,
        "status": "SKIP",
        "observed_status": None,
        "command": spec.cmd,
        "requires": list(spec.requires),
        "timeout_s": spec.timeout,
        "started_utc": None,
        "finished_utc": None,
        "duration_s": None,
        "exit_code": None,
        "log": None,
        "counts": {},
        "notes": [],
        "reason": reason,
        "skip_category": skip_category(spec, reason),
        "artifacts": [],
        "count_check": None,
        "sub_skips": 0,
    }


def convert_g0(spec: Spec, g0_entry: dict, g0_dir: Path) -> dict:
    log = g0_entry.get("log")
    log_path = str((g0_dir / log).resolve()) if log else None
    status = g0_entry.get("status", "SKIP")
    reason = g0_entry.get("reason")
    return {
        "id": spec.id,
        "title": spec.title,
        "levels": list(spec.levels),
        "kind": spec.kind,
        "informational": spec.informational,
        "status": status,
        "observed_status": None,
        "command": g0_entry.get("command", spec.cmd),
        "requires": list(spec.requires),
        "timeout_s": g0_entry.get("timeout_s"),
        "started_utc": g0_entry.get("started_utc"),
        "finished_utc": g0_entry.get("finished_utc"),
        "duration_s": g0_entry.get("duration_s"),
        "exit_code": g0_entry.get("exit_code"),
        "log": log_path,
        "counts": dict(g0_entry.get("counts") or {}),
        "notes": list(g0_entry.get("notes") or []),
        "reason": reason,
        "skip_category": (skip_category(spec, reason or "")
                          if status == "SKIP" else None),
        "artifacts": list(g0_entry.get("artifacts") or []),
        "source": "g0",
        "g0_id": g0_entry.get("id"),
        "count_check": None,
        "sub_skips": 0,
    }


def build_bundle_proof(root: Path | None = None) -> dict:
    """Deterministic source-bundle manifest/reproducibility proof.

    This is independent of the execution verdict: it records a clean-tree
    flag, the canonical source/document/licence manifest digest, whether two
    consecutive constructions are byte-identical, and any non-dirty policy
    issue.  The dirty-tree issue itself is already reported by revision.
    """
    root = Path(root) if root is not None else ROOT
    try:
        import release_manifest as rm
    except Exception as exc:  # pragma: no cover - import failure is a gate error
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
            "reproducible": False,
        }
    try:
        m1, i1 = rm.build_manifest(root, require_clean=False,
                                   check_trailer=True)
        m2, i2 = rm.build_manifest(root, require_clean=False,
                                   check_trailer=True)
    except Exception as exc:
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
            "reproducible": False,
        }
    canonical1 = rm.canonical_json(m1)
    canonical2 = rm.canonical_json(m2)
    dirty_issues = [issue for issue in i1 if issue.startswith("dirty git tree")]
    policy_issues = [issue for issue in i1 if issue not in dirty_issues]
    return {
        "available": True,
        "schema": rm.SCHEMA,
        "manifest_sha256": rm.manifest_digest(m1),
        "files": m1.get("summary", {}).get("files"),
        "total_bytes": m1.get("summary", {}).get("total_bytes"),
        "legacy_excluded": m1.get("policy", {}).get("legacy_excluded_count"),
        "revision": m1.get("revision", {}),
        "reproducible": bool(canonical1 == canonical2 and i1 == i2),
        "clean_tree": bool(m1.get("revision", {}).get("clean")),
        "policy_issues": sorted(set(policy_issues)),
        "dirty_issue_present": bool(dirty_issues),
        "bundle_issues_count": len(i1),
    }


# ---------------------------------------------------------------------------
# checks


def read_log(entry: dict) -> str:
    path = entry.get("log")
    if not path:
        return ""
    try:
        return Path(path).read_text(errors="replace")[-2_000_000:]
    except OSError:
        return ""


def apply_checks(spec: Spec, entry: dict, text: str) -> None:
    counts = entry.get("counts") or {}
    issues: list[str] = []
    notes: list[str] = []
    for key, value in spec.expect.items():
        got = counts.get(key)
        if got != value:
            issues.append(f"{key}={got!r} (expected {value!r})")
    for key, value in spec.expect_min.items():
        got = counts.get(key)
        if not isinstance(got, int) or got < value:
            issues.append(f"{key}={got!r} (expected >= {value})")
    if spec.allow_skips is not None:
        skipped = counts.get("skipped")
        if isinstance(skipped, int) and skipped > spec.allow_skips:
            issues.append(f"skipped={skipped} (allowed <= {spec.allow_skips})")
        if isinstance(skipped, int) and skipped > 0:
            notes.append(f"{skipped} in-suite skip(s)")
    for marker in spec.expect_text:
        if marker not in text:
            issues.append(f"missing expected text {marker!r}")
    for name, pattern in spec.expect_regex:
        if not re.search(pattern, text):
            issues.append(f"missing expected pattern {name}")
    for name, pattern in spec.forbid_regex:
        if re.search(pattern, text):
            issues.append(f"forbidden pattern present: {name}")

    if isinstance(counts.get("skipped"), int):
        entry["sub_skips"] = counts["skipped"]
    elif isinstance(counts.get("tests_skipped"), int):
        entry["sub_skips"] = counts["tests_skipped"]

    entry["count_check"] = {
        "ok": not issues,
        "expected": dict(spec.expect),
        "expected_min": dict(spec.expect_min),
        "issues": issues,
        "notes": notes,
    }
    if issues:
        if entry["status"] == "PASS":
            entry["status"] = "FAIL"
            entry["reason"] = "count contract: " + "; ".join(issues)
        else:
            entry["reason"] = (
                (entry.get("reason") + "; ") if entry.get("reason") else ""
            ) + "count contract: " + "; ".join(issues)


def freshness(spec: Spec, artifacts: dict, env: dict) -> tuple[list[str], list[str], list[str]]:
    missing = [k for k in spec.requires if not artifacts.get(k, {}).get("exists")]
    stale = [k for k in spec.requires
             if artifacts.get(k, {}).get("exists") and artifacts[k].get("stale")]
    missing_tools = [t for t in spec.tools if not tool_available(t, env)]
    return missing, stale, missing_tools


def tool_available(name: str, env: dict) -> bool:
    if name == "riscv64-unknown-elf-gcc" and env.get("RISCV"):
        exe = Path(env["RISCV"]) / name
        if exe.is_file() and os.access(exe, os.X_OK):
            return True
    return bool(shutil.which(name, path=env.get("PATH")))


def external_required(spec: Spec, artifacts: dict, allowed: bool) -> list[str]:
    """Project build artifacts from outside this worktree.

    ``gem5_opt`` is a tool, not a project build artifact, and is handled by
    its own provenance record.  Everything else (the RTL sim, SoC, firmware,
    Vulkan ICD) must be produced in this worktree for release evidence; a
    foreign build directory is smoke evidence only.
    """
    if allowed:
        return []
    return [
        key for key in spec.requires
        if key != "gem5_opt"
        and artifacts.get(key, {}).get("exists")
        and artifacts[key].get("external")
    ]


def artifact_fingerprint(artifacts: dict) -> dict:
    """Small (path, mtime, size) fingerprint used to detect concurrent builds."""
    fp: dict[str, list] = {}
    for key, info in artifacts.items():
        rows = []
        paths = []
        if info.get("path"):
            paths.append(info["path"])
        for f in info.get("files") or []:
            if f.get("path"):
                paths.append(f["path"])
        for path in dict.fromkeys(paths):
            p = Path(path)
            if p.is_file():
                st = p.stat()
                rows.append([str(p), st.st_mtime_ns, st.st_size])
        fp[key] = sorted(rows)
    return fp


def artifact_reason(keys: list[str], artifacts: dict) -> str:
    parts = []
    for key in keys:
        info = artifacts.get(key, {})
        if not info.get("exists"):
            parts.append(f"missing artifact {key} ({info.get('path')})")
        else:
            against = info.get("stale_against") or {}
            parts.append(
                f"stale artifact {key} ({info.get('path')}, mtime {info.get('mtime_utc')}) "
                f"predates commit {str(against.get('sha'))[:12]} "
                f"({against.get('commit_mtime_utc')})"
            )
    return "; ".join(parts)


def stage_for_external_build(spec: Spec, build_dir: Path) -> None:
    """Stage artifacts whose test runner hard-codes ROOT/build.

    ``tests/run_gpu_mcu_sim.py`` resolves the firmware as ROOT/build/gpu-fw,
    so a release run against another checkout's build directory needs the
    image staged under this worktree.  build/ is git-ignored.
    """
    if spec.id != "rtl-mcu":
        return
    src = build_dir / "gpu-fw" / "gpu_fw.bin"
    dst = ROOT / "build" / "gpu-fw" / "gpu_fw.bin"
    if not src.is_file() or src.resolve() == dst.resolve():
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Run the Aurora G8 release/verification gate and write a manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--build-dir", default=str(ROOT / "build"),
                    help="directory containing the built artifacts")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default build/release/<UTC timestamp>)")
    ap.add_argument("--strict", action="store_true",
                    help="any non-legacy SKIP (row, in-suite, meta or optional) "
                         "fails the run")
    ap.add_argument("--slow", action="store_true",
                    help="deprecated compatibility flag; the required RTL "
                         "triangle/cube graphics rows always run when the "
                         "simulator exists")
    ap.add_argument("--run-stale", action="store_true",
                    help="execute rows whose artifacts are stale; they still "
                         "record SKIP with observed_status")
    ap.add_argument("--allow-external-artifacts", action="store_true",
                    help="allow project build artifacts from --build-dir to "
                         "count (smoke evidence only; release runs must not)")
    ap.add_argument("--module-tbs", action="store_true",
                    help="run the standalone module TBs (rebuilds RTL; heavy)")
    ap.add_argument("--build-firmware", action="store_true",
                    help="let the MCU row rebuild build/gpu-fw instead of using "
                         "the existing image")
    ap.add_argument("--tools-dir", default=None,
                    help="pinned toolchain root (for example the main checkout's "
                         ".tools) to prepend to PATH/JAVA_HOME/VERILATOR_ROOT")
    ap.add_argument("--gem5-opt", default=None,
                    help="path to gem5.opt (default <root>/thirdparty/gem5/build/"
                         "RISCV/gem5.opt)")
    ap.add_argument("--riscv-bin", default=None,
                    help="directory containing riscv64-unknown-elf-gcc (default "
                         "<root>/.tools/riscv/usr/bin when present)")
    ap.add_argument("--g0-manifest", default=None,
                    help="reuse this G0 manifest instead of running the G0 matrix")
    ap.add_argument("--only", default=None,
                    help="comma-separated release row ids to run")
    ap.add_argument("--list", action="store_true",
                    help="list the release rows and exit")
    args = ap.parse_args(argv)

    build_dir = Path(args.build_dir).resolve()
    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else ROOT / "build" / "release" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    env = g0_gate.base_env(build_dir, out_dir)
    env["JOBS"] = "2"
    env["AURORA_VMEM_KB"] = "28000000"

    tools_dir = Path(args.tools_dir).resolve() if args.tools_dir else None
    if tools_dir is None and (ROOT / ".tools").is_dir():
        tools_dir = ROOT / ".tools"
    lib_dirs: list[str] = []
    if tools_dir:
        candidates = [
            tools_dir / "llvm" / "bin",
            tools_dir / "root" / "usr" / "bin",
            tools_dir / "root" / "usr" / "share" / "verilator" / "bin",
            tools_dir / "sbt" / "bin",
            tools_dir / "bazel",
        ]
        path = [str(p) for p in candidates if p.is_dir()]
        if path:
            env["PATH"] = ":".join(path + [env.get("PATH", "")])
        java_home = tools_dir / "root" / "usr" / "lib" / "jvm" / "java-21-openjdk-amd64"
        if (java_home / "bin" / "java").exists():
            env["JAVA_HOME"] = str(java_home)
        verilator_root = tools_dir / "root" / "usr" / "share" / "verilator"
        if verilator_root.is_dir():
            env["VERILATOR_ROOT"] = str(verilator_root)
        lib_dirs.extend(str(p) for p in (tools_dir / "llvm" / "lib").glob("**")
                        if p.is_dir())
        for uv in sorted((tools_dir / "uv-python").glob("*/lib")):
            if uv.is_dir():
                lib_dirs.append(str(uv))
    gem5_opt = Path(args.gem5_opt).resolve() if args.gem5_opt else (
        ROOT / "thirdparty" / "gem5" / "build" / "RISCV" / "gem5.opt")
    gem5_commit_ts = commit_ts_for(["thirdparty/gem5"]) or 0
    if gem5_opt.is_file():
        env["GEM5_OPT"] = str(gem5_opt)
        src = gem5_opt.parent.parent.parent
        if (src / "configs").is_dir():
            env["GEM5_SRC"] = str(src)
        else:
            env.setdefault("GEM5_SRC", str(ROOT / "thirdparty" / "gem5"))
        # A gem5 binary from another checkout usually needs that checkout's
        # rootless uv Python.  Record it in LD_LIBRARY_PATH without making the
        # whole external toolchain visible to the G0 sub-run.
        repo_root = gem5_opt.parents[4] if len(gem5_opt.parents) > 4 else ROOT
        for base in (repo_root, ROOT):
            for uv in sorted((base / ".tools" / "uv-python").glob("*/lib")):
                if uv.is_dir():
                    lib_dirs.append(str(uv))
            llvm = base / ".tools" / "llvm" / "lib"
            if llvm.is_dir():
                lib_dirs.append(str(llvm))

    ld = ([d for d in lib_dirs if d]
          + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    if ld:
        env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(ld))

    riscv_bin = None
    if args.riscv_bin:
        riscv_bin = Path(args.riscv_bin).resolve()
    elif (ROOT / ".tools" / "riscv" / "usr" / "bin").is_dir():
        riscv_bin = ROOT / ".tools" / "riscv" / "usr" / "bin"
    elif tools_dir and (tools_dir / "riscv" / "usr" / "bin").is_dir():
        riscv_bin = tools_dir / "riscv" / "usr" / "bin"
    if riscv_bin:
        env["RISCV"] = str(riscv_bin)
        if args.build_firmware:
            env["PATH"] = f"{riscv_bin}:{env.get('PATH', '')}"

    # The LLVM opt binary is normally baked into the CTest binaries; resolve a
    # path for the manifest from the environment, the in-tree toolchain, an
    # external gem5 checkout's toolchain, or PATH.
    llvm_candidates = [env.get("AURORA_LLVM_OPT"), str(ROOT / ".tools" / "llvm" / "bin" / "opt")]
    if gem5_opt.is_file() and len(gem5_opt.parents) > 4:
        llvm_candidates.append(str(gem5_opt.parents[4] / ".tools" / "llvm" / "bin" / "opt"))
    llvm_candidates.append(shutil.which("opt", path=env.get("PATH")) or "")
    resolved_opt = next((c for c in llvm_candidates if c and Path(c).is_file()), None)
    if resolved_opt:
        env["AURORA_LLVM_OPT"] = resolved_opt

    specs, _ = build_specs(args)
    if args.list:
        for spec in specs:
            print(f"{spec.id:24s} {'/'.join(spec.levels):9s} {spec.kind:9s} "
                  f"{(spec.cmd or spec.reason or '')[:110]}")
        return 0

    only = {s.strip() for s in args.only.split(",")} if args.only else None
    selected = [s for s in specs if only is None or s.id in only]

    started = utc_now()
    revision = g0_gate.collect_revision()
    host = g0_gate.collect_host()
    config = g0_gate.collect_config()
    tools = g0_gate.collect_tools(env)
    tools["ctest"] = {
        "command": "ctest --version",
        "path": shutil.which("ctest", path=env["PATH"]),
        "version": g0_gate.first_line(
            g0_gate.run(["ctest", "--version"], env=env).stdout or ""
        ),
    }
    llvm_opt = env.get("AURORA_LLVM_OPT")
    llvm_path = Path(llvm_opt) if llvm_opt else None
    tools["llvm"] = {
        "opt": str(llvm_path) if llvm_path else None,
        "available": bool(llvm_path and llvm_path.is_file()),
        "version": g0_gate.first_line(
            g0_gate.run([str(llvm_path), "--version"], env=env).stdout or ""
        ) if llvm_path and llvm_path.is_file() else None,
    }
    tools["riscv_gcc"] = {
        "path": str(Path(env["RISCV"]) / "riscv64-unknown-elf-gcc")
        if env.get("RISCV") else None,
        "available": tool_available("riscv64-unknown-elf-gcc", env),
        "version": g0_gate.first_line(
            g0_gate.run([str(Path(env["RISCV"]) / "riscv64-unknown-elf-gcc"),
                         "--version"], env=env).stdout or ""
        ) if env.get("RISCV") and tool_available("riscv64-unknown-elf-gcc", env) else None,
    }

    artifacts = {
        key: artifact_meta(build_dir, key, revision["head_commit_ts"])
        for key in g0_gate.ARTIFACTS
    }
    artifacts["gem5_opt"] = gem5_artifact(
        gem5_opt if gem5_opt.is_file() else None, gem5_commit_ts
    )
    tools["gem5"] = {
        "opt": str(gem5_opt),
        "available": gem5_opt.is_file(),
        "sha256": artifacts["gem5_opt"]["sha256"],
        "external": artifacts["gem5_opt"]["external"],
        "submodule_sha": artifacts["gem5_opt"]["submodule_sha"],
        "source_head": artifacts["gem5_opt"]["source_head"],
    }

    # The MCU test resolves its firmware as ROOT/build/gpu-fw regardless of
    # --build-dir.  Stage the existing image before fingerprinting so the
    # concurrent-build guard does not confuse an intentional copy with a
    # rebuild.
    mcu_spec = next((s for s in specs if s.id == "rtl-mcu"), None)
    if mcu_spec is not None:
        stage_for_external_build(mcu_spec, build_dir)
    start_fingerprint = artifact_fingerprint(artifacts)

    # ---- G0 sub-run or reuse ------------------------------------------------
    g0_dir = out_dir / "g0"
    g0_entries: dict[str, dict] = {}
    g0_info: dict = {"reused": bool(args.g0_manifest), "manifest": None,
                     "verdict": None, "summary": None, "error": None}
    g0_selected: list[str] = []
    for spec in selected:
        if not spec.g0_key or spec.g0_key in G0_REPLACED:
            continue
        if spec.kind == "slow" and not args.slow:
            continue
        if spec.kind == "optional" and not args.module_tbs:
            continue
        missing, stale, missing_tools = freshness(spec, artifacts, env)
        external = external_required(spec, artifacts, args.allow_external_artifacts)
        if missing or missing_tools or external:
            continue
        if stale and not args.run_stale:
            continue
        g0_selected.append(spec.g0_key)

    if args.g0_manifest:
        g0_manifest_path = Path(args.g0_manifest).resolve()
        try:
            manifest = json.loads(g0_manifest_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            g0_info["error"] = f"cannot read G0 manifest: {exc}"
            manifest = None
        if manifest:
            g0_info["manifest"] = str(g0_manifest_path)
            g0_info["verdict"] = manifest.get("verdict")
            g0_info["summary"] = manifest.get("summary")
            g0_entries = {e["id"]: e for e in manifest.get("steps", [])}
            g0_dir = g0_manifest_path.parent
            want = revision["sha"]
            have = (manifest.get("revision") or {}).get("sha")
            if have != want:
                g0_info["error"] = (
                    f"G0 manifest revision {str(have)[:12]} != current HEAD "
                    f"{want[:12]}"
                )
    elif g0_selected:
        g0_dir.mkdir(parents=True, exist_ok=True)
        g0_cmd = [
            sys.executable, str(ROOT / "scripts" / "g0_gate.py"),
            "--build-dir", str(build_dir),
            "--out-dir", str(g0_dir),
            "--allow-missing-heavy",
            "--only", ",".join(sorted(set(g0_selected))),
        ]
        print(f"[release] running G0 matrix: {' '.join(g0_cmd[2:])}", flush=True)
        g0_log = out_dir / "g0-run.log"
        try:
            with open(g0_log, "w", encoding="utf-8") as log:
                proc = subprocess.run(g0_cmd, cwd=str(ROOT), env=env,
                                      stdout=log, stderr=subprocess.STDOUT,
                                      timeout=7200)
            g0_rc = proc.returncode
        except subprocess.TimeoutExpired:
            g0_info["error"] = "G0 driver timed out after 7200s"
            g0_rc = 124
        manifest_path = g0_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text())
            g0_info["manifest"] = str(manifest_path)
            g0_info["verdict"] = manifest.get("verdict")
            g0_info["summary"] = manifest.get("summary")
            g0_entries = {e["id"]: e for e in manifest.get("steps", [])}
        except (OSError, json.JSONDecodeError) as exc:
            g0_info["error"] = f"G0 driver produced no usable manifest: {exc}"
            manifest = None
        if g0_rc != 0 and g0_info["error"] is None:
            g0_info["driver_exit"] = g0_rc

    # ---- release rows -------------------------------------------------------
    entries: list[dict] = []
    seq = 0
    for spec in specs:
        if only is not None and spec.id not in only:
            entries.append(skip_entry(spec, "not selected by --only"))
            continue
        if spec.kind in ("meta", "legacy"):
            entry = skip_entry(spec, spec.reason or "no evidence")
            entries.append(entry)
            continue

        missing, stale, missing_tools = freshness(spec, artifacts, env)
        external = external_required(spec, artifacts, args.allow_external_artifacts)
        base_reason = None
        if spec.kind == "slow" and not args.slow:
            base_reason = "slow RTL row; pass --slow"
        elif spec.kind == "optional" and not args.module_tbs:
            base_reason = "opt-in heavy row; pass --module-tbs"
        elif missing:
            base_reason = artifact_reason(missing, artifacts)
        elif missing_tools:
            base_reason = "missing tool(s): " + ", ".join(missing_tools)
        elif external:
            base_reason = (
                "project artifact(s) outside this worktree: "
                + ", ".join(external)
                + "; rebuild in this tree or pass --allow-external-artifacts "
                  "for a diagnostic-only run"
            )
        elif stale and not args.run_stale:
            base_reason = artifact_reason(stale, artifacts) + "; pass --run-stale to execute for diagnosis"

        # Rows covered by the G0 run/reuse.
        if spec.g0_key and spec.g0_key not in G0_REPLACED:
            if spec.g0_key in g0_entries and spec.g0_key in g0_selected:
                entry = convert_g0(spec, g0_entries[spec.g0_key], g0_dir)
            elif spec.g0_key in g0_entries and args.g0_manifest:
                entry = convert_g0(spec, g0_entries[spec.g0_key], g0_dir)
            else:
                entry = skip_entry(spec, base_reason or "not included in the G0 sub-run")
                entries.append(entry)
                continue
            text = read_log(entry)
            entry["observed_status"] = entry["status"]
            apply_checks(spec, entry, text)
            entry["observed_status"] = entry["status"]
            if stale:
                entry["status"] = "SKIP"
                entry["reason"] = artifact_reason(stale, artifacts) + \
                    f"; observed {entry['observed_status']}"
            elif base_reason:
                entry["status"] = "SKIP"
                entry["reason"] = base_reason + f"; observed {entry['observed_status']}"
            entries.append(entry)
            continue

        if base_reason:
            entry = skip_entry(spec, base_reason)
            entries.append(entry)
            continue

        seq += 1
        print(f"[release] running {spec.id}", flush=True)
        entry = run_row(spec, env, out_dir, seq)
        entry["observed_status"] = entry["status"]
        text = read_log(entry)
        if entry["status"] != "SKIP":
            apply_checks(spec, entry, text)
        entry["observed_status"] = entry["status"]
        if stale:
            entry["status"] = "SKIP"
            entry["reason"] = artifact_reason(stale, artifacts) + \
                f"; observed {entry['observed_status']}"
        entries.append(entry)
        print(f"[release]   {entry['status']} ({entry['duration_s']}s"
              + (f", {entry['reason']})" if entry["reason"] else ")"), flush=True)

    # ---- strict policy ------------------------------------------------------
    strict_failures: list[str] = []
    if args.strict:
        for entry in entries:
            if entry["kind"] == "legacy":
                continue
            if entry["status"] == "SKIP":
                entry["status"] = "FAIL"
                entry["reason"] = "strict: " + (entry.get("reason") or "step skipped")
            elif entry["status"] == "PASS" and entry.get("sub_skips", 0) > 0:
                entry["status"] = "FAIL"
                entry["reason"] = (
                    f"strict: {entry['sub_skips']} in-suite skipped test(s) "
                    "(a skip is not a pass)"
                )
        if revision["dirty"]:
            strict_failures.append("worktree is dirty at run time")
        if artifacts["gem5_opt"].get("external"):
            strict_failures.append("gem5.opt is outside this worktree")
        if not artifacts["gem5_opt"].get("submodule_checked_out"):
            strict_failures.append("thirdparty/gem5 submodule is not checked out")
        if Path(build_dir).resolve() != (ROOT / "build").resolve():
            strict_failures.append(f"build artifacts are outside this worktree ({build_dir})")

    # ---- level mapping ------------------------------------------------------
    for entry in entries:
        if entry["status"] == "SKIP":
            entry["skip_category"] = entry.get("skip_category") or \
                skip_category_by_reason(entry)
        else:
            entry["skip_category"] = None
    skip_categories: dict[str, int] = {}
    for entry in entries:
        if entry["status"] == "SKIP" and entry["kind"] != "legacy":
            cat = entry.get("skip_category") or "other"
            skip_categories[cat] = skip_categories.get(cat, 0) + 1
    bundle_proof = build_bundle_proof()
    if bundle_proof.get("available") and not bundle_proof.get("reproducible"):
        strict_failures.append("release-bundle manifest is not reproducible")
    end_fingerprint = artifact_fingerprint(artifacts)
    skip_change_keys = {"gpu_fw"} if args.build_firmware else set()
    changed_artifacts = sorted(
        key for key in start_fingerprint
        if key not in skip_change_keys
        and start_fingerprint[key] != end_fingerprint.get(key)
    )
    passed = sum(1 for e in entries if e["status"] == "PASS")
    failed = sum(1 for e in entries if e["status"] == "FAIL")
    skipped = sum(1 for e in entries
                  if e["status"] == "SKIP" and e["kind"] != "legacy")
    legacy = sum(1 for e in entries if e["kind"] == "legacy")
    verdict = "FAIL" if (
        failed or strict_failures or g0_info.get("error") or changed_artifacts
    ) else "PASS"

    levels: dict = {}
    for level in LEVELS:
        rows = [e for e in entries
                if level in e["levels"] and not e.get("informational")]
        info_rows = [e for e in entries
                     if level in e["levels"] and e.get("informational")]
        if any(e["status"] == "FAIL" for e in rows):
            status = "FAIL"
        elif any(e["status"] == "SKIP" for e in rows):
            status = "SKIP"
        else:
            status = "PASS"
        levels[level] = {
            "status": status,
            "rows": [e["id"] for e in rows],
            "informational_rows": [e["id"] for e in info_rows],
            "scope": LEVEL_SCOPE[level],
            "closure": "open",
            "missing": LEVEL_MISSING[level],
        }

    used_artifacts = sorted({k for spec in specs for k in spec.requires})
    stale_used = [artifacts[k] for k in used_artifacts
                  if artifacts.get(k, {}).get("exists") and artifacts[k].get("stale")]
    unchecked = [s["path"] for s in revision["submodules"] if not s["checked_out"]]
    sub_skips = sum(e.get("sub_skips", 0) for e in entries)
    external_artifacts = sorted(
        k for k in used_artifacts
        if artifacts.get(k, {}).get("exists")
        and artifacts[k].get("external")
    )

    complete = (
        verdict == "PASS"
        and skipped == 0
        and failed == 0
        and not g0_info.get("error")
        and not revision["dirty"]
        and not unchecked
        and sub_skips == 0
        and not external_artifacts
        and not stale_used
        and not changed_artifacts
        and all(levels[l]["status"] == "PASS" for l in LEVELS)
    )

    gaps: list[str] = []
    if failed:
        gaps.append(f"{failed} row(s) failed")
    if skipped:
        gaps.append(f"{skipped} row(s) skipped; see per-row reasons")
    if sub_skips:
        gaps.append(f"{sub_skips} in-suite skipped test(s); a skip is not a pass")
    if stale_used:
        gaps.append(
            "stale artifacts in the build directory: "
            + ", ".join(f"{a['key']} (mtime {a.get('mtime_utc')})" for a in stale_used)
        )
    if external_artifacts:
        gaps.append(
            "artifact(s) reused from outside this worktree: "
            + ", ".join(external_artifacts)
        )
    if artifacts["gem5_opt"].get("external"):
        gaps.append(
            "gem5.opt was reused from outside this worktree; the binary is "
            "recorded by SHA-256 but its build revision cannot be proven here"
        )
    if unchecked:
        gaps.append("submodule(s) not checked out: " + ", ".join(unchecked))
    if revision["dirty"]:
        gaps.append(f"worktree dirty at run time ({len(revision['dirty_files'])} entries)")
    if changed_artifacts:
        gaps.append(
            "artifact(s) changed during the run (concurrent build): "
            + ", ".join(changed_artifacts)
        )
    if g0_info.get("error"):
        gaps.append(f"G0 sub-run: {g0_info['error']}")
    if strict_failures:
        gaps.extend(f"strict: {f}" for f in strict_failures)
    if levels["V3"]["status"] != "PASS":
        gaps.append("V3: calibration v2 (8 fit kernels worst 7.7%; held-out "
                    "4 PASS / 1 WARN / 0 FAIL, worst -14.2%), queued v3 "
                    "(fit worst 7.9%, held-out worst -13.2%), offline v4 "
                    "breadth (L2 fit MAPE 1.35% / held-out 3.15%, exact "
                    "controller/atomic/COPY contracts, TMU held-out worst "
                    "-4.80%), offline structural v5 event hierarchy (L2 "
                    "burst fit MAPE 0.88% / held-out exact, controller exact, "
                    "deterministic synthetic L1/L2-bank-MSHR/controller/DRAM "
                    "trace; row-locality RTL cycles retained fixtures), v7 "
                    "trace/replay equivalence and cross-engine calibration "
                    "annotations are green on recorded tables; V3 stays open "
                    "on a full gem5 binary/cache event hierarchy integration, "
                    "coherence/write-back DRAM protocol, bank-aware shared "
                    "timing (the RTL bank probe is observational), "
                    "divergent-branch coverage, fitted engine-stage error "
                    "bounds and the wider coverage matrix "
                    "(docs/10 sections 5.4-5.12); tests/gem5/"
                    "run_external_record.py records the deferred-external "
                    "integration scope")
    if levels["V4"]["status"] != "PASS":
        gaps.append("V4: external-blocked - no synthesis/place-and-route "
                    "toolchain or FPGA board supplied; tests/fpga/"
                    "run_fpga_trial.py records portable constraints audit, "
                    "5-item resource/flow requirements/missing list and gap "
                    "list; no synthesis/bitstream/board-soak evidence")
    if levels["V5"]["status"] != "PASS":
        gaps.append("V5: no dEQP-VK CTS result; the tracked harness reports "
                    "an explicit external-blocked SKIP (exit 77, "
                    "conformance_claim=false) without DEQP_VK_BIN, supports "
                    "optional SHA-256 pinning (--deqp-sha256/"
                    "DEQP_VK_BIN_SHA256) and fails on non-zero dEQP exit or "
                    "duplicate/conflicting case lines; see "
                    "docs/17-conformance.md")

    manifest = {
        "schema": SCHEMA,
        "tool": "scripts/run_release_gate.sh",
        "driver": "scripts/release_gate.py",
        "started_utc": iso(started),
        "finished_utc": iso(utc_now()),
        "duration_s": round((utc_now() - started).total_seconds(), 2),
        "verdict": verdict,
        "complete": complete,
        "mode": {
            "strict": args.strict,
            "slow": args.slow,
            "run_stale": args.run_stale,
            "module_tbs": args.module_tbs,
            "build_firmware": args.build_firmware,
            "build_dir": str(build_dir),
            "out_dir": str(out_dir),
            "tools_dir": str(tools_dir) if tools_dir else None,
            "gem5_opt": str(gem5_opt) if gem5_opt.is_file() else None,
            "riscv_bin": str(riscv_bin) if riscv_bin else None,
            "only": sorted(only) if only else None,
            "g0_reused": bool(args.g0_manifest),
            "g0_selected": sorted(set(g0_selected)),
        },
        "revision": revision,
        "host": host,
        "tools": tools,
        "config": config,
        "artifacts": artifacts,
        "artifact_changes": changed_artifacts,
        "g0": g0_info,
        "steps": entries,
        "levels": levels,
        "clean_tree_proof": {
            "clean": not revision["dirty"],
            "dirty": revision["dirty"],
            "dirty_files": revision["dirty_files"],
            "head_sha": revision["sha"],
            "branch": revision["branch"],
            "submodules": revision["submodules"],
            "enforced_on_strict": True,
        },
        "manifest_reproducibility": bundle_proof,
        "summary": {
            "pass": passed, "fail": failed, "skip": skipped, "total": len(entries),
            "legacy": legacy,
            "in_suite_skips": sub_skips,
            "skip_categories": {k: skip_categories[k]
                                for k in sorted(skip_categories)},
            "level_statuses": {l: levels[l]["status"] for l in LEVELS},
            "skipped_rows_detail": [
                {"id": e["id"], "category": e.get("skip_category"),
                 "reason": e.get("reason")}
                for e in entries if e["status"] == "SKIP"
            ],
        },
        "gaps": gaps,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print()
    print(f"revision  : {revision['short_sha']} ({revision['branch']}, "
          f"dirty={'yes' if revision['dirty'] else 'no'})")
    for e in entries:
        extra = f"  [{e['reason']}]" if e["reason"] else ""
        obs = ""
        if e.get("observed_status") and e["status"] != e["observed_status"]:
            obs = f" (observed {e['observed_status']})"
        print(f"{e['status']:4s} {e['id']:24s} {str(e['duration_s'] or '-'):>8s}s{obs}{extra}")
    print(f"summary   : pass={passed} fail={failed} skip={skipped} total={len(entries)}"
          f" legacy={legacy} in_suite_skips={sub_skips}")
    print(f"levels    : " + " ".join(f"{l}={levels[l]['status']}" for l in LEVELS))
    print(f"verdict   : {verdict} (complete={str(complete).lower()})")
    print(f"manifest  : {manifest_path}")
    if gaps:
        print("gaps:")
        for gap in gaps:
            print(f"  - {gap}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
