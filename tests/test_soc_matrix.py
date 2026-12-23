#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit/negative checks for the bounded SoC V2 matrix runner and fixtures.

No simulator is required: these tests pin the matrix row/coverage contract,
check that the firmware fixture addresses agree with tests/soc/soc_tb.cpp,
and exercise the evidence parser's pass/fail boundaries.
"""

from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "soc"))

import run_matrix as matrix  # noqa: E402


def c_defines(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"#define\s+([A-Za-z_]\w*)\s+(0x[0-9a-fA-F]+|\d+)u?\s*$",
                     line)
        if m:
            out[m.group(1)] = int(m.group(2), 0)
    return out


def cpp_consts(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(
            r"static constexpr uint32_t\s+([A-Za-z_]\w*)\s*=\s*"
            r"(0x[0-9a-fA-F]+|\d+)u?;", line)
        if m:
            out[m.group(1)] = int(m.group(2), 0)
    return out


class SocMatrixDefinitionTest(unittest.TestCase):
    def test_rows_cover_required_v2_dimensions(self) -> None:
        names = [row.name for row in matrix.ROWS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), {
            "legacy-vecadd", "legacy-ring", "legacy-triangle32",
            "legacy-shared", "uma-dram", "mmu-sv39", "ring-multi",
            "ring-preempt", "boot-mcu", "fault-mem-l2", "fault-cp",
            "fault-mcu", "fault-dma", "fault-iommu", "soak-board",
        })
        covered = {tag for row in matrix.ROWS for tag in row.coverage}
        self.assertEqual(matrix.REQUIRED_COVERAGE - covered, set())
        for row in matrix.ROWS:
            self.assertGreater(row.words, 0)
            self.assertGreater(row.max_cycles, 0)
            self.assertTrue(row.firmware.endswith(".bin"))
            self.assertIn(row.name, matrix.VERIFIERS)

    def test_fixture_build_and_runner_references_exist(self) -> None:
        makefile = (ROOT / "sw/soc/Makefile").read_text(encoding="utf-8")
        for needle in ("preempt_grid_soc.s", "soc_ring_preempt.c",
                       "soc_boot_mcu.c", "soc_ring_preempt.bin",
                       "soc_boot_mcu.bin", "preempt_grid_kernel.h",
                       "shared_reduce_soc.s", "shared_reduce_soc_kernel.h",
                       "soc_shared_reduce.c", "soc_shared_reduce.bin",
                       "soc_fault_mem.c", "soc_fault_cp.c",
                       "soc_fault_mcu.c", "soc_fault_dma.c",
                       "soc_fault_iommu.c", "soc_board_soak.c",
                       "soc_fault_mem.bin", "soc_fault_cp.bin",
                       "soc_fault_mcu.bin", "soc_fault_dma.bin",
                       "soc_fault_iommu.bin", "soc_board_soak.bin"):
            self.assertIn(needle, makefile)
        fixture_dir = ROOT / "tests/soc/fixtures"
        for name in ("soc_fw_common.h", "preempt_grid_soc.s",
                     "soc_ring_preempt.c", "soc_boot_mcu.c",
                     "soc_shared_reduce.c",
                     "soc_fault_mem.c", "soc_fault_cp.c",
                     "soc_fault_mcu.c", "soc_fault_dma.c",
                     "soc_fault_iommu.c", "soc_board_soak.c"):
            self.assertTrue((fixture_dir / name).is_file(), name)
        for row in matrix.ROWS:
            self.assertRegex(row.firmware, r"^soc_[a-z0-9_]+\.bin$")

    def test_fixture_define_and_testbench_constants_agree(self) -> None:
        tb = cpp_consts(ROOT / "tests/soc/soc_tb.cpp")
        main_c = c_defines(ROOT / "sw/soc/main.c")
        preempt_c = c_defines(ROOT / "tests/soc/fixtures/soc_ring_preempt.c")
        boot_c = c_defines(ROOT / "tests/soc/fixtures/soc_boot_mcu.c")
        self.assertEqual(main_c["MMU_EVIDENCE_ADDR"], tb["MMU_EVIDENCE"])
        self.assertEqual(preempt_c["PREEMPT_EVIDENCE_ADDR"],
                         tb["PREEMPT_EVIDENCE"])
        self.assertEqual(preempt_c["OUT_A"], tb["PREEMPT_OUT_A"])
        self.assertEqual(preempt_c["OUT_B"], tb["PREEMPT_OUT_B"])
        self.assertEqual(preempt_c["GRID_A"], tb["PREEMPT_GRID_A"])
        self.assertEqual(preempt_c["GRID_B"], tb["PREEMPT_GRID_B"])
        self.assertEqual(boot_c["BOOT_MCU_EVIDENCE_ADDR"],
                         tb["BOOT_MCU_EVIDENCE"])
        self.assertEqual(boot_c["MCU_FW_INFO_ADDR"], tb["BOOT_MCU_INFO"])
        self.assertEqual(boot_c["MCU_FW_PRELOAD_BASE"], tb["BOOT_MCU_PRELOAD"])
        self.assertEqual(boot_c["GPU_A"], tb["BOOT_MCU_GPU_A"])
        self.assertEqual(boot_c["GPU_C"], tb["BOOT_MCU_GPU_C"])
        self.assertEqual(boot_c["GPU_ELEMS"], tb["GPU_ELEMS"])
        fault_mem = c_defines(
            ROOT / "tests/soc/fixtures/soc_fault_mem.c")
        fault_cp = c_defines(
            ROOT / "tests/soc/fixtures/soc_fault_cp.c")
        fault_mcu = c_defines(
            ROOT / "tests/soc/fixtures/soc_fault_mcu.c")
        fault_dma = c_defines(
            ROOT / "tests/soc/fixtures/soc_fault_dma.c")
        self.assertEqual(fault_mem["FAULT_MEM_EVIDENCE_ADDR"],
                         tb["FAULT_EVIDENCE"])
        self.assertEqual(fault_mem["GPU_A"], tb["GPU_A"])
        self.assertEqual(fault_mem["GPU_B"], tb["GPU_B"])
        self.assertEqual(fault_mem["GPU_C"], tb["GPU_C"])
        self.assertEqual(fault_mem["GPU_KERNEL_CODE"], tb["GPU_KERNEL_CODE"])
        self.assertEqual(fault_cp["FAULT_CP_EVIDENCE_ADDR"],
                         tb["FAULT_EVIDENCE"])
        self.assertEqual(fault_cp["GPU_FAULT_CODE"], tb["GPU_FAULT_CODE"])
        self.assertEqual(fault_cp["CP_RING_VA"], tb["CP_RING_VA"])
        self.assertEqual(fault_cp["CP_DESC_VA"], tb["CP_DESC_VA"])
        self.assertEqual(fault_cp["RUN1_C_COPY"], tb["CP_RUN1_C"])
        self.assertEqual(fault_cp["RUN2_C_COPY"], tb["CP_RUN2_C"])
        self.assertEqual(fault_cp["RUN3_C_COPY"], tb["CP_RUN3_C"])
        self.assertEqual(fault_mcu["FAULT_MCU_EVIDENCE_ADDR"],
                         tb["FAULT_EVIDENCE"])
        self.assertEqual(fault_mcu["MCU_FW_INFO_ADDR"], tb["BOOT_MCU_INFO"])
        self.assertEqual(fault_mcu["MCU_FW_PRELOAD_BASE"],
                         tb["BOOT_MCU_PRELOAD"])
        self.assertEqual(fault_dma["FAULT_DMA_EVIDENCE_ADDR"],
                         tb["FAULT_EVIDENCE"])
        for name in ("DMA_SRC", "DMA_DST", "DMA_RING", "DMA_CQ",
                     "DMA_RECOVER2", "DMA_RING_POST", "DMA_CQ_POST"):
            self.assertEqual(fault_dma[name], tb[name], name)
        fault_iommu = c_defines(
            ROOT / "tests/soc/fixtures/soc_fault_iommu.c")
        soak_board = c_defines(
            ROOT / "tests/soc/fixtures/soc_board_soak.c")
        shared_reduce = c_defines(
            ROOT / "tests/soc/fixtures/soc_shared_reduce.c")
        self.assertEqual(shared_reduce["SHARED_OUT_ADDR"], tb["SHARED_OUT"])
        self.assertEqual(shared_reduce["SHARED_EVIDENCE_ADDR"],
                         tb["SHARED_EVIDENCE"])
        self.assertEqual(shared_reduce["EXPECTED_SUM"], tb["SHARED_SUM"])
        self.assertEqual(shared_reduce["LAUNCH_FENCE"], tb["SHARED_FENCE"])
        self.assertEqual(fault_iommu["FAULT_IOMMU_EVIDENCE_ADDR"],
                         tb["FAULT_EVIDENCE"])
        self.assertEqual(fault_iommu["IOMMU_PROBE_ADDR"], 0x00036000)
        self.assertEqual(fault_iommu["MCU_FW_INFO_ADDR"], tb["BOOT_MCU_INFO"])
        self.assertEqual(fault_iommu["MCU_FW_PRELOAD_BASE"],
                         tb["BOOT_MCU_PRELOAD"])
        self.assertEqual(soak_board["SOAK_EVIDENCE_ADDR"],
                         tb["FAULT_EVIDENCE"])
        self.assertEqual(soak_board["SOAK_ITERS"], 8)
        kernel = (ROOT / "sw/soc/kernels/shared_reduce_soc.s").read_text(
            encoding="utf-8")
        self.assertIn("BAR.SYNC", kernel)
        self.assertIn("LDS R14, [R13+0]", kernel)
        self.assertIn("STS [R4+0], R1", kernel)
        self.assertIn("MOV R6, 0x14000", kernel)

    def test_ring_preempt_kernel_uses_disjoint_output_regions(self) -> None:
        src = (ROOT / "tests/soc/fixtures/preempt_grid_soc.s").read_text(
            encoding="utf-8")
        self.assertIn("MOV R6, 0x18000", src)
        self.assertIn("MOV R6, 0x18800", src)
        self.assertIn("IMAD R5, R2, 37, R1", src)
        self.assertIn("IMAD R5, R2, 53, R1", src)

    def test_cli_list_is_deterministic_and_lists_all_rows(self) -> None:
        cmd = [sys.executable, str(ROOT / "tests/soc/run_matrix.py"), "--list"]
        a = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        b = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(a.stdout, b.stdout)
        for row in matrix.ROWS:
            self.assertIn(row.name, a.stdout)


    def test_docs_matrix_table_lists_all_rows_and_scope(self) -> None:
        text = (ROOT / "docs/soc.md").read_text(encoding="utf-8")
        plain = text.replace("**", "").replace("\n", " ")
        for row in matrix.ROWS:
            self.assertIn(f"`{row.name}`", text)
        self.assertNotIn("SOC_MATRIX_TABLE", text)
        self.assertIn("host-side orchestrator only", plain)
        self.assertIn("not a host/model substitute", plain)
        self.assertIn("not an arbitrary hardware fault-injection model", plain)
        self.assertIn("scripted fault", plain)
        self.assertIn("full hardware fault-injection matrix, a 24 h soak", plain)
        self.assertIn("board/FPGA run, or a CTS claim", plain)
        self.assertIn("clean legacy vecadd rerun", plain)
        self.assertIn("bounded board/fault/soak-proxy matrix", plain)
        self.assertIn("not a 24 h hardware/board soak", plain)


class SocMatrixParserTest(unittest.TestCase):
    def test_legacy_vecadd_accepts_exact_and_rejects_errors(self) -> None:
        row = matrix.ROW_BY_NAME["legacy-vecadd"]
        good = (
            "VECADD OK\nGPU done, fence_ack=0x00000001\n"
            "soc_tb: PASS (mode=vecadd exit=0x600d0000 status=0x600d0000 "
            "errors=0 ab_errors=0 ptes_ok=1 mmu2w_errors=0 mmu2w_ev=1 "
            "mmu_ev=1 cycles=10697)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["cycles"], 10697)
        self.assertEqual(ev["words_checked"], 64)
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("errors=0", "errors=1"))
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("cycles=10697", "cycles=0"))
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("VECADD OK\n", ""))
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("soc_tb: PASS", "soc_tb: FAIL"))

    def test_ring_preempt_accepts_bounded_restore_and_rejects_bad_state(self) -> None:
        row = matrix.ROW_BY_NAME["ring-preempt"]
        good = (
            "ring-preempt: ctx0 paused saved_wg=0x00000003 drain=0x00000040\n"
            "CP RING PREEMPT OK\n"
            "soc_tb: PASS (mode=ring-preempt exit=0x600d0000 status=0x600d0000 "
            "saved_wg=3 drain=64 pause_status=0x1 final_status=0x2 "
            "ctx1_h=0x20 ctx1_f=0xb1 ctx0_h=0x20 ctx0_f=0xa1 "
            "a_words=256 b_words=192 total_words=448 a_errors=0 b_errors=0 "
            "cycles=123456)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["saved_wg"], 3)
        self.assertEqual(ev["drain"], 64)
        self.assertEqual(ev["words_checked"], 464)
        for old, new in (
            ("saved_wg=3", "saved_wg=0"),
            ("drain=64", "drain=1001"),
            ("a_errors=0", "a_errors=1"),
            ("final_status=0x2", "final_status=0x1"),
            ("ctx0_f=0xa1", "ctx0_f=0xa0"),
        ):
            bad = good.replace(old, new)
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, bad)

    def test_mmu_fault_evidence_line_is_exact(self) -> None:
        row = matrix.ROW_BY_NAME["mmu-sv39"]
        good = (
            "VECADD OK (mmu)\nMMU FAULT OK\nMMU CTX OK\nIFETCH OK\n"
            "IFETCH FAULT OK\nMMU 2WARP OK\n"
            "soc_tb: mmu fault evidence data=0x03000201 va=0x40002000 "
            "flush=0 ifetch=0x03020301/0x03020701/0x03020201/0x03020801 ok=1\n"
            "soc_tb: PASS (mode=mmu exit=0x600d0000 status=0x600d0000 "
            "errors=0 ab_errors=0 ptes_ok=1 mmu2w_errors=0 mmu2w_ev=1 "
            "mmu_ev=1 cycles=211097)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["words_checked"], 151)
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("0x03020301", "0x03020300"))
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("mmu_ev=1", "mmu_ev=0"))


    def test_ring_multi_parses_isolation_coherence_and_fault_evidence(self) -> None:
        row = matrix.ROW_BY_NAME["ring-multi"]
        good = (
            "CP RING MULTI OK\n"
            "ring-multi: context fault isolated, context 0 drained\n"
            "ring-multi: ctx0 drained while ctx1 hung\n"
            "ring-multi: hang cleared, ctx1 recovered\n"
            "ring-multi: second hang reset, both contexts healthy\n"
            "ring-multi: fault evidence cleared, ctx1 untouched\n"
            "ring-multi: ctx1 page fault isolated, ctx0 completed\n"
            "soc_tb: PASS (mode=ring-multi exit=0x600d0000 status=0x600d0000 "
            "iso ctx0 h=0x60 f=0x33 fault=0x0 ctx1 h=0x40 f=0x22 fault=0x40 "
            "| final ctx0 h=0x80 f=0x55 fault=0x0 ctx1 h=0x20 f=0x44 fault=0x0 "
            "| coh w=100 hit=2 wb=0 inv=2 wait=432 pub0=3 pub1=3 "
            "| hang f=0x48 head=0x0 op=0x6 st=0x10 rec h=0xa0 f=0x77 "
            "| reset f=0x48 head=0x10 op=0x6 h=0x0 cycles=123456 "
            "| ev code=0x6 pc=0x40008 info=0x1 op=0x1 cu=0x60001 "
            "cupc=0x40008 ctx1 h=0x20 f=0xaa)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["cycles"], 123456)
        self.assertEqual(ev["words_checked"], 200)
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("pub1=3", "pub1=2"))
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("info=0x1", "info=0x0"))
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("coh w=100", "coh w=0"))

    def test_legacy_shared_accepts_exact_sum_and_rejects_bad_evidence(
            self) -> None:
        row = matrix.ROW_BY_NAME["legacy-shared"]
        good = (
            "shared-reduce: copying kernel\nSHARED REDUCE OK\n"
            "soc_tb: PASS (mode=shared-reduce exit=0x600d0000 status=0x600d0000 "
            "sum=496 kernel_words=36 fence=0x33 errors=0 evidence=8 words=9 "
            "cycles=12345)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["sum"], 496)
        self.assertEqual(ev["fence"], 0x33)
        self.assertEqual(ev["words_checked"], 9)
        self.assertEqual(ev["evidence_words"], 8)
        for old, new in (
            ("sum=496", "sum=495"),
            ("kernel_words=36", "kernel_words=0"),
            ("fence=0x33", "fence=0x32"),
            ("errors=0", "errors=1"),
            ("evidence=8", "evidence=7"),
            ("words=9", "words=8"),
        ):
            bad = good.replace(old, new)
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, bad)
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(row, good.replace("SHARED REDUCE OK\n", ""))

    def test_legacy_shared_kernel_assembles_to_expected_words(self) -> None:
        out = ROOT / "build" / "test_shared_reduce_soc.bin"
        out.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [sys.executable, "-m", "aurora_asm.assembler",
             str(ROOT / "sw/soc/kernels/shared_reduce_soc.s"),
             "--bin", str(out), "--quiet"],
            cwd=ROOT, env={"PYTHONPATH": str(ROOT / "sw")},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=60,
        )
        try:
            self.assertEqual(proc.returncode, 0, proc.stdout)
            data = out.read_bytes()
            self.assertEqual(len(data), 36 * 4)
        finally:
            out.unlink(missing_ok=True)

    def _summary_fixture(self, entry: dict, row, sim_sha: str = "0" * 64):
        bounds = matrix.summary_resource_bounds(
            [row], 1800.0, 16 * 1024 * 1024, sim_sha)
        fixed = dict(entry)
        fixed.update({
            "sim_sha256": sim_sha,
            "firmware_sha256": "1" * 64,
            "log_sha256": "2" * 64,
            "log_bytes": 400,
            "resource_bounds": {
                "max_cycles": row.max_cycles,
                "max_wall_seconds": bounds["per_row_wall_timeout_s"][row.name],
                "max_log_bytes": bounds["per_row_max_log_bytes"][row.name],
            },
        })
        fixed = matrix.finalize_row(fixed)
        return {
            "schema": "aurora-soc-v2-matrix/1",
            "rows": [fixed],
            "rows_sha256": matrix.canonical_digest([fixed]),
            "resource_bounds": bounds,
            "evidence": {
                "row_order": [row.name],
                "per_row_log_sha256": {row.name: fixed["log_sha256"]},
                "per_row_evidence_sha256": {
                    row.name: fixed["evidence_sha256"]},
            },
            "failures": 0,
        }

    def test_matrix_summary_digest_rejects_tampering_and_bad_rows(self) -> None:
        row = matrix.ROW_BY_NAME["legacy-shared"]
        good = (
            "SHARED REDUCE OK\n"
            "soc_tb: PASS (mode=shared-reduce exit=0x600d0000 status=0x600d0000 "
            "sum=496 kernel_words=36 fence=0x33 errors=0 evidence=8 words=9 "
            "cycles=12345)\n"
        )
        evidence = matrix.verify_row(row, good)
        summary = self._summary_fixture(evidence, row)
        entry = summary["rows"][0]
        report = matrix.validate_summary(summary)
        self.assertEqual(report, {"rows": 1, "total_cycles": 12345,
                                  "total_words": 9})
        # Every tamper category must be rejected loudly.
        cases = {
            "schema": {**summary, "schema": "bad"},
            "failures": {**summary, "failures": 1},
            "empty": {**summary, "rows": [], "rows_sha256":
                      matrix.canonical_digest([])},
            "rows_sha": {**summary, "rows_sha256": "f" * 64},
            "missing_sha": {**summary, "rows": [
                {k: v for k, v in entry.items() if k != "log_sha256"}
            ]},
            "bounds": {**summary, "resource_bounds": {}},
            "evidence": {**summary, "evidence": {}},
        }
        for name, bad in cases.items():
            with self.assertRaises(matrix.MatrixError, msg=name):
                matrix.validate_summary(bad)
        for field, value in (
            ("cycles", 0), ("cycles", True), ("cycles", row.max_cycles + 1),
            ("words_checked", 10),
            ("coverage", ["legacy"]), ("firmware", "other.bin"),
            ("args", ["--other"]), ("evidence_sha256", "f" * 64),
            ("sim_sha256", "xyz"), ("resource_bounds", {}),
        ):
            tampered = dict(entry)
            tampered[field] = value
            bad = {**summary, "rows": [tampered],
                   "rows_sha256": matrix.canonical_digest([tampered])}
            with self.assertRaises(matrix.MatrixError, msg=f"{field}={value!r}"):
                matrix.validate_summary(bad)
        unknown = dict(entry)
        unknown["row"] = "no-such-row"
        bad = {**summary, "rows": [unknown],
               "rows_sha256": matrix.canonical_digest([unknown])}
        with self.assertRaises(matrix.MatrixError):
            matrix.validate_summary(bad)
        duplicate = {**summary, "rows": [entry, dict(entry)],
                     "rows_sha256": matrix.canonical_digest([entry, entry])}
        with self.assertRaises(matrix.MatrixError):
            matrix.validate_summary(duplicate)

    def test_cli_verify_summary_accepts_valid_and_rejects_tamper(self) -> None:
        import json
        import tempfile
        row = matrix.ROW_BY_NAME["legacy-shared"]
        good = (
            "SHARED REDUCE OK\n"
            "soc_tb: PASS (mode=shared-reduce exit=0x600d0000 status=0x600d0000 "
            "sum=496 kernel_words=36 fence=0x33 errors=0 evidence=8 words=9 "
            "cycles=12345)\n"
        )
        evidence = matrix.verify_row(row, good)
        summary = self._summary_fixture(evidence, row)
        entry = summary["rows"][0]
        tool = ROOT / "tests/soc/run_matrix.py"
        with tempfile.TemporaryDirectory(prefix="aurora-soc-summary-") as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(json.dumps(summary), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(tool), "--verify-summary", str(path)],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("SOC MATRIX SUMMARY PASS rows=1", proc.stdout)
            tampered = dict(summary)
            tampered["rows"] = [dict(entry, cycles=12346)]
            path.write_text(json.dumps(tampered), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(tool), "--verify-summary", str(path)],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=60,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("SOC MATRIX SUMMARY FAIL", proc.stdout)

    def test_run_matrix_enforces_log_and_wall_bounds(self) -> None:
        import os
        import stat
        import tempfile
        tool = ROOT / "tests/soc/run_matrix.py"
        good = (
            "SHARED REDUCE OK\n"
            "soc_tb: PASS (mode=shared-reduce exit=0x600d0000 "
            "status=0x600d0000 sum=496 kernel_words=36 fence=0x33 errors=0 "
            "evidence=8 words=9 cycles=12345)\n"
        )
        with tempfile.TemporaryDirectory(prefix="aurora-soc-bounds-") as tmp:
            tmp_path = Path(tmp)
            fw_dir = tmp_path / "fw"
            fw_dir.mkdir()
            (fw_dir / "soc_shared_reduce.bin").write_bytes(b"\x00" * 8)
            sim = tmp_path / "fake_sim.py"
            sim.write_text(
                f"#!{sys.executable}\nimport sys\n"
                f"sys.stdout.write({good!r})\n", encoding="utf-8")
            sim.chmod(sim.stat().st_mode | stat.S_IXUSR)
            out_json = tmp_path / "summary.json"
            base = [sys.executable, str(tool), "--sim", str(sim),
                    "--firmware-dir", str(fw_dir), "--only", "legacy-shared",
                    "--json", str(out_json), "--log-dir", str(tmp_path / "logs")]
            proc = subprocess.run(
                [*base, "--timeout", "5"], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("SOC MATRIX PASS rows=1", proc.stdout)
            self.assertIn("resource_bounds", out_json.read_text(encoding="utf-8"))
            # Reject a log over the byte bound without recording a row.
            proc = subprocess.run(
                [*base, "--timeout", "5", "--max-log-bytes", "32"], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("raw log", proc.stdout)
            self.assertIn("exceeds bound", proc.stdout)
            # Reject a wall-time overrun.
            sim.write_text(
                f"#!{sys.executable}\nimport sys, time\n"
                f"time.sleep(2)\nsys.stdout.write({good!r})\n",
                encoding="utf-8")
            proc = subprocess.run(
                [*base, "--timeout", "0.2"], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("wall timeout", proc.stdout)
            # Invalid bounds fail at CLI entry (rc 2).
            for flag in ("--timeout", "--max-log-bytes"):
                proc = subprocess.run(
                    [*base, flag, "0"], cwd=ROOT, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, timeout=30,
                )
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn("must be positive", proc.stdout)

    def test_uma_and_triangle_rows_check_exact_tokens(self) -> None:
        uma = matrix.ROW_BY_NAME["uma-dram"]
        uma_out = (
            "UMA OK\n"
            "soc_tb: PASS (mode=uma exit=0x554d0000 status=0x554d0000 "
            "C_errors=0 A_errors=0 ev=554d4101/32/7/131 "
            "alias=5a5a5a5a/a5a5a5a5 ev2=554d4102/100/107/231 "
            "dram_acc=440 dram_wr=193 cycles=18795)\n"
        )
        self.assertEqual(matrix.verify_row(uma, uma_out)["dram_acc"], 440)
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(uma, uma_out.replace("ev2=554d4102", "ev2=554d4101"))
        tri = matrix.ROW_BY_NAME["legacy-triangle32"]
        tri_out = (
            "TRIANGLE OK\n"
            "soc_tb: PASS (triangle32x32 exit=0x7a110000 status=0x7a110000 "
            "fragments=392 pixels=392 center=0xffff2020 cycles=109529)\n"
        )
        self.assertEqual(matrix.verify_row(tri, tri_out)["words_checked"], 1024)
        with self.assertRaises(matrix.MatrixError):
            matrix.verify_row(tri, tri_out.replace("fragments=392", "fragments=391"))

    def test_boot_mcu_requires_ownership_and_legacy_fallback(self) -> None:
        row = matrix.ROW_BY_NAME["boot-mcu"]
        good = (
            "BOOT-MCU: legacy pre OK\nMCU BOOT OK\nMCU OWNER OK\n"
            "MCU HANDBACK OK\nBOOT MCU OK\n"
            "soc_tb: PASS (mode=boot-mcu exit=0x4d430000 status=0x4d430000 "
            "fw_words=3676 heartbeat=0x1000 ping=0x12345678 owned=0x83 "
            "handback=0x3 fence=0x21 cp_head=0x20 cmds=7 ring_words=32 "
            "legacy_c_words=32 a_words=32 c_errors=0 a_errors=0 "
            "cycles=345678)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["fw_words"], 3676)
        self.assertEqual(ev["owned"], 0x83)
        self.assertEqual(ev["words_checked"], 90)
        for old, new in (
            ("owned=0x83", "owned=0x03"),
            ("handback=0x3", "handback=0x83"),
            ("fence=0x21", "fence=0x22"),
            ("c_errors=0", "c_errors=1"),
            ("BOOT MCU OK\n", ""),
        ):
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, good.replace(old, new))

    def test_fault_mem_l2_verifier_checks_exact_status_and_rejects_bad(self) -> None:
        row = matrix.ROW_BY_NAME["fault-mem-l2"]
        good = (
            "FAULT MEM L2 OK\n"
            "soc_tb: PASS (mode=fault-mem exit=0x600d0000 status=0x600d0000 "
            "cpu_unmapped=0/0 base_errors=0 single_corr=1 single_unc=0 "
            "single_fault=0 single_scrub=1/1/1 single_errors=0 double_unc=1 "
            "double_corr=0 double_fault=1 double_l2=1 double_errors=16 "
            "double_scrub=0/0 double_clear=0 double_recover=0 scrub_fault=1 "
            "scrub_comp=0 scrub_repair=1 scrub_bit=1 scrub_clear=1 "
            "scrub_errors=0 policy_status=4 policy_count=1 policy_last=3 "
            "policy_clear=0 policy_valid=1 policy_restore=0 coh_ok=1 "
            "coh_errors=0 flush_inv=1 legacy_errors=0 evidence=40 words=136 "
            "cycles=123456)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["words_checked"], 136)
        self.assertEqual(ev["double_errors"], 16)
        for old, new in (
            ("cpu_unmapped=0/0", "cpu_unmapped=0/1"),
            ("single_scrub=1/1/1", "single_scrub=1/1/0"),
            ("double_errors=16", "double_errors=15"),
            ("policy_status=4", "policy_status=0"),
            ("scrub_fault=1", "scrub_fault=0"),
            ("evidence=40", "evidence=39"),
        ):
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, good.replace(old, new))

    def test_fault_cp_verifier_checks_precise_evidence_and_recovery(self) -> None:
        row = matrix.ROW_BY_NAME["fault-cp"]
        good = (
            "FAULT CP OK\n"
            "soc_tb: PASS (mode=fault-cp exit=0x600d0000 status=0x600d0000 "
            "cp_count=4 cfg_code=0x42 cfg_head=0x0 cfg_info=0x1 cfg_op=0x0 "
            "cfg_addr_lo=0x0 cfg_recover_head=0x20 cfg_recover_fence=0x90 "
            "cmd_code=0x40 cmd_head=0x0 cmd_info=0x1 cmd_op=0xee "
            "cmd_addr_lo=0x0 cmd_recover_head=0x20 cmd_recover_fence=0x90 "
            "desc_code=0x41 desc_head=0x0 desc_info=0x1 desc_op=0x1 "
            "desc_addr_lo=0x0 desc_recover_head=0x20 desc_recover_fence=0x90 "
            "desc_errors=0 vmr_code=0x49 vmr_head=0x0 vmr_info=0x48001 "
            "vmr_op=0x0 vmr_addr_lo=0x40000000 vmr_mmu_code=0x102 "
            "vmr_mmu_addr=0x40000000 vmr_recover_head=0x20 "
            "vmr_recover_fence=0x91 vmd_code=0x4a vmd_head=0x0 "
            "vmd_info=0x48001 vmd_op=0x1 vmd_addr_lo=0x40001000 "
            "vmd_mmu_code=0x102 vmd_mmu_addr=0x40001000 vmd_recover_head=0x20 "
            "vmd_recover_fence=0x92 vmd_errors=0 cu_code=0x6 cu_head=0x0 "
            "cu_pc=0x41008 cu_op=0x1 cu_info=0x1 cu_addr_lo=0x0 "
            "cu_window=0x60001 cu_window_pc=0x41008 cu_reset_head=0x20 "
            "cu_reset_fence=0x93 cu_reset_errors=0 legacy_errors=0 "
            "legacy_fence=0x44 run1_errors=0 run2_errors=0 run3_errors=0 "
            "a_errors=0 b_errors=0 evidence=64 words=256 cycles=123456)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["words_checked"], 256)
        for old, new in (
            ("cfg_code=0x42", "cfg_code=0x43"),
            ("cmd_op=0xee", "cmd_op=0xed"),
            ("desc_code=0x41", "desc_code=0x40"),
            ("vmr_info=0x48001", "vmr_info=0x48000"),
            ("vmr_mmu_code=0x102", "vmr_mmu_code=0x101"),
            ("vmd_addr_lo=0x40001000", "vmd_addr_lo=0x40000000"),
            ("cu_code=0x6", "cu_code=0x3"),
            ("cu_window_pc=0x41008", "cu_window_pc=0x41000"),
            ("legacy_errors=0", "legacy_errors=1"),
        ):
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, good.replace(old, new))

    def test_fault_mcu_verifier_checks_timeout_boot_and_mailbox_faults(self) -> None:
        row = matrix.ROW_BY_NAME["fault-mcu"]
        good = (
            "FAULT MCU OK\n"
            "soc_tb: PASS (mode=fault-mcu exit=0x600d0000 status=0x600d0000 "
            "fw_words=3676 trap_status=0x5 trap_irq=0x4 trap_heartbeat=0 "
            "reset_status=0x0 timeout_status=0x8 timeout_out=0x0 "
            "timeout_polls=512 cancel_status=0x0 boot_status=0x3 "
            "heartbeat=0x1000 ping=0x12345678/0/0 ping2=0x2468ace0/0/0 "
            "heartbeat_reply=0x1001/0/0 badop=0xdead0007/1/1 "
            "badarg=0xffffffff/1/1 update=0x10000174/1/1 "
            "update_last=0x1/0x101 update_rejected=1 boot_count_before=1 "
            "warm_status=0x3 warm_ping=0x13579bdf/0/0 boot_count_after=2 "
            "legacy_errors=0 legacy_fence=0x5a warm_heartbeat=0x1002 "
            "a_errors=0 b_errors=0 c_errors=0 evidence=44 words=140 "
            "cycles=123456)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["words_checked"], 140)
        self.assertEqual(ev["timeout_polls"], 512)
        for old, new in (
            ("trap_status=0x5", "trap_status=0x1"),
            ("timeout_status=0x8", "timeout_status=0x0"),
            ("timeout_polls=512", "timeout_polls=511"),
            ("badop=0xdead0007/1/1", "badop=0xdead0007/0/1"),
            ("update=0x10000174/1/1", "update=0x10000174/0/1"),
            ("update_last=0x1/0x101", "update_last=0x1/0x100"),
            ("boot_count_after=2", "boot_count_after=1"),
            ("warm_ping=0x13579bdf/0/0", "warm_ping=0x13579bde/0/0"),
            ("legacy_errors=0", "legacy_errors=1"),
        ):
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, good.replace(old, new))

    def test_fault_dma_verifier_checks_records_reset_and_isolation(self) -> None:
        row = matrix.ROW_BY_NAME["fault-dma"]
        good = (
            "FAULT DMA OK\n"
            "soc_tb: PASS (mode=fault-dma exit=0x600d0000 status=0x600d0000 "
            "cap=0x40104001 fault_status=0x5 fault_count=1 "
            "last_fault=0x3000057 last_addr_lo=0x32040 last_addr_hi=0x0 "
            "last_desc_lo=0x32040 last_op=0x1005701 head=0x40 completions=1 "
            "cq_count=2 cq_seq=3 iso_errors=0 fault_after_iso=1 "
            "head_after_iso=0x40 recover_completions=2 recover_head=0x80 "
            "recover_cq_count=3 recover_cq_seq=4 recover_fault=0 "
            "recover_bytes=0x80 recover_last_op=0 reset_ctl=0 "
            "reset_status=0x0 reset_ring_base=0x0 reset_ring_size=0x0 "
            "reset_cq_base=0x0 reset_cq_size=0x0 reset_cq_seq=1 "
            "reset_fault_count=0 reset_completions=0 post_completions=1 "
            "post_head=0x40 post_cq_count=1 post_cq_seq=2 "
            "post_fault_count=0 post_fault=0 mem_errors=0 legacy_errors=0 "
            "a_errors=0 b_errors=0 c_errors=0 evidence=40 words=248 "
            "cycles=123456)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["words_checked"], 248)
        for old, new in (
            ("cap=0x40104001", "cap=0x40104000"),
            ("fault_status=0x5", "fault_status=0x4"),
            ("last_fault=0x3000057", "last_fault=0x3000058"),
            ("last_addr_lo=0x32040", "last_addr_lo=0x32000"),
            ("last_op=0x1005701", "last_op=0x1005700"),
            ("fault_after_iso=1", "fault_after_iso=0"),
            ("recover_head=0x80", "recover_head=0x40"),
            ("reset_cq_seq=1", "reset_cq_seq=2"),
            ("post_fault=0", "post_fault=1"),
            ("mem_errors=0", "mem_errors=1"),
        ):
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, good.replace(old, new))



    def test_fault_iommu_verifier_checks_exact_fault_clear_and_reset(self) -> None:
        row = matrix.ROW_BY_NAME["fault-iommu"]
        good = (
            "FAULT IOMMU OK\n"
            "soc_tb: PASS (mode=fault-iommu exit=0x600d0000 status=0x600d0000 "
            "fw_words=3697 boot_status=0x3 heartbeat=0x1000 "
            "test_result=0xff init_status=0x70983 ctl=1 pasid=0 "
            "table_base=0x3c00 table_size=8 mapped_word=0x13572468 "
            "mapped_status=0 clear_reply=0 clear_status=0 "
            "post_status=0x70983 fault_lo=0x40000000 fault_hi=0 "
            "fault_code=9 fault_pasid=7 fault_write=0 "
            "post_state=0x70983 post_lo=0x40000000 "
            "badarg=0xffffffff/1/1 warm_status=0x3 warm_test=0xff "
            "warm_ping=0x13579bdf/0/0 legacy_errors=0 a_errors=0 "
            "b_errors=0 c_errors=0 evidence=32 words=128 cycles=123456)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["words_checked"], 128)
        self.assertEqual(ev["iommu_last_fault"],
                         "0x40000000/code9/PASID7/read")
        for old, new in (
            ("test_result=0xff", "test_result=0x7f"),
            ("init_status=0x70983", "init_status=0x70982"),
            ("mapped_word=0x13572468", "mapped_word=0x13572469"),
            ("clear_status=0", "clear_status=1"),
            ("post_status=0x70983", "post_status=0x70987"),
            ("fault_lo=0x40000000", "fault_lo=0x40001000"),
            ("fault_code=9", "fault_code=2"),
            ("fault_pasid=7", "fault_pasid=0"),
            ("warm_test=0xff", "warm_test=0xfe"),
            ("badarg=0xffffffff/1/1", "badarg=0xffffffff/0/0"),
            ("legacy_errors=0", "legacy_errors=1"),
        ):
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, good.replace(old, new))

    def test_soak_board_verifier_checks_exact_checksum_and_budget(self) -> None:
        row = matrix.ROW_BY_NAME["soak-board"]
        checksum = matrix._soak_checksum()
        good = (
            "SOAK BOARD OK\n"
            "soc_tb: PASS (mode=soak-board exit=0x600d0000 status=0x600d0000 "
            f"iterations=8 words_verified=256 checksum=0x{checksum:x} "
            "c0=91 c31=215 fence=8 flushes=2 errors=0 "
            "alias=0x5a5a5a5a/0xa5a5a5a5 evidence=16 a_errors=0 b_errors=0 "
            "c_errors=0 words=112 cycles=123456)\n"
        )
        ev = matrix.verify_row(row, good)
        self.assertEqual(ev["words_checked"], 112)
        for old, new in (
            ("iterations=8", "iterations=7"),
            ("words_verified=256", "words_verified=32"),
            (f"checksum=0x{checksum:x}", "checksum=0x0"),
            ("fence=8", "fence=7"),
            ("flushes=2", "flushes=1"),
            ("alias=0x5a5a5a5a/0xa5a5a5a5", "alias=0x5a5a5a5a/0x5a5a5a5a"),
            ("a_errors=0", "a_errors=1"),
        ):
            with self.assertRaises(matrix.MatrixError, msg=f"{old}->{new}"):
                matrix.verify_row(row, good.replace(old, new))


if __name__ == "__main__":
    unittest.main()
