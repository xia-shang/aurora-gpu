"""Self-tests for the dEQP-VK harness using tests/cts/fake_deqp.py.

No real CTS binary is needed or fabricated.  The fake emits dEQP-shaped
per-case result lines and a summary so the harness policy (pass/fail/skip,
expected failures, unexpected passes, NotSupported, validation errors and
missing cases) is exercised end to end.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "tests" / "cts" / "run_cts.py"
FAKE = ROOT / "tests" / "cts" / "fake_deqp.py"
sys.path.insert(0, str(ROOT / "tests" / "cts"))
import run_cts  # noqa: E402


class CtsHarnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        mode = FAKE.stat().st_mode
        if not mode & stat.S_IXUSR:
            os.chmod(FAKE, mode | stat.S_IXUSR)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="aurora-cts-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, cases: str, expected: str = "", *extra: str,
             env_extra: dict | None = None, deqp: str | None = None) -> tuple:
        cases_path = self.tmp / "cases.txt"
        expected_path = self.tmp / "expected-failures.txt"
        out = self.tmp / "out"
        cases_path.write_text(cases)
        expected_path.write_text(expected)
        env = os.environ.copy()
        env.pop("DEQP_VK_BIN", None)
        env.pop("AURORA_SIM", None)
        env.pop("FAKE_DEQP_VALIDATION", None)
        env.pop("FAKE_DEQP_EXIT", None)
        env.pop("FAKE_DEQP_DUPLICATE", None)
        env.pop("DEQP_VK_BIN_SHA256", None)
        env.pop("AURORA_VK_FORCE_API_VERSION", None)
        if env_extra:
            env.update(env_extra)
        cmd = [
            sys.executable, str(RUNNER),
            "--deqp", deqp or str(FAKE),
            "--cases", str(cases_path),
            "--expected-failures", str(expected_path),
            "--backend", "all",
            "--out", str(out),
            *extra,
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=120)
        report = None
        report_path = out / "report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
        return proc, report

    def test_pass_parses_same_line_and_two_line_formats(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\ndEQP-VK.fake.two_line\n")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["counts"]["passed"], 2)
        self.assertEqual(report["counts"]["unexpected_failures"], 0)
        self.assertFalse(report["conformance_claim"])
        self.assertIn("CTS: PASS", proc.stdout)

    def test_fail_is_an_unexpected_failure(self) -> None:
        proc, report = self._run("[host]\ndEQP-VK.fake.fail\n")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["counts"]["unexpected_failures"], 1)
        bad = [o for o in report["observations"]
               if o["classification"] == "unexpected-failure"]
        self.assertEqual(bad[0]["name"], "dEQP-VK.fake.fail")
        self.assertEqual(bad[0]["status"], "Fail")

    def test_expected_failure_with_owner_and_issue_passes(self) -> None:
        expected = (
            "dEQP-VK.fake.fail | tracked ICD bug | aurora-vulkan | "
            "AURORA-123 | 2030-01-01\n"
        )
        proc, report = self._run("[host]\ndEQP-VK.fake.fail\n", expected)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["counts"]["expected_failures"], 1)
        self.assertEqual(report["expected_entries"][0]["owner"], "aurora-vulkan")

    def test_unexpected_pass_is_reported_not_fatal_by_default(self) -> None:
        expected = (
            "dEQP-VK.fake.pass | stale entry | aurora-vulkan | "
            "AURORA-9 | 2030-01-01\n"
        )
        proc, report = self._run("[host]\ndEQP-VK.fake.pass\n", expected)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(report["counts"]["unexpected_passes"], 1)
        self.assertIn("unexpected-pass", proc.stdout)

        proc, report = self._run("[host]\ndEQP-VK.fake.pass\n", expected,
                                 "--strict")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual(report["verdict"], "FAIL")

    def test_not_supported_and_quality_warning_are_failures(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.not_supported\n"
            "dEQP-VK.fake.quality_warning\n")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual(report["counts"]["not_supported"], 1)
        self.assertEqual(report["counts"]["quality_warning"], 1)
        self.assertEqual(report["counts"]["unexpected_failures"], 2)

    def test_missing_binary_is_skip_not_pass(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n",
            deqp=str(self.tmp / "does-not-exist" / "deqp-vk"))
        self.assertEqual(proc.returncode, 77, proc.stdout)
        self.assertEqual(report["verdict"], "SKIP")
        self.assertIn("CTS: SKIP", proc.stdout)
        self.assertNotIn("CTS: PASS", proc.stdout)
        self.assertFalse(report["conformance_claim"])
        self.assertEqual(report["external_blocker"]["dependency"],
                         "DEQP_VK_BIN")
        self.assertEqual(report["external_blocker"]["status"],
                         "external-blocked")
        self.assertFalse(report["external_blocker"]["conformance_claim"])
        self.assertIn("conformance_claim=false", proc.stdout)

    def test_case_that_does_not_run_is_a_failure(self) -> None:
        proc, report = self._run("[host]\ndEQP-VK.fake.unknown\n")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual(report["counts"]["not_run"], 1)
        self.assertEqual(report["verdict"], "FAIL")

    def test_validation_error_fails_even_when_cases_pass(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n",
            env_extra={"FAKE_DEQP_VALIDATION": "1"})
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual(report["counts"]["validation_errors"], 1)
        self.assertEqual(report["verdict"], "FAIL")

    def test_expected_failure_requires_five_fields(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.fail\n",
            "dEQP-VK.fake.fail | reason | ISSUE-1 | 2030-01-01\n")
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("expected 5 fields", proc.stdout)

    def test_expired_expected_failure_is_rejected(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.fail\n",
            "dEQP-VK.fake.fail | reason | owner | ISSUE-1 | 2000-01-01\n")
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn("expired", proc.stdout)

    def test_verbose_diagnostics_between_case_and_status(self) -> None:
        text = ("Test case 'dEQP-VK.fake.verbose'..\n" +
                "".join("aurora-icd: info: verbose line\n" for _ in range(50)) +
                "  Pass (Pass)\n")
        results, _summary, _validation, errors = run_cts.parse_results(text)
        self.assertEqual(results, {"dEQP-VK.fake.verbose": "Pass"})
        self.assertEqual(errors, [])

    def test_tensor_case_is_rejected(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.compute.pipeline.cooperative_matrix.fp16\n")
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn("out of scope", proc.stdout)

    def test_sim_backend_skips_without_simulator(self) -> None:
        proc, report = self._run(
            "[sim]\ndEQP-VK.fake.pass\n", "",
            "--sim", str(self.tmp / "missing-aurora-sim"))
        self.assertEqual(proc.returncode, 77, proc.stdout)
        self.assertEqual(report["verdict"], "SKIP")
        self.assertEqual(report["counts"]["passed"], 0)

    def test_dry_run_does_not_invoke_deqp(self) -> None:
        proc, report = self._run("[host]\ndEQP-VK.fake.pass\n", "", "--dry-run",
                                 deqp=str(self.tmp / "missing-deqp"))
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(report["verdict"], "DRYRUN")
        self.assertEqual(report["counts"], {})
        self.assertIn("CTS: DRYRUN", proc.stdout)

    def test_pinned_sha256_match_passes_and_mismatch_is_config_error(self) -> None:
        import hashlib
        expected = hashlib.sha256(FAKE.read_bytes()).hexdigest()
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n", "",
            "--deqp-sha256", expected)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["deqp"]["sha256"], expected)
        self.assertEqual(report["deqp"]["expected_sha256"], expected)
        self.assertTrue(report["deqp"]["pin_checked"])
        self.assertTrue(report["deqp"]["pin_match"])
        self.assertFalse(report["conformance_claim"])

        wrong = "0" * 64
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n", "",
            "--deqp-sha256", wrong)
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["exit_code"], 2)
        self.assertFalse(report["deqp"]["pin_match"])
        self.assertIn("SHA-256 mismatch", report["error"])
        self.assertFalse(report["conformance_claim"])

    def test_invalid_pin_format_is_rejected(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n", "",
            env_extra={"DEQP_VK_BIN_SHA256": "not-a-sha256"})
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("64 hex characters", report["error"])

    def test_nonzero_deqp_exit_fails_even_when_cases_pass(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n", "",
            env_extra={"FAKE_DEQP_EXIT": "3"})
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["counts"]["passed"], 1)
        self.assertTrue(any("exited with status 3" in error
                            for error in report["policy_errors"]))

    def test_duplicate_conflicting_result_line_fails(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n", "",
            env_extra={"FAKE_DEQP_DUPLICATE": "1"})
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["counts"]["parse_errors"], 1)
        self.assertTrue(any("conflicting result" in item["error"]
                            for item in report["parse_errors"]))

    def test_default_api_version_1_1_is_propagated(self) -> None:
        proc, report = self._run("[host]\ndEQP-VK.fake.pass\n")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(report["api_version"], "1.1")
        self.assertEqual(report["environment"]["api_version"], "1.1")
        self.assertEqual(
            report["runs"][0]["env"]["AURORA_VK_FORCE_API_VERSION"], "1.1")
        log = Path(report["runs"][0]["log"]).read_text()
        self.assertIn("# AURORA_VK_FORCE_API_VERSION=1.1", log)

    def test_explicit_api_version_is_propagated(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n", "", "--api-version", "1.3")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(report["api_version"], "1.3")
        self.assertEqual(
            report["runs"][0]["env"]["AURORA_VK_FORCE_API_VERSION"], "1.3")
        log = Path(report["runs"][0]["log"]).read_text()
        self.assertIn("# AURORA_VK_FORCE_API_VERSION=1.3", log)

    def test_invalid_api_version_is_rejected(self) -> None:
        proc, report = self._run(
            "[host]\ndEQP-VK.fake.pass\n", "", "--api-version", "1.4")
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIsNone(report)
        self.assertIn("unsupported Vulkan API version", proc.stdout)

    def test_api_version_profiles_select_cases_and_archive(self) -> None:
        def dry_run(version: str, name: str) -> dict:
            out = self.tmp / name
            real = subprocess.run(
                [sys.executable, str(RUNNER), "--dry-run", "--backend", "all",
                 "--api-version", version, "--out", str(out)],
                cwd=str(ROOT), text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=120,
                env={k: v for k, v in os.environ.items()
                     if k not in ("DEQP_VK_BIN", "AURORA_VK_FORCE_API_VERSION")})
            self.assertEqual(real.returncode, 0, real.stdout)
            return json.loads((out / "report.json").read_text())

        data11 = dry_run("1.1", "profile11")
        self.assertEqual(data11["api_version"], "1.1")
        self.assertTrue(data11["cases_file"]["path"].endswith("cases.txt"))
        self.assertEqual(data11["cases_file"]["counts"],
                         {"host": 729, "sim": 21})
        self.assertEqual(data11["cases_file"]["selected"], 750)

        data13 = dry_run("1.3", "profile13")
        self.assertEqual(data13["api_version"], "1.3")
        self.assertTrue(
            data13["cases_file"]["path"].endswith("cases-vk13.txt"))
        self.assertEqual(data13["cases_file"]["counts"],
                         {"host": 796, "sim": 21})
        self.assertEqual(data13["cases_file"]["selected"], 817)

        cts = ROOT / "tests" / "cts"
        self.assertEqual((cts / "cases.txt").read_text(),
                         (cts / "cases-vk11.txt").read_text())

    def test_repo_tracked_list_is_bounded_and_in_scope(self) -> None:
        proc, report = self._run("", "", "--dry-run")
        # The empty temp case file is rejected; the real file is the subject.
        self.assertEqual(proc.returncode, 2)
        real = subprocess.run(
            [sys.executable, str(RUNNER), "--dry-run", "--backend", "all",
             "--out", str(self.tmp / "real")],
            cwd=str(ROOT), text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=120,
            env={k: v for k, v in os.environ.items()
                 if k not in ("DEQP_VK_BIN", "AURORA_VK_FORCE_API_VERSION")})
        self.assertEqual(real.returncode, 0, real.stdout)
        data = json.loads((self.tmp / "real" / "report.json").read_text())
        self.assertEqual(data["api_version"], "1.1")
        self.assertEqual(data["cases_file"]["counts"], {"host": 729, "sim": 21})
        self.assertEqual(data["cases_file"]["selected"], 750)
        text = (ROOT / "tests" / "cts" / "cases.txt").read_text()
        case_lines = "\n".join(
            raw.split("#", 1)[0] for raw in text.splitlines())
        for token in ("cooperative_matrix", ".tensor.", "tensor_", "_tensor"):
            self.assertNotIn(token, case_lines)
        self.assertIsNone(
            re.search(r"(?<![A-Za-z0-9])mma(?![A-Za-z0-9])", case_lines))


if __name__ == "__main__":
    unittest.main()
