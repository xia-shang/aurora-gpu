"""Release-gate count-contract and row-inventory hardening tests.

These checks keep the G8 release gate from silently drifting away from the
checked-in CMake test inventory, the Python suite or the documented count
contract.  They are pure host/offline checks and never build anything.
"""

from __future__ import annotations

import pathlib
import re
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "tests"))

import release_gate  # noqa: E402

CMAKE_SRC = (ROOT / "sw/vulkan/CMakeLists.txt").read_text()
DOCS17 = (ROOT / "docs/17-release-gate.md").read_text()

REQUIRED_CORE_ROWS = {
    "python-suite",
    "release-bundle",
    "libaurora-unit",
    "litmus-emulator",
    "vulkan-ctest-host",
    "vulkan-ctest-graphics",
    "vulkan-ctest-rtl",
    "llvm-compiler",
    "libaurora-integration",
    "rtl-vecadd",
    "rtl-atomics",
    "rtl-coalesce",
    "rtl-mcu",
    "g3-rtl",
    "random-isa",
    "random-isa-fp",
    "random-isa-mem",
    "l2-rtl",
    "rtl-triangle",
    "rtl-cube",
    "rtl-tex",
    "tmu-unit",
    "soc-default",
    "soc-ring",
    "soc-mmu",
    "gem5-arch-gate",
    "timing-v7-trace",
    "calibration-v7",
    "soc-portable-matrix",
    "soc-shared-rtl",
    "coverage-matrix",
    "module-tbs",
    "v3-calibrated-timing",
    "fpga-emulation",
    "deqp-vk-api",
    "deqp-vk-sim",
}
LEGACY_ROWS = {
    "python-suite-legacy-mma",
    "vulkan-ctest-legacy",
    "g5-mma-system",
}


def _specs():
    return release_gate.build_specs(
        types.SimpleNamespace(build_firmware=False)
    )[0]


def _by_id():
    return {spec.id: spec for spec in _specs()}


def _cmake_test_names() -> list[str]:
    return re.findall(r"add_test\(\s*NAME\s+([A-Za-z0-9_]+)", CMAKE_SRC)


class TestReleaseGateHardening(unittest.TestCase):
    def test_row_inventory_is_unique_and_contract_rows_present(self) -> None:
        specs = _specs()
        ids = [spec.id for spec in specs]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(specs), 39)
        self.assertTrue(REQUIRED_CORE_ROWS.issubset(ids))
        self.assertTrue(LEGACY_ROWS.issubset(ids))
        by_id = _by_id()
        for row in LEGACY_ROWS:
            self.assertEqual(by_id[row].kind, "legacy")
            self.assertTrue(by_id[row].informational)
        for row in REQUIRED_CORE_ROWS:
            self.assertEqual(by_id[row].levels[0][0], "V")

    def test_vulkan_ctest_count_contracts_match_cmake(self) -> None:
        names = _cmake_test_names()
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 275)
        by_id = _by_id()
        for row in (
            "vulkan-ctest-host",
            "vulkan-ctest-graphics",
            "vulkan-ctest-rtl",
            "llvm-compiler",
        ):
            spec = by_id[row]
            match = re.search(r'-R "(\^.*\$)"', spec.cmd or "")
            self.assertIsNotNone(match, f"{row}: no -R regex in command")
            pattern = re.compile(match.group(1))
            matched = [name for name in names if pattern.match(name)]
            self.assertEqual(
                len(matched), spec.expect["total"],
                f"{row}: CMake rows {matched} vs expect {spec.expect}",
            )
            self.assertEqual(spec.expect["percent_passed"], 100)

    def test_python_denominator_matches_non_legacy_suite(self) -> None:
        import unittest as ut
        suite = ut.defaultTestLoader.discover(str(ROOT / "tests"))

        def walk(node):
            for item in node:
                if isinstance(item, ut.TestSuite):
                    yield from walk(item)
                else:
                    yield item

        tests = list(walk(suite))
        non_legacy = [
            test for test in tests
            if not test.id().startswith("test_mma_model")
        ]
        spec = _by_id()["python-suite"]
        self.assertEqual(spec.expect["tests"], len(non_legacy))
        self.assertEqual(spec.allow_skips, 0)
        # The legacy suite is excluded but remains discoverable/visible.
        self.assertEqual(len(tests) - len(non_legacy), 29)

    def test_apply_checks_rejects_count_and_skip_drift(self) -> None:
        spec = release_gate.Spec(
            "python-suite", "python", ("V0",),
            parse=(("tests", r"Ran (\d+) tests", int),
                   ("skipped", r"skipped=(\d+)", int)),
            expect={"tests": 10}, allow_skips=0,
            expect_text=("OK",),
        )
        entry = {"status": "PASS", "reason": None,
                 "counts": {"tests": 10, "skipped": 0}, "sub_skips": 0}
        release_gate.apply_checks(spec, entry, "Ran 10 tests\nOK\n")
        self.assertEqual(entry["status"], "PASS")
        self.assertTrue(entry["count_check"]["ok"])

        drifted = {"status": "PASS", "reason": None,
                   "counts": {"tests": 9, "skipped": 1}, "sub_skips": 0}
        release_gate.apply_checks(spec, drifted, "Ran 9 tests\nOK\n")
        self.assertEqual(drifted["status"], "FAIL")
        self.assertFalse(drifted["count_check"]["ok"])
        self.assertTrue(any("tests=9" in issue
                            for issue in drifted["count_check"]["issues"]))
        self.assertTrue(any("skipped=1" in issue
                            for issue in drifted["count_check"]["issues"]))

    def test_release_bundle_row_and_docs17_count_contract(self) -> None:
        by_id = _by_id()
        bundle = by_id["release-bundle"]
        self.assertEqual(bundle.skip_return_codes, (77,))
        self.assertIn("--verify-twice", bundle.cmd or "")
        self.assertIn("--skip-if-dirty", bundle.cmd or "")
        py = by_id["python-suite"].expect["tests"]
        checks = {
            "python": f"| `python-suite` | {py} tests",
            "host": "| `vulkan-ctest-host` | 12/12",
            "graphics": "| `vulkan-ctest-graphics` | 7/7",
            "rtl": "| `vulkan-ctest-rtl` | 9/9",
            "llvm": "| `llvm-compiler` | 4/4",
        }
        for name, needle in checks.items():
            self.assertIn(needle, DOCS17, f"docs/17 stale {name} count")
        self.assertIn(
            "CTest `12` host API/compute + `7` host graphics + `9` RTL",
            " ".join(DOCS17.split()),
        )
        self.assertNotIn(
            "CTest `12` host API/compute + `7` host graphics + `8` RTL",
            " ".join(DOCS17.split()),
        )

    def test_freshness_requires_existing_non_stale_artifacts(self) -> None:
        spec = release_gate.Spec(
            "rtl-vecadd", "vecadd", ("V2",), requires=("sim",),
        )
        artifacts = {
            "sim": {"exists": False, "stale": False},
        }
        env = {"PATH": "/usr/bin:/bin"}
        missing, stale, tools = release_gate.freshness(spec, artifacts, env)
        self.assertEqual(missing, ["sim"])
        self.assertEqual(stale, [])
        self.assertEqual(tools, [])
        artifacts["sim"] = {"exists": True, "stale": True, "external": False}
        missing, stale, _ = release_gate.freshness(spec, artifacts, env)
        self.assertEqual(missing, [])
        self.assertEqual(stale, ["sim"])
        artifacts["sim"]["external"] = True
        self.assertEqual(
            release_gate.external_required(spec, artifacts, False), ["sim"]
        )
        self.assertEqual(
            release_gate.external_required(spec, artifacts, True), []
        )


if __name__ == "__main__":
    unittest.main()
