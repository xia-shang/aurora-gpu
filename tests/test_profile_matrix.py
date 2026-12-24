"""Extended opt-in profile / unsupported-combination rejection matrix.

`scripts/build_sim.sh` validates every advertised opt-in profile before
touching `.tools`, the shared build lock or any elaboration/Verilator tool.
The matrix below exercises the complete pairwise cross-product of the
build-shaping profiles through the lock-free `AURORA_PROFILE_CHECK=1` path:
allowed combinations must pass validation, every other pair must exit 2 with a
loud diagnostic on stderr.  Invalid scalar values and the runtime/Config
profile guards are pinned as well.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts" / "build_sim.sh"
CFG_SRC = (ROOT / "hw/src/main/scala/aurora/Config.scala").read_text()


# Every advertised opt-in build profile (legacy tensor/MMA is out of scope).
PROFILES: dict[str, dict[str, str]] = {
    "wide": {"AURORA_WIDE_SIM": "1"},
    "shared_mmu": {"AURORA_SHARED_MMU": "1"},
    "shared_l1t": {"AURORA_SHARED_L1T": "1"},
    "shared_l0t": {"AURORA_SHARED_L0T": "1"},
    "shared_l0i": {"AURORA_SHARED_L0I": "1"},
    "shared_l0i_hier": {"AURORA_SHARED_L0I_HIER": "1"},
    "shared_hier": {"AURORA_SHARED_HIER": "1"},
    "tex_mmu": {"AURORA_TEX_MMU": "1"},
    "rop_wide": {"AURORA_ROP_WIDE": "1"},
    "rop_atom": {"AURORA_ROP_ATOM": "1"},
    "tlb_inv": {"AURORA_TLB_INV": "1"},
    "ats_pri": {"AURORA_ATS_PRI": "1"},
    "vaiommu": {"AURORA_VAIOMMU": "1"},
    "coh_io": {"AURORA_COH_IO": "1"},
    "weak_mem": {"AURORA_WEAK_MEM": "1", "AURORA_WARPS": "4"},
    "mcu_shared_mmu": {"AURORA_MCU_SHARED_MMU": "1"},
    "scalar_export": {"AURORA_SCALAR_EXPORT": "1"},
    "phys_tmu": {"AURORA_PHYS_TMU": "4"},
    "tmu_slices": {"AURORA_TMU_SLICES": "2"},
    "l1_line128": {"AURORA_L1_LINE": "128"},
    "l2x": {"AURORA_L2_LINE": "128"},
    "memfabric": {"AURORA_MEMFABRIC": "1"},
    "rf": {"AURORA_RF_BANKS": "2"},
    "rf_wave": {"AURORA_RF_BANKS": "2", "AURORA_RF_WAVE64": "1",
                "AURORA_RF_GPRS": "64"},
    "rf128": {"AURORA_RF_BANKS": "4", "AURORA_RF_GPRS": "128"},
    "sched": {"AURORA_SCHEDULERS": "2", "AURORA_WARPS": "2"},
    "scale_uniform": {"AURORA_UNIFORM_SCHED": "1",
                      "AURORA_UNIFORM_REGS": "64"},
    "scale_simd": {"AURORA_SCHED_SIMD": "1", "AURORA_SCHEDULERS": "2",
                   "AURORA_WARPS": "2"},
}

RF_PROFILES = {"rf", "rf_wave", "rf128"}
SCALE_PROFILES = {"sched", "scale_uniform", "scale_simd"}
SHARED_TEXTURE_PROFILES = {"shared_l1t", "shared_l0t", "shared_hier"}

# Deliberately supported combinations.  Everything else in the pairwise
# matrix must be rejected loudly.
ALLOWED_PAIRS = {
    frozenset(("wide", "shared_l1t")),
    frozenset(("wide", "shared_l0t")),
    frozenset(("wide", "shared_hier")),
    frozenset(("shared_l1t", "shared_l0t")),
    frozenset(("shared_l1t", "shared_hier")),
    frozenset(("shared_l0t", "shared_hier")),
    frozenset(("shared_l0i", "shared_hier")),
    frozenset(("shared_l0i", "shared_l0i_hier")),
    frozenset(("phys_tmu", "shared_l1t")),
    frozenset(("phys_tmu", "shared_l0t")),
    frozenset(("phys_tmu", "shared_hier")),
    frozenset(("shared_mmu", "tex_mmu")),
    frozenset(("l1_line128", "l2x")),
    frozenset(("scale_uniform", "scale_simd")),
    frozenset(("sched", "scale_simd")),
}
for _sp in SHARED_TEXTURE_PROFILES:
    ALLOWED_PAIRS.add(frozenset((_sp, "tmu_slices")))
for _rf in RF_PROFILES:
    for _other in RF_PROFILES | SCALE_PROFILES:
        if _rf != _other:
            ALLOWED_PAIRS.add(frozenset((_rf, _other)))


def _base_env(extra: dict[str, str]) -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith("AURORA_")
    }
    env.pop("JOBS", None)
    env.update(extra)
    env["AURORA_PROFILE_CHECK"] = "1"
    return env


def check_profile(env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(BUILD)], cwd=str(ROOT), env=_base_env(env),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        timeout=30,
    )


def merged(*names: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        out.update(PROFILES[name])
    return out


class TestBuildProfileMatrix(unittest.TestCase):
    def assert_loud_reject(self, env: dict[str, str], label: str) -> None:
        proc = check_profile(env)
        out = proc.stdout or ""
        self.assertEqual(
            proc.returncode, 2,
            f"{label}: expected loud rc=2, got rc={proc.returncode}: {out}",
        )
        self.assertIn("build_sim.sh:", out, f"{label}: missing diagnostic")
        self.assertNotIn("profile OK", out, f"{label}: falsely accepted")

    def test_every_single_profile_validates(self) -> None:
        # The empty/default profile is valid too.
        proc = check_profile({})
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("build_sim.sh: profile OK", proc.stdout)
        for name, env in PROFILES.items():
            with self.subTest(profile=name):
                proc = check_profile(env)
                self.assertEqual(proc.returncode, 0,
                                 f"{name}: {proc.stdout}")
                self.assertIn("build_sim.sh: profile OK", proc.stdout)

    def test_supported_cross_profile_combinations_validate(self) -> None:
        valid = (
            {"AURORA_WIDE_SIM": "1", "AURORA_SHARED_L1T": "1",
             "AURORA_SHARED_L0T": "1"},
            {"AURORA_WIDE_SIM": "1", "AURORA_SHARED_HIER": "1"},
            {"AURORA_SHARED_HIER": "1", "AURORA_TMU_SLICES": "2"},
            {"AURORA_SHARED_L0T": "1", "AURORA_TMU_SLICES": "4"},
            {"AURORA_SHARED_MMU": "1", "AURORA_TEX_MMU": "1"},
            {"AURORA_L1_LINE": "128", "AURORA_L2_LINE": "128"},
            {"AURORA_RF_BANKS": "2",
             "AURORA_SCHEDULERS": "2", "AURORA_WARPS": "2",
             "AURORA_SCHED_SIMD": "1"},
            {"AURORA_RF_BANKS": "4", "AURORA_RF_GPRS": "128",
             "AURORA_UNIFORM_SCHED": "1", "AURORA_UNIFORM_REGS": "64"},
            {"AURORA_RF_BANKS": "2", "AURORA_RF_WAVE64": "1",
             "AURORA_RF_GPRS": "64", "AURORA_SCHEDULERS": "2",
             "AURORA_WARPS": "2"},
        )
        for env in valid:
            with self.subTest(env=env):
                proc = check_profile(env)
                self.assertEqual(proc.returncode, 0,
                                 f"{env}: {proc.stdout}")
                self.assertIn("build_sim.sh: profile OK", proc.stdout)

    def test_pairwise_matrix_rejects_unsupported_combinations(self) -> None:
        names = sorted(PROFILES)
        rejected = 0
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pair = frozenset((a, b))
                if pair in ALLOWED_PAIRS:
                    continue
                env = merged(a, b)
                with self.subTest(pair=f"{a}+{b}"):
                    self.assert_loud_reject(env, f"{a}+{b}")
                rejected += 1
        # Guard against an accidentally empty or trivially tiny matrix.
        self.assertGreaterEqual(rejected, 250)

    def test_invalid_values_and_requirements_reject_loudly(self) -> None:
        invalid = {
            "sched3": {"AURORA_SCHEDULERS": "3"},
            "sched_warps_mismatch": {"AURORA_SCHEDULERS": "2",
                                     "AURORA_WARPS": "3"},
            "phys2": {"AURORA_PHYS_TMU": "2"},
            "phys_tmu_mismatch": {"AURORA_PHYS_TMU": "4",
                                  "AURORA_TMU_SLICES": "2"},
            "tmu3": {"AURORA_TMU_SLICES": "3"},
            "tmu4_alias_mismatch": {"AURORA_TMU4": "1",
                                     "AURORA_TMU_SLICES": "2"},
            "l1_96": {"AURORA_L1_LINE": "96"},
            "l2_96": {"AURORA_L2_LINE": "96"},
            "rf_banks3": {"AURORA_RF_BANKS": "3"},
            "collector3": {"AURORA_OP_COLLECTOR_ENTRIES": "3"},
            "rf_gprs96": {"AURORA_RF_BANKS": "2", "AURORA_RF_GPRS": "96"},
            "rf_wave_no_banks": {"AURORA_RF_WAVE64": "1"},
            "uniform16": {"AURORA_UNIFORM_SCHED": "1",
                          "AURORA_UNIFORM_REGS": "16"},
            "uniform_regs_without_sched": {"AURORA_UNIFORM_REGS": "64"},
            "simd_missing_warps": {"AURORA_SCHED_SIMD": "1",
                                   "AURORA_SCHEDULERS": "2"},
            "simd_warps_mismatch": {
                "AURORA_SCHED_SIMD": "1", "AURORA_SCHEDULERS": "4",
                "AURORA_WARPS": "2"},
            "uniform_sched_needs_simd": {
                "AURORA_UNIFORM_SCHED": "1", "AURORA_SCHEDULERS": "2",
                "AURORA_WARPS": "2"},
            "weak_warps": {"AURORA_WEAK_MEM": "1", "AURORA_WARPS": "2"},
            "weak_num_cu": {"AURORA_WEAK_MEM": "1", "AURORA_WARPS": "4",
                            "AURORA_NUM_CU": "2"},
            "l2line_sector": {"AURORA_L2_LINE": "128",
                              "AURORA_SECTOR_FILL": "1"},
            "l2comp_sector": {"AURORA_L2_COMP_BACKING": "1",
                              "AURORA_SECTOR_FILL": "1"},
            "l1l2_sector": {"AURORA_L1_LINE": "128",
                            "AURORA_L2_LINE": "128",
                            "AURORA_SECTOR_FILL": "1"},
            "memfabric_sector": {"AURORA_MEMFABRIC": "1",
                                 "AURORA_SECTOR_FILL": "1"},
            "memfabric_memctl": {"AURORA_MEMFABRIC": "1",
                                 "AURORA_MEMCTL": "1"},
            "memfabric_l2pipe": {"AURORA_MEMFABRIC": "1",
                                 "AURORA_L2_PIPE": "1"},
            "shared_l0i_l1t": {"AURORA_SHARED_L0I": "1",
                               "AURORA_SHARED_L1T": "1"},
            "sharedui_profiles": {"AURORA_SHARED_L0I_HIER": "1",
                                  "AURORA_SHARED_HIER": "1"},
            "ats_vai": {"AURORA_ATS_PRI": "1", "AURORA_VAIOMMU": "1"},
            "ats_l1": {"AURORA_ATS_PRI": "1", "AURORA_L1_LINE": "128"},
            "vai_uniform": {"AURORA_VAIOMMU": "1",
                            "AURORA_UNIFORM_SCHED": "1"},
            "memfabric_uniform": {"AURORA_MEMFABRIC": "1",
                                  "AURORA_UNIFORM_SCHED": "1"},
            "wide_mma": {"AURORA_WIDE_SIM": "1", "AURORA_MMA_SIM": "1"},
        }
        for name, env in invalid.items():
            with self.subTest(case=name):
                self.assert_loud_reject(env, name)

    def test_config_guards_match_extended_matrix(self) -> None:
        needles = (
            "atsPri is a separate opt-in profile; unsupported with 128 B",
            "sharedHier (combined shared texture/instruction hierarchy)",
            "physicalTmus=4 requires tmuSlices=4 and is unsupported with",
            "memFabric is a separate coarse opt-in profile; unsupported",
        )
        for needle in needles:
            self.assertIn(needle, CFG_SRC)
        self.assertIn("!uniformScheduler && !schedulerSimd", CFG_SRC)

    def test_profile_check_path_is_lock_free_and_build_free(self) -> None:
        source = BUILD.read_text()
        check = source.index('if [[ "${AURORA_PROFILE_CHECK:-0}" == "1" ]]')
        lock = source.index('exec 9>"/tmp/opencode/aurora-build.lock"')
        env_src = source.index('source "$ROOT/scripts/env.sh"')
        rtl = source.index("# ---- RTL generation")
        self.assertLess(check, lock)
        self.assertLess(check, env_src)
        self.assertLess(check, rtl)
        proc = check_profile({})
        self.assertNotIn("RTL generation", proc.stdout)
        self.assertNotIn("Verilator", proc.stdout)


if __name__ == "__main__":
    unittest.main()
