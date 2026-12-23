# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X5: default-profile / default-contract regression freeze.

Guards the checked-in default profile and contract constants that the coarse
G8 regression closure freezes: the default simulator configuration, the
recorded smoke/G3/cache cycle contracts, and the Vulkan CTest namespace.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


class DefaultProfileFreezeTests(unittest.TestCase):
    def test_config_defaults_are_bounded_defaults(self):
        cfg = read("hw/src/main/scala/aurora/Config.scala")
        for needle in (
                "numCU: Int = 2",
                "clusterCUs: Int = 2",
                "warpsPerCU: Int = 4",
                "lanes: Int = 32",
                "gprs: Int = 32",
                "uregs: Int = 16",
                "l1Bytes: Int = 32 * 1024",
                "l1LineBytes: Int = 64",
                "l1iBytes: Int = 32 * 1024",
                "l2Bytes: Int = 256 * 1024",
                "l2Ways: Int = 4",
                "l2LineBytes: Int = 64",
                "l2Slices: Int = 1",
                "useMmu: Boolean = false",
                "sharedMmu: Boolean = false",
                "mcuSharedMmu: Boolean = false",
                "textureMmu: Boolean = false",
                "tlbInvalidation: Boolean = false",
                "atsPri: Boolean = false",
                "cohIo: Boolean = false",
                "ropWide: Boolean = false",
                "ropAtom: Boolean = false",
                "weakMemory: Boolean = false",
                "sharedL1t: Boolean = false",
                "sharedL0t: Boolean = false",
                "sharedL0i: Boolean = false",
                "tmuSlices: Int = 1",
                "rfBanks: Int = 1",
                "operandCollectorEntries: Int = 0",
                "schedulers: Int = 1",
                "cpContexts: Int = 4"):
            self.assertIn(needle, cfg, needle)

    def test_sim_default_is_1cu_2warps_mma_free_physical(self):
        sim = read("hw/src/main/scala/aurora/SimConfig.scala")
        for needle in (
                "val simMma = sys.env.get(\"AURORA_MMA_SIM\")",
                "val simWarps = sys.env.get(\"AURORA_WARPS\").map(_.toInt)",
                "val simCus = sys.env.get(\"AURORA_NUM_CU\").map(_.toInt)",
                "getOrElse(if (simWide) 2 else 1)",
                "getOrElse(if (simWide || simWeakMem) 4 else 2)",
                "val simL2Slices = sys.env.get(\"AURORA_L2_SLICES\").map(_.toInt).getOrElse(1)",
                "val simL2Pipe = sys.env.get(\"AURORA_L2_PIPE\")",
                "val simUseMmu = simSharedMmu || simMcuSharedMmu || simTexMmu ||",
                "useMMA = simMma, gto = simGto, schedulers = simSchedulers,"):
            self.assertIn(needle, sim, needle)

    def test_checked_in_contract_baselines_are_exact(self):
        expected = {
            "smoke_vecadd_cycles": 1018,
            "smoke_saxpy_cycles": 6138,
            "smoke_shared_reduce_cycles": 3066,
            "g3_dual_mem_grid_cycles": 297,
            "g3_dual_mem_max_pending": 2,
            "l1d_unit_cycles": 410,
            "l1i_unit_cycles": 306,
            "l2_unit_cycles": 1064,
        }
        for name in ("timing_baseline_v4.json", "timing_baseline_v5.json",
                     "timing_baseline_v5_coh.json"):
            data = json.loads(read(
                f"thirdparty/aurora-gem5/tests/{name}"))
            for key, value in expected.items():
                self.assertEqual(data["default_contracts"][key], value,
                                 f"{name}:{key}")

    def test_default_host_windows_and_caps_pinned(self):
        host = read("hw/src/main/scala/aurora/Host.scala")
        for needle in (
                "val TS_MMU_CAP_VALUE = 0x27193f",
                "val DTLB_CAP_VALUE = 0x0140043f",
                "val ATSPRI_CAP_VALUE = 0x014004ff",
                "val COH_IO_CAP_VALUE = 0x010f04ff",
                "val A2H_CAP_VALUE = 0x00070801L",
                "val A2H_MV_CAP_VALUE = 0x070A0801L",
                "val TEX_MMU_CAP_VALUE = 0x1C27191FL",
                "val COH_IO_BASE = 0x25a0",
                "val ATSPRI_BASE = 0x28c4",
                "val DMAQ_BASE = 0x27e0",
                "val ROP_FULL_BASE = 0x2a00",
                "val L2X_BASE = 0x2420",
                "val MEMHINT_BASE = 0x28a0"):
            self.assertIn(needle, host, needle)

    def test_vulkan_ctest_test_names_are_unique(self):
        cmake = read("sw/vulkan/CMakeLists.txt")
        names = re.findall(r"add_test\(\s*NAME\s+([A-Za-z0-9_]+)", cmake)
        self.assertGreater(len(names), 200)
        self.assertEqual(len(names), len(set(names)))
        for required in ("sim_backend_unit", "two_stage_rtl", "cp_vm_rtl",
                         "a2h_protdoor_rtl", "a2h2_mvec_rtl",
                         "a2d_qpersist_rtl", "a2g_evq_rtl",
                         "multi_subpass_host", "storage_images_rtl"):
            self.assertIn(required, names, required)


if __name__ == "__main__":
    unittest.main()
