#!/usr/bin/env python3
"""Contract/freeze checks for the Batch-15 G7.5 residual closure.

Pins the additive v3 request numbers, capability bits, pinned structure
sizes, clean-room/no-new-MMIO rules and the simulator-side honest capability
gating introduced by the residual slices.
"""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HDR = os.path.join(ROOT, "sw", "driver", "include", "aurora_ioctl.h")
SHIM = os.path.join(ROOT, "sw", "driver", "include", "aurora_shim.h")
INTERNAL = os.path.join(ROOT, "sw", "driver", "src", "aurora_shim_internal.h")
V3 = os.path.join(ROOT, "sw", "driver", "src", "aurora_shim_v3.c")


def macro(text: str, name: str) -> str:
    m = re.search(rf"^#define\s+{re.escape(name)}\s+(.+?)\s*$", text, re.M)
    if not m:
        raise AssertionError(f"missing macro {name}")
    return m.group(1).strip()


class TestDrvResContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.read = {}
        for path in (HDR, SHIM, INTERNAL, V3):
            with open(path, "r", encoding="utf-8") as f:
                cls.read[path] = f.read()
        cls.hdr = cls.read[HDR]
        cls.v3 = cls.read[V3]

    def test_clean_room_and_no_new_mmio_window(self):
        for path, text in self.read.items():
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text, path)
            low = text.lower()
            for name in ("nvidia", "qualcomm", "apple"):
                self.assertNotIn(name, low)
        for text in self.read.values():
            for addr in ("0x2c80", "0x2c84", "0x2d80"):
                self.assertNotIn(addr, text.lower())
        # New transport wiring reuses the documented A2H_MV window only.
        self.assertIn("#define REG_A2H_MV_CAP 0x26C0u", self.read[INTERNAL])
        self.assertIn("#define REG_A2H_MV_RESERVED 0x271Cu", self.read[INTERNAL])

    def test_default_abi_compatibility_constants(self):
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_ABI_VERSION"), "3u")
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_ABI_VERSION_V1"), "1u")
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_ABI_VERSION_V2"), "2u")
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_DRIVER_VERSION"),
                         "0x00030000u")
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_MAGIC"), "0xA7u")
        expected = {
            "AURORA_IOCTL_MAX_CONTEXTS": "4u",
            "AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT": "1u",
            "AURORA_IOCTL_MAX_MSI_VECTORS": "1u",
            "AURORA_IOCTL_MAX_BUFFER_OBJECTS": "64u",
            "AURORA_IOCTL_MAX_VM_MAPPINGS": "16u",
            "AURORA_IOCTL_MAX_PROCESSES": "4u",
            "AURORA_IOCTL_MAX_MSIX_VECTORS": "8u",
            "AURORA_IOCTL_MAX_MSIX_SOURCES": "10u",
        }
        for name, value in expected.items():
            self.assertEqual(macro(self.hdr, name), value, name)
        for name, value in (
            ("AURORA_IOCTL_CAP_PROCESS_DOMAINS", "(1u << 12)"),
            ("AURORA_IOCTL_CAP_MSI_MULTIVECTOR", "(1u << 13)"),
        ):
            self.assertEqual(macro(self.hdr, name), value, name)

    def test_residual_fw_contract_pinned(self):
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_CAP_FW_MAILBOX"),
                         "(1u << 19)")
        self.assertEqual(
            macro(self.hdr, "AURORA_IOCTL_CAP_FW_UPDATE_VALIDATE"),
            "(1u << 20)")
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_FW_MAX_UPDATE_BYTES"),
                         "0x4000u")
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_FW_QUERY_PING"), "0u")
        self.assertEqual(macro(self.hdr, "AURORA_IOCTL_FW_QUERY_SERVICE"), "5u")
        self.assertIn(
            "#define AURORA_IOCTL_FW_QUERY \\\n"
            "    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0xf0u, struct aurora_ioctl_fw_query)",
            self.hdr)
        self.assertIn(
            "#define AURORA_IOCTL_FW_UPDATE_VALIDATE \\\n"
            "    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0xf1u, "
            "struct aurora_ioctl_fw_update_validate)",
            self.hdr)
        self.assertIn("aurora_shim_fw_query", self.read[SHIM])
        self.assertIn("aurora_shim_fw_update_validate", self.read[SHIM])
        self.assertIn("int (*fw_mailbox)", self.read[INTERNAL])

    def test_sim_backend_gates_unwired_v3_families(self):
        # NVM (0xc0), CQ (0xd0) and SVC (0xe0) remain mock/directed-RTL only;
        # the Verilator transport must reject them loudly with NOSYS.
        self.assertRegex(self.v3, r"nr == 0xc0u \|\| nr == 0xd0u \|\| nr == 0xe0u")
        self.assertIn("AURORA_IOCTL_ERR_NOSYS", self.v3)
        self.assertIn("aurora_shim_backend_sim()", self.v3)


if __name__ == "__main__":
    unittest.main()
