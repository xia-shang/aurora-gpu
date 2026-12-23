#!/usr/bin/env python3
"""Default-contract freeze checks for the G7 driver/ioctl ABI (Batch 14).

The legacy ABI v2 defaults must remain byte-for-byte/constant-for-constant
stable while ABI v3 is strictly additive.  These checks pin the public UAPI
header constants and request numbers against accidental drift.
"""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HDR = os.path.join(ROOT, "sw", "driver", "include", "aurora_ioctl.h")


def macro(text: str, name: str) -> str:
    m = re.search(rf"^#define\s+{re.escape(name)}\s+(.+?)\s*$", text, re.M)
    if not m:
        raise AssertionError(f"missing macro {name}")
    return m.group(1).strip()


class TestDrvCloseDefaultContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(HDR, "r", encoding="utf-8") as f:
            cls.text = f.read()

    def test_default_abi_v2_is_unchanged(self):
        self.assertEqual(macro(self.text, "AURORA_IOCTL_ABI_VERSION"), "2u")
        self.assertEqual(macro(self.text, "AURORA_IOCTL_ABI_VERSION_V2"), "2u")
        self.assertEqual(macro(self.text, "AURORA_IOCTL_ABI_VERSION_V3"), "3u")
        self.assertEqual(macro(self.text, "AURORA_IOCTL_MAGIC"), "0xA7u")
        expected = {
            "AURORA_IOCTL_MAX_CONTEXTS": "4u",
            "AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT": "1u",
            "AURORA_IOCTL_MAX_QUEUE_BUFFER_OBJECTS_PLACEHOLDER": None,
            "AURORA_IOCTL_MIN_RING_BYTES": "64u",
            "AURORA_IOCTL_MAX_RING_BYTES": "(64u * 1024u)",
            "AURORA_IOCTL_MAX_DOORBELL_SLOTS": "8u",
            "AURORA_IOCTL_MAX_MSI_VECTORS": "1u",
            "AURORA_IOCTL_MAX_BUFFER_OBJECTS": "64u",
            "AURORA_IOCTL_VM_PAGE_SIZE": "4096ull",
            "AURORA_IOCTL_MAX_VM_MAPPINGS": "16u",
            "AURORA_IOCTL_MAX_VM_PT_PAGES": "64u",
        }
        for name, value in expected.items():
            if value is None:
                continue
            self.assertEqual(macro(self.text, name), value, name)

    def test_additive_v3_limits_and_caps(self):
        expected = {
            "AURORA_IOCTL_MAX_PROCESSES": "4u",
            "AURORA_IOCTL_MAX_QUEUES_TOTAL": "8u",
            "AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT_V3": "4u",
            "AURORA_IOCTL_MAX_MSIX_VECTORS": "8u",
            "AURORA_IOCTL_MAX_MSIX_SOURCES": "10u",
        }
        for name, value in expected.items():
            self.assertEqual(macro(self.text, name), value, name)
        for bit in (12, 13, 14, 15, 16):
            m = re.search(rf"^#define\s+AURORA_IOCTL_CAP_\w+\s+\(1u << {bit}\)",
                          self.text, re.M)
            self.assertIsNotNone(m, f"cap bit {bit} not pinned")
        # Legacy GET_VERSION request number/size must not move.
        self.assertIn(
            "#define AURORA_IOCTL_GET_VERSION \\\n"
            "    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x00u, struct aurora_ioctl_version)",
            self.text)
        # Additive request numbers are pinned.
        for name, nr, typ in (
            ("GET_VERSION_V3", "0x01u", "aurora_ioctl_version_v3"),
            ("MQUEUE_CREATE", "0x26u", "aurora_ioctl_mqueue_create"),
            ("MSIX_CONFIG", "0x53u", "aurora_ioctl_msix_config"),
            ("MSIX_ACK", "0x54u", "aurora_ioctl_msix_ack"),
            ("MSIX_QUERY", "0x55u", "aurora_ioctl_msix_query"),
            ("PROC_CREATE", "0x80u", "aurora_ioctl_proc_create"),
            ("PROC_DESTROY", "0x81u", "aurora_ioctl_proc_destroy"),
            ("PROC_QUERY", "0x82u", "aurora_ioctl_proc_query"),
            ("PROC_SELECT", "0x83u", "aurora_ioctl_proc_select"),
        ):
            self.assertIn(
                f"#define AURORA_IOCTL_{name} \\\n"
                f"    AURORA_IOWR(AURORA_IOCTL_MAGIC, {nr}, struct {typ})",
                self.text, name)

    def test_no_new_mmio_window_or_vendor_names_in_driver_header(self):
        # Driver ABI maps onto existing CP/A2H/A2C/G74 windows only.
        self.assertNotIn("0x2c80", self.text)
        self.assertIn("spdx-license-identifier: apache-2.0", self.text.lower())
        low = self.text.lower()
        for name in ("nvidia", "qualcomm", "apple"):
            self.assertNotIn(name, low)


if __name__ == "__main__":
    unittest.main()
