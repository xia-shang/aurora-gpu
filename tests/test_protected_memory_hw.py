"""Host model tests for tests/protected_memory_hw.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import protected_memory_hw as pm  # noqa: E402


def host_regs():
    """Parse the checked-in HostRegs constant addresses."""
    import re
    text = (ROOT / "hw/src/main/scala/aurora/Host.scala").read_text()
    start = text.index("object HostRegs")
    end = text.find("\nobject ", start + 1)
    body = text[start:end if end != -1 else len(text)]
    return {name: int(value, 16) for name, value in
            re.findall(r"val (\w+) = (0x[0-9a-fA-F]+)", body)}


class ProtectedMemoryHardwareModelTests(unittest.TestCase):
    def test_mmio_window_disjoint_and_matches_model(self):
        regs = host_regs()
        expected = {
            "PMEM_BASE": pm.BASE, "PMEM_CAP": pm.CAP,
            "PMEM_CTL": pm.CTL, "PMEM_STATUS": pm.STATUS,
            "PMEM_FAULTS": pm.FAULTS, "PMEM_LAST_FAULT": pm.LAST_FAULT,
            "PMEM_FAULT_ADDR_LO": pm.FAULT_ADDR_LO,
            "PMEM_FAULT_ADDR_HI": pm.FAULT_ADDR_HI,
            "PMEM_FAULT_DATA": pm.FAULT_DATA,
            "PMEM_RANGE_SEL": pm.RANGE_SEL,
            "PMEM_RANGE_BASE_LO": pm.RANGE_BASE_LO,
            "PMEM_RANGE_BASE_HI": pm.RANGE_BASE_HI,
            "PMEM_RANGE_SIZE": pm.RANGE_SIZE,
            "PMEM_RANGE_CMD": pm.RANGE_CMD,
            "PMEM_RANGE_STATE": pm.RANGE_STATE,
            "PMEM_CTX_PROT_MASK": pm.CTX_PROT_MASK,
            "PMEM_RESERVED": pm.RESERVED, "PMEM_END": pm.END,
        }
        for name, addr in expected.items():
            self.assertEqual(regs.get(name), addr, name)
        self.assertEqual(regs["PMEM_CAP_VALUE"], pm.CAP_VALUE)
        for name, addr in regs.items():
            if name.startswith("PMEM_") and name != "PMEM_CAP_VALUE":
                self.assertTrue(pm.BASE <= addr <= pm.END, name)
            elif not name.startswith("PMEM_"):
                self.assertFalse(pm.BASE <= addr < pm.END,
                                 f"{name} overlaps ProtectedMemory window")

    def test_reset_and_capability(self):
        m = pm.ProtectedMemoryModel()
        self.assertEqual(m.read(pm.CAP), pm.CAP_VALUE)
        self.assertEqual(m.read(pm.CTL), 0)
        self.assertEqual(m.read(pm.STATUS), 0)
        self.assertEqual(m.read(pm.FAULTS), 0)
        self.assertEqual(m.read(pm.RANGE_SEL), 0)
        self.assertEqual(m.read(pm.RANGE_STATE), 0)
        self.assertEqual(m.read(pm.RESERVED), 0)

    def test_config_matrix(self):
        m = pm.ProtectedMemoryModel()
        m.write(pm.CTL, 0x10)
        self.assertEqual(m.read(pm.LAST_FAULT) & 0xFF, pm.FAULT_CONFIG)
        self.assertEqual((m.read(pm.LAST_FAULT) >> 17) & 0x7F,
                         pm.REASON_RESERVED_CTL)
        m.write(pm.CTL, 0x8)
        self.assertEqual(m.read(pm.FAULTS), 0)
        m.write(pm.RANGE_SEL, 64)
        self.assertEqual(m.read(pm.RANGE_SEL), 0)
        self.assertEqual((m.read(pm.LAST_FAULT) >> 17) & 0x7F,
                         pm.REASON_BAD_SELECTOR)
        m.write(pm.CTL, 0x8)
        m.add_range(0, 0x20000, 0x1000)
        self.assertEqual(m.read(pm.RANGE_STATE), 1)
        m.add_range(1, 0x20400, 0x100)  # overlap
        self.assertEqual((m.read(pm.LAST_FAULT) >> 17) & 0x7F,
                         pm.REASON_OVERLAP)
        self.assertEqual(m.read(pm.RANGE_STATE), 0)
        m.write(pm.CTL, 0x8)
        m.add_range(1, 0x21000, 0x1000)
        self.assertEqual(m.read(pm.RANGE_STATE), 1)
        self.assertEqual((m.read(pm.STATUS) >> 8) & 0xFF, 2)
        m.write(pm.RANGE_SEL, 1)
        m.write(pm.RANGE_CMD, 2)
        self.assertEqual(m.read(pm.RANGE_STATE), 0)
        self.assertEqual((m.read(pm.STATUS) >> 8) & 0xFF, 1)
        m.add_range(1, 0x20000, 0x40)  # aligns with base 0, overlaps
        self.assertNotEqual(m.read(pm.LAST_FAULT) >> 17 & 0x7F, 0)

    def test_access_rules(self):
        m = pm.ProtectedMemoryModel()
        m.add_range(0, 0x20000, 0x1000)
        m.add_range(1, 0x40000, 0x1000)
        # disabled: all accesses allowed
        self.assertEqual(m.check_access(0x20000, True, False), (True, 0))
        self.assertEqual(m.check_access(0x90000, True, True), (True, 0))
        m.write(pm.CTL, 1)  # enable, unprotected mode
        ok, code = m.check_access(0x20000, False, False, master=3)
        self.assertFalse(ok)
        self.assertEqual(code, pm.FAULT_UNPROTECTED_TO_PROTECTED)
        self.assertEqual(m.read(pm.LAST_FAULT) & 0xFF,
                         pm.FAULT_UNPROTECTED_TO_PROTECTED)
        self.assertEqual((m.read(pm.LAST_FAULT) >> 8) & 0xFF, 3)
        self.assertEqual((m.read(pm.LAST_FAULT) >> 17) & 0x7F, 0)
        self.assertEqual(m.read(pm.FAULT_ADDR_LO), 0x20000)
        self.assertEqual(m.check_access(0x90000, True, False), (True, 0))
        # protected mode
        m.write(pm.CTL, 3)  # enable + force
        self.assertEqual(m.check_access(0x20000, True, True), (True, 0))
        self.assertEqual(m.check_access(0x90000, False, True), (True, 0))
        ok, code = m.check_access(0x90000, True, True, master=5)
        self.assertFalse(ok)
        self.assertEqual(code, pm.FAULT_PROTECTED_WRITE_UNPROTECTED)
        self.assertEqual((m.read(pm.LAST_FAULT) >> 8) & 0xFF, 5)
        self.assertEqual(m.check_access(0x40040, True, True), (True, 0))
        # Context mask mode.
        m.write(pm.CTL, 0)
        m.write(pm.CTX_PROT_MASK, 0x4)
        m.write(pm.CTL, 5)  # enable + ctx mode
        self.assertFalse(m.protected_master(1))
        self.assertTrue(m.protected_master(2))
        self.assertEqual(m.check_access(0x20000, False, False), (False, 1))
        self.assertEqual(m.check_access(0x20000, False, True), (True, 0))

    def test_clear_faults(self):
        m = pm.ProtectedMemoryModel()
        m.write(pm.CTL, 0x10)
        self.assertEqual(m.read(pm.FAULTS), 1)
        m.write(pm.CTL, 0x8)
        self.assertEqual(m.read(pm.FAULTS), 0)
        self.assertFalse(m.fault_latched)
        self.assertEqual(m.read(pm.LAST_FAULT), 0)


if __name__ == "__main__":
    unittest.main()
