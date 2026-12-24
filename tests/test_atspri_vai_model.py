"""Unit tests for the extended AtsPriVai Python model."""
from __future__ import annotations

import sys
import unittest

sys.path.insert(0, "tests/vaiommu")
import atspri_model as am  # noqa: E402


def desc(**kw):
    defaults = dict(opcode=am.OP_PRG, access=am.ACCESS_READ, perm=0b1001,
                    form=am.FORM_BOUNDED, scope=am.SCOPE_GLOBAL, asid=1,
                    vmid=2, user=1, reserved=0)
    defaults.update(kw)
    return am.make_desc(**defaults)


def rt(pages=1, timeout=8, retries=1):
    return am.make_range_timeout(pages=pages, timeout=timeout,
                                 retries=retries)


class TestAtsPriVaiModel(unittest.TestCase):
    def make(self):
        m = am.AtsPriModel()
        m.host_write(am.CTL, 1)
        return m

    def enqueue_prg(self, m, asid=1, va=0x40000000, access=am.ACCESS_READ,
                    timeout=8, retries=1, **kw):
        m.host_write(am.DESC, desc(asid=asid, access=access), **kw)
        m.host_write(am.VA_LO, va & 0xFFFFFFFF, **kw)
        m.host_write(am.VA_HI, va >> 32, **kw)
        m.host_write(am.RANGE_TIMEOUT, rt(timeout=timeout, retries=retries),
                     **kw)
        m.host_write(am.DOORBELL, 1, **kw)

    def test_capability_and_response_queue_order(self):
        self.assertEqual(am.CAP_VALUE, 0x01403CFF)
        m = self.make()
        # Hold transport ready low so responses accumulate in the FIFO.
        m.host_write(am.CTL, 1)
        for i in range(4):
            m.host_write(am.CTL, 1, prg_ready=False)
            self.enqueue_prg(m, asid=i + 1, va=0x40000000 + i * 0x1000,
                             prg_ready=False)
            for _ in range(4):
                m.tick(None, 0, prg_ready=False)
        for _ in range(4):
            m.tick(None, 0, prg_ready=False)
        self.assertEqual(len(m.resp), 4)
        self.assertEqual(m.resp_peak, 4)
        self.assertEqual((m.read(am.STATUS) >> 12) & 0xF, 4)
        for _ in range(4):
            m.tick(None, 0, prg_ready=True)
        self.assertEqual(len(m.resp_log), 4)
        self.assertEqual([r["seq"] for r in m.resp_log], [0, 1, 2, 3])
        self.assertEqual([r["responseCode"] for r in m.resp_log], [0] * 4)

    def test_hold_timeout_retry_and_release(self):
        m = self.make()
        m.host_write(am.CTL, 3)  # enable + hold
        self.enqueue_prg(m, timeout=3, retries=2)
        for _ in range(8):
            m.tick(None, 0, prg_ready=True)
        self.assertGreaterEqual(m.timeouts, 2)
        self.assertGreaterEqual(m.retries_total, 2)
        self.assertEqual(m.state, "prg_resp")
        m.host_write(am.CTL, 1)
        for _ in range(4):
            m.tick(None, 0, prg_ready=True)
        self.assertEqual(len(m.resp_log), 1)
        self.assertEqual(m.resp_log[0]["responseCode"], am.RESP_SUCCESS)

    def test_abort_held_prg_and_prgi(self):
        m = self.make()
        m.host_write(am.CTL, 3)
        self.enqueue_prg(m, timeout=100, retries=2)
        for _ in range(2):
            m.tick(None, 0)
        m.host_write(am.CTL, 0xB)  # abort pulse + hold
        m.tick(None, 0)
        self.assertEqual(m.faults, 1)
        self.assertEqual(m.last_fault["code"], am.FAULT_ABORTED)
        self.assertEqual(m.resp[-1]["code"], am.RESP_ABORTED)
        m.host_write(am.CTL, 1)
        for _ in range(2):
            m.tick(None, 0)
        self.assertEqual(m.resp_log[-1]["responseCode"], am.RESP_ABORTED)
        # PRGI abort in dispatch wait with inv_busy high.
        m.host_write(am.DESC, desc(opcode=am.OP_PRGI, scope=am.SCOPE_ASID))
        m.host_write(am.RANGE_TIMEOUT, rt(timeout=100, retries=2))
        m.host_write(am.DOORBELL, 1)
        for _ in range(3):
            m.tick(None, 0, inv_busy=True)
        m.host_write(am.CTL, 0x9)
        m.tick(None, 0)
        self.assertEqual(m.last_fault["code"], am.FAULT_ABORTED)
        self.assertEqual(len(m.inv_log), 0)

    def test_translate_control_bits_and_engine_validation(self):
        m = self.make()
        m.host_write(am.CTL, 1 | (1 << 7) | (3 << 4))
        self.assertEqual(m.read(am.CTL), 1 | (1 << 7) | (3 << 4))
        self.enqueue_prg(m, asid=1, va=0x40000000, timeout=8, retries=1)
        for _ in range(4):
            m.tick(None, 0)
        self.assertEqual(len(m.resp_log), 1)
        self.assertEqual(m.resp_log[0]["responseCode"], am.RESP_SUCCESS)
        self.assertEqual(m.resp_log[0]["paddr"], 0)
        self.assertEqual(m.resp_log[0]["faultCode"], 0)
        self.assertEqual(m.resp_log[0]["pagesDone"], 0)
        m.host_write(am.CTL, 1 | (1 << 7) | (7 << 4))
        self.enqueue_prg(m, asid=2, va=0x40001000)
        self.assertEqual(m.last_fault["code"], am.FAULT_BAD_DESC)
        self.assertEqual(m.completed, 1)

    def test_terminal_failure_and_validation(self):
        m = self.make()
        m.host_write(am.CTL, 3)
        self.enqueue_prg(m, timeout=2, retries=0)
        for _ in range(5):
            m.tick(None, 0)
        m.host_write(am.CTL, 1)
        for _ in range(2):
            m.tick(None, 0)
        self.assertEqual(m.resp_log[-1]["responseCode"], am.RESP_FAILURE)
        self.assertTrue(m.last_comp["faulted"])
        self.assertTrue(m.last_comp["exhausted"])
        # disabled doorbell, bad permission, scope/canonical rejects
        m2 = am.AtsPriModel()
        m2.host_write(am.DESC, desc())
        m2.host_write(am.RANGE_TIMEOUT, rt())
        m2.host_write(am.DOORBELL, 1)
        self.assertEqual(m2.last_fault["code"], am.FAULT_DISABLED)
        m2.host_write(am.CTL, 1)
        for d, code in (
            (desc(form=1), am.FAULT_UNSUPPORTED_FORM),
            (desc(opcode=3), am.FAULT_UNSUPPORTED_OPCODE),
            (desc(access=5), am.FAULT_UNSUPPORTED_ACCESS),
            (desc(perm=0b0010), am.FAULT_BAD_PERMISSION),
            (desc(user=0, perm=0b1001), am.FAULT_PRIVILEGE),
            (desc(access=am.ACCESS_WRITE), am.FAULT_PERMISSION),
        ):
            m2.host_write(am.DESC, d)
            m2.host_write(am.RANGE_TIMEOUT, rt())
            m2.host_write(am.DOORBELL, 1)
            m2.tick(None, 0)
            self.assertEqual(m2.last_fault["code"], code,
                             f"desc {d:#x}")


if __name__ == "__main__":
    unittest.main()
