#!/usr/bin/env python3
"""Unit tests for the independent G7.4 service-split model."""
import unittest

from service_split_model import (
    ServiceSplitModel, CAP_VALUE, SVC_PM, SVC_SEC,
    OP_CLAIM, OP_AUTH, OP_RELEASE, OP_QUERY, OP_CLEAR,
    ERR_ARG, ERR_LOCKED, ERR_OPEN, ERR_OWNER, ERR_AUTH,
)


def ao(svc, owner):
    return (svc << 24) | ((owner & 0xFF) << 16)


def qarg(svc, field):
    return (svc << 24) | ((field & 0xFF) << 16)


class TestServiceSplitModel(unittest.TestCase):
    def setUp(self):
        self.m = ServiceSplitModel()

    def test_reset_defaults_and_cap(self):
        regs = self.m.registers()
        self.assertEqual(len(regs), 24)
        self.assertEqual(regs[0], CAP_VALUE)
        self.assertEqual(regs[1], 0)
        self.assertEqual(regs[2:4], [0, 0])
        self.assertEqual(regs[4:14], [0] * 10)
        self.assertEqual(regs[14:21] + [regs[22], regs[23]], [0] * 9)
        self.assertEqual(regs[21], 0x00007474)
        self.assertEqual(self.m.pwr_ctl, 0)
        self.assertEqual(self.m.sec_domain, 0x00007474)

    def test_claim_lock_auth_oneshot_release(self):
        self.assertEqual(self.m.control(OP_CLAIM, ao(SVC_PM, 0x11)), (0, 0))
        self.assertEqual(self.m.control(OP_CLAIM, ao(SVC_PM, 0x22)),
                         (ERR_LOCKED, 1))
        self.assertEqual(self.m.gate_service(0x50, 0x0101),
                         (ERR_AUTH, 1))
        self.assertEqual(self.m.control(OP_AUTH, ao(SVC_PM, 0x22)),
                         (ERR_OWNER, 1))
        self.assertEqual(self.m.control(OP_AUTH, ao(SVC_PM, 0x11)), (0, 0))
        self.assertIsNone(self.m.gate_service(0x50, 0x0101))
        # One-shot grant is consumed.
        self.assertEqual(self.m.gate_service(0x50, 0x0101),
                         (ERR_AUTH, 1))
        self.m.complete_service(0x50, 0x0101, 0x0101, 0)
        self.m.pwr_ctl = 0x0101
        regs = self.m.registers()
        self.assertEqual(regs[1] & 0x3, 0x1)
        self.assertEqual(regs[11], 0x0101)  # PM domain
        self.assertEqual(self.m.control(OP_AUTH, ao(SVC_PM, 0x11)), (0, 0))
        self.assertEqual(self.m.control(OP_RELEASE, ao(SVC_PM, 0x11)),
                         (0, 0))
        self.assertIsNone(self.m.gate_service(0x50, 0))  # open again
        self.m.complete_service(0x50, 0, 0, 0)
        self.m.pwr_ctl = 0

    def test_service_isolation_and_clear(self):
        self.m.control(OP_CLAIM, ao(SVC_PM, 0x11))
        self.m.control(OP_AUTH, ao(SVC_PM, 0x22))
        self.m.gate_service(0x50, 0x0303)
        self.m.control(OP_CLAIM, ao(SVC_SEC, 0x33))
        self.m.gate_service(0x61, 0x3600)
        pm_before = self.m.registers()[4:14]
        sec_before = self.m.registers()[14:24]
        self.assertEqual(pm_before[1], 0x00020200)  # 0 acc,2 rej,2 flt
        self.assertEqual(sec_before[1], 0x00010100)
        self.assertEqual(self.m.control(OP_CLEAR, ao(SVC_SEC, 0x33)),
                         (0, 0))
        regs = self.m.registers()
        self.assertEqual(regs[4:14], pm_before)
        self.assertEqual(regs[14], 0x00003301)  # lock/owner kept, fault clear
        self.assertEqual(regs[15:21] + [regs[22], regs[23]], [0] * 8)
        self.assertEqual(regs[21], 0x00007474)  # domain preserved
        self.assertEqual(self.m.control(OP_CLEAR, ao(SVC_PM, 0x11)), (0, 0))
        regs = self.m.registers()
        self.assertEqual(regs[4], 0x00001101)  # lock/owner kept
        self.assertEqual(regs[5:11] + [regs[12], regs[13]], [0] * 8)
        self.assertEqual(regs[11], 0)
        self.assertEqual(regs[14], 0x00003301)

    def test_query_and_invalid_args(self):
        self.m.control(OP_CLAIM, ao(SVC_SEC, 0x33))
        self.assertEqual(self.m.control(OP_QUERY, qarg(SVC_SEC, 0)),
                         (0x80003301, 0))
        self.assertEqual(self.m.control(OP_QUERY, qarg(SVC_SEC, 9)),
                         (ERR_ARG, 1))
        self.assertEqual(self.m.control(OP_QUERY, qarg(7, 0)),
                         (ERR_ARG, 1))
        regs = self.m.registers()
        self.assertEqual(regs[15], 0x00010100)
        self.assertEqual(regs[4:14], [0] * 10)
        # Invalid service id mutates no service.
        self.assertEqual(self.m.control(OP_CLAIM, ao(3, 0x11)),
                         (ERR_ARG, 1))
        self.assertEqual(self.m.registers()[4:14], [0] * 10)

    def test_handler_failure_and_reset(self):
        self.m.control(OP_CLAIM, ao(SVC_SEC, 0x33))
        self.m.control(OP_AUTH, ao(SVC_SEC, 0x33))
        self.assertIsNone(self.m.gate_service(0x61, 0x2A00))
        self.m.complete_service(0x61, 0x2A00, 0x00000174, 1, 1)
        regs = self.m.registers()
        self.assertEqual(regs[14], 0x61013305)
        self.assertEqual(regs[15], 0x01010100)
        self.assertEqual(regs[20], 0x01016101)
        self.m.pwr_ctl = 0x55
        self.m.reset()
        regs = self.m.registers()
        self.assertEqual(regs[1], 0)
        self.assertEqual(regs[4:11] + [regs[12], regs[13]], [0] * 9)
        self.assertEqual(regs[14:21] + [regs[22], regs[23]], [0] * 9)
        self.assertEqual(regs[11], 0x55)  # domain persists across reset
        self.assertEqual(regs[21], 0x00007474)


if __name__ == "__main__":
    unittest.main()
