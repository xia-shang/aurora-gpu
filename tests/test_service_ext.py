#!/usr/bin/env python3
"""Unit tests for the G7 closure service/query/preemption/telemetry model."""
import unittest

from service_ext_model import (
    ServiceExtModel, svc_query_arg,
    CMD_HEARTBEAT, CMD_IRQ_STATS, CMD_BOOT_INFO, CMD_SCHED_QUERY,
    CMD_SVC_QUERY, F_BOOT_INFO_INITIAL, F_SCHED_PREEMPT_STATUS,
    F_SCHED_PREEMPT_CYCLES, F_SCHED_STATE, F_SCHED_STATE_VALUE,
    SCHED_ERR_DESC,
)
from service_split_model import ServiceSplitModel, SVC_SEC, SVC_PM


class TestServiceExtModel(unittest.TestCase):
    def setUp(self):
        self.svc = ServiceSplitModel()
        self.m = ServiceExtModel(self.svc)

    def test_fixed_telemetry_queries(self):
        self.assertIsNone(self.m.predict(CMD_HEARTBEAT, 0))
        self.assertEqual(self.m.predict(CMD_IRQ_STATS, 0), (0, 0))
        self.assertEqual(self.m.predict(CMD_BOOT_INFO, 0),
                         (F_BOOT_INFO_INITIAL, 0))
        self.assertEqual(self.m.predict(CMD_SCHED_QUERY,
                                        F_SCHED_PREEMPT_STATUS), (0, 0))
        self.assertEqual(self.m.predict(CMD_SCHED_QUERY,
                                        F_SCHED_PREEMPT_CYCLES), (0, 0))
        self.assertEqual(self.m.predict(CMD_SCHED_QUERY, F_SCHED_STATE),
                         (F_SCHED_STATE_VALUE, 0))
        self.assertEqual(self.m.predict(CMD_SCHED_QUERY, 0x0901),
                         (SCHED_ERR_DESC, 1))

    def test_service_query_closure_and_error_evidence(self):
        # Open reset-default SEC/PM query fields stay readable and deterministic.
        self.assertEqual(self.m.predict(CMD_SVC_QUERY,
                                        svc_query_arg(SVC_PM, 7)),
                         (0, 0))
        self.assertEqual(self.m.predict(CMD_SVC_QUERY,
                                        svc_query_arg(SVC_SEC, 7)),
                         (0x00007474, 0))
        # Invalid selector is rejected through the existing G74 front-end and
        # updates only the addressed service evidence.
        self.assertEqual(self.m.predict(CMD_SVC_QUERY,
                                        svc_query_arg(SVC_SEC, 9)),
                         (1, 1))
        self.assertEqual(self.svc.rejects[SVC_SEC], 1)
        self.assertEqual(self.svc.rejects[SVC_PM], 0)
        self.assertEqual(self.svc.fault_latched[SVC_SEC], True)
        self.assertEqual(self.svc.fault_latched[SVC_PM], False)


if __name__ == "__main__":
    unittest.main()
