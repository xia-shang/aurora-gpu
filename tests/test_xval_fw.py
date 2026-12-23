# SPDX-License-Identifier: Apache-2.0
"""Batch 14 X4: firmware/NVM/update/queue/runtime combined fault tests."""

from __future__ import annotations

import unittest

from tests.xval.fw_model import (
    FirmwareClosureModel,
    MCU_PERSIST_F_INFLIGHT,
    QUEUE_FAULT_RESTORE,
    STATE_DONE,
    STATE_FAULT,
    STATE_READY,
    STATE_RUNNING,
)
from service_split_model import SVC_SEC
from run_xval_fw_sim import RollbackUpdateModel


class FirmwareClosureModelTests(unittest.TestCase):
    def test_combined_matrix_exact_state_and_log(self):
        r = FirmwareClosureModel().run_matrix()
        # Valid live update 0x75 activated slot 1 and persisted floor 0x75.
        self.assertEqual(r["update75_flags"], [0x09, 0x0B])
        self.assertEqual(r["active75"], 1)
        self.assertEqual(r["floor75"], 0x75)
        # Warm reset restored DONE/FAULT/RUNNING persisted queue descriptors.
        self.assertEqual(r["warm_restored"], 3)
        q = r["q_after_warm"]
        self.assertEqual(q[0]["state"], STATE_DONE)
        self.assertEqual(q[1]["state"], STATE_FAULT)
        self.assertEqual(q[1]["aux"], 0x57)
        self.assertEqual(q[2]["state"], STATE_RUNNING)
        self.assertEqual(q[3]["state"], STATE_READY)
        self.assertEqual((q[0]["fence"], q[1]["fence"], q[2]["fence"],
                          q[3]["fence"]), (0x701, 0x702, 0x703, 0x704))
        # Committed update 0x76 power-fail before activation: boot completes
        # activation (UPD_RECOVERED=12) and persists floor 0x76.
        self.assertEqual(r["post_reboot_active"], 0)
        self.assertEqual(r["post_reboot_flags"], [0x0B, 0x09])
        self.assertEqual(r["post_reboot_ver"], 0x76)
        self.assertEqual(r["post_reboot_status"], 12)
        self.assertEqual(r["post_reboot_floor"], 0x76)
        # Cold reload faults the in-flight RUNNING queue with restore code.
        q2 = r["post_reboot_queue2"]
        self.assertEqual(q2["state"], STATE_FAULT)
        self.assertEqual(q2["aux"], QUEUE_FAULT_RESTORE)
        self.assertEqual(r["restore_faults"], 1)
        # Tampered committed payload rolls back to slot 1/0x76.
        self.assertEqual(r["rollback_delta"], 1)
        self.assertEqual(r["rollback_status"], 4)  # BAD_HASH
        self.assertEqual(r["rollback_active"], 0)
        self.assertEqual(r["rollback_ver"], 0x76)
        # Downgrade rejected, corrupt verify rejected, wipe clears queues.
        self.assertEqual(r["downgrade_status"], 1)
        self.assertEqual(r["downgrade_rejected"], 1)
        self.assertEqual(r["corrupt_prepare_status"], 0)
        self.assertEqual(r["corrupt_verify_status"], 1)
        self.assertEqual(r["final_queues"], {})
        self.assertEqual(r["final_floor"], 0x76)
        self.assertEqual(r["final_active_ver"], 0x76)
        self.assertEqual(r["final_ping"],
                         {"op": 1, "arg": 0xCAFEBABE,
                          "reply": 0xCAFEBABE, "status": 0})
        # Exact action log: unauthorized access rejected without update
        # mutation; subsequent authenticated operations succeed.
        log = r["log"]
        self.assertEqual(log[0]["op"], 0x01)
        self.assertEqual(log[0]["reply"], 0x11111111)
        self.assertEqual((log[1]["op"], log[1]["status"]), (0x80, 0))
        self.assertEqual((log[2]["op"], log[2]["status"]), (0x81, 1))
        self.assertEqual((log[3]["op"], log[3]["status"]), (0x63, 1))
        self.assertEqual((log[5]["op"], log[5]["status"]), (0x63, 0))
        # Seven update-service auth/op pairs then release at log[14].
        self.assertEqual((log[14]["op"], log[14]["status"]), (0x82, 0))
        self.assertEqual(len(log), 29)

    def test_service_authorization_does_not_mutate_on_reject(self):
        m = FirmwareClosureModel()
        before = [s.as_dict() for s in m.update.slots]
        m.mb(0x80, (SVC_SEC << 24) | (0x33 << 16))  # claim
        m.stage_update(0x75)
        # Unauthenticated prepare is rejected by the service gate.
        reply, status = m.mb(0x63, 0x3600)
        self.assertEqual(status, 1)
        self.assertEqual(m.update.slots[0].as_dict(), before[0])
        self.assertEqual(m.update.slots[1].as_dict(), before[1])
        self.assertEqual(m.update.accepted, 0)
        self.assertEqual(m.log[-1]["status"], 1)

    def test_update_out_of_order_and_tamper_matrix(self):
        m = FirmwareClosureModel()
        m.stage_update(0x75)
        # Open default allows out-of-order ops to be rejected NOT_READY.
        _, st = m.mb(0x64, 0)  # payload without prepare
        self.assertEqual((st, (m.update.boot_info >> 8) & 0xFF), (1, 13))
        _, st = m.mb(0x65, 0)  # verify without payload
        self.assertEqual(st, 1)
        _, st = m.mb(0x66, 0)  # commit without verify
        self.assertEqual(st, 1)
        _, st = m.mb(0x67, 0)  # activate without commit
        self.assertEqual(st, 1)
        # Prepare/payload then tampered payload at verify: BAD_HASH.
        m.mb(0x63, 0x3600)
        m.mb(0x64, 0)
        m.tamper_payload()
        _, st = m.mb(0x65, 0)
        self.assertEqual(st, 1)
        self.assertEqual(m.update.last_status, 4)
        # Candidate invalidated; restore payload and retry correctly.
        m.restore_payload()
        m.stage_update(0x75)
        self.assertEqual(m.mb(0x63, 0x3600)[1], 0)
        self.assertEqual(m.mb(0x64, 0)[1], 0)
        self.assertEqual(m.mb(0x65, 0)[1], 0)
        self.assertEqual(m.mb(0x66, 0)[1], 0)
        self.assertEqual(m.mb(0x67, 0)[1], 0)
        self.assertEqual(m.update.active_slot(), 1)
        self.assertEqual(m.update.floor, 0x75)

    def test_explicit_rollback_update_model_contract(self):
        m = RollbackUpdateModel()
        m.slots[0].flags = 0x01  # only valid; no other valid/boot-ok slot
        m.slots[0].ver = 0x74
        v, status = m.boot_rollback()
        self.assertEqual(status, 1)
        self.assertEqual(v & 0xFF, 0x74)
        self.assertEqual((v >> 8) & 0xFF, 7)  # NO_ROLLBACK_SLOT
        self.assertEqual(m.last_fault, 7 | (1 << 8) | (2 << 16))
        # Successful explicit rollback: slot0 active/boot-ok, leaving slot1
        # active cleared but valid; floor does not decrease; status 6.
        m = RollbackUpdateModel()
        m.slots[0].flags = 0x09
        m.slots[0].ver = 0x74
        m.slots[1].flags = 0x0B
        m.slots[1].ver = 0x75
        m.floor = 0x75
        v, status = m.boot_rollback()
        self.assertEqual(status, 0)
        self.assertEqual(v, 0x00000674)
        self.assertEqual(m.active_slot(), 0)
        self.assertEqual(m.slots[0].flags, 0x0B)
        self.assertEqual(m.slots[1].flags, 0x01)
        self.assertEqual(m.floor, 0x75)
        self.assertEqual(m.rollback_count, 1)
        self.assertEqual(m.boot_info, 0x00000674)

    def test_queue_persistence_and_wipe_matrix(self):
        m = FirmwareClosureModel()
        m.queue_configure(0, 0x1000, 1, 2)
        m.queue_complete(0)
        m.queue_configure(1, 0x2000, 2, 2)
        m.queue_start(1)
        m.queue_configure(2, 0x3000, 3, 1)
        # Warm reset preserves all and faults nothing for non-cold restore.
        self.assertEqual(m.warm_reset(), 2)
        self.assertEqual(m.queues[0].state, STATE_DONE)
        self.assertEqual(m.queues[1].state, STATE_RUNNING)
        self.assertEqual(m.queues[2].state, STATE_READY)
        self.assertEqual(m.restore_faults, 0)
        # Cold power fail marks RUNNING as restored fault 0x60.
        m.power_fail_reboot()
        self.assertEqual(m.queues[1].state, STATE_FAULT)
        self.assertEqual(m.queues[1].aux, QUEUE_FAULT_RESTORE)
        self.assertEqual(m.restore_faults, 1)
        self.assertEqual(
            any(e["action"] == "inflight_fault" and
                e["code"] == QUEUE_FAULT_RESTORE and
                e["qid"] == 1 for e in m.queue_log), True)
        logs = m.queue_log
        self.assertEqual(logs[-3]["action"], "restore_done")
        self.assertEqual(logs[-2]["action"], "inflight_fault")
        self.assertEqual(logs[-1]["action"], "restore_ready")
        # Explicit wipe drops persistence and subsequent reset restores zero.
        m.nvm_wipe()
        self.assertEqual(m.warm_reset(), 0)
        self.assertEqual(m.queues, {})


if __name__ == "__main__":
    unittest.main()
