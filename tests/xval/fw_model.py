# SPDX-License-Identifier: Apache-2.0
"""Combined firmware/NVM/update/queue/runtime fault model (Batch 14 X4).

The persistent slot model and SHA-256 verified update protocol reuse the
independent ``run_fwpwr_sim.UpdateModel`` contract.  This module composes it
with:

* service-split authorization (``service_split_model``) so unauthorized
  update/power accesses are rejected without mutating slot/queue state;
* durable queue-descriptor state (READY/DONE/FAULT, in-flight RUNNING) across
  warm MCU reset and cold firmware reload;
* boot/update/queue/runtime fault injection and deterministic recovery with an
  action log of exact ``(op, arg, reply, status)`` and persistent register
  snapshots.

The persistent NVM is the checked-in bounded persistent-register/slot model,
not flash/NVM media or a root-of-trust.
"""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[1]
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from run_fwpwr_sim import (  # noqa: E402
    CMD_BOOT_INFO,
    CMD_PING,
    CMD_UPDATE_ACTIVATE,
    CMD_UPDATE_CHECK,
    CMD_UPDATE_COMMIT,
    CMD_UPDATE_PAYLOAD,
    CMD_UPDATE_PREPARE,
    CMD_UPDATE_VERIFY,
    F_ACTIVE,
    F_COMMITTED,
    F_PENDING,
    F_VALID,
    UPD_BAD_VERSION,
    UPD_HDR,
    UPD_MAGIC,
    UPD_NOT_READY,
    UPD_OK,
    UPD_PAYLOAD,
    UPD_RECOVERED,
    UPD_BAD_HASH,
    UpdateModel,
    sha_words,
)
from service_split_model import (  # noqa: E402
    OP_AUTH,
    OP_CLAIM,
    OP_CLEAR,
    OP_QUERY,
    OP_RELEASE,
    SVC_SEC,
    ServiceSplitModel,
)

STATE_READY = 2
STATE_RUNNING = 3
STATE_DONE = 5
STATE_FAULT = 6
QUEUE_FAULT_RESTORE = 0x60
MCU_PERSIST_F_INFLIGHT = 2


class QueueDesc:
    def __init__(self, qid: int, ring: int, fence: int, engine: int,
                 state: int = STATE_READY):
        self.qid = qid
        self.ring = ring
        self.fence = fence
        self.engine = engine
        self.state = state
        self.owner = 0
        self.aux = 0
        self.valid = True

    def snapshot(self) -> dict:
        return dict(qid=self.qid, ring=self.ring, fence=self.fence,
                    engine=self.engine, state=self.state, owner=self.owner,
                    aux=self.aux, valid=self.valid)


class FirmwareClosureModel:
    def __init__(self) -> None:
        self.update = UpdateModel()
        self.queues: dict[int, QueueDesc] = {}
        self.log: list[dict] = []
        self.queue_log: list[dict] = []
        self.boot_count = 1
        self.warm_resets = 0
        self.cold_reboots = 0
        self.restore_faults = 0

    # ---------------------------------------------------------- helpers
    @staticmethod
    def service_owner(service: int, owner: int) -> int:
        return ((service & 0xFF) << 24) | ((owner & 0xFF) << 16)

    def _record(self, op: int, arg: int, reply: int, status: int) -> None:
        self.log.append(dict(op=op, arg=arg & 0xFFFFFFFF,
                             reply=reply & 0xFFFFFFFF,
                             status=status & 0xFFFFFFFF))

    def stage_update(self, version: int, payload: bytes = b"\0\0\0\0",
                     *, corrupt: bool = False) -> int:
        assert len(payload) % 4 == 0
        words = [UPD_MAGIC, version, len(payload), 0,
                 (UPD_MAGIC + version + len(payload)) & 0xFFFFFFFF,
                 0, 0, 0] + sha_words(payload)
        for i, word in enumerate(words):
            self.update.write_word(UPD_HDR + 4 * i, word)
        for i, word in enumerate(struct.unpack(
                "<%dI" % (len(payload) // 4), payload)):
            self.update.write_word(UPD_PAYLOAD + 4 * i, word)
        if corrupt:
            self.update.write_word(UPD_PAYLOAD, 1)
        return UPD_HDR

    def tamper_payload(self, word: int = 0xFFFFFFFF) -> None:
        self.update.write_word(UPD_PAYLOAD, word)

    def restore_payload(self) -> None:
        self.update.write_word(UPD_PAYLOAD, 0)

    # ------------------------------------------------------ firmware ops
    def mb(self, op: int, arg: int = 0) -> tuple[int, int]:
        arg &= 0xFFFFFFFF
        u = self.update
        fail = None
        if op >= 0x80:
            reply, status = u.service.control(op, arg)
        elif u.service.service_of(op) is not None:
            gate = u.service.gate_service(op, arg)
            if gate is not None:
                reply, status = gate
            else:
                if op == CMD_BOOT_INFO:
                    reply, status = u.boot_info, 0
                elif op == CMD_UPDATE_CHECK:
                    reply, status, fail = u.update_check(arg)
                elif op in (CMD_UPDATE_PREPARE, CMD_UPDATE_PAYLOAD,
                            CMD_UPDATE_VERIFY, CMD_UPDATE_COMMIT,
                            CMD_UPDATE_ACTIVATE):
                    reply, status, fail = u.update_proto(op, arg)
                elif op == CMD_PING:
                    reply, status = arg, 0
                else:
                    raise AssertionError(f"unhandled mailbox op 0x{op:x}")
                u.service.complete_service(op, arg, reply, status, fail)
        elif op == CMD_PING:
            reply, status = arg, 0
        else:
            # Queue/runtime command outside the update service.  The caller
            # composes queue state explicitly via queue_* methods; here we
            # model the generic acknowledgement and log it.
            if op == 0x4B:  # CQ config fault injection argument bit0/1
                status = 2 if (arg & 0x1F) == 0 or (arg & 0x1F) < 32 else 0
                reply = 0
            else:
                reply, status = 0, 0
        u.sec_domain = u.pack_domain()
        u.service.sec_domain = u.sec_domain
        self._record(op, arg, reply, status)
        return reply, status

    # ------------------------------------------------------- queue state
    def queue_configure(self, qid: int, ring: int, fence: int,
                        engine: int) -> QueueDesc:
        q = QueueDesc(qid, ring, fence, engine, STATE_READY)
        self.queues[qid] = q
        self.queue_log.append(dict(action="configure", **q.snapshot()))
        return q

    def queue_complete(self, qid: int) -> None:
        q = self.queues[qid]
        q.state = STATE_DONE
        self.queue_log.append(dict(action="complete", **q.snapshot()))

    def queue_start(self, qid: int) -> None:
        q = self.queues[qid]
        q.state = STATE_RUNNING
        self.queue_log.append(dict(action="start", **q.snapshot()))

    def queue_fault(self, qid: int, code: int) -> None:
        q = self.queues[qid]
        q.state = STATE_FAULT
        q.aux = code & 0xFFFFFFFF
        self.queue_log.append(dict(action="fault", code=code, **q.snapshot()))

    def _restore_queues(self, *, cold: bool) -> int:
        restored = 0
        for qid, q in sorted(self.queues.items()):
            if q.state == STATE_READY:
                # Firmware re-arms persisted READY packet queues after reset.
                q.state = STATE_READY
                restored += 1
                self.queue_log.append(
                    dict(action="restore_ready", **q.snapshot()))
            elif q.state == STATE_DONE:
                restored += 1
                self.queue_log.append(
                    dict(action="restore_done", **q.snapshot()))
            elif q.state == STATE_FAULT:
                restored += 1
                self.queue_log.append(
                    dict(action="restore_fault", **q.snapshot()))
            elif q.state == STATE_RUNNING and cold:
                q.state = STATE_FAULT
                q.aux = QUEUE_FAULT_RESTORE
                self.restore_faults += 1
                self.queue_log.append(
                    dict(action="inflight_fault", code=QUEUE_FAULT_RESTORE,
                         **q.snapshot()))
        return restored

    def warm_reset(self) -> int:
        self.warm_resets += 1
        self.boot_count += 1
        restored = self._restore_queues(cold=False)
        self.update.service.reset()
        return restored

    def power_fail_reboot(self) -> None:
        """Cold firmware reload / simulated power loss: boot protocol + queue."""
        self.cold_reboots += 1
        self.boot_count += 1
        self.update.service.reset()
        self.update.boot_reload()
        self._restore_queues(cold=True)

    def nvm_wipe(self) -> None:
        self.queues.clear()
        self.queue_log.append(dict(action="wipe"))
        # Firmware A2c slot metadata survives this bounded model; only queue
        # persistence is explicitly wiped here.

    # ------------------------------------------------------------ matrix
    def run_matrix(self) -> dict:
        """Directed combined boot/update/queue/runtime fault/recovery run."""
        # 1. Boot/update/service auth fault plus valid live update.
        self.mb(CMD_PING, 0x11111111)
        self.mb(OP_CLAIM, self.service_owner(SVC_SEC, 0x33))
        self.mb(OP_AUTH, self.service_owner(SVC_SEC, 0x22))
        self.stage_update(0x75)
        self.mb(CMD_UPDATE_PREPARE, UPD_HDR)
        for op, arg in ((CMD_UPDATE_PREPARE, UPD_HDR),
                        (CMD_UPDATE_PAYLOAD, 0),
                        (CMD_UPDATE_VERIFY, 0),
                        (CMD_UPDATE_COMMIT, 0),
                        (CMD_UPDATE_ACTIVATE, 0)):
            self.mb(OP_AUTH, self.service_owner(SVC_SEC, 0x33))
            self.mb(op, arg)
        self.mb(OP_RELEASE, self.service_owner(SVC_SEC, 0x33))
        update75_flags = [s.flags for s in self.update.slots]
        active75 = self.update.active_slot()
        floor75 = self.update.floor
        # 2. Queue job completes and persists; another READY persists across
        #    warm reset; an in-flight RUNNING job faults on cold reload.
        self.queue_configure(0, 0x51000, 0x701, 2)
        self.queue_complete(0)
        self.queue_configure(1, 0x52000, 0x702, 2)
        self.queue_start(1)
        self.queue_fault(1, 0x57)
        self.queue_configure(2, 0x53000, 0x703, 2)
        self.queue_start(2)
        self.queue_configure(3, 0x54000, 0x704, 1)
        restored = self.warm_reset()
        q_snapshot_after_warm = {
            qid: q.snapshot() for qid, q in sorted(self.queues.items())}
        # 3. Pending committed update 0x76 interrupted before activation by
        #    power-fail; reload completes activation with exact status.
        self.stage_update(0x76)
        self.mb(CMD_UPDATE_PREPARE, UPD_HDR)
        self.mb(CMD_UPDATE_PAYLOAD, 0)
        self.mb(CMD_UPDATE_VERIFY, 0)
        self.mb(CMD_UPDATE_COMMIT, 0)
        pre_reboot_floor = self.update.floor
        self.power_fail_reboot()
        post_reboot_active = self.update.active_slot()
        post_reboot_flags = [s.flags for s in self.update.slots]
        post_reboot_floor = self.update.floor
        post_reboot_ver = self.update.slots[post_reboot_active].ver
        post_reboot_status = self.update.last_status
        post_reboot_queue2 = self.queues[2].snapshot()
        # 4. Tampered pending payload triggers boot-time rollback to prior
        #    slot; floor stays; downgrade rejected; payload restored and ping.
        self.stage_update(0x77)
        self.mb(CMD_UPDATE_PREPARE, UPD_HDR)
        self.mb(CMD_UPDATE_PAYLOAD, 0)
        self.mb(CMD_UPDATE_VERIFY, 0)
        self.mb(CMD_UPDATE_COMMIT, 0)
        self.tamper_payload()
        rollback_before = self.update.rollback_count
        self.power_fail_reboot()
        rollback_after = self.update.rollback_count
        rollback_status = self.update.last_status
        rollback_active = self.update.active_slot()
        rollback_ver = self.update.slots[rollback_active].ver
        self.restore_payload()
        self.stage_update(0x76)
        downgrade_code = self.mb(CMD_UPDATE_PREPARE, UPD_HDR)[1]
        downgrade_rejected = self.update.rejected
        self.stage_update(0x78)
        corrupt_code = self.mb(CMD_UPDATE_PREPARE, UPD_HDR)[1]
        # verify corrupted payload completes with BAD_HASH and no activation.
        self.stage_update(0x78, corrupt=True)
        self.mb(CMD_UPDATE_PREPARE, UPD_HDR)
        self.mb(CMD_UPDATE_PAYLOAD, 0)
        verify_code = self.mb(CMD_UPDATE_VERIFY, 0)[1]
        # 5. Explicit firmware queue wipe clears persistence, warm reset
        #    restores nothing; runtime ping still answers.
        self.nvm_wipe()
        self.warm_reset()
        self.mb(CMD_PING, 0xCAFEBABE)
        return dict(
            update75_flags=update75_flags,
            active75=active75, floor75=floor75,
            log=list(self.log),
            queue_log=list(self.queue_log),
            warm_restored=restored,
            q_after_warm=q_snapshot_after_warm,
            pre_reboot_floor=pre_reboot_floor,
            post_reboot_active=post_reboot_active,
            post_reboot_flags=post_reboot_flags,
            post_reboot_floor=post_reboot_floor,
            post_reboot_ver=post_reboot_ver,
            post_reboot_status=post_reboot_status,
            post_reboot_queue2=post_reboot_queue2,
            rollback_delta=rollback_after - rollback_before,
            rollback_status=rollback_status,
            rollback_active=rollback_active,
            rollback_ver=rollback_ver,
            downgrade_status=downgrade_code,
            downgrade_rejected=downgrade_rejected,
            corrupt_prepare_status=corrupt_code,
            corrupt_verify_status=verify_code,
            final_queues={qid: q.snapshot()
                          for qid, q in sorted(self.queues.items())},
            boot_count=self.boot_count,
            restore_faults=self.restore_faults,
            final_floor=self.update.floor,
            final_active_ver=self.update.slots[
                self.update.active_slot()].ver,
            final_ping=self.log[-1],
        )
