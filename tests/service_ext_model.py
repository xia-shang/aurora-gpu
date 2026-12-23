#!/usr/bin/env python3
"""Independent G7 closure model for existing firmware service/query/preemption
and telemetry surfaces (no new firmware opcode or wire format).

The closure matrix is assembled from already-implemented surfaces:
* G74 RTL service/query front-end (`MCU_CMD_SVC_QUERY` 0x83, selectors 0..8)
  modelled by ``service_split_model.ServiceSplitModel``;
* firmware read-only commands kept unchanged: heartbeat 0x02 (dynamic),
  IRQ diagnostics 0x19, boot/update info 0x1d, and scheduler query 0x43
  preemption fields (queue 0, field 3 status / field 4 cycles).

This module models the fixed initial telemetry values and delegates service
queries to the independent service-split model, so the full-RTL script can
compare every deterministic reply and the 24-word G74 window.
"""
from __future__ import annotations

CAP_VALUE = 0x00000301  # existing MCU_SVC_EXT_CAP_VALUE / G74 CAP info

CMD_HEARTBEAT = 0x02
CMD_IRQ_STATS = 0x19
CMD_BOOT_INFO = 0x1D
CMD_SCHED_QUERY = 0x43
CMD_SVC_QUERY = 0x83
SCHED_ERR_DESC = 7

F_BOOT_INFO_INITIAL = 0x00000074
F_SCHED_STATE = (0 << 8) | 0
F_SCHED_PREEMPT_STATUS = (3 << 8) | 0  # arg = field<<8 | queue 0
F_SCHED_PREEMPT_CYCLES = (4 << 8) | 0
F_SCHED_STATE_VALUE = 0x000000F0  # EMPTY state, cp_ctx=CP_CTX_NONE low nibble
F_IRQ_STATS_INITIAL = 0


def svc_query_arg(svc: int, field: int) -> int:
    return ((svc & 0xFF) << 24) | ((field & 0xFF) << 16)


class ServiceExtModel:
    """Fixed/deterministic closure-query expectations around a service model."""

    def __init__(self, service_model):
        self.svc = service_model

    def predict(self, op: int, arg: int):
        """Return (reply, status) or None when the reply is dynamic (heartbeat)."""
        arg &= 0xFFFFFFFF
        if op == CMD_HEARTBEAT:
            return None
        if op == CMD_IRQ_STATS:
            return F_IRQ_STATS_INITIAL, 0
        if op == CMD_BOOT_INFO:
            return F_BOOT_INFO_INITIAL, 0
        if op == CMD_SCHED_QUERY:
            if arg == F_SCHED_PREEMPT_STATUS:
                return 0, 0
            if arg == F_SCHED_PREEMPT_CYCLES:
                return 0, 0
            if arg == F_SCHED_STATE:
                return F_SCHED_STATE_VALUE, 0
            return SCHED_ERR_DESC, 1
        if op == CMD_SVC_QUERY:
            return self.svc.control(op, arg)
        return 0xDEAD0000 | op, 1
