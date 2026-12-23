#!/usr/bin/env python3
"""Offline bounded full event-queue/coherence timing integration (v6).

This module extends the recorded-evidence offline structural models in
``timing_v5.py`` and ``timing_v5_coh.py`` with a bounded, deterministic,
pure-Python integration of the command processor (CP), compute unit (CU),
DMA engine, MCU completion/event path, L2 slices, recorded memory controller
and DRAM stage, and a bounded completion queue (CQ).

The implementation deliberately reuses the v5 coherence/write-back event
session as the memory/coherence backend: engine events are scheduled in the
same bounded deterministic ``(cycle, priority, sequence)`` event queue, and
engine memory requests enter the existing coherent L1/L2/MSHR/snoop/write-back
path.  This is still an **offline** structural model: it is not wired into
gem5's C++/Python event queue or classic/Ruby cache model, changes no
RTL/gem5/CMake/MMIO/ISA source, and claims no new RTL measurement.

Calibration/evidence boundary
-----------------------------
* The L2 event-burst fit/held-out split and the memory-controller contract
  are inherited unchanged from the recorded-RTL evidence in
  ``timing_baseline_v5_coh.json`` / ``timing_baseline_v5.json`` (no refit).
* Engine and completion-queue capacities/write widths are anchored to
  checked-in RTL/bench counter evidence recorded in ``docs/06-verification.md``
  (A2g 8-entry pending completion FIFO/high-water 8; A2e 32/64-byte records
  with 8/16 dword writes; A5d.3 two-queue DMA ordering; CP/DMA/CU/MCU directed
  benches and default contracts).  Those engine/CQ timing parameters are
  structural, not cycle-fitted; the report labels the uncalibrated boundary
  explicitly rather than inventing an engine error bound.
* Directed and seeded-random integration scenarios are synthetic structural
  checks, not RTL measurements.

Run the calibration/validation report::

    python3 thirdparty/aurora-gem5/tests/timing_v6.py \
        [--baseline thirdparty/aurora-gem5/tests/timing_baseline_v5_coh.json]

Run one structural scenario report::

    python3 thirdparty/aurora-gem5/tests/timing_v6.py \
        --scenario directed|backpressure|completion_queue|random --seed 0 \
        [--json-out report.json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_v5  # noqa: E402
import timing_v5_coh  # noqa: E402
from timing_v5_coh import CoherenceFault  # noqa: E402

MODEL_VERSION = "g8timing-v6-integrated"
DEFAULT_BASELINE = Path(__file__).with_name("timing_baseline_v5_coh.json")

SUPPORTED_ENGINES = ("cp", "cu", "dma", "mcu")
ENGINE_REQUESTERS = {"cp": 0, "cu": 1, "dma": 2, "mcu": 3}
LOCAL_OPS = ("command", "fence", "nop", "local")
SESSION_OPS = ("read", "write", "atomic", "invalidate", "flush")
ALL_OPS = LOCAL_OPS + SESSION_OPS
CQ_REQ_BASE = 10_000_000
WORKLOAD_ID_LIMIT = CQ_REQ_BASE

# Event priority classes: existing memory/coherence priorities are retained
# (lower value runs first); engine and completion-queue events occupy the
# deterministic integration classes above them.
PRIO_ENGINE_SUBMIT = 4
PRIO_ENGINE_ISSUE = 5
PRIO_ENGINE_COMPLETE = 3
PRIO_CQ = 6

# Recorded where/when engine and completion-queue evidence is anchored.
RECORDED_ENGINE_FIXTURES = {
    "source": (
        "docs/06-verification.md recorded RTL/bench counter rows "
        "(A2g EVQ, A2e HWCQ, A2d Q-persist, A5d/A5d.3 DMA, A1a/A1b/A2b/A5b "
        "CP and default CU/L1/L2 contracts); fixtures/anchors only, not a "
        "new RTL run."
    ),
    "completion_queue": {
        "a2g_pending_fifo_depth": 8,
        "a2g_high_water": 8,
        "a2g_records": [14, 10, 9],
        "a2g_enqueued": 16,
        "a2g_discarded": 12,
        "a2g_aborts": 3,
        "a2g_threshold_hits": 1,
        "a2g_timer_cycles": 2000,
        "a2e_record_bytes": [32, 64],
        "a2e_dword_writes_per_record": [8, 16],
        "a2e_writes_total": 89,
        "a2e_commits": 9,
        "a2e_aborts": 1,
        "a2d_records": 6,
        "a2d_restored_slots": 5,
    },
    "dma": {
        "async_cycles": 13231,
        "async_overlap_compute": 422,
        "async_active_cycles": 3132,
        "async_completions": 6,
        "async_copied_bytes": 0x20FD,
        "async_filled_bytes": 0xC9,
        "async_line_reads": 137,
        "async_line_writes": 142,
        "async_list_entries": 3,
        "mq_cycles": 11231,
        "mq_order": "0101",
        "mq_q0_bytes": 0x200,
        "mq_q1_tail_bytes": 64,
        "mq_overlap_compute": 480,
        "mq_active_cycles": 480,
        "mq_q1_fault": 0x3000057,
        "mq_q0_fault": 0x3000059,
    },
    "cp": {
        "unit_cycles": 131,
        "unit_mem_reqs": 19,
        "context_cycles": 1681,
        "preempt_cycles": 831,
        "vm_cycles": 926,
        "packet_cycles": 1501,
        "packet_packets": 116,
        "packet_payload_dwords": 230,
        "packet_faults": 8,
        "copy_cycles": 25146,
        "copy_cmds": 26,
        "copy_copied_bytes": 68164,
        "copy_filled_bytes": 851,
        "copy_faults": 35,
        "copy_ring_cycles": 5499,
        "copy_sg_cycles": 20167,
    },
    "mcu": {
        "a2d_cycles": 259629,
        "a2e_cycles": 207187,
        "a2g_cycles": 159477,
        "mcu_fw_stages": 202,
        "mcu_fw_cycles": 1337984,
        "a2d_only_stages": 25,
        "a2d_only_cycles": 259387,
    },
    "default_contracts": {
        "smoke_vecadd_cycles": 1018,
        "smoke_saxpy_cycles": 6138,
        "smoke_shared_reduce_cycles": 3066,
        "g3_dual_mem_grid_cycles": 297,
        "g3_dual_mem_max_pending": 2,
        "l1d_unit_cycles": 410,
        "l1i_unit_cycles": 306,
        "l2_unit_cycles": 1064,
    },
}


# --------------------------------------------------------------- config


def _pos_int(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise CoherenceFault("config.geometry",
                             f"{name} must be a positive int",
                             **{name: value})
    return int(value)


def _nonneg_int(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise CoherenceFault("config.geometry",
                             f"{name} must be >= 0", **{name: value})
    return int(value)


def default_engine_profile() -> dict:
    return {
        "engines": {
            "cp": {"queue_depth": 4, "issue_latency": 1,
                   "max_inflight": 2, "local_cycles": 2,
                   "emit_completion": True},
            "cu": {"queue_depth": 8, "issue_latency": 1,
                   "max_inflight": 4, "local_cycles": 1,
                   "emit_completion": False},
            "dma": {"queue_depth": 4, "issue_latency": 2,
                    "max_inflight": 2, "local_cycles": 4,
                    "emit_completion": True},
            "mcu": {"queue_depth": 4, "issue_latency": 1,
                    "max_inflight": 2, "local_cycles": 3,
                    "emit_completion": True},
        },
        "completion_queue": {
            "depth": 8,
            "record_bytes": 32,
            "dword_cycles": 1,
            "consumer_latency": 2,
            "coalesce_threshold": 0,
            "coalesce_timer_cycles": 0,
        },
        "engine_requesters": dict(ENGINE_REQUESTERS),
        "event_queue_depth": 4096,
    }


def engine_config_from_data(data: dict, **overrides) -> dict:
    """Build the v6 engine-integrated profile over the recorded v5 baseline."""
    cfg = timing_v5_coh.coherence_config_from_data(data)
    cfg["coherence"]["requesters"] = 4
    profile = default_engine_profile()
    cfg.update(profile)
    cfg["coherence"]["event_queue_depth"] = int(profile["event_queue_depth"])
    for key, value in overrides.items():
        if key in ("engines", "completion_queue", "engine_requesters"):
            cfg[key] = copy.deepcopy(cfg[key])
            cfg[key].update(copy.deepcopy(value))
        elif key in ("l1", "l2", "mem_controller", "dram", "coherence"):
            cfg[key] = copy.deepcopy(cfg[key])
            cfg[key].update(copy.deepcopy(value))
            if key == "coherence" and "event_queue_depth" in value:
                cfg["event_queue_depth"] = int(value["event_queue_depth"])
        elif key == "event_queue_depth":
            cfg["event_queue_depth"] = int(value)
            cfg["coherence"]["event_queue_depth"] = int(value)
        else:
            raise CoherenceFault("config.geometry",
                                 "unknown v6 config override", key=key)
    timing_v5_coh.validate_config(cfg)
    validate_engine_config(cfg)
    return cfg


def validate_engine_config(config: dict) -> None:
    """Validate the bounded v6 engine/CQ profile; reject unsupported forms."""
    if not isinstance(config, dict):
        raise CoherenceFault("config.geometry", "config must be a mapping")
    timing_v5_coh.validate_config(config)
    coh = config["coherence"]
    if int(coh.get("requesters", 0)) != 4:
        raise CoherenceFault(
            "config.unsupported_combination",
            "v6 engine integration requires four coherence requesters",
            requesters=coh.get("requesters"))
    engines = config.get("engines")
    if not isinstance(engines, dict):
        raise CoherenceFault("config.geometry",
                             "missing engines profile mapping")
    for name in engines:
        if name not in SUPPORTED_ENGINES:
            raise CoherenceFault("config.unsupported_engine",
                                 "unsupported engine in profile", engine=name)
    for name in SUPPORTED_ENGINES:
        if name not in engines or not isinstance(engines[name], dict):
            raise CoherenceFault("config.geometry",
                                 "missing engine profile", engine=name)
        ecfg = engines[name]
        _pos_int(ecfg.get("queue_depth"), f"engines.{name}.queue_depth")
        _pos_int(ecfg.get("max_inflight"), f"engines.{name}.max_inflight")
        _nonneg_int(ecfg.get("issue_latency"),
                    f"engines.{name}.issue_latency")
        _nonneg_int(ecfg.get("local_cycles"),
                    f"engines.{name}.local_cycles")
        if not isinstance(ecfg.get("emit_completion", False), bool):
            raise CoherenceFault("config.geometry",
                                 f"engines.{name}.emit_completion must be bool")
    reqs = config.get("engine_requesters", ENGINE_REQUESTERS)
    if not isinstance(reqs, dict) or any(
            reqs.get(k) != v for k, v in ENGINE_REQUESTERS.items()):
        raise CoherenceFault(
            "config.unsupported_combination",
            "engine requester map must be cp=0, cu=1, dma=2, mcu=3",
            engine_requesters=reqs)
    cq = config.get("completion_queue")
    if not isinstance(cq, dict):
        raise CoherenceFault("config.geometry",
                             "missing completion_queue profile")
    _pos_int(cq.get("depth"), "completion_queue.depth")
    rb = cq.get("record_bytes")
    if rb not in (32, 64):
        raise CoherenceFault(
            "config.unsupported_record_bytes",
            "completion records are bounded to 32 or 64 bytes",
            record_bytes=rb)
    _pos_int(cq.get("dword_cycles"), "completion_queue.dword_cycles")
    _pos_int(cq.get("consumer_latency"),
             "completion_queue.consumer_latency")
    thr = _nonneg_int(cq.get("coalesce_threshold", 0),
                      "completion_queue.coalesce_threshold")
    if thr > 16:
        raise CoherenceFault(
            "config.geometry",
            "completion_queue.coalesce_threshold is bounded to 0..16",
            coalesce_threshold=thr)
    timer = _nonneg_int(cq.get("coalesce_timer_cycles", 0),
                        "completion_queue.coalesce_timer_cycles")
    if thr == 0 and timer > 0:
        raise CoherenceFault(
            "config.unsupported_combination",
            "timer coalescing requires a non-zero threshold",
            coalesce_threshold=thr, coalesce_timer_cycles=timer)
    if int(coh.get("event_queue_depth", 0)) != int(
            config.get("event_queue_depth",
                       coh.get("event_queue_depth", 0))):
        raise CoherenceFault("config.unsupported_combination",
                             "event_queue_depth must match coherence profile",
                             coherence_event_queue_depth=coh.get(
                                 "event_queue_depth"),
                             event_queue_depth=config.get("event_queue_depth"))
    _pos_int(coh.get("event_queue_depth"), "coherence.event_queue_depth")


# --------------------------------------------------------------- state


class _EngineState:
    def __init__(self, name: str, ecfg: dict, requester: int) -> None:
        self.name = name
        self.queue_depth = int(ecfg["queue_depth"])
        self.issue_latency = int(ecfg["issue_latency"])
        self.max_inflight = int(ecfg["max_inflight"])
        self.local_cycles = int(ecfg["local_cycles"])
        self.emit_completion = bool(ecfg.get("emit_completion", False))
        self.requester = int(requester)
        self.queue: deque = deque()
        self.inflight: dict[int, dict] = {}
        self.next_issue = 0
        self.issue_scheduled = False
        self.barrier_id: int | None = None
        self.busy = False
        self.busy_start = 0
        self.last_occ_t = 0
        self.queue_area = 0
        self.stats = {
            "queue_depth": self.queue_depth,
            "max_inflight": self.max_inflight,
            "issue_latency": self.issue_latency,
            "submitted": 0,
            "accepted": 0,
            "issued": 0,
            "completed": 0,
            "locals_completed": 0,
            "session_requests": 0,
            "backpressure_events": 0,
            "backpressure_cycles": 0,
            "max_queue_occupancy": 0,
            "peak_inflight": 0,
            "queue_occupancy_cycles": 0,
            "queue_occupancy_avg": 0.0,
            "wait_cycles_total": 0,
            "wait_cycles_max": 0,
            "queue_wait_cycles_total": 0,
            "queue_wait_cycles_max": 0,
            "service_cycles_total": 0,
            "service_cycles_max": 0,
            "first_accept_cycle": 0,
            "last_accept_cycle": 0,
            "last_complete_cycle": 0,
            "active_cycles": 0,
            "drain_cycles": 0,
            "completion_records_emitted": 0,
        }


class _CompletionQueueState:
    def __init__(self, cqcfg: dict) -> None:
        self.depth = int(cqcfg["depth"])
        self.record_bytes = int(cqcfg["record_bytes"])
        self.dword_cycles = int(cqcfg["dword_cycles"])
        self.consumer_latency = int(cqcfg["consumer_latency"])
        self.coalesce_threshold = int(cqcfg.get("coalesce_threshold", 0))
        self.coalesce_timer_cycles = int(cqcfg.get("coalesce_timer_cycles", 0))
        self.waiters: deque = deque()
        self.records: deque = deque()
        self.writer_busy = False
        self.write_scheduled = False
        self.next_record_id = 1
        self.next_seq = 0
        self.irq_pending = 0
        self.coalesce_timer_scheduled = False
        self.coalesce_token = 0
        self.busy = False
        self.busy_start = 0
        self.last_occ_t = 0
        self.occ_area = 0
        self.stats = {
            "depth": self.depth,
            "record_bytes": self.record_bytes,
            "dword_cycles": self.dword_cycles,
            "consumer_latency": self.consumer_latency,
            "coalesce_threshold": self.coalesce_threshold,
            "coalesce_timer_cycles": self.coalesce_timer_cycles,
            "offered": 0,
            "accepted": 0,
            "committed": 0,
            "drained": 0,
            "dword_writes": 0,
            "backpressure_events": 0,
            "max_occupancy": 0,
            "occupancy_cycles": 0,
            "occupancy_avg": 0.0,
            "wait_cycles_total": 0,
            "wait_cycles_max": 0,
            "first_accept_cycle": 0,
            "last_accept_cycle": 0,
            "last_commit_cycle": 0,
            "last_drain_cycle": 0,
            "drain_cycles": 0,
            "active_cycles": 0,
            "irq_raised": 0,
            "threshold_hits": 0,
            "timer_hits": 0,
            "coalesced_events": 0,
            "last_irq_batch": 0,
            "last_irq_cycle": 0,
        }


class _IntegratedSession(timing_v5_coh._CoherenceSession):
    """Extends the v5 coherent event session with unified engine/CQ events."""

    def __init__(self, config: dict, record_events: bool = False,
                 max_time: int = 1000000) -> None:
        timing_v5_coh.validate_config(config)
        validate_engine_config(config)
        super().__init__(config, record_events=record_events,
                         max_time=max_time)
        self.engines = {
            name: _EngineState(name, config["engines"][name],
                               ENGINE_REQUESTERS[name])
            for name in SUPPORTED_ENGINES
        }
        self.cq = _CompletionQueueState(config["completion_queue"])
        self._workload: list[dict] = []
        self._req_meta: dict[int, dict] = {}
        self._completed_ops: set[int] = set()
        self._seen_finish: set[int] = set()
        self._load_done = False

    # ---------------------------------------------------------- workload

    def load_workload(self, ops: list[dict]) -> None:
        validate_workload(ops, self.cfg)
        if self.started:
            raise CoherenceFault("workload.late_load",
                                 "workload must be loaded before start")
        if self._load_done:
            raise CoherenceFault("workload.duplicate_load",
                                 "workload already loaded")
        self._workload = [copy.deepcopy(op) for op in ops]
        self._load_done = True

    def start(self, max_cycles: int | None = None) -> None:
        if max_cycles is not None:
            self.max_time = int(max_cycles)
        if self.started:
            return
        self.started = True
        self.top_input = deque(sorted(
            self.top_input, key=lambda r: (r["arrival"], r["id"])))
        first = self.top_input[0]["arrival"] if self.top_input else 1
        self._input_next = max(1, int(first))
        if self.top_input:
            self._schedule_input(self._input_next)
        for op in self._workload:
            self.ev.push(int(op["arrival"]), PRIO_ENGINE_SUBMIT,
                         "v6_engine_submit", (op["engine"], op))

    # ----------------------------------------------------------- helpers

    def _ensure_input(self, t: int) -> None:
        if self._input_sched or not self.top_input:
            return
        self._schedule_input(max(int(t), self._input_next))

    def _build_request(self, eng: _EngineState, op: dict, t: int) -> dict:
        kind = op["op"]
        req = {
            "id": int(op["id"]),
            "arrival": int(t),
            "op": kind,
            "requester": eng.requester,
        }
        if kind in ("read", "write", "atomic"):
            req["addr"] = int(op["addr"])
            req["scope"] = "line"
        elif kind == "invalidate":
            req["addr"] = int(op["addr"])
            req["scope"] = "line"
        else:  # flush
            if op.get("addr") is not None:
                req["addr"] = int(op["addr"])
                req["scope"] = op.get("scope") or "line"
            else:
                req["scope"] = op.get("scope") or "all"
        return req

    def _eng_occ_update(self, eng: _EngineState, t: int) -> None:
        dt = int(t) - eng.last_occ_t
        if dt > 0:
            eng.queue_area += len(eng.queue) * dt
            eng.last_occ_t = int(t)

    def _cq_occ_update(self, t: int) -> None:
        cq = self.cq
        dt = int(t) - cq.last_occ_t
        if dt > 0:
            cq.occ_area += len(cq.records) * dt
            cq.last_occ_t = int(t)

    def _schedule_engine_issue(self, eng: _EngineState, t: int) -> None:
        if eng.issue_scheduled or not eng.queue:
            return
        if eng.barrier_id is not None:
            return
        if len(eng.inflight) >= eng.max_inflight:
            return
        head = eng.queue[0]
        deps = head.get("after") or []
        if any(dep not in self._completed_ops for dep in deps):
            return
        if bool(head.get("barrier")) and eng.inflight:
            return
        eng.issue_scheduled = True
        self.ev.push(max(int(t), int(eng.next_issue)), PRIO_ENGINE_ISSUE,
                     "v6_engine_issue_try", eng.name)

    def _wake_engines(self, t: int) -> None:
        for eng in self.engines.values():
            self._schedule_engine_issue(eng, t)

    # ---------------------------------------------------------- engine events

    def _ev_v6_engine_submit(self, t: int, data) -> None:
        name, op = data
        eng = self.engines[name]
        arrival = int(op["arrival"])
        if int(t) == arrival:
            eng.stats["submitted"] += 1
            self._log(t, "engine", "submit", op["id"], engine=name,
                      op=op["op"], arrival=arrival,
                      barrier=bool(op.get("barrier", False)))
        if len(eng.queue) >= eng.queue_depth:
            if not op.get("_v6_bp_counted"):
                op["_v6_bp_counted"] = True
                op["_v6_stall_start"] = int(t)
                eng.stats["backpressure_events"] += 1
                self._log(t, "engine", "backpressure", op["id"],
                          engine=name, reason="full",
                          occupancy=len(eng.queue),
                          capacity=eng.queue_depth)
            if int(t) > self.max_time:
                raise CoherenceFault("model.timeout",
                                     "engine backpressure exceeded max_time",
                                     cycle=t, max_time=self.max_time,
                                     engine=name, op_id=op["id"])
            self.ev.push(int(t) + 1, PRIO_ENGINE_SUBMIT,
                         "v6_engine_submit", (name, op))
            return
        self._eng_occ_update(eng, t)
        op["_v6_accept_cycle"] = int(t)
        eng.queue.append(op)
        eng.stats["accepted"] += 1
        if "_v6_stall_start" in op:
            eng.stats["backpressure_cycles"] += int(t) - int(
                op["_v6_stall_start"])
        eng.stats["max_queue_occupancy"] = max(
            eng.stats["max_queue_occupancy"], len(eng.queue))
        if eng.stats["accepted"] == 1:
            eng.stats["first_accept_cycle"] = int(t)
        eng.stats["last_accept_cycle"] = int(t)
        if not eng.busy:
            eng.busy = True
            eng.busy_start = int(t)
        self._log(t, "engine", "accept", op["id"], engine=name,
                  occupancy=len(eng.queue), depth=eng.queue_depth)
        self._schedule_engine_issue(eng, t)

    def _ev_v6_engine_issue_try(self, t: int, name: str) -> None:
        eng = self.engines[name]
        eng.issue_scheduled = False
        if not eng.queue:
            return
        if int(t) < eng.next_issue:
            self._schedule_engine_issue(eng, t)
            return
        if eng.barrier_id is not None:
            return
        if len(eng.inflight) >= eng.max_inflight:
            return
        head = eng.queue[0]
        deps = head.get("after") or []
        if any(dep not in self._completed_ops for dep in deps):
            return
        barrier = bool(head.get("barrier")) or head["op"] == "fence"
        if barrier and eng.inflight:
            return
        self._eng_occ_update(eng, t)
        op = eng.queue.popleft()
        wait = int(t) - int(op["arrival"])
        qwait = int(t) - int(op["_v6_accept_cycle"])
        eng.stats["issued"] += 1
        eng.stats["wait_cycles_total"] += wait
        eng.stats["wait_cycles_max"] = max(
            eng.stats["wait_cycles_max"], wait)
        eng.stats["queue_wait_cycles_total"] += qwait
        eng.stats["queue_wait_cycles_max"] = max(
            eng.stats["queue_wait_cycles_max"], qwait)
        eng.next_issue = int(t) + eng.issue_latency
        self._log(t, "engine", "issue", op["id"], engine=name, op=op["op"],
                  wait_cycles=wait, queue_wait_cycles=qwait,
                  inflight=len(eng.inflight) + 1)
        if op["op"] in LOCAL_OPS:
            cycles = int(op.get("local_cycles", eng.local_cycles))
            eng.inflight[op["id"]] = {
                "kind": "local", "op": op, "issue_cycle": int(t)}
            eng.stats["peak_inflight"] = max(
                eng.stats["peak_inflight"], len(eng.inflight))
            if barrier:
                eng.barrier_id = op["id"]
            self.ev.push(int(t) + max(1, cycles), PRIO_ENGINE_COMPLETE,
                         "v6_engine_local_done", (name, op["id"]))
        else:
            req = self._build_request(eng, op, t)
            self.load_request(req)
            self._req_meta[op["id"]] = {
                "owner": "engine", "engine": name, "op_id": op["id"]}
            eng.inflight[op["id"]] = {
                "kind": "session", "op": op, "issue_cycle": int(t)}
            eng.stats["session_requests"] += 1
            eng.stats["peak_inflight"] = max(
                eng.stats["peak_inflight"], len(eng.inflight))
            self._ensure_input(t)
        if eng.queue and len(eng.inflight) < eng.max_inflight:
            self._schedule_engine_issue(eng, max(int(t), eng.next_issue))

    def _ev_v6_engine_local_done(self, t: int, data) -> None:
        name, op_id = data
        self._complete_engine_op(name, int(op_id), int(t))

    def _complete_engine_op(self, name: str, op_id: int, t: int,
                            session_rid: int | None = None) -> None:
        eng = self.engines[name]
        entry = eng.inflight.pop(op_id, None)
        if entry is None:
            return
        op = entry["op"]
        service = int(t) - int(entry["issue_cycle"])
        eng.stats["completed"] += 1
        eng.stats["service_cycles_total"] += service
        eng.stats["service_cycles_max"] = max(
            eng.stats["service_cycles_max"], service)
        if entry["kind"] == "local":
            eng.stats["locals_completed"] += 1
        if eng.barrier_id == op_id:
            eng.barrier_id = None
        eng.stats["last_complete_cycle"] = max(
            eng.stats["last_complete_cycle"], int(t))
        self._completed_ops.add(op_id)
        self._log(t, "engine", "complete", op_id, engine=name,
                  op=op["op"], service_cycles=service,
                  session_request=session_rid is not None)
        if bool(op.get("completion", eng.emit_completion)):
            eng.stats["completion_records_emitted"] += 1
            self._offer_cq_record(t, name, op_id, op["op"])
        if not eng.queue and not eng.inflight and eng.busy:
            eng.stats["active_cycles"] += max(0, int(t) - eng.busy_start)
            eng.busy = False
        self._wake_engines(t)

    # ------------------------------------------------------- completion queue

    def _offer_cq_record(self, t: int, engine: str, op_id: int,
                         op_name: str) -> None:
        cq = self.cq
        rid = cq.next_record_id
        cq.next_record_id += 1
        seq = cq.next_seq
        cq.next_seq += 1
        rec = {
            "id": rid, "seq": seq, "engine": engine, "op_id": op_id,
            "op": op_name, "record_bytes": cq.record_bytes,
            "offer_cycle": int(t), "accept_cycle": None,
            "state": "waiting", "write_rid": None,
            "issue_cycle": None, "commit_cycle": None,
            "drain_cycle": None,
        }
        cq.waiters.append(rec)
        cq.stats["offered"] += 1
        self._log(t, "cq", "offer", CQ_REQ_BASE + rid, engine=engine,
                  op_id=op_id, seq=seq)
        if len(cq.records) >= cq.depth:
            cq.stats["backpressure_events"] += 1
            self._log(t, "cq", "backpressure", CQ_REQ_BASE + rid,
                      occupancy=len(cq.records), capacity=cq.depth)
        self._try_accept_cq(t)

    def _try_accept_cq(self, t: int) -> None:
        cq = self.cq
        while cq.waiters and len(cq.records) < cq.depth:
            rec = cq.waiters.popleft()
            wait = int(t) - int(rec["offer_cycle"])
            self._cq_occ_update(t)
            rec["accept_cycle"] = int(t)
            rec["state"] = "pending"
            cq.records.append(rec)
            cq.stats["accepted"] += 1
            cq.stats["wait_cycles_total"] += wait
            cq.stats["wait_cycles_max"] = max(
                cq.stats["wait_cycles_max"], wait)
            cq.stats["max_occupancy"] = max(
                cq.stats["max_occupancy"], len(cq.records))
            if cq.stats["accepted"] == 1:
                cq.stats["first_accept_cycle"] = int(t)
            cq.stats["last_accept_cycle"] = int(t)
            if not cq.busy:
                cq.busy = True
                cq.busy_start = int(t)
            self._log(t, "cq", "accept", CQ_REQ_BASE + rec["id"],
                      engine=rec["engine"], seq=rec["seq"],
                      occupancy=len(cq.records), depth=cq.depth)
        self._schedule_cq_writer(t)

    def _schedule_cq_writer(self, t: int) -> None:
        cq = self.cq
        if cq.write_scheduled or cq.writer_busy:
            return
        if not any(r["state"] == "pending" for r in cq.records):
            return
        cq.write_scheduled = True
        self.ev.push(max(int(t), 0), PRIO_CQ, "v6_cq_write_try", None)

    def _ev_v6_cq_write_try(self, t: int, _data) -> None:
        cq = self.cq
        cq.write_scheduled = False
        if cq.writer_busy:
            return
        rec = next((r for r in cq.records if r["state"] == "pending"), None)
        if rec is None:
            return
        rec["state"] = "writing"
        rec["write_start_cycle"] = int(t)
        cq.writer_busy = True
        self._log(t, "cq", "write_start", CQ_REQ_BASE + rec["id"],
                  engine=rec["engine"], seq=rec["seq"],
                  record_bytes=rec["record_bytes"],
                  dword_writes=rec["record_bytes"] // 4)
        pre = (rec["record_bytes"] // 4) * cq.dword_cycles
        self.ev.push(int(t) + max(1, pre), PRIO_CQ,
                     "v6_cq_write_issue", rec["id"])

    def _ev_v6_cq_write_issue(self, t: int, rec_id) -> None:
        cq = self.cq
        rec = next((r for r in cq.records if r["id"] == int(rec_id)), None)
        if rec is None or rec["state"] != "writing":
            return
        rid = CQ_REQ_BASE + rec["id"]
        addr = 0x90000 + ((rec["seq"] & 0xFF) * 0x40)
        req = {
            "id": rid,
            "arrival": int(t),
            "op": "write",
            "requester": ENGINE_REQUESTERS["mcu"],
            "addr": addr,
            "scope": "line",
        }
        rec["write_rid"] = rid
        rec["issue_cycle"] = int(t)
        self.load_request(req)
        self._req_meta[rid] = {"owner": "cq", "record_id": rec["id"]}
        self._ensure_input(t)
        self._log(t, "cq", "write_issue", rid, engine=rec["engine"],
                  seq=rec["seq"], addr=hex(addr))

    def _complete_cq_write(self, rec_id: int, rid: int, t: int) -> None:
        cq = self.cq
        rec = next((r for r in cq.records if r["id"] == int(rec_id)), None)
        if rec is None:
            return
        rec["state"] = "committed"
        rec["commit_cycle"] = int(t)
        rec["write_rid"] = None
        cq.writer_busy = False
        cq.stats["committed"] += 1
        cq.stats["dword_writes"] += rec["record_bytes"] // 4
        cq.stats["last_commit_cycle"] = max(cq.stats["last_commit_cycle"],
                                             int(t))
        self._log(t, "cq", "commit", rid, engine=rec["engine"],
                  seq=rec["seq"],
                  dword_writes=rec["record_bytes"] // 4)
        self._cq_coalesce_commit(t)
        self.ev.push(int(t) + max(1, cq.consumer_latency), PRIO_CQ,
                     "v6_cq_drain", rec["id"])
        self._schedule_cq_writer(t)

    def _cq_coalesce_commit(self, t: int) -> None:
        cq = self.cq
        cq.irq_pending += 1
        thr = cq.coalesce_threshold
        if thr <= 0:
            self._raise_cq_irq(t, "immediate")
        elif cq.irq_pending >= thr:
            cq.stats["threshold_hits"] += 1
            self._raise_cq_irq(t, "threshold")
        elif cq.coalesce_timer_cycles > 0 and \
                not cq.coalesce_timer_scheduled:
            cq.coalesce_timer_scheduled = True
            cq.coalesce_token += 1
            token = cq.coalesce_token
            self.ev.push(int(t) + cq.coalesce_timer_cycles, PRIO_CQ,
                         "v6_cq_coalesce_timer", token)

    def _raise_cq_irq(self, t: int, reason: str) -> None:
        cq = self.cq
        batch = cq.irq_pending
        cq.stats["irq_raised"] += 1
        cq.stats["coalesced_events"] += batch
        cq.stats["last_irq_batch"] = batch
        cq.irq_pending = 0
        cq.stats["last_irq_cycle"] = max(cq.stats["last_irq_cycle"],
                                          int(t))
        cq.coalesce_token += 1
        cq.coalesce_timer_scheduled = False
        self._log(t, "cq", "irq_raise", 0, reason=reason, events=batch)

    def _ev_v6_cq_coalesce_timer(self, t: int, token) -> None:
        cq = self.cq
        if int(token) != cq.coalesce_token:
            return
        cq.coalesce_timer_scheduled = False
        if cq.irq_pending > 0:
            cq.stats["timer_hits"] += 1
            self._raise_cq_irq(t, "timer")

    def _ev_v6_cq_drain(self, t: int, rec_id) -> None:
        cq = self.cq
        rec = next((r for r in cq.records if r["id"] == int(rec_id)), None)
        if rec is None or rec["state"] != "committed":
            return
        self._cq_occ_update(t)
        cq.records.remove(rec)
        rec["state"] = "drained"
        rec["drain_cycle"] = int(t)
        cq.stats["drained"] += 1
        cq.stats["last_drain_cycle"] = max(cq.stats["last_drain_cycle"],
                                            int(t))
        self._log(t, "cq", "drain", CQ_REQ_BASE + rec["id"],
                  engine=rec["engine"], seq=rec["seq"],
                  occupancy=len(cq.records))
        if not cq.records and cq.busy:
            cq.stats["active_cycles"] += max(0, int(t) - cq.busy_start)
            cq.busy = False
        self._try_accept_cq(t)

    # -------------------------------------------------------- event loop

    def _is_idle(self) -> bool:
        if self.top_input:
            return False
        if len(self.finish) < len(self.top_reqs):
            return False
        if len(self._completed_ops) < len(self._workload):
            return False
        for eng in self.engines.values():
            if eng.queue or eng.inflight:
                return False
        cq = self.cq
        if cq.waiters or cq.records or cq.writer_busy or cq.write_scheduled:
            return False
        if cq.irq_pending or cq.coalesce_timer_scheduled:
            return False
        # Drain any background coherence/write-back/snoop/controller/DRAM
        # work that is not tied to a top-level response before declaring the
        # integrated event queue idle.
        if self.l1_wb_queue or self.l1_wb_busy:
            return False
        if self.l2_wb_queue or self.l2_wb_inflight or \
                self.l2_wb_issue_scheduled:
            return False
        if self.snoop_queue or self.snoop_active is not None:
            return False
        if self.control_active or self.active_controls or \
                self.global_control_active:
            return False
        if self.ctrl_queue or self.ctrl_state.get("active") is not None:
            return False
        if self.dram_wait or self.dram_active:
            return False
        if self.l2_input or self.l2_pending_global:
            return False
        if any(self.flags.values()):
            return False
        for sl in self.slices:
            if sl.slots or sl.mshrs or sl.pending or sl.resp_ready:
                return False
        for l1 in self.l1s:
            if l1.slots or l1.mshrs or l1.resp_ready:
                return False
        return True

    def _after_step(self, t: int) -> None:
        if len(self._seen_finish) == len(self.finish):
            return
        new_ids = [rid for rid in self.finish if rid not in self._seen_finish]
        for rid in sorted(new_ids):
            self._seen_finish.add(rid)
            meta = self._req_meta.get(rid)
            if not meta:
                continue
            if meta["owner"] == "engine":
                self._complete_engine_op(meta["engine"], meta["op_id"], t,
                                         session_rid=rid)
            elif meta["owner"] == "cq":
                self._complete_cq_write(meta["record_id"], rid, t)

    def step(self):
        if self._done:
            return False
        if not self.ev:
            self._done = True
            return False
        t, kind, data = self.ev.pop()
        self.now = max(self.now, t)
        if t > self.max_time:
            raise CoherenceFault("model.timeout",
                                 "simulation exceeded max_time",
                                 cycle=t, max_time=self.max_time)
        self._peak("event_queue_peak", len(self.ev))
        dispatch = getattr(self, "_ev_" + kind)
        dispatch(t, data)
        self.metrics["event_queue_peak"] = max(
            self.metrics["event_queue_peak"], len(self.ev))
        self._after_step(t)
        return True

    def run(self, max_events: int | None = None) -> dict:
        processed = 0
        while not self._is_idle():
            if max_events is not None and processed >= max_events:
                break
            if not self.ev:
                raise CoherenceFault(
                    "model.stalled",
                    "event queue empty with outstanding engine/memory work",
                    cycle=self.now, complete=len(self._completed_ops),
                    planned=len(self._workload),
                    finish=len(self.finish), requests=len(self.top_reqs))
            if not self.step():
                raise CoherenceFault("model.stalled",
                                     "event loop stopped with work pending",
                                     cycle=self.now)
            processed += 1
        self._done = self._is_idle()
        return self.result()

    # ---------------------------------------------------------- result

    def result(self) -> dict:
        base = super().result()
        cycle_candidates = list(self.finish.values())
        for eng in self.engines.values():
            if eng.stats["last_complete_cycle"]:
                cycle_candidates.append(eng.stats["last_complete_cycle"])
        if self.cq.stats["last_drain_cycle"]:
            cycle_candidates.append(self.cq.stats["last_drain_cycle"])
        if self.cq.stats["last_irq_cycle"]:
            cycle_candidates.append(self.cq.stats["last_irq_cycle"])
        cycle_candidates.append(int(self.now))
        end_cycle = max(cycle_candidates) if cycle_candidates else 0
        engines_out = {}
        for name in SUPPORTED_ENGINES:
            eng = self.engines[name]
            self._eng_occ_update(eng, end_cycle)
            st = eng.stats
            st["queue_occupancy_cycles"] = int(eng.queue_area)
            st["queue_occupancy_avg"] = round(
                eng.queue_area / max(1, end_cycle), 6)
            st["drain_cycles"] = max(
                0, st["last_complete_cycle"] - st["last_accept_cycle"]) \
                if st["accepted"] else 0
            engines_out[name] = dict(st)
        cq = self.cq
        self._cq_occ_update(end_cycle)
        cst = cq.stats
        cst["occupancy_cycles"] = int(cq.occ_area)
        cst["occupancy_avg"] = round(cq.occ_area / max(1, end_cycle), 6)
        cst["drain_cycles"] = max(
            0, cst["last_drain_cycle"] - cst["last_accept_cycle"]) \
            if cst["accepted"] else 0
        coherence_events = {
            "l1_hits": self.metrics["l1_hits"],
            "l1_misses": self.metrics["l1_misses"],
            "l1_writebacks": self.metrics["l1_writebacks"],
            "l1_writeback_bytes": self.metrics["l1_writeback_bytes"],
            "snoop_started": self.metrics["snoop_started"],
            "snoop_acked": self.metrics["snoop_acked"],
            "invalidations": self.metrics["invalidations"],
            "invalidation_acks": self.metrics["invalidation_acks"],
            "flushes": self.metrics["flushes"],
            "flush_acks": self.metrics["flush_acks"],
            "stale_fill_dropped": self.metrics["stale_fill_dropped"],
            "stale_fill_retries": self.metrics["stale_fill_retries"],
            "l2_hits": self.metrics["l2_hits"],
            "l2_misses": self.metrics["l2_misses"],
            "l2_mem_wb_issue": self.metrics["l2_mem_wb_issue"],
            "l2_mem_wb_complete": self.metrics["l2_mem_wb_complete"],
            "l2_mem_wb_bytes": self.metrics["l2_mem_wb_bytes"],
            "ctrl_active_cycles": self.metrics["ctrl_active_cycles"],
            "ctrl_row_hits": self.metrics["ctrl_row_hits"],
            "ctrl_row_misses": self.metrics["ctrl_row_misses"],
            "dram_requests": self.metrics["dram_requests"],
            "dram_responses": self.metrics["dram_responses"],
            "bank_parallel_cycles": self.metrics["bank_parallel_cycles"],
            "bank_conflict_cycles": self.metrics["bank_conflict_cycles"],
            "event_queue_peak": self.metrics["event_queue_peak"],
            "l1_peak_outstanding": self.metrics["l1_peak_outstanding"],
            "l2_peak_outstanding": self.metrics["l2_peak_outstanding"],
            "l2_max_slice_pending": self.metrics["l2_max_slice_pending"],
            "l1_wb_peak": self.metrics["l1_wb_peak"],
            "l2_wb_peak": self.metrics["l2_wb_peak"],
            "snoop_peak": self.metrics["snoop_peak"],
            "ctrl_max_queue": self.metrics["ctrl_max_queue"],
            "dram_peak_inflight": self.metrics["dram_peak_inflight"],
        }
        planned = {name: 0 for name in SUPPORTED_ENGINES}
        for op in self._workload:
            planned[op["engine"]] += 1
        out = dict(base)
        out["cycles"] = end_cycle
        out["engines"] = engines_out
        out["completion_queue"] = dict(cst)
        out["coherence_events"] = coherence_events
        out["workload"] = {
            "planned_ops": len(self._workload),
            "planned_by_engine": planned,
            "completed_ops": len(self._completed_ops),
        }
        return out


class FullEventQueueModel:
    """Bounded offline full event-queue integration model."""

    def __init__(self, config: dict, record_events: bool = False,
                 max_time: int = 1000000) -> None:
        timing_v5_coh.validate_config(config)
        validate_engine_config(config)
        self.cfg = config
        self.record_events = bool(record_events)
        self.max_time = int(max_time)

    def open_session(self, ops: list[dict] | None = None) -> _IntegratedSession:
        session = _IntegratedSession(self.cfg, self.record_events,
                                     self.max_time)
        if ops is not None:
            session.load_workload(ops)
        return session

    def run(self, ops: list[dict]) -> dict:
        session = self.open_session(ops)
        session.start()
        return session.run()


# --------------------------------------------------------- workload schema


def validate_workload(ops: list[dict], config: dict) -> None:
    if not isinstance(ops, list):
        raise CoherenceFault("workload.malformed",
                             "workload must be a list of ops")
    validate_engine_config(config)
    ids: set[int] = set()
    deps: dict[int, list[int]] = {}
    for op in ops:
        if not isinstance(op, dict):
            raise CoherenceFault("workload.malformed",
                                 "each workload op must be a mapping")
        if "id" not in op:
            raise CoherenceFault("workload.missing_id", "op lacks id")
        oid = op["id"]
        if not isinstance(oid, int) or isinstance(oid, bool) or oid < 1:
            raise CoherenceFault("workload.bad_id",
                                 "op id must be a positive int", id=oid)
        if oid >= WORKLOAD_ID_LIMIT:
            raise CoherenceFault("workload.id_range",
                                 "op id collides with internal CQ range",
                                 id=oid, limit=WORKLOAD_ID_LIMIT)
        if oid in ids:
            raise CoherenceFault("workload.duplicate_id",
                                 "duplicate workload op id", id=oid)
        ids.add(oid)
        engine = op.get("engine")
        if engine not in SUPPORTED_ENGINES:
            raise CoherenceFault("workload.unsupported_engine",
                                 "unsupported workload engine", engine=engine,
                                 id=oid)
        arrival = op.get("arrival")
        if not isinstance(arrival, int) or isinstance(arrival, bool) or \
                arrival < 0:
            raise CoherenceFault("workload.bad_arrival",
                                 "arrival must be a non-negative int",
                                 id=oid, arrival=arrival)
        kind = op.get("op")
        if kind not in ALL_OPS:
            raise CoherenceFault("workload.unsupported_op",
                                 "unsupported workload op", id=oid, op=kind)
        allowed = {"id", "engine", "arrival", "op", "addr", "scope",
                   "completion", "local_cycles", "after", "barrier",
                   "requester", "label"}
        unknown = set(op) - allowed
        if unknown:
            raise CoherenceFault("workload.unknown_field",
                                 "unknown workload op field", id=oid,
                                 fields=sorted(unknown))
        if "requester" in op and op["requester"] != \
                ENGINE_REQUESTERS[engine]:
            raise CoherenceFault("workload.bad_requester",
                                 "engine requester does not match profile",
                                 id=oid, requester=op["requester"],
                                 expected=ENGINE_REQUESTERS[engine])
        if "completion" in op and not isinstance(op["completion"], bool):
            raise CoherenceFault("workload.bad_completion",
                                 "completion flag must be bool", id=oid)
        if "local_cycles" in op:
            _nonneg_int(op["local_cycles"], f"workload[{oid}].local_cycles")
        if "barrier" in op and not isinstance(op["barrier"], bool):
            raise CoherenceFault("workload.bad_barrier",
                                 "barrier flag must be bool", id=oid)
        if op.get("barrier") and kind not in LOCAL_OPS:
            raise CoherenceFault(
                "workload.unsupported_op",
                "barrier flag is only supported on local engine ops",
                id=oid, op=kind)
        if kind == "fence" and op.get("barrier") is False:
            raise CoherenceFault("workload.bad_barrier",
                                 "fence is always a barrier", id=oid)
        if kind in ("read", "write", "atomic", "invalidate"):
            if "addr" not in op:
                raise CoherenceFault("workload.missing_addr",
                                     "memory/control op requires addr",
                                     id=oid, op=kind)
            addr = op["addr"]
            if not isinstance(addr, int) or isinstance(addr, bool) or addr < 0:
                raise CoherenceFault("workload.bad_address",
                                     "addr must be >= 0", id=oid, addr=addr)
            scope = op.get("scope")
            if scope is not None and scope != "line":
                raise CoherenceFault("workload.bad_scope",
                                     "bounded engine profile supports line "
                                     "scope only", id=oid, scope=scope)
        elif kind == "flush":
            scope = op.get("scope")
            has_addr = op.get("addr") is not None
            if scope is None:
                scope = "line" if has_addr else "all"
            if scope not in ("line", "all"):
                raise CoherenceFault("workload.bad_scope",
                                     "flush scope must be line or all",
                                     id=oid, scope=scope)
            if scope == "line" and not has_addr:
                raise CoherenceFault("workload.missing_addr",
                                     "line flush requires addr", id=oid)
            if has_addr:
                addr = op["addr"]
                if not isinstance(addr, int) or isinstance(addr, bool) or \
                        addr < 0:
                    raise CoherenceFault("workload.bad_address",
                                         "addr must be >= 0", id=oid,
                                         addr=addr)
        if "after" in op:
            after = op["after"]
            if not isinstance(after, list) or any(
                    not isinstance(d, int) or isinstance(d, bool) or d < 1
                    for d in after):
                raise CoherenceFault("workload.bad_dependency",
                                     "after must be a list of positive ids",
                                     id=oid, after=after)
            if oid in after or len(set(after)) != len(after):
                raise CoherenceFault("workload.bad_dependency",
                                     "after contains self or duplicates",
                                     id=oid, after=after)
            deps[oid] = list(after)
        else:
            deps[oid] = []
    for oid, alist in deps.items():
        for dep in alist:
            if dep not in ids:
                raise CoherenceFault("workload.bad_dependency",
                                     "unknown dependency id", id=oid,
                                     dependency=dep)
    # Validate acyclic op dependencies (loud instead of stalling at runtime).
    state: dict[int, int] = {}

    def visit(node: int) -> None:
        mark = state.get(node, 0)
        if mark == 1:
            raise CoherenceFault("workload.dependency_cycle",
                                 "workload dependency cycle", id=node)
        if mark == 2:
            return
        state[node] = 1
        for dep in deps.get(node, []):
            visit(dep)
        state[node] = 2

    for node in deps:
        visit(node)


# -------------------------------------------------------------- scenarios


def directed_scenario_ops() -> list[dict]:
    """Directed mixed-engine + coherence interaction workload (synthetic)."""
    base = 0x60000
    line_a, line_b, line_c, line_d = base, base + 0x40, base + 0x80, base + 0xC0
    line_e = base + 0x400
    ops = [
        # CU writes line A dirty and later reads line B; CP/CP local commands.
        {"id": 1, "engine": "cu", "op": "write", "addr": line_a + 4,
         "arrival": 0, "completion": True},
        {"id": 2, "engine": "cp", "op": "command", "arrival": 0,
         "local_cycles": 2, "completion": True},
        {"id": 3, "engine": "cp", "op": "command", "arrival": 0,
         "local_cycles": 3, "completion": True},
        {"id": 4, "engine": "cu", "op": "read", "addr": line_b + 8,
         "arrival": 1, "completion": True},
        # Two CU ops burst so the CU queue shows occupancy/wait.
        {"id": 5, "engine": "cu", "op": "read", "addr": line_b + 12,
         "arrival": 1, "completion": False},
        {"id": 6, "engine": "cu", "op": "atomic", "addr": line_a + 16,
         "arrival": 2, "completion": True},
        # DMA read line A after CU completion -> snoop/writeback of dirty A.
        {"id": 7, "engine": "dma", "op": "read", "addr": line_a + 8,
         "arrival": 4, "completion": True, "after": [1]},
        # DMA writes line C and line D in a burst with completion records.
        {"id": 8, "engine": "dma", "op": "write", "addr": line_c + 4,
         "arrival": 4, "completion": True},
        {"id": 9, "engine": "dma", "op": "write", "addr": line_d + 4,
         "arrival": 4, "completion": False},
        {"id": 10, "engine": "dma", "op": "command", "arrival": 4,
         "local_cycles": 2, "completion": True},
        # MCU writes line B (upgrade/invalidate CU's clean sharer) + records.
        {"id": 11, "engine": "mcu", "op": "write", "addr": line_b + 20,
         "arrival": 12, "completion": True},
        {"id": 12, "engine": "mcu", "op": "command", "arrival": 12,
         "local_cycles": 1, "completion": True},
        {"id": 13, "engine": "mcu", "op": "read", "addr": line_d + 8,
         "arrival": 14, "completion": True},
        # CP invalidate of line A then a fence-like commands, and stale race.
        {"id": 14, "engine": "cp", "op": "invalidate", "addr": line_a,
         "arrival": 18, "completion": True},
        {"id": 15, "engine": "cp", "op": "fence", "arrival": 18,
         "local_cycles": 1, "completion": True},
        {"id": 16, "engine": "cp", "op": "command", "arrival": 18,
         "local_cycles": 1, "completion": True},
        # Fill on line E is in flight while CP invalidates it at arrival 38.
        {"id": 17, "engine": "cu", "op": "read", "addr": line_e + 4,
         "arrival": 0, "completion": False},
        {"id": 18, "engine": "cp", "op": "invalidate", "addr": line_e,
         "arrival": 38, "completion": True},
        {"id": 19, "engine": "cu", "op": "read", "addr": line_e + 8,
         "arrival": 60, "completion": True},
        # Explicit flush-all writebacks L1/L2 dirty lines to DRAM.
        {"id": 20, "engine": "mcu", "op": "flush", "scope": "all",
         "arrival": 80, "completion": True},
        # Post-flush DMA/CU reads/writes + final completion records.
        {"id": 21, "engine": "cu", "op": "read", "addr": line_c + 8,
         "arrival": 90, "completion": True},
        {"id": 22, "engine": "dma", "op": "read", "addr": line_b + 4,
         "arrival": 92, "completion": True},
        {"id": 23, "engine": "mcu", "op": "command", "arrival": 94,
         "local_cycles": 1, "completion": True},
        {"id": 24, "engine": "cp", "op": "command", "arrival": 96,
         "local_cycles": 1, "completion": True},
    ]
    return ops


def stale_race_scenario_ops() -> list[dict]:
    """Directed stale-epoch fill race through the engine integration."""
    base = 0x64000
    return [
        {"id": 1, "engine": "cu", "op": "read", "addr": base + 4,
         "arrival": 0, "completion": True},
        {"id": 2, "engine": "cp", "op": "invalidate", "addr": base,
         "arrival": 15, "completion": True},
        {"id": 3, "engine": "cu", "op": "read", "addr": base + 8,
         "arrival": 30, "completion": True},
    ]


def backpressure_scenario_ops() -> list[dict]:
    base = 0x70000
    ops = []
    oid = 1
    # Bursts per engine with same-cycle arrivals and completion records.
    for i in range(6):
        ops.append({"id": oid, "engine": "cp", "op": "command",
                    "arrival": 0, "local_cycles": 1, "completion": True})
        oid += 1
    for i in range(8):
        ops.append({"id": oid, "engine": "cu", "op": "write",
                    "addr": base + (i % 4) * 0x40 + 4, "arrival": 1,
                    "completion": True})
        oid += 1
    for i in range(6):
        ops.append({"id": oid, "engine": "dma", "op": "write",
                    "addr": base + 0x400 + (i % 4) * 0x40 + 4,
                    "arrival": 2, "completion": True})
        oid += 1
    for i in range(6):
        ops.append({"id": oid, "engine": "mcu", "op": "read",
                    "addr": base + 0x800 + (i % 4) * 0x40 + 4,
                    "arrival": 3, "completion": True})
        oid += 1
    ops.append({"id": oid, "engine": "mcu", "op": "flush",
                "scope": "all", "arrival": 40, "completion": True})
    return ops


def completion_queue_scenario_ops(count: int = 10) -> list[dict]:
    ops = []
    for i in range(count):
        engine = ("cp", "dma", "mcu", "cu")[i % 4]
        op = {"id": i + 1, "engine": engine, "op": "command",
              "arrival": i, "local_cycles": 1, "completion": True}
        ops.append(op)
    return ops


def random_workload(seed: int, count: int = 24) -> list[dict]:
    rng = random.Random(int(seed))
    base = 0x50000
    engines = list(SUPPORTED_ENGINES)
    lines = 12
    ops: list[dict] = []
    for oid in range(1, count + 1):
        engine = rng.choice(engines)
        roll = rng.random()
        if roll < 0.16:
            kind = "command" if rng.random() < 0.8 else "fence"
        elif engine == "cp" and roll < 0.24:
            kind = "invalidate"
        elif roll < 0.30:
            kind = "flush"
        else:
            kind = rng.choices(
                ["read", "write", "atomic"], weights=[5, 4, 1])[0]
        op: dict = {
            "id": oid,
            "engine": engine,
            "op": kind,
            "arrival": rng.randrange(0, 52),
            "completion": rng.random() < 0.42,
        }
        if kind in SESSION_OPS:
            addr = base + rng.randrange(lines) * 0x40 + \
                rng.randrange(0, 0x3C, 4)
            if kind == "flush" and rng.random() < 0.35:
                op["scope"] = "all"
            else:
                op["addr"] = addr
                if kind == "flush":
                    op["scope"] = "line"
        else:
            op["local_cycles"] = rng.randrange(0, 4)
        ops.append(op)
    return ops


# ----------------------------------------------------------- validations


def _result_summary(result: dict) -> dict:
    """Compact deterministic scenario summary/threshold report."""
    return {
        "cycles": result["cycles"],
        "responses": result["responses"],
        "session_requests": len(result["finish"]),
        "trace_events": len(result["trace"]),
        "engines": result["engines"],
        "completion_queue": result["completion_queue"],
        "coherence_events": result["coherence_events"],
        "workload": result["workload"],
    }


def validate_scenario_result(result: dict, ops: list[dict], config: dict,
                             trace: list[dict] | None = None) -> dict:
    """Check deterministic structural invariants of one integrated run."""
    checks = {}
    planned = {name: 0 for name in SUPPORTED_ENGINES}
    planned_total = 0
    for op in ops:
        planned[op["engine"]] += 1
        planned_total += 1
    engines = result["engines"]
    engines_ok = True
    for name in SUPPORTED_ENGINES:
        st = engines[name]
        ecfg = config["engines"][name]
        cap = int(ecfg["queue_depth"])
        ok = (
            st["queue_depth"] == cap and
            st["submitted"] == planned[name] and
            st["accepted"] == planned[name] and
            st["issued"] == planned[name] and
            st["completed"] == planned[name] and
            st["max_queue_occupancy"] <= cap and
            st["peak_inflight"] <= int(ecfg["max_inflight"]) and
            st["wait_cycles_total"] >= 0 and
            st["queue_wait_cycles_total"] >= 0 and
            st["service_cycles_total"] >= 0 and
            st["backpressure_cycles"] >= 0 and
            st["queue_occupancy_cycles"] >= 0 and
            st["active_cycles"] >= 0 and
            st["drain_cycles"] >= 0 and
            st["last_complete_cycle"] >= st["last_accept_cycle"]
            if planned[name] > 0 else
            st["submitted"] == 0 and st["accepted"] == 0 and
            st["completed"] == 0 and st["max_queue_occupancy"] == 0
        )
        checks[f"engine_{name}_ok"] = bool(ok)
        engines_ok = engines_ok and bool(ok)
    checks["engines_ok"] = engines_ok
    cq = result["completion_queue"]
    qcfg = config["completion_queue"]
    cq_ok = (
        cq["depth"] == int(qcfg["depth"]) and
        cq["record_bytes"] == int(qcfg["record_bytes"]) and
        cq["max_occupancy"] <= int(qcfg["depth"]) and
        cq["accepted"] == cq["committed"] == cq["drained"] ==
        cq["offered"] and
        cq["dword_writes"] == cq["committed"] * (int(qcfg["record_bytes"]) // 4) and
        cq["wait_cycles_total"] >= 0 and
        cq["occupancy_cycles"] >= 0 and
        cq["drain_cycles"] >= 0 and
        cq["last_drain_cycle"] >= cq["last_accept_cycle"]
        if cq["offered"] > 0 else
        cq["accepted"] == 0 and cq["committed"] == 0 and
        cq["drained"] == 0 and cq["dword_writes"] == 0
    )
    checks["completion_queue_ok"] = bool(cq_ok)
    checks["workload_complete_ok"] = (
        result["workload"]["planned_ops"] == planned_total and
        result["workload"]["completed_ops"] == planned_total)
    session_ops = sum(1 for op in ops if op["op"] not in LOCAL_OPS)
    checks["response_count_ok"] = (
        result["responses"] == session_ops + cq["committed"] and
        len(result["finish"]) == result["responses"])
    # Coherence stage must remain bounded and reach a consumed response set.
    m = result["metrics"]
    capacity_ok = (
        m["l1_peak_outstanding"] <= int(config["l1"]["slots"]) and
        m["l1_wb_peak"] <= int(config["coherence"]["l1_wb_queue_depth"]) and
        m["l2_wb_peak"] <= int(config["coherence"]["l2_wb_queue_depth"]) and
        m["snoop_peak"] <= int(config["coherence"]["snoop_queue_depth"]) and
        m["l2_peak_outstanding"] <= int(config["l2"]["wrapper_ext_ids"]) and
        m["l2_max_slice_pending"] <= int(config["l2"]["pipe_depth"]) and
        m["ctrl_max_queue"] <= int(config["mem_controller"]["queue_depth"]) and
        m["dram_peak_inflight"] <= int(config["dram"]["concurrency"]) and
        m["event_queue_peak"] <= int(config["coherence"]["event_queue_depth"])
    )
    checks["capacity_ok"] = bool(capacity_ok)
    ctrl_active_ok = (
        m["ctrl_active_cycles"] ==
        timing_v5.memctl_active_cycles(
            m["ctrl_row_hits"], m["ctrl_row_misses"],
            config["mem_controller"]))
    checks["ctrl_active_ok"] = bool(ctrl_active_ok)
    dram_ok = (m["dram_requests"] == m["dram_responses"] and
               m["dram_peak_inflight"] <= int(config["dram"]["concurrency"]))
    checks["dram_ok"] = bool(dram_ok)
    # Engine session requests must pair with top-level responses and finish.
    checks["request_pairs_ok"] = bool(
        result["responses"] == len(result["finish"]))
    trace_ok = True
    trace_pairs = True
    causality_ok = True
    engine_trace_ok = True
    cq_trace_ok = True
    if trace is not None:
        tchecks = timing_v5_coh._check_trace(trace, result)
        trace_pairs = bool(tchecks["trace_pairs"])
        causality_ok = bool(tchecks["causality_ok"])
        by_id: dict[int, list[dict]] = {}
        for e in trace:
            if e.get("level") in ("engine", "cq"):
                by_id.setdefault(int(e["id"]), []).append(e)
        for op in ops:
            evs = [e for e in by_id.get(int(op["id"]), [])
                   if e.get("level") == "engine"]
            names = [e["event"] for e in evs]
            if names.count("submit") != 1 or names.count("accept") != 1 or \
                    names.count("issue") != 1 or names.count("complete") != 1:
                engine_trace_ok = False
                break
            cycles = [int(e["cycle"]) for e in evs
                      if e["event"] in ("submit", "accept", "issue",
                                        "complete")]
            if cycles != sorted(cycles):
                engine_trace_ok = False
                break
        cq_events: dict[int, list[dict]] = {}
        for e in trace:
            if e.get("level") == "cq" and e.get("event") in (
                    "offer", "accept", "write_start", "write_issue",
                    "commit", "drain"):
                cq_events.setdefault(int(e["id"]), []).append(e["event"])
        for rec_id, evnames in cq_events.items():
            if "offer" in evnames:
                for required in ("offer", "accept", "write_start",
                                 "write_issue", "commit", "drain"):
                    if evnames.count(required) != 1:
                        cq_trace_ok = False
                if evnames.index("offer") > evnames.index("accept") or \
                        evnames.index("accept") > evnames.index("write_start") or \
                        evnames.index("write_start") > evnames.index("write_issue") or \
                        evnames.index("write_issue") > evnames.index("commit") or \
                        evnames.index("commit") > evnames.index("drain"):
                    cq_trace_ok = False
        trace_ok = bool(trace_pairs and causality_ok and engine_trace_ok and
                        cq_trace_ok)
    checks["trace_pairs"] = trace_pairs
    checks["causality_ok"] = causality_ok
    checks["engine_trace_ok"] = engine_trace_ok
    checks["completion_queue_trace_ok"] = cq_trace_ok
    checks["trace_ok"] = bool(trace_ok)
    checks["all_ok"] = all(checks.values())
    return checks


def run_scenario(config: dict, ops: list[dict], *, record_events: bool = True,
                 max_time: int = 1000000) -> dict:
    session1 = FullEventQueueModel(
        config, record_events=record_events, max_time=max_time).run(ops)
    session2 = FullEventQueueModel(
        config, record_events=record_events, max_time=max_time).run(ops)
    deterministic = (
        session1["cycles"] == session2["cycles"] and
        session1["finish"] == session2["finish"] and
        session1["metrics"] == session2["metrics"] and
        session1["engines"] == session2["engines"] and
        session1["completion_queue"] == session2["completion_queue"] and
        session1["coherence_events"] == session2["coherence_events"] and
        session1["trace"] == session2["trace"]
    )
    checks = validate_scenario_result(
        session1, ops, config,
        session1["trace"] if record_events else None)
    checks["deterministic"] = bool(deterministic)
    checks["all_ok"] = bool(checks["all_ok"] and deterministic)
    summary = _result_summary(session1)
    summary["checks"] = checks
    summary["deterministic"] = bool(deterministic)
    if record_events:
        summary["trace_sample"] = session1["trace"][:32]
    return summary


def validate_backpressure(data: dict) -> dict:
    base_cfg = engine_config_from_data(data)
    ops = backpressure_scenario_ops()
    base = run_scenario(base_cfg, ops)
    tight_cfg = engine_config_from_data(data)
    for name in SUPPORTED_ENGINES:
        tight_cfg["engines"][name].update({
            "queue_depth": 1, "issue_latency": 2, "max_inflight": 1})
    tight_cfg["completion_queue"].update({
        "depth": 1, "consumer_latency": 4})
    tight = run_scenario(tight_cfg, ops)
    bp_events = sum(
        tight["engines"][n]["backpressure_events"]
        for n in SUPPORTED_ENGINES) + \
        tight["completion_queue"]["backpressure_events"]
    base_wait = sum(base["engines"][n]["wait_cycles_total"]
                    for n in SUPPORTED_ENGINES) + \
        base["completion_queue"]["wait_cycles_total"]
    tight_wait = sum(tight["engines"][n]["wait_cycles_total"]
                     for n in SUPPORTED_ENGINES) + \
        tight["completion_queue"]["wait_cycles_total"]
    base_engine_finish = max(
        base["engines"][n]["last_complete_cycle"]
        for n in SUPPORTED_ENGINES)
    tight_engine_finish = max(
        tight["engines"][n]["last_complete_cycle"]
        for n in SUPPORTED_ENGINES)
    direction = (
        bp_events > 0 and tight_wait > base_wait and
        tight_engine_finish > base_engine_finish and
        tight["checks"]["all_ok"])
    return {
        "base_cycles": base["cycles"],
        "tight_cycles": tight["cycles"],
        "backpressure_events": bp_events,
        "base_wait_cycles": base_wait,
        "tight_wait_cycles": tight_wait,
        "base_engine_finish_cycle": base_engine_finish,
        "tight_engine_finish_cycle": tight_engine_finish,
        "backpressure_ok": bool(direction),
        "base": base,
        "tight": tight,
    }


def validate_completion_queue(data: dict) -> dict:
    cfg = engine_config_from_data(data)
    cfg["engines"]["cp"]["queue_depth"] = 8
    cfg["engines"]["cu"]["queue_depth"] = 8
    cfg["engines"]["dma"]["queue_depth"] = 8
    cfg["engines"]["mcu"]["queue_depth"] = 8
    ops = completion_queue_scenario_ops(10)
    immediate = run_scenario(cfg, ops)
    # 32-byte records: 8 dword writes per committed record.
    dword_ok_32 = immediate["completion_queue"]["dword_writes"] == \
        immediate["completion_queue"]["committed"] * 8
    # Coalescing threshold 4 + recorded A2g timer 2000 cycles.
    coal_cfg = copy.deepcopy(cfg)
    coal_cfg["completion_queue"].update({
        "coalesce_threshold": 4, "coalesce_timer_cycles": 2000})
    coarse = run_scenario(coal_cfg, ops)
    coal_ok = (
        coarse["completion_queue"]["irq_raised"] >= 2 and
        coarse["completion_queue"]["threshold_hits"] >= 2 and
        coarse["completion_queue"]["coalesced_events"] ==
        coarse["completion_queue"]["committed"]
    )
    # 64-byte records: 16 dword writes per committed record.
    cfg64 = copy.deepcopy(cfg)
    cfg64["completion_queue"]["record_bytes"] = 64
    rec64 = run_scenario(cfg64, completion_queue_scenario_ops(6))
    dword_ok_64 = rec64["completion_queue"]["dword_writes"] == \
        rec64["completion_queue"]["committed"] * 16
    # Timer-only path with a tiny timer verifies timer-hit accounting.
    timer_cfg = copy.deepcopy(cfg)
    timer_cfg["completion_queue"].update({
        "coalesce_threshold": 16, "coalesce_timer_cycles": 20})
    timer = run_scenario(timer_cfg, completion_queue_scenario_ops(3))
    timer_ok = timer["completion_queue"]["timer_hits"] >= 1
    return {
        "immediate": immediate,
        "coalesced": coarse,
        "records_64": rec64,
        "timer": timer,
        "dword_ok_32": bool(dword_ok_32),
        "dword_ok_64": bool(dword_ok_64),
        "coalesced_ok": bool(coal_ok),
        "timer_ok": bool(timer_ok),
        "all_ok": bool(
            immediate["checks"]["all_ok"] and coarse["checks"]["all_ok"] and
            rec64["checks"]["all_ok"] and timer["checks"]["all_ok"] and
            dword_ok_32 and dword_ok_64 and coal_ok and timer_ok),
    }


def validate_coherence_interactions(data: dict) -> dict:
    cfg = engine_config_from_data(data)
    ops = directed_scenario_ops()
    res = run_scenario(cfg, ops)
    ce = res["coherence_events"]
    checks = {
        "l1_writebacks": ce["l1_writebacks"] > 0,
        "l1_writeback_bytes": ce["l1_writeback_bytes"] > 0 and
        ce["l1_writeback_bytes"] % int(cfg["l1"]["line_bytes"]) == 0,
        "snoops": ce["snoop_started"] > 0 and
        ce["snoop_acked"] == ce["snoop_started"],
        "invalidations": ce["invalidations"] > 0 and
        ce["invalidation_acks"] == ce["invalidations"],
        "flushes": ce["flushes"] > 0 and
        ce["flush_acks"] == ce["flushes"],
        "l2_writebacks": ce["l2_mem_wb_complete"] > 0 and
        ce["l2_mem_wb_bytes"] > 0,
        "l2_writeback_pairs": ce["l2_mem_wb_issue"] >=
        ce["l2_mem_wb_complete"] and ce["l2_mem_wb_complete"] > 0,
    }
    cq = res["completion_queue"]
    engine_events = {
        name: res["engines"][name]["completed"]
        for name in SUPPORTED_ENGINES
    }
    checks["all_engines_exercised"] = all(v > 0 for v in engine_events.values())
    checks["completion_queue_exercised"] = cq["committed"] > 0 and \
        cq["drained"] == cq["committed"]
    checks["scenario_checks"] = res["checks"]["all_ok"]
    return {
        "result": res,
        "engine_completed": engine_events,
        "coherence_checks": checks,
        "all_ok": all(checks.values()),
    }


def validate_stale_race(data: dict) -> dict:
    cfg = engine_config_from_data(data)
    ops = stale_race_scenario_ops()
    res = run_scenario(cfg, ops)
    ce = res["coherence_events"]
    session_ops = sum(1 for op in ops if op["op"] not in LOCAL_OPS)
    checks = {
        "stale_drop": ce["stale_fill_dropped"] >= 1,
        "stale_retry": ce["stale_fill_retries"] >= 1,
        "responses": res["responses"] ==
        session_ops + res["completion_queue"]["committed"] and
        res["checks"]["all_ok"],
        "deterministic": res["checks"]["deterministic"],
        "invalidation_ack": ce["invalidations"] == ce["invalidation_acks"]
        and ce["invalidations"] >= 1,
    }
    return {"result": res, "checks": checks,
            "all_ok": all(checks.values())}


def validate_fault_matrix(data: dict) -> dict:
    cfg = engine_config_from_data(data)
    cases: list[dict] = []

    def check(name: str, want: str, fn) -> None:
        got = None
        try:
            fn()
        except CoherenceFault as exc:
            got = exc.code
        cases.append({"name": name, "expected": want, "got": got,
                      "ok": got == want})

    def bad_cfg(mutator):
        c = copy.deepcopy(cfg)
        mutator(c)
        return lambda: FullEventQueueModel(c)

    def run_bad_config(mutator):
        c = copy.deepcopy(cfg)
        mutator(c)
        return lambda: FullEventQueueModel(c).run(
            [{"id": 1, "engine": "cp", "op": "command", "arrival": 0}])

    check("unsupported_engine", "config.unsupported_engine",
          bad_cfg(lambda c: c["engines"].update(
              {"gpu": copy.deepcopy(c["engines"]["cp"])})))
    check("queue_depth_zero", "config.geometry",
          bad_cfg(lambda c: c["engines"]["cp"].update({"queue_depth": 0})))
    check("cq_depth_zero", "config.geometry",
          bad_cfg(lambda c: c["completion_queue"].update({"depth": 0})))
    check("record_bytes_16", "config.unsupported_record_bytes",
          bad_cfg(lambda c: c["completion_queue"].update(
              {"record_bytes": 16})))
    check("record_bytes_128", "config.unsupported_record_bytes",
          bad_cfg(lambda c: c["completion_queue"].update(
              {"record_bytes": 128})))
    check("requesters_short", "config.unsupported_combination",
          bad_cfg(lambda c: c["coherence"].update({"requesters": 2})))
    check("timed_without_threshold", "config.unsupported_combination",
          bad_cfg(lambda c: c["completion_queue"].update(
              {"coalesce_threshold": 0, "coalesce_timer_cycles": 10})))
    check("threshold_over_bound", "config.geometry",
          bad_cfg(lambda c: c["completion_queue"].update(
              {"coalesce_threshold": 17})))
    check("l2_disabled", "config.unsupported_combination",
          bad_cfg(lambda c: c["l2"].update({"enabled": False})))
    check("event_queue_depth_zero", "config.queue_depth",
          bad_cfg(lambda c: (c["coherence"].update(
              {"event_queue_depth": 0}), c.update(
                  {"event_queue_depth": 0}))))
    check("duplicate_workload_id", "workload.duplicate_id",
          lambda: validate_workload([
              {"id": 1, "engine": "cp", "op": "command", "arrival": 0},
              {"id": 1, "engine": "cu", "op": "command", "arrival": 0},
          ], cfg))
    check("unknown_engine", "workload.unsupported_engine",
          lambda: validate_workload([
              {"id": 1, "engine": "gpu", "op": "read", "addr": 0,
               "arrival": 0}], cfg))
    check("unknown_op", "workload.unsupported_op",
          lambda: validate_workload([
              {"id": 1, "engine": "cp", "op": "reset", "arrival": 0}], cfg))
    check("missing_addr", "workload.missing_addr",
          lambda: validate_workload([
              {"id": 1, "engine": "cu", "op": "read", "arrival": 0}], cfg))
    check("bad_scope", "workload.bad_scope",
          lambda: validate_workload([
              {"id": 1, "engine": "cp", "op": "invalidate", "addr": 0,
               "scope": "all", "arrival": 0}], cfg))
    check("dependency_cycle", "workload.dependency_cycle",
          lambda: validate_workload([
              {"id": 1, "engine": "cp", "op": "command", "arrival": 0,
               "after": [2]},
              {"id": 2, "engine": "cu", "op": "command", "arrival": 0,
               "after": [1]}], cfg))
    check("bad_requester", "workload.bad_requester",
          lambda: validate_workload([
              {"id": 1, "engine": "cu", "op": "read", "addr": 0,
               "arrival": 0, "requester": 0}], cfg))
    check("barrier_on_memory_op", "workload.unsupported_op",
          lambda: validate_workload([
              {"id": 1, "engine": "cu", "op": "read", "addr": 0,
               "arrival": 0, "barrier": True}], cfg))

    def tiny_event_queue():
        c = copy.deepcopy(cfg)
        c["coherence"]["event_queue_depth"] = 2
        c["event_queue_depth"] = 2
        ops = [{"id": i, "engine": "cp", "op": "command", "arrival": 0}
               for i in range(1, 8)]
        FullEventQueueModel(c).run(ops)

    check("event_queue_overflow", "event_queue_full", tiny_event_queue)

    def local_cycles_negative():
        validate_workload([
            {"id": 1, "engine": "cp", "op": "command", "arrival": 0,
             "local_cycles": -1}], cfg)

    check("negative_local_cycles", "config.geometry", local_cycles_negative)

    return {"cases": cases, "ok": all(c["ok"] for c in cases),
            "passed": sum(1 for c in cases if c["ok"]),
            "total": len(cases)}


def validate_random_holdout(data: dict, seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> dict:
    cfg = engine_config_from_data(data)
    rows = []
    all_ok = True
    digests = []
    for seed in seeds:
        ops = random_workload(seed, count=24)
        # Independent deterministic regeneration must be identical.
        ops2 = random_workload(seed, count=24)
        same_workload = ops == ops2
        res = run_scenario(cfg, ops)
        digest = json.dumps({
            "cycles": res["cycles"],
            "engines": res["engines"],
            "completion_queue": res["completion_queue"],
            "coherence_events": res["coherence_events"],
            "workload": res["workload"],
        }, sort_keys=True, separators=(",", ":"))
        # Small deterministic digest using Python hash-free arithmetic.
        h = 2166136261
        for b in digest.encode("utf-8"):
            h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        ok = bool(same_workload and res["checks"]["all_ok"] and
                  res["deterministic"])
        all_ok = all_ok and ok
        digests.append((seed, f"{h:08x}"))
        rows.append({
            "seed": int(seed),
            "ops": len(ops),
            "cycles": res["cycles"],
            "trace_events": res["trace_events"],
            "digest": f"{h:08x}",
            "ok": ok,
        })
    return {"rows": rows, "digests": digests, "ok": all_ok,
            "all_ok": all_ok}


def recorded_rtl_trace_ops() -> list[dict]:
    """Deterministic write-back/coherence scenario anchored to recorded rows.

    The scenario exercises the recorded v5 coherence contract (write-back L1,
    snoop/write-back on peer read, invalidation, explicit flush, refill and a
    second dirty line) with all four engines and one fence barrier.  It is a
    structural replay fixture derived from recorded RTL counter rows, not a
    raw waveform capture.
    """
    return [
        {"id": 1, "engine": "cu", "op": "write", "addr": 0x100,
         "arrival": 0},
        {"id": 2, "engine": "dma", "op": "read", "addr": 0x100,
         "arrival": 0, "after": [1]},
        {"id": 3, "engine": "mcu", "op": "read", "addr": 0x100,
         "arrival": 0, "after": [2]},
        {"id": 4, "engine": "cp", "op": "invalidate", "addr": 0x100,
         "arrival": 0, "after": [3]},
        {"id": 5, "engine": "cu", "op": "read", "addr": 0x100,
         "arrival": 0, "after": [4]},
        {"id": 6, "engine": "cp", "op": "fence", "arrival": 0,
         "barrier": True},
        {"id": 7, "engine": "mcu", "op": "write", "addr": 0x100,
         "arrival": 0, "after": [6]},
        {"id": 8, "engine": "dma", "op": "read", "addr": 0x100,
         "arrival": 0, "after": [7]},
        {"id": 9, "engine": "cp", "op": "flush", "scope": "all",
         "arrival": 0, "after": [8]},
        {"id": 10, "engine": "cu", "op": "write", "addr": 0x200,
         "arrival": 0, "after": [9]},
        {"id": 11, "engine": "cp", "op": "invalidate", "addr": 0x200,
         "arrival": 0, "after": [10]},
        {"id": 12, "engine": "cu", "op": "read", "addr": 0x200,
         "arrival": 0, "after": [11]},
    ]


def validate_recorded_trace_replay(data: dict) -> dict:
    """Replay the coherence/write-back trace against recorded RTL anchors."""
    cfg = engine_config_from_data(data)
    ops = recorded_rtl_trace_ops()
    session = FullEventQueueModel(cfg, record_events=True).open_session(ops)
    session.start()
    res1 = session.run()
    session2 = FullEventQueueModel(cfg, record_events=True).open_session(ops)
    session2.start()
    res2 = session2.run()
    trace = res1["trace"]
    trace_sha = hashlib.sha256(
        json.dumps(trace, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    result_checks = validate_scenario_result(res1, ops, cfg, trace)
    checks = {
        "deterministic": res1["trace"] == res2["trace"] and
        res1["cycles"] == res2["cycles"] and
        res1["engines"] == res2["engines"] and
        res1["completion_queue"] == res2["completion_queue"] and
        res1["coherence_events"] == res2["coherence_events"],
        "trace_pairs": bool(result_checks["trace_pairs"]),
        "scenario_checks": bool(result_checks["all_ok"]),
        "monotonic": all(int(a["cycle"]) <= int(b["cycle"])
                         for a, b in zip(trace, trace[1:])),
    }
    ev = res1["coherence_events"]
    checks.update({
        "writeback_observed": ev["l1_writebacks"] > 0 and
        ev["l2_mem_wb_complete"] > 0,
        "snoop_observed": ev["snoop_started"] > 0 and
        ev["snoop_acked"] == ev["snoop_started"],
        "invalidation_observed": ev["invalidations"] > 0 and
        ev["invalidation_acks"] == ev["invalidations"],
        "flush_observed": ev["flushes"] > 0 and
        ev["flush_acks"] == ev["flushes"],
        "dram_paired": ev["dram_requests"] == ev["dram_responses"] and
        ev["dram_requests"] > 0,
    })
    # Event-level ordering: each request's accept precedes its response, and
    # each write-back/snoop/invalidate/flush lifecycle is complete and ordered.
    by_id: dict[int, list[dict]] = {}
    for event in trace:
        if isinstance(event.get("id"), int):
            by_id.setdefault(int(event["id"]), []).append(event)
    lifecycle_ok = True
    for rid, items in by_id.items():
        accepts = [e for e in items if e["event"] == "accept"]
        responses = [e for e in items if e["event"] in (
            "response", "complete", "write_complete", "ack")]
        if accepts and responses:
            first_accept = min(int(e["cycle"]) for e in accepts)
            if any(int(e["cycle"]) < first_accept for e in responses):
                lifecycle_ok = False
    checks["lifecycle_order"] = lifecycle_ok
    levels = {e["level"] for e in trace}
    checks["levels_present"] = all(
        level in levels for level in
        ("top", "l1", "l2", "wb", "snoop", "coh", "dram", "engine"))
    # Recorded-RTL anchor bounds inherited for this replay.
    l2, mc = timing_v5_coh.validate_l2_and_controller(data)
    rf = timing_v5_coh.validate_recorded_fixtures(data)
    checks["recorded_l2_fit_bound"] = (
        l2["fit"]["mape_pct"] <= 3.0 and abs(l2["fit"]["worst_pct"]) <= 4.0)
    checks["recorded_holdout_exact"] = (
        l2["holdout"]["mape_pct"] == 0.0 and l2["peak_ok"])
    checks["recorded_controller_exact"] = mc["all_exact"]
    checks["recorded_fixtures_exact"] = rf["fixture_ok"]
    # Named structural event signature (ordered, unique event names).
    signature = sorted({f"{e['level']}.{e['event']}" for e in trace})
    expected_subset = {
        "engine.submit", "engine.accept", "engine.issue", "engine.complete",
        "l1.lookup_miss", "l1.fill_install", "l1.response",
        "l2.accept", "l2.mshr_alloc", "l2.fill_enqueue", "l2.mem_issue",
        "l2.fill_complete", "l2.lookup_hit", "l2.response",
        "wb.l1_wb_enqueue", "wb.l1_wb_complete", "wb.l2_wb_issue",
        "wb.l2_wb_complete", "snoop.snoop_enqueue", "snoop.snoop_start",
        "snoop.snoop_ack", "coh.invalidate_start", "coh.invalidate_complete",
        "coh.flush_start", "coh.flush_complete",
        "dram.request", "dram.response",
    }
    checks["event_signature_ok"] = expected_subset.issubset(set(signature))
    return {
        "result": res1,
        "checks": checks,
        "all_ok": all(checks.values()),
        "trace_events": len(trace),
        "cycles": res1["cycles"],
        "trace_sha256": trace_sha,
        "signature": signature,
    }


def validate_seed_sweep(data: dict, seeds: tuple[int, ...] = tuple(range(16))) -> dict:
    """Deterministic multi-seed holdout sweep over the integrated model."""
    cfg = engine_config_from_data(data)
    rows = []
    digests = []
    all_ok = True
    for seed in seeds:
        ops = random_workload(int(seed), count=24)
        res = run_scenario(cfg, ops)
        digest = json.dumps({
            "cycles": res["cycles"],
            "engines": res["engines"],
            "completion_queue": res["completion_queue"],
            "coherence_events": res["coherence_events"],
            "workload": res["workload"],
        }, sort_keys=True, separators=(",", ":"))
        h = 2166136261
        for b in digest.encode("utf-8"):
            h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        ok = bool(res["checks"]["all_ok"] and res["deterministic"])
        all_ok = all_ok and ok
        rows.append({
            "seed": int(seed),
            "cycles": res["cycles"],
            "trace_events": res["trace_events"],
            "digest": f"{h:08x}",
            "ok": ok,
        })
        digests.append(f"{h:08x}")
    return {
        "seeds": [int(s) for s in seeds],
        "rows": rows,
        "digests": digests,
        "count": len(rows),
        "ok": all_ok,
        "all_ok": all_ok,
    }


def validate_engine_fixture_anchors(data: dict) -> dict:
    cfg = engine_config_from_data(data)
    fx = RECORDED_ENGINE_FIXTURES
    defaults = data["default_contracts"]
    checks = {
        "a2g_depth_matches": cfg["completion_queue"]["depth"] ==
        fx["completion_queue"]["a2g_pending_fifo_depth"],
        "a2g_high_water_not_over_depth":
            fx["completion_queue"]["a2g_high_water"] <=
            fx["completion_queue"]["a2g_pending_fifo_depth"],
        "a2e_32b_dwords": fx["completion_queue"][
            "a2e_dword_writes_per_record"][0] == 32 // 4,
        "a2e_64b_dwords": fx["completion_queue"][
            "a2e_dword_writes_per_record"][1] == 64 // 4,
        "a2e_record_bytes": fx["completion_queue"]["a2e_record_bytes"] ==
        [32, 64],
        "default_record_bytes_supported":
            cfg["completion_queue"]["record_bytes"] in (32, 64),
        "default_contracts_exact": all(
            defaults[k] == fx["default_contracts"][k]
            for k in fx["default_contracts"]),
        "dma_mq_order_recorded": fx["dma"]["mq_order"] == "0101" and
        fx["dma"]["mq_overlap_compute"] > 0,
        "cp_unit_recorded": fx["cp"]["unit_cycles"] == 131 and
        fx["cp"]["unit_mem_reqs"] == 19,
        "mcu_fw_stages_recorded": fx["mcu"]["mcu_fw_stages"] == 202,
    }
    return {"checks": checks, "ok": all(checks.values()),
            "fixtures": fx}


def fit_parameters(obs: dict) -> dict:
    """Recompute inherited recorded-RTL v5 fit; engine params are structural."""
    return timing_v5_coh.fit_parameters(obs)


def compare_parameters(stored: dict, fitted: dict, path: str = "") -> list[str]:
    return timing_v5_coh.compare_parameters(stored, fitted, path)


def calibration_error_bounds(data: dict) -> dict:
    l2, mc = timing_v5_coh.validate_l2_and_controller(data)
    rf = timing_v5_coh.validate_recorded_fixtures(data)
    anchors = validate_engine_fixture_anchors(data)
    fit = l2["fit"]
    hold = l2["holdout"]
    return {
        "calibrated_l2_fit_mape_pct": round(float(fit["mape_pct"]), 4),
        "calibrated_l2_fit_worst_pct": round(float(fit["worst_pct"]), 4),
        "calibrated_l2_holdout_mape_pct": round(float(hold["mape_pct"]), 4),
        "calibrated_l2_holdout_worst_pct": round(float(hold["worst_pct"]), 4),
        "calibrated_l2_peak_outstanding_exact": bool(l2["peak_ok"]),
        "calibrated_mem_controller_exact": bool(mc["all_exact"]),
        "calibrated_mem_controller_error_pct": 0.0 if mc["all_exact"] else None,
        "recorded_coherence_fixtures_exact": bool(rf["fixture_ok"]),
        "recorded_engine_fixture_anchors_exact": bool(anchors["ok"]),
        "engine_queue_timing_error_bound_pct": None,
        "engine_queue_timing_note": (
            "Engine/CQ queue/wait/drain parameters are bounded structural "
            "constants anchored to recorded capacities/record widths; they "
            "are not cycle-fitted, so no engine-stage RTL error bound is "
            "claimed. Timing error inheritance is the calibrated v5 L2 "
            "fit/held-out evidence plus exact controller contract."),
    }


def validate_all(data: dict) -> dict:
    fitted = fit_parameters(data["observations"])
    mismatches = compare_parameters(data["parameters"], fitted)
    l2, mc = timing_v5_coh.validate_l2_and_controller(data)
    rf = timing_v5_coh.validate_recorded_fixtures(data)
    anchors = validate_engine_fixture_anchors(data)
    cfg = engine_config_from_data(data)
    ops = directed_scenario_ops()
    directed = run_scenario(cfg, ops)
    coherence = validate_coherence_interactions(data)
    stale_race = validate_stale_race(data)
    backpressure = validate_backpressure(data)
    completion = validate_completion_queue(data)
    faults = validate_fault_matrix(data)
    random_holdout = validate_random_holdout(data)
    seed_sweep = validate_seed_sweep(data)
    trace_replay = validate_recorded_trace_replay(data)
    bounds = calibration_error_bounds(data)
    extra_coherence_ok = (
        coherence["result"]["checks"]["all_ok"] and
        coherence["result"]["checks"]["trace_pairs"] and
        coherence["result"]["checks"]["causality_ok"] and
        coherence["result"]["checks"]["capacity_ok"] and
        coherence["result"]["checks"]["ctrl_active_ok"] and
        coherence["result"]["checks"]["dram_ok"]
    )
    return {
        "model_version": MODEL_VERSION,
        "inherited_v5": {
            "l2_event_burst": l2,
            "mem_controller": mc,
            "recorded_fixtures": rf,
        },
        "parameter_mismatches": mismatches,
        "engine_anchors": anchors,
        "directed": directed,
        "coherence_interactions": coherence,
        "stale_race": stale_race,
        "backpressure": backpressure,
        "completion_queue": completion,
        "fault_matrix": faults,
        "random_holdout": random_holdout,
        "seed_sweep": seed_sweep,
        "recorded_trace_replay": {
            k: v for k, v in trace_replay.items() if k != "result"
        },
        "error_bounds": bounds,
        "all_ok": bool(
            not mismatches and l2["peak_ok"] and mc["all_exact"] and
            rf["fixture_ok"] and
            anchors["ok"] and directed["checks"]["all_ok"] and
            extra_coherence_ok and stale_race["all_ok"] and
            backpressure["backpressure_ok"] and
            completion["all_ok"] and faults["ok"] and
            random_holdout["ok"] and seed_sweep["ok"] and
            trace_replay["all_ok"]),
    }


def check_budgets(validation: dict, budgets: dict) -> list[str]:
    failures = []
    l2 = validation["inherited_v5"]["l2_event_burst"]
    b = budgets.get("l2_event_burst", {})
    if b.get("peak_exact", True) and not l2["peak_ok"]:
        failures.append("l2_event_burst: peak outstanding mismatch")
    for key in ("fit", "holdout"):
        if key in b and l2[key]["mape_pct"] > float(b[f"{key}_mape_pct"]):
            failures.append(
                f"l2_event_burst {key} MAPE "
                f"{l2[key]['mape_pct']:.2f}% > "
                f"{b[f'{key}_mape_pct']}%")
        if key in b and abs(l2[key]["worst_pct"]) > float(b["worst_pct"]):
            failures.append(
                f"l2_event_burst {key} worst "
                f"{l2[key]['worst_pct']:+.2f}% > +/-{b['worst_pct']}%")
    mc = validation["inherited_v5"]["mem_controller"]
    if budgets.get("mem_controller", {}).get("exact", True) and \
            not mc["all_exact"]:
        failures.append("mem_controller: exact contract mismatch")
    rf = validation["inherited_v5"]["recorded_fixtures"]
    if budgets.get("recorded_fixtures", {}).get("check", True) and \
            not rf["fixture_ok"]:
        failures.append("recorded_coherence_fixtures: mismatch")
    v6b = budgets.get("v6_integrated", {})
    if v6b.get("directed_ok", True) and \
            not validation["directed"]["checks"]["all_ok"]:
        failures.append("v6 directed integrated scenario failed")
    if v6b.get("coherence_interactions_ok", True) and \
            not validation["coherence_interactions"]["all_ok"]:
        failures.append("v6 coherence interactions failed")
    if v6b.get("stale_race_ok", True) and \
            not validation["stale_race"]["all_ok"]:
        failures.append("v6 stale-epoch race failed")
    if v6b.get("backpressure_ok", True) and \
            not validation["backpressure"]["backpressure_ok"]:
        failures.append("v6 backpressure direction failed")
    if v6b.get("completion_queue_ok", True) and \
            not validation["completion_queue"]["all_ok"]:
        failures.append("v6 completion queue checks failed")
    if v6b.get("fault_matrix_ok", True) and \
            not validation["fault_matrix"]["ok"]:
        failures.append("v6 fault matrix failed")
    if v6b.get("random_holdout_ok", True) and \
            not validation["random_holdout"]["ok"]:
        failures.append("v6 random holdout checks failed")
    if v6b.get("seed_sweep_ok", True) and \
            not validation["seed_sweep"]["ok"]:
        failures.append("v6 deterministic seed sweep failed")
    if v6b.get("recorded_trace_replay_ok", True) and \
            not validation["recorded_trace_replay"]["all_ok"]:
        failures.append("v6 recorded trace replay failed")
    if v6b.get("engine_anchors_ok", True) and \
            not validation["engine_anchors"]["ok"]:
        failures.append("v6 engine fixture anchors failed")
    return failures


def _fmt_engine_line(name: str, st: dict) -> str:
    return (
        f"{name}: depth={st['queue_depth']} peak_occ={st['max_queue_occupancy']} "
        f"occ_avg={st['queue_occupancy_avg']:.3f} "
        f"accepted={st['accepted']} issued={st['issued']} "
        f"completed={st['completed']} "
        f"wait_total/max={st['wait_cycles_total']}/{st['wait_cycles_max']} "
        f"qwait_total/max={st['queue_wait_cycles_total']}/"
        f"{st['queue_wait_cycles_max']} "
        f"service_total/max={st['service_cycles_total']}/"
        f"{st['service_cycles_max']} "
        f"drain={st['drain_cycles']} active={st['active_cycles']} "
        f"bp={st['backpressure_events']}/{st['backpressure_cycles']} "
        f"rc={st['completion_records_emitted']}"
    )


def _fmt_cq_line(cq: dict) -> str:
    return (
        f"cq: depth={cq['depth']} bytes={cq['record_bytes']} "
        f"peak_occ={cq['max_occupancy']} occ_avg={cq['occupancy_avg']:.3f} "
        f"offered={cq['offered']} accepted={cq['accepted']} "
        f"committed={cq['committed']} drained={cq['drained']} "
        f"dword_writes={cq['dword_writes']} "
        f"wait_total/max={cq['wait_cycles_total']}/{cq['wait_cycles_max']} "
        f"drain={cq['drain_cycles']} active={cq['active_cycles']} "
        f"bp={cq['backpressure_events']} "
        f"irq={cq['irq_raised']} thr_hits={cq['threshold_hits']} "
        f"timer_hits={cq['timer_hits']} coalesced={cq['coalesced_events']}"
    )


def _fmt_bounds(bounds: dict) -> str:
    return (
        f"L2 fit MAPE {bounds['calibrated_l2_fit_mape_pct']:.2f}% "
        f"worst {bounds['calibrated_l2_fit_worst_pct']:+.2f}% | "
        f"held-out MAPE {bounds['calibrated_l2_holdout_mape_pct']:.2f}% "
        f"worst {bounds['calibrated_l2_holdout_worst_pct']:+.2f}% | "
        f"controller exact={bounds['calibrated_mem_controller_exact']} | "
        f"engine queue error bound="
        f"{bounds['engine_queue_timing_error_bound_pct']} "
        f"(structural, anchored fixtures exact="
        f"{bounds['recorded_engine_fixture_anchors_exact']})"
    )


def print_scenario_report(summary: dict, bounds: dict | None = None) -> None:
    print(f"model: {MODEL_VERSION}")
    print(f"cycles: {summary['cycles']} "
          f"responses: {summary['responses']} "
          f"trace_events: {summary['trace_events']}")
    for name in SUPPORTED_ENGINES:
        print(_fmt_engine_line(name, summary["engines"][name]))
    print(_fmt_cq_line(summary["completion_queue"]))
    ce = summary["coherence_events"]
    print("coherence: "
          f"l1_hits/misses={ce['l1_hits']}/{ce['l1_misses']} "
          f"l1_wb={ce['l1_writebacks']}/{ce['l1_writeback_bytes']}B "
          f"snoop_start/ack={ce['snoop_started']}/{ce['snoop_acked']} "
          f"invalidate/ack={ce['invalidations']}/"
          f"{ce['invalidation_acks']} "
          f"flush/ack={ce['flushes']}/{ce['flush_acks']} "
          f"stale_drop/retry={ce['stale_fill_dropped']}/"
          f"{ce['stale_fill_retries']} "
          f"l2_wb_issue/complete={ce['l2_mem_wb_issue']}/"
          f"{ce['l2_mem_wb_complete']} ({ce['l2_mem_wb_bytes']}B) "
          f"ctrl_active={ce['ctrl_active_cycles']} "
          f"row_hit/miss={ce['ctrl_row_hits']}/{ce['ctrl_row_misses']} "
          f"dram={ce['dram_requests']}/{ce['dram_responses']} "
          f"q_peak(evq={ce['event_queue_peak']},"
          f"l1={ce['l1_peak_outstanding']},"
          f"l2={ce['l2_peak_outstanding']}/slice="
          f"{ce['l2_max_slice_pending']},"
          f"l1wb={ce['l1_wb_peak']},l2wb={ce['l2_wb_peak']},"
          f"snoop={ce['snoop_peak']},ctrl={ce['ctrl_max_queue']},"
          f"dram={ce['dram_peak_inflight']})")
    if bounds is not None:
        print("error_bounds: " + _fmt_bounds(bounds))
    checks = summary.get("checks", {})
    failed = [k for k, v in checks.items() if not v]
    print(f"checks: {'PASS' if not failed else 'FAIL'}"
          f"{'' if not failed else ' ' + ','.join(failed)}")


def print_report(validation: dict) -> None:
    print(f"model: {validation['model_version']}")
    l2 = validation["inherited_v5"]["l2_event_burst"]
    mc = validation["inherited_v5"]["mem_controller"]
    rf = validation["inherited_v5"]["recorded_fixtures"]
    print("== inherited recorded-RTL calibration (recorded evidence, no refit) ==")
    print(f"L2 event fit MAPE {l2['fit']['mape_pct']:.2f}% "
          f"worst {l2['fit']['worst_pct']:+.2f}% | held-out MAPE "
          f"{l2['holdout']['mape_pct']:.2f}% worst "
          f"{l2['holdout']['worst_pct']:+.2f}% | "
          f"peak_ok={l2['peak_ok']}")
    print(f"controller exact={mc['all_exact']} "
          f"(rows={len(mc['rows']) + len(mc['event_rows'])}) | "
          f"recorded_fixtures_ok={rf['fixture_ok']} | "
          f"parameter_mismatches={len(validation['parameter_mismatches'])}")
    anchors = validation["engine_anchors"]
    print(f"engine fixture anchors ok={anchors['ok']} "
          f"({sum(anchors['checks'].values())}/{len(anchors['checks'])})")
    print("\n== directed integrated scenario (synthetic, not RTL) ==")
    print_scenario_report(validation["directed"])
    print("\n== coherence interaction checks ==")
    cc = validation["coherence_interactions"]["coherence_checks"]
    print(" ".join(f"{k}={v}" for k, v in cc.items()))
    st = validation["stale_race"]
    ce = st["result"]["coherence_events"]
    print("\n== stale-epoch race (synthetic, not RTL) ==")
    print(f"cycles={st['result']['cycles']} "
          f"drops={ce['stale_fill_dropped']} "
          f"retries={ce['stale_fill_retries']} "
          f"invalidate/ack={ce['invalidations']}/{ce['invalidation_acks']} "
          f"checks_ok={st['all_ok']}")
    bp = validation["backpressure"]
    print("\n== queue backpressure direction (synthetic, not RTL) ==")
    print(f"base_cycles={bp['base_cycles']} tight_cycles={bp['tight_cycles']} "
          f"wait_total={bp['base_wait_cycles']}->{bp['tight_wait_cycles']} "
          f"engine_finish={bp['base_engine_finish_cycle']}->"
          f"{bp['tight_engine_finish_cycle']} "
          f"backpressure_events={bp['backpressure_events']} "
          f"backpressure_ok={bp['backpressure_ok']}")
    cq = validation["completion_queue"]
    print("\n== completion queue checks ==")
    print(f"immediate_cycles={cq['immediate']['cycles']} "
          f"coalesced_cycles={cq['coalesced']['cycles']} "
          f"records64_cycles={cq['records_64']['cycles']} "
          f"timer_cycles={cq['timer']['cycles']} "
          f"dword_ok_32/64={cq['dword_ok_32']}/{cq['dword_ok_64']} "
          f"coalesced_ok={cq['coalesced_ok']} timer_ok={cq['timer_ok']} "
          f"all_ok={cq['all_ok']}")
    fm = validation["fault_matrix"]
    print(f"fault matrix {fm['passed']}/{fm['total']} ok={fm['ok']}")
    rh = validation["random_holdout"]
    print(f"random holdout seeds={len(rh['rows'])} ok={rh['ok']} ")
    for row in rh["rows"]:
        print(f"  seed={row['seed']} cycles={row['cycles']} "
              f"trace={row['trace_events']} digest={row['digest']} "
              f"ok={row['ok']}")
    ss = validation["seed_sweep"]
    print(f"deterministic seed sweep seeds={ss['count']} ok={ss['ok']} "
          f"digests={','.join(ss['digests'][:4])}...")
    tr = validation["recorded_trace_replay"]
    print(f"recorded trace replay cycles={tr['cycles']} "
          f"events={tr['trace_events']} sha256={tr['trace_sha256']} "
          f"checks={sum(1 for v in tr['checks'].values() if v)}/"
          f"{len(tr['checks'])} ok={tr['all_ok']}")
    bounds = validation["error_bounds"]
    print("\n== error bounds ==")
    print(_fmt_bounds(bounds))


def load_baseline(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("model_version") != timing_v5_coh.MODEL_VERSION:
        raise ValueError(
            f"unexpected model_version {data.get('model_version')}; expected "
            f"{timing_v5_coh.MODEL_VERSION} recorded-evidence baseline")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--scenario", choices=(
        "directed", "backpressure", "completion_queue", "random"),
        default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", default="",
                    help="write scenario/validation report as JSON")
    ap.add_argument("--out", default="",
                    help="write recomputed inherited fit as JSON")
    args = ap.parse_args(argv)
    data = load_baseline(args.baseline)
    cfg = engine_config_from_data(data)
    bounds = calibration_error_bounds(data)
    if args.scenario is not None:
        if args.scenario == "directed":
            ops = directed_scenario_ops()
            summary = run_scenario(cfg, ops)
        elif args.scenario == "backpressure":
            ops = backpressure_scenario_ops()
            bc = validate_backpressure(data)
            summary = bc["tight"]
        elif args.scenario == "completion_queue":
            ops = completion_queue_scenario_ops(10)
            summary = run_scenario(cfg, ops)
        else:
            ops = random_workload(args.seed, count=24)
            summary = run_scenario(cfg, ops)
        print_scenario_report(summary, bounds)
        failures = [] if summary["checks"]["all_ok"] else ["scenario failed"]
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps({
                "model_version": MODEL_VERSION,
                "scenario": args.scenario,
                "seed": args.seed,
                "error_bounds": bounds,
                "summary": summary,
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for f in failures:
            print(f"FAIL: {f}")
        return 1 if failures else 0
    fitted = fit_parameters(data["observations"])
    mismatches = compare_parameters(data["parameters"], fitted)
    print("== checked-in inherited parameter verification ==")
    if mismatches:
        for msg in mismatches:
            print(f"MISMATCH: {msg}")
    else:
        print("PASS: every checked-in parameter matches the recomputed fit")
    validation = validate_all(data)
    validation["parameter_mismatches"] = mismatches
    print_report(validation)
    failures = check_budgets(validation, data.get("budgets", {}))
    if not args.strict and mismatches:
        failures.extend(f"parameter: {m}" for m in mismatches)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "model_version": MODEL_VERSION,
            "parameters": fitted,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps({
            "model_version": MODEL_VERSION,
            "all_ok": validation["all_ok"],
            "error_bounds": validation["error_bounds"],
            "directed": {k: v for k, v in validation["directed"].items()
                         if k != "trace_sample"},
            "coherence_interactions": {
                k: v for k, v in validation["coherence_interactions"].items()
                if k != "result"},
            "backpressure": {
                "base_cycles": validation["backpressure"]["base_cycles"],
                "tight_cycles": validation["backpressure"]["tight_cycles"],
                "backpressure_events":
                    validation["backpressure"]["backpressure_events"],
                "base_wait_cycles":
                    validation["backpressure"]["base_wait_cycles"],
                "tight_wait_cycles":
                    validation["backpressure"]["tight_wait_cycles"],
                "backpressure_ok":
                    validation["backpressure"]["backpressure_ok"],
            },
            "completion_queue": {
                "immediate": validation["completion_queue"]["immediate"],
                "coalesced": validation["completion_queue"]["coalesced"],
                "records_64": validation["completion_queue"]["records_64"],
                "timer": validation["completion_queue"]["timer"],
                "dword_ok_32": validation["completion_queue"]["dword_ok_32"],
                "dword_ok_64": validation["completion_queue"]["dword_ok_64"],
                "coalesced_ok":
                    validation["completion_queue"]["coalesced_ok"],
                "timer_ok": validation["completion_queue"]["timer_ok"],
                "all_ok": validation["completion_queue"]["all_ok"],
            },
            "fault_matrix": validation["fault_matrix"],
            "random_holdout": validation["random_holdout"],
            "seed_sweep": validation["seed_sweep"],
            "recorded_trace_replay":
                validation["recorded_trace_replay"],
            "engine_anchors": validation["engine_anchors"],
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print("PASS: v6 event-queue/coherence integration structural checks "
          "(calibration inherited from recorded v5 RTL evidence; engine "
          "timings structural/not cycle-fitted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
