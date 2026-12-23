#!/usr/bin/env python3
"""Offline bounded coherence/write-back timing model over v5 (`g8timing-v5-coherence`).

This module layers a bounded, deterministic, pure-Python coherence and
write-back event model on the offline structural hierarchy of
``timing_v5.py``.  It is deliberately **offline**: it reuses the recorded
``g8timing-v5-structural`` calibration split and controller contract, but it
is not wired into gem5's C++ event queue, changes no gem5/RTL source, and
claims no new RTL, DRAM or PHY measurement.

Supported profile (any other profile is rejected loudly with
``CoherenceFault``):

* one to four write-back L1 requesters with bounded line capacity, request
  slots and MSHRs;
* a shared coherent L2 with hashed slices, bounded request slots/MSHRs/
  pending depth, QoS selection and a finite coherence directory;
* clean/dirty line state, per-line epochs, peer invalidation/write-back,
  explicit line invalidation and flush, dirty eviction write-back and
  stale-epoch fill drop/retry;
* bounded L1->L2 write-back, L2->memory write-back, snoop and event queues,
  with explicit back-pressure accounting and trace pairing;
* the recorded v5 memory-controller/DRAM stage parameters.

The coherence/write-back scenarios are synthetic structural checks and are
clearly labelled as such; the fit/held-out budgets and controller contract
come only from the recorded/checked-in v5 evidence.

Run the validation report::

    python3 thirdparty/aurora-gem5/tests/timing_v5_coh.py \
        [--baseline thirdparty/aurora-gem5/tests/timing_baseline_v5_coh.json]
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_v5  # noqa: E402

MODEL_VERSION = "g8timing-v5-coherence"
DEFAULT_BASELINE = Path(__file__).with_name("timing_baseline_v5_coh.json")

SUPPORTED_PROTOCOLS = ("write-back",)
SUPPORTED_EVICTIONS = ("lru",)
SUPPORTED_OPS = ("read", "write", "atomic", "invalidate", "flush")
SUPPORTED_SCOPES = ("line", "all")

# Deterministic event priority classes (lower numeric value runs first at the
# same cycle; the event sequence number is the final tie-break).
PRIO_BACKEND = 0
PRIO_COHERENCE = 1
PRIO_QUEUE = 2
PRIO_RESPONSE = 3
PRIO_INPUT = 4


class CoherenceFault(RuntimeError):
    """Loud rejection/fault for unsupported configurations or protocol states."""

    def __init__(self, code: str, message: str = "", **context) -> None:
        self.code = str(code)
        self.context = dict(context)
        detail = f": {message}" if message else ""
        ctx = " ".join(f"{k}={v}" for k, v in sorted(context.items()))
        if ctx:
            detail += f" [{ctx}]"
        super().__init__(f"{self.code}{detail}")


@dataclass(frozen=True)
class ScheduledEvent:
    cycle: int
    priority: int
    sequence: int
    name: str
    payload: object
    handle: int
    callback: object = None


class BoundedEventQueue:
    """Deterministic bounded event queue keyed by (cycle, priority, sequence).

    ``push`` never drops work: exceeding the configured capacity raises
    ``CoherenceFault('event_queue_full')``.  The queue exposes occupancy
    metrics and an optional process trace so a driver can pair scheduling
    with execution.
    """

    def __init__(self, capacity: int | None = None,
                 record_trace: bool = False) -> None:
        if capacity is not None:
            if not isinstance(capacity, int) or isinstance(capacity, bool) or \
                    capacity < 1:
                raise CoherenceFault("config.queue_depth",
                                     "event queue capacity must be >= 1",
                                     capacity=capacity)
        self.capacity = capacity
        self.record_trace = record_trace
        self._heap: list[tuple] = []
        self._seq = 0
        self.max_occupancy = 0
        self.push_count = 0
        self.pop_count = 0
        self.overflow_count = 0
        self.trace: list[dict] = []

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def push(self, time: int, priority: int, kind: str, data=None) -> None:
        if not isinstance(time, int) or isinstance(time, bool) or time < 0:
            raise CoherenceFault("event.bad_time", "event cycle must be >= 0",
                                 time=time)
        if self.capacity is not None and len(self._heap) >= self.capacity:
            self.overflow_count += 1
            raise CoherenceFault(
                "event_queue_full", "bounded event queue is full",
                capacity=self.capacity, kind=kind, cycle=time)
        self._seq += 1
        heapq.heappush(self._heap, (int(time), int(priority), self._seq,
                                    str(kind), data))
        self.push_count += 1
        self.max_occupancy = max(self.max_occupancy, len(self._heap))
        if self.record_trace:
            self.trace.append({
                "action": "push", "cycle": int(time),
                "priority": int(priority), "sequence": self._seq,
                "event": str(kind),
            })

    def pop_full(self):
        if not self._heap:
            raise CoherenceFault("event.empty", "pop from empty event queue")
        time, prio, seq, kind, data = heapq.heappop(self._heap)
        self.pop_count += 1
        if self.record_trace:
            self.trace.append({
                "action": "pop", "cycle": time, "priority": prio,
                "sequence": seq, "event": kind,
            })
        return time, prio, seq, kind, data

    def pop(self):
        time, _prio, _seq, kind, data = self.pop_full()
        return time, kind, data

    def peek_key(self):
        if not self._heap:
            return None
        return self._heap[0][:3]


class EventQueueDriver:
    """Small driver/adaptor API for a later gem5 event-queue integration.

    The model-facing contract is intentionally independent of gem5 headers:
    schedule a callback at a cycle/priority, optionally cancel by handle, and
    advance/drain the bounded queue.  A future gem5 ``SimObject`` can adapt
    ``schedule``/``deschedule``/``advance`` onto ``eventq.schedule``,
    ``Event::deschedule`` and ``eventq.process`` without changing the
    model's deterministic ordering or bounded-queue fault behaviour.
    """

    def __init__(self, capacity: int = 1024,
                 record_trace: bool = False) -> None:
        self.queue = BoundedEventQueue(capacity, record_trace=record_trace)
        self.record_trace = record_trace
        self.trace: list[dict] = []
        self.now = 0
        self._next_handle = 1
        self._by_handle: dict[int, ScheduledEvent] = {}
        self._cancelled: set[int] = set()
        self.faults: list[CoherenceFault] = []
        self.dispatched = 0

    def schedule(self, cycle: int, name: str, payload=None, priority: int = 1,
                 callback=None) -> int:
        if not isinstance(cycle, int) or isinstance(cycle, bool) or \
                cycle < self.now:
            raise CoherenceFault(
                "event.bad_time", "cannot schedule in the past",
                cycle=cycle, now=self.now)
        handle = self._next_handle
        self._next_handle += 1
        event = ScheduledEvent(int(cycle), int(priority),
                               self.queue._seq + 1, str(name), payload,
                               handle, callback)
        self.queue.push(event.cycle, event.priority, event.name,
                        (event, None))
        self._by_handle[handle] = event
        if self.record_trace:
            self.trace.append({
                "action": "schedule", "handle": handle, "cycle": event.cycle,
                "priority": event.priority, "event": event.name,
            })
        return handle

    def deschedule(self, handle: int) -> bool:
        event = self._by_handle.pop(handle, None)
        if event is None:
            return False
        self._cancelled.add(handle)
        if self.record_trace:
            self.trace.append({
                "action": "deschedule", "handle": handle,
                "cycle": self.now, "event": event.name,
            })
        return True

    def is_scheduled(self, handle: int) -> bool:
        return handle in self._by_handle

    def when(self, handle: int) -> int | None:
        event = self._by_handle.get(handle)
        return None if event is None else event.cycle

    def pending(self) -> int:
        return len(self._by_handle)

    def _dispatch_one(self, until_cycle: int | None) -> bool:
        while self.queue:
            key = self.queue.peek_key()
            if until_cycle is not None and key is not None and \
                    key[0] > until_cycle:
                return False
            time, prio, seq, name, data = self.queue.pop_full()
            event, _ = data if isinstance(data, tuple) else (None, None)
            if event is not None and event.handle in self._cancelled:
                self._cancelled.discard(event.handle)
                continue
            self.now = max(self.now, time)
            if event is not None:
                self._by_handle.pop(event.handle, None)
            self.dispatched += 1
            if self.record_trace:
                self.trace.append({
                    "action": "dispatch", "cycle": time,
                    "priority": prio, "sequence": seq, "event": name,
                    "handle": None if event is None else event.handle,
                })
            if callback := (event.callback if event is not None else None):
                callback(event)
            return True
        return False

    def advance(self, until_cycle: int | None = None,
                max_events: int | None = None) -> int:
        processed = 0
        while max_events is None or processed < max_events:
            if not self._dispatch_one(until_cycle):
                break
            processed += 1
        return processed

    def drain(self, max_events: int | None = None) -> int:
        return self.advance(None, max_events)


class CoherenceEventDriver:
    """Incremental driver around a ``CoherenceWritebackModel`` session.

    Supports submitting requests, stepping one event at a time, running to
    completion and polling final responses.  This is the pure-Python bridge a
    later gem5 SimObject can call instead of ``model.run``.
    """

    def __init__(self, model: "CoherenceWritebackModel",
                 requests: list[dict] | None = None) -> None:
        self.model = model
        self.session = model.open_session()
        if requests:
            self.submit_all(requests)

    def submit(self, request: dict) -> dict:
        return self.session.load_request(request)

    def submit_all(self, requests: list[dict]) -> None:
        self.session.load_requests(requests)

    def start(self, max_cycles: int | None = None) -> dict:
        self.session.start(max_cycles=max_cycles)
        return self.result()

    def step(self):
        if not self.session.started:
            self.session.start(max_cycles=None)
        return self.session.step()

    def run(self, max_events: int | None = None, max_cycles: int | None = None) -> dict:
        if not self.session.started:
            self.session.start(max_cycles=max_cycles)
        return self.session.run(max_events=max_events)

    def poll_response(self, request_id: int):
        return self.session.finish.get(int(request_id))

    def result(self) -> dict:
        return self.session.result()

    @property
    def pending_events(self) -> int:
        return len(self.session.ev)

    @property
    def now(self) -> int:
        return self.session.now

    @property
    def trace(self) -> list[dict]:
        return self.session.trace


# --------------------------------------------------------------- config


def _require_positive_int(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise CoherenceFault("config.geometry", f"{name} must be a positive int",
                             **{name: value})
    return int(value)


def _require_nonneg_int(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise CoherenceFault("config.geometry", f"{name} must be >= 0",
                             **{name: value})
    return int(value)


def validate_config(config: dict) -> None:
    """Validate the bounded coherence profile; reject unsupported profiles."""
    if not isinstance(config, dict):
        raise CoherenceFault("config.geometry", "config must be a mapping")
    for section in ("l1", "l2", "mem_controller", "dram", "coherence"):
        if section not in config or not isinstance(config[section], dict):
            raise CoherenceFault("config.geometry", f"missing section {section}",
                                 section=section)
    l1 = config["l1"]
    l2 = config["l2"]
    ctl = config["mem_controller"]
    dram = config["dram"]
    coh = config["coherence"]

    if not bool(l1.get("enabled", True)):
        raise CoherenceFault(
            "config.unsupported_combination",
            "coherence model requires an enabled L1",
            l1_enabled=l1.get("enabled"))
    if not bool(l2.get("enabled", True)):
        raise CoherenceFault(
            "config.unsupported_combination",
            "coherence model requires an enabled L2",
            l2_enabled=l2.get("enabled"))

    protocol = coh.get("protocol", "write-back")
    if protocol not in SUPPORTED_PROTOCOLS:
        raise CoherenceFault("config.unsupported_protocol",
                             "only the bounded write-back profile is supported",
                             protocol=protocol)
    eviction = coh.get("eviction", "lru")
    if eviction not in SUPPORTED_EVICTIONS:
        raise CoherenceFault("config.unsupported_eviction",
                             "only LRU line eviction is supported",
                             eviction=eviction)
    requesters = _require_positive_int(coh.get("requesters", 2),
                                       "requesters")
    if requesters > 4:
        raise CoherenceFault("config.geometry",
                             "requesters is bounded to 1..4",
                             requesters=requesters)
    for key in ("l1_lines", "l2_lines", "l1_wb_queue_depth",
                "l2_wb_queue_depth", "snoop_queue_depth",
                "control_queue_depth"):
        _require_positive_int(coh.get(key), key)
    eq = coh.get("event_queue_depth")
    if not isinstance(eq, int) or isinstance(eq, bool) or eq < 1:
        raise CoherenceFault("config.queue_depth",
                             "event_queue_depth must be >= 1",
                             event_queue_depth=eq)
    _require_nonneg_int(coh.get("stale_fill_retries", 2),
                        "stale_fill_retries")

    line_bytes = int(l2.get("line_bytes", l1.get("line_bytes", 64)))
    if line_bytes < 8 or (line_bytes & 7) != 0:
        raise CoherenceFault("config.geometry",
                             "line_bytes must be a positive multiple of 8",
                             line_bytes=line_bytes)
    for name, sec in (("l1", l1), ("l2", l2), ("mem_controller", ctl),
                      ("dram", dram)):
        if name in ("mem_controller", "dram") and \
                not bool(sec.get("enabled", True)):
            continue
        lb = sec.get("line_bytes", line_bytes)
        if int(lb) != line_bytes:
            raise CoherenceFault(
                "config.line_bytes_mismatch",
                "coherence profile requires matching line_bytes",
                section=name, line_bytes=lb, expected=line_bytes)

    ns = l2.get("slices", 1)
    if not isinstance(ns, int) or isinstance(ns, bool) or ns < 1 or \
            (ns & (ns - 1)) != 0:
        raise CoherenceFault("config.geometry",
                             "l2.slices must be a power of two >= 1",
                             slices=ns)
    for key in ("mshrs", "slots", "pipe_depth", "wrapper_ext_ids"):
        _require_positive_int(l2.get(key), f"l2.{key}")
    for key in ("mshrs", "slots"):
        _require_positive_int(l1.get(key), f"l1.{key}")
    for key in ("hit_latency", "miss_issue_cycles", "fill_latency"):
        _require_nonneg_int(l1.get(key), f"l1.{key}")
    if bool(ctl.get("enabled", True)):
        for key in ("queue_depth", "banks", "lines_per_row", "row_hit_cycles",
                    "refresh_interval_cycles", "refresh_cycles",
                    "aging_threshold_cycles", "active_overhead_cycles",
                    "latency_overhead_cycles"):
            _require_positive_int(ctl.get(key), f"mem_controller.{key}")
        _require_nonneg_int(ctl.get("row_miss_extra_cycles"),
                            "mem_controller.row_miss_extra_cycles")
    if bool(dram.get("enabled", True)):
        for key in ("latency", "bandwidth_bytes_per_cycle_channel",
                    "channels", "concurrency"):
            _require_positive_int(dram.get(key), f"dram.{key}")


def coherence_config_from_data(data: dict) -> dict:
    """Build a model config from the checked-in v5 + coherence baseline."""
    obs = data["observations"]
    hc = obs["hierarchy_contract"]
    cc = obs["coherence_contract"]
    p = data["parameters"]["l2_event"]
    geom = p["geometry"]
    tm = p["timing"]
    cfg = {
        "l1": dict(hc["l1"]),
        "l2": dict(hc["l2"]),
        "mem_controller": dict(hc["mem_controller"]),
        "dram": dict(hc["dram"]),
        "coherence": dict(cc),
    }
    cfg["l2"].update({
        "line_bytes": int(geom["line_bytes"]),
        "mshrs": int(geom["l2_mshrs"]),
        "slots": int(geom["l2_req_slots"]),
        "pipe_depth": int(geom["pipe_depth"]),
        "wrapper_ext_ids": int(geom["wrapper_ext_ids"]),
        "lookup_cycles": int(tm["lookup_cycles"]),
        "issue_cycles": int(tm["issue_cycles"]),
        "fill_response_cycles": int(tm["fill_response_cycles"]),
        "hit_response_cycles": int(tm["hit_response_cycles"]),
        "mshr_release_cycles": int(tm["mshr_release_cycles"]),
    })
    validate_config(cfg)
    return cfg


# ------------------------------------------------------ coherence session


class _CoherenceSession:
    def __init__(self, config: dict, record_events: bool = False,
                 max_time: int = 200000) -> None:
        validate_config(config)
        self.cfg = config
        self.record_events = bool(record_events)
        self.max_time = int(max_time)
        self.now = 0
        self.started = False
        self._done = False

        l1_cfg = config["l1"]
        l2_cfg = config["l2"]
        ctl_cfg = config["mem_controller"]
        dram_cfg = config["dram"]
        coh = config["coherence"]
        self.coh = coh
        self.line_bytes = int(coh.get("line_bytes",
                                      l2_cfg.get("line_bytes", 64)))
        if "line_bytes" in l2_cfg:
            self.line_bytes = int(l2_cfg["line_bytes"])
        self.requesters_n = int(coh["requesters"])
        self.l1_lines_max = int(coh["l1_lines"])
        self.l2_lines_max = int(coh["l2_lines"])
        self.l1_wb_depth = int(coh["l1_wb_queue_depth"])
        self.l2_wb_depth = int(coh["l2_wb_queue_depth"])
        self.snoop_depth = int(coh["snoop_queue_depth"])
        self.control_depth = int(coh["control_queue_depth"])
        self.event_depth = int(coh["event_queue_depth"])
        self.max_stale_retries = int(coh["stale_fill_retries"])

        self.l1_mshrs = int(l1_cfg["mshrs"])
        self.l1_slots = int(l1_cfg["slots"])
        self.l1_hit_lat = int(l1_cfg["hit_latency"])
        self.l1_miss_issue = int(l1_cfg["miss_issue_cycles"])
        self.l1_fill_lat = int(l1_cfg["fill_latency"])

        self.nslices = int(l2_cfg["slices"])
        self.l2_mshrs = int(l2_cfg["mshrs"])
        self.l2_slots = int(l2_cfg["slots"])
        self.l2_depth = int(l2_cfg["pipe_depth"])
        self.wrapper_ids = int(l2_cfg["wrapper_ext_ids"])
        self.l2_lookup_d = int(l2_cfg.get("lookup_cycles", 1))
        self.l2_issue_d = int(l2_cfg.get("issue_cycles", 5))
        self.l2_fill_r = int(l2_cfg.get("fill_response_cycles", 1))
        self.l2_hit_r = int(l2_cfg.get("hit_response_cycles", 3))
        self.l2_release = int(l2_cfg.get("mshr_release_cycles", 12))
        self.l2_mem_latency = int(l2_cfg.get("mem_latency", 24))
        self.banked = bool(l2_cfg.get("banked", False))
        self.qos = bool(l2_cfg.get("qos", False))
        self.l2_lines_per_slice = max(1, self.l2_lines_max // self.nslices)

        self.ctl_enabled = bool(ctl_cfg.get("enabled", True))
        self.ctl_queue_depth = int(ctl_cfg["queue_depth"])
        self.ctl_banks = max(1, int(ctl_cfg["banks"]))
        self.ctl_hit_base = int(ctl_cfg["row_hit_cycles"])
        self.ctl_miss_extra = int(ctl_cfg["row_miss_extra_cycles"])
        self.ctl_active_overhead = int(ctl_cfg["active_overhead_cycles"])
        self.ctl_latency_overhead = int(ctl_cfg["latency_overhead_cycles"])
        self.ctl_refresh_interval = int(ctl_cfg["refresh_interval_cycles"])
        self.ctl_refresh_cycles = int(ctl_cfg["refresh_cycles"])

        self.dram_enabled = bool(dram_cfg.get("enabled", True))
        self.dram_latency = int(dram_cfg["latency"])
        self.dram_bw = max(1, int(
            dram_cfg["bandwidth_bytes_per_cycle_channel"]))
        self.dram_channels = max(1, int(dram_cfg["channels"]))
        self.dram_conc = max(1, int(dram_cfg["concurrency"]))
        self.dram_line_bytes = int(dram_cfg.get("line_bytes", self.line_bytes))
        self.dram_line_cycles = max(1, int(math.ceil(
            self.dram_line_bytes / float(self.dram_bw * self.dram_channels))))

        self.ev = BoundedEventQueue(self.event_depth)
        self.trace: list[dict] = []
        self.metrics = {
            "accept": 0, "responses": 0,
            "l1_hits": 0, "l1_misses": 0, "l1_mshr_alloc": 0,
            "l1_mshr_merge": 0, "l1_mshr_full": 0, "l1_upgrades": 0,
            "l1_evictions": 0, "l1_writebacks": 0,
            "l1_peak_outstanding": 0, "l1_stale_fill_dropped": 0,
            "l1_writeback_bytes": 0,
            "l2_accept": 0, "l2_hits": 0, "l2_misses": 0,
            "l2_mshr_alloc": 0, "l2_mshr_merge": 0, "l2_mshr_full": 0,
            "l2_mem_issue": 0, "l2_peak_outstanding": 0,
            "l2_max_slice_pending": 0, "l2_mem_wb_issue": 0,
            "l2_mem_wb_complete": 0, "l2_mem_wb_bytes": 0,
            "l2_evictions": 0, "l2_fill_complete": 0,
            "stale_fill_dropped": 0, "stale_fill_retries": 0,
            "snoop_enqueued": 0, "snoop_started": 0, "snoop_acked": 0,
            "snoop_backpressure": 0, "l1_wb_backpressure": 0,
            "l2_wb_backpressure": 0, "l2_ctrl_backpressure": 0,
            "l2_slot_backpressure": 0, "l2_mshr_backpressure": 0,
            "l2_line_busy": 0, "input_backpressure": 0,
            "control_backpressure": 0,
            "invalidations": 0, "invalidation_acks": 0,
            "flushes": 0, "flush_acks": 0,
            "l1_wb_enqueued": 0, "l1_wb_completed": 0,
            "l2_wb_enqueued": 0, "l2_wb_completed": 0,
            "l1_wb_peak": 0, "l2_wb_peak": 0, "snoop_peak": 0,
            "event_queue_peak": 0,
            "qos_grants": 0, "qos_row_hits": 0, "qos_row_misses": 0,
            "qos_read_picks": 0, "qos_write_picks": 0,
            "qos_atomic_picks": 0, "qos_age_picks": 0,
            "bank_parallel_cycles": 0, "bank_conflict_cycles": 0,
            "ctrl_requests": 0, "ctrl_grants": 0, "ctrl_responses": 0,
            "ctrl_active_cycles": 0, "ctrl_row_hits": 0,
            "ctrl_row_misses": 0, "ctrl_max_queue": 0,
            "ctrl_refreshes": 0, "ctrl_refresh_active_cycles": 0,
            "ctrl_refresh_deferred": 0, "ctrl_bank_conflicts": 0,
            "dram_requests": 0, "dram_responses": 0,
            "dram_peak_inflight": 0, "dram_busy_cycles": 0,
        }

        # request bookkeeping
        self.top_reqs: dict[int, dict] = {}
        self.top_input: deque = deque()
        self.finish: dict[int, int] = {}
        self._input_next = 1
        self._input_sched = False
        self._next_top_id = 1
        self._next_l2_id = 1_000_000
        self._next_l1_wb_id = 2_000_000
        self._next_l2_wb_id = 2_500_000
        self._next_snoop_id = 3_000_000

        # L1 caches
        class L1:
            pass
        self.l1s = []
        for r in range(self.requesters_n):
            l1 = L1()
            l1.idx = r
            l1.lines: dict[int, dict] = {}
            l1.slots: dict[int, dict] = {}
            l1.mshrs: dict[int, dict] = {}
            l1.resp_ready: list[dict] = []
            l1.next_slot_id = 0
            l1.next_resp = 1
            l1.resp_sched = False
            self.l1s.append(l1)

        # L2 slices
        class Sl:
            pass
        self.slices = []
        for i in range(self.nslices):
            sl = Sl()
            sl.idx = i
            sl.slots: dict[int, dict] = {}
            sl.mshrs: dict[int, dict] = {}
            sl.memq: deque = deque()
            sl.pending: list[dict] = []
            sl.resp_ready: list[tuple] = []
            sl.next_slot_id = 0
            sl.bank_free = [0, 0]
            sl.bank_last_cycle = [-1, -1]
            sl.bank_last_kind = [None, None]
            self.slices.append(sl)
        self._sets_per_slice = max(1, 64 // self.nslices)

        # Coherence directory state
        self.dir_lines: dict[int, dict] = {}
        self.line_epochs: dict[int, int] = {}
        self.line_versions: dict[int, int] = {}
        self.line_locks: dict[int, int] = {}  # line -> control request id
        self.global_control_active = 0

        # L2 queues / request state
        self.l2_input: deque = deque()
        self.l2_pending_global: list[dict] = []
        self._l2_input_next = 1
        self._l2_issue_next = 1
        self._l2_resp_next = 1
        self._rr_slice = 0
        self._qos_open_row = None
        self.flags = {
            "l2_input": False, "l2_issue": False, "l2_resp": False,
            "l2_wb": False, "l1_wb": False, "snoop": False,
        }

        # Bounded writeback / snoop / control queues
        self.l1_wb_queue: deque = deque()
        self.l1_wb_busy = False
        self.l2_wb_queue: deque = deque()
        self.l2_wb_inflight: list[dict] = []
        self.l2_wb_issue_scheduled = False
        self.snoop_queue: deque = deque()
        self.snoop_active = None
        self.control_active = 0
        self.active_controls: dict[int, dict] = {}

        # Memory controller / DRAM
        self.ctrl_queue: deque = deque()
        self.ctrl_state = {
            "active": None, "refresh_until": 0, "refresh_due": False,
            "next_refresh": (self.ctl_refresh_interval
                             if (self.ctl_enabled and
                                 self.ctl_refresh_interval > 0) else None),
            "open_rows": [None] * self.ctl_banks,
        }
        self.dram_wait: deque = deque()
        self.dram_active: list[dict] = []

        if self.ctl_enabled and self.ctl_refresh_interval > 0:
            self.ev.push(self.ctl_refresh_interval, PRIO_BACKEND,
                         "ctrl_refresh_tick", None)

    # ------------------------------------------------------------ helpers

    def _log(self, t: int, level: str, kind: str, rid: int, **kw) -> None:
        if self.record_events:
            d = {"cycle": int(t), "level": level, "event": kind,
                 "id": int(rid)}
            d.update(kw)
            self.trace.append(d)

    def _sidx(self, line: int) -> int:
        ln = line // self.line_bytes
        return (ln & (self.nslices - 1)) if self.nslices > 1 else 0

    def _set_of(self, line: int) -> int:
        ln = line // self.line_bytes
        logn = max(0, self.nslices.bit_length() - 1)
        return (ln >> logn) & (self._sets_per_slice - 1)

    def _bank_of(self, line: int) -> int:
        return (self._set_of(line) & 1) if self.banked else 0

    def _epoch(self, line: int) -> int:
        return self.line_epochs.get(line, 0)

    def _bump_epoch(self, line: int) -> int:
        self.line_epochs[line] = self._epoch(line) + 1
        return self.line_epochs[line]

    def _version(self, line: int) -> int:
        return self.line_versions.get(line, 0)

    def _peak(self, key: str, value: int) -> None:
        if value > self.metrics[key]:
            self.metrics[key] = value

    # ----------------------------------------------------------- requests

    def load_request(self, request: dict) -> dict:
        if not isinstance(request, dict):
            raise CoherenceFault("request.malformed",
                                 "request must be a mapping")
        if "id" not in request:
            raise CoherenceFault("request.missing_id", "request lacks id")
        try:
            rid = int(request["id"])
        except Exception as exc:  # noqa: BLE001
            raise CoherenceFault("request.bad_id", "request id must be int",
                                 id=request.get("id")) from exc
        if rid in self.top_reqs:
            raise CoherenceFault("request.duplicate_id", "duplicate request id",
                                 id=rid)
        op = request.get("op", "read")
        if op not in SUPPORTED_OPS:
            raise CoherenceFault("request.unsupported_op",
                                 "unsupported coherence operation", op=op,
                                 id=rid)
        scope = request.get("scope")
        if scope is not None and scope not in SUPPORTED_SCOPES:
            raise CoherenceFault("request.unsupported_scope",
                                 "unsupported coherence scope", scope=scope,
                                 id=rid)
        if scope == "all" and op == "invalidate":
            raise CoherenceFault(
                "request.unsupported_scope",
                "bounded profile supports line invalidation; flush supports all",
                op=op, scope=scope, id=rid)
        rr = dict(request)
        rr["id"] = rid
        rr["op"] = op
        arrival = rr.get("arrival", 0)
        if not isinstance(arrival, int) or isinstance(arrival, bool) or \
                arrival < 0:
            raise CoherenceFault("request.bad_arrival",
                                 "arrival must be a non-negative int",
                                 id=rid, arrival=arrival)
        rr["arrival"] = int(arrival)
        if op in ("read", "write", "atomic"):
            if "addr" not in request:
                raise CoherenceFault("request.missing_addr",
                                     "read/write/atomic requires addr",
                                     id=rid)
            try:
                addr = int(request["addr"])
            except Exception as exc:  # noqa: BLE001
                raise CoherenceFault("request.bad_address",
                                     "addr must be int", id=rid) from exc
            if addr < 0:
                raise CoherenceFault("request.bad_address",
                                     "addr must be >= 0", id=rid, addr=addr)
            requester = request.get("requester", 0)
            if not isinstance(requester, int) or isinstance(requester, bool) \
                    or not (0 <= requester < self.requesters_n):
                raise CoherenceFault("request.bad_requester",
                                     "requester out of range",
                                     id=rid, requester=requester,
                                     requesters=self.requesters_n)
            rr["requester"] = int(requester)
            rr["addr"] = addr
            rr["line"] = (addr // self.line_bytes) * self.line_bytes
            rr["scope"] = "line"
        elif op == "invalidate":
            if scope not in (None, "line"):
                raise CoherenceFault("request.unsupported_scope",
                                     "line invalidation only", scope=scope,
                                     id=rid)
            if "addr" not in request:
                raise CoherenceFault("request.missing_addr",
                                     "invalidate requires addr", id=rid)
            try:
                addr = int(request["addr"])
            except Exception as exc:  # noqa: BLE001
                raise CoherenceFault("request.bad_address",
                                     "addr must be int", id=rid) from exc
            if addr < 0:
                raise CoherenceFault("request.bad_address",
                                     "addr must be >= 0", id=rid, addr=addr)
            rr["requester"] = request.get("requester", 0)
            rr["addr"] = addr
            rr["line"] = (addr // self.line_bytes) * self.line_bytes
            rr["scope"] = "line"
        else:  # flush
            has_addr = "addr" in request and request["addr"] is not None
            if scope is None:
                scope = "line" if has_addr else "all"
            if scope == "line" and not has_addr:
                raise CoherenceFault("request.missing_addr",
                                     "line flush requires addr", id=rid)
            rr["scope"] = scope
            rr["requester"] = request.get("requester", 0)
            if has_addr:
                try:
                    addr = int(request["addr"])
                except Exception as exc:  # noqa: BLE001
                    raise CoherenceFault("request.bad_address",
                                         "addr must be int", id=rid) from exc
                if addr < 0:
                    raise CoherenceFault("request.bad_address",
                                         "addr must be >= 0",
                                         id=rid, addr=addr)
                rr["addr"] = addr
                rr["line"] = (addr // self.line_bytes) * self.line_bytes
            else:
                rr["addr"] = 0
                rr["line"] = None
        rr["state"] = "new"
        self.top_reqs[rid] = rr
        self.top_input.append(rr)
        self.metrics["accept"] += 0  # counted when accepted into L1/control
        return rr

    def load_requests(self, requests: list[dict]) -> None:
        for req in requests:
            self.load_request(req)

    def start(self, max_cycles: int | None = None) -> None:
        if max_cycles is not None:
            self.max_time = int(max_cycles)
        if self.started:
            return
        self.started = True
        if not self.top_input:
            self._done = True
            return
        self.top_input = deque(sorted(self.top_input,
                                      key=lambda r: (r["arrival"], r["id"])))
        first = self.top_input[0]["arrival"]
        self._input_next = max(1, first if first > 0 else 1)
        self._schedule_input(self._input_next)

    def _schedule_input(self, t: int) -> None:
        if self._input_sched or not self.top_input:
            return
        self._input_sched = True
        self.ev.push(max(int(t), self._input_next), PRIO_INPUT,
                     "input_try", None)

    # ------------------------------------------------------- event loop

    def step(self):
        """Process one event; return True if an event was processed."""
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
        return True

    def run(self, max_events: int | None = None) -> dict:
        processed = 0
        while self.ev and len(self.finish) < len(self.top_reqs):
            if max_events is not None and processed >= max_events:
                break
            self.step()
            processed += 1
        if not self.ev or len(self.finish) == len(self.top_reqs):
            self._done = True
        return self.result()

    def result(self) -> dict:
        cycles = max(self.finish.values()) if self.finish else None
        return {
            "cycles": cycles,
            "finish": dict(self.finish),
            "responses": len(self.finish),
            "metrics": dict(self.metrics),
            "trace": self.trace if self.record_events else [],
            "final_dir": {
                hex(line): {
                    "state": meta.get("state"),
                    "epoch": int(meta.get("epoch", 0)),
                    "version": int(meta.get("version", 0)),
                    "dirty": bool(meta.get("dirty", False)),
                    "owner": meta.get("owner"),
                    "sharers": sorted(meta.get("sharers", ())),
                }
                for line, meta in sorted(self.dir_lines.items())
            },
            "final_l1": [
                {
                    hex(line): {
                        "state": entry["state"],
                        "epoch": int(entry["epoch"]),
                        "version": int(entry["version"]),
                    }
                    for line, entry in sorted(l1.lines.items())
                }
                for l1 in self.l1s
            ],
        }

    # ------------------------------------------------------ input / L1

    def _ev_input_try(self, t: int, _data) -> None:
        self._input_sched = False
        if not self.top_input:
            return
        if t < self._input_next:
            self._schedule_input(self._input_next)
            return
        r = self.top_input[0]
        if r["arrival"] > t:
            self._schedule_input(r["arrival"])
            return
        if r["op"] in ("invalidate", "flush"):
            if self.control_active >= self.control_depth:
                self.metrics["control_backpressure"] += 1
                self._schedule_input(t + 1)
                return
            self.top_input.popleft()
            self._accept_control(t, r)
            self._input_next = t + 1
            if self.top_input:
                self._schedule_input(t + 1)
            return
        l1 = self.l1s[r["requester"]]
        if len(l1.slots) >= self.l1_slots:
            self.metrics["input_backpressure"] += 1
            self._log(t, "l1", "backpressure", r["id"], reason="slots",
                      requester=l1.idx)
            # A response will reschedule input; also retry at +1 for safety.
            self._schedule_input(t + 1)
            return
        # Same-line serialization per requester keeps coherence ordering
        # simple and deterministic.
        for sr in l1.slots.values():
            if sr["line"] == r["line"]:
                self._schedule_input(t + 1)
                return
        self.top_input.popleft()
        sid = l1.next_slot_id
        l1.next_slot_id += 1
        r["slot_id"] = sid
        r["state"] = "l1_lookup"
        l1.slots[sid] = r
        self._peak("l1_peak_outstanding", len(l1.slots))
        self.metrics["accept"] += 1
        self._log(t, "top", "accept", r["id"], op=r["op"],
                  requester=r["requester"], addr=hex(r["addr"]))
        self._log(t, "l1", "accept", r["id"], requester=l1.idx,
                  addr=hex(r["addr"]))
        self._input_next = t + 1
        self.ev.push(t + 1, PRIO_QUEUE, "l1_lookup",
                     (l1, r))
        if self.top_input:
            self._schedule_input(t + 1)

    def _accept_control(self, t: int, r: dict) -> None:
        self.control_active += 1
        r["state"] = "control"
        self.active_controls[r["id"]] = r
        self.metrics["accept"] += 1
        self._log(t, "top", "accept", r["id"], op=r["op"],
                  scope=r["scope"],
                  line=None if r["line"] is None else hex(r["line"]))
        r["_pending_l1"] = []
        r["_pending_l2"] = []
        r["_pending_wbs"] = 0
        r["_started"] = False
        self._control_start(t, r)

    def _ev_l1_lookup(self, t: int, data) -> None:
        l1, r = data
        if r["state"] != "l1_lookup":
            return
        line = r["line"]
        if r["op"] == "read" and line in l1.lines:
            self.metrics["l1_hits"] += 1
            r["state"] = "l1_hit"
            self._log(t, "l1", "lookup_hit", r["id"], requester=l1.idx,
                      addr=hex(line))
            self.ev.push(t + self.l1_hit_lat, PRIO_RESPONSE,
                         "l1_resp_ready", (l1, r))
            return

        # A write/atomic always goes to L2 for ownership/invalidation even
        # on a local line hit.
        hit = line in l1.lines
        if line in l1.mshrs:
            # Same-line serialization normally prevents this; merge reads.
            m = l1.mshrs[line]
            if r["op"] == "read" and m.get("op") == "read":
                m["parents"].append(r["id"])
                r["state"] = "l1_waiting_fill"
                self.metrics["l1_mshr_merge"] += 1
                self._log(t, "l1", "mshr_merge", r["id"], requester=l1.idx,
                          line=hex(line))
                return
            self.ev.push(t + 1, PRIO_QUEUE, "l1_lookup", (l1, r))
            return

        if not hit:
            self.metrics["l1_misses"] += 1
            # Reserve capacity before issuing the miss so install cannot fail.
            if len(l1.lines) + len(l1.mshrs) >= self.l1_lines_max:
                if not self._l1_evict_one(l1, t):
                    self.ev.push(t + 1, PRIO_QUEUE, "l1_lookup", (l1, r))
                    return
        else:
            self.metrics["l1_hits"] += 1
            self.metrics["l1_upgrades"] += 1

        if len(l1.mshrs) >= self.l1_mshrs:
            self.metrics["l1_mshr_full"] += 1
            self._log(t, "l1", "mshr_full", r["id"], requester=l1.idx)
            self.ev.push(t + 1, PRIO_QUEUE, "l1_lookup", (l1, r))
            return
        l1.mshrs[line] = {
            "line": line, "op": r["op"], "parents": [r["id"]],
            "hit": hit, "issued": False,
        }
        self.metrics["l1_mshr_alloc"] += 1
        r["state"] = "l1_waiting_fill"
        self._log(t, "l1", "mshr_alloc", r["id"], requester=l1.idx,
                  line=hex(line), op=r["op"], hit=hit)
        if not hit:
            self._log(t, "l1", "lookup_miss", r["id"], requester=l1.idx,
                      addr=hex(line))
        self.ev.push(t + self.l1_miss_issue, PRIO_COHERENCE,
                     "l1_l2_issue", (l1, r["id"], line))

    def _l1_evict_one(self, l1, t: int) -> bool:
        if not l1.lines:
            return True
        victim_line, victim = min(
            l1.lines.items(),
            key=lambda kv: (kv[1]["last_use"], kv[0]))
        if victim["state"] == "dirty":
            if self._l1_wb_usage() >= self.l1_wb_depth:
                self.metrics["l1_wb_backpressure"] += 1
                self._log(t, "l1", "backpressure", 0, requester=l1.idx,
                          reason="writeback_queue")
                return False
            del l1.lines[victim_line]
            self._log(t, "l1", "evict", 0, requester=l1.idx,
                      line=hex(victim_line), dirty=True,
                      version=victim["version"])
            self._enqueue_l1_wb(t, l1.idx, victim_line, victim["version"],
                                reason="evict")
        else:
            del l1.lines[victim_line]
            self._log(t, "l1", "evict", 0, requester=l1.idx,
                      line=hex(victim_line), dirty=False,
                      version=victim["version"])
            meta = self.dir_lines.get(victim_line)
            if meta is not None:
                meta.get("sharers", set()).discard(l1.idx)
                if meta.get("owner") == l1.idx:
                    meta["owner"] = None
        self.metrics["l1_evictions"] += 1
        return True

    def _ev_l1_l2_issue(self, t: int, data) -> None:
        l1, parent_id, line = data
        m = l1.mshrs.get(line)
        if m is None or m.get("issued"):
            return
        parent = self.top_reqs[parent_id]
        if parent["state"] == "done":
            l1.mshrs.pop(line, None)
            return
        m["issued"] = True
        lid = self._next_l2_id
        self._next_l2_id += 1
        child = {
            "id": lid, "parent": parent_id, "requester": l1.idx,
            "addr": parent["addr"], "line": line, "op": parent["op"],
            "arrival": t, "state": "new", "slot_id": None,
            "mshr_line": line,
        }
        self._log(t, "l1", "l2_issue", parent_id, requester=l1.idx,
                  l2_id=lid, line=hex(line), op=parent["op"])
        self.l2_input.append(child)
        self._schedule_l2_input(t)

    def _ev_l1_resp_ready(self, t: int, data) -> None:
        l1, r = data
        l1.resp_ready.append(r)
        self._log(t, "l1", "response_ready", r["id"], requester=l1.idx)
        self._schedule_l1_resp(l1, t)

    def _schedule_l1_resp(self, l1, t: int) -> None:
        if l1.resp_sched or not l1.resp_ready:
            return
        l1.resp_sched = True
        self.ev.push(max(t, l1.next_resp), PRIO_RESPONSE, "l1_resp_try",
                     (l1,))

    def _ev_l1_resp_try(self, t: int, data) -> None:
        l1, = data
        l1.resp_sched = False
        if not l1.resp_ready:
            return
        if t < l1.next_resp:
            self._schedule_l1_resp(l1, l1.next_resp)
            return
        ready = sorted(l1.resp_ready, key=lambda r: r["id"])
        r = ready[0]
        l1.resp_ready.remove(r)
        sid = r.get("slot_id")
        if sid in l1.slots:
            del l1.slots[sid]
        r["state"] = "done"
        self.finish[r["id"]] = t
        self.metrics["responses"] += 1
        self._log(t, "l1", "response", r["id"], requester=l1.idx,
                  op=r["op"])
        self._log(t, "top", "response", r["id"], op=r["op"],
                  requester=r["requester"])
        l1.next_resp = t + 1
        if l1.resp_ready:
            self._schedule_l1_resp(l1, t + 1)
        if self.top_input:
            self._schedule_input(t + 1)

    # -------------------------------------------------------- L1 writeback

    def _l1_wb_usage(self) -> int:
        return len(self.l1_wb_queue) + (1 if self.l1_wb_busy else 0)

    def _enqueue_l1_wb(self, t: int, requester: int, line: int, version: int,
                       reason: str, callback=None) -> bool:
        if self._l1_wb_usage() >= self.l1_wb_depth:
            self.metrics["l1_wb_backpressure"] += 1
            return False
        wid = self._next_l1_wb_id
        self._next_l1_wb_id += 1
        item = {
            "id": wid, "requester": requester, "line": line,
            "version": version, "epoch": self._epoch(line), "reason": reason,
            "callback": callback,
        }
        self.l1_wb_queue.append(item)
        self.metrics["l1_wb_enqueued"] += 1
        self._peak("l1_wb_peak", self._l1_wb_usage())
        self._log(t, "wb", "l1_wb_enqueue", wid, requester=requester,
                  line=hex(line), version=version, reason=reason,
                  depth=self._l1_wb_usage())
        self._schedule_l1_wb(t)
        return True

    def _schedule_l1_wb(self, t: int) -> None:
        if self.flags["l1_wb"] or not self.l1_wb_queue or self.l1_wb_busy:
            return
        self.flags["l1_wb"] = True
        self.ev.push(t, PRIO_QUEUE, "l1_wb_try", None)

    def _ev_l1_wb_try(self, t: int, _data) -> None:
        self.flags["l1_wb"] = False
        if self.l1_wb_busy or not self.l1_wb_queue:
            return
        item = self.l1_wb_queue.popleft()
        self.l1_wb_busy = True
        self._log(t, "wb", "l1_wb_grant", item["id"],
                  requester=item["requester"], line=hex(item["line"]),
                  reason=item["reason"])
        self.ev.push(t + 1, PRIO_QUEUE, "l1_wb_complete", item)

    def _ev_l1_wb_complete(self, t: int, item: dict) -> None:
        self.l1_wb_busy = False
        line = item["line"]
        req = item["requester"]
        meta = self.dir_lines.get(line)
        if meta is None:
            meta = {
                "state": "valid", "epoch": self._epoch(line),
                "version": self._version(line), "dirty": False,
                "owner": None, "sharers": set(), "last_use": t,
                "slice": self._sidx(line),
            }
            self.dir_lines[line] = meta
        meta["dirty"] = True
        if meta.get("owner") == req:
            meta["owner"] = None
        if item["reason"] == "flush":
            meta.setdefault("sharers", set()).add(req)
        else:
            meta.get("sharers", set()).discard(req)
        if not meta.get("state"):
            meta["state"] = "valid"
        if meta.get("version", 0) < item["version"]:
            meta["version"] = item["version"]
        meta["last_use"] = t
        self.metrics["l1_writebacks"] += 1
        self.metrics["l1_writeback_bytes"] += self.line_bytes
        self.metrics["l1_wb_completed"] += 1
        self._log(t, "wb", "l1_wb_complete", item["id"], requester=req,
                  line=hex(line), version=item["version"],
                  reason=item["reason"])
        cb = item.get("callback")
        if cb is not None:
            cb(t, item)
        self._schedule_l1_wb(t + 1)
        self._continue_controls(t)

    # ------------------------------------------------------------- L2

    def _schedule_l2_input(self, t: int) -> None:
        if self.flags["l2_input"] or not self.l2_input:
            return
        self.flags["l2_input"] = True
        self.ev.push(max(t, self._l2_input_next), PRIO_INPUT,
                     "l2_input_try", None)

    def _ev_l2_input_try(self, t: int, _data) -> None:
        self.flags["l2_input"] = False
        if not self.l2_input:
            return
        if t < self._l2_input_next:
            self._schedule_l2_input(self._l2_input_next)
            return
        r = self.l2_input[0]
        if r["arrival"] > t:
            self._schedule_l2_input(r["arrival"])
            return
        sl = self.slices[self._sidx(r["line"])]
        if len(sl.slots) >= self.l2_slots:
            self.metrics["l2_slot_backpressure"] += 1
            self._log(t, "l2", "backpressure", r["id"], reason="slots",
                      slice=sl.idx)
            self._schedule_l2_input(t + 1)
            return
        self.l2_input.popleft()
        sid = sl.next_slot_id
        sl.next_slot_id += 1
        r["slot_id"] = sid
        r["state"] = "l2_lookup"
        sl.slots[sid] = r
        self.metrics["l2_accept"] += 1
        self._log(t, "l2", "accept", r["id"], slice=sl.idx,
                  parent=r["parent"], requester=r["requester"],
                  line=hex(r["line"]), op=r["op"])
        self._l2_input_next = t + 1
        self.ev.push(t + self.l2_lookup_d, PRIO_RESPONSE, "l2_lookup",
                     (sl, r))
        if self.l2_input:
            self._schedule_l2_input(t + 1)

    def _ev_l2_lookup(self, t: int, data) -> None:
        sl, r = data
        if r["state"] != "l2_lookup":
            return
        line = r["line"]
        if line in self.line_locks:
            self.metrics["l2_line_busy"] += 1
            self.ev.push(t + 1, PRIO_RESPONSE, "l2_lookup", (sl, r))
            return
        meta = self.dir_lines.get(line)
        if meta is not None and meta.get("evicting"):
            self.metrics["l2_line_busy"] += 1
            self.ev.push(t + 1, PRIO_RESPONSE, "l2_lookup", (sl, r))
            return
        op = r["op"]
        if op == "read":
            if meta is None or meta.get("state") != "valid":
                # An in-flight MSHR may outlive directory invalidation (the
                # stale-fill retry re-installs the line).  Never allocate a
                # second MSHR for the same line: merge read waiters or wait
                # for the existing fill to complete before retrying.
                m = sl.mshrs.get(line)
                if m is not None and m.get("kind") == "read":
                    m["waiters"].append(r)
                    r["state"] = "l2_waiting_fill"
                    self.metrics["l2_mshr_merge"] += 1
                    self._log(t, "l2", "mshr_merge", r["id"],
                              slice=sl.idx, parent=r["parent"],
                              mshr=hex(line))
                    return
                if m is not None:
                    # do not merge with a write fill; retry later
                    self.ev.push(t + 1, PRIO_RESPONSE, "l2_lookup",
                                 (sl, r))
                    return
                self._l2_start_fill(t, sl, r)
                return
            owner = meta.get("owner")
            if owner is not None and owner != r["requester"]:
                cb = (lambda now, item, _sl=sl, _r=r:
                      self._l2_read_after_snoop(now, _sl, _r))
                ok = self._try_enqueue_snoop(
                    t, line, {owner}, "read", cb)
                if not ok:
                    self.metrics["snoop_backpressure"] += 1
                    self.ev.push(t + 1, PRIO_RESPONSE, "l2_lookup", (sl, r))
                return
            self._l2_read_finish(t, sl, r, meta)
        elif op in ("write", "atomic"):
            if meta is None or meta.get("state") != "valid":
                if sl.mshrs.get(line) is not None:
                    # An invalidation can remove the directory entry while a
                    # fill MSHR is still live/retrying; wait for that fill
                    # instead of overwriting the MSHR and losing waiters.
                    self.metrics["l2_mshr_backpressure"] += 1
                    self.ev.push(t + 1, PRIO_RESPONSE, "l2_lookup", (sl, r))
                    return
                self._l2_start_fill(t, sl, r)
                return
            self._l2_write_begin(t, sl, r, meta)
        else:
            raise CoherenceFault("model.unsupported_op",
                                 "unexpected L2 operation", op=op, id=r["id"])

    def _l2_start_fill(self, t: int, sl, r: dict) -> None:
        line = r["line"]
        if len(sl.mshrs) >= self.l2_mshrs:
            self.metrics["l2_mshr_full"] += 1
            self.metrics["l2_mshr_backpressure"] += 1
            self._log(t, "l2", "mshr_full", r["id"], slice=sl.idx,
                      parent=r["parent"], line=hex(line))
            self.ev.push(t + 1, PRIO_RESPONSE, "l2_lookup", (sl, r))
            return
        if r["op"] == "read":
            self.metrics["l2_misses"] += 1
        else:
            self.metrics["l2_misses"] += 1
        epoch = self._epoch(line)
        if line not in self.dir_lines:
            self.dir_lines[line] = {
                "state": "filling", "epoch": epoch,
                "version": self._version(line), "dirty": False,
                "owner": None, "sharers": set(), "last_use": t,
                "slice": sl.idx, "evicting": False,
            }
        else:
            self.dir_lines[line].update({
                "state": "filling", "epoch": epoch,
                "version": self._version(line), "dirty": False,
                "owner": None, "sharers": set(), "last_use": t,
                "evicting": False,
            })
        m = {
            "line": line, "slice": sl, "kind": "read" if r["op"] == "read"
            else "write",
            "waiters": [r], "attempt": 0, "epoch": epoch,
            "enqueued": False, "token": self._next_l2_id,
        }
        self._next_l2_id += 1
        sl.mshrs[line] = m
        r["state"] = "l2_waiting_fill"
        self.metrics["l2_mshr_alloc"] += 1
        self._log(t, "l2", "mshr_alloc", r["id"], slice=sl.idx,
                  parent=r["parent"], mshr=hex(line), op=r["op"],
                  epoch=epoch)
        self.ev.push(t + self.l2_issue_d, PRIO_COHERENCE,
                     "l2_fill_enqueue", (sl, line))

    def _ev_l2_fill_enqueue(self, t: int, data) -> None:
        sl, line = data
        m = sl.mshrs.get(line)
        if m is None:
            return
        m["enqueued"] = True
        txn = {
            "kind": "fill", "id": self._next_l2_id,
            "line": line, "addr": (m["waiters"][0]["addr"] //
                                   self.line_bytes) * self.line_bytes,
            "op": "read", "slice": sl, "mshr": m, "epoch": m["epoch"],
            "token": m["token"], "attempt": m["attempt"], "enqueued": t,
        }
        self._next_l2_id += 1
        sl.memq.append(txn)
        self._log(t, "l2", "fill_enqueue", txn["id"], slice=sl.idx,
                  line=hex(line), epoch=m["epoch"], attempt=m["attempt"])
        self._schedule_l2_issue(t)

    def _schedule_l2_issue(self, t: int) -> None:
        if self.flags["l2_issue"] or not any(sl.memq for sl in self.slices):
            return
        self.flags["l2_issue"] = True
        self.ev.push(max(t, self._l2_issue_next), PRIO_COHERENCE,
                     "l2_issue_try", None)

    def _l2_can_issue_ctrl(self) -> bool:
        return (not self.ctl_enabled) or \
            (len(self.ctrl_queue) < self.ctl_queue_depth)

    def _ev_l2_issue_try(self, t: int, _data) -> None:
        self.flags["l2_issue"] = False
        if t < self._l2_issue_next:
            self._schedule_l2_issue(self._l2_issue_next)
            return
        if len(self.l2_pending_global) >= self.wrapper_ids:
            return
        if not self._l2_can_issue_ctrl():
            self.metrics["l2_ctrl_backpressure"] += 1
            self._log(t, "l2", "backpressure", 0, reason="ctrl_queue")
            self.flags["l2_issue"] = True
            self.ev.push(t + 1, PRIO_COHERENCE, "l2_issue_try", None)
            return
        cands = []
        for sl in self.slices:
            if not sl.memq:
                continue
            txn = sl.memq[0]
            if len(sl.pending) >= self.l2_depth:
                continue
            conflict = False
            for p in sl.pending:
                if p["line"] == txn["line"] or txn["op"] == "atomic" or \
                        p.get("op") == "atomic":
                    conflict = True
                    break
            if conflict:
                continue
            cands.append((sl, txn))
        if not cands:
            return
        if self.qos:
            qc = [{"addr": txn["addr"], "op": txn["op"],
                   "age": min(255, max(0, t - txn.get("enqueued", t))),
                   "slice": sl.idx, "_sl": sl, "_txn": txn}
                  for sl, txn in cands]
            pick = timing_v5.qos_select(qc, self._qos_open_row,
                                        self._rr_slice, self.nslices)
            sl = pick["_sl"]
            txn = pick["_txn"]
            self.metrics["qos_grants"] += 1
            row = txn["addr"] >> 10
            if self._qos_open_row is not None and row == self._qos_open_row:
                self.metrics["qos_row_hits"] += 1
            else:
                self.metrics["qos_row_misses"] += 1
            if txn["op"] == "write":
                self.metrics["qos_write_picks"] += 1
            else:
                self.metrics["qos_read_picks"] += 1
            if int(pick["age"]) > 0 and any(
                    int(c["age"]) < int(pick["age"])
                    for c in qc if c is not pick):
                self.metrics["qos_age_picks"] += 1
        else:
            sl, txn = min(cands,
                          key=lambda st: ((st[0].idx - self._rr_slice) %
                                          self.nslices, st[1]["id"]))
        if not self._l2_can_issue_ctrl():
            self.metrics["l2_ctrl_backpressure"] += 1
            self.flags["l2_issue"] = True
            self.ev.push(t + 1, PRIO_COHERENCE, "l2_issue_try", None)
            return
        sl.memq.popleft()
        self._qos_open_row = txn["addr"] >> 10
        txn["enqueued"] = t
        sl.pending.append(txn)
        self.l2_pending_global.append(txn)
        self.metrics["l2_mem_issue"] += 1
        self._peak("l2_peak_outstanding", len(self.l2_pending_global))
        self._peak("l2_max_slice_pending", len(sl.pending))
        self._log(t, "l2", "mem_issue", txn["id"], slice=sl.idx,
                  parent=txn["mshr"]["waiters"][0]["parent"],
                  line=hex(txn["line"]), epoch=txn["epoch"],
                  outstanding=len(self.l2_pending_global))
        self._rr_slice = (sl.idx + 1) % self.nslices
        self._l2_issue_next = t + 1
        self._l2_submit_backend(t, txn)
        if any(s.memq for s in self.slices):
            self._schedule_l2_issue(t + 1)

    def _l2_submit_backend(self, t: int, p: dict) -> None:
        if self.ctl_enabled:
            self._ctrl_submit(t, p)
        elif self.dram_enabled:
            self._dram_submit(t, p)
        else:
            self.ev.push(t + self.l2_mem_latency, PRIO_BACKEND,
                         "l2_backend_response", p)

    def _l2_read_after_snoop(self, t: int, sl, r: dict) -> None:
        r["state"] = "l2_lookup"
        meta = self.dir_lines.get(r["line"])
        if meta is None or meta.get("state") != "valid":
            self.ev.push(t, PRIO_RESPONSE, "l2_lookup", (sl, r))
            return
        self._l2_read_finish(t, sl, r, meta)

    def _l2_read_finish(self, t: int, sl, r: dict, meta: dict,
                        count_hit: bool = True,
                        source: str = "l2_hit") -> None:
        line = r["line"]
        meta["sharers"] = meta.get("sharers", set())
        meta["sharers"].add(r["requester"])
        meta["last_use"] = t
        if count_hit:
            self.metrics["l2_hits"] += 1
        self._log(t, "l2", "lookup_hit", r["id"], slice=sl.idx,
                  parent=r["parent"], line=hex(line), op="read",
                  epoch=meta["epoch"], version=meta["version"])
        payload = {
            "kind": "fill", "line": line, "epoch": meta["epoch"],
            "version": meta["version"], "dirty": False,
            "source": source,
        }
        self.ev.push(t + self.l2_hit_r, PRIO_RESPONSE, "l2_resp_ready",
                     (sl, r, payload))

    def _l2_write_begin(self, t: int, sl, r: dict, meta: dict) -> None:
        line = r["line"]
        reqr = r["requester"]
        targets = set(meta.get("sharers", set()))
        owner = meta.get("owner")
        if owner is not None:
            targets.add(owner)
        targets.discard(reqr)
        if targets:
            cb = (lambda now, item, _sl=sl, _r=r:
                  self._l2_write_after_snoop(now, _sl, _r))
            ok = self._try_enqueue_snoop(t, line, targets, "write", cb)
            if not ok:
                self.metrics["snoop_backpressure"] += 1
                self.ev.push(t + 1, PRIO_RESPONSE, "l2_lookup", (sl, r))
            return
        self._l2_grant_write(t, sl, r)

    def _l2_write_after_snoop(self, t: int, sl, r: dict) -> None:
        r["state"] = "l2_lookup"
        meta = self.dir_lines.get(r["line"])
        if meta is None or meta.get("state") != "valid":
            self.ev.push(t, PRIO_RESPONSE, "l2_lookup", (sl, r))
            return
        self._l2_grant_write(t, sl, r)

    def _l2_grant_write(self, t: int, sl, r: dict) -> None:
        line = r["line"]
        meta = self.dir_lines.get(line)
        if meta is None:
            meta = {
                "state": "valid", "epoch": self._epoch(line),
                "version": self._version(line), "dirty": False,
                "owner": None, "sharers": set(), "last_use": t,
                "slice": sl.idx, "evicting": False,
            }
            self.dir_lines[line] = meta
        self.metrics["l2_hits"] += 1
        self.line_versions[line] = self._version(line) + 1
        epoch = self._bump_epoch(line)
        meta.update({
            "state": "valid", "epoch": epoch,
            "version": self.line_versions[line], "dirty": True,
            "owner": r["requester"], "sharers": {r["requester"]},
            "last_use": t, "evicting": False,
        })
        self._log(t, "l2", "lookup_hit", r["id"], slice=sl.idx,
                  parent=r["parent"], line=hex(line), op=r["op"],
                  epoch=epoch, version=meta["version"])
        self._log(t, "coh", "grant_write", r["id"], parent=r["parent"],
                  line=hex(line), requester=r["requester"],
                  epoch=epoch, version=meta["version"])
        payload = {
            "kind": "grant", "line": line, "epoch": epoch,
            "version": meta["version"], "dirty": True,
            "source": "l2_write",
        }
        self.ev.push(t + self.l2_hit_r, PRIO_RESPONSE, "l2_resp_ready",
                     (sl, r, payload))

    def _ev_l2_resp_ready(self, t: int, data) -> None:
        sl, r, payload = data
        r["state"] = "l2_fill_done"
        sl.resp_ready.append((r, payload))
        self._log(t, "l2", "response_ready", r["id"], slice=sl.idx,
                  parent=r["parent"], source=payload.get("source"))
        self._schedule_l2_resp(t)

    def _schedule_l2_resp(self, t: int) -> None:
        if self.flags["l2_resp"] or not any(s.resp_ready for s in self.slices):
            return
        self.flags["l2_resp"] = True
        self.ev.push(max(t, self._l2_resp_next), PRIO_RESPONSE,
                     "l2_resp_try", None)

    def _ev_l2_resp_try(self, t: int, _data) -> None:
        self.flags["l2_resp"] = False
        if t < self._l2_resp_next:
            self._schedule_l2_resp(self._l2_resp_next)
            return
        ready = []
        for sl in self.slices:
            for r, payload in sl.resp_ready:
                ready.append((sl, r, payload))
        if not ready:
            return
        ready.sort(key=lambda sr: (sr[0].idx, sr[1]["id"]))
        sl, r, payload = ready[0]
        sl.resp_ready.remove((r, payload))
        if r.get("slot_id") in sl.slots:
            del sl.slots[r["slot_id"]]
        r["state"] = "l2_done"
        self._log(t, "l2", "response", r["id"], slice=sl.idx,
                  parent=r["parent"], line=hex(r["line"]),
                  epoch=payload["epoch"], version=payload["version"])
        self._l1_complete_l2(t, r, payload)
        self._l2_resp_next = t + 1
        if any(s.resp_ready for s in self.slices):
            self._schedule_l2_resp(t + 1)
        if self.l2_input:
            self._schedule_l2_input(t + 1)

    def _l1_complete_l2(self, t: int, child: dict, payload: dict) -> None:
        l1 = self.l1s[child["requester"]]
        line = child["line"]
        m = l1.mshrs.pop(line, None)
        parent = self.top_reqs.get(child["parent"])
        if parent is None:
            return
        # A peer invalidation/write that lands after the L2 response but
        # before the L1 install bumps the line epoch; never install stale data.
        if payload["epoch"] != self._epoch(line):
            self.metrics["l1_stale_fill_dropped"] += 1
            self._log(t, "l1", "fill_stale_drop", parent["id"],
                      requester=l1.idx, line=hex(line),
                      token_epoch=payload["epoch"],
                      current_epoch=self._epoch(line))
            parent["state"] = "l1_lookup"
            self.ev.push(t + 1, PRIO_QUEUE, "l1_lookup", (l1, parent))
            return
        was_hit = bool(m.get("hit")) if m else False
        if payload["kind"] == "grant":
            entry = l1.lines.get(line)
            if entry is None:
                entry = {}
                l1.lines[line] = entry
            entry.update({
                "state": "dirty", "epoch": payload["epoch"],
                "version": payload["version"], "last_use": t,
            })
            self._log(t, "l1", "fill_install", parent["id"],
                      requester=l1.idx, line=hex(line), dirty=True,
                      source=payload.get("source"),
                      epoch=payload["epoch"], version=payload["version"])
            delay = self.l1_hit_lat if was_hit else self.l1_fill_lat
        else:
            entry = l1.lines.get(line)
            if entry is None:
                entry = {}
                l1.lines[line] = entry
            entry.update({
                "state": "clean", "epoch": payload["epoch"],
                "version": payload["version"], "last_use": t,
            })
            self._log(t, "l1", "fill_install", parent["id"],
                      requester=l1.idx, line=hex(line), dirty=False,
                      source=payload.get("source"),
                      epoch=payload["epoch"], version=payload["version"])
            delay = self.l1_fill_lat
        parent["state"] = "l1_waiting_resp"
        self.ev.push(t + delay, PRIO_RESPONSE, "l1_resp_ready", (l1, parent))

    # ------------------------------------------------------ L2 memory fill

    def _ev_l2_backend_response(self, t: int, p: dict) -> None:
        if p["kind"] == "fill":
            self._l2_fill_mem_response(t, p)
        else:
            self._l2_wb_mem_response(t, p)

    def _l2_fill_mem_response(self, t: int, p: dict) -> None:
        line = p["line"]
        sl = p["slice"]
        current_epoch = self._epoch(line)
        meta = self.dir_lines.get(line)
        stale = (p["epoch"] != current_epoch or meta is None or
                 meta.get("state") != "filling")
        if stale:
            self._handle_stale_fill(t, p)
            return
        # Capacity check / dirty victim eviction before removing pending.
        if not self._l2_make_room(t, sl, line):
            # Keep pending; retry after writeback capacity frees.
            self.ev.push(t + 1, PRIO_BACKEND, "l2_backend_response", p)
            return
        if p in sl.pending:
            sl.pending.remove(p)
        if p in self.l2_pending_global:
            self.l2_pending_global.remove(p)
        m = sl.mshrs.pop(line, None)
        meta = self.dir_lines.get(line)
        if meta is None:
            meta = {}
            self.dir_lines[line] = meta
        meta.update({
            "state": "valid", "epoch": current_epoch,
            "version": self._version(line), "dirty": False,
            "owner": None, "sharers": set(meta.get("sharers", set())),
            "last_use": t, "slice": sl.idx, "evicting": False,
        })
        self.metrics["l2_fill_complete"] += 1
        waiter_ids = [w["id"] for w in (m["waiters"] if m else [])]
        self._log(t, "l2", "fill_complete", p["id"],
                  slice=sl.idx, line=hex(line), epoch=current_epoch,
                  version=meta["version"],
                  waiter=waiter_ids[0] if waiter_ids else 0,
                  parent=(m["waiters"][0]["parent"]
                          if m and m["waiters"] else 0))
        if m is not None:
            waiters = sorted(m["waiters"], key=lambda w: w["id"])
            for w in waiters:
                self._l2_resume_fill_waiter(t, sl, w, meta)
        if any(s.memq for s in self.slices):
            self._schedule_l2_issue(t + 1)
        if self.l2_input:
            self._schedule_l2_input(t + 1)

    def _handle_stale_fill(self, t: int, p: dict) -> None:
        line = p["line"]
        sl = p["slice"]
        if p in sl.pending:
            sl.pending.remove(p)
        if p in self.l2_pending_global:
            self.l2_pending_global.remove(p)
        self.metrics["stale_fill_dropped"] += 1
        self._log(t, "l2", "fill_stale_drop", p["id"], slice=sl.idx,
                  line=hex(line), token_epoch=p["epoch"],
                  current_epoch=self._epoch(line),
                  attempt=p["attempt"])
        m = sl.mshrs.get(line)
        if m is None:
            # stale fill for an already-completed request; drop it
            return
        if line in self.line_locks:
            # Wait for the invalidation/flush control to finish before
            # issuing the retry; otherwise the retry can become stale again.
            self._log(t, "l2", "fill_retry_wait", p["id"], slice=sl.idx,
                      line=hex(line), epoch=self._epoch(line))
            self.ev.push(t + 1, PRIO_BACKEND, "l2_stale_wait", p)
            return
        self._retry_stale_fill(t, p, sl, m)

    def _ev_l2_stale_wait(self, t: int, p: dict) -> None:
        line = p["line"]
        sl = p["slice"]
        m = sl.mshrs.get(line)
        if m is None:
            return
        if line in self.line_locks:
            self.ev.push(t + 1, PRIO_BACKEND, "l2_stale_wait", p)
            return
        self._retry_stale_fill(t, p, sl, m)

    def _retry_stale_fill(self, t: int, p: dict, sl, m: dict) -> None:
        line = p["line"]
        attempt = p["attempt"] + 1
        if attempt > self.max_stale_retries:
            raise CoherenceFault(
                "stale_epoch_exhausted",
                "stale fill retried past configured bound",
                line=hex(line), attempts=attempt,
                max_retries=self.max_stale_retries)
        meta = self.dir_lines.get(line)
        if meta is None:
            meta = {
                "state": "filling", "epoch": self._epoch(line),
                "version": self._version(line), "dirty": False,
                "owner": None, "sharers": set(), "last_use": t,
                "slice": sl.idx, "evicting": False,
            }
            self.dir_lines[line] = meta
        else:
            meta.update({
                "state": "filling", "epoch": self._epoch(line),
                "version": self._version(line), "dirty": False,
                "owner": None, "sharers": set(), "last_use": t,
                "evicting": False,
            })
        m["attempt"] = attempt
        m["epoch"] = self._epoch(line)
        p["attempt"] = attempt
        p["epoch"] = m["epoch"]
        p["id"] = self._next_l2_id
        self._next_l2_id += 1
        p["enqueued"] = t
        self.metrics["stale_fill_retries"] += 1
        self._log(t, "l2", "fill_retry", p["id"], slice=sl.idx,
                  line=hex(line), epoch=m["epoch"], attempt=attempt)
        sl.memq.appendleft(p)
        self._schedule_l2_issue(t + 1)

    def _l2_make_room(self, t: int, sl, keep_line: int) -> bool:
        slice_lines = [
            (line, meta) for line, meta in self.dir_lines.items()
            if meta.get("slice") == sl.idx and
            line != keep_line and
            meta.get("state") == "valid" and
            not meta.get("evicting")
        ]
        if len(slice_lines) < self.l2_lines_per_slice:
            return True
        residents = [
            (line, meta) for line, meta in slice_lines
            if meta.get("owner") is None and not meta.get("sharers")
        ]
        if not residents:
            self.metrics["l2_line_busy"] += 1
            self._log(t, "l2", "backpressure", 0, reason="l2_capacity")
            return False
        victim_line, victim = min(
            residents,
            key=lambda kv: (kv[1].get("last_use", 0), kv[0]))
        if victim.get("dirty"):
            if self._l2_wb_usage() >= self.l2_wb_depth:
                self.metrics["l2_wb_backpressure"] += 1
                self._log(t, "l2", "backpressure", 0, reason="mem_wb_queue",
                          line=hex(victim_line))
                return False
            victim["evicting"] = True
            self._enqueue_l2_wb(
                t, victim_line, victim["version"], reason="evict",
                callback=lambda now, item:
                self._finish_l2_evict(now, victim_line))
        else:
            del self.dir_lines[victim_line]
            self.metrics["l2_evictions"] += 1
            self._log(t, "l2", "evict", 0, slice=sl.idx,
                      line=hex(victim_line), dirty=False)
        return True

    def _finish_l2_evict(self, t: int, line: int) -> None:
        meta = self.dir_lines.get(line)
        if meta is not None:
            del self.dir_lines[line]
            self.metrics["l2_evictions"] += 1
            self._log(t, "l2", "evict", 0, line=hex(line), dirty=True)

    def _l2_resume_fill_waiter(self, t: int, sl, w: dict, meta: dict) -> None:
        w["state"] = "l2_lookup"
        if w["op"] == "read":
            self._l2_read_finish(t, sl, w, meta, count_hit=False,
                                 source="l2_fill")
        else:
            # A write/atomic waiter waited for the fill; re-check coherence.
            meta = self.dir_lines.get(w["line"])
            if meta is None or meta.get("state") != "valid":
                self.ev.push(t, PRIO_RESPONSE, "l2_lookup", (sl, w))
            else:
                self._l2_write_begin(t, sl, w, meta)

    # ------------------------------------------------------- writeback L2

    def _l2_wb_usage(self) -> int:
        return len(self.l2_wb_queue) + len(self.l2_wb_inflight)

    def _enqueue_l2_wb(self, t: int, line: int, version: int, reason: str,
                       callback=None) -> bool:
        if self._l2_wb_usage() >= self.l2_wb_depth:
            self.metrics["l2_wb_backpressure"] += 1
            return False
        wid = self._next_l2_wb_id
        self._next_l2_wb_id += 1
        item = {
            "id": wid, "line": line, "version": version,
            "epoch": self._epoch(line), "reason": reason,
            "callback": callback, "addr": line,
        }
        self.l2_wb_queue.append(item)
        self.metrics["l2_wb_enqueued"] += 1
        self._peak("l2_wb_peak", self._l2_wb_usage())
        self._log(t, "wb", "l2_wb_enqueue", wid, line=hex(line),
                  version=version, reason=reason,
                  depth=self._l2_wb_usage())
        self._schedule_l2_wb(t)
        return True

    def _schedule_l2_wb(self, t: int) -> None:
        if self.flags["l2_wb"] or not self.l2_wb_queue:
            return
        self.flags["l2_wb"] = True
        self.ev.push(t, PRIO_QUEUE, "l2_wb_try", None)

    def _ev_l2_wb_try(self, t: int, _data) -> None:
        self.flags["l2_wb"] = False
        if not self.l2_wb_queue:
            return
        if len(self.l2_pending_global) >= self.wrapper_ids or \
                not self._l2_can_issue_ctrl():
            self.metrics["l2_wb_backpressure"] += 1
            self._log(t, "l2", "backpressure", 0, reason="wb_issue")
            self.flags["l2_wb"] = True
            self.ev.push(t + 1, PRIO_QUEUE, "l2_wb_try", None)
            return
        item = self.l2_wb_queue.popleft()
        p = {
            "kind": "wb", "id": item["id"], "line": item["line"],
            "addr": item["addr"], "op": "write", "epoch": item["epoch"],
            "version": item["version"], "reason": item["reason"],
            "callback": item.get("callback"), "slice": self.slices[
                self._sidx(item["line"])], "wb_item": item,
        }
        self.l2_wb_inflight.append(p)
        self.l2_pending_global.append(p)
        self.metrics["l2_mem_wb_issue"] += 1
        self._peak("l2_peak_outstanding", len(self.l2_pending_global))
        self._log(t, "wb", "l2_wb_issue", item["id"],
                  line=hex(item["line"]), version=item["version"],
                  reason=item["reason"])
        self._l2_submit_backend(t, p)
        if self.l2_wb_queue:
            self._schedule_l2_wb(t + 1)

    def _l2_wb_mem_response(self, t: int, p: dict) -> None:
        if p in self.l2_pending_global:
            self.l2_pending_global.remove(p)
        if p in self.l2_wb_inflight:
            self.l2_wb_inflight.remove(p)
        line = p["line"]
        meta = self.dir_lines.get(line)
        if meta is not None and meta.get("version") == p["version"] and \
                meta.get("epoch") == p["epoch"]:
            meta["dirty"] = False
            meta["last_use"] = t
        self.metrics["l2_mem_wb_complete"] += 1
        self.metrics["l2_mem_wb_bytes"] += self.line_bytes
        self.metrics["l2_wb_completed"] += 1
        self._log(t, "wb", "l2_wb_complete", p["id"], line=hex(line),
                  version=p["version"], reason=p["reason"])
        cb = p.get("callback")
        if cb is not None:
            cb(t, p)
        self._continue_controls(t)
        if self.l2_wb_queue:
            self._schedule_l2_wb(t + 1)
        if self.l2_input:
            self._schedule_l2_input(t + 1)

    # ---------------------------------------------------------- snoop

    def _snoop_usage(self) -> int:
        return len(self.snoop_queue) + (1 if self.snoop_active else 0)

    def _try_enqueue_snoop(self, t: int, line: int, targets: set[int],
                           reason: str, callback) -> bool:
        if self._snoop_usage() >= self.snoop_depth:
            return False
        sid = self._next_snoop_id
        self._next_snoop_id += 1
        item = {
            "id": sid, "line": line, "targets": sorted(targets),
            "reason": reason, "callback": callback,
            "pending_wb": 0, "started": False,
        }
        self.snoop_queue.append(item)
        self.metrics["snoop_enqueued"] += 1
        self._peak("snoop_peak", self._snoop_usage())
        self._log(t, "snoop", "snoop_enqueue", sid, line=hex(line),
                  targets=item["targets"], reason=reason)
        self._schedule_snoop(t)
        return True

    def _schedule_snoop(self, t: int) -> None:
        if self.flags["snoop"] or not self.snoop_queue or \
                self.snoop_active is not None:
            return
        self.flags["snoop"] = True
        self.ev.push(t, PRIO_COHERENCE, "snoop_try", None)

    def _ev_snoop_try(self, t: int, _data) -> None:
        self.flags["snoop"] = False
        if self.snoop_active is not None or not self.snoop_queue:
            return
        item = self.snoop_queue[0]
        dirty_count = 0
        for target in item["targets"]:
            entry = self.l1s[target].lines.get(item["line"])
            if entry is not None and entry["state"] == "dirty":
                dirty_count += 1
        if self._l1_wb_usage() + dirty_count > self.l1_wb_depth:
            self.metrics["l1_wb_backpressure"] += 1
            self._log(t, "snoop", "backpressure", item["id"],
                      reason="l1_wb_queue", line=hex(item["line"]))
            self.flags["snoop"] = True
            self.ev.push(t + 1, PRIO_COHERENCE, "snoop_try", None)
            return
        item = self.snoop_queue.popleft()
        self.snoop_active = item
        item["started"] = True
        self.metrics["snoop_started"] += 1
        self._log(t, "snoop", "snoop_start", item["id"],
                  line=hex(item["line"]), targets=item["targets"],
                  reason=item["reason"])
        line = item["line"]
        meta = self.dir_lines.get(line)
        for target in item["targets"]:
            l1 = self.l1s[target]
            entry = l1.lines.pop(line, None)
            if entry is None:
                if meta is not None:
                    meta.get("sharers", set()).discard(target)
                    if meta.get("owner") == target:
                        meta["owner"] = None
                continue
            if entry["state"] == "dirty":
                item["pending_wb"] += 1

                def done_wb(now, wb_item, _item=item):
                    _item["pending_wb"] -= 1
                    if _item["pending_wb"] == 0 and \
                            self.snoop_active is _item:
                        self._snoop_finish(now, _item)

                self._enqueue_l1_wb(t, target, line, entry["version"],
                                    reason="snoop", callback=done_wb)
                self._log(t, "snoop", "snoop_invalidate", item["id"],
                          target=target, line=hex(line), dirty=True)
            else:
                if meta is not None:
                    meta.get("sharers", set()).discard(target)
                    if meta.get("owner") == target:
                        meta["owner"] = None
                self.metrics["l1_writebacks"] += 0
                self._log(t, "snoop", "snoop_invalidate", item["id"],
                          target=target, line=hex(line), dirty=False)
        if item["pending_wb"] == 0:
            self._snoop_finish(t, item)

    def _snoop_finish(self, t: int, item: dict) -> None:
        self.snoop_active = None
        self.metrics["snoop_acked"] += 1
        self._log(t, "snoop", "snoop_ack", item["id"],
                  line=hex(item["line"]), targets=item["targets"],
                  reason=item["reason"])
        cb = item.get("callback")
        if cb is not None:
            cb(t, item)
        if self.snoop_queue:
            self._schedule_snoop(t + 1)

    # ------------------------------------------------------ control ops

    def _control_finish(self, t: int, r: dict) -> None:
        if r["state"] == "done":
            return
        r["state"] = "done"
        if r["op"] == "invalidate":
            self.metrics["invalidation_acks"] += 1
            self._log(t, "coh", "invalidate_complete", r["id"],
                      line=hex(r["line"]), epoch=self._epoch(r["line"]))
        else:
            self.metrics["flush_acks"] += 1
            self._log(t, "coh", "flush_complete", r["id"],
                      scope=r["scope"],
                      line=None if r["line"] is None else hex(r["line"]))
        if r["line"] is not None and self.line_locks.get(r["line"]) == r["id"]:
            del self.line_locks[r["line"]]
        self.control_active = max(0, self.control_active - 1)
        self.active_controls.pop(r["id"], None)
        self.finish[r["id"]] = t
        self.metrics["responses"] += 1
        self._log(t, "top", "response", r["id"], op=r["op"])
        if self.top_input:
            self._schedule_input(t + 1)
        self._continue_controls(t)

    def _control_start(self, t: int, r: dict) -> None:
        if r["op"] == "invalidate":
            line = r["line"]
            if line in self.line_locks:
                self.metrics["control_backpressure"] += 1
                self.ev.push(t + 1, PRIO_COHERENCE, "control_try", r)
                return
            self.line_locks[line] = r["id"]
            self.metrics["invalidations"] += 1
            epoch = self._bump_epoch(line)
            self._log(t, "coh", "invalidate_start", r["id"],
                      line=hex(line), epoch=epoch)
            self._invalidate_progress(t, r)
        else:
            line = r["line"]
            if line is not None and line in self.line_locks:
                self.metrics["control_backpressure"] += 1
                self.ev.push(t + 1, PRIO_COHERENCE, "control_try", r)
                return
            if line is not None:
                self.line_locks[line] = r["id"]
            else:
                if self.global_control_active:
                    self.metrics["control_backpressure"] += 1
                    self.ev.push(t + 1, PRIO_COHERENCE, "control_try", r)
                    return
                self.global_control_active = 1
            self.metrics["flushes"] += 1
            self._log(t, "coh", "flush_start", r["id"], scope=r["scope"],
                      line=None if line is None else hex(line))
            # collect dirty L1 lines in scope
            pending = []
            for l1 in self.l1s:
                for line_addr, entry in sorted(l1.lines.items()):
                    if line is not None and line_addr != line:
                        continue
                    if entry["state"] == "dirty":
                        pending.append((l1.idx, line_addr, entry["version"]))
            r["_pending_l1"] = pending
            r["_flush_l1_done"] = False
            r["_flush_l2_done"] = False
            self._flush_progress(t, r)

    def _ev_control_try(self, t: int, r: dict) -> None:
        if r["state"] == "done":
            return
        self._control_start(t, r)

    def _invalidate_progress(self, t: int, r: dict) -> None:
        if r["state"] == "done":
            return
        line = r["line"]
        meta = self.dir_lines.get(line)
        targets = {l1.idx for l1 in self.l1s if line in l1.lines}
        if meta is not None:
            targets.update(meta.get("sharers", set()))
            if meta.get("owner") is not None:
                targets.add(meta["owner"])
        # drop any target that does not actually hold the line
        targets = {idx for idx in targets if line in self.l1s[idx].lines}
        if targets:
            def after_snoop(now, item, _r=r):
                self._invalidate_after_snoop(now, _r)
            if not self._try_enqueue_snoop(t, line, targets, "invalidate",
                                           after_snoop):
                self.metrics["snoop_backpressure"] += 1
                self.ev.push(t + 1, PRIO_COHERENCE, "control_try_locked", r)
                return
            r["_invalidate_snoop_sent"] = True
            return
        self._invalidate_after_snoop(t, r)

    def _ev_control_try_locked(self, t: int, r: dict) -> None:
        if r["state"] == "done":
            return
        if r["op"] == "invalidate":
            self._invalidate_progress(t, r)
        else:
            self._flush_progress(t, r)

    def _invalidate_after_snoop(self, t: int, r: dict) -> None:
        if r["state"] == "done":
            return
        line = r["line"]
        meta = self.dir_lines.get(line)
        dirty = False
        if meta is not None and meta.get("state") == "valid":
            dirty = bool(meta.get("dirty"))
            if meta.get("owner") is not None:
                # A still-live owner must be snooped first.
                owner = meta["owner"]
                if line in self.l1s[owner].lines:
                    def after2(now, item, _r=r):
                        self._invalidate_after_snoop(now, _r)
                    if not self._try_enqueue_snoop(t, line, {owner},
                                                   "invalidate", after2):
                        self.metrics["snoop_backpressure"] += 1
                        self.ev.push(t + 1, PRIO_COHERENCE,
                                     "control_try_locked", r)
                        return
                    return
                meta["owner"] = None
        if dirty or (meta is not None and meta.get("dirty")):
            if not r.get("_inv_wb_enqueued"):
                def after_wb(now, item, _r=r):
                    self._invalidate_complete(now, _r)
                if not self._enqueue_l2_wb(
                        t, line, int(meta.get("version", 0)),
                        reason="invalidate", callback=after_wb):
                    self.ev.push(t + 1, PRIO_COHERENCE,
                                 "control_try_locked", r)
                    return
                r["_inv_wb_enqueued"] = True
            return
        self._invalidate_complete(t, r)

    def _invalidate_complete(self, t: int, r: dict) -> None:
        line = r["line"]
        self.dir_lines.pop(line, None)
        self._log(t, "coh", "line_invalidated", r["id"],
                  line=hex(line), epoch=self._epoch(line))
        self._control_finish(t, r)

    def _flush_progress(self, t: int, r: dict) -> None:
        if r["state"] == "done":
            return
        line = r["line"]
        # pump L1 dirty writebacks within queue capacity
        while r["_pending_l1"] and self._l1_wb_usage() < self.l1_wb_depth:
            reqr, line_addr, version = r["_pending_l1"].pop(0)
            l1 = self.l1s[reqr]
            entry = l1.lines.get(line_addr)
            if entry is None or entry["state"] != "dirty":
                continue
            entry["state"] = "clean"
            r["_pending_wbs"] += 1

            def done(now, wb_item, _r=r):
                _r["_pending_wbs"] -= 1
                self.ev.push(now + 1, PRIO_COHERENCE, "control_try_locked", _r)

            self._enqueue_l1_wb(t, reqr, line_addr, version,
                                reason="flush", callback=done)
        if r["_pending_l1"]:
            self.metrics["l1_wb_backpressure"] += 1
            self.ev.push(t + 1, PRIO_COHERENCE, "control_try_locked", r)
            return
        if r["_pending_wbs"] > 0:
            return
        # all L1 writebacks done; collect dirty L2 lines once
        if not r.get("_flush_l2_built"):
            pending = []
            for line_addr, meta in sorted(self.dir_lines.items()):
                if line is not None and line_addr != line:
                    continue
                if meta.get("state") == "valid" and meta.get("dirty") and \
                        meta.get("owner") is None and \
                        not meta.get("filling"):
                    pending.append((line_addr, int(meta.get("version", 0))))
            r["_pending_l2"] = pending
            r["_flush_l2_built"] = True
        while r["_pending_l2"] and self._l2_wb_usage() < self.l2_wb_depth:
            line_addr, version = r["_pending_l2"].pop(0)
            r["_pending_wbs"] += 1

            def done2(now, wb_item, _r=r):
                _r["_pending_wbs"] -= 1
                self.ev.push(now + 1, PRIO_COHERENCE, "control_try_locked", _r)

            if not self._enqueue_l2_wb(t, line_addr, version, reason="flush",
                                       callback=done2):
                r["_pending_l2"].insert(0, (line_addr, version))
                break
        if r["_pending_l2"]:
            self.ev.push(t + 1, PRIO_COHERENCE, "control_try_locked", r)
            return
        if r["_pending_wbs"] > 0:
            return
        if line is None:
            self.global_control_active = 0
        self._control_finish(t, r)

    def _continue_controls(self, t: int) -> None:
        # Completion of writebacks may unblock queued controls; they already
        # schedule their own retry events, so this hook is intentionally a
        # no-op placeholder for symmetry with future gem5 callbacks.
        return

    # -------------------------------------------- memory controller / DRAM

    def _ctrl_submit(self, t: int, p: dict) -> None:
        self.metrics["ctrl_requests"] += 1
        self.ctrl_queue.append(p)
        self.metrics["ctrl_max_queue"] = max(self.metrics["ctrl_max_queue"],
                                             len(self.ctrl_queue))
        self._log(t, "ctrl", "enqueue", 0, txn_kind=p["kind"],
                  line=hex(p["line"]), queue=len(self.ctrl_queue))
        self._ctrl_maybe_start(t)

    def _ctrl_bank_row(self, addr: int) -> tuple[int, int]:
        line = addr // self.line_bytes
        return line % self.ctl_banks, addr >> 10

    def _ctrl_maybe_start(self, t: int) -> None:
        if not self.ctl_enabled:
            return
        st = self.ctrl_state
        if st["active"] is not None or st["refresh_until"] > t:
            return
        if st["refresh_due"] or (st["next_refresh"] is not None and
                                 t >= st["next_refresh"]):
            self.metrics["ctrl_refreshes"] += 1
            self.metrics["ctrl_refresh_active_cycles"] += \
                self.ctl_refresh_cycles
            st["refresh_until"] = t + self.ctl_refresh_cycles
            st["open_rows"] = [None] * self.ctl_banks
            st["refresh_due"] = False
            if st["next_refresh"] is not None:
                st["next_refresh"] = t + self.ctl_refresh_interval
            self._log(t, "ctrl", "refresh_start", 0,
                      cycles=self.ctl_refresh_cycles)
            self.ev.push(t + self.ctl_refresh_cycles, PRIO_BACKEND,
                         "ctrl_refresh_done", None)
            return
        if not self.ctrl_queue:
            return
        best = None
        best_key = None
        for idx, p in enumerate(self.ctrl_queue):
            bank, row = self._ctrl_bank_row(p["addr"])
            hit = st["open_rows"][bank] == row
            key = (1 if hit else 0, -idx)
            if best_key is None or key > best_key:
                best_key = key
                best = (idx, p, hit, bank, row)
        idx, p, hit, bank, row = best
        del self.ctrl_queue[idx]
        st["open_rows"][bank] = row
        if hit:
            self.metrics["ctrl_row_hits"] += 1
        else:
            self.metrics["ctrl_row_misses"] += 1
        service = self.ctl_hit_base if hit else \
            self.ctl_hit_base + self.ctl_miss_extra
        active_cycles = service + self.ctl_active_overhead
        self.metrics["ctrl_grants"] += 1
        self.metrics["ctrl_active_cycles"] += active_cycles
        same_bank = sum(1 for q in self.ctrl_queue
                        if self._ctrl_bank_row(q["addr"])[0] == bank)
        if same_bank:
            self.metrics["ctrl_bank_conflicts"] += same_bank
        p["_ctrl_hit"] = hit
        p["_ctrl_bank"] = bank
        p["_ctrl_row"] = row
        p["_ctrl_active_cycles"] = active_cycles
        p["_ctrl_latency"] = service + self.ctl_latency_overhead
        st["active"] = p
        p["_ctrl_active_until"] = t + active_cycles
        self._log(t, "ctrl", "grant", p["id"], txn_kind=p["kind"],
                  line=hex(p["line"]), bank=bank, row=row, hit=hit,
                  active_cycles=active_cycles)
        self.ev.push(t + active_cycles, PRIO_BACKEND, "ctrl_service_done", p)

    def _ev_ctrl_service_done(self, t: int, p: dict) -> None:
        if self.ctrl_state["active"] is p:
            self.ctrl_state["active"] = None
        self.metrics["ctrl_responses"] += 1
        if self.dram_enabled:
            self._dram_submit(t, p)
        else:
            self.ev.push(t + self.ctl_latency_overhead, PRIO_BACKEND,
                         "l2_backend_response", p)
        self._ctrl_maybe_start(t)

    def _ev_ctrl_refresh_done(self, t: int, _data) -> None:
        if self.ctrl_state["refresh_until"] <= t:
            self._ctrl_maybe_start(t)

    def _ev_ctrl_refresh_tick(self, t: int, _data) -> None:
        st = self.ctrl_state
        if st["active"] is not None or st["refresh_until"] > t:
            st["refresh_due"] = True
            self.metrics["ctrl_refresh_deferred"] += 1
        elif st["next_refresh"] is not None and t >= st["next_refresh"]:
            st["refresh_due"] = True
        if st["next_refresh"] is not None:
            self.ev.push(t + self.ctl_refresh_interval, PRIO_BACKEND,
                         "ctrl_refresh_tick", None)

    def _dram_submit(self, t: int, p: dict) -> None:
        self.dram_wait.append(p)
        self._dram_pump(t)

    def _dram_pump(self, t: int) -> None:
        while self.dram_wait and len(self.dram_active) < self.dram_conc:
            p = self.dram_wait.popleft()
            response_at = t + self.dram_latency + self.dram_line_cycles
            p["_dram_response_at"] = response_at
            self.dram_active.append(p)
            self.metrics["dram_requests"] += 1
            self._peak("dram_peak_inflight", len(self.dram_active))
            self.metrics["dram_busy_cycles"] += self.dram_line_cycles
            self._log(t, "dram", "request", p["id"], txn_kind=p["kind"],
                      line=hex(p["line"]), response_at=response_at)
            self.ev.push(response_at, PRIO_BACKEND, "dram_response", p)

    def _ev_dram_response(self, t: int, p: dict) -> None:
        if p in self.dram_active:
            self.dram_active.remove(p)
        self.metrics["dram_responses"] += 1
        self._log(t, "dram", "response", p["id"], txn_kind=p["kind"],
                  line=hex(p["line"]))
        self.ev.push(t + self.ctl_latency_overhead, PRIO_BACKEND,
                     "l2_backend_response", p)
        self._dram_pump(t)



class CoherenceWritebackModel:
    """Bounded event-driven coherent write-back hierarchy model."""

    def __init__(self, config: dict, record_events: bool = False,
                 max_time: int = 200000) -> None:
        validate_config(config)
        self.cfg = dict(config)
        self.record_events = bool(record_events)
        self.max_time = int(max_time)

    def open_session(self) -> _CoherenceSession:
        return _CoherenceSession(self.cfg, self.record_events, self.max_time)

    def run(self, requests: list[dict]) -> dict:
        session = self.open_session()
        session.load_requests(requests)
        session.start()
        return session.run()


# ------------------------------------------------------------ validation


def fit_parameters(obs: dict) -> dict:
    """Recompute the v5 recorded-evidence fit used by the coherence layer.

    The coherence/write-back parameters are structural (bounded capacities and
    deterministic tie-breaks).  Timing calibration is inherited unchanged from
    the recorded v5 fit split; synthetic coherence scenarios are never used to
    fit timing constants.
    """
    fitted = timing_v5.fit_parameters(obs)
    return {"l2_event": fitted["l2_event"]}


def compare_parameters(stored: dict, fitted: dict,
                       path: str = "") -> list[str]:
    mismatches = []
    for key in stored:
        full = f"{path}.{key}" if path else key
        if key not in fitted:
            mismatches.append(f"{full}: missing from recomputed fit")
            continue
        a, b = stored[key], fitted[key]
        if isinstance(a, dict):
            mismatches.extend(compare_parameters(a, b, full))
        elif isinstance(a, bool) or isinstance(a, str):
            if a != b:
                mismatches.append(f"{full}: stored={a!r} fitted={b!r}")
        elif isinstance(a, (int, float)):
            if abs(float(a) - float(b)) > 1e-9:
                mismatches.append(f"{full}: stored={a!r} fitted={b!r}")
        elif a != b:
            mismatches.append(f"{full}: stored={a!r} fitted={b!r}")
    return mismatches


def _coherence_scenario_config(data: dict, **coh_overrides) -> dict:
    cfg = coherence_config_from_data(data)
    cfg["coherence"].update(coh_overrides)
    validate_config(cfg)
    return cfg


def _coherence_scenario_requests() -> list[dict]:
    """Synthetic 2-requester coherence/write-back scenario (not RTL)."""
    base = 0x20000
    reqs = [
        # r0 cold read miss + fill
        {"id": 1, "addr": base + 4, "op": "read", "requester": 0},
        # r1 reads same line (shares clean line)
        {"id": 2, "addr": base + 8, "op": "read", "requester": 1,
         "arrival": 80},
        # r0 upgrades/writes the line -> snoops/invalidates r1
        {"id": 3, "addr": base + 12, "op": "write", "requester": 0,
         "arrival": 180},
        # r1 reads again -> snoops r0 dirty writeback, then L2 hit
        {"id": 4, "addr": base + 16, "op": "read", "requester": 1,
         "arrival": 300},
        # r1 write different line dirty, then r0 reads it -> snoop wb
        {"id": 5, "addr": base + 0x100, "op": "write", "requester": 1,
         "arrival": 420},
        {"id": 6, "addr": base + 0x100, "op": "read", "requester": 0,
         "arrival": 560},
        # atomic same-line ordering on r0
        {"id": 7, "addr": base + 0x200, "op": "atomic", "requester": 0,
         "arrival": 700},
        {"id": 8, "addr": base + 0x204, "op": "read", "requester": 0,
         "arrival": 850},
        # explicit flush of all dirty lines -> writebacks to memory
        {"id": 9, "op": "flush", "arrival": 1000},
        # explicit line invalidation after flush
        {"id": 10, "addr": base + 0x100, "op": "invalidate",
         "arrival": 1250},
        # post-invalidation read refills from memory/backing
        {"id": 11, "addr": base + 0x100, "op": "read", "requester": 0,
         "arrival": 1450},
    ]
    return reqs


def _stale_epoch_scenario(data: dict, **coh_overrides) -> list[dict]:
    base = 0x40000
    # Slow DRAM makes the invalidation race deterministic: request 1's L2
    # fill is in flight when invalidate request 2 bumps the line epoch.
    return [
        {"id": 1, "addr": base + 4, "op": "read", "requester": 0},
        {"id": 2, "addr": base + 4, "op": "invalidate", "arrival": 35},
        {"id": 3, "addr": base + 8, "op": "read", "requester": 1,
         "arrival": 180},
    ]


def _trace_by_id(trace: list[dict]) -> dict[int, list[dict]]:
    by_id: dict[int, list[dict]] = {}
    for e in trace:
        by_id.setdefault(int(e["id"]), []).append(e)
    return by_id


def _check_trace(trace: list[dict], result: dict) -> dict:
    by_id = _trace_by_id(trace)
    monotonic = True
    for evs in by_id.values():
        for a, b in zip(evs, evs[1:]):
            if int(b["cycle"]) < int(a["cycle"]):
                monotonic = False
    # Per-level causality for top/l1/l2/wb/snoop/coherence events.
    top_acc = {e["id"] for e in trace
               if e["level"] == "top" and e["event"] == "accept"}
    top_rsp = {e["id"]: e["cycle"] for e in trace
               if e["level"] == "top" and e["event"] == "response"}
    top_pairs = top_acc == set(top_rsp) and \
        set(result["finish"]) == set(top_rsp)
    top_order = all(
        min(e["cycle"] for e in by_id[rid]
            if e["level"] == "top" and e["event"] == "accept") <=
        top_rsp[rid] for rid in top_rsp)
    l1_acc = {e["id"] for e in trace
              if e["level"] == "l1" and e["event"] == "accept"}
    l1_rsp = {e["id"] for e in trace
              if e["level"] == "l1" and e["event"] == "response"}
    l1_pairs = l1_acc == l1_rsp
    l2_acc = {e["id"] for e in trace
              if e["level"] == "l2" and e["event"] == "accept"}
    l2_rsp = {e["id"] for e in trace
              if e["level"] == "l2" and e["event"] == "response"}
    l2_pairs = l2_acc == l2_rsp
    wb_enq = {}
    wb_done = {}
    for e in trace:
        if e["level"] == "wb" and e["event"].endswith("_enqueue"):
            wb_enq.setdefault(e["id"], e)
        if e["level"] == "wb" and e["event"].endswith("_complete"):
            wb_done.setdefault(e["id"], e)
    wb_pairs = set(wb_enq) == set(wb_done) and all(
        wb_enq[k]["cycle"] <= wb_done[k]["cycle"] for k in wb_enq)
    sn_enq = {e["id"] for e in trace
              if e["level"] == "snoop" and e["event"] == "snoop_enqueue"}
    sn_start = {e["id"] for e in trace
                if e["level"] == "snoop" and e["event"] == "snoop_start"}
    sn_ack = {e["id"] for e in trace
              if e["level"] == "snoop" and e["event"] == "snoop_ack"}
    snoop_pairs = sn_enq == sn_ack and sn_start <= sn_ack
    inv_start = {e["id"] for e in trace
                 if e["level"] == "coh" and
                 e["event"] in ("invalidate_start", "flush_start")}
    inv_done = {e["id"] for e in trace
                if e["level"] == "coh" and
                e["event"] in ("invalidate_complete", "flush_complete")}
    ctrl_pairs = inv_start == inv_done
    order = monotonic and top_order
    return {
        "trace_pairs": bool(top_pairs and l1_pairs and l2_pairs and
                            wb_pairs and snoop_pairs and ctrl_pairs),
        "top_pairs": top_pairs,
        "l1_pairs": l1_pairs,
        "l2_pairs": l2_pairs,
        "writeback_pairs": wb_pairs,
        "snoop_pairs": snoop_pairs,
        "control_pairs": ctrl_pairs,
        "order_ok": bool(order),
        "causality_ok": bool(top_order and monotonic and top_pairs and
                             l2_pairs and wb_pairs and snoop_pairs),
    }


def validate_coherence_scenario(data: dict) -> dict:
    cfg = _coherence_scenario_config(data)
    reqs = _coherence_scenario_requests()
    res1 = CoherenceWritebackModel(cfg, record_events=True).run(reqs)
    res2 = CoherenceWritebackModel(cfg, record_events=True).run(reqs)
    checks = _check_trace(res1["trace"], res1)
    m = res1["metrics"]
    deterministic = (res1["cycles"] == res2["cycles"] and
                     res1["metrics"] == res2["metrics"] and
                     res1["finish"] == res2["finish"] and
                     res1["trace"] == res2["trace"])
    coh = cfg["coherence"]
    capacity_ok = (
        m["l1_peak_outstanding"] <= int(cfg["l1"]["slots"]) and
        m["l1_wb_peak"] <= int(coh["l1_wb_queue_depth"]) and
        m["l2_wb_peak"] <= int(coh["l2_wb_queue_depth"]) and
        m["snoop_peak"] <= int(coh["snoop_queue_depth"]) and
        m["l2_peak_outstanding"] <= int(cfg["l2"]["wrapper_ext_ids"]) and
        m["l2_max_slice_pending"] <= int(cfg["l2"]["pipe_depth"]) and
        m["ctrl_max_queue"] <= int(cfg["mem_controller"]["queue_depth"]) and
        m["dram_peak_inflight"] <= int(cfg["dram"]["concurrency"])
    )
    ctrl_active_ok = (
        m["ctrl_active_cycles"] ==
        timing_v5.memctl_active_cycles(
            m["ctrl_row_hits"], m["ctrl_row_misses"],
            cfg["mem_controller"])
    )
    dram_ok = (m["dram_requests"] == m["dram_responses"] and
               m["dram_peak_inflight"] <= int(cfg["dram"]["concurrency"]))
    coherence_ok = (
        m["l1_writebacks"] > 0 and m["snoop_acked"] > 0 and
        m["invalidations"] == m["invalidation_acks"] and
        m["flushes"] == m["flush_acks"] and
        m["l2_mem_wb_complete"] > 0 and
        m["responses"] == len(reqs)
    )
    return {
        "cycles": res1["cycles"],
        "metrics": m,
        "trace_events": len(res1["trace"]),
        "trace_sample": res1["trace"][:24],
        "deterministic": deterministic,
        "capacity_ok": capacity_ok,
        "ctrl_active_ok": ctrl_active_ok,
        "dram_ok": dram_ok,
        "coherence_ok": coherence_ok,
        **checks,
    }


def validate_stale_epoch(data: dict) -> dict:
    cfg = _coherence_scenario_config(data)
    # lower DRAM latency? no, keep recorded contract; arrival 35 collides
    # with in-flight fill under the 40-cycle DRAM model.
    reqs = _stale_epoch_scenario(data)
    res = CoherenceWritebackModel(cfg, record_events=True).run(reqs)
    m = res["metrics"]
    trace = res["trace"]
    drops = [e for e in trace
             if e["level"] == "l2" and e["event"] == "fill_stale_drop"]
    retries = [e for e in trace
               if e["level"] == "l2" and e["event"] == "fill_retry"]
    # stale fill old epoch must not be installed as current
    stale_ok = m["stale_fill_dropped"] >= 1 and \
        m["stale_fill_retries"] >= 1 and len(drops) >= 1 and \
        len(retries) >= 1 and res["responses"] == len(reqs)
    # Retry exhaustion is rejected loudly.
    bad_cfg = _coherence_scenario_config(data, stale_fill_retries=0)
    fault_code = None
    try:
        CoherenceWritebackModel(bad_cfg, record_events=False).run(reqs)
    except CoherenceFault as exc:
        fault_code = exc.code
    return {
        "cycles": res["cycles"],
        "metrics": m,
        "stale_epoch_drops": len(drops),
        "stale_epoch_retries": len(retries),
        "stale_epoch_ok": bool(stale_ok),
        "stale_retry_fault": fault_code,
        "stale_retry_fault_ok": fault_code == "stale_epoch_exhausted",
        "response_pairs_ok": res["responses"] == len(reqs),
    }


def validate_backpressure(data: dict) -> dict:
    base_cfg = _coherence_scenario_config(data)
    tight_cfg = _coherence_scenario_config(
        data, l1_wb_queue_depth=1, l2_wb_queue_depth=1,
        snoop_queue_depth=1)
    tight_cfg["l2"] = dict(tight_cfg["l2"])
    tight_cfg["l2"]["mshrs"] = 1
    tight_cfg["l2"]["slots"] = 2
    tight_cfg["l2"]["wrapper_ext_ids"] = 2
    # Need a scenario with enough concurrency to hit small queues.
    reqs = []
    rid = 1
    for i in range(8):
        reqs.append({"id": rid, "addr": 0x50000 + i * 64 + 4,
                     "op": "read", "requester": i % 2, "arrival": i * 3})
        rid += 1
    for i in range(4):
        reqs.append({"id": rid, "addr": 0x50000 + i * 64 + 8,
                     "op": "write", "requester": (i + 1) % 2,
                     "arrival": 120 + i * 4})
        rid += 1
    reqs.append({"id": rid, "op": "flush", "arrival": 250})
    base = CoherenceWritebackModel(base_cfg, record_events=False).run(reqs)
    try:
        tight = CoherenceWritebackModel(tight_cfg,
                                        record_events=True).run(reqs)
        bp_count = (tight["metrics"]["l1_wb_backpressure"] +
                    tight["metrics"]["l2_wb_backpressure"] +
                    tight["metrics"]["snoop_backpressure"] +
                    tight["metrics"]["l2_mshr_full"] +
                    tight["metrics"]["l2_slot_backpressure"] +
                    tight["metrics"]["input_backpressure"] +
                    tight["metrics"]["l2_ctrl_backpressure"])
        direction = tight["cycles"] >= base["cycles"] and bp_count > 0
        metrics = tight["metrics"]
    except CoherenceFault as exc:
        return {
            "base_cycles": base["cycles"],
            "tight_cycles": None,
            "backpressure_cycles_direction_ok": False,
            "backpressure_events": 0,
            "backpressure_ok": False,
            "fault": exc.code,
            "metrics": {},
        }
    return {
        "base_cycles": base["cycles"],
        "tight_cycles": tight["cycles"],
        "backpressure_cycles_direction_ok": tight["cycles"] >= base["cycles"],
        "backpressure_events": bp_count,
        "backpressure_ok": bool(direction),
        "metrics": metrics,
    }


def validate_fault_matrix(data: dict) -> dict:
    cfg = coherence_config_from_data(data)
    cases = []

    def check(name: str, want: str, fn) -> None:
        got = None
        try:
            fn()
        except CoherenceFault as exc:
            got = exc.code
        cases.append({"name": name, "expected": want, "got": got,
                      "ok": got == want})

    import copy

    def bad_cfg(**coh_updates):
        c = copy.deepcopy(cfg)
        c["coherence"].update(coh_updates)
        return lambda: CoherenceWritebackModel(c)

    check("unsupported_protocol", "config.unsupported_protocol",
          bad_cfg(protocol="write-through"))
    check("unsupported_eviction", "config.unsupported_eviction",
          bad_cfg(eviction="fifo"))
    check("requesters_zero", "config.geometry",
          bad_cfg(requesters=0))
    check("requesters_over_bound", "config.geometry",
          bad_cfg(requesters=5))
    check("event_queue_zero", "config.queue_depth",
          bad_cfg(event_queue_depth=0))
    check("l1_lines_zero", "config.geometry",
          bad_cfg(l1_lines=0))
    check("stale_retries_negative", "config.geometry",
          bad_cfg(stale_fill_retries=-1))

    def bad_line_bytes():
        c = copy.deepcopy(cfg)
        c["l1"]["line_bytes"] = 32
        CoherenceWritebackModel(c)

    check("line_bytes_mismatch", "config.line_bytes_mismatch", bad_line_bytes)

    def bad_l1_disabled():
        c = copy.deepcopy(cfg)
        c["l1"]["enabled"] = False
        CoherenceWritebackModel(c)

    check("l1_disabled", "config.unsupported_combination", bad_l1_disabled)

    def bad_l2_disabled():
        c = copy.deepcopy(cfg)
        c["l2"]["enabled"] = False
        CoherenceWritebackModel(c)

    check("l2_disabled", "config.unsupported_combination", bad_l2_disabled)

    def bad_slices():
        c = copy.deepcopy(cfg)
        c["l2"]["slices"] = 3
        CoherenceWritebackModel(c)

    check("l2_slices_non_pow2", "config.geometry", bad_slices)

    def duplicate_id():
        m = CoherenceWritebackModel(cfg)
        s = m.open_session()
        s.load_request({"id": 1, "addr": 0x1000, "op": "read"})
        s.load_request({"id": 1, "addr": 0x1040, "op": "read"})

    check("duplicate_id", "request.duplicate_id", duplicate_id)

    def bad_op():
        m = CoherenceWritebackModel(cfg)
        s = m.open_session()
        s.load_request({"id": 1, "addr": 0x1000, "op": "cas"})

    check("unsupported_op", "request.unsupported_op", bad_op)

    def bad_scope():
        m = CoherenceWritebackModel(cfg)
        s = m.open_session()
        s.load_request({"id": 1, "addr": 0x1000, "op": "invalidate",
                        "scope": "all"})

    check("invalidate_scope_all", "request.unsupported_scope", bad_scope)

    def bad_scope2():
        m = CoherenceWritebackModel(cfg)
        s = m.open_session()
        s.load_request({"id": 1, "addr": 0x1000, "op": "flush",
                        "scope": "range"})

    check("flush_scope_range", "request.unsupported_scope", bad_scope2)

    def bad_requester():
        m = CoherenceWritebackModel(cfg)
        s = m.open_session()
        s.load_request({"id": 1, "addr": 0x1000, "op": "read",
                        "requester": 2})

    check("bad_requester", "request.bad_requester", bad_requester)

    def bad_addr():
        m = CoherenceWritebackModel(cfg)
        s = m.open_session()
        s.load_request({"id": 1, "addr": -1, "op": "read"})

    check("negative_addr", "request.bad_address", bad_addr)

    def queue_overflow():
        q = BoundedEventQueue(1)
        q.push(1, 0, "a", None)
        q.push(1, 0, "b", None)

    check("event_queue_overflow", "event_queue_full", queue_overflow)

    def driver_past_schedule():
        d = EventQueueDriver(4)
        d.advance()
        d.now = 5
        d.schedule(4, "past")

    check("driver_past_schedule", "event.bad_time", driver_past_schedule)

    def stale_exhausted():
        c = _coherence_scenario_config(data, stale_fill_retries=0)
        CoherenceWritebackModel(c).run(_stale_epoch_scenario(data))

    check("stale_epoch_exhausted", "stale_epoch_exhausted",
          stale_exhausted)

    return {"cases": cases, "ok": all(c["ok"] for c in cases)}


def validate_event_driver(data: dict) -> dict:
    cfg = _coherence_scenario_config(data)
    reqs = _coherence_scenario_requests()
    driver = CoherenceEventDriver(
        CoherenceWritebackModel(cfg, record_events=True), reqs)
    first = driver.step()
    stepped = 1 if first else 0
    res = driver.run()
    # Generic driver API ordering/deschedule/bounded-queue check.
    d = EventQueueDriver(8, record_trace=True)
    order = []
    h1 = d.schedule(10, "low_priority", priority=3,
                    callback=lambda ev: order.append("low"))
    h2 = d.schedule(10, "high_priority", priority=1,
                    callback=lambda ev: order.append("high"))
    d.schedule(10, "same_priority_later", priority=1,
               callback=lambda ev: order.append("later"))
    h_cancel = d.schedule(5, "cancelled", priority=0,
                          callback=lambda ev: order.append("cancelled"))
    cancelled = d.deschedule(h_cancel)
    dispatched = d.drain()
    driver_ok = (
        cancelled and not d.is_scheduled(h_cancel) and
        h1 != h2 and d.when(h2) is None and
        order == ["high", "later", "low"] and dispatched == 3
    )
    over = None
    try:
        d2 = EventQueueDriver(1)
        d2.schedule(1, "a")
        d2.schedule(1, "b")
    except CoherenceFault as exc:
        over = exc.code
    return {
        "model_responses": res["responses"],
        "model_requests": len(reqs),
        "stepped": stepped,
        "model_driver_ok": res["responses"] == len(reqs) and stepped == 1,
        "queue_driver_ok": driver_ok,
        "queue_order": order,
        "queue_overflow_code": over,
        "queue_overflow_ok": over == "event_queue_full",
        "trace_events": len(d.trace),
    }


def validate_coherence(data: dict) -> dict:
    scen = validate_coherence_scenario(data)
    stale = validate_stale_epoch(data)
    bp = validate_backpressure(data)
    faults = validate_fault_matrix(data)
    driver = validate_event_driver(data)
    recorded = validate_recorded_fixtures(data)
    return {
        "scenario": scen,
        "stale_epoch": stale,
        "backpressure": bp,
        "fault_matrix": faults,
        "event_driver": driver,
        "recorded_fixtures": recorded,
        "all_ok": bool(
            scen["order_ok"] and scen["causality_ok"] and
            scen["trace_pairs"] and scen["capacity_ok"] and
            scen["deterministic"] and scen["ctrl_active_ok"] and
            scen["dram_ok"] and scen["coherence_ok"] and
            stale["stale_epoch_ok"] and stale["stale_retry_fault_ok"] and
            stale["response_pairs_ok"] and
            bp["backpressure_ok"] and faults["ok"] and
            driver["model_driver_ok"] and driver["queue_driver_ok"] and
            driver["queue_overflow_ok"] and recorded["fixture_ok"]
        ),
    }


def validate_recorded_fixtures(data: dict) -> dict:
    obs = data["observations"]
    rc = obs.get("recorded_coherence_fixtures", {})
    mc = obs["mem_controller"]
    p = mc["params"]
    wb = None
    for row in mc["full_rtl"]:
        if row.get("name") == "l2_wbstore":
            wb = row
            break
    rows_serial = rc.get("l2_random_serial", [])
    rows_pipe = rc.get("l2_random_pipe", [])
    checks = {
        "l2_default_cycles": rc.get("l2_default_cycles") == 1064,
        "l2_sector_random_cycles": rc.get("l2_sector_random_cycles") == 1615,
        "l2_sector_random_rounds": rc.get("l2_sector_random_rounds") == 60,
        "random_serial_rows": len(rows_serial) == 4 and all(
            int(r["cycles"]) > 0 for r in rows_serial),
        "random_pipe_rows": len(rows_pipe) == 5 and all(
            int(r["cycles"]) > 0 for r in rows_pipe),
        "l2_wbstore_present": wb is not None,
        "l2_wbstore_controller": (
            wb is not None and
            int(rc.get("l2_wbstore_write_grants", -1)) ==
            int(wb["write_grants"]) and
            int(rc.get("l2_wbstore_row_hits", -1)) == int(wb["row_hits"]) and
            int(rc.get("l2_wbstore_row_misses", -1)) ==
            int(wb["row_misses"]) and
            int(rc.get("l2_wbstore_active_cycles", -1)) ==
            int(wb["active_cycles"]) and
            timing_v5.memctl_active_cycles(
                int(wb["row_hits"]), int(wb["row_misses"]), p) ==
            int(wb["active_cycles"])),
    }
    return {"checks": checks, "fixture_ok": all(checks.values()),
            "l2_wbstore": wb, "recorded": rc}


def validate_l2_and_controller(data: dict) -> tuple[dict, dict]:
    obs = data["observations"]
    p = data["parameters"]
    burst = obs["l2_event_burst"]
    l2 = timing_v5.validate_l2_event(burst, p, burst["fit_split"])
    mc = timing_v5.validate_mem_controller(obs["mem_controller"],
                                           obs["mem_controller"]["params"])
    return l2, mc


def validate_all(data: dict) -> dict:
    l2, mc = validate_l2_and_controller(data)
    return {
        "model_version": data["model_version"],
        "l2_event_burst": l2,
        "mem_controller": mc,
        "coherence": validate_coherence(data),
        "recorded_fixtures": validate_recorded_fixtures(data),
    }


def check_budgets(validation: dict, budgets: dict) -> list[str]:
    failures = []
    l2 = validation["l2_event_burst"]
    b = budgets["l2_event_burst"]
    if b.get("peak_exact", True) and not l2["peak_ok"]:
        failures.append("l2_event_burst: peak outstanding mismatch")
    for key in ("fit", "holdout"):
        if l2[key]["mape_pct"] > float(b[f"{key}_mape_pct"]):
            failures.append(
                f"l2_event_burst {key} MAPE "
                f"{l2[key]['mape_pct']:.2f}% > {b[f'{key}_mape_pct']}%")
        if abs(l2[key]["worst_pct"]) > float(b["worst_pct"]):
            failures.append(
                f"l2_event_burst {key} worst "
                f"{l2[key]['worst_pct']:+.2f}% > +/-{b['worst_pct']}%")
    mc = validation["mem_controller"]
    if budgets["mem_controller"]["exact"] and not mc["all_exact"]:
        failures.append("mem_controller: an exact check failed")
    rf = validation["recorded_fixtures"]
    if budgets.get("recorded_fixtures", {}).get("check", True) and \
            not rf["fixture_ok"]:
        failures.append("recorded_coherence_fixtures: mismatch")
    coh = validation["coherence"]
    cb = budgets["coherence_contract"]
    scen = coh["scenario"]
    mapping = [
        ("trace_pairs", scen["trace_pairs"]),
        ("causality_ok", scen["causality_ok"]),
        ("order_ok", scen["order_ok"]),
        ("capacity_ok", scen["capacity_ok"]),
        ("deterministic", scen["deterministic"]),
        ("ctrl_active_ok", scen["ctrl_active_ok"]),
        ("dram_ok", scen["dram_ok"]),
        ("coherence_ok", scen["coherence_ok"]),
        ("stale_epoch_ok", coh["stale_epoch"]["stale_epoch_ok"]),
        ("stale_retry_fault_ok",
         coh["stale_epoch"]["stale_retry_fault_ok"]),
        ("backpressure_ok", coh["backpressure"]["backpressure_ok"]),
        ("fault_matrix_ok", coh["fault_matrix"]["ok"]),
        ("event_driver_ok",
         coh["event_driver"]["model_driver_ok"] and
         coh["event_driver"]["queue_driver_ok"] and
         coh["event_driver"]["queue_overflow_ok"]),
        ("recorded_fixture_ok", coh["recorded_fixtures"]["fixture_ok"]),
    ]
    for key, ok in mapping:
        if cb.get(key, True) and not ok:
            failures.append(f"coherence: {key} failed")
    return failures


def print_report(validation: dict) -> None:
    print(f"model: {validation['model_version']}")
    l2 = validation["l2_event_burst"]
    print("\n== Inherited v5 L2 event fit/held-out (recorded RTL rows) ==")
    print(f"fit MAPE {l2['fit']['mape_pct']:.2f}% worst "
          f"{l2['fit']['worst_pct']:+.2f}% | held-out MAPE "
          f"{l2['holdout']['mape_pct']:.2f}% worst "
          f"{l2['holdout']['worst_pct']:+.2f}% | "
          f"peak_ok={l2['peak_ok']}")
    mc = validation["mem_controller"]
    print(f"controller contract exact={mc['all_exact']} "
          f"(rows={len(mc['rows']) + len(mc['event_rows'])})")
    rf = validation["recorded_fixtures"]
    print(f"recorded coherence fixtures ok={rf['fixture_ok']}")
    coh = validation["coherence"]
    sc = coh["scenario"]
    m = sc["metrics"]
    print("\n== Coherence/write-back scenario (synthetic, not RTL) ==")
    print(f"cycles={sc['cycles']} responses={m['responses']} "
          f"trace_events={sc['trace_events']}")
    print(f"L1 hits/misses={m['l1_hits']}/{m['l1_misses']} "
          f"writebacks={m['l1_writebacks']} "
          f"wb_bytes={m['l1_writeback_bytes']} "
          f"snoops_start/ack={m['snoop_started']}/{m['snoop_acked']}")
    print(f"L2 hits/misses={m['l2_hits']}/{m['l2_misses']} "
          f"mem_wb_issue/complete={m['l2_mem_wb_issue']}/"
          f"{m['l2_mem_wb_complete']} "
          f"mem_wb_bytes={m['l2_mem_wb_bytes']} "
          f"stale_drops={m['stale_fill_dropped']} "
          f"invalidations={m['invalidations']} flushes={m['flushes']}")
    print(f"queues l1_wb_peak={m['l1_wb_peak']} "
          f"l2_wb_peak={m['l2_wb_peak']} snoop_peak={m['snoop_peak']} "
          f"l2_peak_out={m['l2_peak_outstanding']} "
          f"ctrl_max_queue={m['ctrl_max_queue']} "
          f"dram_peak={m['dram_peak_inflight']}")
    print(f"order_ok={sc['order_ok']} causality_ok={sc['causality_ok']} "
          f"trace_pairs={sc['trace_pairs']} "
          f"capacity_ok={sc['capacity_ok']} "
          f"deterministic={sc['deterministic']} "
          f"coherence_ok={sc['coherence_ok']}")
    st = coh["stale_epoch"]
    print("\n== Stale-epoch race (synthetic, not RTL) ==")
    print(f"cycles={st['cycles']} drops={st['stale_epoch_drops']} "
          f"retries={st['stale_epoch_retries']} "
          f"stale_epoch_ok={st['stale_epoch_ok']} "
          f"retry_fault={st['stale_retry_fault']}")
    bp = coh["backpressure"]
    print("\n== Backpressure direction (synthetic, not RTL) ==")
    print(f"base_cycles={bp['base_cycles']} "
          f"tight_cycles={bp['tight_cycles']} "
          f"backpressure_events={bp['backpressure_events']} "
          f"backpressure_ok={bp['backpressure_ok']}")
    fm = coh["fault_matrix"]
    print(f"\nfault matrix {sum(1 for c in fm['cases'] if c['ok'])}/"
          f"{len(fm['cases'])} ok")
    ed = coh["event_driver"]
    print(f"event driver model_ok={ed['model_driver_ok']} "
          f"queue_ok={ed['queue_driver_ok']} "
          f"overflow_ok={ed['queue_overflow_ok']} "
          f"order={ed['queue_order']}")
    print(f"all_ok={coh['all_ok']}")


def load_baseline(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("model_version") != MODEL_VERSION:
        raise ValueError(
            f"unexpected model_version {data.get('model_version')}")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--out", default="",
                    help="write recomputed v5 timing fit as JSON")
    args = ap.parse_args(argv)
    data = load_baseline(args.baseline)
    fitted = fit_parameters(data["observations"])
    mismatches = compare_parameters(data["parameters"], fitted)
    print("== checked-in parameter verification ==")
    if mismatches:
        for msg in mismatches:
            print(f"MISMATCH: {msg}")
    else:
        print("PASS: every checked-in parameter matches the recomputed fit")
    validation = validate_all(data)
    print_report(validation)
    failures = check_budgets(validation, data["budgets"])
    if not args.strict and mismatches:
        failures.extend(f"parameter: {m}" for m in mismatches)
    print()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "model_version": MODEL_VERSION,
            "parameters": fitted,
        }, indent=2) + "\n", encoding="utf-8")
    print("PASS: g8timing-v5-coherence validation within budgets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
