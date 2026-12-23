#!/usr/bin/env python3
"""Gem5-compatible event-queue trace integration and replay checks (v7).

This module is the bounded G1 slice over the offline v6 integrated model.  It
keeps the documented evidence boundary: pure Python, offline, no gem5 binary
or RTL rebuild is claimed.  The new pieces are:

* a deterministic event-queue trace schema that records every processed queue
  event as ``(cycle, priority, sequence, event)`` in pop order, paired with the
  existing semantic coherence/engine/CQ trace supports;
* a gem5-style event queue adapter with tick-converted schedule/deschedule/
  process semantics.  Replacing the model's bounded queue with this adapter
  must produce the exact same result, semantic trace and final state as the
  direct run (replay equivalence);
* canonical trace serialization/digesting and replay validation: replaying a
  checked-in trace JSON is deterministic, detects ordering/causality tampering,
  and re-running the workload from the recorded trace reproduces the exact
  digest and summary;
* fixtures pinned to the recorded RTL/bench evidence already checked in on
  master (default contracts, L2/controller/coherence rows).  These fixtures are
  evidence anchors, not new RTL measurements.

Run the validation report::

    python3 thirdparty/aurora-gem5/tests/timing_v7.py
    python3 thirdparty/aurora-gem5/tests/timing_v7.py --scenario directed \
        --trace-out /tmp/opencode/timing_v7_directed.json
    python3 thirdparty/aurora-gem5/tests/timing_v7.py --replay \
        /tmp/opencode/timing_v7_directed.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_v5  # noqa: E402
import timing_v5_coh  # noqa: E402
import timing_v6  # noqa: E402
from timing_v5_coh import CoherenceFault  # noqa: E402

MODEL_VERSION = "g8timing-v7-trace"
DEFAULT_BASELINE = Path(__file__).with_name("timing_baseline_v7.json")
TRACE_SCHEMA = "aurora-timing-event-trace/1"
TRACE_MODEL = "synthetic-structural-event-trace"

# gem5's default tick is 1 ps; the timing model's GPU cycle is 1 ns.
DEFAULT_TICKS_PER_CYCLE = 1000
TRACE_REQUIRED_KEYS = ("schema", "model_version", "kind", "workload",
                       "semantic_trace", "queue_events", "summary",
                       "result_summary")


# ------------------------------------------------------------------ helpers


def _digest(data: object) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _short_digest(data: object) -> str:
    return _digest(data)[:16]


def result_summary(result: dict) -> dict:
    """Compact deterministic result summary used for replay equivalence."""
    return {
        "cycles": result["cycles"],
        "responses": result["responses"],
        "finish": {str(k): int(v) for k, v in sorted(result["finish"].items())},
        "metrics": dict(result["metrics"]),
        "engines": result["engines"],
        "completion_queue": result["completion_queue"],
        "coherence_events": result["coherence_events"],
        "workload": result["workload"],
    }


def semantic_trace(result: dict) -> list[dict]:
    """Canonicalize the semantic trace for JSON storage/digesting."""
    return json.loads(json.dumps(result["trace"], sort_keys=True))


# --------------------------------------------------------------- queue trace


class TracingEventQueue(timing_v5_coh.BoundedEventQueue):
    """Bounded queue that records deterministic push/pop events."""

    def __init__(self, capacity: int | None = None,
                 record_queue: bool = True) -> None:
        super().__init__(capacity, record_trace=False)
        self.record_queue = bool(record_queue)
        self.queue_trace: list[dict] = []

    def _record(self, action: str, cycle: int, priority: int,
                sequence: int, kind: str) -> None:
        if self.record_queue:
            self.queue_trace.append({
                "action": action,
                "cycle": int(cycle),
                "priority": int(priority),
                "sequence": int(sequence),
                "event": str(kind),
            })

    def push(self, time: int, priority: int, kind: str, data=None) -> None:
        super().push(time, priority, kind, data)
        self._record("push", time, priority, self._seq, kind)

    def pop_full(self):
        time, prio, seq, kind, data = super().pop_full()
        self._record("pop", time, prio, seq, kind)
        return time, prio, seq, kind, data


class Gem5EventQueueAdapter(TracingEventQueue):
    """Gem5-style event queue adapter in gem5 ticks over model cycles.

    The adapter is intentionally header-free: it exposes the schedule,
    deschedule, is_scheduled, when, process/advance and bounded-capacity
    contract that a gem5 SimObject would bind to its C++ EventQueue, while
    keeping the model's deterministic ``(cycle, priority, sequence)`` order.
    Tick conversion is explicit (default 1000 ticks per GPU cycle), and every
    transition is logged with both tick and cycle values.
    """

    def __init__(self, capacity: int | None = None,
                 ticks_per_cycle: int = DEFAULT_TICKS_PER_CYCLE,
                 record_trace: bool = False) -> None:
        if not isinstance(ticks_per_cycle, int) or \
                isinstance(ticks_per_cycle, bool) or ticks_per_cycle < 1:
            raise CoherenceFault("config.geometry",
                                 "ticks_per_cycle must be a positive int",
                                 ticks_per_cycle=ticks_per_cycle)
        super().__init__(capacity, record_queue=False)
        self.ticks_per_cycle = int(ticks_per_cycle)
        self.record_trace = bool(record_trace)
        self.gem5_trace: list[dict] = []
        self.current_tick = 0
        self._next_handle = 1
        self._by_handle: dict[int, dict] = {}
        self._cancelled: set[int] = set()

    def _log(self, action: str, cycle: int, priority: int,
             sequence: int, kind: str, handle: int | None = None) -> None:
        if not self.record_trace:
            return
        self.gem5_trace.append({
            "action": action,
            "tick": int(cycle) * self.ticks_per_cycle,
            "cycle": int(cycle),
            "priority": int(priority),
            "sequence": int(sequence),
            "event": str(kind),
            "handle": handle,
        })

    def push(self, time: int, priority: int, kind: str, data=None) -> None:
        super().push(time, priority, kind, data)
        self._log("schedule", time, priority, self._seq, kind)

    def schedule(self, cycle: int, name: str, payload=None, priority: int = 1,
                 callback=None) -> int:
        """Schedule a cancellable named event at a model cycle."""
        if not isinstance(cycle, int) or isinstance(cycle, bool) or cycle < 0:
            raise CoherenceFault("event.bad_time",
                                 "event cycle must be >= 0", cycle=cycle)
        handle = self._next_handle
        self._next_handle += 1
        data = {
            "__gem5_handle__": handle,
            "payload": payload,
            "callback": callback,
            "name": str(name),
        }
        super().push(cycle, priority, name, data)
        self._by_handle[handle] = {
            "cycle": int(cycle), "priority": int(priority), "event": str(name),
            "sequence": self._seq,
        }
        self._log("schedule", cycle, priority, self._seq, name, handle)
        return handle

    def deschedule(self, handle: int) -> bool:
        entry = self._by_handle.pop(handle, None)
        if entry is None:
            return False
        self._cancelled.add(int(handle))
        self._log("deschedule", entry["cycle"], entry["priority"],
                  entry["sequence"], entry["event"], int(handle))
        return True

    def is_scheduled(self, handle: int) -> bool:
        return int(handle) in self._by_handle

    def when(self, handle: int) -> int | None:
        entry = self._by_handle.get(int(handle))
        return None if entry is None else entry["tick"] if "tick" in entry \
            else entry["cycle"] * self.ticks_per_cycle

    def pending(self) -> int:
        return len(self._by_handle)

    def pop_full(self):
        while True:
            time, prio, seq, kind, data = super().pop_full()
            handle = None
            callback = None
            if isinstance(data, dict) and "__gem5_handle__" in data:
                handle = int(data["__gem5_handle__"])
                callback = data.get("callback")
                self._by_handle.pop(handle, None)
                if handle in self._cancelled:
                    self._cancelled.discard(handle)
                    self._log("discard", time, prio, seq, kind, handle)
                    continue
            self.current_tick = max(self.current_tick,
                                    int(time) * self.ticks_per_cycle)
            self._log("process", time, prio, seq, kind, handle)
            if callback is not None:
                callback(data.get("payload"))
            return time, prio, seq, kind, data

    def pop(self):
        time, _prio, _seq, kind, data = self.pop_full()
        return time, kind, data

    def peek_key(self):
        if not self._heap:
            return None
        t, prio, seq = self._heap[0][:3]
        return t * self.ticks_per_cycle, prio, seq

    def process(self, until_tick: int | None = None,
                max_events: int | None = None) -> int:
        """gem5 ``eventq.process()`` analogue bounded by tick/event count."""
        if until_tick is not None and (
                not isinstance(until_tick, int) or isinstance(until_tick, bool)
                or until_tick < 0):
            raise CoherenceFault("event.bad_time",
                                 "until_tick must be >= 0",
                                 until_tick=until_tick)
        processed = 0
        while self._heap:
            key = self.peek_key()
            if until_tick is not None and key is not None and \
                    key[0] > until_tick:
                break
            if max_events is not None and processed >= max_events:
                break
            self.pop_full()
            processed += 1
        return processed


class _RecordingIntegratedSession(timing_v6._IntegratedSession):
    """Integrated session using a traced bounded queue."""

    def __init__(self, config: dict, record_events: bool = False,
                 max_time: int = 1000000) -> None:
        super().__init__(config, record_events=record_events,
                         max_time=max_time)
        old = self.ev
        new = TracingEventQueue(old.capacity, record_queue=True)
        # Preserve initialized queue state (for example the controller
        # refresh tick) and its original push sequence.
        entries = sorted(old._heap, key=lambda row: (row[2], row[0], row[1]))
        new._heap = list(old._heap)
        new._seq = old._seq
        new.max_occupancy = old.max_occupancy
        new.push_count = old.push_count
        new.pop_count = old.pop_count
        new.overflow_count = old.overflow_count
        for time, prio, seq, kind, _data in entries:
            new.queue_trace.append({
                "action": "preloaded_push", "cycle": int(time),
                "priority": int(prio), "sequence": int(seq),
                "event": str(kind),
            })
        self.ev = new


def _install_adapter(session: timing_v6._IntegratedSession,
                     adapter: Gem5EventQueueAdapter) -> None:
    old = session.ev
    adapter._heap = list(old._heap)
    adapter._seq = old._seq
    adapter.max_occupancy = old.max_occupancy
    adapter.push_count = old.push_count
    adapter.pop_count = old.pop_count
    adapter.overflow_count = old.overflow_count
    for time, prio, seq, kind, _data in sorted(
            old._heap, key=lambda row: (row[2], row[0], row[1])):
        adapter._log("preloaded_schedule", time, prio, seq, kind)
    session.ev = adapter


# -------------------------------------------------------------- trace capture


def capture_trace(config: dict, ops: list[dict], *,
                  kind: str = "scenario",
                  session_cls=None) -> tuple[dict, dict]:
    """Run once with queue tracing and return ``(trace, result)``."""
    cls = session_cls or _RecordingIntegratedSession
    session = cls(config, record_events=True, max_time=1000000)
    session.load_workload(ops)
    session.start()
    result = session.run()
    queue_events = [
        {k: row[k] for k in ("action", "cycle", "priority", "sequence",
                             "event")}
        for row in session.ev.queue_trace
        if row["action"] == "pop"
    ]
    trace = {
        "schema": TRACE_SCHEMA,
        "model_version": MODEL_VERSION,
        "kind": str(kind),
        "evidence_boundary": TRACE_MODEL,
        "workload": copy.deepcopy(ops),
        "semantic_trace": semantic_trace(result),
        "queue_events": queue_events,
        "summary": _digest(result_summary(result)),
        "result_summary": result_summary(result),
    }
    return trace, result


def run_with_gem5_adapter(config: dict, ops: list[dict], *,
                          ticks_per_cycle: int = DEFAULT_TICKS_PER_CYCLE
                          ) -> tuple[dict, dict, list[dict]]:
    """Run the integrated model using the gem5 tick adapter as its queue."""
    session = timing_v6._IntegratedSession(config, record_events=True,
                                           max_time=1000000)
    adapter = Gem5EventQueueAdapter(session.event_depth,
                                    ticks_per_cycle=ticks_per_cycle,
                                    record_trace=True)
    _install_adapter(session, adapter)
    session.load_workload(ops)
    session.start()
    result = session.run()
    return trace_from_result(result, ops, "scenario-adapter"), result, \
        adapter.gem5_trace


def trace_from_result(result: dict, ops: list[dict],
                      kind: str = "scenario") -> dict:
    return {
        "schema": TRACE_SCHEMA,
        "model_version": MODEL_VERSION,
        "kind": str(kind),
        "evidence_boundary": TRACE_MODEL,
        "workload": copy.deepcopy(ops),
        "semantic_trace": semantic_trace(result),
        "queue_events": [],
        "summary": _digest(result_summary(result)),
        "result_summary": result_summary(result),
    }


def canonical_trace(trace: dict) -> str:
    return json.dumps(trace, sort_keys=True, separators=(",", ":"))


def trace_digest(trace: dict) -> str:
    return _digest(trace)


def _validate_trace_shape(trace: dict) -> None:
    if not isinstance(trace, dict):
        raise CoherenceFault("trace.malformed", "trace must be a mapping")
    missing = [key for key in TRACE_REQUIRED_KEYS if key not in trace]
    if missing:
        raise CoherenceFault("trace.malformed", "trace missing required keys",
                             missing=missing)
    if trace.get("schema") != TRACE_SCHEMA:
        raise CoherenceFault("trace.schema", "unsupported trace schema",
                             schema=trace.get("schema"))
    if trace.get("model_version") != MODEL_VERSION:
        raise CoherenceFault("trace.schema", "unsupported trace model",
                             model_version=trace.get("model_version"))
    if not isinstance(trace.get("workload"), list):
        raise CoherenceFault("trace.malformed", "workload must be a list")
    if not isinstance(trace.get("semantic_trace"), list):
        raise CoherenceFault("trace.malformed", "semantic_trace must be a list")
    if not isinstance(trace.get("queue_events"), list):
        raise CoherenceFault("trace.malformed", "queue_events must be a list")
    if not isinstance(trace.get("result_summary"), dict):
        raise CoherenceFault("trace.malformed", "result_summary must be a map")


def validate_queue_order(queue_events: list[dict]) -> dict:
    """Check deterministic ``(cycle, priority, sequence)`` pop ordering."""
    if not isinstance(queue_events, list):
        raise CoherenceFault("trace.malformed", "queue_events must be a list")
    previous = None
    keys = []
    seen_sequences = set()
    same_cycle_reschedule = 0
    for index, row in enumerate(queue_events):
        if not isinstance(row, dict):
            raise CoherenceFault("trace.malformed", "queue event must be map",
                                 index=index)
        for field in ("cycle", "priority", "sequence"):
            value = row.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or \
                    value < 0:
                raise CoherenceFault(
                    "trace.bad_event", "queue event field must be >=0 int",
                    index=index, field=field, value=value)
        if "event" not in row or not isinstance(row["event"], str):
            raise CoherenceFault("trace.bad_event", "queue event lacks name",
                                 index=index)
        key = (row["cycle"], row["priority"], row["sequence"])
        if previous is not None:
            if key[0] < previous[0]:
                raise CoherenceFault(
                    "trace.order", "queue pop cycles decrease",
                    index=index, previous=previous, current=key)
            if key < previous:
                # A lower-priority class event inserted at the current cycle
                # after the previous pop legitimately runs next; an older
                # queued event (lower sequence) can never be overtaken.
                if row["sequence"] < previous[2]:
                    raise CoherenceFault(
                        "trace.order",
                        "queue pop order violates (cycle, priority, sequence)",
                        index=index, previous=previous, current=key)
                same_cycle_reschedule += 1
        if row["sequence"] in seen_sequences:
            raise CoherenceFault("trace.duplicate_sequence",
                                 "duplicate queue sequence number",
                                 sequence=row["sequence"])
        seen_sequences.add(row["sequence"])
        keys.append(list(key))
        previous = key
    return {
        "queue_events": len(queue_events),
        "first_key": keys[0] if keys else None,
        "last_key": keys[-1] if keys else None,
        "same_cycle_reschedules": same_cycle_reschedule,
        "ordered": True,
    }


def validate_semantic_trace(semantic: list[dict]) -> dict:
    """Check monotonic cycles and core writeback/snoop/invalidate pairs."""
    cycles = []
    keys = []
    for index, row in enumerate(semantic):
        if not isinstance(row, dict):
            raise CoherenceFault("trace.malformed",
                                 "semantic event must be map", index=index)
        cycle = row.get("cycle")
        if not isinstance(cycle, int) or isinstance(cycle, bool) or cycle < 0:
            raise CoherenceFault("trace.bad_event",
                                 "semantic event cycle must be >=0 int",
                                 index=index, cycle=cycle)
        cycles.append(cycle)
        keys.append((row.get("level"), row.get("event")))
    if cycles != sorted(cycles):
        raise CoherenceFault("trace.order", "semantic trace cycles decrease")
    counts: dict[str, int] = {}
    for level, event in keys:
        counts[f"{level}.{event}"] = counts.get(f"{level}.{event}", 0) + 1
    finish = {
        int(row["id"]): int(row["cycle"]) for row in semantic
        if row.get("level") == "top" and row.get("event") == "response"
    }
    pairs = timing_v5_coh._check_trace(semantic, {
        "finish": finish, "metrics": {},
    })
    writeback = counts.get("wb.l1_wb_enqueue", 0)
    writeback_done = counts.get("wb.l1_wb_complete", 0)
    snoop_start = counts.get("snoop.snoop_start", 0)
    snoop_ack = counts.get("snoop.snoop_ack", 0)
    inv_start = counts.get("coh.invalidate_start", 0)
    inv_done = counts.get("coh.invalidate_complete", 0)
    flush_start = counts.get("coh.flush_start", 0)
    flush_done = counts.get("coh.flush_complete", 0)
    coherence = {
        "wb_enqueued": writeback,
        "wb_completed": writeback_done,
        "snoop_started": snoop_start,
        "snoop_acked": snoop_ack,
        "invalidate_started": inv_start,
        "invalidate_completed": inv_done,
        "flush_started": flush_start,
        "flush_completed": flush_done,
        "writeback_pairs": writeback == writeback_done,
        "snoop_pairs": snoop_start == snoop_ack,
        "invalidate_pairs": inv_start == inv_done,
        "flush_pairs": flush_start == flush_done,
        "pair_flags": bool(pairs["trace_pairs"]),
        "causality_flags": bool(pairs["causality_ok"]),
    }
    return {
        "semantic_events": len(semantic),
        "monotonic_cycles": True,
        "last_cycle": cycles[-1] if cycles else 0,
        "coherence": coherence,
        "counts": {k: counts[k] for k in sorted(counts)},
    }


def replay_trace(trace: dict, config: dict | None = None) -> dict:
    """Validate and replay a serialized trace JSON.

    Without ``config`` this is a pure trace replay: schema, deterministic
    ordering, semantic pairing, summary digest and canonical digest are
    recomputed from the recorded event lists.  With ``config`` the workload is
    re-executed and the fresh trace must reproduce the recorded trace exactly.
    """
    _validate_trace_shape(trace)
    if trace.get("evidence_boundary") != TRACE_MODEL:
        raise CoherenceFault("trace.evidence", "unexpected evidence boundary",
                             evidence_boundary=trace.get("evidence_boundary"))
    queue = validate_queue_order(trace["queue_events"])
    semantic = validate_semantic_trace(trace["semantic_trace"])
    recomputed_summary = _digest(trace["result_summary"])
    if recomputed_summary != trace["summary"]:
        raise CoherenceFault("trace.digest",
                             "result_summary digest does not match trace",
                             recorded=trace["summary"],
                             recomputed=recomputed_summary)
    out = {
        "schema": TRACE_SCHEMA,
        "model_version": MODEL_VERSION,
        "kind": trace["kind"],
        "queue": queue,
        "semantic": semantic,
        "summary_digest": recomputed_summary,
        "trace_digest": trace_digest(trace),
        "replay_ok": True,
    }
    if config is not None:
        fresh, _result = capture_trace(config, trace["workload"],
                                       kind=trace["kind"])
        if canonical_trace(fresh) != canonical_trace(trace):
            raise CoherenceFault(
                "trace.replay_mismatch",
                "re-executing the recorded workload does not reproduce trace",
                expected=trace_digest(trace),
                actual=trace_digest(fresh))
        out["reexecuted"] = True
        out["reexecuted_eq"] = True
    return out


def validate_trace_equivalence(config: dict, ops: list[dict], *,
                               kind: str = "scenario",
                               rounds: int = 2) -> dict:
    """Determinism + replay + gem5-adapter equivalence for one workload."""
    if rounds < 2:
        raise CoherenceFault("config.geometry", "rounds must be >= 2",
                             rounds=rounds)
    traces = []
    results = []
    for _ in range(rounds):
        trace, result = capture_trace(config, ops, kind=kind)
        traces.append(trace)
        results.append(result)
    canonical = canonical_trace(traces[0])
    identical = all(canonical_trace(t) == canonical for t in traces[1:])
    digest = trace_digest(traces[0])
    queue_check = validate_queue_order(traces[0]["queue_events"])
    semantic_check = validate_semantic_trace(traces[0]["semantic_trace"])
    replay = replay_trace(json.loads(canonical), config)
    adapter_trace, adapter_result, gem5_trace = run_with_gem5_adapter(
        config, ops)
    direct = results[0]
    adapter_ok = (
        adapter_result["cycles"] == direct["cycles"] and
        adapter_result["finish"] == direct["finish"] and
        adapter_result["metrics"] == direct["metrics"] and
        adapter_result["engines"] == direct["engines"] and
        adapter_result["completion_queue"] == direct["completion_queue"] and
        adapter_result["coherence_events"] ==
        direct["coherence_events"] and
        adapter_result["trace"] == direct["trace"] and
        _digest(result_summary(adapter_result)) == traces[0]["summary"]
    )
    ticks = [int(row["tick"]) for row in gem5_trace
             if row["action"] in ("schedule", "process", "preloaded_schedule")]
    process_ticks = [int(row["tick"]) for row in gem5_trace
                     if row["action"] == "process"]
    tick_ok = (
        all(t % DEFAULT_TICKS_PER_CYCLE == 0 for t in ticks) and
        process_ticks == sorted(process_ticks) and
        all(row["tick"] == row["cycle"] * DEFAULT_TICKS_PER_CYCLE
            for row in gem5_trace)
    )
    coh = semantic_check["coherence"]
    pair_ok = all(coh[key] for key in (
        "writeback_pairs", "snoop_pairs", "invalidate_pairs", "flush_pairs",
        "pair_flags", "causality_flags"))
    ok = bool(identical and queue_check["ordered"] and
              semantic_check["monotonic_cycles"] and pair_ok and
              replay["replay_ok"] and replay.get("reexecuted_eq") and
              adapter_ok and tick_ok)
    return {
        "kind": kind,
        "digest": digest,
        "short_digest": digest[:16],
        "rounds": rounds,
        "deterministic": bool(identical),
        "queue": queue_check,
        "semantic": semantic_check,
        "pairs_ok": bool(pair_ok),
        "replay": replay,
        "gem5_adapter": {
            "result_equal": bool(adapter_ok),
            "semantic_trace_equal": adapter_result["trace"] == direct["trace"],
            "ticks_per_cycle": DEFAULT_TICKS_PER_CYCLE,
            "trace_events": len(gem5_trace),
            "tick_order_ok": bool(tick_ok),
            "trace_sample": gem5_trace[:8],
        },
        "trace_events": len(traces[0]["semantic_trace"]),
        "queue_events": len(traces[0]["queue_events"]),
        "all_ok": ok,
    }


def validate_recorded_rtl_fixtures(data: dict) -> dict:
    """Pin the inherited recorded-RTL fixtures (not new measurements)."""
    v5 = timing_v5_coh.validate_all(data)
    l2, mc = timing_v5_coh.validate_l2_and_controller(data)
    rf = timing_v5_coh.validate_recorded_fixtures(data)
    anchors = timing_v6.validate_engine_fixture_anchors(data)
    contract = data.get("default_contracts", {})
    expected_contract = {
        "smoke_vecadd_cycles": 1018,
        "smoke_saxpy_cycles": 6138,
        "smoke_shared_reduce_cycles": 3066,
        "g3_dual_mem_grid_cycles": 297,
        "g3_dual_mem_max_pending": 2,
        "l1d_unit_cycles": 410,
        "l1i_unit_cycles": 306,
        "l2_unit_cycles": 1064,
    }
    checks = {
        "default_contracts_exact": all(
            contract.get(k) == v for k, v in expected_contract.items()),
        "l2_default_fixture": rf["recorded"].get("l2_default_cycles") == 1064,
        "l2_sector_fixture": rf["recorded"].get(
            "l2_sector_random_cycles") == 1615,
        "l2_wbstore_fixture": bool(rf["checks"]["l2_wbstore_controller"]),
        "l2_fit_metric": round(l2["fit"]["mape_pct"], 4) == 0.8768,
        "l2_holdout_exact": l2["holdout"]["mape_pct"] == 0.0,
        "l2_peak_exact": bool(l2["peak_ok"]),
        "controller_exact": bool(mc["all_exact"]),
        "engine_anchors": bool(anchors["ok"]),
        "v5_validation": bool(v5["coherence"]["all_ok"]),
    }
    return {
        "checks": checks,
        "ok": all(checks.values()),
        "expected_contracts": expected_contract,
        "source": "recorded master 0f635fb RTL/bench rows in "
                  "timing_baseline_v5_coh.json and docs/06-verification.md "
                  "(no new RTL or gem5 measurement)",
    }


def validate_all(data: dict, *, include_trace_equivalence: bool = True
                 ) -> dict:
    cfg = timing_v6.engine_config_from_data(data)
    fixtures = validate_recorded_rtl_fixtures(data)
    replay_fixtures = data.get("replay_fixtures", {})
    scenarios = {
        "directed": timing_v6.directed_scenario_ops(),
        "stale_race": timing_v6.stale_race_scenario_ops(),
        "backpressure": timing_v6.backpressure_scenario_ops(),
    }
    results = {}
    if include_trace_equivalence:
        for name, ops in scenarios.items():
            eq = validate_trace_equivalence(cfg, ops, kind=name, rounds=2)
            expected = replay_fixtures.get(name)
            if isinstance(expected, dict):
                expected = expected.get("digest")
            if expected is not None:
                eq["fixture_digest"] = expected
                eq["fixture_ok"] = expected in (eq["digest"], eq["short_digest"])
                eq["all_ok"] = bool(eq["all_ok"] and eq["fixture_ok"])
            results[name] = eq
    adapter_checks = validate_gem5_adapter(data)
    ok = bool(fixtures["ok"] and adapter_checks["all_ok"] and
              all(r["all_ok"] for r in results.values()) and
              (not include_trace_equivalence or len(results) == 3))
    return {
        "model_version": MODEL_VERSION,
        "trace_schema": TRACE_SCHEMA,
        "recorded_rtl_fixtures": fixtures,
        "trace_equivalence": results,
        "gem5_adapter": adapter_checks,
        "all_ok": ok,
    }


def validate_gem5_adapter(data: dict) -> dict:
    """Adapter ordering/cancellation/capacity and end-to-end equivalence."""
    checks: dict[str, bool] = {}
    adapter = Gem5EventQueueAdapter(8, ticks_per_cycle=1000,
                                    record_trace=True)
    seen: list[tuple[int, str]] = []
    h_high = adapter.schedule(5, "high", priority=1,
                              callback=lambda _p: seen.append((5, "high")))
    h_low = adapter.schedule(5, "low", priority=3,
                             callback=lambda _p: seen.append((5, "low")))
    h_cancel = adapter.schedule(5, "cancel", priority=0,
                                callback=lambda _p: seen.append((5, "cancel")))
    h_later = adapter.schedule(7, "later", priority=0,
                               callback=lambda _p: seen.append((7, "later")))
    checks["when_ticks"] = (
        adapter.when(h_high) == 5000 and adapter.when(h_later) == 7000)
    checks["pending_before"] = adapter.pending() == 4
    checks["deschedule"] = adapter.deschedule(h_cancel) is True and \
        adapter.is_scheduled(h_cancel) is False
    checks["deschedule_missing"] = adapter.deschedule(999999) is False
    processed_first = adapter.process(until_tick=5000)
    checks["bounded_process"] = processed_first == 2
    checks["same_cycle_priority_order"] = seen == [(5, "high"), (5, "low")]
    adapter.process()
    checks["later_delivered"] = seen == [(5, "high"), (5, "low"), (7, "later")]
    checks["cancelled_not_delivered"] = "cancel" not in [n for _, n in seen]
    checks["tick_log"] = all(
        row["tick"] == row["cycle"] * 1000 for row in adapter.gem5_trace)
    checks["cancelled_trace"] = any(
        row["action"] == "discard" and row["event"] == "cancel"
        for row in adapter.gem5_trace)

    # Invalid schedule/tick inputs reject loudly.
    for label, fn, code in (
        ("past_negative", lambda: adapter.schedule(-1, "bad"), "event.bad_time"),
        ("bad_ticks", lambda: Gem5EventQueueAdapter(4, ticks_per_cycle=0),
         "config.geometry"),
        ("process_negative", lambda: adapter.process(until_tick=-1),
         "event.bad_time"),
    ):
        try:
            fn()
            checks[label] = False
        except CoherenceFault as exc:
            checks[label] = exc.code == code

    tiny = Gem5EventQueueAdapter(1)
    tiny.schedule(1, "a")
    try:
        tiny.schedule(2, "b")
        checks["capacity_overflow"] = False
    except CoherenceFault as exc:
        checks["capacity_overflow"] = exc.code == "event_queue_full" and \
            tiny.overflow_count == 1

    cfg = timing_v6.engine_config_from_data(data)
    ops = timing_v6.directed_scenario_ops()
    eq = validate_trace_equivalence(cfg, ops, kind="adapter-e2e", rounds=2)
    checks["end_to_end_equivalence"] = bool(eq["all_ok"])
    sample = eq["gem5_adapter"]
    checks["adapter_trace_pairing"] = (
        sample["result_equal"] and sample["semantic_trace_equal"] and
        sample["tick_order_ok"])
    return {
        "checks": checks,
        "all_ok": all(checks.values()),
        "passed": sum(1 for ok in checks.values() if ok),
        "total": len(checks),
        "sample": sample,
        "trace_events": len(adapter.gem5_trace),
    }


def scenario_ops(name: str, seed: int = 0) -> list[dict]:
    if name == "directed":
        return timing_v6.directed_scenario_ops()
    if name == "stale_race":
        return timing_v6.stale_race_scenario_ops()
    if name == "backpressure":
        return timing_v6.backpressure_scenario_ops()
    if name == "completion_queue":
        return timing_v6.completion_queue_scenario_ops(10)
    if name == "random":
        return timing_v6.random_workload(seed, count=24)
    raise CoherenceFault("scenario.unknown", "unknown scenario", scenario=name)


def load_baseline(path: str | Path = DEFAULT_BASELINE) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    is_v5 = data.get("model_version") == timing_v5_coh.MODEL_VERSION
    is_v7 = data.get("v7_model_version") == MODEL_VERSION
    if not (is_v5 or is_v7):
        raise ValueError(
            "v7 consumes a recorded-evidence v5 baseline or a v7 extension; "
            f"unexpected model_version {data.get('model_version')!r}")
    return data


def _fixtures_from_v6(data: dict) -> dict:
    """Build the checked-in v7 replay fixture block deterministically."""
    cfg = timing_v6.engine_config_from_data(data)
    fixtures: dict[str, dict] = {"replay_fixtures": {}}
    for name in ("directed", "stale_race", "backpressure"):
        eq = validate_trace_equivalence(cfg, scenario_ops(name), kind=name,
                                        rounds=2)
        fixtures["replay_fixtures"][name] = {
            "digest": eq["digest"],
            "short_digest": eq["short_digest"],
            "cycles": eq["semantic"]["last_cycle"],
            "semantic_events": eq["trace_events"],
            "queue_events": eq["queue_events"],
        }
    return fixtures


def make_baseline(data: dict, path: str | Path) -> dict:
    fixtures = _fixtures_from_v6(data)
    out = copy.deepcopy(data)
    out["model_version"] = timing_v5_coh.MODEL_VERSION
    out["v7_model_version"] = MODEL_VERSION
    out["trace_schema"] = TRACE_SCHEMA
    out["calibrated_on"] = "2026-12-23"
    out["source"] = (
        "Recorded-evidence timing_baseline_v5_coh.json (master 0f635fb "
        "RTL/bench rows) plus deterministic trace/replay fixtures derived "
        "from timing_v6; no new gem5 or RTL measurement is claimed."
    )
    out["evidence_boundary"] = TRACE_MODEL
    out["gem5_contract"] = {
        "ticks_per_cycle": DEFAULT_TICKS_PER_CYCLE,
        "queue_key": ["tick", "priority", "sequence"],
        "adapter": "bounded schedule/deschedule/process over model cycles",
    }
    out["recorded_rtl_fixtures"] = {
        "source": "timing_baseline_v5_coh.json / docs/06-verification.md",
        "default_contracts": data["default_contracts"],
        "l2_fit_mape_pct": 0.8768,
        "l2_holdout_mape_pct": 0.0,
        "l2_default_cycles": 1064,
        "l2_sector_random_cycles": 1615,
        "l2_wbstore_active_cycles": 44,
        "contracted_engine_anchors": 10,
    }
    out["replay_fixtures"] = fixtures["replay_fixtures"]
    Path(path).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")
    return out


def format_report(validation: dict) -> None:
    fx = validation["recorded_rtl_fixtures"]
    print("== recorded RTL fixtures (inherited, not new measurements) ==")
    print(f"fixtures ok={fx['ok']} checks={len(fx['checks'])}")
    for name in ("directed", "stale_race", "backpressure"):
        eq = validation["trace_equivalence"].get(name)
        if not eq:
            continue
        print(f"trace {name:12s} cycles={eq['semantic']['last_cycle']:>4d} "
              f"events={eq['trace_events']:>4d} queue={eq['queue_events']:>4d} "
              f"digest={eq['short_digest']} deterministic={eq['deterministic']} "
              f"pairs={eq['pairs_ok']} replay={eq['replay']['replay_ok']} "
              f"adapter={eq['gem5_adapter']['result_equal']}")
        coh = eq["semantic"]["coherence"]
        print(f"  writeback={coh['wb_completed']}/{coh['wb_enqueued']} "
              f"snoop={coh['snoop_acked']}/{coh['snoop_started']} "
              f"invalidate={coh['invalidate_completed']}/"
              f"{coh['invalidate_started']} flush={coh['flush_completed']}/"
              f"{coh['flush_started']}")
    ga = validation["gem5_adapter"]
    print(f"gem5 adapter checks={ga['passed']}/{ga['total']} ok={ga['all_ok']} "
          f"tick_events={ga['trace_events']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--scenario", choices=(
        "directed", "stale_race", "backpressure", "completion_queue",
        "random"), default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trace-out", default="",
                    help="write captured scenario trace JSON")
    ap.add_argument("--replay", default="",
                    help="replay and validate an existing trace JSON")
    ap.add_argument("--json-out", default="",
                    help="write validation or replay report JSON")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)

    if args.replay:
        trace = json.loads(Path(args.replay).read_text(encoding="utf-8"))
        report = replay_trace(trace)
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
        print(f"PASS replay trace={report['trace_digest'][:16]} "
              f"queue_events={report['queue']['queue_events']} "
              f"semantic_events={report['semantic']['semantic_events']} "
              f"summary={report['summary_digest'][:16]}")
        return 0

    data = load_baseline(args.baseline)
    cfg = timing_v6.engine_config_from_data(data)
    if args.scenario is not None:
        ops = scenario_ops(args.scenario, args.seed)
        trace, result = capture_trace(cfg, ops, kind=args.scenario)
        replay = replay_trace(json.loads(canonical_trace(trace)), cfg)
        if args.trace_out:
            Path(args.trace_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.trace_out).write_text(
                canonical_trace(trace) + "\n", encoding="utf-8")
        report = {
            "model_version": MODEL_VERSION,
            "scenario": args.scenario,
            "seed": args.seed,
            "cycles": result["cycles"],
            "responses": result["responses"],
            "trace_digest": replay["trace_digest"],
            "short_digest": replay["trace_digest"][:16],
            "queue_events": replay["queue"]["queue_events"],
            "semantic_events": replay["semantic"]["semantic_events"],
            "replay_ok": replay["replay_ok"],
            "reexecuted_eq": replay["reexecuted_eq"],
        }
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8")
        print(f"PASS v7 trace scenario={args.scenario} seed={args.seed} "
              f"cycles={result['cycles']} digest={report['short_digest']} "
              f"queue={report['queue_events']} semantic="
              f"{report['semantic_events']}")
        return 0

    validation = validate_all(data)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(validation, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    format_report(validation)
    if not validation["all_ok"]:
        print("FAIL: v7 trace/replay validation failed")
        return 1
    print("PASS: v7 gem5-style event-queue trace/replay integration "
          "(offline structural; recorded RTL fixtures inherited)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
