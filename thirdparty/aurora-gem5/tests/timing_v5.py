#!/usr/bin/env python3
"""Offline structural cache/event-level timing hierarchy v5 (`g8timing-v5-structural`).

This module is a deterministic, pure-Python discrete-event model that builds
on the recorded-RTL analytical breadth of ``g8timing-v4-breadth``.  It models
the interaction of a bounded cache hierarchy rather than only per-slice
closed-form equations:

* an L1 front-end with bounded request slots and MSHRs;
* a shared set-associative L2 split into hashed slices, optional even/odd
  storage banks, bounded request slots/MSHRs and an external transaction table;
* a bounded FR-FCFS-like wrapper scheduler (row-hit, class, age, round-robin);
* a bounded external memory controller (queue, banks, open rows, refresh and
  aging parameters from the recorded controller tables); and
* a latency/bandwidth/concurrency DRAM channel stage.

Every event carries a cycle timestamp and is recorded in a request/response
trace when tracing is enabled.  The L2 cold-burst sub-model is calibrated on
the recorded master ``0f635fb`` RTL unit-bench table (see
``timing_baseline_v5.json``) with an explicit fit/held-out split.  The
memory-controller contract is checked exactly against the recorded controller
tables.  The integrated hierarchy scenarios are deterministic synthetic
structural checks, clearly labelled as such: they are *not* RTL measurements.

This is deliberately **offline**.  The gem5 functional/queued modes, the
v1/v2/v3/v4 baselines, the RTL and the L0 architecture gate are unchanged;
no gem5 event-queue integration is claimed.

Run the validation report::

    python3 thirdparty/aurora-gem5/tests/timing_v5.py \
        [--baseline thirdparty/aurora-gem5/tests/timing_baseline_v5.json]

``fit_timing_v5.py`` recomputes the fitted L2 event parameters from the raw
recorded observations and verifies the checked-in parameters.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from collections import deque
from pathlib import Path

MODEL_VERSION = "g8timing-v5-structural"
DEFAULT_BASELINE = Path(__file__).with_name("timing_baseline_v5.json")

# ------------------------------------------------------------------ helpers


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pct(predicted: float, measured: float) -> float:
    if measured == 0:
        return 0.0 if predicted == 0 else 100.0
    return (predicted - measured) / measured * 100.0


def _row_metrics(rows: list[dict], metric: str = "error_pct") -> dict:
    if not rows:
        return {"count": 0, "mape_pct": 0.0, "worst_pct": 0.0, "worst": ""}
    errors = [abs(float(r[metric])) for r in rows]
    worst_row = max(rows, key=lambda r: abs(float(r[metric])))
    return {
        "count": len(rows),
        "mape_pct": _mean(errors),
        "worst_pct": float(worst_row[metric]),
        "worst": worst_row.get("name", ""),
    }


class EventQueue:
    """Small deterministic discrete-event heap (time, priority, sequence)."""

    def __init__(self) -> None:
        self._heap: list[tuple] = []
        self._seq = 0

    def push(self, time: int, priority: int, kind: str, data=None) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (int(time), int(priority), self._seq,
                                    kind, data))

    def pop(self):
        time, _prio, _seq, kind, data = heapq.heappop(self._heap)
        return time, kind, data

    def __bool__(self) -> bool:
        return bool(self._heap)


def qos_select(candidates: list[dict], open_row: int | None,
               rr_slice: int, nslices: int) -> dict | None:
    """FR-FCFS-like wrapper scheduler selection.

    Order: open-row hit, class priority (atomic > read > write), oldest wait
    age, then round-robin slice distance.  Each candidate is a mapping with
    ``addr``, ``op``, ``age`` and ``slice`` keys.
    """
    if not candidates:
        return None

    def key(c: dict) -> tuple:
        row = int(c["addr"]) >> 10
        hit = 1 if (open_row is not None and row == open_row) else 0
        op = c.get("op", "read")
        prio = 3 if op == "atomic" else (1 if op == "write" else 2)
        age = int(c.get("age", 0))
        rr_dist = (int(c["slice"]) - int(rr_slice)) % max(1, int(nslices))
        return (hit, prio, age, -rr_dist)

    return max(candidates, key=key)


def burst_requests(count: int = 15, base: int = 0x50000) -> list[dict]:
    return [{"id": i + 1, "addr": base + i * 64 + 4, "op": "read"}
            for i in range(count)]


def row_locality_requests(slices: int) -> list[dict]:
    """Recorded l2_tb row-locality address pattern (15 cold reads)."""
    reqs = []
    base_line = 0xC00
    per_slice = 16 // slices
    made = 0
    for s in range(slices):
        for k in range(per_slice):
            if made >= 15:
                break
            row = base_line // 16 + (s & 1)
            line = row * 16 + s + k * slices
            reqs.append({"id": made + 1, "addr": line * 64 + 4, "op": "read"})
            made += 1
    return reqs


# ---------------------------------------------------------- L2 event model


class L2EventModel:
    """Discrete-event structural L2 wrapper/slice model for the unit bench.

    The model uses an event queue and logs request/response events.  It is
    deliberately bounded to the unit-bench contract (one wrapper input port,
    one external issue port, one response port, per-slice slots/MSHRs/pending
    depth and wrapper transaction ids).  The direct memory backend is the
    unit-bench latency plus optional 1 KiB row penalty.  It is the calibrated
    sub-model; ``HierarchyEventModel`` below adds L1/controller/DRAM for
    structural hierarchy scenarios.
    """

    def __init__(self, nslices: int = 1, pipe: bool = True, pipe_depth: int = 4,
                 wrapper_ids: int = 16, mshrs: int = 4, slots: int = 6,
                 line_bytes: int = 64, lookup_cycles: int = 1,
                 issue_cycles: int = 5, fill_response_cycles: int = 1,
                 hit_response_cycles: int = 3, mshr_release_cycles: int = 12,
                 mem_latency: int = 24, row_penalty: int = 0,
                 first_row_penalty: bool = True, qos: bool = False,
                 banked: bool = False, record_events: bool = False,
                 max_time: int = 100000) -> None:
        if nslices < 1 or (nslices & (nslices - 1)) != 0:
            raise ValueError("nslices must be a power of two >= 1")
        if pipe_depth < 1 or wrapper_ids < 1 or mshrs < 1 or slots < 1:
            raise ValueError("event geometry must be positive")
        if line_bytes < 8 or (line_bytes & 7) != 0:
            raise ValueError("line_bytes must be a positive multiple of 8")
        self.nslices = nslices
        self.pipe = pipe
        self.pipe_depth = pipe_depth
        self.wrapper_ids = wrapper_ids
        self.mshrs = mshrs
        self.slots = slots
        self.line_bytes = line_bytes
        self.lookup_cycles = lookup_cycles
        self.issue_cycles = issue_cycles
        self.fill_response_cycles = fill_response_cycles
        self.hit_response_cycles = hit_response_cycles
        self.mshr_release_cycles = mshr_release_cycles
        self.mem_latency = mem_latency
        self.row_penalty = row_penalty
        self.first_row_penalty = first_row_penalty
        self.qos = qos
        self.banked = banked
        self.record_events = record_events
        self.max_time = max_time

    def run(self, requests: list[dict]) -> dict:
        ns = max(1, int(self.nslices))
        depth = int(self.pipe_depth)
        wrapper_ids = int(self.wrapper_ids)
        mshrs = int(self.mshrs)
        slots = int(self.slots)
        lookup_d = int(self.lookup_cycles)
        issue_d = int(self.issue_cycles)
        fill_r = int(self.fill_response_cycles)
        hit_r = int(self.hit_response_cycles)
        release = int(self.mshr_release_cycles)
        mem_latency = int(self.mem_latency)
        row_penalty = int(self.row_penalty)
        qos = bool(self.qos)
        line_bytes = int(self.line_bytes)
        assert line_bytes > 0
        ev = EventQueue()
        trace: list[dict] = []
        metrics = {
            "accept": 0, "responses": 0, "mshr_alloc": 0, "mshr_merge": 0,
            "mshr_full": 0, "hits": 0, "misses": 0, "mem_issue": 0,
            "peak_outstanding": 0, "max_slice_pending": 0,
            "bank_parallel_cycles": 0, "bank_conflict_cycles": 0,
            "qos_grants": 0, "qos_row_hits": 0, "qos_row_misses": 0,
            "qos_read_picks": 0, "qos_write_picks": 0,
            "qos_atomic_picks": 0, "qos_age_picks": 0,
        }

        def log(t: int, kind: str, rid: int, sl=None, **kw) -> None:
            if self.record_events:
                d = {"cycle": int(t), "event": kind, "id": int(rid)}
                if sl is not None:
                    d["slice"] = int(sl)
                d.update(kw)
                trace.append(d)

        class Sl:
            pass

        slices = []
        sets_per_slice = max(1, 64 // ns)

        def sidx_of(addr: int) -> int:
            line = addr // line_bytes
            return (line & (ns - 1)) if ns > 1 else 0

        def set_of(addr: int) -> int:
            line = addr // line_bytes
            logn = max(0, ns.bit_length() - 1)
            return (line >> logn) & (sets_per_slice - 1)

        def bank_of(addr: int) -> int:
            if not self.banked:
                return 0
            return set_of(addr) & 1

        for i in range(ns):
            sl = Sl()
            sl.idx = i
            sl.slots = {}
            sl.mshrs = {}
            sl.installed = set()
            sl.memq = deque()
            sl.pending = []
            sl.resp_ready = []
            sl.wait_age = 0
            sl.mshr_wait = deque()
            sl.release_sched = False
            sl.next_slot_id = 0
            sl.bank_last = [0, 0]
            sl.bank_action = [None, None]
            slices.append(sl)

        reqs = {}
        for r in requests:
            rr = dict(r)
            rr["addr"] = int(rr["addr"])
            rr["line"] = (rr["addr"] // line_bytes) * line_bytes
            rr["sidx"] = sidx_of(rr["addr"])
            rr["state"] = "new"
            rr["arrival"] = int(rr.get("arrival", 0))
            rr["slot_id"] = None
            rr["op"] = rr.get("op", "read")
            reqs[int(rr["id"])] = rr

        input_q = deque(sorted(reqs.values(),
                               key=lambda r: (r["arrival"], r["id"])))
        next_input_time = 1
        next_issue_time = 1
        next_resp_time = 1
        rr_slice = 0
        open_row = None
        global_pend = []
        finish = {}
        input_sched = False
        issue_sched = False
        resp_sched = False

        def schedule_input(t: int) -> None:
            nonlocal input_sched
            if not input_q or input_sched:
                return
            input_sched = True
            ev.push(max(int(t), next_input_time, 1), 0, "input_try", None)

        def schedule_issue(t: int) -> None:
            nonlocal issue_sched
            if issue_sched:
                return
            issue_sched = True
            ev.push(max(int(t), next_issue_time), 1, "issue_try", None)

        def schedule_resp(t: int) -> None:
            nonlocal resp_sched
            if resp_sched:
                return
            resp_sched = True
            ev.push(max(int(t), next_resp_time), 2, "resp_try", None)

        def can_issue_txn(sl, txn: dict) -> bool:
            if len(sl.pending) >= depth:
                return False
            for p in sl.pending:
                if p["line"] == txn["line"]:
                    return False
                if p.get("op") == "atomic" or txn.get("op") == "atomic":
                    return False
            return True

        def issue_port(t: int) -> None:
            nonlocal issue_sched, next_issue_time, rr_slice, open_row
            issue_sched = False
            if t < next_issue_time:
                schedule_issue(next_issue_time)
                return
            if global_pend and not self.pipe and len(global_pend) >= 1:
                return
            if len(global_pend) >= wrapper_ids:
                return
            cands = []
            for sl in slices:
                if not sl.memq:
                    continue
                txn = sl.memq[0]
                if can_issue_txn(sl, txn):
                    cands.append((sl, txn))
            if not cands:
                return
            if qos:
                qcands = []
                for sl, txn in cands:
                    qcands.append({
                        "addr": txn["addr"], "op": txn.get("op", "read"),
                        "age": min(255, max(0, t - txn.get("enqueued", t))),
                        "slice": sl.idx, "_sl": sl, "_txn": txn,
                    })
                pick = qos_select(qcands, open_row, rr_slice, ns)
                sl = pick["_sl"]
                txn = pick["_txn"]
                metrics["qos_grants"] += 1
                if open_row is not None and \
                        (txn["addr"] >> 10) == open_row:
                    metrics["qos_row_hits"] += 1
                else:
                    metrics["qos_row_misses"] += 1
                op = txn.get("op", "read")
                if op == "atomic":
                    metrics["qos_atomic_picks"] += 1
                elif op == "write":
                    metrics["qos_write_picks"] += 1
                else:
                    metrics["qos_read_picks"] += 1
                if int(pick["age"]) > 0 and any(
                        int(c["age"]) < int(pick["age"])
                        for c in qcands if c is not pick):
                    metrics["qos_age_picks"] += 1
            else:
                sl, txn = min(cands,
                              key=lambda st: ((st[0].idx - rr_slice) % ns,
                                              st[1]["id"]))
            sl.memq.popleft()
            extra = 0
            if row_penalty > 0:
                row = txn["addr"] >> 10
                if open_row is None and not self.first_row_penalty:
                    extra = 0
                else:
                    extra = 0 if (open_row is not None and
                                   row == open_row) else row_penalty
                open_row = row
            p = {"line": txn["line"], "addr": txn["addr"],
                 "op": txn.get("op", "read"), "slice": sl,
                 "reqs": txn["reqs"], "extra": extra}
            sl.pending.append(p)
            global_pend.append(p)
            metrics["mem_issue"] += 1
            metrics["peak_outstanding"] = max(
                metrics["peak_outstanding"], len(global_pend))
            metrics["max_slice_pending"] = max(
                metrics["max_slice_pending"], len(sl.pending))
            log(t, "mem_issue", txn["id"], sl.idx, addr=hex(txn["addr"]),
                extra=extra, outstanding=len(global_pend))
            ev.push(t + mem_latency + extra, 0, "mem_response", (sl, p))
            rr_slice = (sl.idx + 1) % ns
            next_issue_time = t + 1
            if any(s.memq for s in slices):
                schedule_issue(t + 1)

        def mem_response(t: int, sl, p: dict) -> None:
            log(t, "mem_response",
                p["reqs"][0]["id"] if p["reqs"] else 0, sl.idx,
                addr=hex(p["addr"]))
            if p in global_pend:
                global_pend.remove(p)
            if p in sl.pending:
                sl.pending.remove(p)
            line = p["line"]
            sl.installed.add(line)
            mi = None
            for i, m in sl.mshrs.items():
                if m["line"] == line:
                    mi = i
                    break
            if mi is not None:
                del sl.mshrs[mi]
            for r in p["reqs"]:
                if r["state"] == "waiting_fill":
                    r["state"] = "fill_done"
                    ev.push(t + fill_r, 2, "resp_ready", (sl, r))
            if any(s.memq for s in slices):
                schedule_issue(t + 1)
            if sl.mshr_wait and not sl.release_sched:
                sl.release_sched = True
                ev.push(t + release, 1, "mshr_release", (sl,))

        def lookup(t: int, sl, r: dict) -> None:
            if r["state"] == "done":
                return
            line = r["line"]
            if line in sl.installed:
                metrics["hits"] += 1
                r["state"] = "hit"
                log(t, "lookup_hit", r["id"], sl.idx)
                ev.push(t + hit_r, 2, "resp_ready", (sl, r))
                return
            metrics["misses"] += 1
            for mi, m in sl.mshrs.items():
                if m["line"] == line:
                    m["reqs"].append(r)
                    r["state"] = "waiting_fill"
                    r["mshr"] = mi
                    metrics["mshr_merge"] += 1
                    log(t, "mshr_merge", r["id"], sl.idx, mshr=mi)
                    return
            mi = None
            for i in range(mshrs):
                if i not in sl.mshrs:
                    mi = i
                    break
            if mi is None:
                metrics["mshr_full"] += 1
                log(t, "mshr_full", r["id"], sl.idx)
                r["state"] = "waiting_mshr"
                sl.mshr_wait.append(r)
                return
            sl.mshrs[mi] = {"line": line, "reqs": [r]}
            r["state"] = "waiting_fill"
            r["mshr"] = mi
            metrics["mshr_alloc"] += 1
            log(t, "mshr_alloc", r["id"], sl.idx, mshr=mi)
            ev.push(t + issue_d, 1, "issue_ready", (sl, mi, r))

        def issue_ready(t: int, sl, mi: int, r: dict) -> None:
            m = sl.mshrs.get(mi)
            if m is None or m["line"] != r["line"]:
                return
            txn = {"id": r["id"], "addr": r["addr"], "line": r["line"],
                   "op": r.get("op", "read"), "reqs": m["reqs"],
                   "enqueued": t}
            sl.memq.append(txn)
            log(t, "fill_enqueue", r["id"], sl.idx)
            schedule_issue(t)

        def mshr_release(t: int, sl) -> None:
            sl.release_sched = False
            while sl.mshr_wait:
                r = sl.mshr_wait[0]
                if r["state"] == "done":
                    sl.mshr_wait.popleft()
                    continue
                line = r["line"]
                if line in sl.installed:
                    sl.mshr_wait.popleft()
                    lookup(t, sl, r)
                    continue
                mi = None
                for i, m in sl.mshrs.items():
                    if m["line"] == line:
                        mi = i
                        break
                if mi is not None:
                    sl.mshr_wait.popleft()
                    sl.mshrs[mi]["reqs"].append(r)
                    r["state"] = "waiting_fill"
                    r["mshr"] = mi
                    metrics["mshr_merge"] += 1
                    log(t, "mshr_merge", r["id"], sl.idx, mshr=mi)
                    continue
                freei = None
                for i in range(mshrs):
                    if i not in sl.mshrs:
                        freei = i
                        break
                if freei is None:
                    break
                sl.mshr_wait.popleft()
                sl.mshrs[freei] = {"line": line, "reqs": [r]}
                r["state"] = "waiting_fill"
                r["mshr"] = freei
                metrics["mshr_alloc"] += 1
                log(t, "mshr_alloc", r["id"], sl.idx, mshr=freei)
                ev.push(t + issue_d, 1, "issue_ready", (sl, freei, r))
            if sl.mshr_wait and not sl.release_sched:
                sl.release_sched = True
                ev.push(t + 1, 1, "mshr_release", (sl,))

        def resp_ready(t: int, sl, r: dict) -> None:
            sl.resp_ready.append(r)
            log(t, "response_ready", r["id"], sl.idx)
            schedule_resp(t)

        def resp_port(t: int) -> None:
            nonlocal resp_sched, next_resp_time
            resp_sched = False
            if t < next_resp_time:
                schedule_resp(next_resp_time)
                return
            ready = []
            for sl in slices:
                for r in sl.resp_ready:
                    ready.append((sl, r))
            if not ready:
                return
            ready.sort(key=lambda sr: (sr[0].idx, sr[1]["id"]))
            sl, r = ready[0]
            sl.resp_ready.remove(r)
            if r.get("slot_id") in sl.slots:
                del sl.slots[r["slot_id"]]
            r["state"] = "done"
            finish[r["id"]] = t
            metrics["responses"] += 1
            log(t, "response", r["id"], sl.idx, addr=hex(r["addr"]))
            next_resp_time = t + 1
            if any(s.resp_ready for s in slices):
                schedule_resp(t + 1)
            if input_q:
                schedule_input(t + 1)

        def input_try(t: int) -> None:
            nonlocal input_sched, next_input_time
            input_sched = False
            if not input_q:
                return
            if t < next_input_time:
                schedule_input(next_input_time)
                return
            r = input_q[0]
            if r["arrival"] > t:
                schedule_input(r["arrival"])
                return
            sl = slices[r["sidx"]]
            if len(sl.slots) >= slots:
                return
            input_q.popleft()
            sid = sl.next_slot_id
            sl.next_slot_id += 1
            r["slot_id"] = sid
            r["state"] = "lookup"
            sl.slots[sid] = r
            metrics["accept"] += 1
            log(t, "accept", r["id"], sl.idx, addr=hex(r["addr"]))
            next_input_time = t + 1
            ev.push(t + lookup_d, 3, "lookup", (sl, r))
            if input_q:
                schedule_input(t + 1)

        if input_q:
            first_arr = min(r["arrival"] for r in input_q)
            next_input_time = max(1, (first_arr + 1) if first_arr == 0
                                  else first_arr)
            schedule_input(max(1, first_arr if first_arr > 0 else 1))

        while ev and len(finish) < len(reqs):
            if not ev:
                break
            t, kind, data = ev.pop()
            if t > self.max_time:
                break
            if kind == "input_try":
                input_try(t)
            elif kind == "lookup":
                lookup(t, data[0], data[1])
            elif kind == "mshr_release":
                mshr_release(t, data[0])
            elif kind == "issue_ready":
                issue_ready(t, *data)
            elif kind == "issue_try":
                issue_port(t)
            elif kind == "mem_response":
                mem_response(t, *data)
            elif kind == "resp_ready":
                resp_ready(t, *data)
            elif kind == "resp_try":
                resp_port(t)

        cycles = max(finish.values()) if finish else None
        return {
            "cycles": cycles,
            "finish": finish,
            "responses": len(finish),
            "metrics": metrics,
            "trace": trace if self.record_events else [],
        }


# ------------------------------------------------------- memory controller


def memctl_capability(p: dict) -> int:
    return (
        (1 << 0)
        | (int(p["queue_depth"]) << 4)
        | (int(p["banks"]) << 8)
        | (int(p["lines_per_row"]) << 12)
        | (int(p["row_hit_cycles"]) << 16)
        | (int(p["row_miss_extra_cycles"]) << 20)
        | (int(p["line_bytes"]) // 16 << 28)
    )


def memctl_service_cycles(row_hits: int, row_misses: int, p: dict) -> int:
    return (row_hits * int(p["row_hit_cycles"])
            + row_misses * (int(p["row_hit_cycles"])
                            + int(p["row_miss_extra_cycles"])))


def memctl_active_cycles(row_hits: int, row_misses: int, p: dict) -> int:
    overhead = int(p["active_overhead_cycles"])
    return (row_hits * (int(p["row_hit_cycles"]) + overhead)
            + row_misses * (int(p["row_hit_cycles"])
                            + int(p["row_miss_extra_cycles"]) + overhead))


def memctl_latency(row_hit: bool, p: dict) -> int:
    service = int(p["row_hit_cycles"])
    if not row_hit:
        service += int(p["row_miss_extra_cycles"])
    return service + int(p["latency_overhead_cycles"])


def memctl_refresh_active_cycles(refreshes: int, p: dict) -> int:
    return refreshes * int(p["refresh_cycles"])


class MemControllerEventModel:
    """Bounded event-driven memory-controller contract model.

    One active grant at a time, a bounded wait queue, per-bank open row,
    optional periodic refresh/deferral and exact single-request acceptance to
    response latency.  The recorded controller tables supply the service and
    latency constants.
    """

    def __init__(self, p: dict, enable_refresh: bool = False,
                 record_events: bool = False) -> None:
        self.p = dict(p)
        self.enable_refresh = enable_refresh
        self.record_events = record_events

    def run(self, requests: list[dict]) -> dict:
        p = self.p
        queue_depth = int(p["queue_depth"])
        banks = max(1, int(p["banks"]))
        hit_base = int(p["row_hit_cycles"])
        miss_extra = int(p["row_miss_extra_cycles"])
        active_overhead = int(p["active_overhead_cycles"])
        latency_overhead = int(p["latency_overhead_cycles"])
        refresh_interval = int(p["refresh_interval_cycles"])
        refresh_cycles = int(p["refresh_cycles"])
        ev = EventQueue()
        trace: list[dict] = []
        metrics = {
            "requests": 0, "responses": 0, "row_hits": 0, "row_misses": 0,
            "bank_conflicts": 0, "refreshes": 0, "refresh_deferred": 0,
            "refresh_active_cycles": 0, "active_cycles": 0,
            "queue_cycles": 0, "max_queue": 0,
        }

        def log(t, kind, rid, **kw):
            if self.record_events:
                d = {"cycle": int(t), "event": kind, "id": int(rid)}
                d.update(kw)
                trace.append(d)

        pending_in: deque = deque()
        queue: deque = deque()
        accepted: dict[int, int] = {}
        finish: dict[int, int] = {}
        open_rows = [None] * banks
        state = {"active": None, "active_until": 0, "refresh_until": 0,
                 "refresh_due": False}

        for r in sorted(requests, key=lambda x: (int(x.get("arrival", 0)),
                                                int(x["id"]))):
            rr = dict(r)
            rr["arrival"] = int(rr.get("arrival", 0))
            rr["addr"] = int(rr["addr"])
            rr["id"] = int(rr["id"])
            ev.push(rr["arrival"], 0, "arrival", rr)

        def bank_row(addr: int) -> tuple[int, int]:
            line = addr >> 6
            return line % banks, addr >> 10

        def admit(t: int) -> None:
            while pending_in and len(queue) < queue_depth:
                r = pending_in.popleft()
                queue.append(r)
                accepted[r["id"]] = t
                metrics["requests"] += 1
                metrics["max_queue"] = max(metrics["max_queue"], len(queue))
                log(t, "request", r["id"], addr=hex(r["addr"]))

        def start_refresh(t: int) -> None:
            metrics["refreshes"] += 1
            metrics["refresh_active_cycles"] += refresh_cycles
            state["refresh_until"] = t + refresh_cycles
            state["refresh_due"] = False
            open_rows[:] = [None] * banks
            log(t, "refresh_start", 0, cycles=refresh_cycles)
            ev.push(t + refresh_cycles, 0, "refresh_done", None)

        def choose_grant(t: int):
            qlist = list(queue)
            best = None
            best_key = None
            for idx, r in enumerate(qlist):
                bank, row = bank_row(r["addr"])
                hit = open_rows[bank] == row
                age = t - accepted.get(r["id"], t)
                same_bank = sum(1 for q in qlist[:idx]
                                if bank_row(q["addr"])[0] == bank)
                key = (1 if hit else 0,
                       1 if age >= int(p["aging_threshold_cycles"]) else 0,
                       age, -idx)
                if best_key is None or key > best_key:
                    best_key = key
                    best = (idx, r, hit, bank, row, same_bank)
            return best

        def maybe_start(t: int) -> None:
            if state["active"] is not None or state["refresh_until"] > t:
                return
            if state["refresh_due"]:
                start_refresh(t)
                return
            if not queue:
                return
            idx, r, hit, bank, row, conflicts = choose_grant(t)
            del queue[idx]
            if conflicts:
                metrics["bank_conflicts"] += conflicts
            if hit:
                metrics["row_hits"] += 1
            else:
                metrics["row_misses"] += 1
            open_rows[bank] = row
            service = hit_base if hit else hit_base + miss_extra
            active_cycles = service + active_overhead
            latency = service + latency_overhead
            metrics["active_cycles"] += active_cycles
            metrics["queue_cycles"] += max(0, t - accepted.get(r["id"], t))
            state["active"] = r
            state["active_until"] = t + active_cycles
            finish[r["id"]] = t + latency
            log(t, "grant", r["id"], bank=bank, row=row, hit=hit,
                active_cycles=active_cycles, latency=latency)
            ev.push(t + active_cycles, 0, "service_done", r)
            ev.push(t + latency, 1, "response", r)

        if self.enable_refresh and refresh_interval > 0:
            ev.push(refresh_interval, 0, "refresh_tick", None)

        max_time = 1000000
        completed = 0
        while ev and completed < len(requests):
            t, kind, data = ev.pop()
            if t > max_time:
                break
            if kind == "arrival":
                pending_in.append(data)
                admit(t)
                maybe_start(t)
            elif kind == "service_done":
                if state["active"] is data:
                    state["active"] = None
                admit(t)
                maybe_start(t)
            elif kind == "response":
                r = data
                metrics["responses"] += 1
                completed += 1
                log(t, "response", r["id"])
                if state["active"] is r:
                    # Active state normally clears on service_done; keep safe.
                    state["active"] = None
                maybe_start(t)
            elif kind == "refresh_tick":
                if state["active"] is not None or \
                        state["refresh_until"] > t:
                    state["refresh_due"] = True
                    metrics["refresh_deferred"] += 1
                else:
                    state["refresh_due"] = True
                    maybe_start(t)
                ev.push(t + refresh_interval, 0, "refresh_tick", None)
            elif kind == "refresh_done":
                if state["refresh_until"] <= t:
                    state["refresh_until"] = 0
                admit(t)
                maybe_start(t)

        return {
            "cycles": max(finish.values()) if finish else None,
            "finish": finish,
            "metrics": metrics,
            "trace": trace if self.record_events else [],
        }


# ------------------------------------------------ integrated hierarchy model


class HierarchyEventModel:
    """Bounded event-driven L1 -> sliced L2 -> controller -> DRAM model.

    This model is intended for deterministic structural hierarchy checks and
    event-trace inspection.  Its recorded-RTL calibration comes from the
    parameters checked in ``timing_baseline_v5.json``; scenarios are still
    synthetic (not RTL traces) and clearly labelled in the report.
    """

    def __init__(self, config: dict, record_events: bool = False,
                 max_time: int = 200000) -> None:
        self.cfg = dict(config)
        self.record_events = record_events
        self.max_time = max_time

    def run(self, requests: list[dict]) -> dict:
        cfg = self.cfg
        l1_cfg = cfg["l1"]
        l2_cfg = cfg["l2"]
        ctl_cfg = cfg["mem_controller"]
        dram_cfg = cfg["dram"]
        ns = max(1, int(l2_cfg["slices"]))
        line_bytes = int(l2_cfg.get("line_bytes", 64))
        l2_mshrs = int(l2_cfg["mshrs"])
        l2_slots = int(l2_cfg.get("slots", 6))
        l2_depth = int(l2_cfg.get("pipe_depth", 4))
        wrapper_ids = int(l2_cfg.get("wrapper_ext_ids", 16))
        l2_lookup_d = int(l2_cfg.get("lookup_cycles", 1))
        l2_issue_d = int(l2_cfg.get("issue_cycles", 5))
        l2_fill_r = int(l2_cfg.get("fill_response_cycles", 1))
        l2_hit_r = int(l2_cfg.get("hit_response_cycles", 3))
        l2_release = int(l2_cfg.get("mshr_release_cycles", 12))
        banked = bool(l2_cfg.get("banked", False))
        qos = bool(l2_cfg.get("qos", False))
        l1_enabled = bool(l1_cfg.get("enabled", True))
        l1_mshrs = int(l1_cfg.get("mshrs", 8))
        l1_slots = int(l1_cfg.get("slots", 8))
        l1_hit_lat = int(l1_cfg.get("hit_latency", 32))
        l1_miss_issue = int(l1_cfg.get("miss_issue_cycles", 2))
        l1_fill_lat = int(l1_cfg.get("fill_latency", 4))
        ctl_enabled = bool(ctl_cfg.get("enabled", True))
        queue_depth = int(ctl_cfg["queue_depth"])
        banks = max(1, int(ctl_cfg["banks"]))
        hit_base = int(ctl_cfg["row_hit_cycles"])
        miss_extra = int(ctl_cfg["row_miss_extra_cycles"])
        active_overhead = int(ctl_cfg["active_overhead_cycles"])
        latency_overhead = int(ctl_cfg["latency_overhead_cycles"])
        refresh_interval = int(ctl_cfg["refresh_interval_cycles"])
        refresh_cycles = int(ctl_cfg["refresh_cycles"])
        dram_enabled = bool(dram_cfg.get("enabled", True))
        dram_latency = int(dram_cfg["latency"])
        dram_bw = max(1, int(dram_cfg["bandwidth_bytes_per_cycle_channel"]))
        dram_channels = max(1, int(dram_cfg["channels"]))
        dram_conc = max(1, int(dram_cfg["concurrency"]))
        dram_line_bytes = int(dram_cfg.get("line_bytes", line_bytes))
        line_cycles = max(1, int(math.ceil(
            dram_line_bytes / float(dram_bw * dram_channels))))

        ev = EventQueue()
        trace: list[dict] = []
        metrics = {
            "accept": 0, "responses": 0,
            "l1_mshr_alloc": 0, "l1_mshr_merge": 0, "l1_mshr_full": 0,
            "l1_hits": 0, "l1_misses": 0, "l1_peak_outstanding": 0,
            "l2_accept": 0, "l2_mshr_alloc": 0, "l2_mshr_merge": 0,
            "l2_mshr_full": 0, "l2_hits": 0, "l2_misses": 0,
            "l2_mem_issue": 0, "l2_peak_outstanding": 0,
            "l2_max_slice_pending": 0,
            "bank_parallel_cycles": 0, "bank_conflict_cycles": 0,
            "qos_grants": 0, "qos_row_hits": 0, "qos_row_misses": 0,
            "qos_read_picks": 0, "qos_write_picks": 0,
            "qos_atomic_picks": 0, "qos_age_picks": 0,
            "ctrl_requests": 0, "ctrl_grants": 0, "ctrl_responses": 0,
            "ctrl_active_cycles": 0, "ctrl_row_hits": 0,
            "ctrl_row_misses": 0, "ctrl_max_queue": 0,
            "ctrl_refreshes": 0, "ctrl_refresh_active_cycles": 0,
            "ctrl_refresh_deferred": 0, "ctrl_bank_conflicts": 0,
            "dram_requests": 0, "dram_responses": 0,
            "dram_peak_inflight": 0, "dram_busy_cycles": 0,
        }

        def log(t: int, level: str, kind: str, rid: int, **kw) -> None:
            if self.record_events:
                d = {"cycle": int(t), "level": level, "event": kind,
                     "id": int(rid)}
                d.update(kw)
                trace.append(d)

        # ------------------------------------------------------------ requests
        top_reqs = {}
        for r in requests:
            rr = dict(r)
            rr["id"] = int(rr["id"])
            rr["addr"] = int(rr["addr"])
            rr["line"] = (rr["addr"] // line_bytes) * line_bytes
            rr["op"] = rr.get("op", "read")
            rr["arrival"] = int(rr.get("arrival", 0))
            rr["state"] = "new"
            rr["slot_id"] = None
            top_reqs[rr["id"]] = rr
        top_input = deque(sorted(top_reqs.values(),
                                 key=lambda r: (r["arrival"], r["id"])))
        finish = {}
        next_l2_id = [1000000]

        # --------------------------------------------------------------- L1
        class L1:
            pass
        l1 = L1()
        l1.installed = set()
        l1.mshrs = {}
        l1.mshr_wait = deque()
        l1.slots = {}
        l1.next_slot_id = 0
        l1.resp_ready = []
        l1_release_sched = False

        # --------------------------------------------------------------- L2
        class Sl:
            pass
        l2_slices = []
        sets_per_slice = max(1, 64 // ns)

        def l2_sidx(addr: int) -> int:
            line = addr // line_bytes
            return (line & (ns - 1)) if ns > 1 else 0

        def l2_set(addr: int) -> int:
            line = addr // line_bytes
            logn = max(0, ns.bit_length() - 1)
            return (line >> logn) & (sets_per_slice - 1)

        def l2_bank(addr: int) -> int:
            return (l2_set(addr) & 1) if banked else 0

        for i in range(ns):
            sl = Sl()
            sl.idx = i
            sl.slots = {}
            sl.mshrs = {}
            sl.installed = set()
            sl.memq = deque()
            sl.pending = []
            sl.resp_ready = []
            sl.mshr_wait = deque()
            sl.release_sched = False
            sl.next_slot_id = 0
            sl.bank_free = [0, 0]
            sl.bank_last_cycle = [-1, -1]
            sl.bank_last_kind = [None, None]
            l2_slices.append(sl)

        l2_input = deque()
        l2_parents = {}
        l2_pending_global = []
        global_state = {
            "next_issue": 1, "next_resp": 1, "rr_slice": 0, "open_row": None,
            "input_next": 1, "l2_input_next": 1,
        }
        flags = {"l1_input": False, "l2_input": False, "l2_issue": False,
                 "l2_resp": False, "l1_resp": False}

        def reserve_bank(sl, addr: int, t: int, kind: str) -> int:
            bank = l2_bank(addr)
            if not banked:
                return t
            free_at = sl.bank_free[bank]
            if t < free_at:
                metrics["bank_conflict_cycles"] += free_at - t
                return free_at
            other = 1 - bank
            if sl.bank_last_cycle[other] == t and \
                    sl.bank_last_kind[other] is not None:
                metrics["bank_parallel_cycles"] += 1
            sl.bank_free[bank] = t + 1
            sl.bank_last_cycle[bank] = t
            sl.bank_last_kind[bank] = kind
            return t

        # ------------------------------------------------- L2 wrapper input
        def schedule_l1_input(t: int) -> None:
            if top_input or l1_enabled:
                if top_input and not flags["l1_input"]:
                    flags["l1_input"] = True
                    ev.push(max(t, global_state["input_next"]), 0,
                            "l1_input_try", None)

        def l1_input_try(t: int) -> None:
            flags["l1_input"] = False
            if not top_input:
                return
            if t < global_state["input_next"]:
                schedule_l1_input(global_state["input_next"])
                return
            r = top_input[0]
            if r["arrival"] > t:
                schedule_l1_input(r["arrival"])
                return
            if not l1_enabled:
                top_input.popleft()
                metrics["accept"] += 1
                start_l2_request(t, r["addr"], [r["id"]], r["op"])
                global_state["input_next"] = t + 1
                if top_input:
                    schedule_l1_input(t + 1)
                return
            if len(l1.slots) >= l1_slots:
                return
            # same-line conflict / atomic serialization
            for sr in l1.slots.values():
                if sr["line"] == r["line"]:
                    if not (sr["op"] == "read" and r["op"] == "read"):
                        return
                if sr["op"] == "atomic" or r["op"] == "atomic":
                    return
            top_input.popleft()
            sid = l1.next_slot_id
            l1.next_slot_id += 1
            r["slot_id"] = sid
            r["state"] = "l1_lookup"
            l1.slots[sid] = r
            metrics["accept"] += 1
            metrics["l1_peak_outstanding"] = max(
                metrics["l1_peak_outstanding"], len(l1.slots))
            log(t, "l1", "accept", r["id"], addr=hex(r["addr"]))
            global_state["input_next"] = t + 1
            ev.push(t + 1, 2, "l1_lookup", (r,))
            if top_input:
                schedule_l1_input(t + 1)

        def l1_lookup(t: int, r: dict) -> None:
            line = r["line"]
            if line in l1.installed and r.get("op", "read") == "read":
                metrics["l1_hits"] += 1
                r["state"] = "l1_hit"
                log(t, "l1", "lookup_hit", r["id"])
                ev.push(t + l1_hit_lat, 3, "l1_resp_ready", (r,))
                return
            metrics["l1_misses"] += 1
            for mi, m in l1.mshrs.items():
                if m["line"] == line:
                    m["parents"].append(r["id"])
                    r["state"] = "l1_waiting_fill"
                    r["mshr"] = mi
                    metrics["l1_mshr_merge"] += 1
                    log(t, "l1", "mshr_merge", r["id"], mshr=mi)
                    return
            free = None
            for i in range(l1_mshrs):
                if i not in l1.mshrs:
                    free = i
                    break
            if free is None:
                metrics["l1_mshr_full"] += 1
                log(t, "l1", "mshr_full", r["id"])
                r["state"] = "l1_waiting_mshr"
                l1.mshr_wait.append(r)
                return
            l1.mshrs[free] = {"line": line, "parents": [r["id"]],
                              "op": r["op"]}
            r["state"] = "l1_waiting_fill"
            r["mshr"] = free
            metrics["l1_mshr_alloc"] += 1
            log(t, "l1", "mshr_alloc", r["id"], mshr=free)
            ev.push(t + l1_miss_issue, 1, "l1_l2_issue", (free,))

        def l1_l2_issue(t: int, mi: int) -> None:
            m = l1.mshrs.get(mi)
            if m is None:
                return
            lid = next_l2_id[0]
            next_l2_id[0] += 1
            addr = m["line"] + 4
            l2_parents[lid] = {"l1_mshr": mi, "line": m["line"]}
            log(t, "l1", "l2_issue", m["parents"][0], l2_id=lid,
                addr=hex(addr))
            l2_input.append({
                "id": lid, "addr": addr, "line": m["line"],
                "op": m.get("op", "read"),
                "arrival": t, "sidx": l2_sidx(addr), "slot_id": None,
                "state": "new",
            })
            schedule_l2_input(t)

        def l1_mshr_release(t: int) -> None:
            nonlocal l1_release_sched
            l1_release_sched = False
            while l1.mshr_wait:
                r = l1.mshr_wait[0]
                if r["state"] == "done":
                    l1.mshr_wait.popleft()
                    continue
                line = r["line"]
                if line in l1.installed:
                    l1.mshr_wait.popleft()
                    l1_lookup(t, r)
                    continue
                mi = None
                for i, m in l1.mshrs.items():
                    if m["line"] == line:
                        mi = i
                        break
                if mi is not None:
                    l1.mshr_wait.popleft()
                    l1.mshrs[mi]["parents"].append(r["id"])
                    r["state"] = "l1_waiting_fill"
                    r["mshr"] = mi
                    metrics["l1_mshr_merge"] += 1
                    continue
                free = None
                for i in range(l1_mshrs):
                    if i not in l1.mshrs:
                        free = i
                        break
                if free is None:
                    break
                l1.mshr_wait.popleft()
                l1.mshrs[free] = {"line": line, "parents": [r["id"]],
                              "op": r["op"]}
                r["state"] = "l1_waiting_fill"
                r["mshr"] = free
                metrics["l1_mshr_alloc"] += 1
                log(t, "l1", "mshr_alloc", r["id"], mshr=free)
                ev.push(t + l1_miss_issue, 1, "l1_l2_issue", (free,))
            if l1.mshr_wait and not l1_release_sched:
                l1_release_sched = True
                ev.push(t + 1, 1, "l1_mshr_release", None)

        def l1_fill_complete(t: int, l2_id: int) -> None:
            parent = l2_parents.pop(l2_id, None)
            if parent is None:
                return
            mi = parent["l1_mshr"]
            line = parent["line"]
            m = l1.mshrs.pop(mi, None)
            l1.installed.add(line)
            parents = m["parents"] if m else []
            for pid in parents:
                r = top_reqs[pid]
                if r["state"] == "done":
                    continue
                log(t, "l1", "fill_install", pid, l2_id=l2_id,
                    addr=hex(line))
                ev.push(t + l1_fill_lat, 3, "l1_resp_ready", (r,))
            if l1.mshr_wait and not l1_release_sched:
                l1_release_sched = True
                ev.push(t + 1, 1, "l1_mshr_release", None)

        def l1_resp_ready(t: int, r: dict) -> None:
            l1.resp_ready.append(r)
            if not flags["l1_resp"]:
                flags["l1_resp"] = True
                ev.push(t, 3, "l1_resp_try", None)

        def l1_resp_port(t: int) -> None:
            flags["l1_resp"] = False
            ready = list(l1.resp_ready)
            if not ready:
                return
            ready.sort(key=lambda r: (r["id"]))
            r = ready[0]
            l1.resp_ready.remove(r)
            if r.get("slot_id") in l1.slots:
                del l1.slots[r["slot_id"]]
            r["state"] = "done"
            finish[r["id"]] = t
            metrics["responses"] += 1
            log(t, "l1", "response", r["id"])
            if l1.resp_ready:
                flags["l1_resp"] = True
                ev.push(t + 1, 3, "l1_resp_try", None)
            if top_input:
                schedule_l1_input(t + 1)
            if l1.mshr_wait and not l1_release_sched:
                l1_release_sched = True
                ev.push(t + 1, 1, "l1_mshr_release", None)

        # ------------------------------------------------------------ L2 core
        def start_l2_request(t: int, addr: int, parents: list[int],
                             op: str = "read") -> None:
            lid = next_l2_id[0]
            next_l2_id[0] += 1
            l2_parents[lid] = {"l1_mshr": None, "parents": parents,
                               "line": (addr // line_bytes) * line_bytes}
            l2_input.append({
                "id": lid, "addr": addr,
                "line": (addr // line_bytes) * line_bytes, "op": op,
                "arrival": t, "sidx": l2_sidx(addr), "slot_id": None,
                "state": "new",
            })
            schedule_l2_input(t)

        def schedule_l2_input(t: int) -> None:
            if l2_input and not flags["l2_input"]:
                flags["l2_input"] = True
                ev.push(max(t, global_state["l2_input_next"]), 0,
                        "l2_input_try", None)

        def l2_input_try(t: int) -> None:
            flags["l2_input"] = False
            if not l2_input:
                return
            if t < global_state["l2_input_next"]:
                schedule_l2_input(global_state["l2_input_next"])
                return
            r = l2_input[0]
            if r["arrival"] > t:
                schedule_l2_input(r["arrival"])
                return
            sl = l2_slices[r["sidx"]]
            if len(sl.slots) >= l2_slots:
                return
            for sr in sl.slots.values():
                if sr["line"] == r["line"]:
                    if not (sr["op"] == "read" and r["op"] == "read"):
                        return
                if sr["op"] == "atomic" or r["op"] == "atomic":
                    return
            l2_input.popleft()
            sid = sl.next_slot_id
            sl.next_slot_id += 1
            r["slot_id"] = sid
            r["state"] = "l2_lookup"
            sl.slots[sid] = r
            metrics["l2_accept"] += 1
            log(t, "l2", "accept", r["id"], slice=sl.idx,
                addr=hex(r["addr"]))
            global_state["l2_input_next"] = t + 1
            ev.push(t + l2_lookup_d, 3, "l2_lookup", (sl, r))
            if l2_input:
                schedule_l2_input(t + 1)

        def l2_lookup(t: int, sl, r: dict) -> None:
            t_bank = reserve_bank(sl, r["addr"], t, "lookup")
            if t_bank > t:
                ev.push(t_bank, 3, "l2_lookup", (sl, r))
                return
            line = r["line"]
            if line in sl.installed and r.get("op", "read") == "read":
                metrics["l2_hits"] += 1
                r["state"] = "l2_hit"
                log(t, "l2", "lookup_hit", r["id"], slice=sl.idx)
                ev.push(t + l2_hit_r, 3, "l2_resp_ready", (sl, r))
                return
            metrics["l2_misses"] += 1
            for mi, m in sl.mshrs.items():
                if m["line"] == line:
                    m["reqs"].append(r)
                    r["state"] = "l2_waiting_fill"
                    r["mshr"] = mi
                    metrics["l2_mshr_merge"] += 1
                    log(t, "l2", "mshr_merge", r["id"], slice=sl.idx,
                        mshr=mi)
                    return
            free = None
            for i in range(l2_mshrs):
                if i not in sl.mshrs:
                    free = i
                    break
            if free is None:
                metrics["l2_mshr_full"] += 1
                log(t, "l2", "mshr_full", r["id"], slice=sl.idx)
                r["state"] = "l2_waiting_mshr"
                sl.mshr_wait.append(r)
                return
            sl.mshrs[free] = {"line": line, "reqs": [r]}
            r["state"] = "l2_waiting_fill"
            r["mshr"] = free
            metrics["l2_mshr_alloc"] += 1
            log(t, "l2", "mshr_alloc", r["id"], slice=sl.idx, mshr=free)
            ev.push(t + l2_issue_d, 1, "l2_issue_ready", (sl, free, r))

        def l2_issue_ready(t: int, sl, mi: int, r: dict) -> None:
            m = sl.mshrs.get(mi)
            if m is None or m["line"] != r["line"]:
                return
            txn = {"id": r["id"], "addr": r["addr"], "line": r["line"],
                   "op": r.get("op", "read"), "reqs": m["reqs"],
                   "enqueued": t, "sl": sl}
            sl.memq.append(txn)
            log(t, "l2", "fill_enqueue", r["id"], slice=sl.idx)
            schedule_l2_issue(t)

        def schedule_l2_issue(t: int) -> None:
            if not flags["l2_issue"]:
                flags["l2_issue"] = True
                ev.push(max(t, global_state["next_issue"]), 1,
                        "l2_issue_try", None)

        def ctrl_can_accept() -> bool:
            return (not ctl_enabled) or (len(ctrl_queue) < queue_depth)

        def l2_issue_port(t: int) -> None:
            flags["l2_issue"] = False
            if t < global_state["next_issue"]:
                schedule_l2_issue(global_state["next_issue"])
                return
            if len(l2_pending_global) >= wrapper_ids:
                return
            if ctl_enabled and not ctrl_can_accept():
                ev.push(t + 1, 1, "l2_issue_try", None)
                flags["l2_issue"] = True
                return
            cands = []
            for sl in l2_slices:
                if not sl.memq:
                    continue
                txn = sl.memq[0]
                if len(sl.pending) >= l2_depth:
                    continue
                conflict = False
                for p in sl.pending:
                    if p["line"] == txn["line"]:
                        conflict = True
                        break
                    if p.get("op") == "atomic" or txn.get("op") == "atomic":
                        conflict = True
                        break
                if conflict:
                    continue
                cands.append((sl, txn))
            if not cands:
                return
            if qos:
                qc = [{"addr": txn["addr"], "op": txn.get("op", "read"),
                       "age": min(255, max(0, t - txn.get("enqueued", t))),
                       "slice": sl.idx, "_sl": sl, "_txn": txn}
                      for sl, txn in cands]
                pick = qos_select(qc, global_state["open_row"],
                                  global_state["rr_slice"], ns)
                sl = pick["_sl"]
                txn = pick["_txn"]
                metrics["qos_grants"] += 1
                row = txn["addr"] >> 10
                if global_state["open_row"] is not None and \
                        row == global_state["open_row"]:
                    metrics["qos_row_hits"] += 1
                else:
                    metrics["qos_row_misses"] += 1
                op = txn.get("op", "read")
                if op == "atomic":
                    metrics["qos_atomic_picks"] += 1
                elif op == "write":
                    metrics["qos_write_picks"] += 1
                else:
                    metrics["qos_read_picks"] += 1
                if int(pick["age"]) > 0 and any(
                        int(c["age"]) < int(pick["age"])
                        for c in qc if c is not pick):
                    metrics["qos_age_picks"] += 1
            else:
                sl, txn = min(cands,
                              key=lambda st: ((st[0].idx -
                                               global_state["rr_slice"]) % ns,
                                              st[1]["id"]))
            # Backend admission before removing from slice transaction queue.
            if ctl_enabled and len(ctrl_queue) >= queue_depth:
                flags["l2_issue"] = True
                ev.push(t + 1, 1, "l2_issue_try", None)
                return
            sl.memq.popleft()
            row = txn["addr"] >> 10
            global_state["open_row"] = row
            p = {"line": txn["line"], "addr": txn["addr"],
                 "op": txn.get("op", "read"), "slice": sl,
                 "reqs": txn["reqs"], "sl": sl}
            sl.pending.append(p)
            l2_pending_global.append(p)
            metrics["l2_mem_issue"] += 1
            metrics["l2_peak_outstanding"] = max(
                metrics["l2_peak_outstanding"], len(l2_pending_global))
            metrics["l2_max_slice_pending"] = max(
                metrics["l2_max_slice_pending"], len(sl.pending))
            log(t, "l2", "mem_issue", txn["id"], slice=sl.idx,
                addr=hex(txn["addr"]), outstanding=len(l2_pending_global))
            global_state["rr_slice"] = (sl.idx + 1) % ns
            global_state["next_issue"] = t + 1
            if not ctl_enabled and not dram_enabled:
                ev.push(t + int(l2_cfg.get("mem_latency", 24)), 0,
                        "l2_mem_response", (sl, p))
            elif ctl_enabled:
                ctrl_submit(t, p)
            else:
                dram_submit(t, p)
            if any(s.memq for s in l2_slices):
                schedule_l2_issue(t + 1)

        def l2_mshr_release(t: int, sl) -> None:
            sl.release_sched = False
            while sl.mshr_wait:
                r = sl.mshr_wait[0]
                if r["state"] in ("done", "l2_done"):
                    sl.mshr_wait.popleft()
                    continue
                line = r["line"]
                if line in sl.installed:
                    sl.mshr_wait.popleft()
                    l2_lookup(t, sl, r)
                    continue
                mi = None
                for i, m in sl.mshrs.items():
                    if m["line"] == line:
                        mi = i
                        break
                if mi is not None:
                    sl.mshr_wait.popleft()
                    sl.mshrs[mi]["reqs"].append(r)
                    r["state"] = "l2_waiting_fill"
                    r["mshr"] = mi
                    metrics["l2_mshr_merge"] += 1
                    continue
                free = None
                for i in range(l2_mshrs):
                    if i not in sl.mshrs:
                        free = i
                        break
                if free is None:
                    break
                sl.mshr_wait.popleft()
                sl.mshrs[free] = {"line": line, "reqs": [r]}
                r["state"] = "l2_waiting_fill"
                r["mshr"] = free
                metrics["l2_mshr_alloc"] += 1
                log(t, "l2", "mshr_alloc", r["id"], slice=sl.idx, mshr=free)
                ev.push(t + l2_issue_d, 1, "l2_issue_ready",
                        (sl, free, r))
            if sl.mshr_wait and not sl.release_sched:
                sl.release_sched = True
                ev.push(t + 1, 1, "l2_mshr_release", (sl,))

        def l2_resp_ready(t: int, sl, r: dict) -> None:
            sl.resp_ready.append(r)
            log(t, "l2", "response_ready", r["id"], slice=sl.idx)
            if not flags["l2_resp"]:
                flags["l2_resp"] = True
                ev.push(t, 3, "l2_resp_try", None)

        def l2_resp_port(t: int) -> None:
            flags["l2_resp"] = False
            ready = []
            for sl in l2_slices:
                for r in sl.resp_ready:
                    ready.append((sl, r))
            if not ready:
                return
            ready.sort(key=lambda sr: (sr[0].idx, sr[1]["id"]))
            sl, r = ready[0]
            sl.resp_ready.remove(r)
            if r.get("slot_id") in sl.slots:
                del sl.slots[r["slot_id"]]
            r["state"] = "l2_done"
            lid = r["id"]
            parent = l2_parents.get(lid)
            if parent is not None and parent.get("l1_mshr") is not None:
                l1_fill_complete(t, lid)
            elif parent is not None:
                l2_parents.pop(lid, None)
                for pid in parent.get("parents", []):
                    if pid in top_reqs:
                        top_reqs[pid]["state"] = "done"
                        finish[pid] = t
                        metrics["responses"] += 1
                        log(t, "top", "response", pid)
            log(t, "l2", "response", r["id"], slice=sl.idx)
            if any(s.resp_ready for s in l2_slices):
                flags["l2_resp"] = True
                ev.push(t + 1, 3, "l2_resp_try", None)

        def l2_mem_response(t: int, sl, p: dict) -> None:
            t_bank = reserve_bank(sl, p["addr"], t, "fill")
            if t_bank > t:
                ev.push(t_bank, 0, "l2_mem_response", (sl, p))
                return
            if p in l2_pending_global:
                l2_pending_global.remove(p)
            if p in sl.pending:
                sl.pending.remove(p)
            line = p["line"]
            sl.installed.add(line)
            mi = None
            for i, m in sl.mshrs.items():
                if m["line"] == line:
                    mi = i
                    break
            if mi is not None:
                del sl.mshrs[mi]
            log(t, "l2", "fill_complete", p["reqs"][0]["id"] if p["reqs"]
                else 0, slice=sl.idx, addr=hex(p["addr"]))
            for r in p["reqs"]:
                if r["state"] == "l2_waiting_fill":
                    r["state"] = "l2_fill_done"
                    ev.push(t + l2_fill_r, 3, "l2_resp_ready", (sl, r))
            if any(s.memq for s in l2_slices):
                schedule_l2_issue(t + 1)
            if sl.mshr_wait and not sl.release_sched:
                sl.release_sched = True
                ev.push(t + l2_release, 1, "l2_mshr_release", (sl,))

        # ------------------------------------- controller / DRAM back-end
        def ctrl_bank_row(addr: int) -> tuple[int, int]:
            line = addr // line_bytes
            return line % banks, addr >> 10

        ctrl_queue: deque = deque()
        ctrl_state = {
            "active": None, "active_until": 0, "refresh_until": 0,
            "next_refresh": refresh_interval if (ctl_enabled and
                                                 refresh_interval > 0)
            else None,
            "refresh_due": False, "open_rows": [None] * banks,
            "pending_out": {}, "accepted_at": {}, "wait_cycles": {},
        }

        def ctrl_submit(t: int, p: dict) -> None:
            metrics["ctrl_requests"] += 1
            ctrl_state["accepted_at"][p["reqs"][0]["id"]
                                      if p["reqs"] else 0] = t
            ctrl_queue.append(p)
            metrics["ctrl_max_queue"] = max(metrics["ctrl_max_queue"],
                                            len(ctrl_queue))
            log(t, "ctrl", "enqueue", p["reqs"][0]["id"] if p["reqs"] else 0,
                addr=hex(p["addr"]), queue=len(ctrl_queue))
            ctrl_maybe_start(t)

        def ctrl_maybe_start(t: int) -> None:
            nonlocal ctrl_queue
            if not ctl_enabled:
                return
            if ctrl_state["active"] is not None or \
                    ctrl_state["refresh_until"] > t:
                return
            if ctrl_state["refresh_due"] or (
                    ctrl_state["next_refresh"] is not None
                    and t >= ctrl_state["next_refresh"]):
                metrics["ctrl_refreshes"] += 1
                metrics["ctrl_refresh_active_cycles"] += refresh_cycles
                ctrl_state["refresh_until"] = t + refresh_cycles
                ctrl_state["open_rows"] = [None] * banks
                ctrl_state["refresh_due"] = False
                if ctrl_state["next_refresh"] is not None:
                    ctrl_state["next_refresh"] = t + refresh_interval
                log(t, "ctrl", "refresh_start", 0, cycles=refresh_cycles)
                ev.push(t + refresh_cycles, 0, "ctrl_refresh_done", None)
                return
            if not ctrl_queue:
                return
            # Prefer open-row hit, then oldest queue entry.
            best = None
            best_key = None
            for idx, p in enumerate(ctrl_queue):
                bank, row = ctrl_bank_row(p["addr"])
                hit = ctrl_state["open_rows"][bank] == row
                key = (1 if hit else 0, -idx)
                if best_key is None or key > best_key:
                    best_key = key
                    best = (idx, p, hit, bank, row)
            idx, p, hit, bank, row = best
            del ctrl_queue[idx]
            ctrl_state["open_rows"][bank] = row
            if hit:
                metrics["ctrl_row_hits"] += 1
            else:
                metrics["ctrl_row_misses"] += 1
            service = hit_base if hit else hit_base + miss_extra
            active_cycles = service + active_overhead
            metrics["ctrl_grants"] += 1
            metrics["ctrl_active_cycles"] += active_cycles
            # bank conflict observation (same bank queued behind grant)
            same_bank = sum(1 for q in ctrl_queue
                            if ctrl_bank_row(q["addr"])[0] == bank)
            if same_bank:
                metrics["ctrl_bank_conflicts"] += same_bank
            p["_ctrl_hit"] = hit
            p["_ctrl_bank"] = bank
            p["_ctrl_row"] = row
            p["_ctrl_service"] = service
            p["_ctrl_active_cycles"] = active_cycles
            p["_ctrl_latency"] = service + latency_overhead
            ctrl_state["active"] = p
            ctrl_state["active_until"] = t + active_cycles
            log(t, "ctrl", "grant", p["reqs"][0]["id"] if p["reqs"] else 0,
                bank=bank, row=row, hit=hit, active_cycles=active_cycles)
            ev.push(t + active_cycles, 0, "ctrl_service_done", p)

        def ctrl_service_done(t: int, p: dict) -> None:
            if ctrl_state["active"] is p:
                ctrl_state["active"] = None
            metrics["ctrl_responses"] += 1
            if dram_enabled:
                dram_submit(t, p)
            else:
                def deliver(now=p, tnow=t):
                    pass
                ev.push(t + latency_overhead, 0, "l2_mem_response",
                        (p["slice"], p))
            ctrl_maybe_start(t)

        def ctrl_refresh_done(t: int) -> None:
            if ctrl_state["refresh_until"] <= t:
                ctrl_maybe_start(t)

        def ctrl_refresh_tick(t: int) -> None:
            if ctrl_state["active"] is not None or \
                    ctrl_state["refresh_until"] > t:
                ctrl_state["refresh_due"] = True
                metrics["ctrl_refresh_deferred"] += 1
            elif ctrl_state["next_refresh"] is not None and \
                    t >= ctrl_state["next_refresh"]:
                ctrl_state["refresh_due"] = True
            if ctrl_state["next_refresh"] is not None:
                ev.push(t + refresh_interval, 0, "ctrl_refresh_tick", None)

        dram_wait: deque = deque()
        dram_active: list[dict] = []

        def dram_submit(t: int, p: dict) -> None:
            dram_wait.append(p)
            dram_pump(t)

        def dram_pump(t: int) -> None:
            while dram_wait and len(dram_active) < dram_conc:
                p = dram_wait.popleft()
                response_at = t + dram_latency + line_cycles
                p["_dram_response_at"] = response_at
                dram_active.append(p)
                metrics["dram_requests"] += 1
                metrics["dram_peak_inflight"] = max(
                    metrics["dram_peak_inflight"], len(dram_active))
                metrics["dram_busy_cycles"] += line_cycles
                log(t, "dram", "request",
                    p["reqs"][0]["id"] if p["reqs"] else 0,
                    addr=hex(p["addr"]), response_at=response_at)
                ev.push(response_at, 0, "dram_response", p)

        def dram_response(t: int, p: dict) -> None:
            if p in dram_active:
                dram_active.remove(p)
            metrics["dram_responses"] += 1
            log(t, "dram", "response",
                p["reqs"][0]["id"] if p["reqs"] else 0,
                addr=hex(p["addr"]))
            # controller latency overhead remains visible after DRAM return
            ev.push(t + latency_overhead, 0, "l2_mem_response",
                    (p["slice"], p))
            dram_pump(t)

        if ctl_enabled and refresh_interval > 0:
            ev.push(refresh_interval, 0, "ctrl_refresh_tick", None)

        # initial scheduling
        schedule_l1_input(1)

        l2_input_count = 0
        while ev and len(finish) < len(top_reqs):
            t, kind, data = ev.pop()
            if t > self.max_time:
                break
            if kind == "l1_input_try":
                l1_input_try(t)
            elif kind == "l1_lookup":
                l1_lookup(t, data[0])
            elif kind == "l1_l2_issue":
                l1_l2_issue(t, data[0])
            elif kind == "l1_mshr_release":
                l1_mshr_release(t)
            elif kind == "l1_resp_ready":
                l1_resp_ready(t, data[0])
            elif kind == "l1_resp_try":
                l1_resp_port(t)
            elif kind == "l2_input_try":
                l2_input_try(t)
            elif kind == "l2_lookup":
                l2_lookup(t, data[0], data[1])
            elif kind == "l2_issue_ready":
                l2_issue_ready(t, *data)
            elif kind == "l2_issue_try":
                l2_issue_port(t)
            elif kind == "l2_resp_ready":
                l2_resp_ready(t, data[0], data[1])
            elif kind == "l2_resp_try":
                l2_resp_port(t)
            elif kind == "l2_mshr_release":
                l2_mshr_release(t, data[0])
            elif kind == "l2_mem_response":
                l2_mem_response(t, data[0], data[1])
            elif kind == "ctrl_service_done":
                ctrl_service_done(t, data)
            elif kind == "ctrl_refresh_done":
                ctrl_refresh_done(t)
            elif kind == "ctrl_refresh_tick":
                ctrl_refresh_tick(t)
            elif kind == "dram_response":
                dram_response(t, data)

        cycles = max(finish.values()) if finish else None
        return {
            "cycles": cycles,
            "finish": finish,
            "responses": len(finish),
            "metrics": metrics,
            "trace": trace if self.record_events else [],
        }


# ---------------------------------------------------------- fit / validation


def _l2_event_params_from_geometry(obs_geom: dict,
                                   fit_params: dict) -> dict:
    return {
        "line_bytes": int(obs_geom["line_bytes"]),
        "pipe_depth": int(obs_geom["pipe_depth"]),
        "wrapper_ext_ids": int(obs_geom["wrapper_ext_ids"]),
        "l2_mshrs": int(obs_geom["l2_mshrs"]),
        "l2_req_slots": int(obs_geom["l2_req_slots"]),
        "lookup_cycles": int(fit_params["lookup_cycles"]),
        "issue_cycles": int(fit_params["issue_cycles"]),
        "fill_response_cycles": int(fit_params["fill_response_cycles"]),
        "hit_response_cycles": int(fit_params["hit_response_cycles"]),
        "mshr_release_cycles": int(fit_params["mshr_release_cycles"]),
    }


def _burst_row_prediction(row: dict, geom: dict, p: dict) -> dict:
    reqs = burst_requests(int(geom.get("requests", 15)))
    model = L2EventModel(
        nslices=int(row["slices"]), pipe=(row["mode"] == "pipe"),
        pipe_depth=int(p["pipe_depth"]),
        wrapper_ids=int(p["wrapper_ext_ids"]),
        mshrs=int(p["l2_mshrs"]), slots=int(p["l2_req_slots"]),
        line_bytes=int(p["line_bytes"]),
        lookup_cycles=int(p["lookup_cycles"]),
        issue_cycles=int(p["issue_cycles"]),
        fill_response_cycles=int(p["fill_response_cycles"]),
        hit_response_cycles=int(p["hit_response_cycles"]),
        mshr_release_cycles=int(p["mshr_release_cycles"]),
        mem_latency=int(geom["mem_latency"]),
        record_events=False,
    )
    res = model.run(reqs)
    return {
        "cycles": res["cycles"],
        "peak_outstanding": res["metrics"]["peak_outstanding"],
        "metrics": res["metrics"],
        "trace": res["trace"],
    }


def fit_parameters(obs: dict) -> dict:
    """Deterministic grid refit of the L2 event latencies on the fit split.

    Only declared fit rows are used.  The objective is the sum of squared
    percentage errors of predicted cycles against the recorded rows.  Ties
    are broken deterministically by the rounded objective, then absolute
    error sum, then parameter tuple.  The held-out rows are never read here.
    """
    burst = obs["l2_event_burst"]
    geom = burst["geometry"]
    split = burst["fit_split"]
    fit_pipe = set(int(x) for x in split["pipe_slices"])
    fit_serial = set(int(x) for x in split["serial_slices"])
    fit_rows = [row for row in burst["rows"]
                if (row["mode"] == "pipe" and int(row["slices"]) in fit_pipe)
                or (row["mode"] == "serial" and
                    int(row["slices"]) in fit_serial)]
    best = None
    for release in range(0, 21):
        for issue in range(1, 6):
            for fill in range(1, 6):
                candidate = {
                    "lookup_cycles": 1,
                    "issue_cycles": issue,
                    "fill_response_cycles": fill,
                    "hit_response_cycles": 3,
                    "mshr_release_cycles": release,
                }
                p = _l2_event_params_from_geometry(geom, candidate)
                errs = []
                for row in fit_rows:
                    pred = _burst_row_prediction(row, geom, p)["cycles"]
                    errs.append(_pct(pred, int(row["cycles"])))
                obj = sum(e * e for e in errs)
                key = (round(obj, 9), round(sum(abs(e) for e in errs), 9),
                       release, issue, fill)
                if best is None or key < best[0]:
                    best = (key, candidate)
    assert best is not None
    fitted = dict(best[1])
    # Fixed structural attributes are included so the baseline stays
    # self-describing and fit comparison covers the whole sub-model.
    return {
        "l2_event": {
            "geometry": {
                "line_bytes": int(geom["line_bytes"]),
                "pipe_depth": int(geom["pipe_depth"]),
                "wrapper_ext_ids": int(geom["wrapper_ext_ids"]),
                "l2_mshrs": int(geom["l2_mshrs"]),
                "l2_req_slots": int(geom["l2_req_slots"]),
                "requests": int(geom.get("requests", 15)),
                "mem_latency": int(geom["mem_latency"]),
            },
            "timing": fitted,
        }
    }


def _l2_model_config(data: dict, *, pipe: bool, nslices: int) -> dict:
    p = data["parameters"]["l2_event"]
    g = p["geometry"]
    t = p["timing"]
    return {
        "nslices": int(nslices), "pipe": bool(pipe),
        "pipe_depth": int(g["pipe_depth"]),
        "wrapper_ids": int(g["wrapper_ext_ids"]),
        "mshrs": int(g["l2_mshrs"]), "slots": int(g["l2_req_slots"]),
        "line_bytes": int(g["line_bytes"]),
        "lookup_cycles": int(t["lookup_cycles"]),
        "issue_cycles": int(t["issue_cycles"]),
        "fill_response_cycles": int(t["fill_response_cycles"]),
        "hit_response_cycles": int(t["hit_response_cycles"]),
        "mshr_release_cycles": int(t["mshr_release_cycles"]),
    }


def validate_l2_event(obs: dict, p_event: dict,
                      split: dict) -> dict:
    burst = obs
    geom = burst["geometry"]
    rows = []
    for row in burst["rows"]:
        p = _l2_event_params_from_geometry(geom, {
            "lookup_cycles": int(p_event["l2_event"]["timing"]
                                 ["lookup_cycles"]),
            "issue_cycles": int(p_event["l2_event"]["timing"]
                                ["issue_cycles"]),
            "fill_response_cycles": int(p_event["l2_event"]["timing"]
                                        ["fill_response_cycles"]),
            "hit_response_cycles": int(p_event["l2_event"]["timing"]
                                       ["hit_response_cycles"]),
            "mshr_release_cycles": int(p_event["l2_event"]["timing"]
                                       ["mshr_release_cycles"]),
        })
        pred = _burst_row_prediction(row, geom, p)
        is_fit = ((row["mode"] == "pipe" and
                   int(row["slices"]) in set(split["pipe_slices"]))
                  or (row["mode"] == "serial" and
                      int(row["slices"]) in set(split["serial_slices"])))
        rows.append({
            "group": row["mode"],
            "name": row["name"],
            "slices": int(row["slices"]),
            "fit": is_fit,
            "measured": int(row["cycles"]),
            "predicted": pred["cycles"],
            "error_pct": _pct(pred["cycles"], int(row["cycles"])),
            "measured_peak": int(row.get("peak_outstanding", 0)),
            "predicted_peak": int(pred["peak_outstanding"]),
            "peak_ok": int(row.get("peak_outstanding", 0)) ==
            int(pred["peak_outstanding"]),
        })
    fit_rows = [r for r in rows if r["fit"]]
    hold_rows = [r for r in rows if not r["fit"]]
    return {
        "rows": rows,
        "fit": _row_metrics(fit_rows),
        "holdout": _row_metrics(hold_rows),
        "all": _row_metrics(rows),
        "peak_ok": all(r["peak_ok"] for r in rows),
    }


def validate_mem_controller(obs: dict, p: dict) -> dict:
    rows = []
    cap_pred = memctl_capability(p)
    cap_meas = obs["host_mmio"]["opt_in_cap"]
    cap_meas = int(cap_meas, 0) if isinstance(cap_meas, str) else int(cap_meas)
    rows.append({"name": "memctl_cap", "measured": cap_meas,
                 "predicted": cap_pred, "exact": cap_pred == cap_meas})
    st = obs["standalone"]
    for name, hit, meas_key in (
        ("single_row_hit_latency", True, "single_row_hit_latency"),
        ("single_row_miss_latency", False, "single_row_miss_latency"),
    ):
        pred = memctl_latency(hit, p)
        meas = int(st[meas_key])
        rows.append({"name": name, "measured": meas, "predicted": pred,
                     "exact": pred == meas})
    rows.append({
        "name": "standalone_active_cycles",
        "measured": int(st["active_cycles"]),
        "predicted": memctl_active_cycles(int(st["row_hits"]),
                                          int(st["row_misses"]), p),
        "exact": memctl_active_cycles(int(st["row_hits"]),
                                      int(st["row_misses"]), p)
        == int(st["active_cycles"]),
    })
    rows.append({
        "name": "standalone_refresh_active",
        "measured": int(st["refresh_active_cycles"]),
        "predicted": memctl_refresh_active_cycles(int(st["refreshes"]), p),
        "exact": memctl_refresh_active_cycles(int(st["refreshes"]), p)
        == int(st["refresh_active_cycles"]),
    })
    rows.append({
        "name": "standalone_max_queue",
        "measured": int(st["max_queue"]),
        "predicted": int(p["queue_depth"]),
        "exact": int(st["max_queue"]) == int(p["queue_depth"]),
    })
    for r in obs["full_rtl"]:
        pred = memctl_active_cycles(int(r["row_hits"]),
                                    int(r["row_misses"]), p)
        rows.append({"name": f"{r['name']}_active_cycles",
                     "measured": int(r["active_cycles"]),
                     "predicted": pred,
                     "exact": pred == int(r["active_cycles"])})

    # Event-driven single-request contract: the event controller's
    # acceptance-to-response latency must match the recorded 4/8 values.
    event_rows = []
    for name, addr, want in (
        ("event_row_hit", 0x1000, int(st["single_row_hit_latency"])),
        ("event_row_miss", 0x1000, int(st["single_row_miss_latency"])),
    ):
        # Two requests to same row: first miss (8), second hit (4).
        if name == "event_row_hit":
            reqs = [
                {"id": 1, "addr": 0x1000, "arrival": 1},
                {"id": 2, "addr": 0x1100, "arrival": 20},
            ]
            res = MemControllerEventModel(p).run(reqs)
            lat = res["finish"][2] - 20
        else:
            reqs = [{"id": 1, "addr": 0x1000, "arrival": 1}]
            res = MemControllerEventModel(p).run(reqs)
            lat = res["finish"][1] - 1
        event_rows.append({"name": name, "measured": want, "predicted": lat,
                           "exact": lat == want,
                           "cycles": res["cycles"]})
    return {
        "rows": rows,
        "event_rows": event_rows,
        "all_exact": all(r["exact"] for r in rows + event_rows),
    }


def validate_row_fixture(obs: dict, p_event: dict) -> dict:
    """Validate recorded row-locality fixture shape + QoS direction fixture.

    The recorded RTL row-locality cycles are retained as fixtures; the
    simplified event model does not claim to reproduce the RTL slot-priority
    cycle totals in the FR-FCFS case.  The QoS selection policy itself is
    checked deterministically on candidate sets and on a synthetic trace.
    """
    rf = obs["row_locality_fixture"]
    rows = []
    for r in rf["cases"]:
        slices = int(r["slices"])
        rr = int(r["round_robin_cycles"])
        qos = int(r["row_first_cycles"])
        rows.append({
            "slices": slices,
            "round_robin_cycles": rr,
            "row_first_cycles": qos,
            "row_penalty_cycles": int(rf["row_penalty_cycles"]),
            "mem_latency_cycles": int(rf["mem_latency_cycles"]),
            "reads": int(rf["reads"]),
            "rows": int(rf["rows"]),
            "direction_ok": qos <= rr,
        })
    # Pure scheduler policy vector: open row hit wins over class/age; class
    # priority wins; oldest age wins; round-robin breaks ties.
    cands = [
        {"addr": 0x4000, "op": "read", "age": 5, "slice": 0},   # row 0x10
        {"addr": 0x4004, "op": "read", "age": 1, "slice": 1},
    ]
    pick_hit = qos_select(cands, open_row=0x10, rr_slice=1, nslices=2)
    cands_cls = [
        {"addr": 0x4000, "op": "read", "age": 1, "slice": 0},
        {"addr": 0x4400, "op": "atomic", "age": 0, "slice": 1},
    ]
    pick_cls = qos_select(cands_cls, open_row=0x11, rr_slice=0, nslices=2)
    cands_age = [
        {"addr": 0x4400, "op": "read", "age": 7, "slice": 0},
        {"addr": 0x4404, "op": "read", "age": 3, "slice": 1},
    ]
    pick_age = qos_select(cands_age, open_row=0x11, rr_slice=1, nslices=2)
    policy_ok = (
        pick_hit is cands[0] and
        pick_cls is cands_cls[1] and
        pick_age is cands_age[0]
    )
    # Synthetic interleaved two-slice row-affinity trace where both slices
    # have ready external candidates; QoS should not be worse than RR.
    def synth(qos: bool) -> dict:
        reqs = []
        req_id = 1
        # interleave slices so input FIFO does not starve either slice
        for k in range(8):
            row = 0xC00 // 16 + 0
            line = row * 16 + 0 + k * 2
            reqs.append({"id": req_id, "addr": line * 64 + 4,
                         "op": "read"})
            req_id += 1
            if k < 7:
                row = 0xC00 // 16 + 1
                line = row * 16 + 1 + k * 2
                reqs.append({"id": req_id, "addr": line * 64 + 4,
                             "op": "read"})
                req_id += 1
        cfg = _l2_model_config({"parameters": p_event}, pipe=True, nslices=2)
        cfg.update({"mem_latency": 8, "row_penalty": 16,
                    "qos": qos, "record_events": True})
        return L2EventModel(**cfg).run(reqs)

    rr_res = synth(False)
    qos_res = synth(True)
    return {
        "rows": rows,
        "fixture_ok": all(r["direction_ok"] for r in rows),
        "policy_ok": policy_ok,
        "synthetic_rr_cycles": rr_res["cycles"],
        "synthetic_qos_cycles": qos_res["cycles"],
        "synthetic_qos_no_worse": qos_res["cycles"] <= rr_res["cycles"],
        "synthetic_qos_row_hits": qos_res["metrics"]["qos_row_hits"],
    }


def _hierarchy_contract(obs: dict) -> dict:
    c = obs["hierarchy_contract"]
    return {
        "l1": dict(c["l1"]),
        "l2": dict(c["l2"]),
        "mem_controller": dict(c["mem_controller"]),
        "dram": dict(c["dram"]),
    }


def _hierarchy_trace_scenario(obs: dict, p_event: dict,
                              qos: bool = True,
                              l2_mshrs: int | None = None,
                              l2_slices: int = 2) -> dict:
    contract = _hierarchy_contract(obs)
    cfg = {
        "l1": dict(contract["l1"]),
        "l2": dict(contract["l2"]),
        "mem_controller": dict(contract["mem_controller"]),
        "dram": dict(contract["dram"]),
    }
    cfg["l2"].update({
        "slices": int(l2_slices),
        "line_bytes": int(p_event["l2_event"]["geometry"]["line_bytes"]),
        "mshrs": int(l2_mshrs if l2_mshrs is not None
                     else p_event["l2_event"]["geometry"]["l2_mshrs"]),
        "slots": int(p_event["l2_event"]["geometry"]["l2_req_slots"]),
        "pipe_depth": int(p_event["l2_event"]["geometry"]["pipe_depth"]),
        "wrapper_ext_ids": int(p_event["l2_event"]["geometry"]
                               ["wrapper_ext_ids"]),
        "lookup_cycles": int(p_event["l2_event"]["timing"]["lookup_cycles"]),
        "issue_cycles": int(p_event["l2_event"]["timing"]["issue_cycles"]),
        "fill_response_cycles": int(p_event["l2_event"]["timing"]
                                    ["fill_response_cycles"]),
        "hit_response_cycles": int(p_event["l2_event"]["timing"]
                                   ["hit_response_cycles"]),
        "mshr_release_cycles": int(p_event["l2_event"]["timing"]
                                   ["mshr_release_cycles"]),
        "qos": bool(qos),
    })
    # Deterministic synthetic mixed trace (24 requests): cold misses across
    # both slices/banks, repeated lines, read/write/atomic same-line ordering
    # and multiple 1 KiB rows.
    reqs = []
    ids = 0
    base = 0x10000
    for i in range(12):
        ids += 1
        addr = base + (i // 4) * 0x400 + (i % 4) * 64 + 4
        op = "read" if i % 3 else "write"
        reqs.append({"id": ids, "addr": addr, "op": op})
    # Same-line sequence: read, write, read, atomic, read
    line = base + 0x3000
    for op in ("read", "write", "read", "atomic", "read"):
        ids += 1
        reqs.append({"id": ids, "addr": line + 4, "op": op})
    # Remaining cold lines in a second row / other banks.
    for i in range(7):
        ids += 1
        addr = base + 0x8000 + i * 64 + 4
        reqs.append({"id": ids, "addr": addr, "op": "read"})
    model = HierarchyEventModel(cfg, record_events=True)
    return model.run(reqs)


def validate_hierarchy(obs: dict, p_event: dict) -> dict:
    contract = _hierarchy_contract(obs)
    res = _hierarchy_trace_scenario(obs, p_event, qos=True)
    res2 = _hierarchy_trace_scenario(obs, p_event, qos=True)
    trace = res["trace"]
    metrics = res["metrics"]
    events_by_id: dict[int, list[dict]] = {}
    for e in trace:
        if e.get("level") in ("l1", "l2", "ctrl", "dram", "top"):
            events_by_id.setdefault(int(e["id"]), []).append(e)
    base_order = {"l1": 0, "l2": 1, "ctrl": 2, "dram": 3, "top": 4}
    order_ok = True
    causality_ok = True
    for rid, evs in events_by_id.items():
        # per-event cycle monotonicity by sequence order
        for a, b in zip(evs, evs[1:]):
            if int(b["cycle"]) < int(a["cycle"]):
                order_ok = False
        kinds = [(e["level"], e["event"]) for e in evs]
        # same-level l1/l2 accept before response
        for lvl in ("l1", "l2"):
            acc = [e for e in evs if e["level"] == lvl and
                   e["event"] == "accept"]
            rsp = [e for e in evs if e["level"] == lvl and
                   e["event"] == "response"]
            for a in acc:
                for b in rsp:
                    if int(b["cycle"]) < int(a["cycle"]):
                        causality_ok = False
    deterministic = (
        res["cycles"] == res2["cycles"] and
        res["metrics"] == res2["metrics"] and
        res["finish"] == res2["finish"] and
        trace == res2["trace"]
    )
    capacity_ok = (
        metrics["l1_peak_outstanding"] <= int(contract["l1"]["slots"]) and
        metrics["l2_peak_outstanding"] <=
        int(contract["l2"]["wrapper_ext_ids"]) and
        metrics["l2_max_slice_pending"] <=
        int(contract["l2"]["pipe_depth"]) and
        metrics["ctrl_max_queue"] <=
        int(contract["mem_controller"]["queue_depth"]) and
        metrics["dram_peak_inflight"] <=
        int(contract["dram"]["concurrency"])
    )
    ctrl_active_ok = (
        metrics["ctrl_active_cycles"] ==
        memctl_active_cycles(metrics["ctrl_row_hits"],
                             metrics["ctrl_row_misses"],
                             contract["mem_controller"])
    )
    dram_ok = (
        metrics["dram_requests"] == metrics["dram_responses"] and
        metrics["dram_peak_inflight"] <= int(contract["dram"]["concurrency"])
    )
    # Backpressure direction: reducing L2 MSHRs from 4 to 2 must not reduce
    # modeled cycles and should expose MSHR-full events.
    tight = _hierarchy_trace_scenario(obs, p_event, qos=True, l2_mshrs=2)
    direction_ok = (
        tight["cycles"] >= res["cycles"] and
        tight["metrics"]["l2_mshr_full"] > 0 and
        tight["metrics"]["l2_peak_outstanding"] <=
        int(contract["l2"]["wrapper_ext_ids"])
    )
    # Same-line ordering: read request before atomic must complete no later
    # than atomic response (serialized by input conflict rules).
    same_line_ids = list(range(13, 18))
    line_resp = [(pid, res["finish"].get(pid)) for pid in same_line_ids]
    same_line_order_ok = all(
        line_resp[i][1] is not None and line_resp[i + 1][1] is not None and
        line_resp[i][1] <= line_resp[i + 1][1]
        for i in range(len(line_resp) - 1)
    )
    response_pairs_ok = (
        len(res["finish"]) == 24 and
        all(rid in res["finish"] for rid in
            range(1, 25))
    )
    return {
        "cycles": res["cycles"],
        "metrics": metrics,
        "trace_events": len(trace),
        "trace_sample": trace[:20],
        "order_ok": order_ok,
        "causality_ok": causality_ok,
        "capacity_ok": capacity_ok,
        "deterministic": deterministic,
        "ctrl_active_ok": ctrl_active_ok,
        "dram_ok": dram_ok,
        "direction_ok": direction_ok,
        "tight_cycles": tight["cycles"],
        "tight_metrics": tight["metrics"],
        "same_line_order_ok": same_line_order_ok,
        "response_pairs_ok": response_pairs_ok,
        "line_responses": line_resp,
    }


def validate_all(data: dict) -> dict:
    obs = data["observations"]
    p = data["parameters"]
    burst_obs = obs["l2_event_burst"]
    return {
        "model_version": data["model_version"],
        "l2_event_burst": validate_l2_event(
            burst_obs, p, burst_obs["fit_split"]),
        "row_locality_fixture": validate_row_fixture(burst_obs, p),
        "mem_controller": validate_mem_controller(
            obs["mem_controller"], obs["mem_controller"]["params"]),
        "hierarchy": validate_hierarchy(obs, p),
    }


def check_budgets(validation: dict, budgets: dict) -> list[str]:
    failures = []
    l2 = validation["l2_event_burst"]
    b = budgets["l2_event_burst"]
    if b.get("peak_exact", True) and not l2["peak_ok"]:
        failures.append("l2_event_burst: peak outstanding mismatch")
    for key, label in (("fit", "fit"), ("holdout", "holdout")):
        if l2[key]["mape_pct"] > float(b[f"{label}_mape_pct"]):
            failures.append(
                f"l2_event_burst {label} MAPE "
                f"{l2[key]['mape_pct']:.2f}% > "
                f"{b[f'{label}_mape_pct']}%")
        if abs(l2[key]["worst_pct"]) > float(b["worst_pct"]):
            failures.append(
                f"l2_event_burst {label} worst "
                f"{l2[key]['worst_pct']:+.2f}% > +/-{b['worst_pct']}%")
    if budgets.get("row_locality", {}).get("direction_and_policy", True):
        rf = validation["row_locality_fixture"]
        if not rf["fixture_ok"]:
            failures.append("row_locality_fixture: recorded direction failed")
        if not rf["policy_ok"]:
            failures.append("row_locality_fixture: QoS policy check failed")
        if not rf["synthetic_qos_no_worse"]:
            failures.append("row_locality_fixture: synthetic QoS worse than RR")
    mc = validation["mem_controller"]
    if budgets["mem_controller"]["exact"] and not mc["all_exact"]:
        failures.append("mem_controller: an exact check failed")
    h = validation["hierarchy"]
    hb = budgets["hierarchy_trace"]
    checks = [
        ("order_ok", "trace order"),
        ("causality_ok", "causality"),
        ("capacity_ok", "bounded capacities"),
        ("deterministic", "determinism"),
        ("ctrl_active_ok", "controller active cycles"),
        ("dram_ok", "DRAM request/response pairing"),
        ("direction_ok", "MSHR backpressure direction"),
        ("same_line_order_ok", "same-line ordering"),
        ("response_pairs_ok", "request/response pairing"),
    ]
    for key, label in checks:
        if hb.get(key, True) and not h[key]:
            failures.append(f"hierarchy_trace: {label} failed")
    return failures


def print_report(validation: dict) -> None:
    print(f"model: {validation['model_version']}")
    l2 = validation["l2_event_burst"]
    print("\n== L2 event-queue burst calibration (recorded RTL rows) ==")
    print("| case | fit | measured | predicted | error | peak |")
    print("|---|---|---:|---:|---:|---|")
    for r in l2["rows"]:
        tag = "fit" if r["fit"] else "held-out"
        print(f"| {r['name']} | {tag} | {r['measured']} | "
              f"{r['predicted']} | {r['error_pct']:+.2f}% | "
              f"{r['predicted_peak']}/{r['measured_peak']} |")
    print(f"fit MAPE {l2['fit']['mape_pct']:.2f}% worst "
          f"{l2['fit']['worst_pct']:+.2f}% | held-out MAPE "
          f"{l2['holdout']['mape_pct']:.2f}% worst "
          f"{l2['holdout']['worst_pct']:+.2f}% | "
          f"peak_ok={l2['peak_ok']}")

    rf = validation["row_locality_fixture"]
    print("\n== Recorded row-locality fixture / QoS scheduler ==")
    for r in rf["rows"]:
        print(f"slices={r['slices']} rr={r['round_robin_cycles']} "
              f"row_first={r['row_first_cycles']} "
              f"direction_ok={r['direction_ok']}")
    print(f"fixture_ok={rf['fixture_ok']} policy_ok={rf['policy_ok']} "
          f"synthetic rr={rf['synthetic_rr_cycles']} "
          f"qos={rf['synthetic_qos_cycles']} "
          f"qos_no_worse={rf['synthetic_qos_no_worse']} "
          f"qos_row_hits={rf['synthetic_qos_row_hits']}")

    mc = validation["mem_controller"]
    print("\n== Memory controller contract (recorded RTL exact) ==")
    print("| check | measured | predicted | exact |")
    print("|---|---:|---:|---|")
    for r in mc["rows"] + mc["event_rows"]:
        print(f"| {r['name']} | {r['measured']} | {r['predicted']} | "
              f"{r['exact']} |")
    print(f"all_exact={mc['all_exact']}")

    h = validation["hierarchy"]
    m = h["metrics"]
    print("\n== Structural hierarchy event trace (synthetic scenario) ==")
    print(f"cycles={h['cycles']} responses={h['response_pairs_ok']} "
          f"trace_events={h['trace_events']}")
    print(f"L1 hits/misses={m['l1_hits']}/{m['l1_misses']} "
          f"mshr_alloc/merge/full={m['l1_mshr_alloc']}/"
          f"{m['l1_mshr_merge']}/{m['l1_mshr_full']} "
          f"peak_out={m['l1_peak_outstanding']}")
    print(f"L2 hits/misses={m['l2_hits']}/{m['l2_misses']} "
          f"mshr_alloc/merge/full={m['l2_mshr_alloc']}/"
          f"{m['l2_mshr_merge']}/{m['l2_mshr_full']} "
          f"issue={m['l2_mem_issue']} peak_out={m['l2_peak_outstanding']} "
          f"max_slice_pending={m['l2_max_slice_pending']}")
    print(f"bank parallel/conflict={m['bank_parallel_cycles']}/"
          f"{m['bank_conflict_cycles']} "
          f"qos grants/hits/misses={m['qos_grants']}/"
          f"{m['qos_row_hits']}/{m['qos_row_misses']}")
    print(f"controller queue_max={m['ctrl_max_queue']} "
          f"grants={m['ctrl_grants']} hits/misses="
          f"{m['ctrl_row_hits']}/{m['ctrl_row_misses']} "
          f"active={m['ctrl_active_cycles']} refreshes="
          f"{m['ctrl_refreshes']} refresh_deferred="
          f"{m['ctrl_refresh_deferred']}")
    print(f"DRAM req/resp={m['dram_requests']}/{m['dram_responses']} "
          f"peak_inflight={m['dram_peak_inflight']} "
          f"busy_cycles={m['dram_busy_cycles']}")
    print(f"order_ok={h['order_ok']} causality_ok={h['causality_ok']} "
          f"capacity_ok={h['capacity_ok']} deterministic={h['deterministic']} "
          f"ctrl_active_ok={h['ctrl_active_ok']} dram_ok={h['dram_ok']} "
          f"direction_ok={h['direction_ok']} "
          f"(tight_mshrs={h['tight_cycles']} cycles) "
          f"same_line_order_ok={h['same_line_order_ok']}")


def load_baseline(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("model_version") != MODEL_VERSION:
        raise ValueError(f"unexpected model_version {data.get('model_version')}")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--strict", action="store_true",
                    help="always exit non-zero on any budget failure")
    args = ap.parse_args(argv)
    data = load_baseline(args.baseline)
    validation = validate_all(data)
    print_report(validation)
    failures = check_budgets(validation, data["budgets"])
    print()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print("PASS: g8timing-v5-structural validation within budgets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
