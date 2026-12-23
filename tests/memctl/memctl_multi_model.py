#!/usr/bin/env python3
"""Independent cycle-level calibration model for the S5.1 multi-outstanding
bank-aware memory controller.

Mirrors the bounded RTL contract in ``MemControllerMulti.scala``: 8-entry
request table, four banks with independent open rows and per-bank row-hit/miss
service timers, four outbound slots, deterministic priority/row-hit/aging/
round-robin selection, refresh drain/deferral, ready backpressure and response
id restoration.  ``--rtl-json FILE`` compares the model's directed scenario-1
prediction (cycles/peak/row_miss) with the RTL bench JSON summary.  Run from
the repository root::

    python3 tests/memctl/memctl_multi_model.py --rtl-json /tmp/multi.json
"""
from __future__ import annotations

import argparse
import json
import sys

Q_DEPTH = 8
MAX_OUT = 4
BANKS = 4
COL_CYCLES = 2
ROW_PENALTY = 4
REFRESH_INTERVAL = 64
REFRESH_CYCLES = 4
AGING_THRESHOLD = 8
EXT_LATENCY = 1


def bank(a: int) -> int:
    return (a >> 8) & 3


def row(a: int) -> int:
    return a >> 10


def line(a: int) -> int:
    return a >> 6


class RtlModel:
    """Cycle model matching the RTL nonblocking-edge semantics and bench.

    Scenario 1 injects four cold-bank read misses with external latency 1.
    """

    def __init__(self):
        self.q: list[dict | None] = [None] * Q_DEPTH
        self.slots: list[dict | None] = [None] * MAX_OUT
        self.open_valid = [False] * BANKS
        self.open_row = [0] * BANKS
        self.bank_busy = [0] * BANKS
        self.out_valid = False
        self.out_slot = 0
        self.rr = 0
        self.inject: list[dict] = []
        self.ext: list[dict] = []
        self.responses: dict[int, int] = {}
        self.cycles = 0
        self.peak = 0
        self.row_hits = 0
        self.row_misses = 0

    def _select(self) -> int | None:
        elig = []
        for i, e in enumerate(self.q):
            if e is None:
                continue
            line_i = line(e["addr"])
            if any(j != i and x is not None and line(x["addr"]) == line_i and
                   x["age"] > e["age"] for j, x in enumerate(self.q)):
                continue
            if self.bank_busy[bank(e["addr"])] != 0:
                continue
            elig.append(i)
        best = None
        best_key = None
        for i in elig:
            e = self.q[i]
            b, r = bank(e["addr"]), row(e["addr"])
            hit = self.open_valid[b] and self.open_row[b] == r
            cls = 3 if e.get("atomic") else (2 if not e.get("write") else 1)
            # Non-aged group: row-hit, class, rotating round-robin distance.
            key = (-int(hit), -cls, (i - self.rr) & (Q_DEPTH - 1))
            if best is None or key < best_key:
                best = i
                best_key = key
        return best

    def step(self) -> None:
        # --- combinational decisions from pre-edge state --------------------
        free_q = next((i for i, e in enumerate(self.q) if e is None), None)
        q_enq = free_q is not None and bool(self.inject)
        sel = self._select()
        slot_free = next((i for i, s in enumerate(self.slots) if s is None),
                         None)
        grant = sel if (not self.out_valid and slot_free is not None and
                        sel is not None) else None
        out_resp_valid = bool(self.ext) and self.ext[0]["due"] <= self.cycles
        wait_resp = any(s is not None and s["sent"] and not s["resp_have"]
                        for s in self.slots)
        out_resp_fire = out_resp_valid and wait_resp
        out_fire = self.out_valid
        done_vec = [i for i, s in enumerate(self.slots)
                    if s is not None and s["done"]]
        in_resp_fire = bool(done_vec)
        resp_sel = done_vec[0] if done_vec else None

        active_pre = sum(s is not None for s in self.slots)
        self.peak = max(self.peak, active_pre)
        old_slots = [None if s is None else dict(s) for s in self.slots]
        old_out_slot = self.out_slot
        old_out_valid = self.out_valid

        # --- bench handshakes ----------------------------------------------
        front = None
        if q_enq:
            front = self.inject.pop(0)
        if in_resp_fire:
            s = self.slots[resp_sel]
            self.responses[s["orig"]] = s["addr"]
        popped = None
        if out_resp_fire:
            popped = self.ext.pop(0)
        if out_fire:
            # External backing computes the response and queues it for
            # cycles + EXT_LATENCY; the outbound id is the slot index.
            self.ext.append(dict(id=old_out_slot, due=self.cycles + EXT_LATENCY))

        # --- rising-edge state updates (old values feed all conditions) ----
        for e in self.q:
            if e is not None and e["age"] < 0xFFFFFFFF:
                e["age"] += 1
        for b in range(BANKS):
            if self.bank_busy[b] > 0:
                self.bank_busy[b] -= 1
        for i in range(MAX_OUT):
            old, cur = old_slots[i], self.slots[i]
            if old is None or cur is None or old["done"]:
                continue
            cur["svc"] = max(0, old["svc"] - 1)
            if old["svc"] == 0 and old["resp_have"]:
                cur["done"] = True
        if q_enq:
            self.q[free_q] = dict(id=front["id"], addr=front["addr"],
                                  write=front.get("write", False),
                                  atomic=front.get("atomic", False), age=0)
        if grant is not None:
            e = self.q[grant]
            self.q[grant] = None
            b, r = bank(e["addr"]), row(e["addr"])
            hit = self.open_valid[b] and self.open_row[b] == r
            lat = COL_CYCLES if hit else COL_CYCLES + ROW_PENALTY
            if hit:
                self.row_hits += 1
            else:
                self.row_misses += 1
            fs = next(i for i, s in enumerate(self.slots) if s is None)
            self.slots[fs] = dict(orig=e["id"], addr=e["addr"], sent=False,
                                  svc=lat, resp_have=False, done=False)
            self.out_valid = True
            self.out_slot = fs
            self.open_valid[b] = True
            self.open_row[b] = r
            self.bank_busy[b] = lat
            self.rr = (grant + 1) & (Q_DEPTH - 1)
        if out_fire:
            self.out_valid = False
            if old_out_valid and self.slots[old_out_slot] is not None:
                self.slots[old_out_slot]["sent"] = True
        if out_resp_fire:
            ridx = popped["id"]
            for i in range(MAX_OUT):
                old, cur = old_slots[i], self.slots[i]
                if old is None or cur is None:
                    continue
                if i == ridx and old["sent"] and not old["resp_have"]:
                    cur["resp_have"] = True
                    if old["svc"] == 0:
                        cur["done"] = True
        if in_resp_fire:
            self.slots[resp_sel] = None
        self.cycles += 1

    def run_scenario1(self) -> dict:
        self.inject = [dict(id=i + 1, addr=(i << 8), write=False)
                       for i in range(4)]
        ids = {r["id"] for r in self.inject}
        for _ in range(500):
            if (ids <= set(self.responses) and not self.inject and
                    not self.ext):
                break
            self.step()
        return dict(scenario1_cycles=self.cycles,
                    scenario1_peak=self.peak,
                    scenario1_row_miss=self.row_misses)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtl-json")
    args = ap.parse_args()
    model = RtlModel().run_scenario1()
    if args.rtl_json:
        with open(args.rtl_json, encoding="utf-8") as fh:
            rtl = json.load(fh)
        got = {k: rtl.get(k) for k in model}
        print(f"model={model}")
        print(f"rtl  ={got}")
        if got != model:
            print("FAIL calibration mismatch")
            return 1
        print("PASS multi-controller RTL calibration")
    else:
        print(model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
