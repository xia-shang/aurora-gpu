"""Independent cycle model of the bounded G4.2g memory controller and trace
generator matching ``tests/memclose/h3_dram_trace_tb.cpp``.

The model implements the 4-entry request table, 4-bank open-row state,
row-hit/row-miss service counters, refresh timer/deferral/open-row close,
aging/priority/row-hit/index scheduler, response-id restoration, counters and
deterministic external 64-byte memory harness.  It is independent of Chisel
and is calibrated against the recorded RTL JSONL baseline.
"""

from __future__ import annotations

import json
import os
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LINE_BYTES = 64
QUEUE_DEPTH = 4
BANKS = 4
HIT_CYCLES = 2
MISS_CYCLES = 6
REFRESH_INTERVAL = 64
REFRESH_CYCLES = 4
AGING_THRESHOLD = 8
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF


def _s32(v):
    v &= MASK32
    return v - (1 << 32) if v & (1 << 31) else v


def _s64(v):
    v &= MASK64
    return v - (1 << 64) if v & (1 << 63) else v


def map_atomic(op, oldv, operand, cmp_, sgn):
    oldv &= MASK32
    operand &= MASK32
    cmp_ &= MASK32
    if op == 0:
        return (oldv + operand) & MASK32
    if op == 1:
        return (min(_s32(oldv), _s32(operand)) if sgn
                else min(oldv, operand)) & MASK32
    if op == 2:
        return (max(_s32(oldv), _s32(operand)) if sgn
                else max(oldv, operand)) & MASK32
    if op == 3:
        return oldv & operand
    if op == 4:
        return oldv | operand
    if op == 5:
        return oldv ^ operand
    if op == 6:
        return operand
    if op == 7:
        return operand if oldv == cmp_ else oldv
    return oldv


def map_atomic64(op, oldv, operand, cmp_, sgn):
    oldv &= MASK64
    operand &= MASK64
    cmp_ &= MASK64
    if op == 0:
        return (oldv + operand) & MASK64
    if op == 1:
        return (min(_s64(oldv), _s64(operand)) if sgn
                else min(oldv, operand)) & MASK64
    if op == 2:
        return (max(_s64(oldv), _s64(operand)) if sgn
                else max(oldv, operand)) & MASK64
    if op == 3:
        return oldv & operand
    if op == 4:
        return oldv | operand
    if op == 5:
        return oldv ^ operand
    if op == 6:
        return operand
    if op == 7:
        return operand if oldv == cmp_ else oldv
    return oldv


def line_of(mem: dict, addr: int) -> list[int]:
    return mem.setdefault(addr & ~(LINE_BYTES - 1), [0] * 16)


def word_of(mem: dict, addr: int) -> int:
    return line_of(mem, addr)[(addr & 63) // 4]


def put_word(mem: dict, addr: int, value: int) -> None:
    line_of(mem, addr)[(addr & 63) // 4] = value & MASK32


def init_line(mem: dict, addr: int, seed: int) -> None:
    line = line_of(mem, addr)
    for i in range(16):
        line[i] = (seed + i) & MASK32


class MemCtlModel:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.q: list[dict | None] = [None] * QUEUE_DEPTH
        self.open_valid = [False] * BANKS
        self.open_row = [0] * BANKS
        self.refresh_timer = REFRESH_INTERVAL - 1
        self.refresh_due = False
        self.refresh_active = False
        self.refresh_cnt = 0
        self.busy = False
        self.active_req: dict | None = None
        self.service = 0
        self.out_sent = False
        self.resp_have = False
        self.resp_reg: dict | None = None
        self.requests = 0
        self.row_hits = 0
        self.row_misses = 0
        self.bank_conflicts = 0
        self.refreshes = 0
        self.refresh_deferred = 0
        self.aging_picks = 0
        self.read_grants = 0
        self.write_grants = 0
        self.atomic_grants = 0
        self.queue_cycles = 0
        self.max_queue = 0
        self.active_cycles = 0
        self.refresh_active_cycles = 0
        self.last_addr_lo = 0

    @staticmethod
    def bank(addr): return (addr >> 8) & 3

    @staticmethod
    def row(addr): return addr >> 10

    def tick(self, req, *, ext_valid, ext_resp, ext_req_ready,
             refresh_enable, aging_enable, force_refresh=False, clear=False):
        # Pre-edge state snapshot.
        q = self.q
        q_valid = [e is not None for e in q]
        free_vec = [e is None for e in q]
        free_any = any(free_vec)
        free_idx = free_vec.index(True) if free_any else 0
        busy = self.busy
        bypass = False  # scenarios keep enable=1
        q_enq = req is not None and free_any
        in_ready = free_any
        out_req_valid = self.busy and not self.out_sent
        out_req_bits = dict(self.active_req) if self.active_req else None
        out_resp_ready = self.busy and self.out_sent and not self.resp_have
        out_resp_fire = ext_valid and out_resp_ready
        out_req_fire = out_req_valid and ext_req_ready
        resp_done = self.busy and self.resp_have and self.service == 0
        in_resp_valid = resp_done
        in_resp_bits = (dict(self.resp_reg)
                        if (resp_done and self.resp_reg is not None) else None)
        in_resp_fire = in_resp_valid  # in_resp_ready always 1

        # Scheduler over pre-edge queue.
        elig = []
        aged = [False] * QUEUE_DEPTH
        row_hit = [False] * QUEUE_DEPTH
        prio = [0] * QUEUE_DEPTH
        for i, e in enumerate(q):
            if e is None:
                continue
            line_i = e["addr"] >> 6
            older_same = any(
                j != i and q[j] is not None and
                (q[j]["addr"] >> 6) == line_i and
                q[j]["age"] > e["age"] for j in range(QUEUE_DEPTH))
            elig.append(i if not older_same else -1)
            aged[i] = aging_enable and e["age"] >= AGING_THRESHOLD
            b, r = self.bank(e["addr"]), self.row(e["addr"])
            row_hit[i] = self.open_valid[b] and self.open_row[b] == r
            prio[i] = 3 if e["atomic"] else (1 if e["write"] else 2)
        best_valid = False
        best_aged = False
        best_hi = False
        best_prio = 0
        best_age = 0
        best_idx = 0
        for i in range(QUEUE_DEPTH):
            if i not in elig:
                continue
            v = True
            ai, hi, pi, agi = aged[i], row_hit[i], prio[i], q[i]["age"]
            cmp_aged = ai and not best_aged
            cmp_same_aged = ai == best_aged
            both_aged = ai and best_aged
            cmp_hi = hi and not best_hi
            cmp_prio = pi > best_prio
            cmp_age = agi > best_age
            cmp_idx = i < best_idx
            eq_hi, eq_prio, eq_age = (hi == best_hi, pi == best_prio,
                                      agi == best_age)
            better_aged = cmp_age or (eq_age and (
                cmp_hi or (eq_hi and (cmp_prio or (eq_prio and cmp_idx)))))
            better_young = cmp_hi or (eq_hi and (
                cmp_prio or (eq_prio and (cmp_age or (eq_age and cmp_idx)))))
            better_same = better_aged if both_aged else better_young
            better = v and (not best_valid or cmp_aged or
                            (cmp_same_aged and better_same))
            if better:
                best_idx, best_aged, best_hi, best_prio, best_age = (
                    i, ai, hi, pi, agi)
            best_valid = best_valid or v
        sel_idx = best_idx
        any_eligible = best_valid
        sel_req = q[sel_idx] if any_eligible else None
        sel_row_hit = bool(any_eligible and row_hit[sel_idx])
        sel_aged = bool(any_eligible and aged[sel_idx])
        start_refresh = (not self.refresh_active and self.refresh_due and
                         not busy)
        grant = (not busy and not self.refresh_active and not self.refresh_due
                 and any_eligible)
        same_bank_other = 0
        if grant:
            sb = self.bank(sel_req["addr"])
            same_bank_other = sum(
                1 for j, e in enumerate(q)
                if e is not None and j != sel_idx and
                self.bank(e["addr"]) == sb)

        # ---------------- counters (pre-edge, clear override)
        if clear:
            self.requests = self.row_hits = self.row_misses = 0
            self.bank_conflicts = self.refreshes = 0
            self.refresh_deferred = self.aging_picks = 0
            self.read_grants = self.write_grants = self.atomic_grants = 0
            self.queue_cycles = self.max_queue = 0
            self.active_cycles = self.refresh_active_cycles = 0
            self.last_addr_lo = 0
        else:
            if q_enq:
                self.requests += 1
            if grant:
                if sel_row_hit:
                    self.row_hits += 1
                else:
                    self.row_misses += 1
                self.bank_conflicts += same_bank_other
                if sel_aged:
                    self.aging_picks += 1
                if sel_req["atomic"]:
                    self.atomic_grants += 1
                elif sel_req["write"]:
                    self.write_grants += 1
                else:
                    self.read_grants += 1
                self.last_addr_lo = sel_req["addr"] & MASK32
            if busy:
                self.active_cycles += 1
            if refresh_enable and self.refresh_due and busy:
                self.refresh_deferred += 1
            if start_refresh:
                self.refreshes += 1
            if self.refresh_active:
                self.refresh_active_cycles += 1
            qc = sum(1 for e in q if e is not None)
            self.queue_cycles += qc
            if qc > self.max_queue:
                self.max_queue = qc

        # ---------------- queue/age updates
        newq = [dict(e) if e is not None else None for e in q]
        for e in newq:
            if e is not None and e["age"] != MASK32:
                e["age"] += 1
        if grant:
            newq[sel_idx] = None
            self.active_req = dict(sel_req)
            self.service = HIT_CYCLES if sel_row_hit else MISS_CYCLES
            self.busy = True
            self.out_sent = False
            self.resp_have = False
            sb, sr = self.bank(sel_req["addr"]), self.row(sel_req["addr"])
            self.open_valid[sb] = True
            self.open_row[sb] = sr
        if q_enq:
            entry = dict(req)
            entry["write"] = bool(req.get("write", False))
            entry["atomic"] = bool(req.get("atomic", False))
            entry["age"] = 0
            newq[free_idx] = entry
        self.q = newq

        # ---------------- busy transaction update (only when old busy)
        if busy:
            if self.service != 0:
                self.service -= 1
            if out_req_fire:
                self.out_sent = True
            if out_resp_fire:
                self.resp_have = True
                r = dict(ext_resp)
                r["id"] = self.active_req["id"]
                self.resp_reg = r
            if in_resp_fire:
                self.busy = False
                self.out_sent = False
                self.resp_have = False

        # ---------------- refresh state updates
        if refresh_enable and not self.refresh_active and not self.refresh_due:
            if self.refresh_timer == 0:
                self.refresh_due = True
            else:
                self.refresh_timer -= 1
        if force_refresh and not self.refresh_active:
            self.refresh_due = True
        if self.refresh_active:
            if self.refresh_cnt == 0:
                self.refresh_active = False
                self.refresh_timer = REFRESH_INTERVAL - 1
            else:
                self.refresh_cnt -= 1
        elif start_refresh:
            self.refresh_active = True
            self.refresh_due = False
            self.refresh_cnt = REFRESH_CYCLES - 1
            self.refresh_timer = REFRESH_INTERVAL - 1
            for b in range(BANKS):
                self.open_valid[b] = False

        return dict(
            in_ready=in_ready, in_fire=q_enq,
            out_req_valid=out_req_valid, out_req_bits=out_req_bits,
            out_req_fire=out_req_fire,
            out_resp_fire=out_resp_fire,
            in_resp_valid=in_resp_valid, in_resp_fire=in_resp_fire,
            in_resp_bits=in_resp_bits,
            grant=grant, start_refresh=start_refresh)


def _execute_external(req, mem):
    out = [0] * 16
    mask = req.get("sectorMask", 3)
    if req["atomic"]:
        if req["size"] == 2:
            old = word_of(mem, req["addr"])
            put_word(mem, req["addr"],
                     map_atomic(req["op"], old, req["operand"],
                                req["cmp"], req["sgn"]))
            out[0] = old
        else:
            old = word_of(mem, req["addr"]) | (word_of(mem, req["addr"] + 4)
                                               << 32)
            nv = map_atomic64(req["op"], old, req["operand"],
                              req["cmp"], req["sgn"])
            put_word(mem, req["addr"], nv & MASK32)
            put_word(mem, req["addr"] + 4, (nv >> 32) & MASK32)
            out[0] = old & MASK32
            out[1] = (old >> 32) & MASK32
    elif req["write"]:
        line = line_of(mem, req["addr"])
        strb = req["strb"]
        for i in range(64):
            if not ((strb >> i) & 1):
                continue
            lane = (i & 63) // 4
            sh = 8 * (i & 3)
            w = line[lane]
            byte = (req["data"][lane] >> sh) & 0xFF
            line[lane] = (w & ~(0xFF << sh)) | (byte << sh)
    else:
        out = list(line_of(mem, req["addr"]))
    return {"data": out, "id": req["id"], "sectorMask": mask}


def run_scenario(reqs, *, aging, refresh, force_at, line_seed_base, pool):
    """Run one scenario exactly like the RTL bench and return trace dict."""
    mem: dict[int, list[int]] = {}
    for i, base in enumerate(pool):
        init_line(mem, base, (line_seed_base + i * 0x40) & MASK32)
    model = MemCtlModel()
    inject = list(reqs)
    ext_valid = False
    ext_resp = None
    received = {}
    grant_order = []
    t0 = 0
    for cycle in range(200000):
        req = inject[0] if inject else None
        force = force_at >= 0 and cycle == force_at
        res = model.tick(req, ext_valid=ext_valid, ext_resp=ext_resp,
                         ext_req_ready=not ext_valid,
                         refresh_enable=refresh, aging_enable=aging,
                         force_refresh=force)
        if res["in_fire"]:
            inject.pop(0)
        if res["in_resp_fire"]:
            r = res["in_resp_bits"]
            received[r["id"]] = r
        if res["out_resp_fire"]:
            ext_valid = False
        if res["out_req_fire"]:
            bits = res["out_req_bits"]
            grant_order.append(bits["id"])
            ext_resp = _execute_external(bits, mem)
            ext_valid = True
        # waitAll check: inject empty and resp has all expected ids.
        if not inject and len(received) == len(reqs):
            t0 = cycle + 1
            break
    else:
        raise TimeoutError("model scenario did not finish")
    # Verify memory against sequential reference independently in caller.
    h = 1469598103934665603
    for base in pool:
        line = line_of(mem, base)
        for w in line:
            for b in range(4):
                h ^= (w >> (8 * b)) & 0xFF
                h = (h * 1099511628211) & MASK64
    return {
        "cycles": t0,
        "requests": model.requests,
        "row_hits": model.row_hits,
        "row_misses": model.row_misses,
        "bank_conflicts": model.bank_conflicts,
        "refreshes": model.refreshes,
        "refresh_deferred": model.refresh_deferred,
        "aging_picks": model.aging_picks,
        "read_grants": model.read_grants,
        "write_grants": model.write_grants,
        "atomic_grants": model.atomic_grants,
        "queue_cycles": model.queue_cycles,
        "max_queue": model.max_queue,
        "active_cycles": model.active_cycles,
        "refresh_active_cycles": model.refresh_active_cycles,
        "last_addr_lo": model.last_addr_lo,
        "grant_order": ",".join(str(x) for x in grant_order),
        "data_digest": f"{h:016x}",
        "mem": mem,
    }


def pool_addrs():
    return [(row << 10) | (bank << 8) | (col << 6)
            for row in range(6) for bank in range(4) for col in range(2)]


def load_baseline(path=None):
    if path is None:
        path = os.path.join(ROOT, "tests", "memclose",
                            "h3_rtl_trace.jsonl")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("H3TRACE "):
                continue
            rows.append(json.loads(line.split(" ", 1)[1]))
    return rows


def _random_reqs(seed, pool):
    rs = (seed * 2654435761 + 17) & MASK32

    def rng():
        nonlocal rs
        rs = (rs * 1664525 + 1013904223) & MASK32
        return rs

    n = 4 + (rng() % 8)
    reqs = []
    rid = 0
    for _ in range(n):
        line = pool[rng() % len(pool)]
        addr = line + 4 * (rng() % 16)
        kind = rng() % 10
        rid += 1
        if kind < 4:
            strb = (rng() << 32) | rng()
            if rng() % 5 == 0:
                strb = 0xF
            data = [rng() for _ in range(16)]
            reqs.append(dict(id=rid, addr=addr, write=True, atomic=False,
                             strb=strb, data=data, sectorMask=3))
        elif kind < 7:
            op = rng() % 8
            size = 3 if rng() % 2 else 2
            a = addr if size == 2 else line + 8 * (rng() % 8)
            operand = rng()
            cmp_ = rng()
            sgn = bool(rng() & 1)
            reqs.append(dict(id=rid, addr=a, write=False, atomic=True,
                             op=op, size=size, operand=operand, cmp=cmp_,
                             sgn=sgn, sectorMask=3))
        else:
            mask = 1 + rng() % 3
            reqs.append(dict(id=rid, addr=addr, write=False, atomic=False,
                             sectorMask=mask))
    return reqs


def scenario_inputs(name, seed):
    pool = pool_addrs()
    if name == "row_locality":
        rows = [0, 0, 0, 1, 0, 2, 2, 3, 1, 1, 4, 2]
        banks = [0, 0, 1, 0, 0, 2, 2, 1, 1, 3, 0, 2]
        cols = [0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1]
        reqs = []
        for i in range(12):
            addr = ((rows[i] << 10) | (banks[i] << 8) | (cols[i] << 6))
            reqs.append(dict(id=i + 1, addr=addr, write=False,
                             atomic=False, sectorMask=3))
        return dict(reqs=reqs, aging=0, refresh=0, force_at=-1,
                    line_seed_base=0x10000, pool=pool)
    if name == "priority_aging":
        reqs = []
        i = 1
        def add(**kw):
            nonlocal i
            kw.setdefault("write", False); kw.setdefault("atomic", False)
            kw.setdefault("sectorMask", 3); kw["id"] = i; i += 1
            reqs.append(kw)
        add(addr=0x0000)
        add(addr=0x0400, write=True, strb=MASK64,
            data=[(0x55000000 + k) & MASK32 for k in range(16)])
        add(addr=0x0800)
        add(addr=0x0C00, atomic=True, op=0, size=2, operand=7, cmp=0,
            sgn=False)
        add(addr=0x1040, write=True, strb=0xF,
            data=[(0x66000000 + k) & MASK32 for k in range(16)])
        add(addr=0x1400, atomic=True, op=6, size=2, operand=0x11223344,
            cmp=0, sgn=False)
        return dict(reqs=reqs, aging=1, refresh=0, force_at=-1,
                    line_seed_base=0x20000, pool=pool)
    if name == "refresh_defer":
        reqs = []
        i = 1
        def add(**kw):
            nonlocal i
            kw.setdefault("write", False); kw.setdefault("atomic", False)
            kw.setdefault("sectorMask", 3); kw["id"] = i; i += 1
            reqs.append(kw)
        add(addr=0x0000)
        add(addr=0x0040)
        add(addr=0x0400, write=True, strb=MASK64,
            data=[(0x77000000 + k) & MASK32 for k in range(16)])
        add(addr=0x0800)
        add(addr=0x0C00, atomic=True, op=0, size=2, operand=1, cmp=0,
            sgn=False)
        add(addr=0x1040)
        add(addr=0x1400)
        add(addr=0x1440, write=True, strb=0xFF,
            data=[(0x88000000 + k) & MASK32 for k in range(16)])
        return dict(reqs=reqs, aging=1, refresh=1, force_at=5,
                    line_seed_base=0x30000, pool=pool)
    if name == "seed":
        return dict(reqs=_random_reqs(seed, pool), aging=seed & 1,
                    refresh=(seed >> 1) & 1, force_at=-1,
                    line_seed_base=0x40000 + seed * 16, pool=pool)
    raise ValueError(name)
