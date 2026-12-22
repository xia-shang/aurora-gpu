"""Independent bounded weak-memory model for the G5.xd RTL slice.

This module is deliberately independent of the Chisel/Scala implementation and
of the sequentially consistent reference emulator.  It models two executable
semantics for small litmus programs:

* ``sc``   -- one global memory, each thread op is one atomic step (the
  reference model's sequentially consistent behavior);
* ``weak`` -- a bounded per-thread FIFO store buffer (depth 2), same-address
  load forwarding from the newest own buffered store, release stores/fences
  flushing the issuing thread's buffer before the release operation commits,
  and acquire fences/loads ordering later operations after the acquire.  Any
  buffered store may become visible in FIFO order (the bounded visibility
  window), and all buffers drain at kernel end.  Scope inclusion is validated
  (CTA <= GPU <= SYS); in this bounded single-CU slice the observable outcome
  sets for CTA/GPU/SYS are the same, while the RTL distinguishes CTA vs GPU/SYS
  fences in their ordering point/cost.

The model is intentionally *not* a production weak-memory/TSO specification.
It exists to give the RTL differentials an independent permitted/forbidden
outcome oracle for MP, SB, IRIW and seeded random programs.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

SCOPES = ("CTA", "GPU", "SYS")
VALID_ORDERS = ("relaxed", "acq", "rel", "acq_rel")
BUFFER_DEPTH = 2


@dataclass(frozen=True)
class Op:
    kind: str                     # "store", "load", "fence"
    addr: str = ""
    value: int = 0
    order: str = "relaxed"        # relaxed / acq / rel / acq_rel
    scoped: bool = True           # class-7 scoped form vs v1 LDG/STG/MEMBAR
    dest: int | None = None       # result word slot for a load
    scope: str = "GPU"

    def validated(self) -> "Op":
        if self.kind not in ("store", "load", "fence"):
            raise ValueError(f"unsupported model op {self.kind!r}")
        if self.order not in VALID_ORDERS:
            raise ValueError(f"unknown order {self.order!r}")
        if self.scope not in SCOPES:
            raise ValueError(f"unknown scope {self.scope!r}")
        if self.kind == "load" and self.dest is None:
            raise ValueError("model load requires a result slot")
        if self.kind == "store" and self.order not in ("relaxed", "rel"):
            raise ValueError("store supports relaxed or rel only")
        if self.kind == "load" and self.order not in ("relaxed", "acq"):
            raise ValueError("load supports relaxed or acq only")
        return self


@dataclass(frozen=True)
class LitmusCase:
    name: str
    threads: tuple[tuple[Op, ...], ...]
    outcome_words: int

    def validated(self) -> "LitmusCase":
        for thread in self.threads:
            for op in thread:
                op.validated()
        seen = set()
        for thread in self.threads:
            for op in thread:
                if op.kind == "load":
                    assert op.dest is not None
                    if not 0 <= op.dest < self.outcome_words:
                        raise ValueError("result slot out of range")
                    if op.dest in seen:
                        raise ValueError("duplicate result slot")
                    seen.add(op.dest)
        if len(seen) != self.outcome_words:
            raise ValueError("every result word must be written by one load")
        return self

    def addresses(self) -> tuple[str, ...]:
        return tuple(sorted({op.addr for t in self.threads for op in t
                             if op.kind in ("store", "load")}))


def _state_key(mem, buffers, pcs, results):
    return (
        tuple(mem),
        tuple(tuple(tuple(item) for item in b) for b in buffers),
        tuple(pcs),
        tuple(-1 if value is None else value for value in results),
    )


def _flush_into(mem_list, entries):
    for addr_idx, value in entries:
        mem_list[addr_idx] = value


def permitted_outcomes(case: LitmusCase, model: str = "weak") -> frozenset[tuple[int, ...]]:
    """Exhaustively enumerate permitted outcome tuples for ``case``.

    ``model="weak"`` uses the bounded FIFO store-buffer slice described above;
    ``model="sc"`` is the sequentially consistent reference behavior.
    """
    case.validated()
    if model not in ("weak", "sc"):
        raise ValueError(f"unknown model {model!r}")
    addrs = case.addresses()
    addr_index = {name: i for i, name in enumerate(addrs)}
    mem0 = tuple(0 for _ in addrs)
    buffers0 = tuple(() for _ in case.threads)
    pcs0 = tuple(0 for _ in case.threads)
    results0 = tuple(None for _ in range(case.outcome_words))
    init = _state_key(mem0, buffers0, pcs0, results0)
    work = [init]
    seen = {init}
    outcomes: set[tuple[int, ...]] = set()

    while work:
        key = work.pop()
        mem_t, buffers_t, pcs_t, results_t = key
        results = list(results_t)
        if all(pcs_t[i] == len(case.threads[i])
               for i in range(len(case.threads))):
            if model == "sc" or all(not b for b in buffers_t):
                outcomes.add(tuple(0 if r == -1 else r for r in results))
                continue

        def push(new_mem, new_buffers, new_pcs, new_results):
            # Normalize results for the hashed key (None -> -1).
            nk = (
                tuple(new_mem),
                tuple(tuple(tuple(item) for item in b) for b in new_buffers),
                tuple(new_pcs),
                tuple(-1 if r is None else r for r in new_results),
            )
            if nk not in seen:
                seen.add(nk)
                work.append(nk)

        if model == "weak":
            # Visibility-window action: the oldest buffered store of any
            # thread may drain to the point of coherence in FIFO order.
            for tid, buf in enumerate(buffers_t):
                if buf:
                    new_mem = list(mem_t)
                    addr_idx, value = buf[0]
                    new_mem[addr_idx] = value
                    new_bufs = list(buffers_t)
                    new_bufs[tid] = tuple(buf[1:])
                    push(new_mem, new_bufs, list(pcs_t), list(results))

        for tid, thread in enumerate(case.threads):
            pc = pcs_t[tid]
            if pc >= len(thread):
                continue
            op = thread[pc]
            new_mem = list(mem_t)
            new_pcs = list(pcs_t)
            new_pcs[tid] += 1
            new_results = list(results)
            new_bufs = [list(b) for b in buffers_t]
            if op.kind == "store":
                ai = addr_index[op.addr]
                if model == "sc":
                    new_mem[ai] = op.value
                elif op.order == "rel":
                    _flush_into(new_mem, new_bufs[tid])
                    new_bufs[tid] = []
                    new_mem[ai] = op.value
                else:  # relaxed store -> bounded store buffer, FIFO
                    if len(new_bufs[tid]) >= BUFFER_DEPTH:
                        continue  # buffer full: store must wait for a drain
                    new_bufs[tid].append((ai, op.value))
                push(new_mem, new_bufs, new_pcs, new_results)
            elif op.kind == "load":
                ai = addr_index[op.addr]
                val = None
                if model == "weak":
                    for b_ai, b_val in reversed(new_bufs[tid]):
                        if b_ai == ai:
                            val = b_val
                            break
                if val is None:
                    val = new_mem[ai]
                new_results[op.dest] = val
                push(new_mem, new_bufs, new_pcs, new_results)
            else:  # fence
                if model == "weak" and op.order in ("rel", "acq_rel"):
                    _flush_into(new_mem, new_bufs[tid])
                    new_bufs[tid] = []
                push(new_mem, new_bufs, new_pcs, new_results)

    return frozenset(outcomes)


def possible_value_universe(case: LitmusCase) -> frozenset[int]:
    values = {0}
    for thread in case.threads:
        for op in thread:
            if op.kind == "store":
                values.add(op.value)
    return frozenset(values)


def forbidden_outcomes(case: LitmusCase, model: str = "weak") -> frozenset[tuple[int, ...]]:
    """All outcome tuples over the program's value domain that the model forbids."""
    permitted = permitted_outcomes(case, model=model)
    values = sorted(possible_value_universe(case))
    universe = frozenset(product(values, repeat=case.outcome_words))
    return universe - permitted


# ---------------------------------------------------------------------------
# Canonical MP / SB / IRIW cases (directions mirror tests/litmus/corpus.py)
# ---------------------------------------------------------------------------

def _mem_style(style: str, kind: str, scope: str) -> tuple[bool, str]:
    """Return (scoped, order) for a memory operation in a corpus style."""
    if style == "relaxed":
        return True, "relaxed"
    if style == "acqrel":
        if kind == "store":
            return True, "rel"
        return True, "acq"
    # fence style: plain v1 accesses, ordering supplied by MEMBAR
    return False, "relaxed"


def _store(addr: str, value: int, style: str, scope: str) -> Op:
    scoped, order = _mem_style(style, "store", scope)
    return Op("store", addr=addr, value=value, order=order,
              scoped=scoped, scope=scope)


def _load(addr: str, dest: int, style: str, scope: str) -> Op:
    scoped, order = _mem_style(style, "load", scope)
    return Op("load", addr=addr, dest=dest, order=order,
              scoped=scoped, scope=scope)


def _fence(style: str, scope: str) -> tuple[Op, ...]:
    if style != "fence":
        return ()
    return (Op("fence", order="acq_rel", scoped=False, scope=scope),)


def make_mp(style: str, scope: str) -> LitmusCase:
    p = (
        Op("store", addr="x", value=1, order="relaxed", scoped=True,
           scope=scope),
        *_fence(style, scope),
        _store("flag", 1, style, scope),
    )
    q = (
        _load("flag", 0, style, scope),
        *_fence(style, scope),
        Op("load", addr="x", dest=1, order="relaxed", scoped=True,
           scope=scope),
    )
    return LitmusCase("mp", (p, q), 2).validated()


def make_sb(style: str, scope: str) -> LitmusCase:
    p = (
        _store("x", 1, style, scope),
        *_fence(style, scope),
        _load("y", 0, style, scope),
    )
    q = (
        _store("y", 1, style, scope),
        *_fence(style, scope),
        _load("x", 1, style, scope),
    )
    return LitmusCase("sb", (p, q), 2).validated()


def make_iriw(style: str, scope: str) -> LitmusCase:
    p = (
        _store("x", 1, style, scope),
        *_fence(style, scope),
    )
    q = (
        _store("y", 1, style, scope),
        *_fence(style, scope),
    )
    r = (
        _load("x", 0, style, scope),
        *_fence(style, scope),
        Op("load", addr="y", dest=1, order="relaxed", scoped=True,
           scope=scope),
    )
    s = (
        _load("y", 2, style, scope),
        *_fence(style, scope),
        Op("load", addr="x", dest=3, order="relaxed", scoped=True,
           scope=scope),
    )
    return LitmusCase("iriw", (p, q, r, s), 4).validated()


CANONICAL_MAKERS = {"mp": make_mp, "sb": make_sb, "iriw": make_iriw}


def canonical_case(test: str, style: str, scope: str) -> LitmusCase:
    if test not in CANONICAL_MAKERS:
        raise ValueError(f"unknown canonical test {test!r}")
    if style not in ("relaxed", "acqrel", "fence"):
        raise ValueError(f"unknown style {style!r}")
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}")
    return CANONICAL_MAKERS[test](style, scope)
