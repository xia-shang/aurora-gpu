"""Assembly emission and seeded random cases for the bounded weak-memory slice.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import random
from typing import Iterable

from weak_model import LitmusCase, Op, SCOPES

ADDR_BASE = {"x": 0x1000, "y": 0x1004, "z": 0x1008, "flag": 0x100c}
RESULT_BASE = 0x2000


def _addr(name: str) -> int:
    if name not in ADDR_BASE:
        raise ValueError(f"unknown symbolic address {name!r}")
    return ADDR_BASE[name]


def _membar_order(order: str) -> str:
    return {
        "acq_rel": "ACQ_REL",
        "relaxed": "RELAXED",
        "acq": "ACQ",
        "rel": "REL",
        "seq_cst": "ACQ_REL",
    }[order]


def _store_mnemonic(op: Op) -> str:
    if not op.scoped:
        return "STG"
    suffix = {"relaxed": "RELAXED", "rel": "REL", "seq_cst": "REL"}[op.order]
    return f"STG.{suffix}.{op.scope}"


def _load_mnemonic(op: Op) -> str:
    if not op.scoped:
        return "LDG"
    suffix = {"relaxed": "RELAXED", "acq": "ACQ", "seq_cst": "ACQ"}[op.order]
    return f"LDG.{suffix}.{op.scope}"


def emit_source(case: LitmusCase, *, block_threads: int | None = None) -> str:
    """Emit the AISA source for ``case`` using one warp per role."""
    case.validated()
    roles = len(case.threads)
    if roles > 4:
        raise ValueError("the bounded profile supports at most four role warps")
    lines = [
        f"; weak-memory litmus case {case.name}",
        "    .isa v2",
        "    .text",
        f"    .kernel weak_{case.name}",
        "    S2R R9, %warpid",
    ]
    for index in range(roles):
        lines.append(f"    SETP.EQ P0, R9, {index}")
        lines.append(f"    @P0 BRA role_{index}")
    lines += ["    EXIT", ""]
    for index, thread in enumerate(case.threads):
        lines.append(f"role_{index}:")
        for op in thread:
            if op.kind == "store":
                lines += [
                    f"    MOV R10, {_addr(op.addr):#x}",
                    "    MOV R11, 0",
                    f"    MOV R2, {op.value}",
                    f"    {_store_mnemonic(op)} [R10], R2",
                ]
            elif op.kind == "load":
                lines += [
                    f"    MOV R10, {_addr(op.addr):#x}",
                    "    MOV R11, 0",
                    f"    {_load_mnemonic(op)} R5, [R10]",
                ]
                if op.dest is not None:
                    lines += [
                        f"    MOV R14, {RESULT_BASE + 4 * op.dest:#x}",
                        "    MOV R15, 0",
                        "    STG [R14], R5",
                    ]
            else:
                lines.append(
                    f"    MEMBAR.{_membar_order(op.order)}.{op.scope}")
        lines += ["    EXIT", ""]
    return "\n".join(lines) + "\n"


def _random_thread(rng: random.Random, style: str, scope: str,
                   addrs: list[str], dest_counter: list[int],
                   max_slots: int) -> tuple[Op, ...]:
    ops: list[Op] = []
    count = rng.randint(2, 3)
    forced_load = rng.randrange(count)
    for i in range(count):
        want_load = i == forced_load or rng.random() < 0.5
        if want_load and dest_counter[0] < max_slots:
            addr = rng.choice(addrs)
            if style == "fence":
                op = Op("load", addr=addr, dest=dest_counter[0],
                        order="relaxed", scoped=False, scope=scope)
            elif style == "acqrel" and rng.random() < 0.5:
                op = Op("load", addr=addr, dest=dest_counter[0],
                        order="acq", scoped=True, scope=scope)
            else:
                op = Op("load", addr=addr, dest=dest_counter[0],
                        order="relaxed", scoped=True, scope=scope)
            dest_counter[0] += 1
            ops.append(op)
        else:
            addr = rng.choice(addrs)
            value = rng.choice((1, 1, 2))
            if style == "fence":
                op = Op("store", addr=addr, value=value, order="relaxed",
                        scoped=False, scope=scope)
            elif style == "acqrel" and rng.random() < 0.5:
                op = Op("store", addr=addr, value=value, order="rel",
                        scoped=True, scope=scope)
            else:
                op = Op("store", addr=addr, value=value, order="relaxed",
                        scoped=True, scope=scope)
            ops.append(op)
        if style == "fence" and rng.random() < 0.55:
            order = rng.choice(("acq_rel", "rel", "acq", "relaxed"))
            ops.append(Op("fence", order=order, scoped=False, scope=scope))
    return tuple(ops)


def random_case(seed: int) -> LitmusCase:
    """Deterministic seeded random 2-thread litmus program (1..2 addresses)."""
    rng = random.Random(seed)
    style = rng.choice(("relaxed", "acqrel", "fence"))
    scope = rng.choice(SCOPES)
    addrs = rng.choice((["x", "y"], ["x", "y", "z"]))
    dest_counter = [0]
    max_slots = 6
    threads = tuple(
        _random_thread(rng, style, scope, addrs, dest_counter, max_slots)
        for _ in range(2)
    )
    return LitmusCase(
        f"rand{seed}_{style}_{scope.lower()}",
        threads,
        dest_counter[0],
    ).validated()
