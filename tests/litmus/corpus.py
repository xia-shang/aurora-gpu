"""G1.4 litmus corpus for the AISA v2 scoped-memory model.

The corpus is the executable form of the expected outcomes frozen in
``docs/16-aisa-v2.md`` §5.4.  Each test is a small AISA program that runs one
role per warp in a single 128-thread workgroup (four warps):

* ``relaxed``  -- every access uses an explicitly relaxed scoped op;
* ``acqrel``   -- the causally ordered accesses use ``STG.REL``/``LDG.ACQ`` at
  the selected scope;
* ``fence``    -- ordinary v1 accesses with ``MEMBAR.ACQ_REL`` between them.

Every variant is parameterised by scope (``CTA``/``GPU``/``SYS``).  The
*counterfactual* weak outcome and the SC outcomes are listed per test.  The
reference emulator and the gem5 interpreter are both sequentially consistent
today, so they can only produce an SC outcome; the runner asserts that the
observed outcome is in the permitted set and (in SC mode) in the SC subset.
The corpus is intentionally reusable by a future weak/TSO model: switching
``--model weak`` makes the runner accept any permitted outcome while still
rejecting a forbidden one.

The representative programs committed under ``programs/`` are generated from
this module (``run_litmus.py --emit-programs``) and are what the gem5 arch
gate executes; ``--check-programs`` verifies they are in sync.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = Path(__file__).resolve().parent / "programs"

SCOPES = ("CTA", "GPU", "SYS")
STYLES = ("relaxed", "acqrel", "fence")

#: Variables live in the conventional test window; results start at 0x2000.
X_ADDR = 0x1000
Y_ADDR = 0x1004
RESULT_BASE = 0x2000

#: The arch-gate firmware launches with the same shape so all four warps are
#: resident in one workgroup (the only concurrency the current models have).
LITMUS_BLOCK = (128, 1, 1)


@dataclass(frozen=True)
class LitmusTest:
    """One litmus test with its frozen allowed/forbidden outcomes."""

    name: str
    description: str
    template: str
    outcome_addrs: tuple[int, ...]
    sc_outcomes: frozenset[tuple[int, ...]]
    weak_outcomes: frozenset[tuple[int, ...]]
    roles: int
    reference: str = ""

    def source(self, scope: str = "GPU", style: str = "acqrel") -> str:
        if scope not in SCOPES:
            raise ValueError(f"unknown scope {scope!r}")
        if style not in STYLES:
            raise ValueError(f"unknown style {style!r}")
        if style == "relaxed":
            store = f"STG.RELAXED.{scope}"
            load = f"LDG.RELAXED.{scope}"
            fence = ""
        elif style == "acqrel":
            store = f"STG.REL.{scope}"
            load = f"LDG.ACQ.{scope}"
            fence = ""
        else:
            store = "STG"
            load = "LDG"
            fence = f"MEMBAR.ACQ_REL.{scope}"
        text = (self.template
                .replace("__ST__", store)
                .replace("__LD__", load)
                .replace("__FENCE__", fence)
                .replace("__SCOPE__", scope))
        # The substituted marker lines are written flush-left in the
        # template; indent them to match the surrounding assembly.
        tokens = {store.split()[0], load.split()[0]}
        if fence:
            tokens.add(fence.split()[0])
        lines = []
        for line in text.splitlines():
            first = line.split(None, 1)[0] if line.strip() else ""
            if first in tokens:
                line = "    " + line
            lines.append(line)
        return "\n".join(lines) + ("\n" if text.endswith("\n") else "")

    def allowed(self, style: str) -> frozenset[tuple[int, ...]]:
        """Outcomes the specification permits for this style."""
        if style == "relaxed":
            return self.sc_outcomes | self.weak_outcomes
        return self.sc_outcomes

    def forbidden(self, style: str) -> frozenset[tuple[int, ...]]:
        """Outcomes the specification forbids for this style."""
        return self.allowed(style) ^ (self.sc_outcomes | self.weak_outcomes)


@dataclass(frozen=True)
class Variant:
    test: LitmusTest
    scope: str
    style: str

    @property
    def name(self) -> str:
        return f"{self.test.name}_{self.style}_{self.scope.lower()}"

    @property
    def source(self) -> str:
        return self.test.source(self.scope, self.style)

    @property
    def allowed(self) -> frozenset[tuple[int, ...]]:
        return self.test.allowed(self.style)

    @property
    def forbidden(self) -> frozenset[tuple[int, ...]]:
        return self.test.forbidden(self.style)


def _dispatch(roles: list[str], label_prefix: str = "role_") -> str:
    lines = [
        "    S2R R9, %warpid",
    ]
    for index, role in enumerate(roles):
        lines.append(f"    SETP.EQ P0, R9, {index}")
        lines.append(f"    @P0 BRA {label_prefix}{role}")
    lines.append("    EXIT")
    lines.append("")
    return "\n".join(lines)


def _mp() -> LitmusTest:
    template = f"""
; MP (message passing): P: x=1; flag=1   Q: r1=flag; r2=x
; The weak outcome is r1=1, r2=0 (the flag is observed before the data).
    .text
    .kernel litmus_mp
{_dispatch(["p", "q"])}
role_p:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
    MOV R2, 1
    STG.RELAXED.__SCOPE__ [R10], R2
__FENCE__
    MOV R12, {Y_ADDR:#x}
    MOV R13, 0
__ST__ [R12], R2
    EXIT

role_q:
    MOV R10, {Y_ADDR:#x}
    MOV R11, 0
__LD__ R5, [R10]
__FENCE__
    MOV R12, {X_ADDR:#x}
    MOV R13, 0
    LDG.RELAXED.__SCOPE__ R6, [R12]
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14], R5
    STG [R14+4], R6
    EXIT
"""
    return LitmusTest(
        name="mp",
        description="message passing",
        template=template,
        outcome_addrs=(RESULT_BASE, RESULT_BASE + 4),
        sc_outcomes=frozenset({(0, 0), (0, 1), (1, 1)}),
        weak_outcomes=frozenset({(1, 0)}),
        roles=2,
        reference="docs/16-aisa-v2.md §5.4",
    )


def _sb() -> LitmusTest:
    template = f"""
; SB (store buffering): P: x=1; r1=y   Q: y=1; r2=x
; The weak outcome is r1=0, r2=0 (each store is still buffered).
    .text
    .kernel litmus_sb
{_dispatch(["p", "q"])}
role_p:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
    MOV R2, 1
__ST__ [R10], R2
__FENCE__
    MOV R12, {Y_ADDR:#x}
    MOV R13, 0
__LD__ R5, [R12]
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14], R5
    EXIT

role_q:
    MOV R10, {Y_ADDR:#x}
    MOV R11, 0
    MOV R2, 1
__ST__ [R10], R2
__FENCE__
    MOV R12, {X_ADDR:#x}
    MOV R13, 0
__LD__ R6, [R12]
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14+4], R6
    EXIT
"""
    return LitmusTest(
        name="sb",
        description="store buffering",
        template=template,
        outcome_addrs=(RESULT_BASE, RESULT_BASE + 4),
        sc_outcomes=frozenset({(0, 1), (1, 0), (1, 1)}),
        weak_outcomes=frozenset({(0, 0)}),
        roles=2,
        reference="docs/16-aisa-v2.md §5.4",
    )


def _lb() -> LitmusTest:
    template = f"""
; LB (load buffering): P: r1=x; y=1   Q: r2=y; x=1
; The weak outcome is r1=1, r2=1 (each load is satisfied by the other
; thread's later store).
    .text
    .kernel litmus_lb
{_dispatch(["p", "q"])}
role_p:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
__LD__ R5, [R10]
__FENCE__
    MOV R12, {Y_ADDR:#x}
    MOV R13, 0
    MOV R2, 1
__ST__ [R12], R2
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14], R5
    EXIT

role_q:
    MOV R10, {Y_ADDR:#x}
    MOV R11, 0
__LD__ R6, [R10]
__FENCE__
    MOV R12, {X_ADDR:#x}
    MOV R13, 0
    MOV R2, 1
__ST__ [R12], R2
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14+4], R6
    EXIT
"""
    return LitmusTest(
        name="lb",
        description="load buffering",
        template=template,
        outcome_addrs=(RESULT_BASE, RESULT_BASE + 4),
        sc_outcomes=frozenset({(0, 0), (0, 1), (1, 0)}),
        weak_outcomes=frozenset({(1, 1)}),
        roles=2,
        reference="docs/16-aisa-v2.md §5.4",
    )


def _iriw() -> LitmusTest:
    template = f"""
; IRIW: P: x=1   Q: y=1   R: r1=x; r2=y   S: r3=y; r4=x
; The weak outcome is the readers disagreeing: r1=1, r2=0, r3=1, r4=0.
    .text
    .kernel litmus_iriw
{_dispatch(["p", "q", "r", "s"])}
role_p:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
    MOV R2, 1
__ST__ [R10], R2
__FENCE__
    EXIT

role_q:
    MOV R10, {Y_ADDR:#x}
    MOV R11, 0
    MOV R2, 1
__ST__ [R10], R2
__FENCE__
    EXIT

role_r:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
__LD__ R5, [R10]
__FENCE__
    MOV R12, {Y_ADDR:#x}
    MOV R13, 0
    LDG.RELAXED.__SCOPE__ R6, [R12]
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14], R5
    STG [R14+4], R6
    EXIT

role_s:
    MOV R10, {Y_ADDR:#x}
    MOV R11, 0
__LD__ R7, [R10]
__FENCE__
    MOV R12, {X_ADDR:#x}
    MOV R13, 0
    LDG.RELAXED.__SCOPE__ R8, [R12]
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14+8], R7
    STG [R14+12], R8
    EXIT
"""
    weak = (1, 0, 1, 0)
    universe = frozenset(product((0, 1), repeat=4))
    return LitmusTest(
        name="iriw",
        description="independent reads of independent writes",
        template=template,
        outcome_addrs=tuple(RESULT_BASE + 4 * i for i in range(4)),
        sc_outcomes=universe - {weak},
        weak_outcomes=frozenset({weak}),
        roles=4,
        reference="docs/16-aisa-v2.md §5.4",
    )


def _wrc() -> LitmusTest:
    template = f"""
; WRC (write-to-read causality): P: x=1   Q: r1=x; y=1   R: r2=y; r3=x
; The weak outcome is r1=1, r2=1, r3=0: the x=1 release is visible to Q but
; not (yet) to R.
    .text
    .kernel litmus_wrc
{_dispatch(["p", "q", "r"])}
role_p:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
    MOV R2, 1
__ST__ [R10], R2
__FENCE__
    EXIT

role_q:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
__LD__ R5, [R10]
__FENCE__
    MOV R12, {Y_ADDR:#x}
    MOV R13, 0
    MOV R2, 1
__ST__ [R12], R2
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14], R5
    EXIT

role_r:
    MOV R10, {Y_ADDR:#x}
    MOV R11, 0
__LD__ R6, [R10]
__FENCE__
    MOV R12, {X_ADDR:#x}
    MOV R13, 0
    LDG.RELAXED.__SCOPE__ R7, [R12]
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14+4], R6
    STG [R14+8], R7
    EXIT
"""
    weak = (1, 1, 0)
    universe = frozenset(product((0, 1), repeat=3))
    return LitmusTest(
        name="wrc",
        description="write-to-read causality",
        template=template,
        outcome_addrs=tuple(RESULT_BASE + 4 * i for i in range(3)),
        sc_outcomes=universe - {weak},
        weak_outcomes=frozenset({weak}),
        roles=3,
        reference="docs/16-aisa-v2.md §5.4",
    )


def _rwc() -> LitmusTest:
    template = f"""
; RWC (read-to-write causality): P: x=1   Q: r1=x; y=1   R: r2=y; x=2
; r1/r2 are written to 0x2000/0x2004 and the final x is checked at 0x1000.
; The weak outcome is r1=1, r2=1 and final x=1 (P's store "wins" even though
; it is causally before R's later x=2 store).
    .text
    .kernel litmus_rwc
{_dispatch(["p", "q", "r"])}
role_p:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
    MOV R2, 1
__ST__ [R10], R2
__FENCE__
    EXIT

role_q:
    MOV R10, {X_ADDR:#x}
    MOV R11, 0
__LD__ R5, [R10]
__FENCE__
    MOV R12, {Y_ADDR:#x}
    MOV R13, 0
    MOV R2, 1
__ST__ [R12], R2
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14], R5
    EXIT

role_r:
    MOV R10, {Y_ADDR:#x}
    MOV R11, 0
__LD__ R6, [R10]
__FENCE__
    MOV R12, {X_ADDR:#x}
    MOV R13, 0
    MOV R2, 2
    STG.RELAXED.__SCOPE__ [R12], R2
    MOV R14, {RESULT_BASE:#x}
    MOV R15, 0
    STG [R14+4], R6
    EXIT
"""
    weak = (1, 1, 1)
    universe = frozenset(product((0, 1), (0, 1), (1, 2)))
    return LitmusTest(
        name="rwc",
        description="read-to-write causality",
        template=template,
        outcome_addrs=(RESULT_BASE, RESULT_BASE + 4, X_ADDR),
        sc_outcomes=universe - {weak},
        weak_outcomes=frozenset({weak}),
        roles=3,
        reference="docs/16-aisa-v2.md §5.4",
    )


TESTS: tuple[LitmusTest, ...] = (_mp(), _sb(), _lb(), _iriw(), _wrc(), _rwc())
TESTS_BY_NAME = {test.name: test for test in TESTS}


def variants(styles: Iterable[str] = STYLES,
             scopes: Iterable[str] = SCOPES) -> list[Variant]:
    """All (test, style, scope) variants, deterministically ordered."""
    return [
        Variant(test, scope, style)
        for test in TESTS
        for style in styles
        for scope in scopes
    ]


#: Representative checked-in programs executed by the gem5 arch gate.
GATE_VARIANTS: tuple[Variant, ...] = tuple(
    Variant(test, "GPU", "acqrel") for test in TESTS
) + (
    Variant(TESTS_BY_NAME["mp"], "GPU", "relaxed"),
    Variant(TESTS_BY_NAME["mp"], "GPU", "fence"),
)


def program_path(variant: Variant) -> Path:
    return PROGRAM_DIR / f"litmus_{variant.test.name}_{variant.style}.s"


def gate_vector_name(variant: Variant) -> str:
    """Name of this variant's golden vector in the gem5 arch gate."""
    if variant.style == "acqrel":
        return f"litmus_{variant.test.name}"
    return f"litmus_{variant.test.name}_{variant.style}"


def read_outcome(memory: bytes | bytearray,
                 test: LitmusTest) -> tuple[int, ...]:
    return tuple(int.from_bytes(memory[addr:addr + 4], "little")
                 for addr in test.outcome_addrs)


def check_outcome(variant: Variant, outcome: tuple[int, ...], *,
                  model: str = "sc") -> str | None:
    """Return ``None`` when ``outcome`` is permitted, else a reason string.

    ``model="sc"`` additionally requires the outcome to be one the SC
    reference model can produce; ``model="weak"`` accepts every permitted
    outcome (the mode a future TSO/weak model would use).
    """
    if len(outcome) != len(variant.test.outcome_addrs):
        return (f"outcome {outcome} does not match the "
                f"{len(variant.test.outcome_addrs)}-word result window")
    if outcome in variant.forbidden:
        return (f"FORBIDDEN outcome {outcome} observed "
                f"({variant.test.description}, {variant.style}, "
                f"scope {variant.scope})")
    if outcome not in variant.allowed:
        return (f"outcome {outcome} is not in the permitted set for "
                f"{variant.test.name}/{variant.style}/{variant.scope}")
    if model == "sc" and outcome not in variant.test.sc_outcomes:
        return (f"outcome {outcome} is weak-only but the reference model is "
                f"sequentially consistent")
    return None
