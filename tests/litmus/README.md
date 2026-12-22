# AISA v2 litmus corpus (G1.4)

This directory is the executable form of the frozen litmus expectations in
[`docs/16-aisa-v2.md` §5.4](../../docs/16-aisa-v2.md#54-ordering).  It covers
MP, SB, LB, IRIW, WRC and RWC, parameterised by ordering style
(`relaxed`/`acqrel`/`fence`) and scope (`CTA`/`GPU`/`SYS`).

## Contents

| File | Purpose |
|---|---|
| `corpus.py` | the six tests, their AISA templates, permitted/forbidden outcome sets and the 54-variant generator |
| `run_litmus.py` | runs every variant under `sw/aurora_asm/emu.py`, checks outcomes, regenerates/verifies the checked-in programs, optionally runs the gem5 L0 gate |
| `run_litmus.sh` | convenience wrapper |
| `weak_model.py` | independent bounded store-buffer/visibility operational model (`sc` and `weak` outcome enumeration) for the G5.xd opt-in RTL slice |
| `weak_cases.py` | canonical MP/SB/IRIW cases and seeded random cases + AISA emitter for the weak-model differential |
| `programs/*.s` | checked-in representative programs executed by the gem5 arch gate (`sw/aurora_asm/golden.py`) |

Each program runs one role per warp in a single 128-thread workgroup: the four
warps of one workgroup are the concurrent threads.  A role writes its observed
values to 0x2000; RWC also checks the final value of `x` at 0x1000.

## Outcomes

The corpus lists, per test:

* `sc_outcomes` — the outcomes the sequentially consistent reference model can
  produce;
* `weak_outcomes` — the canonical outcome a weak model may add;
* `allowed(style)` — `sc_outcomes | weak_outcomes` for `relaxed`,
  `sc_outcomes` for `acqrel`/`fence`;
* `forbidden(style)` — the complement of `allowed`.

Because the emulator and the gem5 interpreter are SC today, only the SC
outcome is observable; the default `--model sc` also requires the observed
outcome to be SC-producible.  A future weak/TSO model runs with
`--model weak`, which accepts any permitted outcome and still fails on a
forbidden one.  `tests/test_litmus.py` feeds each weak outcome to the checker
to prove that the acq/rel and fence variants reject it.

## Commands

```sh
# emulator corpus (fast; no gem5/toolchain needed)
tests/litmus/run_litmus.sh

# corpus + mandatory gem5 L0 gate (shared gem5 build + RISC-V toolchain)
tests/litmus/run_litmus.sh --gem5

# regenerate/verify the checked-in arch-gate programs
tests/litmus/run_litmus.sh --emit-programs
tests/litmus/run_litmus.sh --check-programs
```

## Extending

Add a `LitmusTest` in `corpus.py` (template with `__ST__`, `__LD__`,
`__FENCE__`, `__SCOPE__` markers, result addresses, `sc_outcomes`,
`weak_outcomes`) and append it to `TESTS`.  The runner picks it up
automatically.  To put a variant in the gem5 gate, add it to `GATE_VARIANTS`,
run `--emit-programs`, and add a matching `GoldenVector` in
`sw/aurora_asm/golden.py` plus the expected name in
`tests/test_arch_gate.py`.

## Scope of the claim

The model is sequentially consistent.  Observing only the SC outcome is
expected and is **not** evidence that fences work in hardware.  Real weak
visibility, TSO, scope-aware coherence and RTL fences are G4; this corpus is
the reusable gate they will be run against.  The G5.xd opt-in bounded slice
(`AURORA_WEAK_MEM=1`, docs/03 §3.4b) is checked separately by
`tests/run_weakmem_sim.py` with `weak_model.py` as the independent
permitted/forbidden oracle; it is a bounded single-CU store-buffer slice, not
a full production weak/TSO model (IRIW disagreement remains forbidden and
MP's relaxed weak outcome is not produced).
