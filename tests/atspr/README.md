# Bounded ATS/PRI page-request and invalidation benches

`run_atspr.py` elaborates `aurora.AtsPriGen` and builds `tb_atspr.cpp` with
Verilator under the shared build lock (`JOBS=2` default). The directed bench
covers:

- capability/reset defaults and disabled-doorbell rejection;
- PRG/PRGI descriptor validation fault matrix (unsupported request/response
  form, opcode, access, malformed descriptor/range, bad permission, privilege
  mismatch, access permission, reserved bits/PRG scope, VA alignment/canonical
  range);
- ordered PRG responses, four-entry queue capacity/peak, queue-full rejection
  and hold/backpressure;
- PRGI global/VMID/ASID/VA-range invalidation broadcasts with exact fields and
  flush acknowledgement;
- stale-epoch suppression of a queued non-global PRGI behind a global one;
- PRG response timeout/retry and retry-exhausted terminal fault;
- PRGI invalidation timeout/retry/terminal fault and dispatch backpressure;
- start-block priority, invalidation-active evidence and IRQ mask/pending/W1C.

Run from the repository root:

```sh
python3 tests/atspr/run_atspr.py
python3 tests/atspr/run_atspr.py --skip-build
```

The independent cycle-level Python model is `tests/atspr/model.py` with unit
tests in `tests/test_atspr.py`. The full-RTL opt-in simulator companion is
`tests/run_atspr_sim.py` (built with `AURORA_ATS_PRI=1 JOBS=2
scripts/build_sim.sh`). The contract and register window are in
`docs/mmu-integration.md` §12.
