# Bounded remote/device-TLB invalidation protocol benches

`run_tlb_inv.py` elaborates `aurora.TlbInvalidationGen` and builds
`tb_tlb_inv.cpp` with Verilator. The directed bench covers:

- capability/reset defaults and disabled-doorbell rejection;
- global, VMID, ASID and VA-range scope broadcasts with exact field tags;
- malformed descriptor matrix (reserved bits, unaligned/overflowing VA,
  zero/over-limit pages);
- four-entry queue full/backpressure, FIFO ordering, local-busy drain
  deferral, completion sequence counters;
- timeout/retry clean recovery and retry-exhausted terminal fault;
- stale-epoch suppression of a queued ASID invalidation behind a global one;
- completion/fault IRQ pending, masking, W1C clear and output gating.

Run from the repository root:

```sh
python3 tests/tlb_inv/run_tlb_inv.py
python3 tests/tlb_inv/run_tlb_inv.py --skip-build
```

The independent Python model is `tests/test_tlb_invalidation_model.py`; the
full-RTL opt-in simulator companion is `tests/run_tlb_inv_sim.py` (built with
`AURORA_TLB_INV=1 JOBS=2 scripts/build_sim.sh`). The contract and register
window are in `docs/mmu-integration.md` §10.
