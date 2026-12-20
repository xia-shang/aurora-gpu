# Bounded two-stage MMU directed bench

`run_two_stage.py` elaborates `aurora.TwoStageMmuGen` and builds
`tb_two_stage.cpp` with Verilator. The bench drives the stage-1 and stage-2
page-table walker channels independently and checks:

- stage-2-disabled combinational single-stage pass-through (no stage-2
  memory requests or counters);
- VA -> GPA -> HPA translation through both Sv39 walkers with per-stage
  TLB/PWC reuse, walk-line and translation counters;
- stage-1 vs stage-2 fault attribution for invalid PTE, permission and A/D
  faults, sticky fault evidence including intermediate GPA, clear/recovery;
- loud rejection of GPA bit 39 (code 11) and unsupported stage-2
  configuration (code 10) with no memory request;
- flush-all, flush-by-ASID and stage-2-only flush remap observation.

Run from the repository root (after `source scripts/env.sh`):

```sh
python3 tests/two_stage/run_two_stage.py
python3 tests/two_stage/run_two_stage.py --skip-build
```

The full-RTL default-simulator companion is `tests/run_two_stage_sim.py`; the
independent Python model is `tests/test_two_stage_mmu_model.py`. The register
window contract is in `docs/mmu-integration.md` §9 and `docs/cp-abi.md` §9.13.
The opt-in invalidation-protocol benches live in `tests/tlb_inv/` and
`tests/run_tlb_inv_sim.py` (with the `DTLB_*` window in `docs/mmu-integration.md`
§10).
