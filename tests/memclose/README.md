# Batch-14 memory/MMU/ATS hardening and DRAM/coherence race closure

This directory contains the bounded H1-H5 verification/closure harness added by
the `feature/memclose` coarse batch. All standalone RTL builds are serialized
under `/tmp/opencode/aurora-build.lock` with `JOBS=2`; the RTL modules are the
existing clean-room generators (`AtsPriGen`, `TwoStageMmuGen`,
`MemControllerGen`, `CohIoCoordinatorGen`, `CompressedBackingGen`).

- **H1** `h1_ats_race_tb.cpp` + `tests/test_memclose_h1.py`: ordered response
  FIFO/no-duplicate/late-ready behavior, unsupported unordered form rejection,
  timeout/retry/terminal evidence, stale epoch suppression, per-VMID
  invalidation isolation, startBlock/invBusy drain and duplicate-ack immunity.
- **H2** `h2_two_stage_race_tb.cpp` + `tests/test_memclose_h2.py`: nested
  two-stage stage-1/stage-2 fault and recovery matrix, nested PTE GPA->HPA
  fetch attribution, 48-bit VA non-canonical rejection/recovery, invalidation
  /remap/clean-rerun and bounded scanout alias contract model.
- **H3** `h3_dram_trace_tb.cpp` + `dram_model.py` +
  `tests/test_memclose_h3.py`: deterministic row-locality/priority-aging/
  refresh-deferral and five seeded mixed traces emitted as JSONL, calibrated
  against an independent cycle model (cycles/counters/grant order/digest).
- **H4** `h4_coh_race_tb.cpp` + `tests/test_memclose_h4.py`: coherent fabric
  race matrix over host store/L2 writeback/CP/CU/MCU/DMA participants,
  invalidation/flush/fence ordering, epoch races, duplicate/late acks and
  timeout/recovery with exact counters.
- **H5** `h5_cache_stress_tb.cpp` + `tests/test_memclose_h5.py`: compressed
  backing/write-back/policy sideband/ECC/host-coherence stress, fault/clear
  recovery and the unsupported-combination loud-rejection matrix.

Run:

```sh
flock /tmp/opencode/aurora-build.lock env JOBS=2 python3 tests/memclose/run_rtl.py --save-baseline
PYTHONPATH=sw:tests python3 -m unittest \
  tests.test_memclose_h1 tests.test_memclose_h2 tests.test_memclose_h3 \
  tests.test_memclose_h4 tests.test_memclose_h5 -v
python3 tests/memclose/run_negative_matrix.py
```

Trace baselines `h3_rtl_trace.jsonl` and `h5_rtl_trace.jsonl` are emitted by
the actual standalone RTL benches and checked in for deterministic model
calibration/differential evidence. The negative matrix exits 2 before any
elaboration with explicit per-profile diagnostics.
