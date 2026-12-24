# Batch-15 memory/MMU residual closure tests

Standalone Verilator differential for the opt-in `vaiommu` residual profile:

- `tb_shared_mmu_vai.cpp` / `run_shared_mmu_vai.py`: elaborates
  `aurora.SharedMmuVaiGen` (three requester ports) and checks Sv39/Sv48
  mode-tagged TLB isolation, high-half Sv48 canonical acceptance and
  non-canonical/unsupported-mode rejection, 2 MiB/1 GiB/512 GiB leaves,
  misaligned/bad-satp faults, hardware A/D writeback and atomic-OR persistence
  (including TLB-hit D update and permission-fault non-mutation), precise PWC
  VA-range invalidation, and an independent Python reference walker.

Run from the repository root; the script acquires the shared heavy-build lock
itself (do not wrap it in another `flock` on the same lock):

```sh
JOBS=2 python3 tests/memres/run_shared_mmu_vai.py
```

`run_shared_mmu_vai.py` uses `scripts/sbt.sh hw runMain
aurora.SharedMmuVaiGen ...` followed by Verilator on the generated RTL and the
standalone bench. It reuses an existing simulator only with `--skip-build`.

The Vaiommu scanout beat stream and the AtsPriVai PRG translation extension are
covered by the existing `tests/vaiommu/run_vaiommu.py`,
`tests/vaiommu/run_atspri_vai.py` and `tests/run_vaiommu_sim.py` rows; all new
host MMIO behavior reuses the existing `ATSPRI_*` and `VAIOMMU_*` windows (no
new MMIO reservation).
