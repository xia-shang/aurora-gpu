# MCU aperture shared-MMU differential (G4.4.4b)

`run_mcuio.py` drives the opt-in `AURORA_MCU_SHARED_MMU=1` AuroraTop
simulator (`build/obj_dir_mcuio/aurora_sim`). It loads two tiny clean-room
RV32I firmware images through the normal host `MCU_RAM_*` path and checks:

1. **Main MCU aperture differential** (`run_mcuio.py` firmware A): mapped
   read/write, shared TLB hit, remapped PTE + `IOMMU_FLUSH_PASID`, unmapped
   invalid-PTE read, read-only write permission fault, A/D write fault, device
   U/MXR policy, PASID and VMID tag isolation, PASID-table root change +
   reload flush-all, reserved/unsupported control rejection (code 10),
   40-bit aperture overflow rejection (code 11), non-canonical IOVA code 1,
   disabled bypass, and exact device-memory/fault/shared-window evidence.
2. **Cross-engine coordination** (firmware B): the MCU fills the shared TLB
   for ring/TIMESTAMP pages; a real CP hardware context with the same
   root/ASID/VMID executes a NOP/FENCE/TIMESTAMP ring with zero CP walks;
   a host PTE remap + `SH_MMU_FLUSH_ASID` forces a fresh MCU translation that
   observes the new physical page.

The independent Python reference models are `tests/test_mmu_model.py` and
`tests/test_mcu_shared_mmu_model.py`; the standalone shared hierarchy bench
`tests/shared_mmu/run_shared_mmu.py` also covers the MCU engine class
(`engine=3`) attribution on its existing three-port service.

Run from the repository root after `AURORA_MCU_SHARED_MMU=1 JOBS=2
scripts/build_sim.sh`:

```sh
python3 tests/mcu/run_mcuio.py --sim build/obj_dir_mcuio/aurora_sim
```
