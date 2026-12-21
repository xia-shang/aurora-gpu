# G6.6q.4b bounded MMU-translated texture-address tests

Opt-in profile: `AURORA_TEX_MMU=1 JOBS=2 scripts/build_sim.sh`
(`build/obj_dir_texmmu/aurora_sim`; combine with `AURORA_SHARED_MMU=1` for the
`texmmu-shared` directories). Default builds keep physical descriptor-computed
texture fetching and read the `TEX_MMU_*` window (`0x268c..0x26bf`) as zero.

- `python3 -m unittest tests.test_texmmu` (with `PYTHONPATH=sw:tests`) runs
  the independent model/unit tests: descriptor paging-extension validation,
  Sv39 root/ASID/VMID-tagged TLB/PWC behavior, mapped/remapped/unmapped fault
  attribution and recovery, and exact RGBA8 TEX/TLD/TXL model outputs.
- `tests/texmmu/run.sh` elaborates `TexMmuGen` (opt-in `TextureUnit`) and runs
  the standalone Verilator bench. The bench uses a deterministic memory port
  and a fault-injectable MMU responder to validate descriptor-extension
  rejections, satp/ASID/VMID propagation, translated line fetches, fault
  attribution/clear/recovery and byte-exact outputs.
- `python3 tests/run_texmmu_sim.py --sim build/obj_dir_texmmu/aurora_sim`
  runs the raw full-RTL differential: mode-0 physical fallback, mapped Sv39
  TEX/TLD/TXL with a packed two-level mip ladder against the independent
  model, root-tagged and VMID-tagged TLB/PWC isolation under the same
  VA/ASID, leaf-PTE remap + `MMU_FLUSH`, unmapped fault
  attribution/clear/recovery, noncanonical
  VA attribution, loud descriptor/format rejections and a valid-descriptor
  recovery. `--mode window --sim build/obj_dir/aurora_sim` checks the default
  build's 13-word window reads zero and ignores writes.
