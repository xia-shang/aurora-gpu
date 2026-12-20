# Standalone ROP RTL bench

`tb_rop.cpp` drives `ROP.sv`'s single 512-bit `AuroraMemPort` from a 2048-line
(128 KiB) backing store and prints per-job pass/fault/clear/early-Z/Hi-Z and
G6.5j wide-profile counters. `run_rop.py` elaborates the default ROP
(`AuroraConfig.ropWide=false`), builds the Verilator bench, runs the directed
G6.4/G6.5/G6.3 job matrix plus the optional seeded random differential, and
compares every byte/counter with `tests/test_rop_model.py`.

`run_wide.py` builds the opt-in G6.5j profile in a separate directory
(`AURORA_ROP_WIDE=1`, `hw/build/rop-wide/`) so the default bench artifacts are
untouched. It runs matching mode-0 (serial), mode-1/group-0 (2-lane pair) and
mode-1/group-1 (4-lane quad) jobs from fresh images, verifies byte-identical
colour/depth/stencil/resolve/query memory against the model, checks the
`ROP_WIDE_*` pair and `ROP_WIDE2_*` quad port counters, rejects reserved
selector/group modes 2/3 with fault 3, and asserts the measured cycle
improvement for paired and quad 1x jobs (including same-pixel/same-line
collisions, mixed hazards, odd tails, out-of-range fallback and all colour
formats). The G6.5j.3 continuation adds a seeded-random differential and
directed matrix for the bounded 2/4-lane wide early-Z pairing path
(`ROP_WIDE3_*`: invariant depth/stencil/bounds/bias tests, exact survivor
compaction, countOut, collision/line hazards, tails, out-of-range and
Hi-Z/MSAA/clear fallback, reserved mode-3 rejection), checking its 8 counter
words alongside the untouched pair/quad windows. G6.5j.4a adds bounded 2/4-lane
4× MSAA early-Z/Hi-Z grouping (`ROP_WIDE4_*`): unique depth/optional-stencil
line reads, per-sample survivor compaction of both record lines, optional
conservative Hi-Z tile skips with exact masks/counters, strict serial fallback
for clear/resolve/MRT/8×/tails/out-of-range, reserved mode-3 rejection, and
directed + seeded-random differentials for both pair and quad modes.

```sh
python3 tests/rop/run_rop.py --random 100
python3 tests/rop/run_wide.py
```

CTest rows: `rop_wide_bench_rtl` (this standalone bench). The full-simulator
host-window differential is `tests/graphics/run_rop_wide.py`
(`rop_wide_raw_rtl`, skips 77 when
`build/obj_dir_rop_wide/aurora_sim` is absent; build it with
`AURORA_ROP_WIDE=1 JOBS=2 scripts/build_sim.sh`). It checks the
`ROP_WIDE_*`/`ROP_WIDE2_*`/`ROP_WIDE3_*`/`ROP_WIDE4_*` windows,
mode/group/wide3/wide4 readback, quad/early-Z/MSAA-Hi-Z counters, negative
selector/group/wide3/wide4 faults and byte-exact memory against the model.
