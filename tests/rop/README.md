# Standalone ROP RTL bench

`tb_rop.cpp` drives `ROP.sv`'s single 512-bit `AuroraMemPort` from a 2048-line
(128 KiB) backing store and prints per-job pass/fault/clear/early-Z/Hi-Z and
G6.5j wide-profile counters. `run_rop.py` elaborates the default ROP
(`AuroraConfig.ropWide=false`), builds the Verilator bench, runs the directed
G6.4/G6.5/G6.3 job matrix plus the optional seeded random differential, and
compares every byte/counter with `tests/test_rop_model.py`.

New depth/stencil attachment formats are covered by the same standalone
differential and `tests/rop/test_depthfmts_model.py`: D16_UNORM (encoding 3,
u16/pixel), X8_D24_UNORM_PACK32 (encoding 4, low-24 depth + preserved top
byte) and S8_UINT (encoding 5, u8/pixel stencil-only at `stencil_base`), all
1x serial-path jobs with clear, compare/write, Hi-Z, negative aspect/MSAA/
resolve/reserved/aligned-base matrices and byte-exact model/RTL comparison.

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
G6.5j.4c extends the same `ROP_WIDE4_*` window (`ROP_WIDE4_CTL` bits `[3:2]`)
with bounded 2/4-lane 8× MSAA single-target normal-fragment grouping:
whole-group bounds precheck, unique active depth/optional-separate-stencil
line loads, lane-ordered owner-line per-sample test/stencil/depth updates and
union-strobe writes, unique passing colour line loads/blends/writes in lane
order, deterministic shared wide4 counters, strict serial fallback for
clear/resolve/MRT/alpha/early-Z/Hi-Z/1x/4x/tails/out-of-range, and loud
reserved/conflict control fault 3 (ignored in wide mode 0).

```sh
python3 tests/rop/run_rop.py --random 100
python3 tests/rop/run_wide.py
python3 tests/rop/run_atom.py
```

`run_atom.py` builds the opt-in G6.5j.4b bounded per-fragment atomic colour
RMW slice in a separate directory (`AURORA_ROP_ATOM=1`, `hw/build/rop-atom/`)
with `ROP_ATOM_*` counters. It compares every job byte-for-byte against the
independent model and checks the exact group/tail/serial/fallback counters:
RGBA8_UINT/R32_UINT ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS, byte masks, CAS
success/failure, same-line/same-pixel 4-fragment group line buffering and
forwarding, 1..3 tails and out-of-range group strict serial atomic fallback,
depth/stencil serial atomic jobs, strict serial fallback for non-RGBA8
formats/MSAA/clear/resolve/MRT/early-Z/Hi-Z/alpha, reserved mode/format/op/
reserved-bit fault-3 rejects without writes, mode-0 selector ignores, query
accumulation and seeded-random differentials.

CTest rows: `rop_wide_bench_rtl` and `rop_atom_bench_rtl` (this standalone
bench). The full-simulator
host-window differential is `tests/graphics/run_rop_wide.py`
(`rop_wide_raw_rtl`, skips 77 when
`build/obj_dir_rop_wide/aurora_sim` is absent; build it with
`AURORA_ROP_WIDE=1 JOBS=2 scripts/build_sim.sh`). It checks the
`ROP_WIDE_*`/`ROP_WIDE2_*`/`ROP_WIDE3_*`/`ROP_WIDE4_*` windows,
mode/group/wide3/wide4/wide4-normal readback, quad/early-Z/MSAA-Hi-Z/8x-normal
counters, negative selector/group/wide3/wide4/reserved/conflict faults and
byte-exact memory against the model.
`tests/graphics/run_rop_atom.py` (`rop_atom_raw_rtl`, skips 77 without
`build/obj_dir_rop_atom/aurora_sim`, built with
`AURORA_ROP_ATOM=1 JOBS=2 scripts/build_sim.sh`) checks the disjoint
`ROP_ATOM_*` `0x2540..0x258c` window readbacks, mode/format/op reserved
fault-3 negative matrix, byte-exact job dumps and counters, and default-build
window-zero/inert serial behavior with `--default-ok`.

Batch 13 extends the same two opt-in profiles without new build profiles:

* `AURORA_ROP_WIDE=1` also exposes the disjoint `ROP_FULL_*` window
  (`0x2a00..0x2a3c`, 16 registers, `END=0x2a40`): `ROP_FULL_CTL` enables the
  extended per-target blend/logic matrix, stencil-shadow early-Z/Hi-Z
  write-through, row-band partial clear/resolve with resolve sample mask and
  zero-base skip, attachment alias rejection, and oct-lane (8-fragment) 1×
  normal/early-Z/Hi-Z grouping; `ROP_FULL_BLEND0..3`, `CONST`, `PARTIAL` and
  `RESOLVE` carry the operands and the seven `ROP_FULL_*` counters report
  jobs/groups/fast-fragments/fallback/hazards/collisions/rejects. The 8× MSAA
  normal path (`ROP_WIDE4_CTL` bits `[3:2]`) now also supports 1..4 MRT colour
  attachments with per-target formats/blends/masks and per-sample
  line-buffered RMW/forwarding. `tb_rop.cpp` appends the MRT/full tokens after
  the existing scenario fields and prints `full=...` counters; default builds
  keep the ROP block ABI at 134 ports and read/write the window as zero/inert.
* `AURORA_ROP_ATOM=1` expands `ROP_ATOM_OP` format to three bits (`0..5`):
  RGBA8_UINT, R32_UINT, R16_UINT, R32_SINT, R16_SINT and bounded RGBA16F
  (64-bit raw EXCH/CAS only). Mode 1 now rejects unsupported attachment/job
  combinations (non-RGBA8 marker format, MSAA, MRT, clear, early-Z/Hi-Z,
  resolve, alpha) loudly with fault 3 instead of falling back to serial; mode
  0 remains the serial default.

Bounded SFLOAT/RGBA32F colour blending and 8/16-byte secondary MRT targets use
a two-line 1x fragment record (128 bytes): line 0 keeps the legacy 64-byte
record and line 1 carries one 16-byte source slot per target (raw binary32
RGB[A] for float blends, encoded storage bytes for wide non-float targets).
`run_rop.py` exercises legacy/generic float blend factors and ops on RGBA16F,
RGBA32F, R32F, R16G16F and RGBA16 targets, mixed-width MRT (RGBA8 + RGBA32F /
RGBA16F / RGBA16_UNORM, two RGBA32F targets) and the loud fault-3 matrix
(float blend MSAA, dual-source SRC1 factors on floats, MSAA secondary wide
targets, batched multi-target wide clear). Constants are the existing 16-bit
UNORM values interpreted as `c16 * fl(1/65535)` with exact 0/1 endpoints;
unsupported float factor forms fault 3 before memory.
