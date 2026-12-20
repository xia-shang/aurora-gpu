# Aurora GPU gem5 integration

Status: **implemented and runnable from the pinned gem5 submodule** (gem5
`v26.0.0.0`, RISC-V full-system bare-metal platform).  The Aurora model is a
native gem5 `SimObject`; it is *not* a wrapper around `aurora_sim`.  It
executes AISA kernels inside gem5 and accesses the same system memory (UMA)
as the RISC-V CPU.  There is no PCIe endpoint and no separate VRAM: the
existing Aurora BAR0 register ABI is reused as a plain SoC MMIO aperture.

gem5 is **not vendored**: it is a git submodule at `thirdparty/gem5`, pinned
to commit `fed0e07e930fecf1e73dce94dd44e69a5bf70c46` (tag `v26.0.0.0`,
official upstream <https://github.com/gem5/gem5.git>); see
[`GEM5_VERSION`](GEM5_VERSION) and the repository `.gitmodules`.  This
directory is the Aurora **EXTRAS overlay**: it lives beside the submodule and
is compiled in without modifying any upstream file.

Files:

```
thirdparty/
  gem5/                           # git submodule: upstream gem5 v26.0.0.0
  aurora-gem5/
    GEM5_VERSION                  # pinned release + commit
    README.md                     # this file
    src/SConscript                # EXTRAS build hook
    src/dev/aurora/AuroraGPU.py   # SimObject parameters
    src/dev/aurora/aurora_gpu.hh/cc # device: MMIO, CP ring, DMA, timing
    src/dev/aurora/aurora_isa.hh/cc # native AISA functional interpreter
    configs/aurora_fs.py          # RISC-V FS/UMA platform + device
    firmware/                     # RV64 bare-metal driver + test programs
    tests/run_gem5.sh             # smoke test (vecadd/saxpy/ring)
    tests/run_arch_gate.sh        # mandatory ISA/architecture gate
    tests/run_gem5_timing.sh      # calibrated-timing regression (v1|v2, 8 kernels)
    tests/run_gem5_holdout.sh     # held-out timing validation (v1|v2, 5 kernels)
    tests/measure_rtl.py          # run the timing set on aurora_sim --perf
    tests/fit_timing.py           # reproduce the v2 coefficient fit
    tests/build_gem5.sh           # submodule scons wrapper
    tests/gen_gate_vectors.py     # serialises sw/aurora_asm/golden.py
    tests/gen_timing_vectors.py   # timing-calibration kernel manifest
    tests/timing_baseline.json    # v1 measured RTL cycles + fitted parameters
    tests/timing_baseline_v2.json # v2 current-RTL cycles + fitted parameters
    tests/timing_baseline_v3.json # v3 queued-hierarchy table + parameters
    tests/gen_holdout_vectors.py  # held-out firmware header + RTL images
    tests/holdout_report.py       # PASS/WARN/FAIL error-table reporter
    tests/holdout_baseline.json   # v1 recorded held-out RTL counters
    tests/holdout_baseline_v2.json# v2 current-RTL held-out table
    tests/holdout_baseline_v3.json# v3 queued-hierarchy held-out table
    tests/timing_baseline_v4.json # v4 breadth recorded RTL evidence + fit
    tests/timing_v4.py            # v4 offline analytical/queued breadth model
    tests/fit_timing_v4.py        # v4 deterministic parameter refit check
    tests/timing_baseline_v5.json # v5 structural event hierarchy evidence + fit
    tests/timing_v5.py            # v5 offline discrete-event hierarchy model
    tests/fit_timing_v5.py        # v5 deterministic grid refit check
    tests/programs/*.s            # instruction-level gate vectors
```

## Supported gem5

| Item | Value |
|---|---|
| gem5 release | `v26.0.0.0` |
| gem5 commit | `fed0e07e930fecf1e73dce94dd44e69a5bf70c46` |
| Upstream | <https://github.com/gem5/gem5.git> |
| Checkout | `thirdparty/gem5` (git submodule) |
| ISA / CPU | RISC-V, `RiscvTimingSimpleCPU` (default; `--cpu atomic` available) |
| OS | none; the firmware is a bare-metal RV64 ELF loaded by `RiscvBareMetal` |
| Host compiler | GCC 15.2 / C++20 (gem5's requirement); GCC 11..16 supported |
| Python | 3.13 used here; gem5 requires >= 3.10 |

## Build

First initialize the submodule (a shallow clone is enough):

```sh
git submodule update --init --depth 1 thirdparty/gem5
```

System prerequisites (Debian/Ubuntu names): `build-essential scons m4
zlib1g-dev python3-dev`.  Build the **submodule** with this directory as the
EXTRAS root:

```sh
cd thirdparty/gem5
scons build/RISCV/gem5.opt -j"$(nproc)" \
      EXTRAS="$PWD/../aurora-gem5/src" \
      PYTHON_CONFIG=python3-config
```

or, from the repository root:

```sh
thirdparty/aurora-gem5/tests/build_gem5.sh
```

The `EXTRAS` mechanism compiles `aurora_isa.cc` / `aurora_gpu.cc`, generates
`params/AuroraGPU.hh`, and makes `m5.objects.AuroraGPU` importable.  Re-run
the same command after editing the device sources; only the Aurora objects and
the link are rebuilt.  Build products stay in `thirdparty/gem5/build/`, which
is git-ignored and never committed; the submodule source tree itself is not
part of Aurora's git history.

`tests/sync_into_gem5.sh` is only for a **separate** pre-built gem5 checkout
(`GEM5_SRC=/path/to/other/gem5`); it refuses to modify the pinned submodule.

### Rootless build used for the evidence below

This workspace has no system `python3-dev`, `scons` or `m4`.  The exact
rootless setup was:

```sh
# Python 3.13 + scons in a workspace venv (uv, workspace cache)
UV_CACHE_DIR=$PWD/.tools/uv-cache uv venv --python 3.13 .tools/venv
uv pip install --python .tools/venv/bin/python 'scons>=4.8'
# zlib headers/libs and m4 extracted from Ubuntu debs into .tools/sysroot;
# .tools/bin/g++ and .tools/bin/gcc are wrappers adding -I/-L for zlib.
cd thirdparty/gem5
PATH=/path/to/aurora/.tools/bin:$PATH \
LD_LIBRARY_PATH=/path/to/aurora/.tools/uv-python/cpython-3.13*/lib \
PYTHON_CONFIG=/path/to/aurora/.tools/uv-python/cpython-3.13*/bin/python3.13-config \
scons build/RISCV/gem5.opt -j28 EXTRAS="$PWD/../aurora-gem5/src"
```

The build products live in `thirdparty/gem5/build/`, which is gitignored.

## Run the smoke test

The firmware drives the GPU both through the legacy MMIO launch registers and
through the command-processor ring, and exercises the GPU firmware/front-end
MCU mailbox, and exits with `m5_exit(0)` only if all four tests pass:

The MCU is a functional model of the in-GPU PicoRV32 control processor: the
host window at `0x2c0..0x2ff` models boot/ready/heartbeat, the
single-outstanding mailbox (`PING`, `HEARTBEAT`, `GPU_STATUS`, `CP_STATUS`,
`CP_HEAD`, `PREEMPT`, `CTX_SWITCH`), context/switch state and CP status
readback. It does not execute the RV32I firmware image; the RTL firmware
(`sw/gpu-fw/`) is the end-to-end MCU→CP implementation. See
[`docs/11-gpu-mcu.md`](../../docs/11-gpu-mcu.md).

```sh
thirdparty/aurora-gem5/tests/run_gem5.sh
# or directly:
make -C thirdparty/aurora-gem5/firmware smoke
thirdparty/gem5/build/RISCV/gem5.opt --outdir=build/gem5/smoke \
    thirdparty/aurora-gem5/configs/aurora_fs.py \
    --firmware build/gem5/aurora_firmware.elf --stats
```

The script prints the gem5 stats (CPU seconds/ticks/instructions and the
`system.aurora.auroraGPU.*` counters) and requires `GEM5 SMOKE PASS`.

## Architecture gate (mandatory before RTL)

Any AISA instruction or semantic change must first be added to the reference
emulator and to the golden vector list, then pass the gem5 gate:

```sh
# 1. edit sw/aurora_asm/emu.py / isa.py / assembler.py
# 2. add the workload or instruction vector:
#      sw/aurora_asm/golden.py     (vector metadata + expected window)
#      thirdparty/aurora-gem5/tests/programs/*.s  (new instruction-level vector)
# 3. run the gate
thirdparty/aurora-gem5/tests/run_arch_gate.sh
```

The gate runs `vecadd`, `saxpy_f32`, `relu`, `shared_reduce`, `atomic_sum`
and instruction-level ALU/FP/MISC vectors through the native gem5 model and
compares every word of the result window against the reference emulator.
A change without a passing gate is not accepted; RTL/Verilator validation is
the step *after* the gate.

The scripts skip with a clear message when gem5 or the RISC-V toolchain is
absent (useful for laptops/CI-disabled trees).  Add `--strict` (or
`STRICT=1`) to turn a SKIP into a failure.

## What is modeled

* RISC-V full-system platform with the Aurora device on the SoC I/O bus and a
  DMA port on the system bus (UMA; no PCIe/VRAM).
* Legacy BAR0 launch registers (`CODE/CONST/GRID/BLOCK/ENTRY/CONTROL`,
  `STATUS`, `FENCE_SEQ/ACK`, `IRQ_STATUS`, `MAGIC`, `VERSION`).
* Command-processor ring: `DISPATCH` (64-byte descriptor), `FENCE`, `WAIT`,
  `TIMESTAMP`, `WRITE_REG`, `NOP`; ring head/tail, fence ack, IRQ status,
  fault/clear-fault.  `DRAW`/`COPY`/`FILL` return the CP "not implemented"
  fault `0x40` because the graphics pipeline is not in the gem5 model yet.
* AISA v1 functional ISA inside the SimObject: per-lane GPRs, predicates,
  uniform registers, global/shared/constant memory (1-16 byte widths),
  atomics, branches, barriers, warp ops, FP32 arithmetic/conversions, and
  warp MMA (`MMA.M16N8K16` INT8->INT32 and `MMA.M16N8K16.F16` FP16->FP32).
  TEX and FP16 scalar arithmetic fault with `ILLEGAL_INSTRUCTION` (input
  vectors in the gate avoid them).
* Multi-CU scheduling: workgroups are assigned round-robin to `num_cus`;
  each workgroup runs its warps round-robin with a per-instruction cost
  model (global memory +24, shared +8, FP +4, control +6, barrier +20 cycles,
  configurable through SimObject parameters).
* Device-initiated memory traffic goes through the `DmaDevice` DMA port using
  gem5's atomic memory protocol, so code fetch, descriptors, AISA loads/stores
  and result writeback traverse gem5's memory system.  The PLIC source is
  raised on completion when the IRQ mask enables it.

## Limitations / not yet modeled

* **Functional execution with analytical timing**, not a cycle-accurate SM
  pipeline.  There is no instruction-level pipeline, scoreboard or occupancy
  model; `warps_per_cu` is reported but not enforced as a residency limit.
* Device memory accesses use gem5's **atomic** protocol (coherent with the
  reference config's uncacheable AISA windows) and add a fixed latency to the
  cycle estimate; they do not create per-access timing/back-pressure in the
  gem5 event queue.
* The GPU has no L1/L2 cache model.  Shared memory is modeled functionally.
  The reference config uses uncacheable AISA buffers so the CPU and the
  device observe the same memory.
* No rasterizer, ROP, TEX or graphics memory path.  CP `DRAW` faults.
* Warp MMA (class 6 op 0/1: INT8->INT32 and FP16->FP32) is modeled;
  `TF32`/`MMA.SYNC`/`WMMA.*` are not.  The `mma_f16` golden vector covers
  FP16 MMA plus 128/64-bit staging in the arch gate.
* FP16/BF16 arithmetic and F2F conversions are not modeled yet (they fault).
* The interpreter is single-threaded per launch; gem5 time advances to the
  end of the modeled launch, so the device's fine-grained overlap with the CPU
  is approximated.
* No checkpoints/serialization of the device state yet; no PCIe.
* Exact cycle parity with the Chisel RTL is not a goal of this first model.

## Verification shortcuts

* `thirdparty/aurora-gem5/tests/run_isa_test.sh` compiles the interpreter
  without gem5 and checks it against all golden vectors (fast; useful before a
  gem5 rebuild).
* `thirdparty/aurora-gem5/tests/run_gem5.sh` is the full-system smoke test.
* `thirdparty/aurora-gem5/tests/run_arch_gate.sh` is the mandatory
  ISA/architecture gate.
* `thirdparty/aurora-gem5/tests/run_gem5_timing.sh --model v1|v2` runs the
  eight measured calibration kernels in `--gpu-timing calibrated` mode and
  checks them against the RTL kernel-active counters (±10% regression bound on
  that set only). `v1` uses `timing_baseline.json` (snapshot); `v2` uses
  `timing_baseline_v2.json` and, by default, measures the current RTL build
  live. See [`docs/10-gem5.md` §5.2](../../docs/10-gem5.md#52-calibration-v1-measured-set-only)
  and [§5.4](../../docs/10-gem5.md#54-calibration-v2-g8timing-v2-current-rtl).
* `thirdparty/aurora-gem5/tests/run_gem5_holdout.sh --model v1|v2` runs five
  kernels that were **not** used to fit either model, measures the RTL
  `sm__cycles_active` with `aurora_sim --perf`, and grades gem5 with
  PASS/WARN/FAIL bands (10% / 15%). It SKIPs when gem5, the toolchain or the
  RTL simulator is absent; `--baseline tests/holdout_baseline_v2.json` replays
  the recorded v2 counters. v2 defaults to a live current-RTL measurement; v1
  retains its snapshot tables. See
  [`docs/10-gem5.md` §5.3](../../docs/10-gem5.md#53-held-out-validation-v1-five-kernels-not-used-to-fit)
  and [§5.4](../../docs/10-gem5.md#54-calibration-v2-g8timing-v2-current-rtl).

## v4 breadth analytical model (offline, recorded RTL only)

`g8timing-v4-breadth` extends the timing work beyond the gem5 ``queued`` v3
path without changing gem5 or RTL.  It is a deterministic pure-Python
analytical/queued model over the recorded RTL tables on master for: 1/2/4/8/16
hashed L2 slices, pipelined/banked ports and the row-locality scheduler;
the bounded external memory controller; opt-in sector-fill MSHR accounting;
64-bit shared-atomic and COPY/FILL traffic; TMU sampling throughput; ROP
wide-pair cycle deltas; and the banked-RF cycle delta.

```sh
python3 thirdparty/aurora-gem5/tests/timing_v4.py
python3 thirdparty/aurora-gem5/tests/fit_timing_v4.py
PYTHONPATH=sw python3 -m unittest -v \
    tests.test_timing_v4 tests.test_timing_v3 tests.test_timing_fit
```

Recorded results: L2 fit MAPE 1.35% / held-out 3.15% with peak-outstanding
checks exact; memory controller active cycles (1126/44/548/59), 4/8-cycle
latencies, refresh-active 40 and `MEMCTL_CAP=0x40424441` exact; sector-fill
L1 `installs+replays=22=fill_sectors`; shared atomics 168×2 + 43×4 = 508
cycles and COPY `copy_ring` 20 reads / 29 writes / 900 copied / 396 filled /
10 commands exact; TMU fit MAPE 0.27% / held-out worst −4.80%; ROP-wide
13 pairs 1.06x–1.46x with fallback 81/65/1,025 cycle-equal and held-out clear
+3.81%; banked RF 1,714→1,594 cycles (saved 120).  See
[`docs/10-gem5.md` §5.6](../../docs/10-gem5.md#56-breadth-timing-model-v4-g8timing-v4-breadth-g84v3)
and [`docs/06-verification.md` §9](../../docs/06-verification.md).  It is not
wired into gem5's event queue and does not claim a full cache/coherence/DRAM
event model; global 64-bit atomic directed/random totals and COPY CP/SG/FW
rows remain recorded fixtures.

## v5 structural cache/event hierarchy (offline)

`g8timing-v5-structural` adds a deterministic discrete-event structural model
over the recorded-RTL v4 evidence without wiring anything into gem5's event
queue or changing RTL/default behavior.  It models an L1 front-end with
bounded slots/MSHRs, a hashed sliced/banked L2 with slots/MSHRs and a bounded
external transaction table, a FR-FCFS-like QoS scheduler (row hit > atomic >
read > write > age > round-robin), a bounded external memory controller
(queue/banks/open row/refresh) and a latency/bandwidth/concurrency DRAM stage.
When tracing is enabled it records request/response events for every stage.

```sh
python3 thirdparty/aurora-gem5/tests/timing_v5.py
python3 thirdparty/aurora-gem5/tests/fit_timing_v5.py
PYTHONPATH=sw python3 -m unittest -v \
    tests.test_timing_v5 tests.test_timing_v4 tests.test_timing_v3 tests.test_timing_fit
```

Recorded-RTL calibration/checks: the L2 cold-burst event model is fitted only
on the declared fit rows (slices 1/2/4 pipelined, 1 serial) with deterministic
grid search and validated on held-out slices 8/16 plus serial 2/4: fit MAPE
0.88% worst −2.17%, held-out MAPE 0.00%; all peak-outstanding checks exact
(4/8/15/15/15, serial 1).  The memory-controller contract is exact
(`0x40424441`, 4/8-cycle event latencies, active 1126/44/548/59,
refresh-active 40, max queue 4).  Row-locality RTL cycles remain recorded
fixtures; QoS policy ordering and a synthetic interleaved trace are checked
structurally.  The synthetic L1→L2→controller→DRAM trace (24 requests) checks
deterministic event order, bounded capacities, same-line ordering, bank
parallel/conflict tracking, MSHR backpressure direction and controller/DRAM
pairing; it is explicitly **not** an RTL measurement.  See
[`docs/10-gem5.md` §5.7](../../docs/10-gem5.md#57-structural-cacheevent-hierarchy-v5-g8timing-v5-structural-g842)
and [`docs/06-verification.md` §9](../../docs/06-verification.md).  Gaps: the
model is offline (not a gem5 cache event hierarchy or coherence/write-back
predictor), does not reproduce the recorded row-locality FR-FCFS RTL cycle
delta, and makes no generalization or performance claim.

## Timing modes

`--gpu-timing functional|analytical|calibrated` selects the device timing
model. `functional` is the default and preserves the original L0 gate
behavior; `analytical` is the structural issue/class/L1 model; `calibrated`
uses the RTL-fit coefficients. Parameter overrides are available as
`--gpu-inst-cost`, `--gpu-fetch-cost`, `--gpu-ic-miss-cost`,
`--gpu-ctrl-cost`, `--gpu-global-mem`, `--gpu-global-miss`,
`--gpu-global-word-milli`, `--gpu-global-atomic`,
`--gpu-wide-store-word-milli`, `--gpu-shared-word-milli`,
`--gpu-shared-bank-milli`, `--gpu-mma-cost`, `--gpu-l1-lines`,
`--gpu-i-lines`, `--gpu-launch-overhead` and the corresponding SimObject
params in `AuroraGPU.py`. A whole baseline can be supplied with
`--gpu-timing-json timing_baseline*.json`.

## License

gem5 is distributed under the **BSD 3-Clause license** (see the submodule's
`LICENSE` and `COPYING`; bundled `ext/` components carry their own permissive
licenses).  The Aurora overlay in this directory is Apache-2.0, like the rest
of the Aurora repository.  The submodule is not copied into Aurora's git
history; `.gitmodules` only records the upstream URL and the pinned commit.

## Measured evidence

Smoke run (`thirdparty/aurora-gem5/tests/run_gem5.sh`):

```
PASS vecadd-legacy
PASS saxpy-legacy
PASS ring-dispatch
GEM5 SMOKE PASS
gem5: exiting @ tick 343652000 ... code: 0
simTicks=343652000 simInsts=22370
system.aurora.auroraGPU.modeledCycles=378
```

Architecture gate (`thirdparty/aurora-gem5/tests/run_arch_gate.sh`): all 8
vectors pass (`vecadd`, `saxpy_f32`, `relu`, `shared_reduce`, `atomic_sum`,
`isa_alu`, `isa_fp`, `isa_misc`) with `simTicks=1466006000` and 630 modeled
GPU warp instructions.  The full logs/stats are in `build/gem5/smoke/` and
`build/gem5/gate-run/`; see
[`docs/10-gem5.md`](../../docs/10-gem5.md) §10 for per-vector numbers and
caveats.
