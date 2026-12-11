# 17 — Release and verification gate (G8.1 first increment)

Status: **first G8 increment implemented and run.** The gate executes the
available evidence, records what is stale or missing as `SKIP`, and maps each
row to V0–V5. It is **not** a release: V1–V5 are open, the reused build
artifacts are older than the checked-out revision, and there is no CTS,
calibrated timing model or FPGA evidence. Nothing in this document turns a
skip into a pass.

The companion Vulkan subset plan is
[`17-conformance.md`](17-conformance.md). The level definitions and evidence
rules are owned by [`14-verification-plan.md`](14-verification-plan.md); the
phase plan is [`13-real-gpu-roadmap.md` §4](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan).
The G0 harness this gate extends is [`15-g0-baseline.md`](15-g0-baseline.md).

## 1. What the gate does

`scripts/run_release_gate.sh` (Python driver `scripts/release_gate.py`) is the
command-level form of the G8.1 row. On every run it:

1. records the revision (`git rev-parse HEAD`, branch, dirty files, submodule
   SHAs), the host, the tool versions (including `ctest` and LLVM `opt`) and
   the RTL/sim configuration;
2. fingerprints the expected artifacts (path, mtime, size, SHA-256, symlink)
   **and their primary binaries**, and marks an artifact stale when it
   predates the last commit touching the sources it was built from;
3. runs the G0 matrix through `scripts/g0_gate.py` for the rows whose
   artifacts are usable (or reuses a G0 manifest with `--g0-manifest`);
4. adds the release-only rows: the split host/RTL Vulkan CTest runs, the
   explicit LLVM-compiler CTest gate, the emulator litmus outcome-set gate,
   the G3 and L2 RTL differentials, the gem5 L0 architecture gate and the
   V3/V4/V5 level meta rows;
5. checks a fixed **count contract** per row (for example Python `348` tests,
   CTest `17` host + `3` RTL, `6` compiler tests, gem5 `27` vectors, `48` MCU
   stages), so a silently shrunken suite is a failure, not a smaller pass;
6. writes `build/release/<UTC timestamp>/manifest.json` with per-row
   PASS/FAIL/SKIP, the observed status for skipped stale rows, the V0–V5
   mapping, artifact provenance and gaps; exits `0` only when the verdict is
   `PASS`.

The default run **never builds**. The G0 build steps are not invoked, the two
~15 min RTL graphics demos are skipped unless `--slow` is passed, the module
testbenches are skipped unless `--module-tbs` is passed, and the GPU firmware
is treated as an artifact rather than rebuilt.

## 2. Running it

### 2.1 Prerequisites

- built artifacts under `build/` **or** another checkout's `build/` via
  `--build-dir` (the manifest records that the artifacts are external);
- the pinned submodules for a complete run (`git submodule update --init
  --recursive`); the Python PicoRV32 checks fail without `thirdparty/picorv32`;
- system `ctest`, `make`, `gcc`; LLVM `opt` for the compiler tests (the path is
  baked into the CTest binaries at configure time);
- a built `gem5.opt` and RISC-V bare-metal GCC for the V3 L0 row. The gate
  accepts an external pinned binary with `--gem5-opt` and `--riscv-bin`; it
  records the binary's SHA-256 and the submodule gitlink, but it cannot prove
  which revision produced an external binary.

### 2.2 Commands

```bash
# Default: existing artifacts, no builds, stale artifacts are SKIPs.
scripts/run_release_gate.sh --build-dir build

# Diagnostic run: execute stale rows for regression signal.  The rows still
# record SKIP with observed_status; stale evidence is never a release pass.
scripts/run_release_gate.sh --build-dir build --run-stale

# Full release policy: all slow rows, no SKIP tolerated.  This needs a fresh
# in-tree build and the checked-out submodules.
scripts/run_release_gate.sh --build-dir build --strict --slow

# Reuse an existing G0 manifest (the G0 revision must match HEAD).
scripts/run_release_gate.sh --build-dir build \
    --g0-manifest build/g0/<timestamp>/manifest.json

# Worktree without its own .tools, using the main checkout's built gem5 and
# RISC-V toolchain; the artifacts are still marked external.
scripts/run_release_gate.sh \
    --build-dir /path/to/main/build \
    --gem5-opt /path/to/main/thirdparty/gem5/build/RISCV/gem5.opt \
    --riscv-bin /path/to/main/.tools/riscv/usr/bin

# Optional heavy rows.
scripts/run_release_gate.sh --module-tbs   # standalone Verilator TBs
scripts/run_release_gate.sh --slow         # triangle + cube (~15 min each)

# Inspect the matrix without running it.
scripts/run_release_gate.sh --list
```

### 2.3 Modes

| Flag | Effect |
|---|---|
| *(none)* | No build. Rows with missing/stale artifacts are SKIPs. Slow and optional rows are SKIPs. |
| `--build-dir DIR` | Use artifacts from another directory. Project artifacts from outside this worktree are **SKIPs** by default (smoke evidence is not release evidence). |
| `--allow-external-artifacts` | Allow foreign project artifacts to run. They stay marked `external`, force `complete=false`, and are a `--strict` failure. Diagnostic only. |
| `--run-stale` | Execute rows whose artifacts are stale, for diagnosis. The final status remains SKIP with `observed_status` and the stale artifact named. |
| `--slow` | Run `rtl-triangle` and `rtl-cube`. |
| `--module-tbs` | Run the standalone SharedMem/MMU/ROP/CP/CP-context TBs. They rebuild RTL; this is the one opt-in heavy row. |
| `--build-firmware` | Let the MCU test rebuild `build/gpu-fw` instead of using the existing image. Requires RISC-V GCC on `PATH`. |
| `--strict` | Any SKIP (row, in-suite test, meta or optional row) fails the run. Also fails on a dirty tree, external artifacts, or an unchecked-out `thirdparty/gem5`. |
| `--g0-manifest PATH` | Reuse a G0 manifest instead of running the G0 matrix. A revision mismatch is a gate error. |
| `--only a,b` | Run only the named release rows; everything else is a SKIP. Useful for one-row diagnosis. |
| `--gem5-opt`, `--riscv-bin`, `--tools-dir` | External tool locations; recorded in the manifest. |

## 3. Gate policy

### 3.1 Freshness and provenance

The release gate is stricter than G0 about stale artifacts:

| Situation | Default | `--run-stale` | `--strict` |
|---|---|---|---|
| Artifact newer than its source commit | run | run | run |
| Artifact older than its source commit | **SKIP** with path/mtime/commit | run, but final status **SKIP**; `observed_status` recorded | **FAIL** (skip) |
| Artifact missing | SKIP | SKIP | FAIL |
| Project artifact from outside this worktree | **SKIP** (rebuild here) | same | FAIL |
| Project artifact outside, with `--allow-external-artifacts` | run, `complete=false`, gap | same | FAIL |
| `thirdparty/gem5` not checked out | run external `gem5.opt`, gap | same | FAIL |
| Artifact changes during the run | **FAIL** (concurrent build) | **FAIL** | **FAIL** |
| Worktree dirty | run, `complete=false`, gap | same | FAIL |
| Python suite has skipped tests | PASS if within the documented allowance | same | FAIL (a skip is not a pass) |

`gem5.opt` is treated as a **tool**, not a project artifact: an external
pinned binary may run the L0 arch gate, but it is recorded by SHA-256 and the
build revision is not provable from this worktree. `complete` is `true` only
for a PASS with no SKIPs, no in-suite skips, no stale or external artifact, a
clean tree, all submodules checked out, no artifact changed during the run and
every level PASS. A `PASS` verdict with `complete=false` means "the rows that
could produce evidence passed"; it is not a release.

### 3.2 Count contract

These counts are part of the gate. A change that shrinks the suite, drops a
CTest entry or changes the goldens updates this table **and** the gate in the
same change.

| Row | Expected |
|---|---|
| `python-suite` | 385 tests, `OK`, at most 5 documented skips (standalone MMA bench not built) |
| `libaurora-unit` | 212 checks |
| `libaurora-integration` | 109 checks |
| `litmus-emulator` | 54 variants, only permitted outcomes |
| `vulkan-ctest-host` | 17/17 host/API entries, 100% |
| `vulkan-ctest-rtl` | 3/3 RTL SimBackend entries, 100% |
| `llvm-compiler` | 6/6 compiler entries, 100%, `llvm_compiler` not skipped |
| `rtl-vecadd` | 32/32 words |
| `rtl-atomics` | 1,344/1,344 words |
| `rtl-coalesce` | 7 kernels |
| `rtl-mcu` | 48 named stages |
| `g3-rtl` | `g3_warp_dual` + `g3_smem_bank` PASS |
| `l2-rtl` | 7 kernels |
| `rtl-triangle` / `rtl-cube` | 16,384 RGB pixels each |
| `soc-default` / `soc-ring` / `soc-mmu` | `soc_tb: PASS` |
| `gem5-arch-gate` | 32 golden vectors (`0x20`) |

### 3.3 What a skip means

`SKIP(reason)` is an explicit statement that the gate did not produce evidence,
not that the feature is absent. Typical reasons are a stale artifact, a
missing tool, a slow row not requested, a missing optional build, or an
unstarted level. The level table in the manifest keeps those rows visible; the
strict mode turns every one of them into a failure.

## 4. The manifest

Schema `aurora-release-manifest/1`, written to
`build/release/<UTC timestamp>/manifest.json` (git-ignored; commit the
summary/hash, not the bulky log tree).

| Field | Content |
|---|---|
| `verdict` | `PASS` iff no scored row failed and no gate/provenance error occurred |
| `complete` | PASS with no skips, no in-suite skips, clean tree, in-tree fresh artifacts, submodules checked out, all levels PASS |
| `mode` | flags, build/out directory, tools, selected G0 rows |
| `revision` | SHA, branch, dirty files, submodule states/SHAs |
| `host`, `tools`, `config` | host, tool versions (including `ctest`, LLVM `opt`, gem5), RTL configuration |
| `artifacts` | per artifact: primary path, files, mtime, size, SHA-256, stale/stale-against, external flag |
| `artifact_changes` | artifacts whose fingerprint changed during the run (a concurrent build); non-empty is a `FAIL` |
| `g0` | G0 manifest path, verdict, summary, reuse/error state |
| `steps` | per row: levels, status, `observed_status`, command, requires, counts, `count_check`, log, reason, copied artifacts |
| `levels` | per V-level: `status`, scored rows, informational rows, scope, `closure: open`, missing evidence |
| `summary` | PASS/FAIL/SKIP counts, in-suite skips, level statuses |
| `gaps` | human-readable list: failures, skips, stale/external artifacts, unchecked submodules, dirty tree, unstarted levels |

## 5. Current matrix

Latest recorded run: a no-build gate on this worktree's in-tree artifacts at
the commit that contains this document. The Vulkan ICD/CTest build was
produced in this worktree from the checked-out sources (20 entries); the
worktree has no `aurora_sim`, SoC simulator or gem5 submodule of its own.
Summary: **6 PASS, 0 FAIL, 18 SKIP, 5 in-suite skips**, `verdict: PASS`,
`complete: false`.

The "observed" column is deliberately mostly empty: the release run does not
execute project artifacts from another checkout. A development diagnostic
against the shared main-checkout `build/` tree executed the stale rows; it is
not release evidence (see §5.2).

| ID | Levels | Release status | Observed | Evidence / reason |
|---|---|---|---|---|
| `python-suite` | V0 | **PASS** | — | 385 tests, 5 skipped, `OK`; the 5 skips are the standalone MMA RTL bench |
| `libaurora-unit` | V0 | **PASS** | — | 212 mock checks |
| `litmus-emulator` | V1 | **PASS** | — | 54 variants, permitted outcomes only; emulator model, **not** RTL memory-model evidence |
| `vulkan-ctest-host` | V5 | **PASS** | — | 17/17 host/API CTest entries from the in-tree Vulkan build |
| `vulkan-ctest-rtl` | V5 | SKIP (no `sim`) | — | the 3 RTL SimBackend entries need `build/obj_dir/aurora_sim`; not built in this worktree |
| `llvm-compiler` | V5 | **PASS** | — | 6/6 compiler entries, `llvm_compiler` passed (LLVM 18 `opt`) |
| `libaurora-integration` | V2 | SKIP (no `sim`) | — | 109-check expectation; not executed without the RTL simulator |
| `rtl-vecadd` | V2 | SKIP (no `sim`) | — | 32/32-word expectation; not executed |
| `rtl-atomics` | V1/V2 | SKIP (no `sim`) | — | 1,344/1,344-word expectation; not executed |
| `rtl-coalesce` | V1/V2 | SKIP (no `sim`) | — | 7-kernel expectation; not executed |
| `rtl-mcu` | V1/V2 | SKIP (no `sim`) | — | 48-stage expectation; a diagnostic run against the shared stale simulator failed, which is an artifact gap, not an RTL regression |
| `g3-rtl` | V2 | SKIP (no `sim`) | — | `g3_warp_dual`/`g3_smem_bank` expectation; not executed |
| `l2-rtl` | V2 | SKIP (no `sim`) | — | 7-kernel expectation; not executed |
| `rtl-triangle` | V2 | SKIP (slow + no `sim`) | — | not executed; pass `--slow` after a rebuild |
| `rtl-cube` | V2 | SKIP (slow + no `sim`) | — | not executed; pass `--slow` after a rebuild |
| `soc-default` | V2 | SKIP (no `soc_sim`/`soc_fw`) | — | not executed; no in-tree SoC build |
| `soc-ring` | V2 | SKIP (no `soc_sim`/`soc_ring`) | — | not executed; no in-tree SoC build |
| `soc-mmu` | V2 | SKIP (no `soc_sim`/`soc_mmu`) | — | not executed; no in-tree SoC build |
| `gem5-arch-gate` | V3 | **PASS** | — | 32/32 golden vectors; external `gem5.opt` tool, SHA-256 recorded, build revision not provable here |
| `module-tbs` | V1 | SKIP (opt-in) | — | SharedMem/MMU/ROP/CP/CP-context TBs rebuild RTL; pass `--module-tbs` |
| `g5-mma-system` | V2/V5 | SKIP (no MMA build) | — | `build/obj_dir_mma/aurora_sim_mma` absent |
| `v3-calibrated-timing` | V3 | SKIP (partial) | — | L1 `g8timing-v1` (8 fit kernels, worst 8.3%) and held-out v1 exist (2 PASS/2 WARN/1 FAIL on the fit snapshot; 0 PASS/1 WARN/4 FAIL on current sources, worst −45.7%); model v1 is tied to the older RTL snapshot, no icache/MSHR/DRAM model, and the ±15% target is not met |
| `fpga-emulation` | V4 | SKIP (not started) | — | no synthesis/FPGA/board evidence |
| `deqp-vk` | V5 | SKIP (not available) | — | no dEQP-VK binary or result; see [`17-conformance.md`](17-conformance.md) |

### 5.1 Level status

| Level | Gate status | What is actually established |
|---|---|---|
| V0 | **PASS** (partial, closure open) | Python ISA suite and libaurora pass; module TBs/formal/coverage are not in the default run |
| V1 | SKIP | litmus passes on the emulator; RTL atomics/coalescer/CP rows are SKIPs without an in-tree simulator; no RTL memory-model claim |
| V2 | SKIP | no in-tree RTL/SoC artifacts; the SoC/RTL rows need a rebuild at this revision |
| V3 | SKIP | gem5 **L0** passes 32 vectors; L1 calibration v1 and a 5-kernel held-out validation exist (2 PASS / 2 WARN / 1 FAIL on the fit snapshot; 0 PASS / 1 WARN / 4 FAIL on current sources, worst −45.7%), so the ±15% target is not met and model v1 needs a refit |
| V4 | SKIP | no FPGA/emulation work |
| V5 | SKIP | in-tree host CTest 17/17 and LLVM compiler 6/6 pass; RTL CTest and CTS are SKIPs; no LLM-on-RTL performance claim |

`V0 = PASS` here means the V0 rows that ran passed. It does **not** mean V0
closure: the missing list in the manifest (`levels.V0.missing`) is the
authority.

### 5.2 Gaps recorded by this run

- The worktree has no in-tree RTL/SoC simulator, SoC firmware, MMA build or
  `thirdparty/gem5`; the corresponding rows are SKIPs. Project artifacts
  from another checkout are rejected by default, so the main checkout's
  stale `build/` tree cannot make them evidence.
- `thirdparty/gem5` is not checked out in this worktree; `gem5.opt` is an
  external binary, recorded by SHA-256 but not built here.
- 5 Python tests are skipped (standalone MMA bench); a skip is not a pass.
- V3 calibrated timing, V4 FPGA and V5 CTS are absent.
- A development diagnostic against the shared main-checkout `build/` executed
  the stale rows: most still passed on the old binaries, but `rtl-mcu` failed
  on the current 48-stage list (the artifact gap documented in
  [`15-g0-baseline.md` §6.1](15-g0-baseline.md#61-why-the-mcu-row-failed)).
  During that diagnostic the shared checkout was rebuilt from a G6 revision,
  changing the Vulkan CTest inventory from 20 to 22 entries mid-run. The gate
  now (a) rejects foreign project artifacts unless
  `--allow-external-artifacts` is passed and (b) fails the run if any
  fingerprinted artifact changes during the run. Neither failure is an RTL
  bug; both are provenance failures.

## 6. What remains for G8

### 6.1 To make a release run possible

1. Check out the pinned submodules (`picorv32`, `gem5`).
2. Rebuild at the frozen revision: `scripts/build_sim.sh`,
   `scripts/build_soc.sh`, `scripts/build_gpu_fw.sh`,
   `cmake --build build/vulkan`, and build `gem5.opt` with
   `thirdparty/aurora-gem5/tests/build_gem5.sh`.
3. Run `scripts/run_release_gate.sh --strict --slow` and require
   `verdict: PASS`, `complete: true`, zero skips and no gaps.
4. Only then attach the manifest, CTS result and calibration/FPGA reports to
   the release checklist.

### 6.2 Remaining V2–V5 work

| Level | Remaining work before G8 exit |
|---|---|
| V0 | Module TBs in the default gate, formal properties, coverage, ALU/FPU/L1/L2/scheduler benches, random ISA differential (RTL vs emulator) |
| V1 | CU pipeline, L2 and IOMMU/TMU subsystem TBs, constrained-random, formal arbiters/MMU/ring invariants, RTL litmus (MEMBAR is a no-op today) |
| V2 | Full-system UMA/DRAM, IOMMU, contexts/preemption, fault matrix (AXI/ECC/IOMMU/hang), 24 h soak; the current SoC is 4 MiB on-chip SRAM and a bring-up rasterizer |
| V3 | L1/L2 timing model, calibration report `model vN ↔ RTL commit`, held-out benchmark error table; no performance claim is possible from L0 |
| V4 | Synthesis target, FPGA flow, bitstream, frequency/utilization/power estimate, 24 h board soak |
| V5 | Tracked dEQP-VK subset with expected-failure file, validation-layer run (errors as failures), LLM correctness/perf on the RTL path, cooperative matrix on the RTL `SimBackend` |

G8.2–G8.7 remain open. This increment only makes the current evidence
executable, count-checked, provenance-checked and honest about its gaps.
