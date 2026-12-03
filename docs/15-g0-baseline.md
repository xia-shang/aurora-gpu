# 15 — G0 baseline gate matrix and manifest

Status: **G0 baseline gate complete on revision `73bf4e2`** (strict run, 14/14
steps PASS, `complete=true`). This document describes the
G0.2 harness (`scripts/run_g0_gate.sh`), the manifest it writes, and the
difference between a *partial* no-rebuild run and a *complete* run on a frozen
revision. It does not add a performance, conformance or total-system claim.
The normative phase plan stays in [roadmap §4](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan)
and the level definitions in [verification plan](14-verification-plan.md).

## 1. What the gate does

`scripts/run_g0_gate.sh` is the command-level form of the G0.2 evidence table.
On every run it:

1. records the revision (`git rev-parse HEAD`, branch, dirty files, submodule
   SHAs), the host (kernel, distro, CPU, RAM), the pinned tool versions
   (Java, sbt, Chisel, Verilator, Bazel, CMake, GCC, RISC-V GCC, the gem5
   submodule SHA) and the RTL/sim configuration (CUs, warps, MMA, MMU);
2. fingerprints the expected build artifacts (path, mtime, size, SHA-256,
   symlink target) and marks an artifact **stale** when it is older than the
   last commit that touched the sources it is built from;
3. runs the matrix below, serially, each step with its own timeout and a log
   under `build/g0/<UTC timestamp>/logs/`;
4. writes `build/g0/<UTC timestamp>/manifest.json` with per-step
   PASS/FAIL/SKIP, durations, counts, artifacts and reasons, plus a top-level
   `verdict` and `complete` flag;
5. exits `0` only when `verdict` is `PASS`.

The script never runs a heavy build unless `--build` is passed. The one small
exception is the GPU firmware used by the MCU test: it is rebuilt with the RISC-V
toolchain (about 1 s, a 2.5 KiB image) so the MCU test always exercises the
firmware source at the checked-out revision. This is recorded in the step log.

## 2. Running it

### 2.1 Prerequisites

- the pinned toolchain under `.tools/` (`scripts/bootstrap-toolchain.sh`), or
  the same tools on `PATH`;
- the pinned submodules (`git submodule update --init --recursive`); the
  Python suite fails its PicoRV32 presence tests without `thirdparty/picorv32`;
- artifacts produced by a normal checkout, at minimum
  `build/obj_dir/aurora_sim`; optionally `build/vulkan/`,
  `build/soc_obj/aurora_soc_sim`, `build/soc/*.bin`, `build/gpu-fw/` and
  `thirdparty/gem5/build/RISCV/gem5.opt`.

### 2.2 Modes

| Flag | Effect |
|---|---|
| *(none)* | Use existing artifacts. A missing expected artifact or tool is a **FAIL**. |
| `--allow-missing-heavy` | A missing expected artifact/tool is a **SKIP** with its path as the reason. |
| `--skip-slow` | Skip the two RTL graphics demos (`rtl-triangle`, `rtl-cube`); each takes about 13–15 min on the current model. |
| `--strict` | Any step-level SKIP is a **FAIL**. Also forces the slow demos on. Use this for a release/frozen-SHA run. |
| `--build` | First rebuild, serially, the GPU firmware, RTL simulator, SoC simulator and Vulkan ICD, then run the matrix. `JOBS=2`, `AURORA_VMEM_KB=28000000` (28 GB virtual-memory cap for the Verilator build). Does **not** build gem5 or the module-level TBs. |
| `--build-dir DIR` | Use artifacts from another directory (for example a main checkout). Paths must still be reachable; the recorded manifest keeps the resolved location. |
| `--only a,b` | Run only the named steps (build steps still need `--build`). Useful when re-checking one row. |
| `--out-dir DIR` | Write the run elsewhere than `build/g0/<timestamp>/`. |

### 2.3 Typical runs

```bash
# Partial run on existing artifacts (the mode used for the status in §6).
scripts/run_g0_gate.sh --allow-missing-heavy --skip-slow

# Full frozen-SHA run: serial rebuild first, then a strict matrix.
JOBS=2 scripts/run_g0_gate.sh --build --strict

# Just the slow RTL graphics rows on an existing simulator.
scripts/run_g0_gate.sh --allow-missing-heavy --only rtl-triangle,rtl-cube
```

`--build` does not fetch or build gem5. The L0 architecture gate needs a built
`thirdparty/gem5/build/RISCV/gem5.opt`; build it separately with
`thirdparty/aurora-gem5/tests/build_gem5.sh` (see [gem5 §10](10-gem5.md)),
then rerun the gate.

## 3. The matrix

| Step | Command | Needs | Timeout | PASS means |
|---|---|---|---|---|
| `python-suite` | `PYTHONPATH=sw python3 -m unittest discover -s tests` | — | 900 s | `OK`; `Ran N tests`, skips recorded |
| `vulkan-ctest` | `ctest --test-dir build/vulkan --output-on-failure` | `build/vulkan/CTestTestfile.cmake`, `ctest` | 1800 s | all CTest entries pass |
| `libaurora-unit` | `make -C sw/libaurora test-unit` | `make`, `gcc` | 300 s | 212 mock checks |
| `libaurora-integration` | `make -C sw/libaurora test-integration SIM=…` | `aurora_sim` | 900 s | 109 checks (a missing raster path is an in-test SKIP) |
| `rtl-vecadd` | assemble `tests/programs/vecadd.s`, run `aurora_sim`, check `C[0..31]=0..31` | `aurora_sim` | 600 s | 32/32 words |
| `rtl-atomics` | `python3 tests/run_atomics_sim.py` | `aurora_sim` | 900 s | 1344/1344 words match the emulator |
| `rtl-coalesce` | `python3 tests/run_coalesce_sim.py` | `aurora_sim` | 1200 s | 7 kernels, coalesced vs serialised byte-identical |
| `rtl-mcu` | `python3 tests/run_gpu_mcu_sim.py` (rebuilds `build/gpu-fw`) | `aurora_sim`, RISC-V GCC or an existing `gpu_fw.bin` | 900 s | every named MCU stage prints `PASS` |
| `rtl-triangle` | `python3 tests/graphics/run_triangle.py --max-cycles 500000` | `aurora_sim` | 2400 s | all pixels/depth words match the models |
| `rtl-cube` | `python3 tests/graphics/run_cube.py --max-cycles 500000` | `aurora_sim` | 2400 s | all pixels match the models |
| `soc-default` | `aurora_soc_sim --firmware …/soc_firmware.bin` | `soc_sim`, firmware | 900 s | `soc_tb: PASS`, C/A/B checks |
| `soc-ring` | `aurora_soc_sim --ring --firmware …/soc_ring.bin` | `soc_sim`, ring firmware | 900 s | `soc_tb: PASS` |
| `soc-mmu` | `aurora_soc_sim --mmu --firmware …/soc_mmu.bin` | `soc_sim`, MMU firmware | 900 s | `soc_tb: PASS` incl. page tables |
| `gem5-arch-gate` | `thirdparty/aurora-gem5/tests/run_arch_gate.sh` | `gem5.opt`, RISC-V GCC | 2400 s | `GATE PASS all` |

The RTL graphics demos are the slow rows: the current Verilator model runs at
roughly 400–800 cycles/s, so the triangle pair takes ~13 min and the cube
~14 min. They are not skipped silently: a `--skip-slow` run records a SKIP with
that reason.

Module-level Verilator TBs (`tests/atomics/run_smem.py`, `tests/mmu/run_mmu.py`,
`tests/rop/run_rop.py`, `tests/cp/run.sh`) are **not yet in this driver**; they
rebuild their own RTL and are tracked as a G0.2 gap in §8.

## 4. What is in the manifest

`manifest.json` is JSON with schema `aurora-g0-manifest/1`:

| Field | Content |
|---|---|
| `schema`, `tool`, `driver` | manifest version and the commands that produced it |
| `started_utc`, `finished_utc`, `duration_s` | run timing |
| `verdict` | `PASS` iff no step has status `FAIL` |
| `complete` | `true` only for `PASS` with no SKIPs and no stale artifact used by a step |
| `mode` | `build`, `allow_missing_heavy`, `strict`, `skip_slow`, `build_dir`, `only` |
| `revision` | `sha`, `branch`, `dirty`, `dirty_files`, `describe`, `head_commit_utc`, submodule states/SHAs |
| `host` | kernel, distro, CPU model, `nproc`, RAM |
| `tools` | version/path/output per tool; `declared` when a tool is unavailable but the pin is in `hw/build.sbt`, `hw/project/build.properties` or `.bazelversion` |
| `config` | `numCU`, `warpsPerCU`, `useMMA`, `useMmu` parsed from `Generator.scala` and `SoCGen.scala` |
| `artifacts` | per artifact: `exists`, `path`, `mtime_utc`, `size_bytes`, `sha256`, `symlink`/`resolved`, `stale`, `stale_against` |
| `steps` | per step: `status`, `command`, `timeout_s`, `started/finished`, `duration_s`, `exit_code`, `log`, parsed `counts`, `reason`, `notes`, copied `artifacts` |
| `summary` | `pass`, `fail`, `skip`, `total` |
| `gaps` | human-readable reason list: failures, skips, stale artifacts, dirty tree, missing submodules |

Example (values from §6):

```json
{
  "schema": "aurora-g0-manifest/1",
  "verdict": "FAIL",
  "complete": false,
  "summary": { "pass": 10, "fail": 1, "skip": 3, "total": 14 },
  "steps": [
    { "id": "python-suite", "status": "PASS", "duration_s": 4.08,
      "counts": { "tests": 227, "skipped": 5 },
      "log": "logs/01-python-suite.log" },
    { "id": "rtl-mcu", "status": "FAIL", "duration_s": 17.09,
      "reason": "exit code 1", "log": "logs/08-rtl-mcu.log" }
  ]
}
```

A **stale** artifact does not fail a step by itself: the row is still run and
its result is recorded, but `complete` is `false` and the gap names the
artifact, its mtime and the commit it predates. That is deliberate — a
prebuilt simulator can still catch regressions, but it is not evidence for the
frozen SHA unless it was built from it.

## 5. G0 partial vs G0 complete

| | G0 partial (no rebuild) | G0 complete |
|---|---|---|
| Artifacts | reuse an existing `build/` tree (possibly another checkout) | rebuilt at the frozen SHA by `--build` |
| GPU firmware | rebuilt (cheap) so the MCU test uses current firmware | rebuilt |
| Slow graphics rows | may be `--skip-slow` | always run |
| gem5 L0 | maybe `SKIP` (no `gem5.opt`) | `gem5.opt` built and the gate run |
| Unit-level Verilator TBs | not run | still a gap in this driver (§8) |
| Manifest | individual rows can PASS; `complete` is `false` when an artifact is stale or a row is skipped | no SKIP, no stale artifact used, `complete: true` |
| What it proves | the bring-up matrix still works on this host and these artifacts; useful regression signal | the G0.2 evidence table on the frozen revision |

The distinction matters: the run in §6 has 10 PASS rows but is **not** a frozen
baseline. The prebuilt artifacts in this workspace predate the checked-out
revision, and one row (MCU) fails for exactly that reason.

## 6. Current status (2026-12-03, `f62ed28`)

Reproduced in the `feature/g0gate` worktree with:

```bash
scripts/run_g0_gate.sh --allow-missing-heavy --skip-slow
```

Manifest: `build/g0/20261203T130340Z/manifest.json` (gitignored; verdict
**FAIL**, `complete: false`; 10 PASS, 1 FAIL, 3 SKIP). Environment: Ubuntu 26.04.1, Intel
i7-14700F, 28 threads, 30.59 GiB RAM, Linux 7.0.0-44; JDK 21.0.13.1, sbt
1.10.7, Chisel 6.7.0, Verilator 5.032, Bazel 7.4.1, CMake 4.4.4, GCC 15.2.0,
RISC-V GCC 14.2.0, gem5 submodule `fed0e07` (not built). Config: GPU sim
`numCU=1, warpsPerCU=2, useMMA=false`; SoC `numCU=1, warpsPerCU=2,
useMMA=false, useMmu=true`.

| Row | Result | Evidence |
|---|---|---|
| `python-suite` | **PASS** | 227 tests, 5 skipped, `OK` |
| `vulkan-ctest` | **PASS** | 19/19 CTest entries passed (on prebuilt CTest binaries) |
| `libaurora-unit` | **PASS** | 212 mock checks |
| `libaurora-integration` | **PASS** | 109 checks; the in-test raster subtest SKIPs by design |
| `rtl-vecadd` | **PASS** | 32/32 words, 1,020 cycles |
| `rtl-atomics` | **PASS** | 1,344/1,344 words vs emulator, 3,068 cycles |
| `rtl-coalesce` | **PASS** | 7 kernels, byte-identical coalesced/serialised, 64→4 L1 requests on the contiguous kernel |
| `rtl-mcu` | **FAIL** | prebuilt `aurora_sim` lacks the `mcu-dispatch-*`/`mcu-irq-*` stages; see §6.1 |
| `rtl-triangle` | SKIP (manifest); **PASS** in a separate run | 5,832 fragments; depth 5,832/6,382 passed; all 16,384 pixels and depth words match; 244,733 + 308,221 cycles; 12 min 51 s |
| `rtl-cube` | SKIP (manifest); **PASS** in a separate run | 13,300 fragments; face/corner pixel checks pass; 570,365 cycles; 14 min 17 s |
| `soc-default` | **PASS** | `soc_tb: PASS`, 9,794 cycles |
| `soc-ring` | **PASS** | `soc_tb: PASS`, 11,059 cycles |
| `soc-mmu` | **PASS** | `soc_tb: PASS` incl. page tables/fault, 70,829 cycles |
| `gem5-arch-gate` | **SKIP** | `thirdparty/gem5/build/RISCV/gem5.opt` is not built; the submodule is not checked out in this worktree |

The two graphics rows were run directly with the same simulator and
`--max-cycles 500000`; the gate itself was invoked with `--skip-slow` to keep
the partial run short. Their logs are `build/triangle_gate.log` and
`build/cube_gate.log` (ignored by git, like the rest of `build/`).

### 6.1 Why the MCU row failed

The MCU firmware was rebuilt from the current source (2,476 bytes), but the
reused simulator is older:

- `build/obj_dir/aurora_sim` mtime `2026-12-03 13:07` local;
- last commit touching `hw/`, `sim/` and `thirdparty/picorv32` is `f62ed28`
  at `2026-12-03 20:19` local;
- `sim/main.cpp` requires the `mcu-dispatch-*` and `mcu-irq-*` stages added in
  `80a54bd`/`087f104`, and the binary does not contain their strings.

So the failure is an **artifact gap, not an RTL regression**: the old binary
prints 26 stages and the current test list expects 35. Rebuild with
`scripts/run_g0_gate.sh --build` (or `scripts/build_sim.sh`) and rerun.

### 6.2 Stale artifacts in this run

All reused artifacts predate the checked-out revision in this workspace:

| Artifact | mtime (UTC) | Predates commit (UTC) |
|---|---|---|
| `build/obj_dir/aurora_sim` | 2026-12-03 05:07 | `f62ed28` 2026-12-03 12:19 |
| `build/soc_obj/aurora_soc_sim` | 2026-12-02 02:15 | `f62ed28` 2026-12-03 12:19 |
| `build/soc/*.bin` | 2026-12-02 02:12 | `b64cd42` 2026-12-02 16:39 |
| `build/vulkan/CTestTestfile.cmake` | 2026-12-02 16:50 | `3292e8` 2026-12-03 12:07 |
| `build/gpu-fw/gpu_fw.bin` | rebuilt at run time | fresh |

Only `gpu_fw.bin` is fresh. This is why the manifest says `complete: false`
even for the rows that passed: they are smoke evidence on prebuilt binaries,
not the frozen-SHA evidence table that G0.2 asks for.

## 7. Reproducing a complete G0.2 run

On a clean checkout of the frozen revision:

```bash
git checkout <frozen-sha>
git submodule update --init --recursive

# 1) Serial rebuild at the frozen SHA (firmware, RTL sim, SoC sim, Vulkan ICD).
JOBS=2 scripts/run_g0_gate.sh --build --strict

# 2) gem5 L0 needs its own heavy build; then rerun the matrix strictly.
thirdparty/aurora-gem5/tests/build_gem5.sh
scripts/run_g0_gate.sh --strict
```

A complete run must show `verdict: PASS`, `complete: true`, `summary.skip: 0`,
no `gaps`, and `revision.dirty: false`. Commit the manifest (or its hash and the
`build/g0/<timestamp>` path) with the release evidence, not just the log.

## 8. Known gaps

- Module-level Verilator TBs (SharedMem, MMU, ROP, CP) are not in the driver
  yet. Their Python models are in the Python suite; the RTL unit TBs still
  have to be added, likely as `--build`-gated steps.
- gem5 L0 is not built by `--build`; it is a separate heavy build.
- The gate records artifacts, not performance counters. G0.3 (counter
  baseline) remains open; the manifest is not a performance claim.
- `rtl-triangle`/`rtl-cube` are slow because the current Verilator model runs
  at ~400–800 cycles/s. Optimising that build (for example `OPT_FAST`) is a
  separate task with its own validation risk.

## 6. Completed run (73bf4e2)

`scripts/run_g0_gate.sh --strict` on a clean tree at `73bf4e2`:

- 14/14 steps PASS, 0 FAIL, 0 SKIP, verdict **PASS (complete=true)**;
- manifest: `build/g0/20261203T160702Z/manifest.json`;
- includes Python 227, CTest 19, libaurora 212/109, RTL vecadd/atomics/coalesce/MCU,
  RTL triangle (5,832 fragments), RTL cube (13,300 fragments), SoC default/ring/MMU,
  gem5 arch gate.

This closes **G0.2** for the frozen bring-up baseline. G0's measurement/manifest
artifact is the reference for later G-phase comparisons; it does not imply any
other G phase is complete.
