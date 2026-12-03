# G0 baseline gate matrix

Status: **partial G0.2 implemented**; run on the current SHA with the local
artifacts. This is the frozen evidence set for the bring-up baseline, not a
claim that G0 is complete (a clean full build on the manifest SHA is still
required).

## Command

```sh
scripts/run_g0_gate.sh            # available artifacts, SKIP missing ones
scripts/run_g0_gate.sh --strict   # SKIP is a failure
```

Outputs:

- `build/g0/<timestamp>/manifest.json` — schema `aurora.g0.manifest.v1`,
  git SHA/dirty state, per-step status/duration/log, PASS/FAIL/SKIP counts;
- `build/g0/<timestamp>/logs/<step>.log`.

The script never performs a heavy build. Build the simulator, SoC and gem5
first (`docs/08`), then run it. A step whose binary/image is missing is recorded
as SKIP with the missing path; use `--strict` for a release gate.

## Current matrix (local run)

| Step | Evidence |
|---|---|
| Python suite | 227 tests OK (5 skipped) |
| Vulkan CTest | 19/19 |
| MCU | 35-stage `GPU MCU TEST PASS` |
| MMA/wide | `smem_wide` + four fault-code tests PASS; GEMM SKIP (default MMA-free) |
| Coalescer | 7/7 kernels |
| Atomics | 1344 words |
| SoC | default/ring/MMU vecadd PASS |
| gem5 | smoke + 9-vector arch gate (when gem5.opt is built) |

The manifest marks the run PASS only when no step failed; `--strict` also
rejects SKIPs. Current run is **partial**: the MMA-enabled full top and a fresh
gem5 build are not part of it.
