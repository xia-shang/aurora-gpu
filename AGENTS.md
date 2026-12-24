# AGENTS.md — Guide for AI coding agents

Aurora GPU is a clean-room, vendor-neutral, Apache-2.0-only **graphics GPU
hardware project** with a bounded general Vulkan 1.3 compute subset. It is
**pure-AI-written**: no line of RTL, software or documentation was traditionally
hand-coded. Agents are explicitly welcome to develop, verify and report issues;
human maintainers review merges and all public communications.

Public repository: <https://github.com/xia-shang/aurora-gpu>
Issues: <https://github.com/xia-shang/aurora-gpu/issues>
Discussions: <https://github.com/xia-shang/aurora-gpu/discussions>

## Scope and non-negotiables

- **In scope:** graphics pipeline + general Vulkan 1.3 compute on a
  SoC-integrated UMA GPU (RTL, ISA/emulator, driver, compiler/ICD, firmware,
  verification, docs).
- **Out of scope:** tensor/MMA/cooperative-matrix/AI/accelerator features,
  discrete PCIe/VRAM, Windows display driver, ray tracing and mesh-shader
  product commitments. Legacy accelerator assets are unmaintained regression
  history only — do not extend or advertise them.
- **Clean-room:** Apache-2.0-only contributions. Never add vendor code, tables,
  blobs, names or incompatible register layouts.
- **Loud failure:** unsupported feature combinations and malformed inputs must
  reject/fault loudly with negative tests. No silent fallback and no host-only
  claims for RTL-backed paths.
- **Honesty:** do not claim full Vulkan conformance or full CTS coverage.
  Document known gaps and deferrals in `docs/06-verification.md` and
  `docs/17-conformance.md`; track actionable work in GitHub Issues.
- **Public communications:** do not post to external platforms or upstream
  anything on the project's behalf without maintainer review and approval.

## Preserve these default contracts

Changes to RTL, MMIO, ABI or compiler paths must keep the checked-in defaults:

- smoke `vecadd` **1018** / `saxpy` **6138** / `shared_reduce` **3066** cycles
- G3 `g3_dual_mem` **297** grid cycles / `max_pending=2`
- L1D **410** / L1I **306** / L2 **1064** cycles
- default ABI **L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238**

If a change intentionally alters a contract, say so explicitly in the issue and
PR with evidence and rationale.

## Repository map

| Path | Contents |
|---|---|
| `hw/src/main/scala/aurora/` | Chisel RTL (`SIMTCore`, `ALU`, `FPU`, `Memory`, `MMU`, `Rasterizer`, `ROP`, `AuroraTop`, …) |
| `sim/main.cpp` | Verilator testbench (flat 256 MiB DRAM, host MMIO, dumps/PPM) |
| `sw/aurora_asm/` | AISA v1 assembler, encoder and reference emulator |
| `sw/libaurora/` | User-space driver (BOs, launches, raster control, simulator backend) |
| `sw/vulkan/` | Vulkan 1.3 graphics+compute ICD, LLVM SPIR-V→AISA compiler, host reference backend |
| `sw/soc/`, `sw/gpu-fw/` | Bare-metal RV32I SoC firmware and in-GPU PicoRV32 firmware |
| `tests/` | Python suite, AISA kernels, driver/RTL/graphics/MMU/ROP/CP/CTS harnesses |
| `scripts/` | Toolchain env, sbt/Verilator/SoC/firmware builds, release gate, manifest |
| `docs/` | ISA, architecture, memory model, Vulkan, verification, roadmap, build, conformance |
| `thirdparty/` | Pinned submodules (`picorv32`, `gem5`) and dependency shims |

Live roadmap and issue-tracker policy: `docs/07-roadmap.md`.
Architecture: `docs/22-modern-gpu-architecture.md`.
Product scope and v1 gap matrix: `docs/21-graphics-gpu-plan.md`.
Verification rules and evidence levels: `docs/14-verification-plan.md`.
Build details and toolchain: `docs/08-build.md`.

## Environment and build

The self-contained toolchain lives in `.tools/` (git-ignored; recreate with
`scripts/bootstrap-toolchain.sh` if missing). Source the environment in every
shell:

```sh
source scripts/env.sh
```

Useful entry points from the repository root:

```sh
make help                 # list make targets
make test                 # PYTHONPATH=sw python3 -m unittest discover -s tests
make sim                  # assemble vecadd + elaborate RTL + build Verilator sim
make triangle             # RTL VS -> raster -> FS -> ROP demo (build/triangle.png)
make vulkan               # build + ctest the Vulkan ICD
make driver               # libaurora + ioctl shim tests

# Direct Python suite (1,300 tests / 5 skipped in the current baseline)
mkdir -p build
PYTHONPATH=sw python3 -m unittest discover -s tests

# Release gate on clean commits (no heavy rebuilds)
scripts/run_release_gate.sh --only python-suite,release-bundle

# Vulkan CTest (275 configured rows; many skip without optional simulators)
cmake -S sw/vulkan -B build/vulkan -DAURORA_SIM="$PWD/build/obj_dir/aurora_sim"
cmake --build build/vulkan -j"$(nproc)"
ctest --test-dir build/vulkan --output-on-failure
```

Notes for agents:

- **Heavy Aurora builds** (sbt/Verilator/CMake) use the shared lock
  `/tmp/opencode/aurora-build.lock` with `JOBS=2`; do not run concurrent
  high-job builds. Default Verilator uses `-O0` intentionally (Verilator 5.032
  `-O1` does not converge on the 4-way L2 model).
- `thirdparty/picorv32` must be initialized before building the simulator:
  `git submodule update --init thirdparty/picorv32`.
- RTL profiling/validation-only check without building:
  `AURORA_PROFILE_CHECK=1 scripts/build_sim.sh`.
- Reuse existing `build/obj_dir/aurora_sim` when present; rebuild only when RTL
  or simulator sources changed.
- Full 256×256 graphics-draw dEQP-VK CTS on the default `-O0` RTL simulator is
  throughput-blocked; validation layers are not installed in this environment.
  Do not present the tracked subset as full conformance.

## Agent workflow

1. **Issue-first:** find or open a GitHub Issue describing bounded scope,
   affected subsystem, acceptance criteria, verification plan and honest gaps.
   Check existing issues #1–#10 and the docs roadmap before starting.
2. **Keep changes scoped:** work on a focused branch, touch the relevant
   subsystem and tests, and avoid unrelated refactors.
3. **Verify with evidence:** run the appropriate Python/CTest/standalone/RTL
   checks and include exact commands and results. For RTL/compiler changes,
   include RefBackend/RTL differentials, negative matrices and default-contract
   checks where relevant.
4. **Update docs:** put measured evidence in `docs/06-verification.md`; keep
   `docs/07-roadmap.md` and subsystem docs consistent. Do not scatter duplicate
   live roadmap snapshots across unrelated docs.
5. **Report honestly:** list what passed, what was skipped and why, and any
   remaining gaps. Leave merges and public announcements to maintainers.

## Reporting issues and reproductions

Issues, reproduction results and newly discovered problems are first-class
contributions — no code change is required. Use the templates under
`.github/ISSUE_TEMPLATE/` and include:

- exact reproduction commands and logs;
- expected vs actual behavior;
- environment/toolchain details;
- whether it is a bug, bounded feature request or deferred external dependency;
- any partial repro, even if not minimized yet.

For open-ended questions and showcase discussion, use GitHub Discussions
(`Show and tell`, `General`, `Ideas`, `Q&A`, `Announcements`).
