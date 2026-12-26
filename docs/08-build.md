# Aurora GPU — Building and Running
Status: the toolchain, Chisel elaboration, Verilator build, assembler, emulator
and all 1,264 Python tests (1,235 in the non-legacy release-gate denominator,
5 skipped legacy MMA RTL rows) work in this checkout; the RTL system tests
(vecadd, atomics, coalescer, triangle/cube, CP ring, SoC/MMU) pass in Verilator.
See [`docs/06-verification.md`](06-verification.md) for the bring-up commands and
[`docs/14-verification-plan.md`](14-verification-plan.md) for what the tests do
and do not verify.

| Area | State |
|---|---|
| Toolchain under `.tools/` | Implemented |
| Chisel compile / RTL emission | Implemented |
| Verilator simulator build | Implemented |
| Assembler / emulator / 1,264 tests | Implemented |
| RTL system tests | Implemented (vecadd, atomics, coalescer, triangle/cube, CP, SoC/MMU) |
| Re-bootstrap script | `scripts/bootstrap-toolchain.sh` (rootless, network required) |
| Optional Bazel host build | Implemented (Bazel 7.4.1): `libaurora`, `aurora-prof`, Vulkan core; see [`bazel.md`](bazel.md) |

## 1. Toolchain
| Component | Version | Location inside the repo |
|---|---|---|
| JDK | OpenJDK 21.0.13.1+2 | `.tools/root/usr/lib/jvm/java-21-openjdk-amd64` |
| sbt | 1.10.7 | `.tools/sbt/bin/sbt-launch.jar` |
| Chisel | 6.7.0 (`hw/build.sbt`) | resolved from the local coursier cache |
| Scala | 2.13.15 | resolved from the local coursier cache |
| munit | 1.0.2 | test dependency, currently unused |
| Verilator | 5.032 | `.tools/root/usr/share/verilator` |
| Bazel | 7.4.1 (optional) | `.tools/bazel` via `scripts/fetch-bazel.sh` |
| Python | 3.12+ (3.14.4 here) | system Python; tools are dependency-free |
| g++ / make | 15.2.0 / 4.4.1 | system; used by Verilator |

`.tools/` is a self-contained, git-ignored cache (about 3.4 GiB in this
checkout; it grows with the sbt/coursier caches). It holds the JDK,
Verilator, sbt launcher, `home/.sbt`, `sbt-base/`, `coursier/`, and
`cache/llvm-firtool/1.62.1` for Chisel's SystemVerilog emission. No host path
outside the repository is required.

`scripts/env.sh` sets `JAVA_HOME`, `PATH`, `VERILATOR_ROOT`, `HOME`,
`XDG_*`, `COURSIER_CACHE`, `JAVA_TOOL_OPTIONS`, `SBT_OPTS`, and `PYTHONPATH`,
then creates the writable cache directories. Source it in every shell; running
it as a subprocess does not affect the caller. `scripts/bootstrap-toolchain.sh`
recreates `.tools/` rootlessly (it needs network access and `curl`, `tar`,
`dpkg-deb`); builds do not download anything if the caches are intact.

## 2. Build
From the repository root:

```sh
source scripts/env.sh

# Chisel compile and SystemVerilog emission.
# The output path is relative to hw/ because scripts/sbt.sh cd's there.
scripts/sbt.sh hw compile

# Block-level elaboration (docs/20-block-elaboration.md): the real L2, GpuMcu,
# CP, ROP and CU bodies are generated separately and the top references them as
# blackboxes. Only stale blocks are regenerated: `build_blocks.sh [l2|mcu|cp|
# rop|cu ...] [--force|--check|--list]`.
scripts/build_blocks.sh            # hw/build/rtl-blocks/{L2,GpuMcu,CP,ROP,CU}.sv
scripts/build_blocks.sh --parallel 4   # stale blocks in up to 4 JVMs
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"   # hw/build/rtl/AuroraTop.sv

# Verilator build: re-elaborates unless SKIP_RTL=1.
scripts/build_sim.sh
BLOCK_JOBS=4 scripts/build_sim.sh      # parallel block generation + Verilator
# result: build/obj_dir/aurora_sim

# Profile validation only: parses every advertised opt-in profile and its
# unsupported-combination guards, then exits 0 without acquiring the shared
# build lock, touching .tools or running sbt/Verilator.  Negative cases exit 2
# with a diagnostic on stderr before the lock.  tests/test_profile_matrix.py
# runs the complete pairwise matrix through this path.
AURORA_PROFILE_CHECK=1 scripts/build_sim.sh

SKIP_RTL=1 scripts/build_sim.sh        # reuse the six existing .sv files

# Fallback / A/B: the pre-pilot monolithic top (every block elaborated inside).
scripts/sbt.sh hw "runMain aurora.Generator build/rtl-monolithic --monolithic"
AURORA_MONOLITHIC=1 scripts/build_sim.sh
```

Per-block/per-top elaboration cost can be measured with
`scripts/firtool-time.sh` on `CHISEL_FIRTOOL_PATH` (docs/20 §4.2).

`scripts/build_blocks.sh --parallel [N]` (or `BLOCK_JOBS=N`, `auto` = one JVM
per stale block) elaborates stale blocks in separate JVMs after one sbt
classpath export; `scripts/build_sim.sh` forwards both forms. Each block writes
its own `.sv`, logs to `hw/build/rtl-blocks/.logs/`, and `build_sim.sh` still
runs the block ABI check before Verilator. On the current L2 macro the CU is
92–96 % of the block time, so the measured gain is small (block-only, 28-core
host: 141.7 s serial → 132.4 s at `--parallel 8`/5 JVMs); on the pre-macro L2 it
was 504.3 s → 351.4 s at `--parallel 2`. See docs/20 §4.4 for the table and the
cheap-block caveat.

`scripts/build_sim.sh` runs Verilator with `--cc --exe --build -O0 -j 2`
(override the job count with `JOBS`, the optimization level with
`VERILATOR_OPT`), top module `AuroraTop`, output directory
`build/obj_dir`, and several width/latch warnings disabled. Profile validation
and `--help`/usage errors run before the shared
`/tmp/opencode/aurora-build.lock` is acquired; all elaboration and Verilator
work stays serialized under that lock. Default builds keep the same output
directory and every checked-in cycle/ABI contract; opt-in profiles use their
own `rtl-*`/`rtl-blocks-*`/`obj_dir_*` directories (including
`rtl-shared-hier-tmuN` when the combined hierarchy is built with
`AURORA_TMU_SLICES`). In the default
flow it compiles `AuroraTop.sv` plus the five block files (`L2.sv`,
`GpuMcu.sv`, `CP.sv`, `ROP.sv`, `CU.sv`) and the checked-in L2 set-state
macro model `hw/rtl/l2_state_array.sv`; `AURORA_MONOLITHIC=1` compiles the
self-contained top plus the same macro model (docs/20 §4.3). `-O0` is the
default because Verilator 5.032's `-O1` pass does not converge on the
4-way-L2 model; it affects build time only. The script links `sim/main.cpp`
and the pinned
`thirdparty/picorv32/picorv32.v` core. The PicoRV32 submodule must be
initialized (`git submodule update --init thirdparty/picorv32`); the core is a
gitlink, never vendored.

### 2.1 GPU firmware (in-GPU PicoRV32)

```sh
scripts/build_gpu_fw.sh          # build/gpu-fw/{gpu_fw.elf,gpu_fw.bin,gpu_fw.lst}

# Self-checking boot/mailbox/aperture/CP-ring/context-switch test.
./build/obj_dir/aurora_sim --gpu-fw build/gpu-fw/gpu_fw.bin --mcu-test
# or, after building the simulator:
python3 tests/run_gpu_mcu_sim.py
```

The firmware is RV32I (`-march=rv32i -mabi=ilp32`), linked at 0 into the 16 KiB
MCU SRAM. The host downloads it through `MCU_RAM_ADDR`/`MCU_RAM_DATA`/
`MCU_RAM_WE` and boots with `MCU_CTL=1`. See
[docs/11-gpu-mcu.md](11-gpu-mcu.md) for the ABI and bring-up status.

## 3. Assemble, emulate, simulate
```sh
# Python unit tests (1,264 tests; 1,235 non-legacy release-gate denominator)
mkdir -p build
PYTHONPATH=sw python3 -m unittest discover -s tests

# Assemble vecadd: hex for $readmemh, bin for the emulator, img for both,
# listing for debugging.
PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/vecadd.s \
    -o build/vecadd.hex --bin build/vecadd.bin --image build/vecadd.img \
    --listing build/vecadd.lst

# Run in the reference emulator and dump C[0..7] at 0x2000.
PYTHONPATH=sw python3 -m aurora_asm.emu build/vecadd.bin \
    --grid 1,1,1 --block 32,1,1 --load build/vecadd.img --dump 0x2000:0x20

# Build the hand-assembled smoke image and run it in Verilator.
python3 tests/make_smoke.py build/smoke.img
./build/obj_dir/aurora_sim --image build/smoke.img --grid 1 --block 32 \
    --dump build/smoke.out --dump-addr 0x1200 --dump-size 128

# Run vecadd in Verilator and dump the result area.
./build/obj_dir/aurora_sim --image build/vecadd.img --grid 1 --block 32 \
    --dump build/vecadd.out --dump-addr 0x2000 --dump-size 128
```

The emulator prints `ok: ...` plus a hex/ASCII dump; `--out` writes the full
256 MiB memory. The Verilator TB prints cycle count, `STATUS`, `IRQ_STATUS`,
and `FENCE_ACK`, returns 0 only when `STATUS.done` is set, and writes a PPM
with `--dump-fb file.ppm --fb-base ... --fb-width ... --fb-height ...`.

## 4. Vulkan compute on the RTL
The ICD can run its compute dispatches on the simulator built above:

```sh
sw/vulkan/scripts/fetch-vulkan.sh                  # Vulkan headers + glslang
cmake -S sw/vulkan -B build/vulkan -DAURORA_SIM=$PWD/build/obj_dir/aurora_sim
cmake --build build/vulkan -j"$(nproc)"
ctest --test-dir build/vulkan --output-on-failure  # 342 configured entries;
                                                   # 198 SKIP_RETURN_CODE rows

AURORA_VK_BACKEND=sim AURORA_SIM=$PWD/build/obj_dir/aurora_sim \
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv
```

`aurora-sim: kernel 'main': … cycles=N` reports the RTL cycle count.  The
memory mapping, RTL limits and performance figures are in
[`vulkan-rtl-backend.md`](vulkan-rtl-backend.md).

## 5. gem5 full-system build and architecture gate

gem5 is a **git submodule** at `thirdparty/gem5/`, pinned to `v26.0.0.0` /
commit `fed0e07e930fecf1e73dce94dd44e69a5bf70c46` (see `.gitmodules` and
`thirdparty/aurora-gem5/GEM5_VERSION`).  Aurora's GPU model is an **EXTRAS
overlay** in `thirdparty/aurora-gem5/`; no upstream gem5 file is modified.
Build prerequisites are a C++20 compiler, `scons`, Python >= 3.10 with
development headers, `m4` and zlib.

```sh
git submodule update --init --depth 1 thirdparty/gem5
cd thirdparty/gem5
scons build/RISCV/gem5.opt -j"$(nproc)" \
    EXTRAS="$PWD/../aurora-gem5/src" PYTHON_CONFIG=python3-config
# or from the repository root:
thirdparty/aurora-gem5/tests/build_gem5.sh
```

Then run the smoke test and the mandatory ISA/architecture gate:

```sh
thirdparty/aurora-gem5/tests/run_gem5.sh
thirdparty/aurora-gem5/tests/run_arch_gate.sh
```

The scripts use `.tools/riscv` for the bare-metal firmware toolchain and skip
cleanly when gem5 or the toolchain is absent (`--strict` turns a skip into a
failure).  gem5 build products stay in `thirdparty/gem5/build/` and test
output in `build/gem5/`; both are git-ignored.  See
[`10-gem5.md`](10-gem5.md) and
[`../thirdparty/aurora-gem5/README.md`](../thirdparty/aurora-gem5/README.md).

## 6. Clean and troubleshoot
```sh
rm -rf build hw/build hw/target hw/project/target
source scripts/env.sh
scripts/sbt.sh hw compile
```

- `JAVA_HOME` must be the bundled JDK; the sbt wrapper passes `-Duser.home` and
  `-Dsbt.*` flags so caches stay inside `.tools/`.
- If `hw/build/rtl/AuroraTop.sv` is missing, the generator command was run from
  the wrong directory; it always writes under `hw/build/rtl`.
- If Verilator cannot find headers, `VERILATOR_ROOT` was not sourced.
- `scripts/env.sh` prepends `.tools/root/usr/bin`; do not mix system sbt or
  Verilator versions with the bundled ones.
- The Verilator TB's `--trace` flag is currently ignored; no waveform is
  produced (see [`docs/06-verification.md`](06-verification.md)).

## 6. Optional Bazel build (host software)

Bazel is an **additive** path for the C/C++ host software and Python tools.
It does not replace the sbt/Chisel, Verilator, CMake or gem5 builds above.
See [`bazel.md`](bazel.md) for the target graph, migration phases and
hermeticity caveats.

```sh
# One-time: Bazelisk (or the pinned Bazel) into the git-ignored .tools/bazel.
scripts/fetch-bazel.sh
export PATH="$PWD/.tools/bazel:$PATH"          # wrapper pins the output root

# C driver: library, CLI and its tests (the simulator test skips without one).
bazel build //sw/libaurora/...
bazel test  //sw/libaurora/...

# Python performance tool plus two slices of the Python suite.
bazel build //tools/perf:aurora-prof
bazel test  //tests:test_perf //tests:test_asm_sim

# Vulkan C++ core (Vulkan headers are discovered from .tools/vulkan, /usr/include
# or $AURORA_VULKAN_INCLUDE; the SPIR-V tests need an external glslang).
bazel build //sw/vulkan:icd //sw/vulkan:vulkan_aurora
bazel test  //sw/vulkan/... \
  --test_env=AURORA_GLSLANG="$PWD/.tools/glslang/bin/glslangValidator"

# gem5 stays a SCons build; these wrappers are manual/local and are not hermetic.
bazel run //thirdparty/gem5-bazel:build
bazel run //thirdparty/gem5-bazel:smoke
```

`bazel build //...` builds the 26 non-`manual` targets. The full Python suite,
the Vulkan loader/demo CTest matrix and the RTL/Verilator flow keep their
existing commands (`make test`, `make vulkan`, `scripts/build_sim.sh`). Bazel
state lives under `.tools/bazel/`; `bazel-*` output symlinks are git-ignored.

Requirements and limits:

* Bazel 7.4.1 is pinned by `.bazelversion`. Bazel 8 needs `rules_cc`/
  `rules_python` module dependencies and is not tested here.
* GitHub release downloads were flaky in this environment;
  `thirdparty/bazel_downloader.cfg` rewrites them to `mirror.bazel.build`
  (integrity hashes are still verified).
* Vulkan headers are host-discovered, `glslangValidator` is external, the
  Vulkan loader/demos stay on CMake, and gem5 is never built by Bazel.

## Build cache (sccache, Verilator, worktrees)

When `sccache` is installed, the Vulkan CMake build enables it automatically
through `scripts/sccache-wrapper.sh` (cache under `.tools/sccache`):

```sh
cmake -S sw/vulkan -B build/vulkan
cmake --build build/vulkan -j
```

Set `AURORA_NO_SCCACHE=1` or an explicit `CMAKE_*_COMPILER_LAUNCHER` to opt
out. The wrapper canonicalizes absolute source/include/build paths under the
worktree to the stable `.aurora-root/...` spelling (backed by ignored
`.aurora-root` symlinks in the worktree and build directories), so a content
identical compile in another git worktree or build directory shares the same
sccache entry instead of missing on path differences. The default Vulkan CMake
build type is `Release`, matching the release-gate builds and keeping cache
keys consistent. A clean rebuild with a warm cache takes seconds
(`sccache --show-stats`).

The Verilator C++ flow uses the same wrapper through `OBJCACHE` in
`scripts/build_sim.sh`. GCC PCH output itself is non-cacheable in sccache, but
the generated C++ objects are cached: the wrapper exposes the textual
`*.pch.h.fast` / `*.pch.h.slow` names for sccache's preprocessor scan and adds
all generated `*.h` files to `SCCACHE_EXTRAFILES`, so any generated header
change invalidates cached objects rather than reusing a stale PCH-dependent
object. Identical RTL builds in separate worktrees therefore hit the shared
object cache after the first build. Reuse the shared toolchain with a worktree
symlink (`ln -s /path/to/main/.tools .tools`). `sbt` keeps its dependency
resolution caches in `.tools` (Ivy/Coursier/SBT boot), while Zinc incremental
class analysis remains per-worktree because it is path- and branch-specific.
