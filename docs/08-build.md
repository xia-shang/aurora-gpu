# Aurora GPU — Building and Running
Status: the toolchain, Chisel elaboration, Verilator build, assembler, emulator,
and 57 Python tests all work in this checkout. RTL system-test completion is
still under debug (see [`docs/06-verification.md`](06-verification.md)).

| Area | State |
|---|---|
| Toolchain under `.tools/` | Implemented |
| Chisel compile / RTL emission | Implemented |
| Verilator simulator build | Implemented |
| Assembler / emulator / 57 tests | Implemented |
| RTL system-test completion | In progress |
| Re-bootstrap script | Missing (referenced by `env.sh`) |

## 1. Toolchain
| Component | Version | Location inside the repo |
|---|---|---|
| JDK | OpenJDK 21.0.13.1+2 | `.tools/root/usr/lib/jvm/java-21-openjdk-amd64` |
| sbt | 1.10.7 | `.tools/sbt/bin/sbt-launch.jar` |
| Chisel | 6.7.0 (`hw/build.sbt`) | resolved from the local coursier cache |
| Scala | 2.13.15 | resolved from the local coursier cache |
| munit | 1.0.2 | test dependency, currently unused |
| Verilator | 5.032 | `.tools/root/usr/share/verilator` |
| Python | 3.12+ (3.14.4 here) | system Python; tools are dependency-free |
| g++ / make | 15.2.0 / 4.4.1 | system; used by Verilator |

`.tools/` is a self-contained, git-ignored cache (2.9 GiB). It holds the JDK,
Verilator, sbt launcher, `home/.sbt`, `sbt-base/`, `coursier/`, and
`cache/llvm-firtool/1.62.1` for Chisel's SystemVerilog emission. No host path
outside the repository is required.

`scripts/env.sh` sets `JAVA_HOME`, `PATH`, `VERILATOR_ROOT`, `HOME`,
`XDG_*`, `COURSIER_CACHE`, `JAVA_TOOL_OPTIONS`, `SBT_OPTS`, and `PYTHONPATH`,
then creates the writable cache directories. Source it in every shell; running
it as a subprocess does not affect the caller. The `scripts/bootstrap-toolchain.sh`
mentioned in that script is **not present** in this revision; the tree is
pre-populated, and builds do not download anything if the caches are intact.

## 2. Build
From the repository root:

```sh
source scripts/env.sh

# Chisel compile and SystemVerilog emission.
# The output path is relative to hw/ because scripts/sbt.sh cd's there:
#   hw/build/rtl/AuroraTop.sv
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"

# Verilator build: re-elaborates unless SKIP_RTL=1.
scripts/build_sim.sh
# result: build/obj_dir/aurora_sim

SKIP_RTL=1 scripts/build_sim.sh        # reuse hw/build/rtl/AuroraTop.sv
```

`scripts/build_sim.sh` runs Verilator with `--cc --exe --build -O1 -j 8`,
top module `AuroraTop`, output directory `build/obj_dir`, and several width/
latch warnings disabled. It links `sim/main.cpp`.

## 3. Assemble, emulate, simulate
```sh
# Python unit tests (57 tests)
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
ctest --test-dir build/vulkan --output-on-failure  # 13 tests; the 3 *_sim
                                                   # tests skip without aurora_sim

AURORA_VK_BACKEND=sim AURORA_SIM=$PWD/build/obj_dir/aurora_sim \
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv
```

`aurora-sim: kernel 'main': … cycles=N` reports the RTL cycle count.  The
memory mapping, RTL limits and performance figures are in
[`vulkan-rtl-backend.md`](vulkan-rtl-backend.md).

## 5. Clean and troubleshoot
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
