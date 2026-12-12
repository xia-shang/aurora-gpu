# Bazel build path (host software)

Status: **additive, verified in this checkout** (Bazel 7.4.1, bzlmod). Bazel
builds the C driver, the Python performance tool and the C++ Vulkan core, and
runs their Bazel-native tests. It does **not** replace the existing sbt/Chisel,
Verilator, CMake or SCons builds; those remain the canonical path for RTL,
simulation, Vulkan loader/demo tests and gem5.

The authoritative commands for the existing builds stay
[`docs/08-build.md`](08-build.md) and the top-level `Makefile`. This document
describes the opt-in Bazel graph, its scope, and its hermeticity caveats.

## 1. Quick start

```sh
# One-time, rootless: Bazelisk (or a direct pinned Bazel) into .tools/bazel.
scripts/fetch-bazel.sh

# `bazel` is a generated wrapper; it keeps the output base under .tools/bazel.
export PATH="$PWD/.tools/bazel:$PATH"

bazel build //sw/libaurora/...
bazel test  //sw/libaurora/...

bazel build //tools/perf:aurora-prof
bazel test  //tests:test_perf //tests:test_asm_sim

bazel build //sw/vulkan:icd //sw/vulkan:vulkan_aurora //sw/vulkan:spirv2aisa
bazel test  //sw/vulkan/...
```

`scripts/bazel.sh <command>` is equivalent to the `PATH` export above.

The SPIR-V-consuming Vulkan tests need `glslangValidator`. They print `SKIP`
and pass when it is absent; to run them:

```sh
sw/vulkan/scripts/fetch-vulkan.sh                # if .tools/vulkan is missing
bazel test //sw/vulkan/... \
  --test_env=AURORA_GLSLANG="$PWD/.tools/glslang/bin/glslangValidator"
```

## 2. Versions in this checkout

| Component | Version | Notes |
|---|---|---|
| Bazel | 7.4.1 | `.bazelversion`; `Build label: 7.4.1`, built 2024-11-12 |
| Bazelisk | 1.31.0 (when downloadable) | optional; `scripts/fetch-bazel.sh` falls back to the pinned Bazel from `releases.bazel.build` |
| GCC / g++ | 15.2.0 | host toolchain auto-detected by Bazel |
| Python | 3.14.4 | host interpreter for `py_binary`/`py_test` |
| glslangValidator | 16.2.0 | external; only the SPIR-V test wrappers need it |
| Vulkan-Headers | 1.3.296 | `.tools/vulkan/include` (or `$AURORA_VULKAN_INCLUDE`) |
| CMake / CTest | 4.4.4 | existing build, unchanged |
| gem5 | v26.0.0.0 | not built by Bazel; only a `manual` wrapper exists |

## 3. Target graph

```
//sw/libaurora:aurora (cc_library, C11)
  ├── //sw/libaurora:aurora_run            (cc_binary, CLI)
  ├── //sw/libaurora:test_libaurora        (cc_test, mock backend, always runs)
  └── //sw/libaurora:test_vecadd           (sh_test runner → test_vecadd_bin)
                                           (exit 77 → SKIP; needs AURORA_SIM)

//sw/aurora_asm:aurora_asm                  (py_library, importable as aurora_asm)
  └── //tests:test_asm_sim                 (py_test, 57 assembler/emulator tests)

//tools/perf:aurora-prof                    (py_binary, aurora_perf.py)
//tests:test_perf                           (py_test, 12 perf-analyzer tests)

//sw/vulkan:aisa → :backend
            └── :compiler ─────────────────┐
//sw/vulkan:icd (Vulkan headers) ◄──────────┘
  ├── //sw/vulkan:vulkan_aurora            (cc_binary linkshared, libvulkan_aurora.so)
  ├── //sw/vulkan:spirv2aisa               (cc_binary)
  ├── //sw/vulkan:test_aisa                (cc_test, pure encoder)
  ├── //sw/vulkan:test_extensions          (cc_test, direct ICD)
  ├── //sw/vulkan:test_compiler            (sh_test → test_compiler_bin + glslang)
  ├── //sw/vulkan:test_icd_lifetime        (sh_test → …_bin + glslang)
  └── //sw/vulkan:test_graphics            (sh_test → …_bin + glslang)

//thirdparty/gem5-bazel:build                     (sh_binary, manual/local)
//thirdparty/gem5-bazel:smoke                     (sh_binary, manual/local)
//thirdparty/glslang:glslang                (sh_binary, manual/local)
```

`bazel query //...` lists 30 labels; `bazel build //...` builds 26 (the three
`manual` thirdparty wrappers and the `test_suite` roll-up are excluded from the
wildcard).

## 4. Verified commands and results

Run from the repository root. `bazel` below is the wrapper installed by
`scripts/fetch-bazel.sh` (`PATH="$PWD/.tools/bazel:$PATH"`).

| Command | Result |
|---|---|
| `bazel build //sw/libaurora/...` | **PASS** — 6 targets, 28 actions on the first clean build |
| `bazel test //sw/libaurora/...` | **PASS** — 2/2; `test_libaurora` runs 415 checks, `test_vecadd` prints `SKIP` without `AURORA_SIM`/`AURORA_VECADD_BIN` |
| `bazel build //tools/perf:aurora-prof` | **PASS** — `bazel-bin/tools/perf/aurora-prof` |
| `bazel test //tests:test_perf //tests:test_asm_sim` | **PASS** — 2/2 (12 + 57 Python tests) |
| `bazel build //...` | **PASS** — 26/26 targets |
| `bazel test //sw/vulkan/...` (no glslang) | **PASS** — 5/5; the three SPIR-V tests SKIP |
| `bazel test //... --test_env=AURORA_GLSLANG="$PWD/.tools/glslang/bin/glslangValidator"` | **PASS** — 9/9, including `test_compiler`, `test_icd_lifetime`, `test_graphics` |
| `bazel build //thirdparty/gem5-bazel:build //thirdparty/gem5-bazel:smoke` | **PASS** |
| `bazel run //thirdparty/gem5-bazel:smoke` | **SKIP** — `gem5.opt` is not built in `.tools/gem5` |
| `scripts/bazel.sh build //sw/libaurora:aurora` | **PASS** |

Coexistence checks (no existing command changed):

| Command | Result |
|---|---|
| `make test` | **PASS** — 210 tests, 3 skipped |
| `make -C sw/libaurora test-unit` | **PASS** — 415 checks |
| `source scripts/env.sh && scripts/sbt.sh hw compile` | **PASS** — 28 Scala sources |
| `cmake -S sw/vulkan -B build/vulkan && cmake --build build/vulkan -j8` | **PASS** |
| `ctest --test-dir build/vulkan --output-on-failure` | **PASS** — 19 tests: 16 pass, 3 skip without `aurora_sim` |

## 5. External dependency discovery

### Vulkan headers (not vendored)

`thirdparty/vulkan/extensions.bzl` defines a **local** repository rule. On the
first use of `@aurora_vulkan_headers` it probes, in order:

1. `$AURORA_VULKAN_INCLUDE`
2. `<repo>/.tools/vulkan/include` (what `sw/vulkan/scripts/fetch-vulkan.sh`
   populates)
3. `<repo>/thirdparty/vulkan/include`
4. `/usr/include`
5. `/usr/local/include`

The first directory containing `vulkan/vulkan_core.h` and `vulkan/vk_icd.h` is
symlinked into the external repository; `vulkan/vk_video/*.h` is included
because `vulkan_core.h` includes the codec headers. There is no download and no
`http_archive`. If nothing matches, analysis fails with a message naming every
path checked and the fetch script to run.

### glslang (external binary)

`//thirdparty/glslang:glslang` and `sw/vulkan/run_spv_test.sh` resolve
`glslangValidator` from `$AURORA_GLSLANG`, then `.tools/glslang/bin`, then
`PATH`. The Bazel graph never compiles or installs glslang. SPIR-V tests are
`sh_test`s tagged `local` and `no-sandbox`; they compile the shaders into a
temporary directory and run the test binary with `AURORA_SPV_DIR="."`.

### Vulkan loader and demos (not wired)

The loader (`libvulkan.so.1`), the ICD manifest, the demo executables and the
loader-level/Python tests (`test_loader`, `demo_*`, `test_cube.py`,
`test_api_trace.py`) stay on CMake. Wiring them would need a `cc_import`
repository for the loader, manifest generation and environment plumbing; the
CMake/CTest path already covers them and reports 14 passing tests here.

## 6. Hermeticity and sandbox notes

* **Not fully hermetic.** This is a migration path, not a hermetic build.
  Sources are local; the C/C++ compiler, Python interpreter and system libc are
  discovered from the host.
* Bazel 7 with bzlmod still injects a small set of built-in module
  dependencies (`bazel_features`, `rules_java`, ...). `MODULE.bazel.lock` pins
  them; the first build needs network unless Bazel's repository cache is warm.
  `MODULE.bazel` declares no application-level BCR dependencies, and none of
  the build actions download anything.
* GitHub release assets were intermittently unreachable in the environment
  used for this work. `thirdparty/bazel_downloader.cfg` rewrites those URLs to
  `https://mirror.bazel.build/github.com/...`; Bazel still verifies every
  archive against its registry integrity hash. This is transport-only.
* C/C++ actions run in `processwrapper-sandbox`. The three SPIR-V wrapper tests
  use `tags = ["no-sandbox"]` because they execute an external `glslang` and
  write only to `/tmp`.
* Bazel state is redirected under the git-ignored `.tools/` tree:
  `.tools/bazel/root` (output base), `.tools/bazel/cache` (Bazelisk/Bazel
  download) and the generated `.tools/bazel/bazel` wrapper. Bazel startup
  options do **not** expand `%workspace%`, which is why the wrapper (not
  `.bazelrc`) sets `--output_user_root`. If you invoke `bazelisk` directly,
  source `scripts/env.sh` (it puts `HOME` under `.tools/`) or pass
  `--output_user_root=$PWD/.tools/bazel/root` before the command.
* There is no remote cache and no CI (per project direction).

## 7. Migration phases

| Phase | State | Contents |
|---|---|---|
| P0. Scaffold | ✅ Done | `MODULE.bazel`, `.bazelrc`, `.bazelignore`, `.bazelversion`, root/`sw`/`thirdparty` BUILD files, output-root wrapper, gitignore rules |
| P1. C driver + Python | ✅ Done | `//sw/libaurora:{aurora,aurora_run,test_libaurora,test_vecadd}`, `aurora_asm` py_library, `//tools/perf:aurora-prof`, two Python test modules |
| P2. Vulkan C++ core | ✅ Partial | `aisa`/`compiler`/`backend`/`icd` libraries, shared ICD, `spirv2aisa`, pure/compiler/ICD/lifetime/graphics tests; loader/demos remain CMake |
| P3. Hermetic external deps | ⏳ Next | `rules_cc`/`rules_python` pins from BCR, registered C++/Python toolchains, vendored or version-locked Vulkan headers/glslang, repository cache/remote cache |
| P4. RTL / gem5 | ⏸ Not planned now | sbt/Chisel, Verilator and gem5 stay outside Bazel; optional `manual` wrappers only |
| P5. CI | ⏸ Out of scope | No CI is added |

## 8. Why sbt, Verilator and SCons remain

* **sbt + Chisel** is a Scala/JVM build with coursier resolution and the
  `firtool` SystemVerilog emitter. Bazelizing it needs a Scala/JVM toolchain
  and a maintained `rules_scala`/firtool integration for a single generator.
  `scripts/sbt.sh` remains the canonical entry point.
* **Verilator** compiles the generated SystemVerilog with its own C++ model and
  a large, version-sensitive flag set (`scripts/build_sim.sh`, `sim/main.cpp`).
  Wrapping it in a `genrule` would hide that contract and still need the
  `.tools` toolchain; it is not a build-system win.
* **gem5** is built by SCons with the `EXTRAS=gem5/src` mechanism and its own
  Python/C++ configuration. The task explicitly forbids reimplementing it in
  Bazel. `//thirdparty/gem5-bazel:{build,smoke}` are thin `manual`/`local` wrappers
  around `thirdparty/aurora-gem5/tests/build_gem5.sh` and `thirdparty/aurora-gem5/tests/run_gem5.sh`.
* **CMake** owns the Vulkan loader/demo/CTest matrix, including the ICD
  manifest and `VK_ICD_FILENAMES` environment. Bazel builds the ICD library and
  the direct-link tests; CMake remains the loader-facing test driver.

## 9. Remaining gaps

1. **RTL/Chisel**: no Bazel target; elaboration and Verilator stay on
   `scripts/sbt.sh` + `scripts/build_sim.sh`. A future `//hw:rtl`/`//hw:sim`
   pair would be wrappers, not hermetic replacements.
2. **Verilator/simulator tests**: no Bazel target. `test_vecadd` skips unless
   `--test_env=AURORA_SIM=...` and `--test_env=AURORA_VECADD_BIN=...` are given.
3. **Vulkan external deps**: headers are host-discovered; glslang is external;
   the loader, ICD manifest and demos are not in the Bazel graph. No Vulkan CTS
   or conformance claim is made by either build.
4. **Python suite**: only `test_perf` (12 tests) and `test_asm_sim` (57 tests)
   are Bazelized; the rest of the suite stays on `make test` (`python3 -m
   unittest discover`). The assembler/emulator CLIs keep their
   `PYTHONPATH=sw python3 -m aurora_asm.*` entry points because they are
   package modules, not stand-alone scripts.
5. **gem5**: wrappers only; `smoke` skips when `.tools/gem5` has no built
   `gem5.opt`, and building gem5 still needs scons, m4, zlib and a RISC-V
   toolchain.
6. **Bazel 8**: not tested. Bazel 8 removes the empty-`WORKSPACE` compatibility
   path and expects `rules_cc`/`rules_python` as BCR modules; the pinned
   `.bazelversion` is 7.4.1 and `MODULE.bazel.lock` targets 7.4.1.
7. **No CI / remote cache**, by project direction.

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `could not create directory ~/.cache/bazelisk` | Use the generated `.tools/bazel/bazel` wrapper (`export PATH="$PWD/.tools/bazel:$PATH"`) or `scripts/bazel.sh`; both pin the output root under `.tools/`. |
| `Vulkan headers not found` | Run `sw/vulkan/scripts/fetch-vulkan.sh`, install the Vulkan development package, or `export AURORA_VULKAN_INCLUDE=/prefix/include`. |
| SPIR-V tests print `SKIP` | Set `--test_env=AURORA_GLSLANG="$PWD/.tools/glslang/bin/glslangValidator"` (or install `glslangValidator` in `PATH`). |
| bzlmod downloads time out | Keep `thirdparty/bazel_downloader.cfg` in `.bazelrc`; it routes GitHub release assets through `mirror.bazel.build`. Retry once the mirror is reachable. |
| `bazel: command not found` | `scripts/fetch-bazel.sh`, then `export PATH="$PWD/.tools/bazel:$PATH"`. |
| A literal `%workspace%` directory appears | Something passed `%workspace%` as a startup option; Bazel does not expand it there. Delete the directory and use the wrapper. `.bazelignore` already lists it defensively. |
