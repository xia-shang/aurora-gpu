# LLVM-based Vulkan shader compiler

Status: **bring-up slice implemented** (roadmap **G2**, formerly P8; see
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3 D12 and §4).  The
hand-written SPIR-V→AISA compiler in
`sw/vulkan/src/compiler/spirv2aisa.cpp` remains the **default and reference**
compiler.  The LLVM path is opt-in and currently covers a small, explicitly
documented shader subset; it is not a drop-in replacement.

This revision proves the pipeline end to end:

```
SPIR-V --front-end--> LLVM IR --LLVM 18 opt--> LLVM IR --AISA emitter--> AISA
```

for the `vecadd` and SAXPY demo kernels, with differential tests against the
legacy compiler and an opt-in Vulkan loader path.

## Current status (what is real)

| Piece | Status | Evidence |
|---|---|---|
| Pinned LLVM toolchain | **Working** | `.tools/llvm` from `sw/vulkan/scripts/fetch-llvm.sh`; manifest in `sw/vulkan/llvm/toolchain.json` (LLVM 18.1.8, SHA-256 pinned) |
| SPIR-V → LLVM IR | **Working for the documented subset** | `sw/vulkan/llvm/spirv_to_llvm.cpp`; vecadd/SAXPY emit valid LLVM IR |
| LLVM optimization | **Working** | external `opt -passes=verify,mem2reg,instcombine,simplifycfg -S`; `mem2reg` SSA construction is required by the tests |
| LLVM IR → AISA | **Working for the documented subset** | `sw/vulkan/llvm/llvm_ir_to_aisa.cpp`; emits AISA v1 words |
| Vulkan opt-in path | **Working** | `AURORA_VK_COMPILER=llvm` in `src/icd/icd.cpp`; `demo_vecadd_llvm` |
| Differential tests | **Working** | `llvm_compiler` CTest: byte-identical output vs legacy for vecadd/SAXPY |
| SPIRV-LLVM-Translator | **Not used** | not bundled; the front-end is the documented equivalent for this slice |
| Shared memory, graphics, LLM kernels, vectors-as-values, 64-bit arithmetic | **Not implemented** | rejected with a diagnostic |
| Register allocator / scheduling / divergence lowering | **Not implemented** | one GPR/pair per SSA value, 28-register cap |

No coverage is claimed beyond what the CTest cases execute.

## Toolchain and build integration

The compiler invokes the external `opt` binary; **no LLVM library is linked**
and CMake/CTest never download anything.  The pinned release is LLVM 18.1.8
(`sw/vulkan/llvm/toolchain.json` records the URL and SHA-256).

```sh
# one-time, gitignored .tools/llvm
sw/vulkan/scripts/fetch-llvm.sh

# configure; opt is discovered and baked in as the default
cmake -S sw/vulkan -B build/vulkan \
  -DAURORA_LLVM_DIR="$PWD/.tools/llvm"
cmake --build build/vulkan -j
ctest --test-dir build/vulkan --output-on-failure
```

Runtime discovery order in `llvm_toolchain.cpp`:

1. `AURORA_LLVM_OPT` (explicit path),
2. `AURORA_LLVM_DIR/bin/opt`,
3. the configure-time `AURORA_LLVM_OPT` default,
4. `opt` on `PATH`.

If none exists, `aurora::compile_spirv_llvm` returns an actionable error and
the LLVM CTest cases **SKIP** (return code 77).  The default build and tests do
not depend on LLVM.  The prebuilt Ubuntu 18.04 binary needs `libtinfo.so.5`;
`fetch-llvm.sh` installs the pinned compatibility library into the LLVM prefix
and `find_opt` adds that directory to the child process `LD_LIBRARY_PATH`.

## API

Public header: `sw/vulkan/include/aurora/compiler_llvm.hpp`.

```cpp
namespace aurora {

struct LlvmCompileResult {
    CompileResult result;      // same struct as the legacy compiler
    std::string spirv_ir;      // LLVM IR emitted by the front-end
    std::string optimized_ir;  // LLVM IR after opt
    std::string opt_path;      // resolved opt binary ("" if missing)
    std::string opt_passes;    // "verify,mem2reg,instcombine,simplifycfg"
};

LlvmCompileResult compile_spirv_llvm(const uint8_t* data, size_t size,
                                     const CompileOptions& options = {});
bool llvm_opt_available(std::string* opt_path, std::string* error);

}  // namespace aurora
```

`CompileResult` keeps the existing ABI: AISA words, entry PC, bindings,
local size, `num_gprs`, listing, warnings.  The ICD (Vulkan driver) selects the
compiler with `AURORA_VK_COMPILER`:

| Value | Behaviour |
|---|---|
| unset / `legacy` | hand-written compiler (default; all existing tests unchanged) |
| `llvm` | LLVM bring-up path; missing toolchain or unsupported shader is a **loud** `VK_ERROR_INITIALIZATION_FAILED` |
| anything else | warning + legacy |

`AURORA_LLVM_DUMP_DIR=<dir>` makes `test_llvm_compiler` write
`*.before.ll`, `*.after.ll`, and `*.aisa.txt` for inspection.

## Pipeline details

### 1. SPIR-V → LLVM IR (`spirv_to_llvm.cpp`)

A minimal SPIR-V reader (not SPIRV-LLVM-Translator) parses one GLCompute entry
point and emits target-independent textual LLVM IR.  Mapping:

| SPIR-V | LLVM IR |
|---|---|
| `OpVariable Function` | `alloca` in the entry block (promoted by LLVM `mem2reg`) |
| `OpVariable StorageBuffer` | `%bufN = call ptr @aurora.buffer(i32 <const-bank slot>)` |
| `OpAccessChain` (struct/runtime array) | `getelementptr i8` / typed GEP |
| `OpVariable PushConstant`, `OpLoad` | `call i32 @aurora.push_i32(i32 off)` / `call float @aurora.push_f32(i32 off)` |
| `OpLoad` of builtin | `call i32 @aurora.global_id_x/y/z`, `local_id_*`, `workgroup_id_*`, `num_workgroups_*` |
| `OpLoad` / `OpStore` | `load` / `store` |
| arithmetic/compare/convert | `add`, `mul`, `fadd`, `fmul`, `icmp`, `fcmp`, `sext`, `bitcast`, … |
| `OpBranch` / `OpBranchConditional` / `OpPhi` | `br`, `br i1`, `phi` |

Descriptor slots use `CompileOptions::binding_offsets` when the ICD supplies a
pipeline layout, otherwise ascending `(set, binding)` slots at `0x100 + 16*i`
— identical to the legacy compiler, so the same constant-bank ABI applies.

### 2. LLVM optimization

`opt -passes=verify,mem2reg,instcombine,simplifycfg -S` runs over the emitted
IR.  `verify` makes a front-end bug fail in LLVM rather than miscompile;
`mem2reg` builds SSA and loop phis from the function allocas; `instcombine`
canonicalises the GEP indices to `sext i32 ... to i64` (handled by the
backend); `simplifycfg` cleans up the structured CFG.  The pass pipeline and
the resolved `opt` path are recorded in `LlvmCompileResult`.

### 3. LLVM IR → AISA (`llvm_ir_to_aisa.cpp`)

A small parser consumes the *optimized* IR and emits AISA v1 through
`aurora::aisa::Builder`:

- `@aurora.buffer(slot)` → two `LDC` (64-bit descriptor pair).
- `getelementptr` → `IMAD.WIDE` with a fresh destination pair (SSA pairs are
  immutable, so loop iterations cannot advance a buffer base in place);
  constant offsets become the `LDG`/`STG` 18-bit immediate.
- `@aurora.push_*` → `LDC` from `PUSH_CONSTANT + offset`.
- `@aurora.global_id_*` → `S2R TID/NTID/CTAID` + `IMAD`.
- `load`/`store` → `LDG`/`STG` (`U32`, `U64`).
- integer/FP arithmetic and compares → `IADD`/`ISUB`/`IMUL`, `FADD`/`FMUL`, …
  and `SETP`/`FSETP` predicates.
- `br` / `br i1` → `BRA` / `BRA.P`; `ret`/`unreachable` → `EXIT`.
- `phi` → register moves on the predecessor edges; the phi set is collected
  before lowering so an entry→header edge is emitted even though the SPIR-V
  phi is textually after the branch.

Register allocation is intentionally trivial: one GPR (or an even pair for
pointers/64-bit values) per SSA value, R0 excluded (hardwired zero), R28–R31
reserved for scratch.  More than 28 value registers is a compile error.  This
is the G2.4 gap, not a silent fallback.

## Supported shader subset

Executed and tested:

- `GLCompute` entry point with `LocalSize`;
- scalar `float` and 32-bit integer SSA values (and `sext i32→i64` indices);
- storage buffers (`StorageBuffer`, `Block` + runtime array with `ArrayStride`),
  including a guard branch (`vecadd`);
- push constants (`i32`, `float` members);
- builtins: `GlobalInvocationId`, `LocalInvocationId`, `WorkgroupId`,
  `NumWorkGroups` (x/y/z components);
- function-local scalar variables and loops (SAXPY), with SSA phis created by
  LLVM;
- arithmetic: `IAdd/ISub/IMul`, `FAdd/FSub/FMul/FDiv`, shifts/bitwise,
  integer and float comparisons, `select` (float/i32), `sext/zext/trunc`,
  `bitcast` of equal widths.

Explicitly **rejected** with a diagnostic (no partial lowering):

- SPIRV-LLVM-Translator input, GLSL.std.450 `OpExtInst`, specialization
  constants, images/samplers/matrices/cooperative matrices;
- workgroup (shared) memory and barriers (`shared_rotate`, LLM kernels);
- vertex/fragment stages and all graphics ABI;
- vector-typed SSA values and vector builtin loads (read a scalar component);
- 64-bit integer arithmetic and 64-bit dynamic GEP indices that are not the
  low word of a `sext/zext i32`;
- function calls, `OpSwitch`, dynamic vector indexing, `alloca` surviving
  `mem2reg`.

## Tests and evidence

```sh
cmake -S sw/vulkan -B build/vulkan -DAURORA_LLVM_DIR="$PWD/.tools/llvm"
cmake --build build/vulkan -j
ctest --test-dir build/vulkan -R 'llvm_compiler|demo_vecadd_llvm' --output-on-failure
ctest --test-dir build/vulkan --output-on-failure        # whole suite
```

- `llvm_compiler` (`tests/test_llvm_compiler.cpp`): compiles vecadd and SAXPY
  through the LLVM path, checks the pipeline artifacts (`@aurora.buffer`,
  `mem2reg` removed the alloca, phi present for SAXPY), checks binding/local
  size parity with legacy, runs both on `RefBackend`, and requires
  **byte-identical output buffers** and 1024/1024 correct elements.  On the
  recorded run: vecadd 31 AISA words / 960 warp instructions vs legacy 1248;
  SAXPY 47 words / 3392 vs legacy 5472.  These are instruction counts, not
  performance claims.
- `demo_vecadd_llvm`: runs the real loader/ICD path with
  `AURORA_VK_COMPILER=llvm` (SKIP 77 when no `opt`).
- A shader outside the subset (`shared_rotate`) must fail with a diagnostic
  naming workgroup memory; the test asserts this so the subset boundary is
  executable.

The default suite (`demo_vecadd`, `spirv_compiler`, graphics, LLM, coopmat,
etc.) runs on the legacy compiler and is unchanged.

## Remaining work (G2.1–G2.6)

1. **Front-end coverage (G2.3):** adopt SPIRV-LLVM-Translator as an optional
   front-end and keep the in-tree reader as the no-translator fallback;
   reduction, GEMV/GEMM, cooperative matrices, shared memory + barriers,
   subgroup ops, graphics VS/FS.
2. **Backend (G2.2/G2.4):** real liveness/register allocation (reuse across
   basic blocks), 64-bit arithmetic and addressing, phi parallel-copy
   serialisation, divergence/reconvergence lowering, scheduling/occupancy.
3. **ABI (G2.2):** AISA object/ELF emission and an ABI document for the LLVM
   backend; the current path emits a word image plus the existing
   `CompileResult` metadata.
4. **Toolchain (G2.1):** reproducible archive-based fetch is in place; a
   hermetic Bazel toolchain target is still missing.
5. **Evidence (G2.6):** extend the differential matrix to every shader the
   legacy compiler accepts, then decide the default.  Until then the LLVM path
   stays opt-in.

## Gates

- Existing Vulkan loader/CTest suite stays green (verified: 21/21, with the
  three RTL-simulator tests skipping as before).
- Every new ISA instruction or ABI change introduced for the backend must first
  pass `thirdparty/aurora-gem5/tests/run_arch_gate.sh` (see
  [`10-gem5.md`](10-gem5.md)).  This slice reuses existing AISA v1 encodings
  and adds no instruction.
- Performance claims only with a stated workload and the `aurora-prof`
  counters.  The instruction counts above are not performance claims.
