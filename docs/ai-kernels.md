# Aurora AI / compute kernels (AISA v1 reference-emulator bring-up)

This document describes the hand-written AISA v1 assembly kernels added for the
AI/compute track, their ABIs and tiling, the numerics they are validated
against, and how the same algorithms map onto the MMA unit and Vulkan compute.

> **Status.** Everything here runs on the **reference emulator**
> (`sw/aurora_asm/emu.py`), not on RTL or silicon. The kernels are valid AISA v1
> (ALU/FP/MEM/CTRL/MISC only). The warp MMA path (`MMA.M16N8K16` INT8 and
> `.F16`) is implemented by the assembler, emulator, gem5 interpreter and an
> RTL `MMAUnit`; the RTL system-level GEMM build is opt-in and gated out of the
> default Verilator config. See [`docs/mma.md`](mma.md) and
> `tests/test_mma_model.py`. This is a **bring-up** tensor path, not the G5
> production set (BF16/FP8/TF32/INT4, `ldmatrix`, async copies, multi-warp
> `MMA.SYNC` are open); TEX and the other class-6 ops are still rejected. No
> hardware FLOPS or cycle-accurate numbers are claimed — the benchmark below
> reports emulator instruction counts only. The G5 verification gates are in
> [`14-verification-plan.md`](14-verification-plan.md).

| Artifact | Purpose |
|---|---|
| `tests/programs/matmul_i8.s` | INT8 16×16×16 GEMM, INT32 accumulators, shared-memory tile |
| `tests/programs/matmul_f32.s` | FP32 16×16×16 GEMM, FFMA accumulation, shared-memory tile |
| `tests/programs/gemm_mma.s` | INT8 16×16×16 GEMM through two warp MMA instructions (tiled staging, same data as `matmul_i8.s`) |
| `tests/programs/relu.s` | elementwise INT32 ReLU, 4 elements/thread (128-bit loads/stores) |
| `tests/programs/softmax_approx.s` | 64-element numerically-stable approximate softmax, shared-memory tree reductions |
| `tests/programs/saxpy_f32.s` | FP32 `y = a*x + y` over 64 elements, 2 elements/thread |
| `tests/test_ai_kernels.py` | unittest: assemble + emulate + compare against Python references; benchmark |
| `sw/aurora_asm/examples/matmul_gen.py` | emits `.s` data sections or flat images for arbitrary matrices |

Run the tests from the repository root:

```sh
PYTHONPATH=sw python3 -m unittest tests.test_ai_kernels
PYTHONPATH=sw python3 -m unittest discover -s tests        # whole suite
```

Each kernel is self-contained: the assembler emits code at address 0 and the
input data at the addresses documented below, and the same flat image can be
loaded by the emulator (`emu --load`, or `program.write_image(memory)`) and by
the Verilator testbench. Tests replace the input matrices in the image (through
`matmul_gen` or direct byte patching) and re-run with `load_image=False`.

---

## 1. Common conventions

* **Execution model.** One instruction is issued per warp (32 lanes). AISA v1
  has no divergence support: every backward branch must be warp-uniform.
  Consequently all loop bounds in these kernels are constants; data-dependent
  work (e.g. `only lane 0 stores`) is handled by predication, never by a
  data-dependent branch.
* **Registers.** `R0` is hardwired zero. `R2n:R2n+1` holds a 64-bit global
  address (little-endian pair). Global memory operands are
  `[even_pair + signed18]`; shared memory operands are `[single_reg + signed18]`.
* **Data image.** `.data` starts at 0x1000; labels such as `A`, `B`, `X`, `Y`
  resolve to absolute device addresses and are used directly in `MOV R6, A`
  immediates.
* **Guards.** Every kernel places `u32` sentinels around its buffers:
  `GUARD0 = 0xDEADBEEF`, `GUARD1 = 0xCAFEBABE`, `GUARD2 = 0x5EED1234`. The tests
  assert they are untouched, which catches ragged vector stores.
* **Block size.** AISA v1 caps a workgroup at 128 threads (`block[0..2]` with
  `x*y*z <= 128`). The emulator runs one warp instruction per scheduler step and
  executes workgroups sequentially; `cycles == instructions` for these kernels.

---

## 2. Kernel ABIs

### 2.1 `matmul_i8.s` — INT8 16×16×16 GEMM

| Item | Value |
|---|---|
| Semantics | `C[i][j] = Σ_{k=0..15} A[i][k]·B[k][j]`, INT8 × INT8 → INT32 |
| Launch | grid `(1,1,1)`, block `(128,1,1)` — 4 warps, 2 outputs/thread |
| `A` | `0x1000`, 16×16 INT8 row-major (256 B) |
| `B` | `0x1100`, 16×16 INT8 row-major (256 B) |
| `CHECKSUM` | `0x1200`, u32 initialised to 0; kernel accumulates `Σ C` with `ATOM.ADD` |
| Guards | `GUARD0` `0x1204`, `GUARD1` `0x1208`, `GUARD2` `0x2400` |
| `C` | `0x2000`, 16×16 INT32 row-major (1024 B) |
| Shared memory | `A_s` `[0x000,0x100)`, `B_s` `[0x100,0x200)` (512 B total) |
| Committed default result | `C[0][0] = -43`, `C[0][1] = 91`, `C[15][15] = -16`, `CHECKSUM = 452` |

The kernel is exact: INT8 values are sign-extended by `LDG.S8`/`LDS.S8`, and a
16-deep sum of 8×8-bit products cannot overflow INT32 (worst case
`16·128·128 = 262144`). The checksum is a modular u32 sum; the test matrix of
all `127`s gives `C[i][j] = 16·127² = 258064` and a checksum of
`256·258064 = 66,064,384 = 0x03F01000`, which the test checks exactly.

The image contains the default matrices (seeded integers in `[-8,8]`); tests
also run an 8×8×8 case zero-padded into the 16×16 tile and an all-extremes case
(`-128`/`127`).

### 2.2 `matmul_f32.s` — FP32 16×16×16 GEMM

| Item | Value |
|---|---|
| Semantics | `C[i][j] = Σ_{k=0..15} A[i][k]·B[k][j]`, binary32, FFMA accumulation |
| Launch | grid `(1,1,1)`, block `(128,1,1)` — 4 warps, 2 outputs/thread |
| `A` | `0x1000`, 16×16 F32 row-major (1024 B) |
| `B` | `0x1400`, 16×16 F32 row-major (1024 B) |
| Guards | `GUARD0` `0x1800`, `GUARD1` `0x1804`, `GUARD2` `0x2400` |
| `C` | `0x2000`, 16×16 F32 row-major (1024 B) |
| Shared memory | `A_s` `[0x000,0x400)`, `B_s` `[0x400,0x800)` (2 KiB total) |
| Committed default result | `C[0][0] = 13.421875`, `C[0][1] = 6.453125`, `C[15][15] = 3.109375`, `Σ C = -26.484375` |

No `FDIV` is used anywhere in this kernel: the inner product is a chain of
`FFMA`, one rounding per k step. The committed data are multiples of 1/8, so
every product is a multiple of 1/64 and every partial sum is exactly
representable in binary32 — the committed result is exact. The test also runs
random FP32 data (multiples of 1/8) with a `rel=1e-6, abs=1e-6` tolerance and an
8×8×8 zero-padded shape.

### 2.3 `relu.s` — elementwise INT32 ReLU

| Item | Value |
|---|---|
| Semantics | `Y[i] = max(X[i], 0)` for `i = 0..63`, signed INT32 |
| Launch | grid `(1,1,1)`, block `(16,1,1)` — 16 threads × 4 elements |
| `X` | `0x1000`, 64 × INT32 (256 B) |
| Guards | `GUARD0` `0x1100`, `GUARD1` `0x1104`, `GUARD2` `0x2100` |
| `Y` | `0x2000`, 64 × INT32 (256 B) |
| Vector width | one `LDG.128` + four scalar signed `MAX` + one `STG.128` per thread |
| Committed default result | `X[i] = 3i − 100`; `Y[0..33] = 0`, `Y[34] = 2`, `Y[63] = 89` |

Tests additionally patch randomised full-range INT32 values (including
`INT_MIN`, `INT_MAX`, `-1`, `0`).

### 2.4 `saxpy_f32.s` — FP32 SAXPY

| Item | Value |
|---|---|
| Semantics | `Y[i] = a·X[i] + Y[i]` for `i = 0..63` (in place) |
| Launch | grid `(1,1,1)`, block `(32,1,1)` — 32 threads × 2 elements |
| `X` | `0x1000`, 64 × F32 (256 B) |
| `Y` | `0x1100`, 64 × F32 (256 B, updated in place) |
| `A` | `0x1200`, F32 scalar |
| Guards | `GUARD0` `0x1204`, `GUARD1` `0x1208`, `GUARD2` `0x120c` |
| Committed default result | `a = 1.5`, `X[i] = 0.5i − 8`, `Y[i] = 1`; `Y[0] = -11.0`, `Y[63] = 36.25` |

Each element is one `FFMA` (fused multiply-add: `a*x + y`, one rounding). Tests
patch randomised `x`, `y`, `a` and compare against a per-element FFMA model with
`rel=1e-6, abs=1e-6`.

### 2.5 `softmax_approx.s` — approximate 64-element softmax

| Item | Value |
|---|---|
| Semantics | `out[i] = exp_approx(x[i] − max(x)) / Σ_j exp_approx(x[j] − max(x))` |
| Launch | grid `(1,1,1)`, block `(64,1,1)` — 2 warps, one element/thread |
| `X` | `0x1000`, 64 × F32 (256 B) |
| `CONST` | `0x1100`, 9 × F32: clamp `−16`, `log2(e)`, `c6…c0` |
| Guards | `GUARD0` `0x1124`, `GUARD1` `0x1128`, `GUARD2` `0x2100` |
| `Y` | `0x2000`, 64 × F32 (256 B) |
| Shared memory | `s[64]` F32 at `[0x000,0x100)` (256 B) |
| Committed default result | `X[i] = 0.5(i−32)`; reference `out[63] = 0.39346934`, `out[32] = 7.3004e−8`, `out[0] = 8.2e−15`, `Σ out = 1`; emulator matches within `1e−6`, `out[63]` within `1e−3` |

`exp_approx` is the classic base-2 bit trick, implemented with integer and FP
instructions only:

```
d = max(x − max, −16.0)                       ; numerically stable, clamped
t = d · log2(e)                               ; t ∈ [−23.09, 0]
n = trunc(t)                                  ; F2I.S32 rounds toward zero
f = t − (float)n                              ; f ∈ (−1, 0]
2^f ≈ p(f) = c0 + f·(c1 + f·(c2 + … + f·c6))   ; degree-6 exp2 Taylor, ck = ln2^k/k!
2^n  = bits(((n+127) << 23))                  ; exact for n ∈ [−23, 0]
exp_approx = 2^n · p(f)
```

The degree-6 polynomial has a **maximum relative error of ≈2.8e−5** over
`f ∈ [−1,0]` (worst at `f = −1`); binary32 rounding adds < 1 ulp. Clamping
differences below `−16` replaces values smaller than `exp(−16) ≈ 1.13e−7` by
that bound, so any output absolute error from clamping is < 1.2e−7. On the
committed image the measured maximum absolute output error versus the exact
FP64 softmax is **9.9e−7**; the tests use a `1e−3` absolute/relative tolerance
and also check `Σ out ≈ 1`.

Synchronisation uses `BAR.SYNC`: one after staging `x`, one per reduction
stride, one between reading `max` and reusing `s[]`, and one after staging the
exponentials. There are 6 strides (32,16,8,4,2,1) per reduction and 2
reductions, plus the staging barrier and the max-read barrier, so 15 barriers
in total, all executed by both warps.

---

## 3. Tiling strategy

### 3.1 GEMM (both matmuls)

The 16×16×16 problem is one workgroup, one tile: the whole K=16 depth fits in
shared memory, so there is no outer K loop. The pattern is the one a larger GEMM
would repeat per K-tile:

1. **Global → shared cooperative copy.** For INT8, thread `t` loads elements
   `2t, 2t+1` of `A` and `B` with two `LDG.S8` each and writes them with two
   byte `STS.U8` each (2 INT8/thread/matrix). For FP32, thread `t` copies two
   consecutive floats with `LDG.U64` + `STS.64` (8 B/thread/matrix). This is a
   coalesced, fully uniform access pattern.
2. **`BAR.SYNC`** (4 warps must see the tile).
3. **Compute.** Each thread owns 2 output elements (`t` and `t+128`; for FP32
   likewise `t` and `t+128`). For each output it walks `k = 0..15`, reading
   `A_s[row][k]` and `B_s[k][col]` from shared and issuing `IMAD` (INT8) or
   `FFMA` (FP32). 16 accumulations per output, 4096 MACs per workgroup.
4. **Epilogue.** `STG` the 2 outputs; INT8 additionally `ATOM.ADD`s each output
   to `CHECKSUM` (256 atomics total).

For `M,N > 16` the same kernel would gain an outer `bi, bj` tile loop indexing
`A`, `B`, `C` at tile strides, and for `K > 16` an outer `bk` loop that
double-buffers `A_s`/`B_s` and accumulates across tiles. The shared-memory
access patterns documented below do not change.

### 3.2 ReLU / SAXPY

Purely elementwise, so "tiling" is just the per-thread vector width and the
launch geometry:

* ReLU: 4 INT32 per thread via one 128-bit load/store; 16 threads cover 64
  elements. This is the maximum per-thread vector width expressible with
  `LDG.128`/`STG.128` and keeps the whole block in one warp.
* SAXPY: 2 F32 per thread, 32 threads (one full warp); the two elements are
  separated by 32 so the two loads per thread are warp-coalesced.

### 3.3 Softmax

One element per thread so the two reductions map directly onto shared memory.
Each reduction is a standard power-of-two tree over `s[0..63]`:

```
for stride in (32,16,8,4,2,1):
    if tid < stride: s[tid] = op(s[tid], s[tid+stride])
    BAR.SYNC
```

The tree is deterministic (fixed association order), which matters for
comparing against a reference sum and for reproducing results. The `writes
{0..stride−1}` / `reads {stride..2·stride−1}` sets are disjoint, so no
intra-step race exists even without a barrier between the read and the write of
each step; the `BAR.SYNC` after each step makes the next step's inputs visible.

---

## 4. Shared-memory layout and bank conflicts

Layouts actually used (byte offsets):

| Kernel | Offset | Contents | Size |
|---|---|---|---|
| `matmul_i8` | 0x000 | `A_s[16][16]` INT8 row-major | 256 B |
| | 0x100 | `B_s[16][16]` INT8 row-major | 256 B |
| `matmul_f32` | 0x000 | `A_s[16][16]` F32 row-major (64-byte rows) | 1024 B |
| | 0x400 | `B_s[16][16]` F32 row-major (64-byte rows) | 1024 B |
| `softmax_approx` | 0x000 | `s[64]` F32 | 256 B |

`relu` and `saxpy` use no shared memory.

**Current implementation caveat.** The emulator models shared memory as a flat
byte array with no banking or timing. The RTL `SharedMem`
(`hw/src/main/scala/aurora/Memory.scala`) is currently a single-ported 32-bit
`SyncReadMem`: one 32-bit access per cycle, no bank interleaving, and the v0.1
LSU serialises lane accesses. So on today's RTL every shared instruction costs
up to one cycle *per active lane*, and the notes below are about the intended
banked implementation, not a promise about current RTL timing. (The
architecture document's phrase "16 banks of 2 KiB" also does not describe a
classic interleaved bank array; the analysis here assumes the usual
32-bank × 4 B word interleave, and that discrepancy is flagged as a
memory-model follow-up.)

Assuming 32 banks × 4 B, `bank = (byte_addr / 4) % 32`, with same-word
broadcasts allowed:

* **`matmul_i8`, `A_s[row][k]` load.** Within a warp `t = 0..31` spans rows 0
  and 1, so the byte addresses are `{k, 16+k}`: 16 lanes share one 4-byte word
  and 16 share another, 4 words (16 B) apart → two banks, `b` and `b+4`. No
  *cross-bank* conflict. The cost depends on same-word merging: with broadcast
  (or byte-enable merging) it is one access per word; without it the 16 lanes
  per word serialize.
* **`matmul_i8`, `B_s[k][col]` load.** Addresses are `256 + 16k + col` for
  `col = 0..15` (each column hit twice, by the two half-warps). That is 16
  consecutive bytes → 4 words → 4 consecutive banks, each word requested by 8
  lanes. With same-word merging this is conflict-free; otherwise it is 8-way
  serialized. Laying B out column-major (`B_s[col][k]`) would make the load
  word-contiguous per lane, at the cost of a transposed global→shared copy;
  this is the first thing to try when banking lands.
* **`matmul_f32`, `A_s[row][k]` load.** Addresses `64·row + 4k` for row ∈
  {0,1}: two distinct words 16 words apart → banks `b` and `b+16`, each
  broadcast to 16 lanes. Conflict-free.
* **`matmul_f32`, `B_s[k][col]` load.** Addresses `0x400 + 64k + 4·col` for
  `col = 0..15` (twice each). 16 consecutive words → banks `b..b+15`, each
  requested by two lanes (broadcast). Conflict-free with broadcast; on a
  non-broadcast banked array this would be 2-way.
* **`softmax` tree reductions.** At stride `s`, only lanes `t < s` are active.
  Each active lane does two LDS (`s[t]`, `s[t+s]`). For `s=32` those are 32
  consecutive words in banks 0..31; each LDS instruction is one lane per bank →
  conflict-free. Smaller strides touch fewer banks. The `STS` likewise writes
  one word per active lane. No conflicts.
* **INT8 byte granularity.** `LDS.S8`/`STS.U8` are real AISA v1 encodings
  (MEM `typ = 1` / `0`), but a banked implementation must decide whether byte
  lanes within one word are served by byte enables. The natural
  one-lane-per-cycle RTL LSU is correct but slow; the emulator is exact.

---

## 5. Numeric tolerances

| Kernel | Compared quantity | Tolerance used in tests | Why |
|---|---|---|---|
| `matmul_i8` | every `C[i][j]`, `CHECKSUM` | exact equality | integer arithmetic fits INT32; sign extension exact |
| `matmul_f32` | every `C[i][j]` | `rel = 1e−6`, `abs = 1e−6` | FFMA chain vs Python FFMA model; committed data exact |
| `relu` | every `Y[i]` | exact equality | integer `MAX` |
| `saxpy_f32` | every `Y[i]` | `rel = 1e−6`, `abs = 1e−6` | one FFMA vs the same FFMA model |
| `softmax_approx` | every `out[i]`, `Σ out` | `abs = 1e−3`, `rel = 1e−3` | degree-6 `exp2` polynomial (2.8e−5 rel) + clamp + binary32 reduction; measured max abs error 9.9e−7 |

The emulator rounds every FP32 result back to binary32 (see
`sw/aurora_asm/README.md`); `FFMA` uses `math.fma` when Python provides it
(3.13+), otherwise `a*b+c`. The test's reference implements the same operation
and rounding, so the FP32 comparisons are tight.

---

## 6. Benchmark: emulator instruction counts

Measured with `PYTHONPATH=sw python3 -m unittest tests.test_ai_kernels`
(`TestBenchmark.test_report`). These are **warp instructions issued** by the
reference emulator (one scheduler step per issue; workgroups run sequentially),
not RTL cycles or hardware throughput. `lane_instructions` counts the sum of
active lanes per issued instruction. "Work" is a defined algorithmic count:
`2·M·N·K` FLOPs for a GEMM (each MAC = 2 FLOPs), 2·N FLOPs for SAXPY, N element
ops for ReLU, and N normalised outputs for softmax. No hardware FLOPS are
derived.

| Kernel | Threads | Warp instr. | Lane instr. | Work | Work / warp instr. |
|---|---:|---:|---:|---:|---:|
| `matmul_i8` | 128 | 1236 | 39296 | 8192 FLOPs (2·16³) | 6.628 |
| `matmul_f32` | 128 | 1208 | 38400 | 8192 FLOPs (2·16³) | 6.781 |
| `relu` | 16 | 17 | 272 | 64 element ops | 3.765 |
| `saxpy_f32` | 32 | 26 | 832 | 128 FLOPs (2·64) | 4.923 |
| `softmax_approx` | 64 | 368 | 9080 | 64 normalised outputs | 0.174 |

Interpretation:

* The GEMMs spend most instructions on address arithmetic, the cooperative
  copy, and the k-loop bookkeeping; the theoretical peak of one MAC per `IMAD`
  or `FFMA` lane-instruction is diluted because each loop iteration also does
  two LDS, three pointer/counter updates, a `SETP` and a branch (8 instructions
  per MAC iteration in this simple schedule). This is exactly the gap an MMA
  unit targets.
* `relu` is near the vector-load limit: 17 warp instructions for 64 elements,
  because one `LDG.128`/`STG.128` moves four elements per lane.
* `softmax` has low "work per instruction" by this metric because the metric
  counts useful outputs, not the 2 tree reductions (each 6 barrier-separated
  steps) and the ~24-instruction exponential (10 setup, 7 coefficient loads,
  6 FFMA, 1 final scale). The barriers are visible: `cycles == instructions` in
  the emulator, so a blocked warp is charged as a scheduler step for the other
  warp.
* The INT8 GEMM is not faster than FP32 in instruction count on this scalar
  SIMT core: AISA v1 has no packed INT8 dot product outside MMA, so both do one
  32-bit `IMAD`/`FFMA` per MAC. The INT8 advantage is memory footprint, not
  instruction count.

Reproduce a single kernel manually:

```sh
mkdir -p build
PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/matmul_i8.s \
    --bin build/matmul_i8.bin --image build/matmul_i8.img --quiet
PYTHONPATH=sw python3 -m aurora_asm.emu build/matmul_i8.bin \
    --block 128,1,1 --load build/matmul_i8.img --dump 0x2000:0x40 --json
```

---

## 7. Mapping to the MMA unit (INT8, FP16 and BF16 implemented, 16×8×16)

AISA v1 already reserves class 6:

| Op | Mnemonic | Shape / types |
|---|---|---|
| 0 | `MMA.M16N8K16` | INT8 → INT32 |
| 1 | `MMA.M16N8K16.F16` | FP16 → FP32 |
| 2 | `MMA.M16N8K16.BF16` | BF16 → FP32 |
| 3 | `MMA.SYNC` | warp-synchronous variant |
| 4 | `WMMA.LOAD` | load matrix fragments from shared |
| 5 | `WMMA.STORE` | store accumulator fragments |

Fragment layout per lane: A = 8 regs, B = 4 regs, C/D = 4 regs (FP32) or 2
(INT32 packed). The K=16 INT8, FP16 and BF16 forms are implemented by the
assembler, emulator, gem5 interpreter and RTL (BF16 shares the FP16 fragment
geometry). The actual
implemented ABI is **lane-linear**, not the row/col layout sketched here:
`ra`/`rb` hold consecutive row-major words per lane and D is 4 × INT32 (no
packed 2-register output). See [`docs/mma.md`](mma.md) §3 for the authoritative
layout and §9 for the limitations.

**Same tiling, new inner loop.** Keep the global→shared copy, the tile layout
and the epilogue; replace the per-thread scalar k-loop with warp-level MMA:

1. **Tile shape.** A warp computes a 16×8 output tile (M=16, N=8, K=16) per
   `MMA.M16N8K16`. A 16×16 output tile is two N-tiles → two MMA instructions
   per warp per K-tile, or two warps each owning one 8-wide N tile.
2. **Fragment staging.** Load A and B fragments from shared with `WMMA.LOAD`
   (or explicit `LDS.64`/paired `LDS` if `WMMA.LOAD` lands later). Store the
   fragments in a swizzled shared layout: XOR the row/column index with
   `((row >> 1) & 7)` (the usual 8-word/lane swizzle) so a 32-lane fragment
   load touches 32 distinct banks. The current row-major byte layout is fine
   for the emulator but will conflict once a real MMA operand loader is used.
3. **Accumulate.** For INT8: `MMA.M16N8K16` with A/B packed four INT8 per
   32-bit register, C/D four INT32 per lane. For FP16: the same shape
   with `.F16`, C FP32 (four regs/lane). For K > 16, loop over K-tiles with
   `MMA.SYNC` and double-buffered `WMMA.LOAD`; for M,N > 16, loop over tiles
   in the same workgroup.
4. **Epilogue.** `WMMA.STORE` (or `STG.128` from unpacked accumulators) writes
   C. INT8 keeps the `ATOM.ADD` checksum; with MMA it can be a single atomic
   per warp on the packed accumulator sum instead of one per output.
5. **INT8 packing.** The ISA's INT8 fragment layout packs four 8-bit values per
   32-bit register and INT32 accumulators two per register. Keeping A/B in
   shared as packed `int32` words (after the global `LDG.128` of 16 bytes)
   avoids byte-granular LDS in the MMA path.
6. **Validation.** Integer results match exactly (the MMA GEMM produces the
   same bits as `matmul_i8.s`); FP16 accumulates into FP32 and is checked
   bit-exactly against `aurora_asm.mma.reference_f16`. See
   `tests/test_mma_model.py` and `docs/mma.md` §10.

**Expected benefit, stated carefully.** On the scalar core an inner iteration
is 8 instructions per MAC (2 LDS + IMAD + 3 pointer/counter + `SETP` +
branch). A 16×8×16 MMA does 2048 MACs per warp instruction. Even with
fragment loads and epilogue, that is an order-of-magnitude reduction in
instruction count for the inner loop; we make no claim about RTL cycles, area
or clocks, which are not modelled.

---

## 8. Mapping to Vulkan compute

The Vulkan ICD and command stream exist (compute + headless graphics); this
section records how the kernels above are exposed or expected to be exposed.
The compute subset runs on the host `RefBackend` and on the RTL through
`SimBackend`; the compiler does not yet emit MMA or atomics, so the mapping
below is still partly a plan.

* **Dispatch geometry.** `vkCmdDispatch(gx,gy,gz)` maps to `grid`; the
  workgroup size (local size) maps to `block` and must satisfy
  `x*y*z <= 128` (AISA v1 limit). The kernels here use 16/32/64/128.
* **Workgroup ID / local ID.** `gl_GlobalInvocationID` is built from
  `S2R %ctaid.*`, `%ntid.*` and `%tid.*`; `gl_WorkGroupID` is `%ctaid.*`.
* **Shared memory.** `shared`/`groupshared` variables become the 32 KiB
  per-workgroup smem region. The layouts in §4 apply directly. `barrier()`
  lowers to `BAR.SYNC`; a memory barrier between shared accesses lowers to
  `MEMBAR.CTA`, between dispatches to `MEMBAR.GPU` + command-stream fence.
* **Buffers / descriptors.** SSBOs and storage images become 64-bit global
  addresses in the kernel argument block; the constant bank (`LDC`) carries
  the ABI header (`grid`, `block`, `args` pointer, `smem_bytes`) plus push
  constants. `gl_NumWorkGroups`/`gl_WorkGroupSize` map to `LDC [0]`/`[0x0c]`.
* **Atomics.** `atomicAdd` lowers to `ATOM.ADD` (device scope). AISA v1
  requires the atomic byte offset to be zero, so the compiler must add the
  offset into the base register; `matmul_i8` already follows this rule for its
  checksum. The standalone RTL implements 32-bit `ATOM`/`RED`/`ATOMS` with all
  eight selectors (`docs/03-memory-model.md` §3.1); the Vulkan compiler subset
  does not emit them yet.
* **Subgroups.** `subgroupAdd`/`subgroupBallot` map to `SHFL`/`VOTE`; the
  softmax reductions are written as shared-memory trees rather than shuffles
  so they work for any workgroup size and are deterministic.
* **Pipelines.** Each kernel becomes a compute pipeline: the SPIR-V entry
   point, local size and descriptor set layout are recorded in a pipeline
   object; the backend emits an AISA image plus a kernel descriptor (code,
   constant bank, `smem_bytes`, `num_gprs`). The reference backend runs that
   image on `aurora_asm.emu`; `SimBackend` runs the compute subset on Verilator.
* **Validation.** Vulkan tests compare against the same Python references used
  here (INT8 exact; FP32/softmax within tolerance). `VK_ERROR_FEATURE_NOT_PRESENT`
  is returned for anything outside this subset (e.g. workgroup > 128 threads,
  more than 32 KiB shared, unimplemented subgroup ops), never silently
  emulated.

A SPIR-V→AISA lowering of `matmul_i8` would keep the exact structure of this
kernel: a workgroup of 128 invocations, A/B copied to `groupshared`, one
`barrier()`, a fixed 16-iteration `k` loop, and storage-buffer stores at the
end. The softmax kernel maps the same way, with two barrier-separated trees. In
other words, the assembly here doubles as an executable specification for the
Vulkan backend.

---

## 9. Limitations discovered while writing the kernels

1. **No divergence / reconvergence.** Every loop bound and branch must be
   warp-uniform; AISA v1 faults on a divergent branch. Data-dependent selection
   must use predicates or `SEL`/`FSEL`. All five kernels are structured around
   constant trip counts.
2. **128-thread workgroup cap.** A 16×16 output tile cannot have one thread per
   element, hence two outputs per thread in both matmul kernels.
3. **Global address pairs must be even.** `LDG/STG` bases are 64-bit pairs in
   `R2n:R2n+1`; an odd base is an assembly error. This constrains register
   allocation more than the 32-GPR budget does.
4. **FP immediates are not supported** in AISA v1.0. All FP constants
   (including `0.0`) are either integer-zero bit patterns or loaded from
   `.data`; the softmax constant pool exists for this reason.
5. **No FP `FDIV` needed, but `FRCP` is used.** `matmul_f32` and `saxpy_f32`
   use only `FADD/FMUL/FFMA`; `softmax_approx` uses `FRCP` for the reciprocal,
   which is the SFU path the ISA defines.
6. **Byte-granular shared memory.** INT8 tiles use `LDS.S8`/`STS.U8`; a banked
   implementation needs byte enables or a word-packing scheme. The current RTL
   LSU is single-ported and serialises lanes, so INT8 shared traffic will be
   the first thing to optimise when banking lands.
7. **Atomics cannot carry an immediate byte offset** (`imm18[2:0]` is the
   selector). The checksum base register must already include the offset; here
   the checksum lives at its own word, so no addition is needed.
8. **MMA covers INT8 and FP16; TEX is absent.** The assembler, emulator, gem5
   model and RTL implement `MMA.M16N8K16` and `MMA.M16N8K16.F16` (the RTL
   FP16 form is a 16-cycle binary32 accumulation chain).  MMA stays gated
   out of the default Verilator system config (the MMA-enabled full top
   exceeds this host's Verilator build budget); the executed RTL evidence is
   the standalone bench plus `tests/test_mma_model.py`, and
   `tests/run_mma_f16_sim.py` is the system differential (the default build
   runs the 128/64-bit staging and wide fault cases; the FP16 GEMM needs the
   opt-in MMA top).  `TEX` is still rejected by the toolchain/RTL, so texture
   mapping is a plan.
9. **Emulator instruction counts are not performance.** Workgroups run
   sequentially and there is no cache/latency model; `cycles` equals scheduler
   steps. The benchmark numbers must not be read as hardware throughput.
10. **Shared-memory banking is not modelled anywhere yet.** The architecture
    document's "16 banks of 2 KiB" wording and the RTL's single-ported word
    array are not a conventional bank array; §4 states the assumption used for
    conflict analysis and flags the discrepancy.
11. **The softmax path is an approximation.** It is numerically stable
    (max-subtracted) and bounded (clamp at −16), but it is not bit-exact
    `exp`: users needing correctly-rounded softmax should plan for a dedicated
    exponential instruction (AISA v1 has no `EX2`; today's SFU only provides
    `FRCP`/`FRSQ`) or a larger polynomial; the 2.8e−5 relative `exp2` error is
    the documented design point.
12. **`matmul_gen` patches a fixed 16×16 tile.** The kernels hard-code the
    16×16×16 shape; arbitrary shapes are supported by zero-padding into the
    tile (tested for 8×8×8). A general-shape kernel needs the outer tile loop
    described in §3.1.
