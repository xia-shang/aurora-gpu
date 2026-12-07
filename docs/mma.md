# Aurora warp MMA (`MMA.M16N8K16`)

Status: **implemented and system-verified at the 16×16×16 K=16 level** for three
forms — INT8 → INT32, FP16 → FP32 and BF16 → FP32: assembler, disassembler,
reference emulator, the native gem5 AISA interpreter, and a synthesizable RTL
`MMAUnit` integrated into `SIMTCore`. The FP16 and BF16 RTL datapaths are
16-step binary32 accumulator chains (§6/§6.1/§7), and the 128/64-bit
shared-memory staging widths used by cooperative-matrix lowering are
implemented in the LSU (§7.1). The opt-in MMA-enabled Verilator system model
(`AURORA_MMA_SIM=1`, 1 CU × 2 warps, `--output-split 2000`, one compile job)
builds under the 28 GB cap and runs the INT8/FP16 GEMM kernels and the
cooperative-matrix staging shape against the emulator word-for-word (§8), and
the same differential now includes the BF16 GEMM kernel. The default
Verilator config stays MMA-free. This is the **G5 foundation, not the complete
G5 tensor architecture**: FP8/TF32/INT4, `ldmatrix`/swizzle, async copies and
multi-warp `MMA.SYNC` are open. See
[`13-real-gpu-roadmap.md` G5](13-real-gpu-roadmap.md#g5--computetensor-and-llm)
and [`14-verification-plan.md`](14-verification-plan.md).

| Layer | INT8 `MMA.M16N8K16` | FP16 `MMA.M16N8K16.F16` | BF16 `MMA.M16N8K16.BF16` |
|---|---|---|---|
| Assembler / disassembler | yes | yes | yes |
| Reference emulator | yes (exact integer) | yes (binary32 accumulator) | yes (binary32 accumulator) |
| gem5 AISA interpreter | yes (`mma_f16` covers ops 0/1) | yes | yes (`mma_bf16` golden vector) |
| RTL `MMAUnit` | yes (2-stage, combinational dot tree) | yes (16-step FP32 chain) | yes (16-step FP32 chain, exact widening) |
| `SIMTCore` integration | yes (`ra/rb/rc/rd` bases) | yes (same fragment ABI) | yes (same fragment ABI) |
| Kernel test | `tests/programs/gemm_mma.s` | `.../tests/programs/gemm_mma_f16.s` | `.../tests/programs/gemm_mma_bf16.s` |
| RTL test | standalone Verilator bench + random vectors | directed + random vectors | directed + random + subnormal/Inf/NaN vectors |
| System test | `gemm_mma.s` + `coopmat_gemm_int8.s` (RTL vs emulator) | `gemm_mma_f16.s` + `coopmat_gemm_f16.s` (RTL vs emulator) | `gemm_mma_bf16.s` (opt-in `--mma`, RTL vs emulator) |

The system-test rows execute on the opt-in MMA-enabled full top
(`AURORA_MMA_SIM=1`) through `tests/run_mma_f16_sim.py --mma` and
`tests/run_g5_mma_system.sh`: the `smem_wide` case, the four wide fault cases,
the plain fragment-ABI GEMMs and the Vulkan RefBackend cooperative-matrix
staging shape. The default build still runs `smem_wide` and the fault cases
and reports the MMA cases as SKIP, so the default C++ build stays bounded.

The opcodes are AISA class 6 (`CLS_MMA`), op 0, op 1 and op 2, as reserved in
`docs/01-isa.md` §10.  The single source of truth for the layout is
[`sw/aurora_asm/mma.py`](../sw/aurora_asm/mma.py); the RTL mirrors it in
[`hw/src/main/scala/aurora/MMA.scala`](../hw/src/main/scala/aurora/MMA.scala).

---

## 1. Instruction form

```
MMA.M16N8K16       rd, ra, rb, rc     ; D = C + A * B, INT8  -> INT32
MMA.M16N8K16.F16   rd, ra, rb, rc     ; D = C + A * B, FP16  -> FP32
MMA.M16N8K16.BF16  rd, ra, rb, rc     ; D = C + A * B, BF16  -> FP32
```

All four operands are per-lane GPR **base** registers; the warp-wide fragments
live in the lane register blocks that start at each base:

| Operand | Fragment | Base | Reserved window | K=16 INT8 registers read | K=16 FP16/BF16 registers read |
|---|---|---|---|---|---|
| `ra` | A (M×K) | register number | 8 regs (`ra..ra+7`) | `ra`, `ra+1` | `ra..ra+3` |
| `rb` | B (K×N) | register number | 4 regs (`rb..rb+3`) | `rb` | `rb`, `rb+1` |
| `rc` | C accumulator | register number | 4 regs (`rc..rc+3`) | `rc..rc+3` | `rc..rc+3` |
| `rd` | D result | register number | 4 regs (`rd..rd+3`) | `rd..rd+3` | `rd..rd+3` |

Windows must fit in the register file, i.e. `ra + 8 <= 32`, `rb + 4 <= 32`,
`rc + 4 <= 32`, `rd + 4 <= 32`; otherwise the instruction faults
(`ILLEGAL_INSTRUCTION`).  The uniform-register bits are not defined for MMA
fragments and also fault.  `rd` may equal `rc` (accumulate in place); `rd = 0`
follows the usual rule that writes to `R0` are discarded.

The 8-register A window and 4-register B window come from the ISA text.  The
K=16 shapes only *read* the subset listed above; the remaining window
registers are ordinary registers the instruction ignores.  They are reserved so
a future larger-K encoding (`M16N8K32/K64` INT8, `K32` FP16) can reuse the
same bases without changing the ABI.

The `.F16` and `.BF16` forms share one fragment geometry: the same 4/2/4/4
register counts, the same lane-linear stream and the same `typ`-tagged
16-bit-per-element packing.  Only the numeric interpretation of the 16-bit
patterns differs (§6, §6.1).  The opcode is the selector: op 1 = FP16,
op 2 = BF16.  The `typ` field is set to `TYP_F16`/`TYP_BF16` by the assembler
for documentation and disassembly, but the interpreters select the datapath
from the opcode alone.

---

## 2. Matrix geometry

```
             K = 16                        N = 8
        +----------------+          +--------------+
   M=16 |       A        |   K=16   |      B       |      C, D: M x N
        |    16 x 16     |          |   16 x 8     |      16 x 8
        +----------------+          +--------------+
```

* A is row-major `A[r][k]`, r ∈ [0,16), k ∈ [0,16).
* B is row-major `B[k][j]`, k ∈ [0,16), j ∈ [0,8).
* C and D are row-major `D[r][j]`, r ∈ [0,16), j ∈ [0,8).
* `D[r][j] = C[r][j] + Σ_k A[r][k] · B[k][j]`.

The interpreter treats A and B as signed (`INT8`) and C/D as signed 32-bit
integers (`INT32`).  FP16 values are IEEE-754 binary16 bit patterns and C/D are
binary32 bit patterns.  BF16 values are bfloat16 bit patterns (the high 16
bits of a binary32 word) and C/D are binary32 bit patterns.

---

## 3. Fragment layout (lane-linear)

The layout is deliberately simple: each operand's row-major byte stream is
chopped into 32 equal pieces, one per lane, and each piece is packed into
consecutive 32-bit registers (four INT8 bytes, or two FP16 values per
register, little-endian).  Lane `l` owns row `l/2` of every matrix, and the
low/high half of the row as selected by `l % 2`.

```
A (16 x 16 INT8, 64 words)                B (16 x 8 INT8, 32 words)
lane 0: A[0][0..7]   -> ra+0, ra+1        lane 0: B[0][0..3]   -> rb
lane 1: A[0][8..15]  -> ra+0, ra+1        lane 1: B[0][4..7]   -> rb
lane 2: A[1][0..7]   -> ra+0, ra+1        lane 2: B[1][0..3]   -> rb
lane 3: A[1][8..15]  -> ra+0, ra+1        lane 3: B[1][4..7]   -> rb
...                                       ...
lane 30: A[15][0..7]                      lane 30: B[15][0..3]
lane 31: A[15][8..15]                     lane 31: B[15][4..7]

C/D (16 x 8 INT32, 128 words)
lane 0: D[0][0..3]  -> rc+0..rc+3 / rd+0..rd+3
lane 1: D[0][4..7]
lane 2: D[1][0..3]
lane 3: D[1][4..7]
...
lane 31: D[15][4..7]
```

Element-level formulas (`l` = lane id, words are 32-bit little-endian):

| Element | Located in lane | Register offset | Byte / half |
|---|---|---|---|
| `A[r][k]` | `l = 2r + ⌊k/8⌋` | `⌊(k mod 8)/4⌋` | byte `k mod 4` |
| `B[k][j]` | `l = 2k + ⌊j/4⌋` | `0` | byte `j mod 4` |
| `D[r][j]` | `l = 2r + ⌊j/4⌋` | `j mod 4` | — (whole word) |

FP16 is the same stream with two half values per word:

| Element | Located in lane | Register offset | Half |
|---|---|---|---|
| `A[r][k]` | `l = 2r + ⌊k/8⌋` | `⌊(k mod 8)/2⌋` | `k mod 2` |
| `B[k][j]` | `l = 2k + ⌊j/4⌋` | `⌊(j mod 4)/2⌋` | `j mod 2` |
| `C/D[r][j]` | `l = 2r + ⌊j/4⌋` | `j mod 4` | binary32 word |

BF16 uses exactly the FP16 table: two 16-bit bfloat16 patterns per word, low
half first, A 4 words/lane and B 2 words/lane.  Nothing in the fragment layout
depends on the numeric format, so a kernel can stage FP16 and BF16 fragments
with the same `LDS.128`/`LDS.64` sequence.

Why this layout: a fragment load/store is a plain `LDS`/`LDG` of consecutive
words at a lane-computed address, with no byte permutes, no transposes and no
shared-memory bank swizzle.  The cost is that each lane only sees part of the
matrix; the MMA unit reads the whole warp's register file through its operand
ports, which is a wire-level crossbar, not a runtime cost.

---

## 4. Software staging recipe

For the common tiled kernel (A and B staged in row-major shared memory):

```asm
S2R R1, %laneid          ; t
SHL R2, R1, 3            ; A word offset = 8*t bytes
LDS R4, [R2+0]           ; A fragment lo word
LDS R5, [R2+4]           ; A fragment hi word

AND R3, R1, 1
SHL R3, R3, 2            ; 4*(t%2)
ISUB R11, R2, R3         ; 8*t - 4*(t%2)
IADD R11, R11, 256       ; + B_s base
LDS R12, [R11+0]         ; B fragment for N tile 0
MMA.M16N8K16 R20, R4, R12, R20
```

`tests/programs/gemm_mma.s` is the full example: one 32-thread warp stages the
whole 16×16 A and B tiles to shared memory, issues **two** MMA instructions
(one per 8-wide N tile) into two accumulator blocks, and writes C with four
32-bit stores per lane.  It is 53 warp instructions for 16×16×16 (the scalar
`matmul_i8.s` needs 1236) and produces bit-identical INT32 results.

Note that `rc`/`rd` blocks for different N tiles must be distinct: reusing one
accumulator block across tiles overwrites the earlier tile's result before the
epilogue runs.

---

## 5. INT8 semantics

* A and B bytes are two's-complement signed 8-bit integers.
* The dot product is exact (no saturation, no rounding):
  `Σ_{k=0..15} A[r][k]·B[k][j]` is at most `16 · 128 · 128 = 262144` in
  magnitude, well inside the 32-bit accumulator.
* `D = (C + dot) mod 2^32`; the result is written as the raw two's-complement
  bit pattern.  The reference emulator and the RTL produce identical bits.
* There is no packed INT8 output form: D is always four INT32 registers per
  lane.  (The ISA text's "2 packed" output variant is not implemented.)

---

## 6. FP16 semantics (reference emulator, gem5 and RTL)

`MMA.M16N8K16.F16` converts each half to binary32, multiplies, and accumulates
in binary32:

```
acc = f32(C[r][j])
for k in 0..15:
    acc = f32(acc + f16(A[r][k]) * f16(B[k][j]))   # product exact in f64
D[r][j] = bits(acc)
```

* The product of two FP16 values is exact in binary64 (11×11-bit significand),
  so the only rounding is the binary32 accumulation, in `k` order.
* This is **not** a K-wide tensor-core accumulator: there is one binary32
  round per `k` step, not one round for the whole dot product.
  `aurora_asm.mma.reference_f16` is the golden model.
* The gem5 interpreter mirrors the emulator instruction for instruction
  (exact half→float conversion, binary64 product/sum intermediate, binary32
  round per step), so the arch gate checks the FP16 op against the same
  reference as the assembler tests.
* The RTL converts each half to binary32 exactly and uses an FP32
  multiply/accumulate step.  Every FP16×FP16 product has a 22-bit significand
  and is therefore exact in binary32: rounding the product is a no-op.  The
  remaining sum is rounded once to binary32 in both implementations (the
  emulator's binary64 intermediate only matters when the exact sum needs more
  than 53 bits, which requires the product to sit >2^29 below the accumulator,
  where it is far below the binary32 rounding position and cannot change the
  result).  Directed and random differential tests lock this down (§10).
* FP16 subnormal inputs are converted exactly (half 2^-24 becomes a normal
  binary32); `FP16ToFP32` has a directed subnormal/Inf regression test.
* Infinities propagate correctly.  NaN *payloads and sign* are not part of
  the contract: the RTL and gem5 canonicalise every NaN result to
  `0x7fc00000` (`FPUtil.qNaN`), while the Python reference inherits the host
  IEEE arithmetic's NaN sign (for example `-Inf * 0` can be a negative NaN).
  NaN-producing operations are therefore excluded from the bit-exact
  differential; the random suites use finite inputs.

## 6.1 BF16 semantics (`MMA.M16N8K16.BF16`, op 2)

BF16 is a drop-in replacement for the FP16 form at the fragment and
accumulator level: same 16×16 A, 16×8 B, 16×8 binary32 C/D, same lane-linear
ABI, same 16-step accumulation.  The reference contract is:

```
acc = f32(C[r][j])
for k in 0..15:
    acc = f32(acc + f32(bf16_to_f32(A[r][k]) * bf16_to_f32(B[k][j])))
D[r][j] = bits(acc)
```

* **Input widening is exact and rounding-free.**  bfloat16 is the high half of
  a binary32 word, so `bf16_to_f32(bits) = bits << 16`.  This is exact for
  normals, subnormals (`bits < 0x0080` becomes a binary32 subnormal, never
  normal after rounding), infinities and NaN payloads.  There is no input
  conversion precision loss of any kind, and no rounding mode applies.
* **Mul-then-add, not FMA.**  Two 8-bit significands multiply to at most 16
  bits, so a BF16 product is exact in binary32 *when it is in range*.  Unlike
  FP16 (whose products cannot leave the binary32 range), a BF16 product can:
  `2^-130 × 2^-130` underflows to a signed zero and `2^120 × 2^120` overflows
  to infinity.  The contract therefore rounds the product to binary32 (RNE)
  first and *then* adds it to the binary32 accumulator (RNE).  The RTL is
  literally a separate `FP32Mul` and `FP32Add`, and the reference emulator
  and gem5 model round the product before the addition.  This is the one
  place the BF16 contract differs from the FP16 wording above.
* **One binary32 round per k step.**  Like FP16 this is not a K-wide
  tensor-core accumulator; the running sum is rounded to nearest-even after
  every addition, in k order.  `aurora_asm.mma.reference_bf16` is the golden
  model and `MMA.M16N8K16.BF16` is its only RTL implementation.  A zero
  result follows IEEE-754: an exact cancellation or `(+0) + (-0)` is `+0`,
  while `(-0) + (-0)` keeps the negative sign (the shared `FP32Add` now
  preserves that sign; before it always returned `+0`).
* **Special values.**  BF16 subnormals and infinities propagate exactly
  through the widening, multiply and add; a directed RTL test feeds
  subnormal-only and ±Inf matrices.  NaN results follow the FP16 contract:
  the RTL and gem5 canonicalise every NaN result to `0x7fc00000`, while the
  Python reference inherits host NaN sign/payload.  NaN-producing operations
  are excluded from the bit-exact differential; the RTL test asserts the
  canonical `0x7fc00000` for NaN inputs instead of comparing payloads.
* **Opcode assignment.**  Op 2 is BF16.  Earlier ISA text reserved op 2 for
  `MMA.M16N8K8.TF32`; that shape is unimplemented and now has no assigned
  opcode.  Op 3 remains `MMA.SYNC`, op 4/5 remain `WMMA.LOAD`/`WMMA.STORE`,
  and all three are rejected by the emulator, gem5 and `SIMTCore`.

`sw/aurora_asm/mma.py` exposes `pack_bf16_a/b`, `unpack_bf16_a/b`,
`bf16_mma` and `reference_bf16`; they share the FP16 fragment code and differ
only in the conversion helper.

---

## 7. RTL implementation

`hw/src/main/scala/aurora/MMA.scala`:

* `MMAUnit(lanes = 32)` — warp-wide, non-pipelined.
  * Inputs: `a` (`32 × 8` words), `b` (`32 × 4`), `c` (`32 × 4`), `op`, `start`.
  * Outputs: `d` (`32 × 4`), `done`, `supported`.
  * `start` is a one-cycle pulse.  The unit samples `op` and the fragments on
    that edge (`busy <= 1`), and asserts `done` for one cycle with the
    registered result on `d`.  Consecutive MMAs are not pipelined: the next
    `start` must wait for `done`.
  * `supported` is high for op 0, op 1 and op 2; the reserved class-6
    opcodes are rejected by `SIMTCore` before `start` (clean
    `ILLEGAL_INSTRUCTION`).
* INT8 datapath: per output element `(r,j)` a parameterised dot-product tree
  (`MMADot.int8Dot`) of 16 signed 8×8 multipliers and a balanced 4-level
  `+&` adder tree, plus the C accumulator.  128 output elements per warp =
  2048 multipliers.  All operand extraction indices are compile-time
  constants, so the fragment layout costs no runtime muxing beyond the
  register-file read ports.  Latency: `start` edge → next cycle `done`.
* FP16/BF16 datapath: on `start` the unit demuxes the A (4 words/lane) and B
  (2 words/lane) fragments into 16×16 / 16×8 narrow-float matrices and latches
  the C matrix.  It then walks `k = 0..15`, one step per cycle: 16 A values
  and 8 B values are widened to binary32, 128 `FP32Mul` instances form exact
  products, and 128 `FP32Add` instances add them to the 128 live binary32
  accumulators.  On the last step the accumulators are written to the D lanes.
  Latency: 16 cycles after the `start` edge.  The widening is
  `FP16ToFP32` (new in `FPU.scala`; exact, subnormal-aware) for op 1 and
  `Cat(bits, 0.U(16.W))` for op 2 (exact by construction).  Both forms share
  the same mul/add chain and the same 16-cycle schedule.
* The FP16 chain exposed a rounding bug in the shared `FP32Add`: for
  oppositely-signed operands the bits dropped while aligning the smaller
  significand were fed to the sticky bit without borrowing one from the
  guard-bit position, which could round a tie up by one ULP.  `FP32Add` now
  borrows one in the subtract path; this fixed the MMA differential and is
  also the correct IEEE-754 RNE behaviour for `FADD`/`FFMA`.
* The BF16 chain exposed a subnormal-input bug in the shared `FP32Mul`.  It
  assumed both 24-bit significands were normalized (implicit bit set), which
  held for FP16 MMA because every FP16 subnormal widens to a *normal*
  binary32 value.  BF16 subnormals, by contrast, widen to binary32
  subnormals, so the product's MSB can sit well below bit 46 and the old
  fixed-position exponent/rounding was wrong.  `FP32Mul` now left-normalizes
  the 48-bit product (`msb` from `PriorityEncoder(Reverse(prod))`) and
  subtracts that shift from the exponent before the existing subnormal-output
  path.  For two normal operands the shift is zero, so the change is
  bit-identical for the FP16 path; the standalone BF16 subnormal vector
  covers it.

`SIMTCore` integration (`hw/src/main/scala/aurora/SIMTCore.scala`):

* New scheduler state `sMma` (the state machine is now
  `sIdle → sFetch → sExec → {sMem, sMma} → sIdle`).
* In `sExec`, class 6 checks the opcode, the four register windows and the
  uniform bits, then enters `sMma`.  It does not retire the PC in `sExec`.
* In `sMma`, cycle 1 pulses `start`; the state machine waits for `done`
  (1 cycle for INT8, 16 for FP16/BF16), writes `rd..rd+3` for every lane in
  the execution mask, advances the PC by 8 and returns to `sIdle`.  The warp
  stalls the whole core for those cycles; there is no per-warp overlap.
* Faults: unsupported MMA opcode, out-of-range register window, uniform base
  register, or a warp with fewer than 32 lanes all raise
  `ILLEGAL_INSTRUCTION` (`faultCode = 1`) and deactivate the warp cleanly.

The emulator executes one MMA in one scheduler step (it is a functional
model), so `Result.instructions` counts it like any other instruction.

### 7.1 128/64-bit shared-memory staging (`LDS.128`/`STS.128`)

Cooperative-matrix staging needs 16-byte per-lane moves: an A fragment is
four registers, a B fragment two.  `docs/01-isa.md` §6 defines `typ=7` as a
16-byte access (four consecutive registers per lane) and `typ=6` as 8 bytes
(an even register pair); `LDS.128`/`STS.128` are the `.128` forms of the
ordinary shared-memory opcodes, and `LDS.64`/`STS.64` are opcodes 18/19.
The reference emulator and the gem5 interpreter already implemented these
widths; the RTL LSU first raised `ILLEGAL_INSTRUCTION` for `typ` 6/7 and now
implements them in `SIMTCore`'s `sMem` state machine:

* A wide access is split into naturally aligned 32-bit word transactions,
  one per cycle, walking `memWord = 0..words-1` for the current lane.  The
  shared-memory port therefore stays a single 32-bit Read/Write port; the L1D
  path sees the same per-lane word requests as four ordinary loads/stores.
* Loads write the four (or two) destination registers per lane when the last
  word returns; stores read the source quad/pair into `memStoreW` at decode
  time.  Writes to `R0` are discarded individually, matching the emulator.
* The dedicated 64-bit shared opcodes 18 (`LDS.64`) and 19 (`STS.64`) decode
  through the same path as the `.U64` type suffix.  (The first integrated
  revision omitted 18/19 from the memory-opcode set, so a `STS.64` raised
  `ILLEGAL_INSTRUCTION` before any result was written, and narrow store data
  was latched one instruction late by reading the `memStoreW` register back
  at decode.  Both are fixed.)
* Windows and alignment are checked at decode: `rd+3 ≤ 31` (128-bit load),
  `rb+3 ≤ 31` (128-bit store), an even pair for 64-bit, and the address must
  be 8/16-byte aligned.  Violations raise `ILLEGAL_INSTRUCTION` or
  `MISALIGNED_ACCESS` (code 2), matching the emulator.
* The lane coalescer only groups 4-byte, 4-byte-aligned, per-line accesses
  (`docs/03-memory-model.md` §3.2); wide accesses fall back to the serialised
  one-lane-per-request path.  There is no line-mode request for `typ` 6/7.
* Wide accesses work for global (`LDG`/`STG`), shared (`LDS`/`STS`) and
  constant (`LDC`) spaces; global wide accesses still translate one base
  address per word through the MMU when `useMmu` is set (a 16-byte aligned
  access cannot cross a 4 KiB page).

---

## 8. Building and testing

Python model + emulator + assembler (always available):

```sh
source scripts/env.sh
PYTHONPATH=sw python3 -m unittest tests.test_mma_model
PYTHONPATH=sw python3 -m unittest discover -s tests        # whole suite
```

Standalone RTL bench (Verilator, no full-GPU simulation):

```sh
source scripts/env.sh
scripts/sbt.sh hw "runMain aurora.MMAUnitGen build/rtl-mma"   # hw/build/rtl-mma
verilator --cc --exe --build -O2 -j 8 --top-module MMAUnit \
    -Mdir build/mma_obj -o mma_sim -Wno-fatal -Wno-WIDTH \
    -Wno-UNOPTFLAT -Wno-UNUSEDSIGNAL \
    hw/build/rtl-mma/MMAUnit.sv sim/mma_main.cpp
PYTHONPATH=sw python3 -m unittest tests.test_mma_model.TestRtlStandalone
```

`sim/mma_main.cpp` reads vectors on stdin (op, then the 32×8 A, 32×4 B and
32×4 C words in hex) and prints `supported done` plus 32×4 D words per vector.
`tests/test_mma_model.py` generates directed and random vectors with
`aurora_asm.mma`, drives the binary, and compares bit-exactly.  If the binary
is absent (or `AURORA_MMA_SIM` points elsewhere) those tests skip.

gem5 architecture gate (the mandatory ISA gate; see `docs/10-gem5.md`).  The
`mma_f16` vector is
[`thirdparty/aurora-gem5/tests/programs/gemm_mma_f16.s`](../thirdparty/aurora-gem5/tests/programs/gemm_mma_f16.s)
and the BF16 vector is
[`.../gemm_mma_bf16.s`](../thirdparty/aurora-gem5/tests/programs/gemm_mma_bf16.s):

```sh
thirdparty/aurora-gem5/tests/run_arch_gate.sh
# ... GATE PASS mma_f16 / GATE PASS mma_bf16 / GATE PASS all 0x21 vectors
```

Executed for this revision: **`GATE PASS all 0x21 vectors`** (33 vectors,
including `GATE PASS mma_f16` and `GATE PASS mma_bf16`; gem5 `simInsts`
377,242).  The BF16 interpreter change is one translation unit plus a relink,
and the gate was run on the rebuilt native model before the RTL work was
accepted.

Full-system RTL elaboration:

```sh
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"    # hw/build/rtl
scripts/build_sim.sh                                       # build/obj_dir/aurora_sim
```

MMA-enabled system model (opt-in, serial, 28 GB cap). The default build is
unchanged and MMA-free:

```sh
# 1 CU x 2 warps, build/rtl-mma + build/obj_dir_mma/aurora_sim_mma,
# --output-split 2000, -O0, JOBS=1 (the G3 scheduler requires >= 2 warps,
# so 2 is the smallest MMA-enabled system model; the kernels use one warp)
AURORA_MMA_SIM=1 JOBS=1 scripts/build_sim.sh
tests/run_g5_mma_system.sh
```

Measured on this host (30 GB RAM, 28 GB address-space cap, one compile job):
elaboration 255 s and a 121 MB `AuroraTop.sv` (default: 74 MB); Verilator
1080 s to emit 241 MB of C++ in 372 files and link a 29.8 MB
`aurora_sim_mma`; peak observed RSS for the build process tree 9.6 GiB;
`build/obj_dir_mma` 553 MB. The MMA tree still produces one 152 MB root
translation unit, which is what `--output-split 2000` cannot break up; `-O0`
is what makes it compile inside the cap (the older `-O1`/split-20000 path
previously exceeded it). `tests/run_g5_mma_system.sh` runs the nine simulator
launches in about 86 s.

On the BF16 revision the same command elaborated a 137.7 MB `AuroraTop.sv`
(the shared FP32Mul/FP32Add changes grow the MMA tree) and Verilator 5.032
`-O0` finished in 1,009 s, emitting 217 MB in 867 C++ files and a 42 MB
`aurora_sim_mma` (`build/obj_dir_mma` 591 MB), inside the 28 GB cap.
`tests/run_g5_mma_system.sh` ran the ten simulator launches (the extra one is
`gemm_mma_bf16`) in about 130 s.

RTL/emulator system differential (`tests/run_mma_f16_sim.py`): it assembles
`tests/programs/smem_wide.s` (pure 128/64-bit shared staging with cross-lane
rotation reads) and, with `--mma`, `gemm_mma_f16.s` (FP16 MMA + 128/64-bit
global→shared staging), `gemm_mma_bf16.s` (BF16 MMA, same staging shape),
`gemm_mma.s` (INT8 MMA), and the two
`coopmat_gemm_*.s` cooperative-matrix staging kernels. It runs the reference
emulator and `aurora_sim` on the same flat image and requires the
0x1000..0x25ff region to match word for word; the cooperative-matrix golden
checks also re-derive the result from the A/B data with `aurora_asm.mma`. It
also runs four negative `tests/programs/wide_*.s` kernels (a misaligned
128-bit global load, a misaligned 64-bit shared load, and a 128-bit
load/store register-window overflow) and requires the RTL fault code to equal
the emulator's:

```sh
python3 tests/run_mma_f16_sim.py          # wide-staging case on the default build
python3 tests/run_mma_f16_sim.py --mma    # needs an opt-in MMA-enabled top
```

Executed evidence on the opt-in MMA-enabled model (`tests/run_g5_mma_system.sh`,
1 CU × 2 warps, all 0x1000..0x25ff dumps word-exact against the emulator):

| Kernel | RTL cycles | Emulator cycles | RTL issued | RTL MMA ops |
|---|---|---|---|---|
| `gemm_mma_f16.s` (FP16, `LDG/STS/LDS.128`, `STG.128`) | 5,112 | 40 | 40 | 2 |
| `gemm_mma_bf16.s` (BF16, same staging shape) | 5,112 | 40 | 40 | 2 |
| `gemm_mma.s` (INT8, 32-bit staging) | 3,064 | 53 | 53 | 2 |
| `coopmat_gemm_f16.s` (FP16, 1 KiB slot tiles, `LDS.128`/`STS.128`) | 7,160 | 144 | 144 | 2 |
| `coopmat_gemm_int8.s` (INT8, 1 KiB slot tiles, `LDS.128`/`STS.128`) | 7,160 | 143 | 143 | 2 |

The cycle counts are functional bring-up measurements for one 16×16×16 tile,
not throughput or FLOPS claims; the RTL stalls the core for the whole MMA
(1 cycle INT8, 16 cycles FP16) and the emulator is functional. The default
`Generator` sim config still keeps `useMMA=false`; `AURORA_MMA_SIM=1` is the
only opt-in. The default model also needs `scripts/build_sim.sh`'s
`--output-split`/`-CFLAGS -O0` flags: without them a single root translation
unit grew past 21.6 GB and was killed under the 28 GB cap.

The default-build wide differential passes: `smem_wide.s` matches the
emulator word for word (C at 0x2000 and D at 0x2400, lane rotations
included), and the four fault kernels report codes 2/2/1/1 like the
emulator.  The first integrated revision failed here: its LSU knew `typ`
6/7 on the ordinary opcodes but not the dedicated `LDS.64`/`STS.64` opcodes
18/19, so `smem_wide.s` raised fault 1 at the `STS.64` at PC 0x70 and never
reached C.  The 128-bit half of the same kernel was already word-exact
(128 words, 128 `STG.128` writes).  Section 7.1 records the fix, which also
restores combinational narrow-store data.

---

## 9. Limitations and non-goals

* **No FP8/TF32/INT4 and no other tensor shapes beyond `M16N8K16`.**  FP8 and
  INT4 need scaling, packing and (for FP8) saturation rules; TF32 has no
  assigned class-6 opcode now that op 2 carries BF16.  None are advertised.
* **FP16 is sequential, not a tensor core.**  The 16-step chain is a
  correctness-oriented model: 16 cycles per MMA, 128 parallel FP32 adders and
  128 multipliers instantiated.  There is no pipelining, no multi-warp
  overlap, no sparse tensor support and no clock/area or FLOPS claim.
* **No `MMA.SYNC`, `WMMA.LOAD`, `WMMA.STORE`.**  They decode to the reserved
  class-6 opcodes 3/4/5 and fault.  `MMA.M16N8K8.TF32` has no opcode.
* **No packed INT8 destination.**  D is 4 × INT32 per lane.
* **No sparse/packed operand compression, no shared-memory swizzle or
  `ldmatrix`, no async copy (`LDGSTS`).**  Staging is explicit `LDS`/`LDG`;
  the 128/64-bit staging widths exist (§7.1) but are still one 32-bit word
  per cycle on a single-ported shared array, so bank conflicts/swizzle are a
  future memory-system item.
* **Warp-wide only.**  A partial warp (< 32 lanes) faults; predication only
  gates the D writeback, the fragments are read from all 32 lanes.
* **No multi-warp cooperation.**  `MMA.SYNC`/`WMMA.*` would provide the
  double-buffered tile pipeline; kernels must stage tiles themselves.
* **Combinational area.**  The INT8 dot tree is fully parallel (2048
  multipliers) and not pipelined; it is sized for correctness and simulation,
  not for a clock/area target.  There are no timing or FLOPS claims.
* The 8/4-register A/B windows are only partially read by the K=16 shapes;
  software that wants to survive a future larger-K encoding should keep the
  whole window free.

---

## 10. Verification matrix

| Check | Where | Result |
|---|---|---|
| Layout pack/unpack round-trip, directed lane ownership | `TestFragmentLayout` | pass |
| BF16 shares the FP16 fragment ABI (identical pack stream) | `TestFragmentLayout` | pass |
| INT8 model vs matrix reference, directed + 50 random, sign extremes, nonzero C | `TestArithmeticModel` | pass |
| FP16 model vs matrix reference, directed + 25 random | `TestArithmeticModel` | pass |
| BF16 model vs matrix reference, directed + 25 random | `TestArithmeticModel` | pass |
| Encode/decode/disasm of all three mnemonics, opcode metadata | `TestMmaEncoding` | pass |
| Emulator single-MMA fragments, INT8 + FP16 + BF16, random | `TestEmulatorSingleMma` | pass |
| Emulator faults: reserved op 3 (`MMA.SYNC`), register window, partial warp, predication | `TestEmulatorSingleMma` | pass |
| `gemm_mma.s` default image + 8 random + sign extremes vs Python | `TestGemmMmaKernel` | pass |
| `gemm_mma_bf16.s` vs `reference_bf16` + documented values/guards | `TestGemmMmaBf16Kernel` | pass |
| gem5 AISA interpreter vs the `mma_f16` and `mma_bf16` golden vectors (INT8/FP16/BF16 path, 128/64-bit staging) | `run_arch_gate.sh` | **GATE PASS all 33 vectors (0x21)** |
| Standalone RTL `MMAUnit` INT8 directed + 16 random vectors vs model | `TestRtlStandalone` | pass |
| Standalone RTL `MMAUnit` FP16 directed (identity) + 12 random vectors (random C) vs `reference_f16` | `TestRtlStandalone` | pass |
| Standalone RTL FP16 subnormal-input + Inf propagation (exact conversion, no NaN sign comparison) | `TestRtlStandalone` | pass |
| Standalone RTL `MMAUnit` BF16 directed (identity) + 12 random vectors (random C) vs `reference_bf16` | `TestRtlStandalone` | pass |
| Standalone RTL BF16 subnormal operands (directed + random subnormal products), Inf propagation + canonical NaN (`0x7fc00000`) | `TestRtlStandalone` | pass |
| RTL system: `smem_wide.s` vs emulator, word-exact (default build) | `tests/run_mma_f16_sim.py` | **PASS** (1408 words, C 0x2000 and D 0x2400) |
| RTL system: wide fault codes vs emulator (4 misaligned/window kernels) | `tests/run_mma_f16_sim.py` | **PASS** (codes 2/2/1/1) |
| RTL system: `gemm_mma_f16.s` vs emulator, word-exact (opt-in `--mma`) | `tests/run_mma_f16_sim.py --mma` | **PASS** (5,112 cycles, 2 MMA ops, 40 issued) |
| RTL system: `gemm_mma_bf16.s` vs emulator, word-exact (opt-in `--mma`) | `tests/run_mma_f16_sim.py --mma` | **PASS** (5,112 cycles, 2 MMA ops, 40 issued) |
| RTL system: `gemm_mma.s` INT8 vs emulator (opt-in `--mma`) | `tests/run_mma_f16_sim.py --mma` | **PASS** (3,064 cycles, 2 MMA ops, 53 issued) |
| RTL system: cooperative-matrix INT8/FP16 staging shape vs emulator + CPU reference | `tests/run_mma_f16_sim.py --mma` | **PASS** (7,160 cycles each, 2 MMA ops) |
| MMA-enabled system build inside the 28 GB cap | `AURORA_MMA_SIM=1 JOBS=1 scripts/build_sim.sh` | **PASS** (~8 min elaboration + 1,009 s Verilator, 42 MB `aurora_sim_mma`; default stays MMA-free) |
| Emulator 128-bit `LDS.128`/`STS.128` round-trip and wide misalignment/window faults | `TestEmulatorCore` | pass |
| Emulator 64-bit shared load/store (`STS.64`/`LDS.64`) | `TestEmulatorCore` | pass |
| `smem_wide.s` lane-rotation formulas (128/64-bit cross-lane) | `TestEmulatorCore` | emulator and RTL pass |
| C++ `RefBackend` execution of op 0/op 1 (random, nonzero accumulator) | `test_coopmat` | pass |
| C++ encoder words for op 0/op 1 vs `isa.py` | `test_aisa` | pass |

The kernel default image is the same A/B data as `matmul_i8.s`, so the MMA
result can be cross-checked against the scalar kernel's documented values:
`C[0][0] = -43`, `C[0][1] = 91`, `C[15][15] = -16`, `sum(C) = 452`.

The FP16 gate/vector data is documented in `gemm_mma_f16.s`: with
`A[r][k] = ((16r+k) mod 7 - 3)/2` and `B[k][j] = ((5k+3j) mod 9 - 4)/4`,
`C[0][0] = -0.75`, `C[0][1] = -0.375`, `C[15][15] = -3.5`, `sum(C) = 5.125`.

---

## 11. Vulkan `VK_KHR_cooperative_matrix` mapping

The Vulkan software stack (`sw/vulkan`) lowers
`OpCooperativeMatrixMulAddKHR` onto this instruction pair.  A cooperative
matrix value is staged in a per-workgroup shared-memory tile (16×16 32-bit
slots, row-major); the lowering packs the lane's tile elements into the
fragment registers documented in §3 and issues:

| Cooperative matrix use | Advertised combination | AISA instruction |
|---|---|---|
| A 16×16×16, B 16×16×16, C/Result 16×16×16 | A/B `SINT8`, C/Result `SINT32` | two `MMA.M16N8K16` (N=8 sub-tiles) |
| A 16×16×16, B 16×16×16, C/Result 16×16×16 | A/B `FLOAT16`, C/Result `FLOAT32` | two `MMA.M16N8K16.F16` |

Only Subgroup scope with a 32-invocation workgroup is supported, matching the
warp-wide instruction.  Both mappings now lower to instructions the RTL and
gem5 implement, and the 128/64-bit staging widths they need exist (§7.1).
The advertised cooperative-matrix combinations remain SINT8 and FLOAT16;
BF16 is available at the AISA level (`MMA.M16N8K16.BF16`) but is not yet
mapped in the Vulkan lowering (`coop_muladd`), and no BF16 cooperative-matrix
combination is advertised.
The Vulkan runtime still executes the lowering on the reference backend: the
`SimBackend` (RTL) cooperative-matrix path is not wired to the ICD/loader yet.
The AISA-level staging shape of that path (1 KiB row-major 32-bit-slot tiles,
the `coop_muladd` pack sequence, `LDS.128` for C and `STS.128` for D) now runs
on the RTL system in `tests/programs/coopmat_gemm_int8.s` /
`coopmat_gemm_f16.s` and matches both the emulator and the shared CPU
reference. A direct host-to-`aurora_sim` launch path for a compiled shader
module, device-buffer mapping and the ICD dispatch/discovery plumbing remain.
The cooperative matrix front end is in
`sw/vulkan/llvm/llvm_ir_to_aisa.cpp` (`coop_muladd`) and the executor
is `step_mma` in `sw/vulkan/src/backend/ref_backend.cpp`;
`build/vulkan/test_coopmat` still covers the RefBackend 64×64×64 lowering.

Remaining tensor gaps: FP8/TF32/INT4 shapes and scaling, the Vulkan BF16
cooperative-matrix mapping, `ldmatrix` /
shared-memory swizzle, async copies, multi-warp `MMA.SYNC`, and the full RTL
`SimBackend` cooperative-matrix pipeline (ICD/loader/buffer mapping).
