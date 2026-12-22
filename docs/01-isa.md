# AISA v1 — Aurora Instruction Set Architecture

AISA is a 64-bit SIMT instruction set. One instruction is fetched once per
**warp** (32 threads) and executed by all active lanes under a per-lane
predicate. It is a load/store architecture with 32-bit scalar registers per
lane, uniform registers, and explicit SIMT operations.

This document is normative for the assembler (`sw/aurora_asm`), the reference
simulator (`sw/aurora_sim`), and the RTL (`hw/src/main/scala/aurora/core`).

**Scope.** AISA v1 is the **bring-up ISA**: a 64-bit word, 32 GPRs/lane,
5-bit register fields and warp-uniform control flow (`MEMBAR` is a no-op) in
the v1 RTL. The production ISA, **AISA v2**, is G1 in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#g1--aisa-v2-memory-model-and-reference-semantics):
128-bit word, 64+ registers, divergence/reconvergence, wider data types,
64-bit flat addressing and a scoped memory model. Its normative proposal is
[`16-aisa-v2.md`](16-aisa-v2.md). The implemented and gem5-gate-verified
reference slices are the 64-bit class-7 compatibility slice (FP8/FP16/BF16
conversions, the G1.3 TF32/BF16-widening/INT8/INT4 conversion and packing
ops, and `LEA.64`) and the class-3 divergence reference slice
(`BSSY`/`BSYNC`/`PBREAK`), in the assembler, reference emulator and gem5
interpreter.  The bounded 64-bit integer ALU slice (the v1 class-0 64-bit
words below plus class-7 `LEA.64`/`AND64..MOV64`) is implemented in the
assembler, emulator, gem5 interpreter and RTL; the remaining class-7 numeric
forms are not implemented in RTL, and the bounded opt-in `AURORA_WEAK_MEM=1`
profile decodes the class-7 scoped load/store/atomic slice while the default
RTL keeps those words illegal. The G1.1 v2-L 128-bit word layout is
frozen and its reference slice (64 GPRs `R0..R63`, the `V0..V15` alias of
`R4n..R4n+3`, `IADD/ISUB/IMUL/MOV.S32`, `VLD/VST.128` and the 128-bit
vector ALU/bitwise ops) is implemented in the assembler, emulator and gem5
interpreter, as is the scoped memory operation slice and the v2 subgroup/warp
reference slice (`BALLOT.SYNC`/`MATCH.ANY`/`REDUX` plus `S2R
%isa_version`/`%isa_features`). The remaining v2-L
classes, the weak memory model, loader integration for ABI/ELF and
per-thread PCs are spec-only and this document does not describe them; see
[`16-aisa-v2.md`](16-aisa-v2.md) §7.4 and §9.7.

## 1. Execution model

| Concept | Definition |
|---|---|
| Lane | One thread; 32 lanes per warp, fixed |
| Warp | 32 lanes executing the same PC |
| Workgroup (CTA) | 1–128 threads, 1–4 warps; shares L1/shared memory |
| Grid | Set of workgroups dispatched by one command |
| Active mask | 32-bit mask of lanes that have not exited |
| Predicate | Per-lane 1-bit value; 8 per lane (P0–P7) |
| Divergence | **Not supported in v1.0**: control flow must be warp-uniform. Data-dependent selection uses predicates (`SETP` + predicated instructions) or `SEL`. |

At kernel entry: `P0..P7 = 1` for every lane, all lanes active, `R0 = 0`
(hardwired), `UR0 = 0` (hardwired), PC = kernel entry.

`EXIT` clears the lane's active bit. A warp is finished when its active mask is
zero; the CU then releases the warp slot.

## 2. Registers

### 2.1 Scalar registers
`R0..R31`, 32 bits per lane. `R0` reads as zero and ignores writes.
64-bit values occupy an aligned even/odd pair `(R2n, R2n+1)`, low word first.

### 2.2 Uniform registers
`UR0..UR15`, 32 bits per warp. `UR0` is hardwired zero. Uniform registers are
written by `S2UR`/`MOV.U` and read when the `*_uni` bit of an operand is set.
A 64-bit uniform value uses an aligned pair.

### 2.3 Predicates
`P0..P7`, one bit per lane. All predicates start true.

### 2.4 Special registers (`S2R`)

| ID | Name | Meaning |
|---|---|---|
| 0 | `LANEID` | lane index 0..31 |
| 1 | `WARPGID` | warp index within workgroup |
| 2..4 | `TID.X/Y/Z` | thread index within workgroup |
| 5..7 | `CTAID.X/Y/Z` | workgroup index within grid |
| 8..10 | `NTID.X/Y/Z` | workgroup dimensions |
| 11..13 | `NCTAID.X/Y/Z` | grid dimensions |
| 14,15 | `CLOCK_LO/HI` | 64-bit cycle counter |
| 16 | `GRIDID` | linear workgroup id |
| 17 | `VERTEXID` | vertex index (vertex stage) |
| 18 | `INSTANCEID` | instance index |
| 19 | `PRIMID` | primitive id (fragment stage) |
| 20,21 | `FRAG_X/Y` | fragment pixel coordinate |
| 22 | `FRONT_FACE` | 1 for front-facing |
| 23 | `EXITCODE` | value returned by `EXIT` |
| 24 | `LANEMASK` | active mask of this warp |
| 25 | `VMCNT` | retired instruction counter |
| 26 | `ISA_VERSION` | v2 only: `0x0002_0000` (`16-aisa-v2.md` §3.4) |
| 27 | `ISA_FEATURES` | v2 only: implemented-feature bitmask |
| 28 | `WARPS_PER_CTA` | v2 only: resident warp count for the dispatch |

## 3. Instruction encoding

Every instruction is 64 bits, little-endian.

```
 63      60 59    54 53 52 51 49 48 47   43 42 41   37 36 35   31 30   26 25      8 7  5 4 3 2 1 0
+----------+--------+--+--+-----+--+-------+--+-------+--+-------+--+------+--------+----+--+-+-+-+-+
|  class   |  op    |PE|PI| pred|RU|  rd   |RU|  ra   |RU|  rb   |  rc     | imm18  |typ |S |A|N|A|N|
+----------+--------+--+--+-----+--+-------+--+-------+--+-------+--+------+--------+----+--+-+-+-+-+
```

| Field | Bits | Meaning |
|---|---|---|
| `class` | 63:60 | instruction class |
| `op` | 59:54 | opcode; bit 5 = immediate form where applicable |
| `PE` | 53 | predicate enable |
| `PI` | 52 | invert predicate |
| `pred` | 51:49 | predicate register |
| `RU` (rd/ra/rb) | 48/42/36 | operand is a uniform register |
| `rd` | 47:43 | destination register |
| `ra` | 41:37 | first source |
| `rb` | 35:31 | second source |
| `rc` | 30:26 | third source |
| `imm18` | 25:8 | sign-extended 18-bit immediate / offset / selector |
| `typ` | 7:5 | data type or access size |
| `S` | 4 | saturate (FP); for 64-bit atomic MIN/MAX selects signed `.S64` (memory `sat` bit) |
| `A/N` (a) | 3:2 | abs / negate `ra` (FP) |
| `A/N` (b) | 1:0 | abs / negate `rb` (FP) |

Predication: if `PE`, the instruction executes for lane *l* iff
`P[pred][l] XOR PI` is 1. Predicate-writing instructions (`SETP`, `VOTE`) are
not predicated.

### 3.1 Classes

| Value | Class | Purpose |
|---|---|---|
| 0 | ALU | integer arithmetic, logic, compares |
| 1 | FP | IEEE-754 arithmetic and conversions |
| 2 | MEM | global/shared/constant memory, atomics |
| 3 | CTRL | branches, exit, barriers, fences |
| 4 | MISC | moves, special regs, warp ops, permutes |
| 5 | TEX | texture sampling |
| 6 | MMA | matrix instructions (AI) |
| 7 | SYS | reserved in v1; the v2-C reference slice (conversions and pack ops in [`16-aisa-v2.md`](16-aisa-v2.md) §9.1, scoped memory §9.6, and the bounded 64-bit integer ALU slice op 4/21..30 in §9.9) |

### 3.2 Types (`typ`)

For ALU/MEM: `0=U8, 1=S8, 2=U16, 3=S16, 4=U32, 5=S32, 6=U64, 7=reserved`.
Loads zero/sign-extend to 32 bits. `LDG` with `typ=6` (and `LDS`/`STS`/`LDC`)
uses an aligned even register pair; `typ=7` is the bounded 128-bit global
vector load/store form (`LDG`/`STG`/`LD`/`ST`) with a four-word even-base GPR/UR
window (shared/constant-bank 128-bit accesses are unsupported and fault).

For FP: `0=F32, 1=F16 (stored in low half), 2=BF16, 3=F64 (reserved)`.
`FSETP.*` are ordered comparisons except `FSETP.NE`, which is unordered.

For MEM: size is `typ`: `0=1B, 1=1B signed, 2=2B, 3=2B signed, 4=4B, 5=4B signed, 6=8B, 7=16B`.

## 4. ALU class (0)

| Op | Mnemonic | Semantics |
|---|---|---|
| 0 | `IADD` | `rd = ra + rb` |
| 1 | `ISUB` | `rd = ra - rb` |
| 2 | `IMUL` | `rd = (ra * rb)[31:0]` |
| 3 | `IMAD` | `rd = ra * rb + rc` |
| 4 | `AND` | bitwise and |
| 5 | `OR` | bitwise or |
| 6 | `XOR` | bitwise xor |
| 7 | `SHL` | `rd = ra << (rb & 31)` |
| 8 | `SHR` | logical shift right |
| 9 | `SAR` | arithmetic shift right |
| 10 | `SETP.EQ` | `P[rd] = (ra == rb)` |
| 11 | `SETP.LT` | signed less-than (unsigned if `typ[0]`) |
| 12 | `SETP.LE` | signed less-equal (unsigned if `typ[0]`) |
| 13 | `SETP.GT` | signed greater (unsigned if `typ[0]`) |
| 14 | `SETP.NE` | not equal |
| 15 | `SETP.GE` | signed greater-equal (unsigned if `typ[0]`) |
| 16 | `MIN` | `min(ra, rb)` (signed unless `typ[0]`) |
| 17 | `MAX` | `max(ra, rb)` |
| 18 | `IABS` | `abs(ra)` (saturating at INT_MIN) |
| 19 | `POPC` | population count |
| 20 | `CLZ` | count leading zeros (32 for 0) |
| 21 | `BREV` | bit reverse |
| 22 | `SEXT` | sign/zero extend according to `typ` from low 8/16 bits |
| 23 | `SHF` | funnel shift: `rd = (concat(ra, rb) >> (rc & 31))[31:0]` |
| 24 | `LOP3` | `rd = lut(ra, rb, rc)`, `lut = imm18[7:0]` |
| 25 | `IMAD.WIDE` | `(rd+1:rd) = ra * rb + (rc+1:rc)`, signed |
| 26 | `IADD64` | 64-bit `rd:rd+1 = ra:ra+1 + rb:rb+1` |
| 27 | `ISUB64` | 64-bit subtract |
| 28 | `SETP.EQ64` | 64-bit equality |
| 29 | `NOT` | `rd = ~ra` |
| 30 | `BMSK` | `rd = (1 << (ra & 31)) - 1` |
| 31 | `NOP` | no operation |

Immediate form: `op |= 0x20`, `rb` is replaced by sign-extended `imm18`.
`SETP.*` writes a predicate (`rd` is interpreted as P0–P7), not a GPR.

`SHF` uses `ra`, `rb`, `rc`; `LOP3` uses all three sources.

### 4.1 64-bit integer ALU slice

64-bit integers occupy aligned even/odd GPR pairs `(R2n, R2n+1)` with the low
word first; `R0` remains hardwired zero, so pair base `R0` reads `R0=0` and
writes only `R1`.  Per-lane pair bases are `0..30` even; uniform pairs are
`UR0:UR1..UR14:UR15`.  The v1 class-0 words `IMAD.WIDE` (op 25),
`IADD64` (op 26), `ISUB64` (op 27) and `SETP.EQ64` (op 28) are implemented in
the RTL as well as the reference models.  They have no immediate form, require
a GPR pair destination, and reject odd/out-of-range pairs with
`ILLEGAL_INSTRUCTION` (fault code 1).

The AISA v2 class-7 words (opcodes 21..30) complete the bounded integer set;
their full semantics and field rules are in
[`16-aisa-v2.md`](16-aisa-v2.md) §9.9:

| Op | Mnemonic | Semantics |
|---|---|---|
| 21 | `AND64` | `Rd_pair = Ra_pair & B`; `B` is `Rb_pair` or a sign-extended 18-bit immediate (op bit 5, `rb=0`) |
| 22 | `OR64` | `Rd_pair = Ra_pair OR B`; same immediate form |
| 23 | `XOR64` | `Rd_pair = Ra_pair ^ B`; same immediate form |
| 24 | `SHL64` | `Rd_pair = Ra_pair << (count & 63)`; count is `Rb` or immediate `imm18 & 63` (op bit 5, `rb=0`) |
| 25 | `SHR64` | logical `Ra_pair >> (count & 63)`; same immediate form |
| 26 | `SAR64` | arithmetic `Ra_pair >> (count & 63)`; same immediate form |
| 27 | `SETP.NE/LT/LE/GT/GE64` | 64-bit compare; `imm18[2:0]` selects the relation, `typ[0]` selects unsigned; writes `Pn` |
| 28 | `SEL64` | per-lane `h = Pred(Ps) ? Ra_pair : Rb_pair`; `pred` is the selector |
| 29 | `SEXT64`/`ZEXT64` (sel 0/1), `NEG64`/`NOT64` (sel 2/3) | extend low 32 bits of `Ra` to `Rd_pair`, or negate/complement `Ra_pair` (`-Ra`, `~Ra` mod 2^64) |
| 30 | `MOV64` | `Rd_pair = Ra_pair` |
| 31 | `MUL64`/`DIV64`/`REM64`/`MIN64`/`MAX64` | bounded wide-binary group: `rc[3:0]` selects the op (0..4), `rc[4]=1` selects a sign-extended 18-bit immediate with `rb=0`, `typ[0]` selects unsigned; register form has `imm18=0` |

All 64-bit arithmetic wraps modulo 2^64; shifts mask the count with 63
(no saturation).  `MUL64` returns the low 64 bits of the product (signed,
unsigned and mixed interpretations have the same low 64 bits; the 128-bit
high product and widening multiply are deferred).  `DIV64`/`REM64` truncate
toward zero with a remainder having the sign of the dividend; divisor zero
deterministically yields quotient `0xFFFF_FFFF_FFFF_FFFF` and remainder equal
to the dividend, and `INT64_MIN / -1` yields quotient `INT64_MIN` and remainder
`0`.  `MIN64`/`MAX64` are signed or unsigned per `typ[0]`.  `LEA.64` (class 7
op 4) adds a zero-extended 32-bit index to a 64-bit base pair.  Pair
alignment/range, reserved fields, negative-form `rb`, invalid selectors and
non-zero `rc` outside op 31 raise fault code 1.  Class-7 immediate forms use
op bit 5 for op 21..26; op 31 cannot use that bit because `31 | 0x20` is the
v2-L prefix, so `rc[4]` selects its immediate form.  `SETP.*64` and `SEL64`
cannot take an `@P` guard; the other class-7 64-bit ops follow the v1
predicate rule and leave inactive lanes unchanged.  Divergent regions update
only active lanes and reconverge through the mask stack.

Multiply/divide/remainder are bounded fixed-64-cycle iterative operations in
RTL (`sAluIter`, then the existing two-cycle pair writeback); all other ops
stay single-cycle combinational plus pair writeback.  Explicitly deferred:
128-bit results, saturating forms, compare/select immediate forms, access to
`R32..R63` (v2-L only), 16-byte atomics, shared/constant 128-bit memory, and
Vulkan `shaderInt64` advertisement.  The bounded scalar 64-bit
global memory slice (aligned non-atomic `LDG.U64`/`STG.U64`/`LD.U64`/`ST.U64`
split into little-endian 32-bit word transactions) is implemented in the
assembler, emulator, RTL, compiler and Vulkan `SimBackend`.  G2.9 adds the
bounded 64-bit shared-memory compiler lowering (dynamic/constant index,
predication/divergence, `LDS.64`/`STS.64` little-endian pair path).  The bounded 64-bit atomics
cover all eight selectors (`ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`) for global
`ATOM`/`RED` and shared `ATOMS` across assembler/emulator, RTL
LSU/SharedMem/L1/L2 backing RMW, compiler and both backends; `.S64` selects
signed MIN/MAX (encoded by the memory `S` bit) while `.U64` is unsigned.
**G2.10** adds the bounded 128-bit global vector memory slice (`LDG.128`/
`STG.128`/`LD.128`/`ST.128`, i.e. `typ=7` on global `LDG`/`STG`/`LD`/`ST`, plus
LLVM lowering for whole `<4 x i32>`/`<4 x float>` storage-buffer loads/stores)
across the assembler/emulator, RTL LSU/L1/L2/coalescer, compiler, RefBackend
and Vulkan `SimBackend`; shared/constant 128-bit forms, 16-byte atomics and
non-serialised weak/scoped ordering remain outside the contract and
fault/reject loudly.

The Vulkan ICD advertises `shaderInt64` for scalar 64-bit integer shaders.
The missing high-level operations lower onto the existing 64-bit ALU/memory
words plus the 32-bit `POPC`/`CLZ`/`BREV` helpers: SPIR-V
`OpBitFieldInsert`/`OpBitFieldSExtract`/`OpBitFieldUExtract`,
`OpBitReverse`/`OpBitCount`, `OpIAddCarry`/`OpISubBorrow`,
`OpUMulExtended`/`OpSMulExtended`, GLSL `SAbs`/`SSign`/min/max/clamp and
`FindILsb`/`FindSMsb`/`FindUMsb`, rotate idioms (LLVM funnel-shift
intrinsics), and exact integer<->binary32 conversions (round-to-nearest-even
for integer to float, truncating saturating bounds and NaN-to-zero for float
to integer).  64-bit push constants, storage/shared scalar and vector layouts
(`u64vec2` is 16 bytes in std430), and compute/vertex/fragment stages work on
both backends.  64-bit graphics stage inputs/outputs and `Float64`
conversions are rejected loudly rather than truncated.

## 5. FP class (1)

IEEE-754 binary32 unless `typ` says otherwise. Round-to-nearest-even; denormals
supported; NaN propagates as a quiet NaN.

| Op | Mnemonic | Semantics |
|---|---|---|
| 0 | `FADD` | `rd = ra + rb` |
| 1 | `FSUB` | `rd = ra - rb` |
| 2 | `FMUL` | `rd = ra * rb` |
| 3 | `FFMA` | `rd = ra * rb + rc` (fused) |
| 4 | `FMIN` | `min` (NaN → other operand) |
| 5 | `FMAX` | `max` |
| 6 | `FDIV` | `rd = ra / rb` (IEEE) |
| 7 | `FSQRT` | `rd = sqrt(ra)` |
| 8 | `F2I.S32` | round-to-zero, saturating to int32 |
| 9 | `F2I.U32` | round-to-zero, saturating to uint32 |
| 10 | `I2F.S32` | signed int to float |
| 11 | `I2F.U32` | unsigned int to float |
| 12 | `F2F.F16` | F32 → F16 (round-to-nearest-even) |
| 13 | `F2F.F32` | F16 → F32 |
| 14 | `FSETP.LT` | ordered less-than |
| 15 | `FSETP.LE` | ordered less-equal |
| 16 | `FSETP.GT` | ordered greater |
| 17 | `FSETP.EQ` | ordered equal |
| 18 | `FSETP.NE` | unordered not-equal |
| 19 | `FSETP.GE` | ordered greater-equal |
| 20 | `FRCP` | `1/ra` correctly rounded |
| 21 | `FRSQ` | `1/sqrt(ra)` |
| 22 | `FSEL` | `rd = P[rd] ? ra : rb` (uses `pred` as selector, no dest pred) |
| 23 | `FABS` | absolute value |
| 24 | `FNEG` | negate |
| 25 | `F2F.BF16` | F32 → BF16 |
| 26 | `F2I64` | F32 → S64 |
| 27 | `I2F64` | S64 → F32 |
| 28 | `FCHK` | sets `P7` if `ra` is finite |
| 29 | `FLO` | find leading one (float bit helper) |
| 30 | `FADD.F16` | half precision add |
| 31 | `FMUL.F16` | half precision multiply |

Immediate form: `op |= 0x20` with `imm18` reinterpreted as a small float
(**not supported in v1.0**; assembler rejects it). `FSEL` is the exception:
`pred` selects, `rd` is a GPR destination.

`abs_a/neg_a/abs_b/neg_b` apply to the corresponding sources before the
operation. `S` requests clamp to `[0,1]` on the result for shading.

## 6. Memory class (2)

Global addresses are 64-bit byte addresses held in an aligned register pair
`(R2n, R2n+1)` (low, high), plus the sign-extended `imm18` byte offset.
Shared/local addresses are 32-bit byte offsets within the CU's shared memory,
held in a single register. All memory is little-endian.

| Op | Mnemonic | Semantics |
|---|---|---|
| 0 | `LDG` | global load |
| 1 | `STG` | global store |
| 2 | `LD` | generic load (global in v1) |
| 3 | `ST` | generic store (global in v1) |
| 4 | `LDS` | shared load |
| 5 | `STS` | shared store |
| 6 | `LDC` | constant load: `rd = C[imm18]` (constant bank set by kernel descriptor) |
| 7 | `LDGSTS` | async global→shared copy (cp.async), 16B per lane |
| 8 | `PREFETCH` | prefetch line containing `ra` |
| 9 | `CCTL` | cache control (`imm18` selects operation) |
| 10 | `RED` | global reduction, no return value |
| 11 | `ATOM` | global atomic, returns old value |
| 12 | `ATOMS` | shared atomic |
| 13 | (reserved) | raw opcode 13 faults code 1; the assembler encodes `LDG.128` as `LDG` with `typ=7` |
| 14 | `LDSM` | matrix load (see MMA) |
| 15 | (reserved) | raw opcode 15 faults code 1; the assembler encodes `STG.128` as `STG` with `typ=7` |
| 16 | `LDL` | local memory load (spilled registers, per-lane VA) |
| 17 | `STL` | local memory store |
| 18 | `LDS.64` | 64-bit shared load |
| 19 | `STS.64` | 64-bit shared store |

Atomics (`ATOM`): `imm18[2:0]` selects `0=ADD, 1=MIN, 2=MAX, 3=AND, 4=OR,
5=XOR, 6=EXCH, 7=CAS`. `rb` holds the operand (CAS: `rc` = compare value).
Width from `typ`. Atomics are sequentially consistent at device scope.

**Wide accesses.** `typ=6` (8-byte) loads/stores are implemented in every
space (`LDG`/`STG`, `LDS`/`STS`, `LDC`), including the dedicated
`LDS.64`/`STS.64` opcodes 18/19. A 64-bit load writes an aligned even
destination pair; a store consumes an aligned even source pair (GPR, or a
uniform pair for `UR0..UR15`). The address must be naturally 8-byte aligned.
The RTL executes a 64-bit access as two naturally aligned little-endian 32-bit
word transactions (low word first) on the serialised lane path; aligned
64-bit global accesses also line-coalesce. A 64-bit load/store is explicitly
non-atomic (two 32-bit word transactions; full multi-word atomicity is not
provided).

**Bounded 128-bit global vector memory (G2.10).** `typ=7` is implemented only
for global `LDG`/`STG`/`LD`/`ST` (the assembler names the `.128` suffix, e.g.
`LDG.128`/`STG.128`; generic `LD.128`/`ST.128` share the same width). The
address is a 64-bit even base pair (GPR or uniform) plus the signed `imm18`
byte offset and must be naturally **16-byte aligned**. A load destination is
a four-register GPR window with an even base `R2n..R2n+3` (end <= `R31`); a
store source is a four-register even-base GPR window (`end <= R31`) or
uniform UR window `UR2n..UR2n+3` (`end <= UR15`); a uniform load destination
is illegal. The four words are contiguous, just like the two words of a
64-bit value. The
access is four independent little-endian 32-bit word transactions (first/low
word at the lowest address; low word in the first window register). It is
explicitly **non-atomic** at the instruction level: there is no multi-word
rollback if a lane faults or another lane observes a partial update. The
coalescer groups naturally 16-byte-aligned lanes sharing a 64-byte line;
16-byte alignment means such an access never crosses a 64-byte line, and
stores contribute the four full-word byte strobes. Active-lane misalignment
faults before any word request with code 2 (`MISALIGNED_ACCESS`), including a
base+offset that is not 16-byte aligned; a partial/out-of-range window, odd
base/window, uniform 128-bit load destination, out-of-range uniform store
window, or base-pair violation faults with code 1 (`ILLEGAL_INSTRUCTION`);
an aligned access outside the addressable memory/page bounds faults with
code 3 (`PAGE_FAULT`). `LDS`/`STS`/`LDC` with `typ=7`, 16-byte atomics and
other malformed forms fault/reject code 1. Shared and constant 128-bit memory
are intentionally outside this bounded contract.
64-bit global/shared atomics use the full selector set below (malformed
pairs/types fault code 1); 16-byte atomics fault/reject in the reference
model and RTL. Narrow sub-word accesses keep the permissive shift path.

**Implementation status (RTL).** The standalone Verilator system implements
bounded 128-bit global `LDG`/`STG`/`LD`/`ST` (G2.10; shared/constant
`LDS`/`STS`/`LDC` with `typ=7` fault code 1), 32-bit `ATOM`/`RED` (global) and
`ATOMS` (shared) with all eight selectors.
`ATOM`/`ATOMS` return the pre-update value in `rd`; `RED` does not write a
destination. MIN/MAX are signed for `typ=S32` and unsigned for `typ=U32`; the
other selectors are bitwise.  **64-bit atomics (G2.9/G2.9b):** all eight
selectors (`ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`) are implemented for 64-bit
global `ATOM`/`RED` and shared `ATOMS` as one atomic 8-byte little-endian
word-pair RMW (low word at the lower address).  Global addresses are aligned
even pairs (optionally uniform) plus zero byte offset; shared addresses are
scalar 32-bit offsets.  `ATOM`/`ATOMS` return the old pair in an aligned even
destination pair, the operand `rb` is an aligned even GPR/UR pair, and CAS
consumes an aligned even `rc` compare pair.  The address must be naturally
8-byte aligned (code 2 otherwise).  `typ=U64` MIN/MAX are unsigned; the
memory `S` bit (`sat=1`) together with `typ=U64` encodes the `.S64` signed
MIN/MAX form.  Sub-word/16-byte atomics, a `S` bit on non-MIN/MAX 64-bit
atomics, malformed pairs/types and non-zero `imm18[17:3]` raise fault 1
(illegal instruction).  The reference emulator, `RefBackend`, `SimBackend`
and compiler enforce the same contract; 64-bit shared loads/stores lower
through `LDS.64`/`STS.64`/`LDS.U64`/`STS.U64`.

The standalone Verilator memory model performs the global RMW atomically.
The RV32I SoC's AXI bridge performs a best-effort read-modify-write in the
bridge (see [`docs/soc.md`](soc.md)); device-scope atomicity across AXI
masters is **phase 2**, and the SoC firmware does not yet use atomics.

## 7. Control class (3)

| Op | Mnemonic | Semantics |
|---|---|---|
| 0 | `BRA` | PC-relative branch: `PC += 8 + sign_extend(imm18)*8` |
| 1 | `BRA.P` | branch where predicate is true; divergence unsupported (all active lanes must agree) |
| 2 | `JMP` | absolute PC = `imm18 * 8` (within 1 MB) |
| 3 | `EXIT` | deactivate lane; `rd` carries exit code |
| 4 | `BAR.SYNC` | workgroup barrier; all warps must arrive |
| 5 | `BAR.ARRIVE` | arrive without waiting |
| 6 | `MEMBAR` | `imm18`: 0=CTA, 1=GPU, 2=system (v2 adds `imm18[4:3]` for order; §11) |
| 7 | `TRAP` | abort kernel, set error status |
| 8 | `YIELD` | hint to scheduler |
| 9 | `KILL` | deactivate lane immediately |
| 10 | `BSSY` | v1: reserved (RTL: no-op); v2: push a reconvergence region, `imm18` = PC-relative target of its `BSYNC` (see `16-aisa-v2.md` §4) |
| 11 | `BSYNC` | v1: reserved (RTL: no-op); v2: reconverge the innermost region |
| 12 | `BREAK` | breakpoint trap (simulation) |
| 13 | `NOP` | no operation |
| 14 | `JMP.IND` | PC = `ra` (32-bit byte address) |
| 15 | `CALL` | reserved |
| 16 | `PBREAK` | v2 only: predicated region break (guarded lanes wait at the region's `BSYNC`) |

`BRA` and `BRA.P` targets must be 8-byte aligned. In the v1 RTL `BRA.P` is
only valid when the predicate is warp-uniform; hardware raises a
`DIVERGENT_BRANCH` fault otherwise. The v2 reference emulator allows a
non-uniform `BRA.P` inside a `BSSY`/`BSYNC` region (divergence) and faults
with `ILLEGAL_INSTRUCTION` when no region is open. `BSSY`/`BSYNC`/`PBREAK`
are not part of the v1 RTL contract.

## 8. Misc class (4)

| Op | Mnemonic | Semantics |
|---|---|---|
| 0 | `MOV` | `rd = ra` (or `imm18`) |
| 1 | `S2R` | `rd = SR[imm18]` |
| 2 | `S2UR` | `UR[rd] = SR[imm18]` |
| 3 | `VOTE.ALL` | `P[rd] = all active lanes have P[pred]` |
| 4 | `VOTE.ANY` | any active lane |
| 5 | `VOTE.BALLOT` | `rd = active-lane ballot of P[pred]` |
| 6 | `SHFL.IDX` | `rd = shfl(ra, rb)` (lane index) |
| 7 | `SHFL.UP` | `rd = shfl_up(ra, rb)` |
| 8 | `SHFL.DOWN` | `rd = shfl_down(ra, rb)` |
| 9 | `SHFL.XOR` | `rd = shfl_xor(ra, rb)` |
| 10 | `PRMT` | byte permute of `ra`,`rb` selected by `rc` |
| 11 | `R2P` | `P[rd] = ra[0]` |
| 12 | `P2R` | `rd = P[pred] ? 1 : 0` |
| 13 | `CS2R` | `rd = special constant` (imm18: 0=zero, 1=clock) |
| 14 | `MOV.U` | `UR[rd] = UR[ra]` or immediate |
| 15 | `S2R.64` | 64-bit special register into register pair |
| 16 | `BREAK` | breakpoint |
| 17 | `FLO` | find leading one |
| 18 | `BALLOT.SYNC` | reserved in v1; v2: convergent active-mask ballot of a predicate (see `16-aisa-v2.md` §4.5) |
| 19 | `MATCH.ANY` | reserved in v1; v2: per-lane ballot of active lanes with the same value |
| 20 | `SWITCH` | reserved |
| 21 | `I2IP` | reserved |
| 22 | `REDUX.ADD/MIN/MAX/AND/OR/XOR` | reserved in v1; v2: warp reduction into a uniform register (`16-aisa-v2.md` §4.5) |

`S2R`/`S2UR` use `imm18` for the special-register id. `SHFL` is warp-wide and
ignores the lane predicate; inactive source lanes return their own value.

The v2-only opcodes 18/19/22 are reserved words in AISA v1: a v1 decoder
faults on them and the assembler's `--isa v1` target refuses to emit them.
A v2 machine implements the warp semantics in `16-aisa-v2.md` §4.5 / §9.8.

## 9. Texture class (5)

| Op | Mnemonic | Semantics |
|---|---|---|
| 0 | `TEX` | sample 2D, nearest/bilinear per sampler descriptor |
| 1 | `TXL` | sample with explicit LOD |
| 2 | `TXB` | sample with bias |
| 3 | `TLD` | texel fetch (integer coords, no filter) |
| 4 | `TXQ` | query size/levels |
| 5 | `TEX.1D` | 1D sample |
| 6 | `TEX.GRAD` | sample with implicit LOD from gradients (`ra+2..ra+5`; optional `rc` W-gradient pair on volumes) |
| 7 | `SUQ` | surface query |
| 8 | `TXG` | gather 4 texels |
| 9 | `TEX.CUBE` | cube map |

Register convention: `ra`/`ra+1` = `(u,v)` as F32 bits; `rb` = sampler
descriptor address (32-bit shared offset in v1); `rd..rd+3` = RGBA F32.
`TEX.GRAD` additionally reads the UV derivatives from `ra+2..ra+5`
(`ddx_u, ddx_v, ddy_u, ddy_v`, F32); a compare-enabled `TEX.GRAD` reads the
depth reference from `ra+6`.  `TEX`/`TXL` keep their explicit/no-gradient
semantics (`TXL` LOD in `ra+2`, `TEX` compare reference in `ra+2`).  G6.6j
adds an additive array-layer operand at `ra+7` for arrayed descriptors
(F32 layer coordinate for `TEX`/`TXL`/`TEX.GRAD`, signed i32 layer for `TLD`);
non-arrayed 2D descriptors ignore `ra+7` and keep the original register
encodings. G6.6k adds `TEX.CUBE` (opcode 9) and `ra+6` cube direction z;
G6.6l uses `ra+7` for volume W/z; G6.6p allows `TEX.GRAD`'s optional `rc`
field on volume descriptors to name the first of two registers holding the
raw `(ddx_w, ddy_w)` F32 gradients (ignored by non-volume descriptors).

## 10. MMA class (6)

| Op | Mnemonic | Shape / types |
|---|---|---|
| 0 | `MMA.M16N8K16` | INT8 → INT32 |
| 1 | `MMA.M16N8K16.F16` | FP16 → FP32 |
| 2 | `MMA.M16N8K8.TF32` | TF32 → FP32 |
| 3 | `MMA.SYNC` | warp-synchronous variant |
| 4 | `WMMA.LOAD` | load matrix fragments from shared |
| 5 | `WMMA.STORE` | store accumulator fragments |

Fragments use the standard 16×8×16 layout: A = 8 regs/lane, B = 4 regs/lane,
C/D = 4 regs/lane (FP32) or 2 (INT32 packed).

**Implementation note.** Op 0 (INT8) is implemented by the assembler,
reference emulator and RTL; op 1 (FP16) by the assembler and emulator only
(the RTL raises an illegal-instruction fault). The implemented K=16 fragment
ABI is lane-linear rather than the row/column layout used by NVIDIA tensor
cores, and the INT8 result is always four INT32 registers per lane. See
[`docs/mma.md`](mma.md) for the authoritative layout, semantics and timing;
ops 2–5 remain reserved.

## 11. Memory consistency

- Default: weak ordering, per-lane program order, same-address dependencies
  respected.
- `MEMBAR.CTA` orders shared and global accesses within a workgroup.
- `MEMBAR.GPU` orders all device accesses (release/acquire at device scope).
- `ATOM` operations are sequentially consistent at device scope.
Stores place the value in `rb` and the address base pair in `ra`.
- No cache coherence with the host CPU in v1; buffers are synchronized through
  fences and command-buffer boundaries (see `docs/03-memory-model.md`).

**AISA v2 extension (reference slice).**  The class-3 `MEMBAR` word keeps its
v1 encoding: `imm18[2:0]` is the scope (0=CTA, 1=GPU, 2=SYS) and remains
`ACQ_REL` for those legacy words.  v2 adds the order in `imm18[4:3]`
(0=`ACQ_REL`, 1=`RELAXED`, 2=`ACQ`, 3=`REL`) and reserves `imm18[17:5]`; the
assembler spells these `MEMBAR.<order>.<scope>` / `FENCE.<order>.<scope>`.
Scoped loads/stores (`LDG`/`STG` with `.ACQ`/`.REL`) and scoped atomics are
class-7 v2 instructions in
[`16-aisa-v2.md`](16-aisa-v2.md#5-addressing-and-memory-model) §5.3–5.4 and
§9.6, not v1 opcodes.  The reference emulator and gem5 interpreter implement
them in a sequentially consistent model.  The default RTL faults class-7
scoped memory forms and implements its bounded v1 `MEMBAR`/`FENCE` path plus
32/64-bit `ATOM`/`RED`/`ATOMS`; the opt-in `AURORA_WEAK_MEM=1` profile adds a
bounded single-CU scoped decode/store-buffer/acquire-release visibility slice
with local CTA vs top-level GPU/SYS fence points (docs/03 §3.4b).  Full
production weak-memory semantics remain G4.

## 12. Kernel ABI

The command processor loads a **kernel descriptor** (40 bytes):

```
u64 code_addr      // byte address of first instruction
u32 code_size      // bytes
u32 entry_pc       // byte offset from code_addr (normally 0)
u64 const_addr     // device address of the constant bank (params)
u32 const_size     // bytes (<= 64 KiB)
u32 smem_bytes     // dynamic shared memory
u32 num_gprs       // registers per thread (multiple of 8, <= 32)
u32 reserved
```

When the MMU is enabled (`MMU_ENABLE=1`), `code_addr + entry_pc` is a **virtual**
instruction address, translated by the CU's Sv39 MMU before the L1I (G4.4b).
The implemented hardware field is 32-bit, so the code VA must be below 4 GiB;
`PC`, `pc+8`, branches, `JMP.IND` (`ra`) and `pcHist` all stay virtual, while
the L1I is indexed/tagged by the translated physical address. With
`MMU_ENABLE=0` the same fields are physical/identity addresses. The slice is
partial: no fetch uTLB, shared GPU MMU/PASID, two-stage translation or remote
shootdown yet.

Constant bank layout:

```
0x00 u32 grid[3]
0x0c u32 block[3]
0x18 u64 args        // device pointer to kernel arguments
0x20 u32 smem_bytes
0x24 u32 reserved
```

Workgroups are dispatched by the command processor; `CTAID` and `TID` are
derived from the dispatch and the thread's warp/lane index.

## 13. Faults

| Code | Fault |
|---|---|
| 0 | none |
| 1 | illegal instruction |
| 2 | misaligned access |
| 3 | page fault |
| 4 | divergent branch |
| 5 | barrier deadlock |
| 6 | trap instruction |
| 7 | watchdog timeout |
| 8 | export fault (opt-in A3.2 scalar export bus disabled/unsupported request) |
