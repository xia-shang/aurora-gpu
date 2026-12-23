# AISA v2 — Aurora Instruction Set Architecture, version 2

Status: **specification draft + verified reference slices.** This document is
the normative proposal for AISA v2.0 (roadmap G1). The 64-bit compatibility
slice, the numeric-format slice, the divergence reference slice, the
scoped-memory slice, the v2-L 128-bit vector/64-register slice and the
subgroup/warp + capability slice in
[§9](#9-reference-slices-implemented-and-verified) are implemented and
gate-verified today; the rest is marked **spec-only** and is not implemented
in the assembler, emulator, gem5 interpreter or RTL. The 128-bit word layout
([§7.4](#74-v2-l-128-bit-words-frozen)) is **frozen** for the reference
slice. Nothing in this document is a production-conformance claim.

AISA v1 (`docs/01-isa.md`) remains the bring-up ISA and is unchanged. v2 is
**dual-decoded**: every v1 word keeps its meaning, and class 7 (SYS), which was
reserved in v1, is the escape for v2 instructions ([§7](#7-encoding)).

| Area | v2.0 decision | Status |
|---|---|---|
| Word width | v1-compatible 64-bit words + 128-bit `v2-L` words | v2-L layout frozen; reference slice verified |
| Registers | 64×32-bit GPR/lane, 128-bit vector view `V0..V15`, 64 uniform regs | 64 GPRs + `V0..V15` alias verified; `UR0..UR15` implemented, `UR16..UR63` spec-only |
| Divergence | mask/reconvergence stack (depth 8), `BSSY`/`BSYNC`/`PBREAK` | reference slice + G3.3 RTL slice |
| Warp ops | `VOTE`/`SHFL` kept; v2 `BALLOT.SYNC`, `MATCH.ANY`, `REDUX.*` over the active mask | verified reference slice; 32-lane only |
| Capability | `S2R %isa_version`/`%isa_features`/`%warps_per_cta`, `e_flags`/`.note.aurora.isa` | verified in toolchain + models; no loader consumes it |
| Addressing | 64-bit flat VA/PA, `LEA.64`, `LDG.64`/`STG.64` | verified slice |
| Memory model | scoped acquire/release (`.cta`/`.gpu`/`.sys`), scoped atomics | reference slice verified in an SC model; optional bounded RTL weak slice (`AURORA_WEAK_MEM=1`, docs/03 §3.4b) is single-CU/store-buffer only; full weak model spec-only |
| Formats | FP16, BF16, FP8 E4M3/E5M2, TF32, INT8, INT4 (packed) | conversion/pack slice verified; MMA use spec-only |
| Encoding | 64-bit v2-C extension + 128-bit v2-L | v2-C + v2-L verified |

## 1. Scope and non-goals

### 1.1 Goals

1. Raise the software-visible machine to a production GPU ISA without breaking
   the v1 bring-up toolchain: a v1 binary runs unchanged on a v2 machine.
2. Give the compiler (G2) a stable target with enough registers, wide
   addressing, real divergence and a defined memory model before RTL work
   (G3/G4).
3. Make every instruction's semantics testable in the reference emulator and
   the gem5 L0 gate before any RTL is written.
4. Freeze data formats and conversion/rounding rules so numerics (G5) and the
   compiler agree bit-exactly.

### 1.2 Non-goals for v2.0

- Per-thread independent PCs (roadmap D4). v2.0 is warp-SIMT with a
  reconvergence stack; independent thread scheduling is deferred.
- A separate vector register file with its own state. v2.0 aliases the
  128-bit vector view onto the 32-bit register file ([§3](#3-register-file)).
- RVV or any imported vector ISA.
- Sparse/structured MMA, WGMMA-style async tensor cores, and TMA. v2.0 defines
  the fragment ABI and FP8/TF32 operand formats only.
- Preemption state formats and context save/restore (G7).
- Cache coherence with the host CPU. v2.0 states the ordering contract; the
  G4 fabric provides it.
- Hardware support for the v2 features is explicitly out of scope for G1; no
  RTL change is allowed to claim G1.

## 2. Execution model

| Concept | v2.0 definition |
|---|---|
| Lane | One thread; 32 lanes per warp (fixed) |
| Warp | 32 lanes, one fetched instruction stream, one active mask and one mask stack |
| Workgroup (CTA) | 1–512 threads (1–16 warps; the G1 reference model keeps the v1 4-warp limit until G3) |
| Grid | Set of workgroups dispatched by one command |
| Active mask | 32-bit mask of lanes that are executing the current path |
| Predicate | 1 bit per lane, `P0..P7` |
| Divergence | Supported. A conditional branch may split the active mask; the paths execute under separate masks and reconverge at a `BSSY`/`BSYNC` region boundary |
| Uniform context | One integer value per warp (`UR0..UR63`), executed on the scalar datapath |

At kernel entry all lanes are active, `P0..P7` are 1, `R0 = 0`, `UR0 = 0`, and
`PC = entry`. `EXIT` clears a lane from the active mask; when the mask is zero
the warp's context is released. `KILL` does the same without an exit code.
Faults are warp-granular: the first faulting lane determines the fault record,
and the warp is torn down.

The instruction pointer is per warp. Divergent execution is modelled by the
mask stack, not by per-lane PCs: a diverged path is a *continuation* with a
mask and a resume PC. This is the classic reconvergence-stack model (Volta-like
convergence barriers are one implementation strategy; see §4).

### 2.1 Memory and visibility

AISA v2 is a weak memory model with explicit acquire/release and scoped
fences ([§5](#5-addressing-and-memory-model)). Within a lane, accesses to the
same address are performed in program order. There is no implicit ordering
between lanes, warps or workgroups except through the mechanisms in §5.4.

## 3. Register file

### 3.1 Scalar registers

`R0..R63`, 32 bits per lane, 64 registers per lane.

- `R0` reads as zero and ignores writes.
- A 64-bit value occupies an aligned even/odd pair `(R2n, R2n+1)`, low word in
  `R2n` and at the lower byte address (little-endian).
- 128-bit values occupy a 4-register aligned group `(R4n..R4n+3)`, low word
  first.
- `R32..R63` are **not reachable by v1 64-bit words**: the v1 encoding has
  5-bit register fields. They are reachable by v2-L words (8-bit fields) and by
  the v2 register ABI. Code generated for v1 semantics may use `R0..R31`
  only. **Implemented (G1.1):** the reference assembler, Python emulator and
  gem5 interpreter have the full 64-register file; the v2-L `IADD.S32`,
  `ISUB.S32`, `IMUL.S32` and `MOV.S32` instructions are the reference path
  that reaches `R32..R63`, and a 64-bit v1/v2-C word that names `R32+` is
  rejected by the assembler (it cannot be encoded) and faults in the models.

### 3.2 128-bit vector view

v2.0 defines 16 vector registers:

```
V0  = R0:R1:R2:R3      V8  = R32:R33:R34:R35
V1  = R4:R5:R6:R7      V9  = R36:R37:R38:R39
...                    ...
V7  = R28:R29:R30:R31  V15 = R60:R61:R62:R63
```

`Vn` is a **view**, not extra state: a 128-bit vector instruction reads and
writes the four underlying 32-bit GPRs. Consequences:

- the base register (`R4n`) must be 4-aligned; a vector instruction that names
  a non-aligned base is an illegal instruction;
- the compiler must allocate vector values as indivisible 4-register groups,
  which constrains register pressure;
- a vector write clobbers four scalar registers and vice versa.

**Implemented (G1.1):** the reference slice aliases `V0..V15` onto
`R4n..R4n+3` with no separate state. `VMOV.128`, `VADD.S32x4`, `VSUB.S32x4`,
`VAND.128`, `VOR.128`, `VXOR.128`, `VLD.128` and `VST.128` operate on the
scalar file; `R0` remains hardwired zero even when a vector write targets the
`V0` group. A vector operand is encoded as its base GPR index `4n` in the
8-bit field, and a non-4-aligned base is an illegal instruction.

Alternatives considered:

| Option | Cost | Benefit | Decision |
|---|---|---|---|
| A. Alias `V` onto 64 GPRs (chosen) | No extra state; allocation constraints | Any scalar op is a free lane-wise vector op; no moves; 8 KiB RF/warp | v2.0 |
| B. Separate 16×128-bit `V` file | +8 KiB RF/warp; `V↔R` moves; two scoreboards | Cleaner allocation, vector sub-register ops | Revisit in G3 if slack or allocation pressure demands it |
| C. 32×256-bit registers | Large RF, wide encoding, LLVM churn | More vector capacity | Not v2.0 |

The 8 KiB/warp budget assumes 4 resident warps per scheduler (G3 target); that
is a scheduling choice, not an ISA requirement.

### 3.3 Uniform (scalar) registers

`UR0..UR63`, 32 bits per warp, one copy. `UR0` is hardwired zero. Uniform
values are written by the uniform datapath (`UADD`, `MOV.U`, `S2UR`, ...),
which executes once per warp on the scalar unit and is **not predicated**: the
`PE` bit must be 0 for a uniform instruction. A 64-bit uniform value uses an
even/odd pair.

Uniform instructions may read `UR` and immediates only. Moving data between
`UR` and `R` is explicit:

| Instruction | Semantics |
|---|---|
| `S2UR URd, %sr` | special register → uniform register |
| `MOV.U URd, URa/imm` | uniform move |
| `UR2R Rd, URa` | broadcast a uniform value to every lane |
| `R2UR URd, Ra` | reduce a uniform value; **fault** if active lanes disagree |

The scalar unit computes loop counters, addresses and descriptors once per
warp; per-lane values (`S2R %laneid`, `%tid`) are scalar-issue but not
uniform (they are lane-varying).

### 3.4 Predicates and special registers

`P0..P7`: one bit per lane; all start true. Predicate-writing instructions
(`SETP.*`, FSETP, VOTE, R2P) ignore the per-lane predicate (they cannot be
predicated). `P7` is the destination of `FCHK`.

Special registers (v1 ids 0–25 in `docs/01-isa.md` §2.4) are kept. v2 adds:

| ID | Name | Meaning | Status |
|---|---|---|---|
| 26 | `%isa_version` | `0x0002_0000` for v2.0 (major[15:8], minor[7:0]) | implemented (G1.1) |
| 27 | `%isa_features` | bitmask: 0 = v2-C numerics, 1 = v2-C addressing, 2 = v2-L, 3 = divergence, 4 = scoped memory model, 5 = FP8, 6 = TF32, 7 = INT4, 8 = subgroup/warp ops | implemented (G1.1) |
| 28 | `%warps_per_cta` | resident warp count for the dispatch | implemented (G1.1) |

A driver or kernel uses `S2R` on 26/27 to select code paths; a v1 machine
returns 0 (or faults) and a v2 machine returns the constants above.

The v2.0 feature bitmask is a contract, not a probe hint.  This reference
machine implements every listed slice and returns `0x0000_01ff`
([Appendix F](#appendix-f--v2-subgroupwarp-ops-and-capability-descriptor));
the constants live in `aurora_asm.isa.ISA_VERSION` / `ISA_FEATURES` and are
mirrored by `kIsaVersion` / `kIsaFeatures` in the gem5 interpreter.  A v1
image assembled with `--isa v1` is described as version `0x0001_0000` with a
zero feature mask; the `S2R` words themselves are ordinary v1 encodings, so a
capability probe can be shipped in a v1 binary.  See §8.3 item 4 and
[`capability.py`](../sw/aurora_asm/capability.py) for the emitted
`.note.aurora.isa` descriptor.

### 3.5 Register ABI (initial, to be frozen by G2)

| Registers | Convention |
|---|---|
| `R0` | hardwired zero |
| `R1..R3` | scratch / parameter-pointer temporaries |
| `R4..R11` | argument and return registers (pairs for 64-bit) |
| `R12..R15` | scratch |
| `R16..R31` | callee-saved |
| `R32..R47` | vector/tensor temporaries (`V8..V11`) |
| `R48..R63` | caller-saved vector/tensor scratch |
| `UR0..UR15` | uniform temporaries |
| `UR16..UR63` | uniform callee-saved |

Function calls are still reserved in v2.0 (the v1 `CALL` opcode remains
reserved); the ABI above is the G2 starting point and may change until the
G2 ABI freeze.

## 4. Divergence and reconvergence

### 4.1 Mask stack

Each warp owns a mask stack of depth 8. An entry is

```
{ reconv_pc : u32,      // byte PC of the region's BSYNC instruction
  saved_mask : u32,     // active mask at BSSY
  wait_mask  : u32,     // lanes parked at the region boundary (BSYNC/PBREAK)
  pending    : [(u32 mask, u32 pc), ...]  // reference-model continuation list
}
```

A `BSSY` push that would exceed depth 8, a `BSYNC`/`PBREAK` with no open
region, a `BSYNC` that is not the innermost region's `reconv_pc`, a lane that
arrives at the region boundary twice, a divergent branch with no open region,
and a region whose non-exited lanes can never reconverge are
illegal-instruction faults (code 1). `BAR.SYNC` while any open region is split
or waiting is a `BARRIER_DEADLOCK` fault (code 5), because the warp can never
satisfy the barrier as a convergent unit.

### 4.2 Instructions

| Instruction | Encoding | Semantics |
|---|---|---|
| `BSSY <reconv>` | CTRL op 10, `imm18` = signed half-word delta from PC+8 to the reconvergence PC (the same convention as `BRA`; v2-L would recompute it as imm32) | Push `{reconv_pc = PC+8+8*imm18, saved_mask = active mask, wait_mask = 0, pending = []}`. The target must be the 8-byte-aligned `BSYNC` instruction that closes the region; a `BSSY` is not predicable. Depth 8; a ninth push is an overflow fault. The reference slice permits an arbitrary structured region body between `BSSY` and `BSYNC` (the original proposal required the guarded branch at PC+8; that restriction is relaxed because loops with `PBREAK` need a region body before the branch). |
| `BRA.P` / `@P BRA` | CTRL op 1 (v1); a predicate prefix on op 0 has the same rule | If the predicate selects all active lanes the branch is uniform and takes the target. If it is false for all active lanes, execution falls through. If it selects a strict, non-empty subset and a region is open, the branch diverges: the taken lanes jump to the target and the fall-through mask with the next PC is appended to the innermost region's `pending` list. A divergent branch with no open region is an illegal instruction. |
| `BSYNC` | CTRL op 11 | The current active mask joins the innermost region's `wait_mask`; the current path ends. If a continuation is pending it resumes (LIFO); otherwise the region reconverges when `saved_mask & ~exited_mask` is covered by `wait_mask`, the entry is popped, and execution continues at `reconv_pc + 8` with the reconverged mask. A `BSYNC` is not predicable and must execute at the innermost region's `reconv_pc`; otherwise illegal instruction. |
| `PBREAK` | CTRL op 16, guard through `PE`/`PI`/`pred` | Lanes for which the guard holds leave the current path and park in the innermost region's `wait_mask`; the remaining lanes continue at PC+8. If every active lane breaks, the path is finished and the region is treated as if `BSYNC` had arrived. A `PBREAK` outside a region is illegal instruction. |
| `BARA`/`BAR.SYNC` | CTRL op 4 | Must be executed with a *convergent* warp: all lanes of the warp that are still alive participate. A warp that arrives at a barrier while any open region is split or waiting faults (`BARRIER_DEADLOCK`, code 5); software must reconverge before barriers. |

Ordering of the paths of a divergent branch is **not architecturally visible**
except through the memory model. The reference emulator executes the taken
path first and resumes pending fall-through paths in LIFO order; hardware may
interleave at any instruction boundary. Software may not rely on the order.

### 4.3 Structured control flow

v2.0 requires structured control flow. The reference toolchain splits the
rules into **static** checks (assembler errors) and **dynamic** checks
(runtime faults):

Static, enforced by `assembler.validate_divergence` (always on; disable with
`assemble(..., check_divergence=False)` or `--no-check-divergence`):

- `BSSY`/`BSYNC` nest properly; a region's `BSYNC` is outside all inner
  regions;
- a `BSSY`'s reconvergence target is exactly the `BSYNC` that closes it,
  is forward and 8-byte aligned;
- a `PBREAK` is statically inside at least one open region;
- at most 8 regions are open at any point in the instruction stream.

The LLVM shader compiler performs the same structural checks while emitting a
kernel (see [`12-llvm-compiler.md`](12-llvm-compiler.md)): it models the mask
stack in emitted order, rejects a program that would exceed depth 8, rejects a
region-less divergent branch, and rejects irreducible CFGs before lowering.
The reference canonical shape has a distinct unconditional loop preheader; a
conditional guard block cannot also be a divergent loop's preheader.

Dynamic, enforced by the reference emulator and the gem5 interpreter:

- mask-stack overflow (push at depth 8) and underflow (pop with no region);
- a `BSYNC` executed at anything other than the innermost region's target;
- a lane arriving at the region boundary twice;
- a divergent branch with no open region;
- a `PBREAK` with no open region;
- an unreachable reconvergence target: when the last path finishes, every
  non-exited lane of `saved_mask` must be in `wait_mask` (an `EXIT`/`KILL`
  lane is removed from the reconverged mask instead).

These static rules are necessary but not sufficient: an unstructured branch
can jump over or into a region. Such a program is caught dynamically when the
wrong `BSYNC` executes, when the stack overflows/underflows, or when the
region cannot reconverge; otherwise the behaviour is that of the mask-stack
model (the reference model has no independent per-lane PCs). The reference
model also accepts a divergent **backward** branch inside a region: the
fall-through mask is appended to the region's continuation list instead of
requiring re-entry through `BSSY`. Since a lane that has fallen into a
continuation no longer executes, the pending masks are pairwise disjoint and
the list is bounded by the 32 lanes of a warp.

### 4.4 Forward progress

- The scheduler must be **weakly fair** over runnable path contexts and ready
  warps: a context that is continuously runnable is eventually issued.
- A lane that has executed `EXIT`/`KILL` is never revived and never
  participates in a later reconvergence or barrier.
- A spin loop whose exit predicate depends on another divergent path of the
  **same warp** cannot make progress (the other path must be scheduled for the
  value to change). v2.0 defines this as a software bug: use `VOTE`,
  `SHFL`, a barrier or a reconvergence point for cross-lane communication.
  The reference emulator detects the resulting no-progress run with the
  watchdog (`WATCHDOG_TIMEOUT`, code 7) rather than hanging, and the gem5
  model uses `maxSteps` likewise.
- A warp waiting at `BSYNC` does not block other warps or other path contexts
  of the same warp from issuing.

### 4.5 Warp-wide operations and subgroups

Warp-wide ops (`VOTE.*`, `SHFL.*`, `MATCH.ANY`, `BALLOT.SYNC`, `REDUX`) operate
on the **active mask of the issuing instruction**, not on the whole warp. They
are not predicated (an `@P` prefix is a static assembler error and a raw word
with `PE=1` is an `ILLEGAL_INSTRUCTION` fault). `SHFL` reads inactive lanes as
their own value (v1 rule, kept). v2 adds:

| Op | Semantics |
|---|---|
| `MATCH.ANY` | ballot of lanes whose value equals the issuing lane's value, within the active mask |
| `REDUX.ADD/MIN/MAX/AND/OR/XOR` | warp reduction of a 32-bit value over the active mask into a uniform value; `REDUX` writes `URd`. `ADD` wraps modulo 2^32, `MIN`/`MAX` are signed 32-bit, the rest are bitwise |
| `BALLOT.SYNC` | like `VOTE.BALLOT` but requires convergent execution; faults otherwise |

Subgroup width is not a v2.0 concept: all warp ops are 32-lane with masks.

**Encoding (implemented reference slice).** The three v2 ops reuse reserved
AISA v1 class-4 MISC opcodes, so no v1 word changes meaning and a v1 machine
faults on them as reserved:

| Class | Op | Mnemonic | Operands | Encoding |
|---|---|---|---|---|
| 4 | 18 | `BALLOT.SYNC` | `Rd, Psrc` | `rd` = destination GPR, `pred` = source predicate; `imm18`/`typ`/`sat`/`abs`/`neg`/`rd_uni` reserved, zero |
| 4 | 19 | `MATCH.ANY` | `Rd, Ra` | `rd` = destination GPR, `ra` = source GPR or `URa`; reserved fields zero |
| 4 | 22 | `REDUX.<sel>` | `URd, Ra` | `rd_uni=1`, `rd` = uniform destination, `ra` = source GPR or `URa`, `imm18[2:0]` = selector (0 `ADD`, 1 `MIN`, 2 `MAX`, 3 `AND`, 4 `OR`, 5 `XOR`), `imm18[17:3]` reserved |

`BALLOT.SYNC` is the only warp op with a convergence requirement: it faults
with `ILLEGAL_INSTRUCTION` (code 1) when any open mask-stack region is split
(a pending fall-through path or lanes parked at a boundary).  `MATCH.ANY` and
`REDUX` are legal on a diverged warp and see exactly the current active mask;
`REDUX` never writes a per-lane register.  The defined v1 shuffle forms
(`SHFL.IDX/UP/DOWN/XOR`, MISC op 6..9) remain the shuffle/broadcast mechanism
— `SHFL.IDX Rd, Ra, 0` is the broadcast form and `SHFL.XOR` the butterfly.
The vector `isa_v2_subgroup` covers every selector, both masks and a divergent
`MATCH.ANY`/`REDUX` pair.  The LLVM shader compiler lowers the bounded SPIR-V
`OpGroupNonUniform*` surface onto these primitives (`VOTE.ALL/ANY/BALLOT`,
`SHFL.*`, `MATCH.ANY`, `REDUX.*`, `POPC`/`CLZ`/`BREV` and active-mask walks);
the RefBackend executes the same active-mask semantics.  `SHFL` reads an
inactive or out-of-range source as the issuing lane's own value in the
emulator, RefBackend and RTL.

## 5. Addressing and memory model

### 5.1 Flat 64-bit addresses

v2.0 makes **all pointers 64-bit flat virtual addresses**:

- Global, local and parameter memory use a 64-bit VA container. Arithmetic is
  performed modulo 2^64 (`LEA.64`, `IADD64`, `ISUB64`).
- The address of a memory operation is `base_pair + sign_extend(imm18)` for
  64-bit v2-C words, and `base_pair + sign_extend(imm32)` for v2-L words. The
  sum wraps modulo 2^64.
- Shared memory is a distinct 32-bit **byte-offset** space accessed by
  `LDS`/`STS`; it is not a VA. Generic pointers do not cover shared memory in
  v2.0 (A64 `generic` is not modelled). A future revision may map shared
  memory into a reserved high VA window.
- The current hardware container is a 48-bit VA and a 40-bit PA
  ([memory model](03-memory-model.md) §2); v2.0 keeps those widths as the
  **G4 target** and requires that `VA[63:48]` is the sign-extension of
  `VA[47]` (canonical). Non-canonical addresses fault (code 3).
- All memory is little-endian. Instructions are little-endian 64-bit (v1 and
  v2-C) or 128-bit (v2-L) words.
- Alignment: 1/2/4/8/16-byte accesses must be naturally aligned;
  misalignment faults with code 2. A 16-byte load/store is *not* required to
  be single-copy atomic (see §5.4).

`LEA.64 rd, ra, rb` (class 7 op 4) is the canonical flat-address add:

```
rd_pair = (ra_pair + zero_extend32(rb)) & 0xFFFF_FFFF_FFFF_FFFF
```

`rb` is a 32-bit unsigned index; it is **zero-extended**, not sign-extended,
so an index of `0xFFFF_FFFF` adds 4 GiB − 1. `rd`/`ra` must be aligned even
pairs; `rb` may be a uniform register. This keeps array indexing in 32 bits
while the base is 64 bits, and makes wraparound explicit.

### 5.2 Address spaces

| Space | Addressing | Instructions |
|---|---|---|
| Global | 64-bit VA | `LDG`/`STG`, atomics, `LDGSTS` |
| Local (per-thread stack/spill) | 64-bit VA | `LDL`/`STL` |
| Shared (workgroup) | 32-bit offset | `LDS`/`STS`, `ATOMS`, `LDSM` |
| Constant | 32-bit offset into a ≤64 KiB bank | `LDC` |
| Parameter | constant bank, offset 0 from the kernel descriptor | `LDC` |
| Instruction | 64-bit VA | fetch |

**Robust access lowering (G5.4, no new ISA).**  Vulkan robust buffer access
and null descriptors are implemented in the compiler with existing memory/ALU
words only: `LDC` reads descriptor ranges/scratch pointers, 64-bit compares
and subtracts form the range predicate, predicated `MOV` selects a zero-load
or discard-store scratch pointer, and predicated `LDG`/`STG`/`ATOM` perform or
suppress each lane's access.  A 64/128-bit vector is guarded as one
all-or-nothing access.  Fixed image descriptor arrays similarly select
constant-bank descriptor offsets/fields with bounded `LDC` + `SETP.EQ` +
predicated `MOV`; sampled-image arrays require a warp-uniform descriptor
offset while storage-image arrays may vary per lane.  The RTL SIMTCore latches
that uniform TEX/TXL/TLD descriptor address from the active lane when the
instruction issues; no ISA word changes.

### 5.3 Atomics

`ATOM` (global) and `ATOMS` (shared) take an explicit scope and memory order:

```
ATOM.{ADD,MIN,MAX,AND,OR,XOR,EXCH,CAS}.{RELAXED,ACQ,REL,ACQ_REL}.{CTA,GPU,SYS}
```

- Widths 1, 2, 4 and 8 bytes; `MIN`/`MAX` are signed for `.S*` types and
  unsigned for `.U*`; FP `FADD`/`FMIN`/`FMAX` atomics are defined for FP32 in
  v2.0 and are open for FP16/FP64.
- 16-byte atomics (`EXCH.128`, `CAS.128`) are defined syntactically but are
  **deferred to G4** because no current path can guarantee 16-byte atomicity.
- An RMW is atomic at its scope: no other access at that scope observes an
  intermediate state. `RED` is the same operation without a return value.
- The default order for an unqualified v1 `ATOM` is `ACQ_REL` at `GPU` scope
  (matching the v1 "sequentially consistent at device scope" statement).
- v1 `ATOM` selectors keep their encodings (`imm18[2:0]`); scope and order
  ride the v2-L `scope`/`flags` fields.

The G1.4 reference slice implements the scoped forms in 64-bit v2-C words
(§7.3, §9.6): widths 1/2/4 bytes for global/shared `ATOM`/`ATOMS`/`RED`, plus
all eight 8-byte selectors in the reference emulator.  The executable RTL
word encoding (`ATOM`/`RED`/`ATOMS`) implements all eight 8-byte selectors for
global and shared memory; 64-bit MIN/MAX are unsigned for `.U64` and signed
for `.S64` (the memory `S` bit), matching the class-7 64-bit ALU signedness
contract.  Scoped class-7 64-bit RTL decode and 16-byte atomics (`typ=7`)
assemble but are illegal instructions (code 1) in the RTL and rejected by the
compiler, per the deferral above.  The default unqualified v1
`ATOM`/`ATOMS`/`RED` keep their v1 word encoding and therefore keep their
`ACQ_REL`-at-`GPU` meaning; scoped code uses the explicit forms.

### 5.4 Ordering

v2.0 is a **release/acquire scope model**:

1. **Coherence.** Per address, all accesses are in a single total order
   (SC per location). A read returns the value of the last write before it in
   that order that is not ordered after the read.
2. **Atomicity.** A naturally aligned access of 1/2/4/8 bytes is single-copy
   atomic. A 16-byte load/store may be observed in two 8-byte pieces unless it
   is an atomic instruction.
3. **Release/acquire.** A release operation at scope *S* (a `STG.REL.<S>`,
   `ATOM.*.REL.<S>`, or `MEMBAR.REL.<S>`) makes every prior write of that lane
   visible to a thread that performs an acquire at scope *S'* where *S'* is at
   least as strong as *S* and observes the release (by reading its value or a
   later value in coherence order, or via a fence). Atomics are always
   `ACQ_REL` unless a weaker order is requested.
4. **Fences.** `MEMBAR.ACQ_REL.<S>` orders all prior accesses before all later
   accesses at scope *S*; `MEMBAR.ACQ`/`MEMBAR.REL` are one-sided. Scope
   inclusion: `CTA ⊆ GPU ⊆ SYS`; ordering at a weaker scope does not order
   accesses at a stronger scope.
5. **Program order** is respected per lane for same-address accesses and for
   release/acquire ordering of different addresses.
6. **No thin air.** Causality cycles are forbidden (the model is
   release/acquire, not value speculation).

Operational visibility rule (the statement the litmus runner checks): *a write
W becomes visible to an acquire A at scope S when A reads W or a write later
than W in the coherence order of W's address and the release/acquire chain
between W and A is at scope S or stronger.* A release without a matching
acquire orders nothing.

Expected outcomes for the G1.4 litmus corpus (`relaxed` = unqualified loads/
stores; `ar` = `STG.REL.GPU`/`LDG.ACQ.GPU`):

| Litmus | Relaxed allowed | Acq/rel allowed |
|---|---|---|
| MP (message passing) | `r1=1, r2=0` | forbidden |
| SB (store buffering) | `r1=0, r2=0` | forbidden |
| LB (load buffering) | `r1=1, r2=1` | forbidden with acq/rel on both sides |
| IRIW | independent readers disagree | forbidden at one scope with fences |
| WRC | write-to-read causality | forbidden with acq/rel |
| RWC | read-to-write causality | forbidden with acq/rel |

These expectations are frozen here and are executable in
`tests/litmus/corpus.py`; `tests/litmus/run_litmus.py` runs every
(test × style × scope) variant and rejects a forbidden outcome.  The G1.4
reference slice decodes, validates and executes the scoped loads/stores,
atomics and `MEMBAR`/`FENCE` forms in both the Python emulator and the gem5
interpreter (§9.6), **but both models are still sequentially consistent**.
They have one single-copy-atomic store and no per-scope visibility window, so
`MEMBAR` is an ordering no-op and the runners observe only an SC outcome.
`--model sc` in the litmus runner therefore requires the observed outcome to be
SC-producible; a weak/TSO-aware model uses `--model weak`, which accepts any
permitted outcome and still fails on a forbidden one.  The independent
bounded model in `tests/litmus/weak_model.py` now implements `sc`, `tso`
(bounded FIFO per-thread store buffer with forwarding and release/acquire
fence semantics) and `weak` (the conservative bounded store-buffer slice;
equals `tso` here), adds LB and WRC canonical cases plus explicit `seq_cst`
MP/SB stand-ins lowered to AISA `ACQ_REL`/`ACQ`/`REL`, and validates
scope/order/field faults.  **RTL note (G4.3 + G5.xd):** the bring-up CU
implements the CTA/GPU/SYS `MEMBAR`/`FENCE` ordering (CTA drains the per-CU
LSU, GPU/SYS drain/write back the L2 and invalidate the L1Ds); the opt-in
G5.xd profile (`AURORA_WEAK_MEM=1`) adds the bounded class-7 RTL decode and
weak visibility/store-buffer slice on the existing LSU/L1/L2 path, while the
default profile still rejects legal class-7 scoped loads code 1.  See
[`03-memory-model.md`](03-memory-model.md#34-scoped-rtl-fences-g43-second-increment)
and §9.6 for the RTL slice and its honest gaps.

### 5.5 Cache operators

v2-L load/store qualifiers (spec-only):

| Qualifier | Meaning |
|---|---|
| `.CA` | cache at all levels (default) |
| `.CG` | cache at device/L2 only, bypass L1 |
| `.CS` | streaming; evict-first |
| `.LU` | last use; invalidate after read |
| `.CV` | volatile; bypass caches |
| `.WB` | write-back (default for stores) |
| `.WT` | write-through |
| `.ACQ`/`.REL` | acquire/release order at the scope in the instruction |

An unqualified v1 `LDG`/`STG` maps to `.CA`/`.WB` with relaxed order.

### 5.6 v1 compatibility mapping

| v1 construct | v2 meaning |
|---|---|
| `MEMBAR.CTA/GPU/SYS` | `MEMBAR.ACQ_REL.CTA/GPU/SYS`; the encoding is unchanged and the reference models are SC, so the fence has no observable effect |
| `ATOM`/`ATOMS` | `ACQ_REL` at `GPU` scope |
| 32-bit shared offsets | unchanged |
| `LDG`/`STG` 64-bit pairs | unchanged, addresses are already 64-bit containers |

The v1 RTL's best-effort SoC-scope atomics remain a G4 item; the v2 model
requires the scope to be honoured or the operation to fault.

## 6. Data formats and numerics

### 6.1 Format table

| Format | Name | ebits | mbits | bias | inf | canonical qNaN | max finite | min subnormal |
|---|---|---|---|---|---|---|---|---|
| FP32 | binary32 | 8 | 23 | 127 | yes | `0x7FC00000` | 3.4028235e38 | 2^-149 |
| FP16 | binary16 | 5 | 10 | 15 | yes | `0x7E00` | 65504 | 2^-24 |
| BF16 | bfloat16 | 8 | 7 | 127 | yes | `0x7FC0` | 3.3895314e38 | 2^-133 |
| FP8 | E4M3 | 4 | 3 | 7 | no | `0x7F` | 448 | 2^-9 |
| FP8 | E5M2 | 5 | 2 | 15 | yes | `0x7E` | 57344 | 2^-16 |
| TF32 | tensor float | 8 | 10 | 127 | yes | `0x7FC00000` (container) | `0x7F7FE000` | 2^-149 (container) |
| INT8 | two's complement | — | 7 | — | — | — | 127 | -128 |
| UINT8 | unsigned | — | 8 | — | — | — | 255 | 0 |
| INT4 | two's complement | — | 3 | — | — | — | 7 | -8 |
| UINT4 | unsigned | — | 4 | — | — | — | 15 | 0 |

Default rounding is **round-to-nearest, ties-to-even (RNE)**. Denormals are
supported (gradual underflow, no flush-to-zero). Signed zero is preserved.
Every NaN input (quiet or signalling) produces the format's canonical quiet
NaN; NaN payload propagation is **not** specified in v2.0. Conversions to
integers round toward zero and saturate; integer-to-integer narrowing
saturates to the destination range; `.SAT` on FP conversions clamps to
`[0,1]` (v1 rule).

TF32 is a binary32 **container**: the largest finite code is `0x7F7FE000`
(3.4028233e38), the smallest subnormal is binary32's 2^-149, and the 13 low
container bits are ignored on read and zero on write. TF32 has no separate
rounding mode: `F2F.TF32` uses the same integer RNE contract as the other
narrow formats, preserves infinities and overflows to infinity when RNE
carries past the largest finite code.

### 6.2 FP8 E4M3 and E5M2

The two FP8 formats are the OCP-style 8-bit floats:

- **E4M3**: sign, 4-bit exponent (bias 7), 3-bit mantissa. There is no
  infinity: exponent field 15 with mantissa 7 is the only NaN encoding
  (`0x7F`/`0xFF`, fraction payload 7). Exponent field 15 with mantissa 0–6 is
  finite (256–448). Maximum finite 448 = `0x7E`; minimum normal 2^-6; minimum
  subnormal 2^-9.
- **E5M2**: sign, 5-bit exponent (bias 15), 2-bit mantissa. Exponent field 31
  is infinity (`0x7C`/`0xFC`) or NaN (any other payload, canonical `0x7E`).
  Maximum finite 57344 = `0x7B`; minimum normal 2^-14; minimum subnormal
  2^-16.

**Conversion F32 → FP8** is saturating:

| Input | E4M3 result | E5M2 result |
|---|---|---|
| NaN | `0x7F` / `0xFF` | `0x7E` / `0xFE` |
| +inf / -inf | `0x7E` / `0xFE` (max finite) | `0x7C` / `0xFC` |
| magnitude > max finite + half ulp | `0x7E` / `0xFE` | infinity |
| magnitude in `[max finite - half ulp, max finite + half ulp]` | rounds to `0x7E` | rounds to max finite |
| value rounding into the E4M3 NaN pattern (e.g. 465–480) | `0x7E` (saturate) | n/a |
| magnitude < half min subnormal | signed zero | signed zero |

The reference algorithm is integer-based and normative (it is implemented
bit-exactly in `sw/aurora_asm/emu.py`):

```
significand, lsb_exp = f32 significand and exponent of its LSB
exponent = lsb_exp + bit_length(significand) - 1
emin = 1 - bias; emax = (2^ebits - 2) - bias
target_lsb = max(exponent, emin) - mbits
M = round_to_nearest_even(significand / 2^(target_lsb - lsb_exp))
if M carried: M >>= 1; exponent += 1
if exponent > emax: saturate (max finite) or infinity
if exponent < emin: subnormal -> exponent field 0, mantissa M
else: exponent field = exponent + bias, mantissa = M - 2^mbits
```

**Conversion FP8 → FP32** is exact: every FP8 value is representable in
binary32, including subnormals. The result is placed in the destination
register; the source is `ra[7:0]`.

**Instructions (verified slice, class 7):**

| Op | Mnemonic | Semantics |
|---|---|---|
| 0 | `F2F.E4M3 Rd, Ra` | `Rd[7:0] = fp8_e4m3(Ra as f32)`, `Rd[31:8] = 0` |
| 1 | `F2F.E5M2 Rd, Ra` | `Rd[7:0] = fp8_e5m2(Ra as f32)` |
| 2 | `FP82F.E4M3 Rd, Ra` | `Rd = f32(fp8_e4m3(Ra[7:0]))` |
| 3 | `FP82F.E5M2 Rd, Ra` | `Rd = f32(fp8_e5m2(Ra[7:0]))` |

Example codes: `1.0 → 0x38` (E4M3), `448 → 0x7E`, `464 → 0x7E` (tie to
even), `480 → 0x7E` (saturation); `1.0 → 0x3C` (E5M2), `57344 → 0x7B`,
`65520 → 0x7C` (overflow to infinity).

### 6.3 FP16 and BF16

FP16 and BF16 use the same narrow-format algorithm with the table's
parameters. FP16 arithmetic (`FADD.F16`, `FMUL.F16`) computes the exact result
in binary32 and rounds once to FP16; addition and multiplication of two FP16
values are exact in binary32, so no double rounding occurs. BF16 has no
arithmetic in v2.0: widen with `BF162F` (or the equivalent 16-bit left shift)
and use FP32. `BF162F` is exact, including bfloat16 subnormals, which widen
below binary32's minimum normal and become binary32 subnormals.

The v1 conversion ops (`F2F.F16`, `F2F.F32`, `F2F.BF16`, `FADD.F16`,
`FMUL.F16`) and the class-7 `BF162F` widening use this integer contract in
both the reference emulator and the gem5 interpreter (they previously faulted
in gem5; see §9).

### 6.4 TF32

TF32 is an **operand interpretation**, not a storage format: it reuses a
32-bit FP32 container with the low 13 mantissa bits ignored/zeroed (8-bit
exponent, 10-bit mantissa, bias 127). `F2F.TF32` rounds an FP32 value to TF32
(RNE on the 10-bit mantissa) and writes the container; MMA reads TF32
containers. TF32 has FP32's exponent range and gradual underflow; rounding is
the integer narrow-format contract of §6.2, so a carry out of the mantissa
increments the exponent, a tie rounds to the even mantissa, and an RNE carry
past `0x7F7FE000` produces signed infinity. NaN inputs (quiet or signalling,
any payload) become the sign-preserving canonical quiet NaN `0x7FC00000`
(`0xFFC00000` for a negative input); infinities are preserved. `TF322F`
interprets a container: the low 13 bits are ignored, a non-zero 10-bit
mantissa is canonicalised to the same quiet NaN, an all-zero mantissa with an
all-ones exponent is infinity, and every other container is already a valid
binary32 value. Non-goal for v2.0: TF32 arithmetic outside MMA.

| Op | Mnemonic | Semantics |
|---|---|---|
| 5 | `F2F.TF32 Rd, Ra` | `Rd = tf32_round(Ra as f32)` (RNE, canonical NaN, overflow to inf) |
| 6 | `TF322F Rd, Ra` | `Rd = f32(Ra as tf32 container)` (low 13 bits ignored, NaN canonicalised) |

### 6.5 INT8 and INT4

- INT8/UINT8 are two's-complement/unsigned 8-bit integers.
- INT4/UINT4 are 4-bit; **8 values are packed per 32-bit register**, element 0
  in bits `[3:0]`, element *n* in bits `[4n+3:4n]`. MMA fragments use that
  packing.
- `I2I.S8`/`I2I.U8` sign-extend the 32-bit source and saturate it to
  INT8/UINT8, writing the narrow value in `Rd[7:0]` and zeroing `Rd[31:8]`.
  `I2I.S4`/`I2I.U4` do the same to INT4/UINT4 in `Rd[3:0]` and zero the upper
  bits. Signedness is selected by the mnemonic and saturation is implicit:
  the v2-C `typ`/`sat` fields remain reserved and zero.
- `PACK.S4`/`PACK.U4` read eight **signed int8** byte lanes from a GPR pair
  (element 0 = bits `[7:0]` of the low word) and write eight saturated INT4
  nibbles. `UNPACK.S4`/`UNPACK.U4` invert the operation: eight nibbles become
  eight int8 byte lanes of a destination pair, sign-extended for `.S4` and
  zero-extended for `.U4`.
- Integer conversions saturate; integer arithmetic wraps modulo the width
  unless `.SAT` is given. `PACK.U4` from a negative int8 saturates to zero,
  and `PACK.S4` clamps to `[-8, 7]`.
- Dot products accumulate in INT32; `MMA` integer accumulation wraps modulo
  2^32 (a `.SAT` variant saturates).

| Op | Mnemonic | Operands | Semantics |
|---|---|---|---|
| 8 | `I2I.S8` | `Rd, Ra` | signed 32 → saturated INT8 in `Rd[7:0]` |
| 9 | `I2I.U8` | `Rd, Ra` | signed 32 → saturated UINT8 in `Rd[7:0]` |
| 10 | `I2I.S4` | `Rd, Ra` | signed 32 → saturated INT4 in `Rd[3:0]` |
| 11 | `I2I.U4` | `Rd, Ra` | signed 32 → saturated UINT4 in `Rd[3:0]` |
| 12 | `PACK.S4` | `Rd, Ra_pair` | 8 int8 byte lanes → 8 INT4 nibbles |
| 13 | `PACK.U4` | `Rd, Ra_pair` | 8 int8 byte lanes → 8 UINT4 nibbles |
| 14 | `UNPACK.S4` | `Rd_pair, Ra` | 8 INT4 nibbles → 8 sign-extended int8 byte lanes |
| 15 | `UNPACK.U4` | `Rd_pair, Ra` | 8 UINT4 nibbles → 8 zero-extended int8 byte lanes |

### 6.6 Tensor/MMA implications

v2.0 keeps the v1 fragment ABI: A = 16×K, B = K×8, C/D = 16×8, lane-linear
packing (see [`mma.md`](mma.md)) and extends it with formats:

| MMA | K | A regs/lane | B regs/lane | C/D regs/lane | Status |
|---|---|---|---|---|---|
| `MMA.M16N8K16.S8` | 16 | 2 | 1 | 4 (INT32) | v1 implemented |
| `MMA.M16N8K16.F16` | 16 | 4 | 2 | 4 (FP32) | v1 emulator only |
| `MMA.M16N8K8.TF32` | 8 | 4 | 2 | 4 (FP32) | spec-only |
| `MMA.M16N8K32.E4M3/E5M2` | 32 | 4 | 2 | 4 (FP32) | spec-only |
| `MMA.M16N8K32.S4/U4` | 32 | 2 | 1 | 4 (INT32) | spec-only |

FP8 MMA requires software-managed scaling: v2.0 defines per-tensor scale
factors applied with `FMUL` before the MMA (no implicit scale state) and
optional `MMA.SCALE.A/B` registers in a later revision. Accumulation is FP32
for FP8/TF32 and INT32 for INT8/INT4. Fragment bases must satisfy the
alignment rules of §3.1; a misaligned fragment is an illegal instruction.

## 7. Encoding

### 7.1 Dual decode

```
fetch 8 bytes at PC
if word[63:60] == 7 and word[59:54] == 0x3f:   // v2-L marker
    fetch 8 more bytes at PC+8; decode the 128-bit v2-L word
elif word[63:60] == 7:                          // v2-C extension
    decode the 64-bit class-7 word (v2-C)
else:
    decode the 64-bit word exactly as AISA v1
```

- Class 7 (SYS) was **reserved** in v1: a v1-only decoder faults on it and the
  v1 assembler emits no class-7 instruction (except reserved `BSSY`/`BSYNC`,
  which are class 3). Therefore class 7 is a safe escape.
- v1 words keep their field layout and meaning (§7.2); a v2 machine executes
  them unchanged.
- A v2 binary that uses v2-C or v2-L faults on a v1 machine with
  `ILLEGAL_INSTRUCTION`; there is no mode bit to set.

### 7.2 v1 64-bit word (unchanged)

See [`01-isa.md`](01-isa.md) §3. Fields: class 63:60, op 59:54 (bit 5 =
immediate form), PE 53, PI 52, pred 51:49, rd 47:43, ra 41:37, rb 35:31,
rc 30:26, imm18 25:8, typ 7:5, sat 4, abs/neg 3:0.

### 7.3 v2-C: 64-bit class-7 extension (implemented)

Same field layout as v1 with `class = 7`. The defined opcodes are listed in
§9.1, §9.6 and Appendix A. `op = 0x3f` is reserved as the v2-L marker;
`op = 16..20` are the scoped-memory reference slice, `op = 21..30` are the
bounded 64-bit integer ALU slice (§9.9), and `op = 31..62` remain reserved and
fault. For every v2-C instruction except the scoped-memory and 64-bit ALU
opcodes:

- `typ`, `sat` and the four `abs/neg` bits are **reserved and must be zero**;
- `rd_uni` must be zero (uniform destinations are illegal); `ra_uni`/`rb_uni`
  select uniform sources where the instruction allows them;
- `PE/PI/pred` implement the v1 predicate rule;
- a non-zero reserved field is an illegal instruction (checked by both
  implementations).

**Scoped-memory exception (G1.4).** Class-7 opcodes 16..20 are the scoped
memory-order reference slice and give the reserved fields a defined meaning
instead of requiring zero:

| Field | Scoped `LDG`/`STG`/`ATOM`/`RED`/`ATOMS` meaning |
|---|---|
| `typ[2:0]` | v1 memory width/signedness (0=U8, 1=S8, 2=U16, 3=S16, 4=U32, 5=S32, 6=U64, 7=128) |
| `sat` | reserved, must be zero |
| `abs_a:neg_a` | scope: 0=`CTA`, 1=`GPU`, 2=`SYS`, 3=reserved/fault |
| `abs_b:neg_b` | order: 0=`RELAXED`, 1=`ACQ`, 2=`REL`, 3=`ACQ_REL` |
| `imm18` | signed byte offset (`LDG`/`STG`) or atomic selector (`ATOM`/`RED`/`ATOMS`; byte offset must be zero) |
| `rd_uni`, `rc` (load/store) | reserved, must be zero; `rd` is reserved on stores and `RED` |

Opcode map: 16=`LDG.<order>.<scope>`, 17=`STG.<order>.<scope>`,
18=`ATOM.<sel>.<order>.<scope>`, 19=`RED.<sel>.<order>.<scope>`,
20=`ATOMS.<sel>.<order>.<scope>`.  A load accepts `RELAXED`/`ACQ` only and a
store accepts `RELAXED`/`REL` only; the assembler does not offer the other
combinations and a raw word with one faults.  `MEMBAR`/`FENCE` stay in the v1
class-3 op 6 word: `imm18[2:0]`=scope, `imm18[4:3]`=order
(0=`ACQ_REL`, 1=`RELAXED`, 2=`ACQ`, 3=`REL`), `imm18[17:5]`=reserved.  The
legacy `imm18` 0/1/2 encodings are exactly `ACQ_REL.CTA/GPU/SYS`, so every v1
`MEMBAR` word is unchanged.  These fields are the v2-C reference-slice
encoding; the 128-bit v2-L proposal (§7.4) keeps its separate `scope` and
`flags` fields.

### 7.4 v2-L: 128-bit words (frozen)

**Frozen by G1.1.** A v2-L instruction is two little-endian 64-bit halves and
must be 16-byte aligned. `lo` is at `PC`, `hi` at `PC+8`:

```
lo (PC+0)
 63:60  = 0x7            v2 escape (class 7)
 59:54  = 0x3f           v2-L marker
 53:50  = class[3:0]     0=ALU 1=FP 2=MEM 3=CTRL 4=MISC 5=TEX 6=MMA
                         7=UNIFORM 8=SYSTEM 9=VECTOR 10..15 reserved
 49:44  = op[5:0]        64 opcodes per class
 43:36  = rd[7:0]        register index 0..255
 35:28  = ra[7:0]
 27:20  = rb[7:0]
 19:12  = rc[7:0]
 11:4   = typ[7:0]       format / width / address-space selector
 3:0    = 0              reserved

hi (PC+8)
 63:32  = imm32          signed immediate / offset / 32-bit selector
 31     = PE
 30     = PI
 29:27  = pred[2:0]
 26:24  = scope[2:0]     0=CTA 1=GPU 2=SYS
 23:21  = round[2:0]     0=RNE 1=RZ 2=RD 3=RU 4=SAT_RNE
 20:18  = cacheop[2:0]   CA/CG/CS/LU/CV/WB/WT
 17:16  = flags[1:0]     acquire/release
 15:12  = abs/neg[3:0]
 11:8   = aux[3:0]       instruction-specific
 7:0    = 0              reserved
```

Detection is a two-step check: `lo[63:60] == 0x7` **and**
`lo[59:54] == 0x3f`. A bare 64-bit class-7 word with `op = 0x3f` and no
second half is therefore not a valid instruction; the 64-bit disassembler
renders it as `.dword` and a 64-bit executor faults. Once the marker matches,
the decoder reads 16 bytes and validates:

| Field | Frozen rule |
|---|---|
| `lo[3:0]`, `hi[7:0]` | reserved, must be zero (a non-zero value is an illegal instruction) |
| `rd/ra/rb/rc` | 8-bit index; v2.0 implements `R0..R63`, an index ≥ 64 is an illegal instruction |
| vector operands (`Vn`) | encoded as the base GPR index `4n`; the base must be 4-aligned and ≤ 60, otherwise illegal |
| `imm32` | sign-extended for offsets/addresses; `MOV.S32` writes its low 32 bits |
| `PE/PI/pred` | the v1 predicate rule; every implemented v2-L op is predicable |
| `scope` | 0=`CTA`, 1=`GPU`, 2=`SYS`; 3..7 illegal for every implemented memory op |
| `flags[1:0]` | memory order 0=`RELAXED`, 1=`ACQ`, 2=`REL`, 3=`ACQ_REL`; a load accepts 0/1 and a store 0/2 |
| `round`, `cacheop`, `aux`, `absneg` | reserved by the reference slice; must be zero |

The v2-L class namespace is separate from the v1 4-bit `class` values:

| Class | Name | Reference-slice status |
|---|---|---|
| 0 | ALU | `IADD.S32`, `ISUB.S32`, `IMUL.S32`, `MOV.S32` |
| 1 | FP | spec-only |
| 2 | MEM | `VLD.128`, `VST.128` (with `.RELAXED`/`.ACQ`/`.REL` and `.CTA`/`.GPU`/`.SYS`) |
| 3 | CTRL | spec-only (32-bit PC-relative branches) |
| 4 | MISC | spec-only |
| 5 | TEX | spec-only |
| 6 | MMA | spec-only |
| 7 | UNIFORM | spec-only |
| 8 | SYSTEM | spec-only |
| 9 | VECTOR | `VMOV.128`, `VADD.S32x4`, `VSUB.S32x4`, `VAND.128`, `VOR.128`, `VXOR.128` |
| 10..15 | reserved | illegal instruction |

The reference-slice opcode map is [Appendix E](#appendix-e--v2-l-opcode-map-reference-slice).

Consequences:

- **8-bit register fields** reach `R0..R255`; v2.0 implements `R0..R63` and
  `UR0..UR63`, and a register index above 63 is an illegal instruction.  The
  v1/v2-C 5-bit words still reach only `R0..R31`, so dual decode keeps its
  compatibility guarantee.
- **8-bit `typ`** can name every format, address space and access width without
  overloading the mnemonic; the assembler still emits readable suffixes.
  The reference slice implements `typ=0` (`.S32x4` vector lanes / `.S32`
  scalar) and `typ=7` (`.128`); any other `typ` on an implemented opcode is an
  illegal instruction.
- **32-bit immediate** covers byte offsets, 32-bit constants and ±2 GiB
  branches (the branch half is spec-only). 64-bit constants come from the
  constant bank (`LDC.64`) or two `MOV`s.
- Branch targets: `BRA`/`BRA.P` take a signed byte displacement from `PC+16`
  (`imm32`), `JMP` takes an absolute 32-bit byte address. Targets must be
  8-byte aligned (16-byte if the target is a v2-L word). **Spec-only:** the
  reference slice has no v2-L control-flow class, so v2-L code branches with
  the dual-decoded v1 64-bit `BRA`/`BRA.P` words.
- The 16-byte alignment keeps a v2-L instruction inside one 64-byte cache
  line and makes fetch/predecode a two-cycle fixed pattern.

Why 128-bit rather than a 64-bit-plus-extension format: the register file,
`typ` and `imm32` requirements do not fit a 64-bit word without an escape per
instruction; a fixed 16-byte length keeps decode simple and LLVM MC work
bounded. The layout is frozen; the cost is instruction-fetch bandwidth for
v2-L-heavy code, which the G3 model must measure (open decision 1, §11).

### 7.5 Constant pools

`LDC.64 Rd, [offset]` loads 64-bit constants from the kernel constant bank
(≤64 KiB). A v2-L `MOV Rd, imm32` gives zero/sign-extended 32-bit constants.
A future v2.x may add a PC-relative literal pool; v2.0 does not.

## 8. Assembler syntax and migration

### 8.1 Registers and operands

`R0..R63`, `UR0..UR63`, `P0..P7`, `V0..V15`, special registers `%laneid`, ...
`[Rbase+imm]` memory operands; a 64-bit base is an even pair. Pairs are written
as the even register (`R4` means `R4:R5`).

### 8.2 Mnemonics and suffixes

```
F2F.E4M3   R4, R1              ; f32 -> FP8 E4M3, low byte
FP82F.E5M2 R6, R4              ; FP8 E5M2 low byte -> f32
F2F.TF32   R8, R1              ; f32 -> TF32 container (RNE)
TF322F     R9, R8              ; TF32 container -> f32
BF162F     R10, R11            ; bf16 low half -> f32
I2I.S8     R12, R1             ; signed 32 -> saturated INT8
PACK.S4    R14, R16            ; 8 int8 bytes in R16:R17 -> 8 INT4 nibbles
UNPACK.U4  R18, R20            ; 8 UINT4 nibbles in R20 -> 8 bytes in R18:R19
LEA.64     R22, R24, R26       ; 64-bit base + zero-extended 32-bit index
LDG.64     R10, [R4+8]         ; one naturally aligned 8-byte value
STG.64     [R4], R10

; scoped 64-bit v2-C forms (implemented reference slice, §9.6)
LDG.ACQ.GPU R10, [R4]
STG.REL.SYS [R4], R10
ATOM.ADD.ACQ_REL.GPU R9, [R4], R8
MEMBAR.ACQ_REL.GPU

; v2-L 128-bit forms (implemented reference slice, §9.7)
.align 16
IADD.S32    R40, R32, R33
MOV.S32     R63, 0x12345678
VMOV.128    V8, V0
VADD.S32x4  V4, V0, V1
VAND.128    V12, V8, V0
VLD.128.ACQ.GPU  V4, [R40+0x10]
VST.128.REL.SYS  [R40-8], V12

; spec-only v2-L/spec forms (not accepted by the current assembler)
BSSY 0x120
@P0 BRA 0x100
BSYNC
UADD UR4, UR2, UR3
VADD.F32x4 V4, V0, V1
```

Suffix grammar: `OP[.type][.scope][.order][.cacheop]`. Types: `.F32`, `.F16`,
`.BF16`, `.E4M3`, `.E5M2`, `.TF32`, `.S8/.U8/.S16/...`, `.S4/.U4`, `.64`,
`.128`. Scopes: `.CTA/.GPU/.SYS`. Orders: `.ACQ/.REL/.ACQ_REL/.RELAXED`.
Cache ops: `.CA/.CG/.CS/.LU/.CV/.WB/.WT`. Vector types add a width:
`.S32x4` (implemented), `.F32x4`, `.F16x8`, `.S8x16`, `.S4x32` (spec-only).
An immediate-form v2-L `MOV.S32 Rd, imm32` accepts a signed value or a raw
32-bit pattern (like the v1 `imm18` convention).

### 8.3 Migration

1. **Source compatibility.** v1 source assembles unchanged with the v1 target.
   The v2 target adds mnemonics; it does not change v1 mnemonics.
2. **Binary compatibility.** v1 images run on v2 hardware unchanged. v2 images
   do not run on v1 hardware (class-7 fault). A v2 image that contains only v1
   words is identical to a v1 image.
3. **Toolchain mode (implemented).** The assembler CLI takes `--isa v1|v2`
   (default `v1`) and a source file may raise the target with `.isa v2`.
   `v1` rejects class-7 (v2-C), v2-L and `R32..R63` operands, so a v1 image
   cannot accidentally contain a v2-only word. `v2` is a strict superset:
   every v1 program assembles byte-identically. For backward compatibility the
   Python library's `assemble()` keeps `isa="auto"` as its default (the
   historical permissive behaviour); pass `isa="v1"`/`"v2"` to select a target
   explicitly. The emulator accepts both (it is the dual-decoded machine).
4. **Capability detection (implemented in the reference models).**
   `S2R %isa_version` returns `0x0002_0000` and `%isa_features` returns the
   bitmask of §3.4; `S2R %warps_per_cta` returns the dispatch's warp count.
   The constants are exposed by `aurora_asm.isa.ISA_VERSION` /
   `ISA_FEATURES` and by the capability descriptor below.
5. **ELF / metadata (implemented in the toolchain, not consumed by a loader
   yet).** `e_flags` bit 0 marks an AISA v2 image.  The assembler emits two
   artifacts:

   * `--elf-note FILE` writes the `.note.aurora.isa` ELF note: name
     `Aurora\0`, type 1, and a 16-byte descriptor
     `{u32 isa_version, u32 isa_features, u32 e_flags, u32 reserved=0}`;
   * `--capability FILE` writes the documented `aurora-isa` JSON metadata
     (`format`, `isa`, `isa_version`, `isa_features`, `e_flags`,
     `feature_names`, `kernel`, `entry`).

   The same fields also appear in the `--json` listing, and
   `aurora_asm.capability.build_note()` / `parse_note()` round-trip them.
   The kernel descriptor `num_gprs` still grows to 64 and a future `flags`
   word selects v2; the 40-byte descriptor is unchanged for v1 images.  No
   ELF loader, driver or hardware reads the note today (see §9.4).
6. **Deprecations.** None in v2.0. The v1 generic `LD`/`ST` remain
   global-only; v2 code uses `LDG`/`STG` with scopes.

## 9. Reference slices (implemented and verified)

Six G1 increments are implemented in `sw/aurora_asm/{isa,assembler,emu}.py`,
in the gem5 interpreter
(`thirdparty/aurora-gem5/src/dev/aurora/aurora_isa.cc`), and in the golden
vector corpus: the **64-bit compatibility slice** (the original five class-7
instructions plus the retrofitted narrow-format conversions; §9.1), the
**numeric-format slice** (class-7 TF32, BF16 widening and INT8/INT4
conversion/packing; §9.1), the **divergence reference slice** (class-3
`BSSY`/`BSYNC`/`PBREAK`; §9.5) and the **scoped-memory reference slice**
(class-7 scoped loads/stores/atomics plus `MEMBAR`/`FENCE`, and the litmus
corpus; §9.6), and the **v2-L 128-bit slice** (the frozen word layout,
`V0..V15` aliasing, `R32..R63` addressing, vector ALU/bitwise ops and 128-bit
loads/stores; §9.7).  The **subgroup/warp and capability slice** (§9.8) adds
`BALLOT.SYNC`, `MATCH.ANY`, the six `REDUX` selectors, `S2R
%isa_version`/`%isa_features`/`%warps_per_cta` and the `.note.aurora.isa` /
`aurora-isa` descriptor.  The G1 reference slices did not change RTL; the
bounded class-7 64-bit integer ALU slice (§9.9) is the first RTL execution of
class-7 64-bit ops and also enables the v1 64-bit ALU words.

### 9.1 Instructions

| Class | Op | Mnemonic | Operands | Semantics |
|---|---|---|---|---|
| 7 | 0 | `F2F.E4M3` | `Rd, Ra` | FP32 → FP8 E4M3, saturating, RNE; `Rd[7:0]`, upper bits zero |
| 7 | 1 | `F2F.E5M2` | `Rd, Ra` | FP32 → FP8 E5M2, RNE |
| 7 | 2 | `FP82F.E4M3` | `Rd, Ra` | FP8 E4M3 `Ra[7:0]` → FP32 |
| 7 | 3 | `FP82F.E5M2` | `Rd, Ra` | FP8 E5M2 `Ra[7:0]` → FP32 |
| 7 | 4 | `LEA.64` | `Rd_pair, Ra_pair, Rb` | 64-bit base + zero-extended 32-bit index, modulo 2^64 |
| 7 | 5 | `F2F.TF32` | `Rd, Ra` | FP32 → TF32 container, RNE on 10 bits, canonical NaN, overflow → inf |
| 7 | 6 | `TF322F` | `Rd, Ra` | TF32 container → FP32 (low 13 bits ignored, NaN canonicalised) |
| 7 | 7 | `BF162F` | `Rd, Ra` | BF16 `Ra[15:0]` → FP32, exact (including bf16 subnormals) |
| 7 | 8 | `I2I.S8` | `Rd, Ra` | signed 32 → saturated INT8 in `Rd[7:0]`, upper bits zero |
| 7 | 9 | `I2I.U8` | `Rd, Ra` | signed 32 → saturated UINT8 in `Rd[7:0]` |
| 7 | 10 | `I2I.S4` | `Rd, Ra` | signed 32 → saturated INT4 in `Rd[3:0]` |
| 7 | 11 | `I2I.U4` | `Rd, Ra` | signed 32 → saturated UINT4 in `Rd[3:0]` |
| 7 | 12 | `PACK.S4` | `Rd, Ra_pair` | 8 signed int8 byte lanes → 8 saturated INT4 nibbles (element 0 in bits [3:0]) |
| 7 | 13 | `PACK.U4` | `Rd, Ra_pair` | 8 signed int8 byte lanes → 8 saturated UINT4 nibbles |
| 7 | 14 | `UNPACK.S4` | `Rd_pair, Ra` | 8 INT4 nibbles → 8 sign-extended int8 byte lanes |
| 7 | 15 | `UNPACK.U4` | `Rd_pair, Ra` | 8 UINT4 nibbles → 8 zero-extended int8 byte lanes |

Reserved: class 7 `op = 31..62`; `op = 0x3f` is the v2-L marker. Opcodes
16..20 are the scoped-memory reference slice (§7.3, §9.6), so the reserved
fields become scope/order there; opcodes 21..30 are the bounded 64-bit integer
ALU slice (§9.9), which uses the selector/signedness fields described there.
For the 16 numeric instructions in this table `typ`, `sat`, `abs/neg` and
`rd_uni` are reserved and must be zero; an unsupported form faults. `LEA.64`, `PACK.S4/U4` and
`UNPACK.S4/U4` require aligned even register pairs; scalar sources
(`LEA.64`'s index and `UNPACK`'s packed word) may be uniform, and a source
pair may be a uniform pair. The integer ops saturate and write only the
narrow field (upper destination bits are zero), matching the FP8 convention.

The window also **completes** v1 numerics in the gem5 interpreter: `F2F.F16`,
`F2F.F32`, `F2F.BF16`, `FADD.F16` and `FMUL.F16` were previously
illegal-instruction faults there and now use the same integer conversion
contract as the reference emulator (§6.2–6.3). This is a reference-model
alignment, not an instruction-set change.

Known v1 clarification adopted (documented, not changed): `MOV`'s immediate
form places the raw 18-bit pattern in the destination (zero-extension of the
encoded pattern), while `IADD`/`ISUB` sign-extend it. Code that needs
`0xFFFF_FFF0` must build it explicitly; the v2 assembler documents this.

### 9.2 Golden vectors

| Vector | Program | Coverage |
|---|---|---|
| `isa_v2_numerics` | `thirdparty/aurora-gem5/tests/programs/isa_v2_numerics.s` | 32 FP32 inputs × 8 conversions (E4M3/E5M2/FP16/BF16 both directions) + 6 FP16 arithmetic results; zeros, signed zeros, subnormals, ties, max finite, overflow, ±inf, NaN |
| `isa_v2_numeric2` | `thirdparty/aurora-gem5/tests/programs/isa_v2_numeric2.s` | 20 FP32 inputs through `F2F.TF32`/`TF322F` and BF16 narrow/widen, 20 int32 inputs through `I2I.S8/U8/S4/U4`, 4 int8 pairs through `PACK.S4/U4`+`UNPACK.S4/U4`; RNE ties (down/up/carry), subnormal underflow/normalisation, max-finite overflow to ±inf, NaN payloads, signed/unsigned saturation boundaries, INT4 nibble order |
| `isa_v2_mem64` | `thirdparty/aurora-gem5/tests/programs/isa_v2_mem64.s` | `LDG.64`/`STG.64` round-trip and immediate offsets; `LEA.64` carry/wraparound/zero-extension; one golden window covers inputs, round-trip and results |
| `isa_v2_divergence` | `thirdparty/aurora-gem5/tests/programs/isa_v2_divergence.s` | nested divergent if/else (2 levels), `BSYNC` reconvergence and mask snapshots, predicated lanes after reconvergence, a uniform branch inside a region, and 8 simultaneously open regions (depth limit) |
| `isa_v2_loop_break` | `thirdparty/aurora-gem5/tests/programs/isa_v2_loop_break.s` | per-lane `PBREAK` loop break with different exit iterations, uniform loop back-edge, reconvergence to the full mask |
| `isa_v2_scoped_mem` | `thirdparty/aurora-gem5/tests/programs/isa_v2_scoped_mem.s` | scoped 32/64-bit `LDG`/`STG` round-trips, 32/64-bit global `ATOM`/`RED` and shared `ATOMS` old/new values including a 64-bit CAS, and every `MEMBAR`/`FENCE` order/scope form |
| `isa_v2_vecreg` | `thirdparty/aurora-gem5/tests/programs/isa_v2_vecreg.s` | all 32 lanes: `VADD/VSUB.S32x4`, `VAND/VOR/VXOR.128`, `VMOV.128`, `VLD.128[.ACQ.GPU]`/`VST.128[.REL.GPU]` with a signed imm32 offset, the `V0`/`V8`/`V9`/`V11`/`V15` aliases (R0..R3, R32..R35, R36..R39, R44..R47, R60..R63) and `R0` staying zero through a vector write |
| `isa_v2_r64` | `thirdparty/aurora-gem5/tests/programs/isa_v2_r64.s` | scalar `IADD/ISUB/IMUL/MOV.S32` entirely in `R32..R63` (with imm32 negative/raw patterns and 32-bit wrap), `V10/V12/V15` reads, `V0` proving `R0` is hardwired, and a 128-bit reload into a fresh high register group |
| `isa_v2_subgroup` | `thirdparty/aurora-gem5/tests/programs/isa_v2_subgroup.s` | `BALLOT.SYNC` under a lane predicate, `MATCH.ANY` grouping, all six `REDUX` selectors read back from `URd`, `SHFL.IDX` broadcast, `SHFL.XOR` butterfly, and `MATCH.ANY`/`REDUX` on a divergent even/odd path (path masks, not the full warp) |
| `isa_v2_capability` | `thirdparty/aurora-gem5/tests/programs/isa_v2_capability.s` | `S2R %isa_version` = `0x0002_0000`, `%isa_features` = `0x0000_01ff`, `%warps_per_cta` = 1; the same constants are emitted by the toolchain descriptor |
| `litmus_mp`, `litmus_sb`, `litmus_lb`, `litmus_iriw`, `litmus_wrc`, `litmus_rwc` | `tests/litmus/programs/` (generated from `tests/litmus/corpus.py`) | four-warp litmus corpus at `GPU` scope with `STG.REL`/`LDG.ACQ` on the causally ordered accesses; the expected window is the emulator's SC outcome, checked by the runner to be in the permitted set |
| `litmus_mp_relaxed`, `litmus_mp_fence` | `tests/litmus/programs/` | the same MP program with explicit `RELAXED` scoped accesses and with plain accesses plus `MEMBAR.ACQ_REL.GPU`, exercising the scoped-op and fence encodings on gem5 |

Expected images come from the reference emulator (`sw/aurora_asm/golden.py`);
nothing is hand-computed.

### 9.3 Evidence

Commands and results (recorded for the G1 status update):

```
# unit + golden-vector corpus (V0, reference semantics)
PYTHONPATH=sw python3 -m unittest discover -s tests
# -> Ran 348 tests, OK (skipped=5)
#    (the isolated build worktree needed the pinned picorv32 submodule
#     checked out for the two test_gpu_mcu checks; no source test changed)
#    The slice's own modules:
PYTHONPATH=sw python3 -m unittest tests.test_aisa_v2 tests.test_asm_sim \
    tests.test_arch_gate
# -> Ran 177 tests, OK

# litmus corpus: 54 (test x style x scope) variants
tests/litmus/run_litmus.sh --check-programs
# -> PASS: 54 litmus variants, only permitted outcomes
#    (0 weak-only outcome(s) observed under the SC model)

# host-side C++ interpreter vs the same golden vectors (pre-check)
thirdparty/aurora-gem5/tests/run_isa_test.sh
# -> PASS: AISA interpreter matched all golden vectors (32 after the held-out
#    timing increment appended five holdout_* vectors to the 27 v2-era set)

# rebuild the shared gem5 binary with the Aurora EXTRAS overlay (the rootless
# toolchain PATH/LD_LIBRARY_PATH selects the uv Python)
REPO=$(pwd)
(cd thirdparty/gem5 && \
  PATH=/home/aq/ws/gpu/.worktrees/gem5/.tools/venv/bin:\
/home/aq/ws/gpu/.worktrees/gem5/.tools/uv-python/cpython-3.13.18-linux-x86_64-gnu/bin:\
/home/aq/ws/gpu/.worktrees/gem5/.tools/bin:$PATH \
  LD_LIBRARY_PATH=/home/aq/ws/gpu/.worktrees/gem5/.tools/uv-python/\
cpython-3.13.18-linux-x86_64-gnu/lib:$LD_LIBRARY_PATH \
  scons build/RISCV/gem5.opt -j"$(nproc)" \
    EXTRAS="$REPO/thirdparty/aurora-gem5/src")
# -> SCONS_EXIT=0
# In this isolated worktree the pinned thirdparty/gem5 submodule is not
# initialised, so the pre-existing rootless checkout at
# .worktrees/gem5/.tools/gem5 was refreshed with the same aurora_isa.{cc,hh}
# (the sync_into_gem5.sh layout) and rebuilt with the identical scons
# command.  The interpreter change forced a full rebuild there
# (SCONS_EXIT=0, then one incremental relink after the final edit).

# mandatory gate: native gem5 L0, all 32 vectors, strict
GEM5_OPT=/home/aq/ws/gpu/thirdparty/gem5/build/RISCV/gem5.opt \
RISCV=/home/aq/ws/gpu/.tools/riscv/usr/bin \
LD_LIBRARY_PATH=/home/aq/ws/gpu/.worktrees/gem5/.tools/uv-python/cpython-3.13.18-linux-x86_64-gnu/lib \
thirdparty/aurora-gem5/tests/run_arch_gate.sh --strict
# -> GATE PASS all 0x20 vectors (9 v1 + 10 v2-slice vectors, including
#    isa_v2_vecreg, isa_v2_r64, isa_v2_subgroup and isa_v2_capability,
#    + 8 litmus + 5 holdout timing vectors)
#    gate log: build/gem5/gate-run/run.log
```

The gem5 gate compares the memory result window, not GPRs; the emulator unit
tests cover register results, the mask snapshots and the conversion corner
cases.  The vector also exposed and fixed a gem5-only bug: shared-memory
`LDS`/`STS`/`ATOMS` were routed through guest physical memory (so shared
offset 0 aliased firmware memory).  They now use the interpreter's separate
shared array, matching the Python emulator.  No RTL build or RTL change is
part of this evidence.

### 9.4 What is *not* verified

- The scoped memory **operations** are implemented and validated (§9.6), but
  there is **no weak/TSO model**: the reference emulator and the gem5
  interpreter are sequentially consistent, so fences have no observable
  ordering and only SC-producible litmus outcomes occur.  Real weak-model
  semantics, scope-aware visibility and RTL fences are G4.
- Cache operators (`.CA/.CG/.CS/.LU/.CV/.WB/.WT`, §5.5) remain spec-only; the
  reference slice accepts no cache-op suffix.
- The v2-L reference slice (§9.7) covers ALU, VECTOR and MEM only. The v2-L
  FP/CTRL/MISC/TEX/MMA/UNIFORM/SYSTEM classes, `round`/`cacheop`/`aux`/
  `absneg`, `VADD.F32x4` and the wider vector types (`.F16x8`, `.S8x16`,
  `.S4x32`) are spec-only. The vector unit has no separate register file and
  no 128-bit atomic; a 16-byte access is not single-copy atomic.
- The FP8/TF32/INT4 MMA shapes (§6.6) and the uniform arithmetic datapath
  (`UADD`, ...) have no implementation. The numeric slice verifies operand
  conversion and packing only, not tensor-core execution; `REDUX` writes the
  existing uniform register file (observed with `MOV Rd, URd`) but does not
  add a general scalar ALU.
- The G3.3/G3.3b RTL increments implement the same mask-stack semantics in
  `SIMTCore` (`BSSY`/`BSYNC`/`PBREAK`, depth 8, a 32-entry per-region
  continuation list) and the §4.5 subgroup/warp ops (`BALLOT.SYNC`,
  `MATCH.ANY` and all six `REDUX` selectors) over the active/path mask,
  including the `BALLOT.SYNC` convergence fault and per-lane EXIT codes
  observed through `S2R %exitcode`. They are exercised by
  `tests/run_g3_sim.py` (`g3_divergence.s`, `g3_divergence_peel.s`,
  `g3_divergence_fault.s`) and `tests/run_g3_subgroup_sim.py`
  (`g3_subgroup.s`, `g3_exitcode.s` and two fault vectors). One intentional
  implementation difference remains: the RTL does not fetch and inspect the
  `BSSY` target word at push time; a bad target is caught when the wrong
  `BSYNC` executes (dynamic check) instead of at the `BSSY`. Per-thread PCs
  remain spec-only. No synthesis or performance claim follows from these
  slices.
- The capability/ABI **proposal** is implemented by the toolchain and the
  reference models (§3.4, §8.3 item 5, §9.8), but no ELF loader, driver or
  hardware path consumes `e_flags` or `.note.aurora.isa` yet; a v2 image is
  selected only by the source target/CLI.  Debug conventions remain
  spec-only.
- Subgroup/warp ops are implemented for 32-lane warps (§9.8).  **Per-thread
  PCs remain spec-only (D4).**  Subgroup width is not configurable in v2.0.

### 9.5 Divergence reference slice (G1.2)

The class-3 divergence instructions and the mask stack of §4 are implemented
in the reference assembler/emulator and in the gem5 interpreter. The
structured-CFG rules of §4.3 are static assembler errors; the remaining rules
are runtime faults. The architectural mask-stack depth is 8.

| Class | Op | Mnemonic | Encoding | Semantics |
|---|---|---|---|---|
| 3 | 10 | `BSSY <reconv>` | `imm18` = signed half-word delta from PC+8 | push a region; target must be its closing `BSYNC` |
| 3 | 11 | `BSYNC` | no operands | arrive at the innermost region and resume/reconverge |
| 3 | 16 | `PBREAK` | `PE`/`PI`/`pred` guard | guarded lanes leave the region and wait for reconvergence |

`BSSY`/`BSYNC` are not predicable; `PBREAK` is the predicated form. Mask-stack
overflow/underflow, a `BSYNC` at the wrong address, double arrival, a
divergent branch/`PBREAK` with no region, and an unbalanced region fault with
`ILLEGAL_INSTRUCTION` (code 1). `BAR.SYNC` on a divergent warp faults with
`BARRIER_DEADLOCK` (code 5).

Directed negative tests live in `tests/test_aisa_v2.py`
(`TestDivergenceCFG`, `TestDivergenceEmu`); they cover overflow/underflow,
misnesting, a divergent spin-wait (`WATCHDOG_TIMEOUT`, not a hang) and the
barrier guard. The two passing vectors above are the gate evidence; a fault
cannot be a pass/fail gate vector because the gate firmware requires
`STATUS_DONE`.

### 9.6 Scoped-memory reference slice (G1.4)

The ordering model of §5.4 is executable for the **operations**, not yet for a
weak memory system: the assembler, the Python reference emulator and the gem5
interpreter decode and validate scoped loads/stores, scoped atomics and
`MEMBAR`/`FENCE`, and both models execute the memory operation with the v1
width/selector semantics.  Both models remain sequentially consistent, so the
scope/order metadata adds no observable ordering (see §5.4 and §9.4).

| Class | Op | Mnemonic | Operands | Semantics |
|---|---|---|---|---|
| 7 | 16 | `LDG.<order>.<scope>[.type]` | `Rd, [Ra+off]` | global load; `order` is `RELAXED` or `ACQ` |
| 7 | 17 | `STG.<order>.<scope>[.type]` | `[Ra+off], Rb` | global store; `order` is `RELAXED` or `REL` |
| 7 | 18 | `ATOM.<sel>.<order>.<scope>[.type]` | `Rd, [Ra], Rb[, Rc]` | scoped global RMW; same eight selectors as v1; returns the old value |
| 7 | 19 | `RED.<sel>.<order>.<scope>[.type]` | `[Ra], Rb[, Rc]` | scoped global reduction; no destination |
| 7 | 20 | `ATOMS.<sel>.<order>.<scope>[.type]` | `Rd, [Ra], Rb[, Rc]` | scoped shared-memory RMW; returns the old value |
| 3 | 6 | `MEMBAR.<order>.<scope>` / `FENCE.<order>.<scope>` | — | scope fence; `MEMBAR.CTA/GPU/SYS` are the legacy `ACQ_REL` words |

Scope is `CTA`/`GPU`/`SYS`; order is `RELAXED`/`ACQ`/`REL`/`ACQ_REL`.  The
word encoding is the §7.3 scoped-memory exception: `typ` is the v1 width,
`abs_a:neg_a` is the scope, `abs_b:neg_b` is the order, `sat` is reserved.
Widths 1/2/4/8 are implemented for atomics; a 16-byte atomic assembles but is
an `ILLEGAL_INSTRUCTION` in both models.  A 64-bit atomic/load/store uses the
usual even register pair.  `RED` writes no register.

Both implementations fault (code 1) on: a scope value of 3; a non-zero `sat`
bit; `REL`/`ACQ_REL` on a load; `ACQ`/`ACQ_REL` on a store; a 16-byte atomic;
a non-zero atomic byte offset; `rd_uni` on a load or atomic destination; a
non-zero `rd` on a store or `RED`; the class-7 immediate-form opcode bit; and
a `MEMBAR` with a non-zero reserved `imm18[17:5]` or scope 3.  The assembler
rejects every order/scope token combination not listed above, so those cases
only reachable from a raw word are the runtime faults.

**Opt-in RTL slice (G5.xd).** The default RTL keeps class-7 scoped forms
illegal and implements its conservative `MEMBAR` path.  The separate
`AURORA_WEAK_MEM=1` profile (single CU × four warps, physical global
addresses, default serial 64 B L2, separate build directories) decodes these
class-7 operations onto the existing LSU/L1/L2 path with a bounded two-entry
per-warp FIFO store buffer/visibility window, release drain, acquire local
L1D visibility invalidate and local CTA vs top-level GPU/SYS fence ordering
points; atomics remain device-scope SC.  It accepts only 32-bit scoped
`LDG`/`STG` and the existing 32/64-bit scoped atomics, and faults code 1 on
other widths/scopes/orders/fields (see docs/03 §3.4b).  This is not a full
production weak/TSO model; see docs/06 §9 for the independent store-buffer
model, RTL MP/SB/IRIW differentials and honest gaps.

#### Litmus corpus and runner

`tests/litmus/corpus.py` holds MP, SB, LB, IRIW, WRC and RWC as small AISA
programs.  Each test runs one role per warp in a single 128-thread workgroup
(four warps; the only concurrency either model has) and writes its observed
values to 0x2000; RWC also checks the final value of `x` at 0x1000.  Every
test has three styles (`relaxed`, `acqrel`, `fence`) and three scopes
(`CTA`, `GPU`, `SYS`), giving 54 variants.  The frozen weak outcomes are:

| Test | Permitted only when relaxed | Forbidden with acq/rel or fences |
|---|---|---|
| MP | `r1=1, r2=0` | `r1=1, r2=0` |
| SB | `r1=0, r2=0` | `r1=0, r2=0` |
| LB | `r1=1, r2=1` | `r1=1, r2=1` |
| IRIW | `r1=1, r2=0, r3=1, r4=0` | the same |
| WRC | `r1=1, r2=1, r3=0` | the same |
| RWC | `r1=1, r2=1, final x=1` | the same |

`tests/litmus/run_litmus.py` executes every variant under the emulator,
rejects an outcome outside the permitted set, and (in the default
`--model sc`) rejects a weak-only outcome.  `--model weak` is the switch a
future TSO/weak model will use.  A unit test also calls the checker with each
frozen weak outcome to prove that the acq/rel/fence variants reject it.  The
gem5 gate runs the representative checked-in programs
(`tests/litmus/programs/litmus_*_acqrel.s`, plus the MP relaxed and fence
variants and `isa_v2_scoped_mem.s`); its golden window is the emulator's SC
outcome, which the runner has already checked is permitted.

Evidence for this slice is recorded in §9.3: the Python suite, the standalone
C++ interpreter check and the native gem5 L0 gate all pass with the new
vectors.  The model is still SC, so observing only the SC outcome is expected,
not a fence failure; the litmus files are the reusable corpus for the G4 weak
model and RTL.

### 9.7 v2-L 128-bit vector / 64-register reference slice (G1.1, G1.6)

The frozen §7.4 layout is implemented in the reference assembler, the Python
emulator and the gem5 interpreter.  The slice deliberately covers the three
things the 128-bit word exists for — 8-bit register fields, a 32-bit immediate
and a 128-bit vector view — with one small coherent instruction family per v2-L
class:

| Class | Op | Mnemonic | Operands | Semantics |
|---|---|---|---|---|
| 0 (ALU) | 0 | `IADD.S32` | `Rd, Ra, Rb` | `Rd = (Ra + Rb) mod 2^32`; reaches `R0..R63` |
| 0 | 1 | `ISUB.S32` | `Rd, Ra, Rb` | `Rd = (Ra − Rb) mod 2^32` |
| 0 | 2 | `IMUL.S32` | `Rd, Ra, Rb` | `Rd = (Ra × Rb) mod 2^32` |
| 0 | 3 | `MOV.S32` | `Rd, imm32` | `Rd = imm32[31:0]` (signed or raw pattern) |
| 2 (MEM) | 0 | `VLD.128[.order][.scope]` | `Vd, [Ra_pair + simm32]` | 16-byte global load into `R4d..R4d+3`; `order` is `RELAXED`/`ACQ` |
| 2 | 1 | `VST.128[.order][.scope]` | `[Ra_pair + simm32], Vb` | 16-byte global store from `R4b..R4b+3`; `order` is `RELAXED`/`REL` |
| 9 (VECTOR) | 0 | `VMOV.128` | `Vd, Va` | copy 16 bytes (four GPRs) |
| 9 | 1 | `VADD.S32x4` | `Vd, Va, Vb` | four independent 32-bit adds, each mod 2^32 |
| 9 | 2 | `VSUB.S32x4` | `Vd, Va, Vb` | four independent 32-bit subtracts |
| 9 | 3 | `VAND.128` | `Vd, Va, Vb` | 128-bit bitwise AND |
| 9 | 4 | `VOR.128` | `Vd, Va, Vb` | 128-bit bitwise OR |
| 9 | 5 | `VXOR.128` | `Vd, Va, Vb` | 128-bit bitwise XOR |

`Vn` is encoded as the base GPR index `4n` in the 8-bit field, so the vector
operand names the same `R4n..R4n+3` group the scalar view uses and there is no
vector register file.  `R0` remains hardwired zero: a write to `V0` clobbers
`R1..R3` but leaves `R0` at zero.  A non-4-aligned vector base, a base above
60, a 128-bit base pair above 62, or a 64-bit word that names `R32+` is
rejected by the assembler and faults in both models.  The 128-bit load/store
uses a 64-bit even pair base and a sign-extended `simm32` byte offset; the
address wraps modulo 2^64 and must be 16-byte aligned (code 2 otherwise).  The
scoped order/scope fields are decoded and validated; as in §9.6 the reference
models are sequentially consistent, so they add no observable ordering.

**Why this set.** The three families exercise every field the layout adds —
the 8-bit `rd/ra/rb`, `typ`, `imm32`, `PE/PI/pred`, `scope` and `flags` — with
the smallest useful semantics: integer vector arithmetic and bitwise ops cover
the scalar-file alias with no new state, `VLD/VST.128` cover the wide memory
path and the 64-bit base pair, and `IADD/ISUB/IMUL/MOV.S32` are the minimal
scalar path that can address `R32..R63`.  Float vector ops, shuffles, 128-bit
atomics, v2-L control flow and the uniform class are deliberately left to G3
and later; they do not change the frozen field layout.

**Compatibility.** A v1 program assembles byte-identically with `--isa v1`
(the CLI default) and `--isa v2`; the emulator executes both because the
machine is dual-decoded.  `--isa v1` rejects class-7 (v2-C) and v2-L
mnemonics, and `.isa v2` raises a file's target.  The Python library keeps
`isa="auto"` as its default for existing callers.

**Evidence.** `tests/test_aisa_v2.py` (`TestV2LEncoding`,
`TestV2LVectorEmu`, `TestV2LR64Emu`, `TestIsaMode`) covers field placement,
round-trip, aliasing, `R0`, predication, scoped forms, misalignment/page
faults and every reserved-field fault.  `tests/test_arch_gate.py` checks the
two vector images independently of the generator.  The golden vectors
`isa_v2_vecreg` (all 32 lanes, per-lane result blocks) and `isa_v2_r64`
(scalar `R32..R63`, `V0/V10/V12/V15`) are in §9.2; the reference emulator
generates the expected windows, the standalone C++ interpreter matches all 25
vectors, and the native gem5 L0 gate runs them with `--strict` (§9.3).  No RTL
was changed or is claimed.

**Not covered by this slice.** The v2-L FP/CTRL/MISC/TEX/MMA/SYSTEM classes,
`round`/`cacheop`/`aux`/`absneg`, `.F32x4`/`.F16x8`/`.S8x16`/`.S4x32`,
128-bit atomics and a separate vector file are spec-only.  ELF integration,
per-thread PCs and the remaining misnamed classes remain open G1/G2 items.

**A3.4c opt-in scale-out extension (64/128-GPR RF, wave64 memory/uniform).**
The frozen v2-L class-2 `VLD.128`/`VST.128` memory forms now execute in the
opt-in RTL `SIMTCore` path as well as the reference models: 16-byte-aligned
64-bit base pair + signed imm32, `.RELAXED`/`.ACQ` load and
`.RELAXED`/`.REL` store orders, CTA/GPU/SYS scope validation, four-register
aligned vector destination/source on the existing bounded 128-bit global
memory LSU path, misalignment fault 2 and page-bounds fault 3.  The opt-in
UNIFORM class (`AURORA_UNIFORM_SCHED=1` with `uregs=64|128`) implements
`UMOV.S32` (imm32) and uniform ALU `UADD/USUB/UAND/UOR/UXOR/USHL/USHR/USAR`
plus `UCOPY.S32` (`UR0..UR127`, `UR0` hardwired zero) once per warp through
the dedicated `UniformScheduler`; these words remain opt-in and loud fault 1
in the default profile/71-way emulator configuration.  The 8-bit v2-L
register fields accept `R0..R127` under the opt-in 128-GPR profile (vector
view `V0..V31`, base `<= 124`); the default 32/64-GPR profiles retain their
existing `R0..R31`/`R0..R63` bounds and invalid indices fault code 1.  The
emulator adds `lanes=32|64`, `gprs=32|64|128`, `uniform_regs=16|64|128`
parameters; the C++ RefBackend executes compiled v1 wave64 kernels with
64-bit lane masks and `Kernel.lanes=64` but rejects v2-L long words loudly
(no long memory/uniform execution in RefBackend).  The `wave64=true`
`CompileOptions` target emits v1 register instructions with 64-lane
`local_invocation_index`/`num_subgroups` math and rejects wide subgroup
primitives that require a 64-bit lane mask; no v2-L compiler lowering is
claimed.  `%lanemask`/warp ballot destinations remain 32-bit (low 32 lanes).

**Distinct G2.10 128-bit global memory contract.** In addition to the v2-L
16-byte-instruction `VLD.128`/`VST.128` reference slice above, the AISA v1
memory word with `typ=7` on global `LDG`/`STG`/`LD`/`ST` now implements a
bounded naturally 16-byte-aligned 128-bit vector contract across the
assembler/emulator, RTL LSU/L1/L2/coalescer, LLVM narrow-address compiler,
RefBackend and Vulkan `SimBackend` (`docs/01-isa.md` §6, `docs/03-memory-model.md`
§5). It uses four contiguous little-endian 32-bit word transactions and an
aligned even four-register GPR window (`R2n..R2n+3`; store source may be an
even uniform UR window `UR2n..UR2n+3`), is explicitly non-atomic, faults code
2 on misaligned active-lane addresses, code 1 on malformed/partial/odd windows
and shared/constant 128-bit forms or 16-byte atomics, and code 3 on aligned
out-of-range bounds. Whole `<4 x i32>`/`<4 x float>` storage-buffer
loads/stores lower to `LDG.128`/`STG.128`, and the `unstructured i64` /
vector-memory rejection boundary for 64-bit integer lowering is unchanged.

### 9.8 Subgroup/warp ops and capability descriptor (G1.2, G1.5)

The §4.5 warp ops and the §3.4 capability registers are implemented in the
same three reference places: `isa.py` (encoding metadata and the feature
constants), `assembler.py` (mnemonics, `--isa v1|v2` enforcement, capability
outputs) and `emu.py`/`aurora_isa.cc` (semantics and faults).  The G3.3b RTL
slice now implements the three warp ops in `SIMTCore` as well (see the RTL
evidence below).  The ops reuse reserved AISA v1 class-4 MISC opcodes, so the
v1 word layout is unchanged and a v1 machine faults on them as reserved.

| Op | Enc | Semantics | Faults |
|---|---|---|---|
| `BALLOT.SYNC Rd, Psrc` | MISC 18, `rd`, `pred` | active-mask ballot of `Psrc`; writes every active lane | `PE=1`, `rd_uni`, `imm18≠0`, any reserved field, or a split mask stack (`ILLEGAL_INSTRUCTION`) |
| `MATCH.ANY Rd, Ra` | MISC 19, `rd`, `ra` | per active lane, ballot of active lanes whose `Ra` equals that lane's value | `PE=1`, `rd_uni`, `imm18≠0`, reserved field |
| `REDUX.<sel> URd, Ra` | MISC 22, `rd_uni=1`, `ra`, `imm18[2:0]` | reduce `Ra` over the active mask into `URd`: `ADD` (mod 2^32), signed `MIN`/`MAX`, `AND`/`OR`/`XOR` | `PE=1`, `rd_uni=0`, `imm18[17:3]≠0`, selector > 5, reserved field |

`BALLOT.SYNC`'s convergence test is dynamic: any open mask region with a
pending continuation or parked lanes is a split warp.  Exited lanes simply do
not participate.  `MATCH.ANY` and `REDUX` are the cross-lane communication
primitives allowed by the forward-progress rule (§4.4); they work under a
divergent mask.  The shuffle/broadcast form is the existing v1 `SHFL` family:
`SHFL.IDX Rd, Ra, 0` broadcasts lane 0 and `SHFL.XOR` is the butterfly; a new
v2 encoding is not needed.

**Capability/ABI.** `S2R %isa_version` / `%isa_features` /
`%warps_per_cta` are implemented in both models.  The toolchain emits the
same descriptor as the `.note.aurora.isa` ELF note (`--elf-note`) and as
`aurora-isa` JSON (`--capability`), and the `--json` listing carries the
same fields.  `capability.py` builds/parses the note and validates its size,
name, type and reserved word.

**Evidence.** `tests/test_aisa_v2.py` (`TestSubgroupEncoding`,
`TestSubgroupSemantics`, `TestSubgroupFaults`, `TestCapabilityABI`) covers
field placement, `--isa v1` rejection, the active/path masks, all six
selectors, signed `MIN`/`MAX`, the divergence fault, raw-word reserved-field
faults, the `S2R` constants, note round-trip/rejection and the CLI outputs.
The golden vectors `isa_v2_subgroup` and `isa_v2_capability` are in §9.2;
the emulator generates their expected windows, the standalone C++ interpreter
matches all 32 vectors, and the native gem5 L0 gate runs them with
`--strict` (§9.3).

**RTL evidence (G3.3b).** `tests/run_g3_subgroup_sim.py` runs `g3_subgroup.s`
over the full 32-lane active mask, a divergent even/odd path mask and a
post-`KILL` 16-lane mask.  Every store word matches the emulator for
`BALLOT.SYNC`, `MATCH.ANY` and all six `REDUX` selectors (including signed
`MIN`/`MAX` and the wrapping `ADD`).  `g3_exitcode.s` exits lanes 0..15 with
codes 1..16, then verifies that a running lane's `S2R %exitcode` reads 0, as
the reference specifies; the emulator's `exit_codes` map records the 16 codes
and the RTL keeps the same per-lane registers internally.  An undefined
`REDUX` selector and a `BALLOT.SYNC` on a split warp both fault with
`ILLEGAL_INSTRUCTION` (code 1).

### 9.9 Bounded 64-bit integer ALU slice (RTL + emulator + toolchain)

The class-0 v1 64-bit words (`IMAD.WIDE`, `IADD64`, `ISUB64`, `SETP.EQ64`)
and class-7 opcodes 4 and 21..31 are implemented in the reference emulator,
the assembler/disassembler, the C++ ISA/RefBackend, the RTL
`SIMTCore`/`ALU64` datapath and a bounded LLVM compiler lowering.  The
encodings keep the v1/v2-C field layout (5-bit register fields, `R0..R31`;
pairs are aligned even/odd GPR bases, low word first).  `R0` remains
hardwired zero: pair base `R0` reads `R0=0` and writes only `R1`.

| Op | Mnemonic | Operands | Semantics |
|---|---|---|---|
| 0/25 | `IMAD.WIDE` | `Rd_pair, Ra, Rb, Rc_pair` | `(Rd:Rd+1) = signed(Ra) * signed(Rb) + (Rc:Rc+1)` mod 2^64 |
| 0/26 | `IADD64` | `Rd_pair, Ra_pair, Rb_pair` | `Rd pair = Ra pair + Rb pair` mod 2^64 |
| 0/27 | `ISUB64` | `Rd_pair, Ra_pair, Rb_pair` | `Rd pair = Ra pair - Rb pair` mod 2^64 |
| 0/28 | `SETP.EQ64` | `Pn, Ra_pair, Rb_pair` | predicate bit = 64-bit equality |
| 7/4 | `LEA.64` | `Rd_pair, Ra_pair, Rb` | base pair + zero-extended 32-bit index mod 2^64 |
| 7/21 | `AND64` | `Rd_pair, Ra_pair, Rb_pair` / `Ra_pair, simm18` | 64-bit bitwise AND; immediate form uses op bit 5, `rb=0`, and the sign-extended 18-bit immediate |
| 7/22 | `OR64` | `Rd_pair, Ra_pair, Rb_pair` / `Ra_pair, simm18` | 64-bit bitwise OR; same immediate form |
| 7/23 | `XOR64` | `Rd_pair, Ra_pair, Rb_pair` / `Ra_pair, simm18` | 64-bit bitwise XOR; same immediate form |
| 7/24 | `SHL64` | `Rd_pair, Ra_pair, Rb` / `Ra_pair, imm18` | `Ra << (Rb & 63)`; immediate form uses `imm18 & 63`, `rb=0` |
| 7/25 | `SHR64` | `Rd_pair, Ra_pair, Rb` / `Ra_pair, imm18` | logical `Ra >> (Rb & 63)`; same immediate form |
| 7/26 | `SAR64` | `Rd_pair, Ra_pair, Rb` / `Ra_pair, imm18` | arithmetic `Ra >> (Rb & 63)`; same immediate form |
| 7/27 | `SETP.NE/LT/LE/GT/GE64` | `Pn, Ra_pair, Rb_pair` | compare; `imm18[2:0]` = selector 0..4 (`NE` ignores signedness), `typ[0]` = 1 unsigned / 0 signed; `.S64`/`.U64` suffixes; `typ[2:1]`, `imm18[17:3]` reserved |
| 7/28 | `SEL64` | `Rd_pair, Ra_pair, Rb_pair, Ps` | per-lane `Pred(Ps) ? Ra : Rb`; the `pred` field is the selector and `PE/PI` must be zero (no `@P` guard) |
| 7/29 sel 0/1 | `SEXT64` / `ZEXT64` | `Rd_pair, Ra` | widen low 32 bits of `Ra` sign-/zero-extended; `rb` must be zero |
| 7/29 sel 2/3 | `NEG64` / `NOT64` | `Rd_pair, Ra_pair` | `-Ra_pair` mod 2^64 / `~Ra_pair`; `imm18[2:0]` = 2/3, `rb` must be zero |
| 7/30 | `MOV64` | `Rd_pair, Ra_pair` | 64-bit pair copy; `rb` must be zero |
| 7/31 sel 0..4 | `MUL64/DIV64/REM64/MIN64/MAX64` | `Rd_pair, Ra_pair, Rb_pair` / `Ra_pair, simm18` | bounded wide-binary group; `rc[3:0]` selects the operation, `rc[4]=1` selects the immediate form (`rb=0`, `simm18` sign-extended to 64), `typ[0]` = 1 unsigned / 0 signed for the operations that use signedness; register form requires `imm18=0` |

The op-31 immediate-form bit in the opcode field is **not** usable: `31 | 0x20`
is `0x3f`, the v2-L long-word prefix.  Op 31 therefore carries its immediate
selector in `rc[4]`; `rc[4:0]` values outside the five defined operations
fault.  The class-7 immediate-form bit (op bit 5) is valid only for opcodes
21..26 (AND/OR/XOR/shifts); every other class-7 word with op bit 5 set
faults (except the `0x3f` v2-L prefix, which is decoded as a long word).
The 64-bit compare (`SETP.*64`), select (`SEL64`) and unary `NEG64`/`NOT64`
have no immediate form.

**64-bit operation semantics.**  All results wrap modulo 2^64.

- **`MUL64` / `MUL64.U64`:** low 64 bits of the 64x64 product modulo 2^64.
  Two's-complement multiplication has identical low 64 bits for signed,
  unsigned and mixed signed×unsigned interpretations, so the `typ[0]`
  selector is accepted and exported for assembler/compiler symmetry but does
  not change the result.  The 128-bit high product and widening multiply are
  deferred.
- **`DIV64` / `DIV64.U64` and `REM64` / `REM64.U64`:** `typ[0]=0` is signed
  division with truncation toward zero; remainder has the sign of the
  dividend (`a - q*b`).  Unsigned selects `typ[0]=1`.  Deterministic corner
  cases: divisor zero yields quotient `0xFFFF_FFFF_FFFF_FFFF` and remainder
  equal to the dividend (both signed and unsigned); the signed overflow
  `INT64_MIN / -1` yields quotient `INT64_MIN` and remainder `0`.  No trap
  or saturation is raised; saturation is deferred.
- **`MIN64` / `MAX64`:** signed or unsigned 64-bit minimum/maximum selected
  by `typ[0]`.
- **`NEG64` / `NOT64`:** two's-complement negate (including `INT64_MIN ->
  INT64_MIN`) and bitwise complement.
- **Immediate forms:** the 18-bit payload is sign-extended to 64 bits before
  the operation; unsigned immediate operations interpret that sign-extended
  bit pattern as unsigned.  Immediate shifts mask the payload with 63.

Every 64-bit pair operand uses an aligned even base.  Per-lane pair bases are
`0,2,...,30`; uniform pairs are `UR0:UR1..UR14:UR15` (base ≤ 14) and uniform
scalar operands (shift counts, `LEA.64` index, `SEXT64`/`ZEXT64` source) are
`UR0..UR15`.  An odd pair base, a pair out of range, a reserved field, an
invalid selector, a non-zero `rb` on an immediate/unused form, or a non-zero
`rc` on a class-7 64-bit ALU word other than the op-31 selector group is
`ILLEGAL_INSTRUCTION` (fault code 1).  `SEL64`/`SETP.*64` cannot carry an `@P`
guard; the other 64-bit ALU ops honour the v1 predicate rule and leave
inactive lanes untouched.  Under divergence every operation applies only to
the instruction's active/guarded lanes and reconverges via the mask stack.

**RTL bounded multi-cycle execution.**  Combinational 64-bit ops keep the
one-cycle `sExec` datapath plus the two-cycle pair writeback (`sExec` low word,
`sAluHi` high word, advancing PC on `sAluHi`).  `MUL64`/`DIV64`/`REM64`
(register or immediate form) use a fixed 64-step iterative unit in `ALU64`
(shift-add multiply; restoring shift/subtract divide producing quotient and
remainder together with signed pre/post negation).  `iterStart` latches the
pair operands/opcode on the `sExec` cycle and raises `busy`; the warp stays in
a dedicated `sAluIter` state for exactly 64 cycles with all 32 lanes stepping
in lockstep.  When `busy` clears, `SIMTCore` writes the low word and captures
the high word for the existing `sAluHi` cycle, then advances PC.  A single
64-bit multiply/divide/remainder instruction therefore adds a fixed bounded
64 cycles plus the normal writeback cycles and stalls new issue on the
single-issue core for that bounded interval; the round-robin/GTO scheduler
resumes immediately afterwards, so latency is finite and fair.  Predicates
and active-lane masks are evaluated once on the instruction's execution mask;
divergence/thread masking, uniform pair/scalar sources and fault checks are
identical to the combinational path.  Faulting encodings never enter
`sAluIter` and never commit a partial pair.  Average register-pair state is
not shared across instructions, and no wide model is required.  Because only
ops that explicitly use `sAluIter`/`sAluHi` enter those states, the default
32-bit/FP/memory kernel cycle contracts are unchanged (vecadd 1,018, saxpy
6,138, shared_reduce 3,066, g3_dual_mem 297 grid cycles).

Implementation notes:

- **Emulator (golden):** `sw/aurora_asm/emu.py` implements the semantics,
  deterministic divide/remainder corner cases and fault checks;
  `tests/test_aisa_v2.py` covers wraparound, bitwise, shifts
  0/31/32/63/64/65/127, signed/unsigned compares, selects, widen/extend,
  negate/not, multiply/divide/remainder/min/max extremes, immediate forms,
  uniform operands, `R0` pair behaviour, predication and raw illegal words.
- **Assembler/ISA:** `sw/aurora_asm/isa.py` has the class-7 opcode metadata,
  op-31 selector/immediate rules and suffix rules; `--isa v1` rejects the
  class-7 forms and v2-only range.
- **RTL:** `hw/src/main/scala/aurora/ALU.scala` (`ALU64`) and `SIMTCore.scala`
  decode/check the words, read pairs (including uniform sources), run the
  bounded iterative multiply/divide/remainder unit or the combinational
  datapath, write the low word in `sExec`/the final `sAluIter` cycle and the
  high word in `sAluHi` through the single register write port, and update
  predicates per lane.  `sAluHi`/`sAluIter` keep the warp in execution until
  both halves commit; faults never commit a partial pair.
- **C++/compiler:** `sw/vulkan` decodes/encodes the class-7 ops in `aisa.hpp`/
  `aisa.cpp`, executes them in `RefBackend`, accepts them in the RTL
  `SimBackend` validator, and the LLVM backend lowers 64-bit
  `add/sub/mul/udiv/sdiv/urem/srem`, `and/or/xor/shift`, signed/unsigned
  `icmp`, `select`, `sext/zext/trunc`, `OpSNegate`/`OpNot` (`NEG64`/`NOT64`)
  and 64-bit `phi`/loops on aligned register pairs.  SPIR-V `OpSMod` (GLSL
  signed `%`) is lowered as `SRem` plus a sign correction.  Constants are
  materialized with positive 18-bit `MOV`/`SHL`/`IADD` sequences so all three
  models agree.  The bounded scalar 64-bit global memory slice (G2.8) adds
  naturally aligned `LDG.U64`/`STG.U64` (and generic `LD`/`ST`) with
  little-endian low/high word split/merge into aligned GPR pairs, dynamic
  indexing, predication/divergence, aligned/misaligned fault checks and 64-bit
  line coalescing; `int64_mem.comp` (`uint64_t`/`int64_t` storage buffers) runs
  on RefBackend and the narrow-address RTL `SimBackend`.  The contract is
  non-atomic split-store: each 8-byte access is two 32-bit word transactions.
  G2.9 adds bounded 64-bit shared loads/stores (`int64_shared.comp`:
  dynamic-index `LDS.64`/`STS.64`, divergence/barrier, little-endian pairs).
  G2.9b extends 64-bit atomics to all eight selectors on global `ATOM`/`RED`
  and shared `ATOMS` (`atomic64.comp`/`atomic64_breadth.comp`, `.U64`/
  `.S64` MIN/MAX, shared `SharedMem` two-word serialised RMW) with naturally
  aligned word-pair RMW across LSU/SharedMem/L1D/L2/backing memory.  G2.10
  adds bounded 128-bit global vector memory (`LDG.128`/`STG.128`/`LD.128`/
  `ST.128`; `<4 x i32>`/`<4 x float>` storage-buffer lowering, four
  little-endian word transactions in aligned even GPR/UR windows, 16-byte
  alignment faults, predication/divergence, line coalescing, non-atomic
  four-word semantics) through the emulator, RTL, compiler and both backends.
  G5.x completes the scalar SPIR-V 64-bit breadth without adding AISA
  opcodes: `OpBitFieldInsert`/`SExtract`/`UExtract`, `OpBitReverse`/
  `OpBitCount`, `OpIAddCarry`/`OpISubBorrow`, `OpUMulExtended`/
  `OpSMulExtended`, GLSL `SAbs`/`SSign`/min/max/clamp and
  `FindILsb`/`FindSMsb`/`FindUMsb`, rotate idioms, exact integer<->binary32
  conversions, 64-bit push constants, and `u64vec2` storage layout lower to
  sequences of the existing 64-bit ALU/memory words plus 32-bit
  `POPC`/`CLZ`/`BREV`; LLVM intrinsics emitted by `instcombine`
  (`abs`/`smin`/`smax`/`umin`/`umax`/`fshl`/`fshr`/`usub.sat`/`fabs`) are
  handled by the backend.  The Vulkan ICD therefore advertises
  `shaderInt64`; 64-bit graphics stage I/O, `Float64` conversions, 16-byte
  atomics, saturating/128-bit results, default-profile class-7 scoped RTL
  forms (the separate opt-in `AURORA_WEAK_MEM=1` profile decodes a bounded
  scoped slice; docs/03 §3.4b), vector `OpPhi`, `OpSwitch` and the v2-L
  64-bit classes remain loud rejections
  (128-bit vector global memory landed separately in G2.10).

**Deferred (not part of this slice):** 128-bit multiply/divide results and
saturating min/max/abs forms, class-7 compare/select immediate forms,
v1/v2-C access to `R32..R63` (v2-L only), 16-byte atomics, shared/constant
128-bit memory, sub-word/128-bit scoped atomics and scoped 64-bit load/store
in the opt-in weak slice (32/64-bit scoped atomics map to the existing
atomic path there), other 64-bit vector memory in the RTL narrow-address
path, 64-bit vector/type conversions beyond
the bounded scalar set, v2-L 64-bit classes and `FP64` (spec-only), and gem5
interpreter coverage for the new class-7 64-bit ALU/memory ops (the gem5
interpreter is not updated in this slice).  Verification evidence for the RTL differential and the
compiler vectors is recorded in `docs/06-verification.md` and
`docs/13-real-gpu-roadmap.md` (G1/G2/G3).

### 9.10 Bounded scalar/uniform datapath extension (A3.2 branch slice, opt-in)

The A3.2 branch adds a bounded class-4 MISC extension that executes complete
32-bit arithmetic once per warp on a dedicated scalar lane, separate from the
32-lane vector ALU. It reuses reserved class-4 opcodes (v2-only, not
predicable); the default A3.2-off build faults every one as an illegal
instruction, while the opt-in `AURORA_SCALAR_EXPORT=1` profile implements them:

| Op | Mnemonic | Semantics |
|---|---|---|
| 23 | `UADD URd, URa, URb/imm` | `(URa + B) mod 2^32`; `B` register or signed-18-bit immediate |
| 24 | `USUB` | `(URa - B) mod 2^32` |
| 25 | `UAND` | bitwise AND |
| 26 | `UOR` | bitwise OR |
| 27 | `UXOR` | bitwise XOR |
| 28 | `USHL` | logical left shift by `B[4:0]` |
| 29 | `USHR` | logical right shift by `B[4:0]` |
| 30 | `USAR` | arithmetic right shift by `B[4:0]` |
| 31 | `UEXP URa, tag16` | export one uniform word (`URa`, `UR0` reads 0) with a 16-bit tag on the ordered scalar export bus |

`URd` is uniform (`rd_uni=1`, `UR0` ignores writes), `URa` is uniform, and the
second source is uniform or an immediate; uniform instructions must not carry
a predicate/PE/PI, RC/type/saturation/abs-neg fields. Malformed fields fault
code 1. `UEXP` requires `ra_uni=1`, `rd=rb=0`, no immediate-form bit, tag
`imm18 <= 0xffff`, and when the runtime export bus is disabled faults code 8
(`EXPORT_FAULT`); a full 16-record ring back-pressures the core (scalar export
stall evidence) rather than dropping records. The reference assembler and
emulator implement the same syntax/semantics, including ordered
`Result.exports` `(warp, tag, value)` records. The extension is not advertised
through the legacy `ISA_FEATURES` mask; it is a separate opt-in profile as
described in `docs/perf.md` §3.23.

## 10. Non-goals and explicitly deferred items

| Item | Why deferred |
|---|---|
| Per-thread PCs (D4) | v2.0 uses the mask stack; independent scheduling is a later decision |
| Separate vector register file | §3.2 alternative B; revisit at G3 |
| 16-byte atomics | G4 coherence/atomicity path |
| FP64 | Not needed by the workload set; FP32 + FP16/BF16/FP8 covers it |
| Sparse/async MMA (TMA, `mbarrier`) | G5 after the basic MMA/FP8 ABI is stable |
| Preemption state | G7 |
| Global addressing of shared memory | Generic pointers stay global-only in v2.0 |
| Graphics-specific formats (10-10-10-2, sRGB) | G6 |

## 11. Open decisions

| # | Decision | Options | Owner / when |
|---|---|---|---|
| 1 | Final word width | **Resolved for the v2.0 reference layout:** 128-bit v2-L is frozen (§7.4). Still open: whether the final hardware keeps 16-byte instructions or a 64-bit + extension format, to be decided by the G3 fetch-bandwidth/area model and the G2 LLVM MC prototype | G3 model / G2 prototype |
| 2 | Uniform datapath split | Separate scalar issue port vs shared issue with lane-mask off | G3 scheduler model |
| 3 | L1 write policy | Write-through (v1) vs write-back with acquire/release invalidate | G4 |
| 4 | Coherence fabric | ACE-Lite/CHI vs native target-SoC fabric | G4 |
| 5 | GSP | RV32 vs RV64, shared firmware image | G7 |
| 6 | Preemption granularity | Boundary vs instruction-level | G7 |
| 7 | Graphics tiling | From G6 measurements | G6 |
| 8 | Register count | 64 vs 32+vector-file vs 128 | G3 area study |
| 9 | FP8 scaling | Software pre-scale (v2.0) vs MMA scale operands | G5 |
| 10 | v2 mode flag | **Resolved for the toolchain:** `--isa v1|v2` (CLI default `v1`), the `.isa v2` directive, `e_flags` bit 0, the `.note.aurora.isa` note, the `aurora-isa` JSON file and `S2R %isa_version`/`%isa_features` are implemented; a real ELF loader/driver path remains open | G1.1 (toolchain + models done), G2 (ELF/loader integration) |

## Appendix A — v2-C opcode map (class 7)

```
op    mnemonic      operands           notes
0     F2F.E4M3      Rd, Ra             f32 -> e4m3[7:0]
1     F2F.E5M2      Rd, Ra             f32 -> e5m2[7:0]
2     FP82F.E4M3    Rd, Ra             e4m3[7:0] -> f32
3     FP82F.E5M2    Rd, Ra             e5m2[7:0] -> f32
4     LEA.64        Rd_pair, Ra_pair, Rb
5     F2F.TF32      Rd, Ra             f32 -> tf32 container (RNE)
6     TF322F        Rd, Ra             tf32 container -> f32
7     BF162F        Rd, Ra             bf16[15:0] -> f32
8     I2I.S8        Rd, Ra             32 -> saturated INT8
9     I2I.U8        Rd, Ra             32 -> saturated UINT8
10    I2I.S4        Rd, Ra             32 -> saturated INT4
11    I2I.U4        Rd, Ra             32 -> saturated UINT4
12    PACK.S4       Rd, Ra_pair        8 int8 -> 8 INT4 nibbles
13    PACK.U4       Rd, Ra_pair        8 int8 -> 8 UINT4 nibbles
14    UNPACK.S4     Rd_pair, Ra        8 INT4 -> 8 int8 byte lanes
15    UNPACK.U4     Rd_pair, Ra        8 UINT4 -> 8 int8 byte lanes
16    LDG.<order>.<scope>              Rd, [Ra+off]       scoped global load
17    STG.<order>.<scope>              [Ra+off], Rb       scoped global store
18    ATOM.<sel>.<order>.<scope>       Rd, [Ra], Rb[,Rc]  scoped global RMW
19    RED.<sel>.<order>.<scope>        [Ra], Rb[,Rc]      scoped global reduction
20    ATOMS.<sel>.<order>.<scope>      Rd, [Ra], Rb[,Rc]  scoped shared RMW
21    AND64        Rd_pair, Ra_pair, Rb_pair      64-bit bitwise and
22    OR64         Rd_pair, Ra_pair, Rb_pair      64-bit bitwise or
23    XOR64        Rd_pair, Ra_pair, Rb_pair      64-bit bitwise xor
24    SHL64        Rd_pair, Ra_pair, Rb           64-bit shift left (count = Rb & 63)
25    SHR64        Rd_pair, Ra_pair, Rb           logical shift right
26    SAR64        Rd_pair, Ra_pair, Rb           arithmetic shift right
27    SETP.*64     Pn, Ra_pair, Rb_pair           64-bit compare; imm18[2:0]=NE/LT/LE/GT/GE, typ[0]=unsigned
28    SEL64        Rd_pair, Ra_pair, Rb_pair, Ps  per-lane 64-bit select on predicate Ps
29    SEXT/ZEXT/NEG/NOT64 Rd_pair, Ra[_pair]     extend (imm18[2:0]=0/1) or negate/not (2/3)
30    MOV64        Rd_pair, Ra_pair               64-bit pair copy
31    WIDE64       Rd_pair, Ra_pair, Rb_pair/simm18  rc[3:0]=MUL/DIV/REM/MIN/MAX, rc[4]=imm, typ[0]=unsigned
32..62 reserved    —                  illegal instruction
63    (v2-L prefix) —                  length 16, marker in word0
```

All other fields follow `docs/01-isa.md` §3. For op 0..15 `typ`/`sat`/
`abs/neg`/`rd_uni` are zero; for op 16..20 they carry the width and
scope/order as specified in §7.3.  For op 21..26 the immediate-form bit
(op bit 5) selects a sign-extended `imm18` operand with `rb=0`; for op 31
`rc[4]` selects the immediate form instead because `31 | 0x20` is the v2-L
prefix.

The v2 subgroup/warp ops do **not** use the class-7 escape: they reuse
reserved AISA v1 class-4 MISC opcodes 18, 19 and 22 (Appendix F), which keeps
the 64-bit v2-C class-7 namespace at op 0..20 and leaves 21..62 reserved.

## Appendix B — conversion reference vectors

| Input (f32 bits) | E4M3 | E5M2 | FP16 | BF16 | TF32 container |
|---|---|---|---|---|---|
| `0x00000000` (+0) | `0x00` | `0x00` | `0x0000` | `0x0000` | `0x00000000` |
| `0x80000000` (−0) | `0x80` | `0x80` | `0x8000` | `0x8000` | `0x80000000` |
| `0x3F800000` (1.0) | `0x38` | `0x3C` | `0x3C00` | `0x3F80` | `0x3F800000` |
| `0x3FC00000` (1.5) | `0x3C` | `0x3E` | `0x3E00` | `0x3FC0` | `0x3FC00000` |
| `0x43E00000` (448) | `0x7E` | `0x5F` | `0x5F00` | `0x43E0` | `0x43E00000` |
| `0x43E80000` (464) | `0x7E` | `0x5F` | `0x5F40` | `0x43E8` | `0x43E80000` |
| `0x43F00000` (480) | `0x7E` | `0x60` | `0x5F80` | `0x43F0` | `0x43F00000` |
| `0x477FE000` (65504) | `0x7E` | `0x7C` | `0x7BFF` | `0x4780` | `0x477FE000` |
| `0x477FF000` (65520) | `0x7E` | `0x7C` | `0x7C00` | `0x4780` | `0x47800000` |
| `0x7F800000` (+inf) | `0x7E` | `0x7C` | `0x7C00` | `0x7F80` | `0x7F800000` |
| `0x7FC00000` (NaN) | `0x7F` | `0x7E` | `0x7E00` | `0x7FC0` | `0x7FC00000` |

TF32 RNE corner examples: `0x3F801000 → 0x3F800000` (tie down to even),
`0x3F803000 → 0x3F804000` (tie up to even), `0x3FFFF000 → 0x40000000`
(carry), `0x7F7FFFFF → 0x7F800000` (max-finite overflow to +inf),
`0x007FFFFF → 0x00800000` (max subnormal → min normal), and
`0x00001000 → 0x00000000` (subnormal tie → even). `TF322F` ignores the 13 low
bits: `0x3F801FFF → 0x3F800000`, `0x7F800FFF → 0x7F800000`.

BF16 widening is an exact bit move: `0x3F80 → 0x3F800000`,
`0x0080 → 0x00800000`, `0x007F → 0x007F0000` (a binary32 subnormal),
`0x7FC0 → 0x7FC00000`, `0xFFC0 → 0xFFC00000`.

INT4 pack example: eight signed int8 lanes `[0, 1, -1, 7, -8, 127, -128, 8]`
produce `PACK.S4 = 0x78787F10` and `PACK.U4 = 0x80F07010`; element 0 is the low
nibble. `UNPACK.S4` of `0x78787F10` is `0x07F807F807FF0100` (element 0 in byte
0), and `UNPACK.U4` of `0x80F07010` is `0x08000F0007000100`.

## Appendix C — glossary

- **v2-C**: 64-bit class-7 compatibility instructions.
- **v2-L**: 128-bit v2 instructions, prefixed by the class-7 `0x3f` marker.
- **Slice**: the implemented/verified subset in §9.
- **Scope**: ordering domain (`CTA` ⊂ `GPU` ⊂ `SYS`).
- **Mask stack**: per-warp reconvergence state for divergence.

## Appendix D — class-3 divergence opcode map (reference slice)

```
op    mnemonic      operand(s)          notes
10    BSSY          reconv label        v2; imm18 = (reconv - (PC+8)) / 8
11    BSYNC         —                   v2; must be the region's reconv PC
16    PBREAK        @P guard            v2; predicated region break
```

All other class-3 opcodes keep their AISA v1 meaning (`docs/01-isa.md` §7).
`BSSY`/`BSYNC` were reserved in v1; the current v1 RTL decodes them as no-ops
(G3.3 implements them in hardware), while the reference emulator/interpreter
implement the v2 semantics above. `PBREAK` reuses a formerly unassigned
class-3 opcode, so a v1 decoder faults on it as an illegal instruction.

## Appendix E — v2-L opcode map (reference slice)

```
class op  mnemonic        operands                 typ  scope/flags
0     0   IADD.S32        Rd, Ra, Rb               0    —
0     1   ISUB.S32        Rd, Ra, Rb               0    —
0     2   IMUL.S32        Rd, Ra, Rb               0    —
0     3   MOV.S32         Rd, imm32                0    —
2     0   VLD.128         Vd, [Ra_pair+simm32]     7    flags=0/1, scope=0..2
2     1   VST.128         [Ra_pair+simm32], Vb     7    flags=0/2, scope=0..2
9     0   VMOV.128        Vd, Va                   7    —
9     1   VADD.S32x4      Vd, Va, Vb               0    —
9     2   VSUB.S32x4      Vd, Va, Vb               0    —
9     3   VAND.128        Vd, Va, Vb               7    —
9     4   VOR.128         Vd, Va, Vb               7    —
9     5   VXOR.128        Vd, Va, Vb               7    —
```

All other v2-L class/op pairs are illegal instructions in the reference
models. `Vn` is encoded as the base GPR index `4n`; `rd`/`ra`/`rb`/`rc` are
8-bit fields; the memory base is an even 64-bit pair and `simm32` is
sign-extended. `round`, `cacheop`, `aux` and `absneg` must be zero. A v2-L
instruction is 16-byte aligned and its two halves are `lo` then `hi`.

## Appendix F — v2 subgroup/warp ops and capability descriptor

Class-4 MISC additions (all reserved in AISA v1, so a v1 machine faults):

```
op  mnemonic       operands       fields
18  BALLOT.SYNC    Rd, Psrc       rd = GPR, pred = source predicate
19  MATCH.ANY      Rd, Ra         rd = GPR, ra = GPR/URa
22  REDUX.<sel>    URd, Ra        rd_uni = 1, rd = URd, ra = GPR/URa,
                                 imm18[2:0] = 0 ADD / 1 MIN / 2 MAX /
                                              3 AND / 4 OR / 5 XOR
```

Reduction selectors: `ADD` wraps modulo 2^32; `MIN`/`MAX` compare as signed
32-bit; `AND`/`OR`/`XOR` are bitwise.  Active mask = `warp.mask`; the ops are
not predicable.  `BALLOT.SYNC` additionally requires a convergent warp.

Special registers:

```
id  name              value (reference v2 machine)
26  %isa_version      0x0002_0000
27  %isa_features     0x0000_01ff
28  %warps_per_cta    ceil(block.x*block.y*block.z / 32)
```

Feature bits: 0 `v2-C numerics`, 1 `v2-C addressing`, 2 `v2-L`, 3 `divergence`,
4 `scoped memory`, 5 `FP8`, 6 `TF32`, 7 `INT4`, 8 `subgroup/warp ops`.

Capability artifacts:

```
ELF note .note.aurora.isa:  name "Aurora\0", type 1,
                            desc = {u32 version, u32 features, u32 e_flags,
                                    u32 reserved=0}
ELF e_flags bit 0:          image contains AISA v2 instructions
aurora-isa JSON:            --capability FILE (format/isa/isa_version/
                            isa_features/e_flags/feature_names/kernel/entry)
```
