# `aurora_asm` — AISA v1 assembler and reference simulator

Dependency-free Python 3.12+ tools for the Aurora GPU ISA (`docs/01-isa.md`):

| File | Purpose |
|---|---|
| `isa.py` | **Single source of truth** for the 64-bit encoding, the frozen v2-L 128-bit layout, opcode tables, register helpers and `encode`/`decode`/`disasm` (plus `encode_long`/`decode_long`/`disasm_long`). Pure functions, no I/O. |
| `assembler.py` | Two-pass assembler, listing/JSON/binary/image outputs, CLI. |
| `asm.py` | CLI alias: `python3 -m aurora_asm.asm`. |
| `emu.py` | Reference SIMT simulator (golden model) and its CLI. |
| `capability.py` | AISA capability descriptor: `.note.aurora.isa` ELF note build/parse and the `isa_version`/`isa_features`/`e_flags` contract (`S2R %isa_version`/`%isa_features`). |
| `mma.py` | Warp-MMA fragment layout (`MMA.M16N8K16`, `.F16`, `.BF16`) and reference arithmetic model used by the assembler, emulator and tests. |
| `__init__.py` | Lazy public API (`assemble`, `run`, `Result`, `Fault`, `isa`, …). |

The encoder is defined only in `isa.py`; the assembler and simulator both import
it.

## Quick start

Run from the repository root:

```sh
PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/vecadd.s \
    -o build/vecadd.hex --emit-json build/vecadd.json \
    --bin build/vecadd.bin --listing build/vecadd.lst --image build/vecadd.img

PYTHONPATH=sw python3 -m aurora_asm.emu build/vecadd.bin --block 32,1,1 \
    --load build/vecadd.img --dump 0x2000:0x80

PYTHONPATH=sw python3 -m unittest discover -s tests
```

Library use:

```python
from aurora_asm import assemble, run

prog = assemble(open("tests/programs/vecadd.s").read())
result = run(prog, grid=(1, 1, 1), block=(32, 1, 1))
assert result.ok
ints = [int.from_bytes(result.memory[0x2000 + 4*i:0x2004 + 4*i], "little")
        for i in range(32)]
```

## Assembly syntax

### Comments, labels, layout

```asm
; semicolon comment        // C++ comment        # hash comment
start:                      ; label at the current address
    .text                   ; switch to the code segment (starts at address 0)
    .kernel vecadd          ; align 8, define label "vecadd", set entry point
    .data
    .org 0x1000             ; set the current segment's location counter
A:  .word 1, 2, 3           ; label on the same line as a directive
```

* Lines are case-insensitive for mnemonics/directives, case-sensitive for
  symbols.
* `.text` starts at address 0; `.data` starts at `0x1000` by default
  (`--data-base` / `assemble(..., data_base=)`).
* `.org` may only move forward; overlapping emitted bytes are an error.
* `.equ NAME, expression` defines a constant. Equates may reference symbols
  defined earlier in the file, but not forward labels (sizes must be known in
  pass 1).
* Expressions support decimal/`0x`/`0b`/`0o` literals, labels, equates, `.`
  (current address), parentheses, unary `+ - ~`, and C-style
  `* / % + - << >> & ^ |`. Division truncates toward zero. Division by zero is
  an assembly error.

### Directives

| Directive | Meaning |
|---|---|
| `.text` | switch to the code segment (address 0 by default) |
| `.data` | switch to the data segment (address `0x1000` by default) |
| `.kernel NAME` | switch to `.text`, align to 8, define `NAME`, first one sets entry |
| `.org EXPR` | move the current segment's location counter forward |
| `.align N` | align the current location counter to a power-of-two `N` |
| `.equ NAME, EXPR` | define a constant symbol |
| `.word V[, V…]` | emit 32-bit little-endian values |
| `.dword V[, V…]` | emit 64-bit little-endian values (extension useful for `.dword` disassembly) |
| `.qword V[, V…]` | emit 128-bit little-endian values (used to round-trip an unknown v2-L word) |
| `.byte V[, V…]` | emit bytes (`-128..255`) |
| `.isa v1\|v2\|auto` | select the source target from this line (see the v2-L section) |
| `.asciz "..."` / `.string "..."` | emit UTF-8 bytes plus a NUL terminator |
| `.ascii "..."` | emit bytes without the terminator |

String escapes: `\n \t \r \0 \\ \" \' \a \b \f \v \xHH`. `.word/.byte/.dword`
may appear in either segment; instructions in `.text` must be 8-byte aligned.

### Instruction operands

```asm
IADD   R1, R2, R3           ; rd, ra, rb
IADD   R1, R2, -7           ; immediate form (op bit 5)
IMAD   R1, R2, 5, R4        ; immediate replaces rb
SETP.LT P1, R2, R3          ; predicate destination
@P1    IADD R1, R2, R3      ; execute only where P1 is true
@!P1   IADD R1, R2, R3      ; execute only where P1 is false
LDG    R1, [R2+16]          ; global load: rd, [even addr pair + offset]
STG    [R2+16], R1          ; global store: [even addr pair + offset], value
LDS    R1, [R4+0]           ; shared load: rd, [base reg + offset]
STS    [R4+0], R1           ; shared store
LDC    R1, [8]              ; constant bank offset (<= 64 KiB)
S2R    R1, %laneid          ; special register by name (or numeric id)
MOV.U  UR1, 7               ; uniform move
SHFL.IDX R1, R2, R3         ; shuffle (rb = lane index; immediate allowed)
VOTE.ALL P1, P0             ; vote (source predicate in the pred field)
BRA    label                ; PC-relative branch
EXIT                        ; exit with code 0
EXIT   R1                   ; exit with R1's value (per lane)
BAR.SYNC                    ; workgroup barrier
MEMBAR.GPU                  ; device-scope fence (no-op in the simulator)
NOP
TRAP
```

* Registers: `R0..R31` (R0 is hardwired zero), `UR0..UR15` (UR0 is zero),
  `P0..P7`. A uniform register may be used as a source operand (`IADD R1, UR2,
  R3` sets the `ra_uni` bit); uniform destinations are only available through
  `S2UR`/`MOV.U`.
* 64-bit values use an aligned even/odd pair written as the even register
  (`IADD64 R2, R4, R6`, `LDG.U64 R2, [R4]`). Odd pair bases are assembly
  errors; odd pair bases in raw words are illegal instructions at run time.
* Addresses for `LDG/STG/LD/ST/ATOM/RED` are 64-bit pairs plus a signed 18-bit
  byte offset. `LDS/STS` addresses are 32-bit shared-memory offsets in a single
  register plus the signed 18-bit offset. Value loads/stores are 1/2/4/8/16
  bytes depending on the type suffix.
* FP `abs`/`neg` modifiers are written `|R2|` and `-R3`
  (`FADD R1, |R2|, -R3`, also `-|R4|`). They set `abs_a/neg_a/abs_b/neg_b`.
  FP immediate operands are **rejected** (AISA v1.0 does not support them).
* Predicate-writing instructions (`SETP.*`, `FSETP.*`, `FCHK`, `VOTE.*`,
  `R2P`) cannot carry an `@P` prefix.
* `BRA.P` takes its predicate as an operand: `BRA.P P1, label` or
  `BRA.P !P1, label` (sets `PE=1`, `pred`, `PI`). Plain `BRA` can be predicated
  with `@P1`.
* `FSEL R1, R2, R3, P0` uses the `pred` field as a selector (no destination
  predicate and no `@P` prefix). `P2R R1, P0` / `VOTE.ALL P1, P0` likewise
  read the `pred` field.
* `PRMT R1, R2, R3, R4`: byte permute of `(ra, rb)` selected by `rc`
  (nibble bit 3 sign-replicates the selected byte).
* `CS2R R1, %zero` / `CS2R R1, %clock` (or numeric 0/1).
  `S2R.64 R2, %clock_lo` reads a 64-bit special register into a pair.

### Type suffixes

Suffixes are appended to the mnemonic and may be combined
(`FADD.T2.SAT`, `LDG.S32`):

| Suffix | Meaning |
|---|---|
| `.U8 .S8 .U16 .S16 .U32 .S32 .U64` | ALU/MEM width and signedness (`typ=0..6`) |
| `.64` / `.128` | 8-byte / 16-byte MEM width (`typ=6/7`); `LDG.128` = `LDG` typ 7 |
| `.U` / `.S` | shorthand for `SETP.*`/`MIN`/`MAX` unsigned/signed (`typ[0]` flag) |
| `.SAT` | FP result clamp to `[0,1]` |
| `.T<n>` | raw `typ` override (`n=0..7`), accepted on every instruction |
| `.UN` | legacy FSETP unordered suffix; **accepted but ignored** (see below) |

`SEXT` accepts `.U8/.S8/.U16/.S16` (and `.U32/.S32`, which are identity).
`FSETP.*` is always IEEE ordered for `LT/LE/GT/EQ/GE` and unordered for `NE`,
so `.UN` has no effect.

### Encodings and conventions resolved from spec ambiguities

These are the conventions the assembler and simulator implement. They are
approved for the RTL integration:

* **Immediate forms** use opcode bit 5 (`op | 0x20`). This applies to the `rb`
  slot of ALU ops and to `MOV`/`MOV.U`/`SHFL.*` (`MOV imm` = op `0x20`,
  `MOV.U imm` = op `0x2e`). FP immediates are rejected.
* **Memory operands**:
  * loads (`LDG/LD/LDS/LDC`): `rd` = destination, `ra` = base, `imm18` =
    offset;
  * stores (`STG/ST/STS`): `rb` = value, `ra` = base, `imm18` = offset,
    `rd` = 0;
  * atomics (`ATOM/ATOMS/RED`): `ra` = base, `rb` = operand, `rc` = CAS
    compare value, `rd` = old value (ATOM only), `imm18[2:0]` = selector.
    Because `imm18[2:0]` is the selector, **atomic byte offsets must be 0**;
    add the offset to the base register beforehand.
  * `LDC`: `rd` = destination, `imm18` = byte offset in the constant bank.
* **Signed comparisons / MIN / MAX** use `typ[0]==1` for unsigned, matching
  `hw/src/main/scala/aurora/ALU.scala` (`signed = !typ(0)`); default `typ=0`
  means signed. Emitted as `SETP.LT.U`, `MIN.U`, etc.
* **FSETP** follows IEEE-754: `LT/LE/GT/EQ/GE` are ordered (false if either
  operand is NaN), `NE` is unordered (true if either is NaN), and `-0 == +0`.
  `typ[0]` is ignored (per lead decision; the spec note is being removed).
* `NOP` assembles as CTRL op 13; the ALU `NOP` (op 31) disassembles as
  `NOP.ALU`. `BREAK`, `FLO` are the CTRL/MISC canonical names; the duplicate
  opcodes are `BREAK.MISC` and `FLO.MISC` so every encoding round-trips.
* `LDG.128`/`STG.128` are aliases for `LDG`/`STG` with `typ=7` and are emitted
  canonically as such. The distinct opcode numbers 13/15 are recognised by the
  spec but not emitted by the assembler (raw words disassemble as `.dword`).
* `LDS.64`/`STS.64` are the distinct opcodes 18/19; `LDS.U64` is the generic
  `LDS` with `typ=6`, so both encodings round-trip.
* `JMP` targets are absolute byte addresses below 1 MiB; `BRA` uses
  `PC + 8 + simm18*8` (signed 18-bit word offset, ±1 MiB). Branch targets must
  be 8-byte aligned.
* R0/UR0 read as zero and ignore writes. All predicates start true.

## Assembler outputs

CLI (also available as `python3 -m aurora_asm.asm`):

```sh
PYTHONPATH=sw python3 -m aurora_asm.assembler input.s \
    -o out.hex [--emit-json out.json] [--bin out.bin] \
    [--image out.img] [--image-data-offset HEX] [--listing out.lst] \
    [--elf-note out.note] [--capability aurora-isa.json] \
    [--data-base HEX] [--isa v1|v2|auto] [--quiet]
```

* `--isa` — source target. The CLI defaults to `v1`, which rejects AISA v2
  class-7 and v2-L instructions; `v2` accepts them; `auto` is the permissive
  library default. A source file can also raise its target with `.isa v2`.
* `--elf-note` — write the binary `.note.aurora.isa` ELF note
  (`Aurora\0`/type 1 + `{version, features, e_flags, reserved}`).
* `--capability` — write the documented `aurora-isa` JSON metadata
  (`format`, `isa`, `isa_version`, `isa_features`, `e_flags`,
  `feature_names`, `kernel`, `entry`).
* `-o/--output` — **64-bit hex image** for `$readmemh`: one 16-hex-digit
  instruction word per line (e.g. `4040080000000200`). Words are numeric
  values; when loaded as little-endian bytes they form the instruction stream.
  A v2-L 128-bit instruction is two consecutive lines (`lo`, then `hi`).
* `--bin` — raw binary, 8 bytes little-endian per instruction.
* `--emit-json` (alias `--json`) — JSON with:
  `format`, `filename`, `isa`, `isa_version`, `isa_features`, `e_flags`,
  `kernel`, `entry`, `text_base`, `text_size`,
  `text_words` (`0x…` strings), `data_base`, `data_size`, `data_hex`, `labels`,
  `segments` (`kind/addr/size`), and `instructions` (one entry per instruction:
  `addr`, `hex` = 16 digits, `word` = `0x…`, `file`, `line`, `source`).
* `--image` — flat little-endian device-address image: code at
  `text_base` (0) and data at its assembled address (default `.data` base
  `0x1000`), gaps zero-filled. `--image-data-offset HEX` relocates the data
  segment in the image (escape hatch only; it does **not** change program
  addresses). This image can be loaded at address 0 by the Verilator TB;
  `emu --load` does exactly that.
* `--listing` — human-readable address/word/source listing.
* Errors are reported as `file:line: error: message` and return exit status 2.

## Reference simulator

```python
run(program_words=None, grid=(1,1,1), block=(32,1,1), *,
    args=None, memory=None, const=None, max_steps=10_000_000,
    special=None, smem_bytes=32768, entry=None, load_image=True) -> Result
```

* `program_words` may be a list of words, raw `.bin` bytes, a path to
  `.bin`/`.hex`/`.json`, or an `AssembledProgram` (its code and data image are
  loaded into memory automatically).
* `memory` is a flat little-endian `bytearray` (default 256 MiB). Out-of-range
  accesses raise `PAGE_FAULT`; misaligned accesses raise `MISALIGNED_ACCESS`.
* `Result` carries `exit_code` (first non-zero lane exit), `exit_codes`
  (`(workgroup, warp, lane) -> code`), `cycles`, `instructions` (warp
  instructions issued), `lane_instructions`, `memory`, `fault`,
  `workgroups`, `threads`, and `ok`.
* `Fault` carries `code`, `name`, `message`, `workgroup`, `warp`, `lane`, `pc`,
  `word`. Codes: 1 illegal, 2 misaligned, 3 page fault, 4 divergent branch,
  5 barrier deadlock, 6 trap/breakpoint, 7 watchdog.
* Constant bank (64 KiB): the emulator fills the ABI header
  (`grid[3]` at 0x00, `block[3]` at 0x0c, `args` pointer at 0x18,
  `smem_bytes` at 0x20), then overlays `const` bytes at offset 0. `args`
  (bytes or a sequence of u32) are placed at device address `0x10000` and
  pointed to by `const[0x18]`.
* Shared memory is 32 KiB per workgroup (`smem_bytes` configurable). Workgroups
  execute sequentially; warps inside a workgroup are round-robin scheduled one
  instruction at a time.
* `BAR.SYNC` blocks a warp until every live warp in the workgroup has arrived;
  `BAR.ARRIVE` counts an arrival without waiting; `MEMBAR` is a no-op
  (single-threaded simulator is always sequentially consistent).
* `ATOM`/`ATOMS` implement ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS at device scope
  (sequential consistency is trivial here); `RED` is the same without a return
  value.
* Divergence is not supported: a branch/`JMP.IND` whose active lanes disagree
  raises `DIVERGENT_BRANCH`, matching the ISA requirement.
* `special` optionally sets special-register values (`vertexid`, `primid`,
  `frag_x`, …); otherwise they read 0. `S2UR` samples lane 0 for SRs that vary
  per lane.

CLI:

```sh
PYTHONPATH=sw python3 -m aurora_asm.emu program.bin \
    --grid 2,1,1 --block 32,1,1 --dump 0x1000:0x40 --out mem.bin \
    [--load image.img] [--max-steps N] [--memory-size BYTES] \
    [--args-hex HEX] [--const-hex HEX] [--entry OFFSET] [--json]
```

`--dump START:LENGTH` is repeatable and prints a hex/ASCII dump; `--out` writes
the entire device memory; `--load` preloads a flat image (e.g. `--image`
output) before the kernel starts.

### FP32 rounding notes

The simulator computes in Python `float` (binary64) and rounds each result back
to binary32 with `struct`, except where noted:

* `FADD/FSUB/FMUL`: the exact binary32 result fits in binary64, so a single
  rounding gives the correctly-rounded binary32 result.
* `FDIV`: binary64 division followed by one binary32 rounding; this is
  correctly rounded except for rare double-rounding cases.
* `FSQRT`, `FRCP`, `FRSQ`: computed via binary64 `sqrt`/division then rounded;
  rare double-rounding cases are possible.
* `FFMA`: uses `math.fma` when available (Python 3.13+), i.e. fused in
  binary64 and then rounded to binary32; on older Pythons it falls back to
  `a*b+c`. A single f32 rounding of a binary64-fused result can differ from a
  true binary32 FMA in rare cases.
* NaN results produced by Python are quiet NaNs (`0x7fc00000`); NaN payloads
  from source operands are not guaranteed to propagate bit-exactly.
* `FMIN/FMAX`: NaN → the other operand; `-0.0`/`+0.0` follow IEEE minNum/maxNum
  (`FMIN` prefers `-0`, `FMAX` prefers `+0`).
* `F2I.S32/U32/F2I64`: round toward zero, saturating; NaN → 0.
* `F2F.F16`, `F2F.BF16`, `FADD.F16`, `FMUL.F16`: round-to-nearest-even via
  `struct`'s half support / BF16 bit rounding; 16-bit results live in the low
  half (high half zero).
* `.SAT` clamps arithmetic FP results to `[0,1]`, mapping NaN to 0.
* `FLO` is a best-effort implementation: index of the highest set bit of the
  raw 32-bit value, or `0xFFFFFFFF` for zero.

## Supported mnemonics

Canonical mnemonics (aliases in parentheses):

```
ALU (32):
  IADD ISUB IMUL IMAD AND OR XOR SHL SHR SAR
  SETP.EQ SETP.LT SETP.LE SETP.GT SETP.NE SETP.GE
  MIN MAX IABS POPC CLZ BREV SEXT SHF LOP3
  IMAD.WIDE IADD64 ISUB64 SETP.EQ64 NOT BMSK NOP.ALU

FP (32):
  FADD FSUB FMUL FFMA FMIN FMAX FDIV FSQRT
  F2I.S32 F2I.U32 I2F.S32 I2F.U32 F2F.F16 F2F.F32
  FSETP.LT FSETP.LE FSETP.GT FSETP.EQ FSETP.NE FSETP.GE
  FRCP FRSQ FSEL FABS FNEG F2F.BF16 F2I64 I2F64
  FCHK FLO FADD.F16 FMUL.F16

MEM (39):
  LDG STG LD ST LDS STS LDC LDGSTS PREFETCH CCTL LDSM LDL STL
  LDS.64 STS.64
  ATOM.ADD ATOM.MIN ATOM.MAX ATOM.AND ATOM.OR ATOM.XOR ATOM.EXCH ATOM.CAS
  ATOMS.ADD ATOMS.MIN ATOMS.MAX ATOMS.AND ATOMS.OR ATOMS.XOR ATOMS.EXCH ATOMS.CAS
  RED.ADD RED.MIN RED.MAX RED.AND RED.OR RED.XOR RED.EXCH RED.CAS

CTRL (19):
  BRA BRA.P JMP EXIT BAR.SYNC BAR.ARRIVE
  MEMBAR.CTA MEMBAR.GPU MEMBAR.SYS
  TRAP YIELD KILL BSSY BSYNC BREAK NOP JMP.IND CALL PBREAK

MISC (28):
  MOV S2R S2UR VOTE.ALL VOTE.ANY VOTE.BALLOT
  SHFL.IDX SHFL.UP SHFL.DOWN SHFL.XOR PRMT
  R2P P2R CS2R MOV.U S2R.64 BREAK.MISC FLO.MISC
  SWITCH I2IP
  BALLOT.SYNC MATCH.ANY
  REDUX.ADD REDUX.MIN REDUX.MAX REDUX.AND REDUX.OR REDUX.XOR
```

Aliases: `MEMBAR` = `MEMBAR.CTA`, `MEMBAR.SYSTEM` = `MEMBAR.SYS`.
Assembler extensions: `.dword`/`.ascii`, `.T<n>` type override,
`LDG.128`/`STG.128` (canonicalised to typ 7), `LDG.64` etc.

### AISA v2 subgroup/warp ops and capability

The v2 warp operations use reserved AISA v1 MISC opcodes 18/19/22, so a v1
machine faults on them. They operate on the issuing instruction's active
mask and are not predicable:

```
        BALLOT.SYNC R4, P0          ; active-mask ballot; faults if diverged
        MATCH.ANY   R5, R3          ; ballot of active lanes with the same R3
        REDUX.ADD   UR2, R1         ; active-mask reduce into a uniform reg
        MOV         R6, UR2         ; move the uniform result to every lane
        SHFL.IDX    R7, R1, 0       ; broadcast lane 0 (defined v1 shuffle)
```

`REDUX` selectors are `ADD` (mod 2^32), signed `MIN`/`MAX`, and
`AND`/`OR`/`XOR`. `BALLOT.SYNC` faults with `ILLEGAL_INSTRUCTION` while any
mask-stack region is split; `MATCH.ANY`/`REDUX` are legal on a diverged warp
and reduce over the path's mask.

Capability detection and the descriptor:

```
        S2R R1, %isa_version        ; 0x00020000 on a v2 machine
        S2R R2, %isa_features       ; 0x000001ff (bits 0..8)
        S2R R3, %warps_per_cta      ; warps in this dispatch
```

`--elf-note FILE` writes the `.note.aurora.isa` ELF note and
`--capability FILE` writes the documented `aurora-isa` JSON metadata; the same
fields appear in `--json`. `aurora_asm.capability.build_note()` /
`parse_note()` round-trip the note. `e_flags` bit 0 marks a v2 image. The
`--isa v1` target still accepts the `S2R` words (they are v1 encodings) so a
probe kernel can be shipped in a v1 binary, but rejects the v2-only warp
mnemonics.

### AISA v2 divergence

The assembler, reference emulator and gem5 interpreter implement the AISA v2
structured mask stack (`docs/16-aisa-v2.md` §4):

```
        BSSY done              ; push a region; target is its BSYNC
        @P0 BRA even           ; non-uniform predicate diverges the warp
        ... fall-through path ...
        BRA done
even:
        ... taken path ...
done:
        BSYNC                  ; reconverge and restore the saved mask

        BSSY loop_done
loop:
        SETP.GE P2, R5, R6
        @P2 PBREAK             ; guarded lanes leave the region
        ...
        BRA loop
loop_done:
        BSYNC
```

`BSSY <label>` and `BSYNC` are warp-convergent and reject an `@P` prefix;
`PBREAK` is the predicated region break. The assembler statically validates
the structure (proper nesting, target is the matching `BSYNC`, `PBREAK`
inside a region, depth 8). Mask-stack overflow/underflow, a `BSYNC` at the
wrong address, a divergent branch without a region and an unbalanced region
are runtime `ILLEGAL_INSTRUCTION` faults. Use `--no-check-divergence` (or
`assemble(..., check_divergence=False)`) only for encoding experiments.

### AISA v2-L 128-bit words

The v2-L layout (`docs/16-aisa-v2.md` §7.4) is frozen and implemented for the
ALU/MEM/VECTOR reference slice. A v2-L instruction is 16 bytes and must be
16-byte aligned, so use `.align 16` when mixing it with 8-byte v1 words:

```asm
        .align 16
        IADD.S32   R40, R32, R33     ; 8-bit fields reach R32..R63
        MOV.S32    R63, 0x12345678   ; 32-bit immediate
        VADD.S32x4 V4, V0, V1        ; Vn aliases R4n..R4n+3
        VLD.128.ACQ.GPU V8, [R40+0x10]
        VST.128.REL.SYS [R40-8], V8
```

Vector operands are written `V0..V15` and encoded as the base GPR index `4n`;
they are a *view* of the scalar file, not extra state, so `R0` stays hardwired
zero. `VLD/VST.128` use a 64-bit even register pair as the base and a signed
32-bit byte offset, and accept `.RELAXED`/`.ACQ` (loads) or
`.RELAXED`/`.REL` (stores) with `.CTA`/`.GPU`/`.SYS`. All other v2-L fields
(`round`, `cacheop`, `aux`, `absneg`) are reserved and must be zero. The
64-bit v1/v2-C words cannot name `R32+`; the assembler rejects such a source
line with a pointer to the v2-L path.

## Example programs

`tests/programs/` contains ten self-contained AISA kernels, each with a header
comment describing its inputs, launch geometry and expected memory result:

| Program | Launch | Expected result |
|---|---|---|
| `vecadd.s` | grid (1,1,1), block (32,1,1) | `C[i] = A[i] + B[i] = i` at 0x2000 (A at 0x1000, B at 0x1080) |
| `saxpy.s` | grid (1,1,1), block (1,1,1) | `y[i] = 2.5*x[i] + 0.5` in place at 0x1080 (32-element loop) |
| `shared_reduce.s` | grid (1,1,1), block (32,1,1) | `memory[0x2000] = 496` (sum 0..31 via shared memory + barrier) |
| `branch_loop.s` | grid (1,1,1), block (1,1,1) | `memory[0x1000] = 5050` (100+...+1) |
| `triangle_vs.s` | grid (1,1,1), block (3,1,1) | three 32-byte clip-space/colour records at 0x2000 |
| `matmul_i8.s` | grid (1,1,1), block (128,1,1) | `C = A(16×16 int8) · B(16×16 int8)`, INT32 at 0x2000; `checksum = 452` at 0x1200 |
| `matmul_f32.s` | grid (1,1,1), block (128,1,1) | `C = A(16×16 f32) · B(16×16 f32)` at 0x2000 (shared-memory tile, FFMA only) |
| `gemm_mma.s` | grid (1,1,1), block (32,1,1) | same 16×16×16 INT8 GEMM via two `MMA.M16N8K16` ops (tiled staging, same data as `matmul_i8.s`) |
| `relu.s` | grid (1,1,1), block (16,1,1) | `Y[i] = max(X[i], 0)` at 0x2000 (4 int32/thread, `LDG.128`/`STG.128`) |
| `softmax_approx.s` | grid (1,1,1), block (64,1,1) | 64-element approximate softmax at 0x2000 (exp2 bit trick, shared-memory trees) |
| `saxpy_f32.s` | grid (1,1,1), block (32,1,1) | `y = 1.5·x + y` in place at 0x1100 (64 elements, FFMA) |

The AI/compute kernels are covered by `tests/test_ai_kernels.py`; see
`docs/ai-kernels.md` for their ABIs, tiling, tolerances and the MMA/Vulkan
mapping plan. `sw/aurora_asm/examples/matmul_gen.py` emits `.s` data sections
or patched flat images for arbitrary matrices.

`isa.disasm(word, pc=0)` renders branch targets as absolute addresses using
`pc` as the instruction's address; pass the real address when round-tripping a
listing.

## Known limitations / deviations

* ALU/FP/MEM/CTRL/MISC and the three K=16 MMA ops (`MMA.M16N8K16`,
  `MMA.M16N8K16.F16`, `MMA.M16N8K16.BF16`) are implemented in the assembler
  and simulator; see `docs/mma.md` for the fragment ABI. The TEX/SYS tables
  and the other class-6 opcodes (`MMA.SYNC`, `WMMA.*`; TF32 has no assigned
  opcode) are present in `isa.py` for reference
  but are not assembled; executing them raises `ILLEGAL_INSTRUCTION`.
* Not simulated (assembling them works, executing raises
  `ILLEGAL_INSTRUCTION`): `LDGSTS`, `LDSM`, `LDL`, `STL`, `CALL`, `SWITCH`,
  `I2IP`. `BREAK` raises a trap fault (simulation breakpoint).
* Capability detection is implemented in the assembler/emulator/interpreter
  and emitted as a `.note.aurora.isa` ELF note + `aurora-isa` JSON, but no ELF
  loader or driver consumes it yet; debug conventions remain spec-only.
* AISA v1 has no divergence/reconvergence support. The reference emulator
  implements the v2 mask stack (`BSSY`/`BSYNC`/`PBREAK`); a divergent branch
  outside a region is an illegal instruction, and `BAR.SYNC` on a divergent
  warp is a `BARRIER_DEADLOCK` fault.
* Atomic immediate offsets must be zero (selector shares `imm18[2:0]`).
* The RTL implements 32-bit `ATOM`/`ATOMS`/`RED` only (all eight selectors,
  `U32`/`S32`); 8/16/64-bit atomic widths and non-zero atomic offsets fault
  with illegal instruction. SoC/AXI atomics are a bridge-side best-effort RMW
  and are not device-atomic (phase 2); the standalone Verilator memory model
  is the supported atomic platform. See `docs/03-memory-model.md` §3.1.
* The simulator has no caches, MMU/page tables, latency, coalescing or
  out-of-order behaviour. `cycles` equals scheduler steps (one warp instruction
  per step); memory is a flat byte array.
* `S2UR`/`MOV.U` destinations are limited to `UR0..UR15` (UR0 ignored).
* The simulator's `FSETP` ignores `typ[0]` per the lead's decision; the `.UN`
  suffix remains accepted for source compatibility.
* Known RTL notes when comparing against `hw/`: `ALU.scala` currently derives
  `BMSK`'s count from `rb` and `SHF`'s shift from `rb`; the ISA (and this
  simulator) use `ra` for `BMSK` and `rc` for `SHF`. `ALU.scala` wraps `IABS`
  instead of saturating. `FPU.scala` compares float bit patterns as signed
  integers and ignores `typ[0]` for FSETP; the simulator follows IEEE ordering.
  These are RTL follow-ups, not assembler/simulator changes.
* `.org` is monotonic and `.equ` expressions cannot forward-reference labels
  (keeps two-pass sizing deterministic).
