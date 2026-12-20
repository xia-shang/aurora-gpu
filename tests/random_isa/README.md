# Random ISA differential (RTL vs reference emulator)

`run_random_isa.py` generates seeded, straight-line AISA kernels, runs the same
flat image on the reference emulator (`sw/aurora_asm`) and the Verilator RTL
system model, and compares every dumped GPR and predicate word. The `mem`
corpus additionally compares an initialized global-memory window. It is the
first increment of the G8.2/MV1 random ISA differential.

## Usage

```bash
# Default: 16 seeds x 120 integer-ALU/SETP/MISC instructions
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim

# Larger corpus
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
  --seeds 64 --instructions 300

# Finite-normal FP32 corpus (FADD/FSUB/FMUL/FMIN/FMAX/FSETP)
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
  --seeds 32 --instructions 200 --kind fp

# Global-memory corpus (LDG/STG .U32/.S32 over an initialized 8 KiB window)
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
  --seeds 32 --instructions 200 --kind mem

# Scalar 64-bit global-memory corpus (LDG.U64/STG.U64 + aligned-pair ALU)
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
  --seeds 8 --instructions 80 --kind mem64

# Bounded 64-bit integer ALU corpus (mul/div/rem/min/max/neg/not + immediates)
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
  --seeds 16 --instructions 150 --kind i64

# Bounded 128-bit vector global-memory corpus (LDG/STG/LD/ST .128)
python3 tests/random_isa/run_random_isa.py --sim build/obj_dir/aurora_sim \
  --seeds 8 --instructions 60 --kind mem128
```

The harness also asserts that the RTL executed exactly the assembled
instruction count and reports exact grid cycles from the perf trace, so a
truncated image or a skipped body cannot silently pass.

## Scope and limits

- `--kind int`: IADD/ISUB/IMUL/IMAD/AND/OR/XOR/SHL/SHR/SAR/MIN/MAX/IABS/POPC/
  CLZ/BREV/NOT/BMSK/SHF/LOP3/MOV and the six SETP comparisons, with random
  predication.
- `--kind fp`: finite normal binary32 operands and FADD/FSUB/FMUL/FMIN/FMAX plus
  FSETP. The signed-zero and subnormal-significand cases are covered by
  `hw/src/test/scala/aurora/FPUSpec.scala`; the generator deliberately avoids
  NaN/Inf inputs.
- `--kind mem`: seeded `LDG`/`STG` with 32-bit `.U32`/`.S32` types, aligned
  word offsets and optional predication. R30:R31 is a per-lane 64-bit global
  base into an initialized 8 KiB window (`0x4000..0x5fff`, 256 B per lane);
  R28/R29 are the seeding scratch and lane offset. A load result feeds a later
  ALU op (or a store) often enough to exercise load-use/scoreboard behaviour.
  The epilogue dumps R1..R27 and P0..P7 at `0x2000` and the runner compares the
  whole `0x2000..0x5fff` window against the emulator, so both the register file
  and the data region (untouched words and surviving stores) are checked.
- `--kind mem64`: seeded `LDG.U64`/`STG.U64` with aligned offsets 0..248 in
  steps of 8 over the same initialized 8 KiB window (each lane owns a 256-byte
  region), optional predication, load-use into 64-bit add/sub/bitwise/unary
  operations and compares. The epilogue dumps R1..R27/P0..P7 and the runner
  compares the whole register/predicate and memory windows against the
  emulator.
- `--kind mem128`: bounded G2.10 128-bit global loads/stores (`LDG`/`STG`/
  `LD`/`ST` with `typ=7`) using aligned even four-register windows
  (`R2..R5` .. `R24..R27`), naturally 16-byte-aligned offsets 0..240 in steps
  of 16 over the same 256-byte per-lane region, optional predication and
  per-component integer operations inside the windows.  The epilogue dumps
  R1..R27/P0..P7 and the whole register/predicate and memory windows are
  compared against the emulator.
- `--kind i64`: aligned pair operations over `R2:R3..R26:R27` covering the
  v1 64-bit words, class-7 bitwise/shifts/compares/select/extend/LEA.64,
  `NEG64`/`NOT64`, the op-31 `MUL64`/`DIV64`/`REM64`/`MIN64`/`MAX64`
  register and signed-18-bit immediate forms, uniform pairs and random
  predication.  The multi-cycle multiply/divide/remainder instructions use
  the bounded fixed-64-step RTL unit; the watchdog is enlarged for this kind.
- Nothing in this corpus is performance evidence; cycles are recorded to show
  the RTL run and to detect a runaway.
- Not covered yet: unaligned/byte/half-word lanes, shared/constant 128-bit
  memory, atomics, shared/constant/local memory, cache operators, MMU
  translation, miss-driven eviction/coalescing stress, control flow/divergence,
  fault injection, uniform register windows, FP conversions, MMA, and a
  coverage report.
  Opcodes absent from the RTL are excluded rather than expected to fault.

A mismatch is a real differential failure: minimize it, decide whether the
emulator/spec or the RTL is wrong, and add a directed test for the minimized
case. Never edit the golden by hand.
