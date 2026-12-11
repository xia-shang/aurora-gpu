# Random ISA differential (RTL vs reference emulator)

`run_random_isa.py` generates seeded, straight-line AISA kernels, runs the same
flat image on the reference emulator (`sw/aurora_asm`) and the Verilator RTL
system model, and compares every dumped GPR and predicate word. It is the first
increment of the G8.2/MV1 random ISA differential.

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
- Not covered yet: memory instructions, control flow/divergence, fault
  injection, uniform registers, FP conversions, MMA, and a coverage report.
  Opcodes absent from the RTL are excluded rather than expected to fault.

A mismatch is a real differential failure: minimize it, decide whether the
emulator/spec or the RTL is wrong, and add a directed test for the minimized
case. Never edit the golden by hand.
