// Standalone Verilator bench for the Aurora warp MMA unit.
//
// Build (from the repository root):
//   scripts/sbt.sh hw "runMain aurora.MMAUnitGen build/rtl-mma"
//   verilator --cc --exe --build -O2 -j 8 --top-module MMAUnit \
//       -Mdir build/mma_obj -o mma_sim -Wno-fatal -Wno-WIDTH \
//       -Wno-UNOPTFLAT -Wno-UNUSEDSIGNAL \
//       hw/build/rtl-mma/MMAUnit.sv sim/mma_main.cpp
//
// Input (stdin), whitespace separated:
//   n                                   number of vectors
//   per vector: op(0=int8, 1=f16, 2=bf16)
//               32*8 A words, 32*4 B words, 32*4 C words (hex)
// Output (stdout):
//   per vector: "<supported> <done>" then 32*4 D words (hex)
//
// The Python driver is tests/test_mma_model.py, which packs fragments with
// aurora_asm.mma and compares against the same reference model the emulator
// uses.  This bench exists so the RTL dot-product tree is checked against
// that model without elaborating the full AuroraTop system.
#include "VMMAUnit.h"
#include "verilated.h"

#include <cstdint>
#include <iostream>

static VMMAUnit *dut;

static void tick() {
  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
}

#define A_LANE(l) {&dut->io_a_##l##_0, &dut->io_a_##l##_1, &dut->io_a_##l##_2, &dut->io_a_##l##_3, &dut->io_a_##l##_4, &dut->io_a_##l##_5, &dut->io_a_##l##_6, &dut->io_a_##l##_7},
#define B_LANE(l) {&dut->io_b_##l##_0, &dut->io_b_##l##_1, &dut->io_b_##l##_2, &dut->io_b_##l##_3},
#define C_LANE(l) {&dut->io_c_##l##_0, &dut->io_c_##l##_1, &dut->io_c_##l##_2, &dut->io_c_##l##_3},
#define D_LANE(l) {&dut->io_d_##l##_0, &dut->io_d_##l##_1, &dut->io_d_##l##_2, &dut->io_d_##l##_3},

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VMMAUnit;

  uint32_t *a_ports[32][8] = {
  A_LANE(0)
  A_LANE(1)
  A_LANE(2)
  A_LANE(3)
  A_LANE(4)
  A_LANE(5)
  A_LANE(6)
  A_LANE(7)
  A_LANE(8)
  A_LANE(9)
  A_LANE(10)
  A_LANE(11)
  A_LANE(12)
  A_LANE(13)
  A_LANE(14)
  A_LANE(15)
  A_LANE(16)
  A_LANE(17)
  A_LANE(18)
  A_LANE(19)
  A_LANE(20)
  A_LANE(21)
  A_LANE(22)
  A_LANE(23)
  A_LANE(24)
  A_LANE(25)
  A_LANE(26)
  A_LANE(27)
  A_LANE(28)
  A_LANE(29)
  A_LANE(30)
  A_LANE(31)
  };
  uint32_t *b_ports[32][4] = {
  B_LANE(0)
  B_LANE(1)
  B_LANE(2)
  B_LANE(3)
  B_LANE(4)
  B_LANE(5)
  B_LANE(6)
  B_LANE(7)
  B_LANE(8)
  B_LANE(9)
  B_LANE(10)
  B_LANE(11)
  B_LANE(12)
  B_LANE(13)
  B_LANE(14)
  B_LANE(15)
  B_LANE(16)
  B_LANE(17)
  B_LANE(18)
  B_LANE(19)
  B_LANE(20)
  B_LANE(21)
  B_LANE(22)
  B_LANE(23)
  B_LANE(24)
  B_LANE(25)
  B_LANE(26)
  B_LANE(27)
  B_LANE(28)
  B_LANE(29)
  B_LANE(30)
  B_LANE(31)
  };
  uint32_t *c_ports[32][4] = {
  C_LANE(0)
  C_LANE(1)
  C_LANE(2)
  C_LANE(3)
  C_LANE(4)
  C_LANE(5)
  C_LANE(6)
  C_LANE(7)
  C_LANE(8)
  C_LANE(9)
  C_LANE(10)
  C_LANE(11)
  C_LANE(12)
  C_LANE(13)
  C_LANE(14)
  C_LANE(15)
  C_LANE(16)
  C_LANE(17)
  C_LANE(18)
  C_LANE(19)
  C_LANE(20)
  C_LANE(21)
  C_LANE(22)
  C_LANE(23)
  C_LANE(24)
  C_LANE(25)
  C_LANE(26)
  C_LANE(27)
  C_LANE(28)
  C_LANE(29)
  C_LANE(30)
  C_LANE(31)
  };
  uint32_t *d_ports[32][4] = {
  D_LANE(0)
  D_LANE(1)
  D_LANE(2)
  D_LANE(3)
  D_LANE(4)
  D_LANE(5)
  D_LANE(6)
  D_LANE(7)
  D_LANE(8)
  D_LANE(9)
  D_LANE(10)
  D_LANE(11)
  D_LANE(12)
  D_LANE(13)
  D_LANE(14)
  D_LANE(15)
  D_LANE(16)
  D_LANE(17)
  D_LANE(18)
  D_LANE(19)
  D_LANE(20)
  D_LANE(21)
  D_LANE(22)
  D_LANE(23)
  D_LANE(24)
  D_LANE(25)
  D_LANE(26)
  D_LANE(27)
  D_LANE(28)
  D_LANE(29)
  D_LANE(30)
  D_LANE(31)
  };

  dut->reset = 1;
  dut->clock = 0;
  dut->eval();
  tick();
  dut->reset = 0;
  dut->eval();

  int n = 0;
  if (!(std::cin >> n) || n < 0) {
    std::cerr << "mma_sim: expected a vector count on stdin\n";
    return 1;
  }
  std::cout << std::hex;
  for (int v = 0; v < n; ++v) {
    unsigned op = 0;
    if (!(std::cin >> op)) {
      std::cerr << "mma_sim: short input at vector " << v << "\n";
      return 1;
    }
    for (int l = 0; l < 32; ++l)
      for (int w = 0; w < 8; ++w) {
        unsigned long x = 0;
        std::cin >> std::hex >> x;
        *a_ports[l][w] = static_cast<uint32_t>(x);
      }
    for (int l = 0; l < 32; ++l)
      for (int w = 0; w < 4; ++w) {
        unsigned long x = 0;
        std::cin >> std::hex >> x;
        *b_ports[l][w] = static_cast<uint32_t>(x);
      }
    for (int l = 0; l < 32; ++l)
      for (int w = 0; w < 4; ++w) {
        unsigned long x = 0;
        std::cin >> std::hex >> x;
        *c_ports[l][w] = static_cast<uint32_t>(x);
      }

    dut->io_op = op & 3;
    // The caller only starts supported ops, exactly like SIMTCore.
    // Ops 0 (INT8), 1 (FP16) and 2 (BF16) are supported.  INT8 completes on
    // the cycle after `start`; FP16/BF16 walk K=16 accumulator steps, so
    // poll done.
    bool supported = (op == 0 || op == 1 || op == 2);
    dut->io_start = supported ? 1 : 0;
    tick();
    bool done = dut->io_done != 0;
    // `start` must be a one-cycle pulse: deassert it before polling so the
    // FP16/BF16 sequencer does not restart.
    dut->io_start = 0;
    for (int cycle = 0; cycle < 64 && !done; ++cycle) {
      tick();
      done = dut->io_done != 0;
    }
    std::cout << (dut->io_supported != 0) << " " << done << "\n";
    if (done) {
      for (int l = 0; l < 32; ++l) {
        for (int w = 0; w < 4; ++w) {
          std::cout << *d_ports[l][w] << (w == 3 ? '\n' : ' ');
        }
      }
    } else {
      for (int l = 0; l < 32; ++l) {
        std::cout << "0 0 0 0\n";
      }
    }
    dut->io_start = 0;
    tick();
  }
  delete dut;
  return 0;
}
