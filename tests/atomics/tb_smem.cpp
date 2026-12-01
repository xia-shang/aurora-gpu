// Standalone Verilator testbench for the Aurora shared-memory array.
//
// The TB drives SharedMem's Decoupled request/response port with a scenario
// file (one request per line) and prints the returned old/read value plus the
// cycle count. The Python driver (tests/atomics/run_smem.py) builds the
// scenario, models the expected 32-bit shared array independently and checks
// every response.
//
// Scenario syntax (one command per line, '#' starts a comment):
//   req <write> <atomic> <op> <addr> <data> <cmp> <signed>
// Fields are decimal or 0x-prefixed; <addr> is a byte offset in 32 KiB
// shared memory and must be 4-byte aligned.
//
// For every request the TB prints:
//   resp <index> data=0x<hex> cycles=<n>
//
// Build/run (see tests/atomics/run_smem.py):
//   verilator --cc --exe --build --top-module SharedMem \
//     -Mdir build/smem_obj -o smem_sim \
//     hw/build/rtl-smem/SharedMem.sv tests/atomics/tb_smem.cpp
//   build/smem_obj/smem_sim --scenario build/smem.scn

#include "VSharedMem.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static VSharedMem *dut = nullptr;
static uint64_t cycle_count = 0;
static constexpr uint64_t MAX_CYCLES = 10000;

struct Req {
  bool write = false;
  bool atomic = false;
  uint32_t op = 0;
  uint32_t addr = 0;
  uint32_t data = 0;
  uint32_t cmp = 0;
  bool sgn = false;
};

static void tick() {
  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  cycle_count++;
}

// Drive one request until it fires, then wait for the response. Returns the
// response data (the old value for atomic requests, the current word for
// plain loads).
static uint32_t run_req(const Req &r) {
  dut->io_req_valid = 1;
  dut->io_req_bits_write = r.write ? 1 : 0;
  dut->io_req_bits_addr = r.addr & 0x7fff;
  dut->io_req_bits_data = r.data;
  dut->io_req_bits_strb = 0xf;
  dut->io_req_bits_atomic = r.atomic ? 1 : 0;
  dut->io_req_bits_atomicOp = r.op & 0x7;
  dut->io_req_bits_atomicData = r.data;
  dut->io_req_bits_atomicCmp = r.cmp;
  dut->io_req_bits_atomicSigned = r.sgn ? 1 : 0;
  dut->io_resp_ready = 1;

  uint64_t guard = 0;
  while (!(dut->io_req_valid && dut->io_req_ready)) {
    tick();
    if (++guard > MAX_CYCLES) {
      fprintf(stderr, "tb_smem: request handshake timeout\n");
      exit(2);
    }
  }
  tick();  // request accepted
  dut->io_req_valid = 0;

  while (!dut->io_resp_valid) {
    tick();
    if (++guard > MAX_CYCLES) {
      fprintf(stderr, "tb_smem: response timeout\n");
      exit(2);
    }
  }
  uint32_t data = dut->io_resp_bits_data;
  tick();  // response accepted (io_resp_ready is 1)
  return data;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::string scenario;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--scenario" && i + 1 < argc) scenario = argv[++i];
  }
  if (scenario.empty()) {
    fprintf(stderr, "usage: smem_sim --scenario <file>\n");
    return 1;
  }

  std::ifstream f(scenario);
  if (!f) {
    fprintf(stderr, "cannot open scenario %s\n", scenario.c_str());
    return 1;
  }

  dut = new VSharedMem;
  dut->clock = 0;
  dut->reset = 1;
  dut->io_req_valid = 0;
  dut->io_req_bits_write = 0;
  dut->io_req_bits_addr = 0;
  dut->io_req_bits_data = 0;
  dut->io_req_bits_strb = 0;
  dut->io_req_bits_atomic = 0;
  dut->io_req_bits_atomicOp = 0;
  dut->io_req_bits_atomicData = 0;
  dut->io_req_bits_atomicCmp = 0;
  dut->io_req_bits_atomicSigned = 0;
  dut->io_resp_ready = 1;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  tick();

  std::string line;
  int index = 0;
  while (std::getline(f, line)) {
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream ss(line);
    std::string cmd;
    if (!(ss >> cmd)) continue;
    if (cmd != "req") {
      fprintf(stderr, "tb_smem: unknown command '%s'\n", cmd.c_str());
      return 1;
    }
    Req r;
    unsigned w = 0, a = 0, op = 0, sg = 0;
    std::string addr, data, cmp;
    if (!(ss >> w >> a >> op >> addr >> data >> cmp >> sg)) {
      fprintf(stderr, "tb_smem: bad req line: %s\n", line.c_str());
      return 1;
    }
    r.write = w != 0;
    r.atomic = a != 0;
    r.op = op;
    r.addr = (uint32_t)std::strtoul(addr.c_str(), nullptr, 0);
    r.data = (uint32_t)std::strtoul(data.c_str(), nullptr, 0);
    r.cmp = (uint32_t)std::strtoul(cmp.c_str(), nullptr, 0);
    r.sgn = sg != 0;
    if (r.addr & 3) {
      fprintf(stderr, "tb_smem: misaligned address 0x%x\n", r.addr);
      return 1;
    }
    uint64_t t0 = cycle_count;
    uint32_t got = run_req(r);
    printf("resp %d data=0x%08x cycles=%llu\n", index, got,
           (unsigned long long)(cycle_count - t0));
    index++;
  }

  dut->final();
  delete dut;
  return 0;
}
