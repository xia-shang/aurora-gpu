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
//   req64 <write> <atomic> <op> <addr> <data64> <cmp64> <signed>
// Fields are decimal or 0x-prefixed; <addr> is a byte offset in 32 KiB
// shared memory (4-byte aligned for req, 8-byte aligned for req64).
//
// For every request the TB prints:
//   resp <index> data=0x<hex> cycles=<n>
//   resp64 <index> data=0x<16-hex> cycles=<n>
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
  uint64_t data = 0;
  uint64_t cmp = 0;
  bool sgn = false;
  bool wide = false;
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
static uint64_t run_req(const Req &r) {
  dut->io_req_valid = 1;
  dut->io_req_bits_write = r.write ? 1 : 0;
  dut->io_req_bits_addr = r.addr & 0x7fff;
  dut->io_req_bits_data = static_cast<uint32_t>(r.data);
  dut->io_req_bits_strb = 0xf;
  dut->io_req_bits_atomic = r.atomic ? 1 : 0;
  dut->io_req_bits_atomicOp = r.op & 0x7;
  dut->io_req_bits_atomicSize = r.wide ? 3 : 2;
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
  uint64_t data = r.wide
      ? (static_cast<uint64_t>(dut->io_resp_bits_data) |
         (static_cast<uint64_t>(dut->io_resp_bits_dataHi) << 32))
      : static_cast<uint64_t>(dut->io_resp_bits_data);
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
  dut->io_req_bits_atomicSize = 2;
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
    const bool wide = cmd == "req64";
    if (cmd != "req" && !wide) {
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
    r.data = std::strtoull(data.c_str(), nullptr, 0);
    r.cmp = std::strtoull(cmp.c_str(), nullptr, 0);
    r.sgn = sg != 0;
    r.wide = wide;
    if (r.addr & (wide ? 7 : 3)) {
      fprintf(stderr, "tb_smem: misaligned address 0x%x\n", r.addr);
      return 1;
    }
    uint64_t t0 = cycle_count;
    uint64_t got = run_req(r);
    if (wide)
      printf("resp64 %d data=0x%016llx cycles=%llu\n", index,
             (unsigned long long)got,
             (unsigned long long)(cycle_count - t0));
    else
      printf("resp %d data=0x%08x cycles=%llu\n", index,
             static_cast<uint32_t>(got),
             (unsigned long long)(cycle_count - t0));
    index++;
  }

  dut->final();
  delete dut;
  return 0;
}
