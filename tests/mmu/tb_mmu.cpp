// Standalone Verilator testbench for the Aurora MMU.
//
// The TB holds a physical-memory image (1 MiB) and drives the MMU's
// AuroraMemPort. The Python driver (tests/mmu/run_mmu.py) writes the image
// and a scenario of translation requests, then compares every result against
// the independent model in tests/test_mmu_model.py.
//
// Scenario file syntax (one command per line, '#' starts a comment):
//   image <path>            load the physical-memory image
//   satp <value>            drive io_satp (MODE in bits 63:60, root PPN below)
//   enable <0|1>            drive io_enable
//   flush                   pulse io_flush for one cycle (no request active)
//   flush-asid <asid>       pulse io_flushAsid with io_flushAsidVal
//   sum <0|1>, mxr <0|1>    drive the sstatus.SUM / MXR privilege bits
//   req <vaddr> <write> <exec> [user]
//
// For each req the TB prints:
//   req <index> paddr=0x<10 hex> fault=<0|1> code=<0..7> memreads=<n> cycles=<n>
// where memreads counts page-table line reads issued while servicing it
// (TLB hit => 0, 4 KiB walk => 3, 2 MiB => 2, 1 GiB => 1).
//
// Build/run (see tests/mmu/run_mmu.py):
//   verilator --cc --exe --build --top-module MMU \
//     -Mdir hw/build/mmu/obj_dir -o mmu_sim \
//     hw/build/rtl-mmu/MMU.sv tests/mmu/tb_mmu.cpp
//   hw/build/mmu/obj_dir/mmu_sim --scenario <file>

#include "VMMU.h"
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

static constexpr uint64_t MEM_BYTES = 1ull << 20;  // 1 MiB physical image
static constexpr int MEM_LATENCY = 2;
static constexpr uint64_t MAX_REQUEST_CYCLES = 10000;

static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VMMU *dut = nullptr;
static uint64_t cycle_count = 0;

struct Pending {
  bool valid = false;
  int delay = 0;
  uint32_t data[16] = {0};
};
static Pending pend;

struct Events {
  bool req_fire = false;
  bool resp_fire = false;
  bool mem_req_fire = false;
  bool mem_resp_fire = false;
  uint64_t paddr = 0;
  int fault = 0;
  int code = 0;
};

static uint32_t get_word(uint64_t addr) {
  if (addr + 4 > MEM_BYTES) return 0;
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) v |= (uint32_t)mem[addr + i] << (8 * i);
  return v;
}

static void put_word(uint64_t addr, uint32_t value) {
  if (addr + 4 > MEM_BYTES) return;
  for (int i = 0; i < 4; i++) mem[addr + i] = (value >> (8 * i)) & 0xFF;
}

// One clock step. The TB drives the memory response and the request-side
// handshake, samples every Decoupled fire, then advances the clock.
static Events tick() {
  const bool have_resp = pend.valid && pend.delay == 0;

  dut->io_mem_req_ready = pend.valid ? 0 : 1;
  dut->io_mem_resp_valid = have_resp ? 1 : 0;
  if (have_resp) {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = pend.data[i];
  }
  dut->io_mem_resp_bits_id = 0;
  dut->eval();

  Events e;
  e.req_fire = dut->io_req_valid && dut->io_req_ready;
  e.resp_fire = dut->io_resp_valid && dut->io_resp_ready;
  e.paddr = (uint64_t)dut->io_resp_bits_paddr;
  e.fault = (int)dut->io_resp_bits_fault;
  e.code = (int)dut->io_resp_bits_faultCode;
  e.mem_req_fire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  e.mem_resp_fire = have_resp && dut->io_mem_resp_ready;

  const bool mem_write = dut->io_mem_req_bits_write;
  const uint64_t mem_addr = (uint64_t)dut->io_mem_req_bits_addr;
  const uint64_t mem_strb = (uint64_t)dut->io_mem_req_bits_strb;
  uint32_t mem_data[16];
  for (int i = 0; i < 16; i++) mem_data[i] = dut->io_mem_req_bits_data[i];

  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  cycle_count++;

  if (e.mem_resp_fire) {
    pend.valid = false;
  } else if (pend.valid && pend.delay > 0) {
    pend.delay--;
  }

  if (e.mem_req_fire) {
    if (pend.valid) {
      std::fprintf(stderr, "tb_mmu: protocol error: overlapping memory requests\n");
      std::exit(2);
    }
    if (mem_addr % 8 != 0) {
      std::fprintf(stderr, "tb_mmu: PTE read not 8-byte aligned: 0x%llx\n",
                   (unsigned long long)mem_addr);
      std::exit(2);
    }
    std::memset(pend.data, 0, sizeof(pend.data));
    if (mem_write) {
      for (int i = 0; i < 64; i++) {
        if (mem_strb & (1ull << i)) {
          const uint64_t a = mem_addr + i;
          if (a < MEM_BYTES) mem[a] = (mem_data[i / 4] >> (8 * (i % 4))) & 0xFF;
        }
      }
    } else {
      // A read returns the whole naturally aligned 64-byte line.
      const uint64_t line = mem_addr & ~63ull;
      for (int i = 0; i < 16; i++) pend.data[i] = get_word(line + 4 * i);
    }
    pend.valid = true;
    pend.delay = MEM_LATENCY;
  }

  return e;
}

static void reset_dut() {
  dut->reset = 1;
  dut->io_req_valid = 0;
  dut->io_req_bits_vaddr = 0;
  dut->io_req_bits_write = 0;
  dut->io_req_bits_exec = 0;
  dut->io_req_bits_user = 0;
  dut->io_resp_ready = 0;
  dut->io_mem_req_ready = 1;
  dut->io_mem_resp_valid = 0;
  dut->io_mem_resp_bits_data[0] = 0;
  dut->io_mem_resp_bits_id = 0;
  dut->io_satp = 0;
  dut->io_enable = 0;
  dut->io_flush = 0;
  dut->io_flushAsid = 0;
  dut->io_flushAsidVal = 0;
  dut->io_sum = 0;
  dut->io_mxr = 0;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  tick();
  pend.valid = false;
  pend.delay = 0;
}

struct Result {
  uint64_t paddr = 0;
  int fault = 0;
  int code = 0;
  uint64_t memreads = 0;
  uint64_t cycles = 0;
};

static Result do_translate(uint64_t vaddr, int write, int exec_, int user) {
  Result r;
  const uint64_t start = cycle_count;

  dut->io_req_valid = 1;
  dut->io_req_bits_vaddr = vaddr;
  dut->io_req_bits_write = write;
  dut->io_req_bits_exec = exec_;
  dut->io_req_bits_user = user;
  dut->io_resp_ready = 1;

  uint64_t guard = 0;
  for (;;) {
    Events e = tick();
    r.memreads += e.mem_req_fire;
    if (e.req_fire) break;
    if (++guard > MAX_REQUEST_CYCLES) {
      std::fprintf(stderr, "tb_mmu: request 0x%llx never accepted\n",
                   (unsigned long long)vaddr);
      std::exit(3);
    }
  }
  dut->io_req_valid = 0;

  guard = 0;
  for (;;) {
    Events e = tick();
    r.memreads += e.mem_req_fire;
    if (e.resp_fire) {
      r.paddr = e.paddr;
      r.fault = e.fault;
      r.code = e.code;
      break;
    }
    if (++guard > MAX_REQUEST_CYCLES) {
      std::fprintf(stderr, "tb_mmu: request 0x%llx never completed\n",
                   (unsigned long long)vaddr);
      std::exit(3);
    }
  }
  dut->io_resp_ready = 0;
  r.cycles = cycle_count - start;
  return r;
}

static bool load_image(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "tb_mmu: cannot open image %s\n", path.c_str());
    return false;
  }
  std::fill(mem.begin(), mem.end(), 0);
  f.read((char *)mem.data(), MEM_BYTES);
  return true;
}

static uint64_t parse_u64(const std::string &s) {
  return std::strtoull(s.c_str(), nullptr, 0);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::string scenario;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--scenario" && i + 1 < argc) {
      scenario = argv[++i];
    } else {
      std::fprintf(stderr, "tb_mmu: unknown argument %s\n", argv[i]);
      return 1;
    }
  }
  if (scenario.empty()) {
    std::fprintf(stderr, "usage: mmu_sim --scenario <file>\n");
    return 1;
  }

  std::ifstream f(scenario);
  if (!f) {
    std::fprintf(stderr, "tb_mmu: cannot open scenario %s\n", scenario.c_str());
    return 1;
  }

  dut = new VMMU;
  reset_dut();

  uint64_t req_index = 0;
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    lineno++;
    const auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream ss(line);
    std::string cmd;
    if (!(ss >> cmd)) continue;

    if (cmd == "image") {
      std::string path;
      if (!(ss >> path) || !load_image(path)) return 2;
    } else if (cmd == "satp") {
      std::string v;
      if (!(ss >> v)) return 2;
      dut->io_satp = parse_u64(v);
    } else if (cmd == "enable") {
      int v = 0;
      if (!(ss >> v)) return 2;
      dut->io_enable = v ? 1 : 0;
    } else if (cmd == "sum") {
      int v = 0;
      if (!(ss >> v)) return 2;
      dut->io_sum = v ? 1 : 0;
    } else if (cmd == "mxr") {
      int v = 0;
      if (!(ss >> v)) return 2;
      dut->io_mxr = v ? 1 : 0;
    } else if (cmd == "flush") {
      dut->io_flush = 1;
      tick();
      dut->io_flush = 0;
      tick();
    } else if (cmd == "flush-asid") {
      std::string v;
      if (!(ss >> v)) return 2;
      dut->io_flushAsidVal = parse_u64(v) & 0x1ff;
      dut->io_flushAsid = 1;
      tick();
      dut->io_flushAsid = 0;
      tick();
    } else if (cmd == "req") {
      std::string va;
      int write = 0, exec_ = 0, user = 0;
      if (!(ss >> va >> write >> exec_)) {
        std::fprintf(stderr, "tb_mmu:%d: bad req\n", lineno);
        return 2;
      }
      if (!(ss >> user)) user = 0;  // older three-field scenarios default S-mode
      Result r = do_translate(parse_u64(va), write, exec_, user);
      std::printf("req %llu paddr=0x%010llx fault=%d code=%d memreads=%llu cycles=%llu\n",
                  (unsigned long long)req_index,
                  (unsigned long long)r.paddr, r.fault, r.code,
                  (unsigned long long)r.memreads,
                  (unsigned long long)r.cycles);
      req_index++;
    } else {
      std::fprintf(stderr, "tb_mmu:%d: unknown command %s\n", lineno, cmd.c_str());
      return 2;
    }
  }

  std::printf("done requests=%llu cycles=%llu\n",
              (unsigned long long)req_index, (unsigned long long)cycle_count);
  delete dut;
  return 0;
}
