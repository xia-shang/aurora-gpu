// Command-driven Verilator harness for the bounded Vaiommu G4.4.4d slice.
// Reads simple host/memory commands from stdin, drives the generated RTL and
// prints readback values used by tests/vaiommu/run_vaiommu.py for the
// independent Python-model differential.
#include "VVaiommu.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static constexpr uint64_t MEM_BYTES = 4ull << 20;
static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VVaiommu *dut = nullptr;
static uint64_t cycles = 0;
static uint64_t mem_reqs = 0;

struct PendingResp {
  bool valid = false;
  uint32_t data[16] = {0};
};
static PendingResp pend;

struct ScanBeat {
  uint32_t data[16];
  uint64_t hpa, gpa;
  uint32_t page, last;
};
static std::vector<ScanBeat> scan_beats;
static size_t scan_printed = 0;
static bool scan_ready = true;

static uint32_t mem32(uint64_t a) {
  if (a + 4 > MEM_BYTES) return 0;
  return (uint32_t)mem[a] | ((uint32_t)mem[a + 1] << 8) |
         ((uint32_t)mem[a + 2] << 16) | ((uint32_t)mem[a + 3] << 24);
}
static void put32(uint64_t a, uint32_t v) {
  if (a + 4 > MEM_BYTES) return;
  for (int i = 0; i < 4; i++) mem[a + i] = (v >> (8 * i)) & 0xFF;
}
static uint64_t mem64(uint64_t a) {
  return (uint64_t)mem32(a) | ((uint64_t)mem32(a + 4) << 32);
}
static void put64(uint64_t a, uint64_t v) {
  put32(a, (uint32_t)v);
  put32(a + 4, (uint32_t)(v >> 32));
}

static void eval_comb() {
  dut->clock = 0;
  dut->eval();
}

static void tick() {
  const bool haveResp = pend.valid;
  dut->io_mem_req_ready = pend.valid ? 0 : 1;
  dut->io_mem_resp_valid = haveResp ? 1 : 0;
  dut->io_scanBeat_ready = scan_ready ? 1 : 0;
  if (haveResp) {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = pend.data[i];
  }
  dut->io_mem_resp_bits_id = 0;
  dut->io_mem_resp_bits_sectorMask = 3;
  eval_comb();

  if (dut->io_scanBeat_valid && dut->io_scanBeat_ready) {
    ScanBeat b{};
    for (int i = 0; i < 16; i++) b.data[i] = dut->io_scanBeat_bits_data[i];
    b.hpa = (uint64_t)dut->io_scanBeat_bits_hpa;
    b.gpa = (uint64_t)dut->io_scanBeat_bits_gpa;
    b.page = (uint32_t)dut->io_scanBeat_bits_page;
    b.last = (uint32_t)dut->io_scanBeat_bits_last;
    scan_beats.push_back(b);
  }

  const bool reqFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool respFire = haveResp && dut->io_mem_resp_ready;
  const bool wr = dut->io_mem_req_bits_write;
  const bool atomic = dut->io_mem_req_bits_atomic;
  const uint64_t addr = (uint64_t)dut->io_mem_req_bits_addr;
  const uint64_t strb = (uint64_t)dut->io_mem_req_bits_strb;
  const uint32_t op = (uint32_t)dut->io_mem_req_bits_atomicOp;
  const uint32_t atomicSize = (uint32_t)dut->io_mem_req_bits_atomicSize;
  const uint64_t atomicData = (uint64_t)dut->io_mem_req_bits_atomicData;
  const uint64_t atomicCmp = (uint64_t)dut->io_mem_req_bits_atomicCmp;
  const bool atomicSigned = dut->io_mem_req_bits_atomicSigned != 0;
  uint32_t data[16];
  for (int i = 0; i < 16; i++) data[i] = dut->io_mem_req_bits_data[i];

  dut->clock = 1;
  dut->eval();
  cycles++;
  dut->clock = 0;
  dut->eval();

  if (respFire) pend.valid = false;
  if (reqFire) {
    if (pend.valid) {
      std::fprintf(stderr, "tb_vaiommu: overlapping memory request\n");
      std::exit(2);
    }
    mem_reqs++;
    std::memset(pend.data, 0, sizeof(pend.data));
    if (atomic) {
      const int nbytes = atomicSize == 3 ? 8 : 4;
      uint64_t old = 0;
      for (int i = 0; i < nbytes; i++) {
        uint64_t b = (addr + i < MEM_BYTES) ? mem[addr + i] : 0;
        old |= b << (8 * i);
      }
      const uint64_t mask = nbytes == 8 ? ~0ull : 0xFFFFFFFFull;
      const uint64_t operand = atomicData & mask;
      const uint64_t cmp = atomicCmp & mask;
      uint64_t next = old;
      if (op == 0) next = (old + operand) & mask;
      else if (op == 1) next = old < operand ? old : operand;
      else if (op == 2) next = old < operand ? operand : old;
      else if (op == 3) next = old & operand;
      else if (op == 4) next = old | operand;
      else if (op == 5) next = old ^ operand;
      else if (op == 6) next = operand;
      else if (op == 7) next = old == cmp ? operand : old;
      for (int i = 0; i < nbytes; i++) {
        if (addr + i < MEM_BYTES) mem[addr + i] = (next >> (8 * i)) & 0xFF;
      }
      (void)atomicSigned;
      pend.data[0] = (uint32_t)old;
      pend.data[1] = (uint32_t)(old >> 32);
    } else if (wr) {
      for (int i = 0; i < 64; i++) {
        if ((strb & (1ull << i)) && addr + i < MEM_BYTES) {
          mem[addr + i] = (data[i / 4] >> (8 * (i % 4))) & 0xFF;
        }
      }
    } else {
      const uint64_t base = addr & ~63ull;
      for (int i = 0; i < 16; i++) pend.data[i] = mem32(base + 4 * i);
    }
    pend.valid = true;
  }
}

static void reset_dut() {
  dut->reset = 1;
  dut->io_hostWr = 0;
  dut->io_hostAddr = 0;
  dut->io_hostWdata = 0;
  dut->io_scanBeat_ready = 1;
  dut->io_mem_req_ready = 1;
  dut->io_mem_resp_valid = 0;
  dut->io_mem_resp_bits_data[0] = 0;
  dut->io_mem_resp_bits_id = 0;
  dut->io_mem_resp_bits_sectorMask = 3;
  for (int i = 0; i < 4; i++) tick();
  dut->reset = 0;
  tick();
  pend.valid = false;
}

static uint32_t host_read(uint32_t word) {
  dut->io_hostWr = 0;
  dut->io_hostAddr = word & 0xF;
  eval_comb();
  return dut->io_hostRdata;
}

static void host_write(uint32_t word, uint32_t value) {
  dut->io_hostWr = 1;
  dut->io_hostAddr = word & 0xF;
  dut->io_hostWdata = value;
  tick();
  dut->io_hostWr = 0;
}

static uint64_t parse_u64(const std::string &s) {
  return std::strtoull(s.c_str(), nullptr, 0);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VVaiommu;
  reset_dut();
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "MW") {
      std::string a, v;
      in >> a >> v;
      put64(parse_u64(a), parse_u64(v));
    } else if (cmd == "MR") {
      std::string a;
      in >> a;
      std::printf("MEM %016llx\n",
                  (unsigned long long)mem64(parse_u64(a)));
    } else if (cmd == "W") {
      std::string a, v;
      in >> a >> v;
      host_write((uint32_t)parse_u64(a), (uint32_t)parse_u64(v));
    } else if (cmd == "R") {
      std::string a;
      in >> a;
      std::printf("READ %08x\n", host_read((uint32_t)parse_u64(a)));
    } else if (cmd == "T") {
      std::string n;
      in >> n;
      uint64_t cnt = parse_u64(n);
      for (uint64_t i = 0; i < cnt; i++) tick();
    } else if (cmd == "WAIT_IDLE") {
      std::string m;
      in >> m;
      uint64_t maxc = parse_u64(m);
      uint64_t waited = 0;
      // STATUS busy is bit 1.
      while (waited <= maxc) {
        uint32_t st = host_read(12);
        if (!(st & 2u)) break;
        tick();
        waited++;
      }
      std::printf("IDLE %llu\n", (unsigned long long)waited);
    } else if (cmd == "WAIT_MEMREQ") {
      std::string n, m;
      in >> n >> m;
      uint64_t want = parse_u64(n), maxc = parse_u64(m);
      uint64_t waited = 0;
      while (mem_reqs < want && waited < maxc) {
        tick();
        waited++;
      }
      std::printf("MEMREQ %llu %llu\n",
                  (unsigned long long)mem_reqs, (unsigned long long)waited);
    } else if (cmd == "MEMREQS") {
      std::printf("MEMREQ %llu 0\n", (unsigned long long)mem_reqs);
    } else if (cmd == "SCANREADY") {
      std::string n; in >> n;
      scan_ready = parse_u64(n) != 0;
    } else if (cmd == "BEATS") {
      std::printf("BEATS %zu\n", scan_beats.size() - scan_printed);
      for (size_t i = scan_printed; i < scan_beats.size(); i++) {
        const auto &b = scan_beats[i];
        std::printf("BEAT %llu %llu %u %u", (unsigned long long)b.hpa,
                    (unsigned long long)b.gpa, b.page, b.last);
        for (int k = 0; k < 16; k++) std::printf(" %08x", b.data[k]);
        std::printf("\n");
      }
      scan_printed = scan_beats.size();
    } else if (cmd == "QUIT") {
      break;
    }
  }
  dut->final();
  delete dut;
  return 0;
}
