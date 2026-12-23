// Command-driven Verilator harness for the opt-in AtsPriVai transport/queue
// extension. Mirrors the same host command protocol used by the Python model
// differential and records prg response handshakes and invalidation pulses.
#include "VAtsPriVai.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static VAtsPriVai *dut = nullptr;
static bool prg_ready = true;
static bool inv_busy = false;
static bool inv_ack = false;
static bool start_block = false;
static uint64_t cycles = 0;

struct RespRec {
  uint32_t seq, asid, vmid, pages, access, perm, code;
  uint64_t va;
};
struct InvRec {
  uint32_t scope, asid, vmid, pages;
  uint64_t va;
};
static std::vector<RespRec> resps;
static std::vector<InvRec> invs;
static size_t resp_printed = 0;
static size_t inv_printed = 0;

static uint64_t parse_u64(const std::string &s) {
  return std::strtoull(s.c_str(), nullptr, 0);
}

static void tick(int wr_word = -1, uint32_t wdata = 0) {
  dut->io_hostWr = wr_word >= 0 ? 1 : 0;
  dut->io_hostAddr = wr_word >= 0 ? (wr_word & 0x1F) : 0;
  dut->io_hostWdata = wr_word >= 0 ? wdata : 0;
  dut->io_prgReady = prg_ready ? 1 : 0;
  dut->io_invBusy = inv_busy ? 1 : 0;
  dut->io_invAck = inv_ack ? 1 : 0;
  dut->io_startBlock = start_block ? 1 : 0;
  dut->clock = 0;
  dut->eval();
  if (dut->io_prgValid && dut->io_prgReady) {
    RespRec r{};
    r.seq = dut->io_prgBits_seq;
    r.asid = dut->io_prgBits_asid;
    r.vmid = dut->io_prgBits_vmid;
    r.va = (uint64_t)dut->io_prgBits_va;
    r.pages = dut->io_prgBits_pages;
    r.access = dut->io_prgBits_access;
    r.perm = dut->io_prgBits_perm;
    r.code = dut->io_prgBits_responseCode;
    resps.push_back(r);
  }
  const bool pAll = dut->io_invAll;
  const bool pAsid = dut->io_invAsid;
  const bool pVmid = dut->io_invVmid;
  const bool pVa = dut->io_invVa;
  if (pAll || pAsid || pVmid || pVa) {
    InvRec p{};
    p.scope = pAll ? 0 : (pVmid ? 1 : (pAsid ? 2 : 3));
    p.asid = pAsid ? dut->io_invAsidVal :
      (pVa ? dut->io_invVaAsid : dut->io_invAsidVal);
    p.vmid = pVmid ? dut->io_invVmidVal :
      (pVa ? dut->io_invVaVmid : dut->io_invVmidVal);
    p.va = pVa ? (uint64_t)dut->io_invVaVal : 0;
    p.pages = pVa ? dut->io_invVaPages : 0;
    invs.push_back(p);
  }
  dut->clock = 1;
  dut->eval();
  cycles++;
  dut->clock = 0;
  dut->eval();
}

static uint32_t host_read(uint32_t word) {
  dut->io_hostWr = 0;
  dut->io_hostAddr = word & 0x1F;
  dut->clock = 0;
  dut->eval();
  return dut->io_hostRdata;
}

static void reset_dut() {
  dut->reset = 1;
  dut->io_hostWr = 0;
  dut->io_hostAddr = 0;
  dut->io_hostWdata = 0;
  dut->io_prgReady = 1;
  dut->io_invBusy = 0;
  dut->io_invAck = 0;
  dut->io_startBlock = 0;
  for (int i = 0; i < 4; i++) {
    dut->clock = 0; dut->eval();
    dut->clock = 1; dut->eval();
  }
  dut->reset = 0;
  dut->clock = 0; dut->eval();
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VAtsPriVai;
  reset_dut();
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "W") {
      std::string a, v;
      in >> a >> v;
      tick((int)parse_u64(a), (uint32_t)parse_u64(v));
    } else if (cmd == "T") {
      std::string n;
      in >> n;
      for (uint64_t i = 0; i < parse_u64(n); i++) tick();
    } else if (cmd == "R") {
      std::string a;
      in >> a;
      std::printf("READ %08x\n", host_read((uint32_t)parse_u64(a)));
    } else if (cmd == "PRGREADY") {
      std::string n; in >> n; prg_ready = parse_u64(n) != 0;
    } else if (cmd == "INVBUSY") {
      std::string n; in >> n; inv_busy = parse_u64(n) != 0;
    } else if (cmd == "INVACK") {
      std::string n; in >> n; inv_ack = parse_u64(n) != 0;
    } else if (cmd == "STARTBLOCK") {
      std::string n; in >> n; start_block = parse_u64(n) != 0;
    } else if (cmd == "RESPS") {
      std::printf("RESPS %zu\n", resps.size() - resp_printed);
      for (size_t i = resp_printed; i < resps.size(); i++) {
        const auto &r = resps[i];
        std::printf("RESP %u %u %u %llu %u %u %u %u\n",
                    r.seq, r.asid, r.vmid, (unsigned long long)r.va,
                    r.pages, r.access, r.perm, r.code);
      }
      resp_printed = resps.size();
    } else if (cmd == "INVS") {
      std::printf("INVS %zu\n", invs.size() - inv_printed);
      for (size_t i = inv_printed; i < invs.size(); i++) {
        const auto &p = invs[i];
        std::printf("INV %u %u %u %llu %u\n", p.scope, p.asid, p.vmid,
                    (unsigned long long)p.va, p.pages);
      }
      inv_printed = invs.size();
    } else if (cmd == "QUIT") {
      break;
    }
  }
  dut->final();
  delete dut;
  return 0;
}
