#include <functional>
// Directed Verilator testbench for the shared GPU MMU/TLB hierarchy.
// Driven by tests/shared_mmu/run_shared_mmu.py through a scenario file.
#include "VSharedMmu.h"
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

static constexpr int PORTS = 3;
static constexpr uint64_t MEM_BYTES = 4ull << 20;
static constexpr int MEM_LATENCY = 2;

static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VSharedMmu *dut = nullptr;
static uint64_t cycle_count = 0;

struct PendingMem {
  bool valid = false;
  int delay = 0;
  uint32_t data[16] = {0};
};
static PendingMem pend;

struct PortReq {
  bool pending = false;
  bool accepted = false;
  bool respReady = false;
  uint64_t acceptCycle = 0;
  uint64_t acceptLines = 0;
  // request fields
  uint64_t vaddr = 0, satp = 0;
  int write = 0, exec = 0, user = 0, enable = 0;
  int sum = 0, mxr = 0, vmid = 0, context = 0, engine = 0;
};
static PortReq ports[PORTS];
static uint64_t walk_lines = 0;
static uint64_t resp_count = 0;
static uint64_t flush_done_count = 0;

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

static void drivePorts() {
  dut->io_req_0_valid = 0;
  dut->io_req_1_valid = 0;
  dut->io_req_2_valid = 0;
  dut->io_resp_0_ready = ports[0].respReady;
  dut->io_resp_1_ready = ports[1].respReady;
  dut->io_resp_2_ready = ports[2].respReady;
  for (int p = 0; p < PORTS; p++) {
    if (!ports[p].pending || ports[p].accepted) continue;
    switch (p) {
      case 0:
        dut->io_req_0_valid = 1;
        dut->io_req_0_bits_vaddr = ports[p].vaddr;
        dut->io_req_0_bits_write = ports[p].write;
        dut->io_req_0_bits_exec = ports[p].exec;
        dut->io_req_0_bits_user = ports[p].user;
        dut->io_req_0_bits_satp = ports[p].satp;
        dut->io_req_0_bits_enable = ports[p].enable;
        dut->io_req_0_bits_sum = ports[p].sum;
        dut->io_req_0_bits_mxr = ports[p].mxr;
        dut->io_req_0_bits_vmid = ports[p].vmid;
        dut->io_req_0_bits_context = ports[p].context;
        dut->io_req_0_bits_engine = ports[p].engine;
        break;
      case 1:
        dut->io_req_1_valid = 1;
        dut->io_req_1_bits_vaddr = ports[p].vaddr;
        dut->io_req_1_bits_write = ports[p].write;
        dut->io_req_1_bits_exec = ports[p].exec;
        dut->io_req_1_bits_user = ports[p].user;
        dut->io_req_1_bits_satp = ports[p].satp;
        dut->io_req_1_bits_enable = ports[p].enable;
        dut->io_req_1_bits_sum = ports[p].sum;
        dut->io_req_1_bits_mxr = ports[p].mxr;
        dut->io_req_1_bits_vmid = ports[p].vmid;
        dut->io_req_1_bits_context = ports[p].context;
        dut->io_req_1_bits_engine = ports[p].engine;
        break;
      default:
        dut->io_req_2_valid = 1;
        dut->io_req_2_bits_vaddr = ports[p].vaddr;
        dut->io_req_2_bits_write = ports[p].write;
        dut->io_req_2_bits_exec = ports[p].exec;
        dut->io_req_2_bits_user = ports[p].user;
        dut->io_req_2_bits_satp = ports[p].satp;
        dut->io_req_2_bits_enable = ports[p].enable;
        dut->io_req_2_bits_sum = ports[p].sum;
        dut->io_req_2_bits_mxr = ports[p].mxr;
        dut->io_req_2_bits_vmid = ports[p].vmid;
        dut->io_req_2_bits_context = ports[p].context;
        dut->io_req_2_bits_engine = ports[p].engine;
        break;
    }
  }
}

static int hw_ad = 0, hw_ad_atomic = 0;
// Timing inputs for a pulse: set before tick().
static int pulseFlushAll = 0, pulseFlushAsid = 0, pulseFlushVmid = 0;
static int pulseFlushAsidVal = 0, pulseFlushVmidVal = 0;
static int pulseFlushVa = 0, pulseFlushVaAsid = 0, pulseFlushVaVmid = 0;
static int pulseFlushVaPages = 0;
static uint64_t pulseFlushVaVal = 0;

static void resetDut() {
  hw_ad = 0;
  hw_ad_atomic = 0;
  for (int i = 0; i < 5; i++) {
    dut->reset = 1;
    dut->io_hwAd = 0;
    dut->io_hwAdAtomic = 0;
    dut->clock = 0;
    dut->eval();
    dut->clock = 1;
    dut->eval();
  }
  dut->reset = 0;
  dut->clock = 0;
  dut->eval();
}

static void tick() {
  const bool have_resp = pend.valid && pend.delay == 0;
  dut->io_mem_req_ready = pend.valid ? 0 : 1;
  dut->io_mem_resp_valid = have_resp ? 1 : 0;
  if (have_resp)
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = pend.data[i];
  dut->io_mem_resp_bits_id = 0;
  drivePorts();
  dut->io_flush = pulseFlushAll ? 1 : 0;
  dut->io_flushAsid = pulseFlushAsid ? 1 : 0;
  dut->io_flushAsidVal = pulseFlushAsidVal & 0x1ff;
  dut->io_flushVmid = pulseFlushVmid ? 1 : 0;
  dut->io_flushVmidVal = pulseFlushVmidVal & 0xff;
  dut->io_flushVa = pulseFlushVa ? 1 : 0;
  dut->io_flushVaVal = pulseFlushVaVal;
  dut->io_flushVaPages = pulseFlushVaPages & 0xff;
  dut->io_flushVaAsid = pulseFlushVaAsid & 0x1ff;
  dut->io_flushVaVmid = pulseFlushVaVmid & 0xff;
  dut->io_hwAd = hw_ad ? 1 : 0;
  dut->io_hwAdAtomic = hw_ad_atomic ? 1 : 0;
  dut->eval();

  bool req_fire[PORTS] = {false, false, false};
  bool resp_fire[PORTS] = {false, false, false};
  req_fire[0] = dut->io_req_0_valid && dut->io_req_0_ready;
  req_fire[1] = dut->io_req_1_valid && dut->io_req_1_ready;
  req_fire[2] = dut->io_req_2_valid && dut->io_req_2_ready;
  resp_fire[0] = dut->io_resp_0_valid && dut->io_resp_0_ready;
  resp_fire[1] = dut->io_resp_1_valid && dut->io_resp_1_ready;
  resp_fire[2] = dut->io_resp_2_valid && dut->io_resp_2_ready;

  const bool mem_req_fire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool mem_resp_fire = have_resp && dut->io_mem_resp_ready;
  const bool flush_done = dut->io_flushDone;
  const bool applied_all = dut->io_appliedFlush;
  const bool applied_asid = dut->io_appliedFlushAsid;
  const bool applied_vmid = dut->io_appliedFlushVmid;
  const bool applied_va = dut->io_appliedFlushVa;
  const int applied_asid_val = dut->io_appliedFlushAsidVal;
  const int applied_vmid_val = dut->io_appliedFlushVmidVal;
  const uint64_t mem_addr = (uint64_t)dut->io_mem_req_bits_addr;
  const bool mem_write = dut->io_mem_req_bits_write;
  const bool mem_atomic = dut->io_mem_req_bits_atomic;
  const uint32_t mem_atomic_op = (uint32_t)dut->io_mem_req_bits_atomicOp;
  const uint64_t mem_atomic_data = (uint64_t)dut->io_mem_req_bits_atomicData;
  const uint64_t mem_strb = (uint64_t)dut->io_mem_req_bits_strb;
  uint32_t mem_data[16];
  for (int i = 0; i < 16; i++) mem_data[i] = dut->io_mem_req_bits_data[i];

  // Capture response fields before clock edge.
  struct RespCap {
    uint64_t paddr; int fault; int code; uint64_t vaddr;
    int write; int exec; int asid; int vmid; int ctx; int engine;
  } rc[PORTS];
  for (int p = 0; p < PORTS; p++) {
    switch (p) {
      case 0:
        rc[p] = { (uint64_t)dut->io_resp_0_bits_paddr, (int)dut->io_resp_0_bits_fault,
          (int)dut->io_resp_0_bits_faultCode, (uint64_t)dut->io_resp_0_bits_vaddr,
          (int)dut->io_resp_0_bits_write, (int)dut->io_resp_0_bits_exec,
          (int)dut->io_resp_0_bits_asid, (int)dut->io_resp_0_bits_vmid,
          (int)dut->io_resp_0_bits_context, (int)dut->io_resp_0_bits_engine };
        break;
      case 1:
        rc[p] = { (uint64_t)dut->io_resp_1_bits_paddr, (int)dut->io_resp_1_bits_fault,
          (int)dut->io_resp_1_bits_faultCode, (uint64_t)dut->io_resp_1_bits_vaddr,
          (int)dut->io_resp_1_bits_write, (int)dut->io_resp_1_bits_exec,
          (int)dut->io_resp_1_bits_asid, (int)dut->io_resp_1_bits_vmid,
          (int)dut->io_resp_1_bits_context, (int)dut->io_resp_1_bits_engine };
        break;
      default:
        rc[p] = { (uint64_t)dut->io_resp_2_bits_paddr, (int)dut->io_resp_2_bits_fault,
          (int)dut->io_resp_2_bits_faultCode, (uint64_t)dut->io_resp_2_bits_vaddr,
          (int)dut->io_resp_2_bits_write, (int)dut->io_resp_2_bits_exec,
          (int)dut->io_resp_2_bits_asid, (int)dut->io_resp_2_bits_vmid,
          (int)dut->io_resp_2_bits_context, (int)dut->io_resp_2_bits_engine };
        break;
    }
  }

  dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval();
  cycle_count++;
  pulseFlushAll = pulseFlushAsid = pulseFlushVmid = pulseFlushVa = 0;

  if (resp_fire[0] || resp_fire[1] || resp_fire[2]) {
    for (int p = 0; p < PORTS; p++) {
      if (!resp_fire[p]) continue;
      uint64_t lines = walk_lines - ports[p].acceptLines;
      std::printf("RESP %d paddr=0x%llx fault=%d code=%d vaddr=0x%llx "
                  "write=%d exec=%d asid=%d vmid=%d ctx=%d engine=%d "
                  "lines=%llu cycles=%llu\n",
                  p, (unsigned long long)rc[p].paddr, rc[p].fault, rc[p].code,
                  (unsigned long long)rc[p].vaddr, rc[p].write, rc[p].exec,
                  rc[p].asid, rc[p].vmid, rc[p].ctx, rc[p].engine,
                  (unsigned long long)lines,
                  (unsigned long long)(cycle_count - ports[p].acceptCycle));
      ports[p].pending = false;
      ports[p].accepted = false;
      ports[p].respReady = false;
      resp_count++;
    }
  }
  for (int p = 0; p < PORTS; p++) {
    if (req_fire[p]) {
      ports[p].accepted = true;
      ports[p].acceptCycle = cycle_count;
      ports[p].acceptLines = walk_lines;
      std::printf("ACCEPT %d cycle=%llu\n", p,
                  (unsigned long long)cycle_count);
    }
  }
  if (flush_done) {
    flush_done_count++;
    std::printf("FLUSH_DONE cycle=%llu appliedAll=%d appliedAsid=%d "
                "appliedAsidVal=%d appliedVmid=%d appliedVmidVal=%d "
                "appliedVa=%d busy=%d\n",
                (unsigned long long)cycle_count, applied_all ? 1 : 0,
                applied_asid ? 1 : 0, applied_asid_val,
                applied_vmid ? 1 : 0, applied_vmid_val,
                applied_va ? 1 : 0, dut->io_flushBusy ? 1 : 0);
  }

  if (mem_resp_fire) {
    pend.valid = false;
  } else if (pend.valid && pend.delay > 0) {
    pend.delay--;
  }
  if (mem_req_fire) {
    walk_lines++;
    if (pend.valid) {
      std::fprintf(stderr, "tb_shared_mmu: overlapping memory request\n");
      std::exit(2);
    }
    std::memset(pend.data, 0, sizeof(pend.data));
    if (mem_atomic) {
      const int nbytes = 8;
      uint64_t old = 0;
      for (int i = 0; i < nbytes; i++) {
        uint64_t a = mem_addr + i;
        old |= (uint64_t)((a < MEM_BYTES) ? mem[a] : 0) << (8 * i);
      }
      uint64_t next = old;
      if (mem_atomic_op == 4) next = old | mem_atomic_data;
      else if (mem_atomic_op == 3) next = old & mem_atomic_data;
      else if (mem_atomic_op == 5) next = old ^ mem_atomic_data;
      else if (mem_atomic_op == 6) next = mem_atomic_data;
      for (int i = 0; i < nbytes; i++) {
        uint64_t a = mem_addr + i;
        if (a < MEM_BYTES) mem[a] = (next >> (8 * i)) & 0xFF;
      }
      pend.data[0] = (uint32_t)old;
      pend.data[1] = (uint32_t)(old >> 32);
    } else if (mem_write) {
      for (int i = 0; i < 64; i++) {
        if (mem_strb & (1ull << i)) {
          uint64_t a = mem_addr + i;
          if (a < MEM_BYTES) mem[a] = (mem_data[i / 4] >> (8 * (i % 4))) & 0xFF;
        }
      }
    } else {
      const uint64_t line = mem_addr & ~63ull;
      for (int i = 0; i < 16; i++) pend.data[i] = get_word(line + 4 * i);
    }
    pend.valid = true;
    pend.delay = MEM_LATENCY;
  }
}

static void portFromTokens(PortReq &r, std::istringstream &ss) {
  uint64_t vaddr, satp;
  int write, exec, user, enable, sum, mxr, vmid, ctx, eng;
  if (!(ss >> std::hex >> vaddr >> std::dec >> write >> exec >> user
        >> std::hex >> satp >> std::dec >> enable >> sum >> mxr >> vmid >> ctx >> eng)) {
    std::fprintf(stderr, "bad request fields\n");
    std::exit(2);
  }
  r = PortReq();
  r.pending = true;
  r.vaddr = vaddr; r.satp = satp; r.write = write; r.exec = exec;
  r.user = user; r.enable = enable; r.sum = sum; r.mxr = mxr;
  r.vmid = vmid; r.context = ctx; r.engine = eng;
}

static void waitUntil(std::function<bool()> cond, const char *what, int limit = 20000) {
  for (int i = 0; i < limit; i++) {
    if (cond()) return;
    tick();
  }
  std::fprintf(stderr, "tb_shared_mmu: timeout waiting for %s\n", what);
  std::exit(3);
}

static void printStats() {
  std::printf("STAT requests=%u hits=%u misses=%u walks=%u pwcHits=%u "
              "walkLines=%u faults=%u shootdowns=%u flushAll=%u flushAsid=%u "
              "flushVmid=%u flushVa=%u invalidated=%u drainCycles=%u maxDrain=%u "
              "faultCP=%u faultCUData=%u faultCUFetch=%u faultGraphics=%u "
              "faultMCU=%u adUpdates=%u\n",
              dut->io_stats_requests, dut->io_stats_tlbHits,
              dut->io_stats_tlbMisses, dut->io_stats_walks,
              dut->io_stats_pwcHits, dut->io_stats_walkLines,
              dut->io_stats_faults, dut->io_stats_shootdowns,
              dut->io_stats_flushAll, dut->io_stats_flushAsid,
              dut->io_stats_flushVmid, dut->io_stats_flushVa,
              dut->io_stats_invalidated,
              dut->io_stats_drainCycles, dut->io_stats_maxDrainCycles,
              dut->io_stats_faultCP, dut->io_stats_faultCUData,
              dut->io_stats_faultCUFetch, dut->io_stats_faultGraphics,
              dut->io_stats_faultMCU, dut->io_stats_adUpdates);
  std::printf("LASTFAULT valid=%d code=%u addr=0x%llx write=%d exec=%d "
              "asid=%u vmid=%u engine=%u ctx=%u\n",
              dut->io_stats_lastFaultValid ? 1 : 0, dut->io_stats_lastFaultCode,
              (unsigned long long)dut->io_stats_lastFaultAddr,
              dut->io_stats_lastFaultWrite ? 1 : 0,
              dut->io_stats_lastFaultExec ? 1 : 0,
              dut->io_stats_lastFaultAsid, dut->io_stats_lastFaultVmid,
              dut->io_stats_lastFaultEngine, dut->io_stats_lastFaultContext);
  std::printf("PORT 0 req=%u hit=%u miss=%u walk=%u pwc=%u lines=%u faults=%u\n",
              dut->io_portStats_0_requests, dut->io_portStats_0_tlbHits,
              dut->io_portStats_0_tlbMisses, dut->io_portStats_0_walks,
              dut->io_portStats_0_pwcHits, dut->io_portStats_0_walkLines,
              dut->io_portStats_0_faults);
  std::printf("PORT 1 req=%u hit=%u miss=%u walk=%u pwc=%u lines=%u faults=%u\n",
              dut->io_portStats_1_requests, dut->io_portStats_1_tlbHits,
              dut->io_portStats_1_tlbMisses, dut->io_portStats_1_walks,
              dut->io_portStats_1_pwcHits, dut->io_portStats_1_walkLines,
              dut->io_portStats_1_faults);
  std::printf("PORT 2 req=%u hit=%u miss=%u walk=%u pwc=%u lines=%u faults=%u\n",
              dut->io_portStats_2_requests, dut->io_portStats_2_tlbHits,
              dut->io_portStats_2_tlbMisses, dut->io_portStats_2_walks,
              dut->io_portStats_2_pwcHits, dut->io_portStats_2_walkLines,
              dut->io_portStats_2_faults);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s scenario\n", argv[0]);
    return 2;
  }
  std::ifstream f(argv[1]);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
  dut = new VSharedMmu;
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    lineno++;
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream ss(line);
    std::string cmd;
    if (!(ss >> cmd)) continue;
    if (cmd == "image") {
      std::string path;
      ss >> path;
      std::ifstream img(path, std::ios::binary);
      if (!img) { std::fprintf(stderr, "cannot open image %s\n", path.c_str()); return 2; }
      img.read((char *)mem.data(), MEM_BYTES);
      resetDut();
    } else if (cmd == "req") {
      int p; if (!(ss >> p)) return 2;
      portFromTokens(ports[p], ss);
      ports[p].respReady = true;
      uint64_t target = resp_count + 1;
      waitUntil([&](){ return resp_count >= target; }, "req response");
    } else if (cmd == "start") {
      int p; if (!(ss >> p)) return 2;
      portFromTokens(ports[p], ss);
      ports[p].respReady = false;
      waitUntil([&](){ return ports[p].accepted; }, "start acceptance");
    } else if (cmd == "issue") {
      int p; if (!(ss >> p)) return 2;
      portFromTokens(ports[p], ss);
      ports[p].respReady = false;
      tick();
    } else if (cmd == "consume" || cmd == "waitresp") {
      int p; if (!(ss >> p)) return 2;
      ports[p].respReady = true;
      bool got = false;
      waitUntil([&](){ return !ports[p].pending; }, "consume response");
      (void)got;
    } else if (cmd == "waitaccept") {
      int p; if (!(ss >> p)) return 2;
      waitUntil([&](){ return ports[p].accepted; }, "waitaccept");
    } else if (cmd == "flush-all") {
      pulseFlushAll = 1; tick();
    } else if (cmd == "flush-asid") {
      int a; if (!(ss >> a)) return 2;
      pulseFlushAsid = 1; pulseFlushAsidVal = a; tick();
    } else if (cmd == "flush-vmid") {
      int v; if (!(ss >> v)) return 2;
      pulseFlushVmid = 1; pulseFlushVmidVal = v; tick();
    } else if (cmd == "flush-va") {
      int a, v, p; uint64_t va;
      if (!(ss >> std::hex >> va >> std::dec >> p >> a >> v)) return 2;
      pulseFlushVa = 1; pulseFlushVaVal = va; pulseFlushVaPages = p;
      pulseFlushVaAsid = a; pulseFlushVaVmid = v; tick();
    } else if (cmd == "waitflush") {
      uint64_t target = flush_done_count + 1;
      waitUntil([&](){ return flush_done_count >= target; }, "flush application");
    } else if (cmd == "waitbusy") {
      waitUntil([&](){ return !dut->io_flushBusy; }, "shootdown drain");
      tick();
    } else if (cmd == "tick") {
      int n = 1; ss >> n;
      for (int i = 0; i < n; i++) tick();
    } else if (cmd == "stats") {
      tick();
      printStats();
    } else if (cmd == "hwad") {
      int a = 0, at = 0;
      if (!(ss >> a)) return 2;
      if (!(ss >> at)) at = 0;
      hw_ad = a ? 1 : 0;
      hw_ad_atomic = at ? 1 : 0;
    } else if (cmd == "mem64") {
      uint64_t a = 0;
      if (!(ss >> std::hex >> a)) return 2;
      uint64_t lo = (uint64_t)get_word(a) | ((uint64_t)get_word(a + 4) << 32);
      std::printf("MEM64 addr=0x%llx value=0x%llx\n",
                  (unsigned long long)a, (unsigned long long)lo);
    } else {
      std::fprintf(stderr, "unknown command '%s' line %d\n", cmd.c_str(), lineno);
      return 2;
    }
  }
  delete dut;
  return 0;
}
