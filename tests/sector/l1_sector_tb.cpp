// G3.5d L1D sector-fill MSHR directed bench.
//
// Built against L1Gen with AURORA_SECTOR_FILL=1 (32 KiB, 2-way, 64 B lines,
// two 32 B sectors, four MSHRs). The external line ABI stays one 64-byte
// transaction; the bench drives the response sector mask as a bounded partial
// responder (the requested sector mask is echoed) and checks:
//   * one-sector fills install/return only that sector; the other sector
//     misses later and upgrades the same way;
//   * same-sector merge, and same-line/different-sector coalescing before the
//     fill is issued (single external fetch with the union mask);
//   * hit-under-miss on a valid sector while the other sector is missing;
//   * late different-sector merge: bounded follow-up fill/replay;
//   * partial write/atomic invalidation preserves the untouched sector;
//   * write poisoning suppresses only the touched sector of an in-flight fill;
//   * flush poisoning and line ABI read/write + counters.

#include "VL1D.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <vector>

static VL1D *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

static constexpr uint64_t MEM_BYTES = 1ull << 20;
static std::map<uint64_t, std::array<uint32_t, 16>> mem;
static std::array<uint32_t, 16> lineOf(uint64_t addr) {
  auto it = mem.find(addr & ~63ull);
  if (it == mem.end()) return std::array<uint32_t, 16>{};
  return it->second;
}
static uint32_t wordOf(uint64_t addr) {
  return lineOf(addr)[(addr & 63) / 4];
}
static void putWord(uint64_t addr, uint32_t v) {
  mem[addr & ~63ull][(addr & 63) / 4] = v;
}
static void initLine(uint64_t addr, uint32_t seed) {
  auto &l = mem[addr & ~63ull];
  for (int i = 0; i < 16; i++) l[i] = seed + (uint32_t)i;
}

struct Req {
  uint32_t id;
  uint64_t addr;
  bool write;
  bool atomic;
  bool line;
  uint32_t data;
  uint32_t strb;
  std::array<uint32_t, 16> lineData{};
  uint64_t lineStrb = 0;
  uint32_t op = 0;
  uint32_t operand = 0;
};
struct Resp {
  bool got = false;
  uint32_t data = 0;
  bool line = false;
  std::array<uint32_t, 16> lineData{};
};
static std::deque<Req> inQ;
static std::deque<uint32_t> sentOrder;
static std::map<uint32_t, Resp> resp;
static uint32_t nextId = 1;

static uint32_t sendRead(uint64_t addr) {
  Req r{}; r.id = nextId++; r.addr = addr; inQ.push_back(r); return r.id;
}
static uint32_t sendLineRead(uint64_t addr) {
  Req r{}; r.id = nextId++; r.addr = addr; r.line = true; inQ.push_back(r);
  return r.id;
}
static uint32_t sendWrite(uint64_t addr, uint32_t data, uint32_t strb = 0xf) {
  Req r{}; r.id = nextId++; r.addr = addr; r.write = true; r.data = data;
  r.strb = strb; inQ.push_back(r); return r.id;
}
static uint32_t sendLineWrite(uint64_t addr,
                              const std::array<uint32_t, 16> &data,
                              uint64_t strb = ~0ull) {
  Req r{}; r.id = nextId++; r.addr = addr; r.write = true; r.line = true;
  r.lineData = data; r.lineStrb = strb; inQ.push_back(r); return r.id;
}
static uint32_t sendAtomic(uint64_t addr, uint32_t op, uint32_t operand) {
  Req r{}; r.id = nextId++; r.addr = addr; r.atomic = true; r.op = op;
  r.operand = operand; inQ.push_back(r); return r.id;
}

static int memLatency = 4;
static bool memOutstanding = false;
static bool memRespValid = false;
static int memTimer = 0;
static std::array<uint32_t, 16> memRespWords{};
static uint32_t memRespMask = 3;
static uint32_t memReads = 0, memWrites = 0, memAtomics = 0;
static uint32_t lastReadMask = 0, lastReadAddr = 0;
static std::vector<std::pair<uint64_t, uint32_t>> readLog;

static void onMemRequest() {
  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write;
  const bool atomic = dut->io_mem_req_bits_atomic;
  const uint64_t strb = dut->io_mem_req_bits_strb;
  const uint32_t smask = dut->io_mem_req_bits_sectorMask;
  memRespWords = std::array<uint32_t, 16>{};
  memRespMask = 3;
  if (atomic) {
    memAtomics++;
    const uint32_t oldv = wordOf(addr);
    const uint32_t operand = dut->io_mem_req_bits_atomicData;
    uint32_t newv = oldv;
    switch (dut->io_mem_req_bits_atomicOp) {
      case 0: newv = oldv + operand; break;
      case 3: newv = oldv & operand; break;
      case 4: newv = oldv | operand; break;
      case 5: newv = oldv ^ operand; break;
      case 6: newv = operand; break;
      default: break;
    }
    putWord(addr, newv);
    memRespWords[0] = oldv;
  } else if (write) {
    memWrites++;
    for (int i = 0; i < 64; i++) {
      if (!((strb >> i) & 1ull)) continue;
      const uint64_t a = addr + i;
      uint32_t &w = mem[a & ~63ull][(a & 63) / 4];
      const uint32_t lane = i / 4;
      const uint32_t src = dut->io_mem_req_bits_data[lane];
      const uint32_t sh = 8 * (a & 3);
      w = (w & ~(0xffu << sh)) | (((src >> sh) & 0xffu) << sh);
    }
  } else {
    memReads++;
    lastReadMask = smask;
    lastReadAddr = addr;
    readLog.push_back({addr, smask});
    memRespWords = lineOf(addr);
    memRespMask = smask;  // bounded partial responder: authorize requested sectors
  }
  memOutstanding = true;
  memTimer = memLatency;
  memRespValid = false;
}

static bool flushPulse = false;
static void driveInputs() {
  dut->io_perfClear = 0;
  dut->io_flush = flushPulse ? 1 : 0;
  dut->io_req_valid = inQ.empty() ? 0 : 1;
  if (!inQ.empty()) {
    const Req &r = inQ.front();
    dut->io_req_bits_write = r.write ? 1 : 0;
    dut->io_req_bits_addr = r.addr;
    dut->io_req_bits_data = r.data;
    dut->io_req_bits_strb = r.strb;
    dut->io_req_bits_line = r.line ? 1 : 0;
    for (int i = 0; i < 16; i++) dut->io_req_bits_lineData[i] = r.lineData[i];
    dut->io_req_bits_lineStrb = r.lineStrb;
    dut->io_req_bits_atomic = r.atomic ? 1 : 0;
    dut->io_req_bits_atomicOp = r.op;
    dut->io_req_bits_atomicData = r.operand;
    dut->io_req_bits_atomicCmp = 0;
    dut->io_req_bits_atomicSigned = 0;
  }
  dut->io_resp_ready = 1;
  dut->io_mem_req_ready = memOutstanding ? 0 : 1;
  dut->io_mem_resp_valid = memRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++)
    dut->io_mem_resp_bits_data[i] = memRespWords[i];
  dut->io_mem_resp_bits_id = 0;
  dut->io_mem_resp_bits_sectorMask = memRespMask;
}

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  dut->eval();
  const bool inFire = dut->io_req_valid && dut->io_req_ready;
  const bool inRespFire = dut->io_resp_valid && dut->io_resp_ready;
  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  if (inFire) {
    const Req r = inQ.front();
    inQ.pop_front();
    sentOrder.push_back(r.id);
  }
  if (inRespFire) {
    if (sentOrder.empty()) check(false, "response without matching request");
    else {
      const uint32_t id = sentOrder.front();
      sentOrder.pop_front();
      Resp r;
      r.got = true;
      r.data = dut->io_resp_bits_data;
      r.line = dut->io_resp_bits_line ? 1 : 0;
      for (int i = 0; i < 16; i++) r.lineData[i] = dut->io_resp_bits_lineData[i];
      resp[id] = r;
    }
  }
  if (memFire) onMemRequest();
  if (memRespFire) {
    memOutstanding = false;
    memRespValid = false;
  }
  dut->clock = 1;
  dut->eval();
  cycles++;
  if (memOutstanding && !memRespValid) {
    if (memTimer > 0) memTimer--;
    else memRespValid = true;
  }
  flushPulse = false;
}

static bool waitFor(const std::vector<uint32_t> &ids, int maxCycles = 20000) {
  const uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    bool all = inQ.empty();
    for (uint32_t id : ids) if (!resp.count(id)) all = false;
    if (all) return true;
    step();
  }
  return false;
}
static void idle(int n) { for (int i = 0; i < n; i++) step(); }
static void doFlush() {
  flushPulse = true;
  step();
  flushPulse = false;
  for (int i = 0; i < 20; i++) step();
}
static void resetDut() {
  for (int i = 0; i < 6; i++) {
    dut->clock = 0; dut->eval(); dut->reset = 1; driveInputs(); dut->eval();
    dut->clock = 1; dut->eval(); cycles++;
  }
  dut->reset = 0; dut->eval();
  for (int i = 0; i < 4; i++) step();
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VL1D;
  resetDut();
  std::printf("l1-sector: sectors=%u\n", dut->io_stats_lineBytes / 32);

  // ---- one sector fills/installs; the other sector misses later ----------
  {
    const uint64_t A = 0x400;
    initLine(A, 0x1000);
    const uint32_t r0 = sendRead(A + 12);
    check(waitFor({r0}), "partial: sector-0 read completes");
    check(resp[r0].data == 0x1003u, "partial: sector-0 word correct");
    check(memReads == 1 && lastReadMask == 1,
          "partial: one external fill requested sector 0 only");
    check(dut->io_stats_sectorFillReqs == 1 &&
          dut->io_stats_sectorFillRequested == 1 &&
          dut->io_stats_sectorInstalls == 1 &&
          dut->io_stats_sectorPartialFills == 1,
          "partial: L1D fill/install counters show one sector");
    const uint32_t r0b = sendRead(A + 4);
    check(waitFor({r0b}), "partial: same-sector hit completes");
    check(resp[r0b].data == 0x1001u && memReads == 1,
          "partial: same sector hits without another fill");
    const uint32_t r1 = sendRead(A + 36);
    check(waitFor({r1}), "partial: other-sector read completes");
    check(resp[r1].data == 0x1009u && memReads == 2 && lastReadMask == 2,
          "partial: other sector misses and requests sector 1 only");
    check(dut->io_stats_sectorInstalls == 2 &&
          dut->io_stats_evictions == 0,
          "partial: upgrade installs sector 1 in the same way, no eviction");
    const uint32_t r1b = sendRead(A + 32);
    const uint32_t r0c = sendRead(A + 0);
    check(waitFor({r1b, r0c}), "partial: both sectors now hit");
    check(resp[r1b].data == 0x1008u && resp[r0c].data == 0x1000u &&
          memReads == 2, "partial: full line served from the two sector fills");
  }

  // ---- same-sector merge --------------------------------------------------
  {
    doFlush();
    const uint64_t B = 0x1400;
    initLine(B, 0x2000);
    const uint32_t before = memReads;
    memLatency = 30;
    const uint32_t a = sendRead(B + 4);
    const uint32_t b = sendRead(B + 8);
    check(waitFor({a, b}), "same-sector merge completes");
    check(memReads == before + 1 && lastReadMask == 1,
          "same-sector merge issues one sector-0 fill");
    check(resp[a].data == 0x2001u && resp[b].data == 0x2002u,
          "same-sector merge returns both words");
    memLatency = 4;
  }

  // ---- different-sector coalescing before issue (behind another fill) -----
  {
    doFlush();
    const uint64_t L = 0x2000, C = 0x2040;
    initLine(L, 0x3000);
    initLine(C, 0x4000);
    memLatency = 25;
    const size_t log0 = readLog.size();
    const uint32_t lr = sendRead(L + 0);
    const uint32_t c0 = sendRead(C + 0);
    const uint32_t c1 = sendRead(C + 32);
    check(waitFor({lr, c0, c1}), "coalesce: queued sector requests complete");
    int cReads = 0;
    uint32_t cMask = 0;
    for (size_t i = log0; i < readLog.size(); i++)
      if (readLog[i].first == (C & ~63ull)) { cReads++; cMask = readLog[i].second; }
    check(cReads == 1 && cMask == 3,
          "coalesce: different sectors coalesce to one fill with union mask");
    check(resp[c0].data == 0x4000u && resp[c1].data == 0x4008u,
          "coalesce: both sector words are correct");
    check(dut->io_stats_sectorPartialFills >= 1,
          "coalesce: partial fills counted");
    memLatency = 4;
  }

  // ---- hit-under-miss on a valid sector while the other sector is missing -
  {
    doFlush();
    const uint64_t H = 0x3000;
    initLine(H, 0x5000);
    const uint32_t h0 = sendRead(H + 0);
    check(waitFor({h0}), "hum: sector 0 cached");
    memLatency = 30;
    const uint32_t h1 = sendRead(H + 32); // sector 1 misses
    idle(2);
    const uint32_t hum0 = dut->io_stats_hitUnderMiss;
    const uint32_t hh = sendRead(H + 4);  // sector 0 hits under the miss
    check(waitFor({h1, hh}), "hum: hit-under-miss completes");
    check(dut->io_stats_hitUnderMiss > hum0 &&
          dut->io_stats_mshrAllocs >= 2,
          "hum: valid sector serviced while other sector fill outstanding");
    check(resp[hh].data == 0x5001u && resp[h1].data == 0x5008u,
          "hum: both sectors return correct data");
    memLatency = 4;
  }

  // ---- late different-sector merge replays the missing sector -------------
  {
    doFlush();
    const uint64_t R = 0x3400;
    initLine(R, 0x6000);
    memLatency = 30;
    const uint32_t before = memReads;
    const uint32_t r0 = sendRead(R + 0);   // sent with mask 1
    idle(4);                               // ensure the fill is in flight
    const uint32_t r1 = sendRead(R + 32);  // merges after issue, needs sector 1
    check(waitFor({r0, r1}, 20000), "replay: late sector merge completes");
    check(memReads >= before + 1 && memReads <= before + 2,
          "replay: bounded one or two external fills");
    check(resp[r0].data == 0x6000u && resp[r1].data == 0x6008u,
          "replay: both late-merged sector words correct");
    check(dut->io_stats_sectorReplays >= 1,
          "replay: follow-up fill counted");
    memLatency = 4;
  }

  // ---- partial write/atomic invalidation preserves the untouched sector --
  {
    doFlush();
    const uint64_t W = 0x3800;
    initLine(W, 0x7000);
    const uint32_t lr = sendLineRead(W);
    check(waitFor({lr}), "partial-write: line cached");
    const uint32_t reads0 = memReads;
    const uint32_t w = sendWrite(W, 0xdeadbeefu);
    check(waitFor({w}), "partial-write: sector-0 write completes");
    check(wordOf(W) == 0xdeadbeefu, "partial-write: store reached memory");
    const uint32_t wmiss0 = dut->io_stats_readMisses;
    const uint32_t s1 = sendRead(W + 36); // sector 1 untouched -> still valid
    check(waitFor({s1}), "partial-write: untouched sector read completes");
    check(resp[s1].data == 0x7009u && memReads == reads0 &&
          dut->io_stats_readMisses == wmiss0,
          "partial-write: untouched sector stayed valid (no refill)");
    const uint32_t s0 = sendRead(W); // sector 0 invalidated -> refill
    check(waitFor({s0}), "partial-write: written sector refills");
    check(resp[s0].data == 0xdeadbeefu && memReads == reads0 + 1,
          "partial-write: stale sector-0 data was invalidated");

    const uint64_t AT = 0x3840;
    initLine(AT, 0x7100);
    const uint32_t alr = sendLineRead(AT);
    check(waitFor({alr}), "partial-atomic: line cached");
    const uint32_t reads1 = memReads;
    const uint32_t aa = sendAtomic(AT, 0 /*ADD*/, 5);
    check(waitFor({aa}), "partial-atomic: atomic completes");
    const uint32_t as1 = sendRead(AT + 36);
    check(waitFor({as1}), "partial-atomic: untouched sector hit");
    check(resp[as1].data == 0x7109u && memReads == reads1 &&
          resp[aa].data == 0x7100u && wordOf(AT) == 0x7105u,
          "partial-atomic: untouched sector preserved, touched refetched");
  }

  // ---- write poisons only the touched sector of an in-flight fill --------
  {
    doFlush();
    const uint64_t P = 0x3c00;
    initLine(P, 0x8000);
    memLatency = 30;
    const uint32_t p0 = sendRead(P + 0);
    const uint32_t p1 = sendRead(P + 32); // merge both sectors into fill mask 3
    idle(2);
    const uint32_t pw = sendWrite(P + 0, 0x12345678u);
    check(waitFor({p0, p1, pw}), "poison: requests complete");
    // response fills mask 3 but sector 0 was poisoned by the write
    const uint32_t readsBefore = memReads;
    memLatency = 4;
    const uint32_t ps1 = sendRead(P + 36);
    check(waitFor({ps1}), "poison: untouched filled sector completes");
    check(resp[ps1].data == 0x8009u && memReads == readsBefore,
          "poison: untouched sector installed from the fill");
    const uint32_t ps0 = sendRead(P);
    check(waitFor({ps0}), "poison: touched sector refills after write");
    check(resp[ps0].data == 0x12345678u && memReads == readsBefore + 1,
          "poison: touched sector did not install stale fill data");
  }

  // ---- flush poisoning and line ABI --------------------------------------
  {
    doFlush();
    const uint64_t F = 0x4000;
    initLine(F, 0x9000);
    memLatency = 30;
    const uint32_t fr = sendRead(F + 0);
    idle(2);
    doFlush();
    check(waitFor({fr}), "flush: in-flight fill replies (poisoned)");
    const uint32_t readsBefore = memReads;
    memLatency = 4;
    const uint32_t fr2 = sendRead(F + 0);
    check(waitFor({fr2}), "flush: post-flush read completes");
    check(memReads == readsBefore + 1 && resp[fr2].data == 0x9000u,
          "flush: pre-flush fill was not installed");
    doFlush();
    std::array<uint32_t, 16> fresh{};
    for (int i = 0; i < 16; i++) fresh[i] = 0xa000u + (uint32_t)i;
    const uint32_t lw = sendLineWrite(F, fresh);
    check(waitFor({lw}), "line: strobed line write completes");
    const uint32_t lr = sendLineRead(F);
    check(waitFor({lr}), "line: line read completes");
    bool ok = resp[lr].line;
    for (int i = 0; i < 16; i++)
      if (resp[lr].lineData[i] != fresh[i]) ok = false;
    check(ok, "line: full 512-bit ABI preserves both sectors");
  }

  std::printf("l1-sector summary: cycles=%llu mem_reads=%u mshr_alloc=%u "
              "fill_reqs=%u fill_sec=%u installs=%u replays=%u partial=%u\n",
              (unsigned long long)cycles, memReads,
              dut->io_stats_mshrAllocs, dut->io_stats_sectorFillReqs,
              dut->io_stats_sectorFillRequested, dut->io_stats_sectorInstalls,
              dut->io_stats_sectorReplays, dut->io_stats_sectorPartialFills);
  if (failures) {
    std::printf("FAIL l1 sector-fill testbench: %d check(s) failed\n", failures);
    delete dut;
    return 1;
  }
  std::printf("PASS l1 sector-fill testbench\n");
  delete dut;
  return 0;
}
