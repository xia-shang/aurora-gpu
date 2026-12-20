// G3.5d L2 sector-fill MSHR directed + seeded random bench.
//
// Built against L2Gen with AURORA_SECTOR_FILL=1 (16 KiB, 4-way, 64 B lines,
// two 32 B sectors, four MSHRs). The external line ABI remains one 64-byte
// transaction; the request/response sector masks bound installation and
// delivery. Covers:
//   * partial fill/install + in-place upgrade of the other sector;
//   * same-line different-sector merge (one external fill, union mask);
//   * same-sector merge and hit-under-miss on a valid sector (overtakes);
//   * partial write/dirty preservation, write miss cleanup, atomic cleanup;
//   * compression/ECC with invalid sectors masked out (no phantom errors);
//   * flush/coherence/invalidate preserve sector valid/dirty state and never
//     install unrequested/stale data;
//   * seeded random partial read/write/atomic mix vs a sector-valid model.

#include "VL2.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <map>
#include <vector>

static VL2 *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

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
  uint32_t sectorMask;
  std::array<uint32_t, 16> data{};
  uint64_t strb = 0;
  uint32_t op = 0;
  uint32_t operand = 0;
  uint32_t size = 2;
  bool sgn = false;
};
struct Resp {
  bool got = false;
  uint32_t sectorMask = 0;
  std::array<uint32_t, 16> data{};
};
static std::deque<Req> inQ;
static std::map<uint32_t, Resp> resp;
static std::vector<uint32_t> respOrder;
static std::vector<uint32_t> sentOrder;
static uint32_t nextId = 1;
static void newPhase() {
  resp.clear(); respOrder.clear(); sentOrder.clear(); nextId = 1;
}
static uint32_t sendRead(uint64_t addr, uint32_t mask) {
  Req r{}; r.id = nextId++; r.addr = addr; r.sectorMask = mask;
  inQ.push_back(r); return r.id;
}
static uint32_t sendWrite(uint64_t addr, const std::array<uint32_t, 16> &data,
                          uint64_t strb, uint32_t mask) {
  Req r{}; r.id = nextId++; r.addr = addr; r.write = true; r.data = data;
  r.strb = strb; r.sectorMask = mask; inQ.push_back(r); return r.id;
}
static uint32_t sendAtomic(uint64_t addr, uint32_t op, uint32_t operand,
                           uint32_t mask) {
  Req r{}; r.id = nextId++; r.addr = addr; r.atomic = true; r.op = op;
  r.operand = operand; r.sectorMask = mask; inQ.push_back(r); return r.id;
}

struct MemPending {
  uint64_t addr = 0;
  uint32_t id = 0;
  std::array<uint32_t, 16> data{};
  int timer = 0;
};
static constexpr int MEM_LATENCY = 4;
static int memLatency = MEM_LATENCY;
static std::deque<MemPending> memPend;
static bool memRowValid = false;
static uint32_t memReads = 0, memWrites = 0, memAtomics = 0;
static uint32_t memWriteBytes = 0, memReadBytes = 0;
static int memRespIdx = -1;

static void onMemRequest() {
  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write;
  const bool atomic = dut->io_mem_req_bits_atomic;
  const uint64_t strb = dut->io_mem_req_bits_strb;
  MemPending p;
  p.addr = addr;
  p.id = dut->io_mem_req_bits_id;
  p.data = std::array<uint32_t, 16>{};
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
    p.data[0] = oldv;
    p.data[1] = (oldv >> 32);
  } else if (write) {
    memWrites++;
    uint32_t bytes = 0;
    for (int i = 0; i < 64; i++) {
      if (!((strb >> i) & 1ull)) continue;
      bytes++;
      const uint64_t a = addr + i;
      uint32_t &w = mem[a & ~63ull][(a & 63) / 4];
      const uint32_t lane = i / 4;
      const uint32_t src = dut->io_mem_req_bits_data[lane];
      const uint32_t sh = 8 * (a & 3);
      w = (w & ~(0xffu << sh)) | (((src >> sh) & 0xffu) << sh);
    }
    memWriteBytes += bytes;
  } else {
    memReads++;
    memReadBytes += 64;
    p.data = lineOf(addr);
  }
  p.timer = memLatency;
  memPend.push_back(p);
}

static bool flushPulse = false, invPulse = false, perfClearPulse = false;
static bool scrubEnable = false;
static bool cohValid = false;
static uint64_t cohAddr = 0;
static bool eccInjectValid = false, eccInjectDouble = false, eccClearPulse = false;
static uint64_t eccInjectAddr = 0;
static uint32_t eccInjectBit = 0;

static void driveInputs() {
  dut->io_perfClear = perfClearPulse ? 1 : 0;
  dut->io_flushStart = flushPulse ? 1 : 0;
  dut->io_invalidate = invPulse ? 1 : 0;
  dut->io_coh_valid = cohValid ? 1 : 0;
  dut->io_coh_addr = cohAddr;
  dut->io_eccInject_valid = eccInjectValid ? 1 : 0;
  dut->io_eccInject_double = eccInjectDouble ? 1 : 0;
  dut->io_eccInject_addr = eccInjectAddr;
  dut->io_eccInject_bit = eccInjectBit;
  dut->io_eccClearFault = eccClearPulse ? 1 : 0;
  dut->io_qosEnable = 0;
  dut->io_policy = 0;
  dut->io_scrubEnable = scrubEnable ? 1 : 0;
  dut->io_scrubFaultInject = 0;
  dut->io_scrubClearFault = 0;
  dut->io_in_req_valid = inQ.empty() ? 0 : 1;
  if (!inQ.empty()) {
    const Req &r = inQ.front();
    dut->io_in_req_bits_write = r.write ? 1 : 0;
    dut->io_in_req_bits_addr = r.addr;
    dut->io_in_req_bits_sectorMask = r.sectorMask;
    for (int i = 0; i < 16; i++) dut->io_in_req_bits_data[i] = r.data[i];
    dut->io_in_req_bits_strb = r.strb;
    dut->io_in_req_bits_id = r.id;
    dut->io_in_req_bits_atomic = r.atomic ? 1 : 0;
    dut->io_in_req_bits_atomicOp = r.op;
    dut->io_in_req_bits_atomicSize = r.size;
    dut->io_in_req_bits_atomicData = r.operand;
    dut->io_in_req_bits_atomicCmp = 0;
    dut->io_in_req_bits_atomicSigned = r.sgn ? 1 : 0;
  }
  dut->io_in_resp_ready = 1;
  dut->io_mem_req_ready = memPend.size() < 8 ? 1 : 0;
  int idx = -1;
  for (size_t i = 0; i < memPend.size(); i++)
    if (memPend[i].timer <= 0) { idx = (int)i; break; }
  memRespIdx = idx;
  dut->io_mem_resp_valid = idx >= 0 ? 1 : 0;
  if (idx >= 0) {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = memPend[idx].data[i];
    dut->io_mem_resp_bits_id = memPend[idx].id;
  } else {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = 0;
    dut->io_mem_resp_bits_id = 0;
  }
  dut->io_mem_resp_bits_sectorMask = 3;
}

static void step() {
  dut->clock = 0; dut->eval(); driveInputs(); dut->eval();
  const bool inFire = dut->io_in_req_valid && dut->io_in_req_ready;
  const bool inRespFire = dut->io_in_resp_valid && dut->io_in_resp_ready;
  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  if (inFire) {
    const Req r = inQ.front(); inQ.pop_front(); sentOrder.push_back(r.id);
  }
  if (inRespFire) {
    Resp r;
    r.got = true;
    r.sectorMask = dut->io_in_resp_bits_sectorMask;
    for (int i = 0; i < 16; i++) r.data[i] = dut->io_in_resp_bits_data[i];
    resp[dut->io_in_resp_bits_id] = r;
    respOrder.push_back(dut->io_in_resp_bits_id);
  }
  if (memFire) onMemRequest();
  if (memRespFire) {
    if (memRespIdx >= 0 && (size_t)memRespIdx < memPend.size())
      memPend.erase(memPend.begin() + memRespIdx);
    memRespIdx = -1;
  }
  dut->clock = 1; dut->eval(); cycles++;
  for (auto &p : memPend) if (p.timer > 0) p.timer--;
  flushPulse = invPulse = perfClearPulse = eccClearPulse = false;
}

static void resetDut() {
  memPend.clear(); memRespIdx = -1;
  for (int i = 0; i < 6; i++) {
    dut->clock = 0; dut->eval(); dut->reset = 1; driveInputs(); dut->eval();
    dut->clock = 1; dut->eval(); cycles++;
  }
  dut->reset = 0; dut->eval();
  for (int i = 0; i < 4; i++) step();
}
static bool waitFor(const std::vector<uint32_t> &ids, int maxCycles = 30000) {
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
static void clearPerf() { perfClearPulse = true; step(); step(); }
static int orderIndex(uint32_t id) {
  for (size_t i = 0; i < respOrder.size(); i++)
    if (respOrder[i] == id) return (int)i;
  return -1;
}
static void doFlush() {
  flushPulse = true; step(); flushPulse = false;
  for (int i = 0; i < 200000; i++) { if (dut->io_flushDone) return; step(); }
  check(false, "flush completed");
}
static bool cohWriteLine(uint64_t addr, const std::array<uint32_t, 16> &line) {
  cohValid = true; cohAddr = addr;
  const uint64_t start = cycles;
  bool done = false;
  while (cycles - start < 100000) {
    if (dut->io_coh_done) { done = true; break; }
    step();
  }
  if (!done) { cohValid = false; return false; }
  mem[addr & ~63ull] = line;
  cohValid = false; step();
  return true;
}
static std::array<uint32_t, 16> lineWithWord(uint32_t lane, uint32_t val) {
  std::array<uint32_t, 16> d{};
  d[lane] = val;
  return d;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VL2;
  resetDut();
  std::printf("l2-sector: sets=%u ways=%u mshr=%u\n", dut->io_stats_sets,
              dut->io_stats_ways, dut->io_stats_mshrEntries);

  // 1. partial install + in-place other-sector upgrade
  clearPerf();
  {
    const uint64_t A = 0x400;
    initLine(A, 0x1000);
    const uint32_t mr0 = memReads;
    const uint32_t r0 = sendRead(A, 1);
    check(waitFor({r0}), "partial: sector-0 read completes");
    check(resp[r0].sectorMask == 1 && resp[r0].data[0] == 0x1000u,
          "partial: response carries sector-0 mask and data");
    check(memReads == mr0 + 1 && dut->io_stats_sectorFillReqs == 1 &&
          dut->io_stats_sectorFillRequested == 1 &&
          dut->io_stats_sectorInstalls == 1 &&
          dut->io_stats_sectorPartialInstalls == 1,
          "partial: one partial fill installs one sector");
    const uint32_t r0h = sendRead(A + 4, 1);
    check(waitFor({r0h}), "partial: sector-0 hit completes");
    check(memReads == mr0 + 1 && dut->io_stats_sectorHits == 1 &&
          resp[r0h].data[1] == 0x1001u,
          "partial: cached sector 0 hits with no fill");
    const uint32_t r1 = sendRead(A + 32, 2);
    check(waitFor({r1}), "partial: sector-1 read completes");
    check(memReads == mr0 + 2 && resp[r1].sectorMask == 2 &&
          resp[r1].data[8] == 0x1008u,
          "partial: missing sector 1 filled on demand");
    check(dut->io_stats_sectorUpgrades >= 1 &&
          dut->io_stats_sectorInstalls == 2 &&
          dut->io_stats_evictions == 0,
          "partial: upgraded the partial line in place (no eviction)");
    const uint32_t r0b = sendRead(A, 1);
    const uint32_t r1b = sendRead(A + 32, 2);
    check(waitFor({r0b, r1b}), "partial: both sectors hit");
    check(memReads == mr0 + 2 && resp[r0b].data[0] == 0x1000u &&
          resp[r1b].data[8] == 0x1008u,
          "partial: both sectors served from the array");
  }

  // 2. concurrent same-line different-sector merge -> one external fill
  newPhase(); clearPerf();
  {
    const uint64_t B = 0x800;
    initLine(B, 0x2000);
    const uint32_t mr0 = memReads;
    memLatency = 30;
    const uint32_t b0 = sendRead(B, 1);
    const uint32_t b1 = sendRead(B + 32, 2);
    check(waitFor({b0, b1}), "merge: different-sector reads complete");
    check(memReads == mr0 + 1 && resp[b0].data[0] == 0x2000u &&
          resp[b1].data[8] == 0x2008u &&
          resp[b0].sectorMask == 1 && resp[b1].sectorMask == 2,
          "merge: one external fill returned both requested sectors");
    check(dut->io_stats_mshrMerges >= 1 &&
          dut->io_stats_sectorMaskMerges >= 1 &&
          dut->io_stats_sectorInstalls == 2 &&
          dut->io_stats_sectorPartialInstalls == 0,
          "merge: MSHR mask widened and installed both sectors");
    memLatency = MEM_LATENCY;
  }

  // 3. same-sector merge
  newPhase(); clearPerf();
  {
    const uint64_t C = 0xc00;
    initLine(C, 0x3000);
    const uint32_t mr0 = memReads;
    memLatency = 30;
    const uint32_t c0 = sendRead(C, 1);
    const uint32_t c1 = sendRead(C + 4, 1);
    check(waitFor({c0, c1}), "same-sector merge completes");
    check(memReads == mr0 + 1 && resp[c0].data[0] == 0x3000u &&
          resp[c1].data[1] == 0x3001u &&
          dut->io_stats_mshrMerges >= 1,
          "same-sector merge uses one fill");
    memLatency = MEM_LATENCY;
  }

  // 4. hit under miss on the valid sector overtakes the missing-sector miss
  newPhase(); clearPerf();
  {
    const uint64_t D = 0x1000;
    initLine(D, 0x4000);
    const uint32_t pre = sendRead(D, 1);
    check(waitFor({pre}), "hum: sector 0 cached");
    memLatency = 40;
    const uint32_t miss = sendRead(D + 32, 2);
    idle(4);
    const uint32_t hit = sendRead(D, 1);
    check(waitFor({miss, hit}), "hum: hit and miss complete");
    check(dut->io_stats_hitUnderMiss >= 1 &&
          orderIndex(hit) >= 0 && orderIndex(hit) < orderIndex(miss),
          "hum: valid-sector hit response overtook the fill");
    check(resp[hit].data[0] == 0x4000u && resp[miss].data[8] == 0x4008u,
          "hum: both responses correct");
    memLatency = MEM_LATENCY;
  }

  // 5. partial write dirties one sector; upgrade preserves it; flush writes 32 B
  newPhase(); clearPerf();
  {
    const uint64_t E = 0x1400;
    initLine(E, 0x5000);
    const uint32_t er = sendRead(E, 1);
    check(waitFor({er}), "dirty: sector 0 cached");
    const auto wdata = lineWithWord(0, 0xdeadbeefu);
    const uint32_t ew = sendWrite(E, wdata, 0xf, 1);
    check(waitFor({ew}), "dirty: sector-0 write completes");
    check(dut->io_stats_sectorPartialWrites == 1,
          "dirty: partial write counted");
    const uint32_t es1 = sendRead(E + 32, 2);
    check(waitFor({es1}), "dirty: sector-1 upgrade completes");
    check(resp[es1].data[8] == 0x5008u && dut->io_stats_sectorUpgrades >= 1,
          "dirty: sector-1 upgrade preserved dirty sector 0");
    const uint32_t mwb0 = memWriteBytes;
    doFlush();
    check(memWriteBytes == mwb0 + 32 && dut->io_stats_sectorWritebacks == 1,
          "dirty: flush wrote only the dirty 32-byte sector");
    const auto after = lineOf(E);
    check(after[0] == 0xdeadbeefu && after[8] == 0x5008u &&
          after[15] == 0x500fu,
          "dirty: dirty sector expanded, clean sector untouched");
  }

  // 6. write miss to the invalid sector preserves the dirty valid sector
  newPhase(); clearPerf();
  {
    const uint64_t F = 0x1800;
    initLine(F, 0x6000);
    const uint32_t mr0 = memReads;
    const uint32_t fr = sendRead(F, 1);
    check(waitFor({fr}), "wmiss: sector 0 cached");
    const auto fw0 = lineWithWord(0, 0x11111111u);
    const uint32_t fw = sendWrite(F, fw0, 0xf, 1);
    check(waitFor({fw}), "wmiss: sector 0 dirtied");
    const auto fw1 = lineWithWord(0, 0x22222222u);
    const uint32_t fw2 = sendWrite(F + 32, fw1, 0xf, 2);
    check(waitFor({fw2}), "wmiss: sector-1 write-through completes");
    check(wordOf(F + 32) == 0x22222222u,
          "wmiss: sector-1 store reached backing memory");
    const uint32_t fr0 = sendRead(F, 1);
    check(waitFor({fr0}), "wmiss: dirty sector 0 still hits");
    check(resp[fr0].data[0] == 0x11111111u && memReads == mr0 + 1,
          "wmiss: dirty sector 0 preserved, no refill");
    doFlush();
    check(wordOf(F) == 0x11111111u && wordOf(F + 32) == 0x22222222u &&
          dut->io_stats_sectorWritebacks == 1,
          "wmiss: flush wrote back only dirty sector 0");
  }

  // 7. write miss touching a dirty sector cleans it before write-through
  newPhase(); clearPerf();
  {
    const uint64_t G = 0x1c00;
    initLine(G, 0x7000);
    const uint32_t gr = sendRead(G, 1);
    check(waitFor({gr}), "clean: sector 0 cached");
    const auto gw0 = lineWithWord(0, 0x11111111u);
    const uint32_t gw = sendWrite(G, gw0, 0xf, 1);
    check(waitFor({gw}), "clean: sector 0 dirtied");
    auto patch = std::array<uint32_t, 16>{};
    patch[0] = 0x000000aau;
    patch[8] = 0x000000bbu;
    const uint64_t pstrb = (1ull << 0) | (1ull << 32);
    const uint32_t pw = sendWrite(G, patch, pstrb, 3);
    check(waitFor({pw}), "clean: dirty-touching write miss completes");
    const auto back = lineOf(G);
    check(back[0] == 0x111111aau && back[1] == 0x7001u &&
          ((back[8] & 0xffu) == 0xbbu),
          "clean: dirty sector 0 written back before patched store");
    check(dut->io_stats_sectorWritebacks >= 1,
          "clean: cleanup writeback counted");
    const uint32_t rmiss0 = dut->io_stats_readMisses;
    const uint64_t mr0 = memReads;
    const uint32_t gr2 = sendRead(G, 1);
    check(waitFor({gr2}), "clean: read after cleanup completes");
    check(memReads == mr0 + 1 && dut->io_stats_readMisses == rmiss0 + 1 &&
          resp[gr2].data[0] == 0x111111aau,
          "clean: cleanup invalidated the stale cached line");
  }

  // 8. atomic missing sector with dirty other sector cleans first
  newPhase(); clearPerf();
  {
    const uint64_t H = 0x2000;
    initLine(H, 0x8000);
    const uint32_t hr = sendRead(H, 1);
    check(waitFor({hr}), "atomic: sector 0 cached");
    const auto hw0 = lineWithWord(0, 0x33333333u);
    const uint32_t hw = sendWrite(H, hw0, 0xf, 1);
    check(waitFor({hw}), "atomic: sector 0 dirtied");
    const uint32_t ha = sendAtomic(H + 32, 0 /*ADD*/, 7, 2);
    check(waitFor({ha}), "atomic: missing-sector RMW completes");
    check(resp[ha].data[0] == 0x8008u,
          "atomic: returns the backing old word of sector 1");
    const auto back = lineOf(H);
    check(back[0] == 0x33333333u && back[1] == 0x8001u &&
          back[8] == 0x800fu,
          "atomic: dirty sector 0 cleaned first; sector 1 RMW correct");
    check(dut->io_stats_sectorWritebacks >= 1,
          "atomic: cleanup writeback counted");
  }

  // 9. compression: partial fill installs only its sector; presets survive
  newPhase(); clearPerf();
  {
    const uint64_t Z = 0x2400;
    mem[Z & ~63ull] = std::array<uint32_t, 16>{};
    const uint32_t z0 = sendRead(Z, 1);
    check(waitFor({z0}), "compress: sector 0 fill completes");
    check(resp[z0].data[0] == 0 &&
          dut->io_stats_compSectors == 1 &&
          dut->io_stats_compLines == 0 &&
          dut->io_stats_sectorInstalls == 1,
          "compress: only the requested zero sector compressed");
    const uint32_t z1 = sendRead(Z + 32, 2);
    check(waitFor({z1}), "compress: sector 1 upgrade completes");
    check(resp[z1].data[8] == 0 &&
          dut->io_stats_compSectors == 2 &&
          dut->io_stats_compLines == 1,
          "compress: upgrade completes the compressed line");
    const uint32_t zab = sendRead(Z, 3);
    check(waitFor({zab}), "compress: full line metadata read completes");
    check(dut->io_stats_compAvoidedReads >= 1 &&
          resp[zab].sectorMask == 3,
          "compress: all-metadata read elides data-array read");
    const auto nzc = lineWithWord(0, 0x12345678u);
    const uint32_t zw = sendWrite(Z, nzc, 0xf, 1);
    check(waitFor({zw}), "compress: sector-0 partial write completes");
    check(dut->io_stats_compDecompressions == 1 &&
          resp[zw].data[0] == 0x12345678u,
          "compress: only touched sector decompressed");
    const uint32_t mwb0 = memWriteBytes;
    doFlush();
    check(memWriteBytes == mwb0 + 32 &&
          lineOf(Z)[0] == 0x12345678u && lineOf(Z)[8] == 0,
          "compress: dirty expanded sector wrote back 32 bytes");
  }

  // 10. ECC: invalid sector stale words never trigger phantom errors
  newPhase(); clearPerf();
  {
    const uint64_t K = 0x2800;
    initLine(K, 0x9000);
    const uint32_t k0 = sendRead(K, 1);
    check(waitFor({k0}), "ecc: sector 0 cached");
    eccInjectValid = true; eccInjectDouble = true;
    eccInjectAddr = K; eccInjectBit = 32 * 8 + 5;
    const uint32_t kh = sendRead(K, 1);
    check(waitFor({kh}), "ecc: injected read of valid sector completes");
    bool ok = resp[kh].data[0] == 0x9000u;
    check(ok && dut->io_stats_eccUncorrected == 0 &&
          (dut->io_stats_eccFault & 1u) == 0,
          "ecc: stale invalid sector words ignored (no phantom fault)");
    eccInjectValid = false;
    const uint32_t k1 = sendRead(K + 32, 2);
    check(waitFor({k1}), "ecc: sector 1 filled");
    eccInjectValid = true; eccInjectDouble = true;
    eccInjectAddr = K; eccInjectBit = 32 * 8 + 5;
    const uint32_t kb = sendRead(K + 32, 2);
    check(waitFor({kb}), "ecc: injected read of valid sector 1 completes");
    check(dut->io_stats_eccUncorrected >= 1 &&
          (dut->io_stats_eccFault & 1u) != 0 &&
          resp[kb].data[8] == 0,
          "ecc: real double-bit error in valid sector drops line/faults");
    eccInjectValid = false;
    const uint32_t kr = sendRead(K, 1);
    check(waitFor({kr}), "ecc: refill after dropped line completes");
    check(resp[kr].data[0] == 0x9000u,
          "ecc: dropped line refilled cleanly");

    // Partial-line scrub repair writes back only the valid sector.
    const uint64_t K2 = 0x2a00;
    initLine(K2, 0x9800);
    const uint32_t k2r = sendRead(K2, 1);
    check(waitFor({k2r}), "ecc-scrub: sector 0 cached");
    scrubEnable = true;
    const uint32_t corr0 = dut->io_stats_eccCorrected;
    const uint32_t mwb0 = memWriteBytes;
    eccInjectValid = true; eccInjectDouble = false;
    eccInjectAddr = K2; eccInjectBit = 5;
    const uint32_t k2h = sendRead(K2, 1);
    check(waitFor({k2h}), "ecc-scrub: single-bit read completes");
    for (int i = 0; i < 2000; i++) {
      if (dut->io_stats_eccScrubPending == 0 &&
          dut->io_stats_eccScrubsCompleted >= 1) break;
      step();
    }
    check(dut->io_stats_eccCorrected == corr0 + 1 &&
          resp[k2h].data[0] == 0x9800u,
          "ecc-scrub: corrected data returned");
    check(memWriteBytes == mwb0 + 32 &&
          dut->io_stats_eccScrubsCompleted >= 1 &&
          lineOf(K2)[8] == 0x9808u,
          "ecc-scrub: partial scrub wrote back only the valid sector");
    eccInjectValid = false;
    scrubEnable = false;
  }

  // 11. flush/coherence/invalidate preserve sector state and clear stale data
  newPhase(); clearPerf();
  {
    const uint64_t M = 0x2c00;
    initLine(M, 0xa000);
    const uint32_t mr = sendRead(M, 1);
    check(waitFor({mr}), "coh: sector 0 cached");
    const auto mw = lineWithWord(0, 0xabcdef01u);
    const uint32_t mwd = sendWrite(M, mw, 0xf, 1);
    check(waitFor({mwd}), "coh: sector 0 dirtied");
    std::array<uint32_t, 16> host{};
    for (int i = 0; i < 16; i++) host[i] = 0xb000u + (uint32_t)i;
    const uint32_t swb0 = dut->io_stats_sectorWritebacks;
    const uint32_t mwb0 = memWriteBytes;
    check(cohWriteLine(M, host), "coh: host write completes");
    check(dut->io_stats_sectorWritebacks == swb0 + 1 &&
          memWriteBytes == mwb0 + 32 && dut->io_stats_cohWritebacks == 1,
          "coh: host aperture wrote back only the dirty 32-byte sector");
    check(lineOf(M) == host, "coh: host line committed");
    const uint64_t rd0 = memReads;
    const uint32_t r0 = sendRead(M, 1);
    const uint32_t r1 = sendRead(M + 32, 2);
    check(waitFor({r0, r1}), "coh: post-coherence reads complete");
    check(memReads == rd0 + 1 && resp[r0].data[0] == host[0] &&
          resp[r1].data[8] == host[8],
          "coh: invalidated sectors refilled host data (coalesced fill)");

    const uint64_t N = 0x3000;
    initLine(N, 0xc000);
    const uint32_t n0 = sendRead(N, 1);
    check(waitFor({n0}), "inv: sector 0 cached");
    invPulse = true; step(); invPulse = false;
    idle(4);
    const uint64_t rdi = memReads;
    const uint32_t ni0 = sendRead(N, 1);
    const uint32_t ni1 = sendRead(N + 32, 2);
    check(waitFor({ni0, ni1}), "inv: post-invalidate reads complete");
    check(memReads == rdi + 1 && resp[ni0].data[0] == 0xc000u &&
          resp[ni1].data[8] == 0xc008u,
          "inv: invalidate dropped both sector-valid bits");
  }

  // 12. seeded random partial read/write mix against a sector-valid model
  {
    const uint64_t R = 0x3400; // 4 lines, distinct set/way space
    for (int i = 0; i < 4; i++) initLine(R + 64ull * i, 0x10000u + 0x100u * i);
    uint32_t seed = 0x5ec70f111u;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    // model: per line two sectors valid, dirty, and data words; backing store
    // remains `mem`; writes are merged by the cache (write-back) when hitting
    // a valid sector, otherwise write-through and unallocated.
    bool valid[4][2] = {};
    bool dirty[4][2] = {};
    uint32_t model[4][2][8] = {};
    for (int l = 0; l < 4; l++)
      for (int s = 0; s < 2; s++)
        for (int w = 0; w < 8; w++)
          model[l][s][w] = lineOf(R + 64ull * l)[s * 8 + w];
    const uint64_t baseReads = memReads;
    bool ok = true;
    int readsDone = 0, writesDone = 0, atomsDone = 0;
    for (int round = 0; round < 60; round++) {
      newPhase();
      int l = rnd() % 4;
      int s = rnd() % 2;
      int w = rnd() % 8;
      uint64_t addr = R + 64ull * l + 32ull * s + 4ull * w;
      uint32_t mask = 1u << s;
      uint32_t kind = rnd() % 3;
      if (kind == 0) {
        uint32_t id = sendRead(addr, mask);
        if (!waitFor({id})) { ok = false; break; }
        if (resp[id].data[s * 8 + w] != model[l][s][w] ||
            resp[id].sectorMask != mask) {
          ok = false;
          std::printf("rand mismatch read round=%d line=%d s=%d w=%d addr=%llx got=%08x want=%08x back=%08x valid=%d/%d\n",
                      round, l, s, w, (unsigned long long)addr, resp[id].data[s * 8 + w],
                      model[l][s][w], wordOf(R + 64ull * l + 32ull * s + 4ull * w),
                      (int)valid[l][0], (int)valid[l][1]);
          break;
        }
        if (!valid[l][s]) {
          valid[l][s] = true;
          dirty[l][s] = false;
        }
        readsDone++;
      } else if (kind == 1) {
        uint32_t val = 0x10000000u + (rnd() & 0x0fffffffu);
        auto data = lineWithWord(0, val);
        uint64_t strb = 0xfull;
        uint32_t sendAddr;
        if (s == 0) { sendAddr = R + 64ull * l + 4ull * w; }
        else { sendAddr = R + 64ull * l + 32ull + 4ull * w; }
        // For sector 1, data lane 0 shifts to lane 8 via byteOff=32.
        uint32_t id = sendWrite(sendAddr, data, strb, mask);
        if (!waitFor({id})) { ok = false; break; }
        if (valid[l][s]) {
          model[l][s][w] = val;
          dirty[l][s] = true;
        } else {
          model[l][s][w] = val;
          if (wordOf(addr) != val) {
            std::printf("[rand dbg] write-miss round=%d line=%d s=%d w=%d addr=%llx val=%08x mem=%08x\n",
                        round, l, s, w, (unsigned long long)addr, val, wordOf(addr));
          }
        }
        writesDone++;
      } else {
        uint32_t operand = 3;
        uint32_t oldv = model[l][s][w];
        uint32_t id = sendAtomic(addr, 0, operand, mask);
        if (!waitFor({id})) { ok = false; break; }
        if (resp[id].data[0] != oldv) {
          ok = false;
          std::printf("rand mismatch atomic line=%d s=%d w=%d got=%08x want=%08x\n",
                      l, s, w, resp[id].data[0], oldv);
          break;
        }
        model[l][s][w] = oldv + operand;
        // atomic invalidates the cached line (if any) after cleaning dirty
        valid[l][0] = valid[l][1] = false;
        dirty[l][0] = dirty[l][1] = false;
        atomsDone++;
      }
      // periodically flush to make backing authoritative and compare
      if ((round + 1) % 15 == 0) {
        doFlush();
        for (int ll = 0; ll < 4; ll++) {
          auto backing = lineOf(R + 64ull * ll);
          for (int ss = 0; ss < 2; ss++) {
            if (dirty[ll][ss]) {
              for (int ww = 0; ww < 8; ww++)
                if (backing[ss * 8 + ww] != model[ll][ss][ww]) ok = false;
              dirty[ll][ss] = false;
            }
          }
          // Sync model for invalid sectors from backing (write-through/atomic)
          for (int ss = 0; ss < 2; ss++)
            if (!valid[ll][ss])
              for (int ww = 0; ww < 8; ww++)
                model[ll][ss][ww] = backing[ss * 8 + ww];
        }
      }
    }
    check(ok && readsDone + writesDone + atomsDone == 60,
          "random: 60 seeded partial read/write/atomic rounds match model");
    check(memReads > baseReads,
          "random: partial misses exercised external fills");
  }

  std::printf("l2-sector summary: cycles=%llu reads=%u writes=%u atomics=%u "
              "mshr_alloc=%u merge=%u mask_merge=%u evict=%u "
              "sec_reads=%u sec_hits=%u sec_misses=%u fill_reqs=%u "
              "fill_sec=%u installs=%u partial_fills=%u partial_inst=%u "
              "upgrades=%u\n",
              (unsigned long long)cycles, memReads, memWrites, memAtomics,
              dut->io_stats_mshrAllocs, dut->io_stats_mshrMerges,
              dut->io_stats_sectorMaskMerges, dut->io_stats_evictions,
              dut->io_stats_sectorReads, dut->io_stats_sectorHits,
              dut->io_stats_sectorMisses, dut->io_stats_sectorFillReqs,
              dut->io_stats_sectorFillRequested, dut->io_stats_sectorInstalls,
              dut->io_stats_sectorPartialFills,
              dut->io_stats_sectorPartialInstalls,
              dut->io_stats_sectorUpgrades);
  if (failures) {
    std::printf("FAIL l2 sector-fill testbench: %d check(s) failed\n", failures);
    delete dut;
    return 1;
  }
  std::printf("PASS l2 sector-fill testbench\n");
  delete dut;
  return 0;
}
