// Verilator unit testbench for the G4.2 shared L2.
//
// The bench instantiates the L2 standalone (L2Gen, 16 KiB / 4-way / 4 MSHRs)
// and drives it with a pipelined request stream that the integrated device
// stream cannot produce (every Aurora master is single-outstanding). It covers
// what tests/run_l2_sim.py cannot:
//
//   * four aliasing lines coexisting in a 4-way set (associativity);
//   * two misses to one line merging into a single MSHR fill;
//   * a read hit serviced while a fill is outstanding (hit-under-miss);
//   * a fifth miss waiting when the four MSHR entries are busy (mshr_full);
//   * write-hit merge, dirty writeback on flush, and invalidate;
//   * an uncached atomic RMW.
//
// Build and run with tests/l2/run.sh.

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

#define SLICE16(field) std::array<uint32_t, 16>{ \
  dut->io_stats_##field##_0, dut->io_stats_##field##_1, \
  dut->io_stats_##field##_2, dut->io_stats_##field##_3, \
  dut->io_stats_##field##_4, dut->io_stats_##field##_5, \
  dut->io_stats_##field##_6, dut->io_stats_##field##_7, \
  dut->io_stats_##field##_8, dut->io_stats_##field##_9, \
  dut->io_stats_##field##_10, dut->io_stats_##field##_11, \
  dut->io_stats_##field##_12, dut->io_stats_##field##_13, \
  dut->io_stats_##field##_14, dut->io_stats_##field##_15 }
static uint32_t sum16(const std::array<uint32_t, 16> &v) {
  uint32_t t = 0;
  for (uint32_t x : v) t += x;
  return t;
}

// ---------------------------------------------------------------- memory model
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

// ------------------------------------------------------------- request stream
struct Req {
  uint32_t id;
  uint64_t addr;
  bool write;
  bool atomic;
  std::array<uint32_t, 16> data;
  uint64_t strb;
  uint32_t op = 0;
  uint32_t operand = 0;
  uint32_t size = 2;
  bool sgn = false;
};

struct Resp {
  bool got = false;
  std::array<uint32_t, 16> data{};
};
static std::deque<Req> inQ;
static std::map<uint32_t, Resp> resp;
static std::vector<uint32_t> respOrder;
static std::vector<uint32_t> sentOrder;
static uint32_t nextId = 1;

// The cache id field is only 4 bits, so each test phase restarts the id
// sequence after the previous phase has fully drained.
static void newPhase() {
  resp.clear();
  respOrder.clear();
  sentOrder.clear();
  nextId = 1;
}

static uint32_t sendRead(uint64_t addr) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  inQ.push_back(r);
  return r.id;
}
static uint32_t sendWrite(uint64_t addr, const std::array<uint32_t, 16> &data,
                          uint64_t strb) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  r.write = true;
  r.data = data;
  r.strb = strb;
  inQ.push_back(r);
  return r.id;
}
static uint32_t sendAtomic(uint64_t addr, uint32_t op, uint32_t operand) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  r.atomic = true;
  r.op = op;
  r.operand = operand;
  inQ.push_back(r);
  return r.id;
}

// ------------------------------------------------------------- memory pipeline
// A3b keeps a small queue of outstanding external transactions. Each request
// latches its response data/id at acceptance; timers count down independently
// so pipelined fills can overlap. `memOoo` gives higher request ids a shorter
// latency, forcing out-of-order responses to exercise id routing (it is only
// enabled inside the directed A3b phase). With one transaction in flight the
// timing is identical to the single-register model used before A3b.
struct MemPending {
  uint64_t addr = 0;
  uint32_t id = 0;
  std::array<uint32_t, 16> data{};
  int timer = 0;
};
static constexpr int MEM_LATENCY = 4;
static constexpr size_t MEM_MAX_OUTSTANDING = 32;
static int memLatency = MEM_LATENCY;
static int memRowPenalty = 0;
static bool memRowValid = false;
static uint64_t memOpenRow = 0;
static bool memOoo = false;
static std::deque<MemPending> memPend;
static void resetMemRow() { memRowValid = false; memOpenRow = 0; }
static int memRespIdx = -1;

static int latencyFor(uint32_t id) {
  if (!memOoo) return memLatency;
  const int cut = 3 * (int)(id & 3u);
  return std::max(1, memLatency - cut);
}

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
    const uint32_t oldv = wordOf(addr);
    const uint32_t operand = dut->io_mem_req_bits_atomicData;
    uint32_t newv = oldv;
    switch (dut->io_mem_req_bits_atomicOp) {
      case 0: newv = oldv + operand; break;   // ADD
      case 3: newv = oldv & operand; break;   // AND
      case 4: newv = oldv | operand; break;   // OR
      case 5: newv = oldv ^ operand; break;   // XOR
      case 6: newv = operand; break;          // EXCH
      default: break;
    }
    putWord(addr, newv);
    p.data[0] = oldv;
  } else if (write) {
    if (std::getenv("L2_TB_DEBUG")) {
      std::printf("[mem-write] addr=0x%llx strb=0x%llx d0=0x%08x d1=0x%08x\n",
                  (unsigned long long)addr, (unsigned long long)strb,
                  dut->io_mem_req_bits_data[0],
                  dut->io_mem_req_bits_data[1]);
    }
    for (int i = 0; i < 64; i++) {
      if (!((strb >> i) & 1ull)) continue;
      const uint64_t a = addr + i;
      uint32_t &w = mem[a & ~63ull][(a & 63) / 4];
      const uint32_t lane = (a & 63) / 4;
      const uint32_t src = dut->io_mem_req_bits_data[lane];
      const uint32_t sh = 8 * (a & 3);
      w = (w & ~(0xffu << sh)) | (((src >> sh) & 0xffu) << sh);
    }
  } else {
    if (std::getenv("L2_TB_DEBUG")) {
      std::printf("[mem-read] addr=0x%llx\n", (unsigned long long)addr);
    }
    p.data = lineOf(addr);
  }
  int extra = 0;
  if (memRowPenalty > 0) {
    const uint64_t row = addr >> 10;  // 1 KiB open row
    extra = (memRowValid && row == memOpenRow) ? 0 : memRowPenalty;
    memRowValid = true;
    memOpenRow = row;
  }
  p.timer = latencyFor(p.id) + extra;
  memPend.push_back(p);
}

// --------------------------------------------------------------------- driving
static bool flushPulse = false;
static bool invPulse = false;
static bool perfClearPulse = false;
// G4.3 coherent host-write aperture.
static bool cohValid = false;
static uint64_t cohAddr = 0;
// G4.2b SECDED fault injection.
static bool eccInjectValid = false;
static bool eccInjectDouble = false;
static uint64_t eccInjectAddr = 0;
static uint32_t eccInjectBit = 0;
static bool eccClearPulse = false;
static bool qosEnable = false;
// G4.2f cache-policy and scrub controls (testbench drives the L2 inputs
// directly; the integrated host validation is checked separately).
static uint32_t l2Policy = 0;
static bool scrubEnable = false;
static bool scrubFaultInject = false;
static bool scrubClearPulse = false;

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
  dut->io_qosEnable = qosEnable ? 1 : 0;
  dut->io_policy = l2Policy;
  dut->io_scrubEnable = scrubEnable ? 1 : 0;
  dut->io_scrubFaultInject = scrubFaultInject ? 1 : 0;
  dut->io_scrubClearFault = scrubClearPulse ? 1 : 0;

  dut->io_in_req_valid = inQ.empty() ? 0 : 1;
  if (!inQ.empty()) {
    const Req &r = inQ.front();
    dut->io_in_req_bits_write = r.write ? 1 : 0;
    dut->io_in_req_bits_addr = r.addr;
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

  dut->io_mem_req_ready = memPend.size() < MEM_MAX_OUTSTANDING ? 1 : 0;
  int idx = -1;
  if (memOoo) {
    // Return the newest ready response first to exercise id routing.
    for (size_t i = 0; i < memPend.size(); i++)
      if (memPend[i].timer <= 0) idx = (int)i;
  } else {
    for (size_t i = 0; i < memPend.size(); i++)
      if (memPend[i].timer <= 0) {
        idx = (int)i;
        break;
      }
  }
  memRespIdx = idx;
  dut->io_mem_resp_valid = idx >= 0 ? 1 : 0;
  if (idx >= 0) {
    for (int i = 0; i < 16; i++)
      dut->io_mem_resp_bits_data[i] = memPend[idx].data[i];
    dut->io_mem_resp_bits_id = memPend[idx].id;
  } else {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = 0;
    dut->io_mem_resp_bits_id = 0;
  }
}

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  dut->eval();

  const bool inFire = dut->io_in_req_valid && dut->io_in_req_ready;
  const bool inRespFire = dut->io_in_resp_valid && dut->io_in_resp_ready;
  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;

  if (inFire) {
    const Req r = inQ.front();
    inQ.pop_front();
    sentOrder.push_back(r.id);
  }
  if (inRespFire) {
    Resp r;
    r.got = true;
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

  dut->clock = 1;
  dut->eval();
  cycles++;

  for (auto &p : memPend) {
    if (p.timer > 0) p.timer--;
  }
  flushPulse = false;
  invPulse = false;
  eccClearPulse = false;
  perfClearPulse = false;
  scrubClearPulse = false;
}

static void resetDut() {
  memPend.clear();
  memRespIdx = -1;
  for (int i = 0; i < 6; i++) {
    dut->clock = 0;
    dut->eval();
    dut->reset = 1;
    driveInputs();
    dut->eval();
    dut->clock = 1;
    dut->eval();
    cycles++;
  }
  dut->reset = 0;
  dut->eval();
  for (int i = 0; i < 4; i++) step();
}

static bool waitFor(const std::vector<uint32_t> &ids, int maxCycles = 20000) {
  const uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    bool all = inQ.empty();
    for (uint32_t id : ids)
      if (!resp.count(id)) all = false;
    if (all) return true;
    step();
  }
  return false;
}

static int orderIndex(uint32_t id) {
  for (size_t i = 0; i < respOrder.size(); i++)
    if (respOrder[i] == id) return (int)i;
  return -1;
}

// Wait for every queued ECC scrub writeback to complete (bounded; returns
// false on timeout so a stuck scrub fails the check loudly).
static bool waitScrubIdle(int maxCycles = 40000) {
  const uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    if (dut->io_stats_eccScrubPending == 0) return true;
    step();
  }
  return false;
}

static void doFlush() {
  flushPulse = true;
  step();
  flushPulse = false;
  for (int i = 0; i < 200000; i++) {
    if (dut->io_flushDone) return;
    step();
  }
  check(false, "flush completed");
}

static void idle(int n = 6) {
  for (int i = 0; i < n; i++) step();
}

static void clearPerf() {
  perfClearPulse = true;
  step();
  step();
}

// Announce a host write of a full line through the coherent aperture. The
// backing-store update is applied only after `done`, while the aperture is
// still open, exactly like the SoC CPU host path.
static bool cohWriteLine(uint64_t addr,
                         const std::array<uint32_t, 16> &line,
                         int maxCycles = 100000) {
  cohValid = true;
  cohAddr = addr;
  const uint64_t start = cycles;
  bool done = false;
  while (cycles - start < (uint64_t)maxCycles) {
    if (dut->io_coh_done) {
      done = true;
      break;
    }
    step();
  }
  if (!done) {
    cohValid = false;
    return false;
  }
  mem[addr & ~63ull] = line;
  cohValid = false;
  step();
  return true;
}

// ----------------------------------------------------------------------- main
int main(int argc, char **argv) {
  bool forceA3b = false;
  bool runRandom = false;
  bool runPolicy = false;
  bool runScrub = false;
  bool runScrubRandom = false;
  for (int i = 1; i < argc; i++) {
    if (std::strcmp(argv[i], "--a3b") == 0) forceA3b = true;
    if (std::strcmp(argv[i], "--random") == 0) runRandom = true;
    if (std::strcmp(argv[i], "--policy") == 0) runPolicy = true;
    if (std::strcmp(argv[i], "--scrub") == 0) runScrub = true;
    if (std::strcmp(argv[i], "--scrub-random") == 0) {
      runScrub = true;
      runScrubRandom = true;
    }
  }
  if (const char *rp = std::getenv("L2_TB_ROW_PENALTY")) {
    memRowPenalty = std::max(0, std::atoi(rp));
  }
  Verilated::commandArgs(argc, argv);
  dut = new VL2;
  resetDut();

  std::printf("l2: sets=%u ways=%u mshr=%u line_bytes=%u\n",
              dut->io_stats_sets, dut->io_stats_ways,
              dut->io_stats_mshrEntries, 64u);
  check(dut->io_stats_sets == 64 && dut->io_stats_ways == 4 &&
        dut->io_stats_mshrEntries == 4,
        "geometry: 64 sets x 4 ways, 4 MSHR entries");
  check(dut->io_stats_sectorBytes == 32,
        "geometry: 32-byte sectors (two per 64-byte line)");
  check(dut->io_stats_eccCorrected == 0 && dut->io_stats_eccUncorrected == 0 &&
        dut->io_stats_eccFault == 0,
        "ECC/sector fault counters start clear");
  check(dut->io_stats_policyEvictFirst == 0 && dut->io_stats_policyBypass == 0 &&
        dut->io_stats_eccScrubsScheduled == 0 &&
        dut->io_stats_eccScrubsCompleted == 0 &&
        dut->io_stats_eccScrubArrayRepairs == 0 &&
        dut->io_stats_eccScrubFaults == 0 &&
        dut->io_stats_eccScrubPending == 0 &&
        dut->io_stats_eccScrubFault == 0,
        "G4.2f policy/scrub counters start clear");
  const uint32_t nSlices = dut->io_stats_slices;
  check(nSlices == 1 || nSlices == 2 || nSlices == 4 ||
        nSlices == 8 || nSlices == 16,
        "slices: configured slice count is 1, 2, 4, 8 or 16");
  const bool pipe = dut->io_stats_pipeEnabled != 0;
  const uint32_t pipeDepth = dut->io_stats_pipeDepth;
  check(pipe ? (pipeDepth == 2 || pipeDepth == 4) : pipeDepth == 1,
        "A3b: pipe depth is 1 when serial and 2/4 when pipelined");
  check(dut->io_stats_banks == 0 || (dut->io_stats_banks == 2 && pipe),
        "L2_BANKS reports 0 (single-port) or 2 (banked pipe build)");
  const uint32_t sliceReqStart = sum16(SLICE16(sliceRequests));
  check(sliceReqStart == 0, "slices: per-slice counters start clear");

  // ---- associativity: four lines, all in set 0 ---------------------------
  newPhase();
  std::vector<uint32_t> ids;
  for (int i = 0; i < 4; i++) {
    const uint64_t a = 0x1000 + 0x1000ull * i;  // set 0, four tags
    initLine(a, 0x1000 + 0x100u * i);
    ids.push_back(sendRead(a + 12));            // lane read of word 3
  }
  check(waitFor(ids), "four same-set cold misses complete");
  bool dataOk = true;
  for (int i = 0; i < 4; i++) {
    const Resp &r = resp[ids[i]];
    const uint32_t want = (0x1000 + 0x100u * i) + 3;
    if (!r.got || r.data[3] != want || r.data[0] != 0x1000 + 0x100u * i)
      dataOk = false;
  }
  check(dataOk, "associativity: four tags coexist in one 4-way set");
  const uint32_t fillsAfterCold = dut->io_stats_memReads;
  check(fillsAfterCold == 4, "one external fill per cold miss");

  const uint32_t hits0 = dut->io_stats_readHits;
  newPhase();
  ids.clear();
  for (int i = 0; i < 4; i++) ids.push_back(sendRead(0x1000 + 0x1000ull * i));
  check(waitFor(ids), "warm pass completes");
  check(dut->io_stats_memReads == fillsAfterCold,
        "warm pass makes no external reads");
  check(dut->io_stats_readHits >= hits0 + 4, "warm pass returns four hits");
  check(dut->io_stats_evictions == 0, "warm pass evicts nothing");

  // ---- 32-byte sectors: partial write dirties one sector -----------------
  newPhase();
  const uint64_t S = 0x500;  // set 20
  initLine(S, 0x5100);
  const uint32_t sid0 = sendRead(S);
  check(waitFor({sid0}), "sector: line cached");
  const auto sectorBefore = lineOf(S);
  std::array<uint32_t, 16> partial{};
  partial[0] = 0x12345678u;
  const uint32_t sp0 = dut->io_stats_sectorPartialWrites;
  const uint32_t swb0 = dut->io_stats_sectorWritebacks;
  const uint32_t mwb0 = dut->io_stats_memWriteBytes;
  const uint32_t spw = sendWrite(S, partial, 0xfull);  // low 4 bytes only
  check(waitFor({spw}), "sector: partial write completes");
  check(dut->io_stats_sectorPartialWrites == sp0 + 1,
        "sector: a sub-sector write is counted");
  doFlush();
  check(dut->io_stats_sectorWritebacks == swb0 + 1,
        "sector: flush writes back only the dirty sector");
  check(dut->io_stats_memWriteBytes == mwb0 + 32,
        "sector: writeback moves 32 bytes, not the full 64-byte line");
  const auto sectorAfter = lineOf(S);
  check(sectorAfter[0] == 0x12345678u && sectorAfter[1] == sectorBefore[1] &&
        sectorAfter[15] == sectorBefore[15],
        "sector: clean sector 1 is left untouched in memory");

  // ---- SECDED: a single-bit error is corrected and logged ----------------
  newPhase();
  const uint64_t E = 0x580;  // set 22
  initLine(E, 0x6000);
  const uint32_t eid = sendRead(E);
  check(waitFor({eid}), "ecc: line cached");
  const uint32_t ewarm = sendRead(E);
  check(waitFor({ewarm}), "ecc: warm read before injection completes");
  const uint32_t corr0 = dut->io_stats_eccCorrected;
  const uint32_t unc0 = dut->io_stats_eccUncorrected;
  const uint32_t mre0 = dut->io_stats_memReads;
  const uint32_t rd0 = dut->io_stats_reads;
  eccInjectValid = true;
  eccInjectDouble = false;
  eccInjectAddr = E;
  eccInjectBit = 5;  // data bit 5 of word 0
  const uint32_t cid = sendRead(E);
  check(waitFor({cid}), "ecc: injected single-bit read completes");
  if (std::getenv("L2_TB_DEBUG"))
    std::printf("[ecc] corr0=%u now=%u memreads=%u->%u reads=%u->%u\n",
                corr0, dut->io_stats_eccCorrected, mre0,
                dut->io_stats_memReads, rd0, dut->io_stats_reads);
  check(dut->io_stats_eccCorrected == corr0 + 1,
        "ecc: single-bit error logged as corrected");
  check(dut->io_stats_eccUncorrected == unc0,
        "ecc: single-bit error is not uncorrectable");
  check(dut->io_stats_eccFault == 0, "ecc: no fault for a corrected error");
  check(resp[cid].got && resp[cid].data[0] == 0x6000u &&
        resp[cid].data[1] == 0x6001u,
        "ecc: corrected data is returned to the requester");
  eccInjectValid = false;

  // ---- SECDED: a double-bit error is contained and raises the fault ------
  newPhase();
  const uint64_t U = 0x5c0;  // set 23
  initLine(U, 0x7000);
  const uint32_t uid = sendRead(U);
  check(waitFor({uid}), "ecc: uncorrectable test line cached");
  const uint32_t mr0 = dut->io_stats_memReads;
  const uint32_t unc1 = dut->io_stats_eccUncorrected;
  eccInjectValid = true;
  eccInjectDouble = true;
  eccInjectAddr = U;
  eccInjectBit = 13;  // two adjacent data bits of word 0
  const uint32_t bid = sendRead(U);
  check(waitFor({bid}), "ecc: injected double-bit read completes");
  check(dut->io_stats_eccUncorrected > unc1,
        "ecc: double-bit error logged as uncorrectable");
  bool zero = true;
  for (int i = 0; i < 16; i++) if (resp[bid].data[i] != 0) zero = false;
  check(zero, "ecc: uncorrectable read fails closed with zero data");
  check((dut->io_stats_eccFault & 1u) != 0,
        "ecc: sticky uncorrectable fault is set");
  eccInjectValid = false;
  newPhase();
  const uint32_t rid3 = sendRead(U);
  check(waitFor({rid3}), "ecc: read after containment completes");
  check(dut->io_stats_memReads > mr0,
        "ecc: the bad line was dropped, so the next read refills it");
  check(resp[rid3].data[1] == 0x7001u,
        "ecc: refilled line is clean and correct");
  eccClearPulse = true;
  step();
  check((dut->io_stats_eccFault & 1u) == 0,
        "ecc: host clear drops the sticky fault");

  // ---- G4.2b compression: an all-zero line is metadata, not data ---------
  newPhase();
  const uint64_t ZL = 0x800;  // set 32, untouched by the phases above
  mem[ZL & ~63ull] = std::array<uint32_t, 16>{};
  const uint32_t cs0 = dut->io_stats_compSectors;
  const uint32_t cl0 = dut->io_stats_compLines;
  const uint32_t caw0 = dut->io_stats_compAvoidedWrites;
  const uint32_t car0 = dut->io_stats_compAvoidedReads;
  const uint32_t zid1 = sendRead(ZL);
  check(waitFor({zid1}), "compress: all-zero line read completes");
  bool zeroOk = resp[zid1].got;
  for (int i = 0; i < 16; i++) if (resp[zid1].data[i] != 0) zeroOk = false;
  check(zeroOk, "compress: all-zero line reconstructs as zero");
  check(dut->io_stats_compSectors >= cs0 + 2,
        "compress: both zero sectors carry a tag");
  check(dut->io_stats_compLines == cl0 + 1,
        "compress: a fully compressed line is counted once");
  check(dut->io_stats_compAvoidedWrites >= caw0 + 2,
        "compress: the fill elides the zero sectors' array writes");
  const uint32_t zid2 = sendRead(ZL);
  check(waitFor({zid2}), "compress: all-zero line hit completes");
  check(dut->io_stats_compAvoidedReads >= car0 + 1,
        "compress: a fully compressed hit skips the array read");
  check(resp[zid2].data[9] == 0, "compress: metadata read is zero");

  // ---- G4.2b compression: an all-same-word line keeps one value ----------
  newPhase();
  const uint64_t CL = 0x840;  // set 33
  std::array<uint32_t, 16> cval{};
  for (int i = 0; i < 16; i++) cval[i] = 0x5a5a5a5au;
  mem[CL & ~63ull] = cval;
  const uint32_t cs1 = dut->io_stats_compSectors;
  const uint32_t ccid = sendRead(CL);
  check(waitFor({ccid}), "compress: constant line read completes");
  check(resp[ccid].data == cval,
        "compress: constant sectors reconstruct the repeated word");
  check(dut->io_stats_compSectors >= cs1 + 2,
        "compress: both constant sectors carry a tag");

  // ---- G4.2b compression: partial write decompresses one sector ----------
  newPhase();
  const uint32_t dc0 = dut->io_stats_compDecompressions;
  const uint32_t aw0 = dut->io_stats_compAvoidedWrites;
  const uint32_t wbBytes0 = dut->io_stats_memWriteBytes;
  std::array<uint32_t, 16> pword{};
  pword[0] = 0xcafef00du;
  const uint32_t pwid = sendWrite(ZL, pword, 0xfull);  // low word only
  check(waitFor({pwid}), "compress: partial write to a zero line completes");
  check(dut->io_stats_compDecompressions == dc0 + 1,
        "compress: the touched sector decompressed (one)");
  check(dut->io_stats_compAvoidedWrites >= aw0 + 1,
        "compress: the untouched compressed sector is not rewritten");
  check(resp[pwid].data[0] == 0xcafef00du && resp[pwid].data[1] == 0 &&
        resp[pwid].data[8] == 0,
        "compress: the merged response expands the compressed sector");
  doFlush();
  check(dut->io_stats_memWriteBytes == wbBytes0 + 32,
        "compress: the dirty expanded sector writes back 32 bytes");
  check(lineOf(ZL)[0] == 0xcafef00du && lineOf(ZL)[7] == 0 &&
        lineOf(ZL)[15] == 0,
        "compress: decompress-on-write writes the expanded sector");

  // ---- G4.2b compression: a same-value store stays compressed ------------
  newPhase();
  const uint64_t CW = 0x880;  // set 34
  std::array<uint32_t, 16> cw{};
  for (int i = 0; i < 16; i++) cw[i] = 0x11111111u;
  mem[CW & ~63ull] = cw;
  const uint32_t cwid = sendRead(CW);
  check(waitFor({cwid}), "compress: constant test line cached");
  const uint32_t aw1 = dut->io_stats_compAvoidedWrites;
  const uint32_t dc1 = dut->io_stats_compDecompressions;
  const uint32_t wbBytes1 = dut->io_stats_memWriteBytes;
  const uint32_t cwsid = sendWrite(CW, cw, ~0ull);
  check(waitFor({cwsid}), "compress: same-value full-line store completes");
  check(dut->io_stats_compDecompressions == dc1,
        "compress: a same-value store needs no decompression");
  check(dut->io_stats_compAvoidedWrites >= aw1 + 2,
        "compress: both sectors stay metadata, no array write");
  doFlush();
  check(dut->io_stats_memWriteBytes == wbBytes1 + 64,
        "compress: writeback expands the compressed dirty line");
  check(lineOf(CW) == cw, "compress: writeback restores the constant line");

  // ---- G4.2b compression and ECC: metadata has no codewords to corrupt ---
  newPhase();
  const uint64_t EL = 0x8c0;  // set 35
  mem[EL & ~63ull] = std::array<uint32_t, 16>{};
  const uint32_t eid0 = sendRead(EL);
  check(waitFor({eid0}), "compress/ecc: zero line cached");
  const uint32_t ce0 = dut->io_stats_eccCorrected;
  const uint32_t cu0 = dut->io_stats_eccUncorrected;
  const uint32_t cf0 = dut->io_stats_eccFault;
  eccInjectValid = true;
  eccInjectDouble = false;
  eccInjectAddr = EL;
  eccInjectBit = 5;
  const uint32_t eid1 = sendRead(EL);
  check(waitFor({eid1}), "compress/ecc: injected read of a zero line completes");
  check(dut->io_stats_eccCorrected == ce0,
        "compress/ecc: a compressed sector is not ECC-decoded");
  check(resp[eid1].data[0] == 0, "compress/ecc: metadata data survives");
  eccInjectValid = false;
  eccInjectDouble = true;
  eccInjectValid = true;
  eccInjectAddr = CL;
  eccInjectBit = 13;
  const uint32_t cid3 = sendRead(CL);
  check(waitFor({cid3}), "compress/ecc: injected read of a constant line completes");
  check(dut->io_stats_eccUncorrected == cu0 &&
        (dut->io_stats_eccFault & 1u) == cf0,
        "compress/ecc: no phantom double-bit fault from stale words");
  check(resp[cid3].data == cval, "compress/ecc: constant line stays correct");
  eccInjectValid = false;
  // Decompress one sector, then the same injection is a real correction.
  std::array<uint32_t, 16> nzw{};
  nzw[0] = 0x0badf00du;
  const uint32_t ewid = sendWrite(EL, nzw, 0xfull);
  check(waitFor({ewid}), "compress/ecc: word write decompresses the sector");
  const uint32_t ce1 = dut->io_stats_eccCorrected;
  eccInjectValid = true;
  eccInjectDouble = false;
  eccInjectAddr = EL;
  eccInjectBit = 5;
  const uint32_t eid2 = sendRead(EL);
  check(waitFor({eid2}), "compress/ecc: injected raw-sector read completes");
  check(dut->io_stats_eccCorrected == ce1 + 1,
        "compress/ecc: the raw sector still corrects single-bit errors");
  check(resp[eid2].data[0] == 0x0badf00du,
        "compress/ecc: corrected raw data is returned");
  eccInjectValid = false;

  // ---- G4.2b compression and atomics: expand before the RMW --------------
  newPhase();
  const uint64_t AL = 0x900;  // set 36
  std::array<uint32_t, 16> av{};
  for (int i = 0; i < 16; i++) av[i] = 0x22222222u;
  mem[AL & ~63ull] = av;
  const uint32_t acid = sendRead(AL);
  check(waitFor({acid}), "compress/atomic: constant line cached");
  std::array<uint32_t, 16> sw{};
  sw[0] = 0x22222222u;
  const uint32_t asw = sendWrite(AL + 12, sw, 0xfull);  // word 3, same value
  check(waitFor({asw}), "compress/atomic: same-value word store completes");
  const uint32_t aold = wordOf(AL + 12);
  const uint32_t aaid = sendAtomic(AL + 12, 0 /*ADD*/, 5);
  check(waitFor({aaid}), "compress/atomic: RMW on a compressed dirty line completes");
  check(resp[aaid].data[0] == aold, "compress/atomic: RMW returns the old word");
  check(wordOf(AL + 12) == aold + 5 &&
        wordOf(AL) == 0x22222222u && wordOf(AL + 4) == 0x22222222u &&
        wordOf(AL + 32) == 0x22222222u,
        "compress/atomic: dirty writeback expands every compressed word");

  // ---- MSHR merge: two misses to one line --------------------------------
  newPhase();
  const uint64_t X = 0x140;  // set 5
  initLine(X, 0x2000);
  const uint32_t fillsBefore = dut->io_stats_memReads;
  const uint32_t merges0 = dut->io_stats_mshrMerges;
  const uint32_t ma = sendRead(X);
  const uint32_t mb = sendRead(X);
  check(waitFor({ma, mb}), "two merged misses complete");
  check(dut->io_stats_mshrMerges >= merges0 + 1,
        "second miss merged into the in-flight MSHR");
  check(dut->io_stats_memReads == fillsBefore + 1,
        "merged misses issue exactly one external fill");
  check(resp[ma].data[3] == resp[mb].data[3] && resp[ma].got && resp[mb].got,
        "merged misses return the same line");

  // ---- hit under miss ----------------------------------------------------
  // Y and Z have the same low four line-index bits, so they live in the same
  // slice for 1, 2, 4, 8 and 16 slices. Y is pre-cached; the long-latency
  // fill of Z is then outstanding when Y hits.
  newPhase();
  const uint64_t Y = 0x340;  // line 13 (low four line bits 0xd)
  const uint64_t Z = 0x740;  // line 29 (low four line bits 0xd)
  initLine(Y, 0x3800);
  initLine(Z, 0x3000);
  const uint32_t ypre = sendRead(Y);
  check(waitFor({ypre}), "hit-under-miss: warm line cached");
  const uint32_t hum0 = dut->io_stats_hitUnderMiss;
  memLatency = 40;
  const uint32_t z = sendRead(Z);
  idle(4);
  const uint32_t h = sendRead(Y);
  check(waitFor({z, h}, 40000), "hit-under-miss requests complete");
  check(dut->io_stats_hitUnderMiss > hum0,
        "a hit was serviced while a fill was outstanding");
  check(orderIndex(h) >= 0 && orderIndex(z) >= 0 && orderIndex(h) < orderIndex(z),
        "hit response overtakes the pending miss");
  memLatency = MEM_LATENCY;

  // ---- MSHR full ---------------------------------------------------------
  newPhase();
  const uint32_t full0 = dut->io_stats_mshrFull;
  memLatency = 20;
  ids.clear();
  for (int i = 0; i < 5; i++) {
    const uint64_t a = 0x300 + 0x1000ull * i;  // set 12, five tags
    initLine(a, 0x4000 + 0x100u * i);
    ids.push_back(sendRead(a));
  }
  check(waitFor(ids, 60000), "five same-set misses complete");
  check(dut->io_stats_mshrFull > full0,
        "fifth miss waited for a free MSHR entry");
  memLatency = MEM_LATENCY;

  // ---- write hit, read-back, flush, invalidate ---------------------------
  newPhase();
  std::array<uint32_t, 16> wdata{};
  for (int i = 0; i < 16; i++) wdata[i] = 0xdead0000u + (uint32_t)i;
  const uint32_t wid = sendWrite(0x1000, wdata, ~0ull);
  check(waitFor({wid}), "full-line write completes");
  check(dut->io_stats_writeHits >= 1, "write hit merged into the cached line");
  const uint32_t rid = sendRead(0x1000);
  check(waitFor({rid}), "dirty read-back completes");
  check(resp[rid].data == wdata, "dirty line returns the merged data");

  const uint32_t wb0 = dut->io_stats_writebacks;
  doFlush();
  check(dut->io_stats_writebacks > wb0, "flush writes a dirty line back");
  if (std::getenv("L2_TB_DEBUG")) {
    const auto l = lineOf(0x1000);
    std::printf("[flush] line0=0x%08x want=0x%08x line1=0x%08x want1=0x%08x\n",
                l[0], wdata[0], l[1], wdata[1]);
  }
  check(lineOf(0x1000) == wdata, "flush leaves the merged line in memory");

  const uint32_t mrBefore = dut->io_stats_memReads;
  invPulse = true;
  step();
  invPulse = false;
  idle(8);
  newPhase();
  const uint32_t rid2 = sendRead(0x1000);
  check(waitFor({rid2}), "read after invalidate completes");
  check(dut->io_stats_memReads > mrBefore,
        "invalidate dropped the line; read misses again");

  // ---- G4.3 coherent host write through the aperture --------------------
  // The device has cached a clean line; a host store to that line must
  // invalidate it and be visible to the next device read without any explicit
  // flush/invalidate from the host.
  newPhase();
  const uint64_t H = 0x680;  // set 26
  initLine(H, 0xc000);
  const uint32_t hw0 = dut->io_stats_cohWrites;
  const uint32_t hh0 = dut->io_stats_cohHits;
  const uint32_t hi0 = dut->io_stats_cohInvalidations;
  const uint32_t hwb0 = dut->io_stats_cohWritebacks;
  const uint32_t hmr0 = dut->io_stats_memReads;
  const uint32_t hid = sendRead(H);
  check(waitFor({hid}), "coherence: device caches the line");
  std::array<uint32_t, 16> hostLine{};
  for (int i = 0; i < 16; i++) hostLine[i] = 0xbeef0000u + (uint32_t)i;
  check(cohWriteLine(H, hostLine), "coherence: host write completes");
  check(dut->io_stats_cohWrites == hw0 + 1, "coherence: write counted");
  check(dut->io_stats_cohHits == hh0 + 1, "coherence: cached-line hit detected");
  check(dut->io_stats_cohInvalidations == hi0 + 1,
        "coherence: cached line invalidated");
  check(dut->io_stats_cohWritebacks == hwb0,
        "coherence: clean line needs no writeback");
  newPhase();
  const uint32_t hid2 = sendRead(H);
  check(waitFor({hid2}), "coherence: read after host write completes");
  check(dut->io_stats_memReads > hmr0,
        "coherence: invalidated line is refetched from memory");
  check(resp[hid2].data == hostLine,
        "coherence: device observes the host-written data");

  // A dirty device line must be written back before the host store lands, so
  // the host write does not silently drop the device's bytes (and no stale
  // dirty line survives to overwrite the host data later).
  newPhase();
  const uint64_t D = 0x6c0;  // set 27
  initLine(D, 0xd000);
  const uint32_t did = sendRead(D);
  check(waitFor({did}), "coherence: device caches the dirty-test line");
  std::array<uint32_t, 16> devLine{};
  for (int i = 0; i < 16; i++) devLine[i] = 0xdead0000u + (uint32_t)i;
  const uint32_t dw = sendWrite(D, devLine, ~0ull);
  check(waitFor({dw}), "coherence: device dirties the line");
  const uint32_t hwb1 = dut->io_stats_cohWritebacks;
  std::array<uint32_t, 16> hostLine2{};
  for (int i = 0; i < 16; i++) hostLine2[i] = 0xf00d0000u + (uint32_t)i;
  check(cohWriteLine(D, hostLine2), "coherence: host write over a dirty line completes");
  check(dut->io_stats_cohWritebacks == hwb1 + 1,
        "coherence: dirty line written back before the host store");
  newPhase();
  const uint32_t did2 = sendRead(D);
  check(waitFor({did2}), "coherence: read after dirty host write completes");
  check(resp[did2].data == hostLine2,
        "coherence: host data survives the dirty-line writeback");

  // ---- uncached atomic ---------------------------------------------------
  newPhase();
  const uint64_t A = 0x540;  // set 21
  initLine(A, 0x7000);
  const uint32_t oldv = wordOf(A);
  const uint32_t aid = sendAtomic(A, 0 /*ADD*/, 7);
  check(waitFor({aid}), "atomic RMW completes");
  check(resp[aid].got && resp[aid].data[0] == oldv,
        "atomic returns the old word");
  check(wordOf(A) == oldv + 7, "atomic updates the backing store");

  // ---- G4.2c hashed slices: same local set, one line per slice ----------
  // With 2 slices these two addresses are line numbers 0x4000/0x4001, the
  // same per-slice set but different slice ids. Each slice owns an independent
  // 4-way set, and a device write plus flush on one must not disturb the
  // other (the alias/coherence case).
  if (nSlices > 1) {
    newPhase();
    const uint64_t SL0 = 0x100000ull;  // line 0x4000, slice 0
    const uint64_t SL1 = 0x100040ull;  // line 0x4001, slice 1
    initLine(SL0, 0xa000);
    initLine(SL1, 0xb000);
    const uint32_t r0before = dut->io_stats_sliceRequests_0;
    const uint32_t r1before = dut->io_stats_sliceRequests_1;
    const uint32_t sl0id = sendRead(SL0 + 4);
    const uint32_t sl1id = sendRead(SL1 + 4);
    check(waitFor({sl0id, sl1id}), "slices: both-slice reads complete");
    check(resp[sl0id].data[1] == 0xa001u && resp[sl1id].data[1] == 0xb001u,
          "slices: each slice returns its own line");
    check(dut->io_stats_sliceRequests_0 > r0before &&
          dut->io_stats_sliceRequests_1 > r1before,
          "slices: requests were dispatched to both slices");
    std::array<uint32_t, 16> sl1data{};
    for (int i = 0; i < 16; i++) sl1data[i] = 0x5eed0000u + (uint32_t)i;
    const uint32_t sl1w = sendWrite(SL1, sl1data, ~0ull);
    check(waitFor({sl1w}), "slices: slice-1 write completes");
    doFlush();
    check(lineOf(SL1) == sl1data, "slices: slice-1 writeback lands");
    check(lineOf(SL0)[1] == 0xa001u,
          "slices: slice-0 alias survives the slice-1 writeback");
    newPhase();
    const uint32_t sl0rd = sendRead(SL0 + 4);
    check(waitFor({sl0rd}), "slices: slice-0 reread completes");
    check(resp[sl0rd].data[1] == 0xa001u,
          "slices: slice-0 alias is still coherent");
  }

  // ---- A3b: mixed same-line ordering, atomics and flush ------------------
  // The A3b phases run on the opt-in pipelined build so the serial default
  // bench keeps its checked-in cycle/counter evidence byte-for-byte. Pass
  // `--a3b` on a serial build to run the same burst for an A/B measurement.
  const bool runA3b = pipe || forceA3b;
  if (runA3b) {
  newPhase();
  const uint64_t ORD = 0x40000ull;
  initLine(ORD, 0x9100);
  std::array<uint32_t, 16> ordLine{};
  for (int i = 0; i < 16; i++) ordLine[i] = 0xabc00000u + (uint32_t)i;
  const uint32_t ordR0 = sendRead(ORD + 4);        // cold fill
  const uint32_t ordW0 = sendWrite(ORD, ordLine, ~0ull); // same-line write
  const uint32_t ordR1 = sendRead(ORD + 60);       // must see ordLine[15]
  const uint32_t ordA0 = sendAtomic(ORD + 4, 0 /*ADD*/, 0x100);
  const uint32_t ordR2 = sendRead(ORD + 4);        // must see updated word
  check(waitFor({ordR0, ordW0, ordR1, ordA0, ordR2}, 40000),
        "A3b same-line mixed ops complete");
  check(resp[ordR0].data[1] == 0x9101u,
        "A3b read before write sees the old line");
  check(resp[ordW0].data == ordLine,
        "A3b same-line write merges into the cached line");
  check(resp[ordR1].data[15] == ordLine[15],
        "A3b read after write sees new data");
  check(resp[ordA0].got && resp[ordA0].data[0] == ordLine[1],
        "A3b atomic after write returns the old word");
  check(resp[ordR2].data[1] == ordLine[1] + 0x100u,
        "A3b read after atomic sees the updated word");
  check(orderIndex(ordR0) < orderIndex(ordW0) &&
        orderIndex(ordW0) < orderIndex(ordR1) &&
        orderIndex(ordR1) < orderIndex(ordA0) &&
        orderIndex(ordA0) < orderIndex(ordR2),
        "A3b same-line/atomic responses preserve request order");
  doFlush();
  check(lineOf(ORD)[1] == ordLine[1] + 0x100u &&
        lineOf(ORD)[15] == ordLine[15],
        "A3b flush writes back the ordered line");

  // ---- A3b: pipelined burst across hashed slices ------------------------
  clearPerf();
  newPhase();
  memLatency = 24;
  // Foreground request ids are 4 bits; keep the burst inside 1..15 so every
  // response id is distinct in the testbench map (no wrap at 16).
  const int burstN = 15;
  uint64_t burstAddr[burstN];
  uint32_t burstId[burstN];
  for (int i = 0; i < burstN; i++) {
    burstAddr[i] = 0x50000ull + (uint64_t)i * 64;
    initLine(burstAddr[i], 0x5000u + (uint32_t)i * 0x100u);
    burstId[i] = sendRead(burstAddr[i] + 4);
  }
  const uint64_t burstStart = cycles;
  check(waitFor(std::vector<uint32_t>(burstId, burstId + burstN), 20000),
        "A3b cold burst completes");
  const uint64_t burstCycles = cycles - burstStart;
  bool burstDataOk = true;
  for (int i = 0; i < burstN; i++) {
    const uint32_t want = 0x5000u + (uint32_t)i * 0x100u + 1u;
    if (!resp[burstId[i]].got || resp[burstId[i]].data[1] != want)
      burstDataOk = false;
  }
  check(burstDataOk, "A3b cold burst returns every line correctly");
  const uint32_t pMax = dut->io_stats_maxOutstanding;
  const uint32_t pBusy = dut->io_stats_busyCycles;
  const uint32_t pResp = dut->io_stats_respCycles;
  const uint32_t pCount = dut->io_stats_respCount;
  check(pCount >= (uint32_t)burstN,
        "A3b external responses counted for the burst");
  std::printf(
      "A3b burst: slices=%u pipe=%u depth=%u reqs=%d cycles=%llu "
      "max_out=%u busy=%u resp_cyc=%u resp_n=%u conflict=%u depth_stall=%u\n",
      nSlices, pipe ? 1u : 0u, pipeDepth, burstN,
      (unsigned long long)burstCycles, pMax, pBusy, pResp, pCount,
      dut->io_stats_conflictStalls, dut->io_stats_depthStalls,
      dut->io_stats_policyEvictFirst, dut->io_stats_policyBypass,
      dut->io_stats_eccScrubsScheduled, dut->io_stats_eccScrubsCompleted,
      dut->io_stats_eccScrubArrayRepairs, dut->io_stats_eccScrubFaults);
  if (pipe) {
    // The wrapper external-id table has 16 unique 4-bit ids, so total
    // in-flight external transactions are bounded by min(slices*depth, 16).
    const uint32_t expectMax = std::min<uint32_t>(
        std::min<uint32_t>(pipeDepth * nSlices, 16u), (uint32_t)burstN);
    check(pMax >= expectMax,
          "A3b pipelined burst reaches the expected external depth");
    check(pBusy > 0 && pResp >= pCount * 10u,
          "A3b busy-cycle and response-latency counters advance");
    check(burstCycles < (uint64_t)burstN * (uint64_t)memLatency / 2u,
          "A3b pipelined burst overlaps external latency");
  } else {
    check(pMax <= 1,
          "A3b serial burst keeps peak external outstanding at one");
  }
  memLatency = MEM_LATENCY;

  // ---- A3b: out-of-order external responses (id routing) ----------------
  if (pipe) {
    clearPerf();
    newPhase();
    memOoo = true;
    memLatency = 16;
    const int oooN = 4;
    uint64_t oooAddr[oooN];
    uint32_t oooId[oooN];
    for (int i = 0; i < oooN; i++) {
      oooAddr[i] = 0x60000ull + (uint64_t)i * 64;
      initLine(oooAddr[i], 0x7000u + (uint32_t)i * 0x100u);
      oooId[i] = sendRead(oooAddr[i] + 4);
    }
    check(waitFor(std::vector<uint32_t>(oooId, oooId + oooN), 40000),
          "A3b out-of-order external responses complete");
    bool oooDataOk = true;
    for (int i = 0; i < oooN; i++) {
      const uint32_t want = 0x7000u + (uint32_t)i * 0x100u + 1u;
      if (!resp[oooId[i]].got || resp[oooId[i]].data[1] != want)
        oooDataOk = false;
    }
    check(oooDataOk, "A3b out-of-order responses route to the right requests");
    check(dut->io_stats_respCount >= (uint32_t)oooN,
          "A3b out-of-order response count advances");
    memOoo = false;
    memLatency = MEM_LATENCY;
  }
  // ---- banked slice storage: even/odd bank overlap ----------------------
  if (dut->io_stats_banks == 2) {
    newPhase();
    const uint64_t B0 = 0x200000ull;  // slice 0, even set bank
    const uint64_t B1 = B0 + (uint64_t)nSlices * 64ull;  // same slice, odd bank
    const uint64_t B1b = B0 + 3ull * (uint64_t)nSlices * 64ull;
    initLine(B0, 0x8800);
    initLine(B1, 0x8900);
    initLine(B1b, 0x8a00);
    const uint32_t bwarm = sendRead(B1);
    const uint32_t bwarm2 = sendRead(B1b);
    check(waitFor({bwarm, bwarm2}), "banked: warm bank-1 lines");
    newPhase();
    const uint32_t par0 = dut->io_stats_bankParallelCycles;
    memLatency = 24;
    std::vector<uint32_t> bids;
    bids.push_back(sendRead(B0));  // slow fill in the other bank
    for (int i = 0; i < 13; i++) {
      std::array<uint32_t, 16> w{};
      w[0] = 0x100u + (uint32_t)i;
      bids.push_back(sendWrite((i & 1) ? B1b : B1, w, 0xfull));
    }
    check(waitFor(bids, 60000), "banked: fill overlaps opposite-bank slot actions");
    check(dut->io_stats_bankParallelCycles > par0,
          "banked: both state/data banks did work in the same cycle");
    std::printf("banked: parallel=%u conflict=%u\n",
                dut->io_stats_bankParallelCycles - par0,
                dut->io_stats_bankConflictCycles);
    memLatency = MEM_LATENCY;
  }
  // ---- A3b QoS/FR-FCFS scheduler (multi-slice pipe wrapper) -------------
  if (nSlices > 1 && pipe) {
    clearPerf();
    newPhase();
    qosEnable = true;
    memLatency = 16;
    const uint64_t QORD = 0x70000ull;
    initLine(QORD, 0x9200);
    std::array<uint32_t, 16> qline{};
    for (int i = 0; i < 16; i++) qline[i] = 0x77000000u + (uint32_t)i;
    std::vector<uint32_t> qids;
    qids.push_back(sendRead(QORD + 4));
    qids.push_back(sendWrite(QORD, qline, ~0ull));
    qids.push_back(sendRead(QORD + 60));
    qids.push_back(sendAtomic(QORD + 4, 0, 0x40));
    qids.push_back(sendRead(QORD + 4));
    check(waitFor(qids, 40000), "qos: same-line mixed ops complete");
    check(resp[qids[1]].data == qline &&
          resp[qids[2]].data[15] == qline[15] &&
          resp[qids[4]].data[1] == qline[1] + 0x40u,
          "qos: same-line read/write/atomic ordering preserved");
    check(dut->io_stats_qosEnabled == 1, "qos: enabled readback");
    clearPerf();
    newPhase();
    const int qN = 15;
    uint64_t qaddr[qN];
    uint32_t qburst[qN];
    for (int i = 0; i < qN; i++) {
      qaddr[i] = 0x80000ull + (uint64_t)(i / 4) * 0x400ull +
                 (uint64_t)(i % 4) * 64ull;
      initLine(qaddr[i], 0x9100u + (uint32_t)i * 0x100u);
      qburst[i] = sendRead(qaddr[i] + 4);
    }
    check(waitFor(std::vector<uint32_t>(qburst, qburst + qN), 20000),
          "qos: multi-row burst completes");
    bool qok = true;
    for (int i = 0; i < qN; i++) {
      const uint32_t want = 0x9100u + (uint32_t)i * 0x100u + 1u;
      if (!resp[qburst[i]].got || resp[qburst[i]].data[1] != want) qok = false;
    }
    check(qok, "qos: burst data correct");
    const uint32_t qg = dut->io_stats_qosGrants;
    const uint32_t qrh = dut->io_stats_qosRowHits;
    const uint32_t qrm = dut->io_stats_qosRowMisses;
    const uint32_t qrp = dut->io_stats_qosReadPicks;
    const uint32_t qwp = dut->io_stats_qosWritePicks;
    const uint32_t qap = dut->io_stats_qosAtomicPicks;
    const uint32_t qage = dut->io_stats_qosAgePicks;
    check(qg >= (uint32_t)qN && qrh + qrm == qg &&
          qrp + qwp + qap == qg && qage <= qg,
          "qos: grant/row/class/age counters consistent");
    std::printf("qos: grants=%u row_hit=%u row_miss=%u age=%u "
                "read=%u write=%u atom=%u\n", qg, qrh, qrm, qage, qrp, qwp, qap);
    // Row-locality A/B: 15 reads placed in two 1 KiB rows correlated with
    // slice parity (even slices row A, odd slices row B), with 3-8 lines per
    // slice on 2/4/8 slices. Round-robin alternates rows nearly every grant;
    // the FR-FCFS scheduler drains same-row candidates before opening the
    // other row. A row-aware memory model (L2_TB_ROW_PENALTY) exposes the
    // difference in cycles.
    auto runRowBench = [&](bool qosOn) -> uint64_t {
      clearPerf();
      newPhase();
      qosEnable = qosOn;
      memLatency = 8;
      memRowPenalty = 16;
      resetMemRow();
      const int baseLine = 0xc00;  // 0x30000, row-aligned
      const int perSliceLines = 16 / (int)nSlices;
      std::vector<uint32_t> qb;
      std::vector<uint64_t> qaddr;
      int made = 0;
      for (int s = 0; s < (int)nSlices && made < 15; s++) {
        for (int k = 0; k < perSliceLines && made < 15; k++) {
          const int row = baseLine / 16 + (s & 1);
          const int line = row * 16 + s + k * (int)nSlices;
          const uint64_t a = (uint64_t)line * 64ull;
          initLine(a, 0x9300u + (uint32_t)made * 0x40u);
          qaddr.push_back(a);
          qb.push_back(sendRead(a + 4));
          made++;
        }
      }
      bool ok = waitFor(qb, 40000);
      if (ok) {
        for (size_t i = 0; i < qb.size(); i++) {
          const uint32_t want = 0x9300u + (uint32_t)i * 0x40u + 1u;
          if (!resp[qb[i]].got || resp[qb[i]].data[1] != want) ok = false;
        }
      }
      check(ok, qosOn ? "qos-row: data correct (scheduler on)"
                      : "qos-row: data correct (round-robin)");
      const uint64_t c = cycles;  // printed as delta by caller
      return c;
    };
    // Run both policies and compare their completion cycles from phase start.
    auto measure = [&](bool qosOn) -> uint64_t {
      const uint64_t start = cycles;
      runRowBench(qosOn);
      return cycles - start;
    };
    const uint64_t cycRr = measure(false);
    const uint64_t cycQos = measure(true);
    std::printf("qos-row: rr_cycles=%llu qos_cycles=%llu row_penalty=%d\n",
                (unsigned long long)cycRr, (unsigned long long)cycQos,
                memRowPenalty);
    check(cycQos <= cycRr, "qos-row: FR-FCFS does not increase row-miss cycles");
    memRowPenalty = 0;
    resetMemRow();
    qosEnable = false;
    memLatency = MEM_LATENCY;
  }
  } else {
    check(dut->io_stats_maxOutstanding <= 1,
          "A3b serial external port keeps peak outstanding <= 1");
  }

  // ---- randomized request mix vs reference model (--random) -------------
  // Deterministic seeded streams of reads, partial/full writes and atomics
  // across 16 lines spanning every slice/bank, with periodic flush and
  // invalidate; every response and the final backing store must match the
  // sequential reference model. Off by default so the checked-in serial unit
  // bench cycle/counter evidence stays unchanged.
  if (runRandom) {
    const uint64_t RBASE = 0x20000ull;
    const int RLINES = 16;
    std::vector<std::array<uint32_t, 16>> refLines(RLINES);
    uint32_t rng = 0x12345678u;
    auto nextRand = [&]() -> uint32_t {
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
      return rng;
    };
    for (int l = 0; l < RLINES; l++) {
      for (int w = 0; w < 16; w++) refLines[l][w] = nextRand();
      mem[(RBASE + (uint64_t)l * 64ull) & ~63ull] = refLines[l];
    }
    // Warm all lines (two <=8-id bursts so 4-bit request ids never wrap)
    // so random writes are hits and stay resident.
    bool randOk = true;
    for (int base = 0; base < RLINES; base += 8) {
      newPhase();
      std::vector<uint32_t> warmIds;
      for (int l = base; l < base + 8; l++)
        warmIds.push_back(sendRead(RBASE + (uint64_t)l * 64ull + 4));
      if (!waitFor(warmIds, 60000)) randOk = false;
    }
    std::vector<bool> cached(RLINES, true);
    struct ExpResp {
      uint32_t id;
      int kind;  // 0 full line, 1 atomic old word
      int line;
      std::array<uint32_t, 16> lineData;
      uint32_t word;
    };
    for (int round = 0; round < 32 && randOk; round++) {
      newPhase();
      std::vector<uint32_t> ids;
      std::vector<ExpResp> exps;
      const int n = 1 + (int)(nextRand() % 12u);
      for (int j = 0; j < n; j++) {
        const int l = (int)(nextRand() % (uint32_t)RLINES);
        const int w = (int)(nextRand() % 16u);
        const uint64_t base = RBASE + (uint64_t)l * 64ull;
        const uint64_t addr = base + (uint64_t)w * 4ull;
        const int pick = (int)(nextRand() % 10u);
        ExpResp e{};
        e.line = l;
        if (pick < 4) {
          e.kind = 0;
          e.lineData = refLines[l];
          cached[l] = true;  // a read fills/keeps the line resident
          e.id = sendRead(addr);
        } else if (pick < 8) {
          std::array<uint32_t, 16> wd{};
          for (int i = 0; i < 16; i++) wd[i] = nextRand();
          uint64_t strb = (uint64_t)nextRand() |
            ((uint64_t)(nextRand() & 0xffffu) << 32);
          if (strb == 0) strb = ~0ull;
          for (int b = 0; b < 64; b++) {
            if (!((strb >> b) & 1ull)) continue;
            const uint8_t val = (uint8_t)((wd[b / 4] >> (8 * (b % 4))) & 0xffu);
            uint32_t &word = refLines[l][b / 4];
            const int sh = 8 * (b % 4);
            word = (word & ~(0xffu << sh)) | ((uint32_t)val << sh);
          }
          if (cached[l]) {
            e.kind = 0;
            e.lineData = refLines[l];
          } else {
            e.kind = 2;  // write-through miss returns zero data, no allocate
            e.lineData.fill(0);
          }
          e.id = sendWrite(base, wd, strb);
        } else {
          const uint32_t ops[5] = {0, 3, 4, 5, 6};
          const uint32_t op = ops[nextRand() % 5u];
          const uint32_t operand = nextRand();
          const uint32_t oldv = refLines[l][w];
          uint32_t newv = oldv;
          switch (op) {
            case 0: newv = oldv + operand; break;
            case 3: newv = oldv & operand; break;
            case 4: newv = oldv | operand; break;
            case 5: newv = oldv ^ operand; break;
            case 6: newv = operand; break;
            default: break;
          }
          refLines[l][w] = newv;
          cached[l] = false;  // atomic RMW invalidates a cached line
          e.kind = 1;
          e.word = oldv;
          e.id = sendAtomic(addr, op, operand);
        }
        if (std::getenv("L2_TB_DEBUG"))
          std::printf("[rand-op] r%d l%d w%d pick%d id%u kind%d\n",
                      round, l, w, pick, e.id, e.kind);
        ids.push_back(e.id);
        exps.push_back(e);
      }
      if (!waitFor(ids, 100000)) {
        if (std::getenv("L2_TB_DEBUG"))
          std::printf("[rand] round %d waitFor timeout\n", round);
        randOk = false; break;
      }
      for (const auto &e : exps) {
        const Resp &r = resp[e.id];
        if (!r.got) {
          if (std::getenv("L2_TB_DEBUG"))
            std::printf("[rand] round %d id %u missing\n", round, e.id);
          randOk = false; break;
        }
        if (e.kind == 1) {
          if (r.data[0] != e.word) {
            if (std::getenv("L2_TB_DEBUG"))
              std::printf("[rand] round %d id %u ATOM got %08x want %08x\n",
                          round, e.id, r.data[0], e.word);
            randOk = false;
          }
        } else {
          if (r.data != e.lineData) {
            if (std::getenv("L2_TB_DEBUG")) {
              std::printf("[rand] round %d id %u LINE got[0]=%08x want[0]=%08x\n",
                          round, e.id, r.data[0], e.lineData[0]);
              for (int i = 0; i < 16; i++)
                if (r.data[i] != e.lineData[i])
                  std::printf("  w%d got=%08x want=%08x\n", i, r.data[i], e.lineData[i]);
            }
            randOk = false;
          }
        }
      }
      if ((round % 8) == 7) {
        doFlush();
        for (int l = 0; l < RLINES; l++)
          if (lineOf(RBASE + (uint64_t)l * 64ull) != refLines[l]) {
            if (std::getenv("L2_TB_DEBUG")) {
              auto gl = lineOf(RBASE + (uint64_t)l * 64ull);
              for (int i = 0; i < 16; i++)
                if (gl[i] != refLines[l][i])
                  std::printf("[rand] round %d flush line %d w%d got=%08x want=%08x\n",
                              round, l, i, gl[i], refLines[l][i]);
            }
            randOk = false;
          }
        if ((round % 16) == 15) {
          invPulse = true;
          step();
          invPulse = false;
          idle(8);
          for (int l = 0; l < RLINES; l++) cached[l] = false;
        }
      }
    }
    doFlush();
    for (int l = 0; l < RLINES; l++)
      if (lineOf(RBASE + (uint64_t)l * 64ull) != refLines[l]) randOk = false;
    check(randOk,
          "randomized read/write/atomic mix matches the reference model");
  }


  // ---- G4.2f cache-policy hints (opt-in --policy) ----------------------
  // Default behavior is untouched; these phases drive the real policy input
  // and prove measurable allocation/eviction changes against the default.
  if (runPolicy) {
    waitScrubIdle();
    invPulse = true; step(); invPulse = false; idle(8);
    {
      // No-allocate/write-through: repeated reads always bypass, never
      // allocate an MSHR/tag/data line and never evict.
      newPhase();
      const uint64_t NP = 0x90000ull;  // set 0, unique high tag
      initLine(NP, 0x1100);
      l2Policy = 2; step();
      const uint32_t hits0 = dut->io_stats_readHits;
      const uint32_t misses0 = dut->io_stats_readMisses;
      const uint32_t mshr0 = dut->io_stats_mshrAllocs;
      const uint32_t evict0 = dut->io_stats_evictions;
      const uint32_t bypass0 = dut->io_stats_policyBypass;
      const uint32_t rid1 = sendRead(NP + 4);
      check(waitFor({rid1}), "policy: no-allocate cold read completes");
      check(resp[rid1].got && resp[rid1].data[1] == 0x1101u,
            "policy: no-allocate returns the backing line");
      const uint32_t rid2 = sendRead(NP + 4);
      check(waitFor({rid2}), "policy: no-allocate repeat read completes");
      check(resp[rid2].got && resp[rid2].data[1] == 0x1101u,
            "policy: no-allocate repeat read data matches");
      check(dut->io_stats_policyBypass == bypass0 + 2,
            "policy: two no-allocate reads counted as bypass fills");
      check(dut->io_stats_mshrAllocs == mshr0,
            "policy: no-allocate installs no MSHR entry");
      check(dut->io_stats_readHits == hits0,
            "policy: no-allocate repeated read is still a miss");
      check(dut->io_stats_readMisses == misses0 + 2,
            "policy: no-allocate misses increase for every read");
      check(dut->io_stats_evictions == evict0,
            "policy: no-allocate evicts nothing");
      l2Policy = 0; step();
      // A line already resident from default mode still hits when the
      // global policy switches to no-allocate (policy affects allocations,
      // not the hits on lines already present).
      newPhase();
      const uint64_t NPW = 0x90040ull;
      initLine(NPW, 0x1200);
      const uint32_t wr = sendRead(NPW + 4);
      check(waitFor({wr}), "policy: default warm line cached");
      l2Policy = 2; step();
      const uint32_t hits1 = dut->io_stats_readHits;
      const uint32_t bypass1 = dut->io_stats_policyBypass;
      const uint32_t rr = sendRead(NPW + 4);
      check(waitFor({rr}), "policy: resident line read completes under no-allocate");
      check(resp[rr].data[1] == 0x1201u && dut->io_stats_readHits == hits1 + 1 &&
            dut->io_stats_policyBypass == bypass1,
            "policy: resident line hits without a bypass fill");
      l2Policy = 0; step();
    }
    {
      // Streaming/evict-first A/B on two distinct 4-way sets: fill four
      // ways, touch line 0, then fill a fifth line. Default LRU keeps line 0
      // (evicts line 1); evict-first leaves line 0 as the victim.
      auto runEvict = [&](uint64_t base, uint32_t pol, bool wantMiss0,
                          bool &miss0, uint32_t &efDelta) -> bool {
        waitScrubIdle();
        invPulse = true; step(); invPulse = false; idle(8);
        newPhase();
        l2Policy = pol; step();
        bool ok = true;
        for (int k = 0; k < 5; k++)
          initLine(base + (uint64_t)k * 0x1000ull, 0x2000u + (uint32_t)k * 0x100u);
        std::vector<uint32_t> ids;
        for (int k = 0; k < 4; k++)
          ids.push_back(sendRead(base + (uint64_t)k * 0x1000ull + 4));
        if (!waitFor(ids)) ok = false;
        for (int k = 0; k < 4; k++) {
          const uint32_t want = 0x2000u + (uint32_t)k * 0x100u + 1u;
          if (!resp[ids[k]].got || resp[ids[k]].data[1] != want) ok = false;
        }
        const uint32_t hitId = sendRead(base + 4);
        if (!waitFor({hitId}) || resp[hitId].data[1] != 0x2001u) ok = false;
        const uint32_t ef0 = dut->io_stats_policyEvictFirst;
        const uint32_t fill5 = sendRead(base + 4ull * 0x1000ull + 4);
        if (!waitFor({fill5}) || resp[fill5].data[1] != 0x2401u) ok = false;
        const uint32_t missBefore = dut->io_stats_readMisses;
        const uint32_t hitBefore = dut->io_stats_readHits;
        const uint32_t reread = sendRead(base + 4);
        if (!waitFor({reread})) ok = false;
        if (!resp[reread].got || resp[reread].data[1] != 0x2001u) ok = false;
        miss0 = (dut->io_stats_readMisses == missBefore + 1) &&
                (dut->io_stats_readHits == hitBefore);
        if (miss0 != wantMiss0) ok = false;
        efDelta = dut->io_stats_policyEvictFirst - ef0;
        l2Policy = 0; step();
        return ok;
      };
      bool missDef = true, missEf = false;
      uint32_t efDef = 0, efEf = 0;
      check(runEvict(0xD80ull, 0, false, missDef, efDef),
            "policy: default LRU keeps the touched line (hit after 5th fill)");
      check(!missDef, "policy: default 4-way LRU line-0 reread is a hit");
      check(runEvict(0xDC0ull, 1, true, missEf, efEf),
            "policy: evict-first evicts the touched line first");
      check(missEf, "policy: evict-first makes line-0 reread miss");
      check(efEf > 0, "policy: evict-first events counted");
      std::printf("policy: evict-first(default miss=%d ef miss=%d ef_events=%u)\n",
                  missDef ? 1 : 0, missEf ? 1 : 0, efEf);
      l2Policy = 0; step();
    }
  }

  // ---- G4.2f ECC scrub-on-read (opt-in --scrub / --scrub-random) -------
  if (runScrub) {
    waitScrubIdle();
    invPulse = true; step(); invPulse = false; idle(8);
    {
      // Stored fault persistence without scrub, array repair + backing
      // writeback with scrub, no repeated correction after repair.
      newPhase();
      const uint64_t SC = 0xA00ull;  // set 40
      initLine(SC, 0x3300);
      const auto orig = lineOf(SC);
      scrubEnable = false; l2Policy = 0; step();
      const uint32_t warm = sendRead(SC);
      check(waitFor({warm}), "scrub: line warmed with scrub disabled");
      eccInjectValid = true; eccInjectDouble = false; eccInjectAddr = SC;
      eccInjectBit = 5 * 32 + 17;  // word 5, data bit 17
      const uint32_t ce0 = dut->io_stats_eccCorrected;
      const uint32_t sc0 = dut->io_stats_eccScrubsScheduled;
      const uint32_t inj = sendRead(SC);
      check(waitFor({inj}), "scrub: injected single-bit read completes");
      check(resp[inj].data == orig, "scrub: injected read returns corrected data");
      check(dut->io_stats_eccCorrected == ce0 + 1,
            "scrub: injection corrected once");
      check(dut->io_stats_eccScrubsScheduled == sc0,
            "scrub: scrub disabled schedules no writeback");
      eccInjectValid = false;
      const uint32_t ce1 = dut->io_stats_eccCorrected;
      const uint32_t rep = sendRead(SC);
      check(waitFor({rep}), "scrub: repeat read of persisted fault completes");
      check(resp[rep].data == orig &&
            dut->io_stats_eccCorrected == ce1 + 1,
            "scrub: disabled scrub repeats the stored correction");
      // Make the backing-store copy visibly stale before the scrub read.
      std::array<uint32_t, 16> stale{};
      for (int i = 0; i < 16; i++) stale[i] = 0xdead0000u + (uint32_t)i;
      mem[SC & ~63ull] = stale;
      scrubEnable = true; step();
      const uint32_t sched1 = dut->io_stats_eccScrubsScheduled;
      const uint32_t comp1 = dut->io_stats_eccScrubsCompleted;
      const uint32_t rep1 = dut->io_stats_eccScrubArrayRepairs;
      const uint32_t ce2 = dut->io_stats_eccCorrected;
      const uint32_t scb = sendRead(SC);
      check(waitFor({scb}), "scrub: corrected read with scrub enabled completes");
      check(resp[scb].data == orig &&
            dut->io_stats_eccCorrected == ce2 + 1,
            "scrub: corrected data returned before scrub completes");
      check(dut->io_stats_eccScrubsScheduled == sched1 + 1,
            "scrub: single-bit read schedules exactly one scrub");
      check(dut->io_stats_eccScrubArrayRepairs == rep1 + 1,
            "scrub: array codeword repair counted");
      check(waitScrubIdle(), "scrub: bounded scrub completion observed");
      check(dut->io_stats_eccScrubsCompleted == comp1 + 1,
            "scrub: completion counter advances");
      check(lineOf(SC) == orig,
            "scrub: corrected full line written to backing memory");
      const uint32_t ce3 = dut->io_stats_eccCorrected;
      const uint32_t post = sendRead(SC);
      check(waitFor({post}), "scrub: post-scrub read completes");
      check(resp[post].data == orig &&
            dut->io_stats_eccCorrected == ce3,
            "scrub: no repeated correction after array repair");
      check(lineOf(SC) == orig, "scrub: backing line stays corrected");
    }
    {
      // Dirty line: partial store dirties sector 0, injected single-bit
      // error in sector 1 is corrected, scrub writes the full corrected line
      // (all 64 bytes) and clears dirty so flush has nothing left to write.
      newPhase();
      const uint64_t SD = 0xA40ull;  // set 41
      initLine(SD, 0x3400);
      const auto orig = lineOf(SD);
      const uint32_t warm = sendRead(SD);
      check(waitFor({warm}), "scrub-dirty: line cached");
      std::array<uint32_t, 16> part{};
      part[0] = 0x12345678u;
      const uint32_t pw = sendWrite(SD, part, 0xfull);
      check(waitFor({pw}), "scrub-dirty: sector-0 store completes");
      auto wantLine = orig;
      wantLine[0] = 0x12345678u;
      eccInjectValid = true; eccInjectDouble = false; eccInjectAddr = SD;
      eccInjectBit = 9 * 32 + 7;  // word 9 (sector 1), data bit 7
      const uint32_t mb0 = dut->io_stats_memWriteBytes;
      const uint32_t rdid = sendRead(SD);
      check(waitFor({rdid}), "scrub-dirty: corrected read completes");
      check(resp[rdid].data == wantLine,
            "scrub-dirty: corrected read merges dirty and corrected sectors");
      eccInjectValid = false;
      check(waitScrubIdle(), "scrub-dirty: scrub writeback completes");
      check(dut->io_stats_memWriteBytes == mb0 + 64,
            "scrub-dirty: scrub writes the full 64-byte corrected line");
      check(lineOf(SD) == wantLine,
            "scrub-dirty: backing has both dirty and corrected sectors");
      const uint32_t mbAfter = dut->io_stats_memWriteBytes;
      doFlush();
      check(dut->io_stats_memWriteBytes == mbAfter,
            "scrub-dirty: flush finds the scrubbed line clean");
    }
    {
      // Concurrent later write must not be clobbered by the older scrub
      // writeback (FIFO memory-transaction order).
      newPhase();
      const uint64_t SW = 0xA80ull;  // set 42
      initLine(SW, 0x3500);
      const uint32_t warm = sendRead(SW);
      check(waitFor({warm}), "scrub-write: line cached");
      eccInjectValid = true; eccInjectDouble = false; eccInjectAddr = SW;
      eccInjectBit = 1 * 32 + 4;
      std::array<uint32_t, 16> nline{};
      for (int i = 0; i < 16; i++) nline[i] = 0x51510000u + (uint32_t)i;
      const uint32_t rd = sendRead(SW);
      const uint32_t wr = sendWrite(SW, nline, ~0ull);
      check(waitFor({rd, wr}), "scrub-write: corrected read and write complete");
      eccInjectValid = false;
      check(resp[rd].data[0] == 0x3500u,
            "scrub-write: corrected read saw the old line");
      check(waitScrubIdle(), "scrub-write: scrub completes");
      doFlush();
      check(lineOf(SW) == nline,
            "scrub-write: later write survives the older scrub writeback");
    }
    {
      // Atomic after corrected read observes the corrected backing word
      // (scrub is ordered before the uncached RMW in the memory queue).
      newPhase();
      const uint64_t SA = 0xAC0ull;  // set 43
      initLine(SA, 0x3600);
      const uint32_t warm = sendRead(SA);
      check(waitFor({warm}), "scrub-atomic: line cached");
      eccInjectValid = true; eccInjectDouble = false; eccInjectAddr = SA;
      eccInjectBit = 3 * 32 + 10;  // word 3, data bit 10
      const uint32_t rd = sendRead(SA);
      check(waitFor({rd}), "scrub-atomic: corrected read completes");
      eccInjectValid = false;
      check(resp[rd].data[3] == 0x3603u,
            "scrub-atomic: corrected word returned");
      const uint32_t at = sendAtomic(SA + 12, 0 /*ADD*/, 7);
      check(waitFor({at}), "scrub-atomic: atomic RMW completes");
      check(waitScrubIdle(), "scrub-atomic: scrub completes");
      check(resp[at].got && resp[at].data[0] == 0x3603u,
            "scrub-atomic: RMW sees the corrected old word");
      check(wordOf(SA + 12) == 0x3603u + 7u && wordOf(SA) == 0x3600u &&
            wordOf(SA + 32) == 0x3608u,
            "scrub-atomic: backing store has corrected updated line");
    }
    {
      // Eviction after scrub: fill the same 4-way set after the corrected
      // read; the evicted corrected line remains correct in backing store.
      newPhase();
      const uint64_t SE = 0xB00ull;  // set 44
      initLine(SE, 0x3700);
      const auto orig = lineOf(SE);
      const uint32_t warm = sendRead(SE);
      check(waitFor({warm}), "scrub-evict: line cached");
      eccInjectValid = true; eccInjectDouble = false; eccInjectAddr = SE;
      eccInjectBit = 15 * 32 + 21;
      const uint32_t rd = sendRead(SE);
      check(waitFor({rd}), "scrub-evict: corrected read completes");
      eccInjectValid = false;
      const uint32_t ev0 = dut->io_stats_evictions;
      std::vector<uint32_t> fills;
      for (int k = 1; k <= 4; k++) {
        const uint64_t a = SE + (uint64_t)k * 0x1000ull;
        initLine(a, 0x3800u + (uint32_t)k * 0x100u);
        fills.push_back(sendRead(a + 4));
      }
      check(waitFor(fills), "scrub-evict: replacement lines fill");
      check(waitScrubIdle(), "scrub-evict: scrub drain completes");
      check(dut->io_stats_evictions >= ev0 + 1,
            "scrub-evict: same-set fills evict a line");
      check(lineOf(SE) == orig,
            "scrub-evict: evicted corrected line is correct in backing store");
      newPhase();
      const uint32_t rr = sendRead(SE + 4);
      check(waitFor({rr}), "scrub-evict: reread completes");
      check(resp[rr].data == orig,
            "scrub-evict: refetched line data is correct (no stale data)");
    }
    {
      // Uncorrectable double-bit error is still dropped/reported loudly and
      // never schedules a scrub writeback.
      newPhase();
      const uint64_t SB = 0xB40ull;  // set 45
      initLine(SB, 0x3900);
      const uint32_t warm = sendRead(SB);
      check(waitFor({warm}), "scrub-double: line cached");
      eccInjectValid = true; eccInjectDouble = true; eccInjectAddr = SB;
      eccInjectBit = 2 * 32 + 13;
      const uint32_t corr0 = dut->io_stats_eccCorrected;
      const uint32_t unc0 = dut->io_stats_eccUncorrected;
      const uint32_t sched0 = dut->io_stats_eccScrubsScheduled;
      const uint32_t comp0 = dut->io_stats_eccScrubsCompleted;
      const uint32_t bid = sendRead(SB);
      check(waitFor({bid}), "scrub-double: injected read completes");
      check(dut->io_stats_eccCorrected == corr0,
            "scrub-double: double-bit is not counted as corrected");
      check(dut->io_stats_eccUncorrected == unc0 + 1,
            "scrub-double: uncorrectable error counted");
      check((dut->io_stats_eccFault & 1u) != 0,
            "scrub-double: sticky ECC fault set");
      bool zero = true;
      for (int i = 0; i < 16; i++) if (resp[bid].data[i] != 0) zero = false;
      check(zero, "scrub-double: read fails closed with zero data");
      check(dut->io_stats_eccScrubsScheduled == sched0 &&
            dut->io_stats_eccScrubsCompleted == comp0,
            "scrub-double: no scrub scheduled for uncorrectable error");
      eccClearPulse = true; step();
      eccInjectValid = false;
      newPhase();
      const uint32_t rid = sendRead(SB);
      check(waitFor({rid}), "scrub-double: clean refill completes");
      check(resp[rid].data[0] == 0x3900u,
            "scrub-double: refetched line is clean and correct");
    }
    {
      // Injected scrub-fault path: corrected response and array repair are
      // kept, sticky scrub fault/counter are raised, pending drains, and a
      // subsequent read needs no repeat correction.
      newPhase();
      const uint64_t SF = 0xB80ull;  // set 46
      initLine(SF, 0x3A00);
      const auto orig = lineOf(SF);
      const uint32_t warm = sendRead(SF);
      check(waitFor({warm}), "scrub-fault: line cached");
      scrubFaultInject = true; step();
      const uint32_t sf0 = dut->io_stats_eccScrubFaults;
      const uint32_t sc0 = dut->io_stats_eccScrubsScheduled;
      const uint32_t cd0 = dut->io_stats_eccScrubsCompleted;
      const uint32_t ce0 = dut->io_stats_eccCorrected;
      eccInjectValid = true; eccInjectDouble = false; eccInjectAddr = SF;
      eccInjectBit = 6 * 32 + 1;
      const uint32_t rd = sendRead(SF);
      check(waitFor({rd}), "scrub-fault: corrected read completes");
      eccInjectValid = false;
      check(resp[rd].data == orig &&
            dut->io_stats_eccCorrected == ce0 + 1,
            "scrub-fault: corrected data still returned");
      check(waitScrubIdle(), "scrub-fault: bounded drain completes");
      check(dut->io_stats_eccScrubsScheduled == sc0 + 1 &&
            dut->io_stats_eccScrubFaults == sf0 + 1 &&
            dut->io_stats_eccScrubsCompleted == cd0,
            "scrub-fault: scheduled/fault counters and no false completion");
      check((dut->io_stats_eccScrubFault & 1u) != 0,
            "scrub-fault: sticky scrub fault set");
      scrubFaultInject = false; step();
      const uint32_t ce1 = dut->io_stats_eccCorrected;
      const uint32_t post = sendRead(SF);
      check(waitFor({post}), "scrub-fault: post-fault read completes");
      check(resp[post].data == orig &&
            dut->io_stats_eccCorrected == ce1,
            "scrub-fault: repaired array avoids repeat correction");
      scrubClearPulse = true; step();
      check((dut->io_stats_eccScrubFault & 1u) == 0,
            "scrub-fault: clear pulse drops the sticky fault");
    }
    if (runScrubRandom) {
      // Seeded randomized 1-bit/2-bit injection across words/sectors with
      // periodic line rewrites, flush and clean refills; each corrected read
      // must repair the array, write the full corrected line back and avoid
      // repeated correction, while double-bit errors contain and refill.
      newPhase();
      invPulse = true; step(); invPulse = false; idle(8);
      const uint64_t RB = 0x30000ull;  // 8 lines across slices/sets
      const int NL = 8;
      std::vector<std::array<uint32_t, 16>> refLines(NL);
      uint32_t rng = 0x9e3779b9u;
      auto nextRand = [&]() -> uint32_t {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
      };
      for (int l = 0; l < NL; l++) {
        for (int w = 0; w < 16; w++) refLines[l][w] = nextRand();
        mem[(RB + (uint64_t)l * 64ull) & ~63ull] = refLines[l];
      }
      bool ok = true;
      for (int round = 0; round < 24 && ok; round++) {
        // Occasionally rewrite a line and flush so backing matches reference.
        if ((nextRand() % 4u) == 0) {
          const int wl = (int)(nextRand() % (uint32_t)NL);
          std::array<uint32_t, 16> wdata{};
          for (int i = 0; i < 16; i++) wdata[i] = nextRand();
          const uint32_t wr = sendWrite(RB + (uint64_t)wl * 64ull, wdata, ~0ull);
          if (!waitFor({wr})) { ok = false; break; }
          refLines[wl] = wdata;
          doFlush();
        }
        const int l = (int)(nextRand() % (uint32_t)NL);
        const int word = (int)(nextRand() % 16u);
        const int dbit = (int)(nextRand() % 32u);
        const bool dbl = (nextRand() % 3u) == 0;
        const uint64_t base = RB + (uint64_t)l * 64ull;
        newPhase();
        const uint32_t cold = sendRead(base + (uint64_t)word * 4ull);
        if (!waitFor({cold})) { ok = false; break; }
        if (!resp[cold].got || resp[cold].data != refLines[l]) { ok = false; break; }
        eccInjectValid = true;
        eccInjectDouble = dbl;
        eccInjectAddr = base;
        eccInjectBit = (uint32_t)(word * 32 + dbit);
        const uint32_t corr0 = dut->io_stats_eccCorrected;
        const uint32_t unc0 = dut->io_stats_eccUncorrected;
        const uint32_t sc0 = dut->io_stats_eccScrubsScheduled;
        const uint32_t cd0 = dut->io_stats_eccScrubsCompleted;
        const uint32_t rid = sendRead(base + (uint64_t)word * 4ull);
        if (!waitFor({rid})) { ok = false; break; }
        eccInjectValid = false;
        if (!dbl) {
          if (resp[rid].data != refLines[l]) { ok = false; break; }
          if (dut->io_stats_eccCorrected != corr0 + 1) { ok = false; break; }
          if (!waitScrubIdle()) { ok = false; break; }
          if (dut->io_stats_eccScrubsScheduled != sc0 + 1 ||
              dut->io_stats_eccScrubsCompleted != cd0 + 1) { ok = false; break; }
          if (lineOf(base) != refLines[l]) { ok = false; break; }
          const uint32_t ce1 = dut->io_stats_eccCorrected;
          newPhase();
          const uint32_t warm2 = sendRead(base + (uint64_t)word * 4ull);
          if (!waitFor({warm2})) { ok = false; break; }
          if (resp[warm2].data != refLines[l] ||
              dut->io_stats_eccCorrected != ce1) { ok = false; break; }
          if (lineOf(base) != refLines[l]) { ok = false; break; }
        } else {
          bool zero = true;
          for (int i = 0; i < 16; i++) if (resp[rid].data[i] != 0) zero = false;
          if (!zero) { ok = false; break; }
          if (dut->io_stats_eccUncorrected <= unc0) { ok = false; break; }
          if (dut->io_stats_eccScrubsScheduled != sc0 ||
              dut->io_stats_eccScrubsCompleted != cd0) { ok = false; break; }
          eccClearPulse = true; step();
          newPhase();
          const uint32_t refill = sendRead(base + (uint64_t)word * 4ull);
          if (!waitFor({refill})) { ok = false; break; }
          if (!resp[refill].got || resp[refill].data != refLines[l]) {
            ok = false; break;
          }
        }
      }
      check(ok, "scrub-random: 24 seeded 1-bit/2-bit injections across words/sectors");
      check(dut->io_stats_eccScrubFault == 0,
            "scrub-random: no unexpected scrub fault");
    }
    scrubEnable = false; l2Policy = 0; step();
  }

  // Per-slice counters must add up to the cache-wide counters across all 16
  // slots (slots above L2_SLICES stay zero).
  const auto sReqV = SLICE16(sliceRequests);
  const auto sHitV = SLICE16(sliceHits);
  const auto sMissV = SLICE16(sliceMisses);
  const auto sFillV = SLICE16(sliceFills);
  const auto sEvictV = SLICE16(sliceEvictions);
  const auto sRespV = SLICE16(sliceRespCycles);
  const auto sMaxV = SLICE16(sliceMaxOutstanding);
  check(sum16(sReqV) == dut->io_stats_requests,
        "slices: request counters sum to the global count");
  check(sum16(sHitV) == dut->io_stats_readHits + dut->io_stats_writeHits,
        "slices: hit counters sum to read+write hits");
  check(sum16(sMissV) == dut->io_stats_readMisses + dut->io_stats_writeMisses,
        "slices: miss counters sum to read+write misses");
  check(sum16(sFillV) == dut->io_stats_mshrAllocs,
        "slices: fill counters sum to MSHR allocations");
  check(sum16(sEvictV) == dut->io_stats_evictions,
        "slices: eviction counters sum to the global count");
  check(sum16(sRespV) == dut->io_stats_respCycles,
        "A3b: per-slice response cycles sum to the global count");
  const uint32_t pipeCap = pipe ? pipeDepth : 1;
  bool sliceMaxOk = true;
  for (uint32_t i = 0; i < 16; i++) {
    if (sMaxV[i] > pipeCap) sliceMaxOk = false;
    if ((uint32_t)nSlices <= i && sMaxV[i] != 0) sliceMaxOk = false;
  }
  check(sliceMaxOk,
        "A3b: per-slice peak outstanding never exceeds depth/unused slots 0");


  std::printf(
      "l2-tb summary: cycles=%llu reads=%u hits=%u misses=%u wb=%u "
      "mshr_alloc=%u merge=%u full=%u hum=%u evict=%u atom=%u "
      "coh_w=%u coh_hit=%u coh_wb=%u coh_inv=%u "
      "sector_wb=%u sector_partial=%u ecc_corr=%u ecc_unc=%u ecc_fault=%u "
      "comp_sect=%u comp_line=%u decomp=%u comp_avoid_w=%u comp_avoid_r=%u "
      "slices=%u slice_req=%u/%u/%u/%u "
      "pipe=%u depth=%u max_out=%u busy=%u resp_cyc=%u resp_n=%u "
      "conflict=%u depth_stall=%u "
      "policy_ef=%u policy_bypass=%u scrub_sched=%u scrub_done=%u "
      "scrub_rep=%u scrub_fault=%u\n",
      (unsigned long long)cycles, dut->io_stats_reads,
      dut->io_stats_readHits, dut->io_stats_readMisses,
      dut->io_stats_writebacks, dut->io_stats_mshrAllocs,
      dut->io_stats_mshrMerges, dut->io_stats_mshrFull,
      dut->io_stats_hitUnderMiss, dut->io_stats_evictions,
      dut->io_stats_atomics, dut->io_stats_cohWrites,
      dut->io_stats_cohHits, dut->io_stats_cohWritebacks,
      dut->io_stats_cohInvalidations, dut->io_stats_sectorWritebacks,
      dut->io_stats_sectorPartialWrites, dut->io_stats_eccCorrected,
      dut->io_stats_eccUncorrected, dut->io_stats_eccFault,
      dut->io_stats_compSectors, dut->io_stats_compLines,
      dut->io_stats_compDecompressions, dut->io_stats_compAvoidedWrites,
      dut->io_stats_compAvoidedReads, dut->io_stats_slices,
      dut->io_stats_sliceRequests_0, dut->io_stats_sliceRequests_1,
      dut->io_stats_sliceRequests_2, dut->io_stats_sliceRequests_3,
      dut->io_stats_pipeEnabled, dut->io_stats_pipeDepth,
      dut->io_stats_maxOutstanding, dut->io_stats_busyCycles,
      dut->io_stats_respCycles, dut->io_stats_respCount,
      dut->io_stats_conflictStalls, dut->io_stats_depthStalls,
      dut->io_stats_policyEvictFirst, dut->io_stats_policyBypass,
      dut->io_stats_eccScrubsScheduled, dut->io_stats_eccScrubsCompleted,
      dut->io_stats_eccScrubArrayRepairs, dut->io_stats_eccScrubFaults);

  if (failures) {
    std::printf("FAIL l2 unit testbench: %d check(s) failed\n", failures);
    delete dut;
    return 1;
  }
  std::printf("PASS l2 unit testbench: associativity, MSHR merge/full, "
              "hit-under-miss, writeback/flush/invalidate, coherent host "
              "writes, atomics, zero/constant compression and per-slice "
              "counters\n");
  delete dut;
  return 0;
}
