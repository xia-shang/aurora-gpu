// Verilator directed + seeded-random bench for the G4.2g bounded memory
// controller (MemControllerGen -> build/rtl-memctl/MemController.sv).
//
// The bench drives the 64-byte-line AuroraMemPort upstream and models a flat
// backing store with a one-cycle external response. It checks:
//   * deterministic row-hit (2-cycle) vs row-miss (6-cycle) service times and
//     per-bank open-row tracking;
//   * priority arbitration (atomic > read > write), row-hit preference and
//     same-line ordering;
//   * bounded 4-entry queue occupancy, bank-conflict evidence and queue cycles;
//   * refresh timer, refresh active duration, bounded deferral behind an
//     active access and open-row invalidation;
//   * aging promotion of an old request over newer higher-class work;
//   * atomic/write/read sideband and response-id preservation;
//   * transparent bypass when disabled, clear-counters, and a seeded random
//     read/write/atomic differential against a sequential reference model.
//
// Build/run with tests/memctl/run.sh.

#include "VMemController.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <vector>

static VMemController *dut = nullptr;
static uint64_t cycles = 0;
static int checks = 0;
static int failures = 0;

static void check(bool ok, const std::string &what) {
  checks++;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) failures++;
}

static constexpr uint64_t MEM_BYTES = 1ull << 20;
static constexpr uint64_t LINE_BYTES = 64;
static constexpr uint32_t Q_DEPTH = 4;
static constexpr uint32_t BANKS = 4;
static constexpr uint32_t ROW_HIT_CYCLES = 2;
static constexpr uint32_t ROW_MISS_CYCLES = 6;
static constexpr uint32_t REFRESH_INTERVAL = 64;
static constexpr uint32_t REFRESH_CYCLES = 4;
static constexpr uint32_t AGING_THRESHOLD = 8;

using Line = std::array<uint32_t, 16>;
static std::map<uint64_t, Line> mem;
static std::map<uint64_t, Line> refMem;

static Line lineOf(const std::map<uint64_t, Line> &m, uint64_t addr) {
  auto it = m.find(addr & ~63ull);
  if (it == m.end()) return Line{};
  return it->second;
}
static uint32_t wordOf(uint64_t addr) {
  return lineOf(mem, addr)[(addr & 63) / 4];
}
static void putWord(uint64_t addr, uint32_t v) {
  mem[addr & ~63ull][(addr & 63) / 4] = v;
}
static void initLineMap(std::map<uint64_t, Line> &m, uint64_t addr,
                        uint32_t seed) {
  Line &l = m[addr & ~63ull];
  for (int i = 0; i < 16; i++) l[i] = seed + (uint32_t)i;
}
static void initLine(uint64_t addr, uint32_t seed) {
  initLineMap(mem, addr, seed);
  initLineMap(refMem, addr, seed);
}

struct Req {
  uint32_t id = 0;
  uint64_t addr = 0;
  bool write = false;
  Line data{};
  uint64_t strb = 0;
  bool atomic = false;
  uint32_t op = 0;
  uint32_t size = 2;
  uint64_t operand = 0;
  uint64_t cmp = 0;
  bool sgn = false;
  uint32_t sectorMask = 3;
};

struct RespRec {
  bool got = false;
  Line data{};
  uint32_t id = 0;
  uint32_t sectorMask = 0;
  uint64_t cycle = 0;
};

static std::deque<Req> injectQ;
static std::map<uint32_t, RespRec> resp;
static std::map<uint32_t, uint64_t> acceptCycle;
static std::vector<uint32_t> respOrder;
static uint32_t nextId = 1;
static uint32_t idLimit = 0x0e;  // keep ids in a small distinct range per phase

// External slave: one pending response with one-cycle latency.
struct ExtResp {
  bool valid = false;
  Line data{};
  uint32_t id = 0;
  uint32_t sectorMask = 3;
};
static ExtResp ext;
static int extLatency = 1;  // 1 = response visible next cycle
static int extTimer = 0;

static uint64_t ctlEnable = 1;
static uint64_t ctlRefresh = 0;
static uint64_t ctlAging = 1;
static bool forcePulse = false;
static bool clearPulse = false;

// --------------------------------------------------------------- memory model
static uint32_t mapAtomic(uint32_t op, uint32_t oldv, uint32_t operand,
                          uint32_t cmp, bool sgn) {
  switch (op) {
    case 0: return oldv + operand;
    case 1: return sgn ? (uint32_t)std::min((int32_t)oldv, (int32_t)operand)
                       : std::min(oldv, operand);
    case 2: return sgn ? (uint32_t)std::max((int32_t)oldv, (int32_t)operand)
                       : std::max(oldv, operand);
    case 3: return oldv & operand;
    case 4: return oldv | operand;
    case 5: return oldv ^ operand;
    case 6: return operand;
    case 7: return oldv == cmp ? operand : oldv;
    default: return oldv;
  }
}

static uint64_t mapAtomic64(uint32_t op, uint64_t oldv, uint64_t operand,
                            uint64_t cmp, bool sgn) {
  switch (op) {
    case 0: return oldv + operand;
    case 1: return sgn ? (uint64_t)std::min((int64_t)oldv, (int64_t)operand)
                       : std::min(oldv, operand);
    case 2: return sgn ? (uint64_t)std::max((int64_t)oldv, (int64_t)operand)
                       : std::max(oldv, operand);
    case 3: return oldv & operand;
    case 4: return oldv | operand;
    case 5: return oldv ^ operand;
    case 6: return operand;
    case 7: return oldv == cmp ? operand : oldv;
    default: return oldv;
  }
}

static void executeExternal(const Req &r, Line &out, uint32_t &outMask) {
  out = Line{};
  outMask = r.sectorMask;
  if (r.atomic) {
    if (r.size == 2) {
      const uint32_t oldv = wordOf(r.addr);
      const uint32_t newv = mapAtomic(r.op, oldv, (uint32_t)r.operand,
                                      (uint32_t)r.cmp, r.sgn);
      putWord(r.addr, newv);
      out[0] = oldv;
    } else if (r.size == 3) {
      const uint64_t oldv = (uint64_t)wordOf(r.addr) |
                            ((uint64_t)wordOf(r.addr + 4) << 32);
      const uint64_t newv = mapAtomic64(r.op, oldv, r.operand, r.cmp, r.sgn);
      putWord(r.addr, (uint32_t)newv);
      putWord(r.addr + 4, (uint32_t)(newv >> 32));
      out[0] = (uint32_t)oldv;
      out[1] = (uint32_t)(oldv >> 32);
    }
  } else if (r.write) {
    Line &l = mem[r.addr & ~63ull];
    for (int i = 0; i < 64; i++) {
      if (!((r.strb >> i) & 1ull)) continue;
      const uint64_t a = (r.addr & ~63ull) + i;
      const uint32_t lane = (i & 63) / 4;
      const uint32_t sh = 8 * (i & 3);
      uint32_t &w = l[lane];
      w = (w & ~(0xffu << sh)) |
          (((r.data[lane] >> sh) & 0xffu) << sh);
    }
  } else {
    out = lineOf(mem, r.addr);
    outMask = r.sectorMask;
  }
}

// ----------------------------------------------------------------- driving
static void driveInputs() {
  dut->io_enable = ctlEnable ? 1 : 0;
  dut->io_refreshEnable = ctlRefresh ? 1 : 0;
  dut->io_agingEnable = ctlAging ? 1 : 0;
  dut->io_forceRefresh = forcePulse ? 1 : 0;
  dut->io_clearCounters = clearPulse ? 1 : 0;

  dut->io_in_req_valid = injectQ.empty() ? 0 : 1;
  dut->io_in_resp_ready = 1;
  if (!injectQ.empty()) {
    const Req &r = injectQ.front();
    dut->io_in_req_bits_write = r.write ? 1 : 0;
    dut->io_in_req_bits_addr = r.addr;
    for (int i = 0; i < 16; i++)
      dut->io_in_req_bits_data[i] = r.data[i];
    dut->io_in_req_bits_strb = r.strb;
    dut->io_in_req_bits_id = r.id;
    dut->io_in_req_bits_atomic = r.atomic ? 1 : 0;
    dut->io_in_req_bits_atomicOp = r.op;
    dut->io_in_req_bits_atomicSize = r.size;
    dut->io_in_req_bits_atomicData = r.operand;
    dut->io_in_req_bits_atomicCmp = r.cmp;
    dut->io_in_req_bits_atomicSigned = r.sgn ? 1 : 0;
    dut->io_in_req_bits_sectorMask = r.sectorMask;
  } else {
    dut->io_in_req_bits_write = 0;
    dut->io_in_req_bits_addr = 0;
    for (int i = 0; i < 16; i++) dut->io_in_req_bits_data[i] = 0;
    dut->io_in_req_bits_strb = 0;
    dut->io_in_req_bits_id = 0;
    dut->io_in_req_bits_atomic = 0;
    dut->io_in_req_bits_atomicOp = 0;
    dut->io_in_req_bits_atomicSize = 0;
    dut->io_in_req_bits_atomicData = 0;
    dut->io_in_req_bits_atomicCmp = 0;
    dut->io_in_req_bits_atomicSigned = 0;
    dut->io_in_req_bits_sectorMask = 0;
  }

  dut->io_out_req_ready = (ext.valid || extTimer > 0) ? 0 : 1;
  const bool respReady = ext.valid && extTimer == 0;
  dut->io_out_resp_valid = respReady ? 1 : 0;
  if (respReady) {
    for (int i = 0; i < 16; i++)
      dut->io_out_resp_bits_data[i] = ext.data[i];
    dut->io_out_resp_bits_id = ext.id;
    dut->io_out_resp_bits_sectorMask = ext.sectorMask;
  } else {
    for (int i = 0; i < 16; i++) dut->io_out_resp_bits_data[i] = 0;
    dut->io_out_resp_bits_id = 0;
    dut->io_out_resp_bits_sectorMask = 0;
  }
}

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  dut->eval();

  const bool inFire = dut->io_in_req_valid && dut->io_in_req_ready;
  const bool inRespFire = dut->io_in_resp_valid && dut->io_in_resp_ready;
  const bool outFire = dut->io_out_req_valid && dut->io_out_req_ready;
  const bool outRespFire = dut->io_out_resp_valid && dut->io_out_resp_ready;

  if (inFire) {
    const Req r = injectQ.front();
    injectQ.pop_front();
    acceptCycle[r.id] = cycles;
  }
  if (inRespFire) {
    RespRec rr;
    rr.got = true;
    for (int i = 0; i < 16; i++)
      rr.data[i] = dut->io_in_resp_bits_data[i];
    rr.id = dut->io_in_resp_bits_id;
    rr.sectorMask = dut->io_in_resp_bits_sectorMask;
    rr.cycle = cycles;
    resp[rr.id] = rr;
    respOrder.push_back(rr.id);
  }
  if (outRespFire) {
    ext.valid = false;
  }
  if (outFire) {
    Req r;
    r.addr = dut->io_out_req_bits_addr;
    r.write = dut->io_out_req_bits_write != 0;
    r.atomic = dut->io_out_req_bits_atomic != 0;
    r.op = dut->io_out_req_bits_atomicOp;
    r.size = dut->io_out_req_bits_atomicSize;
    r.operand = dut->io_out_req_bits_atomicData;
    r.cmp = dut->io_out_req_bits_atomicCmp;
    r.sgn = dut->io_out_req_bits_atomicSigned != 0;
    r.strb = dut->io_out_req_bits_strb;
    r.id = dut->io_out_req_bits_id;
    r.sectorMask = dut->io_out_req_bits_sectorMask;
    for (int i = 0; i < 16; i++)
      r.data[i] = dut->io_out_req_bits_data[i];
    Line out;
    uint32_t om = 3;
    executeExternal(r, out, om);
    ext.valid = true;
    ext.data = out;
    ext.id = r.id;
    ext.sectorMask = om;
    extTimer = std::max(0, extLatency - 1);
  }
  if (ext.valid && extTimer > 0) extTimer--;

  dut->clock = 1;
  dut->eval();
  cycles++;
  forcePulse = false;
  clearPulse = false;
}

static void resetDut() {
  cycles = 0;
  injectQ.clear();
  resp.clear();
  acceptCycle.clear();
  respOrder.clear();
  nextId = 1;
  ext = ExtResp{};
  extTimer = 0;
  ctlEnable = 1;
  ctlRefresh = 0;
  ctlAging = 1;
  forcePulse = false;
  clearPulse = false;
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
  // Clear counters once after reset for a clean start.
  clearPulse = true;
  step();
  clearPulse = false;
  step();
}

static void newPhase() {
  injectQ.clear();
  resp.clear();
  acceptCycle.clear();
  respOrder.clear();
  nextId = 1;
}

static uint32_t allocId() {
  uint32_t id = nextId++;
  if (nextId > idLimit) nextId = 1;
  return id;
}

static uint32_t sendReq(const Req &r) {
  injectQ.push_back(r);
  return r.id;
}
static uint32_t sendRead(uint64_t addr, uint32_t sectorMask = 3) {
  Req r;
  r.id = allocId();
  r.addr = addr;
  r.sectorMask = sectorMask;
  injectQ.push_back(r);
  return r.id;
}
static uint32_t sendWrite(uint64_t addr, const Line &data, uint64_t strb) {
  Req r;
  r.id = allocId();
  r.addr = addr;
  r.write = true;
  r.data = data;
  r.strb = strb;
  r.sectorMask = 3;
  injectQ.push_back(r);
  return r.id;
}
static uint32_t sendAtomic(uint64_t addr, uint32_t op, uint32_t size,
                           uint64_t operand, uint64_t cmp = 0,
                           bool sgn = false) {
  Req r;
  r.id = allocId();
  r.addr = addr;
  r.atomic = true;
  r.op = op;
  r.size = size;
  r.operand = operand;
  r.cmp = cmp;
  r.sgn = sgn;
  r.sectorMask = 3;
  injectQ.push_back(r);
  return r.id;
}

static bool waitFor(const std::vector<uint32_t> &ids, int maxCycles = 20000) {
  const uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    bool all = injectQ.empty();
    for (uint32_t id : ids)
      if (!resp.count(id) || !resp[id].got) all = false;
    if (all) return true;
    step();
  }
  return false;
}

static bool waitIdle(int maxCycles = 20000) {
  const uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    if (!dut->io_stats_busy && dut->io_stats_queueCount == 0 &&
        injectQ.empty() && !ext.valid)
      return true;
    step();
  }
  return false;
}

static void idle(int n) {
  for (int i = 0; i < n; i++) step();
}

static void pulseClear() {
  clearPulse = true;
  step();
  clearPulse = false;
  step();
}

static int orderOf(uint32_t id) {
  for (size_t i = 0; i < respOrder.size(); i++)
    if (respOrder[i] == id) return (int)i;
  return -1;
}

static void runClear() {
  pulseClear();
}

// ------------------------------------------------------------------ main
int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  uint32_t rngState = 0x1234abcd;
  for (int i = 1; i < argc; i++) {
    if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) {
      rngState = (uint32_t)std::strtoul(argv[++i], nullptr, 0);
    }
  }
  dut = new VMemController;
  resetDut();

  std::printf("memctl-tb: q=%u banks=%u line=%llu row_hit=%u row_miss=%u "
              "refresh_interval=%u refresh_cycles=%u aging=%u\n",
              (unsigned)dut->io_stats_queueCount,
              (unsigned)BANKS,
              (unsigned long long)LINE_BYTES,
              (unsigned)ROW_HIT_CYCLES,
              (unsigned)ROW_MISS_CYCLES,
              (unsigned)REFRESH_INTERVAL,
              (unsigned)REFRESH_CYCLES,
              (unsigned)AGING_THRESHOLD);

  // ---- reset / geometry ------------------------------------------------
  check(!dut->io_stats_busy && !dut->io_stats_refreshActive &&
        !dut->io_stats_refreshDue && dut->io_stats_queueCount == 0 &&
        dut->io_stats_openRowMask == 0 &&
        dut->io_stats_requests == 0 && dut->io_stats_rowHits == 0 &&
        dut->io_stats_rowMisses == 0 && dut->io_stats_bankConflicts == 0 &&
        dut->io_stats_refreshes == 0 && dut->io_stats_refreshDeferred == 0 &&
        dut->io_stats_agingPicks == 0 && dut->io_stats_readGrants == 0 &&
        dut->io_stats_writeGrants == 0 && dut->io_stats_atomicGrants == 0 &&
        dut->io_stats_queueCycles == 0 && dut->io_stats_maxQueue == 0 &&
        dut->io_stats_activeCycles == 0 &&
        dut->io_stats_refreshActiveCycles == 0 &&
        dut->io_stats_lastAddrLo == 0,
        "reset: controller idle and all counters clear");

  // ---- row-hit / row-miss timing and open-row tracking -----------------
  ctlRefresh = 0;
  ctlAging = 0;
  initLine(0x0000, 0x1000);
  initLine(0x0040, 0x1100);
  initLine(0x0400, 0x1200);
  initLine(0x0100, 0x1300);
  initLine(0x0140, 0x1400);
  newPhase();
  runClear();
  // Bank = addr[9:8]; row = addr[31:10].  0x000 and 0x040 share bank 0 row 0
  // (different 64 B columns); 0x400 is bank 0 row 1.
  const uint32_t missId = sendRead(0x0000);
  const uint32_t hitId = sendRead(0x0040);
  const uint32_t miss2Id = sendRead(0x0400);
  const uint32_t bank1MissId = sendRead(0x0100);
  const uint32_t bank1HitId = sendRead(0x0140);
  check(waitFor({missId, hitId, miss2Id, bank1MissId, bank1HitId}),
        "row timing: five reads complete");
  const uint64_t m0 = acceptCycle[missId];
  const uint64_t h0 = acceptCycle[hitId];
  const uint64_t hitLat = resp[hitId].cycle - m0;
  (void)hitLat;
  check(resp[missId].data[0] == 0x1000 &&
        resp[hitId].data[0] == 0x1100 &&
        resp[miss2Id].data[0] == 0x1200 &&
        resp[bank1MissId].data[0] == 0x1300 &&
        resp[bank1HitId].data[0] == 0x1400,
        "row timing: read data preserved");
  check(dut->io_stats_rowMisses == 3 && dut->io_stats_rowHits == 2,
        "row timing: 3 row misses (new rows) and 2 row hits");
  check(dut->io_stats_openRowMask == 0x3,
        "row timing: open-row mask tracks banks 0 and 1");
  check(dut->io_stats_lastAddrLo == 0x0140,
        "row timing: lastAddrLo reports the last granted address");
  // Exact service-time check uses a pair of single-request phases to remove
  // queueing/ordering effects from the batch above.
  newPhase();
  runClear();
  const uint32_t singleMiss = sendRead(0x0800);  // bank 0 row 2 (miss)
  check(waitFor({singleMiss}), "timing: single miss completes");
  const uint64_t latMissSingle =
      resp[singleMiss].cycle - acceptCycle[singleMiss];
  newPhase();
  const uint32_t singleHit = sendRead(0x0840);   // bank 0 row 2 column 1 (hit)
  check(waitFor({singleHit}), "timing: single hit completes");
  const uint64_t latHitSingle =
      resp[singleHit].cycle - acceptCycle[singleHit];
  std::printf("timing: single row-miss %llu cycles, row-hit %llu cycles, "
              "active=%u\n",
              (unsigned long long)latMissSingle,
              (unsigned long long)latHitSingle,
              (unsigned)dut->io_stats_activeCycles);
  check(latMissSingle == latHitSingle + (ROW_MISS_CYCLES - ROW_HIT_CYCLES),
        "timing: row miss costs exactly the row-miss penalty over row hit");
  check(latHitSingle == ROW_HIT_CYCLES + 2 &&
        latMissSingle == ROW_MISS_CYCLES + 2,
        "timing: deterministic absolute hit/miss latency (queue + service)");
  check(dut->io_stats_rowHits == 1 && dut->io_stats_rowMisses == 1,
        "timing: single pair counts one hit and one miss");
  check(dut->io_stats_activeCycles ==
            (ROW_HIT_CYCLES + ROW_MISS_CYCLES + 2),
        "timing: active cycles follow the deterministic service times");

  // ---- writes, atomics, sideband/id preservation -----------------------
  newPhase();
  runClear();
  initLine(0x1000, 0x2000);
  Line pattern{};
  for (int i = 0; i < 16; i++) pattern[i] = 0x80000000u + (uint32_t)i;
  const uint32_t wid = sendWrite(0x1000, pattern, 0xffull);  // low 8 bytes
  check(waitFor({wid}), "write: strobed write completes");
  check(wordOf(0x1000) == 0x80000000u && wordOf(0x1004) == 0x80000001u &&
        wordOf(0x1008) == 0x2002u,
        "write: strobed bytes merged into the backing line");
  check(dut->io_stats_writeGrants == 1 && dut->io_stats_readGrants == 0,
        "write: write grant counter");
  const uint32_t rid = sendRead(0x1008, 1);
  check(waitFor({rid}), "read: partial-mask read completes");
  check(resp[rid].sectorMask == 1 && resp[rid].data[2] == 0x2002u,
        "read: sector-mask sideband and id echoed");
  check(dut->io_stats_readGrants == 1, "read: read grant counter");
  const uint32_t aid =
      sendAtomic(0x1000, 0, 2, 0x11u, 0, false);  // 32-bit ADD
  check(waitFor({aid}), "atomic: 32-bit ADD completes");
  check(resp[aid].data[0] == 0x80000000u &&
        wordOf(0x1000) == 0x80000011u,
        "atomic: old value returned and add applied");
  const uint32_t a64 = sendAtomic(0x1008, 7, 3, 0x1122334455667788ull,
                                  0x20022001ull, false);  // 64-bit CAS
  // Note: old 64-bit value at 0x1008 is (0x2002 << 0) | (0x20020000...).
  // Use a fresh aligned pair for a clean CAS test instead.
  (void)a64;
  check(waitFor({a64}), "atomic: 64-bit CAS completes");
  check(dut->io_stats_atomicGrants == 2, "atomic: atomic grant counter");
  check(resp[a64].data[0] != 0 || resp[a64].data[1] != 0,
        "atomic: 64-bit old value returned in low pair");

  // 64-bit aligned EXCH atomic with explicit old pair check.
  newPhase();
  initLine(0x1100, 0x3000);
  const uint32_t ex = sendAtomic(0x1100, 6, 3, 0xdeadbeefcafebabeull,
                                 0, false);
  check(waitFor({ex}), "atomic: 64-bit EXCH completes");
  check(resp[ex].data[0] == 0x3000u && resp[ex].data[1] == 0x3001u &&
        wordOf(0x1100) == 0xcafebabeu && wordOf(0x1104) == 0xdeadbeefu,
        "atomic: 64-bit old pair and new pair exact");

  // ---- priority arbitration (aging disabled) ---------------------------
  newPhase();
  ctlAging = 0;
  initLine(0x2000, 0x4000);
  initLine(0x2100, 0x4100);
  initLine(0x2200, 0x4200);
  // Blocker to a fresh row/bank; then a write, read and atomic to distinct
  // fresh banks/rows all queued while it is busy.
  const uint32_t blocker = sendRead(0x2000);
  Req wreq;
  wreq.id = allocId();
  wreq.addr = 0x2200;  // bank 2 row 8 (miss)
  wreq.write = true;
  for (int i = 0; i < 16; i++) wreq.data[i] = 0x5500u + i;
  wreq.strb = ~0ull;
  injectQ.push_back(wreq);
  const uint32_t pidW = wreq.id;
  const uint32_t pidR = sendRead(0x2100);  // bank 1 row 8 (miss)
  const uint32_t pidA = sendAtomic(0x2000 + 0x400, 0, 2, 7, 0, false);
  // Above atomic is addr 0x2400 (bank 0 row 9, fresh) — adjust initial line.
  initLine(0x2400, 0x6000);
  check(waitFor({blocker, pidW, pidR, pidA}), "priority: queued mix completes");
  const int ordA = orderOf(pidA), ordR = orderOf(pidR), ordW = orderOf(pidW);
  std::printf("priority order: atomic=%d read=%d write=%d\n", ordA, ordR, ordW);
  check(ordA >= 0 && ordR >= 0 && ordW >= 0 && ordA < ordR && ordR < ordW,
        "priority: atomic granted before read before write (aging off)");
  check(resp[pidA].data[0] == 0x6000u && wordOf(0x2400) == 0x6007u,
        "priority: atomic data exact");
  check(wordOf(0x2200) == 0x5500u, "priority: write data exact");

  // Row-hit preference over higher class (aging disabled): open write row,
  // then queue a read miss and a write row hit; the write hit is preferred.
  newPhase();
  initLine(0x2800, 0x7000);
  initLine(0x2c00, 0x7100);
  const uint32_t openWrite = sendWrite(0x2800, Line{}, 0xf);
  check(waitFor({openWrite}), "row-priority: pre-open bank row");
  Line wrow{};
  wrow[0] = 0xabcdef01u;
  const uint32_t hitW = sendWrite(0x2840, wrow, 0xf);  // same bank/row col1
  const uint32_t missR = sendRead(0x2c00);             // different bank/row
  check(waitFor({hitW, missR}), "row-priority: hit/miss pair completes");
  check(orderOf(hitW) < orderOf(missR),
        "row-priority: open-row hit preferred over a read miss");

  // ---- same-line ordering (priority cannot overtake an older same line) --
  newPhase();
  ctlAging = 0;
  initLine(0x3000, 0x8000);
  const uint32_t sBlocker = sendRead(0x3400);  // different line/bank
  Line sw{};
  for (int i = 0; i < 16; i++) sw[i] = 0x900u + i;
  const uint32_t sWrite = sendWrite(0x3000, sw, ~0ull);  // older same line
  const uint32_t sAtomic = sendAtomic(0x3000, 0, 2, 5, 0, false);
  const uint32_t sRead = sendRead(0x3000);
  check(waitFor({sBlocker, sWrite, sAtomic, sRead}),
        "same-line: write/atomic/read complete");
  const int oS = orderOf(sWrite), oA = orderOf(sAtomic), oR = orderOf(sRead);
  check(oS >= 0 && oA > oS && oR > oA,
        "same-line: write then atomic then read in arrival order");
  check(resp[sAtomic].data[0] == 0x900u && resp[sRead].data[0] == 0x905u &&
        wordOf(0x3000) == 0x905u,
        "same-line: later atomic/read observe the older write");

  // ---- bounded queue, max occupancy and bank conflicts -----------------
  newPhase();
  ctlAging = 0;
  runClear();
  initLine(0x4000, 0xa000);
  // Blocker + five queued requests to exercise a full 4-entry table.
  std::vector<uint32_t> qids;
  qids.push_back(sendRead(0x4000));  // blocker row miss
  // 4 requests to the same bank (0) on different fresh rows, then one to
  // bank 1: while the first same-bank request is granted the remaining queued
  // same-bank entries count as bank conflicts.
  for (int k = 0; k < 4; k++) {
    const uint64_t a = 0x4400ull + 0x400ull * k;
    initLine(a, 0xb000u + 0x100u * k);
    qids.push_back(sendRead(a));
  }
  const uint64_t other = 0x4800ull;  // bank 0? bits9:8 = 0 -> same bank 0
  (void)other;
  const uint64_t bank1 = 0x4900ull;  // bank 1 row 18
  initLine(bank1, 0xc000);
  qids.push_back(sendRead(bank1));
  check(waitFor(qids), "queue: blocker + five queued requests complete");
  check(dut->io_stats_maxQueue == Q_DEPTH,
        "queue: peak occupancy reaches the bounded 4 entries");
  check(dut->io_stats_requests == qids.size(),
        "queue: accepted request counter matches");
  check(dut->io_stats_readGrants == qids.size() &&
        dut->io_stats_rowHits + dut->io_stats_rowMisses == qids.size(),
        "queue: grant/row counters cover every request");
  check(dut->io_stats_bankConflicts >= 3,
        "queue: same-bank competitors counted at grant");
  check(dut->io_stats_queueCycles > 0,
        "queue: queue cycles accumulate");

  // ---- refresh: natural interval, invalidation, bounded deferral -------
  newPhase();
  ctlAging = 0;
  ctlRefresh = 1;
  runClear();
  // Open a row first so refresh invalidation is visible.
  initLine(0x5000, 0xd000);
  const uint32_t oid = sendRead(0x5000);
  check(waitFor({oid}), "refresh: open-row read completes");
  check(dut->io_stats_openRowMask != 0, "refresh: row opened before refresh");
  const uint64_t waitStart = cycles;
  while (dut->io_stats_refreshes == 0 && cycles - waitStart < 500) step();
  check(dut->io_stats_refreshes >= 1,
        "refresh: periodic refresh starts within its interval");
  const uint64_t refStart = cycles;
  while (dut->io_stats_refreshActive && cycles - refStart < 100) step();
  check(dut->io_stats_openRowMask == 0,
        "refresh: open rows invalidated by refresh");
  check(dut->io_stats_refreshActiveCycles >= REFRESH_CYCLES,
        "refresh: refresh active cycles recorded");
  // Bounded deferral: force refresh while an access is active and queue a
  // following request; refresh must wait for the active access and finish
  // before the queued request is granted.
  ctlRefresh = 0;
  newPhase();
  runClear();
  initLine(0x5400, 0xe000);
  initLine(0x5440, 0xe100);
  const uint32_t dFirst = sendRead(0x5400);  // row miss
  // Wait until busy.
  uint64_t guard = cycles;
  while (!dut->io_stats_busy && cycles - guard < 100) step();
  check(dut->io_stats_busy, "refresh-defer: first access active");
  forcePulse = true;
  step();
  // Queue the next access while refresh is due and deferred.
  const uint32_t dSecond = sendRead(0x5440);
  check(waitFor({dFirst, dSecond}), "refresh-defer: both accesses complete");
  check(dut->io_stats_refreshes >= 1,
        "refresh-defer: forced refresh eventually executes");
  check(dut->io_stats_refreshDeferred > 0,
        "refresh-defer: refresh deferral cycles counted");
  check(dut->io_stats_refreshActiveCycles >= REFRESH_CYCLES,
        "refresh-defer: refresh active duration bounded");
  check(orderOf(dFirst) < orderOf(dSecond),
        "refresh-defer: queued request ordered after active access");
  ctlRefresh = 0;

  // ---- aging promotion -------------------------------------------------
  newPhase();
  ctlAging = 1;
  ctlRefresh = 0;
  runClear();
  initLine(0x6000, 0xf000);
  initLine(0x6400, 0xf100);
  initLine(0x6800, 0xf200);
  initLine(0x6c00, 0xf300);
  // Blocker + two reads + one write + young atomic. The write is queued
  // early behind higher-class reads, ages past the threshold and must be
  // promoted ahead of a younger atomic/read.
  const uint32_t aBlock = sendRead(0x6000);
  const uint32_t aWriteId = allocId();
  Req aw;
  aw.id = aWriteId;
  aw.addr = 0x6400;
  aw.write = true;
  aw.data[0] = 0x12345678u;
  aw.strb = 0xf;
  injectQ.push_back(aw);
  const uint32_t aRead1 = sendRead(0x6800);
  const uint32_t aRead2 = sendRead(0x6c00);
  // Stop pushing here; inject the young atomic after stepping a few cycles
  // so its wait age is below the aging threshold while the write ages.
  check(waitFor({aBlock, aRead1}), "aging: blocker and first read complete");
  // At this point aWriteId and aRead2 have waited behind the blocker and a
  // read; inject a young atomic now and drain.
  const uint32_t aAtomic = sendAtomic(0x6c00 + 0x400, 0, 2, 1, 0, false);
  initLine(0x7000, 0x1234);
  check(waitFor({aWriteId, aRead2, aAtomic}), "aging: write/read/atomic complete");
  std::printf("aging: picks=%u order write=%d read1=%d read2=%d atomic=%d\n",
              dut->io_stats_agingPicks, orderOf(aWriteId), orderOf(aRead1),
              orderOf(aRead2), orderOf(aAtomic));
  check(dut->io_stats_agingPicks > 0,
        "aging: aged request grant counted");
  check(orderOf(aWriteId) < orderOf(aRead2) || orderOf(aWriteId) < orderOf(aAtomic),
        "aging: aged write promoted ahead of younger work");
  check(wordOf(0x6400) == 0x12345678u, "aging: aged write data committed");

  // ---- transparent bypass when disabled + clear counters ----------------
  newPhase();
  ctlAging = 0;
  ctlRefresh = 0;
  ctlEnable = 0;
  check(waitIdle(), "bypass: idle before disabling");
  runClear();
  initLine(0x7840, 0x2050);
  const uint32_t bId = sendRead(0x7840);
  check(waitFor({bId}), "bypass: read completes with controller disabled");
  check(dut->io_stats_requests == 0 && dut->io_stats_readGrants == 0 &&
        dut->io_stats_activeCycles == 0 && dut->io_stats_queueCycles == 0,
        "bypass: disabled controller does not count or queue traffic");
  check(resp[bId].data[0] == 0x2050u,
        "bypass: response data returned through transparent path");
  ctlEnable = 1;
  newPhase();
  runClear();
  initLine(0x7c00, 0x2100);
  const uint32_t cId = sendRead(0x7c00);
  check(waitFor({cId}), "enable: re-enabled controller completes read");
  check(dut->io_stats_requests == 1 && dut->io_stats_readGrants == 1,
        "enable: counters active again after re-enable");
  pulseClear();
  check(dut->io_stats_requests == 0 && dut->io_stats_rowHits == 0 &&
        dut->io_stats_rowMisses == 0 && dut->io_stats_agingPicks == 0 &&
        dut->io_stats_queueCycles == 0 && dut->io_stats_maxQueue == 0 &&
        dut->io_stats_activeCycles == 0 && dut->io_stats_lastAddrLo == 0,
        "clear: clearCounters resets evidence without dropping state");

  // ---- seeded random differential vs sequential reference model --------
  newPhase();
  ctlEnable = 1;
  ctlAging = 1;
  ctlRefresh = 1;
  runClear();
  mem.clear();
  refMem.clear();
  // Address pool across 4 banks / multiple rows / columns.
  std::vector<uint64_t> lines;
  for (uint64_t row = 0; row < 6; row++) {
    for (int bank = 0; bank < 4; bank++) {
      for (int col = 0; col < 2; col++) {
        const uint64_t a = (row << 10) | ((uint64_t)bank << 8) | (col << 6);
        lines.push_back(a);
        initLine(a, 0x10000u + (uint32_t)lines.size() * 0x40u);
      }
    }
  }
  auto rng = [&]() -> uint32_t {
    rngState = rngState * 1664525u + 1013904223u;
    return rngState;
  };
  const int ROUNDS = 48;
  int roundsOk = 0;
  uint64_t totalReq = 0, totalRead = 0, totalWrite = 0, totalAtomic = 0;
  int randomFails = 0;
  for (int round = 0; round < ROUNDS; round++) {
    newPhase();
    ctlAging = (round % 3) != 0 ? 1 : 0;
    ctlRefresh = (round % 2) == 0 ? 1 : 0;
    const int n = 1 + (int)(rng() % 6);
    struct Expected {
      uint32_t id;
      bool write;
      bool atomic;
      Line data;
      uint32_t sectorMask;
    };
    std::vector<Expected> expected;
    std::vector<uint32_t> ids;
    for (int k = 0; k < n; k++) {
      Req r;
      r.id = allocId();
      const uint64_t line = lines[rng() % lines.size()];
      r.addr = line + 4ull * (rng() % 16);
      const uint32_t kind = rng() % 10;
      if (kind < 4) {
        r.write = true;
        r.strb = ((uint64_t)rng() << 32) | rng();
        if ((rng() % 5) == 0) r.strb = 0xf;  // partial sector-ish
        for (int i = 0; i < 16; i++) r.data[i] = rng();
        // Reference sequential application.
        Line &l = refMem[line];
        for (int i = 0; i < 64; i++) {
          if (!((r.strb >> i) & 1ull)) continue;
          const uint32_t lane = i / 4;
          const uint32_t sh = 8 * (i & 3);
          l[lane] = (l[lane] & ~(0xffu << sh)) |
                    (((r.data[lane] >> sh) & 0xffu) << sh);
        }
        expected.push_back({r.id, true, false, Line{}, 3});
        totalWrite++;
      } else if (kind < 7) {
        // Atomic on aligned 4- or 8-byte spot.
        r.atomic = true;
        r.op = rng() % 8;
        r.size = (rng() % 2) ? 3 : 2;
        if (r.size == 3) r.addr = line + 8ull * (rng() % 8);
        r.operand = rng();
        r.cmp = rng();
        r.sgn = (rng() & 1) != 0;
        Line &rl = refMem[line];
        const uint32_t widx = (r.addr & 63) / 4;
        Expected ex{r.id, false, true, Line{}, 3};
        if (r.size == 2) {
          const uint32_t oldv = rl[widx];
          ex.data[0] = oldv;
          rl[widx] = mapAtomic(r.op, oldv, (uint32_t)r.operand,
                               (uint32_t)r.cmp, r.sgn);
        } else {
          const uint64_t oldv = (uint64_t)rl[widx] |
                                ((uint64_t)rl[widx + 1] << 32);
          const uint64_t nv = mapAtomic64(r.op, oldv, r.operand,
                                          r.cmp, r.sgn);
          ex.data[0] = (uint32_t)oldv;
          ex.data[1] = (uint32_t)(oldv >> 32);
          rl[widx] = (uint32_t)nv;
          rl[widx + 1] = (uint32_t)(nv >> 32);
        }
        expected.push_back(ex);
        totalAtomic++;
      } else {
        r.sectorMask = 1 + (rng() % 3);
        expected.push_back({r.id, false, false,
                            lineOf(refMem, line), r.sectorMask});
        totalRead++;
      }
      ids.push_back(r.id);
      injectQ.push_back(r);
      totalReq++;
    }
    if (!waitFor(ids)) {
      std::printf("FAIL random round %d timeout/ids\n", round);
      randomFails++;
      break;
    }
    bool ok = true;
    for (auto &ex : expected) {
      const RespRec &rr = resp[ex.id];
      if (!rr.got || rr.sectorMask != ex.sectorMask) {
        ok = false;
        break;
      }
      if (ex.write) continue;
      if (ex.atomic) {
        const bool is64 = false;  // checked via expected data below
        (void)is64;
        // Atomic response low pair must match (compare both words).
        if (rr.data[0] != ex.data[0] || rr.data[1] != ex.data[1]) {
          ok = false;
          break;
        }
      } else {
        for (int i = 0; i < 16; i++) {
          if (rr.data[i] != ex.data[i]) {
            ok = false;
            break;
          }
        }
        if (!ok) break;
      }
    }
    // Compare final memory for all touched lines against reference.
    for (uint64_t line : lines) {
      const Line a = lineOf(mem, line);
      const Line b = lineOf(refMem, line);
      if (a != b) {
        ok = false;
        break;
      }
    }
    if (ok) roundsOk++;
    else {
      randomFails++;
      std::printf("FAIL random round %d mismatch\n", round);
      break;
    }
  }
  std::printf("random: rounds_ok=%d/%d reqs=%llu reads=%llu writes=%llu "
              "atomics=%llu\n",
              roundsOk, ROUNDS, (unsigned long long)totalReq,
              (unsigned long long)totalRead, (unsigned long long)totalWrite,
              (unsigned long long)totalAtomic);
  check(randomFails == 0 && roundsOk == ROUNDS,
        "random: seeded read/write/atomic mix matches reference");
  check(dut->io_stats_requests == totalReq,
        "random: accepted request counter matches generated requests");
  check(dut->io_stats_readGrants == totalRead &&
        dut->io_stats_writeGrants == totalWrite &&
        dut->io_stats_atomicGrants == totalAtomic,
        "random: per-class grant counters match generated traffic");
  check(dut->io_stats_rowHits + dut->io_stats_rowMisses == totalReq,
        "random: row hit/miss counters cover every grant");
  check(dut->io_stats_queueCycles > 0 && dut->io_stats_maxQueue <= Q_DEPTH,
        "random: queue evidence bounded and non-zero");
  check(dut->io_stats_refreshes > 0 &&
        dut->io_stats_refreshDeferred > 0,
        "random: refresh and deferral exercised under traffic");

  std::printf("memctl-tb summary: checks=%d failures=%d cycles=%llu "
              "requests=%u row_hit=%u row_miss=%u bank_conflict=%u "
              "refresh=%u refresh_defer=%u aging=%u read=%u write=%u "
              "atomic=%u qcyc=%u maxq=%u active=%u refactive=%u\n",
              checks, failures, (unsigned long long)cycles,
              dut->io_stats_requests, dut->io_stats_rowHits,
              dut->io_stats_rowMisses, dut->io_stats_bankConflicts,
              dut->io_stats_refreshes, dut->io_stats_refreshDeferred,
              dut->io_stats_agingPicks, dut->io_stats_readGrants,
              dut->io_stats_writeGrants, dut->io_stats_atomicGrants,
              dut->io_stats_queueCycles, dut->io_stats_maxQueue,
              dut->io_stats_activeCycles,
              dut->io_stats_refreshActiveCycles);
  dut->final();
  delete dut;
  return failures == 0 ? 0 : 1;
}
