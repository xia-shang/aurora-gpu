// H3: DRAM/controller protocol calibration traces (MemControllerGen ->
// MemController.sv).  Drives deterministic directed and seeded request lists
// through the bounded open-row/refresh/aging/priority controller and emits
// stable JSON trace records consumed by tests/memclose/dram_model.py.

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
static int failures = 0;
static int checks = 0;

static void check(bool ok, const char *what) {
  checks++;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s (cycle %llu)\n", what,
                 (unsigned long long)cycles);
    failures++;
  }
}

using Line = std::array<uint32_t, 16>;
static std::map<uint64_t, Line> mem;
static std::map<uint64_t, Line> refMem;

static Line lineOf(const std::map<uint64_t, Line> &m, uint64_t addr) {
  auto it = m.find(addr & ~63ull);
  if (it == m.end()) return Line{};
  return it->second;
}
static uint32_t wordOf(uint64_t addr) { return lineOf(mem, addr)[(addr & 63) / 4]; }
static void putWord(uint64_t addr, uint32_t v) { mem[addr & ~63ull][(addr & 63) / 4] = v; }
static void initLineMap(std::map<uint64_t, Line> &m, uint64_t addr, uint32_t seed) {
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
  uint32_t op = 0, size = 2;
  uint64_t operand = 0, cmp = 0;
  bool sgn = false;
  uint32_t sectorMask = 3;
};
struct RespRec { bool got = false; Line data{}; uint32_t id = 0, sectorMask = 0; };
static std::deque<Req> injectQ;
static std::map<uint32_t, RespRec> resp;
static std::vector<uint32_t> respOrder;
static std::vector<uint32_t> grantOrder;
static uint32_t nextId = 1;

static uint64_t ctlEnable = 1, ctlRefresh = 0, ctlAging = 1;
static bool forcePulse = false, clearPulse = false;
static int forceAtCycle = -1;
static uint64_t scenarioCycle0 = 0;
static bool scenarioActive = false;

struct ExtResp { bool valid = false; Line data{}; uint32_t id = 0, sectorMask = 3; };
static ExtResp ext;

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
      uint32_t oldv = wordOf(r.addr);
      putWord(r.addr, mapAtomic(r.op, oldv, (uint32_t)r.operand,
                                (uint32_t)r.cmp, r.sgn));
      out[0] = oldv;
    } else {
      uint64_t oldv = (uint64_t)wordOf(r.addr) |
                      ((uint64_t)wordOf(r.addr + 4) << 32);
      uint64_t nv = mapAtomic64(r.op, oldv, r.operand, r.cmp, r.sgn);
      putWord(r.addr, (uint32_t)nv);
      putWord(r.addr + 4, (uint32_t)(nv >> 32));
      out[0] = (uint32_t)oldv;
      out[1] = (uint32_t)(oldv >> 32);
    }
  } else if (r.write) {
    Line &l = mem[r.addr & ~63ull];
    for (int i = 0; i < 64; i++) {
      if (!((r.strb >> i) & 1ull)) continue;
      uint64_t a = (r.addr & ~63ull) + i;
      uint32_t lane = (i & 63) / 4, sh = 8 * (i & 3);
      uint32_t &w = l[lane];
      w = (w & ~(0xffu << sh)) | (((r.data[lane] >> sh) & 0xffu) << sh);
    }
  } else {
    out = lineOf(mem, r.addr);
    outMask = r.sectorMask;
  }
}

static void driveInputs() {
  dut->io_enable = ctlEnable ? 1 : 0;
  dut->io_refreshEnable = ctlRefresh ? 1 : 0;
  dut->io_agingEnable = ctlAging ? 1 : 0;
  dut->io_forceRefresh = (forcePulse || (scenarioActive && forceAtCycle >= 0 &&
    (int)(cycles - scenarioCycle0) == forceAtCycle)) ? 1 : 0;
  dut->io_clearCounters = clearPulse ? 1 : 0;
  dut->io_in_req_valid = injectQ.empty() ? 0 : 1;
  dut->io_in_resp_ready = 1;
  if (!injectQ.empty()) {
    const Req &r = injectQ.front();
    dut->io_in_req_bits_write = r.write ? 1 : 0;
    dut->io_in_req_bits_addr = r.addr;
    for (int i = 0; i < 16; i++) dut->io_in_req_bits_data[i] = r.data[i];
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
  dut->io_out_req_ready = ext.valid ? 0 : 1;
  dut->io_out_resp_valid = ext.valid ? 1 : 0;
  if (ext.valid) {
    for (int i = 0; i < 16; i++) dut->io_out_resp_bits_data[i] = ext.data[i];
    dut->io_out_resp_bits_id = ext.id;
    dut->io_out_resp_bits_sectorMask = ext.sectorMask;
  } else {
    for (int i = 0; i < 16; i++) dut->io_out_resp_bits_data[i] = 0;
    dut->io_out_resp_bits_id = 0;
    dut->io_out_resp_bits_sectorMask = 0;
  }
}

static void step() {
  dut->clock = 0; dut->eval();
  driveInputs(); dut->eval();
  const bool inFire = dut->io_in_req_valid && dut->io_in_req_ready;
  const bool inRespFire = dut->io_in_resp_valid && dut->io_in_resp_ready;
  const bool outFire = dut->io_out_req_valid && dut->io_out_req_ready;
  const bool outRespFire = dut->io_out_resp_valid && dut->io_out_resp_ready;
  if (inFire) injectQ.pop_front();
  if (inRespFire) {
    RespRec rr;
    rr.got = true;
    for (int i = 0; i < 16; i++) rr.data[i] = dut->io_in_resp_bits_data[i];
    rr.id = dut->io_in_resp_bits_id;
    rr.sectorMask = dut->io_in_resp_bits_sectorMask;
    resp[rr.id] = rr;
    respOrder.push_back(rr.id);
  }
  if (outRespFire) ext.valid = false;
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
    for (int i = 0; i < 16; i++) r.data[i] = dut->io_out_req_bits_data[i];
    grantOrder.push_back(r.id);
    Line out; uint32_t om = 3;
    executeExternal(r, out, om);
    ext.valid = true; ext.data = out; ext.id = r.id; ext.sectorMask = om;
  }
  dut->clock = 1; dut->eval();
  cycles++;
  forcePulse = false;
  clearPulse = false;
}

static void resetDut() {
  cycles = 0;
  injectQ.clear(); resp.clear(); respOrder.clear(); grantOrder.clear();
  nextId = 1; ext = ExtResp{}; forcePulse = false; clearPulse = false;
  ctlEnable = 1; ctlRefresh = 0; ctlAging = 1; forceAtCycle = -1;
  for (int i = 0; i < 6; i++) {
    dut->clock = 0; dut->eval();
    dut->reset = 1;
    driveInputs(); dut->eval();
    dut->clock = 1; dut->eval();
    cycles++;
  }
  dut->reset = 0; dut->eval();
  clearPulse = true; step(); clearPulse = false; step();
}

static uint32_t allocId() { return nextId++; }
static bool waitAll(int maxCycles = 200000) {
  uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    bool all = injectQ.empty();
    for (auto &kv : resp) all = all && kv.second.got;
    if (injectQ.empty() && resp.size() >= nextId - 1) {
      bool every = true;
      for (uint32_t id = 1; id < nextId; id++)
        if (!resp.count(id) || !resp[id].got) every = false;
      if (every) return true;
    }
    step();
  }
  return false;
}

static std::string orderCsv() {
  std::string s;
  for (size_t i = 0; i < grantOrder.size(); i++) {
    if (i) s += ",";
    s += std::to_string(grantOrder[i]);
  }
  return s;
}

static void emitScenario(const char *name, uint32_t seed, uint64_t cyclesUsed,
                         const std::string &dataDigest) {
  std::printf("H3TRACE {\"name\":\"%s\",\"seed\":%u,\"cycles\":%llu,"
              "\"requests\":%u,\"row_hits\":%u,\"row_misses\":%u,"
              "\"bank_conflicts\":%u,\"refreshes\":%u,"
              "\"refresh_deferred\":%u,\"aging_picks\":%u,"
              "\"read_grants\":%u,\"write_grants\":%u,"
              "\"atomic_grants\":%u,\"queue_cycles\":%u,"
              "\"max_queue\":%u,\"active_cycles\":%u,"
              "\"refresh_active_cycles\":%u,\"last_addr_lo\":%u,"
              "\"grant_order\":\"%s\",\"data_digest\":\"%s\"}\n",
              name, seed, (unsigned long long)cyclesUsed,
              dut->io_stats_requests, dut->io_stats_rowHits,
              dut->io_stats_rowMisses, dut->io_stats_bankConflicts,
              dut->io_stats_refreshes, dut->io_stats_refreshDeferred,
              dut->io_stats_agingPicks, dut->io_stats_readGrants,
              dut->io_stats_writeGrants, dut->io_stats_atomicGrants,
              dut->io_stats_queueCycles, dut->io_stats_maxQueue,
              dut->io_stats_activeCycles, dut->io_stats_refreshActiveCycles,
              dut->io_stats_lastAddrLo, orderCsv().c_str(),
              dataDigest.c_str());
}

static std::string hashMem(const std::vector<uint64_t> &lines) {
  uint64_t h = 1469598103934665603ull;
  for (uint64_t base : lines) {
    Line l = lineOf(mem, base);
    for (uint32_t w : l) {
      for (int b = 0; b < 4; b++) {
        h ^= (w >> (8 * b)) & 0xffu;
        h *= 1099511628211ull;
      }
    }
  }
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
  return buf;
}

static bool verifyRef(const std::vector<uint64_t> &lines) {
  for (uint64_t base : lines)
    if (lineOf(mem, base) != lineOf(refMem, base)) return false;
  return true;
}

struct ScenarioCfg {
  const char *name;
  uint32_t seed;
  int aging, refresh, forceAt;
  std::vector<Req> reqs;
};

static Req makeRead(uint64_t addr, uint32_t mask = 3) {
  Req r; r.id = allocId(); r.addr = addr; r.sectorMask = mask;
  return r;
}
static Req makeWrite(uint64_t addr, uint32_t base, uint64_t strb) {
  Req r; r.id = allocId(); r.addr = addr; r.write = true; r.strb = strb;
  for (int i = 0; i < 16; i++) r.data[i] = base + (uint32_t)i;
  return r;
}
static Req makeAtomic(uint64_t addr, uint32_t op, uint32_t size,
                      uint64_t operand, uint64_t cmp, bool sgn) {
  Req r; r.id = allocId(); r.addr = addr; r.atomic = true; r.op = op;
  r.size = size; r.operand = operand; r.cmp = cmp; r.sgn = sgn;
  return r;
}

static void applyRef(const Req &r, const std::vector<uint64_t> &lines) {
  if (r.atomic) {
    Line &l = refMem[r.addr & ~63ull];
    uint32_t widx = (r.addr & 63) / 4;
    if (r.size == 2) {
      l[widx] = mapAtomic(r.op, l[widx], (uint32_t)r.operand,
                          (uint32_t)r.cmp, r.sgn);
    } else {
      uint64_t oldv = (uint64_t)l[widx] | ((uint64_t)l[widx + 1] << 32);
      uint64_t nv = mapAtomic64(r.op, oldv, r.operand, r.cmp, r.sgn);
      l[widx] = (uint32_t)nv;
      l[widx + 1] = (uint32_t)(nv >> 32);
    }
  } else if (r.write) {
    Line &l = refMem[r.addr & ~63ull];
    for (int i = 0; i < 64; i++) {
      if (!((r.strb >> i) & 1ull)) continue;
      uint64_t a = (r.addr & ~63ull) + i;
      uint32_t lane = (i & 63) / 4, sh = 8 * (i & 3);
      l[lane] = (l[lane] & ~(0xffu << sh)) |
                (((r.data[lane] >> sh) & 0xffu) << sh);
    }
  }
  (void)lines;
}

static void runScenario(const ScenarioCfg &cfg, uint32_t lineSeedBase,
                        const std::vector<uint64_t> &pool) {
  resetDut();
  mem.clear(); refMem.clear();
  for (size_t i = 0; i < pool.size(); i++)
    initLine(pool[i], lineSeedBase + (uint32_t)i * 0x40u);
  // Rebuild ids deterministically from 1 per scenario.
  nextId = 1;
  grantOrder.clear(); resp.clear(); respOrder.clear(); injectQ.clear();
  std::vector<Req> reqs = cfg.reqs;
  for (size_t i = 0; i < reqs.size(); i++) reqs[i].id = (uint32_t)(i + 1);
  uint32_t maxId = (uint32_t)reqs.size();
  scenarioActive = false;
  clearPulse = true; step(); clearPulse = false; step();
  ctlAging = cfg.aging; ctlRefresh = cfg.refresh;
  forceAtCycle = cfg.forceAt;
  scenarioActive = true;
  scenarioCycle0 = cycles;
  uint64_t t0 = cycles;
  for (const Req &r : reqs) {
    injectQ.push_back(r);
    applyRef(r, pool);
  }
  nextId = maxId + 1;
  bool done = waitAll();
  scenarioActive = false;
  check(done, "scenario completes");
  uint64_t used = cycles - t0;
  check(verifyRef(pool), "scenario memory matches sequential reference");
  std::string digest = hashMem(pool);
  emitScenario(cfg.name, cfg.seed, used, digest);

  // Deterministic repeat from a fresh reset: identical trace/digest.
  uint64_t cyc1 = used;
  std::string dig1 = digest;
  resetDut();
  mem.clear(); refMem.clear();
  for (size_t i = 0; i < pool.size(); i++)
    initLine(pool[i], lineSeedBase + (uint32_t)i * 0x40u);
  nextId = 1;
  grantOrder.clear(); resp.clear(); respOrder.clear(); injectQ.clear();
  maxId = (uint32_t)reqs.size();
  scenarioActive = false;
  clearPulse = true; step(); clearPulse = false; step();
  ctlAging = cfg.aging; ctlRefresh = cfg.refresh;
  forceAtCycle = cfg.forceAt;
  scenarioActive = true;
  scenarioCycle0 = cycles;
  t0 = cycles;
  for (const Req &r : reqs) {
    injectQ.push_back(r);
    applyRef(r, pool);
  }
  nextId = maxId + 1;
  check(waitAll(), "deterministic repeat completes");
  scenarioActive = false;
  check(cycles - t0 == cyc1 && hashMem(pool) == dig1 &&
        dut->io_stats_requests == reqs.size(),
        "deterministic repeat identical cycles/digest/requests");
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VMemController;
  resetDut();

  // Address pool across 4 banks, 6 rows, 2 columns (1 KiB rows).
  std::vector<uint64_t> pool;
  for (uint64_t row = 0; row < 6; row++)
    for (int bank = 0; bank < 4; bank++)
      for (int col = 0; col < 2; col++)
        pool.push_back((row << 10) | ((uint64_t)bank << 8) | (col << 6));

  // Scenario 1: directed row locality / queue burst.
  {
    ScenarioCfg cfg{"row_locality", 1, 0, 0, -1, {}};
    const int rows[] = {0, 0, 0, 1, 0, 2, 2, 3, 1, 1, 4, 2};
    const int banks[] = {0, 0, 1, 0, 0, 2, 2, 1, 1, 3, 0, 2};
    const int cols[] = {0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1};
    for (int i = 0; i < 12; i++) {
      uint64_t a = ((uint64_t)rows[i] << 10) |
                   ((uint64_t)banks[i] << 8) | ((uint64_t)cols[i] << 6);
      cfg.reqs.push_back(makeRead(a));
    }
    // ids were allocated from 1 in order above; reset nextId to keep the
    // scenario's first id stable when runScenario rebuilds from cfg.reqs.
    runScenario(cfg, 0x10000, pool);
  }

  // Scenario 2: mixed priority + aging queue.
  {
    ScenarioCfg cfg{"priority_aging", 2, 1, 0, -1, {}};
    cfg.reqs.push_back(makeRead(0x0000));                    // id 1
    cfg.reqs.push_back(makeWrite(0x0400, 0x55000000, ~0ull)); // id 2
    cfg.reqs.push_back(makeRead(0x0800));                    // id 3
    cfg.reqs.push_back(makeAtomic(0x0c00, 0, 2, 7, 0, false)); // id 4
    cfg.reqs.push_back(makeWrite(0x1040, 0x66000000, 0xf));  // id 5
    cfg.reqs.push_back(makeAtomic(0x1400, 6, 2, 0x11223344, 0, false));
    runScenario(cfg, 0x20000, pool);
  }

  // Scenario 3: refresh + forced refresh deferral under queued traffic.
  {
    ScenarioCfg cfg{"refresh_defer", 3, 1, 1, 5, {}};
    cfg.reqs.push_back(makeRead(0x0000));
    cfg.reqs.push_back(makeRead(0x0040));
    cfg.reqs.push_back(makeWrite(0x0400, 0x77000000, ~0ull));
    cfg.reqs.push_back(makeRead(0x0800));
    cfg.reqs.push_back(makeAtomic(0x0c00, 0, 2, 1, 0, false));
    cfg.reqs.push_back(makeRead(0x1040));
    cfg.reqs.push_back(makeRead(0x1400));
    cfg.reqs.push_back(makeWrite(0x1440, 0x88000000, 0xff));
    runScenario(cfg, 0x30000, pool);
  }

  // Scenario 4: deterministic seeded random mixes.  Request lists are built
  // with the same 32-bit LCG documented in tests/memclose/dram_model.py.
  const uint32_t seeds[] = {1, 7, 42, 123, 0x1337};
  for (uint32_t seed : seeds) {
    ScenarioCfg cfg{"seed", seed, int(seed & 1), int((seed >> 1) & 1), -1, {}};
    uint32_t rs = seed * 2654435761u + 17u;
    auto rng = [&]() -> uint32_t {
      rs = rs * 1664525u + 1013904223u;
      return rs;
    };
    const int n = 4 + (int)(rng() % 8);
    for (int k = 0; k < n; k++) {
      const uint64_t line = pool[rng() % pool.size()];
      const uint64_t addr = line + 4ull * (rng() % 16);
      const uint32_t kind = rng() % 10;
      if (kind < 4) {
        uint64_t strb = ((uint64_t)rng() << 32) | rng();
        if ((rng() % 5) == 0) strb = 0xf;
        Req w; w.id = allocId(); w.addr = addr; w.write = true; w.strb = strb;
        for (int i = 0; i < 16; i++) w.data[i] = rng();
        cfg.reqs.push_back(w);
      } else if (kind < 7) {
        uint32_t op = rng() % 8;
        uint32_t size = (rng() % 2) ? 3 : 2;
        uint64_t a = addr;
        if (size == 3) a = line + 8ull * (rng() % 8);
        uint64_t operand = rng();
        uint64_t cmp = rng();
        bool sgn = (rng() & 1) != 0;
        cfg.reqs.push_back(makeAtomic(a, op, size, operand, cmp, sgn));
      } else {
        uint32_t mask = 1 + (rng() % 3);
        cfg.reqs.push_back(makeRead(addr, mask));
      }
    }
    runScenario(cfg, 0x40000 + seed * 16, pool);
  }

  if (failures == 0)
    std::printf("PASS h3_dram_trace: checks=%d cycles=%llu\n", checks,
                (unsigned long long)cycles);
  else
    std::fprintf(stderr, "h3_dram_trace: %d failure(s)\n", failures);
  delete dut;
  return failures == 0 ? 0 : 1;
}
