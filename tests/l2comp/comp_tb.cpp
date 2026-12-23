// G4.2g.2 standalone bounded CompressedBacking directed bench.
//
// Drives the 64-byte beat port and a flat backing memory model. Covers:
//   * full-line all-zero / all-same-word write absorption (no backing write);
//   * compressed read hit (no backing read) with exact 64 B reconstruction;
//   * same-value partial write stays compressed, divergent partial write
//     expands the full merged line and drops the entry;
//   * raw writes/reads and passing sideband/id fields;
//   * atomic expansion ordering (full-line write before RMW);
//   * bounded 8-entry table, LRU eviction expansion and refill from backing;
//   * drain at boundary, disable-triggered drain then transparent bypass;
//   * host-coherence expansion gating (l2CohDone -> expand -> cohDone);
//   * counter-clear and backend request/byte evidence.

#include "VCompressedBacking.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <vector>

static VCompressedBacking *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

using Line = std::array<uint32_t, 16>;
static std::map<uint64_t, Line> mem;

static Line lineOf(uint64_t addr) {
  auto it = mem.find(addr & ~63ull);
  if (it == mem.end()) return Line{};
  return it->second;
}
static uint32_t wordOf(uint64_t addr) {
  return lineOf(addr)[(addr & 63) / 4];
}
static void setWord(uint64_t addr, uint32_t v) {
  mem[addr & ~63ull][(addr & 63) / 4] = v;
}
static Line pattern(uint32_t seed) {
  Line l{};
  for (int i = 0; i < 16; i++) l[i] = seed + (uint32_t)i;
  return l;
}
static Line repeat(uint32_t v) {
  Line l{};
  for (int i = 0; i < 16; i++) l[i] = v;
  return l;
}
static Line zeros() { return Line{}; }
static bool sameLine(const Line &a, const Line &b) { return a == b; }

struct Req {
  uint32_t id = 0;
  uint64_t addr = 0;
  bool write = false, atomic = false;
  Line data{};
  uint64_t strb = 0;
  uint32_t op = 0, size = 2, policy = 0;
  uint64_t operand = 0;
};
struct Resp {
  bool got = false;
  Line data{};
  uint32_t id = 0;
};
struct OutRec {
  uint64_t addr = 0;
  bool write = false, atomic = false;
  Line data{};
  uint64_t strb = 0;
  uint32_t id = 0, policy = 0;
};

static std::deque<Req> inQ;
static std::map<uint32_t, Resp> resp;
static std::vector<OutRec> outLog;
static uint32_t nextId = 1;

static void newPhase() {
  resp.clear();
  nextId = 1;
  inQ.clear();
}

static void enqueue(const Req &r) { inQ.push_back(r); }
static uint32_t sendRead(uint64_t addr, uint32_t policy = 0) {
  Req r;
  r.id = nextId++;
  r.addr = addr;
  r.policy = policy;
  enqueue(r);
  return r.id;
}
static uint32_t sendWrite(uint64_t addr, const Line &data, uint64_t strb,
                          uint32_t policy = 0) {
  Req r;
  r.id = nextId++;
  r.addr = addr;
  r.write = true;
  r.data = data;
  r.strb = strb;
  r.policy = policy;
  enqueue(r);
  return r.id;
}
static uint32_t sendAtomic(uint64_t addr, uint32_t op, uint32_t operand,
                           uint32_t policy = 0) {
  Req r;
  r.id = nextId++;
  r.addr = addr;
  r.atomic = true;
  r.op = op;
  r.size = 2;
  r.operand = operand;
  r.policy = policy;
  enqueue(r);
  return r.id;
}

struct Ext {
  bool valid = false;
  Line data{};
  uint32_t id = 0;
};
static Ext ext;

static bool enable = true, drainStart = false, clearCounters = false;
static bool cohValid = false, l2CohDone = false;
static uint64_t cohAddr = 0;
static bool generalEnable = false;
static uint32_t globalPolicy = 0;
static bool metaInject = false, metaFaultClear = false;
static uint64_t metaInjectAddr = 0;

static void drive() {
  dut->io_enable = enable ? 1 : 0;
  dut->io_drainStart = drainStart ? 1 : 0;
  dut->io_clearCounters = clearCounters ? 1 : 0;
  dut->io_cohValid = cohValid ? 1 : 0;
  dut->io_cohAddr = cohAddr;
  dut->io_l2CohDone = l2CohDone ? 1 : 0;
  dut->io_generalEnable = generalEnable ? 1 : 0;
  dut->io_policy = globalPolicy & 3;
  dut->io_metaInject = metaInject ? 1 : 0;
  dut->io_metaInjectAddr = metaInjectAddr;
  dut->io_metaFaultClear = metaFaultClear ? 1 : 0;
  dut->io_in_resp_ready = 1;
  dut->io_out_req_ready = ext.valid ? 0 : 1;
  dut->io_out_resp_valid = ext.valid ? 1 : 0;
  for (int i = 0; i < 16; i++) dut->io_out_resp_bits_data[i] = ext.data[i];
  dut->io_out_resp_bits_id = ext.id;
  dut->io_out_resp_bits_sectorMask = 3;
  if (!inQ.empty()) {
    const Req &r = inQ.front();
    dut->io_in_req_valid = 1;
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
    dut->io_in_req_bits_atomicSigned = 0;
    dut->io_in_req_bits_sectorMask = 3;
    dut->io_in_req_bits_cachePolicy = r.policy;
  } else {
    dut->io_in_req_valid = 0;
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
    dut->io_in_req_bits_cachePolicy = 0;
  }
}

static void applyOut(const Req &r, Line &respData) {
  respData = Line{};
  if (r.atomic) {
    uint32_t oldv = wordOf(r.addr);
    uint32_t newv = oldv;
    switch (r.op) {
      case 0: newv = oldv + (uint32_t)r.operand; break;
      case 6: newv = (uint32_t)r.operand; break;
      default: break;
    }
    setWord(r.addr, newv);
    respData[0] = oldv;
  } else if (r.write) {
    for (int i = 0; i < 64; i++) {
      if (!((r.strb >> i) & 1ull)) continue;
      const uint64_t a = r.addr + i;
      Line &l = mem[a & ~63ull];
      const int w = (a & 63) / 4;
      const uint32_t sh = 8 * (a & 3);
      l[w] = (l[w] & ~(0xffu << sh)) |
             (((r.data[i / 4] >> sh) & 0xffu) << sh);
    }
  } else {
    respData = lineOf(r.addr);
  }
}

static void step() {
  dut->clock = 0;
  dut->eval();
  drive();
  dut->eval();
  const bool inFire = dut->io_in_req_valid && dut->io_in_req_ready;
  const bool inRespFire = dut->io_in_resp_valid && dut->io_in_resp_ready;
  const bool outFire = dut->io_out_req_valid && dut->io_out_req_ready;
  const bool outRespFire = dut->io_out_resp_valid && dut->io_out_resp_ready;
  if (inFire) inQ.pop_front();
  if (inRespFire) {
    Resp rr;
    rr.got = true;
    for (int i = 0; i < 16; i++) rr.data[i] = dut->io_in_resp_bits_data[i];
    rr.id = dut->io_in_resp_bits_id;
    resp[rr.id] = rr;
  }
  if (outRespFire) ext.valid = false;
  if (outFire) {
    Req r;
    r.id = dut->io_out_req_bits_id;
    r.addr = dut->io_out_req_bits_addr;
    r.write = dut->io_out_req_bits_write != 0;
    r.atomic = dut->io_out_req_bits_atomic != 0;
    r.op = dut->io_out_req_bits_atomicOp;
    r.size = dut->io_out_req_bits_atomicSize;
    r.operand = dut->io_out_req_bits_atomicData;
    r.strb = dut->io_out_req_bits_strb;
    r.policy = dut->io_out_req_bits_cachePolicy;
    for (int i = 0; i < 16; i++) r.data[i] = dut->io_out_req_bits_data[i];
    OutRec o;
    o.addr = r.addr;
    o.write = r.write;
    o.atomic = r.atomic;
    o.data = r.data;
    o.strb = r.strb;
    o.id = r.id;
    o.policy = r.policy;
    outLog.push_back(o);
    ext = Ext{};
    ext.valid = true;
    ext.id = r.id;
    applyOut(r, ext.data);
  }
  dut->clock = 1;
  dut->eval();
  cycles++;
  drainStart = false;
  clearCounters = false;
  metaInject = false;
  metaFaultClear = false;
}

static bool waitFor(uint32_t id, int maxCycles = 20000) {
  uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    if (resp.count(id) && resp[id].got && inQ.empty()) return true;
    step();
  }
  return false;
}
static bool waitForVec(const std::vector<uint32_t> &ids, int maxCycles = 50000) {
  uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    bool all = inQ.empty();
    for (uint32_t id : ids)
      if (!resp.count(id) || !resp[id].got) all = false;
    if (all) return true;
    step();
  }
  return false;
}
static void idle(int n) {
  for (int i = 0; i < n; i++) step();
}
static void resetDut() {
  newPhase();
  outLog.clear();
  ext = Ext{};
  mem.clear();
  enable = true;
  drainStart = false;
  clearCounters = false;
  cohValid = false;
  l2CohDone = false;
  cohAddr = 0;
  generalEnable = false;
  globalPolicy = 0;
  metaInject = false;
  metaFaultClear = false;
  metaInjectAddr = 0;
  for (int i = 0; i < 6; i++) {
    dut->clock = 0;
    dut->eval();
    dut->reset = 1;
    drive();
    dut->eval();
    dut->clock = 1;
    dut->eval();
    cycles++;
  }
  dut->reset = 0;
  dut->eval();
  idle(3);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCompressedBacking;
  resetDut();
  check(dut->io_stats_entries == 8 && dut->io_stats_occupancy == 0 &&
        dut->io_stats_busy == 0,
        "reset: 8-entry empty idle table");

  // ---- 1. compressed zero write absorbed, read hit synthesized -----------
  const uint64_t Z = 0x4000;
  newPhase();
  outLog.clear();
  uint32_t id = sendWrite(Z, zeros(), ~0ull, 5);
  check(waitFor(id), "zero write: response completes");
  check(resp[id].id == id && resp[id].data == zeros(),
        "zero write: id preserved and zero response");
  check(outLog.empty() && dut->io_stats_compressedWrites == 1 &&
        dut->io_stats_avoidedWrites == 1 &&
        dut->io_stats_avoidedWriteBytes == 64 &&
        dut->io_stats_occupancy == 1,
        "zero write: absorbed into table (no backing write) + evidence");
  id = sendRead(Z + 12, 3);
  check(waitFor(id), "zero read: response completes");
  check(outLog.empty() && resp[id].data == zeros() &&
        dut->io_stats_readHits == 1 && dut->io_stats_avoidedReads == 1 &&
        dut->io_stats_avoidedReadBytes == 64,
        "zero read: served from metadata with no backing read");

  // ---- 2. constant line, same-value partial write, expansion ------------
  const uint64_t K = 0x4040;
  newPhase();
  outLog.clear();
  const uint32_t KV = 0x5a5a5a5a;
  id = sendWrite(K, repeat(KV), ~0ull, 2);
  check(waitFor(id), "const write: compressed write completes");
  check(outLog.empty() && dut->io_stats_compressedWrites == 2 &&
        dut->io_stats_occupancy == 2,
        "const write: absorbed; policy/id sideband accepted");
  id = sendRead(K);
  check(waitFor(id) && resp[id].data == repeat(KV) && outLog.empty(),
        "const read: reconstructed repeated word");
  // Same-value partial write (low 4 bytes only) stays compressed.
  Line one{};
  one[0] = KV;
  id = sendWrite(K, one, 0xfull);
  check(waitFor(id), "const same-value partial write completes");
  check(outLog.empty() && dut->io_stats_compressedWrites == 3 &&
        dut->io_stats_expansions == 0,
        "const same-value partial write stays compressed (no expansion)");
  // Divergent partial write expands the full merged line to backing.
  Line diff{};
  diff[0] = 0x12345678u;
  id = sendWrite(K, diff, 0xfull);
  check(waitFor(id), "const divergent partial write completes");
  check(outLog.size() == 1 && outLog[0].write &&
        outLog[0].addr == K && outLog[0].strb == ~0ull &&
        wordOf(K) == 0x12345678u && wordOf(K + 4) == KV &&
        wordOf(K + 60) == KV && dut->io_stats_occupancy == 1 &&
        dut->io_stats_expansions == 1,
        "const divergent partial write: full merged line expanded + entry dropped");
  Line wantK = repeat(KV);
  wantK[0] = 0x12345678u;
  // The backing receives the full merged line on the expansion write.
  id = sendRead(K);
  check(waitFor(id), "expanded line read completes");
  check(resp[id].data == wantK && outLog.size() == 2 &&
        !outLog[1].write && outLog[1].addr == K,
        "expanded line: subsequent read comes from backing with merged data");

  // ---- 3. raw write/read forwarding and sideband preservation ------------
  const uint64_t R = 0x4100;
  Line raw = pattern(0x8000);
  mem[R] = raw;
  newPhase();
  outLog.clear();
  id = sendRead(R, 6);  // policy 6 (test field pass-through; L2 validates)
  check(waitFor(id), "raw read: forwarded and completes");
  check(outLog.size() == 1 && !outLog[0].write && outLog[0].addr == R &&
        outLog[0].policy == 6 && resp[id].data == raw,
        "raw read: data and sideband/id preserved through bypass path");
  Line raw2 = pattern(0x9000);
  id = sendWrite(R, raw2, ~0ull, 4);
  check(waitFor(id), "raw write: forwarded and completes");
  check(outLog.size() == 2 && outLog[1].write && outLog[1].addr == R &&
        outLog[1].policy == 4 && lineOf(R) == raw2,
        "raw write: non-compressible full line forwarded with full strobe");

  // ---- 4. atomic expansion ordering --------------------------------------
  const uint64_t A = 0x4200;
  newPhase();
  outLog.clear();
  id = sendWrite(A, repeat(0x22222222u), ~0ull);
  check(waitFor(id) && outLog.empty(), "atomic setup: const line absorbed");
  outLog.clear();
  const uint32_t occ0 = dut->io_stats_occupancy;
  const uint32_t at = sendAtomic(A + 8, 0, 5);
  check(waitFor(at), "atomic: completes");
  check(outLog.size() == 2 && outLog[0].write && outLog[0].strb == ~0ull &&
        outLog[0].addr == A && outLog[1].atomic && outLog[1].addr == A + 8 &&
        wordOf(A) == 0x22222222u && wordOf(A + 8) == 0x22222227u &&
        resp[at].data[0] == 0x22222222u &&
        dut->io_stats_occupancy == occ0 - 1,
        "atomic: compressed entry expanded to backing before RMW, old word returned");

  // ---- 5. bounded table, LRU eviction, refill ----------------------------
  resetDut();
  constexpr int N = 8;
  uint64_t bases[N];
  Line vals[N];
  for (int i = 0; i < N; i++) {
    bases[i] = 0x6000 + (uint64_t)i * 0x40;
    vals[i] = (i & 1) ? repeat(0x10000000u + (uint32_t)i) : zeros();
  }
  newPhase();
  outLog.clear();
  for (int i = 0; i < N; i++) {
    uint32_t w = sendWrite(bases[i], vals[i], ~0ull);
    check(waitFor(w), "table fill: compressed write completes");
  }
  check(outLog.empty() && dut->io_stats_occupancy == 8 &&
        dut->io_stats_peak == 8,
        "table fill: eight compressed entries absorbed, peak 8");
  // Touch entry 0 so entry 1 becomes the LRU victim.
  id = sendRead(bases[0]);
  check(waitFor(id) && resp[id].data == vals[0] && outLog.empty(),
        "table touch: entry 0 refreshed from metadata");
  const uint64_t B9 = 0x6800;
  Line v9 = repeat(0x77777777u);
  newPhase();
  outLog.clear();
  id = sendWrite(B9, v9, ~0ull);
  check(waitFor(id), "eviction: ninth compressed write completes");
  check(dut->io_stats_occupancy == 8 && dut->io_stats_evictions == 1 &&
        dut->io_stats_expansions == 1 && outLog.size() == 1 &&
        outLog[0].write && outLog[0].addr == bases[1] &&
        outLog[0].strb == ~0ull && lineOf(bases[1]) == vals[1],
        "eviction: oldest entry (1) expanded to backing, new entry stored");
  newPhase();
  outLog.clear();
  id = sendRead(bases[1]);
  check(waitFor(id) && resp[id].data == vals[1] && outLog.size() == 1 &&
        !outLog[0].write && outLog[0].addr == bases[1],
        "eviction: victim read refills from backing");
  id = sendRead(B9);
  check(waitFor(id) && resp[id].data == v9 && outLog.size() == 1,
        "eviction: new entry 9 reads from metadata");

  // ---- 6. drain at boundary ----------------------------------------------
  outLog.clear();
  newPhase();
  drainStart = true;
  step();
  check(dut->io_drainBusy != 0, "drain: starts busy");
  bool drained = false;
  for (int i = 0; i < 5000; i++) {
    step();
    if (dut->io_drainDone) { drained = true; break; }
  }
  check(drained && dut->io_stats_occupancy == 0 && !dut->io_drainBusy,
        "drain: completes and empties compressed table");
  check(outLog.size() == 8 && dut->io_stats_drainEntries == 8 &&
        dut->io_stats_expansions >= 9,
        "drain: eight entries expanded to backing");
  bool allDrained = true;
  for (int i = 0; i < N; i++) {
    if (i == 1) continue;
    if (!sameLine(lineOf(bases[i]), vals[i])) allDrained = false;
  }
  if (!sameLine(lineOf(B9), v9)) allDrained = false;
  check(allDrained, "drain: backing contents match every drained entry");

  // ---- 7. disable drains then transparent bypass -------------------------
  resetDut();
  const uint64_t D = 0x7000;
  newPhase();
  outLog.clear();
  id = sendWrite(D, zeros(), ~0ull);
  check(waitFor(id) && outLog.empty() && dut->io_stats_occupancy == 1,
        "disable setup: one compressed entry");
  enable = false;
  outLog.clear();
  bool drained2 = false;
  for (int i = 0; i < 5000; i++) {
    step();
    if (outLog.size() == 1 && lineOf(D) == zeros() &&
        dut->io_stats_occupancy == 0) {
      drained2 = true;
      break;
    }
  }
  check(drained2, "disable: automatic drain expands entry to backing");
  // Now disabled and empty: transparent combinational bypass.
  const uint64_t P = 0x7100;
  Line rp = pattern(0x4242);
  mem[P] = rp;
  newPhase();
  outLog.clear();
  id = sendRead(P);
  check(waitFor(id), "disable bypass: read completes");
  check(outLog.size() == 1 && !outLog[0].write &&
        resp[id].data == rp,
        "disable bypass: request/response pass through directly");
  enable = true;
  idle(2);

  // ---- 8. host coherence gating -----------------------------------------
  resetDut();
  const uint64_t C = 0x8000;
  newPhase();
  outLog.clear();
  id = sendWrite(C, repeat(0x33333333u), ~0ull);
  check(waitFor(id) && outLog.empty(), "coh setup: compressed line stored");
  outLog.clear();
  cohValid = true;
  cohAddr = C + 8;
  l2CohDone = false;
  idle(3);
  check(!dut->io_cohDone && outLog.empty(),
        "coh: waits for l2CohDone before expanding/reporting done");
  l2CohDone = true;
  bool cohDone = false;
  for (int i = 0; i < 1000; i++) {
    step();
    if (dut->io_cohDone) { cohDone = true; break; }
  }
  check(cohDone && outLog.size() == 1 && outLog[0].write &&
        outLog[0].addr == C && outLog[0].strb == ~0ull &&
        dut->io_stats_occupancy == 0,
        "coh: expands matching entry then asserts cohDone");
  cohValid = false;
  l2CohDone = false;
  idle(2);
  check(!dut->io_cohDone, "coh: done drops when aperture closes");
  // No matching entry: done immediately after l2CohDone.
  cohValid = true;
  cohAddr = 0x8800;
  l2CohDone = false;
  idle(1);
  check(!dut->io_cohDone, "coh no-match: still waits for l2CohDone");
  l2CohDone = true;
  idle(2);
  check(dut->io_cohDone && outLog.size() == 1,
        "coh no-match: reports done without a backing write");
  cohValid = false;
  l2CohDone = false;
  idle(1);

  // ---- 9. counter clear --------------------------------------------------
  const uint32_t cw = dut->io_stats_compressedWrites;
  const uint32_t aw = dut->io_stats_avoidedWrites;
  const uint32_t arb = dut->io_stats_avoidedReadBytes;
  const uint32_t ex = dut->io_stats_expansions;
  const uint32_t ev = dut->io_stats_evictions;
  const uint32_t br = dut->io_stats_backingReqs;
  clearCounters = true;
  step();
  check(dut->io_stats_compressedWrites == 0 &&
        dut->io_stats_backingReqs == 0 && dut->io_stats_peak == 0 &&
        dut->io_stats_activeCycles == 0,
        "clear counters: resets extension evidence (table state untouched)");

  // ---- 10. S5.5 general class-2 (alternating word pair) compression -----
  resetDut();
  generalEnable = true;
  const uint64_t G = 0x9000;
  Line alt{};
  for (int i = 0; i < 16; i++) alt[i] = (i & 1) ? 0x22222222u : 0x11111111u;
  newPhase();
  outLog.clear();
  id = sendWrite(G, alt, ~0ull, 0);
  check(waitFor(id) && outLog.empty(), "general: alt2 write absorbed");
  check(dut->io_stats_generalWrites >= 1,
        "general: generalWrites counter increments");
  newPhase();
  outLog.clear();
  id = sendRead(G, 0);
  check(waitFor(id) && outLog.empty() && sameLine(resp[id].data, alt),
        "general: alt2 read hit reconstructs exact line without backing read");
  check(dut->io_stats_generalReads >= 1,
        "general: generalReads counter increments");

  // General format disabled: alt2 falls back to ordinary backing write/read.
  resetDut();
  generalEnable = false;
  newPhase();
  outLog.clear();
  id = sendWrite(G, alt, ~0ull, 0);
  check(waitFor(id) && outLog.size() == 1 && outLog[0].write &&
        dut->io_stats_occupancy == 0,
        "general off: alt2 write forwards to backing");

  // ---- 11. policy no-allocate fallback ----------------------------------
  resetDut();
  generalEnable = true;
  globalPolicy = 2;  // no-allocate
  newPhase();
  outLog.clear();
  id = sendWrite(G + 0x100, alt, ~0ull, 0);
  check(waitFor(id) && outLog.size() == 1 && outLog[0].write &&
        dut->io_stats_occupancy == 0,
        "policy no-allocate: compressible write falls back to backing");
  check(dut->io_stats_policyFallbacks >= 1,
        "policy: policyFallbacks counter");
  globalPolicy = 0;
  // Per-request sideband no-allocate (encoding 3) uses the same eligibility
  // fallback without changing the global policy.
  newPhase();
  outLog.clear();
  id = sendWrite(G + 0x200, alt, ~0ull, 3);
  check(waitFor(id) && outLog.size() == 1 && outLog[0].write &&
        outLog[0].policy == 3 && dut->io_stats_occupancy == 0,
        "policy sideband no-allocate: compressible write forwards to backing");
  check(dut->io_stats_policyFallbacks >= 2,
        "policy sideband: policyFallbacks counter");

  // ---- 12. policy evict-first age ---------------------------------------
  resetDut();
  generalEnable = true;
  for (int k = 0; k < 8; k++) {
    newPhase();
    id = sendWrite(0xA000 + k * 64, repeat(0x100 + k), ~0ull, 0);
    check(waitFor(id), "evict-first setup fill");
  }
  check(dut->io_stats_occupancy == 8, "evict-first: table full");
  newPhase();
  id = sendWrite(0xA000, repeat(0x777), ~0ull, 2);  // evict-first sideband
  check(waitFor(id), "evict-first: mark entry age");
  newPhase();
  outLog.clear();
  id = sendWrite(0xA800, alt, ~0ull, 0);
  check(waitFor(id) && outLog.size() == 1 && outLog[0].write &&
        outLog[0].addr == 0xA000,
        "evict-first: marked entry chosen as victim on next allocation");

  // ---- 13. corrupt metadata loud fault + fallback ------------------------
  resetDut();
  generalEnable = true;
  const uint64_t C2 = 0xB000;
  newPhase();
  id = sendWrite(C2, alt, ~0ull, 0);
  check(waitFor(id) && dut->io_stats_occupancy == 1,
        "meta fault setup: compressed line installed");
  metaInject = true;
  metaInjectAddr = C2;
  step();
  idle(2);
  newPhase();
  outLog.clear();
  id = sendRead(C2, 0);
  check(waitFor(id), "meta fault: corrupt read completes via backing");
  check(dut->io_metaFault && dut->io_metaFaults >= 1 &&
        dut->io_metaFaultCode == 1 && dut->io_metaFaultAddr == C2 &&
        dut->io_stats_occupancy == 0 && outLog.size() == 1 && !outLog[0].write,
        "meta fault: loud sticky fault, drop, and backing fallback");
  metaFaultClear = true;
  step();
  check(!dut->io_metaFault, "meta fault: clear drops sticky fault");

  // Corrupt the next store via injection when no live entry matches.
  metaInject = true;
  metaInjectAddr = 0xDEAD00;
  step();
  newPhase();
  id = sendWrite(0xB800, repeat(0x55), ~0ull, 0);
  check(waitFor(id), "meta next-store: installs corrupt metadata entry");
  newPhase();
  outLog.clear();
  id = sendRead(0xB800, 0);
  check(waitFor(id) && dut->io_metaFaults >= 2 && dut->io_stats_occupancy == 0,
        "meta next-store: detected on read and dropped");

  // ---- 14. general drain/sync expansion then read ------------------------
  resetDut();
  generalEnable = true;
  newPhase();
  id = sendWrite(0xC000, alt, ~0ull, 0);
  check(waitFor(id) && outLog.empty(), "drain general setup");
  newPhase();
  outLog.clear();
  drainStart = true;
  bool drainDone = false;
  for (int i = 0; i < 1000; i++) {
    step();
    if (dut->io_drainDone) { drainDone = true; break; }
  }
  check(drainDone && outLog.size() == 1 && outLog[0].write &&
        sameLine(outLog[0].data, alt) && dut->io_stats_occupancy == 0,
        "drain general: full expanded line written and table empty");
  newPhase();
  outLog.clear();
  id = sendRead(0xC000, 0);
  check(waitFor(id) && resp[id].data == alt,
        "drain general: backing preserves expanded data");

  std::printf("comp-tb summary: cycles=%llu compressed_writes=%u "
              "avoid_writes=%u avoid_rb=%u expansions=%u evictions=%u "
              "backing_reqs=%u general_w=%u general_r=%u meta_faults=%u\n",
              (unsigned long long)cycles, cw, aw, arb, ex, ev, br,
              dut->io_stats_generalWrites, dut->io_stats_generalReads,
              dut->io_metaFaults);
  if (failures) {
    std::printf("FAIL comp-tb: %d check(s) failed\n", failures);
    delete dut;
    return 1;
  }
  std::printf("PASS comp-tb: compressed backing absorption, read elision, "
              "expansion, eviction, drain, disable, coherence and evidence\n");
  delete dut;
  return 0;
}
