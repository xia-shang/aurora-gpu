// H5: compressed backing / write-back / policy-sideband stress and coherence
// race bench (CompressedBackingGen -> CompressedBacking.sv).
//
// Runs directed cross-feature races plus deterministic seeded stress against
// an independent sequential reference memory, checks absorption/expansion
// counters, bounded 8-entry LRU, drain/disable bypass, host-coherence gating,
// counter clear and policy/id sideband preservation.

#include "VCompressedBacking.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <vector>

static VCompressedBacking *dut = nullptr;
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
static uint32_t wordOf(const std::map<uint64_t, Line> &m, uint64_t addr) {
  return lineOf(m, addr)[(addr & 63) / 4];
}
static void setWord(std::map<uint64_t, Line> &m, uint64_t addr, uint32_t v) {
  m[addr & ~63ull][(addr & 63) / 4] = v;
}

struct Req {
  uint32_t id = 0;
  uint64_t addr = 0;
  bool write = false, atomic = false;
  Line data{};
  uint64_t strb = 0;
  uint32_t op = 0, size = 2, policy = 0;
  uint64_t operand = 0;
};
struct Resp { bool got = false; Line data{}; uint32_t id = 0; };
struct OutRec { uint64_t addr = 0; bool write = false, atomic = false;
                uint32_t id = 0, policy = 0; };
static std::deque<Req> inQ;
static std::map<uint32_t, Resp> resp;
static std::vector<OutRec> outLog;
static uint32_t nextId = 1;

static bool enable = true, drainStart = false, clearCounters = false;
static bool cohValid = false, l2CohDone = false;
static uint64_t cohAddr = 0;
struct Ext { bool valid = false; Line data{}; uint32_t id = 0; };
static Ext ext;

static void newPhase() {
  resp.clear(); nextId = 1; inQ.clear(); outLog.clear();
}
static void enqueue(const Req &r) { inQ.push_back(r); }
static uint32_t sendRead(uint64_t addr, uint32_t policy = 0) {
  Req r; r.id = nextId++; r.addr = addr; r.policy = policy; enqueue(r); return r.id;
}
static uint32_t sendWrite(uint64_t addr, const Line &d, uint64_t strb,
                          uint32_t policy = 0) {
  Req r; r.id = nextId++; r.addr = addr; r.write = true; r.data = d;
  r.strb = strb; r.policy = policy; enqueue(r); return r.id;
}
static uint32_t sendAtomic(uint64_t addr, uint32_t op, uint32_t operand,
                           uint32_t policy = 0) {
  Req r; r.id = nextId++; r.addr = addr; r.atomic = true; r.op = op;
  r.operand = operand; r.policy = policy; enqueue(r); return r.id;
}

static void drive() {
  dut->io_enable = enable ? 1 : 0;
  dut->io_drainStart = drainStart ? 1 : 0;
  dut->io_clearCounters = clearCounters ? 1 : 0;
  dut->io_cohValid = cohValid ? 1 : 0;
  dut->io_cohAddr = cohAddr;
  dut->io_l2CohDone = l2CohDone ? 1 : 0;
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
    uint32_t oldv = wordOf(mem, r.addr);
    uint32_t newv = oldv;
    if (r.op == 0) newv = oldv + (uint32_t)r.operand;
    else if (r.op == 6) newv = (uint32_t)r.operand;
    setWord(mem, r.addr, newv);
    respData[0] = oldv;
  } else if (r.write) {
    for (int i = 0; i < 64; i++) {
      if (!((r.strb >> i) & 1ull)) continue;
      uint64_t a = (r.addr & ~63ull) + i;
      uint32_t w = (a & 63) / 4, sh = 8 * (a & 3);
      Line &l = mem[a & ~63ull];
      l[w] = (l[w] & ~(0xffu << sh)) |
             (((r.data[i / 4] >> sh) & 0xffu) << sh);
    }
  } else {
    respData = lineOf(mem, r.addr);
  }
}

static void step() {
  dut->clock = 0; dut->eval();
  drive(); dut->eval();
  const bool inFire = dut->io_in_req_valid && dut->io_in_req_ready;
  const bool inRespFire = dut->io_in_resp_valid && dut->io_in_resp_ready;
  const bool outFire = dut->io_out_req_valid && dut->io_out_req_ready;
  const bool outRespFire = dut->io_out_resp_valid && dut->io_out_resp_ready;
  if (inFire) inQ.pop_front();
  if (inRespFire) {
    Resp rr; rr.got = true;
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
    OutRec o{r.addr, r.write, r.atomic, r.id, r.policy};
    outLog.push_back(o);
    ext = Ext{};
    ext.valid = true;
    ext.id = r.id;
    applyOut(r, ext.data);
  }
  dut->clock = 1; dut->eval();
  cycles++;
  drainStart = false;
  clearCounters = false;
}

static bool waitForVec(const std::vector<uint32_t> &ids, int maxCycles = 60000) {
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
static bool waitFor(uint32_t id, int maxCycles = 20000) {
  return waitForVec({id}, maxCycles);
}
static void idle(int n) { for (int i = 0; i < n; i++) step(); }

static void resetDut() {
  newPhase();
  ext = Ext{};
  mem.clear(); refMem.clear();
  enable = true; drainStart = false; clearCounters = false;
  cohValid = false; l2CohDone = false; cohAddr = 0;
  for (int i = 0; i < 6; i++) {
    dut->clock = 0; dut->eval();
    dut->reset = 1;
    drive(); dut->eval();
    dut->clock = 1; dut->eval();
    cycles++;
  }
  dut->reset = 0; dut->eval();
  idle(3);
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

// Sequential reference apply: mirrors the visible contract independent of
// whether the line is currently compressed or expanded.
static void refApply(const Req &r) {
  if (r.atomic) {
    uint32_t oldv = wordOf(refMem, r.addr);
    uint32_t nv = oldv + (uint32_t)r.operand;
    setWord(refMem, r.addr, nv);
  } else if (r.write) {
    Line &l = refMem[r.addr & ~63ull];
    for (int i = 0; i < 64; i++) {
      if (!((r.strb >> i) & 1ull)) continue;
      uint64_t a = (r.addr & ~63ull) + i;
      uint32_t w = (a & 63) / 4, sh = 8 * (a & 3);
      l[w] = (l[w] & ~(0xffu << sh)) |
             (((r.data[i / 4] >> sh) & 0xffu) << sh);
    }
  }
}

// --- 3. Seeded random stress vs sequential reference + drain.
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

static void emitTrace(uint32_t seed, int ops, const std::string &digest) {
  std::printf("H5TRACE {\"seed\":%u,\"ops\":%d,\"compressed_writes\":%u,"
              "\"avoided_writes\":%u,\"read_hits\":%u,\"expansions\":%u,"
              "\"evictions\":%u,\"backing_reqs\":%u,\"backing_reads\":%u,"
              "\"backing_writes\":%u,\"occupancy\":%u,\"digest\":\"%s\"}\n",
              seed, ops, dut->io_stats_compressedWrites,
              dut->io_stats_avoidedWrites, dut->io_stats_readHits,
              dut->io_stats_expansions, dut->io_stats_evictions,
              dut->io_stats_backingReqs, dut->io_stats_backingReads,
              dut->io_stats_backingWrites, dut->io_stats_occupancy,
              digest.c_str());
}

static void refApplyFixed(const Req &r) {
  if (r.atomic) {
    uint32_t oldv = wordOf(refMem, r.addr);
    uint32_t nv = (r.op == 6) ? (uint32_t)r.operand
                              : oldv + (uint32_t)r.operand;
    setWord(refMem, r.addr, nv);
  } else if (r.write) {
    Line &l = refMem[r.addr & ~63ull];
    for (int i = 0; i < 64; i++) {
      if (!((r.strb >> i) & 1ull)) continue;
      uint64_t a = (r.addr & ~63ull) + i;
      uint32_t w = (a & 63) / 4, sh = 8 * (a & 3);
      l[w] = (l[w] & ~(0xffu << sh)) |
             (((r.data[i / 4] >> sh) & 0xffu) << sh);
    }
  }
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCompressedBacking;
  resetDut();
  check(dut->io_stats_entries == 8 && dut->io_stats_occupancy == 0,
        "reset 8-entry empty table");

  // --- 1. Coherence race: host update during a matching compressed-line
  // expansion; a queued read must not be accepted mid-expansion and must see
  // the host-updated backing word after release.
  {
    resetDut();
    newPhase();
    const uint64_t C = 0x4000;
    uint32_t wid = sendWrite(C, repeat(0x55555555u), ~0ull, 1);
    check(waitFor(wid) && outLog.empty() && dut->io_stats_occupancy == 1,
          "coh race setup: compressed const line absorbed");
    newPhase();
    outLog.clear();
    cohValid = true; cohAddr = C; l2CohDone = true;
    idle(1);  // coherence begins matching expansion
    uint32_t rid = sendRead(C, 2);  // queued while expansion is active
    bool sawExpand = false;
    for (int i = 0; i < 100; i++) {
      step();
      if (!outLog.empty() && outLog[0].write && outLog[0].addr == C) {
        sawExpand = true;
        // Host overwrites the backing line after sidecar expansion write.
        Line hostLine = lineOf(mem, C);
        hostLine[3] = 0xDEADBEEF;
        mem[C] = hostLine;
        break;
      }
    }
    check(sawExpand, "coh race: matching compressed entry expanded");
    check(resp.count(rid) == 0, "coh race: queued request not accepted mid-expansion");
    cohValid = false; l2CohDone = false;
    bool cohDone = false;
    for (int i = 0; i < 2000; i++) {
      step();
      if (dut->io_cohDone) { cohDone = true; break; }
    }
    check(waitFor(rid), "coh race: queued read completes after release");
    Line want = lineOf(mem, C);
    check(resp[rid].data == want && want[3] == 0xDEADBEEF,
          "coh race: queued read observes host-updated line, no stale data");
    check(dut->io_stats_occupancy == 0 && cohDone,
          "coh race: sidecar entry dropped and done pulsed");
    idle(2);
    check(!dut->io_cohDone, "coh done drops when aperture closes");
  }

  // --- 2. Directed absorption / expansion / atomic / sideband matrix.
  {
    resetDut();
    newPhase();
    const uint64_t Z = 0x4040, K = 0x4080;
    uint32_t id = sendWrite(Z, Line{}, ~0ull, 5);
    check(waitFor(id) && outLog.empty() && resp[id].data == Line{},
          "zero full write absorbed with policy sideband preserved");
    id = sendRead(Z + 12, 3);
    check(waitFor(id) && resp[id].data == Line{} && outLog.empty(),
          "zero read hit synthesized without backing request");
    id = sendWrite(K, repeat(0x12345678u), ~0ull, 0);
    check(waitFor(id) && outLog.empty(), "constant full write absorbed");
    Line partial = repeat(0x12345678u);
    partial[0] = 0x11111111u;
    id = sendWrite(K, partial, 0xF, 7);
    check(waitFor(id) && outLog.size() == 1 && outLog[0].write &&
          wordOf(mem, K) == 0x11111111u &&
          wordOf(mem, K + 4) == 0x12345678u &&
          dut->io_stats_expansions == 1,
          "divergent partial write expands full merged line");
    id = sendAtomic(K + 16, 0, 5, 4);
    check(waitFor(id) && resp[id].data[0] == 0x12345678u &&
          wordOf(mem, K + 16) == 0x1234567du && outLog.back().atomic,
          "atomic expansion/RMW preserves old word and policy sideband");
  }

  // --- 3. Seeded random stress vs sequential reference + drain.
  const uint32_t seeds[] = {1, 7, 42, 123, 0x1337};
  for (uint32_t seed : seeds) {
    resetDut();
    std::vector<uint64_t> lines;
    for (int i = 0; i < 20; i++) {
      uint64_t a = 0x8000 + (uint64_t)i * 0x80;
      lines.push_back(a);
      Line init = (i % 4 == 0) ? Line{} :
                  ((i % 4 == 1) ? repeat(0x10000000u + i) :
                   pattern(0x20000000u + i * 0x100u));
      mem[a] = init; refMem[a] = init;
    }
    // Reset nextId after seeding via direct map writes.
    uint32_t rs = seed * 2654435761u + 99u;
    auto rng = [&]() -> uint32_t {
      rs = rs * 1664525u + 1013904223u;
      return rs;
    };
    int ops = 0;
    for (int round = 0; round < 12; round++) {
      newPhase();
      int n = 2 + (int)(rng() % 5);
      std::vector<Req> reqs;
      std::vector<Line> wants;
      for (int k = 0; k < n; k++) {
        uint64_t base = lines[rng() % lines.size()];
        uint32_t kind = rng() % 10;
        Req r; r.id = nextId++;
        r.policy = rng() % 8;
        Line want{};
        if (kind < 4) {
          r.addr = base + 4ull * (rng() % 16);
          r.write = true;
          uint64_t strb = ((uint64_t)rng() << 32) | rng();
          if ((rng() % 4) == 0) strb = ~0ull;
          if ((rng() % 6) == 0) {
            r.strb = ~0ull;
            uint32_t v = rng();
            if (rng() & 1) r.data = repeat(v);
            else r.data = Line{};
          } else {
            for (int i = 0; i < 16; i++) r.data[i] = rng();
            r.strb = strb;
          }
          refApplyFixed(r);
        } else if (kind < 7) {
          r.atomic = true;
          r.op = (rng() & 1) ? 6 : 0;
          r.addr = base + 4ull * (rng() % 16);
          r.operand = rng();
          want[0] = wordOf(refMem, r.addr);
          refApplyFixed(r);
        } else {
          r.addr = base + 4ull * (rng() % 16);
          want = lineOf(refMem, r.addr);
        }
        reqs.push_back(r);
        wants.push_back(want);
        enqueue(r);
      }
      std::vector<uint32_t> ids;
      for (auto &r : reqs) ids.push_back(r.id);
      bool ok = waitForVec(ids);
      bool dataOk = ok;
      for (size_t k = 0; k < reqs.size(); k++) {
        const Resp &rr = resp[reqs[k].id];
        if (!rr.got) { dataOk = false; break; }
        if (reqs[k].atomic) {
          if (rr.data[0] != wants[k][0]) dataOk = false;
        } else if (!reqs[k].write) {
          if (rr.data != wants[k]) dataOk = false;
        }
      }
      if (!dataOk) {
        std::fprintf(stderr, "seed %u round %d data mismatch\n", seed, round);
        failures++;
      }
      ops += n;
    }
    check(dut->io_stats_occupancy <= 8 && dut->io_stats_peak <= 8 &&
          dut->io_stats_backingReqs ==
            dut->io_stats_backingReads + dut->io_stats_backingWrites,
          "seeded stress counters bounded/consistent");
    // Drain all compressed entries and compare backing memory to reference.
    uint64_t drainT0 = cycles;
    drainStart = true;
    step();
    bool drained = false;
    for (int i = 0; i < 20000; i++) {
      step();
      if (dut->io_drainDone) { drained = true; break; }
    }
    check(drained && dut->io_stats_occupancy == 0 &&
          cycles - drainT0 < 20000,
          "seeded stress drain completes bounded");
    bool memOk = true;
    for (uint64_t base : lines)
      if (lineOf(mem, base) != lineOf(refMem, base)) memOk = false;
    check(memOk, "seeded stress drained backing matches sequential reference");
    std::string dig = hashMem(lines);
    emitTrace(seed, ops, dig);
  }

  // --- 4. Disable-triggered drain, bypass, coherence no-match and clear.
  {
    resetDut();
    newPhase();
    uint32_t wid = sendWrite(0x9000, zeros(), ~0ull, 6);
    check(waitFor(wid) && dut->io_stats_occupancy == 1,
          "disable drain setup: compressed entry");
    outLog.clear();
    enable = false;
    bool drained = false;
    for (int i = 0; i < 2000; i++) {
      step();
      if (dut->io_stats_occupancy == 0 && !dut->io_drainBusy &&
          !outLog.empty()) { drained = true; break; }
    }
    check(drained && outLog[0].write && outLog[0].addr == 0x9000,
          "disable drains compressed entry to backing store");
    newPhase();
    Line bypass = pattern(0x13579BDFu);
    mem[0x9040] = bypass;
    uint32_t bid = sendRead(0x9040, 3);
    check(waitFor(bid) && resp[bid].data == bypass && outLog.size() == 1 &&
          outLog[0].policy == 3,
          "disabled transparent bypass preserves data and policy sideband");
    enable = true; idle(2);
    newPhase();
    cohValid = true; cohAddr = 0x9800; l2CohDone = true;
    bool noMatchDone = false;
    for (int i = 0; i < 20; i++) { step(); if (dut->io_cohDone) { noMatchDone = true; break; } }
    check(noMatchDone && outLog.empty(),
          "coherence no-match reports done with no backing write");
    cohValid = false; l2CohDone = false; idle(2);
    uint32_t cw = dut->io_stats_compressedWrites;
    uint32_t bw = dut->io_stats_backingWrites;
    clearCounters = true; step();
    check(dut->io_stats_compressedWrites == 0 &&
          dut->io_stats_backingWrites == 0 &&
          cw >= 0 && bw >= 0,
          "counter clear resets extension evidence");
  }

  if (failures == 0)
    std::printf("PASS h5_cache_stress: checks=%d cycles=%llu\n", checks,
                (unsigned long long)cycles);
  else
    std::fprintf(stderr, "h5_cache_stress: %d failure(s)\n", failures);
  delete dut;
  return failures == 0 ? 0 : 1;
}
