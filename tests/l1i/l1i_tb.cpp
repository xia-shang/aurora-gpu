// Verilator unit testbench for the G3.5 v2 L1I.
//
// The bench instantiates the L1I standalone (L1IGen: 32 KiB, 2-way, 64 B
// lines, 4 MSHRs) and drives a fetch stream that the single-outstanding core
// cannot currently produce. It covers:
//
//   * cold miss and warm hit, with PA tagging (the virtual PC is ignored);
//   * two-way set associativity and exact-LRU eviction;
//   * same-line MSHR merge (one external fill for two fetches);
//   * a hit serviced while a fill is outstanding (hit-under-miss);
//   * a queued miss waiting when every MSHR entry is busy (mshr_full);
//   * flush poisoning an in-flight fill: the original fetch completes but the
//     line is not installed, so the next fetch refills;
//   * the full 512-bit line fill: all eight instruction pairs become hits.
//
// Build and run with tests/l1i/run.sh.

#include "VL1I.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <vector>

static VL1I *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

// ---------------------------------------------------------------- memory model
static std::map<uint64_t, std::array<uint32_t, 16>> mem;

static std::array<uint32_t, 16> lineOf(uint64_t addr) {
  auto it = mem.find(addr & ~63ull);
  if (it == mem.end()) return std::array<uint32_t, 16>{};
  return it->second;
}
static void initLine(uint64_t addr, uint32_t seed) {
  auto &l = mem[addr & ~63ull];
  for (int i = 0; i < 16; i++) l[i] = seed + (uint32_t)i;
}

// ------------------------------------------------------------- request stream
struct Req {
  uint32_t id;
  uint64_t paddr;
  uint32_t pc;
  uint64_t expect;
};

static std::deque<Req> inQ;
static std::deque<uint32_t> sentOrder;
static std::map<uint32_t, uint64_t> resp;
static std::map<uint32_t, uint64_t> expectById;
static uint32_t nextId = 1;

static uint64_t expectedInst(uint64_t paddr) {
  const auto line = lineOf(paddr);
  const uint32_t pair = (paddr >> 3) & 7;
  return (uint64_t)line[pair * 2] | ((uint64_t)line[pair * 2 + 1] << 32);
}

static uint32_t sendFetch(uint64_t paddr, uint32_t pc = 0) {
  Req r{};
  r.id = nextId++;
  r.paddr = paddr;
  r.pc = pc;
  r.expect = expectedInst(paddr);
  expectById[r.id] = r.expect;
  inQ.push_back(r);
  return r.id;
}

// ------------------------------------------------------------- memory pipeline
static constexpr int MEM_LATENCY = 4;
static int memLatency = MEM_LATENCY;
static bool memOutstanding = false;
static bool memRespValid = false;
static int memTimer = 0;
static std::array<uint32_t, 16> memRespWords{};
static uint32_t memReads = 0;
static uint32_t memWrites = 0;

static void onMemRequest() {
  const uint64_t addr = dut->io_mem_req_bits_addr;
  if (dut->io_mem_req_bits_write || dut->io_mem_req_bits_atomic) memWrites++;
  memReads++;
  memRespWords = lineOf(addr);
  memOutstanding = true;
  memTimer = memLatency;
  memRespValid = false;
}

// --------------------------------------------------------------------- driving
static bool flushPulse = false;

static void driveInputs() {
  dut->io_perfClear = 0;
  dut->io_flush = flushPulse ? 1 : 0;

  dut->io_req_valid = inQ.empty() ? 0 : 1;
  if (!inQ.empty()) {
    dut->io_req_bits_pc = inQ.front().pc;
    dut->io_req_bits_paddr = inQ.front().paddr;
  }
  dut->io_resp_ready = 1;

  dut->io_mem_req_ready = memOutstanding ? 0 : 1;
  dut->io_mem_resp_valid = memRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++)
    dut->io_mem_resp_bits_data[i] = memRespWords[i];
  dut->io_mem_resp_bits_id = 0;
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
    if (sentOrder.empty()) {
      check(false, "response without a matching request");
    } else {
      const uint32_t id = sentOrder.front();
      sentOrder.pop_front();
      resp[id] = (uint64_t)dut->io_resp_bits_inst;
      if ((uint64_t)dut->io_resp_bits_inst != expectById[id]) {
        std::printf("FAIL response id=%u inst=%016llx expected=%016llx\n", id,
                    (unsigned long long)dut->io_resp_bits_inst,
                    (unsigned long long)expectById[id]);
        failures++;
      }
      if (dut->io_resp_bits_fault) {
        check(false, "unexpected instruction-fetch fault");
      }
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
    if (memTimer == 0) memRespValid = true;
  }
  flushPulse = false;
}

static void resetDut() {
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

static bool waitFor(const std::vector<uint32_t> &ids, int maxCycles = 40000) {
  const uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    bool all = inQ.empty();
    for (uint32_t id : ids)
      if (!resp.count(id)) all = false;
    if (all) return true;
    step();
  }
  std::printf("timeout: cycles=%llu inQ=%zu sentQ=%zu "
              "req=%u hit=%u miss=%u memreq=%u mshr_full=%u\n",
              (unsigned long long)cycles, inQ.size(), sentOrder.size(),
              dut->io_stats_reqs, dut->io_stats_hits, dut->io_stats_misses,
              dut->io_stats_memReqs, dut->io_stats_mshrFull);
  for (uint32_t id : ids)
    if (!resp.count(id))
      std::printf("timeout: missing id=%u\n", id);
  return false;
}

static void idle(int n = 6) {
  for (int i = 0; i < n; i++) step();
}

static void doFlush() {
  flushPulse = true;
  step();
  flushPulse = false;
  idle(4);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VL1I;
  resetDut();

  std::printf("l1i: sets=%u ways=%u mshr=%u line_bytes=%u\n",
              dut->io_stats_sets, dut->io_stats_ways,
              dut->io_stats_mshrEntries, dut->io_stats_lineBytes);
  check(dut->io_stats_sets == 256 && dut->io_stats_ways == 2 &&
        dut->io_stats_mshrEntries == 4 && dut->io_stats_lineBytes == 64,
        "geometry: 256 sets x 2 ways, 4 MSHRs, 64 B lines");

  // ---- cold miss, warm hit, PA tagging ------------------------------------
  doFlush();
  const uint64_t A = 0x0000;
  initLine(A, 0x1000);
  const uint32_t bReqs = dut->io_stats_reqs;
  const uint32_t bHits = dut->io_stats_hits;
  const uint32_t bMisses = dut->io_stats_misses;
  const uint32_t bMemReqs = dut->io_stats_memReqs;
  const uint32_t bMemBytes = dut->io_stats_memBytes;
  const uint32_t bReads = memReads;
  const uint32_t r0 = sendFetch(A, 0x11110000);
  check(waitFor({r0}), "hit/miss: cold fetch completes");
  // Same physical line, different virtual PCs: the L1I is PA-tagged.
  const uint64_t B = 0x4000;
  initLine(B, 0x2000);
  const uint32_t r1 = sendFetch(A + 8, 0xdead0000);
  check(waitFor({r1}), "hit/miss: warm pair fetch completes");
  check(resp[r0] == (((uint64_t)0x1001 << 32) | 0x1000) &&
        resp[r1] == (((uint64_t)0x1003 << 32) | 0x1002),
        "hit/miss: 64-bit instruction pair data is correct");
  check(dut->io_stats_reqs == bReqs + 2 &&
        dut->io_stats_hits == bHits + 1 &&
        dut->io_stats_misses == bMisses + 1,
        "hit/miss: one cold miss followed by one warm hit");
  check(dut->io_stats_memReqs == bMemReqs + 1 &&
        dut->io_stats_memBytes == bMemBytes + 64 &&
        dut->io_stats_lineFills == 1,
        "hit/miss: one 64 B external fill");
  check(memReads == bReads + 1, "hit/miss: exactly one external read");
  check(resp[r1] == expectedInst(A + 8),
        "hit/miss: PA tag ignores the virtual PC");

  // ---- 2-way associativity and exact-LRU eviction ------------------------
  doFlush();
  const uint64_t A1 = 0x0000;  // set 0, tag 0
  const uint64_t B1 = 0x4000;  // set 0, tag 1
  const uint64_t C1 = 0x8000;  // set 0, tag 2
  initLine(A1, 0x3000);
  initLine(B1, 0x4000);
  initLine(C1, 0x5000);
  const uint32_t a1 = sendFetch(A1);
  const uint32_t b1 = sendFetch(B1);
  check(waitFor({a1, b1}), "assoc: two same-set cold misses complete");
  check(resp[a1] == expectedInst(A1) && resp[b1] == expectedInst(B1),
        "assoc: both ways return their line data");
  const uint32_t ev0 = dut->io_stats_evictions;
  const uint32_t hits0 = dut->io_stats_hits;
  const uint32_t misses0 = dut->io_stats_misses;
  const uint32_t a1b = sendFetch(A1 + 8);  // refresh A1 -> B1 is LRU
  check(waitFor({a1b}), "assoc: refreshed line hits");
  check(resp[a1b] == expectedInst(A1 + 8), "assoc: refreshed line data");
  const uint32_t c1 = sendFetch(C1);
  check(waitFor({c1}), "assoc: third same-set line completes");
  check(dut->io_stats_evictions == ev0 + 1,
        "assoc: the third line evicted exactly one way");
  const uint32_t a1c = sendFetch(A1);
  const uint32_t b1c = sendFetch(B1);
  check(waitFor({a1c, b1c}), "assoc: LRU discrimination fetches complete");
  check(resp[a1c] == expectedInst(A1) && resp[b1c] == expectedInst(B1),
        "assoc: both lines return correct data after eviction");
  check(dut->io_stats_hits == hits0 + 2 &&
        dut->io_stats_misses == misses0 + 2,
        "assoc: A1/A1-refresh hit, C1/B1 refilled (one LRU eviction)");

  // ---- same-line MSHR merge ----------------------------------------------
  doFlush();
  const uint64_t X = 0x140;  // line 5, set 5
  initLine(X, 0x6000);
  memLatency = 20;
  const uint32_t mr0 = memReads;
  const uint32_t mg0 = dut->io_stats_mshrMerges;
  const uint32_t x0 = sendFetch(X);
  idle(2);
  const uint32_t x1 = sendFetch(X + 8);
  check(waitFor({x0, x1}), "merge: two same-line misses complete");
  check(dut->io_stats_mshrMerges >= mg0 + 1,
        "merge: the second miss merged into the in-flight MSHR");
  check(memReads == mr0 + 1, "merge: exactly one external fill");
  check(resp[x0] == expectedInst(X) && resp[x1] == expectedInst(X + 8),
        "merge: both pairs return the line data");
  memLatency = MEM_LATENCY;

  // ---- hit under miss ----------------------------------------------------
  doFlush();
  const uint64_t Y = 0x1C0;  // line 7,  set 7
  const uint64_t Z = 0x2C0;  // line 11, set 11
  initLine(Y, 0x7000);
  initLine(Z, 0x8000);
  const uint32_t ypre = sendFetch(Y);
  check(waitFor({ypre}), "hum: resident line preloaded");
  memLatency = 20;
  const uint32_t hum0 = dut->io_stats_hitUnderMiss;
  const uint32_t z0 = sendFetch(Z);
  idle(3);
  const uint32_t y0 = sendFetch(Y + 8);
  check(waitFor({z0, y0}), "hum: miss and concurrent hit complete");
  check(dut->io_stats_hitUnderMiss >= hum0 + 1,
        "hum: a hit was serviced while a fill was outstanding");
  check(resp[z0] == expectedInst(Z) && resp[y0] == expectedInst(Y + 8),
        "hum: both fetches return correct data");
  memLatency = MEM_LATENCY;

  // ---- MSHR full stall ---------------------------------------------------
  doFlush();
  const uint64_t M0 = 0x040;  // set 1
  const uint64_t M1 = 0x0C0;  // set 3
  const uint64_t M2 = 0x140;  // set 5
  const uint64_t M3 = 0x1C0;  // set 7
  const uint64_t M4 = 0x240;  // set 9
  initLine(M0, 0x9000);
  initLine(M1, 0xA000);
  initLine(M2, 0xB000);
  initLine(M3, 0xC000);
  initLine(M4, 0xD000);
  memLatency = 20;
  const uint32_t full0 = dut->io_stats_mshrFull;
  const std::vector<uint32_t> mIds = {
      sendFetch(M0), sendFetch(M1), sendFetch(M2), sendFetch(M3),
      sendFetch(M4)};
  check(waitFor(mIds), "mshr-full: five distinct misses complete");
  check(dut->io_stats_mshrFull > full0,
        "mshr-full: the fifth miss waited for a free MSHR");
  check(memReads >= 5, "mshr-full: all five lines were fetched");
  for (size_t i = 0; i < mIds.size(); i++)
    check(resp[mIds[i]] == expectedInst(0x040 + 0x80 * i),
          "mshr-full: queued fetch data is correct");
  memLatency = MEM_LATENCY;

  // ---- flush invalidates an in-flight fill -------------------------------
  doFlush();
  const uint64_t F = 0x2C0;  // line 11, set 11
  initLine(F, 0xE000);
  memLatency = 30;
  const uint32_t missesF = dut->io_stats_misses;
  const uint32_t fillsF = dut->io_stats_lineFills;
  const uint32_t readsF = memReads;
  const uint32_t f0 = sendFetch(F);
  idle(3);
  doFlush();
  check(waitFor({f0}), "flush: the pre-flush fetch still completes");
  check(resp[f0] == expectedInst(F),
        "flush: the pre-flush fetch returns its line data");
  check(dut->io_stats_lineFills == fillsF + 1,
        "flush: the external line read completed");
  memLatency = MEM_LATENCY;
  const uint32_t f1 = sendFetch(F + 8);
  check(waitFor({f1}), "flush: post-flush fetch completes");
  check(dut->io_stats_misses == missesF + 2,
        "flush: the post-flush fetch missed (poisoned fill not installed)");
  check(memReads == readsF + 2, "flush: the post-flush fetch refilled");
  check(resp[f1] == expectedInst(F + 8),
        "flush: the refill returns correct data");

  // ---- 512-bit line data: every pair hits after one fill -----------------
  doFlush();
  const uint64_t L = 0x340;  // line 13, set 13
  initLine(L, 0xF000);
  const uint32_t readsL = memReads;
  const uint32_t hitsL = dut->io_stats_hits;
  const uint32_t l0 = sendFetch(L);
  check(waitFor({l0}), "line: the cold pair completes");
  std::vector<uint32_t> lIds;
  for (int p = 1; p < 8; p++) lIds.push_back(sendFetch(L + 8 * p));
  check(waitFor(lIds), "line: all eight instruction pairs complete");
  for (int p = 0; p < 8; p++)
    check(resp[p == 0 ? l0 : lIds[p - 1]] == expectedInst(L + 8 * p),
          "line: pair data is correct");
  check(memReads == readsL + 1, "line: one external fill covers 64 B");
  check(dut->io_stats_hits == hitsL + 7,
        "line: the other seven pairs hit the filled line");

  std::printf(
      "l1i-tb summary: cycles=%llu req=%u hit=%u miss=%u mem_req=%u "
      "mem_bytes=%u line_fills=%u evict=%u mshr_alloc=%u mshr_merge=%u "
      "mshr_full=%u hum=%u ext_reads=%u ext_writes=%u\n",
      (unsigned long long)cycles, dut->io_stats_reqs, dut->io_stats_hits,
      dut->io_stats_misses, dut->io_stats_memReqs, dut->io_stats_memBytes,
      dut->io_stats_lineFills, dut->io_stats_evictions,
      dut->io_stats_mshrAllocs, dut->io_stats_mshrMerges,
      dut->io_stats_mshrFull, dut->io_stats_hitUnderMiss, memReads,
      memWrites);

  std::printf("l1i-tb: %s (%d failures)\n", failures ? "FAIL" : "PASS",
              failures);
  delete dut;
  return failures ? 1 : 0;
}
