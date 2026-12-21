// Verilator unit testbench for the G4.2g.4 opt-in 128 B L1D line mode.
//
// Built against L1Gen with AURORA_L1_LINE=128 (32 KiB, 2-way, 128 sets,
// 128-byte lines = four 32-byte sectors, four MSHRs). The external L1/L2 ABI
// stays the existing 512-bit 64-byte beat: one 128-byte fill issues two
// ordered beats (low 64 B at line+0, high 64 B at line+64), and a 64-byte
// line-mode request addresses the selected 64-byte beat. The cache stays
// write-through / no-write-allocate (all stores reach the backing model,
// lines are always clean; there are no L1 writebacks).
//
// Build and run with tests/l1/run_128.sh. Define L1_128_SECTORFILL when the
// RTL was elaborated with AURORA_SECTOR_FILL=1 as well.

#include "VL1D.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// ---------------------------------------------------------------- memory model
// Backing storage is keyed by 64-byte external line beats. Writes use the
// existing relative-to-addr byte-strobe ABI (data lane i/4 for byte i).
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
static void initLine64(uint64_t addr, uint32_t seed) {
  auto &l = mem[addr & ~63ull];
  for (int i = 0; i < 16; i++) l[i] = seed + (uint32_t)i;
}
static void initLine128(uint64_t addr, uint32_t loSeed, uint32_t hiSeed) {
  initLine64(addr, loSeed);
  initLine64(addr + 64, hiSeed);
}

// ------------------------------------------------------------- request stream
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
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  inQ.push_back(r);
  return r.id;
}
static uint32_t sendLineRead(uint64_t addr) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  r.line = true;
  inQ.push_back(r);
  return r.id;
}
static uint32_t sendWrite(uint64_t addr, uint32_t data, uint32_t strb = 0xf) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  r.write = true;
  r.data = data;
  r.strb = strb;
  inQ.push_back(r);
  return r.id;
}
static uint32_t sendLineWrite(uint64_t addr,
                              const std::array<uint32_t, 16> &data,
                              uint64_t strb = ~0ull) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  r.write = true;
  r.line = true;
  r.lineData = data;
  r.lineStrb = strb;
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
static int memLatency = 4;
static bool memOutstanding = false;
static bool memRespValid = false;
static int memTimer = 0;
static std::array<uint32_t, 16> memRespWords{};
static uint32_t memRespMask = 3;
static uint32_t memReads = 0, memWrites = 0, memAtomics = 0;
static std::vector<std::pair<uint64_t, uint32_t>> readLog;
static std::vector<std::pair<uint64_t, uint32_t>> writeLog;
static bool sawBackpressure = false;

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
    writeLog.push_back({addr, (uint32_t)strb});
    for (int i = 0; i < 64; i++) {
      if (!((strb >> i) & 1ull)) continue;
      const uint64_t a = addr + i;
      const uint32_t lane = i / 4;
      const uint32_t src = dut->io_mem_req_bits_data[lane];
      const uint32_t sh = 8 * (i & 3);
      uint32_t &w = mem[a & ~63ull][(a & 63) / 4];
      w = (w & ~(0xffu << sh)) | (((src >> sh) & 0xffu) << sh);
    }
  } else {
    memReads++;
    readLog.push_back({addr, smask});
    memRespWords = lineOf(addr);
    // Bounded partial responder echoes the requested sector mask (always 3
    // without sectorFill; local beat mask with sectorFill).
    memRespMask = smask ? smask : 3;
  }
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
    const Req &r = inQ.front();
    dut->io_req_bits_write = r.write ? 1 : 0;
    dut->io_req_bits_addr = r.addr;
    dut->io_req_bits_data = r.data;
    dut->io_req_bits_strb = r.strb;
    dut->io_req_bits_line = r.line ? 1 : 0;
    for (int i = 0; i < 16; i++)
      dut->io_req_bits_lineData[i] = r.lineData[i];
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

  if (dut->io_req_valid && !dut->io_req_ready) sawBackpressure = true;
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
      Resp r;
      r.got = true;
      r.data = dut->io_resp_bits_data;
      r.line = dut->io_resp_bits_line ? 1 : 0;
      for (int i = 0; i < 16; i++)
        r.lineData[i] = dut->io_resp_bits_lineData[i];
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

static bool waitFor(const std::vector<uint32_t> &ids, int maxCycles = 20000) {
  const uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    bool all = inQ.empty();
    for (uint32_t id : ids)
      if (!resp.count(id)) all = false;
    if (all) return true;
    step();
  }
  std::printf("timeout: cycles=%llu inQ=%zu sentQ=%zu "
              "read_req=%u hit=%u miss=%u memreq=%u mshr_full=%u\n",
              (unsigned long long)cycles, inQ.size(), sentOrder.size(),
              dut->io_stats_readReqs,
              dut->io_stats_readHits, dut->io_stats_readMisses,
              dut->io_stats_memReqs, dut->io_stats_mshrFull);
  for (uint32_t id : ids)
    if (!resp.count(id))
      std::printf("timeout: missing id=%u\n", id);
  return false;
}

static void idle(int n = 6) {
  for (int i = 0; i < n; i++) step();
}
// Wait until the DUT has no queued/in-flight memory operation for several
// consecutive cycles. A 128 B fill's low-beat reply can be returned before
// the second beat has even fired, so tests that take a memory-request
// baseline must settle the remaining beat first.
static void settle(int quiet = 8) {
  int q = 0;
  int guard = 0;
  while (q < quiet && guard++ < 100000) {
    step();
    const bool busy = memOutstanding || memRespValid ||
                      dut->io_mem_req_valid || dut->io_mem_resp_valid;
    q = busy ? 0 : q + 1;
  }
}
static void doFlush() {
  flushPulse = true;
  step();
  flushPulse = false;
  idle(4);
}
static void clearResp() { resp.clear(); }
static bool readsAre(const std::vector<std::pair<uint64_t, uint32_t>> &log,
                     size_t from, uint64_t base, uint32_t beat0Mask,
                     uint32_t beat1Mask) {
  if (log.size() < from + 2) return false;
  return log[from].first == base && log[from].second == beat0Mask &&
         log[from + 1].first == (base + 64) &&
         log[from + 1].second == beat1Mask;
}

static bool lineWordsEqual(const Resp &r, const std::array<uint32_t, 16> &w) {
  for (int i = 0; i < 16; i++)
    if (r.lineData[i] != w[i]) return false;
  return true;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VL1D;
  resetDut();
  std::printf("l1-128: sets=%u ways=%u mshr=%u line_bytes=%u sector_bytes=%u\n",
              dut->io_stats_sets, dut->io_stats_ways,
              dut->io_stats_mshrEntries, dut->io_stats_lineBytes,
              dut->io_stats_sectorBytes);
  check(dut->io_stats_lineBytes == 128,
        "geometry: opt-in line width is 128 B");
  check(dut->io_stats_sectorBytes == 32 && dut->io_stats_sets == 128 &&
        dut->io_stats_ways == 2 && dut->io_stats_mshrEntries == 4,
        "geometry: 128 sets x 2 ways x 128 B / 4 sectors, 4 MSHRs");

#ifndef L1_128_SECTORFILL
  // The full-line-fill phases below assert the default 128 B profile's two
  // ordered beats per miss; the L1_128_SECTORFILL build fetches only the
  // requested beat/sector and is exercised by the dedicated SF phases below.
  // ---- cold fill: two ordered 64 B beats, high-half hit, line ABI --------
  {
    const uint64_t A = 0x400;  // 128 B aligned
    initLine128(A, 0x1000, 0x2000);
    const size_t log0 = readLog.size();
    const uint32_t m0 = dut->io_stats_readMisses;
    const uint32_t mr0 = dut->io_stats_memReqs;
    const uint32_t mb0 = dut->io_stats_memBytes;
    const uint32_t r0 = sendRead(A + 4);
    check(waitFor({r0}), "fill: low-half cold read completes");
    settle();
    check(resp[r0].data == 0x1001u, "fill: low-half word correct");
    check(readLog.size() == log0 + 2 &&
          readsAre(readLog, log0, A, 3, 3),
          "fill: exactly two ordered 64 B beats (A then A+64)");
    check(dut->io_stats_readMisses == m0 + 1 &&
          dut->io_stats_memReqs == mr0 + 2 &&
          dut->io_stats_memBytes == mb0 + 128,
          "fill: one L1 miss moves two 64 B beats (128 B)");
    const uint32_t reads0 = memReads;
    const uint32_t r1 = sendRead(A + 64 + 12);
    check(waitFor({r1}), "fill: high-half read completes");
    check(resp[r1].data == 0x2003u && memReads == reads0,
          "fill: high half hits the same 128 B line without a refill");
    const uint32_t lrHi = sendLineRead(A + 64);
    check(waitFor({lrHi}), "fill: high 64 B line read completes");
    std::array<uint32_t, 16> hi{};
    for (int i = 0; i < 16; i++) hi[i] = 0x2000u + (uint32_t)i;
    check(resp[lrHi].line && lineWordsEqual(resp[lrHi], hi),
          "fill: high 64 B line beat returned byte-exact");
    const uint32_t lrLo = sendLineRead(A);
    check(waitFor({lrLo}), "fill: low 64 B line read completes");
    std::array<uint32_t, 16> lo{};
    for (int i = 0; i < 16; i++) lo[i] = 0x1000u + (uint32_t)i;
    check(resp[lrLo].line && lineWordsEqual(resp[lrLo], lo),
          "fill: low 64 B line beat returned byte-exact");
    check(memReads == reads0,
          "fill: line-mode reads use the cached 128 B line");
  }

  // ---- partial sector writes: invariant valid sectors, clean write-through -
  {
    clearResp();
    const uint64_t W = 0x800;
    initLine128(W, 0x3000, 0x4000);
    settle();
    const uint32_t lr = sendRead(W + 0);
    check(waitFor({lr}), "pwrite: line cached");
    settle();
    const uint32_t reads0 = memReads;
    const uint32_t writes0 = memWrites;
    const uint32_t miss0 = dut->io_stats_readMisses;
    const uint32_t w = sendWrite(W + 4, 0xdead0001u);
    check(waitFor({w}), "pwrite: word store completes write-through");
    check(memWrites == writes0 + 1 && wordOf(W + 4) == 0xdead0001u,
          "pwrite: store reached backing memory");
    const uint32_t s1 = sendRead(W + 32 + 8);  // sector 1 untouched
    check(waitFor({s1}), "pwrite: low untouched sector read");
    settle();
    check(resp[s1].data == 0x300au && memReads == reads0 &&
          dut->io_stats_readMisses == miss0,
          "pwrite: untouched low sector stayed valid");
    const uint32_t s2 = sendRead(W + 64 + 36);  // high beat sector 3
    check(waitFor({s2}), "pwrite: high untouched sector read");
    check(resp[s2].data == 0x4009u && memReads == reads0,
          "pwrite: high half stayed valid after low store");
    const uint32_t s0 = sendRead(W + 4);  // written sector invalidated
    check(waitFor({s0}), "pwrite: written sector refills");
    settle();
    check(resp[s0].data == 0xdead0001u && memReads == reads0 + 2,
          "pwrite: written sector refetched fresh data (two beats)");

    // 64 B line-mode partial write to the high beat invalidates only its
    // touched 32 B sector, preserving the other high sector.
    clearResp();
    std::array<uint32_t, 16> pat{};
    pat[0] = 0xabcdef01u;
    for (int i = 1; i < 16; i++) pat[i] = 0x55550000u + (uint32_t)i;
    const uint32_t reads1 = memReads;
    const uint32_t lw = sendLineWrite(W + 64, pat, 0xFull);
    check(waitFor({lw}), "pwrite: partial high-beat line write completes");
    check(wordOf(W + 64) == 0xabcdef01u, "pwrite: line write reached memory");
    const uint32_t h3 = sendRead(W + 64 + 36);
    check(waitFor({h3}), "pwrite: untouched high sector after line write");
    check(resp[h3].data == 0x4009u && memReads == reads1,
          "pwrite: untouched high sector remained valid");
    const uint32_t h2 = sendRead(W + 64 + 0);
    check(waitFor({h2}), "pwrite: touched high sector refills");
    settle();
    check(resp[h2].data == 0xabcdef01u && memReads == reads1 + 2,
          "pwrite: touched high sector observed new data");
  }

  // ---- MSHR same-line merge across beats ---------------------------------
  {
    clearResp();
    settle();
    doFlush();
    const uint64_t B = 0xc00;
    initLine128(B, 0x5000, 0x6000);
    const size_t log0 = readLog.size();
    const uint32_t alloc0 = dut->io_stats_mshrAllocs;
    const uint32_t merge0 = dut->io_stats_mshrMerges;
    memLatency = 30;
    const uint32_t a = sendRead(B + 0);
    const uint32_t b = sendRead(B + 64 + 36);
    check(waitFor({a, b}), "merge: two beats merge and complete");
    settle();
    check(resp[a].data == 0x5000u && resp[b].data == 0x6009u,
          "merge: both merged words correct");
    check(readLog.size() == log0 + 2 &&
          readsAre(readLog, log0, B, 3, 3),
          "merge: one 128 B fill (two ordered beats) for both requests");
    check(dut->io_stats_mshrAllocs == alloc0 + 1 &&
          dut->io_stats_mshrMerges >= merge0 + 1,
          "merge: one MSHR allocation and a same-line merge");
    memLatency = 4;
  }

  // ---- hit-under-miss with 128 B lines -----------------------------------
  {
    clearResp();
    settle();
    const uint64_t H = 0x1000;
    const uint64_t L = 0x1400;
    initLine128(H, 0x7000, 0x7100);
    initLine128(L, 0x7200, 0x7300);
    const uint32_t h = sendRead(H + 0);
    check(waitFor({h}), "hum: resident 128 B line filled");
    settle();
    memLatency = 35;
    const uint32_t hum0 = dut->io_stats_hitUnderMiss;
    const uint32_t lm = sendRead(L + 4);
    idle(5);
    const uint32_t hh = sendRead(H + 64 + 8);
    check(waitFor({lm, hh}), "hum: hit completes under an outstanding fill");
    settle();
    check(resp[hh].data == 0x7102u && resp[lm].data == 0x7201u,
          "hum: hit and miss data correct");
    check(dut->io_stats_hitUnderMiss > hum0,
          "hum: hit-under-miss counted with fill outstanding");
    memLatency = 4;
  }

  // ---- flush epoch between the two beats ---------------------------------
  {
    clearResp();
    settle();
    doFlush();
    const uint64_t F = 0x1800;
    initLine128(F, 0x8000, 0x9000);
    memLatency = 30;
    const size_t log0 = readLog.size();
    const uint32_t fr = sendRead(F + 0);
    // Wait until the second beat request has fired, then flush before its
    // response arrives.
    int guard = 0;
    while (readLog.size() < log0 + 2 && guard++ < 400) step();
    check(readLog.size() == log0 + 2 &&
          readsAre(readLog, log0, F, 3, 3),
          "flush: second beat issued in order");
    flushPulse = true;
    step();
    flushPulse = false;
    check(waitFor({fr}), "flush: poisoned pre-flush waiter still completes");
    settle();
    check(resp[fr].data == 0x8000u, "flush: pre-flush waiter got fetched data");
    const uint32_t reads1 = memReads;
    memLatency = 4;
    const uint32_t fr2 = sendRead(F + 0);
    check(waitFor({fr2}), "flush: post-flush read completes");
    settle();
    check(memReads == reads1 + 2 && resp[fr2].data == 0x8000u,
          "flush: pre-flush fill was not installed into the new epoch");
  }

  // ---- write poisoning during in-flight 128 B fill -----------------------
  {
    clearResp();
    settle();
    doFlush();
    const uint64_t P = 0x1c00;
    initLine128(P, 0xa000, 0xb000);
    memLatency = 30;
    const uint32_t p0 = sendRead(P + 0);
    const uint32_t p2 = sendRead(P + 64 + 0);
    idle(3);
    const uint32_t pw = sendWrite(P + 0, 0x12345678u);
    check(waitFor({p0, p2, pw}), "poison: read/read/write complete");
    settle();
    check(resp[p0].data == 0xa000u && resp[p2].data == 0xb000u,
          "poison: pre-write waiters got fetched data");
    memLatency = 4;
    const uint32_t reads0 = memReads;
    const uint32_t h3 = sendRead(P + 64 + 36);
    check(waitFor({h3}), "poison: untouched high sector installed");
    settle();
    check(resp[h3].data == 0xb009u && memReads == reads0,
          "poison: untouched sector survived without refill");
    const uint32_t low = sendRead(P + 0);
    check(waitFor({low}), "poison: touched sector refills");
    settle();
    check(resp[low].data == 0x12345678u && memReads == reads0 + 2,
          "poison: touched sector did not install stale fill data");
  }
#endif

  // ---- request-queue backpressure and in-order drain ---------------------
  {
    clearResp();
    settle();
    doFlush();
    memLatency = 25;
    std::vector<uint32_t> ids;
    const uint64_t Q0 = 0x4000;
    for (int i = 0; i < 12; i++) {
      const uint64_t a = Q0 + (uint64_t)i * 0x200;  // distinct 128 B lines
      initLine128(a, 0x100u * (uint32_t)i, 0x200u * (uint32_t)i);
      ids.push_back(sendRead(a + 4));
    }
    sawBackpressure = false;
    check(waitFor(ids, 60000), "backpressure: queued burst drains");
    check(sawBackpressure,
          "backpressure: request interface deasserted ready under load");
    bool ok = true;
    for (int i = 0; i < 12; i++) {
      const uint64_t a = Q0 + (uint64_t)i * 0x200;
      if (!resp[ids[i]].got || resp[ids[i]].data != 0x100u * (uint32_t)i + 1)
        ok = false;
    }
    check(ok, "backpressure: all replies returned in request order with data");
    settle();
    memLatency = 4;
  }

  // ---- associativity/eviction and atomic cleanup -------------------------
  {
    clearResp();
    settle();
    doFlush();
    const uint64_t S0 = 0x2000;
    const uint64_t S1 = 0x2000 + 0x4000;  // same set (128 sets x 128 B stride)
    const uint64_t S2 = 0x2000 + 0x8000;  // third aliases -> LRU evict
    initLine128(S0, 0xc000, 0xc100);
    initLine128(S1, 0xc200, 0xc300);
    initLine128(S2, 0xc400, 0xc500);
    const uint32_t ev0 = dut->io_stats_evictions;
    const uint32_t wr0 = memWrites;
    const uint32_t r0 = sendRead(S0 + 4);
    const uint32_t r1 = sendRead(S1 + 4);
    check(waitFor({r0, r1}), "evict: two ways resident");
    const uint32_t r2 = sendRead(S2 + 64 + 4);
    check(waitFor({r2}), "evict: third aliasing line fills");
    check(dut->io_stats_evictions >= ev0 + 1,
          "evict: clean 128 B victim evicted without writeback");
    check(memWrites == wr0, "evict: no L1 writeback/dirty traffic");
    const uint32_t r0b = sendRead(S0 + 4);
    check(waitFor({r0b}), "evict: evicted line refills");
    check(resp[r0b].data == 0xc001u, "evict: refilled data correct");

    clearResp();
    const uint64_t A = 0x2400;
    initLine128(A, 0xd000, 0xd100);
    const uint32_t alr = sendRead(A + 64);
    check(waitFor({alr}), "atomic: line cached");
    const uint32_t reads0 = memReads;
    const uint32_t aa = sendAtomic(A + 64 + 8, 0 /*ADD*/, 5);
    check(waitFor({aa}), "atomic: high-beat RMW completes");
    check(resp[aa].data == 0xd102u && wordOf(A + 64 + 8) == 0xd107u,
          "atomic: returns old word and updates backing");
    const uint32_t a1 = sendRead(A + 64 + 8);
    check(waitFor({a1}), "atomic: touched sector refetch completes");
    check(resp[a1].data == 0xd107u && memReads > reads0,
          "atomic: touched sector invalidated and refetched");
  }

#ifdef L1_128_SECTORFILL
  // ---- 128 B line mode + opt-in sector-fill beats ------------------------
  {
    clearResp();
    settle();
    doFlush();
    const uint32_t ev0 = dut->io_stats_evictions;
    const uint64_t SF = 0x2800;
    initLine128(SF, 0xe000, 0xe100);
    const size_t log0 = readLog.size();
    const uint32_t r3 = sendRead(SF + 64 + 32 + 4);  // sector 3 only
    check(waitFor({r3}), "sf: high-beat single-sector read completes");
    check(resp[r3].data == 0xe109u, "sf: high-beat sector word correct");
    check(readLog.size() == log0 + 1 &&
          readLog[log0].first == SF + 64 && readLog[log0].second == 2,
          "sf: only high beat fetched, local sector-1 mask");
    const uint32_t reads0 = memReads;
    const uint32_t r2 = sendRead(SF + 64 + 4);  // sector 2 same line
    check(waitFor({r2}), "sf: same-line high-beat upgrade completes");
    check(resp[r2].data == 0xe101u && memReads == reads0 + 1,
          "sf: upgrade fetched only the missing high-beat sector");
    check(dut->io_stats_evictions == ev0,
          "sf: partial-line upgrade did not evict");
    const uint32_t lrHi = sendLineRead(SF + 64);
    check(waitFor({lrHi}), "sf: upgraded high 64 B line read");
    std::array<uint32_t, 16> hi{};
    for (int i = 0; i < 16; i++) hi[i] = 0xe100u + (uint32_t)i;
    check(resp[lrHi].line && lineWordsEqual(resp[lrHi], hi),
          "sf: both high-beat sectors now hit byte-exact");
    const uint32_t r0 = sendRead(SF + 0);
    check(waitFor({r0}), "sf: low-beat single-sector read completes");
    check(resp[r0].data == 0xe000u, "sf: low-beat sector word correct");
    const uint32_t r1 = sendRead(SF + 32 + 4);
    check(waitFor({r1}), "sf: second low-beat sector upgrade");
    check(resp[r1].data == 0xe009u, "sf: second low-beat sector correct");

    // Coalesced same-line requests in both beats issue ordered low/high
    // beats with the union mask.
    clearResp();
    settle();
    doFlush();
    const uint64_t C = 0x2c00;
    initLine128(C, 0xf000, 0xf100);
    memLatency = 25;
    const size_t log1 = readLog.size();
    const uint32_t c0 = sendRead(C + 4);       // sector 0 (low beat)
    const uint32_t c2 = sendRead(C + 64 + 4);  // sector 2 (high beat)
    check(waitFor({c0, c2}), "sf-coalesce: two-beat requests complete");
    check(resp[c0].data == 0xf001u && resp[c2].data == 0xf101u,
          "sf-coalesce: data correct");
    check(readLog.size() == log1 + 2 &&
          readLog[log1].first == C && readLog[log1].second == 1 &&
          readLog[log1 + 1].first == C + 64 &&
          readLog[log1 + 1].second == 1,
          "sf-coalesce: one ordered low/high beat with sector masks");
    memLatency = 4;

    // Partial write poisons only the touched sector of an in-flight fill.
    clearResp();
    settle();
    doFlush();
    const uint64_t PW = 0x3000;
    initLine128(PW, 0xa100, 0xa200);
    memLatency = 30;
    const uint32_t p0 = sendRead(PW + 4);
    const uint32_t p3 = sendRead(PW + 64 + 32 + 4);
    idle(3);
    const uint32_t pw = sendWrite(PW + 4, 0xcaU);
    check(waitFor({p0, p3, pw}), "sf-poison: requests complete");
    memLatency = 4;
    const uint32_t reads1 = memReads;
    const uint32_t h3 = sendRead(PW + 64 + 32 + 4);
    check(waitFor({h3}), "sf-poison: untouched high sector hit");
    check(resp[h3].data == 0xa209u && memReads == reads1,
          "sf-poison: untouched high sector installed");
    const uint32_t low = sendRead(PW + 4);
    check(waitFor({low}), "sf-poison: touched sector refills");
    check(resp[low].data == 0xcaU && memReads == reads1 + 1,
          "sf-poison: touched sector not installed stale");
  }
#endif

  std::printf("l1-128 summary: cycles=%llu mem_reads=%u mem_writes=%u "
              "read_req=%u hit=%u miss=%u evict=%u mshr_alloc=%u "
              "mshr_merge=%u mshr_full=%u hum=%u mem_req=%u mem_bytes=%u "
              "sector_fill_reqs=%u sector_installs=%u sector_partial=%u\n",
              (unsigned long long)cycles, memReads, memWrites,
              dut->io_stats_readReqs, dut->io_stats_readHits,
              dut->io_stats_readMisses, dut->io_stats_evictions,
              dut->io_stats_mshrAllocs, dut->io_stats_mshrMerges,
              dut->io_stats_mshrFull, dut->io_stats_hitUnderMiss,
              dut->io_stats_memReqs, dut->io_stats_memBytes,
              dut->io_stats_sectorFillReqs, dut->io_stats_sectorInstalls,
              dut->io_stats_sectorPartialFills);
  if (failures) {
    std::printf("FAIL l1 128 B line testbench: %d check(s) failed\n",
                failures);
    delete dut;
    return 1;
  }
  std::printf("PASS l1 128 B line testbench\n");
  delete dut;
  return 0;
}
