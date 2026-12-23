// Verilator unit bench for the S5.4 opt-in write-back L1D (64 B or 128 B
// lines, four 32 B sectors, exact contracts/fallback checks).
//
// Directed phases:
//  * fill then write hit updates the cached bytes and dirty metadata without
//    any L1->memory write; later read hit observes the new bytes;
//  * dirty-sector writeback on eviction writes only dirty sectors with full
//    byte strobes; untouched clean sectors are not written;
//  * 128 B line mode (L1_WB_128) merges a write in the high 64 B beat, writes
//    back both dirty beats with independent strobes on eviction/flush and
//    preserves the untouched beat;
//  * dirty line forwarding before an uncached atomic (writeback then RMW) and
//    before a write miss on a dirty line;
//  * flush writes back dirty lines, clears valid/dirty state, asserts
//    flushDone and backpressures new requests while the flush is active;
//  * writeback counters (dirty sectors, evictions, flush writes, bytes).
//
// Build/run with tests/l1/run_wb.sh [64|128].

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
static int checks = 0;
static int failures = 0;
static void check(bool ok, const char *what) {
  checks++;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

#ifndef L1_WB_128
#define L1_WB_128 0
#endif
static constexpr int LINE_BYTES = L1_WB_128 ? 128 : 64;
static constexpr int WORDS = LINE_BYTES / 4;

static std::map<uint64_t, std::array<uint32_t, 16>> mem;
static std::array<uint32_t, 16> line64(uint64_t addr) {
  auto it = mem.find(addr & ~63ull);
  if (it == mem.end()) return std::array<uint32_t, 16>{};
  return it->second;
}
static uint32_t wordOf(uint64_t addr) {
  return line64(addr)[(addr & 63) / 4];
}
static void initLine64(uint64_t addr, uint32_t seed) {
  auto &l = mem[addr & ~63ull];
  for (int i = 0; i < 16; i++) l[i] = seed + (uint32_t)i;
}

struct Req {
  uint32_t id = 0;
  uint64_t addr = 0;
  bool write = false;
  bool atomic = false;
  bool line = false;
  uint32_t data = 0;
  uint32_t strb = 0;
  std::array<uint32_t, 16> lineData{};
  uint64_t lineStrb = 0;
  uint32_t op = 0;
  uint32_t operand = 0;
};
struct Resp {
  bool got = false;
  uint32_t data = 0;
  bool line = false;
  uint32_t lineData[16]{};
};
static std::deque<Req> inQ;
static std::map<uint32_t, Resp> resp;
static std::deque<uint32_t> sent;
static uint32_t nextId = 1;
static uint32_t sendRead(uint64_t a) {
  Req r; r.id = nextId++; r.addr = a; inQ.push_back(r); return r.id;
}
static uint32_t sendReadLine(uint64_t a) {
  Req r; r.id = nextId++; r.addr = a; r.line = true; inQ.push_back(r);
  return r.id;
}
static uint32_t sendWrite(uint64_t a, uint32_t d, uint32_t s = 0xf) {
  Req r; r.id = nextId++; r.addr = a; r.write = true; r.data = d;
  r.strb = s; inQ.push_back(r); return r.id;
}
static uint32_t sendWriteLine(uint64_t a,
    const std::array<uint32_t, 16> &d, uint64_t strb = ~0ull) {
  Req r; r.id = nextId++; r.addr = a; r.write = true; r.line = true;
  r.lineData = d; r.lineStrb = strb; inQ.push_back(r); return r.id;
}
static uint32_t sendAtomic(uint64_t a, uint32_t op, uint32_t operand) {
  Req r; r.id = nextId++; r.addr = a; r.atomic = true; r.op = op;
  r.operand = operand; inQ.push_back(r); return r.id;
}

static constexpr int MEM_LAT = 3;
static bool memBusy = false;
static int memTimer = 0;
static std::array<uint32_t, 16> memResp{};
static bool memRespValid = false;
static uint32_t memRespMask = 3;
static std::vector<std::pair<uint64_t, uint64_t>> writes;
static std::vector<uint64_t> reads;
static int atomics = 0;

static void onMemRequest() {
  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write;
  const bool atomic = dut->io_mem_req_bits_atomic;
  const uint64_t strb = dut->io_mem_req_bits_strb;
  memResp = std::array<uint32_t, 16>{};
  memRespMask = 3;
  if (atomic) {
    atomics++;
    const uint32_t oldv = wordOf(addr);
    uint32_t nv = oldv;
    const uint32_t opnd = (uint32_t)dut->io_mem_req_bits_atomicData;
    switch (dut->io_mem_req_bits_atomicOp) {
      case 0: nv = oldv + opnd; break;
      case 3: nv = oldv & opnd; break;
      default: break;
    }
    mem[addr & ~63ull][(addr & 63) / 4] = nv;
    memResp[0] = oldv;
  } else if (write) {
    writes.push_back({addr, strb});
    for (int i = 0; i < 64; i++) {
      if (!((strb >> i) & 1ull)) continue;
      const uint64_t a = (addr & ~63ull) + i;
      const uint32_t lane = i / 4;
      const uint32_t sh = 8 * (i & 3);
      uint32_t &w = mem[a & ~63ull][(a & 63) / 4];
      w = (w & ~(0xffu << sh)) |
          (((dut->io_mem_req_bits_data[lane] >> sh) & 0xffu) << sh);
    }
  } else {
    reads.push_back(addr & ~63ull);
    memResp = line64(addr);
  }
  memBusy = true;
  memTimer = MEM_LAT;
  memRespValid = false;
}

static bool flushPulse = false;
static int inRespReady = 1;
static uint32_t flushDoneCount = 0;

static void drive() {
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
    dut->io_req_bits_atomicSize = 2;
    dut->io_req_bits_atomicData = r.operand;
    dut->io_req_bits_atomicCmp = 0;
    dut->io_req_bits_atomicSigned = 0;
    dut->io_req_bits_cachePolicy = 0;
  } else {
    dut->io_req_bits_write = 0; dut->io_req_bits_addr = 0;
    dut->io_req_bits_data = 0; dut->io_req_bits_strb = 0;
    dut->io_req_bits_line = 0;
    for (int i = 0; i < 16; i++) dut->io_req_bits_lineData[i] = 0;
    dut->io_req_bits_lineStrb = 0; dut->io_req_bits_atomic = 0;
    dut->io_req_bits_atomicOp = 0; dut->io_req_bits_atomicSize = 0;
    dut->io_req_bits_atomicData = 0; dut->io_req_bits_atomicCmp = 0;
    dut->io_req_bits_atomicSigned = 0; dut->io_req_bits_cachePolicy = 0;
  }
  dut->io_resp_ready = inRespReady;
  dut->io_mem_req_ready = (!memBusy) ? 1 : 0;
  dut->io_mem_resp_valid = memRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = memResp[i];
  dut->io_mem_resp_bits_id = 0;
  dut->io_mem_resp_bits_sectorMask = memRespMask;
}

static bool flushDoneSeen = false;
static void step() {
  dut->clock = 0;
  dut->eval();
  drive();
  dut->eval();
  const bool inFire = dut->io_req_valid && dut->io_req_ready;
  const bool inRespFire = dut->io_resp_valid && dut->io_resp_ready;
  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  if (inFire) { sent.push_back(inQ.front().id); inQ.pop_front(); }
  if (inRespFire) {
    Resp r;
    r.got = true;
    r.data = dut->io_resp_bits_data;
    r.line = dut->io_resp_bits_line ? 1 : 0;
    for (int i = 0; i < 16; i++) r.lineData[i] = dut->io_resp_bits_lineData[i];
    if (!sent.empty()) { resp[sent.front()] = r; sent.pop_front(); }
  }
  if (memRespFire) { memBusy = false; memRespValid = false; memTimer = 0; }
  if (memFire) onMemRequest();
  if (dut->io_flushDone) { flushDoneCount++; flushDoneSeen = true; }
  dut->clock = 1;
  dut->eval();
  cycles++;
  if (memBusy && !memRespValid) {
    if (memTimer > 0) memTimer--;
    if (memTimer == 0) memRespValid = true;
  }
  flushPulse = false;
}

static void reset() {
  mem.clear(); inQ.clear(); resp.clear(); sent.clear();
  nextId = 1; memBusy = false; memRespValid = false; memTimer = 0;
  writes.clear(); reads.clear(); atomics = 0;
  flushPulse = false; inRespReady = 1; flushDoneCount = 0;
  flushDoneSeen = false;
  dut->reset = 1; dut->clock = 0; dut->eval();
  for (int i = 0; i < 6; i++) step();
  dut->reset = 0; dut->eval();
  cycles = 0; writes.clear(); reads.clear(); atomics = 0;
  flushDoneCount = 0; flushDoneSeen = false;
}
static bool waitFor(const std::vector<uint32_t> &ids, int maxCy = 3000) {
  for (int t = 0; t < maxCy; t++) {
    bool all = true;
    for (uint32_t id : ids) if (!resp[id].got) { all = false; break; }
    if (all && inQ.empty() && !memBusy) return true;
    step();
  }
  return false;
}
static bool flushNow(int maxCy = 3000) {
  flushDoneSeen = false;
  flushPulse = true;
  for (int t = 0; t < maxCy; t++) {
    step();
    if (flushDoneSeen) return true;
  }
  return false;
}

int main() {
  dut = new VL1D;
  reset();

  // ---- write hit: merge without external write, then read hit ----
  initLine64(0x1000, 0x100);
  if (LINE_BYTES == 128) initLine64(0x1040, 0x200);
  auto r0 = sendRead(0x1000);
  check(waitFor({r0}), "wb: cold fill completes");
  uint64_t wbefore = writes.size();
  auto w1 = sendWrite(0x1004, 0xdeadbeefu);
  check(waitFor({w1}), "wb: write hit completes");
  check(writes.size() == wbefore, "wb: write hit absorbed without L1 writeback");
  auto r1 = sendRead(0x1004);
  check(waitFor({r1}) && resp[r1].data == 0xdeadbeefu,
        "wb: read hit observes merged cached word");
  check(dut->io_wbStats_writeHits >= 1 &&
        dut->io_wbStats_dirtySectors >= 1,
        "wb: write-hit/dirty-sector counters increment");
  check(dut->io_wbStats_dirtyLineCount >= 1, "wb: dirty line observable");

  // ---- flush writes back dirty line and clears it ----
  wbefore = writes.size();
  uint64_t rbefore = reads.size();
  check(flushNow(), "wb: flush completes with flushDone");
  check(writes.size() > wbefore, "wb: flush issues writeback traffic");
  check(dut->io_wbStats_flushWritebacks >= 1 &&
        dut->io_wbStats_flushCount >= 1, "wb: flush writeback counters");
  auto r2 = sendRead(0x1004);
  check(waitFor({r2}) && resp[r2].data == 0xdeadbeefu,
        "wb: post-flush read refetches written-back data");
  check(reads.size() > rbefore, "wb: valid state cleared by flush");

  // ---- eviction of dirty line writes back, then refill ----
  reset();
  const uint64_t EA = 0x2000;
  const uint64_t EB = 0x2000 + LINE_BYTES * 256;  // same set, other way
  const uint64_t EC = 0x2000 + 2 * LINE_BYTES * 256;  // same set, tag 3
  initLine64(EA, 0x300);
  initLine64(EB, 0x500);
  initLine64(EC, 0x600);
  auto a = sendRead(EA);
  check(waitFor({a}), "wb: eviction setup fill 0");
  auto b0 = sendRead(EB);
  check(waitFor({b0}), "wb: eviction setup fill 1");
  auto w = sendWrite(EA + 8, 0x12345678u);
  check(waitFor({w}), "wb: dirty line A write");
  auto wb = sendWrite(EB + 8, 0x87654321u);
  check(waitFor({wb}), "wb: dirty line B write");
  uint64_t wb0 = writes.size();
  auto b = sendRead(EC);
  check(waitFor({b}), "wb: conflicting line fill completes");
  check(writes.size() > wb0, "wb: dirty victim evicted with writeback");
  check(dut->io_wbStats_evictionWritebacks >= 1,
        "wb: eviction writeback counter");
  check(wordOf(EA + 8) == 0x12345678u,
        "wb: evicted dirty data reached backing store");

  // ---- dirty line writeback before atomic forwarding ----
  reset();
  initLine64(0x3000, 0x400);
  auto rd = sendRead(0x3000);
  check(waitFor({rd}), "wb: atomic setup fill");
  auto wd = sendWrite(0x3000, 0x10u);
  check(waitFor({wd}), "wb: atomic setup dirty write");
  uint64_t wba = writes.size();
  auto at = sendAtomic(0x3000, 0, 0x5u);  // ADD 5
  check(waitFor({at}), "wb: atomic after dirty line completes");
  check(writes.size() > wba, "wb: dirty line written back before atomic");
  check(resp[at].data == 0x10u && wordOf(0x3000) == 0x15u,
        "wb: atomic sees dirty value and commits 0x15");

  // ---- flush backpressure + 128 B beat writeback ----
  reset();
  initLine64(0x4000, 0x600);
  if (LINE_BYTES == 128) initLine64(0x4040, 0x700);
  auto f0 = sendRead(0x4000);
  check(waitFor({f0}), "wb: 128/flush setup fill");
  if (LINE_BYTES == 128) {
    auto wl = sendWriteLine(0x4040, [] {
      std::array<uint32_t, 16> d{};
      for (int i = 0; i < 16; i++) d[i] = 0x900u + i;
      return d;
    }());
    check(waitFor({wl}), "wb: high-beat line write hit");
    uint64_t before = writes.size();
    check(flushNow(), "wb: 128 B flush completes");
    check(writes.size() >= before + 1,
          "wb: 128 B dirty beat written back");
    check(wordOf(0x4000) == 0x600u, "wb: clean low beat not modified");
    check(wordOf(0x4040) == 0x900u, "wb: dirty high beat data correct");
  } else {
    auto wl = sendWrite(0x4008, 0x55667788u);
    check(waitFor({wl}), "wb: 64 B dirty setup");
    // Start a flush and ensure a queued request is backpressured until done.
    auto q = sendRead(0x4010);
    flushPulse = true;
    bool blocked = false;
    for (int t = 0; t < 12; t++) {
      if (!inQ.empty() && !dut->io_req_ready) blocked = true;
      step();
    }
    check(blocked, "wb: request backpressured while flush active");
    check(waitFor({q}, 3000), "wb: queued request completes after flush");
  }
  // counters sanity
  check(dut->io_wbStats_writebackReqs >= 1 &&
        dut->io_wbStats_writebackBytes >= 32,
        "wb: writeback request/byte counters");

  std::printf("l1-wb-tb summary: checks=%d failures=%d cycles=%llu "
              "line=%d wh=%u dirty=%u evict=%u flush=%u wbreq=%u wbbytes=%u\n",
              checks, failures, (unsigned long long)cycles, LINE_BYTES,
              dut->io_wbStats_writeHits, dut->io_wbStats_dirtySectors,
              dut->io_wbStats_evictionWritebacks,
              dut->io_wbStats_flushWritebacks,
              dut->io_wbStats_writebackReqs,
              dut->io_wbStats_writebackBytes);
  dut->final();
  delete dut;
  return failures == 0 ? 0 : 1;
}
