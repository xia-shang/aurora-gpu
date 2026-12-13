// Verilator unit testbench for the G3.5 v2 L1D.
//
// The bench instantiates the L1D standalone (L1Gen: 32 KiB, 2-way, 64 B lines,
// 32 B sectors, 4 MSHRs) and drives a request stream that the integrated LSU
// cannot currently produce (it is single-outstanding). It covers:
//
//   * cold miss, warm hit, sector-granular read counters;
//   * two-way set associativity and LRU eviction of a clean line;
//   * same-line MSHR merge (one external fill for two requests);
//   * a hit serviced while a fill is outstanding (hit-under-miss);
//   * a queued miss waiting when every MSHR entry is busy (mshr_full);
//   * write-through / no-write-allocate, write-hit invalidation;
//   * the 512-bit line-mode read/write ABI;
//   * an uncached atomic RMW and an L1 flush.
//
// Build and run with tests/l1/run.sh.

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
static constexpr int MEM_LATENCY = 4;
static int memLatency = MEM_LATENCY;
static bool memOutstanding = false;
static bool memRespValid = false;
static int memTimer = 0;
static std::array<uint32_t, 16> memRespWords{};
static uint32_t memReads = 0;
static uint32_t memWrites = 0;
static uint32_t memAtomics = 0;

static void onMemRequest() {
  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write;
  const bool atomic = dut->io_mem_req_bits_atomic;
  const uint64_t strb = dut->io_mem_req_bits_strb;
  memRespWords = std::array<uint32_t, 16>{};
  if (atomic) {
    memAtomics++;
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
    memRespWords[0] = oldv;
  } else if (write) {
    memWrites++;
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
    memReads++;
    memRespWords = lineOf(addr);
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
              "read_req=%u hit=%u miss=%u memreq=%u\n",
              (unsigned long long)cycles, inQ.size(), sentOrder.size(),
              dut->io_stats_readReqs,
              dut->io_stats_readHits, dut->io_stats_readMisses,
              dut->io_stats_memReqs);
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

static void clearResp() { resp.clear(); }

// ----------------------------------------------------------------------- main
int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VL1D;
  resetDut();

  std::printf("l1: sets=%u ways=%u mshr=%u line_bytes=%u sector_bytes=%u\n",
              dut->io_stats_sets, dut->io_stats_ways,
              dut->io_stats_mshrEntries, dut->io_stats_lineBytes,
              dut->io_stats_sectorBytes);
  check(dut->io_stats_sets == 256 && dut->io_stats_ways == 2 &&
        dut->io_stats_mshrEntries == 4,
        "geometry: 256 sets x 2 ways, 4 MSHR entries");
  check(dut->io_stats_lineBytes == 64 && dut->io_stats_sectorBytes == 32,
        "geometry: 64 B lines, two 32 B sectors");

  // ---- cold miss, warm hit, sector counters ------------------------------
  doFlush();
  const uint64_t A = 0x0000;
  initLine(A, 0x1000);
  uint32_t b;
  uint32_t r0, r1;
  b = dut->io_stats_readReqs;
  r0 = sendRead(A + 12);
  check(waitFor({r0}), "hit/miss: cold read completes");
  r1 = sendRead(A + 4);
  check(waitFor({r1}), "hit/miss: warm read completes");
  check(resp[r0].data == 0x1003u && resp[r1].data == 0x1001u,
        "hit/miss: words return the backing-store data");
  check(dut->io_stats_readReqs == b + 2 &&
        dut->io_stats_readMisses == 1 &&
        dut->io_stats_readHits == 1,
        "hit/miss: one cold miss followed by one warm hit");
  check(dut->io_stats_sectorReads == 2 &&
        dut->io_stats_sectorHits == 1 &&
        dut->io_stats_sectorMisses == 1,
        "sector: two sector reads, one hit and one miss");
  check(memReads == 1, "hit/miss: exactly one external fill");

  // ---- both sectors of a line become valid on a full-line fill ----------
  const uint64_t E = 0x280;  // line 10, set 10
  initLine(E, 0x2000);
  const uint32_t sr0 = sendRead(E);
  check(waitFor({sr0}), "sector: sector-0 read completes");
  const uint32_t sr1 = sendRead(E + 32);
  check(waitFor({sr1}), "sector: sector-1 read completes");
  check(resp[sr0].data == 0x2000u && resp[sr1].data == 0x2008u,
        "sector: sector 0 and sector 1 words are correct");
  check(memReads == 2, "sector: the second sector hit the filled line");

  // ---- 2-way associativity and LRU eviction ------------------------------
  doFlush();
  const uint64_t A1 = 0x4040;  // line 257, set 1
  const uint64_t B1 = 0x8040;  // line 513, set 1
  const uint64_t C1 = 0xC040;  // line 769, set 1
  initLine(A1, 0x3000);
  initLine(B1, 0x4000);
  initLine(C1, 0x5000);
  const uint32_t a1 = sendRead(A1);
  const uint32_t b1 = sendRead(B1);
  check(waitFor({a1, b1}), "assoc: two same-set cold misses complete");
  const uint32_t ev0 = dut->io_stats_evictions;
  const uint32_t a1b = sendRead(A1);  // refresh A1, making B1 the LRU victim
  check(waitFor({a1b}), "assoc: refreshed line hits");
  check(resp[a1b].data == 0x3000u, "assoc: refreshed line returns its data");
  const uint32_t c1 = sendRead(C1);
  check(waitFor({c1}), "assoc: third same-set line completes");
  check(dut->io_stats_evictions == ev0 + 1,
        "assoc: the third line evicted exactly one clean way");
  const uint32_t hits0 = dut->io_stats_readHits;
  const uint32_t misses0 = dut->io_stats_readMisses;
  const uint32_t a1c = sendRead(A1);
  const uint32_t b1c = sendRead(B1);
  check(waitFor({a1c, b1c}), "assoc: LRU discrimination reads complete");
  check(resp[a1c].data == 0x3000u && resp[b1c].data == 0x4000u,
        "assoc: both lines return correct data");
  check(dut->io_stats_readHits == hits0 + 1 &&
        dut->io_stats_readMisses == misses0 + 1,
        "assoc: A1 stayed resident and the LRU B1 had to refill");

  // ---- same-line MSHR merge ----------------------------------------------
  doFlush();
  const uint64_t X = 0x140;  // line 5, set 5
  initLine(X, 0x6000);
  memLatency = 20;
  const uint32_t mr0 = memReads;
  const uint32_t mg0 = dut->io_stats_mshrMerges;
  const uint32_t x0 = sendRead(X);
  idle(2);
  const uint32_t x1 = sendRead(X + 4);
  check(waitFor({x0, x1}, 40000), "merge: two same-line misses complete");
  check(dut->io_stats_mshrMerges >= mg0 + 1,
        "merge: the second miss merged into the in-flight MSHR");
  check(memReads == mr0 + 1, "merge: exactly one external fill");
  check(resp[x0].data == 0x6000u && resp[x1].data == 0x6001u,
        "merge: both requests return the line");
  memLatency = MEM_LATENCY;

  // ---- hit under miss ----------------------------------------------------
  doFlush();
  const uint64_t Y = 0x1C0;  // line 7, set 7
  const uint64_t Z = 0x2C0;  // line 11, set 11
  initLine(Y, 0x7000);
  initLine(Z, 0x8000);
  const uint32_t ypre = sendRead(Y);
  check(waitFor({ypre}), "hit-under-miss: warm line cached");
  const uint32_t hum0 = dut->io_stats_hitUnderMiss;
  memLatency = 40;
  const uint32_t z = sendRead(Z);
  idle(4);
  const uint32_t h = sendRead(Y);
  check(waitFor({z, h}, 40000), "hit-under-miss: both requests complete");
  check(dut->io_stats_hitUnderMiss > hum0,
        "hit-under-miss: a hit was serviced while a fill was outstanding");
  check(resp[h].data == 0x7000u && resp[z].data == 0x8000u,
        "hit-under-miss: both return the correct words");
  memLatency = MEM_LATENCY;

  // ---- MSHR full ---------------------------------------------------------
  doFlush();
  const uint32_t full0 = dut->io_stats_mshrFull;
  memLatency = 30;
  std::vector<uint32_t> ids;
  for (int i = 0; i < 5; i++) {
    const uint64_t a = 0x280 + 0x40ull * i;  // lines 10..14, different sets
    initLine(a, 0x9000 + 0x100u * i);
    ids.push_back(sendRead(a));
  }
  check(waitFor(ids, 80000), "mshr-full: five misses complete");
  check(dut->io_stats_mshrFull > full0,
        "mshr-full: the fifth miss waited for a free MSHR entry");
  memLatency = MEM_LATENCY;

  // ---- write-through / no write allocate / write-hit invalidation --------
  doFlush();
  const uint64_t W = 0x3C0;  // line 15, set 15
  initLine(W, 0x5000);
  const uint32_t mw0 = memWrites;
  const uint32_t wh0 = dut->io_stats_writeHits;
  const uint32_t wmiss0 = dut->io_stats_readMisses;
  const uint32_t w0 = sendWrite(W, 0xdeadbeefu);
  check(waitFor({w0}), "write: write-through store completes");
  check(memWrites == mw0 + 1 && wordOf(W) == 0xdeadbeefu,
        "write: the store reached memory");
  const uint32_t w1 = sendRead(W);
  check(waitFor({w1}), "write: read-back completes");
  check(resp[w1].data == 0xdeadbeefu, "write: read-back returns stored data");
  const uint32_t w2 = sendWrite(W, 0x12345678u);
  check(waitFor({w2}), "write: write hit completes");
  check(dut->io_stats_writeHits == wh0 + 1,
        "write: a cached line is counted as a write hit");
  const uint32_t w3 = sendRead(W);
  check(waitFor({w3}), "write: read after write hit completes");
  check(resp[w3].data == 0x12345678u,
        "write: write hit invalidated the stale line");
  check(dut->io_stats_readMisses == wmiss0 + 2,
        "write: the write hit forced a fresh fill");

  // ---- 512-bit line mode -------------------------------------------------
  doFlush();
  const uint64_t L = 0x4000;  // line 256, set 0
  initLine(L, 0xa000);
  const uint32_t lr0 = sendLineRead(L);
  check(waitFor({lr0}), "line: cold line read completes");
  bool lineOk = resp[lr0].line;
  for (int i = 0; i < 16; i++)
    if (resp[lr0].lineData[i] != 0xa000u + (uint32_t)i) lineOk = false;
  check(lineOk, "line: the full 512-bit line returns");
  const uint32_t lr1 = sendLineRead(L);
  check(waitFor({lr1}), "line: warm line read completes");
  check(resp[lr1].line && resp[lr1].lineData == resp[lr0].lineData,
        "line: the second line read hits");

  std::array<uint32_t, 16> newLine{};
  for (int i = 0; i < 16; i++) newLine[i] = 0xb000u + (uint32_t)i;
  const uint32_t lw = sendLineWrite(L, newLine);
  check(waitFor({lw}), "line: 512-bit strobed write completes");
  const uint32_t lr2 = sendRead(L + 36);
  check(waitFor({lr2}), "line: word read after line write completes");
  check(resp[lr2].data == 0xb009u,
        "line: line write reached memory and invalidated the line");

  // ---- atomic RMW --------------------------------------------------------
  doFlush();
  const uint64_t AT = 0x440;  // line 17, set 17
  auto &atl = mem[AT & ~63ull];
  for (int i = 0; i < 16; i++) atl[i] = 0;
  atl[0] = 100;
  const uint32_t ar = sendRead(AT);
  check(waitFor({ar}), "atomic: line cached");
  const uint32_t at0 = dut->io_stats_atomicReqs;
  const uint32_t aa = sendAtomic(AT, 0 /*ADD*/, 5);
  check(waitFor({aa}), "atomic: RMW completes");
  check(dut->io_stats_atomicReqs == at0 + 1 && resp[aa].data == 100u,
        "atomic: the old word is returned");
  check(wordOf(AT) == 105u, "atomic: the backing store is updated");
  const uint32_t ar2 = sendRead(AT);
  check(waitFor({ar2}), "atomic: read after RMW completes");
  check(resp[ar2].data == 105u,
        "atomic: the line was invalidated and refilled with the new value");

  // ---- flush -------------------------------------------------------------
  doFlush();
  initLine(0x480, 0xc000);  // line 18, set 18
  const uint32_t f0 = sendRead(0x480);
  check(waitFor({f0}), "flush: line cached");
  doFlush();
  const uint32_t fm0 = memReads;
  const uint32_t f1 = sendRead(0x480);
  check(waitFor({f1}), "flush: read after invalidate completes");
  check(memReads == fm0 + 1, "flush: the line had to be refilled");

  std::printf(
      "l1-tb summary: cycles=%llu read_req=%u hit=%u miss=%u "
      "sector_r=%u sector_h=%u sector_m=%u evict=%u mshr_alloc=%u "
      "mshr_merge=%u mshr_full=%u hum=%u wr=%u wh=%u atom=%u "
      "mem_req=%u mem_bytes=%u ext_reads=%u ext_writes=%u ext_atomics=%u\n",
      (unsigned long long)cycles, dut->io_stats_readReqs,
      dut->io_stats_readHits, dut->io_stats_readMisses,
      dut->io_stats_sectorReads, dut->io_stats_sectorHits,
      dut->io_stats_sectorMisses, dut->io_stats_evictions,
      dut->io_stats_mshrAllocs, dut->io_stats_mshrMerges,
      dut->io_stats_mshrFull, dut->io_stats_hitUnderMiss,
      dut->io_stats_writeReqs, dut->io_stats_writeHits,
      dut->io_stats_atomicReqs, dut->io_stats_memReqs,
      dut->io_stats_memBytes, memReads, memWrites, memAtomics);

  if (failures) {
    std::printf("FAIL l1 unit testbench: %d check(s) failed\n", failures);
    delete dut;
    return 1;
  }
  std::printf("PASS l1 unit testbench: 2-way/sectors/LRU, MSHR merge/full, "
              "hit-under-miss, write-through/invalidate, line ABI, atomics, "
              "flush\n");
  delete dut;
  return 0;
}
