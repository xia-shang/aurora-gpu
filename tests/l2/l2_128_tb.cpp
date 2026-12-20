// G4.2g.2 standalone 128 B L2 line/write-back differential bench.
//
// Built against L2Gen with AURORA_L2_LINE=128 AURORA_L2_SIDEBAND=1
// (16 KiB, 4-way, 128 B lines = 32 sets, two 64 B external beats, 4x32 B
// sectors). The device/backing ABI stays one 512-bit/64-byte beat; the L2
// assembles/splits 128 B lines internally. Covers:
//   * 128 B fill via exactly two 64 B backing reads, low/high half hits;
//   * full/half writes, sector-dirty single-beat and both-beat flush
//     writebacks, exact backing contents;
//   * 128 B compression (four sectors), same-value compression retention,
//     decompression and writeback expansion;
//   * SECDED ECC correction/injection in the high half (>512 bit index),
//     scrub repair with two-beat corrected writeback and double-bit drop;
//   * host coherent writeback/invalidate of a dirty 128 B line;
//   * uncached atomic clean writeback and RMW sequencing;
//   * per-request cache-policy sideband: explicit default override of the
//     global evict-first policy, no-allocate bypass, and reserved-value loud
//     rejection (sticky fault + counters + clear).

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
static int checks = 0;
static int failures = 0;

static void check(bool ok, const char *what) {
  checks++;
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
static void putWord(uint64_t addr, uint32_t v) {
  mem[addr & ~63ull][(addr & 63) / 4] = v;
}
static void initLine(uint64_t addr, uint32_t seed) {
  Line &l = mem[addr & ~63ull];
  for (int i = 0; i < 16; i++) l[i] = seed + (uint32_t)i;
}
static void init128(uint64_t base, uint32_t lo, uint32_t hi) {
  initLine(base, lo);
  initLine(base + 64, hi);
}
static bool check128(uint64_t base, uint32_t lo, uint32_t hi,
                     const char *what) {
  for (int i = 0; i < 16; i++) {
    if (wordOf(base + 4u * i) != lo + (uint32_t)i ||
        wordOf(base + 64 + 4u * i) != hi + (uint32_t)i) {
      check(false, what);
      return false;
    }
  }
  check(true, what);
  return true;
}

struct Req {
  uint32_t id;
  uint64_t addr;
  bool write = false;
  bool atomic = false;
  Line data{};
  uint64_t strb = 0;
  uint32_t op = 0;
  uint32_t size = 2;
  uint32_t operand = 0;
  uint32_t policy = 0;
};

struct Resp {
  bool got = false;
  Line data{};
  uint32_t id = 0;
};
static std::deque<Req> inQ;
static std::map<uint32_t, Resp> resp;
static uint32_t nextId = 1;

static void newPhase() {
  resp.clear();
  nextId = 1;
}

static uint32_t sendRead(uint64_t addr, uint32_t policy = 0) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  r.policy = policy;
  inQ.push_back(r);
  return r.id;
}
static uint32_t sendWrite(uint64_t addr, const Line &data, uint64_t strb,
                          uint32_t policy = 0) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  r.write = true;
  r.data = data;
  r.strb = strb;
  r.policy = policy;
  inQ.push_back(r);
  return r.id;
}
static uint32_t sendAtomic(uint64_t addr, uint32_t op, uint32_t operand,
                           uint32_t policy = 0) {
  Req r{};
  r.id = nextId++;
  r.addr = addr;
  r.atomic = true;
  r.op = op;
  r.size = 2;
  r.operand = operand;
  r.policy = policy;
  inQ.push_back(r);
  return r.id;
}

// ------------------------------------------------------------ external memory
struct MemPend {
  bool valid = false;
  Line data{};
  uint32_t id = 0;
  int timer = 0;
};
static MemPend pend;
static int memLatency = 2;
static uint32_t extReadBeats = 0, extWriteBeats = 0, extAtomics = 0;
static uint32_t extReadBytes = 0, extWriteBytes = 0;
static std::vector<std::pair<uint64_t, bool>> extLog;  // (addr, write)

static void resetExtStats() {
  extReadBeats = extWriteBeats = extAtomics = 0;
  extReadBytes = extWriteBytes = 0;
  extLog.clear();
}

// ------------------------------------------------------------------- controls
static bool flushPulse = false, invPulse = false, perfClearPulse = false;
static bool cohValid = false;
static uint64_t cohAddr = 0;
static bool eccInjectValid = false, eccInjectDouble = false;
static bool eccClearPulse = false;
static uint64_t eccInjectAddr = 0;
static uint32_t eccInjectBit = 0;
static uint32_t globalPolicy = 0;
static bool scrubEnable = false;
static bool scrubFaultInject = false, scrubClearPulse = false;
static bool sidebandClearPulse = false, sidebandClearCntPulse = false;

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
  dut->io_policy = globalPolicy;
  dut->io_sidebandClear = sidebandClearPulse ? 1 : 0;
  dut->io_sidebandClearCounters = sidebandClearCntPulse ? 1 : 0;
  dut->io_scrubEnable = scrubEnable ? 1 : 0;
  dut->io_scrubFaultInject = scrubFaultInject ? 1 : 0;
  dut->io_scrubClearFault = scrubClearPulse ? 1 : 0;
  dut->io_in_resp_ready = 1;
  dut->io_mem_resp_valid = (pend.valid && pend.timer == 0) ? 1 : 0;
  dut->io_mem_req_ready = pend.valid ? 0 : 1;
  if (pend.valid && pend.timer == 0) {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = pend.data[i];
    dut->io_mem_resp_bits_id = pend.id;
    dut->io_mem_resp_bits_sectorMask = 3;
  } else {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = 0;
    dut->io_mem_resp_bits_id = 0;
    dut->io_mem_resp_bits_sectorMask = 0;
  }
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

static void executeMemReq() {
  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write != 0;
  const bool atomic = dut->io_mem_req_bits_atomic != 0;
  uint64_t strb = dut->io_mem_req_bits_strb;
  Line data{};
  for (int i = 0; i < 16; i++) data[i] = dut->io_mem_req_bits_data[i];
  extLog.push_back({addr, write || atomic});
  pend = MemPend{};
  pend.valid = true;
  pend.id = dut->io_mem_req_bits_id;
  pend.timer = memLatency;
  if (atomic) {
    extAtomics++;
    const uint32_t oldv = wordOf(addr);
    const uint32_t operand = (uint32_t)dut->io_mem_req_bits_atomicData;
    uint32_t newv = oldv;
    switch (dut->io_mem_req_bits_atomicOp) {
      case 0: newv = oldv + operand; break;
      case 6: newv = operand; break;
      default: break;
    }
    putWord(addr, newv);
    pend.data[0] = oldv;
  } else if (write) {
    extWriteBeats++;
    for (int i = 0; i < 64; i++) {
      if (!((strb >> i) & 1ull)) continue;
      extWriteBytes++;
      const uint64_t a = addr + i;
      Line &l = mem[a & ~63ull];
      const int w = (a & 63) / 4;
      const uint32_t sh = 8 * (a & 3);
      l[w] = (l[w] & ~(0xffu << sh)) |
             (((data[i / 4] >> sh) & 0xffu) << sh);
    }
  } else {
    extReadBeats++;
    extReadBytes += 64;
    pend.data = lineOf(addr);
  }
}

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  dut->eval();

  const bool inFire = dut->io_in_req_valid && dut->io_in_req_ready;
  const bool inRespFire = dut->io_in_resp_valid && dut->io_in_resp_ready;
  const bool memReqFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;

  if (inFire) {
    inQ.pop_front();
  }
  if (inRespFire) {
    Resp rr;
    rr.got = true;
    for (int i = 0; i < 16; i++) rr.data[i] = dut->io_in_resp_bits_data[i];
    rr.id = dut->io_in_resp_bits_id;
    resp[rr.id] = rr;
  }
  if (memRespFire) pend.valid = false;
  if (memReqFire) executeMemReq();
  if (pend.valid && pend.timer > 0) pend.timer--;

  dut->clock = 1;
  dut->eval();
  cycles++;
  flushPulse = false;
  invPulse = false;
  perfClearPulse = false;
  eccClearPulse = false;
  scrubClearPulse = false;
  sidebandClearPulse = false;
  sidebandClearCntPulse = false;
}

static void idle(int n) {
  for (int i = 0; i < n; i++) step();
}

static bool waitFor(const std::vector<uint32_t> &ids, int maxCycles = 50000) {
  const uint64_t start = cycles;
  while (cycles - start < (uint64_t)maxCycles) {
    bool all = inQ.empty();
    for (uint32_t id : ids)
      if (!resp.count(id) || !resp[id].got) all = false;
    if (all) return true;
    step();
  }
  return false;
}

static void doFlush() {
  flushPulse = true;
  step();
  uint64_t start = cycles;
  while (cycles - start < 50000) {
    step();
    if (!dut->io_flushBusy && dut->io_flushDone) break;
  }
  idle(8);
}

static void doInvalidate() {
  invPulse = true;
  step();
  idle(12);
}

static void doScrubDrain() {
  for (int i = 0; i < 50000; i++) {
    if (dut->io_stats_eccScrubPending == 0 && !dut->io_stats_eccScrubFault &&
        dut->io_stats_eccScrubsScheduled == dut->io_stats_eccScrubsCompleted)
      return;
    step();
  }
}

static void resetDut() {
  cycles = 0;
  inQ.clear();
  resp.clear();
  nextId = 1;
  pend = MemPend{};
  extLog.clear();
  resetExtStats();
  flushPulse = invPulse = perfClearPulse = false;
  cohValid = false;
  cohAddr = 0;
  eccInjectValid = eccInjectDouble = eccClearPulse = false;
  eccInjectAddr = 0;
  eccInjectBit = 0;
  globalPolicy = 0;
  scrubEnable = false;
  scrubFaultInject = scrubClearPulse = false;
  sidebandClearPulse = sidebandClearCntPulse = false;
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
  idle(4);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VL2;
  resetDut();

  check(dut->io_stats_lineBytes == 128 && dut->io_stats_lineBeats == 2 &&
        dut->io_stats_sets == 32,
        "geometry: 128 B line, two 64 B beats, 32 sets (16 KiB / 4-way)");

  // ---- 1. fill via two 64 B reads, half-hit, half-write, single-beat flush
  newPhase();
  resetExtStats();
  init128(0x10000, 0x1000, 0x2000);
  const uint64_t A = 0x10000;
  const uint32_t r1 = sendRead(A + 4);
  check(waitFor({r1}), "fill: low-half read completes");
  Line wantLo{};
  for (int i = 0; i < 16; i++) wantLo[i] = 0x1000u + (uint32_t)i;
  check(resp[r1].data == wantLo, "fill: low-half data returned");
  check(extReadBeats == 2 && extReadBytes == 128 &&
        dut->io_stats_memReads == 2 && dut->io_stats_memReadBytes == 128,
        "fill: exactly two 64 B backing reads for one 128 B line");
  const uint32_t r2 = sendRead(A + 64 + 8);
  check(waitFor({r2}), "half-hit: high-half read completes");
  Line wantHi{};
  for (int i = 0; i < 16; i++) wantHi[i] = 0x2000u + (uint32_t)i;
  check(resp[r2].data == wantHi, "half-hit: high-half data returned");
  check(extReadBeats == 2 && dut->io_stats_readHits >= 1,
        "half-hit: high half hits the same 128 B line (no backing read)");

  Line newLo{};
  for (int i = 0; i < 16; i++) newLo[i] = 0x90000000u + (uint32_t)i;
  const uint32_t w1 = sendWrite(A, newLo, ~0ull);
  check(waitFor({w1}), "half-write: low-half line store completes");
  check(wordOf(A) == 0x1000u && wordOf(A + 4) == 0x1001u,
        "half-write: write hit is cached (backing unchanged until flush)");
  doFlush();
  check(wordOf(A) == 0x90000000u && wordOf(A + 4) == 0x90000001u &&
        wordOf(A + 60) == 0x9000000fu && wordOf(A + 64 + 4) == 0x2001u,
        "half-write: flush writes only dirty low 64 B half");
  check(extWriteBeats == 1 && extWriteBytes == 64 &&
        dut->io_stats_memWriteBytes == 64,
        "half-write: one 64 B backing write beat for a dirty half");

  // ---- 2. dirty both halves -> two-beat writeback
  newPhase();
  resetExtStats();
  init128(0x11000, 0x3000, 0x4000);
  const uint64_t B = 0x11000;
  const uint32_t br = sendRead(B);
  check(waitFor({br}), "both-halves: fill completes");
  Line loB{}, hiB{};
  for (int i = 0; i < 16; i++) {
    loB[i] = 0xa0000000u + (uint32_t)i;
    hiB[i] = 0xb0000000u + (uint32_t)i;
  }
  const uint32_t wl = sendWrite(B, loB, ~0ull);
  const uint32_t wh = sendWrite(B + 64, hiB, ~0ull);
  check(waitFor({wl, wh}), "both-halves: low+high stores complete");
  const uint32_t wb0 = dut->io_stats_writebacks;
  doFlush();
  check(wordOf(B) == 0xa0000000u && wordOf(B + 64 + 60) == 0xb000000fu &&
        wordOf(B + 4) == 0xa0000001u &&
        wordOf(B + 64 + 4) == 0xb0000001u,
        "both-halves: both dirty halves reach backing");
  check(extWriteBeats == 2 && extWriteBytes == 128 &&
        dut->io_stats_writebacks == wb0 + 1,
        "both-halves: one logical writeback split into two 64 B beats");

  // ---- 3. 128 B compression (4 sectors), same-value retention, expansion
  newPhase();
  resetExtStats();
  const uint64_t C = 0x12000;
  for (int i = 0; i < 32; i++) mem[(C + 64 * (i / 16)) & ~63ull][i % 16] = 0;
  const uint32_t cs0 = dut->io_stats_compSectors;
  const uint32_t cl0 = dut->io_stats_compLines;
  const uint32_t rdC = sendRead(C);
  check(waitFor({rdC}), "compression: zero 128 B line fill completes");
  check(dut->io_stats_compSectors == cs0 + 4 &&
        dut->io_stats_compLines == cl0 + 1,
        "compression: all four 32 B sectors of the 128 B line compressed");
  check(dut->io_stats_compAvoidedReads >= 1,
        "compression: metadata-only hit skips the data-array read");
  Line zero{};
  const uint32_t wC = sendWrite(C, zero, ~0ull);
  check(waitFor({wC}), "compression: same-zero store completes");
  check(dut->io_stats_compDecompressions == 0,
        "compression: same-value store keeps the line compressed");
  const uint32_t cw0 = dut->io_stats_compAvoidedWrites;
  Line pat{};
  for (int i = 0; i < 16; i++) pat[i] = 0x12340000u + (uint32_t)i;
  const uint32_t wC2 = sendWrite(C, pat, ~0ull);
  check(waitFor({wC2}), "compression: divergent low-half store completes");
  check(dut->io_stats_compDecompressions >= 2,
        "compression: compressed sectors decompress on divergent store");
  check(dut->io_stats_compAvoidedWrites >= cw0,
        "compression: avoided-write evidence remains coherent");
  doFlush();
  check(wordOf(C) == 0x12340000u && wordOf(C + 60) == 0x1234000fu &&
        wordOf(C + 64) == 0 && wordOf(C + 124) == 0,
        "compression: expanded dirty half writes back, other half stays zero");
  const uint32_t rdC2 = sendRead(C + 64);
  check(waitFor({rdC2}), "compression: high-half read after flush completes");
  Line zeroHalf{};
  check(resp[rdC2].data == zeroHalf,
        "compression: compressed half reconstructs zero correctly");

  // ---- 4. ECC in the high half, scrub repair, double-bit drop
  newPhase();
  resetExtStats();
  scrubEnable = true;
  const uint64_t D = 0x13000;
  init128(D, 0x5000, 0x6000);
  const uint32_t warmD = sendRead(D + 4);
  check(waitFor({warmD}), "ecc: 128 B line warmed");
  const uint32_t ecc0 = dut->io_stats_eccCorrected;
  const uint32_t sched0 = dut->io_stats_eccScrubsScheduled;
  const uint32_t done0 = dut->io_stats_eccScrubsCompleted;
  const uint32_t rep0 = dut->io_stats_eccScrubArrayRepairs;
  const uint32_t mb0 = dut->io_stats_memWriteBytes;
  eccInjectValid = true;
  eccInjectDouble = false;
  eccInjectAddr = D;
  eccInjectBit = 20 * 32 + 7;  // word 20 is in the high 64 B half
  const uint32_t rdD = sendRead(D + 64 + 12);
  check(waitFor({rdD}), "ecc: injected high-half single-bit read completes");
  eccInjectValid = false;
  wantHi = Line{};
  for (int i = 0; i < 16; i++) wantHi[i] = 0x6000u + (uint32_t)i;
  check(resp[rdD].data == wantHi && dut->io_stats_eccCorrected == ecc0 + 1,
        "ecc: high-half single-bit error corrected and data returned");
  doScrubDrain();
  check(dut->io_stats_eccScrubsScheduled == sched0 + 1 &&
        dut->io_stats_eccScrubsCompleted == done0 + 1 &&
        dut->io_stats_eccScrubArrayRepairs == rep0 + 1,
        "ecc: one bounded scrub scheduled/repaired/completed");
  check(dut->io_stats_memWriteBytes == mb0 + 128,
        "ecc: scrub writes both corrected 64 B beats (128 B total)");
  check128(D, 0x5000, 0x6000, "ecc: scrubbed line matches original in backing");
  const uint32_t ecc1 = dut->io_stats_eccCorrected;
  const uint32_t rdD2 = sendRead(D + 64 + 12);
  check(waitFor({rdD2}), "ecc: post-scrub high-half read completes");
  check(resp[rdD2].data == wantHi && dut->io_stats_eccCorrected == ecc1,
        "ecc: array repair avoids repeat correction");
  eccInjectValid = true;
  eccInjectDouble = true;
  eccInjectAddr = D;
  eccInjectBit = 3 * 32 + 4;  // low-half word
  const uint32_t unc0 = dut->io_stats_eccUncorrected;
  const uint32_t rdD3 = sendRead(D);
  check(waitFor({rdD3}), "ecc: injected double-bit read completes");
  eccInjectValid = false;
  bool allZero = true;
  for (int i = 0; i < 16; i++) if (resp[rdD3].data[i] != 0) allZero = false;
  check(allZero && dut->io_stats_eccUncorrected == unc0 + 1 &&
        (dut->io_stats_eccFault & 1u) != 0,
        "ecc: double-bit error fails closed, drops line and sets sticky fault");
  eccClearPulse = true;
  step();
  newPhase();
  const uint32_t rdD4 = sendRead(D);
  check(waitFor({rdD4}), "ecc: clean refill after double-bit drop completes");
  Line wantLoD{};
  for (int i = 0; i < 16; i++) wantLoD[i] = 0x5000u + (uint32_t)i;
  check(resp[rdD4].data == wantLoD,
        "ecc: refetched low half is clean and correct");
  scrubEnable = false;

  // ---- 5. host coherence dirty 128 B line
  newPhase();
  resetExtStats();
  const uint64_t E = 0x14000;
  init128(E, 0x7000, 0x8000);
  const uint32_t er = sendRead(E);
  check(waitFor({er}), "coherence: 128 B line warmed");
  Line elo{}, ehi{};
  for (int i = 0; i < 16; i++) {
    elo[i] = 0xc0000000u + (uint32_t)i;
    ehi[i] = 0xd0000000u + (uint32_t)i;
  }
  const uint32_t ew1 = sendWrite(E, elo, ~0ull);
  const uint32_t ew2 = sendWrite(E + 64, ehi, ~0ull);
  check(waitFor({ew1, ew2}), "coherence: both halves dirtied");
  const uint32_t coh0 = dut->io_stats_cohWrites;
  cohAddr = E + 4;
  cohValid = true;
  bool cohDone = false;
  for (int i = 0; i < 5000; i++) {
    step();
    if (dut->io_coh_done) { cohDone = true; break; }
  }
  check(cohDone, "coherence: aperture completes");
  putWord(cohAddr, 0xeeeee321u);  // simulated host commit after done
  cohValid = false;
  idle(4);
  check(wordOf(E) == 0xc0000000u && wordOf(E + 4) == 0xeeeee321u &&
        wordOf(E + 68) == 0xd0000001u,
        "coherence: dirty 128 B line written back both halves before host store");
  check(dut->io_stats_cohWrites == coh0 + 1 &&
        dut->io_stats_cohHits >= 1 && dut->io_stats_cohWritebacks >= 1 &&
        dut->io_stats_cohInvalidations >= 1,
        "coherence: hit/writeback/invalidate counters advanced");
  newPhase();
  const uint32_t er2 = sendRead(E + 4);
  check(waitFor({er2}), "coherence: post-host read completes");
  check(resp[er2].data[1] == 0xeeeee321u,
        "coherence: device refill sees host commit (line was invalidated)");

  // ---- 6. atomic cleans dirty 128 B line before RMW
  newPhase();
  resetExtStats();
  const uint64_t F = 0x15000;
  init128(F, 0x9000, 0xa000);
  const uint32_t fr = sendRead(F);
  check(waitFor({fr}), "atomic: 128 B line warmed");
  Line flo{};
  for (int i = 0; i < 16; i++) flo[i] = 0x11110000u + (uint32_t)i;
  const uint32_t fw = sendWrite(F, flo, ~0ull);
  check(waitFor({fw}), "atomic: low half dirtied");
  const uint32_t wr0 = extWriteBeats;
  const uint32_t at = sendAtomic(F + 8, 0 /*ADD*/, 7);
  check(waitFor({at}), "atomic: RMW completes");
  check(extWriteBeats == wr0 + 1 && extAtomics == 1,
        "atomic: one 64 B dirty-half writeback + one RMW");
  check(resp[at].data[0] == 0x11110002u &&
        wordOf(F + 8) == 0x11110002u + 7u &&
        wordOf(F + 68) == 0xa001u,
        "atomic: RMW observes merged dirty word; other half untouched");

  // ---- 7. per-request cache-policy sideband
  doInvalidate();
  globalPolicy = 1;  // global streaming/evict-first
  newPhase();
  resetExtStats();
  const uint64_t baseS = 0x20000;  // stride 0x1000 aliases set 0 (32 sets)
  for (int k = 0; k < 5; k++) init128(baseS + (uint64_t)k * 0x1000,
    0xb000 + (uint32_t)k * 0x100, 0xc000 + (uint32_t)k * 0x100);
  const uint32_t sa = sendRead(baseS, 1);  // explicit default overrides global
  check(waitFor({sa}), "sideband: explicit default read A completes");
  for (int k = 1; k <= 4; k++) {
    const uint32_t sid = sendRead(baseS + (uint64_t)k * 0x1000, 0);
    check(waitFor({sid}), "sideband: inherited evict-first fill completes");
  }
  const uint32_t ev0 = dut->io_stats_evictions;
  const uint32_t readBeforeA = extReadBeats;
  const uint32_t ra = sendRead(baseS + 4, 0);
  check(waitFor({ra}), "sideband: A reread completes");
  check(extReadBeats == readBeforeA && resp[ra].data[0] == 0xb000u,
        "sideband: explicit default policy kept A resident against global evict-first");
  (void)ev0;

  // No-allocate sideband bypasses and does not allocate an MSHR/tag.
  doInvalidate();
  globalPolicy = 0;
  newPhase();
  resetExtStats();
  const uint64_t G = 0x2080;
  init128(G, 0xd000, 0xe000);
  const uint32_t mshr0 = dut->io_stats_mshrAllocs;
  const uint32_t byp0 = dut->io_stats_policyBypass;
  const uint32_t g0 = sendRead(G + 4, 3);
  check(waitFor({g0}), "sideband: no-allocate low read completes");
  const uint32_t g1 = sendRead(G + 64 + 4, 3);
  check(waitFor({g1}), "sideband: no-allocate high read completes");
  Line wantGlo{}, wantGhi{};
  for (int i = 0; i < 16; i++) {
    wantGlo[i] = 0xd000u + (uint32_t)i;
    wantGhi[i] = 0xe000u + (uint32_t)i;
  }
  check(resp[g0].data == wantGlo && resp[g1].data == wantGhi,
        "sideband: no-allocate returns both half payloads correctly");
  check(dut->io_stats_mshrAllocs == mshr0 &&
        dut->io_stats_policyBypass == byp0 + 2 &&
        extReadBeats == 4,
        "sideband: no-allocate bypasses twice (no MSHR, four beats total)");

  // Reserved sideband value is rejected loudly and still completes safely.
  newPhase();
  resetExtStats();
  const uint64_t H = 0x30000;
  init128(H, 0xf000, 0x10000);
  const uint32_t rej0 = dut->io_stats_policySidebandRejects;
  const uint32_t sreq0 = dut->io_stats_policySidebandReqs;
  const uint32_t hr = sendRead(H + 4, 4);
  check(waitFor({hr}), "sideband: reserved-value request completes safely");
  check((dut->io_stats_policySidebandRejects == rej0 + 1) &&
        (dut->io_stats_policySidebandReqs == sreq0 + 1) &&
        (dut->io_stats_policySidebandFault & 1u) != 0,
        "sideband: reserved policy latches sticky fault + reject/request counts");
  Line wantHlo{};
  for (int i = 0; i < 16; i++) wantHlo[i] = 0xf000u + (uint32_t)i;
  check(resp[hr].data == wantHlo,
        "sideband: rejected sideband fell back to global policy data path");
  sidebandClearPulse = true;
  step();
  check((dut->io_stats_policySidebandFault & 1u) == 0,
        "sideband: clear pulse drops sticky fault");
  sidebandClearCntPulse = true;
  step();
  check(dut->io_stats_policySidebandReqs == 0 &&
        dut->io_stats_policySidebandRejects == 0,
        "sideband: counter-clear pulse zeroes sideband counters");

  std::printf("l2-128-tb summary: cycles=%llu checks=%d reads=%u hits=%u "
              "misses=%u wb=%u mem_read=%u mem_write=%u bytes_read=%u "
              "bytes_write=%u ecc_corr=%u ecc_unc=%u ecc_sched=%u "
              "comp_sect=%u comp_line=%u decomp=%u sideband_req=%u "
              "sideband_rej=%u\n",
              (unsigned long long)cycles, checks,
              dut->io_stats_reads, dut->io_stats_readHits,
              dut->io_stats_readMisses, dut->io_stats_writebacks,
              dut->io_stats_memReads, dut->io_stats_memWrites,
              dut->io_stats_memReadBytes, dut->io_stats_memWriteBytes,
              dut->io_stats_eccCorrected, dut->io_stats_eccUncorrected,
              dut->io_stats_eccScrubsScheduled, dut->io_stats_compSectors,
              dut->io_stats_compLines, dut->io_stats_compDecompressions,
              dut->io_stats_policySidebandReqs,
              dut->io_stats_policySidebandRejects);
  if (failures) {
    std::printf("FAIL l2-128-tb: %d check(s) failed\n", failures);
    delete dut;
    return 1;
  }
  std::printf("PASS l2-128-tb: 128 B line fill/writeback, compression, ECC, "
              "coherence, atomic and per-request policy sideband checks\n");
  delete dut;
  return 0;
}
