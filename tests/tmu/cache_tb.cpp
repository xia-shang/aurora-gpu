// Standalone Verilator testbench for the G6.6b texture cache.
//
// The sampler issues one line lookup at a time, so the MSHR merge and full
// paths are only reachable by driving the cache directly with several
// outstanding lookups (tests/l2's approach).  The bench checks hit/miss,
// same-line merge, MSHR-full stall, invalidate and LRU eviction.

#include "VTextureCache.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>

static VTextureCache *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static uint64_t memReqs = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

// ------------------------------------------------------------------- memory
static uint8_t mem[1 << 20];
static std::deque<std::pair<uint64_t, uint64_t>> pending;  // line, ready
static bool respValid = false;
static uint64_t respLine = 0;

static uint32_t mem32(uint64_t addr) {
  return (uint32_t)mem[addr] | ((uint32_t)mem[addr + 1] << 8) |
         ((uint32_t)mem[addr + 2] << 16) | ((uint32_t)mem[addr + 3] << 24);
}
static void putWord(uint64_t addr, uint32_t v) {
  for (int i = 0; i < 4; i++) mem[addr + i] = (v >> (8 * i)) & 0xff;
}
static void initLine(uint64_t line, uint32_t seed) {
  for (int i = 0; i < 16; i++) putWord((line & ~63ull) + 4 * i, seed + i);
}

static void memInputs() {
  dut->io_mem_resp_valid = respValid;
  for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = 0;
  if (respValid) {
    for (int i = 0; i < 16; i++) {
      uint64_t a = (respLine & ~63ull) + 4 * i;
      dut->io_mem_resp_bits_data[i] |=
          (uint32_t)mem[a] | ((uint32_t)mem[a + 1] << 8) |
          ((uint32_t)mem[a + 2] << 16) | ((uint32_t)mem[a + 3] << 24);
    }
  }
}
static std::array<uint32_t, 16> sampledLine;

static void memAfter(bool reqFire, uint64_t reqAddr, bool respFire) {
  if (reqFire) {
    pending.push_back({reqAddr & ~63ull, cycles + 3});
    memReqs++;
  }
  if (respFire) respValid = false;
  if (!respValid && !pending.empty() && pending.front().second <= cycles) {
    respLine = pending.front().first;
    pending.pop_front();
    respValid = true;
  }
}

// -------------------------------------------------------------------- cycle
struct Handshake {
  bool reqFire = false;
  bool respFire = false;
  bool memFire = false;
  bool memRespFire = false;
};

static Handshake tick() {
  dut->io_mem_req_ready = 1;
  memInputs();
  dut->clock = 0;
  dut->eval();
  Handshake h;
  h.reqFire = dut->io_req_valid && dut->io_req_ready;
  h.respFire = dut->io_resp_valid && dut->io_resp_ready;
  h.memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  h.memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  uint64_t memAddr = dut->io_mem_req_bits_addr;
  if (h.respFire) {
    for (int i = 0; i < 16; i++) sampledLine[i] = dut->io_resp_bits_line[i];
  }
  dut->clock = 1;
  dut->eval();
  cycles++;
  memAfter(h.memFire, memAddr, h.memRespFire);
  return h;
}

static void sendReq(uint64_t addr) {
  bool accepted = false;
  for (int guard = 0; guard < 10000 && !accepted; guard++) {
    dut->io_req_valid = 1;
    dut->io_req_bits_addr = addr;
    dut->io_resp_ready = 0;
    Handshake h = tick();
    accepted = h.reqFire;
  }
  dut->io_req_valid = 0;
  if (!accepted) {
    std::printf("FAIL request 0x%llx never accepted\n",
                (unsigned long long)addr);
    failures++;
  }
}

static std::array<uint32_t, 16> recvResp() {
  for (int guard = 0; guard < 10000; guard++) {
    dut->io_req_valid = 0;
    dut->io_resp_ready = 1;
    Handshake h = tick();
    if (h.respFire) return sampledLine;
  }
  std::printf("FAIL response never arrived\n");
  failures++;
  return {};
}

static std::array<uint32_t, 16> lookup(uint64_t addr) {
  sendReq(addr);
  return recvResp();
}

static bool canAccept(uint64_t addr) {
  dut->io_req_valid = 1;
  dut->io_req_bits_addr = addr;
  dut->io_resp_ready = 0;
  memInputs();
  dut->clock = 0;
  dut->eval();
  bool ready = dut->io_req_ready;
  dut->clock = 1;
  dut->eval();
  cycles++;
  // Undo the dummy request: it did not fire when ready was low.
  bool fired = ready;
  memAfter(false, 0, false);
  dut->io_req_valid = 0;
  if (fired) {
    // The probe was a real accepted request; drain its response so the
    // caller's state is predictable.
    (void)recvResp();
  }
  return ready;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VTextureCache;
  dut->reset = 1;
  dut->clock = 0;
  dut->io_req_valid = 0;
  dut->io_resp_ready = 0;
  dut->io_invalidate = 0;
  dut->io_perfClear = 0;
  for (int i = 0; i < 16; i++) {
    memInputs();
    dut->clock = 0; dut->eval();
    dut->clock = 1; dut->eval(); cycles++;
  }
  dut->reset = 0;
  tick();

  // Warm line 0x000: first lookup misses, second hits without a new fill.
  initLine(0x000, 0x1000);
  auto a = lookup(0x000);
  check(a[0] == 0x1000 && a[15] == 0x100f, "cold lookup returns line data");
  uint64_t reqsAfterCold = memReqs;
  auto b = lookup(0x000);
  check(b == a, "warm lookup returns the same line");
  check(memReqs == reqsAfterCold, "warm lookup does not read memory");

  // Same-line merge: two lookups to 0x100 while the fill is outstanding.
  initLine(0x100, 0x2000);
  uint64_t memBeforeMerge = memReqs;
  sendReq(0x100);
  sendReq(0x104);  // same 64 B line; must merge, not allocate a second MSHR
  auto m0 = recvResp();
  auto m1 = recvResp();
  check(m0[0] == 0x2000 && m1[0] == 0x2000, "merged lookups both return the line");
  check(dut->io_stats_merges >= 1, "same-line miss merges (stats.merges)");
  check(memReqs == memBeforeMerge + 1,
        "merged lookups issue exactly one memory read");

  // MSHR full: two distinct misses occupy both entries, a third stalls.
  initLine(0x200, 0x3000);
  initLine(0x240, 0x4000);
  initLine(0x280, 0x5000);
  sendReq(0x200);
  sendReq(0x240);
  // The two probes above consume no responses yet.  A third miss must not be
  // accepted while both MSHRs are busy.
  dut->io_req_valid = 1;
  dut->io_req_bits_addr = 0x280;
  bool fullSeen = false;
  bool thirdAccepted = false;
  for (int i = 0; i < 20; i++) {
    Handshake h = tick();
    if (!h.reqFire) fullSeen = true;
    if (h.reqFire) { thirdAccepted = true; break; }
  }
  dut->io_req_valid = 0;
  check(fullSeen, "third distinct miss stalls while both MSHRs are busy");
  check(dut->io_stats_mshrFull > 0, "MSHR-full counter moves");
  // Drain the two fills; if the probe was eventually accepted, drain its
  // response too.
  (void)recvResp();
  (void)recvResp();
  if (thirdAccepted) (void)recvResp();
  (void)lookup(0x280);

  // Invalidate drops the line: the next lookup misses again.
  uint64_t beforeInv = memReqs;
  dut->io_invalidate = 1;
  tick();
  dut->io_invalidate = 0;
  auto inv = lookup(0x000);
  check(inv[0] == 0x1000, "lookup after invalidate returns the line");
  check(memReqs > beforeInv, "invalidate forces a refill");

  // LRU: three lines that alias in one 2-way set force an eviction.
  uint64_t evBefore = memReqs;
  initLine(0x800, 0x6000);
  initLine(0x1000, 0x7000);
  initLine(0x1800, 0x8000);
  (void)lookup(0x800);
  (void)lookup(0x1000);
  (void)lookup(0x1800);  // evicts the LRU way of set 0
  check(dut->io_stats_evictions >= 1, "LRU evicts a valid line in a full set");
  check(memReqs >= evBefore + 3, "each distinct line allocated a fill");

  std::printf("cache-tb summary: cycles=%llu mem=%llu reqs=%u hits=%u "
              "misses=%u merge=%u full=%u fill=%u evict=%u inv=%u\n",
              (unsigned long long)cycles, (unsigned long long)memReqs,
              dut->io_stats_reqs, dut->io_stats_hits, dut->io_stats_misses,
              dut->io_stats_merges, dut->io_stats_mshrFull,
              dut->io_stats_fills, dut->io_stats_evictions,
              dut->io_stats_invalidations);

  delete dut;
  if (failures) {
    std::printf("FAIL %d check(s)\n", failures);
    return 1;
  }
  std::printf("PASS all cache checks\n");
  return 0;
}
