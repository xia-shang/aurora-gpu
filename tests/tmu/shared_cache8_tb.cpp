// Standalone Verilator scale-out bench for the 8-requester shared L1T cache
// (G6.9g/rptmux wide 2-CU / multi-requester profile).  Exercises cross-port
// same-line MSHR merges over all 8 ports, per-port response backpressure/FIFO
// order, host/device line invalidation, in-flight fill poisoning, global
// invalidation and seeded 8-port randomized traffic with exact counter sums.
#include "VSharedTextureCache8.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr int PORTS = 8;
static constexpr int WORDS = 16;
static VSharedTextureCache8 *dut = nullptr;
static int failures = 0, checks = 0;
static uint64_t cycles = 0, memReqs = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  checks++;
  if (!ok) failures++;
}

static std::array<uint32_t, WORDS> lineData(uint64_t line) {
  line &= ~63ull;
  std::array<uint32_t, WORDS> out{};
  uint32_t seed = static_cast<uint32_t>(line ^ (line >> 32)) * 0x9E3779B1u;
  seed ^= seed >> 13;
  for (int i = 0; i < WORDS; i++)
    out[i] = seed + static_cast<uint32_t>(i) * 0x01020304u;
  return out;
}

static std::deque<std::pair<uint64_t, uint64_t>> memQ;  // line, ready cycle
static bool memRespValid = false;
static uint64_t memRespLine = 0;
static int memLatency = 3;

static bool reqFire[PORTS], respFire[PORTS];
static uint64_t reqAddr[PORTS];
static uint8_t reqTag[PORTS];
static std::array<uint32_t, WORDS> respData[PORTS];
static uint8_t respTag[PORTS], respSrc[PORTS];

#define REQ_PIN(p, valid, addr, tag)                                         \
  do {                                                                        \
    if ((p) == 0) { dut->io_req_0_valid = valid; dut->io_req_0_bits_addr = addr; dut->io_req_0_bits_tag = tag; } \
    else if ((p) == 1) { dut->io_req_1_valid = valid; dut->io_req_1_bits_addr = addr; dut->io_req_1_bits_tag = tag; } \
    else if ((p) == 2) { dut->io_req_2_valid = valid; dut->io_req_2_bits_addr = addr; dut->io_req_2_bits_tag = tag; } \
    else if ((p) == 3) { dut->io_req_3_valid = valid; dut->io_req_3_bits_addr = addr; dut->io_req_3_bits_tag = tag; } \
    else if ((p) == 4) { dut->io_req_4_valid = valid; dut->io_req_4_bits_addr = addr; dut->io_req_4_bits_tag = tag; } \
    else if ((p) == 5) { dut->io_req_5_valid = valid; dut->io_req_5_bits_addr = addr; dut->io_req_5_bits_tag = tag; } \
    else if ((p) == 6) { dut->io_req_6_valid = valid; dut->io_req_6_bits_addr = addr; dut->io_req_6_bits_tag = tag; } \
    else { dut->io_req_7_valid = valid; dut->io_req_7_bits_addr = addr; dut->io_req_7_bits_tag = tag; } \
  } while (0)
#define REQ_READY(p) ((p)==0?dut->io_req_0_ready:(p)==1?dut->io_req_1_ready:(p)==2?dut->io_req_2_ready:(p)==3?dut->io_req_3_ready:(p)==4?dut->io_req_4_ready:(p)==5?dut->io_req_5_ready:(p)==6?dut->io_req_6_ready:dut->io_req_7_ready)
#define RESP_READY(p,r) do { if((p)==0)dut->io_resp_0_ready=r; else if((p)==1)dut->io_resp_1_ready=r; else if((p)==2)dut->io_resp_2_ready=r; else if((p)==3)dut->io_resp_3_ready=r; else if((p)==4)dut->io_resp_4_ready=r; else if((p)==5)dut->io_resp_5_ready=r; else if((p)==6)dut->io_resp_6_ready=r; else dut->io_resp_7_ready=r; } while(0)
#define RESP_VALID(p) ((p)==0?dut->io_resp_0_valid:(p)==1?dut->io_resp_1_valid:(p)==2?dut->io_resp_2_valid:(p)==3?dut->io_resp_3_valid:(p)==4?dut->io_resp_4_valid:(p)==5?dut->io_resp_5_valid:(p)==6?dut->io_resp_6_valid:dut->io_resp_7_valid)
#define RESP_DATA(p,i) ((p)==0?dut->io_resp_0_bits_line[i]:(p)==1?dut->io_resp_1_bits_line[i]:(p)==2?dut->io_resp_2_bits_line[i]:(p)==3?dut->io_resp_3_bits_line[i]:(p)==4?dut->io_resp_4_bits_line[i]:(p)==5?dut->io_resp_5_bits_line[i]:(p)==6?dut->io_resp_6_bits_line[i]:dut->io_resp_7_bits_line[i])
#define RESP_TAG(p) ((p)==0?dut->io_resp_0_bits_tag:(p)==1?dut->io_resp_1_bits_tag:(p)==2?dut->io_resp_2_bits_tag:(p)==3?dut->io_resp_3_bits_tag:(p)==4?dut->io_resp_4_bits_tag:(p)==5?dut->io_resp_5_bits_tag:(p)==6?dut->io_resp_6_bits_tag:dut->io_resp_7_bits_tag)
#define RESP_SRC(p) ((p)==0?dut->io_resp_0_bits_src:(p)==1?dut->io_resp_1_bits_src:(p)==2?dut->io_resp_2_bits_src:(p)==3?dut->io_resp_3_bits_src:(p)==4?dut->io_resp_4_bits_src:(p)==5?dut->io_resp_5_bits_src:(p)==6?dut->io_resp_6_bits_src:dut->io_resp_7_bits_src)

struct Drive {
  bool reqValid[PORTS] = {};
  uint64_t reqAddr[PORTS] = {};
  uint8_t reqTag[PORTS] = {};
  bool respReady[PORTS];
  Drive() { for (int p = 0; p < PORTS; p++) respReady[p] = true; }
};

static void step(Drive &d) {
  if (memRespValid) {
    dut->io_mem_resp_valid = 1;
    auto payload = lineData(memRespLine);
    for (int i = 0; i < WORDS; i++)
      dut->io_mem_resp_bits_data[i] = payload[i];
  } else {
    dut->io_mem_resp_valid = 0;
    for (int i = 0; i < WORDS; i++) dut->io_mem_resp_bits_data[i] = 0;
  }
  dut->io_mem_req_ready = 1;
  for (int p = 0; p < PORTS; p++) {
    REQ_PIN(p, d.reqValid[p], d.reqAddr[p], d.reqTag[p]);
    RESP_READY(p, d.respReady[p]);
  }
  dut->clock = 0;
  dut->eval();
  for (int p = 0; p < PORTS; p++) {
    reqFire[p] = d.reqValid[p] && REQ_READY(p);
    reqAddr[p] = d.reqAddr[p];
    reqTag[p] = d.reqTag[p];
    respFire[p] = RESP_VALID(p) && d.respReady[p];
    if (respFire[p]) {
      for (int i = 0; i < WORDS; i++) respData[p][i] = RESP_DATA(p, i);
      respTag[p] = RESP_TAG(p);
      respSrc[p] = RESP_SRC(p);
    }
  }
  bool memReqFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  uint64_t memAddr = dut->io_mem_req_bits_addr;
  bool memRespFire = memRespValid && dut->io_mem_resp_ready;
  dut->clock = 1;
  dut->eval();
  cycles++;
  if (memReqFire) {
    memQ.push_back({memAddr & ~63ull, cycles + memLatency});
    memReqs++;
  }
  if (memRespFire) memRespValid = false;
  if (!memRespValid && !memQ.empty() && memQ.front().second <= cycles) {
    memRespLine = memQ.front().first;
    memQ.pop_front();
    memRespValid = true;
  }
}

static void resetDut() {
  dut->reset = 1;
  dut->clock = 0;
  dut->eval();
  Drive d;
  for (int p = 0; p < PORTS; p++) d.respReady[p] = false;
  for (int i = 0; i < 3; i++) { step(d); }
  dut->reset = 0;
  for (int p = 0; p < PORTS; p++) d.respReady[p] = true;
  step(d);
}

static bool validData(const std::array<uint32_t, WORDS> &a, uint64_t line) {
  auto want = lineData(line);
  return std::memcmp(a.data(), want.data(), sizeof(want)) == 0;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VSharedTextureCache8;
  resetDut();
  uint64_t line = 0x12340;
  memLatency = 30;
  // Phase 1: all 8 ports request the same line simultaneously.
  Drive d;
  for (int p = 0; p < PORTS; p++) {
    d.reqValid[p] = true; d.reqAddr[p] = line + p * 4; d.reqTag[p] = 0x10 + p;
  }
  int accepted = 0;
  for (int p = 0; p < PORTS; p++) d.respReady[p] = false;
  for (int i = 0; i < 200 && accepted < PORTS; i++) {
    step(d);
    for (int p = 0; p < PORTS; p++) {
      if (reqFire[p]) {
        accepted++;
        d.reqValid[p] = false;
      }
    }
  }
  int got = 0;
  std::array<bool, PORTS> seen{};
  for (int p = 0; p < PORTS; p++) d.respReady[p] = true;
  for (int i = 0; i < 300 && got < PORTS; i++) {
    step(d);
    for (int p = 0; p < PORTS; p++) {
      if (respFire[p]) {
        got++;
        seen[p] = true;
        bool ok = respTag[p] == 0x10 + p && respSrc[p] == p &&
                  validData(respData[p], line);
        if (!ok) check(false, "8-port same-line merge response exact");
      }
    }
  }
  bool all_seen = true;
  for (int p = 0; p < PORTS; p++) all_seen = all_seen && seen[p];
  check(accepted == PORTS && got == PORTS && all_seen,
        "all 8 requesters accepted and answered merged same-line miss");
  check(dut->io_stats_reqs == PORTS && dut->io_stats_misses == 1 &&
        dut->io_stats_merges == PORTS - 1 && dut->io_stats_fills == 1,
        "exact shared req/miss/merge/fill counters for 8-port merge");

  // Phase 2: hits on all 8 ports, then 8-entry FIFO backpressure on port 5.
  Drive h;
  for (int p = 0; p < PORTS; p++) {
    h.reqValid[p] = true; h.reqAddr[p] = line + p * 4; h.reqTag[p] = 0x20 + p;
  }
  int hitGot = 0;
  h.respReady[5] = false;
  for (int i = 0; i < 300 && hitGot < 7; i++) {
    step(h);
    for (int p = 0; p < PORTS; p++) {
      if (reqFire[p]) h.reqValid[p] = false;
      if (respFire[p] && p != 5) {
        hitGot++;
        if (respSrc[p] != p || respTag[p] != 0x20 + p ||
            !validData(respData[p], line))
          check(false, "8-port hit response exact");
      }
    }
  }
  for (int i = 0; i < 40 && !RESP_VALID(5); i++) step(h);
  bool heldValid = RESP_VALID(5);
  for (int i = 0; i < 8; i++) {
    step(h);
    heldValid = heldValid && RESP_VALID(5);
  }
  h.respReady[5] = true;
  for (int i = 0; i < 100 && hitGot < PORTS; i++) {
    step(h);
    for (int p = 0; p < PORTS; p++) {
      if (reqFire[p]) h.reqValid[p] = false;
      if (respFire[p]) {
        hitGot++;
        if (respSrc[p] != p || respTag[p] != 0x20 + p ||
            !validData(respData[p], line))
          check(false, "8-port hit response exact");
      }
    }
  }
  check(hitGot == PORTS && heldValid,
        "8-port hits with held response valid/backpressure");
  // Port 5 FIFO full: 8 outstanding hits with no response consumption, then
  // a ninth valid request must backpressure and count respStallCycles.
  Drive f;
  f.respReady[5] = false;
  int p5Accepted = 0;
  for (int t = 0; t < 8; t++) {
    for (int i = 0; i < 60; i++) {
      f.reqValid[5] = true;
      f.reqAddr[5] = line; f.reqTag[5] = 0x60 + t;
      step(f);
      if (reqFire[5]) { p5Accepted++; break; }
    }
  }
  f.reqTag[5] = 0x68;
  bool blocked = false;
  for (int i = 0; i < 12; i++) {
    step(f);
    if (!reqFire[5] && !dut->io_req_5_ready) blocked = true;
  }
  check(p5Accepted == 8 && blocked && dut->io_stats_respStallCycles > 0,
        "9th request on full 8-entry response FIFO backpressures loudly");
  f.respReady[5] = true;
  int p5Consumed = 0;
  bool orderOk = true;
  for (int i = 0; i < 400 && p5Consumed < 9; i++) {
    step(f);
    if (respFire[5]) {
      if (respTag[5] != 0x60 + p5Consumed || respSrc[5] != 5)
        orderOk = false;
      p5Consumed++;
    }
    if (reqFire[5]) f.reqValid[5] = false;
  }
  check(p5Consumed == 9 && orderOk,
        "FIFO backpressure preserves exact per-port tag response order");

  // Phase 3: host invalidation forces a refill; global invalidate drops line.
  Drive inv;
  dut->io_invalidateAddrValid = 1;
  dut->io_invalidateAddr = line;
  dut->io_invalidateAddrKind = 1;
  step(inv);
  dut->io_invalidateAddrValid = 0;
  uint64_t memBefore = memReqs;
  inv.reqValid[2] = true; inv.reqAddr[2] = line; inv.reqTag[2] = 0x31;
  for (int i = 0; i < 80 && !reqFire[2]; i++) step(inv);
  inv.reqValid[2] = false;
  bool gotInv = false;
  for (int i = 0; i < 200 && !gotInv; i++) {
    if (respFire[2]) gotInv = respTag[2] == 0x31 && validData(respData[2], line);
    step(inv);
  }
  check(gotInv && memReqs == memBefore + 1,
        "host line invalidation drops resident line and refills exact");

  // Phase 4: in-flight fill poisoning: invalidate while fill is pending.
  uint64_t poison = 0x23440;
  memLatency = 14;
  Drive pz;
  pz.reqValid[7] = true; pz.reqAddr[7] = poison; pz.reqTag[7] = 0x41;
  for (int i = 0; i < 60 && !reqFire[7]; i++) step(pz);
  pz.reqValid[7] = false;
  for (int i = 0; i < 100 && memQ.empty(); i++) step(pz);
  dut->io_invalidateAddrValid = 1;
  dut->io_invalidateAddr = poison;
  dut->io_invalidateAddrKind = 2;
  step(pz);
  dut->io_invalidateAddrValid = 0;
  for (int i = 0; i < 200 && !respFire[7]; i++) step(pz);
  memLatency = 3;
  uint64_t memBeforePoison = memReqs;
  pz.reqValid[7] = true; pz.reqAddr[7] = poison; pz.reqTag[7] = 0x42;
  for (int i = 0; i < 60 && !reqFire[7]; i++) step(pz);
  pz.reqValid[7] = false;
  bool gotRefill = false;
  for (int i = 0; i < 200 && !gotRefill; i++) {
    if (respFire[7] && respTag[7] == 0x42)
      gotRefill = validData(respData[7], poison);
    step(pz);
  }
  check(gotRefill && memReqs >= memBeforePoison + 1,
        "in-flight fill poisoning never installs stale line; next lookup refills");

  // Phase 4b: global invalidation drops all resident lines.
  uint32_t invBefore = dut->io_stats_invalidations;
  Drive g;
  dut->io_invalidate = 1;
  step(g);
  dut->io_invalidate = 0;
  uint64_t memG = memReqs;
  g.reqValid[0] = true; g.reqAddr[0] = line; g.reqTag[0] = 0x51;
  for (int i = 0; i < 60 && !reqFire[0]; i++) step(g);
  g.reqValid[0] = false;
  bool gotG = false;
  for (int i = 0; i < 200 && !gotG; i++) {
    step(g);
    if (respFire[0] && respTag[0] == 0x51)
      gotG = validData(respData[0], line);
  }
  check(dut->io_stats_invalidations == invBefore + 1 && gotG &&
        memReqs == memG + 1,
        "global invalidation drops resident lines and forces a refill");

  // Phase 5: seeded 8-port random traffic with backpressure and line invals.
  uint32_t rng = 0x8A11CEu;
  auto xorshift = [&]() {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
  };
  struct Pending { uint8_t tag; uint64_t line; };
  std::deque<Pending> pend[PORTS];
  uint64_t acceptedTotal = 0, consumedTotal = 0;
  Drive r;
  for (int p = 0; p < PORTS; p++) r.respReady[p] = true;
  for (int round = 0; round < 4000; round++) {
    int p = xorshift() % PORTS;
    if (!r.reqValid[p] && pend[p].size() < 8) {
      uint64_t addr = 0x40000 + ((xorshift() % 6) * 64) + p * 4;
      uint8_t tag = static_cast<uint8_t>(xorshift() & 0xFF);
      bool dup = false;
      for (auto &e : pend[p]) if (e.tag == tag) dup = true;
      if (!dup) {
        r.reqValid[p] = true; r.reqAddr[p] = addr; r.reqTag[p] = tag;
      }
    }
    for (int q = 0; q < PORTS; q++) r.respReady[q] = (xorshift() & 3u) != 0;
    if ((round % 113) == 0) {
      dut->io_invalidateAddrValid = 1;
      dut->io_invalidateAddr = 0x40000 + ((xorshift() % 6) * 64);
      dut->io_invalidateAddrKind = (xorshift() & 1u) ? 1 : 2;
    } else {
      dut->io_invalidateAddrValid = 0;
    }
    // Drive for one cycle and record fires.
    step(r);
    for (int q = 0; q < PORTS; q++) {
      if (reqFire[q]) {
        r.reqValid[q] = false;
        uint64_t ln = reqAddr[q] & ~63ull;
        pend[q].push_back({reqTag[q], ln});
        acceptedTotal++;
      }
      if (respFire[q]) {
        bool found = false;
        for (size_t i = 0; i < pend[q].size(); i++) {
          if (pend[q][i].tag == respTag[q]) {
            bool ok = respSrc[q] == q &&
                      validData(respData[q], pend[q][i].line);
            if (!ok) check(false, "8-port random response tag/data/src exact");
            pend[q].erase(pend[q].begin() + i);
            found = true;
            break;
          }
        }
        if (!found) check(false, "8-port random response has pending tag");
        consumedTotal++;
      }
    }
  }
  dut->io_invalidateAddrValid = 0;
  for (int p = 0; p < PORTS; p++) r.respReady[p] = true;
  for (int i = 0; i < 20000; i++) {
    bool any = false;
    for (int p = 0; p < PORTS; p++) any = any || r.reqValid[p] || !pend[p].empty();
    if (!any && memQ.empty() && !memRespValid) {
      // one idle step to deliver final queued responses
      if (!respFire[0] && !respFire[1] && !respFire[2] && !respFire[3] &&
          !respFire[4] && !respFire[5] && !respFire[6] && !respFire[7])
        break;
    }
    step(r);
    for (int q = 0; q < PORTS; q++) {
      if (reqFire[q]) { r.reqValid[q] = false; pend[q].push_back({reqTag[q], reqAddr[q] & ~63ull}); acceptedTotal++; }
      if (respFire[q]) {
        bool found = false;
        for (size_t i = 0; i < pend[q].size(); i++) {
          if (pend[q][i].tag == respTag[q]) {
            if (!validData(respData[q], pend[q][i].line) || respSrc[q] != q)
              check(false, "8-port random drain exact");
            pend[q].erase(pend[q].begin() + i);
            found = true; break;
          }
        }
        if (!found) check(false, "8-port random drain tag");
        consumedTotal++;
      }
    }
  }
  bool drained = true;
  for (int p = 0; p < PORTS; p++) drained = drained && pend[p].empty();
  check(acceptedTotal > 300 && acceptedTotal == consumedTotal && drained,
        "8-port randomized scale-out delivered every tagged request once");
  uint32_t reqs = dut->io_stats_reqs, hits = dut->io_stats_hits,
           misses = dut->io_stats_misses, merges = dut->io_stats_merges;
  check(reqs == hits + misses + merges,
        "8-port randomized aggregate req = hit + miss + merge request count");
  uint32_t pr = 0, ph = 0, pm = 0, pg = 0;
#define ACC_PORT_STATS(p) pr += dut->io_portStats_##p##_reqs; ph += dut->io_portStats_##p##_hits; pm += dut->io_portStats_##p##_misses; pg += dut->io_portStats_##p##_merges;
  ACC_PORT_STATS(0) ACC_PORT_STATS(1) ACC_PORT_STATS(2) ACC_PORT_STATS(3)
  ACC_PORT_STATS(4) ACC_PORT_STATS(5) ACC_PORT_STATS(6) ACC_PORT_STATS(7)
  check(pr == reqs && ph == hits && pm == misses && pg == merges,
        "8-port per-port counters sum to shared counters");
  std::printf("shared-cache8-tb summary: cycles=%llu mem=%llu reqs=%u hits=%u misses=%u merge=%u fill=%u evict=%u inv=%u line_inv=%u host_inv=%u write_inv=%u inv_lines=%u hum=%u resp_stall=%u\n",
              (unsigned long long)cycles, (unsigned long long)memReqs,
              reqs, hits, misses, merges, dut->io_stats_fills,
              dut->io_stats_evictions, dut->io_stats_invalidations,
              dut->io_stats_lineInvalidations,
              dut->io_stats_hostInvalidations,
              dut->io_stats_writeInvalidations,
              dut->io_stats_invalidatedLines, dut->io_stats_hitUnderMiss,
              dut->io_stats_respStallCycles);
  delete dut;
  if (failures) { std::printf("FAIL %d check(s)\n", failures); return 1; }
  std::printf("PASS all 8-port shared cache checks (%d checks)\n", checks);
  return 0;
}
