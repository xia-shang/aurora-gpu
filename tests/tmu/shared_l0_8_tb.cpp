// Standalone Verilator scale-out bench for the 8-requester shared L0 texture
// and L0 instruction cache wrappers (G6.9g/rptmux S3.5 wide 2-CU /
// multi-requester profile; default 4-port benches unchanged).
//
// Build with no extra defines for SharedL0TextureCache8 (`l1Req`/`l1Resp`
// downstream port) or with -DUSE_L0I for SharedL0InstructionCache8
// (`downReq`/`downResp` downstream port).
#include "verilated.h"

#ifdef USE_L0I
#include "VSharedL0InstructionCache8.h"
using DutType = VSharedL0InstructionCache8;
static VSharedL0InstructionCache8 *dut = nullptr;
#define DUT_NAME "VSharedL0InstructionCache8"
#define DOWN_REQ downReq
#define DOWN_RESP downResp
#define STAT_DOWN_REQS io_stats_downReqs
#define STAT_DOWN_STALL io_stats_downStallCycles
#else
#include "VSharedL0TextureCache8.h"
using DutType = VSharedL0TextureCache8;
static VSharedL0TextureCache8 *dut = nullptr;
#define DUT_NAME "VSharedL0TextureCache8"
#define DOWN_REQ l1Req
#define DOWN_RESP l1Resp
#define STAT_DOWN_REQS io_stats_l1Reqs
#define STAT_DOWN_STALL io_stats_l1StallCycles
#endif

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <unordered_map>

static constexpr int PORTS = 8;
static constexpr int WORDS = 16;
static int failures = 0, checks = 0;
static uint64_t cycles = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  checks++;
  if (!ok) failures++;
}

static uint32_t seedFor(uint64_t line, uint32_t version) {
  uint64_t x = (line & ~63ull) ^ (static_cast<uint64_t>(version) << 32);
  uint32_t s = static_cast<uint32_t>(x ^ (x >> 32)) * 0x9E3779B1u;
  s ^= s >> 13;
  return s;
}

static std::array<uint32_t, WORDS> lineData(uint64_t line, uint32_t version) {
  line &= ~63ull;
  uint32_t seed = seedFor(line, version);
  std::array<uint32_t, WORDS> out{};
  for (int i = 0; i < WORDS; i++)
    out[i] = seed + static_cast<uint32_t>(i) * 0x01020304u;
  return out;
}

static std::unordered_map<uint64_t, uint32_t> lineVersion;
static uint32_t versionOf(uint64_t line) {
  line &= ~63ull;
  auto it = lineVersion.find(line);
  return it == lineVersion.end() ? 0u : it->second;
}
static void bumpVersion(uint64_t line) {
  line &= ~63ull;
  lineVersion[line] = versionOf(line) + 1u;
}

#define GLUE2(a, b) a##b
#define GLUE(a, b) GLUE2(a, b)
#define DREQ_VALID dut->GLUE(io_, GLUE(DOWN_REQ, _valid))
#define DREQ_READY dut->GLUE(io_, GLUE(DOWN_REQ, _ready))
#define DREQ_ADDR dut->GLUE(io_, GLUE(DOWN_REQ, _bits_addr))
#define DREQ_TAG dut->GLUE(io_, GLUE(DOWN_REQ, _bits_tag))
#define DRESP_VALID dut->GLUE(io_, GLUE(DOWN_RESP, _valid))
#define DRESP_READY dut->GLUE(io_, GLUE(DOWN_RESP, _ready))
#define DRESP_LINE dut->GLUE(io_, GLUE(DOWN_RESP, _bits_line))
#define DRESP_TAG dut->GLUE(io_, GLUE(DOWN_RESP, _bits_tag))
#define DRESP_SRC dut->GLUE(io_, GLUE(DOWN_RESP, _bits_src))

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
#define RESP_READY(p, r) do { if((p)==0)dut->io_resp_0_ready=r; else if((p)==1)dut->io_resp_1_ready=r; else if((p)==2)dut->io_resp_2_ready=r; else if((p)==3)dut->io_resp_3_ready=r; else if((p)==4)dut->io_resp_4_ready=r; else if((p)==5)dut->io_resp_5_ready=r; else if((p)==6)dut->io_resp_6_ready=r; else dut->io_resp_7_ready=r; } while(0)
#define RESP_VALID(p) ((p)==0?dut->io_resp_0_valid:(p)==1?dut->io_resp_1_valid:(p)==2?dut->io_resp_2_valid:(p)==3?dut->io_resp_3_valid:(p)==4?dut->io_resp_4_valid:(p)==5?dut->io_resp_5_valid:(p)==6?dut->io_resp_6_valid:dut->io_resp_7_valid)
#define RESP_DATA(p, i) ((p)==0?dut->io_resp_0_bits_line[i]:(p)==1?dut->io_resp_1_bits_line[i]:(p)==2?dut->io_resp_2_bits_line[i]:(p)==3?dut->io_resp_3_bits_line[i]:(p)==4?dut->io_resp_4_bits_line[i]:(p)==5?dut->io_resp_5_bits_line[i]:(p)==6?dut->io_resp_6_bits_line[i]:dut->io_resp_7_bits_line[i])
#define RESP_TAG(p) ((p)==0?dut->io_resp_0_bits_tag:(p)==1?dut->io_resp_1_bits_tag:(p)==2?dut->io_resp_2_bits_tag:(p)==3?dut->io_resp_3_bits_tag:(p)==4?dut->io_resp_4_bits_tag:(p)==5?dut->io_resp_5_bits_tag:(p)==6?dut->io_resp_6_bits_tag:dut->io_resp_7_bits_tag)
#define RESP_SRC(p) ((p)==0?dut->io_resp_0_bits_src:(p)==1?dut->io_resp_1_bits_src:(p)==2?dut->io_resp_2_bits_src:(p)==3?dut->io_resp_3_bits_src:(p)==4?dut->io_resp_4_bits_src:(p)==5?dut->io_resp_5_bits_src:(p)==6?dut->io_resp_6_bits_src:dut->io_resp_7_bits_src)

struct DownPending {
  uint64_t line;
  uint32_t version;
  uint8_t tag;
  uint64_t readyCycle;
};
static std::deque<DownPending> downQ;
static int downLatency = 4;

static bool reqFire[PORTS], respFire[PORTS];
static uint64_t reqAddr[PORTS];
static uint8_t reqTag[PORTS];
static std::array<uint32_t, WORDS> respData[PORTS];
static uint8_t respTag[PORTS], respSrc[PORTS];

struct Drive {
  bool reqValid[PORTS] = {};
  uint64_t reqAddr[PORTS] = {};
  uint8_t reqTag[PORTS] = {};
  bool respReady[PORTS];
  Drive() { for (int p = 0; p < PORTS; p++) respReady[p] = true; }
};

static void step(Drive &d) {
  // Drive downstream response from the head of downQ when due.
  bool haveResp = !downQ.empty() && downQ.front().readyCycle <= cycles;
  if (haveResp) {
    auto payload = lineData(downQ.front().line, downQ.front().version);
    DRESP_VALID = 1;
    for (int i = 0; i < WORDS; i++) DRESP_LINE[i] = payload[i];
    DRESP_TAG = downQ.front().tag;
    DRESP_SRC = 0;
  } else {
    DRESP_VALID = 0;
    for (int i = 0; i < WORDS; i++) DRESP_LINE[i] = 0;
    DRESP_TAG = 0;
    DRESP_SRC = 0;
  }
  DREQ_READY = 1;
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
  bool downReqFire = DREQ_VALID && DREQ_READY;
  uint64_t downAddr = DREQ_ADDR;
  uint8_t downTag = DREQ_TAG;
  bool downRespFire = DRESP_VALID && DRESP_READY;
  dut->clock = 1;
  dut->eval();
  cycles++;
  if (downReqFire) {
    DownPending e;
    e.line = downAddr & ~63ull;
    e.version = versionOf(e.line);
    e.tag = downTag;
    e.readyCycle = cycles + downLatency;
    downQ.push_back(e);
  }
  if (downRespFire) downQ.pop_front();
}

static void resetDut() {
  dut->reset = 1;
  dut->clock = 0;
  dut->eval();
  dut->io_invalidate = 0;
  dut->io_invalidateLocal = 0;
  dut->io_invalidateAddrValid = 0;
  dut->io_invalidateAddr = 0;
  dut->io_invalidateAddrKind = 0;
  dut->io_perfClear = 0;
  Drive d;
  for (int p = 0; p < PORTS; p++) d.respReady[p] = false;
  for (int i = 0; i < 4; i++) step(d);
  dut->reset = 0;
  for (int p = 0; p < PORTS; p++) d.respReady[p] = true;
  step(d);
  downQ.clear();
}

static bool validData(const std::array<uint32_t, WORDS> &a, uint64_t line,
                      uint32_t version) {
  auto want = lineData(line, version);
  return std::memcmp(a.data(), want.data(), sizeof(want)) == 0;
}

static bool validDataRange(const std::array<uint32_t, WORDS> &a, uint64_t line,
                           uint32_t fromVersion, uint32_t toVersion) {
  for (uint32_t v = fromVersion; v <= toVersion; v++)
    if (validData(a, line, v)) return true;
  return false;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new DutType;
  resetDut();
  uint64_t line = 0x12340;
  downLatency = 30;

  // Phase 1: all 8 ports request the same cold line: one downstream lookup,
  // one miss and 7 merges, each requester gets its own tag/src/data.
  Drive d;
  for (int p = 0; p < PORTS; p++) {
    d.reqValid[p] = true; d.reqAddr[p] = line + p * 4; d.reqTag[p] = 0x10 + p;
    d.respReady[p] = false;
  }
  int accepted = 0;
  for (int i = 0; i < 200 && accepted < PORTS; i++) {
    step(d);
    for (int p = 0; p < PORTS; p++) {
      if (reqFire[p]) { accepted++; d.reqValid[p] = false; }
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
        if (respTag[p] != 0x10 + p || respSrc[p] != p ||
            !validData(respData[p], line, versionOf(line)))
          check(false, "8-port L0 same-line merge response exact");
      }
    }
  }
  bool allSeen = true;
  for (int p = 0; p < PORTS; p++) allSeen = allSeen && seen[p];
  check(accepted == PORTS && got == PORTS && allSeen,
        "all 8 L0 requesters answered merged same-line miss");
  downLatency = 4;
  check(dut->io_stats_reqs == PORTS && dut->io_stats_misses == 1 &&
        dut->io_stats_merges == PORTS - 1 && dut->io_stats_fills == 1 &&
        dut->STAT_DOWN_REQS == 1,
        "exact L0 shared req/miss/merge/fill/downstream counters");

  // Phase 2: all 8 hit the resident line; hold port 5 response for many
  // cycles to prove valid/backpressure retention.
  uint32_t hitsBefore = dut->io_stats_hits;
  Drive h;
  for (int p = 0; p < PORTS; p++) {
    h.reqValid[p] = true; h.reqAddr[p] = line + p * 4; h.reqTag[p] = 0x20 + p;
  }
  h.respReady[5] = false;
  int hitGot = 0;
  for (int i = 0; i < 300 && hitGot < 7; i++) {
    step(h);
    for (int p = 0; p < PORTS; p++) {
      if (reqFire[p]) h.reqValid[p] = false;
      if (respFire[p] && p != 5) {
        hitGot++;
        if (respTag[p] != 0x20 + p || respSrc[p] != p ||
            !validData(respData[p], line, versionOf(line)))
          check(false, "8-port L0 hit response exact");
      }
    }
  }
  for (int i = 0; i < 60 && !RESP_VALID(5); i++) step(h);
  bool heldValid = RESP_VALID(5);
  for (int i = 0; i < 8; i++) {
    step(h);
    heldValid = heldValid && RESP_VALID(5);
  }
  h.respReady[5] = true;
  for (int i = 0; i < 100 && hitGot < PORTS; i++) {
    step(h);
    for (int p = 0; p < PORTS; p++) {
      if (respFire[p]) {
        hitGot++;
        if (respTag[p] != 0x20 + p || respSrc[p] != p ||
            !validData(respData[p], line, versionOf(line)))
          check(false, "8-port L0 hit response exact");
      }
      if (reqFire[p]) h.reqValid[p] = false;
    }
  }
  check(hitGot == PORTS && heldValid &&
        dut->io_stats_hits == hitsBefore + PORTS,
        "8-port L0 hits with held response valid/backpressure");

  // Phase 3: full 8-entry FIFO on port 5 backpressures the 9th request.
  Drive f;
  f.respReady[5] = false;
  int p5Accepted = 0;
  for (int t = 0; t < 8; t++) {
    for (int i = 0; i < 80; i++) {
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
    if (!reqFire[5] && !REQ_READY(5)) blocked = true;
  }
  check(p5Accepted == 8 && blocked && dut->io_stats_respStallCycles > 0,
        "9th L0 request on full response FIFO backpressures loudly");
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
        "L0 FIFO backpressure preserves exact per-port tag order");

  // Phase 4: host line invalidation + in-flight fill poisoning.
  uint64_t invLine = 0x23440;
  Drive inv;
  uint32_t fillsBefore = dut->io_stats_fills;
  dut->io_invalidateAddrValid = 1;
  dut->io_invalidateAddr = invLine;
  dut->io_invalidateAddrKind = 1;
  bumpVersion(invLine);
  step(inv);
  dut->io_invalidateAddrValid = 0;
  uint64_t downBefore = dut->STAT_DOWN_REQS;
  inv.reqValid[2] = true; inv.reqAddr[2] = invLine; inv.reqTag[2] = 0x31;
  for (int i = 0; i < 80 && !reqFire[2]; i++) step(inv);
  inv.reqValid[2] = false;
  bool gotInv = false;
  for (int i = 0; i < 300 && !gotInv; i++) {
    if (respFire[2])
      gotInv = respTag[2] == 0x31 && respSrc[2] == 2 &&
               validData(respData[2], invLine, versionOf(invLine));
    step(inv);
  }
  check(gotInv && dut->STAT_DOWN_REQS == downBefore + 1 &&
        dut->io_stats_misses >= 1,
        "L0 host line invalidation forces exact refill");

  uint64_t poison = 0x33440;
  downLatency = 20;
  Drive pz;
  pz.reqValid[7] = true; pz.reqAddr[7] = poison; pz.reqTag[7] = 0x41;
  for (int i = 0; i < 80 && !reqFire[7]; i++) step(pz);
  pz.reqValid[7] = false;
  // Wait until downstream request is issued, then invalidate while in flight.
  for (int i = 0; i < 80 && downQ.empty(); i++) step(pz);
  uint32_t oldVer = versionOf(poison);
  dut->io_invalidateAddrValid = 1;
  dut->io_invalidateAddr = poison;
  dut->io_invalidateAddrKind = 2;
  bumpVersion(poison);
  step(pz);
  dut->io_invalidateAddrValid = 0;
  bool gotStale = false;
  for (int i = 0; i < 300 && !gotStale; i++) {
    if (respFire[7] && respTag[7] == 0x41)
      gotStale = respSrc[7] == 7 && validData(respData[7], poison, oldVer);
    step(pz);
  }
  downLatency = 4;
  uint32_t fillsAfterPoison = dut->io_stats_fills;
  uint64_t downBeforeRefill = dut->STAT_DOWN_REQS;
  pz.reqValid[7] = true; pz.reqAddr[7] = poison; pz.reqTag[7] = 0x42;
  for (int i = 0; i < 80 && !reqFire[7]; i++) step(pz);
  pz.reqValid[7] = false;
  bool gotFresh = false;
  for (int i = 0; i < 300 && !gotFresh; i++) {
    if (respFire[7] && respTag[7] == 0x42)
      gotFresh = respSrc[7] == 7 &&
                 validData(respData[7], poison, versionOf(poison));
    step(pz);
  }
  check(gotStale && gotFresh && dut->io_stats_fillPoisoned >= 1 &&
        dut->STAT_DOWN_REQS == downBeforeRefill + 1 &&
        dut->io_stats_fills >= fillsAfterPoison + 1,
        "L0 in-flight fill poisoning delivers stale completion but never installs it");

  // Phase 5: global invalidation drops resident lines.
  uint32_t invBefore = dut->io_stats_invalidations;
  Drive g;
  dut->io_invalidate = 1;
  bumpVersion(line);
  step(g);
  dut->io_invalidate = 0;
  uint64_t downBeforeG = dut->STAT_DOWN_REQS;
  g.reqValid[0] = true; g.reqAddr[0] = line; g.reqTag[0] = 0x51;
  for (int i = 0; i < 80 && !reqFire[0]; i++) step(g);
  g.reqValid[0] = false;
  bool gotG = false;
  for (int i = 0; i < 300 && !gotG; i++) {
    if (respFire[0] && respTag[0] == 0x51)
      gotG = validData(respData[0], line, versionOf(line));
    step(g);
  }
  check(dut->io_stats_invalidations == invBefore + 1 && gotG &&
        dut->STAT_DOWN_REQS == downBeforeG + 1,
        "L0 global invalidation drops resident lines and refills");

  // Phase 6: seeded 8-port random traffic with backpressure and periodic
  // line invalidations; every accepted request completes once with exact tag,
  // source, and current-or-stale line payload; counters sum exactly.
  uint32_t rng = 0x5EED1234u;
  auto xorshift = [&]() {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
  };
  struct Pending { uint8_t tag; uint64_t line; uint32_t version; };
  std::deque<Pending> pend[PORTS];
  uint64_t acceptedTotal = 0, consumedTotal = 0;
  Drive r;
  for (int round = 0; round < 2500; round++) {
    int p = xorshift() % PORTS;
    if (!r.reqValid[p] && pend[p].size() < 8) {
      uint64_t addr = 0x50000 + ((xorshift() % 8) * 64) + p * 4;
      uint8_t tag = static_cast<uint8_t>(xorshift() & 0xFF);
      bool dup = false;
      for (auto &e : pend[p]) if (e.tag == tag) dup = true;
      if (!dup) {
        r.reqValid[p] = true; r.reqAddr[p] = addr; r.reqTag[p] = tag;
      }
    }
    for (int q = 0; q < PORTS; q++) r.respReady[q] = (xorshift() & 3u) != 0;
    if ((round % 97) == 0) {
      uint64_t ln = 0x50000 + ((xorshift() % 8) * 64);
      bumpVersion(ln);
      dut->io_invalidateAddrValid = 1;
      dut->io_invalidateAddr = ln;
      dut->io_invalidateAddrKind = (xorshift() & 1u) ? 1 : 2;
    } else {
      dut->io_invalidateAddrValid = 0;
    }
    step(r);
    for (int q = 0; q < PORTS; q++) {
      if (reqFire[q]) {
        r.reqValid[q] = false;
        uint64_t ln = reqAddr[q] & ~63ull;
        pend[q].push_back({reqTag[q], ln, versionOf(ln)});
        acceptedTotal++;
      }
      if (respFire[q]) {
        bool found = false;
        for (size_t i = 0; i < pend[q].size(); i++) {
          if (pend[q][i].tag == respTag[q]) {
            uint32_t cur = versionOf(pend[q][i].line);
            bool okData = validDataRange(respData[q], pend[q][i].line,
                                         pend[q][i].version, cur);
            if (!okData || respSrc[q] != q)
              check(false, "8-port L0 random response data/tag/src exact");
            pend[q].erase(pend[q].begin() + i);
            found = true;
            break;
          }
        }
        if (!found) check(false, "8-port L0 random response has pending tag");
        consumedTotal++;
      }
    }
  }
  dut->io_invalidateAddrValid = 0;
  for (int p = 0; p < PORTS; p++) r.respReady[p] = true;
  for (int i = 0; i < 20000; i++) {
    bool any = !downQ.empty();
    for (int p = 0; p < PORTS; p++)
      any = any || r.reqValid[p] || !pend[p].empty();
    if (!any && !RESP_VALID(0) && !RESP_VALID(1) && !RESP_VALID(2) &&
        !RESP_VALID(3) && !RESP_VALID(4) && !RESP_VALID(5) &&
        !RESP_VALID(6) && !RESP_VALID(7))
      break;
    step(r);
    for (int q = 0; q < PORTS; q++) {
      if (reqFire[q]) {
        r.reqValid[q] = false;
        uint64_t ln = reqAddr[q] & ~63ull;
        pend[q].push_back({reqTag[q], ln, versionOf(ln)});
        acceptedTotal++;
      }
      if (respFire[q]) {
        bool found = false;
        for (size_t i = 0; i < pend[q].size(); i++) {
          if (pend[q][i].tag == respTag[q]) {
            uint32_t cur = versionOf(pend[q][i].line);
            bool okData = validDataRange(respData[q], pend[q][i].line,
                                         pend[q][i].version, cur);
            if (!okData || respSrc[q] != q)
              check(false, "8-port L0 random drain exact");
            pend[q].erase(pend[q].begin() + i);
            found = true;
            break;
          }
        }
        if (!found) check(false, "8-port L0 random drain tag");
        consumedTotal++;
      }
    }
  }
  bool drained = downQ.empty();
  for (int p = 0; p < PORTS; p++) drained = drained && pend[p].empty();
  check(acceptedTotal > 300 && acceptedTotal == consumedTotal && drained,
        "8-port L0 randomized traffic delivered every tagged request once");
  uint32_t reqs = dut->io_stats_reqs, hits = dut->io_stats_hits,
           misses = dut->io_stats_misses, merges = dut->io_stats_merges;
  check(reqs == hits + misses + merges,
        "8-port L0 aggregate req = hit + miss + merge count");
  uint32_t pr = 0, ph = 0, pm = 0, pg = 0;
#define ACC_PORT_STATS(p) pr += dut->io_portStats_##p##_reqs; ph += dut->io_portStats_##p##_hits; pm += dut->io_portStats_##p##_misses; pg += dut->io_portStats_##p##_merges;
  ACC_PORT_STATS(0) ACC_PORT_STATS(1) ACC_PORT_STATS(2) ACC_PORT_STATS(3)
  ACC_PORT_STATS(4) ACC_PORT_STATS(5) ACC_PORT_STATS(6) ACC_PORT_STATS(7)
  check(pr == reqs && ph == hits && pm == misses && pg == merges,
        "8-port L0 per-port counters sum to shared counters");
  std::printf("shared-l0-8-tb summary: %s cycles=%llu reqs=%u hits=%u misses=%u merge=%u fill=%u down=%u inv=%u line_inv=%u host_inv=%u write_inv=%u inv_lines=%u fill_poison=%u resp_stall=%u\n",
              DUT_NAME, (unsigned long long)cycles, reqs, hits, misses, merges,
              dut->io_stats_fills, dut->STAT_DOWN_REQS,
              dut->io_stats_invalidations, dut->io_stats_lineInvalidations,
              dut->io_stats_hostInvalidations,
              dut->io_stats_writeInvalidations,
              dut->io_stats_invalidatedLines, dut->io_stats_fillPoisoned,
              dut->io_stats_respStallCycles);
  delete dut;
  if (failures) { std::printf("FAIL %d check(s)\n", failures); return 1; }
  std::printf("PASS all 8-port shared L0 checks (%d checks)\n", checks);
  return 0;
}
