// Standalone Verilator bench for the opt-in G6.6q.4a shared read-only L0
// instruction-line cache (four tagged requester ports over a tagged downstream
// L1I-style line-lookup port).
//
// Directed phases cover cold miss + cross-port hit, cross-port same-line MSHR
// merges, hit-under-miss, MSHR-full stalls, response FIFO/outstanding
// backpressure, downstream request backpressure, exact 2-way LRU
// eviction, address/tag distinctness, host/device line invalidation,
// in-flight fill poisoning, global invalidation and perfClear.  A seeded
// randomized multi-port phase (6,000 rounds, random downstream latency and
// request/response backpressure, periodic line invalidations) verifies echoed
// tags/src, raw line integrity, no drops, aggregate/per-port counter sums and
// bounded downstream reads.

#include "VSharedL0InstructionCache.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <unordered_map>
#include <vector>

static VSharedL0InstructionCache *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static int checks = 0;
static uint64_t downReqsObserved = 0;

static constexpr int PORTS = 4;
static constexpr int WORDS = 16;
static constexpr int SETS = 16;   // 2 KiB / 64 B / 2-way
static constexpr int IDX_BITS = 4;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  checks++;
  if (!ok) failures++;
}

// ------------------------------------------------------------ memory model
static std::unordered_map<uint64_t, std::array<uint32_t, WORDS>> overrides;

static std::array<uint32_t, WORDS> lineData(uint64_t addr) {
  const uint64_t line = addr & ~63ull;
  auto it = overrides.find(line);
  if (it != overrides.end()) return it->second;
  std::array<uint32_t, WORDS> out{};
  uint32_t seed = (uint32_t)(line ^ (line >> 32)) * 0x9E3779B1u;
  seed ^= seed >> 13;
  for (int i = 0; i < WORDS; i++)
    out[i] = seed + (uint32_t)i * 0x01020304u;
  return out;
}

static std::array<uint32_t, WORDS> pattern(uint64_t addr, uint32_t tag) {
  (void)addr;
  std::array<uint32_t, WORDS> out{};
  for (int i = 0; i < WORDS; i++) out[i] = tag + (uint32_t)i * 0x11111111u;
  return out;
}

static uint64_t lineAddr(uint32_t tag, uint32_t set) {
  // 64 B offset, 4 set bits (16 sets), tag above bit 10.
  return ((uint64_t)tag << (6 + IDX_BITS)) |
         (((uint64_t)set & (SETS - 1)) << 6);
}

// --------------------------------------------------------------- driver state
struct Req {
  uint64_t addr;
  uint8_t tag;
};
struct Resp {
  std::array<uint32_t, WORDS> data;
  uint8_t tag;
  uint8_t src;
};

static std::deque<Req> sendQ[PORTS];
static std::deque<Resp> respLog[PORTS];
static bool respReady[PORTS] = {true, true, true, true};
static std::vector<std::pair<uint8_t, uint64_t>> outstanding[PORTS];
static uint64_t acceptedCount[PORTS] = {0};
static uint64_t consumedCount[PORTS] = {0};
static bool autoVerify = false;
static bool downReady = true;
static int downLatency = 6;

struct DownEntry {
  std::array<uint32_t, WORDS> data;
  uint8_t tag;
  uint64_t readyCycle;
};
static std::deque<DownEntry> downQ;

static bool setReqPin(int p, bool valid, uint64_t addr, uint8_t tag) {
  if (p == 0) {
    dut->io_req_0_valid = valid;
    dut->io_req_0_bits_addr = addr;
    dut->io_req_0_bits_tag = tag;
  } else if (p == 1) {
    dut->io_req_1_valid = valid;
    dut->io_req_1_bits_addr = addr;
    dut->io_req_1_bits_tag = tag;
  } else if (p == 2) {
    dut->io_req_2_valid = valid;
    dut->io_req_2_bits_addr = addr;
    dut->io_req_2_bits_tag = tag;
  } else {
    dut->io_req_3_valid = valid;
    dut->io_req_3_bits_addr = addr;
    dut->io_req_3_bits_tag = tag;
  }
  return valid;
}
static bool getReqReady(int p) {
  if (p == 0) return dut->io_req_0_ready;
  if (p == 1) return dut->io_req_1_ready;
  if (p == 2) return dut->io_req_2_ready;
  return dut->io_req_3_ready;
}
static void setRespReadyPin(int p, bool r) {
  if (p == 0) dut->io_resp_0_ready = r;
  else if (p == 1) dut->io_resp_1_ready = r;
  else if (p == 2) dut->io_resp_2_ready = r;
  else dut->io_resp_3_ready = r;
}
static bool getRespValid(int p) {
  if (p == 0) return dut->io_resp_0_valid;
  if (p == 1) return dut->io_resp_1_valid;
  if (p == 2) return dut->io_resp_2_valid;
  return dut->io_resp_3_valid;
}
static Resp getResp(int p) {
  Resp r{};
  for (int i = 0; i < WORDS; i++) {
    if (p == 0) r.data[i] = dut->io_resp_0_bits_line[i];
    else if (p == 1) r.data[i] = dut->io_resp_1_bits_line[i];
    else if (p == 2) r.data[i] = dut->io_resp_2_bits_line[i];
    else r.data[i] = dut->io_resp_3_bits_line[i];
  }
  if (p == 0) {
    r.tag = dut->io_resp_0_bits_tag;
    r.src = dut->io_resp_0_bits_src;
  } else if (p == 1) {
    r.tag = dut->io_resp_1_bits_tag;
    r.src = dut->io_resp_1_bits_src;
  } else if (p == 2) {
    r.tag = dut->io_resp_2_bits_tag;
    r.src = dut->io_resp_2_bits_src;
  } else {
    r.tag = dut->io_resp_3_bits_tag;
    r.src = dut->io_resp_3_bits_src;
  }
  return r;
}

struct StepResult {
  bool reqFire[PORTS] = {};
  bool respFire[PORTS] = {};
  bool downFire = false;
  bool downRespFire = false;
};

static StepResult step() {
  StepResult h;
  for (int p = 0; p < PORTS; p++) {
    if (!sendQ[p].empty())
      setReqPin(p, true, sendQ[p].front().addr, sendQ[p].front().tag);
    else
      setReqPin(p, false, 0, 0);
    setRespReadyPin(p, respReady[p]);
  }
  dut->io_downReq_ready = downReady ? 1 : 0;
  const bool l1RespValid =
      !downQ.empty() && downQ.front().readyCycle <= cycles;
  dut->io_downResp_valid = l1RespValid ? 1 : 0;
  if (l1RespValid) {
    for (int i = 0; i < WORDS; i++)
      dut->io_downResp_bits_line[i] = downQ.front().data[i];
    dut->io_downResp_bits_tag = downQ.front().tag;
    dut->io_downResp_bits_src = 0;
  } else {
    for (int i = 0; i < WORDS; i++) dut->io_downResp_bits_line[i] = 0;
    dut->io_downResp_bits_tag = 0;
    dut->io_downResp_bits_src = 0;
  }

  dut->clock = 0;
  dut->eval();
  for (int p = 0; p < PORTS; p++) {
    h.reqFire[p] = !sendQ[p].empty() && getReqReady(p);
    h.respFire[p] = getRespValid(p) && respReady[p];
  }
  h.downFire = dut->io_downReq_valid && dut->io_downReq_ready;
  h.downRespFire = dut->io_downResp_valid && dut->io_downResp_ready;
  const uint64_t l1Addr = dut->io_downReq_bits_addr;
  const uint8_t l1Tag = dut->io_downReq_bits_tag;
  Resp sampled[PORTS];
  for (int p = 0; p < PORTS; p++)
    if (h.respFire[p]) sampled[p] = getResp(p);

  dut->clock = 1;
  dut->eval();
  cycles++;

  for (int p = 0; p < PORTS; p++) {
    if (h.reqFire[p]) {
      const Req r = sendQ[p].front();
      sendQ[p].pop_front();
      acceptedCount[p]++;
      outstanding[p].push_back({r.tag, r.addr});
    }
    if (h.respFire[p]) {
      const Resp r = sampled[p];
      respLog[p].push_back(r);
      consumedCount[p]++;
      bool found = false;
      uint64_t addr = 0;
      for (auto it = outstanding[p].begin(); it != outstanding[p].end(); ++it) {
        if (it->first == r.tag) {
          found = true;
          addr = it->second;
          outstanding[p].erase(it);
          break;
        }
      }
      if (autoVerify) {
        bool ok = found && r.src == (uint8_t)p;
        if (ok) {
          auto want = lineData(addr);
          ok = std::equal(want.begin(), want.end(), r.data.begin());
        }
        if (!ok) {
          std::printf("FAIL auto-verify port %d tag 0x%02x src=%u found=%d\n",
                      p, r.tag, r.src, found ? 1 : 0);
          failures++;
        }
      }
    }
  }
  if (h.downFire) {
    downReqsObserved++;
    downQ.push_back({lineData(l1Addr), l1Tag, cycles + (uint64_t)downLatency});
  }
  if (h.downRespFire) downQ.pop_front();
  return h;
}

static void enqueue(int p, uint64_t addr, uint8_t tag) {
  sendQ[p].push_back({addr, tag});
}

static uint64_t totalOutstanding() {
  uint64_t n = downQ.size();
  for (int p = 0; p < PORTS; p++) n += outstanding[p].size() + sendQ[p].size();
  return n;
}

static bool stepUntilIdle(uint64_t limit = 30000) {
  for (uint64_t n = 0; n < limit; n++) {
    if (totalOutstanding() == 0 && downQ.empty()) {
      step();
      step();
      return true;
    }
    step();
  }
  return false;
}

static bool waitUntil(std::function<bool()> pred, uint64_t limit = 5000) {
  for (uint64_t n = 0; n < limit; n++) {
    if (pred()) return true;
    step();
  }
  return pred();
}

static void resetDut() {
  dut->reset = 1;
  dut->clock = 0;
  dut->io_downReq_ready = 1;
  dut->io_downResp_valid = 0;
  dut->io_invalidate = 0;
  dut->io_invalidateLocal = 0;
  dut->io_invalidateAddr = 0;
  dut->io_invalidateAddrValid = 0;
  dut->io_invalidateAddrKind = 0;
  dut->io_perfClear = 0;
  for (int p = 0; p < PORTS; p++) {
    setReqPin(p, false, 0, 0);
    setRespReadyPin(p, true);
  }
  for (int i = 0; i < 5; i++) {
    dut->clock = 0;
    dut->eval();
    dut->clock = 1;
    dut->eval();
    cycles++;
  }
  dut->reset = 0;
  step();
}

static void resetPhase() {
  for (int p = 0; p < PORTS; p++) {
    sendQ[p].clear();
    respLog[p].clear();
    outstanding[p].clear();
    acceptedCount[p] = 0;
    consumedCount[p] = 0;
    respReady[p] = true;
  }
  downQ.clear();
  downReady = true;
  downLatency = 6;
  resetDut();
}

static Resp popResp(int p) {
  if (respLog[p].empty()) {
    std::printf("FAIL no response on port %d\n", p);
    failures++;
    return {};
  }
  Resp r = respLog[p].front();
  respLog[p].pop_front();
  return r;
}

static bool checkResp(const char *label, int p, uint8_t tag, uint64_t addr,
                      const std::array<uint32_t, WORDS> *wantOverride = nullptr) {
  Resp r = popResp(p);
  auto want = wantOverride ? *wantOverride : lineData(addr);
  bool ok = r.tag == tag && r.src == (uint8_t)p &&
    std::equal(want.begin(), want.end(), r.data.begin());
  if (!ok) {
    std::printf("  port=%d tag=0x%02x/%02x src=%u/%d word0=0x%08x/0x%08x\n",
                p, r.tag, tag, r.src, p, r.data[0], want[0]);
  }
  check(ok, label);
  return ok;
}

static bool checkRespTag(const char *label, int p, uint8_t tag, uint64_t addr,
                         const std::array<uint32_t, WORDS> *wantOverride = nullptr) {
  for (auto it = respLog[p].begin(); it != respLog[p].end(); ++it) {
    if (it->tag != tag) continue;
    Resp r = *it;
    respLog[p].erase(it);
    auto want = wantOverride ? *wantOverride : lineData(addr);
    bool ok = r.src == (uint8_t)p &&
      std::equal(want.begin(), want.end(), r.data.begin());
    check(ok, label);
    return ok;
  }
  check(false, label);
  return false;
}

static uint32_t rngState = 0x13579BDFu;
static uint32_t xorshift() {
  uint32_t x = rngState;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rngState = x;
  return x;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VSharedL0InstructionCache;
  resetDut();

  // ------------------------------------------------ 1. tagged miss and hit
  resetPhase();
  const uint64_t A = lineAddr(0, 1);
  uint64_t before = downReqsObserved;
  enqueue(0, A, 0x11);
  check(stepUntilIdle(), "warm lookup completes");
  check(downReqsObserved == before + 1,
        "cold L0I lookup issues one downstream read");
  check(dut->io_stats_downReqs == 1 && dut->io_stats_downBytes == 64,
        "downstream request/byte counters exact");
  checkResp("cold lookup returns deterministic tagged line", 0, 0x11, A);
  before = downReqsObserved;
  enqueue(1, A, 0x5A);
  check(stepUntilIdle(), "cross-port L0I hit completes");
  check(downReqsObserved == before,
        "cross-port L0I hit reuses line without downstream read");
  checkResp("cross-port hit echoes tag and source port", 1, 0x5A, A);
  check(dut->io_portStats_0_reqs >= 1 && dut->io_portStats_0_misses >= 1 &&
        dut->io_portStats_1_hits >= 1,
        "per-port L0I stats attribute ports");

  // -------------------------------------------- 2. same-line cross-port merge
  resetPhase();
  const uint64_t B = lineAddr(0, 2);
  before = downReqsObserved;
  const uint32_t mergesBefore = dut->io_stats_merges;
  downLatency = 10;
  enqueue(0, B, 0x21);
  enqueue(1, B, 0x22);
  enqueue(2, B, 0x23);
  check(stepUntilIdle(), "merged lookups complete");
  check(downReqsObserved == before + 1,
        "same-line L0I merges issue exactly one downstream read");
  check(dut->io_stats_merges >= mergesBefore + 2,
        "same-line merges counted for all merged ports");
  checkResp("merge response port 0", 0, 0x21, B);
  checkResp("merge response port 1", 1, 0x22, B);
  checkResp("merge response port 2", 2, 0x23, B);

  // -------------------------------------------- 3. hit-under-miss sharing
  resetPhase();
  const uint64_t H = lineAddr(0, 3);
  const uint64_t M = lineAddr(0, 4);
  enqueue(0, H, 0x30);
  check(stepUntilIdle(), "hit-under-miss warmup completes");
  checkResp("hit-under-miss warmup response", 0, 0x30, H);
  const uint32_t humBefore = dut->io_stats_hitUnderMiss;
  downLatency = 16;
  enqueue(0, M, 0x31);
  check(waitUntil([&] { return outstanding[0].size() == 1; }),
        "hit-under-miss miss accepted");
  step();
  step();
  enqueue(1, H, 0x32);
  bool hitBeforeMiss = false;
  for (int i = 0; i < 30; i++) {
    step();
    if (!respLog[1].empty()) {
      hitBeforeMiss = !outstanding[0].empty();
      break;
    }
  }
  check(hitBeforeMiss,
        "warm L0I hit completes while another line's downstream fill is in flight");
  check(dut->io_stats_hitUnderMiss >= humBefore + 1,
        "hit-under-miss counter moves for shared L0");
  check(stepUntilIdle(), "hit-under-miss drain");
  checkResp("miss response after hit-under-miss", 0, 0x31, M);
  checkResp("hit-under-miss response", 1, 0x32, H);

  // ------------------------------------------------ 4. MSHR full backpressure
  resetPhase();
  downLatency = 20;
  const uint64_t M0 = lineAddr(0, 5), M1 = lineAddr(0, 6);
  const uint64_t M2 = lineAddr(0, 7);
  const uint32_t fullBefore = dut->io_stats_mshrFullCycles;
  enqueue(0, M0, 0x40);
  enqueue(1, M1, 0x41);
  check(waitUntil([&] {
          return acceptedCount[0] >= 1 && acceptedCount[1] >= 1;
        }), "two distinct misses accepted into two MSHRs");
  enqueue(2, M2, 0x42);
  step();
  step();
  check(sendQ[2].size() == 1 && outstanding[2].empty(),
        "third distinct miss stalls while both MSHRs are busy");
  check(dut->io_stats_mshrFullCycles > fullBefore,
        "MSHR-full stall cycles counted");
  check(stepUntilIdle(), "MSHR-full drain");
  checkRespTag("stalled miss completes after MSHR free", 2, 0x42, M2);
  checkResp("MSHR0 response", 0, 0x40, M0);
  checkResp("MSHR1 response", 1, 0x41, M1);

  // ------------------------------------------ 5. response FIFO backpressure
  resetPhase();
  const uint64_t W = lineAddr(0, 10);
  enqueue(3, W, 0x50);
  check(stepUntilIdle(), "backpressure warmup");
  checkResp("backpressure warmup response", 3, 0x50, W);
  downLatency = 4;
  const uint64_t accepted0Before = acceptedCount[0];
  const uint32_t respStallBefore = dut->io_stats_respStallCycles;
  respReady[0] = false;
  for (int i = 0; i < 10; i++) enqueue(0, W, (uint8_t)(0x60 + i));
  for (int i = 0; i < 40; i++) step();
  check(acceptedCount[0] == accepted0Before + 8,
        "response FIFO backpressure accepts exactly the 8-entry bound");
  check(sendQ[0].size() == 2, "excess L0I hits remain queued, not dropped");
  check(dut->io_stats_respStallCycles > respStallBefore,
        "L0I response/outstanding stall cycles counted");
  respReady[0] = true;
  check(stepUntilIdle(), "response backpressure drain");
  bool orderOk = true;
  for (int i = 0; i < 10; i++) {
    Resp r = popResp(0);
    if (r.tag != (uint8_t)(0x60 + i) || r.src != 0) orderOk = false;
  }
  check(orderOk && respLog[0].empty(), "stalled responses drain in FIFO order");

  // ------------------------------- 6. downstream request backpressure
  resetPhase();
  const uint64_t D = lineAddr(0, 11);
  downReady = false;
  const uint32_t l1StallBefore = dut->io_stats_downStallCycles;
  enqueue(0, D, 0x58);
  for (int i = 0; i < 6; i++) step();
  check(dut->io_downReq_valid && !dut->io_downReq_ready,
        "L0I presents a downstream request while downstream is not ready");
  check(dut->io_stats_downStallCycles > l1StallBefore,
        "downstream backpressure stall cycles counted");
  check(outstanding[0].size() == 1,
        "accepted L0I miss is retained while downstream stalls");
  downReady = true;
  check(stepUntilIdle(), "downstream backpressure drain");
  checkResp("downstream backpressure response exact", 0, 0x58, D);

  // ------------------------------------------------ 7. exact LRU eviction
  resetPhase();
  const uint64_t T0 = lineAddr(0, 12), T1 = lineAddr(1, 12),
                 T2 = lineAddr(2, 12);
  auto lookupSync = [&](int p, uint64_t addr, uint8_t tag,
                        const char *label) {
    enqueue(p, addr, tag);
    bool done = stepUntilIdle();
    if (!done) check(false, label);
  };
  lookupSync(0, T0, 0x70, "T0 miss");
  checkResp("T0 data", 0, 0x70, T0);
  lookupSync(0, T1, 0x71, "T1 miss");
  checkResp("T1 data", 0, 0x71, T1);
  uint64_t beforeHit = downReqsObserved;
  lookupSync(0, T0, 0x72, "T0 touch");
  check(downReqsObserved == beforeHit, "T0 re-lookup hits L0");
  checkResp("T0 hit data", 0, 0x72, T0);
  uint32_t evBefore = dut->io_stats_evictions;
  lookupSync(0, T2, 0x73, "T2 evicting miss");
  checkResp("T2 data", 0, 0x73, T2);
  check(dut->io_stats_evictions > evBefore,
        "full 2-way L0I set evicts LRU line");
  beforeHit = downReqsObserved;
  lookupSync(0, T0, 0x74, "T0 survives eviction");
  check(downReqsObserved == beforeHit, "MRU L0I line survives LRU eviction");
  checkResp("T0 survivor data", 0, 0x74, T0);
  beforeHit = downReqsObserved;
  lookupSync(0, T1, 0x75, "T1 was evicted");
  check(downReqsObserved == beforeHit + 1,
        "evicted LRU line misses L0I and refills from downstream");
  checkResp("refilled T1 data", 0, 0x75, T1);

  // ------------------------------- 8. address/tag/mip/format distinctness
  resetPhase();
  const uint64_t LowTag = lineAddr(0, 13);
  const uint64_t HighTag = (1ull << 39) | (13ull << 6);
  const uint64_t Mip1 = LowTag + 0x400;
  const uint64_t Mip2 = LowTag + 0x800;
  uint64_t baseL1 = downReqsObserved;
  lookupSync(1, LowTag, 0x80, "low tag miss");
  checkResp("low tag data", 1, 0x80, LowTag);
  lookupSync(1, HighTag, 0x81, "high address tag miss");
  checkResp("high address tag data", 1, 0x81, HighTag);
  check(downReqsObserved == baseL1 + 2,
        "high address tag does not alias low address tag");
  lookupSync(1, Mip1, 0x82, "mip1 address miss");
  checkResp("mip1 address data", 1, 0x82, Mip1);
  lookupSync(1, Mip2, 0x83, "mip2 address miss");
  checkResp("mip2 address data", 1, 0x83, Mip2);
  baseL1 = downReqsObserved;
  lookupSync(1, Mip1, 0x84, "format B same address");
  check(downReqsObserved == baseL1,
        "format-tagged request reuses same raw L0I line");
  checkResp("format B raw line", 1, 0x84, Mip1);

  // -------------------------- 9. host/device line invalidation coherence
  resetPhase();
  const uint64_t H1 = lineAddr(5, 14);
  lookupSync(0, H1, 0x90, "H1 warm");
  checkResp("H1 old data", 0, 0x90, H1);
  const auto H1Old = lineData(H1);
  overrides[H1] = pattern(H1, 0xA1B2C3D4u);
  lookupSync(0, H1, 0x91, "H1 stale hit before invalidation");
  checkResp("H1 cached data before invalidation", 0, 0x91, H1, &H1Old);
  const uint32_t hostInvBefore = dut->io_stats_hostInvalidations;
  const uint32_t lineInvBefore = dut->io_stats_lineInvalidations;
  dut->io_invalidateAddrValid = 1;
  dut->io_invalidateAddr = H1;
  dut->io_invalidateAddrKind = 1;
  step();
  dut->io_invalidateAddrValid = 0;
  check(dut->io_stats_hostInvalidations == hostInvBefore + 1 &&
        dut->io_stats_lineInvalidations == lineInvBefore + 1,
        "host line invalidation events counted");
  baseL1 = downReqsObserved;
  lookupSync(0, H1, 0x92, "H1 refill after host invalidation");
  check(downReqsObserved == baseL1 + 1,
        "host line invalidation forces L0I refill");
  checkResp("H1 new host data", 0, 0x92, H1);

  const uint64_t H2 = lineAddr(5, 15);
  lookupSync(0, H2, 0x93, "H2 warm");
  checkResp("H2 old data", 0, 0x93, H2);
  overrides[H2] = pattern(H2, 0x55667788u);
  const uint32_t writeInvBefore = dut->io_stats_writeInvalidations;
  dut->io_invalidateAddrValid = 1;
  dut->io_invalidateAddr = H2;
  dut->io_invalidateAddrKind = 2;
  step();
  dut->io_invalidateAddrValid = 0;
  check(dut->io_stats_writeInvalidations == writeInvBefore + 1,
        "device-write snoop invalidation event counted");
  baseL1 = downReqsObserved;
  lookupSync(0, H2, 0x94, "H2 refill after write invalidation");
  check(downReqsObserved == baseL1 + 1,
        "device-write invalidation forces L0I refill");
  checkResp("H2 new device data", 0, 0x94, H2);

  // In-flight fill poisoning: invalidate while the downstream fill is
  // pending.  The accepted response still completes with the old line, but
  // the poisoned fill is not installed and is counted.
  const uint64_t P = lineAddr(5, 0);
  resetPhase();
  downLatency = 14;
  enqueue(0, P, 0x95);
  check(waitUntil([&] { return downReqsObserved > 0 && !downQ.empty(); }, 200),
        "poison-target miss issued to downstream");
  const auto POld = lineData(P);
  overrides[P] = pattern(P, 0x0BADF00Du);
  dut->io_invalidateAddrValid = 1;
  dut->io_invalidateAddr = P;
  dut->io_invalidateAddrKind = 2;
  step();
  dut->io_invalidateAddrValid = 0;
  check(stepUntilIdle(), "poisoned in-flight fill drains");
  checkResp("poisoned fill delivers its accepted old response", 0, 0x95, P,
            &POld);
  check(dut->io_stats_fillPoisoned == 1,
        "poisoned fill counted");
  downLatency = 4;
  baseL1 = downReqsObserved;
  lookupSync(0, P, 0x96, "post-poison lookup");
  check(downReqsObserved == baseL1 + 1,
        "poisoned fill was not installed; next L0I lookup refills");
  checkResp("post-poison new data", 0, 0x96, P);

  // ------------------------------------------- 10. global/local invalidation
  resetPhase();
  const uint64_t G = lineAddr(5, 3);
  lookupSync(2, G, 0x9A, "global invalidation warm");
  checkResp("global invalidation warm data", 2, 0x9A, G);
  const uint32_t invBefore = dut->io_stats_invalidations;
  dut->io_invalidate = 1;
  step();
  dut->io_invalidate = 0;
  check(dut->io_stats_invalidations == invBefore + 1 &&
        dut->io_stats_invalidatedLines >= 1,
        "global invalidation counter/line-drop evidence moves");
  baseL1 = downReqsObserved;
  lookupSync(2, G, 0x9B, "global invalidation refill");
  check(downReqsObserved == baseL1 + 1,
        "global invalidation drops resident L0I line");
  checkResp("global invalidation refill data", 2, 0x9B, G);

  // Global invalidate with a downstream fill in flight must drain/discard the
  // accepted downstream response without leak, install or bridge stall.
  const uint64_t GI = lineAddr(5, 6);
  resetPhase();
  downLatency = 14;
  enqueue(0, GI, 0x97);
  check(waitUntil([&] { return !downQ.empty(); }, 200),
        "global-invalidate target miss issued downstream");
  const uint32_t gInvBefore = dut->io_stats_invalidations;
  const uint32_t gPoisonBefore = dut->io_stats_fillPoisoned;
  dut->io_invalidate = 1;
  step();
  dut->io_invalidate = 0;
  check(dut->io_stats_invalidations == gInvBefore + 1,
        "global invalidate with in-flight fill counted");
  for (int p = 0; p < PORTS; p++) {
    outstanding[p].clear();
    acceptedCount[p] = consumedCount[p];
  }
  check(stepUntilIdle(), "global-invalidate in-flight fill drains");
  check(dut->io_stats_fillPoisoned == gPoisonBefore + 1,
        "global-invalidate discarded in-flight fill counted poisoned");
  check(respLog[0].empty(),
        "global-invalidate dropped the accepted L0I response");
  downLatency = 4;
  baseL1 = downReqsObserved;
  lookupSync(0, GI, 0x98, "post-global-invalidate lookup");
  check(downReqsObserved == baseL1 + 1,
        "global-invalidate discarded fill was not installed");
  checkResp("post-global-invalidate new data", 0, 0x98, GI);

  // Local invalidate (L0I_SHARED_CTL) with a downstream fill in flight: L0
  // resident state drops, the accepted downstream response is still
  // consumed/discarded (no leak, no install) and counted as poisoned.
  const uint64_t L = lineAddr(5, 4);
  const uint32_t localBefore = dut->io_stats_invalidations;
  const uint32_t poisonBefore = dut->io_stats_fillPoisoned;
  downLatency = 14;
  enqueue(0, L, 0x9E);
  check(waitUntil([&] { return !downQ.empty(); }, 200),
        "local-invalidate target miss issued downstream");
  dut->io_invalidateLocal = 1;
  step();
  dut->io_invalidateLocal = 0;
  check(dut->io_stats_invalidations == localBefore + 1,
        "local invalidate increments L0I invalidation counter");
  // Local invalidation drops accepted L0I lookups/queues; the in-flight downstream
  // fill is still drained and discarded below.
  for (int p = 0; p < PORTS; p++) {
    outstanding[p].clear();
    acceptedCount[p] = consumedCount[p];
  }
  check(stepUntilIdle(), "local-invalidate in-flight fill drains");
  check(dut->io_stats_fillPoisoned == poisonBefore + 1,
        "local-invalidate discarded in-flight fill counted poisoned");
  check(respLog[0].empty(),
        "local-invalidate dropped the accepted L0I response");
  downLatency = 4;
  baseL1 = downReqsObserved;
  lookupSync(0, L, 0x9F, "post-local-invalidate lookup");
  check(downReqsObserved == baseL1 + 1,
        "local-invalidate discarded fill was not installed");
  checkResp("post-local-invalidate new data", 0, 0x9F, L);

  // perfClear zeros counters while leaving the cache/state untouched.
  lookupSync(0, G, 0x9C, "perfClear warm hit");
  checkResp("perfClear warm hit data", 0, 0x9C, G);
  dut->io_perfClear = 1;
  step();
  dut->io_perfClear = 0;
  check(dut->io_stats_reqs == 0 && dut->io_stats_hits == 0 &&
        dut->io_stats_misses == 0 && dut->io_stats_merges == 0 &&
        dut->io_stats_downReqs == 0 && dut->io_stats_downBytes == 0 &&
        dut->io_stats_fillPoisoned == 0 &&
        dut->io_stats_invalidations == 0,
        "perfClear zeros aggregate counters");
  baseL1 = downReqsObserved;
  lookupSync(0, G, 0x9D, "post-perfClear hit");
  check(downReqsObserved == baseL1,
        "perfClear leaves resident L0I lines intact");
  checkResp("post-perfClear hit data", 0, 0x9D, G);

  // ----------------------------- 10b. cross-port round-robin fairness/tags
  resetPhase();
  const uint64_t F = lineAddr(9, 2);
  lookupSync(0, F, 0xA0, "fairness warm line");
  checkResp("fairness warm response", 0, 0xA0, F);
  const uint64_t fBefore = downReqsObserved;
  const uint8_t fairTags[PORTS] = {0xB1, 0xB2, 0xB3, 0xB4};
  for (int p = 0; p < PORTS; p++) enqueue(p, F, fairTags[p]);
  std::vector<int> fairOrder;
  for (int cyc = 0; cyc < 8 && (int)fairOrder.size() < PORTS; cyc++) {
    StepResult h = step();
    for (int p = 0; p < PORTS; p++)
      if (h.reqFire[p]) fairOrder.push_back(p);
  }
  check((int)fairOrder.size() == PORTS,
        "fairness phase granted all four requester ports");
  bool fairOk = (int)fairOrder.size() == PORTS;
  for (int i = 0; i < (int)fairOrder.size() && fairOk; i++) {
    if (fairOrder[i] != ((fairOrder[0] + i) % PORTS)) fairOk = false;
  }
  check(fairOk, "eligible requester ports are served in round-robin order");
  check(stepUntilIdle(), "fairness responses drain");
  check(downReqsObserved == fBefore,
        "fairness phase served shared hits without downstream reads");
  for (int p = 0; p < PORTS; p++) {
    checkRespTag("fairness echoed tag/source per port", p, fairTags[p], F);
  }

  // ------------------------------------------ 11. seeded random multi-port
  resetPhase();
  downLatency = 3;
  autoVerify = true;
  respReady[0] = respReady[1] = respReady[2] = respReady[3] = true;
  for (int p = 0; p < PORTS; p++) {
    acceptedCount[p] = consumedCount[p] = 0;
    outstanding[p].clear();
    respLog[p].clear();
    sendQ[p].clear();
  }
  const uint64_t randBase = (1ull << 36) | (7ull << 10);
  uint32_t totalRandom = 0;
  uint8_t nextTag[PORTS] = {0, 0, 0, 0};
  auto nextFreeTag = [&](int p) {
    for (;;) {
      uint8_t t = nextTag[p]++;
      bool used = false;
      for (auto &o : outstanding[p]) if (o.first == t) used = true;
      for (auto &o : sendQ[p]) if (o.tag == t) used = true;
      if (!used) return t;
    }
  };
  const int rounds = 6000;
  for (int i = 0; i < rounds; i++) {
    int p = xorshift() % PORTS;
    uint32_t sel = xorshift() % 16;
    uint32_t set = sel % 4;
    uint32_t tag = (sel / 4) + (xorshift() % 3) * 4;
    uint64_t addr = randBase ^ lineAddr(tag, set);
    if (sendQ[p].size() + outstanding[p].size() < 12) {
      enqueue(p, addr, nextFreeTag(p));
      totalRandom++;
    }
    for (int q = 0; q < PORTS; q++)
      respReady[q] = (xorshift() & 3u) != 0u;
    downReady = (xorshift() & 3u) != 0u;
    if ((i % 97) == 0) {
      dut->io_invalidateAddrValid = 1;
      dut->io_invalidateAddr =
          randBase ^ lineAddr(xorshift() % 8, xorshift() % 4);
      dut->io_invalidateAddrKind = (xorshift() & 1u) ? 1 : 2;
      dut->io_invalidate = 0;
    } else if ((i % 431) == 0 && totalOutstanding() == 0) {
      dut->io_invalidate = 1;
      dut->io_invalidateAddrValid = 0;
    } else {
      dut->io_invalidateAddrValid = 0;
      dut->io_invalidate = 0;
    }
    step();
    dut->io_invalidateAddrValid = 0;
    dut->io_invalidate = 0;
  }
  for (int q = 0; q < PORTS; q++) respReady[q] = true;
  downReady = true;
  check(stepUntilIdle(60000), "random phase drains");
  autoVerify = false;
  check(totalRandom > 1200, "random phase issued a meaningful request volume");
  bool countsOk = true;
  for (int p = 0; p < PORTS; p++) {
    if (acceptedCount[p] != consumedCount[p]) countsOk = false;
    if (!outstanding[p].empty() || !sendQ[p].empty()) countsOk = false;
    for (const auto &r : respLog[p])
      if (r.src != (uint8_t)p) countsOk = false;
    respLog[p].clear();
  }
  check(countsOk, "random phase delivered every tagged request exactly once");
  const uint32_t reqs = dut->io_stats_reqs;
  const uint32_t hits = dut->io_stats_hits;
  const uint32_t misses = dut->io_stats_misses;
  const uint32_t merges = dut->io_stats_merges;
  check(reqs > 0 && hits > 0 && misses > 0 && merges > 0,
        "random phase exercised shared L0I hits, misses and merges");
  check(reqs == hits + misses + merges,
        "aggregate reqs = hits + misses + merges");
  const uint32_t preqs[PORTS] = {
    dut->io_portStats_0_reqs, dut->io_portStats_1_reqs,
    dut->io_portStats_2_reqs, dut->io_portStats_3_reqs};
  const uint32_t phits[PORTS] = {
    dut->io_portStats_0_hits, dut->io_portStats_1_hits,
    dut->io_portStats_2_hits, dut->io_portStats_3_hits};
  const uint32_t pmiss[PORTS] = {
    dut->io_portStats_0_misses, dut->io_portStats_1_misses,
    dut->io_portStats_2_misses, dut->io_portStats_3_misses};
  const uint32_t pmerge[PORTS] = {
    dut->io_portStats_0_merges, dut->io_portStats_1_merges,
    dut->io_portStats_2_merges, dut->io_portStats_3_merges};
  uint32_t sumReq = 0, sumHit = 0, sumMiss = 0, sumMerge = 0;
  for (int p = 0; p < PORTS; p++) {
    sumReq += preqs[p]; sumHit += phits[p]; sumMiss += pmiss[p];
    sumMerge += pmerge[p];
  }
  check(sumReq == reqs && sumHit == hits && sumMiss == misses &&
        sumMerge == merges, "per-port counters sum to shared L0I counters");
  check(dut->io_stats_downReqs <= misses,
        "L0I downstream reads bounded by new misses");

  std::printf("l0i-cache-tb summary: cycles=%llu reqs=%u hits=%u misses=%u "
              "merges=%u full=%u fills=%u evict=%u down_reqs=%u down_bytes=%u "
              "inv=%u line_inv=%u host_inv=%u write_inv=%u inv_lines=%u "
              "fill_poison=%u hum=%u arb_stall=%u resp_stall=%u "
              "down_stall=%u (down observed=%llu)\n",
              (unsigned long long)cycles, reqs, hits, misses, merges,
              dut->io_stats_mshrFullCycles, dut->io_stats_fills,
              dut->io_stats_evictions, dut->io_stats_downReqs,
              dut->io_stats_downBytes, dut->io_stats_invalidations,
              dut->io_stats_lineInvalidations,
              dut->io_stats_hostInvalidations,
              dut->io_stats_writeInvalidations,
              dut->io_stats_invalidatedLines, dut->io_stats_fillPoisoned,
              dut->io_stats_hitUnderMiss, dut->io_stats_arbStallCycles,
              dut->io_stats_respStallCycles, dut->io_stats_downStallCycles,
              (unsigned long long)downReqsObserved);

  delete dut;
  if (failures) {
    std::printf("FAIL %d check(s)\n", failures);
    return 1;
  }
  std::printf("PASS all L0I cache checks (%d checks)\n", checks);
  return 0;
}
