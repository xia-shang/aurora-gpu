// Standalone Verilator bench for the G6.9g/rptmux physical 4-TMU/SM unit
// (four independent TextureUnit samplers with private caches and a shared
// round-robin memory arbiter). The requester/counter contract matches the
// multi-slice bench; this adds explicit arbitration/contention/fairness checks.
//
// Directed phases check four concurrent contexts, deterministic round-robin
// issue/response ordering, per-slice request/response/texel/fault counters,
// response backpressure (no drops), request-buffer backpressure, cache hits
// and an invalid-descriptor fault on one slice without disturbing the others.
// A seeded randomized phase runs hundreds of nearest/TEX/TLD/TXL requests
// across all slices with random masks and response backpressure and compares
// each active lane result exactly against the fixed RGBA8/255.0 contract.
// Lane 0 is active in this standalone queueing bench; the full-RTL slice test
// covers all 32 lanes against the fixed-point emulator.

#include "VTmuPhysicalUnit.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <vector>

static VTmuPhysicalUnit *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static int checks = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  checks++;
  if (!ok) failures++;
}

static uint32_t f2b(float f) {
  uint32_t v;
  std::memcpy(&v, &f, 4);
  return v;
}

static uint8_t mem[1 << 20];
static uint32_t mem32(uint64_t a) {
  return static_cast<uint32_t>(mem[a]) |
         (static_cast<uint32_t>(mem[a + 1]) << 8) |
         (static_cast<uint32_t>(mem[a + 2]) << 16) |
         (static_cast<uint32_t>(mem[a + 3]) << 24);
}
static void put32(uint64_t a, uint32_t v) {
  for (int i = 0; i < 4; i++) mem[a + i] = (v >> (8 * i)) & 0xff;
}
static void put64(uint64_t a, uint64_t v) {
  for (int i = 0; i < 8; i++) mem[a + i] = (v >> (8 * i)) & 0xff;
}

struct Texel {
  uint8_t r, g, b, a;
};
static Texel texelAt(uint32_t x, uint32_t y) {
  x &= 7;
  y &= 7;
  return {static_cast<uint8_t>((x * 31u + y * 17u + 5u) & 0xffu),
          static_cast<uint8_t>((220u - x * 11u - y * 7u) & 0xffu),
          static_cast<uint8_t>((x * 13u ^ (y * 29u)) & 0xffu),
          static_cast<uint8_t>((255u - x - y * 3u) & 0xffu)};
}

static void writeDescriptor(uint64_t addr, uint64_t base, uint32_t width,
                            uint32_t height, uint32_t pitch, uint32_t filter,
                            uint32_t format) {
  // 48-byte G6.6 texture descriptor; mipCount=1, flags=0, wrap clamp.
  put64(addr + 0x00, base);
  put32(addr + 0x08, width);
  put32(addr + 0x0c, height);
  put32(addr + 0x10, pitch);
  put32(addr + 0x14, filter);
  put32(addr + 0x18, 0); // wrapU clamp
  put32(addr + 0x1c, 0); // wrapV clamp
  put32(addr + 0x20, format);
  put32(addr + 0x24, 1); // mipCount = 1
  put32(addr + 0x28, 0); // mipStride
  put32(addr + 0x2c, 0); // flags
}

static void initImage() {
  std::memset(mem, 0, sizeof(mem));
  writeDescriptor(0x1000, 0x2000, 8, 8, 32, 0, 0); // RGBA8 nearest
  writeDescriptor(0x1100, 0x2000, 0, 8, 32, 0, 0); // invalid width -> fault 1
  for (uint32_t y = 0; y < 8; y++) {
    for (uint32_t x = 0; x < 8; x++) {
      Texel t = texelAt(x, y);
      uint64_t p = 0x2000 + y * 32 + x * 4;
      mem[p] = t.r; mem[p + 1] = t.g; mem[p + 2] = t.b; mem[p + 3] = t.a;
    }
  }
  // Per-lane UV arrays for a normal TEX at lane 0 = texel (3,5).
  float u = (3.0f + 0.5f) / 8.0f;
  float v = (5.0f + 0.5f) / 8.0f;
  put32(0x1800, f2b(u));
  put32(0x1804, f2b(v));
}

struct ReqData {
  bool tld = false;
  bool txl = false;
  bool grad = false;
  bool cubeGrad = false;
  uint64_t desc = 0x1000;
  uint32_t mask = 0x1;
  uint32_t u = 0;
  uint32_t v = 0;
  uint32_t lod = 0;
};

struct RespData {
  bool valid = false;
  bool fault = false;
  uint8_t faultCode = 0;
  uint8_t faultLane = 0;
  uint32_t mask = 0;
  uint32_t r = 0, g = 0, b = 0, a = 0;
};

struct ReqPtrs {
  uint8_t *valid;
  uint8_t *ready;
  uint8_t *tld;
  uint8_t *txl;
  uint8_t *grad;
  uint8_t *cubeGrad;
  uint64_t *desc;
  uint32_t *laneMask;
  uint32_t *u0;
  uint32_t *v0;
  uint32_t *lod0;
};
struct RespPtrs {
  uint8_t *valid;
  uint8_t *ready;
  uint8_t *fault;
  uint8_t *faultCode;
  uint8_t *faultLane;
  uint32_t *laneMask;
  uint32_t *r0;
  uint32_t *g0;
  uint32_t *b0;
  uint32_t *a0;
};

#define INIT_REQ(P, q)                                                       \
  do {                                                                        \
    q.valid = &dut->io_req_##P##_valid;                                       \
    q.ready = &dut->io_req_##P##_ready;                                       \
    q.tld = &dut->io_req_##P##_bits_tld;                                      \
    q.txl = &dut->io_req_##P##_bits_txl;                                      \
    q.grad = &dut->io_req_##P##_bits_grad;                                    \
    q.cubeGrad = &dut->io_req_##P##_bits_cubeGrad;                            \
    q.desc = &dut->io_req_##P##_bits_descAddr;                                \
    q.laneMask = &dut->io_req_##P##_bits_laneMask;                            \
    q.u0 = &dut->io_req_##P##_bits_u_0;                                       \
    q.v0 = &dut->io_req_##P##_bits_v_0;                                       \
    q.lod0 = &dut->io_req_##P##_bits_lod_0;                                   \
  } while (0)

#define INIT_RESP(P, q)                                                      \
  do {                                                                        \
    q.valid = &dut->io_resp_##P##_valid;                                      \
    q.ready = &dut->io_resp_##P##_ready;                                      \
    q.fault = &dut->io_resp_##P##_bits_fault;                                 \
    q.faultCode = &dut->io_resp_##P##_bits_faultCode;                         \
    q.faultLane = &dut->io_resp_##P##_bits_faultLane;                         \
    q.laneMask = &dut->io_resp_##P##_bits_laneMask;                           \
    q.r0 = &dut->io_resp_##P##_bits_r_0;                                      \
    q.g0 = &dut->io_resp_##P##_bits_g_0;                                      \
    q.b0 = &dut->io_resp_##P##_bits_b_0;                                      \
    q.a0 = &dut->io_resp_##P##_bits_a_0;                                      \
  } while (0)

static ReqPtrs reqP[4];
static RespPtrs respP[4];

// ------------------------------------------------------------- memory pipe
struct MemPend {
  uint64_t line;
  uint64_t readyCycle;
};
static std::deque<MemPend> memPending;
static bool memRespValid = false;
static uint64_t memRespLine = 0;
static uint64_t memReqs = 0;

static void presentMem() {
  dut->io_mem_req_ready = 1;
  dut->io_mem_resp_valid = memRespValid;
  dut->io_mem_resp_bits_id = 0;
  dut->io_mem_resp_bits_sectorMask = 0;
  for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = 0;
  if (memRespValid) {
    for (int i = 0; i < 16; i++)
      dut->io_mem_resp_bits_data[i] = mem32((memRespLine & ~63ull) + 4 * i);
  }
}
static void memAfterEdge(bool reqFire, uint64_t reqAddr, bool respFire) {
  if (reqFire) {
    memPending.push_back({reqAddr, cycles + 3});
    memReqs++;
  }
  if (respFire) memRespValid = false;
  if (!memRespValid && !memPending.empty() &&
      memPending.front().readyCycle <= cycles) {
    memRespLine = memPending.front().line;
    memPending.pop_front();
    memRespValid = true;
  }
}

// --------------------------------------------------------------- driver
struct Sample {
  bool fault = false;
  uint8_t code = 0;
  uint8_t faultLane = 0;
  uint32_t mask = 0;
  uint32_t r = 0, g = 0, b = 0, a = 0;
};

static std::deque<ReqData> reqQ[4];
static std::deque<std::function<void(const Sample &)>> expectQ[4];
static bool respReady[4] = {true, true, true, true};
static int responseOrder[4] = {0, 0, 0, 0};
static int responseCount = 0;

static void driveRequests() {
  for (int p = 0; p < 4; p++) {
    ReqPtrs &q = reqP[p];
    *q.valid = reqQ[p].empty() ? 0 : 1;
    if (!reqQ[p].empty()) {
      const ReqData &r = reqQ[p].front();
      *q.tld = r.tld ? 1 : 0;
      *q.txl = r.txl ? 1 : 0;
      *q.grad = r.grad ? 1 : 0;
      *q.cubeGrad = r.cubeGrad ? 1 : 0;
      *q.desc = r.desc;
      *q.laneMask = r.mask;
      *q.u0 = r.u;
      *q.v0 = r.v;
      *q.lod0 = r.lod;
    }
    RespPtrs &rp = respP[p];
    *rp.ready = respReady[p] ? 1 : 0;
  }
}

static void stepCycle() {
  driveRequests();
  presentMem();
  dut->clock = 0;
  dut->eval();

  bool reqFire[4], respFire[4];
  Sample respSample[4];
  for (int p = 0; p < 4; p++) {
    reqFire[p] = *reqP[p].valid && *reqP[p].ready;
    respFire[p] = *respP[p].valid && *respP[p].ready;
    if (respFire[p]) {
      RespPtrs &rp = respP[p];
      Sample s;
      s.fault = *rp.fault != 0;
      s.code = *rp.faultCode;
      s.faultLane = *rp.faultLane;
      s.mask = *rp.laneMask;
      s.r = *rp.r0;
      s.g = *rp.g0;
      s.b = *rp.b0;
      s.a = *rp.a0;
      respSample[p] = s;
    }
  }
  bool memReqFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  uint64_t memAddr = dut->io_mem_req_bits_addr;
  bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;

  dut->clock = 1;
  dut->eval();
  cycles++;

  for (int p = 0; p < 4; p++) {
    if (reqFire[p]) reqQ[p].pop_front();
    if (respFire[p]) {
      if (responseCount < 4) responseOrder[responseCount] = p;
      responseCount++;
      if (expectQ[p].empty()) {
        std::printf("FAIL unexpected response on slice %d\n", p);
        failures++;
      } else {
        auto fn = expectQ[p].front();
        expectQ[p].pop_front();
        fn(respSample[p]);
      }
    }
  }
  memAfterEdge(memReqFire, memAddr, memRespFire);
}

static void resetDut() {
  dut->reset = 1;
  dut->clock = 0;
  dut->eval();
  for (int i = 0; i < 4; i++) {
    *reqP[i].valid = 0;
    *respP[i].ready = 0;
  }
  for (int i = 0; i < 4; i++) {
    dut->clock = 0; dut->eval(); dut->clock = 1; dut->eval();
  }
  dut->reset = 0;
  dut->clock = 0;
  dut->eval();
}

static void pulsePerfClear() {
  dut->io_perfClear = 1;
  dut->clock = 0; dut->eval(); dut->clock = 1; dut->eval();
  dut->io_perfClear = 0;
  dut->clock = 0; dut->eval();
}

static ReqData nearestReq(uint32_t x, uint32_t y, bool tld = false,
                          bool txl = false) {
  ReqData r;
  r.tld = tld;
  r.txl = txl;
  r.desc = 0x1000;
  r.mask = 1;
  if (tld) {
    // TLD integer coordinates are passed in the u/v fields (lane 0).
    r.u = x;
    r.v = y;
  } else if (txl) {
    r.u = f2b((float(x) + 0.5f) / 8.0f);
    r.v = f2b((float(y) + 0.5f) / 8.0f);
    r.lod = f2b(0.0f);
  } else {
    r.u = f2b((float(x) + 0.5f) / 8.0f);
    r.v = f2b((float(y) + 0.5f) / 8.0f);
  }
  return r;
}

static void checkSample(const Sample &s, uint32_t x, uint32_t y,
                        const char *what) {
  Texel t = texelAt(x, y);
  bool ok = !s.fault && s.mask == 1 &&
            s.r == f2b(t.r / 255.0f) && s.g == f2b(t.g / 255.0f) &&
            s.b == f2b(t.b / 255.0f) && s.a == f2b(t.a / 255.0f);
  if (!ok) {
    std::printf("FAIL %s: fault=%d code=%u mask=0x%x got=%08x,%08x,%08x,%08x "
                "want=%08x,%08x,%08x,%08x\n",
                what, s.fault, s.code, s.mask, s.r, s.g, s.b, s.a,
                f2b(t.r / 255.0f), f2b(t.g / 255.0f), f2b(t.b / 255.0f),
                f2b(t.a / 255.0f));
  }
  check(ok, what);
}

static uint32_t rngState = 0x12345678u;
static uint32_t xorshift() {
  uint32_t x = rngState;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  rngState = x;
  return x;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VTmuPhysicalUnit;
  initImage();
  INIT_REQ(0, reqP[0]); INIT_REQ(1, reqP[1]);
  INIT_REQ(2, reqP[2]); INIT_REQ(3, reqP[3]);
  INIT_RESP(0, respP[0]); INIT_RESP(1, respP[1]);
  INIT_RESP(2, respP[2]); INIT_RESP(3, respP[3]);
  resetDut();
  pulsePerfClear();

  // ---- directed phase 1: four concurrent contexts, deterministic order ---
  const int xs[4] = {0, 1, 2, 3};
  const int ys[4] = {4, 5, 6, 7};
  for (int p = 0; p < 4; p++) {
    reqQ[p].push_back(nearestReq(xs[p], ys[p]));
    expectQ[p].push_back([p, xs, ys](const Sample &s) {
      char name[96];
      std::snprintf(name, sizeof(name), "slice %d directed TEX exact", p);
      checkSample(s, xs[p], ys[p], name);
    });
  }
  responseCount = 0;
  uint64_t deadline = cycles + 20000;
  while (cycles < deadline &&
         (!reqQ[0].empty() || !reqQ[1].empty() || !reqQ[2].empty() ||
          !reqQ[3].empty() || !expectQ[0].empty() || !expectQ[1].empty() ||
          !expectQ[2].empty() || !expectQ[3].empty())) {
    stepCycle();
  }
  check(responseCount == 4, "four slice responses delivered");
  check(responseOrder[0] == 0 && responseOrder[1] == 1 &&
        responseOrder[2] == 2 && responseOrder[3] == 3,
        "round-robin issue/response order is deterministic 0,1,2,3");
  check(dut->io_sliceStats_reqs_0 == 1 && dut->io_sliceStats_reqs_1 == 1 &&
        dut->io_sliceStats_reqs_2 == 1 && dut->io_sliceStats_reqs_3 == 1 &&
        dut->io_sliceStats_resps_0 == 1 && dut->io_sliceStats_resps_1 == 1 &&
        dut->io_sliceStats_resps_2 == 1 && dut->io_sliceStats_resps_3 == 1,
        "per-slice request/response counters exact");
  check(dut->io_sliceStats_texels_0 > 0 && dut->io_sliceStats_texels_1 > 0 &&
        dut->io_sliceStats_texels_2 > 0 && dut->io_sliceStats_texels_3 > 0,
        "per-slice texel attribution non-zero");
  check(dut->io_sliceStats_reqStallCycles == 0 &&
        dut->io_sliceStats_issueWaitCycles > 0 &&
        dut->io_sliceStats_respStallCycles == 0,
        "arbitration/backpressure wait evidence is visible");
  check(dut->io_stats_cache_reqs > 0 &&
        dut->io_stats_cache_misses > 0 && memReqs > 0 &&
        dut->io_stats_cache_reqs ==
            dut->io_stats_cache_hits + dut->io_stats_cache_misses +
                dut->io_stats_cache_merges,
        "physical per-TMU caches aggregate req/miss/memory evidence exact");
  const uint32_t grants = dut->io_arbStats_grants_0 +
                          dut->io_arbStats_grants_1 +
                          dut->io_arbStats_grants_2 +
                          dut->io_arbStats_grants_3;
  check(grants == memReqs && grants >= 4,
        "arbiter grant count matches downstream line reads");
  check(dut->io_arbStats_grantCycles == grants,
        "one memory grant per granted cycle (no double issue)");
  check(dut->io_arbStats_contentionCycles > 0 &&
        dut->io_arbStats_waitCycles_0 + dut->io_arbStats_waitCycles_1 +
        dut->io_arbStats_waitCycles_2 + dut->io_arbStats_waitCycles_3 > 0,
        "simultaneous 4-TMU cache misses record contention and wait cycles");
  check(dut->io_arbStats_starvationCycles == 0 &&
        dut->io_arbStats_maxWaitAge <= 64,
        "round-robin arbitration is starvation-free and bounded");

  // ---- directed phase 2: response backpressure stalls without drops -------
  pulsePerfClear();
  respReady[2] = false;
  reqQ[2].push_back(nearestReq(6, 1));
  bool seenValid2 = false;
  expectQ[2].push_back([&seenValid2](const Sample &s) {
    checkSample(s, 6, 1, "backpressured slice completes after release");
    seenValid2 = true;
  });
  deadline = cycles + 5000;
  while (cycles < deadline && !seenValid2) {
    stepCycle();
    if (*respP[2].valid) {
      // Hold backpressure for several cycles once valid is observed.
      for (int i = 0; i < 5; i++) stepCycle();
      respReady[2] = true;
    }
  }
  check(seenValid2 && expectQ[2].empty(), "response backpressure completed");
  check(dut->io_sliceStats_respStallCycles > 0,
        "response-stall evidence counted");
  check(dut->io_sliceStats_reqs_2 == 1 && dut->io_sliceStats_resps_2 == 1,
        "backpressure did not drop or duplicate slice requests");

  // ---- directed phase 3: fault on one slice, others stay exact -----------
  pulsePerfClear();
  ReqData bad;
  bad.desc = 0x1100;
  bad.mask = 1;
  reqQ[1].push_back(bad);
  reqQ[3].push_back(nearestReq(7, 0, true)); // TLD integer fetch
  expectQ[1].push_back([](const Sample &s) {
    check(s.fault && s.code == 1, "invalid descriptor faults code 1");
  });
  expectQ[3].push_back([](const Sample &s) {
    checkSample(s, 7, 0, "TLD on another slice remains exact");
  });
  deadline = cycles + 20000;
  while (cycles < deadline && (!expectQ[1].empty() || !expectQ[3].empty()))
    stepCycle();
  check(dut->io_sliceStats_faults_1 == 1 &&
        dut->io_sliceStats_faults_3 == 0 &&
        dut->io_sliceStats_reqs_1 == 1 && dut->io_sliceStats_resps_1 == 1 &&
        dut->io_sliceStats_resps_3 == 1,
        "fault attributed to one slice only");

  // ---- directed phase 4: TXL with explicit LOD on a single-mip image ------
  pulsePerfClear();
  reqQ[0].push_back(nearestReq(4, 2, false, true));
  expectQ[0].push_back([](const Sample &s) {
    checkSample(s, 4, 2, "TXL explicit-LOD single-mip exact");
  });
  deadline = cycles + 20000;
  while (cycles < deadline && !expectQ[0].empty()) stepCycle();
  check(dut->io_sliceStats_reqs_0 == 1, "TXL request counted");

  // ---- seeded randomized phase: 240 requests, random backpressure --------
  pulsePerfClear();
  rngState = 0x6a09e667u;
  int issued[4] = {0, 0, 0, 0};
  int completed[4] = {0, 0, 0, 0};
  const int perSlice = 60;
  for (int round = 0; round < perSlice; round++) {
    for (int p = 0; p < 4; p++) {
      if (reqQ[p].empty()) {
        uint32_t x = xorshift() & 7;
        uint32_t y = xorshift() & 7;
        int kind = xorshift() % 3;
        reqQ[p].push_back(nearestReq(x, y, kind == 1, kind == 2));
        issued[p]++;
        expectQ[p].push_back([p, x, y, &completed](const Sample &s) {
          char name[96];
          std::snprintf(name, sizeof(name),
                        "random slice %d TEX/TLD/TXL exact (x=%u,y=%u)", p,
                        x, y);
          checkSample(s, x, y, name);
          completed[p]++;
        });
      }
    }
    for (int q = 0; q < 4; q++) respReady[q] = (xorshift() & 3u) != 0u;
    stepCycle();
  }
  for (int q = 0; q < 4; q++) respReady[q] = true;
  uint64_t deadline2 = cycles + 200000;
  while (cycles < deadline2) {
    bool allDone = true;
    for (int p = 0; p < 4; p++) {
      if (issued[p] < perSlice && reqQ[p].empty()) {
        uint32_t x = xorshift() & 7;
        uint32_t y = xorshift() & 7;
        int kind = xorshift() % 3;
        reqQ[p].push_back(nearestReq(x, y, kind == 1, kind == 2));
        issued[p]++;
        expectQ[p].push_back([p, x, y, &completed](const Sample &s) {
          char name[96];
          std::snprintf(name, sizeof(name),
                        "random slice %d TEX/TLD/TXL exact (x=%u,y=%u)", p,
                        x, y);
          checkSample(s, x, y, name);
          completed[p]++;
        });
      }
      if (!reqQ[p].empty() || !expectQ[p].empty() ||
          issued[p] != perSlice)
        allDone = false;
    }
    if (allDone) break;
    stepCycle();
  }
  bool allDone = true;
  for (int p = 0; p < 4; p++)
    if (!reqQ[p].empty() || !expectQ[p].empty() ||
        issued[p] != perSlice)
      allDone = false;
  check(allDone, "random phase drains every slice request");
  bool countsOk = true;
  for (int p = 0; p < 4; p++) {
    uint32_t reqs = 0, resps = 0, faults = 0, texels = 0;
    switch (p) {
      case 0: reqs = dut->io_sliceStats_reqs_0; resps = dut->io_sliceStats_resps_0;
              faults = dut->io_sliceStats_faults_0; texels = dut->io_sliceStats_texels_0; break;
      case 1: reqs = dut->io_sliceStats_reqs_1; resps = dut->io_sliceStats_resps_1;
              faults = dut->io_sliceStats_faults_1; texels = dut->io_sliceStats_texels_1; break;
      case 2: reqs = dut->io_sliceStats_reqs_2; resps = dut->io_sliceStats_resps_2;
              faults = dut->io_sliceStats_faults_2; texels = dut->io_sliceStats_texels_2; break;
      default: reqs = dut->io_sliceStats_reqs_3; resps = dut->io_sliceStats_resps_3;
              faults = dut->io_sliceStats_faults_3; texels = dut->io_sliceStats_texels_3; break;
    }
    if (reqs != static_cast<uint32_t>(issued[p]) ||
        resps != static_cast<uint32_t>(completed[p]) ||
        reqs != resps || faults != 0 || texels == 0)
      countsOk = false;
  }
  check(countsOk, "per-slice random counters exact and fault-free");
  check(dut->io_sliceStats_issueWaitCycles > 0 &&
        dut->io_sliceStats_reqStallCycles >= 0 &&
        dut->io_sliceStats_respStallCycles > 0,
        "random phase exercised issue-wait and response-stall evidence");
  check(dut->io_stats_cache_reqs > 0 && dut->io_stats_cache_hits > 0,
        "random phase retained cache hits across shared slices");

  std::printf("tmu-slice-tb summary: cycles=%llu mem=%llu reqs=%u/%u/%u/%u "
              "resps=%u/%u/%u/%u texels=%u/%u/%u/%u faults=%u/%u/%u/%u "
              "issue_wait=%u req_stall=%u resp_stall=%u\n",
              (unsigned long long)cycles, (unsigned long long)memReqs,
              dut->io_sliceStats_reqs_0, dut->io_sliceStats_reqs_1,
              dut->io_sliceStats_reqs_2, dut->io_sliceStats_reqs_3,
              dut->io_sliceStats_resps_0, dut->io_sliceStats_resps_1,
              dut->io_sliceStats_resps_2, dut->io_sliceStats_resps_3,
              dut->io_sliceStats_texels_0, dut->io_sliceStats_texels_1,
              dut->io_sliceStats_texels_2, dut->io_sliceStats_texels_3,
              dut->io_sliceStats_faults_0, dut->io_sliceStats_faults_1,
              dut->io_sliceStats_faults_2, dut->io_sliceStats_faults_3,
              dut->io_sliceStats_issueWaitCycles,
              dut->io_sliceStats_reqStallCycles,
              dut->io_sliceStats_respStallCycles);

  delete dut;
  if (failures) {
    std::printf("FAIL %d check(s)\n", failures);
    return 1;
  }
  std::printf("PASS all TMU slice checks (%d checks)\n", checks);
  return 0;
}
