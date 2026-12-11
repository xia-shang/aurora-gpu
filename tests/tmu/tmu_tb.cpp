// Standalone Verilator testbench for the G6.6b texture unit.
//
// Build/run with tests/tmu/run.sh.  The C++ fixed-point model below is the
// normative comparator: every active lane's RGBA F32 bits must match exactly.
// The float reference is only consulted for the <=1 LSB bilinear edge check
// (see tests/run_tex_sim.py for the ICD-side version).

#include "VTextureUnit.h"
#include "verilated.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <vector>

static VTextureUnit *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

static constexpr uint32_t M32 = 0xffffffffu;

static uint32_t f2b(float f) {
  uint32_t v;
  std::memcpy(&v, &f, 4);
  return v;
}

// ---------------------------------------------------------------- fixed model
// floor(clamp01(x) * 65536)
static uint32_t q16_clamped(float x) {
  if (std::isnan(x)) return 0;
  if (x <= 0.0f) return 0;
  if (x >= 1.0f) return 1u << 16;
  return static_cast<uint32_t>(std::floor(static_cast<double>(x) * 65536.0));
}
// floor(x * 65536) mod 65536
static uint32_t q16_frac(float x) {
  if (std::isnan(x) || std::isinf(x)) return 0;
  double f = static_cast<double>(x) - std::floor(static_cast<double>(x));
  return static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
}
static uint32_t clampIndex(int64_t i, uint32_t n) {
  if (i < 0) i = 0;
  if (static_cast<uint64_t>(i) >= n) i = static_cast<int64_t>(n) - 1;
  return static_cast<uint32_t>(i);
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

struct Desc {
  uint64_t base = 0x1000;
  uint32_t width = 4, height = 4, pitch = 16;
  uint32_t filter = 0, wrapU = 0, wrapV = 0, format = 0;
};
static void writeDesc(uint64_t addr, const Desc &d) {
  put64(addr + 0x00, d.base);
  put32(addr + 0x08, d.width);
  put32(addr + 0x0c, d.height);
  put32(addr + 0x10, d.pitch);
  put32(addr + 0x14, d.filter);
  put32(addr + 0x18, d.wrapU);
  put32(addr + 0x1c, d.wrapV);
  put32(addr + 0x20, d.format);
}
static void putTexel(uint64_t base, uint32_t pitch, uint32_t x, uint32_t y,
                     uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  uint64_t p = base + static_cast<uint64_t>(y) * pitch + 4ull * x;
  mem[p] = r; mem[p + 1] = g; mem[p + 2] = b; mem[p + 3] = a;
}
static std::array<uint8_t, 4> getTexel(uint64_t base, uint32_t pitch,
                                       uint32_t x, uint32_t y) {
  uint64_t p = base + static_cast<uint64_t>(y) * pitch + 4ull * x;
  return {mem[p], mem[p + 1], mem[p + 2], mem[p + 3]};
}

// Exact fixed-point sample for one lane.  `texels` returns RGBA8.
static std::array<uint8_t, 4> modelSample(const Desc &d, bool tld, bool bilinear,
                                          uint32_t uBits, uint32_t vBits) {
  auto fetch = [&](uint32_t x, uint32_t y) {
    return getTexel(d.base, d.pitch, x, y);
  };
  if (tld) {
    return fetch(static_cast<uint32_t>(static_cast<int32_t>(uBits)),
                 static_cast<uint32_t>(static_cast<int32_t>(vBits)));
  }
  float u, v;
  std::memcpy(&u, &uBits, 4);
  std::memcpy(&v, &vBits, 4);
  const uint32_t qu = d.wrapU ? q16_frac(u) : q16_clamped(u);
  const uint32_t qv = d.wrapV ? q16_frac(v) : q16_clamped(v);
  const uint64_t sx = static_cast<uint64_t>(qu) * d.width;
  const uint64_t sy = static_cast<uint64_t>(qv) * d.height;
  if (!bilinear) {
    uint32_t x = clampIndex(static_cast<int64_t>(sx >> 16), d.width);
    uint32_t y = clampIndex(static_cast<int64_t>(sy >> 16), d.height);
    return fetch(x, y);
  }
  const int64_t fxs = static_cast<int64_t>(sx) - 32768;
  const int64_t fys = static_cast<int64_t>(sy) - 32768;
  int64_t x0 = fxs >> 16;  // arithmetic floor
  int64_t y0 = fys >> 16;
  uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
  uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
  uint32_t ix0 = clampIndex(x0, d.width);
  uint32_t ix1 = clampIndex(x0 + 1, d.width);
  uint32_t iy0 = clampIndex(y0, d.height);
  uint32_t iy1 = clampIndex(y0 + 1, d.height);
  auto c00 = fetch(ix0, iy0), c10 = fetch(ix1, iy0);
  auto c01 = fetch(ix0, iy1), c11 = fetch(ix1, iy1);
  std::array<uint8_t, 4> out{};
  const int64_t invx = 65536 - tx, invy = 65536 - ty;
  for (int c = 0; c < 4; c++) {
    int64_t h0 = static_cast<int64_t>(c00[c]) * invx +
                 static_cast<int64_t>(c10[c]) * tx;
    int64_t h1 = static_cast<int64_t>(c01[c]) * invx +
                 static_cast<int64_t>(c11[c]) * tx;
    uint64_t val = static_cast<uint64_t>(h0) * invy +
                   static_cast<uint64_t>(h1) * ty;
    out[c] = static_cast<uint8_t>((val + (1ull << 31)) >> 32);
  }
  return out;
}

// ------------------------------------------------------------- memory pipeline
struct Pending {
  uint64_t line;
  uint64_t readyCycle;
};
static std::deque<Pending> pending;
static bool respValid = false;
static uint64_t respLine = 0;
static uint64_t memReqs = 0;

static void fillLine(uint64_t line, uint32_t *words) {
  for (int i = 0; i < 16; i++) words[i] = mem32((line & ~63ull) + 4 * i);
}
static void memInputs() {
  dut->io_mem_resp_valid = respValid;
  for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = 0;
  if (respValid) {
    uint32_t w[16];
    fillLine(respLine, w);
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = w[i];
  }
}
static void memAfterEdge(bool reqFire, uint64_t reqAddr, bool respFire) {
  if (reqFire) {
    pending.push_back({reqAddr, cycles + 3});
    memReqs++;
  }
  if (respFire) respValid = false;
  if (!respValid && !pending.empty() && pending.front().readyCycle <= cycles) {
    respLine = pending.front().line;
    pending.pop_front();
    respValid = true;
  }
}

// ------------------------------------------------------------------ TMU driver
static uint32_t *uregs[32];
static uint32_t *vregs[32];
static uint32_t *rregs[32];
static uint32_t *gregs[32];
static uint32_t *bregs[32];
static uint32_t *aregs[32];

#define PTRS(name, field)                                                   \
  do {                                                                      \
    name[0] = &dut->io_##field##_0;  name[1] = &dut->io_##field##_1;        \
    name[2] = &dut->io_##field##_2;  name[3] = &dut->io_##field##_3;        \
    name[4] = &dut->io_##field##_4;  name[5] = &dut->io_##field##_5;        \
    name[6] = &dut->io_##field##_6;  name[7] = &dut->io_##field##_7;        \
    name[8] = &dut->io_##field##_8;  name[9] = &dut->io_##field##_9;        \
    name[10] = &dut->io_##field##_10; name[11] = &dut->io_##field##_11;     \
    name[12] = &dut->io_##field##_12; name[13] = &dut->io_##field##_13;     \
    name[14] = &dut->io_##field##_14; name[15] = &dut->io_##field##_15;     \
    name[16] = &dut->io_##field##_16; name[17] = &dut->io_##field##_17;     \
    name[18] = &dut->io_##field##_18; name[19] = &dut->io_##field##_19;     \
    name[20] = &dut->io_##field##_20; name[21] = &dut->io_##field##_21;     \
    name[22] = &dut->io_##field##_22; name[23] = &dut->io_##field##_23;     \
    name[24] = &dut->io_##field##_24; name[25] = &dut->io_##field##_25;     \
    name[26] = &dut->io_##field##_26; name[27] = &dut->io_##field##_27;     \
    name[28] = &dut->io_##field##_28; name[29] = &dut->io_##field##_29;     \
    name[30] = &dut->io_##field##_30; name[31] = &dut->io_##field##_31;     \
  } while (0)

static void initPointers() {
  PTRS(uregs, req_bits_u);
  PTRS(vregs, req_bits_v);
  PTRS(rregs, resp_bits_r);
  PTRS(gregs, resp_bits_g);
  PTRS(bregs, resp_bits_b);
  PTRS(aregs, resp_bits_a);
}

struct Sample {
  bool fault = false;
  uint8_t code = 0;
  uint32_t mask = 0;
  uint32_t r[32]{}, g[32]{}, b[32]{}, a[32]{};
};

static Sample runTmu(bool tld, uint64_t descAddr, uint32_t mask,
                     const uint32_t u[32], const uint32_t v[32],
                     uint64_t maxCycles = 200000) {
  dut->io_req_valid = 1;
  dut->io_req_bits_tld = tld;
  dut->io_req_bits_descAddr = descAddr;
  dut->io_req_bits_laneMask = mask;
  for (int l = 0; l < 32; l++) {
    *uregs[l] = u[l];
    *vregs[l] = v[l];
  }
  dut->io_resp_ready = 1;
  bool fired = false;
  Sample s;
  while (cycles < maxCycles) {
    dut->io_mem_req_ready = 1;
    memInputs();
    if (!fired) {
      dut->io_req_valid = 1;
      dut->io_req_bits_tld = tld;
      dut->io_req_bits_descAddr = descAddr;
      dut->io_req_bits_laneMask = mask;
      for (int l = 0; l < 32; l++) { *uregs[l] = u[l]; *vregs[l] = v[l]; }
    } else {
      dut->io_req_valid = 0;
    }
    dut->clock = 0;
    dut->eval();
    bool reqFire = dut->io_req_valid && dut->io_req_ready;
    bool respFire = dut->io_resp_valid && dut->io_resp_ready;
    bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
    bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
    uint64_t memAddr = dut->io_mem_req_bits_addr;
    if (respFire) {
      s.fault = dut->io_resp_bits_fault;
      s.code = dut->io_resp_bits_faultCode;
      s.mask = dut->io_resp_bits_laneMask;
      for (int l = 0; l < 32; l++) {
        s.r[l] = *rregs[l]; s.g[l] = *gregs[l];
        s.b[l] = *bregs[l]; s.a[l] = *aregs[l];
      }
    }
    dut->clock = 1;
    dut->eval();
    cycles++;
    memAfterEdge(memFire, memAddr, memRespFire);
    if (reqFire) fired = true;
    if (respFire) return s;
  }
  std::printf("FAIL texture request timed out\n");
  failures++;
  return s;
}

static void expectLaneExact(const char *name, const Sample &s, uint32_t lane,
                            uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  bool ok = s.r[lane] == f2b(r / 255.0f) &&
            s.g[lane] == f2b(g / 255.0f) &&
            s.b[lane] == f2b(b / 255.0f) &&
            s.a[lane] == f2b(a / 255.0f);
  if (!ok) {
    std::printf("FAIL %s lane %u: got (%08x %08x %08x %08x) want "
                "rgba(%u,%u,%u,%u)\n", name, lane, s.r[lane], s.g[lane],
                s.b[lane], s.a[lane], r, g, b, a);
  }
  check(ok, name);
}

static void runModelCase(const char *name, const Desc &d, bool tld,
                         bool bilinear, uint32_t mask, const uint32_t u[32],
                         const uint32_t v[32]) {
  Sample got = runTmu(tld, 0x900, mask, u, v);
  check(!got.fault, name);
  bool all = true;
  for (int l = 0; l < 32; l++) {
    if (!(mask & (1u << l))) continue;
    auto want = modelSample(d, tld, bilinear, u[l], v[l]);
    if (got.r[l] != f2b(want[0] / 255.0f) ||
        got.g[l] != f2b(want[1] / 255.0f) ||
        got.b[l] != f2b(want[2] / 255.0f) ||
        got.a[l] != f2b(want[3] / 255.0f)) {
      std::printf("FAIL %s lane %d: got (%08x %08x %08x %08x) want "
                  "(%08x %08x %08x %08x)\n", name, l,
                  got.r[l], got.g[l], got.b[l], got.a[l],
                  f2b(want[0] / 255.0f), f2b(want[1] / 255.0f),
                  f2b(want[2] / 255.0f), f2b(want[3] / 255.0f));
      all = false;
      break;
    }
  }
  check(all, name);
}

static void pulseInvalidate() {
  dut->io_invalidate = 1;
  memInputs();
  dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval();
  cycles++;
  dut->io_invalidate = 0;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VTextureUnit;
  initPointers();

  dut->reset = 1;
  dut->clock = 0;
  dut->io_req_valid = 0;
  dut->io_resp_ready = 1;
  dut->io_invalidate = 0;
  dut->io_perfClear = 0;
  dut->io_mem_req_ready = 1;
  for (int i = 0; i < 64; i++) {
    memInputs(); dut->clock = 0; dut->eval();
    dut->clock = 1; dut->eval(); cycles++;
  }
  dut->reset = 0;
  memInputs(); dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval(); cycles++;

  // 4x4 image.  Every texel is distinct so index errors are visible.
  Desc d;
  d.base = 0x1000; d.width = 4; d.height = 4; d.pitch = 16;
  for (uint32_t y = 0; y < 4; y++) {
    for (uint32_t x = 0; x < 4; x++) {
      putTexel(d.base, d.pitch, x, y,
               static_cast<uint8_t>(x * 60 + y * 3),
               static_cast<uint8_t>(y * 60 + x * 3),
               static_cast<uint8_t>(x * 20 + y * 20),
               static_cast<uint8_t>(255 - x - y));
    }
  }
  writeDesc(0x900, d);

  uint32_t u[32]{}, v[32]{};
  float us[5] = {0.0f, 0.25f, 0.5f, 0.75f, 0.999f};
  for (int l = 0; l < 5; l++) {
    std::memcpy(&u[l], &us[l], 4);
    float z = 0.0f;
    std::memcpy(&v[l], &z, 4);
  }
  runModelCase("nearest clamp indices", d, false, false, 0x1f, u, v);

  // Repeat: negative and >1 coordinates use the fractional part.
  float ru[5] = {-0.25f, 1.25f, -1.0f, 0.999f, 2.75f};
  for (int l = 0; l < 5; l++) {
    std::memcpy(&u[l], &ru[l], 4);
    float z = 0.0f;
    std::memcpy(&v[l], &z, 4);
  }
  Desc dr = d; dr.wrapU = 1; dr.wrapV = 1;
  writeDesc(0x900, dr);
  pulseInvalidate();
  runModelCase("nearest repeat indices", dr, false, false, 0x1f, u, v);
  writeDesc(0x900, d);
  pulseInvalidate();

  // TLD fetch of four texels and one out-of-range fault.
  for (int l = 0; l < 4; l++) {
    int x = l, y = 3 - l;
    std::memcpy(&u[l], &x, 4);
    std::memcpy(&v[l], &y, 4);
  }
  runModelCase("TLD integer fetch", d, true, false, 0xf, u, v);
  int oob = 4;
  std::memcpy(&u[0], &oob, 4);
  std::memcpy(&v[0], &oob, 4);
  Sample oobRes = runTmu(true, 0x900, 0x1, u, v);
  check(oobRes.fault && oobRes.code == 3, "TLD out-of-range faults code 3");

  // Bilinear at clamp edges and interior.
  float bu[5] = {0.0f, 0.1f, 0.5f, 0.9f, 1.0f};
  float bv[5] = {0.0f, 0.9f, 0.5f, 0.1f, 1.0f};
  for (int l = 0; l < 5; l++) {
    std::memcpy(&u[l], &bu[l], 4);
    std::memcpy(&v[l], &bv[l], 4);
  }
  Desc db = d; db.filter = 1;
  writeDesc(0x900, db);
  pulseInvalidate();
  runModelCase("bilinear clamp", db, false, true, 0x1f, u, v);

  float br[5] = {-0.25f, 1.25f, 0.5f, 2.75f, -1.0f};
  for (int l = 0; l < 5; l++) {
    std::memcpy(&u[l], &br[l], 4);
    float z = 0.9f;
    std::memcpy(&v[l], &z, 4);
  }
  Desc dbr = db; dbr.wrapU = 1; dbr.wrapV = 1;
  writeDesc(0x900, dbr);
  pulseInvalidate();
  runModelCase("bilinear repeat", dbr, false, true, 0x1f, u, v);

  // Exact non-trivial channel blend at the pixel corner: 0.5,0.5 selects
  // four distinct texels with tx=ty=0.5 (v = (h0*32768 + h1*32768) + 2^31).
  for (int l = 0; l < 1; l++) {
    float h = 0.5f;
    std::memcpy(&u[l], &h, 4);
    std::memcpy(&v[l], &h, 4);
  }
  writeDesc(0x900, db);
  pulseInvalidate();
  runModelCase("bilinear exact channel blend", db, false, true, 0x1, u, v);

  // Invalid descriptor (filter 2) faults with code 1.
  Desc bad = d; bad.filter = 2;
  writeDesc(0x900, bad);
  pulseInvalidate();
  Sample badRes = runTmu(false, 0x900, 0x1, u, v);
  check(badRes.fault && badRes.code == 1, "invalid descriptor faults code 1");
  writeDesc(0x900, d);
  pulseInvalidate();

  // Cache behaviour: the same texel twice hits, invalidate forces a miss.
  uint64_t memBefore = memReqs;
  uint32_t hitMask = 0x1;
  float z = 0.0f;
  std::memcpy(&u[0], &z, 4);
  std::memcpy(&v[0], &z, 4);
  (void)runTmu(false, 0x900, hitMask, u, v);
  uint64_t afterFirst = memReqs;
  (void)runTmu(false, 0x900, hitMask, u, v);
  uint64_t afterSecond = memReqs;
  check(afterFirst > memBefore && afterSecond == afterFirst,
        "texture cache hits on a repeat sample");
  check(dut->io_stats_cache_hits > 0, "cache hit counter is non-zero");
  pulseInvalidate();
  (void)runTmu(false, 0x900, hitMask, u, v);
  check(memReqs > afterSecond, "invalidate drops the line (next sample misses)");

  std::printf("tmu-tb summary: cycles=%llu mem=%llu insts=%u tlds=%u "
              "texels=%u bilinear=%u faults=%u hits=%u misses=%u "
              "memReqs=%u\n",
              (unsigned long long)cycles, (unsigned long long)memReqs,
              dut->io_stats_insts, dut->io_stats_tlds, dut->io_stats_texels,
              dut->io_stats_bilinear, dut->io_stats_faults,
              dut->io_stats_cache_hits, dut->io_stats_cache_misses,
              dut->io_stats_cache_memReqs);

  delete dut;
  if (failures) {
    std::printf("FAIL %d check(s)\n", failures);
    return 1;
  }
  std::printf("PASS all tmu checks\n");
  return 0;
}
