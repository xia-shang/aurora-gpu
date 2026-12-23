// Batch 14 X5: deterministic per-CU TextureCache efficiency/bandwidth stress.
//
// Drives the 4 KiB 2-way, 64-line TextureCache through fixed workloads:
//   * hot         : one 8x8 RGBA8 texture (4 lines) touched 64 times
//   * streaming   : 64 distinct lines read once each (cold 4 KiB stream)
//   * conflict    : 33 lines in one 2-way set cycled twice (capacity thrash)
//   * anisotropic : deterministic 8-tap footprint over a 16x16+mall mip set
// Counters and cycles are printed for the documentation evidence table.
#include "VTextureCache.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>

static VTextureCache *dut = nullptr;
static uint64_t cycles = 0;
static uint64_t memReqs = 0;
static int failures = 0;

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

static uint8_t mem[1 << 20];
static std::deque<std::pair<uint64_t, uint64_t>> pending;
static bool respValid = false;
static uint64_t respLine = 0;
static std::array<uint32_t, 16> sampledLine;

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
      dut->io_mem_resp_bits_data[i] = mem32(a);
    }
  }
}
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
static void lookup(uint64_t addr) {
  sendReq(addr);
  (void)recvResp();
}
static void pulseInvalidate() {
  dut->io_invalidate = 1;
  tick();
  dut->io_invalidate = 0;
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
  for (uint32_t i = 0; i < 128; i++) initLine(i * 64ull, 0x1000u + i * 16u);

  struct Phase {
    const char *name;
    uint32_t reqs;
    uint32_t hits;
    uint32_t misses;
    uint64_t fills;
    uint64_t evict;
    uint64_t cycles;
    uint64_t bytes;
  };
  auto snap = [&](const char *name, uint64_t c0, uint64_t m0, uint64_t e0) {
    Phase p{name, dut->io_stats_reqs, dut->io_stats_hits,
            dut->io_stats_misses, memReqs - m0,
            dut->io_stats_evictions - e0, cycles - c0,
            (memReqs - m0) * 64ull};
    return p;
  };
  Phase phases[4];
  int nphases = 0;

  // 1. Hot: one 8x8 RGBA8 texture = 4 64-byte lines, 64 lookups.
  pulseInvalidate();
  uint64_t c0 = cycles, m0 = memReqs, e0 = dut->io_stats_evictions;
  uint32_t r0 = dut->io_stats_reqs, h0 = dut->io_stats_hits,
           x0 = dut->io_stats_misses;
  for (int i = 0; i < 64; i++) lookup((uint64_t)(i % 4) * 64ull);
  Phase hot = snap("hot-8x8", c0, m0, e0);
  hot.reqs = dut->io_stats_reqs - r0;
  hot.hits = dut->io_stats_hits - h0;
  hot.misses = dut->io_stats_misses - x0;
  phases[nphases++] = hot;
  check(hot.misses == 4 && hot.hits == 60 && hot.bytes == 256,
        "hot phase: 4 cold misses + 60 hits, 256 line bytes");

  // 2. Streaming: 64 distinct lines = cold 4 KiB stream.
  pulseInvalidate();
  c0 = cycles; m0 = memReqs; e0 = dut->io_stats_evictions;
  r0 = dut->io_stats_reqs; h0 = dut->io_stats_hits; x0 = dut->io_stats_misses;
  for (uint32_t i = 0; i < 64; i++) lookup(4096ull + i * 64ull);
  Phase stream = snap("stream-64", c0, m0, e0);
  stream.reqs = dut->io_stats_reqs - r0;
  stream.hits = dut->io_stats_hits - h0;
  stream.misses = dut->io_stats_misses - x0;
  phases[nphases++] = stream;
  check(stream.misses == 64 && stream.hits == 0 && stream.bytes == 4096,
        "stream phase: 64 cold misses, 0 hits, 4096 line bytes");

  // 3. Conflict: 33 lines in one 2-way set cycled twice (all miss).
  pulseInvalidate();
  c0 = cycles; m0 = memReqs; e0 = dut->io_stats_evictions;
  r0 = dut->io_stats_reqs; h0 = dut->io_stats_hits; x0 = dut->io_stats_misses;
  for (int round = 0; round < 2; round++)
    for (uint32_t i = 0; i < 33; i++)
      lookup(16384ull + (uint64_t)i * 2048ull);
  Phase conflict = snap("conflict-33-setset", c0, m0, e0);
  conflict.reqs = dut->io_stats_reqs - r0;
  conflict.hits = dut->io_stats_hits - h0;
  conflict.misses = dut->io_stats_misses - x0;
  conflict.evict = dut->io_stats_evictions - e0;
  phases[nphases++] = conflict;
  check(conflict.reqs == 66 && conflict.misses == 64 && conflict.hits == 2 &&
            conflict.fills == 64 && conflict.evict == 62 &&
            conflict.bytes == 4096,
        "conflict phase: 33-line address-aliased working set thrashes");

  // 4. Anisotropic/mip footprint: 64 texels x 8 taps inside a 16-line atlas/mip
  //    footprint (deterministic 512 lookups, 16 cold fills, 496 hits).
  pulseInvalidate();
  c0 = cycles; m0 = memReqs; e0 = dut->io_stats_evictions;
  r0 = dut->io_stats_reqs; h0 = dut->io_stats_hits; x0 = dut->io_stats_misses;
  for (uint32_t t = 0; t < 64; t++)
    for (uint32_t tap = 0; tap < 8; tap++) {
      const uint32_t line = (t + tap) & 15u;
      lookup(32768ull + static_cast<uint64_t>(line) * 64ull);
    }
  Phase aniso = snap("aniso-mip-8tap", c0, m0, e0);
  aniso.reqs = dut->io_stats_reqs - r0;
  aniso.hits = dut->io_stats_hits - h0;
  aniso.misses = dut->io_stats_misses - x0;
  phases[nphases++] = aniso;
  check(aniso.reqs == 512 && aniso.misses == 16 && aniso.hits == 496 &&
            aniso.bytes == 1024,
        "aniso/mip phase: exact 512 lookups with 16 cold lines and 496 hits");

  for (int i = 0; i < nphases; i++) {
    const Phase &p = phases[i];
    std::printf("bandwidth-tb %s: cycles=%llu reqs=%u hits=%u misses=%u "
                "fills=%llu evict=%llu lineBytes=%llu\n",
                p.name, (unsigned long long)p.cycles, p.reqs, p.hits,
                p.misses, (unsigned long long)p.fills,
                (unsigned long long)p.evict, (unsigned long long)p.bytes);
  }
  std::printf("bandwidth-tb summary: cycles=%llu memReqs=%llu "
              "totalLineBytes=%llu\n",
              (unsigned long long)cycles, (unsigned long long)memReqs,
              (unsigned long long)memReqs * 64ull);
  delete dut;
  if (failures) {
    std::printf("FAIL %d check(s)\n", failures);
    return 1;
  }
  std::printf("PASS all bandwidth checks\n");
  return 0;
}
