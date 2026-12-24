// Standalone Verilator bench for the A3.4b/A3.4c 64/128-GPR x 64-lane wave64 RF and
// operand-collector policy unit (aurora.RfWaveCollectorUnit).  Checks per-lane
// storage across all 64 lanes, 6/7-bit register addressing with addr % banks
// arbitration, high-register read/write evidence, uniform/R0 bypass, output
// back-pressure, and seeded randomized requests against an independent C++
// scheduler/reference model.
#include "VRfWaveCollectorUnit.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef WAVE_GPRS
#define WAVE_GPRS 64
#endif

static VRfWaveCollectorUnit *dut = nullptr;
static int failures = 0;
static int checks = 0;
static void check(bool ok, const char *what) {
  checks++;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}
static void tick() {
  dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval();
}
static void reset() {
  dut->reset = 1;
  dut->io_wrValid = 0; dut->io_wrData = 0; dut->io_wrAddr = 0;
  dut->io_wrLane = 0; dut->io_wrUni = 0;
  dut->io_in_valid = 0; dut->io_in_bits_warp = 0; dut->io_in_bits_lane = 0;
  dut->io_in_bits_needed = 0; dut->io_out_ready = 0;
#define ZEROADDR(i) dut->io_in_bits_addr_##i = 0
  ZEROADDR(0); ZEROADDR(1); ZEROADDR(2); ZEROADDR(3); ZEROADDR(4);
  ZEROADDR(5); ZEROADDR(6); ZEROADDR(7); ZEROADDR(8);
#undef ZEROADDR
#define ZEROUNI(i) dut->io_in_bits_uni_##i = 0
  ZEROUNI(0); ZEROUNI(1); ZEROUNI(2); ZEROUNI(3); ZEROUNI(4);
  ZEROUNI(5); ZEROUNI(6); ZEROUNI(7); ZEROUNI(8);
#undef ZEROUNI
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  dut->eval();
  tick();
}
static void writeReg(bool uni, uint32_t lane, uint32_t addr, uint32_t val) {
  dut->io_wrValid = 1;
  dut->io_wrUni = uni ? 1 : 0;
  dut->io_wrLane = lane & 63;
  dut->io_wrAddr = addr & (WAVE_GPRS - 1);
  dut->io_wrData = val;
  tick();
  dut->io_wrValid = 0;
  dut->eval();
}
static void setRole(uint32_t needed, const std::array<uint32_t, 9> &addr,
                    const std::array<bool, 9> &uni, uint8_t warp,
                    uint8_t lane) {
  dut->io_in_bits_warp = warp;
  dut->io_in_bits_lane = lane & 63;
  dut->io_in_bits_needed = needed;
#define SETR(i) dut->io_in_bits_addr_##i = addr[i] & (WAVE_GPRS - 1); \
                dut->io_in_bits_uni_##i = uni[i] ? 1 : 0;
  SETR(0) SETR(1) SETR(2) SETR(3) SETR(4) SETR(5) SETR(6) SETR(7) SETR(8)
#undef SETR
}
static uint32_t outVal(int i) {
  switch (i) {
    case 0: return dut->io_out_bits_values_0;
    case 1: return dut->io_out_bits_values_1;
    case 2: return dut->io_out_bits_values_2;
    case 3: return dut->io_out_bits_values_3;
    case 4: return dut->io_out_bits_values_4;
    case 5: return dut->io_out_bits_values_5;
    case 6: return dut->io_out_bits_values_6;
    case 7: return dut->io_out_bits_values_7;
    default: return dut->io_out_bits_values_8;
  }
}
struct State {
  uint32_t reads=0, uniform=0, conflicts=0, conflictCycles=0, collectCycles=0;
  uint32_t entered=0, issued=0, stalls=0, highReads=0, highWrites=0;
};
static State stats() {
  return {dut->io_stats_reads, dut->io_stats_uniformReads,
          dut->io_stats_conflicts, dut->io_stats_conflictCycles,
          dut->io_stats_collectCycles, dut->io_stats_entered,
          dut->io_stats_issued, dut->io_stats_stalls,
          dut->io_stats_highReads, dut->io_stats_highWrites};
}
struct Ref { uint32_t reads=0, uniform=0, conflicts=0, conflictCycles=0,
                    cycles=0, highReads=0; };

// Independent collection-cycle reference for one request: each cycle grants
// the lowest pending role per bank; non-banked roles complete immediately.
// Banked roles map to addr % banks and high registers are addr >= 32.
static Ref refCollect(uint32_t needed, const std::array<uint32_t, 9> &addr,
                      const std::array<bool, 9> &uni, int banks) {
  Ref r;
  uint32_t pending = needed;
  while (pending) {
    int demand[8] = {0};
    bool highGrant[8] = {false};
    uint32_t next = pending;
    bool any = false;
    for (int role = 0; role < 9; role++) {
      if (!(pending & (1u << role))) continue;
      bool banked = !uni[role] && addr[role] != 0;
      if (!banked) {
        r.uniform++;
        next &= ~(1u << role);
        any = true;
      } else {
        int b = addr[role] % banks;
        if (demand[b] == 0) {
          r.reads++;
          if (addr[role] >= 32) r.highReads++;
          highGrant[b] = true;
          next &= ~(1u << role);
          any = true;
        } else {
          r.conflicts++;
        }
        demand[b]++;
      }
    }
    (void)highGrant;
    if (!any) break;
    for (int b = 0; b < banks; b++) if (demand[b] > 1) {
      r.conflictCycles++;
      break;
    }
    r.cycles++;
    pending = next;
  }
  return r;
}

static uint32_t lcg(uint32_t &s) { s = s * 1664525u + 1013904223u; return s; }

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  int banks = 2, entries = 2;
  for (int i = 1; i < argc; i++) {
    if (!std::strcmp(argv[i], "--banks") && i + 1 < argc)
      banks = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--entries") && i + 1 < argc)
      entries = std::atoi(argv[++i]);
  }
  dut = new VRfWaveCollectorUnit;
  reset();

  uint32_t regs[WAVE_GPRS][64] = {};
  uint32_t uregs[16] = {0};
  uint32_t seed = 0x64c0ffeeu;
  // Initialize enough distinct registers to cover low/high/vector windows and
  // 7-bit bank aliases. For 128 GPRs writing all 8,128 registers through the
  // one-word-per-cycle test port dominated runtime; untouched registers stay
  // at their reset zero value (the reference table is zero-initialized too).
  std::vector<int> init_regs;
  if (WAVE_GPRS >= 128) {
    init_regs = {1, 2, 7, 32, 33, 40, 41, 42, 43, 60, 63, 64, 65, 66, 67,
                 68, 72, 73, 74, 75, 78, 80, 112, 113, 116, 120, 124, 125,
                 126, 127};
  } else {
    for (int r = 1; r < WAVE_GPRS; r++) init_regs.push_back(r);
  }
  for (int lane = 0; lane < 64; lane++) {
    for (int r : init_regs) {
      if (r >= WAVE_GPRS) continue;
      regs[lane][r] = (uint32_t)(0x10000000u * (uint32_t)((r % 7) + 1)) ^
                      (uint32_t)(lane * 0x10101u) ^ (uint32_t)(r * 0x10203u);
      writeReg(false, lane, r, regs[lane][r]);
    }
  }
  for (int r = 0; r < 16; r++) {
    uregs[r] = 0xa0000000u + (uint32_t)(r * 0x1111);
    writeReg(true, 0, r, uregs[r]);
  }
  regs[0][0] = 0;
  // R0 is hardwired zero even if written directly.
  writeReg(false, 17, 0, 0xdeadbeef);
  tick();
  State st0 = stats();
  check(st0.highWrites > 0, "high-register writes counted across 64 lanes");

  // ---- directed 6/7-bit high-address bank conflict request ----------------
  std::array<uint32_t, 9> addr = {40, 42, 41, 43, 60, 0, 1, 46, 48};
  if (WAVE_GPRS >= 128) {
    addr = {72, 74, 73, 75, 120, 0, 1, 78, 80};
    uint32_t top = (WAVE_GPRS - 1) & ~1u;
    addr[4] = top;
  }
  std::array<bool, 9> uni = {false, false, false, false, false, false, true,
                             false, false};
  uint32_t needed = 0x1ff;
  uint8_t lane = 63, warp = 3;
  setRole(needed, addr, uni, warp, lane);
  dut->io_in_valid = 1;
  check(dut->io_in_ready == 1, "wave collector accepts request");
  tick();
  dut->io_in_valid = 0;
  dut->eval();
  int guard = 0;
  while (!dut->io_out_valid && guard++ < 64) tick();
  check(dut->io_out_valid == 1, "conflicted high-register request ready");
  check(dut->io_out_bits_warp == warp, "collector preserves warp tag");
  check(dut->io_out_bits_lane == lane, "collector preserves 6-bit lane tag");
  for (int r = 0; r < 9; r++) {
    uint32_t want = 0;
    if (needed & (1u << r)) {
      if (uni[r]) want = uregs[addr[r] & 15];
      else if (addr[r] == 0) want = 0;
      else want = regs[lane][addr[r] & (WAVE_GPRS - 1)];
    }
    char b[64];
    std::snprintf(b, sizeof(b), "directed high role %d captured", r);
    check(outVal(r) == want, b);
  }
  // Hold output under back-pressure; output remains stable.
  tick(); tick();
  check(dut->io_out_valid == 1, "ready output held under back-pressure");
  dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();
  Ref ref = refCollect(needed, addr, uni, banks);
  State st = stats();
  check(st.reads == ref.reads, "directed banked read count");
  check(st.uniform == ref.uniform, "directed uniform/R0 role count");
  check(st.conflicts == ref.conflicts, "directed conflict role count");
  check(st.conflictCycles == ref.conflictCycles, "directed conflict cycles");
  check(st.collectCycles == ref.cycles, "directed collection cycles");
  check(st.highReads == ref.highReads, "directed high-register read count");
  check(st.highReads > 0, "directed high-register evidence nonzero");
  // R0 direct write must not stick.
  std::array<uint32_t, 9> r0a = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::array<bool, 9> r0u = {false, false, false, false, false, false,
                             false, false, false};
  setRole(1u, r0a, r0u, 0, 17);
  dut->io_in_valid = 1;
  tick();
  dut->io_in_valid = 0; dut->eval();
  guard = 0;
  while (!dut->io_out_valid && guard++ < 64) tick();
  check(dut->io_out_valid == 1 && outVal(0) == 0,
        "R0 read stays hardwired zero");
  dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();

  // ---- per-lane distinct storage across all 64 lanes ---------------------
  bool allLanesOk = true;
  for (int l = 0; l < 64; l++) {
    uint32_t top = WAVE_GPRS - 1;
    std::array<uint32_t, 9> a = {40, 41, top - 3, top, 0, 0, 0, 0, 0};
    std::array<bool, 9> u = {false, false, false, false, false, false,
                             false, false, false};
    setRole(0xf, a, u, (uint8_t)(l & 15), (uint8_t)l);
    dut->io_in_valid = 1;
    int wait = 0;
    while (!dut->io_in_ready && wait++ < 100) tick();
    tick(); dut->io_in_valid = 0; dut->eval();
    guard = 0;
    while (!dut->io_out_valid && guard++ < 100) tick();
    if (!dut->io_out_valid || dut->io_out_bits_lane != l ||
        outVal(0) != regs[l][40] || outVal(1) != regs[l][41] ||
        outVal(2) != regs[l][top - 3] || outVal(3) != regs[l][top] ||
        outVal(4) != 0)
      allLanesOk = false;
    dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();
  }
  check(allLanesOk, "64-lane distinct high/low register storage");

  // ---- buffering / back-pressure when at least two entries exist ---------
  if (entries >= 2) {
    uint32_t beforeStalls = stats().stalls;
    for (int q = 0; q < 2; q++) {
      std::array<uint32_t, 9> a = {32, 34, 33, 35, 0, 0, 0, 0, 0};
      std::array<bool, 9> u = {false, false, false, false, false, false,
                               false, false, false};
      setRole(0xf, a, u, (uint8_t)(q + 4), (uint8_t)(q + 10));
      dut->io_in_valid = 1;
      check(dut->io_in_ready == 1, "buffered wave request accepted");
      tick(); dut->io_in_valid = 0; dut->eval();
    }
    setRole(0xf, addr, uni, 9, 33);
    dut->io_in_valid = 1; dut->eval();
    for (int i = 0; i < 3; i++) {
      check(dut->io_in_ready == 0, "full wave collector back-pressures");
      tick();
    }
    check(stats().stalls >= beforeStalls + 3, "wave stall counter moves");
    guard = 0;
    while (!dut->io_out_valid && guard++ < 128) tick();
    check(dut->io_out_valid && dut->io_out_bits_warp == 4 &&
          dut->io_out_bits_lane == 10, "drains allocation-order lane tag");
    dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();
    guard = 0;
    while (!dut->io_in_ready && guard++ < 16) tick();
    tick(); dut->io_in_valid = 0; dut->eval();
    for (int i = 0; i < entries + 2; i++) {
      guard = 0;
      while (!dut->io_out_valid && guard++ < 200) tick();
      if (dut->io_out_valid) {
        dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();
      }
    }
  }

  // ---- seeded randomized high/low role patterns vs reference ------------
  uint32_t rounds = 160;
  uint32_t okRounds = 0;
  for (uint32_t round = 0; round < rounds; round++) {
    int g = 0;
    while (dut->io_out_valid && g++ < 200) {
      dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();
    }
    uint32_t need = (lcg(seed) & 0x1ffu) | 1u;
    std::array<uint32_t, 9> a{};
    std::array<bool, 9> u{};
    for (int r = 0; r < 9; r++) {
      a[r] = lcg(seed) % WAVE_GPRS;
      u[r] = (lcg(seed) & 3u) == 0;
    }
    uint8_t ln = (uint8_t)(lcg(seed) & 63u);
    uint8_t wp = (uint8_t)(lcg(seed) & 15u);
    State s0 = stats();
    setRole(need, a, u, wp, ln);
    dut->io_in_valid = 1;
    int wait = 0;
    while (!dut->io_in_ready && wait++ < 500) tick();
    if (!dut->io_in_ready) { check(false, "random request accepted"); break; }
    tick(); dut->io_in_valid = 0; dut->eval();
    g = 0;
    while (!dut->io_out_valid && g++ < 500) tick();
    if (!dut->io_out_valid) { check(false, "random output ready"); break; }
    bool valsOk = dut->io_out_bits_warp == wp &&
                  dut->io_out_bits_lane == ln;
    for (int r = 0; r < 9; r++) {
      uint32_t v = 0;
      if (need & (1u << r)) {
        if (u[r]) v = uregs[a[r] & 15];
        else if (a[r] == 0) v = 0;
        else v = regs[ln][a[r] & (WAVE_GPRS - 1)];
      }
      if (outVal(r) != v) valsOk = false;
    }
    State s1 = stats();
    Ref rr = refCollect(need, a, u, banks);
    bool statsOk = (s1.reads - s0.reads) == rr.reads &&
      (s1.uniform - s0.uniform) == rr.uniform &&
      (s1.conflicts - s0.conflicts) == rr.conflicts &&
      (s1.conflictCycles - s0.conflictCycles) == rr.conflictCycles &&
      (s1.collectCycles - s0.collectCycles) == rr.cycles &&
      (s1.highReads - s0.highReads) == rr.highReads;
    if (!valsOk || !statsOk) {
      std::printf("random round %u failed: lane=%u need=0x%x vals=%d "
                  "stats=%d (r %u/%u u %u/%u c %u/%u cc %u/%u cyc %u/%u "
                  "hr %u/%u)\n", round, ln, need, valsOk, statsOk,
                  s1.reads - s0.reads, rr.reads,
                  s1.uniform - s0.uniform, rr.uniform,
                  s1.conflicts - s0.conflicts, rr.conflicts,
                  s1.conflictCycles - s0.conflictCycles, rr.conflictCycles,
                  s1.collectCycles - s0.collectCycles, rr.cycles,
                  s1.highReads - s0.highReads, rr.highReads);
      check(false, "random round differential");
      break;
    }
    dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();
    okRounds++;
  }
  check(okRounds == rounds, "160 randomized 64-lane role rounds");
  State fin = stats();
  std::printf("rf_wave: rounds=%u lanes=64 gprs=%d banks=%d entries=%d "
              "reads=%u uniform=%u conflicts=%u conflict_cycles=%u "
              "collect_cycles=%u entered=%u issued=%u stalls=%u "
              "high_reads=%u high_writes=%u\n",
              okRounds, WAVE_GPRS, banks, entries, fin.reads, fin.uniform,
              fin.conflicts,
              fin.conflictCycles, fin.collectCycles, fin.entered, fin.issued,
              fin.stalls, fin.highReads, fin.highWrites);
  if (failures)
    std::printf("FAIL rf_wave (%d failures / %d checks)\n", failures, checks);
  else
    std::printf("PASS rf_wave (%d checks)\n", checks);
  dut->final();
  delete dut;
  return failures ? 1 : 0;
}
