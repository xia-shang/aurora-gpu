// Standalone Verilator bench for the G3.2/G3.1b banked register file and
// operand-collector policy unit (aurora.RfCollectorUnit). Checks directed
// bank-conflict arbitration, uniform/R0 side-path reads, collector buffering
// and back-pressure, evidence counters, and seeded randomized role patterns
// against an independent C++ reference scheduling model.
#include "VRfCollectorUnit.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static VRfCollectorUnit *dut = nullptr;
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
  // The generated model flattens the vectors as scalar ports.
  dut->io_in_bits_addr_0 = 0; dut->io_in_bits_addr_1 = 0;
  dut->io_in_bits_addr_2 = 0; dut->io_in_bits_addr_3 = 0;
  dut->io_in_bits_addr_4 = 0; dut->io_in_bits_addr_5 = 0;
  dut->io_in_bits_addr_6 = 0; dut->io_in_bits_addr_7 = 0;
  dut->io_in_bits_addr_8 = 0;
  dut->io_in_bits_uni_0 = 0; dut->io_in_bits_uni_1 = 0;
  dut->io_in_bits_uni_2 = 0; dut->io_in_bits_uni_3 = 0;
  dut->io_in_bits_uni_4 = 0; dut->io_in_bits_uni_5 = 0;
  dut->io_in_bits_uni_6 = 0; dut->io_in_bits_uni_7 = 0;
  dut->io_in_bits_uni_8 = 0;
  dut->io_wrValid = 0; dut->io_wrData = 0; dut->io_wrAddr = 0;
  dut->io_wrUni = 0; dut->io_in_valid = 0; dut->io_in_bits_warp = 0;
  dut->io_in_bits_needed = 0; dut->io_out_ready = 0;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  dut->eval();
  tick();
}
static void writeReg(bool uni, uint32_t addr, uint32_t val) {
  dut->io_wrValid = 1;
  dut->io_wrUni = uni ? 1 : 0;
  dut->io_wrAddr = addr;
  dut->io_wrData = val;
  tick();
  dut->io_wrValid = 0;
  dut->eval();
}
static void setRole(uint32_t needed, const std::array<uint32_t, 9> &addr,
                    const std::array<bool, 9> &uni, uint8_t warp) {
  dut->io_in_bits_warp = warp;
  dut->io_in_bits_needed = needed;
#define SETR(i) dut->io_in_bits_addr_##i = addr[i]; \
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
  uint32_t entered=0, issued=0, stalls=0;
};
static State stats() {
  return {dut->io_stats_reads, dut->io_stats_uniformReads,
          dut->io_stats_conflicts, dut->io_stats_conflictCycles,
          dut->io_stats_collectCycles, dut->io_stats_entered,
          dut->io_stats_issued, dut->io_stats_stalls};
}
struct Ref { uint32_t reads=0, uniform=0, conflicts=0, conflictCycles=0, cycles=0; };

// Independent collection-cycle reference for one instruction (one request at
// a time): each cycle grants the lowest pending role per bank; non-banked
// roles (uniform/R0) complete immediately.
static Ref refCollect(uint32_t needed, const std::array<uint32_t,9> &addr,
                      const std::array<bool,9> &uni, int banks) {
  Ref r;
  uint32_t pending = needed;
  while (pending) {
    int demand[8] = {0};
    uint32_t next = pending;
    for (int role = 0; role < 9; role++) {
      if (!(pending & (1u << role))) continue;
      bool banked = !uni[role] && addr[role] != 0;
      if (!banked) {
        r.uniform++;
        next &= ~(1u << role);
      } else {
        int b = addr[role] % banks;
        if (demand[b] == 0) {
          r.reads++;
          next &= ~(1u << role);
        } else {
          r.conflicts++;
        }
        demand[b]++;
      }
    }
    if (next != pending && next == 0) {
      // one cycle consumed
    }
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
  dut = new VRfCollectorUnit;
  reset();

  uint32_t regs[32] = {0}, uregs[16] = {0};
  uint32_t seed = 0x51a7c0deu;
  for (int r = 1; r < 32; r++) {
    regs[r] = 0x10000000u * (uint32_t)((r % 7) + 1) ^ (uint32_t)(r * 0x10203);
    writeReg(false, r, regs[r]);
  }
  for (int r = 0; r < 16; r++) {
    uregs[r] = 0xa0000000u + (uint32_t)(r * 0x1111);
    writeReg(true, r, uregs[r]);
  }
  regs[0] = 0;
  // Give the design one idle cycle after register programming.
  tick();

  // ---- directed bank-conflict / uniform / R0 request ---------------------
  std::array<uint32_t,9> addr = {1,3,2,4,6,0,1,0,0};
  std::array<bool,9> uni = {false,false,false,false,false,false,true,false,false};
  uint32_t needed = 0x7f; // roles 0..6
  setRole(needed, addr, uni, 1);
  dut->io_in_valid = 1;
  check(dut->io_in_ready == 1, "first collector request accepted");
  tick();
  dut->io_in_valid = 0;
  dut->eval();
  int guard = 0;
  while (!dut->io_out_valid && guard++ < 64) tick();
  check(dut->io_out_valid == 1, "conflicted request becomes ready");
  check(dut->io_out_bits_warp == 1, "collector preserves warp tag");
  uint32_t want[9] = {regs[1], regs[3], regs[2], regs[4], regs[6], 0,
                      uregs[1], 0, 0};
  for (int r = 0; r < 7; r++) {
    char b[64]; std::snprintf(b, sizeof(b), "directed role %d captured", r);
    check(outVal(r) == want[r], b);
  }
  // Output is held until ready: two extra cycles must not drop it.
  tick(); tick();
  check(dut->io_out_valid == 1, "ready output held under back-pressure");
  dut->io_out_ready = 1;
  tick();
  dut->io_out_ready = 0;
  dut->eval();
  Ref ref = refCollect(needed, addr, uni, banks);
  State st = stats();
  check(st.reads == ref.reads, "directed banked role read count");
  check(st.uniform == ref.uniform, "directed uniform/R0 role read count");
  check(st.conflicts == ref.conflicts, "directed bank-conflict role count");
  check(st.conflictCycles == ref.conflictCycles, "directed conflict-cycle count");
  check(st.collectCycles == ref.cycles, "directed collection-cycle count");
  check(st.entered == 1 && st.issued == 1, "collector entered/issued counts");
  std::printf("directed: reads=%u uniform=%u conflicts=%u conflict_cycles=%u "
              "collect_cycles=%u\n", st.reads, st.uniform, st.conflicts,
              st.conflictCycles, st.collectCycles);

  // ---- buffering / back-pressure when at least two entries exist --------
  if (entries >= 2) {
    State s0 = stats();
    uint32_t beforeStalls = s0.stalls;
    uint8_t warps[2] = {2, 3};
    for (int q = 0; q < 2; q++) {
      std::array<uint32_t,9> a = {1,3,2,4,6,0,1,0,0};
      std::array<bool,9> u = {false,false,false,false,false,false,true,false,false};
      setRole(0x7f, a, u, warps[q]);
      dut->io_in_valid = 1;
      check(dut->io_in_ready == 1, "buffered request accepted");
      tick();
      dut->io_in_valid = 0;
      dut->eval();
    }
    // Both entries are occupied (collecting/ready); a third must stall.
    setRole(0x7f, addr, uni, 4);
    dut->io_in_valid = 1;
    dut->eval();
    for (int i = 0; i < 3; i++) {
      check(dut->io_in_ready == 0, "full collector back-pressures input");
      tick();
    }
    check(stats().stalls >= beforeStalls + 3, "collector stall counter moves");
    // Drain one entry, then the third is accepted.
    guard = 0;
    while (!dut->io_out_valid && guard++ < 64) tick();
    check(dut->io_out_valid == 1, "first buffered output ready");
    check(dut->io_out_bits_warp == 2, "collector drains in allocation order");
    dut->io_out_ready = 1;
    tick();
    dut->io_out_ready = 0;
    dut->eval();
    guard = 0;
    while (!dut->io_in_ready && guard++ < 8) tick();
    check(dut->io_in_ready == 1, "slot free re-enables input");
    tick();
    dut->io_in_valid = 0;
    dut->eval();
    guard = 0;
    while (!dut->io_out_valid && guard++ < 128) tick();
    check(dut->io_out_valid == 1, "second buffered output ready");
    check(dut->io_out_bits_warp == 3 || dut->io_out_bits_warp == 4,
          "remaining buffered warp tag");
    // Drain all remaining outputs.
    for (int i = 0; i < entries + 2; i++) {
      if (dut->io_out_valid) {
        dut->io_out_ready = 1;
        tick();
        dut->io_out_ready = 0;
        dut->eval();
      } else {
        tick();
      }
    }
  }

  // ---- seeded randomized role patterns vs independent reference --------
  uint32_t rounds = 120;
  uint32_t okRounds = 0;
  for (uint32_t round = 0; round < rounds; round++) {
    // Drain any pending output first.
    int g = 0;
    while (dut->io_out_valid && g++ < 128) {
      dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();
    }
    uint32_t need = (lcg(seed) & 0x1ffu) | 1u;
    std::array<uint32_t,9> a{};
    std::array<bool,9> u{};
    for (int r = 0; r < 9; r++) {
      a[r] = lcg(seed) % 32;
      u[r] = (lcg(seed) & 3u) == 0;
    }
    uint8_t wp = (uint8_t)(lcg(seed) & 15u);
    State s0 = stats();
    setRole(need, a, u, wp);
    dut->io_in_valid = 1;
    int wait = 0;
    while (!dut->io_in_ready && wait++ < 500) tick();
    if (!dut->io_in_ready) { check(false, "random request accepted"); break; }
    tick();
    dut->io_in_valid = 0;
    dut->eval();
    g = 0;
    while (!dut->io_out_valid && g++ < 500) tick();
    if (!dut->io_out_valid) { check(false, "random request ready"); break; }
    bool valsOk = dut->io_out_bits_warp == wp;
    for (int r = 0; r < 9; r++) {
      uint32_t v = 0;
      if (need & (1u << r)) {
        if (u[r]) v = uregs[a[r] & 15];
        else if (a[r] == 0) v = 0;
        else v = regs[a[r] & 31];
      }
      if (outVal(r) != v) valsOk = false;
    }
    State s1 = stats();
    Ref rr = refCollect(need, a, u, banks);
    bool statsOk = (s1.reads - s0.reads) == rr.reads &&
      (s1.uniform - s0.uniform) == rr.uniform &&
      (s1.conflicts - s0.conflicts) == rr.conflicts &&
      (s1.conflictCycles - s0.conflictCycles) == rr.conflictCycles &&
      (s1.collectCycles - s0.collectCycles) == rr.cycles;
    if (!valsOk || !statsOk) {
      std::printf("random round %u failed: need=0x%x bank=%d vals=%d stats=%d "
                  "(r %u/%u u %u/%u c %u/%u cc %u/%u cyc %u/%u)\n",
                  round, need, banks, valsOk, statsOk,
                  s1.reads - s0.reads, rr.reads, s1.uniform - s0.uniform,
                  rr.uniform, s1.conflicts - s0.conflicts, rr.conflicts,
                  s1.conflictCycles - s0.conflictCycles, rr.conflictCycles,
                  s1.collectCycles - s0.collectCycles, rr.cycles);
      check(false, "random round differential");
      break;
    }
    dut->io_out_ready = 1; tick(); dut->io_out_ready = 0; dut->eval();
    okRounds++;
  }
  check(okRounds == rounds, "120 randomized role/conflict/collection rounds");
  State fin = stats();
  std::printf("random: rounds=%u reads=%u uniform=%u conflicts=%u "
              "conflict_cycles=%u collect_cycles=%u entered=%u issued=%u "
              "stalls=%u\n", okRounds, fin.reads, fin.uniform, fin.conflicts,
              fin.conflictCycles, fin.collectCycles, fin.entered, fin.issued,
              fin.stalls);
  if (failures)
    std::printf("FAIL rf_bank_collector (%d failures / %d checks)\n",
                failures, checks);
  else
    std::printf("PASS rf_bank_collector (%d checks)\n", checks);
  dut->final();
  delete dut;
  return failures ? 1 : 0;
}
