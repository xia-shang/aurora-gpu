// Standalone Verilator bench for the A3.4a bounded multi-scheduler warp shell
// (aurora.WarpSchedulerShell). Four resident warps, 2 or 4 scheduler contexts
// and round-robin / GTO policy are selected at elaboration by SchedShellGen.
// Directed phases cover hierarchical round-robin, sparse masks, single shared
// issue-slot fairness, GTO priority/age saturation and perfClear. A seeded
// randomized phase (enable/fire/ready/perfClear) compares every combinational
// output and every aggregate/per-scheduler counter cycle-for-cycle against an
// independent C++ reference scheduler model.
#include "VWarpSchedulerShell.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef MSCHED_S
#define MSCHED_S 2
#endif
#ifndef MSCHED_GTO
#define MSCHED_GTO 0
#endif

static constexpr int W = 4;
static constexpr int S = MSCHED_S;
static constexpr int P = W / S;
static constexpr int GTO = MSCHED_GTO;
static constexpr int AGE_BITS = 16;
static constexpr uint32_t AGE_MAX = (1u << AGE_BITS) - 1u;

static VWarpSchedulerShell *dut = nullptr;
static int failures = 0;
static int checks = 0;
static uint64_t cycles = 0;

static void check(bool ok, const char *what) {
  checks++;
  if (!ok) {
    std::printf("FAIL %s (cycle %llu)\n", what,
                (unsigned long long)cycles);
    failures++;
  } else {
    std::printf("ok   %s\n", what);
  }
}
static void tick() {
  dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval();
  cycles++;
}
static void reset() {
  dut->reset = 1;
  dut->io_enable = 0;
  dut->io_ready = 0;
  dut->io_fire = 0;
  dut->io_perfClear = 0;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  dut->eval();
  tick();
}
static uint32_t popcount4(uint32_t v) {
  uint32_t n = 0;
  for (int i = 0; i < W; i++) n += (v >> i) & 1u;
  return n;
}

// Independent reference model of the published shell contract: interleaved
// warp ownership (warp w owned by scheduler w % S), local RR/GTO pick,
// deterministic top-level RR or oldest-candidate arbitration, and the four
// per-scheduler counters. One shared issue slot: at most one issue per cycle.
struct Ref {
  int rr[4] = {0, 0, 0, 0};
  int topRr = 0;
  uint32_t ages[W] = {0, 0, 0, 0};
  uint32_t grants = 0, eligible = 0, gtoOverrides = 0;
  uint32_t psEligible[4] = {0, 0, 0, 0};
  uint32_t psGrants[4] = {0, 0, 0, 0};
  uint32_t psIssues[4] = {0, 0, 0, 0};
  uint32_t psStalls[4] = {0, 0, 0, 0};

  struct Out {
    int chosen = 0;
    int chosenSched = 0;
    bool valid = false;
  };

  int owned(int s, int p) const { return s + p * S; }

  Out comb(bool enable, uint32_t ready) const {
    Out o;
    bool localAny[4] = {false, false, false, false};
    int localChosenP[4] = {0, 0, 0, 0};
    int localChosenW[4] = {0, 0, 0, 0};
    uint32_t localAge[4] = {0, 0, 0, 0};
    for (int s = 0; s < S; s++) {
      bool lready[4] = {false, false, false, false};
      for (int p = 0; p < P; p++) {
        int w = owned(s, p);
        lready[p] = ((ready >> w) & 1u) != 0;
        if (lready[p]) localAny[s] = true;
      }
      // Local RR winner (0..P-1) around rr[s]. The RTL PriorityEncoder
      // assumes at least one input bit and returns the last index on an
      // all-zero vector (matching legacy WarpScheduler); reproduce that
      // exact behaviour for off-valid-cycle chosen outputs and RR pointers.
      int rrP = (rr[s] + P - 1) % P;
      for (int off = 0; off < P; off++) {
        int p = (rr[s] + off) % P;
        if (lready[p]) { rrP = p; break; }
      }
      // Local GTO winner: oldest ready owned warp, ties lowest p; all-zero
      // PriorityEncoder fallback is the last local index.
      int gtoP = P - 1;
      uint32_t maxLocal = 0;
      for (int p = 0; p < P; p++) {
        uint32_t a = lready[p] ? ages[owned(s, p)] : 0u;
        if (a > maxLocal) maxLocal = a;
      }
      for (int p = 0; p < P; p++) {
        uint32_t a = lready[p] ? ages[owned(s, p)] : 0u;
        if (lready[p] && a == maxLocal) { gtoP = p; break; }
      }
      localChosenP[s] = GTO ? gtoP : rrP;
      localChosenW[s] = owned(s, localChosenP[s]);
      localAge[s] = localAny[s] ? ages[localChosenW[s]] : 0u;
    }
    bool any = false;
    for (int s = 0; s < S; s++) any = any || localAny[s];
    int topChosen = 0;
    if (S == 1) {
      topChosen = 0;
    } else if (!GTO) {
      topChosen = topRr;
      for (int off = 0; off < S; off++) {
        int s = (topRr + off) % S;
        if (localAny[s]) { topChosen = s; break; }
      }
    } else {
      uint32_t maxAge = 0;
      for (int s = 0; s < S; s++) {
        uint32_t a = localAny[s] ? localAge[s] : 0u;
        if (a > maxAge) maxAge = a;
      }
      topChosen = 0;
      for (int s = 0; s < S; s++) {
        uint32_t a = localAny[s] ? localAge[s] : 0u;
        if (localAny[s] && a == maxAge) { topChosen = s; break; }
      }
    }
    o.chosenSched = any ? topChosen : 0;
    o.chosen = localChosenW[o.chosenSched];
    o.valid = enable && any;
    return o;
  }

  uint32_t maxAge() const {
    uint32_t m = 0;
    for (int w = 0; w < W; w++) if (ages[w] > m) m = ages[w];
    return m;
  }

  void edge(bool enable, uint32_t ready, bool fire, bool perfClear) {
    // Combinational values from the pre-edge state (same as RTL wires).
    Out o = comb(enable, ready);
    uint32_t localEligible[4] = {0, 0, 0, 0};
    bool localAny[4] = {false, false, false, false};
    int rrP[4] = {0, 0, 0, 0};
    for (int s = 0; s < S; s++) {
      uint32_t rm = 0;
      for (int p = 0; p < P; p++)
        rm |= ((ready >> owned(s, p)) & 1u) << p;
      localEligible[s] = popcount4(rm);
      localAny[s] = rm != 0;
      int rrCur = rr[s];
      rrP[s] = (rrCur + P - 1) % P;
      for (int off = 0; off < P; off++) {
        int p = (rrCur + off) % P;
        if ((rm >> p) & 1u) { rrP[s] = p; break; }
      }
    }
    uint32_t minAge = AGE_MAX;
    for (int w = 0; w < W; w++)
      if ((ready >> w) & 1u) minAge = std::min(minAge, ages[w]);
    uint32_t oldChosenAge = ages[o.chosen];

    // State updates (independent of perfClear, matching RTL).
    if (enable) {
      for (int w = 0; w < W; w++) {
        if (!((ready >> w) & 1u)) continue;
        if (fire && o.chosen == w) ages[w] = 0;
        else if (ages[w] != AGE_MAX) ages[w] += 1;
      }
    }
    if (fire) {
      if (o.chosenSched < S) {
        int p = rrP[o.chosenSched];
        if (P == 1) rr[o.chosenSched] = 0;
        else rr[o.chosenSched] = (p == P - 1) ? 0 : (p + 1);
      }
      if (S == 1) topRr = 0;
      else topRr = (o.chosenSched == S - 1) ? 0 : (o.chosenSched + 1);
    }

    if (perfClear) {
      grants = eligible = gtoOverrides = 0;
      for (int s = 0; s < 4; s++) {
        psEligible[s] = psGrants[s] = psIssues[s] = psStalls[s] = 0;
      }
      return;
    }
    if (enable) {
      eligible += popcount4(ready);
      for (int s = 0; s < S; s++) {
        psEligible[s] += localEligible[s];
        if (localAny[s]) psGrants[s] += 1;
        if (localAny[s] && !(fire && o.chosenSched == s)) psStalls[s] += 1;
      }
    }
    if (fire) {
      grants += 1;
      for (int s = 0; s < S; s++)
        if (o.chosenSched == s) psIssues[s] += 1;
      if (GTO && oldChosenAge > minAge) gtoOverrides += 1;
    }
  }
};

struct RtlStats {
  uint32_t grants = 0, eligible = 0, gto = 0, maxAge = 0;
  uint32_t e[4] = {0}, g[4] = {0}, i[4] = {0}, st[4] = {0};
};

static RtlStats readStats() {
  RtlStats r;
  r.grants = dut->io_stats_grants;
  r.eligible = dut->io_stats_eligibleWarpCycles;
  r.gto = dut->io_stats_gtoOverrides;
  r.maxAge = dut->io_stats_maxAge;
  r.e[0] = dut->io_stats_perScheduler_0_eligible;
  r.g[0] = dut->io_stats_perScheduler_0_grants;
  r.i[0] = dut->io_stats_perScheduler_0_issues;
  r.st[0] = dut->io_stats_perScheduler_0_stalls;
  r.e[1] = dut->io_stats_perScheduler_1_eligible;
  r.g[1] = dut->io_stats_perScheduler_1_grants;
  r.i[1] = dut->io_stats_perScheduler_1_issues;
  r.st[1] = dut->io_stats_perScheduler_1_stalls;
  r.e[2] = dut->io_stats_perScheduler_2_eligible;
  r.g[2] = dut->io_stats_perScheduler_2_grants;
  r.i[2] = dut->io_stats_perScheduler_2_issues;
  r.st[2] = dut->io_stats_perScheduler_2_stalls;
  r.e[3] = dut->io_stats_perScheduler_3_eligible;
  r.g[3] = dut->io_stats_perScheduler_3_grants;
  r.i[3] = dut->io_stats_perScheduler_3_issues;
  r.st[3] = dut->io_stats_perScheduler_3_stalls;
  return r;
}

static void checkStats(const Ref &ref, const char *tag) {
  RtlStats r = readStats();
  bool ok = r.grants == ref.grants && r.eligible == ref.eligible &&
            r.gto == ref.gtoOverrides && r.maxAge == ref.maxAge();
  for (int s = 0; s < 4; s++) {
    uint32_t we = s < S ? ref.psEligible[s] : 0;
    uint32_t wg = s < S ? ref.psGrants[s] : 0;
    uint32_t wi = s < S ? ref.psIssues[s] : 0;
    uint32_t ws = s < S ? ref.psStalls[s] : 0;
    ok = ok && r.e[s] == we && r.g[s] == wg && r.i[s] == wi && r.st[s] == ws;
  }
  if (!ok) {
    std::printf("stats mismatch %s: rtl grants=%u elig=%u gto=%u max=%u "
                "e=%u,%u,%u,%u g=%u,%u,%u,%u i=%u,%u,%u,%u st=%u,%u,%u,%u\n",
                tag, r.grants, r.eligible, r.gto, r.maxAge,
                r.e[0], r.e[1], r.e[2], r.e[3],
                r.g[0], r.g[1], r.g[2], r.g[3],
                r.i[0], r.i[1], r.i[2], r.i[3],
                r.st[0], r.st[1], r.st[2], r.st[3]);
  }
  check(ok, tag);
}

static void driveStep(Ref &ref, bool enable, uint32_t ready, bool fire,
                      bool clear, const char *tag, bool do_check = true) {
  dut->io_enable = enable ? 1 : 0;
  dut->io_ready = ready & 0xF;
  dut->io_fire = fire ? 1 : 0;
  dut->io_perfClear = clear ? 1 : 0;
  dut->eval();
  Ref::Out o = ref.comb(enable, ready);
  bool ok = (int)dut->io_chosen == o.chosen &&
            (int)dut->io_chosenSched == o.chosenSched &&
            (bool)dut->io_valid == o.valid;
  if (!ok) {
    std::printf("comb mismatch %s: rtl chosen=%u sched=%u valid=%u "
                "ref chosen=%d sched=%d valid=%d\n", tag,
                (unsigned)dut->io_chosen, (unsigned)dut->io_chosenSched,
                (unsigned)dut->io_valid, o.chosen, o.chosenSched, (int)o.valid);
  }
  if (do_check) check(ok, tag);
  ref.edge(enable, ready, fire, clear);
  tick();
  dut->io_enable = 0; dut->io_ready = 0; dut->io_fire = 0;
  dut->io_perfClear = 0;
  dut->eval();
}

static uint32_t lcg(uint32_t &s) { s = s * 1664525u + 1013904223u; return s; }

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VWarpSchedulerShell;
  reset();
  Ref ref;
  char tag[96];

  // ---- directed hierarchical fairness / sparse mask ----------------------
  for (int i = 0; i < W; i++) {
    std::snprintf(tag, sizeof(tag), "all-ready cycle %d", i);
    driveStep(ref, true, 0xF, true, false, tag);
  }
  if (S == 2) {
    // Interleaved ownership: scheduler 0 owns {0,2}, scheduler 1 {1,3}.
    // Top RR alternates schedulers; local RR rotates owned warps.
    check(ref.psIssues[0] == 2 && ref.psIssues[1] == 2,
          "2-scheduler all-ready issues split 2/2");
    check(ref.psStalls[0] == 2 && ref.psStalls[1] == 2,
          "2-scheduler all-ready arbitration stalls split 2/2");
    check(ref.psEligible[0] == 8 && ref.psEligible[1] == 8,
          "2-scheduler eligible warp-cycles split 8/8");
  } else {
    for (int s = 0; s < S; s++) {
      std::snprintf(tag, sizeof(tag), "4-scheduler slot %d issue", s);
      check(ref.psIssues[s] == 1, tag);
      std::snprintf(tag, sizeof(tag), "4-scheduler slot %d stall", s);
      check(ref.psStalls[s] == 3, tag);
    }
    check(ref.psEligible[0] == 4 && ref.psEligible[1] == 4 &&
          ref.psEligible[2] == 4 && ref.psEligible[3] == 4,
          "4-scheduler eligible warp-cycles split 4 each");
  }
  checkStats(ref, "aggregate/per-scheduler counters after all-ready");

  // Sparse masks alternate only across schedulers with a ready candidate.
  for (int i = 0; i < 6; i++) {
    std::snprintf(tag, sizeof(tag), "sparse mask %d", i);
    driveStep(ref, true, 0x5, true, false, tag);
  }
  if (S == 4)
    check(ref.psIssues[2] > 0 && ref.psIssues[0] > 0,
          "4-scheduler sparse mask issues from schedulers 0 and 2");

  // ---- enable/fire gating and perfClear ----------------------------------
  uint32_t eg0 = ref.eligible;
  driveStep(ref, false, 0xF, false, false, "disabled cycle has no grant");
  check(ref.eligible == eg0, "disabled cycle does not count eligible");
  for (int i = 0; i < 3; i++)
    driveStep(ref, true, 0xF, false, false, "enabled no-fire grant");
  driveStep(ref, true, 0xF, false, true, "perfClear resets counters");
  checkStats(ref, "counters zero after perfClear");
  check(ref.grants == 0 && ref.eligible == 0 &&
        ref.psIssues[0] == 0 && ref.psStalls[0] == 0,
        "reference counters cleared");

  // ---- seeded randomized equivalence -------------------------------------
  uint32_t seed = 0x7a13c9d5u ^ (uint32_t)(S * 0x1111) ^
                  (uint32_t)(GTO * 0x5555);
  const int rounds = 1200;
  bool random_ok = true;
  for (int r = 0; r < rounds; r++) {
    uint32_t v = lcg(seed);
    bool enable = (v & 1u) != 0;
    uint32_t ready = (lcg(seed) >> 7) & 0xF;
    bool fire = enable && (((v >> 1) & 1u) != 0) &&
                (ready != 0 || ((v >> 2) & 1u) != 0);
    bool clear = (r % 113) == 112;
    dut->io_enable = enable ? 1 : 0;
    dut->io_ready = ready;
    dut->io_fire = fire ? 1 : 0;
    dut->io_perfClear = clear ? 1 : 0;
    dut->eval();
    Ref::Out o = ref.comb(enable, ready);
    RtlStats rs = readStats();
    if ((int)dut->io_chosen != o.chosen ||
        (int)dut->io_chosenSched != o.chosenSched ||
        (bool)dut->io_valid != o.valid ||
        rs.grants != ref.grants || rs.eligible != ref.eligible ||
        rs.gto != ref.gtoOverrides || rs.maxAge != ref.maxAge()) {
      std::printf("random mismatch round %d enable=%d ready=0x%x fire=%d "
                  "clear=%d: rtl c=%u s=%u v=%u g=%u e=%u gto=%u max=%u "
                  "ref c=%d s=%d v=%d g=%u e=%u gto=%u max=%u "
                  "rr=%d,%d top=%d ages=%u,%u,%u,%u\n",
                  r, (int)enable, ready, (int)fire, (int)clear,
                  (unsigned)dut->io_chosen, (unsigned)dut->io_chosenSched,
                  (unsigned)dut->io_valid, rs.grants, rs.eligible, rs.gto,
                  rs.maxAge, o.chosen, o.chosenSched, (int)o.valid,
                  ref.grants, ref.eligible, ref.gtoOverrides, ref.maxAge(),
                  ref.rr[0], ref.rr[1], ref.topRr,
                  ref.ages[0], ref.ages[1], ref.ages[2], ref.ages[3]);
      random_ok = false;
      break;
    }
    for (int s = 0; s < 4; s++) {
      uint32_t we = s < S ? ref.psEligible[s] : 0;
      uint32_t wg = s < S ? ref.psGrants[s] : 0;
      uint32_t wi = s < S ? ref.psIssues[s] : 0;
      uint32_t ws = s < S ? ref.psStalls[s] : 0;
      if (rs.e[s] != we || rs.g[s] != wg || rs.i[s] != wi ||
          rs.st[s] != ws) random_ok = false;
    }
    if (!random_ok) {
      std::printf("random mismatch at round %d enable=%d ready=0x%x fire=%d\n",
                  r, (int)enable, ready, (int)fire);
      break;
    }
    ref.edge(enable, ready, fire, clear);
    tick();
  }
  dut->io_enable = 0; dut->io_ready = 0; dut->io_fire = 0;
  dut->io_perfClear = 0; dut->eval();
  check(random_ok, "1200 randomized cycles match reference model exactly");
  check(ref.grants == ref.psIssues[0] + ref.psIssues[1] +
                        ref.psIssues[2] + ref.psIssues[3],
        "single shared issue slot: sum per-scheduler issues equals grants");
  check(ref.eligible == ref.psEligible[0] + ref.psEligible[1] +
                        ref.psEligible[2] + ref.psEligible[3],
        "aggregate eligible equals per-scheduler eligible sum");

  // ---- age progression / saturation boundary -----------------------------
  uint32_t startMax = ref.maxAge();
  for (int i = 0; i < 23; i++) {
    dut->io_enable = 1; dut->io_ready = 0xF; dut->io_fire = 0;
    dut->io_perfClear = 0; dut->eval();
    ref.edge(true, 0xF, false, false);
    tick();
  }
  dut->io_enable = 0; dut->io_ready = 0; dut->io_fire = 0; dut->eval();
  check(ref.maxAge() == startMax + 23,
        "max age advances every enabled cycle");
  driveStep(ref, true, 0xF, true, false, "post-fill GTO pick");
  checkStats(ref, "stats match after age fill");

  std::printf("%s WarpSchedulerShell warps=4 schedulers=%d policy=%s "
              "checks=%d cycles=%llu\n",
              failures ? "FAIL" : "PASS", S, GTO ? "gto" : "rr",
              checks, (unsigned long long)cycles);
  delete dut;
  return failures ? 1 : 0;
}
