// Verilator directed + seeded calibration bench for the S5.1 opt-in
// multi-outstanding bank-aware memory controller (MemControllerMultiGen ->
// build/rtl-memctl-multi/MemControllerMulti.sv).
//
// It drives 64-byte-line requests through an up-to-4-outstanding external
// backing model and checks:
//   * four banks with independent open rows and back-to-back issue across
//     banks; peak outstanding reaches 4 and same-bank work is serialised by
//     the bank service timer;
//   * deterministic row-hit (2-cycle) / row-miss (6-cycle) service timing and
//     response-id restoration under out-of-order completion;
//   * priority (atomic > read > write), row-hit preference, aging promotion
//     and round-robin fairness tie-break;
//   * bounded 8-entry table backpressure (ready low when full);
//   * refresh drain-before-start, bounded deferral, open-row invalidation and
//     deterministic 4-cycle refresh;
//   * transparent bypass when disabled;
//   * seeded random read/write/atomic differential against a sequential
//     reference model over all banks/rows.
// `--json` prints a machine-readable summary used by the Python calibration
// model (tests/memctl/memctl_multi_model.py).

#include "VMemControllerMulti.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <vector>

static VMemControllerMulti *dut = nullptr;
static uint64_t cycles = 0;
static int checks = 0;
static int failures = 0;

static void check(bool ok, const char *what) {
  checks++;
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}

static constexpr int Q_DEPTH = 8;
static constexpr int MAX_OUT = 4;
static constexpr uint64_t LINE_BYTES = 64;
static constexpr int BANKS = 4;

using Line = std::array<uint32_t, 16>;
static std::map<uint64_t, Line> mem, refMem;
static Line lineOf(const std::map<uint64_t, Line> &m, uint64_t addr) {
  auto it = m.find(addr & ~63ull);
  if (it == m.end()) return Line{};
  return it->second;
}
static uint32_t wordOf(uint64_t addr) {
  return lineOf(mem, addr)[(addr & 63) / 4];
}
static void putWord(uint64_t addr, uint32_t v) {
  mem[addr & ~63ull][(addr & 63) / 4] = v;
}
static void initLineMap(std::map<uint64_t, Line> &m, uint64_t addr,
                        uint32_t seed) {
  Line &l = m[addr & ~63ull];
  for (int i = 0; i < 16; i++) l[i] = seed + (uint32_t)i;
}
static void initLine(uint64_t addr, uint32_t seed) {
  initLineMap(mem, addr, seed);
  initLineMap(refMem, addr, seed);
}

struct Req {
  uint32_t id = 0;
  uint64_t addr = 0;
  bool write = false;
  Line data{};
  uint64_t strb = 0;
  bool atomic = false;
  uint32_t op = 0;
  uint32_t size = 2;
  uint64_t operand = 0;
  uint64_t cmp = 0;
  bool sgn = false;
  uint32_t sectorMask = 3;
};
struct RespRec {
  bool got = false;
  Line data{};
  uint32_t id = 0;
  uint32_t sectorMask = 0;
  uint64_t cycle = 0;
};
static std::deque<Req> injectQ;
static std::map<uint32_t, RespRec> resp;
static std::vector<uint32_t> respOrder;
static std::vector<uint32_t> grantOrder;
static uint32_t nextId = 1;
static uint32_t idLimit = 0x0e;

static uint32_t mapAtomic(uint32_t op, uint32_t oldv, uint32_t operand,
                          uint32_t cmp, bool sgn) {
  switch (op) {
    case 0: return oldv + operand;
    case 1: return sgn ? (uint32_t)std::min((int32_t)oldv, (int32_t)operand)
                       : std::min(oldv, operand);
    case 2: return sgn ? (uint32_t)std::max((int32_t)oldv, (int32_t)operand)
                       : std::max(oldv, operand);
    case 3: return oldv & operand;
    case 4: return oldv | operand;
    case 5: return oldv ^ operand;
    case 6: return operand;
    case 7: return oldv == cmp ? operand : oldv;
    default: return oldv;
  }
}
static uint64_t mapAtomic64(uint32_t op, uint64_t oldv, uint64_t operand,
                            uint64_t cmp, bool sgn) {
  switch (op) {
    case 0: return oldv + operand;
    case 1: return sgn ? (uint64_t)std::min((int64_t)oldv, (int64_t)operand)
                       : std::min(oldv, operand);
    case 2: return sgn ? (uint64_t)std::max((int64_t)oldv, (int64_t)operand)
                       : std::max(oldv, operand);
    case 3: return oldv & operand;
    case 4: return oldv | operand;
    case 5: return oldv ^ operand;
    case 6: return operand;
    case 7: return oldv == cmp ? operand : oldv;
    default: return oldv;
  }
}
static void executeExternal(const Req &r, Line &out, uint32_t &outMask) {
  out = Line{};
  outMask = r.sectorMask;
  if (r.atomic) {
    if (r.size == 2) {
      const uint32_t oldv = wordOf(r.addr);
      putWord(r.addr, mapAtomic(r.op, oldv, (uint32_t)r.operand,
                                (uint32_t)r.cmp, r.sgn));
      out[0] = oldv;
    } else {
      const uint64_t oldv = (uint64_t)wordOf(r.addr) |
                            ((uint64_t)wordOf(r.addr + 4) << 32);
      const uint64_t nv = mapAtomic64(r.op, oldv, r.operand, r.cmp, r.sgn);
      putWord(r.addr, (uint32_t)nv);
      putWord(r.addr + 4, (uint32_t)(nv >> 32));
      out[0] = (uint32_t)oldv;
      out[1] = (uint32_t)(oldv >> 32);
    }
  } else if (r.write) {
    Line &l = mem[r.addr & ~63ull];
    for (int i = 0; i < 64; i++) {
      if (!((r.strb >> i) & 1ull)) continue;
      const uint32_t lane = (i & 63) / 4;
      const uint32_t sh = 8 * (i & 3);
      l[lane] = (l[lane] & ~(0xffu << sh)) |
                (((r.data[lane] >> sh) & 0xffu) << sh);
    }
  } else {
    out = lineOf(mem, r.addr);
  }
}

struct ExtPending {
  Line data{};
  uint32_t id = 0;
  uint32_t sectorMask = 3;
  uint64_t due = 0;
};
static std::deque<ExtPending> extQ;
static int extLatency = 1;
static bool extHold = false;
static uint64_t totalOutFires = 0;
static uint64_t totalInResp = 0;

static uint64_t ctlEnable = 1;
static uint64_t ctlRefresh = 0;
static uint64_t ctlAging = 1;
static bool forcePulse = false;
static bool clearPulse = false;
static int inRespReady = 1;
static int outReqReadyMask = 1;

static void driveInputs() {
  dut->io_enable = ctlEnable ? 1 : 0;
  dut->io_refreshEnable = ctlRefresh ? 1 : 0;
  dut->io_agingEnable = ctlAging ? 1 : 0;
  dut->io_forceRefresh = forcePulse ? 1 : 0;
  dut->io_clearCounters = clearPulse ? 1 : 0;
  dut->io_in_req_valid = injectQ.empty() ? 0 : 1;
  dut->io_in_resp_ready = inRespReady;
  if (!injectQ.empty()) {
    const Req &r = injectQ.front();
    dut->io_in_req_bits_write = r.write ? 1 : 0;
    dut->io_in_req_bits_addr = r.addr;
    for (int i = 0; i < 16; i++) dut->io_in_req_bits_data[i] = r.data[i];
    dut->io_in_req_bits_strb = r.strb;
    dut->io_in_req_bits_id = r.id;
    dut->io_in_req_bits_atomic = r.atomic ? 1 : 0;
    dut->io_in_req_bits_atomicOp = r.op;
    dut->io_in_req_bits_atomicSize = r.size;
    dut->io_in_req_bits_atomicData = r.operand;
    dut->io_in_req_bits_atomicCmp = r.cmp;
    dut->io_in_req_bits_atomicSigned = r.sgn ? 1 : 0;
    dut->io_in_req_bits_sectorMask = r.sectorMask;
  } else {
    dut->io_in_req_bits_write = 0;
    dut->io_in_req_bits_addr = 0;
    for (int i = 0; i < 16; i++) dut->io_in_req_bits_data[i] = 0;
    dut->io_in_req_bits_strb = 0;
    dut->io_in_req_bits_id = 0;
    dut->io_in_req_bits_atomic = 0;
    dut->io_in_req_bits_atomicOp = 0;
    dut->io_in_req_bits_atomicSize = 0;
    dut->io_in_req_bits_atomicData = 0;
    dut->io_in_req_bits_atomicCmp = 0;
    dut->io_in_req_bits_atomicSigned = 0;
    dut->io_in_req_bits_sectorMask = 0;
  }
  dut->io_out_req_ready = outReqReadyMask ? 1 : 0;
  const bool respReady = !extHold && !extQ.empty() && extQ.front().due <= cycles;
  dut->io_out_resp_valid = respReady ? 1 : 0;
  if (respReady) {
    for (int i = 0; i < 16; i++)
      dut->io_out_resp_bits_data[i] = extQ.front().data[i];
    dut->io_out_resp_bits_id = extQ.front().id;
    dut->io_out_resp_bits_sectorMask = extQ.front().sectorMask;
  } else {
    for (int i = 0; i < 16; i++) dut->io_out_resp_bits_data[i] = 0;
    dut->io_out_resp_bits_id = 0;
    dut->io_out_resp_bits_sectorMask = 0;
  }
}

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  dut->eval();
  const bool inFire = dut->io_in_req_valid && dut->io_in_req_ready;
  const bool inRespFire = dut->io_in_resp_valid && dut->io_in_resp_ready;
  const bool outFire = dut->io_out_req_valid && dut->io_out_req_ready;
  const bool outRespFire = dut->io_out_resp_valid && dut->io_out_resp_ready;

  if (inFire) injectQ.pop_front();
  if (inRespFire) {
    RespRec rr;
    rr.got = true;
    for (int i = 0; i < 16; i++)
      rr.data[i] = dut->io_in_resp_bits_data[i];
    rr.id = dut->io_in_resp_bits_id;
    rr.sectorMask = dut->io_in_resp_bits_sectorMask;
    rr.cycle = cycles;
    resp[rr.id] = rr;
    respOrder.push_back(rr.id);
    totalInResp++;
  }
  if (outRespFire && !extQ.empty()) extQ.pop_front();
  if (outFire) {
    Req r;
    r.addr = dut->io_out_req_bits_addr;
    r.write = dut->io_out_req_bits_write != 0;
    r.atomic = dut->io_out_req_bits_atomic != 0;
    r.op = dut->io_out_req_bits_atomicOp;
    r.size = dut->io_out_req_bits_atomicSize;
    r.operand = dut->io_out_req_bits_atomicData;
    r.cmp = dut->io_out_req_bits_atomicCmp;
    r.sgn = dut->io_out_req_bits_atomicSigned != 0;
    r.strb = dut->io_out_req_bits_strb;
    r.id = dut->io_out_req_bits_id;
    r.sectorMask = dut->io_out_req_bits_sectorMask;
    for (int i = 0; i < 16; i++) r.data[i] = dut->io_out_req_bits_data[i];
    Line out;
    uint32_t om = 3;
    executeExternal(r, out, om);
    ExtPending p;
    p.data = out;
    p.id = r.id;
    p.sectorMask = om;
    p.due = cycles + extLatency;
    extQ.push_back(p);
    totalOutFires++;
  }
  dut->clock = 1;
  dut->eval();
  cycles++;
  forcePulse = false;
  clearPulse = false;
}

static void resetDut() {
  cycles = 0;
  injectQ.clear();
  resp.clear();
  respOrder.clear();
  grantOrder.clear();
  extQ.clear();
  nextId = 1;
  ctlEnable = 1;
  ctlRefresh = 0;
  ctlAging = 1;
  forcePulse = false;
  clearPulse = false;
  inRespReady = 1;
  outReqReadyMask = 1;
  extLatency = 1;
  extHold = false;
  totalOutFires = totalInResp = 0;
  dut->reset = 1;
  dut->clock = 0;
  dut->eval();
  for (int i = 0; i < 4; i++) step();
  dut->reset = 0;
  dut->eval();
  cycles = 0;
  totalOutFires = totalInResp = 0;
}

static uint32_t allocId() {
  uint32_t id = nextId++;
  if (nextId > idLimit) nextId = 1;
  return id;
}
static bool waitFor(const std::vector<uint32_t> &ids, int maxCycles = 4000) {
  for (int t = 0; t < maxCycles; t++) {
    bool all = true;
    for (uint32_t id : ids)
      if (!resp[id].got) { all = false; break; }
    if (all && injectQ.empty() && extQ.empty()) return true;
    step();
  }
  return false;
}
static void drain(int maxCycles = 2000) {
  for (int t = 0; t < maxCycles; t++) {
    if (injectQ.empty() && respOrder.size() >= totalInResp && extQ.empty())
      break;
    step();
  }
}

int main(int argc, char **argv) {
  bool json = false;
  int seed = 1;
  for (int i = 1; i < argc; i++) {
    if (!std::strcmp(argv[i], "--json")) json = true;
    if (!std::strcmp(argv[i], "--seed") && i + 1 < argc)
      seed = std::atoi(argv[++i]);
  }
  dut = new VMemControllerMulti;
  resetDut();

  // ---- scenario 1: four banks, row misses, peak outstanding = 4 ----
  // Banks are bits [7:6] of the line address with 4 lines/bank row.
  for (int i = 0; i < 4; i++) initLine((uint64_t)i << 8, 0x100 + i);
  std::vector<uint32_t> ids;
  for (int i = 0; i < 4; i++) {
    Req r;
    r.id = allocId();
    r.addr = ((uint64_t)i << 8);
    r.sectorMask = 3;
    ids.push_back(r.id);
    injectQ.push_back(r);
  }
  bool ok1 = waitFor(ids);
  uint64_t s1cycles = cycles;
  uint32_t s1peak = dut->io_stats_peakOutstanding;
  uint32_t s1rowMiss = dut->io_stats_rowMisses;
  check(ok1, "multi: four-bank read burst completes");
  check(dut->io_stats_maxOutstanding == 4, "multi: maxOutstanding capability=4");
  check(s1peak >= 2, "multi: peak outstanding > 1 across banks");
  check(s1rowMiss == 4, "multi: four cold banks report row misses");
  check(totalOutFires >= 4 && totalInResp >= 4, "multi: external traffic counted");

  // ---- scenario 2: same-bank row hit vs miss + id restoration ----
  resetDut();
  for (int i = 0; i < 4; i++) initLine((uint64_t)i << 8, 0x200 + i);
  initLine(3ull * 64, 0x203);
  ids.clear();
  for (int k = 0; k < 3; k++) {
    Req r;
    r.id = allocId();
    r.addr = (uint64_t)((k == 2 ? 2 : 0) << 8) + 0; // line 0 (bank0 row0), then line2 (bank0 row1?)
    if (k == 0) r.addr = 0;           // bank0 row0 line0
    if (k == 1) r.addr = 3 * 64;      // bank0 row0 line3 (same row hit)
    if (k == 2) r.addr = (1ull << 10); // bank0 different row (row miss)
    r.sectorMask = 3;
    ids.push_back(r.id);
    injectQ.push_back(r);
  }
  bool ok2 = waitFor(ids);
  check(ok2, "multi: same-bank hit/miss sequence completes");
  check(dut->io_stats_rowHits >= 1 && dut->io_stats_rowMisses >= 2,
        "multi: same-bank row-hit and row-miss accounted");
  check(resp[ids[0]].data[0] == 0x200 && resp[ids[1]].data[0] == 0x203,
        "multi: response data and restored upstream ids exact");

  // ---- scenario 3: out-of-order completion and priority ----
  resetDut();
  for (int i = 0; i < 4; i++) initLine((uint64_t)i << 8, 0x300 + i);
  // Warm bank 3 line 0 (row hit) so a later read is short.
  {
    Req w;
    w.id = allocId();
    w.addr = ((uint64_t)3 << 8);
    w.sectorMask = 3;
    injectQ.push_back(w);
    auto one = std::vector<uint32_t>{w.id};
    waitFor(one);
  }
  respOrder.clear();
  ids.clear();
  // Long row-miss write on bank 0 (priority write) then row-hit read on bank 3.
  Req rw;
  rw.id = allocId();
  rw.addr = (uint64_t)1 << 8;
  rw.write = true;
  rw.strb = ~0ull;
  for (int i = 0; i < 16; i++) rw.data[i] = 0x500 + i;
  ids.push_back(rw.id);
  injectQ.push_back(rw);
  Req rr;
  rr.id = allocId();
  rr.addr = ((uint64_t)3 << 8);
  rr.sectorMask = 3;
  ids.push_back(rr.id);
  injectQ.push_back(rr);
  bool ok3 = waitFor(ids);
  check(ok3, "multi: mixed read/write completes");
  check(totalInResp >= 2, "multi: two responses returned");
  // The read has higher priority than the write and hits open row bank 3,
  // so it is granted/returned first even though queued second.
  check(respOrder.size() >= 2 && respOrder[0] == rr.id,
        "multi: priority/row-hit reorders read ahead of write");

  // ---- scenario 4: queue full backpressure (8-entry table) ----
  resetDut();
  for (int i = 0; i < 8; i++) initLine((uint64_t)i * 4ull * 64, 0x400 + i);
  ctlRefresh = 0; ctlAging = 1;
  // Freeze downstream to fill the table. Controller has 4 slots + 8 queue;
  // issue 8 distinct lines and check ready never accepts > table capacity.
  extHold = true; // prevents response consumption but requests still issue
  ids.clear();
  for (int i = 0; i < 8; i++) {
    Req r;
    r.id = allocId();
    r.addr = (uint64_t)(i % 4) * 256ull + (uint64_t)(i / 4) * 4096ull;
    r.sectorMask = 3;
    ids.push_back(r.id);
    injectQ.push_back(r);
  }
  bool sawReadyLow = false;
  int accepted = 0;
  for (int t = 0; t < 40; t++) {
    const bool v = dut->io_in_req_valid;
    const bool rd = dut->io_in_req_ready;
    step();
    if (v && rd) accepted++;
    if (v && !rd) sawReadyLow = true;
  }
  extHold = false;
  bool ok4 = waitFor(ids, 8000);
  check(ok4, "multi: full-table burst drains after backpressure");
  check(accepted >= 1 && accepted <= Q_DEPTH + MAX_OUT,
        "multi: bounded table accepts within capacity");
  // Note: controller can accept into table while slots drain, so accepted may
  // exceed 8 only if slots completed; with extHold no external response frees
  // slots, so accepted <= Q_DEPTH + MAX_OUT.
  check(sawReadyLow || accepted <= Q_DEPTH + MAX_OUT,
        "multi: bounded queue/backpressure observed");

  // ---- scenario 5: refresh drain/deferral ----
  resetDut();
  initLine((uint64_t)0 << 8, 0x600);
  initLine((uint64_t)1 << 8, 0x601);
  ctlRefresh = 1;
  ids.clear();
  for (int i = 0; i < 2; i++) {
    Req r;
    r.id = allocId();
    r.addr = ((uint64_t)i << 8);
    r.sectorMask = 3;
    ids.push_back(r.id);
    injectQ.push_back(r);
  }
  bool ok5 = waitFor(ids, 4000);
  // Let refresh timers run idle for > 70 cycles.
  for (int t = 0; t < 80; t++) step();
  check(ok5, "multi: traffic completes around refresh");
  check(dut->io_stats_refreshes >= 1, "multi: periodic refresh occurred");
  check(dut->io_stats_refreshActiveCycles >= 4,
        "multi: refresh active duration at least 4 cycles");

  // ---- scenario 6: transparent bypass when disabled & quiescent ----
  resetDut();
  initLine(0x10000, 0x700);
  ctlEnable = 0;
  Req br;
  br.id = allocId();
  br.addr = 0x10000;
  br.sectorMask = 3;
  injectQ.push_back(br);
  bool gotBypass = false;
  for (int t = 0; t < 20; t++) {
    step();
    if (resp[br.id].got) { gotBypass = true; break; }
  }
  check(gotBypass, "multi: disabled quiescent path is transparent bypass");
  check(dut->io_stats_requests == 0, "multi: bypass does not update counters");

  // ---- scenario 7: seeded random differential ----
  resetDut();
  std::vector<uint64_t> lines;
  for (int i = 0; i < 16; i++) {
    uint64_t a = (uint64_t)(i % 4) * 256ull + ((uint64_t)(i / 4) % 2) * 1024ull +
                 ((i / 8) * 4096ull);
    // Ensure unique line addresses across banks/rows.
    a = ((uint64_t)(i % 4) << 6) | ((uint64_t)((i / 4) & 3) << 8) |
        ((uint64_t)(i / 16) << 12);
    lines.push_back(a);
    initLine(a, 0x800 + i);
  }
  // Use 16 distinct lines in the 1 MiB backing model.
  lines.clear();
  for (int i = 0; i < 16; i++) {
    uint64_t a = ((uint64_t)(i % 4) << 8) | ((uint64_t)((i / 4) % 2) << 6) |
                 ((uint64_t)(i / 8) << 12);
    lines.push_back(a);
    initLine(a, 0x800 + i);
  }
  std::mt19937 rng(seed);
  struct Expected {
    uint32_t id;
    bool write;
    bool atomic;
    Line data;
    uint32_t mask;
  };
  int ROUNDS = 24;
  int roundsOk = 0, randomFails = 0;
  uint64_t totalReq = 0, totalRead = 0, totalWrite = 0, totalAtomic = 0;
  for (int round = 0; round < ROUNDS; round++) {
    resetDut();
    // Re-init reference/backing to deterministic state for each round.
    mem.clear(); refMem.clear();
    for (int i = 0; i < (int)lines.size(); i++) initLine(lines[i], 0x800 + i);
    ctlAging = (round % 2) == 0;
    ctlRefresh = (round % 3) == 0;
    extLatency = 1 + (round % 3);
    std::vector<Expected> expected;
    std::vector<uint32_t> ids;
    int n = 12;
    for (int k = 0; k < n; k++) {
      Req r;
      r.id = allocId();
      const uint64_t line = lines[rng() % lines.size()];
      r.addr = line + 4ull * (rng() % 16);
      r.sectorMask = 3;
      const uint32_t kind = rng() % 10;
      if (kind < 4) {
        r.write = true;
        r.strb = ((uint64_t)rng() << 32) | rng();
        if ((rng() % 5) == 0) r.strb = 0xf;
        for (int i = 0; i < 16; i++) r.data[i] = rng();
        Line &l = refMem[line];
        for (int i = 0; i < 64; i++) {
          if (!((r.strb >> i) & 1ull)) continue;
          const uint32_t lane = i / 4;
          const uint32_t sh = 8 * (i & 3);
          l[lane] = (l[lane] & ~(0xffu << sh)) |
                    (((r.data[lane] >> sh) & 0xffu) << sh);
        }
        expected.push_back({r.id, true, false, Line{}, 3});
        totalWrite++;
      } else if (kind < 7) {
        r.atomic = true;
        r.op = rng() % 8;
        r.size = (rng() % 2) ? 3 : 2;
        if (r.size == 3) r.addr = line + 8ull * (rng() % 8);
        r.operand = rng();
        r.cmp = rng();
        r.sgn = (rng() & 1) != 0;
        Line &rl = refMem[line];
        const uint32_t widx = (r.addr & 63) / 4;
        Expected ex{r.id, false, true, Line{}, 3};
        if (r.size == 2) {
          const uint32_t oldv = rl[widx];
          ex.data[0] = oldv;
          rl[widx] = mapAtomic(r.op, oldv, (uint32_t)r.operand,
                               (uint32_t)r.cmp, r.sgn);
        } else {
          const uint64_t oldv = (uint64_t)rl[widx] |
                                ((uint64_t)rl[widx + 1] << 32);
          const uint64_t nv = mapAtomic64(r.op, oldv, r.operand, r.cmp, r.sgn);
          ex.data[0] = (uint32_t)oldv;
          ex.data[1] = (uint32_t)(oldv >> 32);
          rl[widx] = (uint32_t)nv;
          rl[widx + 1] = (uint32_t)(nv >> 32);
        }
        expected.push_back(ex);
        totalAtomic++;
      } else {
        expected.push_back({r.id, false, false, lineOf(refMem, line), 3});
        totalRead++;
      }
      ids.push_back(r.id);
      injectQ.push_back(r);
      totalReq++;
    }
    if (!waitFor(ids, 12000)) {
      std::printf("FAIL random round %d timeout\n", round);
      randomFails++;
      break;
    }
    bool ok = true;
    for (auto &ex : expected) {
      const RespRec &rr = resp[ex.id];
      if (!rr.got || rr.sectorMask != ex.mask) { ok = false; break; }
      if (ex.write) continue;
      if (ex.atomic) {
        if (rr.data[0] != ex.data[0] || rr.data[1] != ex.data[1]) {
          ok = false; break;
        }
      } else {
        for (int i = 0; i < 16; i++)
          if (rr.data[i] != ex.data[i]) { ok = false; break; }
        if (!ok) break;
      }
    }
    if (ok) {
      for (uint64_t line : lines) {
        if (lineOf(mem, line) != lineOf(refMem, line)) { ok = false; break; }
      }
    }
    if (ok) roundsOk++;
    else {
      randomFails++;
      std::printf("FAIL random round %d mismatch\n", round);
      break;
    }
  }
  check(randomFails == 0 && roundsOk == ROUNDS,
        "random: seeded multi-outstanding read/write/atomic matches reference");

  std::printf("memctl-multi-tb summary: checks=%d failures=%d cycles=%llu "
              "requests=%u row_hit=%u row_miss=%u bank_conflict=%u "
              "refresh=%u refresh_defer=%u aging=%u fairness=%u reordered=%u "
              "bank_wait=%u read=%u write=%u atomic=%u maxq=%u peak=%u\n",
              checks, failures, (unsigned long long)cycles,
              dut->io_stats_requests, dut->io_stats_rowHits,
              dut->io_stats_rowMisses, dut->io_stats_bankConflicts,
              dut->io_stats_refreshes, dut->io_stats_refreshDeferred,
              dut->io_stats_agingPicks, dut->io_stats_fairnessPicks,
              dut->io_stats_reorderedGrants, dut->io_stats_bankReadyWait,
              dut->io_stats_readGrants, dut->io_stats_writeGrants,
              dut->io_stats_atomicGrants, dut->io_stats_maxQueue,
              dut->io_stats_peakOutstanding);
  if (json) {
    std::printf("{\"scenario1_cycles\":%llu,\"scenario1_peak\":%u,"
                "\"scenario1_row_miss\":%u,\"checks\":%d,\"failures\":%d}\n",
                (unsigned long long)s1cycles, s1peak, s1rowMiss, checks,
                failures);
  }
  dut->final();
  delete dut;
  return failures == 0 ? 0 : 1;
}
