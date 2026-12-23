// H1: bounded ATS/PRI race, timeout/retry, stale/duplicate/late-response and
// per-VMID invalidation closure bench (AtsPriGen -> AtsPri.sv).
//
// The bench complements tb_atspr.cpp with race-oriented checks against the
// same clean-room AtsPri RTL contract:
//   * ordered response FIFO with no duplicate/late emission after retire;
//   * response hold/backpressure stability and timeout/retry/terminal paths;
//   * unsupported unordered response forms (form 1..3) rejected loudly;
//   * per-VMID invalidation pulses with exact VMID tag and FIFO ordering;
//   * global-before-non-global stale epoch suppression and duplicate-ack
//     immunity;
//   * startBlock/invBusy drain/fence behavior, IRQ pending/W1C evidence.

#include "VAtsPri.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static VAtsPri *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static int checks = 0;

static bool prgReady = true;
static bool invBusy = false;
static bool startBlock = false;
static bool manualAck = false;
static bool autoAck = true;
static bool holdActive = false;
static int ackCountdown = -1;

struct PrgResp {
  uint64_t cycle;
  uint32_t seq, asid, vmid, pages, access, perm, code;
  uint64_t va;
};
struct InvPulse {
  uint64_t cycle;
  int scope;
  uint32_t asid, vmid, pages;
  uint64_t va;
};
static std::vector<PrgResp> resps;
static std::vector<InvPulse> pulses;
static bool irqSample = false;
static bool busySample = false;
static bool invActiveSample = false;
static bool lastPrgValid = false;
static uint64_t lastPrgStableSig = 0;
static bool prgStableBroken = false;
static bool trackPrgStability = false;

static void check(bool cond, const char *what) {
  checks++;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s (cycle %llu)\n", what,
                 (unsigned long long)cycles);
    failures++;
  }
}

static uint32_t readReg(int idx) {
  dut->io_hostWr = 0;
  dut->io_hostAddr = idx & 0x1f;
  dut->clock = 0;
  dut->eval();
  return dut->io_hostRdata;
}

static uint64_t prgSig() {
  return (uint64_t)(dut->io_prgBits_seq & 0xff) |
         ((uint64_t)(dut->io_prgBits_asid & 0x1ff) << 8) |
         ((uint64_t)(dut->io_prgBits_vmid & 0xff) << 17) |
         ((uint64_t)(dut->io_prgBits_pages & 0xff) << 25);
}

static void tick() {
  dut->clock = 0;
  dut->io_prgReady = prgReady ? 1 : 0;
  dut->io_invBusy = invBusy ? 1 : 0;
  dut->io_startBlock = startBlock ? 1 : 0;
  dut->io_invAck = (manualAck || (autoAck && ackCountdown == 0)) ? 1 : 0;
  dut->io_xlateReqReady = 0;
  dut->io_xlateRespValid = 0;
  dut->io_xlateRespBits_paddr = 0;
  dut->io_xlateRespBits_fault = 0;
  dut->io_xlateRespBits_faultCode = 0;
  dut->io_vaiSatp1 = 0;
  dut->io_vaiCtl = 0;
  dut->eval();

  lastPrgValid = dut->io_prgValid != 0;
  if (trackPrgStability && lastPrgValid) {
    uint64_t sig = prgSig();
    if (lastPrgStableSig == 0) lastPrgStableSig = sig;
    else if (lastPrgStableSig != sig) prgStableBroken = true;
  } else if (!lastPrgValid) {
    lastPrgStableSig = 0;
  }
  if (dut->io_prgValid && dut->io_prgReady && !holdActive) {
    PrgResp r;
    r.cycle = cycles;
    r.seq = dut->io_prgBits_seq;
    r.asid = dut->io_prgBits_asid;
    r.vmid = dut->io_prgBits_vmid;
    r.va = (uint64_t)dut->io_prgBits_va;
    r.pages = dut->io_prgBits_pages;
    r.access = dut->io_prgBits_access;
    r.perm = dut->io_prgBits_perm;
    r.code = dut->io_prgBits_responseCode;
    resps.push_back(r);
  }
  bool pAll = dut->io_invAll, pAsid = dut->io_invAsid;
  bool pVmid = dut->io_invVmid, pVa = dut->io_invVa;
  if (pAll || pAsid || pVmid || pVa) {
    InvPulse p;
    p.cycle = cycles;
    p.scope = pAll ? 0 : (pVmid ? 1 : (pAsid ? 2 : 3));
    p.asid = pAsid ? dut->io_invAsidVal :
      (pVa ? dut->io_invVaAsid : dut->io_invAsidVal);
    p.vmid = pVmid ? dut->io_invVmidVal :
      (pVa ? dut->io_invVaVmid : dut->io_invVmidVal);
    p.va = pVa ? (uint64_t)dut->io_invVaVal : 0;
    p.pages = pVa ? dut->io_invVaPages : 0;
    pulses.push_back(p);
  }
  irqSample = dut->io_irq != 0;
  busySample = dut->io_busy != 0;
  invActiveSample = dut->io_invActive != 0;

  dut->clock = 1;
  dut->eval();
  cycles++;
  bool pulseNow = pAll || pAsid || pVmid || pVa;
  if (autoAck && !manualAck && pulseNow) {
    ackCountdown = 1;
  } else if (ackCountdown > 0) {
    ackCountdown--;
  } else if (ackCountdown == 0) {
    ackCountdown = -1;
  }
}

static void wr(int idx, uint32_t value) {
  dut->io_hostWr = 1;
  dut->io_hostAddr = idx & 0x1f;
  dut->io_hostWdata = value;
  tick();
  dut->io_hostWr = 0;
  if (idx == 1) holdActive = ((value >> 1) & 1) != 0;
}

static void idle(int n) { for (int i = 0; i < n; i++) tick(); }

template <typename F>
static bool runUntil(F cond, int limit, const char *what) {
  for (int i = 0; i < limit; i++) {
    if (cond()) return true;
    tick();
  }
  if (cond()) return true;
  std::fprintf(stderr, "timeout waiting for %s (cycle %llu)\n", what,
               (unsigned long long)cycles);
  failures++;
  return false;
}

enum {
  CAP = 0, CTL = 1, DOORBELL = 2, DESC = 3, VA_LO = 4, VA_HI = 5,
  RANGE_TIMEOUT = 6, STATUS = 7, QUEUE = 8, COMPLETED = 9, COUNTERS = 10,
  EVENTS = 11, LAST_COMPLETION = 12, LAST_FAULT = 13, IRQ = 14
};

static uint32_t makeDesc(int opcode = 0, int access = 0, int perm = 0x9,
                         int form = 0, int scope = 0, int asid = 0,
                         int vmid = 0, int user = 1, int reserved = 0) {
  return ((uint32_t)(opcode & 3) |
          ((uint32_t)(access & 7) << 2) |
          ((uint32_t)(perm & 0xf) << 5) |
          ((uint32_t)(form & 3) << 9) |
          ((uint32_t)(scope & 3) << 11) |
          ((uint32_t)(asid & 0x1ff) << 13) |
          ((uint32_t)(vmid & 0xff) << 22) |
          ((uint32_t)(user & 1) << 30) |
          ((uint32_t)(reserved & 1) << 31));
}

static uint32_t makeRangeTimeout(int pages = 1, int timeout = 16,
                                 int retries = 2, int reserved = 0) {
  return ((uint32_t)(pages & 0xff) |
          ((uint32_t)(timeout & 0xffff) << 8) |
          ((uint32_t)(retries & 0xf) << 24) |
          ((uint32_t)(reserved & 0xf) << 28));
}

static void setDescriptor(uint32_t desc, uint64_t va, int pages = 1,
                          int timeout = 16, int retries = 2,
                          bool doorbell = true) {
  wr(DESC, desc);
  wr(VA_LO, (uint32_t)va);
  wr(VA_HI, (uint32_t)(va >> 32));
  wr(RANGE_TIMEOUT, makeRangeTimeout(pages, timeout, retries));
  if (doorbell) wr(DOORBELL, 1);
}

static void resetDut() {
  dut->reset = 1;
  dut->io_hostWr = 0;
  dut->io_hostAddr = 0;
  dut->io_hostWdata = 0;
  dut->io_prgReady = 1;
  dut->io_invBusy = 0;
  dut->io_invAck = 0;
  dut->io_startBlock = 0;
  for (int i = 0; i < 4; i++) {
    dut->clock = 0; dut->eval();
    dut->clock = 1; dut->eval();
  }
  dut->reset = 0;
  dut->clock = 0;
  dut->eval();
  cycles = 0;
  prgReady = true;
  invBusy = false;
  startBlock = false;
  manualAck = false;
  autoAck = true;
  holdActive = false;
  ackCountdown = -1;
  resps.clear();
  pulses.clear();
  trackPrgStability = false;
  lastPrgStableSig = 0;
  prgStableBroken = false;
}

static uint32_t field(uint32_t w, int lo, int width) {
  return (w >> lo) & ((1u << width) - 1u);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VAtsPri;
  resetDut();

  // A. Reset/capability and unsupported unordered response forms.
  check(readReg(CAP) == 0x014004ffU, "CAP");
  check(readReg(CTL) == 0, "CTL reset");
  check((readReg(STATUS) & 0xff) == 0x04, "STATUS idle/empty reset");
  wr(IRQ, 3);
  wr(CTL, 5);  // enable + IRQ enable, no hold
  uint32_t reject0 = (readReg(EVENTS) >> 8) & 0xff;
  for (int form = 1; form <= 3; form++) {
    setDescriptor(makeDesc(0, 0, 0x9, form, 0, 1, 1, 1),
                  0x40000000ULL, 1, 16, 1);
    check((readReg(LAST_FAULT) & 0xff) == 4,
          "unsupported unordered response form rejected code 4");
    check((readReg(QUEUE) & 0xff) == 0 &&
          ((readReg(QUEUE) >> 8) & 0xff) == 0,
          "form reject consumes no queue slot/seq");
  }
  check((((readReg(EVENTS) >> 8) & 0xff) - reject0) == 3,
        "three form rejects counted");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // B. Ordered FIFO responses, no duplicate/late emission, hold stability.
  resps.clear();
  for (int i = 0; i < 4; i++) {
    setDescriptor(makeDesc(0, i == 1 ? 1 : (i == 2 ? 2 : 0),
                           i == 1 ? 0xb : (i == 2 ? 0xd : 0x9),
                           0, 0, 10 + i, 0x20 + i, 1),
                  0x41000000ULL + i * 0x1000ULL, 1 + i, 200, 1);
  }
  check(runUntil([&]() { return readReg(COMPLETED) == 4; }, 400,
                 "ordered PRG completion"), "four PRGs complete");
  check(resps.size() == 4, "exactly one response per PRG");
  for (int i = 0; i < 4 && i < (int)resps.size(); i++) {
    check(resps[i].seq == (uint32_t)i &&
          resps[i].asid == (uint32_t)(10 + i) &&
          resps[i].vmid == (uint32_t)(0x20 + i) &&
          resps[i].code == 0 &&
          resps[i].va == 0x41000000ULL + (uint64_t)i * 0x1000ULL,
          "ordered response seq/tag/VA exact");
  }
  idle(20);
  check(resps.size() == 4, "no duplicate or late response while idle");
  check(!lastPrgValid && !busySample && !invActiveSample,
        "idle after ordered drain");

  // Hold the response line without acceptance: valid/tag/VA/payload stay
  // stable, no duplicate is emitted, and acceptance retires exactly once.
  resps.clear();
  prgReady = false;
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 0x33, 0x44, 1),
                0x42000000ULL, 2, 100, 0);
  idle(2);
  trackPrgStability = true;
  lastPrgStableSig = 0;
  prgStableBroken = false;
  for (int i = 0; i < 8; i++) {
    if (lastPrgValid && lastPrgStableSig == 0) lastPrgStableSig = prgSig();
    tick();
  }
  trackPrgStability = false;
  check(lastPrgValid, "held response valid asserted");
  check(!prgStableBroken && lastPrgStableSig != 0,
        "response payload stable under backpressure");
  check(resps.empty(), "unaccepted response not consumed");
  uint32_t completedBefore = readReg(COMPLETED);
  prgReady = true;
  check(runUntil([&]() { return readReg(COMPLETED) == completedBefore + 1; },
                 120, "held response acceptance"), "held response retires");
  check(resps.size() == 1 && resps[0].seq == 4 &&
        resps[0].asid == 0x33 && resps[0].vmid == 0x44 &&
        resps[0].pages == 2,
        "accepted held response exact");
  idle(12);
  check(resps.size() == 1 && !lastPrgValid,
        "late ready/idle cycle emits no duplicate response");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // C. Timeout/retry then clean completion, and terminal retry-exhaustion.
  resps.clear();
  prgReady = false;
  uint32_t to0 = (readReg(COUNTERS) >> 16) & 0xff;
  uint32_t rt0 = (readReg(COUNTERS) >> 24) & 0xff;
  completedBefore = readReg(COMPLETED);
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 0x12, 0x09, 1),
                0x43000000ULL, 1, 5, 2);
  check(runUntil([&]() {
    return (((readReg(COUNTERS) >> 16) & 0xff) - to0) == 2;
  }, 200, "two PRG timeouts"), "two PRG timeout events");
  check((((readReg(COUNTERS) >> 24) & 0xff) - rt0) == 2,
        "two retries issued");
  check((readReg(LAST_FAULT) & 0xff) == 10 &&
        ((readReg(LAST_FAULT) >> 20) & 1) == 0 &&
        ((readReg(LAST_FAULT) >> 24) & 0xff) == 2,
        "timeout fault code/attempt/nonterminal");
  prgReady = true;
  check(runUntil([&]() { return readReg(COMPLETED) == completedBefore + 1; },
                 120, "retry success"), "retry completes cleanly");
  check(resps.size() == 1 && resps[0].seq == 5 && resps[0].code == 0,
        "retry clean response emitted once");
  uint32_t lc = readReg(LAST_COMPLETION);
  check(field(lc, 0, 8) == 5 && field(lc, 12, 2) == 0 &&
        field(lc, 17, 4) == 2 && field(lc, 15, 1) == 0,
        "retry completion retries=2 clean");
  idle(10);
  check(resps.size() == 1, "no late duplicate after retry completion");

  resps.clear();
  prgReady = false;
  completedBefore = readReg(COMPLETED);
  uint32_t ok0 = readReg(COUNTERS) & 0xff;
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 0x13, 0x0a, 1),
                0x44000000ULL, 1, 4, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == completedBefore + 1; },
                 120, "terminal timeout"), "terminal PRG timeout retires");
  check((readReg(LAST_FAULT) & 0xff) == 11 &&
        ((readReg(LAST_FAULT) >> 20) & 1) == 1,
        "retry exhausted code 11 terminal");
  lc = readReg(LAST_COMPLETION);
  check(field(lc, 12, 2) == 2 && field(lc, 15, 1) == 1 &&
        field(lc, 16, 1) == 1,
        "terminal completion faulted/exhausted/response 2");
  check((readReg(COUNTERS) & 0xff) == ok0,
        "terminal failure not counted as clean PRG");
  prgReady = true;
  idle(8);
  check(resps.empty(), "terminal failure does not emit late clean response");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // D. Per-VMID invalidation closure and PRG/PRGI FIFO ordering.
  manualAck = false;
  ackCountdown = -1;
  const uint32_t vmids[] = {0x01, 0x22, 0x7f, 0xff};
  uint32_t completed = readReg(COMPLETED);
  uint32_t prgi0 = (readReg(COUNTERS) >> 8) & 0xff;
  for (int i = 0; i < 4; i++) {
    resps.clear();
    pulses.clear();
    completed = readReg(COMPLETED);
    // Interleave one PRG ahead of each VMID invalidation.
    setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 0x40 + i, 0x10 + i, 1),
                  0x45000000ULL + i * 0x1000ULL, 1, 64, 1);
    setDescriptor(makeDesc(1, 0, 0x9, 0, 1, 0x20 + i, vmids[i], 1),
                  0, 1, 64, 1);
    check(runUntil([&]() { return readReg(COMPLETED) == completed + 2; },
                   300, "interleaved PRG/VMID PRGI"), "PRG+VMID pair retires");
    check(resps.size() == 1 && resps[0].asid == (uint32_t)(0x40 + i),
          "interleaved PRG response exact");
    check(pulses.size() == 1 && pulses[0].scope == 1 &&
          pulses[0].vmid == vmids[i],
          "per-VMID invalidation pulse exact and isolated");
    lc = readReg(LAST_COMPLETION);
    check(field(lc, 8, 2) == 1 && field(lc, 10, 2) == 1 &&
          field(lc, 12, 2) == 0,
          "VMID completion scope/opcode exact");
    wr(IRQ, 3 | (1 << 8) | (1 << 9));
  }
  check((((readReg(COUNTERS) >> 8) & 0xff) - prgi0) == 4,
        "four clean PRGI invalidations counted");

  // E. Global-before-non-global stale suppression and duplicate-ack immunity.
  pulses.clear();
  invBusy = true;
  completed = readReg(COMPLETED);
  uint32_t stale0 = (readReg(EVENTS) >> 24) & 0xff;
  setDescriptor(makeDesc(1, 0, 0x9, 0, 0, 0, 0, 1), 0, 1, 64, 0);
  idle(3);
  setDescriptor(makeDesc(1, 0, 0x9, 0, 1, 3, 0x0c, 1), 0, 1, 64, 0);
  setDescriptor(makeDesc(1, 0, 0x9, 0, 2, 4, 0x0d, 1), 0, 1, 64, 0);
  setDescriptor(makeDesc(1, 0, 0x9, 0, 3, 5, 0x0e, 1), 0x46000000ULL,
                1, 64, 0);
  check((readReg(QUEUE) & 0xff) == 4, "global+three stale queued");
  invBusy = false;
  check(runUntil([&]() { return readReg(COMPLETED) == completed + 4; }, 300,
                 "stale four drain"), "global+stale drain");
  check(pulses.size() == 1 && pulses[0].scope == 0,
        "only global pulse emitted behind stale descriptors");
  check((((readReg(EVENTS) >> 24) & 0xff) - stale0) == 3,
        "three stale completions counted");
  // New descriptor after global invalidation must not be stale.
  pulses.clear();
  completed = readReg(COMPLETED);
  setDescriptor(makeDesc(1, 0, 0x9, 0, 1, 6, 0x0f, 1), 0, 1, 64, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == completed + 1; }, 200,
                 "post-global VMID"), "post-global VMID completes");
  check(pulses.size() == 1 && pulses[0].scope == 1 &&
        pulses[0].vmid == 0x0f,
        "post-global VMID pulse applies cleanly");
  // Duplicate/late ack pulses while idle change nothing.
  manualAck = true;
  uint32_t done0 = readReg(COMPLETED);
  uint32_t p0 = (uint32_t)pulses.size();
  idle(8);
  check(readReg(COMPLETED) == done0 && (uint32_t)pulses.size() == p0,
        "duplicate/late invalidation acks ignored while idle");
  manualAck = false;
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // F. startBlock/invBusy drain/fence behavior, including active protection.
  pulses.clear();
  startBlock = true;
  uint32_t bp0 = (readReg(EVENTS) >> 16) & 0xff;
  completed = readReg(COMPLETED);
  setDescriptor(makeDesc(1, 0, 0x9, 0, 2, 7, 0x11, 1), 0, 1, 64, 1);
  idle(8);
  check(pulses.empty() && (readReg(QUEUE) & 0xff) == 1,
        "startBlock holds PRGI queued with no pulse");
  check((((readReg(EVENTS) >> 16) & 0xff) - bp0) >= 8,
        "startBlock backpressure counted");
  check((readReg(STATUS) & 0x102) == 0x002,
        "startBlock status busy but idle state");
  check(!invActiveSample && busySample, "startBlock busy/invActive sample");
  startBlock = false;
  check(runUntil([&]() { return readReg(COMPLETED) == completed + 1; }, 200,
                 "startBlock release"), "startBlock release completes");
  check(pulses.size() == 1 && pulses[0].scope == 2 &&
        pulses[0].asid == 7,
        "released PRGI ASID pulse exact");

  // Once invalidation dispatch owns the hierarchy, asserting startBlock must
  // not abort or reorder the in-flight descriptor.
  manualAck = false;
  autoAck = false;
  ackCountdown = -1;
  pulses.clear();
  completed = readReg(COMPLETED);
  setDescriptor(makeDesc(1, 0, 0x9, 0, 1, 8, 0x55, 1), 0, 1, 200, 1);
  check(runUntil([&]() { return invActiveSample; }, 80,
                 "PRGI active in invWait"), "PRGI active wait");
  startBlock = true;
  check(!pulses.empty(), "one dispatch pulse before startBlock");
  size_t pulseCountAtBlock = pulses.size();
  idle(4);
  check(pulses.size() == pulseCountAtBlock &&
        readReg(COMPLETED) == completed,
        "active wait emits no repeat pulse and stays owned");
  manualAck = true;
  check(runUntil([&]() { return readReg(COMPLETED) == completed + 1; }, 120,
                 "active wait ack"), "active wait completes despite startBlock");
  manualAck = false;
  autoAck = true;
  check(pulses.size() == 1 && pulses[0].vmid == 0x55,
        "single active VMID pulse retained");
  startBlock = false;
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // G. Hold/drain/fence and IRQ evidence.
  resps.clear();
  wr(CTL, 7);  // enable + hold + IRQ enable
  completed = readReg(COMPLETED);
  uint32_t holdSeq0 = (readReg(QUEUE) >> 16) & 0xff;
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 0x51, 0x01, 1),
                0x47000000ULL, 1, 200, 0);
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 0x52, 0x02, 1),
                0x47100000ULL, 1, 200, 0);
  idle(10);
  check(readReg(COMPLETED) == completed && resps.empty(),
        "CTL.hold freezes retirement");
  check((readReg(STATUS) & 0x103) == 0x103 &&
        ((readReg(STATUS) >> 8) & 0xf) == 1,
        "hold status busy/state prg_resp");
  wr(CTL, 5);  // release hold
  check(runUntil([&]() { return readReg(COMPLETED) == completed + 2; }, 250,
                 "hold drain"), "held descriptors drain in order");
  check(resps.size() == 2 && resps[0].seq == holdSeq0 &&
        resps[1].seq == ((holdSeq0 + 1) & 0xff) &&
        resps[0].asid == 0x51 && resps[1].asid == 0x52,
        "drain responses ordered seq/tag exact");
  idle(1);
  uint32_t qw = readReg(QUEUE);
  check((qw & 0xff) == 0 && ((qw >> 8) & 0xff) == ((qw >> 16) & 0xff),
        "drain queue head==tail and empty");
  check((readReg(STATUS) & 0x107) == 0x005 && !busySample,
        "final status enabled idle empty not busy");
  check(((readReg(IRQ) >> 8) & 3) == 1, "completion IRQ pending set");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  check(((readReg(IRQ) >> 8) & 3) == 0, "IRQ W1C clear");

  if (failures == 0) {
    std::printf("PASS h1_ats_race: checks=%d cycles=%llu resps=%zu "
                "pulses=%zu\n", checks, (unsigned long long)cycles,
                resps.size(), pulses.size());
  } else {
    std::fprintf(stderr, "h1_ats_race: %d failure(s)\n", failures);
  }
  delete dut;
  return failures == 0 ? 0 : 1;
}
