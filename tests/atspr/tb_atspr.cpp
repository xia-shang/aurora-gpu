// Directed Verilator bench for the bounded ATS/PRI page-request and
// invalidation service (AtsPri). Drives the host window, PRG response
// handshake, invalidation broadcast/ack/busy/start-block inputs and checks
// ordered responses, queue capacity/backpressure, validation fault matrix,
// timeout/retry/terminal evidence, stale suppression and IRQ semantics.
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

static bool invBusy = false;
static bool startBlock = false;
static bool prgReady = true;
static bool autoAck = true;
static bool manualAck = false;
static bool holdActive = false;
static int ackCountdown = -1;

struct PrgResp {
  uint64_t cycle;
  uint32_t seq;
  uint32_t asid;
  uint32_t vmid;
  uint64_t va;
  uint32_t pages;
  uint32_t access;
  uint32_t perm;
  uint32_t code;
};
struct InvPulse {
  uint64_t cycle;
  int scope;
  uint32_t asid;
  uint32_t vmid;
  uint64_t va;
  uint32_t pages;
};
static std::vector<PrgResp> resps;
static std::vector<InvPulse> pulses;
static bool irqSample = false;
static bool invActiveSample = false;
static bool busySample = false;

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

static void tick() {
  dut->clock = 0;
  dut->io_prgReady = prgReady ? 1 : 0;
  dut->io_invBusy = invBusy ? 1 : 0;
  dut->io_startBlock = startBlock ? 1 : 0;
  dut->io_invAck = (manualAck || ackCountdown == 0) ? 1 : 0;
  dut->io_xlateReqReady = 0;
  dut->io_xlateRespValid = 0;
  dut->io_xlateRespBits_paddr = 0;
  dut->io_xlateRespBits_fault = 0;
  dut->io_xlateRespBits_faultCode = 0;
  dut->io_vaiSatp1 = 0;
  dut->io_vaiCtl = 0;
  dut->eval();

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
  invActiveSample = dut->io_invActive != 0;
  busySample = dut->io_busy != 0;

  dut->clock = 1;
  dut->eval();
  cycles++;
  bool pulseNow = pAll || pAsid || pVmid || pVa;
  if (autoAck && pulseNow) {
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

static void idle(int n) {
  for (int i = 0; i < n; i++) tick();
}

template <typename F>
static bool runUntil(F cond, int limit, const char *what) {
  for (int i = 0; i < limit; i++) {
    if (cond()) return true;
    tick();
  }
  if (cond()) return true;
  std::fprintf(stderr, "timeout waiting for %s\n", what);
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
  invBusy = false;
  startBlock = false;
  prgReady = true;
  autoAck = true;
  manualAck = false;
  holdActive = false;
  ackCountdown = -1;
  resps.clear();
  pulses.clear();
}

static uint32_t field(uint32_t word, int lo, int hi) {
  return (word >> lo) & ((1u << (hi - lo + 1)) - 1u);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VAtsPri;
  resetDut();

  // 1. Capability/reset and disabled rejection.
  check(readReg(CAP) == 0x014004ffU, "CAP value");
  check(readReg(CTL) == 0, "CTL reset");
  check((readReg(STATUS) & 0xff) == 0x04, "STATUS idle/empty reset");
  check(readReg(QUEUE) == 0 && readReg(COMPLETED) == 0 &&
        readReg(COUNTERS) == 0 && readReg(EVENTS) == 0, "counters reset");
  wr(DESC, makeDesc(0, 0, 0x9, 0, 0, 3, 0x11));
  wr(DOORBELL, 1);
  check((readReg(EVENTS) & 0xff) == 1 &&
        ((readReg(EVENTS) >> 8) & 0xff) == 1,
        "disabled reject fault/reject counts");
  check((readReg(LAST_FAULT) & 0xff) == 2, "disabled code 2");
  check(((readReg(LAST_FAULT) >> 8) & 0xff) == 0, "disabled seq 0");
  check((readReg(LAST_FAULT) >> 20 & 1) == 1, "disabled terminal");
  check((readReg(QUEUE) & 0xff) == 0 && (readReg(QUEUE) >> 8 & 0xff) == 0,
        "disabled not queued");

  // 2. Enable and validation fault matrix.
  wr(IRQ, 3);
  wr(CTL, 0x5);
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  struct BadCase {
    uint32_t desc;
    int pages;
    uint64_t va;
    int rangeReserved;
    uint32_t want;
    const char *name;
  };
  BadCase bad[] = {
    {makeDesc(0, 0, 0x9, 1), 1, 0x40000000ULL, 0, 4, "form"},
    {makeDesc(2, 0, 0x9), 1, 0x40000000ULL, 0, 5, "opcode"},
    {makeDesc(0, 3, 0x9), 1, 0x40000000ULL, 0, 6, "access"},
    {makeDesc(0, 0, 0x0, 0, 0, 0, 0, 0), 1, 0x40000000ULL, 0, 7, "empty perm"},
    {makeDesc(0, 0, 0x2, 0, 0, 0, 0, 0), 1, 0x40000000ULL, 0, 7, "W no R"},
    {makeDesc(0, 0, 0x9, 0, 0, 0, 0, 0), 1, 0x40000000ULL, 0, 8, "priv"},
    {makeDesc(0, 1, 0x9), 1, 0x40000000ULL, 0, 9, "write perm"},
    {makeDesc(0, 2, 0x9), 1, 0x40000000ULL, 0, 9, "exec perm"},
    {makeDesc(0, 0, 0x9, 0, 0, 0, 0, 1, 1), 1, 0x40000000ULL, 0, 1,
     "reserved bit"},
    {makeDesc(0, 0, 0x9, 0, 2), 1, 0x40000000ULL, 0, 1, "PRG scope"},
    {makeDesc(0, 0, 0x9), 1, 0x40000001ULL, 0, 1, "unaligned VA"},
    {makeDesc(0, 0, 0x9), 1, 1ULL << 39, 0, 1, "high VA"},
    {makeDesc(0, 0, 0x9), 0, 0x40000000ULL, 0, 1, "zero pages"},
    {makeDesc(0, 0, 0x9), 65, 0x40000000ULL, 0, 1, "pages>64"},
    {makeDesc(0, 0, 0x9), 2, 0x7FFFFFF000ULL, 0, 1, "range overflow"},
    {makeDesc(0, 0, 0x9), 1, 0x40000000ULL, 1, 1, "range reserved"},
  };
  uint32_t rejectBase = readReg(EVENTS) >> 8 & 0xff;
  for (const auto &b : bad) {
    setDescriptor(b.desc, b.va, b.pages, 8, 0, false);
    if (b.rangeReserved) wr(RANGE_TIMEOUT, makeRangeTimeout(b.pages, 8, 0, 1));
    wr(DOORBELL, 1);
    char what[96];
    std::snprintf(what, sizeof(what), "fault code %s", b.name);
    check((readReg(LAST_FAULT) & 0xff) == b.want, what);
    check((readReg(LAST_FAULT) >> 20 & 1) == 1, "reject terminal");
    check((readReg(QUEUE) & 0xff) == 0 &&
          (readReg(QUEUE) >> 8 & 0xff) == 0, "reject no enqueue");
  }
  check(((readReg(EVENTS) >> 8) & 0xff) ==
        ((rejectBase + (int)(sizeof(bad) / sizeof(bad[0]))) & 0xff),
        "reject counter increments");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 3. Ordered PRG responses and four-entry capacity/backpressure.
  wr(CTL, 0x7);  // enable + hold + irq enable
  resps.clear();
  for (int i = 0; i < 4; i++) {
    uint32_t perm = (i == 1) ? 0xb : ((i == 2) ? 0xd : 0x9);
    int access = (i == 1) ? 1 : ((i == 2) ? 2 : 0);
    setDescriptor(makeDesc(0, access, perm, 0, 0, i + 1, i + 1, 1),
                  0x40000000ULL + (uint64_t)i * 0x1000ULL, 1, 200, 1);
  }
  uint32_t q = readReg(QUEUE);
  check((q & 0xff) == 4 && ((q >> 8) & 0xff) == 4 &&
        ((q >> 16) & 0xff) == 0 && ((q >> 24) & 0xff) == 4,
        "queue full/peak/tail");
  check((readReg(STATUS) & 0x3) == 0x3, "status enabled+busy");
  check(invActiveSample == false && busySample == true, "busy/invActive idle");
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 9, 9, 1), 0x40008000ULL, 1,
                200, 1);
  check((readReg(LAST_FAULT) & 0xff) == 3, "queue full fault code 3");
  check((readReg(QUEUE) & 0xff) == 4 &&
        ((readReg(QUEUE) >> 8) & 0xff) == 4, "queue full keeps tail");
  wr(CTL, 0x5);  // release hold
  check(runUntil([&]() { return readReg(COMPLETED) == 4; }, 400,
                 "4 PRG completions"), "PRG completions");
  check(resps.size() == 4, "four PRG responses observed");
  if (resps.size() == 4) {
    for (int i = 0; i < 4; i++) {
      check(resps[i].seq == (uint32_t)i, "PRG response FIFO seq");
      check(resps[i].asid == (uint32_t)(i + 1) &&
            resps[i].vmid == (uint32_t)(i + 1), "PRG response tags");
      check(resps[i].va == 0x40000000ULL + (uint64_t)i * 0x1000ULL,
            "PRG response VA");
      check(resps[i].pages == 1 && resps[i].code == 0, "PRG response ok");
    }
  }
  check(readReg(COMPLETED) == 4, "completed count 4");
  check((readReg(COUNTERS) & 0xff) == 4, "PRG ok counter 4");
  q = readReg(QUEUE);
  check((q & 0xff) == 0 && ((q >> 16) & 0xff) == 4, "queue drained ack 4");
  uint32_t lc = readReg(LAST_COMPLETION);
  check((lc & 0xff) == 3 && ((lc >> 8) & 3) == 0 &&
        ((lc >> 12) & 3) == 0 && ((lc >> 15) & 1) == 0 &&
        ((lc >> 14) & 1) == 0, "last PRG completion");
  check(((lc >> 24) & 0xff) == 4, "epoch 4 after four clean completions");
  check((readReg(IRQ) >> 8 & 3) == 3,
        "completion+fault IRQ pending after queue-full");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 4. PRGI invalidation scopes and flush ack coordination.
  struct ScopeCase {
    int scope;
    int asid;
    int vmid;
    uint64_t va;
    int pages;
  };
  ScopeCase scopes[] = {
    {3, 5, 0x11, 0x40000000ULL, 2},
    {2, 0x22, 0x11, 0, 1},
    {1, 5, 0x33, 0, 1},
    {0, 0, 0, 0, 1},
  };
  autoAck = true;
  manualAck = false;
  for (int i = 0; i < 4; i++) {
    pulses.clear();
    uint32_t before = readReg(COMPLETED);
    setDescriptor(makeDesc(1, 0, 0x9, 0, scopes[i].scope,
                           scopes[i].asid, scopes[i].vmid, 1),
                  scopes[i].va, scopes[i].pages, 32, 1);
    check(runUntil([&]() { return readReg(COMPLETED) == before + 1; }, 120,
                   "PRGI completion"), "PRGI completion");
    check(pulses.size() == 1, "one PRGI pulse");
    if (pulses.size() == 1) {
      check(pulses[0].scope == scopes[i].scope, "PRGI scope");
      if (scopes[i].scope == 3) {
        check(pulses[0].va == scopes[i].va &&
              pulses[0].pages == (uint32_t)scopes[i].pages &&
              pulses[0].asid == (uint32_t)scopes[i].asid &&
              pulses[0].vmid == (uint32_t)scopes[i].vmid,
              "PRGI VA fields");
      } else if (scopes[i].scope == 2) {
        check(pulses[0].asid == (uint32_t)scopes[i].asid, "PRGI ASID");
      } else if (scopes[i].scope == 1) {
        check(pulses[0].vmid == (uint32_t)scopes[i].vmid, "PRGI VMID");
      }
    }
    lc = readReg(LAST_COMPLETION);
    check((lc & 0xff) == (uint32_t)(i + 4) && ((lc >> 8) & 3) == 1 &&
          ((lc >> 10) & 3) == scopes[i].scope &&
          ((lc >> 12) & 3) == 0, "PRGI completion record");
    check(((readReg(COUNTERS) >> 8) & 0xff) == (uint32_t)(i + 1),
          "PRGI ok counter");
    wr(IRQ, 3 | (1 << 8) | (1 << 9));
  }

  // 5. Stale-epoch suppression behind a global invalidation.
  wr(CTL, 0x5);
  autoAck = true;
  invBusy = true;
  pulses.clear();
  uint32_t compBefore = readReg(COMPLETED);
  uint32_t staleBefore = (readReg(EVENTS) >> 24) & 0xff;
  setDescriptor(makeDesc(1, 0, 0x9, 0, 0, 0, 0, 1), 0, 1, 64, 0);
  idle(3);
  setDescriptor(makeDesc(1, 0, 0x9, 0, 2, 7, 2, 1), 0, 1, 64, 0);
  check((readReg(QUEUE) & 0xff) == 2, "two queued PRGI");
  check(invActiveSample == true, "PRGI dispatch active while busy");
  invBusy = false;
  check(runUntil([&]() { return readReg(COMPLETED) == compBefore + 2; },
                 120, "stale pair completion"), "stale pair completion");
  check(pulses.size() == 1 && pulses[0].scope == 0, "only global pulse");
  check(((readReg(EVENTS) >> 24) & 0xff) == ((staleBefore + 1) & 0xff),
        "stale counter increments");
  lc = readReg(LAST_COMPLETION);
  check((lc & 0xff) == 9 && ((lc >> 8) & 3) == 1 &&
        ((lc >> 10) & 3) == 2 && ((lc >> 14) & 1) == 1 &&
        ((lc >> 15) & 1) == 0, "stale completion record");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 6. PRG response timeout/retry and terminal fault.
  wr(CTL, 0x7);  // hold
  uint32_t timeoutsBefore = (readReg(COUNTERS) >> 16) & 0xff;
  uint32_t retriesBefore = (readReg(COUNTERS) >> 24) & 0xff;
  uint32_t prgOkBefore = readReg(COUNTERS) & 0xff;
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 5, 6, 1), 0x40000000ULL, 1, 6, 2);
  for (int i = 0; i < 100; i++) {
    if ((((readReg(COUNTERS) >> 16) & 0xff) - timeoutsBefore) == 2) break;
    tick();
  }
  check((((readReg(COUNTERS) >> 16) & 0xff) - timeoutsBefore) == 2,
        "two PRG timeout events");
  check((((readReg(COUNTERS) >> 24) & 0xff) - retriesBefore) == 2,
        "two PRG retries");
  check((readReg(LAST_FAULT) & 0xff) == 10, "PRG timeout code 10");
  check((readReg(LAST_FAULT) >> 20 & 1) == 0, "PRG timeout non-terminal");
  check(((readReg(LAST_FAULT) >> 24) & 0xff) == 2, "PRG timeout attempt 2");
  wr(CTL, 0x5);  // release hold
  check(runUntil([&]() { return (readReg(COUNTERS) & 0xff) ==
                                ((prgOkBefore + 1) & 0xff); },
                 120, "PRG retry success"), "PRG retry success");
  lc = readReg(LAST_COMPLETION);
  check(((lc >> 17) & 0xf) == 2 && ((lc >> 12) & 3) == 0 &&
        ((lc >> 15) & 1) == 0, "PRG retry completion record");

  wr(CTL, 0x7);  // hold
  uint32_t comp2 = readReg(COMPLETED);
  prgOkBefore = readReg(COUNTERS) & 0xff;
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 9, 1, 1), 0x50000000ULL, 1, 4, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == comp2 + 1; }, 120,
                 "PRG terminal timeout"), "PRG terminal timeout");
  check((readReg(LAST_FAULT) & 0xff) == 11, "PRG exhausted code 11");
  check((readReg(LAST_FAULT) >> 20 & 1) == 1, "PRG exhausted terminal");
  check((readReg(COUNTERS) & 0xff) == prgOkBefore, "terminal not PRG ok");
  lc = readReg(LAST_COMPLETION);
  check(((lc >> 15) & 1) == 1 && ((lc >> 16) & 1) == 1 &&
        ((lc >> 12) & 3) == 2, "PRG terminal completion record");
  wr(CTL, 0x5);

  // 7. Invalidation ack timeout/retry and terminal fault.
  autoAck = false;
  manualAck = false;
  invBusy = false;
  uint32_t prgiOkBefore = (readReg(COUNTERS) >> 8) & 0xff;
  timeoutsBefore = (readReg(COUNTERS) >> 16) & 0xff;
  retriesBefore = (readReg(COUNTERS) >> 24) & 0xff;
  setDescriptor(makeDesc(1, 0, 0x9, 0, 2, 3, 4, 1), 0, 1, 4, 2);
  pulses.clear();
  for (int i = 0; i < 120; i++) {
    if ((((readReg(COUNTERS) >> 16) & 0xff) - timeoutsBefore) == 1) break;
    tick();
  }
  check((((readReg(COUNTERS) >> 16) & 0xff) - timeoutsBefore) == 1,
        "one invalidation timeout");
  check((((readReg(COUNTERS) >> 24) & 0xff) - retriesBefore) == 1,
        "one invalidation retry");
  check((readReg(LAST_FAULT) & 0xff) == 10, "inv timeout code 10");
  manualAck = true;
  check(runUntil([&]() {
    return (((readReg(COUNTERS) >> 8) & 0xff) ==
            ((prgiOkBefore + 1) & 0xff));
  }, 120, "inv retry success"), "inv retry success");
  check(pulses.size() == 2, "retry re-emits invalidation pulse");
  manualAck = false;

  uint32_t comp3 = readReg(COMPLETED);
  prgiOkBefore = (readReg(COUNTERS) >> 8) & 0xff;
  setDescriptor(makeDesc(1, 0, 0x9, 0, 1, 0, 0x33, 1), 0, 1, 4, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == comp3 + 1; }, 120,
                 "inv terminal timeout"), "inv terminal timeout");
  check((readReg(LAST_FAULT) & 0xff) == 11, "inv exhausted code 11");
  check((readReg(LAST_FAULT) >> 20 & 1) == 1, "inv exhausted terminal");
  check(((readReg(COUNTERS) >> 8) & 0xff) == prgiOkBefore,
        "inv terminal not ok");
  autoAck = true;

  // 8. Start-block priority and dispatch backpressure.
  autoAck = true;
  startBlock = true;
  uint32_t bpBefore = (readReg(EVENTS) >> 16) & 0xff;
  compBefore = readReg(COMPLETED);
  pulses.clear();
  setDescriptor(makeDesc(1, 0, 0x9, 0, 0, 0, 0, 1), 0, 1, 64, 0);
  idle(5);
  check((readReg(QUEUE) & 0xff) == 1, "start-block keeps queued");
  check(pulses.empty(), "start-block no pulse");
  check((((readReg(EVENTS) >> 16) & 0xff) - bpBefore) >= 5,
        "start-block backpressure");
  startBlock = false;
  check(runUntil([&]() { return readReg(COMPLETED) == compBefore + 1; }, 120,
                 "start-block release"), "start-block release");
  check(pulses.size() == 1 && pulses[0].scope == 0, "start-block pulse");

  invBusy = true;
  bpBefore = (readReg(EVENTS) >> 16) & 0xff;
  compBefore = readReg(COMPLETED);
  pulses.clear();
  setDescriptor(makeDesc(1, 0, 0x9, 0, 2, 1, 1, 1), 0, 1, 64, 0);
  idle(6);
  check(pulses.empty(), "inv-busy no pulse");
  check(invActiveSample == true, "inv-busy dispatch active");
  check((((readReg(EVENTS) >> 16) & 0xff) - bpBefore) >= 5,
        "inv-busy backpressure");
  invBusy = false;
  check(runUntil([&]() { return readReg(COMPLETED) == compBefore + 1; }, 120,
                 "inv-busy release"), "inv-busy release");

  // 9. IRQ mask, pending, output gating and W1C clear.
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  check((readReg(IRQ) >> 8 & 3) == 0, "IRQ cleared");
  dut->clock = 0; dut->eval();
  check(dut->io_irq == 0, "IRQ output low after clear");
  wr(CTL, 0x5);  // enable + irq enable
  wr(IRQ, 0);    // mask none
  compBefore = readReg(COMPLETED);
  setDescriptor(makeDesc(0, 0, 0x9, 0, 0, 0, 0, 1), 0x40000000ULL, 1, 16, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == compBefore + 1; }, 120,
                 "IRQ completion"), "IRQ completion");
  check((readReg(IRQ) >> 8 & 3) == 1, "completion pending even masked");
  check(irqSample == false, "IRQ masked low");
  wr(IRQ, 1);  // mask completion
  dut->clock = 0; dut->eval();
  check(dut->io_irq == 1, "IRQ asserted with mask bit0");
  wr(IRQ, 1 | (1 << 8));  // W1C completion
  check((readReg(IRQ) >> 8 & 3) == 0, "completion W1C cleared");
  wr(CTL, 0x4);  // disabled, irq enable
  wr(DOORBELL, 1);
  check((readReg(IRQ) >> 8 & 3) == 2, "fault pending");
  wr(IRQ, 2);
  dut->clock = 0; dut->eval();
  check(dut->io_irq == 1, "fault IRQ asserted");
  wr(IRQ, 2 | (1 << 9));
  check((readReg(IRQ) >> 8 & 3) == 0, "fault W1C cleared");
  wr(CTL, 0x1);

  // 10. Status fields and readback layout.
  check(readReg(DESC) == makeDesc(0, 0, 0x9, 0, 0, 0, 0, 1),
        "DESC readback");
  uint32_t qfinal = readReg(QUEUE);
  check((qfinal & 0xff) == 0 && ((qfinal >> 8) & 0xff) ==
        ((qfinal >> 16) & 0xff), "final queue drained");
  check((readReg(STATUS) & 0x7) == 0x5, "final enabled+idle");
  check(busySample == false, "final busy low");

  std::printf("atspr_tb PASS: %d checks, %llu cycles, %zu PRG responses\n",
              checks, (unsigned long long)cycles, resps.size());
  delete dut;
  return failures == 0 ? 0 : 1;
}
