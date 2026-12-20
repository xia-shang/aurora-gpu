// Directed Verilator bench for the bounded remote/device-TLB invalidation
// protocol (TlbInvalidation). Drives the host register window and models a
// client/device acknowledgement two cycles after each invalidation pulse.
#include "VTlbInvalidation.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static VTlbInvalidation *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static int checks = 0;

static bool localBusy = false;
static int ackCountdown = -1;

struct Pulse {
  uint64_t cycle;
  int scope;
  uint32_t asid;
  uint32_t vmid;
  uint64_t va;
  uint32_t pages;
};
static std::vector<Pulse> pulses;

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
  dut->io_hostWr = dut->io_hostWr; // caller-controlled write strobe
  dut->io_localBusy = localBusy ? 1 : 0;
  dut->io_localAck = (ackCountdown == 0) ? 1 : 0;
  dut->eval();

  bool pAll = dut->io_invAll, pAsid = dut->io_invAsid;
  bool pVmid = dut->io_invVmid, pVa = dut->io_invVa;
  if (pAll || pAsid || pVmid || pVa) {
    Pulse p;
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
  dut->clock = 1;
  dut->eval();
  cycles++;
  if (pAll || pAsid || pVmid || pVa) {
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

// Register indices.
enum {
  CAP = 0, CTL = 1, DOORBELL = 2, TAGS = 3, VA_LO = 4, VA_HI = 5,
  RANGE = 6, TIMEOUT = 7, STATUS = 8, QCOUNT = 9, QTAIL = 10,
  QACK = 11, COMPLETED = 12, FLUSH_ALL = 13, FLUSH_ASID = 14,
  FLUSH_VMID = 15, FLUSH_VA = 16, TIMEOUTS = 17, DEFERRALS = 18,
  FAULTS = 19, LAST_FAULT = 20, LAST_COMP = 21, EPOCH = 22, IRQ = 23
};

static uint32_t tagsWord(int scope, int asid, int vmid) {
  return (uint32_t)((scope & 3) | ((asid & 0x1ff) << 2) |
                    ((vmid & 0xff) << 11));
}

static void resetDut() {
  dut->reset = 1;
  dut->io_hostWr = 0;
  dut->io_hostAddr = 0;
  dut->io_hostWdata = 0;
  dut->io_localBusy = 0;
  dut->io_localAck = 0;
  for (int i = 0; i < 4; i++) {
    dut->clock = 0; dut->eval();
    dut->clock = 1; dut->eval();
  }
  dut->reset = 0;
  dut->clock = 0;
  dut->eval();
  localBusy = false;
  ackCountdown = -1;
}

static void setDesc(int scope, int asid, int vmid, uint64_t va = 0,
                    int pages = 1, int timeout = 64, int retries = 2) {
  wr(TAGS, tagsWord(scope, asid, vmid));
  wr(VA_LO, (uint32_t)va);
  wr(VA_HI, (uint32_t)(va >> 32));
  wr(RANGE, (uint32_t)pages);
  wr(TIMEOUT, (uint32_t)((timeout & 0xffff) | ((retries & 0xf) << 16)));
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VTlbInvalidation;
  resetDut();

  // 1. Capability and reset defaults.
  check(readReg(CAP) == 0x0140043fU, "CAP value");
  check(readReg(CTL) == 0, "CTL reset");
  check((readReg(STATUS) & 0xff) == 0x04, "STATUS reset enabled=0 idle=1");
  check(readReg(QCOUNT) == 0 && readReg(QTAIL) == 0 &&
        readReg(QACK) == 0 && readReg(COMPLETED) == 0,
        "queue counters reset");
  check(readReg(IRQ) == 0 && readReg(EPOCH) == 0, "IRQ/EPOCH reset");

  // 2. Doorbell while disabled is rejected loudly.
  wr(TAGS, tagsWord(2, 3, 0x11));
  wr(DOORBELL, 1);
  check(readReg(QCOUNT) == 0 && readReg(QTAIL) == 0, "disabled doorbell not queued");
  check(readReg(FAULTS) == 1, "disabled doorbell fault count");
  check((readReg(LAST_FAULT) & 0xff) == 2, "disabled code 2");
  check((readReg(LAST_FAULT) >> 18 & 1) == 1, "disabled fault terminal");

  // 3. Enable and exercise exact scope broadcasts.
  wr(IRQ, 3);
  wr(CTL, 0x5); // enable + irq enable, no hold
  pulses.clear();
  setDesc(2, 3, 0x11); // ASID
  wr(DOORBELL, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == 1; }, 100,
                 "ASID completion"), "ASID completion");
  check(pulses.size() == 1 && pulses[0].scope == 2 && pulses[0].asid == 3 &&
        pulses[0].vmid == 0, "ASID pulse tag");
  check(readReg(FLUSH_ASID) == 1 && readReg(FLUSH_ALL) == 0, "ASID counter");
  check(readReg(QTAIL) == 1 && readReg(QACK) == 1 && readReg(QCOUNT) == 0,
        "ASID queue counters");
  check((readReg(LAST_COMP) & 0xff) == 0 &&
        ((readReg(LAST_COMP) >> 8) & 3) == 2, "ASID completion record");
  check((readReg(EPOCH) & 0xff) == 1, "epoch after ASID");

  pulses.clear();
  setDesc(1, 0, 0x22); // VMID
  wr(DOORBELL, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == 2; }, 100,
                 "VMID completion"), "VMID completion");
  check(pulses.size() == 1 && pulses[0].scope == 1 && pulses[0].vmid == 0x22,
        "VMID pulse tag");
  check(readReg(FLUSH_VMID) == 1, "VMID counter");

  pulses.clear();
  setDesc(3, 4, 0x33, 0x40000000ull, 2); // VA range
  wr(DOORBELL, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == 3; }, 100,
                 "VA completion"), "VA completion");
  check(pulses.size() == 1 && pulses[0].scope == 3 &&
        pulses[0].asid == 4 && pulses[0].vmid == 0x33 &&
        pulses[0].va == 0x40000000ull && pulses[0].pages == 2,
        "VA pulse tag/range");
  check(readReg(FLUSH_VA) == 1, "VA counter");

  pulses.clear();
  setDesc(0, 0, 0); // global
  wr(DOORBELL, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == 4; }, 100,
                 "global completion"), "global completion");
  check(pulses.size() == 1 && pulses[0].scope == 0, "global pulse");
  check(readReg(FLUSH_ALL) == 1, "global counter");

  // 4. Malformed descriptor negative matrix: rejected, no queue movement.
  uint32_t tail0 = readReg(QTAIL);
  uint32_t faults0 = readReg(FAULTS);
  auto badDoorbell = [&](const char *what) {
    wr(DOORBELL, 1);
    check(readReg(QCOUNT) == 0 && readReg(QTAIL) == tail0,
          "bad descriptor not queued");
    check((readReg(LAST_FAULT) & 0xff) == 1, what);
  };
  wr(TAGS, tagsWord(2, 1, 1) | (1u << 19));
  badDoorbell("tags reserved bits rejected");
  wr(TAGS, tagsWord(2, 1, 1)); // clear the reserved bit
  wr(TIMEOUT, 64 | (2 << 16));
  wr(RANGE, 0x100);
  wr(TAGS, tagsWord(3, 1, 1));
  wr(VA_LO, 0x40001000); wr(VA_HI, 0);
  badDoorbell("VA range reserved bits rejected");
  wr(RANGE, 1);
  wr(VA_LO, 0x40001001);
  badDoorbell("unaligned VA rejected");
  wr(VA_LO, 0x40001000); wr(RANGE, 0);
  badDoorbell("zero pages rejected");
  wr(RANGE, 65);
  badDoorbell("65 pages rejected");
  wr(RANGE, 2);
  wr(VA_LO, 0xfffff000u); wr(VA_HI, 0x7fu);
  badDoorbell("VA overflow rejected");
  wr(RANGE, 1);
  wr(VA_LO, 0); wr(VA_HI, 0x80); // bit 39 set: non-canonical low half
  badDoorbell("high VA bit rejected");
  wr(VA_LO, 0x40001000); wr(VA_HI, 0);
  check(readReg(FAULTS) == faults0 + 7, "bad descriptor fault count");
  check(readReg(QTAIL) == tail0, "bad descriptors did not advance tail");

  // 5. Queue depth 4, local-busy drain deferral, FIFO ordering, IRQ clear.
  // Clear pending completion IRQ first.
  wr(IRQ, 3 | (1u << 8) | (1u << 9));
  check((readReg(IRQ) & 0x300) == 0, "IRQ W1C cleared pending");
  // IRQ mask 0 -> pending set but irq output low.
  wr(IRQ, 0);
  localBusy = true;
  uint32_t def0 = readReg(DEFERRALS);
  uint32_t comp0 = readReg(COMPLETED);
  uint32_t tail1 = readReg(QTAIL);
  wr(TIMEOUT, 1000 | (1 << 16));
  int order[4] = {2, 1, 3, 0};
  int asids[4] = {1, 0, 3, 0};
  int vmids[4] = {0, 2, 3, 0};
  for (int i = 0; i < 4; i++) {
    setDesc(order[i], asids[i], vmids[i], 0x40000000ull + i * 0x1000, 1,
            1000, 1);
    wr(DOORBELL, 1);
  }
  check(readReg(QCOUNT) == 4, "queue holds four descriptors");
  check((readReg(STATUS) >> 1 & 1) == 1 && (readReg(STATUS) >> 2 & 1) == 0,
        "STATUS busy/full");
  // Fifth doorbell is rejected while full.
  wr(DOORBELL, 1);
  check((readReg(LAST_FAULT) & 0xff) == 3, "queue full code 3");
  check(readReg(QCOUNT) == 4 && readReg(QTAIL) == tail1 + 4,
        "full queue unchanged tail");
  check(readReg(DEFERRALS) > def0, "deferrals counted while local busy");
  localBusy = false;
  pulses.clear();
  // Clear irqEnable? Keep enabled with mask 0, then set mask 1 after drain.
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 4; }, 400,
                 "FIFO drain"), "FIFO drain");
  check(pulses.size() == 4, "four FIFO broadcasts");
  for (int i = 0; i < 4 && i < (int)pulses.size(); i++) {
    check(pulses[i].scope == order[i], "FIFO scope order");
    if (order[i] == 2) check(pulses[i].asid == (uint32_t)asids[i], "FIFO asid");
    if (order[i] == 1) check(pulses[i].vmid == (uint32_t)vmids[i], "FIFO vmid");
    if (order[i] == 3) {
      check(pulses[i].asid == (uint32_t)asids[i] &&
            pulses[i].vmid == (uint32_t)vmids[i] &&
            pulses[i].va == 0x40000000ull + i * 0x1000ull &&
            pulses[i].pages == 1, "FIFO VA");
    }
  }
  check(readReg(QCOUNT) == 0 && readReg(QTAIL) == tail1 + 4 &&
        readReg(QACK) == tail1 + 4, "FIFO queue empty counters");
  // IRQ output is masked low, then asserted once mask bit0 is set.
  check(dut->io_irq == 0, "irq masked low");
  wr(IRQ, 1);
  dut->clock = 0; dut->eval();
  check(dut->io_irq == 1, "irq asserted after unmask");
  check((readReg(STATUS) >> 6 & 1) == 1, "STATUS irq asserted");
  wr(IRQ, 1 | (1u << 8));
  dut->clock = 0; dut->eval();
  check(dut->io_irq == 0 && (readReg(IRQ) & 0x100) == 0,
        "irq W1C clears pending");
  // Fault IRQ path via disabled-style reject: mask bit1.
  wr(IRQ, 2);
  wr(TAGS, tagsWord(2, 1, 1) | (1u << 19));
  wr(DOORBELL, 1);
  dut->clock = 0; dut->eval();
  check(dut->io_irq == 1, "fault irq asserted");
  wr(IRQ, 2 | (1u << 9));
  dut->clock = 0; dut->eval();
  check(dut->io_irq == 0, "fault irq cleared");

  // 6. Timeout/retry then success (hold ack across first timeout).
  wr(CTL, 0x7); // enable + hold + irq
  wr(IRQ, 3);
  setDesc(2, 0x15, 0x0, 0, 1, 4, 2);
  uint32_t to0 = readReg(TIMEOUTS), flt0 = readReg(FAULTS);
  uint32_t comp1 = readReg(COMPLETED);
  uint32_t fa1 = readReg(FLUSH_ASID);
  pulses.clear();
  wr(DOORBELL, 1);
  check(runUntil([&]() { return readReg(TIMEOUTS) >= to0 + 1; }, 100,
                 "timeout event"), "timeout event");
  check((readReg(LAST_FAULT) & 0xff) == 4, "timeout retry fault code 4");
  check((readReg(LAST_FAULT) >> 18 & 1) == 0, "retry fault not terminal");
  check(readReg(FAULTS) >= flt0 + 1, "timeout increments faults");
  wr(CTL, 0x5); // release hold ack
  check(runUntil([&]() { return readReg(COMPLETED) == comp1 + 1; }, 200,
                 "retry completion"), "retry completion");
  check(readReg(FLUSH_ASID) == fa1 + 1, "retry clean completion counted");
  check(((readReg(LAST_COMP) >> 11) & 1) == 0, "retry completion not faulted");
  check((readReg(EPOCH) >> 24) >= 1, "total retries counter");
  check(pulses.size() >= 2, "retry re-broadcast");
  check(readReg(DEFERRALS) > 0, "deferral cycles counted");

  // 7. Timeout exhausted with retries=0 -> terminal faulted completion.
  wr(CTL, 0x7);
  setDesc(2, 0x16, 0x0, 0, 1, 2, 0);
  uint32_t to1 = readReg(TIMEOUTS), flt1 = readReg(FAULTS);
  uint32_t comp2 = readReg(COMPLETED), fa2 = readReg(FLUSH_ASID);
  uint32_t epochBefore = readReg(EPOCH) & 0xff;
  pulses.clear();
  wr(DOORBELL, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == comp2 + 1; }, 100,
                 "terminal timeout"), "terminal timeout");
  check(readReg(TIMEOUTS) == to1 + 1 && readReg(FAULTS) == flt1 + 1,
        "terminal timeout counters");
  check((readReg(LAST_FAULT) & 0xff) == 5 &&
        ((readReg(LAST_FAULT) >> 18) & 1) == 1, "terminal fault code 5");
  check(((readReg(LAST_COMP) >> 11) & 1) == 1 &&
        ((readReg(LAST_COMP) >> 12) & 1) == 1, "terminal completion flags");
  check(readReg(FLUSH_ASID) == fa2, "failed descriptor not counted applied");
  check((readReg(EPOCH) & 0xff) == epochBefore, "failed descriptor no epoch");
  check(pulses.size() == 1, "single broadcast before terminal timeout");

  // 8. Stale-epoch suppression: global ahead, ASID queued behind.
  wr(CTL, 0x7);
  wr(IRQ, 3);
  uint32_t stale0 = (readReg(EPOCH) >> 16) & 0xff;
  uint32_t fall0 = readReg(FLUSH_ALL), fasid0 = readReg(FLUSH_ASID);
  uint32_t comp3 = readReg(COMPLETED);
  uint32_t to3 = readReg(TIMEOUTS);
  pulses.clear();
  setDesc(0, 0, 0, 0, 1, 6, 2);
  wr(DOORBELL, 1);
  setDesc(2, 0x32, 0, 0, 1, 6, 2);
  wr(DOORBELL, 1);
  check(runUntil([&]() { return readReg(TIMEOUTS) >= to3 + 1; }, 100,
                 "stale setup timeout"), "stale setup timeout");
  wr(CTL, 0x5); // release hold; retry global completes
  check(runUntil([&]() { return readReg(COMPLETED) == comp3 + 2; }, 200,
                 "stale drain"), "stale drain");
  check(readReg(FLUSH_ALL) == fall0 + 1, "global applied");
  check(readReg(FLUSH_ASID) == fasid0, "stale ASID not re-applied");
  check(((readReg(EPOCH) >> 16) & 0xff) == stale0 + 1,
        "stale completion counter");
  check(((readReg(LAST_COMP) >> 10) & 1) == 1, "last completion stale flag");
  check(pulses.size() >= 1 && pulses[0].scope == 0, "global broadcast only");
  for (const auto &p : pulses)
    check(p.scope == 0, "stale descriptor suppressed broadcast");

  // 9. Drain timeout while localBusy never clears (no broadcast emitted).
  localBusy = true;
  wr(CTL, 0x5);
  setDesc(1, 0, 0x44, 0, 1, 2, 0);
  uint32_t comp4 = readReg(COMPLETED), to4 = readReg(TIMEOUTS);
  uint32_t flt4 = readReg(FAULTS);
  pulses.clear();
  wr(DOORBELL, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == comp4 + 1; }, 100,
                 "drain timeout"), "drain timeout");
  check(readReg(TIMEOUTS) == to4 + 1 && readReg(FAULTS) == flt4 + 1,
        "drain timeout counters");
  check(pulses.empty(), "no broadcast while local busy");
  check(((readReg(LAST_COMP) >> 11) & 1) == 1, "drain timeout faulted");
  localBusy = false;

  std::printf("SUMMARY checks=%d failures=%d cycles=%llu pulses=%zu\n",
              checks, failures, (unsigned long long)cycles, pulses.size());
  delete dut;
  if (failures) {
    std::fprintf(stderr, "FAIL tlb_inv_unit: %d of %d checks failed\n",
                 failures, checks);
    return 1;
  }
  std::printf("PASS tlb_inv_unit: %d checks, %llu cycles\n", checks,
              (unsigned long long)cycles);
  return 0;
}
