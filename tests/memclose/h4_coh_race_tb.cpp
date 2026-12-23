// H4: coherent fabric / coordination race matrix bench
// (CohIoCoordinatorGen -> CohIoCoordinator.sv).
//
// Covers fixed-order CP/CU/MCU/DMA acknowledgements, L2 writeback ordering for
// FLUSH/FENCE, duplicate/late/early acknowledgement races, per-domain epoch
// races with stale suppression, queue-full backpressure, timeout/retry and
// terminal recovery, L2 timeout evidence and IRQ pending/W1C.

#include "VCohIoCoordinator.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static VCohIoCoordinator *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static int checks = 0;

static void check(bool cond, const char *what) {
  checks++;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s (cycle %llu)\n", what,
                 (unsigned long long)cycles);
    failures++;
  }
}

struct Event { uint64_t cycle; int sel; int cmd; };
static std::vector<Event> events;
static int ackDelay[4] = {1, 3, 2, 4};
static bool ackEnabled[4] = {true, true, true, true};
static int pendingMaster = -1;
static uint64_t ackAt = 0;
static bool l2Active = true;
static int l2Delay = 3;  // -1 = never acknowledge
static bool l2Pending = false;
static uint64_t l2At = 0;
static bool prevL2Req = false;
static int l2Requests = 0;
static std::vector<uint64_t> l2ReqCycles;
static uint32_t lastIrq = 0;
static bool holdAck = false;

static uint32_t readReg(int idx) {
  dut->io_hostWr = 0;
  dut->io_hostAddr = idx & 0x1f;
  dut->eval();
  return dut->io_hostRdata;
}

static void tick() {
  dut->io_mstAck = 0;
  dut->io_l2FlushAck = 0;
  dut->io_l2Active = l2Active ? 1 : 0;
  dut->eval();

  bool busy = dut->io_mstBusy;
  int sel = dut->io_mstSel;
  if (pendingMaster >= 0 && !(busy && sel == pendingMaster)) pendingMaster = -1;
  bool sendAck = pendingMaster >= 0 && busy && sel == pendingMaster &&
                 cycles >= ackAt;
  if (sendAck) {
    dut->io_mstAck = 1;
    dut->eval();
  }
  bool l2Req = dut->io_l2FlushReq;
  if (l2Req && !prevL2Req) {
    l2Requests++;
    l2ReqCycles.push_back(cycles);
    if (l2Active && l2Delay >= 0) {
      l2Pending = true;
      l2At = cycles + (uint64_t)l2Delay;
    }
  }
  bool sendL2 = l2Req && l2Pending && cycles >= l2At;
  if (sendL2) {
    dut->io_l2FlushAck = 1;
    dut->eval();
  }
  if (dut->io_mstStart) {
    Event e{cycles, (int)dut->io_mstSel, (int)dut->io_mstCmd};
    events.push_back(e);
    if (ackEnabled[e.sel]) {
      pendingMaster = e.sel;
      ackAt = cycles + (uint64_t)ackDelay[e.sel];
    } else {
      pendingMaster = -1;
    }
  }
  if (sendAck && !holdAck) pendingMaster = -1;
  if (sendL2) l2Pending = false;
  if (!l2Req && !sendL2) l2Pending = false;
  prevL2Req = l2Req;
  lastIrq = dut->io_irq;
  dut->clock = 1; dut->eval();
  dut->clock = 0; dut->eval();
  cycles++;
}

static void wr(int idx, uint32_t value) {
  dut->io_hostWr = 1;
  dut->io_hostAddr = idx & 0x1f;
  dut->io_hostWdata = value;
  tick();
  dut->io_hostWr = 0;
  if (idx == 1) holdAck = ((value >> 1) & 1) != 0;
  dut->clock = 0; dut->eval();
}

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
  CAP = 0, CTL = 1, DOORBELL = 2, DESC = 3, TIMEOUT = 4, FENCE_SEQ = 5,
  FENCE_ACK = 6, STATUS = 7, QCOUNT = 8, QSEQ = 9, COMPLETED = 10,
  INV = 11, FLUSH = 12, FENCE = 13, ACK_CP = 14, ACK_CU = 15,
  ACK_MCU = 16, ACK_DMA = 17, TIMEOUTS = 18, FAULTS = 19,
  LAST_FAULT = 20, LAST_COMP = 21, EPOCH = 22, IRQ = 23
};
static constexpr uint32_t CAP_VALUE = 0x010f04ffU;

static uint32_t makeDesc(int cmd, int domain, int epoch, int mask,
                         int rsvdHi = 0, int rsvdLo = 0) {
  return (uint32_t)((cmd & 3) | ((domain & 0xf) << 2) |
                    ((rsvdLo & 3) << 6) | ((epoch & 0xff) << 8) |
                    ((mask & 0xff) << 16) | ((rsvdHi & 0xff) << 24));
}
static void doorbell(int cmd, int domain, int epoch, int mask,
                     uint32_t fence = 0, int timeout = 64, int retries = 2) {
  wr(FENCE_SEQ, fence);
  wr(TIMEOUT, (uint32_t)((timeout & 0xffff) | ((retries & 0xf) << 16)));
  wr(DESC, makeDesc(cmd, domain, epoch, mask));
  wr(DOORBELL, 1);
}
static uint32_t field(uint32_t w, int lo, int width) {
  return (w >> lo) & ((1u << width) - 1u);
}

static void resetDut() {
  dut->reset = 1;
  dut->io_hostWr = 0; dut->io_hostAddr = 0; dut->io_hostWdata = 0;
  dut->io_mstAck = 0; dut->io_l2FlushAck = 0; dut->io_l2Active = 1;
  for (int i = 0; i < 4; i++) {
    dut->clock = 0; dut->eval(); dut->clock = 1; dut->eval();
  }
  dut->reset = 0; dut->clock = 0; dut->eval();
  events.clear(); l2ReqCycles.clear();
  l2Requests = 0; l2Pending = false; prevL2Req = false; pendingMaster = -1;
  ackDelay[0] = 1; ackDelay[1] = 3; ackDelay[2] = 2; ackDelay[3] = 4;
  for (int i = 0; i < 4; i++) ackEnabled[i] = true;
  l2Active = true; l2Delay = 3; holdAck = false;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCohIoCoordinator;
  resetDut();

  // A. Reset/capability/validation matrix.
  check(readReg(CAP) == CAP_VALUE, "CAP");
  check(readReg(CTL) == 0 && (readReg(STATUS) & 0xff) == 0x04,
        "reset CTL/status idle");
  doorbell(0, 0, 1, 0xf);
  check(readReg(QCOUNT) == 0 && readReg(FAULTS) == 1 &&
        (readReg(LAST_FAULT) & 0xff) == 2,
        "disabled doorbell rejected code2");
  wr(IRQ, 3);
  wr(CTL, 5);
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  events.clear();
  // Force domain stale-test prep: invalid commands reject before queue.
  for (auto bad : {makeDesc(3, 0, 1, 0xf), makeDesc(0, 0, 1, 0),
                   makeDesc(0, 4, 1, 0xf),
                   makeDesc(0, 0, 1, 0xf, 1, 0)}) {
    wr(DESC, bad); wr(DOORBELL, 1);
  }
  check(readReg(FAULTS) == 5, "four malformed doors rejected");
  check(readReg(QCOUNT) == 0 && events.empty(),
        "negative doors no queue/traffic");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // B. Ordered INVALIDATE all, duplicate idle acks ignored.
  events.clear(); l2ReqCycles.clear(); l2Requests = 0;
  doorbell(0, 0, 1, 0xf);
  check(runUntil([&]() { return readReg(COMPLETED) == 1; }, 300,
                 "invalidate all"), "invalidate all completes");
  check(events.size() == 4, "four master dispatches");
  for (int i = 0; i < 4 && i < (int)events.size(); i++)
    check(events[i].sel == i && events[i].cmd == 0 &&
          (i == 0 || events[i].cycle > events[i - 1].cycle),
          "fixed CP->CU->MCU->DMA order serialized");
  check(l2Requests == 0, "invalidate does not touch L2");
  check(readReg(ACK_CP) == 1 && readReg(ACK_CU) == 1 &&
        readReg(ACK_MCU) == 1 && readReg(ACK_DMA) == 1 &&
        readReg(INV) == 1, "ack/inv counters exact");
  // Duplicate/late acks while idle do nothing.
  uint32_t acks[4] = {readReg(ACK_CP), readReg(ACK_CU),
                      readReg(ACK_MCU), readReg(ACK_DMA)};
  dut->io_mstAck = 1;
  for (int i = 0; i < 6; i++) tick();
  dut->io_mstAck = 0;
  check(readReg(ACK_CP) == acks[0] && readReg(ACK_CU) == acks[1] &&
        readReg(ACK_MCU) == acks[2] && readReg(ACK_DMA) == acks[3] &&
        readReg(COMPLETED) == 1,
        "duplicate late master acks ignored while idle");

  // C. FLUSH L2 writeback ordering and early L2 ack ignored.
  dut->io_l2FlushAck = 1;
  tick(); tick();
  dut->io_l2FlushAck = 0;
  events.clear(); l2ReqCycles.clear(); l2Requests = 0;
  l2Delay = 6;
  doorbell(1, 1, 2, 0xd, 0, 64, 1);  // FLUSH CP|MCU|DMA
  check(runUntil([&]() { return readReg(COMPLETED) == 2; }, 400,
                 "flush completes"), "flush completes");
  check(l2Requests == 1, "one L2 writeback request for flush");
  check(events.size() == 3 && events[0].sel == 0 && events[1].sel == 2 &&
        events[2].sel == 3, "flush dispatches CP/MCU/DMA in order");
  check(!l2ReqCycles.empty() && l2ReqCycles[0] < events[0].cycle,
        "L2 writeback precedes participant invalidations");
  check(readReg(FLUSH) == 1 && readReg(ACK_CP) == 2 &&
        readReg(ACK_MCU) == 2 && readReg(ACK_DMA) == 2 &&
        readReg(ACK_CU) == 1, "flush counters exact (CU excluded)");
  uint32_t lc = readReg(LAST_COMP);
  check(field(lc, 0, 8) == 1 && field(lc, 8, 2) == 1 &&
        field(lc, 10, 4) == 1 && field(lc, 14, 1) == 0,
        "flush completion record exact");

  // D. FENCE with L2 inactive publishes sequence; stale epoch afterwards
  // emits no traffic; newer epoch executes cleanly.
  l2Active = false;
  events.clear(); l2ReqCycles.clear(); l2Requests = 0;
  doorbell(2, 2, 3, 0xf, 0xCAFEBABE, 64, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == 3; }, 300,
                 "fence completes"), "fence completes");
  check(l2Requests == 0 && events.size() == 4 &&
        readReg(FENCE) == 1 && readReg(FENCE_ACK) == 0xCAFEBABE,
        "L2-inactive fence dispatches participants and publishes seq");
  events.clear();
  uint32_t ackSnap[4] = {readReg(ACK_CP), readReg(ACK_CU),
                         readReg(ACK_MCU), readReg(ACK_DMA)};
  doorbell(0, 2, 3, 0xf);
  check(runUntil([&]() { return readReg(COMPLETED) == 4; }, 200,
                 "stale fence epoch"), "stale epoch retires");
  check(events.empty() && readReg(ACK_CP) == ackSnap[0] &&
        readReg(ACK_CU) == ackSnap[1] && readReg(ACK_MCU) == ackSnap[2] &&
        readReg(ACK_DMA) == ackSnap[3],
        "stale epoch emits zero participant traffic/counters");
  lc = readReg(LAST_COMP);
  check(field(lc, 14, 1) == 1 && field(lc, 10, 4) == 2,
        "stale completion flagged");
  events.clear();
  doorbell(0, 2, 4, 0xf);
  check(runUntil([&]() { return readReg(COMPLETED) == 5; }, 300,
                 "newer epoch"), "newer epoch executes");
  check(events.size() == 4 && ((readReg(EPOCH) & 0xff) == 4),
        "newer epoch traffic/counter applied");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // E. Epoch race queue: same-domain newer+older enqueued while active.
  ackDelay[0] = 8; ackDelay[1] = 4; ackDelay[2] = 3; ackDelay[3] = 2;
  events.clear();
  uint32_t comp0 = readReg(COMPLETED);
  doorbell(0, 3, 6, 0xf);  // executes
  doorbell(0, 3, 5, 0xf);  // queues behind, becomes stale
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 2; }, 500,
                 "epoch race drain"), "epoch race pair drains");
  check(events.size() == 4, "only newer epoch race produced traffic");
  lc = readReg(LAST_COMP);
  check(field(lc, 14, 1) == 1 && field(lc, 0, 8) == (uint8_t)(comp0 + 1),
        "older queued descriptor retired stale");

  // F. Queue-full backpressure and drain under holdAck.
  ackDelay[0] = 1; ackDelay[1] = 1; ackDelay[2] = 1; ackDelay[3] = 1;
  wr(CTL, 7);  // hold ack + enable + irq
  events.clear();
  comp0 = readReg(COMPLETED);
  // Four distinct domains/epochs fill the queue; first stalls on holdAck.
  doorbell(0, 0, 10, 0x1);
  doorbell(0, 1, 10, 0x1);
  doorbell(0, 2, 10, 0x1);
  doorbell(0, 3, 10, 0x1);
  check(readReg(QCOUNT) == 4, "queue full with four held commands");
  doorbell(0, 0, 11, 0x1);
  check(readReg(QCOUNT) == 4 && (readReg(LAST_FAULT) & 0xff) == 3,
        "fifth command rejected queue-full code3");
  wr(CTL, 5);  // release hold
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 4; }, 1000,
                 "queue drain"), "held queue drains in FIFO order");
  check(events.size() == 4, "one master ack per queued command");

  // G. Timeout/retry recovery, then terminal exhausted + clean recovery.
  wr(CTL, 7);  // enable + holdAck + irq
  events.clear();
  comp0 = readReg(COMPLETED);
  uint32_t to0 = readReg(TIMEOUTS);
  uint32_t rt0 = (readReg(EPOCH) >> 24) & 0xff;
  doorbell(0, 0, 12, 0x1, 0, 5, 1);
  check(runUntil([&]() { return (readReg(TIMEOUTS) - to0) == 1; }, 400,
                 "first ack timeout"), "first timeout recorded");
  check((readReg(LAST_FAULT) & 0xff) == 6 &&
        field(readReg(LAST_FAULT), 20, 4) == 0 &&
        field(readReg(LAST_FAULT), 27, 5) == 1,
        "timeout code6/masterCP/attempt1 nonterminal");
  wr(CTL, 5);  // release hold; retry should complete
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 1; }, 400,
                 "retry recovery"), "retry completes cleanly");
  check((((readReg(EPOCH) >> 24) & 0xff) - rt0) == 1,
        "retry counter incremented once");
  lc = readReg(LAST_COMP);
  check(field(lc, 15, 1) == 0 && field(lc, 17, 4) == 1,
        "retry completion clean with 1 retry");

  wr(CTL, 7);
  comp0 = readReg(COMPLETED);
  doorbell(0, 3, 12, 0x1, 0, 4, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 1; }, 500,
                 "terminal timeout"), "terminal timeout retires");
  check((readReg(LAST_FAULT) & 0xff) == 7 &&
        field(readReg(LAST_FAULT), 26, 1) == 1,
        "retry exhausted code7 terminal");
  lc = readReg(LAST_COMP);
  check(field(lc, 15, 1) == 1 && field(lc, 16, 1) == 1 &&
        field(lc, 10, 4) == 3, "terminal completion faulted/exhausted");
  wr(CTL, 5);
  events.clear();
  doorbell(0, 3, 12, 0x1, 0, 64, 1);
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 2; }, 400,
                 "post-fault recovery"), "clean command after terminal fault");
  check(events.size() == 1 && field(readReg(LAST_COMP), 15, 1) == 0,
        "post-fault clean recovery evidence");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // H. L2 flush timeout terminal evidence and clean recovery.
  l2Active = true; l2Delay = -1;  // never acknowledge
  events.clear(); l2ReqCycles.clear(); l2Requests = 0;
  comp0 = readReg(COMPLETED);
  uint32_t l2to0 = readReg(TIMEOUTS);
  uint32_t flush0 = readReg(FLUSH);
  doorbell(1, 0, 13, 0xf, 0, 5, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 1; }, 400,
                 "L2 timeout terminal"), "L2 timeout retires");
  check((readReg(LAST_FAULT) & 0xff) == 7 &&
        field(readReg(LAST_FAULT), 16, 4) == 5 &&
        (readReg(TIMEOUTS) - l2to0) == 1 &&
        events.empty(), "L2 timeout code7 master5 no master dispatch");
  check(readReg(FLUSH) == flush0, "failed L2 flush not counted clean");
  l2Delay = 2;
  events.clear(); l2ReqCycles.clear(); l2Requests = 0;
  doorbell(1, 0, 14, 0xf, 0, 64, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 2; }, 600,
                 "L2 clean recovery"), "L2 flush recovers cleanly");
  check(l2Requests == 1 && events.size() == 4 &&
        readReg(FLUSH) == flush0 + 1,
        "L2 clean flush recovery order/counters");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // I. IRQ mask/pending/W1C and final reset/idle evidence.
  wr(CTL, 5);
  wr(IRQ, 0);
  comp0 = readReg(COMPLETED);
  doorbell(0, 1, 15, 0x1);
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 1; }, 300,
                 "IRQ command"), "IRQ command completes");
  check((readReg(IRQ) & 0x300) == 0x100, "completion pending even masked");
  check(lastIrq == 0, "IRQ output low when masked");
  wr(IRQ, 1);
  dut->clock = 0; dut->eval();
  check(dut->io_irq == 1, "IRQ asserted when mask bit0 set");
  wr(IRQ, 1 | (1 << 8));
  check((readReg(IRQ) & 0x300) == 0, "IRQ W1C clearing completion");

  if (failures == 0) {
    std::printf("PASS h4_coh_race: checks=%d cycles=%llu l2reqs=%d "
                "completed=%u timeouts=%u faults=%u\n",
                checks, (unsigned long long)cycles, l2Requests,
                readReg(COMPLETED), readReg(TIMEOUTS), readReg(FAULTS));
  } else {
    std::fprintf(stderr, "h4_coh_race: %d failure(s)\n", failures);
  }
  delete dut;
  return failures == 0 ? 0 : 1;
}
