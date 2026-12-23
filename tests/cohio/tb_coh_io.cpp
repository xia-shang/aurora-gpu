// Directed Verilator bench for the bounded coherent I/O coordinator.
// Drives the host window with programmable per-master acknowledgement delays
// and an L2 writeback-flush responder, and checks exact ordering/counters.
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

struct Event {
  uint64_t cycle;
  int sel;
  int cmd;
};
static std::vector<Event> events;

static int ackDelay[4] = {1, 3, 2, 4};
static bool ackEnabled[4] = {true, true, true, true};
static int pendingMaster = -1;
static uint64_t ackAt = 0;
static bool l2Active = true;
static int l2Delay = 3;       // -1 => never acknowledge
static bool l2Pending = false;
static uint64_t l2At = 0;
static bool prevL2Req = false;
static int l2Requests = 0;
static std::vector<uint64_t> l2RequestCycles;
static uint64_t l2AckCycles = 0;
// S5.2 fabric-snoop extension responder (fabricMode/snoopAddr/snoopReq/ack).
static bool fabricMode = false;
static uint64_t snoopAddr = 0;
static int snoopDelay = 2;
static bool snoopPending = false;
static uint64_t snoopAt = 0;
static bool prevSnoopReq = false;
static int snoopRequests = 0;
static std::vector<uint64_t> snoopRequestCycles;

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
  dut->eval();
  return dut->io_hostRdata;
}

static void clearCombinationalInputs() {
  dut->io_hostWr = 0;
  dut->io_mstAck = 0;
  dut->io_l2FlushAck = 0;
  dut->io_l2Active = l2Active ? 1 : 0;
  dut->io_fabricMode = fabricMode ? 1 : 0;
  dut->io_snoopAddr = snoopAddr;
  dut->io_snoopAck = 0;
}

// One clock: drive acknowledgements, sample combinational dispatch/flush
// outputs, then advance the rising edge.
static void tick() {
  dut->io_mstAck = 0;
  dut->io_l2FlushAck = 0;
  dut->io_l2Active = l2Active ? 1 : 0;
  dut->io_fabricMode = fabricMode ? 1 : 0;
  dut->io_snoopAddr = snoopAddr;
  dut->io_snoopAck = 0;
  dut->eval();

  // Master ack is a one-cycle pulse after the configured delay while the
  // coordinator holds the selected master.
  bool busy = dut->io_mstBusy;
  int sel = dut->io_mstSel;
  bool sendAck = pendingMaster >= 0 && busy && sel == pendingMaster &&
                 cycles >= ackAt;
  if (sendAck) {
    dut->io_mstAck = 1;
    dut->eval();
  }
  // L2 flush responder: schedule once on the rising edge of the request.
  bool l2Req = dut->io_l2FlushReq;
  if (l2Req && !prevL2Req) {
    l2Requests++;
    l2RequestCycles.push_back(cycles);
    if (l2Active && l2Delay >= 0) {
      l2Pending = true;
      l2At = cycles + (uint64_t)l2Delay;
    }
  }
  bool sendL2 = l2Req && l2Pending && cycles >= l2At;
  if (sendL2) {
    dut->io_l2FlushAck = 1;
    l2AckCycles = cycles;
    dut->eval();
  }
  // Fabric line-snoop responder: acknowledge after snoopDelay cycles while
  // the coordinator holds snoopReq in sSnoop.
  bool snoopReq = dut->io_snoopReq;
  if (snoopReq && !prevSnoopReq) {
    snoopRequests++;
    snoopRequestCycles.push_back(cycles);
    if (snoopDelay >= 0) {
      snoopPending = true;
      snoopAt = cycles + (uint64_t)snoopDelay;
    }
  }
  bool sendSnoop = snoopReq && snoopPending && cycles >= snoopAt;
  if (sendSnoop) {
    dut->io_snoopAck = 1;
    dut->eval();
  }

  if (dut->io_mstStart) {
    Event e;
    e.cycle = cycles;
    e.sel = dut->io_mstSel;
    e.cmd = dut->io_mstCmd;
    events.push_back(e);
    if (ackEnabled[e.sel]) {
      pendingMaster = e.sel;
      ackAt = cycles + (uint64_t)ackDelay[e.sel];
    } else {
      pendingMaster = -1;
    }
  }
  if (sendAck) {
    pendingMaster = -1;
  }
  if (sendL2) {
    l2Pending = false;
  }
  if (!l2Req && !sendL2) {
    l2Pending = false;
  }
  prevL2Req = l2Req;
  if (sendSnoop) {
    snoopPending = false;
  }
  if (!snoopReq && !sendSnoop) {
    snoopPending = false;
  }
  prevSnoopReq = snoopReq;

  dut->clock = 1;
  dut->eval();
  dut->clock = 0;
  dut->eval();
  cycles++;
}

static void wr(int idx, uint32_t value) {
  dut->io_hostWr = 1;
  dut->io_hostAddr = idx & 0x1f;
  dut->io_hostWdata = value;
  tick();
  dut->io_hostWr = 0;
  dut->clock = 0;
  dut->eval();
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

static void setDesc(int cmd, int domain, int epoch, int mask) {
  wr(DESC, makeDesc(cmd, domain, epoch, mask));
}

static void doorbell(int cmd, int domain, int epoch, int mask,
                     int fence = 0, int timeout = 64, int retries = 2) {
  wr(FENCE_SEQ, (uint32_t)fence);
  wr(TIMEOUT, (uint32_t)((timeout & 0xffff) | ((retries & 0xf) << 16)));
  setDesc(cmd, domain, epoch, mask);
  wr(DOORBELL, 1);
}

static void resetDut() {
  dut->reset = 1;
  dut->io_hostWr = 0;
  dut->io_hostAddr = 0;
  dut->io_hostWdata = 0;
  dut->io_mstAck = 0;
  dut->io_l2FlushAck = 0;
  dut->io_l2Active = 1;
  dut->io_fabricMode = 0;
  dut->io_snoopAddr = 0;
  dut->io_snoopAck = 0;
  for (int i = 0; i < 4; i++) {
    dut->clock = 0;
    dut->eval();
    dut->clock = 1;
    dut->eval();
  }
  dut->reset = 0;
  dut->clock = 0;
  dut->eval();
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  l2Pending = false;
  prevL2Req = false;
  pendingMaster = -1;
  ackDelay[0] = 1; ackDelay[1] = 3; ackDelay[2] = 2; ackDelay[3] = 4;
  for (int i = 0; i < 4; i++) ackEnabled[i] = true;
  l2Active = true;
  l2Delay = 3;
  fabricMode = false;
  snoopAddr = 0;
  snoopDelay = 2;
  snoopPending = false;
  prevSnoopReq = false;
  snoopRequests = 0;
  snoopRequestCycles.clear();
}

static void setFaults(int code, int master, int domain, int cmd,
                      bool terminal, int attempt, int seq) {
  uint32_t want = (uint32_t)((code & 0xff) | ((seq & 0xff) << 8) |
                             ((master & 0xf) << 16) |
                             ((domain & 0xf) << 20) |
                             ((cmd & 3) << 24) |
                             ((terminal ? 1 : 0) << 26) |
                             ((attempt & 0x1f) << 27));
  check((readReg(LAST_FAULT) & 0x7ffffffU) == (want & 0x7ffffffU),
        "LAST_FAULT fields");
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCohIoCoordinator;
  resetDut();

  // 1. Capability/reset and disabled reject.
  check(readReg(CAP) == CAP_VALUE, "CAP value");
  check(readReg(CTL) == 0, "CTL reset");
  check((readReg(STATUS) & 0xff) == 0x04, "STATUS reset idle");
  check(readReg(QCOUNT) == 0 && readReg(QSEQ) == 0 &&
        readReg(COMPLETED) == 0 && readReg(IRQ) == 0 &&
        readReg(EPOCH) == 0, "reset counters");
  doorbell(0, 0, 1, 0xf);
  check(readReg(QCOUNT) == 0 && readReg(QSEQ) == 0,
        "disabled doorbell not queued");
  check(readReg(FAULTS) == 1, "disabled fault count");
  setFaults(2, 0, 0, 0, true, 0, 0);

  // Enable + IRQ mask.
  wr(IRQ, 3);
  wr(CTL, 5);
  // Clear the disabled fault pending bit.
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  check((readReg(IRQ) & 0x300) == 0, "W1C clears pending");

  // 2. Invalidate all masters: fixed order and exact acknowledgement counts.
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  doorbell(0, 0, 1, 0xf);
  check(runUntil([&]() { return readReg(COMPLETED) == 1; }, 200,
                 "invalidate completion"), "invalidate completes");
  check(l2Requests == 0, "invalidate did not flush L2");
  check(events.size() == 4, "four master dispatches");
  for (int i = 0; i < 4 && i < (int)events.size(); i++) {
    check(events[i].sel == i && events[i].cmd == 0, "master order/command");
    if (i > 0) {
      check(events[i].cycle > events[i - 1].cycle,
            "dispatches serialized by ack");
    }
  }
  check(readReg(ACK_CP) == 1 && readReg(ACK_CU) == 1 &&
        readReg(ACK_MCU) == 1 && readReg(ACK_DMA) == 1,
        "per-master ack counters");
  check(readReg(INV) == 1 && readReg(FLUSH) == 0 && readReg(FENCE) == 0,
        "command counters");
  check(readReg(QSEQ) == 0x00000101, "tail/ack sequence");
  check((readReg(EPOCH) & 0xff) == 1 &&
        ((readReg(EPOCH) >> 8) & 0xff) == 1, "applied/request epoch");
  check((readReg(LAST_COMP) & 0xff) == 0 &&
        ((readReg(LAST_COMP) >> 8) & 3) == 0 &&
        ((readReg(LAST_COMP) >> 14) & 1) == 0 &&
        ((readReg(LAST_COMP) >> 21) & 0xff) == 1,
        "invalidate completion record");
  check(((readReg(IRQ) >> 8) & 3) == 1, "completion IRQ pending");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 3. Flush: L2 writeback request precedes participant broadcasts/acks.
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  l2Delay = 4;
  doorbell(1, 2, 5, 0x5);
  check(runUntil([&]() { return readReg(COMPLETED) == 2; }, 400,
                 "flush completion"), "flush completes");
  check(l2Requests == 1 && l2RequestCycles.size() == 1,
        "flush issued one L2 writeback");
  check(events.size() == 2 && events[0].sel == 0 && events[0].cmd == 1 &&
        events[1].sel == 2 && events[1].cmd == 1,
        "flush CP then MCU only");
  check(l2RequestCycles[0] <= events[0].cycle,
        "L2 flush requested before participant invalidations");
  check(l2AckCycles <= events[0].cycle,
        "L2 flush acknowledged before participant invalidations");
  check(readReg(FLUSH) == 1, "flush counter");
  check(readReg(ACK_CP) == 2 && readReg(ACK_CU) == 1 &&
        readReg(ACK_MCU) == 2 && readReg(ACK_DMA) == 1,
        "flush ack counters");
  check((readReg(LAST_COMP) & 0xff) == 1 &&
        ((readReg(LAST_COMP) >> 8) & 3) == 1 &&
        ((readReg(LAST_COMP) >> 10) & 0xf) == 2 &&
        ((readReg(LAST_COMP) >> 21) & 0xff) == 5,
        "flush completion record");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 4. Fence sequence + L2 bypass.
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  l2Delay = 2;
  doorbell(2, 1, 3, 0xf, 0x12345678);
  check(runUntil([&]() { return readReg(COMPLETED) == 3; }, 500,
                 "fence completion"), "fence completes");
  check(l2Requests == 1 && events.size() == 4, "fence flush + four acks");
  check(readReg(FENCE) == 1 && readReg(FENCE_ACK) == 0x12345678U,
        "fence ack sequence");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  l2Active = false;
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  doorbell(2, 1, 4, 0xf, 0x99);
  check(runUntil([&]() { return readReg(COMPLETED) == 4; }, 500,
                 "fence bypass completion"), "fence bypass completes");
  check(l2Requests == 0 && events.size() == 4,
        "L2 bypass fence has no L2 request");
  check(readReg(FENCE_ACK) == 0x99, "L2 bypass fence sequence");
  l2Active = true;
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 5. Stale epoch suppression: no traffic and no applied-epoch change.
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  uint32_t epoch0 = readReg(EPOCH);
  uint32_t inv0 = readReg(INV), flush0 = readReg(FLUSH);
  doorbell(1, 1, 3, 0xf);  // same/lower than domain 1 epoch 4
  check(runUntil([&]() { return readReg(COMPLETED) == 5; }, 100,
                 "stale completion"), "stale retires");
  check(events.empty() && l2Requests == 0, "stale emitted no traffic");
  check(readReg(INV) == inv0 && readReg(FLUSH) == flush0,
        "stale did not increment command counters");
  check((readReg(EPOCH) & 0xff) == (epoch0 & 0xff), "stale epoch unchanged");
  check((((readReg(EPOCH) >> 16) & 0xff) ==
         (((epoch0 >> 16) + 1) & 0xff)), "stale count incremented");
  check(((readReg(LAST_COMP) >> 14) & 1) == 1, "stale completion flag");
  check(((readReg(LAST_COMP) >> 10) & 0xf) == 1, "stale domain field");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  // New epoch in same domain and fresh independent domain apply.
  doorbell(0, 1, 5, 0x1);
  check(runUntil([&]() { return readReg(COMPLETED) == 6; }, 200,
                 "new epoch"), "new epoch applies");
  doorbell(0, 3, 0, 0x1);
  check(runUntil([&]() { return readReg(COMPLETED) == 7; }, 200,
                 "fresh domain"), "fresh domain applies");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 6. Malformed / unsupported descriptor matrix.
  uint32_t tail0 = readReg(QSEQ) & 0xff;
  uint32_t faults0 = readReg(FAULTS);
  struct Bad { uint32_t desc; int code; };
  Bad bad[] = {
      {makeDesc(0, 0, 1, 0xf, 1, 0), 1},
      {makeDesc(0, 0, 1, 0xf, 0, 1), 1},
      {makeDesc(3, 0, 1, 0xf), 4},
      {makeDesc(0, 0, 1, 0), 5},
      {makeDesc(0, 0, 1, 0x1f), 5},
      {makeDesc(0, 4, 1, 0xf), 8},
  };
  int nbad = (int)(sizeof(bad) / sizeof(bad[0]));
  for (int i = 0; i < nbad; i++) {
    wr(DESC, bad[i].desc);
    wr(DOORBELL, 1);
    check(readReg(QCOUNT) == 0, "bad descriptor not queued");
    check((readReg(LAST_FAULT) & 0xff) == (uint32_t)bad[i].code,
          "bad descriptor fault code");
    check(((readReg(LAST_FAULT) >> 26) & 1) == 1, "bad descriptor terminal");
    check((readReg(QSEQ) & 0xff) == tail0, "bad descriptor tail unchanged");
  }
  check(readReg(FAULTS) == faults0 + (uint32_t)nbad,
        "bad descriptor fault count");
  check(((readReg(IRQ) >> 8) & 3) == 2, "fault IRQ pending");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 7. Queue full/FIFO ordering with hold and timeout/retry.
  wr(CTL, 7);  // enable + hold + irq
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  doorbell(0, 3, 1, 0x1, 0, 100, 1);
  doorbell(0, 3, 2, 0x1, 0, 100, 0);
  doorbell(0, 3, 3, 0x1, 0, 100, 0);
  doorbell(0, 3, 4, 0x1, 0, 100, 0);
  check(readReg(QCOUNT) == 4, "queue holds four");
  check(((readReg(STATUS) >> 1) & 1) == 1, "status busy");
  wr(DESC, makeDesc(0, 3, 5, 1));
  wr(DOORBELL, 1);
  check((readReg(LAST_FAULT) & 0xff) == 3, "queue full code");
  check(readReg(QCOUNT) == 4, "queue full unchanged");
  uint32_t comp0 = readReg(COMPLETED);
  uint32_t inv_pre = readReg(INV);
  wr(CTL, 5);  // release hold
  check(runUntil([&]() { return readReg(COMPLETED) == comp0 + 4; }, 2000,
                 "FIFO drain"), "FIFO drains");
  check(readReg(INV) == inv_pre + 4, "FIFO applied four invalidates");
  check(readReg(QCOUNT) == 0, "queue drained");
  uint32_t inv_post = readReg(INV);
  check((readReg(QSEQ) & 0xff) == 11 && ((readReg(QSEQ) >> 8) & 0xff) == 11,
        "FIFO tail/ack sequence");
  check((readReg(LAST_COMP) & 0xff) == 10 &&
        ((readReg(LAST_COMP) >> 21) & 0xff) == 4,
        "FIFO last completion record");
  check(readReg(TIMEOUTS) == 1, "one timeout for held ack");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 8. Timeout on MCU ack then retry success with precise evidence.
  ackEnabled[2] = false;
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  uint32_t to0 = readReg(TIMEOUTS);
  uint32_t fault0 = readReg(FAULTS);
  uint32_t completed1 = readReg(COMPLETED);
  uint32_t ack_mcu0 = readReg(ACK_MCU);
  doorbell(0, 0, 9, 0x4, 0, 12, 2);
  check(runUntil([&]() { return readReg(TIMEOUTS) == to0 + 1; }, 400,
                 "MCU timeout"), "MCU timeout observed");
  check(((readReg(STATUS) >> 7) & 1) == 1, "status retrying");
  check((readReg(LAST_FAULT) & 0xff) == 6, "timeout fault code");
  check(((readReg(LAST_FAULT) >> 16) & 0xf) == 3, "timeout master MCU");
  check(((readReg(LAST_FAULT) >> 26) & 1) == 0, "timeout nonterminal");
  check(((readReg(LAST_FAULT) >> 27) & 0x1f) == 1, "timeout attempt 1");
  check(readReg(FAULTS) == fault0 + 1, "timeout fault count");
  check(readReg(ACK_MCU) == ack_mcu0, "no MCU ack while unresponsive");
  ackEnabled[2] = true;
  check(runUntil([&]() { return readReg(COMPLETED) == completed1 + 1; }, 400,
                 "retry completion"), "retry completes");
  check(readReg(INV) == inv_post + 1, "retry applied invalidate");
  check(readReg(ACK_MCU) == ack_mcu0 + 1, "retry ack counted once");
  check(((readReg(LAST_COMP) >> 15) & 1) == 0 &&
        ((readReg(LAST_COMP) >> 17) & 0xf) == 1,
        "retry completion flags/retries");
  check(((readReg(EPOCH) >> 24) & 0xff) == 2, "retry total");
  check(events.size() == 2 && events[0].sel == 2 && events[1].sel == 2,
        "retry re-broadcast only MCU");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));

  // 9. Retry exhausted terminal fault on DMA.
  ackEnabled[3] = false;
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  uint32_t inv_before_term = readReg(INV);
  uint32_t ack_dma_before = readReg(ACK_DMA);
  uint32_t comp_before_term = readReg(COMPLETED);
  doorbell(0, 2, 9, 0x8, 0, 4, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == comp_before_term + 1; },
                 400, "terminal fault"), "terminal fault retires");
  check(readReg(INV) == inv_before_term, "terminal fault did not apply");
  check(readReg(ACK_DMA) == ack_dma_before, "terminal fault no DMA ack");
  check((readReg(LAST_FAULT) & 0xff) == 7, "terminal fault code");
  check(((readReg(LAST_FAULT) >> 16) & 0xf) == 4, "terminal master DMA");
  check(((readReg(LAST_FAULT) >> 20) & 0xf) == 2, "terminal domain");
  check(((readReg(LAST_FAULT) >> 26) & 1) == 1, "terminal flag");
  check(((readReg(LAST_COMP) >> 15) & 1) == 1 &&
        ((readReg(LAST_COMP) >> 16) & 1) == 1, "terminal completion flags");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  ackEnabled[3] = true;

  // 10. L2 flush timeout evidence (master id 5).
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  l2Delay = -1;
  uint32_t comp_before_l2 = readReg(COMPLETED);
  doorbell(1, 0, 11, 0xf, 0, 5, 0);
  check(runUntil([&]() { return readReg(COMPLETED) == comp_before_l2 + 1; },
                 400, "L2 timeout"), "L2 timeout retires");
  check(events.empty(), "L2 timeout never dispatched a master");
  check((readReg(LAST_FAULT) & 0xff) == 7 &&
        ((readReg(LAST_FAULT) >> 16) & 0xf) == 5,
        "L2 timeout last fault master 5");
  check(readReg(FLUSH) == 1, "L2 timeout did not increment flush");
  wr(IRQ, 3 | (1 << 8) | (1 << 9));
  l2Delay = 2;

  // 11. Active-master status and status/IRQ mask/W1C.
  wr(IRQ, 0);
  ackDelay[1] = 10;
  events.clear();
  l2RequestCycles.clear();
  l2Requests = 0;
  uint32_t comp_before_status = readReg(COMPLETED);
  doorbell(0, 0, 12, 0x2, 0, 64, 0);  // CU only
  // step through idle->dispatch->wait
  for (int i = 0; i < 3; i++) tick();
  uint32_t st = readReg(STATUS);
  check(((st >> 1) & 1) == 1 && ((st >> 8) & 0xf) == 2,
        "status busy active master CU id 2");
  check((st & 0x10) == 0 && (st & 0x40) == 0,
        "masked completion IRQ not asserted");
  check(runUntil([&]() { return readReg(COMPLETED) == comp_before_status + 1; },
                 400, "status completion"), "status completion");
  check(readReg(IRQ) == 0x100,
        "completion pending with mask 0");
  check(dut->io_irq == 0, "masked irq output low");
  wr(IRQ, 1);
  check(readReg(IRQ) == 0x101 && dut->io_irq == 1,
        "unmasked irq output high");
  wr(IRQ, 1 | (1 << 8));
  check(readReg(IRQ) == 1 && dut->io_irq == 0,
        "IRQ W1C clear");

  // 12. S5.2 cohFabric line SNOOP extension: ordered L2 clean request (via
  // the top aperture, not l2FlushReq) before per-device shootdown, alignment
  // fault, and cmd 3 still rejected when fabric mode is off.
  {
    events.clear();
    l2RequestCycles.clear();
    l2Requests = 0;
    snoopRequests = 0;
    snoopRequestCycles.clear();
    fabricMode = true;
    snoopAddr = 0x00401000ull;
    snoopDelay = 3;
    uint32_t comp_pre = readReg(COMPLETED);
    uint32_t inv_pre = readReg(INV);
    uint32_t flush_pre = readReg(FLUSH);
    uint32_t fence_pre = readReg(FENCE);
    uint32_t ack_cp_pre = readReg(ACK_CP);
    uint32_t ack_cu_pre = readReg(ACK_CU);
    uint32_t ack_mcu_pre = readReg(ACK_MCU);
    uint32_t ack_dma_pre = readReg(ACK_DMA);
    doorbell(3, 2, 20, 0x5, 0, 64, 0);  // snoop, CP + MCU only
    check(runUntil([&]() { return readReg(COMPLETED) == comp_pre + 1; }, 400,
                   "fabric snoop completion"), "fabric snoop completes");
    check(snoopRequests == 1 && snoopRequestCycles.size() == 1,
          "fabric snoop pulsed one L2 clean request");
    check(l2Requests == 0, "fabric snoop uses line aperture not full flush");
    check(snoopRequestCycles[0] <= events[0].cycle,
          "fabric snoop L2 clean/ack precedes participant shootdown");
    check(events.size() == 2 && events[0].sel == 0 && events[0].cmd == 3 &&
          events[1].sel == 2 && events[1].cmd == 3,
          "fabric snoop per-device mask CP then MCU");
    check(readReg(ACK_CP) == ack_cp_pre + 1 &&
          readReg(ACK_CU) == ack_cu_pre &&
          readReg(ACK_MCU) == ack_mcu_pre + 1 &&
          readReg(ACK_DMA) == ack_dma_pre,
          "fabric snoop per-device ack counters");
    check(readReg(INV) == inv_pre && readReg(FLUSH) == flush_pre &&
          readReg(FENCE) == fence_pre,
          "fabric snoop does not increment invalidate/flush/fence counters");
    check((readReg(LAST_COMP) >> 8 & 3) == 3,
          "fabric snoop completion command field");
    wr(IRQ, 3 | (1 << 8) | (1 << 9));

    // Misaligned snoop line address rejects loudly code 9 with no traffic.
    snoopAddr = 0x00401004ull;
    uint32_t tail_pre = readReg(QSEQ) & 0xff;
    uint32_t faults_pre = readReg(FAULTS);
    wr(DESC, makeDesc(3, 2, 21, 0xf));
    wr(DOORBELL, 1);
    check((readReg(LAST_FAULT) & 0xff) == 9 &&
          ((readReg(LAST_FAULT) >> 26) & 1) == 1,
          "misaligned snoop fault code 9 terminal");
    check(readReg(QCOUNT) == 0 && (readReg(QSEQ) & 0xff) == tail_pre &&
          readReg(FAULTS) == faults_pre + 1,
          "misaligned snoop rejects without queue movement");
    wr(IRQ, 3 | (1 << 8) | (1 << 9));

    // With fabric mode clear cmd 3 is again the unsupported-command fault.
    fabricMode = false;
    doorbell(3, 2, 22, 0xf, 0, 64, 0);
    check((readReg(LAST_FAULT) & 0xff) == 4,
          "cmd 3 unsupported when fabric mode off");
    check(readReg(COMPLETED) == comp_pre + 1,
          "cmd 3 fabric-off reject emits no completion");
    wr(IRQ, 3 | (1 << 8) | (1 << 9));
    fabricMode = true;
  }

  check((readReg(STATUS) & 0x04) == 0x04, "final idle status");
  std::printf("%s coh_io_tb: %d checks, %d failures, %llu cycles\n",
              failures == 0 ? "PASS" : "FAIL", checks, failures,
              (unsigned long long)cycles);
  delete dut;
  return failures == 0 ? 0 : 1;
}
