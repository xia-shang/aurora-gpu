// Verilator unit testbench for the G7 multi-context command processor.
//
// Unlike tests/cp/cp_tb.cpp (which exercises the legacy single-ring ABI on
// context 0), this bench drives all four hardware contexts and checks:
//
//   * two rings drain independently with per-context heads, fences and IRQs;
//   * per-context WRITE_REG scratch and TIMESTAMP destinations do not alias;
//   * priority scheduling and boundary-first preemption stop a context at a
//     command boundary without losing its head/fence/scratch state;
//   * a fault in one context latches only that context, leaves its head at the
//     faulting command, and lets the other ring finish; clearFault resumes it
//     at the same head;
//   * reset(ctx) clears only that context's runtime state.
//   * the per-context hang watchdog fires only for the context with a command
//     in flight, records head/opcode evidence, leaves the other context
//     running, and never fires for an idle ring; clearFault and reset both
//     recover the wedged context.
//
// Build/run with tests/cp/run_ctx.sh (which elaborates
// hw/build/rtl-cp/CommandProcessor.sv first).

#include "VCommandProcessor.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static constexpr uint64_t MEM_BYTES = 512ull * 1024;
static constexpr uint32_t CFG_COUNT = 4;
static constexpr int MEM_LATENCY = 2;

struct RingCfg {
  uint32_t base = 0;
  uint32_t size = 0;
  uint32_t tail = 0;
  uint64_t fenceSeq = 0;
  uint32_t irqMask = 0;
  uint32_t priority = 0;
  bool enable = false;
  bool preempt = false;
  bool reset = false;
  bool clearFault = false;
  bool irqClear = false;
  uint32_t watchdog = 0;
  // G7.2 per-context page-table state.
  uint32_t ptEnable = 0;
  uint64_t ptSatp = 0;
  uint32_t ptVmid = 0;
  uint32_t engine = 0; // A1c: 0 shared/legacy, 1 graphics, 2 compute
};

static VCommandProcessor *dut;
static uint64_t cycles = 0;
static int failures = 0;
static RingCfg cfg[CFG_COUNT];
static std::vector<uint8_t> mem(MEM_BYTES, 0);

// Memory model (one outstanding line request per CP master: the data master
// and the CP-VM page-table walker master share the same backing store).
static bool memBusy = false;
static int memTimer = 0;
static bool memRespValid = false;
static uint32_t memRespWords[16] = {0};
static bool mmuBusy = false;
static int mmuTimer = 0;
static bool mmuRespValid = false;
static uint32_t mmuRespWords[16] = {0};
static int memWrites = 0;
static int mmuWalkLines = 0;

// Per-context activity counters for scheduler checks.
static uint64_t activeCycles[CFG_COUNT] = {0};
static int activeSwitches = 0;
static int lastActive = -1;

// G7.2 page-table switch evidence. The CP pulses flush-by-ASID only when an
// incoming context reuses the ASID of the previous context with a different
// satp root.
static int flushAsidPulses = 0;
static uint32_t lastFlushAsid = 0xffffffffu;

// A CU completion fault with explicit evidence, driven into the CP. The CP must
// enter its launch-wait state before the WgDone is valid; the drive stays
// asserted until the fault is observed.
struct CuFault {
  uint32_t code = 0;
  uint32_t pc = 0;
  uint32_t lane = 0;
  uint32_t warp = 0;
  uint64_t addr = 0;
  uint32_t access = 0;
};

static bool wgFaultDrive = false;
static CuFault wgFault;
static uint32_t wgFaultId = 0;

static void armWgFault(const CuFault &f, uint32_t wgId) {
  wgFaultDrive = true;
  wgFault = f;
  wgFaultId = wgId;
}
static void disarmWgFault() { wgFaultDrive = false; }

// Sv39 satp: MODE=8, 9-bit ASID, root PPN.
static uint64_t makeSatp(uint64_t root, uint32_t asid) {
  return (uint64_t(8) << 60) | (uint64_t(asid & 0x1ffu) << 44) |
         ((root >> 12) & 0xffffffffffull);
}

static void check(bool cond, const std::string &what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    failures++;
  }
}

static uint32_t get32(uint64_t addr) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++)
    v |= uint32_t(mem[(addr + i) % MEM_BYTES]) << (8 * i);
  return v;
}

static uint64_t get64(uint64_t addr) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++)
    v |= uint64_t(mem[(addr + i) % MEM_BYTES]) << (8 * i);
  return v;
}

static void put32(uint64_t addr, uint32_t v) {
  for (int i = 0; i < 4; i++)
    mem[(addr + i) % MEM_BYTES] = uint8_t((v >> (8 * i)) & 0xff);
}

static void put64(uint64_t addr, uint64_t v) {
  for (int i = 0; i < 8; i++)
    mem[(addr + i) % MEM_BYTES] = uint8_t((v >> (8 * i)) & 0xff);
}

static void putCmd(uint32_t base, uint32_t off, uint32_t opcode, uint16_t flags,
                   uint16_t size, uint64_t payload) {
  const uint64_t a = base + off;
  put32(a + 0, opcode);
  put32(a + 4, uint32_t(flags) | (uint32_t(size) << 16));
  put64(a + 8, payload);
}

// Build a one-entry Sv39 root with a 1 GiB identity leaf for [0, 1 GiB):
// V|R|W|X|A|D = 0xcf, PPN=0. It maps low ring/descriptor/timestamp addresses
// one-to-one so the no-op legal commands in the CP-VM translation test do not
// fault while the test checks satp mux/flush semantics.
static void putIdentityRoot(uint64_t root) {
  for (int i = 0; i < 1024; i++) put32(root + 4 * i, 0);
  put64(root, 0xcfull);
}

static void driveInputs() {
  dut->io_rings_0_enable = cfg[0].enable;
  dut->io_rings_0_base = cfg[0].base;
  dut->io_rings_0_size = cfg[0].size;
  dut->io_rings_0_tail = cfg[0].tail;
  dut->io_rings_0_fenceSeq = cfg[0].fenceSeq;
  dut->io_rings_0_irqMask = cfg[0].irqMask;
  dut->io_rings_0_priority = cfg[0].priority;
  dut->io_rings_0_preempt = cfg[0].preempt;
  dut->io_rings_0_reset = cfg[0].reset;
  dut->io_rings_0_clearFault = cfg[0].clearFault;
  dut->io_rings_0_irqClear = cfg[0].irqClear;
  dut->io_rings_0_watchdog = cfg[0].watchdog;
  dut->io_rings_0_ptEnable = cfg[0].ptEnable;
  dut->io_rings_0_ptSatp = cfg[0].ptSatp;
  dut->io_rings_0_ptVmid = cfg[0].ptVmid;
  dut->io_rings_0_engine = cfg[0].engine;

  dut->io_rings_1_enable = cfg[1].enable;
  dut->io_rings_1_base = cfg[1].base;
  dut->io_rings_1_size = cfg[1].size;
  dut->io_rings_1_tail = cfg[1].tail;
  dut->io_rings_1_fenceSeq = cfg[1].fenceSeq;
  dut->io_rings_1_irqMask = cfg[1].irqMask;
  dut->io_rings_1_priority = cfg[1].priority;
  dut->io_rings_1_preempt = cfg[1].preempt;
  dut->io_rings_1_reset = cfg[1].reset;
  dut->io_rings_1_clearFault = cfg[1].clearFault;
  dut->io_rings_1_irqClear = cfg[1].irqClear;
  dut->io_rings_1_watchdog = cfg[1].watchdog;
  dut->io_rings_1_ptEnable = cfg[1].ptEnable;
  dut->io_rings_1_ptSatp = cfg[1].ptSatp;
  dut->io_rings_1_ptVmid = cfg[1].ptVmid;
  dut->io_rings_1_engine = cfg[1].engine;

  dut->io_rings_2_enable = cfg[2].enable;
  dut->io_rings_2_base = cfg[2].base;
  dut->io_rings_2_size = cfg[2].size;
  dut->io_rings_2_tail = cfg[2].tail;
  dut->io_rings_2_fenceSeq = cfg[2].fenceSeq;
  dut->io_rings_2_irqMask = cfg[2].irqMask;
  dut->io_rings_2_priority = cfg[2].priority;
  dut->io_rings_2_preempt = cfg[2].preempt;
  dut->io_rings_2_reset = cfg[2].reset;
  dut->io_rings_2_clearFault = cfg[2].clearFault;
  dut->io_rings_2_irqClear = cfg[2].irqClear;
  dut->io_rings_2_watchdog = cfg[2].watchdog;
  dut->io_rings_2_ptEnable = cfg[2].ptEnable;
  dut->io_rings_2_ptSatp = cfg[2].ptSatp;
  dut->io_rings_2_ptVmid = cfg[2].ptVmid;
  dut->io_rings_2_engine = cfg[2].engine;

  dut->io_rings_3_enable = cfg[3].enable;
  dut->io_rings_3_base = cfg[3].base;
  dut->io_rings_3_size = cfg[3].size;
  dut->io_rings_3_tail = cfg[3].tail;
  dut->io_rings_3_fenceSeq = cfg[3].fenceSeq;
  dut->io_rings_3_irqMask = cfg[3].irqMask;
  dut->io_rings_3_priority = cfg[3].priority;
  dut->io_rings_3_preempt = cfg[3].preempt;
  dut->io_rings_3_reset = cfg[3].reset;
  dut->io_rings_3_clearFault = cfg[3].clearFault;
  dut->io_rings_3_irqClear = cfg[3].irqClear;
  dut->io_rings_3_watchdog = cfg[3].watchdog;
  dut->io_rings_3_ptEnable = cfg[3].ptEnable;
  dut->io_rings_3_ptSatp = cfg[3].ptSatp;
  dut->io_rings_3_ptVmid = cfg[3].ptVmid;
  dut->io_rings_3_engine = cfg[3].engine;

  dut->io_clockCount = cycles;

  dut->io_mem_req_ready = memBusy ? 0 : 1;
  dut->io_mem_resp_valid = memRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = memRespWords[i];
  dut->io_mem_resp_bits_id = 0;
  dut->io_mmuMem_req_ready = mmuBusy ? 0 : 1;
  dut->io_mmuMem_resp_valid = mmuRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++) dut->io_mmuMem_resp_bits_data[i] = mmuRespWords[i];
  dut->io_mmuMem_resp_bits_id = 0;
  dut->io_vmFlush = 0;
  dut->io_vmFlushAsid = 0;
  dut->io_vmFlushAsidVal = 0;

  dut->io_launch_ready = 1;
  dut->io_wgDone_valid = wgFaultDrive ? 1 : 0;
  dut->io_wgDone_bits_wgId = wgFaultId;
  dut->io_wgDone_bits_fault = wgFaultDrive ? 1 : 0;
  dut->io_wgDone_bits_faultCode = wgFaultDrive ? wgFault.code : 0;
  dut->io_wgDone_bits_faultPc = wgFaultDrive ? wgFault.pc : 0;
  dut->io_wgDone_bits_faultLane = wgFaultDrive ? wgFault.lane : 0;
  dut->io_wgDone_bits_faultWarp = wgFaultDrive ? wgFault.warp : 0;
  dut->io_wgDone_bits_faultAddr = wgFaultDrive ? wgFault.addr : 0;
  dut->io_wgDone_bits_faultAccess = wgFaultDrive ? wgFault.access : 0;

  dut->io_raster_busy = 0;
  dut->io_raster_done = 0;
  dut->io_raster_fragCount = 0;
  dut->io_raster_fault = 0;

  dut->io_rop_busy = 0;
  dut->io_rop_done = 0;
  dut->io_rop_fault = 0;
  dut->io_rop_passed = 0;
}

static void serveMemory(uint64_t addr, bool write, uint64_t strb,
                        const uint32_t *wdata, uint32_t *rwords) {
  if (write) {
    for (int i = 0; i < 64; i++) {
      if (strb & (uint64_t(1) << i)) {
        const uint32_t w = wdata[i / 4];
        mem[(addr + i) % MEM_BYTES] = uint8_t((w >> (8 * (i % 4))) & 0xff);
      }
    }
    for (int i = 0; i < 16; i++) rwords[i] = 0;
  } else {
    for (int i = 0; i < 16; i++) rwords[i] = get32(addr + 4 * i);
  }
}

static void onMemoryRequest() {
  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write;
  const uint64_t strb = dut->io_mem_req_bits_strb;
  uint32_t wdata[16];
  for (int i = 0; i < 16; i++) wdata[i] = dut->io_mem_req_bits_data[i];
  if (write) memWrites++;
  serveMemory(addr, write, strb, wdata, memRespWords);
  memBusy = true;
  memTimer = MEM_LATENCY;
  memRespValid = false;
}

static void onMmuMemoryRequest() {
  mmuWalkLines++;
  const uint64_t addr = dut->io_mmuMem_req_bits_addr;
  const bool write = dut->io_mmuMem_req_bits_write;
  const uint64_t strb = dut->io_mmuMem_req_bits_strb;
  uint32_t wdata[16];
  for (int i = 0; i < 16; i++) wdata[i] = dut->io_mmuMem_req_bits_data[i];
  serveMemory(addr, write, strb, wdata, mmuRespWords);
  mmuBusy = true;
  mmuTimer = MEM_LATENCY;
  mmuRespValid = false;
}

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  dut->eval();

  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  const bool mmuFire = dut->io_mmuMem_req_valid && dut->io_mmuMem_req_ready;
  const bool mmuRespFire = dut->io_mmuMem_resp_valid && dut->io_mmuMem_resp_ready;
  if (memFire) onMemoryRequest();
  if (mmuFire) onMmuMemoryRequest();

  const int active = dut->io_busy ? int(dut->io_activeCtx) : -1;
  if (active >= 0) activeCycles[active]++;
  if (active >= 0 && active != lastActive) {
    activeSwitches++;
    lastActive = active;
  }
  if (dut->io_mmuFlushAsid) {
    flushAsidPulses++;
    lastFlushAsid = dut->io_mmuFlushAsidVal;
  }

  dut->clock = 1;
  dut->eval();
  cycles++;

  if (memRespFire) {
    memBusy = false;
    memRespValid = false;
    memTimer = 0;
  } else if (memBusy && !memRespValid) {
    if (memTimer > 0) memTimer--;
    if (memTimer == 0) memRespValid = true;
  }
  if (mmuRespFire) {
    mmuBusy = false;
    mmuRespValid = false;
    mmuTimer = 0;
  } else if (mmuBusy && !mmuRespValid) {
    if (mmuTimer > 0) mmuTimer--;
    if (mmuTimer == 0) mmuRespValid = true;
  }
}

static void resetDut() {
  for (int i = 0; i < 4; i++) {
    dut->clock = 0;
    dut->eval();
    dut->reset = 1;
    driveInputs();
    dut->eval();
    dut->clock = 1;
    dut->eval();
    cycles++;
  }
  dut->reset = 0;
  dut->eval();
}

static uint32_t head(int c) {
  switch (c) {
  case 0: return dut->io_ringStatus_0_head;
  case 1: return dut->io_ringStatus_1_head;
  case 2: return dut->io_ringStatus_2_head;
  default: return dut->io_ringStatus_3_head;
  }
}
static bool fault(int c) {
  switch (c) {
  case 0: return dut->io_ringStatus_0_fault;
  case 1: return dut->io_ringStatus_1_fault;
  case 2: return dut->io_ringStatus_2_fault;
  default: return dut->io_ringStatus_3_fault;
  }
}
static uint32_t faultCode(int c) {
  switch (c) {
  case 0: return dut->io_ringStatus_0_faultCode;
  case 1: return dut->io_ringStatus_1_faultCode;
  case 2: return dut->io_ringStatus_2_faultCode;
  default: return dut->io_ringStatus_3_faultCode;
  }
}
static uint64_t fenceAck(int c) {
  switch (c) {
  case 0: return dut->io_ringStatus_0_fenceAck;
  case 1: return dut->io_ringStatus_1_fenceAck;
  case 2: return dut->io_ringStatus_2_fenceAck;
  default: return dut->io_ringStatus_3_fenceAck;
  }
}
static uint32_t irqStatus(int c) {
  switch (c) {
  case 0: return dut->io_ringStatus_0_irqStatus;
  case 1: return dut->io_ringStatus_1_irqStatus;
  case 2: return dut->io_ringStatus_2_irqStatus;
  default: return dut->io_ringStatus_3_irqStatus;
  }
}
static bool irq(int c) {
  switch (c) {
  case 0: return dut->io_irq_0;
  case 1: return dut->io_irq_1;
  case 2: return dut->io_irq_2;
  default: return dut->io_irq_3;
  }
}
static bool hang(int c) {
  switch (c) {
  case 0: return dut->io_ringStatus_0_hang;
  case 1: return dut->io_ringStatus_1_hang;
  case 2: return dut->io_ringStatus_2_hang;
  default: return dut->io_ringStatus_3_hang;
  }
}
static uint32_t hangHead(int c) {
  switch (c) {
  case 0: return dut->io_ringStatus_0_hangHead;
  case 1: return dut->io_ringStatus_1_hangHead;
  case 2: return dut->io_ringStatus_2_hangHead;
  default: return dut->io_ringStatus_3_hangHead;
  }
}
static uint32_t hangOpcode(int c) {
  switch (c) {
  case 0: return dut->io_ringStatus_0_hangOpcode;
  case 1: return dut->io_ringStatus_1_hangOpcode;
  case 2: return dut->io_ringStatus_2_hangOpcode;
  default: return dut->io_ringStatus_3_hangOpcode;
  }
}
// G7.6b precise fault evidence accessors.
static bool evValid(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_valid;
  case 1: return dut->io_faultEvidence_1_valid;
  case 2: return dut->io_faultEvidence_2_valid;
  default: return dut->io_faultEvidence_3_valid;
  }
}
static uint32_t evCtx(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_ctxId;
  case 1: return dut->io_faultEvidence_1_ctxId;
  case 2: return dut->io_faultEvidence_2_ctxId;
  default: return dut->io_faultEvidence_3_ctxId;
  }
}
static uint32_t evPc(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_pc;
  case 1: return dut->io_faultEvidence_1_pc;
  case 2: return dut->io_faultEvidence_2_pc;
  default: return dut->io_faultEvidence_3_pc;
  }
}
static uint32_t evLane(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_lane;
  case 1: return dut->io_faultEvidence_1_lane;
  case 2: return dut->io_faultEvidence_2_lane;
  default: return dut->io_faultEvidence_3_lane;
  }
}
static uint32_t evWarp(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_warp;
  case 1: return dut->io_faultEvidence_1_warp;
  case 2: return dut->io_faultEvidence_2_warp;
  default: return dut->io_faultEvidence_3_warp;
  }
}
static uint64_t evAddr(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_addr;
  case 1: return dut->io_faultEvidence_1_addr;
  case 2: return dut->io_faultEvidence_2_addr;
  default: return dut->io_faultEvidence_3_addr;
  }
}
static uint32_t evAccess(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_access;
  case 1: return dut->io_faultEvidence_1_access;
  case 2: return dut->io_faultEvidence_2_access;
  default: return dut->io_faultEvidence_3_access;
  }
}
static uint32_t evOpcode(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_opcode;
  case 1: return dut->io_faultEvidence_1_opcode;
  case 2: return dut->io_faultEvidence_2_opcode;
  default: return dut->io_faultEvidence_3_opcode;
  }
}

static uint32_t scratch(int c, int i) {
  switch (c * 8 + i) {
  case 0: return dut->io_scratch_0_0;
  case 1: return dut->io_scratch_0_1;
  case 2: return dut->io_scratch_0_2;
  case 3: return dut->io_scratch_0_3;
  case 8: return dut->io_scratch_1_0;
  case 10: return dut->io_scratch_1_2;
  case 11: return dut->io_scratch_1_3;
  case 16: return dut->io_scratch_2_0;
  case 19: return dut->io_scratch_2_3;
  case 24: return dut->io_scratch_3_0;
  case 27: return dut->io_scratch_3_3;
  default: return 0;
  }
}

static void pulseClearFault(int c) {
  cfg[c].clearFault = true;
  step();
  cfg[c].clearFault = false;
  step();
}

static void pulseReset(int c) {
  cfg[c].reset = true;
  step();
  cfg[c].reset = false;
  step();
}

static bool drained(int c) {
  return head(c) == cfg[c].tail && !dut->io_busy;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCommandProcessor;

  // ---- ring images -------------------------------------------------------
  const uint32_t B0 = 0x1000, B1 = 0x2000, B2 = 0x3000;
  const uint64_t TS0 = 0x4000, TS1 = 0x4100;

  // Context 0: NOP, FENCE 0x11, WRITE_REG scratch[3]=0xC0, TIMESTAMP.
  putCmd(B0, 0x00, 0, 0, 0, 0);
  putCmd(B0, 0x10, 5, 0, 0, 0x11);
  putCmd(B0, 0x20, 8, 0, 0, (uint64_t(3) << 32) | 0xC0u);
  putCmd(B0, 0x30, 7, 0, 0, TS0);

  // Context 1: WRITE_REG scratch[3]=0xC1, FENCE 0xAA, TIMESTAMP, FENCE 0xBB.
  putCmd(B1, 0x00, 8, 0, 0, (uint64_t(3) << 32) | 0xC1u);
  putCmd(B1, 0x10, 5, 0, 0, 0xAA);
  putCmd(B1, 0x20, 7, 0, 0, TS1);
  putCmd(B1, 0x30, 5, 0, 0, 0xBB);

  // Context 2 is configured but its doorbell stays down (never scheduled).
  putCmd(B2, 0x00, 0, 0, 0, 0);

  cfg[0].base = B0; cfg[0].size = 0x100; cfg[0].tail = 0x40;
  cfg[0].fenceSeq = 0x77; cfg[0].irqMask = 0xF; cfg[0].enable = true;
  cfg[1].base = B1; cfg[1].size = 0x100; cfg[1].tail = 0x40;
  cfg[1].fenceSeq = 0x88; cfg[1].irqMask = 0xF; cfg[1].enable = true;
  cfg[1].priority = 3; // context 1 wins priority ties
  cfg[2].base = B2; cfg[2].size = 0x100; cfg[2].tail = 0x00;
  cfg[2].irqMask = 0xF; cfg[2].enable = true;

  resetDut();

  // Context 0 (and every other context) resets to the legacy physical-address
  // ABI: translation disabled, satp 0. A single-ring driver is unaffected.
  check(!dut->io_mmuEnable && dut->io_mmuSatp == 0 && dut->io_mmuVmid == 0,
        "contexts default to the legacy MMU-bypass ABI");

  // ---- phase 1: priority schedules ctx1, preempt at a command boundary ---
  bool preempted = false;
  for (uint64_t i = 0; i < 20000 && !preempted; i++) {
    step();
    if (!fault(0) && !fault(1) && head(1) == 0x10) {
      cfg[1].preempt = true; // boundary-first: the current command finished
      preempted = true;
    }
  }
  check(preempted, "ctx1 reached its first command boundary");
  // Let ctx0 drain while ctx1 is held out of the runnable set. The CP is idle
  // for one cycle between commands, so wait on the head, not on `busy`.
  for (uint64_t i = 0; i < 40000 && head(0) != cfg[0].tail; i++) step();

  check(!fault(0), "ctx0 did not fault while ctx1 was preempted");
  check(!fault(1), "ctx1 did not fault on preemption");
  check(head(0) == 0x40, "ctx0 drained to its tail");
  check(head(1) == 0x10, "ctx1 stopped exactly at the command boundary");
  check(fenceAck(0) == 0x11, "ctx0 fence ack is its own sequence");
  check(fenceAck(1) == 0x00, "ctx1 fence ack unaffected by ctx0");
  check(scratch(0, 3) == 0xC0, "ctx0 WRITE_REG scratch[3]");
  check(scratch(1, 3) == 0xC1, "ctx1 WRITE_REG scratch[3] (executed before the boundary)");
  check(activeSwitches >= 2, "scheduler switched between contexts");

  // ---- phase 2: resume ctx1; state was preserved across the switch -------
  cfg[1].preempt = false;
  for (uint64_t i = 0; i < 40000 && !(drained(0) && drained(1)); i++) step();
  check(head(0) == 0x40, "ctx0 still at its tail after resuming ctx1");
  check(head(1) == 0x40, "ctx1 drained after preemption cleared");
  check(fenceAck(1) == 0xBB, "ctx1 resumed at its saved head and reached its last fence");
  check(fenceAck(0) == 0x11, "ctx0 fence ack stayed independent");
  check(scratch(1, 3) == 0xC1, "ctx1 scratch survived the context switch");
  check(get64(TS0) != 0, "ctx0 TIMESTAMP wrote");
  check(get64(TS1) != 0, "ctx1 TIMESTAMP wrote");
  check(irqStatus(0) & 0x4, "ctx0 fence IRQ set");
  check(irqStatus(1) & 0x4, "ctx1 fence IRQ set");
  check(irq(0) && irq(1), "per-context IRQ outputs asserted");

  // ---- phase 3: fault in ctx1 is contained; ctx0 keeps draining ----------
  // ctx0: NOP + FENCE 0x12; ctx1: bad opcode -> fault, then NOP.
  putCmd(B0, 0x40, 0, 0, 0, 0);
  putCmd(B0, 0x50, 5, 0, 0, 0x12);
  putCmd(B1, 0x40, 0xEE, 0, 0, 0); // unknown opcode, size 0
  putCmd(B1, 0x50, 0, 0, 0, 0);
  cfg[0].tail = 0x60;
  cfg[1].tail = 0x60;
  for (uint64_t i = 0; i < 40000 && !drained(0); i++) step();
  // The faulted context is removed from the runnable set, so the CP goes idle.
  for (uint64_t i = 0; i < 2000 && dut->io_busy; i++) step();

  check(head(0) == 0x60, "ctx0 drained despite ctx1's fault");
  check(fenceAck(0) == 0x12, "ctx0 fence advanced after ctx1 fault");
  check(fault(1), "ctx1 fault latched");
  check(faultCode(1) == 0x40, "ctx1 fault code is BadCommand");
  check(head(1) == 0x40, "ctx1 head did not advance past the faulting command");
  check(!fault(0), "ctx0 fault latch is isolated");
  check(!fault(2) && !fault(3), "inactive contexts did not fault");
  check(head(2) == 0 && head(3) == 0, "inactive contexts never ran");
  check(scratch(0, 3) == 0xC0, "ctx1 fault did not corrupt ctx0 scratch");

  // ---- phase 4: repair ctx1 and resume at the same head ------------------
  putCmd(B1, 0x40, 0, 0, 0, 0);
  putCmd(B1, 0x50, 5, 0, 0, 0xCC);
  pulseClearFault(1);
  for (uint64_t i = 0; i < 40000 && !drained(1); i++) step();
  check(!fault(1), "ctx1 fault cleared");
  check(head(1) == 0x60, "ctx1 resumed at the saved head and drained");
  check(fenceAck(1) == 0xCC, "ctx1 resumed with a new fence sequence");
  check(head(0) == 0x60 && fenceAck(0) == 0x12, "ctx0 state untouched by ctx1 recovery");

  // ---- phase 5: reset(ctx0) clears only ctx0 -----------------------------
  cfg[0].enable = false; // keep the reset ring from replaying
  pulseReset(0);
  check(head(0) == 0, "ctx0 reset cleared its head");
  check(fenceAck(0) == 0, "ctx0 reset cleared its fence ack");
  check(irqStatus(0) == 0, "ctx0 reset cleared its IRQ status");
  check(scratch(0, 3) == 0, "ctx0 reset cleared its scratch");
  check(head(1) == 0x60, "ctx0 reset did not touch ctx1 head");
  check(fenceAck(1) == 0xCC, "ctx0 reset did not touch ctx1 fence");
  check(scratch(1, 3) == 0xC1, "ctx0 reset did not touch ctx1 scratch");
  check(!fault(1), "ctx0 reset did not touch ctx1 fault state");

  // ---- phase 6: equal priority round-robin drains both rings -------------
  // Rebuild both rings with a short command pair and equal priority. Keep
  // both contexts disabled until every ring line is published: the CP fetches
  // a line per command, so enabling early can observe a half-written ring.
  cfg[0].enable = false;
  cfg[0].tail = 0x20;
  cfg[0].fenceSeq = 0x55;
  // Context 1 is enabled with an old head at 0x60; reset it while disabled so
  // the new short ring starts at offset 0.
  cfg[1].enable = false;
  pulseReset(1);
  cfg[1].priority = 0;
  cfg[1].tail = 0x20;
  cfg[1].fenceSeq = 0x66;
  putCmd(B0, 0x00, 8, 0, 0, (uint64_t(3) << 32) | 0xC5u);
  putCmd(B0, 0x10, 5, 0, 0, 0x21);
  putCmd(B1, 0x00, 0, 0, 0, 0);
  putCmd(B1, 0x10, 5, 0, 0, 0x31);
  cfg[1].enable = true;
  cfg[0].enable = true;

  const uint64_t beforeActive0 = activeCycles[0];
  const uint64_t beforeActive1 = activeCycles[1];
  for (uint64_t i = 0; i < 40000 && !(head(0) == 0x20 && head(1) == 0x20 && !dut->io_busy); i++)
    step();
  check(head(0) == 0x20 && head(1) == 0x20, "round-robin drained both rings");
  check(fenceAck(0) == 0x21 && fenceAck(1) == 0x31, "round-robin fences are per context");
  check(scratch(0, 3) == 0xC5, "ctx0 scratch rewritten after its reset");
  check(activeCycles[0] > beforeActive0, "ctx0 received scheduler cycles");
  check(activeCycles[1] > beforeActive1, "ctx1 received scheduler cycles");

  // ---- phase 7: reset aborts an in-flight command of only that context ---
  // ctx1 starts a DISPATCH that never completes (no wgDone), with ctx0's
  // NOP+FENCE queued behind it. The CP executes one command at a time, so
  // ctx0 must not advance while ctx1's launch hangs. reset(ctx1) aborts that
  // command without a fault and lets ctx0 drain; ctx1 keeps head 0 and does
  // not replay because its doorbell is lowered at the same time.
  putCmd(B0, 0x20, 0, 0, 0, 0);
  putCmd(B0, 0x30, 5, 0, 0, 0x45);
  putCmd(B1, 0x20, 1, 0, 64, 0x5000); // DISPATCH, descriptor line at 0x5000
  // DISPATCH descriptor: code/const/entry, grid 1x1x1, block 32x1x1.
  put32(0x5000, 0x100);
  put64(0x5008, 0);
  put32(0x5020, 1);
  put32(0x5024, 1);
  put32(0x5028, 1);
  put32(0x502c, 32);
  put32(0x5030, 1);
  put32(0x5034, 1);
  cfg[0].tail = 0x40;
  cfg[0].fenceSeq = 0x45;
  cfg[0].priority = 0;
  cfg[0].enable = true;
  cfg[1].tail = 0x30;
  cfg[1].priority = 3; // ctx1's hung DISPATCH must win the scheduler
  cfg[1].enable = true;

  bool ctx1Started = false;
  for (uint64_t i = 0; i < 40000 && !ctx1Started; i++) {
    step();
    ctx1Started = dut->io_ringStatus_1_busy;
  }
  check(ctx1Started, "ctx1 DISPATCH started and waits for wgDone");
  check(dut->io_activeCtx == 1, "ctx1 owns the in-flight command");
  // A hung command holds the whole CP, so the queued ctx0 ring is stuck.
  for (int i = 0; i < 200; i++) step();
  check(head(0) == 0x20, "ctx0 is blocked behind ctx1's in-flight command");
  check(head(1) == 0x20, "ctx1 head is still at its DISPATCH");

  // Host lowers the doorbell and resets ctx1 while the command is in flight.
  cfg[1].tail = 0;
  pulseReset(1);
  check(head(1) == 0, "reset aborted ctx1 and cleared its head");
  check(fenceAck(1) == 0, "reset cleared ctx1 fence ack");
  check(irqStatus(1) == 0, "reset cleared ctx1 IRQ status");
  check(scratch(1, 3) == 0, "reset cleared ctx1 scratch");
  check(!fault(1), "reset aborted ctx1 without latching a fault");
  check(head(0) == 0x20, "reset did not touch ctx0 state");
  check(scratch(0, 3) == 0xC5, "reset did not touch ctx0 scratch");

  // The aborted context is out of the runnable set, so ctx0 now drains.
  for (uint64_t i = 0; i < 40000 && head(0) != 0x40; i++) step();
  check(head(0) == 0x40, "ctx0 continued and drained after ctx1's reset");
  check(fenceAck(0) == 0x45, "ctx0 fence advanced after ctx1's reset");
  check(!fault(0), "ctx0 did not fault during ctx1's reset");
  check(head(1) == 0, "ctx1 stayed idle at the cleared head");
  check(!dut->io_ringStatus_1_busy, "reset left no ctx1 command in flight");

  // ---- phase 8: per-context hang watchdog fires for the wedged context ----
  // ctx1 replays NOP/FENCE and then starts the never-completing DISPATCH at
  // 0x20 with a 200-cycle watchdog. ctx0 has a NOP/FENCE pair queued behind it.
  // The watchdog must latch fault 0x48 with the head/opcode evidence, leave
  // ctx0 healthy, and let ctx0 drain once ctx1 leaves the runnable set.
  putCmd(B0, 0x40, 0, 0, 0, 0);
  putCmd(B0, 0x50, 5, 0, 0, 0x46);
  cfg[0].enable = true;
  cfg[0].tail = 0x60;
  cfg[0].fenceSeq = 0x46;
  cfg[0].priority = 0;
  cfg[1].watchdog = 200;
  cfg[1].tail = 0x40;
  cfg[1].priority = 3; // the hung DISPATCH wins the scheduler
  cfg[1].enable = true;

  bool ctx1HangStarted = false;
  for (uint64_t i = 0; i < 40000 && !ctx1HangStarted; i++) {
    step();
    ctx1HangStarted =
        dut->io_ringStatus_1_busy && head(1) == 0x20 && !fault(1);
  }
  check(ctx1HangStarted, "ctx1 started the hung DISPATCH");
  check(dut->io_activeCtx == 1, "ctx1 owns the hung command");
  const uint64_t hangStart = cycles;

  for (uint64_t i = 0; i < 4000 && !fault(1); i++) step();
  check(fault(1), "hang watchdog latched a fault");
  check(faultCode(1) == 0x48, "hang fault code is 0x48");
  check(hang(1), "per-context hang status is set");
  check(hangHead(1) == 0x20, "hang evidence records the command head");
  check(hangOpcode(1) == 1, "hang evidence records the DISPATCH opcode");
  check((irqStatus(1) & 0x2) != 0 && irq(1), "hang raised the fault IRQ");
  check((cycles - hangStart) >= 180 && (cycles - hangStart) <= 240,
        "hang fired at the configured threshold");
  check(head(1) == 0x20, "hung command did not advance ctx1 head");
  check(!hang(0) && !hang(2) && !hang(3),
        "hang status is isolated to the wedged context");
  check(!fault(0), "ctx0 did not inherit the hang fault");
  check(head(0) == 0x40, "ctx0 was blocked behind the hung command");

  // Removing ctx1 from the runnable set lets the other ring finish.
  for (uint64_t i = 0; i < 40000 && head(0) != 0x60; i++) step();
  check(head(0) == 0x60, "ctx0 continued after ctx1's hang");
  check(fenceAck(0) == 0x46, "ctx0 fence advanced after ctx1's hang");

  // ---- phase 8b: clearFault recovers the hung context ---------------------
  putCmd(B1, 0x20, 0, 0, 0, 0);         // repair the wedged head
  putCmd(B1, 0x30, 5, 0, 0, 0x47);
  pulseClearFault(1);
  check(!fault(1), "clearFault cleared the hang fault");
  check(!hang(1), "clearFault cleared the hang status");
  check(hangHead(1) == 0 && hangOpcode(1) == 0,
        "clearFault cleared the hang evidence");
  for (uint64_t i = 0; i < 40000 && head(1) != 0x40; i++) step();
  check(head(1) == 0x40, "ctx1 resumed at the saved head and drained");
  check(fenceAck(1) == 0x47, "ctx1 resumed with the repaired fence");
  check(!fault(0) && head(0) == 0x60, "ctx0 was untouched by the recovery");

  // The watchdog stays armed after recovery; an idle ring must not fire.
  for (int i = 0; i < 600; i++) step();
  check(!fault(1) && !hang(1), "armed watchdog does not fire on an idle ring");

  // ---- phase 9: per-context reset recovers a second hang ------------------
  putCmd(B1, 0x40, 1, 0, 64, 0x5000); // hung DISPATCH again
  putCmd(B1, 0x50, 0, 0, 0, 0);
  cfg[1].watchdog = 120;
  cfg[1].tail = 0x60;
  cfg[1].priority = 3;
  cfg[1].enable = true;
  bool secondHangStarted = false;
  for (uint64_t i = 0; i < 40000 && !secondHangStarted; i++) {
    step();
    secondHangStarted =
        dut->io_ringStatus_1_busy && head(1) == 0x40 && !fault(1);
  }
  check(secondHangStarted, "ctx1 started the second hung DISPATCH");
  for (uint64_t i = 0; i < 4000 && !fault(1); i++) step();
  check(faultCode(1) == 0x48, "second hang latched fault 0x48");
  check(hangHead(1) == 0x40 && hangOpcode(1) == 1,
        "second hang recorded head/opcode evidence");

  cfg[1].tail = 0; // do not replay the hung ring after the reset
  pulseReset(1);
  check(head(1) == 0, "reset cleared the hung context head");
  check(!fault(1) && !hang(1), "reset cleared the hang fault and status");
  check(hangHead(1) == 0 && hangOpcode(1) == 0,
        "reset cleared the hang evidence");
  check(!dut->io_ringStatus_1_busy, "reset aborted the hung command");
  check(head(0) == 0x60 && fenceAck(0) == 0x46 && !fault(0),
        "reset did not touch the healthy context");

  // ---- phase 10: precise per-context CP fault evidence --------------------
  // A DIRPATCH completion that faults with explicit CU evidence must latch the
  // PC/lane/warp/address/access/opcode and the context id for that context
  // only, and clear only on clearFault/reset.
  cfg[0].enable = false;
  cfg[0].tail = 0;
  pulseReset(0);
  // Descriptor at 0x5000 (same layout as phase 7).
  put32(0x5000, 0x100);
  put64(0x5008, 0);
  put32(0x5020, 1);
  put32(0x5024, 1);
  put32(0x5028, 1);
  put32(0x502c, 32);
  put32(0x5030, 1);
  put32(0x5034, 1);
  putCmd(B0, 0x00, 1, 0, 64, 0x5000); // DISPATCH
  cfg[0].fenceSeq = 0x50;
  cfg[0].priority = 3;
  cfg[0].enable = true;
  cfg[0].tail = 0x10;

  bool evLaunched = false;
  for (uint64_t i = 0; i < 40000 && !evLaunched; i++) {
    step();
    evLaunched = dut->io_launch_valid && dut->io_launch_ready;
  }
  check(evLaunched, "evidence DISPATCH launched");
  CuFault faultA;
  faultA.code = 3;
  faultA.pc = 0x1008;
  faultA.lane = 5;
  faultA.warp = 1;
  faultA.addr = 0x11223344ull;
  faultA.access = 1; // load
  armWgFault(faultA, 0);
  for (uint64_t i = 0; i < 40000 && !fault(0); i++) step();
  disarmWgFault();
  check(fault(0), "CU fault latched on context 0");
  check(faultCode(0) == 3, "CU fault code passed through to the context");
  check(evValid(0), "context 0 fault evidence is valid");
  check(evCtx(0) == 0, "context 0 evidence captured its own context id");
  check(evPc(0) == 0x1008, "context 0 evidence captured the faulting PC");
  check(evLane(0) == 5, "context 0 evidence captured the faulting lane");
  check(evWarp(0) == 1, "context 0 evidence captured the faulting warp");
  check(evAddr(0) == 0x11223344ull, "context 0 evidence captured the address");
  check(evAccess(0) == 1, "context 0 evidence captured the load access type");
  check(evOpcode(0) == 1, "context 0 evidence captured the DISPATCH opcode");
  check(!evValid(1) && !evValid(2) && !evValid(3),
        "context 0 fault evidence is isolated");
  check(head(0) == 0x00, "faulted context 0 head did not advance");

  // A second context faults with different evidence; context 0's record must
  // survive untouched.
  cfg[1].enable = false;
  cfg[1].tail = 0;
  cfg[1].watchdog = 0;
  pulseReset(1);
  put32(0x6000, 0x200);
  put64(0x6008, 0);
  put32(0x6020, 1);
  put32(0x6024, 1);
  put32(0x6028, 1);
  put32(0x602c, 32);
  put32(0x6030, 1);
  put32(0x6034, 1);
  putCmd(B1, 0x00, 1, 0, 64, 0x6000); // DISPATCH
  cfg[1].fenceSeq = 0x60;
  cfg[1].priority = 3;
  cfg[1].enable = true;
  cfg[1].tail = 0x10;

  bool ev2Launched = false;
  for (uint64_t i = 0; i < 40000 && !ev2Launched; i++) {
    step();
    ev2Launched = dut->io_launch_valid && dut->io_launch_ready;
  }
  check(ev2Launched, "second evidence DISPATCH launched");
  CuFault faultB;
  faultB.code = 5;
  faultB.pc = 0x2040;
  faultB.lane = 31;
  faultB.warp = 0;
  faultB.addr = 0;
  faultB.access = 0;
  armWgFault(faultB, 0);
  for (uint64_t i = 0; i < 40000 && !fault(1); i++) step();
  disarmWgFault();
  check(fault(1) && faultCode(1) == 5, "second context captured its own fault");
  check(evCtx(1) == 1 && evPc(1) == 0x2040 && evLane(1) == 31 &&
        evWarp(1) == 0 && evAccess(1) == 0,
        "second context evidence is exact");
  check(evValid(0) && evPc(0) == 0x1008 && evLane(0) == 5 &&
        evAddr(0) == 0x11223344ull,
        "second context fault did not overwrite the first record");
  check(!evValid(2) && !evValid(3), "inactive contexts kept no evidence");

  // clearFault clears only the selected context's evidence.
  cfg[0].tail = 0;
  pulseClearFault(0);
  check(!fault(0) && !evValid(0) && evPc(0) == 0 && evAddr(0) == 0,
        "clearFault cleared context 0 evidence");
  check(evValid(1) && evPc(1) == 0x2040,
        "clearFault(ctx0) did not clear context 1 evidence");
  // reset(ctx0) also clears the record but still not context 1's.
  cfg[0].enable = false;
  pulseReset(0);
  check(!evValid(0) && evValid(1), "reset(ctx0) did not clear context 1 evidence");
  cfg[1].tail = 0;
  pulseClearFault(1);
  check(!fault(1) && !evValid(1) && evPc(1) == 0,
        "clearFault cleared context 1 evidence");

  // ---- phase 11: per-context page tables and switch shootdown -------------
  // Two contexts use the same ASID with different satp roots. The CP must
  // present the incoming satp/VMID before that context's first command and
  // pulse flush-by-ASID exactly once on the repointing switch. Two contexts
  // with distinct ASIDs need no flush: the TLB/PWC tags already isolate them.
  cfg[0].enable = false;
  cfg[1].enable = false;
  cfg[0].tail = 0;
  cfg[1].tail = 0;
  cfg[0].watchdog = 0;
  cfg[1].watchdog = 0;
  cfg[0].preempt = false;
  cfg[1].preempt = false;
  pulseReset(0);
  pulseReset(1);

  const uint64_t satpA = makeSatp(0x10000u, 3u);
  const uint64_t satpB = makeSatp(0x20000u, 3u);
  // CP accesses are translated now too, so give both roots a valid 1 GiB
  // identity leaf covering the low ring pages used by these no-op rings.
  putIdentityRoot(0x10000u);
  putIdentityRoot(0x20000u);
  cfg[0].ptEnable = 1;
  cfg[0].ptSatp = satpA;
  cfg[0].ptVmid = 0x11;
  cfg[1].ptEnable = 1;
  cfg[1].ptSatp = satpB;
  cfg[1].ptVmid = 0x22;
  putCmd(B0, 0x00, 0, 0, 0, 0);
  putCmd(B0, 0x10, 0, 0, 0, 0);
  putCmd(B1, 0x00, 0, 0, 0, 0);
  putCmd(B1, 0x10, 0, 0, 0, 0);
  cfg[0].fenceSeq = 0;
  cfg[1].fenceSeq = 0;
  cfg[0].priority = 3;
  cfg[1].priority = 0;
  cfg[0].tail = 0x20;
  cfg[1].tail = 0x20;

  // Context 0 runs alone. Its address space is visible while it owns the CP.
  const int flushBefore0 = flushAsidPulses;
  cfg[0].enable = true;
  bool ctx0PtBusy = false;
  for (uint64_t i = 0; i < 40000 && head(0) != 0x20; i++) {
    step();
    if (dut->io_ringStatus_0_busy && !ctx0PtBusy) {
      ctx0PtBusy = true;
      check(dut->io_mmuEnable, "ctx0 translation is enabled before its command");
      check(dut->io_mmuSatp == satpA, "ctx0 satp is presented before its command");
      check(dut->io_mmuVmid == 0x11, "ctx0 VMID is presented with its satp");
    }
  }
  check(head(0) == 0x20, "ctx0 drained under its page table");
  check(flushAsidPulses == flushBefore0 + 1 && lastFlushAsid == 3u,
        "first use of a translated ASID is shot down safely");

  // Context 1 reuses ASID 3 with a different root: the CP must shoot that
  // ASID down before ctx1 executes, or a cached ctx0 translation would alias.
  cfg[0].enable = false;
  const int flushBefore1 = flushAsidPulses;
  cfg[1].enable = true;
  bool ctx1PtBusy = false;
  for (uint64_t i = 0; i < 40000 && head(1) != 0x20; i++) {
    step();
    if (dut->io_ringStatus_1_busy && !ctx1PtBusy) {
      ctx1PtBusy = true;
      check(dut->io_mmuSatp == satpB, "ctx1 satp is presented before its command");
      check(dut->io_mmuVmid == 0x22, "ctx1 VMID is presented with its satp");
    }
  }
  check(head(1) == 0x20, "ctx1 drained under its own page table");
  check(flushAsidPulses == flushBefore1 + 1,
        "same-ASID root change pulses flush-by-ASID exactly once");
  check(lastFlushAsid == 3u, "switch flush names the incoming ASID");

  // Distinct ASIDs are isolated by the MMU tags; no shootdown is required.
  cfg[0].enable = false;
  cfg[1].enable = false;
  cfg[0].tail = 0;
  cfg[1].tail = 0;
  pulseReset(0);
  pulseReset(1);
  cfg[0].ptSatp = makeSatp(0x30000u, 4u);
  cfg[0].ptVmid = 0x33;
  cfg[1].ptSatp = makeSatp(0x40000u, 5u);
  cfg[1].ptVmid = 0x44;
  putIdentityRoot(0x30000u);
  putIdentityRoot(0x40000u);
  putCmd(B0, 0x00, 0, 0, 0, 0);
  putCmd(B0, 0x10, 0, 0, 0, 0);
  putCmd(B1, 0x00, 0, 0, 0, 0);
  putCmd(B1, 0x10, 0, 0, 0, 0);
  cfg[0].tail = 0x20;
  cfg[1].tail = 0x20;
  // First use of each ASID after reset is unknown to the CP's shadow, so a
  // safe flush-by-ASID is expected once per ASID.
  const int flushBefore2 = flushAsidPulses;
  cfg[0].enable = true;
  for (uint64_t i = 0; i < 40000 && head(0) != 0x20; i++) step();
  check(head(0) == 0x20, "ctx0 drained with its fresh ASID");
  cfg[0].enable = false;
  cfg[1].enable = true;
  for (uint64_t i = 0; i < 40000 && head(1) != 0x20; i++) step();
  check(head(1) == 0x20, "ctx1 drained with its fresh ASID");
  check(flushAsidPulses == flushBefore2 + 2,
        "each unseen ASID is shot down once on first use");

  // Replay both rings with the same ASIDs/roots. The shadow now binds each
  // ASID to its satp, so interleaved switches need no further shootdown.
  cfg[0].enable = false;
  cfg[1].enable = false;
  pulseReset(0);
  pulseReset(1);
  cfg[0].tail = 0x20;
  cfg[1].tail = 0x20;
  const int flushBefore3 = flushAsidPulses;
  cfg[0].enable = true;
  cfg[1].enable = true;
  for (uint64_t i = 0; i < 40000 && !(head(0) == 0x20 && head(1) == 0x20); i++)
    step();
  check(head(0) == 0x20 && head(1) == 0x20,
        "both stable-ASID contexts drained");
  check(flushAsidPulses == flushBefore3,
        "stable distinct ASIDs switch without a shootdown");

  // ---- phase 12: A1c dedicated engines, cross-engine pending/fence wait ----
  // Context 1 is a dedicated compute engine, context 3 a dedicated graphics
  // engine. Each owns its ring/head/fence; the single shared command datapath
  // arbitrates at command boundaries. Submit compute first with WAIT_OTHER on
  // the graphics fence: it must block/yield (head unchanged) until graphics
  // retires FENCE 0x101, then resume and reach its own FENCE 0x201.
  cfg[0].enable = false; cfg[0].tail = 0;
  cfg[1].enable = false; cfg[1].tail = 0;
  cfg[2].enable = false; cfg[2].tail = 0;
  cfg[3].enable = false; cfg[3].tail = 0;
  cfg[0].preempt = false; cfg[1].preempt = false;
  cfg[0].ptEnable = 0; cfg[1].ptEnable = 0;
  cfg[0].watchdog = 0; cfg[1].watchdog = 0;
  cfg[2].watchdog = 0; cfg[3].watchdog = 0;
  pulseReset(0); pulseReset(1); pulseReset(2); pulseReset(3);
  const uint32_t B3 = 0x6000;
  const uint64_t TSG = 0x4300, TSC = 0x4310;
  cfg[1].engine = 2; // compute
  cfg[3].engine = 1; // graphics
  cfg[3].base = B3;
  cfg[3].size = 0x100;
  cfg[1].priority = 3; cfg[3].priority = 3;
  cfg[1].fenceSeq = 0x201; cfg[3].fenceSeq = 0x101;
  // Compute: NOP, WAIT_OTHER(0x101), FENCE 0x201, TIMESTAMP.
  putCmd(B1, 0x00, 0, 0, 0, 0);
  putCmd(B1, 0x10, 13, 0, 0, 0x101); // WAIT_OTHER
  putCmd(B1, 0x20, 5, 0, 0, 0x201);
  putCmd(B1, 0x30, 7, 0, 0, TSC);
  // Graphics: NOP, FENCE 0x101, TIMESTAMP.
  putCmd(B3, 0x00, 0, 0, 0, 0);
  putCmd(B3, 0x10, 5, 0, 0, 0x101);
  putCmd(B3, 0x20, 7, 0, 0, TSG);
  cfg[1].tail = 0x40;
  cfg[3].tail = 0x30;
  cfg[1].enable = true;
  bool cmpBlocked = false;
  for (uint64_t i = 0; i < 8000 && !cmpBlocked; i++) {
    step();
    cmpBlocked = head(1) == 0x10 && !dut->io_ringStatus_1_busy;
  }
  check(cmpBlocked, "compute WAIT_OTHER yielded without advancing its head");
  check(head(3) == 0 && fenceAck(3) == 0,
        "graphics ring stayed pending while compute yielded");
  cfg[3].enable = true;
  for (uint64_t i = 0; i < 40000 &&
       !(head(1) == 0x40 && head(3) == 0x30 && !dut->io_busy); i++) step();
  check(head(1) == 0x40 && head(3) == 0x30,
        "both dedicated-engine rings drained after the cross-engine wait");
  check(fenceAck(1) == 0x201 && fenceAck(3) == 0x101,
        "compute and graphics fences are independent");
  check(get64(TSC) != 0 && get64(TSG) != 0,
        "compute and graphics TIMESTAMP destinations both written");
  check(!fault(1) && !fault(3), "cross-engine wait produced no fault");

  // Reverse cross-engine wait: graphics WAIT_OTHER on compute fence 0x201.
  cfg[1].enable = false; cfg[3].enable = false;
  cfg[1].tail = 0; cfg[3].tail = 0;
  pulseReset(1); pulseReset(3);
  cfg[1].fenceSeq = 0x201; cfg[3].fenceSeq = 0x101;
  putCmd(B3, 0x00, 13, 0, 0, 0x201); // graphics WAIT_OTHER compute fence
  putCmd(B3, 0x10, 0, 0, 0, 0);
  putCmd(B3, 0x20, 5, 0, 0, 0x101);
  putCmd(B1, 0x00, 0, 0, 0, 0);
  putCmd(B1, 0x10, 5, 0, 0, 0x201);
  cfg[3].tail = 0x30;
  cfg[1].tail = 0x20;
  cfg[3].enable = true;
  bool gfxBlocked = false;
  for (uint64_t i = 0; i < 8000 && !gfxBlocked; i++) {
    step();
    gfxBlocked = head(3) == 0 && !dut->io_ringStatus_3_busy;
  }
  check(gfxBlocked, "graphics WAIT_OTHER yielded at head with no progress");
  cfg[1].enable = true;
  for (uint64_t i = 0; i < 40000 &&
       !(head(1) == 0x20 && head(3) == 0x30 && !dut->io_busy); i++) step();
  check(head(1) == 0x20 && head(3) == 0x30,
        "reverse cross-engine wait drained both rings");
  check(fenceAck(1) == 0x201 && fenceAck(3) == 0x101,
        "reverse wait kept independent fence acks");
  check(dut->io_engineStats_gfxRetired > 0 &&
        dut->io_engineStats_cmpRetired > 0,
        "per-engine retired counters advanced");
  check(dut->io_engineStats_gfxPendingCycles > 0 &&
        dut->io_engineStats_cmpPendingCycles > 0 &&
        dut->io_engineStats_bothPendingCycles > 0,
        "both engine classes reported pending cycles");
  check(dut->io_engineStats_switches > 0,
        "arbiter switched between engine classes");

  // Both engine classes runnable at once: per-engine round-robin alternates
  // command boundaries and the shared execution resource serializes them.
  cfg[1].enable = false; cfg[3].enable = false;
  cfg[1].tail = 0; cfg[3].tail = 0;
  pulseReset(1); pulseReset(3);
  const uint32_t bothBefore = dut->io_engineStats_bothPendingCycles;
  const uint32_t serialBefore = dut->io_engineStats_serialBlockCycles;
  const uint32_t swBefore = dut->io_engineStats_switches;
  putCmd(B1, 0x00, 0, 0, 0, 0);
  putCmd(B1, 0x10, 0, 0, 0, 0);
  putCmd(B1, 0x20, 5, 0, 0, 0x201);
  putCmd(B3, 0x00, 0, 0, 0, 0);
  putCmd(B3, 0x10, 0, 0, 0, 0);
  putCmd(B3, 0x20, 5, 0, 0, 0x101);
  cfg[1].tail = 0x30; cfg[3].tail = 0x30;
  cfg[1].fenceSeq = 0x201; cfg[3].fenceSeq = 0x101;
  cfg[1].enable = true; cfg[3].enable = true;
  for (uint64_t i = 0; i < 40000 &&
       !(head(1) == 0x30 && head(3) == 0x30 && !dut->io_busy); i++) step();
  check(head(1) == 0x30 && head(3) == 0x30,
        "simultaneous graphics+compute rings both drained");
  check(fenceAck(1) == 0x201 && fenceAck(3) == 0x101,
        "simultaneous engines kept independent fences");
  check(dut->io_engineStats_bothPendingCycles > bothBefore,
        "both-pending cycle counter advanced");
  check(dut->io_engineStats_serialBlockCycles > serialBefore,
        "serialized execution-resource evidence advanced");
  check(dut->io_engineStats_switches > swBefore,
        "engine arbitration switched at command boundaries");

  // ---- phase 13: wrong-engine opcode faults and reserved engine class ------
  cfg[1].enable = false; cfg[3].enable = false;
  cfg[1].tail = 0; cfg[3].tail = 0;
  pulseReset(1); pulseReset(3);
  // Graphics engine rejects compute DISPATCH with precise fault 0x55.
  cfg[1].engine = 1;
  putCmd(B1, 0x00, 1, 0, 64, 0x5000);
  cfg[1].tail = 0x10;
  cfg[1].enable = true;
  for (uint64_t i = 0; i < 8000 && !fault(1); i++) step();
  check(fault(1) && faultCode(1) == 0x55,
        "graphics engine rejected DISPATCH with WrongEngine");
  check(head(1) == 0, "wrong-engine fault preserved head");
  cfg[1].tail = 0;
  pulseClearFault(1);
  check(!fault(1), "graphics WrongEngine clearFault recovered");
  // Compute engine rejects graphics DRAW with precise fault 0x55.
  cfg[1].enable = false;
  pulseReset(1);
  cfg[1].engine = 2;
  putCmd(B1, 0x00, 2, 0, 128, 0x5000);
  cfg[1].tail = 0x10;
  cfg[1].enable = true;
  for (uint64_t i = 0; i < 8000 && !fault(1); i++) step();
  check(fault(1) && faultCode(1) == 0x55,
        "compute engine rejected DRAW with WrongEngine");
  check(head(1) == 0, "compute DRAW fault preserved head");
  cfg[1].enable = false; cfg[1].tail = 0;
  pulseReset(1);
  // Reserved engine class value 3 faults at schedule time with 0x56.
  cfg[1].engine = 3;
  putCmd(B1, 0x00, 0, 0, 0, 0);
  cfg[1].tail = 0x10;
  cfg[1].enable = true;
  for (uint64_t i = 0; i < 8000 && !fault(1); i++) step();
  check(fault(1) && faultCode(1) == 0x56,
        "reserved engine class faulted BadEngine");
  check(head(1) == 0, "bad engine class did not run the ring");
  cfg[1].enable = false; cfg[1].tail = 0;
  pulseClearFault(1);
  cfg[1].engine = 0;

  // ---- phase 14: preempt/reset isolation between the two engine classes ----
  cfg[1].enable = false; cfg[1].tail = 0;
  cfg[3].enable = false; cfg[3].tail = 0;
  pulseReset(1); pulseReset(3);
  cfg[1].engine = 2; cfg[3].engine = 1;
  cfg[1].preempt = true; // compute held out of runnable set
  cfg[3].fenceSeq = 0x101;
  putCmd(B1, 0x00, 5, 0, 0, 0x201); // compute FENCE
  putCmd(B1, 0x10, 0, 0, 0, 0);
  putCmd(B3, 0x00, 5, 0, 0, 0x101); // graphics FENCE
  putCmd(B3, 0x10, 0, 0, 0, 0);
  cfg[1].tail = 0x20; cfg[3].tail = 0x20;
  cfg[1].enable = true; cfg[3].enable = true;
  for (uint64_t i = 0; i < 40000 && head(3) != 0x20; i++) step();
  check(head(3) == 0x20 && head(1) == 0,
        "preempting compute left graphics draining independently");
  check(fenceAck(3) == 0x101 && fenceAck(1) == 0,
        "compute preempt preserved independent fences");
  cfg[1].preempt = false;
  for (uint64_t i = 0; i < 40000 && head(1) != 0x20; i++) step();
  check(head(1) == 0x20 && fenceAck(1) == 0x201,
        "releasing compute preempt drained it without disturbing graphics");
  // Reset graphics only: compute head/fence must survive.
  cfg[3].enable = false; cfg[3].tail = 0;
  pulseReset(3);
  check(head(3) == 0 && fenceAck(3) == 0, "graphics reset cleared its state");
  check(head(1) == 0x20 && fenceAck(1) == 0x201 && !fault(1),
        "graphics reset did not touch the compute engine");
  cfg[1].engine = 0; cfg[3].engine = 0;
  cfg[1].enable = false; cfg[1].tail = 0;

  check(mmuWalkLines > 0, "translated CP contexts walked page tables through mmuMem");
  std::printf("CP context test: %d failure(s), %llu cycles, %d mem writes, "
              "%llu ctx0 active, %llu ctx1 active, %d walk lines\n",
              failures, (unsigned long long)cycles, memWrites,
              (unsigned long long)activeCycles[0],
              (unsigned long long)activeCycles[1], mmuWalkLines);
  if (failures == 0) std::printf("PASS\n");

  delete dut;
  return failures == 0 ? 0 : 1;
}
