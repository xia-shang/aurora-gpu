// Verilator directed testbench for G7.7 mid-grid preemption/context restore.
//
// This bench drives the G7 multi-context CommandProcessor directly. A small
// fake CU backend models one workgroup at a time: it writes a deterministic
// output word per lane into device memory and completes the workgroup after a
// configurable latency. That gives the preemption test real, observable output
// words to compare, while keeping the test at the CP/DrawEngine boundary where
// the mid-grid save/restore state lives.
//
// Covered:
//   * single-context regression: grid A runs uninterrupted and its output is
//     the golden image;
//   * two compute grids: A is preempted at a workgroup boundary after N WGs,
//     B runs to completion, then A resumes from its saved next-WG cursor.
//     A's and B's output words are identical to the uninterrupted runs;
//   * the pause is bounded: the request-to-pause drain is measured and checked
//     against one workgroup's latency, and the resumed command reaches the
//     fence;
//   * negative: a preempt request while a workgroup is held (an outstanding
//     barrier / non-draining WG) never pauses inside the WG; the per-context
//     watchdog reports fault 0x48 instead;
//   * negative: a DRAW (multi-phase graphics command) is not mid-command
//     preemptible in this increment; the request is reported as deferred /
//     unsupported and the command retires at its normal boundary.
//
// Build/run with tests/cp/run_preempt.sh.

#include "VCommandProcessor.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static constexpr uint64_t MEM_BYTES = 64ull * 1024;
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
  uint32_t ptEnable = 0;
  uint64_t ptSatp = 0;
  uint32_t ptVmid = 0;
  uint32_t engine = 0;
  bool ckptEnable = false;
  uint64_t ckptSpillBase = 0;
  uint32_t ckptSpillSize = 0;
};

static VCommandProcessor *dut;
static uint64_t cycles = 0;
static int failures = 0;
static RingCfg cfg[CFG_COUNT];
static std::vector<uint8_t> mem(MEM_BYTES, 0);

// Memory model (one outstanding 64-byte line request).
static bool memBusy = false;
static int memTimer = 0;
static bool memRespValid = false;
static uint32_t memRespWords[16] = {0};

// Fake CU backend. One workgroup is in flight at a time, mirroring the real
// DrawEngine. `holdWg` models a workgroup that never reaches a boundary (for
// example, a barrier that can never complete).
static bool autoComplete = true;
static int wgLatency = 8;
static bool holdWg = false;
static bool launchActive = false;
static int launchTimer = 0;
static uint32_t launchWg = 0;
static uint32_t launchCtx = 0;
static bool pendingDone = false;
static uint32_t pendingWg = 0;
static uint32_t pendingCtx = 0;
static uint64_t launches = 0;

// Fake rasterizer / ROP completion for the DRAW negative case.
static bool rasterStartSeen = false;
static int rasterTimer = -1;
static bool rasterDonePulse = false;
static bool ropStartSeen = false;
static int ropTimer = -1;
static bool ropDonePulse = false;
static uint32_t rasterFrags = 0;

// A2f fake CU checkpoint responder (CP-level handshake test).
static bool ckptAutoAccept = true;
static int ckptLatency = 3;
static int ckptTimer = -1;
static bool ckptDonePulse = false;
static bool ckptAcceptPulse = true;
static uint32_t ckptFaultPulse = 0;
static bool ckptReqActive = false;
static bool ckptReqPrev = false;
static uint64_t ckptReqs = 0;
static uint64_t ckptDoneSeen = 0;
static uint64_t lastCkptBase = 0;
static uint64_t lastCkptSize = 0;
static uint32_t lastCkptCtx = 0;
static bool lastLaunchCkptRestore = false;
static uint64_t ckptRestoreLaunches = 0;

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

static void putDispatchDesc(uint32_t base, uint32_t grid, uint32_t block) {
  put64(base + 0x00, 0x4000);  // code addr (32-bit)
  put32(base + 0x0c, 0);       // entry PC
  put64(base + 0x10, 0);       // const addr
  put32(base + 0x20, grid);    // grid x
  put32(base + 0x24, 1);
  put32(base + 0x28, 1);
  put32(base + 0x2c, block);   // block x
  put32(base + 0x30, 1);
  put32(base + 0x34, 1);
}

static void putDrawDesc(uint32_t base) {
  put64(base + 0x00, 0x6000);  // vs code
  put64(base + 0x08, 0x7000);  // vs const
  put32(base + 0x10, 2);       // vs grid x
  put32(base + 0x14, 1);
  put32(base + 0x18, 1);
  put32(base + 0x1c, 32);      // vs block x
  put32(base + 0x20, 1);
  put32(base + 0x24, 1);
  put32(base + 0x28, 64);      // vertex count
  put32(base + 0x2c, 2);       // tri count
  put64(base + 0x30, 0x8000);  // vertex base
  put64(base + 0x38, 0x9000);  // frag base
  put64(base + 0x40, 0xA000);  // fb base
  put64(base + 0x48, 0xB000);  // depth base
  put64(base + 0x50, 0xC000);  // count addr
  put64(base + 0x58, 0xD000);  // fs code
  put64(base + 0x60, 0xE000);  // fs const
  put32(base + 0x68, 0x8);     // fs entry
  put32(base + 0x6c, 0xF << 6); // write mask, no depth
  put32(base + 0x70, 64);      // width
  put32(base + 0x74, 48);      // height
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
  dut->io_rings_0_ckptEnable = cfg[0].ckptEnable ? 1 : 0;
  dut->io_rings_0_ckptSpillBase = cfg[0].ckptSpillBase;
  dut->io_rings_0_ckptSpillSize = cfg[0].ckptSpillSize;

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
  dut->io_rings_1_ckptEnable = cfg[1].ckptEnable ? 1 : 0;
  dut->io_rings_1_ckptSpillBase = cfg[1].ckptSpillBase;
  dut->io_rings_1_ckptSpillSize = cfg[1].ckptSpillSize;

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
  dut->io_rings_2_ckptEnable = cfg[2].ckptEnable ? 1 : 0;
  dut->io_rings_2_ckptSpillBase = cfg[2].ckptSpillBase;
  dut->io_rings_2_ckptSpillSize = cfg[2].ckptSpillSize;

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
  dut->io_rings_3_ckptEnable = cfg[3].ckptEnable ? 1 : 0;
  dut->io_rings_3_ckptSpillBase = cfg[3].ckptSpillBase;
  dut->io_rings_3_ckptSpillSize = cfg[3].ckptSpillSize;

  dut->io_clockCount = cycles;
  dut->io_ckptBusy = (ckptTimer >= 0) ? 1 : 0;
  dut->io_ckptDone = ckptDonePulse ? 1 : 0;
  dut->io_ckptAccept = ckptAcceptPulse ? 1 : 0;
  dut->io_ckptFaultCode = ckptFaultPulse;

  dut->io_mem_req_ready = memBusy ? 0 : 1;
  dut->io_mem_resp_valid = memRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = memRespWords[i];
  dut->io_mem_resp_bits_id = 0;
  // A1a CP-VM ports: this bench keeps every context physical (ptEnable=0), so
  // the walker master and shootdown inputs stay quiescent.
  dut->io_mmuMem_req_ready = 1;
  dut->io_mmuMem_resp_valid = 0;
  for (int i = 0; i < 16; i++) dut->io_mmuMem_resp_bits_data[i] = 0;
  dut->io_mmuMem_resp_bits_id = 0;
  dut->io_vmFlush = 0;
  dut->io_vmFlushAsid = 0;
  dut->io_vmFlushAsidVal = 0;

  dut->io_launch_ready = (launchActive || pendingDone) ? 0 : 1;
  dut->io_wgDone_valid = pendingDone ? 1 : 0;
  dut->io_wgDone_bits_wgId = pendingWg;
  dut->io_wgDone_bits_fault = 0;
  dut->io_wgDone_bits_faultCode = 0;
  dut->io_wgDone_bits_faultPc = 0;
  dut->io_wgDone_bits_faultLane = 0;
  dut->io_wgDone_bits_faultWarp = 0;
  dut->io_wgDone_bits_faultAddr = 0;
  dut->io_wgDone_bits_faultAccess = 0;

  dut->io_raster_busy = rasterTimer >= 0 ? 1 : 0;
  dut->io_raster_done = rasterDonePulse ? 1 : 0;
  dut->io_raster_fragCount = rasterFrags;
  dut->io_raster_fault = 0;

  dut->io_rop_busy = ropTimer >= 0 ? 1 : 0;
  dut->io_rop_done = ropDonePulse ? 1 : 0;
  dut->io_rop_fault = 0;
  dut->io_rop_passed = rasterFrags;
}

static void onMemoryRequest() {
  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write;
  const uint64_t strb = dut->io_mem_req_bits_strb;
  if (write) {
    for (int i = 0; i < 64; i++) {
      if (strb & (uint64_t(1) << i)) {
        const uint32_t w = dut->io_mem_req_bits_data[i / 4];
        mem[(addr + i) % MEM_BYTES] = uint8_t((w >> (8 * (i % 4))) & 0xff);
      }
    }
    for (int i = 0; i < 16; i++) memRespWords[i] = 0;
  } else {
    for (int i = 0; i < 16; i++) memRespWords[i] = get32(addr + 4 * i);
  }
  memBusy = true;
  memTimer = MEM_LATENCY;
  memRespValid = false;
}

static uint32_t outBase(uint32_t ctx) { return 0x8000u + ctx * 0x2000u; }
static uint32_t outWord(uint32_t ctx, uint32_t wg, uint32_t lane) {
  return (ctx << 24) | (wg << 12) | lane;
}

static void writeWgOutput(uint32_t ctx, uint32_t wg) {
  for (uint32_t lane = 0; lane < 32; lane++) {
    put32(outBase(ctx) + wg * 0x100u + lane * 4u, outWord(ctx, wg, lane));
  }
}

static void clearOutputs() {
  for (uint32_t ctx = 0; ctx < 2; ctx++) {
    for (uint32_t i = 0; i < 0x2000; i++) mem[outBase(ctx) + i] = 0;
  }
}

static void resetBackend() {
  autoComplete = true;
  wgLatency = 8;
  holdWg = false;
  launchActive = false;
  launchTimer = 0;
  pendingDone = false;
  rasterStartSeen = false;
  rasterTimer = -1;
  rasterDonePulse = false;
  ropStartSeen = false;
  ropTimer = -1;
  ropDonePulse = false;
  rasterFrags = 0;
  ckptAutoAccept = true;
  ckptLatency = 3;
  ckptTimer = -1;
  ckptDonePulse = false;
  ckptAcceptPulse = true;
  ckptFaultPulse = 0;
  ckptReqActive = false;
  ckptReqPrev = false;
}

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  dut->eval();

  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  const bool launchFire = dut->io_launch_valid && dut->io_launch_ready &&
    autoComplete && !launchActive && !pendingDone;
  // Capture the launch payload *before* the clock edge: the engine advances
  // its cursor on the same edge, so sampling afterwards would name the next WG.
  const uint32_t launchWgNow = dut->io_launch_bits_wgId;
  const uint32_t launchCtxNow = dut->io_activeCtx;
  const bool launchCkptNow = (dut->io_launch_bits_checkpointRestore & 1);
  const bool ckptReqNow = dut->io_ckptReq;
  const uint64_t ckptBaseNow = dut->io_ckptSpillBase;
  const uint32_t ckptSizeNow = dut->io_ckptSpillSize;
  const uint32_t ckptCtxNow = dut->io_ckptCtx;
  const bool wgDoneFire = dut->io_wgDone_valid && dut->io_wgDone_ready;
  const bool rasterStart = dut->io_raster_start && !dut->io_raster_busy;
  const bool ropStart = dut->io_rop_start && !dut->io_rop_busy;

  if (memFire) onMemoryRequest();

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

  if (launchFire) {
    launchActive = true;
    launchTimer = wgLatency;
    launchWg = launchWgNow;
    launchCtx = launchCtxNow;
    launches++;
    lastLaunchCkptRestore = launchCkptNow;
    if (launchCkptNow) ckptRestoreLaunches++;
  }
  // A2f fake checkpoint responder: one bounded quiesce+spill latency, then a
  // one-cycle done pulse with accept/fault evidence.
  if (ckptReqNow && !ckptReqActive && !ckptDonePulse) {
    ckptReqActive = true;
    ckptReqs++;
    lastCkptBase = ckptBaseNow;
    lastCkptSize = ckptSizeNow;
    lastCkptCtx = ckptCtxNow;
    ckptTimer = ckptLatency;
  }
  if (!ckptReqNow) {
    ckptReqActive = false;
    ckptDonePulse = false;
  } else if (ckptTimer >= 0) {
    if (--ckptTimer <= 0) {
      ckptDonePulse = true;
      ckptAcceptPulse = ckptAutoAccept;
      ckptFaultPulse = ckptAutoAccept ? 0 : 1;
      ckptDoneSeen++;
      ckptTimer = -1;
      if (ckptAutoAccept) {
        // The quiesced CU suspends the in-flight workgroup until restore.
        launchActive = false;
        launchTimer = 0;
        pendingDone = false;
      }
    }
  } else if (ckptDonePulse) {
    // Keep the pulse for one clock; CP observes it and drops request next.
  }
  ckptReqPrev = ckptReqNow;
  if (launchActive && !holdWg) {
    if (--launchTimer <= 0) {
      writeWgOutput(launchCtx, launchWg);
      pendingDone = true;
      pendingWg = launchWg;
      pendingCtx = launchCtx;
      launchActive = false;
    }
  }
  if (wgDoneFire && pendingDone) {
    pendingDone = false;
  }

  // DRAW negative: complete the fixed-function stages with an empty fragment
  // list after a short bounded delay.
  if (rasterStart && !rasterStartSeen) {
    rasterStartSeen = true;
    rasterTimer = 3;
    rasterFrags = 0;
  }
  if (rasterTimer >= 0) {
    if (rasterTimer-- == 0) {
      rasterDonePulse = true;
      rasterTimer = -1;
    }
  } else {
    rasterDonePulse = false;
  }
  if (ropStart && !ropStartSeen) {
    ropStartSeen = true;
    ropTimer = 2;
  }
  if (ropTimer >= 0) {
    if (ropTimer-- == 0) {
      ropDonePulse = true;
      ropTimer = -1;
    }
  } else {
    ropDonePulse = false;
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
static uint32_t progress(int c) {
  switch (c) {
  case 0: return dut->io_preemptProgress_0;
  case 1: return dut->io_preemptProgress_1;
  case 2: return dut->io_preemptProgress_2;
  default: return dut->io_preemptProgress_3;
  }
}
static uint32_t savedWg(int c) {
  switch (c) {
  case 0: return dut->io_preemptSavedWg_0;
  case 1: return dut->io_preemptSavedWg_1;
  case 2: return dut->io_preemptSavedWg_2;
  default: return dut->io_preemptSavedWg_3;
  }
}
static uint32_t preStatus(int c) {
  switch (c) {
  case 0: return dut->io_preemptStatus_0;
  case 1: return dut->io_preemptStatus_1;
  case 2: return dut->io_preemptStatus_2;
  default: return dut->io_preemptStatus_3;
  }
}
static uint32_t preCycles(int c) {
  switch (c) {
  case 0: return dut->io_preemptCycles_0;
  case 1: return dut->io_preemptCycles_1;
  case 2: return dut->io_preemptCycles_2;
  default: return dut->io_preemptCycles_3;
  }
}
static void pulseReset(int c) {
  cfg[c].reset = true;
  step();
  cfg[c].reset = false;
  step();
}

static void pulseClearFault(int c) {
  cfg[c].clearFault = true;
  step();
  cfg[c].clearFault = false;
  step();
}

static void configureRing(int c, uint32_t base, uint32_t tail, uint64_t fence,
                          uint32_t prio) {
  cfg[c].base = base;
  cfg[c].size = 0x100;
  cfg[c].tail = tail;
  cfg[c].fenceSeq = fence;
  cfg[c].irqMask = 0xF;
  cfg[c].priority = prio;
  cfg[c].preempt = false;
  cfg[c].watchdog = 0;
  cfg[c].enable = false;
  cfg[c].ckptEnable = false;
  cfg[c].ckptSpillBase = 0;
  cfg[c].ckptSpillSize = 0;
}

template <typename F>
static bool runUntil(F pred, uint64_t limit, const char *what) {
  for (uint64_t i = 0; i < limit; i++) {
    if (pred()) return true;
    step();
  }
  if (!pred()) {
    std::fprintf(stderr, "TIMEOUT: %s (cycles=%llu)\n", what,
                 (unsigned long long)cycles);
    failures++;
  }
  return pred();
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCommandProcessor;

  const uint32_t RA = 0x1000, RB = 0x2000, RD = 0x3000;
  const uint32_t DA = 0x5000, DB = 0x5100, DD = 0x5200;

  putDispatchDesc(DA, 8, 32);
  putDispatchDesc(DB, 6, 32);
  putDrawDesc(DD);

  resetBackend();
  resetDut();

  // ---------------------------------------------------------------- baseline
  // A alone, uninterrupted.
  configureRing(0, RA, 0x20, 0xA1, 3);
  putCmd(RA, 0x00, 1, 0, 64, DA);
  putCmd(RA, 0x10, 5, 0, 0, 0xA1);
  cfg[0].enable = true;
  auto lambdaA = [&]() { return head(0) == 0x20 && !dut->io_busy; };
  check(runUntil(lambdaA, 50000, "baseline A"), "baseline A completed");
  check(!fault(0), "baseline A did not fault");
  check(fenceAck(0) == 0xA1, "baseline A reached its fence");
  std::vector<uint32_t> goldenA(8 * 32);
  for (uint32_t wg = 0; wg < 8; wg++)
    for (uint32_t l = 0; l < 32; l++)
      goldenA[wg * 32 + l] = get32(outBase(0) + wg * 0x100u + l * 4u);
  for (uint32_t wg = 0; wg < 8; wg++)
    for (uint32_t l = 0; l < 32; l++)
      check(goldenA[wg * 32 + l] == outWord(0, wg, l),
            "baseline A output is the expected deterministic word");

  // B alone, uninterrupted (single-context regression for the second grid).
  cfg[0].enable = false;
  configureRing(1, RB, 0x20, 0xB1, 3);
  putCmd(RB, 0x00, 1, 0, 64, DB);
  putCmd(RB, 0x10, 5, 0, 0, 0xB1);
  cfg[1].enable = true;
  auto lambdaB = [&]() { return head(1) == 0x20 && !dut->io_busy; };
  check(runUntil(lambdaB, 50000, "baseline B"), "baseline B completed");
  check(!fault(1), "baseline B did not fault");
  check(fenceAck(1) == 0xB1, "baseline B reached its fence");
  std::vector<uint32_t> goldenB(6 * 32);
  for (uint32_t wg = 0; wg < 6; wg++)
    for (uint32_t l = 0; l < 32; l++)
      goldenB[wg * 32 + l] = get32(outBase(1) + wg * 0x100u + l * 4u);

  // ------------------------------------------------- two-context preemption
  // Fresh CP state and output image. A is preempted after its third workgroup
  // has been launched; B then runs to completion; A resumes at savedWg.
  cfg[1].enable = false;
  pulseReset(0);
  pulseReset(1);
  clearOutputs();
  resetBackend();
  wgLatency = 32; // plenty of cycles between boundaries

  configureRing(0, RA, 0x20, 0xA1, 3);
  configureRing(1, RB, 0x20, 0xB1, 0);
  cfg[0].enable = true;
  cfg[1].enable = false; // keep B idle until A is paused

  auto progress3 = [&]() { return progress(0) >= 3; };
  check(runUntil(progress3, 50000, "A reaches three launched WGs"),
        "A reached the preemption point");
  const uint64_t reqCycle = cycles;
  cfg[0].preempt = true;

  auto pausedPred = [&]() { return (preStatus(0) & 0x1u) != 0; };
  check(runUntil(pausedPred, 50000, "A pauses at a WG boundary"),
        "A paused at a workgroup boundary");
  const uint64_t pauseCycle = cycles;
  const uint32_t saved = savedWg(0);
  check(saved >= 3 && saved < 8, "saved next-WG cursor is after N WGs");
  check(head(0) == 0x00, "paused A head still names the DISPATCH command");
  check((preStatus(0) & 0x2u) == 0, "A is paused, not yet resumed");
  const int64_t measuredDrain = int64_t(pauseCycle) - int64_t(reqCycle);
  check(int64_t(preCycles(0)) + 2 >= measuredDrain &&
        int64_t(preCycles(0)) <= measuredDrain + 2,
        "preempt drain latency counter matches the measured pause");
  check(preCycles(0) <= uint32_t(wgLatency + 8),
        "preempt drain is bounded by one workgroup");
  // The first `saved` workgroups are already in memory; the rest are not.
  for (uint32_t wg = 0; wg < saved; wg++)
    for (uint32_t l = 0; l < 32; l++)
      check(get32(outBase(0) + wg * 0x100u + l * 4u) == outWord(0, wg, l),
            "pre-pause A workgroup output is present");
  for (uint32_t wg = saved; wg < 8; wg++)
    check(get32(outBase(0) + wg * 0x100u) == 0,
          "post-pause A workgroup output is absent");

  // Run B to completion while A is paused.
  cfg[1].enable = true;
  auto bDone = [&]() { return head(1) == 0x20 && !dut->io_busy; };
  check(runUntil(bDone, 50000, "B completes while A is paused"),
        "B completed under context isolation");
  check(!fault(1), "B did not fault");
  check(fenceAck(1) == 0xB1, "B reached its fence");
  check(head(0) == 0x00 && (preStatus(0) & 0x1u) != 0,
        "A stayed paused while B ran");
  check(savedWg(0) == saved, "A's saved cursor was not disturbed by B");

  // Resume A and let it reach its fence.
  cfg[0].preempt = false;
  auto aDone = [&]() { return head(0) == 0x20 && !dut->io_busy; };
  check(runUntil(aDone, 50000, "A resumes and completes"),
        "A resumed at the saved cursor and completed");
  check(!fault(0), "resumed A did not fault");
  check(fenceAck(0) == 0xA1, "resumed A reached its fence");
  check((preStatus(0) & 0x2u) != 0, "resume evidence bit is set");
  for (uint32_t wg = 0; wg < 8; wg++)
    for (uint32_t l = 0; l < 32; l++)
      check(get32(outBase(0) + wg * 0x100u + l * 4u) == goldenA[wg * 32 + l],
            "resumed A output word matches the uninterrupted run");
  for (uint32_t wg = 0; wg < 6; wg++)
    for (uint32_t l = 0; l < 32; l++)
      check(get32(outBase(1) + wg * 0x100u + l * 4u) == goldenB[wg * 32 + l],
            "B output word matches its uninterrupted run");

  std::printf("preempt: savedWg=%u drain=%u cycles, A resume+finish=%llu cycles\n",
              saved, preCycles(0),
              (unsigned long long)(cycles - pauseCycle));

  // ------------------------------------------------ negative: held workgroup
  // A workgroup that never reaches a boundary (the barrier-outstanding /
  // non-draining analogue) must not be preempted inside. The per-context
  // watchdog reports fault 0x48 instead of silently corrupting it.
  cfg[0].enable = false;
  cfg[1].enable = false;
  pulseReset(0);
  pulseReset(1);
  clearOutputs();
  resetBackend();
  wgLatency = 1000000;
  holdWg = true;
  configureRing(0, RA, 0x20, 0xA2, 3);
  cfg[0].watchdog = 80;
  cfg[0].enable = true;
  auto launched = [&]() { return launchActive; };
  check(runUntil(launched, 50000, "held WG launches"), "held WG launched");
  cfg[0].preempt = true;
  // While the WG is held, no pause may be reported.
  for (int i = 0; i < 40; i++) {
    step();
    check((preStatus(0) & 0x1u) == 0,
          "held WG did not report a mid-workgroup pause");
  }
  auto hangPred = [&]() { return fault(0); };
  check(runUntil(hangPred, 5000, "watchdog reports the held WG"),
        "held WG ended in reported fault, not a silent pause");
  check(faultCode(0) == 0x48, "held WG fault is the hang watchdog 0x48");
  check((preStatus(0) & 0x1u) == 0, "held WG left no saved pause state");
  holdWg = false;
  cfg[0].watchdog = 0;

  // ---------------------------------------- negative: DRAW is not preemptible
  cfg[0].preempt = false;
  cfg[0].enable = false;
  pulseReset(0);
  pulseClearFault(0);
  resetBackend();
  configureRing(0, RD, 0x20, 0xD1, 3);
  putCmd(RD, 0x00, 2, 0, 128, DD); // DRAW
  putCmd(RD, 0x10, 5, 0, 0, 0xD1);
  cfg[0].enable = true;
  auto drawStarted = [&]() { return progress(0) >= 1; };
  check(runUntil(drawStarted, 50000, "DRAW starts"), "DRAW command started");
  cfg[0].preempt = true;
  // The DRAW completes at its own command boundary (head advances from the
  // DRAW to the following FENCE) and the preempt request then holds the
  // context, exactly like the pre-existing boundary-first behavior.
  auto drawBoundary = [&]() { return head(0) == 0x10 && !dut->io_busy; };
  check(runUntil(drawBoundary, 200000, "DRAW retires at its command boundary"),
        "DRAW completed rather than pausing mid-command");
  check(!fault(0), "DRAW preempt request is a report, not a fault");
  check((preStatus(0) & 0x1u) == 0, "DRAW was never paused mid-command");
  check((preStatus(0) & 0x4u) != 0, "DRAW request reported as deferred");
  check((preStatus(0) & 0x8u) != 0, "DRAW request reported unsupported mid-command");
  cfg[0].preempt = false;
  auto drawDone = [&]() { return head(0) == 0x20 && !dut->io_busy; };
  check(runUntil(drawDone, 200000, "DRAW ring drains after resume"),
        "DRAW ring completed after the request was released");
  check(fenceAck(0) == 0xD1, "DRAW reached its fence");

  // -------------------------------------- A2f mid-workgroup checkpoint path
  // The opt-in profile requests a CU spill while a DISPATCH is in-flight.
  // The fake CU accepts, CP saves the in-flight WG index with the mid-WG bit,
  // and resume re-launches that same WG with checkpointRestore set.
  cfg[0].enable = false;
  cfg[1].enable = false;
  pulseReset(0);
  pulseReset(1);
  clearOutputs();
  resetBackend();
  wgLatency = 200;
  configureRing(0, RA, 0x20, 0xA1, 3);
  cfg[0].ckptEnable = true;
  cfg[0].ckptSpillBase = 0x6000;
  cfg[0].ckptSpillSize = 0x1000;
  cfg[0].enable = true;
  auto midStarted = [&]() { return progress(0) >= 1 && launchActive; };
  check(runUntil(midStarted, 50000, "mid-WG A starts"), "mid-WG A in flight");
  const uint64_t reqsBefore = ckptReqs;
  const uint64_t restoreBefore = ckptRestoreLaunches;
  cfg[0].preempt = true;
  auto midPaused = [&]() { return (preStatus(0) & 0x11u) == 0x11u; };
  check(runUntil(midPaused, 50000, "mid-WG A pauses on checkpoint"),
        "mid-WG A checkpointed and paused");
  check(savedWg(0) == 0, "mid-WG saved cursor names the in-flight WG");
  check(head(0) == 0x00, "mid-WG paused head still names DISPATCH");
  check(ckptReqs == reqsBefore + 1, "CP requested exactly one CU spill");
  check(lastCkptBase == 0x6000 && lastCkptSize == 0x1000 &&
        lastCkptCtx == 0, "CP forwarded the context spill config");
  wgLatency = 16;
  cfg[0].preempt = false;
  auto restoreSeen = [&]() { return ckptRestoreLaunches == restoreBefore + 1; };
  check(runUntil(restoreSeen, 50000, "mid-WG resume launches restore"),
        "mid-WG resume re-launched the saved WG with restore");
  check(lastLaunchCkptRestore, "resumed launch sets checkpointRestore");
  auto aMidDone = [&]() { return head(0) == 0x20 && !dut->io_busy; };
  check(runUntil(aMidDone, 200000, "mid-WG A completes after restore"),
        "mid-WG A completed after restore");
  check(!fault(0), "mid-WG A did not fault");
  check(fenceAck(0) == 0xA1, "mid-WG A reached its fence");
  check((preStatus(0) & 0x2u) != 0, "mid-WG resumed evidence bit is set");
  for (uint32_t wg = 0; wg < 8; wg++)
    for (uint32_t l = 0; l < 32; l++)
      check(get32(outBase(0) + wg * 0x100u + l * 4u) == goldenA[wg * 32 + l],
            "mid-WG restored A output matches uninterrupted run");

  // Rejected checkpoint: CP falls back to the default WG-boundary pause with
  // no mid-WG flag, and the workload's output is still the golden image.
  cfg[0].enable = false;
  pulseReset(0);
  clearOutputs();
  resetBackend();
  ckptAutoAccept = false;
  ckptLatency = 2;
  wgLatency = 160;
  configureRing(0, RA, 0x20, 0xA3, 3);
  cfg[0].ckptEnable = true;
  cfg[0].ckptSpillBase = 0x6000;
  cfg[0].ckptSpillSize = 0x1000;
  cfg[0].enable = true;
  auto rejStarted = [&]() { return progress(0) >= 1 && launchActive; };
  check(runUntil(rejStarted, 50000, "reject case A starts"),
        "reject case A in flight");
  const uint64_t doneBefore = ckptDoneSeen;
  cfg[0].preempt = true;
  auto rejHandled = [&]() { return ckptDoneSeen == doneBefore + 1; };
  check(runUntil(rejHandled, 50000, "CU rejects checkpoint"),
        "CU rejection observed by CP");
  check((preStatus(0) & 0x11u) == 0,
        "rejected checkpoint does not pause mid-workgroup");
  auto fallbackPause = [&]() {
    return (preStatus(0) & 0x1u) != 0 && (preStatus(0) & 0x10u) == 0;
  };
  check(runUntil(fallbackPause, 50000, "boundary fallback pause"),
        "rejected checkpoint falls back to WG boundary");
  check(savedWg(0) >= 1, "boundary fallback saved the next WG cursor");
  cfg[0].preempt = false;
  wgLatency = 16;
  auto rejDone = [&]() { return head(0) == 0x20 && !dut->io_busy; };
  check(runUntil(rejDone, 200000, "reject case A completes"),
        "reject case A completed after boundary fallback");
  check(!fault(0), "reject case A did not fault");
  check(fenceAck(0) == 0xA1, "reject case A reached its fence");
  for (uint32_t wg = 0; wg < 8; wg++)
    for (uint32_t l = 0; l < 32; l++)
      check(get32(outBase(0) + wg * 0x100u + l * 4u) == goldenA[wg * 32 + l],
            "reject-fallback A output matches uninterrupted run");
  ckptAutoAccept = true;

  std::printf("CP preempt test: %d failure(s), %llu cycles, %llu launches\n",
              failures, (unsigned long long)cycles,
              (unsigned long long)launches);
  if (failures == 0) std::printf("PASS\n");
  delete dut;
  return failures == 0 ? 0 : 1;
}
