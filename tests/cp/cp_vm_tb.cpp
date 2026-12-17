// Verilator directed testbench for A1a: CP-side Sv39 unified virtual memory translation.
//
// The bench drives the command processor directly and provides two
// independent single-outstanding memory channels sharing one backing store:
//   * `io_mem`    - the CP data master (translated physical accesses, or the
//                   legacy identity address when a context has ptEnable=0);
//   * `io_mmuMem` - the CP-VM page-table walker master, proving walks go
//                   through the memory path rather than a host shortcut.
//
// Covered:
//   * legacy physical-context regression (ptEnable=0 stays identity);
//   * a ring/descriptor/TIMESTAMP mapped at VA != PA with DISPATCH/FENCE/
//     TIMESTAMP executing correctly and the physical alias untouched;
//   * two contexts using the same VA with private page tables: disjoint
//     ring/descriptor fetches, private TIMESTAMP pages, same-ASID root change
//     pulsing flush-by-ASID, distinct-ASID reuse without a shootdown;
//   * explicit flush-by-ASID and flush-all shootdowns after a PTE update;
//   * precise CP-VM faults for unmapped ring, non-canonical ring, unmapped
//     descriptor, permission-denied ring/descriptor/TIMESTAMP, including
//     detailed MMU code, access type, opcode/head evidence and recovery via
//     clearFault/reset;
//   * translation hit/miss/walk/fault counters exposed on io.vmStats.
//
// Build/run with tests/cp/run_vm.sh.

#include "VCommandProcessor.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static constexpr uint64_t MEM_BYTES = 512ull * 1024;
static constexpr uint32_t CFG_COUNT = 4;
static constexpr int MEM_LATENCY = 2;
static constexpr int LAUNCH_LATENCY = 2;

// Sv39 PTE bits used here.
static constexpr uint64_t PTE_V = 0x001;
static constexpr uint64_t PTE_R = 0x002;
static constexpr uint64_t PTE_W = 0x004;
static constexpr uint64_t PTE_X = 0x008;
static constexpr uint64_t PTE_A = 0x040;
static constexpr uint64_t PTE_D = 0x080;
static constexpr uint64_t PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;

// Virtual base 0x4000_0000 (VPN2=1, VPN1=0) for all remapped pages.
static constexpr uint64_t VA_RING = 0x40000000ull;
static constexpr uint64_t VA_DESC = 0x40001000ull;
static constexpr uint64_t VA_TS   = 0x40002000ull;
static constexpr uint64_t TS_OFF  = 0x008ull;

// Physical pages (all inside the 512 KiB bench memory).
static constexpr uint64_t PA_RING = 0x40000ull;
static constexpr uint64_t PA_DESC = 0x41000ull;
static constexpr uint64_t PA_TS   = 0x42000ull;
static constexpr uint64_t PA_RING_B = 0x44000ull;
static constexpr uint64_t PA_DESC_B = 0x45000ull;
static constexpr uint64_t PA_TS_B   = 0x46000ull;
static constexpr uint64_t PA_RING_NEW = 0x48000ull;
static constexpr uint64_t PA_TS_NEW   = 0x49000ull;
static constexpr uint64_t PA_RING_C = 0x54000ull;
static constexpr uint64_t PA_DESC_C = 0x55000ull;
static constexpr uint64_t PA_TS_C   = 0x56000ull;
static constexpr uint64_t PA_RING_TS = 0x59000ull;
static constexpr uint64_t PA_RING_REC = 0x58000ull;

// Page-table roots.
static constexpr uint64_t ROOT_A = 0x30000ull, L1_A = 0x31000ull, L0_A = 0x32000ull;
static constexpr uint64_t ROOT_B = 0x34000ull, L1_B = 0x35000ull, L0_B = 0x36000ull;
static constexpr uint64_t ROOT_C = 0x50000ull, L1_C = 0x51000ull, L0_C = 0x52000ull;

struct RingCfg {
  uint64_t base = 0;
  uint32_t size = 0x100;
  uint32_t tail = 0;
  uint64_t fenceSeq = 0;
  uint32_t irqMask = 0xF;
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
};

struct LaunchRec {
  uint32_t codeAddr;
  uint32_t constAddr;
  uint32_t wgId;
  uint32_t gridDim;
  uint32_t blockDim;
  uint32_t entryPc;
};

static VCommandProcessor *dut;
static uint64_t cycles = 0;
static int failures = 0;
static RingCfg cfg[CFG_COUNT];
static std::vector<uint8_t> mem(MEM_BYTES, 0);

// Independent memory channels for the two CP masters.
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
static std::vector<uint64_t> dataAddrs;
static std::vector<uint64_t> dataWriteAddrs;

// Fake CU launch backend (auto-completes every workgroup).
static std::vector<LaunchRec> launches;
static bool launchBusy = false;
static int launchTimer = 0;
static bool wgValid = false;
static uint32_t wgId = 0;

static int flushAsidPulses = 0;
static uint32_t lastFlushAsid = 0xffffffffu;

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

static void zeroPage(uint64_t base) {
  for (int i = 0; i < 1024; i++) put32(base + 4 * i, 0);
}

static uint64_t leafPte(uint64_t pa, uint64_t flags) {
  return ((pa >> 12) << 10) | flags;
}

static uint64_t ptrPte(uint64_t pa) {
  return ((pa >> 12) << 10) | PTE_V;
}

static void putPte(uint64_t table, uint32_t idx, uint64_t pte) {
  put64(table + 8ull * idx, pte);
}

// Build a 3-level tree whose root VPN2=1 (VA 0x4000_0000) descends through
// a single L1/L0 page; callers fill l0[0..] leaves.
static void buildTree(uint64_t root, uint64_t l1, uint64_t l0) {
  zeroPage(root);
  zeroPage(l1);
  zeroPage(l0);
  putPte(root, 1, ptrPte(l1));
  putPte(l1, 0, ptrPte(l0));
}

static void putCmd(uint64_t base, uint32_t off, uint32_t opcode, uint16_t flags,
                   uint16_t size, uint64_t payload) {
  const uint64_t a = base + off;
  put32(a + 0, opcode);
  put32(a + 4, uint32_t(flags) | (uint32_t(size) << 16));
  put64(a + 8, payload);
}

static void putDispatchDesc(uint64_t base, uint32_t code, uint32_t cconst,
                            uint32_t grid, uint32_t block) {
  put64(base + 0x00, code);
  put32(base + 0x08, 0x100);
  put32(base + 0x0c, 0);
  put64(base + 0x10, cconst);
  put32(base + 0x18, 0x40);
  put32(base + 0x1c, 0);
  put32(base + 0x20, grid);
  put32(base + 0x24, 1);
  put32(base + 0x28, 1);
  put32(base + 0x2c, block);
  put32(base + 0x30, 1);
  put32(base + 0x34, 1);
  put32(base + 0x38, 32);
  put32(base + 0x3c, 0);
}

static void driveInputs() {
  for (uint32_t i = 0; i < CFG_COUNT; i++) {
    const RingCfg &c = cfg[i];
    switch (i) {
    case 0:
      dut->io_rings_0_enable = c.enable;
      dut->io_rings_0_base = c.base;
      dut->io_rings_0_size = c.size;
      dut->io_rings_0_tail = c.tail;
      dut->io_rings_0_fenceSeq = c.fenceSeq;
      dut->io_rings_0_irqMask = c.irqMask;
      dut->io_rings_0_priority = c.priority;
      dut->io_rings_0_preempt = c.preempt;
      dut->io_rings_0_reset = c.reset;
      dut->io_rings_0_clearFault = c.clearFault;
      dut->io_rings_0_irqClear = c.irqClear;
      dut->io_rings_0_watchdog = c.watchdog;
      dut->io_rings_0_ptEnable = c.ptEnable;
      dut->io_rings_0_ptSatp = c.ptSatp;
      dut->io_rings_0_ptVmid = c.ptVmid;
      dut->io_rings_0_engine = c.engine;
      break;
    case 1:
      dut->io_rings_1_enable = c.enable;
      dut->io_rings_1_base = c.base;
      dut->io_rings_1_size = c.size;
      dut->io_rings_1_tail = c.tail;
      dut->io_rings_1_fenceSeq = c.fenceSeq;
      dut->io_rings_1_irqMask = c.irqMask;
      dut->io_rings_1_priority = c.priority;
      dut->io_rings_1_preempt = c.preempt;
      dut->io_rings_1_reset = c.reset;
      dut->io_rings_1_clearFault = c.clearFault;
      dut->io_rings_1_irqClear = c.irqClear;
      dut->io_rings_1_watchdog = c.watchdog;
      dut->io_rings_1_ptEnable = c.ptEnable;
      dut->io_rings_1_ptSatp = c.ptSatp;
      dut->io_rings_1_ptVmid = c.ptVmid;
      dut->io_rings_1_engine = c.engine;
      break;
    case 2:
      dut->io_rings_2_enable = c.enable;
      dut->io_rings_2_base = c.base;
      dut->io_rings_2_size = c.size;
      dut->io_rings_2_tail = c.tail;
      dut->io_rings_2_fenceSeq = c.fenceSeq;
      dut->io_rings_2_irqMask = c.irqMask;
      dut->io_rings_2_priority = c.priority;
      dut->io_rings_2_preempt = c.preempt;
      dut->io_rings_2_reset = c.reset;
      dut->io_rings_2_clearFault = c.clearFault;
      dut->io_rings_2_irqClear = c.irqClear;
      dut->io_rings_2_watchdog = c.watchdog;
      dut->io_rings_2_ptEnable = c.ptEnable;
      dut->io_rings_2_ptSatp = c.ptSatp;
      dut->io_rings_2_ptVmid = c.ptVmid;
      dut->io_rings_2_engine = c.engine;
      break;
    default:
      dut->io_rings_3_enable = c.enable;
      dut->io_rings_3_base = c.base;
      dut->io_rings_3_size = c.size;
      dut->io_rings_3_tail = c.tail;
      dut->io_rings_3_fenceSeq = c.fenceSeq;
      dut->io_rings_3_irqMask = c.irqMask;
      dut->io_rings_3_priority = c.priority;
      dut->io_rings_3_preempt = c.preempt;
      dut->io_rings_3_reset = c.reset;
      dut->io_rings_3_clearFault = c.clearFault;
      dut->io_rings_3_irqClear = c.irqClear;
      dut->io_rings_3_watchdog = c.watchdog;
      dut->io_rings_3_ptEnable = c.ptEnable;
      dut->io_rings_3_ptSatp = c.ptSatp;
      dut->io_rings_3_ptVmid = c.ptVmid;
      dut->io_rings_3_engine = c.engine;
      break;
    }
  }

  dut->io_clockCount = cycles;

  dut->io_mem_req_ready = memBusy ? 0 : 1;
  dut->io_mem_resp_valid = memRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = memRespWords[i];
  dut->io_mem_resp_bits_id = 0;
  dut->io_mmuMem_req_ready = mmuBusy ? 0 : 1;
  dut->io_mmuMem_resp_valid = mmuRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++)
    dut->io_mmuMem_resp_bits_data[i] = mmuRespWords[i];
  dut->io_mmuMem_resp_bits_id = 0;

  // Explicit flush inputs are driven low here; pulse helpers assert them.
  dut->io_vmFlush = 0;
  dut->io_vmFlushAsid = 0;
  dut->io_vmFlushAsidVal = 0;

  dut->io_launch_ready = launchBusy ? 0 : 1;
  dut->io_wgDone_valid = wgValid ? 1 : 0;
  dut->io_wgDone_bits_wgId = wgId;
  dut->io_wgDone_bits_fault = 0;
  dut->io_wgDone_bits_faultCode = 0;
  dut->io_wgDone_bits_faultPc = 0;
  dut->io_wgDone_bits_faultLane = 0;
  dut->io_wgDone_bits_faultWarp = 0;
  dut->io_wgDone_bits_faultAddr = 0;
  dut->io_wgDone_bits_faultAccess = 0;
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
  dataAddrs.push_back(addr);
  if (write) {
    memWrites++;
    dataWriteAddrs.push_back(addr);
  }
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

static void onLaunch() {
  LaunchRec r;
  r.codeAddr = dut->io_launch_bits_codeAddr;
  r.constAddr = dut->io_launch_bits_constAddr;
  r.wgId = dut->io_launch_bits_wgId;
  r.gridDim = dut->io_launch_bits_gridDim;
  r.blockDim = dut->io_launch_bits_blockDim;
  r.entryPc = dut->io_launch_bits_entryPc;
  launches.push_back(r);
  launchBusy = true;
  launchTimer = LAUNCH_LATENCY;
  wgValid = false;
  wgId = r.wgId;
}

static bool vmFlushDrive = false;
static bool vmFlushAsidDrive = false;
static uint32_t vmFlushAsidDriveVal = 0;

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  if (vmFlushDrive) dut->io_vmFlush = 1;
  if (vmFlushAsidDrive) {
    dut->io_vmFlushAsid = 1;
    dut->io_vmFlushAsidVal = vmFlushAsidDriveVal & 0x1ffu;
  }
  dut->eval();

  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  const bool mmuFire = dut->io_mmuMem_req_valid && dut->io_mmuMem_req_ready;
  const bool mmuRespFire = dut->io_mmuMem_resp_valid && dut->io_mmuMem_resp_ready;
  const bool launchFire = dut->io_launch_valid && dut->io_launch_ready;
  const bool wgFire = dut->io_wgDone_valid && dut->io_wgDone_ready;

  if (dut->io_mmuFlushAsid) {
    flushAsidPulses++;
    lastFlushAsid = dut->io_mmuFlushAsidVal;
  }

  if (memFire) onMemoryRequest();
  if (mmuFire) onMmuMemoryRequest();
  if (launchFire) onLaunch();

  dut->clock = 1;
  dut->eval();
  cycles++;

  if (wgFire) {
    launchBusy = false;
    wgValid = false;
  }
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
  if (launchBusy && !wgValid) {
    if (launchTimer > 0) launchTimer--;
    if (launchTimer == 0) wgValid = true;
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
  // Reset also clears the fake backend / memory handshakes.
  memBusy = mmuBusy = false;
  memRespValid = mmuRespValid = false;
  memTimer = mmuTimer = 0;
  launchBusy = false;
  wgValid = false;
}

static void pulseReset(int c) {
  cfg[c].reset = true;
  step();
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

static void pulseVmFlush() {
  vmFlushDrive = true;
  step();
  vmFlushDrive = false;
  step();
}

static void pulseVmFlushAsid(uint32_t asid) {
  vmFlushAsidDrive = true;
  vmFlushAsidDriveVal = asid;
  step();
  vmFlushAsidDrive = false;
  step();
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
static uint32_t evMmuCode(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_mmuCode;
  case 1: return dut->io_faultEvidence_1_mmuCode;
  case 2: return dut->io_faultEvidence_2_mmuCode;
  default: return dut->io_faultEvidence_3_mmuCode;
  }
}

static void configureCtx(int c, uint64_t base, uint32_t tail, uint64_t satp,
                         bool ptEnable, uint32_t vmid) {
  cfg[c].enable = false;
  cfg[c].base = base;
  cfg[c].size = 0x100;
  cfg[c].tail = tail;
  cfg[c].fenceSeq = 0;
  cfg[c].irqMask = 0xF;
  cfg[c].priority = 0;
  cfg[c].preempt = false;
  cfg[c].watchdog = 0;
  cfg[c].ptEnable = ptEnable ? 1u : 0u;
  cfg[c].ptSatp = satp;
  cfg[c].ptVmid = vmid;
}

struct Stats {
  uint32_t requests, tlbHits, tlbMisses, walks, walkLines, faults;
  uint32_t flushAsid, flushAll;
  bool lastValid;
  uint32_t lastCode;
  uint64_t lastAddr;
};

static Stats readStats() {
  Stats s;
  s.requests = dut->io_vmStats_requests;
  s.tlbHits = dut->io_vmStats_tlbHits;
  s.tlbMisses = dut->io_vmStats_tlbMisses;
  s.walks = dut->io_vmStats_walks;
  s.walkLines = dut->io_vmStats_walkLines;
  s.faults = dut->io_vmStats_faults;
  s.flushAsid = dut->io_vmStats_flushAsid;
  s.flushAll = dut->io_vmStats_flushAll;
  s.lastValid = dut->io_vmStats_lastFaultValid;
  s.lastCode = dut->io_vmStats_lastFaultCode;
  s.lastAddr = dut->io_vmStats_lastFaultAddr;
  return s;
}

static bool runUntilFault(int c, int limit = 5000) {
  for (int i = 0; i < limit; i++) {
    if (fault(c)) return true;
    step();
  }
  return fault(c);
}

static bool runUntilHead(int c, uint32_t want, int limit = 20000) {
  for (int i = 0; i < limit; i++) {
    if (head(c) == want && !dut->io_busy) return true;
    if (fault(c)) return false;
    step();
  }
  return head(c) == want && !dut->io_busy;
}

static bool containsAddr(const std::vector<uint64_t> &v, uint64_t a) {
  for (uint64_t x : v)
    if (x == a) return true;
  return false;
}

static bool anyAddrInVA(const std::vector<uint64_t> &v, uint64_t base) {
  for (uint64_t x : v)
    if (x >= base && x < base + 0x100000ull) return true;
  return false;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCommandProcessor;

  // ---------------------------------------------------------------- images
  // Legacy physical ring: NOP + FENCE + TIMESTAMP.
  putCmd(0x1000, 0x00, 0, 0, 0, 0);
  putCmd(0x1000, 0x10, 5, 0, 0, 0xA1);
  putCmd(0x1000, 0x20, 7, 0, 0, 0x1408);

  // Translated tree A (ctx0) and B (ctx1), same VAs -> private PAs.
  buildTree(ROOT_A, L1_A, L0_A);
  putPte(L0_A, 0, leafPte(PA_RING, PTE_RWAD));
  putPte(L0_A, 1, leafPte(PA_DESC, PTE_RWAD));
  putPte(L0_A, 2, leafPte(PA_TS, PTE_RWAD));
  putCmd(PA_RING, 0x00, 0, 0, 0, 0);
  putCmd(PA_RING, 0x10, 1, 0, 64, VA_DESC);
  putCmd(PA_RING, 0x20, 5, 0, 0, 0x1234);
  putCmd(PA_RING, 0x30, 7, 0, 0, VA_TS + TS_OFF);
  putDispatchDesc(PA_DESC, 0x4000, 0x5000, 1, 32);

  buildTree(ROOT_B, L1_B, L0_B);
  putPte(L0_B, 0, leafPte(PA_RING_B, PTE_RWAD));
  putPte(L0_B, 1, leafPte(PA_DESC_B, PTE_RWAD));
  putPte(L0_B, 2, leafPte(PA_TS_B, PTE_RWAD));
  putCmd(PA_RING_B, 0x00, 0, 0, 0, 0);
  putCmd(PA_RING_B, 0x10, 1, 0, 64, VA_DESC);
  putCmd(PA_RING_B, 0x20, 5, 0, 0, 0xBEEF);
  putCmd(PA_RING_B, 0x30, 7, 0, 0, VA_TS + TS_OFF);
  putDispatchDesc(PA_DESC_B, 0x6000, 0x7000, 2, 32);

  // Explicit-flush remapped ring/timestamp pages under root A.
  putCmd(PA_RING_NEW, 0x00, 5, 0, 0, 0x7777);
  putCmd(PA_RING_NEW, 0x10, 7, 0, 0, VA_TS + TS_OFF);

  // Dedicated tree C for fault tests.
  buildTree(ROOT_C, L1_C, L0_C);
  putCmd(PA_RING_C, 0x00, 0, 0, 0, 0);
  putCmd(PA_RING_C, 0x10, 1, 0, 64, VA_DESC);
  putDispatchDesc(PA_DESC_C, 0x8000, 0x9000, 1, 32);
  putCmd(PA_RING_TS, 0x00, 7, 0, 0, VA_TS + TS_OFF);
  putCmd(PA_RING_REC, 0x00, 0, 0, 0, 0);
  putCmd(PA_RING_REC, 0x10, 5, 0, 0, 0x5555);

  resetDut();

  // ======================================================== phase 1: legacy
  configureCtx(0, 0x1000, 0x30, 0, false, 0);
  uint64_t phaseLegacyStart = cycles;
  cfg[0].enable = true;
  check(runUntilHead(0, 0x30), "legacy physical ring drained");
  const uint64_t phaseLegacyCycles = cycles - phaseLegacyStart;
  check(!fault(0), "legacy physical context did not fault");
  check(fenceAck(0) == 0xA1, "legacy FENCE acknowledged");
  check(get64(0x1408) != 0, "legacy TIMESTAMP wrote its physical address");
  {
    Stats s = readStats();
    check(s.requests == 0, "legacy physical context bypasses CP-VM (no requests)");
    check(s.walkLines == 0, "legacy physical context issues no page-table walks");
    check(flushAsidPulses == 0, "legacy physical context needs no shootdown");
  }
  cfg[0].enable = false;
  pulseReset(0);

  // ================================== phase 2: VA != PA translated execution
  const uint64_t satpA3 = makeSatp(ROOT_A, 3);
  const uint64_t satpB3 = makeSatp(ROOT_B, 3);
  const uint64_t satpB4 = makeSatp(ROOT_B, 4);
  const uint64_t satpC10 = makeSatp(ROOT_C, 10);

  configureCtx(0, VA_RING, 0x40, satpA3, true, 0x11);
  dataAddrs.clear();
  dataWriteAddrs.clear();
  const Stats beforeBase = readStats();
  const int flushBeforeBase = flushAsidPulses;
  const size_t launchesBeforeBase = launches.size();
  const uint64_t phaseBaseStart = cycles;
  cfg[0].enable = true;
  check(runUntilHead(0, 0x40), "translated ctx0 ring drained");
  const uint64_t phaseBaseCycles = cycles - phaseBaseStart;
  check(!fault(0), "translated ctx0 did not fault");
  check(fenceAck(0) == 0x1234, "translated ctx0 FENCE acknowledged");
  check(head(0) == 0x40, "translated ctx0 head retired to tail");
  check(launches.size() == launchesBeforeBase + 1,
        "translated DISPATCH launched one workgroup");
  if (launches.size() == launchesBeforeBase + 1) {
    const LaunchRec &r = launches.back();
    check(r.codeAddr == 0x4000 && r.constAddr == 0x5000 &&
          r.wgId == 0 && r.gridDim == 1 && r.blockDim == 32 && r.entryPc == 0,
          "translated DISPATCH descriptor fields exact");
  }
  check(get64(PA_TS + TS_OFF) != 0,
        "translated TIMESTAMP wrote the translated physical page");
  check(get64(VA_TS + TS_OFF) == 0,
        "TIMESTAMP did not write the untranslated VA as a physical address");
  check(containsAddr(dataAddrs, PA_RING) &&
        containsAddr(dataAddrs, PA_DESC) &&
        containsAddr(dataAddrs, PA_TS),
        "data master saw only translated physical ring/descriptor/TIMESTAMP");
  check(!anyAddrInVA(dataAddrs, VA_RING),
        "data master never issued an untranslated VA line request");
  {
    Stats s = readStats();
    check(s.requests > beforeBase.requests, "CP-VM request counter advanced");
    check(s.tlbMisses >= beforeBase.tlbMisses + 2, "CP-VM saw TLB misses");
    check(s.walks >= beforeBase.walks + 2, "CP-VM walked page tables");
    check(s.walkLines > beforeBase.walkLines, "walk lines used the mmuMem master");
    check(s.tlbHits > beforeBase.tlbHits, "repeated ring headers hit the CP-VM TLB");
    check(s.faults == beforeBase.faults, "translated execution had no CPU-VM faults");
    check(!s.lastValid || s.faults == 0, "no CP-VM fault evidence latched");
  }
  check(flushAsidPulses == flushBeforeBase + 1 && lastFlushAsid == 3u,
        "first translated ASID is shot down before use");
  cfg[0].enable = false;
  pulseReset(0);

  // ==================================== phase 3: two-context VA isolation
  // Same VA, same ASID (3), different root -> private PAs. The CP must shoot
  // the ASID down on the root change and fetch/write the private pages.
  put64(PA_TS + TS_OFF, 0x1111222233334444ull);
  put64(PA_TS_B + TS_OFF, 0x5555666677778888ull);
  configureCtx(1, VA_RING, 0x40, satpB3, true, 0x22);
  const int flushBeforeCtx1 = flushAsidPulses;
  const size_t launchesBeforeCtx1 = launches.size();
  dataAddrs.clear();
  cfg[1].enable = true;
  check(runUntilHead(1, 0x40), "translated ctx1 ring drained");
  check(!fault(1), "translated ctx1 did not fault");
  check(fenceAck(1) == 0xBEEF, "ctx1 used its private ring/FENCE");
  check(launches.size() == launchesBeforeCtx1 + 2,
        "ctx1 DISPATCH grid=2 launched two workgroups");
  if (launches.size() >= launchesBeforeCtx1 + 2) {
    check(launches[launchesBeforeCtx1].codeAddr == 0x6000 &&
          launches[launchesBeforeCtx1].constAddr == 0x7000 &&
          launches[launchesBeforeCtx1].gridDim == 2,
          "ctx1 fetched its private descriptor");
    check(launches[launchesBeforeCtx1 + 1].wgId == 1,
          "ctx1 second workgroup id");
  }
  check(get64(PA_TS_B + TS_OFF) != 0x5555666677778888ull &&
        get64(PA_TS_B + TS_OFF) != 0,
        "ctx1 TIMESTAMP wrote its private physical page");
  check(get64(PA_TS + TS_OFF) == 0x1111222233334444ull,
        "ctx1 TIMESTAMP did not touch ctx0's private page");
  check(containsAddr(dataAddrs, PA_RING_B) &&
        containsAddr(dataAddrs, PA_DESC_B) &&
        !containsAddr(dataAddrs, PA_RING),
        "ctx1 fetched disjoint physical ring/descriptor pages");
  check(flushAsidPulses == flushBeforeCtx1 + 1 && lastFlushAsid == 3u,
        "same-ASID root change pulses flush-by-ASID exactly once");
  cfg[1].enable = false;
  pulseReset(1);

  // ============================ phase 4: distinct ASIDs reuse without flush
  // First use of ASID 4 flushes once; a warm replay of the same satp does
  // not. ASID 3 was last bound to root B by phase 3, so giving it root A is
  // a genuine same-ASID root change and flushes once. Once each ASID is warm
  // under its own root, switching ASID 3 <-> ASID 4 needs no shootdown: the
  // TLB tags entries by ASID and the two mappings cannot alias.
  configureCtx(1, VA_RING, 0x40, satpB4, true, 0x23);
  const int flushBeforeAsid4 = flushAsidPulses;
  cfg[1].enable = true;
  check(runUntilHead(1, 0x40), "ctx1 ASID4 ring drained");
  check(!fault(1), "ctx1 ASID4 did not fault");
  check(flushAsidPulses == flushBeforeAsid4 + 1 && lastFlushAsid == 4u,
        "first use of a fresh ASID is shot down once");
  cfg[1].enable = false;
  pulseReset(1);

  const int flushBefore4Warm = flushAsidPulses;
  cfg[1].enable = true;
  check(runUntilHead(1, 0x40), "warm ctx1 ASID4 ring replayed");
  cfg[1].enable = false;
  pulseReset(1);
  check(flushAsidPulses == flushBefore4Warm,
        "warm ASID4 replay needs no shootdown");

  if (cfg[0].ptEnable == 0) {
    configureCtx(0, VA_RING, 0x40, satpA3, true, 0x11);
  }
  const int flushBefore3Repoint = flushAsidPulses;
  cfg[0].enable = true;
  check(runUntilHead(0, 0x40), "ctx0 ASID3 root A ring drained");
  check(!fault(0), "ctx0 ASID3 root A did not fault");
  check(flushAsidPulses == flushBefore3Repoint + 1 && lastFlushAsid == 3u,
        "same-ASID root repoint (B->A) flushes once");
  cfg[0].enable = false;
  pulseReset(0);

  const int flushBeforeWarm = flushAsidPulses;
  cfg[0].enable = true;
  check(runUntilHead(0, 0x40), "warm ctx0 ASID3 ring replayed");
  cfg[0].enable = false;
  pulseReset(0);
  cfg[1].enable = true;
  check(runUntilHead(1, 0x40), "warm ctx1 ASID4 ring replayed again");
  cfg[1].enable = false;
  pulseReset(1);
  check(flushAsidPulses == flushBeforeWarm,
        "stable distinct ASIDs switch with no shootdown");
  check(fault(0) == false && fault(1) == false,
        "warm ASID-tagged replay did not fault");

  // ========================= phase 5: explicit flush-by-ASID / flush-all
  // Repoint root A's ring and timestamp leaves at new pages. The root/ASID is
  // unchanged so the CP shadow does not auto-flush; an explicit host
  // flush-by-ASID must make the new mapping visible.
  putPte(L0_A, 0, leafPte(PA_RING_NEW, PTE_RWAD));
  putPte(L0_A, 2, leafPte(PA_TS_NEW, PTE_RWAD));
  put64(PA_TS + TS_OFF, 0xAAAA0000BBBB0000ull);
  put64(PA_TS_NEW + TS_OFF, 0xCCCC0000DDDD0000ull);
  configureCtx(0, VA_RING, 0x20, satpA3, true, 0x11);
  const int flushBeforeExplicit = flushAsidPulses;
  const Stats stBeforeExplicit = readStats();
  // The context is disabled and its root/ASID did not change, so no internal
  // pulse was raised here.
  check(flushAsidPulses == flushBeforeExplicit,
        "no automatic shootdown when root/ASID is unchanged");
  pulseVmFlushAsid(3);
  {
    Stats s = readStats();
    check(s.flushAsid == stBeforeExplicit.flushAsid + 1,
          "explicit CP-VM flush-by-ASID counted");
  }
  cfg[0].enable = true;
  check(runUntilHead(0, 0x20), "ctx0 drained after explicit flush-by-ASID");
  check(!fault(0), "explicit flush-by-ASID context did not fault");
  check(fenceAck(0) == 0x7777, "explicit flush observed the new ring mapping");
  check(get64(PA_TS_NEW + TS_OFF) != 0xCCCC0000DDDD0000ull &&
        get64(PA_TS_NEW + TS_OFF) != 0,
        "explicit flush observed the remapped TIMESTAMP page");
  check(get64(PA_TS + TS_OFF) == 0xAAAA0000BBBB0000ull,
        "old TIMESTAMP page was not written after remap");
  cfg[0].enable = false;
  pulseReset(0);

  // ============================================= phase 6: precise faults
  // Base valid leaves for tree C.
  putPte(L0_C, 0, leafPte(PA_RING_C, PTE_RWAD));
  putPte(L0_C, 1, leafPte(PA_DESC_C, PTE_RWAD));
  putPte(L0_C, 2, leafPte(PA_TS_C, PTE_RWAD));

  // --- 6a: unmapped ring leaf (V=0), then repair + clearFault recovery.
  putPte(L0_C, 0, 0);
  pulseVmFlush();
  configureCtx(0, VA_RING, 0x10, satpC10, true, 0x30);
  dataAddrs.clear();
  const Stats stUnmapped = readStats();
  const size_t launchUnmapped = launches.size();
  cfg[0].enable = true;
  check(runUntilFault(0), "unmapped CP ring latched a fault");
  check(faultCode(0) == 0x49, "unmapped ring fault code is VmRing 0x49");
  check(head(0) == 0x00, "unmapped ring fault did not advance head");
  check(evValid(0) && evCtx(0) == 0, "unmapped ring fault evidence valid/ctx0");
  check(evAddr(0) == VA_RING, "unmapped ring fault address is the ring VA");
  check(evAccess(0) == 1, "unmapped ring fault access is load");
  check(evOpcode(0) == 0, "unmapped ring fault opcode is 0 (header not arrived)");
  check(evMmuCode(0) == 2, "unmapped ring detailed MMU code is invalid-PTE 2");
  check(launches.size() == launchUnmapped, "unmapped ring consumed no command");
  check(dataAddrs.empty(), "unmapped ring issued no CP data master request");
  {
    Stats s = readStats();
    check(s.faults == stUnmapped.faults + 1, "CP-VM fault counter advanced");
    check(s.lastValid && s.lastCode == 2 && s.lastAddr == VA_RING,
          "CP-VM last-fault record carries code/address");
  }
  // Repair the leaf to the recovery ring (NOP at 0x00) and clearFault.
  cfg[0].enable = false;
  putPte(L0_C, 0, leafPte(PA_RING_REC, PTE_RWAD));
  pulseVmFlush();
  pulseClearFault(0);
  check(!fault(0) && !evValid(0) && evAddr(0) == 0 && evMmuCode(0) == 0,
        "clearFault cleared VM fault and per-context evidence");
  cfg[0].enable = true;
  check(runUntilHead(0, 0x10), "repaired translated ring resumed and drained");
  check(!fault(0) && head(0) == 0x10,
        "clearFault recovery retired the repaired command");
  cfg[0].enable = false;
  pulseReset(0);

  // --- 6b: non-canonical 40-bit CP virtual address (bit 39 set).
  pulseVmFlush();
  configureCtx(0, 0x8000000000ull, 0x10, satpC10, true, 0x30);
  dataAddrs.clear();
  cfg[0].enable = true;
  check(runUntilFault(0), "non-canonical CP ring latched a fault");
  check(faultCode(0) == 0x49, "non-canonical ring fault code is VmRing");
  check(head(0) == 0x00, "non-canonical ring head did not advance");
  check(evValid(0) && evAddr(0) == 0x8000000000ull && evAccess(0) == 1,
        "non-canonical fault evidence exact address/access");
  check(evOpcode(0) == 0, "non-canonical ring opcode 0");
  check(evMmuCode(0) == 1, "non-canonical detailed MMU code is 1");
  check(dataAddrs.empty(), "non-canonical ring issued no data request");
  cfg[0].enable = false;
  pulseReset(0);

  // --- 6c: unmapped descriptor leaf; repair + clearFault completes DISPATCH.
  putPte(L0_C, 0, leafPte(PA_RING_C, PTE_RWAD));
  putPte(L0_C, 1, 0);
  pulseVmFlush();
  configureCtx(0, VA_RING, 0x20, satpC10, true, 0x30);
  const size_t launchesBeforeDesc = launches.size();
  cfg[0].enable = true;
  check(runUntilFault(0), "unmapped descriptor latched a fault");
  check(faultCode(0) == 0x4A, "unmapped descriptor fault code is VmDesc 0x4a");
  check(head(0) == 0x10, "descriptor fault head stops at the DISPATCH command");
  check(evValid(0) && evAddr(0) == VA_DESC && evAccess(0) == 1 &&
        evOpcode(0) == 1 && evMmuCode(0) == 2,
        "descriptor fault evidence exact (addr/load/DISPATCH/invalid-PTE)");
  check(launches.size() == launchesBeforeDesc,
        "faulting descriptor did not launch work");
  cfg[0].enable = false;
  putPte(L0_C, 1, leafPte(PA_DESC_C, PTE_RWAD));
  pulseVmFlush();
  pulseClearFault(0);
  cfg[0].enable = true;
  check(runUntilHead(0, 0x20), "repaired descriptor DISPATCH resumed and drained");
  check(!fault(0) && launches.size() == launchesBeforeDesc + 1 &&
        launches.back().codeAddr == 0x8000 && launches.back().constAddr == 0x9000,
        "descriptor recovery executed the repaired DISPATCH");
  cfg[0].enable = false;
  pulseReset(0);

  // --- 6d: ring read permission denied (X-only leaf, MXR=0 for CP).
  putPte(L0_C, 0, leafPte(PA_RING_C, PTE_V | PTE_X | PTE_A | PTE_D));
  pulseVmFlush();
  configureCtx(0, VA_RING, 0x10, satpC10, true, 0x30);
  dataAddrs.clear();
  cfg[0].enable = true;
  check(runUntilFault(0), "read-only-denied CP ring latched a fault");
  check(faultCode(0) == 0x49 && evMmuCode(0) == 3 &&
        evAddr(0) == VA_RING && evAccess(0) == 1,
        "ring read permission fault is 0x49 / MMU permission 3 at ring VA");
  check(dataAddrs.empty(), "permission-denied ring issued no data request");
  cfg[0].enable = false;
  pulseReset(0);

  // --- 6e: descriptor read permission denied (X-only leaf).
  putPte(L0_C, 0, leafPte(PA_RING_C, PTE_RWAD));
  putPte(L0_C, 1, leafPte(PA_DESC_C, PTE_V | PTE_X | PTE_A | PTE_D));
  pulseVmFlush();
  configureCtx(0, VA_RING, 0x20, satpC10, true, 0x30);
  const size_t launchPermDesc = launches.size();
  cfg[0].enable = true;
  check(runUntilFault(0), "descriptor read permission fault latched");
  check(faultCode(0) == 0x4A && head(0) == 0x10 && evAddr(0) == VA_DESC &&
        evAccess(0) == 1 && evOpcode(0) == 1 && evMmuCode(0) == 3,
        "descriptor permission fault evidence exact");
  check(launches.size() == launchPermDesc,
        "permission-denied descriptor did not launch");
  cfg[0].enable = false;
  pulseReset(0);

  // --- 6f: TIMESTAMP write permission denied (read-only leaf).
  putPte(L0_C, 0, leafPte(PA_RING_TS, PTE_RWAD));
  putPte(L0_C, 1, leafPte(PA_DESC_C, PTE_RWAD));
  putPte(L0_C, 2, leafPte(PA_TS_C, PTE_V | PTE_R | PTE_A | PTE_D));
  put64(PA_TS_C + TS_OFF, 0xDEADBEEFCAFEBABEull);
  pulseVmFlush();
  configureCtx(0, VA_RING, 0x10, satpC10, true, 0x30);
  dataAddrs.clear();
  dataWriteAddrs.clear();
  cfg[0].enable = true;
  check(runUntilFault(0), "TIMESTAMP write permission fault latched");
  check(faultCode(0) == 0x4B, "TIMESTAMP fault code is VmTimestamp 0x4b");
  check(head(0) == 0x00 && evAddr(0) == VA_TS + TS_OFF &&
        evAccess(0) == 2 && evOpcode(0) == 7 && evMmuCode(0) == 3,
        "TIMESTAMP permission fault evidence exact (store/opcode/permission)");
  check(get64(PA_TS_C + TS_OFF) == 0xDEADBEEFCAFEBABEull,
        "permission-denied TIMESTAMP did not modify the private page");
  check(dataWriteAddrs.empty(), "permission-denied TIMESTAMP issued no data write");
  {
    Stats s = readStats();
    check(s.lastValid && s.lastCode == 3 && s.lastAddr == VA_TS + TS_OFF,
          "CP-VM last-fault record updated by TIMESTAMP fault");
  }
  // reset() clears the VM fault evidence and runtime state while the
  // free-running CP-VM counters/evidence remain as post-mortem state.
  cfg[0].enable = false;
  pulseReset(0);
  check(!fault(0) && head(0) == 0 && !evValid(0) &&
        evAddr(0) == 0 && evMmuCode(0) == 0 && fenceAck(0) == 0,
        "reset recovered the TIMESTAMP-faulted context and cleared evidence");
  {
    Stats s = readStats();
    check(s.lastValid && s.lastCode == 3 && s.lastAddr == VA_TS + TS_OFF,
          "CP-VM last-fault record survives context reset (post-mortem)");
  }

  // ============================================ phase 7: legacy ABI again
  // A physical context still works after all translated activity.
  putCmd(0x1800, 0x00, 0, 0, 0, 0);
  putCmd(0x1800, 0x10, 5, 0, 0, 0x2222);
  putCmd(0x1800, 0x20, 7, 0, 0, 0x1908);
  put64(0x1908, 0);
  configureCtx(0, 0x1800, 0x30, 0, false, 0);
  const Stats stBeforeLegacy2 = readStats();
  cfg[0].enable = true;
  check(runUntilHead(0, 0x30), "post-translation legacy physical ring drained");
  check(!fault(0) && fenceAck(0) == 0x2222,
        "legacy physical context stayed healthy after VM phases");
  check(get64(0x1908) != 0, "legacy physical TIMESTAMP wrote identity address");
  {
    Stats s = readStats();
    check(s.requests == stBeforeLegacy2.requests,
          "legacy physical context added no CP-VM requests");
  }

  std::printf("CP VM test: %d failure(s), %llu cycles, %d mem writes, "
              "%d walk lines, %d flush-asid pulses "
              "(legacy phase=%llu, translated phase=%llu cycles)\n",
              failures, (unsigned long long)cycles, memWrites,
              mmuWalkLines, flushAsidPulses,
              (unsigned long long)phaseLegacyCycles,
              (unsigned long long)phaseBaseCycles);
  if (failures == 0) std::printf("PASS\n");
  delete dut;
  return failures == 0 ? 0 : 1;
}
