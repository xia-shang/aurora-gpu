// Verilator directed testbench for A1b: additive packet-stream ring mode.
//
// The bench drives the G7 multi-context CommandProcessor directly with the
// same flat memory model, fake launch/CU backend, fake rasterizer and fake ROP
// used by the other CP benches. It proves:
//
//   * the legacy 16-byte command ring is byte/cycle identical (the exact
//     cp_tb ring still drains in 131 cycles with the same 19 memory requests,
//     launches, raster/ROP starts, fence history, scratch and timestamp);
//   * a packet ring carrying NOP/DISPATCH/FENCE/DRAW/FENCE/WRITE_REG/TIMESTAMP
//     produces the same launch/raster/ROP/fence/scratch results as the legacy
//     ring, with the capability/version and packet counters checked;
//   * multiple back-to-back packets, a packet spanning a 64-byte line
//     boundary, and a ring wrap-around at the end of the ring;
//   * a packet ring under CP-VM translation (ptEnable=1, VA != PA) translates
//     both the header line and a payload line fetched from the next line;
//   * two contexts running simultaneously, one legacy and one packet;
//   * the negative validation matrix with precise fault codes and evidence:
//     bad type (0x4c), bad opcode (0x4d), zero/oversized/mismatched count
//     (0x4e), truncated packet (0x4f), ring-wrap crossing (0x50), unknown
//     flags (0x51), and non-dword ring alignment (0x42); the head does not
//     advance on a fault and clearFault/reset recover after repair.
//
// Build/run with tests/cp/run_pkt.sh.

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
static constexpr int RASTER_LATENCY = 6;
static constexpr int ROP_LATENCY = 5;
static constexpr uint32_t RASTER_FRAGS = 70;

// Packet header constants (docs/cp-abi.md §2.1).
static constexpr uint32_t PKT_TYPE = 3u;
static constexpr uint32_t PKT_NOP = 0;
static constexpr uint32_t PKT_DISPATCH = 1;
static constexpr uint32_t PKT_DRAW = 2;
static constexpr uint32_t PKT_FENCE = 5;
static constexpr uint32_t PKT_WAIT = 6;
static constexpr uint32_t PKT_TIMESTAMP = 7;
static constexpr uint32_t PKT_WRITE_REG = 8;
static constexpr uint32_t PKT_QUERY_BEGIN = 9;
static constexpr uint32_t PKT_QUERY_END = 10;
static constexpr uint32_t PKT_COND_BEGIN = 11;
static constexpr uint32_t PKT_COND_END = 12;

static constexpr uint8_t FAULT_BAD_CONFIG = 0x42;
static constexpr uint8_t FAULT_PKT_BAD_TYPE = 0x4c;
static constexpr uint8_t FAULT_PKT_BAD_OPCODE = 0x4d;
static constexpr uint8_t FAULT_PKT_BAD_COUNT = 0x4e;
static constexpr uint8_t FAULT_PKT_TRUNCATED = 0x4f;
static constexpr uint8_t FAULT_PKT_WRAP = 0x50;
static constexpr uint8_t FAULT_PKT_BAD_FLAGS = 0x51;
static constexpr uint8_t FAULT_VM_QUERY = 0x52;
static constexpr uint8_t FAULT_VM_COND = 0x53;
static constexpr uint8_t FAULT_COND_ADDR = 0x54;

// Sv39 PTE bits and remapped VA pages (same layout as cp_vm_tb.cpp).
static constexpr uint64_t PTE_V = 0x001;
static constexpr uint64_t PTE_R = 0x002;
static constexpr uint64_t PTE_W = 0x004;
static constexpr uint64_t PTE_X = 0x008;
static constexpr uint64_t PTE_A = 0x040;
static constexpr uint64_t PTE_D = 0x080;
static constexpr uint64_t PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;
static constexpr uint64_t VA_RING = 0x40000000ull;
static constexpr uint64_t VA_DESC = 0x40001000ull;
static constexpr uint64_t VA_TS = 0x40002000ull;
static constexpr uint64_t TS_OFF = 0x008ull;
static constexpr uint64_t PA_RING = 0x40000ull;
static constexpr uint64_t PA_DESC = 0x41000ull;
static constexpr uint64_t PA_TS = 0x42000ull;
static constexpr uint64_t ROOT_A = 0x30000ull, L1_A = 0x31000ull, L0_A = 0x32000ull;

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
  uint32_t packetMode = 0;
  uint32_t engine = 0;
};

struct LaunchRec {
  uint32_t codeAddr, constAddr, wgId, gridDim, blockDim, entryPc;
  bool operator==(const LaunchRec &o) const {
    return codeAddr == o.codeAddr && constAddr == o.constAddr &&
           wgId == o.wgId && gridDim == o.gridDim &&
           blockDim == o.blockDim && entryPc == o.entryPc;
  }
};
struct RasterRec {
  uint32_t vertexBase, triCount, fragBase, countAddr, width, height;
  bool operator==(const RasterRec &o) const {
    return vertexBase == o.vertexBase && triCount == o.triCount &&
           fragBase == o.fragBase && countAddr == o.countAddr &&
           width == o.width && height == o.height;
  }
};
struct RopRec {
  uint32_t fragBase, colorBase, depthBase, fragCount, width, height;
  uint32_t depthEnable, depthWrite, depthFunc, blendMode, writeMask;
  bool operator==(const RopRec &o) const {
    return fragBase == o.fragBase && colorBase == o.colorBase &&
           depthBase == o.depthBase && fragCount == o.fragCount &&
           width == o.width && height == o.height &&
           depthEnable == o.depthEnable && depthWrite == o.depthWrite &&
           depthFunc == o.depthFunc && blendMode == o.blendMode &&
           writeMask == o.writeMask;
  }
};

static VCommandProcessor *dut;
static uint64_t cycles = 0;
static int failures = 0;
static RingCfg cfg[CFG_COUNT];
static std::vector<uint8_t> mem(MEM_BYTES, 0);

static bool memBusy = false;
static int memTimer = 0;
static bool memRespValid = false;
static uint32_t memRespWords[16] = {0};
static bool mmuBusy = false;
static int mmuTimer = 0;
static bool mmuRespValid = false;
static uint32_t mmuRespWords[16] = {0};
static int memRequests = 0;
static int memWrites = 0;
static int mmuWalkLines = 0;
static std::vector<uint64_t> dataAddrs;

static std::vector<LaunchRec> launches;
static std::vector<RasterRec> rasterStarts;
static std::vector<RopRec> ropStarts;
static std::vector<uint64_t> ackHistory;
static bool launchBusy = false;
static int launchTimer = 0;
static bool wgValid = false;
static uint32_t wgId = 0;
static bool rasterBusy = false;
static bool rasterDone = false;
static int rasterTimer = 0;
static bool ropBusy = false;
static bool ropDone = false;
static int ropTimer = 0;
static uint32_t ropPassed = 0;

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

// ---------------------------------------------------------------- legacy ring
static void putCmd(uint32_t base, uint32_t off, uint32_t opcode, uint16_t flags,
                   uint16_t size, uint64_t payload) {
  const uint64_t a = base + off;
  put32(a + 0, opcode);
  put32(a + 4, uint32_t(flags) | (uint32_t(size) << 16));
  put64(a + 8, payload);
}

// ------------------------------------------------------------- packet builder
static uint32_t pktHeader(uint32_t opcode, uint32_t count) {
  return (PKT_TYPE << 30) | ((count & 0x3fffu) << 16) | (opcode & 0xffffu);
}

// Build one packet at `base + off` from a header and payload dwords. Returns
// the offset just past the packet.
static uint32_t putPacketRaw(uint32_t base, uint32_t off, uint32_t header,
                             const std::vector<uint32_t> &payload) {
  put32(base + off, header);
  for (size_t i = 0; i < payload.size(); i++)
    put32(base + off + 4 + 4 * uint32_t(i), payload[i]);
  return off + 4 + 4 * uint32_t(payload.size());
}

// All supported packets carry a trailing flags dword ({flags_word}).
static uint32_t putPktNop(uint32_t base, uint32_t off, uint32_t flags = 0) {
  return putPacketRaw(base, off, pktHeader(PKT_NOP, 1), {flags});
}
static uint32_t putPktU64(uint32_t base, uint32_t off, uint32_t opcode,
                          uint64_t value, uint32_t flags = 0) {
  return putPacketRaw(base, off, pktHeader(opcode, 3),
                      {uint32_t(value), uint32_t(value >> 32), flags});
}
static uint32_t putPktWriteReg(uint32_t base, uint32_t off, uint32_t reg,
                               uint32_t value, uint32_t flags = 0) {
  return putPacketRaw(base, off, pktHeader(PKT_WRITE_REG, 3),
                      {value, reg, flags});
}

// Snapshot types for legacy/packet equivalence.
struct Snapshot {
  std::vector<LaunchRec> launches;
  std::vector<RasterRec> rasters;
  std::vector<RopRec> rops;
  std::vector<uint64_t> acks;
  uint32_t scratch2;
  uint64_t ropPassed;
};
static Snapshot snap() {
  Snapshot s;
  s.launches = launches;
  s.rasters = rasterStarts;
  s.rops = ropStarts;
  s.acks = ackHistory;
  s.scratch2 = dut->io_scratch_0_2;
  s.ropPassed = dut->io_ropPassed;
  return s;
}
static void clearBackend() {
  launches.clear();
  rasterStarts.clear();
  ropStarts.clear();
  ackHistory.clear();
  launchBusy = wgValid = false;
  rasterBusy = rasterDone = false;
  ropBusy = ropDone = false;
  ropPassed = 0;
  launchTimer = rasterTimer = ropTimer = 0;
}
static void clearCounters() {
  memRequests = memWrites = mmuWalkLines = 0;
  dataAddrs.clear();
}

static void putDispatchDesc(uint32_t base, uint32_t code, uint32_t cconst,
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
static void putDrawDesc(uint32_t base) {
  put64(base + 0x00, 0x6000);
  put64(base + 0x08, 0x7000);
  put32(base + 0x10, 2);
  put32(base + 0x14, 1);
  put32(base + 0x18, 1);
  put32(base + 0x1c, 32);
  put32(base + 0x20, 1);
  put32(base + 0x24, 1);
  put32(base + 0x28, 64);
  put32(base + 0x2c, 2);
  put64(base + 0x30, 0x8000);
  put64(base + 0x38, 0x9000);
  put64(base + 0x40, 0xA000);
  put64(base + 0x48, 0xB000);
  put64(base + 0x50, 0xC000);
  put64(base + 0x58, 0xD000);
  put64(base + 0x60, 0xE000);
  put32(base + 0x68, 0x8);
  put32(base + 0x6c, 0xF << 6);
  put32(base + 0x70, 64);
  put32(base + 0x74, 48);
  put64(base + 0x78, 0);
}

// Sv39 helpers.
static uint64_t makeSatp(uint64_t root, uint32_t asid) {
  return (uint64_t(8) << 60) | (uint64_t(asid & 0x1ffu) << 44) |
         ((root >> 12) & 0xffffffffffull);
}
static uint64_t leafPte(uint64_t pa, uint64_t flags) {
  return ((pa >> 12) << 10) | flags;
}
static void zeroPage(uint64_t base) {
  for (int i = 0; i < 1024; i++) put32(base + 4 * i, 0);
}
static void putPte(uint64_t table, uint32_t idx, uint64_t pte) {
  put64(table + 8ull * idx, pte);
}
static void buildTree(uint64_t root, uint64_t l1, uint64_t l0) {
  zeroPage(root);
  zeroPage(l1);
  zeroPage(l0);
  putPte(root, 1, ((l1 >> 12) << 10) | PTE_V);
  putPte(l1, 0, ((l0 >> 12) << 10) | PTE_V);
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
      dut->io_rings_0_packetMode = c.packetMode;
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
      dut->io_rings_1_packetMode = c.packetMode;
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
      dut->io_rings_2_packetMode = c.packetMode;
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
      dut->io_rings_3_packetMode = c.packetMode;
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

  dut->io_raster_busy = rasterBusy ? 1 : 0;
  dut->io_raster_done = rasterDone ? 1 : 0;
  dut->io_raster_fragCount = RASTER_FRAGS;
  dut->io_raster_fault = 0;
  dut->io_rop_busy = ropBusy ? 1 : 0;
  dut->io_rop_done = ropDone ? 1 : 0;
  dut->io_rop_fault = 0;
  dut->io_rop_passed = ropPassed;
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

static void recordAck() {
  static uint64_t last[CFG_COUNT] = {0, 0, 0, 0};
  for (uint32_t i = 0; i < CFG_COUNT; i++) {
    if (i != 0) continue;
    if (dut->io_ringStatus_0_fenceAck != last[0]) {
      ackHistory.push_back(dut->io_ringStatus_0_fenceAck);
      last[0] = dut->io_ringStatus_0_fenceAck;
    }
  }
}

static void step() {
  dut->clock = 0;
  dut->eval();
  driveInputs();
  dut->eval();

  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  const bool mmuFire = dut->io_mmuMem_req_valid && dut->io_mmuMem_req_ready;
  const bool mmuRespFire =
      dut->io_mmuMem_resp_valid && dut->io_mmuMem_resp_ready;
  const bool launchFire = dut->io_launch_valid && dut->io_launch_ready;
  const bool wgFire = dut->io_wgDone_valid && dut->io_wgDone_ready;
  const bool rasterStart = dut->io_raster_start && !rasterBusy;
  const bool ropStart = dut->io_rop_start && !ropBusy;

  if (memFire) {
    const uint64_t addr = dut->io_mem_req_bits_addr;
    const bool write = dut->io_mem_req_bits_write;
    const uint64_t strb = dut->io_mem_req_bits_strb;
    uint32_t wdata[16];
    for (int i = 0; i < 16; i++) wdata[i] = dut->io_mem_req_bits_data[i];
    memRequests++;
    dataAddrs.push_back(addr);
    if (write) memWrites++;
    serveMemory(addr, write, strb, wdata, memRespWords);
    memBusy = true;
    memTimer = MEM_LATENCY;
    memRespValid = false;
  }
  if (mmuFire) {
    const uint64_t addr = dut->io_mmuMem_req_bits_addr;
    const bool write = dut->io_mmuMem_req_bits_write;
    const uint64_t strb = dut->io_mmuMem_req_bits_strb;
    uint32_t wdata[16];
    for (int i = 0; i < 16; i++) wdata[i] = dut->io_mmuMem_req_bits_data[i];
    mmuWalkLines++;
    serveMemory(addr, write, strb, wdata, mmuRespWords);
    mmuBusy = true;
    mmuTimer = MEM_LATENCY;
    mmuRespValid = false;
  }
  if (launchFire) {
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
  if (wgFire) {
    launchBusy = false;
    wgValid = false;
  }
  if (rasterStart) {
    RasterRec r;
    r.vertexBase = dut->io_raster_vertexBase;
    r.triCount = dut->io_raster_triCount;
    r.fragBase = dut->io_raster_fragBase;
    r.countAddr = dut->io_raster_countAddr;
    r.width = dut->io_raster_widthIn;
    r.height = dut->io_raster_heightIn;
    rasterStarts.push_back(r);
    rasterBusy = true;
    rasterTimer = RASTER_LATENCY;
  }
  if (ropStart) {
    RopRec r;
    r.fragBase = dut->io_rop_fragBase;
    r.colorBase = dut->io_rop_colorBase;
    r.depthBase = dut->io_rop_depthBase;
    r.fragCount = dut->io_rop_fragCount;
    r.width = dut->io_rop_widthIn;
    r.height = dut->io_rop_heightIn;
    r.depthEnable = dut->io_rop_depthEnable;
    r.depthWrite = dut->io_rop_depthWrite;
    r.depthFunc = dut->io_rop_depthFunc;
    r.blendMode = dut->io_rop_blendMode;
    r.writeMask = dut->io_rop_writeMask;
    ropStarts.push_back(r);
    ropBusy = true;
    ropTimer = ROP_LATENCY;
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
  if (launchBusy && !wgValid) {
    if (launchTimer > 0) launchTimer--;
    if (launchTimer == 0) wgValid = true;
  }
  if (rasterDone) {
    rasterDone = false;
  } else if (rasterBusy) {
    if (rasterTimer > 0) rasterTimer--;
    if (rasterTimer == 0) {
      rasterBusy = false;
      rasterDone = true;
    }
  }
  if (ropDone) {
    ropDone = false;
  } else if (ropBusy) {
    if (ropTimer > 0) ropTimer--;
    if (ropTimer == 0) {
      ropBusy = false;
      ropDone = true;
      ropPassed = RASTER_FRAGS;
    }
  }
  recordAck();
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
static void pulseReset(int c) {
  cfg[c].enable = false;
  cfg[c].reset = true;
  step();
  cfg[c].reset = false;
  step();
  step();
}
static void pulseClearFault(int c) {
  cfg[c].clearFault = true;
  step();
  cfg[c].clearFault = false;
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
static uint32_t evHdr(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_packetHeader;
  case 1: return dut->io_faultEvidence_1_packetHeader;
  case 2: return dut->io_faultEvidence_2_packetHeader;
  default: return dut->io_faultEvidence_3_packetHeader;
  }
}
static uint32_t evOff(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_packetOffset;
  case 1: return dut->io_faultEvidence_1_packetOffset;
  case 2: return dut->io_faultEvidence_2_packetOffset;
  default: return dut->io_faultEvidence_3_packetOffset;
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
static uint32_t evMmu(int c) {
  switch (c) {
  case 0: return dut->io_faultEvidence_0_mmuCode;
  case 1: return dut->io_faultEvidence_1_mmuCode;
  case 2: return dut->io_faultEvidence_2_mmuCode;
  default: return dut->io_faultEvidence_3_mmuCode;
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

static bool runUntilDone(int c, uint32_t wantHead, int limit = 20000) {
  for (int i = 0; i < limit; i++) {
    if (head(c) == wantHead && !dut->io_busy) return true;
    if (fault(c)) return false;
    step();
  }
  return head(c) == wantHead && !dut->io_busy;
}
static bool runUntilFault(int c, int limit = 20000) {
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
static bool containsAddr(uint64_t a) {
  for (uint64_t x : dataAddrs)
    if (x == a) return true;
  return false;
}
static bool anyAddrInVA(uint64_t base) {
  for (uint64_t x : dataAddrs)
    if (x >= base && x < base + 0x100000ull) return true;
  return false;
}
static void configureCtx(int c) {
  cfg[c] = RingCfg();
  cfg[c].ptEnable = 0;
  cfg[c].packetMode = 0;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCommandProcessor;

  // ================================================ phase 1: legacy regression
  putCmd(0x1000, 0x00, 0, 0, 0, 0);
  putCmd(0x1000, 0x10, 1, 0, 64, 0x2000);
  putCmd(0x1000, 0x20, 5, 0, 0, 0x11);
  putCmd(0x1000, 0x30, 2, 0, 128, 0x2100);
  putCmd(0x1000, 0x40, 5, 0, 0, 0x88);
  putCmd(0x1000, 0x50, 8, 0, 0, (uint64_t(2) << 32) | 0xCAFE);
  putCmd(0x1000, 0x60, 7, 0, 0, 0xC100);
  putDispatchDesc(0x2000, 0x4000, 0x5000, 3, 32);
  putDrawDesc(0x2100);
  put64(0xC100, 0);

  for (uint32_t i = 0; i < CFG_COUNT; i++) configureCtx(i);
  cfg[0].base = 0x1000;
  cfg[0].size = 0x100;
  cfg[0].tail = 0x70;
  cfg[0].fenceSeq = 0x77;
  cfg[0].irqMask = 0xF;
  cfg[0].enable = true;
  resetDut();
  const uint64_t legacyStart = cycles;
  {
    bool ok = false;
    for (int i = 0; i < 200000; i++) {
      if (head(0) == 0x70 && !dut->io_busy) { ok = true; break; }
      if (fault(0)) break;
      step();
    }
    check(ok, "legacy regression ring drained");
  }
  check(!fault(0), "legacy regression ring did not fault");
  check(head(0) == 0x70, "legacy regression head retired to tail");
  const uint64_t legacyRingCycles = cycles - legacyStart;
  check(legacyRingCycles == 109,
        "legacy regression ring cycle count unchanged (got " +
            std::to_string(legacyRingCycles) + ", expected 109)");
  check(memRequests == 14,
        "legacy regression ring memory request count unchanged (got " +
            std::to_string(memRequests) + ", expected 14)");
  Snapshot legacySnap = snap();
  check(launches.size() == 8 && rasterStarts.size() == 1 && ropStarts.size() == 1,
        "legacy regression command outputs");
  check(ackHistory.size() == 3 && ackHistory[0] == 0x11 &&
        ackHistory[1] == 0x77 && ackHistory[2] == 0x88,
        "legacy regression fence history");
  check(dut->io_scratch_0_2 == 0xCAFE, "legacy regression scratch write");
  check(get64(0xC100) != 0, "legacy regression timestamp write");

  // Match cp_tb.cpp's bad-DRAW negative phase exactly so the full legacy
  // regression is 131 cycles / 19 memory requests as on master.
  for (int i = 0; i < 128; i++)
    mem[(0x2200 + i) % MEM_BYTES] = mem[(0x2100 + i) % MEM_BYTES];
  put32(0x2200 + 0x10, 0);  // invalid vs_grid.x
  putCmd(0x1000, 0x70, 2, 0, 128, 0x2200);
  cfg[0].tail = 0x80;
  {
    bool ok = false;
    for (int i = 0; i < 2000; i++) {
      step();
      if (fault(0)) { ok = true; break; }
    }
    check(ok, "legacy bad-DRAW negative faulted");
  }
  const uint64_t legacyCycles = cycles - legacyStart;
  check(cycles == 131,
        "legacy regression total cycle count unchanged (got " +
            std::to_string(cycles) + ", expected 131)");
  check(legacyCycles == 127,
        "legacy regression post-reset cycle count unchanged (got " +
            std::to_string(legacyCycles) + ", expected 127)");
  check(memRequests == 19,
        "legacy regression total memory request count unchanged (got " +
            std::to_string(memRequests) + ", expected 19)");
  check(faultCode(0) == 0x41, "legacy bad-DRAW fault code unchanged");
  check(head(0) == 0x70, "legacy bad-DRAW head unchanged");
  check(launches.size() == 8 && rasterStarts.size() == 1 &&
            ropStarts.size() == 1,
        "legacy bad-DRAW did not launch work");
  cfg[0].enable = false;
  pulseReset(0);
  clearBackend();
  clearCounters();

  // Check the A1b capability outputs before packet traffic.
  check(dut->io_pktCap_version == 1 && dut->io_pktCap_headerType == 3 &&
            dut->io_pktCap_maxPayloadDwords == 16 &&
            dut->io_pktCap_opcodeBitmap == 0x3fe7u,
        "packet capability/version/opcode bitmap");
  check(dut->io_pktStats_packets == 0 && dut->io_pktStats_payloadDwords == 0 &&
            dut->io_pktStats_faults == 0,
        "packet counters start at zero after legacy-only traffic");

  // ======================================= phase 2: packet equivalence to legacy
  const uint32_t PRING = 0x1200;
  uint32_t poff = 0;
  poff = putPktNop(PRING, poff, 0);                       // NOP
  poff = putPktU64(PRING, poff, PKT_DISPATCH, 0x2000);    // DISPATCH
  poff = putPktU64(PRING, poff, PKT_FENCE, 0x11);         // FENCE
  poff = putPktU64(PRING, poff, PKT_DRAW, 0x2100);        // DRAW
  poff = putPktU64(PRING, poff, PKT_FENCE, 0x88);         // FENCE
  poff = putPktWriteReg(PRING, poff, 2, 0xCAFE);          // WRITE_REG
  poff = putPktU64(PRING, poff, PKT_TIMESTAMP, 0xD108);   // TIMESTAMP
  check(poff == 0x68, "packet equivalence ring length 0x68");
  put64(0xD108, 0);
  configureCtx(0);
  cfg[0].base = PRING;
  cfg[0].size = 0x100;
  cfg[0].tail = poff;
  cfg[0].fenceSeq = 0x77;
  cfg[0].irqMask = 0xF;
  cfg[0].packetMode = 1;
  cfg[0].enable = true;
  {
    uint64_t t0 = cycles;
    check(runUntilDone(0, poff), "packet equivalence ring drained");
    check(!fault(0), "packet equivalence ring did not fault");
    std::fprintf(stderr, "  packet equivalence: %llu cycles\n",
                 (unsigned long long)(cycles - t0));
  }
  Snapshot pktSnap = snap();
  check(pktSnap.launches.size() == legacySnap.launches.size() &&
            pktSnap.launches == legacySnap.launches,
        "packet launches equal legacy launches");
  check(pktSnap.rasters.size() == legacySnap.rasters.size() &&
            pktSnap.rasters == legacySnap.rasters,
        "packet raster programming equals legacy");
  check(pktSnap.rops.size() == legacySnap.rops.size() &&
            pktSnap.rops == legacySnap.rops,
        "packet ROP programming equals legacy");
  check(pktSnap.acks == legacySnap.acks, "packet fence history equals legacy");
  check(pktSnap.scratch2 == legacySnap.scratch2, "packet scratch equals legacy");
  check(pktSnap.ropPassed == legacySnap.ropPassed, "packet ropPassed equals legacy");
  check(get64(0xD108) != 0, "packet TIMESTAMP wrote its target");
  check(dut->io_pktStats_packets == 7,
        "packet counter = 7 decoded packets (got " +
            std::to_string(dut->io_pktStats_packets) + ")");
  check(dut->io_pktStats_payloadDwords == 19,
        "payload counter = 19 dwords (got " +
            std::to_string(dut->io_pktStats_payloadDwords) + ")");
  cfg[0].enable = false;
  pulseReset(0);
  clearBackend();
  clearCounters();

  // ===================== phase 3: multi-packet, line crossing and wrap
  // Context 1: 7 NOPs + a 16-byte FENCE starting at ring offset 0x38 (spans
  // the 64-byte line boundary), followed by TIMESTAMP and NOP back-to-back.
  const uint32_t MPRING = 0x3000;
  poff = 0;
  for (int i = 0; i < 7; i++) poff = putPktNop(MPRING, poff);
  check(poff == 0x38, "seven NOPs end at 0x38");
  poff = putPktU64(MPRING, poff, PKT_FENCE, 0x2222);
  poff = putPktU64(MPRING, poff, PKT_TIMESTAMP, 0x1B08);
  poff = putPktNop(MPRING, poff);
  put64(0x1B08, 0);
  configureCtx(1);
  cfg[1].base = MPRING;
  cfg[1].size = 0x100;
  cfg[1].tail = poff;
  cfg[1].packetMode = 1;
  cfg[1].enable = true;
  check(runUntilDone(1, poff), "multi-packet/line-crossing ring drained");
  check(!fault(1), "multi-packet/line-crossing ring did not fault");
  check(head(1) == poff, "multi-packet head reaches tail");
  check(fenceAck(1) == 0x2222, "multi-packet FENCE ack");
  check(get64(0x1B08) != 0, "multi-packet TIMESTAMP wrote target");
  check(dut->io_pktStats_packets == 7 + 10,
        "packet counter after multi-packet ring");
  check(dut->io_pktStats_payloadDwords == 19 + 14,
        "payload counter after multi-packet ring");
  cfg[1].enable = false;
  pulseReset(1);

  // Ring wrap-around: 31 NOP packets fill 0..0xf7; an 8-byte NOP at 0xf8
  // ends exactly at the ring wrap boundary, then a 16-byte FENCE at offset 0
  // executes at free-running head 0x100.
  poff = 0;
  for (int i = 0; i < 31; i++) poff = putPktNop(MPRING, poff);
  check(poff == 0xf8, "31 NOPs end at 0xf8");
  configureCtx(1);
  cfg[1].base = MPRING;
  cfg[1].size = 0x100;
  cfg[1].tail = 0xf8;
  cfg[1].packetMode = 1;
  cfg[1].enable = true;
  check(runUntilHead(1, 0xf8), "pre-wrap packets drained to 0xf8");
  cfg[1].enable = false;
  step();
  // Overwrite the consumed start of the ring with the post-wrap FENCE and
  // place a boundary NOP at 0xf8.
  putPktNop(MPRING, 0xf8);
  putPktU64(MPRING, 0x00, PKT_FENCE, 0x4444);
  cfg[1].tail = 0x110;
  cfg[1].enable = true;
  check(runUntilHead(1, 0x110), "wrap packet sequence drained");
  check(!fault(1), "wrap packet sequence did not fault");
  check(fenceAck(1) == 0x4444, "post-wrap FENCE acknowledged");
  cfg[1].enable = false;
  pulseReset(1);
  clearCounters();

  // ===================== phase 4: translated VA packet ring (ptEnable=1)
  buildTree(ROOT_A, L1_A, L0_A);
  putPte(L0_A, 0, leafPte(PA_RING, PTE_RWAD));
  putPte(L0_A, 1, leafPte(PA_DESC, PTE_RWAD));
  putPte(L0_A, 2, leafPte(PA_TS, PTE_RWAD));
  // Packet ring: 7 NOPs then a FENCE at 0x38 spanning into the next line,
  // then DISPATCH and TIMESTAMP. The line-1 fetch must be translated too.
  poff = 0;
  for (int i = 0; i < 7; i++) poff = putPktNop(PA_RING, poff);
  poff = putPktU64(PA_RING, poff, PKT_FENCE, 0x5555);
  poff = putPktU64(PA_RING, poff, PKT_DISPATCH, VA_DESC);
  poff = putPktU64(PA_RING, poff, PKT_TIMESTAMP, VA_TS + TS_OFF);
  putDispatchDesc(PA_DESC, 0x4000, 0x5000, 1, 32);
  put64(PA_TS + TS_OFF, 0);
  clearBackend();
  clearCounters();
  configureCtx(0);
  cfg[0].base = VA_RING;
  cfg[0].size = 0x100;
  cfg[0].tail = poff;
  cfg[0].ptEnable = 1;
  cfg[0].ptSatp = makeSatp(ROOT_A, 3);
  cfg[0].ptVmid = 0x11;
  cfg[0].packetMode = 1;
  cfg[0].enable = true;
  check(runUntilDone(0, poff), "translated packet ring drained");
  check(!fault(0), "translated packet ring did not fault");
  check(fenceAck(0) == 0x5555, "translated packet FENCE ack");
  check(launches.size() == 1 && launches[0].codeAddr == 0x4000 &&
            launches[0].constAddr == 0x5000 && launches[0].gridDim == 1,
        "translated packet DISPATCH descriptor fields");
  check(get64(PA_TS + TS_OFF) != 0,
        "translated packet TIMESTAMP wrote the private physical page");
  check(containsAddr(PA_RING) && containsAddr(PA_RING + 64) &&
            containsAddr(PA_DESC) && containsAddr(PA_TS),
        "CP-VM translated packet header, payload line, descriptor and timestamp");
  check(!anyAddrInVA(VA_RING),
        "translated packet ring never issued an untranslated VA line fetch");
  check(dut->io_vmStats_requests > 0 && dut->io_vmStats_walks >= 2 &&
            dut->io_vmStats_faults == 0,
        "CP-VM counters advanced for translated packet fetches");
  cfg[0].enable = false;
  pulseReset(0);
  clearBackend();
  clearCounters();

  // ===================== phase 5: one legacy and one packet context
  putCmd(0x1800, 0x00, 0, 0, 0, 0);
  putCmd(0x1800, 0x10, 5, 0, 0, 0x7777);
  putCmd(0x1800, 0x20, 7, 0, 0, 0x1908);
  putCmd(0x1800, 0x30, 8, 0, 0, (uint64_t(1) << 32) | 0x1111);
  put64(0x1908, 0);
  uint32_t second = 0;
  second = putPktNop(0x1A00, second);
  second = putPktU64(0x1A00, second, PKT_FENCE, 0x8888);
  second = putPktU64(0x1A00, second, PKT_TIMESTAMP, 0x1B18);
  second = putPktWriteReg(0x1A00, second, 1, 0x2222);
  put64(0x1B18, 0);
  configureCtx(0);
  cfg[0].base = 0x1800;
  cfg[0].size = 0x100;
  cfg[0].tail = 0x40;
  cfg[0].packetMode = 0;
  configureCtx(1);
  cfg[1].base = 0x1A00;
  cfg[1].size = 0x100;
  cfg[1].tail = second;
  cfg[1].packetMode = 1;
  cfg[0].enable = true;
  cfg[1].enable = true;
  check(runUntilHead(0, 0x40) && runUntilHead(1, second),
        "legacy and packet contexts both drained");
  check(!fault(0) && !fault(1), "mixed-mode contexts did not fault");
  check(fenceAck(0) == 0x7777 && fenceAck(1) == 0x8888,
        "mixed-mode contexts have independent fences");
  check(get64(0x1908) != 0 && get64(0x1B18) != 0,
        "mixed-mode contexts wrote independent timestamps");
  check(dut->io_scratch_0_1 == 0x1111 && dut->io_scratch_1_1 == 0x2222,
        "mixed-mode contexts have independent scratch writes");
  cfg[0].enable = false;
  cfg[1].enable = false;
  pulseReset(0);
  pulseReset(1);
  clearBackend();
  clearCounters();

  // ======================================== phase 6: negative validation matrix
  const int C = 2;
  const uint32_t NRING = 0x5000;
  uint32_t faultBase = 0;

  // Helper macro-like lambda: check a packet validation fault and evidence.
  auto expectFault = [&](const char *name, uint8_t code, uint32_t expHead,
                         uint32_t expHdr, uint32_t expOp, uint32_t expOff,
                         uint32_t expAddr) {
    check(runUntilFault(C), std::string(name) + ": fault latched");
    check(faultCode(C) == code,
          std::string(name) + ": fault code 0x" +
              std::to_string(faultCode(C)) + " expected 0x" +
              std::to_string(int(code)));
    check(head(C) == expHead, std::string(name) + ": head unchanged");
    check(evValid(C) && evCtx(C) == uint32_t(C),
          std::string(name) + ": evidence valid/context");
    check(evOpcode(C) == expOp, std::string(name) + ": evidence opcode");
    check(evHdr(C) == expHdr, std::string(name) + ": evidence raw header");
    check(evOff(C) == expOff, std::string(name) + ": evidence ring offset");
    check(evAddr(C) == expAddr, std::string(name) + ": evidence ring address");
    faultBase++;
    check(dut->io_pktStats_faults == faultBase,
          std::string(name) + ": packet fault counter");
  };

  auto freshNeg = [&](uint32_t size, uint32_t tail) {
    cfg[C].enable = false;
    pulseReset(C);
    configureCtx(C);
    cfg[C].base = NRING;
    cfg[C].size = size;
    cfg[C].tail = tail;
    cfg[C].packetMode = 1;
    cfg[C].enable = true;
  };

  // 6a: bad header type.
  freshNeg(0x100, 0x08);
  putPacketRaw(NRING, 0, (2u << 30) | (1u << 16) | PKT_NOP, {0});
  expectFault("bad type", FAULT_PKT_BAD_TYPE, 0, (2u << 30) | (1u << 16),
              PKT_NOP, 0, NRING);
  // Repair the header in place and clearFault -> resumes at the same head.
  cfg[C].enable = false;
  putPktNop(NRING, 0);
  cfg[C].tail = 0x08;
  pulseClearFault(C);
  check(!fault(C) && evValid(C) == false, "clearFault cleared bad-type fault");
  cfg[C].enable = true;
  check(runUntilDone(C, 0x08), "repaired bad-type packet resumed");
  check(!fault(C), "repaired bad-type packet healthy");

  // 6b: bad opcode.
  freshNeg(0x100, 0x08);
  putPacketRaw(NRING, 0, pktHeader(0x33, 1), {0});
  expectFault("bad opcode", FAULT_PKT_BAD_OPCODE, 0, pktHeader(0x33, 1),
              0x33, 0, NRING);

  // 6c: zero payload count.
  freshNeg(0x100, 0x04);
  put32(NRING, pktHeader(PKT_NOP, 0));
  expectFault("zero count", FAULT_PKT_BAD_COUNT, 0, pktHeader(PKT_NOP, 0),
              PKT_NOP, 0, NRING);

  // 6d: oversized payload count (> max 16).
  freshNeg(0x100, 0x04);
  put32(NRING, pktHeader(PKT_NOP, 17));
  expectFault("oversized count", FAULT_PKT_BAD_COUNT, 0,
              pktHeader(PKT_NOP, 17), PKT_NOP, 0, NRING);

  // 6e: count does not match the opcode's fixed payload layout.
  freshNeg(0x100, 0x0c);
  putPacketRaw(NRING, 0, pktHeader(PKT_NOP, 2), {0, 0});
  expectFault("mismatched count", FAULT_PKT_BAD_COUNT, 0,
              pktHeader(PKT_NOP, 2), PKT_NOP, 0, NRING);

  // 6f: truncated packet (tail advertises only 8 of the 16 bytes).
  freshNeg(0x100, 0x08);
  put32(NRING, pktHeader(PKT_FENCE, 3));
  put32(NRING + 4, 0x1234);
  // Keep only the first payload dword visible to the producer.
  expectFault("truncated", FAULT_PKT_TRUNCATED, 0, pktHeader(PKT_FENCE, 3),
              PKT_FENCE, 0, NRING);
  // Complete the payload and tail, clearFault resumes at the same head.
  put32(NRING + 4, 0x1234);
  put32(NRING + 8, 0);
  put32(NRING + 12, 0);
  cfg[C].enable = false;
  cfg[C].tail = 0x10;
  pulseClearFault(C);
  cfg[C].enable = true;
  check(runUntilDone(C, 0x10), "completed truncated packet resumed");
  check(!fault(C) && fenceAck(C) == 0x1234,
        "completed truncated FENCE executed after clearFault");

  // 6g: packet crossing the ring wrap boundary.
  // Ring size 64: seven 8-byte NOPs occupy 0..0x37 and advance the head to
  // 0x38. A 16-byte FENCE at 0x38 would end at 0x48 > 0x40, so with tail
  // 0x48 (head..tail = 16 bytes, within ring size) it must fault PktWrap.
  freshNeg(0x40, 0x00);
  poff = 0;
  for (int i = 0; i < 7; i++) poff = putPktNop(NRING, poff);
  putPktU64(NRING, 0x38, PKT_FENCE, 0x9999);
  cfg[C].tail = 0x38;
  check(runUntilHead(C, 0x38), "pre-wrap NOPs drained to 0x38");
  cfg[C].enable = false;
  step();
  cfg[C].tail = 0x48;
  cfg[C].enable = true;
  expectFault("wrap", FAULT_PKT_WRAP, 0x38, pktHeader(PKT_FENCE, 3),
              PKT_FENCE, 0x38, NRING + 0x38);
  // Repair at the same head with an 8-byte NOP that ends at the boundary.
  putPktNop(NRING, 0x38);
  cfg[C].enable = false;
  cfg[C].tail = 0x40;
  pulseClearFault(C);
  cfg[C].enable = true;
  check(runUntilDone(C, 0x40), "repaired wrap packet resumed");
  check(!fault(C), "repaired wrap packet healthy");

  // 6h: unknown/reserved flags bits in the trailing flags dword.
  freshNeg(0x100, 0x10);
  putPktU64(NRING, 0, PKT_FENCE, 0xABCD, 0x80000004u);
  expectFault("bad flags", FAULT_PKT_BAD_FLAGS, 0, pktHeader(PKT_FENCE, 3),
              PKT_FENCE, 0, NRING);
  // Zero the flags word and clearFault -> executes the same packet.
  put32(NRING + 12, 0);
  cfg[C].enable = false;
  pulseClearFault(C);
  cfg[C].enable = true;
  check(runUntilDone(C, 0x10), "repaired flags packet resumed");
  check(!fault(C) && fenceAck(C) == 0xABCD,
        "repaired flags FENCE executed after clearFault");

  // 6i: packet-mode ring pointer alignment (4-byte/dword) is enforced.
  freshNeg(0x100, 0x02);
  check(runUntilFault(C), "misaligned packet tail faulted");
  check(faultCode(C) == FAULT_BAD_CONFIG, "misaligned packet tail is BadConfig");
  check(head(C) == 0, "misaligned packet tail did not move head");

  // Reset recovers a faulted context and keeps its packet-mode configuration.
  cfg[C].enable = false;
  pulseReset(C);
  check(!fault(C) && head(C) == 0 && !evValid(C),
        "reset recovered packet faulted context");
  putPktNop(NRING, 0);
  cfg[C].tail = 0x08;
  cfg[C].enable = true;
  check(runUntilDone(C, 0x08), "post-reset packet ring drained");
  check(!fault(C), "post-reset packet context healthy");

  // ==================================== phase 7: conditional rendering skip
  // Packet ring on context 2. COND_BEGIN reads a 32-bit predicate from device
  // memory; a false predicate skips DRAW/DISPATCH until COND_END while FENCE,
  // QUERY_BEGIN/END and head retirement still execute. Inverted flag flips it.
  const uint32_t CRING = 0x5800;
  const uint32_t CPRED = 0x6000;
  const uint32_t CQR = 0x6100;
  const int K = 2;
  auto clearCond = [&]() {
    cfg[K].enable = false;
    pulseReset(K);
    clearBackend();
    clearCounters();
  };
  auto buildCondRing = [&](uint32_t pred, uint32_t beginFlags) -> uint32_t {
    uint32_t o = 0;
    o = putPktU64(CRING, o, PKT_COND_BEGIN, pred, beginFlags);
    o = putPktU64(CRING, o, PKT_DISPATCH, 0x2000);
    o = putPktU64(CRING, o, PKT_QUERY_BEGIN, CQR);
    o = putPktU64(CRING, o, PKT_DRAW, 0x2100);
    o = putPktU64(CRING, o, PKT_QUERY_END, CQR);
    o = putPktU64(CRING, o, PKT_FENCE, 0x99);
    o = putPktU64(CRING, o, PKT_COND_END, 0);
    o = putPktU64(CRING, o, PKT_FENCE, 0xAA);
    return o;
  };
  auto runCond = [&](uint32_t pred, uint32_t beginFlags,
                     uint32_t* outHead) -> bool {
    clearCond();
    put32(CPRED, pred);
    put64(CQR, 0xDEADBEEFull);
    const uint32_t len = buildCondRing(CPRED, beginFlags);
    cfg[K].base = CRING;
    cfg[K].size = 0x100;
    cfg[K].tail = len;
    cfg[K].packetMode = 1;
    cfg[K].enable = true;
    *outHead = len;
    return runUntilDone(K, len);
  };
  uint32_t ch = 0;
  // Predicate 0: both DISPATCH and DRAW are skipped with no launch/raster/ROP.
  check(runCond(0, 0, &ch), "cond skip ring drained");
  check(!fault(K), "cond skip ring did not fault");
  check(head(K) == ch, "cond skip head reached tail");
  check(fenceAck(K) == 0xAA, "cond skip fences advanced");
  check(launches.empty() && rasterStarts.empty() && ropStarts.empty(),
        "cond skip launched no work");
  check(get64(CQR) == 0, "cond skip QUERY_BEGIN/END still executed");
  check(!dut->io_ringStatus_2_condActive &&
            !dut->io_ringStatus_2_condSkip &&
            !dut->io_ringStatus_2_condPredicate,
        "cond skip cleared at COND_END");
  // Predicate nonzero: both commands run.
  check(runCond(1, 0, &ch), "cond run ring drained");
  check(!fault(K), "cond run ring did not fault");
  check(launches.size() == 8 && rasterStarts.size() == 1 &&
            ropStarts.size() == 1 && fenceAck(K) == 0xAA,
        "cond run executed DISPATCH and DRAW");
  // Inverted: predicate 1 skips, predicate 0 runs.
  check(runCond(1, 4, &ch), "cond inverted skip ring drained");
  check(launches.empty() && rasterStarts.empty() && ropStarts.empty(),
        "cond inverted skip launched no work");
  check(runCond(0, 4, &ch), "cond inverted run ring drained");
  check(launches.size() == 8 && rasterStarts.size() == 1 &&
            ropStarts.size() == 1,
        "cond inverted run executed DISPATCH and DRAW");
  // Nested begin faults BadCommand; head stays at the nested command.
  clearCond();
  put32(CPRED, 1);
  uint32_t n = 0;
  n = putPktU64(CRING, n, PKT_COND_BEGIN, CPRED, 0);
  n = putPktU64(CRING, n, PKT_COND_BEGIN, CPRED, 0);
  n = putPktU64(CRING, n, PKT_COND_END, 0);
  cfg[K].base = CRING;
  cfg[K].size = 0x100;
  cfg[K].tail = n;
  cfg[K].packetMode = 1;
  cfg[K].enable = true;
  check(runUntilFault(K), "nested COND_BEGIN faulted");
  check(faultCode(K) == 0x40 && head(K) == 0x10,
        "nested COND_BEGIN is BadCommand at the nested head");
  // Misaligned predicate address faults CondAddr with precise evidence.
  clearCond();
  n = putPktU64(CRING, 0, PKT_COND_BEGIN, CPRED + 1, 0);
  cfg[K].base = CRING;
  cfg[K].size = 0x100;
  cfg[K].tail = n;
  cfg[K].packetMode = 1;
  cfg[K].enable = true;
  check(runUntilFault(K), "misaligned COND_BEGIN predicate faulted");
  check(faultCode(K) == FAULT_COND_ADDR && head(K) == 0,
        "misaligned COND_BEGIN is CondAddr 0x54 at head 0");
  check(evValid(K) && evOpcode(K) == PKT_COND_BEGIN &&
            evAddr(K) == CPRED + 1 && evAccess(K) == 1,
        "CondAddr fault latched predicate address/opcode/load evidence");
  cfg[K].enable = false;
  pulseReset(K);
  clearBackend();
  clearCounters();
  // CP-VM translation fault on the predicate read -> 0x53 with VA evidence.
  buildTree(ROOT_A, L1_A, L0_A);
  putPte(L0_A, 0, leafPte(PA_RING, PTE_RWAD));
  putPktU64(PA_RING, 0, PKT_COND_BEGIN, 0x40003000ull, 0);
  putPktU64(PA_RING, 0x10, PKT_FENCE, 1);
  configureCtx(0);
  cfg[0].base = VA_RING;
  cfg[0].size = 0x100;
  cfg[0].tail = 0x20;
  cfg[0].ptEnable = 1;
  cfg[0].ptSatp = makeSatp(ROOT_A, 3);
  cfg[0].packetMode = 1;
  cfg[0].enable = true;
  check(runUntilFault(0), "unmapped COND_BEGIN predicate faulted");
  check(faultCode(0) == FAULT_VM_COND && head(0) == 0,
        "unmapped COND_BEGIN predicate is VmCond 0x53");
  check(evValid(0) && evOpcode(0) == PKT_COND_BEGIN &&
            evAddr(0) == 0x40003000ull && evAccess(0) == 1 &&
            evMmu(0) != 0,
        "VmCond fault latched VA/opcode/load/walker evidence");
  cfg[0].enable = false;
  pulseReset(0);
  // Translated predicate success: map VA_RING+0x3000 and place a nonzero
  // 32-bit predicate at +4; the ring's COND_BEGIN must translate the read and
  // execute the following DISPATCH.
  const uint32_t PA_PRED = 0x44000;
  putPte(L0_A, 1, leafPte(PA_DESC, PTE_RWAD));
  putPte(L0_A, 3, leafPte(PA_PRED, PTE_RWAD));
  put32(PA_PRED + 4, 7);
  poff = 0;
  poff = putPktU64(PA_RING, poff, PKT_COND_BEGIN, VA_RING + 0x3004ull, 0);
  poff = putPktU64(PA_RING, poff, PKT_DISPATCH, VA_DESC);
  poff = putPktU64(PA_RING, poff, PKT_COND_END, 0);
  poff = putPktU64(PA_RING, poff, PKT_FENCE, 0xBB);
  clearBackend();
  clearCounters();
  configureCtx(0);
  cfg[0].base = VA_RING;
  cfg[0].size = 0x100;
  cfg[0].tail = poff;
  cfg[0].ptEnable = 1;
  cfg[0].ptSatp = makeSatp(ROOT_A, 4);
  cfg[0].packetMode = 1;
  cfg[0].enable = true;
  check(runUntilDone(0, poff), "translated COND_BEGIN ring drained");
  check(!fault(0), "translated COND_BEGIN ring did not fault");
  check(fenceAck(0) == 0xBB, "translated COND_BEGIN fence advanced");
  check(launches.size() == 1 && launches[0].codeAddr == 0x4000,
        "translated COND_BEGIN predicate ran the following DISPATCH");
  check(containsAddr(PA_PRED) && !anyAddrInVA(VA_RING + 0x3000ull),
        "COND_BEGIN predicate read was CP-VM translated to its physical page");
  cfg[0].enable = false;
  pulseReset(0);

  std::printf("CP packet test: %d failure(s), %llu cycles, legacy=%llu cycles, "
              "%d packets, %d payload dwords, %d faults\n",
              failures, (unsigned long long)cycles,
              (unsigned long long)legacyCycles,
              int(dut->io_pktStats_packets), int(dut->io_pktStats_payloadDwords),
              int(dut->io_pktStats_faults));
  if (failures == 0) std::printf("PASS\n");
  delete dut;
  return failures == 0 ? 0 : 1;
}
