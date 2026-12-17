// Verilator unit testbench for the Aurora command processor.
//
// The bench provides:
//   * a 64 KiB flat memory model (64-byte line reads, strobed writes),
//   * a fake workgroup scheduler/CU that completes each KernelLaunch after a
//     few cycles,
//   * a fake rasterizer that reports 70 fragments,
//   * a fake ROP that completes each started job and reports every fragment
//     as passed,
// and submits a ring containing NOP, DISPATCH, FENCE, DRAW, FENCE, WRITE_REG
// and TIMESTAMP. It checks the exact launch sequence, rasterizer programming,
// fence acknowledgement history, IRQ status, scratch write and timestamp store.
//
// Build/run with tests/cp/run.sh (which elaborates hw/build/rtl-cp first).

#include "VCommandProcessor.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

// ----------------------------------------------------------------------------
// Configuration used by the test.
// ----------------------------------------------------------------------------
static constexpr uint64_t MEM_BYTES = 64ull * 1024;
static constexpr uint32_t RING_BASE = 0x1000;
static constexpr uint32_t RING_SIZE = 0x100;
static uint32_t ringTail = 0x70;
static constexpr uint64_t HOST_FENCE = 0x77;
static constexpr uint32_t RASTER_FRAGS = 70;
static constexpr int MEM_LATENCY = 2;
static constexpr int LAUNCH_LATENCY = 2;
static constexpr int RASTER_LATENCY = 6;
static constexpr int ROP_LATENCY = 5;

static VCommandProcessor *dut;
static uint64_t cycles = 0;
static int failures = 0;

static std::vector<uint8_t> mem(MEM_BYTES, 0);

// Fake launch backend.
struct LaunchRec {
  uint32_t codeAddr;
  uint32_t constAddr;
  uint32_t wgId;
  uint32_t gridDim;
  uint32_t blockDim;
  uint32_t entryPc;
};
static std::vector<LaunchRec> launches;
static bool launchBusy = false;
static int launchTimer = 0;
static bool wgValid = false;
static uint32_t wgId = 0;

// Fake raster backend.
struct RasterRec {
  uint32_t vertexBase;
  uint32_t triCount;
  uint32_t fragBase;
  uint32_t countAddr;
  uint32_t width;
  uint32_t height;
};
static std::vector<RasterRec> rasterStarts;
static bool rasterBusy = false;
static bool rasterDone = false;
static int rasterTimer = 0;

// Fake ROP backend.
struct RopRec {
  uint32_t fragBase;
  uint32_t colorBase;
  uint32_t depthBase;
  uint32_t fragCount;
  uint32_t width;
  uint32_t height;
  uint32_t depthEnable;
  uint32_t depthWrite;
  uint32_t depthFunc;
  uint32_t blendMode;
  uint32_t writeMask;
};
static std::vector<RopRec> ropStarts;
static bool ropBusy = false;
static bool ropDone = false;
static int ropTimer = 0;
static uint32_t ropPassed = 0;

// Memory model. `mem` is the CP's translated/physical data master; `mmuMem`
// is the CP-VM page-table walker master (legacy context 0 has ptEnable=0, so
// it stays idle in this bench, but its channel is served for completeness).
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

static std::vector<std::pair<uint64_t, uint64_t>> ackHistory;

// ----------------------------------------------------------------------------
// Helpers.
// ----------------------------------------------------------------------------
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

static void putCmd(uint32_t off, uint32_t opcode, uint16_t flags,
                   uint16_t size, uint64_t payload) {
  const uint64_t a = RING_BASE + off;
  put32(a + 0, opcode);
  put32(a + 4, uint32_t(flags) | (uint32_t(size) << 16));
  put64(a + 8, payload);
}

static void buildImage() {
  // Command ring.
  putCmd(0x00, 0, 0, 0, 0);                 // NOP
  putCmd(0x10, 1, 0, 64, 0x2000);           // DISPATCH -> descriptor @0x2000
  putCmd(0x20, 5, 0, 0, 0x11);              // FENCE 0x11
  putCmd(0x30, 2, 0, 128, 0x2100);          // DRAW -> descriptor @0x2100
  putCmd(0x40, 5, 0, 0, 0x88);              // FENCE 0x88
  putCmd(0x50, 8, 0, 0, (uint64_t(2) << 32) | 0xCAFE); // WRITE_REG scratch[2]
  putCmd(0x60, 7, 0, 0, 0xC100);            // TIMESTAMP -> 0xC100

  // DISPATCH descriptor: 3 workgroups x 32 threads, code 0x4000, const 0x5000.
  put64(0x2000 + 0x00, 0x4000);
  put32(0x2000 + 0x08, 0x100);              // code_size
  put32(0x2000 + 0x0c, 0x0);                // entry_pc
  put64(0x2000 + 0x10, 0x5000);             // const_addr
  put32(0x2000 + 0x18, 0x40);               // const_size
  put32(0x2000 + 0x1c, 0x0);                // smem_bytes
  put32(0x2000 + 0x20, 3);                  // grid x
  put32(0x2000 + 0x24, 1);                  // grid y
  put32(0x2000 + 0x28, 1);                  // grid z
  put32(0x2000 + 0x2c, 32);                 // block x
  put32(0x2000 + 0x30, 1);                  // block y
  put32(0x2000 + 0x34, 1);                  // block z
  put32(0x2000 + 0x38, 32);                 // num_gprs
  put32(0x2000 + 0x3c, 0);                  // flags

  // DRAW descriptor: VS grid 2x1x1, 32 threads; FS 32 threads.
  put64(0x2100 + 0x00, 0x6000);             // vs_code_addr
  put64(0x2100 + 0x08, 0x7000);             // vs_const_addr
  put32(0x2100 + 0x10, 2);                  // vs_grid x
  put32(0x2100 + 0x14, 1);                  // vs_grid y
  put32(0x2100 + 0x18, 1);                  // vs_grid z
  put32(0x2100 + 0x1c, 32);                 // vs_block x
  put32(0x2100 + 0x20, 1);                  // vs_block y
  put32(0x2100 + 0x24, 1);                  // vs_block z
  put32(0x2100 + 0x28, 64);                 // vertex_count
  put32(0x2100 + 0x2c, 2);                  // tri_count
  put64(0x2100 + 0x30, 0x8000);             // vertex_base
  put64(0x2100 + 0x38, 0x9000);             // frag_base
  put64(0x2100 + 0x40, 0xA000);             // fb_base
  put64(0x2100 + 0x48, 0xB000);             // depth_base
  put64(0x2100 + 0x50, 0xC000);             // count_addr
  put64(0x2100 + 0x58, 0xD000);             // fs_code_addr
  put64(0x2100 + 0x60, 0xE000);             // fs_const_addr
  put32(0x2100 + 0x68, 0x8);                // fs_entry_pc
  // flags: ROP config. bit0 depth_enable, bit1 depth_write, bits3:2 depth_func,
  // bits5:4 blend_mode, bits9:6 write_mask. Here: write mask 0xF only.
  put32(0x2100 + 0x6c, 0xF << 6);
  put32(0x2100 + 0x70, 64);                 // viewport width
  put32(0x2100 + 0x74, 48);                 // viewport height
  put64(0x2100 + 0x78, 0);                  // reserved
}

static void driveInputs() {
  // Context 0 carries the legacy single-ring test; contexts 1..3 are disabled
  // and quiescent so the test is also a regression for the context-0 ABI.
  dut->io_rings_0_enable = 1;
  dut->io_rings_0_base = RING_BASE;
  dut->io_rings_0_size = RING_SIZE;
  dut->io_rings_0_tail = ringTail;
  dut->io_rings_0_fenceSeq = HOST_FENCE;
  dut->io_rings_0_irqMask = 0xF;
  dut->io_rings_0_priority = 0;
  dut->io_rings_0_preempt = 0;
  dut->io_rings_0_reset = 0;
  dut->io_rings_0_clearFault = 0;
  dut->io_rings_0_irqClear = 0;
  dut->io_rings_0_watchdog = 0; // G7.6 hang watchdog disabled
  dut->io_rings_0_engine = 0;
  dut->io_rings_1_enable = 0;
  dut->io_rings_1_base = 0;
  dut->io_rings_1_size = 0;
  dut->io_rings_1_tail = 0;
  dut->io_rings_1_fenceSeq = 0;
  dut->io_rings_1_irqMask = 0;
  dut->io_rings_1_priority = 0;
  dut->io_rings_1_preempt = 0;
  dut->io_rings_1_reset = 0;
  dut->io_rings_1_clearFault = 0;
  dut->io_rings_1_irqClear = 0;
  dut->io_rings_1_watchdog = 0;
  dut->io_rings_1_engine = 0;
  dut->io_rings_2_enable = 0;
  dut->io_rings_2_base = 0;
  dut->io_rings_2_size = 0;
  dut->io_rings_2_tail = 0;
  dut->io_rings_2_fenceSeq = 0;
  dut->io_rings_2_irqMask = 0;
  dut->io_rings_2_priority = 0;
  dut->io_rings_2_preempt = 0;
  dut->io_rings_2_reset = 0;
  dut->io_rings_2_clearFault = 0;
  dut->io_rings_2_irqClear = 0;
  dut->io_rings_2_watchdog = 0;
  dut->io_rings_2_engine = 0;
  dut->io_rings_3_enable = 0;
  dut->io_rings_3_base = 0;
  dut->io_rings_3_size = 0;
  dut->io_rings_3_tail = 0;
  dut->io_rings_3_fenceSeq = 0;
  dut->io_rings_3_irqMask = 0;
  dut->io_rings_3_priority = 0;
  dut->io_rings_3_preempt = 0;
  dut->io_rings_3_reset = 0;
  dut->io_rings_3_clearFault = 0;
  dut->io_rings_3_irqClear = 0;
  dut->io_rings_3_watchdog = 0;
  dut->io_rings_3_engine = 0;

  dut->io_clockCount = cycles;

  dut->io_mem_req_ready = memBusy ? 0 : 1;
  dut->io_mem_resp_valid = memRespValid ? 1 : 0;
  for (int i = 0; i < 16; i++)
    dut->io_mem_resp_bits_data[i] = memRespWords[i];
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

  dut->io_raster_busy = rasterBusy ? 1 : 0;
  dut->io_raster_done = rasterDone ? 1 : 0;
  dut->io_raster_fragCount = RASTER_FRAGS;
  dut->io_raster_fault = 0;

  dut->io_rop_busy = ropBusy ? 1 : 0;
  dut->io_rop_done = ropDone ? 1 : 0;
  dut->io_rop_fault = 0;
  dut->io_rop_passed = ropPassed;
}

static void recordAck() {
  static uint64_t last = 0;
  if (dut->io_ringStatus_0_fenceAck != last) {
    ackHistory.push_back({cycles, dut->io_ringStatus_0_fenceAck});
    last = dut->io_ringStatus_0_fenceAck;
  }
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
  memRequests++;
  if (memBusy) {
    check(false, "memory request while a request is already outstanding");
    return;
  }

  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write;
  uint64_t strb = dut->io_mem_req_bits_strb;
  uint32_t wdata[16];
  for (int i = 0; i < 16; i++) wdata[i] = dut->io_mem_req_bits_data[i];
  if (write) memWrites++;
  serveMemory(addr, write, strb, wdata, memRespWords);

  memBusy = true;
  memTimer = MEM_LATENCY;
  memRespValid = false;
}

static void onMmuMemoryRequest() {
  if (mmuBusy) {
    check(false, "CP-VM walker request while one is outstanding");
    return;
  }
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

static void step() {
  dut->clock = 0;
  dut->eval();

  driveInputs();
  dut->eval();

  const bool memFire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool memRespFire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  const bool mmuFire = dut->io_mmuMem_req_valid && dut->io_mmuMem_req_ready;
  const bool mmuRespFire = dut->io_mmuMem_resp_valid && dut->io_mmuMem_resp_ready;
  const bool launchFire = dut->io_launch_valid && dut->io_launch_ready;
  const bool wgFire = dut->io_wgDone_valid && dut->io_wgDone_ready;
  const bool rasterStart = dut->io_raster_start && !rasterBusy;
  const bool ropStart = dut->io_rop_start && !ropBusy;

  if (memFire) onMemoryRequest();
  if (mmuFire) onMmuMemoryRequest();
  if (launchFire) onLaunch();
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

  // One response per request, a few cycles later.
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

  // Complete each launched workgroup after LAUNCH_LATENCY idle cycles.
  if (launchBusy && !wgValid) {
    if (launchTimer > 0) launchTimer--;
    if (launchTimer == 0) wgValid = true;
  }

  // Hold done for one cycle; the engine samples it on the next edge.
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

static const char *hex(uint64_t v) {
  static char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long)v);
  return buf;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCommandProcessor;

  buildImage();
  resetDut();

  const uint64_t MaxCycles = 200000;
  while (cycles < MaxCycles) {
    step();
    if (dut->io_ringStatus_0_fault) break;
    if (dut->io_ringStatus_0_head == ringTail && !dut->io_busy) break;
  }

  check(!dut->io_ringStatus_0_fault, "CP raised a fault");
  if (dut->io_ringStatus_0_fault)
    std::fprintf(stderr, "  faultCode=0x%02x head=0x%x\n",
                 dut->io_ringStatus_0_faultCode, dut->io_ringStatus_0_head);
  check(dut->io_ringStatus_0_head == ringTail,
        "ring head retired to tail (got " + std::string(hex(dut->io_ringStatus_0_head)) + ")");
  check(!dut->io_busy, "CP went idle after the ring drained");

  // Launch sequence: 3 dispatch WGs, 2 VS WGs, 3 FS WGs for 70 fragments.
  check(launches.size() == 8,
        "expected 8 KernelLaunch transactions, got " + std::to_string(launches.size()));
  if (launches.size() == 8) {
    for (int i = 0; i < 3; i++) {
      check(launches[i].codeAddr == 0x4000, "DISPATCH codeAddr");
      check(launches[i].constAddr == 0x5000, "DISPATCH constAddr");
      check(launches[i].wgId == uint32_t(i), "DISPATCH wgId sequence");
      check(launches[i].gridDim == 3, "DISPATCH gridDim");
      check(launches[i].blockDim == 32, "DISPATCH blockDim");
      check(launches[i].entryPc == 0, "DISPATCH entryPc");
    }
    for (int i = 3; i < 5; i++) {
      check(launches[i].codeAddr == 0x6000, "VS codeAddr");
      check(launches[i].constAddr == 0x7000, "VS constAddr");
      check(launches[i].wgId == uint32_t(i - 3), "VS wgId sequence");
      check(launches[i].gridDim == 2, "VS gridDim");
      check(launches[i].blockDim == 32, "VS blockDim");
      check(launches[i].entryPc == 0, "VS entryPc");
    }
    for (int i = 5; i < 8; i++) {
      check(launches[i].codeAddr == 0xD000, "FS codeAddr");
      check(launches[i].constAddr == 0xE000, "FS constAddr");
      check(launches[i].wgId == uint32_t(i - 5), "FS wgId sequence");
      check(launches[i].gridDim == 3, "FS gridDim = ceil(70/32)");
      check(launches[i].blockDim == 32, "FS blockDim");
      check(launches[i].entryPc == 0x8, "FS entryPc");
    }
  }

  check(rasterStarts.size() == 1,
        "expected exactly one raster start, got " + std::to_string(rasterStarts.size()));
  if (rasterStarts.size() == 1) {
    check(rasterStarts[0].vertexBase == 0x8000, "raster vertexBase");
    check(rasterStarts[0].triCount == 2, "raster triCount");
    check(rasterStarts[0].fragBase == 0x9000, "raster fragBase");
    check(rasterStarts[0].countAddr == 0xC000, "raster countAddr");
    check(rasterStarts[0].width == 64, "raster width");
    check(rasterStarts[0].height == 48, "raster height");
  }

  check(ropStarts.size() == 1,
        "expected exactly one ROP start, got " + std::to_string(ropStarts.size()));
  if (ropStarts.size() == 1) {
    check(ropStarts[0].fragBase == 0x9000, "ROP fragBase");
    check(ropStarts[0].colorBase == 0xA000, "ROP colorBase (fb_base)");
    check(ropStarts[0].depthBase == 0xB000, "ROP depthBase");
    check(ropStarts[0].fragCount == RASTER_FRAGS, "ROP fragCount = raster count");
    check(ropStarts[0].width == 64, "ROP width");
    check(ropStarts[0].height == 48, "ROP height");
    check(ropStarts[0].depthEnable == 0, "ROP depthEnable from flags bit0");
    check(ropStarts[0].depthWrite == 0, "ROP depthWrite from flags bit1");
    check(ropStarts[0].depthFunc == 0, "ROP depthFunc from flags bits3:2");
    check(ropStarts[0].blendMode == 0, "ROP blendMode from flags bits5:4");
    check(ropStarts[0].writeMask == 0xF, "ROP writeMask from flags bits9:6");
  }
  check(ropPassed == RASTER_FRAGS, "ROP passed count reported by the fake ROP");
  check(dut->io_ropPassed == RASTER_FRAGS, "CP exposes ropPassed");

  // Fence acknowledgements: FENCE 0x11, DRAW (host fence 0x77), FENCE 0x88.
  check(ackHistory.size() == 3,
        "expected 3 fence acknowledgements, got " + std::to_string(ackHistory.size()));
  if (ackHistory.size() == 3) {
    check(ackHistory[0].second == 0x11, "FENCE command ack");
    check(ackHistory[1].second == 0x77, "DRAW completion ack uses host fence");
    check(ackHistory[2].second == 0x88, "second FENCE command ack");
  }
  check(dut->io_ringStatus_0_fenceAck == 0x88, "final fence ack");
  check((dut->io_ringStatus_0_irqStatus & 0x4) != 0, "IRQ_STATUS.fence is set");
  check(dut->io_irq_0 == 1, "IRQ output asserted through mask");

  check(dut->io_scratch_0_2 == 0xCAFE, "WRITE_REG wrote scratch[2]");
  check(get64(0xC100) != 0, "TIMESTAMP wrote a non-zero 64-bit value");
  check(memWrites >= 1, "memory write path exercised");
  check(memRequests > 0, "memory read path exercised");

  // Negative test: a DRAW whose VS grid is zero must fault without advancing
  // the head, and must not hang. Append a deliberately bad descriptor.
  for (int i = 0; i < 128; i++) mem[(0x2200 + i) % MEM_BYTES] = mem[(0x2100 + i) % MEM_BYTES];
  put32(0x2200 + 0x10, 0); // invalid vs_grid.x
  putCmd(0x70, 2, 0, 128, 0x2200);
  ringTail = 0x80;
  const uint64_t faultStart = cycles;
  while (cycles - faultStart < 2000 && !dut->io_ringStatus_0_fault) step();
  check(dut->io_ringStatus_0_fault, "bad DRAW descriptor raised a fault");
  check(dut->io_ringStatus_0_faultCode == 0x41, "bad DRAW descriptor fault code is BadDescriptor");
  check(dut->io_ringStatus_0_head == 0x70, "faulted command did not advance the head");
  check(launches.size() == 8, "bad descriptor did not launch work");
  check(rasterStarts.size() == 1, "bad descriptor did not start the rasterizer");
  check(ropStarts.size() == 1, "bad descriptor did not start the ROP");

  std::printf("CP unit test: %d failure(s), %llu cycles, %d mem reqs, %d launches, "
              "%d raster starts, %d ROP starts\n",
              failures, (unsigned long long)cycles, memRequests,
              int(launches.size()), int(rasterStarts.size()), int(ropStarts.size()));
  if (failures == 0) std::printf("PASS\n");

  delete dut;
  return failures == 0 ? 0 : 1;
}
