// Verilator directed testbench for the A5b/A5c bounded COPY/FILL engine and
// CP integration (byte-granular transfers, memmove overlap, scatter-gather
// lists and CP-VM translation). It drives CommandProcessor directly with:
//   * an independent 512 KiB flat backing store with 64-byte line reads and
//     strobed writes (io_mem),
//   * a separate CP-VM page-table walker channel (io_mmuMem),
//   * all four ring contexts and the fake launch/raster/ROP inputs tied idle.
//
// Coverage:
//   * physical legacy-ring COPY and FILL (word + byte patterns), zero-length
//     no-op, line-crossing source/destination offsets, byte-exact destination
//     writes with surrounding sentinels, fence-after/IRQ-on-complete retirement
//     and copyStats counters/evidence;
//   * strict no-overlap mode fault (0x59) with unchanged memory and
//     clearFault recovery after repairing the descriptor at the saved head;
//   * byte-granular unaligned COPY/FILL, deterministic memmove direction for
//     both overlap directions and the 64 KiB bound;
//   * 16-entry scatter-gather COPY/FILL lists with all-or-nothing validation,
//     sequential execution, list head/tail/count/status/bytes evidence and
//     the list negative matrix (count/alignment/fields/nested/overlap/range);
//   * bad descriptor/mode/reserved/size/range faults (0x57/0x58) with
//     opcode/address/access/head evidence, unknown opcode (0x40), and
//     packet-mode COPY/FILL framing;
//   * CP-VM translated COPY/FILL over Sv39 (VA != PA, cross-page source and
//     destination) plus source (0x5a) / destination (0x5b) translation faults
//     with detailed walker code and last-fault evidence, including list entry
//     descriptor translation and stop-at-fault list execution.
//
// Build/run with tests/cp/run_copy.sh.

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

static constexpr uint64_t PTE_V = 0x001;
static constexpr uint64_t PTE_R = 0x002;
static constexpr uint64_t PTE_W = 0x004;
static constexpr uint64_t PTE_X = 0x008;
static constexpr uint64_t PTE_A = 0x040;
static constexpr uint64_t PTE_D = 0x080;
static constexpr uint64_t PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;

static constexpr uint32_t OP_NOP = 0;
static constexpr uint32_t OP_DISPATCH = 1;
static constexpr uint32_t OP_COPY = 3;
static constexpr uint32_t OP_FILL = 4;
static constexpr uint32_t OP_FENCE = 5;

static constexpr uint8_t FAULT_BAD_COMMAND = 0x40;
static constexpr uint8_t FAULT_COPY_BAD_DESC = 0x57;
static constexpr uint8_t FAULT_COPY_BAD_ARG = 0x58;
static constexpr uint8_t FAULT_COPY_OVERLAP = 0x59;
static constexpr uint8_t FAULT_COPY_VM_SRC = 0x5a;
static constexpr uint8_t FAULT_COPY_VM_DST = 0x5b;

static constexpr uint32_t MODE_BYTE_FILL = 0x1;
static constexpr uint32_t MODE_LIST = 0x2;
static constexpr uint32_t MODE_REJECT_OVERLAP = 0x4;
static constexpr uint32_t MAX_LIST_ENTRIES = 16;
static constexpr uint32_t MAX_COPY_BYTES = 64 * 1024;

static constexpr uint32_t SRC = 0x10000;
static constexpr uint32_t DST1 = 0x11000;
static constexpr uint32_t DST2 = 0x12000;
static constexpr uint32_t DST3 = 0x13000;
static constexpr uint32_t DST4 = 0x14000;
static constexpr uint32_t DST5 = 0x15000;
static constexpr uint32_t DST6 = 0x16000;

static constexpr uint64_t VA_BASE = 0x40000000ull;
static constexpr uint64_t PA_PAGE0 = 0x40000ull;
static constexpr uint64_t ROOT = 0x30000ull;
static constexpr uint64_t L1 = 0x31000ull;
static constexpr uint64_t L0 = 0x32000ull;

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
static int memReads = 0;
static int memWrites = 0;
static int mmuWalkLines = 0;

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

static uint8_t get8(uint64_t addr) { return mem[addr % MEM_BYTES]; }
static void put8(uint64_t addr, uint8_t v) { mem[addr % MEM_BYTES] = v; }

static void putBytes(uint64_t addr, const std::vector<uint8_t> &bytes) {
  for (size_t i = 0; i < bytes.size(); i++) put8(addr + i, bytes[i]);
}

static std::vector<uint8_t> getBytes(uint64_t addr, size_t count) {
  std::vector<uint8_t> out(count);
  for (size_t i = 0; i < count; i++) out[i] = get8(addr + i);
  return out;
}

static void putCmd(uint64_t base, uint32_t off, uint32_t opcode, uint16_t flags,
                   uint16_t size, uint64_t payload) {
  const uint64_t a = base + off;
  put32(a + 0, opcode);
  put32(a + 4, uint32_t(flags) | (uint32_t(size) << 16));
  put64(a + 8, payload);
}

static void putCopyDesc(uint64_t addr, uint64_t src, uint64_t dst,
                        uint32_t len, uint32_t pattern = 0, uint32_t mode = 0) {
  put64(addr + 0x00, src);
  put64(addr + 0x08, dst);
  put32(addr + 0x10, len);
  put32(addr + 0x14, pattern);
  put32(addr + 0x18, mode);
  for (int i = 0; i < 9; i++) put32(addr + 0x1c + 4 * i, 0);
}

static void putListDesc(uint64_t addr, uint64_t listAddr, uint32_t count) {
  put64(addr + 0x00, 0);
  put64(addr + 0x08, 0);
  put32(addr + 0x10, 0);
  put32(addr + 0x14, 0);
  put32(addr + 0x18, MODE_LIST);
  put32(addr + 0x1c, count);
  put64(addr + 0x20, listAddr);
  for (int i = 0; i < 6; i++) put32(addr + 0x28 + 4 * i, 0);
}

static void putListEntry(uint64_t listAddr, uint32_t idx, uint64_t src,
                         uint64_t dst, uint32_t len, uint32_t pattern = 0,
                         uint32_t mode = 0) {
  putCopyDesc(listAddr + 64ull * idx, src, dst, len, pattern, mode);
}

static uint32_t pktHeader(uint32_t opcode, uint32_t count) {
  return (3u << 30) | ((count & 0x3fffu) << 16) | (opcode & 0xffffu);
}

static uint32_t putCopyPacket(uint64_t base, uint32_t off, uint32_t opcode,
                              uint64_t descAddr, uint32_t flags) {
  put32(base + off, pktHeader(opcode, 3));
  put32(base + off + 4, uint32_t(descAddr));
  put32(base + off + 8, uint32_t(descAddr >> 32));
  put32(base + off + 12, flags);
  return off + 16;
}

static uint64_t makeSatp(uint64_t root, uint32_t asid) {
  return (uint64_t(8) << 60) | (uint64_t(asid & 0x1ffu) << 44) |
         ((root >> 12) & 0xffffffffffull);
}

static uint64_t leafPte(uint64_t pa, uint64_t flags) {
  return ((pa >> 12) << 10) | flags;
}

static void putPte(uint64_t table, uint32_t idx, uint64_t pte) {
  put64(table + 8ull * idx, pte);
}

static void zeroPage(uint64_t base) {
  for (int i = 0; i < 1024; i++) put32(base + 4 * i, 0);
}

static void buildVmTree() {
  zeroPage(ROOT);
  zeroPage(L1);
  zeroPage(L0);
  putPte(ROOT, 1, ((L1 >> 12) << 10) | PTE_V);
  putPte(L1, 0, ((L0 >> 12) << 10) | PTE_V);
  // L0 idx 0..6 -> PA_PAGE0 + idx*0x1000 (ring, desc, src0, src1, dst0,
  // dst1, dst2). idx 8/9 stay invalid for VM fault tests.
  for (uint32_t i = 0; i <= 6; i++) {
    putPte(L0, i, leafPte(PA_PAGE0 + uint64_t(i) * 0x1000ull, PTE_RWAD));
  }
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
  dut->io_launch_ready = 1;
  dut->io_wgDone_valid = 0;
  dut->io_wgDone_bits_wgId = 0;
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
        put8(addr + i, uint8_t((w >> (8 * (i % 4))) & 0xff));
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
  else memReads++;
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
  const bool mmuRespFire = dut->io_mmuMem_resp_valid &&
                           dut->io_mmuMem_resp_ready;
  if (memFire) onMemoryRequest();
  if (mmuFire) onMmuMemoryRequest();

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
  memBusy = mmuBusy = false;
  memRespValid = mmuRespValid = false;
  memTimer = mmuTimer = 0;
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

static uint32_t head() { return dut->io_ringStatus_0_head; }
static bool fault() { return dut->io_ringStatus_0_fault; }
static uint8_t faultCode() { return dut->io_ringStatus_0_faultCode; }
static uint64_t fenceAck() {
  return uint64_t(dut->io_ringStatus_0_fenceAck);
}
static uint32_t irqStatus() { return dut->io_ringStatus_0_irqStatus; }
static uint64_t evAddr() { return dut->io_faultEvidence_0_addr; }
static uint32_t evAccess() { return dut->io_faultEvidence_0_access; }
static uint32_t evOpcode() { return dut->io_faultEvidence_0_opcode; }
static uint32_t evMmuCode() { return dut->io_faultEvidence_0_mmuCode; }
static bool evValid() { return dut->io_faultEvidence_0_valid; }

static void configureCtx(int c, uint64_t base, uint32_t tail, bool packetMode,
                         bool ptEnable, uint64_t satp, uint32_t vmid,
                         uint64_t fenceSeq) {
  cfg[c].enable = false;
  cfg[c].reset = false;
  cfg[c].clearFault = false;
  cfg[c].irqClear = false;
  cfg[c].base = base;
  cfg[c].size = 0x100;
  cfg[c].tail = tail;
  cfg[c].fenceSeq = fenceSeq;
  cfg[c].irqMask = 0xF;
  cfg[c].priority = 0;
  cfg[c].preempt = false;
  cfg[c].watchdog = 0;
  cfg[c].ptEnable = ptEnable ? 1u : 0u;
  cfg[c].ptSatp = satp;
  cfg[c].ptVmid = vmid;
  cfg[c].packetMode = packetMode ? 1u : 0u;
  cfg[c].engine = 0;
}

static void startCtx(int c, uint64_t base, uint32_t tail, bool packetMode,
                     bool ptEnable = false, uint64_t satp = 0,
                     uint32_t vmid = 0, uint64_t fenceSeq = 0) {
  cfg[c].enable = false;
  cfg[c].reset = false;
  cfg[c].clearFault = false;
  step();
  configureCtx(c, base, tail, packetMode, ptEnable, satp, vmid, fenceSeq);
  pulseReset(c);
  cfg[c].enable = true;
}

static bool runUntilHead(uint32_t want, int limit = 30000) {
  for (int i = 0; i < limit; i++) {
    if (head() == want && !dut->io_busy) return true;
    if (fault()) return false;
    step();
  }
  return head() == want && !dut->io_busy;
}

static bool runUntilFault(int limit = 30000) {
  for (int i = 0; i < limit; i++) {
    if (fault()) return true;
    step();
  }
  return fault();
}

static void checkPattern(uint64_t addr, const std::vector<uint8_t> &expect,
                         const std::string &what) {
  const std::vector<uint8_t> got = getBytes(addr, expect.size());
  if (got != expect) {
    failures++;
    for (size_t i = 0; i < expect.size(); i++) {
      if (got[i] != expect[i]) {
        std::fprintf(stderr,
                     "FAIL: %s at +0x%zx got 0x%02x expected 0x%02x\n",
                     what.c_str(), i, got[i], expect[i]);
        break;
      }
    }
  }
}

static void checkBytes(uint64_t addr, const std::vector<uint8_t> &b,
                       const std::string &what) {
  const std::vector<uint8_t> got = getBytes(addr, b.size());
  if (got != b) {
    for (size_t i = 0; i < b.size(); i++) {
      if (got[i] != b[i]) {
        std::fprintf(stderr,
                     "FAIL: %s first diff at +0x%zx got 0x%02x expected 0x%02x\n",
                     what.c_str(), i, got[i], b[i]);
        break;
      }
    }
    failures++;
  }
}

static void fillRange(uint64_t addr, size_t count, uint8_t v) {
  for (size_t i = 0; i < count; i++) put8(addr + i, v);
}

static void expectFaultCase(const char *name, uint32_t ringBase,
                            uint32_t opcode, uint16_t hdrSize, uint64_t payload,
                            uint8_t wantCode, uint32_t wantOpcode,
                            uint64_t wantAddr, uint32_t wantAccess,
                            uint8_t wantMmu, bool checkMmu) {
  const uint32_t faultsBefore = dut->io_copyStats_faults;
  (void)faultsBefore;
  (void)opcode;
  (void)hdrSize;
  (void)payload;
  startCtx(0, ringBase, 0x10, false);
  const bool got = runUntilFault(5000);
  check(got, std::string(name) + ": fault raised");
  if (!got) return;
  check(faultCode() == wantCode,
        std::string(name) + ": fault code got " +
            std::to_string(faultCode()) + " expected " +
            std::to_string(wantCode));
  check(head() == 0, std::string(name) + ": head preserved at 0");
  check(evValid() && evOpcode() == wantOpcode,
        std::string(name) + ": evidence opcode");
  check(evAddr() == wantAddr,
        std::string(name) + ": evidence addr got 0x" +
            std::to_string(evAddr()).c_str());
  check(evAccess() == wantAccess,
        std::string(name) + ": evidence access");
  if (checkMmu)
    check(evMmuCode() == wantMmu, std::string(name) + ": detailed MMU code");
  cfg[0].enable = false;
  (void)hdrSize;
  (void)payload;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VCommandProcessor;

  // ------------------------------------------------------------ stage memory
  std::vector<uint8_t> src(0x200);
  for (size_t i = 0; i < src.size(); i++)
    src[i] = uint8_t((i * 37 + 11) & 0xff);
  putBytes(SRC, src);
  const std::vector<uint8_t> srcSnapshot = getBytes(SRC, src.size());
  for (uint32_t dst : {DST1, DST2, DST3, DST4, DST5, DST6})
    fillRange(dst - 0x40, 0x300, 0x55);

  // Physical legacy ring: COPY, word FILL, byte FILL, zero-length COPY,
  // offset/line-crossing COPY with fence-after. The word FILL sets
  // irq-on-complete and the final COPY uses flags.fence-after.
  putCopyDesc(0x18000, SRC, DST1, 0x100);
  putCopyDesc(0x18040, 0, DST2, 0x44, 0xDEADBEEF, 0);
  putCopyDesc(0x18080, 0, DST3, 0x84, 0x112233A5, 1);
  putCopyDesc(0x180c0, SRC, SRC, 0);
  putCopyDesc(0x18100, SRC + 0x3c, DST4 + 4, 0x104);
  putCmd(0x2000, 0x00, OP_COPY, 0, 64, 0x18000);
  putCmd(0x2000, 0x10, OP_FILL, 2, 64, 0x18040);
  putCmd(0x2000, 0x20, OP_FILL, 0, 64, 0x18080);
  putCmd(0x2000, 0x30, OP_COPY, 0, 64, 0x180c0);
  putCmd(0x2000, 0x40, OP_COPY, 1, 64, 0x18100);

  // Negative descriptors/rings (each has its own one-command ring).
  // Strict no-overlap COPY (mode bit2) for the 0x59 fault/recovery phase.
  putCopyDesc(0x18200, SRC, SRC + 0x10, 0x40, 0, MODE_REJECT_OVERLAP);
  putCmd(0x2100, 0x00, OP_COPY, 0, 64, 0x18200);  // strict overlap recovery

  auto negRing = [](uint32_t base, uint32_t opcode, uint16_t size,
                    uint64_t payload) {
    putCmd(base, 0x00, opcode, 0, size, payload);
  };
  putCopyDesc(0x18300, SRC, DST5, 0x40, 1, 0);  // COPY pattern nonzero
  negRing(0x2200, OP_COPY, 64, 0x18300);
  putCopyDesc(0x18340, 4, DST5, 0x40, 0xABCDEF01, 0);  // FILL src nonzero
  negRing(0x2300, OP_FILL, 64, 0x18340);
  putCopyDesc(0x18380, 0, DST5, 0x40, 0xABCDEF01, 4);  // FILL mode reserved
  negRing(0x2400, OP_FILL, 64, 0x18380);
  putCopyDesc(0x183c0, SRC, DST5, 0x40, 0, 1);  // COPY mode bit0 invalid
  negRing(0x2500, OP_COPY, 64, 0x183c0);
  putCopyDesc(0x18400, 0, DST5, 0x40, 0x55, MODE_BYTE_FILL | 4);
  negRing(0x2600, OP_FILL, 64, 0x18400);  // FILL mode bit2 invalid
  putCopyDesc(0x18440, SRC, DST5, 64 * 1024 + 1);  // COPY oversized length
  negRing(0x2700, OP_COPY, 64, 0x18440);
  putCopyDesc(0x18480, 0, DST5, 64 * 1024 + 4, 0x55, 0);  // oversized FILL
  negRing(0x2800, OP_FILL, 64, 0x18480);
  putCopyDesc(0x184c0, (1ull << 40) - 4, DST5, 0x10);  // source range overflow
  negRing(0x2900, OP_COPY, 64, 0x184c0);
  putCopyDesc(0x18500, SRC, (1ull << 40) - 4, 0x10);  // dest range overflow
  negRing(0x2a00, OP_COPY, 64, 0x18500);
  putCopyDesc(0x18540, SRC, SRC + 0x10, 0x40, 0, MODE_REJECT_OVERLAP);
  negRing(0x2b00, OP_COPY, 64, 0x18540);  // strict overlap policy fault
  putCopyDesc(0x18580, 1ull << 40, DST5, 0);  // zero length still range-checked
  negRing(0x2c00, OP_COPY, 64, 0x18580);
  negRing(0x2d00, OP_COPY, 32, 0x18580);  // bad legacy header size
  putCopyDesc(0x185c0, SRC, DST5, 0x40);
  put32(0x185c0 + 0x1c, 1);  // non-list reserved word7 nonzero
  negRing(0x3700, OP_COPY, 64, 0x185c0);  // reserved word7 nonzero
  putCopyDesc(0x18700, SRC, DST5, 0x40);
  negRing(0x3800, OP_COPY, 64, 0x18702);  // misaligned descriptor address
  negRing(0x2f00, 0xEE, 0, 0);  // unknown opcode

  // Packet-mode ring using COPY and FILL descriptors.
  putCopyDesc(0x18600, SRC + 0x20, DST6, 0x40);
  putCopyDesc(0x18640, 0, DST6 + 0x40, 0x44, 0xCAFEBABE, 0);
  uint32_t poff = 0;
  poff = putCopyPacket(0x3000, poff, OP_COPY, 0x18600, 0);
  poff = putCopyPacket(0x3000, poff, OP_FILL, 0x18640, 1);
  check(poff == 32, "packet ring built two 16-byte packets");

  // CP-VM translated ring/descriptors/data. VA 0x40000000 + idx*0x1000 maps
  // to PA 0x40000 + idx*0x1000 through buildVmTree().
  buildVmTree();
  const uint64_t vaRing = VA_BASE;
  const uint64_t vaDesc = VA_BASE + 0x1000;
  const uint64_t vaSrc = VA_BASE + 0x2000 + 0xfc0;  // crosses src page 2->3
  const uint64_t vaDst = VA_BASE + 0x4000 + 0xfc0;  // crosses dst page 4->5
  const uint64_t vaFill = VA_BASE + 0x5000 + 0xfc0; // crosses dst page 5->6
  const uint64_t paSrc = PA_PAGE0 + 0x2000 + 0xfc0;
  const uint64_t paDst = PA_PAGE0 + 0x4000 + 0xfc0;
  const uint64_t paFill = PA_PAGE0 + 0x5000 + 0xfc0;
  std::vector<uint8_t> vmSrc(0x100);
  for (size_t i = 0; i < vmSrc.size(); i++)
    vmSrc[i] = uint8_t((i * 19 + 0x21) & 0xff);
  putBytes(paSrc, vmSrc);
  fillRange(paDst - 0x40, 0x400, 0x5A);
  fillRange(paFill - 0x40, 0x400, 0x5A);
  putCopyDesc(PA_PAGE0 + 0x1000, vaSrc, vaDst, 0x100);
  putCopyDesc(PA_PAGE0 + 0x1040, 0, vaFill, 0x80, 0xDEADBEEF, 0);
  putCmd(PA_PAGE0, 0x00, OP_COPY, 0, 64, vaDesc);
  putCmd(PA_PAGE0, 0x10, OP_FILL, 1, 64, vaDesc + 0x40);

  // VM fault descriptors: descriptor page idx1 entries at +0x80/+0xc0.
  const uint64_t vaDescSrcFault = vaDesc + 0x80;
  const uint64_t vaDescDstFault = vaDesc + 0xc0;
  putCopyDesc(PA_PAGE0 + 0x1080, VA_BASE + 0x8000, VA_BASE + 0x4400, 0x40);
  putCopyDesc(PA_PAGE0 + 0x10c0, VA_BASE + 0x3000, VA_BASE + 0x9000, 0x40);

  resetDut();

  // ================================================ phase 1: physical legacy
  {
    const uint32_t cmds0 = dut->io_copyStats_cmds;
    startCtx(0, 0x2000, 0x50, false, false, 0, 0, 0x5b);
    check(runUntilHead(0x50), "physical legacy ring drained");
    check(!fault(), "physical legacy ring did not fault");
    check(head() == 0x50, "physical ring head == tail 0x50");
    check(fenceAck() == 0x5b, "fence-after on COPY retired 0x5b");
    check((irqStatus() & 0x5) == 0x5,
          "fence + done IRQ status bits set");
    check(dut->io_irq_0 == 1, "IRQ output asserted through mask");

    checkBytes(DST1, std::vector<uint8_t>(src.begin(), src.begin() + 0x100),
               "physical COPY 0x100 bytes word-exact");
    checkBytes(DST1 - 4, std::vector<uint8_t>(4, 0x55),
               "COPY pre-sentinel preserved");
    checkBytes(DST1 + 0x100, std::vector<uint8_t>(4, 0x55),
               "COPY post-sentinel preserved");

    std::vector<uint8_t> wordFill;
    for (int i = 0; i < 0x44 / 4; i++) {
      wordFill.push_back(0xEF); wordFill.push_back(0xBE);
      wordFill.push_back(0xAD); wordFill.push_back(0xDE);
    }
    checkBytes(DST2, wordFill, "physical word FILL 0x44 bytes");
    checkBytes(DST2 - 4, std::vector<uint8_t>(4, 0x55),
               "word FILL pre-sentinel preserved");
    checkBytes(DST2 + 0x44, std::vector<uint8_t>(4, 0x55),
               "word FILL post-sentinel preserved");

    checkBytes(DST3, std::vector<uint8_t>(0x84, 0xA5),
               "physical byte FILL 0x84 bytes");
    checkBytes(DST3 - 4, std::vector<uint8_t>(4, 0x55),
               "byte FILL pre-sentinel preserved");
    checkBytes(DST3 + 0x84, std::vector<uint8_t>(4, 0x55),
               "byte FILL post-sentinel preserved");
    checkBytes(SRC, srcSnapshot, "source region unchanged after COPY/FILL");

    checkBytes(DST4, std::vector<uint8_t>(4, 0x55),
               "line-crossing COPY left prefix untouched");
    checkBytes(DST4 + 4, std::vector<uint8_t>(src.begin() + 0x3c,
                                              src.begin() + 0x3c + 0x104),
               "line-crossing COPY 0x104 bytes at dst+4");
    checkBytes(DST4 + 4 + 0x104, std::vector<uint8_t>(4, 0x55),
               "line-crossing COPY post-sentinel preserved");

    check(dut->io_copyStats_cmds == cmds0 + 5,
          "copyStats cmds advanced by 5");
    check(dut->io_copyStats_bytesCopied == 0x100 + 0x104,
          "copyStats bytesCopied == 0x204");
    check(dut->io_copyStats_bytesFilled == 0x44 + 0x84,
          "copyStats bytesFilled == 0xC8");
    check(dut->io_copyStats_lineReads > 0 && dut->io_copyStats_lineWrites > 0,
          "copyStats line reads/writes nonzero");
    check(dut->io_copyStats_faults == 0, "copyStats faults == 0");
    check((dut->io_copyStats_lastOpCtx & 0xff) == OP_COPY &&
              ((dut->io_copyStats_lastOpCtx >> 8) & 0xf) == 0 &&
              ((dut->io_copyStats_lastOpCtx >> 12) & 1) == 0,
          "copyStats lastOpCtx is COPY ctx0");
    check(dut->io_copyStats_lastSize == 0x104, "copyStats lastSize");
    check(dut->io_copyStats_lastBytes == 0x104, "copyStats lastBytes");
    check(dut->io_copyStats_lastSrcLo == (SRC + 0x3c) &&
              dut->io_copyStats_lastSrcHi == 0 &&
              dut->io_copyStats_lastDstLo == (DST4 + 4) &&
              dut->io_copyStats_lastDstHi == 0,
          "copyStats last src/dst addresses");
    check(dut->io_copyStats_lastLinesRead > 0 &&
              dut->io_copyStats_lastLinesWritten > 0,
          "copyStats last line counters");
    check(dut->io_copyStats_lastCycles > 0, "copyStats lastCycles");
    check((dut->io_copyStats_status & 0x7) == 0x2,
          "copyStats status: idle + last done");
    check(((dut->io_copyStats_status >> 8) & 0xff) == OP_COPY &&
              ((dut->io_copyStats_status >> 4) & 0xf) == 0,
          "copyStats status last opcode/ctx");
    check(dut->io_copyStats_lastFault == 0, "copyStats lastFault zero");
  }

  // ============================ phase 2: strict overlap + clearFault recovery
  {
    const std::vector<uint8_t> before = getBytes(SRC, 0x60);
    const uint32_t cmds0 = dut->io_copyStats_cmds;
    const uint32_t faults0 = dut->io_copyStats_faults;
    startCtx(0, 0x2100, 0x10, false);
    check(runUntilFault(5000), "strict-overlap COPY raised a fault");
    check(faultCode() == FAULT_COPY_OVERLAP, "strict overlap fault code 0x59");
    check(head() == 0, "strict overlap fault preserved head");
    check(evValid() && evOpcode() == OP_COPY, "overlap evidence opcode COPY");
    check(evAddr() == SRC + 0x10 && evAccess() == 2,
          "overlap evidence dst address / store side");
    check(evMmuCode() == 0, "overlap evidence mmu code 0");
    checkBytes(SRC, before, "strict overlap rejection left memory unchanged");
    check(dut->io_copyStats_faults == faults0 + 1,
          "copyStats faults increased on strict overlap");
    check((dut->io_copyStats_lastFault & 0xff) == FAULT_COPY_OVERLAP &&
              ((dut->io_copyStats_lastFault >> 8) & 0xff) == OP_COPY &&
              ((dut->io_copyStats_lastFault >> 16) & 0xf) == 0 &&
              ((dut->io_copyStats_lastFault >> 20) & 3) == 2,
          "copyStats lastFault packed overlap evidence");
    check(dut->io_copyStats_lastFaultAddrLo == SRC + 0x10 &&
              dut->io_copyStats_lastFaultAddrHi == 0,
          "copyStats lastFaultAddr overlap dst");
    check((dut->io_copyStats_status & 0x7) == 0x4,
          "copyStats status: last fault, not done");
    check(dut->io_copyStats_cmds == cmds0,
          "validation fault did not increment started-command count");

    // Repair the descriptor at the same address, clear the fault and resume.
    putCopyDesc(0x18200, SRC, DST5, 0x40);
    pulseClearFault(0);
    check(!fault(), "clearFault cleared overlap fault");
    check(!evValid(), "clearFault cleared fault evidence");
    check(runUntilHead(0x10), "repaired COPY resumed and retired");
    check(head() == 0x10, "repaired COPY head == 0x10");
    checkBytes(DST5, std::vector<uint8_t>(src.begin(), src.begin() + 0x40),
               "repaired COPY produced word-exact output");
    check(dut->io_copyStats_faults == faults0 + 1,
          "repaired COPY did not add a fault");
    check(dut->io_copyStats_cmds == cmds0 + 1,
          "repaired COPY counted as first started command");
    check((dut->io_copyStats_status & 0x7) == 0x2,
          "copyStats status returned to done");
    cfg[0].enable = false;
  }

  // ======================================= phase 3: validation fault matrix
  auto expectBad = [&](const char *name, uint32_t ringBase, uint32_t op,
                       uint16_t size, uint64_t payload, uint32_t descAddr,
                       uint8_t code, uint32_t wantOp, uint64_t wantAddr,
                       uint32_t wantAccess, bool checkMmu = false,
                       uint8_t wantMmu = 0) {
    (void)descAddr;
    expectFaultCase(name, ringBase, op, size, payload, code, wantOp,
                    wantAddr, wantAccess, wantMmu, checkMmu);
  };
  const uint32_t faultsBeforeMatrix = dut->io_copyStats_faults;
  const uint32_t cmdsBeforeMatrix = dut->io_copyStats_cmds;
  expectBad("copy pattern nonzero", 0x2200, OP_COPY, 64, 0x18300, 0x18300,
            FAULT_COPY_BAD_DESC, OP_COPY, 0x18300, 1);
  expectBad("fill src nonzero", 0x2300, OP_FILL, 64, 0x18340, 0x18340,
            FAULT_COPY_BAD_DESC, OP_FILL, 0x18340, 1);
  expectBad("fill mode reserved", 0x2400, OP_FILL, 64, 0x18380, 0x18380,
            FAULT_COPY_BAD_DESC, OP_FILL, 0x18380, 1);
  expectBad("copy mode bit0 invalid", 0x2500, OP_COPY, 64, 0x183c0, 0x183c0,
            FAULT_COPY_BAD_DESC, OP_COPY, 0x183c0, 1);
  expectBad("fill mode bit2 invalid", 0x2600, OP_FILL, 64, 0x18400, 0x18400,
            FAULT_COPY_BAD_DESC, OP_FILL, 0x18400, 1);
  expectBad("copy length oversized", 0x2700, OP_COPY, 64, 0x18440, 0x18440,
            FAULT_COPY_BAD_ARG, OP_COPY, 0x18440, 1);
  expectBad("fill length oversized", 0x2800, OP_FILL, 64, 0x18480, 0x18480,
            FAULT_COPY_BAD_ARG, OP_FILL, 0x18480, 1);
  expectBad("copy source range overflow", 0x2900, OP_COPY, 64, 0x184c0,
            0x184c0, FAULT_COPY_BAD_ARG, OP_COPY, (1ull << 40) - 4, 1);
  expectBad("copy dest range overflow", 0x2a00, OP_COPY, 64, 0x18500,
            0x18500, FAULT_COPY_BAD_ARG, OP_COPY, (1ull << 40) - 4, 2);
  expectBad("copy strict overlap", 0x2b00, OP_COPY, 64, 0x18540, 0x18540,
            FAULT_COPY_OVERLAP, OP_COPY, SRC + 0x10, 2);
  expectBad("zero-length out-of-range source", 0x2c00, OP_COPY, 64, 0x18580,
            0x18580, FAULT_COPY_BAD_ARG, OP_COPY, 1ull << 40, 1);
  expectBad("bad legacy size", 0x2d00, OP_COPY, 32, 0x18580, 0x18580,
            FAULT_COPY_BAD_DESC, OP_COPY, 0x18580, 1);
  expectBad("non-list reserved word7", 0x3700, OP_COPY, 64, 0x185c0, 0x185c0,
            FAULT_COPY_BAD_DESC, OP_COPY, 0x185c0, 1);
  expectBad("misaligned descriptor", 0x3800, OP_COPY, 64, 0x18702, 0x18702,
            FAULT_COPY_BAD_DESC, OP_COPY, 0x18702, 1);
  // Unknown opcode must still fault loudly (0x40), distinct from COPY/FILL.
  expectBad("unknown opcode", 0x2f00, 0xEE, 0, 0, 0, FAULT_BAD_COMMAND,
            0xEE, 0, 0);
  check(dut->io_copyStats_faults == faultsBeforeMatrix + 14,
        "copyStats faults counted matrix (14)");
  check(dut->io_copyStats_cmds == cmdsBeforeMatrix,
        "matrix validation faults did not increment started-command count");

  // ====================================== phase 4: packet COPY/FILL framing
  {
    const uint32_t cmds0 = dut->io_copyStats_cmds;
    const uint32_t pkt0 = dut->io_pktStats_packets;
    const uint32_t payload0 = dut->io_pktStats_payloadDwords;
    startCtx(0, 0x3000, 0x20, true, false, 0, 0, 0x66);
    check(runUntilHead(0x20), "packet COPY/FILL ring drained");
    check(!fault(), "packet COPY/FILL ring did not fault");
    check(head() == 0x20, "packet ring head == 0x20");
    check(fenceAck() == 0x66, "packet FILL fence-after ack 0x66");
    check(dut->io_pktCap_opcodeBitmap == 0x3fffu,
          "packet capability bitmap includes COPY/FILL (0x3fff)");
    check(dut->io_pktStats_packets == pkt0 + 2,
          "packet counter advanced by 2");
    check(dut->io_pktStats_payloadDwords == payload0 + 6,
          "packet payload counter advanced by 6");
    checkBytes(DST6, std::vector<uint8_t>(src.begin() + 0x20,
                                          src.begin() + 0x60),
               "packet COPY output word-exact");
    std::vector<uint8_t> f;
    for (int i = 0; i < 0x44 / 4; i++) {
      f.push_back(0xBE); f.push_back(0xBA); f.push_back(0xFE); f.push_back(0xCA);
    }
    checkBytes(DST6 + 0x40, f, "packet FILL output word-exact");
    check(dut->io_copyStats_cmds == cmds0 + 2,
          "packet COPY/FILL counted in copyStats cmds");
    check((dut->io_copyStats_lastOpCtx & 0xff) == OP_FILL &&
              ((dut->io_copyStats_lastOpCtx >> 12) & 1) == 1,
          "copyStats lastOpCtx is FILL");
    check(dut->io_copyStats_lastPattern == 0xCAFEBABE,
          "copyStats last pattern");
    cfg[0].enable = false;
  }

  // ==================================== phase 5: CP-VM translated COPY/FILL
  {
    const uint32_t cmds0 = dut->io_copyStats_cmds;
    const uint32_t copied0 = dut->io_copyStats_bytesCopied;
    const uint32_t filled0 = dut->io_copyStats_bytesFilled;
    const uint32_t req0 = dut->io_vmStats_requests;
    const uint32_t faults0 = dut->io_vmStats_faults;
    startCtx(0, vaRing, 0x20, false, true, makeSatp(ROOT, 5), 0x33, 0x77);
    check(runUntilHead(0x20), "CP-VM translated COPY/FILL ring drained");
    check(!fault(), "CP-VM translated COPY/FILL did not fault");
    check(head() == 0x20, "CP-VM translated ring head == 0x20");
    check(fenceAck() == 0x77, "CP-VM translated fence-after ack 0x77");
    checkBytes(paDst, vmSrc, "CP-VM translated cross-page COPY exact");
    checkBytes(static_cast<uint64_t>(PA_PAGE0 + 0x4000 + 0xfb0),
               std::vector<uint8_t>(16, 0x5A),
               "CP-VM translated COPY pre-sentinel preserved");
    checkBytes(static_cast<uint64_t>(PA_PAGE0 + 0x5000 + 0xc0),
               std::vector<uint8_t>(16, 0x5A),
               "CP-VM translated COPY page-boundary post-sentinel");
    std::vector<uint8_t> vf;
    for (int i = 0; i < 0x80 / 4; i++) {
      vf.push_back(0xEF); vf.push_back(0xBE);
      vf.push_back(0xAD); vf.push_back(0xDE);
    }
    checkBytes(paFill, vf, "CP-VM translated cross-page FILL exact");
    checkBytes(static_cast<uint64_t>(PA_PAGE0 + 0x6000 + 0x40),
               std::vector<uint8_t>(16, 0x5A),
               "CP-VM translated FILL page-boundary post-sentinel");
    check(dut->io_copyStats_cmds == cmds0 + 2,
          "translated commands counted");
    check(dut->io_copyStats_bytesCopied == copied0 + 0x100,
          "translated copy bytes counted");
    check(dut->io_copyStats_bytesFilled == filled0 + 0x80,
          "translated fill bytes counted");
    check(dut->io_vmStats_requests > req0,
          "translated COPY/FILL issued CP-VM requests");
    check(dut->io_vmStats_walks > 0 && dut->io_vmStats_walkLines > 0,
          "translated COPY/FILL walked page tables on shared memory path");
    check(dut->io_vmStats_faults == faults0,
          "translated positive COPY/FILL added no VM faults");
    cfg[0].enable = false;
  }

  // VM source/destination translation faults: unmapped L0 entries 8 and 9.
  {
    const uint32_t vmFaults0 = dut->io_vmStats_faults;
    const uint32_t faults0 = dut->io_copyStats_faults;
    // Source fault ring: COPY descriptor at VA desc+0x80.
    putCmd(PA_PAGE0, 0x00, OP_COPY, 0, 64, vaDescSrcFault);
    startCtx(0, vaRing, 0x10, false, true, makeSatp(ROOT, 5), 0x33, 0);
    check(runUntilFault(20000), "translated source fault raised");
    check(faultCode() == FAULT_COPY_VM_SRC,
          "translated source fault code 0x5a");
    check(head() == 0, "translated source fault preserved head");
    check(evValid() && evOpcode() == OP_COPY,
          "translated source evidence opcode");
    check(evAddr() == VA_BASE + 0x8000 && evAccess() == 1,
          "translated source evidence VA/access");
    check(evMmuCode() == 2, "translated source detailed MMU code 2");
    check(dut->io_vmStats_faults == vmFaults0 + 1,
          "CP_VM_FAULTS advanced on source fault");
    check(dut->io_vmStats_lastFaultValid &&
              dut->io_vmStats_lastFaultCode == 2 &&
              dut->io_vmStats_lastFaultAddr == VA_BASE + 0x8000,
          "CP_VM last fault code/address evidence (source)");
    check(dut->io_copyStats_faults == faults0 + 1,
          "copyStats fault counted (source VM)");
    check((dut->io_copyStats_lastFault & 0xff) == FAULT_COPY_VM_SRC &&
              ((dut->io_copyStats_lastFault >> 20) & 3) == 1,
          "copyStats lastFault packed source VM fault");
    check(dut->io_copyStats_lastFaultAddrLo == VA_BASE + 0x8000 &&
              dut->io_copyStats_lastFaultAddrHi == 0,
          "copyStats VM source fault address");
    cfg[0].enable = false;

    // Destination fault ring: COPY descriptor at VA desc+0xc0.
    putCmd(PA_PAGE0, 0x00, OP_COPY, 0, 64, vaDescDstFault);
    startCtx(0, vaRing, 0x10, false, true, makeSatp(ROOT, 5), 0x33, 0);
    check(runUntilFault(20000), "translated destination fault raised");
    check(faultCode() == FAULT_COPY_VM_DST,
          "translated destination fault code 0x5b");
    check(head() == 0, "translated destination fault preserved head");
    check(evValid() && evOpcode() == OP_COPY,
          "translated destination evidence opcode");
    check(evAddr() == VA_BASE + 0x9000 && evAccess() == 2,
          "translated destination evidence VA/access");
    check(evMmuCode() == 2, "translated destination detailed MMU code 2");
    check(dut->io_vmStats_faults == vmFaults0 + 2,
          "CP_VM_FAULTS advanced on destination fault");
    check(dut->io_vmStats_lastFaultValid &&
              dut->io_vmStats_lastFaultCode == 2 &&
              dut->io_vmStats_lastFaultAddr == VA_BASE + 0x9000,
          "CP_VM last fault code/address evidence (destination)");
    check(dut->io_copyStats_faults == faults0 + 2,
          "copyStats fault counted (destination VM)");
    check((dut->io_copyStats_lastFault & 0xff) == FAULT_COPY_VM_DST &&
              ((dut->io_copyStats_lastFault >> 20) & 3) == 2,
          "copyStats lastFault packed destination VM fault");
    check(dut->io_copyStats_lastFaultAddrLo == VA_BASE + 0x9000 &&
              dut->io_copyStats_lastFaultAddrHi == 0,
          "copyStats VM destination fault address");
    cfg[0].enable = false;
  }


  // ====================== phase 6: byte-granular, unaligned and memmove COPY
  {
    const uint64_t BYTE_SRC = 0x48000;
    const uint64_t BYTE_DST = 0x49000;
    const uint64_t FILL_W = 0x4A000;
    const uint64_t FILL_B = 0x4B000;
    const uint64_t MOVE_UP = 0x4C000;
    const uint64_t MOVE_DN = 0x4D000;
    const uint64_t MOVE_MAX = 0x50000;
    std::vector<uint8_t> byteSrc(0x200);
    for (size_t i = 0; i < byteSrc.size(); i++)
      byteSrc[i] = uint8_t((i * 43 + 5) & 0xff);
    putBytes(BYTE_SRC, byteSrc);
    fillRange(BYTE_DST - 8, 0x200, 0x55);
    fillRange(FILL_W - 8, 0x100, 0x66);
    fillRange(FILL_B - 8, 0x100, 0x77);
    std::vector<uint8_t> up(0x500), dn(0x500);
    for (size_t i = 0; i < up.size(); i++) {
      up[i] = uint8_t((i * 29 + 3) & 0xff);
      dn[i] = uint8_t((i * 31 + 7) & 0xff);
    }
    putBytes(MOVE_UP, up);
    putBytes(MOVE_DN, dn);
    std::vector<uint8_t> maxBuf(MAX_COPY_BYTES + 0x300);
    for (size_t i = 0; i < maxBuf.size(); i++)
      maxBuf[i] = uint8_t((i * 17 + 13) & 0xff);
    putBytes(MOVE_MAX, maxBuf);

    putCopyDesc(0x19000, BYTE_SRC + 3, BYTE_DST + 5, 0x85);
    putCopyDesc(0x19040, 0, FILL_W + 3, 0x45, 0xDEADBEEF, 0);
    putCopyDesc(0x19080, 0, FILL_B + 2, 0x35, 0x000000A5, MODE_BYTE_FILL);
    putCopyDesc(0x190c0, MOVE_UP + 0x100, MOVE_UP + 0x123, 0x123);
    putCopyDesc(0x19100, MOVE_DN + 0x200, MOVE_DN + 0x140, 0x155);
    putCopyDesc(0x19140, MOVE_DN + 0x300, MOVE_DN + 0x300, 0x33);
    putCopyDesc(0x19180, MOVE_MAX, MOVE_MAX + 0x123, MAX_COPY_BYTES);
    uint32_t off6 = 0;
    off6 = (putCmd(0x3200, off6, OP_COPY, 0, 64, 0x19000), off6 + 16);
    off6 = (putCmd(0x3200, off6, OP_FILL, 0, 64, 0x19040), off6 + 16);
    off6 = (putCmd(0x3200, off6, OP_FILL, 0, 64, 0x19080), off6 + 16);
    off6 = (putCmd(0x3200, off6, OP_COPY, 0, 64, 0x190c0), off6 + 16);
    off6 = (putCmd(0x3200, off6, OP_COPY, 0, 64, 0x19100), off6 + 16);
    off6 = (putCmd(0x3200, off6, OP_COPY, 0, 64, 0x19140), off6 + 16);
    off6 = (putCmd(0x3200, off6, OP_COPY, 1, 64, 0x19180), off6 + 16);
    check(off6 == 0x70, "phase6 ring built 7 commands");
    const uint32_t cmds6 = dut->io_copyStats_cmds;
    startCtx(0, 0x3200, 0x70, false, false, 0, 0, 0xE1);
    check(runUntilHead(0x70, 200000), "byte/memmove ring drained");
    check(!fault(), "byte/memmove ring did not fault");
    check(head() == 0x70 && fenceAck() == 0xE1, "byte/memmove head/fence");
    check(dut->io_copyStats_cmds == cmds6 + 7,
          "byte/memmove commands counted");

    std::vector<uint8_t> expByteDst(0x200, 0x55);
    for (size_t i = 0; i < 0x85; i++)
      expByteDst[8 + 5 + i] = byteSrc[3 + i];
    checkBytes(BYTE_DST - 8, expByteDst, "byte-granular unaligned COPY");
    checkBytes(BYTE_SRC, byteSrc, "byte-granular COPY source unchanged");

    std::vector<uint8_t> expFW(0x100, 0x66);
    const uint8_t wp[4] = {0xEF, 0xBE, 0xAD, 0xDE};
    for (int i = 0; i < 0x45; i++)
      expFW[8 + 3 + i] = wp[i & 3];
    checkBytes(FILL_W - 8, expFW, "word FILL unaligned odd length phase");
    std::vector<uint8_t> expFB(0x100, 0x77);
    for (int i = 0; i < 0x35; i++) expFB[8 + 2 + i] = 0xA5;
    checkBytes(FILL_B - 8, expFB, "byte FILL unaligned odd length");

    std::vector<uint8_t> refUp = up;
    std::memmove(refUp.data() + 0x123, refUp.data() + 0x100, 0x123);
    checkBytes(MOVE_UP, refUp, "memmove COPY dst > src backwards");
    std::vector<uint8_t> refDn = dn;
    std::memmove(refDn.data() + 0x140, refDn.data() + 0x200, 0x155);
    checkBytes(MOVE_DN, refDn, "memmove COPY dst < src forwards");
    // Self copy at the same address is a no-op.
    checkBytes(MOVE_DN + 0x300, std::vector<uint8_t>(refDn.begin() + 0x300,
               refDn.begin() + 0x333), "self COPY unchanged");

    std::vector<uint8_t> refMax = maxBuf;
    std::memmove(refMax.data() + 0x123, refMax.data(), MAX_COPY_BYTES);
    checkBytes(MOVE_MAX, refMax, "64 KiB overlapping memmove COPY");
    check(dut->io_copyStats_bytesCopied >= 0x10000,
          "64 KiB COPY bytes accounted");
    check(dut->io_copyStats_lastSize == MAX_COPY_BYTES &&
              dut->io_copyStats_lastBytes == MAX_COPY_BYTES,
          "COPY last size/bytes at 64 KiB bound");
    cfg[0].enable = false;
  }

  // ================================== phase 7: scatter-gather COPY/FILL lists
  {
    const uint8_t wp[4] = {0xEF, 0xBE, 0xAD, 0xDE};
    const uint64_t LS = 0x1A000, LF = 0x1A400, L16 = 0x1A800, LP = 0x1AC00;
    const uint64_t SRC_L = 0x62000;
    std::vector<uint8_t> lsrc(0x500);
    for (size_t i = 0; i < lsrc.size(); i++)
      lsrc[i] = uint8_t((i * 23 + 0x21) & 0xff);
    putBytes(SRC_L, lsrc);
    std::vector<uint8_t> moved(0x400);
    for (size_t i = 0; i < moved.size(); i++)
      moved[i] = uint8_t((i * 11 + 0x5A) & 0xff);
    putBytes(0x66000, moved);
    fillRange(0x64000, 0x200, 0x33);
    fillRange(0x65000, 0x200, 0x44);
    fillRange(0x67000, 0x300, 0x55);
    fillRange(0x68000, 0x200, 0x66);
    fillRange(0x69000, 0x200, 0x77);
    fillRange(0x6A000, 0x200, 0x88);
    fillRange(0x6B000, 0x100, 0x99);

    // COPY list: 4 entries with byte-granular/unaligned ranges, one memmove
    // entry, all destination ranges pairwise disjoint.
    putListEntry(LS, 0, SRC_L + 1, 0x64000 + 3, 0x55);
    putListEntry(LS, 1, SRC_L + 0x100, 0x65000, 0x40);
    putListEntry(LS, 2, 0x66000 + 0x80, 0x66000 + 0x91, 0x93);
    putListEntry(LS, 3, SRC_L + 0x200, 0x67000 + 0x102, 0x47);
    putListDesc(0x19200, LS, 4);
    // FILL list: per-entry pattern/byte-mode with unaligned odd lengths.
    putListEntry(LF, 0, 0, 0x68000 + 1, 0x35, 0xDEADBEEF, 0);
    putListEntry(LF, 1, 0, 0x69000 + 2, 0x45, 0x000000A5, MODE_BYTE_FILL);
    putListEntry(LF, 2, 0, 0x6A000 + 3, 0x55, 0x11223344, 0);
    putListEntry(LF, 3, 0, 0x6B000, 4, 0xCAFEBABE, 0);
    putListDesc(0x19240, LF, 4);
    // 16-entry maximum list: 16 x 17 bytes = 272 bytes.
    for (uint32_t i = 0; i < MAX_LIST_ENTRIES; i++) {
      putListEntry(L16, i, SRC_L + i * 0x30 + (i & 3),
                   0x6D000 + i * 0x100 + ((i * 3) & 3), 17);
    }
    putListDesc(0x19280, L16, MAX_LIST_ENTRIES);
    uint32_t off7 = 0;
    off7 = (putCmd(0x3400, off7, OP_COPY, 0, 64, 0x19200), off7 + 16);
    off7 = (putCmd(0x3400, off7, OP_FILL, 0, 64, 0x19240), off7 + 16);
    off7 = (putCmd(0x3400, off7, OP_COPY, 1, 64, 0x19280), off7 + 16);
    check(off7 == 0x30, "phase7 list ring built 3 commands");
    const uint32_t cmds7 = dut->io_copyStats_cmds;
    const uint32_t lcmds7 = dut->io_copyStats_listCmds;
    const uint32_t lent7 = dut->io_copyStats_listEntries;
    startCtx(0, 0x3400, 0x30, false, false, 0, 0, 0xE2);
    check(runUntilHead(0x30, 100000), "list COPY/FILL ring drained");
    check(!fault(), "list COPY/FILL positive ring did not fault");
    check(head() == 0x30 && fenceAck() == 0xE2, "list head/fence");
    check(dut->io_copyStats_cmds == cmds7 + 3,
          "lists count as one started command each");
    check(dut->io_copyStats_listCmds == lcmds7 + 3 &&
              dut->io_copyStats_listEntries == lent7 + 24,
          "list command/entry counters");
    checkBytes(0x64003, std::vector<uint8_t>(lsrc.begin() + 1,
               lsrc.begin() + 1 + 0x55), "list entry 0 unaligned COPY");
    checkBytes(0x64000, std::vector<uint8_t>(3, 0x33),
               "list entry 0 pre-sentinel");
    checkBytes(0x65000, std::vector<uint8_t>(lsrc.begin() + 0x100,
               lsrc.begin() + 0x140), "list entry 1 COPY");
    std::vector<uint8_t> refMoved = moved;
    std::memmove(refMoved.data() + 0x91, refMoved.data() + 0x80, 0x93);
    checkBytes(0x66000, refMoved, "list entry 2 memmove");
    checkBytes(0x67000, std::vector<uint8_t>(0x102, 0x55),
               "list entry 3 pre-sentinel");
    checkBytes(0x67102, std::vector<uint8_t>(lsrc.begin() + 0x200,
               lsrc.begin() + 0x247), "list entry 3 COPY");
    std::vector<uint8_t> expLF(0x200, 0x66);
    for (int i = 0; i < 0x35; i++) expLF[1 + i] = wp[i & 3];
    checkBytes(0x68000, expLF, "list entry word FILL");
    std::vector<uint8_t> expLF2(0x200, 0x77);
    for (int i = 0; i < 0x45; i++) expLF2[2 + i] = 0xA5;
    checkBytes(0x69000, expLF2, "list entry byte FILL");
    std::vector<uint8_t> expLF3(0x200, 0x88);
    const uint8_t wp2[4] = {0x44, 0x33, 0x22, 0x11};
    for (int i = 0; i < 0x55; i++) expLF3[3 + i] = wp2[i & 3];
    checkBytes(0x6A000, expLF3, "list entry word FILL phase 3");
    std::vector<uint8_t> expLF4(0x100, 0x99);
    const uint8_t wp3[4] = {0xBE, 0xBA, 0xFE, 0xCA};
    for (int i = 0; i < 4; i++) expLF4[i] = wp3[i];
    checkBytes(0x6B000, expLF4, "list entry 4-byte FILL");
    for (uint32_t i = 0; i < MAX_LIST_ENTRIES; i++) {
      checkBytes(0x6D000 + i * 0x100 + ((i * 3) & 3),
                 std::vector<uint8_t>(lsrc.begin() + i * 0x30 + (i & 3),
                                      lsrc.begin() + i * 0x30 + (i & 3) + 17),
                 "16-entry list entry output");
    }
    // Last list evidence: 16 entries, head/tail/count/status/bytes.
    check(dut->io_copyStats_listLastCount == 16 &&
              dut->io_copyStats_listLastHead == 16 &&
              dut->io_copyStats_listLastTail == 16 &&
              dut->io_copyStats_listLastBytes == 16 * 17,
          "list last count/head/tail/bytes");
    check((dut->io_copyStats_listLastStatus & 0xff) == 3 &&
              ((dut->io_copyStats_listLastStatus >> 8) & 0xff) == 15 &&
              ((dut->io_copyStats_listLastStatus >> 16) & 0xff) == 0,
          "list last status done/index");
    check((dut->io_copyStats_lastMode & MODE_LIST) != 0 &&
              dut->io_copyStats_lastSize == 16 * 17 &&
              dut->io_copyStats_lastBytes == 16 * 17,
          "list last mode/size/bytes evidence");
    cfg[0].enable = false;

    // Packet-mode list packets (same descriptor/list path, type-3 framing).
    const uint64_t LPC = 0x1AC00, LPF = 0x1AC80;
    fillRange(0x6F000, 0x700, 0x22);
    putListEntry(LPC, 0, SRC_L + 0x40, 0x6F003, 0x31);
    putListEntry(LPC, 1, SRC_L + 0x80, 0x6F203, 0x25);
    putListDesc(0x192C0, LPC, 2);
    putListEntry(LPF, 0, 0, 0x6F403, 0x35, 0xDEADBEEF, 0);
    putListEntry(LPF, 1, 0, 0x6F603, 0x45, 0x000000A5, MODE_BYTE_FILL);
    putListDesc(0x19300, LPF, 2);
    uint32_t poff7 = 0;
    poff7 = putCopyPacket(0x3500, poff7, OP_COPY, 0x192C0, 0);
    poff7 = putCopyPacket(0x3500, poff7, OP_FILL, 0x19300, 1);
    check(poff7 == 0x20, "packet list ring built 2 packets");
    startCtx(0, 0x3500, 0x20, true, false, 0, 0, 0xE3);
    check(runUntilHead(0x20, 100000), "packet list ring drained");
    check(!fault(), "packet list ring did not fault");
    check(fenceAck() == 0xE3, "packet list fence");
    checkBytes(0x6F003, std::vector<uint8_t>(lsrc.begin() + 0x40,
               lsrc.begin() + 0x71), "packet list COPY entry 0");
    checkBytes(0x6F203, std::vector<uint8_t>(lsrc.begin() + 0x80,
               lsrc.begin() + 0xA5), "packet list COPY entry 1");
    std::vector<uint8_t> expPF(0x700, 0x22);
    for (int i = 0; i < 0x31; i++) expPF[0x003 + i] = lsrc[0x40 + i];
    for (int i = 0; i < 0x25; i++) expPF[0x203 + i] = lsrc[0x80 + i];
    for (int i = 0; i < 0x35; i++) expPF[0x403 + i] = wp[i & 3];
    for (int i = 0; i < 0x45; i++) expPF[0x603 + i] = 0xA5;
    checkBytes(0x6F000, expPF, "packet list FILL entries + sentinels");
    check(dut->io_copyStats_listLastCount == 2 &&
              dut->io_copyStats_listLastHead == 2 &&
              dut->io_copyStats_listLastTail == 2 &&
              dut->io_copyStats_listLastBytes == 0x7A &&
              (dut->io_copyStats_listLastStatus & 0xff) == 3,
          "packet list evidence");
    cfg[0].enable = false;
  }

  // ============================== phase 8: scatter-gather list negative matrix
  {
    const uint64_t L = 0x1B000;
    const uint64_t D = 0x19380;
    const uint32_t R = 0x3600;
    auto putListCmd = [&](uint32_t base, uint32_t op, uint64_t desc) {
      putCmd(base, 0, op, 0, 64, desc);
    };
    auto checkListFaultMeta = [&](uint32_t wantCount, uint32_t wantTail,
                                  uint32_t wantHead, uint32_t wantState,
                                  uint32_t wantIndex, uint8_t wantCode) {
      check(dut->io_copyStats_listLastCount == wantCount &&
                dut->io_copyStats_listLastTail == wantTail &&
                dut->io_copyStats_listLastHead == wantHead &&
                (dut->io_copyStats_listLastStatus & 0xff) == wantState &&
                ((dut->io_copyStats_listLastStatus >> 8) & 0xff) == wantIndex &&
                ((dut->io_copyStats_listLastStatus >> 16) & 0xff) == wantCode,
            "list fault status/count/head/tail/index evidence");
    };
    const uint32_t faults0 = dut->io_copyStats_faults;
    const uint32_t cmds0 = dut->io_copyStats_cmds;

    putListDesc(D, L, 0);
    putListCmd(R, OP_COPY, D);
    expectBad("list count zero", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, D, 1);
    checkListFaultMeta(0, 0, 0, 4, 0, FAULT_COPY_BAD_DESC);

    putListDesc(D, L, MAX_LIST_ENTRIES + 1);
    expectBad("list count oversized", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, D, 1);
    checkListFaultMeta(MAX_LIST_ENTRIES + 1, 0, 0, 4, 0,
                       FAULT_COPY_BAD_DESC);

    putListDesc(D, L + 2, 1);
    expectBad("list address misaligned", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, D, 1);

    putListDesc(D, L, 1);
    put64(D, 0x100);
    expectBad("list nonzero src field", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, D, 1);

    putListDesc(D, L, 1);
    put32(D + 0x28, 1);
    expectBad("list reserved word10 nonzero", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, D, 1);

    putListDesc(D, (1ull << 40) - 32, 1);
    expectBad("list range overflow", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, D, 1);

    putListDesc(D, L, 1);
    putListEntry(L, 0, SRC, DST5, 0x40, 0, MODE_LIST);
    expectBad("list nested entry mode", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, L, 1);
    checkListFaultMeta(1, 0, 0, 4, 0, FAULT_COPY_BAD_DESC);

    putListEntry(L, 0, SRC, DST5, 0x40);
    put32(L + 0x1c, 1);
    expectBad("list entry reserved word7", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, L, 1);

    putListEntry(L, 0, SRC, DST5, 0x40, 0, 1);
    expectBad("list entry mode bit0 invalid", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_COPY, L, 1);

    putListEntry(L, 0, SRC, DST5, MAX_COPY_BYTES + 1);
    expectBad("list entry length oversized", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_ARG, OP_COPY, L, 1);

    putListEntry(L, 0, 1ull << 40, DST5, 0x10);
    expectBad("list entry source range", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_ARG, OP_COPY, 1ull << 40, 1);

    putListEntry(L, 0, SRC, (1ull << 40) - 4, 0x10);
    expectBad("list entry dest range", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_ARG, OP_COPY, (1ull << 40) - 4, 2);

    putListDesc(D, L, 2);
    putListEntry(L, 0, SRC, 0x70000, MAX_COPY_BYTES);
    putListEntry(L, 1, SRC + 0x100, 0x80000, 1);
    expectBad("list total length oversized", R, OP_COPY, 64, D, D,
              FAULT_COPY_BAD_ARG, OP_COPY, L + 64, 1);
    checkListFaultMeta(2, 1, 0, 4, 1, FAULT_COPY_BAD_ARG);

    putListEntry(L, 0, SRC, 0x70000, 0x40);
    putListEntry(L, 1, SRC + 0x100, 0x70020, 0x40);
    expectBad("list entry dest overlap", R, OP_COPY, 64, D, D,
              FAULT_COPY_OVERLAP, OP_COPY, 0x70020, 2);
    checkListFaultMeta(2, 1, 0, 4, 1, FAULT_COPY_OVERLAP);

    putListEntry(L, 0, 0x70000, 0x70010, 0x40, 0, MODE_REJECT_OVERLAP);
    expectBad("list entry strict overlap", R, OP_COPY, 64, D, D,
              FAULT_COPY_OVERLAP, OP_COPY, 0x70010, 2);

    putListDesc(D, L, 1);
    putListEntry(L, 0, 4, 0x70000, 0x10);
    putListCmd(R, OP_FILL, D);
    expectBad("list FILL entry src nonzero", R, OP_FILL, 64, D, D,
              FAULT_COPY_BAD_DESC, OP_FILL, L, 1);

    check(dut->io_copyStats_cmds == cmds0,
          "list validation faults did not count started commands");
    check(dut->io_copyStats_faults == faults0 + 16,
          "list validation faults counted");
  }

  // ====================== phase 9: CP-VM translated lists and per-entry faults
  {
    const uint64_t vaDescBase = VA_BASE + 0x1000;
    const uint64_t vaListDesc = vaDescBase + 0x100;
    const uint64_t vaList = vaDescBase + 0x200;
    const uint64_t vaLsrc0 = VA_BASE + 0x2000 + 0xFC0;
    const uint64_t vaLdst0 = VA_BASE + 0x4000 + 0xFC0;
    const uint64_t vaLsrc1 = VA_BASE + 0x3000 + 0x80;
    const uint64_t vaLdst1 = VA_BASE + 0x5000 + 0x800;
    const uint64_t paLsrc0 = PA_PAGE0 + 0x2000 + 0xFC0;
    const uint64_t paLdst0 = PA_PAGE0 + 0x4000 + 0xFC0;
    const uint64_t paLsrc1 = PA_PAGE0 + 0x3000 + 0x80;
    const uint64_t paLdst1 = PA_PAGE0 + 0x5000 + 0x800;
    std::vector<uint8_t> s0(0x100), s1(0x100);
    for (size_t i = 0; i < s0.size(); i++) {
      s0[i] = uint8_t((i * 41 + 0x11) & 0xff);
      s1[i] = uint8_t((i * 47 + 0x31) & 0xff);
    }
    putBytes(paLsrc0, s0);
    putBytes(paLsrc1, s1);
    fillRange(paLdst0 - 0x20, 0x200, 0x5A);
    fillRange(paLdst1 - 0x20, 0x200, 0x5B);
    putListEntry(PA_PAGE0 + 0x1200, 0, vaLsrc0, vaLdst0, 0x45);
    putListEntry(PA_PAGE0 + 0x1200, 1, vaLsrc1, vaLdst1, 0x55);
    putListDesc(PA_PAGE0 + 0x1100, vaList, 2);
    putCmd(PA_PAGE0, 0x00, OP_COPY, 1, 64, vaListDesc);
    const uint32_t vmReq0 = dut->io_vmStats_requests;
    const uint32_t vmWalks0 = dut->io_vmStats_walks;
    startCtx(0, vaRing, 0x10, false, true, makeSatp(ROOT, 5), 0x33, 0xE4);
    check(runUntilHead(0x10, 100000), "translated list ring drained");
    check(!fault(), "translated list did not fault");
    check(fenceAck() == 0xE4, "translated list fence");
    // Build expected directly from staged physical source bytes.
    std::vector<uint8_t> fullS0 = getBytes(paLsrc0, 0x45);
    std::vector<uint8_t> fullS1 = getBytes(paLsrc1, 0x55);
    std::vector<uint8_t> exp9D0(0x200, 0x5A);
    for (int i = 0; i < 0x45; i++) exp9D0[0x20 + i] = fullS0[i];
    checkBytes(paLdst0 - 0x20, exp9D0, "translated list entry 0 COPY");
    std::vector<uint8_t> exp9D1(0x200, 0x5B);
    for (int i = 0; i < 0x55; i++) exp9D1[0x20 + i] = fullS1[i];
    checkBytes(paLdst1 - 0x20, exp9D1, "translated list entry 1 COPY");
    check(dut->io_vmStats_requests > vmReq0 &&
              dut->io_vmStats_walks >= vmWalks0,
          "translated list issued per-entry CP-VM requests");
    check(dut->io_copyStats_listLastCount == 2 &&
              dut->io_copyStats_listLastHead == 2 &&
              dut->io_copyStats_listLastTail == 2 &&
              dut->io_copyStats_listLastBytes == 0x45 + 0x55 &&
              (dut->io_copyStats_listLastStatus & 0xff) == 3,
          "translated list evidence");
    cfg[0].enable = false;

    // Per-entry execution VM fault: entry 0 completes, entry 1 source is
    // unmapped -> stop-at-fault with list head=1, index=1, state=5, 0x5a.
    const uint64_t vaDesc2 = vaDescBase + 0x300;
    const uint64_t vaList2 = vaDescBase + 0x400;
    const uint64_t vaL2src0 = VA_BASE + 0x3000 + 0x80;
    const uint64_t vaL2dst0 = VA_BASE + 0x6000 + 0x200;
    const uint64_t vaL2src1 = VA_BASE + 0x8000;
    const uint64_t vaL2dst1 = VA_BASE + 0x6000 + 0x400;
    putListEntry(PA_PAGE0 + 0x1400, 0, vaL2src0, vaL2dst0, 0x21);
    putListEntry(PA_PAGE0 + 0x1400, 1, vaL2src1, vaL2dst1, 0x11);
    putListDesc(PA_PAGE0 + 0x1300, vaList2, 2);
    putCmd(PA_PAGE0, 0x00, OP_COPY, 0, 64, vaDesc2);
    fillRange(PA_PAGE0 + 0x6000 + 0x400, 0x100, 0x5C);
    const uint32_t faults0 = dut->io_copyStats_faults;
    startCtx(0, vaRing, 0x10, false, true, makeSatp(ROOT, 5), 0x33, 0);
    check(runUntilFault(100000), "translated list entry fault raised");
    check(faultCode() == FAULT_COPY_VM_SRC, "list entry VM source fault 0x5a");
    check(head() == 0, "list entry fault preserved ring head");
    check(evValid() && evOpcode() == OP_COPY, "list entry fault opcode");
    check(evAddr() == vaL2src1 && evAccess() == 1 &&
              evMmuCode() == 2, "list entry fault evidence VA/access/MMU");
    const std::vector<uint8_t> expL2src = getBytes(paLsrc1, 0x21);
    checkBytes(PA_PAGE0 + 0x6000 + 0x200, expL2src,
               "list entry 0 committed before entry 1 fault");
    checkBytes(PA_PAGE0 + 0x6000 + 0x400, std::vector<uint8_t>(0x100, 0x5C),
               "list entry 1 destination untouched after fault");
    check(dut->io_copyStats_listLastCount == 2 &&
              dut->io_copyStats_listLastHead == 1 &&
              dut->io_copyStats_listLastTail == 2 &&
              dut->io_copyStats_listLastBytes == 0x21 &&
              (dut->io_copyStats_listLastStatus & 0xff) == 5 &&
              ((dut->io_copyStats_listLastStatus >> 8) & 0xff) == 1 &&
              ((dut->io_copyStats_listLastStatus >> 16) & 0xff) ==
                  FAULT_COPY_VM_SRC,
          "list stop-at-fault evidence");
    check(dut->io_copyStats_faults == faults0 + 1,
          "list entry VM fault counted");
    cfg[0].enable = false;

    // List entry descriptor fetch CP-VM fault: list base is 32-byte aligned
    // but entry 0 crosses from mapped page 6 into unmapped page 7.
    const uint64_t vaDesc3 = vaDescBase + 0x500;
    putListDesc(PA_PAGE0 + 0x1500, VA_BASE + 0x6000 + 0xFE0, 1);
    putCmd(PA_PAGE0, 0x00, OP_COPY, 0, 64, vaDesc3);
    startCtx(0, vaRing, 0x10, false, true, makeSatp(ROOT, 5), 0x33, 0);
    check(runUntilFault(100000), "list descriptor VM fault raised");
    check(faultCode() == 0x4a, "list descriptor VM fault 0x4a");
    check(head() == 0, "list descriptor fault preserved head");
    check(evValid() && evOpcode() == OP_COPY, "list descriptor fault opcode");
    check(evAddr() == VA_BASE + 0x7000 && evAccess() == 1 &&
              evMmuCode() == 2, "list descriptor fault evidence");
    check(dut->io_copyStats_listLastCount == 1 &&
              dut->io_copyStats_listLastTail == 0 &&
              dut->io_copyStats_listLastHead == 0 &&
              (dut->io_copyStats_listLastStatus & 0xff) == 4 &&
              ((dut->io_copyStats_listLastStatus >> 8) & 0xff) == 0 &&
              ((dut->io_copyStats_listLastStatus >> 16) & 0xff) == 0x4a,
          "list descriptor fault evidence status");
    cfg[0].enable = false;
  }

  std::printf("CP copy test: %d failure(s), %llu cycles, %d mem reads, "
              "%d mem writes, %d mmu walk lines, cmds=%u copied=%u filled=%u "
              "faults=%u\n",
              failures, (unsigned long long)cycles, memReads, memWrites,
              mmuWalkLines, dut->io_copyStats_cmds,
              dut->io_copyStats_bytesCopied, dut->io_copyStats_bytesFilled,
              dut->io_copyStats_faults);
  if (failures == 0) std::printf("PASS\n");
  delete dut;
  return failures == 0 ? 0 : 1;
}
