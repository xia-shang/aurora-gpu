// Aurora SoC Verilator testbench.
//
// Loads a bare-metal firmware image into the shared SRAM through the debug
// port while reset is asserted, releases the CPU, runs the CPU and GPU
// together, prints UART output, stops on the simulation-exit register, then
// reads back the result buffers through the debug port and checks them.
#include "VAuroraSoC.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static constexpr uint32_t STATUS_WORD_ADDR = 0x00003000u;
// Firmware-published G7 multi-ring evidence block (sw/soc/main.c).
static constexpr uint32_t RING_EVIDENCE = 0x00003100u;
static constexpr uint32_t GPU_A = 0x00010000u;
static constexpr uint32_t GPU_B = 0x00010080u;
static constexpr uint32_t GPU_C = 0x00011000u;
static constexpr uint32_t GPU_KERNEL_CODE = 0x00040000u;
static constexpr uint32_t GPU_FAULT_CODE = 0x00041000u;
static constexpr uint32_t GPU_ELEMS = 32u;
static constexpr uint32_t FAULT_EVIDENCE = 0x00003500u;
static constexpr uint32_t CP_RUN1_C = 0x00018000u;
static constexpr uint32_t CP_RUN2_C = 0x00018100u;
static constexpr uint32_t CP_RUN3_C = 0x00018200u;
static constexpr uint32_t CP_RING_VA = 0x40000000u;
static constexpr uint32_t CP_DESC_VA = 0x40001000u;
static constexpr uint32_t DMA_SRC = 0x00030000u;
static constexpr uint32_t DMA_DST = 0x00031000u;
static constexpr uint32_t DMA_RING = 0x00032000u;
static constexpr uint32_t DMA_CQ = 0x00033000u;
static constexpr uint32_t DMA_RECOVER2 = 0x00034000u;
static constexpr uint32_t DMA_RING_POST = 0x00035000u;
static constexpr uint32_t DMA_CQ_POST = 0x00036000u;
// G4.4c two-warp MMU stage output and evidence block.
static constexpr uint32_t GPU_C2W = 0x00016000u;
static constexpr uint32_t GPU_ELEMS2W = 64u;
static constexpr uint32_t MMU_2W_EVIDENCE = 0x00003060u;
static constexpr uint32_t MMU_EVIDENCE = 0x00003080u;
static constexpr uint32_t TRI_COUNT = 0x00012000u;
static constexpr uint32_t TRI_FB = 0x00200000u;
// Sv39 tables built by the SOC_MMU firmware (sw/soc/main.c).
static constexpr uint32_t MMU_ROOT = 0x00050000u;
static constexpr uint32_t MMU_L1 = 0x00051000u;
static constexpr uint32_t MMU_L0 = 0x00052000u;
// G4.6 UMA/DRAM aperture: CPU-initialised, GPU-read/written buffers and the
// firmware evidence block. The debug port reaches both apertures.
static constexpr uint32_t UMA_A = 0x40000100u;
static constexpr uint32_t UMA_C = 0x40000400u;
static constexpr uint32_t UMA_EVIDENCE = 0x00003400u;
static constexpr uint32_t UMA_ELEMS = 32u;
// G7.2 per-context page-table stage: same VAs, private physical pages.
static constexpr uint32_t CP_PT_A0 = 0x00010000u;
static constexpr uint32_t CP_PT_B = 0x00010080u;
static constexpr uint32_t CP_PT_C0 = 0x00011000u;
static constexpr uint32_t CP_PT_A1 = 0x00017000u;
static constexpr uint32_t CP_PT_C1 = 0x00018000u;
// G8.3a SoC V2 matrix firmware fixtures (tests/soc/fixtures/).
static constexpr uint32_t PREEMPT_OUT_A = 0x00018000u;
static constexpr uint32_t PREEMPT_OUT_B = 0x00018800u;
static constexpr uint32_t PREEMPT_GRID_A = 8u;
static constexpr uint32_t PREEMPT_GRID_B = 6u;
static constexpr uint32_t PREEMPT_BLOCK = 32u;
static constexpr uint32_t PREEMPT_EVIDENCE = 0x00003500u;
static constexpr uint32_t SHARED_OUT = 0x00014000u;
static constexpr uint32_t SHARED_EVIDENCE = 0x00003500u;
static constexpr uint32_t SHARED_FENCE = 0x33u;
static constexpr uint32_t SHARED_SUM = 496u;
static constexpr uint32_t BOOT_MCU_EVIDENCE = 0x00003500u;
static constexpr uint32_t BOOT_MCU_INFO = 0x00003040u;
static constexpr uint32_t BOOT_MCU_PRELOAD = 0x00080000u;
static constexpr uint32_t BOOT_MCU_GPU_A = 0x00010000u;
static constexpr uint32_t BOOT_MCU_GPU_C = 0x00011000u;
static uint32_t tri_w = 128u;
static uint32_t tri_h = 128u;

static VAuroraSoC *dut;
static uint64_t cycles = 0;
static uint64_t max_cycles = 60000000ull;

static void step() {
  dut->clock = 1;
  dut->eval();
  dut->clock = 0;
  dut->eval();
  ++cycles;
}

static void die(const char *msg) {
  std::fprintf(stderr, "soc_tb: %s\n", msg);
  std::exit(1);
}

static void dbg_req(bool write, uint32_t addr, uint64_t wdata, uint8_t wstrb) {
  dut->io_dbg_req_valid = 1;
  dut->io_dbg_req_bits_write = write;
  dut->io_dbg_req_bits_addr = addr;
  dut->io_dbg_req_bits_wdata = wdata;
  dut->io_dbg_req_bits_wstrb = wstrb;
  dut->io_dbg_resp_ready = 0;
  dut->eval();
  int guard = 0;
  while (!dut->io_dbg_req_ready) {
    if (++guard > 10000) die("debug request never became ready");
    step();
    dut->eval();
  }
  step(); // accept request on this rising edge
  dut->io_dbg_req_valid = 0;
  dut->eval();
  guard = 0;
  while (!dut->io_dbg_resp_valid) {
    if (++guard > 10000) die("debug response never arrived");
    step();
    dut->eval();
  }
  dut->io_dbg_resp_ready = 1;
  step();
  dut->io_dbg_resp_ready = 0;
  dut->eval();
}

static void dbg_write(uint32_t addr, uint64_t data) {
  dbg_req(true, addr, data, 0xff);
}

// Capture-on-handshake variant.
static uint64_t dbg_read_value(uint32_t addr) {
  dut->io_dbg_req_valid = 1;
  dut->io_dbg_req_bits_write = 0;
  dut->io_dbg_req_bits_addr = addr;
  dut->io_dbg_req_bits_wdata = 0;
  dut->io_dbg_req_bits_wstrb = 0;
  dut->io_dbg_resp_ready = 0;
  dut->eval();
  int guard = 0;
  while (!dut->io_dbg_req_ready) {
    if (++guard > 10000) die("debug read request never became ready");
    step();
    dut->eval();
  }
  step();
  dut->io_dbg_req_valid = 0;
  dut->eval();
  guard = 0;
  while (!dut->io_dbg_resp_valid) {
    if (++guard > 10000) die("debug read response never arrived");
    step();
    dut->eval();
  }
  uint64_t value = dut->io_dbg_resp_bits_rdata;
  dut->io_dbg_resp_ready = 1;
  step();
  dut->io_dbg_resp_ready = 0;
  dut->eval();
  return value;
}

// Read one 32-bit word through the 64-bit debug port.
static uint32_t dbg_read_u32(uint32_t addr) {
  uint64_t pair = dbg_read_value(addr & ~7u);
  return (addr & 4u) ? uint32_t(pair >> 32) : uint32_t(pair & 0xffffffffu);
}

static bool load_file(const std::string &path, std::vector<uint8_t> &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);

  std::string firmware = "build/soc/soc_firmware.bin";
  bool firmware_set = false;
  bool triangle = false;
  bool triangle32 = false;
  bool ring = false;
  bool ring_multi = false;
  bool ring_preempt = false;
  bool shared_reduce = false;
  bool boot_mcu = false;
  bool fault_mem = false;
  bool fault_cp = false;
  bool fault_mcu = false;
  bool fault_dma = false;
  bool fault_iommu = false;
  bool board_soak = false;
  bool mmu = false;
  bool uma = false;
  std::string mcu_fw_path = "build/gpu-fw/gpu_fw.bin";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if ((a == "--firmware" || a == "-f") && i + 1 < argc) {
      firmware = argv[++i];
      firmware_set = true;
    } else if (a == "--max-cycles" && i + 1 < argc) {
      max_cycles = std::strtoull(argv[++i], nullptr, 0);
    } else if (a == "--triangle") {
      triangle = true;
      triangle32 = false;
    } else if (a == "--triangle32") {
      triangle = true;
      triangle32 = true;
    } else if (a == "--ring") {
      ring = true;
    } else if (a == "--ring-multi") {
      ring = true;
      ring_multi = true;
    } else if (a == "--ring-preempt") {
      ring = true;
      ring_preempt = true;
    } else if (a == "--shared-reduce") {
      shared_reduce = true;
    } else if (a == "--boot-mcu") {
      boot_mcu = true;
    } else if (a == "--fault-mem") {
      fault_mem = true;
    } else if (a == "--fault-cp") {
      fault_cp = true;
    } else if (a == "--fault-mcu") {
      fault_mcu = true;
    } else if (a == "--fault-dma") {
      fault_dma = true;
    } else if (a == "--fault-iommu") {
      fault_iommu = true;
    } else if (a == "--soak-board") {
      board_soak = true;
    } else if (a == "--mcu-fw" && i + 1 < argc) {
      mcu_fw_path = argv[++i];
    } else if (a == "--mmu") {
      mmu = true;
    } else if (a == "--uma") {
      uma = true;
    }
  }
  if (triangle32) {
    tri_w = 32u;
    tri_h = 32u;
  }
  if (!firmware_set) {
    if (triangle) {
      firmware = triangle32
          ? (ring ? "build/soc/soc_ring_triangle32.bin"
                  : "build/soc/soc_triangle32.bin")
          : "build/soc/soc_triangle.bin";
    } else if (ring_multi) {
      firmware = "build/soc/soc_ring_multi.bin";
    } else if (ring_preempt) {
      firmware = "build/soc/soc_ring_preempt.bin";
    } else if (shared_reduce) {
      firmware = "build/soc/soc_shared_reduce.bin";
    } else if (boot_mcu) {
      firmware = "build/soc/soc_boot_mcu.bin";
    } else if (fault_mem) {
      firmware = "build/soc/soc_fault_mem.bin";
    } else if (fault_cp) {
      firmware = "build/soc/soc_fault_cp.bin";
    } else if (fault_mcu) {
      firmware = "build/soc/soc_fault_mcu.bin";
    } else if (fault_dma) {
      firmware = "build/soc/soc_fault_dma.bin";
    } else if (fault_iommu) {
      firmware = "build/soc/soc_fault_iommu.bin";
    } else if (board_soak) {
      firmware = "build/soc/soc_board_soak.bin";
    } else if (ring) {
      firmware = "build/soc/soc_ring.bin";
    } else if (mmu) {
      firmware = "build/soc/soc_mmu.bin";
    } else if (uma) {
      firmware = "build/soc/soc_uma.bin";
    }
  }

  std::vector<uint8_t> image;
  if (!load_file(firmware, image)) {
    std::fprintf(stderr, "soc_tb: cannot open firmware %s\n", firmware.c_str());
    return 1;
  }
  if (image.size() > 0xF000) {
    std::fprintf(stderr, "soc_tb: firmware is %zu bytes, larger than the 60 KiB window\n",
                 image.size());
    return 1;
  }
  image.resize((image.size() + 7) & ~size_t(7), 0);

  dut = new VAuroraSoC;
  dut->clock = 0;
  dut->reset = 1;
  dut->io_run = 0;
  dut->io_dbg_req_valid = 0;
  dut->io_dbg_req_bits_write = 0;
  dut->io_dbg_req_bits_addr = 0;
  dut->io_dbg_req_bits_wdata = 0;
  dut->io_dbg_req_bits_wstrb = 0;
  dut->io_dbg_resp_ready = 0;
  dut->eval();

  // Pulse reset, then keep the CPU parked (run=0) while loading firmware
  // through the debug port. Debug transactions need the SoC out of reset so
  // the SRAM arbiter's response state can advance.
  for (int i = 0; i < 3; ++i) step();
  dut->reset = 0;
  dut->eval();

  // Load the firmware image through the debug port with the CPU parked.
  for (size_t off = 0; off < image.size(); off += 8) {
    uint64_t word = 0;
    for (size_t b = 0; b < 8 && off + b < image.size(); ++b) {
      word |= uint64_t(image[off + b]) << (8 * b);
    }
    dbg_write(uint32_t(off), word);
  }
  std::fprintf(stderr, "soc_tb: loaded %zu bytes of firmware at 0x0 (%llu cycles)\n",
               image.size(), (unsigned long long)cycles);

  uint32_t mcu_fw_words = 0;
  if (boot_mcu || fault_mcu || fault_iommu) {
    std::vector<uint8_t> mcu_image;
    if (!load_file(mcu_fw_path, mcu_image)) {
      std::fprintf(stderr, "soc_tb: cannot open GPU MCU firmware %s\n",
                   mcu_fw_path.c_str());
      return 1;
    }
    if (mcu_image.empty() || mcu_image.size() > 16384u) {
      std::fprintf(stderr, "soc_tb: GPU MCU firmware is %zu bytes, outside 1..16384\n",
                   mcu_image.size());
      return 1;
    }
    mcu_fw_words = uint32_t((mcu_image.size() + 3u) / 4u);
    dbg_write(BOOT_MCU_INFO,
              uint64_t(0x4d435531u) | (uint64_t(BOOT_MCU_PRELOAD) << 32));
    dbg_write(BOOT_MCU_INFO + 8u,
              uint64_t(mcu_fw_words) | (uint64_t(mcu_image.size()) << 32));
    for (size_t off = 0; off < mcu_image.size(); off += 8) {
      uint64_t word = 0;
      for (size_t b = 0; b < 8 && off + b < mcu_image.size(); ++b) {
        word |= uint64_t(mcu_image[off + b]) << (8 * b);
      }
      dbg_write(BOOT_MCU_PRELOAD + uint32_t(off), word);
    }
    std::fprintf(stderr,
                 "soc_tb: loaded %zu bytes of GPU MCU firmware at 0x%08x (%llu cycles)\n",
                 mcu_image.size(), BOOT_MCU_PRELOAD, (unsigned long long)cycles);
    if (fault_iommu) {
      // Preload the two remapped pages checked by the firmware G4.5 IOMMU
      // boot self-test (docs/11-gpu-mcu.md 4.5).
      dbg_write(0x00020000u, 0x10910000ull);
      dbg_write(0x00022000u, 0x10912000ull);
    }
  }

  dut->io_run = 1;
  dut->eval();

  uint32_t exit_code = 0;
  bool got_exit = false;
  std::string uart;
  auto wall_start = std::chrono::steady_clock::now();
  while (cycles < max_cycles) {
    dut->eval();
    if (dut->io_uart_valid) {
      char c = char(dut->io_uart_bits & 0xff);
      std::fputc(c, stdout);
      std::fflush(stdout);
      uart.push_back(c);
    }
    if (dut->io_exit_valid) {
      exit_code = dut->io_exit_bits;
      got_exit = true;
      break;
    }
    if (dut->io_halted) {
      std::fprintf(stderr, "soc_tb: CPU halted (code %u) at PC 0x%08x after %llu cycles\n",
                   dut->io_haltCode, dut->io_dbgPc, (unsigned long long)cycles);
      break;
    }
    if ((cycles % 50000) == 0 && cycles != 0) {
      double secs = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - wall_start).count();
      std::fprintf(stderr,
                   "soc_tb: %llu cycles (%.1f s, %.0f cyc/s) pc=0x%08x irq=%d "
                   "arb(b=%d p=%d o=%u s=%u) mb(st=%u awd=%d beat=%u) "
                   "mr(st=%u beat=%u) coh(p=%d ds=%d si=%d d=%d st=%u)\n",
                   (unsigned long long)cycles, secs,
                   secs > 0 ? double(cycles) / secs : 0.0,
                   dut->io_dbgPc, int(dut->io_gpuIrq),
                   int(dut->io_dbgArbBusy), int(dut->io_dbgArbPending),
                   unsigned(dut->io_dbgArbOwner), unsigned(dut->io_dbgArbSel),
                   unsigned(dut->io_dbgMemBridgeState), int(dut->io_dbgMemBridgeAwDone),
                   unsigned(dut->io_dbgMemBridgeBeat), unsigned(dut->io_dbgMemRamState),
                   unsigned(dut->io_dbgMemRamBeat),
                   int(dut->io_dbgCohPend), int(dut->io_dbgCohDoneSeen),
                   int(dut->io_dbgCohStoreIssued), int(dut->io_dbgCohDone),
                   unsigned(dut->io_dbgCohState));
    }
    step();
  }

  if (!got_exit) {
    std::fprintf(stderr,
                 "soc_tb: TIMEOUT after %llu cycles (pc=0x%08x halted=%d irq=%d "
                 "arb b=%d p=%d o=%u s=%u mb st=%u awd=%d beat=%u mr st=%u beat=%u)\n",
                 (unsigned long long)cycles, dut->io_dbgPc, int(dut->io_halted),
                 int(dut->io_gpuIrq), int(dut->io_dbgArbBusy),
                 int(dut->io_dbgArbPending), unsigned(dut->io_dbgArbOwner),
                 unsigned(dut->io_dbgArbSel), unsigned(dut->io_dbgMemBridgeState),
                 int(dut->io_dbgMemBridgeAwDone), unsigned(dut->io_dbgMemBridgeBeat),
                 unsigned(dut->io_dbgMemRamState), unsigned(dut->io_dbgMemRamBeat));
    std::fprintf(stderr, "soc_tb: dram busy=%d acc=%u wr=%u\n",
                 int(dut->io_dbgDramBusy),
                 unsigned(dut->io_dbgDramAccesses),
                 unsigned(dut->io_dbgDramWrites));
    std::fprintf(stderr,
                 "soc_tb: coh p=%d doneSeen=%d storeIssued=%d done=%d l2state=%u\n",
                 int(dut->io_dbgCohPend), int(dut->io_dbgCohDoneSeen),
                 int(dut->io_dbgCohStoreIssued), int(dut->io_dbgCohDone),
                 unsigned(dut->io_dbgCohState));
    return 1;
  }

  std::fprintf(stderr, "soc_tb: firmware exited with 0x%08x after %llu cycles\n",
               exit_code, (unsigned long long)cycles);

  // Park the CPU so debug reads are not competing with an infinite exit loop.
  // Do not assert reset: the SRAM arbiter would be held in reset and debug
  // reads could not complete.
  dut->io_run = 0;
  dut->eval();
  step();

  uint32_t status = uint32_t(dbg_read_value(STATUS_WORD_ADDR) & 0xffffffffu);
  std::fprintf(stderr, "soc_tb: status word = 0x%08x\n", status);

  if (ring_multi) {
    // The debug port reaches SRAM only, so the firmware publishes the
    // per-context heads/fences/faults it observed there. The testbench
    // re-checks them instead of assuming the vecadd output buffers, and
    // requires the firmware's own success marker.
    uint32_t ev[72] = {0};
    for (uint32_t i = 0; i < 72; i += 2) {
      uint64_t pair = dbg_read_value(RING_EVIDENCE + i * 4);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    // Independently read the per-context physical outputs back through the
    // debug port: C0 must be A0+B and C1 must still be the fault-stage
    // sentinel. This does not trust the firmware's own error counters.
    bool pt_phys_ok = true;
    for (uint32_t i = 0; i < 32; ++i) {
      uint32_t a0 = dbg_read_u32(CP_PT_A0 + 4 * i);
      uint32_t b = dbg_read_u32(CP_PT_B + 4 * i);
      uint32_t c0 = dbg_read_u32(CP_PT_C0 + 4 * i);
      uint32_t c1 = dbg_read_u32(CP_PT_C1 + 4 * i);
      if (c0 != a0 + b || c1 != 0xcafef00du) pt_phys_ok = false;
    }
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("CP RING MULTI OK") != std::string::npos &&
              ev[0] == 0x47370001u && ev[14] == 0xc0deu &&
              // fault-isolation snapshot: ctx0 drained, ctx1 stopped at 0x40
              ev[1] == 0x60u && ev[2] == 0x33u && ev[3] == 0u &&
              ev[4] == 0x40u && ev[5] == 0x22u && ev[6] == 0x40u &&
              (ev[7] & 0x2u) != 0u &&
              // final state: both contexts recovered independently
              ev[8] == 0x80u && ev[9] == 0x55u && ev[10] == 0u &&
              ev[11] == 0x20u && ev[12] == 0x44u && ev[13] == 0u &&
              // G4.3: coherent host writes happened, at least one rewrote a
              // cached ring line, and each context's doorbell was published.
              ev[15] != 0u && ev[16] != 0u && ev[18] != 0u &&
              ev[19] != 0u && ev[20] == 3u && ev[21] == 3u &&
              ev[23] == 0xfa11u &&
              // G7.6 hang watchdog: the never-satisfied ctx1 WAIT tripped
              // fault 0x48 at head 0/opcode 6 (WAIT) while ctx0 drained; then
              // clearFault and per-context reset recovered each hang.
              ev[24] == 0x48u && ev[25] == 0x0u && ev[26] == 6u &&
              (ev[27] & 0x10u) != 0u &&
              ev[28] == 0xa0u && ev[29] == 0x77u &&
              ev[30] == 0x30u && ev[31] == 0x66u &&
              (ev[36] & 0x10u) == 0u &&
              ev[32] == 0x48u && ev[33] == 0x10u && ev[34] == 6u &&
              ev[35] == 0x0u && (ev[37] & 0x10u) == 0u &&
              ev[38] == 0xa0u && ev[39] == 0x0u &&
              // G7.6b precise CU/CP fault evidence: context 0 dispatched a
              // kernel that traps at codeAddr+8. The CP latched code 6, PC
              // 0x40008, DISPATCH opcode, no memory operand and exactly the
              // valid bit in the INFO word; the CU window agrees; context 1
              // drained to head 0x20 / fence 0xaa with no evidence.
              ev[40] == 6u && ev[41] == (GPU_KERNEL_CODE + 8u) &&
              ev[42] == 0x1u && ev[43] == 1u && ev[44] == 0u &&
              ev[45] == 0u && ev[46] == 0x00060001u &&
              ev[47] == (GPU_KERNEL_CODE + 8u) &&
              ev[48] == 0x20u && ev[49] == 0xaau && ev[50] == 0u &&
              ev[51] == 0u &&
              // clearFault(ctx0) cleared its evidence; context 1 untouched.
              ev[52] == 0x20u && ev[53] == 0xaau &&
              // G7.2 per-context page tables: ctx0/ctx1 ran the same VA
              // through private roots and both completed with their own PA.
              ev[54] == 0x47320001u &&
              ev[55] == 0u && ev[56] == 0x20u && ev[57] == 0x120u &&
              ev[58] == 0u && ev[59] == 0x20u && ev[60] == 0x130u &&
              ev[61] == 0u && ev[62] == 0u &&
              ev[63] == 0x1100u && ev[64] == 0x1200u &&
              // Fault isolation: ctx1's invalid A leaf faults with ISA code 3
              // at head 0 while ctx0 drains to fence 0x140 with correct C0.
              ev[65] == 3u && ev[66] == 0u && ev[67] == 0u &&
              ev[68] == 0x20u && ev[69] == 0x140u && ev[70] == 0u &&
              ev[71] == 0xcafef00du && pt_phys_ok;
    std::printf("soc_tb: %s (mode=ring-multi exit=0x%08x status=0x%08x "
                "iso ctx0 h=0x%x f=0x%x fault=0x%x ctx1 h=0x%x f=0x%x "
                "fault=0x%x | final ctx0 h=0x%x f=0x%x fault=0x%x "
                "ctx1 h=0x%x f=0x%x fault=0x%x | coh w=%u hit=%u wb=%u "
                "inv=%u wait=%u pub0=%u pub1=%u | hang f=0x%x head=0x%x "
                "op=0x%x st=0x%x rec h=0x%x f=0x%x | reset f=0x%x head=0x%x "
                "op=0x%x h=0x%x cycles=%llu | ev code=0x%x pc=0x%x info=0x%x "
                "op=0x%x cu=0x%x cupc=0x%x ctx1 h=0x%x f=0x%x\n",
                ok ? "PASS" : "FAIL", exit_code, status,
                ev[1], ev[2], ev[3], ev[4], ev[5], ev[6],
                ev[8], ev[9], ev[10], ev[11], ev[12], ev[13],
                ev[15], ev[16], ev[17], ev[18], ev[19], ev[20], ev[21],
                ev[24], ev[25], ev[26], ev[27], ev[30], ev[31],
                ev[32], ev[33], ev[34], ev[35],
                (unsigned long long)cycles,
                ev[40], ev[41], ev[42], ev[43], ev[46], ev[47],
                ev[48], ev[49]);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (ring_preempt) {
    uint32_t ev[16] = {0};
    for (uint32_t i = 0; i < 16; i += 2) {
      uint64_t pair = dbg_read_value(PREEMPT_EVIDENCE + i * 4);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    unsigned a_errors = 0;
    for (uint32_t wg = 0; wg < PREEMPT_GRID_A; ++wg) {
      for (uint32_t lane = 0; lane < PREEMPT_BLOCK; ++lane) {
        uint32_t idx = wg * PREEMPT_BLOCK + lane;
        uint32_t got = dbg_read_u32(PREEMPT_OUT_A + idx * 4u);
        uint32_t expected = wg * 37u + idx;
        if (got != expected) {
          if (a_errors < 8) {
            std::fprintf(stderr, "soc_tb: preempt A[%u] = 0x%08x, expected 0x%08x\n",
                         idx, got, expected);
          }
          ++a_errors;
        }
      }
    }
    unsigned b_errors = 0;
    for (uint32_t wg = 0; wg < PREEMPT_GRID_B; ++wg) {
      for (uint32_t lane = 0; lane < PREEMPT_BLOCK; ++lane) {
        uint32_t idx = wg * PREEMPT_BLOCK + lane;
        uint32_t got = dbg_read_u32(PREEMPT_OUT_B + idx * 4u);
        uint32_t expected = wg * 53u + idx + 7u;
        if (got != expected) {
          if (b_errors < 8) {
            std::fprintf(stderr, "soc_tb: preempt B[%u] = 0x%08x, expected 0x%08x\n",
                         idx, got, expected);
          }
          ++b_errors;
        }
      }
    }
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("CP RING PREEMPT OK") != std::string::npos &&
              ev[0] == 0x47377001u && ev[1] >= 1u && ev[1] < PREEMPT_GRID_A &&
              (ev[2] & 0x1u) != 0u && (ev[2] & 0xcu) == 0u &&
              ev[3] > 0u && ev[3] <= 1000u &&
              ev[4] == 0u && ev[5] == ev[1] &&
              ev[6] == 0x20u && ev[7] == 0xB1u &&
              ev[8] == 0x20u && ev[9] == 0xA1u &&
              (ev[10] & 0x1u) == 0u && (ev[10] & 0x2u) != 0u &&
              ev[11] == 0u && ev[12] == 0u &&
              ev[13] == 0u && ev[14] == 0u && ev[15] == 0xc0deu &&
              a_errors == 0 && b_errors == 0;
    std::printf("soc_tb: %s (mode=ring-preempt exit=0x%08x status=0x%08x "
                "saved_wg=%u drain=%u pause_status=0x%x final_status=0x%x "
                "ctx1_h=0x%x ctx1_f=0x%x ctx0_h=0x%x ctx0_f=0x%x "
                "a_words=%u b_words=%u total_words=%u a_errors=%u b_errors=%u "
                "cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, ev[1], ev[3], ev[2],
                ev[10], ev[6], ev[7], ev[8], ev[9],
                PREEMPT_GRID_A * PREEMPT_BLOCK,
                PREEMPT_GRID_B * PREEMPT_BLOCK,
                (PREEMPT_GRID_A + PREEMPT_GRID_B) * PREEMPT_BLOCK,
                a_errors, b_errors, (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (boot_mcu) {
    uint32_t ev[26] = {0};
    for (uint32_t i = 0; i < 26; i += 2) {
      uint64_t pair = dbg_read_value(BOOT_MCU_EVIDENCE + i * 4);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    unsigned c_errors = 0;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      uint32_t got = dbg_read_u32(BOOT_MCU_GPU_C + i * 4);
      uint32_t expected = (i << 2) + 51u;
      if (got != expected) {
        if (c_errors < 8) {
          std::fprintf(stderr, "soc_tb: boot-mcu C[%u] = 0x%08x, expected 0x%08x\n",
                       i, got, expected);
        }
        ++c_errors;
      }
    }
    unsigned a_errors = 0;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      uint32_t got = dbg_read_u32(BOOT_MCU_GPU_A + i * 4);
      uint32_t expected = (i << 1) + i + 40u;
      if (got != expected) ++a_errors;
    }
    bool ok = got_exit && exit_code == 0x4D430000u &&
              ((status >> 16) == 0x4D43u) &&
              uart.find("BOOT-MCU: legacy pre OK") != std::string::npos &&
              uart.find("MCU BOOT OK") != std::string::npos &&
              uart.find("MCU OWNER OK") != std::string::npos &&
              uart.find("MCU HANDBACK OK") != std::string::npos &&
              uart.find("BOOT MCU OK") != std::string::npos &&
              ev[0] == 0x4d435531u && ev[1] == mcu_fw_words &&
              (ev[2] & 0x83u) == 0x03u && ev[3] != 0u &&
              ev[4] == 0x12345678u && ev[5] == 0u &&
              ev[6] != 0u && ev[7] == 0u &&
              (ev[8] & 0x87u) == 0x83u &&
              ev[9] == 0u && ev[10] == 0u &&
              ev[11] == 0x20u && ev[12] == 0u &&
              ev[13] == 0x21u && ev[14] == 0u &&
              (ev[15] & 0x1ffu) == 0x4u && (ev[15] >> 16) == 0x20u &&
              ev[16] == 0x20u && (ev[17] & 0x83u) == 0x03u &&
              ev[18] == 0u && ev[19] == 0u && ev[20] == 0u &&
              ev[21] == 14u && ev[22] == 138u && ev[23] == 0xc0deu &&
              ev[24] == 7u && ev[25] == 51u &&
              c_errors == 0 && a_errors == 0;
    std::printf("soc_tb: %s (mode=boot-mcu exit=0x%08x status=0x%08x "
                "fw_words=%u heartbeat=0x%x ping=0x%x owned=0x%x "
                "handback=0x%x fence=0x%x cp_head=0x%x cmds=%u "
                "ring_words=%u legacy_c_words=%u a_words=%u "
                "c_errors=%u a_errors=%u cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, ev[1], ev[3], ev[4],
                ev[8], ev[17], ev[13], ev[16], ev[24], GPU_ELEMS, GPU_ELEMS,
                GPU_ELEMS, c_errors, a_errors, (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }


  if (fault_mem) {
    const uint32_t evn = 40u;
    uint32_t ev[40] = {0};
    for (uint32_t i = 0; i < evn; i += 2) {
      uint64_t pair = dbg_read_value(FAULT_EVIDENCE + i * 4u);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    unsigned ev_errors = 0;
    auto chk_ev = [&](uint32_t idx, uint32_t want) {
      if (ev[idx] != want) {
        if (ev_errors < 12) {
          std::fprintf(stderr, "soc_tb: fault-mem ev[%u]=0x%08x want 0x%08x\n",
                       idx, ev[idx], want);
        }
        ++ev_errors;
      }
    };
    chk_ev(0, 0x47384201u); chk_ev(1, 0u); chk_ev(2, 0u);
    chk_ev(3, 0u); chk_ev(4, 1u); chk_ev(5, 0u); chk_ev(6, 0u);
    chk_ev(7, 1u); chk_ev(8, 1u); chk_ev(9, 1u); chk_ev(10, 0u);
    chk_ev(11, 1u); chk_ev(12, 0u); chk_ev(13, 1u); chk_ev(14, 1u);
    chk_ev(15, 16u); chk_ev(16, 0u); chk_ev(17, 0u); chk_ev(18, 0u);
    chk_ev(19, 0u); chk_ev(20, 1u); chk_ev(21, 0u); chk_ev(22, 1u);
    chk_ev(23, 1u); chk_ev(24, 1u); chk_ev(25, 0u); chk_ev(26, 4u);
    chk_ev(27, 1u); chk_ev(28, 3u); chk_ev(29, 0u); chk_ev(30, 1u);
    chk_ev(31, 0u); chk_ev(32, 1u); chk_ev(33, 0u); chk_ev(34, 1u);
    chk_ev(35, 0u); chk_ev(36, 18u); chk_ev(37, 142u); chk_ev(38, 0xc0deu);
    chk_ev(39, 0u);
    unsigned a_errors = 0, b_errors = 0, c_errors = 0;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      if (dbg_read_u32(GPU_A + i * 4u) != (i * 3u + 7u)) ++a_errors;
      if (dbg_read_u32(GPU_B + i * 4u) != (i + 11u)) ++b_errors;
      if (dbg_read_u32(GPU_C + i * 4u) != (i * 4u + 18u)) ++c_errors;
    }
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("FAULT MEM L2 OK\n") != std::string::npos &&
              ev_errors == 0 && a_errors == 0 && b_errors == 0 &&
              c_errors == 0;
    std::printf("soc_tb: %s (mode=fault-mem exit=0x%08x status=0x%08x "
                "cpu_unmapped=%u/%u base_errors=%u single_corr=%u "
                "single_unc=%u single_fault=%u single_scrub=%u/%u/%u "
                "single_errors=%u double_unc=%u double_corr=%u "
                "double_fault=%u double_l2=%u double_errors=%u "
                "double_scrub=%u/%u double_clear=%u double_recover=%u "
                "scrub_fault=%u scrub_comp=%u scrub_repair=%u "
                "scrub_bit=%u scrub_clear=%u scrub_errors=%u "
                "policy_status=%u policy_count=%u policy_last=%u "
                "policy_clear=%u policy_valid=%u policy_restore=%u "
                "coh_ok=%u coh_errors=%u flush_inv=%u legacy_errors=%u "
                "evidence=%u words=136 cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, ev[1], ev[2],
                ev[3], ev[4], ev[5], ev[6], ev[7], ev[8], ev[9], ev[10],
                ev[11], ev[12], ev[13], ev[14], ev[15], ev[16], ev[17],
                ev[18], ev[19], ev[20], ev[21], ev[22], ev[23], ev[24],
                ev[25], ev[26], ev[27], ev[28], ev[29], ev[30], ev[31],
                ev[32], ev[33], ev[34], ev[35], evn,
                (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (fault_cp) {
    const uint32_t evn = 64u;
    uint32_t ev[64] = {0};
    for (uint32_t i = 0; i < evn; i += 2) {
      uint64_t pair = dbg_read_value(FAULT_EVIDENCE + i * 4u);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    unsigned ev_errors = 0;
    auto chk_ev = [&](uint32_t idx, uint32_t want) {
      if (ev[idx] != want) {
        if (ev_errors < 16) {
          std::fprintf(stderr, "soc_tb: fault-cp ev[%u]=0x%08x want 0x%08x\n",
                       idx, ev[idx], want);
        }
        ++ev_errors;
      }
    };
    chk_ev(0, 0x47384202u); chk_ev(1, 4u);
    chk_ev(2, 0x42u); chk_ev(3, 0u); chk_ev(4, 1u); chk_ev(5, 0u);
    chk_ev(6, 0u); chk_ev(7, 0u); chk_ev(8, 0x20u); chk_ev(9, 0x90u);
    chk_ev(10, 0x40u); chk_ev(11, 0u); chk_ev(12, 0xeeu); chk_ev(13, 1u);
    chk_ev(14, 0u); chk_ev(15, 0u); chk_ev(16, 0x20u); chk_ev(17, 0x90u);
    chk_ev(18, 0x41u); chk_ev(19, 0u); chk_ev(20, 1u); chk_ev(21, 1u);
    chk_ev(22, 0u); chk_ev(23, 0u); chk_ev(24, 0x20u); chk_ev(25, 0x90u);
    chk_ev(26, 0u);
    chk_ev(27, 0x49u); chk_ev(28, 0u); chk_ev(29, 0u);
    chk_ev(30, 0x00048001u); chk_ev(31, CP_RING_VA); chk_ev(32, 0u);
    chk_ev(33, 0x102u); chk_ev(34, CP_RING_VA);
    chk_ev(35, 0x20u); chk_ev(36, 0x91u);
    chk_ev(37, 0x4au); chk_ev(38, 0u); chk_ev(39, 1u);
    chk_ev(40, 0x00048001u); chk_ev(41, CP_DESC_VA); chk_ev(42, 0u);
    chk_ev(43, 0x102u); chk_ev(44, CP_DESC_VA);
    chk_ev(45, 0x20u); chk_ev(46, 0x92u); chk_ev(47, 0u);
    chk_ev(48, 6u); chk_ev(49, 0u); chk_ev(50, GPU_FAULT_CODE + 8u);
    chk_ev(51, 1u); chk_ev(52, 1u); chk_ev(53, 0u); chk_ev(54, 0u);
    chk_ev(55, 0x00060001u); chk_ev(56, GPU_FAULT_CODE + 8u);
    chk_ev(57, 0u); chk_ev(58, 0x20u); chk_ev(59, 0x93u);
    chk_ev(60, 0u); chk_ev(61, 0x44u); chk_ev(62, 0xc0deu); chk_ev(63, 0u);
    unsigned run1_errors = 0, run2_errors = 0, run3_errors = 0;
    unsigned legacy_errors = 0, a_errors = 0, b_errors = 0;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      if (dbg_read_u32(CP_RUN1_C + i * 4u) != (i * 4u + 12u)) ++run1_errors;
      if (dbg_read_u32(CP_RUN2_C + i * 4u) != (i * 4u + 15u)) ++run2_errors;
      if (dbg_read_u32(CP_RUN3_C + i * 4u) != (i * 4u + 23u)) ++run3_errors;
      if (dbg_read_u32(GPU_C + i * 4u) != (i * 4u + 26u)) ++legacy_errors;
      if (dbg_read_u32(GPU_A + i * 4u) != (i * 3u + 9u)) ++a_errors;
      if (dbg_read_u32(GPU_B + i * 4u) != (i + 17u)) ++b_errors;
    }
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("FAULT CP OK\n") != std::string::npos &&
              ev_errors == 0 && run1_errors == 0 && run2_errors == 0 &&
              run3_errors == 0 && legacy_errors == 0 && a_errors == 0 &&
              b_errors == 0;
    std::printf("soc_tb: %s (mode=fault-cp exit=0x%08x status=0x%08x "
                "cp_count=%u cfg_code=0x%x cfg_head=0x%x cfg_info=0x%x "
                "cfg_op=0x%x cfg_addr_lo=0x%x cfg_recover_head=0x%x "
                "cfg_recover_fence=0x%x cmd_code=0x%x cmd_head=0x%x "
                "cmd_info=0x%x cmd_op=0x%x cmd_addr_lo=0x%x "
                "cmd_recover_head=0x%x cmd_recover_fence=0x%x "
                "desc_code=0x%x desc_head=0x%x desc_info=0x%x desc_op=0x%x "
                "desc_addr_lo=0x%x desc_recover_head=0x%x "
                "desc_recover_fence=0x%x desc_errors=%u "
                "vmr_code=0x%x vmr_head=0x%x vmr_info=0x%x vmr_op=0x%x "
                "vmr_addr_lo=0x%x vmr_mmu_code=0x%x vmr_mmu_addr=0x%x "
                "vmr_recover_head=0x%x vmr_recover_fence=0x%x "
                "vmd_code=0x%x vmd_head=0x%x vmd_info=0x%x vmd_op=0x%x "
                "vmd_addr_lo=0x%x vmd_mmu_code=0x%x vmd_mmu_addr=0x%x "
                "vmd_recover_head=0x%x vmd_recover_fence=0x%x "
                "vmd_errors=%u cu_code=0x%x cu_head=0x%x cu_pc=0x%x "
                "cu_op=0x%x cu_info=0x%x cu_addr_lo=0x%x cu_window=0x%x "
                "cu_window_pc=0x%x cu_reset_head=0x%x cu_reset_fence=0x%x "
                "cu_reset_errors=%u legacy_errors=%u legacy_fence=0x%x "
                "run1_errors=%u run2_errors=%u run3_errors=%u "
                "a_errors=%u b_errors=%u evidence=%u words=256 cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, ev[1], ev[2],
                ev[3], ev[4], ev[5], ev[6], ev[8], ev[9], ev[10], ev[11],
                ev[13], ev[12], ev[14], ev[16], ev[17], ev[18], ev[19],
                ev[21], ev[20], ev[22], ev[24], ev[25], ev[26], ev[27],
                ev[28], ev[30], ev[29], ev[31], ev[33], ev[34], ev[35],
                ev[36], ev[37], ev[38], ev[40], ev[39], ev[41], ev[43],
                ev[44], ev[45], ev[46], ev[47], ev[48], ev[49], ev[50],
                ev[51], ev[52], ev[53], ev[55], ev[56], ev[58], ev[59],
                ev[57], ev[60], ev[61], run1_errors, run2_errors,
                run3_errors, a_errors, b_errors, evn,
                (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (fault_iommu) {
    const uint32_t evn = 32u;
    uint32_t ev[32] = {0};
    for (uint32_t i = 0; i < evn; i += 2) {
      uint64_t pair = dbg_read_value(FAULT_EVIDENCE + i * 4u);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    unsigned ev_errors = 0;
    auto chk_ev = [&](uint32_t idx, uint32_t want) {
      if (ev[idx] != want) {
        if (ev_errors < 16) {
          std::fprintf(stderr, "soc_tb: fault-iommu ev[%u]=0x%08x want 0x%08x\n",
                       idx, ev[idx], want);
        }
        ++ev_errors;
      }
    };
    chk_ev(0, 0x47384205u); chk_ev(1, mcu_fw_words);
    chk_ev(2, 0x3u);
    if (ev[3] == 0u) ++ev_errors;
    chk_ev(4, 0xffu); chk_ev(5, 0x70983u); chk_ev(6, 1u); chk_ev(7, 0u);
    chk_ev(8, 0x3c00u); chk_ev(9, 8u); chk_ev(10, 0x13572468u);
    chk_ev(11, 0u); chk_ev(12, 0u); chk_ev(13, 0u);
    chk_ev(14, 0x70983u); chk_ev(15, 0x40000000u); chk_ev(16, 0u);
    chk_ev(17, 9u); chk_ev(18, 7u); chk_ev(19, 0u);
    chk_ev(20, 0x70983u); chk_ev(21, 0x40000000u);
    chk_ev(22, 0xffffffffu); chk_ev(23, 1u); chk_ev(24, 1u);
    chk_ev(25, 0x3u); chk_ev(26, 0xffu); chk_ev(27, 0x13579bdfu);
    chk_ev(28, 0u); chk_ev(29, 0u); chk_ev(30, 0u); chk_ev(31, 0xc0deu);
    unsigned a_errors = 0, b_errors = 0, c_errors = 0;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      if (dbg_read_u32(GPU_A + i * 4u) != (i * 3u + 2u)) ++a_errors;
      if (dbg_read_u32(GPU_B + i * 4u) != (i + 7u)) ++b_errors;
      if (dbg_read_u32(GPU_C + i * 4u) != (i * 4u + 9u)) ++c_errors;
    }
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("FAULT IOMMU OK\n") != std::string::npos &&
              ev_errors == 0 && a_errors == 0 && b_errors == 0 &&
              c_errors == 0;
    std::printf("soc_tb: %s (mode=fault-iommu exit=0x%08x status=0x%08x "
                "fw_words=%u boot_status=0x%x heartbeat=%u "
                "test_result=0x%x init_status=0x%x ctl=%u pasid=%u "
                "table_base=0x%x table_size=%u mapped_word=0x%x "
                "mapped_status=%u clear_reply=%u clear_status=%u "
                "post_status=0x%x fault_lo=0x%x fault_hi=0x%x "
                "fault_code=%u fault_pasid=%u fault_write=%u "
                "post_state=0x%x post_lo=0x%x badarg=0x%x/%u/%u "
                "warm_status=0x%x warm_test=0x%x warm_ping=0x%x/%u/%u "
                "legacy_errors=%u a_errors=%u b_errors=%u c_errors=%u "
                "evidence=%u words=128 cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, ev[1], ev[2],
                ev[3], ev[4], ev[5], ev[6], ev[7], ev[8], ev[9], ev[10],
                ev[11], ev[12], ev[13], ev[14], ev[15], ev[16], ev[17],
                ev[18], ev[19], ev[20], ev[21], ev[22], ev[23], ev[24],
                ev[25], ev[26], ev[27], ev[28], ev[29], ev[30], a_errors,
                b_errors, c_errors, evn, (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (board_soak) {
    const uint32_t evn = 16u;
    uint32_t ev[16] = {0};
    for (uint32_t i = 0; i < evn; i += 2) {
      uint64_t pair = dbg_read_value(FAULT_EVIDENCE + i * 4u);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    uint32_t expected_acc = 0x12345678u;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      uint32_t c = (i << 2) + 84u + 7u;
      expected_acc = expected_acc * 131u + c + i;
    }
    unsigned ev_errors = 0;
    auto chk_ev = [&](uint32_t idx, uint32_t want) {
      if (ev[idx] != want) {
        if (ev_errors < 16) {
          std::fprintf(stderr, "soc_tb: soak-board ev[%u]=0x%08x want 0x%08x\n",
                       idx, ev[idx], want);
        }
        ++ev_errors;
      }
    };
    chk_ev(0, 0x534f414bu); chk_ev(1, 8u); chk_ev(2, 256u);
    chk_ev(3, expected_acc); chk_ev(4, 91u); chk_ev(5, 215u);
    chk_ev(6, 8u); chk_ev(7, 2u); chk_ev(8, 0u);
    chk_ev(9, 0x5a5a5a5au); chk_ev(10, 0xa5a5a5a5u);
    chk_ev(11, 0u); chk_ev(12, 0u); chk_ev(13, 0u); chk_ev(14, 0u);
    chk_ev(15, 0xc0deu);
    unsigned a_errors = 0, b_errors = 0, c_errors = 0;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      if (dbg_read_u32(0x40000100u + i * 4u) != (i * 3u + 77u)) ++a_errors;
      if (dbg_read_u32(0x40000200u + i * 4u) != (i + 14u)) ++b_errors;
      if (dbg_read_u32(0x40000400u + i * 4u) != (i * 4u + 91u)) ++c_errors;
    }
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("SOAK BOARD OK\n") != std::string::npos &&
              ev_errors == 0 && a_errors == 0 && b_errors == 0 &&
              c_errors == 0;
    std::printf("soc_tb: %s (mode=soak-board exit=0x%08x status=0x%08x "
                "iterations=%u words_verified=%u checksum=0x%x c0=%u "
                "c31=%u fence=%u flushes=%u errors=%u alias=0x%x/0x%x "
                "evidence=%u a_errors=%u b_errors=%u c_errors=%u "
                "words=112 cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, ev[1], ev[2],
                ev[3], ev[4], ev[5], ev[6], ev[7], ev[8], ev[9], ev[10],
                evn, a_errors, b_errors, c_errors,
                (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (fault_mcu) {
    const uint32_t evn = 44u;
    uint32_t ev[44] = {0};
    for (uint32_t i = 0; i < evn; i += 2) {
      uint64_t pair = dbg_read_value(FAULT_EVIDENCE + i * 4u);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    unsigned ev_errors = 0;
    auto chk_ev = [&](uint32_t idx, uint32_t want) {
      if (ev[idx] != want) {
        if (ev_errors < 16) {
          std::fprintf(stderr, "soc_tb: fault-mcu ev[%u]=0x%08x want 0x%08x\n",
                       idx, ev[idx], want);
        }
        ++ev_errors;
      }
    };
    chk_ev(0, 0x47384203u); chk_ev(1, mcu_fw_words);
    chk_ev(2, 0x5u); chk_ev(3, 0x4u); chk_ev(4, 0u);
    chk_ev(5, 0u); chk_ev(6, 0x8u); chk_ev(7, 0u); chk_ev(8, 512u);
    chk_ev(9, 0u); chk_ev(10, 0x3u);
    if (ev[11] == 0u) ++ev_errors;
    chk_ev(12, 0x12345678u); chk_ev(13, 0u); chk_ev(14, 0u);
    chk_ev(15, 0x2468ace0u); chk_ev(16, 0u); chk_ev(17, 0u);
    if (ev[18] == 0u) ++ev_errors;
    chk_ev(19, 0u); chk_ev(20, 0u);
    chk_ev(21, 0xdead0007u); chk_ev(22, 1u); chk_ev(23, 1u);
    chk_ev(24, 0xffffffffu); chk_ev(25, 1u); chk_ev(26, 1u);
    chk_ev(27, 0x10000174u); chk_ev(28, 1u); chk_ev(29, 1u);
    chk_ev(30, 1u); chk_ev(31, 0x101u); chk_ev(32, 1u); chk_ev(33, 1u);
    chk_ev(34, 0x3u); chk_ev(35, 0x13579bdfu); chk_ev(36, 0u);
    chk_ev(37, 0u); chk_ev(38, 2u); chk_ev(39, 0u); chk_ev(40, 0x5au);
    if (ev[41] == 0u) ++ev_errors;
    chk_ev(42, 0xc0deu); chk_ev(43, 0u);
    unsigned a_errors = 0, b_errors = 0, c_errors = 0;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      if (dbg_read_u32(GPU_A + i * 4u) != (i * 3u)) ++a_errors;
      if (dbg_read_u32(GPU_B + i * 4u) != (i + 7u)) ++b_errors;
      if (dbg_read_u32(GPU_C + i * 4u) != (i * 4u + 7u)) ++c_errors;
    }
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("FAULT MCU OK\n") != std::string::npos &&
              ev_errors == 0 && a_errors == 0 && b_errors == 0 &&
              c_errors == 0;
    std::printf("soc_tb: %s (mode=fault-mcu exit=0x%08x status=0x%08x "
                "fw_words=%u trap_status=0x%x trap_irq=0x%x "
                "trap_heartbeat=%u reset_status=0x%x timeout_status=0x%x "
                "timeout_out=0x%x timeout_polls=%u cancel_status=0x%x "
                "boot_status=0x%x heartbeat=%u ping=0x%x/%u/%u "
                "ping2=0x%x/%u/%u heartbeat_reply=%u/%u/%u "
                "badop=0x%x/%u/%u badarg=0x%x/%u/%u "
                "update=0x%x/%u/%u update_last=0x%x/0x%x update_rejected=%u "
                "boot_count_before=%u warm_status=0x%x warm_ping=0x%x/%u/%u "
                "boot_count_after=%u legacy_errors=%u legacy_fence=0x%x "
                "warm_heartbeat=%u a_errors=%u b_errors=%u c_errors=%u "
                "evidence=%u words=140 cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, ev[1], ev[2],
                ev[3], ev[4], ev[5], ev[6], ev[7], ev[8], ev[9], ev[10],
                ev[11], ev[12], ev[13], ev[14], ev[15], ev[16], ev[17],
                ev[18], ev[19], ev[20], ev[21], ev[22], ev[23], ev[24],
                ev[25], ev[26], ev[27], ev[28], ev[29], ev[30], ev[31],
                ev[32], ev[33], ev[34], ev[35], ev[36], ev[37], ev[38],
                ev[39], ev[40], ev[41], a_errors, b_errors, c_errors,
                evn, (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (fault_dma) {
    const uint32_t evn = 40u;
    uint32_t ev[40] = {0};
    for (uint32_t i = 0; i < evn; i += 2) {
      uint64_t pair = dbg_read_value(FAULT_EVIDENCE + i * 4u);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    unsigned ev_errors = 0;
    auto chk_ev = [&](uint32_t idx, uint32_t want) {
      if (ev[idx] != want) {
        if (ev_errors < 16) {
          std::fprintf(stderr, "soc_tb: fault-dma ev[%u]=0x%08x want 0x%08x\n",
                       idx, ev[idx], want);
        }
        ++ev_errors;
      }
    };
    chk_ev(0, 0x47384204u); chk_ev(1, 0x40104001u);
    chk_ev(2, 0x5u); chk_ev(3, 1u); chk_ev(4, 0x03000057u);
    chk_ev(5, DMA_RING + 64u); chk_ev(6, 0u);
    chk_ev(7, DMA_RING + 64u); chk_ev(8, 0x01005701u);
    chk_ev(9, 64u); chk_ev(10, 1u); chk_ev(11, 2u); chk_ev(12, 3u);
    chk_ev(13, 0u); chk_ev(14, 1u); chk_ev(15, 64u);
    chk_ev(16, 2u); chk_ev(17, 128u); chk_ev(18, 3u); chk_ev(19, 4u);
    chk_ev(20, 0u); chk_ev(21, 0x80u); chk_ev(22, 0u);
    chk_ev(23, 0u); chk_ev(24, 0u); chk_ev(25, 0u); chk_ev(26, 0u);
    chk_ev(27, 0u); chk_ev(28, 0u); chk_ev(29, 1u); chk_ev(30, 0u);
    chk_ev(31, 0u); chk_ev(32, 1u); chk_ev(33, 64u); chk_ev(34, 1u);
    chk_ev(35, 2u); chk_ev(36, 0u); chk_ev(37, 0u); chk_ev(38, 0u);
    chk_ev(39, 0xc0deu);
    uint8_t pattern[0x100] = {0};
    for (uint32_t i = 0; i < 0x100u; ++i) {
      pattern[i] = uint8_t((i * 13u + 7u) & 0xffu);
    }
    unsigned mem_errors = 0;
    for (uint32_t i = 0; i < 64u; ++i) {
      uint32_t got = dbg_read_u32(DMA_DST + i * 4u);
      for (uint32_t b = 0; b < 4u; ++b) {
        if (uint8_t((got >> (8u * b)) & 0xffu) != pattern[i * 4u + b]) {
          ++mem_errors;
        }
      }
    }
    for (uint32_t i = 0; i < 16u; ++i) {
      uint32_t got = dbg_read_u32(DMA_RECOVER2 + i * 4u);
      for (uint32_t b = 0; b < 4u; ++b) {
        if (uint8_t((got >> (8u * b)) & 0xffu) != pattern[i * 4u + b]) {
          ++mem_errors;
        }
      }
    }
    const uint32_t cq_exp[24] = {
      0x414d4431u, 0u, 1u, DMA_RING, 0u, 0x80u, 0u, 0u,
      0x414d4431u, 0x01005701u, 2u, DMA_RING + 64u, 0u, 0u,
      DMA_RING + 64u, 0u,
      0x414d4431u, 0u, 3u, DMA_RING + 64u, 0u, 0x80u, 0u, 0u};
    for (uint32_t i = 0; i < 24u; ++i) {
      if (dbg_read_u32(DMA_CQ + i * 4u) != cq_exp[i]) ++mem_errors;
    }
    const uint32_t cq_post_exp[8] = {
      0x414d4431u, 0u, 1u, DMA_RING_POST, 0u, 0x40u, 0u, 0u};
    for (uint32_t i = 0; i < 8u; ++i) {
      if (dbg_read_u32(DMA_CQ_POST + i * 4u) != cq_post_exp[i]) ++mem_errors;
    }
    unsigned a_errors = 0, b_errors = 0, c_errors = 0;
    for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
      if (dbg_read_u32(GPU_A + i * 4u) != (i * 3u + 8u)) ++a_errors;
      if (dbg_read_u32(GPU_B + i * 4u) != (i + 2u)) ++b_errors;
      if (dbg_read_u32(GPU_C + i * 4u) != (i * 4u + 10u)) ++c_errors;
    }
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("FAULT DMA OK\n") != std::string::npos &&
              ev_errors == 0 && mem_errors == 0 && a_errors == 0 &&
              b_errors == 0 && c_errors == 0;
    std::printf("soc_tb: %s (mode=fault-dma exit=0x%08x status=0x%08x "
                "cap=0x%x fault_status=0x%x fault_count=%u "
                "last_fault=0x%x last_addr_lo=0x%x last_addr_hi=0x%x "
                "last_desc_lo=0x%x last_op=0x%x head=0x%x completions=%u "
                "cq_count=%u cq_seq=%u iso_errors=%u fault_after_iso=%u "
                "head_after_iso=0x%x recover_completions=%u "
                "recover_head=0x%x recover_cq_count=%u recover_cq_seq=%u "
                "recover_fault=%u recover_bytes=0x%x recover_last_op=%u "
                "reset_ctl=%u reset_status=0x%x reset_ring_base=0x%x "
                "reset_ring_size=0x%x reset_cq_base=0x%x reset_cq_size=0x%x "
                "reset_cq_seq=%u reset_fault_count=%u reset_completions=%u "
                "post_completions=%u post_head=0x%x post_cq_count=%u "
                "post_cq_seq=%u post_fault_count=%u post_fault=%u "
                "mem_errors=%u legacy_errors=%u a_errors=%u b_errors=%u "
                "c_errors=%u evidence=%u words=248 cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, ev[1], ev[2],
                ev[3], ev[4], ev[5], ev[6], ev[7], ev[8], ev[9], ev[10],
                ev[11], ev[12], ev[13], ev[14], ev[15], ev[16], ev[17],
                ev[18], ev[19], ev[20], ev[21], ev[22], ev[23], ev[24],
                ev[25], ev[26], ev[27], ev[28], ev[29], ev[30], ev[31],
                ev[32], ev[33], ev[34], ev[35], ev[36], ev[37],
                mem_errors, ev[38], a_errors, b_errors, c_errors, evn,
                (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (shared_reduce) {
    const uint32_t evn = 8u;
    uint32_t ev[8] = {0};
    for (uint32_t i = 0; i < evn; i += 2) {
      uint64_t pair = dbg_read_value(SHARED_EVIDENCE + i * 4u);
      ev[i] = uint32_t(pair & 0xffffffffu);
      ev[i + 1] = uint32_t(pair >> 32);
    }
    uint32_t sum = dbg_read_u32(SHARED_OUT);
    unsigned ev_errors = 0;
    auto chk_ev = [&](uint32_t idx, uint32_t want) {
      if (ev[idx] != want) {
        if (ev_errors < 8) {
          std::fprintf(stderr, "soc_tb: shared-reduce ev[%u]=0x%08x want 0x%08x\n",
                       idx, ev[idx], want);
        }
        ++ev_errors;
      }
    };
    chk_ev(0, 0x53485244u); /* 'SHRD' */
    chk_ev(1, SHARED_SUM);
    if (ev[2] == 0u) ++ev_errors;
    chk_ev(3, SHARED_FENCE);
    chk_ev(4, 0u);
    if ((ev[5] & 0x2u) == 0u || (ev[5] & 0x4u) != 0u) ++ev_errors;
    chk_ev(6, 0u);
    chk_ev(7, 0xc0deu);
    if (sum != SHARED_SUM) ++ev_errors;
    bool ok = got_exit && exit_code == 0x600D0000u &&
              ((status >> 16) == 0x600Du) &&
              uart.find("SHARED REDUCE OK\n") != std::string::npos &&
              ev_errors == 0 && (ev[2] > 0u) && (sum == SHARED_SUM);
    std::printf("soc_tb: %s (mode=shared-reduce exit=0x%08x status=0x%08x "
                "sum=%u kernel_words=%u fence=0x%x errors=%u evidence=%u "
                "words=9 cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, sum, ev[2], ev[3],
                ev[4], evn, (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (uma) {
    // The firmware publishes what the CPU observed after each launch; the
    // testbench independently reads the final C[] and A[] straight out of the
    // DRAM aperture through the debug port (no CPU copy involved).
    uint64_t e01 = dbg_read_value(UMA_EVIDENCE);
    uint64_t e23 = dbg_read_value(UMA_EVIDENCE + 8);
    uint64_t e45 = dbg_read_value(UMA_EVIDENCE + 16);
    uint64_t e67 = dbg_read_value(UMA_EVIDENCE + 24);
    uint64_t e89 = dbg_read_value(UMA_EVIDENCE + 32);
    uint32_t ev[10] = {
        uint32_t(e01 & 0xffffffffu), uint32_t(e01 >> 32),
        uint32_t(e23 & 0xffffffffu), uint32_t(e23 >> 32),
        uint32_t(e45 & 0xffffffffu), uint32_t(e45 >> 32),
        uint32_t(e67 & 0xffffffffu), uint32_t(e67 >> 32),
        uint32_t(e89 & 0xffffffffu), uint32_t(e89 >> 32)};
    unsigned errors = 0;
    for (uint32_t i = 0; i < UMA_ELEMS; ++i) {
      uint32_t got = dbg_read_u32(UMA_C + i * 4);
      uint32_t expected = (i << 2) + 107u; // (3*i + 100) + (i + 7)
      if (got != expected) {
        if (errors < 8) {
          std::fprintf(stderr, "soc_tb: UMA C[%u] = 0x%08x, expected 0x%08x\n",
                       i, got, expected);
        }
        ++errors;
      }
    }
    unsigned a_errors = 0;
    for (uint32_t i = 0; i < UMA_ELEMS; ++i) {
      uint32_t got = dbg_read_u32(UMA_A + i * 4);
      if (got != (i * 3u + 100u)) ++a_errors;
    }
    bool ok = got_exit && exit_code == 0x554D0000u &&
              ((status >> 16) == 0x554Du) &&
              uart.find("UMA OK") != std::string::npos &&
              ev[0] == 0x554d4101u && ev[1] == UMA_ELEMS &&
              ev[2] == 7u && ev[3] == 131u &&
              ev[4] == 0x5a5a5a5au && ev[5] == 0xa5a5a5a5u &&
              ev[6] == 0x554d4102u && ev[7] == 100u &&
              ev[8] == 107u && ev[9] == 231u &&
              errors == 0 && a_errors == 0 &&
              dut->io_dbgDramAccesses != 0 && dut->io_dbgDramWrites != 0;
    std::printf("soc_tb: %s (mode=uma exit=0x%08x status=0x%08x "
                "C_errors=%u A_errors=%u ev=%08x/%u/%u/%u "
                "alias=%08x/%08x ev2=%08x/%u/%u/%u dram_acc=%u dram_wr=%u "
                "cycles=%llu)\n",
                ok ? "PASS" : "FAIL", exit_code, status, errors, a_errors,
                ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7], ev[8],
                ev[9], unsigned(dut->io_dbgDramAccesses),
                unsigned(dut->io_dbgDramWrites), (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  if (triangle) {
    uint32_t count = uint32_t(dbg_read_value(TRI_COUNT) & 0xffffffffu);
    std::vector<uint32_t> fb(size_t(tri_w) * tri_h);
    for (uint32_t i = 0; i < tri_w * tri_h; i += 2) {
      uint64_t pair = dbg_read_value(TRI_FB + i * 4);
      fb[i] = uint32_t(pair & 0xffffffffu);
      fb[i + 1] = uint32_t(pair >> 32);
    }
    uint32_t nonzero = 0;
    for (uint32_t i = 0; i < tri_w * tri_h; ++i) {
      if (fb[i] != 0u) ++nonzero;
    }
    uint32_t center = fb[(tri_h / 2) * tri_w + tri_w / 2];
    const char *ppm_path =
        triangle32 ? "build/soc/triangle32.ppm" : "build/soc/triangle.ppm";
    FILE *ppm = std::fopen(ppm_path, "wb");
    if (ppm) {
      std::fprintf(ppm, "P6\n%u %u\n255\n", tri_w, tri_h);
      for (uint32_t i = 0; i < tri_w * tri_h; ++i) {
        uint8_t px[3] = {uint8_t(fb[i] & 0xff), uint8_t((fb[i] >> 8) & 0xff),
                         uint8_t((fb[i] >> 16) & 0xff)};
        std::fwrite(px, 1, 3, ppm);
      }
      std::fclose(ppm);
      std::printf("soc_tb: wrote %s\n", ppm_path);
    } else {
      std::fprintf(stderr, "soc_tb: cannot write %s\n", ppm_path);
    }
    bool ok = got_exit && exit_code == 0x7A110000u &&
              ((status >> 16) == 0x7A11u) && count != 0 &&
              nonzero >= (tri_w * tri_h) / 16u &&
              center != 0u;
    std::printf("soc_tb: %s (triangle%ux%u exit=0x%08x status=0x%08x "
                "fragments=%u pixels=%u center=0x%08x cycles=%llu)\n",
                ok ? "PASS" : "FAIL", tri_w, tri_h, exit_code, status, count,
                nonzero, center,
                (unsigned long long)cycles);
    std::printf("soc_tb: uart=%s\n", uart.c_str());
    delete dut;
    return ok ? 0 : 1;
  }

  unsigned errors = 0;
  for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
    uint32_t off = GPU_C + i * 4;
    uint32_t got = dbg_read_u32(off);
    uint32_t expected = (i << 2) + 7u;
    if (got != expected) {
      if (errors < 8) {
        std::fprintf(stderr, "soc_tb: C[%u] = 0x%08x, expected 0x%08x\n", i, got, expected);
      }
      ++errors;
    }
  }

  // A/B sanity check (firmware pattern).
  unsigned ab_errors = 0;
  for (uint32_t i = 0; i < GPU_ELEMS; ++i) {
    uint32_t aoff = GPU_A + i * 4;
    uint32_t a = dbg_read_u32(aoff);
    if (a != (i * 3)) ++ab_errors;
  }

  // In MMU mode also check the page-table layout the firmware built: one 1 GiB
  // identity leaf plus the two remapped 4 KiB vecadd pages.
  bool ptes_ok = true;
  unsigned mmu2w_errors = 0;
  bool mmu2w_ev_ok = true;
  bool mmu_ev_ok = true;
  if (mmu) {
    const uint32_t expected_root0 = 0x000000CFu;                   // 1 GiB identity leaf
    const uint32_t expected_root1 = ((MMU_L1 >> 12) << 10) | 1u;   // -> level-1 table
    const uint32_t expected_l1_0 = ((MMU_L0 >> 12) << 10) | 1u;    // -> level-0 table
    const uint32_t expected_l0_0 = ((GPU_A >> 12) << 10) | 0xC7u;  // VA -> PA A, R/W/A/D
    const uint32_t expected_l0_1 = ((GPU_C >> 12) << 10) | 0xC7u;  // VA -> PA C, R/W/A/D
    const uint32_t expected_l0_3 = ((GPU_KERNEL_CODE >> 12) << 10) | 0xCBu; // fetch window
    // PTEs are 8 bytes; these values fit in the low 32-bit word.
    uint32_t root0 = dbg_read_u32(MMU_ROOT + 0);
    uint32_t root1 = dbg_read_u32(MMU_ROOT + 8);
    uint32_t l1_0 = dbg_read_u32(MMU_L1 + 0);
    uint32_t l0_0 = dbg_read_u32(MMU_L0 + 0);
    uint32_t l0_1 = dbg_read_u32(MMU_L0 + 8);
    uint32_t l0_3 = dbg_read_u32(MMU_L0 + 3 * 8);
    uint32_t hi_zero = dbg_read_u32(MMU_ROOT + 4) | dbg_read_u32(MMU_ROOT + 12) |
                       dbg_read_u32(MMU_L1 + 4) | dbg_read_u32(MMU_L0 + 4) |
                       dbg_read_u32(MMU_L0 + 12) | dbg_read_u32(MMU_L0 + 28);
    ptes_ok = root0 == expected_root0 && root1 == expected_root1 &&
              l1_0 == expected_l1_0 && l0_0 == expected_l0_0 &&
              l0_1 == expected_l0_1 && l0_3 == expected_l0_3 &&
              hi_zero == 0;
    std::fprintf(stderr,
                 "soc_tb: page tables root[0]=0x%08x root[1]=0x%08x "
                 "l1[0]=0x%08x l0[0]=0x%08x l0[1]=0x%08x l0[3]=0x%08x\n",
                 root0, root1, l1_0, l0_0, l0_1, l0_3);

    // G4.4c: the block=64 launch wrote 64 translated results to its own C
    // page, and the firmware published magic/element-count/fence/status.
    for (uint32_t i = 0; i < GPU_ELEMS2W; ++i) {
      uint32_t got = dbg_read_u32(GPU_C2W + i * 4);
      uint32_t expected = (i << 2) + 7u;
      if (got != expected) {
        if (mmu2w_errors < 8) {
          std::fprintf(stderr, "soc_tb: C2W[%u] = 0x%08x, expected 0x%08x\n",
                       i, got, expected);
        }
        ++mmu2w_errors;
      }
    }
    uint64_t ev01 = dbg_read_value(MMU_2W_EVIDENCE);
    uint64_t ev23 = dbg_read_value(MMU_2W_EVIDENCE + 8);
    uint32_t ev0 = uint32_t(ev01 & 0xffffffffu);
    uint32_t ev1 = uint32_t(ev01 >> 32);
    uint32_t ev2 = uint32_t(ev23 & 0xffffffffu);
    uint32_t ev3 = uint32_t(ev23 >> 32);
    mmu2w_ev_ok = ev0 == 0x47334401u && ev1 == GPU_ELEMS2W &&
                  (ev2 & 0x3fu) == 0x30u && (ev3 & 0x2u) != 0u &&
                  (ev3 & 0x4u) == 0u;
    std::fprintf(stderr,
                 "soc_tb: two-warp mmu C2W errors=%u evidence=0x%08x elems=%u "
                 "fence=0x%x status=0x%08x\n",
                 mmu2w_errors, ev0, ev1, ev2, ev3);
    uint32_t mev[16] = {0};
    for (uint32_t i = 0; i < 16; i += 2) {
      uint64_t pair = dbg_read_value(MMU_EVIDENCE + i * 4);
      mev[i] = uint32_t(pair & 0xffffffffu);
      mev[i + 1] = uint32_t(pair >> 32);
    }
    mmu_ev_ok = mev[0] == 0x47346d01u &&
                mev[1] == 0x03000201u && mev[2] == 0x40002000u &&
                mev[3] == 0u && mev[4] == 0u &&
                mev[5] == 0x03020301u && mev[6] == 0x03020701u &&
                mev[7] == 0x03020201u && mev[8] == 0x03020801u &&
                mev[9] == 0x40003000u && mev[10] == 0x40003000u &&
                mev[11] == 0x40003000u && mev[12] == 0x40003000u &&
                mev[13] == 4u && mev[14] == GPU_ELEMS2W &&
                mev[15] == 0xc0deu;
    std::fprintf(stderr,
                 "soc_tb: mmu fault evidence data=0x%08x va=0x%08x flush=%u "
                 "ifetch=0x%08x/0x%08x/0x%08x/0x%08x ok=%d\n",
                 mev[1], mev[2], mev[4], mev[5], mev[6], mev[7], mev[8],
                 int(mmu_ev_ok));
  }

  bool ok = got_exit && (exit_code == 0x600D0000u) &&
            ((status >> 16) == 0x600Du) && errors == 0 && ab_errors == 0 &&
            ptes_ok && mmu2w_errors == 0 && mmu2w_ev_ok && mmu_ev_ok;
  std::printf("soc_tb: %s (mode=%s exit=0x%08x status=0x%08x errors=%u "
              "ab_errors=%u ptes_ok=%d mmu2w_errors=%u mmu2w_ev=%d "
              "mmu_ev=%d cycles=%llu)\n",
              ok ? "PASS" : "FAIL", mmu ? "mmu" : "vecadd", exit_code, status,
              errors, ab_errors, int(ptes_ok), mmu2w_errors, int(mmu2w_ev_ok),
              int(mmu_ev_ok), (unsigned long long)cycles);
  std::printf("soc_tb: uart=%s\n", uart.c_str());
  delete dut;
  return ok ? 0 : 1;
}
