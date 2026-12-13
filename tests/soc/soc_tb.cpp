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
static constexpr uint32_t GPU_C = 0x00011000u;
static constexpr uint32_t GPU_KERNEL_CODE = 0x00040000u;
static constexpr uint32_t GPU_ELEMS = 32u;
// G4.4c two-warp MMU stage output and evidence block.
static constexpr uint32_t GPU_C2W = 0x00016000u;
static constexpr uint32_t GPU_ELEMS2W = 64u;
static constexpr uint32_t MMU_2W_EVIDENCE = 0x00003060u;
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
  bool mmu = false;
  bool uma = false;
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
  }

  bool ok = got_exit && (exit_code == 0x600D0000u) &&
            ((status >> 16) == 0x600Du) && errors == 0 && ab_errors == 0 &&
            ptes_ok && mmu2w_errors == 0 && mmu2w_ev_ok;
  std::printf("soc_tb: %s (mode=%s exit=0x%08x status=0x%08x errors=%u "
              "ab_errors=%u ptes_ok=%d mmu2w_errors=%u mmu2w_ev=%d "
              "cycles=%llu)\n",
              ok ? "PASS" : "FAIL", mmu ? "mmu" : "vecadd", exit_code, status,
              errors, ab_errors, int(ptes_ok), mmu2w_errors, int(mmu2w_ev_ok),
              (unsigned long long)cycles);
  std::printf("soc_tb: uart=%s\n", uart.c_str());
  delete dut;
  return ok ? 0 : 1;
}
