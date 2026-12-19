// Directed Verilator testbench for GfxMemTranslator (graphics Sv39 memory
// translation for the rasterizer, ROP and primitive assembler line ports).
//
// Independent memory channels service the internal walker master and the three
// physical master outputs, each with a fixed response latency. The driver
// issues blocking requests on the three slave ports and checks responses,
// translated physical addresses, fault records and counters.

#include "VGfxMemTranslator.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr uint64_t MEM_BYTES = 1ull << 20;
static constexpr int MEM_LATENCY = 2;
static constexpr int PORTS = 3;

static constexpr uint64_t PTE_V = 0x001;
static constexpr uint64_t PTE_R = 0x002;
static constexpr uint64_t PTE_W = 0x004;
static constexpr uint64_t PTE_X = 0x008;
static constexpr uint64_t PTE_A = 0x040;
static constexpr uint64_t PTE_D = 0x080;
static constexpr uint64_t PTE_ID_1G = PTE_V | PTE_R | PTE_W | PTE_X |
                                      PTE_A | PTE_D;
static constexpr uint64_t PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;

static constexpr uint64_t VA_BASE = 0x40000000ull;
static constexpr uint64_t ROOT_A = 0x10000, L1_A = 0x11000, L0_A = 0x12000;
static constexpr uint64_t ROOT_B = 0x13000, L1_B = 0x14000, L0_B = 0x15000;
static constexpr uint64_t PA_A = 0x40000;
static constexpr uint64_t PA_B = 0x50000;
static constexpr uint64_t PA_A_NEW = 0x44000;

struct Channel {
  bool valid = false;
  int delay = 0;
  uint32_t data[16] = {0};
  uint64_t last_req_addr = 0;
  uint64_t last_write_addr = 0;
  uint64_t req_count = 0;
  uint64_t write_count = 0;
};
static Channel walkCh, outCh[PORTS];

static VGfxMemTranslator *dut = nullptr;
static uint64_t cycles = 0;
static std::vector<uint8_t> mem(MEM_BYTES, 0);
static int failures = 0;

// Driver state for the three slave request ports.
struct PortDrive {
  bool req_valid = false;
  bool accepted = false;
  bool done = false;
  bool faulted = false;
  uint8_t fault_code = 0;
  uint32_t addr = 0, wdata = 0;
  uint64_t strb = 0;
  bool write = false, atomic = false;
  uint32_t rdata[16] = {0};
};
static PortDrive drv[PORTS];
static uint64_t port_fault_count[PORTS] = {0};
static uint8_t port_fault_last[PORTS] = {0};
static uint64_t walk_lines = 0;

static uint32_t get_word(uint64_t addr) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++)
    v |= uint32_t(mem[(addr + i) % MEM_BYTES]) << (8 * i);
  return v;
}
static void put_word(uint64_t addr, uint32_t v) {
  for (int i = 0; i < 4; i++)
    mem[(addr + i) % MEM_BYTES] = uint8_t((v >> (8 * i)) & 0xff);
}
static void put64(uint64_t addr, uint64_t v) {
  put_word(addr, uint32_t(v));
  put_word(addr + 4, uint32_t(v >> 32));
}
static uint64_t ptr_pte(uint64_t pa) { return ((pa >> 12) << 10) | PTE_V; }
static uint64_t leaf_pte(uint64_t pa, uint64_t flags) {
  return ((pa >> 12) << 10) | flags;
}
static void build_tree(uint64_t root, uint64_t l1, uint64_t l0,
                       uint64_t pa0, uint64_t pa1, uint64_t pa2,
                       uint64_t pa3) {
  for (uint64_t a = root; a < l0 + 0x1000; a += 4) put_word(a, 0);
  put64(root + 0, PTE_ID_1G);
  put64(root + 8, ptr_pte(l1));
  put64(l1 + 0, ptr_pte(l0));
  put64(l0 + 0 * 8, leaf_pte(pa0, PTE_RWAD));
  put64(l0 + 1 * 8, leaf_pte(pa1, PTE_RWAD));
  put64(l0 + 2 * 8, leaf_pte(pa2, PTE_RWAD));
  put64(l0 + 3 * 8, leaf_pte(pa3, PTE_RWAD));
}
static uint64_t make_satp(uint64_t root, uint32_t asid) {
  return (uint64_t(8) << 60) | (uint64_t(asid & 0x1ff) << 44) |
         ((root >> 12) & 0xffffffffffull);
}

static void check(bool cond, const char *what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    failures++;
  }
}

static void apply_write(uint64_t addr, const uint32_t data[16],
                        uint64_t strb) {
  for (int i = 0; i < 64; i++) {
    if (strb & (1ull << i))
      mem[(addr + i) % MEM_BYTES] =
          uint8_t((data[i / 4] >> (8 * (i % 4))) & 0xff);
  }
}
static void fill_line(uint64_t addr, uint32_t pattern) {
  for (int i = 0; i < 16; i++) put_word(addr + 4 * i, pattern + i);
}

// Drive all inputs and service the four memory channels for one clock step.
static void tick() {
  // Slave response ready is always high in this bench.
  dut->io_in_0_resp_ready = 1;
  dut->io_in_1_resp_ready = 1;
  dut->io_in_2_resp_ready = 1;

  // Drive slave request ports.
  for (int p = 0; p < PORTS; p++) {
    const bool v = drv[p].req_valid && !drv[p].accepted && !drv[p].done &&
                   !drv[p].faulted;
    switch (p) {
      case 0:
        dut->io_in_0_req_valid = v;
        dut->io_in_0_req_bits_addr = drv[p].addr;
        dut->io_in_0_req_bits_write = drv[p].write;
        dut->io_in_0_req_bits_data[0] = drv[p].wdata;
        dut->io_in_0_req_bits_strb = drv[p].strb;
        dut->io_in_0_req_bits_id = 0;
        dut->io_in_0_req_bits_atomic = drv[p].atomic;
        break;
      case 1:
        dut->io_in_1_req_valid = v;
        dut->io_in_1_req_bits_addr = drv[p].addr;
        dut->io_in_1_req_bits_write = drv[p].write;
        dut->io_in_1_req_bits_data[0] = drv[p].wdata;
        dut->io_in_1_req_bits_strb = drv[p].strb;
        dut->io_in_1_req_bits_id = 0;
        dut->io_in_1_req_bits_atomic = drv[p].atomic;
        break;
      default:
        dut->io_in_2_req_valid = v;
        dut->io_in_2_req_bits_addr = drv[p].addr;
        dut->io_in_2_req_bits_write = drv[p].write;
        dut->io_in_2_req_bits_data[0] = drv[p].wdata;
        dut->io_in_2_req_bits_strb = drv[p].strb;
        dut->io_in_2_req_bits_id = 0;
        dut->io_in_2_req_bits_atomic = drv[p].atomic;
        break;
    }
  }

  // Service memory channels: walker + three physical master outputs.
  Channel *chs[4] = {&walkCh, &outCh[0], &outCh[1], &outCh[2]};
  bool have_resp[4];
  for (int c = 0; c < 4; c++) have_resp[c] = chs[c]->valid && chs[c]->delay == 0;
  dut->io_mmuMem_req_ready = !walkCh.valid;
  dut->io_mmuMem_resp_valid = have_resp[0] ? 1 : 0;
  if (have_resp[0])
    for (int i = 0; i < 16; i++)
      dut->io_mmuMem_resp_bits_data[i] = walkCh.data[i];
  dut->io_mmuMem_resp_bits_id = 0;
  for (int p = 0; p < PORTS; p++) {
    const bool rdy = !outCh[p].valid;
    const bool rv = have_resp[1 + p] ? 1 : 0;
    switch (p) {
      case 0:
        dut->io_out_0_req_ready = rdy;
        dut->io_out_0_resp_valid = rv;
        if (rv) for (int i = 0; i < 16; i++)
          dut->io_out_0_resp_bits_data[i] = outCh[p].data[i];
        dut->io_out_0_resp_bits_id = 0;
        break;
      case 1:
        dut->io_out_1_req_ready = rdy;
        dut->io_out_1_resp_valid = rv;
        if (rv) for (int i = 0; i < 16; i++)
          dut->io_out_1_resp_bits_data[i] = outCh[p].data[i];
        dut->io_out_1_resp_bits_id = 0;
        break;
      default:
        dut->io_out_2_req_ready = rdy;
        dut->io_out_2_resp_valid = rv;
        if (rv) for (int i = 0; i < 16; i++)
          dut->io_out_2_resp_bits_data[i] = outCh[p].data[i];
        dut->io_out_2_resp_bits_id = 0;
        break;
    }
  }

  // Pulse controls are set by the caller between ticks; default low.
  dut->eval();

  bool in_fire[PORTS], in_resp_fire[PORTS];
  for (int p = 0; p < PORTS; p++) {
    const bool v = dut->io_in_0_req_valid;
    (void)v;
  }
  in_fire[0] = dut->io_in_0_req_valid && dut->io_in_0_req_ready;
  in_fire[1] = dut->io_in_1_req_valid && dut->io_in_1_req_ready;
  in_fire[2] = dut->io_in_2_req_valid && dut->io_in_2_req_ready;
  in_resp_fire[0] = dut->io_in_0_resp_valid && dut->io_in_0_resp_ready;
  in_resp_fire[1] = dut->io_in_1_resp_valid && dut->io_in_1_resp_ready;
  in_resp_fire[2] = dut->io_in_2_resp_valid && dut->io_in_2_resp_ready;

  uint32_t in_rdata[PORTS][16];
  for (int i = 0; i < 16; i++) {
    in_rdata[0][i] = dut->io_in_0_resp_bits_data[i];
    in_rdata[1][i] = dut->io_in_1_resp_bits_data[i];
    in_rdata[2][i] = dut->io_in_2_resp_bits_data[i];
  }
  uint8_t pf[PORTS] = {dut->io_portFault_0, dut->io_portFault_1,
                       dut->io_portFault_2};

  bool mem_req_fire[4];
  mem_req_fire[0] = dut->io_mmuMem_req_valid && dut->io_mmuMem_req_ready;
  mem_req_fire[1] = dut->io_out_0_req_valid && dut->io_out_0_req_ready;
  mem_req_fire[2] = dut->io_out_1_req_valid && dut->io_out_1_req_ready;
  mem_req_fire[3] = dut->io_out_2_req_valid && dut->io_out_2_req_ready;
  uint64_t mem_addr[4];
  bool mem_write[4];
  uint64_t mem_strb[4];
  uint32_t mem_wdata[4][16];
  mem_addr[0] = dut->io_mmuMem_req_bits_addr;
  mem_write[0] = dut->io_mmuMem_req_bits_write;
  mem_strb[0] = dut->io_mmuMem_req_bits_strb;
  for (int i = 0; i < 16; i++) mem_wdata[0][i] = dut->io_mmuMem_req_bits_data[i];
  mem_addr[1] = dut->io_out_0_req_bits_addr;
  mem_write[1] = dut->io_out_0_req_bits_write;
  mem_strb[1] = dut->io_out_0_req_bits_strb;
  for (int i = 0; i < 16; i++) mem_wdata[1][i] = dut->io_out_0_req_bits_data[i];
  mem_addr[2] = dut->io_out_1_req_bits_addr;
  mem_write[2] = dut->io_out_1_req_bits_write;
  mem_strb[2] = dut->io_out_1_req_bits_strb;
  for (int i = 0; i < 16; i++) mem_wdata[2][i] = dut->io_out_1_req_bits_data[i];
  mem_addr[3] = dut->io_out_2_req_bits_addr;
  mem_write[3] = dut->io_out_2_req_bits_write;
  mem_strb[3] = dut->io_out_2_req_bits_strb;
  for (int i = 0; i < 16; i++) mem_wdata[3][i] = dut->io_out_2_req_bits_data[i];

  bool mem_resp_fire[4];
  mem_resp_fire[0] = have_resp[0] && dut->io_mmuMem_resp_ready;
  mem_resp_fire[1] = have_resp[1] && dut->io_out_0_resp_ready;
  mem_resp_fire[2] = have_resp[2] && dut->io_out_1_resp_ready;
  mem_resp_fire[3] = have_resp[3] && dut->io_out_2_resp_ready;

  // Clock edge.
  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  cycles++;

  // Update driver/response capture.
  for (int p = 0; p < PORTS; p++) {
    if (in_fire[p]) drv[p].accepted = true;
    if (in_resp_fire[p]) {
      for (int i = 0; i < 16; i++) drv[p].rdata[i] = in_rdata[p][i];
      drv[p].done = true;
    }
    if (pf[p] != 0) {
      port_fault_count[p]++;
      port_fault_last[p] = pf[p];
      drv[p].faulted = true;
      drv[p].fault_code = pf[p];
    }
  }

  // Advance memory channel timers and accept new requests.
  for (int c = 0; c < 4; c++) {
    if (mem_resp_fire[c]) {
      chs[c]->valid = false;
    } else if (chs[c]->valid && chs[c]->delay > 0) {
      chs[c]->delay--;
    }
    if (mem_req_fire[c]) {
      Channel *ch = chs[c];
      if (ch->valid) {
        std::fprintf(stderr, "tb_gfx_vm: overlapping channel request %d\n", c);
        std::exit(2);
      }
      ch->last_req_addr = mem_addr[c];
      ch->req_count++;
      if (c == 0) walk_lines++;  // all walker requests are PTE line reads
      std::memset(ch->data, 0, sizeof(ch->data));
      if (mem_write[c]) {
        ch->last_write_addr = mem_addr[c];
        ch->write_count++;
        apply_write(mem_addr[c], mem_wdata[c], mem_strb[c]);
      } else {
        const uint64_t base = mem_addr[c] & ~uint64_t(63);
        for (int i = 0; i < 16; i++) ch->data[i] = get_word(base + 4 * i);
      }
      ch->valid = true;
      ch->delay = MEM_LATENCY;
    }
  }
}

static void reset_dut() {
  for (int p = 0; p < PORTS; p++) {
    drv[p] = PortDrive();
    port_fault_count[p] = 0;
    port_fault_last[p] = 0;
  }
  dut->reset = 1;
  dut->io_enable = 0;
  dut->io_satp = 0;
  dut->io_vmid = 0;
  dut->io_context = 0;
  dut->io_flush = 0;
  dut->io_flushAsid = 0;
  dut->io_flushAsidVal = 0;
  dut->io_faultClear = 0;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  tick();
  walkCh = Channel();
  for (int p = 0; p < PORTS; p++) outCh[p] = Channel();
  walk_lines = 0;
}

struct ReqResult {
  bool fault = false;
  uint8_t port_fault = 0;
  uint32_t rdata[16] = {0};
};

static void drive_controls(bool enable, uint64_t satp, int vmid, int ctx) {
  dut->io_enable = enable;
  dut->io_satp = satp;
  dut->io_vmid = vmid & 0xff;
  dut->io_context = ctx & 0xff;
}

static ReqResult do_req(int port, uint32_t addr, bool write, uint32_t wdata=0,
                        uint64_t strb=0, bool atomic=false) {
  ReqResult r;
  drv[port].addr = addr;
  drv[port].write = write;
  drv[port].wdata = wdata;
  drv[port].strb = strb;
  drv[port].atomic = atomic;
  drv[port].accepted = false;
  drv[port].done = false;
  drv[port].faulted = false;
  drv[port].req_valid = true;
  const uint64_t fault0 = port_fault_count[port];
  int guard = 0;
  while (!drv[port].done && !drv[port].faulted) {
    tick();
    if (++guard > 5000) {
      std::fprintf(stderr, "tb_gfx_vm: TIMEOUT port %d addr=0x%x\n", port,
                   addr);
      std::exit(3);
    }
    if (drv[port].done || drv[port].faulted) break;
    // Keep valid high until accepted.
  }
  drv[port].req_valid = false;
  // Let any registered fault pulse settle if accepted but not yet reported.
  if (port_fault_count[port] != fault0 && !drv[port].faulted) {
    r.fault = true;
    r.port_fault = port_fault_last[port];
  } else {
    r.fault = drv[port].faulted;
    r.port_fault = drv[port].fault_code;
  }
  std::memcpy(r.rdata, drv[port].rdata, sizeof(r.rdata));
  // Clear response ready side effects for the next driver transaction.
  drv[port] = PortDrive();
  return r;
}

static void pulse_flush_all() {
  dut->io_flush = 1;
  tick();
  dut->io_flush = 0;
  tick();
}
static void pulse_flush_asid(int asid) {
  dut->io_flushAsid = 1;
  dut->io_flushAsidVal = asid & 0x1ff;
  tick();
  dut->io_flushAsid = 0;
  tick();
}
static void pulse_fault_clear() {
  dut->io_faultClear = 1;
  tick();
  dut->io_faultClear = 0;
  tick();
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VGfxMemTranslator;

  // Build page tables and backing data.
  build_tree(ROOT_A, L1_A, L0_A, PA_A + 0x0000, PA_A + 0x1000,
             PA_A + 0x2000, PA_A + 0x3000);
  build_tree(ROOT_B, L1_B, L0_B, PA_B + 0x0000, PA_B + 0x1000,
             PA_B + 0x2000, PA_B + 0x3000);
  for (int pg = 0; pg < 4; pg++) {
    fill_line(PA_A + pg * 0x1000, 0xA0000000u + pg * 0x100u);
    fill_line(PA_B + pg * 0x1000, 0xB0000000u + pg * 0x100u);
    fill_line(PA_A_NEW, 0xC0000000u);
  }
  fill_line(0x2000, 0x11220000u);
  put_word(0x3000, 0xDEADBEEF);

  reset_dut();

  // --- Phase 1: physical bypass, no translation requests or added latency.
  drive_controls(false, 0, 0, 0);
  {
    ReqResult r = do_req(0, 0x2000, false);
    check(!r.fault && r.rdata[0] == 0x11220000u,
          "physical bypass read returns backing data");
    check(outCh[0].last_req_addr == 0x2000,
          "physical bypass forwards the identical address");
    check(dut->io_stats_requests == 0 && walk_lines == 0,
          "physical bypass issues no translation/walker request");
    ReqResult w = do_req(1, 0x3000, true, 0xCAFEBABE, 0xF);
    check(!w.fault && get_word(0x3000) == 0xCAFEBABE,
          "physical bypass strobed write reaches backing memory");
    ReqResult rr = do_req(2, 0x3000, false);
    check(!rr.fault && rr.rdata[0] == 0xCAFEBABE,
          "physical bypass assembler read observes write");
    check(outCh[0].req_count == 1 && outCh[1].write_count == 1 &&
          outCh[2].req_count == 1,
          "physical bypass uses the three direct master ports");
    check(dut->io_fault_valid == 0 && port_fault_count[0] == 0 &&
          port_fault_count[1] == 0 && port_fault_count[2] == 0,
          "physical bypass raises no fault");
  }

  // --- Phase 2: translated raster read / ROP write / assembler read.
  drive_controls(true, make_satp(ROOT_A, 3), 0x11, 1);
  pulse_flush_all();
  {
    ReqResult r0 = do_req(0, uint32_t(VA_BASE), false);
    check(!r0.fault && r0.rdata[0] == 0xA0000000u,
          "translated raster read returns data from translated PA");
    check(outCh[0].last_req_addr == PA_A,
          "raster physical master sees translated PA");
    check(walk_lines >= 3 && dut->io_stats_requests > 0 &&
          dut->io_stats_walks > 0 && dut->io_stats_walkLines == walk_lines,
          "raster translation walked page tables on the walker master");
    ReqResult w1 = do_req(1, uint32_t(VA_BASE + 0x1000), true,
                          0x12345678, 0xF);
    check(!w1.fault, "translated ROP write succeeds");
    check(outCh[1].last_write_addr == PA_A + 0x1000 &&
          get_word(PA_A + 0x1000) == 0x12345678,
          "ROP physical master writes translated PA");
    ReqResult r2 = do_req(2, uint32_t(VA_BASE + 0x1000), false);
    check(!r2.fault && r2.rdata[0] == 0x12345678,
          "translated assembler read observes ROP write");
    check(dut->io_stats_tlbHits > 0 && dut->io_stats_tlbMisses > 0,
          "translation hit/miss counters advance");
  }

  // --- Phase 3: same-VA isolation via second root + explicit flush-by-ASID.
  drive_controls(true, make_satp(ROOT_B, 3), 0x22, 2);
  pulse_flush_asid(3);
  {
    ReqResult r = do_req(0, uint32_t(VA_BASE), false);
    check(!r.fault && r.rdata[0] == 0xB0000000u,
          "same VA under root B maps to private physical page");
    check(outCh[0].last_req_addr == PA_B,
          "root B physical request uses root-B PA");
    check(dut->io_stats_flushAsid > 0,
          "flush-by-ASID counter advanced");
  }

  // Remap root A leaf and flush by ASID; new PA must be observed.
  put64(L0_A + 0 * 8, leaf_pte(PA_A_NEW, PTE_RWAD));
  drive_controls(true, make_satp(ROOT_A, 3), 0x11, 1);
  pulse_flush_asid(3);
  {
    ReqResult r = do_req(0, uint32_t(VA_BASE), false);
    check(!r.fault && r.rdata[0] == 0xC0000000u,
          "leaf remap plus flush-by-ASID observes new physical page");
    check(outCh[0].last_req_addr == PA_A_NEW,
          "remapped physical request targets new PA");
  }

  // Flush-all and check it advances the flush-all counter and misses.
  pulse_flush_all();
  check(dut->io_stats_flushAll >= 2, "flush-all counter advanced");

  // --- Phase 4: precise fault evidence, sticky clear and repair recovery.
  put64(L0_A + 1 * 8, 0);  // invalidate page 1
  pulse_flush_asid(3);
  drive_controls(true, make_satp(ROOT_A, 3), 0x11, 1);
  {
    const uint64_t out_before = outCh[1].req_count;
    const uint64_t faults_before = dut->io_stats_faults;
    ReqResult f = do_req(1, uint32_t(VA_BASE + 0x1000), true,
                         0xBAD0BAD0, 0xF);
    check(f.fault && f.port_fault == 4,
          "invalid PTE faults ROP port with graphics fault code 4");
    check(dut->io_fault_valid == 1 && dut->io_fault_code == 2 &&
          dut->io_fault_write == 1 && dut->io_fault_engine == 1 &&
          dut->io_fault_context == 1 && dut->io_fault_asid == 3 &&
          dut->io_fault_vmid == 0x11,
          "fault record carries detailed code/access/engine/context/tags");
    check(dut->io_fault_addr == (VA_BASE + 0x1000),
          "fault record carries exact faulting VA");
    check(outCh[1].req_count == out_before &&
          get_word(PA_A + 0x1000) != 0xBAD0BAD0,
          "translation fault suppresses the physical access");
    check(dut->io_stats_faults == faults_before + 1,
          "fault counter increments on translation fault");
  }
  pulse_fault_clear();
  check(dut->io_fault_valid == 0 && dut->io_fault_code == 2 &&
        dut->io_fault_addr == (VA_BASE + 0x1000),
        "faultClear clears valid while retaining post-mortem fields");
  put64(L0_A + 1 * 8, leaf_pte(PA_A + 0x1000, PTE_RWAD));
  pulse_flush_asid(3);
  {
    ReqResult r = do_req(1, uint32_t(VA_BASE + 0x1000), true,
                         0x55AA55AA, 0xF);
    check(!r.fault && get_word(PA_A + 0x1000) == 0x55AA55AA,
          "repair plus flush recovers translated write");
    check(dut->io_fault_valid == 0,
          "successful request after clear leaves fault valid low");
  }

  // Unsupported atomic attribute on graphics line port -> fault code 9.
  {
    pulse_fault_clear();
    const uint64_t out_before = outCh[2].req_count;
    const uint64_t faults_before = dut->io_stats_faults;
    ReqResult f = do_req(2, uint32_t(VA_BASE + 0x2000), false, 0, 0, true);
    check(f.fault && f.port_fault == 4,
          "unsupported atomic graphics attribute faults port");
    check(dut->io_fault_valid == 1 && dut->io_fault_code == 9 &&
          dut->io_fault_engine == 2 && dut->io_fault_context == 1 &&
          dut->io_fault_write == 0,
          "unsupported attribute latches loud code 9 with engine/context");
    check(outCh[2].req_count == out_before &&
          dut->io_stats_faults == faults_before + 1,
          "unsupported attribute issues no physical request");
    pulse_fault_clear();
  }

  // Bad satp translation mode -> walker code 6, no physical request.
  drive_controls(true, (uint64_t(9) << 60) | ((ROOT_A >> 12) & 0xffffffffffull),
                 0x11, 1);
  pulse_flush_all();
  {
    const uint64_t out_before = outCh[0].req_count;
    ReqResult f = do_req(0, uint32_t(VA_BASE), false);
    check(f.fault && dut->io_fault_code == 6 &&
          dut->io_fault_engine == 0 && outCh[0].req_count == out_before,
          "bad satp mode faults loudly with code 6 and no physical access");
  }

  // Physical bypass after translation must not count requests.
  drive_controls(false, 0, 0, 0);
  {
    const uint64_t req_before = dut->io_stats_requests;
    ReqResult r = do_req(0, 0x2000, false);
    check(!r.fault && r.rdata[0] == 0x11220000u &&
          dut->io_stats_requests == req_before,
          "translation disable returns to physical bypass");
  }

  if (failures != 0) {
    std::fprintf(stderr, "gfx_vm_tb: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("PASS gfx_vm: bypass, translated raster/ROP/assembler, isolation, "
              "remap/flush, precise faults, clear/recovery, code-9/6 rejection\n");
  std::printf("  cycles=%llu requests=%u hits=%u misses=%u walks=%u lines=%u "
              "faults=%u flushAsid=%u flushAll=%u walkerLines=%llu\n",
              (unsigned long long)cycles, dut->io_stats_requests,
              dut->io_stats_tlbHits, dut->io_stats_tlbMisses,
              dut->io_stats_walks, dut->io_stats_walkLines,
              dut->io_stats_faults, dut->io_stats_flushAsid,
              dut->io_stats_flushAll, (unsigned long long)walk_lines);
  delete dut;
  return 0;
}
