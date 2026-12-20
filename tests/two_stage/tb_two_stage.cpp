// Directed Verilator bench for the bounded two-stage Sv39 translator.
//
// Independent line-memory channels service the stage-1 and stage-2 page-table
// walkers. Covers stage-2-disabled pass-through, VA->GPA->HPA translation,
// per-stage TLB/PWC reuse, flush-all / flush-by-ASID / stage-2-only flush,
// stage-1/stage-2 fault attribution (invalid PTE, permission, A/D, range),
// unsupported stage-2 configuration rejection with no memory request, sticky
// fault evidence/clear, and translation counters.
#include "VTwoStageMmu.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr uint64_t MEM_BYTES = 1ull << 20;
static constexpr int MEM_LATENCY = 2;
static constexpr uint64_t PTE_V = 0x001, PTE_R = 0x002, PTE_W = 0x004,
    PTE_X = 0x008, PTE_U = 0x010, PTE_G = 0x020, PTE_A = 0x040, PTE_D = 0x080;
static constexpr uint64_t PTE_RWAD = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;
static constexpr uint64_t PTE_RO = PTE_V | PTE_R | PTE_A | PTE_D;
static constexpr uint64_t PTE_RA = PTE_V | PTE_R | PTE_A;

static constexpr uint64_t VA_BASE = 0x40000000ull;
static constexpr uint64_t R1 = 0x10000, L1_1 = 0x11000, L0_1 = 0x12000;
static constexpr uint64_t R2 = 0x13000, L1_2 = 0x14000, L0_2 = 0x15000;
static constexpr uint64_t GPA_BASE = 0x50000;
static constexpr uint64_t HPA_BASE = 0x40000;
static constexpr uint64_t HPA_NEW = 0x4a000;
// Nested G4.4.3: stage-1 tables live at GPAs 0x60000.. but stage 2 maps
// those GPAs to different HPAs 0x20000.. so PTE fetches must be translated.
static constexpr uint64_t N_R1_GPA = 0x60000, N_L1_GPA = 0x61000,
    N_L0_GPA = 0x62000, N_ALT_L0_GPA = 0x63000;
static constexpr uint64_t N_R1_HPA = 0x20000, N_L1_HPA = 0x21000,
    N_L0_HPA = 0x22000, N_ALT_L0_HPA = 0x23000;

static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VTwoStageMmu *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;

static void check(bool cond, const char *what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    failures++;
  }
}

static uint32_t get_word(uint64_t addr) {
  if (addr + 4 > MEM_BYTES) return 0;
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) v |= uint32_t(mem[addr + i]) << (8 * i);
  return v;
}
static void put_word(uint64_t addr, uint32_t v) {
  if (addr + 4 > MEM_BYTES) return;
  for (int i = 0; i < 4; i++) mem[addr + i] = uint8_t((v >> (8 * i)) & 0xff);
}
static void put64(uint64_t addr, uint64_t v) {
  put_word(addr, uint32_t(v));
  put_word(addr + 4, uint32_t(v >> 32));
}
static uint64_t ptr_pte(uint64_t pa) { return ((pa >> 12) << 10) | PTE_V; }
static uint64_t leaf_pte(uint64_t pa, uint64_t flags) {
  return ((pa >> 12) << 10) | flags;
}
static uint64_t make_satp(uint64_t root, uint32_t asid) {
  return (uint64_t(8) << 60) | (uint64_t(asid & 0x1ff) << 44) |
         ((root >> 12) & 0xffffffffffull);
}

struct Channel {
  bool valid = false;
  int delay = 0;
  uint32_t data[16] = {0};
  uint64_t req_count = 0;
  uint64_t last_addr = 0;
  std::vector<uint64_t> req_addrs;
};
static Channel ch1, ch2;

struct RespCap {
  bool fire = false;
  uint64_t paddr = 0, gpa = 0;
  int fault = 0, code = 0, stage = 0;
};

struct StepResult {
  bool req_fire = false;
  RespCap resp;
  bool m1_req = false;
  bool m2_req = false;
};
static StepResult last_step;

// Controls are applied every step.
static uint64_t ctlSatp = 0, ctlS2Satp = 0;
static int ctlEnable = 1, ctlS2Enable = 0, ctlNested = 0;
static int ctlFlush = 0, ctlFlushAsid = 0, ctlS2Flush = 0, ctlFaultClear = 0;
static int ctlFlushAsidVal = 0;

static StepResult step(bool req_valid, uint64_t va = 0, int write = 0,
                       int exec = 0, int user = 0) {
  dut->io_req_valid = req_valid ? 1 : 0;
  dut->io_req_bits_vaddr = va;
  dut->io_req_bits_write = write;
  dut->io_req_bits_exec = exec;
  dut->io_req_bits_user = user;
  dut->io_resp_ready = 1;

  dut->io_satp = ctlSatp;
  dut->io_enable = ctlEnable;
  dut->io_s2Enable = ctlS2Enable;
  dut->io_s2Satp = ctlS2Satp;
  dut->io_nestedEnable = ctlNested ? 1 : 0;
  dut->io_flush = ctlFlush;
  dut->io_flushAsid = ctlFlushAsid;
  dut->io_flushAsidVal = ctlFlushAsidVal & 0x1ff;
  dut->io_s2Flush = ctlS2Flush;
  dut->io_sum = 1;
  dut->io_mxr = 0;
  dut->io_faultClear = ctlFaultClear;

  const bool have1 = ch1.valid && ch1.delay == 0;
  const bool have2 = ch2.valid && ch2.delay == 0;
  dut->io_memS1_req_ready = !ch1.valid;
  dut->io_memS1_resp_valid = have1 ? 1 : 0;
  if (have1)
    for (int i = 0; i < 16; i++) dut->io_memS1_resp_bits_data[i] = ch1.data[i];
  dut->io_memS1_resp_bits_id = 0;
  dut->io_memS1_resp_bits_sectorMask = 0;
  dut->io_memS2_req_ready = !ch2.valid;
  dut->io_memS2_resp_valid = have2 ? 1 : 0;
  if (have2)
    for (int i = 0; i < 16; i++) dut->io_memS2_resp_bits_data[i] = ch2.data[i];
  dut->io_memS2_resp_bits_id = 0;
  dut->io_memS2_resp_bits_sectorMask = 0;

  dut->eval();
  StepResult r;
  r.req_fire = dut->io_req_valid && dut->io_req_ready;
  r.resp.fire = dut->io_resp_valid && dut->io_resp_ready;
  r.resp.paddr = dut->io_resp_bits_paddr;
  r.resp.gpa = dut->io_resp_bits_gpa;
  r.resp.fault = dut->io_resp_bits_fault;
  r.resp.code = dut->io_resp_bits_faultCode;
  r.resp.stage = dut->io_resp_bits_stage;

  const bool m1_fire = dut->io_memS1_req_valid && dut->io_memS1_req_ready;
  const bool m2_fire = dut->io_memS2_req_valid && dut->io_memS2_req_ready;
  const uint64_t a1 = dut->io_memS1_req_bits_addr;
  const uint64_t a2 = dut->io_memS2_req_bits_addr;
  const bool w1 = dut->io_memS1_req_bits_write;
  const bool w2 = dut->io_memS2_req_bits_write;
  r.m1_req = m1_fire;
  r.m2_req = m2_fire;

  const bool m1_resp_fire = have1 && dut->io_memS1_resp_ready;
  const bool m2_resp_fire = have2 && dut->io_memS2_resp_ready;

  dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval();
  cycles++;

  // Controls/pulses are one-cycle unless held by the caller.
  ctlFlush = 0;
  ctlFlushAsid = 0;
  ctlS2Flush = 0;
  ctlFaultClear = 0;

  auto service = [&](Channel &ch, bool resp_fire, bool req_fire,
                     uint64_t addr, bool write) {
    if (resp_fire) {
      ch.valid = false;
    } else if (ch.valid && ch.delay > 0) {
      ch.delay--;
    }
    if (req_fire) {
      if (ch.valid) {
        std::fprintf(stderr, "tb_two_stage: overlapping memory request\n");
        std::exit(2);
      }
      if (write || (addr & 63) != 0 || addr >= MEM_BYTES) {
        std::fprintf(stderr, "tb_two_stage: bad walker request 0x%llx\n",
                     (unsigned long long)addr);
        std::exit(2);
      }
      ch.last_addr = addr;
      ch.req_count++;
      ch.req_addrs.push_back(addr);
      for (int i = 0; i < 16; i++) ch.data[i] = get_word(addr + 4 * i);
      ch.valid = true;
      ch.delay = MEM_LATENCY;
    }
  };
  service(ch1, m1_resp_fire, m1_fire, a1, w1);
  service(ch2, m2_resp_fire, m2_fire, a2, w2);
  last_step = r;
  return r;
}

struct ReqResult {
  bool fault = false;
  uint64_t paddr = 0, gpa = 0;
  int code = 0, stage = 0;
  uint64_t cycles = 0;
  bool m1_any = false, m2_any = false;
};

static ReqResult do_req(uint64_t va, int write = 0, int exec = 0,
                        int user = 0, int guard = 10000) {
  ReqResult r;
  bool accepted = false;
  const uint64_t t0 = cycles;
  while (!accepted) {
    StepResult s = step(true, va, write, exec, user);
    if (s.m1_req) r.m1_any = true;
    if (s.m2_req) r.m2_any = true;
    if (s.resp.fire) {
      r.fault = s.resp.fault;
      r.paddr = s.resp.paddr;
      r.gpa = s.resp.gpa;
      r.code = s.resp.code;
      r.stage = s.resp.stage;
      r.cycles = cycles - t0;
      return r;
    }
    if (s.req_fire) accepted = true;
    if (--guard <= 0) {
      std::fprintf(stderr, "tb_two_stage: request accept timeout\n");
      std::exit(3);
    }
  }
  while (--guard > 0) {
    StepResult s = step(false);
    if (s.m1_req) r.m1_any = true;
    if (s.m2_req) r.m2_any = true;
    if (s.resp.fire) {
      r.fault = s.resp.fault;
      r.paddr = s.resp.paddr;
      r.gpa = s.resp.gpa;
      r.code = s.resp.code;
      r.stage = s.resp.stage;
      r.cycles = cycles - t0;
      return r;
    }
  }
  std::fprintf(stderr, "tb_two_stage: response timeout\n");
  std::exit(3);
}

static void pulse_flush() { ctlFlush = 1; step(false); }
static void pulse_flush_asid(int a) {
  ctlFlushAsid = 1; ctlFlushAsidVal = a & 0x1ff; step(false);
}
static void pulse_s2flush() { ctlS2Flush = 1; step(false); }
static void pulse_fault_clear() { ctlFaultClear = 1; step(false); }

static void reset_dut() {
  ctlSatp = make_satp(R1, 1);
  ctlS2Satp = make_satp(R2, 2);
  ctlEnable = 1;
  ctlS2Enable = 0;
  ctlNested = 0;
  ctlFlush = ctlFlushAsid = ctlS2Flush = ctlFaultClear = 0;
  ctlFlushAsidVal = 0;
  dut->reset = 1;
  for (int i = 0; i < 4; i++) {
    step(false);
  }
  dut->reset = 0;
  step(false);
  ch1 = Channel();
  ch2 = Channel();
  cycles = 0;
}

static void build_tables() {
  // Stage 1 root: VA 0x4000_0000 + page 0..9 -> GPA 0x5000 + page.
  put64(R1 + 8 * 1, ptr_pte(L1_1));
  put64(L1_1 + 8 * 0, ptr_pte(L0_1));
  for (int i = 0; i < 10; i++) {
    uint64_t gpa = GPA_BASE + uint64_t(i) * 0x1000;
    if (i == 7) gpa |= (1ull << 39);        // GPA bit 39 out of stage-2 range
    uint64_t flags = PTE_RWAD;
    if (i == 2) flags = PTE_RO;             // stage-1 write permission fault
    if (i == 4) flags = PTE_V | PTE_R | PTE_W | PTE_D;  // stage-1 A=0
    if (i == 6) flags = 0;                  // stage-1 invalid
    put64(L0_1 + 8 * i, leaf_pte(gpa, flags));
  }
  // Stage 2 root: GPA 0x5000_0 + page 0..9 -> HPA 0x4000_0 + page.
  put64(R2 + 8 * 0, ptr_pte(L1_2));
  put64(L1_2 + 8 * 0, ptr_pte(L0_2));
  for (int i = 0; i < 10; i++) {
    uint64_t hpa = HPA_BASE + uint64_t(i) * 0x1000;
    uint64_t flags = PTE_RWAD;
    if (i == 3) flags = PTE_RO;             // stage-2 write permission fault
    if (i == 5) flags = 0;                  // stage-2 invalid
    if (i == 8) flags = PTE_V | PTE_R | PTE_W | PTE_D;  // stage-2 A=0
    // Stage-2 L0 VPN index for GPA 0x50000+i*0x1000 is 0x50+i (root[1]/l1[0]).
    put64(L0_2 + 8 * (0x50 + i), leaf_pte(hpa, flags));
  }
  for (uint64_t off = 0; off < 0xA000; off += 64)
    put64(HPA_BASE + off, 0x12340000ull + off);

  // Nested stage-1 tables: stored physically at HPAs 0x20000.., addressed by
  // GPAs 0x60000.. through the stage-2 L0 leaves. Stage-2 leaves for these
  // table GPAs are read-only (R=1, W=0, D=0) so a nested write proves PTE
  // fetches are reads on stage 2.
  put64(L0_2 + 8 * 0x60, leaf_pte(N_R1_HPA, PTE_RA));
  put64(L0_2 + 8 * 0x61, leaf_pte(N_L1_HPA, PTE_RA));
  put64(L0_2 + 8 * 0x62, leaf_pte(N_L0_HPA, PTE_RA));
  put64(L0_2 + 8 * 0x63, leaf_pte(N_ALT_L0_HPA, PTE_RA));
  put64(N_R1_HPA + 8 * 1, ptr_pte(N_L1_GPA));
  put64(N_L1_HPA + 8 * 0, ptr_pte(N_L0_GPA));
  // L1 slot 1 points at a table whose GPA has bit 39 set (range rejection).
  put64(N_L1_HPA + 8 * 1, leaf_pte((1ull << 39) | N_L0_GPA, PTE_V));
  for (int i = 0; i < 10; i++) {
    uint64_t gpa = GPA_BASE + uint64_t(i) * 0x1000;
    if (i == 7) gpa |= (1ull << 39);
    uint64_t flags = PTE_RWAD;
    if (i == 2) flags = PTE_RO;
    if (i == 4) flags = PTE_V | PTE_R | PTE_W | PTE_D;  // A=0
    if (i == 6) flags = 0;
    put64(N_L0_HPA + 8 * i, leaf_pte(gpa, flags));
  }
  put64(N_ALT_L0_HPA + 8 * 0,
        leaf_pte(GPA_BASE + 4 * 0x1000, PTE_RWAD));
}

static void set_nested(uint32_t asid, uint64_t s2satp) {
  ctlSatp = make_satp(N_R1_GPA, asid);
  ctlS2Satp = s2satp;
  ctlNested = 1;
  ctlS2Enable = 1;
  ctlEnable = 1;
  pulse_flush();
  ch1.req_addrs.clear();
  ch2.req_addrs.clear();
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VTwoStageMmu;
  build_tables();
  reset_dut();

  // --- Phase 1: stage-2 disabled pass-through (single-stage default).
  ctlS2Enable = 0;
  pulse_flush();
  {
    ReqResult r = do_req(VA_BASE + 0x1000);
    check(!r.fault && r.stage == 0 && r.paddr == GPA_BASE + 0x1000,
          "stage-2 disabled translates VA->GPA only");
    check(r.gpa == GPA_BASE + 0x1000, "stage-2 disabled gpa mirrors stage-1 PA");
    check(!r.m2_any && ch2.req_count == 0,
          "stage-2 disabled issues no stage-2 memory request");
    check(dut->io_stats_requests == 1 && dut->io_stats_translations == 0 &&
          dut->io_stats_stage2TlbHits == 0 && dut->io_stats_stage2TlbMisses == 0 &&
          dut->io_stats_stage2Walks == 0,
          "stage-2 disabled leaves stage-2 counters zero");
    // Repeat hits stage-1 TLB.
    ReqResult h = do_req(VA_BASE + 0x1000);
    check(!h.fault && h.paddr == GPA_BASE + 0x1000 &&
          dut->io_stats_stage1TlbHits > 0,
          "stage-2 disabled repeated request hits stage-1 TLB");
    // Stage-1 fault is attributed to stage 1.
    ReqResult f = do_req(VA_BASE + 6 * 0x1000);
    check(f.fault && f.code == 2 && f.stage == 1 && f.gpa == 0,
          "stage-2 disabled invalid PTE faults at stage 1 code 2");
    check(dut->io_stats_stage1Faults == 1 &&
          dut->io_stats_stage2Faults == 0,
          "stage-1 fault counter increments with stage-2 disabled");
    check(dut->io_stats_lastFault_valid == 1 &&
          dut->io_stats_lastFault_code == 2 &&
          dut->io_stats_lastFault_stage == 1 &&
          dut->io_stats_lastFault_addr == VA_BASE + 6 * 0x1000,
          "stage-1 direct fault latched with stage/address");
    pulse_fault_clear();
  }

  // --- Phase 2: two-stage success, caching, write path and line reads.
  ctlS2Enable = 1;
  ctlS2Satp = make_satp(R2, 2);
  pulse_flush();
  const uint64_t m1_0 = ch1.req_count, m2_0 = ch2.req_count;
  {
    ReqResult r = do_req(VA_BASE + 0 * 0x1000);
    check(!r.fault && r.stage == 0 && r.paddr == HPA_BASE &&
          r.gpa == GPA_BASE,
          "two-stage translation returns HPA and intermediate GPA");
    check(r.m1_any && r.m2_any && ch1.req_count > m1_0 &&
          ch2.req_count > m2_0,
          "two-stage walk reads both stage-1 and stage-2 page tables");
    check(dut->io_stats_translations == 1 &&
          dut->io_stats_stage2TlbMisses == 1 &&
          dut->io_stats_stage2Walks == 1 &&
          dut->io_stats_stage2TlbHits == 0 &&
          dut->io_stats_walkLines == (ch1.req_count + ch2.req_count),
          "two-stage first request counts stage-2 miss/walk/lines");
    const uint64_t tlb_hits = dut->io_stats_stage2TlbHits;
    const uint64_t lines_before = dut->io_stats_walkLines;
    ReqResult h = do_req(VA_BASE + 0 * 0x1000);
    check(!h.fault && h.paddr == HPA_BASE && h.gpa == GPA_BASE &&
          dut->io_stats_stage2TlbHits == tlb_hits + 1 &&
          dut->io_stats_walkLines == lines_before,
          "two-stage repeat hits both TLBs without walk lines");
    check(dut->io_stats_translations == 2,
          "translation success counter increments per request");
    ReqResult w = do_req(VA_BASE + 0 * 0x1000, 1);
    check(!w.fault && w.paddr == HPA_BASE, "two-stage write succeeds");
    ReqResult p = do_req(VA_BASE + 1 * 0x1000);
    check(!p.fault && p.paddr == HPA_BASE + 0x1000 &&
          p.gpa == GPA_BASE + 0x1000,
          "second page translates to its own HPA/GPA");
  }

  // --- Phase 3: precise per-stage fault attribution.
  {
    const uint64_t trans_before = dut->io_stats_translations;
    ReqResult f1 = do_req(VA_BASE + 6 * 0x1000);
    check(f1.fault && f1.code == 2 && f1.stage == 1 && f1.gpa == 0 &&
          dut->io_stats_stage1Faults == 2,
          "stage-1 invalid PTE attributed stage 1");
    ReqResult f2 = do_req(VA_BASE + 5 * 0x1000);
    check(f2.fault && f2.code == 2 && f2.stage == 2 &&
          f2.gpa == GPA_BASE + 5 * 0x1000 &&
          dut->io_stats_stage2Faults == 1,
          "stage-2 invalid PTE attributed stage 2 with GPA");
    ReqResult p1 = do_req(VA_BASE + 2 * 0x1000, 1);
    check(p1.fault && p1.code == 3 && p1.stage == 1,
          "stage-1 read-only leaf rejects write at stage 1 code 3");
    ReqResult p2 = do_req(VA_BASE + 3 * 0x1000, 1);
    check(p2.fault && p2.code == 3 && p2.stage == 2 &&
          p2.gpa == GPA_BASE + 3 * 0x1000 &&
          dut->io_stats_stage2Faults == 2,
          "stage-2 read-only leaf rejects write at stage 2 code 3");
    ReqResult a1 = do_req(VA_BASE + 4 * 0x1000);
    check(a1.fault && a1.code == 7 && a1.stage == 1,
          "stage-1 A=0 faults code 7 stage 1");
    pulse_fault_clear();
    ReqResult a2 = do_req(VA_BASE + 8 * 0x1000);
    check(a2.fault && a2.code == 7 && a2.stage == 2 &&
          a2.gpa == GPA_BASE + 8 * 0x1000 &&
          dut->io_stats_stage2Faults == 3,
          "stage-2 A=0 faults code 7 stage 2");
    check(dut->io_stats_translations == trans_before,
          "faulting requests do not increment translation successes");
    check(dut->io_stats_lastFault_valid == 1 &&
          dut->io_stats_lastFault_code == 7 &&
          dut->io_stats_lastFault_stage == 2 &&
          dut->io_stats_lastFault_gpa == GPA_BASE + 8 * 0x1000 &&
          dut->io_stats_lastFault_addr == VA_BASE + 8 * 0x1000 &&
          dut->io_stats_lastFault_write == 0,
          "sticky two-stage fault record carries stage/GPA/VA/access");
    // Clear retains post-mortem fields.
    const uint64_t save_code = dut->io_stats_lastFault_code;
    const uint64_t save_gpa = dut->io_stats_lastFault_gpa;
    pulse_fault_clear();
    check(dut->io_stats_lastFault_valid == 0 &&
          dut->io_stats_lastFault_code == save_code &&
          dut->io_stats_lastFault_gpa == save_gpa,
          "fault clear drops valid while retaining post-mortem fields");
  }

  // --- Phase 4: GPA range rejection (stage-1 PA bit 39 set).
  {
    const uint64_t m2_before = ch2.req_count;
    ReqResult r = do_req(VA_BASE + 7 * 0x1000);
    check(r.fault && r.code == 11 && r.stage == 2 &&
          (r.gpa & (1ull << 39)) != 0 &&
          ch2.req_count == m2_before &&
          dut->io_stats_rejects == 1,
          "GPA bit39 rejected loudly with code 11 and no stage-2 walk");
  }

  // --- Phase 5: unsupported stage-2 configuration rejection.
  {
    const uint64_t m1_before = ch1.req_count;
    const uint64_t m2_before = ch2.req_count;
    ReqResult bad_mode = do_req(VA_BASE + 0x2000);
    check(!bad_mode.fault, "warm request before config rejection");
    (void)bad_mode;
    (void)m1_before; (void)m2_before;
  }
  {
    ctlS2Satp = (uint64_t(9) << 60) | ((R2 >> 12) & 0xffffffffffull);
    pulse_flush();
    const uint64_t m1_before = ch1.req_count, m2_before = ch2.req_count;
    ReqResult r = do_req(VA_BASE + 0x1000);
    check(r.fault && r.code == 10 && r.stage == 2 && r.paddr == 0 &&
          ch1.req_count == m1_before && ch2.req_count == m2_before &&
          dut->io_stats_rejects == 2,
          "bad stage-2 MODE rejected code 10 with no memory request");
    ctlS2Satp = make_satp(R2, 2) | (uint64_t(1) << 28);
    pulse_flush();
    ReqResult r2 = do_req(VA_BASE + 0x1000);
    check(r2.fault && r2.code == 10 && r2.stage == 2 &&
          ch1.req_count == m1_before && ch2.req_count == m2_before &&
          dut->io_stats_rejects == 3,
          "stage-2 root PPN outside 40-bit PA rejected code 10");
    ctlS2Satp = ((R2 >> 12) & 0xffffffffffull);  // MODE=0 (bare)
    pulse_flush();
    ReqResult r3 = do_req(VA_BASE + 0x1000);
    check(r3.fault && r3.code == 10 && r3.stage == 2 &&
          ch1.req_count == m1_before && ch2.req_count == m2_before &&
          dut->io_stats_rejects == 4,
          "bare stage-2 MODE rejected code 10 (Sv39 required)");
    check(dut->io_stats_lastFault_valid == 1 &&
          dut->io_stats_lastFault_code == 10 &&
          dut->io_stats_lastFault_stage == 2,
          "config rejection latched with stage 2/code 10");
  }

  // --- Phase 6: stage-2-only flush observes remap while stage 1 survives.
  ctlS2Satp = make_satp(R2, 2);
  pulse_flush();
  {
    ReqResult r = do_req(VA_BASE + 9 * 0x1000);
    check(!r.fault && r.paddr == HPA_BASE + 9 * 0x1000,
          "page 9 initial two-stage translation");
    put64(L0_2 + 8 * (0x50 + 9), leaf_pte(HPA_NEW, PTE_RWAD));
    const uint64_t s1h = dut->io_stats_stage1TlbHits;
    const uint64_t s2m = dut->io_stats_stage2TlbMisses;
    const uint64_t fl = dut->io_stats_flushCount;
    pulse_s2flush();
    ReqResult r2 = do_req(VA_BASE + 9 * 0x1000);
    check(!r2.fault && r2.paddr == HPA_NEW &&
          dut->io_stats_stage1TlbHits == s1h + 1 &&
          dut->io_stats_stage2TlbMisses == s2m + 1 &&
          dut->io_stats_flushCount == fl,
          "stage-2-only flush remaps HPA while stage-1 TLB survives");
    // Global flush clears both stages; flush-by-ASID clears matching tags.
    const uint64_t s1h2 = dut->io_stats_stage1TlbHits;
    const uint64_t s2h2 = dut->io_stats_stage2TlbHits;
    pulse_flush();
    ReqResult r3 = do_req(VA_BASE + 9 * 0x1000);
    check(!r3.fault && r3.paddr == HPA_NEW &&
          dut->io_stats_stage1TlbHits == s1h2 &&
          dut->io_stats_stage2TlbHits == s2h2 &&
          dut->io_stats_flushCount == fl + 1,
          "flush-all clears both stage TLBs and counts");
    put64(L0_2 + 8 * (0x50 + 9), leaf_pte(HPA_BASE + 9 * 0x1000, PTE_RWAD));
    pulse_flush_asid(2);
    const uint64_t fa = dut->io_stats_flushAsidCount;
    ReqResult r4 = do_req(VA_BASE + 9 * 0x1000);
    check(!r4.fault && r4.paddr == HPA_BASE + 9 * 0x1000 &&
          fa >= 1 && dut->io_stats_flushAsidCount >= 1,
          "flush-by-ASID remap visible");
  }

  // --- Phase 7: enable=0 bypasses both stages; unsupported atomic not here.
  {
    ctlEnable = 0;
    const uint64_t req_before = dut->io_stats_requests;
    ReqResult r = do_req(VA_BASE + 0x123);
    check(!r.fault && r.paddr == (VA_BASE + 0x123) &&
          dut->io_stats_requests == req_before && !r.m1_any && !r.m2_any,
          "enable=0 bypasses translation and counts no requests");
    ctlEnable = 1;
  }

  // --- Phase 8: nested G4.4.3 stage-1 PTE GPA->HPA translation + caching.
  {
    set_nested(0x21, make_satp(R2, 2));
    const uint64_t m1_0 = ch1.req_count, m2_0 = ch2.req_count;
    const uint64_t lines0 = dut->io_stats_walkLines;
    const uint64_t s2walk0 = dut->io_stats_stage2Walks;
    const uint64_t rej0 = dut->io_stats_rejects;
    ReqResult r = do_req(VA_BASE + 0x0);
    check(!r.fault && r.stage == 0 && r.paddr == HPA_BASE &&
          r.gpa == GPA_BASE,
          "nested VA->GPA->HPA succeeds via translated PTE fetches");
    check(ch1.req_addrs.size() == 3 &&
          ch1.req_addrs[0] == N_R1_HPA &&
          ch1.req_addrs[1] == N_L1_HPA &&
          ch1.req_addrs[2] == N_L0_HPA,
          "nested stage-1 PTE beats read translated HPAs (not GPAs)");
    bool any_gpa = false;
    for (uint64_t a : ch1.req_addrs)
      if (a >= N_R1_GPA && a < N_ALT_L0_GPA + 0x1000) any_gpa = true;
    check(!any_gpa, "nested stage-1 never issues a GPA on memS1");
    check(ch2.req_count > m2_0 &&
          dut->io_stats_stage2Walks == s2walk0 + 4,
          "nested stage-1 table GPAs and data GPA each walk stage 2");
    check(dut->io_stats_walkLines - lines0 ==
          (ch1.req_count - m1_0) + (ch2.req_count - m2_0),
          "nested walk-line count sums memS1 and memS2 beats");
    check(dut->io_stats_rejects == rej0,
          "successful nested walk raised no rejection");

    const uint64_t m1_1 = ch1.req_count, m2_1 = ch2.req_count;
    const uint64_t lines1 = dut->io_stats_walkLines;
    const uint64_t s1hit0 = dut->io_stats_stage1TlbHits;
    const uint64_t s2hit0 = dut->io_stats_stage2TlbHits;
    ReqResult h = do_req(VA_BASE + 0x0);
    check(!h.fault && h.paddr == HPA_BASE && h.gpa == GPA_BASE &&
          dut->io_stats_stage1TlbHits == s1hit0 + 1 &&
          dut->io_stats_stage2TlbHits == s2hit0 + 1 &&
          ch1.req_count == m1_1 && ch2.req_count == m2_1 &&
          dut->io_stats_walkLines == lines1,
          "nested repeat hits both TLB stages with no walk lines");

    const uint64_t m1_2 = ch1.req_count, m2_2 = ch2.req_count;
    const uint64_t s2hit1 = dut->io_stats_stage2TlbHits;
    const uint64_t s2walk1 = dut->io_stats_stage2Walks;
    ch1.req_addrs.clear();
    ReqResult p9 = do_req(VA_BASE + 9 * 0x1000);
    check(!p9.fault && p9.paddr == HPA_BASE + 9 * 0x1000 &&
          p9.gpa == GPA_BASE + 9 * 0x1000,
          "nested second page translates to its GPA/HPA");
    check(ch1.req_count == m1_2 + 1 && ch1.req_addrs.size() == 1 &&
          ch1.req_addrs[0] == N_L0_HPA + 0x40 &&
          dut->io_stats_stage2TlbHits == s2hit1 + 1 &&
          dut->io_stats_stage2Walks == s2walk1 + 1,
          "nested stage-1 PWC reuses root/L1 PTEs and stage-2 TLB hits L0 table GPA");
    (void)m2_2;
  }

  // --- Phase 9: nested PTE fetch reads, fault attribution and negatives.
  {
    set_nested(0x22, make_satp(R2, 2));
    ReqResult w = do_req(VA_BASE, 1);
    check(!w.fault && w.paddr == HPA_BASE && w.gpa == GPA_BASE,
          "nested write fetches stage-1 PTEs as reads (stage-2 D=0 table leaf)");

    const uint64_t sl0 = L0_2 + 8 * 0x62;
    const uint64_t pte_gpa0 = N_L0_GPA;
    // Invalid stage-2 leaf for the stage-1 L0 table GPA.
    put64(sl0, 0);
    set_nested(0x22, make_satp(R2, 2));
    const uint64_t s2f0 = dut->io_stats_stage2Faults;
    const uint64_t rej0 = dut->io_stats_rejects;
    ReqResult f_inv = do_req(VA_BASE);
    check(f_inv.fault && f_inv.code == 2 && f_inv.stage == 2 &&
          f_inv.gpa == pte_gpa0 && f_inv.paddr == 0 &&
          dut->io_stats_stage2Faults == s2f0 + 1 &&
          dut->io_stats_rejects == rej0 &&
          ch1.req_addrs.size() == 2,
          "nested stage-2 PTE fetch invalid leaf -> stage-2 code 2, no L0 beat");
    // A=0 stage-2 leaf for the stage-1 L0 table GPA.
    put64(sl0, leaf_pte(N_L0_HPA, PTE_V | PTE_R));
    set_nested(0x22, make_satp(R2, 2));
    ReqResult f_ad = do_req(VA_BASE);
    check(f_ad.fault && f_ad.code == 7 && f_ad.stage == 2 &&
          f_ad.gpa == pte_gpa0 &&
          dut->io_stats_lastFault_code == 7 &&
          dut->io_stats_lastFault_stage == 2 &&
          dut->io_stats_lastFault_gpa == pte_gpa0 &&
          dut->io_stats_lastFault_addr == VA_BASE,
          "nested stage-2 PTE fetch A=0 -> code 7 with PTE GPA evidence");
    // X-only stage-2 leaf rejects the read PTE fetch.
    put64(sl0, leaf_pte(N_L0_HPA, PTE_V | PTE_X | PTE_A | PTE_D));
    set_nested(0x22, make_satp(R2, 2));
    ReqResult f_perm = do_req(VA_BASE);
    check(f_perm.fault && f_perm.code == 3 && f_perm.stage == 2 &&
          f_perm.gpa == pte_gpa0,
          "nested stage-2 PTE fetch X-only leaf -> code 3 stage 2");
    put64(sl0, leaf_pte(N_L0_HPA, PTE_RA));

    // Stage-1 L1 pointer with bit 39 set rejects the next PTE fetch GPA.
    set_nested(0x22, make_satp(R2, 2));
    const uint64_t rej1 = dut->io_stats_rejects;
    ReqResult f_rng = do_req(VA_BASE + (1ull << 21));
    check(f_rng.fault && f_rng.code == 11 && f_rng.stage == 2 &&
          (f_rng.gpa & (1ull << 39)) != 0 &&
          dut->io_stats_rejects == rej1 + 1 &&
          ch1.req_addrs.size() == 2,
          "nested stage-1 PTE fetch GPA bit39 -> code 11, no fetch beat");

    // Stage-1 vs stage-2 data fault attribution in nested mode.
    set_nested(0x23, make_satp(R2, 2));
    const uint64_t s1f0 = dut->io_stats_stage1Faults;
    const uint64_t s2f1 = dut->io_stats_stage2Faults;
    ReqResult nf1 = do_req(VA_BASE + 6 * 0x1000);
    check(nf1.fault && nf1.code == 2 && nf1.stage == 1 && nf1.gpa == 0,
          "nested stage-1 invalid leaf -> code 2 stage 1");
    ReqResult nf2 = do_req(VA_BASE + 2 * 0x1000, 1);
    check(nf2.fault && nf2.code == 3 && nf2.stage == 1 && nf2.gpa == 0,
          "nested stage-1 RO leaf write -> code 3 stage 1");
    ReqResult nf3 = do_req(VA_BASE + 4 * 0x1000);
    check(nf3.fault && nf3.code == 7 && nf3.stage == 1 && nf3.gpa == 0 &&
          dut->io_stats_stage1Faults == s1f0 + 3,
          "nested stage-1 A=0 -> code 7 stage 1");
    ReqResult nf4 = do_req(VA_BASE + 5 * 0x1000);
    check(nf4.fault && nf4.code == 2 && nf4.stage == 2 &&
          nf4.gpa == GPA_BASE + 5 * 0x1000,
          "nested stage-2 data invalid leaf -> code 2 stage 2");
    ReqResult nf5 = do_req(VA_BASE + 3 * 0x1000, 1);
    check(nf5.fault && nf5.code == 3 && nf5.stage == 2 &&
          nf5.gpa == GPA_BASE + 3 * 0x1000,
          "nested stage-2 data RO write -> code 3 stage 2");
    ReqResult nf6 = do_req(VA_BASE + 8 * 0x1000);
    check(nf6.fault && nf6.code == 7 && nf6.stage == 2 &&
          nf6.gpa == GPA_BASE + 8 * 0x1000 &&
          dut->io_stats_stage2Faults == s2f1 + 3,
          "nested stage-2 data A=0 -> code 7 stage 2");
  }

  // --- Phase 10: nested remap/flush/reload (s2-only and full flush).
  {
    const uint64_t sl0 = L0_2 + 8 * 0x62;
    const uint64_t sdata0 = L0_2 + 8 * 0x50;
    put64(sl0, leaf_pte(N_L0_HPA, PTE_RA));
    put64(sdata0, leaf_pte(HPA_BASE, PTE_RWAD));
    put64(N_L0_HPA + 0, leaf_pte(GPA_BASE, PTE_RWAD));
    set_nested(0x24, make_satp(R2, 2));
    ReqResult r = do_req(VA_BASE);
    check(!r.fault && r.paddr == HPA_BASE && r.gpa == GPA_BASE,
          "nested baseline before remap");
    // Stage-2-only flush: data leaf remap visible while stage-1 TLB survives.
    put64(sdata0, leaf_pte(HPA_NEW, PTE_RWAD));
    const uint64_t m1 = ch1.req_count;
    const uint64_t s1hit = dut->io_stats_stage1TlbHits;
    pulse_s2flush();
    ReqResult r2 = do_req(VA_BASE);
    check(!r2.fault && r2.paddr == HPA_NEW && r2.gpa == GPA_BASE &&
          ch1.req_count == m1 && dut->io_stats_stage1TlbHits == s1hit + 1,
          "nested s2-only flush remaps data HPA while stage-1 TLB survives");
    // Full flush + remap of the stage-1 L0 table GPA to the alternate HPA.
    put64(sdata0, leaf_pte(HPA_BASE, PTE_RWAD));
    put64(sl0, leaf_pte(N_ALT_L0_HPA, PTE_RA));
    ch1.req_addrs.clear();
    pulse_flush();
    ReqResult r3 = do_req(VA_BASE);
    check(!r3.fault && r3.paddr == HPA_BASE + 4 * 0x1000 &&
          r3.gpa == GPA_BASE + 4 * 0x1000,
          "nested full flush reload sees remapped stage-1 table GPA");
    check(ch1.req_addrs.size() == 3 &&
          ch1.req_addrs[0] == N_R1_HPA &&
          ch1.req_addrs[1] == N_L1_HPA &&
          ch1.req_addrs[2] == N_ALT_L0_HPA,
          "nested remap reads translated alternate HPA table page");
  }

  // --- Phase 11: nested in-flight flush epoch/stale protection.
  {
    const uint64_t sl0 = L0_2 + 8 * 0x62;
    put64(sl0, leaf_pte(N_L0_HPA, PTE_RA));
    put64(L0_2 + 8 * 0x50, leaf_pte(HPA_BASE, PTE_RWAD));
    put64(N_L0_HPA + 0, leaf_pte(GPA_BASE, PTE_RWAD));
    set_nested(0x25, make_satp(R2, 2));
    const uint64_t m1_start = ch1.req_count;
    ReqResult old_r;
    bool accepted = false, flushed = false;
    for (int guard = 0; guard < 20000; guard++) {
      StepResult s = step(!accepted, VA_BASE, 0, 0, 0);
      if (s.req_fire) accepted = true;
      if (!flushed && accepted && ch1.req_count >= m1_start + 3) {
        // The third stage-1 PTE line (old L0 leaf) was just latched by the
        // memory channel. Change the PTE and flush both stages before its
        // response returns.
        put64(N_L0_HPA + 0, leaf_pte(GPA_BASE + 4 * 0x1000, PTE_RWAD));
        ctlFlush = 1;
        flushed = true;
      }
      if (s.resp.fire) {
        old_r.fault = s.resp.fault;
        old_r.paddr = s.resp.paddr;
        old_r.gpa = s.resp.gpa;
        old_r.code = s.resp.code;
        old_r.stage = s.resp.stage;
        old_r.cycles = cycles;
        break;
      }
    }
    check(flushed && !old_r.fault && old_r.paddr == HPA_BASE &&
          old_r.gpa == GPA_BASE && old_r.stage == 0,
          "nested in-flight pre-flush walk still returns its old response");
    const uint64_t s1miss = dut->io_stats_stage1TlbMisses;
    ReqResult new_r = do_req(VA_BASE);
    check(!new_r.fault && new_r.paddr == HPA_BASE + 4 * 0x1000 &&
          new_r.gpa == GPA_BASE + 4 * 0x1000 &&
          dut->io_stats_stage1TlbMisses == s1miss + 1,
          "nested flush epoch prevents stale PTE/TLB refill (reload sees new map)");
  }

  // --- Phase 12: nested flush-by-ASID clears both stages.
  {
    put64(N_L0_HPA + 0, leaf_pte(GPA_BASE, PTE_RWAD));
    put64(L0_2 + 8 * 0x50, leaf_pte(HPA_BASE, PTE_RWAD));
    set_nested(0x26, make_satp(R2, 0x26));
    ReqResult r = do_req(VA_BASE);
    check(!r.fault && r.paddr == HPA_BASE && r.gpa == GPA_BASE,
          "nested baseline before flush-by-ASID");
    put64(N_L0_HPA + 0, leaf_pte(GPA_BASE + 4 * 0x1000, PTE_RWAD));
    const uint64_t fa = dut->io_stats_flushAsidCount;
    const uint64_t s1miss = dut->io_stats_stage1TlbMisses;
    pulse_flush_asid(0x26);
    ReqResult r2 = do_req(VA_BASE);
    check(!r2.fault && r2.paddr == HPA_BASE + 4 * 0x1000 &&
          r2.gpa == GPA_BASE + 4 * 0x1000 &&
          dut->io_stats_flushAsidCount == fa + 1 &&
          dut->io_stats_stage1TlbMisses == s1miss + 1,
          "nested flush-by-ASID reloads remapped stage-1 PTE");
    put64(N_L0_HPA + 0, leaf_pte(GPA_BASE, PTE_RWAD));
  }

  // --- Phase 13: nested unsupported-configuration rejection matrix.
  {
    ctlEnable = 1;
    ctlNested = 1;
    ctlS2Enable = 0;
    ctlS2Satp = make_satp(R2, 2);
    const uint64_t m1 = ch1.req_count, m2 = ch2.req_count;
    const uint64_t rej = dut->io_stats_rejects;
    ReqResult rc = do_req(VA_BASE);
    check(rc.fault && rc.code == 12 && rc.stage == 2 && rc.paddr == 0 &&
          ch1.req_count == m1 && ch2.req_count == m2 &&
          dut->io_stats_rejects == rej + 1 &&
          dut->io_stats_lastFault_code == 12 &&
          dut->io_stats_lastFault_stage == 2,
          "nested without stage 2 rejected loudly code 12, no memory request");

    ctlS2Enable = 1;
    const uint64_t rej1 = dut->io_stats_rejects;
    ctlS2Satp = (uint64_t(9) << 60) | ((R2 >> 12) & 0xffffffffffull);
    ReqResult rc2 = do_req(VA_BASE);
    check(rc2.fault && rc2.code == 10 && rc2.stage == 2 &&
          ch1.req_count == m1 && ch2.req_count == m2 &&
          dut->io_stats_rejects == rej1 + 1,
          "nested bad stage-2 MODE rejected code 10, no memory request");
    ctlS2Satp = make_satp(R2, 2) | (uint64_t(1) << 28);
    ReqResult rc3 = do_req(VA_BASE);
    check(rc3.fault && rc3.code == 10 && rc3.stage == 2 &&
          ch1.req_count == m1 && ch2.req_count == m2 &&
          dut->io_stats_rejects == rej1 + 2,
          "nested stage-2 root outside PA rejected code 10");
    ctlS2Satp = ((R2 >> 12) & 0xffffffffffull);  // bare MODE=0
    ReqResult rc4 = do_req(VA_BASE);
    check(rc4.fault && rc4.code == 10 && rc4.stage == 2 &&
          ch1.req_count == m1 && ch2.req_count == m2 &&
          dut->io_stats_rejects == rej1 + 3,
          "nested bare stage-2 MODE rejected code 10");

    ctlEnable = 0;
    ctlNested = 1;
    ctlS2Enable = 0;
    const uint64_t req_before = dut->io_stats_requests;
    ReqResult byp = do_req(VA_BASE + 0x123);
    check(!byp.fault && byp.paddr == VA_BASE + 0x123 &&
          byp.gpa == VA_BASE + 0x123 &&
          dut->io_stats_requests == req_before &&
          ch1.req_count == m1 && ch2.req_count == m2,
          "enable=0 bypasses nested two-stage translation");
    ctlEnable = 1;
    ctlNested = 0;
    ctlS2Enable = 0;
  }

  if (failures != 0) {
    std::fprintf(stderr, "two_stage_mmu_tb: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("PASS two_stage_mmu: disabled pass-through, VA->GPA->HPA, "
              "per-stage fault attribution, flush-all/asid/s2-only, "
              "config/range rejection\n");
  std::printf("  cycles=%llu req=%u s1hit=%u s1miss=%u s1walk=%u "
              "s2hit=%u s2miss=%u s2walk=%u lines=%u trans=%u "
              "s1fault=%u s2fault=%u reject=%u flush=%u flushAsid=%u "
              "s1lines=%llu s2lines=%llu\n",
              (unsigned long long)cycles, dut->io_stats_requests,
              dut->io_stats_stage1TlbHits, dut->io_stats_stage1TlbMisses,
              dut->io_stats_stage1Walks, dut->io_stats_stage2TlbHits,
              dut->io_stats_stage2TlbMisses, dut->io_stats_stage2Walks,
              dut->io_stats_walkLines, dut->io_stats_translations,
              dut->io_stats_stage1Faults, dut->io_stats_stage2Faults,
              dut->io_stats_rejects, dut->io_stats_flushCount,
              dut->io_stats_flushAsidCount,
              (unsigned long long)ch1.req_count,
              (unsigned long long)ch2.req_count);
  delete dut;
  return 0;
}
