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

static constexpr uint64_t VA_BASE = 0x40000000ull;
static constexpr uint64_t R1 = 0x10000, L1_1 = 0x11000, L0_1 = 0x12000;
static constexpr uint64_t R2 = 0x13000, L1_2 = 0x14000, L0_2 = 0x15000;
static constexpr uint64_t GPA_BASE = 0x50000;
static constexpr uint64_t HPA_BASE = 0x40000;
static constexpr uint64_t HPA_NEW = 0x4a000;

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
static int ctlEnable = 1, ctlS2Enable = 0;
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
