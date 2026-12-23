// H2: bounded nested two-stage + 48-bit VA fault/recovery closure bench
// (TwoStageMmuGen -> TwoStageMmu.sv).
//
// Exercises the existing Sv39 two-stage/nested contract with a race/fault
// recovery matrix: 48-bit container non-canonical rejection, per-stage
// permission/privilege/A-D/range/config faults, nested stage-1 PTE GPA->HPA
// fetch attribution, TLB/PWC invalidation, remap/reload and clean reruns.

#include "VTwoStageMmu.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
static constexpr uint64_t GPA_BASE = 0x50000, HPA_BASE = 0x40000;
static constexpr uint64_t HPA_NEW = 0x4a000;
static constexpr uint64_t N_R1_GPA = 0x60000, N_L1_GPA = 0x61000,
    N_L0_GPA = 0x62000, N_ALT_L0_GPA = 0x63000;
static constexpr uint64_t N_R1_HPA = 0x20000, N_L1_HPA = 0x21000,
    N_L0_HPA = 0x22000, N_ALT_L0_HPA = 0x23000;

static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VTwoStageMmu *dut = nullptr;
static uint64_t cycles = 0;
static int failures = 0;
static int checks = 0;

static void check(bool cond, const char *what) {
  checks++;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s (cycle %llu)\n", what,
                 (unsigned long long)cycles);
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
};
static Channel ch1, ch2;

struct RespCap {
  bool fire = false;
  uint64_t paddr = 0, gpa = 0;
  int fault = 0, code = 0, stage = 0;
};
struct StepResult { bool req_fire = false; RespCap resp; bool m1 = false, m2 = false; };

static uint64_t ctlSatp = 0, ctlS2Satp = 0;
static int ctlEnable = 1, ctlS2Enable = 0, ctlNested = 0, ctlSum = 1;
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
  dut->io_sum = ctlSum;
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
  r.m1 = m1_fire;
  r.m2 = m2_fire;
  const bool r1_fire = have1 && dut->io_memS1_resp_ready;
  const bool r2_fire = have2 && dut->io_memS2_resp_ready;
  dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval();
  cycles++;
  ctlFlush = ctlFlushAsid = ctlS2Flush = ctlFaultClear = 0;

  auto service = [&](Channel &ch, bool resp_fire, bool req_fire,
                     uint64_t addr, bool write) {
    if (resp_fire) {
      ch.valid = false;
    } else if (ch.valid && ch.delay > 0) {
      ch.delay--;
    }
    if (req_fire) {
      if (ch.valid) {
        std::fprintf(stderr, "h2: overlapping walker request\n");
        std::exit(2);
      }
      if (write || (addr & 63) != 0 || addr >= MEM_BYTES) {
        std::fprintf(stderr, "h2: bad walker request 0x%llx write=%d\n",
                     (unsigned long long)addr, int(write));
        std::exit(2);
      }
      ch.req_count++;
      for (int i = 0; i < 16; i++) ch.data[i] = get_word(addr + 4 * i);
      ch.valid = true;
      ch.delay = MEM_LATENCY;
    }
  };
  service(ch1, r1_fire, m1_fire, a1, w1);
  service(ch2, r2_fire, m2_fire, a2, w2);
  return r;
}

struct ReqResult {
  bool fault = false, m1 = false, m2 = false;
  uint64_t paddr = 0, gpa = 0;
  int code = 0, stage = 0;
};

static ReqResult do_req(uint64_t va, int write = 0, int exec = 0,
                        int user = 0, int guard = 10000) {
  ReqResult r;
  bool accepted = false;
  while (!accepted) {
    StepResult s = step(true, va, write, exec, user);
    if (s.resp.fire) {
      r.fault = s.resp.fault; r.paddr = s.resp.paddr; r.gpa = s.resp.gpa;
      r.code = s.resp.code; r.stage = s.resp.stage;
      return r;
    }
    if (s.m1) r.m1 = true;
    if (s.m2) r.m2 = true;
    if (s.req_fire) accepted = true;
    if (--guard <= 0) { std::fprintf(stderr, "h2: accept timeout\n"); std::exit(3); }
  }
  while (--guard > 0) {
    StepResult s = step(false);
    if (s.m1) r.m1 = true;
    if (s.m2) r.m2 = true;
    if (s.resp.fire) {
      r.fault = s.resp.fault; r.paddr = s.resp.paddr; r.gpa = s.resp.gpa;
      r.code = s.resp.code; r.stage = s.resp.stage;
      return r;
    }
  }
  std::fprintf(stderr, "h2: response timeout\n");
  std::exit(3);
}
static void pulse_flush() { ctlFlush = 1; step(false); }
static void pulse_flush_asid(int a) { ctlFlushAsid = 1; ctlFlushAsidVal = a; step(false); }
static void pulse_s2flush() { ctlS2Flush = 1; step(false); }
static void pulse_clear() { ctlFaultClear = 1; step(false); }

static void build_tables() {
  put64(R1 + 8 * 1, ptr_pte(L1_1));
  put64(L1_1 + 8 * 0, ptr_pte(L0_1));
  for (int i = 0; i < 12; i++) {
    uint64_t gpa = GPA_BASE + uint64_t(i) * 0x1000;
    if (i == 9) gpa |= (1ull << 39);
    uint64_t flags = PTE_RWAD;
    if (i == 1) flags = PTE_RWAD | PTE_U;
    if (i == 2) flags = PTE_RO;
    if (i == 3) flags = PTE_V | PTE_R | PTE_W | PTE_D;
    if (i == 4) flags = 0;
    if (i == 8 || i == 11) flags = PTE_RWAD | PTE_X;
    put64(L0_1 + 8 * i, leaf_pte(gpa, flags));
  }
  put64(R2 + 8 * 0, ptr_pte(L1_2));
  put64(L1_2 + 8 * 0, ptr_pte(L0_2));
  for (int i = 0; i < 12; i++) {
    uint64_t hpa = (i == 10) ? HPA_NEW : (HPA_BASE + uint64_t(i) * 0x1000);
    uint64_t flags = PTE_RWAD;
    if (i == 5) flags = 0;
    if (i == 6) flags = PTE_RO;
    if (i == 7) flags = PTE_V | PTE_R | PTE_W | PTE_D;
    if (i == 8) flags = PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D;
    put64(L0_2 + 8 * (0x50 + i), leaf_pte(hpa, flags));
  }
  // Nested stage-1 tables addressed via stage-2 table GPAs.
  put64(L0_2 + 8 * 0x60, leaf_pte(N_R1_HPA, PTE_RA));
  put64(L0_2 + 8 * 0x61, leaf_pte(N_L1_HPA, PTE_RA));
  put64(L0_2 + 8 * 0x62, leaf_pte(N_L0_HPA, PTE_RA));
  put64(L0_2 + 8 * 0x63, leaf_pte(N_ALT_L0_HPA, PTE_RA));
  put64(N_R1_HPA + 8 * 1, ptr_pte(N_L1_GPA));
  put64(N_L1_HPA + 8 * 0, ptr_pte(N_L0_GPA));
  // L1 slot1 points at a GPA with bit 39 set (PTE fetch range rejection).
  put64(N_L1_HPA + 8 * 1, leaf_pte((1ull << 39) | N_L0_GPA, PTE_V));
  for (int i = 0; i < 12; i++) {
    uint64_t gpa = GPA_BASE + uint64_t(i) * 0x1000;
    if (i == 9) gpa |= (1ull << 39);
    uint64_t flags = PTE_RWAD;
    if (i == 1) flags = PTE_RO;
    if (i == 2) flags = PTE_V | PTE_R | PTE_W | PTE_D;
    if (i == 3) flags = 0;
    if (i == 4) flags = PTE_RWAD | PTE_U;
    if (i == 8 || i == 11) flags = PTE_RWAD | PTE_X;
    put64(N_L0_HPA + 8 * i, leaf_pte(gpa, flags));
  }
  put64(N_ALT_L0_HPA + 8 * 0, leaf_pte(GPA_BASE + 4 * 0x1000, PTE_RWAD));
}

static void reset_dut() {
  ctlSatp = make_satp(R1, 1);
  ctlS2Satp = make_satp(R2, 2);
  ctlEnable = 1; ctlS2Enable = 0; ctlNested = 0; ctlSum = 1;
  ctlFlush = ctlFlushAsid = ctlS2Flush = ctlFaultClear = 0;
  ctlFlushAsidVal = 0;
  dut->reset = 1;
  for (int i = 0; i < 4; i++) step(false);
  dut->reset = 0;
  step(false);
  ch1 = Channel(); ch2 = Channel();
  cycles = 0;
}
static void set_nested(uint32_t asid, uint64_t s2satp) {
  ctlSatp = make_satp(N_R1_GPA, asid);
  ctlS2Satp = s2satp;
  ctlNested = 1; ctlS2Enable = 1; ctlEnable = 1; ctlSum = 1;
  pulse_flush();
  pulse_clear();
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VTwoStageMmu;
  build_tables();
  reset_dut();

  // 1. 48-bit container rejection and clean rerun recovery.
  ctlS2Enable = 1; ctlS2Satp = make_satp(R2, 2);
  pulse_flush();
  const uint64_t va48_hi = (1ull << 47) | VA_BASE;
  const uint64_t va48_mid = (1ull << 40) | VA_BASE;
  ReqResult r = do_req(va48_hi);
  check(r.fault && r.code == 1 && r.stage == 1 && !r.m1 && !r.m2,
        "48-bit high-half VA rejected noncanonical stage1 code1 no walk");
  check(dut->io_stats_lastFault_valid == 1 &&
        dut->io_stats_lastFault_code == 1 &&
        dut->io_stats_lastFault_stage == 1 &&
        dut->io_stats_lastFault_addr == va48_hi,
        "48-bit fault latched with VA/stage/code");
  pulse_clear();
  r = do_req(va48_mid);
  check(r.fault && r.code == 1 && r.stage == 1,
        "48-bit mid-range VA rejected noncanonical stage1 code1");
  pulse_clear();
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_BASE && r.gpa == GPA_BASE,
        "clean rerun after 48-bit fault succeeds");
  check(dut->io_stats_lastFault_valid == 0,
        "fault clear leaves valid clear after clean rerun");

  // 2. Stage-1 permission/privilege/A-D/canonical/config fault matrix.
  struct Case { uint64_t va; int write, exec, user, code, stage; const char *name; };
  const Case s1cases[] = {
    {VA_BASE + 2 * 0x1000, 1, 0, 0, 3, 1, "s1 RO write"},
    {VA_BASE + 3 * 0x1000, 0, 0, 0, 7, 1, "s1 A=0 read"},
    {VA_BASE + 4 * 0x1000, 0, 0, 0, 2, 1, "s1 invalid PTE"},
    {VA_BASE + 0 * 0x1000, 0, 0, 1, 8, 1, "s1 U page user privilege"},
    {VA_BASE + 0 * 0x1000, 0, 1, 0, 3, 1, "s1 non-X exec permission"},
    {(1ull << 39) | VA_BASE, 0, 0, 0, 1, 1, "s1 noncanonical bit39"},
    {0x0000800000000000ull, 0, 0, 0, 1, 1, "s1 48-bit high-half"},
  };
  for (const auto &c : s1cases) {
    ReqResult x = do_req(c.va, c.write, c.exec, c.user);
    check(x.fault && x.code == c.code && x.stage == c.stage,
          c.name);
    check(dut->io_stats_lastFault_valid == 1 &&
          dut->io_stats_lastFault_code == (uint32_t)c.code &&
          dut->io_stats_lastFault_stage == (uint32_t)c.stage,
          "s1 fault evidence stage/code");
    pulse_clear();
  }
  // Bad stage-1 satp MODE -> code 6 stage 1, no walk.
  const uint64_t goodSatp = ctlSatp;
  ctlSatp = (uint64_t(10) << 60) | ((R1 >> 12) & 0xffffffffffull);
  const uint64_t m1b = ch1.req_count;
  r = do_req(VA_BASE);
  check(r.fault && r.code == 6 && r.stage == 1 && ch1.req_count == m1b,
        "s1 bad satp code6 stage1 no walk");
  ctlSatp = goodSatp;
  pulse_clear();
  // U leaf succeeds for S-mode load/store with SUM=1, faults for SUM=0 load.
  ctlSum = 1;
  r = do_req(VA_BASE + 1 * 0x1000, 1);
  check(!r.fault && r.paddr == HPA_BASE + 0x1000,
        "s1 U leaf S-mode write succeeds with SUM=1");
  ctlSum = 0;
  r = do_req(VA_BASE + 1 * 0x1000);
  check(r.fault && r.code == 8 && r.stage == 1,
        "s1 U leaf S-mode load faults privilege with SUM=0");
  ctlSum = 1;
  pulse_clear();
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_BASE && r.gpa == GPA_BASE,
        "clean rerun after s1 fault matrix");

  // 3. Stage-2 permission/privilege/A-D/invalid/range/config matrix.
  const Case s2cases[] = {
    {VA_BASE + 5 * 0x1000, 0, 0, 0, 2, 2, "s2 invalid PTE"},
    {VA_BASE + 6 * 0x1000, 1, 0, 0, 3, 2, "s2 RO write"},
    {VA_BASE + 7 * 0x1000, 0, 0, 0, 7, 2, "s2 A=0 read"},
    {VA_BASE + 8 * 0x1000, 0, 1, 0, 8, 2, "s2 U page S-mode exec privilege"},
    {VA_BASE + 11 * 0x1000, 0, 1, 0, 3, 2, "s2 missing X exec"},
    {VA_BASE + 9 * 0x1000, 0, 0, 0, 11, 2, "s2 GPA bit39 range"},
  };
  for (const auto &c : s2cases) {
    ReqResult x = do_req(c.va, c.write, c.exec, c.user);
    check(x.fault && x.code == c.code && x.stage == c.stage,
          c.name);
    check(dut->io_stats_lastFault_valid == 1 &&
          dut->io_stats_lastFault_code == (uint32_t)c.code &&
          dut->io_stats_lastFault_stage == (uint32_t)c.stage,
          "s2 fault evidence stage/code");
    pulse_clear();
  }
  // Stage-2 U leaf S-mode load with SUM=1 succeeds.
  r = do_req(VA_BASE + 8 * 0x1000);
  check(!r.fault && r.paddr == HPA_BASE + 8 * 0x1000,
        "s2 U leaf S-mode load succeeds with SUM=1");
  // Stage-2 config rejections: bad mode / root beyond PA / bare MODE=0.
  for (int k = 0; k < 3; k++) {
    if (k == 0) ctlS2Satp = (uint64_t(9) << 60) | ((R2 >> 12) & 0xffffffffffull);
    if (k == 1) ctlS2Satp = make_satp(R2, 2) | (1ull << 28);
    if (k == 2) ctlS2Satp = ((R2 >> 12) & 0xffffffffffull);
    const uint64_t m1 = ch1.req_count, m2 = ch2.req_count;
    r = do_req(VA_BASE);
    check(r.fault && r.code == 10 && r.stage == 2 &&
          ch1.req_count == m1 && ch2.req_count == m2,
          "s2 unsupported config code10 stage2 no memory request");
    pulse_clear();
  }
  ctlS2Satp = make_satp(R2, 2);
  pulse_flush();
  r = do_req(VA_BASE + 10 * 0x1000);
  check(!r.fault && r.paddr == HPA_NEW &&
        r.gpa == GPA_BASE + 10 * 0x1000,
        "clean rerun after s2 fault matrix");

  // 4. Nested stage-1 PTE GPA->HPA fetch translation, fault attribution,
  // invalidation/remap and clean rerun.
  set_nested(0x31, make_satp(R2, 2));
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_BASE && r.gpa == GPA_BASE,
        "nested baseline VA->GPA->HPA succeeds");
  // 48-bit container rejection in nested mode and clean rerun.
  r = do_req(va48_hi);
  check(r.fault && r.code == 1 && r.stage == 1,
        "nested 48-bit high VA rejects noncanonical stage1 code1");
  pulse_clear();
  // Nested data-path per-stage fault attribution matrix.
  struct NCase { int page; int write, exec; int code, stage; const char *name; };
  const NCase nc[] = {
    {1, 1, 0, 3, 1, "nested s1 RO write code3"},
    {2, 0, 0, 7, 1, "nested s1 A=0 read code7"},
    {3, 0, 0, 2, 1, "nested s1 invalid PTE code2"},
    {5, 0, 0, 2, 2, "nested s2 invalid PTE code2"},
    {6, 1, 0, 3, 2, "nested s2 RO write code3"},
    {7, 0, 0, 7, 2, "nested s2 A=0 read code7"},
    {8, 0, 1, 8, 2, "nested s2 U exec privilege code8"},
    {9, 0, 0, 11, 2, "nested s2 data GPA bit39 range code11"},
  };
  for (const auto &c : nc) {
    ReqResult x = do_req(VA_BASE + (uint64_t)c.page * 0x1000,
                         c.write, c.exec);
    check(x.fault && x.code == c.code && x.stage == c.stage, c.name);
    pulse_clear();
  }
  r = do_req(VA_BASE + 4 * 0x1000);
  check(!r.fault && r.paddr == HPA_BASE + 4 * 0x1000 &&
        r.gpa == GPA_BASE + 4 * 0x1000,
        "nested s1 U leaf S-mode load succeeds with SUM=1");
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_BASE && r.gpa == GPA_BASE,
        "nested clean rerun after data fault matrix");
  // Stage2-only flush remaps data HPA, stage1 TLB survives.
  put64(L0_2 + 8 * (0x50 + 0), leaf_pte(HPA_NEW, PTE_RWAD));
  const uint64_t s1h = dut->io_stats_stage1TlbHits;
  pulse_s2flush();
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_NEW &&
        dut->io_stats_stage1TlbHits == s1h + 1,
        "nested s2-only flush remaps HPA with stage1 TLB hit");
  put64(L0_2 + 8 * (0x50 + 0), leaf_pte(HPA_BASE, PTE_RWAD));
  pulse_s2flush();

  // Nested PTE fetch faults attributed to stage 2 with PTE GPA evidence.
  const uint64_t sl0 = L0_2 + 8 * 0x62;
  struct NpCase { uint64_t pte; int code; const char *name; };
  const NpCase npc[] = {
    {0, 2, "nested stage2 PTE invalid leaf code2"},
    {leaf_pte(N_L0_HPA, PTE_V | PTE_R), 7, "nested stage2 PTE A=0 code7"},
    {leaf_pte(N_L0_HPA, PTE_V | PTE_X | PTE_A | PTE_D), 3,
     "nested stage2 PTE X-only read code3"},
    {leaf_pte(N_L0_HPA, 0), 2, "nested stage2 PTE non-valid code2"},
  };
  for (const auto &c : npc) {
    put64(sl0, c.pte);
    set_nested(0x32, make_satp(R2, 2));
    ReqResult x = do_req(VA_BASE);
    check(x.fault && x.code == c.code && x.stage == 2 &&
          x.gpa == N_L0_GPA && x.paddr == 0,
          c.name);
    check(dut->io_stats_lastFault_gpa == N_L0_GPA &&
          dut->io_stats_lastFault_stage == 2,
          "nested PTE fetch GPA evidence");
    pulse_clear();
  }
  // Restore table mapping and prove clean rerun after all PTE faults.
  put64(sl0, leaf_pte(N_L0_HPA, PTE_RA));
  set_nested(0x33, make_satp(R2, 2));
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_BASE && r.gpa == GPA_BASE,
        "nested clean rerun after PTE fetch fault matrix");
  // Nested PTE fetch range rejection from stage-1 L1 pointer bit39.
  const uint64_t rej0 = dut->io_stats_rejects;
  r = do_req(VA_BASE + (1ull << 21));
  check(r.fault && r.code == 11 && r.stage == 2 &&
        dut->io_stats_rejects == rej0 + 1,
        "nested PTE fetch GPA bit39 range code11");
  pulse_clear();
  // Nested-without-stage2 and bad config rejection matrix.
  ctlNested = 1; ctlS2Enable = 0;
  const uint64_t m1 = ch1.req_count, m2 = ch2.req_count;
  r = do_req(VA_BASE);
  check(r.fault && r.code == 12 && r.stage == 2 &&
        ch1.req_count == m1 && ch2.req_count == m2,
        "nested without stage2 code12 no memory request");
  pulse_clear();
  ctlNested = 1; ctlS2Enable = 1;
  ctlS2Satp = (uint64_t(9) << 60) | ((R2 >> 12) & 0xffffffffffull);
  r = do_req(VA_BASE);
  check(r.fault && r.code == 10 && r.stage == 2 &&
        ch1.req_count == m1 && ch2.req_count == m2,
        "nested bad stage2 config code10 no memory request");
  pulse_clear();

  // 5. Alternate stage-1 L0 table mapping + full flush + clean rerun.
  put64(sl0, leaf_pte(N_ALT_L0_HPA, PTE_RA));
  put64(L0_2 + 8 * (0x50 + 0), leaf_pte(HPA_BASE, PTE_RWAD));
  set_nested(0x34, make_satp(R2, 0x34));
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_BASE + 4 * 0x1000 &&
        r.gpa == GPA_BASE + 4 * 0x1000,
        "nested alternate L0 HPA remap seen after full flush");
  // Flush-by-ASID invalidates both nested stages and reloads new leaf.
  put64(N_L0_HPA + 0, leaf_pte(GPA_BASE + 4 * 0x1000, PTE_RWAD));
  const uint64_t fa = dut->io_stats_flushAsidCount;
  pulse_flush_asid(0x34);
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_BASE + 4 * 0x1000 &&
        r.gpa == GPA_BASE + 4 * 0x1000 &&
        dut->io_stats_flushAsidCount == fa + 1,
        "nested flush-by-ASID reloads remapped stage1 leaf");
  put64(sl0, leaf_pte(N_L0_HPA, PTE_RA));
  put64(N_L0_HPA + 0, leaf_pte(GPA_BASE, PTE_RWAD));
  pulse_flush();
  r = do_req(VA_BASE);
  check(!r.fault && r.paddr == HPA_BASE && r.gpa == GPA_BASE,
        "nested final clean rerun after invalidation matrix");

  // Final counter sanity.
  check(dut->io_stats_requests > 0 &&
        dut->io_stats_stage1Faults > 0 &&
        dut->io_stats_stage2Faults > 0 &&
        dut->io_stats_rejects > 0 &&
        dut->io_stats_translations > 0,
        "nested matrix counters populated");

  if (failures == 0) {
    std::printf("PASS h2_two_stage_race: checks=%d cycles=%llu req=%u "
                "trans=%u s1fault=%u s2fault=%u rejects=%u flush=%u "
                "flushAsid=%u\n", checks, (unsigned long long)cycles,
                dut->io_stats_requests, dut->io_stats_translations,
                dut->io_stats_stage1Faults, dut->io_stats_stage2Faults,
                dut->io_stats_rejects, dut->io_stats_flushCount,
                dut->io_stats_flushAsidCount);
  } else {
    std::fprintf(stderr, "h2_two_stage_race: %d failure(s)\n", failures);
  }
  delete dut;
  return failures == 0 ? 0 : 1;
}
