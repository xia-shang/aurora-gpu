// Standalone Verilator bench for the G6.6q.4b opt-in MMU-translated texture
// address path in TextureUnit.  A small C++ memory/Fault-injectable MMU
// responder verifies descriptor-extension validation, descriptor-provided
// satp/ASID/VMID propagation, translated line fetches, fault attribution and
// recovery, and exact RGBA8 TEX/TLD/TXL outputs.
#include "VTextureUnit.h"
#include "verilated.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <vector>

static VTextureUnit *dut = nullptr;
static uint32_t *uregs[32];
static uint32_t *vregs[32];
static uint32_t *lregs[32];
static uint32_t *rregs[32];
static uint32_t *gregs[32];
static uint32_t *bregs[32];
static uint32_t *aregs[32];
static uint32_t *zregs[32];
static uint32_t *dregs[32];
static uint32_t *drcregs[32];
static uint32_t *gxuregs[32];
static uint32_t *gxvregs[32];
static uint32_t *gyuregs[32];
static uint32_t *gyvregs[32];
static uint32_t *dxwregs[32];
static uint32_t *dywregs[32];
static uint32_t *layregs[32];
#define PTRS(name, field) do { \
  name[0] = &dut->io_##field##_0; name[1] = &dut->io_##field##_1; \
  name[2] = &dut->io_##field##_2; name[3] = &dut->io_##field##_3; \
  name[4] = &dut->io_##field##_4; name[5] = &dut->io_##field##_5; \
  name[6] = &dut->io_##field##_6; name[7] = &dut->io_##field##_7; \
  name[8] = &dut->io_##field##_8; name[9] = &dut->io_##field##_9; \
  name[10] = &dut->io_##field##_10; name[11] = &dut->io_##field##_11; \
  name[12] = &dut->io_##field##_12; name[13] = &dut->io_##field##_13; \
  name[14] = &dut->io_##field##_14; name[15] = &dut->io_##field##_15; \
  name[16] = &dut->io_##field##_16; name[17] = &dut->io_##field##_17; \
  name[18] = &dut->io_##field##_18; name[19] = &dut->io_##field##_19; \
  name[20] = &dut->io_##field##_20; name[21] = &dut->io_##field##_21; \
  name[22] = &dut->io_##field##_22; name[23] = &dut->io_##field##_23; \
  name[24] = &dut->io_##field##_24; name[25] = &dut->io_##field##_25; \
  name[26] = &dut->io_##field##_26; name[27] = &dut->io_##field##_27; \
  name[28] = &dut->io_##field##_28; name[29] = &dut->io_##field##_29; \
  name[30] = &dut->io_##field##_30; name[31] = &dut->io_##field##_31; \
} while (0)
static void initPointers() {
  PTRS(uregs, req_bits_u); PTRS(vregs, req_bits_v); PTRS(lregs, req_bits_lod);
  PTRS(rregs, resp_bits_r); PTRS(gregs, resp_bits_g);
  PTRS(bregs, resp_bits_b); PTRS(aregs, resp_bits_a);
  PTRS(zregs, req_bits_z); PTRS(dregs, req_bits_dref);
  PTRS(drcregs, req_bits_drefRc);
  PTRS(gxuregs, req_bits_dxu); PTRS(gxvregs, req_bits_dxv);
  PTRS(gyuregs, req_bits_dyu); PTRS(gyvregs, req_bits_dyv);
  PTRS(dxwregs, req_bits_dxw); PTRS(dywregs, req_bits_dyw);
  PTRS(layregs, req_bits_layer);
}
static uint64_t cycles = 0;
static int failures = 0;
static constexpr uint64_t MEM_BYTES = 1u << 20;
static std::vector<uint8_t> mem(MEM_BYTES, 0);

static void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failures++;
}
static uint64_t f64(uint64_t v) { return v; }
static uint32_t f32(float x) {
  uint32_t v;
  std::memcpy(&v, &x, 4);
  return v;
}
static void put32(uint64_t a, uint32_t v) {
  for (int i = 0; i < 4; i++) mem[a + i] = uint8_t(v >> (8 * i));
}
static void put64(uint64_t a, uint64_t v) {
  for (int i = 0; i < 8; i++) mem[a + i] = uint8_t(v >> (8 * i));
}
static uint32_t get32(uint64_t a) {
  return uint32_t(mem[a]) | (uint32_t(mem[a + 1]) << 8) |
         (uint32_t(mem[a + 2]) << 16) | (uint32_t(mem[a + 3]) << 24);
}
static uint64_t get64(uint64_t a) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++) v |= uint64_t(mem[a + i]) << (8 * i);
  return v;
}

struct Desc {
  uint64_t base = 0;
  uint32_t width = 8, height = 8, pitch = 32;
  uint32_t filt = 0, wu = 1, wv = 1, fmt = 0;
  uint32_t mip_count = 2, mip_stride = 0, flags = 0, layer = 0;
  uint32_t ext[4] = {0, 0, 0, 0};
};
static void writeDesc(uint64_t addr, const Desc &d) {
  put64(addr + 0, d.base);
  put32(addr + 8, d.width);
  put32(addr + 12, d.height);
  put32(addr + 16, d.pitch);
  put32(addr + 20, d.filt);
  put32(addr + 24, d.wu);
  put32(addr + 28, d.wv);
  put32(addr + 32, d.fmt);
  put32(addr + 36, (d.mip_count & 0xffffu) | (d.layer << 16));
  put32(addr + 40, d.mip_stride);
  put32(addr + 44, d.flags);
  for (int i = 0; i < 4; i++) put32(addr + 48 + 4 * i, d.ext[i]);
}
static void fillLadder(uint64_t page, uint64_t off, int seed) {
  for (int y = 0; y < 8; y++)
    for (int x = 0; x < 8; x++) {
      uint64_t p = page + off + y * 32 + x * 4;
      mem[p + 0] = uint8_t(seed + x * 29 + y * 17);
      mem[p + 1] = uint8_t(seed * 3 + 190 - x * 7 - y * 11);
      mem[p + 2] = uint8_t(seed * 5 + 40 + x * 19 + y * 23);
      mem[p + 3] = uint8_t(255 - seed - x * 3 - y * 5);
    }
  for (int y = 0; y < 4; y++)
    for (int x = 0; x < 4; x++) {
      uint64_t p = page + off + 256 + y * 16 + x * 4;
      mem[p + 0] = uint8_t(seed * 7 + 80 + x * 41 + y * 13);
      mem[p + 1] = uint8_t(seed + 130 - x * 9 - y * 5);
      mem[p + 2] = uint8_t(seed * 11 + 20 + x * 31 + y * 37);
      mem[p + 3] = uint8_t(230 - seed * 2 - x * 7 - y * 3);
    }
}

static bool mmu_fault_mode = false;
static int mmu_fault_code = 2;
static uint64_t mmu_requests = 0;
static uint64_t mmu_last_satp = 0;
static uint8_t mmu_last_vmid = 0;
static bool mmu_last_enable = false;
static uint64_t mmu_last_vaddr = 0;
static bool mmu_req_seen = false;
static bool mmu_pending = false;
static int mmu_delay = 0;
static uint64_t mmu_pa = 0;
static int mmu_rcode = 0;

struct PendingMem { uint64_t line; int delay; };
static std::deque<PendingMem> mem_pending;
static bool mem_resp_valid = false;
static uint64_t mem_resp_line = 0;
static uint64_t mem_reads = 0;

static void fillMemResp() {
  uint64_t base = mem_resp_line & ~63ull;
  for (int i = 0; i < 16; i++) {
    dut->io_mem_resp_bits_data[i] = (base + 4ull * i + 4 <= MEM_BYTES)
        ? get32(base + 4ull * i) : 0;
  }
}

static void driveIdle() {
  dut->io_mem_resp_valid = mem_resp_valid ? 1 : 0;
  if (mem_resp_valid) fillMemResp();
  dut->io_mem_resp_bits_id = 0;
  dut->io_mmuResp_valid = 0;
  dut->io_mmuResp_bits_paddr = 0;
  dut->io_mmuResp_bits_fault = 0;
  dut->io_mmuResp_bits_faultCode = 0;
}

static void step() {
  // Combinational inputs for the current cycle.
  driveIdle();
  dut->io_mem_req_ready = mem_pending.empty() ? 1 : 0;
  dut->io_mmuReq_ready = !mmu_pending;
  if (mmu_pending && mmu_delay == 0) {
    dut->io_mmuResp_valid = 1;
    dut->io_mmuResp_bits_paddr = mmu_pa;
    dut->io_mmuResp_bits_fault = mmu_rcode ? 1 : 0;
    dut->io_mmuResp_bits_faultCode = mmu_rcode;
  }
  dut->eval();
  bool mem_req_fire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  uint64_t mem_req_addr = dut->io_mem_req_bits_addr;
  bool mem_resp_fire = dut->io_mem_resp_valid && dut->io_mem_resp_ready;
  bool mmu_req_fire = dut->io_mmuReq_valid && dut->io_mmuReq_ready;
  bool mmu_resp_fire = dut->io_mmuResp_valid && dut->io_mmuResp_ready;
  uint64_t vaddr = dut->io_mmuReq_bits_vaddr;
  uint64_t satp = dut->io_mmuReq_bits_satp;
  bool en = dut->io_mmuReq_bits_enable;
  uint8_t vmid = dut->io_mmuReq_bits_vmid;
  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  cycles++;
  if (mem_resp_fire) mem_resp_valid = false;
  if (mmu_resp_fire) mmu_pending = false;
  if (mmu_pending && mmu_delay > 0) mmu_delay--;
  if (mem_req_fire) {
    mem_pending.push_back({mem_req_addr, 2});
    mem_reads++;
  }
  if (!mem_resp_valid && !mem_pending.empty() && mem_pending.front().delay == 0) {
    mem_resp_line = mem_pending.front().line;
    mem_pending.pop_front();
    mem_resp_valid = true;
  } else {
    for (auto &p : mem_pending) if (p.delay > 0) p.delay--;
  }
  if (mmu_req_fire) {
    mmu_req_seen = true;
    mmu_requests++;
    mmu_last_satp = satp;
    mmu_last_vmid = vmid;
    mmu_last_enable = en;
    mmu_last_vaddr = vaddr;
    mmu_pending = true;
    mmu_delay = 2;
    mmu_rcode = 0;
    if (mmu_fault_mode) {
      mmu_rcode = mmu_fault_code;
      mmu_pa = 0;
    } else {
      uint64_t root = satp & ((1ull << 28) - 1);
      uint64_t root_pa = root << 12;
      uint64_t page_pa = (root_pa == 0x6000) ? 0x20000 :
                         (root_pa == 0x9000) ? 0x21000 : 0x22000;
      mmu_pa = page_pa | (vaddr & 0xfffull);
    }
  }
}

static void pulseInvalidate() {
  dut->io_req_valid = 0;
  dut->io_invalidate = 1;
  step();
  dut->io_invalidate = 0;
  step();
}

struct Result {
  bool fault = false;
  uint8_t code = 0;
  uint32_t r[32]{}, g[32]{}, b[32]{}, a[32]{};
};
static Result runReq(uint64_t descAddr, bool tld, bool txl,
                     const uint32_t u[32], const uint32_t v[32],
                     const uint32_t lod[32], uint32_t mask = 0xffffffffu) {
  Result res;
  // A real launch invalidates the texture cache; the bench patches the
  // backing memory directly, so drop cached descriptor/texel lines first.
  pulseInvalidate();
  dut->io_req_valid = 1;
  dut->io_req_bits_tld = tld;
  dut->io_req_bits_txl = txl;
  dut->io_req_bits_grad = 0;
  dut->io_req_bits_cubeGrad = 0;
  dut->io_req_bits_descAddr = descAddr;
  dut->io_req_bits_laneMask = mask;
  for (int l = 0; l < 32; l++) {
    *uregs[l] = u[l]; *vregs[l] = v[l]; *lregs[l] = lod[l];
    *zregs[l] = 0; *dregs[l] = 0; *drcregs[l] = 0;
    *gxuregs[l] = 0; *gxvregs[l] = 0; *gyuregs[l] = 0; *gyvregs[l] = 0;
    *dxwregs[l] = 0; *dywregs[l] = 0; *layregs[l] = 0;
  }
  dut->io_resp_ready = 0;
  uint64_t guard = 0;
  driveIdle();
  dut->eval();
  while (!dut->io_req_ready) {
    step();
    if (++guard > 200000) { std::fprintf(stderr, "req accept timeout\n"); std::exit(3); }
  }
  step();
  dut->io_req_valid = 0;
  dut->io_resp_ready = 1;
  guard = 0;
  for (;;) {
    driveIdle();
    dut->eval();
    if (dut->io_resp_valid) {
      res.fault = dut->io_resp_bits_fault;
      res.code = dut->io_resp_bits_faultCode;
      for (int l = 0; l < 32; l++) {
        res.r[l] = *rregs[l];
        res.g[l] = *gregs[l];
        res.b[l] = *bregs[l];
        res.a[l] = *aregs[l];
      }
      step();
      break;
    }
    step();
    if (++guard > 500000) { std::fprintf(stderr, "response timeout\n"); std::exit(3); }
  }
  return res;
}

static void resetDut() {
  dut->reset = 1;
  dut->clock = 0;
  dut->io_req_valid = 0;
  dut->io_resp_ready = 1;
  dut->io_invalidate = 0;
  dut->io_perfClear = 0;
  dut->io_mem_req_ready = 1;
  dut->io_mem_resp_valid = 0;
  dut->io_mmuResp_valid = 0;
  dut->io_mmuCtl_enable = 1;
  dut->io_mmuCtl_faultClear = 0;
  dut->io_mmuFlush = 0;
  for (int i = 0; i < 5; i++) step();
  dut->reset = 0;
  step();
  mem_pending.clear();
  mem_resp_valid = false;
  mmu_pending = false;
  mmu_requests = 0;
  mmu_req_seen = false;
  mem_reads = 0;
}

static void pulseCtlClear() {
  dut->io_mmuCtl_faultClear = 1;
  step();
  dut->io_mmuCtl_faultClear = 0;
  step();
}

static std::array<uint8_t, 4> texelAt(uint64_t pa, uint64_t off,
                                      uint32_t x, uint32_t y) {
  uint64_t p = pa + off + y * 32 + x * 4;
  return {mem[p], mem[p + 1], mem[p + 2], mem[p + 3]};
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  dut = new VTextureUnit;
  initPointers();
  fillLadder(0x20000, 0x40, 0x21);
  fillLadder(0x21000, 0x40, 0x63);
  fillLadder(0x2800, 0x0, 0x21);

  uint32_t u[32], v[32], lod[32];
  for (int l = 0; l < 32; l++) {
    u[l] = f32(((l % 8) / 8.0f) + ((l % 4 == 1) ? 1.0f : 0.0f));
    v[l] = f32(((l * 3 % 8) / 8.0f) - ((l % 7 == 2) ? 1.0f : 0.0f));
    lod[l] = (l % 2 == 0) ? f32(1.0f) : f32(0.0f);
  }

  resetDut();
  // Physical mode 0 descriptor (all-zero extension) at physical base 0x2800.
  Desc phys;
  phys.base = 0x2800;
  writeDesc(0x1000, phys);
  Result pr = runReq(0x1000, false, false, u, v, lod);
  std::array<uint8_t, 4> want0 = texelAt(0x2800, 0, 0, 0);
  uint32_t bits0 = f32(want0[0] / 255.0f);
  check(!pr.fault && pr.r[0] == bits0, "physical mode0 TEX lane0 exact");
  check(mmu_requests == 0, "physical mode0 issues no MMU requests");

  // Translated mode 1 descriptor: root 0x6000, ASID 0x2a, VMID 0x17.
  Desc td;
  td.base = 0x400040;
  td.ext[0] = (0x6000u >> 12);
  td.ext[1] = (0x2Au | (0x17u << 9) | (1u << 17));
  td.ext[2] = 0x5445584Du;
  td.ext[3] = 0;
  writeDesc(0x1000, td);
  mmu_requests = 0;
  mmu_req_seen = false;
  Result tr = runReq(0x1000, false, false, u, v, lod);
  check(!tr.fault && tr.r[0] == bits0, "mode1 translated TEX lane0 exact");
  check(mmu_req_seen && mmu_requests > 0, "mode1 issues texture MMU requests");
  uint64_t wantSatp = (uint64_t(8) << 60) | (uint64_t(0x2A) << 44) | 0x6ull;
  check(mmu_last_satp == wantSatp, "descriptor satp root/ASID propagated");
  check(mmu_last_vmid == 0x17 && mmu_last_enable, "descriptor VMID/enable propagated");
  check(dut->io_mmuStats_requests == mmu_requests &&
        dut->io_mmuStats_mapped == mmu_requests &&
        dut->io_mmuStats_faults == 0 && dut->io_mmuStats_rejects == 0,
        "texture MMU stats requests==mapped, no faults/rejects");

  // TXL explicit LOD 1 uses mip1 offset 256.
  Result tx = runReq(0x1000, false, true, u, v, lod);
  std::array<uint8_t, 4> want1 = texelAt(0x20000, 0x40 + 256, 0, 0);
  uint32_t bits1 = f32(want1[0] / 255.0f);
  check(!tx.fault && tx.r[0] == bits1, "mode1 TXL explicit mip1 lane0 exact");

  // TLD integer fetch.
  uint32_t txv[32], tyv[32];
  for (int l = 0; l < 32; l++) { txv[l] = 7; tyv[l] = 7; }
  Result tld = runReq(0x1000, true, false, txv, tyv, lod);
  std::array<uint8_t, 4> wantT = texelAt(0x20000, 0x40, 7, 7);
  uint32_t bitsT = f32(wantT[0] / 255.0f);
  check(!tld.fault && tld.r[0] == bitsT, "mode1 TLD lane0 exact");

  // MMU fault, attribution, clear and recovery.
  pulseCtlClear();
  mmu_fault_mode = true;
  Result fr = runReq(0x1000, false, false, u, v, lod);
  check(fr.fault && fr.code == 3, "translation fault returns texture code 3");
  check(dut->io_mmuStats_faults == 1 &&
        dut->io_mmuStats_lastFaultValid &&
        dut->io_mmuStats_lastFaultCode == 2 &&
        dut->io_mmuStats_lastFaultKind == 0 &&
        dut->io_mmuStats_lastFaultAddr == mmu_last_vaddr &&
        dut->io_mmuStats_lastFaultAsid == 0x2A &&
        dut->io_mmuStats_lastFaultVmid == 0x17,
        "translation fault detailed VA/ASID/VMID/code attribution");
  pulseCtlClear();
  check(!dut->io_mmuStats_lastFaultValid, "CTL fault clear clears valid");
  mmu_fault_mode = false;
  Result rec = runReq(0x1000, false, false, u, v, lod);
  check(!rec.fault && rec.r[0] == bits0, "recovery after fault response is exact");

  // Loud rejections: bad magic, mode2, compressed format, disabled, nonzero
  // mode0 extension.  None may issue an MMU request.
  struct RejectCase { const char *name; Desc d; bool disable; };
  RejectCase rejects[] = {
    {"bad magic", td, false},
    {"mode2", td, false},
    {"compressed fmt", td, false},
    {"disabled", td, true},
    {"mode0 nonzero ext", phys, false},
  };
  rejects[0].d.ext[2] = 0x12345678;
  rejects[1].d.ext[1] = (0x2Au | (0x17u << 9) | (2u << 17));
  rejects[2].d.fmt = 4;
  rejects[3].d = td;
  rejects[4].d.ext[0] = 1;
  uint32_t rejectsSeen = dut->io_mmuStats_rejects;
  for (int i = 0; i < 5; i++) {
    writeDesc(0x1000, rejects[i].d);
    if (rejects[i].disable) dut->io_mmuCtl_enable = 0;
    uint64_t beforeReq = mmu_requests;
    Result rr = runReq(0x1000, false, false, u, v, lod);
    bool no_mmu = mmu_requests == beforeReq;
    bool info_ok = dut->io_mmuStats_lastFaultValid &&
        dut->io_mmuStats_lastFaultCode == 1 &&
        dut->io_mmuStats_lastFaultKind == 1 &&
        dut->io_mmuStats_lastFaultAddr == rejects[i].d.base &&
        dut->io_mmuStats_lastFaultAsid == (rejects[i].d.ext[1] & 0x1ff) &&
        dut->io_mmuStats_lastFaultVmid == ((rejects[i].d.ext[1] >> 9) & 0xff);
    check(rr.fault && rr.code == 1 && no_mmu &&
          dut->io_mmuStats_rejects == rejectsSeen + 1 && info_ok,
          rejects[i].name);
    rejectsSeen++;
    if (rejects[i].disable) dut->io_mmuCtl_enable = 1;
    pulseCtlClear();
  }

  // MMU flush counter.
  writeDesc(0x1000, td);
  uint32_t flushesBefore = dut->io_mmuStats_flushes;
  dut->io_mmuFlush = 1;
  step();
  dut->io_mmuFlush = 0;
  step();
  check(dut->io_mmuStats_flushes == flushesBefore + 1,
        "MMU flush pulse increments texture flush evidence");

  std::printf("texmmu-tb summary: cycles=%llu mmu_requests=%llu mem_reads=%llu\n",
              (unsigned long long)cycles, (unsigned long long)mmu_requests,
              (unsigned long long)mem_reads);
  dut->final();
  delete dut;
  if (failures) {
    std::printf("FAIL texmmu-tb %d failures\n", failures);
    return 1;
  }
  std::printf("PASS texmmu-tb\n");
  return 0;
}
