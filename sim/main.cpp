// Aurora GPU Verilator testbench.
// Loads a flat little-endian device image, drives the host register interface,
// services the 512-bit memory port from a 256 MiB backing store, and dumps memory.
#include "VAuroraTop.h"
#include "verilated.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static constexpr uint64_t MEM_BYTES = 256ull << 20;
static constexpr int MEM_LATENCY = 4;

// Host register map (keep in sync with hw/src/main/scala/aurora/Host.scala).
static constexpr uint16_t REG_RASTER_STATUS = 0x009c;
static constexpr uint16_t REG_RASTER_COUNT = 0x00a8;
static constexpr uint16_t REG_ROP_FRAG_BASE = 0x0140;
static constexpr uint16_t REG_ROP_COLOR_BASE = 0x0144;
static constexpr uint16_t REG_ROP_DEPTH_BASE = 0x0148;
static constexpr uint16_t REG_ROP_FRAG_COUNT = 0x014c;
static constexpr uint16_t REG_ROP_WIDTH = 0x0150;
static constexpr uint16_t REG_ROP_HEIGHT = 0x0154;
static constexpr uint16_t REG_ROP_DEPTH_ENABLE = 0x0158;
static constexpr uint16_t REG_ROP_DEPTH_WRITE = 0x015c;
static constexpr uint16_t REG_ROP_DEPTH_FUNC = 0x0160;
static constexpr uint16_t REG_ROP_BLEND_MODE = 0x0164;
static constexpr uint16_t REG_ROP_WRITE_MASK = 0x0168;
static constexpr uint16_t REG_ROP_START = 0x016c;
static constexpr uint16_t REG_ROP_STATUS = 0x0170;
static constexpr uint16_t REG_ROP_PASSED = 0x0174;
static constexpr uint16_t REG_ROP_FAULT = 0x0178;

struct Options {
  std::string image;
  std::string script;
  std::string save;
  std::string dump;
  uint64_t dump_addr = 0;
  uint64_t dump_size = 0;
  std::string dump_fb;
  uint64_t max_cycles = 20000000;
  uint32_t grid = 1;
  uint32_t block = 32;
  uint32_t code = 0;
  uint32_t cconst = 0;
  uint32_t entry = 0;
  uint32_t fb_base = 0;
  uint32_t fb_w = 256, fb_h = 256;
  uint32_t coalesce = 1;
  bool trace = false;
  bool verbose = false;
  bool quiet = false;
};

static Options opt;
static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VAuroraTop *dut;
static uint64_t cycle_count = 0;
// External memory transactions, counted at the two top-level AuroraMemPorts.
// Together with the CU coalescer counters this is the before/after evidence
// for the LSU coalescer.
static uint64_t mem_req_count = 0;
static uint64_t mem_write_count = 0;

static uint32_t get_word(uint64_t addr);
static void put_word(uint64_t addr, uint32_t v);
static void host_write(uint16_t addr, uint32_t data);
static uint32_t host_read(uint16_t addr);
static void tick();
static void step();

static void tick() {
  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  cycle_count++;
}

static void host_write(uint16_t addr, uint32_t data) {
  dut->io_host_valid = 1;
  dut->io_host_write = 1;
  dut->io_host_addr = addr;
  dut->io_host_wdata = data;
  step();
  dut->io_host_valid = 0;
  dut->io_host_write = 0;
  step();
}

static uint32_t host_read(uint16_t addr) {
  dut->io_host_valid = 1;
  dut->io_host_write = 0;
  dut->io_host_addr = addr;
  dut->eval();
  uint32_t v = dut->io_host_rdata;
  step();
  dut->io_host_valid = 0;
  return v;
}

static uint32_t get_word(uint64_t addr) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) v |= (uint32_t)mem[(addr + i) % MEM_BYTES] << (8 * i);
  return v;
}

static void put_word(uint64_t addr, uint32_t v) {
  for (int i = 0; i < 4; i++) mem[(addr + i) % MEM_BYTES] = (v >> (8 * i)) & 0xff;
}

struct MemEvent { uint64_t cyc; char kind; uint64_t addr; int ready; };
static MemEvent evbuf[32];
static int evn = 0;
static void evlog(char k, uint64_t a, int r) {
  evbuf[evn % 32] = {cycle_count, k, a, r};
  evn++;
}

struct Slave {
  bool valid = false;
  uint32_t data[16] = {0};
};

static Slave s1, s2;

static void step() {
  dut->io_mem_req_ready = s1.valid ? 0 : 1;
  dut->io_mem2_req_ready = s2.valid ? 0 : 1;
  dut->io_mem_resp_valid = s1.valid ? 1 : 0;
  dut->io_mem2_resp_valid = s2.valid ? 1 : 0;
  if (s1.valid) {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = s1.data[i];
    dut->io_mem_resp_bits_id = 0;
  }
  if (s2.valid) {
    for (int i = 0; i < 16; i++) dut->io_mem2_resp_bits_data[i] = s2.data[i];
    dut->io_mem2_resp_bits_id = 0;
  }
  dut->eval();

  const bool rf1 = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool rf2 = dut->io_mem2_req_valid && dut->io_mem2_req_ready;
  const bool pf1 = s1.valid && dut->io_mem_resp_ready;
  const bool pf2 = s2.valid && dut->io_mem2_resp_ready;
  const uint64_t a1 = dut->io_mem_req_bits_addr & (MEM_BYTES - 1);
  const uint64_t a2 = dut->io_mem2_req_bits_addr & (MEM_BYTES - 1);
  const bool w1 = dut->io_mem_req_bits_write, w2 = dut->io_mem2_req_bits_write;
  const uint64_t st1 = dut->io_mem_req_bits_strb, st2 = dut->io_mem2_req_bits_strb;
  const bool at1 = dut->io_mem_req_bits_atomic;
  const bool at2 = dut->io_mem2_req_bits_atomic;
  const uint32_t atop1 = dut->io_mem_req_bits_atomicOp;
  const uint32_t atop2 = dut->io_mem2_req_bits_atomicOp;
  const uint32_t asz1 = dut->io_mem_req_bits_atomicSize;
  const uint32_t asz2 = dut->io_mem2_req_bits_atomicSize;
  const uint32_t aop1 = dut->io_mem_req_bits_atomicData;
  const uint32_t aop2 = dut->io_mem2_req_bits_atomicData;
  const uint32_t acmp1 = dut->io_mem_req_bits_atomicCmp;
  const uint32_t acmp2 = dut->io_mem2_req_bits_atomicCmp;
  const bool asgn1 = dut->io_mem_req_bits_atomicSigned;
  const bool asgn2 = dut->io_mem2_req_bits_atomicSigned;
  uint32_t d1[16], d2[16];
  for (int i = 0; i < 16; i++) { d1[i] = dut->io_mem_req_bits_data[i]; d2[i] = dut->io_mem2_req_bits_data[i]; }

  if (opt.verbose) {
    if (rf1) fprintf(stderr, "[mem] %llu Q 0x%llx w=%d a=%d/%u\n", (unsigned long long)cycle_count, (unsigned long long)a1, (int)w1, (int)at1, atop1);
    if (rf2) fprintf(stderr, "[mem] %llu S 0x%llx w=%d a=%d/%u\n", (unsigned long long)cycle_count, (unsigned long long)a2, (int)w2, (int)at2, atop2);
  }
  if (rf1) evlog('Q', a1, (int)w1);
  if (rf2) evlog('S', a2, (int)w2);
  if (pf1) evlog('P', 0, 1);
  if (pf2) evlog('T', 0, 1);
  if (rf1) { mem_req_count++; if (w1) mem_write_count++; }
  if (rf2) { mem_req_count++; if (w2) mem_write_count++; }

  dut->clock = 0; dut->eval();
  dut->clock = 1; dut->eval();
  cycle_count++;

  auto atomic_rmw = [&](uint32_t op, uint32_t oldv, uint32_t operand,
                        uint32_t cmp, bool sgn) -> uint32_t {
    switch (op) {
      case 0: return oldv + operand;                                  // ADD
      case 1: return sgn ? (uint32_t)std::min((int32_t)oldv, (int32_t)operand)
                         : std::min(oldv, operand);                   // MIN
      case 2: return sgn ? (uint32_t)std::max((int32_t)oldv, (int32_t)operand)
                         : std::max(oldv, operand);                   // MAX
      case 3: return oldv & operand;                                  // AND
      case 4: return oldv | operand;                                  // OR
      case 5: return oldv ^ operand;                                  // XOR
      case 6: return operand;                                         // EXCH
      case 7: return oldv == cmp ? operand : oldv;                    // CAS
      default: return oldv;
    }
  };
  auto do_req = [&](bool fire, bool write, uint64_t addr, uint64_t strb,
                    uint32_t *data, Slave &sl, bool atomic, uint32_t atop,
                    uint32_t asz, uint32_t aoperand, uint32_t acmp,
                    bool asgn) {
    if (!fire) return;
    memset(sl.data, 0, sizeof(sl.data));
    if (atomic) {
      // 32-bit RMW in the backing store; only size 4B is produced by the RTL.
      // The old word is returned in the low lane of the 512-bit response.
      if (asz != 2) {
        fprintf(stderr, "[mem] unsupported atomic size %u @0x%llx (old value 0 returned)\n",
                asz, (unsigned long long)addr);
        sl.valid = true;
        return;
      }
      uint32_t oldv = get_word(addr);
      uint32_t newv = atomic_rmw(atop, oldv, aoperand, acmp, asgn);
      put_word(addr, newv);
      sl.data[0] = oldv;
      sl.valid = true;
    } else if (write) {
      for (int i = 0; i < 64; i++)
        if (strb & (1ull << i))
          mem[(addr + i) % MEM_BYTES] = (data[i / 4] >> (8 * (i % 4))) & 0xff;
    } else {
      for (int i = 0; i < 16; i++) sl.data[i] = get_word(addr + 4 * i);
    }
    sl.valid = true;
  };
  do_req(rf1, w1, a1, st1, d1, s1, at1, atop1, asz1, aop1, acmp1, asgn1);
  do_req(rf2, w2, a2, st2, d2, s2, at2, atop2, asz2, aop2, acmp2, asgn2);
  if (pf1) s1.valid = false;
  if (pf2) s2.valid = false;

  dut->io_mem_resp_valid = s1.valid ? 1 : 0;
  dut->io_mem2_resp_valid = s2.valid ? 1 : 0;
  dut->eval();
}

static void load_image(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { std::cerr << "cannot open image: " << path << "\n"; exit(1); }
  if (path.size() > 4 && path.substr(path.size() - 4) == ".hex") {
    std::string line;
    uint64_t addr = 0;
    while (std::getline(f, line)) {
      auto pos = line.find_first_not_of(" \t\r\n");
      if (pos == std::string::npos || line[pos] == '/' || line[pos] == '#') continue;
      line = line.substr(pos);
      auto sp = line.find_first_of(" \t\r\n");
      if (sp != std::string::npos) line = line.substr(0, sp);
      if (line.empty()) continue;
      uint64_t w = std::strtoull(line.c_str(), nullptr, 16);
      for (int i = 0; i < 8; i++) mem[(addr + i) % MEM_BYTES] = (w >> (8 * i)) & 0xff;
      addr += 8;
    }
    std::cerr << "loaded " << addr << " bytes of hex image at 0\n";
  } else {
    f.read((char *)mem.data(), std::min<uint64_t>(MEM_BYTES, (uint64_t)1 << 30));
    std::cerr << "loaded " << f.gcount() << " byte image at 0 (mem0=" << std::hex << (int)mem[0] << " mem1000=" << (int)mem[0x1000] << std::dec << ")\n";
  }
}

static void dump_region(const std::string &path, uint64_t addr, uint64_t size) {
  std::ofstream f(path, std::ios::binary);
  f.write((const char *)&mem[addr], size);
  std::cerr << "dumped " << size << " bytes @0x" << std::hex << addr << " -> " << path << std::dec << "\n";
}

static void dump_ppm(const std::string &path, uint32_t base, uint32_t w, uint32_t h) {
  std::ofstream f(path, std::ios::binary);
  f << "P6\n" << w << " " << h << "\n255\n";
  for (uint32_t y = 0; y < h; y++) {
    for (uint32_t x = 0; x < w; x++) {
      uint64_t a = base + 4ull * (y * w + x);
      uint8_t px[3] = {mem[a], mem[a + 1], mem[a + 2]};
      f.write((const char *)px, 3);
    }
  }
  std::cerr << "wrote PPM " << path << " (" << w << "x" << h << ")\n";
}


struct ScriptCtx {
  uint64_t max_cycles;
};

static bool wait_status(uint16_t status_addr, uint32_t done_mask, uint32_t fault_mask,
                        uint64_t start_cycle, uint64_t max_cycles, const char *what) {
  while (cycle_count - start_cycle < max_cycles) {
    step();
    if ((cycle_count & 0x3ff) == 0) {
      if (opt.verbose && (cycle_count - start_cycle) % 50000 == 0 && cycle_count != start_cycle)
        fprintf(stderr, "script: %s progress %llu cycles frags=%u\n", what,
                (unsigned long long)(cycle_count - start_cycle), host_read(0xa8));
      uint32_t st = host_read(status_addr);
      if (st & fault_mask) {
        fprintf(stderr, "script: %s FAULT status=0x%x\n", what, st);
        return false;
      }
      if (st & done_mask) return true;
    }
  }
  if (opt.verbose) fprintf(stderr, "events:\n");
  for (int i = opt.verbose ? (evn > 16 ? evn - 16 : 0) : evn; i < evn; i++)
    fprintf(stderr, "  %llu %c addr=0x%llx r=%d\n", (unsigned long long)evbuf[i % 32].cyc,
            evbuf[i % 32].kind, (unsigned long long)evbuf[i % 32].addr, evbuf[i % 32].ready);
  fprintf(stderr, "mem: reqv=%d reqr=%d respv=%d respr=%d\n",
          (int)dut->io_mem_req_valid, (int)dut->io_mem_req_ready,
          (int)dut->io_mem_resp_valid, (int)dut->io_mem_resp_ready);
  fprintf(stderr, "script: %s TIMEOUT after %llu cycles (w=%u h=%u busy=%u done=%u fault=%u frags=%u)\n", what,
          (unsigned long long)(cycle_count - start_cycle), host_read(0x90), host_read(0x94),
          host_read(0x9c) & 1, (host_read(0x9c) >> 1) & 1, (host_read(0x9c) >> 2) & 1, host_read(0xa8));
  if (status_addr == REG_ROP_STATUS) {
    fprintf(stderr, "  rop: status=0x%x passed=%u fault=%u\n",
            host_read(REG_ROP_STATUS), host_read(REG_ROP_PASSED), host_read(REG_ROP_FAULT));
  }
  {
    uint32_t fc = host_read(0xa8), fb = host_read(0x88);
    if (fc) fprintf(stderr, "  last frag @0x%x: x=%u y=%u\n", fb + (fc - 1) * 64,
                    get_word(fb + (fc - 1) * 64), get_word(fb + (fc - 1) * 64 + 4));
    fprintf(stderr, "  rdbg0=0x%x rdbg1=0x%x rdbg2=0x%x rdbg3=0x%x arbd=0x%x\n",
            host_read(0x1c0), host_read(0x1c4), host_read(0x1c8), host_read(0x1cc), host_read(0x1d0));
  }
  return false;
}

static void launch_kernel(uint32_t code, uint32_t grid, uint32_t block,
                          uint32_t cconst, uint32_t entry) {
  host_write(0x10, code);
  host_write(0x14, cconst);
  host_write(0x18, grid);
  host_write(0x1c, block);
  host_write(0x20, entry);
  host_write(0x0c, 0x3);
}

static bool run_script(const std::string &path, uint64_t max_cycles) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "cannot open script %s\n", path.c_str()); return false; }
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    lineno++;
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream ss(line);
    std::string cmd;
    if (!(ss >> cmd)) continue;
    if (cmd == "W") {
      std::string a, v; if (!(ss >> a >> v)) { fprintf(stderr, "script %d: bad W\n", lineno); return false; }
      host_write((uint16_t)std::strtoull(a.c_str(), nullptr, 0), (uint32_t)std::strtoull(v.c_str(), nullptr, 0));
    } else if (cmd == "S") {
      std::string a, v; if (!(ss >> a >> v)) { fprintf(stderr, "script %d: bad S\n", lineno); return false; }
      put_word(std::strtoull(a.c_str(), nullptr, 0), (uint32_t)std::strtoull(v.c_str(), nullptr, 0));
    } else if (cmd == "L") {
      std::string c, g, b, k, e;
      if (!(ss >> c >> g >> b >> k >> e)) { fprintf(stderr, "script %d: bad L\n", lineno); return false; }
      launch_kernel(std::strtoul(c.c_str(), nullptr, 0), std::strtoul(g.c_str(), nullptr, 0),
                    std::strtoul(b.c_str(), nullptr, 0), std::strtoul(k.c_str(), nullptr, 0),
                    std::strtoul(e.c_str(), nullptr, 0));
      uint64_t t0 = cycle_count;
      if (!wait_status(0x08, 0x2, 0x4, t0, max_cycles, "kernel")) return false;
      fprintf(stderr, "script: kernel done in %llu cycles\n", (unsigned long long)(cycle_count - t0));
    } else if (cmd == "LF") {
      std::string c, b, k, e, cm;
      if (!(ss >> c >> b >> k >> e >> cm)) { fprintf(stderr, "script %d: bad LF\n", lineno); return false; }
      uint32_t count = host_read((uint16_t)std::strtoul(cm.c_str(), nullptr, 0));
      uint32_t grid = (count + 31) / 32;
      if (grid == 0) { fprintf(stderr, "script: LF count=0, skipped\n"); continue; }
      launch_kernel(std::strtoul(c.c_str(), nullptr, 0), grid, std::strtoul(b.c_str(), nullptr, 0),
                    std::strtoul(k.c_str(), nullptr, 0), std::strtoul(e.c_str(), nullptr, 0));
      uint64_t t0 = cycle_count;
      if (!wait_status(0x08, 0x2, 0x4, t0, max_cycles, "fragment kernel")) return false;
      fprintf(stderr, "script: fragment kernel done in %llu cycles (grid=%u)\n",
              (unsigned long long)(cycle_count - t0), grid);
    } else if (cmd == "R") {
      std::string vb, tc, fb, ca, w, h;
      if (!(ss >> vb >> tc >> fb >> ca >> w >> h)) { fprintf(stderr, "script %d: bad R\n", lineno); return false; }
      host_write(0x80, std::strtoul(vb.c_str(), nullptr, 0));
      host_write(0x84, std::strtoul(tc.c_str(), nullptr, 0));
      host_write(0x88, std::strtoul(fb.c_str(), nullptr, 0));
      host_write(0x8c, std::strtoul(ca.c_str(), nullptr, 0));
      host_write(0x90, std::strtoul(w.c_str(), nullptr, 0));
      host_write(0x94, std::strtoul(h.c_str(), nullptr, 0));
      host_write(0x98, 1);
      uint64_t t0 = cycle_count;
      if (!wait_status(0x9c, 0x2, 0x4, t0, max_cycles, "raster")) return false;
      fprintf(stderr, "script: raster done in %llu cycles, frags=%u\n",
              (unsigned long long)(cycle_count - t0), host_read(0xa8));
    } else if (cmd == "O") {
      // ROP job: <fragBase> <colorBase> <depthBase> <countAddr> <width> <height>
      //          <depthEnable> <depthWrite> <depthFunc> <blendMode> <writeMask>
      // The fragment count is read from the rasterizer's count word, exactly
      // like LF, so the host does not have to duplicate it.
      std::string fb, cb, db, ca, w, h, de, dw, df, bm, wm;
      if (!(ss >> fb >> cb >> db >> ca >> w >> h >> de >> dw >> df >> bm >> wm)) {
        fprintf(stderr, "script %d: bad O\n", lineno); return false;
      }
      const uint32_t count = get_word(std::strtoull(ca.c_str(), nullptr, 0));
      host_write(REG_ROP_FRAG_BASE, (uint32_t)std::strtoul(fb.c_str(), nullptr, 0));
      host_write(REG_ROP_COLOR_BASE, (uint32_t)std::strtoul(cb.c_str(), nullptr, 0));
      host_write(REG_ROP_DEPTH_BASE, (uint32_t)std::strtoul(db.c_str(), nullptr, 0));
      host_write(REG_ROP_FRAG_COUNT, count);
      host_write(REG_ROP_WIDTH, (uint32_t)std::strtoul(w.c_str(), nullptr, 0));
      host_write(REG_ROP_HEIGHT, (uint32_t)std::strtoul(h.c_str(), nullptr, 0));
      host_write(REG_ROP_DEPTH_ENABLE, (uint32_t)std::strtoul(de.c_str(), nullptr, 0) & 1u);
      host_write(REG_ROP_DEPTH_WRITE, (uint32_t)std::strtoul(dw.c_str(), nullptr, 0) & 1u);
      host_write(REG_ROP_DEPTH_FUNC, (uint32_t)std::strtoul(df.c_str(), nullptr, 0) & 3u);
      host_write(REG_ROP_BLEND_MODE, (uint32_t)std::strtoul(bm.c_str(), nullptr, 0) & 3u);
      host_write(REG_ROP_WRITE_MASK, (uint32_t)std::strtoul(wm.c_str(), nullptr, 0) & 0xFu);
      host_write(REG_ROP_START, 1);
      uint64_t t0 = cycle_count;
      if (!wait_status(REG_ROP_STATUS, 0x2, 0x4, t0, max_cycles, "rop")) {
        fprintf(stderr, "script: rop fault=%u status=0x%x\n",
                host_read(REG_ROP_FAULT), host_read(REG_ROP_STATUS));
        return false;
      }
      fprintf(stderr, "script: rop done in %llu cycles, passed=%u/%u\n",
              (unsigned long long)(cycle_count - t0), host_read(REG_ROP_PASSED), count);
    } else if (cmd == "D") {
      std::string a, n, p;
      if (!(ss >> a >> n >> p)) { fprintf(stderr, "script %d: bad D\n", lineno); return false; }
      dump_region(p, std::strtoull(a.c_str(), nullptr, 0), std::strtoull(n.c_str(), nullptr, 0));
    } else if (cmd == "P") {
      std::string a, w, h, p;
      if (!(ss >> a >> w >> h >> p)) { fprintf(stderr, "script %d: bad P\n", lineno); return false; }
      dump_ppm(p, std::strtoul(a.c_str(), nullptr, 0), std::strtoul(w.c_str(), nullptr, 0),
               std::strtoul(h.c_str(), nullptr, 0));
    } else if (cmd == "C") {
      std::string n; if (!(ss >> n)) { fprintf(stderr, "script %d: bad C\n", lineno); return false; }
      uint64_t ncyc = std::strtoull(n.c_str(), nullptr, 0);
      for (uint64_t i = 0; i < ncyc; i++) step();
    } else if (cmd == "G") {
      fprintf(stderr, "dbg: pc=0x%x state=0x%x active=0x%x flags=0x%x sched0=0x%x sched1=0x%x"
              " r1=%u r2=%u r8=0x%x r10=0x%x retired=%u\n",
              host_read(0x60), host_read(0x64), host_read(0x70), host_read(0x74),
              host_read(0xa0), host_read(0xa4), host_read(0xb0), host_read(0xb4),
              host_read(0xbc), host_read(0xc0), host_read(0xb8));
      fprintf(stderr, "dbgstore: addr=0x%x data=0x%x inst=0x%08x%08x\n",
              host_read(0xc4), host_read(0xc8), host_read(0xd0), host_read(0xcc));
      fprintf(stderr, "pc-hist (newest first):");
      for (int i = 0; i < 8; i++) fprintf(stderr, " 0x%x", host_read(0xe0 + 4 * i));
      fprintf(stderr, "\n");
    } else {
      fprintf(stderr, "script %d: unknown command '%s'\n", lineno, cmd.c_str());
      return false;
    }
  }
  return true;
}

static void save_image(const std::string &path) {
  std::ofstream f(path, std::ios::binary);
  f.write((const char *)mem.data(), (std::streamsize)mem.size());
  std::cerr << "saved " << mem.size() << " byte device image -> " << path << "\n";
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--image") opt.image = next();
    else if (a == "--script") opt.script = next();
    else if (a == "--save") opt.save = next();
    else if (a == "--dump") opt.dump = next();
    else if (a == "--dump-addr") opt.dump_addr = std::strtoull(next().c_str(), nullptr, 0);
    else if (a == "--dump-size") opt.dump_size = std::strtoull(next().c_str(), nullptr, 0);
    else if (a == "--dump-fb") { opt.dump_fb = next(); opt.dump = ""; }
    else if (a == "--grid") opt.grid = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--block") opt.block = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--code") opt.code = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--const") opt.cconst = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--entry") opt.entry = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--fb-base") opt.fb_base = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--fb-width") opt.fb_w = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--fb-height") opt.fb_h = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--coalesce") opt.coalesce = std::strtoul(next().c_str(), nullptr, 0) ? 1 : 0;
    else if (a == "--max-cycles") opt.max_cycles = std::strtoull(next().c_str(), nullptr, 0);
    else if (a == "--trace") opt.trace = true;
    else if (a == "--verbose") opt.verbose = true;
    else if (a == "--quiet") opt.quiet = true;
    else { std::cerr << "unknown arg " << a << "\n"; return 1; }
  }
  if (opt.image.empty()) {
    std::cerr << "usage: aurora_sim --image img.bin [--grid N] [--block N] [--coalesce 0|1]\n";
    return 1;
  }

  load_image(opt.image);

  dut = new VAuroraTop;
  dut->clock = 0;
  dut->reset = 1;
  dut->io_host_valid = 0;
  dut->io_host_write = 0;
  dut->io_host_addr = 0;
  dut->io_host_wdata = 0;
  dut->io_mem_req_ready = 1;
  dut->io_mem_resp_valid = 0;
  dut->io_mem_resp_bits_id = 0;
  dut->io_mem2_req_ready = 1;
  dut->io_mem2_resp_valid = 0;
  dut->io_mem2_resp_bits_id = 0;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  tick();

  uint32_t magic = host_read(0x00);
  if (magic != 0x4155524f) {
    std::cerr << "bad MAGIC 0x" << std::hex << magic << std::dec << "\n";
    return 1;
  }
  std::cerr << "Aurora GPU online, version 0x" << std::hex << host_read(0x04) << std::dec << "\n";
  // COALESCE_CTL: 1 keeps the lane coalescer enabled (RTL default), 0 restores
  // the serialised one-lane-per-L1-request path.
  host_write(0x00d4, opt.coalesce ? 1u : 0u);

  if (opt.fb_base) {
    host_write(0x30, opt.fb_base);
    host_write(0x34, opt.fb_w);
    host_write(0x38, opt.fb_h);
  }
  uint32_t status = 0;
  uint64_t start = cycle_count;
  if (!opt.script.empty()) {
    bool ok = run_script(opt.script, opt.max_cycles);
    status = host_read(0x08);
    if (!ok) {
      if (!opt.save.empty()) save_image(opt.save);
      return 3;
    }
  } else {
    host_write(0x10, opt.code);
    host_write(0x14, opt.cconst);
    host_write(0x18, opt.grid);
    host_write(0x1c, opt.block);
    host_write(0x20, opt.entry);
    host_write(0x24, 1);            // fence sequence
    host_write(0x0c, 0x2);          // irq enable
    host_write(0x0c, 0x3);          // start

    while (cycle_count - start < opt.max_cycles) {
      step();
      if ((cycle_count & 0x3ff) == 0) {
        status = host_read(0x08);
        if (status & 0x6) break;
      }
    }
    status = host_read(0x08);
  }
  uint32_t irq = host_read(0x2c);
  uint32_t fence = host_read(0x28);
  std::cerr << "cycles=" << (cycle_count - start + 2) << " status=0x" << std::hex << status
            << " irq=0x" << irq << " fence_ack=" << std::dec << fence << "\n";
  fprintf(stderr, "coalesce: enable=%u l1_req=%u l1_line=%u l1_mem=%u "
                  "mem_req=%llu mem_write=%llu\n",
          host_read(0x00d4) & 1u, host_read(0x00d8), host_read(0x00dc),
          host_read(0x01d4), (unsigned long long)mem_req_count,
          (unsigned long long)mem_write_count);
  if (!(status & 0x2)) {
    std::cerr << "*** kernel did not complete (status=0x" << std::hex << status << ")\n";
    std::cerr << "    dbg: pc=0x" << host_read(0x60) << " state=0x" << host_read(0x64)
              << " inst=0x" << host_read(0x6c) << host_read(0x68)
              << " active=0x" << host_read(0x70) << " flags=0x" << host_read(0x74)
              << " sched0=0x" << host_read(0xa0) << " sched1=0x" << host_read(0xa4)
              << " r1=" << host_read(0xb0) << " r2=" << host_read(0xb4)
              << " retired=" << host_read(0xb8) << " r8=0x" << host_read(0xbc)
              << " r10=0x" << host_read(0xc0) << " stAddr=0x" << host_read(0xc4)
              << " stData=0x" << host_read(0xc8) << " stInst=0x" << host_read(0xd0) << host_read(0xcc)
              << std::dec << "\n";
    std::cerr << "    pc-hist:";
    for (int i = 0; i < 8; i++) std::cerr << " 0x" << std::hex << host_read(0xe0 + 4 * i);
    std::cerr << std::dec << "\n    inst-hist:";
    for (int i = 0; i < 8; i++)
      std::cerr << " 0x" << std::hex << host_read(0x100 + 8 * i + 4) << host_read(0x100 + 8 * i);
    std::cerr << std::dec << "\n";
  }

  if (!opt.save.empty()) save_image(opt.save);
  if (!opt.dump.empty() && opt.dump_size) dump_region(opt.dump, opt.dump_addr, opt.dump_size);
  if (!opt.dump_fb.empty()) dump_ppm(opt.dump_fb, opt.fb_base, opt.fb_w, opt.fb_h);

  dut->final();
  delete dut;
  return (status & 0x2) ? 0 : 2;
}
