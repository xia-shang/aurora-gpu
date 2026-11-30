// Aurora GPU Verilator testbench.
// Loads a flat little-endian device image, drives the host register interface,
// services the 512-bit memory port from a 256 MiB backing store, and dumps memory.
#include "VAuroraTop.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static constexpr uint64_t MEM_BYTES = 256ull << 20;
static constexpr int MEM_LATENCY = 4;

struct Options {
  std::string image;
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
  bool trace = false;
  bool quiet = false;
};

static Options opt;
static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VAuroraTop *dut;
static uint64_t cycle_count = 0;

struct PendingResp {
  bool write;
  uint64_t due;
  uint32_t data[16];
};

static std::deque<PendingResp> responses;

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
  tick();
  dut->io_host_valid = 0;
  dut->io_host_write = 0;
  tick();
}

static uint32_t host_read(uint16_t addr) {
  dut->io_host_valid = 1;
  dut->io_host_write = 0;
  dut->io_host_addr = addr;
  dut->eval();
  uint32_t v = dut->io_host_rdata;
  tick();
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

static void service_memory() {
  // Complete responses that are due.
  if (!responses.empty() && responses.front().due <= cycle_count &&
      dut->io_mem_resp_ready) {
    auto &r = responses.front();
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = r.data[i];
    dut->io_mem_resp_valid = 1;
    dut->io_mem_resp_bits_id = 0;
    dut->eval();
    // The response is consumed on the next rising edge.
    tick();
    dut->io_mem_resp_valid = 0;
    responses.pop_front();
  }

  // Accept at most one request per cycle (the DUT holds it until ready).
  if (dut->io_mem_req_valid && dut->io_mem_req_ready && responses.size() < 8) {
    uint64_t addr = dut->io_mem_req_bits_addr & (MEM_BYTES - 1);
    bool write = dut->io_mem_req_bits_write;
    PendingResp r;
    r.write = write;
    r.due = cycle_count + MEM_LATENCY;
    memset(r.data, 0, sizeof(r.data));
    if (write) {
      uint64_t strb = dut->io_mem_req_bits_strb;
      for (int i = 0; i < 64; i++) {
        if (strb & (1ull << i)) mem[(addr + i) % MEM_BYTES] = dut->io_mem_req_bits_data[i / 4] >> (8 * (i % 4)) & 0xff;
      }
    } else {
      for (int i = 0; i < 16; i++) r.data[i] = get_word(addr + 4 * i);
    }
    responses.push_back(r);
    // req.ready is driven high below on the next eval
  }
  dut->io_mem_req_ready = (responses.size() < 8) ? 1 : 0;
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

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--image") opt.image = next();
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
    else if (a == "--max-cycles") opt.max_cycles = std::strtoull(next().c_str(), nullptr, 0);
    else if (a == "--trace") opt.trace = true;
    else if (a == "--quiet") opt.quiet = true;
    else { std::cerr << "unknown arg " << a << "\n"; return 1; }
  }
  if (opt.image.empty()) { std::cerr << "usage: aurora_sim --image img.bin [--grid N] [--block N]\n"; return 1; }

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
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  tick();

  uint32_t magic = host_read(0x00);
  if (magic != 0x4155524f) {
    std::cerr << "bad MAGIC 0x" << std::hex << magic << std::dec << "\n";
    return 1;
  }
  std::cerr << "Aurora GPU online, version 0x" << std::hex << host_read(0x04) << std::dec << "\n";

  if (opt.fb_base) {
    host_write(0x30, opt.fb_base);
    host_write(0x34, opt.fb_w);
    host_write(0x38, opt.fb_h);
  }
  host_write(0x10, opt.code);
  host_write(0x14, opt.cconst);
  host_write(0x18, opt.grid);
  host_write(0x1c, opt.block);
  host_write(0x20, opt.entry);
  host_write(0x24, 1);            // fence sequence
  host_write(0x0c, 0x2);          // irq enable
  host_write(0x0c, 0x3);          // start

  uint64_t start = cycle_count;
  uint32_t status = 0;
  while (cycle_count - start < opt.max_cycles) {
    service_memory();
    tick();
    if ((cycle_count & 0x3ff) == 0) {
      status = host_read(0x08);
      if (status & 0x6) break;
    }
  }
  status = host_read(0x08);
  uint32_t irq = host_read(0x2c);
  uint32_t fence = host_read(0x28);
  std::cerr << "cycles=" << (cycle_count - start + 2) << " status=0x" << std::hex << status
            << " irq=0x" << irq << " fence_ack=" << std::dec << fence << "\n";
  if (!(status & 0x2)) {
    std::cerr << "*** kernel did not complete (status=0x" << std::hex << status << ")\n";
    std::cerr << "    dbg: pc=0x" << host_read(0x60) << " state=0x" << host_read(0x64)
              << " inst=0x" << host_read(0x6c) << host_read(0x68)
              << " active=0x" << host_read(0x70) << " flags=0x" << host_read(0x74)
              << " sched0=0x" << host_read(0xa0) << " sched1=0x" << host_read(0xa4) << std::dec << "\n";
  }

  if (!opt.dump.empty() && opt.dump_size) dump_region(opt.dump, opt.dump_addr, opt.dump_size);
  if (!opt.dump_fb.empty()) dump_ppm(opt.dump_fb, opt.fb_base, opt.fb_w, opt.fb_h);

  dut->final();
  delete dut;
  return (status & 0x2) ? 0 : 2;
}
