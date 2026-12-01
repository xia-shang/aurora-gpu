// Standalone Verilator testbench for the Aurora ROP.
//
// Drives the ROP's AuroraMemPort from a 256-line (16 KiB) backing store with a
// fixed response latency, runs the jobs listed in a scenario file, and dumps
// the memory image after each job. The Python driver (tests/rop/run_rop.py)
// generates the scenario/image and compares every dump against
// tests/test_rop_model.py.
//
// Scenario file syntax (one command per line, '#' starts a comment):
//   image <path>            load the 16 KiB initial memory image
//   job <fragBase> <colorBase> <depthBase> <fragCount> <width> <height>
//       <depthEnable> <depthWrite> <depthFunc> <blendMode> <writeMask>
//   dump <path>             write the current 16 KiB memory image
//
// Build/run (see tests/rop/run_rop.py):
//   verilator --cc --exe --build --top-module ROP \
//     -Mdir hw/build/rop/obj_dir -o rop_sim \
//     hw/build/rop/rtl/ROP.sv tests/rop/tb_rop.cpp
//   hw/build/rop/obj_dir/rop_sim --scenario <file>

#include "VROP.h"
#include "verilated.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static constexpr uint64_t MEM_BYTES = 256ull * 64;  // 256 lines = 16 KiB
static constexpr int MEM_LATENCY = 2;
static constexpr uint64_t MAX_JOB_CYCLES = 200000;

static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VROP *dut = nullptr;
static uint64_t cycle_count = 0;

struct Pending {
  bool valid = false;
  int delay = 0;
  uint32_t data[16] = {0};
};

static Pending pend;

static uint32_t get_word(uint64_t addr) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) v |= (uint32_t)mem[(addr + i) % MEM_BYTES] << (8 * i);
  return v;
}

static void tick() {
  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  cycle_count++;
}

// One clock step servicing the memory port. The ROP keeps at most one request
// outstanding, so a new request is accepted only when no response is pending.
static void step() {
  const bool have_resp = pend.valid && pend.delay == 0;
  dut->io_mem_req_ready = pend.valid ? 0 : 1;
  dut->io_mem_resp_valid = have_resp ? 1 : 0;
  if (have_resp) {
    for (int i = 0; i < 16; i++) dut->io_mem_resp_bits_data[i] = pend.data[i];
  }
  dut->io_mem_resp_bits_id = 0;
  dut->eval();

  const bool req_fire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool resp_fire = have_resp && dut->io_mem_resp_ready;
  const uint64_t addr = dut->io_mem_req_bits_addr;
  const bool write = dut->io_mem_req_bits_write;
  const uint64_t strb = dut->io_mem_req_bits_strb;
  uint32_t wdata[16];
  for (int i = 0; i < 16; i++) wdata[i] = dut->io_mem_req_bits_data[i];

  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  cycle_count++;

  if (resp_fire) {
    pend.valid = false;
  } else if (pend.valid && pend.delay > 0) {
    pend.delay--;
  }

  if (req_fire) {
    if (pend.valid) {
      std::fprintf(stderr, "tb_rop: protocol error: overlapping requests\n");
      std::exit(2);
    }
    std::memset(pend.data, 0, sizeof(pend.data));
    if (write) {
      for (int i = 0; i < 64; i++) {
        if (strb & (1ull << i)) {
          mem[(addr + i) % MEM_BYTES] = (wdata[i / 4] >> (8 * (i % 4))) & 0xFF;
        }
      }
    } else {
      for (int i = 0; i < 16; i++) pend.data[i] = get_word(addr + 4 * i);
    }
    pend.valid = true;
    pend.delay = MEM_LATENCY;
  }
}

static void reset_dut() {
  dut->reset = 1;
  dut->io_start = 0;
  dut->io_cfg_fragBase = 0;
  dut->io_cfg_colorBase = 0;
  dut->io_cfg_depthBase = 0;
  dut->io_cfg_fragCount = 0;
  dut->io_cfg_width = 0;
  dut->io_cfg_height = 0;
  dut->io_cfg_depthEnable = 0;
  dut->io_cfg_depthWrite = 0;
  dut->io_cfg_depthFunc = 0;
  dut->io_cfg_blendMode = 0;
  dut->io_cfg_writeMask = 0;
  dut->io_mem_req_ready = 0;
  dut->io_mem_resp_valid = 0;
  dut->io_mem_resp_bits_id = 0;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  tick();
  pend.valid = false;
  pend.delay = 0;
}

struct Job {
  uint64_t frag_base = 0;
  uint64_t color_base = 0;
  uint64_t depth_base = 0;
  uint32_t frag_count = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t depth_enable = 0;
  uint32_t depth_write = 0;
  uint32_t depth_func = 0;
  uint32_t blend_mode = 0;
  uint32_t write_mask = 0;
};

static bool run_job(const Job &job, uint32_t &passed, uint32_t &fault, uint64_t &job_cycles) {
  dut->io_cfg_fragBase = job.frag_base;
  dut->io_cfg_colorBase = job.color_base;
  dut->io_cfg_depthBase = job.depth_base;
  dut->io_cfg_fragCount = job.frag_count;
  dut->io_cfg_width = job.width;
  dut->io_cfg_height = job.height;
  dut->io_cfg_depthEnable = job.depth_enable;
  dut->io_cfg_depthWrite = job.depth_write;
  dut->io_cfg_depthFunc = job.depth_func;
  dut->io_cfg_blendMode = job.blend_mode;
  dut->io_cfg_writeMask = job.write_mask;
  dut->io_start = 1;
  step();
  dut->io_start = 0;

  const uint64_t start = cycle_count;
  for (;;) {
    step();
    if (dut->io_done) {
      passed = dut->io_passed;
      fault = dut->io_fault;
      job_cycles = cycle_count - start;
      step();  // consume the one-cycle done pulse, settle back in idle
      return true;
    }
    if (cycle_count - start > MAX_JOB_CYCLES) return false;
  }
}

static bool load_image(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "tb_rop: cannot open image %s\n", path.c_str());
    return false;
  }
  f.read((char *)mem.data(), MEM_BYTES);
  const std::streamsize got = f.gcount();
  if (got < (std::streamsize)MEM_BYTES) {
    std::memset(mem.data() + got, 0, MEM_BYTES - got);
  }
  return true;
}

static bool save_image(const std::string &path) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "tb_rop: cannot write dump %s\n", path.c_str());
    return false;
  }
  f.write((const char *)mem.data(), MEM_BYTES);
  return (bool)f;
}

static bool parse_job(std::istringstream &ss, Job &job) {
  return (bool)(ss >> job.frag_base >> job.color_base >> job.depth_base >>
                job.frag_count >> job.width >> job.height >>
                job.depth_enable >> job.depth_write >> job.depth_func >>
                job.blend_mode >> job.write_mask);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::string scenario;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--scenario" && i + 1 < argc) {
      scenario = argv[++i];
    } else {
      std::fprintf(stderr, "tb_rop: unknown argument %s\n", argv[i]);
      return 1;
    }
  }
  if (scenario.empty()) {
    std::fprintf(stderr, "usage: rop_sim --scenario <file>\n");
    return 1;
  }

  std::ifstream f(scenario);
  if (!f) {
    std::fprintf(stderr, "tb_rop: cannot open scenario %s\n", scenario.c_str());
    return 1;
  }

  dut = new VROP;
  reset_dut();

  int job_index = 0;
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    lineno++;
    const auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream ss(line);
    std::string cmd;
    if (!(ss >> cmd)) continue;
    if (cmd == "image") {
      std::string path;
      if (!(ss >> path) || !load_image(path)) return 2;
    } else if (cmd == "job") {
      Job job;
      if (!parse_job(ss, job)) {
        std::fprintf(stderr, "tb_rop:%d: bad job\n", lineno);
        return 2;
      }
      uint32_t passed = 0, fault = 0;
      uint64_t job_cycles = 0;
      if (!run_job(job, passed, fault, job_cycles)) {
        std::printf("job %d timeout\n", job_index);
        return 3;
      }
      std::printf("job %d passed=%u fault=%u cycles=%llu\n", job_index, passed,
                  fault, (unsigned long long)job_cycles);
      std::fflush(stdout);
      job_index++;
    } else if (cmd == "dump") {
      std::string path;
      if (!(ss >> path) || !save_image(path)) return 2;
    } else {
      std::fprintf(stderr, "tb_rop:%d: unknown command '%s'\n", lineno, cmd.c_str());
      return 2;
    }
  }

  dut->final();
  delete dut;
  return 0;
}
