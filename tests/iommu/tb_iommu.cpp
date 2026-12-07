// Standalone Verilator testbench for the Aurora device IOMMU (G4.5).
//
// The TB owns a 1 MiB physical-memory image and services the two
// single-outstanding masters of the DUT (the Sv39 page walker and the
// PASID-table loader). The Python driver (tests/iommu/run_iommu.py) writes the
// image and a scenario, then compares every result against
// tests/test_iommu_model.py.
//
// Scenario file syntax (one command per line, '#' starts a comment):
//   image <path>             load the physical-memory image
//   table <base> <size>      drive io_tableBase / io_tableSize
//   table-load               pulse io_tableLoad and wait for io_tableLoaded
//   enable <0|1>             drive io_enable
//   flush                    pulse io_flush (no request in flight)
//   flush-pasid <pasid>      pulse io_flushPasid for one PASID
//   fault-clear              pulse io_faultClear
//   req <iova> <write> <pasid>
//
// For each req the TB prints:
//   req <i> paddr=0x<10 hex> fault=<0|1> code=<n> memreads=<n> cycles=<n>
//       fvalid=<0|1> fcode=<n> fpasid=<n> faddr=0x<10 hex> fwrite=<0|1>
// where `memreads` counts walker line reads issued for that request and the
// `f*` fields are the sticky fault record *after* the request.
//
// Build/run (see tests/iommu/run_iommu.py):
//   verilator --cc --exe --build --top-module DeviceIommu \
//     -Mdir hw/build/iommu/obj_dir -o iommu_sim \
//     hw/build/rtl-iommu/DeviceIommu.sv tests/iommu/tb_iommu.cpp
//   hw/build/iommu/obj_dir/iommu_sim --scenario <file>

#include "VDeviceIommu.h"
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

static constexpr uint64_t MEM_BYTES = 1ull << 20;  // 1 MiB physical image
static constexpr int MEM_LATENCY = 2;
static constexpr uint64_t MAX_REQUEST_CYCLES = 10000;

static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VDeviceIommu *dut = nullptr;
static uint64_t cycle_count = 0;

struct Pending {
  bool valid = false;
  int delay = 0;
  uint32_t data[16] = {0};
};
static Pending pend_mem;   // page-walker port
static Pending pend_pt;    // PASID-table loader port

static uint32_t get_word(uint64_t addr) {
  if (addr + 4 > MEM_BYTES) return 0;
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) v |= (uint32_t)mem[addr + i] << (8 * i);
  return v;
}

static void load_line(Pending &p, uint64_t addr) {
  std::memset(p.data, 0, sizeof(p.data));
  const uint64_t line = addr & ~63ull;
  for (int i = 0; i < 16; i++) p.data[i] = get_word(line + 4 * i);
  p.valid = true;
  p.delay = MEM_LATENCY;
}

struct Events {
  bool req_fire = false;
  bool resp_fire = false;
  bool mem_req_fire = false;
  bool pt_req_fire = false;
  bool mem_resp_fire = false;
  bool pt_resp_fire = false;
  uint64_t paddr = 0;
  int fault = 0;
  int code = 0;
};

// One clock step: drive both memory ports and the request side, sample every
// Decoupled fire, then advance the clock.
static Events tick() {
  const bool have_mem_resp = pend_mem.valid && pend_mem.delay == 0;
  const bool have_pt_resp = pend_pt.valid && pend_pt.delay == 0;

  dut->io_mem_req_ready = pend_mem.valid ? 0 : 1;
  dut->io_mem_resp_valid = have_mem_resp ? 1 : 0;
  dut->io_mem_resp_bits_id = 0;
  if (have_mem_resp)
    for (int i = 0; i < 16; i++)
      dut->io_mem_resp_bits_data[i] = pend_mem.data[i];

  dut->io_ptMem_req_ready = pend_pt.valid ? 0 : 1;
  dut->io_ptMem_resp_valid = have_pt_resp ? 1 : 0;
  dut->io_ptMem_resp_bits_id = 0;
  if (have_pt_resp)
    for (int i = 0; i < 16; i++)
      dut->io_ptMem_resp_bits_data[i] = pend_pt.data[i];

  dut->eval();

  Events e;
  e.req_fire = dut->io_req_valid && dut->io_req_ready;
  e.resp_fire = dut->io_resp_valid && dut->io_resp_ready;
  e.paddr = (uint64_t)dut->io_resp_bits_paddr;
  e.fault = (int)dut->io_resp_bits_fault;
  e.code = (int)dut->io_resp_bits_faultCode;
  e.mem_req_fire = dut->io_mem_req_valid && dut->io_mem_req_ready;
  e.pt_req_fire = dut->io_ptMem_req_valid && dut->io_ptMem_req_ready;
  e.mem_resp_fire = have_mem_resp && dut->io_mem_resp_ready;
  e.pt_resp_fire = have_pt_resp && dut->io_ptMem_resp_ready;

  const bool mem_write = dut->io_mem_req_bits_write;
  const uint64_t mem_addr = (uint64_t)dut->io_mem_req_bits_addr;
  const uint64_t mem_strb = (uint64_t)dut->io_mem_req_bits_strb;
  uint32_t mem_data[16];
  for (int i = 0; i < 16; i++) mem_data[i] = dut->io_mem_req_bits_data[i];
  const uint64_t pt_addr = (uint64_t)dut->io_ptMem_req_bits_addr;
  const bool pt_write = dut->io_ptMem_req_bits_write;

  dut->clock = 0;
  dut->eval();
  dut->clock = 1;
  dut->eval();
  cycle_count++;

  if (e.mem_resp_fire) {
    pend_mem.valid = false;
  } else if (pend_mem.valid && pend_mem.delay > 0) {
    pend_mem.delay--;
  }
  if (e.pt_resp_fire) {
    pend_pt.valid = false;
  } else if (pend_pt.valid && pend_pt.delay > 0) {
    pend_pt.delay--;
  }

  if (e.mem_req_fire) {
    if (pend_mem.valid) {
      std::fprintf(stderr, "tb_iommu: overlapping walker requests\n");
      std::exit(2);
    }
    if (mem_write) {
      for (int i = 0; i < 64; i++) {
        if (mem_strb & (1ull << i)) {
          const uint64_t a = mem_addr + i;
          if (a < MEM_BYTES)
            mem[a] = (mem_data[i / 4] >> (8 * (i % 4))) & 0xFF;
        }
      }
    } else {
      load_line(pend_mem, mem_addr);
    }
  }
  if (e.pt_req_fire) {
    if (pend_pt.valid) {
      std::fprintf(stderr, "tb_iommu: overlapping PASID-table requests\n");
      std::exit(2);
    }
    if (pt_write) {
      std::fprintf(stderr, "tb_iommu: unexpected PASID-table write\n");
      std::exit(2);
    }
    load_line(pend_pt, pt_addr);
  }

  return e;
}

static void reset_dut() {
  dut->reset = 1;
  dut->io_req_valid = 0;
  dut->io_req_bits_addr = 0;
  dut->io_req_bits_write = 0;
  dut->io_req_bits_pasid = 0;
  dut->io_resp_ready = 0;
  dut->io_mem_req_ready = 1;
  dut->io_mem_resp_valid = 0;
  dut->io_mem_resp_bits_data[0] = 0;
  dut->io_mem_resp_bits_id = 0;
  dut->io_ptMem_req_ready = 1;
  dut->io_ptMem_resp_valid = 0;
  dut->io_ptMem_resp_bits_data[0] = 0;
  dut->io_ptMem_resp_bits_id = 0;
  dut->io_enable = 0;
  dut->io_flush = 0;
  dut->io_flushPasid = 0;
  dut->io_flushPasidVal = 0;
  dut->io_tableBase = 0;
  dut->io_tableSize = 0;
  dut->io_tableLoad = 0;
  dut->io_faultClear = 0;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  tick();
  pend_mem.valid = false;
  pend_pt.valid = false;
}

struct Result {
  uint64_t paddr = 0;
  int fault = 0;
  int code = 0;
  uint64_t memreads = 0;
  uint64_t cycles = 0;
  int fvalid = 0;
  int fcode = 0;
  int fpasid = 0;
  uint64_t faddr = 0;
  int fwrite = 0;
};

static Result do_translate(uint64_t iova, int write, int pasid) {
  Result r;
  const uint64_t start = cycle_count;

  dut->io_req_valid = 1;
  dut->io_req_bits_addr = iova;
  dut->io_req_bits_write = write;
  dut->io_req_bits_pasid = pasid;
  dut->io_resp_ready = 1;

  uint64_t guard = 0;
  for (;;) {
    Events e = tick();
    r.memreads += e.mem_req_fire;
    if (e.req_fire) break;
    if (++guard > MAX_REQUEST_CYCLES) {
      std::fprintf(stderr, "tb_iommu: request 0x%llx never accepted\n",
                   (unsigned long long)iova);
      std::exit(3);
    }
  }
  dut->io_req_valid = 0;

  guard = 0;
  for (;;) {
    Events e = tick();
    r.memreads += e.mem_req_fire;
    if (e.resp_fire) {
      r.paddr = e.paddr;
      r.fault = e.fault;
      r.code = e.code;
      break;
    }
    if (++guard > MAX_REQUEST_CYCLES) {
      std::fprintf(stderr, "tb_iommu: request 0x%llx never completed\n",
                   (unsigned long long)iova);
      std::exit(3);
    }
  }
  dut->io_resp_ready = 0;
  r.cycles = cycle_count - start;

  // The fault record registers update on the response edge, so they are valid
  // after the tick that returned resp_fire.
  r.fvalid = dut->io_fault_valid;
  r.fcode = dut->io_fault_code;
  r.fpasid = dut->io_fault_pasid;
  r.faddr = (uint64_t)dut->io_fault_addr;
  r.fwrite = dut->io_fault_write;
  return r;
}

static bool load_image(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "tb_iommu: cannot open image %s\n", path.c_str());
    return false;
  }
  std::fill(mem.begin(), mem.end(), 0);
  f.read((char *)mem.data(), MEM_BYTES);
  return true;
}

static uint64_t parse_u64(const std::string &s) {
  return std::strtoull(s.c_str(), nullptr, 0);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::string scenario;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--scenario" && i + 1 < argc) {
      scenario = argv[++i];
    } else {
      std::fprintf(stderr, "tb_iommu: unknown argument %s\n", argv[i]);
      return 1;
    }
  }
  if (scenario.empty()) {
    std::fprintf(stderr, "usage: iommu_sim --scenario <file>\n");
    return 1;
  }

  std::ifstream f(scenario);
  if (!f) {
    std::fprintf(stderr, "tb_iommu: cannot open scenario %s\n", scenario.c_str());
    return 1;
  }

  dut = new VDeviceIommu;
  reset_dut();

  uint64_t req_index = 0;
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
    } else if (cmd == "table") {
      std::string base;
      int size = 0;
      if (!(ss >> base >> size)) return 2;
      dut->io_tableBase = parse_u64(base);
      dut->io_tableSize = size & 0xF;
    } else if (cmd == "table-load") {
      const uint64_t start = cycle_count;
      uint64_t reads = 0;
      dut->io_tableLoad = 1;
      tick();
      dut->io_tableLoad = 0;
      uint64_t guard = 0;
      while (!dut->io_tableLoaded) {
        // tick() returns the fires of the cycle it runs; accumulate.
        Events e = tick();
        reads += e.pt_req_fire;
        if (++guard > MAX_REQUEST_CYCLES) {
          std::fprintf(stderr, "tb_iommu: PASID table never loaded\n");
          return 3;
        }
      }
      std::printf("table-load reads=%llu cycles=%llu loaded=%d\n",
                  (unsigned long long)reads,
                  (unsigned long long)(cycle_count - start),
                  (int)dut->io_tableLoaded);
    } else if (cmd == "enable") {
      int v = 0;
      if (!(ss >> v)) return 2;
      dut->io_enable = v ? 1 : 0;
    } else if (cmd == "flush") {
      dut->io_flush = 1;
      tick();
      dut->io_flush = 0;
      tick();
    } else if (cmd == "flush-pasid") {
      std::string v;
      if (!(ss >> v)) return 2;
      dut->io_flushPasidVal = parse_u64(v) & 0x7;
      dut->io_flushPasid = 1;
      tick();
      dut->io_flushPasid = 0;
      tick();
    } else if (cmd == "fault-clear") {
      dut->io_faultClear = 1;
      tick();
      dut->io_faultClear = 0;
      tick();
    } else if (cmd == "req") {
      std::string addr;
      int write = 0, pasid = 0;
      if (!(ss >> addr >> write >> pasid)) {
        std::fprintf(stderr, "tb_iommu:%d: bad req\n", lineno);
        return 2;
      }
      Result r = do_translate(parse_u64(addr), write, pasid);
      std::printf("req %llu paddr=0x%010llx fault=%d code=%d memreads=%llu "
                  "cycles=%llu fvalid=%d fcode=%d fpasid=%d faddr=0x%010llx "
                  "fwrite=%d\n",
                  (unsigned long long)req_index,
                  (unsigned long long)r.paddr, r.fault, r.code,
                  (unsigned long long)r.memreads,
                  (unsigned long long)r.cycles,
                  r.fvalid, r.fcode, r.fpasid,
                  (unsigned long long)r.faddr, r.fwrite);
      req_index++;
    } else {
      std::fprintf(stderr, "tb_iommu:%d: unknown command %s\n", lineno,
                   cmd.c_str());
      return 2;
    }
  }

  std::printf("done requests=%llu cycles=%llu\n",
              (unsigned long long)req_index,
              (unsigned long long)cycle_count);
  delete dut;
  return 0;
}
