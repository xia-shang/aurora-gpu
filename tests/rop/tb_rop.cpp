// Standalone Verilator testbench for the Aurora ROP (G6.4 ROP v2).
//
// Drives the ROP's AuroraMemPort from a 2048-line (128 KiB) backing store with
// a fixed response latency, runs the jobs listed in a scenario file, and dumps
// the memory image after each job. The Python driver (tests/rop/run_rop.py)
// generates the scenario/image and compares every dump against
// tests/test_rop_model.py.
//
// Scenario file syntax (one command per line, '#' starts a comment):
//   image <path>            load the 128 KiB initial memory image
//   job <fragBase> <colorBase> <depthBase> <fragCount> <width> <height>
//       <depthEnable> <depthWrite> <depthFunc> <blendMode> <writeMask>
//       [colorFormat depthFormat stencilEnable stencilFunc stencilRef
//        stencilReadMask stencilWriteMask sfail zfail zpass stencilBase
//        clearMask clearColor0 clearColor1 clearDepth clearStencil
//        samples sampleMask resolveBase resolveEnable
//        earlyZ countOut depthBoundsEnable depthBoundsMin depthBoundsMax
//        depthBias hizEnable
//        resolveBase1 resolveBase2 resolveBase3
//        clearColor0_1 clearColor0_2 clearColor0_3
//        alphaToCoverage alphaToOne]
//   dump <path>             write the current 128 KiB memory image
//
// The optional job fields implement the G6.4 additions; missing fields keep
// the legacy RGBA8/D24/no-stencil/no-clear defaults.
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

static constexpr uint64_t MEM_BYTES = 2048ull * 64;  // 2048 lines = 128 KiB
static constexpr int MEM_LATENCY = 2;
static constexpr uint64_t MAX_JOB_CYCLES = 400000;

static std::vector<uint8_t> mem(MEM_BYTES, 0);
static VROP *dut = nullptr;
static uint64_t cycle_count = 0;

struct Pending {
  bool valid = false;
  int delay = 0;
  uint32_t data[16] = {0};
};

static Pending pend;

#ifdef AURORA_ROP_WIDE_TB
static uint32_t full_jobs = 0, full_groups = 0, full_fast_frags = 0;
static uint32_t full_fallback_frags = 0, full_hazards = 0;
static uint32_t full_collisions = 0, full_rejects = 0;
#endif
#ifdef AURORA_ROP_ATOM_TB
static uint32_t atom_jobs = 0, atom_fast_jobs = 0, atom_groups = 0;
static uint32_t atom_fast_frags = 0, atom_serial_frags = 0;
static uint32_t atom_fallback_jobs = 0, atom_fallback_frags = 0;
static uint32_t atom_line_loads = 0, atom_line_hits = 0;
static uint32_t atom_line_writes = 0, atom_hazard_groups = 0;
static uint32_t atom_collisions = 0, atom_updates = 0;
static uint32_t atom_mask_skips = 0, atom_cas_ok = 0, atom_cas_fail = 0;
static uint32_t atom_rejects = 0;
#endif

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

static void clear_cfg() {
  dut->io_start = 0;
  dut->io_memFault = 0;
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
  dut->io_cfg_colorFormat = 0;
  dut->io_cfg_depthFormat = 0;
  dut->io_cfg_stencilEnable = 0;
  dut->io_cfg_stencilFunc = 0;
  dut->io_cfg_stencilRef = 0;
  dut->io_cfg_stencilReadMask = 0xFF;
  dut->io_cfg_stencilWriteMask = 0xFF;
  dut->io_cfg_stencilSfail = 0;
  dut->io_cfg_stencilZfail = 0;
  dut->io_cfg_stencilZpass = 0;
  dut->io_cfg_stencilBase = 0;
  dut->io_cfg_clearMask = 0;
  dut->io_cfg_clearColor0 = 0;
  dut->io_cfg_clearColor1 = 0;
  dut->io_cfg_clearDepth = 0;
  dut->io_cfg_clearStencil = 0;
  dut->io_cfg_samples = 1;
  dut->io_cfg_sampleMask = 0xF;
  dut->io_cfg_resolveBase = 0;
  dut->io_cfg_resolveBase1 = 0;
  dut->io_cfg_resolveBase2 = 0;
  dut->io_cfg_resolveBase3 = 0;
  dut->io_cfg_resolveEnable = 0;
  dut->io_cfg_earlyZ = 0;
  dut->io_cfg_countOut = 0;
  dut->io_cfg_depthBoundsEnable = 0;
  dut->io_cfg_depthBoundsMin = 0;
  dut->io_cfg_depthBoundsMax = 0xFFFFFFFFu;
  dut->io_cfg_depthBias = 0;
  dut->io_cfg_hizEnable = 0;
  dut->io_cfg_colorCount = 1;
  dut->io_cfg_colorBase1 = 0;
  dut->io_cfg_colorBase2 = 0;
  dut->io_cfg_colorBase3 = 0;
  dut->io_cfg_colorFormat1 = 0;
  dut->io_cfg_colorFormat2 = 0;
  dut->io_cfg_colorFormat3 = 0;
  dut->io_cfg_blendMode1 = 0;
  dut->io_cfg_blendMode2 = 0;
  dut->io_cfg_blendMode3 = 0;
  dut->io_cfg_writeMask1 = 0xF;
  dut->io_cfg_writeMask2 = 0xF;
  dut->io_cfg_writeMask3 = 0xF;
  dut->io_cfg_clearColor0_1 = 0;
  dut->io_cfg_clearColor0_2 = 0;
  dut->io_cfg_clearColor0_3 = 0;
  dut->io_cfg_queryAddr = 0;
  dut->io_cfg_resolveDepthMode = 0;
  dut->io_cfg_resolveStencilMode = 0;
  dut->io_cfg_resolveDepthBase = 0;
  dut->io_cfg_resolveStencilBase = 0;
  dut->io_cfg_alphaToCoverage = 0;
  dut->io_cfg_alphaToOne = 0;
  dut->io_cfg_wideMode = 0;
  dut->io_cfg_wideGroup = 0;
  dut->io_cfg_wide3Mode = 0;
#ifdef AURORA_ROP_WIDE_TB
  dut->io_cfg_wide4Mode = 0;
  dut->io_cfg_wide4NormalMode = 0;
  dut->io_cfg_wide4Reserved = 0;
  dut->io_cfg_fullCtl = 0;
  dut->io_cfg_fullBlend0 = 0;
  dut->io_cfg_fullBlend1 = 0;
  dut->io_cfg_fullBlend2 = 0;
  dut->io_cfg_fullBlend3 = 0;
  dut->io_cfg_fullConst = 0;
  dut->io_cfg_fullPartial = 0;
  dut->io_cfg_fullResolve = 0;
#endif
#ifdef AURORA_ROP_ATOM_TB
  dut->io_cfg_atomMode = 0;
  dut->io_cfg_atomFormat = 0;
  dut->io_cfg_atomOp = 0;
  dut->io_cfg_atomReserved = 0;
#endif
}

static void reset_dut() {
  dut->reset = 1;
  clear_cfg();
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
  uint32_t color_format = 0;
  uint32_t depth_format = 0;
  uint32_t stencil_enable = 0;
  uint32_t stencil_func = 0;
  uint32_t stencil_ref = 0;
  uint32_t stencil_read_mask = 0xFF;
  uint32_t stencil_write_mask = 0xFF;
  uint32_t stencil_sfail = 0;
  uint32_t stencil_zfail = 0;
  uint32_t stencil_zpass = 0;
  uint64_t stencil_base = 0;
  uint32_t clear_mask = 0;
  uint32_t clear_color0 = 0;
  uint32_t clear_color1 = 0;
  uint32_t clear_color0_hi = 0;
  uint32_t clear_color1_hi = 0;
  uint32_t clear_depth = 0;
  uint32_t clear_stencil = 0;
  uint32_t samples = 1;
  uint32_t sample_mask = 0xF;
  uint32_t color_count = 1;
  uint64_t resolve_base = 0;
  uint64_t resolve_base1 = 0;
  uint64_t resolve_base2 = 0;
  uint64_t resolve_base3 = 0;
  uint32_t resolve_enable = 0;
  uint32_t clear_color0_1 = 0;
  uint32_t clear_color0_2 = 0;
  uint32_t clear_color0_3 = 0;
  uint64_t query_addr = 0;
  uint32_t resolve_depth_mode = 0;
  uint32_t resolve_stencil_mode = 0;
  uint64_t resolve_depth_base = 0;
  uint64_t resolve_stencil_base = 0;
  uint32_t alpha_to_coverage = 0;
  uint32_t alpha_to_one = 0;
  uint32_t wide_mode = 0;
  uint32_t wide_group = 0;
  uint32_t wide3_mode = 0;
  uint32_t wide4_mode = 0;
  uint32_t wide4_normal_mode = 0;
  uint32_t wide4_reserved = 0;
  uint32_t atom_mode = 0;
  uint32_t atom_format = 0;
  uint32_t atom_op = 0;
  uint32_t atom_reserved = 0;
  uint32_t color_base1 = 0;
  uint32_t write_mask1 = 0xF;
  uint32_t early_z = 0;
  uint64_t count_out = 0;
  uint32_t depth_bounds_enable = 0;
  uint32_t depth_bounds_min = 0;
  uint32_t depth_bounds_max = 0xFFFFFFFFu;
  int32_t depth_bias = 0;
  uint32_t hiz_enable = 0;
  uint32_t color_base2 = 0;
  uint32_t color_base3 = 0;
  uint32_t color_format1 = 0;
  uint32_t color_format2 = 0;
  uint32_t color_format3 = 0;
  uint32_t blend_mode1 = 0;
  uint32_t blend_mode2 = 0;
  uint32_t blend_mode3 = 0;
  uint32_t write_mask2 = 0xF;
  uint32_t write_mask3 = 0xF;
  uint32_t full_ctl = 0;
  uint32_t full_blend0 = 0;
  uint32_t full_blend1 = 0;
  uint32_t full_blend2 = 0;
  uint32_t full_blend3 = 0;
  uint32_t full_const = 0;
  uint32_t full_partial = 0;
  uint32_t full_resolve = 0;
};

static bool run_job(const Job &job, uint32_t &passed, uint32_t &fault,
                    uint32_t &cleared, uint32_t &lines, uint64_t &job_cycles,
                    uint32_t &z_tested, uint32_t &z_rejected,
                    uint32_t &z_shaded, uint32_t &z_cycles,
                    uint32_t &hz_tiles, uint32_t &hz_tiles_rejected,
                    uint32_t &hz_frags_skipped, uint32_t &hz_cycles,
                    uint32_t &hz_l1_tiles, uint32_t &hz_l1_rejected,
                    uint32_t &hz_l2_tiles, uint32_t &hz_l2_rejected,
                    uint32_t &hz_levels, uint32_t &wide_jobs,
                    uint32_t &wide_fast_jobs, uint32_t &wide_pairs,
                    uint32_t &wide_fast_frags, uint32_t &wide_fallback_frags,
                    uint32_t &wide_hazard_pairs, uint32_t &wide_collisions,
                    uint32_t &wide_color_skips,
                    uint32_t &wide2_fast_jobs, uint32_t &wide2_quads,
                    uint32_t &wide2_fast_frags,
                    uint32_t &wide2_fallback_frags,
                    uint32_t &wide2_hazard_quads,
                    uint32_t &wide2_collisions,
                    uint32_t &wide3_jobs, uint32_t &wide3_fast_jobs,
                    uint32_t &wide3_groups, uint32_t &wide3_fast_frags,
                    uint32_t &wide3_passed_frags,
                    uint32_t &wide3_fallback_frags,
                    uint32_t &wide3_hazard_groups,
                    uint32_t &wide3_collisions,
                    uint32_t &wide4_jobs, uint32_t &wide4_fast_jobs,
                    uint32_t &wide4_groups, uint32_t &wide4_fast_frags,
                    uint32_t &wide4_passed_frags,
                    uint32_t &wide4_rejected_frags,
                    uint32_t &wide4_fallback_frags,
                    uint32_t &wide4_hazard_groups,
                    uint32_t &wide4_collisions,
                    uint32_t &wide4_hz_skips) {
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
  dut->io_cfg_colorFormat = job.color_format;
  dut->io_cfg_depthFormat = job.depth_format;
  dut->io_cfg_stencilEnable = job.stencil_enable;
  dut->io_cfg_stencilFunc = job.stencil_func;
  dut->io_cfg_stencilRef = job.stencil_ref;
  dut->io_cfg_stencilReadMask = job.stencil_read_mask;
  dut->io_cfg_stencilWriteMask = job.stencil_write_mask;
  dut->io_cfg_stencilSfail = job.stencil_sfail;
  dut->io_cfg_stencilZfail = job.stencil_zfail;
  dut->io_cfg_stencilZpass = job.stencil_zpass;
  dut->io_cfg_stencilBase = job.stencil_base;
  dut->io_cfg_clearMask = job.clear_mask;
  dut->io_cfg_clearColor0 = ((uint64_t)job.clear_color0_hi << 32) |
                            job.clear_color0;
  dut->io_cfg_clearColor1 = ((uint64_t)job.clear_color1_hi << 32) |
                            job.clear_color1;
  dut->io_cfg_clearDepth = job.clear_depth;
  dut->io_cfg_clearStencil = job.clear_stencil;
  dut->io_cfg_samples = job.samples;
  dut->io_cfg_sampleMask = job.sample_mask;
  dut->io_cfg_colorCount = job.color_count;
  dut->io_cfg_colorBase1 = job.color_base1;
  dut->io_cfg_colorBase2 = job.color_base2;
  dut->io_cfg_colorBase3 = job.color_base3;
  dut->io_cfg_colorFormat1 = job.color_format1;
  dut->io_cfg_colorFormat2 = job.color_format2;
  dut->io_cfg_colorFormat3 = job.color_format3;
  dut->io_cfg_blendMode1 = job.blend_mode1;
  dut->io_cfg_blendMode2 = job.blend_mode2;
  dut->io_cfg_blendMode3 = job.blend_mode3;
  dut->io_cfg_writeMask1 = job.write_mask1;
  dut->io_cfg_writeMask2 = job.write_mask2;
  dut->io_cfg_writeMask3 = job.write_mask3;
  dut->io_cfg_resolveBase = job.resolve_base;
  dut->io_cfg_resolveBase1 = job.resolve_base1;
  dut->io_cfg_resolveBase2 = job.resolve_base2;
  dut->io_cfg_resolveBase3 = job.resolve_base3;
  dut->io_cfg_resolveEnable = job.resolve_enable;
  dut->io_cfg_clearColor0_1 = job.clear_color0_1;
  dut->io_cfg_clearColor0_2 = job.clear_color0_2;
  dut->io_cfg_clearColor0_3 = job.clear_color0_3;
  dut->io_cfg_queryAddr = job.query_addr;
  dut->io_cfg_earlyZ = job.early_z;
  dut->io_cfg_countOut = job.count_out;
  dut->io_cfg_depthBoundsEnable = job.depth_bounds_enable;
  dut->io_cfg_depthBoundsMin = job.depth_bounds_min;
  dut->io_cfg_depthBoundsMax = job.depth_bounds_max;
  dut->io_cfg_depthBias = job.depth_bias;
  dut->io_cfg_hizEnable = job.hiz_enable;
  dut->io_cfg_resolveDepthMode = job.resolve_depth_mode;
  dut->io_cfg_resolveStencilMode = job.resolve_stencil_mode;
  dut->io_cfg_resolveDepthBase = job.resolve_depth_base;
  dut->io_cfg_resolveStencilBase = job.resolve_stencil_base;
  dut->io_cfg_alphaToCoverage = job.alpha_to_coverage;
  dut->io_cfg_alphaToOne = job.alpha_to_one;
  dut->io_cfg_wideMode = job.wide_mode;
  dut->io_cfg_wideGroup = job.wide_group;
  dut->io_cfg_wide3Mode = job.wide3_mode;
#ifdef AURORA_ROP_WIDE_TB
  dut->io_cfg_wide4Mode = job.wide4_mode;
  dut->io_cfg_wide4NormalMode = job.wide4_normal_mode;
  dut->io_cfg_wide4Reserved = job.wide4_reserved != 0;
  dut->io_cfg_fullCtl = job.full_ctl;
  dut->io_cfg_fullBlend0 = job.full_blend0;
  dut->io_cfg_fullBlend1 = job.full_blend1;
  dut->io_cfg_fullBlend2 = job.full_blend2;
  dut->io_cfg_fullBlend3 = job.full_blend3;
  dut->io_cfg_fullConst = job.full_const;
  dut->io_cfg_fullPartial = job.full_partial;
  dut->io_cfg_fullResolve = job.full_resolve;
#endif
#ifdef AURORA_ROP_ATOM_TB
  dut->io_cfg_atomMode = job.atom_mode & 3u;
  dut->io_cfg_atomFormat = job.atom_format & 7u;
  dut->io_cfg_atomOp = job.atom_op & 0xFu;
  dut->io_cfg_atomReserved = job.atom_reserved & 1u;
#endif
  dut->io_start = 1;
  step();
  dut->io_start = 0;

  const uint64_t start = cycle_count;
  for (;;) {
    step();
    if (dut->io_done) {
      passed = dut->io_passed;
      fault = dut->io_fault;
      cleared = dut->io_cleared;
      lines = dut->io_clearLines;
      z_tested = dut->io_zTested;
      z_rejected = dut->io_zRejected;
      z_shaded = dut->io_zShaded;
      z_cycles = dut->io_zCycles;
      hz_tiles = dut->io_zHzTiles;
      hz_tiles_rejected = dut->io_zHzTilesRejected;
      hz_frags_skipped = dut->io_zHzFragsSkipped;
      hz_cycles = dut->io_zHzCycles;
      hz_l1_tiles = dut->io_zHzL1Tiles;
      hz_l1_rejected = dut->io_zHzL1TilesRejected;
      hz_l2_tiles = dut->io_zHzL2Tiles;
      hz_l2_rejected = dut->io_zHzL2TilesRejected;
      hz_levels = dut->io_zHzLevels;
      wide_jobs = dut->io_wideJobs;
      wide_fast_jobs = dut->io_wideFastJobs;
      wide_pairs = dut->io_widePairs;
      wide_fast_frags = dut->io_wideFastFrags;
      wide_fallback_frags = dut->io_wideFallbackFrags;
      wide_hazard_pairs = dut->io_wideHazardPairs;
      wide_collisions = dut->io_wideCollisions;
      wide_color_skips = dut->io_wideColorSkips;
      wide2_fast_jobs = dut->io_wide2FastJobs;
      wide2_quads = dut->io_wide2Quads;
      wide2_fast_frags = dut->io_wide2FastFrags;
      wide2_fallback_frags = dut->io_wide2FallbackFrags;
      wide2_hazard_quads = dut->io_wide2HazardQuads;
      wide2_collisions = dut->io_wide2Collisions;
      wide3_jobs = dut->io_wide3Jobs;
      wide3_fast_jobs = dut->io_wide3FastJobs;
      wide3_groups = dut->io_wide3Groups;
      wide3_fast_frags = dut->io_wide3FastFrags;
      wide3_passed_frags = dut->io_wide3PassedFrags;
      wide3_fallback_frags = dut->io_wide3FallbackFrags;
      wide3_hazard_groups = dut->io_wide3HazardGroups;
      wide3_collisions = dut->io_wide3Collisions;
#ifdef AURORA_ROP_WIDE_TB
      wide4_jobs = dut->io_wide4Jobs;
      wide4_fast_jobs = dut->io_wide4FastJobs;
      wide4_groups = dut->io_wide4Groups;
      wide4_fast_frags = dut->io_wide4FastFrags;
      wide4_passed_frags = dut->io_wide4PassedFrags;
      wide4_rejected_frags = dut->io_wide4RejectedFrags;
      wide4_fallback_frags = dut->io_wide4FallbackFrags;
      wide4_hazard_groups = dut->io_wide4HazardGroups;
      wide4_collisions = dut->io_wide4Collisions;
      wide4_hz_skips = dut->io_wide4HzSkips;
      full_jobs = dut->io_fullJobs;
      full_groups = dut->io_fullGroups;
      full_fast_frags = dut->io_fullFastFrags;
      full_fallback_frags = dut->io_fullFallbackFrags;
      full_hazards = dut->io_fullHazards;
      full_collisions = dut->io_fullCollisions;
      full_rejects = dut->io_fullRejects;
#endif
#ifdef AURORA_ROP_ATOM_TB
      atom_jobs = dut->io_atomJobs;
      atom_fast_jobs = dut->io_atomFastJobs;
      atom_groups = dut->io_atomGroups;
      atom_fast_frags = dut->io_atomFastFrags;
      atom_serial_frags = dut->io_atomSerialFrags;
      atom_fallback_jobs = dut->io_atomFallbackJobs;
      atom_fallback_frags = dut->io_atomFallbackFrags;
      atom_line_loads = dut->io_atomLineLoads;
      atom_line_hits = dut->io_atomLineHits;
      atom_line_writes = dut->io_atomLineWrites;
      atom_hazard_groups = dut->io_atomHazardGroups;
      atom_collisions = dut->io_atomCollisions;
      atom_updates = dut->io_atomUpdates;
      atom_mask_skips = dut->io_atomMaskSkips;
      atom_cas_ok = dut->io_atomCasOk;
      atom_cas_fail = dut->io_atomCasFail;
      atom_rejects = dut->io_atomRejects;
#endif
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

// Optional G6.4 job fields; a missing token leaves the legacy default.
static void opt_u64(std::istringstream &ss, uint64_t &value) {
  uint64_t v;
  if (ss >> v) value = v;
}

static bool parse_job(std::istringstream &ss, Job &job) {
  if (!(ss >> job.frag_base >> job.color_base >> job.depth_base >>
        job.frag_count >> job.width >> job.height >>
        job.depth_enable >> job.depth_write >> job.depth_func >>
        job.blend_mode >> job.write_mask)) {
    return false;
  }
  uint64_t v;
  v = job.color_format; opt_u64(ss, v); job.color_format = (uint32_t)v;
  v = job.depth_format; opt_u64(ss, v); job.depth_format = (uint32_t)v;
  v = job.stencil_enable; opt_u64(ss, v); job.stencil_enable = (uint32_t)v;
  v = job.stencil_func; opt_u64(ss, v); job.stencil_func = (uint32_t)v;
  v = job.stencil_ref; opt_u64(ss, v); job.stencil_ref = (uint32_t)v;
  v = job.stencil_read_mask; opt_u64(ss, v); job.stencil_read_mask = (uint32_t)v;
  v = job.stencil_write_mask; opt_u64(ss, v); job.stencil_write_mask = (uint32_t)v;
  v = job.stencil_sfail; opt_u64(ss, v); job.stencil_sfail = (uint32_t)v;
  v = job.stencil_zfail; opt_u64(ss, v); job.stencil_zfail = (uint32_t)v;
  v = job.stencil_zpass; opt_u64(ss, v); job.stencil_zpass = (uint32_t)v;
  opt_u64(ss, job.stencil_base);
  v = job.clear_mask; opt_u64(ss, v); job.clear_mask = (uint32_t)v;
  v = job.clear_color0; opt_u64(ss, v); job.clear_color0 = (uint32_t)v;
  v = job.clear_color1; opt_u64(ss, v); job.clear_color1 = (uint32_t)v;
  v = job.clear_depth; opt_u64(ss, v); job.clear_depth = (uint32_t)v;
  v = job.clear_stencil; opt_u64(ss, v); job.clear_stencil = (uint32_t)v;
  v = job.samples; opt_u64(ss, v); job.samples = (uint32_t)v;
  v = job.sample_mask; opt_u64(ss, v); job.sample_mask = (uint32_t)v;
  opt_u64(ss, job.resolve_base);
  v = job.resolve_enable; opt_u64(ss, v); job.resolve_enable = (uint32_t)v;
  v = job.early_z; opt_u64(ss, v); job.early_z = (uint32_t)v;
  opt_u64(ss, job.count_out);
  v = job.depth_bounds_enable; opt_u64(ss, v);
  job.depth_bounds_enable = (uint32_t)v;
  v = job.depth_bounds_min; opt_u64(ss, v); job.depth_bounds_min = (uint32_t)v;
  v = job.depth_bounds_max; opt_u64(ss, v); job.depth_bounds_max = (uint32_t)v;
  uint64_t bias = 0;
  if (ss >> bias) job.depth_bias = (int32_t)bias;
  v = job.hiz_enable; opt_u64(ss, v); job.hiz_enable = (uint32_t)v;
  opt_u64(ss, job.resolve_base1);
  opt_u64(ss, job.resolve_base2);
  opt_u64(ss, job.resolve_base3);
  v = job.clear_color0_1; opt_u64(ss, v);
  job.clear_color0_1 = (uint32_t)v;
  v = job.clear_color0_2; opt_u64(ss, v);
  job.clear_color0_2 = (uint32_t)v;
  v = job.clear_color0_3; opt_u64(ss, v);
  job.clear_color0_3 = (uint32_t)v;
  opt_u64(ss, job.query_addr);
  v = job.resolve_depth_mode; opt_u64(ss, v);
  job.resolve_depth_mode = (uint32_t)v;
  v = job.resolve_stencil_mode; opt_u64(ss, v);
  job.resolve_stencil_mode = (uint32_t)v;
  opt_u64(ss, job.resolve_depth_base);
  opt_u64(ss, job.resolve_stencil_base);
  v = job.alpha_to_coverage; opt_u64(ss, v);
  job.alpha_to_coverage = (uint32_t)v;
  v = job.alpha_to_one; opt_u64(ss, v);
  job.alpha_to_one = (uint32_t)v;
  v = job.wide_mode; opt_u64(ss, v);
  job.wide_mode = (uint32_t)v;
  v = job.wide_group; opt_u64(ss, v);
  job.wide_group = (uint32_t)v;
  v = job.wide3_mode; opt_u64(ss, v);
  job.wide3_mode = (uint32_t)v;
  v = job.wide4_mode; opt_u64(ss, v);
  job.wide4_mode = (uint32_t)v;
  v = job.color_count; opt_u64(ss, v);
  job.color_count = (uint32_t)v;
  v = job.atom_mode; opt_u64(ss, v);
  job.atom_mode = (uint32_t)v;
  v = job.atom_format; opt_u64(ss, v);
  job.atom_format = (uint32_t)v;
  v = job.atom_op; opt_u64(ss, v);
  job.atom_op = (uint32_t)v;
  v = job.atom_reserved; opt_u64(ss, v);
  job.atom_reserved = (uint32_t)v;
  v = job.color_base1; opt_u64(ss, v);
  job.color_base1 = (uint32_t)v;
  v = job.write_mask1; opt_u64(ss, v);
  job.write_mask1 = (uint32_t)v;
  v = job.wide4_normal_mode; opt_u64(ss, v);
  job.wide4_normal_mode = (uint32_t)v;
  v = job.wide4_reserved; opt_u64(ss, v);
  job.wide4_reserved = (uint32_t)v;
  v = job.color_base2; opt_u64(ss, v); job.color_base2 = (uint32_t)v;
  v = job.color_base3; opt_u64(ss, v); job.color_base3 = (uint32_t)v;
  v = job.color_format1; opt_u64(ss, v); job.color_format1 = (uint32_t)v;
  v = job.color_format2; opt_u64(ss, v); job.color_format2 = (uint32_t)v;
  v = job.color_format3; opt_u64(ss, v); job.color_format3 = (uint32_t)v;
  v = job.blend_mode1; opt_u64(ss, v); job.blend_mode1 = (uint32_t)v;
  v = job.blend_mode2; opt_u64(ss, v); job.blend_mode2 = (uint32_t)v;
  v = job.blend_mode3; opt_u64(ss, v); job.blend_mode3 = (uint32_t)v;
  v = job.write_mask2; opt_u64(ss, v); job.write_mask2 = (uint32_t)v;
  v = job.write_mask3; opt_u64(ss, v); job.write_mask3 = (uint32_t)v;
  v = job.full_ctl; opt_u64(ss, v); job.full_ctl = (uint32_t)v;
  v = job.full_blend0; opt_u64(ss, v); job.full_blend0 = (uint32_t)v;
  v = job.full_blend1; opt_u64(ss, v); job.full_blend1 = (uint32_t)v;
  v = job.full_blend2; opt_u64(ss, v); job.full_blend2 = (uint32_t)v;
  v = job.full_blend3; opt_u64(ss, v); job.full_blend3 = (uint32_t)v;
  v = job.full_const; opt_u64(ss, v); job.full_const = (uint32_t)v;
  v = job.full_partial; opt_u64(ss, v); job.full_partial = (uint32_t)v;
  v = job.full_resolve; opt_u64(ss, v); job.full_resolve = (uint32_t)v;
  v = job.clear_color0_hi; opt_u64(ss, v);
  job.clear_color0_hi = (uint32_t)v;
  v = job.clear_color1_hi; opt_u64(ss, v);
  job.clear_color1_hi = (uint32_t)v;
  return true;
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
      uint32_t passed = 0, fault = 0, cleared = 0, lines = 0;
      uint32_t z_tested = 0, z_rejected = 0, z_shaded = 0, z_cycles = 0;
      uint32_t hz_tiles = 0, hz_tiles_rejected = 0, hz_skipped = 0,
               hz_cycles = 0;
      uint32_t hz_l1_tiles = 0, hz_l1_rejected = 0, hz_l2_tiles = 0,
               hz_l2_rejected = 0, hz_levels = 0;
      uint32_t wide_jobs = 0, wide_fast_jobs = 0, wide_pairs = 0;
      uint32_t wide_fast_frags = 0, wide_fallback_frags = 0;
      uint32_t wide_hazard_pairs = 0, wide_collisions = 0,
               wide_color_skips = 0;
      uint32_t wide2_fast_jobs = 0, wide2_quads = 0, wide2_fast_frags = 0;
      uint32_t wide2_fallback_frags = 0, wide2_hazard_quads = 0,
               wide2_collisions = 0;
      uint32_t wide3_jobs = 0, wide3_fast_jobs = 0, wide3_groups = 0;
      uint32_t wide3_fast_frags = 0, wide3_passed_frags = 0;
      uint32_t wide3_fallback_frags = 0, wide3_hazard_groups = 0;
      uint32_t wide3_collisions = 0;
      uint32_t wide4_jobs = 0, wide4_fast_jobs = 0, wide4_groups = 0;
      uint32_t wide4_fast_frags = 0, wide4_passed_frags = 0;
      uint32_t wide4_rejected_frags = 0, wide4_fallback_frags = 0;
      uint32_t wide4_hazard_groups = 0, wide4_collisions = 0;
      uint32_t wide4_hz_skips = 0;
      uint64_t job_cycles = 0;
      if (!run_job(job, passed, fault, cleared, lines, job_cycles,
                   z_tested, z_rejected, z_shaded, z_cycles, hz_tiles,
                   hz_tiles_rejected, hz_skipped, hz_cycles, hz_l1_tiles,
                   hz_l1_rejected, hz_l2_tiles, hz_l2_rejected, hz_levels,
                   wide_jobs, wide_fast_jobs, wide_pairs, wide_fast_frags,
                   wide_fallback_frags, wide_hazard_pairs, wide_collisions,
                   wide_color_skips, wide2_fast_jobs, wide2_quads,
                   wide2_fast_frags, wide2_fallback_frags, wide2_hazard_quads,
                   wide2_collisions, wide3_jobs, wide3_fast_jobs,
                   wide3_groups, wide3_fast_frags, wide3_passed_frags,
                   wide3_fallback_frags, wide3_hazard_groups,
                   wide3_collisions, wide4_jobs, wide4_fast_jobs,
                   wide4_groups, wide4_fast_frags, wide4_passed_frags,
                   wide4_rejected_frags, wide4_fallback_frags,
                   wide4_hazard_groups, wide4_collisions,
                   wide4_hz_skips)) {
        std::printf("job %d timeout\n", job_index);
        return 3;
      }
#ifdef AURORA_ROP_WIDE_TB
      std::printf("job %d passed=%u fault=%u cleared=%u lines=%u cycles=%llu "
                  "ez=%u/%u/%u ezcycles=%u hz=%u/%u/%u/%u "
                  "hz1=%u/%u hz2=%u/%u hzl=%u "
                  "wide=%u/%u/%u/%u/%u/%u/%u/%u "
                  "wide2=%u/%u/%u/%u/%u/%u "
                  "wide3=%u/%u/%u/%u/%u/%u/%u/%u "
                  "wide4=%u/%u/%u/%u/%u/%u/%u/%u/%u/%u "
                  "full=%u/%u/%u/%u/%u/%u/%u\n",
                  job_index, passed, fault, cleared, lines,
                  (unsigned long long)job_cycles, z_tested, z_rejected,
                  z_shaded, z_cycles, hz_tiles, hz_tiles_rejected, hz_skipped,
                  hz_cycles, hz_l1_tiles, hz_l1_rejected, hz_l2_tiles,
                  hz_l2_rejected, hz_levels, wide_jobs, wide_fast_jobs,
                  wide_pairs, wide_fast_frags, wide_fallback_frags,
                  wide_hazard_pairs, wide_collisions, wide_color_skips,
                  wide2_fast_jobs, wide2_quads, wide2_fast_frags,
                  wide2_fallback_frags, wide2_hazard_quads,
                  wide2_collisions, wide3_jobs, wide3_fast_jobs,
                  wide3_groups, wide3_fast_frags, wide3_passed_frags,
                  wide3_fallback_frags, wide3_hazard_groups,
                  wide3_collisions, wide4_jobs, wide4_fast_jobs,
                  wide4_groups, wide4_fast_frags, wide4_passed_frags,
                  wide4_rejected_frags, wide4_fallback_frags,
                  wide4_hazard_groups, wide4_collisions, wide4_hz_skips,
                  full_jobs, full_groups, full_fast_frags,
                  full_fallback_frags, full_hazards, full_collisions,
                  full_rejects);
#else
      std::printf("job %d passed=%u fault=%u cleared=%u lines=%u cycles=%llu "
                  "ez=%u/%u/%u ezcycles=%u hz=%u/%u/%u/%u "
                  "hz1=%u/%u hz2=%u/%u hzl=%u "
                  "wide=%u/%u/%u/%u/%u/%u/%u/%u "
                  "wide2=%u/%u/%u/%u/%u/%u "
                  "wide3=%u/%u/%u/%u/%u/%u/%u/%u\n",
                  job_index, passed, fault, cleared, lines,
                  (unsigned long long)job_cycles, z_tested, z_rejected,
                  z_shaded, z_cycles, hz_tiles, hz_tiles_rejected, hz_skipped,
                  hz_cycles, hz_l1_tiles, hz_l1_rejected, hz_l2_tiles,
                  hz_l2_rejected, hz_levels, wide_jobs, wide_fast_jobs,
                  wide_pairs, wide_fast_frags, wide_fallback_frags,
                  wide_hazard_pairs, wide_collisions, wide_color_skips,
                  wide2_fast_jobs, wide2_quads, wide2_fast_frags,
                  wide2_fallback_frags, wide2_hazard_quads,
                  wide2_collisions, wide3_jobs, wide3_fast_jobs,
                  wide3_groups, wide3_fast_frags, wide3_passed_frags,
                  wide3_fallback_frags, wide3_hazard_groups,
                  wide3_collisions);
#endif
#ifdef AURORA_ROP_ATOM_TB
      std::printf(" atom=%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u\n",
                  atom_jobs, atom_fast_jobs, atom_groups, atom_fast_frags,
                  atom_serial_frags, atom_fallback_jobs,
                  atom_fallback_frags, atom_line_loads, atom_line_hits,
                  atom_line_writes, atom_hazard_groups, atom_collisions,
                  atom_updates, atom_mask_skips, atom_cas_ok,
                  atom_cas_fail, atom_rejects);
#endif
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
