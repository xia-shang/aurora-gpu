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
#include <map>
#include <sstream>
#include <string>
#include <vector>

static constexpr uint64_t MEM_BYTES = 256ull << 20;
static constexpr int MEM_LATENCY = 4;

// Host register map (keep in sync with hw/src/main/scala/aurora/Host.scala).
static constexpr uint16_t REG_RASTER_STATUS = 0x009c;
static constexpr uint16_t REG_RASTER_COUNT = 0x00a8;
// G6.2 rasterizer scissor window (Host.scala 0x0500..0x050c).
static constexpr uint16_t REG_RASTER_SCISSOR_X = 0x0500;
static constexpr uint16_t REG_RASTER_SCISSOR_Y = 0x0504;
static constexpr uint16_t REG_RASTER_SCISSOR_W = 0x0508;
static constexpr uint16_t REG_RASTER_SCISSOR_H = 0x050c;
static constexpr uint16_t REG_RASTER_INTERP = 0x0510;
static constexpr uint16_t REG_RASTER_SAMPLES = 0x0514;
// G6.2d derivative line request (bit0); shares line 1 with 4x MSAA.
static constexpr uint16_t REG_RASTER_DERIV = 0x0518;
static constexpr uint16_t REG_RASTER_PRIMKIND = 0x051c;
static constexpr uint16_t REG_RASTER_POINTSIZE = 0x0520;
static constexpr uint16_t REG_RASTER_LINEWIDTH = 0x0524;
// G6.5 sample-rate shading selector (bit0).
static constexpr uint16_t REG_RASTER_SAMPLE_SHADING = 0x0528;
static constexpr uint16_t REG_RASTER_SHADED_SAMPLES = 0x052c;
static constexpr uint16_t REG_RASTER_POLYGON_MODE = 0x0530;
static constexpr uint16_t REG_RASTER_POINT_SIZE_VERTEX = 0x0534;
static constexpr uint16_t REG_RASTER_PER_TRIANGLE_SCISSOR = 0x0538;
static constexpr uint16_t REG_ASM_VP_INDEX_OFF = 0x053c;
static constexpr uint16_t REG_ASM_VP_COUNT = 0x0540;
static constexpr uint16_t REG_ASM_VP_TABLE = 0x0544;
// G6.1 primitive assembler window (Host.scala ASM_BASE).
static constexpr uint16_t REG_ASM_IN_BASE = 0x2000;
static constexpr uint16_t REG_ASM_VCOUNT = 0x2004;
static constexpr uint16_t REG_ASM_IN_STRIDE = 0x2008;
static constexpr uint16_t REG_ASM_TRI_BASE = 0x200c;
static constexpr uint16_t REG_ASM_PRIM_COUNT = 0x2010;
static constexpr uint16_t REG_ASM_TV_BASE = 0x2014;
static constexpr uint16_t REG_ASM_VP_X = 0x2018;
static constexpr uint16_t REG_ASM_VP_Y = 0x201c;
static constexpr uint16_t REG_ASM_VP_W = 0x2020;
static constexpr uint16_t REG_ASM_VP_H = 0x2024;
static constexpr uint16_t REG_ASM_DEPTH_MIN = 0x2028;
static constexpr uint16_t REG_ASM_DEPTH_MAX = 0x202c;
static constexpr uint16_t REG_ASM_CULL = 0x2030;
static constexpr uint16_t REG_ASM_FRONT_CCW = 0x2034;
static constexpr uint16_t REG_ASM_PROVOKING = 0x2038;
static constexpr uint16_t REG_ASM_GUARD = 0x203c;
static constexpr uint16_t REG_ASM_PAYLOAD_OFF = 0x2040;
static constexpr uint16_t REG_ASM_START = 0x2044;
static constexpr uint16_t REG_ASM_STATUS = 0x2048;
static constexpr uint16_t REG_ASM_TRI_COUNT = 0x204c;
static constexpr uint16_t REG_ASM_ATTR_OFF = 0x2054;
static constexpr uint16_t REG_ASM_ATTR2_OFF = 0x2058;
static constexpr uint16_t REG_ASM_ATTR3_OFF = 0x208c;
static constexpr uint16_t REG_ASM_ATTR4_OFF = 0x2090;
static constexpr uint16_t REG_ASM_POINTSIZE_OFF = 0x2094;
static constexpr uint16_t REG_ASM_INPUT_COUNT = 0x2098;
static constexpr uint16_t REG_ASM_ATTR16 = 0x209c;
static constexpr uint16_t REG_ASM_TOPOLOGY = 0x205c;
static constexpr uint16_t REG_ASM_PRIM_TOTAL = 0x2060;
static constexpr uint16_t REG_ASM_INDEXED = 0x2064;
static constexpr uint16_t REG_ASM_INDEX_BASE = 0x2068;
static constexpr uint16_t REG_ASM_INDEX_FORMAT = 0x206c;
static constexpr uint16_t REG_ASM_INDEX_FIRST = 0x2070;
static constexpr uint16_t REG_ASM_VERTEX_OFFSET = 0x2074;
static constexpr uint16_t REG_ASM_VERTEX_BASE_INDEX = 0x2078;
static constexpr uint16_t REG_ASM_DEPTH_CLAMP = 0x2080;
static constexpr uint16_t REG_ASM_RESTART = 0x207c;
static constexpr uint16_t REG_ASM_INSTANCE_COUNT = 0x2084;
static constexpr uint16_t REG_ASM_INSTANCE_STRIDE = 0x2088;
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
// G6.4 ROP v2 window (Host.scala 0x0400..0x0434).
static constexpr uint16_t REG_ROP_COLOR_FORMAT = 0x0400;
static constexpr uint16_t REG_ROP_DEPTH_FORMAT = 0x0404;
static constexpr uint16_t REG_ROP_STENCIL_ENABLE = 0x0408;
static constexpr uint16_t REG_ROP_STENCIL_FUNC = 0x040c;
static constexpr uint16_t REG_ROP_STENCIL_OPS = 0x0410;
static constexpr uint16_t REG_ROP_STENCIL_BASE = 0x0414;
static constexpr uint16_t REG_ROP_CLEAR = 0x0418;
static constexpr uint16_t REG_ROP_CLEAR_COLOR0 = 0x041c;
static constexpr uint16_t REG_ROP_CLEAR_COLOR1 = 0x0420;
static constexpr uint16_t REG_ROP_CLEAR_DEPTH = 0x0424;
static constexpr uint16_t REG_ROP_CLEAR_STENCIL = 0x0428;
static constexpr uint16_t REG_ROP_CLEARED = 0x042c;
static constexpr uint16_t REG_ROP_CLEAR_LINES = 0x0430;
static constexpr uint16_t REG_ROP_CYCLES = 0x0434;
static constexpr uint16_t REG_ROP_SAMPLES = 0x0438;
static constexpr uint16_t REG_ROP_COLOR_COUNT = 0x0448;
static constexpr uint16_t REG_ROP_COLOR_BASE1 = 0x044c;
static constexpr uint16_t REG_ROP_COLOR_BASE2 = 0x0450;
static constexpr uint16_t REG_ROP_COLOR_BASE3 = 0x0454;
static constexpr uint16_t REG_ROP_COLOR_FORMAT1 = 0x0458;
static constexpr uint16_t REG_ROP_COLOR_FORMAT2 = 0x045c;
static constexpr uint16_t REG_ROP_COLOR_FORMAT3 = 0x0460;
static constexpr uint16_t REG_ROP_BLEND_MODE1 = 0x0464;
static constexpr uint16_t REG_ROP_BLEND_MODE2 = 0x0468;
static constexpr uint16_t REG_ROP_BLEND_MODE3 = 0x046c;
static constexpr uint16_t REG_ROP_WRITE_MASK1 = 0x0470;
static constexpr uint16_t REG_ROP_WRITE_MASK2 = 0x0474;
static constexpr uint16_t REG_ROP_WRITE_MASK3 = 0x0478;
static constexpr uint16_t REG_ROP_CLEAR_COLOR0_1 = 0x047c;
static constexpr uint16_t REG_ROP_CLEAR_COLOR0_2 = 0x0480;
static constexpr uint16_t REG_ROP_CLEAR_COLOR0_3 = 0x0484;
static constexpr uint16_t REG_ROP_SAMPLE_MASK = 0x043c;
static constexpr uint16_t REG_ROP_RESOLVE_BASE = 0x0440;
static constexpr uint16_t REG_ROP_RESOLVE_ENABLE = 0x0444;
static constexpr uint16_t REG_ROP_RESOLVE_BASE1 = 0x0488;
static constexpr uint16_t REG_ROP_RESOLVE_BASE2 = 0x048c;
static constexpr uint16_t REG_ROP_RESOLVE_BASE3 = 0x0490;
static constexpr uint16_t REG_ROP_QUERY_ADDR = 0x0494;
static constexpr uint16_t REG_ROP_QUERY_LAST = 0x0498;
static constexpr uint16_t REG_ROP_RESOLVE_DEPTH_MODE = 0x049c;
static constexpr uint16_t REG_ROP_RESOLVE_STENCIL_MODE = 0x04a0;
static constexpr uint16_t REG_ROP_RESOLVE_DEPTH_BASE = 0x04a4;
static constexpr uint16_t REG_ROP_RESOLVE_STENCIL_BASE = 0x04a8;
static constexpr uint16_t REG_ROP_ALPHA_TO_COVERAGE = 0x04ac;
static constexpr uint16_t REG_ROP_ALPHA_TO_ONE = 0x04b0;
static constexpr uint16_t REG_ROP_CLEAR_COLOR0_HI = 0x04b4;
static constexpr uint16_t REG_ROP_CLEAR_COLOR1_HI = 0x04b8;
// G6.5j opt-in wide ROP profile evidence window (Host.scala 0x1ed8..0x1efc).
static constexpr uint16_t REG_ROP_WIDE_BASE = 0x1ed8;
static constexpr uint16_t REG_ROP_WIDE_CFG = 0x1ed8;
static constexpr uint16_t REG_ROP_WIDE_CTL = 0x1edc;
static constexpr uint16_t REG_ROP_WIDE_JOBS = 0x1ee0;
static constexpr uint16_t REG_ROP_WIDE_FAST_JOBS = 0x1ee4;
static constexpr uint16_t REG_ROP_WIDE_PAIRS = 0x1ee8;
static constexpr uint16_t REG_ROP_WIDE_FAST_FRAGS = 0x1eec;
static constexpr uint16_t REG_ROP_WIDE_FALLBACK_FRAGS = 0x1ef0;
static constexpr uint16_t REG_ROP_WIDE_HAZARD_PAIRS = 0x1ef4;
static constexpr uint16_t REG_ROP_WIDE_COLLISIONS = 0x1ef8;
static constexpr uint16_t REG_ROP_WIDE_COLOR_SKIPS = 0x1efc;
static constexpr uint16_t REG_ROP_WIDE_END = 0x1f00;
// G6.5j continuation quad ROP group window (Host.scala 0x20e0..0x20fc).
static constexpr uint16_t REG_ROP_WIDE2_BASE = 0x20e0;
static constexpr uint16_t REG_ROP_WIDE2_CFG = 0x20e0;
static constexpr uint16_t REG_ROP_WIDE2_CTL = 0x20e4;
static constexpr uint16_t REG_ROP_WIDE2_FAST_JOBS = 0x20e8;
static constexpr uint16_t REG_ROP_WIDE2_QUADS = 0x20ec;
static constexpr uint16_t REG_ROP_WIDE2_FAST_FRAGS = 0x20f0;
static constexpr uint16_t REG_ROP_WIDE2_FALLBACK_FRAGS = 0x20f4;
static constexpr uint16_t REG_ROP_WIDE2_HAZARD_QUADS = 0x20f8;
static constexpr uint16_t REG_ROP_WIDE2_COLLISIONS = 0x20fc;
static constexpr uint16_t REG_ROP_WIDE2_END = 0x2100;

static constexpr uint16_t REG_ROP_WIDE3_BASE = 0x2660;
static constexpr uint16_t REG_ROP_WIDE3_CFG = 0x2660;
static constexpr uint16_t REG_ROP_WIDE3_CTL = 0x2664;
static constexpr uint16_t REG_ROP_WIDE3_JOBS = 0x2668;
static constexpr uint16_t REG_ROP_WIDE3_FAST_JOBS = 0x266c;
static constexpr uint16_t REG_ROP_WIDE3_GROUPS = 0x2670;
static constexpr uint16_t REG_ROP_WIDE3_FAST_FRAGS = 0x2674;
static constexpr uint16_t REG_ROP_WIDE3_PASSED_FRAGS = 0x2678;
static constexpr uint16_t REG_ROP_WIDE3_FALLBACK_FRAGS = 0x267c;
static constexpr uint16_t REG_ROP_WIDE3_HAZARD_GROUPS = 0x2680;
static constexpr uint16_t REG_ROP_WIDE3_COLLISIONS = 0x2684;
static constexpr uint16_t REG_ROP_WIDE3_END = 0x2688;
// G6.6q.4b opt-in MMU-translated texture-address evidence window.
static constexpr uint16_t REG_TEX_MMU_BASE = 0x268c;
static constexpr uint16_t REG_TEX_MMU_CAP = 0x268c;
static constexpr uint16_t REG_TEX_MMU_CTL = 0x2690;
static constexpr uint16_t REG_TEX_MMU_REQUESTS = 0x2694;
static constexpr uint16_t REG_TEX_MMU_MAPPED = 0x2698;
static constexpr uint16_t REG_TEX_MMU_TLB_HITS = 0x269c;
static constexpr uint16_t REG_TEX_MMU_WALKS = 0x26a0;
static constexpr uint16_t REG_TEX_MMU_FAULTS = 0x26a4;
static constexpr uint16_t REG_TEX_MMU_REJECTS = 0x26a8;
static constexpr uint16_t REG_TEX_MMU_FLUSHES = 0x26ac;
static constexpr uint16_t REG_TEX_MMU_LAST_FAULT_INFO = 0x26b0;
static constexpr uint16_t REG_TEX_MMU_LAST_FAULT_ADDR_LO = 0x26b4;
static constexpr uint16_t REG_TEX_MMU_LAST_FAULT_ADDR_HI = 0x26b8;
static constexpr uint16_t REG_TEX_MMU_LAST_FAULT_TAGS = 0x26bc;
static constexpr uint16_t REG_TEX_MMU_END = 0x26c0;
static constexpr uint16_t REG_ROP_WIDE4_BASE = 0x2720;
static constexpr uint16_t REG_ROP_WIDE4_CFG = 0x2720;
static constexpr uint16_t REG_ROP_WIDE4_CTL = 0x2724;
static constexpr uint16_t REG_ROP_WIDE4_JOBS = 0x2728;
static constexpr uint16_t REG_ROP_WIDE4_FAST_JOBS = 0x272c;
static constexpr uint16_t REG_ROP_WIDE4_GROUPS = 0x2730;
static constexpr uint16_t REG_ROP_WIDE4_FAST_FRAGS = 0x2734;
static constexpr uint16_t REG_ROP_WIDE4_PASSED_FRAGS = 0x2738;
static constexpr uint16_t REG_ROP_WIDE4_REJECTED_FRAGS = 0x273c;
static constexpr uint16_t REG_ROP_WIDE4_FALLBACK_FRAGS = 0x2740;
static constexpr uint16_t REG_ROP_WIDE4_HAZARD_GROUPS = 0x2744;
static constexpr uint16_t REG_ROP_WIDE4_COLLISIONS = 0x2748;
static constexpr uint16_t REG_ROP_WIDE4_HIZ_SKIPS = 0x274c;
static constexpr uint16_t REG_ROP_WIDE4_END = 0x2750;
static constexpr uint16_t REG_ROP_ATOM_BASE = 0x2540;
static constexpr uint16_t REG_ROP_ATOM_CFG = 0x2540;
static constexpr uint16_t REG_ROP_ATOM_CTL = 0x2544;
static constexpr uint16_t REG_ROP_ATOM_OP = 0x2548;
static constexpr uint16_t REG_ROP_ATOM_JOBS = 0x254c;
static constexpr uint16_t REG_ROP_ATOM_FAST_JOBS = 0x2550;
static constexpr uint16_t REG_ROP_ATOM_GROUPS = 0x2554;
static constexpr uint16_t REG_ROP_ATOM_FAST_FRAGS = 0x2558;
static constexpr uint16_t REG_ROP_ATOM_SERIAL_FRAGS = 0x255c;
static constexpr uint16_t REG_ROP_ATOM_FALLBACK_JOBS = 0x2560;
static constexpr uint16_t REG_ROP_ATOM_FALLBACK_FRAGS = 0x2564;
static constexpr uint16_t REG_ROP_ATOM_LINE_LOADS = 0x2568;
static constexpr uint16_t REG_ROP_ATOM_LINE_HITS = 0x256c;
static constexpr uint16_t REG_ROP_ATOM_LINE_WRITES = 0x2570;
static constexpr uint16_t REG_ROP_ATOM_HAZARD_GROUPS = 0x2574;
static constexpr uint16_t REG_ROP_ATOM_COLLISIONS = 0x2578;
static constexpr uint16_t REG_ROP_ATOM_UPDATES = 0x257c;
static constexpr uint16_t REG_ROP_ATOM_MASK_SKIPS = 0x2580;
static constexpr uint16_t REG_ROP_ATOM_CAS_OK = 0x2584;
static constexpr uint16_t REG_ROP_ATOM_CAS_FAIL = 0x2588;
static constexpr uint16_t REG_ROP_ATOM_REJECTS = 0x258c;
static constexpr uint16_t REG_ROP_ATOM_END = 0x2590;
static constexpr uint16_t REG_ROP_FULL_BASE = 0x2a00;
static constexpr uint16_t REG_ROP_FULL_CFG = 0x2a00;
static constexpr uint16_t REG_ROP_FULL_CTL = 0x2a04;
static constexpr uint16_t REG_ROP_FULL_BLEND0 = 0x2a08;
static constexpr uint16_t REG_ROP_FULL_BLEND1 = 0x2a0c;
static constexpr uint16_t REG_ROP_FULL_BLEND2 = 0x2a10;
static constexpr uint16_t REG_ROP_FULL_BLEND3 = 0x2a14;
static constexpr uint16_t REG_ROP_FULL_CONST = 0x2a18;
static constexpr uint16_t REG_ROP_FULL_PARTIAL = 0x2a1c;
static constexpr uint16_t REG_ROP_FULL_RESOLVE = 0x2a20;
static constexpr uint16_t REG_ROP_FULL_JOBS = 0x2a24;
static constexpr uint16_t REG_ROP_FULL_GROUPS = 0x2a28;
static constexpr uint16_t REG_ROP_FULL_FAST_FRAGS = 0x2a2c;
static constexpr uint16_t REG_ROP_FULL_FALLBACK_FRAGS = 0x2a30;
static constexpr uint16_t REG_ROP_FULL_HAZARDS = 0x2a34;
static constexpr uint16_t REG_ROP_FULL_COLLISIONS = 0x2a38;
static constexpr uint16_t REG_ROP_FULL_REJECTS = 0x2a3c;
static constexpr uint16_t REG_ROP_FULL_END = 0x2a40;
static constexpr uint16_t REG_ROP_BLEND_BASE = 0x2900;
static constexpr uint16_t REG_ROP_BLEND_CFG = 0x2900;
static constexpr uint16_t REG_ROP_BLEND_CTL = 0x2904;
static constexpr uint16_t REG_ROP_BLEND_CONST0 = 0x2908;
static constexpr uint16_t REG_ROP_BLEND_CONST1 = 0x290c;
static constexpr uint16_t REG_ROP_BLEND0 = 0x2910;
static constexpr uint16_t REG_ROP_BLEND1 = 0x2914;
static constexpr uint16_t REG_ROP_BLEND2 = 0x2918;
static constexpr uint16_t REG_ROP_BLEND3 = 0x291c;
static constexpr uint16_t REG_ROP_BLEND_END = 0x2920;
static constexpr uint16_t REG_ROP_EARLY_Z = 0x14e0;
static constexpr uint16_t REG_ROP_EZ_COUNT_OUT = 0x14e4;
static constexpr uint16_t REG_ROP_EZ_TESTED = 0x14e8;
static constexpr uint16_t REG_ROP_EZ_REJECTED = 0x14ec;
static constexpr uint16_t REG_ROP_EZ_SHADED = 0x14f0;
static constexpr uint16_t REG_ROP_EZ_CYCLES = 0x14f4;
static constexpr uint16_t REG_ROP_DEPTH_BOUNDS = 0x150c;
static constexpr uint16_t REG_ROP_DEPTH_BOUNDS_MIN = 0x1510;
static constexpr uint16_t REG_ROP_DEPTH_BOUNDS_MAX = 0x1514;
static constexpr uint16_t REG_ROP_DEPTH_BIAS = 0x1518;
static constexpr uint16_t REG_ROP_HIZ = 0x151c;
static constexpr uint16_t REG_ROP_HIZ_TILES = 0x15a0;
static constexpr uint16_t REG_ROP_HIZ_TILES_REJECTED = 0x15a4;
static constexpr uint16_t REG_ROP_HIZ_FRAGS_SKIPPED = 0x15a8;
static constexpr uint16_t REG_ROP_HIZ_CYCLES = 0x15ac;
static constexpr uint16_t REG_ROP_HIZ_L1_TILES = 0x15ec;
static constexpr uint16_t REG_ROP_HIZ_L1_TILES_REJECTED = 0x15f0;
static constexpr uint16_t REG_ROP_HIZ_L2_TILES = 0x15f4;
static constexpr uint16_t REG_ROP_HIZ_L2_TILES_REJECTED = 0x15f8;
static constexpr uint16_t REG_ROP_HIZ_LEVELS = 0x15fc;

// GPU firmware / front-end processor window (keep in sync with Host.scala and
// sw/gpu-fw/gpu_mcu.h). The MCU boots from its private 16 KiB SRAM; the host
// downloads the image through RAM_ADDR/RAM_DATA/RAM_WE, then writes CTL.bit0.
static constexpr uint16_t REG_MCU_CTL = 0x02c0;
static constexpr uint16_t REG_MCU_STATUS = 0x02c4;
static constexpr uint16_t REG_MCU_HEARTBEAT = 0x02c8;
static constexpr uint16_t REG_MCU_MBOX_IN = 0x02cc;
static constexpr uint16_t REG_MCU_MBOX_IN_CTL = 0x02d0;
static constexpr uint16_t REG_MCU_MBOX_OUT = 0x02d4;
static constexpr uint16_t REG_MCU_MBOX_OUT_CTL = 0x02d8;
static constexpr uint16_t REG_MCU_IRQ_STATUS = 0x02dc;
static constexpr uint16_t REG_MCU_IRQ_MASK = 0x02e0;
static constexpr uint16_t REG_MCU_RAM_ADDR = 0x02e4;
static constexpr uint16_t REG_MCU_RAM_DATA = 0x02e8;
static constexpr uint16_t REG_MCU_RAM_WE = 0x02ec;
static constexpr uint16_t REG_MCU_MEM_BASE_LO = 0x02f0;
static constexpr uint16_t REG_MCU_MEM_BASE_HI = 0x02f4;
static constexpr uint16_t REG_MCU_CONTEXT = 0x02f8;
static constexpr uint16_t REG_MCU_PREEMPT = 0x02fc;
// G7.4 second MCU window: idle/wake counters and IRQ evidence.
static constexpr uint16_t REG_MCU_EXT_IDLE_CTL = 0x1520;
static constexpr uint16_t REG_MCU_EXT_IDLE_STATUS = 0x1524;
static constexpr uint16_t REG_MCU_EXT_IDLE_COUNT = 0x1528;
static constexpr uint16_t REG_MCU_EXT_WAKE_COUNT = 0x152c;
static constexpr uint16_t REG_MCU_EXT_IDLE_CYCLES = 0x1530;
static constexpr uint16_t REG_MCU_EXT_WAKE_LAT_LAST = 0x1534;
static constexpr uint16_t REG_MCU_EXT_WAKE_LAT_MAX = 0x1538;
static constexpr uint16_t REG_MCU_EXT_IRQ_NEST_MAX = 0x153c;
static constexpr uint16_t REG_MCU_EXT_IRQ_COUNT = 0x1540;
static constexpr uint16_t REG_MCU_EXT_IRQ_PENDING_NEST = 0x1544;
static constexpr uint16_t REG_MCU_EXT_IRQ_LOST = 0x1548;
static constexpr uint16_t REG_MCU_EXT_IRQ_ORDER = 0x154c;
static constexpr uint16_t REG_MCU_EXT_CP_BUSY_MASK = 0x1550;
static constexpr uint16_t REG_MCU_EXT_IRQ_NESTED_TOTAL = 0x1554;
static constexpr uint16_t REG_MCU_EXT_BOOT_INFO = 0x1558;
// G7.4 service-split ownership/access-control and isolated evidence window.
static constexpr uint16_t REG_G74_BASE = 0x2780;
static constexpr uint16_t REG_G74_CAP = 0x2780;
static constexpr uint16_t REG_G74_STATUS = 0x2784;
static constexpr uint16_t REG_G74_RESERVED0 = 0x2788;
static constexpr uint16_t REG_G74_RESERVED1 = 0x278c;
static constexpr uint16_t REG_G74_PM_STATE = 0x2790;
static constexpr uint16_t REG_G74_PM_COUNTERS = 0x2794;
static constexpr uint16_t REG_G74_PM_LAST_ACCEPT = 0x2798;
static constexpr uint16_t REG_G74_PM_LAST_ACCEPT_ARG = 0x279c;
static constexpr uint16_t REG_G74_PM_LAST_REJECT = 0x27a0;
static constexpr uint16_t REG_G74_PM_LAST_REJECT_ARG = 0x27a4;
static constexpr uint16_t REG_G74_PM_LAST_FAULT = 0x27a8;
static constexpr uint16_t REG_G74_PM_DOMAIN_STATE = 0x27ac;
static constexpr uint16_t REG_G74_PM_LAST_AUTH = 0x27b0;
static constexpr uint16_t REG_G74_PM_RESERVED = 0x27b4;
static constexpr uint16_t REG_G74_SEC_STATE = 0x27b8;
static constexpr uint16_t REG_G74_SEC_COUNTERS = 0x27bc;
static constexpr uint16_t REG_G74_SEC_LAST_ACCEPT = 0x27c0;
static constexpr uint16_t REG_G74_SEC_LAST_ACCEPT_ARG = 0x27c4;
static constexpr uint16_t REG_G74_SEC_LAST_REJECT = 0x27c8;
static constexpr uint16_t REG_G74_SEC_LAST_REJECT_ARG = 0x27cc;
static constexpr uint16_t REG_G74_SEC_LAST_FAULT = 0x27d0;
static constexpr uint16_t REG_G74_SEC_DOMAIN_STATE = 0x27d4;
static constexpr uint16_t REG_G74_SEC_LAST_AUTH = 0x27d8;
static constexpr uint16_t REG_G74_SEC_RESERVED = 0x27dc;
static constexpr uint16_t REG_G74_END = 0x27e0;
// A2c packet-producer evidence and persistent boot/update metadata window.
static constexpr uint16_t REG_A2C_PKT_JOBS = 0x17a0;
static constexpr uint16_t REG_A2C_PKT_BUILT = 0x17a4;
static constexpr uint16_t REG_A2C_PKT_DWORDS = 0x17a8;
static constexpr uint16_t REG_A2C_PKT_LAST = 0x17ac;
static constexpr uint16_t REG_A2C_PKT_TAIL = 0x17b0;
static constexpr uint16_t REG_A2C_PKT_HEAD = 0x17b4;
static constexpr uint16_t REG_A2C_PKT_BASE = 0x17b8;
static constexpr uint16_t REG_A2C_PKT_BYTES = 0x17bc;
static constexpr uint16_t REG_A2C_PKT_FENCE = 0x17c0;
static constexpr uint16_t REG_A2C_BOOT_SLOT0_FLAGS = 0x17c4;
static constexpr uint16_t REG_A2C_BOOT_SLOT0_VERSION = 0x17c8;
static constexpr uint16_t REG_A2C_BOOT_SLOT0_LEN = 0x17cc;
static constexpr uint16_t REG_A2C_BOOT_SLOT0_ADDR = 0x17d0;
static constexpr uint16_t REG_A2C_BOOT_SLOT0_HASH = 0x17d4;
static constexpr uint16_t REG_A2C_BOOT_SLOT1_FLAGS = 0x17f4;
static constexpr uint16_t REG_A2C_BOOT_SLOT1_VERSION = 0x17f8;
static constexpr uint16_t REG_A2C_BOOT_SLOT1_LEN = 0x17fc;
static constexpr uint16_t REG_A2C_BOOT_SLOT1_ADDR = 0x1800;
static constexpr uint16_t REG_A2C_BOOT_SLOT1_HASH = 0x1804;
static constexpr uint16_t REG_A2C_BOOT_ROLLBACK_CTR = 0x1824;
static constexpr uint16_t REG_A2C_BOOT_ROLLBACK_COUNT = 0x1828;
static constexpr uint16_t REG_A2C_BOOT_UPDATE_ACCEPTED = 0x182c;
static constexpr uint16_t REG_A2C_BOOT_UPDATE_REJECTED = 0x1830;
static constexpr uint16_t REG_A2C_BOOT_DOWNGRADE_REJECTED = 0x1834;
static constexpr uint16_t REG_A2C_BOOT_LAST_STATUS = 0x1838;
static constexpr uint16_t REG_A2C_BOOT_LAST_VERSION = 0x183c;
static constexpr uint16_t REG_A2C_BOOT_LAST_FAULT = 0x1840;
static constexpr uint16_t REG_A2C_BOOT_COUNT = 0x1844;
// A2d queue-state persistence and completion-queue evidence window.
static constexpr uint16_t REG_A2D_BASE = 0x1900;
static constexpr uint16_t REG_A2D_PERSIST_CTL = 0x1900;
static constexpr uint16_t REG_A2D_PERSIST_VALID = 0x1904;
static constexpr uint16_t REG_A2D_PERSIST_WIPE_COUNT = 0x1908;
static constexpr uint16_t REG_A2D_QDESC_SEL = 0x190c;
static constexpr uint16_t REG_A2D_QDESC_META = 0x1910;
static constexpr uint16_t REG_A2D_QDESC_BASE_LO = 0x1914;
static constexpr uint16_t REG_A2D_QDESC_BASE_HI = 0x1918;
static constexpr uint16_t REG_A2D_QDESC_SIZE = 0x191c;
static constexpr uint16_t REG_A2D_QDESC_TAIL = 0x1920;
static constexpr uint16_t REG_A2D_QDESC_FENCE_LO = 0x1924;
static constexpr uint16_t REG_A2D_QDESC_FENCE_HI = 0x1928;
static constexpr uint16_t REG_A2D_QDESC_SATP_LO = 0x192c;
static constexpr uint16_t REG_A2D_QDESC_SATP_HI = 0x1930;
static constexpr uint16_t REG_A2D_QDESC_AUX = 0x1934;
static constexpr uint16_t REG_A2D_PERSIST_RESTORED = 0x1938;
static constexpr uint16_t REG_A2D_PERSIST_RESTORE_FAULTS = 0x193c;
static constexpr uint16_t REG_A2D_PERSIST_LAST_FAULT = 0x1940;
static constexpr uint16_t REG_A2D_PERSIST_GSTATE = 0x1944;
static constexpr uint16_t REG_A2D_PERSIST_QUANTUM = 0x1948;
static constexpr uint16_t REG_A2D_RESERVED_0 = 0x194c;
static constexpr uint16_t REG_A2D_CQ_BASE_LO = 0x1950;
static constexpr uint16_t REG_A2D_CQ_BASE_HI = 0x1954;
static constexpr uint16_t REG_A2D_CQ_SIZE = 0x1958;
static constexpr uint16_t REG_A2D_CQ_ENTRY_SIZE = 0x195c;
static constexpr uint16_t REG_A2D_CQ_TAIL = 0x1960;
static constexpr uint16_t REG_A2D_CQ_COUNT = 0x1964;
static constexpr uint16_t REG_A2D_CQ_SEQ = 0x1968;
static constexpr uint16_t REG_A2D_CQ_FAULTS = 0x196c;
static constexpr uint16_t REG_A2D_CQ_STATUS = 0x1970;
static constexpr uint16_t REG_A2D_CQ_LAST_FAULT = 0x1974;
static constexpr uint16_t REG_A2D_CQ_LAST_RECORD = 0x1978;
static constexpr uint16_t REG_A2D_RESERVED_1 = 0x197c;
static constexpr uint16_t REG_A2D_END = 0x1980;
// G4.2f L2 cache-policy hints and ECC scrub-on-read window (0x1980..0x19af).
static constexpr uint16_t REG_L2_POLICY_BASE = 0x1980;
static constexpr uint16_t REG_L2_POLICY_CTL = 0x1980;
static constexpr uint16_t REG_L2_POLICY_STATUS = 0x1984;
static constexpr uint16_t REG_L2_POLICY_FAULTS = 0x1988;
static constexpr uint16_t REG_L2_POLICY_LAST = 0x198c;
static constexpr uint16_t REG_L2_POLICY_BYPASS_FILLS = 0x1990;
static constexpr uint16_t REG_L2_POLICY_EVICT_FIRST = 0x1994;
static constexpr uint16_t REG_L2_POLICY_END = 0x1998;
static constexpr uint16_t REG_L2_SCRUB_BASE = 0x1998;
static constexpr uint16_t REG_L2_SCRUB_CTL = 0x1998;
static constexpr uint16_t REG_L2_SCRUB_STATUS = 0x199c;
static constexpr uint16_t REG_L2_SCRUB_SCHEDULED = 0x19a0;
static constexpr uint16_t REG_L2_SCRUB_COMPLETED = 0x19a4;
static constexpr uint16_t REG_L2_SCRUB_ARRAY_REPAIRS = 0x19a8;
static constexpr uint16_t REG_L2_SCRUB_FAULTS = 0x19ac;
static constexpr uint16_t REG_L2_SCRUB_END = 0x19b0;

// G4.2g opt-in bounded external memory controller window (0x19b0..0x19fc).
// G4.4 continuation opt-in bounded remote/device-TLB invalidation protocol
// host window (0x2100..0x215f); mirrors HostRegs.DTLB_*.
static constexpr uint16_t REG_DTLB_BASE = 0x2100;
static constexpr uint16_t REG_DTLB_CAP = 0x2100;
static constexpr uint16_t REG_DTLB_CTL = 0x2104;
static constexpr uint16_t REG_DTLB_DOORBELL = 0x2108;
static constexpr uint16_t REG_DTLB_TAGS = 0x210c;
static constexpr uint16_t REG_DTLB_VA_LO = 0x2110;
static constexpr uint16_t REG_DTLB_VA_HI = 0x2114;
static constexpr uint16_t REG_DTLB_RANGE = 0x2118;
static constexpr uint16_t REG_DTLB_TIMEOUT = 0x211c;
static constexpr uint16_t REG_DTLB_STATUS = 0x2120;
static constexpr uint16_t REG_DTLB_QUEUE_COUNT = 0x2124;
static constexpr uint16_t REG_DTLB_QUEUE_TAIL = 0x2128;
static constexpr uint16_t REG_DTLB_QUEUE_ACK = 0x212c;
static constexpr uint16_t REG_DTLB_COMPLETED = 0x2130;
static constexpr uint16_t REG_DTLB_FLUSH_ALL = 0x2134;
static constexpr uint16_t REG_DTLB_FLUSH_ASID = 0x2138;
static constexpr uint16_t REG_DTLB_FLUSH_VMID = 0x213c;
static constexpr uint16_t REG_DTLB_FLUSH_VA = 0x2140;
static constexpr uint16_t REG_DTLB_TIMEOUTS = 0x2144;
static constexpr uint16_t REG_DTLB_DEFERRALS = 0x2148;
static constexpr uint16_t REG_DTLB_FAULTS = 0x214c;
static constexpr uint16_t REG_DTLB_LAST_FAULT = 0x2150;
static constexpr uint16_t REG_DTLB_LAST_COMPLETION = 0x2154;
static constexpr uint16_t REG_DTLB_EPOCH = 0x2158;
static constexpr uint16_t REG_DTLB_IRQ = 0x215c;
static constexpr uint16_t REG_DTLB_END = 0x2160;
// G4.4.4a opt-in bounded cross-engine coherent I/O invalidation/fence window
// (0x25a0..0x25ff); mirrors HostRegs.COH_IO_*.
static constexpr uint16_t REG_COH_IO_BASE = 0x25a0;
static constexpr uint16_t REG_COH_IO_CAP = 0x25a0;
static constexpr uint16_t REG_COH_IO_CTL = 0x25a4;
static constexpr uint16_t REG_COH_IO_DOORBELL = 0x25a8;
static constexpr uint16_t REG_COH_IO_DESC = 0x25ac;
static constexpr uint16_t REG_COH_IO_TIMEOUT = 0x25b0;
static constexpr uint16_t REG_COH_IO_FENCE_SEQ = 0x25b4;
static constexpr uint16_t REG_COH_IO_FENCE_ACK = 0x25b8;
static constexpr uint16_t REG_COH_IO_STATUS = 0x25bc;
static constexpr uint16_t REG_COH_IO_QUEUE_COUNT = 0x25c0;
static constexpr uint16_t REG_COH_IO_QUEUE_SEQ = 0x25c4;
static constexpr uint16_t REG_COH_IO_COMPLETED = 0x25c8;
static constexpr uint16_t REG_COH_IO_INVALIDATES = 0x25cc;
static constexpr uint16_t REG_COH_IO_FLUSHES = 0x25d0;
static constexpr uint16_t REG_COH_IO_FENCES = 0x25d4;
static constexpr uint16_t REG_COH_IO_ACK_CP = 0x25d8;
static constexpr uint16_t REG_COH_IO_ACK_CU = 0x25dc;
static constexpr uint16_t REG_COH_IO_ACK_MCU = 0x25e0;
static constexpr uint16_t REG_COH_IO_ACK_DMA = 0x25e4;
static constexpr uint16_t REG_COH_IO_TIMEOUTS = 0x25e8;
static constexpr uint16_t REG_COH_IO_FAULTS = 0x25ec;
static constexpr uint16_t REG_COH_IO_LAST_FAULT = 0x25f0;
static constexpr uint16_t REG_COH_IO_LAST_COMPLETION = 0x25f4;
static constexpr uint16_t REG_COH_IO_EPOCH = 0x25f8;
static constexpr uint16_t REG_COH_IO_IRQ = 0x25fc;
static constexpr uint16_t REG_COH_IO_END = 0x2600;
static constexpr uint32_t REG_COH_IO_CAP_VALUE = 0x010f04ff;
static constexpr uint16_t REG_MEMCTL_BASE = 0x19b0;
static constexpr uint16_t REG_MEMCTL_CAP = 0x19b0;
static constexpr uint16_t REG_MEMCTL_CTL = 0x19b4;
static constexpr uint16_t REG_MEMCTL_STATUS = 0x19b8;
static constexpr uint16_t REG_MEMCTL_FAULTS = 0x19bc;
static constexpr uint16_t REG_MEMCTL_LAST = 0x19c0;
static constexpr uint16_t REG_MEMCTL_REQUESTS = 0x19c4;
static constexpr uint16_t REG_MEMCTL_ROW_HITS = 0x19c8;
static constexpr uint16_t REG_MEMCTL_ROW_MISSES = 0x19cc;
static constexpr uint16_t REG_MEMCTL_BANK_CONFLICTS = 0x19d0;
static constexpr uint16_t REG_MEMCTL_REFRESHES = 0x19d4;
static constexpr uint16_t REG_MEMCTL_REFRESH_DEFERRED = 0x19d8;
static constexpr uint16_t REG_MEMCTL_AGING_PICKS = 0x19dc;
static constexpr uint16_t REG_MEMCTL_READ_GRANTS = 0x19e0;
static constexpr uint16_t REG_MEMCTL_WRITE_GRANTS = 0x19e4;
static constexpr uint16_t REG_MEMCTL_ATOMIC_GRANTS = 0x19e8;
static constexpr uint16_t REG_MEMCTL_QUEUE_CYCLES = 0x19ec;
static constexpr uint16_t REG_MEMCTL_MAX_QUEUE = 0x19f0;
static constexpr uint16_t REG_MEMCTL_ACTIVE_CYCLES = 0x19f4;
static constexpr uint16_t REG_MEMCTL_REFRESH_ACTIVE_CYCLES = 0x19f8;
static constexpr uint16_t REG_MEMCTL_LAST_ADDR_LO = 0x19fc;
static constexpr uint16_t REG_MEMCTL_END = 0x1a00;
// G4.2g.2 opt-in L2 line/compressed-backing/sideband window (0x2420..0x247f).
static constexpr uint16_t REG_L2X_BASE = 0x2420;
static constexpr uint16_t REG_L2X_CAP = 0x2420;
static constexpr uint16_t REG_L2X_CTL = 0x2424;
static constexpr uint16_t REG_L2X_STATUS = 0x2428;
static constexpr uint16_t REG_L2X_FAULTS = 0x242c;
static constexpr uint16_t REG_L2X_LAST = 0x2430;
static constexpr uint16_t REG_L2X_LINE_BYTES = 0x2434;
static constexpr uint16_t REG_L2X_LINE_SECTORS = 0x2438;
static constexpr uint16_t REG_L2X_LINE_BEATS = 0x243c;
static constexpr uint16_t REG_L2X_SETS = 0x2440;
static constexpr uint16_t REG_L2X_L2_BUSY_CYCLES = 0x2444;
static constexpr uint16_t REG_L2X_SIDEBAND_REQS = 0x2448;
static constexpr uint16_t REG_L2X_SIDEBAND_REJECTS = 0x244c;
static constexpr uint16_t REG_L2X_COMP_ENTRIES = 0x2450;
static constexpr uint16_t REG_L2X_COMP_OCCUPANCY = 0x2454;
static constexpr uint16_t REG_L2X_COMP_PEAK = 0x2458;
static constexpr uint16_t REG_L2X_COMP_WRITES = 0x245c;
static constexpr uint16_t REG_L2X_COMP_AVOID_WRITES = 0x2460;
static constexpr uint16_t REG_L2X_COMP_AVOID_WRITE_BYTES = 0x2464;
static constexpr uint16_t REG_L2X_COMP_READ_HITS = 0x2468;
static constexpr uint16_t REG_L2X_COMP_AVOID_READS = 0x246c;
static constexpr uint16_t REG_L2X_COMP_AVOID_READ_BYTES = 0x2470;
static constexpr uint16_t REG_L2X_COMP_EXPANSIONS = 0x2474;
static constexpr uint16_t REG_L2X_COMP_DRAINS = 0x2478;
static constexpr uint16_t REG_L2X_COMP_BACKING_REQS = 0x247c;
static constexpr uint16_t REG_L2X_END = 0x2480;
// G4.2g.3 opt-in request cache-policy hint emission window (0x28a0..0x28c3).
static constexpr uint16_t REG_MEMHINT_BASE = 0x28a0;
static constexpr uint16_t REG_MEMHINT_CAP = 0x28a0;
static constexpr uint16_t REG_MEMHINT_CTL = 0x28a4;
static constexpr uint16_t REG_MEMHINT_STATUS = 0x28a8;
static constexpr uint16_t REG_MEMHINT_FAULTS = 0x28ac;
static constexpr uint16_t REG_MEMHINT_LAST = 0x28b0;
static constexpr uint16_t REG_MEMHINT_CP_READ_REQS = 0x28b4;
static constexpr uint16_t REG_MEMHINT_CP_WRITE_REQS = 0x28b8;
static constexpr uint16_t REG_MEMHINT_DMA_READ_REQS = 0x28bc;
static constexpr uint16_t REG_MEMHINT_DMA_WRITE_REQS = 0x28c0;
static constexpr uint16_t REG_MEMHINT_END = 0x28c4;
// G4.4.4c opt-in bounded ATS/PRI page-request/invalidation service window
// (0x28c4..0x28ff, 15 words); mirrors HostRegs.ATSPRI_*.
static constexpr uint16_t REG_ATSPRI_BASE = 0x28c4;
static constexpr uint16_t REG_ATSPRI_CAP = 0x28c4;
static constexpr uint16_t REG_ATSPRI_CTL = 0x28c8;
static constexpr uint16_t REG_ATSPRI_DOORBELL = 0x28cc;
static constexpr uint16_t REG_ATSPRI_DESC = 0x28d0;
static constexpr uint16_t REG_ATSPRI_VA_LO = 0x28d4;
static constexpr uint16_t REG_ATSPRI_VA_HI = 0x28d8;
static constexpr uint16_t REG_ATSPRI_RANGE_TIMEOUT = 0x28dc;
static constexpr uint16_t REG_ATSPRI_STATUS = 0x28e0;
static constexpr uint16_t REG_ATSPRI_QUEUE = 0x28e4;
static constexpr uint16_t REG_ATSPRI_COMPLETED = 0x28e8;
static constexpr uint16_t REG_ATSPRI_COUNTERS = 0x28ec;
static constexpr uint16_t REG_ATSPRI_EVENTS = 0x28f0;
static constexpr uint16_t REG_ATSPRI_LAST_COMPLETION = 0x28f4;
static constexpr uint16_t REG_ATSPRI_LAST_FAULT = 0x28f8;
static constexpr uint16_t REG_ATSPRI_IRQ = 0x28fc;
static constexpr uint16_t REG_ATSPRI_END = 0x2900;
static constexpr uint32_t REG_ATSPRI_CAP_VALUE = 0x014004ff;

// G4.4.4d opt-in Vaiommu window (0x2a80..0x2abf, 16 words); mirrors
// HostRegs.VAIOMMU_*.
static constexpr uint16_t REG_VAIOMMU_BASE = 0x2a80;
static constexpr uint16_t REG_VAIOMMU_CAP = 0x2a80;
static constexpr uint16_t REG_VAIOMMU_CTL = 0x2a84;
static constexpr uint16_t REG_VAIOMMU_CMD = 0x2a88;
static constexpr uint16_t REG_VAIOMMU_DESC = 0x2a8c;
static constexpr uint16_t REG_VAIOMMU_VA_LO = 0x2a90;
static constexpr uint16_t REG_VAIOMMU_VA_HI = 0x2a94;
static constexpr uint16_t REG_VAIOMMU_SATP1_LO = 0x2a98;
static constexpr uint16_t REG_VAIOMMU_SATP1_HI = 0x2a9c;
static constexpr uint16_t REG_VAIOMMU_SATP2_LO = 0x2aa0;
static constexpr uint16_t REG_VAIOMMU_SATP2_HI = 0x2aa4;
static constexpr uint16_t REG_VAIOMMU_CFG = 0x2aa8;
static constexpr uint16_t REG_VAIOMMU_RANGE = 0x2aac;
static constexpr uint16_t REG_VAIOMMU_STATUS = 0x2ab0;
static constexpr uint16_t REG_VAIOMMU_RESULT_LO = 0x2ab4;
static constexpr uint16_t REG_VAIOMMU_GPA_LO = 0x2ab8;
static constexpr uint16_t REG_VAIOMMU_DIAG = 0x2abc;
static constexpr uint16_t REG_VAIOMMU_END = 0x2ac0;
static constexpr uint32_t REG_VAIOMMU_CAP_VALUE = 0x014040ff;
// G6.6q.4a opt-in shared read-only L0 instruction-cache window (0x2840..0x289f).
static constexpr uint16_t REG_L0I_SHARED_BASE = 0x2840;
static constexpr uint16_t REG_L0I_SHARED_CTL = 0x2840;
static constexpr uint16_t REG_L0I_SHARED_CAPACITY = 0x2844;
static constexpr uint16_t REG_L0I_SHARED_SETS = 0x2848;
static constexpr uint16_t REG_L0I_SHARED_WAYS = 0x284c;
static constexpr uint16_t REG_L0I_SHARED_MSHRS = 0x2850;
static constexpr uint16_t REG_L0I_SHARED_REQS = 0x2854;
static constexpr uint16_t REG_L0I_SHARED_HITS = 0x2858;
static constexpr uint16_t REG_L0I_SHARED_MISSES = 0x285c;
static constexpr uint16_t REG_L0I_SHARED_MERGES = 0x2860;
static constexpr uint16_t REG_L0I_SHARED_MSHR_FULL = 0x2864;
static constexpr uint16_t REG_L0I_SHARED_FILLS = 0x2868;
static constexpr uint16_t REG_L0I_SHARED_EVICTIONS = 0x286c;
static constexpr uint16_t REG_L0I_SHARED_DOWN_REQS = 0x2870;
static constexpr uint16_t REG_L0I_SHARED_DOWN_BYTES = 0x2874;
static constexpr uint16_t REG_L0I_SHARED_INVALIDATIONS = 0x2878;
static constexpr uint16_t REG_L0I_SHARED_LINE_INVALIDATIONS = 0x287c;
static constexpr uint16_t REG_L0I_SHARED_HOST_INVALIDATIONS = 0x2880;
static constexpr uint16_t REG_L0I_SHARED_WRITE_INVALIDATIONS = 0x2884;
static constexpr uint16_t REG_L0I_SHARED_INVALIDATED_LINES = 0x2888;
static constexpr uint16_t REG_L0I_SHARED_FILL_POISONED = 0x288c;
static constexpr uint16_t REG_L0I_SHARED_HIT_UNDER_MISS = 0x2890;
static constexpr uint16_t REG_L0I_SHARED_RESP_STALL_CYCLES = 0x2894;
static constexpr uint16_t REG_L0I_SHARED_DOWN_STALL_CYCLES = 0x2898;
static constexpr uint16_t REG_L0I_SHARED_ARB_STALL_CYCLES = 0x289c;
static constexpr uint16_t REG_L0I_SHARED_END = 0x28a0;
// A2e hardware completion-queue window (0x1a00..0x1a7f).
static constexpr uint16_t REG_HWCQ_BASE = 0x1a00;
static constexpr uint16_t REG_HWCQ_CTL = 0x1a00;
static constexpr uint16_t REG_HWCQ_CMD = 0x1a04;
static constexpr uint16_t REG_HWCQ_CFG_BASE_LO = 0x1a08;
static constexpr uint16_t REG_HWCQ_CFG_BASE_HI = 0x1a0c;
static constexpr uint16_t REG_HWCQ_CFG_SIZE = 0x1a10;
static constexpr uint16_t REG_HWCQ_CFG_ENTRY_SIZE = 0x1a14;
static constexpr uint16_t REG_HWCQ_BASE_LO = 0x1a18;
static constexpr uint16_t REG_HWCQ_BASE_HI = 0x1a1c;
static constexpr uint16_t REG_HWCQ_SIZE = 0x1a20;
static constexpr uint16_t REG_HWCQ_ENTRY_SIZE = 0x1a24;
static constexpr uint16_t REG_HWCQ_STATUS = 0x1a28;
static constexpr uint16_t REG_HWCQ_TAIL = 0x1a2c;
static constexpr uint16_t REG_HWCQ_COUNT = 0x1a30;
static constexpr uint16_t REG_HWCQ_SEQ = 0x1a34;
static constexpr uint16_t REG_HWCQ_LAST_RECORD = 0x1a38;
static constexpr uint16_t REG_HWCQ_FAULTS = 0x1a3c;
static constexpr uint16_t REG_HWCQ_LAST_FAULT = 0x1a40;
static constexpr uint16_t REG_HWCQ_FAULT_ADDR_LO = 0x1a44;
static constexpr uint16_t REG_HWCQ_FAULT_ADDR_HI = 0x1a48;
static constexpr uint16_t REG_HWCQ_FAULT_DATA = 0x1a4c;
static constexpr uint16_t REG_HWCQ_IRQ_STATUS = 0x1a50;
static constexpr uint16_t REG_HWCQ_IRQ_MASK = 0x1a54;
static constexpr uint16_t REG_HWCQ_IRQ_CLEAR = 0x1a58;
static constexpr uint16_t REG_HWCQ_WRITES = 0x1a5c;
static constexpr uint16_t REG_HWCQ_LAST_CYCLES = 0x1a60;
static constexpr uint16_t REG_HWCQ_COMMITS = 0x1a64;
static constexpr uint16_t REG_HWCQ_CFG_COUNT = 0x1a68;
static constexpr uint16_t REG_HWCQ_ABORTS = 0x1a6c;
static constexpr uint16_t REG_HWCQ_END = 0x1a80;

// A2g bounded multi-entry event queue + completion-IRQ coalescing window
// (0x1a80..0x1aff), immediately after HWCQ and before the extended L2 slice
// window at 0x1b00.
static constexpr uint16_t REG_EVQ_BASE = 0x1a80;
static constexpr uint16_t REG_EVQ_CTL = 0x1a80;
static constexpr uint16_t REG_EVQ_THRESHOLD = 0x1a84;
static constexpr uint16_t REG_EVQ_TIMER = 0x1a88;
static constexpr uint16_t REG_EVQ_PERSIST_CTL = 0x1a8c;
static constexpr uint16_t REG_EVQ_STATUS = 0x1a90;
static constexpr uint16_t REG_EVQ_QUEUE_COUNT = 0x1a94;
static constexpr uint16_t REG_EVQ_QUEUE_DEPTH = 0x1a98;
static constexpr uint16_t REG_EVQ_ENQUEUED = 0x1a9c;
static constexpr uint16_t REG_EVQ_DISCARDED = 0x1aa0;
static constexpr uint16_t REG_EVQ_FULL_REJECTS = 0x1aa4;
static constexpr uint16_t REG_EVQ_HIGH_WATER = 0x1aa8;
static constexpr uint16_t REG_EVQ_IRQ_PENDING = 0x1aac;
static constexpr uint16_t REG_EVQ_IRQ_EVENTS = 0x1ab0;
static constexpr uint16_t REG_EVQ_IRQ_RAISED = 0x1ab4;
static constexpr uint16_t REG_EVQ_IRQ_THRESHOLD_HITS = 0x1ab8;
static constexpr uint16_t REG_EVQ_IRQ_TIMER_HITS = 0x1abc;
static constexpr uint16_t REG_EVQ_IRQ_LAST_CYCLES = 0x1ac0;
static constexpr uint16_t REG_EVQ_IRQ_CLEAR = 0x1ac4;
static constexpr uint16_t REG_EVQ_EV_W1 = 0x1ac8;
static constexpr uint16_t REG_EVQ_EV_HEAD = 0x1acc;
static constexpr uint16_t REG_EVQ_EV_PAYLOAD = 0x1ad0;
static constexpr uint16_t REG_EVQ_EV_FENCE_LO = 0x1ad4;
static constexpr uint16_t REG_EVQ_EV_FENCE_HI = 0x1ad8;
static constexpr uint16_t REG_EVQ_EV_SUBMIT = 0x1adc;
static constexpr uint16_t REG_EVQ_EV_RESULT = 0x1ae0;
static constexpr uint16_t REG_EVQ_END = 0x1b00;
// A2f mid-workgroup checkpoint/restore window (0x1f80..0x1fff).
static constexpr uint16_t REG_A2F_BASE = 0x1f80;
static constexpr uint16_t REG_A2F_CTL = 0x1f80;
static constexpr uint16_t REG_A2F_CTX_SEL = 0x1f84;
static constexpr uint16_t REG_A2F_SPILL_BASE_LO = 0x1f88;
static constexpr uint16_t REG_A2F_SPILL_BASE_HI = 0x1f8c;
static constexpr uint16_t REG_A2F_SPILL_SIZE = 0x1f90;
static constexpr uint16_t REG_A2F_CTX_CTL = 0x1f94;
static constexpr uint16_t REG_A2F_STATUS = 0x1f98;
static constexpr uint16_t REG_A2F_FAULT = 0x1f9c;
static constexpr uint16_t REG_A2F_LAST_CTX = 0x1fa0;
static constexpr uint16_t REG_A2F_LAST_WG = 0x1fa4;
static constexpr uint16_t REG_A2F_LAST_PC = 0x1fa8;
static constexpr uint16_t REG_A2F_LAST_ACTIVE = 0x1fac;
static constexpr uint16_t REG_A2F_LAST_WARPS = 0x1fb0;
static constexpr uint16_t REG_A2F_CHECKPOINTS = 0x1fb4;
static constexpr uint16_t REG_A2F_RESTORES = 0x1fb8;
static constexpr uint16_t REG_A2F_REJECTS = 0x1fbc;
static constexpr uint16_t REG_A2F_FAULTS = 0x1fc0;
static constexpr uint16_t REG_A2F_BYTES_SPILLED = 0x1fc4;
static constexpr uint16_t REG_A2F_BYTES_RESTORED = 0x1fc8;
static constexpr uint16_t REG_A2F_LAST_CYCLES = 0x1fcc;
static constexpr uint16_t REG_A2F_LAST_SMEM_WORDS = 0x1fd0;
static constexpr uint16_t REG_A2F_LAST_STATE_WORDS = 0x1fd4;
static constexpr uint16_t REG_A2F_LAST_SEQ = 0x1fd8;
static constexpr uint16_t REG_A2F_LAST_RESTORE_WG = 0x1fdc;
static constexpr uint16_t REG_A2F_LAST_RESTORE_PC = 0x1fe0;
static constexpr uint16_t REG_A2F_LAST_FAULT_PC = 0x1fe4;
static constexpr uint16_t REG_A2F_LAST_SPILL_BASE_LO = 0x1fe8;
static constexpr uint16_t REG_A2F_LAST_SPILL_BASE_HI = 0x1fec;
static constexpr uint16_t REG_A2F_LAST_SPILL_BYTES = 0x1ff0;
static constexpr uint16_t REG_A2F_CTX_STATE = 0x1ff4;
static constexpr uint16_t REG_A2F_VERSION = 0x1ff8;
static constexpr uint16_t REG_A2F_RESERVED = 0x1ffc;
static constexpr uint16_t REG_A2F_END = 0x2000;
// A5d bounded asynchronous COPY/FILL/list DMA engine window
// (0x2200..0x22cf), after the assembler window and disjoint from all prior
// apertures. Keep in sync with HostRegs.DMA_* in Host.scala.
static constexpr uint16_t REG_DMA_BASE = 0x2200;
static constexpr uint16_t REG_DMA_CAP = 0x2200;
static constexpr uint16_t REG_DMA_CTL = 0x2204;
static constexpr uint16_t REG_DMA_CMD = 0x2208;
static constexpr uint16_t REG_DMA_STATUS = 0x220c;
static constexpr uint16_t REG_DMA_IRQ_STATUS = 0x2210;
static constexpr uint16_t REG_DMA_IRQ_MASK = 0x2214;
static constexpr uint16_t REG_DMA_IRQ_CLEAR = 0x2218;
static constexpr uint16_t REG_DMA_RING_BASE_LO = 0x221c;
static constexpr uint16_t REG_DMA_RING_BASE_HI = 0x2220;
static constexpr uint16_t REG_DMA_RING_SIZE = 0x2224;
static constexpr uint16_t REG_DMA_RING_TAIL = 0x2228;
static constexpr uint16_t REG_DMA_RING_HEAD = 0x222c;
static constexpr uint16_t REG_DMA_DOORBELL = 0x2230;
static constexpr uint16_t REG_DMA_DOORBELLS = 0x2234;
static constexpr uint16_t REG_DMA_REJECTS = 0x2238;
static constexpr uint16_t REG_DMA_FENCE_SEQ_LO = 0x223c;
static constexpr uint16_t REG_DMA_FENCE_SEQ_HI = 0x2240;
static constexpr uint16_t REG_DMA_FENCE_ACK_LO = 0x2244;
static constexpr uint16_t REG_DMA_FENCE_ACK_HI = 0x2248;
static constexpr uint16_t REG_DMA_CQ_BASE_LO = 0x224c;
static constexpr uint16_t REG_DMA_CQ_BASE_HI = 0x2250;
static constexpr uint16_t REG_DMA_CQ_SIZE = 0x2254;
static constexpr uint16_t REG_DMA_CQ_TAIL = 0x2258;
static constexpr uint16_t REG_DMA_CQ_COUNT = 0x225c;
static constexpr uint16_t REG_DMA_CQ_SEQ = 0x2260;
static constexpr uint16_t REG_DMA_CQ_LAST_RECORD = 0x2264;
static constexpr uint16_t REG_DMA_CQ_FAULTS = 0x2268;
static constexpr uint16_t REG_DMA_COMPLETIONS = 0x226c;
static constexpr uint16_t REG_DMA_ABORTS = 0x2270;
static constexpr uint16_t REG_DMA_FAULT_COUNT = 0x2274;
static constexpr uint16_t REG_DMA_LAST_FAULT = 0x2278;
static constexpr uint16_t REG_DMA_LAST_FAULT_ADDR_LO = 0x227c;
static constexpr uint16_t REG_DMA_LAST_FAULT_ADDR_HI = 0x2280;
static constexpr uint16_t REG_DMA_LAST_DESC_LO = 0x2284;
static constexpr uint16_t REG_DMA_LAST_DESC_HI = 0x2288;
static constexpr uint16_t REG_DMA_LAST_SRC_LO = 0x228c;
static constexpr uint16_t REG_DMA_LAST_SRC_HI = 0x2290;
static constexpr uint16_t REG_DMA_LAST_DST_LO = 0x2294;
static constexpr uint16_t REG_DMA_LAST_DST_HI = 0x2298;
static constexpr uint16_t REG_DMA_LAST_LEN = 0x229c;
static constexpr uint16_t REG_DMA_LAST_BYTES = 0x22a0;
static constexpr uint16_t REG_DMA_LAST_CYCLES = 0x22a4;
static constexpr uint16_t REG_DMA_LAST_OP = 0x22a8;
static constexpr uint16_t REG_DMA_BYTES_COPIED = 0x22ac;
static constexpr uint16_t REG_DMA_BYTES_FILLED = 0x22b0;
static constexpr uint16_t REG_DMA_LINE_READS = 0x22b4;
static constexpr uint16_t REG_DMA_LINE_WRITES = 0x22b8;
static constexpr uint16_t REG_DMA_LIST_CMDS = 0x22bc;
static constexpr uint16_t REG_DMA_LIST_ENTRIES = 0x22c0;
static constexpr uint16_t REG_DMA_ACTIVE_CYCLES = 0x22c4;
static constexpr uint16_t REG_DMA_OVERLAP_COMPUTE_CYCLES = 0x22c8;
static constexpr uint16_t REG_DMA_OVERLAP_GRAPHICS_CYCLES = 0x22cc;
static constexpr uint16_t REG_DMA_END = 0x22d0;
// A5d.3 second bounded asynchronous DMA queue window (0x27e0..0x283f),
// compact view of queue 1 with independent ring/CQ/fence/IRQ/fault state.
// Keep in sync with HostRegs.DMAQ_* in Host.scala.
static constexpr uint16_t REG_DMAQ_BASE = 0x27e0;
static constexpr uint16_t REG_DMAQ_CAP = 0x27e0;
static constexpr uint16_t REG_DMAQ_CTL = 0x27e4;
static constexpr uint16_t REG_DMAQ_CMD = 0x27e8;
static constexpr uint16_t REG_DMAQ_STATUS = 0x27ec;
static constexpr uint16_t REG_DMAQ_IRQ_STATUS = 0x27f0;
static constexpr uint16_t REG_DMAQ_IRQ_MASK = 0x27f4;
static constexpr uint16_t REG_DMAQ_IRQ_CLEAR = 0x27f8;
static constexpr uint16_t REG_DMAQ_RING_BASE_LO = 0x27fc;
static constexpr uint16_t REG_DMAQ_RING_BASE_HI = 0x2800;
static constexpr uint16_t REG_DMAQ_RING_SIZE = 0x2804;
static constexpr uint16_t REG_DMAQ_RING_TAIL = 0x2808;
static constexpr uint16_t REG_DMAQ_RING_HEAD = 0x280c;
static constexpr uint16_t REG_DMAQ_DOORBELL = 0x2810;
static constexpr uint16_t REG_DMAQ_DOORBELLS = 0x2814;
static constexpr uint16_t REG_DMAQ_REJECTS = 0x2818;
static constexpr uint16_t REG_DMAQ_FENCE_SEQ_LO = 0x281c;
static constexpr uint16_t REG_DMAQ_FENCE_SEQ_HI = 0x2820;
static constexpr uint16_t REG_DMAQ_FENCE_ACK_LO = 0x2824;
static constexpr uint16_t REG_DMAQ_FENCE_ACK_HI = 0x2828;
static constexpr uint16_t REG_DMAQ_CQ_BASE_LO = 0x282c;
static constexpr uint16_t REG_DMAQ_CQ_BASE_HI = 0x2830;
static constexpr uint16_t REG_DMAQ_CQ_SIZE = 0x2834;
static constexpr uint16_t REG_DMAQ_CQ_TAIL = 0x2838;
static constexpr uint16_t REG_DMAQ_LAST_FAULT = 0x283c;
static constexpr uint16_t REG_DMAQ_END = 0x2840;
// A2h hardware-protected queue doorbell and message-signalled interrupt
// window (0x24e0..0x253f). Keep in sync with HostRegs.A2H_* in Host.scala.
static constexpr uint16_t REG_A2H_BASE = 0x24e0;
static constexpr uint16_t REG_A2H_CAP = 0x24e0;
static constexpr uint16_t REG_A2H_CTL = 0x24e4;
static constexpr uint16_t REG_A2H_STATUS = 0x24e8;
static constexpr uint16_t REG_A2H_FAULTS = 0x24ec;
static constexpr uint16_t REG_A2H_LAST_FAULT = 0x24f0;
static constexpr uint16_t REG_A2H_FAULT_ADDR_LO = 0x24f4;
static constexpr uint16_t REG_A2H_FAULT_ADDR_HI = 0x24f8;
static constexpr uint16_t REG_A2H_FAULT_DATA = 0x24fc;
static constexpr uint16_t REG_A2H_Q_SEL = 0x2500;
static constexpr uint16_t REG_A2H_Q_BASE_LO = 0x2504;
static constexpr uint16_t REG_A2H_Q_SIZE = 0x2508;
static constexpr uint16_t REG_A2H_Q_OWNER = 0x250c;
static constexpr uint16_t REG_A2H_Q_ATTR = 0x2510;
static constexpr uint16_t REG_A2H_Q_ARM = 0x2514;
static constexpr uint16_t REG_A2H_Q_STATE = 0x2518;
static constexpr uint16_t REG_A2H_DB_RING = 0x251c;
static constexpr uint16_t REG_A2H_DB_ACCEPTED = 0x2520;
static constexpr uint16_t REG_A2H_MSI_ADDR_LO = 0x2524;
static constexpr uint16_t REG_A2H_MSI_ADDR_HI = 0x2528;
static constexpr uint16_t REG_A2H_MSI_DATA = 0x252c;
static constexpr uint16_t REG_A2H_MSI_MASK = 0x2530;
static constexpr uint16_t REG_A2H_MSI_PENDING = 0x2534;
static constexpr uint16_t REG_A2H_MSI_ACK = 0x2538;
static constexpr uint16_t REG_A2H_MSI_DELIVERED = 0x253c;
static constexpr uint16_t REG_A2H_END = 0x2540;
// A2h.2 bounded multi-vector message-interrupt table (0x26c0..0x271f).
// Keep in sync with HostRegs.A2H_MV_* in Host.scala.
static constexpr uint16_t REG_A2H_MV_BASE = 0x26c0;
static constexpr uint16_t REG_A2H_MV_CAP = 0x26c0;
static constexpr uint16_t REG_A2H_MV_CTL = 0x26c4;
static constexpr uint16_t REG_A2H_MV_STATUS = 0x26c8;
static constexpr uint16_t REG_A2H_MV_FAULTS = 0x26cc;
static constexpr uint16_t REG_A2H_MV_LAST_FAULT = 0x26d0;
static constexpr uint16_t REG_A2H_MV_FAULT_ADDR_LO = 0x26d4;
static constexpr uint16_t REG_A2H_MV_FAULT_ADDR_HI = 0x26d8;
static constexpr uint16_t REG_A2H_MV_FAULT_DATA = 0x26dc;
static constexpr uint16_t REG_A2H_MV_VEC_SEL = 0x26e0;
static constexpr uint16_t REG_A2H_MV_VEC_ADDR_LO = 0x26e4;
static constexpr uint16_t REG_A2H_MV_VEC_ADDR_HI = 0x26e8;
static constexpr uint16_t REG_A2H_MV_VEC_DATA = 0x26ec;
static constexpr uint16_t REG_A2H_MV_VEC_ENABLE = 0x26f0;
static constexpr uint16_t REG_A2H_MV_VEC_MASK = 0x26f4;
static constexpr uint16_t REG_A2H_MV_VEC_PENDING = 0x26f8;
static constexpr uint16_t REG_A2H_MV_VEC_ACK = 0x26fc;
static constexpr uint16_t REG_A2H_MV_VEC_DELIVERED = 0x2700;
static constexpr uint16_t REG_A2H_MV_VEC_STATE = 0x2704;
static constexpr uint16_t REG_A2H_MV_SRC_ROUTE = 0x2708;
static constexpr uint16_t REG_A2H_MV_SRC_MASK = 0x270c;
static constexpr uint16_t REG_A2H_MV_DELIVERED_TOTAL = 0x2710;
static constexpr uint16_t REG_A2H_MV_LAST_VEC = 0x2714;
static constexpr uint16_t REG_A2H_MV_LAST_SOURCE = 0x2718;
static constexpr uint16_t REG_A2H_MV_RESERVED = 0x271c;
static constexpr uint16_t REG_A2H_MV_END = 0x2720;

// A5d.2 opt-in physical graphics/compute overlap window (0x2360..0x23bf).
// Keep in sync with HostRegs.A5D2_* in Host.scala.
static constexpr uint16_t REG_A5D2_BASE = 0x2360;
static constexpr uint16_t REG_A5D2_CAP = 0x2360;
static constexpr uint16_t REG_A5D2_CTL = 0x2364;
static constexpr uint16_t REG_A5D2_STATUS = 0x2368;
static constexpr uint16_t REG_A5D2_REJECTS = 0x236c;
static constexpr uint16_t REG_A5D2_FAULT = 0x2370;
static constexpr uint16_t REG_A5D2_LAST_REJECT = 0x2374;
static constexpr uint16_t REG_A5D2_PARKS = 0x2378;
static constexpr uint16_t REG_A5D2_PARKED_CYCLES = 0x237c;
static constexpr uint16_t REG_A5D2_GFX_FIXED_CYCLES = 0x2380;
static constexpr uint16_t REG_A5D2_OVERLAP_CYCLES = 0x2384;
static constexpr uint16_t REG_A5D2_BOTH_BUSY_CYCLES = 0x2388;
static constexpr uint16_t REG_A5D2_BRAID_RETIRED = 0x238c;
static constexpr uint16_t REG_A5D2_HAZARD_COUNT = 0x2390;
static constexpr uint16_t REG_A5D2_HAZARD_LINE_LO = 0x2394;
static constexpr uint16_t REG_A5D2_HAZARD_LINE_HI = 0x2398;
static constexpr uint16_t REG_A5D2_LAST_PARK_CTX = 0x239c;
static constexpr uint16_t REG_A5D2_LAST_PARK_OPCODE = 0x23a0;
static constexpr uint16_t REG_A5D2_END = 0x23c0;
// A2c firmware packet-job spec offsets (sw/gpu-fw/gpu_mcu.h).
static constexpr uint32_t MCU_PKT_JOB_KIND = 0;
static constexpr uint32_t MCU_PKT_JOB_QID = 1;
static constexpr uint32_t MCU_PKT_JOB_RING_BASE = 2;
static constexpr uint32_t MCU_PKT_JOB_RING_SIZE = 3;
static constexpr uint32_t MCU_PKT_JOB_FENCE_LO = 4;
static constexpr uint32_t MCU_PKT_JOB_FENCE_HI = 5;
static constexpr uint32_t MCU_PKT_JOB_PRIORITY = 6;
static constexpr uint32_t MCU_PKT_JOB_OWNER = 7;
static constexpr uint32_t MCU_PKT_JOB_ENGINE = 8;
static constexpr uint32_t MCU_PKT_JOB_DESC = 9;
static constexpr uint32_t MCU_PKT_JOB_TS_ADDR = 10;
static constexpr uint32_t MCU_PKT_DISP_CODE = 11;
static constexpr uint32_t MCU_PKT_DISP_CONST = 12;
static constexpr uint32_t MCU_PKT_DISP_ENTRY = 13;
static constexpr uint32_t MCU_PKT_DISP_GX = 14;
static constexpr uint32_t MCU_PKT_DISP_GY = 15;
static constexpr uint32_t MCU_PKT_DISP_GZ = 16;
static constexpr uint32_t MCU_PKT_DISP_BX = 17;
static constexpr uint32_t MCU_PKT_DISP_BY = 18;
static constexpr uint32_t MCU_PKT_DISP_BZ = 19;
static constexpr uint32_t MCU_PKT_DRAW_VS_CODE = 11;
static constexpr uint32_t MCU_PKT_DRAW_VS_CONST = 12;
static constexpr uint32_t MCU_PKT_DRAW_VS_GX = 13;
static constexpr uint32_t MCU_PKT_DRAW_VS_GY = 14;
static constexpr uint32_t MCU_PKT_DRAW_VS_GZ = 15;
static constexpr uint32_t MCU_PKT_DRAW_VS_BX = 16;
static constexpr uint32_t MCU_PKT_DRAW_VS_BY = 17;
static constexpr uint32_t MCU_PKT_DRAW_VS_BZ = 18;
static constexpr uint32_t MCU_PKT_DRAW_TRI_COUNT = 19;
static constexpr uint32_t MCU_PKT_DRAW_VERTEX_BASE = 20;
static constexpr uint32_t MCU_PKT_DRAW_FRAG_BASE = 21;
static constexpr uint32_t MCU_PKT_DRAW_FB_BASE = 22;
static constexpr uint32_t MCU_PKT_DRAW_COUNT_ADDR = 23;
static constexpr uint32_t MCU_PKT_DRAW_FS_CODE = 24;
static constexpr uint32_t MCU_PKT_DRAW_FS_CONST = 25;
static constexpr uint32_t MCU_PKT_DRAW_FLAGS = 26;
static constexpr uint32_t MCU_PKT_DRAW_VIEW_W = 27;
static constexpr uint32_t MCU_PKT_DRAW_VIEW_H = 28;
static constexpr uint32_t MCU_PKT_DRAW_DEPTH_BASE = 29;
static constexpr uint32_t MCU_PKT_DRAW_VERTEX_COUNT = 30;
// A2 firmware queue scheduler evidence window.
static constexpr uint16_t REG_MCU_SCHED_STATE = 0x1680;
static constexpr uint16_t REG_MCU_SCHED_SUBMITS = 0x1684;
static constexpr uint16_t REG_MCU_SCHED_DISPATCHES = 0x1688;
static constexpr uint16_t REG_MCU_SCHED_COMPLETIONS = 0x168c;
static constexpr uint16_t REG_MCU_SCHED_PREEMPTIONS = 0x1690;
static constexpr uint16_t REG_MCU_SCHED_FAULTS = 0x1694;
static constexpr uint16_t REG_MCU_SCHED_QSTATE = 0x1698;
static constexpr uint16_t REG_MCU_SCHED_ORDER = 0x169c;
static constexpr uint16_t REG_MCU_SCHED_CP_IRQS = 0x16a0;
static constexpr uint16_t REG_MCU_SCHED_LAST_FAULT = 0x16a4;
static constexpr uint16_t REG_MCU_SCHED_PREEMPT_INFO = 0x16a8;
static constexpr uint16_t REG_MCU_SCHED_PREEMPT_CYCLES = 0x16ac;
static constexpr uint16_t REG_CP_CTX_SEL = 0x1350;
// Host-path 3-D launch shape (HostRegs.GRID_X..BLOCK_Z).
static constexpr uint16_t REG_GRID_X = 0x1664;
static constexpr uint16_t REG_GRID_Y = 0x1668;
static constexpr uint16_t REG_GRID_Z = 0x166c;
static constexpr uint16_t REG_BLOCK_X = 0x1670;
static constexpr uint16_t REG_BLOCK_Y = 0x1674;
static constexpr uint16_t REG_BLOCK_Z = 0x1678;
static constexpr uint16_t REG_CP_CTX_WG_PROGRESS = 0x14f8;

static constexpr uint32_t MCU_RAM_BYTES = 16 * 1024;
static constexpr uint32_t MCU_STATUS_FW_READY = 0x2;
static constexpr uint32_t MCU_STATUS_TRAP = 0x4;
static constexpr uint32_t MCU_STATUS_CMD_PENDING = 0x8;
static constexpr uint32_t MCU_STATUS_REPLY_PENDING = 0x10;

// Mailbox opcodes (sw/gpu-fw/gpu_mcu.h).
static constexpr uint32_t MCU_CMD_PING = 0x01;
static constexpr uint32_t MCU_CMD_HEARTBEAT = 0x02;
static constexpr uint32_t MCU_CMD_GPU_STATUS = 0x03;
static constexpr uint32_t MCU_CMD_MEM_READ = 0x04;
static constexpr uint32_t MCU_CMD_CTX_CONFIG = 0x10;
static constexpr uint32_t MCU_CMD_DOORBELL = 0x11;
static constexpr uint32_t MCU_CMD_FENCE_WAIT = 0x12;
static constexpr uint32_t MCU_CMD_CP_STATUS = 0x13;
static constexpr uint32_t MCU_CMD_CP_HEAD = 0x14;
static constexpr uint32_t MCU_CMD_PREEMPT = 0x15;
static constexpr uint32_t MCU_CMD_CTX_SWITCH = 0x16;
static constexpr uint32_t MCU_CMD_LAUNCH = 0x17;
static constexpr uint32_t MCU_CMD_IRQ_MODE = 0x18;
static constexpr uint32_t MCU_CMD_IRQ_STATS = 0x19;
static constexpr uint32_t MCU_CMD_IOMMU_REG = 0x1a;
static constexpr uint32_t MCU_CMD_IOMMU_CLEAR = 0x1b;
static constexpr uint32_t MCU_CMD_IRQ_HOLD = 0x1c;
static constexpr uint32_t MCU_CMD_BOOT_INFO = 0x1d;
static constexpr uint32_t MCU_CMD_UPDATE_CHECK = 0x1e;
// A2 service command spaces + hardware queue descriptor table ABI.
static constexpr uint32_t MCU_CMD_SCHED_CONFIG = 0x40;
static constexpr uint32_t MCU_CMD_SCHED_DOORBELL = 0x41;
static constexpr uint32_t MCU_CMD_SCHED_PREEMPT = 0x42;
static constexpr uint32_t MCU_CMD_SCHED_QUERY = 0x43;
static constexpr uint32_t MCU_CMD_SCHED_RESET = 0x44;
static constexpr uint32_t MCU_CMD_SCHED_MODE = 0x45;
static constexpr uint32_t MCU_CMD_SCHED_STATUS = 0x46;
static constexpr uint32_t MCU_CMD_SCHED_RESUME = 0x47;
static constexpr uint32_t MCU_CMD_SCHED_QUANTUM = 0x48;
static constexpr uint32_t MCU_CMD_PWR_CTL = 0x50;
static constexpr uint32_t MCU_CMD_PWR_STATUS = 0x51;
static constexpr uint32_t MCU_CMD_PWR_IRQ_MODE = 0x52;
static constexpr uint32_t MCU_CMD_SVC_BOOT_INFO = 0x60;
static constexpr uint32_t MCU_CMD_SVC_UPDATE_CHECK = 0x61;
static constexpr uint32_t MCU_CMD_SVC_CLAIM = 0x80;
static constexpr uint32_t MCU_CMD_SVC_AUTH = 0x81;
static constexpr uint32_t MCU_CMD_SVC_RELEASE = 0x82;
static constexpr uint32_t MCU_CMD_SVC_QUERY = 0x83;
static constexpr uint32_t MCU_CMD_SVC_CLEAR = 0x84;
static constexpr uint32_t MCU_SVC_PM = 0;
static constexpr uint32_t MCU_SVC_SEC = 1;
static constexpr uint32_t MCU_SVC_QUERY_STATE = 0;
static constexpr uint32_t MCU_SVC_QUERY_COUNTERS = 1;
static constexpr uint32_t MCU_SVC_QUERY_LAST_ACCEPT = 2;
static constexpr uint32_t MCU_SVC_QUERY_LAST_ACCEPT_ARG = 3;
static constexpr uint32_t MCU_SVC_QUERY_LAST_REJECT = 4;
static constexpr uint32_t MCU_SVC_QUERY_LAST_REJECT_ARG = 5;
static constexpr uint32_t MCU_SVC_QUERY_LAST_FAULT = 6;
static constexpr uint32_t MCU_SVC_QUERY_DOMAIN = 7;
static constexpr uint32_t MCU_SVC_QUERY_LAST_AUTH = 8;
static constexpr uint32_t MCU_SVC_OK = 0;
static constexpr uint32_t MCU_SVC_ERR_ARG = 1;
static constexpr uint32_t MCU_SVC_ERR_LOCKED = 2;
static constexpr uint32_t MCU_SVC_ERR_OPEN = 3;
static constexpr uint32_t MCU_SVC_ERR_OWNER = 4;
static constexpr uint32_t MCU_SVC_ERR_AUTH = 5;
static constexpr uint32_t MCU_SVC_ERR_OP = 6;
static constexpr uint32_t MCU_CMD_KCMD_RING_CTL = 0x70;
static constexpr uint32_t MCU_CMD_KCMD_DOORBELL = 0x71;
static constexpr uint32_t MCU_CMD_KCMD_CLEAR_FAULT = 0x72;
static constexpr uint32_t MCU_CMD_KCMD_QUERY = 0x73;
static constexpr uint32_t MCU_CMD_PKT_JOB = 0x49;
static constexpr uint32_t MCU_CMD_SCHED_PERSIST = 0x4a;
static constexpr uint32_t MCU_CMD_CQ_CONFIG = 0x4b;
static constexpr uint32_t MCU_CQ_CFG_BASE_LO = 0;
static constexpr uint32_t MCU_CQ_CFG_BASE_HI = 1;
static constexpr uint32_t MCU_CQ_CFG_SIZE = 2;
static constexpr uint32_t MCU_CQ_CFG_ENTRY_SIZE = 3;
static constexpr uint32_t MCU_CQ_OK = 0;
static constexpr uint32_t MCU_CQ_ERR_ADDR = 1;
static constexpr uint32_t MCU_CQ_ERR_SIZE = 2;
static constexpr uint32_t MCU_CQ_ERR_ENTRY = 3;
static constexpr uint32_t MCU_CQ_ERR_DESC = 4;
static constexpr uint32_t MCU_CQ_MAGIC = 0xA2D0C001u;
static constexpr uint32_t MCU_CQ_STATUS_COMPLETE = 0;
static constexpr uint32_t MCU_CQ_STATUS_PREEMPT = 1;
static constexpr uint32_t MCU_CQ_STATUS_FAULT = 2;
static constexpr uint32_t MCU_CQ_STATUS_RESET = 3;
static constexpr uint32_t MCU_CQ_FLAG_FAULT = 0x01;
static constexpr uint32_t MCU_CQ_FLAG_PREEMPT = 0x02;
static constexpr uint32_t MCU_CQ_FLAG_RESET = 0x04;
static constexpr uint32_t MCU_CQ_FLAG_DEFERRED = 0x08;
static constexpr uint32_t MCU_PERSIST_F_BAD_STATE = 1;
static constexpr uint32_t MCU_PERSIST_F_INFLIGHT = 2;
static constexpr uint32_t MCU_PERSIST_F_RING = 3;
static constexpr uint32_t MCU_PERSIST_META_VALID = 0x80000000u;
static constexpr uint32_t MCU_QUEUE_FAULT_RESTORE = 0x60;
static constexpr uint32_t KCMD_OP_CQ_CONFIG = 8;
static constexpr uint32_t KCMD_ERR_CQ = 9;
static constexpr uint32_t MCU_CMD_SVC_BOOT_ROLLBACK = 0x62;
static constexpr uint32_t MCU_PKT_KIND_CONTROL = 0;
static constexpr uint32_t MCU_PKT_KIND_DISPATCH = 1;
static constexpr uint32_t MCU_PKT_KIND_DRAW = 2;
static constexpr uint32_t MCU_UPD_OK = 0;
static constexpr uint32_t MCU_UPD_BAD_MAGIC = 1;
static constexpr uint32_t MCU_UPD_BAD_LENGTH = 2;
static constexpr uint32_t MCU_UPD_BAD_CHECKSUM = 3;
static constexpr uint32_t MCU_UPD_BAD_HASH = 4;
static constexpr uint32_t MCU_UPD_BAD_VERSION = 5;
static constexpr uint32_t MCU_UPD_ROLLED_BACK = 6;
static constexpr uint32_t MCU_UPD_NO_ROLLBACK_SLOT = 7;
static constexpr uint32_t MCU_UPD_MAGIC = 0x47505546u;
static constexpr uint32_t MCU_UPD_TEST_LEN = 4u;

static constexpr uint32_t MCU_QUEUE_DESC_RING_BASE_LO = 0;
static constexpr uint32_t MCU_QUEUE_DESC_RING_BASE_HI = 1;
static constexpr uint32_t MCU_QUEUE_DESC_RING_SIZE = 2;
static constexpr uint32_t MCU_QUEUE_DESC_TAIL = 3;
static constexpr uint32_t MCU_QUEUE_DESC_FENCE_LO = 4;
static constexpr uint32_t MCU_QUEUE_DESC_FENCE_HI = 5;
static constexpr uint32_t MCU_QUEUE_DESC_QUEUE_ID = 6;
static constexpr uint32_t MCU_QUEUE_DESC_PRIORITY = 7;
static constexpr uint32_t MCU_QUEUE_DESC_FLAGS = 8;
static constexpr uint32_t MCU_QUEUE_DESC_OWNER = 9;
static constexpr uint32_t MCU_QUEUE_DESC_PT_SATP_LO = 10;
static constexpr uint32_t MCU_QUEUE_DESC_PT_SATP_HI = 11;
static constexpr uint32_t MCU_QUEUE_DESC_PT_VMID = 12;
static constexpr uint32_t MCU_QUEUE_DESC_ENGINE = 13;
static constexpr uint32_t MCU_QUEUE_FLAG_PACKET = 0x1;
static constexpr uint32_t MCU_QUEUE_FLAG_PT_ENABLE = 0x2;
static constexpr uint32_t MCU_QUEUE_ENGINE_SHARED = 0;
static constexpr uint32_t MCU_QUEUE_ENGINE_GRAPHICS = 1;
static constexpr uint32_t MCU_QUEUE_ENGINE_COMPUTE = 2;
static constexpr uint32_t KCMD_RING_CTL_BASE_LO = 0;
static constexpr uint32_t KCMD_RING_CTL_BASE_HI = 1;
static constexpr uint32_t KCMD_RING_CTL_SIZE = 2;
static constexpr uint32_t KCMD_RING_CTL_TAIL = 3;
static constexpr uint32_t KCMD_OP_NOP = 0;
static constexpr uint32_t KCMD_OP_QUEUE_CONFIG = 1;
static constexpr uint32_t KCMD_OP_QUEUE_ENABLE = 2;
static constexpr uint32_t KCMD_OP_QUEUE_DISABLE = 3;
static constexpr uint32_t KCMD_OP_QUEUE_DOORBELL = 4;
static constexpr uint32_t KCMD_OP_QUEUE_PREEMPT = 5;
static constexpr uint32_t KCMD_OP_QUEUE_RESET = 6;
static constexpr uint32_t KCMD_OP_QUEUE_QUERY = 7;
static constexpr uint32_t KCMD_ERR_NONE = 0;
static constexpr uint32_t KCMD_ERR_CMD = 1;
static constexpr uint32_t KCMD_ERR_QID = 2;
static constexpr uint32_t KCMD_ERR_ENGINE = 3;
static constexpr uint32_t KCMD_ERR_RING = 4;
static constexpr uint32_t KCMD_ERR_VM = 5;
static constexpr uint32_t KCMD_ERR_PERM = 6;
static constexpr uint32_t KCMD_ERR_STATE = 7;
static constexpr uint32_t KCMD_ERR_ADDR = 8;
/* A2b host doorbell reason codes. */
static constexpr uint32_t MCU_DB_REASON_OK = 0;
static constexpr uint32_t MCU_DB_REASON_BAD_BITS = 1;
static constexpr uint32_t MCU_DB_REASON_EMPTY = 2;
static constexpr uint32_t MCU_DB_REASON_STATE = 3;
static constexpr uint32_t MCU_DB_REASON_DISABLED = 4;
static constexpr uint32_t MCU_DB_REASON_OWNER = 5;
static constexpr uint32_t MCU_DB_REASON_ENGINE = 6;
static constexpr uint32_t MCU_QUEUE_EMPTY = 0;
static constexpr uint32_t MCU_QUEUE_CONFIGURED = 1;
static constexpr uint32_t MCU_QUEUE_READY = 2;
static constexpr uint32_t MCU_QUEUE_RUNNING = 3;
static constexpr uint32_t MCU_QUEUE_PAUSED = 4;
static constexpr uint32_t MCU_QUEUE_DONE = 5;
static constexpr uint32_t MCU_QUEUE_FAULT = 6;
static constexpr uint32_t MCU_QUEUE_QUERY_STATUS = 0;
static constexpr uint32_t MCU_QUEUE_QUERY_FENCE_LO = 1;
static constexpr uint32_t MCU_QUEUE_QUERY_IRQ = 2;
static constexpr uint32_t MCU_QUEUE_QUERY_PREEMPT = 3;
static constexpr uint32_t MCU_QUEUE_QUERY_PREEMPT_CYCLES = 4;

// G4.5 MCU-internal device-IOMMU register offsets (sw/gpu-fw/gpu_mcu.h).
static constexpr uint32_t MCU_IOMMU_STATUS = 0x00c4;
static constexpr uint32_t MCU_IOMMU_FAULT_ADDR_LO = 0x00c8;
static constexpr uint32_t MCU_IOMMU_TEST_RESULT = 0x00d4;
static constexpr uint32_t MCU_IOMMU_MAGIC0 = 0x10910000;
static constexpr uint32_t MCU_IOMMU_MAGIC1 = 0x10911000;
static constexpr uint32_t MCU_IOMMU_MAGIC2 = 0x10912000;

// Performance window (keep in sync with hw/src/main/scala/aurora/Host.scala).
// Global counters and grid lifetime live in 0x0200..0x02bf; each CU has a
// 0x100-byte window at 0x0300 + 0x100*cu with its counters, its workgroup
// trace ring and its PC hotspot table. See docs/perf.md.
static constexpr uint16_t REG_PERF_CTL = 0x0200;
static constexpr uint16_t REG_PERF_CYCLES = 0x0204;
static constexpr uint16_t REG_PERF_ISSUED = 0x0208;
static constexpr uint16_t REG_PERF_ISSUE_SLOTS = 0x020c;
static constexpr uint16_t REG_PERF_SCHED_BUBBLE = 0x0210;
static constexpr uint16_t REG_PERF_MEM_STALL = 0x0214;
static constexpr uint16_t REG_PERF_BAR_STALL = 0x0218;
static constexpr uint16_t REG_PERF_FETCH_STALL = 0x021c;
static constexpr uint16_t REG_PERF_EXEC_CYCLES = 0x0220;
static constexpr uint16_t REG_PERF_BRANCHES = 0x0224;
static constexpr uint16_t REG_PERF_FP_INSTS = 0x0228;
static constexpr uint16_t REG_PERF_MEM_INSTS = 0x022c;
static constexpr uint16_t REG_PERF_ALU_INSTS = 0x0230;
static constexpr uint16_t REG_PERF_MISC_INSTS = 0x0234;
static constexpr uint16_t REG_PERF_MMA_INSTS = 0x0238;
static constexpr uint16_t REG_PERF_KERNELS = 0x023c;
static constexpr uint16_t REG_PERF_LAST_KERNEL_CYCLES = 0x0240;
static constexpr uint16_t REG_PERF_FENCE_CYCLES = 0x0244;
static constexpr uint16_t REG_PERF_LAST_GRID = 0x0248;
static constexpr uint16_t REG_PERF_LAST_BLOCK = 0x024c;
static constexpr uint16_t REG_PERF_NUM_CU = 0x0250;
static constexpr uint16_t REG_PERF_WARPS_PER_CU = 0x0254;
static constexpr uint16_t REG_PERF_LANES = 0x0258;
static constexpr uint16_t REG_PERF_WARPS_ACTIVE = 0x025c;
static constexpr uint16_t REG_PERF_WG_TOTAL = 0x0260;
static constexpr uint16_t REG_PERF_MEM_REQS = 0x0264;
static constexpr uint16_t REG_PERF_MEM_READS = 0x0268;
static constexpr uint16_t REG_PERF_MEM_WRITES = 0x026c;
static constexpr uint16_t REG_PERF_MEM_READ_BYTES = 0x0270;
static constexpr uint16_t REG_PERF_MEM_WRITE_BYTES = 0x0274;
static constexpr uint16_t REG_PERF_L1_READ_REQS = 0x0278;
static constexpr uint16_t REG_PERF_L1_READ_HITS = 0x027c;
static constexpr uint16_t REG_PERF_L1_WRITE_REQS = 0x0280;
static constexpr uint16_t REG_PERF_L1_ATOMIC_REQS = 0x0284;
static constexpr uint16_t REG_PERF_L1_MEM_REQS = 0x0288;
static constexpr uint16_t REG_PERF_L1_MEM_BYTES = 0x028c;
// G3.5 v2 aggregate L1D sector/MSHR window (0x1560..0x1598).
static constexpr uint16_t REG_L1_READ_MISSES = 0x1560;
static constexpr uint16_t REG_L1_WRITE_HITS = 0x1564;
static constexpr uint16_t REG_L1_SECTOR_READS = 0x1568;
static constexpr uint16_t REG_L1_SECTOR_HITS = 0x156c;
static constexpr uint16_t REG_L1_SECTOR_MISSES = 0x1570;
static constexpr uint16_t REG_L1_EVICTIONS = 0x1574;
static constexpr uint16_t REG_L1_MSHR_ALLOCS = 0x1578;
static constexpr uint16_t REG_L1_MSHR_MERGES = 0x157c;
static constexpr uint16_t REG_L1_MSHR_FULL = 0x1580;
static constexpr uint16_t REG_L1_HIT_UNDER_MISS = 0x1584;
static constexpr uint16_t REG_L1_SETS = 0x1588;
static constexpr uint16_t REG_L1_WAYS = 0x158c;
static constexpr uint16_t REG_L1_MSHR_ENTRIES = 0x1590;
static constexpr uint16_t REG_L1_SECTOR_BYTES = 0x1594;
static constexpr uint16_t REG_L1_LINE_BYTES = 0x1598;
// G3.5 v2 aggregate L1I window (0x15b0..0x15e8).
static constexpr uint16_t REG_L1I_REQS = 0x15b0;
static constexpr uint16_t REG_L1I_HITS = 0x15b4;
static constexpr uint16_t REG_L1I_MISSES = 0x15b8;
static constexpr uint16_t REG_L1I_MEM_REQS = 0x15bc;
static constexpr uint16_t REG_L1I_MEM_BYTES = 0x15c0;
static constexpr uint16_t REG_L1I_MSHR_ALLOCS = 0x15c4;
static constexpr uint16_t REG_L1I_MSHR_MERGES = 0x15c8;
static constexpr uint16_t REG_L1I_MSHR_FULL = 0x15cc;
static constexpr uint16_t REG_L1I_HIT_UNDER_MISS = 0x15d0;
static constexpr uint16_t REG_L1I_LINE_FILLS = 0x15d4;
static constexpr uint16_t REG_L1I_EVICTIONS = 0x15d8;
static constexpr uint16_t REG_L1I_SETS = 0x15dc;
static constexpr uint16_t REG_L1I_WAYS = 0x15e0;
static constexpr uint16_t REG_L1I_MSHR_ENTRIES = 0x15e4;
static constexpr uint16_t REG_L1I_LINE_BYTES = 0x15e8;
// A1a CP-side unified virtual memory translation evidence and shootdown window (0x1600..0x1630).
static constexpr uint16_t REG_CP_VM_REQUESTS = 0x1600;
static constexpr uint16_t REG_CP_VM_TLB_HITS = 0x1604;
static constexpr uint16_t REG_CP_VM_TLB_MISSES = 0x1608;
static constexpr uint16_t REG_CP_VM_WALKS = 0x160c;
static constexpr uint16_t REG_CP_VM_WALK_LINES = 0x1610;
static constexpr uint16_t REG_CP_VM_FAULTS = 0x1614;
static constexpr uint16_t REG_CP_VM_FLUSH_ASID_COUNT = 0x1618;
static constexpr uint16_t REG_CP_VM_FLUSH_ALL_COUNT = 0x161c;
static constexpr uint16_t REG_CP_VM_LAST_FAULT_CODE = 0x1620;
static constexpr uint16_t REG_CP_VM_LAST_FAULT_ADDR_LO = 0x1624;
static constexpr uint16_t REG_CP_VM_LAST_FAULT_ADDR_HI = 0x1628;
static constexpr uint16_t REG_CP_VM_FLUSH = 0x162c;
static constexpr uint16_t REG_CP_VM_FLUSH_ASID = 0x1630;
// A1d shared GPU MMU/TLB hierarchy evidence and shootdown window (0x1880..0x18e4).
static constexpr uint16_t REG_SH_MMU_REQUESTS = 0x1880;
static constexpr uint16_t REG_SH_MMU_TLB_HITS = 0x1884;
static constexpr uint16_t REG_SH_MMU_TLB_MISSES = 0x1888;
static constexpr uint16_t REG_SH_MMU_WALKS = 0x188c;
static constexpr uint16_t REG_SH_MMU_PWC_HITS = 0x1890;
static constexpr uint16_t REG_SH_MMU_WALK_LINES = 0x1894;
static constexpr uint16_t REG_SH_MMU_FAULTS = 0x1898;
static constexpr uint16_t REG_SH_MMU_SHOOTDOWNS = 0x189c;
static constexpr uint16_t REG_SH_MMU_FLUSH_ALL_COUNT = 0x18a0;
static constexpr uint16_t REG_SH_MMU_FLUSH_ASID_COUNT = 0x18a4;
static constexpr uint16_t REG_SH_MMU_FLUSH_VMID_COUNT = 0x18a8;
static constexpr uint16_t REG_SH_MMU_INVALIDATED = 0x18ac;
static constexpr uint16_t REG_SH_MMU_DRAIN_CYCLES = 0x18b0;
static constexpr uint16_t REG_SH_MMU_MAX_DRAIN = 0x18b4;
static constexpr uint16_t REG_SH_MMU_LAST_FAULT_INFO = 0x18b8;
static constexpr uint16_t REG_SH_MMU_LAST_FAULT_TAGS = 0x18bc;
static constexpr uint16_t REG_SH_MMU_LAST_FAULT_ADDR_LO = 0x18c0;
static constexpr uint16_t REG_SH_MMU_LAST_FAULT_ADDR_HI = 0x18c4;
static constexpr uint16_t REG_SH_MMU_FAULT_CP = 0x18c8;
static constexpr uint16_t REG_SH_MMU_FAULT_CU_DATA = 0x18cc;
static constexpr uint16_t REG_SH_MMU_FAULT_CU_FETCH = 0x18d0;
static constexpr uint16_t REG_SH_MMU_FAULT_MCU = 0x18e8;
static constexpr uint16_t REG_SH_MMU_STATUS = 0x18d4;
static constexpr uint16_t REG_SH_MMU_FLUSH_ALL = 0x18d8;
static constexpr uint16_t REG_SH_MMU_FLUSH_ASID = 0x18dc;
static constexpr uint16_t REG_SH_MMU_FLUSH_VMID = 0x18e0;
static constexpr uint16_t REG_SH_MMU_VMID = 0x18e4;
// A1b packet-stream ring ABI window (0x1640..0x165c).
static constexpr uint16_t REG_CP_PKT_CAP = 0x1640;
static constexpr uint16_t REG_CP_PKT_OPCODES = 0x1644;
static constexpr uint16_t REG_CP_CTX_RING_MODE = 0x1648;
static constexpr uint16_t REG_CP_PKT_PACKETS = 0x164c;
static constexpr uint16_t REG_CP_PKT_PAYLOAD_DWORDS = 0x1650;
static constexpr uint16_t REG_CP_PKT_FAULTS = 0x1654;
static constexpr uint16_t REG_CP_CTX_FAULT_PKT_HDR = 0x1658;
static constexpr uint16_t REG_CP_CTX_FAULT_PKT_OFF = 0x165c;
static constexpr uint16_t REG_CP_CTX_COND = 0x1660;
// A1c dedicated queue-engine class + evidence and kernel command ring mirrors.
static constexpr uint16_t REG_CP_CTX_ENGINE = 0x1740;
static constexpr uint16_t REG_CP_ENG_STATE = 0x16e0;
static constexpr uint16_t REG_CP_ENG_GFX_RETIRED = 0x16e4;
static constexpr uint16_t REG_CP_ENG_CMP_RETIRED = 0x16e8;
static constexpr uint16_t REG_CP_ENG_GFX_PENDING_CYCLES = 0x16ec;
static constexpr uint16_t REG_CP_ENG_CMP_PENDING_CYCLES = 0x16f0;
static constexpr uint16_t REG_CP_ENG_BOTH_PENDING_CYCLES = 0x16f4;
static constexpr uint16_t REG_CP_ENG_SWITCHES = 0x16f8;
static constexpr uint16_t REG_CP_ENG_SERIAL_CYCLES = 0x16fc;
static constexpr uint16_t REG_CP_ENG_GFX_FAULTS = 0x1700;
static constexpr uint16_t REG_CP_ENG_CMP_FAULTS = 0x1704;
static constexpr uint16_t REG_KCMD_STATE = 0x1710;
static constexpr uint16_t REG_KCMD_HEAD = 0x1714;
static constexpr uint16_t REG_KCMD_TAIL = 0x1718;
static constexpr uint16_t REG_KCMD_DOORBELLS = 0x171c;
static constexpr uint16_t REG_KCMD_CMDS = 0x1720;
static constexpr uint16_t REG_KCMD_FAULTS = 0x1724;
static constexpr uint16_t REG_KCMD_LAST_FAULT = 0x1728;
static constexpr uint16_t REG_KCMD_FAULT_OFF = 0x172c;
static constexpr uint16_t REG_KCMD_ENGINE_ACTIVE = 0x1730;
static constexpr uint16_t REG_KCMD_RING_BASE = 0x1734;
static constexpr uint16_t REG_KCMD_RING_SIZE = 0x1738;
static constexpr uint16_t REG_KCMD_LAST_QID = 0x173c;
// A2b time-slice quantum and host doorbell window (HostRegs.A2B_*).
static constexpr uint16_t REG_A2B_SCHED_QUANTUM = 0x1760;
static constexpr uint16_t REG_A2B_SCHED_SLICES = 0x1764;
static constexpr uint16_t REG_A2B_SCHED_QUANTUM_EXPIRIES = 0x1768;
static constexpr uint16_t REG_A2B_SCHED_SLICE_CYCLES = 0x176c;
static constexpr uint16_t REG_A2B_SCHED_MAX_SLICE_CYCLES = 0x1770;
static constexpr uint16_t REG_A2B_SCHED_PREEMPT_DEFERRED = 0x1774;
static constexpr uint16_t REG_A2B_DOORBELL_ACCEPTED = 0x1778;
static constexpr uint16_t REG_A2B_DOORBELL_INVALID = 0x177c;
static constexpr uint16_t REG_A2B_DOORBELL_FAULTS = 0x1780;
static constexpr uint16_t REG_A2B_DOORBELL_LAST = 0x1784;
static constexpr uint16_t REG_A2B_DOORBELL_PENDING = 0x1788;
static constexpr uint16_t REG_A2B_DOORBELL_RING = 0x178c;
static constexpr uint16_t REG_PERF_I_REQS = 0x0290;
static constexpr uint16_t REG_PERF_I_HITS = 0x0294;
static constexpr uint16_t REG_PERF_I_MEM_REQS = 0x0298;
static constexpr uint16_t REG_PERF_I_MEM_BYTES = 0x029c;
static constexpr uint16_t REG_PERF_TRACE_CAP = 0x02a0;
static constexpr uint16_t REG_PERF_TRACE_OVERFLOW = 0x02a4;
static constexpr uint16_t REG_PERF_TEX_INSTS = 0x02a8;
static constexpr uint16_t REG_PERF_SYS_INSTS = 0x02ac;
static constexpr uint16_t REG_PERF_KERNEL_ID = 0x02b0;
static constexpr uint16_t REG_PERF_SB_PENDING_CYCLES = 0x02b4;
static constexpr uint16_t REG_PERF_SCHED_ELIGIBLE = 0x02b8;
static constexpr uint16_t REG_PERF_SMEM_BANK_CONFLICTS = 0x02bc;
static constexpr uint16_t REG_PERF_GPU_FENCE_OPS = 0x1434;
static constexpr uint16_t REG_PERF_GPU_FENCE_WAIT_CYCLES = 0x1438;
// A3 shader-cluster configuration readback (Host.scala 0x143c).
static constexpr uint16_t REG_CLUSTER_INFO = 0x143c;
// Shared-L2 control/status and counters (docs/perf.md §3.3). The window is
// present only when the RTL build has AuroraConfig.useL2.
static constexpr uint16_t REG_L2_CTL = 0x1300;
static constexpr uint16_t REG_L2_STATUS = 0x1304;
static constexpr uint16_t REG_L2_REQUESTS = 0x1308;
static constexpr uint16_t REG_L2_READS = 0x130c;
static constexpr uint16_t REG_L2_READ_HITS = 0x1310;
static constexpr uint16_t REG_L2_READ_MISSES = 0x1314;
static constexpr uint16_t REG_L2_WRITES = 0x1318;
static constexpr uint16_t REG_L2_WRITE_HITS = 0x131c;
static constexpr uint16_t REG_L2_WRITE_MISSES = 0x1320;
static constexpr uint16_t REG_L2_ATOMICS = 0x1324;
static constexpr uint16_t REG_L2_WRITEBACKS = 0x1328;
static constexpr uint16_t REG_L2_MEM_REQS = 0x132c;
static constexpr uint16_t REG_L2_MEM_READS = 0x1330;
static constexpr uint16_t REG_L2_MEM_WRITES = 0x1334;
static constexpr uint16_t REG_L2_MEM_READ_BYTES = 0x1338;
static constexpr uint16_t REG_L2_MEM_WRITE_BYTES = 0x133c;
static constexpr uint16_t REG_L2_FLUSH_CYCLES = 0x1340;
static constexpr uint16_t REG_L2_LINES = 0x1344;
static constexpr uint16_t REG_L2_LINE_BYTES = 0x1348;
static constexpr uint16_t REG_L2_SETS = 0x134c;
// G4.2 associativity/MSHR extension window (docs/perf.md §3.3).
static constexpr uint16_t REG_L2_WAYS = 0x13b0;
static constexpr uint16_t REG_L2_MSHR_ENTRIES = 0x13b4;
static constexpr uint16_t REG_L2_MSHR_ALLOCS = 0x13b8;
static constexpr uint16_t REG_L2_MSHR_MERGES = 0x13bc;
static constexpr uint16_t REG_L2_MSHR_FULL = 0x13c0;
static constexpr uint16_t REG_L2_HIT_UNDER_MISS = 0x13c4;
static constexpr uint16_t REG_L2_EVICTIONS = 0x13c8;
static constexpr uint16_t REG_L2_ECC_CORRECTED = 0x13cc;
static constexpr uint16_t REG_L2_ECC_UNCORRECTED = 0x13d0;
static constexpr uint16_t REG_L2_BANKS = 0x13d4;
static constexpr uint16_t REG_L2_SECTOR_WRITEBACKS = 0x1400;
static constexpr uint16_t REG_L2_SECTOR_PARTIAL_WRITES = 0x1404;
static constexpr uint16_t REG_L2_SECTOR_BYTES = 0x1408;
static constexpr uint16_t REG_L2_ECC_FAULT = 0x140c;
// G4.2b zero/constant sector compression counters.
static constexpr uint16_t REG_L2_COMP_SECTORS = 0x1440;
static constexpr uint16_t REG_L2_COMP_LINES = 0x1444;
static constexpr uint16_t REG_L2_COMP_DECOMPRESSIONS = 0x1448;
static constexpr uint16_t REG_L2_COMP_AVOIDED_WRITES = 0x144c;
static constexpr uint16_t REG_L2_COMP_AVOIDED_READS = 0x1450;

static constexpr uint16_t REG_L2_SLICES = 0x1458;
static constexpr uint16_t REG_L2_SLICE_BASE = 0x1460;
static constexpr uint16_t REG_L2_SLICE_STRIDE = 0x20;
// Extended 16-slot per-slice window (0x1b00..0x1cff) and A3b scheduler /
// banked-slice evidence window (0x1d00..0x1b27).
static constexpr uint16_t REG_L2_SLICE_EX_BASE = 0x1b00;
static constexpr uint16_t REG_L2_SLICE_EX_STRIDE = 0x20;
static constexpr uint16_t REG_L2_QOS_CTL = 0x1d00;
static constexpr uint16_t REG_L2_QOS_GRANTS = 0x1d04;
static constexpr uint16_t REG_L2_QOS_ROW_HITS = 0x1d08;
static constexpr uint16_t REG_L2_QOS_ROW_MISSES = 0x1d0c;
static constexpr uint16_t REG_L2_QOS_AGE_PICKS = 0x1d10;
static constexpr uint16_t REG_L2_QOS_READ_PICKS = 0x1d14;
static constexpr uint16_t REG_L2_QOS_WRITE_PICKS = 0x1d18;
static constexpr uint16_t REG_L2_QOS_ATOMIC_PICKS = 0x1d1c;
static constexpr uint16_t REG_L2_BANK_PARALLEL_CYCLES = 0x1d20;
static constexpr uint16_t REG_L2_BANK_CONFLICT_CYCLES = 0x1d24;
// G3.5d opt-in sector-fill MSHR evidence window (0x1d40..0x1d7c).
static constexpr uint16_t REG_SECTOR_BASE = 0x1d40;
static constexpr uint16_t REG_SECTOR_CFG = 0x1d40;
static constexpr uint16_t REG_SECTOR_L1_FILLS = 0x1d44;
static constexpr uint16_t REG_SECTOR_L1_FILL_SECTORS = 0x1d48;
static constexpr uint16_t REG_SECTOR_L1_INSTALLS = 0x1d4c;
static constexpr uint16_t REG_SECTOR_L1_REPLAYS = 0x1d50;
static constexpr uint16_t REG_SECTOR_L1_PARTIAL_FILLS = 0x1d54;
static constexpr uint16_t REG_SECTOR_L2_READS = 0x1d58;
static constexpr uint16_t REG_SECTOR_L2_HITS = 0x1d5c;
static constexpr uint16_t REG_SECTOR_L2_MISSES = 0x1d60;
static constexpr uint16_t REG_SECTOR_L2_FILLS = 0x1d64;
static constexpr uint16_t REG_SECTOR_L2_FILL_SECTORS = 0x1d68;
static constexpr uint16_t REG_SECTOR_L2_INSTALLS = 0x1d6c;
static constexpr uint16_t REG_SECTOR_L2_PARTIAL_FILLS = 0x1d70;
static constexpr uint16_t REG_SECTOR_L2_PARTIAL_INSTALLS = 0x1d74;
static constexpr uint16_t REG_SECTOR_L2_UPGRADES = 0x1d78;
static constexpr uint16_t REG_SECTOR_L2_MASK_MERGES = 0x1d7c;
static constexpr uint16_t REG_SECTOR_END = 0x1d80;
// G4.4 bounded two-stage translation window (0x1d80..0x1def).
static constexpr uint16_t REG_TS_MMU_BASE = 0x1d80;
static constexpr uint16_t REG_TS_MMU_CAP = 0x1d80;
static constexpr uint16_t REG_TS_MMU_CTL = 0x1d84;
static constexpr uint16_t REG_TS_MMU_S2_SATP_LO = 0x1d88;
static constexpr uint16_t REG_TS_MMU_S2_SATP_HI = 0x1d8c;
static constexpr uint16_t REG_TS_MMU_FLUSH = 0x1d90;
static constexpr uint16_t REG_TS_MMU_FLUSH_ASID = 0x1d94;
static constexpr uint16_t REG_TS_MMU_STATUS = 0x1d98;
static constexpr uint16_t REG_TS_MMU_REQUESTS = 0x1d9c;
static constexpr uint16_t REG_TS_MMU_STAGE1_TLB_HITS = 0x1da0;
static constexpr uint16_t REG_TS_MMU_STAGE1_TLB_MISSES = 0x1da4;
static constexpr uint16_t REG_TS_MMU_STAGE2_TLB_HITS = 0x1da8;
static constexpr uint16_t REG_TS_MMU_STAGE2_TLB_MISSES = 0x1dac;
static constexpr uint16_t REG_TS_MMU_STAGE1_WALKS = 0x1db0;
static constexpr uint16_t REG_TS_MMU_STAGE2_WALKS = 0x1db4;
static constexpr uint16_t REG_TS_MMU_WALK_LINES = 0x1db8;
static constexpr uint16_t REG_TS_MMU_TRANSLATIONS = 0x1dbc;
static constexpr uint16_t REG_TS_MMU_STAGE1_FAULTS = 0x1dc0;
static constexpr uint16_t REG_TS_MMU_STAGE2_FAULTS = 0x1dc4;
static constexpr uint16_t REG_TS_MMU_REJECTS = 0x1dc8;
static constexpr uint16_t REG_TS_MMU_LAST_FAULT_INFO = 0x1dcc;
static constexpr uint16_t REG_TS_MMU_LAST_FAULT_VA_LO = 0x1dd0;
static constexpr uint16_t REG_TS_MMU_LAST_FAULT_VA_HI = 0x1dd4;
static constexpr uint16_t REG_TS_MMU_LAST_FAULT_GPA_LO = 0x1dd8;
static constexpr uint16_t REG_TS_MMU_LAST_FAULT_GPA_HI = 0x1ddc;
static constexpr uint16_t REG_TS_MMU_LAST_FAULT_TAGS = 0x1de0;
static constexpr uint16_t REG_TS_MMU_FAULT_CLEAR = 0x1de4;
static constexpr uint16_t REG_TS_MMU_FLUSH_COUNT = 0x1de8;
static constexpr uint16_t REG_TS_MMU_FLUSH_ASID_COUNT = 0x1dec;
static constexpr uint16_t REG_TS_MMU_END = 0x1df0;
static constexpr uint32_t TS_MMU_CAP_VALUE = 0x27193f;
// A5b/A5c bounded COPY/FILL engine evidence window (0x1e00..0x1e73).
static constexpr uint16_t REG_COPY_BASE = 0x1e00;
static constexpr uint16_t REG_COPY_STATUS = 0x1e00;
static constexpr uint16_t REG_COPY_CMDS = 0x1e04;
static constexpr uint16_t REG_COPY_BYTES_COPIED = 0x1e08;
static constexpr uint16_t REG_COPY_BYTES_FILLED = 0x1e0c;
static constexpr uint16_t REG_COPY_LINE_READS = 0x1e10;
static constexpr uint16_t REG_COPY_LINE_WRITES = 0x1e14;
static constexpr uint16_t REG_COPY_FAULTS = 0x1e18;
static constexpr uint16_t REG_COPY_LAST_OP_CTX = 0x1e1c;
static constexpr uint16_t REG_COPY_LAST_SIZE = 0x1e20;
static constexpr uint16_t REG_COPY_LAST_SRC_LO = 0x1e24;
static constexpr uint16_t REG_COPY_LAST_SRC_HI = 0x1e28;
static constexpr uint16_t REG_COPY_LAST_DST_LO = 0x1e2c;
static constexpr uint16_t REG_COPY_LAST_DST_HI = 0x1e30;
static constexpr uint16_t REG_COPY_LAST_PATTERN = 0x1e34;
static constexpr uint16_t REG_COPY_LAST_MODE = 0x1e38;
static constexpr uint16_t REG_COPY_LAST_FAULT = 0x1e3c;
static constexpr uint16_t REG_COPY_LAST_FAULT_ADDR_LO = 0x1e40;
static constexpr uint16_t REG_COPY_LAST_FAULT_ADDR_HI = 0x1e44;
static constexpr uint16_t REG_COPY_LAST_CYCLES = 0x1e48;
static constexpr uint16_t REG_COPY_LAST_BYTES = 0x1e4c;
static constexpr uint16_t REG_COPY_LAST_LINES_READ = 0x1e50;
static constexpr uint16_t REG_COPY_LAST_LINES_WRITTEN = 0x1e54;

static constexpr uint16_t REG_COPY_LIST_CMDS = 0x1e58;
static constexpr uint16_t REG_COPY_LIST_ENTRIES = 0x1e5c;
static constexpr uint16_t REG_COPY_LIST_LAST_COUNT = 0x1e60;
static constexpr uint16_t REG_COPY_LIST_LAST_HEAD = 0x1e64;
static constexpr uint16_t REG_COPY_LIST_LAST_TAIL = 0x1e68;
static constexpr uint16_t REG_COPY_LIST_LAST_STATUS = 0x1e6c;
static constexpr uint16_t REG_COPY_LIST_LAST_BYTES = 0x1e70;
static constexpr uint16_t REG_COPY_END = 0x1e74;
// G3.2/G3.1b opt-in banked RF / operand-collector evidence (0x20a0..0x20d4).
static constexpr uint16_t REG_RF_BASE = 0x20a0;
static constexpr uint16_t REG_RF_CFG = 0x20a0;
static constexpr uint16_t REG_RF_CTL = 0x20a4;
static constexpr uint16_t REG_RF_READS = 0x20a8;
static constexpr uint16_t REG_RF_UNIFORM_READS = 0x20ac;
static constexpr uint16_t REG_RF_BANK_CONFLICTS = 0x20b0;
static constexpr uint16_t REG_RF_CONFLICT_CYCLES = 0x20b4;
static constexpr uint16_t REG_RF_COLLECT_CYCLES = 0x20b8;
static constexpr uint16_t REG_RF_COLLECTOR_ENTERED = 0x20bc;
static constexpr uint16_t REG_RF_COLLECTOR_ISSUED = 0x20c0;
static constexpr uint16_t REG_RF_COLLECTOR_BYPASS = 0x20c4;
static constexpr uint16_t REG_RF_COLLECTOR_STALLS = 0x20c8;
static constexpr uint16_t REG_RF_COLLECTOR_DISCARDS = 0x20cc;
static constexpr uint16_t REG_RF_BANKED_WRITES = 0x20d0;
static constexpr uint16_t REG_RF_LAST_INFO = 0x20d4;
static constexpr uint16_t REG_RF_END = 0x20d8;
// G6.6s opt-in multi-slice texture requester window (0x2160..0x21bf) in the
// reserved free range above ATS (0x2100..0x215f).
static constexpr uint16_t REG_TMU_SLICE_BASE = 0x2160;
static constexpr uint16_t REG_TMU_SLICE_CTL = 0x2160;
static constexpr uint16_t REG_TMU_SLICE_SLICES = 0x2164;
static constexpr uint16_t REG_TMU_SLICE_CUS = 0x2168;
static constexpr uint16_t REG_TMU_SLICE_REQS = 0x216c;
static constexpr uint16_t REG_TMU_SLICE_RESPS = 0x2170;
static constexpr uint16_t REG_TMU_SLICE_TEXELS = 0x2174;
static constexpr uint16_t REG_TMU_SLICE_FAULTS = 0x2178;
static constexpr uint16_t REG_TMU_SLICE_STALLS = 0x217c;
static constexpr uint16_t REG_TMU_SLICE_PORT_BASE = 0x2180;
static constexpr uint16_t REG_TMU_SLICE_PORT_STRIDE = 0x10;
static constexpr uint16_t REG_TMU_SLICE_PORT_REQS = 0x2180;
static constexpr uint16_t REG_TMU_SLICE_PORT_RESPS = 0x2184;
static constexpr uint16_t REG_TMU_SLICE_PORT_TEXELS = 0x2188;
static constexpr uint16_t REG_TMU_SLICE_PORT_FAULTS = 0x218c;
static constexpr uint16_t REG_TMU_SLICE_END = 0x21c0;
// Physical 4-TMU arbitration/contention evidence (0x2a40..0x2a7f, 16 words).
static constexpr uint16_t REG_TMU_ARB_BASE = 0x2a40;
static constexpr uint16_t REG_TMU_ARB_CTL = 0x2a40;
static constexpr uint16_t REG_TMU_ARB_GRANT_CYCLES = 0x2a44;
static constexpr uint16_t REG_TMU_ARB_CONTENTION_CYCLES = 0x2a48;
static constexpr uint16_t REG_TMU_ARB_STARVATION_CYCLES = 0x2a4c;
static constexpr uint16_t REG_TMU_ARB_MAX_WAIT_AGE = 0x2a50;
static constexpr uint16_t REG_TMU_ARB_GRANTS_BASE = 0x2a54;
static constexpr uint16_t REG_TMU_ARB_GRANTS_STRIDE = 0x4;
static constexpr uint16_t REG_TMU_ARB_GRANTS_END = 0x2a64;
static constexpr uint16_t REG_TMU_ARB_WAITS_BASE = 0x2a64;
static constexpr uint16_t REG_TMU_ARB_WAITS_STRIDE = 0x4;
static constexpr uint16_t REG_TMU_ARB_WAITS_END = 0x2a74;
static constexpr uint16_t REG_TMU_ARB_END = 0x2a80;
// A3.2 opt-in scalar/uniform datapath and export-bus window
// (Host.scala SCALAR_* at the disjoint 0x2480..0x24dc reservation).
static constexpr uint16_t REG_SCALAR_BASE = 0x2480;
static constexpr uint16_t REG_SCALAR_CAP = 0x2480;
static constexpr uint16_t REG_SCALAR_CFG = 0x2484;
static constexpr uint16_t REG_SCALAR_CTL = 0x2488;
static constexpr uint16_t REG_SCALAR_STATUS = 0x248c;
static constexpr uint16_t REG_SCALAR_ACCEPTED = 0x2490;
static constexpr uint16_t REG_SCALAR_POPPED = 0x2494;
static constexpr uint16_t REG_SCALAR_OCCUPANCY = 0x2498;
static constexpr uint16_t REG_SCALAR_STALLS = 0x249c;
static constexpr uint16_t REG_SCALAR_REJECTS = 0x24a0;
static constexpr uint16_t REG_SCALAR_FAULTS = 0x24a4;
static constexpr uint16_t REG_SCALAR_LAST_FAULT = 0x24a8;
static constexpr uint16_t REG_SCALAR_LAST_REJECT = 0x24ac;
static constexpr uint16_t REG_SCALAR_INSTS = 0x24b0;
static constexpr uint16_t REG_SCALAR_READS = 0x24b4;
static constexpr uint16_t REG_SCALAR_EXPORTS = 0x24b8;
static constexpr uint16_t REG_SCALAR_EXPORT_STALLS = 0x24bc;
static constexpr uint16_t REG_SCALAR_INST_REJECTS = 0x24c0;
static constexpr uint16_t REG_SCALAR_LAST_INFO = 0x24c4;
static constexpr uint16_t REG_SCALAR_HEAD = 0x24c8;
static constexpr uint16_t REG_SCALAR_TAIL = 0x24cc;
static constexpr uint16_t REG_SCALAR_REC_SEL = 0x24d0;
static constexpr uint16_t REG_SCALAR_REC_META = 0x24d4;
static constexpr uint16_t REG_SCALAR_REC_VALUE = 0x24d8;
static constexpr uint16_t REG_SCALAR_POP = 0x24dc;
static constexpr uint16_t REG_SCALAR_END = 0x24e0;
// A4a/A1e graphics virtual-memory translation evidence window (0x1f00..0x1f37).
static constexpr uint16_t REG_GFX_VM_BASE = 0x1f00;
static constexpr uint16_t REG_GFX_VM_REQUESTS = 0x1f00;
static constexpr uint16_t REG_GFX_VM_TLB_HITS = 0x1f04;
static constexpr uint16_t REG_GFX_VM_TLB_MISSES = 0x1f08;
static constexpr uint16_t REG_GFX_VM_WALKS = 0x1f0c;
static constexpr uint16_t REG_GFX_VM_WALK_LINES = 0x1f10;
static constexpr uint16_t REG_GFX_VM_FAULTS = 0x1f14;
static constexpr uint16_t REG_GFX_VM_FLUSH_ASID_COUNT = 0x1f18;
static constexpr uint16_t REG_GFX_VM_FLUSH_ALL_COUNT = 0x1f1c;
static constexpr uint16_t REG_GFX_VM_LAST_FAULT_CODE = 0x1f20;
static constexpr uint16_t REG_GFX_VM_LAST_FAULT_ADDR_LO = 0x1f24;
static constexpr uint16_t REG_GFX_VM_LAST_FAULT_ADDR_HI = 0x1f28;
static constexpr uint16_t REG_GFX_VM_LAST_FAULT_TAGS = 0x1f2c;
static constexpr uint16_t REG_GFX_VM_FAULT_CLEAR = 0x1f30;
static constexpr uint16_t REG_GFX_VM_SHARED_FAULT_COUNT = 0x1f34;
static constexpr uint16_t REG_GFX_VM_END = 0x1f38;
// A3b pipelined L2/fabric evidence window (0x16c0..0x16df).
static constexpr uint16_t REG_L2_PIPE_CFG = 0x16c0;
static constexpr uint16_t REG_L2_PIPE_MAX_OUT = 0x16c4;
static constexpr uint16_t REG_L2_PIPE_BUSY_CYCLES = 0x16c8;
static constexpr uint16_t REG_L2_PIPE_RESP_CYCLES = 0x16cc;
static constexpr uint16_t REG_L2_PIPE_RESP_COUNT = 0x16d0;
static constexpr uint16_t REG_L2_PIPE_INFLIGHT_CYCLES = 0x16d4;
static constexpr uint16_t REG_L2_PIPE_CONFLICT_STALLS = 0x16d8;
static constexpr uint16_t REG_L2_PIPE_DEPTH_STALLS = 0x16dc;
static constexpr uint16_t REG_PERF_CU_BASE = 0x0300;
static constexpr uint16_t PERF_CU_STRIDE = 0x0100;

static constexpr uint16_t PERF_CU_CYCLES = 0x0000;
static constexpr uint16_t PERF_CU_WARPS_ACTIVE = 0x0004;
static constexpr uint16_t PERF_CU_ISSUED = 0x0008;
static constexpr uint16_t PERF_CU_ISSUE_SLOTS = 0x000c;
static constexpr uint16_t PERF_CU_SCHED_BUBBLE = 0x0010;
static constexpr uint16_t PERF_CU_MEM_STALL = 0x0014;
static constexpr uint16_t PERF_CU_BAR_STALL = 0x0018;
static constexpr uint16_t PERF_CU_FETCH_STALL = 0x001c;
static constexpr uint16_t PERF_CU_EXEC_CYCLES = 0x0020;
static constexpr uint16_t PERF_CU_BRANCHES = 0x0024;
static constexpr uint16_t PERF_CU_FP_INSTS = 0x0028;
static constexpr uint16_t PERF_CU_MEM_INSTS = 0x002c;
static constexpr uint16_t PERF_CU_ALU_INSTS = 0x0030;
static constexpr uint16_t PERF_CU_MISC_INSTS = 0x0034;
static constexpr uint16_t PERF_CU_MMA_INSTS = 0x0038;
static constexpr uint16_t PERF_CU_TEX_INSTS = 0x003c;
static constexpr uint16_t PERF_CU_SYS_INSTS = 0x0040;
static constexpr uint16_t PERF_CU_WG_DONE = 0x0044;
static constexpr uint16_t PERF_CU_WARP_ISSUED = 0x0048;
static constexpr uint16_t PERF_CU_TRACE_COUNT = 0x0068;
static constexpr uint16_t PERF_CU_TRACE_CAP = 0x006c;
static constexpr uint16_t PERF_CU_TRACE_OVERFLOW = 0x0070;
static constexpr uint16_t PERF_CU_TRACE_INDEX = 0x0074;
static constexpr uint16_t PERF_CU_TRACE_WG = 0x0078;
static constexpr uint16_t PERF_CU_TRACE_KERNEL = 0x007c;
static constexpr uint16_t PERF_CU_TRACE_START_LO = 0x0080;
static constexpr uint16_t PERF_CU_TRACE_START_HI = 0x0084;
static constexpr uint16_t PERF_CU_TRACE_END_LO = 0x0088;
static constexpr uint16_t PERF_CU_TRACE_END_HI = 0x008c;
static constexpr uint16_t PERF_CU_PC_INDEX = 0x0090;
static constexpr uint16_t PERF_CU_PC_TAG = 0x0094;
static constexpr uint16_t PERF_CU_PC_COUNT = 0x0098;
static constexpr uint16_t PERF_CU_PC_ENTRIES = 0x009c;
static constexpr uint16_t PERF_CU_L1_READ_REQS = 0x00a0;
static constexpr uint16_t PERF_CU_L1_READ_HITS = 0x00a4;
static constexpr uint16_t PERF_CU_L1_WRITE_REQS = 0x00a8;
static constexpr uint16_t PERF_CU_L1_ATOMIC_REQS = 0x00ac;
static constexpr uint16_t PERF_CU_L1_MEM_REQS = 0x00b0;
static constexpr uint16_t PERF_CU_L1_MEM_BYTES = 0x00b4;
static constexpr uint16_t PERF_CU_I_REQS = 0x00b8;
static constexpr uint16_t PERF_CU_I_HITS = 0x00bc;
static constexpr uint16_t PERF_CU_I_MEM_REQS = 0x00c0;
static constexpr uint16_t PERF_CU_I_MEM_BYTES = 0x00c4;
static constexpr uint16_t PERF_CU_SB_DISPATCHES = 0x00c8;
static constexpr uint16_t PERF_CU_SB_COMPLETES = 0x00cc;
static constexpr uint16_t PERF_CU_SB_PENDING = 0x00d0;
static constexpr uint16_t PERF_CU_SB_MAX_PENDING = 0x00d4;
static constexpr uint16_t PERF_CU_SCHED_ELIGIBLE = 0x00d8;
static constexpr uint16_t PERF_CU_SCHED_GRANTS = 0x00dc;
static constexpr uint16_t PERF_CU_SMEM_BANK_CONFLICTS = 0x00e0;
static constexpr uint16_t PERF_CU_SMEM_BANK_ACCESSES = 0x00e4;
static constexpr uint16_t PERF_CU_SMEM_BANK_CYCLES = 0x00e8;
static constexpr uint16_t PERF_CU_SMEM_WARP_ACCESSES = 0x00ec;

struct Options {
  std::string image;
  std::string script;
  std::string save;
  std::string dump;
  uint64_t dump_addr = 0;
  uint64_t dump_size = 0;
  std::string dump_fb;
  uint64_t max_cycles = 20000000;
  uint32_t grid[3] = {1, 1, 1};
  uint32_t block[3] = {32, 1, 1};
  uint32_t code = 0;
  uint32_t cconst = 0;
  uint32_t entry = 0;
  uint32_t fb_base = 0;
  uint32_t fb_w = 256, fb_h = 256;
  uint32_t coalesce = 1;
  uint32_t l2 = 1;
  // A3b external memory latency in cycles (default 1 keeps the historical
  // immediate-response harness timing and every fast-build cycle contract).
  uint32_t mem_latency = 1;
  // G4.3: host memory writes use the RTL coherent host-write aperture. Set to
  // 0 to use the legacy explicit flush+invalidate fallback (diagnostic A/B).
  uint32_t host_coh = 1;
  std::string perf_trace;
  std::string gpu_fw;
  bool mcu_test = false;
  bool perf = false;
  bool trace = false;
  bool verbose = false;
  bool quiet = false;
};

static Options opt;
// A script that drives the CP directly has its own completion conditions and
// does not use the legacy host CONTROL/STATUS grid. `E` marks that mode so the
// final legacy-status check (which would report "kernel did not complete")
// does not fail it.
static bool scriptCpOnly = false;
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
static bool load_gpu_fw(const std::string &path);
static bool run_mcu_test();
static bool mcu_cmd(uint8_t op, uint32_t arg, uint32_t *out = nullptr,
                    uint32_t *status = nullptr,
                    uint64_t max_cycles = 2000000);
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

// Backing-store word write without any host/L2 side effects. This is what the
// memory model itself uses (device writes and atomic RMW); `put_word` below is
// the *host* path and additionally maintains the L2 coherence contract.
static void mem_put_word(uint64_t addr, uint32_t v) {
  for (int i = 0; i < 4; i++) mem[(addr + i) % MEM_BYTES] = (v >> (8 * i)) & 0xff;
}

// The Verilator host owns the backing array and writes device memory out of
// band (ring staging, test inputs, descriptors). `put_word` uses the RTL
// coherent host-write aperture (`HostCohPort`): the GPU cleans and invalidates
// the matching L2 line and quiesces the device stream, the testbench applies
// the store to the backing array, then releases the aperture. With
// `--host-coh 0` the legacy explicit flush+invalidate sequence is used, which
// is kept as a fallback/diagnostic path.
static bool l2_active() { return dut != nullptr && opt.l2 != 0; }

static void l2_sync() {
  if (!l2_active()) return;
  host_write(REG_L2_CTL, 0x1u | 0x2u);  // enable + flush request
  for (int i = 0; i < 200000; i++) {
    if ((host_read(REG_L2_STATUS) & 0x2u) == 0) return;
    if (i > 0 && (i % 50000) == 0) {
      fprintf(stderr, "[l2] flush still busy after %d polls (status=0x%x, "
                      "flush_cycles=%u, reqs=%u)\n", i,
              host_read(REG_L2_STATUS), host_read(REG_L2_FLUSH_CYCLES),
              host_read(REG_L2_REQUESTS));
    }
    step();
  }
  fprintf(stderr, "[l2] flush did not complete\n");
}

static void l2_invalidate() {
  if (!l2_active()) return;
  host_write(REG_L2_CTL, 0x1u | 0x4u);  // enable + invalidate request
}

// Drive the coherent host-write aperture for one 4-byte store. The store is
// applied to the backing array only after the GPU reports `done`, and the
// aperture stays open until after the store, so no device request can refill
// the line in between.
static void coh_put_word(uint64_t addr, uint32_t v) {
  dut->io_coh_valid = 1;
  dut->io_coh_addr = addr;
  dut->eval();
  uint64_t guard = 0;
  while (!dut->io_coh_done) {
    if (++guard > 2000000ull) {
      std::fprintf(stderr, "[coh] aperture did not complete (addr=0x%llx)\n",
                   (unsigned long long)addr);
      std::exit(1);
    }
    // Advance through the full memory-port service path: a pending L2 flush
    // or dirty-line clean triggered by an earlier GPU event may still need
    // external memory writeback/response completion before coherence starts.
    step();
  }
  mem_put_word(addr, v);
  dut->io_coh_valid = 0;
  dut->io_coh_addr = 0;
  dut->eval();
  tick();
}

static bool g_fast_stage = false;

// Bulk test staging for the scheduler stages: the GPU/CP is quiescent while a
// block is staged, so flush dirty L2 lines once, write the backing store
// directly, then invalidate L2 once before releasing the device. This keeps
// the same coherence contract as put_word while avoiding a full host-coherent
// line round-trip per staged word.
static void stage_begin() {
  l2_sync();
  g_fast_stage = true;
}
static void stage_end() {
  g_fast_stage = false;
  l2_invalidate();
  step();
  step();
}

static void put_word(uint64_t addr, uint32_t v) {
  if (g_fast_stage) {
    mem_put_word(addr, v);
    return;
  }
  if (l2_active() && opt.host_coh) {
    coh_put_word(addr, v);
    return;
  }
  l2_sync();
  mem_put_word(addr, v);
  l2_invalidate();
}

static void put_word64(uint64_t addr, uint64_t v) {
  put_word(addr, (uint32_t)v);
  put_word(addr + 4, (uint32_t)(v >> 32));
}

// Host-side SHA-256 matching the firmware gate (standard SHA-256 over the
// little-endian payload bytes; digest words are big-endian 32-bit words).
static uint32_t sha256_host_rr(uint32_t x, uint32_t n) {
  return (x >> n) | (x << (32 - n));
}
static void sha256_host_block(uint32_t h[8], uint32_t w[16]) {
  static const uint32_t k[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcFu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
  uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],q=h[7];
  for (uint32_t i=0;i<64;i++) {
    uint32_t x;
    if (i<16) x=w[i];
    else {
      uint32_t w15=w[(i-15)&15], w2=w[(i-2)&15];
      uint32_t s0=sha256_host_rr(w15,7)^sha256_host_rr(w15,18)^(w15>>3);
      uint32_t s1=sha256_host_rr(w2,17)^sha256_host_rr(w2,19)^(w2>>10);
      x = w[i&15] = w[(i-16)&15]+s0+w[(i-7)&15]+s1;
    }
    uint32_t t1=q+(sha256_host_rr(e,6)^sha256_host_rr(e,11)^sha256_host_rr(e,25))+
                  ((e&f)^(~e&g))+k[i]+x;
    uint32_t t2=(sha256_host_rr(a,2)^sha256_host_rr(a,13)^sha256_host_rr(a,22))+
                  ((a&b)^(a&c)^(b&c));
    q=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
  }
  h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=q;
}
static void sha256_host(uint32_t addr, uint32_t len, uint32_t out[8]) {
  static const uint32_t iv[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                                 0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
  uint32_t h[8], w[16];
  for (int i=0;i<8;i++) h[i]=iv[i];
  uint32_t n=len>>6, rem=len&63u;
  auto swap = [](uint32_t x) {
    return (x<<24)|((x&0xff00u)<<8)|((x>>8)&0xff00u)|(x>>24);
  };
  for (uint32_t b=0;b<n;b++) {
    for (uint32_t i=0;i<16;i++) w[i]=swap(get_word(addr+(b<<6)+(i<<2)));
    sha256_host_block(h,w);
  }
  for (int i=0;i<16;i++) w[i]=0;
  for (uint32_t i=0;i<(rem>>2);i++) w[i]=swap(get_word(addr+(n<<6)+(i<<2)));
  w[rem>>2]=0x80000000u;
  if (rem>=56u) { sha256_host_block(h,w); for (int i=0;i<16;i++) w[i]=0; }
  w[15]=len<<3;
  sha256_host_block(h,w);
  for (int i=0;i<8;i++) out[i]=h[i];
}
static void stage_update_header(uint32_t hdr, uint32_t version, uint32_t len) {
  put_word(hdr+0, MCU_UPD_MAGIC);
  put_word(hdr+4, version);
  put_word(hdr+8, len);
  put_word(hdr+12, 0);
  put_word(hdr+16, MCU_UPD_MAGIC + version + len);
  put_word(hdr+20, 0);
  put_word(hdr+24, 0);
  put_word(hdr+28, 0);
  uint32_t digest[8];
  sha256_host(hdr+64, len, digest);
  for (int i=0;i<8;i++) put_word(hdr+4*(8+i), digest[i]);
}

// Flat vecadd image used by the firmware-driven DISPATCH test: 32 threads
// compute C[i] = A[i] + B[i] with A[i]=i and B[i]=100+i, so C[i] = 100+2*i.
// The AISA v1 words are the same ones tests/make_smoke.py assembles, so the
// test does not depend on the assembler being built.
static void stage_dispatch_kernel() {
  static const uint64_t code[] = {
    0x4040080000000200ull, 0x09c0102000000200ull, 0x4800200000100000ull,
    0x4800280000000000ull, 0x0000208100000000ull, 0x2000308000000080ull,
    0x4800400000110000ull, 0x4800480000000000ull, 0x0000410100000000ull,
    0x2000390000000080ull, 0x000030c380000000ull, 0x4800500000120000ull,
    0x4800580000000000ull, 0x0000514100000000ull, 0x2040014300000080ull,
    0x30c0000000000000ull,
  };
  for (size_t i = 0; i < sizeof(code) / sizeof(code[0]); i++)
    put_word64(8 * i, code[i]);
  for (int i = 0; i < 32; i++) {
    put_word(0x1000 + 4 * i, (uint32_t)i);
    put_word(0x1100 + 4 * i, 100u + (uint32_t)i);
    put_word(0x1200 + 4 * i, 0);
  }
}

// Pre-assembled two-grid compute kernel from tests/programs/sched_grid.s.
// Loaded at 0x8000 so the earlier firmware-built DISPATCH image at address 0
// stays intact. Entry offsets 0 and 0x200 select grids A and B; outputs are
// outA[wg*32+lane] = wg*69+lane at 0x10000 and
// outB[wg*32+lane] = wg*85+lane+7 at 0x18000.
static void stage_preempt_grid_kernel() {
  static const struct { uint32_t off; uint64_t word; } code[] = {
    {0x0000u, 0x4040080000000200ULL}, {0x0008u, 0x4040100000000500ULL},
    {0x0010u, 0x09c0184000000500ULL}, {0x0018u, 0x0000082180000000ULL},
    {0x0020u, 0x09c0202000000200ULL}, {0x0028u, 0x4800300001000000ULL},
    {0x0030u, 0x4800380000000000ULL}, {0x0038u, 0x000030c200000000ULL},
    {0x0040u, 0x08c0284004002500ULL}, {0x0048u, 0x204000c280000080ULL},
    {0x0050u, 0x30c0000000000000ULL},
    {0x0200u, 0x4040080000000200ULL}, {0x0208u, 0x4040100000000500ULL},
    {0x0210u, 0x09c0184000000500ULL}, {0x0218u, 0x0000082180000000ULL},
    {0x0220u, 0x09c0202000000200ULL}, {0x0228u, 0x4800300001800000ULL},
    {0x0230u, 0x4800380000000000ULL}, {0x0238u, 0x000030c200000000ULL},
    {0x0240u, 0x08c0284004003500ULL}, {0x0248u, 0x080028a000000700ULL},
    {0x0250u, 0x204000c280000080ULL}, {0x0258u, 0x30c0000000000000ULL},
  };
  for (const auto &e : code)
    put_word64(0x8000u + e.off, e.word);
}

static void put_dispatch_desc(uint32_t addr, uint32_t code, uint32_t entry,
                              uint32_t grid, uint32_t block) {
  put_word(addr + 0x00, code);
  put_word(addr + 0x0c, entry);
  put_word(addr + 0x20, grid);
  put_word(addr + 0x24, 1);
  put_word(addr + 0x28, 1);
  put_word(addr + 0x2c, block);
  put_word(addr + 0x30, 1);
  put_word(addr + 0x34, 1);
}

static void put_dispatch_fence_ring(uint32_t ring, uint32_t desc, uint32_t fence) {
  put_word(ring + 0x00, 1);              // DISPATCH
  put_word(ring + 0x04, 64u << 16);
  put_word(ring + 0x08, desc);
  put_word(ring + 0x0c, 0);
  put_word(ring + 0x10, 5);              // FENCE
  put_word(ring + 0x14, 0);
  put_word(ring + 0x18, fence);
  put_word(ring + 0x1c, 0);
}

static void put_timestamp_fence_ring(uint32_t ring, uint32_t dst, uint32_t fence) {
  put_word(ring + 0x00, 7);              // TIMESTAMP
  put_word(ring + 0x04, 0);
  put_word(ring + 0x08, dst);
  put_word(ring + 0x0c, 0);
  put_word(ring + 0x10, 5);              // FENCE
  put_word(ring + 0x14, 0);
  put_word(ring + 0x18, fence);
  put_word(ring + 0x1c, 0);
}

static void put_kcmd_ring_ctl(uint32_t addr, uint32_t base, uint32_t size,
                              uint32_t tail) {
  put_word(addr + 4 * KCMD_RING_CTL_BASE_LO, base);
  put_word(addr + 4 * KCMD_RING_CTL_BASE_HI, 0);
  put_word(addr + 4 * KCMD_RING_CTL_SIZE, size);
  put_word(addr + 4 * KCMD_RING_CTL_TAIL, tail);
}

static void put_queue_desc(uint32_t addr, uint32_t qid, uint32_t ring_base,
                           uint32_t size, uint32_t tail, uint32_t fence,
                           uint32_t priority, uint32_t flags, uint32_t owner,
                           uint32_t satp_lo = 0, uint32_t satp_hi = 0,
                           uint32_t vmid = 0, uint32_t engine = 0) {
  put_word(addr + 4 * MCU_QUEUE_DESC_RING_BASE_LO, ring_base);
  put_word(addr + 4 * MCU_QUEUE_DESC_RING_BASE_HI, 0);
  put_word(addr + 4 * MCU_QUEUE_DESC_RING_SIZE, size);
  put_word(addr + 4 * MCU_QUEUE_DESC_TAIL, tail);
  put_word(addr + 4 * MCU_QUEUE_DESC_FENCE_LO, fence);
  put_word(addr + 4 * MCU_QUEUE_DESC_FENCE_HI, 0);
  put_word(addr + 4 * MCU_QUEUE_DESC_QUEUE_ID, qid);
  put_word(addr + 4 * MCU_QUEUE_DESC_PRIORITY, priority);
  put_word(addr + 4 * MCU_QUEUE_DESC_FLAGS, flags);
  put_word(addr + 4 * MCU_QUEUE_DESC_OWNER, owner);
  put_word(addr + 4 * MCU_QUEUE_DESC_PT_SATP_LO, satp_lo);
  put_word(addr + 4 * MCU_QUEUE_DESC_PT_SATP_HI, satp_hi);
  put_word(addr + 4 * MCU_QUEUE_DESC_PT_VMID, vmid);
  put_word(addr + 4 * MCU_QUEUE_DESC_ENGINE, engine);
}

static void put_cq_cfg(uint32_t addr, uint32_t base_lo, uint32_t base_hi,
                       uint32_t size, uint32_t entry_size) {
  put_word(addr + 4u * MCU_CQ_CFG_BASE_LO, base_lo);
  put_word(addr + 4u * MCU_CQ_CFG_BASE_HI, base_hi);
  put_word(addr + 4u * MCU_CQ_CFG_SIZE, size);
  put_word(addr + 4u * MCU_CQ_CFG_ENTRY_SIZE, entry_size);
}

static void put_kcmd_record(uint32_t ring, uint32_t off, uint32_t opcode,
                            uint32_t owner, uint32_t arg0, uint64_t payload) {
  put_word(ring + off + 0x0, (opcode & 0xffffu) | ((owner & 0xffu) << 16));
  put_word(ring + off + 0x4, arg0);
  put_word(ring + off + 0x8, (uint32_t)(payload & 0xffffffffu));
  put_word(ring + off + 0xc, (uint32_t)((payload >> 32) & 0xffffffffu));
}

static bool sched_query_cmd(uint32_t qid, uint32_t field, uint32_t *out,
                            uint32_t *st) {
  return mcu_cmd(MCU_CMD_SCHED_QUERY, (field << 8) | qid, out, st);
}

static void put_cmd16(uint32_t ring, uint32_t off, uint32_t opcode,
                      uint32_t size, uint32_t payload) {
  put_word(ring + off + 0x0, opcode);
  put_word(ring + off + 0x4, (size & 0xffffu) << 16);
  put_word(ring + off + 0x8, payload);
  put_word(ring + off + 0xc, 0);
}

static void put_draw_desc_a2b(uint32_t base, uint32_t fb) {
  const uint32_t vs_code = 0x20000u;
  const uint32_t fs_code = 0x20800u;
  const uint32_t vs_const = 0x21400u;
  const uint32_t fs_const = 0x21480u;
  const uint32_t vertex_in = 0x21000u;
  const uint32_t vertex_out = 0x22000u;
  const uint32_t frag_base = 0x10000u;
  const uint32_t count_addr = 0x3000u;
  put_word64(base + 0x00, vs_code);
  put_word64(base + 0x08, vs_const);
  put_word(base + 0x10, 1);
  put_word(base + 0x14, 1);
  put_word(base + 0x18, 1);
  put_word(base + 0x1c, 3);
  put_word(base + 0x20, 1);
  put_word(base + 0x24, 1);
  put_word(base + 0x28, 3);
  put_word(base + 0x2c, 1);
  put_word64(base + 0x30, vertex_out);
  put_word64(base + 0x38, frag_base);
  put_word64(base + 0x40, fb);
  put_word64(base + 0x48, 0);
  put_word64(base + 0x50, count_addr);
  put_word64(base + 0x58, fs_code);
  put_word64(base + 0x60, fs_const);
  put_word(base + 0x68, 0);
  put_word(base + 0x6c, 0xFu << 6);
  put_word(base + 0x70, 16);
  put_word(base + 0x74, 16);
  put_word64(base + 0x78, 0);
  (void)vertex_in;
}

static void stage_a2b_graphics_kernel() {
  static const uint64_t vs[] = {
    0x4040080000001100ull, 0x09c0102000000400ull, 0x2180d00000001880ull,
    0x2180d80000001c80ull, 0x4000234000000000ull, 0x4800280000000000ull,
    0x0000208100000000ull, 0x2000508000000080ull, 0x2000588000000480ull,
    0x2000608000000880ull, 0x2000688000000c80ull, 0x2180a00000000080ull,
    0x2180a80000000480ull, 0x2180b00000000880ull, 0x2180b80000000c80ull,
    0x2180c00000001080ull, 0x1080714a00000000ull, 0x100071ca00000000ull,
    0x108071cb00000000ull, 0x108071cb80000000ull, 0x120071c000000000ull,
    0x1080796a80000000ull, 0x100079ea00000000ull, 0x108079eb00000000ull,
    0x108079eb80000000ull, 0x120079e000000000ull, 0x108081ac00000000ull,
    0x1200820000000000ull, 0x4800880001000000ull, 0x4000236000000000ull,
    0x4800280000000000ull, 0x09c0382000000500ull, 0x0000208380000000ull,
    0x2040008700000080ull, 0x2040008780000480ull, 0x2040008800000880ull,
    0x2040008880000c80ull, 0x2040008600001080ull, 0x30c0000000000000ull
  };
  static const uint64_t fs[] = {
    0x4040080000000500ull, 0x4040100000000200ull, 0x09c0182000000500ull,
    0x0000186100000000ull, 0x4800200000300000ull, 0x4800280000000000ull,
    0x2000308000000080ull, 0x02c0006300000000ull, 0x09c0386000000600ull,
    0x4800400001000000ull, 0x4800480000000000ull, 0x0000410380000000ull,
    0x2020510000000080ull, 0x2020590000000480ull, 0x2020610000001080ull,
    0x09c0694000000100ull, 0x090069a00000ff00ull, 0x09c0716000000100ull,
    0x090071c00000ff00ull, 0x09c071c000000800ull, 0x014069a700000000ull,
    0x090079800000ff00ull, 0x09c079e000001000ull, 0x014069a780000000ull,
    0x480080000000ff00ull, 0x09c0820000001800ull, 0x014069a800000000ull,
    0x2180a00000000080ull, 0x0b800a8000000000ull, 0x4022698000000000ull,
    0x2060010680001880ull, 0x30c0000000000000ull
  };
  for (size_t i = 0; i < sizeof(vs) / sizeof(vs[0]); i++)
    put_word64(0x20000u + 8u * (uint32_t)i, vs[i]);
  for (size_t i = 0; i < sizeof(fs) / sizeof(fs[0]); i++)
    put_word64(0x20800u + 8u * (uint32_t)i, fs[i]);
  auto put_f32 = [](uint32_t addr, float f) {
    uint32_t v = 0;
    std::memcpy(&v, &f, sizeof(v));
    put_word(addr, v);
  };
  // VS constants: 0.5, -0.5, viewport 16, 65536, 16777215, 1.0, in, out.
  put_f32(0x21400u, 0.5f);
  put_f32(0x21404u, -0.5f);
  put_f32(0x21408u, 16.0f);
  put_f32(0x2140cu, 65536.0f);
  put_f32(0x21410u, 16777215.0f);
  put_f32(0x21414u, 1.0f);
  put_word(0x21418u, 0x21000u);
  put_word(0x2141cu, 0x22000u);
  put_word(0x21480u, 1);  // flat shading
  const float vx[3] = {-0.8f, 0.8f, 0.0f};
  const float vy[3] = {-0.8f, -0.8f, 0.8f};
  for (int i = 0; i < 3; i++) {
    put_f32(0x21000u + 16u * (uint32_t)i + 0u, vx[i]);
    put_f32(0x21000u + 16u * (uint32_t)i + 4u, vy[i]);
    put_word(0x21000u + 16u * (uint32_t)i + 8u, 0xFF00FF00u);
    put_f32(0x21000u + 16u * (uint32_t)i + 12u, 0.0f);
  }
  put_word(0x3000u, 0);
}

static bool a2b_color_ok(uint32_t base) {
  int nonzero = 0;
  for (int i = 0; i < 16 * 16; i++) {
    const uint32_t w = get_word(base + 4u * (uint32_t)i);
    if (w != 0u) {
      if (w != 0xFF00FF00u) return false;
      nonzero++;
    }
  }
  return nonzero > 50 && get_word(base) == 0u &&
         get_word(base + 4u * (8u + 8u * 16u)) == 0xFF00FF00u;
}

// ---------------------------------------------------------------- GPU MCU
// Download an RV32IC firmware image into the MCU's private SRAM through the
// host RAM-load window, then release the core from reset.
static bool load_gpu_fw(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::cerr << "gpu-fw: cannot open " << path << "\n";
    return false;
  }
  f.seekg(0, std::ios::end);
  const std::streamoff len = f.tellg();
  f.seekg(0, std::ios::beg);
  if (len <= 0 || (uint64_t)len > MCU_RAM_BYTES) {
    std::cerr << "gpu-fw: image size " << len << " is outside 1.."
              << MCU_RAM_BYTES << "\n";
    return false;
  }
  std::vector<uint8_t> image((size_t)len);
  f.read((char *)image.data(), len);

  host_write(REG_MCU_CTL, 0x2);          // hold reset and clear MCU state
  host_write(REG_MCU_RAM_ADDR, 0);
  for (size_t i = 0; i < image.size(); i += 4) {
    uint32_t word = 0;
    for (int b = 0; b < 4 && i + b < image.size(); b++)
      word |= (uint32_t)image[i + b] << (8 * b);
    host_write(REG_MCU_RAM_DATA, word);
    host_write(REG_MCU_RAM_WE, 1);
  }
  host_write(REG_MCU_CTL, 1);            // boot
  std::cerr << "gpu-fw: loaded " << image.size() << " bytes from " << path
            << " and booted the MCU\n";
  return true;
}

static bool mcu_wait(uint16_t addr, uint32_t mask, uint32_t value,
                     uint64_t max_cycles, const char *what) {
  if (std::getenv("AURORA_MCU_A2D_ONLY") && max_cycles > 300000u)
    max_cycles = 300000u;
  const uint64_t start = cycle_count;
  while (cycle_count - start < max_cycles) {
    step();
    if ((host_read(addr) & mask) == value)
      return true;
  }
  std::cerr << "mcu-test: TIMEOUT waiting for " << what << " (addr=0x"
            << std::hex << addr << " last=0x" << host_read(addr) << std::dec
            << ")\n";
  std::cerr << "  mcu: status=0x" << std::hex << host_read(REG_MCU_STATUS)
            << " hb=0x" << host_read(REG_MCU_HEARTBEAT)
            << " ctx=0x" << host_read(REG_MCU_CONTEXT)
            << " preempt=0x" << host_read(REG_MCU_PREEMPT) << std::dec << "\n";
  std::cerr << "  cp: status=0x" << std::hex << host_read(0x01b0)
            << " fault=0x" << host_read(0x01b4)
            << " head=0x" << host_read(0x0190)
            << " ack=0x" << host_read(0x019c)
            << " irq=0x" << host_read(0x01a4) << std::dec << "\n";
  return false;
}

// Warm-reboot the MCU (MCU_CTL reset then boot) without rewriting SRAM: the
// firmware image and persistent A2c boot/update metadata survive MCU reset,
// so a pending update is consumed on the next boot. The directed script uses
// the cold `FW` reload path to cover re-download as well.
static bool mcu_reboot_fw() {
  host_write(REG_MCU_CTL, 0x2u);
  host_write(REG_MCU_CTL, 0x1u);
  return mcu_wait(REG_MCU_STATUS, MCU_STATUS_FW_READY, MCU_STATUS_FW_READY,
                  5000000, "firmware ready after reboot");
}

static bool mcu_cmd(uint8_t op, uint32_t arg, uint32_t *out,
                    uint32_t *status, uint64_t max_cycles) {
  const uint64_t start = cycle_count;
  host_write(REG_MCU_MBOX_IN, arg);
  host_write(REG_MCU_MBOX_IN_CTL, 1u | ((uint32_t)op << 8));
  if (!mcu_wait(REG_MCU_MBOX_OUT_CTL, 1, 1, max_cycles, "mailbox reply"))
    return false;
  const uint64_t elapsed = cycle_count - start;
  const uint32_t ctl = host_read(REG_MCU_MBOX_OUT_CTL);
  if (out) *out = host_read(REG_MCU_MBOX_OUT);
  if (status) *status = (ctl >> 8) & 0xffu;
  if (opt.verbose)
    std::cerr << "  mcu cmd 0x" << std::hex << (unsigned)op << " reply=0x"
              << (out ? *out : 0) << " status=0x" << ((ctl >> 8) & 0xffu)
              << " (" << std::dec << elapsed << " cycles)\n";
  if ((ctl & 1u) == 0) {
    std::cerr << "mcu_cmd: no valid reply ctl=0x" << std::hex << ctl
              << " in=0x" << host_read(REG_MCU_MBOX_IN_CTL)
              << " st=0x" << host_read(REG_MCU_STATUS) << std::dec << "\n";
    return false;
  }
  host_write(REG_MCU_MBOX_OUT_CTL, 1);   // release the reply slot
  return true;
}

// Boot the firmware and exercise the real control-plane path: heartbeat,
// mailbox round-trip, DMA aperture, context descriptor, CP ring doorbell,
// fence completion, head writeback, and a context switch (preemption hook).
static bool run_mcu_a2d_test();
static bool run_mcu_test() {
  auto report = [](const char *name, bool ok, uint32_t value = 0,
                   uint32_t status = 0) {
    std::cerr << (ok ? "PASS " : "FAIL ") << name;
    if (opt.verbose || !ok)
      std::cerr << " (value=0x" << std::hex << value << " status=0x" << status
                << std::dec << ")";
    std::cerr << "\n";
    return ok;
  };
  bool all = true;
  uint32_t v = 0, st = 0;

  if (!mcu_wait(REG_MCU_STATUS, MCU_STATUS_FW_READY, MCU_STATUS_FW_READY,
                5000000, "firmware ready")) {
    std::cerr << "GPU MCU TEST FAIL\n";
    return false;
  }
  if (std::getenv("AURORA_MCU_A2D_ONLY"))
    return run_mcu_a2d_test();
  const uint32_t status = host_read(REG_MCU_STATUS);
  all &= report("mcu-ready", (status & MCU_STATUS_FW_READY) != 0 &&
                                  (status & MCU_STATUS_TRAP) == 0);

  const uint32_t hb0 = host_read(REG_MCU_HEARTBEAT);
  all &= report("mcu-heartbeat", hb0 != 0);

  // Mailbox echo.
  all &= mcu_cmd(MCU_CMD_PING, 0x12345678u, &v, &st) &&
         report("mcu-mailbox-echo", v == 0x12345678u && st == 0, v, st);
  const uint32_t hb_before = host_read(REG_MCU_HEARTBEAT);
  all &= mcu_cmd(MCU_CMD_HEARTBEAT, 0, &v, &st) &&
         report("mcu-mailbox-heartbeat", st == 0 && v != 0 && v >= hb_before,
                v, st);
  uint32_t hb1 = hb0;
  for (int i = 0; i < 200000 && hb1 == hb0; ++i) { step(); hb1 = host_read(REG_MCU_HEARTBEAT); }
  all &= report("mcu-heartbeat-advance", hb1 != hb0, hb1, 0);

  // External memory aperture: read a word preloaded in GPU/system memory.
  put_word(0x2000, 0xCAFEBABEu);
  all &= mcu_cmd(MCU_CMD_MEM_READ, 0x2000u, &v, &st) &&
         report("mcu-mem-aperture", st == 0 && v == 0xCAFEBABEu, v, st);

  // G4.5 device IOMMU: the firmware programmed a PASID table, an identity +
  // remapped aperture page table, enabled translation and ran its own directed
  // self-test at boot. `mcu-mem-aperture` above therefore already went through
  // the IOMMU (identity leaf). These stages read the self-test bitmap and the
  // live status, then exercise the translated path from the host: a remapped
  // IOVA, a read-only IOVA, and a contained invalid-PTE fault.
  all &= mcu_cmd(MCU_CMD_IOMMU_REG, MCU_IOMMU_TEST_RESULT, &v, &st) &&
         report("mcu-iommu-selftest", st == 0 && v == 0xffu, v, st);
  all &= mcu_cmd(MCU_CMD_IOMMU_REG, MCU_IOMMU_STATUS, &v, &st) &&
         report("mcu-iommu-status", st == 0 && (v & 0x3u) == 0x3u, v, st);
  host_write(REG_MCU_MEM_BASE_LO, 0x40000000u);
  all &= mcu_cmd(MCU_CMD_MEM_READ, 0x0u, &v, &st) &&
         report("mcu-iommu-remap", st == 0 && v == MCU_IOMMU_MAGIC0, v, st);
  all &= mcu_cmd(MCU_CMD_MEM_READ, 0x1000u, &v, &st) &&
         report("mcu-iommu-remap-ro",
                st == 0 && v == MCU_IOMMU_MAGIC1, v, st);
  all &= mcu_cmd(MCU_CMD_MEM_READ, 0x2000u, &v, &st) &&
         report("mcu-iommu-fault-read",
                st == 0 && v == 0xffffffffu, v, st);
  all &= mcu_cmd(MCU_CMD_IOMMU_REG, MCU_IOMMU_STATUS, &v, &st) &&
         report("mcu-iommu-fault-status",
                st == 0 && (v & 0x4u) != 0 && ((v >> 8) & 0xffu) == 2u &&
                    ((v >> 16) & 0x7u) == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_IOMMU_REG, MCU_IOMMU_FAULT_ADDR_LO, &v, &st) &&
         report("mcu-iommu-fault-addr",
                st == 0 && v == 0x40002000u, v, st);
  all &= mcu_cmd(MCU_CMD_IOMMU_CLEAR, 0u, &v, &st) &&
         report("mcu-iommu-clear", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_IOMMU_REG, MCU_IOMMU_STATUS, &v, &st) &&
         report("mcu-iommu-cleared", st == 0 && (v & 0x4u) == 0u, v, st);
  host_write(REG_MCU_MEM_BASE_LO, 0u);

  // Give the MCU CP ownership and stage a tiny ring: TIMESTAMP then FENCE.
  host_write(REG_MCU_CTL, 1u | 0x8u);
  const uint32_t owner_status = host_read(REG_MCU_STATUS);
  all &= report("mcu-cp-owner", (owner_status & 0x80u) != 0, owner_status, 0);
  put_word(0x2400, 0);                    // TIMESTAMP destination
  put_word(0x3000, 7);                    // TIMESTAMP opcode
  put_word(0x3004, 0);                    // flags/size
  put_word64(0x3008, 0x2400);             // payload: device address
  put_word(0x3010, 5);                    // FENCE opcode
  put_word(0x3014, 0);
  put_word64(0x3018, 1);                  // fence sequence 1

  // Context descriptor in GPU memory: ring 0x3000, 256 B, tail 0, fence 1.
  put_word(0x3800, 0x3000u);              // ring base lo
  put_word(0x3804, 0x100u);               // ring size
  put_word(0x3808, 0x0u);                 // initial tail
  put_word(0x380c, 0x1u);                 // fence seq lo
  put_word(0x3810, 0x0u);                 // context id
  put_word(0x3814, 0x0u);                 // ring base hi
  put_word(0x3818, 0x0u);                 // fence seq hi

  all &= mcu_cmd(MCU_CMD_CTX_CONFIG, 0x3800u, &v, &st) &&
         report("mcu-ctx-config", st == 0 && v == 0, v, st);
  all &= mcu_cmd(MCU_CMD_DOORBELL, 0x20u, &v, &st) &&
         report("mcu-cp-doorbell", st == 0 && v == 0x20u, v, st);
  all &= mcu_cmd(MCU_CMD_FENCE_WAIT, 1u, &v, &st) &&
         report("mcu-cp-fence", st == 0 && v == 1u, v, st);

  all &= mcu_cmd(MCU_CMD_CP_HEAD, 0, &v, &st) &&
         report("mcu-cp-head", st == 0 && v == 0x20u, v, st);
  all &= mcu_cmd(MCU_CMD_CP_STATUS, 0, &v, &st) &&
         report("mcu-cp-status", st == 0 && (v & 0x1u) == 0 &&
                                      (v & 0x2u) == 0 && (v & 0x4u) != 0, v, st);
  all &= report("mcu-cp-timestamp", get_word(0x2400) != 0, get_word(0x2400), 0);
  // The host-side CP view must agree with the firmware's shadow view.
  all &= report("mcu-cp-rtl-head", host_read(0x0190) == 0x20u,
                host_read(0x0190), 0);
  all &= report("mcu-cp-rtl-fence", host_read(0x019c) == 1u,
                host_read(0x019c), 0);

  // Mailbox preemption: switch to context 1 (empty, so the CP is left disabled)
  // and verify the firmware's context state and a clean CP (no fault).
  all &= mcu_cmd(MCU_CMD_PREEMPT, 1u, &v, &st) &&
         report("mcu-preempt", st == 0 && v == 1u, v, st);
  uint32_t context = host_read(REG_MCU_CONTEXT);
  all &= report("mcu-context-state", (context & 0xffffu) == 1u &&
                                      (context >> 16) >= 1u, context, 0);
  all &= mcu_cmd(MCU_CMD_CP_STATUS, 0, &v, &st) &&
         report("mcu-cp-post-preempt", st == 0 && (v & 0x3u) == 0, v, st);

  // Hardware preemption hook (MCU_PREEMPT register, not the mailbox): the
  // firmware polls it in its scheduler loop, switches at the command boundary
  // and acknowledges through PREEMPT_ACK.
  host_write(REG_MCU_PREEMPT, 1u);
  if (!mcu_wait(REG_MCU_PREEMPT, 0x2u, 0x2u, 2000000, "preemption ack")) {
    all &= report("mcu-preempt-hook", false);
  } else {
    context = host_read(REG_MCU_CONTEXT);
    all &= report("mcu-preempt-hook", (context & 0xffffu) == 2u &&
                                       (context >> 16) >= 2u, context, 0);
  }
  host_write(REG_MCU_PREEMPT, 2u);        // release the acknowledgement

  // Switch back to context 0 through the mailbox; its CP shadow (ring, tail,
  // fence) must be restored and the ring must execute another command pair.
  all &= mcu_cmd(MCU_CMD_CTX_SWITCH, 0u, &v, &st) &&
         report("mcu-context-restore", st == 0 && v == 0u, v, st);
  context = host_read(REG_MCU_CONTEXT);
  all &= report("mcu-context-restored", (context & 0xffffu) == 0u &&
                                        (context >> 16) >= 3u, context, 0);
  all &= mcu_cmd(MCU_CMD_CP_STATUS, 0, &v, &st) &&
         report("mcu-cp-restored", st == 0 && (v & 0x3u) == 0 &&
                                    (v & 0x4u) != 0, v, st);

  // Second command pair at ring offset 0x20: the restored context really runs.
  put_word(0x2408, 0);
  put_word(0x3020, 7);                    // TIMESTAMP
  put_word(0x3024, 0);
  put_word64(0x3028, 0x2408);
  put_word(0x3030, 5);                    // FENCE seq 2
  put_word(0x3034, 0);
  put_word64(0x3038, 2);
  all &= mcu_cmd(MCU_CMD_DOORBELL, 0x40u, &v, &st) &&
         report("mcu-ring2-doorbell", st == 0 && v == 0x40u, v, st);
  all &= mcu_cmd(MCU_CMD_FENCE_WAIT, 2u, &v, &st) &&
         report("mcu-ring2-fence", st == 0 && v == 2u, v, st);
  all &= mcu_cmd(MCU_CMD_CP_HEAD, 0, &v, &st) &&
         report("mcu-ring2-head", st == 0 && v == 0x40u, v, st);
  all &= report("mcu-ring2-timestamp", get_word(0x2408) != 0,
                get_word(0x2408), 0);

  // G7: two hardware ring contexts run concurrently. Context 0 is given a
  // second command pair and its doorbell is rung; context 1 is then
  // configured and rung. The CP interleaves both rings at command boundaries
  // and the firmware/host observe independent heads and fences.
  put_word(0x2410, 0);
  put_word(0x3040, 7);                    // TIMESTAMP
  put_word(0x3044, 0);
  put_word64(0x3048, 0x2410);
  put_word(0x3050, 5);                    // FENCE seq 4
  put_word(0x3054, 0);
  put_word64(0x3058, 4);
  all &= mcu_cmd(MCU_CMD_DOORBELL, 0x60u, &v, &st) &&
         report("mcu-ctx0-ring-doorbell", st == 0 && v == 0x60u, v, st);

  put_word(0x2420, 0);
  put_word(0x3400, 7);                    // TIMESTAMP
  put_word(0x3404, 0);
  put_word64(0x3408, 0x2420);
  put_word(0x3410, 5);                    // FENCE seq 1
  put_word(0x3414, 0);
  put_word64(0x3418, 1);
  put_word(0x3820, 0x3400u);              // ctx1 ring base lo
  put_word(0x3824, 0x100u);               // ring size
  put_word(0x3828, 0x0u);                 // initial tail
  put_word(0x382c, 0x1u);                 // fence seq lo
  put_word(0x3830, 0x1u);                 // context id 1
  put_word(0x3834, 0x0u);                 // ring base hi
  put_word(0x3838, 0x0u);                 // fence seq hi
  all &= mcu_cmd(MCU_CMD_CTX_CONFIG, 0x3820u, &v, &st) &&
         report("mcu-ctx1-config", st == 0 && v == 0, v, st);
  all &= mcu_cmd(MCU_CMD_DOORBELL, 0x20u, &v, &st) &&
         report("mcu-ctx1-doorbell", st == 0 && v == 0x20u, v, st);
  all &= mcu_cmd(MCU_CMD_FENCE_WAIT, 1u, &v, &st) &&
         report("mcu-ctx1-fence", st == 0 && v == 1u, v, st);
  all &= mcu_cmd(MCU_CMD_CP_HEAD, 0, &v, &st) &&
         report("mcu-ctx1-head", st == 0 && v == 0x20u, v, st);
  all &= report("mcu-ctx1-timestamp", get_word(0x2420) != 0,
                get_word(0x2420), 0);
  all &= report("mcu-ctx0-timestamp", get_word(0x2410) != 0,
                get_word(0x2410), 0);

  // The host-side per-context CP bank reads the live hardware state while the
  // MCU owns the configuration: context 0 stopped at its own tail/fence and
  // context 1 at its own.
  host_write(0x1350u, 0u);                // CP_CTX_SEL = 0
  all &= report("mcu-ctx-state-0",
                host_read(0x1368u) == 0x60u && host_read(0x1374u) == 4u,
                host_read(0x1368u), host_read(0x1374u));
  host_write(0x1350u, 1u);                // CP_CTX_SEL = 1
  all &= report("mcu-ctx-state-1",
                host_read(0x1368u) == 0x20u && host_read(0x1374u) == 1u,
                host_read(0x1368u), host_read(0x1374u));
  all &= report("mcu-ctx-count", host_read(0x13a8u) == 4u,
                host_read(0x13a8u), 0);

  all &= mcu_cmd(MCU_CMD_CTX_SWITCH, 0u, &v, &st) &&
         report("mcu-ctx0-switch", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_CP_HEAD, 0, &v, &st) &&
         report("mcu-ctx0-head", st == 0 && v == 0x60u, v, st);
  all &= mcu_cmd(MCU_CMD_FENCE_WAIT, 4u, &v, &st) &&
         report("mcu-ctx0-fence", st == 0 && v == 4u, v, st);

  // Firmware-driven DISPATCH: the host only supplies a 5-word launch spec;
  // the firmware builds the ring header and descriptor through the aperture,
  // programs the CP, rings the doorbell and waits for the command's fence.
  // The kernel writes C[i] = A[i] + B[i] = 100 + 2*i.
  stage_dispatch_kernel();
  put_word(0x3200, 0);                    // code address
  put_word(0x3204, 0x1800);               // constant-bank base (unused)
  put_word(0x3208, 1);                    // workgroups
  put_word(0x320c, 32);                   // threads per workgroup
  put_word(0x3210, 5);                    // fence sequence
  all &= mcu_cmd(MCU_CMD_LAUNCH, 0x3200u, &v, &st) &&
         report("mcu-dispatch-launch", st == 0 && v == 5u, v, st);
  bool dispatch_out = true;
  for (int i = 0; i < 32; i++) {
    if (get_word(0x1200 + 4 * i) != 100u + 2u * (uint32_t)i)
      dispatch_out = false;
  }
  all &= report("mcu-dispatch-output", dispatch_out, get_word(0x1200), 0);
  all &= mcu_cmd(MCU_CMD_CP_HEAD, 0, &v, &st) &&
         report("mcu-dispatch-head", st == 0 && v == 0x70u, v, st);
  all &= mcu_cmd(MCU_CMD_CP_STATUS, 0, &v, &st) &&
         report("mcu-dispatch-status", st == 0 && (v & 0x3u) == 0 &&
                                        (v & 0x4u) != 0, v, st);
  all &= report("mcu-dispatch-fence", host_read(0x019c) == 5u,
                host_read(0x019c), 0);

  // Interrupt-driven mailbox: the host enables the command IRQ, the firmware
  // masks in the PicoRV32 IRQ, stops polling and handles the next commands
  // from the IRQ handler. IRQ_STATS proves the handler ran.
  host_write(REG_MCU_IRQ_MASK, 1u);
  all &= mcu_cmd(MCU_CMD_IRQ_MODE, 1u, &v, &st) &&
         report("mcu-irq-armed", st == 0 && v == 1u, v, st);
  all &= mcu_cmd(MCU_CMD_PING, 0x1a2b3c4du, &v, &st) &&
         report("mcu-irq-ping", st == 0 && v == 0x1a2b3c4du, v, st);
  all &= mcu_cmd(MCU_CMD_IRQ_STATS, 0, &v, &st) &&
         report("mcu-irq-count", st == 0 && v >= 1u, v, st);
  all &= mcu_cmd(MCU_CMD_IRQ_MODE, 0u, &v, &st) &&
         report("mcu-irq-disarm", st == 0 && v == 0u, v, st);
  host_write(REG_MCU_IRQ_MASK, 0u);

  // ---------------------------------------------------------- G7.4 nested IRQ
  // Re-arm command + CP-fence IRQs. HOLD is a bounded command that services
  // nested sources at safe points. While it runs the host deliberately posts a
  // second command (violating single-outstanding) so the new command arrives
  // during an active handler. The firmware cannot dispatch it nested without
  // corrupting the in-flight reply, so it counts it and leaves it latched; the
  // core tail-chains a second entry after retirq. Both replies must survive.
  host_write(REG_MCU_IRQ_MASK, 1u | 8u);
  all &= mcu_cmd(MCU_CMD_IRQ_MODE, 1u, &v, &st) &&
         report("mcu-irq-rearm", st == 0 && v == 1u, v, st);

  const uint32_t hold_arg = 0x5a5a00c8u;
  host_write(REG_MCU_MBOX_IN, hold_arg);
  host_write(REG_MCU_MBOX_IN_CTL, 1u | (MCU_CMD_IRQ_HOLD << 8));
  const bool hold_consumed =
      mcu_wait(REG_MCU_MBOX_IN_CTL, 1u, 0u, 500000, "irq-hold consumed");
  host_write(REG_MCU_MBOX_IN, 0xfeedfaceu);
  host_write(REG_MCU_MBOX_IN_CTL, 1u | (MCU_CMD_PING << 8));
  const bool hold_reply =
      mcu_wait(REG_MCU_MBOX_OUT_CTL, 1u, 1u, 40000, "irq-hold reply");
  const uint32_t hold_out = host_read(REG_MCU_MBOX_OUT);
  all &= report("mcu-irq-nested-hold",
                hold_consumed && hold_reply && hold_out == hold_arg,
                hold_out, hold_reply ? 0u : 1u);
  // The reply slot is intentionally not released yet: the nested PING must
  // overwrite it with its own data after the hold command returns.
  uint32_t ping_out = 0;
  bool ping_seen = false;
  for (int i = 0; i < 100000 && !ping_seen; i++) {
    step();
    ping_out = host_read(REG_MCU_MBOX_OUT);
    ping_seen = ping_out == 0xfeedfaceu;
  }
  // Let the second reply fully commit (data store then MBOX_OUT_SET) before
  // releasing, and clear any late re-validation from that two-store sequence.
  for (int i = 0; i < 100; i++) step();
  const uint32_t ping_ctl = host_read(REG_MCU_MBOX_OUT_CTL);
  host_write(REG_MCU_MBOX_OUT_CTL, 1u);
  for (int i = 0; i < 20; i++) step();
  host_write(REG_MCU_MBOX_OUT_CTL, 1u);
  all &= report("mcu-irq-nested-ping",
                ping_seen && (ping_ctl & 1u) != 0 &&
                    ((ping_ctl >> 8) & 0xffu) == 0u,
                ping_out, (ping_ctl >> 8) & 0xffu);
  all &= report("mcu-irq-pending-nest",
                (host_read(REG_MCU_EXT_IRQ_PENDING_NEST) & 0xffffu) >= 1u,
                host_read(REG_MCU_EXT_IRQ_PENDING_NEST));

  // A fence IRQ arrives while the LAUNCH command is waiting for its fence.
  // The wait loop dispatches it at depth 2; the same kernel output is checked
  // again, so nested delivery cannot have dropped the completion.
  all &= mcu_cmd(MCU_CMD_LAUNCH, 0x3200u, &v, &st) &&
         report("mcu-irq-nested-launch", st == 0 && v == 5u, v, st);
  bool nested_out = true;
  for (int i = 0; i < 32; i++) {
    if (get_word(0x1200 + 4 * i) != 100u + 2u * (uint32_t)i)
      nested_out = false;
  }
  all &= report("mcu-irq-nested-output", nested_out, get_word(0x1200), 0);
  const uint32_t nest_max = host_read(REG_MCU_EXT_IRQ_NEST_MAX);
  const uint32_t nested_total = host_read(REG_MCU_EXT_IRQ_NESTED_TOTAL);
  all &= report("mcu-irq-nest-max", nest_max >= 2u, nest_max, 0);
  all &= report("mcu-irq-nested-total", nested_total >= 1u, nested_total, 0);
  const uint32_t irq_order = host_read(REG_MCU_EXT_IRQ_ORDER);
  all &= report("mcu-irq-order",
                (irq_order & 3u) != 0u && ((irq_order >> 2) & 3u) != 0u,
                irq_order, 0);
  all &= report("mcu-irq-lost", host_read(REG_MCU_EXT_IRQ_LOST) == 0u,
                host_read(REG_MCU_EXT_IRQ_LOST), 0);
  all &= report("mcu-irq-no-trap",
                (host_read(REG_MCU_STATUS) & MCU_STATUS_TRAP) == 0u,
                host_read(REG_MCU_STATUS), 0);
  all &= mcu_cmd(MCU_CMD_IRQ_MODE, 0u, &v, &st) &&
         report("mcu-irq-redisarm", st == 0 && v == 0u, v, st);
  host_write(REG_MCU_IRQ_MASK, 0u);

  // ------------------------------------------------------- G7.4 idle and wake
  // Program a short quiet threshold. The firmware declares idle only after
  // the mailbox, preemption, CP IRQ and CP-busy inputs are all quiet; a
  // mailbox/doorbell command is the wake path and the RTL measures latency.
  host_write(REG_MCU_EXT_IDLE_CTL, 1u | (1u << 8));
  all &= mcu_wait(REG_MCU_EXT_IDLE_STATUS, 1u, 1u, 100000, "idle entry");
  all &= report("mcu-idle-enter",
                (host_read(REG_MCU_EXT_IDLE_STATUS) & 1u) != 0u,
                host_read(REG_MCU_EXT_IDLE_STATUS), 0);
  const uint32_t idle0 = host_read(REG_MCU_EXT_IDLE_COUNT);
  const uint32_t ic0 = host_read(REG_MCU_EXT_IDLE_CYCLES);
  for (int i = 0; i < 2000; i++) step();
  const uint32_t ic1 = host_read(REG_MCU_EXT_IDLE_CYCLES);
  all &= report("mcu-idle-count", idle0 >= 1u, idle0, 0);
  all &= report("mcu-idle-cycles", ic1 > ic0, ic1, ic0);
  all &= report("mcu-idle-cp-mask",
                host_read(REG_MCU_EXT_CP_BUSY_MASK) == 0u,
                host_read(REG_MCU_EXT_CP_BUSY_MASK), 0);

  const uint32_t wake0 = host_read(REG_MCU_EXT_WAKE_COUNT);
  all &= mcu_cmd(MCU_CMD_PING, 0x0badf00du, &v, &st) &&
         report("mcu-idle-wake-ping", st == 0 && v == 0x0badf00du, v, st);
  const uint32_t wake1 = host_read(REG_MCU_EXT_WAKE_COUNT);
  const uint32_t lat_last = host_read(REG_MCU_EXT_WAKE_LAT_LAST);
  const uint32_t lat_max = host_read(REG_MCU_EXT_WAKE_LAT_MAX);
  all &= report("mcu-idle-wake-count", wake1 > wake0, wake1, wake0);
  all &= report("mcu-idle-latency",
                lat_max > 0u && lat_last <= lat_max && lat_max < 200000u,
                lat_last, lat_max);

  // A doorbell is the other wake path named by the G7.4 exit criteria.
  all &= mcu_wait(REG_MCU_EXT_IDLE_STATUS, 1u, 1u, 100000, "idle re-entry");
  const uint32_t head_before = host_read(0x0190);
  const uint32_t wake2 = host_read(REG_MCU_EXT_WAKE_COUNT);
  all &= mcu_cmd(MCU_CMD_DOORBELL, head_before, &v, &st) &&
         report("mcu-idle-wake-doorbell",
                st == 0 && v == (head_before & 0xfffffff0u), v, st);
  all &= report("mcu-idle-wake-doorbell-count",
                host_read(REG_MCU_EXT_WAKE_COUNT) > wake2,
                host_read(REG_MCU_EXT_WAKE_COUNT), wake2);

  // Disabling the policy returns the MCU to the always-on poll loop.
  host_write(REG_MCU_EXT_IDLE_CTL, 0u);
  for (int i = 0; i < 20000; i++) {
    step();
    if ((host_read(REG_MCU_EXT_IDLE_STATUS) & 1u) == 0u) break;
  }
  all &= report("mcu-idle-disabled",
                (host_read(REG_MCU_EXT_IDLE_STATUS) & 1u) == 0u,
                host_read(REG_MCU_EXT_IDLE_STATUS), 0);
  all &= report("mcu-idle-final-counters",
                host_read(REG_MCU_EXT_IDLE_COUNT) >= 2u &&
                    host_read(REG_MCU_EXT_WAKE_COUNT) >= 2u &&
                    host_read(REG_MCU_EXT_IDLE_CYCLES) > 0u,
                host_read(REG_MCU_EXT_IDLE_COUNT),
                host_read(REG_MCU_EXT_WAKE_COUNT));

  // ------------------------------------------------ G7.4 boot/update handshake
  all &= mcu_cmd(MCU_CMD_BOOT_INFO, 0u, &v, &st) &&
         report("mcu-boot-info",
                st == 0 && (v & 0xffu) == 0x74u &&
                    ((v >> 8) & 0xffu) == 0u, v, st);
  put_word(0x3600, 0u);                     // wrong magic
  put_word(0x3604, 1u);
  put_word(0x3608, 0x1000u);
  put_word(0x360c, 0u);
  put_word(0x3610, 0u);
  all &= mcu_cmd(MCU_CMD_UPDATE_CHECK, 0x3600u, &v, &st) &&
         report("mcu-update-bad",
                st == 1u && ((v >> 8) & 0xffu) == 1u, v, st);
  // Valid staged update: 16-word header + SHA-256 digest over the 4-byte
  // payload at header+64. Version 0x75 is above the initial rollback floor.
  stage_begin();
  for (int i = 0; i < (int)(MCU_UPD_TEST_LEN / 4u); i++)
    put_word(0x3640u + 4u * (uint32_t)i, 0u);
  stage_update_header(0x3600u, 0x75u, MCU_UPD_TEST_LEN);
  stage_end();
  all &= mcu_cmd(MCU_CMD_UPDATE_CHECK, 0x3600u, &v, &st) &&
         report("mcu-update-good",
                st == 0 && ((v >> 16) & 0xffffu) == MCU_UPD_TEST_LEN &&
                    ((v >> 8) & 0xffu) == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_BOOT_INFO, 0u, &v, &st) &&
         report("mcu-update-status",
                st == 0 && ((v >> 16) & 0xffffu) == MCU_UPD_TEST_LEN &&
                    ((v >> 8) & 0xffu) == 0u && (v & 0xffu) == 0x74u, v, st);

  // ---------------------------------------------- A2 firmware queue scheduler
  // The firmware owns an 8-slot hardware queue descriptor table in MCU SRAM.
  // Descriptors are loaded from GPU memory, armed with a doorbell, and
  // dispatched to CP contexts under firmware policy. Legacy direct-ring
  // commands above ran with the scheduler disabled; these stages enable it
  // explicitly and prove priority, completion, packet mode, preemption with
  // resume, fault isolation/reset, legacy coexistence and evidence counters.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) &&
         report("mcu-sched-init", st == 0 && v == 0u, v, st);

  // --- priority + doorbell-to-completion: two vecadd queues, low then high.
  // Stage both while the scheduler is disabled, then enable: the firmware
  // must dispatch the priority-3 queue first even though its doorbell came
  // second. Both rings are legacy framing and execute real DISPATCH kernels.
  stage_begin();
  stage_dispatch_kernel();
  put_dispatch_desc(0x5100u, 0u, 0u, 1u, 32u);
  put_dispatch_fence_ring(0x5000u, 0x5100u, 0x51u);
  put_dispatch_desc(0x5300u, 0u, 0u, 1u, 32u);
  put_dispatch_fence_ring(0x5200u, 0x5300u, 0x52u);
  put_queue_desc(0x5400u, 0u, 0x5000u, 0x100u, 0x20u, 0x51u,
                 1u, 0u, 0x10u);
  put_queue_desc(0x5440u, 1u, 0x5200u, 0x100u, 0x20u, 0x52u,
                 3u, 0u, 0x11u);
  // Invalid descriptor (bad ring size) must be rejected without side effects.
  put_queue_desc(0x5480u, 2u, 0x5900u, 0x30u, 0x20u, 0x71u,
                 2u, 0u, 0x12u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x5480u, &v, &st) &&
         report("mcu-sched-bad-desc",
                st == 1u && v == 3u &&
                    ((host_read(REG_MCU_SCHED_QSTATE) >> 8) & 0xfu) == 0u,
                v, st);
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x5400u, &v, &st) &&
         report("mcu-sched-q0-config", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_SCHED_DOORBELL, 0u, &v, &st) &&
         report("mcu-sched-q0-doorbell", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x5440u, &v, &st) &&
         report("mcu-sched-q1-config", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_SCHED_DOORBELL, 1u, &v, &st) &&
         report("mcu-sched-q1-doorbell", st == 0 && v == 1u, v, st);
  uint32_t q0st = 0, q1st = 0;
  all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_STATUS, &q0st, &st) &&
         sched_query_cmd(1u, MCU_QUEUE_QUERY_STATUS, &q1st, &st) &&
         report("mcu-sched-ready",
                (q0st & 0xfu) == MCU_QUEUE_READY &&
                    (q1st & 0xfu) == MCU_QUEUE_READY &&
                    host_read(REG_MCU_SCHED_SUBMITS) == 2u &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0xffu) == 0x22u,
                host_read(REG_MCU_SCHED_QSTATE), host_read(REG_MCU_SCHED_SUBMITS));
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) &&
         report("mcu-sched-priority-enable", st == 0 && v == 1u, v, st);
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xffu, 0x55u, 1000000u,
                  "scheduler priority queues done");
  all &= report("mcu-sched-priority-done",
                (host_read(REG_MCU_SCHED_QSTATE) & 0xffu) == 0x55u &&
                    host_read(REG_MCU_SCHED_DISPATCHES) == 2u &&
                    host_read(REG_MCU_SCHED_COMPLETIONS) == 2u &&
                    host_read(REG_MCU_SCHED_SUBMITS) == 2u,
                host_read(REG_MCU_SCHED_QSTATE),
                host_read(REG_MCU_SCHED_COMPLETIONS));
  all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_STATUS, &q0st, &st) &&
         sched_query_cmd(1u, MCU_QUEUE_QUERY_STATUS, &q1st, &st) &&
         report("mcu-sched-priority-order",
                (q0st & 0xfu) == MCU_QUEUE_DONE &&
                    (q1st & 0xfu) == MCU_QUEUE_DONE &&
                    ((q0st >> 20) & 0xffu) == 1u &&
                    ((q1st >> 20) & 0xffu) == 1u &&
                    ((q0st >> 8) & 3u) == 1u &&
                    ((q1st >> 8) & 3u) == 3u &&
                    (host_read(REG_MCU_SCHED_ORDER) & 0xffu) == 0x10u,
                q0st, q1st);
  uint32_t f0 = 0, f1 = 0, irq0 = 0, irq1 = 0;
  all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_FENCE_LO, &f0, &st) &&
         sched_query_cmd(1u, MCU_QUEUE_QUERY_FENCE_LO, &f1, &st) &&
         sched_query_cmd(0u, MCU_QUEUE_QUERY_IRQ, &irq0, &st) &&
         sched_query_cmd(1u, MCU_QUEUE_QUERY_IRQ, &irq1, &st) &&
         report("mcu-sched-fence-irq",
                f0 == 0x51u && f1 == 0x52u &&
                    (irq0 & 0x4u) != 0u && (irq1 & 0x4u) != 0u &&
                    host_read(REG_MCU_SCHED_CP_IRQS) >= 2u,
                irq0, irq1);
  bool sched_out0 = true;
  for (int i = 0; i < 32; i++) {
    if (get_word(0x1200u + 4u * (uint32_t)i) !=
        100u + 2u * (uint32_t)i)
      sched_out0 = false;
  }
  all &= report("mcu-sched-priority-output", sched_out0,
                get_word(0x1200u), get_word(0x123cu));

  // --- packet-mode queue descriptor: firmware programs the CP ring mode.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) &&
         report("mcu-sched-pkt-disable", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_SCHED_RESET, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_RESET, 1u, &v, &st) && st == 0;
  // NOP(8B) + FENCE(16B, seq 0x71) + TIMESTAMP(16B, dst 0x1400) = 0x28 bytes.
  stage_begin();
  put_word(0x5900u, 0xC0010000u);        // type=3, count=1, NOP
  put_word(0x5904u, 0u);                 // flags
  put_word(0x5908u, 0xC0030005u);        // type=3, count=3, FENCE
  put_word(0x590cu, 0x71u);
  put_word(0x5910u, 0u);
  put_word(0x5914u, 0u);
  put_word(0x5918u, 0xC0030007u);        // type=3, count=3, TIMESTAMP
  put_word(0x591cu, 0x1400u);
  put_word(0x5920u, 0u);
  put_word(0x5924u, 0u);
  put_word(0x1400u, 0u);
  const uint32_t pkt_before = host_read(REG_CP_PKT_PACKETS);
  const uint32_t pay_before = host_read(REG_CP_PKT_PAYLOAD_DWORDS);
  put_queue_desc(0x5480u, 2u, 0x5900u, 0x100u, 0x28u, 0x71u,
                 2u, MCU_QUEUE_FLAG_PACKET, 0x22u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x5480u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 2u, &v, &st) && st == 0 &&
         sched_query_cmd(2u, MCU_QUEUE_QUERY_STATUS, &v, &st) &&
         report("mcu-sched-packet-mode",
                st == 0 && (v & 0xfu) == MCU_QUEUE_READY &&
                    ((v >> 10) & 1u) == 1u &&
                    host_read(REG_MCU_SCHED_SUBMITS) == 1u,
                v, host_read(REG_MCU_SCHED_SUBMITS));
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xf00u, 0x500u, 1000000u,
                  "scheduler packet queue done");
  uint32_t pfence = 0;
  all &= sched_query_cmd(2u, MCU_QUEUE_QUERY_FENCE_LO, &pfence, &st) &&
         report("mcu-sched-packet-done",
                st == 0 && pfence == 0x71u &&
                    get_word(0x1400u) != 0u &&
                    host_read(REG_MCU_SCHED_COMPLETIONS) == 1u &&
                    host_read(REG_MCU_SCHED_DISPATCHES) == 1u &&
                    host_read(REG_CP_PKT_PACKETS) >= pkt_before + 3u &&
                    host_read(REG_CP_PKT_PAYLOAD_DWORDS) >= pay_before + 7u,
                get_word(0x1400u), pfence);

  // --- preemption at a workgroup boundary through the firmware scheduler.
  // Queue 0 (priority 3) runs a 128-WG grid A; queue 1 (priority 1) is a
  // 16-WG grid B waiting ready. Host requests preemption after >=2 workgroups
  // launched; firmware honors it through the CP G7.7 preempt bit, pauses A,
  // runs B to completion, then resumes A on explicit request. The larger grid
  // leaves enough headroom for the host status query plus mailbox preempt
  // round-trip while the compute grid is still mid-flight.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) &&
         report("mcu-sched-preempt-disable", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_SCHED_RESET, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_RESET, 1u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_RESET, 2u, &v, &st) && st == 0;
  stage_begin();
  stage_preempt_grid_kernel();
  put_word(0x13ffcu, 0);                 // last grid-A word: must stay 0 until resume
  put_dispatch_desc(0x5100u, 0x8000u, 0u, 128u, 32u);
  put_dispatch_fence_ring(0x5000u, 0x5100u, 0xA1u);
  put_dispatch_desc(0x5300u, 0x8000u, 0x200u, 16u, 32u);
  put_dispatch_fence_ring(0x5200u, 0x5300u, 0xB1u);
  put_queue_desc(0x5400u, 0u, 0x5000u, 0x100u, 0x20u, 0xA1u,
                 3u, 0u, 0x30u);
  put_queue_desc(0x5440u, 1u, 0x5200u, 0x100u, 0x20u, 0xB1u,
                 1u, 0u, 0x31u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x5400u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x5440u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 1u, &v, &st) && st == 0;
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  q0st = 0;
  for (int i = 0; i < 20 && (q0st & 0xfu) != MCU_QUEUE_RUNNING; i++)
    all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_STATUS, &q0st, &st);
  const uint32_t q0_ctx = (q0st >> 4) & 0xfu;
  const bool pre_running_ok =
      (q0st & 0xfu) == MCU_QUEUE_RUNNING && q0_ctx < 4u;
  all &= report("mcu-sched-preempt-running", pre_running_ok, q0st, q0_ctx);
  uint32_t wgprog = 0;
  if (pre_running_ok) {
    host_write(REG_CP_CTX_SEL, q0_ctx);
    for (int i = 0; i < 2000000; i++) {
      step();
      wgprog = host_read(REG_CP_CTX_WG_PROGRESS);
      if (wgprog >= 2u) break;
    }
  }
  all &= report("mcu-sched-preempt-launched", wgprog >= 2u, wgprog, 0);
  all &= mcu_cmd(MCU_CMD_SCHED_PREEMPT, 0u, &v, &st) &&
         report("mcu-sched-preempt-request", st == 0 && v == 0u, v, st);
  q0st = 0;
  for (int i = 0; i < 100 && (q0st & 0xfu) != MCU_QUEUE_PAUSED; i++)
    all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_STATUS, &q0st, &st);
  uint32_t preinfo = 0, precycles = 0;
  all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_PREEMPT, &preinfo, &st) &&
         sched_query_cmd(0u, MCU_QUEUE_QUERY_PREEMPT_CYCLES, &precycles, &st) &&
         report("mcu-sched-preempt-paused",
                (q0st & 0xfu) == MCU_QUEUE_PAUSED &&
                    (preinfo & 1u) != 0u &&
                    ((preinfo >> 8) & 0xffu) >= 1u &&
                    ((preinfo >> 8) & 0xffu) < 128u &&
                    precycles > 0u && precycles < 200000u &&
                    host_read(REG_MCU_SCHED_PREEMPTIONS) == 1u &&
                    (host_read(REG_MCU_SCHED_PREEMPT_INFO) & 0xffu) == 0u &&
                    host_read(REG_MCU_SCHED_PREEMPT_CYCLES) > 0u,
                preinfo, precycles);
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xf0u, 0x50u, 1000000u,
                  "preemption background queue done");
  all &= report("mcu-sched-preempt-paused-output",
                get_word(0x13ffcu) == 0u,
                get_word(0x13ffcu), get_word(0x18000u));
  bool pre_b_ok = true;
  for (uint32_t wg = 0; wg < 16u; wg++) {
    for (uint32_t lane = 0; lane < 32u; lane++) {
      const uint32_t want = wg * 85u + lane + 7u;
      if (get_word(0x18000u + 4u * (wg * 32u + lane)) != want)
        pre_b_ok = false;
    }
  }
  all &= report("mcu-sched-preempt-b-output", pre_b_ok,
                get_word(0x18000u),
                get_word(0x18000u + 4u * (16u * 32u - 1u)));
  all &= mcu_cmd(MCU_CMD_SCHED_RESUME, 0u, &v, &st) &&
         report("mcu-sched-resume", st == 0 && v == 0u, v, st);
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0x0fu, 0x05u, 1000000u,
                  "preempted queue resumed and done");
  bool pre_a_ok = true;
  for (uint32_t wg = 0; wg < 128u; wg++) {
    for (uint32_t lane = 0; lane < 32u; lane++) {
      const uint32_t want = wg * 69u + lane;
      if (get_word(0x10000u + 4u * (wg * 32u + lane)) != want)
        pre_a_ok = false;
    }
  }
  all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_FENCE_LO, &f0, &st) &&
         sched_query_cmd(1u, MCU_QUEUE_QUERY_FENCE_LO, &f1, &st);
  all &= report("mcu-sched-preempt-resumed",
                pre_a_ok && f0 == 0xA1u && f1 == 0xB1u &&
                    host_read(REG_MCU_SCHED_DISPATCHES) == 3u &&
                    host_read(REG_MCU_SCHED_COMPLETIONS) == 2u &&
                    host_read(REG_MCU_SCHED_PREEMPTIONS) == 1u &&
                    host_read(REG_MCU_SCHED_FAULTS) == 0u &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0xffu) == 0x55u,
                get_word(0x10000u), host_read(REG_MCU_SCHED_PREEMPT_CYCLES));

  // --- queue fault isolation and reset: a bad ring command faults only its
  // queue; the firmware records the CP fault code and continues dispatching
  // the queued good ring, then reset clears the faulted queue alone.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) &&
         report("mcu-sched-fault-disable", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_SCHED_RESET, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_RESET, 1u, &v, &st) && st == 0;
  // Bad ring: unknown opcode 0xEE faults 0x40 BadCommand.
  stage_begin();
  put_word(0x5600u, 0xEE);
  put_word(0x5604u, 0);
  put_word(0x5608u, 0);
  put_word(0x560cu, 0);
  // Good ring: TIMESTAMP to 0x1300 + FENCE 0x66.
  put_word(0x1300u, 0);
  put_timestamp_fence_ring(0x5700u, 0x1300u, 0x66u);
  put_queue_desc(0x5400u, 0u, 0x5600u, 0x100u, 0x10u, 0x77u,
                 3u, 0u, 0x40u);
  put_queue_desc(0x5440u, 1u, 0x5700u, 0x100u, 0x20u, 0x66u,
                 1u, 0u, 0x41u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x5400u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x5440u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 1u, &v, &st) && st == 0;
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xffu, 0x56u, 1000000u,
                  "scheduler fault + good queue done");
  all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_STATUS, &q0st, &st) &&
         sched_query_cmd(1u, MCU_QUEUE_QUERY_STATUS, &q1st, &st) &&
         sched_query_cmd(1u, MCU_QUEUE_QUERY_FENCE_LO, &f1, &st) &&
         report("mcu-sched-fault-isolated",
                (q0st & 0xfu) == MCU_QUEUE_FAULT &&
                    ((q0st >> 12) & 0xffu) == 0x40u &&
                    (q1st & 0xfu) == MCU_QUEUE_DONE &&
                    f1 == 0x66u && get_word(0x1300u) != 0u &&
                    host_read(REG_MCU_SCHED_FAULTS) == 1u &&
                    host_read(REG_MCU_SCHED_COMPLETIONS) == 1u &&
                    (host_read(REG_MCU_SCHED_LAST_FAULT) & 0xffu) == 0u &&
                    ((host_read(REG_MCU_SCHED_LAST_FAULT) >> 8) & 0xffu) == 0x40u,
                q0st, host_read(REG_MCU_SCHED_LAST_FAULT));
  const bool fault_reset_ok = mcu_cmd(MCU_CMD_SCHED_RESET, 0u, &v, &st) &&
                               st == 0;
  all &= fault_reset_ok &&
         sched_query_cmd(0u, MCU_QUEUE_QUERY_STATUS, &q0st, &st) &&
         report("mcu-sched-fault-reset",
                fault_reset_ok && st == 0 &&
                    (q0st & 0xfu) == MCU_QUEUE_EMPTY &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0x0fu) == 0u &&
                    ((host_read(REG_MCU_SCHED_QSTATE) >> 4) & 0x0fu) ==
                        MCU_QUEUE_DONE,
                q0st, host_read(REG_MCU_SCHED_QSTATE));

  // --- legacy direct-ring regression after the scheduler was active.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) &&
         report("mcu-sched-disable", st == 0 && v == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_SCHED_RESET, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_RESET, 1u, &v, &st) && st == 0;
  stage_begin();
  put_word(0x1310u, 0);
  put_timestamp_fence_ring(0x5800u, 0x1310u, 9u);
  put_word(0x5500u, 0x5800u);            // legacy ctx desc base lo
  put_word(0x5504u, 0x100u);             // size
  put_word(0x5508u, 0u);                 // tail
  put_word(0x550cu, 9u);                 // fence lo
  put_word(0x5510u, 2u);                 // context id 2
  put_word(0x5514u, 0u);                 // base hi
  put_word(0x5518u, 0u);                 // fence hi
  stage_end();
  all &= mcu_cmd(MCU_CMD_CTX_CONFIG, 0x5500u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_DOORBELL, 0x20u, &v, &st) &&
         report("mcu-sched-legacy-doorbell", st == 0 && v == 0x20u, v, st);
  all &= mcu_cmd(MCU_CMD_FENCE_WAIT, 9u, &v, &st) &&
         report("mcu-sched-legacy-direct",
                st == 0 && v == 9u && get_word(0x1310u) != 0u,
                v, get_word(0x1310u));
  all &= mcu_cmd(MCU_CMD_CP_HEAD, 0u, &v, &st) &&
         report("mcu-sched-legacy-regression",
                st == 0 && v == 0x20u &&
                    (host_read(REG_MCU_SCHED_STATE) & 1u) == 0u &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0xffu) == 0u,
                v, host_read(REG_MCU_SCHED_QSTATE));

  // ------------------------------------ A1c kernel command-interface ring
  // A control ring configured through the kernel service mailbox (0x70..0x73)
  // drives engine/queue/ring operations on the firmware-owned hardware queue
  // table: graphics and compute engine classes are dispatched independently,
  // queue state changes are observed through the scheduler and KCMD windows,
  // and malformed records (bad engine/ring/VM/permission) latch precise fault
  // evidence without advancing the head. Fault recovery repairs the record in
  // place and clears the latch. Preempt/reset act on the compute engine while
  // other queues/engines keep their state.
  const uint32_t KCTL = 0x5C00u;
  const uint32_t KCFG = 0x5A00u;
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u;
  // Stage graphics queue 3 (TIMESTAMP+FENCE) and compute queue 4 (real vecadd
  // DISPATCH+FENCE) plus their descriptors, zero the output/timestamp, and
  // stage the control-ring configuration + four control records.
  stage_begin();
  for (int i = 0; i < 32; i++) put_word(0x1200u + 4u * (uint32_t)i, 0u);
  put_word(0x1320u, 0u);
  put_word(0x1324u, 0u);
  put_dispatch_desc(0x5100u, 0u, 0u, 1u, 32u);
  put_dispatch_fence_ring(0x6100u, 0x5100u, 0x302u);
  // Graphics queue 3 carries 11 NOPs + TIMESTAMP + FENCE (0xd0 bytes) so it
  // remains pending while the compute queue is armed/enabled: both engine
  // classes then have runnable work in overlapping CP cycles.
  for (int i = 0; i < 11; i++) {
    put_word(0x6000u + 0x10u * (uint32_t)i + 0x0u, 0u);
    put_word(0x6000u + 0x10u * (uint32_t)i + 0x4u, 0u);
    put_word(0x6000u + 0x10u * (uint32_t)i + 0x8u, 0u);
    put_word(0x6000u + 0x10u * (uint32_t)i + 0xcu, 0u);
  }
  put_timestamp_fence_ring(0x6000u + 0xb0u, 0x1320u, 0x301u);
  put_queue_desc(0x5400u, 3u, 0x6000u, 0x100u, 0xd0u, 0x301u,
                 2u, 0u, 0x33u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_GRAPHICS);
  put_queue_desc(0x5440u, 4u, 0x6100u, 0x100u, 0x20u, 0x302u,
                 2u, 0u, 0x44u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_kcmd_ring_ctl(0x5A40u, KCTL, 0x30u, 0x0u);  // bad size (negative)
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_CONFIG, 0x33u, 0u, 0x5400u);
  put_kcmd_record(KCTL, 0x10u, KCMD_OP_QUEUE_CONFIG, 0x44u, 0u, 0x5440u);
  put_kcmd_record(KCTL, 0x20u, KCMD_OP_QUEUE_DOORBELL, 0x33u, 3u, 0xd0u);
  put_kcmd_record(KCTL, 0x30u, KCMD_OP_QUEUE_DOORBELL, 0x44u, 4u, 0x20u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) &&
         report("mcu-kcmd-config",
                st == 0 && v == 0u &&
                    (host_read(REG_KCMD_STATE) & 1u) == 1u &&
                    host_read(REG_KCMD_HEAD) == 0u &&
                    host_read(REG_KCMD_TAIL) == 0u &&
                    host_read(REG_KCMD_RING_BASE) == KCTL &&
                    host_read(REG_KCMD_RING_SIZE) == 0x100u,
                host_read(REG_KCMD_STATE), v);
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, 0x5A40u, &v, &st) &&
         report("mcu-kcmd-bad-ring-cfg",
                st == 1u && v == KCMD_ERR_RING &&
                    host_read(REG_KCMD_RING_SIZE) == 0x100u,
                v, st);
  all &= mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x200u, &v, &st) &&
         report("mcu-kcmd-bad-doorbell",
                st == 1u && v == KCMD_ERR_RING &&
                    host_read(REG_KCMD_TAIL) == 0u,
                v, st);
  all &= mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x40u, &v, &st) &&
         report("mcu-kcmd-doorbell",
                st == 0 && v == 0x40u &&
                    host_read(REG_KCMD_TAIL) == 0x40u &&
                    host_read(REG_KCMD_DOORBELLS) >= 1u,
                v, st);
  all &= mcu_wait(REG_KCMD_HEAD, 0xffffffffu, 0x40u, 1000000u,
                  "kernel ring records drained");
  all &= report("mcu-kcmd-ring-drain",
                host_read(REG_KCMD_HEAD) == 0x40u &&
                    (host_read(REG_KCMD_STATE) & 0x6u) == 0u &&
                    host_read(REG_KCMD_FAULTS) == 0u &&
                    host_read(REG_KCMD_CMDS) == 4u &&
                    (host_read(REG_KCMD_LAST_QID) & 0xffu) == 4u &&
                    ((host_read(REG_KCMD_LAST_QID) >> 8) & 0xffu) ==
                        KCMD_OP_QUEUE_DOORBELL,
                host_read(REG_KCMD_STATE), host_read(REG_KCMD_CMDS));
  uint32_t q3st = 0, q4st = 0;
  all &= sched_query_cmd(3u, MCU_QUEUE_QUERY_STATUS, &q3st, &st) &&
         sched_query_cmd(4u, MCU_QUEUE_QUERY_STATUS, &q4st, &st) &&
         report("mcu-kcmd-queues-ready",
                (q3st & 0xfu) == MCU_QUEUE_READY &&
                    (q4st & 0xfu) == MCU_QUEUE_READY &&
                    ((q3st >> 29) & 3u) == MCU_QUEUE_ENGINE_GRAPHICS &&
                    ((q4st >> 29) & 3u) == MCU_QUEUE_ENGINE_COMPUTE &&
                    host_read(REG_MCU_SCHED_SUBMITS) == 2u,
                q3st, q4st);
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xff000u, 0x55000u, 1000000u,
                  "kernel ring graphics+compute queues done");
  all &= report("mcu-kcmd-parallel-done",
                (host_read(REG_MCU_SCHED_QSTATE) & 0xff000u) == 0x55000u &&
                    host_read(REG_MCU_SCHED_DISPATCHES) == 2u &&
                    host_read(REG_MCU_SCHED_COMPLETIONS) == 2u &&
                    host_read(REG_MCU_SCHED_FAULTS) == 0u &&
                    (host_read(REG_MCU_SCHED_ORDER) & 0xffu) == 0x34u &&
                    host_read(REG_CP_ENG_GFX_RETIRED) > 0u &&
                    host_read(REG_CP_ENG_CMP_RETIRED) > 0u &&
                    host_read(REG_CP_ENG_BOTH_PENDING_CYCLES) > 0u &&
                    host_read(REG_CP_ENG_SWITCHES) > 0u,
                host_read(REG_MCU_SCHED_ORDER),
                host_read(REG_CP_ENG_BOTH_PENDING_CYCLES));
  uint32_t f3 = 0, f4 = 0;
  all &= sched_query_cmd(3u, MCU_QUEUE_QUERY_FENCE_LO, &f3, &st) &&
         sched_query_cmd(4u, MCU_QUEUE_QUERY_FENCE_LO, &f4, &st);
  bool kcmd_out_ok = true;
  for (int i = 0; i < 32; i++)
    if (get_word(0x1200u + 4u * (uint32_t)i) != 100u + 2u * (uint32_t)i)
      kcmd_out_ok = false;
  all &= report("mcu-kcmd-parallel-output",
                kcmd_out_ok && f3 == 0x301u && f4 == 0x302u &&
                    get_word(0x1320u) != 0u,
                get_word(0x1200u), get_word(0x1320u));

  // Negative matrix on a second control ring pass working on queue 5. Each
  // malformed record leaves head unchanged and latches the precise fault.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u;
  stage_begin();
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_queue_desc(0x5480u, 5u, 0x6200u, 0x100u, 0x20u, 0x305u,
                 1u, 0u, 0x55u, 0u, 0u, 0u, 3u);  // invalid engine 3
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_CONFIG, 0x55u, 0u, 0x5480u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x10u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_STATE, 0x4u, 0x4u, 1000000u,
                  "kernel ring bad-engine fault");
  all &= report("mcu-kcmd-bad-engine",
                (host_read(REG_KCMD_STATE) & 0x4u) != 0u &&
                    host_read(REG_KCMD_HEAD) == 0u &&
                    (host_read(REG_KCMD_LAST_FAULT) & 0xffu) ==
                        KCMD_ERR_ENGINE &&
                    ((host_read(REG_KCMD_LAST_FAULT) >> 8) & 0xffu) ==
                        KCMD_OP_QUEUE_CONFIG &&
                    host_read(REG_KCMD_FAULT_OFF) == 0u &&
                    host_read(REG_KCMD_FAULTS) == 1u,
                host_read(REG_KCMD_LAST_FAULT), host_read(REG_KCMD_HEAD));
  // Repair the descriptor engine to graphics and clear the fault latch; the
  // firmware retries the same record and advances the head exactly 16 bytes.
  put_word(0x5480u + 4u * MCU_QUEUE_DESC_ENGINE, MCU_QUEUE_ENGINE_GRAPHICS);
  all &= mcu_cmd(MCU_CMD_KCMD_CLEAR_FAULT, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x10u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_HEAD, 0xffffffffu, 0x10u, 1000000u,
                  "kernel ring fault recovery head");
  all &= sched_query_cmd(5u, MCU_QUEUE_QUERY_STATUS, &q3st, &st) &&
         report("mcu-kcmd-fault-recovery",
                host_read(REG_KCMD_HEAD) == 0x10u &&
                    (host_read(REG_KCMD_STATE) & 0x4u) == 0u &&
                    (q3st & 0xfu) == MCU_QUEUE_CONFIGURED &&
                    ((q3st >> 29) & 3u) == MCU_QUEUE_ENGINE_GRAPHICS,
                q3st, host_read(REG_KCMD_HEAD));

  // Invalid ring geometry (size 0x30) faults KCMD_ERR_RING at head 0.
  stage_begin();
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_queue_desc(0x5480u, 5u, 0x6200u, 0x30u, 0x20u, 0x305u,
                 1u, 0u, 0x55u, 0u, 0u, 0u, 0u);
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_CONFIG, 0x55u, 0u, 0x5480u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x10u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_STATE, 0x4u, 0x4u, 1000000u,
                  "kernel ring bad-ring fault");
  all &= report("mcu-kcmd-bad-ring",
                (host_read(REG_KCMD_LAST_FAULT) & 0xffu) == KCMD_ERR_RING &&
                    host_read(REG_KCMD_HEAD) == 0u &&
                    host_read(REG_KCMD_FAULT_OFF) == 0u,
                host_read(REG_KCMD_LAST_FAULT), host_read(REG_KCMD_HEAD));

  // Invalid VM descriptor: translation enabled with a non-Sv39 satp MODE.
  stage_begin();
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_queue_desc(0x5480u, 5u, 0x6200u, 0x100u, 0x20u, 0x305u,
                 1u, MCU_QUEUE_FLAG_PT_ENABLE, 0x55u, 0u, 0u, 0u,
                 MCU_QUEUE_ENGINE_COMPUTE);
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_CONFIG, 0x55u, 0u, 0x5480u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x10u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_STATE, 0x4u, 0x4u, 1000000u,
                  "kernel ring bad-vm fault");
  all &= report("mcu-kcmd-bad-vm",
                (host_read(REG_KCMD_LAST_FAULT) & 0xffu) == KCMD_ERR_VM &&
                    host_read(REG_KCMD_HEAD) == 0u,
                host_read(REG_KCMD_LAST_FAULT), host_read(REG_KCMD_HEAD));

  // Permission/ownership: valid config owned by 0x55 retires at head 0x10;
  // the following doorbell with a different owner token faults KCMD_ERR_PERM.
  stage_begin();
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_queue_desc(0x5480u, 5u, 0x6200u, 0x100u, 0x20u, 0x305u,
                 1u, 0u, 0x55u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_GRAPHICS);
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_CONFIG, 0x55u, 0u, 0x5480u);
  put_kcmd_record(KCTL, 0x10u, KCMD_OP_QUEUE_DOORBELL, 0x66u, 5u, 0x20u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x20u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_STATE, 0x4u, 0x4u, 1000000u,
                  "kernel ring permission fault");
  all &= report("mcu-kcmd-bad-perm",
                (host_read(REG_KCMD_LAST_FAULT) & 0xffu) == KCMD_ERR_PERM &&
                    ((host_read(REG_KCMD_LAST_FAULT) >> 8) & 0xffu) ==
                        KCMD_OP_QUEUE_DOORBELL &&
                    ((host_read(REG_KCMD_LAST_FAULT) >> 16) & 0xffu) == 5u &&
                    host_read(REG_KCMD_HEAD) == 0x10u &&
                    host_read(REG_KCMD_FAULT_OFF) == 0x10u,
                host_read(REG_KCMD_LAST_FAULT), host_read(REG_KCMD_HEAD));

  // Positive enable/disable/doorbell/query sequence on the configured queue 5.
  stage_begin();
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_DISABLE, 0x55u, 5u, 0u);
  put_kcmd_record(KCTL, 0x10u, KCMD_OP_QUEUE_ENABLE, 0x55u, 5u, 0u);
  put_kcmd_record(KCTL, 0x20u, KCMD_OP_QUEUE_DOORBELL, 0x55u, 5u, 0x20u);
  put_kcmd_record(KCTL, 0x30u, KCMD_OP_QUEUE_QUERY, 0x55u, 5u, 0x1340u);
  put_word(0x1340u, 0u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x40u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_HEAD, 0xffffffffu, 0x40u, 1000000u,
                  "kernel ring control ops drained");
  uint32_t q5word = 0;
  all &= mcu_cmd(MCU_CMD_MEM_READ, 0x1340u, &q5word, &st) && st == 0 &&
         report("mcu-kcmd-enable-ops",
                host_read(REG_KCMD_HEAD) == 0x40u &&
                    (host_read(REG_KCMD_STATE) & 0x4u) == 0u,
                host_read(REG_KCMD_STATE), host_read(REG_KCMD_HEAD));
  all &= report("mcu-kcmd-query-status",
                (q5word & 0x4f0fu) ==
                    (MCU_QUEUE_READY | (MCU_QUEUE_ENGINE_GRAPHICS << 8) |
                     (1u << 10) | (1u << 14)) &&
                    ((q5word >> 4) & 0xfu) == 0xfu,
                q5word, host_read(REG_KCMD_HEAD));

  // Kernel-ring reset of queue 5 clears only that queue record.
  stage_begin();
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_RESET, 0x55u, 5u, 0u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x10u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_HEAD, 0xffffffffu, 0x10u, 1000000u,
                  "kernel ring reset record drained");
  all &= sched_query_cmd(5u, MCU_QUEUE_QUERY_STATUS, &q3st, &st) &&
         report("mcu-kcmd-reset",
                (q3st & 0xfu) == MCU_QUEUE_EMPTY &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0x00f00000u) == 0u,
                q3st, host_read(REG_MCU_SCHED_QSTATE));

  // Kernel-ring PREEMPT/RESET of a long compute grid on the compute engine:
  // the queue pauses at a workgroup boundary, then the kernel ring resets
  // that queue while the paused record is isolated from the rest of the table.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u;
  stage_begin();
  put_dispatch_desc(0x6500u, 0x8000u, 0u, 512u, 32u);
  put_dispatch_fence_ring(0x6400u, 0x6500u, 0x306u);
  put_queue_desc(0x6480u, 6u, 0x6400u, 0x100u, 0x20u, 0x306u,
                 3u, 0u, 0x66u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_CONFIG, 0x66u, 0u, 0x6480u);
  put_kcmd_record(KCTL, 0x10u, KCMD_OP_QUEUE_DOORBELL, 0x66u, 6u, 0x20u);
  put_kcmd_record(KCTL, 0x20u, KCMD_OP_QUEUE_PREEMPT, 0x66u, 6u, 0u);
  put_kcmd_record(KCTL, 0x30u, KCMD_OP_QUEUE_RESET, 0x66u, 6u, 0u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x20u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_HEAD, 0xffffffffu, 0x20u, 1000000u,
                  "kernel ring compute queue armed");
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  q4st = 0;
  for (int i = 0; i < 200 && (q4st & 0xfu) != MCU_QUEUE_RUNNING; i++)
    all &= sched_query_cmd(6u, MCU_QUEUE_QUERY_STATUS, &q4st, &st);
  const bool kpre_run = (q4st & 0xfu) == MCU_QUEUE_RUNNING;
  all &= report("mcu-kcmd-preempt-running", kpre_run, q4st, 0);
  all &= mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x30u, &v, &st) && st == 0;
  q4st = 0;
  for (int i = 0; i < 200 && (q4st & 0xfu) != MCU_QUEUE_PAUSED; i++)
    all &= sched_query_cmd(6u, MCU_QUEUE_QUERY_STATUS, &q4st, &st);
  all &= report("mcu-kcmd-preempt-paused",
                (q4st & 0xfu) == MCU_QUEUE_PAUSED &&
                    host_read(REG_KCMD_HEAD) == 0x30u &&
                    (host_read(REG_KCMD_LAST_QID) & 0xffu) == 6u &&
                    host_read(REG_MCU_SCHED_PREEMPTIONS) >= 1u,
                q4st, host_read(REG_KCMD_HEAD));
  all &= mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x40u, &v, &st) && st == 0;
  all &= mcu_wait(REG_KCMD_HEAD, 0xffffffffu, 0x40u, 1000000u,
                  "kernel ring pause record reset drained");
  all &= sched_query_cmd(6u, MCU_QUEUE_QUERY_STATUS, &q4st, &st) &&
         report("mcu-kcmd-preempt-reset",
                (q4st & 0xfu) == MCU_QUEUE_EMPTY &&
                    host_read(REG_KCMD_FAULTS) == 4u,
                q4st, host_read(REG_KCMD_HEAD));
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_RESET, 3u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_RESET, 4u, &v, &st) && st == 0;

  // --- service split: isolated power/idle and boot/update opcode spaces.
  all &= mcu_cmd(MCU_CMD_PWR_CTL, 0x0101u, &v, &st) &&
         report("mcu-svc-pwr-ctl", st == 0 && v == 0x0101u &&
                    host_read(REG_MCU_EXT_IDLE_CTL) == 0x0101u, v, st);
  all &= mcu_cmd(MCU_CMD_PWR_STATUS, 0u, &v, &st) &&
         report("mcu-svc-pwr-status",
                st == 0 && (v & 0xffffu) == 0x0101u, v, st);
  all &= mcu_cmd(MCU_CMD_PWR_CTL, 0u, &v, &st) && st == 0 &&
         report("mcu-svc-pwr-restore",
                host_read(REG_MCU_EXT_IDLE_CTL) == 0u, v, st);
  all &= mcu_cmd(MCU_CMD_SVC_BOOT_INFO, 0u, &v, &st) &&
         report("mcu-svc-boot-info",
                st == 0 && (v & 0xffu) == 0x74u &&
                    ((v >> 8) & 0xffu) == 0u &&
                    ((v >> 16) & 0xffffu) == MCU_UPD_TEST_LEN, v, st);
  all &= mcu_cmd(MCU_CMD_SVC_UPDATE_CHECK, 0x3600u, &v, &st) &&
         report("mcu-svc-update-check",
                st == 0 && ((v >> 16) & 0xffffu) == MCU_UPD_TEST_LEN &&
                    ((v >> 8) & 0xffu) == 0u, v, st);

  // --- A2b host/user-mode doorbell MMIO validation and fault evidence.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u;
  for (uint32_t q = 0; q < 8u; q++)
    all &= mcu_cmd(MCU_CMD_SCHED_RESET, q, &v, &st) && st == 0;
  all &= report("mcu-a2b-init",
                host_read(REG_MCU_SCHED_QSTATE) == 0u &&
                    host_read(REG_A2B_SCHED_QUANTUM) == 0u &&
                    host_read(REG_A2B_SCHED_SLICES) == 0u &&
                    host_read(REG_A2B_SCHED_QUANTUM_EXPIRIES) == 0u &&
                    host_read(REG_A2B_DOORBELL_ACCEPTED) == 0u &&
                    host_read(REG_A2B_DOORBELL_INVALID) == 0u &&
                    host_read(REG_A2B_DOORBELL_FAULTS) == 0u &&
                    host_read(REG_A2B_DOORBELL_PENDING) == 0u,
                host_read(REG_MCU_SCHED_QSTATE),
                host_read(REG_A2B_DOORBELL_PENDING));
  stage_begin();
  put_word(0x1380u, 0);
  put_timestamp_fence_ring(0x7000u, 0x1380u, 0x401u);
  put_word(0x1388u, 0);
  put_timestamp_fence_ring(0x7100u, 0x1388u, 0x402u);
  put_queue_desc(0x7500u, 6u, 0x7000u, 0x100u, 0x20u, 0x401u,
                 1u, 0u, 0x66u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  put_queue_desc(0x7540u, 7u, 0x7100u, 0x100u, 0x20u, 0x402u,
                 1u, 0u, 0x77u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_GRAPHICS);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x7500u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x7540u, &v, &st) &&
         report("mcu-a2b-db-config",
                st == 0 && host_read(REG_MCU_SCHED_QSTATE) == 0x11000000u,
                host_read(REG_MCU_SCHED_QSTATE), v);
  // Unmapped queue 5 (EMPTY after reset) is rejected without side effects.
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 5) | (MCU_QUEUE_ENGINE_COMPUTE << 8) | (0x55u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_INVALID, 0xffffffffu, 1u, 1000000u,
                  "doorbell unmapped invalid");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "doorbell unmapped pending clear");
  all &= report("mcu-a2b-db-unmapped",
                host_read(REG_A2B_DOORBELL_INVALID) == 1u &&
                    host_read(REG_A2B_DOORBELL_FAULTS) == 0u &&
                    host_read(REG_A2B_DOORBELL_ACCEPTED) == 0u &&
                    host_read(REG_A2B_DOORBELL_LAST) ==
                        (5u | (MCU_DB_REASON_EMPTY << 4) |
                         (0x55u << 8) | (MCU_QUEUE_ENGINE_COMPUTE << 16)),
                host_read(REG_A2B_DOORBELL_LAST),
                host_read(REG_A2B_DOORBELL_INVALID));
  // Owner mismatch on configured queue 6.
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 6) | (MCU_QUEUE_ENGINE_COMPUTE << 8) | (0x99u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_INVALID, 0xffffffffu, 2u, 1000000u,
                  "doorbell owner invalid");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "doorbell owner pending clear");
  all &= report("mcu-a2b-db-owner",
                host_read(REG_A2B_DOORBELL_INVALID) == 2u &&
                    host_read(REG_A2B_DOORBELL_LAST) ==
                        (6u | (MCU_DB_REASON_OWNER << 4) |
                         (0x99u << 8) | (MCU_QUEUE_ENGINE_COMPUTE << 16)) &&
                    ((host_read(REG_MCU_SCHED_QSTATE) >> 24) & 0xfu) ==
                        MCU_QUEUE_CONFIGURED,
                host_read(REG_A2B_DOORBELL_LAST),
                host_read(REG_MCU_SCHED_QSTATE));
  // Engine-class mismatch on configured queue 6.
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 6) | (MCU_QUEUE_ENGINE_GRAPHICS << 8) | (0x66u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_INVALID, 0xffffffffu, 3u, 1000000u,
                  "doorbell engine invalid");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "doorbell engine pending clear");
  all &= report("mcu-a2b-db-engine",
                host_read(REG_A2B_DOORBELL_INVALID) == 3u &&
                    host_read(REG_A2B_DOORBELL_LAST) ==
                        (6u | (MCU_DB_REASON_ENGINE << 4) |
                         (0x66u << 8) | (MCU_QUEUE_ENGINE_GRAPHICS << 16)),
                host_read(REG_A2B_DOORBELL_LAST),
                host_read(REG_A2B_DOORBELL_INVALID));
  // Malformed write with an empty queue mask and one with a reserved bit.
  host_write(REG_A2B_DOORBELL_RING,
             (MCU_QUEUE_ENGINE_COMPUTE << 8) | (0x66u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_FAULTS, 0xffffffffu, 1u, 1000000u,
                  "doorbell malformed fault");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "doorbell malformed pending clear");
  all &= report("mcu-a2b-db-fault",
                host_read(REG_A2B_DOORBELL_FAULTS) == 1u &&
                    host_read(REG_A2B_DOORBELL_INVALID) == 3u &&
                    host_read(REG_A2B_DOORBELL_LAST) ==
                        (8u | (MCU_DB_REASON_BAD_BITS << 4) |
                         (0x66u << 8) | (MCU_QUEUE_ENGINE_COMPUTE << 16)),
                host_read(REG_A2B_DOORBELL_LAST),
                host_read(REG_A2B_DOORBELL_FAULTS));
  host_write(REG_A2B_DOORBELL_RING,
             0x80000000u | (1u << 6) | (MCU_QUEUE_ENGINE_COMPUTE << 8) |
                 (0x66u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_FAULTS, 0xffffffffu, 2u, 1000000u,
                  "doorbell reserved-bit fault");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "doorbell reserved pending clear");
  all &= report("mcu-a2b-db-reserved",
                host_read(REG_A2B_DOORBELL_FAULTS) == 2u &&
                    host_read(REG_A2B_DOORBELL_INVALID) == 3u &&
                    host_read(REG_A2B_DOORBELL_LAST) ==
                        (6u | (MCU_DB_REASON_BAD_BITS << 4) |
                         (0x66u << 8) | (MCU_QUEUE_ENGINE_COMPUTE << 16)) &&
                    ((host_read(REG_MCU_SCHED_QSTATE) >> 24) & 0xfu) ==
                        MCU_QUEUE_CONFIGURED,
                host_read(REG_A2B_DOORBELL_LAST),
                host_read(REG_A2B_DOORBELL_FAULTS));
  // Disable queue 7 through the kernel control ring, then reject its doorbell.
  stage_begin();
  put_kcmd_ring_ctl(KCFG, KCTL, 0x100u, 0x0u);
  put_kcmd_record(KCTL, 0x00u, KCMD_OP_QUEUE_DISABLE, 0x77u, 7u, 0u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_KCMD_RING_CTL, KCFG, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_KCMD_DOORBELL, 0x10u, &v, &st) && st == 0 &&
         mcu_wait(REG_KCMD_HEAD, 0xffffffffu, 0x10u, 1000000u,
                  "doorbell disable record drained");
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 7) | (MCU_QUEUE_ENGINE_GRAPHICS << 8) | (0x77u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_INVALID, 0xffffffffu, 4u, 1000000u,
                  "doorbell disabled invalid");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "doorbell disabled pending clear");
  all &= report("mcu-a2b-db-disabled",
                host_read(REG_A2B_DOORBELL_INVALID) == 4u &&
                    host_read(REG_A2B_DOORBELL_LAST) ==
                        (7u | (MCU_DB_REASON_DISABLED << 4) |
                         (0x77u << 8) | (MCU_QUEUE_ENGINE_GRAPHICS << 16)),
                host_read(REG_A2B_DOORBELL_LAST),
                host_read(REG_A2B_DOORBELL_INVALID));
  // Valid host doorbell for queue 6: arm READY and count the submit.
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 6) | (MCU_QUEUE_ENGINE_COMPUTE << 8) | (0x66u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_ACCEPTED, 0xffffffffu, 1u, 1000000u,
                  "doorbell valid accepted");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "doorbell valid pending clear");
  all &= sched_query_cmd(6u, MCU_QUEUE_QUERY_STATUS, &q0st, &st) &&
         report("mcu-a2b-db-accepted",
                st == 0 && host_read(REG_A2B_DOORBELL_ACCEPTED) == 1u &&
                    host_read(REG_A2B_DOORBELL_INVALID) == 4u &&
                    host_read(REG_A2B_DOORBELL_FAULTS) == 2u &&
                    host_read(REG_A2B_DOORBELL_LAST) ==
                        (6u | (MCU_DB_REASON_OK << 4) |
                         (0x66u << 8) | (MCU_QUEUE_ENGINE_COMPUTE << 16)) &&
                    (q0st & 0xfu) == MCU_QUEUE_READY &&
                    host_read(REG_MCU_SCHED_SUBMITS) == 1u &&
                    ((host_read(REG_MCU_SCHED_QSTATE) >> 24) & 0xfu) ==
                        MCU_QUEUE_READY,
                q0st, host_read(REG_A2B_DOORBELL_LAST));
  // A second doorbell on an already-READY queue is rejected in STATE.
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 6) | (MCU_QUEUE_ENGINE_COMPUTE << 8) | (0x66u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_INVALID, 0xffffffffu, 5u, 1000000u,
                  "doorbell state invalid");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "doorbell state pending clear");
  all &= report("mcu-a2b-db-state",
                host_read(REG_A2B_DOORBELL_INVALID) == 5u &&
                    host_read(REG_A2B_DOORBELL_LAST) ==
                        (6u | (MCU_DB_REASON_STATE << 4) |
                         (0x66u << 8) | (MCU_QUEUE_ENGINE_COMPUTE << 16)) &&
                    ((host_read(REG_MCU_SCHED_QSTATE) >> 24) & 0xfu) ==
                        MCU_QUEUE_READY,
                host_read(REG_A2B_DOORBELL_INVALID),
                host_read(REG_A2B_DOORBELL_LAST));

  // --- A2b time-sliced compute queues: two equal-priority compute queues with
  // real multi-workgroup DISPATCHes are armed via MMIO doorbells and run under
  // a bounded quantum. Both outputs must be word-exact and the firmware must
  // report slices, quantum expiries, preemptions and bounded slice cycles.
  all &= mcu_cmd(MCU_CMD_SCHED_RESET, 6u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_RESET, 7u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u;
  const uint32_t A2B_QUANTUM = 1000u;
  stage_begin();
  stage_preempt_grid_kernel();
  put_dispatch_desc(0x7600u, 0x8000u, 0u, 32u, 32u);
  put_dispatch_fence_ring(0x7200u, 0x7600u, 0xA2u);
  put_dispatch_desc(0x7640u, 0x8000u, 0x200u, 16u, 32u);
  put_dispatch_fence_ring(0x7300u, 0x7640u, 0xB2u);
  put_queue_desc(0x7680u, 0u, 0x7200u, 0x100u, 0x20u, 0xA2u,
                 2u, 0u, 0x81u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  put_queue_desc(0x76c0u, 1u, 0x7300u, 0x100u, 0x20u, 0xB2u,
                 2u, 0u, 0x82u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x7680u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x76c0u, &v, &st) && st == 0;
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 0) | (MCU_QUEUE_ENGINE_COMPUTE << 8) | (0x81u << 16));
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 1) | (MCU_QUEUE_ENGINE_COMPUTE << 8) | (0x82u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_ACCEPTED, 0xffffffffu, 2u, 1000000u,
                  "timeslice doorbells accepted");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "timeslice doorbells pending clear");
  all &= report("mcu-a2b-ts-ready",
                host_read(REG_A2B_DOORBELL_ACCEPTED) == 2u &&
                    host_read(REG_A2B_DOORBELL_INVALID) == 0u &&
                    host_read(REG_A2B_DOORBELL_FAULTS) == 0u &&
                    host_read(REG_A2B_DOORBELL_PENDING) == 0u &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0xffu) == 0x22u &&
                    host_read(REG_MCU_SCHED_SUBMITS) == 2u,
                host_read(REG_MCU_SCHED_QSTATE),
                host_read(REG_A2B_DOORBELL_ACCEPTED));
  all &= mcu_cmd(MCU_CMD_SCHED_QUANTUM, A2B_QUANTUM, &v, &st) &&
         report("mcu-a2b-quantum-config",
                st == 0 && v == A2B_QUANTUM &&
                    host_read(REG_A2B_SCHED_QUANTUM) == A2B_QUANTUM,
                v, host_read(REG_A2B_SCHED_QUANTUM));
  const uint64_t ts_start = cycle_count;
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xffu, 0x55u, 2000000u,
                  "timesliced compute queues done");
  const uint64_t ts_cycles = cycle_count - ts_start;
  bool ts_a_ok = true;
  for (uint32_t wg = 0; wg < 32u; wg++)
    for (uint32_t lane = 0; lane < 32u; lane++)
      if (get_word(0x10000u + 4u * (wg * 32u + lane)) != wg * 69u + lane)
        ts_a_ok = false;
  bool ts_b_ok = true;
  for (uint32_t wg = 0; wg < 16u; wg++)
    for (uint32_t lane = 0; lane < 32u; lane++)
      if (get_word(0x18000u + 4u * (wg * 32u + lane)) !=
          wg * 85u + lane + 7u)
        ts_b_ok = false;
  all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_FENCE_LO, &f0, &st) &&
         sched_query_cmd(1u, MCU_QUEUE_QUERY_FENCE_LO, &f1, &st);
  const uint32_t ts_slices = host_read(REG_A2B_SCHED_SLICES);
  const uint32_t ts_expiries = host_read(REG_A2B_SCHED_QUANTUM_EXPIRIES);
  const uint32_t ts_last_slice = host_read(REG_A2B_SCHED_SLICE_CYCLES);
  const uint32_t ts_max_slice = host_read(REG_A2B_SCHED_MAX_SLICE_CYCLES);
  const uint32_t ts_deferred =
      host_read(REG_A2B_SCHED_PREEMPT_DEFERRED);
  const uint32_t ts_drain = host_read(REG_MCU_SCHED_PREEMPT_CYCLES);
  all &= report("mcu-a2b-timeslice-done",
                ts_a_ok && ts_b_ok && f0 == 0xA2u && f1 == 0xB2u &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0xffu) == 0x55u &&
                    host_read(REG_MCU_SCHED_COMPLETIONS) == 2u &&
                    host_read(REG_MCU_SCHED_FAULTS) == 0u &&
                    host_read(REG_MCU_SCHED_DISPATCHES) >= 3u &&
                    ts_slices >= 3u && ts_expiries >= 1u &&
                    host_read(REG_MCU_SCHED_PREEMPTIONS) >= 1u &&
                    ts_deferred == 0u &&
                    ts_last_slice >= A2B_QUANTUM &&
                    ts_max_slice >= A2B_QUANTUM &&
                    ts_max_slice < A2B_QUANTUM + 20000u &&
                    ts_drain > 0u && ts_drain < 200000u &&
                    (host_read(REG_MCU_SCHED_PREEMPT_INFO) & 0xffu) < 2u &&
                    (((host_read(REG_MCU_SCHED_PREEMPT_INFO) >> 16) & 1u) != 0u) &&
                    ts_cycles < 5000000ull,
                ts_slices, ts_expiries);
  (void)ts_last_slice;

  // --- A2b graphics command-boundary fallback: a real triangle DRAW cannot
  // pause mid-command, so the quantum preemption finishes the DRAW, pauses at
  // the command boundary before FENCE/TIMESTAMP, runs the peer graphics queue,
  // and resumes both. Evidence reports deferred preemption cycles.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u;
  for (uint32_t q = 0; q < 8u; q++)
    all &= mcu_cmd(MCU_CMD_SCHED_RESET, q, &v, &st) && st == 0;
  stage_begin();
  stage_a2b_graphics_kernel();
  put_draw_desc_a2b(0x7A00u, 0x80000u);
  put_draw_desc_a2b(0x7A80u, 0x80400u);
  put_cmd16(0x7B00u, 0x00u, 2u, 128u, 0x7A00u);
  put_cmd16(0x7B00u, 0x10u, 5u, 0u, 0x501u);
  put_cmd16(0x7B00u, 0x20u, 7u, 0u, 0x13A0u);
  put_cmd16(0x7C00u, 0x00u, 2u, 128u, 0x7A80u);
  put_cmd16(0x7C00u, 0x10u, 5u, 0u, 0x502u);
  put_cmd16(0x7C00u, 0x20u, 7u, 0u, 0x13A8u);
  put_word(0x13A0u, 0);
  put_word(0x13A8u, 0);
  for (uint32_t i = 0; i < 256u; i++) {
    put_word(0x80000u + 4u * i, 0);
    put_word(0x80400u + 4u * i, 0);
  }
  put_queue_desc(0x7D00u, 2u, 0x7B00u, 0x100u, 0x30u, 0x501u,
                 2u, 0u, 0x83u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_GRAPHICS);
  put_queue_desc(0x7D40u, 3u, 0x7C00u, 0x100u, 0x30u, 0x502u,
                 2u, 0u, 0x84u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_GRAPHICS);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x7D00u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_CONFIG, 0x7D40u, &v, &st) && st == 0;
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 2) | (MCU_QUEUE_ENGINE_GRAPHICS << 8) | (0x83u << 16));
  host_write(REG_A2B_DOORBELL_RING,
             (1u << 3) | (MCU_QUEUE_ENGINE_GRAPHICS << 8) | (0x84u << 16));
  all &= mcu_wait(REG_A2B_DOORBELL_ACCEPTED, 0xffffffffu, 2u, 1000000u,
                  "graphics doorbells accepted");
  all &= mcu_wait(REG_A2B_DOORBELL_PENDING, 0x1ffu, 0u, 1000000u,
                  "graphics doorbells pending clear");
  all &= mcu_cmd(MCU_CMD_SCHED_QUANTUM, A2B_QUANTUM, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0x0000ff00u, 0x00005500u, 4000000u,
                  "graphics command-boundary queues done");
  all &= sched_query_cmd(2u, MCU_QUEUE_QUERY_FENCE_LO, &f0, &st) &&
         sched_query_cmd(3u, MCU_QUEUE_QUERY_FENCE_LO, &f1, &st);
  all &= report("mcu-a2b-graphics-fallback",
                a2b_color_ok(0x80000u) && a2b_color_ok(0x80400u) &&
                    get_word(0x13A0u) != 0u && get_word(0x13A8u) != 0u &&
                    f0 == 0x501u && f1 == 0x502u &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0x0000ff00u) ==
                        0x00005500u &&
                    host_read(REG_MCU_SCHED_COMPLETIONS) == 2u &&
                    host_read(REG_MCU_SCHED_FAULTS) == 0u &&
                    host_read(REG_MCU_SCHED_PREEMPTIONS) >= 1u &&
                    host_read(REG_A2B_SCHED_QUANTUM_EXPIRIES) >= 1u &&
                    host_read(REG_A2B_SCHED_PREEMPT_DEFERRED) >= 1u &&
                    (((host_read(REG_MCU_SCHED_PREEMPT_INFO) >> 16) & 0x0cu) != 0u) &&
                    host_read(REG_MCU_SCHED_PREEMPT_CYCLES) > 0u,
                host_read(REG_A2B_SCHED_PREEMPT_DEFERRED),
                host_read(REG_MCU_SCHED_PREEMPT_INFO));
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u &&
         mcu_cmd(MCU_CMD_SCHED_QUANTUM, 0u, &v, &st) && st == 0 && v == 0u;

  // ------------------------------------ A2c firmware packet producer
  // The host stages compact job specs, kernels, constants and geometry only:
  // it never writes packet headers or payloads. The firmware constructs the
  // packet stream and descriptors in GPU memory and arms packet-mode queues.
  for (uint32_t q = 0; q < 8u; q++)
    all &= mcu_cmd(MCU_CMD_SCHED_RESET, q, &v, &st) && st == 0;
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u;
  const uint32_t PKT_SPEC = 0x90000u;
  const uint32_t PKT_CTRL_RING = 0x91000u;
  const uint32_t PKT_DISP_RING = 0x91200u;
  const uint32_t PKT_DISP_DESC = 0x91400u;
  const uint32_t PKT_TS = 0x93000u;
  const uint32_t cp_pkt0 = host_read(REG_CP_PKT_PACKETS);
  const uint32_t cp_pay0 = host_read(REG_CP_PKT_PAYLOAD_DWORDS);
  const uint32_t a2c_built0 = host_read(REG_A2C_PKT_BUILT);
  const uint32_t a2c_jobs0 = host_read(REG_A2C_PKT_JOBS);

  // Control job: NOP + TIMESTAMP + FENCE packets.
  stage_begin();
  for (int i = 0; i < 32; i++) put_word(PKT_SPEC + 4u * (uint32_t)i, 0u);
  for (int i = 0; i < 16; i++) put_word(PKT_CTRL_RING + 4u * (uint32_t)i, 0u);
  put_word(PKT_TS, 0u);
  put_word(PKT_TS + 4u, 0u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_KIND, MCU_PKT_KIND_CONTROL);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_QID, 4u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_RING_BASE, PKT_CTRL_RING);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_RING_SIZE, 0x100u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_FENCE_LO, 0x601u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_PRIORITY, 2u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_OWNER, 0x91u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_ENGINE, MCU_QUEUE_ENGINE_SHARED);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_TS_ADDR, PKT_TS);
  stage_end();
  all &= mcu_cmd(MCU_CMD_PKT_JOB, PKT_SPEC, &v, &st) &&
         report("mcu-a2c-pkt-control-job",
                st == 0 && v == ((3u << 8) | 4u) &&
                    host_read(REG_A2C_PKT_JOBS) == a2c_jobs0 + 1u &&
                    host_read(REG_A2C_PKT_BUILT) == a2c_built0 + 3u &&
                    host_read(REG_A2C_PKT_DWORDS) >= 10u &&
                    host_read(REG_A2C_PKT_TAIL) == 0x28u &&
                    host_read(REG_A2C_PKT_BYTES) == 0x28u &&
                    host_read(REG_A2C_PKT_BASE) == PKT_CTRL_RING &&
                    host_read(REG_A2C_PKT_FENCE) == 0x601u &&
                    (host_read(REG_A2C_PKT_LAST) & 0xffu) ==
                        MCU_PKT_KIND_CONTROL &&
                    ((host_read(REG_A2C_PKT_LAST) >> 8) & 0xffu) == 4u,
                v, st);
  uint32_t memv = 0;
  all &= mcu_cmd(MCU_CMD_MEM_READ, PKT_CTRL_RING + 0u, &memv, &st) &&
         report("mcu-a2c-pkt-control-ring-hdr",
                st == 0 && memv == 0xC0010000u, memv, st);
  all &= mcu_cmd(MCU_CMD_MEM_READ, PKT_CTRL_RING + 8u, &memv, &st) &&
         mcu_cmd(MCU_CMD_MEM_READ, PKT_CTRL_RING + 0xCu, &v, &st) &&
         report("mcu-a2c-pkt-control-ring-ts",
                st == 0 && memv == 0xC0030007u && v == PKT_TS,
                memv, v);
  all &= mcu_cmd(MCU_CMD_MEM_READ, PKT_CTRL_RING + 0x18u, &memv, &st) &&
         mcu_cmd(MCU_CMD_MEM_READ, PKT_CTRL_RING + 0x1Cu, &v, &st) &&
         report("mcu-a2c-pkt-control-ring-fence",
                st == 0 && memv == 0xC0030005u && v == 0x601u, memv, v);
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0x000f0000u, 0x00050000u,
                  1000000u, "firmware packet control queue done");
  uint32_t f4p = 0, q4p = 0;
  all &= sched_query_cmd(4u, MCU_QUEUE_QUERY_STATUS, &q4p, &st) &&
         sched_query_cmd(4u, MCU_QUEUE_QUERY_FENCE_LO, &f4p, &st) &&
         report("mcu-a2c-pkt-control-done",
                st == 0 && (q4p & 0xfu) == MCU_QUEUE_DONE && f4p == 0x601u &&
                    get_word(PKT_TS) != 0u &&
                    host_read(REG_A2C_PKT_HEAD) == 0x28u &&
                    host_read(REG_CP_PKT_PACKETS) >= cp_pkt0 + 3u &&
                    host_read(REG_CP_PKT_PAYLOAD_DWORDS) >= cp_pay0 + 7u &&
                    host_read(REG_MCU_SCHED_FAULTS) == 0u,
                q4p, host_read(REG_A2C_PKT_HEAD));
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 0u, &v, &st) && st == 0 && v == 0u;

  // DISPATCH job: firmware builds the 64-byte descriptor and DISPATCH+FENCE
  // packets; the CP executes the real vecadd kernel. Output must match the
  // direct/legacy path exactly.
  stage_begin();
  stage_dispatch_kernel();
  for (int i = 0; i < 32; i++) put_word(0x1200u + 4u * (uint32_t)i, 0u);
  for (int i = 0; i < 32; i++) put_word(PKT_SPEC + 4u * (uint32_t)i, 0u);
  for (int i = 0; i < 16; i++) put_word(PKT_DISP_RING + 4u * (uint32_t)i, 0u);
  for (int i = 0; i < 16; i++) put_word(PKT_DISP_DESC + 4u * (uint32_t)i, 0xDEADBEEFu);
  put_word(PKT_DISP_DESC + 0x00u, 0xDEADBEEFu);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_KIND, MCU_PKT_KIND_DISPATCH);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_QID, 5u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_RING_BASE, PKT_DISP_RING);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_RING_SIZE, 0x100u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_FENCE_LO, 0x602u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_PRIORITY, 2u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_OWNER, 0x92u);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_ENGINE, MCU_QUEUE_ENGINE_COMPUTE);
  put_word(PKT_SPEC + 4u * MCU_PKT_JOB_DESC, PKT_DISP_DESC);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_CODE, 0u);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_CONST, 0x1800u);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_ENTRY, 0u);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_GX, 1u);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_GY, 1u);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_GZ, 1u);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_BX, 32u);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_BY, 1u);
  put_word(PKT_SPEC + 4u * MCU_PKT_DISP_BZ, 1u);
  stage_end();
  const uint32_t built_before_disp = host_read(REG_A2C_PKT_BUILT);
  const uint32_t pkt_before_disp = host_read(REG_CP_PKT_PACKETS);
  all &= mcu_cmd(MCU_CMD_PKT_JOB, PKT_SPEC, &v, &st) &&
         report("mcu-a2c-pkt-dispatch-job",
                st == 0 && v == ((2u << 8) | 5u) &&
                    host_read(REG_A2C_PKT_BUILT) == built_before_disp + 2u &&
                    host_read(REG_A2C_PKT_TAIL) == 0x20u &&
                    host_read(REG_A2C_PKT_BYTES) == 0x20u &&
                    host_read(REG_A2C_PKT_FENCE) == 0x602u &&
                    (host_read(REG_A2C_PKT_LAST) & 0xffu) ==
                        MCU_PKT_KIND_DISPATCH,
                v, st);
  all &= mcu_cmd(MCU_CMD_MEM_READ, PKT_DISP_RING + 0u, &memv, &st) &&
         report("mcu-a2c-pkt-dispatch-ring",
                st == 0 && memv == 0xC0030001u, memv, st);
  all &= mcu_cmd(MCU_CMD_MEM_READ, PKT_DISP_RING + 4u, &memv, &st) &&
         mcu_cmd(MCU_CMD_MEM_READ, PKT_DISP_DESC + 0x00u, &v, &st) &&
         report("mcu-a2c-pkt-dispatch-desc0",
                st == 0 && memv == PKT_DISP_DESC && v == 0u, memv, v);
  all &= mcu_cmd(MCU_CMD_MEM_READ, PKT_DISP_DESC + 0x10u, &memv, &st) &&
         mcu_cmd(MCU_CMD_MEM_READ, PKT_DISP_DESC + 0x2Cu, &v, &st) &&
         report("mcu-a2c-pkt-dispatch-desc1",
                st == 0 && memv == 0x1800u && v == 32u, memv, v);
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0x00f00000u, 0x00500000u,
                  2000000u, "firmware packet dispatch queue done");
  bool pkt_out_ok = true;
  for (int i = 0; i < 32; i++) {
    if (get_word(0x1200u + 4u * (uint32_t)i) != 100u + 2u * (uint32_t)i)
      pkt_out_ok = false;
  }
  uint32_t q5p = 0, f5p = 0;
  all &= sched_query_cmd(5u, MCU_QUEUE_QUERY_STATUS, &q5p, &st) &&
         sched_query_cmd(5u, MCU_QUEUE_QUERY_FENCE_LO, &f5p, &st) &&
         report("mcu-a2c-pkt-dispatch-done",
                pkt_out_ok && (q5p & 0xfu) == MCU_QUEUE_DONE &&
                    f5p == 0x602u &&
                    host_read(REG_A2C_PKT_HEAD) == 0x20u &&
                    host_read(REG_CP_PKT_PACKETS) >= pkt_before_disp + 2u &&
                    host_read(REG_MCU_SCHED_FAULTS) == 0u,
                get_word(0x1200u), host_read(REG_A2C_PKT_HEAD));
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 0u, &v, &st) && st == 0 && v == 0u;

  // ------------------------------------ A2c verified boot/update rollback
  // The earlier good update (version 0x75) staged slot B pending while slot A
  // stayed active. Reboot verifies the stored payload SHA-256 and activates B.
  all &= report("mcu-a2c-boot-pending",
                host_read(REG_A2C_BOOT_SLOT0_FLAGS) == 0x0bu &&
                    host_read(REG_A2C_BOOT_SLOT0_VERSION) == 0x74u &&
                    host_read(REG_A2C_BOOT_SLOT1_FLAGS) == 0x05u &&
                    host_read(REG_A2C_BOOT_SLOT1_VERSION) == 0x75u &&
                    host_read(REG_A2C_BOOT_SLOT1_LEN) == MCU_UPD_TEST_LEN &&
                    host_read(REG_A2C_BOOT_SLOT1_ADDR) == 0x3640u &&
                    host_read(REG_A2C_BOOT_ROLLBACK_CTR) == 0x74u &&
                    host_read(REG_A2C_BOOT_LAST_STATUS) == MCU_UPD_OK &&
                    host_read(REG_A2C_BOOT_LAST_VERSION) == 0x75u &&
                    host_read(REG_A2C_BOOT_COUNT) == 1u,
                host_read(REG_A2C_BOOT_SLOT1_FLAGS),
                host_read(REG_A2C_BOOT_ROLLBACK_CTR));
  all &= report("mcu-a2c-boot-hash-evidence",
                host_read(REG_A2C_BOOT_SLOT1_HASH) ==
                    get_word(0x3600u + 4u * 8u) &&
                    host_read(REG_A2C_BOOT_SLOT1_HASH + 4u * 7u) ==
                        get_word(0x3600u + 4u * 15u),
                host_read(REG_A2C_BOOT_SLOT1_HASH),
                get_word(0x3600u + 4u * 8u));
  const bool reboot1 = mcu_reboot_fw();
  all &= report("mcu-a2c-reboot-ready",
                reboot1 &&
                    (host_read(REG_MCU_STATUS) & MCU_STATUS_TRAP) == 0u &&
                    (host_read(REG_MCU_STATUS) & MCU_STATUS_FW_READY) != 0u);
  all &= mcu_cmd(MCU_CMD_SVC_BOOT_INFO, 0u, &v, &st) &&
         report("mcu-a2c-update-applied",
                st == 0 && (v & 0xffu) == 0x75u &&
                    ((v >> 8) & 0xffu) == MCU_UPD_OK &&
                    ((v >> 16) & 0xffffu) == MCU_UPD_TEST_LEN &&
                    host_read(REG_A2C_BOOT_SLOT0_FLAGS) == 0x09u &&
                    host_read(REG_A2C_BOOT_SLOT1_FLAGS) == 0x0bu &&
                    host_read(REG_A2C_BOOT_ROLLBACK_CTR) == 0x75u &&
                    host_read(REG_A2C_BOOT_COUNT) == 2u,
                v, host_read(REG_A2C_BOOT_SLOT1_FLAGS));

  // Explicit rollback command to the prior known-good slot (A, version 0x74);
  // the monotonic anti-rollback floor stays 0x75.
  all &= mcu_cmd(MCU_CMD_SVC_BOOT_ROLLBACK, 0u, &v, &st) &&
         report("mcu-a2c-explicit-rollback",
                st == 0 && (v & 0xffu) == 0x74u &&
                    ((v >> 8) & 0xffu) == MCU_UPD_ROLLED_BACK &&
                    host_read(REG_A2C_BOOT_SLOT0_FLAGS) == 0x0bu &&
                    (host_read(REG_A2C_BOOT_SLOT1_FLAGS) & 0x2u) == 0u &&
                    host_read(REG_A2C_BOOT_ROLLBACK_CTR) == 0x75u &&
                    host_read(REG_A2C_BOOT_ROLLBACK_COUNT) == 1u &&
                    host_read(REG_A2C_BOOT_LAST_VERSION) == 0x74u &&
                    host_read(REG_MCU_EXT_BOOT_INFO) == v,
                v, host_read(REG_A2C_BOOT_SLOT1_FLAGS));

  // Downgrade to the floor (0x75 <= 0x75) must be rejected with precise
  // BAD_VERSION evidence and without changing slot metadata.
  stage_begin();
  for (int i = 0; i < (int)(MCU_UPD_TEST_LEN / 4u); i++)
    put_word(0x3640u + 4u * (uint32_t)i, 0u);
  stage_update_header(0x3600u, 0x75u, MCU_UPD_TEST_LEN);
  stage_end();
  const uint32_t rej_before = host_read(REG_A2C_BOOT_UPDATE_REJECTED);
  const uint32_t dg_before = host_read(REG_A2C_BOOT_DOWNGRADE_REJECTED);
  all &= mcu_cmd(MCU_CMD_UPDATE_CHECK, 0x3600u, &v, &st) &&
         report("mcu-a2c-downgrade-rejected",
                st == 1u && ((v >> 8) & 0xffu) == MCU_UPD_BAD_VERSION &&
                    host_read(REG_A2C_BOOT_UPDATE_REJECTED) == rej_before + 1u &&
                    host_read(REG_A2C_BOOT_DOWNGRADE_REJECTED) == dg_before + 1u &&
                    host_read(REG_A2C_BOOT_LAST_STATUS) == MCU_UPD_BAD_VERSION &&
                    host_read(REG_A2C_BOOT_LAST_VERSION) == 0x75u &&
                    host_read(REG_A2C_BOOT_ROLLBACK_CTR) == 0x75u &&
                    host_read(REG_A2C_BOOT_SLOT1_FLAGS) == 0x01u,
                v, st);

  // Corrupted payload rejected by the SHA-256 gate (header digest is valid
  // for zeros but the payload byte was modified).
  stage_begin();
  for (int i = 0; i < (int)(MCU_UPD_TEST_LEN / 4u); i++)
    put_word(0x3640u + 4u * (uint32_t)i, 0u);
  stage_update_header(0x3600u, 0x76u, MCU_UPD_TEST_LEN);
  put_word(0x3640u, 1u);
  stage_end();
  const uint32_t rej_hash0 = host_read(REG_A2C_BOOT_UPDATE_REJECTED);
  all &= mcu_cmd(MCU_CMD_UPDATE_CHECK, 0x3600u, &v, &st) &&
         report("mcu-a2c-bad-payload",
                st == 1u && ((v >> 8) & 0xffu) == MCU_UPD_BAD_HASH &&
                    host_read(REG_A2C_BOOT_UPDATE_REJECTED) ==
                        rej_hash0 + 1u &&
                    host_read(REG_A2C_BOOT_LAST_STATUS) == MCU_UPD_BAD_HASH &&
                    host_read(REG_A2C_BOOT_SLOT1_FLAGS) == 0x01u,
                v, st);

  // Stage valid update 0x76, then corrupt its stored payload before reboot:
  // boot-time SHA-256 re-verification rejects the slot, rolls back to slot A,
  // increments the rollback counter, and leaves the rollback floor unchanged.
  stage_begin();
  for (int i = 0; i < (int)(MCU_UPD_TEST_LEN / 4u); i++)
    put_word(0x3640u + 4u * (uint32_t)i, 0u);
  stage_update_header(0x3600u, 0x76u, MCU_UPD_TEST_LEN);
  stage_end();
  all &= mcu_cmd(MCU_CMD_UPDATE_CHECK, 0x3600u, &v, &st) &&
         report("mcu-a2c-stage-076",
                st == 0 && (v & 0xffu) == 0x74u &&
                    ((v >> 8) & 0xffu) == MCU_UPD_OK &&
                    host_read(REG_A2C_BOOT_SLOT1_FLAGS) == 0x05u &&
                    host_read(REG_A2C_BOOT_SLOT1_VERSION) == 0x76u,
                v, st);
  put_word(0x3640u, 0xFFFFFFFFu);  // tamper staged payload after acceptance
  const bool reboot2 = mcu_reboot_fw();
  all &= report("mcu-a2c-boot-failed-reboot",
                reboot2 &&
                    (host_read(REG_MCU_STATUS) & MCU_STATUS_TRAP) == 0u);
  all &= mcu_cmd(MCU_CMD_SVC_BOOT_INFO, 0u, &v, &st) &&
         report("mcu-a2c-boot-rollback",
                st == 0 && (v & 0xffu) == 0x74u &&
                    ((v >> 8) & 0xffu) == MCU_UPD_BAD_HASH &&
                    host_read(REG_A2C_BOOT_SLOT0_FLAGS) == 0x0bu &&
                    host_read(REG_A2C_BOOT_SLOT1_FLAGS) == 0x00u &&
                    host_read(REG_A2C_BOOT_ROLLBACK_CTR) == 0x75u &&
                    host_read(REG_A2C_BOOT_ROLLBACK_COUNT) == 2u &&
                    host_read(REG_A2C_BOOT_LAST_STATUS) == MCU_UPD_BAD_HASH &&
                    host_read(REG_A2C_BOOT_LAST_VERSION) == 0x76u &&
                    (host_read(REG_A2C_BOOT_LAST_FAULT) & 0xffu) ==
                        MCU_UPD_BAD_HASH &&
                    ((host_read(REG_A2C_BOOT_LAST_FAULT) >> 8) & 0xffu) == 1u &&
                    ((host_read(REG_A2C_BOOT_LAST_FAULT) >> 16) & 0xffu) == 1u &&
                    host_read(REG_A2C_BOOT_COUNT) == 3u,
                v, host_read(REG_A2C_BOOT_LAST_FAULT));
  // Explicit rollback with no valid known-good alternate slot is rejected.
  all &= mcu_cmd(MCU_CMD_SVC_BOOT_ROLLBACK, 0u, &v, &st) &&
         report("mcu-a2c-rollback-none",
                st == 1u &&
                    ((v >> 8) & 0xffu) == MCU_UPD_NO_ROLLBACK_SLOT &&
                    host_read(REG_A2C_BOOT_LAST_STATUS) ==
                        MCU_UPD_NO_ROLLBACK_SLOT &&
                    host_read(REG_A2C_BOOT_ROLLBACK_COUNT) == 2u &&
                    host_read(REG_A2C_BOOT_SLOT0_FLAGS) == 0x0bu &&
                    host_read(REG_A2C_BOOT_SLOT1_FLAGS) == 0x00u,
                v, st);
  // The rolled-back firmware still services the control plane.
  all &= mcu_cmd(MCU_CMD_PING, 0x2c0a2c0au, &v, &st) &&
         report("mcu-a2c-rollback-ping",
                st == 0 && v == 0x2c0a2c0au, v, st);

  // Recovery after rollback: a fresh valid update (version 0x76, floor 0x75)
  // is staged and accepted (the directed test additionally reboots and
  // activates it), and the rolled-back control plane keeps servicing commands.
  stage_begin();
  for (int i = 0; i < (int)(MCU_UPD_TEST_LEN / 4u); i++)
    put_word(0x3640u + 4u * (uint32_t)i, 0u);
  stage_update_header(0x3600u, 0x76u, MCU_UPD_TEST_LEN);
  stage_end();
  all &= mcu_cmd(MCU_CMD_UPDATE_CHECK, 0x3600u, &v, &st) &&
         report("mcu-a2c-recovery-update",
                st == 0 && (v & 0xffu) == 0x74u &&
                    ((v >> 8) & 0xffu) == MCU_UPD_OK &&
                    host_read(REG_A2C_BOOT_SLOT1_FLAGS) == 0x05u &&
                    host_read(REG_A2C_BOOT_ROLLBACK_CTR) == 0x75u,
                v, st);
  all &= mcu_cmd(MCU_CMD_PING, 0x5a5a1234u, &v, &st) &&
         report("mcu-a2c-recovery-ping",
                st == 0 && v == 0x5a5a1234u, v, st);

  all &= run_mcu_a2d_test();

  // --- G7.4 service-split ownership/access control and isolated evidence.
  // Power/clock (PM, 0x50..0x5f) and update/security (SEC, 0x60..0x6f) share
  // one MCU but have independent lock/owner/auth/counter/fault state in the
  // G74_* window. Default reset is open; locked commands require a one-shot
  // SVC_AUTH grant. The mailbox front-end answers control/rejected commands
  // itself so firmware service handlers and the other service stay isolated.
  auto svc_ao = [](uint32_t svc, uint32_t owner) {
    return (svc << 24) | ((owner & 0xffu) << 16);
  };
  auto svc_q = [](uint32_t svc, uint32_t field) {
    return (svc << 24) | ((field & 0xffu) << 16);
  };
  all &= mcu_cmd(MCU_CMD_SVC_CLEAR, svc_ao(MCU_SVC_PM, 0), &v, &st) &&
         st == 0 && v == 0 && mcu_cmd(MCU_CMD_SVC_CLEAR,
         svc_ao(MCU_SVC_SEC, 0), &v, &st) && st == 0 && v == 0;
  all &= report("mcu-g74-init",
                host_read(REG_G74_CAP) == 0x0008A201u &&
                    host_read(REG_G74_STATUS) == 0u &&
                    host_read(REG_G74_RESERVED0) == 0u &&
                    host_read(REG_G74_RESERVED1) == 0u &&
                    host_read(REG_G74_PM_STATE) == 0u &&
                    host_read(REG_G74_PM_COUNTERS) == 0u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0u &&
                    host_read(REG_G74_PM_RESERVED) == 0u &&
                    host_read(REG_G74_SEC_STATE) == 0u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0u &&
                    host_read(REG_G74_SEC_RESERVED) == 0u,
                host_read(REG_G74_CAP), host_read(REG_G74_STATUS));
  const uint32_t svc_sec_dom0 = host_read(REG_G74_SEC_DOMAIN_STATE);
  const uint32_t svc_boot_info0 = host_read(REG_MCU_EXT_BOOT_INFO);
  const uint32_t svc_boot_acc0 = host_read(REG_A2C_BOOT_UPDATE_ACCEPTED);
  const uint32_t svc_boot_rej0 = host_read(REG_A2C_BOOT_UPDATE_REJECTED);

  all &= mcu_cmd(MCU_CMD_SVC_CLAIM, svc_ao(MCU_SVC_PM, 0x11), &v, &st) &&
         report("mcu-svc-claim-pm",
                st == 0 && v == 0 &&
                    host_read(REG_G74_PM_STATE) == 0x80001101u &&
                    (host_read(REG_G74_STATUS) & 0x3u) == 0x01u,
                host_read(REG_G74_PM_STATE), host_read(REG_G74_STATUS));
  all &= mcu_cmd(MCU_CMD_SVC_CLAIM, svc_ao(MCU_SVC_PM, 0x22), &v, &st) &&
         report("mcu-svc-claim-locked",
                st == 1 && v == MCU_SVC_ERR_LOCKED &&
                    host_read(REG_G74_PM_STATE) == 0x80021105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x00010100u &&
                    host_read(REG_G74_PM_LAST_REJECT) == 0x00000280u &&
                    host_read(REG_G74_PM_LAST_REJECT_ARG) == 0x00220000u &&
                    host_read(REG_G74_PM_LAST_FAULT) == 0x00008002u &&
                    host_read(REG_G74_SEC_STATE) == 0u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0u,
                host_read(REG_G74_PM_COUNTERS),
                host_read(REG_G74_PM_LAST_FAULT));

  all &= mcu_cmd(MCU_CMD_PWR_CTL, 0x0303u, &v, &st) &&
         report("mcu-svc-pm-unauth",
                st == 1 && v == MCU_SVC_ERR_AUTH &&
                    host_read(REG_MCU_EXT_IDLE_CTL) == 0u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0u &&
                    host_read(REG_G74_PM_STATE) == 0x50051105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x00020200u &&
                    host_read(REG_G74_PM_LAST_REJECT) == 0x00000550u &&
                    host_read(REG_G74_PM_LAST_REJECT_ARG) == 0x00000303u &&
                    host_read(REG_G74_PM_LAST_FAULT) == 0x00005005u &&
                    host_read(REG_G74_SEC_STATE) == 0u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0u,
                host_read(REG_G74_PM_DOMAIN_STATE),
                host_read(REG_G74_PM_LAST_REJECT));
  all &= mcu_cmd(MCU_CMD_SVC_AUTH, svc_ao(MCU_SVC_PM, 0x22), &v, &st) &&
         report("mcu-svc-auth-wrong",
                st == 1 && v == MCU_SVC_ERR_OWNER &&
                    host_read(REG_G74_PM_STATE) == 0x81041105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x00030300u &&
                    host_read(REG_G74_PM_LAST_AUTH) == 0x00002204u &&
                    host_read(REG_G74_PM_LAST_REJECT) == 0x00000481u &&
                    host_read(REG_G74_PM_LAST_REJECT_ARG) == 0x00220000u &&
                    host_read(REG_G74_PM_LAST_FAULT) == 0x00008104u &&
                    host_read(REG_G74_SEC_STATE) == 0u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0u,
                host_read(REG_G74_PM_LAST_AUTH),
                host_read(REG_G74_PM_LAST_FAULT));

  all &= mcu_cmd(MCU_CMD_SVC_CLAIM, svc_ao(MCU_SVC_SEC, 0x33), &v, &st) &&
         report("mcu-svc-claim-sec",
                st == 0 && v == 0 &&
                    host_read(REG_G74_SEC_STATE) == 0x80003301u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0u &&
                    host_read(REG_G74_PM_STATE) == 0x81041105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x00030300u &&
                    host_read(REG_G74_STATUS) == 0x13u,
                host_read(REG_G74_SEC_STATE), host_read(REG_G74_STATUS));
  all &= mcu_cmd(MCU_CMD_SVC_UPDATE_CHECK, 0x3600u, &v, &st) &&
         report("mcu-svc-sec-unauth",
                st == 1 && v == MCU_SVC_ERR_AUTH &&
                    host_read(REG_G74_SEC_STATE) == 0x61053305u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x00010100u &&
                    host_read(REG_G74_SEC_LAST_REJECT) == 0x01000561u &&
                    host_read(REG_G74_SEC_LAST_REJECT_ARG) == 0x00003600u &&
                    host_read(REG_G74_SEC_LAST_FAULT) == 0x00016105u &&
                    host_read(REG_G74_SEC_DOMAIN_STATE) == svc_sec_dom0 &&
                    host_read(REG_MCU_EXT_BOOT_INFO) == svc_boot_info0 &&
                    host_read(REG_A2C_BOOT_UPDATE_ACCEPTED) == svc_boot_acc0 &&
                    host_read(REG_A2C_BOOT_UPDATE_REJECTED) == svc_boot_rej0 &&
                    host_read(REG_G74_PM_STATE) == 0x81041105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x00030300u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0u,
                host_read(REG_G74_SEC_DOMAIN_STATE),
                host_read(REG_G74_SEC_LAST_FAULT));
  all &= mcu_cmd(MCU_CMD_SVC_QUERY, svc_q(MCU_SVC_SEC, 9), &v, &st) &&
         report("mcu-svc-query-invalid",
                st == 1 && v == MCU_SVC_ERR_ARG &&
                    host_read(REG_G74_SEC_STATE) == 0x83013305u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x00020200u &&
                    host_read(REG_G74_SEC_LAST_REJECT) == 0x01000183u &&
                    host_read(REG_G74_SEC_LAST_REJECT_ARG) == 0x01090000u &&
                    host_read(REG_G74_SEC_LAST_FAULT) == 0x00018301u &&
                    host_read(REG_G74_PM_STATE) == 0x81041105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x00030300u,
                host_read(REG_G74_SEC_LAST_REJECT),
                host_read(REG_G74_SEC_COUNTERS));
  uint32_t qv = 0, qv2 = 0;
  all &= mcu_cmd(MCU_CMD_SVC_QUERY, svc_q(MCU_SVC_SEC,
                       MCU_SVC_QUERY_STATE), &qv, &st) && st == 0;
  all &= mcu_cmd(MCU_CMD_SVC_QUERY, svc_q(MCU_SVC_PM,
                       MCU_SVC_QUERY_COUNTERS), &qv2, &st) && st == 0;
  all &= report("mcu-svc-queries",
                qv == 0x83013305u && qv2 == 0x00030300u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x00020200u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x00030300u,
                qv, qv2);

  all &= mcu_cmd(MCU_CMD_SVC_AUTH, svc_ao(MCU_SVC_PM, 0x11), &v, &st) &&
         report("mcu-svc-auth-pm",
                st == 0 && v == 0 &&
                    host_read(REG_G74_PM_STATE) == 0x81001107u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x01030300u &&
                    host_read(REG_G74_PM_LAST_AUTH) == 0x00001100u &&
                    host_read(REG_G74_STATUS) == 0x37u,
                host_read(REG_G74_PM_STATE), host_read(REG_G74_STATUS));
  all &= mcu_cmd(MCU_CMD_PWR_CTL, 0x0303u, &v, &st) &&
         report("mcu-svc-pm-auth-ctl",
                st == 0 && v == 0x0303u &&
                    host_read(REG_MCU_EXT_IDLE_CTL) == 0x0303u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0x0303u &&
                    host_read(REG_G74_PM_STATE) == 0x50001105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x01030301u &&
                    host_read(REG_G74_PM_LAST_ACCEPT) == 0x00000050u &&
                    host_read(REG_G74_PM_LAST_ACCEPT_ARG) == 0x00000303u &&
                    host_read(REG_G74_SEC_STATE) == 0x83013305u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x00020200u,
                host_read(REG_G74_PM_STATE),
                host_read(REG_G74_PM_LAST_ACCEPT_ARG));
  all &= mcu_cmd(MCU_CMD_PWR_STATUS, 0u, &v, &st) &&
         report("mcu-svc-pm-oneshot",
                st == 1 && v == MCU_SVC_ERR_AUTH &&
                    host_read(REG_G74_PM_STATE) == 0x51051105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x01040401u &&
                    host_read(REG_G74_PM_LAST_REJECT) == 0x00000551u &&
                    host_read(REG_G74_PM_LAST_REJECT_ARG) == 0u &&
                    host_read(REG_G74_PM_LAST_FAULT) == 0x00005105u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0x0303u &&
                    host_read(REG_G74_SEC_STATE) == 0x83013305u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x00020200u,
                host_read(REG_G74_PM_COUNTERS),
                host_read(REG_G74_PM_LAST_FAULT));
  all &= mcu_cmd(MCU_CMD_SVC_AUTH, svc_ao(MCU_SVC_PM, 0x11), &v, &st) &&
         st == 0 && mcu_cmd(MCU_CMD_PWR_CTL, 0u, &v, &st) && st == 0 &&
         report("mcu-svc-pm-restore",
                v == 0 && host_read(REG_MCU_EXT_IDLE_CTL) == 0u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0u &&
                    host_read(REG_G74_PM_STATE) == 0x50001105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x02040402u &&
                    host_read(REG_G74_PM_LAST_ACCEPT_ARG) == 0u &&
                    host_read(REG_G74_SEC_STATE) == 0x83013305u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x00020200u,
                host_read(REG_G74_PM_COUNTERS),
                host_read(REG_G74_PM_DOMAIN_STATE));

  all &= mcu_cmd(MCU_CMD_SVC_AUTH, svc_ao(MCU_SVC_SEC, 0x33), &v, &st) &&
         report("mcu-svc-sec-auth",
                st == 0 &&
                    host_read(REG_G74_SEC_STATE) == 0x81003307u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x01020200u &&
                    host_read(REG_G74_SEC_LAST_AUTH) == 0x01003300u &&
                    host_read(REG_G74_STATUS) == 0x3Bu,
                host_read(REG_G74_SEC_STATE), host_read(REG_G74_STATUS));
  all &= mcu_cmd(MCU_CMD_SVC_BOOT_INFO, 0u, &v, &st) &&
         report("mcu-svc-sec-auth-info",
                st == 0 && v == host_read(REG_MCU_EXT_BOOT_INFO) &&
                    host_read(REG_G74_SEC_STATE) == 0x60003305u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x01020201u &&
                    host_read(REG_G74_SEC_LAST_ACCEPT) == 0x00010060u &&
                    host_read(REG_G74_SEC_LAST_ACCEPT_ARG) == 0u &&
                    host_read(REG_G74_SEC_DOMAIN_STATE) == svc_sec_dom0 &&
                    host_read(REG_G74_PM_STATE) == 0x50001105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x02040402u,
                v, host_read(REG_G74_SEC_LAST_ACCEPT));

  stage_begin();
  for (uint32_t i = 0; i < 16u; i++)
    put_word(0x2A00u + 4u * i, 0u);
  put_word(0x2A00u, 0x12345678u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SVC_AUTH, svc_ao(MCU_SVC_SEC, 0x33), &v, &st) &&
         st == 0 && mcu_cmd(MCU_CMD_SVC_UPDATE_CHECK, 0x2A00u, &v, &st) &&
         report("mcu-svc-sec-fail",
                st == 1 && ((v >> 8) & 0xffu) == MCU_UPD_BAD_MAGIC &&
                    host_read(REG_G74_SEC_STATE) == 0x61013305u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x02030301u &&
                    host_read(REG_G74_SEC_LAST_REJECT) == 0x01010161u &&
                    host_read(REG_G74_SEC_LAST_REJECT_ARG) == 0x00002A00u &&
                    host_read(REG_G74_SEC_LAST_FAULT) == 0x01016101u &&
                    ((host_read(REG_G74_SEC_DOMAIN_STATE) >> 16) & 0xffu) ==
                        MCU_UPD_BAD_MAGIC &&
                    (host_read(REG_G74_SEC_DOMAIN_STATE) & 0x00ffffffu) ==
                        (svc_sec_dom0 & 0x00ffffffu) &&
                    host_read(REG_G74_PM_STATE) == 0x50001105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x02040402u,
                v, host_read(REG_G74_SEC_LAST_FAULT));

  all &= mcu_cmd(MCU_CMD_SVC_RELEASE, svc_ao(MCU_SVC_PM, 0x22), &v, &st) &&
         report("mcu-svc-release-wrong",
                st == 1 && v == MCU_SVC_ERR_OWNER &&
                    host_read(REG_G74_PM_STATE) == 0x82041105u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x02050502u &&
                    host_read(REG_G74_PM_LAST_REJECT) == 0x00000482u &&
                    host_read(REG_G74_PM_LAST_REJECT_ARG) == 0x00220000u &&
                    host_read(REG_G74_PM_LAST_FAULT) == 0x00008204u &&
                    host_read(REG_G74_SEC_STATE) == 0x61013305u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0x02030301u,
                host_read(REG_G74_PM_STATE),
                host_read(REG_G74_PM_LAST_REJECT));
  all &= mcu_cmd(MCU_CMD_SVC_RELEASE, svc_ao(MCU_SVC_PM, 0x11), &v, &st) &&
         report("mcu-svc-release-pm",
                st == 0 && v == 0 &&
                    host_read(REG_G74_PM_STATE) == 0x82000004u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x02050502u &&
                    (host_read(REG_G74_STATUS) & 0x3u) == 0x02u &&
                    host_read(REG_G74_SEC_STATE) == 0x61013305u,
                host_read(REG_G74_PM_STATE), host_read(REG_G74_STATUS));
  all &= mcu_cmd(MCU_CMD_PWR_CTL, 0x0202u, &v, &st) &&
         report("mcu-svc-open-legacy",
                st == 0 && v == 0x0202u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0x0202u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x02050503u &&
                    host_read(REG_G74_PM_STATE) == 0x50000004u &&
                    host_read(REG_G74_SEC_STATE) == 0x61013305u,
                host_read(REG_G74_PM_DOMAIN_STATE),
                host_read(REG_G74_PM_COUNTERS));
  all &= mcu_cmd(MCU_CMD_PWR_CTL, 0u, &v, &st) && st == 0 &&
         report("mcu-svc-open-restore",
                v == 0 && host_read(REG_MCU_EXT_IDLE_CTL) == 0u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x02050504u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0u,
                host_read(REG_G74_PM_COUNTERS),
                host_read(REG_G74_PM_DOMAIN_STATE));

  const uint32_t svc_sec_dom1 = host_read(REG_G74_SEC_DOMAIN_STATE);
  all &= mcu_cmd(MCU_CMD_SVC_CLEAR, svc_ao(MCU_SVC_SEC, 0x33), &v, &st) &&
         report("mcu-svc-clear-sec",
                st == 0 && v == 0 &&
                    host_read(REG_G74_SEC_STATE) == 0x00003301u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0u &&
                    host_read(REG_G74_SEC_LAST_ACCEPT) == 0u &&
                    host_read(REG_G74_SEC_LAST_ACCEPT_ARG) == 0u &&
                    host_read(REG_G74_SEC_LAST_REJECT) == 0u &&
                    host_read(REG_G74_SEC_LAST_REJECT_ARG) == 0u &&
                    host_read(REG_G74_SEC_LAST_FAULT) == 0u &&
                    host_read(REG_G74_SEC_LAST_AUTH) == 0u &&
                    host_read(REG_G74_SEC_DOMAIN_STATE) == svc_sec_dom1 &&
                    host_read(REG_G74_PM_STATE) == 0x50000004u &&
                    host_read(REG_G74_PM_COUNTERS) == 0x02050504u &&
                    host_read(REG_G74_STATUS) == 0x12u,
                host_read(REG_G74_SEC_STATE), host_read(REG_G74_STATUS));
  all &= mcu_cmd(MCU_CMD_SVC_CLEAR, svc_ao(MCU_SVC_PM, 0), &v, &st) &&
         report("mcu-svc-clear-pm",
                st == 0 && v == 0 &&
                    host_read(REG_G74_PM_STATE) == 0u &&
                    host_read(REG_G74_PM_COUNTERS) == 0u &&
                    host_read(REG_G74_PM_LAST_ACCEPT) == 0u &&
                    host_read(REG_G74_PM_LAST_REJECT) == 0u &&
                    host_read(REG_G74_PM_LAST_FAULT) == 0u &&
                    host_read(REG_G74_PM_LAST_AUTH) == 0u &&
                    host_read(REG_G74_PM_DOMAIN_STATE) == 0u &&
                    host_read(REG_G74_SEC_STATE) == 0x00003301u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0u &&
                    host_read(REG_G74_STATUS) == 0x02u,
                host_read(REG_G74_PM_STATE), host_read(REG_G74_STATUS));

  all &= mcu_cmd(MCU_CMD_SVC_CLAIM, svc_ao(MCU_SVC_PM, 0x44), &v, &st) &&
         st == 0 && mcu_cmd(MCU_CMD_SVC_RELEASE, svc_ao(MCU_SVC_SEC, 0x33),
         &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SVC_CLAIM, svc_ao(MCU_SVC_SEC, 0x55), &v, &st) &&
         st == 0 &&
         report("mcu-svc-session-locked",
                host_read(REG_G74_STATUS) == 0x03u &&
                    host_read(REG_G74_PM_STATE) == 0x80004401u &&
                    host_read(REG_G74_SEC_STATE) == 0x80005501u,
                host_read(REG_G74_STATUS), host_read(REG_G74_SEC_STATE));
  const bool svc_reboot = mcu_reboot_fw();
  all &= report("mcu-svc-reset-clear",
                svc_reboot &&
                    host_read(REG_G74_CAP) == 0x0008A201u &&
                    host_read(REG_G74_STATUS) == 0u &&
                    host_read(REG_G74_PM_STATE) == 0u &&
                    host_read(REG_G74_PM_COUNTERS) == 0u &&
                    host_read(REG_G74_SEC_STATE) == 0u &&
                    host_read(REG_G74_SEC_COUNTERS) == 0u &&
                    host_read(REG_G74_SEC_LAST_FAULT) == 0u,
                host_read(REG_G74_STATUS), host_read(REG_G74_PM_STATE));
  all &= mcu_cmd(MCU_CMD_PWR_STATUS, 0u, &v, &st) &&
         report("mcu-svc-open-after-reset",
                st == 0 &&
                    host_read(REG_G74_PM_COUNTERS) == 0x00000001u &&
                    host_read(REG_G74_PM_STATE) == 0x51000000u &&
                    host_read(REG_G74_STATUS) == 0u,
                v, host_read(REG_G74_PM_COUNTERS));

  return all;
}

static bool run_mcu_a2d_test() {
  auto report = [](const char *name, bool ok, uint32_t value = 0,
                   uint32_t status = 0) {
    std::cerr << (ok ? "PASS " : "FAIL ") << name;
    if (opt.verbose || !ok)
      std::cerr << " (value=0x" << std::hex << value << " status=0x"
                << status << std::dec << ")";
    std::cerr << "\n";
    return ok;
  };
  bool all = true;
  uint32_t v = 0, st = 0;
  // ------------------------------------ A2d persisted queue state + CQ records
  // Completion records are written by firmware through the MCU aperture into
  // device memory; persisted queue slots live in MCU-surviving RTL registers
  // and are validated/restored at firmware boot.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 0u, &v, &st) && st == 0 && v == 0u;
  for (uint32_t q = 0u; q < 8u; q++)
    all &= mcu_cmd(MCU_CMD_SCHED_RESET, q, &v, &st) && st == 0;
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 2u, &v, &st) && st == 0 && v == 0u;
  host_write(REG_MCU_CTL, 1u | 0x8u);  // grant MCU CP ownership for real dispatch
  const uint32_t DQ_CFG = 0xA0000u;
  const uint32_t DQ_RING = 0xA1000u;
  const uint32_t DQ_RING_CP = 0xA2000u;
  const uint32_t DQ_DESC_CP = 0xA2100u;
  const uint32_t DQ_RING_GFX = 0xA2200u;
  const uint32_t DQ_RING_BAD = 0xA2400u;
  const uint32_t DQ_RING_LONG = 0xA2600u;
  const uint32_t DQ_DESC_LONG = 0xA2800u;
  const uint32_t DQ_RING_TS = 0xA2A00u;
  const uint32_t DQ_TS = 0xA2C00u;
  const uint32_t DQ_QD = 0xA3000u;
  auto dq_qd = [&](uint32_t q) { return DQ_QD + 0x40u * q; };
  auto dq_rec_ok = [&](uint32_t off, uint32_t qid, uint32_t eng,
                       uint32_t status, uint32_t flags, uint32_t seq,
                       uint32_t flo, uint32_t fhi, uint32_t head,
                       uint32_t payload) {
    const uint32_t b = DQ_RING + off;
    const uint32_t w1 = (qid & 0xffu) | ((eng & 3u) << 8) |
                        ((status & 0xffu) << 16) | ((flags & 0xffu) << 24);
    return get_word(b + 0u) == MCU_CQ_MAGIC &&
           get_word(b + 4u) == w1 &&
           get_word(b + 8u) == seq &&
           get_word(b + 12u) == flo &&
           get_word(b + 16u) == fhi &&
           get_word(b + 20u) == head &&
           get_word(b + 24u) == payload &&
           get_word(b + 28u) == 0u;
  };

  // Invalid completion-ring configs fail loudly without changing state.
  stage_begin();
  put_cq_cfg(DQ_CFG, DQ_RING + 0x10u, 0u, 0x400u, 32u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_CQ_CONFIG, DQ_CFG, &v, &st) &&
         report("mcu-a2d-cq-bad-addr",
                st == 1u && v == MCU_CQ_ERR_ADDR &&
                    host_read(REG_A2D_CQ_STATUS) == 2u &&
                    host_read(REG_A2D_CQ_FAULTS) == 1u &&
                    host_read(REG_A2D_CQ_LAST_FAULT) == MCU_CQ_ERR_ADDR,
                host_read(REG_A2D_CQ_LAST_FAULT), v);
  stage_begin();
  put_cq_cfg(DQ_CFG, DQ_RING, 0u, 0x30u, 32u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_CQ_CONFIG, DQ_CFG, &v, &st) &&
         report("mcu-a2d-cq-bad-size",
                st == 1u && v == MCU_CQ_ERR_SIZE &&
                    host_read(REG_A2D_CQ_FAULTS) == 2u &&
                    host_read(REG_A2D_CQ_LAST_FAULT) == MCU_CQ_ERR_SIZE,
                host_read(REG_A2D_CQ_LAST_FAULT), v);
  stage_begin();
  put_cq_cfg(DQ_CFG, DQ_RING, 0u, 0x100u, 48u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_CQ_CONFIG, DQ_CFG, &v, &st) &&
         report("mcu-a2d-cq-bad-entry",
                st == 1u && v == MCU_CQ_ERR_ENTRY &&
                    host_read(REG_A2D_CQ_FAULTS) == 3u &&
                    host_read(REG_A2D_CQ_LAST_FAULT) == MCU_CQ_ERR_ENTRY,
                host_read(REG_A2D_CQ_LAST_FAULT), v);
  stage_begin();
  put_cq_cfg(DQ_CFG, DQ_RING, 0u, 0x400u, 32u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_CQ_CONFIG, DQ_CFG, &v, &st) &&
         report("mcu-a2d-cq-config",
                st == 0 && v == 0u &&
                    host_read(REG_A2D_CQ_BASE_LO) == DQ_RING &&
                    host_read(REG_A2D_CQ_BASE_HI) == 0u &&
                    host_read(REG_A2D_CQ_SIZE) == 0x400u &&
                    host_read(REG_A2D_CQ_ENTRY_SIZE) == 32u &&
                    host_read(REG_A2D_CQ_STATUS) == 1u &&
                    host_read(REG_A2D_CQ_TAIL) == 0u &&
                    host_read(REG_A2D_CQ_COUNT) == 0u &&
                    host_read(REG_A2D_CQ_SEQ) == 0u &&
                    host_read(REG_A2D_CQ_FAULTS) == 3u &&
                    host_read(REG_A2D_CQ_LAST_FAULT) == 0u,
                host_read(REG_A2D_CQ_STATUS), v);

  // Queue 0 (compute class): real DISPATCH kernel -> completion record 0.
  stage_begin();
  stage_dispatch_kernel();
  put_dispatch_desc(DQ_DESC_CP, 0u, 0u, 1u, 32u);
  put_dispatch_fence_ring(DQ_RING_CP, DQ_DESC_CP, 0x701u);
  put_queue_desc(dq_qd(0u), 0u, DQ_RING_CP, 0x100u, 0x20u, 0x701u,
                 2u, 0u, 0xA1u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, dq_qd(0u), &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xfu, 0x5u, 1000000u,
                  "a2d q0 complete");
  bool dq_q0_out = true;
  for (int i = 0; i < 32; i++)
    if (get_word(0x1200u + 4u * (uint32_t)i) !=
        100u + 2u * (uint32_t)i)
      dq_q0_out = false;
  all &= report("mcu-a2d-q0-complete",
                dq_q0_out &&
                    host_read(REG_A2D_CQ_TAIL) == 0x20u &&
                    host_read(REG_A2D_CQ_COUNT) == 1u &&
                    host_read(REG_A2D_CQ_SEQ) == 1u &&
                    host_read(REG_A2D_CQ_LAST_RECORD) == 0x00000200u,
                host_read(REG_A2D_CQ_LAST_RECORD),
                host_read(REG_A2D_CQ_COUNT));
  all &= report("mcu-a2d-cq-record-complete",
                dq_rec_ok(0u, 0u, 2u, MCU_CQ_STATUS_COMPLETE, 0u, 0u,
                          0x701u, 0u, 0x20u, 0u),
                get_word(DQ_RING + 4u), get_word(DQ_RING));

  // Reset the DONE queue: emits a reset record with the old state payload.
  all &= mcu_cmd(MCU_CMD_SCHED_RESET, 0u, &v, &st) && st == 0 &&
         report("mcu-a2d-cq-record-reset",
                (host_read(REG_MCU_SCHED_QSTATE) & 0xfu) == 0u &&
                    host_read(REG_A2D_CQ_TAIL) == 0x40u &&
                    host_read(REG_A2D_CQ_COUNT) == 2u &&
                    host_read(REG_A2D_CQ_SEQ) == 2u &&
                    dq_rec_ok(0x20u, 0u, 2u, MCU_CQ_STATUS_RESET,
                              MCU_CQ_FLAG_RESET, 1u, 0x701u, 0u, 0x20u, 5u),
                get_word(DQ_RING + 0x24u), host_read(REG_A2D_CQ_SEQ));

  // Queue 3 (bad ring command) faults -> completion fault record 2.
  stage_begin();
  put_word(DQ_RING_BAD + 0u, 0xEEu);
  put_word(DQ_RING_BAD + 4u, 0u);
  put_word(DQ_RING_BAD + 8u, 0u);
  put_word(DQ_RING_BAD + 12u, 0u);
  put_queue_desc(dq_qd(3u), 3u, DQ_RING_BAD, 0x100u, 0x10u, 0x703u,
                 2u, 0u, 0xA3u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_SHARED);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, dq_qd(3u), &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 3u, &v, &st) && st == 0;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xf000u, 0x6000u, 1000000u,
                  "a2d q3 fault");
  all &= report("mcu-a2d-cq-record-fault",
                host_read(REG_A2D_CQ_TAIL) == 0x60u &&
                    host_read(REG_A2D_CQ_COUNT) == 3u &&
                    host_read(REG_A2D_CQ_SEQ) == 3u &&
                    host_read(REG_A2D_CQ_LAST_RECORD) == 0x01020003u &&
                    dq_rec_ok(0x40u, 3u, 0u, MCU_CQ_STATUS_FAULT,
                              MCU_CQ_FLAG_FAULT, 2u, 0x703u, 0u, 0u, 0x40u),
                get_word(DQ_RING + 0x44u), host_read(REG_A2D_CQ_SEQ));

  // Queue 2 (compute class): real 128-WG grid preempted at a WG boundary and
  // resumed -> preemption record 3 followed by completion record 4.
  stage_begin();
  stage_preempt_grid_kernel();
  put_dispatch_desc(DQ_DESC_LONG, 0x8000u, 0u, 128u, 32u);
  put_dispatch_fence_ring(DQ_RING_LONG, DQ_DESC_LONG, 0x704u);
  put_queue_desc(dq_qd(2u), 2u, DQ_RING_LONG, 0x100u, 0x20u, 0x704u,
                 2u, 0u, 0xA4u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, dq_qd(2u), &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 2u, &v, &st) && st == 0;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xf00u, 0x300u, 1000000u,
                  "a2d q2 running");
  uint32_t dq_q2st = 0;
  all &= sched_query_cmd(2u, MCU_QUEUE_QUERY_STATUS, &dq_q2st, &st);
  const uint32_t dq_q2_ctx = (dq_q2st >> 4) & 0xfu;
  uint32_t dq_wgp = 0u;
  if (dq_q2_ctx < 4u) {
    host_write(REG_CP_CTX_SEL, dq_q2_ctx);
    for (int i = 0; i < 20000; i++) {
      step();
      dq_wgp = host_read(REG_CP_CTX_WG_PROGRESS);
      if (dq_wgp >= 2u)
        break;
    }
  }
  all &= mcu_cmd(MCU_CMD_SCHED_PREEMPT, 2u, &v, &st) && st == 0;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xf00u, 0x400u, 1000000u,
                  "a2d q2 paused");
  const uint32_t dq_pre_rec = get_word(DQ_RING + 0x60u + 24u);
  all &= report("mcu-a2d-cq-record-preempt",
                dq_wgp >= 2u && dq_wgp < 128u &&
                    host_read(REG_A2D_CQ_TAIL) == 0x80u &&
                    host_read(REG_A2D_CQ_COUNT) == 4u &&
                    host_read(REG_A2D_CQ_SEQ) == 4u &&
                    dq_rec_ok(0x60u, 2u, 2u, MCU_CQ_STATUS_PREEMPT,
                              MCU_CQ_FLAG_PREEMPT, 3u, 0x704u, 0u, 0u,
                              dq_pre_rec) &&
                    (dq_pre_rec & 0xffu) != 0u &&
                    (dq_pre_rec & 0xffu) < 128u &&
                    ((dq_pre_rec >> 8) & 0x1u) != 0u,
                dq_pre_rec, get_word(DQ_RING + 0x60u + 4u));
  all &= mcu_cmd(MCU_CMD_SCHED_RESUME, 2u, &v, &st) && st == 0;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xf00u, 0x500u, 1000000u,
                  "a2d q2 resumed");
  bool dq_q2_out = true;
  for (uint32_t wg = 0; wg < 128u; wg++)
    for (uint32_t lane = 0; lane < 32u; lane++)
      if (get_word(0x10000u + 4u * (wg * 32u + lane)) != wg * 69u + lane)
        dq_q2_out = false;
  all &= report("mcu-a2d-cq-record-resumed",
                dq_q2_out &&
                    host_read(REG_A2D_CQ_TAIL) == 0xA0u &&
                    host_read(REG_A2D_CQ_COUNT) == 5u &&
                    host_read(REG_A2D_CQ_SEQ) == 5u &&
                    host_read(REG_A2D_CQ_LAST_RECORD) == 0x00000202u &&
                    dq_rec_ok(0x80u, 2u, 2u, MCU_CQ_STATUS_COMPLETE, 0u,
                              4u, 0x704u, 0u, 0x20u, 0u),
                host_read(REG_A2D_CQ_LAST_RECORD), host_read(REG_A2D_CQ_SEQ));

  // Persisted descriptors survive MCU reset: q4 READY (not armed while the
  // scheduler is disabled), q5 CONFIGURED with VM root, q2 DONE, q3 FAULT.
  all &= mcu_cmd(MCU_CMD_SCHED_MODE, 0u, &v, &st) && st == 0 && v == 0u;
  stage_begin();
  put_timestamp_fence_ring(DQ_RING_TS, DQ_TS, 0x705u);
  put_word(DQ_TS, 0u);
  put_queue_desc(dq_qd(4u), 4u, DQ_RING_TS, 0x100u, 0x20u, 0x705u,
                 2u, 0u, 0xB4u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  put_queue_desc(dq_qd(5u), 5u, DQ_RING_GFX, 0x100u, 0x20u, 0x706u,
                 1u, MCU_QUEUE_FLAG_PT_ENABLE, 0xB5u, 0x12345000u,
                 0x80001000u, 0x5Au, MCU_QUEUE_ENGINE_GRAPHICS);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, dq_qd(4u), &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 4u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_CONFIG, dq_qd(5u), &v, &st) && st == 0;
  host_write(REG_A2D_QDESC_SEL, 4u);
  const uint32_t dq_m4_pre = host_read(REG_A2D_QDESC_META);
  host_write(REG_A2D_QDESC_SEL, 5u);
  const uint32_t dq_m5_pre = host_read(REG_A2D_QDESC_META);
  all &= report("mcu-a2d-persist-valid",
                host_read(REG_A2D_PERSIST_VALID) == 0x3Cu &&
                    host_read(REG_A2D_PERSIST_GSTATE) == 0u &&
                    (host_read(REG_A2D_PERSIST_WIPE_COUNT) == 0u),
                host_read(REG_A2D_PERSIST_VALID),
                host_read(REG_A2D_PERSIST_WIPE_COUNT));
  const bool dq_reboot = mcu_reboot_fw();
  all &= report("mcu-a2d-persist-reboot",
                dq_reboot &&
                    (host_read(REG_MCU_STATUS) & MCU_STATUS_TRAP) == 0u);
  all &= report("mcu-a2d-persist-restore",
                host_read(REG_A2D_PERSIST_VALID) == 0x3Cu &&
                    host_read(REG_A2D_PERSIST_RESTORED) == 4u &&
                    host_read(REG_A2D_PERSIST_RESTORE_FAULTS) == 0u &&
                    host_read(REG_A2D_PERSIST_LAST_FAULT) == 0u &&
                    host_read(REG_A2D_PERSIST_GSTATE) == 0u &&
                    host_read(REG_MCU_SCHED_QSTATE) == 0x00126500u,
                host_read(REG_A2D_PERSIST_RESTORED),
                host_read(REG_MCU_SCHED_QSTATE));
  host_write(REG_A2D_QDESC_SEL, 4u);
  all &= report("mcu-a2d-persist-ready-queue",
                host_read(REG_A2D_QDESC_META) == dq_m4_pre &&
                    (host_read(REG_A2D_QDESC_META) & 0xfu) ==
                        MCU_QUEUE_READY &&
                    (host_read(REG_A2D_QDESC_META) & MCU_PERSIST_META_VALID) != 0u &&
                    host_read(REG_A2D_QDESC_BASE_LO) == DQ_RING_TS &&
                    host_read(REG_A2D_QDESC_SIZE) == 0x100u &&
                    host_read(REG_A2D_QDESC_TAIL) == 0x20u &&
                    host_read(REG_A2D_QDESC_FENCE_LO) == 0x705u,
                host_read(REG_A2D_QDESC_META), host_read(REG_A2D_QDESC_BASE_LO));
  host_write(REG_A2D_QDESC_SEL, 5u);
  all &= report("mcu-a2d-persist-vm-queue",
                host_read(REG_A2D_QDESC_META) == dq_m5_pre &&
                    (host_read(REG_A2D_QDESC_META) & 0xfu) ==
                        MCU_QUEUE_CONFIGURED &&
                    host_read(REG_A2D_QDESC_SATP_LO) == 0x12345000u &&
                    host_read(REG_A2D_QDESC_SATP_HI) == 0x80001000u &&
                    ((host_read(REG_A2D_QDESC_META) >> 20) & 0xffu) == 0x5Au &&
                    ((host_read(REG_A2D_QDESC_META) >> 17) & 3u) ==
                        MCU_QUEUE_ENGINE_GRAPHICS,
                host_read(REG_A2D_QDESC_META), host_read(REG_A2D_QDESC_SATP_HI));
  host_write(REG_A2D_QDESC_SEL, 3u);
  all &= report("mcu-a2d-persist-fault-queue",
                (host_read(REG_A2D_QDESC_META) & 0xfu) == MCU_QUEUE_FAULT &&
                    (host_read(REG_A2D_QDESC_AUX) & 0xffu) == 0x40u,
                host_read(REG_A2D_QDESC_META), host_read(REG_A2D_QDESC_AUX));

  // Re-arm the restored READY queue after reset: re-enable CP ownership,
  // configure a fresh completion ring, enable the scheduler; q4 executes the
  // restored timestamp+fence ring and writes completion record 0.
  host_write(REG_MCU_CTL, 1u | 0x8u);
  stage_begin();
  put_cq_cfg(DQ_CFG, DQ_RING, 0u, 0x400u, 32u);
  stage_end();
  all &= mcu_cmd(MCU_CMD_CQ_CONFIG, DQ_CFG, &v, &st) && st == 0 && v == 0u &&
         mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0x000f0000u, 0x00050000u,
                  1000000u, "a2d rearmed q4 done");
  all &= report("mcu-a2d-rearm-done",
                get_word(DQ_TS) != 0u &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0x00ff0000u) ==
                        0x00150000u &&
                    host_read(REG_A2D_CQ_TAIL) == 0x20u &&
                    host_read(REG_A2D_CQ_COUNT) == 1u &&
                    host_read(REG_A2D_CQ_SEQ) == 1u &&
                    host_read(REG_A2D_CQ_LAST_RECORD) == 0x00000204u &&
                    dq_rec_ok(0u, 4u, 2u, MCU_CQ_STATUS_COMPLETE, 0u, 0u,
                              0x705u, 0u, 0x20u, 0u),
                get_word(DQ_TS), host_read(REG_A2D_CQ_LAST_RECORD));

  // Explicit persistence wipe (firmware command) clears queue table and slots.
  const uint32_t dq_wipe0 = host_read(REG_A2D_PERSIST_WIPE_COUNT);
  all &= mcu_cmd(MCU_CMD_SCHED_PERSIST, 1u, &v, &st) &&
         report("mcu-a2d-persist-wipe",
                st == 0 && v == 0u &&
                    host_read(REG_A2D_PERSIST_VALID) == 0u &&
                    host_read(REG_A2D_PERSIST_WIPE_COUNT) == dq_wipe0 + 1u &&
                    host_read(REG_A2D_PERSIST_GSTATE) == 0u &&
                    host_read(REG_MCU_SCHED_QSTATE) == 0u,
                host_read(REG_A2D_PERSIST_VALID),
                host_read(REG_A2D_PERSIST_WIPE_COUNT));

  // Host/MMIO persist wipe pulse clears persisted slots directly.
  stage_begin();
  put_queue_desc(dq_qd(6u), 6u, DQ_RING_TS, 0x100u, 0x20u, 0x707u,
                 1u, 0u, 0xB6u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_SHARED);
  stage_end();
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, dq_qd(6u), &v, &st) && st == 0;
  const bool dq_pre_host_wipe =
      (host_read(REG_A2D_PERSIST_VALID) & (1u << 6)) != 0u;
  const uint32_t dq_wipe1 = host_read(REG_A2D_PERSIST_WIPE_COUNT);
  host_write(REG_A2D_PERSIST_CTL, 1u);
  all &= report("mcu-a2d-host-wipe",
                dq_pre_host_wipe &&
                    (host_read(REG_A2D_PERSIST_VALID) & (1u << 6)) == 0u &&
                    host_read(REG_A2D_PERSIST_WIPE_COUNT) == dq_wipe1 + 1u &&
                    host_read(REG_A2D_PERSIST_VALID) == 0u,
                host_read(REG_A2D_PERSIST_VALID),
                host_read(REG_A2D_PERSIST_WIPE_COUNT));
  const bool dq_wr_reboot = mcu_reboot_fw();
  host_write(REG_A2D_QDESC_SEL, 6u);
  all &= report("mcu-a2d-wipe-reboot",
                dq_wr_reboot &&
                    host_read(REG_A2D_PERSIST_VALID) == 0u &&
                    host_read(REG_A2D_PERSIST_RESTORED) == 0u &&
                    host_read(REG_A2D_PERSIST_RESTORE_FAULTS) == 0u &&
                    host_read(REG_MCU_SCHED_QSTATE) == 0u &&
                    host_read(REG_A2D_QDESC_META) == 0u,
                host_read(REG_A2D_PERSIST_RESTORED),
                host_read(REG_A2D_PERSIST_VALID));

  // In-flight queue at MCU reset cannot resume safely: boot restore must mark
  // it FAULT with QFaultRestore, count a restore fault, and keep the faulted
  // slot persisted for host inspection.
  stage_begin();
  stage_preempt_grid_kernel();
  put_dispatch_desc(DQ_DESC_LONG, 0x8000u, 0u, 32u, 32u);
  put_dispatch_fence_ring(DQ_RING_LONG, DQ_DESC_LONG, 0x708u);
  put_queue_desc(dq_qd(0u), 0u, DQ_RING_LONG, 0x100u, 0x20u, 0x708u,
                 2u, 0u, 0xC0u, 0u, 0u, 0u, MCU_QUEUE_ENGINE_COMPUTE);
  stage_end();
  host_write(REG_MCU_CTL, 1u | 0x8u);
  all &= mcu_cmd(MCU_CMD_SCHED_CONFIG, dq_qd(0u), &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_DOORBELL, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_MODE, 1u, &v, &st) && st == 0 && v == 1u;
  all &= mcu_wait(REG_MCU_SCHED_QSTATE, 0xfu, 0x3u, 1000000u,
                  "a2d inflight running");
  const bool dq_inf_reboot = mcu_reboot_fw();
  all &= report("mcu-a2d-inflight-reboot",
                dq_inf_reboot &&
                    (host_read(REG_MCU_STATUS) & MCU_STATUS_TRAP) == 0u);
  all &= report("mcu-a2d-inflight-fault",
                host_read(REG_A2D_PERSIST_VALID) == 0x1u &&
                    host_read(REG_A2D_PERSIST_RESTORED) == 0u &&
                    host_read(REG_A2D_PERSIST_RESTORE_FAULTS) == 1u &&
                    host_read(REG_A2D_PERSIST_LAST_FAULT) ==
                        (MCU_PERSIST_F_INFLIGHT | (3u << 16)) &&
                    host_read(REG_A2D_PERSIST_GSTATE) == 1u &&
                    (host_read(REG_MCU_SCHED_QSTATE) & 0xfu) ==
                        MCU_QUEUE_FAULT,
                host_read(REG_A2D_PERSIST_LAST_FAULT),
                host_read(REG_A2D_PERSIST_RESTORE_FAULTS));
  host_write(REG_A2D_QDESC_SEL, 0u);
  all &= report("mcu-a2d-inflight-meta",
                (host_read(REG_A2D_QDESC_META) & 0xfu) == MCU_QUEUE_FAULT &&
                    (host_read(REG_A2D_QDESC_META) & MCU_PERSIST_META_VALID) != 0u &&
                    (host_read(REG_A2D_QDESC_AUX) & 0xffu) ==
                        MCU_QUEUE_FAULT_RESTORE,
                host_read(REG_A2D_QDESC_META), host_read(REG_A2D_QDESC_AUX));
  uint32_t dq_q0st = 0u;
  all &= sched_query_cmd(0u, MCU_QUEUE_QUERY_STATUS, &dq_q0st, &st) &&
         report("mcu-a2d-inflight-query",
                st == 0 &&
                    (dq_q0st & 0xfu) == MCU_QUEUE_FAULT &&
                    ((dq_q0st >> 12) & 0xffu) == MCU_QUEUE_FAULT_RESTORE,
                dq_q0st, st);
  all &= mcu_cmd(MCU_CMD_SCHED_RESET, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_SCHED_MODE, 0u, &v, &st) && st == 0 &&
         mcu_cmd(MCU_CMD_PING, 0xa2d0a2d0u, &v, &st) &&
         report("mcu-a2d-final-ping",
                st == 0 && v == 0xa2d0a2d0u, v, st);

  return all;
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

// A3b: the external memory port is a small pipelined response queue. A request
// accepted at an edge produces its response entry immediately after that edge
// (the same one-cycle request-to-response timing as the old single register),
// and multiple accepted requests can be outstanding concurrently. Responses
// are returned in request order with the request's 4-bit id preserved, so the
// cache's pending table can route them to the right in-flight transaction.
struct MemRespEntry {
  uint32_t data[16] = {0};
  uint32_t id = 0;
  int timer = 0;
};
static constexpr size_t MEM_RESP_DEPTH = 32;
static std::deque<MemRespEntry> memRespQ;
static Slave s2;

static void step() {
  const bool frontReady =
      !memRespQ.empty() && memRespQ.front().timer == 0;
  dut->io_mem_req_ready = memRespQ.size() < MEM_RESP_DEPTH ? 1 : 0;
  dut->io_mem2_req_ready = s2.valid ? 0 : 1;
  dut->io_mem_resp_valid = frontReady ? 1 : 0;
  dut->io_mem2_resp_valid = s2.valid ? 1 : 0;
  if (!memRespQ.empty()) {
    for (int i = 0; i < 16; i++)
      dut->io_mem_resp_bits_data[i] = memRespQ.front().data[i];
    dut->io_mem_resp_bits_id = memRespQ.front().id;
    dut->io_mem_resp_bits_sectorMask = 3;
  } else {
    dut->io_mem_resp_bits_id = 0;
    dut->io_mem_resp_bits_sectorMask = 3;
  }
  if (s2.valid) {
    for (int i = 0; i < 16; i++) dut->io_mem2_resp_bits_data[i] = s2.data[i];
    dut->io_mem2_resp_bits_id = 0;
    dut->io_mem2_resp_bits_sectorMask = 3;
  }
  dut->eval();

  const bool rf1 = dut->io_mem_req_valid && dut->io_mem_req_ready;
  const bool rf2 = dut->io_mem2_req_valid && dut->io_mem2_req_ready;
  const bool pf1 = frontReady && dut->io_mem_resp_ready;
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
  const uint64_t aop1 = dut->io_mem_req_bits_atomicData;
  const uint64_t aop2 = dut->io_mem2_req_bits_atomicData;
  const uint64_t acmp1 = dut->io_mem_req_bits_atomicCmp;
  const uint64_t acmp2 = dut->io_mem2_req_bits_atomicCmp;
  const bool asgn1 = dut->io_mem_req_bits_atomicSigned;
  const bool asgn2 = dut->io_mem2_req_bits_atomicSigned;
  const uint32_t id1 = dut->io_mem_req_bits_id;
  const uint32_t id2 = dut->io_mem2_req_bits_id;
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
                    uint32_t *data, uint32_t *out, bool atomic, uint32_t atop,
                    uint32_t asz, uint64_t aoperand, uint64_t acmp,
                    bool asgn) {
    if (!fire) return;
    memset(out, 0, 16 * sizeof(uint32_t));
    if (atomic) {
      // 32-bit or aligned 64-bit RMW in the backing store (the 64-bit form
      // covers all eight selectors; MIN/MAX signedness comes from the request
      // sideband).  The old value is returned in the low 32/64 bits of the
      // 512-bit response.
      if (asz == 2) {
        const uint32_t oldv = get_word(addr);
        const uint32_t newv = atomic_rmw(atop, oldv,
                                         static_cast<uint32_t>(aoperand),
                                         static_cast<uint32_t>(acmp), asgn);
        mem_put_word(addr, newv);
        out[0] = oldv;
      } else if (asz == 3) {
        if (addr & 7ull) {
          fprintf(stderr, "[mem] misaligned 64-bit atomic @0x%llx\n",
                  (unsigned long long)addr);
          return;
        }
        const uint64_t oldv =
            static_cast<uint64_t>(get_word(addr)) |
            (static_cast<uint64_t>(get_word(addr + 4)) << 32);
        uint64_t newv = oldv;
        const bool sgn = asgn;
        switch (atop) {
          case 0: newv = oldv + aoperand; break;                  // ADD
          case 1:                                                 // MIN
            newv = sgn ? static_cast<uint64_t>(std::min(
                             static_cast<int64_t>(oldv),
                             static_cast<int64_t>(aoperand)))
                       : std::min(oldv, aoperand);
            break;
          case 2:                                                 // MAX
            newv = sgn ? static_cast<uint64_t>(std::max(
                             static_cast<int64_t>(oldv),
                             static_cast<int64_t>(aoperand)))
                       : std::max(oldv, aoperand);
            break;
          case 3: newv = oldv & aoperand; break;                  // AND
          case 4: newv = oldv | aoperand; break;                  // OR
          case 5: newv = oldv ^ aoperand; break;                  // XOR
          case 6: newv = aoperand; break;                         // EXCH
          case 7: newv = oldv == acmp ? aoperand : oldv; break;   // CAS
          default:
            fprintf(stderr, "[mem] unsupported 64-bit atomic op %u @0x%llx\n",
                    atop, (unsigned long long)addr);
            break;
        }
        mem_put_word(addr, static_cast<uint32_t>(newv));
        mem_put_word(addr + 4, static_cast<uint32_t>(newv >> 32));
        out[0] = static_cast<uint32_t>(oldv);
        out[1] = static_cast<uint32_t>(oldv >> 32);
      } else {
        fprintf(stderr, "[mem] unsupported atomic size %u @0x%llx (old value 0 returned)\n",
                asz, (unsigned long long)addr);
        return;
      }
    } else if (write) {
      for (int i = 0; i < 64; i++)
        if (strb & (1ull << i))
          mem[(addr + i) % MEM_BYTES] = (data[i / 4] >> (8 * (i % 4))) & 0xff;
    } else {
      for (int i = 0; i < 16; i++) out[i] = get_word(addr + 4 * i);
    }
  };
  if (rf1) {
    MemRespEntry e;
    e.id = id1;
    e.timer = (int)std::max(1u, opt.mem_latency);
    do_req(true, w1, a1, st1, d1, e.data, at1, atop1, asz1, aop1, acmp1,
           asgn1);
    memRespQ.push_back(e);
  }
  if (rf2) {
    memset(s2.data, 0, sizeof(s2.data));
    do_req(true, w2, a2, st2, d2, s2.data, at2, atop2, asz2, aop2, acmp2,
           asgn2);
    (void)id2;
    s2.valid = true;
  }
  if (pf1) memRespQ.pop_front();
  if (pf2) s2.valid = false;
  for (auto &e : memRespQ) {
    if (e.timer > 0) e.timer--;
  }

  const bool frontReadyNow =
      !memRespQ.empty() && memRespQ.front().timer == 0;
  dut->io_mem_resp_valid = frontReadyNow ? 1 : 0;
  dut->io_mem2_resp_valid = s2.valid ? 1 : 0;
  if (!memRespQ.empty()) {
    for (int i = 0; i < 16; i++)
      dut->io_mem_resp_bits_data[i] = memRespQ.front().data[i];
    dut->io_mem_resp_bits_id = memRespQ.front().id;
    dut->io_mem_resp_bits_sectorMask = 3;
  } else {
    dut->io_mem_resp_bits_id = 0;
    dut->io_mem_resp_bits_sectorMask = 3;
  }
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
    fprintf(stderr, "  rop: status=0x%x passed=%u fault=%u cleared=%u lines=%u\n",
            host_read(REG_ROP_STATUS), host_read(REG_ROP_PASSED), host_read(REG_ROP_FAULT),
            host_read(REG_ROP_CLEARED), host_read(REG_ROP_CLEAR_LINES));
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

// 3-D host launch: program the per-axis shape registers directly. The
// 1-D-only `L` script command above keeps its exact legacy register writes.
static void launch_kernel3(uint32_t code, uint32_t gx, uint32_t gy,
                           uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz,
                           uint32_t cconst, uint32_t entry) {
  host_write(0x10, code);
  host_write(0x14, cconst);
  host_write(REG_GRID_X, gx);
  host_write(REG_GRID_Y, gy);
  host_write(REG_GRID_Z, gz);
  host_write(REG_BLOCK_X, bx);
  host_write(REG_BLOCK_Y, by);
  host_write(REG_BLOCK_Z, bz);
  host_write(0x20, entry);
  host_write(0x0c, 0x3);
}

static void parse_launch_dims(const std::string &text, uint32_t *dims) {
  std::stringstream ss(text);
  std::string item;
  int i = 0;
  while (i < 3 && std::getline(ss, item, ','))
    dims[i++] = (uint32_t)std::strtoul(item.c_str(), nullptr, 0);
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
    } else if (cmd == "MB") {
      // MCU mailbox command from a directed script: MB <op> <arg> [maxCycles]
      std::string ops, args, cs;
      if (!(ss >> ops >> args)) { fprintf(stderr, "script %d: bad MB\n", lineno); return false; }
      uint64_t limit = max_cycles;
      if (ss >> cs) limit = std::strtoull(cs.c_str(), nullptr, 0);
      uint32_t out = 0, st = 0;
      const uint8_t op = (uint8_t)std::strtoul(ops.c_str(), nullptr, 0);
      const uint32_t arg = (uint32_t)std::strtoul(args.c_str(), nullptr, 0);
      if (!mcu_cmd(op, arg, &out, &st, limit)) return false;
      fprintf(stderr, "script: mcu op=0x%x arg=0x%x reply=0x%x status=0x%x\n",
              (unsigned)op, arg, out, st);
    } else if (cmd == "DB") {
      // Host/user doorbell MMIO: DB <queue bitmask> <engine class> <owner>
      std::string qs, es, os;
      if (!(ss >> qs >> es >> os)) { fprintf(stderr, "script %d: bad DB\n", lineno); return false; }
      const uint32_t qmask = (uint32_t)std::strtoul(qs.c_str(), nullptr, 0) & 0xffu;
      const uint32_t eng = (uint32_t)std::strtoul(es.c_str(), nullptr, 0) & 0x3u;
      const uint32_t own = (uint32_t)std::strtoul(os.c_str(), nullptr, 0) & 0xffu;
      host_write(REG_A2B_DOORBELL_RING, qmask | (eng << 8) | (own << 16));
      fprintf(stderr, "script: doorbell qmask=0x%x engine=%u owner=0x%x\n",
              qmask, eng, own);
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
    } else if (cmd == "LA") {
      // Launch a kernel asynchronously; the script can drive other host
      // actions while the grid runs and wait later with a status condition.
      std::string c, g, b, k, e;
      if (!(ss >> c >> g >> b >> k >> e)) { fprintf(stderr, "script %d: bad LA\n", lineno); return false; }
      launch_kernel(std::strtoul(c.c_str(), nullptr, 0), std::strtoul(g.c_str(), nullptr, 0),
                    std::strtoul(b.c_str(), nullptr, 0), std::strtoul(k.c_str(), nullptr, 0),
                    std::strtoul(e.c_str(), nullptr, 0));
    } else if (cmd == "L3") {
      std::string c, gx, gy, gz, bx, by, bz, k, e;
      if (!(ss >> c >> gx >> gy >> gz >> bx >> by >> bz >> k >> e)) {
        fprintf(stderr, "script %d: bad L3\n", lineno);
        return false;
      }
      launch_kernel3(std::strtoul(c.c_str(), nullptr, 0),
                     std::strtoul(gx.c_str(), nullptr, 0),
                     std::strtoul(gy.c_str(), nullptr, 0),
                     std::strtoul(gz.c_str(), nullptr, 0),
                     std::strtoul(bx.c_str(), nullptr, 0),
                     std::strtoul(by.c_str(), nullptr, 0),
                     std::strtoul(bz.c_str(), nullptr, 0),
                     std::strtoul(k.c_str(), nullptr, 0),
                     std::strtoul(e.c_str(), nullptr, 0));
      uint64_t t0 = cycle_count;
      if (!wait_status(0x08, 0x2, 0x4, t0, max_cycles, "kernel")) return false;
      fprintf(stderr, "script: kernel done in %llu cycles\n",
              (unsigned long long)(cycle_count - t0));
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
    } else if (cmd == "A") {
      // G6.1 assemble + raster job:
      // <inBase> <vcount> <inStride> <triBase> <triCountAddr> <tvBase>
      // <vpX> <vpY> <vpW> <vpH> <dMin> <dMax> <cull> <frontCcw> <provoking>
      // <guard> <payloadOff> <fragBase> <fragCountAddr> <width> <height>
      // Viewport/depth values are signed 16.16 fixed point.
      // Optional tails: scissor, attribute/second-attribute offsets + mode +
      // sample count + derivative flag, then the P topology block.
      std::string ib, vc, is, tb, tc, tv, vx, vy, vw, vh, dmin, dmax, cull,
          fccw, prov, guard, poff, fb, ca, w, h;
      if (!(ss >> ib >> vc >> is >> tb >> tc >> tv >> vx >> vy >> vw >> vh >>
            dmin >> dmax >> cull >> fccw >> prov >> guard >> poff >> fb >> ca >>
            w >> h)) {
        fprintf(stderr, "script %d: bad A\n", lineno);
        return false;
      }
      auto s32 = [](const std::string& s) {
        return (uint32_t)std::strtol(s.c_str(), nullptr, 0);
      };
      std::string scx, scy, scw, sch;
      if (ss >> scx) {
        if (!(ss >> scy >> scw >> sch)) {
          fprintf(stderr, "script %d: bad A scissor\n", lineno);
          return false;
        }
        host_write(REG_RASTER_SCISSOR_X,
                   (uint32_t)std::strtol(scx.c_str(), nullptr, 0));
        host_write(REG_RASTER_SCISSOR_Y,
                   (uint32_t)std::strtol(scy.c_str(), nullptr, 0));
        host_write(REG_RASTER_SCISSOR_W,
                   (uint32_t)std::strtoul(scw.c_str(), nullptr, 0));
        host_write(REG_RASTER_SCISSOR_H,
                   (uint32_t)std::strtoul(sch.c_str(), nullptr, 0));
      } else {
        host_write(REG_RASTER_SCISSOR_X, 0);
        host_write(REG_RASTER_SCISSOR_Y, 0);
        host_write(REG_RASTER_SCISSOR_W, 0xFFFFu);
        host_write(REG_RASTER_SCISSOR_H, 0xFFFFu);
      }
      std::string attr;
      uint32_t asm_interp_bits = 0;
      uint32_t asm_attr16 = 0;
      if (ss >> attr) {
        const uint32_t attr_off =
            (uint32_t)std::strtoul(attr.c_str(), nullptr, 0) & 0xFFFFu;
        host_write(REG_ASM_ATTR_OFF, attr_off);
        // Optional G6.2 second block and interpolation-mode bits, then the
        // G6.5 sample count, derivative flag, sample-shading flag and
        // optional fractional shaded-sample count (0 = all). G6.2e adds an
        // optional `V <attr3> <attr4>` block (blocks 2/3, 256-byte ABI)
        // before the K/P blocks.
        std::string attr2, mode;
        uint32_t attr2_off = 0, attr3_off = 0, attr4_off = 0;
        uint32_t interp_mode = 0, sample_count = 1;
        uint32_t deriv = 0, sample_shading = 0, shaded_samples = 0;
        if (ss >> attr2) {
          attr2_off =
              (uint32_t)std::strtoul(attr2.c_str(), nullptr, 0) & 0xFFFFu;
          if (ss >> mode) {
            interp_mode =
                (uint32_t)std::strtoul(mode.c_str(), nullptr, 0) & 0xFFu;
            std::string samples;
            if (ss >> samples) {
              sample_count =
                  (uint32_t)std::strtoul(samples.c_str(), nullptr, 0) & 0xFu;
              // G6.2d optional derivative flag, then optional G6.5
              // sample-shading flag and fractional shaded-sample count.
              // Only numeric tokens are consumed; the optional `V` G6.2e
              // attribute-extension, `K` point/line or `P` topology block
              // follows them.
              std::string tok;
              bool have_deriv = false;
              bool have_shading = false;
              ss >> std::ws;
              while (ss.peek() != 'P' && ss.peek() != 'K' &&
                     ss.peek() != 'V' && ss.peek() != 'G' &&
                     ss.peek() != 'Q' && ss.peek() != 'J' &&
                     ss.peek() != 'B' && ss.peek() != 'C' &&
                     ss.peek() != EOF && (ss >> tok)) {
                const uint32_t v =
                    (uint32_t)std::strtoul(tok.c_str(), nullptr, 0);
                if (!have_deriv) {
                  deriv = v & 1u;
                  have_deriv = true;
                } else if (!have_shading) {
                  sample_shading = v & 1u;
                  have_shading = true;
                } else {
                  shaded_samples = v & 0xFu;
                  break;
                }
                // Skip whitespace before peeking for the next optional token;
                // otherwise a space could make the loop consume the `P`
                // topology tag as a numeric shading field.
                ss >> std::ws;
              }
            }
          }
          ss >> std::ws;
          if (ss.peek() == 'V') {
            std::string vtag, a3, a4;
            if (!(ss >> vtag >> a3 >> a4)) {
              fprintf(stderr, "script %d: bad A V\n", lineno);
              return false;
            }
            attr3_off =
                (uint32_t)std::strtoul(a3.c_str(), nullptr, 0) & 0xFFFFu;
            attr4_off =
                (uint32_t)std::strtoul(a4.c_str(), nullptr, 0) & 0xFFFFu;
          }
          ss >> std::ws;
          if (ss.peek() == 'H') {
            std::string htag, hval;
            if (!(ss >> htag >> hval)) {
              fprintf(stderr, "script %d: bad A H\n", lineno);
              return false;
            }
            asm_attr16 =
                (uint32_t)std::strtoul(hval.c_str(), nullptr, 0) & 0xFu;
          }
        }
        host_write(REG_ASM_ATTR2_OFF, attr2_off);
        host_write(REG_ASM_ATTR3_OFF, attr3_off);
        host_write(REG_ASM_ATTR4_OFF, attr4_off);
        host_write(REG_ASM_ATTR16, asm_attr16);
        asm_interp_bits =
            (attr_off != 0 ? 1u : 0u) |
            (attr2_off != 0 ? 2u : 0u) |
            ((interp_mode & 1u) ? 4u : 0u) |
            ((interp_mode & 2u) ? 8u : 0u) |
            ((interp_mode & 4u) ? 16u : 0u) |
            ((interp_mode & 8u) ? 32u : 0u) |
            (attr3_off != 0 ? (1u << 6) : 0u) |
            (attr4_off != 0 ? (1u << 7) : 0u) |
            ((interp_mode & 0x10u) ? (1u << 8) : 0u) |
            ((interp_mode & 0x20u) ? (1u << 9) : 0u) |
            ((interp_mode & 0x40u) ? (1u << 10) : 0u) |
            ((interp_mode & 0x80u) ? (1u << 11) : 0u);
        host_write(REG_RASTER_INTERP, asm_interp_bits);
        host_write(REG_RASTER_SAMPLES, sample_count);
        host_write(REG_RASTER_DERIV, deriv);
        host_write(REG_RASTER_SAMPLE_SHADING, sample_shading);
        host_write(REG_RASTER_SHADED_SAMPLES, shaded_samples);
      } else {
        host_write(REG_ASM_ATTR_OFF, 0);
        host_write(REG_ASM_ATTR2_OFF, 0);
        host_write(REG_ASM_ATTR3_OFF, 0);
        host_write(REG_ASM_ATTR4_OFF, 0);
        host_write(REG_ASM_ATTR16, 0);
        host_write(REG_RASTER_INTERP, 0);
        host_write(REG_RASTER_SAMPLES, 1);
        host_write(REG_RASTER_DERIV, 0);
        host_write(REG_RASTER_SAMPLE_SHADING, 0);
        host_write(REG_RASTER_SHADED_SAMPLES, 0);
      }
      // Optional G6.11 point/line rasterization block:
      //   K <prim kind> <point size 16.16> [<line width 16.16>]
      // prim kind 0 = triangle (default), 1 = point, 2 = line.
      uint32_t asm_prim_kind = 0;
      uint32_t asm_point_size = 65536u;
      uint32_t asm_line_width = 65536u;
      ss >> std::ws;
      if (ss.peek() == 'K') {
        std::string ktag, kind, psize;
        if (!(ss >> ktag >> kind >> psize)) {
          fprintf(stderr, "script %d: bad A K\n", lineno);
          return false;
        }
        asm_prim_kind =
            (uint32_t)std::strtoul(kind.c_str(), nullptr, 0) & 3u;
        asm_point_size = (uint32_t)std::strtoul(psize.c_str(), nullptr, 0);
        ss >> std::ws;
        if (ss.peek() != 'P' && ss.peek() != 'G' && ss.peek() != 'Q' &&
            ss.peek() != 'J' && ss.peek() != 'B' && ss.peek() != 'C' &&
            ss.peek() != EOF) {
          std::string lwidth;
          if (!(ss >> lwidth)) {
            fprintf(stderr, "script %d: bad A K line width\n", lineno);
            return false;
          }
          asm_line_width =
              (uint32_t)std::strtoul(lwidth.c_str(), nullptr, 0);
        }
      }
      uint32_t asm_polygon_mode = 0;
      uint32_t asm_ps_off = 0;
      uint32_t asm_bias_slope = 0;
      uint32_t asm_vp_idx_off = 0;
      uint32_t asm_vp_count = 0;
      uint32_t asm_vp_table = 0;
      uint32_t asm_clip_off = 0;
      uint32_t asm_clip_count = 0;
      uint32_t asm_cull_off = 0;
      uint32_t asm_cull_count = 0;
      ss >> std::ws;
      while (ss.peek() == 'G' || ss.peek() == 'Q' || ss.peek() == 'J' ||
             ss.peek() == 'B' || ss.peek() == 'C') {
        std::string gtag;
        if (!(ss >> gtag)) {
          fprintf(stderr, "script %d: bad A G/Q/J/B/C\n", lineno);
          return false;
        }
        if (gtag == "J") {
          std::string off, cnt, table;
          if (!(ss >> off >> cnt >> table)) {
            fprintf(stderr, "script %d: bad A J\n", lineno);
            return false;
          }
          asm_vp_idx_off =
              (uint32_t)std::strtoul(off.c_str(), nullptr, 0) & 0xFFFFu;
          asm_vp_count =
              (uint32_t)std::strtoul(cnt.c_str(), nullptr, 0) & 0x1Fu;
          asm_vp_table =
              (uint32_t)std::strtoul(table.c_str(), nullptr, 0);
        } else if (gtag == "C") {
          std::string co, cc, uo, uc;
          if (!(ss >> co >> cc >> uo >> uc)) {
            fprintf(stderr, "script %d: bad A C\n", lineno);
            return false;
          }
          asm_clip_off =
              (uint32_t)std::strtoul(co.c_str(), nullptr, 0) & 0x3FFu;
          asm_clip_count =
              (uint32_t)std::strtoul(cc.c_str(), nullptr, 0) & 0xFu;
          asm_cull_off =
              (uint32_t)std::strtoul(uo.c_str(), nullptr, 0) & 0x3FFu;
          asm_cull_count =
              (uint32_t)std::strtoul(uc.c_str(), nullptr, 0) & 0xFu;
        } else {
          std::string gval;
          if (!(ss >> gval)) {
            fprintf(stderr, "script %d: bad A G/Q/B\n", lineno);
            return false;
          }
          const uint32_t v =
              (uint32_t)std::strtoul(gval.c_str(), nullptr, 0);
          if (gtag == "G") asm_polygon_mode = v & 3u;
          else if (gtag == "Q") asm_ps_off = v & 0xFFFFu;
          else if (gtag == "B") asm_bias_slope = v != 0 ? 1u : 0u;
          else {
            fprintf(stderr, "script %d: bad A tail tag '%s'\n", lineno,
                    gtag.c_str());
            return false;
          }
        }
        ss >> std::ws;
      }
      const uint32_t asm_attr16_packed =
          (asm_attr16 & 0xFu) |
          ((asm_clip_count & 0xFu) << 4) |
          ((asm_cull_count & 0xFu) << 8) |
          ((asm_clip_off & 0x3FFu) << 12) |
          ((asm_cull_off & 0x3FFu) << 22);
      host_write(REG_ASM_ATTR16, asm_attr16_packed);
      host_write(REG_RASTER_INTERP,
                 asm_interp_bits | (asm_bias_slope ? (1u << 12) : 0u));
      host_write(REG_RASTER_PRIMKIND, asm_prim_kind);
      host_write(REG_RASTER_POLYGON_MODE, asm_polygon_mode);
      host_write(REG_RASTER_POINT_SIZE_VERTEX, asm_ps_off != 0 ? 1u : 0u);
      host_write(REG_RASTER_PER_TRIANGLE_SCISSOR,
                 asm_vp_idx_off != 0 ? 1u : 0u);
      host_write(REG_RASTER_POINTSIZE, asm_point_size);
      host_write(REG_RASTER_LINEWIDTH, asm_line_width);
      host_write(REG_ASM_POINTSIZE_OFF, asm_ps_off);
      host_write(REG_ASM_VP_INDEX_OFF, asm_vp_idx_off);
      host_write(REG_ASM_VP_COUNT, asm_vp_count);
      host_write(REG_ASM_VP_TABLE, asm_vp_table);
      // Optional G6.1b input-assembly block:
      //   P <topology> <prim count> <indexed> <index base> <index format>
      //     <first index> <vertex offset> <vertex base index> [<restart>
      //     [<depth clamp> [<instance count> <instance stride>]]]
      // Without it the legacy triangle-list, non-indexed behaviour is used.
      const uint32_t vcount =
          (uint32_t)std::strtoul(vc.c_str(), nullptr, 0);
      uint32_t asm_topology = 0;
      uint32_t asm_prim_total = vcount / 3u;
      uint32_t asm_indexed = 0;
      uint32_t asm_index_base = 0;
      uint32_t asm_index_format = 0;
      uint32_t asm_index_first = 0;
      int32_t asm_vertex_offset = 0;
      uint32_t asm_vertex_base = 0;
      uint32_t asm_restart = 0;
      uint32_t asm_depth_clamp = 0;
      uint32_t asm_instance_count = 1;
      uint32_t asm_instance_stride = 0;
      uint32_t asm_input_count = 0;
      std::string ptag;
      if (ss >> ptag) {
        if (ptag != "P") {
          fprintf(stderr, "script %d: bad A tail '%s'\n", lineno,
                  ptag.c_str());
          return false;
        }
        std::string topo, pc, ind, idxb, idxf, idxfirst, voff, vbase;
        if (!(ss >> topo >> pc >> ind >> idxb >> idxf >> idxfirst >> voff >>
              vbase)) {
          fprintf(stderr, "script %d: bad A P\n", lineno);
          return false;
        }
        asm_topology = (uint32_t)std::strtoul(topo.c_str(), nullptr, 0) & 0xFu;
        asm_prim_total = (uint32_t)std::strtoul(pc.c_str(), nullptr, 0);
        asm_indexed = (uint32_t)std::strtoul(ind.c_str(), nullptr, 0) & 1u;
        asm_index_base = (uint32_t)std::strtoul(idxb.c_str(), nullptr, 0);
        asm_index_format = (uint32_t)std::strtoul(idxf.c_str(), nullptr, 0) & 3u;
        asm_index_first = (uint32_t)std::strtoul(idxfirst.c_str(), nullptr, 0);
        asm_vertex_offset = (int32_t)std::strtol(voff.c_str(), nullptr, 0);
        asm_vertex_base = (uint32_t)std::strtoul(vbase.c_str(), nullptr, 0);
        // G6.1c optional restart flag after the vertex base index. Older
        // scripts that stop at the base index keep restart disabled.
        std::string restart;
        if (ss >> restart)
          asm_restart = (uint32_t)std::strtoul(restart.c_str(), nullptr, 0) & 1u;
        // Depth-plane control word: bit0 depthClampEnable, bit1
        // VK_EXT_depth_clip_control negativeOneToOne.  Existing scripts pass
        // 0/1 and keep the legacy depth-clamp behavior bit-for-bit.
        std::string dclamp;
        if (ss >> dclamp)
          asm_depth_clamp = (uint32_t)std::strtoul(dclamp.c_str(), nullptr, 0) & 3u;
        std::string icount, istride;
        if (ss >> icount) {
          asm_instance_count =
              (uint32_t)std::strtoul(icount.c_str(), nullptr, 0);
          if (ss >> istride)
            asm_instance_stride =
                (uint32_t)std::strtoul(istride.c_str(), nullptr, 0);
        }
      }
      ss >> std::ws;
      if (ss.peek() == 'I') {
        std::string itag, ival;
        if (!(ss >> itag >> ival)) {
          fprintf(stderr, "script %d: bad A I input count\n", lineno);
          return false;
        }
        asm_input_count = (uint32_t)std::strtoul(ival.c_str(), nullptr, 0);
      }
      host_write(REG_ASM_IN_BASE, (uint32_t)std::strtoul(ib.c_str(), nullptr, 0));
      host_write(REG_ASM_VCOUNT, (uint32_t)std::strtoul(vc.c_str(), nullptr, 0));
      host_write(REG_ASM_IN_STRIDE, (uint32_t)std::strtoul(is.c_str(), nullptr, 0));
      host_write(REG_ASM_TRI_BASE, (uint32_t)std::strtoul(tb.c_str(), nullptr, 0));
      host_write(REG_ASM_PRIM_COUNT, (uint32_t)std::strtoul(tc.c_str(), nullptr, 0));
      host_write(REG_ASM_TV_BASE, (uint32_t)std::strtoul(tv.c_str(), nullptr, 0));
      host_write(REG_ASM_VP_X, s32(vx));
      host_write(REG_ASM_VP_Y, s32(vy));
      host_write(REG_ASM_VP_W, s32(vw));
      host_write(REG_ASM_VP_H, s32(vh));
      host_write(REG_ASM_DEPTH_MIN, s32(dmin));
      host_write(REG_ASM_DEPTH_MAX, s32(dmax));
      host_write(REG_ASM_CULL, (uint32_t)std::strtoul(cull.c_str(), nullptr, 0) & 3u);
      host_write(REG_ASM_FRONT_CCW, (uint32_t)std::strtoul(fccw.c_str(), nullptr, 0) & 1u);
      host_write(REG_ASM_PROVOKING, (uint32_t)std::strtoul(prov.c_str(), nullptr, 0) & 1u);
      host_write(REG_ASM_GUARD, (uint32_t)std::strtoul(guard.c_str(), nullptr, 0) & 0xFu);
      host_write(REG_ASM_PAYLOAD_OFF, (uint32_t)std::strtoul(poff.c_str(), nullptr, 0) & 0xFFFFu);
      host_write(REG_ASM_TOPOLOGY, asm_topology);
      host_write(REG_ASM_PRIM_TOTAL, asm_prim_total);
      host_write(REG_ASM_INDEXED, asm_indexed);
      host_write(REG_ASM_INDEX_BASE, asm_index_base);
      host_write(REG_ASM_INDEX_FORMAT, asm_index_format);
      host_write(REG_ASM_INDEX_FIRST, asm_index_first);
      host_write(REG_ASM_VERTEX_OFFSET, (uint32_t)asm_vertex_offset);
      host_write(REG_ASM_VERTEX_BASE_INDEX, asm_vertex_base);
      host_write(REG_ASM_RESTART, asm_restart);
      // REG_ASM_DEPTH_CLAMP bit0 = depthClampEnable, bit1 =
      // depth-clip-control negativeOneToOne.
      host_write(REG_ASM_DEPTH_CLAMP, asm_depth_clamp);
      host_write(REG_ASM_INSTANCE_COUNT, asm_instance_count);
      host_write(REG_ASM_INSTANCE_STRIDE, asm_instance_stride);
      host_write(REG_ASM_INPUT_COUNT, asm_input_count);
      host_write(REG_ASM_START, 1);
      uint64_t ta = cycle_count;
      if (!wait_status(REG_ASM_STATUS, 0x2, 0x4, ta, max_cycles, "assemble"))
        return false;
      uint32_t tris = host_read(REG_ASM_TRI_COUNT);
      fprintf(stderr, "script: assemble done in %llu cycles, tris=%u\n",
              (unsigned long long)(cycle_count - ta), tris);
      host_write(0x80, (uint32_t)std::strtoul(tb.c_str(), nullptr, 0));
      host_write(0x84, tris);
      host_write(0x88, (uint32_t)std::strtoul(fb.c_str(), nullptr, 0));
      host_write(0x8c, (uint32_t)std::strtoul(ca.c_str(), nullptr, 0));
      host_write(0x90, (uint32_t)std::strtoul(w.c_str(), nullptr, 0));
      host_write(0x94, (uint32_t)std::strtoul(h.c_str(), nullptr, 0));
      host_write(0x98, 1);
      uint64_t t0 = cycle_count;
      if (!wait_status(0x9c, 0x2, 0x4, t0, max_cycles, "raster")) return false;
      fprintf(stderr, "script: raster done in %llu cycles, frags=%u\n",
              (unsigned long long)(cycle_count - t0), host_read(0xa8));
    } else if (cmd == "R") {
      std::string vb, tc, fb, ca, w, h;
      if (!(ss >> vb >> tc >> fb >> ca >> w >> h)) { fprintf(stderr, "script %d: bad R\n", lineno); return false; }
      std::string scx, scy, scw, sch;
      if (ss >> scx) {
        if (!(ss >> scy >> scw >> sch)) {
          fprintf(stderr, "script %d: bad R scissor\n", lineno);
          return false;
        }
        host_write(REG_RASTER_SCISSOR_X,
                   (uint32_t)std::strtol(scx.c_str(), nullptr, 0));
        host_write(REG_RASTER_SCISSOR_Y,
                   (uint32_t)std::strtol(scy.c_str(), nullptr, 0));
        host_write(REG_RASTER_SCISSOR_W,
                   (uint32_t)std::strtoul(scw.c_str(), nullptr, 0));
        host_write(REG_RASTER_SCISSOR_H,
                   (uint32_t)std::strtoul(sch.c_str(), nullptr, 0));
      } else {
        // An explicit R without scissor arguments means the full viewport;
        // do not inherit a rectangle from an earlier job.
        host_write(REG_RASTER_SCISSOR_X, 0);
        host_write(REG_RASTER_SCISSOR_Y, 0);
        host_write(REG_RASTER_SCISSOR_W, 0xFFFFu);
        host_write(REG_RASTER_SCISSOR_H, 0xFFFFu);
      }
      std::string attr;
      uint32_t r_interp_bits = 0;
      if (ss >> attr) {
        uint32_t bits = (std::strtoul(attr.c_str(), nullptr, 0) != 0) ? 1u : 0u;
        std::string interp2, mode;
        uint32_t sample_count = 1;
        uint32_t deriv = 0, sample_shading = 0, shaded_samples = 0;
        if (ss >> interp2) {
          if (std::strtoul(interp2.c_str(), nullptr, 0) != 0) bits |= 2u;
          if (ss >> mode) {
            const uint32_t m =
                (uint32_t)std::strtoul(mode.c_str(), nullptr, 0);
            if (m & 1u) bits |= 4u;
            if (m & 2u) bits |= 8u;
            if (m & 4u) bits |= 16u;
            if (m & 8u) bits |= 32u;
            if (m & 0x10u) bits |= (1u << 8);
            if (m & 0x20u) bits |= (1u << 9);
            if (m & 0x40u) bits |= (1u << 10);
            if (m & 0x80u) bits |= (1u << 11);
            std::string samples;
            if (ss >> samples) {
              sample_count =
                  (uint32_t)std::strtoul(samples.c_str(), nullptr, 0) & 0xFu;
              std::string tok;
              bool have_deriv = false;
              bool have_shading = false;
              ss >> std::ws;
              while (ss.peek() != 'K' && ss.peek() != 'V' &&
                     ss.peek() != 'G' && ss.peek() != 'Q' &&
                     ss.peek() != 'J' && ss.peek() != 'B' &&
                     ss.peek() != EOF && (ss >> tok)) {
                const uint32_t v =
                    (uint32_t)std::strtoul(tok.c_str(), nullptr, 0);
                if (!have_deriv) {
                  deriv = v & 1u;
                  have_deriv = true;
                } else if (!have_shading) {
                  sample_shading = v & 1u;
                  have_shading = true;
                } else {
                  shaded_samples = v & 0xFu;
                  break;
                }
              }
            }
          }
          // Optional G6.2e block-presence extension:
          //   V <interp3 nonzero> <interp4 nonzero>
          ss >> std::ws;
          if (ss.peek() == 'V') {
            std::string vtag, v3, v4;
            if (!(ss >> vtag >> v3 >> v4)) {
              fprintf(stderr, "script %d: bad R V\n", lineno);
              return false;
            }
            if (std::strtoul(v3.c_str(), nullptr, 0) != 0) bits |= (1u << 6);
            if (std::strtoul(v4.c_str(), nullptr, 0) != 0) bits |= (1u << 7);
          }
        }
        r_interp_bits = bits;
        host_write(REG_RASTER_INTERP, bits);
        host_write(REG_RASTER_SAMPLES, sample_count);
        host_write(REG_RASTER_DERIV, deriv);
        host_write(REG_RASTER_SAMPLE_SHADING, sample_shading);
        host_write(REG_RASTER_SHADED_SAMPLES, shaded_samples);
      } else {
        host_write(REG_RASTER_INTERP, 0);
        host_write(REG_RASTER_SAMPLES, 1);
        host_write(REG_RASTER_DERIV, 0);
        host_write(REG_RASTER_SAMPLE_SHADING, 0);
        host_write(REG_RASTER_SHADED_SAMPLES, 0);
      }
      // Optional G6.11 point/line rasterizer block:
      //   K <prim kind> <point size 16.16> [<line width 16.16>]
      uint32_t r_prim_kind = 0;
      uint32_t r_point_size = 65536u;
      uint32_t r_line_width = 65536u;
      ss >> std::ws;
      if (ss.peek() == 'K') {
        std::string ktag, kind, psize;
        if (!(ss >> ktag >> kind >> psize)) {
          fprintf(stderr, "script %d: bad R K\n", lineno);
          return false;
        }
        r_prim_kind = (uint32_t)std::strtoul(kind.c_str(), nullptr, 0) & 3u;
        r_point_size = (uint32_t)std::strtoul(psize.c_str(), nullptr, 0);
        ss >> std::ws;
        if (ss.peek() != 'G' && ss.peek() != 'Q' && ss.peek() != 'J' &&
            ss.peek() != 'B' &&
            ss.peek() != EOF) {
          std::string lwidth;
          if (!(ss >> lwidth)) {
            fprintf(stderr, "script %d: bad R K line width\n", lineno);
            return false;
          }
          r_line_width = (uint32_t)std::strtoul(lwidth.c_str(), nullptr, 0);
        }
      }
      uint32_t r_polygon_mode = 0;
      uint32_t r_ps_vertex = 0;
      uint32_t r_per_tri_scissor = 0;
      uint32_t r_bias_slope = 0;
      ss >> std::ws;
      while (ss.peek() == 'G' || ss.peek() == 'Q' || ss.peek() == 'J' ||
             ss.peek() == 'B') {
        std::string gtag, gval;
        if (!(ss >> gtag >> gval)) {
          fprintf(stderr, "script %d: bad R G/Q/J/B\n", lineno);
          return false;
        }
        const uint32_t v =
            (uint32_t)std::strtoul(gval.c_str(), nullptr, 0);
        if (gtag == "G") r_polygon_mode = v & 3u;
        else if (gtag == "Q") r_ps_vertex = v != 0 ? 1u : 0u;
        else if (gtag == "J") r_per_tri_scissor = v != 0 ? 1u : 0u;
        else if (gtag == "B") r_bias_slope = v != 0 ? 1u : 0u;
        else {
          fprintf(stderr, "script %d: bad R tail tag '%s'\n", lineno,
                  gtag.c_str());
          return false;
        }
        ss >> std::ws;
      }
      host_write(REG_RASTER_INTERP,
                 r_interp_bits | (r_bias_slope ? (1u << 12) : 0u));
      host_write(REG_RASTER_PRIMKIND, r_prim_kind);
      host_write(REG_RASTER_POLYGON_MODE, r_polygon_mode);
      host_write(REG_RASTER_POINT_SIZE_VERTEX, r_ps_vertex);
      host_write(REG_RASTER_PER_TRIANGLE_SCISSOR, r_per_tri_scissor);
      host_write(REG_RASTER_POINTSIZE, r_point_size);
      host_write(REG_RASTER_LINEWIDTH, r_line_width);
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
      //          [colorFormat depthFormat stencilEnable stencilFunc stencilRef
      //           stencilReadMask stencilWriteMask sfail zfail zpass stencilBase
      //           clearMask clearColor0 clearColor1 clearDepth clearStencil
      //           ... optional ROP v2/MSAA/resolve tokens 38..63 ...
      //           wideMode (token 64, G6.5j ROP_WIDE_CTL, default 0) ...
      //           fullResolve (token 79); tokens 80/81 are RGBA32F clear
      //           high words for ROP_CLEAR_COLOR0_HI / ROP_CLEAR_COLOR1_HI]
      // depthFormat token 12 also accepts 3 (S8 stencil-only) and
      // colorCount token 38 accepts 0 (zero-colour depth/stencil-only).
      // The fragment count is read from the rasterizer's count word, exactly
      // like LF, so the host does not have to duplicate it.  The optional
      // fields are the G6.4 ROP v2 configuration; absent values keep the
      // legacy RGBA8/D24/no-stencil/no-clear defaults.
      std::vector<std::string> tok;
      for (std::string t; ss >> t;) tok.push_back(t);
      if (tok.size() < 11) { fprintf(stderr, "script %d: bad O\n", lineno); return false; }
      auto num = [&](size_t i, uint64_t def) -> uint64_t {
        return i < tok.size() ? std::strtoull(tok[i].c_str(), nullptr, 0) : def;
      };
      const uint32_t count = get_word(num(3, 0));
      host_write(REG_ROP_FRAG_BASE, (uint32_t)num(0, 0));
      host_write(REG_ROP_COLOR_BASE, (uint32_t)num(1, 0));
      host_write(REG_ROP_DEPTH_BASE, (uint32_t)num(2, 0));
      host_write(REG_ROP_FRAG_COUNT, count);
      host_write(REG_ROP_WIDTH, (uint32_t)num(4, 0));
      host_write(REG_ROP_HEIGHT, (uint32_t)num(5, 0));
      host_write(REG_ROP_DEPTH_ENABLE, (uint32_t)num(6, 0) & 1u);
      host_write(REG_ROP_DEPTH_WRITE, (uint32_t)num(7, 0) & 1u);
      host_write(REG_ROP_DEPTH_FUNC, (uint32_t)num(8, 0) & 7u);
      host_write(REG_ROP_BLEND_MODE, (uint32_t)num(9, 0) & 0xFu);
      host_write(REG_ROP_WRITE_MASK, (uint32_t)num(10, 0) & 0xFu);
      host_write(REG_ROP_COLOR_FORMAT, (uint32_t)num(11, 0) & 63u);
      host_write(REG_ROP_DEPTH_FORMAT, (uint32_t)num(12, 0) & 7u);
      host_write(REG_ROP_STENCIL_ENABLE, (uint32_t)num(13, 0) & 1u);
      host_write(REG_ROP_STENCIL_FUNC,
                 ((uint32_t)num(14, 0) & 7u) |
                 (((uint32_t)num(15, 0) & 0xFFu) << 3) |
                 (((uint32_t)num(16, 0) & 0xFFu) << 11) |
                 (((uint32_t)num(17, 0) & 0xFFu) << 19));
      host_write(REG_ROP_STENCIL_OPS,
                 ((uint32_t)num(18, 0) & 7u) |
                 (((uint32_t)num(19, 0) & 7u) << 3) |
                 (((uint32_t)num(20, 0) & 7u) << 6));
      host_write(REG_ROP_STENCIL_BASE, (uint32_t)num(21, 0));
      host_write(REG_ROP_CLEAR, (uint32_t)num(22, 0) & 7u);
      host_write(REG_ROP_CLEAR_COLOR0, (uint32_t)num(23, 0));
      host_write(REG_ROP_CLEAR_COLOR1, (uint32_t)num(24, 0));
      host_write(REG_ROP_CLEAR_COLOR0_HI, (uint32_t)num(80, 0));
      host_write(REG_ROP_CLEAR_COLOR1_HI, (uint32_t)num(81, 0));
      host_write(REG_ROP_CLEAR_DEPTH, (uint32_t)num(25, 0));
      host_write(REG_ROP_CLEAR_STENCIL, (uint32_t)num(26, 0) & 0xFFu);
      host_write(REG_ROP_SAMPLES, (uint32_t)num(27, 1) & 0xFu);
      host_write(REG_ROP_SAMPLE_MASK, (uint32_t)num(28, 0xF) & 0xFFu);
      host_write(REG_ROP_RESOLVE_BASE, (uint32_t)num(29, 0));
      host_write(REG_ROP_RESOLVE_ENABLE, (uint32_t)num(30, 0) & 1u);
      host_write(REG_ROP_EZ_COUNT_OUT, (uint32_t)num(32, 0));
      host_write(REG_ROP_EARLY_Z, (uint32_t)num(31, 0) & 1u);
      host_write(REG_ROP_DEPTH_BOUNDS, (uint32_t)num(33, 0) & 1u);
      host_write(REG_ROP_DEPTH_BOUNDS_MIN, (uint32_t)num(34, 0));
      host_write(REG_ROP_DEPTH_BOUNDS_MAX, (uint32_t)num(35, 0xFFFFFFFFu));
      host_write(REG_ROP_DEPTH_BIAS, (uint32_t)num(36, 0));
      host_write(REG_ROP_HIZ, (uint32_t)num(37, 0) & 1u);
      // G6.9 MRT tokens: <count> <c1> <fmt1> <blend1> <mask1> <c2> ...
      host_write(REG_ROP_COLOR_COUNT, (uint32_t)num(38, 1) & 7u);
      host_write(REG_ROP_COLOR_BASE1, (uint32_t)num(39, 0));
      host_write(REG_ROP_COLOR_FORMAT1, (uint32_t)num(40, 0) & 63u);
      host_write(REG_ROP_BLEND_MODE1, (uint32_t)num(41, 0) & 0xFu);
      host_write(REG_ROP_WRITE_MASK1, (uint32_t)num(42, 0xF) & 0xFu);
      host_write(REG_ROP_COLOR_BASE2, (uint32_t)num(43, 0));
      host_write(REG_ROP_COLOR_FORMAT2, (uint32_t)num(44, 0) & 63u);
      host_write(REG_ROP_BLEND_MODE2, (uint32_t)num(45, 0) & 0xFu);
      host_write(REG_ROP_WRITE_MASK2, (uint32_t)num(46, 0xF) & 0xFu);
      host_write(REG_ROP_COLOR_BASE3, (uint32_t)num(47, 0));
      host_write(REG_ROP_COLOR_FORMAT3, (uint32_t)num(48, 0) & 63u);
      host_write(REG_ROP_BLEND_MODE3, (uint32_t)num(49, 0) & 0xFu);
      host_write(REG_ROP_WRITE_MASK3, (uint32_t)num(50, 0xF) & 0xFu);
      // G6.12 per-target resolve bases and MRT clear words.
      host_write(REG_ROP_RESOLVE_BASE1, (uint32_t)num(51, 0));
      host_write(REG_ROP_RESOLVE_BASE2, (uint32_t)num(52, 0));
      host_write(REG_ROP_RESOLVE_BASE3, (uint32_t)num(53, 0));
      host_write(REG_ROP_CLEAR_COLOR0_1, (uint32_t)num(54, 0));
      host_write(REG_ROP_CLEAR_COLOR0_2, (uint32_t)num(55, 0));
      host_write(REG_ROP_CLEAR_COLOR0_3, (uint32_t)num(56, 0));
      // G6.9b optional token 57: occlusion-query result counter address.
      host_write(REG_ROP_QUERY_ADDR, (uint32_t)num(57, 0));
      // G6.5 depth/stencil resolve: modes at tokens 58/59 and raw output
      // bases at tokens 60/61.
      host_write(REG_ROP_RESOLVE_DEPTH_MODE, (uint32_t)num(58, 0) & 7u);
      host_write(REG_ROP_RESOLVE_STENCIL_MODE, (uint32_t)num(59, 0) & 7u);
      host_write(REG_ROP_RESOLVE_DEPTH_BASE, (uint32_t)num(60, 0));
      host_write(REG_ROP_RESOLVE_STENCIL_BASE, (uint32_t)num(61, 0));
      // G6.5h optional tokens 62/63: alpha-to-coverage / alpha-to-one flags.
      host_write(REG_ROP_ALPHA_TO_COVERAGE, (uint32_t)num(62, 0) & 1u);
      host_write(REG_ROP_ALPHA_TO_ONE, (uint32_t)num(63, 0) & 1u);
      // G6.5j optional token 64: wide profile mode (0 serial default).
      host_write(REG_ROP_WIDE_CTL, (uint32_t)num(64, 0) & 3u);
      // G6.5j continuation optional token 65: wide group mode (0 pair, 1 quad).
      host_write(REG_ROP_WIDE2_CTL, (uint32_t)num(65, 0) & 3u);
      // G6.5j.3 optional token 66: wide early-Z group mode (0 off, 1 pair, 2 quad).
      host_write(REG_ROP_WIDE3_CTL, (uint32_t)num(66, 0) & 3u);
      // G6.5j.4a/4c optional ROP_WIDE4_CTL write: token 67 is the 4x MSAA
      // early-Z/Hi-Z group mode bits[1:0] (0 off, 1 pair, 2 quad, 3 reserved),
      // token 70 is the 8x MSAA normal-fragment mode bits[3:2] (same
      // encodings), and token 71 carries reserved control bits [31:4].
      const uint32_t wide4_ctl =
          ((uint32_t)num(67, 0) & 3u) |
          (((uint32_t)num(70, 0) & 3u) << 2) |
          ((uint32_t)num(71, 0) & 0xFFFFFFF0u);
      host_write(REG_ROP_WIDE4_CTL, wide4_ctl);
      // G6.5j.4b optional tokens 68/69: raw ROP_ATOM_CTL and ROP_ATOM_OP.
      host_write(REG_ROP_ATOM_CTL, (uint32_t)num(68, 0));
      host_write(REG_ROP_ATOM_OP, (uint32_t)num(69, 0));
      // Batch 13 G6 full-width ROP breadth optional tokens 72..79:
      // fullCtl, fullBlend0..3, fullConst, fullPartial, fullResolve.
      host_write(REG_ROP_FULL_CTL, (uint32_t)num(72, 0));
      host_write(REG_ROP_FULL_BLEND0, (uint32_t)num(73, 0));
      host_write(REG_ROP_FULL_BLEND1, (uint32_t)num(74, 0));
      host_write(REG_ROP_FULL_BLEND2, (uint32_t)num(75, 0));
      host_write(REG_ROP_FULL_BLEND3, (uint32_t)num(76, 0));
      host_write(REG_ROP_FULL_CONST, (uint32_t)num(77, 0));
      host_write(REG_ROP_FULL_PARTIAL, (uint32_t)num(78, 0));
      host_write(REG_ROP_FULL_RESOLVE, (uint32_t)num(79, 0));
      // Default-profile extended blend window optional tokens 82..88:
      // blendConst0/1, blend0..3 words and CTL enable bit.
      host_write(REG_ROP_BLEND_CONST0, (uint32_t)num(82, 0));
      host_write(REG_ROP_BLEND_CONST1, (uint32_t)num(83, 0));
      host_write(REG_ROP_BLEND0, (uint32_t)num(84, 0));
      host_write(REG_ROP_BLEND1, (uint32_t)num(85, 0));
      host_write(REG_ROP_BLEND2, (uint32_t)num(86, 0));
      host_write(REG_ROP_BLEND3, (uint32_t)num(87, 0));
      host_write(REG_ROP_BLEND_CTL, (uint32_t)num(88, 0));
      host_write(REG_ROP_START, 1);
      uint64_t t0 = cycle_count;
      if (!wait_status(REG_ROP_STATUS, 0x2, 0x4, t0, max_cycles, "rop")) {
        fprintf(stderr, "script: rop fault=%u status=0x%x\n",
                host_read(REG_ROP_FAULT), host_read(REG_ROP_STATUS));
        return false;
      }
      fprintf(stderr, "script: rop done in %llu cycles, passed=%u/%u, "
              "cleared=%u lines=%u, ez=%u/%u/%u ezcycles=%u "
              "hz=%u/%u/%u/%u hz1=%u/%u hz2=%u/%u hzl=%u q=%u\n",
              (unsigned long long)(cycle_count - t0), host_read(REG_ROP_PASSED), count,
              host_read(REG_ROP_CLEARED), host_read(REG_ROP_CLEAR_LINES),
              host_read(REG_ROP_EZ_TESTED), host_read(REG_ROP_EZ_REJECTED),
              host_read(REG_ROP_EZ_SHADED), host_read(REG_ROP_EZ_CYCLES),
              host_read(REG_ROP_HIZ_TILES),
              host_read(REG_ROP_HIZ_TILES_REJECTED),
              host_read(REG_ROP_HIZ_FRAGS_SKIPPED),
              host_read(REG_ROP_HIZ_CYCLES),
              host_read(REG_ROP_HIZ_L1_TILES),
              host_read(REG_ROP_HIZ_L1_TILES_REJECTED),
              host_read(REG_ROP_HIZ_L2_TILES),
              host_read(REG_ROP_HIZ_L2_TILES_REJECTED),
              host_read(REG_ROP_HIZ_LEVELS),
              host_read(REG_ROP_QUERY_LAST));
    } else if (cmd == "Q") {
      // G6.9b commit a CP QUERY_BEGIN/QUERY_END command:
      //   Q <B|E> <resultImageAddr> <ringImageAddr>
      // The ring is QUERY_BEGIN/QUERY_END followed by FENCE 1. QUERY_BEGIN
      // zeroes the result u64 through the CP memory master and arms the range.
      std::string op, ds, rs;
      if (!(ss >> op >> ds >> rs)) {
        fprintf(stderr, "script %d: bad Q\n", lineno);
        return false;
      }
      const uint32_t opcode = (op == "B") ? 9u : (op == "E") ? 10u : 0u;
      if (opcode == 0u) {
        fprintf(stderr, "script %d: bad Q op '%s' (want B or E)\n", lineno,
                op.c_str());
        return false;
      }
      const uint64_t dest = std::strtoull(ds.c_str(), nullptr, 0);
      const uint64_t ring = std::strtoull(rs.c_str(), nullptr, 0);
      constexpr uint16_t REG_CP_ENABLE = 0x0180;
      constexpr uint16_t REG_CP_RING_BASE = 0x0184;
      constexpr uint16_t REG_CP_RING_SIZE = 0x0188;
      constexpr uint16_t REG_CP_RING_TAIL = 0x018c;
      constexpr uint16_t REG_CP_RING_HEAD = 0x0190;
      constexpr uint16_t REG_CP_FENCE_SEQ_LO = 0x0194;
      constexpr uint16_t REG_CP_FENCE_SEQ_HI = 0x0198;
      constexpr uint16_t REG_CP_FENCE_ACK_LO = 0x019c;
      constexpr uint16_t REG_CP_IRQ_CLEAR = 0x01ac;
      constexpr uint16_t REG_CP_CLEAR_FAULT = 0x01b8;
      host_write(REG_CP_ENABLE, 0);
      host_write(REG_CP_CLEAR_FAULT, 1);
      host_write(REG_CP_IRQ_CLEAR, 0x7);
      put_word(ring + 0, opcode);
      put_word(ring + 4, 0);
      put_word64(ring + 8, dest);
      put_word(ring + 16, 5); // FENCE
      put_word(ring + 20, 0);
      put_word64(ring + 24, 1);
      host_write(REG_CP_RING_BASE, (uint32_t)ring);
      host_write(REG_CP_RING_SIZE, 64);
      host_write(REG_CP_FENCE_SEQ_LO, 1);
      host_write(REG_CP_FENCE_SEQ_HI, 0);
      host_write(REG_CP_ENABLE, 1);
      host_write(REG_CP_RING_TAIL, 32);
      uint64_t t0 = cycle_count;
      bool done = false;
      while (cycle_count - t0 < max_cycles) {
        step();
        if ((cycle_count & 0x3f) == 0 &&
            host_read(REG_CP_RING_HEAD) >= 32u) {
          done = true;
          break;
        }
      }
      if (!done) {
        fprintf(stderr,
                "script: query %s TIMEOUT after %llu cycles "
                "(head=0x%x status=0x%x)\n",
                op.c_str(), (unsigned long long)(cycle_count - t0),
                host_read(REG_CP_RING_HEAD), host_read(0x01b0));
        return false;
      }
      host_write(REG_CP_ENABLE, 0);
      l2_sync();
      fprintf(stderr,
              "script: query %s done in %llu cycles (head=0x%x ack=%u)\n",
              op.c_str(), (unsigned long long)(cycle_count - t0),
              host_read(REG_CP_RING_HEAD),
              host_read(REG_CP_FENCE_ACK_LO));
    } else if (cmd == "K") {
      // G6.9c commit a CP COND_BEGIN/COND_END command through the real CP:
      //   K <B|E> <predImageAddr> <flags> <ringImageAddr>
      // The ring is COND_BEGIN/END followed by FENCE 1; the CP evaluates the
      // 32-bit predicate read (or clears the condition) and still retires the
      // fence while skipping. The decision is reported from CP_CTX_COND.
      std::string op, ps, fs, rs;
      if (!(ss >> op >> ps >> fs >> rs)) {
        fprintf(stderr, "script %d: bad K\n", lineno);
        return false;
      }
      const uint32_t opcode = (op == "B") ? 11u : (op == "E") ? 12u : 0u;
      if (opcode == 0u) {
        fprintf(stderr, "script %d: bad K op '%s' (want B or E)\n", lineno,
                op.c_str());
        return false;
      }
      const uint64_t pred = std::strtoull(ps.c_str(), nullptr, 0);
      const uint32_t flags =
          (uint32_t)std::strtoul(fs.c_str(), nullptr, 0) & 0xFFFFu;
      const uint64_t ring = std::strtoull(rs.c_str(), nullptr, 0);
      constexpr uint16_t REG_CP_ENABLE = 0x0180;
      constexpr uint16_t REG_CP_RING_BASE = 0x0184;
      constexpr uint16_t REG_CP_RING_SIZE = 0x0188;
      constexpr uint16_t REG_CP_RING_TAIL = 0x018c;
      constexpr uint16_t REG_CP_RING_HEAD = 0x0190;
      constexpr uint16_t REG_CP_FENCE_SEQ_LO = 0x0194;
      constexpr uint16_t REG_CP_FENCE_SEQ_HI = 0x0198;
      constexpr uint16_t REG_CP_FENCE_ACK_LO = 0x019c;
      constexpr uint16_t REG_CP_IRQ_CLEAR = 0x01ac;
      constexpr uint16_t REG_CP_CLEAR_FAULT = 0x01b8;
      host_write(0x1350, 0);  // CP_CTX_SEL = context 0
      host_write(REG_CP_ENABLE, 0);
      host_write(REG_CP_CLEAR_FAULT, 1);
      host_write(REG_CP_IRQ_CLEAR, 0x7);
      put_word(ring + 0, opcode);
      put_word(ring + 4, op == "B" ? flags : 0u);
      put_word64(ring + 8, op == "B" ? pred : 0ull);
      put_word(ring + 16, 5);  // FENCE
      put_word(ring + 20, 0);
      put_word64(ring + 24, 1);
      host_write(REG_CP_RING_BASE, (uint32_t)ring);
      host_write(REG_CP_RING_SIZE, 64);
      host_write(REG_CP_FENCE_SEQ_LO, 1);
      host_write(REG_CP_FENCE_SEQ_HI, 0);
      host_write(REG_CP_ENABLE, 1);
      host_write(REG_CP_RING_TAIL, 32);
      uint64_t t0 = cycle_count;
      bool done = false;
      uint32_t fault_code = 0;
      while (cycle_count - t0 < max_cycles) {
        step();
        if ((cycle_count & 0x3f) == 0) {
          if (host_read(0x1384) != 0u) {
            fault_code = host_read(0x1384);
            break;
          }
          if (host_read(REG_CP_RING_HEAD) >= 32u) {
            done = true;
            break;
          }
        }
      }
      host_write(REG_CP_ENABLE, 0);
      l2_sync();
      if (!done) {
        fprintf(stderr,
                "script: cond %s FAILED after %llu cycles (head=0x%x "
                "fault=0x%x status=0x%x)\n",
                op.c_str(), (unsigned long long)(cycle_count - t0),
                host_read(REG_CP_RING_HEAD), fault_code,
                host_read(0x01b0));
        return false;
      }
      const uint32_t cond = host_read(REG_CP_CTX_COND);
      fprintf(stderr,
              "script: cond %s done in %llu cycles (head=0x%x ack=%u "
              "active=%u skip=%u inv=%u pred=%u run=%u)\n",
              op.c_str(), (unsigned long long)(cycle_count - t0),
              host_read(REG_CP_RING_HEAD), host_read(REG_CP_FENCE_ACK_LO),
              cond & 1u, (cond >> 1) & 1u, (cond >> 2) & 1u,
              (cond >> 3) & 1u, ((cond & 1u) && !((cond >> 1) & 1u)) ? 1u : 0u);
    } else if (cmd == "T") {
      // Commit a CP TIMESTAMP into device memory:
      //   T <destImageAddr> <ringImageAddr>
      // The ring is one TIMESTAMP command followed by FENCE 1; the host CP
      // window (context 0) is configured, the tail doorbell rung, and the run
      // ends when the CP retires both 16-byte commands (head == 32).  This is
      // the same CP path the GPU firmware uses; the value is io.clockCount.
      std::string ds, rs;
      if (!(ss >> ds >> rs)) { fprintf(stderr, "script %d: bad T\n", lineno); return false; }
      const uint64_t dest = std::strtoull(ds.c_str(), nullptr, 0);
      const uint64_t ring = std::strtoull(rs.c_str(), nullptr, 0);
      constexpr uint16_t REG_CP_ENABLE = 0x0180;
      constexpr uint16_t REG_CP_RING_BASE = 0x0184;
      constexpr uint16_t REG_CP_RING_SIZE = 0x0188;
      constexpr uint16_t REG_CP_RING_TAIL = 0x018c;
      constexpr uint16_t REG_CP_RING_HEAD = 0x0190;
      constexpr uint16_t REG_CP_FENCE_SEQ_LO = 0x0194;
      constexpr uint16_t REG_CP_FENCE_SEQ_HI = 0x0198;
      constexpr uint16_t REG_CP_FENCE_ACK_LO = 0x019c;
      constexpr uint16_t REG_CP_FENCE_ACK_HI = 0x01a0;
      constexpr uint16_t REG_CP_IRQ_CLEAR = 0x01ac;
      constexpr uint16_t REG_CP_CLEAR_FAULT = 0x01b8;
      host_write(REG_CP_ENABLE, 0);
      host_write(REG_CP_CLEAR_FAULT, 1);
      host_write(REG_CP_IRQ_CLEAR, 0x7);
      put_word64(dest, 0);
      put_word(ring + 0, 7);                 // TIMESTAMP
      put_word(ring + 4, 0);
      put_word64(ring + 8, dest);
      put_word(ring + 16, 5);                // FENCE
      put_word(ring + 20, 0);
      put_word64(ring + 24, 1);
      host_write(REG_CP_RING_BASE, (uint32_t)ring);
      host_write(REG_CP_RING_SIZE, 64);
      host_write(REG_CP_FENCE_SEQ_LO, 1);
      host_write(REG_CP_FENCE_SEQ_HI, 0);
      host_write(REG_CP_ENABLE, 1);
      host_write(REG_CP_RING_TAIL, 32);
      uint64_t t0 = cycle_count;
      bool done = false;
      while (cycle_count - t0 < max_cycles) {
        step();
        if ((cycle_count & 0x3f) == 0 &&
            host_read(REG_CP_RING_HEAD) >= 32u) {
          done = true;
          break;
        }
      }
      if (!done) {
        fprintf(stderr, "script: timestamp TIMEOUT after %llu cycles (head=0x%x status=0x%x)\n",
                (unsigned long long)(cycle_count - t0),
                host_read(REG_CP_RING_HEAD), host_read(0x01b0));
        return false;
      }
      host_write(REG_CP_ENABLE, 0);
      l2_sync();
      fprintf(stderr, "script: timestamp done in %llu cycles (head=0x%x ack=%u)\n",
              (unsigned long long)(cycle_count - t0), host_read(REG_CP_RING_HEAD),
              host_read(REG_CP_FENCE_ACK_LO));
    } else if (cmd == "F") {
      // Commit a CP FENCE sequence into the device timeline fence ack:
      //   F <ringImageAddr> <sequence>
      // The ring holds one FENCE command.  This is the device-fence side of a
      // Vulkan timeline semaphore signal on the RTL path; the script only
      // succeeds when the CP retires the command and FENCE_ACK reaches the
      // requested sequence.
      std::string rs, sq;
      if (!(ss >> rs >> sq)) { fprintf(stderr, "script %d: bad F\n", lineno); return false; }
      const uint64_t ring = std::strtoull(rs.c_str(), nullptr, 0);
      const uint64_t seq = std::strtoull(sq.c_str(), nullptr, 0);
      if (seq == 0) { fprintf(stderr, "script %d: F sequence must be non-zero\n", lineno); return false; }
      constexpr uint16_t REG_CP_ENABLE = 0x0180;
      constexpr uint16_t REG_CP_RING_BASE = 0x0184;
      constexpr uint16_t REG_CP_RING_SIZE = 0x0188;
      constexpr uint16_t REG_CP_RING_TAIL = 0x018c;
      constexpr uint16_t REG_CP_RING_HEAD = 0x0190;
      constexpr uint16_t REG_CP_FENCE_SEQ_LO = 0x0194;
      constexpr uint16_t REG_CP_FENCE_SEQ_HI = 0x0198;
      constexpr uint16_t REG_CP_FENCE_ACK_LO = 0x019c;
      constexpr uint16_t REG_CP_FENCE_ACK_HI = 0x01a0;
      constexpr uint16_t REG_CP_IRQ_CLEAR = 0x01ac;
      constexpr uint16_t REG_CP_CLEAR_FAULT = 0x01b8;
      host_write(REG_CP_ENABLE, 0);
      host_write(REG_CP_CLEAR_FAULT, 1);
      host_write(REG_CP_IRQ_CLEAR, 0x7);
      put_word(ring + 0, 5);                 // FENCE
      put_word(ring + 4, 0);
      put_word64(ring + 8, seq);
      host_write(REG_CP_RING_BASE, (uint32_t)ring);
      host_write(REG_CP_RING_SIZE, 64);
      host_write(REG_CP_FENCE_SEQ_LO, (uint32_t)seq);
      host_write(REG_CP_FENCE_SEQ_HI, (uint32_t)(seq >> 32));
      host_write(REG_CP_ENABLE, 1);
      host_write(REG_CP_RING_TAIL, 16);
      const uint64_t t0 = cycle_count;
      bool done = false;
      while (cycle_count - t0 < max_cycles) {
        step();
        if ((cycle_count & 0x3f) == 0 && host_read(REG_CP_RING_HEAD) >= 16u) {
          const uint64_t ack =
              (uint64_t)host_read(REG_CP_FENCE_ACK_LO) |
              ((uint64_t)host_read(REG_CP_FENCE_ACK_HI) << 32);
          if (ack >= seq) { done = true; break; }
        }
      }
      if (!done) {
        fprintf(stderr, "script: fence TIMEOUT after %llu cycles (head=0x%x status=0x%x)\n",
                (unsigned long long)(cycle_count - t0),
                host_read(REG_CP_RING_HEAD), host_read(0x01b0));
        return false;
      }
      host_write(REG_CP_ENABLE, 0);
      l2_sync();
      const uint64_t ack =
          (uint64_t)host_read(REG_CP_FENCE_ACK_LO) |
          ((uint64_t)host_read(REG_CP_FENCE_ACK_HI) << 32);
      fprintf(stderr,
              "script: fence done in %llu cycles (head=0x%x cp_ack=%llu)\n",
              (unsigned long long)(cycle_count - t0), host_read(REG_CP_RING_HEAD),
              (unsigned long long)ack);
      if (ack < seq) return false;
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
    } else if (cmd == "X" || cmd == "Y") {
      // Wait for a host-visible register condition:
      //   X <addr> <mask> <value> [maxCycles]   (read & mask) == value
      //   Y <addr> <mask> <value> [maxCycles]   (read & mask) >= value
      // This is how a script waits for a CP context boundary without a
      // hard-coded sleep. `maxCycles` defaults to the simulator limit.
      std::string as, ms, vs;
      if (!(ss >> as >> ms >> vs)) {
        fprintf(stderr, "script %d: bad %s\n", lineno, cmd.c_str());
        return false;
      }
      const uint16_t addr = (uint16_t)std::strtoull(as.c_str(), nullptr, 0);
      const uint32_t mask = (uint32_t)std::strtoull(ms.c_str(), nullptr, 0);
      const uint32_t want = (uint32_t)std::strtoull(vs.c_str(), nullptr, 0);
      std::string cs;
      uint64_t limit = max_cycles;
      if (ss >> cs) limit = std::strtoull(cs.c_str(), nullptr, 0);
      uint64_t t0 = cycle_count;
      bool ok = false;
      while (cycle_count - t0 < limit) {
        const uint32_t got = host_read(addr) & mask;
        if (cmd == "X" ? (got == want) : (got >= want)) { ok = true; break; }
        step();
      }
      if (!ok) {
        fprintf(stderr, "script: %s TIMEOUT addr=0x%x mask=0x%x want=0x%x got=0x%x\n",
                cmd.c_str(), addr, mask, want, host_read(addr) & mask);
        return false;
      }
      fprintf(stderr, "script: %s addr=0x%x -> 0x%x after %llu cycles\n",
              cmd.c_str(), addr, host_read(addr) & mask,
              (unsigned long long)(cycle_count - t0));
    } else if (cmd == "RG") {
      // Print one host register (evidence for a directed script).
      std::string as;
      if (!(ss >> as)) { fprintf(stderr, "script %d: bad RG\n", lineno); return false; }
      const uint16_t addr = (uint16_t)std::strtoull(as.c_str(), nullptr, 0);
      fprintf(stderr, "reg[0x%04x]=0x%x (%u)\n", addr, host_read(addr),
              host_read(addr));
    } else if (cmd == "RM") {
      // Print one backing-store word (directed memory side-effect evidence).
      std::string as;
      if (!(ss >> as)) { fprintf(stderr, "script %d: bad RM\n", lineno); return false; }
      const uint64_t addr = std::strtoull(as.c_str(), nullptr, 0);
      fprintf(stderr, "mem[0x%llx]=0x%x (%u)\n",
              (unsigned long long)addr, get_word(addr), get_word(addr));
    } else if (cmd == "E") {
      // The script drives the CP directly; do not require the legacy host
      // grid STATUS bit at exit.
      scriptCpOnly = true;
    } else if (cmd == "FW") {
      std::string p;
      if (!(ss >> p)) { fprintf(stderr, "script %d: bad FW\n", lineno); return false; }
      if (!load_gpu_fw(p)) return false;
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

// ---------------------------------------------------------------- perf trace
// Read the whole performance window after the run and write the JSON consumed
// by tools/perf/aurora_perf.py (schema "aurora.perf.v1"). The reads happen
// after the completion status was already sampled, so they never perturb a
// measured kernel; the JSON records `sim_cycles` as of entry.
static std::string json_escape(const std::string &s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char ch : s) {
    switch (ch) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if ((unsigned char)ch < 0x20) {
          char buf[8];
          snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char)ch);
          o += buf;
        } else {
          o += ch;
        }
    }
  }
  return o;
}

static std::string base_name(const std::string &p) {
  auto slash = p.find_last_of("/\\");
  return slash == std::string::npos ? p : p.substr(slash + 1);
}

struct PerfWg {
  uint32_t wg = 0;
  uint32_t cu = 0;
  uint32_t kernel = 0;
  uint32_t flags = 0;
  uint64_t start = 0;
  uint64_t end = 0;
};

struct SchedShellPerf {
  bool enabled = false;
  uint32_t cfg = 0;
  uint32_t eligible[4] = {0, 0, 0, 0};
  uint32_t grants[4] = {0, 0, 0, 0};
  uint32_t issues[4] = {0, 0, 0, 0};
  uint32_t stalls[4] = {0, 0, 0, 0};
};

struct RfWavePerf {
  bool enabled = false;
  uint32_t cfg = 0;
  uint32_t stats[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

struct PerfCu {
  uint32_t cycles_active = 0, warps_active = 0, issued = 0, issue_slots = 0;
  uint32_t sched_bubble = 0, mem_stall = 0, bar_stall = 0, fetch_stall = 0;
  uint32_t exec_cycles = 0;
  uint32_t branches = 0, fp_insts = 0, mem_insts = 0, alu_insts = 0;
  uint32_t misc_insts = 0, mma_insts = 0, tex_insts = 0, sys_insts = 0;
  uint32_t wg_done = 0;
  uint32_t warp_issued[8] = {0};
  uint32_t trace_count = 0, trace_cap = 0, trace_overflow = 0;
  uint32_t l1_read_reqs = 0, l1_read_hits = 0, l1_write_reqs = 0;
  uint32_t l1_atomic_reqs = 0, l1_mem_reqs = 0, l1_mem_bytes = 0;
  uint32_t i_reqs = 0, i_hits = 0, i_mem_reqs = 0, i_mem_bytes = 0;
  uint32_t sb_dispatches = 0, sb_completes = 0, sb_pending = 0, sb_max_pending = 0;
  uint32_t sched_eligible = 0, sched_grants = 0;
  uint32_t smem_bank_conflicts = 0, smem_bank_accesses = 0;
  uint32_t smem_bank_cycles = 0, smem_warp_accesses = 0;
  std::vector<std::pair<uint32_t, uint32_t>> pc_hist;  // (pc, count)
};

static bool capture_perf(const std::string &path, bool print) {
  const uint64_t sim_cycles = cycle_count;
  const uint32_t num_cu = host_read(REG_PERF_NUM_CU);
  const uint32_t warps = host_read(REG_PERF_WARPS_PER_CU);
  const uint32_t lanes = host_read(REG_PERF_LANES);
  const uint32_t cluster_info = host_read(REG_CLUSTER_INFO);
  const uint32_t cluster_cus = cluster_info & 0xffu;
  const uint32_t num_clusters = (cluster_info >> 8) & 0xffu;
  if (!num_cu || !warps || !lanes) {
    fprintf(stderr, "perf: performance window not present "
                    "(num_cu=%u warps=%u lanes=%u)\n", num_cu, warps, lanes);
    return false;
  }
  const uint32_t trace_cap = host_read(REG_PERF_TRACE_CAP);
  const uint32_t trace_overflow = host_read(REG_PERF_TRACE_OVERFLOW);

  const uint32_t g_grid_cycles = host_read(REG_PERF_CYCLES);
  const uint32_t g_issued = host_read(REG_PERF_ISSUED);
  const uint32_t g_issue_slots = host_read(REG_PERF_ISSUE_SLOTS);
  const uint32_t g_sched = host_read(REG_PERF_SCHED_BUBBLE);
  const uint32_t g_mem = host_read(REG_PERF_MEM_STALL);
  const uint32_t g_bar = host_read(REG_PERF_BAR_STALL);
  const uint32_t g_fetch = host_read(REG_PERF_FETCH_STALL);
  const uint32_t g_exec = host_read(REG_PERF_EXEC_CYCLES);
  const uint32_t g_branch = host_read(REG_PERF_BRANCHES);
  const uint32_t g_fp = host_read(REG_PERF_FP_INSTS);
  const uint32_t g_meminst = host_read(REG_PERF_MEM_INSTS);
  const uint32_t g_alu = host_read(REG_PERF_ALU_INSTS);
  const uint32_t g_misc = host_read(REG_PERF_MISC_INSTS);
  const uint32_t g_mma = host_read(REG_PERF_MMA_INSTS);
  const uint32_t g_tex = host_read(REG_PERF_TEX_INSTS);
  const uint32_t g_sys = host_read(REG_PERF_SYS_INSTS);
  const uint32_t g_warp_active = host_read(REG_PERF_WARPS_ACTIVE);
  const uint32_t g_kernels = host_read(REG_PERF_KERNELS);
  const uint32_t g_last_cycles = host_read(REG_PERF_LAST_KERNEL_CYCLES);
  const uint32_t g_fence_cycles = host_read(REG_PERF_FENCE_CYCLES);
  const uint32_t g_last_grid = host_read(REG_PERF_LAST_GRID);
  const uint32_t g_last_block = host_read(REG_PERF_LAST_BLOCK);
  const uint32_t g_kernel_id = host_read(REG_PERF_KERNEL_ID);
  const uint32_t g_mem_reqs = host_read(REG_PERF_MEM_REQS);
  const uint32_t g_mem_reads = host_read(REG_PERF_MEM_READS);
  const uint32_t g_mem_writes = host_read(REG_PERF_MEM_WRITES);
  const uint32_t g_mem_read_bytes = host_read(REG_PERF_MEM_READ_BYTES);
  const uint32_t g_mem_write_bytes = host_read(REG_PERF_MEM_WRITE_BYTES);
  const uint32_t g_l1_read_reqs = host_read(REG_PERF_L1_READ_REQS);
  const uint32_t g_l1_read_hits = host_read(REG_PERF_L1_READ_HITS);
  const uint32_t g_l1_write_reqs = host_read(REG_PERF_L1_WRITE_REQS);
  const uint32_t g_l1_atomic_reqs = host_read(REG_PERF_L1_ATOMIC_REQS);
  const uint32_t g_l1_mem_reqs = host_read(REG_PERF_L1_MEM_REQS);
  const uint32_t g_l1_mem_bytes = host_read(REG_PERF_L1_MEM_BYTES);
  const uint32_t g_l1_misses = host_read(REG_L1_READ_MISSES);
  const uint32_t g_l1_write_hits = host_read(REG_L1_WRITE_HITS);
  const uint32_t g_l1_sector_reads = host_read(REG_L1_SECTOR_READS);
  const uint32_t g_l1_sector_hits = host_read(REG_L1_SECTOR_HITS);
  const uint32_t g_l1_sector_misses = host_read(REG_L1_SECTOR_MISSES);
  const uint32_t g_l1_evictions = host_read(REG_L1_EVICTIONS);
  const uint32_t g_l1_mshr_allocs = host_read(REG_L1_MSHR_ALLOCS);
  const uint32_t g_l1_mshr_merges = host_read(REG_L1_MSHR_MERGES);
  const uint32_t g_l1_mshr_full = host_read(REG_L1_MSHR_FULL);
  const uint32_t g_l1_hum = host_read(REG_L1_HIT_UNDER_MISS);
  const uint32_t g_l1_sets = host_read(REG_L1_SETS);
  const uint32_t g_l1_ways = host_read(REG_L1_WAYS);
  const uint32_t g_l1_mshr = host_read(REG_L1_MSHR_ENTRIES);
  const uint32_t g_l1_sector_bytes = host_read(REG_L1_SECTOR_BYTES);
  const uint32_t g_l1_line_bytes = host_read(REG_L1_LINE_BYTES);
  const uint32_t g_i_reqs = host_read(REG_PERF_I_REQS);
  const uint32_t g_i_hits = host_read(REG_PERF_I_HITS);
  const uint32_t g_i_mem_reqs = host_read(REG_PERF_I_MEM_REQS);
  const uint32_t g_i_mem_bytes = host_read(REG_PERF_I_MEM_BYTES);
  // G3.5 v2 aggregate L1I counters/geometry.
  const uint32_t g_i_misses = host_read(REG_L1I_MISSES);
  const uint32_t g_i_mshr_allocs = host_read(REG_L1I_MSHR_ALLOCS);
  const uint32_t g_i_mshr_merges = host_read(REG_L1I_MSHR_MERGES);
  const uint32_t g_i_mshr_full = host_read(REG_L1I_MSHR_FULL);
  const uint32_t g_i_hum = host_read(REG_L1I_HIT_UNDER_MISS);
  const uint32_t g_i_line_fills = host_read(REG_L1I_LINE_FILLS);
  const uint32_t g_i_evictions = host_read(REG_L1I_EVICTIONS);
  const uint32_t g_i_sets = host_read(REG_L1I_SETS);
  const uint32_t g_i_ways = host_read(REG_L1I_WAYS);
  const uint32_t g_i_mshr = host_read(REG_L1I_MSHR_ENTRIES);
  const uint32_t g_i_line_bytes = host_read(REG_L1I_LINE_BYTES);
  // Shared-L2 counters (all zero when the build has no L2 or it is disabled).
  const uint32_t g_l2_ctl = host_read(REG_L2_CTL);
  const uint32_t g_l2_status = host_read(REG_L2_STATUS);
  const uint32_t l2_enabled = g_l2_ctl & 1u;
  const uint32_t g_l2_reqs = host_read(REG_L2_REQUESTS);
  const uint32_t g_l2_reads = host_read(REG_L2_READS);
  const uint32_t g_l2_read_hits = host_read(REG_L2_READ_HITS);
  const uint32_t g_l2_read_misses = host_read(REG_L2_READ_MISSES);
  const uint32_t g_l2_writes = host_read(REG_L2_WRITES);
  const uint32_t g_l2_write_hits = host_read(REG_L2_WRITE_HITS);
  const uint32_t g_l2_write_misses = host_read(REG_L2_WRITE_MISSES);
  const uint32_t g_l2_atomics = host_read(REG_L2_ATOMICS);
  const uint32_t g_l2_writebacks = host_read(REG_L2_WRITEBACKS);
  const uint32_t g_l2_mem_reqs = host_read(REG_L2_MEM_REQS);
  const uint32_t g_l2_mem_reads = host_read(REG_L2_MEM_READS);
  const uint32_t g_l2_mem_writes = host_read(REG_L2_MEM_WRITES);
  const uint32_t g_l2_mem_read_bytes = host_read(REG_L2_MEM_READ_BYTES);
  const uint32_t g_l2_mem_write_bytes = host_read(REG_L2_MEM_WRITE_BYTES);
  const uint32_t g_l2_flush_cycles = host_read(REG_L2_FLUSH_CYCLES);
  const uint32_t g_l2_lines = host_read(REG_L2_LINES);
  const uint32_t g_l2_line_bytes = host_read(REG_L2_LINE_BYTES);
  const uint32_t g_l2_sets = host_read(REG_L2_SETS);
  const uint32_t g_l2_ways = host_read(REG_L2_WAYS);
  const uint32_t g_l2_mshr = host_read(REG_L2_MSHR_ENTRIES);
  const uint32_t g_l2_mshr_allocs = host_read(REG_L2_MSHR_ALLOCS);
  const uint32_t g_l2_mshr_merges = host_read(REG_L2_MSHR_MERGES);
  const uint32_t g_l2_mshr_full = host_read(REG_L2_MSHR_FULL);
  const uint32_t g_l2_hum = host_read(REG_L2_HIT_UNDER_MISS);
  const uint32_t g_l2_evictions = host_read(REG_L2_EVICTIONS);
  const uint32_t g_sb_pending = host_read(REG_PERF_SB_PENDING_CYCLES);
  const uint32_t g_sched_eligible = host_read(REG_PERF_SCHED_ELIGIBLE);
  const uint32_t g_smem_bank_conflicts = host_read(REG_PERF_SMEM_BANK_CONFLICTS);
  const uint32_t g_gpu_fence_ops = host_read(REG_PERF_GPU_FENCE_OPS);
  const uint32_t g_gpu_fence_wait = host_read(REG_PERF_GPU_FENCE_WAIT_CYCLES);
  const uint32_t g_rf_cfg = host_read(REG_RF_CFG);
  const uint32_t g_rf_ctl = host_read(REG_RF_CTL);
  const uint32_t g_rf_reads = host_read(REG_RF_READS);
  const uint32_t g_rf_uniform = host_read(REG_RF_UNIFORM_READS);
  const uint32_t g_rf_conflicts = host_read(REG_RF_BANK_CONFLICTS);
  const uint32_t g_rf_conflict_cycles = host_read(REG_RF_CONFLICT_CYCLES);
  const uint32_t g_rf_collect_cycles = host_read(REG_RF_COLLECT_CYCLES);
  const uint32_t g_rf_entered = host_read(REG_RF_COLLECTOR_ENTERED);
  const uint32_t g_rf_issued = host_read(REG_RF_COLLECTOR_ISSUED);
  const uint32_t g_rf_bypass = host_read(REG_RF_COLLECTOR_BYPASS);
  const uint32_t g_rf_stalls = host_read(REG_RF_COLLECTOR_STALLS);
  const uint32_t g_rf_discards = host_read(REG_RF_COLLECTOR_DISCARDS);
  const uint32_t g_rf_banked_writes = host_read(REG_RF_BANKED_WRITES);
  const uint32_t g_rf_last_info = host_read(REG_RF_LAST_INFO);
#ifdef AURORA_SCALE_OUT
  const uint32_t g_scale_cap = host_read(REG_SCALAR_CAP);
  const uint32_t g_scale_cfg = host_read(REG_SCALAR_CFG);
  const uint32_t g_scale_ctl = host_read(REG_SCALAR_CTL);
  const uint32_t g_scale_status = host_read(REG_SCALAR_STATUS);
  const uint32_t g_scale_insts = host_read(REG_SCALAR_INSTS);
  const uint32_t g_scale_reads = host_read(REG_SCALAR_READS);
  const uint32_t g_scale_exports = host_read(REG_SCALAR_EXPORTS);
  const uint32_t g_scale_export_stalls = host_read(REG_SCALAR_EXPORT_STALLS);
  const uint32_t g_scale_rejects = host_read(REG_SCALAR_REJECTS);
  const uint32_t g_scale_inst_rejects = host_read(REG_SCALAR_INST_REJECTS);
  const uint32_t g_scale_last_info = host_read(REG_SCALAR_LAST_INFO);
  const uint32_t g_scale_accepted = host_read(REG_SCALAR_ACCEPTED);
  const uint32_t g_scale_popped = host_read(REG_SCALAR_POPPED);
  const uint32_t g_scale_occupancy = host_read(REG_SCALAR_OCCUPANCY);
#endif
  SchedShellPerf sched_shell;
#ifdef AURORA_SCHED_SHELL
  // A3.4a opt-in multi-scheduler shell evidence comes from the optional
  // top-level debug port (no new MMIO window; default builds omit the port).
  sched_shell.enabled = true;
  sched_shell.cfg = dut->io_schedShellCfg;
  sched_shell.eligible[0] = dut->io_schedShellStats_0;
  sched_shell.eligible[1] = dut->io_schedShellStats_1;
  sched_shell.eligible[2] = dut->io_schedShellStats_2;
  sched_shell.eligible[3] = dut->io_schedShellStats_3;
  sched_shell.grants[0] = dut->io_schedShellStats_4;
  sched_shell.grants[1] = dut->io_schedShellStats_5;
  sched_shell.grants[2] = dut->io_schedShellStats_6;
  sched_shell.grants[3] = dut->io_schedShellStats_7;
  sched_shell.issues[0] = dut->io_schedShellStats_8;
  sched_shell.issues[1] = dut->io_schedShellStats_9;
  sched_shell.issues[2] = dut->io_schedShellStats_10;
  sched_shell.issues[3] = dut->io_schedShellStats_11;
  sched_shell.stalls[0] = dut->io_schedShellStats_12;
  sched_shell.stalls[1] = dut->io_schedShellStats_13;
  sched_shell.stalls[2] = dut->io_schedShellStats_14;
  sched_shell.stalls[3] = dut->io_schedShellStats_15;
#endif
  RfWavePerf rf_wave;
#ifdef AURORA_RF_WAVE
  // A3.4b opt-in extended 64-GPR/wave64 RF evidence from optional top debug
  // ports (no new MMIO window; omitted from the default top ABI).
  rf_wave.enabled = true;
  rf_wave.cfg = dut->io_rfWaveCfg;
  rf_wave.stats[0] = dut->io_rfWaveStats_0;
  rf_wave.stats[1] = dut->io_rfWaveStats_1;
  rf_wave.stats[2] = dut->io_rfWaveStats_2;
  rf_wave.stats[3] = dut->io_rfWaveStats_3;
  rf_wave.stats[4] = dut->io_rfWaveStats_4;
  rf_wave.stats[5] = dut->io_rfWaveStats_5;
  rf_wave.stats[6] = dut->io_rfWaveStats_6;
  rf_wave.stats[7] = dut->io_rfWaveStats_7;
#endif

  std::vector<PerfCu> cus(num_cu);
  std::vector<PerfWg> wgs;
  std::map<uint32_t, uint64_t> pc_merge;
  for (uint32_t cu = 0; cu < num_cu; cu++) {
    const uint16_t base = (uint16_t)(REG_PERF_CU_BASE + cu * PERF_CU_STRIDE);
    PerfCu &c = cus[cu];
    c.cycles_active = host_read(base + PERF_CU_CYCLES);
    c.warps_active = host_read(base + PERF_CU_WARPS_ACTIVE);
    c.issued = host_read(base + PERF_CU_ISSUED);
    c.issue_slots = host_read(base + PERF_CU_ISSUE_SLOTS);
    c.sched_bubble = host_read(base + PERF_CU_SCHED_BUBBLE);
    c.mem_stall = host_read(base + PERF_CU_MEM_STALL);
    c.bar_stall = host_read(base + PERF_CU_BAR_STALL);
    c.fetch_stall = host_read(base + PERF_CU_FETCH_STALL);
    c.exec_cycles = host_read(base + PERF_CU_EXEC_CYCLES);
    c.branches = host_read(base + PERF_CU_BRANCHES);
    c.fp_insts = host_read(base + PERF_CU_FP_INSTS);
    c.mem_insts = host_read(base + PERF_CU_MEM_INSTS);
    c.alu_insts = host_read(base + PERF_CU_ALU_INSTS);
    c.misc_insts = host_read(base + PERF_CU_MISC_INSTS);
    c.mma_insts = host_read(base + PERF_CU_MMA_INSTS);
    c.tex_insts = host_read(base + PERF_CU_TEX_INSTS);
    c.sys_insts = host_read(base + PERF_CU_SYS_INSTS);
    c.wg_done = host_read(base + PERF_CU_WG_DONE);
    for (uint32_t w = 0; w < 8 && w < warps; w++)
      c.warp_issued[w] = host_read((uint16_t)(base + PERF_CU_WARP_ISSUED + 4 * w));
    c.trace_count = host_read(base + PERF_CU_TRACE_COUNT);
    c.trace_cap = host_read(base + PERF_CU_TRACE_CAP);
    c.trace_overflow = host_read(base + PERF_CU_TRACE_OVERFLOW);
    for (uint32_t i = 0; i < c.trace_count && i < c.trace_cap; i++) {
      host_write((uint16_t)(base + PERF_CU_TRACE_INDEX), i);
      PerfWg wg;
      wg.wg = host_read(base + PERF_CU_TRACE_WG);
      uint32_t kf = host_read(base + PERF_CU_TRACE_KERNEL);
      wg.kernel = kf & 0xff;
      wg.flags = (kf >> 8) & 0xff;
      wg.cu = cu;
      wg.start = (uint64_t)host_read(base + PERF_CU_TRACE_START_LO) |
                 ((uint64_t)host_read(base + PERF_CU_TRACE_START_HI) << 32);
      wg.end = (uint64_t)host_read(base + PERF_CU_TRACE_END_LO) |
               ((uint64_t)host_read(base + PERF_CU_TRACE_END_HI) << 32);
      wgs.push_back(wg);
    }
    for (uint32_t i = 0; i < 64; i++) {
      host_write((uint16_t)(base + PERF_CU_PC_INDEX), i);
      const uint32_t tag = host_read(base + PERF_CU_PC_TAG);
      const uint32_t cnt = host_read(base + PERF_CU_PC_COUNT);
      if (cnt) {
        c.pc_hist.push_back({tag, cnt});
        pc_merge[tag] += cnt;
      }
    }
    c.l1_read_reqs = host_read(base + PERF_CU_L1_READ_REQS);
    c.l1_read_hits = host_read(base + PERF_CU_L1_READ_HITS);
    c.l1_write_reqs = host_read(base + PERF_CU_L1_WRITE_REQS);
    c.l1_atomic_reqs = host_read(base + PERF_CU_L1_ATOMIC_REQS);
    c.l1_mem_reqs = host_read(base + PERF_CU_L1_MEM_REQS);
    c.l1_mem_bytes = host_read(base + PERF_CU_L1_MEM_BYTES);
    c.i_reqs = host_read(base + PERF_CU_I_REQS);
    c.i_hits = host_read(base + PERF_CU_I_HITS);
    c.i_mem_reqs = host_read(base + PERF_CU_I_MEM_REQS);
    c.i_mem_bytes = host_read(base + PERF_CU_I_MEM_BYTES);
    c.sb_dispatches = host_read(base + PERF_CU_SB_DISPATCHES);
    c.sb_completes = host_read(base + PERF_CU_SB_COMPLETES);
    c.sb_pending = host_read(base + PERF_CU_SB_PENDING);
    c.sb_max_pending = host_read(base + PERF_CU_SB_MAX_PENDING);
    c.sched_eligible = host_read(base + PERF_CU_SCHED_ELIGIBLE);
    c.sched_grants = host_read(base + PERF_CU_SCHED_GRANTS);
    c.smem_bank_conflicts = host_read(base + PERF_CU_SMEM_BANK_CONFLICTS);
    c.smem_bank_accesses = host_read(base + PERF_CU_SMEM_BANK_ACCESSES);
    c.smem_bank_cycles = host_read(base + PERF_CU_SMEM_BANK_CYCLES);
    c.smem_warp_accesses = host_read(base + PERF_CU_SMEM_WARP_ACCESSES);
  }
  uint64_t g_cycles = 0;
  for (const PerfCu &c : cus) g_cycles += c.cycles_active;
  std::sort(wgs.begin(), wgs.end(), [](const PerfWg &a, const PerfWg &b) {
    if (a.start != b.start) return a.start < b.start;
    return a.wg < b.wg;
  });
  uint64_t span_start = 0, span_end = 0;
  if (!wgs.empty()) {
    span_start = wgs.front().start;
    span_end = wgs.front().end;
    for (auto &w : wgs) span_end = std::max(span_end, w.end);
  }
  // Cycle stamps are inclusive: a workgroup launched at `start` and completed
  // at `end` occupies end-start+1 cycles.
  const uint64_t span = span_end >= span_start && !wgs.empty()
      ? span_end - span_start + 1 : 0;
  const uint64_t idle = span * num_cu > g_cycles ? span * num_cu - g_cycles : 0;
  const double l1_hit = g_l1_read_reqs ? (double)g_l1_read_hits / g_l1_read_reqs : 0.0;
  const double i_hit = g_i_reqs ? (double)g_i_hits / g_i_reqs : 0.0;
  const double l2_hit = g_l2_reads ? (double)g_l2_read_hits / g_l2_reads : 0.0;

  if (print) {
    fprintf(stderr,
            "perf: sm_active=%llu grid_cycles=%u issued=%u issue_rate=%.3f warps_active=%u "
            "stalls(no_ready=%u mem=%u barrier=%u icache=%u) wgs=%zu "
            "l1_hit=%.3f l2_hit=%.3f mem_read=%uB mem_write=%uB\n",
            (unsigned long long)g_cycles, g_grid_cycles, g_issued,
            g_cycles ? (double)g_issued / g_cycles : 0.0,
            g_warp_active, g_sched, g_mem, g_bar, g_fetch, wgs.size(), l1_hit, l2_hit,
            g_mem_read_bytes, g_mem_write_bytes);
  }
  if (path.empty()) return true;

  std::ofstream f(path);
  if (!f) {
    fprintf(stderr, "perf: cannot write %s\n", path.c_str());
    return false;
  }
  std::ostringstream o;
  o << "{\n";
  o << "  \"schema\": \"aurora.perf.v1\",\n";
  o << "  \"meta\": {\n";
  o << "    \"tool\": \"aurora_sim\",\n";
  o << "    \"image\": \"" << json_escape(opt.image) << "\",\n";
  o << "    \"script\": \"" << json_escape(opt.script) << "\",\n";
  o << "    \"kernel\": \"" << json_escape(base_name(opt.image)) << "\",\n";
  o << "    \"grid\": " << g_last_grid << ",\n";
  o << "    \"block\": " << g_last_block << ",\n";
  o << "    \"cycles\": " << g_grid_cycles << ",\n";
  o << "    \"kernels\": " << g_kernels << ",\n";
  o << "    \"last_kernel_cycles\": " << g_last_cycles << ",\n";
  o << "    \"fence_cycles\": " << g_fence_cycles << ",\n";
  o << "    \"kernel_id\": " << g_kernel_id << ",\n";
  o << "    \"sim_cycles\": " << sim_cycles << ",\n";
  o << "    \"gpu_span_start\": " << span_start << ",\n";
  o << "    \"gpu_span_end\": " << span_end << ",\n";
  o << "    \"trace_capacity\": " << trace_cap << ",\n";
  o << "    \"trace_overflow\": " << (trace_overflow ? "true" : "false") << "\n";
  o << "  },\n";
  o << "  \"config\": {\"num_cus\": " << num_cu << ", \"cluster_cus\": "
    << cluster_cus << ", \"num_clusters\": " << num_clusters
    << ", \"warps_per_cu\": " << warps
    << ", \"lanes\": " << lanes << ", \"trace_capacity\": " << trace_cap << "},\n";
  o << "  \"metrics\": {\n";
  o << "    \"sm__cycles_active\": " << g_cycles << ",\n";
  o << "    \"sm__cycles_grid\": " << g_grid_cycles << ",\n";
  o << "    \"sm__cycles_elapsed\": " << span << ",\n";
  o << "    \"sm__cycles_idle\": " << idle << ",\n";
  o << "    \"smsp__inst_executed\": " << g_issued << ",\n";
  o << "    \"smsp__inst_executed_op_alu\": " << g_alu << ",\n";
  o << "    \"smsp__inst_executed_op_fp32\": " << g_fp << ",\n";
  o << "    \"smsp__inst_executed_op_lsu\": " << g_meminst << ",\n";
  o << "    \"smsp__inst_executed_op_branch\": " << g_branch << ",\n";
  o << "    \"smsp__inst_executed_op_misc\": " << g_misc << ",\n";
  o << "    \"smsp__inst_executed_op_mma\": " << g_mma << ",\n";
  o << "    \"smsp__inst_executed_op_tex\": " << g_tex << ",\n";
  o << "    \"smsp__inst_executed_op_sys\": " << g_sys << ",\n";
  o << "    \"smsp__issue_active\": " << g_issued << ",\n";
  o << "    \"smsp__issue_slots_available\": " << g_issue_slots << ",\n";
  o << "    \"smsp__warps_active\": " << g_warp_active << ",\n";
  o << "    \"smsp__warps_launched\": " << (uint64_t)warps * wgs.size() << ",\n";
  o << "    \"smsp__warp_issue_stalled_no_ready\": " << g_sched << ",\n";
  o << "    \"smsp__warp_issue_stalled_long_scoreboard\": " << g_mem << ",\n";
  o << "    \"smsp__warp_issue_stalled_barrier\": " << g_bar << ",\n";
  o << "    \"smsp__warp_issue_stalled_icache\": " << g_fetch << ",\n";
  o << "    \"smsp__warp_issue_stalled_branch_resolving\": 0,\n";
  o << "    \"sm__cycles_exec\": " << g_exec << ",\n";
  o << "    \"l1tex__t_requests_pipe_lsu_mem_global_op_ld\": " << g_l1_read_reqs << ",\n";
  o << "    \"l1tex__t_requests_pipe_lsu_mem_global_op_st\": " << g_l1_write_reqs << ",\n";
  o << "    \"l1tex__t_requests_pipe_lsu_mem_global_op_atom\": " << g_l1_atomic_reqs << ",\n";
  o << "    \"l1tex__t_requests_pipe_lsu\": " << g_l1_read_reqs + g_l1_write_reqs + g_l1_atomic_reqs << ",\n";
  o << "    \"l1tex__t_hit_count_pipe_lsu\": " << g_l1_read_hits << ",\n";
  o << "    \"l1tex__t_hit_rate_pipe_lsu\": " << l1_hit << ",\n";
  o << "    \"l1tex__t_mem_requests_pipe_lsu\": " << g_l1_mem_reqs << ",\n";
  o << "    \"l1tex__t_bytes_pipe_lsu\": " << g_l1_mem_bytes << ",\n";
  o << "    \"l1tex__t_sectors_pipe_lsu\": " << g_l1_mem_bytes / 32 << ",\n";
  o << "    \"l1tex__t_miss_count_pipe_lsu\": " << g_l1_misses << ",\n";
  o << "    \"l1tex__t_write_hit_count_pipe_lsu\": " << g_l1_write_hits << ",\n";
  o << "    \"l1tex__t_sector_reads_pipe_lsu\": " << g_l1_sector_reads << ",\n";
  o << "    \"l1tex__t_sector_hits_pipe_lsu\": " << g_l1_sector_hits << ",\n";
  o << "    \"l1tex__t_sector_misses_pipe_lsu\": " << g_l1_sector_misses << ",\n";
  o << "    \"l1tex__t_evictions_pipe_lsu\": " << g_l1_evictions << ",\n";
  o << "    \"l1tex__t_mshr_allocs_pipe_lsu\": " << g_l1_mshr_allocs << ",\n";
  o << "    \"l1tex__t_mshr_merges_pipe_lsu\": " << g_l1_mshr_merges << ",\n";
  o << "    \"l1tex__t_mshr_full_cycles_pipe_lsu\": " << g_l1_mshr_full << ",\n";
  o << "    \"l1tex__t_hit_under_miss_pipe_lsu\": " << g_l1_hum << ",\n";
  o << "    \"l1tex__data_sets_pipe_lsu\": " << g_l1_sets << ",\n";
  o << "    \"l1tex__data_ways_pipe_lsu\": " << g_l1_ways << ",\n";
  o << "    \"l1tex__data_mshr_entries_pipe_lsu\": " << g_l1_mshr << ",\n";
  o << "    \"l1tex__data_sector_bytes_pipe_lsu\": " << g_l1_sector_bytes << ",\n";
  o << "    \"l1tex__data_line_bytes_pipe_lsu\": " << g_l1_line_bytes << ",\n";
  o << "    \"smsp__inst_fetch_requests\": " << g_i_reqs << ",\n";
  o << "    \"smsp__inst_fetch_hits\": " << g_i_hits << ",\n";
  o << "    \"smsp__inst_fetch_hit_rate\": " << i_hit << ",\n";
  o << "    \"smsp__inst_fetch_mem_requests\": " << g_i_mem_reqs << ",\n";
  o << "    \"smsp__inst_fetch_bytes\": " << g_i_mem_bytes << ",\n";
  o << "    \"smsp__inst_fetch_misses\": " << g_i_misses << ",\n";
  o << "    \"smsp__inst_fetch_line_fills\": " << g_i_line_fills << ",\n";
  o << "    \"smsp__inst_fetch_evictions\": " << g_i_evictions << ",\n";
  o << "    \"smsp__inst_fetch_mshr_allocs\": " << g_i_mshr_allocs << ",\n";
  o << "    \"smsp__inst_fetch_mshr_merges\": " << g_i_mshr_merges << ",\n";
  o << "    \"smsp__inst_fetch_mshr_full_cycles\": " << g_i_mshr_full << ",\n";
  o << "    \"smsp__inst_fetch_hit_under_miss\": " << g_i_hum << ",\n";
  o << "    \"smsp__inst_fetch_sets\": " << g_i_sets << ",\n";
  o << "    \"smsp__inst_fetch_ways\": " << g_i_ways << ",\n";
  o << "    \"smsp__inst_fetch_mshr_entries\": " << g_i_mshr << ",\n";
  o << "    \"smsp__inst_fetch_line_bytes\": " << g_i_line_bytes << ",\n";
  // `lts__*` are L2-level metrics; `dram__*` are the external memory port.
  // With the L2 disabled the two boundaries coincide (pre-G4 semantics).
  o << "    \"lts__t_requests\": "
    << (l2_enabled ? g_l2_reqs : g_mem_reqs) << ",\n";
  o << "    \"lts__t_hit_count\": " << g_l2_read_hits << ",\n";
  o << "    \"lts__t_miss_count\": " << g_l2_read_misses << ",\n";
  o << "    \"lts__t_writebacks\": " << g_l2_writebacks << ",\n";
  o << "    \"lts__t_atomics\": " << g_l2_atomics << ",\n";
  o << "    \"lts__t_sectors\": "
    << (uint64_t)(l2_enabled ? g_l2_mem_read_bytes + g_l2_mem_write_bytes
                             : g_mem_read_bytes + g_mem_write_bytes) / 32 << ",\n";
  o << "    \"dram__bytes_read\": " << g_mem_read_bytes << ",\n";
  o << "    \"dram__bytes_write\": " << g_mem_write_bytes << ",\n";
  o << "    \"smsp__scoreboard_pending_cycles\": " << g_sb_pending << ",\n";
  o << "    \"smsp__scheduler_eligible_warp_cycles\": " << g_sched_eligible << ",\n";
  o << "    \"smsp__membar_gpu_ops\": " << g_gpu_fence_ops << ",\n";
  o << "    \"smsp__membar_gpu_wait_cycles\": " << g_gpu_fence_wait << ",\n";
  o << "    \"l1tex__data_bank_conflicts_pipe_lsu\": " << g_smem_bank_conflicts << "\n";
  o << "  },\n";
  o << "  \"l2\": {\n";
  o << "    \"enabled\": " << (l2_enabled ? "true" : "false") << ",\n";
  o << "    \"lines\": " << g_l2_lines << ",\n";
  o << "    \"line_bytes\": " << g_l2_line_bytes << ",\n";
  o << "    \"sets\": " << g_l2_sets << ",\n";
  o << "    \"ways\": " << g_l2_ways << ",\n";
  o << "    \"mshr_entries\": " << g_l2_mshr << ",\n";
  o << "    \"mshr_allocs\": " << g_l2_mshr_allocs << ",\n";
  o << "    \"mshr_merges\": " << g_l2_mshr_merges << ",\n";
  o << "    \"mshr_full\": " << g_l2_mshr_full << ",\n";
  o << "    \"hit_under_miss\": " << g_l2_hum << ",\n";
  o << "    \"evictions\": " << g_l2_evictions << ",\n";
  o << "    \"requests\": " << g_l2_reqs << ",\n";
  o << "    \"reads\": " << g_l2_reads << ",\n";
  o << "    \"read_hits\": " << g_l2_read_hits << ",\n";
  o << "    \"read_misses\": " << g_l2_read_misses << ",\n";
  o << "    \"read_hit_rate\": " << l2_hit << ",\n";
  o << "    \"writes\": " << g_l2_writes << ",\n";
  o << "    \"write_hits\": " << g_l2_write_hits << ",\n";
  o << "    \"write_misses\": " << g_l2_write_misses << ",\n";
  o << "    \"atomics\": " << g_l2_atomics << ",\n";
  o << "    \"writebacks\": " << g_l2_writebacks << ",\n";
  o << "    \"mem_requests\": " << g_l2_mem_reqs << ",\n";
  o << "    \"mem_reads\": " << g_l2_mem_reads << ",\n";
  o << "    \"mem_writes\": " << g_l2_mem_writes << ",\n";
  o << "    \"mem_read_bytes\": " << g_l2_mem_read_bytes << ",\n";
  o << "    \"mem_write_bytes\": " << g_l2_mem_write_bytes << ",\n";
  o << "    \"flush_cycles\": " << g_l2_flush_cycles << ",\n";
  o << "    \"flush_busy\": " << ((g_l2_status >> 1) & 1u) << "\n";
  o << "  },\n";
  o << "  \"cus\": [\n";
  for (uint32_t cu = 0; cu < num_cu; cu++) {
    PerfCu &c = cus[cu];
    o << "    {\"cu\": " << cu << ", \"metrics\": {";
    o << "\"sm__cycles_active\": " << c.cycles_active;
    o << ", \"smsp__inst_executed\": " << c.issued;
    o << ", \"smsp__issue_slots_available\": " << c.issue_slots;
    o << ", \"smsp__warps_active\": " << c.warps_active;
    o << ", \"smsp__warp_issue_stalled_no_ready\": " << c.sched_bubble;
    o << ", \"smsp__warp_issue_stalled_long_scoreboard\": " << c.mem_stall;
    o << ", \"smsp__warp_issue_stalled_barrier\": " << c.bar_stall;
    o << ", \"smsp__warp_issue_stalled_icache\": " << c.fetch_stall;
    o << ", \"smsp__inst_executed_op_alu\": " << c.alu_insts;
    o << ", \"smsp__inst_executed_op_fp32\": " << c.fp_insts;
    o << ", \"smsp__inst_executed_op_lsu\": " << c.mem_insts;
    o << ", \"smsp__inst_executed_op_branch\": " << c.branches;
    o << ", \"smsp__inst_executed_op_misc\": " << c.misc_insts;
    o << ", \"smsp__inst_executed_op_mma\": " << c.mma_insts;
    o << ", \"smsp__inst_executed_op_tex\": " << c.tex_insts;
    o << ", \"smsp__inst_executed_op_sys\": " << c.sys_insts;
    o << ", \"sm__cycles_issue_active\": " << c.issued;
    o << ", \"sm__cycles_exec\": " << c.exec_cycles << "}";
    o << ", \"workgroups\": " << c.wg_done;
    o << ", \"warp_issued\": [";
    for (uint32_t w = 0; w < 8 && w < warps; w++) {
      if (w) o << ", ";
      o << c.warp_issued[w];
    }
    o << "]";
    o << ", \"pc_hist\": [";
    for (size_t i = 0; i < c.pc_hist.size(); i++) {
      if (i) o << ", ";
      o << "[" << c.pc_hist[i].first << ", " << c.pc_hist[i].second << "]";
    }
    o << "]";
    o << ", \"l1\": {\"read_reqs\": " << c.l1_read_reqs
      << ", \"read_hits\": " << c.l1_read_hits
      << ", \"write_reqs\": " << c.l1_write_reqs
      << ", \"atomic_reqs\": " << c.l1_atomic_reqs
      << ", \"mem_reqs\": " << c.l1_mem_reqs
      << ", \"mem_bytes\": " << c.l1_mem_bytes << "}";
    o << ", \"icache\": {\"reqs\": " << c.i_reqs << ", \"hits\": " << c.i_hits
      << ", \"mem_reqs\": " << c.i_mem_reqs << ", \"mem_bytes\": " << c.i_mem_bytes << "}";
    o << ", \"scoreboard\": {\"dispatches\": " << c.sb_dispatches
      << ", \"completes\": " << c.sb_completes
      << ", \"pending_cycles\": " << c.sb_pending
      << ", \"max_pending\": " << c.sb_max_pending
      << ", \"sched_eligible\": " << c.sched_eligible
      << ", \"sched_grants\": " << c.sched_grants << "}";
    o << ", \"shared_memory\": {\"bank_conflicts\": " << c.smem_bank_conflicts
      << ", \"bank_accesses\": " << c.smem_bank_accesses
      << ", \"bank_cycles\": " << c.smem_bank_cycles
      << ", \"warp_accesses\": " << c.smem_warp_accesses << "}";
    o << ", \"trace\": {\"count\": " << c.trace_count << ", \"capacity\": "
      << c.trace_cap << ", \"overflow\": " << (c.trace_overflow ? "true" : "false")
      << "}}";
    if (cu + 1 != num_cu) o << ",";
    o << "\n";
  }
  o << "  ],\n";
  o << "  \"register_file\": {\n";
  o << "    \"cfg\": " << g_rf_cfg << ",\n";
  o << "    \"ctl\": " << g_rf_ctl << ",\n";
  o << "    \"reads\": " << g_rf_reads << ",\n";
  o << "    \"uniform_reads\": " << g_rf_uniform << ",\n";
  o << "    \"bank_conflicts\": " << g_rf_conflicts << ",\n";
  o << "    \"conflict_cycles\": " << g_rf_conflict_cycles << ",\n";
  o << "    \"collect_cycles\": " << g_rf_collect_cycles << ",\n";
  o << "    \"collector_entered\": " << g_rf_entered << ",\n";
  o << "    \"collector_issued\": " << g_rf_issued << ",\n";
  o << "    \"collector_bypass\": " << g_rf_bypass << ",\n";
  o << "    \"collector_stalls\": " << g_rf_stalls << ",\n";
  o << "    \"collector_discards\": " << g_rf_discards << ",\n";
  o << "    \"banked_writes\": " << g_rf_banked_writes << ",\n";
  o << "    \"last_info\": " << g_rf_last_info;
  if (rf_wave.enabled) {
    o << ",\n";
    const uint32_t rw_gprs = rf_wave.cfg & 0xffu;
    const uint32_t rw_lanes = (rf_wave.cfg >> 8) & 0xffu;
    const uint32_t rw_banks = (rf_wave.cfg >> 16) & 0xfu;
    const uint32_t rw_entries = (rf_wave.cfg >> 20) & 0xfu;
    const bool rw_wave64 = ((rf_wave.cfg >> 24) & 1u) != 0;
    o << "    \"gprs\": " << rw_gprs << ",\n";
    o << "    \"lanes\": " << rw_lanes << ",\n";
    o << "    \"wave64\": " << (rw_wave64 ? "true" : "false") << ",\n";
    o << "    \"banks\": " << rw_banks << ",\n";
    o << "    \"collector_entries\": " << rw_entries << ",\n";
    const char *rw_names[8] = {"long_insts", "long_alu", "long_vec",
      "high_reads", "high_writes", "vec_groups", "vec_wb_cycles",
      "rejects"};
    for (int k = 0; k < 8; k++) {
      o << "    \"" << rw_names[k] << "\": " << rf_wave.stats[k]
        << (k == 7 ? "\n" : ",\n");
    }
  } else {
    o << "\n";
  }
  o << "  },\n";
  o << "  \"scheduler_shell\": {\n";
  const uint32_t sh_sched = sched_shell.enabled
      ? (sched_shell.cfg & 0xffu) : 1u;
  const uint32_t sh_wps = sched_shell.enabled
      ? ((sched_shell.cfg >> 8) & 0xffu) : warps;
  const uint32_t sh_cus = sched_shell.enabled
      ? ((sched_shell.cfg >> 16) & 0xffu) : num_cu;
  o << "    \"enabled\": " << (sched_shell.enabled ? "true" : "false")
    << ",\n";
  o << "    \"schedulers\": " << sh_sched << ",\n";
  o << "    \"warps_per_scheduler\": " << sh_wps << ",\n";
  o << "    \"cus\": " << sh_cus << ",\n";
  const char *sh_names[4] = {"eligible", "grants", "issues", "stalls"};
  const uint32_t *sh_arrays[4] = {sched_shell.eligible, sched_shell.grants,
                                  sched_shell.issues, sched_shell.stalls};
  for (int k = 0; k < 4; k++) {
    o << "    \"" << sh_names[k] << "\": [";
    for (int i = 0; i < 4; i++) {
      if (i) o << ", ";
      o << sh_arrays[k][i];
    }
    o << "]" << (k == 3 ? "\n" : ",\n");
  }
  o << "  },\n";
#ifdef AURORA_SCALE_OUT
  const uint32_t so_sched = sched_shell.enabled ? sh_sched : 1u;
  const uint32_t so_wps = so_sched ? warps / so_sched : warps;
  const uint32_t so_uregs_raw = (g_scale_cfg >> 8) & 0xffu;
  const uint32_t so_uregs = so_uregs_raw ? so_uregs_raw : 16u;
  const uint32_t so_gprs = rf_wave.enabled
      ? (rf_wave.cfg & 0xffu)
      : ((g_rf_cfg & 0x200u) ? 64u : 32u);
  const bool so_wave64 = rf_wave.enabled
      ? (((rf_wave.cfg >> 24) & 1u) != 0)
      : ((g_rf_cfg & 0x400u) != 0);
  o << "  \"scale_out\": {\n";
  o << "    \"schema\": \"aurora.scale_out.v1\",\n";
  o << "    \"schedulers\": " << so_sched << ",\n";
  o << "    \"warps_per_scheduler\": " << so_wps << ",\n";
  o << "    \"scheduler_simd\": "
    <<
#ifdef AURORA_SCHED_SIMD
       "true"
#else
       "false"
#endif
    << ",\n";
  o << "    \"lanes\": " << lanes << ",\n";
  o << "    \"gprs\": " << so_gprs << ",\n";
  o << "    \"wave64\": " << (so_wave64 ? "true" : "false") << ",\n";
  o << "    \"uniform_regs\": " << so_uregs << ",\n";
#ifdef AURORA_UNIFORM_SCHED
  o << "    \"uniform_scheduler\": true,\n";
#else
  o << "    \"uniform_scheduler\": false,\n";
#endif
  o << "    \"scalar_cap\": " << g_scale_cap << ",\n";
  o << "    \"scalar_cfg\": " << g_scale_cfg << ",\n";
  o << "    \"scalar_ctl\": " << g_scale_ctl << ",\n";
  o << "    \"scalar_status\": " << g_scale_status << ",\n";
  o << "    \"insts\": " << g_scale_insts << ",\n";
  o << "    \"reads\": " << g_scale_reads << ",\n";
  o << "    \"exports\": " << g_scale_exports << ",\n";
  o << "    \"export_stalls\": " << g_scale_export_stalls << ",\n";
  o << "    \"rejects\": " << g_scale_rejects << ",\n";
  o << "    \"inst_rejects\": " << g_scale_inst_rejects << ",\n";
  o << "    \"last_info\": " << g_scale_last_info << ",\n";
  o << "    \"accepted\": " << g_scale_accepted << ",\n";
  o << "    \"popped\": " << g_scale_popped << ",\n";
  o << "    \"occupancy\": " << g_scale_occupancy << "\n";
  o << "  },\n";
#endif
  o << "  \"workgroups\": [\n";
  for (size_t i = 0; i < wgs.size(); i++) {
    PerfWg &w = wgs[i];
    o << "    {\"wg\": " << w.wg << ", \"cu\": " << w.cu << ", \"kernel\": "
      << w.kernel << ", \"start\": " << w.start << ", \"end\": " << w.end
      << ", \"fault\": " << ((w.flags & 2) ? "true" : "false") << "}";
    if (i + 1 != wgs.size()) o << ",";
    o << "\n";
  }
  o << "  ],\n";
  o << "  \"pc_hist\": [";
  {
    std::vector<std::pair<uint32_t, uint64_t>> merged(pc_merge.begin(), pc_merge.end());
    std::sort(merged.begin(), merged.end(),
              [](const std::pair<uint32_t, uint64_t> &a,
                 const std::pair<uint32_t, uint64_t> &b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first;
              });
    for (size_t i = 0; i < merged.size(); i++) {
      if (i) o << ", ";
      o << "[" << merged[i].first << ", " << merged[i].second << "]";
    }
  }
  o << "],\n";
  o << "  \"api_spans\": []\n";
  o << "}\n";
  f << o.str();
  f.close();
  std::cerr << "wrote perf trace " << path << " (" << wgs.size()
            << " workgroups, " << num_cu << " CUs)\n";
  return true;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  // Default runtime L2 enable; AURORA_L2=0 runs the same binary with the L2
  // bypassed, which is how the A/B tests in tests/run_l2_sim.py avoid a
  // second RTL build. --l2 overrides the environment.
  if (const char *e = std::getenv("AURORA_L2")) opt.l2 = std::atoi(e) ? 1u : 0u;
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
    else if (a == "--grid") parse_launch_dims(next(), opt.grid);
    else if (a == "--block") parse_launch_dims(next(), opt.block);
    else if (a == "--code") opt.code = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--const") opt.cconst = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--entry") opt.entry = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--fb-base") opt.fb_base = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--fb-width") opt.fb_w = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--fb-height") opt.fb_h = std::strtoul(next().c_str(), nullptr, 0);
    else if (a == "--coalesce") opt.coalesce = std::strtoul(next().c_str(), nullptr, 0) ? 1 : 0;
    else if (a == "--l2") opt.l2 = std::strtoul(next().c_str(), nullptr, 0) ? 1 : 0;
    else if (a == "--mem-latency") {
      opt.mem_latency = std::max(1u, (uint32_t)std::strtoul(next().c_str(), nullptr, 0));
    }
    else if (a == "--host-coh") opt.host_coh = std::strtoul(next().c_str(), nullptr, 0) ? 1 : 0;
    else if (a == "--perf-trace") opt.perf_trace = next();
    else if (a == "--gpu-fw") opt.gpu_fw = next();
    else if (a == "--mcu-test") opt.mcu_test = true;
    else if (a == "--perf") opt.perf = true;
    else if (a == "--max-cycles") opt.max_cycles = std::strtoull(next().c_str(), nullptr, 0);
    else if (a == "--trace") opt.trace = true;
    else if (a == "--verbose") opt.verbose = true;
    else if (a == "--quiet") opt.quiet = true;
    else { std::cerr << "unknown arg " << a << "\n"; return 1; }
  }
  if (opt.image.empty() && !opt.mcu_test) {
    std::cerr << "usage: aurora_sim --image img.bin [--script path] [--grid N[,Y[,Z]]] [--block N[,Y[,Z]]]\n"
                 "                  [--coalesce 0|1] [--l2 0|1] [--perf] [--perf-trace out.json]\n"
                 "                  [--host-coh 0|1] [--gpu-fw fw.bin] [--mcu-test]\n";
    return 1;
  }

  if (!opt.image.empty()) load_image(opt.image);

  dut = new VAuroraTop;
  dut->clock = 0;
  dut->reset = 1;
  dut->io_host_valid = 0;
  dut->io_host_write = 0;
  dut->io_host_addr = 0;
  dut->io_host_wdata = 0;
  dut->io_coh_valid = 0;
  dut->io_coh_addr = 0;
  dut->io_mem_req_ready = 1;
  dut->io_mem_resp_valid = 0;
  dut->io_mem_resp_bits_id = 0;
  dut->io_mem_resp_bits_sectorMask = 3;
  dut->io_mem2_req_ready = 1;
  dut->io_mem2_resp_valid = 0;
  dut->io_mem2_resp_bits_id = 0;
  dut->io_mem2_resp_bits_sectorMask = 3;
  for (int i = 0; i < 5; i++) tick();
  dut->reset = 0;
  tick();

  uint32_t magic = host_read(0x00);
  if (magic != 0x4155524f) {
    std::cerr << "bad MAGIC 0x" << std::hex << magic << std::dec << "\n";
    return 1;
  }
  std::cerr << "Aurora GPU online, version 0x" << std::hex << host_read(0x04) << std::dec << "\n";

  // Runtime L2 enable (the RTL default is on; `--l2 0` bypasses it for the
  // differential). This is the first device traffic after reset, so the L2 is
  // empty and the switch needs no flush.
  host_write(REG_L2_CTL, opt.l2 ? 1u : 0u);

  // GPU firmware/front-end processor. `--mcu-test` is a self-checking
  // bring-up test of the real control-plane path; `--gpu-fw` alone just boots
  // the firmware so a script can drive it through the MCU MMIO window.
  // The boot-time G4.5 IOMMU self-test expects the remapped pages to carry
  // these sentinels; the host writes them before the firmware starts.
  if (opt.mcu_test) {
    put_word(0x20000, MCU_IOMMU_MAGIC0);
    put_word(0x21000, MCU_IOMMU_MAGIC1);
    put_word(0x22000, MCU_IOMMU_MAGIC2);
  }
  if (!opt.gpu_fw.empty()) {
    if (!load_gpu_fw(opt.gpu_fw)) return 5;
  }
  if (opt.mcu_test) {
    const uint64_t mcu_start = cycle_count;
    const bool ok = run_mcu_test();
    std::cerr << "mcu-test: " << (cycle_count - mcu_start) << " cycles\n";
    std::cerr << (ok ? "GPU MCU TEST PASS\n" : "GPU MCU TEST FAIL\n");
    dut->final();
    delete dut;
    return ok ? 0 : 5;
  }

  // COALESCE_CTL: 1 keeps the lane coalescer enabled (RTL default), 0 restores
  // the serialised one-lane-per-L1-request path.
  host_write(0x00d4, opt.coalesce ? 1u : 0u);
  // Clear the perf window once at the start so a script with several kernels is
  // sampled as one run. This write happens before `start` is captured below.
  if (opt.perf || !opt.perf_trace.empty()) host_write(REG_PERF_CTL, 1);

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
    if (opt.grid[1] == 1 && opt.grid[2] == 1 &&
        opt.block[1] == 1 && opt.block[2] == 1) {
      host_write(0x18, opt.grid[0]);
      host_write(0x1c, opt.block[0]);
    } else {
      host_write(REG_GRID_X, opt.grid[0]);
      host_write(REG_GRID_Y, opt.grid[1]);
      host_write(REG_GRID_Z, opt.grid[2]);
      host_write(REG_BLOCK_X, opt.block[0]);
      host_write(REG_BLOCK_Y, opt.block[1]);
      host_write(REG_BLOCK_Z, opt.block[2]);
    }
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
  {
    const uint32_t en = host_read(REG_L2_CTL) & 1u;
    const uint32_t reqs = host_read(REG_L2_REQUESTS);
    const uint32_t reads = host_read(REG_L2_READS);
    const uint32_t rhits = host_read(REG_L2_READ_HITS);
    const uint32_t rmiss = host_read(REG_L2_READ_MISSES);
    const uint32_t writes = host_read(REG_L2_WRITES);
    const uint32_t whits = host_read(REG_L2_WRITE_HITS);
    const uint32_t wmiss = host_read(REG_L2_WRITE_MISSES);
    const uint32_t atoms = host_read(REG_L2_ATOMICS);
    const uint32_t wb = host_read(REG_L2_WRITEBACKS);
    const uint32_t mreq = host_read(REG_L2_MEM_REQS);
    const uint32_t mread = host_read(REG_L2_MEM_READS);
    const uint32_t mwrite = host_read(REG_L2_MEM_WRITES);
    const uint32_t br = host_read(REG_L2_MEM_READ_BYTES);
    const uint32_t bw = host_read(REG_L2_MEM_WRITE_BYTES);
    const uint32_t fcy = host_read(REG_L2_FLUSH_CYCLES);
    const uint32_t setc = host_read(REG_L2_SETS);
    const uint32_t wayc = host_read(REG_L2_WAYS);
    const uint32_t mshr = host_read(REG_L2_MSHR_ENTRIES);
    const uint32_t mall = host_read(REG_L2_MSHR_ALLOCS);
    const uint32_t mmer = host_read(REG_L2_MSHR_MERGES);
    const uint32_t mful = host_read(REG_L2_MSHR_FULL);
    const uint32_t hum = host_read(REG_L2_HIT_UNDER_MISS);
    const uint32_t evic = host_read(REG_L2_EVICTIONS);
    const uint32_t eccc = host_read(REG_L2_ECC_CORRECTED);
    const uint32_t eccu = host_read(REG_L2_ECC_UNCORRECTED);
    const uint32_t secwb = host_read(REG_L2_SECTOR_WRITEBACKS);
    const uint32_t secpw = host_read(REG_L2_SECTOR_PARTIAL_WRITES);
    const uint32_t secb = host_read(REG_L2_SECTOR_BYTES);
    const uint32_t eccf = host_read(REG_L2_ECC_FAULT);
    const uint32_t csect = host_read(REG_L2_COMP_SECTORS);
    const uint32_t cline = host_read(REG_L2_COMP_LINES);
    const uint32_t cdec = host_read(REG_L2_COMP_DECOMPRESSIONS);
    const uint32_t caw = host_read(REG_L2_COMP_AVOIDED_WRITES);
    const uint32_t car = host_read(REG_L2_COMP_AVOIDED_READS);
    const uint32_t lnslices = host_read(REG_L2_SLICES);
    uint32_t sreq[16], shit[16], smiss[16], sfill[16], sevict[16];
    uint32_t sbusy[16], smax[16], sresp[16];
    for (int i = 0; i < 16; i++) {
      const uint16_t base = static_cast<uint16_t>(
          REG_L2_SLICE_EX_BASE + i * REG_L2_SLICE_EX_STRIDE);
      sreq[i] = host_read(base + 0x0);
      shit[i] = host_read(base + 0x4);
      smiss[i] = host_read(base + 0x8);
      sfill[i] = host_read(base + 0xc);
      sevict[i] = host_read(base + 0x10);
      sbusy[i] = host_read(base + 0x14);
      smax[i] = host_read(base + 0x18);
      sresp[i] = host_read(base + 0x1c);
    }
    const uint32_t pcfg = host_read(REG_L2_PIPE_CFG);
    const uint32_t pmax = host_read(REG_L2_PIPE_MAX_OUT);
    const uint32_t pbusy = host_read(REG_L2_PIPE_BUSY_CYCLES);
    const uint32_t presp = host_read(REG_L2_PIPE_RESP_CYCLES);
    const uint32_t presp_n = host_read(REG_L2_PIPE_RESP_COUNT);
    const uint32_t pinflight = host_read(REG_L2_PIPE_INFLIGHT_CYCLES);
    const uint32_t pconflict = host_read(REG_L2_PIPE_CONFLICT_STALLS);
    const uint32_t pdepth = host_read(REG_L2_PIPE_DEPTH_STALLS);
    const uint32_t qctl = host_read(REG_L2_QOS_CTL);
    const uint32_t qgrants = host_read(REG_L2_QOS_GRANTS);
    const uint32_t qrowhit = host_read(REG_L2_QOS_ROW_HITS);
    const uint32_t qrowmiss = host_read(REG_L2_QOS_ROW_MISSES);
    const uint32_t qage = host_read(REG_L2_QOS_AGE_PICKS);
    const uint32_t qread = host_read(REG_L2_QOS_READ_PICKS);
    const uint32_t qwrite = host_read(REG_L2_QOS_WRITE_PICKS);
    const uint32_t qatom = host_read(REG_L2_QOS_ATOMIC_PICKS);
    const uint32_t bpar = host_read(REG_L2_BANK_PARALLEL_CYCLES);
    const uint32_t bconf = host_read(REG_L2_BANK_CONFLICT_CYCLES);
    auto join16 = [](const uint32_t *v) {
      std::string s;
      for (int i = 0; i < 16; i++) {
        if (i) s += "/";
        s += std::to_string(v[i]);
      }
      return s;
    };
    fprintf(stderr, "l2: enable=%u req=%u read=%u rhit=%u rmiss=%u "
                    "write=%u whit=%u wmiss=%u atom=%u wb=%u "
                    "mem_req=%u mem_read=%u mem_write=%u bytes_read=%u "
                    "bytes_write=%u flush_cycles=%u "
                    "sets=%u ways=%u mshr=%u mshr_alloc=%u mshr_merge=%u "
                    "mshr_full=%u hit_under_miss=%u evict=%u "
                    "sector_wb=%u sector_partial=%u sector_bytes=%u "
                    "ecc_corr=%u ecc_unc=%u ecc_fault=%u "
                    "comp_sect=%u comp_line=%u decomp=%u "
                    "comp_avoid_w=%u comp_avoid_r=%u slices=%u "
                    "slice_req=%s slice_hit=%s "
                    "slice_miss=%s slice_fill=%s "
                    "slice_evict=%s "
                    "pipe_cfg=0x%x pipe_max_out=%u pipe_busy=%u "
                    "pipe_resp_cyc=%u pipe_resp_n=%u pipe_inflight=%u "
                    "pipe_conflict=%u pipe_depth_stall=%u "
                    "slice_busy=%s slice_max_out=%s "
                    "slice_resp_cyc=%s "
                    "qos_ctl=%u qos_grants=%u qos_row_hit=%u "
                    "qos_row_miss=%u qos_age=%u qos_read=%u qos_write=%u "
                    "qos_atom=%u bank_parallel=%u bank_conflict=%u\n",
            en, reqs, reads, rhits, rmiss, writes, whits, wmiss, atoms, wb,
            mreq, mread, mwrite, br, bw, fcy,
            setc, wayc, mshr, mall, mmer, mful, hum, evic,
            secwb, secpw, secb, eccc, eccu, eccf,
            csect, cline, cdec, caw, car, lnslices,
            join16(sreq).c_str(), join16(shit).c_str(),
            join16(smiss).c_str(), join16(sfill).c_str(),
            join16(sevict).c_str(),
            pcfg, pmax, pbusy, presp, presp_n, pinflight, pconflict, pdepth,
            join16(sbusy).c_str(), join16(smax).c_str(),
            join16(sresp).c_str(),
            qctl, qgrants, qrowhit, qrowmiss, qage, qread, qwrite, qatom,
            bpar, bconf);
  }
  if (opt.perf || !opt.perf_trace.empty()) {
    if (!capture_perf(opt.perf_trace, opt.perf)) return 4;
  }
  // G4.2g bounded memory controller evidence (only present in an opt-in
  // AURORA_MEMCTL=1 build; default builds read CAP bit0 = 0 and print
  // nothing, keeping their output/cycle contracts unchanged). Printed after
  // capture_perf so default perf-trace cycle evidence is untouched.
  {
    const uint32_t mcap = host_read(REG_MEMCTL_CAP);
    if (mcap & 1u) {
      fprintf(stderr, "memctl: cap=0x%x ctl=0x%x status=0x%x faults=%u "
                      "last=0x%x reqs=%u row_hit=%u row_miss=%u "
                      "bank_conflict=%u refresh=%u refresh_defer=%u "
                      "aging=%u read=%u write=%u atomic=%u qcyc=%u "
                      "maxq=%u active=%u refactive=%u last_addr_lo=0x%x\n",
              mcap, host_read(REG_MEMCTL_CTL), host_read(REG_MEMCTL_STATUS),
              host_read(REG_MEMCTL_FAULTS), host_read(REG_MEMCTL_LAST),
              host_read(REG_MEMCTL_REQUESTS),
              host_read(REG_MEMCTL_ROW_HITS),
              host_read(REG_MEMCTL_ROW_MISSES),
              host_read(REG_MEMCTL_BANK_CONFLICTS),
              host_read(REG_MEMCTL_REFRESHES),
              host_read(REG_MEMCTL_REFRESH_DEFERRED),
              host_read(REG_MEMCTL_AGING_PICKS),
              host_read(REG_MEMCTL_READ_GRANTS),
              host_read(REG_MEMCTL_WRITE_GRANTS),
              host_read(REG_MEMCTL_ATOMIC_GRANTS),
              host_read(REG_MEMCTL_QUEUE_CYCLES),
              host_read(REG_MEMCTL_MAX_QUEUE),
              host_read(REG_MEMCTL_ACTIVE_CYCLES),
              host_read(REG_MEMCTL_REFRESH_ACTIVE_CYCLES),
              host_read(REG_MEMCTL_LAST_ADDR_LO));
    }
  }
  // G4.2g.2 opt-in L2 extension evidence (only an opt-in build has CAP bit0).
  {
    const uint32_t lxcap = host_read(REG_L2X_CAP);
    if (lxcap & 1u) {
      fprintf(stderr, "l2x: cap=0x%x ctl=0x%x status=0x%x faults=%u "
                      "last=0x%x line_bytes=%u sectors=%u beats=%u sets=%u "
                      "busy_cyc=%u sb_reqs=%u sb_rejects=%u comp_entries=%u "
                      "comp_occ=%u comp_peak=%u comp_writes=%u "
                      "comp_avoid_w=%u comp_avoid_wb=%u comp_rhit=%u "
                      "comp_avoid_r=%u comp_avoid_rb=%u comp_expand=%u "
                      "comp_drain=%u comp_back_reqs=%u\n",
              lxcap, host_read(REG_L2X_CTL), host_read(REG_L2X_STATUS),
              host_read(REG_L2X_FAULTS), host_read(REG_L2X_LAST),
              host_read(REG_L2X_LINE_BYTES), host_read(REG_L2X_LINE_SECTORS),
              host_read(REG_L2X_LINE_BEATS), host_read(REG_L2X_SETS),
              host_read(REG_L2X_L2_BUSY_CYCLES),
              host_read(REG_L2X_SIDEBAND_REQS),
              host_read(REG_L2X_SIDEBAND_REJECTS),
              host_read(REG_L2X_COMP_ENTRIES),
              host_read(REG_L2X_COMP_OCCUPANCY),
              host_read(REG_L2X_COMP_PEAK),
              host_read(REG_L2X_COMP_WRITES),
              host_read(REG_L2X_COMP_AVOID_WRITES),
              host_read(REG_L2X_COMP_AVOID_WRITE_BYTES),
              host_read(REG_L2X_COMP_READ_HITS),
              host_read(REG_L2X_COMP_AVOID_READS),
              host_read(REG_L2X_COMP_AVOID_READ_BYTES),
              host_read(REG_L2X_COMP_EXPANSIONS),
              host_read(REG_L2X_COMP_DRAINS),
              host_read(REG_L2X_COMP_BACKING_REQS));
    }
  }
  // G4.2g.3 opt-in request cache-policy hint emission evidence (only present
  // when CAP bit0 is set; default builds read zero and print nothing).
  {
    const uint32_t mhcap = host_read(REG_MEMHINT_CAP);
    if (mhcap & 1u) {
      fprintf(stderr, "memhint: cap=0x%x ctl=0x%x status=0x%x faults=%u "
                      "last=0x%x cp_r=%u cp_w=%u dma_r=%u dma_w=%u\n",
              mhcap, host_read(REG_MEMHINT_CTL),
              host_read(REG_MEMHINT_STATUS),
              host_read(REG_MEMHINT_FAULTS), host_read(REG_MEMHINT_LAST),
              host_read(REG_MEMHINT_CP_READ_REQS),
              host_read(REG_MEMHINT_CP_WRITE_REQS),
              host_read(REG_MEMHINT_DMA_READ_REQS),
              host_read(REG_MEMHINT_DMA_WRITE_REQS));
    }
  }
  // A fault is sticky in STATUS (bit1 done, bit2 fault) and the per-CU
  // record is folded into MMU_FAULT[31:24] (host reg 0x01f0) when the CU
  // reports done.  Print it for both the faulted and the non-completed case
  // so a failing differential names the ISA fault code, not just "status=6".
  if (scriptCpOnly) {
    // The directed script already waited on the CP context/fence conditions.
  } else if (status & 0x4) {
    const uint32_t f = host_read(0x01f0);
    std::cerr << "*** kernel faulted (status=0x" << std::hex << status << ")\n";
    std::cerr << "fault: code=" << ((f >> 24) & 0xffu)
              << " mmu_detail=0x" << std::hex << ((f >> 8) & 0xffu)
              << " mmu_valid=" << (f & 1u) << " mmu_write=" << ((f >> 16) & 1u)
              << " mmu_exec=" << ((f >> 17) & 1u)
              << " fault_addr=0x" << host_read(0x01f8) << host_read(0x01f4)
              << std::dec << "\n";
  } else if (!(status & 0x2)) {
    std::cerr << "*** kernel did not complete (status=0x" << std::hex << status << ")\n";
  }
  if (!scriptCpOnly && (!(status & 0x2) || (status & 0x4))) {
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
  return scriptCpOnly ? 0 : ((status & 0x2) ? 0 : 2);
}
