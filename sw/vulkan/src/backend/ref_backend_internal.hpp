// RefBackend: a compact AISA v1 interpreter for the Vulkan compute + graphics
// subset.
//
// Scope (documented in sw/vulkan/README.md): ALU/FP/MEM/CTRL/MISC instructions
// emitted by the spirv2aisa subset plus the class-5 TEX/TLD host texture unit
// and class-6 MMA, warp-synchronous execution, per-workgroup shared memory and
// barriers, and the AISA v2 mask stack (BSSY/BSYNC/PBREAK) for structured
// divergence.  It is *not* a cycle model: no caches, no coalescing, no latency.
// The Python emulator (sw/aurora_asm/emu.py) remains the golden model; this
// interpreter is the ICD's executable backend.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"
#include "aurora/format_info.hpp"
#include "astc_decode.h"
#include "bc_decode.h"
#include "srgb_lut.h"
#pragma once

// ---------------------------------------------------------------------------
// Internal RefBackend declarations shared by the split implementation files.
// ---------------------------------------------------------------------------
namespace aurora {

inline uint64_t shared_file_alias_key(const struct stat& st) {
    uint64_t h = 1469598103934665603ull;
    h = (h ^ static_cast<uint64_t>(st.st_dev)) * 1099511628211ull;
    h = (h ^ static_cast<uint64_t>(st.st_ino)) * 1099511628211ull;
    return h ? h : 1ull;
}

inline std::string to_hex(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "0x%llx",
                  static_cast<unsigned long long>(v));
    return buf;
}

inline float as_float(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
inline uint32_t as_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof b);
    return b;
}

// IEEE-754 binary16 conversions with round-to-nearest-even.  AISA stores a
// half in the low 16 bits of a 32-bit register (`docs/01-isa.md`).
inline uint32_t f32_to_f16_bits(float f) {
    uint32_t x = as_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu)
        return sign | 0x7C00u | (mant ? 0x200u : 0u);  // inf / quiet NaN
    int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return sign | 0x7C00u;  // overflow -> infinity
    if (e <= 0) {
        if (e < -10) return sign;  // underflow to zero
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return sign | half;
    }
    uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return sign | half;
}

inline uint32_t f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return sign;
        int e = -14;
        while (!(mant & 0x400u)) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3FFu;
        return sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
    if (exp == 31)
        return sign | 0x7F800000u | (mant << 13);
    return sign | ((exp - 15 + 127) << 23) | (mant << 13);
}

inline uint32_t apply_fp_mods(uint32_t bits, bool abs, bool neg) {
    if (abs) bits &= 0x7FFFFFFFu;
    if (neg) bits ^= 0x80000000u;
    return bits;
}

inline int32_t sat_s32(double v) {
    if (std::isnan(v)) return 0;
    if (v <= static_cast<double>(std::numeric_limits<int32_t>::lowest()))
        return std::numeric_limits<int32_t>::lowest();
    if (v >= static_cast<double>(std::numeric_limits<int32_t>::max()))
        return std::numeric_limits<int32_t>::max();
    return static_cast<int32_t>(std::trunc(v));
}

inline uint32_t sat_u32(double v) {
    if (std::isnan(v) || v <= 0.0) return 0;
    if (v >= 4294967295.0) return 0xFFFFFFFFu;
    return static_cast<uint32_t>(std::trunc(v));
}

inline size_t mem_width(uint8_t typ) {
    switch (typ) {
        case 0:
        case 1:
            return 1;
        case 2:
        case 3:
            return 2;
        case 4:
        case 5:
            return 4;
        case 6:
            return 8;
        case 7:
            return 16;
        default:
            return 0;
    }
}

inline bool mem_signed(uint8_t typ) {
    return typ == 1 || typ == 3 || typ == 5;
}

struct MaskEntry {
    int reconv = 0;                 // instruction index of the closing BSYNC
    uint64_t saved = 0;             // active mask at BSSY
    uint64_t wait = 0;              // lanes parked at the region boundary
    std::vector<std::pair<uint64_t, int>> pending;  // (mask, resume pc)
};

constexpr uint32_t kMaxLanes = 64;
constexpr uint32_t kMaxGprs = 128;

struct Warp {
    uint32_t r[kMaxGprs][kMaxLanes];
    uint32_t ur[aisa::NUM_UNIFORM_REGS];
    uint64_t p[aisa::NUM_PREDICATES];
    uint64_t active = 0;
    uint64_t exited = 0;
    uint32_t lanes = 32;
    uint32_t gprs = 32;
    int pc = 0;
    uint32_t warp_index = 0;
    bool at_barrier = false;
    uint32_t exit_code = 0;
    std::vector<MaskEntry> mask_stack;

    Warp() { std::memset(r, 0, sizeof r); }
};

constexpr size_t kMaxMaskStackDepth = 8;

class RefBackendImpl : public AuroraBackend {
public:
    const char* name() const override { return "AISA RefBackend"; }
    DispatchResult dispatch(const Kernel& kernel, Memory& memory) override;

private:
    struct Ctx {
        const Kernel* kernel = nullptr;
        Memory* memory = nullptr;
        std::vector<uint8_t> smem;
        uint32_t grid[3] = {1, 1, 1};
        uint32_t block[3] = {1, 1, 1};
        uint32_t total_threads = 0;
        uint32_t lanes = 32;
        uint32_t gprs = 32;
        uint32_t workgroup = 0;
        uint32_t num_warps = 0;
        uint64_t instructions = 0;
        bool protected_operation = false;
        Fault fault;
    };

    bool run_workgroup(Ctx& ctx, uint32_t wg_index);
    bool execute(Ctx& ctx, Warp& w);
    bool step_alu(Ctx& ctx, Warp& w, const aisa::Instr& i, uint64_t mask,
                  uint32_t pc);
    bool step_fp(Ctx& ctx, Warp& w, const aisa::Instr& i, uint64_t mask,
                 uint32_t pc);
    bool step_mma(Ctx& ctx, Warp& w, const aisa::Instr& i, uint64_t mask,
                  uint32_t pc);
    bool step_mem(Ctx& ctx, Warp& w, const aisa::Instr& i, uint64_t mask,
                  uint32_t pc);
    bool step_tex(Ctx& ctx, Warp& w, const aisa::Instr& i, uint64_t mask,
                  uint32_t pc);
    bool step_ctrl(Ctx& ctx, Warp& w, const aisa::Instr& i, uint64_t mask,
                   uint32_t pc);
    bool step_misc(Ctx& ctx, Warp& w, const aisa::Instr& i, uint64_t mask,
                   uint32_t pc);
    bool step_sys(Ctx& ctx, Warp& w, const aisa::Instr& i, uint64_t mask,
                  uint32_t pc);
    bool add_waiters(Ctx& ctx, Warp& w, uint64_t lanes, uint32_t pc);
    bool path_done(Ctx& ctx, Warp& w);
    uint32_t special_reg(const Ctx& ctx, const Warp& w, uint32_t sr,
                         uint32_t lane) const;
    bool fault(Ctx& ctx, const Warp& w, uint32_t pc, FaultCode code,
               uint32_t lane, const std::string& message);
    bool read_mem(Ctx& ctx, const Warp& w, uint32_t pc, const aisa::Instr& i,
                  uint32_t lane, uint64_t addr, size_t width, uint32_t* out);
    bool write_mem(Ctx& ctx, const Warp& w, uint32_t pc, const aisa::Instr& i,
                   uint32_t lane, uint64_t addr, size_t width,
                   const uint32_t* value);
};

}  // namespace aurora
