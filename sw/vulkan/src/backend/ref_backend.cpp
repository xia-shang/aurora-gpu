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

int32_t sat_s32(double v) {
    if (std::isnan(v)) return 0;
    if (v <= static_cast<double>(std::numeric_limits<int32_t>::lowest()))
        return std::numeric_limits<int32_t>::lowest();
    if (v >= static_cast<double>(std::numeric_limits<int32_t>::max()))
        return std::numeric_limits<int32_t>::max();
    return static_cast<int32_t>(std::trunc(v));
}

uint32_t sat_u32(double v) {
    if (std::isnan(v) || v <= 0.0) return 0;
    if (v >= 4294967295.0) return 0xFFFFFFFFu;
    return static_cast<uint32_t>(std::trunc(v));
}

size_t mem_width(uint8_t typ) {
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

bool mem_signed(uint8_t typ) {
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

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

Memory::~Memory() {
    for (auto& b : blocks_) {
        if (b.second.mapped) {
            if (b.second.ptr && b.second.size)
                (void)munmap(b.second.ptr, b.second.size);
            if (b.second.fd >= 0) (void)close(b.second.fd);
        } else {
            std::free(b.second.ptr);
        }
    }
}

void Memory::use_image_address_space(uint64_t base, uint64_t limit) {
    image_addresses_ = true;
    image_base_ = base;
    image_limit_ = limit;
}

uint64_t Memory::choose_base_for_allocation(void* ptr, size_t bytes,
                                            size_t align,
                                            std::string* error) const {
    if (image_addresses_) {
        // First-fit allocation in the flat simulator image address range.
        // Keep device addresses deterministic and inside [base, limit); the
        // host pointer stays private to Memory.
        const uint64_t mask = static_cast<uint64_t>(align) - 1;
        if (bytes > image_limit_ || image_base_ > image_limit_ - bytes) {
            if (error)
                *error = "device allocation of " + std::to_string(bytes) +
                         " bytes does not fit in the simulator image address "
                         "space";
            return 0;
        }
        uint64_t candidate = (image_base_ + mask) & ~mask;
        for (const auto& kv : regions_) {
            const uint64_t rbase = kv.first;
            const uint64_t rend = rbase + kv.second.size;
            if (candidate + bytes <= rbase) break;
            if (candidate < rend) {
                if (rend > image_limit_ || mask > image_limit_ - rend) {
                    candidate = image_limit_;
                    break;
                }
                candidate = (rend + mask) & ~mask;
            }
        }
        if (candidate > image_limit_ || bytes > image_limit_ - candidate) {
            if (error)
                *error = "simulator image address space exhausted (" +
                         std::to_string(bytes) + " bytes requested)";
            return 0;
        }
        return candidate;
    }
    const uint64_t base = reinterpret_cast<uint64_t>(ptr);
    // A fresh mapping can in principle overlap a tracked range after
    // free/realloc; tracked regions are erased on release, so only live
    // ranges exist.  Reject accidental overlap to keep resolution
    // unambiguous.
    auto next = regions_.lower_bound(base);
    if (next != regions_.end() && base + bytes > next->first) {
        if (error) *error = "device address collision";
        return 0;
    }
    if (next != regions_.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second.size > base) {
            if (error) *error = "device address collision";
            return 0;
        }
    }
    return base;
}

uint64_t Memory::allocate(size_t bytes, size_t alignment, std::string* error,
                           bool protected_memory, bool internal) {
    if (bytes == 0) {
        if (error) *error = "zero-sized device allocation";
        return 0;
    }
    size_t align = alignment < 16 ? 16 : alignment;
    if (align & (align - 1)) {
        if (error) *error = "alignment is not a power of two";
        return 0;
    }
    void* ptr = nullptr;
    if (posix_memalign(&ptr, align, bytes) != 0 || !ptr) {
        if (error) *error = "out of host memory for " + std::to_string(bytes) +
                            " device bytes";
        return 0;
    }
    std::memset(ptr, 0, bytes);
    const uint64_t base =
        choose_base_for_allocation(ptr, bytes, align, error);
    if (!base) {
        std::free(ptr);
        return 0;
    }
    regions_[base] = Region{bytes, 0, protected_memory, internal};
    blocks_[base] = Block{ptr, bytes, -1, false, 0};
    live_bytes_ += bytes;
    return base;
}

void Memory::mark_protected(uint64_t base, bool protected_memory) {
    auto it = regions_.find(base);
    if (it != regions_.end()) it->second.protected_memory = protected_memory;
}

void Memory::mark_internal(uint64_t base, bool internal) {
    auto it = regions_.find(base);
    if (it != regions_.end()) it->second.internal = internal;
}

bool Memory::check_protected_access(uint64_t addr, size_t bytes, bool write,
                                    bool protected_operation,
                                    std::string* error) const {
    if (bytes == 0) return true;
    const uint64_t end = addr + bytes;
    if (end < addr) {
        if (error) *error = "invalid device access range";
        return false;
    }
    auto it = regions_.upper_bound(addr);
    if (it != regions_.begin()) --it;
    for (; it != regions_.end() && it->first < end; ++it) {
        const uint64_t rbase = it->first;
        const Region& r = it->second;
        if (rbase + r.size <= addr) continue;
        if (!protected_operation && r.protected_memory) {
            if (error)
                *error = "unprotected operation accesses protected device "
                         "memory at " + to_hex(addr) + "+" +
                         std::to_string(bytes);
            return false;
        }
        if (protected_operation && write &&
            !(r.protected_memory || r.internal)) {
            if (error)
                *error = "protected operation writes unprotected device "
                         "memory at " + to_hex(addr) + "+" +
                         std::to_string(bytes);
            return false;
        }
    }
    return true;
}

uint64_t Memory::allocate_shared(size_t bytes, size_t alignment,
                                 std::string* error) {
    if (bytes == 0) {
        if (error) *error = "zero-sized device allocation";
        return 0;
    }
    size_t align = alignment < 16 ? 16 : alignment;
    if (align & (align - 1)) {
        if (error) *error = "alignment is not a power of two";
        return 0;
    }
    int fd = -1;
#ifdef SYS_memfd_create
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
    fd = static_cast<int>(syscall(SYS_memfd_create, "aurora-external-memory",
                                  MFD_CLOEXEC));
#endif
    if (fd < 0) {
        if (error)
            *error = std::string("memfd_create failed: ") +
                     std::strerror(errno);
        return 0;
    }
    if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
        if (error)
            *error = std::string("ftruncate failed: ") +
                     std::strerror(errno);
        (void)close(fd);
        return 0;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        if (error)
            *error = std::string("fstat failed: ") + std::strerror(errno);
        (void)close(fd);
        return 0;
    }
    const uint64_t alias_key = shared_file_alias_key(st);
    void* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        if (error)
            *error = std::string("mmap failed: ") + std::strerror(errno);
        (void)close(fd);
        return 0;
    }
    if ((reinterpret_cast<uintptr_t>(ptr) & (align - 1)) != 0) {
        if (error)
            *error = "shared mapping alignment exceeds page alignment";
        (void)munmap(ptr, bytes);
        (void)close(fd);
        return 0;
    }
    const uint64_t base =
        choose_base_for_allocation(ptr, bytes, align, error);
    if (!base) {
        (void)munmap(ptr, bytes);
        (void)close(fd);
        return 0;
    }
    regions_[base] = Region{bytes, 0, false, false};
    blocks_[base] = Block{ptr, bytes, fd, true, alias_key};
    live_bytes_ += bytes;
    return base;
}

uint64_t Memory::allocate_imported(int fd, size_t bytes, size_t alignment,
                                   std::string* error) {
    if (bytes == 0) {
        if (error) *error = "zero-sized device allocation";
        return 0;
    }
    size_t align = alignment < 16 ? 16 : alignment;
    if (align & (align - 1)) {
        if (error) *error = "alignment is not a power of two";
        return 0;
    }
    if (fd < 0) {
        if (error) *error = "invalid file descriptor";
        return 0;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        if (error)
            *error = std::string("fstat on external fd failed: ") +
                     std::strerror(errno);
        return 0;
    }
    if (!S_ISREG(st.st_mode)) {
        if (error)
            *error = "external fd is not a regular file or memfd";
        return 0;
    }
    if (st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) != static_cast<uint64_t>(bytes)) {
        if (error)
            *error = "external fd size " + std::to_string(st.st_size) +
                     " does not match allocationSize " +
                     std::to_string(bytes);
        return 0;
    }
    const uint64_t alias_key = shared_file_alias_key(st);
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0) {
        if (error)
            *error = std::string("fcntl on external fd failed: ") +
                     std::strerror(errno);
        return 0;
    }
    if ((flags & O_ACCMODE) != O_RDWR) {
        if (error) *error = "external fd must be opened read/write";
        return 0;
    }
    void* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        if (error)
            *error = std::string("mmap on external fd failed: ") +
                     std::strerror(errno);
        return 0;
    }
    if ((reinterpret_cast<uintptr_t>(ptr) & (align - 1)) != 0) {
        if (error)
            *error = "imported mapping alignment exceeds page alignment";
        (void)munmap(ptr, bytes);
        return 0;
    }
    const uint64_t base =
        choose_base_for_allocation(ptr, bytes, align, error);
    if (!base) {
        (void)munmap(ptr, bytes);
        return 0;
    }
    // The application transfers ownership of `fd` to the implementation only
    // after a successful import. Keep a private duplicate so double-close or
    // reuse of the application's descriptor cannot corrupt our state, then
    // close the transferred descriptor.
    const int owned = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (owned < 0) {
        if (error)
            *error = std::string("duplicating external fd failed: ") +
                     std::strerror(errno);
        (void)munmap(ptr, bytes);
        return 0;
    }
    (void)close(fd);
    regions_[base] = Region{bytes, 0, false, false};
    blocks_[base] = Block{ptr, bytes, owned, true, alias_key};
    live_bytes_ += bytes;
    return base;
}

int Memory::export_fd(uint64_t base, std::string* error) {
    auto it = blocks_.find(base);
    if (it == blocks_.end()) {
        if (error) *error = "export of unknown device address";
        return -1;
    }
    if (it->second.fd < 0 || !it->second.mapped) {
        if (error) *error = "allocation is not shared/exportable";
        return -1;
    }
    const int fd = fcntl(it->second.fd, F_DUPFD_CLOEXEC, 0);
    if (fd < 0) {
        if (error)
            *error = std::string("duplicating shared fd failed: ") +
                     std::strerror(errno);
        return -1;
    }
    return fd;
}

bool Memory::is_shared(uint64_t base) const {
    auto it = blocks_.find(base);
    return it != blocks_.end() && it->second.fd >= 0 && it->second.mapped;
}

bool Memory::release(uint64_t base, std::string* error) {
    auto it = blocks_.find(base);
    if (it == blocks_.end()) {
        if (error) *error = "release of unknown device address";
        return false;
    }
    regions_.erase(base);
    live_bytes_ -= it->second.size;
    if (it->second.mapped) {
        if (it->second.ptr && it->second.size)
            (void)munmap(it->second.ptr, it->second.size);
        if (it->second.fd >= 0) (void)close(it->second.fd);
    } else {
        std::free(it->second.ptr);
    }
    blocks_.erase(it);
    return true;
}

bool Memory::locate(uint64_t addr, size_t bytes, uint8_t** out,
                    std::string* error) const {
    if (bytes == 0 || addr + bytes < addr) {
        if (error) *error = "invalid device access range";
        return false;
    }
    auto it = regions_.upper_bound(addr);
    if (it == regions_.begin()) {
        if (error) *error = "unmapped device address " + to_hex(addr);
        return false;
    }
    --it;
    const uint64_t base = it->first;
    const size_t size = it->second.size;
    if (addr - base > size || bytes > size - (addr - base)) {
        if (error)
            *error = "device access " + to_hex(addr) + "+" +
                     std::to_string(bytes) + " outside allocation [" +
                     to_hex(base) + ", +" + std::to_string(size) + ")";
        return false;
    }
    *out = static_cast<uint8_t*>(blocks_.at(base).ptr) + (addr - base);
    return true;
}

bool Memory::contains(uint64_t addr, size_t bytes) const {
    uint8_t* p = nullptr;
    std::string err;
    return locate(addr, bytes, &p, &err);
}

bool Memory::read(uint64_t addr, void* dst, size_t bytes, std::string* error) {
    uint8_t* p = nullptr;
    if (!locate(addr, bytes, &p, error)) return false;
    std::memcpy(dst, p, bytes);
    return true;
}

bool Memory::write(uint64_t addr, const void* src, size_t bytes,
                   std::string* error) {
    uint8_t* p = nullptr;
    if (!locate(addr, bytes, &p, error)) return false;
    std::memcpy(p, src, bytes);
    return true;
}

void* Memory::host_pointer(uint64_t addr, size_t bytes, std::string* error) {
    uint8_t* p = nullptr;
    if (!locate(addr, bytes, &p, error)) return nullptr;
    return p;
}

size_t Memory::allocation_size(uint64_t base) const {
    auto it = regions_.find(base);
    return it == regions_.end() ? 0 : it->second.size;
}

std::vector<Memory::RegionInfo> Memory::regions() const {
    // regions_ is keyed by base address, so iteration is already sorted.
    std::vector<RegionInfo> out;
    out.reserve(regions_.size());
    for (const auto& kv : regions_) {
        const auto bit = blocks_.find(kv.first);
        const uint64_t alias_key =
            bit == blocks_.end() ? 0 : bit->second.alias_key;
        out.push_back({kv.first, kv.second.size, alias_key,
                       kv.second.protected_memory, kv.second.internal});
    }
    return out;
}

// ---------------------------------------------------------------------------
// Dispatch plumbing
// ---------------------------------------------------------------------------

DispatchResult DispatchResult::success(uint64_t instructions,
                                       uint32_t workgroups) {
    DispatchResult r;
    r.ok = true;
    r.instructions = instructions;
    r.workgroups = workgroups;
    return r;
}

DispatchResult DispatchResult::failure(const Fault& f) {
    DispatchResult r;
    r.ok = false;
    r.fault = f;
    return r;
}

DispatchResult AuroraBackend::rasterize(const RasterJob&, Memory&) {
    Fault f;
    f.code = FaultCode::IllegalInstruction;
    f.message =
        std::string(name()) +
        " does not drive the RTL rasterizer; graphics runs through the host "
        "software rasterizer on this backend";
    return DispatchResult::failure(f);
}

DispatchResult AuroraBackend::shade(const ShadeJob&, Memory&) {
    Fault f;
    f.code = FaultCode::IllegalInstruction;
    f.message =
        std::string(name()) +
        " does not drive the RTL fragment shader; graphics runs through the "
        "host software rasterizer on this backend";
    return DispatchResult::failure(f);
}

DispatchResult AuroraBackend::rop(const RopJob&, Memory&) {
    Fault f;
    f.code = FaultCode::IllegalInstruction;
    f.message =
        std::string(name()) +
        " does not drive the RTL ROP; graphics runs through the host software "
        "rasterizer on this backend";
    return DispatchResult::failure(f);
}

const char* fault_name(FaultCode code) {
    switch (code) {
        case FaultCode::None:
            return "NONE";
        case FaultCode::IllegalInstruction:
            return "ILLEGAL_INSTRUCTION";
        case FaultCode::MisalignedAccess:
            return "MISALIGNED_ACCESS";
        case FaultCode::PageFault:
            return "PAGE_FAULT";
        case FaultCode::DivergentBranch:
            return "DIVERGENT_BRANCH";
        case FaultCode::BarrierDeadlock:
            return "BARRIER_DEADLOCK";
        case FaultCode::Trap:
            return "TRAP";
        case FaultCode::WatchdogTimeout:
            return "WATCHDOG_TIMEOUT";
        case FaultCode::ProtectedMemory:
            return "PROTECTED_MEMORY";
    }
    return "UNKNOWN";
}

bool RefBackendImpl::fault(Ctx& ctx, const Warp& w, uint32_t pc,
                           FaultCode code, uint32_t lane,
                           const std::string& message) {
    if (ctx.fault.code != FaultCode::None) return false;
    ctx.fault.code = code;
    ctx.fault.pc = pc;
    ctx.fault.workgroup = ctx.workgroup;
    ctx.fault.warp = w.warp_index;
    ctx.fault.lane = lane;
    ctx.fault.instruction = pc / 8;
    ctx.fault.message = message;
    return false;
}

uint32_t RefBackendImpl::special_reg(const Ctx& ctx, const Warp& w,
                                     uint32_t sr, uint32_t lane) const {
    const uint32_t tid = w.warp_index * w.lanes + lane;
    const uint32_t bx = ctx.block[0] ? ctx.block[0] : 1;
    const uint32_t by = ctx.block[1] ? ctx.block[1] : 1;
    switch (sr) {
        case aisa::SR_LANEID:
            return lane;
        case aisa::SR_WARPGID:
            return w.warp_index;
        case aisa::SR_TID_X:
            return tid % bx;
        case aisa::SR_TID_Y:
            return (tid / bx) % by;
        case aisa::SR_TID_Z:
            return tid / (bx * by);
        case aisa::SR_CTAID_X:
            return ctx.workgroup % ctx.grid[0];
        case aisa::SR_CTAID_Y:
            return (ctx.workgroup / ctx.grid[0]) % ctx.grid[1];
        case aisa::SR_CTAID_Z:
            return ctx.workgroup / (ctx.grid[0] * ctx.grid[1]);
        case aisa::SR_NTID_X:
            return ctx.block[0];
        case aisa::SR_NTID_Y:
            return ctx.block[1];
        case aisa::SR_NTID_Z:
            return ctx.block[2];
        case aisa::SR_NCTAID_X:
            return ctx.grid[0];
        case aisa::SR_NCTAID_Y:
            return ctx.grid[1];
        case aisa::SR_NCTAID_Z:
            return ctx.grid[2];
        case aisa::SR_GRIDID:
            return ctx.workgroup;
        case aisa::SR_CLOCK_LO:
            return static_cast<uint32_t>(ctx.instructions);
        case aisa::SR_CLOCK_HI:
            return static_cast<uint32_t>(ctx.instructions >> 32);
        case aisa::SR_LANEMASK:
            return w.active;
        case aisa::SR_VMCNT:
            return static_cast<uint32_t>(ctx.instructions);
        default:
            return 0;  // unset special registers read 0 (documented)
    }
}

bool RefBackendImpl::read_mem(Ctx& ctx, const Warp& w, uint32_t pc,
                              const aisa::Instr& i, uint32_t lane,
                              uint64_t addr, size_t width, uint32_t* out) {
    if (width != 0 && addr % width != 0) {
        return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                     "misaligned load at " + to_hex(addr) + " width " +
                         std::to_string(width));
    }
    uint8_t buf[16] = {0};
    std::string err;
    if (!ctx.memory->check_protected_access(
            addr, width, false, ctx.protected_operation, &err)) {
        return fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
    }
    if (!ctx.memory->read(addr, buf, width, &err)) {
        return fault(ctx, w, pc, FaultCode::PageFault, lane, err);
    }
    if (width == 1) {
        out[0] = mem_signed(i.typ)
                     ? static_cast<uint32_t>(static_cast<int32_t>(
                           static_cast<int8_t>(buf[0])))
                     : buf[0];
    } else if (width == 2) {
        uint16_t v = 0;
        std::memcpy(&v, buf, 2);
        out[0] = mem_signed(i.typ)
                     ? static_cast<uint32_t>(
                           static_cast<int32_t>(static_cast<int16_t>(v)))
                     : v;
    } else if (width == 4) {
        uint32_t v = 0;
        std::memcpy(&v, buf, 4);
        out[0] = v;
    } else if (width == 8) {
        std::memcpy(out, buf, 8);
    } else {
        std::memcpy(out, buf, 16);
    }
    return true;
}

bool RefBackendImpl::write_mem(Ctx& ctx, const Warp& w, uint32_t pc,
                               const aisa::Instr& i, uint32_t lane,
                               uint64_t addr, size_t width,
                               const uint32_t* value) {
    if (width != 0 && addr % width != 0) {
        return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                     "misaligned store at " + to_hex(addr) + " width " +
                         std::to_string(width));
    }
    uint8_t buf[16] = {0};
    const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
    for (size_t n = 0; n < nwords; ++n) std::memcpy(buf + 4 * n, &value[n], 4);
    std::string err;
    if (!ctx.memory->check_protected_access(
            addr, width, true, ctx.protected_operation, &err)) {
        return fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
    }
    if (!ctx.memory->write(addr, buf, width, &err)) {
        return fault(ctx, w, pc, FaultCode::PageFault, lane, err);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Workgroup execution
// ---------------------------------------------------------------------------

bool RefBackendImpl::run_workgroup(Ctx& ctx, uint32_t wg_index) {
    ctx.workgroup = wg_index;
    ctx.lanes = ctx.kernel->lanes == 64 ? 64u : 32u;
    const uint32_t full_gprs = ctx.kernel->num_gprs <= 32 ? 32u :
        (ctx.kernel->num_gprs <= 64 ? 64u : 128u);
    ctx.gprs = full_gprs;
    ctx.num_warps = (ctx.total_threads + ctx.lanes - 1) / ctx.lanes;
    ctx.smem.assign(ctx.kernel->smem_bytes ? ctx.kernel->smem_bytes : 32768, 0);

    std::vector<Warp> warps(ctx.num_warps);
    uint32_t live = 0;
    for (uint32_t wi = 0; wi < ctx.num_warps; ++wi) {
        Warp& w = warps[wi];
        w.warp_index = wi;
        w.lanes = ctx.lanes;
        w.gprs = ctx.gprs;
        w.pc = static_cast<int>(ctx.kernel->entry_pc / 8);
        const uint64_t fullmask = w.lanes >= 64 ? ~0ull : 0xFFFFFFFFull;
        for (uint32_t p = 0; p < aisa::NUM_PREDICATES; ++p)
            w.p[p] = fullmask;  // all predicates start true
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            const uint32_t tid = wi * w.lanes + lane;
            if (tid < ctx.total_threads) w.active |= (1ull << lane);
        }
        if (w.active) ++live;
    }

    uint32_t barrier_arrived = 0;
    uint32_t rr = 0;
    const size_t code_size = ctx.kernel->code.size();

    while (live > 0) {
        if (live > 0 && barrier_arrived == live) {
            for (auto& w : warps)
                if (w.active) w.at_barrier = false;
            barrier_arrived = 0;
        }
        bool progressed = false;
        for (uint32_t n = 0; n < ctx.num_warps; ++n) {
            const uint32_t wi = (rr + n) % ctx.num_warps;
            Warp& w = warps[wi];
            if (w.active == 0 || w.at_barrier) continue;
            if (w.pc < 0 || static_cast<size_t>(w.pc) >= code_size) {
                return fault(ctx, w, static_cast<uint32_t>(w.pc * 8),
                             FaultCode::IllegalInstruction, 0,
                             "PC out of range");
            }
            const uint32_t pc = static_cast<uint32_t>(w.pc * 8);
            ++ctx.instructions;
            if (ctx.instructions > ctx.kernel->max_instructions)
                return fault(ctx, w, pc, FaultCode::WatchdogTimeout, 0,
                             "instruction budget exceeded");
            if (!execute(ctx, w)) return false;
            progressed = true;
            rr = (wi + 1) % ctx.num_warps;
            if (w.active == 0) {
                --live;
                if (w.at_barrier) {
                    w.at_barrier = false;
                    --barrier_arrived;
                }
            } else if (w.at_barrier) {
                ++barrier_arrived;
            }
            break;
        }
        if (!progressed) {
            if (live == 0) break;
            if (barrier_arrived == live) continue;  // released at loop top
            return fault(ctx, warps[0], 0, FaultCode::BarrierDeadlock, 0,
                         "workgroup deadlocked: no warp can make progress");
        }
    }
    return true;
}

bool RefBackendImpl::execute(Ctx& ctx, Warp& w) {
    const uint32_t index = static_cast<uint32_t>(w.pc);
    const uint32_t pc = index * 8;
    const uint64_t raw_word = ctx.kernel->code[index];
    if (((raw_word >> 60) & 0xF) == 7 && ((raw_word >> 54) & 0x3F) == 0x3F) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "v2-L 128-bit instruction is unsupported by RefBackend");
    }
    const aisa::Instr instr = aisa::Instr::decode(raw_word);
    uint64_t mask = w.active;
    if (instr.pe) {
        const uint64_t fullmask = w.lanes >= 64 ? ~0ull : 0xFFFFFFFFull;
        const uint64_t pm = w.p[instr.pred] ^ (instr.pi ? fullmask : 0ull);
        mask &= pm;
    }
    w.pc += 1;

    switch (instr.cls) {
        case aisa::CLS_ALU:
            return step_alu(ctx, w, instr, mask, pc);
        case aisa::CLS_FP:
            return step_fp(ctx, w, instr, mask, pc);
        case aisa::CLS_MMA:
            return step_mma(ctx, w, instr, mask, pc);
        case aisa::CLS_MEM:
            return step_mem(ctx, w, instr, mask, pc);
        case aisa::CLS_TEX:
            return step_tex(ctx, w, instr, mask, pc);
        case aisa::CLS_CTRL:
            return step_ctrl(ctx, w, instr, mask, pc);
        case aisa::CLS_MISC:
            return step_misc(ctx, w, instr, mask, pc);
        case aisa::CLS_SYS:
            return step_sys(ctx, w, instr, mask, pc);
        default:
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "unsupported instruction class " +
                             std::to_string(instr.cls) + ": " +
                             instr.disasm(pc));
    }
}

// ---------------------------------------------------------------------------
// ALU
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_alu(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    const bool imm = i.imm_form();
    const bool uns = (i.typ & 1) != 0;
    auto src_b = [&](uint32_t lane) -> uint32_t {
        return imm ? static_cast<uint32_t>(i.simm18()) : w.r[i.rb][lane];
    };
    auto src_a = [&](uint32_t lane) -> uint32_t { return w.r[i.ra][lane]; };

    if (op >= aisa::alu::SETP_EQ && op <= aisa::alu::SETP_GE) {
        uint64_t result = 0;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(w.active & (1ull << lane))) continue;
            const uint32_t a = src_a(lane), b = src_b(lane);
            bool c = false;
            switch (op) {
                case aisa::alu::SETP_EQ:
                    c = a == b;
                    break;
                case aisa::alu::SETP_NE:
                    c = a != b;
                    break;
                case aisa::alu::SETP_LT:
                    c = uns ? (a < b)
                            : (static_cast<int32_t>(a) <
                               static_cast<int32_t>(b));
                    break;
                case aisa::alu::SETP_LE:
                    c = uns ? (a <= b)
                            : (static_cast<int32_t>(a) <=
                               static_cast<int32_t>(b));
                    break;
                case aisa::alu::SETP_GT:
                    c = uns ? (a > b)
                            : (static_cast<int32_t>(a) >
                               static_cast<int32_t>(b));
                    break;
                case aisa::alu::SETP_GE:
                    c = uns ? (a >= b)
                            : (static_cast<int32_t>(a) >=
                               static_cast<int32_t>(b));
                    break;
            }
            if (c) result |= (1ull << lane);
        }
        const uint64_t keep = w.p[i.rd] & ~w.active;
        w.p[i.rd] = keep | (result & w.active);
        return true;
    }

    if (op == aisa::alu::IMAD_WIDE) {
        if ((i.rd & 1) || (i.rc & 1))
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "IMAD.WIDE requires even register pairs");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const int64_t a = static_cast<int32_t>(src_a(lane));
            const int64_t b = static_cast<int32_t>(src_b(lane));
            const uint64_t c =
                (static_cast<uint64_t>(w.r[i.rc + 1][lane]) << 32) |
                w.r[i.rc][lane];
            const uint64_t res = static_cast<uint64_t>(a * b) + c;
            w.r[i.rd][lane] = static_cast<uint32_t>(res);
            w.r[i.rd + 1][lane] = static_cast<uint32_t>(res >> 32);
        }
        return true;
    }

    if (op == aisa::alu::IADD64 || op == aisa::alu::ISUB64) {
        if ((i.rd & 1) || (i.ra & 1) || (i.rb & 1))
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "64-bit ALU requires even register pairs");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a =
                (static_cast<uint64_t>(w.r[i.ra + 1][lane]) << 32) |
                w.r[i.ra][lane];
            const uint64_t b =
                (static_cast<uint64_t>(w.r[i.rb + 1][lane]) << 32) |
                w.r[i.rb][lane];
            const uint64_t res = op == aisa::alu::IADD64 ? a + b : a - b;
            w.r[i.rd][lane] = static_cast<uint32_t>(res);
            w.r[i.rd + 1][lane] = static_cast<uint32_t>(res >> 32);
        }
        return true;
    }

    if (op == aisa::alu::SETP_EQ64) {
        if ((i.ra & 1) || (i.rb & 1))
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "SETP.EQ64 requires even register pairs");
        uint64_t result = 0;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(w.active & (1ull << lane))) continue;
            const bool eq = w.r[i.ra][lane] == w.r[i.rb][lane] &&
                            w.r[i.ra + 1][lane] == w.r[i.rb + 1][lane];
            if (eq) result |= (1ull << lane);
        }
        w.p[i.rd] = (w.p[i.rd] & ~w.active) | (result & w.active);
        return true;
    }

    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(mask & (1ull << lane))) continue;
        const uint32_t a = src_a(lane), b = src_b(lane);
        uint32_t res = 0;
        switch (op) {
            case aisa::alu::IADD:
                res = a + b;
                break;
            case aisa::alu::ISUB:
                res = a - b;
                break;
            case aisa::alu::IMUL:
                res = a * b;
                break;
            case aisa::alu::IMAD:
                res = a * b + w.r[i.rc][lane];
                break;
            case aisa::alu::AND:
                res = a & b;
                break;
            case aisa::alu::OR:
                res = a | b;
                break;
            case aisa::alu::XOR:
                res = a ^ b;
                break;
            case aisa::alu::SHL:
                res = a << (b & 31);
                break;
            case aisa::alu::SHR:
                res = a >> (b & 31);
                break;
            case aisa::alu::SAR:
                res = static_cast<uint32_t>(static_cast<int32_t>(a) >>
                                            (b & 31));
                break;
            case aisa::alu::MIN:
                res = uns ? std::min(a, b)
                          : static_cast<uint32_t>(
                                std::min(static_cast<int32_t>(a),
                                         static_cast<int32_t>(b)));
                break;
            case aisa::alu::MAX:
                res = uns ? std::max(a, b)
                          : static_cast<uint32_t>(
                                std::max(static_cast<int32_t>(a),
                                         static_cast<int32_t>(b)));
                break;
            case aisa::alu::IABS: {
                const int32_t v = static_cast<int32_t>(a);
                res = v == std::numeric_limits<int32_t>::lowest()
                          ? static_cast<uint32_t>(v)
                          : static_cast<uint32_t>(v < 0 ? -v : v);
                break;
            }
            case aisa::alu::POPC:
                res = static_cast<uint32_t>(__builtin_popcount(a));
                break;
            case aisa::alu::CLZ:
                res = a == 0 ? 32u
                             : static_cast<uint32_t>(__builtin_clz(a));
                break;
            case aisa::alu::BREV: {
                res = 0;
                for (int bbit = 0; bbit < 32; ++bbit)
                    if (a & (1u << bbit)) res |= 1u << (31 - bbit);
                break;
            }
            case aisa::alu::NOT:
                res = ~a;
                break;
            case aisa::alu::BMSK:
                res = (a & 31) == 0 ? 0 : ((1u << (a & 31)) - 1);
                break;
            case aisa::alu::NOP:
                return true;
            default:
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "unsupported ALU opcode " + std::to_string(op) +
                                 ": " + i.disasm(pc));
        }
        w.r[i.rd][lane] = res;
    }
    return true;
}

// ---------------------------------------------------------------------------
// FP
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_fp(Ctx& ctx, Warp& w, const aisa::Instr& i,
                             uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    const bool predicate_writer =
        op >= aisa::fp::FSETP_LT && op <= aisa::fp::FSETP_GE;
    const bool sel = op == aisa::fp::FSEL;

    auto a_bits = [&](uint32_t lane) {
        return apply_fp_mods(w.r[i.ra][lane], i.abs_a, i.neg_a);
    };
    auto b_bits = [&](uint32_t lane) {
        return apply_fp_mods(w.r[i.rb][lane], i.abs_b, i.neg_b);
    };

    if (predicate_writer) {
        uint64_t result = 0;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(w.active & (1ull << lane))) continue;
            const float a = as_float(a_bits(lane));
            const float b = as_float(b_bits(lane));
            bool c = false;
            switch (op) {
                case aisa::fp::FSETP_LT:
                    c = a < b;
                    break;
                case aisa::fp::FSETP_LE:
                    c = a <= b;
                    break;
                case aisa::fp::FSETP_GT:
                    c = a > b;
                    break;
                case aisa::fp::FSETP_EQ:
                    c = a == b;
                    break;
                case aisa::fp::FSETP_NE:
                    c = !(a == b);
                    break;
                case aisa::fp::FSETP_GE:
                    c = a >= b;
                    break;
            }
            if (c) result |= (1ull << lane);
        }
        w.p[i.rd] = (w.p[i.rd] & ~w.active) | (result & w.active);
        return true;
    }

    if (sel) {
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const bool take_a = ((w.p[i.pred] >> lane) & 1) != 0;
            w.r[i.rd][lane] = take_a ? w.r[i.ra][lane] : w.r[i.rb][lane];
        }
        return true;
    }

    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(mask & (1ull << lane))) continue;
        const float a = as_float(a_bits(lane));
        const float b = as_float(b_bits(lane));
        uint32_t res = 0;
        switch (op) {
            case aisa::fp::FADD:
                res = as_bits(a + b);
                break;
            case aisa::fp::FSUB:
                res = as_bits(a - b);
                break;
            case aisa::fp::FMUL:
                res = as_bits(a * b);
                break;
            case aisa::fp::FFMA:
                res = as_bits(std::fma(a, b, as_float(w.r[i.rc][lane])));
                break;
            case aisa::fp::FMIN:
                if (std::isnan(a))
                    res = as_bits(b);
                else if (std::isnan(b))
                    res = as_bits(a);
                else if (a == b)
                    res = as_bits(std::signbit(a) ? a : b);
                else
                    res = as_bits(std::min(a, b));
                break;
            case aisa::fp::FMAX:
                if (std::isnan(a))
                    res = as_bits(b);
                else if (std::isnan(b))
                    res = as_bits(a);
                else if (a == b)
                    res = as_bits(std::signbit(a) ? b : a);
                else
                    res = as_bits(std::max(a, b));
                break;
            case aisa::fp::FDIV:
                res = as_bits(a / b);
                break;
            case aisa::fp::FSQRT:
                res = as_bits(std::sqrt(a));
                break;
            case aisa::fp::FRCP:
                res = as_bits(1.0f / a);
                break;
            case aisa::fp::FRSQ:
                res = as_bits(1.0f / std::sqrt(a));
                break;
            case aisa::fp::FABS:
                res = as_bits(a) & 0x7FFFFFFFu;
                break;
            case aisa::fp::FNEG:
                res = as_bits(a) ^ 0x80000000u;
                break;
            case aisa::fp::F2F_F16:
                res = f32_to_f16_bits(a);
                break;
            case aisa::fp::F2F_F32:
                res = f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.ra][lane] & 0xFFFFu));
                break;
            case aisa::fp::FADD_F16: {
                const float ha = as_float(f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.ra][lane] & 0xFFFFu)));
                const float hb = as_float(f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.rb][lane] & 0xFFFFu)));
                res = f32_to_f16_bits(ha + hb);
                break;
            }
            case aisa::fp::FMUL_F16: {
                const float ha = as_float(f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.ra][lane] & 0xFFFFu)));
                const float hb = as_float(f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.rb][lane] & 0xFFFFu)));
                res = f32_to_f16_bits(ha * hb);
                break;
            }
            case aisa::fp::F2I_S32:
                res = static_cast<uint32_t>(sat_s32(a));
                break;
            case aisa::fp::F2I_U32:
                res = sat_u32(a);
                break;
            case aisa::fp::I2F_S32:
                res = as_bits(static_cast<float>(
                    static_cast<int32_t>(w.r[i.ra][lane])));
                break;
            case aisa::fp::I2F_U32:
                res = as_bits(static_cast<float>(w.r[i.ra][lane]));
                break;
            default:
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "unsupported FP opcode " + std::to_string(op) +
                                 ": " + i.disasm(pc));
        }
        w.r[i.rd][lane] = res;
    }
    return true;
}

// ---------------------------------------------------------------------------
// MEM
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_mma(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    uint32_t a_regs = 0, b_regs = 0;
    if (op == aisa::mma::M16N8K16) {
        a_regs = 2;  // A 16x16 int8 = 2 words per lane
        b_regs = 1;  // B 16x8  int8 = 1 word per lane
    } else if (op == aisa::mma::M16N8K16_F16) {
        a_regs = 4;  // A 16x16 f16 = 4 words per lane
        b_regs = 2;  // B 16x8  f16 = 2 words per lane
    } else {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "MMA opcode " + std::to_string(op) +
                         " is not supported (only MMA.M16N8K16 and "
                         "MMA.M16N8K16.F16)");
    }
    // The fragments are warp-wide; the whole warp must be live even though
    // the predicate mask only selects which lanes write their D registers.
    const uint64_t fullmask = w.lanes >= 64 ? ~0ull : 0xFFFFFFFFull;
    if (w.active != fullmask || w.lanes != 32)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "MMA needs a full 32-lane warp");
    if (i.ra_uni || i.rb_uni || i.rd_uni)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "MMA fragment bases must be per-lane GPRs");
    if (i.ra + 8 > 32 || i.rb + 4 > 32 || i.rc + 4 > 32 || i.rd + 4 > 32)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "MMA register block out of range");

    auto s8 = [](uint32_t word, uint32_t byte) -> int32_t {
        return static_cast<int8_t>(static_cast<uint8_t>(
            (word >> (8 * byte)) & 0xFFu));
    };
    for (uint32_t r = 0; r < 16; ++r) {
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t lane = 2 * r + j / 4;
            const uint32_t wj = j % 4;
            uint32_t result = 0;
            if (op == aisa::mma::M16N8K16) {
                int32_t acc =
                    static_cast<int32_t>(w.r[i.rc + wj][lane]);
                for (uint32_t k = 0; k < 16; ++k) {
                    const uint32_t av = s8(
                        w.r[i.ra + ((k % 8) / 4)][2 * r + k / 8], k % 4);
                    const uint32_t bv =
                        s8(w.r[i.rb][2 * k + j / 4], j % 4);
                    acc += static_cast<int32_t>(av) *
                           static_cast<int32_t>(bv);
                }
                result = static_cast<uint32_t>(acc);
            } else {
                float acc = as_float(w.r[i.rc + wj][lane]);
                for (uint32_t k = 0; k < 16; ++k) {
                    const uint32_t aw =
                        w.r[i.ra + ((k % 8) / 2)][2 * r + k / 8];
                    const uint32_t a_bits = (aw >> (16 * (k % 2))) & 0xFFFFu;
                    const uint32_t bw =
                        w.r[i.rb + ((j % 4) / 2)][2 * k + j / 4];
                    const uint32_t b_bits =
                        (bw >> (16 * (j % 2))) & 0xFFFFu;
                    const float product =
                        as_float(f16_to_f32_bits(
                            static_cast<uint16_t>(a_bits))) *
                        as_float(f16_to_f32_bits(
                            static_cast<uint16_t>(b_bits)));
                    acc = as_float(as_bits(acc + product));
                }
                result = as_bits(acc);
            }
            if (mask & (1ull << lane)) w.r[i.rd + wj][lane] = result;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// MEM
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_mem(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    const size_t width = mem_width(i.typ);
    if (width == 0)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "bad memory width: " + i.disasm(pc));

    auto reg_get = [&](uint32_t lane, int idx, bool uni) -> uint32_t {
        if (uni)
            return (idx >= 0 && idx < aisa::NUM_UNIFORM_REGS) ? w.ur[idx]
                                                               : 0u;
        if (idx < 0 || idx >= static_cast<int>(w.gprs)) return 0u;
        return idx == 0 ? 0u : w.r[idx][lane];
    };
    auto reg_set = [&](uint32_t lane, int idx, bool uni, uint32_t v) {
        if (uni) {
            if (idx > 0 && idx < aisa::NUM_UNIFORM_REGS) w.ur[idx] = v;
            return;
        }
        if (idx > 0 && idx < static_cast<int>(w.gprs)) w.r[idx][lane] = v;
    };
    auto pair_base_ok = [&](int idx, bool uni) {
        if ((idx & 1) != 0) return false;
        return uni ? idx <= 14 : idx <= 30;
    };
    // G2.10: even-base four-register GPR/UR window (docs/01 §6).  A 128-bit
    // load destination is a per-lane GPR window; a store may use GPR or UR.
    auto quad_window_ok = [&](int idx, bool uni) {
        if ((idx & 1) != 0) return false;
        return uni ? idx <= 12 : idx <= 28;
    };
    auto load_window_ok = [&]() {
        if (width == 8) return !i.rd_uni && (i.rd & 1) == 0 && i.rd <= 30;
        if (width == 16) return !i.rd_uni && quad_window_ok(i.rd, false);
        return !i.rd_uni || i.rd <= 15;
    };
    auto store_window_ok = [&]() {
        if (width == 8) return pair_base_ok(i.rb, i.rb_uni);
        if (width == 16) return quad_window_ok(i.rb, i.rb_uni);
        return !i.rb_uni || i.rb <= 15;
    };

    // Wide global accesses prevalidate every active lane (base pair, window
    // and natural alignment) before any lane writes a register or memory, so
    // a later misaligned lane cannot partially commit an earlier aligned one.
    if ((op == aisa::mem::LDG || op == aisa::mem::LD ||
         op == aisa::mem::STG || op == aisa::mem::ST) &&
        width >= 8) {
        const bool store = op == aisa::mem::STG || op == aisa::mem::ST;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            if (!pair_base_ok(i.ra, i.ra_uni))
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "global address pair must be an aligned even "
                             "pair in range");
            if (store ? !store_window_ok() : !load_window_ok())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "wide load/store window is invalid");
            const uint64_t base =
                (static_cast<uint64_t>(reg_get(lane, i.ra + 1, i.ra_uni))
                 << 32) |
                reg_get(lane, i.ra, i.ra_uni);
            const uint64_t addr =
                base + static_cast<uint64_t>(i.simm18());
            if (width != 0 && addr % width != 0)
                return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                             std::string("misaligned ") +
                                 (store ? "store" : "load") + " at " +
                                 to_hex(addr) + " width " +
                                 std::to_string(width));
        }
    }

    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(mask & (1ull << lane))) continue;
        switch (op) {
            case aisa::mem::LDG:
            case aisa::mem::LD: {
                if (!pair_base_ok(i.ra, i.ra_uni))
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "global address pair must be an "
                                       "aligned even pair in range");
                if (!load_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide load destination window is "
                                       "invalid");
                const uint64_t base =
                    (static_cast<uint64_t>(reg_get(lane, i.ra + 1, i.ra_uni))
                     << 32) |
                    reg_get(lane, i.ra, i.ra_uni);
                const uint64_t addr = base + static_cast<uint64_t>(i.simm18());
                uint32_t value[4] = {0, 0, 0, 0};
                if (!read_mem(ctx, w, pc, i, lane, addr, width, value))
                    return false;
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                const bool rd_uni = width <= 4 && i.rd_uni;
                for (size_t n = 0; n < nwords; ++n)
                    reg_set(lane, i.rd + static_cast<int>(n), rd_uni,
                            value[n]);
                break;
            }
            case aisa::mem::STG:
            case aisa::mem::ST: {
                if (!pair_base_ok(i.ra, i.ra_uni))
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "global address pair must be an "
                                       "aligned even pair in range");
                if (!store_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide store source window is invalid");
                const uint64_t base =
                    (static_cast<uint64_t>(reg_get(lane, i.ra + 1, i.ra_uni))
                     << 32) |
                    reg_get(lane, i.ra, i.ra_uni);
                const uint64_t addr = base + static_cast<uint64_t>(i.simm18());
                uint32_t value[4] = {0, 0, 0, 0};
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                for (size_t n = 0; n < nwords; ++n) {
                    const bool uni = i.rb_uni;
                    value[n] = reg_get(lane, i.rb + static_cast<int>(n), uni);
                }
                if (!write_mem(ctx, w, pc, i, lane, addr, width, value))
                    return false;
                break;
            }
            case aisa::mem::LDS:
            case aisa::mem::LDS64: {
                if (width == 16)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "128-bit shared-memory loads are not "
                                 "supported (bounded global path only)");
                if (!load_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide shared load destination is "
                                       "invalid");
                const uint64_t addr =
                    static_cast<uint64_t>(reg_get(lane, i.ra, i.ra_uni)) +
                    static_cast<uint64_t>(i.simm18());
                if (addr + width > ctx.smem.size())
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "shared load out of range");
                if (addr % width != 0)
                    return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                                 "misaligned shared load");
                uint32_t value[4] = {0, 0, 0, 0};
                std::memcpy(value, ctx.smem.data() + addr, width);
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                const bool rd_uni = width <= 4 && i.rd_uni;
                for (size_t n = 0; n < nwords; ++n)
                    reg_set(lane, i.rd + static_cast<int>(n), rd_uni,
                            value[n]);
                break;
            }
            case aisa::mem::STS:
            case aisa::mem::STS64: {
                if (width == 16)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "128-bit shared-memory stores are not "
                                 "supported (bounded global path only)");
                if (!store_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide shared store source is invalid");
                const uint64_t addr =
                    static_cast<uint64_t>(reg_get(lane, i.ra, i.ra_uni)) +
                    static_cast<uint64_t>(i.simm18());
                if (addr + width > ctx.smem.size())
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "shared store out of range");
                if (addr % width != 0)
                    return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                                 "misaligned shared store");
                uint32_t value[4] = {0, 0, 0, 0};
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                for (size_t n = 0; n < nwords; ++n) {
                    const bool uni =
                        width == 8
                            ? i.rb_uni
                            : (width <= 4 ? i.rb_uni : false);
                    value[n] = reg_get(lane, i.rb + static_cast<int>(n), uni);
                }
                std::memcpy(ctx.smem.data() + addr, value, width);
                break;
            }
            case aisa::mem::RED:
            case aisa::mem::ATOM:
            case aisa::mem::ATOMS: {
                // 32-bit U32/S32 atomics and 64-bit atomics cover all eight
                // selectors for global ATOM/RED and shared ATOMS.  The selector
                // shares imm18[2:0], so the byte-offset bits must be zero.
                if (width != 4 && width != 8)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "atomic width typ=" +
                                     std::to_string(i.typ) +
                                     " is not supported (32/64-bit only)");
                if ((i.imm18 >> 3) != 0)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "atomic immediate byte offset must be zero");
                const bool shared = op == aisa::mem::ATOMS;
                const bool wide = width == 8;
                const bool has_rd = op != aisa::mem::RED;
                const uint8_t sel = static_cast<uint8_t>(i.imm18 & 7);
                if (wide) {
                    if (i.sat && sel != aisa::atom::MIN &&
                        sel != aisa::atom::MAX)
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "64-bit atomic signed modifier is defined "
                                     "only for MIN/MAX");
                    if (has_rd &&
                        (i.rd_uni || (i.rd & 1) != 0 || i.rd > 30))
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "64-bit atomic destination must be an "
                                     "aligned even GPR pair");
                    if (!pair_base_ok(i.rb, i.rb_uni))
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "64-bit atomic operand must be an aligned "
                                     "even pair in range");
                    if (sel == aisa::atom::CAS &&
                        !pair_base_ok(i.rc, false))
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "64-bit CAS compare value must be an "
                                     "aligned even pair in range");
                }
                uint64_t addr = 0;
                if (shared) {
                    addr = reg_get(lane, i.ra, i.ra_uni);
                } else {
                    if (!pair_base_ok(i.ra, i.ra_uni))
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "global atomic address pair must be an "
                                     "aligned even pair in range");
                    addr =
                        (static_cast<uint64_t>(
                             reg_get(lane, i.ra + 1, i.ra_uni))
                         << 32) |
                        reg_get(lane, i.ra, i.ra_uni);
                }
                if (wide) {
                    uint64_t old = 0;
                    if (shared) {
                        if (addr + 8 > ctx.smem.size())
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane, "shared atomic out of range");
                        if (addr % 8 != 0)
                            return fault(ctx, w, pc,
                                         FaultCode::MisalignedAccess, lane,
                                         "misaligned shared atomic");
                        std::memcpy(&old, ctx.smem.data() + addr, 8);
                    } else {
                        uint32_t value[4] = {0, 0, 0, 0};
                        if (!read_mem(ctx, w, pc, i, lane, addr, 8, value))
                            return false;
                        old = static_cast<uint64_t>(value[0]) |
                              (static_cast<uint64_t>(value[1]) << 32);
                    }
                    const uint64_t operand =
                        static_cast<uint64_t>(
                            reg_get(lane, i.rb, i.rb_uni)) |
                        (static_cast<uint64_t>(
                             reg_get(lane, i.rb + 1, i.rb_uni))
                         << 32);
                    const uint64_t compare =
                        static_cast<uint64_t>(
                            reg_get(lane, i.rc, false)) |
                        (static_cast<uint64_t>(
                             reg_get(lane, i.rc + 1, false))
                         << 32);
                    const bool is_signed = i.sat;
                    uint64_t next = old;
                    switch (sel) {
                        case aisa::atom::ADD:
                            next = old + operand;
                            break;
                        case aisa::atom::MIN:
                            next = is_signed
                                       ? static_cast<uint64_t>(std::min(
                                             static_cast<int64_t>(old),
                                             static_cast<int64_t>(operand)))
                                       : std::min(old, operand);
                            break;
                        case aisa::atom::MAX:
                            next = is_signed
                                       ? static_cast<uint64_t>(std::max(
                                             static_cast<int64_t>(old),
                                             static_cast<int64_t>(operand)))
                                       : std::max(old, operand);
                            break;
                        case aisa::atom::AND:
                            next = old & operand;
                            break;
                        case aisa::atom::OR:
                            next = old | operand;
                            break;
                        case aisa::atom::XOR:
                            next = old ^ operand;
                            break;
                        case aisa::atom::EXCH:
                            next = operand;
                            break;
                        case aisa::atom::CAS:
                            next = old == compare ? operand : old;
                            break;
                        default:
                            return fault(ctx, w, pc,
                                         FaultCode::IllegalInstruction, lane,
                                         "unsupported 64-bit atomic selector");
                    }
                    if (shared) {
                        std::memcpy(ctx.smem.data() + addr, &next, 8);
                    } else {
                        const uint32_t nv[4] = {
                            static_cast<uint32_t>(next),
                            static_cast<uint32_t>(next >> 32), 0, 0};
                        if (!write_mem(ctx, w, pc, i, lane, addr, 8, nv))
                            return false;
                    }
                    if (has_rd) {
                        reg_set(lane, i.rd, false,
                                static_cast<uint32_t>(old));
                        reg_set(lane, i.rd + 1, false,
                                static_cast<uint32_t>(old >> 32));
                    }
                    break;
                }
                uint32_t old = 0;
                if (shared) {
                    if (addr + 4 > ctx.smem.size())
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "shared atomic out of range");
                    if ((addr % 4) != 0)
                        return fault(ctx, w, pc,
                                     FaultCode::MisalignedAccess, lane,
                                     "misaligned shared atomic");
                    std::memcpy(&old, ctx.smem.data() + addr, 4);
                } else {
                    uint32_t value[4] = {0, 0, 0, 0};
                    if (!read_mem(ctx, w, pc, i, lane, addr, 4, value))
                        return false;
                    old = value[0];
                }
                const uint32_t operand = reg_get(lane, i.rb, i.rb_uni);
                const uint32_t compare = reg_get(lane, i.rc, false);
                const bool is_signed = i.typ == aisa::TYP_S32;
                uint32_t next = old;
                switch (sel) {
                    case aisa::atom::ADD:
                        next = old + operand;
                        break;
                    case aisa::atom::MIN:
                        next = is_signed
                                   ? static_cast<uint32_t>(
                                         std::min(static_cast<int32_t>(old),
                                                  static_cast<int32_t>(operand)))
                                   : std::min(old, operand);
                        break;
                    case aisa::atom::MAX:
                        next = is_signed
                                   ? static_cast<uint32_t>(
                                         std::max(static_cast<int32_t>(old),
                                                  static_cast<int32_t>(operand)))
                                   : std::max(old, operand);
                        break;
                    case aisa::atom::AND:
                        next = old & operand;
                        break;
                    case aisa::atom::OR:
                        next = old | operand;
                        break;
                    case aisa::atom::XOR:
                        next = old ^ operand;
                        break;
                    case aisa::atom::EXCH:
                        next = operand;
                        break;
                    case aisa::atom::CAS:
                        next = old == compare ? operand : old;
                        break;
                    default:
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "unknown atomic selector " +
                                         std::to_string(sel));
                }
                if (shared) {
                    std::memcpy(ctx.smem.data() + addr, &next, 4);
                } else {
                    const uint32_t value[4] = {next, 0, 0, 0};
                    if (!write_mem(ctx, w, pc, i, lane, addr, 4, value))
                        return false;
                }
                if (has_rd) reg_set(lane, i.rd, i.rd_uni, old);
                break;
            }
            case aisa::mem::LDC: {
                if (width == 16)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "128-bit constant-bank loads are not "
                                 "supported (bounded global path only)");
                if (!load_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide constant load destination is "
                                       "invalid");
                const int64_t off = i.simm18();
                if (off < 0 || static_cast<uint64_t>(off) + width >
                                   ctx.kernel->constants.size())
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "constant bank load out of range at " +
                                     std::to_string(off));
                if (width > 4 && static_cast<uint64_t>(off) % width != 0)
                    return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                                 "misaligned constant load");
                uint32_t value[4] = {0, 0, 0, 0};
                std::memcpy(value, ctx.kernel->constants.data() + off, width);
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                const bool rd_uni = width <= 4 && i.rd_uni;
                for (size_t n = 0; n < nwords; ++n)
                    reg_set(lane, i.rd + static_cast<int>(n), rd_uni,
                            value[n]);
                break;
            }
            default:
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "unsupported MEM opcode " + std::to_string(op) +
                                 ": " + i.disasm(pc));
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// TEX (the host texture unit)
// ---------------------------------------------------------------------------
//
// Class-5 TEX/TLD read a 48-byte descriptor from the kernel constant bank at
// the byte offset held in `rb`.  The ICD fills it from a combined image
// sampler descriptor: a linear RGBA8_UNORM image plus its sampler state.
// TEX performs normalized nearest/linear filtering with CLAMP_TO_EDGE or
// REPEAT addressing (LOD 0); TLD performs an unfiltered integer texel fetch.
// The lookup itself is the "texture unit": the fragment stage only supplies
// perspective-corrected (u,v), exactly like a hardware TMU.
bool RefBackendImpl::step_tex(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    if (op != aisa::tex::TEX && op != aisa::tex::TXL &&
        op != aisa::tex::TLD && op != aisa::tex::TEX_GRAD &&
        op != aisa::tex::TEX_CUBE) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "texture op " + i.disasm(pc) +
                         " is not implemented (TEX/TXL/TLD/TEX.GRAD/"
                         "TEX.CUBE only)");
    }
    const bool grad_op = op == aisa::tex::TEX_GRAD ||
                         op == aisa::tex::TEX_CUBE;
    const bool cube_grad_op = op == aisa::tex::TEX_CUBE;
    const std::vector<uint8_t>& bank = ctx.kernel->constants;
    auto bank_u32 = [&](uint32_t off) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, bank.data() + off, 4);
        return v;
    };

    // The descriptor offset is uniform across the warp; a per-lane descriptor
    // is not representable in the AISA v1 TEX operand.
    uint32_t desc_off = 0;
    bool have_desc = false;
    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(w.active & (1ull << lane))) continue;
        const uint32_t off = w.r[i.rb][lane];
        if (!have_desc) {
            desc_off = off;
            have_desc = true;
        } else if (off != desc_off) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                         "TEX sampler descriptor offset must be warp-uniform");
        }
    }
    if (!have_desc) return true;
    if (static_cast<uint64_t>(desc_off) + abi::TEXTURE_DESCRIPTOR_BYTES >
        bank.size()) {
        return fault(ctx, w, pc, FaultCode::PageFault, 0,
                     "TEX sampler descriptor offset " + std::to_string(desc_off) +
                         " is outside the constant bank");
    }

    uint64_t base = 0;
    std::memcpy(&base, bank.data() + desc_off + abi::TEXTURE_TEXEL_BASE, 8);
    const uint32_t width = bank_u32(desc_off + abi::TEXTURE_WIDTH);
    const uint32_t height = bank_u32(desc_off + abi::TEXTURE_HEIGHT);
    const uint32_t row_pitch = bank_u32(desc_off + abi::TEXTURE_ROW_PITCH);
    const uint32_t filter = bank_u32(desc_off + abi::TEXTURE_FILTER);
    const uint32_t wrap_u = bank_u32(desc_off + abi::TEXTURE_ADDRESS_U);
    const uint32_t wrap_v = bank_u32(desc_off + abi::TEXTURE_ADDRESS_V);
    const uint32_t format = bank_u32(desc_off + abi::TEXTURE_FORMAT);
    const uint32_t mip_count_word =
        bank_u32(desc_off + abi::TEXTURE_MIP_COUNT);
    const uint32_t mip_count_raw = mip_count_word & 0xffffu;
    const uint32_t layer_count_raw = mip_count_word >> 16;
    const uint32_t mip_stride = bank_u32(desc_off + abi::TEXTURE_MIP_STRIDE);
    const uint32_t flags = bank_u32(desc_off + abi::TEXTURE_FLAGS);
    if ((format & abi::TEXTURE_FORMAT_VULKAN_MAGIC) != 0) {
        // Generic sampled-format path for the mandatory Vulkan 1.1 colour
        // format table.  The descriptor FORMAT word carries the VkFormat;
        // decoded texels are high-precision float or raw integer values.
        const VkFormat vkfmt = static_cast<VkFormat>(
            format & abi::TEXTURE_FORMAT_VULKAN_MASK);
        const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(vkfmt);
        if (!fd || !fd->image_supported ||
            !aurora::fmt::has_sampled_feature(vkfmt)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic sampled format " +
                             std::to_string(static_cast<int>(vkfmt)) +
                             " is not a sampled Vulkan colour format");
        }
        const bool g_arrayed = (flags & abi::TEXTURE_FLAG_ARRAYED) != 0;
        const bool g_cube = (flags & abi::TEXTURE_FLAG_CUBE) != 0;
        const bool g_volume = (flags & abi::TEXTURE_FLAG_VOLUME) != 0;
        const uint32_t g_wrap_w_raw =
            (flags >> abi::TEXTURE_ADDRESS_W_SHIFT) &
            abi::TEXTURE_ADDRESS_W_MASK;
        const bool g_w_mirror_clamp =
            g_volume && (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 &&
            g_wrap_w_raw == abi::TEXTURE_ADDRESS_MIRROR;
        const uint32_t g_wrap_w =
            g_w_mirror_clamp ? abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE
                             : g_wrap_w_raw;
        const bool g_integer = aurora::fmt::is_integer_format(vkfmt);
        const bool g_sint = aurora::fmt::is_sint_format(vkfmt);
        const uint32_t g_bpp = aurora::fmt::bytes_per_texel(vkfmt);
        const uint32_t g_mips = mip_count_raw <= 1 ? 1 : mip_count_raw;
        const uint32_t g_layer_raw = layer_count_raw;
        if (g_bpp == 0 || width == 0 || height == 0 || width > 4096 ||
            height > 4096 || row_pitch < width * g_bpp || filter > 1 ||
            wrap_u > 4 || wrap_v > 4 || g_mips > abi::TEXTURE_MAX_MIPS ||
            mip_stride != 0 || (flags & abi::TEXTURE_FLAG_COMPARE) != 0 ||
            (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 ||
            (flags & abi::TEXTURE_FLAG_SRGB) != 0) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic format descriptor is invalid");
        }
        if (g_volume) {
            if (g_arrayed || g_cube || g_layer_raw < 1 ||
                g_layer_raw > abi::TEXTURE_MAX_DEPTH)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX generic volume descriptor needs depth 1..256 "
                             "and no array/cube flags");
        } else if (g_wrap_w != 0) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX W address mode requires the volume flag");
        }
        if (g_cube) {
            if (width != height)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX cube faces must be square");
            if (g_arrayed) {
                if (g_layer_raw < 6 || g_layer_raw > 60 ||
                    (g_layer_raw % 6) != 0)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "TEX cube array layer count must be 6..60 "
                                 "multiple of 6");
            } else if (g_layer_raw != 6) {
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX single-cube descriptor layer count must be "
                             "6");
            }
        } else if (g_arrayed && !g_volume) {
            if (g_layer_raw < 1 || g_layer_raw > abi::TEXTURE_MAX_LAYERS)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX array layer count outside 1..64");
        } else if (!g_volume && g_layer_raw != 0) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX layer count must be 0 for non-arrayed");
        }
        if (g_integer && (filter != 0 || g_mips > 1 ||
                          op == aisa::tex::TXL || grad_op ||
                          (flags & abi::TEXTURE_FLAG_TRILINEAR) != 0)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX integer formats need nearest filtering, one "
                         "mip and no LOD sampling");
        }
        if (!g_integer && filter == 1 &&
            !aurora::fmt::has_linear_filter_feature(vkfmt)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX linear filtering is not supported for format " +
                             std::to_string(static_cast<int>(vkfmt)));
        }
        const uint32_t g_layer_count =
            g_volume ? 1u : ((g_cube || g_arrayed) ? g_layer_raw : 1u);
        const uint32_t g_depth = g_volume ? g_layer_raw : 1u;
        const uint32_t g_border_mode =
            (flags >> abi::TEXTURE_BORDER_SHIFT) &
            abi::TEXTURE_BORDER_MASK;
        const uint32_t g_reduction =
            (flags >> abi::TEXTURE_REDUCTION_SHIFT) &
            abi::TEXTURE_REDUCTION_MASK;
        const uint32_t g_min_lod =
            (flags >> abi::TEXTURE_MIN_LOD_SHIFT) &
            abi::TEXTURE_LOD_CLAMP_MASK;
        const uint32_t g_max_lod =
            (flags >> abi::TEXTURE_MAX_LOD_SHIFT) &
            abi::TEXTURE_LOD_CLAMP_MASK;
        if (g_border_mode > 2 || g_reduction > 2 || g_min_lod > g_max_lod)
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic descriptor flags are invalid");
        auto g_lw = [&](uint32_t l) { return std::max(1u, width >> l); };
        auto g_lh = [&](uint32_t l) { return std::max(1u, height >> l); };
        auto g_ld = [&](uint32_t l) {
            return g_volume ? std::max(1u, g_depth >> l) : 1u;
        };
        auto g_pitch = [&](uint32_t l) {
            return l == 0 ? row_pitch : g_lw(l) * g_bpp;
        };
        auto g_level_size = [&](uint32_t l) -> uint64_t {
            return static_cast<uint64_t>(g_pitch(l)) * g_lh(l) * g_ld(l);
        };
        auto g_mip_off = [&](uint32_t l) -> uint64_t {
            uint64_t off = 0;
            for (uint32_t i = 0; i < l; ++i) off += g_level_size(i);
            return off;
        };
        const uint64_t g_layer_stride = g_mip_off(g_mips);
        auto g_addr = [&](uint32_t l, uint32_t x, uint32_t y, uint32_t z,
                          uint32_t layer) -> uint64_t {
            return base + static_cast<uint64_t>(layer) * g_layer_stride +
                   g_mip_off(l) +
                   static_cast<uint64_t>(z) * g_pitch(l) * g_lh(l) +
                   static_cast<uint64_t>(y) * g_pitch(l) +
                   static_cast<uint64_t>(x) * g_bpp;
        };
        auto floor_div64 = [](int64_t a, int64_t b) -> int64_t {
            int64_t q = a / b;
            const int64_t r = a % b;
            if (r != 0 && ((r < 0) != (b < 0))) --q;
            return q;
        };
        auto q16c = [](float x, uint32_t mode) -> uint32_t {
            if (std::isnan(x)) return 0;
            if (mode == abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE) {
                const double a = std::fabs(static_cast<double>(x));
                if (a <= 0.0) return 0;
                if (!(a < 1.0)) return 1u << 16;
                return static_cast<uint32_t>(std::floor(a * 65536.0));
            }
            if (std::isinf(x)) return 0;
            if (mode == abi::TEXTURE_ADDRESS_REPEAT) {
                const double f = static_cast<double>(x) -
                                 std::floor(static_cast<double>(x));
                return static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
            }
            if (mode == abi::TEXTURE_ADDRESS_MIRROR) {
                const double f = static_cast<double>(x) -
                                 std::floor(static_cast<double>(x));
                const uint32_t frac =
                    static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
                const int64_t period = static_cast<int64_t>(
                    std::floor(static_cast<double>(x)));
                return (period & 1) ? 65536u - frac : frac;
            }
            if (x <= 0.0f) return 0;
            if (x >= 1.0f) return 1u << 16;
            return static_cast<uint32_t>(
                std::floor(static_cast<double>(x) * 65536.0));
        };
        auto out01 = [](float x) {
            return std::isnan(x) || std::isinf(x) || x < 0.0f || x > 1.0f;
        };
        auto deriv_mag_g = [](uint32_t bits) -> uint32_t {
            const uint32_t exp = (bits >> 23) & 0xffu;
            const uint32_t frac = bits & 0x007fffffu;
            if (exp == 0xffu) return frac == 0 ? 0x400000u : 0u;
            uint64_t mant = exp == 0 ? frac : (frac | 0x00800000u);
            const int shift = exp == 0 ? -133 : static_cast<int>(exp) - 134;
            uint64_t val = shift >= 0 ? (mant << shift) : (mant >> -shift);
            return static_cast<uint32_t>(std::min<uint64_t>(val, 0x400000u));
        };
        auto lod_from_rho_g = [](uint64_t rho) -> int64_t {
            if (rho < (1ull << 16)) return 0;
            int msb = 0;
            for (uint64_t t = rho; t > 1; t >>= 1) ++msb;
            const uint64_t idx = (rho >> (msb - 8)) & 0xffu;
            return (static_cast<int64_t>(msb - 16) << 16) |
                   static_cast<int64_t>(idx << 8);
        };
        auto clamp_idx = [](int64_t i, uint32_t n) -> uint32_t {
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = n - 1;
            return static_cast<uint32_t>(i);
        };
        auto read_bytes = [&](uint32_t l, uint32_t x, uint32_t y, uint32_t z,
                              uint32_t layer, uint32_t lane, uint8_t* out) {
            std::string err;
            if (!ctx.memory->read(g_addr(l, x, y, z, layer), out, g_bpp,
                                  &err)) {
                fault(ctx, w, pc, FaultCode::PageFault, lane,
                      "TEX texel read: " + err);
                return false;
            }
            return true;
        };
        auto tap_f32 = [&](uint32_t l, uint32_t x, uint32_t y, uint32_t z,
                           uint32_t layer, uint32_t lane,
                           float out[4]) -> bool {
            uint8_t raw[16] = {0};
            if (!read_bytes(l, x, y, z, layer, lane, raw)) return false;
            aurora::fmt::decode_f32(vkfmt, raw, out);
            return true;
        };
        auto tap_i64 = [&](uint32_t l, uint32_t x, uint32_t y, uint32_t z,
                           uint32_t layer, uint32_t lane,
                           uint32_t outu[4], int32_t outs[4]) -> bool {
            uint8_t raw[16] = {0};
            if (!read_bytes(l, x, y, z, layer, lane, raw)) return false;
            aurora::fmt::decode_u32(vkfmt, raw, outu);
            aurora::fmt::decode_s32(vkfmt, raw, outs);
            return true;
        };
        // Sample one level with Q16.16 normalized coordinates.  Returns
        // component-wise float values through `out` (or raw integer values in
        // `ou`/`os` when g_integer).
        auto sample_level_f32 = [&](uint32_t l, uint32_t qu, uint32_t qv,
                                    uint32_t qw, uint32_t layer,
                                    uint32_t cube_face, uint32_t lane,
                                    std::array<float, 4>& out) -> bool {
            const uint32_t lw = g_lw(l);
            const uint32_t lh = g_lh(l);
            const uint32_t ld = g_ld(l);
            const uint32_t cube_base = layer - cube_face;
            const int64_t sx = static_cast<int64_t>(qu) * lw;
            const int64_t sy = static_cast<int64_t>(qv) * lh;
            const int64_t sz = static_cast<int64_t>(qw) * ld;
            auto idx_x = [&](int64_t i, uint32_t* ox, uint32_t* ol) -> bool {
                if (g_cube) {
                    const auto ct = abi::texture_cube_seamless_tap(
                        cube_face, i, 0, lw);
                    *ox = ct.x;
                    (void)ct;
                    // The y component must be mapped together below.
                    return true;
                }
                *ox = clamp_idx(i, lw);
                *ol = layer;
                return true;
            };
            (void)idx_x;
            if (filter == 0) {
                const int64_t rx = sx >> 16;
                const int64_t ry = sy >> 16;
                const int64_t rz = sz >> 16;
                uint32_t x = 0, y = 0, tl = layer;
                if (g_cube) {
                    const auto ct = abi::texture_cube_seamless_tap(
                        cube_face, rx, ry, lw);
                    x = ct.x;
                    y = ct.y;
                    tl = cube_base + ct.face;
                } else {
                    x = clamp_idx(rx, lw);
                    y = clamp_idx(ry, lh);
                }
                uint32_t z = g_volume ? clamp_idx(rz, ld) : 0;
                float f[4];
                if (g_integer) {
                    uint32_t u[4];
                    int32_t s[4];
                    if (!tap_i64(l, x, y, z, tl, lane, u, s)) return false;
                    if (g_sint) {
                        for (int c = 0; c < 4; ++c)
                            out[c] = static_cast<float>(s[c]);
                    } else {
                        for (int c = 0; c < 4; ++c)
                            out[c] = static_cast<float>(u[c]);
                    }
                    return true;
                }
                if (!tap_f32(l, x, y, z, tl, lane, f)) return false;
                for (int c = 0; c < 4; ++c) out[c] = f[c];
                return true;
            }
            // Linear filtering: enumerate the 2/4/8 bilinear/trilinear taps.
            const int64_t fx = sx - 32768;
            const int64_t fy = sy - 32768;
            const int64_t fz = sz - 32768;
            const int64_t x0 = floor_div64(fx, 65536);
            const int64_t y0 = floor_div64(fy, 65536);
            const int64_t z0 = floor_div64(fz, 65536);
            const uint32_t tx = static_cast<uint32_t>(fx) & 0xffffu;
            const uint32_t ty = static_cast<uint32_t>(fy) & 0xffffu;
            const uint32_t tz = static_cast<uint32_t>(fz) & 0xffffu;
            const bool z_linear = g_volume;
            const int ztaps = z_linear ? 2 : 1;
            const uint32_t zs[2] = {static_cast<uint32_t>(z0),
                                    static_cast<uint32_t>(z0 + 1)};
            std::array<float, 4> acc{0, 0, 0, 0};
            bool have = false;
            std::array<float, 4> minv{}, maxv{};
            double wsum = 0.0;
            for (int kz = 0; kz < ztaps; ++kz) {
                const double wz = z_linear
                                      ? (kz == 0 ? (65536.0 - tz) / 65536.0
                                                 : tz / 65536.0)
                                      : 1.0;
                if (wz == 0.0) continue;
                const uint32_t iz = g_volume ? clamp_idx(zs[kz], ld) : 0;
                for (int ky = 0; ky < 2; ++ky) {
                    const double wy =
                        ky == 0 ? (65536.0 - ty) / 65536.0 : ty / 65536.0;
                    if (wy == 0.0) continue;
                    for (int kx = 0; kx < 2; ++kx) {
                        const double wx =
                            kx == 0 ? (65536.0 - tx) / 65536.0 : tx / 65536.0;
                        if (wx == 0.0) continue;
                        const int64_t qx =
                            x0 + kx + (kx == 0 ? 0 : 0);
                        const int64_t qy = y0 + ky;
                        uint32_t x = 0, y = 0, tl = layer;
                        if (g_cube) {
                            const auto ct = abi::texture_cube_seamless_tap(
                                cube_face, qx, qy, lw);
                            x = ct.x;
                            y = ct.y;
                            tl = cube_base + ct.face;
                        } else {
                            x = clamp_idx(qx, lw);
                            y = clamp_idx(qy, lh);
                        }
                        float f[4];
                        if (!tap_f32(l, x, y, iz, tl, lane, f)) return false;
                        if (g_reduction == 1 || g_reduction == 2) {
                            if (!have) {
                                for (int c = 0; c < 4; ++c)
                                    minv[c] = maxv[c] = f[c];
                                have = true;
                            } else {
                                for (int c = 0; c < 4; ++c) {
                                    minv[c] = std::min(minv[c], f[c]);
                                    maxv[c] = std::max(maxv[c], f[c]);
                                }
                            }
                        } else {
                            const double w = wx * wy * wz;
                            for (int c = 0; c < 4; ++c)
                                acc[c] = static_cast<float>(
                                    acc[c] + f[c] * static_cast<float>(w));
                            wsum += w;
                        }
                    }
                }
            }
            (void)wsum;
            if (g_reduction == 1)
                out = minv;
            else if (g_reduction == 2)
                out = maxv;
            else
                out = acc;
            return true;
        };
        auto sample_level_int = [&](uint32_t l, uint32_t qu, uint32_t qv,
                                    uint32_t qw, uint32_t layer,
                                    uint32_t cube_face, uint32_t lane,
                                    uint32_t outu[4],
                                    int32_t outs[4]) -> bool {
            const uint32_t lw = g_lw(l);
            const uint32_t lh = g_lh(l);
            const uint32_t ld = g_ld(l);
            const int64_t rx = (static_cast<int64_t>(qu) * lw) >> 16;
            const int64_t ry = (static_cast<int64_t>(qv) * lh) >> 16;
            const int64_t rz = (static_cast<int64_t>(qw) * ld) >> 16;
            uint32_t x = 0, y = 0, tl = layer;
            if (g_cube) {
                const auto ct = abi::texture_cube_seamless_tap(
                    cube_face, rx, ry, lw);
                x = ct.x;
                y = ct.y;
                tl = layer - cube_face + ct.face;
            } else {
                x = clamp_idx(rx, lw);
                y = clamp_idx(ry, lh);
            }
            const uint32_t z = g_volume ? clamp_idx(rz, ld) : 0;
            return tap_i64(l, x, y, z, tl, layer, outu, outs);
        };
        auto border_val = [&](int ch) -> float {
            if (g_border_mode == 2) return 1.0f;
            if (ch == 3 && g_border_mode == 1) return 1.0f;
            return 0.0f;
        };
        auto border_int = [&](int ch) -> uint32_t {
            if (g_border_mode == 2) return 1u;
            if (ch == 3 && g_border_mode == 1) return 1u;
            return 0u;
        };
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            uint32_t layer = 0;
            uint32_t out_words[4] = {0, 0, 0, 0};
            if (op == aisa::tex::TLD) {
                const int32_t x = static_cast<int32_t>(w.r[i.ra][lane]);
                const int32_t y =
                    static_cast<int32_t>(w.r[(i.ra + 1) & 31][lane]);
                uint32_t z = 0;
                if (g_volume) {
                    const int32_t zz =
                        static_cast<int32_t>(w.r[(i.ra + 7) & 31][lane]);
                    if (zz < 0 || static_cast<uint32_t>(zz) >= g_depth) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "TLD z outside volume depth");
                    }
                    z = static_cast<uint32_t>(zz);
                } else if (g_arrayed) {
                    const int32_t ll =
                        static_cast<int32_t>(w.r[(i.ra + 7) & 31][lane]);
                    if (ll < 0 ||
                        static_cast<uint32_t>(ll) >= g_layer_count) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "TLD layer outside array");
                    }
                    layer = static_cast<uint32_t>(ll);
                }
                if (x < 0 || y < 0 ||
                    static_cast<uint32_t>(x) >= width ||
                    static_cast<uint32_t>(y) >= height) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TLD texel outside image");
                }
                uint32_t u[4];
                int32_t s[4];
                if (!tap_i64(0, static_cast<uint32_t>(x),
                             static_cast<uint32_t>(y), z, layer, lane, u,
                             s))
                    return false;
                if (g_integer) {
                    for (int c = 0; c < 4; ++c)
                        out_words[c] = g_sint
                                           ? static_cast<uint32_t>(s[c])
                                           : u[c];
                } else {
                    float f[4];
                    if (!tap_f32(0, static_cast<uint32_t>(x),
                                 static_cast<uint32_t>(y), z, layer, lane,
                                 f))
                        return false;
                    for (int c = 0; c < 4; ++c)
                        out_words[c] = as_bits(f[c]);
                }
                for (int c = 0; c < 4; ++c)
                    w.r[(i.rd + c) & 31][lane] = out_words[c];
                continue;
            }
            const uint32_t raw_u = w.r[i.ra][lane];
            const uint32_t raw_v = w.r[(i.ra + 1) & 31][lane];
            const uint32_t raw_z = w.r[(i.ra + 6) & 31][lane];
            const uint32_t raw_w =
                g_volume ? w.r[(i.ra + 7) & 31][lane] : 0u;
            abi::TextureCubeCoord cube_coord{};
            uint32_t cube_face = 0;
            if (g_cube) {
                if (!abi::texture_cube_map(raw_u, raw_v, raw_z,
                                           &cube_coord)) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "cube direction is zero/NaN");
                }
                if (g_arrayed) {
                    uint32_t cube_index = 0;
                    const uint32_t bits = w.r[(i.ra + 7) & 31][lane];
                    const uint32_t cube_count =
                        g_layer_count / abi::TEXTURE_CUBE_FACES;
                    if (!abi::texture_layer_from_f32(bits, cube_count,
                                                     &cube_index)) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "cube array index outside range");
                    }
                    layer = cube_coord.face +
                            cube_index * abi::TEXTURE_CUBE_FACES;
                } else {
                    layer = cube_coord.face;
                }
                cube_face = layer % abi::TEXTURE_CUBE_FACES;
            } else if (g_arrayed) {
                const uint32_t bits = w.r[(i.ra + 7) & 31][lane];
                if (!abi::texture_layer_from_f32(bits, g_layer_count,
                                                 &layer)) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TEX array layer coordinate outside range");
                }
            }
            const float fu = as_float(raw_u);
            const float fv = as_float(raw_v);
            const float fw = as_float(raw_w);
            if (!g_cube &&
                ((wrap_u == abi::TEXTURE_ADDRESS_BORDER && out01(fu)) ||
                 (wrap_v == abi::TEXTURE_ADDRESS_BORDER && out01(fv)) ||
                 (g_volume && g_wrap_w == abi::TEXTURE_ADDRESS_BORDER &&
                  out01(fw)))) {
                if (g_integer) {
                    for (int c = 0; c < 4; ++c) {
                        const int32_t v =
                            static_cast<int32_t>(border_int(c));
                        out_words[c] = g_sint
                                           ? static_cast<uint32_t>(v)
                                           : static_cast<uint32_t>(
                                                 border_int(c));
                    }
                } else {
                    for (int c = 0; c < 4; ++c)
                        out_words[c] = as_bits(border_val(c));
                }
                for (int c = 0; c < 4; ++c)
                    w.r[(i.rd + c) & 31][lane] = out_words[c];
                continue;
            }
            const uint32_t qu = g_cube ? cube_coord.s_q16
                                       : q16c(fu, wrap_u);
            const uint32_t qv = g_cube ? cube_coord.t_q16
                                       : q16c(fv, wrap_v);
            const uint32_t qw = g_volume ? q16c(fw, g_wrap_w) : 0u;
            if (g_integer) {
                const uint32_t mip = 0;
                uint32_t u[4];
                int32_t s[4];
                if (!sample_level_int(mip, qu, qv, qw, layer, cube_face,
                                      lane, u, s))
                    return false;
                for (int c = 0; c < 4; ++c)
                    out_words[c] = g_sint ? static_cast<uint32_t>(s[c]) : u[c];
                for (int c = 0; c < 4; ++c)
                    w.r[(i.rd + c) & 31][lane] = out_words[c];
                continue;
            }
            const int8_t bias_q44 = static_cast<int8_t>(
                (flags >> abi::TEXTURE_LOD_BIAS_SHIFT) & 0xff);
            int64_t lq = 0;
            if (grad_op) {
                const uint64_t da = std::min<uint64_t>(
                    static_cast<uint64_t>(
                        deriv_mag_g(w.r[(i.ra + 2) & 31][lane])) *
                        width,
                    0xffffffffull);
                const uint64_t db = std::min<uint64_t>(
                    static_cast<uint64_t>(
                        deriv_mag_g(w.r[(i.ra + 3) & 31][lane])) *
                        height,
                    0xffffffffull);
                const uint64_t dc = std::min<uint64_t>(
                    static_cast<uint64_t>(
                        deriv_mag_g(w.r[(i.ra + 4) & 31][lane])) *
                        width,
                    0xffffffffull);
                const uint64_t dd = std::min<uint64_t>(
                    static_cast<uint64_t>(
                        deriv_mag_g(w.r[(i.ra + 5) & 31][lane])) *
                        height,
                    0xffffffffull);
                lq = lod_from_rho_g(
                    std::max(std::max(da, db), std::max(dc, dd)));
            } else if (op == aisa::tex::TXL) {
                float lodf = as_float(w.r[(i.ra + 2) & 31][lane]);
                if (!std::isfinite(lodf)) lodf = 0.0f;
                lodf = std::min(std::max(lodf, 0.0f), 32.0f);
                lq = static_cast<int64_t>(std::floor(lodf * 65536.0f));
            }
            lq += static_cast<int64_t>(bias_q44) * 4096;
            if (grad_op) {
                const int64_t lo =
                    static_cast<int64_t>(std::min(g_min_lod, g_mips - 1))
                    << 16;
                const int64_t hi =
                    static_cast<int64_t>(std::min(g_max_lod, g_mips - 1))
                    << 16;
                lq = std::min(std::max(lq, std::min(lo, hi)), hi);
            } else {
                lq = std::min<int64_t>(
                    std::max<int64_t>(lq, 0), (g_mips - 1) << 16);
            }
            const bool trilinear =
                (flags & abi::TEXTURE_FLAG_TRILINEAR) != 0 && filter == 1 &&
                g_mips > 1;
            std::array<float, 4> c{0, 0, 0, 0};
            if (trilinear) {
                const uint32_t a = static_cast<uint32_t>(lq >> 16);
                uint32_t wgt = static_cast<uint32_t>(lq & 0xffff);
                const uint32_t b = std::min(a + 1, g_mips - 1);
                if (a == b) wgt = 0;
                std::array<float, 4> ca{}, cb{};
                if (!sample_level_f32(a, qu, qv, qw, layer, cube_face, lane,
                                      ca) ||
                    !sample_level_f32(b, qu, qv, qw, layer, cube_face, lane,
                                      cb))
                    return false;
                for (int c2 = 0; c2 < 4; ++c2)
                    c[c2] = static_cast<float>(
                        ca[c2] * (65536.0 - wgt) / 65536.0 +
                        cb[c2] * wgt / 65536.0);
            } else {
                const uint32_t mip = std::min<uint32_t>(
                    static_cast<uint32_t>((lq + 0x8000) >> 16), g_mips - 1);
                if (!sample_level_f32(mip, qu, qv, qw, layer, cube_face, lane,
                                      c))
                    return false;
            }
            for (int n = 0; n < 4; ++n)
                w.r[(i.rd + n) & 31][lane] = as_bits(c[n]);
        }
        return true;
    }
    if (ycbcr::texture_is_ycbcr_format(format)) {
        // Bounded core Vulkan 1.1 multi-planar Y'CbCr sampling with the
        // shared fixed-point conversion contract.  Validation is strict and
        // any deviation faults code 1 loudly instead of falling back to a
        // single-plane RGBA descriptor interpretation.
        if ((op != aisa::tex::TEX && op != aisa::tex::TXL &&
             op != aisa::tex::TEX_GRAD)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "YCbCr descriptors support TEX/TXL/TEX.GRAD only "
                         "(no TLD/TEX.CUBE)");
        }
        const bool ycbcr_xsub = ycbcr::texture_ycbcr_x_subsampled(format);
        const bool ycbcr_ysub = ycbcr::texture_ycbcr_y_subsampled(format);
        const bool ycbcr_3plane = ycbcr::texture_ycbcr_is_3plane(format);
        const uint32_t ymodel =
            (mip_stride >> ycbcr::TEXTURE_YCBCR_MODEL_SHIFT) &
            ycbcr::TEXTURE_YCBCR_MODEL_MASK;
        const bool model_ok =
            ymodel <= ycbcr::TEXTURE_YCBCR_MODEL_YCBCR_2020;
        const uint32_t swz_r = ycbcr::texture_ycbcr_swizzle(
            mip_stride, ycbcr::TEXTURE_YCBCR_SWIZZLE_R_SHIFT);
        const uint32_t swz_g = ycbcr::texture_ycbcr_swizzle(
            mip_stride, ycbcr::TEXTURE_YCBCR_SWIZZLE_G_SHIFT);
        const uint32_t swz_b = ycbcr::texture_ycbcr_swizzle(
            mip_stride, ycbcr::TEXTURE_YCBCR_SWIZZLE_B_SHIFT);
        const uint32_t swz_a = ycbcr::texture_ycbcr_swizzle(
            mip_stride, ycbcr::TEXTURE_YCBCR_SWIZZLE_A_SHIFT);
        const bool swizzle_ok =
            swz_r <= ycbcr::TEXTURE_SWIZZLE_A &&
            swz_g <= ycbcr::TEXTURE_SWIZZLE_A &&
            swz_b <= ycbcr::TEXTURE_SWIZZLE_A &&
            swz_a <= ycbcr::TEXTURE_SWIZZLE_A;
        if (width == 0 || height == 0 || width > 4096 || height > 4096 ||
            (ycbcr_xsub && (width & 1u) != 0) ||
            (ycbcr_ysub && (height & 1u) != 0) ||
            row_pitch != width || filter > 1 || wrap_u > 0 || wrap_v > 0 ||
            flags != 0 || mip_count_word != 1u ||
            (mip_stride & ~ycbcr::TEXTURE_YCBCR_CONFIG_VALID) != 0 ||
            !model_ok || !swizzle_ok || (base & 63u) != 0) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "YCbCr TEX descriptor is invalid (2D extent with "
                         "subsampling-aligned dimensions, rowPitch==width, "
                         "CLAMP, no flags/mips/layers, valid model/range/"
                         "offset/filter/swizzle config, 64-byte aligned base)");
        }
        const uint64_t plane1_base = base + ycbcr::texture_ycbcr_plane1_offset(
            width, height, row_pitch);
        const uint64_t plane2_base =
            base + ycbcr::texture_ycbcr_plane2_offset(format, width, height,
                                                      row_pitch);
        const uint32_t chroma_w = ycbcr::texture_ycbcr_chroma_width(format, width);
        const uint32_t chroma_h =
            ycbcr::texture_ycbcr_chroma_height(format, height);
        const uint32_t chroma_pitch =
            ycbcr::texture_ycbcr_chroma_row_pitch(format, width);
        const bool x_cosited =
            (mip_stride & ycbcr::TEXTURE_YCBCR_FLAG_X_COSITED) != 0;
        const bool y_cosited =
            (mip_stride & ycbcr::TEXTURE_YCBCR_FLAG_Y_COSITED) != 0;
        const bool chroma_linear =
            (mip_stride & ycbcr::TEXTURE_YCBCR_FLAG_CHROMA_LINEAR) != 0;
        const bool luma_linear = filter == 1;
        auto q16_clamp = [](uint32_t bits) -> uint32_t {
            const float x = as_float(bits);
            if (std::isnan(x) || x <= 0.0f) return 0u;
            if (x >= 1.0f) return 65536u;
            return static_cast<uint32_t>(
                std::floor(static_cast<double>(x) * 65536.0));
        };
        auto clamp_idx = [](int64_t i, uint32_t n) -> uint32_t {
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = n - 1;
            return static_cast<uint32_t>(i);
        };
        auto bilin8 = [](uint8_t a00, uint8_t a10, uint8_t a01, uint8_t a11,
                         uint32_t tx, uint32_t ty) -> uint8_t {
            const int64_t invx = 65536 - tx;
            const int64_t invy = 65536 - ty;
            const int64_t h0 = static_cast<int64_t>(a00) * invx +
                               static_cast<int64_t>(a10) * tx;
            const int64_t h1 = static_cast<int64_t>(a01) * invx +
                               static_cast<int64_t>(a11) * tx;
            const uint64_t v = static_cast<uint64_t>(h0) * invy +
                               static_cast<uint64_t>(h1) * ty;
            return static_cast<uint8_t>((v + (1ull << 31)) >> 32);
        };
        const uint32_t rd = i.rd;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint32_t qu = q16_clamp(w.r[i.ra][lane]);
            const uint32_t qv = q16_clamp(w.r[(i.ra + 1) & 31][lane]);
            const uint64_t luma_u = static_cast<uint64_t>(qu) * width;
            const uint64_t luma_v = static_cast<uint64_t>(qv) * height;
            auto read_luma = [&](uint32_t x, uint32_t y,
                                 uint8_t* out) -> bool {
                const uint64_t addr = base +
                    static_cast<uint64_t>(y) * row_pitch + x;
                std::string err;
                if (!ctx.memory->check_protected_access(
                        addr, 1, false, ctx.protected_operation, &err)) {
                    fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
                    return false;
                }
                if (!ctx.memory->read(addr, out, 1, &err)) {
                    fault(ctx, w, pc, FaultCode::PageFault, lane,
                          "YCbCr luma read: " + err);
                    return false;
                }
                return true;
            };
            uint8_t y8 = 0;
            if (!luma_linear) {
                const uint32_t x =
                    clamp_idx(static_cast<int64_t>(luma_u >> 16), width);
                const uint32_t y =
                    clamp_idx(static_cast<int64_t>(luma_v >> 16), height);
                if (!read_luma(x, y, &y8)) return false;
            } else {
                const int64_t fx =
                    static_cast<int64_t>(luma_u) - 32768;
                const int64_t fy =
                    static_cast<int64_t>(luma_v) - 32768;
                const int64_t x0 = ycbcr::texture_ycbcr_floor_shr(fx, 16);
                const int64_t y0 = ycbcr::texture_ycbcr_floor_shr(fy, 16);
                const uint32_t tx = static_cast<uint32_t>(fx) & 0xffffu;
                const uint32_t ty = static_cast<uint32_t>(fy) & 0xffffu;
                const uint32_t ix0 = clamp_idx(x0, width);
                const uint32_t ix1 = clamp_idx(x0 + 1, width);
                const uint32_t iy0 = clamp_idx(y0, height);
                const uint32_t iy1 = clamp_idx(y0 + 1, height);
                uint8_t c00, c10, c01, c11;
                if (!read_luma(ix0, iy0, &c00) ||
                    !read_luma(ix1, iy0, &c10) ||
                    !read_luma(ix0, iy1, &c01) ||
                    !read_luma(ix1, iy1, &c11))
                    return false;
                y8 = bilin8(c00, c10, c01, c11, tx, ty);
            }
            const uint64_t chroma_u =
                ycbcr_xsub
                    ? ((luma_u + (x_cosited ? 32768ull : 0ull)) >> 1)
                    : luma_u;
            const uint64_t chroma_v =
                ycbcr_ysub
                    ? ((luma_v + (y_cosited ? 32768ull : 0ull)) >> 1)
                    : luma_v;
            auto read_chroma = [&](uint32_t x, uint32_t y, uint8_t* cb,
                                   uint8_t* cr) -> bool {
                if (ycbcr_3plane) {
                    const uint64_t off = static_cast<uint64_t>(y) *
                                             chroma_pitch + x;
                    uint8_t a = 0, b = 0;
                    std::string err;
                    if (!ctx.memory->read(plane1_base + off, &a, 1, &err) ||
                        !ctx.memory->read(plane2_base + off, &b, 1, &err)) {
                        fault(ctx, w, pc, FaultCode::PageFault, lane,
                              "YCbCr chroma read: " + err);
                        return false;
                    }
                    *cb = a;
                    *cr = b;
                    return true;
                }
                const uint64_t addr = plane1_base +
                    static_cast<uint64_t>(y) * chroma_pitch +
                    static_cast<uint64_t>(x) * 2;
                uint8_t pair[2] = {0, 0};
                std::string err;
                if (!ctx.memory->check_protected_access(
                        addr, 2, false, ctx.protected_operation, &err)) {
                    fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
                    return false;
                }
                if (!ctx.memory->read(addr, pair, 2, &err)) {
                    fault(ctx, w, pc, FaultCode::PageFault, lane,
                          "YCbCr chroma read: " + err);
                    return false;
                }
                *cb = pair[0];
                *cr = pair[1];
                return true;
            };
            uint8_t cb8 = 0, cr8 = 0;
            if (!chroma_linear) {
                const uint32_t x =
                    clamp_idx(static_cast<int64_t>(chroma_u >> 16), chroma_w);
                const uint32_t y =
                    clamp_idx(static_cast<int64_t>(chroma_v >> 16), chroma_h);
                if (!read_chroma(x, y, &cb8, &cr8)) return false;
            } else {
                const int64_t fx =
                    static_cast<int64_t>(chroma_u) - 32768;
                const int64_t fy =
                    static_cast<int64_t>(chroma_v) - 32768;
                const int64_t x0 = ycbcr::texture_ycbcr_floor_shr(fx, 16);
                const int64_t y0 = ycbcr::texture_ycbcr_floor_shr(fy, 16);
                const uint32_t tx = static_cast<uint32_t>(fx) & 0xffffu;
                const uint32_t ty = static_cast<uint32_t>(fy) & 0xffffu;
                const uint32_t ix0 = clamp_idx(x0, chroma_w);
                const uint32_t ix1 = clamp_idx(x0 + 1, chroma_w);
                const uint32_t iy0 = clamp_idx(y0, chroma_h);
                const uint32_t iy1 = clamp_idx(y0 + 1, chroma_h);
                uint8_t cb00, cr00, cb10, cr10, cb01, cr01, cb11, cr11;
                if (!read_chroma(ix0, iy0, &cb00, &cr00) ||
                    !read_chroma(ix1, iy0, &cb10, &cr10) ||
                    !read_chroma(ix0, iy1, &cb01, &cr01) ||
                    !read_chroma(ix1, iy1, &cb11, &cr11))
                    return false;
                cb8 = bilin8(cb00, cb10, cb01, cb11, tx, ty);
                cr8 = bilin8(cr00, cr10, cr01, cr11, tx, ty);
            }
            uint32_t out[4] = {0, 0, 0, 0};
            ycbcr::texture_ycbcr_sample_bits(mip_stride, y8, cb8, cr8, out);
            for (int n = 0; n < 4; ++n)
                w.r[(rd + n) & 31][lane] = out[n];
        }
        return true;
    }
    const bool arrayed = (flags & abi::TEXTURE_FLAG_ARRAYED) != 0;
    const bool cube = (flags & abi::TEXTURE_FLAG_CUBE) != 0;
    const bool volume = (flags & abi::TEXTURE_FLAG_VOLUME) != 0;
    const uint32_t wrap_w_raw =
        (flags >> abi::TEXTURE_ADDRESS_W_SHIFT) &
        abi::TEXTURE_ADDRESS_W_MASK;
    // Volume descriptor W MIRROR_CLAMP_TO_EDGE uses FLAGS bits 31:29 = 110;
    // bit 31 is otherwise the ASTC HDR-profile selector (invalid on volumes).
    const bool w_mirror_clamp =
        volume && (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 &&
        wrap_w_raw == abi::TEXTURE_ADDRESS_MIRROR;
    const uint32_t wrap_w =
        w_mirror_clamp ? abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE
                       : wrap_w_raw;
    const bool integer_fmt = format == abi::TEXTURE_FORMAT_RGBA8_UINT ||
                             format == abi::TEXTURE_FORMAT_RGBA8_SINT;
    const bool astc_fmt = tex::is_astc_format(format);
    const bool astc_hdr_f16 = tex::is_astc_hdr_f16_format(format);
    const bool astc_any = astc_fmt || astc_hdr_f16;
    const bool astc_hdr_profile =
        (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 && !w_mirror_clamp;
    const bool compressed = tex::is_bc_format(format) || astc_any;
    const bool depth_fmt =
        format >= abi::TEXTURE_FORMAT_R8_UNORM &&
        format <= abi::TEXTURE_FORMAT_D32_SFLOAT;
    const uint32_t bpp = format == abi::TEXTURE_FORMAT_R8_UNORM
                             ? 1
                             : (format == abi::TEXTURE_FORMAT_R16_UNORM ||
                                format == abi::TEXTURE_FORMAT_D16_UNORM)
                                   ? 2
                                   : 4;
    const bool compare =
        depth_fmt && (flags & abi::TEXTURE_FLAG_COMPARE) != 0;
    const uint32_t cmp_op = compare
                                ? (flags >> abi::TEXTURE_COMPARE_OP_SHIFT) &
                                      0x7u
                                : 0u;
    // Bits 16..17 carry the sampler reduction mode when compare is disabled;
    // bit 18 is reserved in that case (Vulkan forbids compareEnable with the
    // MIN/MAX reduction modes, so the compare-op field is free).
    const uint32_t reduction =
        compare ? 0u
                : ((flags >> abi::TEXTURE_REDUCTION_SHIFT) &
                   abi::TEXTURE_REDUCTION_MASK);
    const bool reduction_reserved_bit =
        !compare && (((flags >> 18) & 1u) != 0);
    const uint32_t aniso_code =
        (flags >> abi::TEXTURE_ANISO_SHIFT) & abi::TEXTURE_ANISO_MASK;
    const uint32_t aniso = aniso_code == 1   ? 2u
                           : aniso_code == 2 ? 4u
                           : aniso_code == 3 ? 8u
                                             : 1u;
    const uint32_t block_bytes =
        compressed ? (astc_any ? 16u : tex::bc_block_bytes(format)) : 0u;
    uint32_t block_w = 4, block_h = 4;
    if (astc_any) tex::astc_block_dims(format, &block_w, &block_h);
    const uint32_t row_bytes =
        compressed
            ? ((width + block_w - 1) / block_w) * block_bytes
            : width * bpp;
    if (width == 0 || height == 0 || width > 4096 || height > 4096 ||
        row_pitch < row_bytes || filter > 1 || wrap_u > 4 || wrap_v > 4) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX descriptor is invalid (1..4096, filter 0/1, "
                     "wrap 0..4, rowPitch >= the row size)");
    }
    if (volume && (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 &&
        !w_mirror_clamp) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX volume W bit31 combination is reserved unless the "
                     "W field is 2 (MIRROR_CLAMP_TO_EDGE)");
    }
    if (format > ycbcr::TEXTURE_FORMAT_MAX ||
        (format >= 60u && format <= 63u) ||
        (format >= 92u && format <= 95u)) {
        const char* extra =
            (format >= 92u && format <= 95u)
                ? " (BC6H/BC7 IDs 92..95 are outside the bounded subset)"
                : "";
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX format " + std::to_string(format) +
                         " is not supported" + extra +
                         " (RGBA8_UNORM/SRGB/UINT/SINT, BC1..BC5, "
                         "R8/R16/D16/D32, ASTC LDR 16..59, ASTC HDR RGBA16F "
                         "2D 64..77, ASTC HDR RGBA16F 2D-slice volumes "
                         "78..91, YCbCr 96..100; 60..63 and 92..95 "
                         "reserved)");
    }
    if (astc_hdr_profile && (!astc_fmt || (format & 1u) != 0)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX ASTC HDR-profile flag requires an even (UNORM) "
                     "ASTC footprint format 16..59");
    }
    // R8_UNORM may be sampled as an ordinary single-channel colour texture
    // when compareEnable is off (used by YCbCr plane views); the other depth
    // formats remain compare-only in this bounded subset.
    if (depth_fmt && !compare &&
        format != abi::TEXTURE_FORMAT_R8_UNORM) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX depth formats need compareEnable");
    }
    if (!depth_fmt && (flags & abi::TEXTURE_FLAG_COMPARE) != 0) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX compareEnable needs an R8/R16/D16/D32 format");
    }

    if (aniso_code != 0 && (integer_fmt || compressed)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX anisotropy needs a colour or depth format and no "
                     "integer/BC/ASTC sampling");
    }
    if (aniso_code != 0 && op == aisa::tex::TLD) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX anisotropy does not apply to TLD fetches");
    }
    if (compare && op != aisa::tex::TEX &&
        op != aisa::tex::TEX_GRAD && op != aisa::tex::TEX_CUBE) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX depth compare supports TEX, TEX.GRAD and TEX.CUBE "
                     "only (no TLD/TXL)");
    }
    if (cube && op == aisa::tex::TLD) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "cube texture descriptors do not support TLD fetches");
    }
    if (cube && compare && grad_op && !cube_grad_op) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "cube shadow implicit-LOD compare needs the TEX.CUBE "
                     "(opcode 9) reference-register encoding");
    }
    if (cube_grad_op && !(cube && compare)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX.CUBE requires a cube depth-compare descriptor");
    }
    if (compressed &&
        ((row_pitch % block_bytes) != 0 || (base % block_bytes) != 0 ||
         (mip_stride != 0 && (mip_stride % block_bytes) != 0))) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX compressed base/rowPitch/mipStride must be "
                     "aligned to " + std::to_string(block_bytes) + " bytes");
    }
    if (volume) {
        if (arrayed || cube) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX volume descriptors cannot be arrayed or cube");
        }
        if (compressed) {
            if (astc_hdr_f16) {
                if (!tex::is_astc_hdr_f16_volume_format(format)) {
                    return fault(
                        ctx, w, pc, FaultCode::IllegalInstruction, 0,
                        "TEX ASTC HDR RGBA16F volumes require additive "
                        "volume IDs 78..91");
                }
            } else {
                if (astc_fmt && !tex::is_astc_volume_format(format)) {
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "TEX ASTC volume footprint " +
                                     std::to_string(format) +
                                     " is not a standard 2D footprint "
                                     "(16..43 UNORM/sRGB)");
                }
                if (astc_hdr_profile) {
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "TEX ASTC HDR profile is not supported for "
                                 "volumes");
                }
            }
            if (!astc_fmt && !tex::is_bc_format(format)) {
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX volume compressed format " +
                                 std::to_string(format) + " is not supported");
            }
        }
        if (layer_count_raw < 1 ||
            layer_count_raw > abi::TEXTURE_MAX_DEPTH) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX 3D depth " +
                             std::to_string(layer_count_raw) +
                             " is outside 1.." +
                             std::to_string(abi::TEXTURE_MAX_DEPTH));
        }
    } else if (wrap_w != 0) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX W address mode requires the volume flag");
    }
    if (astc_hdr_f16 && volume &&
        !tex::is_astc_hdr_f16_volume_format(format)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX ASTC HDR RGBA16F volume IDs 78..91 are required "
                     "with the volume flag");
    }
    if (astc_hdr_f16 && !volume &&
        tex::is_astc_hdr_f16_volume_format(format)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX ASTC HDR RGBA16F volume IDs 78..91 require the "
                     "volume flag");
    }
    if (cube) {
        if (width != height) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX cube faces must be square (width == height, got " +
                             std::to_string(width) + "x" +
                             std::to_string(height) + ")");
        }
        if (arrayed) {
            if (layer_count_raw < abi::TEXTURE_CUBE_FACES ||
                layer_count_raw > abi::TEXTURE_CUBE_MAX_LAYERS ||
                (layer_count_raw % abi::TEXTURE_CUBE_FACES) != 0) {
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX cube array layer count " +
                                 std::to_string(layer_count_raw) +
                                 " must be 6..60 and a multiple of 6");
            }
        } else if (layer_count_raw != abi::TEXTURE_CUBE_FACES) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX single-cube descriptor layer count must be 6 "
                         "(got " + std::to_string(layer_count_raw) + ")");
        }
    } else if (arrayed && !volume) {
        if (layer_count_raw < 1 || layer_count_raw > abi::TEXTURE_MAX_LAYERS) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX array layer count " +
                             std::to_string(layer_count_raw) +
                             " is outside 1.." +
                             std::to_string(abi::TEXTURE_MAX_LAYERS));
        }
    } else if (!volume && layer_count_raw != 0) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX layer count must be 0 for a non-arrayed "
                     "descriptor");
    }
    const uint32_t layer_count = volume
                                     ? 1u
                                     : ((cube || arrayed) ? layer_count_raw
                                                          : 1u);
    const uint32_t depth = volume ? layer_count_raw : 1u;
    const uint32_t mips = mip_count_raw <= 1 ? 1 : mip_count_raw;
    if (integer_fmt &&
        (filter != 0 ||
         (flags & (abi::TEXTURE_FLAG_SRGB | abi::TEXTURE_FLAG_TRILINEAR)) !=
             0 ||
         mips > 1 || op == aisa::tex::TXL || grad_op)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX integer formats need nearest filtering, one mip "
                     "level and no sRGB/LOD sampling (TEX/TLD only)");
    }
    if (mips > abi::TEXTURE_MAX_MIPS) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX mip count " + std::to_string(mips) +
                         " exceeds the 4096-level ladder (max 13)");
    }
    if (astc_hdr_f16) {
        const uint32_t bad_flags =
            abi::TEXTURE_FLAG_SRGB | abi::TEXTURE_FLAG_TRILINEAR |
            abi::TEXTURE_FLAG_COMPARE | abi::TEXTURE_FLAG_ARRAYED |
            abi::TEXTURE_FLAG_CUBE;
        if (filter != 0 || (flags & bad_flags) != 0 || astc_hdr_profile ||
            (mip_count_raw > 1) || op == aisa::tex::TXL ||
            aniso_code != 0 || (!volume && layer_count_raw != 0)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX ASTC HDR RGBA16F needs nearest filtering, one "
                         "mip level, 2D/volume TEX/TEX.GRAD/TLD only and no "
                         "sRGB/trilinear/compare/aniso/array/cube/profile "
                         "flags");
        }
    }
    if (mip_stride != 0 && (mip_stride % 4) != 0) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX mip stride " + std::to_string(mip_stride) +
                         " must be 0 or a multiple of 4");
    }
    if ((flags & ~abi::TEXTURE_FLAG_VALID) != 0 ||
        (!volume && (flags & 0x70000000u) != 0)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX descriptor flags use reserved bits");
    }
    if (reduction > abi::TEXTURE_REDUCTION_MAX || reduction_reserved_bit) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX reduction mode 3 / flag bit 18 is reserved when "
                     "compare is disabled");
    }
    const uint32_t border_mode =
        (flags >> abi::TEXTURE_BORDER_SHIFT) & abi::TEXTURE_BORDER_MASK;
    if (border_mode > 2) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX border colour " + std::to_string(border_mode) +
                         " is not supported (0/1/2)");
    }
    const uint32_t min_lod =
        (flags >> abi::TEXTURE_MIN_LOD_SHIFT) & abi::TEXTURE_LOD_CLAMP_MASK;
    const uint32_t max_lod =
        (flags >> abi::TEXTURE_MAX_LOD_SHIFT) & abi::TEXTURE_LOD_CLAMP_MASK;
    if (min_lod > max_lod) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX minLod " + std::to_string(min_lod) +
                         " exceeds maxLod " + std::to_string(max_lod));
    }
    const bool srgb = format == abi::TEXTURE_FORMAT_RGBA8_SRGB ||
                      format == abi::TEXTURE_FORMAT_BC1_SRGB ||
                      format == abi::TEXTURE_FORMAT_BC2_SRGB ||
                      format == abi::TEXTURE_FORMAT_BC3_SRGB ||
                      (astc_fmt && (format & 1u) != 0) ||
                      (flags & abi::TEXTURE_FLAG_SRGB) != 0;
    // Mipmap LINEAR blends the two mip levels after per-level filtering.  The
    // historical weighted-average path keeps its linear-filter gate; MIN/MAX
    // reduction also blends nearest-filter footprints across mips.
    const bool trilinear = (flags & abi::TEXTURE_FLAG_TRILINEAR) != 0 &&
                           (filter == 1 || reduction != 0) && mips > 1;
    const int8_t bias_q44 =
        static_cast<int8_t>((flags >> abi::TEXTURE_LOD_BIAS_SHIFT) & 0xff);

    auto level_width = [&](uint32_t l) {
        return std::max(1u, width >> l);
    };
    auto level_height = [&](uint32_t l) {
        return std::max(1u, height >> l);
    };
    auto level_depth = [&](uint32_t l) -> uint32_t {
        return volume ? std::max(1u, depth >> l) : 1u;
    };
    auto level_pitch = [&](uint32_t l) {
        if (l == 0) return row_pitch;
        const uint32_t lw = level_width(l);
        return compressed ? ((lw + block_w - 1) / block_w) * block_bytes
                          : lw * bpp;
    };
    auto level_rows = [&](uint32_t l) -> uint32_t {
        const uint32_t lh = level_height(l);
        return compressed ? (lh + block_h - 1) / block_h : lh;
    };
    auto level_slice_bytes = [&](uint32_t l) -> uint64_t {
        return static_cast<uint64_t>(level_pitch(l)) * level_rows(l);
    };
    auto volume_mip_offset = [&](uint32_t l) -> uint64_t {
        uint64_t off = 0;
        for (uint32_t i = 0; i < l; ++i)
            off += level_slice_bytes(i) * level_depth(i);
        return off;
    };
    auto packed_mip_offset = [&](uint32_t l) -> uint64_t {
        if (volume) return volume_mip_offset(l);
        if (compressed) {
            return abi::texture_mip_offset_compressed(
                width, height, row_pitch, block_w, block_h, block_bytes, l);
        }
        return abi::texture_mip_offset(width, height, row_pitch, l);
    };
    // Array layout: each layer holds a complete mip ladder at
    // base + layer * layerStride (mipStride*mips for a strided ladder or the
    // packed total of all levels for mipStride == 0).  Volume mip levels pack
    // depth_i z-slices each (slice = pitch_i * block rows_i).
    const uint64_t packed_layer_bytes = packed_mip_offset(mips);
    const uint64_t layer_stride =
        mip_stride != 0 ? static_cast<uint64_t>(mip_stride) * mips
                        : packed_layer_bytes;
    auto level_base = [&](uint32_t l, uint32_t layer) -> uint64_t {
        const uint64_t off =
            mip_stride != 0
                ? static_cast<uint64_t>(l) * mip_stride
                : packed_mip_offset(l);
        return base + static_cast<uint64_t>(layer) * layer_stride + off;
    };

    // Wrap one normalized coordinate: repeat uses the fractional part, mirror
    // flips odd periods, clamp pins to [0,1] (edge texels are then selected by
    // the index clamp) and border is clamped here after the border test.
    auto wrap_coord = [](float x, uint32_t mode) -> float {
        if (!(x == x)) return 0.0f;  // NaN -> 0
        if (mode == abi::TEXTURE_ADDRESS_REPEAT) return x - std::floor(x);
        if (mode == abi::TEXTURE_ADDRESS_MIRROR) {
            const float f = x - std::floor(x);
            const int64_t period = static_cast<int64_t>(std::floor(x));
            return (period & 1) ? 1.0f - f : f;
        }
        if (mode == abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE) {
            const float a = std::fabs(x);
            if (a > 1.0f) return 1.0f;
            return a;
        }
        if (x < 0.0f) return 0.0f;
        if (x > 1.0f) return 1.0f;
        return x;
    };
    auto outside01 = [](float x) {
        return std::isnan(x) || std::isinf(x) || x < 0.0f || x > 1.0f;
    };
    auto load_texel = [&](uint32_t level, uint32_t x, uint32_t y,
                          uint32_t lane, uint32_t layer, uint8_t* out,
                          uint32_t z = 0) {
        const uint64_t zoff =
            volume ? static_cast<uint64_t>(z) * level_slice_bytes(level) : 0;
        const uint64_t addr =
            level_base(level, layer) + zoff +
            (compressed
                 ? static_cast<uint64_t>(y / block_h) * level_pitch(level) +
                       static_cast<uint64_t>(x / block_w) * block_bytes
                 : static_cast<uint64_t>(y) * level_pitch(level) +
                       static_cast<uint64_t>(x) * bpp);
        std::string err;
        if (compressed) {
            uint8_t block[16] = {0};
            if (!ctx.memory->check_protected_access(
                    addr, block_bytes, false, ctx.protected_operation, &err)) {
                fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
                return false;
            }
            if (!ctx.memory->read(addr, block, block_bytes, &err)) {
                fault(ctx, w, pc, FaultCode::PageFault, lane,
                      "TEX block read: " + err);
                return false;
            }
            tex::Rgba8 c{};
            if (astc_fmt) {
                if (!tex::decode_astc(format, block, x % block_w,
                                      y % block_h, &c, astc_hdr_profile,
                                      volume)) {
                    fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                          "TEX ASTC block at mip " +
                              std::to_string(level) + " (" +
                              std::to_string(x / block_w) + "," +
                              std::to_string(y / block_h) +
                              ") uses an unsupported or illegal mode");
                    return false;
                }
            } else {
                c = tex::decode_bc(format, block, (y & 3) * 4 + (x & 3));
            }
            out[0] = c.r;
            out[1] = c.g;
            out[2] = c.b;
            out[3] = c.a;
            return true;
        }
        if (format == abi::TEXTURE_FORMAT_R8_UNORM) {
            if (!ctx.memory->check_protected_access(
                    addr, 1, false, ctx.protected_operation, &err)) {
                fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
                return false;
            }
            uint8_t b = 0;
            if (!ctx.memory->read(addr, &b, 1, &err)) {
                fault(ctx, w, pc, FaultCode::PageFault, lane,
                      "TEX texel read: " + err);
                return false;
            }
            out[0] = b;
            out[1] = 0;
            out[2] = 0;
            out[3] = 255;
            return true;
        }
        if (!ctx.memory->check_protected_access(
                addr, 4, false, ctx.protected_operation, &err)) {
            fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
            return false;
        }
        if (!ctx.memory->read(addr, out, 4, &err)) {
            fault(ctx, w, pc, FaultCode::PageFault, lane,
                  "TEX texel read: " + err);
            return false;
        }
        return true;
    };
    auto load_texel_f32 = [&](uint32_t level, uint32_t x, uint32_t y,
                              uint32_t lane, uint32_t layer, uint32_t out[4],
                              uint32_t z = 0) -> bool {
        const uint64_t zoff =
            volume ? static_cast<uint64_t>(z) * level_slice_bytes(level) : 0;
        const uint64_t addr =
            level_base(level, layer) + zoff +
            static_cast<uint64_t>(y / block_h) * level_pitch(level) +
            static_cast<uint64_t>(x / block_w) * block_bytes;
        uint8_t block[16] = {0};
        std::string err;
        if (!ctx.memory->check_protected_access(
                addr, 16, false, ctx.protected_operation, &err)) {
            fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
            return false;
        }
        if (!ctx.memory->read(addr, block, 16, &err)) {
            fault(ctx, w, pc, FaultCode::PageFault, lane,
                  "TEX block read: " + err);
            return false;
        }
        tex::AstcF16 c{};
        if (!tex::decode_astc_hdr_f16(format, block, x % block_w,
                                      y % block_h, &c, volume)) {
            fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                  "TEX ASTC HDR RGBA16F block at mip " +
                      std::to_string(level) + " (" +
                      std::to_string(x / block_w) + "," +
                      std::to_string(y / block_h) +
                      ") uses an unsupported or illegal encoding");
            return false;
        }
        out[0] = tex::astc_half_to_f32(c.r);
        out[1] = tex::astc_half_to_f32(c.g);
        out[2] = tex::astc_half_to_f32(c.b);
        out[3] = tex::astc_half_to_f32(c.a);
        return true;
    };
    // Exact G6.6e paths.  Depth compare and multi-tap anisotropy are defined
    // by the same Q16.16 integer contract as the RTL TMU and the Python
    // emulator, so host and RTL results are word-for-word equal.
    auto load_raw = [&](uint32_t level, uint32_t x, uint32_t y,
                        uint32_t lane, uint32_t layer, uint32_t* out,
                        uint32_t z = 0) -> bool {
        const uint64_t zoff =
            volume ? static_cast<uint64_t>(z) * level_slice_bytes(level) : 0;
        const uint64_t addr = level_base(level, layer) + zoff +
                              static_cast<uint64_t>(y) * level_pitch(level) +
                              static_cast<uint64_t>(x) * bpp;
        uint8_t bytes[4] = {0};
        std::string err;
        if (!ctx.memory->check_protected_access(
                addr, bpp, false, ctx.protected_operation, &err)) {
            fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
            return false;
        }
        if (!ctx.memory->read(addr, bytes, bpp, &err)) {
            fault(ctx, w, pc, FaultCode::PageFault, lane,
                  "TEX depth read: " + err);
            return false;
        }
        uint32_t v = 0;
        for (uint32_t i = 0; i < bpp; ++i)
            v |= static_cast<uint32_t>(bytes[i]) << (8 * i);
        *out = v;
        return true;
    };
    auto bits_to_float = [](uint32_t b) {
        float f = 0.0f;
        std::memcpy(&f, &b, 4);
        return f;
    };
    auto q16_coord = [](float x, uint32_t mode) -> uint32_t {
        if (std::isnan(x)) return 0;
        if (mode == abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE) {
            const double a = std::fabs(static_cast<double>(x));
            if (a <= 0.0) return 0;
            if (!(a < 1.0)) return 1u << 16;  // includes +inf
            return static_cast<uint32_t>(std::floor(a * 65536.0));
        }
        if (std::isinf(x)) return 0;
        if (mode == abi::TEXTURE_ADDRESS_REPEAT) {
            const double f = static_cast<double>(x) -
                             std::floor(static_cast<double>(x));
            return static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
        }
        if (mode == abi::TEXTURE_ADDRESS_MIRROR) {
            const double f = static_cast<double>(x) -
                             std::floor(static_cast<double>(x));
            const uint32_t frac =
                static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
            const int64_t period = static_cast<int64_t>(
                std::floor(static_cast<double>(x)));
            return (period & 1) ? 65536u - frac : frac;
        }
        if (x <= 0.0f) return 0;
        if (x >= 1.0f) return 1u << 16;
        return static_cast<uint32_t>(
            std::floor(static_cast<double>(x) * 65536.0));
    };
    auto is_nan32 = [](uint32_t x) {
        return (x & 0x7f800000u) == 0x7f800000u &&
               (x & 0x007fffffu) != 0;
    };
    auto cmp_int = [](uint32_t op, uint64_t a, uint64_t b) {
        switch (op) {
            case 1: return a < b;
            case 2: return a == b;
            case 3: return a <= b;
            case 4: return a > b;
            case 5: return a != b;
            case 6: return a >= b;
            case 7: return true;
            default: return false;
        }
    };
    auto cmp_float = [&](uint32_t op, uint32_t a, uint32_t b) {
        const bool an = is_nan32(a), bn = is_nan32(b);
        const bool az = (a & 0x7fffffffu) == 0, bz = (b & 0x7fffffffu) == 0;
        const bool eq = (a == b) || (az && bz);
        const bool sa = (a >> 31) != 0, sb = (b >> 31) != 0;
        const bool lt =
            (sa != sb) ? (sa && !(az && bz))
                       : (sa ? (a & 0x7fffffffu) > (b & 0x7fffffffu)
                             : (a & 0x7fffffffu) < (b & 0x7fffffffu));
        const bool ordered = !an && !bn;
        switch (op) {
            case 1: return ordered && lt;
            case 2: return ordered && eq;
            case 3: return ordered && (lt || eq);
            case 4: return ordered && !lt && !eq;
            case 5: return !ordered || !eq;
            case 6: return ordered && !lt;
            case 7: return true;
            default: return false;
        }
    };
    const uint32_t cmp_max =
        format == abi::TEXTURE_FORMAT_R8_UNORM ? 255u : 65535u;
    auto cmp_bit = [&](uint32_t raw, uint32_t ref_bits) -> uint8_t {
        bool pass;
        if (format == abi::TEXTURE_FORMAT_D32_SFLOAT) {
            pass = cmp_float(cmp_op, ref_bits, raw);
        } else {
            const uint64_t q = q16_coord(bits_to_float(ref_bits),
                                         abi::TEXTURE_ADDRESS_CLAMP);
            const uint32_t refi =
                static_cast<uint32_t>((q * cmp_max + 32768) >> 16);
            pass = cmp_int(cmp_op, refi, raw);
        }
        return pass ? 255u : 0u;
    };
    // G6.6f implicit-LOD contract shared with the RTL TMU and the Python
    // emulator: mag(x) = floor(min(|x|,64)*65536), rho is the largest
    // axis-aligned derivative scaled to texels, and log2 is piecewise linear
    // with eight fractional bits.
    auto deriv_mag = [](uint32_t bits) -> uint32_t {
        const uint32_t exp = (bits >> 23) & 0xffu;
        const uint32_t frac = bits & 0x007fffffu;
        if (exp == 0xffu) return frac == 0 ? 0x400000u : 0u;
        uint64_t mant = exp == 0 ? frac : (frac | 0x00800000u);
        const int shift = exp == 0 ? -133 : static_cast<int>(exp) - 134;
        uint64_t val = shift >= 0 ? (mant << shift) : (mant >> -shift);
        return static_cast<uint32_t>(std::min<uint64_t>(val, 0x400000u));
    };
    auto scaled_deriv = [&](uint32_t bits, uint32_t dim) -> uint64_t {
        return std::min<uint64_t>(static_cast<uint64_t>(deriv_mag(bits)) * dim,
                                  0xffffffffull);
    };
    auto lod_from_rho = [](uint64_t rho) -> int64_t {
        if (rho < (1ull << 16)) return 0;
        int msb = 0;
        for (uint64_t t = rho; t > 1; t >>= 1) ++msb;
        const uint64_t idx = (rho >> (msb - 8)) & 0xffu;
        return (static_cast<int64_t>(msb - 16) << 16) |
               static_cast<int64_t>(idx << 8);
    };
    auto exact_level = [&](uint32_t level, uint32_t qu, uint32_t qv,
                           int32_t off_u, int32_t off_v, uint32_t lane,
                           uint32_t layer, uint32_t ref_bits,
                           uint32_t qw = 0, int32_t off_w = 0)
        -> std::array<uint8_t, 4> {
        const uint32_t lw = level_width(level);
        const uint32_t lh = level_height(level);
        auto clamp_index = [](int64_t i, uint32_t n) -> uint32_t {
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = n - 1;
            return static_cast<uint32_t>(i);
        };
        auto reduce_tap = [&](std::array<uint8_t, 4>& acc, bool& have,
                              const std::array<uint8_t, 4>& v) {
            if (!have) {
                acc = v;
                have = true;
                return;
            }
            for (int c = 0; c < 4; ++c) {
                if (reduction == abi::TEXTURE_REDUCTION_MIN)
                    acc[c] = std::min(acc[c], v[c]);
                else
                    acc[c] = std::max(acc[c], v[c]);
            }
        };
        if (volume) {
            const uint32_t ld = level_depth(level);
            auto tap_at = [&](uint32_t x, uint32_t y, uint32_t z) {
                if (compare) {
                    uint32_t raw = 0;
                    if (!load_raw(level, x, y, lane, 0, &raw, z))
                        return std::array<uint8_t, 4>{0, 0, 0, 0};
                    const uint8_t b = cmp_bit(raw, ref_bits);
                    return std::array<uint8_t, 4>{b, b, b, b};
                }
                uint8_t c[4] = {0, 0, 0, 0};
                if (!load_texel(level, x, y, lane, 0, c, z))
                    return std::array<uint8_t, 4>{0, 0, 0, 0};
                return std::array<uint8_t, 4>{c[0], c[1], c[2], c[3]};
            };
            const int64_t sx = static_cast<int64_t>(qu) * lw + off_u;
            const int64_t sy = static_cast<int64_t>(qv) * lh + off_v;
            const int64_t sz = static_cast<int64_t>(qw) * ld + off_w;
            if (filter == 0) {
                const uint32_t x = clamp_index(sx >> 16, lw);
                const uint32_t y = clamp_index(sy >> 16, lh);
                const uint32_t z = clamp_index(sz >> 16, ld);
                return tap_at(x, y, z);
            }
            const int64_t fxs = sx - 32768;
            const int64_t fys = sy - 32768;
            const int64_t fzs = sz - 32768;
            const int64_t x0 = fxs >> 16;
            const int64_t y0 = fys >> 16;
            const int64_t z0 = fzs >> 16;
            const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
            const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
            const uint32_t tz = static_cast<uint32_t>(fzs) & 0xffffu;
            const uint32_t ix0 = clamp_index(x0, lw),
                           ix1 = clamp_index(x0 + 1, lw);
            const uint32_t iy0 = clamp_index(y0, lh),
                           iy1 = clamp_index(y0 + 1, lh);
            const uint32_t iz0 = clamp_index(z0, ld),
                           iz1 = clamp_index(z0 + 1, ld);
            if (reduction != 0) {
                // Component-wise MIN/MAX over the 2x2x2 filter footprint,
                // excluding taps with a zero bilinear weight (fraction 0).
                std::array<uint8_t, 4> acc{};
                bool have = false;
                auto add = [&](uint32_t ix, uint32_t iy, uint32_t iz,
                               bool valid) {
                    if (!valid) return;
                    reduce_tap(acc, have, tap_at(ix, iy, iz));
                };
                add(ix0, iy0, iz0, true);
                add(ix1, iy0, iz0, tx != 0);
                add(ix0, iy1, iz0, ty != 0);
                add(ix1, iy1, iz0, tx != 0 && ty != 0);
                add(ix0, iy0, iz1, tz != 0);
                add(ix1, iy0, iz1, tz != 0 && tx != 0);
                add(ix0, iy1, iz1, tz != 0 && ty != 0);
                add(ix1, iy1, iz1, tz != 0 && tx != 0 && ty != 0);
                return acc;
            }
            const int64_t invx = 65536 - tx, invy = 65536 - ty;
            auto bilin = [&](uint32_t iz) {
                const auto c00 = tap_at(ix0, iy0, iz);
                const auto c10 = tap_at(ix1, iy0, iz);
                const auto c01 = tap_at(ix0, iy1, iz);
                const auto c11 = tap_at(ix1, iy1, iz);
                std::array<uint8_t, 4> out{};
                for (int c = 0; c < 4; ++c) {
                    const int64_t h0 = static_cast<int64_t>(c00[c]) * invx +
                                       static_cast<int64_t>(c10[c]) * tx;
                    const int64_t h1 = static_cast<int64_t>(c01[c]) * invx +
                                       static_cast<int64_t>(c11[c]) * tx;
                    const uint64_t v = static_cast<uint64_t>(h0) * invy +
                                       static_cast<uint64_t>(h1) * ty;
                    out[c] = static_cast<uint8_t>((v + (1ull << 31)) >> 32);
                }
                return out;
            };
            const auto b0 = bilin(iz0);
            const auto b1 = bilin(iz1);
            std::array<uint8_t, 4> out{};
            for (int c = 0; c < 4; ++c)
                out[c] = static_cast<uint8_t>(
                    (b0[c] * (65536 - tz) + b1[c] * tz + 32768) >> 16);
            return out;
        }
        const int64_t sx = static_cast<int64_t>(qu) * lw + off_u;
        const int64_t sy = static_cast<int64_t>(qv) * lh + off_v;
        // G6.6n seamless cube taps: only the face offset changes inside the
        // same cube base layer; non-cube descriptors keep their layer.
        const uint32_t cube_face = cube ? (layer % abi::TEXTURE_CUBE_FACES) : 0u;
        const uint32_t cube_layer = layer - cube_face;
        auto tap_addr = [&](int64_t tx, int64_t ty, uint32_t* ox,
                            uint32_t* oy, uint32_t* olayer) {
            if (cube) {
                const auto ct = abi::texture_cube_seamless_tap(
                    cube_face, tx, ty, lw);
                *ox = ct.x;
                *oy = ct.y;
                *olayer = cube_layer + ct.face;
            } else {
                *ox = clamp_index(tx, lw);
                *oy = clamp_index(ty, lh);
                *olayer = layer;
            }
        };
        if (filter == 0) {
            const int64_t raw_x = sx >> 16;
            const int64_t raw_y = sy >> 16;
            uint32_t x = 0, y = 0, tl = layer;
            if (cube && (off_u != 0 || off_v != 0)) {
                tap_addr(raw_x, raw_y, &x, &y, &tl);
            } else {
                x = clamp_index(raw_x, lw);
                y = clamp_index(raw_y, lh);
                tl = layer;
            }
            if (compare) {
                uint32_t raw = 0;
                if (!load_raw(level, x, y, lane, tl, &raw))
                    return {0, 0, 0, 0};
                const uint8_t b = cmp_bit(raw, ref_bits);
                return {b, b, b, b};
            }
            uint8_t c[4];
            if (!load_texel(level, x, y, lane, tl, c)) return {0, 0, 0, 0};
            return {c[0], c[1], c[2], c[3]};
        }
        const int64_t fxs = sx - 32768;
        const int64_t fys = sy - 32768;
        const int64_t x0 = fxs >> 16;
        const int64_t y0 = fys >> 16;
        const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
        const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
        auto tap = [&](int64_t qx, int64_t qy) {
            uint32_t x = 0, y = 0, tl = layer;
            tap_addr(qx, qy, &x, &y, &tl);
            if (compare) {
                uint32_t raw = 0;
                if (!load_raw(level, x, y, lane, tl, &raw)) return std::array<uint8_t, 4>{0,0,0,0};
                const uint8_t b = cmp_bit(raw, ref_bits);
                return std::array<uint8_t, 4>{b, b, b, b};
            }
            uint8_t c[4] = {0, 0, 0, 0};
            if (!load_texel(level, x, y, lane, tl, c)) return std::array<uint8_t, 4>{0,0,0,0};
            return std::array<uint8_t, 4>{c[0], c[1], c[2], c[3]};
        };
        const auto c00 = tap(x0, y0), c10 = tap(x0 + 1, y0);
        const auto c01 = tap(x0, y0 + 1), c11 = tap(x0 + 1, y0 + 1);
        if (reduction != 0) {
            // Component-wise MIN/MAX over the 2x2 footprint with non-zero
            // linear weights (x1/y1 taps drop out at exact texel edges).
            std::array<uint8_t, 4> acc = c00;
            auto add = [&](const std::array<uint8_t, 4>& v, bool valid) {
                if (!valid) return;
                for (int c = 0; c < 4; ++c) {
                    if (reduction == abi::TEXTURE_REDUCTION_MIN)
                        acc[c] = std::min(acc[c], v[c]);
                    else
                        acc[c] = std::max(acc[c], v[c]);
                }
            };
            add(c10, tx != 0);
            add(c01, ty != 0);
            add(c11, tx != 0 && ty != 0);
            return acc;
        }
        std::array<uint8_t, 4> out{};
        const int64_t invx = 65536 - tx, invy = 65536 - ty;
        for (int c = 0; c < 4; ++c) {
            const int64_t h0 = static_cast<int64_t>(c00[c]) * invx +
                               static_cast<int64_t>(c10[c]) * tx;
            const int64_t h1 = static_cast<int64_t>(c01[c]) * invx +
                               static_cast<int64_t>(c11[c]) * tx;
            const uint64_t v = static_cast<uint64_t>(h0) * invy +
                               static_cast<uint64_t>(h1) * ty;
            out[c] = static_cast<uint8_t>((v + (1ull << 31)) >> 32);
        }
        return out;
    };
    // Bounded rotated elliptical anisotropy contract shared with the RTL,
    // emulator and TMU bench: derivative covariance/eigenvector rotation,
    // minor-axis implicit LOD and 1/2/4/8 taps capped by the descriptor
    // maximum (texture_aniso_ellipse in backend.hpp).
    auto exact_aniso = [&](uint32_t level, uint32_t qu, uint32_t qv,
                           uint32_t lane, uint32_t layer, bool ellipse,
                           int32_t cos_q16, int32_t sin_q16, uint32_t uv_taps,
                           uint32_t w_taps, uint32_t ref_bits,
                           uint32_t qw = 0) -> std::array<uint8_t, 4> {
        uint32_t sum[4] = {0, 0, 0, 0};
        const uint32_t subsamples = uv_taps * w_taps;
        std::array<uint8_t, 4> mm{};
        bool have_mm = false;
        for (uint32_t sw = 0; sw < w_taps; ++sw) {
            const int32_t off_w = w_taps > 1
                                      ? abi::texture_aniso_ellipse_offset(
                                            w_taps, sw)
                                      : 0;
            for (uint32_t s = 0; s < uv_taps; ++s) {
                int32_t off_u = 0, off_v = 0;
                if (ellipse) {
                    const int32_t off =
                        abi::texture_aniso_ellipse_offset(uv_taps, s);
                    abi::texture_aniso_rotate(cos_q16, sin_q16, off, &off_u,
                                              &off_v);
                } else {
                    off_u = abi::texture_aniso_fixed_offset(uv_taps, s);
                }
                const auto c = exact_level(level, qu, qv, off_u, off_v, lane,
                                           layer, ref_bits, qw, off_w);
                if (reduction != 0) {
                    if (!have_mm) {
                        mm = c;
                        have_mm = true;
                    } else {
                        for (int ch = 0; ch < 4; ++ch) {
                            if (reduction == abi::TEXTURE_REDUCTION_MIN)
                                mm[ch] = std::min(mm[ch], c[ch]);
                            else
                                mm[ch] = std::max(mm[ch], c[ch]);
                        }
                    }
                    continue;
                }
                for (int ch = 0; ch < 4; ++ch) sum[ch] += c[ch];
            }
        }
        if (reduction != 0) return mm;
        std::array<uint8_t, 4> out{};
        for (int ch = 0; ch < 4; ++ch)
            out[ch] = static_cast<uint8_t>(
                (sum[ch] + subsamples / 2) / subsamples);
        return out;
    };
    auto wrap_byte = [&](float encoded) -> uint8_t {
        if (!(encoded > 0.0f)) return 0;
        if (encoded > 255.0f) return 255;
        return static_cast<uint8_t>(std::lround(encoded));
    };
    // Filtered 8-bit colour at one mip level; sRGB decode is applied to this
    // result (the same bounded contract as the RTL/emulator: filtering happens
    // in encoded space).
    auto filtered8 = [&](uint32_t level, float u, float v, uint32_t lane,
                         uint32_t layer, uint8_t* out) {
        const uint32_t lw = level_width(level);
        const uint32_t lh = level_height(level);
        auto clamp_index = [](float f, uint32_t n) -> uint32_t {
            int64_t i = static_cast<int64_t>(std::floor(f));
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = n - 1;
            return static_cast<uint32_t>(i);
        };
        if (filter == 0) {
            const uint32_t x = clamp_index(u * static_cast<float>(lw), lw);
            const uint32_t y = clamp_index(v * static_cast<float>(lh), lh);
            return load_texel(level, x, y, lane, layer, out);
        }
        const float fx = u * static_cast<float>(lw) - 0.5f;
        const float fy = v * static_cast<float>(lh) - 0.5f;
        const float x0f = std::floor(fx);
        const float y0f = std::floor(fy);
        const float tx = fx - x0f;
        const float ty = fy - y0f;
        uint8_t c00[4], c10[4], c01[4], c11[4];
        if (!load_texel(level, clamp_index(x0f, lw), clamp_index(y0f, lh),
                        lane, layer, c00) ||
            !load_texel(level, clamp_index(x0f + 1.0f, lw),
                        clamp_index(y0f, lh), lane, layer, c10) ||
            !load_texel(level, clamp_index(x0f, lw),
                        clamp_index(y0f + 1.0f, lh), lane, layer, c01) ||
            !load_texel(level, clamp_index(x0f + 1.0f, lw),
                        clamp_index(y0f + 1.0f, lh), lane, layer, c11))
            return false;
        for (int c = 0; c < 4; ++c) {
            const float top = static_cast<float>(c00[c]) *
                                  (1.0f - tx) + static_cast<float>(c10[c]) * tx;
            const float bot = static_cast<float>(c01[c]) *
                                  (1.0f - tx) + static_cast<float>(c11[c]) * tx;
            out[c] = wrap_byte(top * (1.0f - ty) + bot * ty);
        }
        return true;
    };
    auto encode = [&](uint8_t c) -> uint32_t {
        if (integer_fmt) {
            if (format == abi::TEXTURE_FORMAT_RGBA8_SINT)
                return static_cast<uint32_t>(static_cast<int32_t>(
                    static_cast<int8_t>(c)));
            return c;
        }
        return srgb ? as_bits(tex::srgb8_to_linear(c))
                    : as_bits(static_cast<float>(c) / 255.0f);
    };
    auto border_word = [&](int channel) -> uint32_t {
        if (integer_fmt) {
            if (border_mode == 2) return 1;
            return channel == 3 && border_mode == 1 ? 1u : 0u;
        }
        if (border_mode == 2) return as_bits(1.0f);
        if (channel == 3) return border_mode == 0 ? as_bits(0.0f)
                                                  : as_bits(1.0f);
        return as_bits(0.0f);
    };

    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(mask & (1ull << lane))) continue;
        uint32_t r[4] = {0, 0, 0, 0};
        uint32_t layer = 0;
        if (op == aisa::tex::TLD) {
            const int32_t x = static_cast<int32_t>(w.r[i.ra][lane]);
            const int32_t y = static_cast<int32_t>(w.r[(i.ra + 1) & 31][lane]);
            uint32_t z = 0;
            if (volume) {
                const int32_t zz = static_cast<int32_t>(
                    w.r[(i.ra + 7) & 31][lane]);
                if (zz < 0 || static_cast<uint32_t>(zz) >= depth) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TLD z " + std::to_string(zz) +
                                     " outside 0.." +
                                     std::to_string(depth - 1));
                }
                z = static_cast<uint32_t>(zz);
            } else if (arrayed) {
                const int32_t l = static_cast<int32_t>(
                    w.r[(i.ra + 7) & 31][lane]);
                if (l < 0 || static_cast<uint32_t>(l) >= layer_count) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TLD layer " + std::to_string(l) +
                                     " outside 0.." +
                                     std::to_string(layer_count - 1));
                }
                layer = static_cast<uint32_t>(l);
            }
            if (x < 0 || y < 0 || static_cast<uint32_t>(x) >= width ||
                static_cast<uint32_t>(y) >= height) {
                return fault(ctx, w, pc, FaultCode::PageFault, lane,
                             "TLD texel (" + std::to_string(x) + "," +
                                 std::to_string(y) + ") outside " +
                                 std::to_string(width) + "x" +
                                 std::to_string(height));
            }
            if (astc_hdr_f16) {
                uint32_t f[4] = {0, 0, 0, 0};
                if (!load_texel_f32(0, static_cast<uint32_t>(x),
                                    static_cast<uint32_t>(y), lane, layer, f,
                                    z))
                    return false;
                for (int n = 0; n < 4; ++n) r[n] = f[n];
            } else {
                uint8_t c[4] = {0, 0, 0, 0};
                if (!load_texel(0, static_cast<uint32_t>(x),
                                static_cast<uint32_t>(y), lane, layer, c, z))
                    return false;
                for (int n = 0; n < 4; ++n) r[n] = encode(c[n]);
            }
        } else {
            const uint32_t raw_u_bits = w.r[i.ra][lane];
            const uint32_t raw_v_bits = w.r[(i.ra + 1) & 31][lane];
            const uint32_t raw_z_bits = w.r[(i.ra + 6) & 31][lane];
            const uint32_t raw_w_bits =
                volume ? w.r[(i.ra + 7) & 31][lane] : 0u;
            abi::TextureCubeCoord cube_coord{};
            bool cube_valid = true;
            if (cube) {
                cube_valid = abi::texture_cube_map(raw_u_bits, raw_v_bits,
                                                   raw_z_bits, &cube_coord);
                if (!cube_valid) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "cube direction is zero/NaN");
                }
                if (arrayed) {
                    uint32_t cube_index = 0;
                    const uint32_t bits = w.r[(i.ra + 7) & 31][lane];
                    const uint32_t cube_count =
                        layer_count / abi::TEXTURE_CUBE_FACES;
                    if (!abi::texture_layer_from_f32(bits, cube_count,
                                                     &cube_index)) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "cube array index 0x" +
                                         std::to_string(bits) +
                                         " is outside 0.." +
                                         std::to_string(cube_count - 1));
                    }
                    layer = cube_coord.face +
                            cube_index * abi::TEXTURE_CUBE_FACES;
                } else {
                    layer = cube_coord.face;
                }
            } else if (arrayed) {
                const uint32_t bits = w.r[(i.ra + 7) & 31][lane];
                if (!abi::texture_layer_from_f32(bits, layer_count, &layer)) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TEX array layer coordinate 0x" +
                                     std::to_string(bits) +
                                     " is outside 0.." +
                                     std::to_string(layer_count - 1));
                }
            }
            const float raw_u = as_float(raw_u_bits);
            const float raw_v = as_float(raw_v_bits);
            const float raw_w = as_float(raw_w_bits);
            const uint32_t ref_reg =
                cube_grad_op           ? static_cast<uint32_t>(i.rc & 31)
                : op == aisa::tex::TEX_GRAD ? (i.ra + 6) & 31
                : op == aisa::tex::TXL    ? (i.ra + 3) & 31
                                          : (i.ra + 2) & 31;
            const uint32_t ref_bits = compare ? w.r[ref_reg][lane] : 0u;
            if (!cube &&
                ((wrap_u == abi::TEXTURE_ADDRESS_BORDER && outside01(raw_u)) ||
                 (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                  outside01(raw_v)) ||
                 (volume && wrap_w == abi::TEXTURE_ADDRESS_BORDER &&
                  outside01(raw_w)))) {
                if (compare) {
                    const uint32_t white = border_mode == 2 ? 1u : 0u;
                    uint32_t raw;
                    if (format == abi::TEXTURE_FORMAT_D32_SFLOAT)
                        raw = white ? as_bits(1.0f) : 0u;
                    else
                        raw = white ? cmp_max : 0u;
                    const uint8_t b = cmp_bit(raw, ref_bits);
                    const uint32_t e = as_bits(static_cast<float>(b) / 255.0f);
                    for (int n = 0; n < 4; ++n) r[n] = e;
                } else {
                    for (int n = 0; n < 4; ++n) r[n] = border_word(n);
                }
                for (int n = 0; n < 4; ++n) w.r[(i.rd + n) & 31][lane] = r[n];
                continue;
            }
            if (astc_hdr_f16) {
                const uint32_t qx = q16_coord(raw_u, wrap_u);
                const uint32_t qy = q16_coord(raw_v, wrap_v);
                const uint32_t qz =
                    volume ? q16_coord(raw_w, wrap_w) : 0u;
                auto clamp_idx = [](uint64_t v, uint32_t n) -> uint32_t {
                    const uint32_t i = static_cast<uint32_t>(v);
                    return i >= n ? n - 1u : i;
                };
                const uint32_t xh = clamp_idx(
                    (static_cast<uint64_t>(qx) * width) >> 16, width);
                const uint32_t yh = clamp_idx(
                    (static_cast<uint64_t>(qy) * height) >> 16, height);
                const uint32_t zh = volume
                    ? clamp_idx((static_cast<uint64_t>(qz) * depth) >> 16,
                                depth)
                    : 0u;
                uint32_t f[4] = {0, 0, 0, 0};
                if (!load_texel_f32(0, xh, yh, lane, layer, f, zh))
                    return false;
                for (int n = 0; n < 4; ++n)
                    w.r[(i.rd + n) & 31][lane] = f[n];
                continue;
            }
            const float u = wrap_coord(raw_u, wrap_u);
            const float v = wrap_coord(raw_v, wrap_v);
            const bool exact = compare || aniso > 1 || arrayed || cube ||
                               volume || grad_op || integer_fmt ||
                               reduction != 0 ||
                               wrap_u ==
                                   abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE ||
                               wrap_v ==
                                   abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE ||
                               wrap_w ==
                                   abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE;
            const uint32_t qu = cube ? cube_coord.s_q16
                                     : q16_coord(raw_u, wrap_u);
            const uint32_t qv = cube ? cube_coord.t_q16
                                     : q16_coord(raw_v, wrap_v);
            const uint32_t qw = volume ? q16_coord(raw_w, wrap_w) : 0u;
            (void)cube_valid;
            int64_t lq = 0;
            uint32_t eff_uv_taps = aniso;
            uint32_t eff_w_taps = 1;
            bool ellipse = false;
            int32_t ecos = 65536, esin = 0;
            if (grad_op) {
                if (aniso <= 1) {
                    const uint64_t da =
                        scaled_deriv(w.r[(i.ra + 2) & 31][lane], width);
                    const uint64_t db =
                        scaled_deriv(w.r[(i.ra + 3) & 31][lane], height);
                    const uint64_t dc =
                        scaled_deriv(w.r[(i.ra + 4) & 31][lane], width);
                    const uint64_t dd =
                        scaled_deriv(w.r[(i.ra + 5) & 31][lane], height);
                    const uint64_t rho =
                        std::max(std::max(da, db), std::max(dc, dd));
                    lq = lod_from_rho(rho);
                    eff_uv_taps = 1;
                    eff_w_taps = 1;
                } else {
                    const int32_t da = abi::texture_scaled_deriv_signed(
                        w.r[(i.ra + 2) & 31][lane], width);
                    const int32_t db = abi::texture_scaled_deriv_signed(
                        w.r[(i.ra + 3) & 31][lane], height);
                    const int32_t dc = abi::texture_scaled_deriv_signed(
                        w.r[(i.ra + 4) & 31][lane], width);
                    const int32_t dd = abi::texture_scaled_deriv_signed(
                        w.r[(i.ra + 5) & 31][lane], height);
                    if (volume) {
                        const int32_t de = abi::texture_scaled_deriv_signed(
                            w.r[i.rc & 31][lane], depth);
                        const int32_t df = abi::texture_scaled_deriv_signed(
                            w.r[(i.rc + 1) & 31][lane], depth);
                        const auto vol = abi::texture_aniso_volume(
                            da, db, dc, dd, de, df, aniso,
                            abi::texture_aniso_budget(filter == 1 ? 1u : 0u));
                        lq = lod_from_rho(vol.minor_len_q16);
                        eff_uv_taps = vol.uv_taps;
                        eff_w_taps = vol.w_taps;
                        ellipse = true;
                        ecos = vol.cos_q16;
                        esin = vol.sin_q16;
                    } else {
                        const auto ep = abi::texture_aniso_ellipse(
                            da, db, dc, dd, aniso);
                        lq = lod_from_rho(ep.minor_len_q16);
                        eff_uv_taps = ep.taps;
                        eff_w_taps = 1;
                        ellipse = true;
                        ecos = ep.cos_q16;
                        esin = ep.sin_q16;
                    }
                }
            } else if (op == aisa::tex::TXL) {
                float lodf = as_float(w.r[(i.ra + 2) & 31][lane]);
                if (!std::isfinite(lodf)) lodf = 0.0f;
                lodf = std::min(std::max(lodf, 0.0f), 32.0f);
                lq = static_cast<int64_t>(std::floor(lodf * 65536.0f));
            }
            if (volume && !grad_op && aniso > 1) {
                // G6.6p fixed-axis volume anisotropy: no W derivative, so
                // the bounded contract caps UV taps by the raw-tap budget.
                const auto vol = abi::texture_aniso_volume_fixed(
                    aniso, abi::texture_aniso_budget(filter == 1 ? 1u : 0u));
                eff_uv_taps = vol.uv_taps;
                eff_w_taps = vol.w_taps;
                ellipse = false;
                ecos = 65536;
                esin = 0;
            }
            lq += static_cast<int64_t>(bias_q44) * 4096;
            if (grad_op) {
                const int64_t lo =
                    static_cast<int64_t>(std::min(min_lod, mips - 1)) << 16;
                const int64_t hi =
                    static_cast<int64_t>(std::min(max_lod, mips - 1)) << 16;
                lq = std::min(std::max(lq, std::min(lo, hi)), hi);
            } else {
                lq = std::min<int64_t>(
                    std::max<int64_t>(lq, 0), (mips - 1) << 16);
            }
            uint8_t c[4] = {0, 0, 0, 0};
            if (trilinear) {
                const uint32_t a = static_cast<uint32_t>(lq >> 16);
                uint32_t wgt = static_cast<uint32_t>(lq & 0xffff);
                const uint32_t b = std::min(a + 1, mips - 1);
                if (a == b) wgt = 0;
                if (exact) {
                    const auto ca = exact_aniso(a, qu, qv, lane, layer,
                                                ellipse, ecos, esin,
                                                eff_uv_taps, eff_w_taps,
                                                ref_bits, qw);
                    const auto cb = exact_aniso(b, qu, qv, lane, layer,
                                                ellipse, ecos, esin,
                                                eff_uv_taps, eff_w_taps,
                                                ref_bits, qw);
                    if (reduction != 0) {
                        for (int n = 0; n < 4; ++n) {
                            if (wgt == 0) {
                                c[n] = ca[n];
                            } else if (reduction ==
                                       abi::TEXTURE_REDUCTION_MIN) {
                                c[n] = std::min(ca[n], cb[n]);
                            } else {
                                c[n] = std::max(ca[n], cb[n]);
                            }
                        }
                    } else {
                        for (int n = 0; n < 4; ++n)
                            c[n] = static_cast<uint8_t>(
                                (ca[n] * (65536 - wgt) + cb[n] * wgt +
                                 32768) >>
                                16);
                    }
                } else {
                    uint8_t ca[4], cb[4];
                    if (!filtered8(a, u, v, lane, layer, ca) ||
                        !filtered8(b, u, v, lane, layer, cb))
                        return false;
                    for (int n = 0; n < 4; ++n)
                        c[n] = static_cast<uint8_t>(
                            (ca[n] * (65536 - wgt) + cb[n] * wgt + 32768) >>
                            16);
                }
            } else {
                const uint32_t mip = std::min<uint32_t>(
                    static_cast<uint32_t>((lq + 0x8000) >> 16), mips - 1);
                if (exact) {
                    const auto e = exact_aniso(mip, qu, qv, lane, layer,
                                               ellipse, ecos, esin,
                                               eff_uv_taps, eff_w_taps,
                                               ref_bits, qw);
                    for (int n = 0; n < 4; ++n) c[n] = e[n];
                } else if (!filtered8(mip, u, v, lane, layer, c)) {
                    return false;
                }
            }
            for (int n = 0; n < 4; ++n) r[n] = encode(c[n]);
        }
        for (int n = 0; n < 4; ++n) w.r[(i.rd + n) & 31][lane] = r[n];
    }
    return true;
}

// ---------------------------------------------------------------------------
// CTRL
// ---------------------------------------------------------------------------

bool RefBackendImpl::add_waiters(Ctx& ctx, Warp& w, uint64_t lanes,
                                 uint32_t pc) {
    if (w.mask_stack.empty())
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "region boundary without an open mask-stack entry");
    MaskEntry& entry = w.mask_stack.back();
    if (entry.wait & lanes)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "a lane reached the region boundary more than once");
    entry.wait |= lanes;
    return true;
}

bool RefBackendImpl::path_done(Ctx& ctx, Warp& w) {
    while (true) {
        if (w.mask_stack.empty()) {
            w.active = 0;
            return true;
        }
        MaskEntry& entry = w.mask_stack.back();
        while (!entry.pending.empty()) {
            auto cont = entry.pending.back();
            entry.pending.pop_back();
            const uint32_t m = cont.first & ~w.exited;
            if (m) {
                w.active = m;
                w.pc = cont.second;
                return true;
            }
        }
        const uint64_t reconv = entry.saved & ~w.exited;
        if (reconv & ~entry.wait)
            return fault(ctx, w, static_cast<uint32_t>(entry.reconv * 8),
                         FaultCode::IllegalInstruction, 0,
                         "unbalanced mask stack: lanes of the region never "
                         "reached its BSYNC");
        const int target = entry.reconv + 1;
        w.mask_stack.pop_back();
        w.active = reconv;
        if (!reconv) continue;
        if (target < 0 ||
            static_cast<size_t>(target) >= ctx.kernel->code.size())
            return fault(ctx, w, static_cast<uint32_t>(target * 8),
                         FaultCode::IllegalInstruction, 0,
                         "reconvergence target out of range");
        w.pc = target;
        return true;
    }
}

bool RefBackendImpl::step_ctrl(Ctx& ctx, Warp& w, const aisa::Instr& i,
                               uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    switch (op) {
        case aisa::ctrl::BRA:
        case aisa::ctrl::BRA_P: {
            // Honour PE: a BRA.P word with PE=0 (legacy/raw encoding) is an
            // unconditional branch, matching the reference emulator.  Builder-
            // emitted BRA.P always sets PE=1; ignore PI in the PE=0 case.
            const uint64_t take =
                (op == aisa::ctrl::BRA || !i.pe)
                    ? (mask & w.active)
                    : ((w.p[i.pred] ^ (i.pi ? (w.lanes >= 64 ? ~0ull : 0xFFFFFFFFull) : 0ull)) & w.active);
            if (take == w.active) {
                const int32_t target = w.pc + i.simm18();
                if (target < 0 ||
                    static_cast<size_t>(target) >= ctx.kernel->code.size())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "branch target out of range");
                w.pc = target;
                return true;
            }
            if (take == 0) return true;  // fall through
            if (w.mask_stack.empty())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "divergent branch without an enclosing "
                             "BSSY/BSYNC region");
            MaskEntry& entry = w.mask_stack.back();
            entry.pending.push_back({w.active & ~take, w.pc});
            w.active = take;
            const int32_t target = w.pc + i.simm18();
            if (target < 0 ||
                static_cast<size_t>(target) >= ctx.kernel->code.size())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "branch target out of range");
            w.pc = target;
            return true;
        }
        case aisa::ctrl::EXIT:
        case aisa::ctrl::KILL: {
            if (op == aisa::ctrl::EXIT) {
                for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                    if (!(mask & (1ull << lane))) continue;
                    const uint32_t code = i.rd ? w.r[i.rd][lane] : 0;
                    if (w.exit_code == 0) w.exit_code = code;
                }
            }
            w.exited |= mask;
            w.active &= ~mask;
            if (w.active == 0) return path_done(ctx, w);
            return true;
        }
        case aisa::ctrl::BSSY: {
            if (i.pe)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSSY must be executed by the whole warp");
            if (w.mask_stack.size() >= kMaxMaskStackDepth)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "mask-stack overflow: depth 8 exceeded at BSSY");
            const int target = w.pc + i.simm18();
            if (target < 0 ||
                static_cast<size_t>(target) >= ctx.kernel->code.size())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSSY target out of range");
            const aisa::Instr t = aisa::Instr::decode(
                ctx.kernel->code[static_cast<size_t>(target)]);
            if (t.cls != aisa::CLS_CTRL || t.op_base() != aisa::ctrl::BSYNC)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSSY target is not a BSYNC instruction");
            MaskEntry entry;
            entry.reconv = target;
            entry.saved = w.active;
            w.mask_stack.push_back(entry);
            return true;
        }
        case aisa::ctrl::BSYNC: {
            if (i.pe)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSYNC must be executed by the whole warp");
            if (w.mask_stack.empty())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "mask-stack underflow: BSYNC without a BSSY");
            if (w.mask_stack.back().reconv != w.pc - 1)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSYNC does not match the innermost region's "
                             "reconvergence target");
            if (!add_waiters(ctx, w, w.active, pc)) return false;
            w.active = 0;
            return path_done(ctx, w);
        }
        case aisa::ctrl::PBREAK: {
            if (w.mask_stack.empty())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "PBREAK outside a BSSY/BSYNC region");
            if (mask == 0) return true;
            if (!add_waiters(ctx, w, mask, pc)) return false;
            w.active &= ~mask;
            if (w.active == 0) return path_done(ctx, w);
            return true;
        }
        case aisa::ctrl::BAR_SYNC:
            for (const MaskEntry& entry : w.mask_stack)
                if (entry.wait || !entry.pending.empty())
                    return fault(ctx, w, pc, FaultCode::BarrierDeadlock, 0,
                                 "BAR.SYNC reached by a divergent warp; "
                                 "reconverge at BSYNC first");
            w.at_barrier = true;
            return true;
        case aisa::ctrl::BAR_ARRIVE:
            return true;
        case aisa::ctrl::MEMBAR:
            return true;  // single-threaded interpreter: always consistent
        case aisa::ctrl::NOP:
        case aisa::ctrl::YIELD:
            return true;
        case aisa::ctrl::TRAP:
            return fault(ctx, w, pc, FaultCode::Trap, 0, "TRAP instruction");
        default:
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "unsupported CTRL opcode " + std::to_string(op) +
                             ": " + i.disasm(pc));
    }
}

// ---------------------------------------------------------------------------
// MISC
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_misc(Ctx& ctx, Warp& w, const aisa::Instr& i,
                               uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    switch (op) {
        case aisa::misc::MOV: {
            if (i.imm_form()) {
                for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                    if (!(mask & (1ull << lane))) continue;
                    w.r[i.rd][lane] = static_cast<uint32_t>(i.simm18());
                }
            } else {
                for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                    if (!(mask & (1ull << lane))) continue;
                    w.r[i.rd][lane] =
                        i.ra_uni ? w.ur[i.ra] : w.r[i.ra][lane];
                }
            }
            return true;
        }
        case aisa::misc::MOV_U:
            w.ur[i.rd] = i.imm_form() ? static_cast<uint32_t>(i.simm18())
                                      : w.ur[i.ra];
            return true;
        case aisa::misc::R2P: {
            const uint64_t keep = ~mask;
            uint64_t bits = w.p[i.rd] & keep;
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                if (w.r[i.ra][lane] & 1u) bits |= (1ull << lane);
            }
            w.p[i.rd] = bits;
            return true;
        }
        case aisa::misc::P2R:
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                w.r[i.rd][lane] =
                    (w.p[i.pred] >> lane) & 1u;
            }
            return true;
        case aisa::misc::S2UR:
            w.ur[i.rd] = special_reg(ctx, w, i.imm18, 0);
            return true;
        case aisa::misc::S2R:
        case aisa::misc::S2R64: {
            const uint32_t sr = i.imm18;
            if (op == aisa::misc::S2R64) {
                if ((i.rd & 1) != 0)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "S2R.64 destination must be an even pair");
                for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                    if (!(mask & (1ull << lane))) continue;
                    const uint64_t v = sr == aisa::SR_CLOCK_LO
                                           ? ctx.instructions
                                           : special_reg(ctx, w, sr, lane);
                    w.r[i.rd][lane] = static_cast<uint32_t>(v);
                    w.r[i.rd + 1][lane] = static_cast<uint32_t>(v >> 32);
                }
                return true;
            }
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                w.r[i.rd][lane] = special_reg(ctx, w, sr, lane);
            }
            return true;
        }
        case aisa::misc::VOTE_ALL:
        case aisa::misc::VOTE_ANY:
        case aisa::misc::VOTE_BALLOT: {
            // Warp-wide votes operate on the current active/path mask.  VOTE
            // writes predicate/register results for active lanes and leaves
            // inactive lanes untouched (matching the reference emulator).
            uint64_t ballot = 0;
            bool all_true = true, any_true = false;
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(w.active & (1ull << lane))) continue;
                const bool bit = ((w.p[i.pred] >> lane) & 1u) != 0;
                if (bit) {
                    ballot |= (1ull << lane);
                    any_true = true;
                } else {
                    all_true = false;
                }
            }
            if (op == aisa::misc::VOTE_BALLOT) {
                if (i.rd != 0) {
                    for (uint32_t lane = 0; lane < w.lanes; ++lane)
                        if (w.active & (1ull << lane))
                            w.r[i.rd][lane] = ballot;
                }
            } else {
                const bool res = op == aisa::misc::VOTE_ALL ? all_true
                                                            : any_true;
                const uint64_t keep = w.p[i.rd] & ~w.active;
                w.p[i.rd] = keep | (res ? w.active : 0ull);
            }
            return true;
        }
        case aisa::misc::SHFL_IDX:
        case aisa::misc::SHFL_UP:
        case aisa::misc::SHFL_DOWN:
        case aisa::misc::SHFL_XOR: {
            if (i.ra_uni && i.ra > 15)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "SHFL uniform register out of range");
            if (!i.imm_form() && i.rb_uni && i.rb > 15)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "SHFL uniform register out of range");
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                const uint32_t own = i.ra_uni ? w.ur[i.ra]
                                              : w.r[i.ra][lane];
                const uint32_t amount =
                    (i.imm_form()
                         ? static_cast<uint32_t>(i.simm18())
                         : (i.rb_uni ? w.ur[i.rb] : w.r[i.rb][lane])) &
                    (w.lanes - 1u);
                int src = static_cast<int>(lane);
                if (op == aisa::misc::SHFL_IDX)
                    src = static_cast<int>(amount);
                else if (op == aisa::misc::SHFL_UP)
                    src = static_cast<int>(lane) - static_cast<int>(amount);
                else if (op == aisa::misc::SHFL_DOWN)
                    src = static_cast<int>(lane) + static_cast<int>(amount);
                else
                    src = static_cast<int>(lane ^ amount);
                uint32_t value = own;
                if (src >= 0 && src < static_cast<int>(w.lanes) &&
                    (w.active & (1ull << static_cast<uint32_t>(src)))) {
                    value = i.ra_uni ? w.ur[i.ra]
                                     : w.r[i.ra][static_cast<uint32_t>(src)];
                }
                if (i.rd != 0) w.r[i.rd][lane] = value;
            }
            return true;
        }
        case aisa::misc::BALLOT_SYNC: {
            if (i.imm_form() || i.pe || i.sat || i.typ || i.abs_a ||
                i.neg_a || i.abs_b || i.neg_b || i.rd_uni || i.imm18)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BALLOT.SYNC reserved field or operand is "
                             "non-zero");
            for (const MaskEntry& e : w.mask_stack)
                if (!e.pending.empty() || e.wait != 0)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "BALLOT.SYNC requires convergent execution; "
                                 "the warp is diverged (reconverge at BSYNC "
                                 "first)");
            uint64_t ballot = 0;
            for (uint32_t lane = 0; lane < w.lanes; ++lane)
                if ((w.active & (1ull << lane)) &&
                    ((w.p[i.pred] >> lane) & 1u))
                    ballot |= (1ull << lane);
            if (i.rd != 0)
                for (uint32_t lane = 0; lane < w.lanes; ++lane)
                    if (w.active & (1ull << lane))
                        w.r[i.rd][lane] = ballot;
            return true;
        }
        case aisa::misc::MATCH_ANY: {
            if (i.imm_form() || i.pe || i.sat || i.typ || i.abs_a ||
                i.neg_a || i.abs_b || i.neg_b || i.rd_uni || i.imm18 ||
                (i.ra_uni && i.ra > 15))
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "MATCH.ANY reserved field or operand is "
                             "non-zero");
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(w.active & (1ull << lane))) continue;
                const uint32_t mine = i.ra_uni ? w.ur[i.ra]
                                               : w.r[i.ra][lane];
                uint64_t group = 0;
                for (uint32_t other = 0; other < w.lanes; ++other) {
                    if (!(w.active & (1ull << other))) continue;
                    const uint32_t theirs = i.ra_uni
                                                ? w.ur[i.ra]
                                                : w.r[i.ra][other];
                    if (theirs == mine) group |= (1ull << other);
                }
                if (i.rd != 0) w.r[i.rd][lane] = group;
            }
            return true;
        }
        case aisa::misc::REDUX: {
            if (i.imm_form() || i.pe || i.sat || i.typ || i.abs_a ||
                i.neg_a || i.abs_b || i.neg_b || !i.rd_uni || i.rd > 15 ||
                (i.imm18 >> 3) != 0 || (i.imm18 & 7u) > 5 ||
                (i.ra_uni && i.ra > 15))
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "REDUX reserved field or selector is invalid");
            const uint8_t sel = static_cast<uint8_t>(i.imm18 & 7u);
            std::vector<uint32_t> values;
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(w.active & (1ull << lane))) continue;
                values.push_back(i.ra_uni ? w.ur[i.ra] : w.r[i.ra][lane]);
            }
            uint32_t result = 0;
            if (!values.empty()) {
                if (sel == aisa::redux::ADD) {
                    for (uint32_t v : values) result += v;
                } else if (sel == aisa::redux::MIN) {
                    int32_t best = static_cast<int32_t>(values[0]);
                    for (uint32_t v : values)
                        best = std::min(best, static_cast<int32_t>(v));
                    result = static_cast<uint32_t>(best);
                } else if (sel == aisa::redux::MAX) {
                    int32_t best = static_cast<int32_t>(values[0]);
                    for (uint32_t v : values)
                        best = std::max(best, static_cast<int32_t>(v));
                    result = static_cast<uint32_t>(best);
                } else if (sel == aisa::redux::AND) {
                    result = ~0u;
                    for (uint32_t v : values) result &= v;
                } else if (sel == aisa::redux::OR) {
                    result = 0;
                    for (uint32_t v : values) result |= v;
                } else {
                    result = 0;
                    for (uint32_t v : values) result ^= v;
                }
            }
            if (i.rd != 0) w.ur[i.rd] = result;
            return true;
        }
        default:
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "unsupported MISC opcode " + std::to_string(op) +
                             ": " + i.disasm(pc));
    }
}

// ---------------------------------------------------------------------------
// Class-7 (SYS) AISA v2-C 64-bit integer ALU slice (docs/16 §9.9)
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_sys(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    auto illegal = [&](const char* what) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0, what);
    };
    auto read_reg = [&](uint32_t lane, int idx, bool uni) -> uint32_t {
        if (uni) return (idx >= 0 && idx < aisa::NUM_UNIFORM_REGS)
                            ? w.ur[idx]
                            : 0u;
        if (idx < 0 || idx >= static_cast<int>(w.gprs)) return 0u;
        return idx == 0 ? 0u : w.r[idx][lane];
    };
    auto write_reg = [&](uint32_t lane, int idx, bool uni, uint32_t v) {
        if (uni) {
            if (idx > 0 && idx < aisa::NUM_UNIFORM_REGS) w.ur[idx] = v;
            return;
        }
        if (idx > 0 && idx < static_cast<int>(w.gprs)) w.r[idx][lane] = v;
    };
    auto read_pair = [&](uint32_t lane, int idx, bool uni) -> uint64_t {
        const uint32_t lo = read_reg(lane, idx, uni);
        const uint32_t hi = read_reg(lane, idx + 1, uni);
        return (static_cast<uint64_t>(hi) << 32) | lo;
    };
    auto write_pair = [&](uint32_t lane, int idx, uint64_t v) {
        write_reg(lane, idx, false, static_cast<uint32_t>(v));
        write_reg(lane, idx + 1, false, static_cast<uint32_t>(v >> 32));
    };
    auto pair_ok = [&](int idx, bool uni) {
        if ((idx & 1) != 0) return false;
        if (uni) return idx <= 14;
        return idx <= 30;
    };
    auto scalar_ok = [&](int idx, bool uni) { return !uni || idx <= 15; };

    auto divrem64 = [](uint64_t a, uint64_t b, bool is_signed,
                       uint64_t* q, uint64_t* r) {
        if (!is_signed) {
            if (b == 0) {
                *q = ~uint64_t{0};
                *r = a;
            } else {
                *q = a / b;
                *r = a % b;
            }
            return;
        }
        const int64_t sa = static_cast<int64_t>(a);
        const int64_t sb = static_cast<int64_t>(b);
        constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
        if (sb == 0) {
            *q = ~uint64_t{0};
            *r = a;
        } else if (sa == kMin && sb == -1) {
            *q = static_cast<uint64_t>(kMin);
            *r = 0;
        } else {
            *q = static_cast<uint64_t>(sa / sb);
            *r = static_cast<uint64_t>(sa % sb);
        }
    };

    const bool imm_form = i.imm_form();
    if (imm_form && !(op >= aisa::sys::AND64 && op <= aisa::sys::SAR64))
        return illegal("class-7 immediate-form bit is reserved");
    if (op != aisa::sys::LEA64 && op != aisa::sys::WIDE64 &&
        !(op >= aisa::sys::AND64 && op <= aisa::sys::MOV64))
        return illegal("unsupported SYS opcode in RefBackend");

    if (op == aisa::sys::LEA64) {
        if (i.rd_uni || i.sat || i.typ != 0 || i.abs_a || i.neg_a ||
            i.abs_b || i.neg_b || !pair_ok(i.rd, false) ||
            !pair_ok(i.ra, i.ra_uni) || !scalar_ok(i.rb, i.rb_uni))
            return illegal("reserved LEA.64 field or register pair");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t base = read_pair(lane, i.ra, i.ra_uni);
            const uint32_t index = read_reg(lane, i.rb, i.rb_uni);
            write_pair(lane, i.rd, base + index);
        }
        return true;
    }

    if (i.rd_uni || i.sat || i.abs_a || i.neg_a || i.abs_b || i.neg_b)
        return illegal("reserved SYS 64-bit ALU field is non-zero");

    if (op == aisa::sys::WIDE64) {
        if (imm_form) return illegal("WIDE64 immediate-form bit is reserved");
        if (i.typ > 1) return illegal("WIDE64 typ[2:1] is reserved");
        const uint8_t kind = static_cast<uint8_t>(i.rc & 0x0F);
        const bool imm_sel = (i.rc & aisa::sys::WIDE_IMM_BIT) != 0;
        if (kind > aisa::sys::WIDE_MAX)
            return illegal("WIDE64 selector is reserved");
        if (imm_sel) {
            if (i.rb != 0 || i.rb_uni)
                return illegal("WIDE64 immediate form requires rb = 0");
        } else {
            if (i.imm18 != 0)
                return illegal("reserved WIDE64 imm18 field is non-zero");
            if (!pair_ok(i.rb, i.rb_uni))
                return illegal("WIDE64 rb register pair is invalid");
        }
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni))
            return illegal("WIDE64 register pair is invalid");
        const bool uns = (i.typ & 1) != 0;
        const uint64_t imm_b =
            static_cast<uint64_t>(static_cast<int64_t>(i.simm18()));
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
            const uint64_t b =
                imm_sel ? imm_b : read_pair(lane, i.rb, i.rb_uni);
            uint64_t v = 0;
            if (kind == aisa::sys::WIDE_MUL) {
                v = a * b;
            } else if (kind == aisa::sys::WIDE_DIV) {
                uint64_t q = 0, r = 0;
                divrem64(a, b, !uns, &q, &r);
                v = q;
            } else if (kind == aisa::sys::WIDE_REM) {
                uint64_t q = 0, r = 0;
                divrem64(a, b, !uns, &q, &r);
                v = r;
            } else if (kind == aisa::sys::WIDE_MIN) {
                if (uns) v = a <= b ? a : b;
                else v = static_cast<int64_t>(a) <= static_cast<int64_t>(b) ? a : b;
            } else {
                if (uns) v = a >= b ? a : b;
                else v = static_cast<int64_t>(a) >= static_cast<int64_t>(b) ? a : b;
            }
            write_pair(lane, i.rd, v);
        }
        return true;
    }

    if (i.rc != 0)
        return illegal("reserved SYS 64-bit ALU rc field is non-zero");
    const uint8_t sel = static_cast<uint8_t>(i.imm18 & 7);
    const bool is_and_or_xor = op == aisa::sys::AND64 ||
                               op == aisa::sys::OR64 ||
                               op == aisa::sys::XOR64;
    const bool is_shift = op == aisa::sys::SHL64 ||
                          op == aisa::sys::SHR64 ||
                          op == aisa::sys::SAR64;
    if (op == aisa::sys::SETP64 || op == aisa::sys::EXT64) {
        if (i.imm18 >> 3)
            return illegal("reserved SYS 64-bit ALU selector field");
    } else if ((is_and_or_xor || is_shift) && imm_form) {
        // imm18 is the signed immediate payload.
    } else if (i.imm18 != 0) {
        return illegal("reserved SYS 64-bit ALU imm18 field is non-zero");
    }

    if (op == aisa::sys::SETP64) {
        if (i.typ > 1) return illegal("SETP64 typ[2:1] is reserved");
        if (sel >= 5) return illegal("SETP64 selector is reserved");
        if (i.rd >= 8) return illegal("predicate destination P0..P7 only");
        if (!pair_ok(i.ra, i.ra_uni) || !pair_ok(i.rb, i.rb_uni))
            return illegal("SETP64 requires aligned even register pairs");
        const bool uns = (i.typ & 1) != 0;
        uint64_t result = 0;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
            const uint64_t b = read_pair(lane, i.rb, i.rb_uni);
            bool c = false;
            if (sel == aisa::sys::CMP_NE) c = a != b;
            else if (uns) {
                c = sel == aisa::sys::CMP_LT ? a < b
                  : sel == aisa::sys::CMP_LE ? a <= b
                  : sel == aisa::sys::CMP_GT ? a > b : a >= b;
            } else {
                const int64_t sa = static_cast<int64_t>(a);
                const int64_t sb = static_cast<int64_t>(b);
                c = sel == aisa::sys::CMP_LT ? sa < sb
                  : sel == aisa::sys::CMP_LE ? sa <= sb
                  : sel == aisa::sys::CMP_GT ? sa > sb : sa >= sb;
            }
            if (c) result |= (1ull << lane);
        }
        w.p[i.rd] = (w.p[i.rd] & ~mask) | (result & mask);
        return true;
    }

    if (i.typ != 0) return illegal("reserved SYS 64-bit ALU typ field");

    if (op == aisa::sys::EXT64) {
        if (sel > 3) return illegal("EXT64 selector is reserved");
        if (i.rb != 0 || i.rb_uni)
            return illegal("reserved SYS 64-bit ALU rb field is non-zero");
        if (!pair_ok(i.rd, false))
            return illegal("EXT64 destination register pair is invalid");
        if (sel <= aisa::sys::EXT_ZEXT) {
            if (!scalar_ok(i.ra, i.ra_uni))
                return illegal("EXT64 register operand is invalid");
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                const uint32_t source = read_reg(lane, i.ra, i.ra_uni);
                const uint64_t value = sel == aisa::sys::EXT_SEXT
                                           ? static_cast<uint64_t>(static_cast<
                                                 int64_t>(static_cast<int32_t>(
                                                 source)))
                                           : static_cast<uint64_t>(source);
                write_pair(lane, i.rd, value);
            }
        } else {
            if (!pair_ok(i.ra, i.ra_uni))
                return illegal("EXT64 source register pair is invalid");
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
                const uint64_t value =
                    sel == aisa::sys::EXT_NEG ? (uint64_t{0} - a) : ~a;
                write_pair(lane, i.rd, value);
            }
        }
        return true;
    }

    if (op == aisa::sys::MOV64) {
        if (i.rb != 0 || i.rb_uni)
            return illegal("reserved SYS 64-bit ALU rb field is non-zero");
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni))
            return illegal("MOV64 register pair is invalid");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            write_pair(lane, i.rd, read_pair(lane, i.ra, i.ra_uni));
        }
        return true;
    }

    if (op == aisa::sys::SEL64) {
        if (i.pe || i.pi)
            return illegal("SEL64 cannot be predicated with PE/PI");
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni) ||
            !pair_ok(i.rb, i.rb_uni))
            return illegal("SEL64 register pair is invalid");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const bool take_a = ((w.p[i.pred] >> lane) & 1) != 0;
            write_pair(lane, i.rd,
                       read_pair(lane, take_a ? i.ra : i.rb,
                                 take_a ? i.ra_uni : i.rb_uni));
        }
        return true;
    }

    if (is_and_or_xor) {
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni))
            return illegal("ALU64 register pair is invalid");
        if (imm_form) {
            if (i.rb != 0 || i.rb_uni)
                return illegal("ALU64 immediate form requires rb = 0");
        } else if (!pair_ok(i.rb, i.rb_uni)) {
            return illegal("ALU64 register pair is invalid");
        }
        const uint64_t imm64 =
            static_cast<uint64_t>(static_cast<int64_t>(i.simm18()));
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
            const uint64_t b =
                imm_form ? imm64 : read_pair(lane, i.rb, i.rb_uni);
            const uint64_t v = op == aisa::sys::AND64 ? (a & b)
                              : op == aisa::sys::OR64 ? (a | b) : (a ^ b);
            write_pair(lane, i.rd, v);
        }
        return true;
    }

    if (is_shift) {
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni))
            return illegal("ALU64 shift register operand is invalid");
        if (imm_form) {
            if (i.rb != 0 || i.rb_uni)
                return illegal("ALU64 immediate shift requires rb = 0");
        } else if (!scalar_ok(i.rb, i.rb_uni)) {
            return illegal("ALU64 shift register operand is invalid");
        }
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
            const uint32_t sh =
                (imm_form ? (i.imm18 & 63u)
                          : read_reg(lane, i.rb, i.rb_uni)) & 63u;
            uint64_t v = 0;
            if (op == aisa::sys::SHL64) v = a << sh;
            else if (op == aisa::sys::SHR64) v = a >> sh;
            else v = static_cast<uint64_t>(static_cast<int64_t>(a) >> sh);
            write_pair(lane, i.rd, v);
        }
        return true;
    }
    return illegal("unsupported SYS 64-bit ALU opcode");
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

DispatchResult RefBackendImpl::dispatch(const Kernel& kernel, Memory& memory) {
    if (kernel.code.empty()) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "kernel has no code";
        return DispatchResult::failure(f);
    }
    if (kernel.entry_pc % 8 != 0) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "kernel entry_pc is not 8-byte aligned";
        return DispatchResult::failure(f);
    }
    if (kernel.constants.empty()) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "kernel constant bank is empty";
        return DispatchResult::failure(f);
    }
    Kernel k = kernel;
    if (k.num_gprs == 0 || k.num_gprs > kMaxGprs)
        k.num_gprs = 32u;
    if (k.num_gprs > 32 && k.num_gprs <= 64) k.num_gprs = 64u;
    else if (k.num_gprs > 64) k.num_gprs = 128u;
    if (k.lanes != 32 && k.lanes != 64) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "invalid kernel lane count (expected 32 or 64)";
        return DispatchResult::failure(f);
    }
    if (k.lanes == 64 && k.num_gprs < 64) k.num_gprs = 64u;
    if (k.smem_bytes > 32u * 1024u) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "shared memory request exceeds the 32 KiB AISA v1 limit";
        return DispatchResult::failure(f);
    }

    Ctx ctx;
    ctx.kernel = &k;
    ctx.memory = &memory;
    ctx.protected_operation = k.protected_operation;
    for (int n = 0; n < 3; ++n) {
        ctx.grid[n] = k.launch.grid[n];
        ctx.block[n] = k.launch.block[n];
        if (ctx.grid[n] == 0 || ctx.grid[n] > kAisaMaxWorkgroupCountAxis) {
            Fault f;
            f.code = FaultCode::IllegalInstruction;
            f.message = "grid axis " + std::to_string(n) + " = " +
                        std::to_string(ctx.grid[n]) + " outside the AISA range 1.." +
                        std::to_string(kAisaMaxWorkgroupCountAxis);
            return DispatchResult::failure(f);
        }
        if (ctx.block[n] == 0 || ctx.block[n] > kAisaMaxWorkgroupSizeAxis) {
            Fault f;
            f.code = FaultCode::IllegalInstruction;
            f.message = "workgroup axis " + std::to_string(n) + " = " +
                        std::to_string(ctx.block[n]) + " outside the AISA range 1.." +
                        std::to_string(kAisaMaxWorkgroupSizeAxis);
            return DispatchResult::failure(f);
        }
    }
    const uint64_t total =
        static_cast<uint64_t>(ctx.block[0]) * ctx.block[1] * ctx.block[2];
    if (total == 0 || total > kAisaMaxWorkgroupInvocations) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message =
            "workgroup size " + std::to_string(total) +
            " outside the AISA v1 range 1..128";
        return DispatchResult::failure(f);
    }
    ctx.total_threads = static_cast<uint32_t>(total);

    const uint64_t workgroups =
        static_cast<uint64_t>(ctx.grid[0]) * ctx.grid[1] * ctx.grid[2];
    if (workgroups > kAisaMaxTotalWorkgroups) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "total workgroup count overflows the 32-bit workgroup index";
        return DispatchResult::failure(f);
    }
    for (uint64_t wg = 0; wg < workgroups; ++wg) {
        if (!run_workgroup(ctx, static_cast<uint32_t>(wg)))
            return DispatchResult::failure(ctx.fault);
    }
    if (!ctx.fault.ok()) return DispatchResult::failure(ctx.fault);
    return DispatchResult::success(ctx.instructions,
                                   static_cast<uint32_t>(workgroups));
}

bool AuroraBackend::write_timestamp(Memory& memory, uint64_t dest,
                                    std::string* error) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const uint64_t ticks =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    if (!memory.write(dest, &ticks, sizeof ticks, error)) return false;
    return true;
}

bool AuroraBackend::query_begin(Memory& memory, uint64_t result_addr,
                                std::string* error) {
    const uint64_t zero = 0;
    return memory.write(result_addr, &zero, sizeof zero, error);
}

bool AuroraBackend::query_end(Memory&, uint64_t, std::string*) {
    return true;
}

bool AuroraBackend::pipeline_stats_begin(Memory& memory, uint64_t result_addr,
                                         uint32_t words, std::string* error) {
    for (uint32_t i = 0; i < words; ++i) {
        const uint64_t zero = 0;
        if (!memory.write(result_addr + static_cast<uint64_t>(i) * 8ull,
                          &zero, sizeof zero, error))
            return false;
    }
    return true;
}

bool AuroraBackend::conditional_begin(Memory& memory, uint64_t predicate_addr,
                                      bool invert, bool* run,
                                      std::string* error) {
    uint32_t word = 0;
    if (!memory.read(predicate_addr, &word, sizeof word, error)) return false;
    *run = ((word != 0) != invert);
    return true;
}

bool AuroraBackend::conditional_end(Memory&, std::string*) { return true; }

bool AuroraBackend::signal_timeline(uint64_t value, std::string* error) {
    // The reference backend retires submissions synchronously on the host and
    // has no device-side fence engine to acknowledge.  The ICD publishes the
    // value to the host counter immediately after this returns.
    (void)value;
    (void)error;
    return true;
}

std::unique_ptr<AuroraBackend> make_ref_backend() {
    return std::unique_ptr<AuroraBackend>(new RefBackendImpl());
}

}  // namespace aurora
