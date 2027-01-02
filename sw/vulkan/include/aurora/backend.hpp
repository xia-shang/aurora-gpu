// Aurora compute backend abstraction and device memory model.
//
// The Vulkan ICD owns a `Memory` (the device address space) and one
// `AuroraBackend`.  `RefBackend` interprets AISA instructions on the host;
// `SimBackend` maps the same device memory into the Verilator RTL model's
// flat 256 MiB image and shells out to `aurora_sim` for each dispatch.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "ycbcr.hpp"

namespace aurora {

// ---------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------

// A flat device address space.  Allocations are host memory whose address *is*
// the device virtual address, so vkMapMemory and the interpreter observe the
// same bytes.  Every kernel access is bounds-checked against the registry.
class Memory {
public:
    Memory() = default;
    ~Memory();
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;

    // Allocates zeroed memory with the requested alignment (>= 16) and returns
    // its device virtual address, or 0 with *error set. `protected_memory`
    // marks the allocation as protected device memory (used by the host and
    // RTL hardware protection checks); `internal` marks implementation-private
    // staging/scratch allocations that are not application resources.
    uint64_t allocate(size_t bytes, size_t alignment, std::string* error,
                      bool protected_memory = false, bool internal = false);
    // Allocates a zeroed shared backing object (Linux memfd, mmap MAP_SHARED).
    // The returned allocation can be exported with export_fd() and imported
    // by another Aurora device/process through the same file descriptor.
    uint64_t allocate_shared(size_t bytes, size_t alignment,
                             std::string* error);
    // Imports an existing POSIX file descriptor (regular file / memfd) as
    // shared device memory. On success ownership of `fd` transfers to this
    // Memory object and the caller must not use or close it; on failure the
    // descriptor remains owned by the caller. The imported object must be a
    // read/write regular file/memfd whose size equals `bytes`.
    uint64_t allocate_imported(int fd, size_t bytes, size_t alignment,
                               std::string* error);
    // Returns a new CLOEXEC file descriptor referencing the shared payload of
    // an external allocation, or -1 with *error set.
    int export_fd(uint64_t base, std::string* error);
    bool is_shared(uint64_t base) const;
    bool release(uint64_t base, std::string* error);

    // Opt-in flat image-address allocation mode.  When configured, allocation
    // device addresses are deterministic addresses inside [base, limit) rather
    // than host pointers, so a 64-bit buffer device address is directly usable
    // as the simulator image address (the host bytes stay behind host_pointer).
    // Used only by the RTL SimBackend when bufferDeviceAddress is enabled; the
    // default host-address allocation path is unchanged.
    void use_image_address_space(uint64_t base, uint64_t limit);
    bool uses_image_address_space() const {
        std::lock_guard<std::recursive_mutex> lock(mutex_);
        return image_addresses_;
    }

    bool contains(uint64_t addr, size_t bytes) const;
    bool read(uint64_t addr, void* dst, size_t bytes, std::string* error);
    bool write(uint64_t addr, const void* src, size_t bytes, std::string* error);
    void* host_pointer(uint64_t addr, size_t bytes, std::string* error);

    size_t allocation_size(uint64_t base) const;
    size_t live_allocations() const {
        std::lock_guard<std::recursive_mutex> lock(mutex_);
        return regions_.size();
    }
    size_t live_bytes() const {
        std::lock_guard<std::recursive_mutex> lock(mutex_);
        return live_bytes_;
    }

    // Snapshot of the live allocations, sorted by device address.  Used by
    // backends that must mirror device memory into another address space (the
    // simulator image).  The host bytes behind a region are reachable with
    // host_pointer(base, size, ...).
    struct RegionInfo {
        uint64_t base = 0;
        size_t size = 0;
        // Non-zero when the allocation is backed by a shared file object
        // (memfd/regular file). Regions with the same key alias the same
        // payload and are placed at one common address by the simulator.
        uint64_t alias_key = 0;
        bool protected_memory = false;
        bool internal = false;
    };
    std::vector<RegionInfo> regions() const;

    // Marks an existing allocation as protected device memory or as internal
    // implementation staging. Marking is by allocation base address.
    void mark_protected(uint64_t base, bool protected_memory);
    void mark_internal(uint64_t base, bool internal);

    // Checks the bounded protected-memory access contract for a device
    // operation over [addr, addr + bytes): an unprotected operation may not
    // access protected memory, and a protected operation may not write
    // unprotected application memory (internal staging is treated as
    // protected). Returns false with *error set on violation.
    bool check_protected_access(uint64_t addr, size_t bytes, bool write,
                                bool protected_operation,
                                std::string* error) const;

private:
    struct Region {
        size_t size;
        size_t offset;  // offset into its backing block
        bool protected_memory = false;
        bool internal = false;
    };
    struct Block {
        void* ptr = nullptr;
        size_t size = 0;
        int fd = -1;
        bool mapped = false;
        uint64_t alias_key = 0;
    };
    bool locate(uint64_t addr, size_t bytes, uint8_t** out,
                std::string* error) const;
    uint64_t choose_base_for_allocation(void* ptr, size_t bytes,
                                        size_t align,
                                        std::string* error) const;

    mutable std::recursive_mutex mutex_;
    std::map<uint64_t, Region> regions_;
    std::map<uint64_t, Block> blocks_;
    size_t live_bytes_ = 0;
    bool image_addresses_ = false;
    uint64_t image_base_ = 0;
    uint64_t image_limit_ = 0;
};

// ---------------------------------------------------------------------------
// Kernels and dispatch
// ---------------------------------------------------------------------------

struct LaunchConfig {
    uint32_t grid[3] = {1, 1, 1};
    uint32_t block[3] = {32, 1, 1};
};

// Bounded compute dispatch shape shared by the compiler, ICD and backends:
// - each grid axis is 1..65535, total workgroups 1..2^32-1 (overflow rejected);
// - each block axis is 1..128 and the product is 1..128 threads (max 4 warps
//   x 32 lanes); workgroup ID order is x fastest, then y, then z.
constexpr uint32_t kAisaMaxWorkgroupCountAxis = 65535;
constexpr uint64_t kAisaMaxTotalWorkgroups = 0xFFFFFFFFull;
constexpr uint32_t kAisaMaxWorkgroupSizeAxis = 128;
constexpr uint32_t kAisaMaxWorkgroupInvocations = 128;

struct Kernel {
    std::string name;
    std::vector<uint64_t> code;       // AISA instruction words
    uint32_t entry_pc = 0;            // byte offset into code
    std::vector<uint8_t> constants;   // constant bank (KERNEL_CONST_BANK_BYTES)
    uint32_t smem_bytes = 0;
    uint32_t num_gprs = 32;           // AISA v1: 32 GPRs per lane
    uint32_t lanes = 32;              // 32 default or opt-in 64 (wave64)
    uint64_t max_instructions = 50'000'000;
    LaunchConfig launch;
    std::string listing;  // optional human-readable disassembly (diagnostics)
    // Pipeline-statistics query context for the RTL counter path. When
    // stats_addr is non-zero SimBackend programs the hardware PipelineStats
    // unit to accumulate this launch's hardware counters into the packed
    // result words before returning. stats_kind is 1=compute, 2=vertex,
    // 3=fragment (0 = no launch-kind contribution).
    uint64_t pipeline_stats_addr = 0;
    uint32_t pipeline_stats_mask = 0;
    uint32_t pipeline_stats_kind = 0;
    // Vulkan 1.1 protectedMemory: execute as a protected queue operation.
    // Hardware/RefBackend memory checks enforce the protected access rules.
    bool protected_operation = false;
};


// Layout of the Aurora Vulkan constant bank.  The SPIR-V compiler emits LDC
// instructions against these offsets; the ICD fills the bank at dispatch time.
namespace abi {
constexpr uint32_t CONST_BANK_BYTES = 64 * 1024;
constexpr uint32_t HEADER_GRID = 0x00;            // u32[3]
constexpr uint32_t HEADER_BLOCK = 0x0c;           // u32[3]
constexpr uint32_t HEADER_ARGS = 0x18;            // u64 (unused by Vulkan)
constexpr uint32_t HEADER_SMEM = 0x20;            // u32
// Vulkan 1.1 device groups: baseGroupX/Y/Z for vkCmdDispatchBase on
// VK_PIPELINE_CREATE_DISPATCH_BASE pipelines (u32[3]).  The shader compiler
// adds these to CTAID before forming gl_WorkGroupID / gl_GlobalInvocationID;
// both RefBackend and the RTL SimBackend read them through the same LDC path.
constexpr uint32_t HEADER_BASE_GROUP = 0x24;      // u32[3]
constexpr uint32_t DESCRIPTOR_TABLE = 0x100;      // slots of {u64 base;u64 size}
constexpr uint32_t DESCRIPTOR_SLOT_BYTES = 16;
constexpr uint32_t DESCRIPTOR_MAX_SLOTS = 96;     // 0x100..0x700
constexpr uint32_t PUSH_CONSTANT = 0x800;         // up to 256 bytes
constexpr uint32_t PUSH_CONSTANT_MAX_BYTES = 256;
// Vulkan 1.3 inline uniform block data (VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
// / Descriptor index 1000138000).  The ICD copies each bound inline block's
// descriptor bytes here at dispatch/draw time; shaders read them through
// LDC immediate offsets.  The region starts after the storage-image and
// robustness/BDA fields (0x1c20) and extends to the end of the 64 KiB bank.
// Keeping the data in the constant bank means both the RefBackend and the
// Verilator/RTL SimBackend execute the same LDC path with no MMIO change.
constexpr uint32_t INLINE_UNIFORM_TABLE = 0x2000;
constexpr uint32_t INLINE_UNIFORM_CAPACITY =
    CONST_BANK_BYTES - INLINE_UNIFORM_TABLE;
// G5.4 robust buffer access / null descriptors: two 64-byte device scratch
// allocations whose addresses the ICD publishes here when the device enables
// robustBufferAccess or nullDescriptor.  Out-of-range/null loads select the
// zero-filled load scratch; out-of-range/null stores/atomics select the
// read-never store scratch and discard their result.  The simulator relocates
// both u64 addresses with the other constant-bank device pointers.
constexpr uint32_t ROBUST_NULL_LOAD_ADDR = 0x1c00;   // u64 device address
constexpr uint32_t ROBUST_NULL_STORE_ADDR = 0x1c08;  // u64 device address
constexpr uint32_t ROBUST_NULL_SCRATCH_BYTES = 64;
// G5.xb bounded PhysicalStorageBuffer (buffer device address) validation
// window: [BDA_VALID_BASE, BDA_VALID_LIMIT) is filled by the ICD (and by the
// SimBackend for direct backend launches) with the contiguous live-allocation
// window.  A zero limit disables the range check for direct compiler/backend
// users that did not publish the fields; alignment checks stay active.
constexpr uint32_t BDA_VALID_BASE = 0x1c10;   // u64 device address
constexpr uint32_t BDA_VALID_LIMIT = 0x1c18;  // u64 one-past-end
// RTL simulator image layout shared with SimBackend/Memory image-address mode.
constexpr uint64_t SIM_IMAGE_BYTES = 256ull << 20;
constexpr uint64_t SIM_IMAGE_BUFFER_BASE = 0x00200000ull;

// Graphics-stage ABI (vertex/fragment shaders).  Descriptor slots live in the
// normal table at DESCRIPTOR_TABLE and are filled for both stages.  The ICD
// fills these before each stage launch:
//   IN_BASE   + invocation * IN_STRIDE   staging record read by the shader
//   OUT_BASE  + invocation * OUT_STRIDE  staging record written by the shader
// The invocation index is the 1-D global invocation id (block N x 1 x 1).
constexpr uint32_t GRAPHICS_ABI = 0x700;
constexpr uint32_t GRAPHICS_IN_BASE = GRAPHICS_ABI + 0x00;    // u64
constexpr uint32_t GRAPHICS_IN_STRIDE = GRAPHICS_ABI + 0x08;  // u32
constexpr uint32_t GRAPHICS_OUT_BASE = GRAPHICS_ABI + 0x10;   // u64
constexpr uint32_t GRAPHICS_OUT_STRIDE = GRAPHICS_ABI + 0x18; // u32
// G6.10: gl_InstanceIndex for the current vertex-shader launch. The ICD runs
// one vertex-stage launch per draw instance, so the value is a launch
// constant rather than an invocation-index derivation.
constexpr uint32_t GRAPHICS_INSTANCE_INDEX = GRAPHICS_ABI + 0x1c; // u32
// Number of live invocations in this stage launch.  A workgroup-mode kernel
// is launched in whole blocks, so the shader prologue masks lanes whose
// invocation index is >= this count; otherwise padded lanes would execute
// storage-buffer/image stores and atomics for nonexistent vertices/fragments.
constexpr uint32_t GRAPHICS_INVOCATION_COUNT = GRAPHICS_ABI + 0x20; // u32
// Base vertex index added to the staged invocation index to form
// gl_VertexIndex (firstVertex for non-indexed draws, minimum effective index
// for indexed draws).
constexpr uint32_t GRAPHICS_VERTEX_INDEX_BASE = GRAPHICS_ABI + 0x24; // u32
// Core Vulkan 1.1 multiview: the index of the view currently being rendered
// (bit position in the active render-pass/dynamic-rendering view mask), or 0
// when multiview is disabled.  The ICD launches each view as its own stage
// job with this value in the constant bank, so gl_ViewIndex (and the
// fragment gl_Layer input, which equals the selected layer) lower to a single
// LDC with no per-fragment staging overhead.
constexpr uint32_t GRAPHICS_VIEW_INDEX = GRAPHICS_ABI + 0x28; // u32
// Core Vulkan 1.1 shaderDrawParameters vertex-stage BuiltIns, filled per draw
// launch from the actual draw arguments: gl_BaseVertex (firstVertex for a
// non-indexed draw, vertexOffset for an indexed draw), gl_BaseInstance
// (firstInstance) and gl_DrawIndex (zero-based draw index inside an indirect
// or multi-draw command, zero for a direct draw).  Both backends execute the
// identical LDC path from the constant bank.
constexpr uint32_t GRAPHICS_BASE_VERTEX = GRAPHICS_ABI + 0x2c;   // u32
constexpr uint32_t GRAPHICS_BASE_INSTANCE = GRAPHICS_ABI + 0x30; // u32
constexpr uint32_t GRAPHICS_DRAW_INDEX = GRAPHICS_ABI + 0x34;    // u32

// Sampled-image descriptor (class-5 TEX/TLD), filled by the ICD from a
// VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER / SAMPLED_IMAGE binding.  The
// shader materialises the descriptor's **constant-bank byte offset** into the
// TEX `rb` operand.  One descriptor per descriptor-table slot:
//   TEXTURE_DESCRIPTOR_TABLE + slot_index * TEXTURE_DESCRIPTOR_BYTES
// where slot_index = (const_bank_offset - DESCRIPTOR_TABLE) /
// DESCRIPTOR_SLOT_BYTES.  That keeps the compiler and the ICD in agreement
// without a second slot map.  RGBA8_UNORM/RGBA8_SRGB with an optional packed
// mip ladder, linear host memory and the CLAMP_TO_EDGE/REPEAT address modes are
// represented.  Bytes 0x24..0x2f were reserved in G6.6b; zero there keeps the
// increment-1 behaviour (one mip, UNORM, LOD 0).
constexpr uint32_t TEXTURE_DESCRIPTOR_TABLE = 0x900;
constexpr uint32_t TEXTURE_DESCRIPTOR_BYTES = 48;
constexpr uint32_t TEXTURE_DESCRIPTOR_MAX = 32;
constexpr uint32_t TEXTURE_TEXEL_BASE = 0x00;   // u64 device address
constexpr uint32_t TEXTURE_WIDTH = 0x08;        // u32
constexpr uint32_t TEXTURE_HEIGHT = 0x0c;       // u32
constexpr uint32_t TEXTURE_ROW_PITCH = 0x10;    // u32 bytes per row (mip 0)
// u32 filter encoding.  The legacy contract keeps words 0 (nearest) and
// 1 (linear) meaning the same minification and magnification filter.  When
// the sampler has distinct minFilter/magFilter, bit 8 is set and bits 0/1
// carry the independent minification/magnification linear selectors.
// Descriptors written before split filtering existed remain byte-identical.
constexpr uint32_t TEXTURE_FILTER = 0x14;
constexpr uint32_t TEXTURE_FILTER_LINEAR = 1u << 0;
constexpr uint32_t TEXTURE_FILTER_MAG_LINEAR = 1u << 1;
constexpr uint32_t TEXTURE_FILTER_SPLIT = 1u << 8;
// Optional 8-bit fractional mip-level parts of the sampler [minLod, maxLod]
// clamp.  The integer mip parts stay in FLAGS bits 19..26 (legacy contract),
// so descriptors whose clamps are exact integers remain byte-identical.
// Bits 9..15 remain reserved/zero.
constexpr uint32_t TEXTURE_FILTER_MIN_FRAC_SHIFT = 16;
constexpr uint32_t TEXTURE_FILTER_MAX_FRAC_SHIFT = 24;
constexpr uint32_t TEXTURE_FILTER_FRAC_MASK = 0xffff0000u;
inline uint32_t texture_filter_min_frac(uint32_t filter) {
    return (filter >> TEXTURE_FILTER_MIN_FRAC_SHIFT) & 0xffu;
}
inline uint32_t texture_filter_max_frac(uint32_t filter) {
    return (filter >> TEXTURE_FILTER_MAX_FRAC_SHIFT) & 0xffu;
}
inline uint32_t texture_filter_encode(bool min_linear, bool mag_linear) {
    if (min_linear == mag_linear)
        return min_linear ? TEXTURE_FILTER_LINEAR : 0u;
    return TEXTURE_FILTER_SPLIT |
           (min_linear ? TEXTURE_FILTER_LINEAR : 0u) |
           (mag_linear ? TEXTURE_FILTER_MAG_LINEAR : 0u);
}
inline bool texture_filter_decode(uint32_t filter, bool* min_linear,
                                  bool* mag_linear) {
    const uint32_t allowed = TEXTURE_FILTER_SPLIT | TEXTURE_FILTER_LINEAR |
                             TEXTURE_FILTER_MAG_LINEAR |
                             TEXTURE_FILTER_FRAC_MASK;
    if ((filter & ~allowed) != 0) return false;
    if ((filter & TEXTURE_FILTER_SPLIT) != 0) {
        *min_linear = (filter & TEXTURE_FILTER_LINEAR) != 0;
        *mag_linear = (filter & TEXTURE_FILTER_MAG_LINEAR) != 0;
        return true;
    }
    if ((filter & TEXTURE_FILTER_MAG_LINEAR) != 0) return false;
    *min_linear = (filter & TEXTURE_FILTER_LINEAR) != 0;
    *mag_linear = *min_linear;
    return true;
}
constexpr uint32_t TEXTURE_ADDRESS_U = 0x18;    // u32 low bits mode 0 clamp, 1 repeat
constexpr uint32_t TEXTURE_ADDRESS_V = 0x1c;    // u32 0 clamp, 1 repeat
// VkImageView component mapping is packed into ADDRESS_U bits 16..27 (four
// 3-bit VkComponentSwizzle codes R,G,B,A; 0 = identity is the default and
// leaves old descriptors byte-identical).  Bits 8..15 and 28..31 are reserved.
constexpr uint32_t TEXTURE_SWIZZLE_SHIFT = 16;
constexpr uint32_t TEXTURE_ADDRESS_MODE_MASK = 0xffu;
inline uint32_t texture_swizzle_pack(uint32_t r, uint32_t g, uint32_t b,
                                     uint32_t a) {
    return (r & 7u) | ((g & 7u) << 3) | ((b & 7u) << 6) | ((a & 7u) << 9);
}
inline uint32_t texture_swizzle_r(uint32_t word) { return word & 7u; }
inline uint32_t texture_swizzle_g(uint32_t word) { return (word >> 3) & 7u; }
inline uint32_t texture_swizzle_b(uint32_t word) { return (word >> 6) & 7u; }
inline uint32_t texture_swizzle_a(uint32_t word) { return (word >> 9) & 7u; }
inline bool texture_swizzle_valid(uint32_t word) {
    return texture_swizzle_r(word) <= 6u && texture_swizzle_g(word) <= 6u &&
           texture_swizzle_b(word) <= 6u && texture_swizzle_a(word) <= 6u;
}

// Shared accurate Q16.16 log2 for implicit-LOD footprints.  The 129-entry
// table covers log2(1 + i/128) for normalized rho in [65536, 131072); linear
// interpolation over the 9-bit remainder matches the RTL ROM and the Python
// emulator bit-for-bit (max error 2 Q16 LSB, exact at powers of two).  rho is
// a Q16.16 derivative magnitude scaled to texel units.
inline int64_t texture_lod_from_rho_q16(uint64_t rho) {
    // Signed Q16.16 log2(rho/65536) so a negative implicit LOD can cancel a
    // positive shader/descriptor LOD bias before the [minLod,maxLod] clamp.
    // rho == 0 saturates to -128 levels (matching the bounded log2 clamp).
    if (rho == 0) return -(int64_t(128) << 16);
    static constexpr uint32_t kLog2Q16[129] = {
        0u, 736u, 1466u, 2190u, 2909u, 3623u, 4331u, 5034u, 5732u, 6425u, 7112u, 7795u, 8473u, 9146u, 9814u, 10477u,
        11136u, 11791u, 12440u, 13086u, 13727u, 14363u, 14996u, 15624u, 16248u, 16868u, 17484u, 18096u, 18704u, 19308u, 19909u, 20505u,
        21098u, 21687u, 22272u, 22854u, 23433u, 24007u, 24579u, 25146u, 25711u, 26272u, 26830u, 27384u, 27936u, 28484u, 29029u, 29571u,
        30109u, 30645u, 31178u, 31707u, 32234u, 32758u, 33279u, 33797u, 34312u, 34825u, 35334u, 35841u, 36346u, 36847u, 37346u, 37842u,
        38336u, 38827u, 39316u, 39802u, 40286u, 40767u, 41246u, 41722u, 42196u, 42667u, 43137u, 43603u, 44068u, 44530u, 44990u, 45448u,
        45904u, 46357u, 46809u, 47258u, 47705u, 48150u, 48593u, 49034u, 49472u, 49909u, 50344u, 50776u, 51207u, 51636u, 52063u, 52488u,
        52911u, 53332u, 53751u, 54169u, 54584u, 54998u, 55410u, 55820u, 56229u, 56635u, 57040u, 57443u, 57845u, 58245u, 58643u, 59039u,
        59434u, 59827u, 60219u, 60609u, 60997u, 61384u, 61769u, 62152u, 62534u, 62915u, 63294u, 63671u, 64047u, 64421u, 64794u, 65166u,
        65536u
    };
    int msb = 63;
    while (((rho >> msb) & 1ull) == 0) --msb;
    // Normalize rho/65536 to [1,2) by shifting left or right as needed.
    const int shift = msb - 16;
    const uint64_t norm = shift >= 0 ? (rho >> shift)
                                     : ((rho << -shift) & 0x1ffffull);
    const uint64_t x = norm - (1ull << 16);
    const uint32_t idx = static_cast<uint32_t>(x >> 9);
    const uint32_t rem = static_cast<uint32_t>(x & 0x1ffu);
    const uint32_t base = kLog2Q16[idx];
    const uint32_t diff = kLog2Q16[idx + 1] - base;
    uint64_t frac = base + ((static_cast<uint64_t>(diff) * rem + 256u) >> 9);
    if (frac > 65535u) frac = 65535u;
    // Use arithmetic instead of left-shifting a negative signed value.
    return static_cast<int64_t>(shift) * 65536 + static_cast<int64_t>(frac);
}
constexpr uint32_t TEXTURE_FORMAT = 0x20;       // u32 0 UNORM, 1 sRGB
// u32: low 16 bits = mip count (0/1 = one level, <=13); high 16 bits =
// array layer count (1..256 when TEXTURE_FLAG_ARRAYED is set, else 0).  Older
// 2D descriptors write 0 here and keep the unchanged non-arrayed contract.
// Multisampled 2D descriptors (sampler2DMS/isampler2DMS/usampler2DMS) reuse
// the high 16 bits for the 4x/8x sample count with mip count 1, non-arrayed
// 2D flags and rowPitch == width * bytes-per-texel * samples; the per-lane
// sample index is supplied in the TLD ra+7 operand slot.
// Additive view-mip encoding: bit 15 of the low 16 bits selects layer-stride
// mode for sampled array/cube views whose view mip range is not the full image
// mip range (baseMipLevel > 0 or a levelCount subset).  In that mode
// TEXTURE_MIP_STRIDE carries the absolute byte stride between consecutive
// array/cube layers (the image's full per-layer packed ladder size); mip
// levels remain tightly packed relative to the view's base mip.  Legacy
// baseMipLevel=0/full-range descriptors keep bit 15 clear and are byte-exact.
constexpr uint32_t TEXTURE_MIP_COUNT_LAYER_STRIDE = 1u << 15;
constexpr uint32_t TEXTURE_MIP_COUNT_VALUE_MASK = 0x7fffu;
constexpr uint32_t TEXTURE_MIP_COUNT = 0x24;
constexpr uint32_t TEXTURE_MIP_STRIDE = 0x28;   // u32 bytes/level, 0 = packed; layer stride in layer-stride mode
constexpr uint32_t TEXTURE_FLAGS = 0x2c;        // u32 see TEXTURE_FLAG_*
// Mutable-format BGRA8/RGBA8 view alias flags, one u32 per sampled-image
// descriptor slot (0 = identity, bit 0 = swap R/B components of the sampled
// result).  Sized for TEXTURE_DESCRIPTOR_MAX slots and placed in the free
// constant-bank window after BDA validation fields.
constexpr uint32_t TEXTURE_ALIAS_FLAGS_TABLE = 0x1c20;
constexpr uint32_t TEXTURE_ALIAS_FLAG_RB_SWAP = 1u << 0;

constexpr uint32_t TEXTURE_FORMAT_RGBA8_UNORM = 0;
constexpr uint32_t TEXTURE_FORMAT_RGBA8_SRGB = 1;
// Integer formats are implemented by the RTL/emulator class-5 contract
// (TLD/TEX with nearest filtering) but not exposed by the Vulkan ICD yet:
// the SPIR-V path has no integer sampler type, so image creation rejects them.
constexpr uint32_t TEXTURE_FORMAT_RGBA8_UINT = 2;
constexpr uint32_t TEXTURE_FORMAT_RGBA8_SINT = 3;
// G6.6d block-compressed formats (BC2/BC3/BC5 carry two 8-byte halves).
constexpr uint32_t TEXTURE_FORMAT_BC1_UNORM = 4;
constexpr uint32_t TEXTURE_FORMAT_BC1_SRGB = 5;
constexpr uint32_t TEXTURE_FORMAT_BC2_UNORM = 6;
constexpr uint32_t TEXTURE_FORMAT_BC2_SRGB = 7;
constexpr uint32_t TEXTURE_FORMAT_BC3_UNORM = 8;
constexpr uint32_t TEXTURE_FORMAT_BC3_SRGB = 9;
constexpr uint32_t TEXTURE_FORMAT_BC4_UNORM = 10;
constexpr uint32_t TEXTURE_FORMAT_BC5_UNORM = 11;
// G6.6e depth/shadow formats.  Sampling them requires compareEnable; the
// RTL/emulator compare one channel (bytes per texel: 1, 2, 2, 4).
constexpr uint32_t TEXTURE_FORMAT_R8_UNORM = 12;
constexpr uint32_t TEXTURE_FORMAT_R16_UNORM = 13;
constexpr uint32_t TEXTURE_FORMAT_D16_UNORM = 14;
constexpr uint32_t TEXTURE_FORMAT_D32_SFLOAT = 15;
// G6.6h/G6.6r/G6.6r.2: bounded ASTC 2D formats (16-byte blocks).  Supported
// footprints are the 14 standard 2D footprints plus eight bounded
// non-standard 2D footprints (6x4, 4x6, 7x5, 8x7, 9x8, 9x9, 11x9, 11x11) in
// UNORM (even) and sRGB (odd) variants.  One to four partitions and the LDR
// endpoint modes are supported; dual-plane four-partition blocks, blocks
// requiring more than 18 endpoint values, reserved footprint IDs 60..63 and
// HDR modes without TEXTURE_FLAG_ASTC_HDR are rejected loudly.
constexpr uint32_t TEXTURE_FORMAT_ASTC_4X4_UNORM = 16;
constexpr uint32_t TEXTURE_FORMAT_ASTC_4X4_SRGB = 17;
constexpr uint32_t TEXTURE_FORMAT_ASTC_6X6_UNORM = 18;
constexpr uint32_t TEXTURE_FORMAT_ASTC_6X6_SRGB = 19;
constexpr uint32_t TEXTURE_FORMAT_ASTC_8X8_UNORM = 20;
constexpr uint32_t TEXTURE_FORMAT_ASTC_8X8_SRGB = 21;
constexpr uint32_t TEXTURE_FORMAT_ASTC_5X4_UNORM = 22;
constexpr uint32_t TEXTURE_FORMAT_ASTC_5X4_SRGB = 23;
constexpr uint32_t TEXTURE_FORMAT_ASTC_5X5_UNORM = 24;
constexpr uint32_t TEXTURE_FORMAT_ASTC_5X5_SRGB = 25;
constexpr uint32_t TEXTURE_FORMAT_ASTC_6X5_UNORM = 26;
constexpr uint32_t TEXTURE_FORMAT_ASTC_6X5_SRGB = 27;
constexpr uint32_t TEXTURE_FORMAT_ASTC_8X5_UNORM = 28;
constexpr uint32_t TEXTURE_FORMAT_ASTC_8X5_SRGB = 29;
constexpr uint32_t TEXTURE_FORMAT_ASTC_8X6_UNORM = 30;
constexpr uint32_t TEXTURE_FORMAT_ASTC_8X6_SRGB = 31;
constexpr uint32_t TEXTURE_FORMAT_ASTC_10X5_UNORM = 32;
constexpr uint32_t TEXTURE_FORMAT_ASTC_10X5_SRGB = 33;
constexpr uint32_t TEXTURE_FORMAT_ASTC_10X6_UNORM = 34;
constexpr uint32_t TEXTURE_FORMAT_ASTC_10X6_SRGB = 35;
constexpr uint32_t TEXTURE_FORMAT_ASTC_10X8_UNORM = 36;
constexpr uint32_t TEXTURE_FORMAT_ASTC_10X8_SRGB = 37;
constexpr uint32_t TEXTURE_FORMAT_ASTC_10X10_UNORM = 38;
constexpr uint32_t TEXTURE_FORMAT_ASTC_10X10_SRGB = 39;
constexpr uint32_t TEXTURE_FORMAT_ASTC_12X10_UNORM = 40;
constexpr uint32_t TEXTURE_FORMAT_ASTC_12X10_SRGB = 41;
constexpr uint32_t TEXTURE_FORMAT_ASTC_12X12_UNORM = 42;
constexpr uint32_t TEXTURE_FORMAT_ASTC_12X12_SRGB = 43;
// G6.6r.2 bounded non-standard 2D ASTC footprints: even UNORM, odd sRGB.
// 44/45 6x4, 46/47 4x6, 48/49 7x5, 50/51 8x7, 52/53 9x8, 54/55 9x9,
// 56/57 11x9, 58/59 11x11.  Descriptor IDs 60..63 are reserved/rejected.
// G6.9g/rptmux additive internal ASTC HDR RGBA16F IDs: 64..77 select the 14
// standard 2D footprints (64=4x4 ... 77=12x12) as nearest 2D RGBA16F
// surfaces; 78..91 select the same footprints as bounded 2D-slice HDR
// RGBA16F volumes.  They are internal descriptor IDs, not Vulkan VkFormat
// tokens.  BC6H/BC7 IDs 92..95 are outside the bounded subset and are
// rejected loudly (no vendor tables/decoders).
constexpr uint32_t TEXTURE_FORMAT_ASTC_HDR_F16_BASE = 64;
constexpr uint32_t TEXTURE_FORMAT_ASTC_HDR_F16_MAX = 77;
constexpr uint32_t TEXTURE_FORMAT_ASTC_HDR_F16_VOLUME_BASE = 78;
constexpr uint32_t TEXTURE_FORMAT_ASTC_HDR_F16_VOLUME_MAX = 91;
constexpr uint32_t TEXTURE_FORMAT_BC6H_UF16 = 92;
constexpr uint32_t TEXTURE_FORMAT_BC6H_SF16 = 93;
constexpr uint32_t TEXTURE_FORMAT_BC7_UNORM = 94;
constexpr uint32_t TEXTURE_FORMAT_BC7_SRGB = 95;
// Extended sampled-format encoding for the mandatory Vulkan 1.1 colour format
// table: the descriptor FORMAT word carries TEXTURE_FORMAT_VULKAN_MAGIC | the
// 16-bit VkFormat value.  The ICD writes this for table formats that have no
// legacy 0..97 encoding; RefBackend decodes the texel with the shared format
// codec.  Legacy encodings keep their original IDs and byte-exact contracts.
constexpr uint32_t TEXTURE_FORMAT_VULKAN_MAGIC = 0x40000000u;
constexpr uint32_t TEXTURE_FORMAT_VULKAN_MASK = 0x0000ffffu;
// High-bit YCbCr companion formats use VkFormat enum values above 2^16 whose
// bits 16..17 overlap the bounded input-attachment aspect encoding.  They use
// a separate high magic bit with the full 30-bit VkFormat payload; existing
// legacy descriptor encodings are unchanged.
constexpr uint32_t TEXTURE_FORMAT_VULKAN_MAGIC_LARGE = 0x80000000u;
constexpr uint32_t TEXTURE_FORMAT_VULKAN_MASK_LARGE = 0x3fffffffu;
inline uint32_t texture_format_vulkan_magic(uint32_t v) {
    return (v > TEXTURE_FORMAT_VULKAN_MASK)
               ? (TEXTURE_FORMAT_VULKAN_MAGIC_LARGE | (v & TEXTURE_FORMAT_VULKAN_MASK_LARGE))
               : (TEXTURE_FORMAT_VULKAN_MAGIC | v);
}
inline bool texture_format_is_vulkan_magic(uint32_t format) {
    return (format & (TEXTURE_FORMAT_VULKAN_MAGIC |
                      TEXTURE_FORMAT_VULKAN_MAGIC_LARGE)) != 0;
}
inline uint32_t texture_format_vulkan_payload(uint32_t format) {
    if ((format & TEXTURE_FORMAT_VULKAN_MAGIC_LARGE) != 0)
        return format & TEXTURE_FORMAT_VULKAN_MASK_LARGE;
    return format & TEXTURE_FORMAT_VULKAN_MASK;
}
// High bits 16..17 of a magic FORMAT word select a bounded depth/stencil
// input-attachment read aspect (0 = plain colour sampled format, 1 = depth,
// 2 = stencil).  Used only by input-attachment descriptors; the RefBackend
// TEX/TLD path decodes the corresponding Vulkan depth/stencil storage layout.
constexpr uint32_t TEXTURE_FORMAT_INPUT_ASPECT_SHIFT = 16;
constexpr uint32_t TEXTURE_FORMAT_INPUT_DEPTH = 1u << TEXTURE_FORMAT_INPUT_ASPECT_SHIFT;
constexpr uint32_t TEXTURE_FORMAT_INPUT_STENCIL = 2u << TEXTURE_FORMAT_INPUT_ASPECT_SHIFT;
constexpr uint32_t TEXTURE_FORMAT_INPUT_ASPECT_MASK =
    TEXTURE_FORMAT_INPUT_DEPTH | TEXTURE_FORMAT_INPUT_STENCIL;
// Additive bounded generic-format descriptor IDs 128..166 are defined in
// aurora/tex_formats.hpp (shared by ICD, RefBackend, SimBackend, emulator and
// the RTL TMU) for the Vulkan 1.1 generic colour/MSAA formats beyond the
// legacy RGBA8 IDs, the uncompressed block-texel view formats and the
// mandatory UNORM/SNORM/UFLOAT and packed 10-bit RGBA formats.  IDs 167..174
// are the independent single-plane packed 4:2:2 YCbCr space defined in
// aurora/ycbcr.hpp; other IDs above 166 and the Vulkan-magic encoding remain
// RefBackend-only.
// RTL SimBackend descriptor IDs for bounded depth/stencil input-attachment
// TLD reads (the RTL TMU decodes these directly from the linear image
// layout; RefBackend keeps the magic FORMAT+aspect encoding above).  IDs
// 120..127 are additive and disjoint from the YCbCr range 96..119; one ID
// selects both the storage layout and the aspect returned by the read.
constexpr uint32_t TEXTURE_FORMAT_INPUT_D16_DEPTH = 120;
constexpr uint32_t TEXTURE_FORMAT_INPUT_D32_DEPTH = 121;
constexpr uint32_t TEXTURE_FORMAT_INPUT_X8D24_DEPTH = 122;
constexpr uint32_t TEXTURE_FORMAT_INPUT_S8_STENCIL = 123;
constexpr uint32_t TEXTURE_FORMAT_INPUT_D24S8_DEPTH = 124;
constexpr uint32_t TEXTURE_FORMAT_INPUT_D24S8_STENCIL = 125;
constexpr uint32_t TEXTURE_FORMAT_INPUT_D32S8_DEPTH = 126;
constexpr uint32_t TEXTURE_FORMAT_INPUT_D32S8_STENCIL = 127;
constexpr uint32_t TEXTURE_FORMAT_INPUT_MIN =
    TEXTURE_FORMAT_INPUT_D16_DEPTH;
constexpr uint32_t TEXTURE_FORMAT_INPUT_MAX =
    TEXTURE_FORMAT_INPUT_D32S8_STENCIL;
inline bool texture_format_is_input_depth_stencil(uint32_t format) {
    return format >= TEXTURE_FORMAT_INPUT_MIN &&
           format <= TEXTURE_FORMAT_INPUT_MAX;
}
inline uint32_t texture_format_input_bytes(uint32_t format) {
    switch (format) {
        case TEXTURE_FORMAT_INPUT_D16_DEPTH: return 2;
        case TEXTURE_FORMAT_INPUT_D32_DEPTH:
        case TEXTURE_FORMAT_INPUT_X8D24_DEPTH:
        case TEXTURE_FORMAT_INPUT_D24S8_DEPTH:
        case TEXTURE_FORMAT_INPUT_D24S8_STENCIL: return 4;
        case TEXTURE_FORMAT_INPUT_S8_STENCIL: return 1;
        case TEXTURE_FORMAT_INPUT_D32S8_DEPTH:
        case TEXTURE_FORMAT_INPUT_D32S8_STENCIL: return 8;
        default: return 0;
    }
}
constexpr uint32_t TEXTURE_FLAG_SRGB = 1u << 0;       // decode to linear F32
constexpr uint32_t TEXTURE_FLAG_TRILINEAR = 1u << 1;  // blend two mips
// Bits 2..3: CLAMP_TO_BORDER colour (0 transparent black, 1 opaque black,
// 2 opaque white).
constexpr uint32_t TEXTURE_BORDER_SHIFT = 2;
constexpr uint32_t TEXTURE_BORDER_MASK = 0x3u;
// Bits 4..5: anisotropy exponent (0 = 1x, 1 = 2x, 2 = 4x, 3 = 8x).
// This is the sampler maximum (maxSamplerAnisotropy = 8).  On TEX.GRAD the
// descriptors' four UV derivatives form a signed 2x2 covariance matrix; its
// larger eigenvector is the filter axis and its smaller eigenvalue selects
// the mip LOD (minor-axis filtering).  The tap tier is the squared eigenvalue
// ratio (>=4, >=16, >=64 -> 2/4/8 taps, capped by the sampler maximum) and
// the taps are rotated along the eigenvector with an explicit budget of at
// most 8 sub-samples (4 bilinear fetches each for linear filtering, 32 raw
// fetches).  TEX/TXL have no derivatives and keep the fixed U-axis maximum
// with the same 1/2/4/8 budget.  All arithmetic saturates in a shared exact
// Q16.16 integer contract (texture_aniso_ellipse below).
constexpr uint32_t TEXTURE_ANISO_SHIFT = 4;
constexpr uint32_t TEXTURE_ANISO_MASK = 0x3u;
constexpr uint32_t TEXTURE_ANISO_MAX = 8;
// Bit 6: depth compare enable (needs format 12..15); compare may be combined
// with anisotropy for per-tap compare/PCF ellipse/W averaging (G6.6p).
// Vulkan forbids VkSamplerReductionMode MIN/MAX with compareEnable, so the
// compare-op field below and the min/max reduction field share bits 16..18.
constexpr uint32_t TEXTURE_FLAG_COMPARE = 1u << 6;
// Bits 16..17: sampler reduction mode when bit 6 is clear:
// 0 = WEIGHTED_AVERAGE (default), 1 = MIN, 2 = MAX, 3 = reserved (fault).
// Bit 18 must be zero when bit 6 is clear; when bit 6 is set bits 16..18 are
// the VkCompareOp and the reduction mode is weighted average.
constexpr uint32_t TEXTURE_REDUCTION_SHIFT = 16;
constexpr uint32_t TEXTURE_REDUCTION_MASK = 0x3u;
constexpr uint32_t TEXTURE_REDUCTION_WEIGHTED_AVERAGE = 0;
constexpr uint32_t TEXTURE_REDUCTION_MIN = 1;
constexpr uint32_t TEXTURE_REDUCTION_MAX = 2;
// Bit 7: arrayed descriptor coordinate.  For a 2D descriptor this is a 2D
// array sampler with a per-lane layer coordinate in ra+7; for a cube
// descriptor (bit 27) it selects cube-array mode with a per-lane cube index in
// ra+7.  The high 16 bits of TEXTURE_MIP_COUNT carry the layer count (1..256
// for 2D arrays, 6..60 faces in multiples of 6 for cubes); each layer holds a
// complete mip ladder at base + layer * layerStride, where layerStride is
// mipStride*mipCount for a strided ladder or the packed total of all levels
// for mipStride == 0.  The layer coordinate is passed per lane in the AISA
// operand register ra+7 (F32 for TEX/TXL/TEX.GRAD, signed i32 for TLD);
// out-of-range layers fault with code 3 (deterministic policy for Vulkan's
// undefined/robust case).
constexpr uint32_t TEXTURE_FLAG_ARRAYED = 1u << 7;
constexpr uint32_t TEXTURE_LAYER_SHIFT = 16;
constexpr uint32_t TEXTURE_MAX_LAYERS = 256;
// Bit 27: cube descriptor (G6.6k).  The image has six face layers ordered
// +X, -X, +Y, -Y, +Z, -Z (Vulkan cube view order); a single cube view carries
// layer count 6 with bit 7 clear, and a cube-array view carries 6*N layers
// with bit 7 set.  Direction components x/y/z are F32 bits in ra+0, ra+1 and
// ra+6; cube-array index (when bit 7 is set) is F32 bits in ra+7.  The direction
// is converted with the exact fixed-point contract texture_cube_map() below,
// selecting face + (sc,tc), and the layer is face + cubeIndex*6.  Cube faces
// must be square (width == height).  Filter taps outside a face map across the
// shared cube edge via texture_cube_seamless_tap() (seamless cross-face
// filtering within the same cube, never across cube-array layers); when
// VK_EXT_non_seamless_cube_map set bit 29 (TEXTURE_FLAG_CUBE_NON_SEAMLESS)
// the sampler U/V address modes apply within the selected face instead
// (texture_cube_face_tap()).  Zero/NaN
// directions and out-of-range cube indices deterministically fault with code
// 3.  Bounded cube TLD gather uses the class-5 TLD opcode: direction x/y/z
// in ra+0/1/6, tap selector 0..3 in ra+2, signed cube-array index in ra+7,
// descriptor offset in rb (compiler uses ra+3); the TMU maps the requested
// linear-gather tap across cube faces and returns RGBA (or raw D32 depth for
// compare-enabled D32_SFLOAT).  Bounded cube/cube-array integer texel fetch
// (OpImageFetch) uses the same class-5 TLD opcode with a distinct additive
// selector value 4 in ra+2: ra+0/1 are signed i32 (u,v) texel coordinates,
// ra+6 is the signed i32 flattened face/layer selector (0..5 for a single
// cube, 0..6*N-1 for a cube array, matching the layer-major face layout),
// ra+3 holds the descriptor offset (rb = ra+3), ra+7 is unused, and the
// optional imm18 bit-5 GPR operand carries the signed i32 explicit Lod
// (legacy imm18=0 selects mip 0).  Selector values other than 0..4, out-of-
// range layer/u/v/Lod coordinates and non-D32 compare descriptors fault
// loudly (selector code 1; coordinate/bounds code 3).  Cube/cube-array
// shadow compare supports both explicit Lod 0 TEX and the implicit-LOD
// TEX.CUBE (class-5 opcode 9) gradient encoding, with bounded compare
// anisotropy on both (G6.6p).
constexpr uint32_t TEXTURE_FLAG_CUBE = 1u << 27;
constexpr uint32_t TEXTURE_CUBE_FACES = 6;
constexpr uint32_t TEXTURE_CUBE_MAX_LAYERS = 60;
// Bit 29 on a non-volume cube descriptor: non-seamless cube map filtering
// (VK_EXT_non_seamless_cube_map).  The reserved non-volume W address-mode
// bit is reused only for cube descriptors (bit 30 remains reserved; bit 29
// on a non-cube non-volume descriptor remains reserved).  When set, cube
// filter and gather taps stay on the selected face and apply the sampler
// U/V address modes (including CLAMP_TO_BORDER) within that face rather than
// seamless cross-face mapping.  Volume descriptors keep bits 29..30 as the
// 2-bit W address mode.
constexpr uint32_t TEXTURE_FLAG_CUBE_NON_SEAMLESS = 1u << 29;
// Bit 28: 3D (volume) descriptor (G6.6l).  The image is a single-layer volume
// with tightly packed z-slices inside every mip level; the high 16 bits of
// TEXTURE_MIP_COUNT carry the base depth (1..TEXTURE_MAX_DEPTH) instead of an
// array layer count, and bit 7 (arrayed) / bit 27 (cube) must be clear.  The
// normalized W coordinate is passed per lane in ra+7 (F32 for TEX/TXL/
// TEX.GRAD, signed i32 for TLD), using the same operand slot as 2D array
// layers.  Bits 29..30 carry the 2-bit W address mode (0 clamp, 1 repeat,
// 2 mirrored, 3 border) and must be zero on non-volume descriptors (except
// bit 29 = TEXTURE_FLAG_CUBE_NON_SEAMLESS on cube descriptors).  BC/ASTC
// compression is rejected loudly for volumes; G6.6p supports bounded volume
// anisotropy through the optional TEX.GRAD rc W-gradient register pair (see
// texture_aniso_volume below).  Mip levels
// halve width, height and depth (minimum 1); each level stores depth_i slices
// of pitch_i * rows_i bytes.
constexpr uint32_t TEXTURE_FLAG_VOLUME = 1u << 28;
constexpr uint32_t TEXTURE_ADDRESS_W_SHIFT = 29;
constexpr uint32_t TEXTURE_ADDRESS_W_MASK = 0x3u;
constexpr uint32_t TEXTURE_MAX_DEPTH = 256;
// W sampling uses the same fixed-point coordinate contract as U/V:
// clamp/mirror/border produce Q16.16 in [0, 65536] and repeat produces the
// fractional part; nearest selects floor(q * depth / 65536) clamped to
// [0, depth-1] and linear interpolates the two clamped z slices with the
// Q16.16 fraction of (q * depth - 0.5).  CLAMP_TO_BORDER returns the border
// colour when W is outside [0,1], matching U/V.  TLD requires 0 <= z < depth
// and faults with code 3 otherwise.  Linear filtering is trilinear (four UV
// taps per slice x two slices = 8 taps): each slice is bilinearly filtered
// with the exact 2D contract and the two slice results are blended by the W
// fraction with round-to-nearest.  TEX.GRAD uses only the U/V derivative
// contract above (the W derivative is not part of the bounded AISA operand
// block); mip selection still halves depth.
constexpr uint32_t TEXTURE_MAX_MIP_DEPTH = 256;
constexpr uint32_t TEXTURE_MAX_W = 4096;
constexpr uint32_t TEXTURE_MAX_H = 4096;
// Bits 16..18: VkCompareOp (0 NEVER .. 7 ALWAYS); the reference is the left
// operand, matching GLSL texture(sampler2DShadow, vec3).
constexpr uint32_t TEXTURE_COMPARE_OP_SHIFT = 16;
// Bits 8..15: signed Q4.4 LOD bias, added to the implicit/explicit LOD.
constexpr uint32_t TEXTURE_LOD_BIAS_SHIFT = 8;
// Bits 19..22 / 23..26: implicit-LOD [minLod, maxLod] clamp (TEX.GRAD only),
// quantized to integer mip levels in 0..15; 15 saturates to mipCount-1 (that
// is "VK_LOD_CLAMP_NONE").  Vulkan stores these as floats; this bounded
// contract records round(clamp(x, 0, 15)).
constexpr uint32_t TEXTURE_MIN_LOD_SHIFT = 19;
constexpr uint32_t TEXTURE_MAX_LOD_SHIFT = 23;
constexpr uint32_t TEXTURE_LOD_CLAMP_MASK = 0xfu;
// G6.6r.2 bit 31 opts into the bounded ASTC HDR profile (HDR endpoint modes
// 2/3/7/11/14/15 and HDR void-extent with exact LNS->FP16 and saturating
// UNORM8 output, not an RGBA16F surface).  It is legal only on even (UNORM)
// ASTC footprint descriptors; elsewhere it is rejected loudly.
constexpr uint32_t TEXTURE_FLAG_ASTC_HDR = 1u << 31;
// Bits 0..27 are valid for 2D/array/cube descriptors; bit 28 and bits 29..30
// are valid only together with the volume flag; bit 31 is the ASTC HDR-profile
// selector above (rejected on non-ASTC/odd-format descriptors).
constexpr uint32_t TEXTURE_FLAG_VALID = 0xffffffffu;
// Maximum mip count for a 4096-wide base level (log2(4096)+1).
constexpr uint32_t TEXTURE_MAX_MIPS = 13;

// Address modes in the descriptor (TEXTURE_ADDRESS_U/V).  MIRROR_CLAMP_TO_EDGE
// wraps the coordinate as |x| followed by a clamp to [0,1], matching Vulkan
// VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE (mirror once about 0, then edge
// clamp).  U and V are 32-bit fields and directly carry mode 0..4.
constexpr uint32_t TEXTURE_ADDRESS_CLAMP = 0;
constexpr uint32_t TEXTURE_ADDRESS_REPEAT = 1;
constexpr uint32_t TEXTURE_ADDRESS_MIRROR = 2;
constexpr uint32_t TEXTURE_ADDRESS_BORDER = 3;
constexpr uint32_t TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE = 4;
// W uses a 2-bit field at FLAGS bits 29..30 for modes 0..3.  Mode 4 is encoded
// on volume descriptors as FLAGS bits 31:29 = 110 (bit 31 plus W field 2):
// bit 31 is otherwise the ASTC HDR-profile selector (rejected on volumes), so
// this reserved combination is unambiguous.  Volume descriptors with bit 31
// set and any other W field value remain reserved and must fault loudly.
constexpr uint32_t TEXTURE_ADDRESS_W_MIRROR_CLAMP_FLAGS =
    TEXTURE_FLAG_ASTC_HDR | (TEXTURE_ADDRESS_MIRROR
                             << TEXTURE_ADDRESS_W_SHIFT);

// Exact array-layer coordinate conversion shared by the RefBackend, the
// Python emulator, the RTL TMU and the TMU testbench: round-to-nearest with
// ties toward +infinity, implemented with the same integer bit contract as the
// sampler's Q16.16 coordinate conversion:
//   layer = floor(x + 0.5)
// NaN and infinities are invalid; |x| >= 128 is out of the bounded layer range.
// Returns false when the rounded layer is outside [0, layer_count).
inline bool texture_layer_from_f32(uint32_t bits, uint32_t layer_count,
                                   uint32_t* layer) {
    const uint32_t sign = bits >> 31;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t frac = bits & 0x7fffffu;
    if (exp == 0xffu || exp >= 134u) return false;
    const uint64_t mant = exp == 0 ? frac : (0x800000ull | frac);
    const uint32_t sh = exp == 0 ? 133u : (134u - exp);
    uint64_t abs_floor = 0;
    bool discarded = false;
    if (sh >= 80u) {
        discarded = mant != 0;
    } else {
        abs_floor = mant >> sh;
        discarded = (mant & ((1ull << sh) - 1ull)) != 0;
    }
    const int64_t q = sign
        ? -static_cast<int64_t>(abs_floor + (discarded ? 1ull : 0ull))
        : static_cast<int64_t>(abs_floor);
    const int64_t rounded = q + 32768;
    const int64_t l = rounded >= 0 ? (rounded >> 16)
                                   : -(((-rounded) + 65535) >> 16);
    if (l < 0 || l >= static_cast<int64_t>(layer_count)) return false;
    *layer = static_cast<uint32_t>(l);
    return true;
}

// G6.6k exact cube direction contract shared by the RefBackend, the Python
// emulator, the RTL TMU and the TMU testbench.  Each F32 direction component
// is converted to an unsigned Q22.16-ish magnitude with the same integer
// contract as the sampler's derivative magnitude (floor(min(|x|, 64) * 65536),
// NaN -> 0, infinity -> 64.0) and retains its sign bit.  The major axis is
// selected by the unsigned magnitudes with ties ordered X, then Y, then Z; the
// two minor components are signed two's-complement sc/tc values per the public
// Vulkan/GLSL cube face table:
//   +X: face 0, sc=-z, tc=-y      -X: face 1, sc=+z, tc=-y
//   +Y: face 2, sc=+x, tc=+z      -Y: face 3, sc=+x, tc=-z
//   +Z: face 4, sc=+x, tc=-y      -Z: face 5, sc=-x, tc=-y
// The returned S/T coordinates are Q16.16 in [0, 65536]:
//   sQ = floor(((ma + sc_fixed) * 32768) / ma)
//   tQ = floor(((ma + tc_fixed) * 32768) / ma)
// where ma = |major component| in the fixed-point domain and sc_fixed/tc_fixed
// are the signed minor components.  A zero direction (all three magnitudes 0,
// including NaN components) is invalid and returns false; callers fault code 3.
struct TextureCubeCoord {
    uint32_t face = 0;
    uint32_t s_q16 = 0;
    uint32_t t_q16 = 0;
};

inline uint32_t texture_dir_magnitude(uint32_t bits) {
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t frac = bits & 0x7fffffu;
    if (exp == 0xffu) return frac == 0 ? 0x400000u : 0u;
    const uint64_t mant = exp == 0 ? frac : (0x800000ull | frac);
    const int shift = exp == 0 ? -133 : static_cast<int>(exp) - 134;
    if (shift >= 0) {
        if (shift > 22) return 0x400000u;
        const uint64_t val = mant << shift;
        return val > 0x400000ull ? 0x400000u : static_cast<uint32_t>(val);
    }
    uint32_t rs = static_cast<uint32_t>(-shift);
    if (rs > 63u) rs = 63u;
    const uint64_t val = mant >> rs;
    return val > 0x400000ull ? 0x400000u : static_cast<uint32_t>(val);
}

inline bool texture_cube_map(uint32_t xb, uint32_t yb, uint32_t zb,
                             TextureCubeCoord* out) {
    const uint32_t mx = texture_dir_magnitude(xb);
    const uint32_t my = texture_dir_magnitude(yb);
    const uint32_t mz = texture_dir_magnitude(zb);
    if ((mx | my | mz) == 0) return false;
    const bool nx = (xb >> 31) != 0;
    const bool ny = (yb >> 31) != 0;
    const bool nz = (zb >> 31) != 0;
    const bool major_x = mx >= my && mx >= mz;
    const bool major_y = !major_x && my >= mz;
    uint32_t ma = 0, sc_mag = 0, tc_mag = 0;
    bool sc_neg = false, tc_neg = false;
    if (major_x) {
        ma = mx;
        out->face = nx ? 1u : 0u;
        sc_mag = mz;
        sc_neg = nz ^ !nx;  // +X: sc=-z; -X: sc=+z
        tc_mag = my;
        tc_neg = ny ^ true;  // tc=-y on both X faces
    } else if (major_y) {
        ma = my;
        out->face = ny ? 3u : 2u;
        sc_mag = mx;
        sc_neg = nx;         // sc=+x on both Y faces
        tc_mag = mz;
        tc_neg = nz ^ ny;    // +Y: tc=+z; -Y: tc=-z
    } else {
        ma = mz;
        out->face = nz ? 5u : 4u;
        sc_mag = mx;
        sc_neg = nx ^ nz;    // +Z: sc=+x; -Z: sc=-x
        tc_mag = my;
        tc_neg = !ny;        // tc=-y on both Z faces
    }
    auto axis_q16 = [&](uint32_t mag, bool neg) -> uint32_t {
        const uint64_t signed_sc = neg ? -static_cast<int64_t>(mag)
                                       : static_cast<int64_t>(mag);
        const uint64_t num =
            static_cast<uint64_t>(static_cast<int64_t>(ma) + signed_sc) << 15;
        return static_cast<uint32_t>(num / ma);
    };
    out->s_q16 = axis_q16(sc_mag, sc_neg);
    out->t_q16 = axis_q16(tc_mag, tc_neg);
    return true;
}

// G6.6n exact seamless cube tap mapping shared by the RefBackend, Python
// emulator, RTL TMU and TMU testbench.  A face-local integer tap `(x, y)` on
// face `face` (0..5 in +X,-X,+Y,-Y,+Z,-Z order) is mapped to a texel on the
// same cube when it falls outside the square face (`x<0`, `x>=size`, `y<0` or
// `y>=size`).  The target face is an adjacent face at that edge/corner and the
// coordinate is flipped/rotated to preserve cube-surface continuity.  Corner
// taps cross the X edge first, then the remaining out-of-range edge, which is
// deterministic and matches the RTL table.  The cube-array layer base is the
// caller's responsibility: only the face offset changes, so a tap never
// crosses to a different cube array layer.
struct TextureCubeTap {
    uint32_t face = 0;
    uint32_t x = 0;
    uint32_t y = 0;
};

inline TextureCubeTap texture_cube_seamless_tap(uint32_t face, int64_t x,
                                                int64_t y, uint32_t size) {
    const int64_t n = static_cast<int64_t>(size);
    const int64_t m = n - 1;
    uint32_t f = face;
    int64_t cx = x, cy = y;
    for (int iter = 0; iter < 6; ++iter) {
        if (cx >= 0 && cx < n && cy >= 0 && cy < n) break;
        uint32_t nf = f;
        int64_t nx = cx, ny = cy;
        const int side = (cx < 0) ? 0 : (cx >= n) ? 1 : (cy < 0) ? 2 : 3;
        if (f == 0) {
            if (side == 0) { nf = 4; nx = m; ny = cy; }
            else if (side == 1) { nf = 5; nx = 0; ny = cy; }
            else if (side == 2) { nf = 2; nx = m; ny = m - cx; }
            else { nf = 3; nx = m; ny = cx; }
        } else if (f == 1) {
            if (side == 0) { nf = 5; nx = m; ny = cy; }
            else if (side == 1) { nf = 4; nx = 0; ny = cy; }
            else if (side == 2) { nf = 2; nx = 0; ny = cx; }
            else { nf = 3; nx = 0; ny = m - cx; }
        } else if (f == 2) {
            if (side == 0) { nf = 1; nx = cy; ny = 0; }
            else if (side == 1) { nf = 0; nx = m - cy; ny = 0; }
            else if (side == 2) { nf = 5; nx = m - cx; ny = 0; }
            else { nf = 4; nx = cx; ny = 0; }
        } else if (f == 3) {
            if (side == 0) { nf = 1; nx = m - cy; ny = m; }
            else if (side == 1) { nf = 0; nx = cy; ny = m; }
            else if (side == 2) { nf = 4; nx = cx; ny = m; }
            else { nf = 5; nx = m - cx; ny = m; }
        } else if (f == 4) {
            if (side == 0) { nf = 1; nx = m; ny = cy; }
            else if (side == 1) { nf = 0; nx = 0; ny = cy; }
            else if (side == 2) { nf = 2; nx = cx; ny = m; }
            else { nf = 3; nx = cx; ny = 0; }
        } else {
            if (side == 0) { nf = 0; nx = m; ny = cy; }
            else if (side == 1) { nf = 1; nx = 0; ny = cy; }
            else if (side == 2) { nf = 2; nx = m - cx; ny = 0; }
            else { nf = 3; nx = m - cx; ny = m; }
        }
        f = nf;
        cx = nx;
        cy = ny;
    }
    TextureCubeTap out;
    out.face = f;
    out.x = static_cast<uint32_t>(cx);
    out.y = static_cast<uint32_t>(cy);
    return out;
}

// Bounded cube TLD gather tap contract shared by the RefBackend, Python
// emulator, RTL TMU and TMU testbench.  Given the face-local Q16.16
// coordinates from texture_cube_map() and a tap selector in R/G/B/A order
// (0 = +Y, 1 = +X+Y, 2 = +X, 3 = base), return the face-local linear-gather
// footprint texel mapped seamlessly across cube faces:
//   x0 = floor((s_q16 * size - 32768) / 65536)
//   y0 = floor((t_q16 * size - 32768) / 65536)
// The returned face is relative to the cube (cube-array base is added by the
// caller).  Tap selectors outside 0..3 must be rejected loudly by the caller.
inline TextureCubeTap texture_cube_gather_tap(uint32_t face, uint32_t s_q16,
                                              uint32_t t_q16, uint32_t size,
                                              uint32_t tap) {
    auto floor_div = [](int64_t a, int64_t b) -> int64_t {
        int64_t q = a / b;
        const int64_t r = a % b;
        if (r != 0 && ((r < 0) != (b < 0))) --q;
        return q;
    };
    const int64_t sx = static_cast<int64_t>(s_q16) * size;
    const int64_t sy = static_cast<int64_t>(t_q16) * size;
    const int64_t x0 = floor_div(sx - 32768, 65536);
    const int64_t y0 = floor_div(sy - 32768, 65536);
    static const int32_t dx[4] = {0, 1, 1, 0};
    static const int32_t dy[4] = {1, 1, 0, 0};
    const uint32_t t = tap & 3u;
    return texture_cube_seamless_tap(face, x0 + dx[t], y0 + dy[t], size);
}

// VK_EXT_non_seamless_cube_map: face-local tap addressing shared by the
// RefBackend, Python emulator, RTL TMU and TMU testbench.  The selected face
// never changes; REPEAT wraps the integer tap within the face, CLAMP_TO_BORDER
// reports out-of-range taps through `border` (the index is clamped for a
// harmless fetch) and all other address modes clamp to the face edge.  This
// matches the bounded 2D tap contract (texture wrapping is transformed before
// tap selection; REPEAT and border are resolved per tap).
inline TextureCubeTap texture_cube_face_tap(uint32_t face, int64_t x,
                                            int64_t y, uint32_t size,
                                            uint32_t wrap_u, uint32_t wrap_v,
                                            bool* border) {
    auto idx = [size](int64_t v, uint32_t mode) -> uint32_t {
        if (mode == TEXTURE_ADDRESS_REPEAT) {
            v %= static_cast<int64_t>(size);
            if (v < 0) v += static_cast<int64_t>(size);
            return static_cast<uint32_t>(v);
        }
        if (v < 0) v = 0;
        if (static_cast<uint64_t>(v) >= size)
            v = static_cast<int64_t>(size) - 1;
        return static_cast<uint32_t>(v);
    };
    const bool out_u = x < 0 || static_cast<uint64_t>(x) >= size;
    const bool out_v = y < 0 || static_cast<uint64_t>(y) >= size;
    if (border)
        *border = (wrap_u == TEXTURE_ADDRESS_BORDER && out_u) ||
                  (wrap_v == TEXTURE_ADDRESS_BORDER && out_v);
    TextureCubeTap out;
    out.face = face;
    out.x = idx(x, wrap_u);
    out.y = idx(y, wrap_v);
    return out;
}

// Non-seamless cube gather tap: same linear-gather footprint origin as
// texture_cube_gather_tap() but resolved within the selected face with the
// caller's U/V address modes (VK_EXT_non_seamless_cube_map).
inline TextureCubeTap texture_cube_gather_tap_face(
    uint32_t face, uint32_t s_q16, uint32_t t_q16, uint32_t size, uint32_t tap,
    uint32_t wrap_u, uint32_t wrap_v, bool* border) {
    auto floor_div = [](int64_t a, int64_t b) -> int64_t {
        int64_t q = a / b;
        const int64_t r = a % b;
        if (r != 0 && ((r < 0) != (b < 0))) --q;
        return q;
    };
    const int64_t sx = static_cast<int64_t>(s_q16) * size;
    const int64_t sy = static_cast<int64_t>(t_q16) * size;
    const int64_t x0 = floor_div(sx - 32768, 65536);
    const int64_t y0 = floor_div(sy - 32768, 65536);
    static const int32_t dx[4] = {0, 1, 1, 0};
    static const int32_t dy[4] = {1, 1, 0, 0};
    const uint32_t t = tap & 3u;
    return texture_cube_face_tap(face, x0 + dx[t], y0 + dy[t], size, wrap_u,
                                 wrap_v, border);
}

// G6.6o exact bounded rotated elliptical anisotropy contract shared by the
// RefBackend, Python emulator, RTL TMU and TMU testbench.
//
// Signed scaled derivative components a,b,c,d (Q16.16 texels, saturated to
// +/-0x7fffffff) are
//   a = ddx_u * width,  b = ddx_v * height  (screen-X Jacobian column)
//   c = ddy_u * width,  d = ddy_v * height  (screen-Y Jacobian column)
// where the raw F32 derivatives use texture_dir_magnitude() (floor(min(|x|,
// 64)*65536), NaN -> 0, inf -> 64) and dim is the descriptor base width/height.
//
// Covariance (symmetric, Q16.16, saturated to [0,0x7fffffff] / signed
// [-0x7fffffff,+0x7fffffff]):
//   xx = ((a*a + c*c) >> 16)   yy = ((b*b + d*d) >> 16)
//   xy = floor((a*b + c*d) / 65536) (arithmetic right shift 16)
//   trace = xx + yy,  dx = |xx - yy|
//   qmul(u,v) = min((u*v) >> 16, 0x7fffffff)
//   discSq = min(qmul(dx,dx) + min(4*qmul(|xy|,|xy|), 0x7fffffff), 0x7fffffff)
//   disc   = min(isqrt(discSq << 16), 0xffffffff)
//   lambdaMax = min((trace + disc) >> 1, 0xffffffff)
//   lambdaMin = trace > disc ? min((trace - disc) >> 1, 0xffffffff) : 0
// Minor/major footprint lengths are isqrt(lambda << 16), saturated to
// 0xffffffff.  Taps: 1 when maxAniso <= 1 or lambdaMax == 0; maxAniso when
// lambdaMin == 0; else 8/4/2 when maxAniso permits and lambdaMax is at least
// 64/16/4 times lambdaMin; otherwise 1.
//
// Major-axis eigenvector: vx = lambdaMax - yy (clamped >= 0), vy = xy.  If
// both are zero the axis is +U (cos=65536, sin=0).  Otherwise with
// lenSq = min(qmul(vx,vx)+qmul(|vy|,|vy|), 0x7fffffff),
// vlen = min(isqrt(lenSq << 16), 0xffffffff), cos = min((vx<<16)/vlen,
// 65536), |sin| = min((|vy|<<16)/vlen, 65536) and sin = sign(vy)*|sin|.
//
// Ellipse tap s of N (0..N-1) in Q16.16 texels:
//   off = (2*s + 1 - N) * 32768   (centres spaced one texel across N texels)
//   du = floor(cos*off / 65536), dv = floor(sin*off / 65536)
// The minor footprint length is the implicit-LOD rho (same lod_from_rho).
// Fixed-LOD TEX/TXL taps (no derivatives) use U offsets
//   ((2*s + 1 - N) * 65536) / (2*N)
// which reproduces the historical +/-0.25 and +/-0.125/+/-0.375 patterns and
// extends them to odd sixteenths for N=8.  Non-anisotropic TEX.GRAD (maxAniso
// == 1) keeps the original L-infinity LOD and single-tap contract unchanged.
constexpr uint32_t TEXTURE_ANISO_CAP = 0x7fffffffu;

inline uint64_t texture_isqrt64(uint64_t x) {
    uint64_t res = 0;
    uint64_t bit = 1ull << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= res + bit) {
            x -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

inline int64_t texture_floor_shr(int64_t x, unsigned shift) {
    const int64_t mask = (1ll << shift) - 1ll;
    if (x >= 0) return x >> shift;
    return -(((-x) + mask) >> shift);
}

inline int64_t texture_floor_shr16(int64_t x) {
    return texture_floor_shr(x, 16);
}

inline int32_t texture_scaled_deriv_signed(uint32_t bits, uint32_t dim) {
    const uint32_t mag = texture_dir_magnitude(bits);
    const uint64_t p = static_cast<uint64_t>(mag) * dim;
    const uint64_t c = p > TEXTURE_ANISO_CAP ? TEXTURE_ANISO_CAP : p;
    const bool neg = ((bits >> 31) != 0) && (c != 0);
    return neg ? -static_cast<int32_t>(c) : static_cast<int32_t>(c);
}

struct TextureAnisoEllipse {
    uint32_t taps = 1;
    int32_t cos_q16 = 65536;
    int32_t sin_q16 = 0;
    uint32_t minor_len_q16 = 0;
    uint32_t major_len_q16 = 0;
};

inline TextureAnisoEllipse texture_aniso_ellipse(int32_t a, int32_t b,
                                                 int32_t c, int32_t d,
                                                 uint32_t max_aniso) {
    TextureAnisoEllipse e;
    const int64_t a64 = a, b64 = b, c64 = c, d64 = d;
    const int64_t xx_raw = a64 * a64 + c64 * c64;
    const int64_t yy_raw = b64 * b64 + d64 * d64;
    const int64_t xy_raw = a64 * b64 + c64 * d64;
    const uint32_t xx = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(xx_raw) >> 16,
                           TEXTURE_ANISO_CAP));
    const uint32_t yy = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(yy_raw) >> 16,
                           TEXTURE_ANISO_CAP));
    const int64_t xy_sh = texture_floor_shr16(xy_raw);
    const int32_t xy = static_cast<int32_t>(
        std::max<int64_t>(-static_cast<int64_t>(TEXTURE_ANISO_CAP),
                          std::min<int64_t>(
                              static_cast<int64_t>(TEXTURE_ANISO_CAP),
                              xy_sh)));
    const uint64_t trace = static_cast<uint64_t>(xx) + yy;
    const uint32_t dx = xx >= yy ? xx - yy : yy - xx;
    auto qmul_cap = [](uint64_t u, uint64_t v) -> uint64_t {
        return std::min<uint64_t>((u * v) >> 16, TEXTURE_ANISO_CAP);
    };
    const uint64_t qdx = qmul_cap(dx, dx);
    const uint64_t axy = xy < 0 ? static_cast<uint64_t>(-xy)
                                : static_cast<uint64_t>(xy);
    const uint64_t qxy = qmul_cap(axy, axy);
    const uint64_t term2 = std::min<uint64_t>(qxy * 4, TEXTURE_ANISO_CAP);
    const uint64_t disc_sq =
        std::min<uint64_t>(qdx + term2, TEXTURE_ANISO_CAP);
    const uint64_t disc = std::min<uint64_t>(
        texture_isqrt64(disc_sq << 16), 0xffffffffull);
    const uint64_t lam_max = std::min<uint64_t>((trace + disc) >> 1,
                                                0xffffffffull);
    const uint64_t lam_min =
        trace > disc
            ? std::min<uint64_t>((trace - disc) >> 1, 0xffffffffull)
            : 0ull;
    e.major_len_q16 = static_cast<uint32_t>(
        std::min<uint64_t>(texture_isqrt64(lam_max << 16), 0xffffffffull));
    e.minor_len_q16 = static_cast<uint32_t>(
        std::min<uint64_t>(texture_isqrt64(lam_min << 16), 0xffffffffull));
    if (max_aniso <= 1 || lam_max == 0) {
        e.taps = 1;
    } else if (lam_min == 0) {
        e.taps = max_aniso;
    } else if (max_aniso >= 8 && lam_max >= 64ull * lam_min) {
        e.taps = 8;
    } else if (max_aniso >= 4 && lam_max >= 16ull * lam_min) {
        e.taps = 4;
    } else if (max_aniso >= 2 && lam_max >= 4ull * lam_min) {
        e.taps = 2;
    } else {
        e.taps = 1;
    }
    const uint32_t vx = lam_max > yy
                            ? static_cast<uint32_t>(lam_max - yy)
                            : 0u;
    const int64_t vy = xy;
    if (vx == 0 && vy == 0) {
        e.cos_q16 = 65536;
        e.sin_q16 = 0;
        return e;
    }
    const uint64_t qvx = qmul_cap(vx, vx);
    const uint64_t avy = vy < 0 ? static_cast<uint64_t>(-vy)
                                : static_cast<uint64_t>(vy);
    const uint64_t qvy = qmul_cap(avy, avy);
    const uint64_t len_sq = std::min<uint64_t>(qvx + qvy, TEXTURE_ANISO_CAP);
    const uint64_t vlen = std::min<uint64_t>(
        texture_isqrt64(len_sq << 16), 0xffffffffull);
    if (vlen == 0) {
        e.cos_q16 = 65536;
        e.sin_q16 = 0;
        return e;
    }
    e.cos_q16 = static_cast<int32_t>(
        std::min<uint64_t>((static_cast<uint64_t>(vx) << 16) / vlen,
                           65536ull));
    const int32_t sin_abs = static_cast<int32_t>(
        std::min<uint64_t>((avy << 16) / vlen, 65536ull));
    e.sin_q16 = vy < 0 ? -sin_abs : sin_abs;
    return e;
}

inline int32_t texture_aniso_ellipse_offset(uint32_t taps, uint32_t idx) {
    if (taps <= 1) return 0;
    return static_cast<int32_t>(
        (2 * static_cast<int64_t>(idx) + 1 - static_cast<int64_t>(taps)) *
        32768ll);
}

// G6.6p bounded 3D/volume footprint contract shared by the RefBackend,
// Python emulator, RTL TMU and TMU testbench.  The in-plane U/V covariance and
// major eigenvector reuse texture_aniso_ellipse(); W uses the signed scaled
// components e = ddx_w*depth and f = ddy_w*depth (same saturation/cap as the
// U/V components).  The W footprint length is wLen = max(|e|,|f|).  Its tap
// tier is 1 when maxAniso <= 1 or wLen == 0, maxAniso when the in-plane minor
// length is zero, else 8/4/2 when capped and wLen is at least 8/4/2 times the
// in-plane minor length.  A bounded total sub-sample budget of 4 for linear
// filtering (each 3D sample is 8 raw fetches = 4 bilinear x 2 W slices, so at
// most 32 raw fetches) or 8 for nearest filtering (one raw fetch per sample)
// limits the product uvTaps*wTaps: wTaps is clipped to the budget first and
// uvTaps is clipped to max(1, budget/wTaps).  W samples use the same centred
// offsets (2*s+1-wTaps)*32768 Q16.16 texels as the in-plane ellipse; UV taps
// use the rotated ellipse offsets for uvTaps.  The implicit-LOD minor length
// is min(uvMinorLen, wLen) when wLen != 0, else uvMinorLen.  Non-gradient
// fixed-axis filtering uses uvTaps = min(maxAniso, budget), wTaps = 1, no
// ellipse rotation and wLen = 0.
struct TextureAnisoVolume {
    uint32_t uv_taps = 1;
    uint32_t w_taps = 1;
    uint32_t subsamples = 1;
    int32_t cos_q16 = 65536;
    int32_t sin_q16 = 0;
    uint32_t minor_len_q16 = 0;
    uint32_t major_len_q16 = 0;
    uint32_t w_len_q16 = 0;
};

inline uint32_t texture_aniso_budget(uint32_t linear_filter) {
    return linear_filter ? 4u : 8u;
}

inline TextureAnisoVolume texture_aniso_volume_fixed(uint32_t max_aniso,
                                                      uint32_t budget) {
    TextureAnisoVolume v;
    uint32_t b = budget < 1u ? 1u : (budget > 8u ? 8u : budget);
    uint32_t uv = max_aniso < 1u ? 1u : max_aniso;
    if (uv > b) uv = b;
    v.uv_taps = uv;
    v.w_taps = 1;
    v.subsamples = uv;
    return v;
}

inline TextureAnisoVolume texture_aniso_volume(int32_t a, int32_t b,
                                                int32_t c, int32_t d,
                                                int32_t e, int32_t f,
                                                uint32_t max_aniso,
                                                uint32_t budget) {
    TextureAnisoVolume v;
    if (max_aniso <= 1u) {
        v.uv_taps = 1;
        v.w_taps = 1;
        v.subsamples = 1;
        return v;
    }
    const TextureAnisoEllipse ep = texture_aniso_ellipse(a, b, c, d,
                                                          max_aniso);
    v.cos_q16 = ep.cos_q16;
    v.sin_q16 = ep.sin_q16;
    v.major_len_q16 = ep.major_len_q16;
    const uint64_t ae = e < 0 ? static_cast<uint64_t>(-static_cast<int64_t>(e))
                              : static_cast<uint64_t>(e);
    const uint64_t af = f < 0 ? static_cast<uint64_t>(-static_cast<int64_t>(f))
                              : static_cast<uint64_t>(f);
    const uint64_t wlen64 = std::min<uint64_t>(
        ae > af ? ae : af, TEXTURE_ANISO_CAP);
    const uint32_t wlen = static_cast<uint32_t>(wlen64);
    v.w_len_q16 = wlen;
    uint32_t wt = 1;
    if (wlen != 0) {
        if (ep.minor_len_q16 == 0) {
            wt = max_aniso;
        } else if (max_aniso >= 8u &&
                   wlen64 >= 8ull * ep.minor_len_q16) {
            wt = 8;
        } else if (max_aniso >= 4u &&
                   wlen64 >= 4ull * ep.minor_len_q16) {
            wt = 4;
        } else if (max_aniso >= 2u &&
                   wlen64 >= 2ull * ep.minor_len_q16) {
            wt = 2;
        }
    }
    uint32_t bud = budget < 1u ? 1u : (budget > 8u ? 8u : budget);
    if (wt > bud) wt = bud;
    uint32_t max_uv = bud / wt;
    if (max_uv == 0) {
        wt = bud;
        max_uv = 1;
    }
    uint32_t uv = ep.taps;
    if (uv > max_uv) uv = max_uv;
    if (uv < 1u) uv = 1u;
    v.uv_taps = uv;
    v.w_taps = wt;
    v.subsamples = uv * wt;
    v.minor_len_q16 = wlen != 0
                          ? std::min<uint32_t>(ep.minor_len_q16, wlen)
                          : ep.minor_len_q16;
    return v;
}

inline int32_t texture_aniso_fixed_offset(uint32_t taps, uint32_t idx) {
    if (taps <= 1) return 0;
    return static_cast<int32_t>(
        ((2 * static_cast<int64_t>(idx) + 1 - static_cast<int64_t>(taps)) *
         65536ll) /
        (2 * static_cast<int64_t>(taps)));
}

inline void texture_aniso_rotate(int32_t cos_q16, int32_t sin_q16,
                                 int32_t off_q16, int32_t* du, int32_t* dv) {
    *du = static_cast<int32_t>(
        texture_floor_shr16(static_cast<int64_t>(cos_q16) * off_q16));
    *dv = static_cast<int32_t>(
        texture_floor_shr16(static_cast<int64_t>(sin_q16) * off_q16));
}

// Byte offset of mip level `level` when the descriptor uses a packed ladder
// (TEXTURE_MIP_STRIDE == 0).  Level 0 occupies TEXTURE_ROW_PITCH * height;
// subsequent levels are tightly packed at (width >> i) * 4 bytes per row.
// This is the layout the ICD produces for a mipmapped image.
inline uint64_t texture_mip_offset(uint32_t width, uint32_t height,
                                   uint32_t row_pitch, uint32_t level) {
    uint64_t off = 0;
    for (uint32_t i = 0; i < level; ++i) {
        const uint32_t w = width >> i ? width >> i : 1;
        const uint32_t h = height >> i ? height >> i : 1;
        const uint32_t pitch = i == 0 ? row_pitch : w * 4;
        off += static_cast<uint64_t>(pitch) * h;
    }
    return off;
}

// Block-compressed mip offset: level 0 uses the descriptor row pitch (bytes
// per block row); every level packs ceil(w/block_w) blocks per line and
// ceil(h/block_h) block rows.  `block_bytes` is 8 (BC1/BC4) or 16
// (BC2/BC3/BC5/ASTC); ASTC block_w/block_h are 4/6/8.
inline uint64_t texture_mip_offset_compressed(uint32_t width, uint32_t height,
                                               uint32_t row_pitch,
                                               uint32_t block_w,
                                               uint32_t block_h,
                                               uint32_t block_bytes,
                                               uint32_t level) {
    uint64_t off = 0;
    for (uint32_t i = 0; i < level; ++i) {
        const uint32_t w = width >> i ? width >> i : 1;
        const uint32_t h = height >> i ? height >> i : 1;
        const uint32_t blocks_x = (w + block_w - 1) / block_w;
        const uint32_t pitch =
            i == 0 ? row_pitch : blocks_x * block_bytes;
        off += static_cast<uint64_t>(pitch) *
               ((h + block_h - 1) / block_h);
    }
    return off;
}

inline uint64_t texture_mip_offset_bc(uint32_t width, uint32_t height,
                                      uint32_t row_pitch,
                                      uint32_t block_bytes, uint32_t level) {
    return texture_mip_offset_compressed(width, height, row_pitch, 4, 4,
                                         block_bytes, level);
}

// Descriptor offset for the sampled-image binding at descriptor-table slot
// `const_bank_offset` (the value returned in CompileResult::bindings).
inline uint32_t texture_descriptor_offset(uint32_t const_bank_offset) {
    const uint32_t slot =
        (const_bank_offset - DESCRIPTOR_TABLE) / DESCRIPTOR_SLOT_BYTES;
    return TEXTURE_DESCRIPTOR_TABLE + slot * TEXTURE_DESCRIPTOR_BYTES;
}

// Storage-image descriptor (VK_DESCRIPTOR_TYPE_STORAGE_IMAGE), filled by the
// ICD from a linear RGBA8_UNORM, R32_UINT, R32_SINT or RGBA16F image.  Storage
// images are read/written by ordinary LDG/STG/ATOM in the AISA memory path;
// the compiler materialises base + y*rowPitch + x*texelBytes from these
// fields, so no new instruction class is needed and both the RefBackend and
// the RTL SimBackend execute them.  Texels are 4 bytes except RGBA16F (8
// bytes); rowPitch is always in bytes and matches width * texelBytes.
// Layout, indexed by descriptor-table slot like the TEX descriptor:
//   STORAGE_IMAGE_DESCRIPTOR_TABLE + slot * STORAGE_IMAGE_DESCRIPTOR_BYTES
constexpr uint32_t STORAGE_IMAGE_DESCRIPTOR_TABLE = 0x1000;
constexpr uint32_t STORAGE_IMAGE_DESCRIPTOR_BYTES = 32;
constexpr uint32_t STORAGE_IMAGE_DESCRIPTOR_MAX = DESCRIPTOR_MAX_SLOTS;
constexpr uint32_t STORAGE_IMAGE_BASE = 0x00;       // u64 device address
constexpr uint32_t STORAGE_IMAGE_WIDTH = 0x08;      // u32
constexpr uint32_t STORAGE_IMAGE_HEIGHT = 0x0c;     // u32
constexpr uint32_t STORAGE_IMAGE_ROW_PITCH = 0x10;  // u32 bytes/row (mip 0)
constexpr uint32_t STORAGE_IMAGE_FORMAT = 0x14;     // u32 see FORMAT_* below
// u32 flags: bit 29 selects R/B byte-swap alias access for a mutable-format
// BGRA8/RGBA8 storage image view; the compiler wraps 4-byte storage
// loads/stores with the byte permute when set.  Bits 0..28 carry compact
// texel-buffer format metadata for uniform/storage texel descriptors (see
// texel_format_meta); bits 30..31 remain reserved (must be zero).
constexpr uint32_t STORAGE_IMAGE_FLAGS = 0x18;
constexpr uint32_t STORAGE_IMAGE_FLAG_RB_SWAP = 1u << 29;
// The 8-byte word at 0x18..0x1f carries flags in its low 32 bits and the
// bounded 3D storage-image depth in its upper 32 bits (0 for 1D/2D).
constexpr uint32_t STORAGE_IMAGE_DEPTH = 0x1c;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA8_UNORM = 0;
// Formats the storage-image path deliberately rejects: RGBA32F and the
// remaining matrix stay encoded as unsupported format IDs.
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA32F = 1;
// S6.1: RGBA8_UINT/RGBA8_SINT 8-bit integer component formats (load/store
// only, no image atomics).  Dimension-1 format ID 2 is added to the layout.
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA8_UINT = 2;
constexpr uint32_t STORAGE_IMAGE_FORMAT_R32_UINT = 3;
// G5.xc: signed 32-bit integer load/store and packed IEEE binary16 RGBA
// load/store.  S6.1 adds signed R32_SINT image atomics; descriptor IDs 4..6
// extend the existing 32-byte descriptor without changing its layout.
constexpr uint32_t STORAGE_IMAGE_FORMAT_R32_SINT = 4;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA16F = 5;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA8_SINT = 6;
// Batch-14 format matrix: raw 32-bit float and packed 16-bit signed/unsigned
// integer storage images.  Descriptor IDs 7..9 extend the existing 32-byte
// descriptor without changing its layout.
constexpr uint32_t STORAGE_IMAGE_FORMAT_R32_SFLOAT = 7;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA16_UINT = 8;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA16_SINT = 9;
// Batch-15 residual R2: scalar/packed 8/16-bit storage formats.  IDs 10..17
// extend the same 32-byte descriptor without changing its layout.
constexpr uint32_t STORAGE_IMAGE_FORMAT_R8_UINT = 10;
constexpr uint32_t STORAGE_IMAGE_FORMAT_R8_SINT = 11;
constexpr uint32_t STORAGE_IMAGE_FORMAT_R16_UINT = 12;
constexpr uint32_t STORAGE_IMAGE_FORMAT_R16_SINT = 13;
constexpr uint32_t STORAGE_IMAGE_FORMAT_R16_SFLOAT = 14;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG16_UINT = 15;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG16_SINT = 16;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG16_SFLOAT = 17;
// Mandatory Vulkan 1.1 colour storage-image formats.
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA8_SNORM = 18;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG32_UINT = 19;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG32_SINT = 20;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG32_SFLOAT = 21;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA32_UINT = 22;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA32_SINT = 23;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RGBA32_SFLOAT = 24;
// Mandatory Vulkan 1.1 uniform texel buffer formats not covered by the
// storage-image ids above.  A8B8G8R8_PACK32 shares the RGBA8 ids because its
// little-endian memory layout is identical; B8G8R8A8_UNORM has its own id
// because buffer-view memory is native B,G,R,A byte order.
constexpr uint32_t STORAGE_IMAGE_FORMAT_R8_UNORM = 25;
constexpr uint32_t STORAGE_IMAGE_FORMAT_R8_SNORM = 26;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG8_UNORM = 27;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG8_SNORM = 28;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG8_UINT = 29;
constexpr uint32_t STORAGE_IMAGE_FORMAT_RG8_SINT = 30;
constexpr uint32_t STORAGE_IMAGE_FORMAT_A2B10G10R10_UNORM = 31;
constexpr uint32_t STORAGE_IMAGE_FORMAT_A2B10G10R10_UINT = 32;
constexpr uint32_t STORAGE_IMAGE_FORMAT_B10G11R11_UFLOAT = 33;
constexpr uint32_t STORAGE_IMAGE_FORMAT_BGRA8_UNORM = 34;

// Descriptor offset for the storage-image binding at descriptor-table slot
// `const_bank_offset` (the value returned in CompileResult::bindings).
inline uint32_t storage_image_descriptor_offset(uint32_t const_bank_offset) {
    const uint32_t slot =
        (const_bank_offset - DESCRIPTOR_TABLE) / DESCRIPTOR_SLOT_BYTES;
    return STORAGE_IMAGE_DESCRIPTOR_TABLE +
           slot * STORAGE_IMAGE_DESCRIPTOR_BYTES;
}
}  // namespace abi

enum class FaultCode : uint32_t {
    None = 0,
    IllegalInstruction = 1,
    MisalignedAccess = 2,
    PageFault = 3,
    DivergentBranch = 4,
    BarrierDeadlock = 5,
    Trap = 6,
    WatchdogTimeout = 7,
    ProtectedMemory = 8,
};

const char* fault_name(FaultCode code);

struct Fault {
    FaultCode code = FaultCode::None;
    uint32_t pc = 0;
    uint32_t workgroup = 0;
    uint32_t warp = 0;
    uint32_t lane = 0;
    uint32_t instruction = 0;
    std::string message;

    bool ok() const { return code == FaultCode::None; }
};

struct DispatchResult {
    bool ok = true;
    uint64_t instructions = 0;  // RefBackend: instructions retired
    uint64_t cycles = 0;        // SimBackend: RTL cycles for the GridLaunch
    uint32_t workgroups = 0;
    // Graphics jobs only: fragments produced by the RTL rasterizer and
    // fragments that survived the RTL ROP depth test.
    uint64_t fragments = 0;
    uint64_t passed = 0;
    // G6.3 early-Z pass counters (fragments tested/rejected/shaded and cycles).
    uint64_t ez_tested = 0;
    uint64_t ez_rejected = 0;
    uint64_t ez_shaded = 0;
    uint64_t ez_cycles = 0;
    uint64_t ez_hz_tiles = 0;
    uint64_t ez_hz_tiles_rejected = 0;
    uint64_t ez_hz_frags_skipped = 0;
    uint64_t ez_hz_cycles = 0;
    // G6.3c multi-level Hi-Z pyramid counters (16x16 L1 and 32x32 L2 levels).
    uint64_t ez_hz_l1_tiles = 0;
    uint64_t ez_hz_l1_tiles_rejected = 0;
    uint64_t ez_hz_l2_tiles = 0;
    uint64_t ez_hz_l2_tiles_rejected = 0;
    uint64_t ez_hz_levels = 0;
    Fault fault;

    static DispatchResult success(uint64_t instructions, uint32_t workgroups);
    static DispatchResult failure(const Fault& fault);
};

// ---------------------------------------------------------------------------
// RTL graphics jobs
// ---------------------------------------------------------------------------

// RTL multiViewport slot parameters (fixed point 16.16 for viewports and
// int32 framebuffer coordinates for scissors). The PrimitiveAssembler reads
// the per-viewport table from device memory and appends a per-triangle
// scissor line so the Rasterizer applies the selected slot's scissor.
struct RtlViewportSlot {
    int32_t x = 0;         // 16.16
    int32_t y = 0;         // 16.16
    int32_t width = 0;     // 16.16
    int32_t height = 0;    // 16.16
    int32_t depth_min = 0; // 16.16
    int32_t depth_max = 0; // 16.16
};

struct RtlScissorSlot {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

// One RTL rasterizer job.  `vertex_base` points at `triangle_count` packed
// 128-byte triangle records (three 32-byte vertex records: 16.16 screen x/y,
// 24-bit depth from v0, 16.16 invw, RGBA8 colour); the rasterizer writes one
// 64-byte fragment record per covered pixel at `fragment_base` and a u32
// fragment count at `count_addr`.  This is the A20 rasterizer ABI shared with
// tests/graphics/run_triangle.py.
struct RasterJob {
    uint64_t vertex_base = 0;
    uint32_t triangle_count = 0;
    uint64_t fragment_base = 0;
    uint64_t count_addr = 0;
    uint32_t width = 0;
    uint32_t height = 0;

    // G6.2 scissor rectangle in framebuffer coordinates (VkRect2D): a signed
    // offset and a non-negative extent, applied by the RTL rasterizer.
    int32_t scissor_x = 0;
    int32_t scissor_y = 0;
    uint32_t scissor_w = 0xFFFFFFFFu;  // full viewport until overridden
    uint32_t scissor_h = 0xFFFFFFFFu;

    // G6.1 primitive assembly: when `assemble` is set the RTL first runs the
    // PrimitiveAssembler over `vertex_count` clip-space vertex-shader records
    // (stride `in_stride`) at `vertex_base`, writing packed triangle records
    // to `triangle_base`, the generated count to `triangle_count_addr`, and
    // transformed original vertices to `tv_base`. `triangle_count` is ignored
    // on input in that mode; the rasterizer then runs over `triangle_base`.
    bool assemble = false;
    uint64_t triangle_base = 0;
    uint64_t triangle_count_addr = 0;
    uint64_t tv_base = 0;
    uint32_t vertex_count = 0;
    uint32_t in_stride = 0;
    int32_t viewport_x = 0;       // 16.16
    int32_t viewport_y = 0;       // 16.16
    int32_t viewport_w = 0;       // 16.16
    int32_t viewport_h = 0;       // 16.16
    int32_t depth_min = 0;        // 16.16
    int32_t depth_max = 0;        // 16.16
    // Core multiViewport + vertex BuiltIn ViewportIndex. When
    // `viewport_index_offset` is non-zero the vertex output record carries a
    // signed 32-bit viewport index at that byte offset; the assembler selects
    // the provoking vertex's index, discards out-of-range primitives, reads
    // the viewport/scissor parameters from the 64-byte-aligned table at
    // `viewports`/`scissors` (encoded by SimBackend into the simulator image),
    // and appends a trailing 64-byte per-triangle scissor line. The Rasterizer
    // consumes that line when `per_triangle_scissor` is set.
    uint32_t viewport_index_offset = 0;
    uint32_t viewport_count = 0;
    bool per_triangle_scissor = false;
    std::vector<RtlViewportSlot> viewports;
    std::vector<RtlScissorSlot> scissors;
    bool cull_front = false;
    bool cull_back = false;
    bool front_ccw = false;
    bool provoking_last = true;
    uint32_t guard = 2;
    uint32_t payload_offset = 0;

    // G6.2 perspective-correct varying interpolation: when `attr_offset` is
    // non-zero the assembler reads a 16-byte float attribute block from every
    // vertex-shader output record at that byte offset, converts it to four
    // signed Q8.24 words and the rasterizer interpolates it (plus 1/w). The fragment
    // record then carries interpolated 1/w in word 5 and the four attributes
    // in words 8..11. Zero keeps the legacy flat-only ABI.
    uint32_t attr_offset = 0;
    // G6.2 second varying block and G6.2e third/fourth blocks. Non-zero
    // `attr2_offset` selects the 192-byte triangle-record layout (blocks
    // 0/1); non-zero `attr3_offset` selects the 256-byte layout carrying
    // blocks 0..3 (four lines: base v0/v1/v2, block1, block2, block3+brief
    // flat/primitive trailer) and `attr4_offset` fills the fourth block.
    // The assembler faults on a missing/duplicate/unaligned predecessor.
    // `interp_mode` bit0/bit1 select screen-linear (noperspective)
    // interpolation for blocks 0/1; bits4/5 select noperspective for blocks
    // 2/3; bits2/3 and bits6/7 select averaged centroid interpolation for
    // blocks 0/1 and 2/3 (round-nearest Q16.16 average of the covered sample
    // positions; sample shading overrides centroid with the selected sample
    // position).
    uint32_t attr2_offset = 0;
    uint32_t attr3_offset = 0;
    uint32_t attr4_offset = 0;
    // StorageInputOutput16: bit i marks attribute block i (attr_offset,
    // attr2_offset, attr3_offset, attr4_offset) as four packed little-endian
    // binary16 components in the first 8 bytes of the vertex output slot
    // instead of four binary32 words.  The assembler decodes each binary16
    // component into the same signed Q8.24 interpolation representation; the
    // default zero keeps the 32-bit record layout/behavior unchanged.
    uint32_t attr16 = 0;
    uint32_t interp_mode = 0;
    // G6.2d/G6.5i: request ddx/ddy for the first two interpolated blocks.
    // The rasterizer appends a 64-byte derivative line with
    // ddx0/ddy0/ddx1/ddy1. At 1x it is byte offset 64; at 4x/8x MSAA it is
    // byte offset 128 after the MSAA side record. G6.2e keeps that line and
    // offset unchanged for 3/4 blocks and appends the block2/3 extension as
    // the final 64-byte line (so record sizes are 64/128/192/256 bytes).
    // The derivative uses the unqualified interpolation plane at the anchor
    // (pixel centre, or selected sample position under sample shading).
    bool derivatives = false;

    // G6.5: fixed-pattern sample count (1, 4 or 8). At 4x/8x the rasterizer
    // writes a 128-byte base fragment record: line 0 is the A20 record above
    // and line 1 carries the coverage mask (word 16, 4 or 8 bits) plus the N
    // 24-bit sample depths (words 17..20 at 4x, words 17..24 at 8x).  With
    // `derivatives` the derivative line follows the MSAA side line
    // (192-byte record for <=2 blocks); G6.2e appends the block2/3 extension
    // line last (128/192/256 bytes for 3/4-block jobs). Unsupported counts
    // are rejected by the backend.
    uint32_t samples = 1;
    // G6.5 sample-rate shading (4x/8x only): one fragment record per selected
    // covered sample, with sample-position depth/varyings and the sample
    // id/full coverage metadata in the side record.  `shaded_samples` is the
    // number of covered samples to shade per pixel (1..samples, 0 = all);
    // fractional values use the lowest N covered sample ids and replicate
    // their result to the remaining covered samples.
    bool sample_shading = false;
    uint32_t shaded_samples = 0;

    // G6.1b input assembly. `topology` follows the Vulkan primitive order:
    // 0 triangle list, 1 triangle strip, 2 triangle fan, 3 point list,
    // 4 line list, 5 line strip, 6 line list with adjacency, 7 line strip
    // with adjacency, 8 triangle list with adjacency, 9 triangle strip with
    // adjacency. Adjacency windows fetch 4/6 vertices for validation but
    // rasterize only the main line/triangle. `prim_count` is the host-derived
    // primitive count for the draw (vertex_count/3 or vertex_count-2 for a
    // non-indexed draw, and the index-count equivalent when indexed). When
    // `indexed` is set the
    // assembler reads UINT8/UINT16/UINT32 indices from `index_base` starting at
    // `index_first`, adds `vertex_offset`, and subtracts `vertex_base_index`
    // to address the staged vertex records (which the host fetched for the
    // effective index range [vertex_base_index, +vertex_count)).
    uint32_t topology = 0;
    // G6.11: primitive kind passed to the RTL rasterizer (0 triangle, 1 point,
    // 2 line), the point square side (16.16, 1.0..64.0, 1/16 granularity) and
    // the line width (16.16, 1.0..8.0, 1/16 granularity).
    uint32_t prim_kind = 0;
    uint32_t polygon_mode = 0;  // RTL polygonMode: 0 fill, 1 line, 2 point
    // Byte offset of gl_PointSize in the vertex-shader output record (0 =
    // absent). Non-zero makes the assembler append a 64-byte per-vertex
    // point-size line to every triangle record and the rasterizer consume it.
    uint32_t point_size_offset = 0;
    uint32_t point_size = 65536u;
    uint32_t line_width = 65536u;
    // User-defined ClipDistance/CullDistance vertex outputs: byte offsets
    // (16-byte aligned 32-byte blocks inside the vertex output record) and
    // active plane counts (0..8 each, combined <= 8).  Zero counts keep the
    // legacy PrimitiveAssembler path bit/cycle-identical.
    uint32_t clip_distance_offset = 0;
    uint32_t clip_distance_count = 0;
    uint32_t cull_distance_offset = 0;
    uint32_t cull_distance_count = 0;
    uint32_t prim_count = 0;
    bool indexed = false;
    uint64_t index_base = 0;
    uint32_t index_format = 0;  // 0 UINT16, 1 UINT32, 2 UINT8
    uint32_t index_first = 0;
    uint32_t index_count = 0;
    int32_t vertex_offset = 0;
    uint32_t vertex_base_index = 0;
    // G6.3b: clamp depth into [0,1] instead of clipping at the near/far
    // depth planes. The assembler skips clip planes 0/1 and the viewport
    // transform saturates z.
    bool depth_clamp = false;
    // VK_EXT_depth_clip_control negativeOneToOne: clip-space near plane is
    // z >= -w, far plane remains z <= w, and NDC z [-1,1] maps to viewport
    // depth [0,1] before minDepth/maxDepth.  Encoded in bit1 of the script
    // depth-clamp word and the existing ASM_DEPTH_CLAMP host register.
    bool negative_one_to_one = false;
    // Depth-bias slope: request the rasterizer to emit the triangle's
    // maximum viewport-depth slope m in fragment word 3 (instead of the
    // triangle index) so the ICD staging pass can apply the Vulkan slope
    // term in the attachment's raw depth units.
    bool depth_bias_slope = false;
    // G6.1c: primitive restart for indexed strips/fans. The assembler treats
    // the format's reset value as a segment boundary and emits only primitives
    // fully inside one segment; `prim_count` is already the post-restart count.
    bool primitive_restart = false;
    // G6.10 instancing: the RTL assembler iterates [0, instance_count) itself,
    // fetching instance i's vertex records at
    // vertex_base + i * instance_stride (bytes) and emitting each instance's
    // `prim_count` primitives in instance-major order. `vertex_count` is the
    // per-instance vertex record count. Zero means a no-op draw.
    uint32_t instance_count = 1;
    uint32_t instance_stride = 0;
    // Logical input-assembly vertex/index count for pipeline-statistics
    // IA_VERTICES accumulation in the RTL assembler (0 falls back to
    // index_count/vertex_count semantics in the caller).
    uint32_t input_count = 0;
    // Pipeline-statistics query result base/mask for the RTL assembler
    // hardware counter flush (0 disables).
    uint64_t pipeline_stats_addr = 0;
    uint32_t pipeline_stats_mask = 0;
    bool protected_operation = false;
};

// One RTL fragment-shader job.  The shader is launched like a compute grid
// (one invocation per fragment record); it reads its canonical fragment input
// from `in_base` (stride `in_stride`) and writes one vec4 colour to `out_base`
// (stride `out_stride`).  The AISA fragment ABI stores float colour; the ICD
// packs it into the RGBA8 word the RTL ROP consumes.
struct ShadeJob {
    Kernel fragment;              // compiled AISA fragment shader
    uint64_t in_base = 0;         // canonical fragment input staging
    uint32_t in_stride = 0;
    uint64_t out_base = 0;        // vec4 float colour target
    uint32_t out_stride = 0;
    uint32_t invocations = 0;     // padded to a whole number of blocks
    uint32_t block = 32;
    bool protected_operation = false;
};

// One RTL ROP job: depth test/write and the colour write mask over
// `width * height` u32 pixels, sourced from the 64-byte fragment records.
struct RopJob {
    uint64_t fragment_base = 0;   // 64-byte records read by the ROP
    uint64_t count_addr = 0;      // u32 counted by the ROP
    uint64_t color_base = 0;      // u32 RGBA8 pixels, row pitch = width * 4
    uint64_t depth_base = 0;      // u32 24-bit depth pixels
    uint32_t width = 0;
    uint32_t height = 0;
    bool depth_enable = false;    // read the depth buffer and test
    bool depth_write = false;     // write passing fragments' depth
    uint32_t depth_func = 0;      // 0 LESS .. 7 NOTEQUAL (G6.4)
    uint32_t write_mask = 0xF;    // bit0 R, bit1 G, bit2 B, bit3 A
    // G6.4 ROP v2 state. The defaults are the legacy RGBA8/D24/blend-none
    // subset used by the ICD graphics path.
    uint32_t color_format = 0;    // 0 RGBA8, 1 RGB10A2, 2 sRGB8A8, 3 RGBA16, 4 RGBA32F
    // 0 D24, 1 D24S8 packed, 2 D32 + u8 stencil, 3 D16_UNORM,
    // 4 X8_D24_UNORM_PACK32, 5 S8_UINT stencil-only (u8/pixel at stencil_base).
    uint32_t depth_format = 0;
    uint32_t blend_mode = 0;      // 0 none .. 8 one-minus-src-alpha
    bool stencil_enable = false;
    uint32_t stencil_func = 7;    // 0 NEVER .. 7 ALWAYS
    uint32_t stencil_ref = 0;
    uint32_t stencil_read_mask = 0xFF;
    uint32_t stencil_write_mask = 0xFF;
    uint32_t stencil_sfail = 0;
    uint32_t stencil_zfail = 0;
    uint32_t stencil_zpass = 0;
    uint64_t stencil_base = 0;    // u8/pixel (u8/sample at 4x/8x), used by D32
    uint32_t clear_mask = 0;      // bit0 colour, bit1 depth, bit2 stencil
    uint32_t clear_color0 = 0;      // legacy word 0 / RGBA32F R bits
    uint32_t clear_color1 = 0;      // legacy word 1 / RGBA32F B bits
    // RGBA32F raw IEEE-754 clear words completing the 128-bit colour:
    // {clear_color0_hi, clear_color0} = {G, R} and
    // {clear_color1_hi, clear_color1} = {A, B}. Legacy formats ignore them.
    uint32_t clear_color0_hi = 0;
    uint32_t clear_color1_hi = 0;
    uint32_t clear_depth = 0;
    uint32_t clear_stencil = 0;
    // G6.9 multiple render targets. `color_count` is 0..4; 0 is a
    // zero-colour depth/stencil-only job with no colour target or writes.
    // Target 0 uses the legacy color_base/color_format/blend_mode/write_mask
    // fields and targets 1..3 use the fields below. The ROP reads the fragment
    // stream once and writes every target from the same depth decision.
    uint32_t color_count = 1;
    uint64_t color_base1 = 0;
    uint64_t color_base2 = 0;
    uint64_t color_base3 = 0;
    uint32_t color_format1 = 0;
    uint32_t color_format2 = 0;
    uint32_t color_format3 = 0;
    uint32_t blend_mode1 = 0;
    uint32_t blend_mode2 = 0;
    uint32_t blend_mode3 = 0;
    // Default-profile extended blend/logic/dual-source words (the low-32
    // encoding documented on RopConfig.blendMode). Non-zero words mark the
    // extended path; legacy jobs leave all five fields zero so the RTL uses
    // the 4-bit blend_mode subset unchanged.
    uint32_t blend_ext0 = 0;
    uint32_t blend_ext1 = 0;
    uint32_t blend_ext2 = 0;
    uint32_t blend_ext3 = 0;
    uint32_t blend_const0 = 0;
    uint32_t blend_const1 = 0;
    uint32_t write_mask1 = 0xF;
    uint32_t write_mask2 = 0xF;
    uint32_t write_mask3 = 0xF;
    uint32_t clear_color0_1 = 0;
    uint32_t clear_color0_2 = 0;
    uint32_t clear_color0_3 = 0;
    // G6.5/G6.12 fixed-pattern MSAA. `samples` is 1, 4 or 8; at 4x/8x each
    // active colour target (1..4 RGBA8) and depth are N interleaved u32
    // samples per pixel and the ROP writes each target's exact average into
    // its own resolve base when `resolve_enable` is set.
    uint32_t samples = 1;
    uint32_t sample_mask = 0xF;
    uint64_t resolve_base = 0;
    uint64_t resolve_base1 = 0;
    uint64_t resolve_base2 = 0;
    uint64_t resolve_base3 = 0;
    bool resolve_enable = false;
    // G6.3/G6.3f: test-only pass. The ROP tests all eight depth compares
    // exactly and (with stencil enabled, and the stencil attachment invariant
    // across the pass) stencil, compacts surviving fragment records in place
    // and writes the survivor count to `count_addr`. The normal ROP job must
    // still run to write colour/depth/stencil (late-Z policy). NOTEQUAL with
    // same-draw depth writes is deferred by the ICD because earlier passing
    // writes can change later equality results.
    bool early_z = false;
    // G6.3b/G6.3f depth state. Bounds are raw attachment values and inclusive;
    // the bias is a signed integer offset in depth-storage units applied once
    // before the test/write. `hiz_enable` is only valid with `early_z` on the
    // 1x/4x/8x, no-clear, monotone-depth path (multi-level pyramid
    // 8x8/16x16/32x32 over every stored sample, with bounded per-tile masked
    // stencil min/max when stencil is enabled on an invariant D24S8/D32S8
    // state).
    bool depth_bounds_enable = false;
    uint32_t depth_bounds_min = 0;
    uint32_t depth_bounds_max = 0xFFFFFFFFu;
    int32_t depth_bias = 0;
    bool hiz_enable = false;
    // G6.9b occlusion query: device address of a little-endian u64 result
    // counter (0 = disabled). The final ROP job adds its passed-fragment (1x)
    // or passed-sample (4x/8x) count to the counter via a 64-bit RMW.
    uint64_t query_addr = 0;
    // G6.5 depth/stencil resolve extension: mode 0 none, 1 sample-zero,
    // 2 average (depth only), 3 min, 4 max. Outputs are separate 1x arrays:
    // raw u32 depth per pixel and u8 stencil per pixel.
    uint32_t resolve_depth_mode = 0;
    uint32_t resolve_stencil_mode = 0;
    uint64_t resolve_depth_base = 0;
    // G6.5h alpha-to-coverage/alpha-to-one: valid only on 4x/8x MSAA fragment
    // jobs. Coverage is derived from target-0 source alpha with ordered
    // threshold sample masks; alpha-to-one forces every target's source alpha
    // to its format max before blending/storage. Other configurations fail.
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    uint64_t resolve_stencil_base = 0;
    bool protected_operation = false;
};

struct AuroraBackend {
    virtual ~AuroraBackend() = default;
    virtual const char* name() const = 0;
    // True when the backend executes on the Verilator/RTL model and asks the
    // compiler for 32-bit address arithmetic (all simulator image addresses
    // fit in 32 bits).
    virtual bool requires_narrow_addresses() const { return false; }
    // True when vkCmdDraw lowers to the RTL rasterizer/ROP through the
    // simulator instead of the host software rasterizer.
    virtual bool rtl_graphics() const { return false; }
    virtual bool supports_graphics() const { return true; }
    // Executes all workgroups synchronously.  On failure the fault describes
    // the first illegal access/instruction; partial memory mutations are not
    // rolled back (matching a real device).
    virtual DispatchResult dispatch(const Kernel& kernel, Memory& memory) = 0;
    // RTL graphics path: run the fixed-function rasterizer, the fragment
    // shader and the ROP.  Each executes synchronously and copies every live
    // device allocation back, exactly like dispatch().  Backends that do not
    // own the RTL graphics pipeline return a descriptive failure.
    virtual DispatchResult rasterize(const RasterJob& job, Memory& memory);
    virtual DispatchResult shade(const ShadeJob& job, Memory& memory);
    virtual DispatchResult rop(const RopJob& job, Memory& memory);
    // Writes a 64-bit timestamp tick to `dest`.  RefBackend uses a host
    // monotonic clock; SimBackend drives the RTL CP TIMESTAMP command so the
    // value comes from the simulated device clock.  Returns false (with
    // *error set) instead of falling back to a different clock.
    virtual bool write_timestamp(Memory& memory, uint64_t dest,
                                 std::string* error);
    // G6.9b occlusion-query begin/end. The default implementation zeroes the
    // result counter on begin and has no device-side work on end (the
    // RefBackend host ROP adds its exact CPU count). SimBackend overrides both
    // to drive real CP QUERY_BEGIN/QUERY_END commands through aurora_sim.
    virtual bool query_begin(Memory& memory, uint64_t result_addr,
                             std::string* error);
    virtual bool query_end(Memory& memory, uint64_t result_addr,
                           std::string* error);
    // Core pipeline-statistics query begin: zero the packed result storage
    // (words consecutive little-endian u64 counters) through the backend's
    // device path. RefBackend zeroes host device memory; SimBackend drives
    // the RTL PipelineStats hardware zero command.
    virtual bool pipeline_stats_begin(Memory& memory, uint64_t result_addr,
                                      uint32_t words, std::string* error);
    // G6.9c conditional rendering: evaluate the little-endian 32-bit predicate
    // word at `predicate_addr` from device memory. `*run` receives the enable
    // decision (predicate != 0 XOR invert). The default implementation reads
    // the RefBackend Memory array on the host; SimBackend drives a real CP
    // COND_BEGIN command so the predicate is fetched by the device processor.
    // Returns false with *error set on a device/address fault.
    virtual bool conditional_begin(Memory& memory, uint64_t predicate_addr,
                                   bool invert, bool* run, std::string* error);
    // Ends the active conditional region (SimBackend drives CP COND_END).
    virtual bool conditional_end(Memory& memory, std::string* error);
    // Publishes a queue-submission timeline-semaphore value on the device
    // timeline.  Submission is synchronous on RefBackend, so the default
    // implementation succeeds immediately; SimBackend drives a real CP FENCE
    // command and requires FENCE_ACK to reach `value`.  Returns false (with
    // *error set) if the device-side signal was not committed.
    virtual bool signal_timeline(uint64_t value, std::string* error);
};

std::unique_ptr<AuroraBackend> make_ref_backend();
// Resolves `AURORA_SIM`, then `${PWD}/build/obj_dir/aurora_sim`, then the
// configure-time default, and returns a simulator backend.  On failure returns
// nullptr and sets *error to a message that names every path that was tried.
std::unique_ptr<AuroraBackend> make_sim_backend(std::string* error);

}  // namespace aurora
