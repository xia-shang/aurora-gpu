// Aurora compute backend abstraction and device memory model.
//
// The Vulkan ICD owns a `Memory` (the device address space) and one
// `AuroraBackend`.  `RefBackend` interprets AISA instructions on the host;
// `SimBackend` maps the same device memory into the Verilator RTL model's
// flat 256 MiB image and shells out to `aurora_sim` for each dispatch.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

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
    // its device virtual address, or 0 with *error set.
    uint64_t allocate(size_t bytes, size_t alignment, std::string* error);
    bool release(uint64_t base, std::string* error);

    bool contains(uint64_t addr, size_t bytes) const;
    bool read(uint64_t addr, void* dst, size_t bytes, std::string* error);
    bool write(uint64_t addr, const void* src, size_t bytes, std::string* error);
    void* host_pointer(uint64_t addr, size_t bytes, std::string* error);

    size_t allocation_size(uint64_t base) const;
    size_t live_allocations() const { return regions_.size(); }
    size_t live_bytes() const { return live_bytes_; }

    // Snapshot of the live allocations, sorted by device address.  Used by
    // backends that must mirror device memory into another address space (the
    // simulator image).  The host bytes behind a region are reachable with
    // host_pointer(base, size, ...).
    struct RegionInfo {
        uint64_t base = 0;
        size_t size = 0;
    };
    std::vector<RegionInfo> regions() const;

private:
    struct Region {
        size_t size;
        size_t offset;  // offset into its backing block
    };
    struct Block {
        void* ptr;
        size_t size;
    };
    bool locate(uint64_t addr, size_t bytes, uint8_t** out,
                std::string* error) const;

    std::map<uint64_t, Region> regions_;
    std::map<uint64_t, Block> blocks_;
    size_t live_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// Kernels and dispatch
// ---------------------------------------------------------------------------

struct LaunchConfig {
    uint32_t grid[3] = {1, 1, 1};
    uint32_t block[3] = {32, 1, 1};
};

struct Kernel {
    std::string name;
    std::vector<uint64_t> code;       // AISA instruction words
    uint32_t entry_pc = 0;            // byte offset into code
    std::vector<uint8_t> constants;   // constant bank (KERNEL_CONST_BANK_BYTES)
    uint32_t smem_bytes = 0;
    uint32_t num_gprs = 32;           // AISA v1: 32 GPRs per lane
    uint64_t max_instructions = 50'000'000;
    LaunchConfig launch;
    std::string listing;  // optional human-readable disassembly (diagnostics)
};

// Layout of the Aurora Vulkan constant bank.  The SPIR-V compiler emits LDC
// instructions against these offsets; the ICD fills the bank at dispatch time.
namespace abi {
constexpr uint32_t CONST_BANK_BYTES = 64 * 1024;
constexpr uint32_t HEADER_GRID = 0x00;            // u32[3]
constexpr uint32_t HEADER_BLOCK = 0x0c;           // u32[3]
constexpr uint32_t HEADER_ARGS = 0x18;            // u64 (unused by Vulkan)
constexpr uint32_t HEADER_SMEM = 0x20;            // u32
constexpr uint32_t DESCRIPTOR_TABLE = 0x100;      // slots of {u64 base;u64 size}
constexpr uint32_t DESCRIPTOR_SLOT_BYTES = 16;
constexpr uint32_t DESCRIPTOR_MAX_SLOTS = 96;     // 0x100..0x700
constexpr uint32_t PUSH_CONSTANT = 0x800;         // up to 256 bytes
constexpr uint32_t PUSH_CONSTANT_MAX_BYTES = 256;

// Graphics-stage ABI (vertex/fragment shaders only; no descriptor slots are
// used by the graphics subset).  The ICD fills these before each stage launch:
//   IN_BASE   + invocation * IN_STRIDE   staging record read by the shader
//   OUT_BASE  + invocation * OUT_STRIDE  staging record written by the shader
// The invocation index is the 1-D global invocation id (block N x 1 x 1).
constexpr uint32_t GRAPHICS_ABI = 0x700;
constexpr uint32_t GRAPHICS_IN_BASE = GRAPHICS_ABI + 0x00;    // u64
constexpr uint32_t GRAPHICS_IN_STRIDE = GRAPHICS_ABI + 0x08;  // u32
constexpr uint32_t GRAPHICS_OUT_BASE = GRAPHICS_ABI + 0x10;   // u64
constexpr uint32_t GRAPHICS_OUT_STRIDE = GRAPHICS_ABI + 0x18; // u32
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
    Fault fault;

    static DispatchResult success(uint64_t instructions, uint32_t workgroups);
    static DispatchResult failure(const Fault& fault);
};

struct AuroraBackend {
    virtual ~AuroraBackend() = default;
    virtual const char* name() const = 0;
    // True when the backend executes on the Verilator/RTL model, whose AISA
    // subset has no 64-bit ALU ops: the compiler must then emit 32-bit
    // address arithmetic (all simulator image addresses fit in 32 bits).
    virtual bool requires_narrow_addresses() const { return false; }
    // The RTL build has no rasterizer/ROP, so only compute is dispatchable.
    virtual bool supports_graphics() const { return true; }
    // Executes all workgroups synchronously.  On failure the fault describes
    // the first illegal access/instruction; partial memory mutations are not
    // rolled back (matching a real device).
    virtual DispatchResult dispatch(const Kernel& kernel, Memory& memory) = 0;
};

std::unique_ptr<AuroraBackend> make_ref_backend();
// Resolves `AURORA_SIM`, then `${PWD}/build/obj_dir/aurora_sim`, then the
// configure-time default, and returns a simulator backend.  On failure returns
// nullptr and sets *error to a message that names every path that was tried.
std::unique_ptr<AuroraBackend> make_sim_backend(std::string* error);

}  // namespace aurora
