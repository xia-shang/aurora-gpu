// Helper lowering description for SPV_KHR_variable_pointers values.
//
// Logical pointer values carry a 64-bit StorageBuffer address plus, when
// robustBufferAccess is enabled, the descriptor [base, end) byte window; a
// Workgroup pointer value carries a 32-bit shared-memory offset; a
// PhysicalStorageBuffer pointer value is its 64-bit device address.  The
// helpers here centralize the LLVM signature/packing rules used when a helper
// function returns a pointer value, keeping the SPIR-V front-end agnostic of
// the exact aggregate layout.
#ifndef AURORA_LLVM_POINTER_VALUES_HPP
#define AURORA_LLVM_POINTER_VALUES_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace aurora {
namespace llvm_backend {

// SPIR-V storage-class enumerants needed by the variable-pointer subset.
constexpr uint32_t kSpvStorageWorkgroup = 4;
constexpr uint32_t kSpvStoragePrivate = 6;
constexpr uint32_t kSpvStorageFunction = 7;
constexpr uint32_t kSpvStorageStorageBuffer = 12;
constexpr uint32_t kSpvStoragePhysicalStorageBuffer = 5349;

bool is_supported_pointer_value_storage(uint32_t storage);
bool is_supported_pointer_return_storage(uint32_t storage);

// A returned pointer value is described by a small canonical LLVM ABI:
//   StorageBuffer: { i64 } (non-robust) or { i64, i64, i64 }
//                  (address, base, end; robust)
//   Workgroup:     i32 shared-memory byte offset
//   Physical:      i64 device address
struct PointerReturnAbi {
    std::string llvm_type;
    std::vector<std::string> field_types;
    std::vector<std::string> field_names;
};

bool pointer_return_abi(uint32_t storage, bool robust, PointerReturnAbi* out,
                        std::string* error);


}  // namespace llvm_backend
}  // namespace aurora

#endif  // AURORA_LLVM_POINTER_VALUES_HPP
