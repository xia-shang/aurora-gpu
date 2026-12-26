// SPV_KHR_variable_pointers pointer-return ABI helpers.
#include "pointer_values.hpp"

namespace aurora {
namespace llvm_backend {

bool is_supported_pointer_value_storage(uint32_t storage) {
    return storage == kSpvStorageStorageBuffer ||
           storage == kSpvStorageWorkgroup ||
           storage == kSpvStoragePhysicalStorageBuffer;
}

bool is_supported_pointer_return_storage(uint32_t storage) {
    return storage == kSpvStorageStorageBuffer ||
           storage == kSpvStorageWorkgroup ||
           storage == kSpvStoragePhysicalStorageBuffer;
}

bool pointer_return_abi(uint32_t storage, bool robust, PointerReturnAbi* out,
                        std::string* error) {
    if (!out) {
        if (error) *error = "pointer return ABI has no output";
        return false;
    }
    *out = PointerReturnAbi{};
    if (storage == kSpvStorageStorageBuffer) {
        out->field_types.push_back("i64");
        out->field_names.push_back("addr");
        if (robust) {
            out->field_types.push_back("i64");
            out->field_names.push_back("base");
            out->field_types.push_back("i64");
            out->field_names.push_back("end");
        }
    } else if (storage == kSpvStorageWorkgroup) {
        out->field_types.push_back("i32");
        out->field_names.push_back("wg");
    } else if (storage == kSpvStoragePhysicalStorageBuffer) {
        out->field_types.push_back("i64");
        out->field_names.push_back("addr");
    } else {
        if (error)
            *error = "pointer return storage class " +
                     std::to_string(storage) + " is not supported";
        return false;
    }
    if (out->field_types.size() == 1) {
        out->llvm_type = out->field_types.front();
    } else {
        out->llvm_type = "{ ";
        for (size_t i = 0; i < out->field_types.size(); ++i) {
            if (i) out->llvm_type += ", ";
            out->llvm_type += out->field_types[i];
        }
        out->llvm_type += " }";
    }
    return true;
}

}  // namespace llvm_backend
}  // namespace aurora
