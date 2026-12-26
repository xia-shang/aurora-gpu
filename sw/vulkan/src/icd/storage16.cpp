// Vulkan 1.1 16-bit storage feature gating for compute/graphics pipelines.
#include "storage16.hpp"

namespace aurora_icd {

bool validate_storage16_pipeline_features(
    const Storage16EnabledFeatures& enabled,
    const aurora::CompileResult& result, const char* stage,
    std::string* error) {
    if (result.uses_storage_buffer_16bit_access && !enabled.storage_buffer) {
        *error = std::string(stage) +
                 " shader uses 16-bit elements in StorageBuffer storage "
                 "class (StorageBuffer16BitAccess) but the "
                 "storageBuffer16BitAccess feature is not enabled";
        return false;
    }
    if (result.uses_uniform_and_storage_buffer_16bit_access &&
        !enabled.uniform_storage_buffer) {
        *error = std::string(stage) +
                 " shader uses 16-bit elements in Uniform Block storage "
                 "class (UniformAndStorageBuffer16BitAccess) but the "
                 "uniformAndStorageBuffer16BitAccess feature is not enabled";
        return false;
    }
    if (result.uses_storage_push_constant_16 &&
        !enabled.storage_push_constant) {
        *error = std::string(stage) +
                 " shader uses 16-bit elements in PushConstant storage class "
                 "(StoragePushConstant16) but the storagePushConstant16 "
                 "feature is not enabled";
        return false;
    }
    if (result.uses_storage_input_output_16 && !enabled.storage_input_output) {
        *error = std::string(stage) +
                 " shader declares or uses 16-bit Input/Output storage "
                 "(StorageInputOutput16) but the storageInputOutput16 feature "
                 "is not enabled";
        return false;
    }
    if (result.uses_float16_capability && !enabled.shader_float16) {
        *error = std::string(stage) +
                 " shader declares the Float16 capability but the "
                 "shaderFloat16 feature is not enabled";
        return false;
    }
    if (result.uses_int16_capability && !enabled.shader_int16) {
        *error = std::string(stage) +
                 " shader declares the Int16 capability but the shaderInt16 "
                 "feature is not enabled";
        return false;
    }
    return true;
}

}  // namespace aurora_icd
