// Vulkan 1.1 16-bit storage pipeline feature gating.
#pragma once

#include <string>

#include "aurora/compiler.hpp"

namespace aurora_icd {

struct Storage16EnabledFeatures {
    bool storage_buffer = false;
    bool uniform_storage_buffer = false;
    bool storage_push_constant = false;
    bool storage_input_output = false;
    bool shader_float16 = false;
    bool shader_int16 = false;
};

// Checks the pipeline's declared SPIR-V capabilities and actual 16-bit
// storage-class usage against the enabled device features.  Returns false
// with a diagnostic naming the required feature.
bool validate_storage16_pipeline_features(
    const Storage16EnabledFeatures& enabled,
    const aurora::CompileResult& result, const char* stage,
    std::string* error);

}  // namespace aurora_icd
