// Test helper: turn a glslang-compiled 2D shadow shader into the equivalent
// bounded 3D volume shadow SPIR-V (GLSL 450 has no sampler3DShadow spelling).
// OpTypeImage Dim 2D -> 3D with Depth=1; the Dref operand is redirected to
// the module's float 0.5 constant so the shader's third coordinate component
// selects the volume W slice independently of the compare reference.
#pragma once
#include <map>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

// Rewrite every OpDecorate literal operand whose decoration matches `dec`
// and current literal equals `old_value`; returns true when at least one was
// patched.  Used to construct malformed Component/Location/Index modules from
// glslang output for the compiler's negative matrix.
inline bool patch_spirv_decoration_literal(std::vector<uint8_t>& blob,
                                           uint32_t dec, uint32_t old_value,
                                           uint32_t new_value) {
    if (blob.size() < 20 || (blob.size() % 4) != 0) return false;
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    bool patched = false;
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        const uint16_t op = static_cast<uint16_t>(w[i] & 0xffffu);
        if (wc == 0 || i + wc > w.size()) return false;
        if (op == 71 && wc >= 4 && w[i + 2] == dec &&
            w[i + 3] == old_value) {
            w[i + 3] = new_value;
            patched = true;
        }
        i += wc;
    }
    if (patched) std::memcpy(blob.data(), w.data(), blob.size());
    return patched;
}

// G5.4.2: convert fixed-size descriptor array types (pointed to by a
// StorageBuffer or UniformConstant variable) into bounded runtime-sized
// descriptor arrays (OpTypeRuntimeArray) and declare the RuntimeDescriptorArray
// capability.  The pipeline layout descriptorCount supplies the length.
inline std::vector<uint8_t> patch_descriptor_arrays_to_runtime(
    const std::vector<uint8_t>& blob) {
    if (blob.size() < 20 || (blob.size() % 4) != 0) return {};
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    // Map type id -> opcode for OpTypeArray detection.
    std::map<uint32_t, uint16_t> type_op;
    std::set<uint32_t> array_ptrs;
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        const uint16_t op = static_cast<uint16_t>(w[i] & 0xffffu);
        if (wc == 0 || i + wc > w.size()) return {};
        if (op == 28 && wc >= 4) type_op[w[i + 1]] = 28;       // OpTypeArray
        if (op == 32 && wc >= 4 && (w[i + 2] == 12 || w[i + 2] == 0))
            array_ptrs.insert(w[i + 3]);  // StorageBuffer / UniformConstant
        i += wc;
    }
    std::set<uint32_t> runtime_arrays;
    for (uint32_t id : array_ptrs)
        if (type_op.count(id)) runtime_arrays.insert(id);
    if (runtime_arrays.empty()) return {};
    std::vector<uint32_t> out;
    out.reserve(w.size() + 8);
    for (int k = 0; k < 5; ++k) out.push_back(w[k]);
    out.push_back((2u << 16) | 17u);  // OpCapability RuntimeDescriptorArray
    out.push_back(5302u);
    bool converted = false;
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        const uint16_t op = static_cast<uint16_t>(w[i] & 0xffffu);
        if (op == 28 && wc >= 4 && runtime_arrays.count(w[i + 1])) {
            out.push_back((3u << 16) | 29u);  // OpTypeRuntimeArray
            out.push_back(w[i + 1]);
            out.push_back(w[i + 2]);
            converted = true;
        } else {
            for (uint32_t k = 0; k < wc; ++k) out.push_back(w[i + k]);
        }
        i += wc;
    }
    if (!converted) return {};
    std::vector<uint8_t> res(out.size() * 4);
    std::memcpy(res.data(), out.data(), res.size());
    return res;
}

inline std::vector<uint8_t> patch_shadow_2d_to_3d(
    const std::vector<uint8_t>& blob) {
    if (blob.size() < 20 || (blob.size() % 4) != 0) return {};
    std::vector<uint32_t> w(blob.size() / 4);
    std::memcpy(w.data(), blob.data(), blob.size());
    uint32_t float_id = 0, half_id = 0;
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        const uint16_t op = static_cast<uint16_t>(w[i] & 0xffffu);
        if (wc == 0 || i + wc > w.size()) return {};
        if (op == 22 && wc >= 3 && w[i + 2] == 32) float_id = w[i + 1];
        if (op == 43 && wc >= 4 && float_id && w[i + 1] == float_id &&
            w[i + 3] == 0x3f000000u)
            half_id = w[i + 2];
        i += wc;
    }
    if (!half_id) return {};
    bool patched_image = false, patched_dref = false;
    for (size_t i = 5; i < w.size();) {
        const uint32_t wc = w[i] >> 16;
        const uint16_t op = static_cast<uint16_t>(w[i] & 0xffffu);
        if (wc == 0 || i + wc > w.size()) return {};
        if (op == 25 && wc >= 8 && w[i + 3] == 1) {
            w[i + 3] = 2;  // Dim=3D
            w[i + 4] = 1;  // Depth=1
            patched_image = true;
        } else if ((op == 89 || op == 90) && wc >= 5) {
            w[i + 5] = half_id;  // Dref operand
            patched_dref = true;
        }
        i += wc;
    }
    if (!patched_image || !patched_dref) return {};
    std::vector<uint8_t> out(w.size() * 4);
    std::memcpy(out.data(), w.data(), out.size());
    return out;
}
