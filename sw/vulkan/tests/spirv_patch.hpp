// Test helper: turn a glslang-compiled 2D shadow shader into the equivalent
// bounded 3D volume shadow SPIR-V (GLSL 450 has no sampler3DShadow spelling).
// OpTypeImage Dim 2D -> 3D with Depth=1; the Dref operand is redirected to
// the module's float 0.5 constant so the shader's third coordinate component
// selects the volume W slice independently of the compare reference.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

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
