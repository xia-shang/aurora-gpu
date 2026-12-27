#version 450
// StorageInputOutput16 flat fragment input probe: checks exact packed bits
// and numeric values forwarded from the default FIRST provoking vertex
// (vertex 0).  A push constant selects one scalar-type group to keep AISA
// register pressure low.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) flat in f16vec4 vFlatF16Vec4;
layout(location = 1) flat in f16vec3 vFlatF16Vec3;
layout(location = 2) flat in f16vec2 vFlatF16Vec2;
layout(location = 3) flat in float16_t vFlatF16Scalar;
layout(location = 4) flat in i16vec4 vFlatI16Vec4;
layout(location = 5) flat in i16vec2 vFlatI16Vec2;
layout(location = 6) flat in int16_t vFlatI16Scalar;
layout(location = 7) flat in u16vec4 vFlatU16Vec4;
layout(location = 8) flat in u16vec2 vFlatU16Vec2;
layout(location = 9) flat in uint16_t vFlatU16Scalar;
layout(location = 0) out vec4 oColor;
void main() {
    vec4 result = vec4(0.0);
    if (pc.mode == 0u) {
        float ok_vec4 =
            (uint(float16BitsToUint16(vFlatF16Vec4.x)) == 0x3400u &&
             uint(float16BitsToUint16(vFlatF16Vec4.y)) == 0x3400u &&
             uint(float16BitsToUint16(vFlatF16Vec4.z)) == 0x3400u &&
             uint(float16BitsToUint16(vFlatF16Vec4.w)) == 0x3400u) ? 1.0 : 0.0;
        float ok_vec3 =
            (uint(float16BitsToUint16(vFlatF16Vec3.x)) == 0x3400u &&
             uint(float16BitsToUint16(vFlatF16Vec3.y)) == 0x3400u &&
             uint(float16BitsToUint16(vFlatF16Vec3.z)) == 0x3400u) ? 1.0 : 0.0;
        float ok_vec2 =
            (uint(float16BitsToUint16(vFlatF16Vec2.x)) == 0x3400u &&
             uint(float16BitsToUint16(vFlatF16Vec2.y)) == 0x3400u) ? 1.0 : 0.0;
        float ok_scalar =
            uint(float16BitsToUint16(vFlatF16Scalar)) == 0x3400u ? 1.0 : 0.0;
        result = vec4(ok_vec4, ok_vec3, ok_vec2, ok_scalar);
    } else if (pc.mode == 1u) {
        float ok_vec4 =
            (int(vFlatI16Vec4.x) == -20 && int(vFlatI16Vec4.y) == -5 &&
             int(vFlatI16Vec4.z) == 0 && int(vFlatI16Vec4.w) == 1234) ? 1.0 : 0.0;
        float ok_vec2 =
            (int(vFlatI16Vec2.x) == -1234 &&
             int(vFlatI16Vec2.y) == 0) ? 1.0 : 0.0;
        float ok_scalar = int(vFlatI16Scalar) == 16384 ? 1.0 : 0.0;
        result = vec4(ok_vec4, ok_vec2, ok_scalar, 1.0);
    } else if (pc.mode == 2u) {
        float ok_vec4 =
            (uint(vFlatU16Vec4.x) == 500u && uint(vFlatU16Vec4.y) == 65535u &&
             uint(vFlatU16Vec4.z) == 0u && uint(vFlatU16Vec4.w) == 32768u) ? 1.0 : 0.0;
        float ok_vec2 =
            (uint(vFlatU16Vec2.x) == 60000u &&
             uint(vFlatU16Vec2.y) == 0u) ? 1.0 : 0.0;
        float ok_scalar = uint(vFlatU16Scalar) == 65534u ? 1.0 : 0.0;
        result = vec4(ok_vec4, ok_vec2, ok_scalar, 1.0);
    }
    oColor = result;
}
