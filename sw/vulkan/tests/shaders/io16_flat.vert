#version 450
// StorageInputOutput16 flat vertex output probe (all shapes/types).
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aAttr;
layout(location = 0) flat out f16vec4 vFlatF16Vec4;
layout(location = 1) flat out f16vec3 vFlatF16Vec3;
layout(location = 2) flat out f16vec2 vFlatF16Vec2;
layout(location = 3) flat out float16_t vFlatF16Scalar;
layout(location = 4) flat out i16vec4 vFlatI16Vec4;
layout(location = 5) flat out i16vec2 vFlatI16Vec2;
layout(location = 6) flat out int16_t vFlatI16Scalar;
layout(location = 7) flat out u16vec4 vFlatU16Vec4;
layout(location = 8) flat out u16vec2 vFlatU16Vec2;
layout(location = 9) flat out uint16_t vFlatU16Scalar;
void main() {
    gl_Position = aPos;
    int idx = gl_VertexIndex;
    // Convert the attribute once, then split the packed value into the
    // other shapes (keeps the RTL AISA conversion expansion small).
    f16vec4 h = f16vec4(aAttr);
    vFlatF16Vec4 = h;
    vFlatF16Vec3 = f16vec3(h.x, h.y, h.z);
    vFlatF16Vec2 = f16vec2(h.y, h.z);
    vFlatF16Scalar = h.x;
    vFlatI16Vec4 = i16vec4(int16_t(idx * 7 - 20), int16_t(idx - 5),
                           int16_t(-idx), int16_t(1234));
    vFlatI16Vec2 = i16vec2(int16_t(-1234), int16_t(idx * 100));
    vFlatI16Scalar = int16_t(0x4000 - idx);
    vFlatU16Vec4 = u16vec4(uint16_t(idx * 1000u + 500u), uint16_t(65535u),
                           uint16_t(0u), uint16_t(32768u));
    vFlatU16Vec2 = u16vec2(uint16_t(60000u), uint16_t(idx));
    vFlatU16Scalar = uint16_t(0xFFFEu - uint(idx));
}
