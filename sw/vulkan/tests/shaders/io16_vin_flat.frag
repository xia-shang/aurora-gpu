#version 450
// StorageInputOutput16 vertex-input probe: checks the exact 16-bit values
// forwarded by io16_vin_flat.vert and writes white/black.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) flat in f16vec4 vF16Vec4;
layout(location = 1) flat in i16vec4 vI16Vec4;
layout(location = 2) flat in u16vec4 vU16Vec4;
layout(location = 3) flat in float16_t vF16;
layout(location = 4) flat in int16_t vI16;
layout(location = 5) flat in uint16_t vU16;
layout(location = 0) out vec4 oColor;
void main() {
    float ok = 0.0;
    if (pc.mode == 0u) {
        ok = (uint(float16BitsToUint16(vF16Vec4.x)) == 0x3C00u &&
              uint(float16BitsToUint16(vF16Vec4.y)) == 0x3800u &&
              uint(float16BitsToUint16(vF16Vec4.z)) == 0x8000u &&
              uint(float16BitsToUint16(vF16Vec4.w)) == 0x3A00u &&
              uint(float16BitsToUint16(vF16)) == 0x3C00u) ? 1.0 : 0.0;
    } else if (pc.mode == 1u) {
        ok = (int(vI16Vec4.x) == -6 && int(vI16Vec4.y) == -3 &&
              int(vI16Vec4.z) == -2 && int(vI16Vec4.w) == 1234 &&
              int(vI16) == -1234) ? 1.0 : 0.0;
    } else if (pc.mode == 2u) {
        ok = (uint(vU16Vec4.x) == 2500u &&
              uint(vU16Vec4.y) == 65535u &&
              uint(vU16Vec4.z) == 0u &&
              uint(vU16Vec4.w) == 32768u &&
              uint(vU16) == 65532u) ? 1.0 : 0.0;
    }
    oColor = vec4(ok, ok, ok, 1.0);
}
