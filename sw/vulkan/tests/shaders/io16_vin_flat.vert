#version 450
// StorageInputOutput16 vertex-input probe: forwards 16-bit vertex attributes
// (float16/int16/uint16 vec4 and scalar) to flat fragment inputs.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) in vec4 aPos;
layout(location = 2) in f16vec4 aF16Vec4;
layout(location = 3) in i16vec4 aI16Vec4;
layout(location = 4) in u16vec4 aU16Vec4;
layout(location = 5) in float16_t aF16;
layout(location = 6) in int16_t aI16;
layout(location = 7) in uint16_t aU16;
layout(location = 0) flat out f16vec4 vF16Vec4;
layout(location = 1) flat out i16vec4 vI16Vec4;
layout(location = 2) flat out u16vec4 vU16Vec4;
layout(location = 3) flat out float16_t vF16;
layout(location = 4) flat out int16_t vI16;
layout(location = 5) flat out uint16_t vU16;
void main() {
    gl_Position = aPos;
    vF16Vec4 = aF16Vec4;
    vI16Vec4 = aI16Vec4;
    vU16Vec4 = aU16Vec4;
    vF16 = aF16;
    vI16 = aI16;
    vU16 = aU16;
}
