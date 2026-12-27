#version 450
// Negative StorageInputOutput16 probe: 16-bit array fragment output remains
// outside the bounded location-varying subset and must reject loudly.
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) out f16vec4 oColor[2];
void main() {
    oColor[0] = f16vec4(1.0hf);
    oColor[1] = f16vec4(0.0hf);
}
