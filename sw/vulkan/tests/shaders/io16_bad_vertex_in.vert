#version 450
// Negative StorageInputOutput16 probe: 16-bit matrix vertex input remains
// outside the bounded location-varying subset and must reject loudly.
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) in f16mat2 aMat;
void main() {
    gl_Position = vec4(float(aMat[0].x), 0.0, 0.0, 1.0);
}
