#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) in vec4 vSmooth;
layout(location = 1) noperspective in f16vec4 vLin;
layout(location = 0) out vec4 oColor;
void main() { oColor = vec4(vSmooth.x + float(vLin.y), 0.0, 0.0, 1.0); }
