#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) out f16vec4 oColor;
void main() { oColor = f16vec4(1.0hf); }
