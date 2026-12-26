#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) in f16vec4 aPos;
void main() {
    gl_Position = vec4(float(aPos.x), 0.0, 0.0, 1.0);
}
