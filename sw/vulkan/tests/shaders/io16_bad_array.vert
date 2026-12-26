#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) flat out float16_t vOut[2];
void main() {
    gl_Position = vec4(0.0);
    vOut[0] = 1.0hf;
    vOut[1] = 0.0hf;
}
