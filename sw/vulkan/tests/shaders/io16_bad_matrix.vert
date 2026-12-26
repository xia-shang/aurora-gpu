#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) flat out f16mat2 mOut;
void main() {
    gl_Position = vec4(0.0);
    mOut = f16mat2(f16vec2(1.0hf), f16vec2(0.0hf));
}
