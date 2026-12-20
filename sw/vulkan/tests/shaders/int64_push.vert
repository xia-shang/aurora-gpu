// 64-bit integer scalar arithmetic in the vertex stage with 64-bit push
// constants, rotate and a 32-bit flat varying result.
#version 450
#extension GL_ARB_gpu_shader_int64 : require
layout(location = 0) in vec4 aPos;
layout(location = 0) flat out uint vTag;
layout(push_constant) uniform P { uint64_t mulv; uint64_t addv; } pc;

void main() {
    uint64_t t = (uint64_t(gl_VertexIndex) + 1ul) * pc.mulv + pc.addv;
    uint64_t r = (t << 7) | (t >> 57);
    vTag = uint(r ^ (r >> 32));
    gl_Position = aPos;
}
