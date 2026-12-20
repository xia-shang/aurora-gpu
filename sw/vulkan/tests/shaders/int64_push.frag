// 64-bit integer scalar arithmetic in the fragment stage with 64-bit push
// constants and a 32-bit flat varying input.
#version 450
#extension GL_ARB_gpu_shader_int64 : require
layout(location = 0) flat in uint vTag;
layout(location = 0) out vec4 oColor;
layout(push_constant) uniform P { uint64_t mulv; uint64_t addv; } pc;

void main() {
    uint64_t x = uint64_t(vTag) * pc.mulv + pc.addv;
    float f = float(uint(x & 0xFFFFul)) * (1.0 / 65535.0);
    uint64_t above = (x > pc.addv) ? 1ul : 0ul;
    uint64_t flag = (x & 1ul) * above;
    oColor = flag != 0ul ? vec4(f, 0.0, 0.0, 1.0)
                         : vec4(0.0, f, 0.0, 1.0);
}
