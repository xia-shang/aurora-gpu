// Negative matrix: 64-bit integer stage input/output locations are outside
// the 32-bit graphics staging ABI and must be rejected loudly.
#version 450
#extension GL_ARB_gpu_shader_int64 : require
layout(location = 0) flat in uint64_t vTag;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(float(uint(vTag & 255ul)), 0.0, 0.0, 1.0);
}
