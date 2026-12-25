// SPIR-V EarlyFragmentTests: fragment-stage SSBO atomic only executes for
// fragments that pass the early depth/stencil tests.
#version 450
layout(early_fragment_tests) in;
layout(location = 0) out vec4 color;
layout(std430, set = 0, binding = 0) buffer EarlyCount { uint count; } c;
void main() {
    atomicAdd(c.count, 1u);
    color = vec4(1.0, 1.0, 0.0, 1.0);
}
