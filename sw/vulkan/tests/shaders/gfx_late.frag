// No EarlyFragmentTests: the fragment shader (with an SSBO atomic) must run
// for all rasterized fragments even when they fail the late depth test.
#version 450
layout(location = 0) out vec4 color;
layout(std430, set = 0, binding = 0) buffer LateCount { uint count; } c;
void main() {
    atomicAdd(c.count, 1u);
    color = vec4(0.0, 1.0, 0.0, 1.0);
}
