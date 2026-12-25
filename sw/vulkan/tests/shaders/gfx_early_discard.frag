// EarlyFragmentTests makes FragDepth writes ineffective for depth testing and
// writes; depth/stencil updates and occlusion counting happen before shading,
// even though the shader discards the fragment and its SSBO atomic executes.
#version 450
layout(early_fragment_tests) in;
layout(location = 0) out vec4 color;
layout(std430, set = 0, binding = 0) buffer EarlyCount { uint count; } c;
void main() {
    atomicAdd(c.count, 1u);
    gl_FragDepth = 0.75;
    color = vec4(1.0, 1.0, 0.0, 1.0);
    discard;
}
