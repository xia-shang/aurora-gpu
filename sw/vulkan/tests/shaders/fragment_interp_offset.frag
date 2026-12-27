#version 450
// Explicit interpolation control functions lowered from GLSL.std.450
// InterpolateAtOffset / InterpolateAtSample.
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 oColor;
void main() {
    vec4 a = interpolateAtOffset(vColor, vec2(0.0, 0.0));
    vec4 b = interpolateAtSample(vColor, 0);
    oColor = vec4(a.r, b.g, 0.0, 1.0);
}
