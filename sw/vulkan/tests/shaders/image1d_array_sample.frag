#version 450
// Bounded core 1D array sampling (sampler1DArray, vec2 (u, layer) coordinate).
// Four row bands select layers 0..3; vUV.x drives implicit LOD.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler1DArray uTex;

void main() {
    float layer = floor(gl_FragCoord.y * 0.25);
    oColor = texture(uTex, vec2(vUV.x, layer));
}
