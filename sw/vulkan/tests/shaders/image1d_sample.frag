#version 450
// Bounded core 1D texture sampling (sampler1D, scalar u coordinate).  The
// interpolated vUV.x drives implicit LOD (du/dx from the smooth varying);
// vUV.y is unused so the descriptor's height-1 V=0 contract is exercised.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler1D uTex;

void main() {
    oColor = texture(uTex, vUV.x);
}
