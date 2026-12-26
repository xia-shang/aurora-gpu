#version 450
// Bounded core 1D array explicit-LOD sampling (sampler1DArray TXL).  Four row
// bands select mip levels 0..3 for layer 0 (the view's base layer).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler1DArray uTex;

void main() {
    float lod = floor(gl_FragCoord.y * 0.25);
    oColor = textureLod(uTex, vec2(vUV.x, 0.0), lod);
}
