#version 450
// G6.6r breadth: nonzero Dref explicit Lod lowers through the bounded compare
// TEX.GRAD path (synthesized LOD footprint; no compare+TXL hardware opcode).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform sampler2DShadow uShadow;
void main() {
    float r = textureLod(uShadow, vec3(vUV, 0.5), 1.0);
    oColor = vec4(r);
}
