#version 450
// Nonzero Dref explicit Lod over a 2D shadow sampler lowers through native
// compare TXL (explicit Lod in ra+2, compare reference in ra+3).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform sampler2DShadow uShadow;
void main() {
    float r = textureLod(uShadow, vec3(vUV, 0.5), 1.0);
    oColor = vec4(r);
}
