#version 450
// G6.6r negative test: Dref explicit Lod supports only Lod 0 (compare+TXL is
// rejected loudly); nonzero explicit Lod must fail at pipeline creation.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform sampler2DShadow uShadow;
void main() {
    float r = textureLod(uShadow, vec3(vUV, 0.5), 1.0);
    oColor = vec4(r);
}
