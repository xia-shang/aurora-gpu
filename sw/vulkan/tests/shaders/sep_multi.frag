#version 450
// Two separate samplers paired with the same texture binding in one shader.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform texture2D uTex;
layout(set = 0, binding = 1) uniform sampler uSampA;
layout(set = 0, binding = 2) uniform sampler uSampB;

void main() {
    vec4 a = texture(sampler2D(uTex, uSampA), vUV);
    vec4 b = texture(sampler2D(uTex, uSampB), vUV);
    oColor = vec4(a.r, b.g, a.b, 1.0);
}
