#version 450
// Separate shadow texture + shadow sampler (depth-compare OpImageSampleDref*).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform texture2D uTex;
layout(set = 0, binding = 1) uniform samplerShadow uSamp;

void main() {
    float r = texture(sampler2DShadow(uTex, uSamp), vec3(vUV, 0.5));
    oColor = vec4(r, r, r, r);
}
