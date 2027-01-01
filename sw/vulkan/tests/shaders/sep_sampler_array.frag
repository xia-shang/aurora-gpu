#version 450
// Negative: separate sampler descriptor arrays are outside the bounded slice.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform texture2D uTex;
layout(set = 0, binding = 1) uniform sampler uSamp[2];

void main() {
    oColor = texture(sampler2D(uTex, uSamp[0]), vUV);
}
