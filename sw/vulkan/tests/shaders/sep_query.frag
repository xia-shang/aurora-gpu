#version 450
// Separate 2D texture + sampler used with OpImageQueryLod.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform texture2D uTex;
layout(set = 0, binding = 1) uniform sampler uSamp;

void main() {
    oColor = vec4(textureQueryLod(sampler2D(uTex, uSamp), vUV), 0.0, 1.0);
}
