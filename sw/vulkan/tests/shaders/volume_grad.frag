#version 450
// G6.6r: explicit-gradient 3D volume sampling (textureGrad -> TEX.GRAD).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler3D uTex;

void main() {
    float w = (floor(gl_FragCoord.y * 0.25) + 0.5) * 0.25;
    oColor = textureGrad(uTex, vec3(vUV, w), vec3(0.0), vec3(0.0));
}
