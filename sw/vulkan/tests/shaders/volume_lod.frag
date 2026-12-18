#version 450
// G6.6l: explicit Lod 0 3D volume sampling (OpImageSampleExplicitLod).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler3D uTex;

void main() {
    float w = (floor(gl_FragCoord.y * 0.25) + 0.5) * 0.25;
    oColor = textureLod(uTex, vec3(vUV, w), 0.0);
}
