#version 450
// G6.6k: explicit Lod 0 cube sampling (OpImageSampleExplicitLod).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCube uTex;

void main() {
    vec3 dir = vec3(1.0, vUV.y * 2.0 - 1.0, 1.0 - vUV.x * 2.0);
    oColor = textureLod(uTex, dir, 0.0);
}
