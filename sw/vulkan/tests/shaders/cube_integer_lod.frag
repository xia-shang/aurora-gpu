#version 450
// G6.6k: explicit Lod 0 integer cube sampling (usamplerCube -> uvec4).
layout(location = 0) in vec2 vUV;
layout(location = 0) out uvec4 oColor;

layout(set = 0, binding = 0) uniform usamplerCube uTex;

void main() {
    oColor = textureLod(uTex,
                        vec3(vUV.x * 8.0 - 4.0, vUV.y * 8.0 - 4.0,
                             9.0 - vUV.x * 8.0 - vUV.y * 8.0),
                        0.0);
}
