#version 450
#extension GL_EXT_texture_shadow_lod : require
// G6.6k: explicit Lod 0 cube-array shadow sampling (samplerCubeArrayShadow).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCubeArrayShadow uShadow;

void main() {
    float r = textureLod(uShadow,
                         vec4(vUV.x * 8.0 - 4.0, vUV.y * 8.0 - 4.0,
                              9.0 - vUV.x * 8.0 - vUV.y * 8.0, 0.0),
                         0.5, 0.0);
    oColor = vec4(r, r, r, r);
}
