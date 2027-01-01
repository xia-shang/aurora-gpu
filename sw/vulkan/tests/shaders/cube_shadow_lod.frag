#version 450
#extension GL_EXT_texture_shadow_lod : require
// Explicit nonzero-Lod cube shadow sampling (OpImageSampleDrefExplicitLod
// lowered to compare TEX.CUBE with a synthesized LOD footprint).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCubeShadow uShadow;

void main() {
    float r = textureLod(uShadow,
                         vec4(vUV.x * 8.0 - 4.0, vUV.y * 8.0 - 4.0,
                              9.0 - vUV.x * 8.0 - vUV.y * 8.0, 0.5),
                         1.0);
    oColor = vec4(r, r, r, r);
}
