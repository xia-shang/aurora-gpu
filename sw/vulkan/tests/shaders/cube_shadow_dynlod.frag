#version 450
#extension GL_EXT_texture_shadow_lod : require
// Dynamic explicit-Lod cube shadow sampling: per-fragment Lod selects mip
// 0/1/2 through the compare TEX.CUBE synthesized-LOD path.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCubeShadow uShadow;

void main() {
    float lod = floor(vUV.x * 3.0);
    float r = textureLod(uShadow,
                         vec4(vUV.x * 8.0 - 4.0, vUV.y * 8.0 - 4.0,
                              9.0 - vUV.x * 8.0 - vUV.y * 8.0, 0.5),
                         lod);
    oColor = vec4(r, r, r, r);
}
