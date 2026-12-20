#version 450
// G6.6r: explicit-Lod 3D shadow compare source, patched like
// volume_shadow_src.frag (OpImageSampleDrefExplicitLod Lod 0).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler2DShadow uShadow;

void main() {
    float w = (floor(gl_FragCoord.y * 0.25) + 0.5) * 0.25;
    float r = textureLod(uShadow, vec3(vUV, w), 0.0);
    oColor = vec4(r, r, r, r);
}
