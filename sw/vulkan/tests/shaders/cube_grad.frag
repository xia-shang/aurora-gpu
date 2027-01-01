#version 450
// Bounded explicit cube Grad: face-projected derivative 0.6/(2*1.01) scaled
// by an 8-texel face selects mip 1 (~LOD 1.25).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCube uTex;

void main() {
    vec3 d = vec3(vUV.x * 2.0 - 1.0, vUV.y * 2.0 - 1.0, 1.01);
    oColor = textureGrad(uTex, d, vec3(0.6, 0.0, 0.0), vec3(0.0));
}
