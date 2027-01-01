#version 450
// Cube shadow compare with a face-local affine direction whose face-projected
// screen derivatives are isotropic (constant z major axis), so anisotropy
// selects one ellipse tap and must match the non-anisotropic linear result.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCubeShadow uShadow;

void main() {
    float r = texture(uShadow,
                      vec4(vUV.x * 1.6 - 0.8, vUV.y * 1.6 - 0.8, 1.01, 0.5));
    oColor = vec4(r, r, r, r);
}
