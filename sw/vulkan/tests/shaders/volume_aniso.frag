#version 450
// G6.6p: 3D volume anisotropy.  W is a smooth linear function of the vUV.x
// varying (not gl_FragCoord), so the compiler propagates nonzero ddx_w
// gradients into TEX.GRAD's rc register pair alongside the U/V gradients.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler3D uTex;

void main() {
    // Inline (no local variable) so the front-end preserves the W gradient
    // expression for TEX.GRAD's rc register pair.
    oColor = texture(uTex, vec3(vUV, 0.25 + 8.0 * vUV.x));
}
