#version 450
// G6.6f negative test: an implicit texture sample whose coordinate has no
// fragment-input gradient must fail loudly instead of selecting mip 0.
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform sampler2D uTex;

void main() {
    // gl_FragCoord is a builtin, not an interpolated varying: the derivative
    // staging area has no gradient for it.
    oColor = texture(uTex, gl_FragCoord.xy * 0.01);
}
