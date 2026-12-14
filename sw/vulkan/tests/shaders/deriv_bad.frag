#version 450
// G6.2d negative test: a derivative of an expression whose gradient the
// front-end cannot derive must fail loudly rather than fabricating one.
// G6.6f propagates gradients through add/sub/mul/negate and vector
// composition, so a quotient is the bounded unsupported case.
layout(location = 0) in vec4 vSmooth;
layout(location = 0) out vec4 oColor;

void main() {
    float q = vSmooth.x / (vSmooth.y + 2.0);
    oColor = vec4(dFdx(q), 0.0, 0.0, 1.0);
}
