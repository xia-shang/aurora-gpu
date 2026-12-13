#version 450
// G6.2d negative test: a derivative of an expression that is not a direct
// fragment input must fail loudly in the compiler rather than fabricating a
// gradient from a single invocation's value.
layout(location = 0) in vec4 vSmooth;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(dFdx(vSmooth.x + 1.0), 0.0, 0.0, 1.0);
}
