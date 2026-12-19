#version 450
// Negative case: flat inputs have no interpolation plane, so requesting a
// derivative must be rejected loudly.
layout(location = 4) flat in vec4 vFlat;

layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(dFdx(vFlat.r), dFdy(vFlat.g), 0.0, 1.0);
}
