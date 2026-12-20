#version 450
// Negative case: 64-bit (double) varying precision is outside the 32-bit
// float/integer fragment-input contract and must be rejected loudly.
layout(location = 0) flat in dvec4 vBad;
layout(location = 0) out vec4 oColor;
void main() { oColor = vec4(float(vBad.x)); }
