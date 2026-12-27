#version 450
// Negative: InterpolateAtCentroid is rejected loudly by the bounded compiler.
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 oColor;
void main() {
    oColor = interpolateAtCentroid(vColor);
}
