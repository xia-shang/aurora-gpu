#version 450
// Negative compiler case: derivatives of a centroid-qualified fragment input
// are rejected loudly (centroid interpolation does not feed derivative planes).
layout(location = 0) centroid in vec4 vCentroid;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(dFdx(vCentroid.r), dFdy(vCentroid.g), vCentroid.b, 1.0);
}
