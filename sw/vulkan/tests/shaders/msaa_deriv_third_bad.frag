#version 450
// Negative case: derivatives are only defined for the first two non-flat
// fragment inputs (the RTL-interpolated blocks). A derivative of the third
// location must be rejected loudly.
layout(location = 0) centroid in vec4 vCentroid;
layout(location = 1) centroid noperspective in vec4 vCentLin;
layout(location = 2) in vec4 vSmooth;

layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(dFdx(vCentroid.r), dFdy(vCentLin.g),
                  dFdx(vSmooth.b), 1.0);
}
