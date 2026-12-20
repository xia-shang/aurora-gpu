#version 450
// Negative draw case: the RTL interpolates all four non-flat locations but
// the derivative line still covers only the first two; a derivative of the
// fourth (location 3) must be rejected loudly at draw validation.
layout(location = 0) in vec4 vSmooth;
layout(location = 1) noperspective in vec4 vLinear;
layout(location = 2) centroid in vec4 vCentroid;
layout(location = 3) centroid noperspective in vec4 vCentLin;
layout(location = 4) flat in vec4 vFlat;
layout(location = 0) out vec4 oColor;
void main() {
    oColor = vec4(dFdx(vSmooth.r), dFdy(vLinear.g),
                  dFdx(vCentLin.b), dFdy(vCentLin.a));
}
