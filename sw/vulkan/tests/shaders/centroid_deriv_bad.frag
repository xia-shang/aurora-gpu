#version 450
// G6.5i: derivatives of a centroid-qualified fragment input are defined from
// the unqualified interpolation plane (the file name is retained so existing
// CTest/driver references stay stable).
layout(location = 0) centroid in vec4 vCentroid;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(dFdx(vCentroid.r), dFdy(vCentroid.g), vCentroid.b, 1.0);
}
