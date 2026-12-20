#version 450
// G6.2e four RTL-interpolated varying locations: smooth, noperspective,
// centroid smooth and centroid noperspective, plus a flat provoking value
// folded into red. Each channel is band-quantised.
layout(location = 0) in vec4 vSmooth;
layout(location = 1) noperspective in vec4 vLinear;
layout(location = 2) centroid in vec4 vCentroid;
layout(location = 3) centroid noperspective in vec4 vCentLin;
layout(location = 4) flat in vec4 vFlat;

layout(location = 0) out vec4 oColor;

float band25(float v) {
    return (v > 0.25 ? 0.25 : 0.0) + (v > 0.50 ? 0.25 : 0.0) +
           (v > 0.75 ? 0.25 : 0.0);
}

void main() {
    float flat_add = vFlat.b > 0.5 ? 0.125 : 0.0;
    oColor = vec4(band25(vSmooth.r) + flat_add,
                  band25(vLinear.g),
                  band25(vCentroid.b),
                  band25(vCentLin.a));
}
