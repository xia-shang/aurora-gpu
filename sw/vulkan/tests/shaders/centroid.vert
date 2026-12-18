#version 450
// G6.5 centroid / fractional sample-shading vertex shader. Position carries
// clip-space xyzw (perspective w may vary) and one attribute feeds the
// centroid, centroid-noperspective, normal smooth, host-side centroid and flat
// outputs so every interpolation mode sees the same per-vertex value.
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aAttr;

layout(location = 0) centroid out vec4 vCentroid;
layout(location = 1) centroid noperspective out vec4 vCentNopersp;
layout(location = 2) out vec4 vSmooth;
layout(location = 3) centroid out vec4 vCentHost;
layout(location = 4) flat out vec4 vFlat;

void main() {
    gl_Position = aPos;
    vCentroid = aAttr;
    vCentNopersp = aAttr;
    vSmooth = aAttr;
    vCentHost = aAttr;
    vFlat = aAttr;
}
