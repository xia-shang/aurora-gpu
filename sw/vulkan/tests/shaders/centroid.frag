#version 450
// G6.5 centroid interpolation test fragment shader. R is centroid smooth,
// G is centroid noperspective, B is normal smooth, and A combines a flat
// threshold (0.25) with a host-side centroid threshold (0.5). Each channel is
// thresholded so fixed-point and host-float interpolation agree while
// centroid/sample-position evaluation produces distinct bands.
layout(location = 0) centroid in vec4 vCentroid;
layout(location = 1) centroid noperspective in vec4 vCentNopersp;
layout(location = 2) in vec4 vSmooth;
layout(location = 3) centroid in vec4 vCentHost;
layout(location = 4) flat in vec4 vFlat;

layout(location = 0) out vec4 oColor;

void main() {
    float r = (vCentroid.r > 0.25 ? 0.25 : 0.0) +
              (vCentroid.r > 0.50 ? 0.25 : 0.0) +
              (vCentroid.r > 0.75 ? 0.25 : 0.0);
    float g = (vCentNopersp.g > 0.25 ? 0.25 : 0.0) +
              (vCentNopersp.g > 0.50 ? 0.25 : 0.0) +
              (vCentNopersp.g > 0.75 ? 0.25 : 0.0);
    float b = (vSmooth.b > 0.25 ? 0.25 : 0.0) +
              (vSmooth.b > 0.50 ? 0.25 : 0.0) +
              (vSmooth.b > 0.75 ? 0.25 : 0.0);
    float a = (vFlat.a > 0.5 ? 0.25 : 0.0) +
              (vCentHost.a > 0.5 ? 0.5 : 0.0);
    oColor = vec4(r, g, b, a);
}
