#version 450
// G6.2d derivative pixel test. Each channel is a band-quantised magnitude of
// one derivative operation so the fixed-point RTL and the float host
// reference agree byte-for-byte except exactly on a band edge:
//   R = |dFdx(vSmooth.x)|          G = |dFdy(vSmooth.y)|
//   B = fwidth(vSmooth.z)          A = |dFdx(vLinear.z)| + |dFdy(vLinear.z)|
// Thresholds are 0.15/0.30/0.45, deliberately away from the triangle slopes
// (0.0625..0.5), so quantisation cannot flip a channel.
#define BAND(x)                                                       \
    (((x) > 0.15 ? 0.15 : 0.0) + ((x) > 0.30 ? 0.15 : 0.0) +          \
     ((x) > 0.45 ? 0.15 : 0.0))

layout(location = 0) in vec4 vSmooth;
layout(location = 1) noperspective in vec4 vLinear;

layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(BAND(abs(dFdx(vSmooth.x))),
                  BAND(abs(dFdy(vSmooth.y))),
                  BAND(fwidth(vSmooth.z)),
                  BAND(abs(dFdx(vLinear.z)) + abs(dFdy(vLinear.z))));
}
