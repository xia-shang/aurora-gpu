#version 450
// G6.2 multi-varying perspective test. Both the smooth and noperspective
// channels are band-quantised so the image records where each interpolation
// mode places its contours without depending on sub-LSB fixed-point rounding.
layout(location = 0) in vec4 vSmooth;
layout(location = 1) noperspective in vec4 vLinear;

layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(
        (vSmooth.r > 0.25 ? 0.25 : 0.0) +
            (vSmooth.r > 0.50 ? 0.25 : 0.0) +
            (vSmooth.r > 0.75 ? 0.25 : 0.0),
        (vSmooth.g > 0.25 ? 0.25 : 0.0) +
            (vSmooth.g > 0.50 ? 0.25 : 0.0) +
            (vSmooth.g > 0.75 ? 0.25 : 0.0),
        (vLinear.r > 0.25 ? 0.25 : 0.0) +
            (vLinear.r > 0.50 ? 0.25 : 0.0) +
            (vLinear.r > 0.75 ? 0.25 : 0.0),
        (vLinear.g > 0.25 ? 0.25 : 0.0) +
            (vLinear.g > 0.50 ? 0.25 : 0.0) +
            (vLinear.g > 0.75 ? 0.25 : 0.0));
}
