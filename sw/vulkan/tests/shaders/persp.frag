#version 450
// G6.2 perspective-interpolation pixel test. Quantise each interpolated
// channel into four bands so a tiny fixed-point/float difference cannot flip
// a byte except when a pixel lands exactly on a band edge. The band contours
// move with perspective-correct interpolation, so a screen-linear or v0/flat
// value produces a clearly different image.
layout(location = 0) in vec4 vColor;

layout(location = 0) out vec4 oColor;

void main() {
    // The RTL front-end has no helper functions, so the band quantiser is
    // inlined per channel: each threshold adds 0.25.
    oColor = vec4(
        (vColor.r > 0.25 ? 0.25 : 0.0) +
            (vColor.r > 0.50 ? 0.25 : 0.0) +
            (vColor.r > 0.75 ? 0.25 : 0.0),
        (vColor.g > 0.25 ? 0.25 : 0.0) +
            (vColor.g > 0.50 ? 0.25 : 0.0) +
            (vColor.g > 0.75 ? 0.25 : 0.0),
        (vColor.b > 0.25 ? 0.25 : 0.0) +
            (vColor.b > 0.50 ? 0.25 : 0.0) +
            (vColor.b > 0.75 ? 0.25 : 0.0),
        (vColor.a > 0.25 ? 0.25 : 0.0) +
            (vColor.a > 0.50 ? 0.25 : 0.0) +
            (vColor.a > 0.75 ? 0.25 : 0.0));
}
