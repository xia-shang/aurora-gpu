#version 450
// G6.2 perspective-interpolation pixel test: clip-space position and a
// per-vertex colour varying. The w values differ per vertex (1, 2, 4), so
// screen-linear and perspective-correct interpolation produce visibly
// different located contours.
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;

layout(location = 0) out vec4 vColor;

void main() {
    gl_Position = aPos;
    vColor = aColor;
}
