#version 450
// G6.2d derivative pixel test: a screen-aligned quad with one smooth and one
// noperspective four-component varying. All four vertices use w = 1 so the
// fragment shader's dFdx/dFdy values are the exact per-triangle varying
// slopes; the shared diagonal gives the two triangles distinct gradients.
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aSmooth;
layout(location = 2) in vec4 aLinear;

layout(location = 0) out vec4 vSmooth;
layout(location = 1) noperspective out vec4 vLinear;

void main() {
    gl_Position = aPos;
    vSmooth = aSmooth;
    vLinear = aLinear;
}
