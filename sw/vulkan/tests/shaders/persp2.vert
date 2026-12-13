#version 450
// G6.2 multi-varying perspective test: one smooth and one noperspective
// four-component output. The clip w and z differ per vertex, so the two
// interpolation modes produce distinct contours and the depth is sloped.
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
