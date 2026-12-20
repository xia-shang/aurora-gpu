#version 450
// G6.2e four-location varying vertex shader. Writes four non-flat locations
// (smooth, noperspective, centroid, centroid+noperspective) plus one flat
// location; both vary3.frag and vary4.frag consume this interface.
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aAttr;

layout(location = 0) out vec4 vSmooth;
layout(location = 1) noperspective out vec4 vLinear;
layout(location = 2) centroid out vec4 vCentroid;
layout(location = 3) centroid noperspective out vec4 vCentLin;
layout(location = 4) flat out vec4 vFlat;

void main() {
    gl_Position = aPos;
    vSmooth = aAttr;
    vLinear = aAttr;
    vCentroid = aAttr;
    vCentLin = aAttr;
    vFlat = aAttr;
}
