#version 450
// G6.7 geometry-staging consumer fragment shader.  Every vertex of a cell
// carries the same colour, so the flat varying is identical in the host and
// RTL rasterizers.
layout(location = 0) flat in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(vColor, 1.0);
}
