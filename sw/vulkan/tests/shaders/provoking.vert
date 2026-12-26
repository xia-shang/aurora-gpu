#version 450
// VK_EXT_provoking_vertex flat varying dispatch: the fragment colour is the
// flat-interpolated colour of the primitive's FIRST or LAST provoking vertex.
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) flat out vec4 vColor;

void main() {
    gl_Position = aPos;
    vColor = aColor;
}
