#version 450
// Flat integer varying breadth test.  gl_VertexIndex becomes the flat tag so
// the first (provoking) vertex of each triangle decides every fragment.
layout(location = 0) in vec2 aPos;
layout(location = 0) flat out int vTag;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vTag = gl_VertexIndex;
}
