#version 450
// Depth-subset test vertex shader: position carries clip-space z so two
// triangles can be placed at different depth for the ROP depth test.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

layout(location = 0) out vec3 vColor;

void main() {
    gl_Position = vec4(aPos, 1.0);
    vColor = aColor;
}
