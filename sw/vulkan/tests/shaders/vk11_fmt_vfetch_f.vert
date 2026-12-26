#version 450
layout(location = 0) in vec4 inColor;
layout(location = 0) out vec4 vColor;
void main() {
    float x = (gl_VertexIndex == 1) ? 3.0 : -1.0;
    float y = (gl_VertexIndex == 2) ? 3.0 : -1.0;
    gl_Position = vec4(x, y, 0.0, 1.0);
    vColor = inColor;
}
