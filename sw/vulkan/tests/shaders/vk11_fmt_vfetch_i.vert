#version 450
layout(location = 0) in ivec4 inValue;
layout(location = 0) flat out ivec4 vValue;
void main() {
    float x = (gl_VertexIndex == 1) ? 3.0 : -1.0; float y = (gl_VertexIndex == 2) ? 3.0 : -1.0; gl_Position = vec4(x, y, 0.0, 1.0);
    vValue = inValue;
}
