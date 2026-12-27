#version 450
layout(location = 0, component = 0) out vec2 vComp;
void main() {
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    vComp = vec2(1.0, 0.0);
}
