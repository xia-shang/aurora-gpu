#version 450
// Vertex shader for gl_FragDepth/attachment tests: forwards colour and a
// per-vertex fragment depth value to the fragment stage.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aDepth;
layout(location = 0) out vec3 vColor;
layout(location = 1) out float vDepth;
void main() {
    gl_Position = vec4(aPos, 1.0);
    vColor = aColor;
    vDepth = aDepth;
}
