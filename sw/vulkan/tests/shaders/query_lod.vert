#version 450
// Vertex stage for OpImageQueryLod tests: pass a linear vec3 coordinate so
// the fragment shader sees screen-space derivative planes for all components.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aCoord;

layout(location = 0) out vec3 vCoord;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vCoord = aCoord;
}
