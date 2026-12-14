#version 450
// G6.7 geometry-staging consumer vertex shader.  The vertex/index buffers fed
// here were written by geometry_stage.comp on the GPU; the shader only passes
// the staged clip-space position and per-cell colour through.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;

layout(location = 0) flat out vec3 vColor;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vColor = aColor;
}
