#version 450
// Core Vulkan 1.1 shaderDrawParameters full-value probe: passes the three
// int32 builtins to the fragment stage as flat integer varyings and shifts the
// primitive into a distinct column from gl_DrawIndex so indirect/multi-draw
// commands remain independently observable.
#extension GL_ARB_shader_draw_parameters : require
layout(location = 0) in vec2 aPos;
layout(location = 0) flat out int vBaseVertex;
layout(location = 1) flat out int vBaseInstance;
layout(location = 2) flat out int vDrawIndex;
void main() {
    int di = gl_DrawIDARB;
    gl_Position = vec4(aPos.x * 0.25 + (-0.75 + 0.5 * float(di)),
                       aPos.y * 0.25, 0.0, 1.0);
    vBaseVertex = gl_BaseVertexARB;
    vBaseInstance = gl_BaseInstanceARB;
    vDrawIndex = di;
}
