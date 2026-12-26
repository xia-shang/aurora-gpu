#version 450
// Core Vulkan 1.1 shaderDrawParameters combined probe: gl_DrawIndex shifts the
// primitive into a distinct column, while colour channels carry BaseVertex bit
// 0, BaseInstance bit 0 and DrawIndex bit 0.
#extension GL_ARB_shader_draw_parameters : require
layout(location = 0) in vec2 aPos;
layout(location = 0) flat out vec4 vColor;
void main() {
    int bv = gl_BaseVertexARB;
    int bi = gl_BaseInstanceARB;
    int di = gl_DrawIDARB;
    gl_Position = vec4(aPos.x * 0.25 + (-0.75 + 0.5 * float(di)),
                       aPos.y * 0.25, 0.0, 1.0);
    vColor = vec4((bv & 1) != 0 ? 1.0 : 0.0,
                  (bi & 1) != 0 ? 1.0 : 0.0,
                  (di & 1) != 0 ? 1.0 : 0.0,
                  1.0);
}
