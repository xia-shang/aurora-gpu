#version 450
// Core Vulkan 1.1 shaderDrawParameters: gl_DrawIndex (GLSL gl_DrawIDARB)
// encoded as exact low-three-bit colour channels and also used to place the
// primitive in a distinct screen column so multi-draw/indirect commands can
// be checked independently.
#extension GL_ARB_shader_draw_parameters : require
layout(location = 0) in vec2 aPos;
layout(location = 0) flat out vec4 vColor;
void main() {
    int d = gl_DrawIDARB;
    gl_Position = vec4(aPos.x * 0.25 + (-0.75 + 0.5 * float(d)),
                       aPos.y * 0.25, 0.0, 1.0);
    vColor = vec4((d & 1) != 0 ? 1.0 : 0.0,
                  (d & 2) != 0 ? 1.0 : 0.0,
                  (d & 4) != 0 ? 1.0 : 0.0,
                  1.0);
}
