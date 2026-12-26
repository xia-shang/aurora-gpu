#version 450
// Core Vulkan 1.1 shaderDrawParameters: gl_BaseVertex encoded as exact 0/1
// colour channels (low three bits) so RefBackend and RTL outputs are
// byte-exact.  A non-indexed draw supplies firstVertex, an indexed draw
// supplies vertexOffset.
#extension GL_ARB_shader_draw_parameters : require
layout(location = 0) in vec2 aPos;
layout(location = 0) flat out vec4 vColor;
void main() {
    int v = gl_BaseVertexARB;
    gl_Position = vec4(aPos, 0.0, 1.0);
    vColor = vec4((v & 1) != 0 ? 1.0 : 0.0,
                  (v & 2) != 0 ? 1.0 : 0.0,
                  (v & 4) != 0 ? 1.0 : 0.0,
                  1.0);
}
