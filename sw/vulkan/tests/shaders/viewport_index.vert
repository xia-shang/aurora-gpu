#version 450
// Core Vulkan 1.2 shaderOutputViewportIndex: the vertex shader writes the
// per-primitive BuiltIn ViewportIndex selecting a viewport/scissor slot.
#extension GL_ARB_shader_viewport_layer_array : require
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 2) in int aViewport;
layout(location = 0) out vec4 vColor;
void main() {
    gl_Position = aPos;
    gl_ViewportIndex = aViewport;
    vColor = aColor;
}
