#version 450
// Vertex-stage BuiltIn Layer output (shaderOutputLayer /
// VK_EXT_shader_viewport_index_layer): per-primitive framebuffer layer.
#extension GL_ARB_shader_viewport_layer_array : require
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 2) in int aLayer;
layout(location = 0) out vec4 vColor;
void main() {
    gl_Position = aPos;
    gl_Layer = aLayer;
    vColor = aColor;
}
