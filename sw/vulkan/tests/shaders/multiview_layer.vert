#version 450
// Pre-rasterization Layer output requires the shaderOutputLayer /
// VK_EXT_shader_viewport_layer_array feature, which is not advertised.
#extension GL_ARB_shader_viewport_layer_array : enable
void main() {
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    gl_Layer = 0;
}
