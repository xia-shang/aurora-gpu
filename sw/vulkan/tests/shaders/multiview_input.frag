#version 450
// Core Vulkan 1.1 multiview input attachment: subpassLoad reads the input
// attachment layer matching gl_ViewIndex/gl_Layer for the view being drawn.
#extension GL_EXT_multiview : enable
layout(location = 0) in vec3 vColor;
layout(input_attachment_index = 0, set = 0, binding = 0)
uniform highp subpassInput inColor;
layout(location = 0) out vec4 outColor;

void main() {
    vec4 c = subpassLoad(inColor);
    outColor = vec4(c.r, vColor.r, c.b, 1.0);
}
