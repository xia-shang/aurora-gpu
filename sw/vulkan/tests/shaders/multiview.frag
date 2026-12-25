#version 450
// Core Vulkan 1.1 multiview: fragment gl_ViewIndex and the fragment gl_Layer
// input both identify the view/layer being rendered.
#extension GL_EXT_multiview : enable
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;
void main() {
    oColor = vec4(vColor.r, vColor.g, float(gl_Layer) * 0.25, 1.0);
}
