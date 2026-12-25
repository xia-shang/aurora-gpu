#version 450
// Core Vulkan 1.1 multiview: gl_ViewIndex is available in the vertex stage.
#extension GL_EXT_multiview : enable
layout(location = 0) out vec3 vColor;
void main() {
    // Oversized fullscreen triangle from gl_VertexIndex without a branch:
    // (-1,-1), (3,-1), (-1,3) clipped to the full target.
    float x = float(int(gl_VertexIndex & 1) * 4 - 1);
    float y = float(int((gl_VertexIndex >> 1) & 1) * 4 - 1);
    gl_Position = vec4(x, y, 0.5, 1.0);
    vColor = vec3(float(gl_ViewIndex) * 0.25, 0.5, 0.0);
}
