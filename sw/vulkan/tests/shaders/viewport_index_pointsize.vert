#version 450
// Combined BuiltIn PointSize (slot 16) + BuiltIn ViewportIndex (slot 32):
// exercises the dual-optional-slot vertex output record layout.
#extension GL_ARB_shader_viewport_layer_array : require
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 2) in int aViewport;
layout(location = 0) out vec4 vColor;
out gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
};
void main() {
    gl_Position = aPos;
    gl_PointSize = 2.0;
    gl_ViewportIndex = aViewport;
    vColor = aColor;
}
