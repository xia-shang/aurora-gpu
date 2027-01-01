#version 450
// Combined BuiltIn PointSize + ViewportIndex + Layer output layout:
// PointSize slot 16, ViewportIndex slot 32, Layer slot 48, varyings 64.
#extension GL_ARB_shader_viewport_layer_array : require
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 2) in int aLayer;
layout(location = 3) in int aViewport;
layout(location = 0) out vec4 vColor;
out gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
};
void main() {
    gl_Position = aPos;
    gl_PointSize = 2.0;
    gl_Layer = aLayer;
    gl_ViewportIndex = aViewport;
    vColor = aColor;
}
