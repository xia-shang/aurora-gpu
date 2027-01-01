#version 450
// Per-primitive Layer selection without vertex buffers: six full-screen
// vertices per layer 0..3, then two out-of-range primitives (layer -1 and 4)
// that must be discarded (framebuffer values stay untouched).
#extension GL_ARB_shader_viewport_layer_array : require
layout(location = 0) out vec4 vColor;
void main() {
    int layer = gl_VertexIndex / 6;
    int k = gl_VertexIndex % 6;
    float x = (k == 1 || k == 2 || k == 4) ? 1.0 : -1.0;
    float y = (k == 2 || k == 4 || k == 5) ? 1.0 : -1.0;
    vec3 col = vec3(float(layer) * 0.25, 0.5, 0.25);
    if (gl_VertexIndex >= 24) {
        int bad = (gl_VertexIndex - 24) / 6;
        layer = (bad == 0) ? -1 : 4;
        col = vec3(1.0, 0.0, 0.0);
    }
    gl_Layer = layer;
    gl_Position = vec4(x, y, 0.5, 1.0);
    vColor = vec4(col, 1.0);
}
