#version 450
// Aurora textured-cube vertex shader.
//
// The Aurora SPIR-V subset has no matrix types, so the model-view-projection
// transform is passed as four vec4 push constants (16 floats, 64 bytes).  The
// per-face UV is a second vertex attribute, so the texture coordinate is
// interpolated perspective-correctly by the rasterizer and sampled by TEX in
// the fragment stage.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUV;

layout(location = 0) out vec2 vUV;

layout(push_constant) uniform PushConstants {
    vec4 row0;
    vec4 row1;
    vec4 row2;
    vec4 row3;
} mvp;

void main() {
    gl_Position = vec4(mvp.row0.x * aPos.x + mvp.row0.y * aPos.y +
                           mvp.row0.z * aPos.z + mvp.row0.w,
                       mvp.row1.x * aPos.x + mvp.row1.y * aPos.y +
                           mvp.row1.z * aPos.z + mvp.row1.w,
                       mvp.row2.x * aPos.x + mvp.row2.y * aPos.y +
                           mvp.row2.z * aPos.z + mvp.row2.w,
                       mvp.row3.x * aPos.x + mvp.row3.y * aPos.y +
                           mvp.row3.z * aPos.z + mvp.row3.w);
    vUV = aUV;
}
