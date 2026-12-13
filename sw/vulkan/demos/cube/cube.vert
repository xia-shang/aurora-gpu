#version 450
// Aurora cube demo vertex shader.
//
// The demo keeps the model-view-projection transform as four vec4 push
// constants (16 floats, 64 bytes) and expands it into dot products by the
// shader: matrix types are supported by the compiler, but a mat4 push constant
// plus the staging-address pairs would not fit the AISA 23-GPR scalar budget.
// The C host computes the matrix with the Vulkan convention (right-handed,
// clip-space z in [0, 1]).
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

layout(location = 0) out vec3 vColor;

layout(push_constant) uniform PushConstants {
    vec4 row0;
    vec4 row1;
    vec4 row2;
    vec4 row3;
} mvp;

void main() {
    // No local vec4: the AISA subset cannot take an access chain into a
    // Function variable, so the dot products expand over aPos directly.
    gl_Position = vec4(mvp.row0.x * aPos.x + mvp.row0.y * aPos.y +
                           mvp.row0.z * aPos.z + mvp.row0.w,
                       mvp.row1.x * aPos.x + mvp.row1.y * aPos.y +
                           mvp.row1.z * aPos.z + mvp.row1.w,
                       mvp.row2.x * aPos.x + mvp.row2.y * aPos.y +
                           mvp.row2.z * aPos.z + mvp.row2.w,
                       mvp.row3.x * aPos.x + mvp.row3.y * aPos.y +
                           mvp.row3.z * aPos.z + mvp.row3.w);
    vColor = aColor;
}
