#version 450
// Vertex stage using a push-constant mat3 (common GLSL usage: a normal or
// model matrix applied to a vertex).  Column-major matrix layout and
// matrix*vector lowering are exercised together with the graphics staging ABI.
// A mat4 push constant would keep 16 matrix elements plus the staging-address
// pairs live, which exceeds the AISA 23-GPR scalar budget; mat3 fits.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

layout(location = 0) out vec3 vColor;

layout(push_constant) uniform Push {
    mat3 normal;
} pc;

void main() {
    gl_Position = vec4(pc.normal * aPos, 1.0);
    vColor = aColor;
}
