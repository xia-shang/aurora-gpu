// shaderTerminateInvocation: OpTerminateInvocation terminates the invocation
// immediately (coverage zero); earlier side effects commit and later side
// effects do not execute.
#version 450
#extension GL_EXT_terminate_invocation : require
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0) buffer B {
    uint before;
    uint after;
} b;

void main() {
    if (gl_FragCoord.x < 1.5) {
        b.before = 7u;
        terminateInvocation;
    }
    b.after = uint(gl_FragCoord.x) + 10u;
    o_color = vec4(3.0);
}
