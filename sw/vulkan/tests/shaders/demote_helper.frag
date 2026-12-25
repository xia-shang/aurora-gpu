// shaderDemoteToHelperInvocation: a demoted invocation remains active and
// observes HelperInvocation/OpIsHelperInvocationEXT = true, but its later
// memory side effects (SSBO store, atomic) are suppressed.
#version 450
#extension GL_EXT_demote_to_helper_invocation : require
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0) buffer B {
    uint stored;
    uint atomics;
} b;

void demote_first_lane() {
    if (gl_FragCoord.x < 1.5) demote;
}

void store_and_atomic() {
    b.stored = uint(gl_FragCoord.x) + 10u;
    atomicAdd(b.atomics, 1u);
}

void main() {
    demote_first_lane();
    bool is_helper = gl_HelperInvocation || helperInvocationEXT();
    store_and_atomic();
    o_color = is_helper ? vec4(1.0) : vec4(2.0);
}
