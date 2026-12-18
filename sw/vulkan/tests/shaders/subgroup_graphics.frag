#version 450
// Negative case: subgroup operations/builtins are compute-only in this
// bounded wave32 mapping.  The compiler must reject them in a graphics stage.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(location = 0) out vec4 color;
void main() {
    uint lane = gl_SubgroupInvocationID;
    bool any = subgroupAny(lane == 0u);
    uint b = subgroupBallot(any).x;
    color = vec4(float(lane & 1u), float(b & 1u), 0.0, 1.0);
}
