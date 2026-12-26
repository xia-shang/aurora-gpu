#version 450
// VK_EXT_index_type_uint8 instancing proof: gl_InstanceIndex drives both a
// horizontal offset and an exact per-instance colour (red for instance 0,
// green for instance 1) so the two instances are independently observable.
layout(location = 0) in vec4 aPos;

layout(location = 0) out vec4 vColor;

void main() {
    float idx = float(gl_InstanceIndex);
    gl_Position = vec4(aPos.xy * 0.5 + vec2(idx * 0.5, 0.0), 0.0, 1.0);
    vColor = vec4(1.0 - idx, idx, 0.0, 1.0);
}
