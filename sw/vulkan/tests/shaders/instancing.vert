#version 450
// G6.10 instancing: a per-vertex triangle plus a per-instance vec4 fetched
// with a divisor. gl_InstanceIndex is independent of the divisor so pairs
// sharing an instance record still differ in colour.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec4 aInstance;

layout(location = 0) out vec3 vColor;

void main() {
    gl_Position = vec4(aPos * 0.25 + aInstance.xy, 0.0, 1.0);
    vColor = vec3(aInstance.z, float(gl_InstanceIndex) * 0.0625,
                  aColor.r * 0.5 + 0.25);
}
