#version 450
// Aurora Vulkan graphics demo vertex shader.
//
// The Aurora graphics subset consumes this through the normal SPIR-V pipeline:
//   * vertex inputs are location-decorated attributes fetched by the
//     fixed-function input assembler into a canonical vec4 record;
//   * gl_Position is the clip-space position consumed by the software
//     rasterizer (perspective divide + viewport transform);
//   * location-decorated outputs are interpolated per fragment.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;

layout(location = 0) out vec3 vColor;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vColor = aColor;
}
