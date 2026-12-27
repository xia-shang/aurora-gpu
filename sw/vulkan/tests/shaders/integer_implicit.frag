#version 450
// Implicit-LOD sampling of an integer sampled image lowers to the single-mip
// nearest integer TEX path (Vulkan requires nearest filtering and this ICD
// rejects integer mipLevels>1 at image/descriptor creation).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform usampler2D uTex;

void main() {
    if (texture(uTex, vUV).r == 0u) discard;
    oColor = vec4(1.0);
}
