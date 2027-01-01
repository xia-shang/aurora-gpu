#version 450
// Implicit-LOD sampling of an integer sampled image lowers to the nearest-mip
// integer TEX.GRAD path (Vulkan requires nearest filtering and nearest
// mipmapMode; multi-mip RGBA8_UINT/SINT is supported with a packed ladder).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform usampler2D uTex;

void main() {
    if (texture(uTex, vUV).r == 0u) discard;
    oColor = vec4(1.0);
}
