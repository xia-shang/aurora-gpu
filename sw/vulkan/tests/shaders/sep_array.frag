#version 450
// Separate 2D-array texture + sampler with explicit Lod and ConstOffset.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform texture2DArray uTex;
layout(set = 0, binding = 1) uniform sampler uSamp;

void main() {
    oColor = textureLodOffset(sampler2DArray(uTex, uSamp),
                              vec3(vUV, 0.0), 0.0, ivec2(1, -1));
}
