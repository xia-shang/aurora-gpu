#version 450
// Unfiltered texel fetch (OpImageFetch) from a 2D sampled image: the UV is
// scaled by the image size and truncated to integer coordinates.
//
// The coordinate expression is inline because the Aurora subset does not keep
// vector-typed Function variables (they would spill to memory).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler2D uTex;

void main() {
    oColor = texelFetch(uTex, ivec2(vUV * 8.0), 0);
}
