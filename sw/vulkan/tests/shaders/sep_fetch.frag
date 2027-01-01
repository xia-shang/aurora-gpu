#version 450
// Separate texture + sampler with OpImageFetch: glslang emits OpSampledImage
// then OpImage extraction and texelFetch uses the image-only descriptor.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform texture2D uTex;
layout(set = 0, binding = 1) uniform sampler uSamp;

void main() {
    oColor = texelFetch(sampler2D(uTex, uSamp), ivec2(vUV * 8.0), 0);
}
