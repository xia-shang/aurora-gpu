#version 450
// Bounded separate texture + sampler objects: OpImageSampleImplicitLod
// through OpSampledImage with distinct SAMPLED_IMAGE and SAMPLER bindings.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform texture2D uTex;
layout(set = 0, binding = 1) uniform sampler uSamp;

void main() {
    oColor = texture(sampler2D(uTex, uSamp), vUV);
}
