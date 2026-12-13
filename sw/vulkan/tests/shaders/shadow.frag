#version 450
// G6.6e depth-compare sampling: sampler2DShadow -> OpImageSampleDrefImplicitLod
// -> class-5 TEX with compareEnable.  The reference is 0.5 for every pixel.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2DShadow shadowMap;

void main() {
    float r = texture(shadowMap, vec3(vUV, 0.5));
    outColor = vec4(r, r, r, r);
}
