#version 450
// Separate 3D volume texture + sampler.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform texture3D uTex;
layout(set = 0, binding = 1) uniform sampler uSamp;

void main() {
    oColor = texture(sampler3D(uTex, uSamp), vec3(vUV, 0.5));
}
