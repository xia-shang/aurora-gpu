#version 450
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform sampler3D uTex;
void main() { oColor = texture(uTex, vec3(vUV, 0.5)); }
