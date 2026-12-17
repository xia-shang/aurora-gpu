#version 450
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform samplerCube uTex;
void main() { oColor = texture(uTex, vec3(vUV, 1.0)); }
