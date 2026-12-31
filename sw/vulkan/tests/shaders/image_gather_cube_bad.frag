#version 450
layout(location = 0) in vec3 vDir;
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform samplerCube cubeTex;
void main() { oColor = textureGather(cubeTex, vDir, 0); }
