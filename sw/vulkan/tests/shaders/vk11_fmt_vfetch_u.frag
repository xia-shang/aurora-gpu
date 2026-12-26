#version 450
layout(location = 0) flat in uvec4 vValue;
layout(location = 0) out vec4 oColor;
void main() { oColor = vec4(float(vValue.x), float(vValue.y), float(vValue.z), float(vValue.w)); }
