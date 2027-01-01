#version 450
in float gl_ClipDistance[1];
layout(location = 0) out vec4 oColor;
void main() { oColor = vec4(gl_ClipDistance[0]); }
