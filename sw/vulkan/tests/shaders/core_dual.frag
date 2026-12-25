#version 450
layout(push_constant) uniform PC { vec4 c0; vec4 c1; } pc;
layout(location = 0, index = 0) out vec4 out0;
layout(location = 0, index = 1) out vec4 out1;
void main() {
    out0 = pc.c0;
    out1 = pc.c1;
}
