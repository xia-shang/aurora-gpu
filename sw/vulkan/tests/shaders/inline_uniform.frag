#version 450
layout(set = 0, binding = 0, std140) uniform FragInline {
    int r;
    int g;
    int b;
    int a;
} inb;
layout(location = 0) out vec4 outColor;
void main() {
    if (inb.r == 7 && inb.g == 9 && inb.b == 11 && inb.a == 255)
        outColor = vec4(0.0, 1.0, 0.0, 1.0);
    else
        outColor = vec4(1.0, 0.0, 0.0, 1.0);
}
