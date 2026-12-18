#version 450
// G6.5h MRT alpha test: attachment 0 carries vColor.r; attachment 1 carries
// the complementary alpha to prove coverage uses attachment 0 only.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;

void main() {
    float a = vColor.r;
    o0 = vec4(1.0, 0.0, 1.0, a);
    o1 = vec4(0.0, 1.0, 0.0, 1.0 - a);
}
