#version 450
// Negative case: five non-flat varying locations exceed the bounded four.
layout(location = 0) in vec4 v0;
layout(location = 1) in vec4 v1;
layout(location = 2) in vec4 v2;
layout(location = 3) in vec4 v3;
layout(location = 4) in vec4 v4;
layout(location = 0) out vec4 oColor;
void main() { oColor = vec4(v0.r + v1.g + v2.b + v3.a + v4.r); }
