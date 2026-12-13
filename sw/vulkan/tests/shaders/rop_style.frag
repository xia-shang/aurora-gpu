#version 450
// G6.8 ROP v2 styled triangle: a constant half-transparent colour so the
// src-alpha blend mode and the per-channel write mask are observable.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(0.75, 0.25, 0.5, 0.5);
}
