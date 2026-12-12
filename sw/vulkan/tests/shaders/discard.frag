#version 450
// Discard / FragCoord breadth test: the left half of the target is killed.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    if (gl_FragCoord.x < 32.0) discard;
    oColor = vec4(1.0, 0.0, 0.0, 1.0);
}
