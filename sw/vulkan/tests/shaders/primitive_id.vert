#version 450
// Bounded fragment gl_PrimitiveID test: position-only vertex stage.
layout(location = 0) in vec2 aPos;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
}
