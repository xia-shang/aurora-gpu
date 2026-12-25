// Simple full-screen vertex position pass-through for early-fragment tests.
#version 450
layout(location = 0) in vec4 position;
void main() { gl_Position = position; }
