#version 450
// Sampling with coordinates outside [0, 1] so the clamp/repeat address modes
// are observable: vUV*3-1 sweeps [-1, 2] over the attachment.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler2D uTex;

void main() {
    oColor = texture(uTex, vUV * 3.0 - 1.0);
}
