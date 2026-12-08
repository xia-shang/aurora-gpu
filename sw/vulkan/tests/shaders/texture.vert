#version 450
// Texture-sampling test vertex shader: pass a screen position and a texture
// coordinate through unchanged.  The host supplies a full-screen quad so the
// interpolated vUV covers exactly [0, 1] across the attachment.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUV;

layout(location = 0) out vec2 vUV;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vUV = aUV;
}
