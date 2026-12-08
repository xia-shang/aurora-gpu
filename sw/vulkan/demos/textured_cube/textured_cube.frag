#version 450
// Aurora textured-cube fragment shader: sample the procedurally generated
// checker texture at the perspective-corrected UV.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler2D uTex;

void main() {
    oColor = texture(uTex, vUV);
}
