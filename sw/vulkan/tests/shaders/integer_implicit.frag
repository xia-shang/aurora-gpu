#version 450
// Negative test: implicit-LOD sampling of an integer sampled image is not
// supported (integer formats have no filtering/mip LOD) and must fail loudly
// at pipeline creation.  The smooth fragment UV makes the derivative path
// available, so the rejection comes from the integer sampled type.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform usampler2D uTex;

void main() {
    if (texture(uTex, vUV).r == 0u) discard;
    oColor = vec4(1.0);
}
