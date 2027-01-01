#version 450
// Negative fixture: OpImageQueryLod cannot consume a flat-qualified varying
// (no interpolated screen-space gradient).
layout(location = 0) flat in highp vec3 vCoord;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform highp sampler2D uTex;

void main() {
    oColor = vec4(textureQueryLod(uTex, vCoord.xy), 0.0, 1.0);
}
