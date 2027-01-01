#version 450
layout(location = 0) in highp vec3 vCoord;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform highp sampler2DShadow uTex;

void main() {
    oColor = vec4(textureQueryLod(uTex, vCoord.xy), 0.0, 1.0);
}
