#version 450
layout(location = 0) in highp vec3 vCoord;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform highp samplerCubeArrayShadow uTex;

void main() {
    oColor = vec4(textureQueryLod(uTex, vCoord), 0.0, 1.0);
}
