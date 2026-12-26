#version 450
// Bounded core 1D shadow compare sampling (sampler1DShadow).  GLSL spells the
// 1D shadow coordinate as vec3(u, 0, ref); the compiler lowers u to the
// descriptor U, V to 0, and ref to the separate depth-compare operand.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler1DShadow uTex;

void main() {
    float r = texture(uTex, vec3(vUV.x, 0.0, 0.5));
    oColor = vec4(r);
}
