#version 450
// Bounded core 1D array shadow compare sampling (sampler1DArrayShadow).  Two
// row bands select layers 0/1; the vec3 coordinate is (u, layer, ref).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler1DArrayShadow uTex;

void main() {
    float layer = floor(gl_FragCoord.y * 0.125);
    float r = texture(uTex, vec3(vUV.x, layer, 0.5));
    oColor = vec4(r);
}
