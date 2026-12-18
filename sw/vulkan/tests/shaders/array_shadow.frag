#version 450
// G6.6j: 2D array depth compare (sampler2DArrayShadow, vec4 coordinate:
// u, v, layer, reference).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler2DArrayShadow uShadow;

void main() {
    float layer = floor(gl_FragCoord.y * 0.1875);
    float r = texture(uShadow, vec4(vUV, layer, 0.5));
    oColor = vec4(r, r, r, r);
}
