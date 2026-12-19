#version 450
// G6.6o negative compiler case: implicit-LOD cube shadow still needs a
// fragment-input derivative source (gl_FragCoord has no gradient).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform samplerCubeShadow uShadow;
void main() {
    vec2 p = gl_FragCoord.xy * 0.01;
    float r = texture(uShadow, vec4(vec3(p, 1.0), 0.5));
    oColor = vec4(r, r, r, r);
}
