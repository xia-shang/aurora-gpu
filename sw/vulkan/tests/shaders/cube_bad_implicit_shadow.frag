#version 450
// G6.6k negative compiler case: implicit-LOD cube shadow sampling is rejected
// loudly (bounded cube shadow supports explicit Lod 0 only).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(set = 0, binding = 0) uniform samplerCubeShadow uShadow;
void main() {
    float r = texture(uShadow, vec4(vec3(vUV, 1.0), 0.5));
    oColor = vec4(r, r, r, r);
}
