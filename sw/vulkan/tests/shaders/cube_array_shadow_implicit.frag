#version 450
// G6.6o: implicit-LOD cube-array shadow compare (samplerCubeArrayShadow).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCubeArrayShadow uShadow;

void main() {
    float r = texture(uShadow,
                      vec4(vUV.x * 8.0 - 4.0, vUV.y * 8.0 - 4.0,
                           9.0 - vUV.x * 8.0 - vUV.y * 8.0, 0.0),
                      0.5);
    oColor = vec4(r, r, r, r);
}
