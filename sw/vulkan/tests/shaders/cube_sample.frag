#version 450
// G6.6k: cube sampling (samplerCube, vec3 direction).  The affine direction
// field spans all six face cones across the 16x16 target and keeps every
// component linear in vUV so implicit LOD derivatives are derivable.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCube uTex;

void main() {
    oColor = texture(uTex, vec3(vUV.x * 8.0 - 4.0, vUV.y * 8.0 - 4.0,
                                9.0 - vUV.x * 8.0 - vUV.y * 8.0));
}
