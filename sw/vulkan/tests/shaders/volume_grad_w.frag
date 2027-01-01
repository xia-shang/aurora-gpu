#version 450
// Bounded explicit 3D Grad with only a W derivative (0.5 * depth 4 -> LOD 1).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler3D uTex;

void main() {
    oColor = textureGrad(uTex, vec3(vUV.x, vUV.y, 0.5),
                         vec3(0.0, 0.0, 0.5), vec3(0.0));
}
