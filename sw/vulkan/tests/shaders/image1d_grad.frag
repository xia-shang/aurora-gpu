#version 450
// Bounded core 1D explicit-gradient sampling: four row bands select exact
// fractional LODs 0.5/1.5/2.5/3.5 via scalar 1D gradients (rho = d*width
// = 3/2 * 2^band, which maps to the documented fixed-point lodQ contract).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler1D uTex;

void main() {
    float band = floor(gl_FragCoord.y * 0.25);
    float d = band == 0.0 ? 0.1875 :
              (band == 1.0 ? 0.375 :
              (band == 2.0 ? 0.75 : 1.5));
    oColor = textureGrad(uTex, vUV.x, d, 0.0);
}
