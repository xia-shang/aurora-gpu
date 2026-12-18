#version 450
// G6.6l: 3D volume sampling (sampler3D, vec3 coordinate).  The four
// row-bands select the four W slices at their centres: w = (band + 0.5)/4,
// so nearest picks slices 0..3 and linear blends across adjacent slices.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler3D uTex;

void main() {
    float w = (floor(gl_FragCoord.y * 0.25) + 0.5) * 0.25;
    oColor = texture(uTex, vec3(vUV, w));
}
