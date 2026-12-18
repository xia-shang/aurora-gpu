#version 450
// G6.6j: 2D array sampling (sampler2DArray, vec3 coordinate).
// The layer coordinate selects one of three bands of the 16x16 attachment;
// vUV supplies the (u, v) coordinate so the sampler filters inside one layer
// only.  gl_FragCoord.y * 0.1875 (= 3/16) yields layers 0/1/2 for
// y-centres 0.5..15.5 (rows 0-4, 5-10, 11-15).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler2DArray uTex;

void main() {
    float layer = floor(gl_FragCoord.y * 0.1875);
    oColor = texture(uTex, vec3(vUV, layer));
}
