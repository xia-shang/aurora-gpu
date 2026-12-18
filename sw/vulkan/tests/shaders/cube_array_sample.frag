#version 450
// G6.6k: cube-array sampling (samplerCubeArray, vec4 coordinate: direction +
// cube array index).  Rows 0..7 select cube 0, rows 8..15 cube 1.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform samplerCubeArray uTex;

void main() {
    oColor = texture(uTex, vec4(vUV.x * 8.0 - 4.0, vUV.y * 8.0 - 4.0,
                                9.0 - vUV.x * 8.0 - vUV.y * 8.0,
                                floor(gl_FragCoord.y * 0.125)));
}
