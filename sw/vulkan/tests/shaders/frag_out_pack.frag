#version 450
// Pack scalar/vec2/vec4 outputs into the four component words of Location 0.
layout(location = 0, component = 0) out float oR;
layout(location = 0, component = 1) out vec2 oGB;
layout(location = 0, component = 3) out float oA;
layout(location = 1, component = 0) out vec2 o1;
void main() {
    oR = 0.25;
    oGB = vec2(0.5, 0.75);
    oA = 1.0;
    o1 = vec2(0.125, 0.375);
}
