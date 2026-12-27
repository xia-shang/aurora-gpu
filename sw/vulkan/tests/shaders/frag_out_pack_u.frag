#version 450
// Pack unsigned integer outputs into the four component words of Location 0.
layout(location = 0, component = 0) out uint oR;
layout(location = 0, component = 1) out uvec2 oGB;
layout(location = 0, component = 3) out uint oA;
void main() {
    oR = 1u;
    oGB = uvec2(2u, 3u);
    oA = 4u;
}
