#version 450
layout(location = 0) in vec4 vColor;
layout(location = 1) in BlockIn {
    vec4 a;
    mat2 b;
} blk;
layout(location = 0) out vec4 oColor;
void main() {
    // member location 1 (vec4) and matrix column locations 2/3.
    oColor = vec4(blk.a.r, blk.b[0].x, blk.b[1].y, 1.0);
}
