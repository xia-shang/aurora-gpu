#version 450
// Interface block with a vec4 and a mat2 member (matrix columns occupy
// consecutive location slots) plus an ordinary varying.
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) out vec4 vColor;
layout(location = 1) out BlockOut {
    vec4 a;
    mat2 b;
} blk;
void main() {
    gl_Position = aPos;
    vColor = aColor;
    blk.a = aColor;
    blk.b = mat2(aColor.r, aColor.g, aColor.b, aColor.a);
}
