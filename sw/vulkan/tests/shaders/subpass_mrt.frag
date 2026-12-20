#version 450
// G6.9g.2 multi-subpass MRT writer: output 0 varies per pixel so a later
// subpass input-attachment read can be checked pixel-for-pixel; output 1 is a
// constant written to the preserved attachment.
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;

void main() {
    out0 = vec4(gl_FragCoord.x / 8.0, gl_FragCoord.y / 4.0, 0.25, 1.0);
    out1 = vec4(0.75, 0.50, 0.25, 1.0);
}
