#version 450
// G6.9g.4 multi-subpass masked MRT writer: the right half writes the per-pixel
// pattern to attachment 0 and a constant to attachment 1; discarded left-half
// pixels leave prior attachment contents (loadOp LOAD vs CLEAR) observable.
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;

void main() {
    if (gl_FragCoord.x < 4.0) discard;
    out0 = vec4(gl_FragCoord.x / 8.0, gl_FragCoord.y / 4.0, 0.25, 1.0);
    out1 = vec4(0.75, 0.50, 0.25, 1.0);
}
