#version 450
// Flat integer varying breadth test. Tag 0 (left triangle's FIRST vertex) is
// red, tag 3 (right triangle's FIRST vertex) is green; any other tag is blue
// so a different provoking vertex (last is 2/5) fails loudly.
layout(location = 0) flat in int vTag;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vTag == 0 ? vec4(1.0, 0.0, 0.0, 1.0)
           : vTag == 3 ? vec4(0.0, 1.0, 0.0, 1.0)
                       : vec4(0.0, 0.0, 1.0, 1.0);
}
