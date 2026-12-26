#version 450
// Flat integer varying breadth test. Tag 2 (left triangle's LAST vertex) is
// red, tag 5 (right triangle's LAST vertex) is green; any other tag is blue
// so a different provoking vertex (first is 0/3) fails loudly.
layout(location = 0) flat in int vTag;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vTag == 2 ? vec4(1.0, 0.0, 0.0, 1.0)
           : vTag == 5 ? vec4(0.0, 1.0, 0.0, 1.0)
                       : vec4(0.0, 0.0, 1.0, 1.0);
}
