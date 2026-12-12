#version 450
// Flat integer varying breadth test: tag 0 is red, any other tag is green.
layout(location = 0) flat in int vTag;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vTag == 0 ? vec4(1.0, 0.0, 0.0, 1.0)
                       : vec4(0.0, 1.0, 0.0, 1.0);
}
