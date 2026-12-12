#version 450
// FrontFacing breadth test: red for front-facing, blue for back-facing.
layout(location = 0) out vec4 oColor;

void main() {
    oColor = gl_FrontFacing ? vec4(1.0, 0.0, 0.0, 1.0)
                            : vec4(0.0, 0.0, 1.0, 1.0);
}
