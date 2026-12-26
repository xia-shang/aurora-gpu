#version 450
// Fragment Read of BuiltIn ViewportIndex is intentionally unsupported in the
// bounded graphics compiler (no fragment record field carries it).
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 oColor;
void main() {
    oColor = vColor + vec4(float(gl_ViewportIndex) * 0.0);
}
