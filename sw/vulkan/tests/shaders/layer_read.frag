#version 450
// Fragment BuiltIn Layer input reports the primitive's selected layer.
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 oColor;
void main() {
    oColor = vec4(vColor.r, vColor.g, float(gl_Layer) / 8.0, 1.0);
}
