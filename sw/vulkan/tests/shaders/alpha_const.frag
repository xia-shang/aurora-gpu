#version 450
// G6.5h constant-alpha fragment: vertex colour R carries the source alpha.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(1.0, 0.0, 1.0, vColor.r);
}
