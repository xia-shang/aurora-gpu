#version 450
// Aurora cube demo fragment shader: the per-face colour is uniform across each
// face, so the interpolated varying is constant per triangle.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(vColor, 1.0);
}
