#version 450
layout(location = 0) in vec4 aPos;
layout(location = 1) in float aSize;
layout(location = 0) out vec4 vColor;
out gl_PerVertex {
    vec4 gl_Position;
    float gl_PointSize;
};
void main() {
    gl_Position = aPos;
    gl_PointSize = aSize;
    vColor = vec4(1.0, 0.0, 0.0, 1.0);
}
