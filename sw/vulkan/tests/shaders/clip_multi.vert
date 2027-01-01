#version 450
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) out vec4 vColor;
out gl_PerVertex {
    vec4 gl_Position;
    float gl_ClipDistance[2];
};
void main() {
    gl_Position = aPos;
    vColor = aColor;
    gl_ClipDistance[0] = aPos.y;
    gl_ClipDistance[1] = -aPos.x;
}
