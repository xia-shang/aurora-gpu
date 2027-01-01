#version 450
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) out vec4 vColor;
out gl_PerVertex {
    vec4 gl_Position;
    float gl_ClipDistance[1];
};
void main() {
    gl_Position = aPos;
    gl_ClipDistance[0] = aPos.x + aPos.y - 0.25;
    vColor = vec4(aPos.x * 0.5 + 0.5, aPos.y * 0.5 + 0.5, 0.5, 1.0);
}
