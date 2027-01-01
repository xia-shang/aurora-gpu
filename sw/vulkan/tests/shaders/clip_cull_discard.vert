#version 450
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 0) out vec4 vColor;
out gl_PerVertex {
    vec4 gl_Position;
    float gl_CullDistance[1];
};
void main() {
    gl_Position = aPos;
    vColor = aColor;
    // Red primitives (r > 0.5) are discarded by a negative cull distance;
    // green primitives survive with a positive one.
    gl_CullDistance[0] = (aColor.r > 0.5) ? -1.0 : 0.5;
}
