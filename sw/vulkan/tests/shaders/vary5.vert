#version 450
// G6.2e negative pipeline shader: vertex output interface for 5 non-flat
// locations. The fragment stage must reject the 5+ non-flat count loudly.
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aAttr;
layout(location = 0) out vec4 v0;
layout(location = 1) out vec4 v1;
layout(location = 2) out vec4 v2;
layout(location = 3) out vec4 v3;
layout(location = 4) out vec4 v4;
void main() {
    gl_Position = aPos;
    v0 = aAttr; v1 = aAttr; v2 = aAttr; v3 = aAttr; v4 = aAttr;
}
