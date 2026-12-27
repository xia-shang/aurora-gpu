#version 450
layout(location = 0, component = 0) in float vComp;
layout(location = 0) out vec4 oColor;
void main() {
    oColor = vec4(vComp);
}
