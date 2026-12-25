#version 450
// Late-Z gl_FragDepth writer: the fragment shader replaces the interpolated
// clip depth with vDepth before the depth test/write.
layout(location = 0) in vec3 vColor;
layout(location = 1) in float vDepth;
layout(location = 0) out vec4 oColor;
void main() {
    gl_FragDepth = vDepth;
    oColor = vec4(vColor, 1.0);
}
