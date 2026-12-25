#version 450
// EarlyFragmentTests gl_FragDepth writer: depth test/write happens with the
// interpolated depth before shading; the gl_FragDepth write has no effect.
layout(early_fragment_tests) in;
layout(location = 0) in vec3 vColor;
layout(location = 1) in float vDepth;
layout(location = 0) out vec4 oColor;
void main() {
    gl_FragDepth = vDepth;
    oColor = vec4(vColor, 1.0);
}
