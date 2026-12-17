#version 450
// G6.5 sample mask test: expose gl_SampleMaskIn (R) and clear the odd sample
// bits through gl_SampleMask so only even covered samples are updated.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    int m = gl_SampleMaskIn[0];
    gl_SampleMask[0] = m & 0x55;
    float mf = float(m & 0xFF);
    oColor = vec4(mf / 256.0, 0.25, 0.5, 1.0);
}
