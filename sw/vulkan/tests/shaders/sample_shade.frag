#version 450
// G6.5 sample-rate shading test: each channel proves one builtin/interpolation
// property. R is a band-quantised smooth varying evaluated at the sample
// position (robust against fixed-point/float quantisation), G/B are the
// sample position within the pixel, and A encodes the sample id.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    float v = vColor.r;
    float r = (v > 0.25 ? 0.25 : 0.0) +
              (v > 0.50 ? 0.25 : 0.0) +
              (v > 0.75 ? 0.25 : 0.0);
    float id = float(gl_SampleID);
    oColor = vec4(r, gl_SamplePosition.x, gl_SamplePosition.y,
                  (2.0 * id + 1.0) / 32.0);
}
