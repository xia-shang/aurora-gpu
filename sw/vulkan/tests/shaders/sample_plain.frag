#version 450
// G6.5 non-sample-shaded control: same band-quantized smooth varying as
// sample_shade.frag, but without SampleId/SamplePosition builtins so the
// pipeline's sampleShadingEnable state alone selects per-pixel vs per-sample
// invocation.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    float v = vColor.r;
    float r = (v > 0.25 ? 0.25 : 0.0) +
              (v > 0.50 ? 0.25 : 0.0) +
              (v > 0.75 ? 0.25 : 0.0);
    oColor = vec4(r, 0.5, 0.5, 1.0 / 32.0);
}
