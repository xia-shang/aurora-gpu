#version 450
// G6.5h per-sample alpha-to-coverage interaction: sample 0 outputs alpha 0.25,
// other sample ids output 0.5. Under full sample shading this keeps samples
// 0/1 at 4x (and drops 2/3); under fractional shading the replicated record
// keeps only sample 0 because the threshold mask is a single bit.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    float a = (gl_SampleID == 0) ? 0.25 : 0.5;
    oColor = vec4(1.0, 0.0, 1.0, a * vColor.r);
}
