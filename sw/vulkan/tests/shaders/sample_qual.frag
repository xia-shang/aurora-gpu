#version 450
// G6.5 Sample interpolation qualifier test: the input is decorated Sample, so
// the fragment shader must run once per covered sample (at the sample position)
// even when the pipeline's sampleShadingEnable state is false.
layout(location = 0) sample in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    float r = (vColor.r > 0.25 ? 0.25 : 0.0) +
              (vColor.r > 0.50 ? 0.25 : 0.0) +
              (vColor.r > 0.75 ? 0.25 : 0.0);
    float id = float(gl_SampleID);
    oColor = vec4(r, gl_SamplePosition.x, gl_SamplePosition.y,
                  (2.0 * id + 1.0) / 32.0);
}
