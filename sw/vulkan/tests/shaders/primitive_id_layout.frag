#version 450
// Fragment gl_PrimitiveID layout probe combined with a flat varying and the
// sample builtins: gl_SampleID/gl_SamplePosition reserve the 16-byte sample
// block at the end of the varying/derivative area and gl_PrimitiveID appends
// its own 16-byte block after that (preserving the sample block layout).
layout(location = 0) flat in vec4 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    int id = gl_PrimitiveID;
    float sid = float(gl_SampleID);
    vec2 sp = gl_SamplePosition;
    const float inv255 = 1.0 / 255.0;
    oColor = vec4(vColor.r + float(id & 255) * inv255 + sid * 0.0,
                  float((id >> 8) & 255) * inv255, sp.x, 1.0);
}
