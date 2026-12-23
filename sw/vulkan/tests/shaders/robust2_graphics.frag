// P3 compute/graphics robustness2 breadth: fragment-stage storage-buffer
// partial-vector access and out-of-range storage-image load/store guards.
#version 450
layout(location = 0) out vec4 oColor;

layout(std430, set = 0, binding = 0) readonly buffer In { uvec4 v[]; } src;
layout(std430, set = 0, binding = 1) buffer Dst { uvec4 v[]; } dst;
layout(rgba8, set = 0, binding = 2) uniform image2D img;

void main() {
    uvec4 x = src.v[0];
    dst.v[0] = x;
    vec4 bad = imageLoad(img, ivec2(4095, 4095));
    imageStore(img, ivec2(4095, 4095), vec4(1.0, 0.0, 1.0, 1.0));
    const float inv255 = 0.0039215686274509803;
    oColor = vec4(float(x.x) * inv255, float(x.y) * inv255,
                  float(x.z) * inv255, bad.r);
}
