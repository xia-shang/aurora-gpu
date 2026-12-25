// fragmentStoresAndAtomics: fragment-stage SSBO store, SSBO atomic,
// R32_UINT storage-image atomic and RGBA8 storage-image store.
#version 450
layout(location = 0) in vec4 vcolor;
layout(location = 0) out vec4 ocolor;
layout(std430, set = 0, binding = 2) buffer FragOut { uvec4 values[]; } fout;
layout(std430, set = 0, binding = 3) buffer FragCount { uint count; } fcount;
layout(r32ui, set = 0, binding = 4) uniform uimage2D fimage;
layout(rgba8, set = 0, binding = 5) uniform image2D color_image;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uint idx = uint(p.y * 7 + p.x);
    uint old = imageAtomicAdd(fimage, p, 1u);
    fout.values[idx] = uvec4(7u, old, idx, 0x12345678u);
    atomicAdd(fcount.count, 1u);
    imageStore(color_image, p, vec4(0.25, float(old), 0.5, 1.0));
    ocolor = vec4(0.25, 0.5, 0.75, 1.0);
}
