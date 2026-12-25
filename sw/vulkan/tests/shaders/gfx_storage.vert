// vertexPipelineStoresAndAtomics: vertex-stage SSBO store, SSBO atomic and
// R32_UINT storage-image atomic.
#version 450
layout(location = 0) in vec4 position;
layout(location = 0) out vec4 vcolor;
layout(std430, set = 0, binding = 0) buffer VertexOut { uvec4 values[]; } vout;
layout(std430, set = 0, binding = 1) buffer VertexCount { uint count; } vcount;
layout(r32ui, set = 0, binding = 6) uniform uimage2D vimage;
void main() {
    uint idx = uint(gl_VertexIndex);
    gl_Position = position;
    vcolor = vec4(float(idx) * 0.125, 0.25, 0.5, 1.0);
    vout.values[idx] = uvec4(idx, idx + 1u, idx + 2u, 0x600DF00Du);
    atomicAdd(vcount.count, 1u);
    imageAtomicAdd(vimage, ivec2(int(idx), 0), 1u);
}
