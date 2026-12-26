#version 450
// Fragment gl_PrimitiveID (BuiltIn PrimitiveId, signed int input) encoded as
// exact RGBA8 bytes in the fragment colour: R=id&255, G=(id>>8)&255,
// B=(id>>16)&255, A=255 for covered fragments (a clear pixel has A=0).  The
// RefBackend and RTL ROP pack the same float values through the shared
// unorm8 rounding contract, so distinct primitive IDs are byte-visible.
layout(location = 0) out vec4 oColor;

void main() {
    int id = gl_PrimitiveID;
    // Multiply by the float32 1/255 constant (no FDIV: the RTL FPU does not
    // implement division). The shared unorm8 rounding restores exact bytes.
    const float inv255 = 1.0 / 255.0;
    oColor = vec4(float(id & 255) * inv255,
                  float((id >> 8) & 255) * inv255,
                  float((id >> 16) & 255) * inv255,
                  1.0);
}
