#version 450
// StorageInputOutput16 interpolated fragment input probe.  Push constant
// selection outputs the exact binary16 bit patterns of one component pair as
// RGBA8 bytes (low/high byte per half), letting the test verify rounding.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(push_constant) uniform PC { uint mode; } pc;
layout(location = 0) in f16vec4 vSmooth;
layout(location = 1) noperspective in f16vec4 vLin;
layout(location = 2) in float16_t vScalar;
layout(location = 3) noperspective in f16vec2 vVec2;
layout(location = 4) flat in float16_t vFlat;
layout(location = 0) out vec4 oColor;
void main() {
    uint a = 0u;
    uint b = 0u;
    if (pc.mode == 0u) {
        a = uint(float16BitsToUint16(vSmooth.x));
        b = uint(float16BitsToUint16(vSmooth.y));
    } else if (pc.mode == 1u) {
        a = uint(float16BitsToUint16(vSmooth.z));
        b = uint(float16BitsToUint16(vSmooth.w));
    } else if (pc.mode == 2u) {
        a = uint(float16BitsToUint16(vLin.x));
        b = uint(float16BitsToUint16(vLin.y));
    } else if (pc.mode == 3u) {
        a = uint(float16BitsToUint16(vLin.z));
        b = uint(float16BitsToUint16(vLin.w));
    } else if (pc.mode == 4u) {
        a = uint(float16BitsToUint16(vScalar));
        b = uint(float16BitsToUint16(vVec2.x));
    } else if (pc.mode == 5u) {
        a = uint(float16BitsToUint16(vVec2.y));
        b = uint(float16BitsToUint16(vFlat));
    }
    // Multiply by the binary32 representation of 1/255 (0x3B808081) instead
    // of FDIV, which the default RTL FPU does not implement.
    const float inv255 = 0.0039215688593685627;
    oColor = vec4(float(a & 0xFFu) * inv255,
                  float((a >> 8u) & 0xFFu) * inv255,
                  float(b & 0xFFu) * inv255,
                  float((b >> 8u) & 0xFFu) * inv255);
}
