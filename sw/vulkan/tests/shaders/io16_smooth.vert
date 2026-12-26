#version 450
// StorageInputOutput16 interpolated vertex output probe: four non-flat
// binary16 locations (smooth/noperspective, vec4/scalar/vec2) plus one flat
// binary16 location.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aAttr;
layout(location = 0) smooth out f16vec4 vSmooth;
layout(location = 1) noperspective out f16vec4 vLin;
layout(location = 2) smooth out float16_t vScalar;
layout(location = 3) noperspective out f16vec2 vVec2;
layout(location = 4) flat out float16_t vFlat;
void main() {
    gl_Position = aPos;
    // Convert once and share the packed value across all locations.
    f16vec4 h = f16vec4(aAttr);
    vSmooth = h;
    vLin = h;
    vScalar = h.x;
    vVec2 = f16vec2(h.y, h.z);
    vFlat = h.w;
}
