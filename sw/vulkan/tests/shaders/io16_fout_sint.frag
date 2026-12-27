#version 450
// StorageInputOutput16 fragment-output probe: signed int16 scalar/vec2 outputs.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) out vec4 oColor;
layout(location = 1) out i16vec2 oVec;
layout(location = 2) out int16_t oScalar;
void main() {
    oColor = vec4(1.0, 1.0, 0.0, 1.0);
    oVec = i16vec2(int16_t(-2), int16_t(1234));
    oScalar = int16_t(-1234);
}
