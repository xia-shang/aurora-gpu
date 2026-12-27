#version 450
// StorageInputOutput16 fragment-output probe: unsigned uint16 scalar/vec2 outputs.
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) out vec4 oColor;
layout(location = 1) out u16vec2 oVec;
layout(location = 2) out uint16_t oScalar;
void main() {
    oColor = vec4(0.0, 1.0, 1.0, 1.0);
    oVec = u16vec2(uint16_t(60000u), uint16_t(2u));
    oScalar = uint16_t(65532u);
}
