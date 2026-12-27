#version 450
// StorageInputOutput16 fragment-output probe: float16 scalar/vec2 outputs.
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(location = 0) out vec4 oColor;
layout(location = 1) out f16vec2 oVec;
layout(location = 2) out float16_t oScalar;
void main() {
    oColor = vec4(1.0, 0.0, 1.0, 1.0);
    oVec = f16vec2(1.5hf, -0.25hf);
    oScalar = -0.5hf;
}
