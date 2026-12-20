#version 450
// G6.6r: 3D shadow compare source.  The test patches OpTypeImage from 2D to
// 3D (Depth=1) and the Dref operand to the 0.5 constant, yielding an
// OpImageSampleDrefImplicitLod over sampler3D-like depth coordinates.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler2DShadow uShadow;

void main() {
    float w = (floor(gl_FragCoord.y * 0.25) + 0.5) * 0.25;
    float r = texture(uShadow, vec3(vUV, w));
    oColor = vec4(r, r, r, r);
}
