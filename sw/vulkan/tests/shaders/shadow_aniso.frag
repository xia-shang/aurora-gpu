#version 450
// G6.6p: shadow-compare anisotropy on 2D depth textures.  vUV.y is scaled by
// 0.25 so the screen-space derivative ratio is 4:1 and the TMU selects the
// rotated-ellipse tap budget while each tap is a 2x2 compare/PCF lookup.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 oColor;

layout(set = 0, binding = 0) uniform sampler2DShadow uShadow;

void main() {
    float r = texture(uShadow, vec3(vUV.x, vUV.y * 0.25, 0.5));
    oColor = vec4(r, r, r, r);
}
