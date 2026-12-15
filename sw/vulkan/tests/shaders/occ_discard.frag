#version 450
// G6.9b occlusion-query discard test: discard the left 8 pixel columns so the
// passed-fragment count is deterministic for a full-screen draw (kW - 8) * kH.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    if (gl_FragCoord.x < 8.0) discard;
    oColor = vec4(vColor, 1.0);
}
