#version 450
// G6.5h alpha-to-coverage threshold sweep: alpha increases across the eight
// columns (pixel-centre gl_FragCoord.x / 8) so one draw exercises every
// ordered sample-count threshold at 4x and 8x. RGB uses format endpoints.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 oColor;

void main() {
    float a = (gl_FragCoord.x / 8.0) * vColor.r;
    oColor = vec4(1.0, 0.0, 1.0, a);
}
