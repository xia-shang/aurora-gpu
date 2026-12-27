#version 450
// gl_PointCoord point-sprite probe: R/G carry the point sprite's U/V.
layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 oColor;
void main() {
    oColor = vec4(gl_PointCoord.x, gl_PointCoord.y, 0.0, 1.0);
}
