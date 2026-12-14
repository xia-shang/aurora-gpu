#version 450
// G6.12 MRT + MSAA differential fragment shader: four RGBA8 outputs derived
// from the interpolated vertex colour so the far (red) and near (green)
// rectangles write distinct per-target colours at the shared edge.
layout(location = 0) in vec3 vColor;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;

void main() {
    o0 = vec4(vColor, 1.0);
    o1 = vec4(vColor.g, vColor.b, vColor.r, 0.5);
    o2 = vec4(vColor.b, vColor.r, vColor.g, 0.75);
    o3 = vec4(vColor.r, vColor.g, vColor.b, 0.25);
}
