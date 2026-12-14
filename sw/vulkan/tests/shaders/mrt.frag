#version 450
// G6.9 MRT fragment shader: four independent colour outputs at locations 0..3.
// Locations 0..2 are constants; location 3 varies with gl_FragCoord so the
// differential test covers both constant and interpolated/fragment-varying
// values. Values are chosen so every attachment differs byte-for-byte.
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(location = 2) out vec4 out2;
layout(location = 3) out vec4 out3;

void main() {
    out0 = vec4(0.25, 0.50, 0.75, 1.00);
    out1 = vec4(0.50, 0.25, 1.00, 0.50);
    out2 = vec4(0.10, 0.20, 0.30, 0.40);
    out3 = vec4(gl_FragCoord.x / 32.0, gl_FragCoord.y / 32.0, 0.75, 0.50);
}
