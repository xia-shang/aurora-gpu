#version 450
// Multiview MSAA resolve test fragment stage: exact per-view binary32 values.
#extension GL_EXT_multiview : enable
layout(location = 0) out vec4 oColor;

void main() {
    oColor = vec4(float(gl_ViewIndex) * 0.25, 0.5,
                  float(gl_Layer) * 0.25, 1.0);
}
