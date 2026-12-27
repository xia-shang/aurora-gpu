#version 450
// Bounded stencil input-attachment read: usubpassInput subpassLoad returns the
// stencil byte in .x.
layout(input_attachment_index = 0, set = 0, binding = 1)
uniform highp usubpassInput inStencil;
layout(location = 0) out vec4 outColor;

void main() {
    uint s = subpassLoad(inStencil).x;
    outColor = vec4(float(s) / 255.0, 0.0, 0.0, 1.0);
}
