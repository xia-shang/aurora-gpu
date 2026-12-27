#version 450
// Combined depth/stencil input attachment with separate aspect views of the
// same attachment index: depth in red, stencil in green.
layout(input_attachment_index = 0, set = 0, binding = 1)
uniform highp subpassInput inDepth;
layout(input_attachment_index = 0, set = 0, binding = 2)
uniform highp usubpassInput inStencil;
layout(location = 0) out vec4 outColor;

void main() {
    float d = subpassLoad(inDepth).x;
    uint s = subpassLoad(inStencil).x;
    outColor = vec4(d, float(s) / 255.0, 0.0, 1.0);
}
