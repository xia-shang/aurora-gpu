#version 450
// Bounded depth input-attachment read: subpassLoad returns the depth value in
// .x; write it to the colour target for verification.
layout(input_attachment_index = 0, set = 0, binding = 1)
uniform highp subpassInput inDepth;
layout(location = 0) out vec4 outColor;

void main() {
    float d = subpassLoad(inDepth).x;
    outColor = vec4(d, 0.0, 0.0, 1.0);
}
