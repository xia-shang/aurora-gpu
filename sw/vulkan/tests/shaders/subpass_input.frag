#version 450
// G6.9g.2 bounded input-attachment sampling: read subpass input attachment 0
// at the current fragment and swap red/blue into the subpass colour output.
layout(input_attachment_index = 0, set = 0, binding = 1)
uniform subpassInput inColor;
layout(location = 0) out vec4 outColor;

void main() {
    vec4 c = subpassLoad(inColor);
    outColor = vec4(c.b, c.g, c.r, 1.0);
}
