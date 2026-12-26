#version 450
// Instanced gl_PrimitiveID test: place the same two triangles in one of three
// screen columns from gl_InstanceIndex (draw firstInstance = 2), so every
// instance must reset gl_PrimitiveID to 0/1 independently of firstInstance.
layout(location = 0) in vec2 aPos;

void main() {
    const float shift = (float(gl_InstanceIndex) - 3.0) * 0.625;
    gl_Position = vec4(aPos.x + shift, aPos.y, 0.0, 1.0);
}
