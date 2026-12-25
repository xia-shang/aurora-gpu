#version 450
// Vertex-fetch default-component probe: aPos is a vec4 shader input fed from
// a 2-component attribute (missing z/w must default to 0,1).
layout(location = 0) in vec4 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 0) out vec3 vColor;

void main() {
    gl_Position = aPos;
    vColor = aColor;
}
