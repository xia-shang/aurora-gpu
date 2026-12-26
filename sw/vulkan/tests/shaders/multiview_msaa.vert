#version 450
// Multiview MSAA resolve test vertex stage: no interpolated varyings, so the
// fragment output depends only on gl_ViewIndex/gl_Layer bits.
#extension GL_EXT_multiview : enable
void main() {
    float x = float(int(gl_VertexIndex & 1) * 4 - 1);
    float y = float(int((gl_VertexIndex >> 1) & 1) * 4 - 1);
    gl_Position = vec4(x, y, 0.5, 1.0);
}
