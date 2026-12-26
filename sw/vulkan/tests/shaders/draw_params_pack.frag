#version 450
// Pack the flat BaseVertex/BaseInstance/DrawIndex low bytes into RGBA8
// channels (alpha carries sign flags plus 128 so covered pixels are visible).
layout(location = 0) flat in int vBaseVertex;
layout(location = 1) flat in int vBaseInstance;
layout(location = 2) flat in int vDrawIndex;
layout(location = 0) out vec4 oColor;
void main() {
    const float inv255 = 1.0 / 255.0;
    int bv = vBaseVertex;
    int bi = vBaseInstance;
    int di = vDrawIndex;
    int flags = (bv < 0 ? 1 : 0) | (bi < 0 ? 2 : 0) | (di < 0 ? 4 : 0);
    oColor = vec4(float(bv & 255) * inv255,
                  float(bi & 255) * inv255,
                  float(di & 255) * inv255,
                  float(128 + flags) * inv255);
}
