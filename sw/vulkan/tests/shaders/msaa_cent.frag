#version 450
// G6.5i averaged-centroid value test fragment shader. Uses the interface of
// centroid.vert: loc0 centroid smooth, loc1 centroid noperspective, loc2
// smooth, loc3 centroid (host-side third non-flat location), loc4 flat.
layout(location = 0) centroid in vec4 vCentroid;
layout(location = 1) centroid noperspective in vec4 vCentLin;
layout(location = 2) in vec4 vSmooth;
layout(location = 3) centroid in vec4 vCentHost;
layout(location = 4) flat in vec4 vFlat;

layout(location = 0) out vec4 oColor;

#define BAND(x)                                                        \
    (((x) > 0.25 ? 0.25 : 0.0) + ((x) > 0.50 ? 0.25 : 0.0) +           \
     ((x) > 0.75 ? 0.25 : 0.0))

void main() {
    float r = BAND(vCentroid.r);
    float g = BAND(vCentLin.g);
    float b = BAND(vSmooth.b);
    float a = (vFlat.a > 0.5 ? 0.25 : 0.0) +
              (vCentHost.a > 0.5 ? 0.5 : 0.0);
    oColor = vec4(r, g, b, a);
}
