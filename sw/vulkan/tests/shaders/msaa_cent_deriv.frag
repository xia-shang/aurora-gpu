#version 450
// G6.5i centroid-derivative test fragment shader: dFdx/dFdy/fwidth of
// centroid-qualified smooth and noperspective inputs evaluate the unqualified
// interpolation plane at the fragment anchor (pixel centre, or selected sample
// position under sample shading). Alpha is a constant 0.5 so the same shader
// can exercise alpha-to-coverage against the derivative output bands.
layout(location = 0) centroid in vec4 vCentroid;
layout(location = 1) centroid noperspective in vec4 vCentLin;

layout(location = 0) out vec4 oColor;

#define BAND(x)                                                        \
    (((x) > 0.10 ? 0.10 : 0.0) + ((x) > 0.25 ? 0.15 : 0.0) +           \
     ((x) > 0.50 ? 0.25 : 0.0))

void main() {
    oColor = vec4(BAND(abs(dFdx(vCentroid.r))),
                  BAND(abs(dFdy(vCentroid.g))),
                  BAND(fwidth(vCentLin.b)),
                  0.5);
}
