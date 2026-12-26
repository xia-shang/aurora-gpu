#version 450
// Minimal input-free fragment output used by capability/extension-only
// shaderDrawParameters pipeline-gating probes.
layout(location = 0) out vec4 oColor;
void main() { oColor = vec4(1.0, 0.0, 0.0, 1.0); }
