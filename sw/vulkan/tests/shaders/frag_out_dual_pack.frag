#version 450
// Dual-source outputs packed by Component at Location 0.
layout(location = 0, index = 0, component = 0) out float s0r;
layout(location = 0, index = 0, component = 1) out float s0g;
layout(location = 0, index = 0, component = 2) out float s0b;
layout(location = 0, index = 0, component = 3) out float s0a;
layout(location = 0, index = 1, component = 0) out float s1r;
layout(location = 0, index = 1, component = 1) out float s1g;
layout(location = 0, index = 1, component = 2) out float s1b;
layout(location = 0, index = 1, component = 3) out float s1a;
void main() {
    s0r = 0.1;
    s0g = 0.2;
    s0b = 0.3;
    s0a = 0.4;
    s1r = 0.5;
    s1g = 0.6;
    s1b = 0.7;
    s1a = 0.8;
}
