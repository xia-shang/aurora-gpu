#!/usr/bin/env bash
# Verify spirv2aisa rejects constructs outside the documented subset with a
# clear diagnostic (never silently miscompiles).
#
# usage: reject_unsupported.sh <spirv2aisa> <valid-vecadd.spv> <workdir>
set -euo pipefail

SPIRV2AISA="$1"
VALID_SPV="$2"
WORKDIR="$3"
GLSLANG="${AURORA_GLSLANG:-glslangValidator}"
mkdir -p "$WORKDIR"

fail() { printf 'reject_unsupported: FAIL: %s\n' "$*" >&2; exit 1; }

# 1. Images/samplers are outside the compute subset.
cat > "$WORKDIR/bad_image.comp" <<'GLSL'
#version 450
layout(local_size_x = 32) in;
layout(binding = 0) uniform sampler2D tex;
layout(std430, binding = 0) buffer Out { float v[]; };
void main() {
    v[gl_GlobalInvocationID.x] = texture(tex, vec2(0.5)).x;
}
GLSL
"$GLSLANG" -V --target-env vulkan1.1 "$WORKDIR/bad_image.comp" \
    -o "$WORKDIR/bad_image.spv" >/dev/null
if "$SPIRV2AISA" "$WORKDIR/bad_image.spv" -o "$WORKDIR/bad_image.bin" \
    2>"$WORKDIR/bad_image.err"; then
    fail "image sampler shader was accepted"
fi
grep -Eqi "unsupported|not supported" "$WORKDIR/bad_image.err" ||
    fail "image rejection has no clear diagnostic: $(cat "$WORKDIR/bad_image.err")"

# 2. Integer division has no AISA instruction.
cat > "$WORKDIR/bad_div.comp" <<'GLSL'
#version 450
layout(local_size_x = 32) in;
layout(std430, binding = 0) buffer Out { int v[]; };
layout(push_constant) uniform PC { int d; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    v[i] = int(i) / pc.d;
}
GLSL
"$GLSLANG" -V --target-env vulkan1.1 "$WORKDIR/bad_div.comp" \
    -o "$WORKDIR/bad_div.spv" >/dev/null
if "$SPIRV2AISA" "$WORKDIR/bad_div.spv" -o "$WORKDIR/bad_div.bin" \
    2>"$WORKDIR/bad_div.err"; then
    fail "integer division shader was accepted"
fi
grep -qi "division" "$WORKDIR/bad_div.err" ||
    fail "division rejection has no clear diagnostic"

# 3. Static non-uniform branch rejection (opt-in).
if "$SPIRV2AISA" "$VALID_SPV" -o "$WORKDIR/divergence.bin" \
    --reject-divergent-branches 2>"$WORKDIR/divergence.err"; then
    fail "non-uniform branch was accepted with --reject-divergent-branches"
fi
grep -qi "uniform" "$WORKDIR/divergence.err" ||
    fail "divergence rejection has no clear diagnostic"

# 4. Garbage input.
printf 'not spirv at all' > "$WORKDIR/garbage.bin"
if "$SPIRV2AISA" "$WORKDIR/garbage.bin" -o "$WORKDIR/garbage.out" \
    2>"$WORKDIR/garbage.err"; then
    fail "garbage input was accepted"
fi

printf 'reject_unsupported: PASS (4 negative cases)\n'
