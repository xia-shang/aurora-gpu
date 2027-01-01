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

# 1. Bounded 2D/2D-array/cube gather is supported, but 3D image gather
#    (OpImageGather on a 3D sampled image) remains outside the subset.
cat > "$WORKDIR/bad_image.frag" <<'GLSL'
#version 450
layout(location = 0) in vec3 vDir;
layout(location = 0) out vec4 oColor;
layout(binding = 0) uniform sampler3D tex;
void main() {
    oColor = textureGather(tex, vDir, 0);
}
GLSL
"$GLSLANG" -V --target-env vulkan1.1 "$WORKDIR/bad_image.frag" \
    -o "$WORKDIR/bad_image.spv" >/dev/null
if "$SPIRV2AISA" "$WORKDIR/bad_image.spv" -o "$WORKDIR/bad_image.bin" \
    2>"$WORKDIR/bad_image.err"; then
    fail "unsupported image operand shader was accepted"
fi
grep -Eqi "unsupported|not supported" "$WORKDIR/bad_image.err" ||
    fail "image-operand rejection has no clear diagnostic: $(cat "$WORKDIR/bad_image.err")"

# 2. 32-bit integer division/remainder lower through the bounded 64-bit
#    DIV64/REM64 AISA path (previously rejected when AISA had no 32-bit op).
cat > "$WORKDIR/div.comp" <<'GLSL'
#version 450
layout(local_size_x = 32) in;
layout(std430, binding = 0) buffer Out { int v[]; };
layout(push_constant) uniform PC { int d; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    v[i] = int(i) / pc.d;
}
GLSL
"$GLSLANG" -V --target-env vulkan1.1 "$WORKDIR/div.comp" \
    -o "$WORKDIR/div.spv" >/dev/null
if ! "$SPIRV2AISA" "$WORKDIR/div.spv" -o "$WORKDIR/div.bin" \
    2>"$WORKDIR/div.err"; then
    fail "integer division shader was rejected: $(cat "$WORKDIR/div.err")"
fi
[ -s "$WORKDIR/div.bin" ] ||
    fail "integer division produced no AISA image"

# 3. Structured divergence is lowered (the legacy strict flag is accepted).
if ! "$SPIRV2AISA" "$VALID_SPV" -o "$WORKDIR/divergence.bin" \
    --reject-divergent-branches 2>"$WORKDIR/divergence.err"; then
    fail "structured non-uniform branch was rejected: $(cat \
        "$WORKDIR/divergence.err")"
fi
[ -s "$WORKDIR/divergence.bin" ] ||
    fail "structured divergence produced no AISA image"

# 4. Garbage input.
printf 'not spirv at all' > "$WORKDIR/garbage.bin"
if "$SPIRV2AISA" "$WORKDIR/garbage.bin" -o "$WORKDIR/garbage.out" \
    2>"$WORKDIR/garbage.err"; then
    fail "garbage input was accepted"
fi

# 5. Cooperative matrix shapes/types outside the advertised table.
cat > "$WORKDIR/bad_coopmat.comp" <<'GLSL'
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 32) in;
layout(std430, binding = 0) buffer A { int8_t a[]; };
layout(std430, binding = 1) buffer B { int8_t b[]; };
layout(std430, binding = 2) buffer C { int32_t c[]; };
void main() {
    coopmat<int8_t, gl_ScopeSubgroup, 32, 32, gl_MatrixUseA> mA;
    coopmat<int8_t, gl_ScopeSubgroup, 32, 32, gl_MatrixUseB> mB;
    coopmat<int32_t, gl_ScopeSubgroup, 32, 32, gl_MatrixUseAccumulator> mC;
    coopMatLoad(mA, a, 0, 32, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(mB, b, 0, 32, gl_CooperativeMatrixLayoutRowMajor);
    mC = coopMatMulAdd(mA, mB, mC);
    coopMatStore(mC, c, 0, 32, gl_CooperativeMatrixLayoutRowMajor);
}
GLSL
"$GLSLANG" -V --target-env vulkan1.3 "$WORKDIR/bad_coopmat.comp" \
    -o "$WORKDIR/bad_coopmat.spv" >/dev/null
if "$SPIRV2AISA" "$WORKDIR/bad_coopmat.spv" -o "$WORKDIR/bad_coopmat.bin" \
    2>"$WORKDIR/bad_coopmat.err"; then
    fail "unsupported cooperative matrix shape was accepted"
fi
grep -qi "cooperative matrix shape" "$WORKDIR/bad_coopmat.err" ||
    fail "cooperative matrix rejection has no clear diagnostic: $(cat \
        "$WORKDIR/bad_coopmat.err")"

# 6. One-element/unsized GLSL image descriptor arrays (glslang emits a
#    1-element OpTypeArray for `tex[]`) stay below the bounded 2..32 image
#    array range and must fail loudly.  True runtime-sized arrays need a
#    layout descriptorCount and are covered by the compiler/ICD tests.
cat > "$WORKDIR/bad_runtime_image.comp" <<'GLSL'
#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform sampler2D tex[];
void main() {
    vec4 c = textureLod(tex[0], vec2(0.0), 0.0);
}
GLSL
"$GLSLANG" -V --target-env vulkan1.2 "$WORKDIR/bad_runtime_image.comp" \
    -o "$WORKDIR/bad_runtime_image.spv" >/dev/null
if "$SPIRV2AISA" "$WORKDIR/bad_runtime_image.spv" \
    -o "$WORKDIR/bad_runtime_image.bin" \
    2>"$WORKDIR/bad_runtime_image.err"; then
    fail "runtime image descriptor array was accepted"
fi
grep -Eqi "runtime image descriptor arrays|must have 2\.\.32 elements" \
    "$WORKDIR/bad_runtime_image.err" ||
    fail "runtime image array rejection has no clear diagnostic: $(cat \
        "$WORKDIR/bad_runtime_image.err")"

printf 'reject_unsupported: PASS (compiler diagnostics)\n'
