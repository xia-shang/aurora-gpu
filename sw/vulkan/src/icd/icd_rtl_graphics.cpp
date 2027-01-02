// RTL graphics state, clear jobs, topology and draw-input preparation.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace aurora_icd {

namespace {

// Deterministic conversions for the implementation-dependent legacy
// float<->integer vertex-attribute fetch combinations.  Finiteness and range
// are clamped explicitly so no C++ out-of-range float->integer UB is invoked.
int32_t legacy_float_to_s32(float v) {
    if (!(v == v)) return 0;  // NaN
    if (v >= 2147483648.0f) return 2147483647;
    if (v <= -2147483648.0f) return static_cast<int32_t>(-2147483647 - 1);
    return static_cast<int32_t>(v);
}

uint32_t legacy_float_to_u32(float v) {
    if (!(v > 0.0f)) return 0u;  // NaN/zero/negative
    if (v >= 4294967296.0f) return 4294967295u;
    return static_cast<uint32_t>(v);
}

}  // namespace

// ---------------------------------------------------------------------------
// RTL graphics path: the A20 fixed-function rasterizer and ROP driven by
// aurora_sim, with both shader stages lowered to AISA and executed on the RTL.
//
// Since G6.1 the RTL PrimitiveAssembler performs triangle-list assembly,
// near/far + guard-band clipping, Vulkan culling, the perspective divide and
// the fixed-point viewport transform. Since G6.2 the rasterizer applies the
// Vulkan top-left fill rule and the pipeline's scissor rectangle. The host
// keeps only the input attribute fetch, perspective-correct varying/depth
// interpolation (the A20 rasterizer forwards only v0; G6.2 owns RTL
// interpolation) and the float->RGBA8 packing. Coverage, fragment shading,
// depth test/write and the colour write mask all execute on the RTL.
// ---------------------------------------------------------------------------

// A bring-up limit, not an architectural one: the harness moves a 256 MiB
// image per stage and a fragment record is 64 bytes.

int32_t fixed16_16(double pixels) {
    if (!(pixels == pixels)) return 0;  // NaN
    const double scaled = std::floor(pixels * 65536.0 + 0.5);
    if (scaled >= 2147483647.0) return 2147483647;
    if (scaled <= -2147483648.0) return -2147483647 - 1;
    return static_cast<int32_t>(scaled);
}

uint32_t depth16_from_float(float depth) {
    double d = depth;
    if (!(d == d)) d = 0.0;  // NaN
    if (d < 0.0) d = 0.0;
    if (d > 1.0) d = 1.0;
    return static_cast<uint32_t>(std::floor(d * 65535.0 + 0.5));
}

uint32_t depth24_from_float(float depth) {
    double d = depth;
    if (!(d == d)) d = 0.0;  // NaN
    if (d < 0.0) d = 0.0;
    if (d > 1.0) d = 1.0;
    return static_cast<uint32_t>(std::floor(d * 16777215.0 + 0.5));
}

float depth_from_24(uint32_t depth) {
    return static_cast<float>(static_cast<double>(depth & 0xFFFFFFu) /
                              16777215.0);
}

uint32_t depth32_from_float(float depth) {
    double d = depth;
    if (!(d == d)) d = 0.0;  // NaN
    if (d < 0.0) d = 0.0;
    if (d > 1.0) d = 1.0;
    return static_cast<uint32_t>(std::floor(d * 4294967295.0 + 0.5));
}

float depth_from_32(uint32_t depth) {
    return static_cast<float>(static_cast<double>(depth) / 4294967295.0);
}

bool validate_depth_clamp_range(const VkDevice_T* dev,
                                const VkDepthClampRangeEXT& range,
                                const char* what) {
    if (!std::isfinite(range.minDepthClamp) ||
        !std::isfinite(range.maxDepthClamp)) {
        ICD_ERROR("%s: depth clamp range endpoints must be finite", what);
        return false;
    }
    if (!(range.minDepthClamp <= range.maxDepthClamp)) {
        // VUID-VkDepthClampRangeEXT-pDepthClampRange-00999.
        ICD_ERROR("%s: minDepthClamp %g must be <= maxDepthClamp %g", what,
                  static_cast<double>(range.minDepthClamp),
                  static_cast<double>(range.maxDepthClamp));
        return false;
    }
    if (!depth_range_unrestricted_enabled(dev)) {
        if (range.minDepthClamp < 0.0f) {
            // VUID-VkDepthClampRangeEXT-pDepthClampRange-09648.
            ICD_ERROR("%s: minDepthClamp %g is below 0.0 without "
                      "VK_EXT_depth_range_unrestricted", what,
                      static_cast<double>(range.minDepthClamp));
            return false;
        }
        if (range.maxDepthClamp > 1.0f) {
            // VUID-VkDepthClampRangeEXT-pDepthClampRange-09649.
            ICD_ERROR("%s: maxDepthClamp %g is above 1.0 without "
                      "VK_EXT_depth_range_unrestricted", what,
                      static_cast<double>(range.maxDepthClamp));
            return false;
        }
    }
    return true;
}

bool depth_clamp_range_user_defined(const VkDevice_T* dev,
                                    const GraphicsPipelineState& gs) {
    return depth_clamp_control_enabled(dev) &&
           gs.depth_clamp_mode ==
               VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT;
}

bool depth_clamp_draw_supported(
    const VkDevice_T* dev, const GraphicsPipelineState& gs,
    const std::vector<VkViewport>& viewports, VkFormat depth_format,
    bool has_depth_attachment, bool has_frag_depth, bool early_fragment_tests,
    bool shader_multiviewport, const char* what) {
    const bool zero_one = depth_clamp_zero_one_enabled(dev);
    const bool user_defined = depth_clamp_range_user_defined(dev, gs);
    if (!zero_one && !user_defined) return true;
    if (!has_depth_attachment || !format_has_depth_aspect(depth_format))
        return true;
    const aurora::depthfmt::DepthFormatInfo* di =
        aurora::depthfmt::info(depth_format);
    if (!di || !di->has_depth) return true;
    const bool unrestricted = depth_range_unrestricted_enabled(dev);
    if (user_defined && gs.depth_clamp_requested) {
        const VkDepthClampRangeEXT& r = gs.depth_clamp_range;
        if (!validate_depth_clamp_range(dev, r, what)) return false;
        if (r.minDepthClamp < 0.0f || r.maxDepthClamp > 1.0f) {
            ICD_ERROR("%s: VK_EXT_depth_clamp_control user clamp range "
                      "[%g, %g] lies outside the bounded [0,1] depth storage "
                      "domain", what,
                      static_cast<double>(r.minDepthClamp),
                      static_cast<double>(r.maxDepthClamp));
            return false;
        }
        // The RTL rasterizer still clamps to the viewport depth range before
        // the host staging pass applies the user clamp range.  A user range
        // narrower than (or equal to) every effective viewport clamp range is
        // preserved exactly; a wider range cannot widen already-clamped
        // fragments without a new RTL clamp-range register.
        if (viewports.empty()) {
            ICD_ERROR("%s: VK_EXT_depth_clamp_control needs at least one "
                      "effective viewport", what);
            return false;
        }
        for (size_t i = 0; i < viewports.size(); ++i) {
            const float vlo = std::min(viewports[i].minDepth,
                                       viewports[i].maxDepth);
            const float vhi = std::max(viewports[i].minDepth,
                                       viewports[i].maxDepth);
            if (vlo > r.minDepthClamp || vhi < r.maxDepthClamp) {
                ICD_ERROR("%s: VK_EXT_depth_clamp_control user clamp range "
                          "[%g, %g] is not contained in viewport %zu depth "
                          "range [%g, %g]; widening the clamp range beyond "
                          "the viewport range is not supported by the "
                          "bounded RTL staging path", what,
                          static_cast<double>(r.minDepthClamp),
                          static_cast<double>(r.maxDepthClamp), i,
                          static_cast<double>(vlo),
                          static_cast<double>(vhi));
                return false;
            }
        }
    }
    if (zero_one) {
        if (unrestricted && di->depth_is_float) {
            ICD_ERROR("%s: VK_EXT_depth_clamp_zero_one with floating-point "
                      "depth format %d and VK_EXT_depth_range_unrestricted "
                      "would leave out-of-[0,1] zf unchanged, which the "
                      "bounded 24-bit depth pipeline cannot represent", what,
                      static_cast<int>(depth_format));
            return false;
        }
        const bool bias_effective =
            gs.depth_bias_enable &&
            (gs.depth_bias_constant != 0.0f || gs.depth_bias_slope != 0.0f);
        if (unrestricted && bias_effective) {
            ICD_ERROR("%s: VK_EXT_depth_clamp_zero_one with "
                      "VK_EXT_depth_range_unrestricted and active depth bias "
                      "requires bias-before-clamp on potentially out-of-[0,1] "
                      "fixed-point depth, which the bounded rasterizer cannot "
                      "represent", what);
            return false;
        }
        if (!gs.depth_clamp_requested && gs.depth_clamp_enable) {
            ICD_ERROR("%s: VK_EXT_depth_clamp_zero_one with depth clipping "
                      "disabled by depthClipEnable=false while depthClamp"
                      "Enable is false needs [0,1] clamping without viewport "
                      "clamping; that depth-clip-only combination is not "
                      "supported by the bounded path", what);
            return false;
        }
        if (has_frag_depth && !early_fragment_tests &&
            gs.depth_clamp_requested && shader_multiviewport &&
            !user_defined) {
            ICD_ERROR("%s: VK_EXT_depth_clamp_zero_one FragDepth viewport "
                      "depth clamping with per-primitive ViewportIndex and "
                      "multiple viewports is not supported by the bounded "
                      "path", what);
            return false;
        }
    }
    return true;
}

bool clamp_frag_depth_value(const VkDevice_T* dev,
                            const GraphicsPipelineState& gs,
                            const VkViewport& vp, float* depth) {
    const bool zero_one = depth_clamp_zero_one_enabled(dev);
    const bool user_defined = depth_clamp_range_user_defined(dev, gs);
    if (!zero_one && !user_defined) {
        // Legacy contract preserved exactly when the feature is disabled.
        if (gs.depth_clamp_enable) {
            if (*depth < 0.0f) *depth = 0.0f;
            if (*depth > 1.0f) *depth = 1.0f;
            return true;
        }
        return !(*depth < 0.0f || *depth > 1.0f);
    }
    if (user_defined) {
        if (gs.depth_clamp_requested) {
            if (*depth < gs.depth_clamp_range.minDepthClamp)
                *depth = gs.depth_clamp_range.minDepthClamp;
            if (*depth > gs.depth_clamp_range.maxDepthClamp)
                *depth = gs.depth_clamp_range.maxDepthClamp;
            if (zero_one) {
                if (*depth < 0.0f) *depth = 0.0f;
                if (*depth > 1.0f) *depth = 1.0f;
            } else {
                // The bounded draw validation keeps the range in [0,1]; the
                // storage saturate below is a defensive bounded fallback for
                // direct callers.
                if (*depth < 0.0f) *depth = 0.0f;
                if (*depth > 1.0f) *depth = 1.0f;
            }
            return true;
        }
        // depthClampEnable is false: the clamp range is ignored.
        if (zero_one) {
            if (*depth < 0.0f) *depth = 0.0f;
            if (*depth > 1.0f) *depth = 1.0f;
            return true;
        }
        if (gs.depth_clamp_enable) {
            if (*depth < 0.0f) *depth = 0.0f;
            if (*depth > 1.0f) *depth = 1.0f;
            return true;
        }
        return !(*depth < 0.0f || *depth > 1.0f);
    }
    // depthClampZeroOne enabled, viewport-range mode.
    if (gs.depth_clamp_requested) {
        const float lo = std::min(vp.minDepth, vp.maxDepth);
        const float hi = std::max(vp.minDepth, vp.maxDepth);
        if (*depth < lo) *depth = lo;
        if (*depth > hi) *depth = hi;
    }
    if (*depth < 0.0f) *depth = 0.0f;
    if (*depth > 1.0f) *depth = 1.0f;
    return true;
}

void depth_bounds_raw_range(uint32_t depth_format, bool host_codes,
                            float min_depth, float max_depth,
                            uint32_t* min_raw, uint32_t* max_raw) {
    bool is32 = false;
    bool is16 = false;
    bool no_depth = false;
    uint32_t raw_max = 0xFFFFFFu;
    if (host_codes) {
        // Host encoding: 0 D32/D24 float-staged (24-bit), 1 packed
        // D24S8/X8, 2 D32S8 (32-bit), 3 S8, 4 D16.
        if (depth_format == 2) {
            is32 = true;
            raw_max = 0xFFFFFFFFu;
        } else if (depth_format == 3) {
            no_depth = true;
            raw_max = 0u;
        } else if (depth_format == 4) {
            is16 = true;
            raw_max = 0xFFFFu;
        }
    } else {
        // RTL encoding: 0 D32/D24 (24-bit), 1 D24S8, 2 D32S8 (32-bit),
        // 3 D16, 4 X8_D24, 5 S8.
        if (depth_format == 2) {
            is32 = true;
            raw_max = 0xFFFFFFFFu;
        } else if (depth_format == 3) {
            is16 = true;
            raw_max = 0xFFFFu;
        } else if (depth_format == 5) {
            no_depth = true;
            raw_max = 0u;
        }
    }
    if (no_depth) {
        *min_raw = 0;
        *max_raw = 0;
        return;
    }
    // The inclusive bounds compare raw attachment values.  A range wholly
    // below 0 or above 1 can never contain a representable value; encoding
    // min > max makes the ROP's inclusive test reject every sample.  A range
    // covering all of [0,1] passes every representable value.
    if (!(max_depth >= 0.0f) || min_depth > 1.0f) {
        *min_raw = 1;
        *max_raw = 0;
        return;
    }
    if (min_depth <= 0.0f && max_depth >= 1.0f) {
        *min_raw = 0;
        *max_raw = raw_max;
        return;
    }
    auto quantise = [&](float v) -> uint32_t {
        return is32 ? depth32_from_float(v)
               : is16 ? depth16_from_float(v)
                      : depth24_from_float(v);
    };
    const uint32_t lo = min_depth <= 0.0f ? 0u : quantise(min_depth);
    const uint32_t hi = max_depth >= 1.0f ? raw_max : quantise(max_depth);
    if (lo > hi) {
        *min_raw = 1;
        *max_raw = 0;
        return;
    }
    *min_raw = lo;
    *max_raw = hi;
}

// Raw representable depth maximum for a bias-domain format encoding.
// Host encoding: 0/1 D32_SFLOAT/D24 memory-domain (24-bit), 2 D32S8
// (32-bit), 3 S8 (no depth), 4 D16 (16-bit).
double depth_bias_raw_max(uint32_t depth_format) {
    return depth_format == 4   ? 65535.0
           : depth_format == 2 ? 4294967295.0
           : depth_format == 3 ? 0.0
                               : 16777215.0;
}

// Convert the pipeline's normalized depth-bias state and the generating
// triangle's maximum depth slope m (framebuffer-space [0,1] depth per pixel)
// to a signed raw storage unit offset. Vulkan defines
//   o = dbclamp(m * slopeFactor + r * constantFactor)
// with r = 1/raw_max for the fixed-point attachments and
// dbclamp(x) = clamp(x, -depthBiasClamp, +depthBiasClamp) when clamp != 0.
// In raw units the slope term is m*slopeFactor*raw_max and the constant term
// is constantFactor; this function applies the clamp before rounding exactly
// once. The host ROP and the RTL staging/early-Z/ROP paths consume the same
// raw offset and saturate the biased depth to [0, raw_max].
int32_t effective_depth_bias_units(
    float constant, float clamp, uint32_t depth_format, float slope,
    double slope_m, VkDepthBiasRepresentationEXT representation,
    bool exact) {
    const double raw_max = depth_bias_raw_max(depth_format);
    if (!(raw_max > 0.0)) return 0;
    if (constant == 0.0f && slope == 0.0f && clamp == 0.0f) return 0;
    // The raw attachment-domain step is 1/raw_max.  The constant factor is
    // scaled by r/raw_max in raw storage units; slope and clamp stay in
    // [0,1] depth values and therefore scale by raw_max for every
    // representation.
    //   FORMAT_EXT (exact=false): legacy raw step (implementation-dependent
    //     and at most 2*2^-n for fixed-point formats) preserves core results.
    //   FORMAT_EXT (exact=true) / FORCE_UNORM: r = 2^-n for exact, or the
    //     fixed-point 1/(2^n - 1) step for non-exact FORCE_UNORM.  Floating
    //     point depth formats use n = mantissa bits + 1 = 24.
    //   FLOAT_EXT: r = 1 (constant factor is a direct depth offset).
    double constant_scale = 1.0;
    switch (representation) {
        case VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT:
            constant_scale = raw_max;
            break;
        case VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT: {
            const int n = depth_format == 4 ? 16 : 24;
            const double pow2 = std::ldexp(1.0, n);
            constant_scale =
                raw_max / (exact ? pow2 : (pow2 - 1.0));
            break;
        }
        case VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT:
        default: {
            if (exact) {
                const int n = depth_format == 4 ? 16 : 24;
                constant_scale = raw_max / std::ldexp(1.0, n);
            } else {
                constant_scale = 1.0;
            }
            break;
        }
    }
    double bias = static_cast<double>(constant) * constant_scale +
                  slope_m * static_cast<double>(slope) * raw_max;
    if (clamp > 0.0f) {
        const double limit = static_cast<double>(clamp) * raw_max;
        if (bias > limit) bias = limit;
        if (bias < -limit) bias = -limit;
    }
    if (bias > 2147483647.0) bias = 2147483647.0;
    if (bias < -2147483648.0) bias = -2147483648.0;
    return static_cast<int32_t>(std::llround(bias));
}

uint32_t depth_bias_raw_max_u32(uint32_t depth_format) {
    const double max_value = depth_bias_raw_max(depth_format);
    return max_value > 0.0 ? static_cast<uint32_t>(max_value) : 0u;
}

uint32_t apply_depth_bias_raw(uint32_t src, int32_t bias, uint32_t raw_max) {
    int64_t biased = static_cast<int64_t>(src) + static_cast<int64_t>(bias);
    if (biased < 0) biased = 0;
    if (biased > static_cast<int64_t>(raw_max)) biased = raw_max;
    return static_cast<uint32_t>(biased);
}

// Normalised depth-bias offset in the attachment's [0,1] depth domain, used
// for the fragment shader's gl_FragCoord.z (the ROP still applies the raw
// storage-unit offset to depth test/write).
double normalized_depth_bias(int32_t units, uint32_t depth_format) {
    const double raw_max = depth_format == 4   ? 65535.0
                           : depth_format == 2 ? 4294967295.0
                           : depth_format == 3 ? 0.0
                                               : 16777215.0;
    if (!(raw_max > 0.0)) return 0.0;
    return static_cast<double>(units) / raw_max;
}

// Map a 24-bit rasterizer depth into the 32-bit ROP depth domain. The RTL
// rasterizer and its per-sample side record carry 24-bit depths; the host
// MSAA D32_S8 path uses the same quantisation so RefBackend and RTL agree
// byte for byte. Existing 1x paths keep their original conversion.
uint32_t depth24_to_32(uint32_t depth) {
    const uint64_t d = depth & 0xFFFFFFu;
    return static_cast<uint32_t>((d * 4294967295ull + 0x7FFFFFull) /
                                 0xFFFFFFull);
}

// Quantise a 24-bit rasterizer depth into the 16-bit D16_UNORM storage domain
// (round-to-nearest, endpoint-preserving), mirroring depth24_to_32 and the
// ROP's D16 compare/write units.
uint32_t depth16_from_24(uint32_t depth) {
    const uint64_t d = depth & 0xFFFFFFu;
    return static_cast<uint32_t>((d * 65535ull + 0x7FFFFFull) / 0xFFFFFFull);
}

float depth_from_16(uint32_t depth) {
    return static_cast<float>(
        static_cast<double>(depth & 0xFFFFu) / 65535.0);
}

// Fixed-pattern sample positions in pixel space (top-left origin), matching
// the rasterizer, RTL and RefBackend.  The two patterns are the same standard
// 4x and 8x grids documented in docs/05-vulkan.md.

bool sample_position(uint32_t samples, uint32_t sample_id, float* x,
                     float* y) {
    if (samples == 4 && sample_id < 4) {
        *x = kSamplePosX4[sample_id];
        *y = kSamplePosY4[sample_id];
        return true;
    }
    if (samples == 8 && sample_id < 8) {
        *x = kSamplePosX8[sample_id];
        *y = kSamplePosY8[sample_id];
        return true;
    }
    return false;
}

// G6.5i averaged centroid in Q16.16: round-to-nearest (ties toward +infinity)
// of the covered sample offsets.  Mirrors the RTL rasterizer and host
// rasterizer contract; a fully covered pixel averages to (0.5, 0.5).
void averaged_centroid_offset(uint32_t samples, uint32_t coverage, double* ox,
                              double* oy) {
    static constexpr int32_t kOffX4[4] = {0x6000, 0xE000, 0x2000, 0xA000};
    static constexpr int32_t kOffY4[4] = {0x2000, 0x6000, 0xA000, 0xE000};
    static constexpr int32_t kOffX8[8] = {0x9000, 0x7000, 0xD000, 0x5000,
                                          0x3000, 0x1000, 0xB000, 0xF000};
    static constexpr int32_t kOffY8[8] = {0x5000, 0xB000, 0x9000, 0x3000,
                                          0xD000, 0x7000, 0xF000, 0x1000};
    const uint32_t nsamples = samples == 8 ? 8u : 4u;
    uint64_t sx = 0, sy = 0;
    uint32_t count = 0;
    for (uint32_t s = 0; s < nsamples; ++s) {
        if ((coverage & (1u << s)) == 0) continue;
        sx += static_cast<uint32_t>(samples == 8 ? kOffX8[s] : kOffX4[s]);
        sy += static_cast<uint32_t>(samples == 8 ? kOffY8[s] : kOffY4[s]);
        ++count;
    }
    if (count == 0) {
        *ox = 0.5;
        *oy = 0.5;
        return;
    }
    *ox = static_cast<double>((sx + count / 2u) / count) / 65536.0;
    *oy = static_cast<double>((sy + count / 2u) / count) / 65536.0;
}

// Vulkan fractional sample shading: number of unique sample locations shaded
// per covered pixel is max(1, ceil(minSampleShading * rasterizationSamples)),
// capped at the sample count.  The RTL/host rasterizers deterministically
// select the lowest N covered sample ids and replicate the lowest selected
// sample's result to the remaining covered samples.
uint32_t shaded_sample_count(float min_sample_shading, uint32_t samples) {
    if (!(min_sample_shading > 0.0f)) return 1u;
    const double product = static_cast<double>(min_sample_shading) *
                           static_cast<double>(samples);
    long long n = static_cast<long long>(std::ceil(product));
    if (n < 1) n = 1;
    if (n > static_cast<long long>(samples)) n = samples;
    return static_cast<uint32_t>(n);
}

// Maps a Vulkan compare op to the RTL 2-bit depth function.
bool rtl_depth_function(VkCompareOp op, uint32_t* out) {
    // ROP v2 order: 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER, 4 GREATER,
    // 5 GEQUAL, 6 EQUAL, 7 NOTEQUAL.
    switch (op) {
        case VK_COMPARE_OP_NEVER:
            *out = 3;
            return true;
        case VK_COMPARE_OP_LESS:
            *out = 0;
            return true;
        case VK_COMPARE_OP_EQUAL:
            *out = 6;
            return true;
        case VK_COMPARE_OP_LESS_OR_EQUAL:
            *out = 1;
            return true;
        case VK_COMPARE_OP_GREATER:
            *out = 4;
            return true;
        case VK_COMPARE_OP_NOT_EQUAL:
            *out = 7;
            return true;
        case VK_COMPARE_OP_GREATER_OR_EQUAL:
            *out = 5;
            return true;
        case VK_COMPARE_OP_ALWAYS:
            *out = 2;
            return true;
        default:
            return false;
    }
}

// Map a Vulkan colour-blend attachment to the ROP v2 mode. The ROP applies
// the same factors/op to colour and alpha, so mixed colour/alpha state is
// rejected instead of silently changed.
bool rtl_blend_mode(const VkPipelineColorBlendAttachmentState& cba,
                    uint32_t* out) {
    if (cba.blendEnable == VK_FALSE) {
        *out = 0;
        return true;
    }
    if (cba.colorBlendOp != cba.alphaBlendOp) return false;
    if (cba.srcColorBlendFactor != cba.srcAlphaBlendFactor ||
        cba.dstColorBlendFactor != cba.dstAlphaBlendFactor)
        return false;
    const VkBlendFactor s = cba.srcColorBlendFactor;
    const VkBlendFactor d = cba.dstColorBlendFactor;
    switch (cba.colorBlendOp) {
        case VK_BLEND_OP_ADD:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ZERO) {
                *out = 0;
                return true;
            }
            if (s == VK_BLEND_FACTOR_SRC_ALPHA &&
                d == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) {
                *out = 1;
                return true;
            }
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 2;
                return true;
            }
            if (s == VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA &&
                d == VK_BLEND_FACTOR_DST_ALPHA) {
                *out = 7;
                return true;
            }
            if (s == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA &&
                d == VK_BLEND_FACTOR_SRC_ALPHA) {
                *out = 8;
                return true;
            }
            return false;
        case VK_BLEND_OP_SUBTRACT:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 6;  // max(src - dst, 0)
                return true;
            }
            return false;
        case VK_BLEND_OP_REVERSE_SUBTRACT:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 5;  // max(dst - src, 0)
                return true;
            }
            return false;
        case VK_BLEND_OP_MIN:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 3;
                return true;
            }
            return false;
        case VK_BLEND_OP_MAX:
            if (s == VK_BLEND_FACTOR_ONE && d == VK_BLEND_FACTOR_ONE) {
                *out = 4;
                return true;
            }
            return false;
        default:
            return false;
    }
}

bool valid_blend_factor(VkBlendFactor f) {
    return f >= VK_BLEND_FACTOR_ZERO &&
           f <= VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
}

bool dual_source_blend_factor(VkBlendFactor f) {
    return f == VK_BLEND_FACTOR_SRC1_COLOR ||
           f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR ||
           f == VK_BLEND_FACTOR_SRC1_ALPHA ||
           f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
}

bool valid_blend_op(VkBlendOp op) {
    return op >= VK_BLEND_OP_ADD && op <= VK_BLEND_OP_MAX;
}

// Default-profile RTL ROP extended blend/logic word (see RopConfig.blendMode).
// bit31 marker, bit30 logic enable, [29:26] logic op, [25:23] alpha op,
// [22:20] colour op, [19:15] dst alpha factor, [14:10] src alpha factor,
// [9:5] dst colour factor, [4:0] src colour factor.
uint32_t rtl_pack_blend_ext(const VkPipelineColorBlendAttachmentState& ba,
                            bool logic_enable, VkLogicOp logic_op) {
    uint32_t w = 0x80000000u;
    if (logic_enable) {
        w |= (1u << 30) | ((static_cast<uint32_t>(logic_op) & 0xFu) << 26);
        return w;
    }
    w |= static_cast<uint32_t>(ba.srcColorBlendFactor) & 0x1Fu;
    w |= (static_cast<uint32_t>(ba.dstColorBlendFactor) & 0x1Fu) << 5;
    w |= (static_cast<uint32_t>(ba.srcAlphaBlendFactor) & 0x1Fu) << 10;
    w |= (static_cast<uint32_t>(ba.dstAlphaBlendFactor) & 0x1Fu) << 15;
    w |= (static_cast<uint32_t>(ba.colorBlendOp) & 0x7u) << 20;
    w |= (static_cast<uint32_t>(ba.alphaBlendOp) & 0x7u) << 23;
    return w;
}

uint32_t rtl_blend_unorm16(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 1.0f) return 65535u;
    return static_cast<uint32_t>(std::llround(static_cast<double>(v) * 65535.0));
}

// G6.8 fast clear on the RTL ROP. Colour clears hit the attachment bytes
// directly; D24S8 is already in the packed ROP layout, D32 depth is staged
// through a u32 scratch (the ROP clears 24 or 32 bits) and D32+S8 also uses a
// separate u8 stencil scratch. On failure the caller keeps the error text.
VkResult execute_rtl_clear_color(VkDevice_T* device, VkImage_T* image,
                                 const VkClearColorValue& color,
                                 std::string* error, uint32_t layer,
                                 VkFormat format,
                                 const VkImageView_T* view, uint32_t mip) {
    const VkFormat fmt = format == VK_FORMAT_UNDEFINED ? image->info.format
                                                       : format;
    uint32_t color_format = 0;
    if (!rtl_color_format(fmt, &color_format)) {
        // Transfer/clear eligible formats outside the ROP v2 attachment matrix
        // (for example R32/RGBA16 storage formats and RGBA8 integer views)
        // are cleared through the same format conversion used by the host
        // reference backend.
        const ViewGeometry vg = image_view_geometry(view);
        const uint32_t clear_w = view && vg.ok ? vg.width
                                               : image->info.extent.width;
        const uint32_t clear_h = view && vg.ok ? vg.height
                                               : image->info.extent.height;
        const VkRect2D full{{0, 0}, {clear_w, clear_h}};
        return execute_clear_color_rect(device, image, color, full, error, layer,
                                        fmt, view, mip);
    }
    const AttachmentGeometry ag = attachment_geometry(image, view, layer, mip);
    const uint32_t samples = image_sample_count(image);
    if (is_narrow_color_attachment_format(fmt) && samples != 1) {
        *error = "RTL colour clear: R8/R8G8 colour attachments are 1x only";
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    uint32_t w0 = 0, w1 = 0;
    pack_color_storage(fmt, color.float32, &w0, &w1);
    if (format_bytes_per_pixel(fmt) == 4 &&
        is_bgra8_image_format(fmt) !=
            is_bgra8_image_format(image->info.format))
        w0 = aurora_icd_alias::swap_rb_word(w0);
    const uint32_t z_slices = view ? 1u : image_mip_depth(image, mip);
    const uint64_t slice_stride =
        view ? 0ull : image_mip_slice_size(image, mip);
    for (uint32_t z = 0; z < z_slices; ++z) {
        aurora::RopJob job;
        job.width = ag.width;
        job.height = ag.height;
        job.color_base = image->device_address + ag.offset +
                         static_cast<uint64_t>(z) * slice_stride;
        job.color_format = color_format;
        job.samples = samples;
        job.sample_mask = samples == 8 ? 0xFFu
                         : (samples == 4 ? 0xFu : 0x1u);
        job.clear_mask = 1;
        if (format_bytes_per_pixel(fmt) == 16) {
            // 16-byte raw targets (RGBA32F/UINT/SINT) carry four raw words:
            // two in the existing clear words and two in the high halves of
            // the widened ROP clear-colour registers.
            uint32_t fw[4] = {0, 0, 0, 0};
            std::memcpy(fw, color.float32, sizeof fw);
            job.clear_color0 = fw[0];
            job.clear_color0_hi = fw[1];
            job.clear_color1 = fw[2];
            job.clear_color1_hi = fw[3];
        } else {
            job.clear_color0 = w0;
            job.clear_color1 = w1;
        }
        job.protected_operation = g_protected_operation;
        const aurora::DispatchResult result =
            device->backend->rop(job, device->memory);
        if (!result.ok) {
            *error = "RTL colour clear: " + result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
    }
    return VK_SUCCESS;
}

VkResult execute_rtl_clear_depth(VkDevice_T* device, VkImage_T* image,
                                 float depth, uint8_t stencil,
                                 bool clear_depth, bool clear_stencil,
                                 std::string* error, uint32_t layer,
                                 VkFormat format,
                                 const VkImageView_T* view, uint32_t mip) {
    const VkFormat fmt = format == VK_FORMAT_UNDEFINED ? image->info.format
                                                       : format;
    uint32_t depth_format = 0;
    if (!rtl_depth_format(fmt, &depth_format)) {
        *error = "RTL depth clear: unsupported format " +
                 std::to_string(static_cast<int>(fmt));
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    const bool has_depth_aspect = format_has_depth_aspect(fmt);
    const bool has_stencil_aspect = format_has_stencil_aspect(fmt);
    if (clear_depth && !has_depth_aspect) {
        *error = "RTL depth clear: the format has no depth aspect";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (clear_stencil && !has_stencil_aspect) {
        *error = "RTL depth clear: the format has no stencil aspect";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!clear_depth && !clear_stencil) return VK_SUCCESS;
    float value = depth;
    if (!(value >= 0.0f)) value = 0.0f;
    if (value > 1.0f) value = 1.0f;
    const AttachmentGeometry ag = attachment_geometry(image, view, layer, mip);
    const uint32_t width = ag.width;
    const uint32_t height = ag.height;
    const uint32_t samples = image_sample_count(image);
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    const uint64_t values = pixels * samples;
    std::string err;
    aurora::RopJob job;
    job.width = width;
    job.height = height;
    job.samples = samples;
    job.sample_mask = samples == 8 ? 0xFFu
                     : (samples == 4 ? 0xFu : 0x1u);
    job.depth_format = depth_format;
    job.clear_stencil = stencil;
    job.clear_mask = (clear_depth ? 2u : 0u) | (clear_stencil ? 4u : 0u);

    const uint32_t z_slices = view ? 1u : image_mip_depth(image, mip);
    const uint64_t slice_stride =
        view ? 0ull : image_mip_slice_size(image, mip);
    // The ROP job is 2D; clear each z slice of a 3D mip in turn.
    for (uint32_t z = 0; z < z_slices; ++z) {
    const uint64_t layer_offset =
        ag.offset + static_cast<uint64_t>(z) * slice_stride;
    if (depth_format == 1 || depth_format == 4) {
        // Packed D24S8 (format 1) or X8_D24 (format 4), both u32/pixel.
        // Run the ROP clear in place with the low-24 depth strobe (and the
        // top stencil byte for D24S8 when clear_stencil is set).
        job.depth_base = image->device_address + layer_offset;
        job.clear_depth = depth24_from_float(value);
        job.protected_operation = g_protected_operation;
        const aurora::DispatchResult result =
            device->backend->rop(job, device->memory);
        if (!result.ok) {
            *error = "RTL depth/stencil clear: " + result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
        continue;
    }

    if (depth_format == 3) {
        // D16_UNORM: 2-byte little-endian u16/pixel storage, cleared in place
        // by the ROP's format-3 16-bit clear pattern.
        job.depth_base = image->device_address + layer_offset;
        job.clear_depth = depth16_from_float(value) & 0xFFFFu;
        job.protected_operation = g_protected_operation;
        const aurora::DispatchResult result =
            device->backend->rop(job, device->memory);
        if (!result.ok) {
            *error = "RTL D16 depth clear: " + result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
        continue;
    }

    if (depth_format == 5) {
        // S8_UINT: stencil-only 1 byte/pixel at the attachment base.
        job.stencil_base = image->device_address + layer_offset;
        job.depth_base = 0;
        job.clear_mask = 4;
        job.protected_operation = g_protected_operation;
        const aurora::DispatchResult result =
            device->backend->rop(job, device->memory);
        if (!result.ok) {
            *error = "RTL S8 stencil clear: " + result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
        continue;
    }

    if (depth_format == 0) {
        ScratchAllocation scratch;
        if (!scratch.alloc(&device->memory, values * 4, &err, 64)) {
            *error = "RTL depth clear staging: " + err;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        std::vector<uint32_t> zeros(static_cast<size_t>(values), 0);
        if (!device->memory.write(scratch.base, zeros.data(),
                                  zeros.size() * 4, &err)) {
            *error = "RTL depth clear staging: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        job.depth_base = scratch.base;
        job.clear_depth = depth24_from_float(value);
        job.protected_operation = g_protected_operation;
        const aurora::DispatchResult result =
            device->backend->rop(job, device->memory);
        if (!result.ok) {
            *error = "RTL depth clear: " + result.fault.message;
            return VK_ERROR_DEVICE_LOST;
        }
        std::vector<uint32_t> d24(static_cast<size_t>(values));
        if (!device->memory.read(scratch.base, d24.data(),
                                 d24.size() * 4, &err)) {
            *error = "RTL depth clear readback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        float* dst = reinterpret_cast<float*>(image_pixels(device, image,
                                                           &err));
        if (!dst) {
            *error = "RTL depth clear writeback: " + err;
            return VK_ERROR_DEVICE_LOST;
        }
        dst = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(dst) +
                                       layer_offset);
        for (size_t i = 0; i < d24.size(); ++i)
            dst[i] = depth_from_24(d24[i]);
        continue;
    }

    // D32_SFLOAT_S8_UINT (format 2): interleaved image (8 bytes/sample),
    // separate u32 depth and u8 stencil scratch for the ROP. Preserve whichever
    // aspect is not cleared.
    ScratchAllocation depth_scratch, stencil_scratch;
    if (!depth_scratch.alloc(&device->memory, values * 4, &err, 64) ||
        !stencil_scratch.alloc(&device->memory, values, &err, 64)) {
        *error = "RTL D32S8 clear staging: " + err;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const uint8_t* src = image_pixels(device, image, &err);
    if (!src) {
        *error = "RTL D32S8 clear source: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    src += layer_offset;
    std::vector<uint32_t> d32(static_cast<size_t>(values));
    std::vector<uint8_t> st(static_cast<size_t>(values));
    for (uint64_t i = 0; i < values; ++i) {
        float d = 0.0f;
        std::memcpy(&d, src + i * 8, 4);
        d32[static_cast<size_t>(i)] = depth32_from_float(d);
        st[static_cast<size_t>(i)] = src[i * 8 + 4];
    }
    if (!device->memory.write(depth_scratch.base, d32.data(),
                              d32.size() * 4, &err) ||
        !device->memory.write(stencil_scratch.base, st.data(), st.size(),
                              &err)) {
        *error = "RTL D32S8 clear staging: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    job.depth_base = depth_scratch.base;
    job.stencil_base = stencil_scratch.base;
    job.clear_depth = depth32_from_float(value);
    job.protected_operation = g_protected_operation;
    const aurora::DispatchResult result =
        device->backend->rop(job, device->memory);
    if (!result.ok) {
        *error = "RTL D32S8 clear: " + result.fault.message;
        return VK_ERROR_DEVICE_LOST;
    }
    if (!device->memory.read(depth_scratch.base, d32.data(),
                             d32.size() * 4, &err) ||
        !device->memory.read(stencil_scratch.base, st.data(), st.size(),
                             &err)) {
        *error = "RTL D32S8 clear readback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    uint8_t* dst = image_pixels(device, image, &err);
    if (!dst) {
        *error = "RTL D32S8 clear writeback: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    dst += layer_offset;
    for (uint64_t i = 0; i < values; ++i) {
        const float d = depth_from_32(d32[static_cast<size_t>(i)]);
        std::memcpy(dst + i * 8, &d, 4);
        dst[i * 8 + 4] = st[static_cast<size_t>(i)];
    }
    continue;
    }
    return VK_SUCCESS;
}

// Fixed-function input assembler shared by the host and RTL graphics paths:
// fetches every vertex's attributes into the canonical 16-byte-per-location
// staging record the vertex shader reads. `first_vertex` is the effective
// vertex index of staging record 0 (the draw's firstVertex for a non-indexed
// draw, or the minimum referenced index for an indexed draw).
VkResult fetch_vertex_input_range(VkDevice_T* device, VkPipeline_T* p,
                                  const Cmd& cmd, uint32_t first_vertex,
                                  uint32_t count, uint32_t vpadded,
                                  uint32_t in_stride, uint32_t instance_index,
                                  std::vector<uint8_t>* fetched,
                                  std::string* error) {
    fetched->clear();
    if (in_stride == 0) return VK_SUCCESS;
    fetched->assign(static_cast<size_t>(vpadded) * in_stride, 0);
    std::string err;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t vertex_index =
            static_cast<uint64_t>(first_vertex) + i;
        uint8_t* rec = fetched->data() + static_cast<size_t>(i) * in_stride;
        for (const VkVertexInputAttributeDescription& ad :
             p->graphics.attributes) {
            const VkVertexInputBindingDescription* bd = nullptr;
            for (const VkVertexInputBindingDescription& cand :
                 p->graphics.bindings)
                if (cand.binding == ad.binding) bd = &cand;
            if (!bd) {
                *error = "vkCmdDraw: attribute refers to an unbound "
                         "vertex binding";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            auto vit = cmd.vertex_buffers.find(ad.binding);
            if (vit == cmd.vertex_buffers.end()) {
                *error = "vkCmdDraw: vertex binding " +
                         std::to_string(ad.binding) +
                         " was not bound with vkCmdBindVertexBuffers";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkBuffer_T* buf = vit->second.first;
            const VkDeviceSize base_offset = vit->second.second;
            const uint32_t comps = vertex_format_components(ad.format);
            if (comps == 0) {
                *error = "vkCmdDraw: unsupported vertex attribute format";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            uint32_t attr_bytes = aurora::fmt::bytes_per_texel(ad.format);
            if (attr_bytes == 0) attr_bytes = comps * 4u;
            uint32_t divisor = 0;
            auto dit = p->graphics.divisors.find(ad.binding);
            if (dit != p->graphics.divisors.end()) divisor = dit->second;
            // Vertex-input address calculation (Vulkan spec "Vertex Input
            // Address Calculation"): a vertex-rate binding advances per
            // vertex. An instance-rate binding with divisor N advances every
            // N instances from firstInstance:
            //   offset = (firstInstance + (instanceIndex - firstInstance) / N)
            // Divisor 0 repeats the firstInstance record for every instance.
            const bool instance_rate =
                bd->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
            uint64_t element_index = vertex_index;
            if (instance_rate) {
                const uint64_t inst =
                    static_cast<uint64_t>(instance_index) - cmd.first_instance;
                element_index =
                    divisor == 0
                        ? static_cast<uint64_t>(cmd.first_instance)
                        : static_cast<uint64_t>(cmd.first_instance) +
                              inst / divisor;
            }
            const uint64_t element_offset =
                element_index * bd->stride + ad.offset;
            VkDeviceSize bound_size = buf->size;
            auto sizit = cmd.vertex_buffer_sizes.find(ad.binding);
            if (sizit != cmd.vertex_buffer_sizes.end())
                bound_size = sizit->second;
            if (element_offset + attr_bytes > bound_size) {
                *error = std::string("vkCmdDraw: ") +
                         (!instance_rate
                              ? "vertex " + std::to_string(vertex_index)
                              : "instance " +
                                    std::to_string(instance_index) +
                                    " (divisor " +
                                    std::to_string(divisor) + ")") +
                         " attribute " + std::to_string(ad.location) +
                         " binding " + std::to_string(ad.binding) +
                         " is outside the bound vertex buffer" +
                         " (element_offset " +
                         std::to_string(element_offset) + ", attribute bytes " +
                         std::to_string(attr_bytes) + ", binding stride " +
                         std::to_string(bd->stride) + ", attribute offset " +
                         std::to_string(ad.offset) + ", buffer size " +
                         std::to_string(buf->size) + ", bound size " +
                         std::to_string(bound_size) + ", base offset " +
                         std::to_string(base_offset) + ")";
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            const uint64_t attrib_address =
                buf->device_address + base_offset + element_offset;
            // VUID-vkCmdDraw-format-10389/10390: without the legacy feature,
            // packed formats require address alignment to the format size and
            // non-packed formats to the component size.  With the feature
            // enabled all supported (non-64-bit) formats are unrestricted.
            const aurora::StageVarying* used_input = nullptr;
            for (const aurora::StageVarying& vi :
                 p->vertex_info.vertex_inputs) {
                if (vi.location == ad.location) {
                    used_input = &vi;
                    break;
                }
            }
            if (used_input) {
                const uint32_t align = vertex_format_required_alignment(
                    ad.format, device->legacy_vertex_attributes);
                if (align > 1 && (attrib_address % align) != 0) {
                    *error = std::string("vkCmdDraw: vertex attribute ") +
                             std::to_string(ad.location) +
                             " format " + std::to_string(static_cast<int>(
                                              ad.format)) +
                             " attribAddress 0x" +
                             std::to_string(attrib_address) + " is not " +
                             std::to_string(align) +
                             "-byte aligned (VUID-vkCmdDraw-format-" +
                             (vertex_format_is_packed(ad.format) ? "10389"
                                                                 : "10390") +
                             "); enable legacyVertexAttributes for "
                             "unaligned non-64-bit fetches";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (p->graphics.dyn_vertex_input &&
                    !device->legacy_vertex_attributes &&
                    !vertex_format_numeric_matches_shader_input(
                        ad.format, used_input->scalar)) {
                    *error = std::string("vkCmdDraw: dynamic vertex attribute "
                                         "location ") +
                             std::to_string(ad.location) +
                             " format numeric type does not match the vertex "
                             "shader input numeric type "
                             "(VUID-vkCmdDraw-Input-08734)";
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            const void* src = device->memory.host_pointer(
                attrib_address, attr_bytes, &err);
            if (!src) {
                *error = "vkCmdDraw: vertex fetch: " + err;
                return VK_ERROR_DEVICE_LOST;
            }
            // Convert the attribute's Vulkan format into the canonical
            // 16-byte 4x32-bit vertex shader input record.  Shader input
            // scalar types drive float vs integer interpretation; normalized
            // formats are normalized before conversion to float.
            const aurora::StageScalar in_scalar =
                used_input ? used_input->scalar
                           : aurora::StageScalar::Float32;
            const bool input_is_float =
                in_scalar == aurora::StageScalar::Float32 ||
                in_scalar == aurora::StageScalar::Float16;
            uint32_t words[4] = {0, 0, 0, 0x3f800000u};
            const uint8_t* sbytes = static_cast<const uint8_t*>(src);
            const bool table_fmt =
                aurora::fmt::find_format(ad.format) != nullptr &&
                aurora::fmt::bytes_per_texel(ad.format) != 0;
            if (table_fmt && input_is_float) {
                if (aurora::fmt::is_integer_format(ad.format)) {
                    if (aurora::fmt::is_sint_format(ad.format)) {
                        int32_t v[4] = {0, 0, 0, 1};
                        aurora::fmt::decode_buffer_s32(ad.format, sbytes, v);
                        for (int c = 0; c < 4; ++c) {
                            const float f = static_cast<float>(v[c]);
                            std::memcpy(&words[c], &f, 4);
                        }
                    } else {
                        uint32_t v[4] = {0, 0, 0, 1};
                        aurora::fmt::decode_buffer_u32(ad.format, sbytes, v);
                        for (int c = 0; c < 4; ++c) {
                            const float f = static_cast<float>(v[c]);
                            std::memcpy(&words[c], &f, 4);
                        }
                    }
                } else {
                    float f[4];
                    aurora::fmt::decode_buffer_f32(ad.format, sbytes, f);
                    for (int c = 0; c < 4; ++c)
                        std::memcpy(&words[c], &f[c], 4);
                }
            } else if (table_fmt && !input_is_float) {
                if (aurora::fmt::is_sint_format(ad.format) ||
                    in_scalar == aurora::StageScalar::SInt32 ||
                    in_scalar == aurora::StageScalar::SInt16) {
                    int32_t v[4] = {0, 0, 0, 1};
                    if (aurora::fmt::is_sint_format(ad.format)) {
                        aurora::fmt::decode_buffer_s32(ad.format, sbytes, v);
                    } else if (aurora::fmt::is_integer_format(ad.format)) {
                        uint32_t u[4];
                        aurora::fmt::decode_buffer_u32(ad.format, sbytes, u);
                        for (int c = 0; c < 4; ++c)
                            v[c] = static_cast<int32_t>(u[c]);
                    } else {
                        float f[4];
                        aurora::fmt::decode_buffer_f32(ad.format, sbytes, f);
                        for (int c = 0; c < 4; ++c)
                            v[c] = legacy_float_to_s32(f[c]);
                    }
                    for (int c = 0; c < 4; ++c)
                        std::memcpy(&words[c], &v[c], 4);
                } else {
                    uint32_t v[4] = {0, 0, 0, 1};
                    if (aurora::fmt::is_uint_format(ad.format)) {
                        aurora::fmt::decode_buffer_u32(ad.format, sbytes, v);
                    } else if (aurora::fmt::is_integer_format(ad.format)) {
                        int32_t s[4];
                        aurora::fmt::decode_buffer_s32(ad.format, sbytes, s);
                        for (int c = 0; c < 4; ++c)
                            v[c] = static_cast<uint32_t>(s[c]);
                    } else {
                        float f[4];
                        aurora::fmt::decode_buffer_f32(ad.format, sbytes, f);
                        for (int c = 0; c < 4; ++c)
                            v[c] = legacy_float_to_u32(f[c]);
                    }
                    for (int c = 0; c < 4; ++c)
                        std::memcpy(&words[c], &v[c], 4);
                }
            } else {
                // Legacy 32-bit copy path.
                std::memcpy(rec + 16ull * ad.location, src, comps * 4ull);
                if (comps < 4) {
                    const float one = 1.0f;
                    std::memcpy(rec + 16ull * ad.location + 12, &one, 4);
                }
            }
            if (in_scalar == aurora::StageScalar::Float16 ||
                in_scalar == aurora::StageScalar::SInt16 ||
                in_scalar == aurora::StageScalar::UInt16) {
                if (!table_fmt) {
                    *error = "vkCmdDraw: vertex attribute " +
                             std::to_string(ad.location) +
                             " uses a 16-bit shader input with an "
                             "unsupported legacy vertex format";
                    return VK_ERROR_FORMAT_NOT_SUPPORTED;
                }
                uint8_t packed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int c = 0; c < 4; ++c) {
                    uint16_t h = 0;
                    if (in_scalar == aurora::StageScalar::Float16) {
                        float f = 0.0f;
                        std::memcpy(&f, &words[c], 4);
                        h = aurora::f16_from_double(
                            static_cast<double>(f));
                    } else {
                        h = static_cast<uint16_t>(words[c] & 0xFFFFu);
                    }
                    std::memcpy(packed + 2 * c, &h, 2);
                }
                std::memcpy(rec + 16ull * ad.location, packed, 8);
            } else if (table_fmt) {
                std::memcpy(rec + 16ull * ad.location, words, 16);
            }
        }
    }
    return VK_SUCCESS;
}

// Number of primitives a draw produces for a supported topology.
uint32_t topology_primitive_count(VkPrimitiveTopology topology,
                                  uint32_t count) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
            return count / 3u;
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            return count;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
            return count / 2u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
            return count >= 2u ? count - 1u : 0u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
            return count / 4u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            return count >= 4u ? count - 3u : 0u;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
            return count / 6u;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
            return count >= 6u ? (count - 4u) / 2u : 0u;
        default:
            return count >= 3u ? count - 2u : 0u;
    }
}

// Topology position of component `k` of primitive `prim`. The caller always
// stores three positions per primitive. Points and line lists/strips duplicate
// their last vertex into the unused slot(s) so indices/restart/staging keep one
// uniform three-slot representation. Strips swap the first two vertices of
// every odd triangle so the winding matches the first triangle; fans always
// start at vertex 0. The last component is the provoking vertex for Vulkan's
// default LAST_VERTEX mode; a line's provoking vertex is its second vertex.
void topology_positions(VkPrimitiveTopology topology, uint32_t prim,
                        uint32_t p[3]) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
            p[0] = 3u * prim;
            p[1] = 3u * prim + 1u;
            p[2] = 3u * prim + 2u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
            p[0] = prim + (prim & 1u);
            p[1] = prim + ((prim & 1u) ^ 1u);
            p[2] = prim + 2u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            p[0] = prim;
            p[1] = prim;
            p[2] = prim;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
            p[0] = 2u * prim;
            p[1] = 2u * prim + 1u;
            p[2] = 2u * prim + 1u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
            p[0] = prim;
            p[1] = prim + 1u;
            p[2] = prim + 1u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
            // Four vertices [adj, v0, v1, adj]; the main line is slots 1,2.
            p[0] = 4u * prim + 1u;
            p[1] = 4u * prim + 2u;
            p[2] = 4u * prim + 2u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            // Segment-local window [j, j+1, j+2, j+3]; main line slots 1,2.
            p[0] = prim + 1u;
            p[1] = prim + 2u;
            p[2] = prim + 2u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
            // Six vertices [v0, a, v1, a, v2, a]; main triangle slots 0,2,4.
            p[0] = 6u * prim;
            p[1] = 6u * prim + 2u;
            p[2] = 6u * prim + 4u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: {
            // Window advances by two; Vulkan's p0,p2,p4 swaps the last two
            // main vertices on odd primitives so winding stays consistent.
            const uint32_t base = 2u * prim;
            p[0] = base;
            p[1] = (prim & 1u) ? base + 4u : base + 2u;
            p[2] = (prim & 1u) ? base + 2u : base + 4u;
            break;
        }
        default:
            p[0] = 0u;
            p[1] = prim + 1u;
            p[2] = prim + 2u;
            break;
    }
}

// Number of raw index/window positions fetched per primitive. Adjacency
// lines fetch four vertices and adjacency triangles fetch six so the host
// stages/validates the full window exactly like the RTL assembler.
uint32_t topology_fetch_count(VkPrimitiveTopology topology) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            return 1u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
            return 2u;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            return 4u;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
            return 6u;
        default:
            return 3u;
    }
}

// Fetched index positions for one non-restarted primitive. For adjacency
// triangle strips this is the six consecutive slots starting at 2*prim;
// Vulkan's geometry-shader p_i ordering can also mention the neighbouring
// strip vertices, but without a geometry stage they are never consumed.
void topology_fetch_positions(VkPrimitiveTopology topology, uint32_t prim,
                              uint32_t p[6]) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            p[0] = prim;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
            p[0] = 2u * prim;
            p[1] = 2u * prim + 1u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
            p[0] = prim;
            p[1] = prim + 1u;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
            for (uint32_t k = 0; k < 4; ++k) p[k] = 4u * prim + k;
            break;
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            for (uint32_t k = 0; k < 4; ++k) p[k] = prim + k;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
            for (uint32_t k = 0; k < 6; ++k) p[k] = 6u * prim + k;
            break;
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
            for (uint32_t k = 0; k < 6; ++k) p[k] = 2u * prim + k;
            break;
        default:
            topology_positions(topology, prim, p);
            break;
    }
}

bool index_element_bytes(VkIndexType type, uint32_t* out) {
    switch (type) {
        case VK_INDEX_TYPE_UINT8_EXT:
            *out = 1;
            return true;
        case VK_INDEX_TYPE_UINT16:
            *out = 2;
            return true;
        case VK_INDEX_TYPE_UINT32:
            *out = 4;
            return true;
        default:
            return false;
    }
}

// Primitive-restart reset value for the supported index types.
bool index_restart_value(VkIndexType type, uint32_t* out) {
    switch (type) {
        case VK_INDEX_TYPE_UINT8_EXT:
            *out = 0xFFu;
            return true;
        case VK_INDEX_TYPE_UINT16:
            *out = 0xFFFFu;
            return true;
        case VK_INDEX_TYPE_UINT32:
            *out = 0xFFFFFFFFu;
            return true;
        default:
            return false;
    }
}

// RTL/RasterJob index_format encoding. Values 0/1 are the legacy UINT16 and
// UINT32 encodings; 2 selects UINT8. 3 is reserved/invalid.
bool index_format_code(VkIndexType type, uint32_t* out) {
    switch (type) {
        case VK_INDEX_TYPE_UINT16:
            *out = 0;
            return true;
        case VK_INDEX_TYPE_UINT32:
            *out = 1;
            return true;
        case VK_INDEX_TYPE_UINT8_EXT:
            *out = 2;
            return true;
        default:
            return false;
    }
}

// Reads the draw's index values and validates the bound index buffer range.
VkResult read_draw_indices(VkDevice_T* device, const Cmd& cmd,
                           std::vector<uint32_t>* indices,
                           std::string* error) {
    indices->clear();
    if (cmd.index_type == VK_INDEX_TYPE_UINT8_EXT &&
        !device->index_type_uint8) {
        *error = "vkCmdDrawIndexed: VK_INDEX_TYPE_UINT8_EXT requires the "
                 "indexTypeUint8 feature and VK_EXT_index_type_uint8/"
                 "VK_KHR_index_type_uint8 extension";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    uint32_t element = 0;
    if (!index_element_bytes(cmd.index_type, &element)) {
        *error = "vkCmdDrawIndexed: only UINT8, UINT16 and UINT32 index "
                 "buffers are supported";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (cmd.null_index_buffer) {
        if (!maintenance6_feature_enabled(device)) {
            *error = "vkCmdDrawIndexed: VK_NULL_HANDLE index buffer requires "
                     "the VK_KHR_maintenance6 extension and maintenance6 "
                     "feature";
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // Every index fetched from a null index buffer is zero.
        indices->assign(cmd.index_count, 0u);
        return VK_SUCCESS;
    }
    VkBuffer_T* buf = cmd.index_buffer;
    if (!buf || !is_obj(&buf->h, ObjType::Buffer) || !buf->bound) {
        *error = "vkCmdDrawIndexed: no index buffer is bound";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint64_t begin =
        (static_cast<uint64_t>(cmd.first_index) * element);
    const uint64_t bytes =
        static_cast<uint64_t>(cmd.index_count) * element;
    const VkDeviceSize bound_size = cmd.index_size;
    const bool in_range =
        begin <= bound_size && bytes <= bound_size - begin;
    if (!in_range && !device->robust_buffer_access2) {
        *error = "vkCmdDrawIndexed: index range [" +
                 std::to_string(cmd.first_index) + ", +" +
                 std::to_string(cmd.index_count) +
                 ") is outside the bound index buffer range (" +
                 std::to_string(bound_size) + " bytes) "
                 "(VUID-vkCmdDrawIndexed-robustBufferAccess2-08798)";
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    uint32_t fetch_count = cmd.index_count;
    if (!in_range)
        fetch_count = begin < bound_size
                          ? static_cast<uint32_t>(
                                std::min<uint64_t>(
                                    cmd.index_count,
                                    (bound_size - begin) / element))
                          : 0u;
    indices->assign(cmd.index_count, 0u);
    if (fetch_count == 0) return VK_SUCCESS;
    const uint64_t fetch_bytes =
        static_cast<uint64_t>(fetch_count) * element;
    std::string err;
    const void* src = device->memory.host_pointer(
        buf->device_address + cmd.index_offset + begin,
        fetch_bytes ? fetch_bytes : 1u, &err);
    if (!src) {
        *error = "vkCmdDrawIndexed: index fetch: " + err;
        return VK_ERROR_DEVICE_LOST;
    }
    if (element == 1) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        for (uint32_t i = 0; i < fetch_count; ++i) (*indices)[i] = p[i];
    } else if (element == 2) {
        const uint16_t* p = static_cast<const uint16_t*>(src);
        for (uint32_t i = 0; i < fetch_count; ++i) (*indices)[i] = p[i];
    } else {
        const uint32_t* p = static_cast<const uint32_t*>(src);
        for (uint32_t i = 0; i < fetch_count; ++i) (*indices)[i] = p[i];
    }
    return VK_SUCCESS;
}

// Host-side draw preparation shared by both backends: reads the index buffer
// (if any), validates the effective vertex range and derives the primitive
// count. The RTL assembler receives the same topology/primitive/base-index
// values and refetches the indices itself.

// Vulkan provoking vertex selection in terms of the three-slot rasterized
// primitive stored in prim_slots:
//   triangle list/list-adjacency: first v0, last v2
//   triangle strip: first v_i of each sliding window (odd triangles swap the
//     first two rasterized slots for winding, so the unwound window start is
//     slot 1 there), last v_{i+2}
//   triangle fan: first v_{i+1}, last v_{i+2}
//   triangle strip adjacency: first window slot 0, last window slot 4 (slot 1
//     of the winding-swapped odd tuple)
//   lines (including adjacency): first endpoint, last endpoint; points v0.
ProvokingSlotPair topology_provoking_slots(VkPrimitiveTopology topology,
                                           uint32_t prim) {
    switch (topology) {
        case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
            return {0, 0};
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
        case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
        case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
            return {0, 1};
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
            return {0, 2};
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
            return {static_cast<uint8_t>((prim & 1u) ? 1u : 0u), 2};
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
            return {1, 2};
        case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
            return {0, static_cast<uint8_t>((prim & 1u) ? 1u : 2u)};
        default:
            return {0, 2};
    }
}


// Expands the draw's index list into post-restart primitive topology
// positions. A reset value ends the current segment; only windows or complete
// list primitives fully inside one segment generate a primitive. Strip/fan
// winding parity and fan origin are segment-local; list topologies have no
// parity state and simply discard an incomplete trailing primitive segment.
void restart_primitive_slots(VkPrimitiveTopology topology,
                             const std::vector<uint32_t>& indices,
                             uint32_t reset, std::vector<uint32_t>* slots,
                             std::vector<uint32_t>* fetch_slots,
                             std::vector<uint8_t>* provoking_first,
                             std::vector<uint8_t>* provoking_last) {
    slots->clear();
    fetch_slots->clear();
    provoking_first->clear();
    provoking_last->clear();
    const uint32_t fstride = topology_fetch_count(topology);
    auto emit = [&](uint32_t a, uint32_t b, uint32_t c,
                    const uint32_t* fetch, uint32_t local_prim) {
        slots->push_back(a);
        slots->push_back(b);
        slots->push_back(c);
        fetch_slots->insert(fetch_slots->end(), fetch, fetch + fstride);
        const ProvokingSlotPair ps =
            topology_provoking_slots(topology, local_prim);
        provoking_first->push_back(ps.first);
        provoking_last->push_back(ps.last);
    };
    size_t begin = 0;
    for (size_t i = 0; i <= indices.size(); ++i) {
        if (i != indices.size() && indices[i] != reset) continue;
        const size_t len = i - begin;
        const uint32_t b = static_cast<uint32_t>(begin);
        if (list_restart_topology(topology)) {
            const uint32_t n = topology_fetch_count(topology);
            const uint32_t nprim =
                len >= n ? static_cast<uint32_t>(len / n) : 0u;
            for (uint32_t j = 0; j < nprim; ++j) {
                const uint32_t base = b + j * n;
                uint32_t pos[3];
                switch (topology) {
                    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
                        pos[0] = base;
                        pos[1] = base;
                        pos[2] = base;
                        break;
                    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
                        pos[0] = base;
                        pos[1] = base + 1u;
                        pos[2] = base + 1u;
                        break;
                    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
                        pos[0] = base;
                        pos[1] = base + 1u;
                        pos[2] = base + 2u;
                        break;
                    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
                        pos[0] = base + 1u;
                        pos[1] = base + 2u;
                        pos[2] = base + 2u;
                        break;
                    default:  // VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY
                        pos[0] = base;
                        pos[1] = base + 2u;
                        pos[2] = base + 4u;
                        break;
                }
                uint32_t f[6];
                for (uint32_t k = 0; k < n; ++k) f[k] = base + k;
                emit(pos[0], pos[1], pos[2], f, j);
            }
        } else if (topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP) {
            for (uint32_t j = 0; j + 1 < len; ++j) {
                const uint32_t f[2] = {b + j, b + j + 1u};
                emit(b + j, b + j + 1u, b + j + 1u, f, j);
            }
        } else if (topology ==
                   VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY) {
            for (uint32_t j = 0; j + 3 < len; ++j) {
                const uint32_t f[4] = {b + j, b + j + 1u, b + j + 2u,
                                       b + j + 3u};
                emit(b + j + 1u, b + j + 2u, b + j + 2u, f, j);
            }
        } else if (topology ==
                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY) {
            const uint32_t n =
                len >= 4 ? static_cast<uint32_t>((len - 4) / 2) : 0u;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t base = b + 2u * j;
                const uint32_t f[6] = {base, base + 1u, base + 2u,
                                       base + 3u, base + 4u, base + 5u};
                if (j & 1u) {
                    emit(base, base + 4u, base + 2u, f, j);
                } else {
                    emit(base, base + 2u, base + 4u, f, j);
                }
            }
        } else if (len >= 3) {
            for (uint32_t j = 0; j + 2 < len; ++j) {
                uint32_t a, c2, d;
                if (topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP) {
                    a = b + j + (j & 1u);
                    c2 = b + j + ((j & 1u) ^ 1u);
                    d = b + j + 2u;
                } else {
                    a = b;
                    c2 = b + j + 1u;
                    d = b + j + 2u;
                }
                const uint32_t f[3] = {a, c2, d};
                emit(a, c2, d, f, j);
            }
        }
        begin = i + 1;
    }
}

// Bring-up bound on the vertex range an indexed draw may touch. Sparse index
// buffers are staged as one contiguous range, so a huge spread is rejected
// loudly instead of allocating an unbounded record array.

VkResult prepare_draw_inputs(VkDevice_T* device, const Cmd& cmd,
                             VkPipeline_T* p, DrawInputs* out,
                             std::string* error) {
    *out = DrawInputs{};
    const VkPrimitiveTopology topology = p->graphics.topology;
    const bool restart_topology =
        strip_topology(topology) ||
        (list_restart_topology(topology) && device &&
         device->primitive_topology_list_restart);
    if (p->graphics.primitive_restart && !restart_topology) {
        *error = "vkCmdDraw: primitive restart requires a strip topology or "
                 "the primitiveTopologyListRestart feature from "
                 "VK_EXT_primitive_topology_list_restart on list topologies";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool restart = p->graphics.primitive_restart && restart_topology;
    out->fetch_stride = topology_fetch_count(topology);
    if (!cmd.indexed) {
        out->fetch_first = cmd.first_vertex;
        out->staged_count = cmd.vertex_count;
        out->base_vertex = 0;
        out->prim_count = topology_primitive_count(topology,
                                                   cmd.vertex_count);
        out->prim_slots.reserve(3ull * out->prim_count);
        out->fetch_slots.reserve(
            static_cast<size_t>(out->fetch_stride) * out->prim_count);
        out->provoking_first.reserve(out->prim_count);
        out->provoking_last.reserve(out->prim_count);
        for (uint32_t t = 0; t < out->prim_count; ++t) {
            uint32_t pos[3];
            topology_positions(topology, t, pos);
            out->prim_slots.insert(out->prim_slots.end(), pos, pos + 3);
            uint32_t fp[6];
            topology_fetch_positions(topology, t, fp);
            out->fetch_slots.insert(out->fetch_slots.end(), fp,
                                    fp + out->fetch_stride);
            const ProvokingSlotPair ps =
                topology_provoking_slots(topology, t);
            out->provoking_first.push_back(ps.first);
            out->provoking_last.push_back(ps.last);
        }
        return VK_SUCCESS;
    }
    VkResult vr = read_draw_indices(device, cmd, &out->indices, error);
    if (vr != VK_SUCCESS) return vr;
    uint32_t reset = 0;
    if (restart && !index_restart_value(cmd.index_type, &reset)) {
        *error = "vkCmdDrawIndexed: primitive restart needs a UINT8, UINT16 "
                 "or UINT32 index buffer";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    // Every fetched index must fit maxDrawIndexedIndexValue; with primitive
    // restart enabled the format's reset value is a segment marker rather
    // than a vertex index and is exempt.
    {
        const uint32_t max_index_value =
            device->props.limits.maxDrawIndexedIndexValue;
        for (uint32_t raw : out->indices) {
            if (restart && raw == reset) continue;
            if (raw > max_index_value) {
                *error = "vkCmdDrawIndexed: index " + std::to_string(raw) +
                         " exceeds maxDrawIndexedIndexValue " +
                         std::to_string(max_index_value);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    }
    if (restart) {
        restart_primitive_slots(topology, out->indices, reset,
                                &out->prim_slots, &out->fetch_slots,
                                &out->provoking_first,
                                &out->provoking_last);
        out->prim_count = static_cast<uint32_t>(out->prim_slots.size() / 3);
    } else {
        out->prim_count = topology_primitive_count(topology, cmd.index_count);
        out->prim_slots.reserve(3ull * out->prim_count);
        out->fetch_slots.reserve(
            static_cast<size_t>(out->fetch_stride) * out->prim_count);
        out->provoking_first.reserve(out->prim_count);
        out->provoking_last.reserve(out->prim_count);
        for (uint32_t t = 0; t < out->prim_count; ++t) {
            uint32_t pos[3];
            topology_positions(topology, t, pos);
            out->prim_slots.insert(out->prim_slots.end(), pos, pos + 3);
            uint32_t fp[6];
            topology_fetch_positions(topology, t, fp);
            out->fetch_slots.insert(out->fetch_slots.end(), fp,
                                    fp + out->fetch_stride);
            const ProvokingSlotPair ps =
                topology_provoking_slots(topology, t);
            out->provoking_first.push_back(ps.first);
            out->provoking_last.push_back(ps.last);
        }
    }
    if (out->prim_count == 0) return VK_SUCCESS;
    int64_t min_eff = std::numeric_limits<int64_t>::max();
    int64_t max_eff = std::numeric_limits<int64_t>::min();
    for (uint32_t pos : out->fetch_slots) {
        const uint32_t raw = out->indices[pos];
        const int64_t eff =
            static_cast<int64_t>(cmd.vertex_offset) + raw;
        if (eff < 0 || eff > static_cast<int64_t>(0xFFFFFFFFu)) {
            *error = "vkCmdDrawIndexed: index " + std::to_string(raw) +
                     " with vertexOffset " +
                     std::to_string(cmd.vertex_offset) +
                     " is outside the 32-bit vertex index range";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        min_eff = std::min(min_eff, eff);
        max_eff = std::max(max_eff, eff);
    }
    // A draw with primitives references at least one fetched index slot; a
    // draw made entirely of reset values has prim_count 0 (handled above).
    const uint64_t staged =
        static_cast<uint64_t>(max_eff) - static_cast<uint64_t>(min_eff) + 1u;
    if (staged == 0 || staged > kMaxIndexedStagedVertices) {
        *error = "vkCmdDrawIndexed: the referenced vertex range spans " +
                 std::to_string(staged) +
                 " vertices; the RTL backend stages a contiguous range of "
                 "at most " + std::to_string(kMaxIndexedStagedVertices);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    out->fetch_first = static_cast<uint32_t>(min_eff);
    out->base_vertex = static_cast<uint32_t>(min_eff);
    out->staged_count = static_cast<uint32_t>(staged);
    return VK_SUCCESS;
}


// Accumulate bounded core pipeline-statistics counters for one graphics draw.
// Input-assembly vertices/primitives, vertex-shader invocations and clipping
// counters are derived from the same validated draw/primitive metadata that
// feeds both the host and RTL execution paths; the fragment-shader invocation
// count comes from the rasterizer/glue for the path actually executed. Stages
// this bounded device does not implement (geometry and tessellation) report
// zero, matching their disabled feature bits.
void record_graphics_pipeline_stats(QueryExecuteState* q,
                                    const VkPipeline_T* p, const Cmd& cmd,
                                    const DrawInputs& din,
                                    uint64_t fragment_invocations) {
    if (!active_query_slot(q, VK_QUERY_TYPE_PIPELINE_STATISTICS)) return;
    const uint64_t input_count =
        cmd.indexed ? static_cast<uint64_t>(cmd.index_count)
                    : static_cast<uint64_t>(cmd.vertex_count);
    const uint64_t instances = static_cast<uint64_t>(cmd.instance_count);
    const uint64_t vertices = input_count * instances;
    const uint64_t primitives =
        static_cast<uint64_t>(din.prim_count) * instances;
    add_pipeline_statistic(q, kStatInputAssemblyVertices, vertices);
    add_pipeline_statistic(q, kStatInputAssemblyPrimitives, primitives);
    add_pipeline_statistic(q, kStatVertexShaderInvocations, vertices);
    // Clipping counters describe primitive assembly/clipping, which still
    // runs for a vertex-only pipeline (the fragment stage is simply absent).
    add_pipeline_statistic(q, kStatClippingInvocations, primitives);
    add_pipeline_statistic(q, kStatClippingPrimitives, primitives);
    add_pipeline_statistic(q, kStatFragmentShaderInvocations,
                           p && p->has_fragment ? fragment_invocations : 0);
}

// One draw target: either the render-pass framebuffer or the attachments of
// the active VkRenderingInfo.  Both feed the identical RTL/RefBackend path.

bool resolve_render_target(const Cmd& cmd, RenderTarget* t,
                           std::string* error) {
    t->color_locations.clear();
    if (cmd.dynamic_rendering) {
        t->colors.clear();
        t->color_formats.clear();
        t->color_views = cmd.color_views;
        for (size_t i = 0; i < cmd.color_views.size(); ++i) {
            VkImageView_T* v = cmd.color_views[i];
            if (!v || !is_obj(&v->h, ObjType::ImageView) || !v->image ||
                !is_obj(&v->image->h, ObjType::Image)) {
                *error = "vkCmdDraw: dynamic rendering has no valid colour "
                         "attachment view " + std::to_string(i);
                return false;
            }
            if (!v->image->bound) {
                *error = "vkCmdDraw: dynamic colour attachment " +
                         std::to_string(i) + " image is not bound";
                return false;
            }
            if (!t->colors.empty()) {
                VkImageView_T* first = cmd.color_views[0];
                const ViewGeometry gv = image_view_geometry(v);
                const ViewGeometry gf = image_view_geometry(first);
                if (!gv.ok || !gf.ok || gv.width != gf.width ||
                    gv.height != gf.height) {
                    *error = "vkCmdDraw: dynamic colour attachment " +
                             std::to_string(i) +
                             " extent differs from attachment 0";
                    return false;
                }
            }
            t->colors.push_back(v->image);
            t->color_formats.push_back(v->format);
            t->color_locations.push_back(static_cast<uint32_t>(i));
        }
        t->color = t->colors.empty() ? nullptr : t->colors[0];
        // Dynamic rendering can bind zero colour attachments: depth/stencil
        // attachments then provide the target extent. A stencil-only S8_UINT
        // attachment is stored through the single depth/stencil image slot.
        VkImageView_T* depth_slot_view = nullptr;
        if (cmd.has_depth) {
            depth_slot_view = cmd.depth_view;
        } else if (cmd.has_stencil) {
            depth_slot_view = cmd.stencil_view;
        }
        t->depth_view = depth_slot_view;
        t->depth = nullptr;
        t->depth_format = VK_FORMAT_UNDEFINED;
        t->has_depth = false;
        t->has_stencil = cmd.has_stencil;
        if (depth_slot_view) {
            t->depth_format = depth_slot_view->format;
            if (!is_obj(&depth_slot_view->h, ObjType::ImageView) ||
                !depth_slot_view->image ||
                !is_obj(&depth_slot_view->image->h, ObjType::Image)) {
                *error = "vkCmdDraw: dynamic rendering has no valid depth "
                         "attachment view";
                return false;
            }
            t->depth = depth_slot_view->image;
            if (!t->depth->bound) {
                *error = "vkCmdDraw: dynamic depth attachment image is not "
                         "bound";
                return false;
            }
            t->has_depth = true;
        }
        VkImageView_T* anchor_view =
            !cmd.color_views.empty()
                ? cmd.color_views[0]
                : depth_slot_view;
        if (!anchor_view || !anchor_view->image) {
            *error = "vkCmdDraw: dynamic rendering has no attachment target";
            return false;
        }
        VkImage_T* anchor = anchor_view->image;
        const ViewGeometry ag = image_view_geometry(anchor_view);
        if (!ag.ok) {
            *error = "vkCmdDraw: dynamic rendering attachment geometry is "
                     "invalid";
            return false;
        }
        t->width = ag.width;
        t->height = ag.height;
        t->samples = image_sample_count(anchor);
        return true;
    }
    VkFramebuffer_T* fb = cmd.framebuffer;
    if (!fb || !is_obj(&fb->h, ObjType::Framebuffer)) {
        *error = "vkCmdDraw: invalid framebuffer";
        return false;
    }
    VkRenderPass_T* rp =
        cmd.render_pass ? cmd.render_pass
                        : (fb->render_pass ? fb->render_pass : nullptr);
    if (!rp || cmd.subpass >= rp->subpasses.size()) {
        *error = "vkCmdDraw: invalid render-pass subpass " +
                 std::to_string(cmd.subpass);
        return false;
    }
    const VkRenderSubpassDesc& sub = rp->subpasses[cmd.subpass];
    t->colors.clear();
    t->color_views.clear();
    t->color_formats.clear();
    t->color_locations.clear();
    FramebufferViewSet fallback_views;
    const FramebufferViewSet* resolved = &cmd.fb_views;
    if (!cmd.has_fb_views) {
        fallback_views = framebuffer_view_set(fb);
        resolved = &fallback_views;
    }
    const std::vector<VkImageView_T*>& views = resolved->attachments;
    for (uint32_t loc = 0; loc < sub.colors.size(); ++loc) {
        const VkAttachmentReference& ref = sub.colors[loc];
        if (ref.attachment == VK_ATTACHMENT_UNUSED) continue;
        if (ref.attachment >= views.size()) {
            *error = "vkCmdDraw: framebuffer has no attachment view for "
                     "colour attachment " +
                     std::to_string(ref.attachment);
            return false;
        }
        VkImageView_T* v = views[ref.attachment];
        if (!v || !is_obj(&v->h, ObjType::ImageView) || !v->image ||
            !is_obj(&v->image->h, ObjType::Image) || !v->image->bound) {
            *error = "vkCmdDraw: framebuffer colour attachment image is not "
                     "bound";
            return false;
        }
        const ViewGeometry gv = image_view_geometry(v);
        if (!gv.ok || gv.width < fb->width || gv.height < fb->height) {
            *error = "vkCmdDraw: framebuffer colour attachment " +
                     std::to_string(loc) +
                     " view extent is smaller than the framebuffer";
            return false;
        }
        if (!t->colors.empty()) {
            const ViewGeometry gf = image_view_geometry(t->color_views[0]);
            if (!gf.ok || gv.width != gf.width || gv.height != gf.height) {
                *error = "vkCmdDraw: framebuffer colour attachment extents "
                         "differ";
                return false;
            }
        }
        t->colors.push_back(v->image);
        t->color_views.push_back(v);
        t->color_formats.push_back(v->format);
        t->color_locations.push_back(loc);
    }
    t->color = t->colors.empty() ? nullptr : t->colors[0];
    t->width = fb->width;
    t->height = fb->height;
    t->has_depth = sub.has_depth;
    t->depth_view = nullptr;
    t->depth = nullptr;
    t->depth_format = VK_FORMAT_UNDEFINED;
    if (sub.has_depth) {
        const uint32_t da = sub.depth.attachment;
        if (da >= views.size()) {
            *error = "vkCmdDraw: framebuffer has no attachment view for "
                     "depth/stencil attachment " + std::to_string(da);
            return false;
        }
        t->depth_view = views[da];
        if (!t->depth_view || !t->depth_view->image ||
            !is_obj(&t->depth_view->image->h, ObjType::Image) ||
            !t->depth_view->image->bound) {
            *error = "vkCmdDraw: framebuffer has no bound depth attachment";
            return false;
        }
        t->depth = t->depth_view->image;
        t->depth_format = t->depth_view->format;
    }
    t->samples = t->color ? image_sample_count(t->color)
                          : (t->depth ? image_sample_count(t->depth) : 1u);
    if (!t->color && !t->depth) {
        // A render pass subpass may have no attachments (occlusion/stencil
        // output is discarded). The rasterization sample count still comes
        // from the bound graphics pipeline's VkPipelineMultisampleStateCreate
        // Info::rasterizationSamples so multisample occlusion queries count
        // per-sample coverage correctly.
        const VkSampleCountFlagBits pipeline_samples =
            cmd.has_graphics_snapshot
                ? cmd.graphics.rasterization_samples
                : (cmd.pipeline && cmd.pipeline->kind == PipelineKind::Graphics
                       ? cmd.pipeline->graphics.rasterization_samples
                       : VK_SAMPLE_COUNT_1_BIT);
        t->samples = static_cast<uint32_t>(pipeline_samples);
    }
    // A render-pass depth/stencil attachment binds both aspects of a combined
    // format; dynamic rendering binds the stencil aspect only when
    // pStencilAttachment is supplied.
    t->has_stencil =
        t->has_depth && t->depth && is_stencil_image_format(t->depth->info.format);
    return true;
}

// vkCmdDraw on the RTL: vertex shader on the RTL, rasterizer on the RTL,
// fragment shader on the RTL, ROP on the RTL.  The host moves data between the
// stages because the A20 rasterizer forwards only v0 (no interpolation);
// top-left coverage, scissor and every other pixel decision the hardware owns
// stay in the hardware.

}  // namespace aurora_icd
