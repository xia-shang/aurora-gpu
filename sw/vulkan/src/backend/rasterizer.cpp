// Aurora software rasterizer: edge functions and perspective-correct
// interpolation for the Vulkan graphics subset.  See aurora/rasterizer.hpp for
// the contract and the documented limitations.
#include "aurora/rasterizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace aurora {
namespace {

// Exact wide-line coverage arithmetic needs the same signed 128-bit wrap as
// the RTL; keep the compiler extension behind __extension__ for -pedantic.
__extension__ typedef __int128 raster_i128;

int64_t q16_16(double value) {
    if (!std::isfinite(value)) return 0;
    const double scaled = std::floor(value * 65536.0 + 0.5);
    if (scaled >= 9223372036854775807.0) return INT64_MAX;
    if (scaled <= -9223372036854775807.0) return INT64_MIN + 1;
    return static_cast<int64_t>(scaled);
}

// Butt-capped rectangle test matching Rasterizer.scala wideLineCoveredAt:
// L2 > 0, 0 <= U < L2 (half-open final cap), 4*V*V <= L2*width^2 (inclusive
// lateral edges), with signed 128-bit truncating wrap.
bool wide_line_covers(double ax, double ay, double bx, double by, double w,
                      int64_t px, int64_t py) {
    const int64_t axq = q16_16(ax);
    const int64_t ayq = q16_16(ay);
    const int64_t bxq = q16_16(bx);
    const int64_t byq = q16_16(by);
    const raster_i128 dx = static_cast<raster_i128>(bxq) - axq;
    const raster_i128 dy = static_cast<raster_i128>(byq) - ayq;
    const raster_i128 qx = static_cast<raster_i128>(px) - axq;
    const raster_i128 qy = static_cast<raster_i128>(py) - ayq;
    const raster_i128 l2 = dx * dx + dy * dy;
    const raster_i128 u = qx * dx + qy * dy;
    const raster_i128 v = dx * qy - dy * qx;
    const int64_t wq = q16_16(w);
    const raster_i128 w2 = static_cast<raster_i128>(wq) * wq;
    const raster_i128 lhs = 4 * v * v;
    const raster_i128 rhs = l2 * w2;
    return l2 > 0 && u >= 0 && u < l2 && lhs <= rhs;
}

// Standard 4x sample positions (D3D/Vulkan reference pattern).
constexpr float kSamplePositions4[4][2] = {
    {0.375f, 0.125f},
    {0.875f, 0.375f},
    {0.125f, 0.625f},
    {0.625f, 0.875f},
};

// Standard Vulkan/D3D 8x sample positions.
constexpr float kSamplePositions8[8][2] = {
    {0.5625f, 0.3125f},
    {0.4375f, 0.6875f},
    {0.8125f, 0.5625f},
    {0.3125f, 0.1875f},
    {0.1875f, 0.8125f},
    {0.0625f, 0.4375f},
    {0.6875f, 0.9375f},
    {0.9375f, 0.0625f},
};

// Fixed-sample offsets in Q16.16, matching the RTL rasterizer.  Averaged
// centroid = floor((sum(covered offsets) + floor(count/2)) / count), i.e.
// round-to-nearest with ties toward +infinity; a fully covered pixel averages
// to 0.5.  Zero covered samples are discarded by the scan (guarded to 0.5).
constexpr int32_t kSampleOffX4[4] = {0x6000, 0xE000, 0x2000, 0xA000};
constexpr int32_t kSampleOffY4[4] = {0x2000, 0x6000, 0xA000, 0xE000};
constexpr int32_t kSampleOffX8[8] = {0x9000, 0x7000, 0xD000, 0x5000,
                                     0x3000, 0x1000, 0xB000, 0xF000};
constexpr int32_t kSampleOffY8[8] = {0x5000, 0xB000, 0x9000, 0x3000,
                                     0xD000, 0x7000, 0xF000, 0x1000};

void averaged_centroid_offset(uint32_t samples, uint32_t coverage, float* ox,
                              float* oy) {
    const uint32_t nsamples = samples == 8 ? 8u : 4u;
    uint64_t sx = 0, sy = 0;
    uint32_t count = 0;
    for (uint32_t s = 0; s < nsamples; ++s) {
        if ((coverage & (1u << s)) == 0) continue;
        sx += static_cast<uint32_t>(
            samples == 8 ? kSampleOffX8[s] : kSampleOffX4[s]);
        sy += static_cast<uint32_t>(
            samples == 8 ? kSampleOffY8[s] : kSampleOffY4[s]);
        ++count;
    }
    if (count == 0) {
        *ox = 0.5f;
        *oy = 0.5f;
        return;
    }
    const uint64_t cx = (sx + count / 2u) / count;
    const uint64_t cy = (sy + count / 2u) / count;
    *ox = static_cast<float>(cx) / 65536.0f;
    *oy = static_cast<float>(cy) / 65536.0f;
}

struct ClipVertex {
    double clip[4] = {0.0, 0.0, 0.0, 1.0};
    double point_size = 0.0;
    std::vector<double> vary;
    double clip_distance[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double cull_distance[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

ClipVertex lerp_clip_vertex(const ClipVertex& a, const ClipVertex& b,
                           double t) {
    ClipVertex v;
    for (int c = 0; c < 4; ++c)
        v.clip[c] = a.clip[c] + t * (b.clip[c] - a.clip[c]);
    v.point_size = a.point_size + t * (b.point_size - a.point_size);
    v.vary.resize(a.vary.size());
    for (size_t c = 0; c < a.vary.size(); ++c)
        v.vary[c] = a.vary[c] + t * (b.vary[c] - a.vary[c]);
    for (int c = 0; c < 8; ++c) {
        v.clip_distance[c] =
            a.clip_distance[c] + t * (b.clip_distance[c] - a.clip_distance[c]);
        v.cull_distance[c] =
            a.cull_distance[c] + t * (b.cull_distance[c] - a.cull_distance[c]);
    }
    return v;
}

struct ScreenVertex {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;  // NDC z in the Vulkan [0, 1] convention
    double w = 1.0;
    std::vector<double> vary;
};

double edge(double ax, double ay, double bx, double by, double px, double py) {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

bool clip_near(const ClipVertex* in, uint32_t n, double eps,
               std::vector<ClipVertex>* out) {
    out->clear();
    if (n < 3) return false;
    for (uint32_t i = 0; i < n; ++i) {
        const ClipVertex& a = in[i];
        const ClipVertex& b = in[(i + 1) % n];
        const bool a_in = a.clip[3] >= eps;
        const bool b_in = b.clip[3] >= eps;
        if (a_in) out->push_back(a);
        if (a_in != b_in) {
            const double t = (eps - a.clip[3]) / (b.clip[3] - a.clip[3]);
            out->push_back(lerp_clip_vertex(a, b, t));
        }
    }
    return out->size() >= 3;
}

// Clip a line segment against the Vulkan depth range 0 <= z <= w (or
// -w <= z <= w for VK_EXT_depth_clip_control negativeOneToOne) and the
// positive-w near plane. Unlike the polygon clipper this returns at most two
// endpoints and never duplicates the wrap edge.
bool clip_line_depth(const ClipVertex& a, const ClipVertex& b, double eps,
                     bool clip_depth, bool negative_one_to_one,
                     ClipVertex out[2]) {
    double t0 = 0.0, t1 = 1.0;
    auto clip_plane = [&](double fa, double fb) -> bool {
        // fa + t*(fb-fa) >= 0
        if (fa >= 0.0 && fb >= 0.0) return true;
        if (fa < 0.0 && fb < 0.0) return false;
        const double t = fa / (fa - fb);
        if (fa < 0.0) t0 = std::max(t0, t);
        else t1 = std::min(t1, t);
        return true;
    };
    if (!clip_plane(a.clip[3] - eps, b.clip[3] - eps)) return false;
    if (clip_depth) {
        const double near_a =
            a.clip[2] + (negative_one_to_one ? a.clip[3] : 0.0);
        const double near_b =
            b.clip[2] + (negative_one_to_one ? b.clip[3] : 0.0);
        if (!clip_plane(near_a, near_b)) return false;
        if (!clip_plane(a.clip[3] - a.clip[2], b.clip[3] - b.clip[2]))
            return false;
    }
    if (!(t0 < t1)) return false;
    out[0] = t0 > 0.0 ? lerp_clip_vertex(a, b, t0) : a;
    out[1] = t1 < 1.0 ? lerp_clip_vertex(a, b, t1) : b;
    return true;
}

// Clip a convex polygon against one linear clip-space plane (value >= 0
// kept), interpolating positions, varyings and user distances.
template <typename PlaneValue>
void clip_polygon_plane(const std::vector<ClipVertex>& in,
                        PlaneValue plane_value,
                        std::vector<ClipVertex>* out) {
    out->clear();
    if (in.empty()) return;
    const size_t n = in.size();
    for (size_t i = 0; i < n; ++i) {
        const ClipVertex& a = in[i];
        const ClipVertex& b = in[(i + 1) % n];
        const double da = plane_value(a);
        const double db = plane_value(b);
        const bool a_in = da >= 0.0;
        const bool b_in = db >= 0.0;
        if (a_in) out->push_back(a);
        if (a_in != b_in) {
            const double t = (0.0 - da) / (db - da);
            out->push_back(lerp_clip_vertex(a, b, t));
        }
    }
}

// Clip a convex polygon against one user ClipDistance plane (distance >= 0
// kept).  New vertices interpolate all clip-space attributes and every user
// clip distance so subsequent planes see the clipped geometry.
void clip_user_polygon(const std::vector<ClipVertex>& in, uint32_t plane,
                       std::vector<ClipVertex>* out) {
    out->clear();
    if (in.empty()) return;
    const size_t n = in.size();
    for (size_t i = 0; i < n; ++i) {
        const ClipVertex& a = in[i];
        const ClipVertex& b = in[(i + 1) % n];
        const bool a_in = a.clip_distance[plane] >= 0.0;
        const bool b_in = b.clip_distance[plane] >= 0.0;
        if (a_in) out->push_back(a);
        if (a_in != b_in) {
            const double t = (0.0 - a.clip_distance[plane]) /
                             (b.clip_distance[plane] -
                              a.clip_distance[plane]);
            out->push_back(lerp_clip_vertex(a, b, t));
        }
    }
}

// Clip a single line segment against one user ClipDistance plane.  Returns
// false when the whole segment is outside.
bool clip_user_line(const ClipVertex& a, const ClipVertex& b, uint32_t plane,
                    ClipVertex out[2]) {
    const bool a_in = a.clip_distance[plane] >= 0.0;
    const bool b_in = b.clip_distance[plane] >= 0.0;
    if (!a_in && !b_in) return false;
    if (a_in && b_in) {
        out[0] = a;
        out[1] = b;
        return true;
    }
    const double t = (0.0 - a.clip_distance[plane]) /
                     (b.clip_distance[plane] - a.clip_distance[plane]);
    const ClipVertex isect = lerp_clip_vertex(a, b, t);
    if (a_in) {
        out[0] = a;
        out[1] = isect;
    } else {
        out[0] = isect;
        out[1] = b;
    }
    return true;
}

}  // namespace

// IEEE-754 binary16 <-> binary32/binary64 helpers.  These mirror the AISA
// half-conversion semantics used by the reference emulator and the RTL stub:
// round-to-nearest-even, subnormals preserved, overflow to infinity, NaN
// quieted.  They are used by the host rasterizer for 16-bit varyings and by
// the ICD's RTL fragment-record packing glue.
float f16_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) |
                   (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant ? 0x00400000u : 0u) |
               (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

double f16_bits_to_double(uint16_t h) {
    return static_cast<double>(f16_bits_to_float(h));
}

uint16_t f16_from_double(double value) {
    const bool neg = std::signbit(value);
    const uint16_t sign = neg ? 0x8000u : 0u;
    const double a = std::fabs(value);
    if (std::isnan(a)) return static_cast<uint16_t>(sign | 0x7E00u);
    if (std::isinf(a) || a >= 65520.0)
        return static_cast<uint16_t>(sign | 0x7C00u);
    if (a == 0.0) return sign;
    if (a < 6.103515625e-05) {  // < 2^-14: binary16 subnormal
        const double scaled = a * 16777216.0;  // 2^24
        double fl = std::floor(scaled);
        double frac = scaled - fl;
        uint32_t m = static_cast<uint32_t>(fl);
        if (frac > 0.5 || (frac == 0.5 && (m & 1u))) ++m;
        if (m == 0) return sign;
        if (m >= 1024u) return static_cast<uint16_t>(sign | 0x0400u);
        return static_cast<uint16_t>(sign | m);
    }
    int e = 0;
    const double f = std::frexp(a, &e);  // a = f * 2^e, f in [0.5, 1)
    int he = e + 14;                     // biased half exponent
    if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const double frac = std::ldexp(f, 11) - 1024.0;  // [0, 1024)
    double fl = std::floor(frac);
    double rem = frac - fl;
    uint32_t m = static_cast<uint32_t>(fl);
    if (rem > 0.5 || (rem == 0.5 && (m & 1u))) {
        ++m;
        if (m == 1024u) {
            m = 0;
            ++he;
            if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(he) << 10) |
                                 static_cast<uint16_t>(m));
}

const float kRasterSamplePositions4[4][2] = {
    {kSamplePositions4[0][0], kSamplePositions4[0][1]},
    {kSamplePositions4[1][0], kSamplePositions4[1][1]},
    {kSamplePositions4[2][0], kSamplePositions4[2][1]},
    {kSamplePositions4[3][0], kSamplePositions4[3][1]},
};

const float kRasterSamplePositions8[8][2] = {
    {kSamplePositions8[0][0], kSamplePositions8[0][1]},
    {kSamplePositions8[1][0], kSamplePositions8[1][1]},
    {kSamplePositions8[2][0], kSamplePositions8[2][1]},
    {kSamplePositions8[3][0], kSamplePositions8[3][1]},
    {kSamplePositions8[4][0], kSamplePositions8[4][1]},
    {kSamplePositions8[5][0], kSamplePositions8[5][1]},
    {kSamplePositions8[6][0], kSamplePositions8[6][1]},
    {kSamplePositions8[7][0], kSamplePositions8[7][1]},
};

bool rasterize_triangle_list(const std::vector<RasterVertex>& vertices,
                             uint32_t vertex_count,
                             const std::vector<uint32_t>& varying_offsets,
                             const RasterConfig& config,
                             uint32_t fragment_stride,
                             std::vector<uint8_t>* fragments,
                             std::vector<RasterSampleInfo>* sample_info,
                             RasterStats* stats, std::string* error) {
    if (!fragments || !error) return false;
    error->clear();
    RasterStats local;
    if (config.target_width == 0 || config.target_height == 0 ||
        config.target_width > 4096 || config.target_height > 4096) {
        *error = "rasterizer target must be 1..4096 pixels";
        return false;
    }
    if (!config.viewports.empty()) {
        if (config.viewports.size() != config.scissors.size() ||
            config.viewports.size() > 16) {
            *error = "rasterizer viewport/scissor slot arrays must match and "
                     "contain 1..16 entries";
            return false;
        }
        for (const RasterViewport& v : config.viewports) {
            if (!(v.width > 0.0f) || !std::isfinite(v.width) ||
                !std::isfinite(v.height)) {
                *error = "rasterizer viewport width must be positive and "
                         "height finite";
                return false;
            }
        }
    } else {
        if (!(config.viewport.width > 0.0f) ||
            !std::isfinite(config.viewport.width) ||
            !std::isfinite(config.viewport.height)) {
            *error = "rasterizer viewport width must be positive and height "
                     "finite";
            return false;
        }
        // A zero-height viewport has no rasterization area (core 1.1 /
        // maintenance1); negative height is a legal y-flip.
        if (config.viewport.height == 0.0f ||
            config.scissor_width == 0 || config.scissor_height == 0) {
            return true;  // empty viewport/scissor: nothing to draw
        }
    }
    if (config.samples != 1 && config.samples != 4 && config.samples != 8) {
        *error = "rasterizer supports sample counts 1, 4 and 8 only (got " +
                 std::to_string(config.samples) + ")";
        return false;
    }
    if (config.prim_kind > 2) {
        *error = "rasterizer primitive kind must be 0, 1 or 2";
        return false;
    }
    if (config.polygon_mode > 2) {
        *error = "rasterizer polygon mode must be 0 (fill), 1 (line) or 2 "
                 "(point)";
        return false;
    }
    const bool non_solid = config.prim_kind != 0 ||
                           (config.prim_kind == 0 &&
                            config.polygon_mode != 0);
    if (config.prim_kind != 0) {
        if (config.samples != 1) {
            *error = "point/line rasterization supports 1x only (got " +
                     std::to_string(config.samples) + "x)";
            return false;
        }
        if (config.cull_front || config.cull_back) {
            *error = "front/back culling does not apply to points or lines";
            return false;
        }
    }
    if (config.prim_kind == 0 && config.polygon_mode != 0) {
        if (config.samples != 1) {
            *error = "non-fill polygon rasterization supports 1x only (got " +
                     std::to_string(config.samples) + "x)";
            return false;
        }
    }
    if (non_solid && !config.varying_deriv_offsets.empty()) {
        for (uint32_t off : config.varying_deriv_offsets) {
            if (off != 0) {
                *error = "dFdx/dFdy/fwidth is not supported for points, "
                         "lines or non-fill polygon modes";
                return false;
            }
        }
    }
    const bool point_mode = config.prim_kind == 1 ||
                            (config.prim_kind == 0 &&
                             config.polygon_mode == 2);
    if (point_mode &&
        (!(config.point_size >= 1.0f) || !(config.point_size <= 64.0f) ||
         !std::isfinite(config.point_size))) {
        *error = "PointSize must be in 1.0..64.0";
        return false;
    }
    if (config.prim_kind == 2 ||
        (config.prim_kind == 0 && config.polygon_mode == 1)) {
        if (!std::isfinite(config.line_width) || config.line_width < 1.0f ||
            config.line_width > 8.0f) {
            *error = "LineWidth must be in 1.0..8.0";
            return false;
        }
        const long long lw_fixed = std::llround(
            static_cast<double>(config.line_width) * 65536.0);
        if (lw_fixed < 65536 || lw_fixed > (8ll << 16) ||
            (lw_fixed & 0xFFF) != 0) {
            *error = "LineWidth must be 1.0..8.0 in 1/16-pixel steps";
            return false;
        }
    }
    if (fragment_stride < 32 || (fragment_stride % 16) != 0) {
        *error = "fragment record stride must be a multiple of 16 (>= 32)";
        return false;
    }
    for (uint32_t off : varying_offsets) {
        if (off < 32 || (off % 16) != 0 ||
            off + 16u > fragment_stride) {
            *error = "varying offset " + std::to_string(off) +
                     " is outside the fragment record";
            return false;
        }
    }
    const uint32_t varying_count = static_cast<uint32_t>(varying_offsets.size());
    if (!config.varying_mode.empty() &&
        config.varying_mode.size() != varying_offsets.size()) {
        *error = "varying interpolation modes must match the varying count";
        return false;
    }
    auto varying_mode = [&](uint32_t v) -> uint8_t {
        return config.varying_mode.empty() ? 0 : config.varying_mode[v];
    };
    if (!config.varying_format.empty() &&
        config.varying_format.size() != varying_offsets.size()) {
        *error = "varying formats must match the varying count";
        return false;
    }
    auto varying_format = [&](uint32_t v) -> uint8_t {
        const uint8_t fmt = config.varying_format.empty()
                                ? 0
                                : config.varying_format[v];
        return fmt;
    };
    for (uint32_t v = 0; v < varying_count; ++v) {
        const uint8_t fmt = varying_format(v);
        if (fmt > 3) {
            *error = "varying format " + std::to_string(fmt) +
                     " is not supported (0..3 only)";
            return false;
        }
        if ((fmt == 2 || fmt == 3) && varying_mode(v) != 1) {
            *error = "16-bit integer fragment inputs must use flat "
                     "interpolation";
            return false;
        }
        if (fmt != 0 && !config.varying_deriv_offsets.empty() &&
            config.varying_deriv_offsets[v] != 0) {
            *error = "derivatives of 16-bit varyings are not supported";
            return false;
        }
    }
    if (!config.varying_deriv_offsets.empty() &&
        config.varying_deriv_offsets.size() != varying_offsets.size()) {
        *error = "varying derivative offsets must match the varying count";
        return false;
    }
    for (uint32_t off : config.varying_deriv_offsets) {
        if (off != 0 && (off < 32 || (off % 16) != 0 ||
                         off + 32u > fragment_stride)) {
            *error = "varying derivative offset " + std::to_string(off) +
                     " is outside the fragment record";
            return false;
        }
    }
    if (config.sample_shading &&
        (config.samples != 4 && config.samples != 8)) {
        *error = "per-sample shading requires 4x or 8x MSAA (got " +
                 std::to_string(config.samples) + "x)";
        return false;
    }
    // Fractional sample shading: 0 means all samples; otherwise 1..samples.
    // Selection is the lowest N covered sample ids per pixel.
    const uint32_t nsamples = config.samples;
    if (!config.sample_shading && config.shaded_samples != 0) {
        *error = "a shaded sample count requires sample_shading";
        return false;
    }
    if (config.sample_shading && config.shaded_samples > nsamples) {
        *error = "shaded sample count " +
                 std::to_string(config.shaded_samples) +
                 " exceeds the sample count";
        return false;
    }
    const uint32_t shaded_req =
        config.shaded_samples == 0 ? nsamples : config.shaded_samples;
    if (config.sample_shading && shaded_req == 0) {
        *error = "shaded sample count must be at least 1";
        return false;
    }
    if (!config.varying_centroid.empty() &&
        config.varying_centroid.size() != varying_offsets.size()) {
        *error = "varying centroid flags must match the varying count";
        return false;
    }
    auto varying_centroid = [&](uint32_t v) -> bool {
        return !config.varying_centroid.empty() &&
               config.varying_centroid[v] != 0;
    };
    if (config.sample_builtins_offset != 0 &&
        (config.sample_builtins_offset < 32 ||
         (config.sample_builtins_offset % 4) != 0 ||
         config.sample_builtins_offset + 16u > fragment_stride)) {
        *error = "sample builtins offset " +
                 std::to_string(config.sample_builtins_offset) +
                 " is outside the fragment record";
        return false;
    }
    if (config.primitive_id_offset != 0) {
        if (config.primitive_id_offset < 32 ||
            (config.primitive_id_offset % 4) != 0 ||
            config.primitive_id_offset + 16u > fragment_stride) {
            *error = "primitive id offset " +
                     std::to_string(config.primitive_id_offset) +
                     " is outside the fragment record";
            return false;
        }
        if (config.primitives_per_instance == 0) {
            *error = "primitive id staging requires primitives_per_instance > 0";
            return false;
        }
    }
    if (config.point_coord_offset != 0) {
        if (config.point_coord_offset < 32 ||
            (config.point_coord_offset % 4) != 0 ||
            config.point_coord_offset + 16u > fragment_stride) {
            *error = "point coordinate offset " +
                     std::to_string(config.point_coord_offset) +
                     " is outside the fragment record";
            return false;
        }
    }
    if (vertex_count > vertices.size()) {
        *error = "vertex_count exceeds the supplied vertex array";
        return false;
    }
    if (!config.provoking_slot.empty()) {
        if (config.provoking_slot.size() != vertex_count / 3) {
            *error = "provoking slot array must match the primitive count";
            return false;
        }
        for (uint8_t slot : config.provoking_slot) {
            if (slot > 2) {
                *error = "provoking slot must be 0, 1 or 2";
                return false;
            }
        }
    }
    if (config.clip_distance_count > 8 ||
        config.cull_distance_count > 8 ||
        config.clip_distance_count + config.cull_distance_count > 8) {
        *error = "clip/cull distance planes are limited to 8 each and 8 "
                 "combined";
        return false;
    }
    if (config.layer_count > 256u) {
        *error = "layer_count must be 0 (disabled) or 1..256";
        return false;
    }
    const double eps = static_cast<double>(config.w_epsilon);
    if (eps <= 0.0) {
        *error = "near-plane epsilon must be positive";
        return false;
    }
    // VK_EXT_discard_rectangles runs before the scissor test and clears the
    // coverage of every sample of a pixel outside (inclusive) or inside
    // (exclusive) any active rectangle.  Integer VkRect2D bounds mean every
    // sample position in a pixel is on the same side of every rectangle, so
    // the per-pixel test is exactly equivalent to the per-sample coverage
    // rule and also feeds centroid/sample-shading selection naturally.
    auto discard_pixel = [&](int64_t px, int64_t py) -> bool {
        if (!config.discard_rectangles_enabled ||
            config.discard_rectangles.empty())
            return false;
        return raster_discard_rectangles_remove_pixel(
            px, py, config.discard_rectangle_exclusive,
            config.discard_rectangles);
    };
    auto write_primitive_id = [&](uint8_t* rec, uint32_t prim) {
        if (config.primitive_id_offset == 0) return;
        // Vulkan BuiltIn PrimitiveId is zero-based per instance: the input
        // primitive counter resets for every instance drawn and primitive
        // restart does not reset it. `prim` is the flat triangle index across
        // all instances in the supplied vertex stream.
        const uint32_t id = prim % config.primitives_per_instance;
        std::memcpy(rec + config.primitive_id_offset, &id, 4);
    };
    auto write_point_coord = [&](uint8_t* rec, int64_t px, int64_t py,
                                 double pcx, double pcy, double psize) {
        if (config.point_coord_offset == 0) return;
        float u = 0.0f, v = 0.0f;
        if (psize > 0.0) {
            u = static_cast<float>(
                (static_cast<double>(px) + 0.5 - (pcx - psize * 0.5)) / psize);
            v = static_cast<float>(
                (static_cast<double>(py) + 0.5 - (pcy - psize * 0.5)) / psize);
            if (u < 0.0f) u = 0.0f;
            if (u > 1.0f) u = 1.0f;
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
        }
        std::memcpy(rec + config.point_coord_offset, &u, 4);
        std::memcpy(rec + config.point_coord_offset + 4, &v, 4);
    };
    // Pack one varying component into the fragment record according to its
    // declared format.  16-bit components are packed little-endian at the
    // start of the existing 16-byte per-location slot; the rest of the slot
    // remains zero from record initialisation.
    auto store_varying = [&](uint8_t* rec, uint32_t v, uint32_t c,
                             double value) {
        const uint8_t fmt = varying_format(v);
        if (fmt == 0) {
            const float f = static_cast<float>(value);
            std::memcpy(rec + varying_offsets[v] + 4u * c, &f, 4);
        } else if (fmt == 1) {
            // Non-flat binary16 varyings use the same signed Q8.24
            // interpolation result domain as the RTL fixed-function
            // rasterizer before the final RNE pack to binary16 (flat
            // forwarding keeps the exact source half bit pattern).
            double vq = value;
            if (varying_mode(v) != 1) {
                if (std::isnan(vq)) {
                    vq = std::signbit(vq)
                             ? -2147483647.0 / 16777216.0
                             : 2147483647.0 / 16777216.0;
                } else {
                    double q = std::trunc(vq * 16777216.0);
                    if (q > 2147483647.0) q = 2147483647.0;
                    if (q < -2147483648.0) q = -2147483648.0;
                    vq = q / 16777216.0;
                }
            }
            const uint16_t h = f16_from_double(vq);
            std::memcpy(rec + varying_offsets[v] + 2u * c, &h, 2);
        } else if (fmt == 2) {
            long long iv = std::llround(value);
            if (iv < -32768) iv = -32768;
            if (iv > 32767) iv = 32767;
            const int16_t s = static_cast<int16_t>(iv);
            std::memcpy(rec + varying_offsets[v] + 2u * c, &s, 2);
        } else {
            long long iv = std::llround(value);
            if (iv < 0) iv = 0;
            if (iv > 65535) iv = 65535;
            const uint16_t u = static_cast<uint16_t>(iv);
            std::memcpy(rec + varying_offsets[v] + 2u * c, &u, 2);
        }
    };

    const int64_t fbw = static_cast<int64_t>(config.target_width);
    const int64_t fbh = static_cast<int64_t>(config.target_height);
    if (config.viewports.empty()) {
        const int64_t sx0 = static_cast<int64_t>(config.scissor_x);
        const int64_t sy0 = static_cast<int64_t>(config.scissor_y);
        const int64_t sx1 = sx0 + static_cast<int64_t>(config.scissor_width);
        const int64_t sy1 = sy0 + static_cast<int64_t>(config.scissor_height);
        const int64_t clip_x0 = std::max<int64_t>(0, sx0);
        const int64_t clip_y0 = std::max<int64_t>(0, sy0);
        const int64_t clip_x1 = std::min<int64_t>(fbw, sx1);
        const int64_t clip_y1 = std::min<int64_t>(fbh, sy1);
        if (clip_x1 <= clip_x0 || clip_y1 <= clip_y0) return true;
    }

    const uint32_t triangles = vertex_count / 3;
    for (uint32_t t = 0; t < triangles; ++t) {
        local.triangles++;
        RasterViewport vp = config.viewport;
        int64_t sx0 = static_cast<int64_t>(config.scissor_x);
        int64_t sy0 = static_cast<int64_t>(config.scissor_y);
        int64_t sx1 = sx0 + static_cast<int64_t>(config.scissor_width);
        int64_t sy1 = sy0 + static_cast<int64_t>(config.scissor_height);
        if (!config.viewports.empty()) {
            uint32_t prov = 0;
            if (config.prim_kind == 0)
                prov = config.provoking_last ? 2u : 0u;
            else if (config.prim_kind == 2)
                prov = config.provoking_last ? 1u : 0u;
            const int32_t idx =
                vertices[t * 3 + prov].viewport_index;
            if (idx < 0 ||
                static_cast<uint32_t>(idx) >= config.viewports.size()) {
                // Vulkan leaves primitives whose ViewportIndex is outside
                // [0, viewportCount) undefined; discard them deterministically.
                local.culled++;
                continue;
            }
            vp = config.viewports[static_cast<uint32_t>(idx)];
            const RasterScissor& ts =
                config.scissors[static_cast<uint32_t>(idx)];
            sx0 = static_cast<int64_t>(ts.x);
            sy0 = static_cast<int64_t>(ts.y);
            sx1 = sx0 + static_cast<int64_t>(ts.width);
            sy1 = sy0 + static_cast<int64_t>(ts.height);
        }
        int32_t prim_layer = 0;
        if (config.layer_count != 0) {
            uint32_t prov = 0;
            if (config.prim_kind == 0)
                prov = config.provoking_last ? 2u : 0u;
            else if (config.prim_kind == 2)
                prov = config.provoking_last ? 1u : 0u;
            if (!config.provoking_slot.empty())
                prov = config.provoking_slot[t];
            const int32_t raw_layer = vertices[t * 3 + prov].layer;
            if (raw_layer < 0 ||
                static_cast<uint32_t>(raw_layer) >= config.layer_count) {
                // Out-of-range BuiltIn Layer values leave the framebuffer
                // undefined in Vulkan; discard the primitive deterministically.
                local.culled++;
                continue;
            }
            prim_layer = raw_layer;
        }
        if (vp.height == 0.0) continue;
        const int64_t clip_x0 = std::max<int64_t>(0, sx0);
        const int64_t clip_y0 = std::max<int64_t>(0, sy0);
        const int64_t clip_x1 = std::min<int64_t>(fbw, sx1);
        const int64_t clip_y1 = std::min<int64_t>(fbh, sy1);
        if (clip_x1 <= clip_x0 || clip_y1 <= clip_y0) continue;
        ClipVertex poly_in[3];
        bool valid = true;
        for (int k = 0; k < 3; ++k) {
            const RasterVertex& src = vertices[t * 3 + static_cast<uint32_t>(k)];
            if (src.vary.size() < 4u * varying_count) {
                *error = "vertex varying array is too small";
                return false;
            }
            for (int c = 0; c < 4; ++c)
                poly_in[k].clip[c] = static_cast<double>(src.clip[c]);
            poly_in[k].point_size = static_cast<double>(src.point_size);
            poly_in[k].vary.resize(4u * varying_count);
            for (uint32_t c = 0; c < 4u * varying_count; ++c)
                poly_in[k].vary[c] = static_cast<double>(src.vary[c]);
            for (uint32_t p = 0; p < config.clip_distance_count; ++p)
                poly_in[k].clip_distance[p] =
                    static_cast<double>(src.clip_distance[p]);
            for (uint32_t p = 0; p < config.cull_distance_count; ++p)
                poly_in[k].cull_distance[p] =
                    static_cast<double>(src.cull_distance[p]);
            if (!std::isfinite(src.clip[0]) || !std::isfinite(src.clip[1]) ||
                !std::isfinite(src.clip[2]) || !std::isfinite(src.clip[3]))
                valid = false;
        }
        if (!valid) {
            local.degenerate++;
            continue;
        }
        // A cull half-space discards the primitive only when its distance is
        // negative for every vertex of the primitive.
        {
            const uint32_t nverts = config.prim_kind == 1 ? 1u
                                    : config.prim_kind == 2 ? 2u : 3u;
            bool culled = false;
            for (uint32_t p = 0; p < config.cull_distance_count && !culled;
                 ++p) {
                bool all_negative = true;
                for (uint32_t k = 0; k < nverts; ++k)
                    if (poly_in[k].cull_distance[p] >= 0.0) {
                        all_negative = false;
                        break;
                    }
                if (all_negative) culled = true;
            }
            if (culled) {
                local.culled++;
                continue;
            }
        }
        const uint8_t prov_slot =
            config.provoking_slot.empty()
                ? ((config.prim_kind == 2 && config.provoking_last) ? 1u
                                                                    : 0u)
                : config.provoking_slot[t];
        if (config.prim_kind != 0) {
            auto viewport_depth = [&vp, &config](double ndc_z) {
                if (config.negative_one_to_one)
                    ndc_z = ndc_z * 0.5 + 0.5;
                double d = static_cast<double>(vp.min_depth) +
                           (static_cast<double>(vp.max_depth) -
                            static_cast<double>(vp.min_depth)) *
                               ndc_z;
                if (config.depth_clamp || config.depth_clamp_user_range) {
                    // Vulkan depthClamp clamps to [min(minDepth,maxDepth),
                    // max(minDepth,maxDepth)] of the active viewport; this
                    // can lie outside [0,1] with
                    // VK_EXT_depth_range_unrestricted.  The depth-clamp-
                    // control extension overrides that range with the single
                    // user-defined clamp range.
                    double lo, hi;
                    if (config.depth_clamp_user_range) {
                        lo = std::min<double>(config.depth_clamp_min,
                                              config.depth_clamp_max);
                        hi = std::max<double>(config.depth_clamp_min,
                                              config.depth_clamp_max);
                    } else {
                        lo = std::min<double>(vp.min_depth, vp.max_depth);
                        hi = std::max<double>(vp.min_depth, vp.max_depth);
                    }
                    if (d < lo) d = lo;
                    if (d > hi) d = hi;
                }
                return d;
            };
            auto emit = [&](int64_t px, int64_t py, double depth,
                            double frag_w, const std::vector<double>& vary,
                            uint32_t varying_count, double pcx = 0.0,
                            double pcy = 0.0, double psize = 0.0) {
                if (discard_pixel(px, py)) return true;
                if (local.fragments >= config.max_fragments) {
                    *error = "fragment budget " +
                             std::to_string(config.max_fragments) +
                             " exceeded; reduce the draw size";
                    return false;
                }
                const size_t base = fragments->size();
                fragments->resize(base + fragment_stride, 0);
                uint8_t* rec = fragments->data() + base;
                const uint32_t ux = static_cast<uint32_t>(px);
                const uint32_t uy = static_cast<uint32_t>(py);
                const float fdepth = static_cast<float>(depth);
                const float fw = static_cast<float>(frag_w);
                const uint32_t facing = 1u;
                std::memcpy(rec + 0, &ux, 4);
                std::memcpy(rec + 4, &uy, 4);
                std::memcpy(rec + 8, &fdepth, 4);
                std::memcpy(rec + 12, &fw, 4);
                std::memcpy(rec + 16, &facing, 4);
                for (uint32_t v = 0; v < varying_count; ++v) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        store_varying(rec, v, c, vary[4 * v + c]);
                    }
                }
                write_primitive_id(rec, t);
                write_point_coord(rec, px, py, pcx, pcy, psize);
                if (sample_info) {
                    RasterSampleInfo info;
                    info.coverage_mask = 1;
                    info.depth[0] = fdepth;
                    info.layer = prim_layer;
                    sample_info->push_back(info);
                }
                local.fragments++;
                return true;
            };

            if (config.prim_kind == 1) {
                const ClipVertex& p = poly_in[0];
                // VK_KHR_maintenance2 / core 1.1 pointClippingBehavior =
                // ALL_CLIP_PLANES: a point must lie inside the clip volume
                // (x/y within +-w and z in [0,w] unless depthClamp clamps z).
                bool point_clip_distance_ok = true;
                for (uint32_t pl = 0; pl < config.clip_distance_count; ++pl)
                    if (p.clip_distance[pl] < 0.0) point_clip_distance_ok = false;
                if (!point_clip_distance_ok ||
                    !(p.clip[3] > eps) ||
                    p.clip[0] < -p.clip[3] || p.clip[0] > p.clip[3] ||
                    p.clip[1] < -p.clip[3] || p.clip[1] > p.clip[3] ||
                    (!config.depth_clamp &&
                     ((p.clip[2] +
                           (config.negative_one_to_one ? p.clip[3] : 0.0) <
                       0.0) ||
                      p.clip[2] > p.clip[3]))) {
                    local.clipped++;
                    continue;
                }
                const double invw = 1.0 / p.clip[3];
                ScreenVertex sv;
                sv.x = static_cast<double>(vp.x) +
                       ((p.clip[0] * invw) * 0.5 + 0.5) *
                           static_cast<double>(vp.width);
                sv.y = static_cast<double>(vp.y) +
                       ((p.clip[1] * invw) * 0.5 + 0.5) *
                           static_cast<double>(vp.height);
                sv.z = p.clip[2] * invw;
                sv.w = p.clip[3];
                const double ps = p.point_size > 0.0 ? p.point_size
                                                    : config.point_size;
                const double half = ps * 0.5;
                int64_t bx0 = static_cast<int64_t>(
                    std::floor(sv.x - half));
                int64_t bx1 = static_cast<int64_t>(
                    std::floor(sv.x + half));
                int64_t by0 = static_cast<int64_t>(
                    std::floor(sv.y - half));
                int64_t by1 = static_cast<int64_t>(
                    std::floor(sv.y + half));
                bx0 = std::max(bx0, clip_x0);
                bx1 = std::min(bx1, clip_x1 - 1);
                by0 = std::max(by0, clip_y0);
                by1 = std::min(by1, clip_y1 - 1);
                const double depth = viewport_depth(sv.z);
                for (int64_t py = by0; py <= by1; ++py) {
                    for (int64_t px = bx0; px <= bx1; ++px) {
                        const double dx = static_cast<double>(px) + 0.5;
                        const double dy = static_cast<double>(py) + 0.5;
                        // Half-open square [-half, +half): a size-1 point
                        // centred exactly on an integer pixel corner selects
                        // exactly one pixel (the lower-left sample), matching
                        // the Vulkan CTS point-occlusion count expectation and
                        // the RTL pointCoveredAt contract.
                        if (dx < sv.x - half || dx >= sv.x + half ||
                            dy < sv.y - half || dy >= sv.y + half)
                            continue;
                        if (!emit(px, py, depth, invw, p.vary,
                                  varying_count, sv.x, sv.y, ps))
                            return false;
                    }
                }
                continue;
            }

            // Line: clip the segment against near/far and rasterize with the
            // half-open diamond-exit rule at width 1.
            ClipVertex seg[2];
            if (!clip_line_depth(poly_in[0], poly_in[1], eps,
                                 !config.depth_clamp,
                                 config.negative_one_to_one, seg)) {
                local.clipped++;
                continue;
            }
            bool line_clipped = false;
            for (uint32_t pl = 0; pl < config.clip_distance_count; ++pl) {
                ClipVertex next[2];
                if (!clip_user_line(seg[0], seg[1], pl, next)) {
                    line_clipped = true;
                    break;
                }
                seg[0] = next[0];
                seg[1] = next[1];
            }
            if (line_clipped) {
                local.clipped++;
                continue;
            }
            ScreenVertex sv[2];
            for (int i = 0; i < 2; ++i) {
                const double invw = 1.0 / seg[i].clip[3];
                sv[i].x = static_cast<double>(vp.x) +
                          ((seg[i].clip[0] * invw) * 0.5 + 0.5) *
                              static_cast<double>(vp.width);
                sv[i].y = static_cast<double>(vp.y) +
                          ((seg[i].clip[1] * invw) * 0.5 + 0.5) *
                              static_cast<double>(vp.height);
                sv[i].z = seg[i].clip[2] * invw;
                sv[i].w = seg[i].clip[3];
                sv[i].vary = seg[i].vary;
            }
            const double dx = sv[1].x - sv[0].x;
            const double dy = sv[1].y - sv[0].y;
            const double len2 = dx * dx + dy * dy;
            const double invw0 = 1.0 / sv[0].w;
            const double invw1 = 1.0 / sv[1].w;
            const bool wide = config.line_width > 1.0f;
            int64_t bx0, bx1, by0, by1;
            if (wide) {
                const double half = static_cast<double>(config.line_width) *
                                    0.5;
                bx0 = static_cast<int64_t>(std::floor(std::min(
                          sv[0].x, sv[1].x) - half)) - 1;
                bx1 = static_cast<int64_t>(std::floor(std::max(
                          sv[0].x, sv[1].x) + half)) + 1;
                by0 = static_cast<int64_t>(std::floor(std::min(
                          sv[0].y, sv[1].y) - half)) - 1;
                by1 = static_cast<int64_t>(std::floor(std::max(
                          sv[0].y, sv[1].y) + half)) + 1;
            } else {
                bx0 = std::min(static_cast<int64_t>(
                                   std::floor(sv[0].x)),
                               static_cast<int64_t>(
                                   std::floor(sv[1].x))) - 1;
                bx1 = std::max(static_cast<int64_t>(
                                   std::floor(sv[0].x)),
                               static_cast<int64_t>(
                                   std::floor(sv[1].x))) + 1;
                by0 = std::min(static_cast<int64_t>(
                                   std::floor(sv[0].y)),
                               static_cast<int64_t>(
                                   std::floor(sv[1].y))) - 1;
                by1 = std::max(static_cast<int64_t>(
                                   std::floor(sv[0].y)),
                               static_cast<int64_t>(
                                   std::floor(sv[1].y))) + 1;
            }
            bx0 = std::max(bx0, clip_x0);
            bx1 = std::min(bx1, clip_x1 - 1);
            by0 = std::max(by0, clip_y0);
            by1 = std::min(by1, clip_y1 - 1);
            if (len2 <= 0.0) continue;
            for (int64_t py = by0; py <= by1; ++py) {
                for (int64_t px = bx0; px <= bx1; ++px) {
                    const double qx = static_cast<double>(px) + 0.5;
                    const double qy = static_cast<double>(py) + 0.5;
                    if (wide) {
                        const int64_t pxf = (px << 16) + 0x8000;
                        const int64_t pyf = (py << 16) + 0x8000;
                        if (!wide_line_covers(sv[0].x, sv[0].y, sv[1].x,
                                              sv[1].y, config.line_width,
                                              pxf, pyf))
                            continue;
                    } else {
                        const double rx = sv[0].x - qx;
                        const double ry = sv[0].y - qy;
                        const double A[4] = {dx + dy, dx - dy,
                                             -dx + dy, -dx - dy};
                        const double B[4] = {0.5 - rx - ry, 0.5 - rx + ry,
                                             0.5 + rx - ry, 0.5 + rx + ry};
                        double t0 = 0.0, t1 = 1.0;
                        bool bad = false;
                        for (int k = 0; k < 4; ++k) {
                            if (A[k] == 0.0) {
                                if (B[k] < 0.0) bad = true;
                            } else {
                                const double q = B[k] / A[k];
                                if (A[k] < 0.0) t0 = std::max(t0, q);
                                else t1 = std::min(t1, q);
                            }
                        }
                        if (bad || !(t0 < t1) || !(t0 < 1.0) ||
                            !(t1 >= 0.0) || !(t1 < 1.0))
                            continue;
                    }
                    const double t = ((qx - sv[0].x) * dx +
                                      (qy - sv[0].y) * dy) / len2;
                    const double denom = (1.0 - t) * invw0 + t * invw1;
                    if (std::fabs(denom) < 1e-12) continue;
                    const double depth = viewport_depth(
                        (1.0 - t) * sv[0].z + t * sv[1].z);
                    std::vector<double> vary(4u * varying_count);
                    for (uint32_t v = 0; v < varying_count; ++v) {
                        const uint8_t mode = varying_mode(v);
                        for (uint32_t c = 0; c < 4; ++c) {
                            const double a0 = sv[0].vary[4 * v + c];
                            const double a1 = sv[1].vary[4 * v + c];
                            if (mode == 1) {
                                vary[4 * v + c] =
                                    poly_in[prov_slot].vary[4 * v + c];
                            } else if (mode == 2) {
                                vary[4 * v + c] =
                                    (1.0 - t) * a0 + t * a1;
                            } else {
                                vary[4 * v + c] =
                                    ((1.0 - t) * invw0 * a0 +
                                     t * invw1 * a1) / denom;
                            }
                        }
                    }
                    if (!emit(px, py, depth, denom, vary, varying_count))
                        return false;
                }
            }
            continue;
        }
        std::vector<ClipVertex> poly;
        if (!clip_near(poly_in, 3, eps, &poly)) {
            local.clipped++;
            continue;
        }
        if (!config.depth_clamp) {
            std::vector<ClipVertex> depth_clipped;
            const bool neg = config.negative_one_to_one;
            clip_polygon_plane(
                poly,
                [neg](const ClipVertex& v) {
                    return v.clip[2] + (neg ? v.clip[3] : 0.0);
                },
                &depth_clipped);
            poly.swap(depth_clipped);
            if (poly.size() >= 3) {
                clip_polygon_plane(
                    poly,
                    [](const ClipVertex& v) {
                        return v.clip[3] - v.clip[2];
                    },
                    &depth_clipped);
                poly.swap(depth_clipped);
            }
            if (poly.size() < 3) {
                local.clipped++;
                continue;
            }
        }
        for (uint32_t pl = 0; pl < config.clip_distance_count; ++pl) {
            std::vector<ClipVertex> next;
            clip_user_polygon(poly, pl, &next);
            poly.swap(next);
            if (poly.size() < 3) break;
        }
        if (poly.size() < 3) {
            local.clipped++;
            continue;
        }
        for (size_t k = 1; k + 1 < poly.size(); ++k) {
            const ClipVertex* tri[3] = {&poly[0], &poly[k], &poly[k + 1]};
            ScreenVertex sv[3];
            for (int i = 0; i < 3; ++i) {
                const double invw = 1.0 / tri[i]->clip[3];
                const double ndc_x = tri[i]->clip[0] * invw;
                const double ndc_y = tri[i]->clip[1] * invw;
                sv[i].x = static_cast<double>(vp.x) +
                          (ndc_x * 0.5 + 0.5) *
                              static_cast<double>(vp.width);
                sv[i].y = static_cast<double>(vp.y) +
                          (ndc_y * 0.5 + 0.5) *
                              static_cast<double>(vp.height);
                sv[i].z = tri[i]->clip[2] * invw;
                sv[i].w = tri[i]->clip[3];
                sv[i].vary = tri[i]->vary;
            }
            const double area2 =
                edge(sv[0].x, sv[0].y, sv[1].x, sv[1].y, sv[2].x, sv[2].y);
            const bool front = config.front_face_ccw ? (area2 < 0.0)
                                                     : (area2 > 0.0);
            if ((!front && config.cull_back) || (front && config.cull_front)) {
                local.culled++;
                continue;
            }
            if (std::fabs(area2) < 1e-12) {
                local.degenerate++;
                continue;
            }
            const double minx = std::min({sv[0].x, sv[1].x, sv[2].x});
            const double maxx = std::max({sv[0].x, sv[1].x, sv[2].x});
            const double miny = std::min({sv[0].y, sv[1].y, sv[2].y});
            const double maxy = std::max({sv[0].y, sv[1].y, sv[2].y});
            int64_t bx0 = static_cast<int64_t>(std::floor(minx));
            int64_t bx1 = static_cast<int64_t>(std::ceil(maxx));
            int64_t by0 = static_cast<int64_t>(std::floor(miny));
            int64_t by1 = static_cast<int64_t>(std::ceil(maxy));
            bx0 = std::max(bx0, clip_x0);
            bx1 = std::min(bx1, clip_x1 - 1);
            by0 = std::max(by0, clip_y0);
            by1 = std::min(by1, clip_y1 - 1);
            const double invw0 = 1.0 / sv[0].w;
            const double invw1 = 1.0 / sv[1].w;
            const double invw2 = 1.0 / sv[2].w;
            const bool positive = area2 > 0.0;
            // Vulkan top-left rule, evaluated in the canonical positive-area
            // direction so both windings agree and a shared edge is owned by
            // exactly one triangle.
            auto is_top_left = [](const ScreenVertex& a,
                                  const ScreenVertex& b) {
                const double dx = b.x - a.x;
                const double dy = b.y - a.y;
                return (dy == 0.0 && dx > 0.0) || dy < 0.0;
            };
            auto edge_inside = [&is_top_left](double e, const ScreenVertex& a,
                                             const ScreenVertex& b) {
                return e > 0.0 || (e == 0.0 && is_top_left(a, b));
            };
            auto inside_test = [&](double e0, double e1, double e2) {
                if (positive) {
                    return edge_inside(e0, sv[1], sv[2]) &&
                           edge_inside(e1, sv[2], sv[0]) &&
                           edge_inside(e2, sv[0], sv[1]);
                }
                return edge_inside(-e0, sv[2], sv[1]) &&
                       edge_inside(-e1, sv[0], sv[2]) &&
                       edge_inside(-e2, sv[1], sv[0]);
            };
            auto viewport_depth = [&vp, &config](double ndc_z) {
                // NDC z is affine in screen space for a perspective
                // projection, so it is interpolated with the same
                // screen-space barycentrics and then mapped through the
                // viewport depth range:
                //   z_f = minDepth + (maxDepth - minDepth) * z_ndc
                // This is the documented Vulkan [0, 1] depth convention.
                // With VK_EXT_depth_clip_control negativeOneToOne, NDC z
                // spans [-1,1] and maps to [0,1] first.
                if (config.negative_one_to_one)
                    ndc_z = ndc_z * 0.5 + 0.5;
                double d = static_cast<double>(vp.min_depth) +
                           (static_cast<double>(vp.max_depth) -
                            static_cast<double>(vp.min_depth)) *
                               ndc_z;
                // Vulkan depthClampEnable clamps the viewport depth instead
                // of clipping against the depth planes.
                if (config.depth_clamp || config.depth_clamp_user_range) {
                    // Vulkan depthClamp clamps to [min(minDepth,maxDepth),
                    // max(minDepth,maxDepth)] of the active viewport; this
                    // can lie outside [0,1] with
                    // VK_EXT_depth_range_unrestricted.  The depth-clamp-
                    // control extension overrides that range with the single
                    // user-defined clamp range.
                    double lo, hi;
                    if (config.depth_clamp_user_range) {
                        lo = std::min<double>(config.depth_clamp_min,
                                              config.depth_clamp_max);
                        hi = std::max<double>(config.depth_clamp_min,
                                              config.depth_clamp_max);
                    } else {
                        lo = std::min<double>(vp.min_depth, vp.max_depth);
                        hi = std::max<double>(vp.min_depth, vp.max_depth);
                    }
                    if (d < lo) d = lo;
                    if (d > hi) d = hi;
                }
                return d;
            };
            // Vulkan maximum depth slope m = max(|dz/dx|, |dz/dy|) in
            // framebuffer coordinates, using the viewport-transformed depth
            // plane of the triangle.  Point/line primitives have no polygon
            // slope (the ICD rejects non-zero slope bias for them).
            double tri_slope = 0.0;
            if (config.prim_kind == 0) {
                const double z0 = viewport_depth(sv[0].z);
                const double z1 = viewport_depth(sv[1].z);
                const double z2 = viewport_depth(sv[2].z);
                const double dzdx =
                    ((z1 - z0) * (sv[2].y - sv[0].y) -
                     (z2 - z0) * (sv[1].y - sv[0].y)) /
                    area2;
                const double dzdy =
                    ((sv[1].x - sv[0].x) * (z2 - z0) -
                     (sv[2].x - sv[0].x) * (z1 - z0)) /
                    area2;
                tri_slope = std::max(std::fabs(dzdx), std::fabs(dzdy));
            }
            // Interpolated varying value at an arbitrary pixel centre.  The
            // same expression evaluates covered pixels and helper neighbours
            // for derivatives (a neighbour outside the triangle simply
            // extrapolates the interpolation plane).
            auto varying_value_d = [&](uint32_t v, uint32_t c, double qx,
                                       double qy) -> double {
                const uint8_t mode = varying_mode(v);
                if (mode == 1)
                    return poly_in[prov_slot].vary[4 * v + c];
                const double qe0 = edge(sv[1].x, sv[1].y, sv[2].x, sv[2].y,
                                        qx, qy);
                const double qe1 = edge(sv[2].x, sv[2].y, sv[0].x, sv[0].y,
                                        qx, qy);
                const double qe2 = edge(sv[0].x, sv[0].y, sv[1].x, sv[1].y,
                                        qx, qy);
                const double ql0 = qe0 / area2;
                const double ql1 = qe1 / area2;
                const double ql2 = qe2 / area2;
                if (mode == 2) {
                    return ql0 * sv[0].vary[4 * v + c] +
                           ql1 * sv[1].vary[4 * v + c] +
                           ql2 * sv[2].vary[4 * v + c];
                }
                const double qden =
                    ql0 * invw0 + ql1 * invw1 + ql2 * invw2;
                if (std::fabs(qden) < 1e-12) return 0.0;
                return (ql0 * invw0 * sv[0].vary[4 * v + c] +
                        ql1 * invw1 * sv[1].vary[4 * v + c] +
                        ql2 * invw2 * sv[2].vary[4 * v + c]) /
                       qden;
            };
            auto varying_value = [&](uint32_t v, uint32_t c, double qx,
                                     double qy) -> float {
                return static_cast<float>(varying_value_d(v, c, qx, qy));
            };
            if (config.polygon_mode != 0) {
                // Vulkan polygon mode LINE/POINT: the surviving clipped and
                // culled triangle is rasterized as its three edges or three
                // vertices.  Non-solid modes are bounded to 1x and no
                // derivatives (validated above).
                auto emit_poly = [&](int64_t px, int64_t py, double depth,
                                     double frag_w, bool facing,
                                     const double* vary, double pcx = 0.0,
                                     double pcy = 0.0, double psize = 0.0) -> bool {
                    if (discard_pixel(px, py)) return true;
                    if (local.fragments >= config.max_fragments) {
                        *error = "fragment budget " +
                                 std::to_string(config.max_fragments) +
                                 " exceeded; reduce the draw size";
                        return false;
                    }
                    const size_t base = fragments->size();
                    fragments->resize(base + fragment_stride, 0);
                    uint8_t* rec = fragments->data() + base;
                    const uint32_t ux = static_cast<uint32_t>(px);
                    const uint32_t uy = static_cast<uint32_t>(py);
                    const float fd = static_cast<float>(depth);
                    const float fw = static_cast<float>(frag_w);
                    const uint32_t ff = facing ? 1u : 0u;
                    std::memcpy(rec + 0, &ux, 4);
                    std::memcpy(rec + 4, &uy, 4);
                    std::memcpy(rec + 8, &fd, 4);
                    std::memcpy(rec + 12, &fw, 4);
                    std::memcpy(rec + 16, &ff, 4);
                    for (uint32_t v = 0; v < varying_count; ++v) {
                        for (uint32_t c = 0; c < 4; ++c) {
                            store_varying(rec, v, c, vary[4 * v + c]);
                        }
                    }
                    if (config.sample_builtins_offset != 0) {
                        const uint32_t off = config.sample_builtins_offset;
                        const uint32_t sid = 0;
                        const float sx = 0.5f, sy = 0.5f;
                        const uint32_t mask_in = 1u & config.sample_mask;
                        std::memcpy(rec + off + 0, &sid, 4);
                        std::memcpy(rec + off + 4, &sx, 4);
                        std::memcpy(rec + off + 8, &sy, 4);
                        std::memcpy(rec + off + 12, &mask_in, 4);
                    }
                    write_primitive_id(rec, t);
                    write_point_coord(rec, px, py, pcx, pcy, psize);
                    if (sample_info) {
                        RasterSampleInfo info;
                        info.coverage_mask = 1;
                        info.depth[0] = fd;
                        info.depth_slope =
                            static_cast<float>(tri_slope);
                        info.layer = prim_layer;
                        sample_info->push_back(info);
                    }
                    local.fragments++;
                    return true;
                };
                if (config.polygon_mode == 2) {
                    for (int k = 0; k < 3; ++k) {
                        const ScreenVertex& p = sv[k];
                        const double raw_ps = tri[k]->point_size > 0.0
                                                  ? tri[k]->point_size
                                                  : config.point_size;
                        if (!std::isfinite(raw_ps)) {
                            *error = "PointSize must be finite";
                            return false;
                        }
                        // Vulkan clamps gl_PointSize to pointSizeRange.
                        const double ps =
                            std::min(std::max(raw_ps, 1.0), 64.0);
                        const double half = ps * 0.5;
                        int64_t pminx = static_cast<int64_t>(
                            std::floor(p.x - half));
                        int64_t pmaxx = static_cast<int64_t>(
                            std::floor(p.x + half));
                        int64_t pminy = static_cast<int64_t>(
                            std::floor(p.y - half));
                        int64_t pmaxy = static_cast<int64_t>(
                            std::floor(p.y + half));
                        pminx = std::max(pminx, clip_x0);
                        pmaxx = std::min(pmaxx, clip_x1 - 1);
                        pminy = std::max(pminy, clip_y0);
                        pmaxy = std::min(pmaxy, clip_y1 - 1);
                        const double depth = viewport_depth(p.z);
                        std::vector<double> vary(4u * varying_count);
                        for (uint32_t v = 0; v < varying_count; ++v)
                            for (uint32_t c = 0; c < 4; ++c)
                                vary[4 * v + c] =
                                    varying_mode(v) == 1
                                        ? poly_in[prov_slot].vary[4 * v + c]
                                        : p.vary[4 * v + c];
                        for (int64_t py2 = pminy; py2 <= pmaxy; ++py2) {
                            for (int64_t px2 = pminx; px2 <= pmaxx; ++px2) {
                                const double qx =
                                    static_cast<double>(px2) + 0.5;
                                const double qy =
                                    static_cast<double>(py2) + 0.5;
                                if (qx < p.x - half || qx >= p.x + half ||
                                    qy < p.y - half || qy >= p.y + half)
                                    continue;
                                if (!emit_poly(px2, py2, depth, 1.0 / p.w,
                                               front, vary.data(), p.x, p.y,
                                               ps))
                                    return false;
                            }
                        }
                    }
                    continue;
                }
                // polygon_mode == 1 (LINE): emit the three triangle edges.
                for (int e = 0; e < 3; ++e) {
                    const ScreenVertex& A = sv[e];
                    const ScreenVertex& B = sv[(e + 1) % 3];
                    const double edx = B.x - A.x;
                    const double edy = B.y - A.y;
                    const double elen2 = edx * edx + edy * edy;
                    if (!(elen2 > 0.0)) continue;
                    const bool wide = config.line_width > 1.0f;
                    const double half = static_cast<double>(config.line_width) *
                                        0.5;
                    int64_t ex0, ex1, ey0, ey1;
                    if (wide) {
                        ex0 = static_cast<int64_t>(
                                  std::floor(std::min(A.x, B.x) - half)) - 1;
                        ex1 = static_cast<int64_t>(
                                  std::floor(std::max(A.x, B.x) + half)) + 1;
                        ey0 = static_cast<int64_t>(
                                  std::floor(std::min(A.y, B.y) - half)) - 1;
                        ey1 = static_cast<int64_t>(
                                  std::floor(std::max(A.y, B.y) + half)) + 1;
                    } else {
                        ex0 = std::min(static_cast<int64_t>(
                                           std::floor(A.x)),
                                       static_cast<int64_t>(
                                           std::floor(B.x))) - 1;
                        ex1 = std::max(static_cast<int64_t>(
                                           std::floor(A.x)),
                                       static_cast<int64_t>(
                                           std::floor(B.x))) + 1;
                        ey0 = std::min(static_cast<int64_t>(
                                           std::floor(A.y)),
                                       static_cast<int64_t>(
                                           std::floor(B.y))) - 1;
                        ey1 = std::max(static_cast<int64_t>(
                                           std::floor(A.y)),
                                       static_cast<int64_t>(
                                           std::floor(B.y))) + 1;
                    }
                    ex0 = std::max(ex0, clip_x0);
                    ex1 = std::min(ex1, clip_x1 - 1);
                    ey0 = std::max(ey0, clip_y0);
                    ey1 = std::min(ey1, clip_y1 - 1);
                    const double invAw = 1.0 / A.w;
                    const double invBw = 1.0 / B.w;
                    for (int64_t py2 = ey0; py2 <= ey1; ++py2) {
                        for (int64_t px2 = ex0; px2 <= ex1; ++px2) {
                            const double qx = static_cast<double>(px2) + 0.5;
                            const double qy = static_cast<double>(py2) + 0.5;
                            if (wide) {
                                const int64_t pxf = (px2 << 16) + 0x8000;
                                const int64_t pyf = (py2 << 16) + 0x8000;
                                if (!wide_line_covers(A.x, A.y, B.x, B.y,
                                                      config.line_width, pxf,
                                                      pyf))
                                    continue;
                            } else {
                                const double rx = A.x - qx;
                                const double ry = A.y - qy;
                                const double AA[4] = {edx + edy, edx - edy,
                                                      -edx + edy, -edx - edy};
                                const double BB[4] = {0.5 - rx - ry,
                                                      0.5 - rx + ry,
                                                      0.5 + rx - ry,
                                                      0.5 + rx + ry};
                                double t0 = 0.0, t1 = 1.0;
                                bool bad = false;
                                for (int kk = 0; kk < 4; ++kk) {
                                    if (AA[kk] == 0.0) {
                                        if (BB[kk] < 0.0) bad = true;
                                    } else {
                                        const double q = BB[kk] / AA[kk];
                                        if (AA[kk] < 0.0)
                                            t0 = std::max(t0, q);
                                        else
                                            t1 = std::min(t1, q);
                                    }
                                }
                                if (bad || !(t0 < t1) || !(t0 < 1.0) ||
                                    !(t1 >= 0.0) || !(t1 < 1.0))
                                    continue;
                            }
                            const double t =
                                ((qx - A.x) * edx + (qy - A.y) * edy) /
                                elen2;
                            const double denom =
                                (1.0 - t) * invAw + t * invBw;
                            if (std::fabs(denom) < 1e-12) continue;
                            const double depth = viewport_depth(
                                (1.0 - t) * A.z + t * B.z);
                            std::vector<double> vary(4u * varying_count);
                            for (uint32_t v = 0; v < varying_count; ++v) {
                                const uint8_t mode = varying_mode(v);
                                for (uint32_t c = 0; c < 4; ++c) {
                                    const double a0 = A.vary[4 * v + c];
                                    const double a1 = B.vary[4 * v + c];
                                    if (mode == 1)
                                        vary[4 * v + c] =
                                            poly_in[prov_slot].vary[4 * v + c];
                                    else if (mode == 2)
                                        vary[4 * v + c] =
                                            (1.0 - t) * a0 + t * a1;
                                    else
                                        vary[4 * v + c] =
                                            ((1.0 - t) * invAw * a0 +
                                             t * invBw * a1) /
                                            denom;
                                }
                            }
                            if (!emit_poly(px2, py2, depth, denom, front,
                                           vary.data()))
                                return false;
                        }
                    }
                }
                continue;
            }
            for (int64_t py = by0; py <= by1; ++py) {
                const double dy = static_cast<double>(py) + 0.5;
                for (int64_t px = bx0; px <= bx1; ++px) {
                    if (discard_pixel(px, py)) continue;
                    const double dx = static_cast<double>(px) + 0.5;
                    const double e0 = edge(sv[1].x, sv[1].y, sv[2].x, sv[2].y,
                                           dx, dy);
                    const double e1 = edge(sv[2].x, sv[2].y, sv[0].x, sv[0].y,
                                           dx, dy);
                    const double e2 = edge(sv[0].x, sv[0].y, sv[1].x, sv[1].y,
                                           dx, dy);
                    const bool center_inside = inside_test(e0, e1, e2);

                    uint32_t coverage = 0;
                    double sample_depth[8] = {0.0, 0.0, 0.0, 0.0,
                                              0.0, 0.0, 0.0, 0.0};
                    double sample_l0[8] = {0.0, 0.0, 0.0, 0.0,
                                           0.0, 0.0, 0.0, 0.0};
                    double sample_l1[8] = {0.0, 0.0, 0.0, 0.0,
                                           0.0, 0.0, 0.0, 0.0};
                    double sample_l2[8] = {0.0, 0.0, 0.0, 0.0,
                                           0.0, 0.0, 0.0, 0.0};
                    if (config.samples == 1) {
                        if (!center_inside) continue;
                        coverage = 1;
                    } else {
                        const uint32_t nsamples = config.samples;
                        for (uint32_t s = 0; s < nsamples; ++s) {
                            const float* pos = config.samples == 8
                                ? kSamplePositions8[s]
                                : kSamplePositions4[s];
                            const double sx = static_cast<double>(px) + pos[0];
                            const double sy = static_cast<double>(py) + pos[1];
                            const double se0 = edge(sv[1].x, sv[1].y, sv[2].x,
                                                    sv[2].y, sx, sy);
                            const double se1 = edge(sv[2].x, sv[2].y, sv[0].x,
                                                    sv[0].y, sx, sy);
                            const double se2 = edge(sv[0].x, sv[0].y, sv[1].x,
                                                    sv[1].y, sx, sy);
                            if (!inside_test(se0, se1, se2)) continue;
                            coverage |= 1u << s;
                            sample_l0[s] = se0 / area2;
                            sample_l1[s] = se1 / area2;
                            sample_l2[s] = se2 / area2;
                            sample_depth[s] = viewport_depth(
                                sample_l0[s] * sv[0].z +
                                sample_l1[s] * sv[1].z +
                                sample_l2[s] * sv[2].z);
                        }
                        if (coverage == 0) continue;
                    }

                    // G6.5 per-sample shading: one fragment record per
                    // selected covered sample, with depth and varyings at the
                    // sample position.  Fractional sample shading selects the
                    // lowest N covered samples; the record for the lowest
                    // selected sample also owns the remaining covered samples
                    // (replicated result, same depth) so every covered sample
                    // is updated and the shader runs only N times per pixel.
                    if (config.sample_shading) {
                        uint32_t selected = 0;
                        uint32_t picked = 0;
                        for (uint32_t s = 0;
                             s < nsamples && picked < shaded_req; ++s) {
                            if ((coverage & (1u << s)) != 0) {
                                selected |= 1u << s;
                                ++picked;
                            }
                        }
                        const uint32_t unshaded = coverage & ~selected;
                        uint32_t first = 0;
                        for (uint32_t s = 0; s < nsamples; ++s) {
                            if ((selected & (1u << s)) != 0) {
                                first = s;
                                break;
                            }
                        }
                        for (uint32_t s = 0; s < nsamples; ++s) {
                            if ((selected & (1u << s)) == 0) continue;
                            const float* pos = config.samples == 8
                                ? kSamplePositions8[s]
                                : kSamplePositions4[s];
                            const double qx = static_cast<double>(px) + pos[0];
                            const double qy = static_cast<double>(py) + pos[1];
                            const double sl0 = sample_l0[s];
                            const double sl1 = sample_l1[s];
                            const double sl2 = sample_l2[s];
                            const double sdenom =
                                sl0 * invw0 + sl1 * invw1 + sl2 * invw2;
                            if (std::fabs(sdenom) < 1e-12) continue;
                            if (local.fragments >= config.max_fragments) {
                                *error = "fragment budget " +
                                         std::to_string(config.max_fragments) +
                                         " exceeded; reduce the draw size";
                                return false;
                            }
                            const float sdepth = static_cast<float>(
                                viewport_depth(sl0 * sv[0].z +
                                               sl1 * sv[1].z +
                                               sl2 * sv[2].z));
                            const size_t base = fragments->size();
                            fragments->resize(base + fragment_stride, 0);
                            uint8_t* rec = fragments->data() + base;
                            const uint32_t ux = static_cast<uint32_t>(px);
                            const uint32_t uy = static_cast<uint32_t>(py);
                            std::memcpy(rec + 0, &ux, 4);
                            std::memcpy(rec + 4, &uy, 4);
                            std::memcpy(rec + 8, &sdepth, 4);
                            const float frag_w =
                                static_cast<float>(sdenom);
                            std::memcpy(rec + 12, &frag_w, 4);
                            const uint32_t facing = front ? 1u : 0u;
                            std::memcpy(rec + 16, &facing, 4);
                            for (uint32_t v = 0; v < varying_count; ++v) {
                                const uint8_t mode = varying_mode(v);
                                const uint32_t deriv_off =
                                    config.varying_deriv_offsets.empty()
                                        ? 0
                                        : config.varying_deriv_offsets[v];
                                for (uint32_t c = 0; c < 4; ++c) {
                                    const double vd =
                                        varying_value_d(v, c, qx, qy);
                                    store_varying(rec, v, c, vd);
                                    if (deriv_off != 0) {
                                        // G6.5i MSAA derivative: forward
                                        // difference of the unqualified
                                        // interpolation plane at the selected
                                        // sample anchor; helper neighbour is
                                        // the same sample offset one pixel
                                        // right/below.
                                        const float value =
                                            static_cast<float>(vd);
                                        float ddx = 0.0f;
                                        float ddy = 0.0f;
                                        if (mode != 1) {
                                            ddx = varying_value(
                                                      v, c, qx + 1.0, qy) -
                                                  value;
                                            ddy = varying_value(
                                                      v, c, qx, qy + 1.0) -
                                                  value;
                                        }
                                        std::memcpy(rec + deriv_off + 4 * c,
                                                    &ddx, 4);
                                        std::memcpy(rec + deriv_off + 16 +
                                                        4 * c,
                                                    &ddy, 4);
                                    }
                                }
                            }
                            if (config.sample_builtins_offset != 0) {
                                const uint32_t off =
                                    config.sample_builtins_offset;
                                const uint32_t sid = s;
                                const float sx = pos[0];
                                const float sy = pos[1];
                                const uint32_t mask_in =
                                    coverage & config.sample_mask;
                                std::memcpy(rec + off + 0, &sid, 4);
                                std::memcpy(rec + off + 4, &sx, 4);
                                std::memcpy(rec + off + 8, &sy, 4);
                                std::memcpy(rec + off + 12, &mask_in, 4);
                            }
                            write_primitive_id(rec, t);
                            if (sample_info) {
                                RasterSampleInfo info;
                                const uint32_t write_mask = (1u << s) |
                                    (s == first ? unshaded : 0u);
                                info.coverage_mask = write_mask;
                                for (uint32_t t = 0; t < nsamples; ++t) {
                                    if ((write_mask & (1u << t)) != 0)
                                        info.depth[t] = sdepth;
                                }
                                info.depth_slope =
                                    static_cast<float>(tri_slope);
                                info.layer = prim_layer;
                                sample_info->push_back(info);
                            }
                            local.fragments++;
                        }
                        continue;
                    }

                    // One shading invocation per pixel: centre barycentrics
                    // for the varyings.
                    const double l0 = e0 / area2;
                    const double l1 = e1 / area2;
                    const double l2 = e2 / area2;
                    const double denom =
                        l0 * invw0 + l1 * invw1 + l2 * invw2;
                    if (std::fabs(denom) < 1e-12) continue;
                    if (local.fragments >= config.max_fragments) {
                        *error = "fragment budget " +
                                 std::to_string(config.max_fragments) +
                                 " exceeded; reduce the draw size";
                        return false;
                    }
                    const float depth = static_cast<float>(
                        viewport_depth(l0 * sv[0].z + l1 * sv[1].z +
                                       l2 * sv[2].z));
                    if (config.samples == 1) sample_depth[0] = depth;
                    const size_t base = fragments->size();
                    fragments->resize(base + fragment_stride, 0);
                    uint8_t* rec = fragments->data() + base;
                    const uint32_t ux = static_cast<uint32_t>(px);
                    const uint32_t uy = static_cast<uint32_t>(py);
                    std::memcpy(rec + 0, &ux, 4);
                    std::memcpy(rec + 4, &uy, 4);
                    std::memcpy(rec + 8, &depth, 4);
                    // gl_FragCoord.w = 1/w_clip, interpolated linearly in
                    // screen space; byte 16 is gl_FrontFacing.
                    const float frag_w = static_cast<float>(denom);
                    std::memcpy(rec + 12, &frag_w, 4);
                    const uint32_t facing = front ? 1u : 0u;
                    std::memcpy(rec + 16, &facing, 4);
                    // G6.5i averaged-centroid varyings evaluate at the
                    // rounded Q16.16 average of the covered sample positions;
                    // at 1x the pixel centre is unchanged.  Non-centroid
                    // varyings stay at the centre.
                    double centroid_x = dx;
                    double centroid_y = dy;
                    if (config.samples != 1 &&
                        !config.varying_centroid.empty()) {
                        float ox = 0.5f, oy = 0.5f;
                        averaged_centroid_offset(config.samples, coverage,
                                                 &ox, &oy);
                        centroid_x = static_cast<double>(px) + ox;
                        centroid_y = static_cast<double>(py) + oy;
                    }
                    for (uint32_t v = 0; v < varying_count; ++v) {
                        const uint8_t mode = varying_mode(v);
                        const uint32_t deriv_off =
                            config.varying_deriv_offsets.empty()
                                ? 0
                                : config.varying_deriv_offsets[v];
                        const bool use_centroid =
                            mode != 1 && varying_centroid(v);
                        const double eval_x =
                            use_centroid ? centroid_x : dx;
                        const double eval_y =
                            use_centroid ? centroid_y : dy;
                        for (uint32_t c = 0; c < 4; ++c) {
                            const double vd =
                                varying_value_d(v, c, eval_x, eval_y);
                            store_varying(rec, v, c, vd);
                            if (deriv_off != 0) {
                                // G6.2d/G6.5i forward difference of the
                                // unqualified interpolation plane at the
                                // pixel centre; a centroid qualifier does not
                                // change the derivative plane, and a flat
                                // input has no gradient (zero).
                                float ddx = 0.0f;
                                float ddy = 0.0f;
                                if (mode != 1) {
                                    const float plane =
                                        varying_value(v, c, dx, dy);
                                    ddx = varying_value(v, c, dx + 1.0, dy) -
                                          plane;
                                    ddy = varying_value(v, c, dx, dy + 1.0) -
                                          plane;
                                }
                                std::memcpy(rec + deriv_off + 4 * c, &ddx, 4);
                                std::memcpy(rec + deriv_off + 16 + 4 * c,
                                            &ddy, 4);
                            }
                        }
                    }
                    if (config.sample_builtins_offset != 0) {
                        const uint32_t off = config.sample_builtins_offset;
                        const uint32_t sid = 0;
                        const float sx = 0.5f;
                        const float sy = 0.5f;
                        const uint32_t mask_in =
                            coverage & config.sample_mask;
                        std::memcpy(rec + off + 0, &sid, 4);
                        std::memcpy(rec + off + 4, &sx, 4);
                        std::memcpy(rec + off + 8, &sy, 4);
                        std::memcpy(rec + off + 12, &mask_in, 4);
                    }
                    write_primitive_id(rec, t);
                    if (sample_info) {
                        RasterSampleInfo info;
                        info.coverage_mask = coverage;
                        for (int s = 0; s < 8; ++s)
                            info.depth[s] =
                                static_cast<float>(sample_depth[s]);
                        info.depth_slope =
                            static_cast<float>(tri_slope);
                        info.layer = prim_layer;
                        sample_info->push_back(info);
                    }
                    local.fragments++;
                }
            }
        }
    }
    if (stats) *stats = local;
    return true;
}

}  // namespace aurora
