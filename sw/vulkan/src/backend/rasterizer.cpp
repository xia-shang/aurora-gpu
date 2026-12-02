// Aurora software rasterizer: edge functions and perspective-correct
// interpolation for the Vulkan graphics subset.  See aurora/rasterizer.hpp for
// the contract and the documented limitations.
#include "aurora/rasterizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace aurora {
namespace {

struct ClipVertex {
    double clip[4] = {0.0, 0.0, 0.0, 1.0};
    std::vector<double> vary;
};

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
            ClipVertex v;
            for (int c = 0; c < 4; ++c)
                v.clip[c] = a.clip[c] + t * (b.clip[c] - a.clip[c]);
            v.vary.resize(a.vary.size());
            for (size_t c = 0; c < a.vary.size(); ++c)
                v.vary[c] = a.vary[c] + t * (b.vary[c] - a.vary[c]);
            out->push_back(std::move(v));
        }
    }
    return out->size() >= 3;
}

}  // namespace

bool rasterize_triangle_list(const std::vector<RasterVertex>& vertices,
                             uint32_t vertex_count,
                             const std::vector<uint32_t>& varying_offsets,
                             const RasterConfig& config,
                             uint32_t fragment_stride,
                             std::vector<uint8_t>* fragments,
                             RasterStats* stats, std::string* error) {
    if (!fragments || !error) return false;
    error->clear();
    RasterStats local;
    if (config.target_width == 0 || config.target_height == 0 ||
        config.target_width > 4096 || config.target_height > 4096) {
        *error = "rasterizer target must be 1..4096 pixels";
        return false;
    }
    if (config.viewport.width <= 0.0f || config.viewport.height <= 0.0f) {
        *error = "rasterizer viewport width/height must be positive";
        return false;
    }
    if (config.scissor_width == 0 || config.scissor_height == 0) {
        return true;  // empty scissor: nothing to draw
    }
    if (fragment_stride < 16 || (fragment_stride % 16) != 0) {
        *error = "fragment record stride must be a multiple of 16 (>= 16)";
        return false;
    }
    for (uint32_t off : varying_offsets) {
        if (off < 16 || (off % 16) != 0 ||
            off + 16u > fragment_stride) {
            *error = "varying offset " + std::to_string(off) +
                     " is outside the fragment record";
            return false;
        }
    }
    const uint32_t varying_count = static_cast<uint32_t>(varying_offsets.size());
    if (vertex_count > vertices.size()) {
        *error = "vertex_count exceeds the supplied vertex array";
        return false;
    }
    const double eps = static_cast<double>(config.w_epsilon);
    if (eps <= 0.0) {
        *error = "near-plane epsilon must be positive";
        return false;
    }

    const int64_t sx0 = static_cast<int64_t>(config.scissor_x);
    const int64_t sy0 = static_cast<int64_t>(config.scissor_y);
    const int64_t sx1 = sx0 + static_cast<int64_t>(config.scissor_width);
    const int64_t sy1 = sy0 + static_cast<int64_t>(config.scissor_height);
    const int64_t fbw = static_cast<int64_t>(config.target_width);
    const int64_t fbh = static_cast<int64_t>(config.target_height);
    const int64_t clip_x0 = std::max<int64_t>(0, sx0);
    const int64_t clip_y0 = std::max<int64_t>(0, sy0);
    const int64_t clip_x1 = std::min<int64_t>(fbw, sx1);
    const int64_t clip_y1 = std::min<int64_t>(fbh, sy1);
    if (clip_x1 <= clip_x0 || clip_y1 <= clip_y0) return true;

    const uint32_t triangles = vertex_count / 3;
    for (uint32_t t = 0; t < triangles; ++t) {
        local.triangles++;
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
            poly_in[k].vary.resize(4u * varying_count);
            for (uint32_t c = 0; c < 4u * varying_count; ++c)
                poly_in[k].vary[c] = static_cast<double>(src.vary[c]);
            if (!std::isfinite(src.clip[0]) || !std::isfinite(src.clip[1]) ||
                !std::isfinite(src.clip[2]) || !std::isfinite(src.clip[3]))
                valid = false;
        }
        if (!valid) {
            local.degenerate++;
            continue;
        }
        std::vector<ClipVertex> poly;
        if (!clip_near(poly_in, 3, eps, &poly)) {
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
                sv[i].x = static_cast<double>(config.viewport.x) +
                          (ndc_x * 0.5 + 0.5) *
                              static_cast<double>(config.viewport.width);
                sv[i].y = static_cast<double>(config.viewport.y) +
                          (ndc_y * 0.5 + 0.5) *
                              static_cast<double>(config.viewport.height);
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
            for (int64_t py = by0; py <= by1; ++py) {
                const double dy = static_cast<double>(py) + 0.5;
                for (int64_t px = bx0; px <= bx1; ++px) {
                    const double dx = static_cast<double>(px) + 0.5;
                    const double e0 = edge(sv[1].x, sv[1].y, sv[2].x, sv[2].y,
                                           dx, dy);
                    const double e1 = edge(sv[2].x, sv[2].y, sv[0].x, sv[0].y,
                                           dx, dy);
                    const double e2 = edge(sv[0].x, sv[0].y, sv[1].x, sv[1].y,
                                           dx, dy);
                    const bool inside =
                        positive ? (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0)
                                 : (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0);
                    if (!inside) continue;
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
                    const size_t base = fragments->size();
                    fragments->resize(base + fragment_stride, 0);
                    uint8_t* rec = fragments->data() + base;
                    const uint32_t ux = static_cast<uint32_t>(px);
                    const uint32_t uy = static_cast<uint32_t>(py);
                    std::memcpy(rec + 0, &ux, 4);
                    std::memcpy(rec + 4, &uy, 4);
                    // NDC z is affine in screen space for a perspective
                    // projection, so it is interpolated with the same
                    // screen-space barycentrics (l0 + l1 + l2 == 1) and then
                    // mapped through the viewport depth range:
                    //   z_f = minDepth + (maxDepth - minDepth) * z_ndc
                    // This is the documented Vulkan [0, 1] depth convention.
                    const double ndc_z = l0 * sv[0].z + l1 * sv[1].z +
                                         l2 * sv[2].z;
                    const float depth = static_cast<float>(
                        static_cast<double>(config.viewport.min_depth) +
                        (static_cast<double>(config.viewport.max_depth) -
                         static_cast<double>(config.viewport.min_depth)) *
                            ndc_z);
                    std::memcpy(rec + 8, &depth, 4);
                    for (uint32_t v = 0; v < varying_count; ++v) {
                        for (uint32_t c = 0; c < 4; ++c) {
                            const double a = l0 * invw0 * sv[0].vary[4 * v + c];
                            const double b = l1 * invw1 * sv[1].vary[4 * v + c];
                            const double d = l2 * invw2 * sv[2].vary[4 * v + c];
                            const float value =
                                static_cast<float>((a + b + d) / denom);
                            std::memcpy(rec + varying_offsets[v] + 4 * c,
                                        &value, 4);
                        }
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
