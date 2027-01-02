// Aurora software rasterizer for the Vulkan graphics subset.
//
// The fixed-function stages that the AISA compute backend cannot express are
// implemented here on the host:
//
//   primitive assembly -> near-plane clip -> perspective divide ->
//   viewport transform -> backface cull -> edge-function coverage ->
//   perspective-correct varying interpolation + depth interpolation
//
// The result is a list of fragment records consumed by a vertex/fragment
// shader kernel executed on RefBackend.  The rasterizer itself has no depth
// buffer: it computes the per-fragment depth (NDC z after the viewport depth
// transform) and the ICD's ROP performs the depth test/write against the
// depth attachment.  Coverage uses the Vulkan top-left fill rule at the pixel
// centre (both windings canonicalise to the same positive-area traversal, so
// shared edges are owned exactly once).  No blending: triangles are filled
// with replace semantics, so overlapping pixels simply take the last write.
//
// MSAA (G6.5): `RasterConfig::samples` selects 1x, 4x or 8x.  At 4x/8x the
// rasterizer uses fixed sub-pixel sample positions (the standard Vulkan
// patterns, `kRasterSamplePositions4`/`8`), emits one fragment per *pixel*
// that has at least one covered sample, and reports the covered-sample mask
// plus the per-sample depth through `RasterSampleInfo`.  With
// `sample_shading` false the fragment record's varyings and depth are
// evaluated at the pixel centre (centroid-qualified varyings at the averaged
// covered-sample centroid) and the ROP writes the same colour to every
// covered sample.  With `sample_shading` true the rasterizer emits one
// fragment record per covered sample, with depth and smooth/noperspective
// varyings evaluated at the sample position and a one-bit coverage mask, so
// the fragment shader runs once per sample and the ROP updates that sample.
// When `sample_builtins_offset` is non-zero the fragment record ends with a
// 16-byte block (sample id, sample position x/y, sample mask in) matching the
// compiler's fragment input ABI.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace aurora {

struct RasterViewport {
    float x = 0.0f;
    float y = 0.0f;
    float width = 1.0f;
    float height = 1.0f;
    float min_depth = 0.0f;
    float max_depth = 1.0f;
};

struct RasterScissor {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct RasterConfig {
    uint32_t target_width = 0;
    uint32_t target_height = 0;
    // Effective scissor (already intersected with the render area).
    int32_t scissor_x = 0;
    int32_t scissor_y = 0;
    uint32_t scissor_width = 0;
    uint32_t scissor_height = 0;
    RasterViewport viewport;
    // Multi-viewport selection (shaderOutputViewportIndex / BuiltIn
    // ViewportIndex). When non-empty, viewports/scissors hold the effective
    // 1..16 slot arrays and each primitive selects one slot from the
    // provoking vertex's `viewport_index`; the scalar viewport/scissor above
    // remain the legacy slot-0 path when these vectors are empty.
    std::vector<RasterViewport> viewports;
    std::vector<RasterScissor> scissors;
    // Vulkan front-face convention is evaluated in framebuffer coordinates
    // (y grows downwards).  A triangle whose signed area is positive is
    // clockwise on screen.
    bool front_face_ccw = false;
    bool cull_front = false;
    bool cull_back = false;
    float w_epsilon = 1e-6f;
    uint32_t max_fragments = 1u << 22;
    // Supported sample counts: 1 (pixel centre), 4 and 8 (fixed patterns).
    uint32_t samples = 1;
    // Per-sample shading (4x/8x only): one fragment record per shaded sample.
    bool sample_shading = false;
    // Fractional sample shading: number of covered samples to shade per pixel
    // in 1..samples (0 = all samples). Selection is the lowest N covered
    // sample ids at each pixel; unshaded covered samples are replicated from
    // the lowest selected sample (the record emitted for it carries their
    // coverage and depth). Ignored when sample_shading is false.
    uint32_t shaded_samples = 0;
    // Pipeline sample mask used for gl_SampleMaskIn; 0xFFFFFFFF means all.
    uint32_t sample_mask = 0xFFFFFFFFu;
    // Byte offset of the optional sample-builtins block in the fragment
    // record (0 = absent); must satisfy offset+16 <= fragment_stride.
    uint32_t sample_builtins_offset = 0;
    // Byte offset of the optional fragment gl_PrimitiveID block (0 = absent)
    // and the number of input primitives per instance for its reset semantics.
    // The 16-byte block at `primitive_id_offset` carries the signed 32-bit
    // primitive id at +0. The id is the input primitive ordinal within the
    // current instance (reset to zero for every instance of a draw, unaffected
    // by primitive restart), computed as triangle_index % primitives_per_instance.
    uint32_t primitive_id_offset = 0;
    uint32_t primitives_per_instance = 0;
    // Byte offset of the optional fragment gl_PointCoord block (0 = absent):
    // +0 f32 u, +4 f32 v, +8..+15 zero padding.  Filled for point primitives
    // (upper-left origin, [0,1] across the clamped point square); non-point
    // primitives leave zero.
    uint32_t point_coord_offset = 0;
    // G6.11 primitive kind: 0 triangle (default), 1 point, 2 line. The caller
    // packs one/two/three vertices per primitive into a three-vertex record, so
    // points use vertex 0 and lines use vertices 0/1. Point/line jobs are 1x
    // only and reject culling and derivatives loudly.
    uint32_t prim_kind = 0;
    // Vulkan polygonMode for triangle primitives: 0 fill, 1 line, 2 point
    // (VK_POLYGON_MODE_FILL/LINE/POINT). Non-fill modes rasterize each
    // surviving triangle's edges or vertices (after culling/clipping) at 1x.
    uint32_t polygon_mode = 0;
    // Vulkan depthClampEnable: clamp viewport depth into the active
    // viewport's [min(minDepth,maxDepth), max(minDepth,maxDepth)] range
    // (which can lie outside [0,1] with VK_EXT_depth_range_unrestricted)
    // instead of clipping primitives against the near/far depth planes.
    bool depth_clamp = false;
    // VK_EXT_discard_rectangles: the discard rectangle test runs before the
    // scissor test and clears the coverage of samples outside (inclusive) or
    // inside (exclusive) any active rectangle in framebuffer coordinates.
    // Rectangle bounds are integer VkRect2D values, so every sample of a
    // pixel is either inside or outside a rectangle; callers apply the test
    // per pixel.  When discard_rectangles_enabled is false (or the rectangle
    // list is empty) coverage is unmodified; an explicitly active zero-area
    // rectangle remains ineffective as Vulkan specifies.
    bool discard_rectangles_enabled = false;
    bool discard_rectangle_exclusive = false;
    std::vector<RasterScissor> discard_rectangles;
    // VK_EXT_depth_clamp_control USER_DEFINED_RANGE_EXT: when depth clamping
    // is enabled, clamp to [depth_clamp_min, depth_clamp_max] instead of the
    // viewport depth range.
    bool depth_clamp_user_range = false;
    float depth_clamp_min = 0.0f;
    float depth_clamp_max = 1.0f;
    // VK_EXT_depth_clip_control negativeOneToOne: clip-space z spans
    // [-w, w] and NDC z [-1, 1] maps to viewport [0, 1] (z_f = 0.5*z_ndc +
    // 0.5) before the minDepth/maxDepth viewport transform.
    bool negative_one_to_one = false;
    // Point square side in pixels (1.0..64.0, quantised by the ICD to 1/16).
    float point_size = 1.0f;
    // G6.11 wide line width in pixels (1.0..8.0, quantised to 1/16). Width
    // 1.0 keeps the Vulkan diamond-exit rule; widths above 1 use the
    // butt-capped fixed-point rectangle test (see rasterizer.cpp).
    float line_width = 1.0f;
    // Vulkan provoking vertex: the second line vertex when true (LAST_VERTEX,
    // the default), the first when false. Unused by points and by triangles
    // when `provoking_slot` is populated.
    bool provoking_last = true;
    // Per-primitive provoking-vertex slot (0..2) within each three-vertex
    // record passed to rasterize_triangle_list.  When non-empty its size must
    // equal vertex_count/3; it selects which original vertex's flat varyings
    // survive clipping (triangles), which endpoint supplies flat line
    // varyings (0/1), or slot 0 for points.  Empty preserves slot 0 for
    // triangles/points and `provoking_last` for lines.
    std::vector<uint8_t> provoking_slot;
    // Per-varying interpolation mode, parallel to `varying_offsets`:
    // 0 = smooth (perspective-correct), 1 = flat (provoking vertex),
    // 2 = noperspective (linear in screen space).  Empty means all smooth.
    std::vector<uint8_t> varying_mode;
    // Per-varying component format, parallel to `varying_offsets`:
    // 0 = 32-bit float (legacy 16-byte slot), 1 = binary16 (packed two bytes
    // per component at the slot start), 2 = signed 16-bit integer (flat only),
    // 3 = unsigned 16-bit integer (flat only).  Empty means all 32-bit float.
    std::vector<uint8_t> varying_format;
    // Per-varying centroid qualifier, parallel to `varying_offsets`.  Empty
    // means no centroid interpolation.  When set, the varying is evaluated at
    // the rounded Q16.16 average of the pixel's covered sample positions
    // (round-to-nearest, ties toward +infinity; a fully covered pixel equals
    // the pixel centre).  At 1x or under sample shading it is the pixel-centre
    // / selected-sample position, matching the shared centroid rule.  Flat
    // slots ignore the qualifier.
    std::vector<uint8_t> varying_centroid;
    // G6.2d/G6.5i: optional per-varying staging byte offset for ddx/ddy.  A
    // zero entry means no derivative is produced for that varying; non-zero
    // writes ddx at the offset and ddy 16 bytes later.  The derivative is the
    // forward difference of the unqualified interpolation plane at the
    // fragment anchor (pixel centre, or selected sample position with
    // sample_shading) to the helper neighbour one pixel right/below at the
    // same anchor offset.  Centroid does not change the derivative plane.
    // Empty means no derivatives.
    std::vector<uint32_t> varying_deriv_offsets;
    // User-defined ClipDistance/CullDistance plane counts (0..8 each,
    // combined <= 8).  Zero keeps the legacy path byte/cycle-identical.
    uint32_t clip_distance_count = 0;
    uint32_t cull_distance_count = 0;
    // Vertex-stage BuiltIn Layer output (shaderOutputLayer).  Zero disables
    // per-primitive layer selection (the legacy path).  A non-zero value is
    // the framebuffer layer count: the provoking vertex's `layer` selects the
    // output layer and primitives whose layer is outside [0, layer_count)
    // are discarded (Vulkan leaves their framebuffer values undefined; this
    // implementation deterministically discards them).  The selected layer is
    // reported per fragment through RasterSampleInfo::layer.
    uint32_t layer_count = 0;
};

struct RasterVertex {
    float clip[4] = {0.0f, 0.0f, 0.0f, 1.0f};  // clip-space x, y, z, w
    // Per-vertex gl_PointSize in pixels (0 = use RasterConfig::point_size).
    // Used by POINT_LIST primitives and POLYGON_MODE_POINT triangles.
    float point_size = 0.0f;
    // Per-vertex BuiltIn ViewportIndex output. The provoking vertex's value
    // selects viewports[]/scissors[] when the config arrays are populated;
    // negative or >= the slot count discards the primitive (the Vulkan spec
    // leaves out-of-range primitive values undefined).
    int32_t viewport_index = 0;
    // Per-vertex BuiltIn Layer output (shaderOutputLayer).  The provoking
    // vertex's value selects the framebuffer layer when RasterConfig::
    // layer_count is non-zero; negative or >= layer_count discards the
    // primitive.  Ignored when layer_count is zero.
    int32_t layer = 0;
    // 4 floats per varying slot, in the order the caller passes
    // `varying_offsets` to rasterize_triangle_list().
    std::vector<float> vary;
    // Per-vertex user clip/cull distances (BuiltIn ClipDistance/CullDistance).
    // Only the first config.clip_distance_count / cull_distance_count entries
    // are read; all-zero keeps the legacy path unchanged.
    float clip_distance[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float cull_distance[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

// IEEE-754 binary16 conversion helpers shared by the host rasterizer and the
// ICD RTL-stage packing glue.  f16_from_double uses round-to-nearest-even.
float f16_bits_to_float(uint16_t bits);
double f16_bits_to_double(uint16_t bits);
uint16_t f16_from_double(double value);

struct RasterStats {
    uint32_t triangles = 0;
    uint32_t clipped = 0;
    uint32_t culled = 0;
    uint32_t degenerate = 0;
    uint32_t fragments = 0;
};

// Per-fragment MSAA coverage.  `sample_info[i]` describes the fragment record
// `i` written to the fragments vector (one entry per shaded pixel or per
// shaded sample).  Under fractional sample shading a record's coverage_mask
// also includes the unshaded covered samples replicated from that record;
// depth[] holds the replicated depth for every covered bit in coverage_mask.
struct RasterSampleInfo {
    // Bit s is set when fixed sample position s is inside the triangle.
    uint32_t coverage_mask = 0;
    // Viewport-transformed depth (Vulkan [0,1]) at each fixed sample.  Only
    // entries whose bit is set in `coverage_mask` are meaningful.
    float depth[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                      0.0f, 0.0f, 0.0f, 0.0f};
    // Maximum depth slope m = max(|dz/dx|, |dz/dy|) of the generating
    // triangle in framebuffer space (Vulkan viewport depth [0,1] per pixel).
    // Zero for point/line primitives.
    float depth_slope = 0.0f;
    // Selected framebuffer layer for this fragment (BuiltIn Layer output);
    // always zero when RasterConfig::layer_count is zero.
    int32_t layer = 0;
};

// VK_EXT_discard_rectangles pixel test shared by the host rasterizer and the
// ICD RTL staging filter.  `rects` are integer VkRect2D bounds in framebuffer
// coordinates.  Returns true when the pixel's samples must have coverage 0.
inline bool raster_discard_rectangles_remove_pixel(
    int64_t px, int64_t py, bool exclusive,
    const std::vector<RasterScissor>& rects) {
    bool inside = false;
    for (const RasterScissor& r : rects) {
        const int64_t x0 = static_cast<int64_t>(r.x);
        const int64_t y0 = static_cast<int64_t>(r.y);
        const int64_t x1 = x0 + static_cast<int64_t>(r.width);
        const int64_t y1 = y0 + static_cast<int64_t>(r.height);
        if (px >= x0 && px < x1 && py >= y0 && py < y1) {
            inside = true;
            break;
        }
    }
    return exclusive ? inside : !inside;
}

// The fixed 4x sample positions in pixel space (x, y), with (0,0) at the
// top-left corner of the pixel.  This is the standard 4x pattern used by the
// Vulkan reference render passes: (3/8,1/8), (7/8,3/8), (1/8,5/8), (5/8,7/8).
extern const float kRasterSamplePositions4[4][2];

// The standard Vulkan/D3D 8x positions:
// (9/16,5/16), (7/16,11/16), (13/16,9/16), (5/16,3/16),
// (3/16,13/16), (1/16,7/16), (11/16,15/16), (15/16,1/16).
extern const float kRasterSamplePositions8[8][2];

// Rasterizes `vertex_count` vertices as a triangle list.  `vertex_count` need
// not be a multiple of 3; incomplete trailing vertices are ignored (matching
// Vulkan primitive assembly).
//
// Fragment record layout (written into `*fragments`, `fragment_stride` bytes
// each, appended):
//   bytes 0..3   u32 x (framebuffer column)
//   bytes 4..7   u32 y (framebuffer row)
//   bytes 8..11  f32 depth (viewport-transformed NDC z, Vulkan [0,1] range)
//   bytes 12..15 f32 gl_FragCoord.w (1/w_clip, interpolated)
//   bytes 16..19 u32 gl_FrontFacing
//   bytes 20..31 zero padding
//   varying[i]   interpolated vec4 (4 floats, host byte order) at
//                `varying_offsets[i]`, which must be >= 32 and 16-aligned,
//                with varying_offsets[i] + 16 <= fragment_stride.
//
// When `sample_info` is non-null it receives one entry per emitted fragment
// (same order as the fragment records).  With `samples == 1` the coverage
// mask is 1 and depth[0] is the centre depth; with `samples == 4` or `8` it
// carries the fixed-pattern coverage and per-sample depths.
//
// Returns false and sets *error on misconfiguration or fragment-budget
// overflow.
bool rasterize_triangle_list(const std::vector<RasterVertex>& vertices,
                             uint32_t vertex_count,
                             const std::vector<uint32_t>& varying_offsets,
                             const RasterConfig& config,
                             uint32_t fragment_stride,
                             std::vector<uint8_t>* fragments,
                             std::vector<RasterSampleInfo>* sample_info,
                             RasterStats* stats, std::string* error);

}  // namespace aurora
