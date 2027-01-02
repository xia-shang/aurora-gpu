// RefBackend TEX/TLD host texture-unit instruction execution.
// (split from sw/vulkan/src/backend/ref_backend.cpp; see ref_backend_internal.hpp.)
#include "ref_backend_internal.hpp"
#include <aurora/tex_formats.hpp>

namespace aurora {

// ---------------------------------------------------------------------------
// TEX (the host texture unit)
// ---------------------------------------------------------------------------
//
// Class-5 TEX/TLD read a 48-byte descriptor from the kernel constant bank at
// the byte offset held in `rb`.  The ICD fills it from a combined image
// sampler descriptor: a linear RGBA8_UNORM image plus its sampler state.
// TEX performs normalized nearest/linear filtering with CLAMP_TO_EDGE or
// REPEAT addressing (LOD 0); TLD performs an unfiltered integer texel fetch.
// The lookup itself is the "texture unit": the fragment stage only supplies
// perspective-corrected (u,v), exactly like a hardware TMU.
bool RefBackendImpl::step_tex(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    if (op != aisa::tex::TEX && op != aisa::tex::TXL &&
        op != aisa::tex::TLD && op != aisa::tex::TEX_GRAD &&
        op != aisa::tex::TEX_CUBE) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "texture op " + i.disasm(pc) +
                         " is not implemented (TEX/TXL/TLD/TEX.GRAD/"
                         "TEX.CUBE only)");
    }
    const bool grad_op = op == aisa::tex::TEX_GRAD ||
                         op == aisa::tex::TEX_CUBE;
    const bool cube_grad_op = op == aisa::tex::TEX_CUBE;
    const std::vector<uint8_t>& bank = ctx.kernel->constants;
    auto bank_u32 = [&](uint32_t off) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, bank.data() + off, 4);
        return v;
    };

    // The descriptor offset is uniform across the warp; a per-lane descriptor
    // is not representable in the AISA v1 TEX operand.
    uint32_t desc_off = 0;
    bool have_desc = false;
    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(w.active & (1ull << lane))) continue;
        const uint32_t off = w.r[i.rb][lane];
        if (!have_desc) {
            desc_off = off;
            have_desc = true;
        } else if (off != desc_off) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                         "TEX sampler descriptor offset must be warp-uniform");
        }
    }
    if (!have_desc) return true;
    if (static_cast<uint64_t>(desc_off) + abi::TEXTURE_DESCRIPTOR_BYTES >
        bank.size()) {
        return fault(ctx, w, pc, FaultCode::PageFault, 0,
                     "TEX sampler descriptor offset " + std::to_string(desc_off) +
                         " is outside the constant bank");
    }

    uint64_t base = 0;
    std::memcpy(&base, bank.data() + desc_off + abi::TEXTURE_TEXEL_BASE, 8);
    if ((i.imm18 & ~0x3fu) != 0u ||
        ((i.imm18 & 0x20u) == 0u && (i.imm18 & 0x1fu) != 0u)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX imm18 reserved Bias bits are non-zero");
    }
    const uint32_t width = bank_u32(desc_off + abi::TEXTURE_WIDTH);
    const uint32_t height = bank_u32(desc_off + abi::TEXTURE_HEIGHT);
    const uint32_t row_pitch = bank_u32(desc_off + abi::TEXTURE_ROW_PITCH);
    const uint32_t filter = bank_u32(desc_off + abi::TEXTURE_FILTER);
    const uint32_t address_u_word =
        bank_u32(desc_off + abi::TEXTURE_ADDRESS_U);
    const uint32_t wrap_u = address_u_word & abi::TEXTURE_ADDRESS_MODE_MASK;
    const uint32_t swizzle_word =
        (address_u_word >> abi::TEXTURE_SWIZZLE_SHIFT) & 0xfffu;
    const uint32_t wrap_v = bank_u32(desc_off + abi::TEXTURE_ADDRESS_V);
    const uint32_t format = bank_u32(desc_off + abi::TEXTURE_FORMAT);
    const bool generic_id = aurora::texfmt::is_generic_id(format);
    const VkFormat generic_vkfmt =
        generic_id ? aurora::texfmt::generic_vkformat(format)
                   : VK_FORMAT_UNDEFINED;
    if ((address_u_word & 0x0000ff00u) != 0 ||
        (address_u_word & 0xf0000000u) != 0 ||
        !abi::texture_swizzle_valid(swizzle_word) || wrap_u > 4) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX ADDRESS_U word has an invalid address mode, "
                     "component swizzle, or reserved bits");
    }
    const uint32_t mip_count_word =
        bank_u32(desc_off + abi::TEXTURE_MIP_COUNT);
    const uint32_t mip_word_low = mip_count_word & 0xffffu;
    const bool layer_stride_mode =
        (mip_word_low & abi::TEXTURE_MIP_COUNT_LAYER_STRIDE) != 0;
    const uint32_t mip_count_raw =
        mip_word_low & abi::TEXTURE_MIP_COUNT_VALUE_MASK;
    const uint32_t layer_count_raw = mip_count_word >> 16;
    const uint32_t mip_stride = bank_u32(desc_off + abi::TEXTURE_MIP_STRIDE);
    const uint32_t flags = bank_u32(desc_off + abi::TEXTURE_FLAGS);
    const uint32_t input_aspect =
        (format >> abi::TEXTURE_FORMAT_INPUT_ASPECT_SHIFT) & 3u;
    if ((format & abi::TEXTURE_FORMAT_VULKAN_MAGIC) != 0 &&
        input_aspect != 0) {
        // Bounded depth/stencil input-attachment read (host RefBackend):
        // decodes the aspect selected in the descriptor FORMAT high bits from
        // the linear depth/stencil image layout.  Only unfiltered 2D TLD
        // reads at mip 0/layer 0 are accepted.
        const VkFormat vkfmt = static_cast<VkFormat>(
            format & abi::TEXTURE_FORMAT_VULKAN_MASK);
        if (op != aisa::tex::TLD)
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "depth/stencil input attachment needs TLD texel "
                         "fetch");
        if (flags != 0 || mip_stride != 0 || layer_stride_mode ||
            mip_count_raw != 1u || layer_count_raw != 0u ||
            width == 0 || height == 0 || width > 4096 || height > 4096)
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "depth/stencil input attachment descriptor is "
                         "invalid");
        uint32_t bpp = 0;
        uint32_t depth_bits = 0;
        uint32_t depth_off = 0;
        uint32_t stencil_off = 0;
        bool has_depth = false, has_stencil = false, depth_float = false;
        switch (vkfmt) {
            case VK_FORMAT_D16_UNORM:
                bpp = 2; depth_bits = 16; depth_off = 0;
                has_depth = true;
                break;
            case VK_FORMAT_D32_SFLOAT:
                bpp = 4; depth_bits = 32; depth_off = 0;
                has_depth = true; depth_float = true;
                break;
            case VK_FORMAT_X8_D24_UNORM_PACK32:
                bpp = 4; depth_bits = 24; depth_off = 0;
                has_depth = true;
                break;
            case VK_FORMAT_S8_UINT:
                bpp = 1; stencil_off = 0;
                has_stencil = true;
                break;
            case VK_FORMAT_D24_UNORM_S8_UINT:
                bpp = 4; depth_bits = 24; depth_off = 0; stencil_off = 3;
                has_depth = has_stencil = true;
                break;
            case VK_FORMAT_D32_SFLOAT_S8_UINT:
                bpp = 8; depth_bits = 32; depth_off = 0; stencil_off = 4;
                has_depth = has_stencil = true; depth_float = true;
                break;
            default:
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX input format " +
                                 std::to_string(static_cast<int>(vkfmt)) +
                                 " is not a depth/stencil format");
        }
        const uint32_t want_depth =
            (format & abi::TEXTURE_FORMAT_INPUT_DEPTH) != 0;
        const uint32_t want_stencil =
            (format & abi::TEXTURE_FORMAT_INPUT_STENCIL) != 0;
        if ((want_depth && !has_depth) || (want_stencil && !has_stencil))
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "depth/stencil input aspect is not present in the "
                         "image format");
        if (row_pitch < width * bpp)
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "depth/stencil input row pitch is smaller than the "
                         "row size");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            if ((i.imm18 & 0x20u) != 0) {
                const int32_t lod = static_cast<int32_t>(
                    w.r[i.imm18 & 31u][lane]);
                if (lod != 0)
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TLD depth/stencil lod " +
                                     std::to_string(lod) +
                                     " outside 0..0");
            }
            const int32_t x = static_cast<int32_t>(w.r[i.ra][lane]);
            const int32_t y =
                static_cast<int32_t>(w.r[(i.ra + 1) & 31][lane]);
            if (x < 0 || y < 0 || static_cast<uint32_t>(x) >= width ||
                static_cast<uint32_t>(y) >= height)
                return fault(ctx, w, pc, FaultCode::PageFault, lane,
                             "TLD depth/stencil texel outside image");
            const uint64_t addr =
                base + static_cast<uint64_t>(y) * row_pitch +
                static_cast<uint64_t>(x) * bpp;
            uint8_t bytes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            std::string err;
            if (!ctx.memory->check_protected_access(
                    addr, bpp, false, ctx.protected_operation, &err))
                return fault(ctx, w, pc, FaultCode::ProtectedMemory, lane,
                             err);
            if (!ctx.memory->read(addr, bytes, bpp, &err))
                return fault(ctx, w, pc, FaultCode::PageFault, lane,
                             "TEX depth input read: " + err);
            uint32_t out[4] = {0, 0, 0, 0};
            if (want_depth) {
                float d = 0.0f;
                if (depth_bits == 16) {
                    uint16_t raw = static_cast<uint16_t>(
                        bytes[depth_off] |
                        (static_cast<uint16_t>(bytes[depth_off + 1]) << 8));
                    d = static_cast<float>(raw) / 65535.0f;
                } else if (depth_float) {
                    std::memcpy(&d, bytes + depth_off, 4);
                } else {
                    uint32_t raw = 0;
                    std::memcpy(&raw, bytes + depth_off, 4);
                    d = static_cast<float>(raw & 0xFFFFFFu) / 16777215.0f;
                }
                out[0] = as_bits(d);
                out[3] = as_bits(1.0f);
            } else {
                out[0] = bytes[stencil_off];
                out[3] = 1u;
            }
            for (int n = 0; n < 4; ++n)
                w.r[(i.rd + n) & 31][lane] = out[n];
        }
        return true;
    }
    bool min_linear = false, mag_linear = false;
    if (!abi::texture_filter_decode(filter, &min_linear, &mag_linear)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX filter word " + std::to_string(filter) +
                         " is not a valid shared or split min/mag filter "
                         "encoding");
    }
    const bool any_linear = min_linear || mag_linear;
    // Optional dynamic implicit-LOD Bias operand appended by the compiler:
    // imm18 bit 5 = present, bits 4..0 = GPR index.  Signed Q16.16 additive
    // LOD offset (clamped to +/-16 levels, NaN -> 0), matching the RTL
    // TextureUnit contract.
    const bool has_shader_bias = (i.imm18 & 0x20u) != 0;
    const uint32_t shader_bias_reg = i.imm18 & 31u;
    auto shader_bias_q16 = [](uint32_t bits) -> int64_t {
        const float x = as_float(bits);
        if (!(x == x)) return 0;
        double v = static_cast<double>(x);
        if (v > 16.0) v = 16.0;
        if (v < -16.0) v = -16.0;
        return static_cast<int64_t>(std::floor(v * 65536.0));
    };
    // Border-addressed coordinates must stay unclamped so linear/border taps
    // just outside [0,1] blend with the border color instead of pinning to
    // the edge texel.  Keep the Q16 value in two's complement int32 within a
    // small range (anything farther outside is wholly out of footprint).
    auto border_q16_bits = [](float x) -> uint32_t {
        if (!(x == x)) return 0u;
        if (std::isinf(x)) x = x > 0.0f ? 3.0f : -2.0f;
        if (x < -2.0f) x = -2.0f;
        if (x > 3.0f) x = 3.0f;
        return static_cast<uint32_t>(static_cast<int32_t>(
            std::floor(static_cast<double>(x) * 65536.0)));
    };
    auto q16_signed = [](uint32_t q, uint32_t mode) -> int64_t {
        if (mode == abi::TEXTURE_ADDRESS_BORDER)
            return static_cast<int64_t>(static_cast<int32_t>(q));
        return static_cast<int64_t>(q);
    };
    // Apply VkImageView component mapping in place to an RGBA result (words
    // are either F32 bit patterns or raw integer/signed texel values).
    auto apply_swizzle_words = [&](uint32_t v[4], bool is_int) {
        const uint32_t swz[4] = {abi::texture_swizzle_r(swizzle_word),
                                 abi::texture_swizzle_g(swizzle_word),
                                 abi::texture_swizzle_b(swizzle_word),
                                 abi::texture_swizzle_a(swizzle_word)};
        if (swz[0] == 0 && swz[1] == 0 && swz[2] == 0 && swz[3] == 0)
            return;
        uint32_t in[4] = {v[0], v[1], v[2], v[3]};
        for (int c = 0; c < 4; ++c) {
            const uint32_t code = swz[c];
            if (code == 0)
                v[c] = in[c];
            else if (code == 1)
                v[c] = 0u;
            else if (code == 2)
                v[c] = is_int ? 1u : as_bits(1.0f);
            else if (code >= 3 && code <= 6)
                v[c] = in[code - 3];
            else
                v[c] = in[c];
        }
    };
    if (abi::texture_format_is_vulkan_magic(format) || generic_id) {
        // Generic sampled-format path for the mandatory Vulkan 1.1 colour
        // format table.  The descriptor FORMAT word carries either the legacy
        // Vulkan-magic encoding or an additive bounded ID 128..166 (shared
        // with the emulator and RTL TMU); decoded texels are high-precision
        // float or raw integer values.
        const VkFormat vkfmt =
            generic_id
                ? generic_vkfmt
                : static_cast<VkFormat>(
                      abi::texture_format_vulkan_payload(format));
        const aurora::fmt::FormatDesc* fd = aurora::fmt::find_format(vkfmt);
        if (!fd || !fd->image_supported) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic sampled format " +
                             std::to_string(static_cast<int>(vkfmt)) +
                             " is not an implemented Vulkan colour format");
        }
        const bool g_arrayed = (flags & abi::TEXTURE_FLAG_ARRAYED) != 0;
        const bool g_cube = (flags & abi::TEXTURE_FLAG_CUBE) != 0;
        const bool g_volume = (flags & abi::TEXTURE_FLAG_VOLUME) != 0;
        const bool g_non_seamless =
            g_cube && !g_volume &&
            (flags & abi::TEXTURE_FLAG_CUBE_NON_SEAMLESS) != 0;
        const uint32_t g_wrap_w_raw =
            g_volume ? ((flags >> abi::TEXTURE_ADDRESS_W_SHIFT) &
                        abi::TEXTURE_ADDRESS_W_MASK)
                     : 0u;
        const bool g_w_mirror_clamp =
            g_volume && (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 &&
            g_wrap_w_raw == abi::TEXTURE_ADDRESS_MIRROR;
        const uint32_t g_wrap_w =
            g_w_mirror_clamp ? abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE
                             : g_wrap_w_raw;
        const bool g_integer = aurora::fmt::is_integer_format(vkfmt);
        const bool g_sint = aurora::fmt::is_sint_format(vkfmt);
        const uint32_t g_bpp = aurora::fmt::bytes_per_texel(vkfmt);
        const uint32_t g_mips = mip_count_raw <= 1 ? 1 : mip_count_raw;
        const uint32_t g_layer_raw = layer_count_raw;
        const bool g_layer_stride_ok =
            !layer_stride_mode ||
            (mip_stride != 0 && (g_arrayed || g_cube) && !g_volume);
        if (g_bpp == 0 || width == 0 || height == 0 || width > 4096 ||
            height > 4096 || row_pitch < width * g_bpp ||
            wrap_u > 4 || wrap_v > 4 || g_mips > abi::TEXTURE_MAX_MIPS ||
            (!layer_stride_mode && mip_stride != 0) || !g_layer_stride_ok ||
            (flags & abi::TEXTURE_FLAG_COMPARE) != 0 ||
            ((flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 && !g_w_mirror_clamp) ||
            (flags & abi::TEXTURE_FLAG_SRGB) != 0) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic format descriptor is invalid");
        }
        // Multisampled 2D layout: layer_count_raw carries the 4x/8x sample
        // count (non-arrayed descriptor), rowPitch is width*bpp*samples and
        // only single-mip unfiltered TLD fetches are legal.  Sample index is
        // passed in the TLD ra+7 operand slot.
        const bool g_ms_candidate = !g_arrayed && !g_cube && !g_volume &&
                                    (g_layer_raw == 4u || g_layer_raw == 8u);
        const bool g_ms = g_ms_candidate && g_mips == 1 && filter == 0 &&
                          row_pitch == width * g_bpp * g_layer_raw &&
                          (flags & abi::TEXTURE_FLAG_TRILINEAR) == 0;
        if (g_ms_candidate && !g_ms) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX multisampled descriptor requires one mip, "
                         "nearest filtering and rowPitch == width * bpp * "
                         "samples");
        }
        if (g_ms && op != aisa::tex::TLD) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX multisampled descriptors support TLD fetches "
                         "only");
        }
        if (generic_id && op == aisa::tex::TEX_CUBE) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic descriptors do not support TEX.CUBE");
        }
        if (generic_id && g_volume) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic volume descriptors are not supported");
        }
        if (g_volume) {
            if (g_arrayed || g_cube || g_layer_raw < 1 ||
                g_layer_raw > abi::TEXTURE_MAX_DEPTH)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX generic volume descriptor needs depth 1..256 "
                             "and no array/cube flags");
        } else if ((flags & (1u << 30)) != 0 ||
                   ((flags & abi::TEXTURE_FLAG_CUBE_NON_SEAMLESS) != 0 &&
                    !g_cube) ||
                   (g_cube && (flags & abi::TEXTURE_FLAG_VOLUME) != 0)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic W address mode / non-seamless cube flag "
                         "requires the volume/cube descriptor form");
        }
        if (g_cube) {
            if (width != height)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX cube faces must be square");
            if (g_arrayed) {
                if (g_layer_raw < 6 || g_layer_raw > 60 ||
                    (g_layer_raw % 6) != 0)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "TEX cube array layer count must be 6..60 "
                                 "multiple of 6");
            } else if (g_layer_raw != 6) {
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX single-cube descriptor layer count must be "
                             "6");
            }
        } else if (g_arrayed && !g_volume) {
            if (g_layer_raw < 1 || g_layer_raw > abi::TEXTURE_MAX_LAYERS)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX array layer count outside 1..256");
        } else if (!g_volume && !g_ms && g_layer_raw != 0) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX layer count must be 0 for non-arrayed");
        }
        // Bounded additive generic-format array/cube descriptors (IDs
        // 128..166): nearest filtering, single mip, nearest mipmapMode and
        // no anisotropy/trilinear/compare/min-max reduction.  The wider host
        // generic 2D path (including linear filtering and the packed mip
        // ladder) stays unchanged.
        if (generic_id && (g_arrayed || g_cube)) {
            const uint32_t aniso_code =
                (flags >> abi::TEXTURE_ANISO_SHIFT) &
                abi::TEXTURE_ANISO_MASK;
            if (mip_count_raw > 1 || any_linear ||
                (flags & (abi::TEXTURE_FLAG_TRILINEAR | abi::TEXTURE_FLAG_COMPARE |
                          (0x7u << abi::TEXTURE_REDUCTION_SHIFT))) != 0 ||
                aniso_code != 0) {
                return fault(
                    ctx, w, pc, FaultCode::IllegalInstruction, 0,
                    "TEX generic array/cube descriptors require nearest "
                    "single-mip filtering without anisotropy/trilinear/"
                    "compare/min-max reduction");
            }
            if ((base % g_bpp) != 0 || (row_pitch % g_bpp) != 0 ||
                (layer_stride_mode && (mip_stride % g_bpp) != 0)) {
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX generic array/cube base/rowPitch/layer "
                             "stride must be aligned to the texel size");
            }
        }
        if (g_integer &&
            (any_linear ||
             (flags & (abi::TEXTURE_FLAG_SRGB |
                       abi::TEXTURE_FLAG_TRILINEAR)) != 0)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic integer formats need nearest filtering "
                         "and no sRGB/trilinear sampling (TEX/TLD/TXL/"
                         "TEX.GRAD nearest-mip only)");
        }
        if (!g_integer && any_linear &&
            !aurora::fmt::has_linear_filter_feature(vkfmt)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX linear filtering is not supported for format " +
                             std::to_string(static_cast<int>(vkfmt)));
        }
        const uint32_t g_layer_count =
            g_volume ? 1u : ((g_cube || g_arrayed) ? g_layer_raw : 1u);
        const uint32_t g_depth = g_volume ? g_layer_raw : 1u;
        const uint32_t g_border_mode =
            (flags >> abi::TEXTURE_BORDER_SHIFT) &
            abi::TEXTURE_BORDER_MASK;
        const uint32_t g_reduction =
            (flags >> abi::TEXTURE_REDUCTION_SHIFT) &
            abi::TEXTURE_REDUCTION_MASK;
        const uint32_t g_min_frac = abi::texture_filter_min_frac(filter);
        const uint32_t g_max_frac = abi::texture_filter_max_frac(filter);
        const uint32_t g_min_lod =
            (((flags >> abi::TEXTURE_MIN_LOD_SHIFT) &
              abi::TEXTURE_LOD_CLAMP_MASK)
             << 8) |
            g_min_frac;
        const uint32_t g_max_lod =
            (((flags >> abi::TEXTURE_MAX_LOD_SHIFT) &
              abi::TEXTURE_LOD_CLAMP_MASK)
             << 8) |
            g_max_frac;
        if (g_border_mode > 2 || g_reduction > 2 || g_min_lod > g_max_lod)
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX generic descriptor flags are invalid");
        auto g_lw = [&](uint32_t l) { return std::max(1u, width >> l); };
        auto g_lh = [&](uint32_t l) { return std::max(1u, height >> l); };
        auto g_ld = [&](uint32_t l) {
            return g_volume ? std::max(1u, g_depth >> l) : 1u;
        };
        auto g_pitch = [&](uint32_t l) {
            return l == 0 ? row_pitch : g_lw(l) * g_bpp;
        };
        auto g_level_size = [&](uint32_t l) -> uint64_t {
            return static_cast<uint64_t>(g_pitch(l)) * g_lh(l) * g_ld(l);
        };
        auto g_mip_off = [&](uint32_t l) -> uint64_t {
            uint64_t off = 0;
            for (uint32_t i = 0; i < l; ++i) off += g_level_size(i);
            return off;
        };
        const uint64_t g_layer_stride =
            layer_stride_mode ? static_cast<uint64_t>(mip_stride)
                              : g_mip_off(g_mips);
        const uint32_t g_ms_samples = g_ms ? g_layer_raw : 1u;
        uint32_t g_cur_sample = 0;
        auto g_addr = [&](uint32_t l, uint32_t x, uint32_t y, uint32_t z,
                          uint32_t layer) -> uint64_t {
            const uint64_t xoff =
                g_ms ? (static_cast<uint64_t>(x) * g_ms_samples +
                        g_cur_sample) * g_bpp
                     : static_cast<uint64_t>(x) * g_bpp;
            return base + static_cast<uint64_t>(layer) * g_layer_stride +
                   g_mip_off(l) +
                   static_cast<uint64_t>(z) * g_pitch(l) * g_lh(l) +
                   static_cast<uint64_t>(y) * g_pitch(l) + xoff;
        };
        auto floor_div64 = [](int64_t a, int64_t b) -> int64_t {
            int64_t q = a / b;
            const int64_t r = a % b;
            if (r != 0 && ((r < 0) != (b < 0))) --q;
            return q;
        };
        auto q16c = [](float x, uint32_t mode) -> uint32_t {
            if (std::isnan(x)) return 0;
            if (mode == abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE) {
                const double a = std::fabs(static_cast<double>(x));
                if (a <= 0.0) return 0;
                if (!(a < 1.0)) return 1u << 16;
                return static_cast<uint32_t>(std::floor(a * 65536.0));
            }
            if (std::isinf(x)) return 0;
            if (mode == abi::TEXTURE_ADDRESS_REPEAT) {
                const double f = static_cast<double>(x) -
                                 std::floor(static_cast<double>(x));
                return static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
            }
            if (mode == abi::TEXTURE_ADDRESS_MIRROR) {
                const double f = static_cast<double>(x) -
                                 std::floor(static_cast<double>(x));
                const uint32_t frac =
                    static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
                const int64_t period = static_cast<int64_t>(
                    std::floor(static_cast<double>(x)));
                return (period & 1) ? 65536u - frac : frac;
            }
            if (x <= 0.0f) return 0;
            if (x >= 1.0f) return 1u << 16;
            return static_cast<uint32_t>(
                std::floor(static_cast<double>(x) * 65536.0));
        };
        auto out01 = [](float x) {
            return std::isnan(x) || std::isinf(x) || x < 0.0f || x > 1.0f;
        };
        auto deriv_mag_g = [](uint32_t bits) -> uint32_t {
            const uint32_t exp = (bits >> 23) & 0xffu;
            const uint32_t frac = bits & 0x007fffffu;
            if (exp == 0xffu) return frac == 0 ? 0x400000u : 0u;
            uint64_t mant = exp == 0 ? frac : (frac | 0x00800000u);
            const int shift = exp == 0 ? -133 : static_cast<int>(exp) - 134;
            uint64_t val = shift >= 0 ? (mant << shift) : (mant >> -shift);
            return static_cast<uint32_t>(std::min<uint64_t>(val, 0x400000u));
        };
        auto lod_from_rho_g = [](uint64_t rho) -> int64_t {
            return abi::texture_lod_from_rho_q16(rho);
        };
        auto clamp_idx = [](int64_t i, uint32_t n) -> uint32_t {
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = n - 1;
            return static_cast<uint32_t>(i);
        };
        auto tap_idx = [&](int64_t i, uint32_t n, uint32_t mode) -> uint32_t {
            if (mode == abi::TEXTURE_ADDRESS_REPEAT) {
                i %= static_cast<int64_t>(n);
                if (i < 0) i += n;
                return static_cast<uint32_t>(i);
            }
            return clamp_idx(i, n);
        };
        auto read_bytes = [&](uint32_t l, uint32_t x, uint32_t y, uint32_t z,
                              uint32_t layer, uint32_t lane, uint8_t* out) {
            std::string err;
            if (!ctx.memory->read(g_addr(l, x, y, z, layer), out, g_bpp,
                                  &err)) {
                fault(ctx, w, pc, FaultCode::PageFault, lane,
                      "TEX texel read: " + err);
                return false;
            }
            return true;
        };
        auto tap_f32 = [&](uint32_t l, uint32_t x, uint32_t y, uint32_t z,
                           uint32_t layer, uint32_t lane,
                           float out[4]) -> bool {
            uint8_t raw[16] = {0};
            if (!read_bytes(l, x, y, z, layer, lane, raw)) return false;
            aurora::fmt::decode_f32(vkfmt, raw, out);
            return true;
        };
        auto tap_i64 = [&](uint32_t l, uint32_t x, uint32_t y, uint32_t z,
                           uint32_t layer, uint32_t lane,
                           uint32_t outu[4], int32_t outs[4]) -> bool {
            uint8_t raw[16] = {0};
            if (!read_bytes(l, x, y, z, layer, lane, raw)) return false;
            aurora::fmt::decode_u32(vkfmt, raw, outu);
            aurora::fmt::decode_s32(vkfmt, raw, outs);
            return true;
        };
        // Sample one level with Q16.16 normalized coordinates.  Returns
        // component-wise float values through `out` (or raw integer values in
        // `ou`/`os` when g_integer).
        auto sample_level_f32 = [&](uint32_t l, uint32_t qu, uint32_t qv,
                                    uint32_t qw, uint32_t layer,
                                    uint32_t cube_face, uint32_t lane,
                                    bool linear,
                                    std::array<float, 4>& out) -> bool {
            const uint32_t lw = g_lw(l);
            const uint32_t lh = g_lh(l);
            const uint32_t ld = g_ld(l);
            const uint32_t cube_base = layer - cube_face;
            const int64_t sx = q16_signed(qu, wrap_u) * lw;
            const int64_t sy = q16_signed(qv, wrap_v) * lh;
            const int64_t sz = g_volume ? q16_signed(qw, g_wrap_w) * ld
                                        : static_cast<int64_t>(qw) * ld;
            auto idx_x = [&](int64_t i, uint32_t* ox, uint32_t* ol) -> bool {
                if (g_cube) {
                    const auto ct = abi::texture_cube_seamless_tap(
                        cube_face, i, 0, lw);
                    *ox = ct.x;
                    (void)ct;
                    // The y component must be mapped together below.
                    return true;
                }
                *ox = clamp_idx(i, lw);
                *ol = layer;
                return true;
            };
            (void)idx_x;
            if (!linear) {
                const int64_t rx = sx >> 16;
                const int64_t ry = sy >> 16;
                const int64_t rz = sz >> 16;
                const bool nearest_border =
                    (!g_cube || g_non_seamless) &&
                    ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                      (rx < 0 || static_cast<uint64_t>(rx) >= lw)) ||
                     (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                      (ry < 0 || static_cast<uint64_t>(ry) >= lh)) ||
                     (g_volume &&
                      g_wrap_w == abi::TEXTURE_ADDRESS_BORDER &&
                      (rz < 0 || static_cast<uint64_t>(rz) >= ld)));
                if (nearest_border) {
                    for (int c = 0; c < 4; ++c)
                        out[c] = (g_border_mode == 2 ||
                                  (c == 3 && g_border_mode == 1))
                                     ? 1.0f
                                     : 0.0f;
                    return true;
                }
                uint32_t x = 0, y = 0, tl = layer;
                if (g_cube && !g_non_seamless) {
                    const auto ct = abi::texture_cube_seamless_tap(
                        cube_face, rx, ry, lw);
                    x = ct.x;
                    y = ct.y;
                    tl = cube_base + ct.face;
                } else if (g_cube) {
                    x = tap_idx(rx, lw, wrap_u);
                    y = tap_idx(ry, lh, wrap_v);
                    tl = layer;
                } else {
                    x = clamp_idx(rx, lw);
                    y = clamp_idx(ry, lh);
                }
                uint32_t z = g_volume ? clamp_idx(rz, ld) : 0;
                float f[4];
                if (g_integer) {
                    uint32_t u[4];
                    int32_t s[4];
                    if (!tap_i64(l, x, y, z, tl, lane, u, s)) return false;
                    if (g_sint) {
                        for (int c = 0; c < 4; ++c)
                            out[c] = static_cast<float>(s[c]);
                    } else {
                        for (int c = 0; c < 4; ++c)
                            out[c] = static_cast<float>(u[c]);
                    }
                    return true;
                }
                if (!tap_f32(l, x, y, z, tl, lane, f)) return false;
                for (int c = 0; c < 4; ++c) out[c] = f[c];
                return true;
            }
            // Linear filtering: enumerate the 2/4/8 bilinear/trilinear taps.
            const int64_t fx = sx - 32768;
            const int64_t fy = sy - 32768;
            const int64_t fz = sz - 32768;
            const int64_t x0 = floor_div64(fx, 65536);
            const int64_t y0 = floor_div64(fy, 65536);
            const int64_t z0 = floor_div64(fz, 65536);
            const uint32_t tx = static_cast<uint32_t>(fx) & 0xffffu;
            const uint32_t ty = static_cast<uint32_t>(fy) & 0xffffu;
            const uint32_t tz = static_cast<uint32_t>(fz) & 0xffffu;
            const bool z_linear = g_volume;
            const int ztaps = z_linear ? 2 : 1;
            const int64_t zs[2] = {z0, z0 + 1};
            std::array<float, 4> acc{0, 0, 0, 0};
            bool have = false;
            std::array<float, 4> minv{}, maxv{};
            double wsum = 0.0;
            for (int kz = 0; kz < ztaps; ++kz) {
                const double wz = z_linear
                                      ? (kz == 0 ? (65536.0 - tz) / 65536.0
                                                 : tz / 65536.0)
                                      : 1.0;
                if (wz == 0.0) continue;
                const uint32_t iz =
                    g_volume ? tap_idx(zs[kz], ld, g_wrap_w) : 0;
                for (int ky = 0; ky < 2; ++ky) {
                    const double wy =
                        ky == 0 ? (65536.0 - ty) / 65536.0 : ty / 65536.0;
                    if (wy == 0.0) continue;
                    for (int kx = 0; kx < 2; ++kx) {
                        const double wx =
                            kx == 0 ? (65536.0 - tx) / 65536.0 : tx / 65536.0;
                        if (wx == 0.0) continue;
                        const int64_t qx = x0 + kx;
                        const int64_t qy = y0 + ky;
                        bool border_oob = false;
                        uint32_t x = 0, y = 0, tl = layer;
                        if (g_cube && !g_non_seamless) {
                            const auto ct = abi::texture_cube_seamless_tap(
                                cube_face, qx, qy, lw);
                            x = ct.x;
                            y = ct.y;
                            tl = cube_base + ct.face;
                        } else {
                            border_oob =
                                ((!g_cube || g_non_seamless) &&
                                 ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                                   (qx < 0 ||
                                    static_cast<uint64_t>(qx) >= lw)) ||
                                  (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                                   (qy < 0 ||
                                    static_cast<uint64_t>(qy) >= lh)))) ||
                                (g_volume &&
                                 g_wrap_w == abi::TEXTURE_ADDRESS_BORDER &&
                                 (static_cast<int64_t>(zs[kz]) < 0 ||
                                  static_cast<int64_t>(zs[kz]) >=
                                      static_cast<int64_t>(ld)));
                            x = tap_idx(qx, lw, wrap_u);
                            y = tap_idx(qy, lh, wrap_v);
                        }
                        if (g_volume &&
                            g_wrap_w == abi::TEXTURE_ADDRESS_BORDER &&
                            (static_cast<int64_t>(zs[kz]) < 0 ||
                             zs[kz] >= ld))
                            border_oob = true;
                        float f[4];
                        if (border_oob) {
                            for (int c = 0; c < 4; ++c)
                                f[c] = (g_border_mode == 2 ||
                                        (c == 3 && g_border_mode == 1))
                                           ? 1.0f
                                           : 0.0f;
                        } else if (!tap_f32(l, x, y, iz, tl, lane, f)) {
                            return false;
                        }
                        if (g_reduction == 1 || g_reduction == 2) {
                            if (!have) {
                                for (int c = 0; c < 4; ++c)
                                    minv[c] = maxv[c] = f[c];
                                have = true;
                            } else {
                                for (int c = 0; c < 4; ++c) {
                                    minv[c] = std::min(minv[c], f[c]);
                                    maxv[c] = std::max(maxv[c], f[c]);
                                }
                            }
                        } else {
                            const double w = wx * wy * wz;
                            for (int c = 0; c < 4; ++c)
                                acc[c] = static_cast<float>(
                                    acc[c] + f[c] * static_cast<float>(w));
                            wsum += w;
                        }
                    }
                }
            }
            (void)wsum;
            if (g_reduction == 1)
                out = minv;
            else if (g_reduction == 2)
                out = maxv;
            else
                out = acc;
            return true;
        };
        auto sample_level_int = [&](uint32_t l, uint32_t qu, uint32_t qv,
                                    uint32_t qw, uint32_t layer,
                                    uint32_t cube_face, uint32_t lane,
                                    uint32_t outu[4],
                                    int32_t outs[4]) -> bool {
            const uint32_t lw = g_lw(l);
            const uint32_t lh = g_lh(l);
            const uint32_t ld = g_ld(l);
            const int64_t rx = (q16_signed(qu, wrap_u) * lw) >> 16;
            const int64_t ry = (q16_signed(qv, wrap_v) * lh) >> 16;
            const int64_t rz = (g_volume ? q16_signed(qw, g_wrap_w) * ld
                                         : static_cast<int64_t>(qw) * ld) >>
                               16;
            if ((!g_cube || g_non_seamless) &&
                ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                  (rx < 0 || static_cast<uint64_t>(rx) >= lw)) ||
                 (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                  (ry < 0 || static_cast<uint64_t>(ry) >= lh)) ||
                 (g_volume && g_wrap_w == abi::TEXTURE_ADDRESS_BORDER &&
                  (rz < 0 || static_cast<uint64_t>(rz) >= ld)))) {
                for (int c = 0; c < 4; ++c) {
                    outu[c] = g_border_mode == 2 ? 1u
                              : (c == 3 && g_border_mode == 1) ? 1u
                                                               : 0u;
                    outs[c] = static_cast<int32_t>(outu[c]);
                }
                return true;
            }
            uint32_t x = 0, y = 0, tl = layer;
            if (g_cube && !g_non_seamless) {
                const auto ct = abi::texture_cube_seamless_tap(
                    cube_face, rx, ry, lw);
                x = ct.x;
                y = ct.y;
                tl = layer - cube_face + ct.face;
            } else if (g_cube) {
                x = tap_idx(rx, lw, wrap_u);
                y = tap_idx(ry, lh, wrap_v);
                tl = layer;
            } else {
                x = clamp_idx(rx, lw);
                y = clamp_idx(ry, lh);
            }
            const uint32_t z = g_volume ? clamp_idx(rz, ld) : 0;
            return tap_i64(l, x, y, z, tl, layer, outu, outs);
        };
        auto border_val = [&](int ch) -> float {
            if (g_border_mode == 2) return 1.0f;
            if (ch == 3 && g_border_mode == 1) return 1.0f;
            return 0.0f;
        };
        auto border_int = [&](int ch) -> uint32_t {
            if (g_border_mode == 2) return 1u;
            if (ch == 3 && g_border_mode == 1) return 1u;
            return 0u;
        };
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            uint32_t layer = 0;
            uint32_t out_words[4] = {0, 0, 0, 0};
            bool tld_border = false;
            g_cur_sample = 0;
            if (op == aisa::tex::TLD) {
                int32_t x = 0, y = 0;
                uint32_t z = 0;
                int32_t lod = 0;
                if (has_shader_bias)
                    lod = static_cast<int32_t>(
                        w.r[shader_bias_reg][lane]);
                if (lod < 0 || static_cast<uint32_t>(lod) >= g_mips)
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TLD lod " + std::to_string(lod) +
                                     " outside 0.." +
                                     std::to_string(g_mips - 1));
                const uint32_t lw = g_lw(static_cast<uint32_t>(lod));
                const uint32_t lh = g_lh(static_cast<uint32_t>(lod));
                const uint32_t ld = g_ld(static_cast<uint32_t>(lod));
                if (g_cube) {
                    const int32_t tap = static_cast<int32_t>(
                        w.r[(i.ra + 2) & 31][lane]);
                    if (tap == 4) {
                        // Bounded cube/cube-array integer texel fetch:
                        // ra+0/1 signed (u,v), ra+6 signed flattened face/
                        // layer selector.
                        const int32_t li = static_cast<int32_t>(
                            w.r[(i.ra + 6) & 31][lane]);
                        if (li < 0 ||
                            static_cast<uint32_t>(li) >= g_layer_count) {
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane,
                                         "TLD cube layer outside cube/array");
                        }
                        x = static_cast<int32_t>(w.r[i.ra][lane]);
                        y = static_cast<int32_t>(w.r[(i.ra + 1) & 31][lane]);
                        if (x < 0 || y < 0 ||
                            static_cast<uint32_t>(x) >= lw ||
                            static_cast<uint32_t>(y) >= lh) {
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane, "TLD texel outside image");
                        }
                        layer = static_cast<uint32_t>(li);
                    } else {
                        if (tap < 0 || tap > 3) {
                            return fault(ctx, w, pc,
                                         FaultCode::IllegalInstruction, lane,
                                         "cube TLD tap selector outside 0..4 "
                                         "(4 = integer texel fetch)");
                        }
                        const uint32_t u_bits = w.r[i.ra][lane];
                        const uint32_t v_bits = w.r[(i.ra + 1) & 31][lane];
                        const uint32_t z_bits = w.r[(i.ra + 6) & 31][lane];
                        abi::TextureCubeCoord cc{};
                        if (!abi::texture_cube_map(u_bits, v_bits, z_bits,
                                                   &cc)) {
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane, "cube direction is zero/NaN");
                        }
                        uint32_t cube_base = 0;
                        if (g_arrayed) {
                            const int32_t ci = static_cast<int32_t>(
                                w.r[(i.ra + 7) & 31][lane]);
                            const uint32_t cube_count =
                                g_layer_count / abi::TEXTURE_CUBE_FACES;
                            if (ci < 0 ||
                                static_cast<uint32_t>(ci) >= cube_count) {
                                return fault(ctx, w, pc, FaultCode::PageFault,
                                             lane,
                                             "TLD cube array index outside "
                                             "array");
                            }
                            cube_base = static_cast<uint32_t>(ci) *
                                        abi::TEXTURE_CUBE_FACES;
                        }
                        abi::TextureCubeTap ct;
                        if (g_non_seamless) {
                            ct = abi::texture_cube_gather_tap_face(
                                cc.face, cc.s_q16, cc.t_q16, lw,
                                static_cast<uint32_t>(tap), wrap_u, wrap_v,
                                &tld_border);
                        } else {
                            ct = abi::texture_cube_gather_tap(
                                cc.face, cc.s_q16, cc.t_q16, lw,
                                static_cast<uint32_t>(tap));
                        }
                        x = static_cast<int32_t>(ct.x);
                        y = static_cast<int32_t>(ct.y);
                        layer = cube_base + ct.face;
                    }
                } else {
                    x = static_cast<int32_t>(w.r[i.ra][lane]);
                    y = static_cast<int32_t>(w.r[(i.ra + 1) & 31][lane]);
                    if (g_volume) {
                        const int32_t zz =
                            static_cast<int32_t>(w.r[(i.ra + 7) & 31][lane]);
                        if (zz < 0 || static_cast<uint32_t>(zz) >= ld) {
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane, "TLD z outside volume depth");
                        }
                        z = static_cast<uint32_t>(zz);
                    } else if (g_arrayed) {
                        const int32_t ll = static_cast<int32_t>(
                            w.r[(i.ra + 7) & 31][lane]);
                        if (ll < 0 ||
                            static_cast<uint32_t>(ll) >= g_layer_count) {
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane, "TLD layer outside array");
                        }
                        layer = static_cast<uint32_t>(ll);
                    } else if (g_ms) {
                        const int32_t ms = static_cast<int32_t>(
                            w.r[(i.ra + 7) & 31][lane]);
                        if (ms < 0 ||
                            static_cast<uint32_t>(ms) >= g_ms_samples) {
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane,
                                         "TLD sample index outside "
                                         "multisampled image");
                        }
                        g_cur_sample = static_cast<uint32_t>(ms);
                    }
                    if (x < 0 || y < 0 ||
                        static_cast<uint32_t>(x) >= lw ||
                        static_cast<uint32_t>(y) >= lh) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "TLD texel outside image");
                    }
                }
                uint32_t u[4];
                int32_t s[4];
                if (tld_border) {
                    for (int c = 0; c < 4; ++c)
                        out_words[c] = g_integer
                                           ? border_int(c)
                                           : as_bits(border_val(c));
                } else {
                    if (!tap_i64(static_cast<uint32_t>(lod),
                                 static_cast<uint32_t>(x),
                                 static_cast<uint32_t>(y), z, layer, lane,
                                 u, s))
                        return false;
                    if (g_integer) {
                        for (int c = 0; c < 4; ++c)
                            out_words[c] = g_sint
                                               ? static_cast<uint32_t>(s[c])
                                               : u[c];
                    } else {
                        float f[4];
                        if (!tap_f32(static_cast<uint32_t>(lod),
                                     static_cast<uint32_t>(x),
                                     static_cast<uint32_t>(y), z, layer,
                                     lane, f))
                            return false;
                        for (int c = 0; c < 4; ++c)
                            out_words[c] = as_bits(f[c]);
                    }
                }
                apply_swizzle_words(out_words, g_integer);
                for (int c = 0; c < 4; ++c)
                    w.r[(i.rd + c) & 31][lane] = out_words[c];
                continue;
            }
            const uint32_t raw_u = w.r[i.ra][lane];
            const uint32_t raw_v = w.r[(i.ra + 1) & 31][lane];
            const uint32_t raw_z = w.r[(i.ra + 6) & 31][lane];
            const uint32_t raw_w =
                g_volume ? w.r[(i.ra + 7) & 31][lane] : 0u;
            abi::TextureCubeCoord cube_coord{};
            uint32_t cube_face = 0;
            if (g_cube) {
                if (!abi::texture_cube_map(raw_u, raw_v, raw_z,
                                           &cube_coord)) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "cube direction is zero/NaN");
                }
                if (g_arrayed) {
                    uint32_t cube_index = 0;
                    const uint32_t bits = w.r[(i.ra + 7) & 31][lane];
                    const uint32_t cube_count =
                        g_layer_count / abi::TEXTURE_CUBE_FACES;
                    if (!abi::texture_layer_from_f32(bits, cube_count,
                                                     &cube_index)) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "cube array index outside range");
                    }
                    layer = cube_coord.face +
                            cube_index * abi::TEXTURE_CUBE_FACES;
                } else {
                    layer = cube_coord.face;
                }
                cube_face = layer % abi::TEXTURE_CUBE_FACES;
            } else if (g_arrayed) {
                const uint32_t bits = w.r[(i.ra + 7) & 31][lane];
                if (!abi::texture_layer_from_f32(bits, g_layer_count,
                                                 &layer)) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TEX array layer coordinate outside range");
                }
            }
            const float fu = as_float(raw_u);
            const float fv = as_float(raw_v);
            const float fw = as_float(raw_w);
            const uint32_t qu =
                g_cube ? cube_coord.s_q16
                       : (wrap_u == abi::TEXTURE_ADDRESS_BORDER
                              ? border_q16_bits(fu)
                              : q16c(fu, wrap_u));
            const uint32_t qv =
                g_cube ? cube_coord.t_q16
                       : (wrap_v == abi::TEXTURE_ADDRESS_BORDER
                              ? border_q16_bits(fv)
                              : q16c(fv, wrap_v));
            const uint32_t qw =
                g_volume ? (g_wrap_w == abi::TEXTURE_ADDRESS_BORDER
                                ? border_q16_bits(fw)
                                : q16c(fw, g_wrap_w))
                         : 0u;
            if (g_integer) {
                const uint32_t mip = 0;
                uint32_t u[4];
                int32_t s[4];
                if (!sample_level_int(mip, qu, qv, qw, layer, cube_face,
                                      lane, u, s))
                    return false;
                for (int c = 0; c < 4; ++c)
                    out_words[c] = g_sint ? static_cast<uint32_t>(s[c]) : u[c];
                apply_swizzle_words(out_words, true);
                for (int c = 0; c < 4; ++c)
                    w.r[(i.rd + c) & 31][lane] = out_words[c];
                continue;
            }
            const int8_t bias_q44 = static_cast<int8_t>(
                (flags >> abi::TEXTURE_LOD_BIAS_SHIFT) & 0xff);
            int64_t lq = 0;
            bool magnify = true;
            if (grad_op) {
                const uint64_t da = std::min<uint64_t>(
                    static_cast<uint64_t>(
                        deriv_mag_g(w.r[(i.ra + 2) & 31][lane])) *
                        width,
                    0xffffffffull);
                const uint64_t db = std::min<uint64_t>(
                    static_cast<uint64_t>(
                        deriv_mag_g(w.r[(i.ra + 3) & 31][lane])) *
                        height,
                    0xffffffffull);
                const uint64_t dc = std::min<uint64_t>(
                    static_cast<uint64_t>(
                        deriv_mag_g(w.r[(i.ra + 4) & 31][lane])) *
                        width,
                    0xffffffffull);
                const uint64_t dd = std::min<uint64_t>(
                    static_cast<uint64_t>(
                        deriv_mag_g(w.r[(i.ra + 5) & 31][lane])) *
                        height,
                    0xffffffffull);
                uint64_t rho =
                    std::max(std::max(da, db), std::max(dc, dd));
                if (g_volume) {
                    const uint64_t de = std::min<uint64_t>(
                        static_cast<uint64_t>(
                            deriv_mag_g(w.r[i.rc & 31][lane])) *
                            g_depth,
                        0xffffffffull);
                    const uint64_t df = std::min<uint64_t>(
                        static_cast<uint64_t>(
                            deriv_mag_g(w.r[(i.rc + 1) & 31][lane])) *
                            g_depth,
                        0xffffffffull);
                    rho = std::max(rho, std::max(de, df));
                }
                lq = lod_from_rho_g(rho);
                magnify = rho <= (1ull << 16);
            } else if (op == aisa::tex::TXL) {
                float lodf = as_float(w.r[(i.ra + 2) & 31][lane]);
                if (!std::isfinite(lodf)) lodf = 0.0f;
                magnify = lodf <= 0.0f;
                lodf = std::min(std::max(lodf, 0.0f), 32.0f);
                lq = static_cast<int64_t>(std::floor(lodf * 65536.0f));
            }
            const bool eff_linear = magnify ? mag_linear : min_linear;
            if (has_shader_bias)
                lq += shader_bias_q16(w.r[shader_bias_reg][lane]);
            lq += static_cast<int64_t>(bias_q44) * 4096;
            {
                const uint64_t max_lod_q16 =
                    static_cast<uint64_t>(g_mips - 1) << 16;
                const uint64_t lo_u =
                    std::min<uint64_t>(
                        static_cast<uint64_t>(g_min_lod) << 8,
                        max_lod_q16);
                const uint64_t hi_u =
                    std::min<uint64_t>(
                        static_cast<uint64_t>(g_max_lod) << 8,
                        max_lod_q16);
                const int64_t lo = static_cast<int64_t>(lo_u);
                const int64_t hi = static_cast<int64_t>(hi_u);
                lq = std::min(std::max(lq, std::min(lo, hi)), hi);
            }
            const bool trilinear =
                (flags & abi::TEXTURE_FLAG_TRILINEAR) != 0 && g_mips > 1;
            std::array<float, 4> c{0, 0, 0, 0};
            if (trilinear) {
                const uint32_t a = static_cast<uint32_t>(lq >> 16);
                uint32_t wgt = static_cast<uint32_t>(lq & 0xffff);
                const uint32_t b = std::min(a + 1, g_mips - 1);
                if (a == b) wgt = 0;
                std::array<float, 4> ca{}, cb{};
                if (!sample_level_f32(a, qu, qv, qw, layer, cube_face, lane,
                                      eff_linear, ca) ||
                    !sample_level_f32(b, qu, qv, qw, layer, cube_face, lane,
                                      eff_linear, cb))
                    return false;
                if (g_reduction == 1 || g_reduction == 2) {
                    for (int c2 = 0; c2 < 4; ++c2)
                        c[c2] = g_reduction == 1 ? std::min(ca[c2], cb[c2])
                                                  : std::max(ca[c2], cb[c2]);
                } else {
                    for (int c2 = 0; c2 < 4; ++c2)
                        c[c2] = static_cast<float>(
                            ca[c2] * (65536.0 - wgt) / 65536.0 +
                            cb[c2] * wgt / 65536.0);
                }
            } else {
                const uint32_t mip = std::min<uint32_t>(
                    static_cast<uint32_t>((lq + 0x8000) >> 16), g_mips - 1);
                if (!sample_level_f32(mip, qu, qv, qw, layer, cube_face, lane,
                                      eff_linear, c))
                    return false;
            }
            for (int n = 0; n < 4; ++n) out_words[n] = as_bits(c[n]);
            apply_swizzle_words(out_words, false);
            for (int n = 0; n < 4; ++n)
                w.r[(i.rd + n) & 31][lane] = out_words[n];
        }
        return true;
    }
    if (ycbcr::texture_is_ycbcr_format(format)) {
        // Bounded core Vulkan 1.1 multi-planar and single-plane packed 4:2:2
        // Y'CbCr sampling with the shared fixed-point conversion contract.
        // Validation is strict and any deviation faults code 1 loudly
        // instead of falling back to a single-plane RGBA interpretation.
        if ((op != aisa::tex::TEX && op != aisa::tex::TXL &&
             op != aisa::tex::TEX_GRAD)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "YCbCr descriptors support TEX/TXL/TEX.GRAD only "
                         "(no TLD/TEX.CUBE)");
        }
        const bool ycbcr_xsub = ycbcr::texture_ycbcr_x_subsampled(format);
        const bool ycbcr_ysub = ycbcr::texture_ycbcr_y_subsampled(format);
        const bool ycbcr_packed = ycbcr::texture_ycbcr_is_packed422(format);
        const bool ycbcr_3plane =
            !ycbcr_packed && ycbcr::texture_ycbcr_is_3plane(format);
        const uint32_t ybits = ycbcr::texture_ycbcr_bits(format);
        const uint32_t ybps = ycbcr::texture_ycbcr_bytes_per_sample(format);
        const uint32_t yshift = ycbcr::texture_ycbcr_word_shift(format);
        const uint32_t ymask = ycbcr::texture_ycbcr_sample_mask(format);
        const uint32_t packed_block_bytes =
            ycbcr_packed ? ycbcr::texture_ycbcr_packed422_block_bytes(format)
                         : 0u;
        const uint32_t ymodel =
            (mip_stride >> ycbcr::TEXTURE_YCBCR_MODEL_SHIFT) &
            ycbcr::TEXTURE_YCBCR_MODEL_MASK;
        const bool model_ok =
            ymodel <= ycbcr::TEXTURE_YCBCR_MODEL_YCBCR_2020;
        const uint32_t swz_r = ycbcr::texture_ycbcr_swizzle(
            mip_stride, ycbcr::TEXTURE_YCBCR_SWIZZLE_R_SHIFT);
        const uint32_t swz_g = ycbcr::texture_ycbcr_swizzle(
            mip_stride, ycbcr::TEXTURE_YCBCR_SWIZZLE_G_SHIFT);
        const uint32_t swz_b = ycbcr::texture_ycbcr_swizzle(
            mip_stride, ycbcr::TEXTURE_YCBCR_SWIZZLE_B_SHIFT);
        const uint32_t swz_a = ycbcr::texture_ycbcr_swizzle(
            mip_stride, ycbcr::TEXTURE_YCBCR_SWIZZLE_A_SHIFT);
        const bool swizzle_ok =
            swz_r <= ycbcr::TEXTURE_SWIZZLE_A &&
            swz_g <= ycbcr::TEXTURE_SWIZZLE_A &&
            swz_b <= ycbcr::TEXTURE_SWIZZLE_A &&
            swz_a <= ycbcr::TEXTURE_SWIZZLE_A;
        const bool ycbcr_arrayed =
            (flags & abi::TEXTURE_FLAG_ARRAYED) != 0;
        const bool ycbcr_layers_ok =
            ycbcr_arrayed
                ? (layer_count_raw >= 1 &&
                   layer_count_raw <= abi::TEXTURE_MAX_LAYERS)
                : layer_count_raw == 0;
        if (width == 0 || height == 0 || width > 4096 || height > 4096 ||
            (ycbcr_xsub && (width & 1u) != 0) ||
            (ycbcr_ysub && (height & 1u) != 0) ||
            row_pitch != ycbcr::texture_ycbcr_luma_row_pitch(format, width) ||
            wrap_u > 0 || wrap_v > 0 ||
            (flags & ~abi::TEXTURE_FLAG_ARRAYED) != 0 ||
            (mip_count_word & 0xffffu) != 1u || !ycbcr_layers_ok ||
            (mip_stride & ~ycbcr::TEXTURE_YCBCR_CONFIG_VALID) != 0 ||
            !model_ok || !swizzle_ok || (base & 63u) != 0) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "YCbCr TEX descriptor is invalid (2D extent with "
                         "subsampling-aligned dimensions, rowPitch==width*"
                         "bytes_per_sample, CLAMP, no flags except ARRAYED, "
                         "one mip, valid layer count, valid "
                         "model/range/offset/filter/swizzle config, 64-byte "
                         "aligned base)");
        }
        const uint64_t ycbcr_layer_stride =
            (ycbcr::texture_ycbcr_image_bytes(format, width, height,
                                              row_pitch) +
             63ull) &
            ~63ull;
        const uint32_t chroma_w = ycbcr::texture_ycbcr_chroma_width(format, width);
        const uint32_t chroma_h =
            ycbcr::texture_ycbcr_chroma_height(format, height);
        const uint32_t chroma_pitch =
            ycbcr::texture_ycbcr_chroma_row_pitch(format, width);
        const bool x_cosited =
            (mip_stride & ycbcr::TEXTURE_YCBCR_FLAG_X_COSITED) != 0;
        const bool y_cosited =
            (mip_stride & ycbcr::TEXTURE_YCBCR_FLAG_Y_COSITED) != 0;
        const bool chroma_linear =
            (mip_stride & ycbcr::TEXTURE_YCBCR_FLAG_CHROMA_LINEAR) != 0;
        const bool luma_linear = any_linear;
        auto q16_clamp = [ybits](uint32_t bits) -> uint32_t {
            const float x = as_float(bits);
            if (std::isnan(x) || x <= 0.0f) return 0u;
            if (x >= 1.0f) return 65536u;
            const double v = static_cast<double>(x) * 65536.0;
            if (ybits == 8u)
                return static_cast<uint32_t>(std::floor(v));
            const double r = std::floor(v + 0.5);
            return static_cast<uint32_t>(r > 65536.0 ? 65536.0 : r);
        };
        auto clamp_idx = [](int64_t i, uint32_t n) -> uint32_t {
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = n - 1;
            return static_cast<uint32_t>(i);
        };
        auto decode_sample = [&](const uint8_t* p) -> uint32_t {
            uint32_t word = p[0];
            if (ybps == 2) word |= static_cast<uint32_t>(p[1]) << 8;
            return (word >> yshift) & ymask;
        };
        // Return a Q16.16 fixed raw sample.  8-bit keeps the pinned
        // round-to-integer contract (rounded raw << 16); 10/12/16-bit retain
        // 16 fractional raw bits so filtering stays within the Vulkan
        // normalized-domain interpolation tolerance.
        auto bilin = [ybits](uint32_t a00, uint32_t a10, uint32_t a01,
                             uint32_t a11, uint32_t tx, uint32_t ty)
            -> uint32_t {
            const uint64_t invx = 65536 - tx;
            const uint64_t invy = 65536 - ty;
            const uint64_t h0 = static_cast<uint64_t>(a00) * invx +
                                static_cast<uint64_t>(a10) * tx;
            const uint64_t h1 = static_cast<uint64_t>(a01) * invx +
                                static_cast<uint64_t>(a11) * tx;
            const uint64_t v = h0 * invy + h1 * ty;
            if (ybits == 8u) {
                const uint32_t raw =
                    static_cast<uint32_t>((v + (1ull << 31)) >> 32);
                return raw << 16;
            }
            return static_cast<uint32_t>((v + (1ull << 15)) >> 16);
        };
        const uint32_t rd = i.rd;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            uint32_t layer = 0;
            if (ycbcr_arrayed) {
                const uint32_t layer_bits = w.r[(i.ra + 7) & 31][lane];
                if (!abi::texture_layer_from_f32(layer_bits, layer_count_raw,
                                                 &layer)) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "YCbCr array layer coordinate outside "
                                 "range");
                }
            }
            const uint64_t ybase =
                base + static_cast<uint64_t>(layer) * ycbcr_layer_stride;
            const uint64_t plane1_base =
                ybase + ycbcr::texture_ycbcr_plane1_offset(width, height,
                                                            row_pitch);
            const uint64_t plane2_base =
                ybase + ycbcr::texture_ycbcr_plane2_offset(format, width,
                                                           height, row_pitch);
            const uint32_t qu = q16_clamp(w.r[i.ra][lane]);
            const uint32_t qv = q16_clamp(w.r[(i.ra + 1) & 31][lane]);
            const uint64_t luma_u = static_cast<uint64_t>(qu) * width;
            const uint64_t luma_v = static_cast<uint64_t>(qv) * height;
            auto read_luma = [&](uint32_t x, uint32_t y,
                                 uint32_t* out) -> bool {
                uint64_t addr;
                if (ycbcr_packed) {
                    const uint32_t word_off =
                        ycbcr::texture_ycbcr_packed422_y_word_offset(
                            format, x & 1u);
                    addr = ybase + static_cast<uint64_t>(y) * row_pitch +
                           static_cast<uint64_t>(x >> 1) * packed_block_bytes +
                           static_cast<uint64_t>(word_off) * ybps;
                } else {
                    addr = ybase + static_cast<uint64_t>(y) * row_pitch +
                           static_cast<uint64_t>(x) * ybps;
                }
                uint8_t buf[2] = {0, 0};
                std::string err;
                if (!ctx.memory->check_protected_access(
                        addr, ybps, false, ctx.protected_operation, &err)) {
                    fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
                    return false;
                }
                if (!ctx.memory->read(addr, buf, ybps, &err)) {
                    fault(ctx, w, pc, FaultCode::PageFault, lane,
                          "YCbCr luma read: " + err);
                    return false;
                }
                *out = decode_sample(buf);
                return true;
            };
            uint32_t y_raw = 0;
            if (!luma_linear) {
                const uint32_t x =
                    clamp_idx(static_cast<int64_t>(luma_u >> 16), width);
                const uint32_t y =
                    clamp_idx(static_cast<int64_t>(luma_v >> 16), height);
                if (!read_luma(x, y, &y_raw)) return false;
                y_raw <<= 16;
            } else {
                const int64_t fx =
                    static_cast<int64_t>(luma_u) - 32768;
                const int64_t fy =
                    static_cast<int64_t>(luma_v) - 32768;
                const int64_t x0 = ycbcr::texture_ycbcr_floor_shr(fx, 16);
                const int64_t y0 = ycbcr::texture_ycbcr_floor_shr(fy, 16);
                const uint32_t tx = static_cast<uint32_t>(fx) & 0xffffu;
                const uint32_t ty = static_cast<uint32_t>(fy) & 0xffffu;
                const uint32_t ix0 = clamp_idx(x0, width);
                const uint32_t ix1 = clamp_idx(x0 + 1, width);
                const uint32_t iy0 = clamp_idx(y0, height);
                const uint32_t iy1 = clamp_idx(y0 + 1, height);
                uint32_t c00, c10, c01, c11;
                if (!read_luma(ix0, iy0, &c00) ||
                    !read_luma(ix1, iy0, &c10) ||
                    !read_luma(ix0, iy1, &c01) ||
                    !read_luma(ix1, iy1, &c11))
                    return false;
                y_raw = bilin(c00, c10, c01, c11, tx, ty);
            }
            // Implicit chroma reconstruction coordinate: cosited-even
            // applies the half-luma-texel alignment (0.25 chroma texels) and
            // midpoint samples the chroma grid directly, before either
            // nearest selection or bilinear chroma filtering.
            const uint64_t chroma_u =
                ycbcr_xsub
                    ? ((luma_u + (x_cosited ? 32768ull : 0ull)) >> 1)
                    : luma_u;
            const uint64_t chroma_v =
                ycbcr_ysub
                    ? ((luma_v + (y_cosited ? 32768ull : 0ull)) >> 1)
                    : luma_v;
            auto read_chroma = [&](uint32_t x, uint32_t y, uint32_t* cb,
                                   uint32_t* cr) -> bool {
                if (ycbcr_packed) {
                    const uint64_t addr = ybase +
                        static_cast<uint64_t>(y) * chroma_pitch +
                        static_cast<uint64_t>(x) * packed_block_bytes;
                    uint8_t blk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    std::string err;
                    if (!ctx.memory->check_protected_access(
                            addr, packed_block_bytes, false,
                            ctx.protected_operation, &err)) {
                        fault(ctx, w, pc, FaultCode::ProtectedMemory, lane,
                              err);
                        return false;
                    }
                    if (!ctx.memory->read(addr, blk, packed_block_bytes,
                                          &err)) {
                        fault(ctx, w, pc, FaultCode::PageFault, lane,
                              "YCbCr chroma read: " + err);
                        return false;
                    }
                    auto word_at = [&](uint32_t word_idx) -> uint32_t {
                        const uint32_t byte_off = word_idx * ybps;
                        uint32_t raw = blk[byte_off];
                        if (ybps == 2)
                            raw |= static_cast<uint32_t>(blk[byte_off + 1])
                                   << 8;
                        return (raw >> yshift) & ymask;
                    };
                    *cb = word_at(
                        ycbcr::texture_ycbcr_packed422_cb_word_offset(format));
                    *cr = word_at(
                        ycbcr::texture_ycbcr_packed422_cr_word_offset(format));
                    return true;
                }
                if (ycbcr_3plane) {
                    const uint64_t off = static_cast<uint64_t>(y) *
                                             chroma_pitch +
                                         static_cast<uint64_t>(x) * ybps;
                    uint8_t a[2] = {0, 0}, b[2] = {0, 0};
                    std::string err;
                    if (!ctx.memory->check_protected_access(
                            plane1_base + off, ybps, false,
                            ctx.protected_operation, &err) ||
                        !ctx.memory->check_protected_access(
                            plane2_base + off, ybps, false,
                            ctx.protected_operation, &err) ||
                        !ctx.memory->read(plane1_base + off, a, ybps, &err) ||
                        !ctx.memory->read(plane2_base + off, b, ybps, &err)) {
                        fault(ctx, w, pc, FaultCode::PageFault, lane,
                              "YCbCr chroma read: " + err);
                        return false;
                    }
                    *cb = decode_sample(a);
                    *cr = decode_sample(b);
                    return true;
                }
                const uint32_t pair_bytes = 2u * ybps;
                const uint64_t addr = plane1_base +
                    static_cast<uint64_t>(y) * chroma_pitch +
                    static_cast<uint64_t>(x) * pair_bytes;
                uint8_t pair[4] = {0, 0, 0, 0};
                std::string err;
                if (!ctx.memory->check_protected_access(
                        addr, pair_bytes, false, ctx.protected_operation,
                        &err)) {
                    fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
                    return false;
                }
                if (!ctx.memory->read(addr, pair, pair_bytes, &err)) {
                    fault(ctx, w, pc, FaultCode::PageFault, lane,
                          "YCbCr chroma read: " + err);
                    return false;
                }
                *cb = decode_sample(pair);
                *cr = decode_sample(pair + ybps);
                return true;
            };
            uint32_t cb_raw = 0, cr_raw = 0;
            if (!chroma_linear) {
                const uint32_t x =
                    clamp_idx(static_cast<int64_t>(chroma_u >> 16), chroma_w);
                const uint32_t y =
                    clamp_idx(static_cast<int64_t>(chroma_v >> 16), chroma_h);
                if (!read_chroma(x, y, &cb_raw, &cr_raw)) return false;
                cb_raw <<= 16;
                cr_raw <<= 16;
            } else {
                const int64_t fx =
                    static_cast<int64_t>(chroma_u) - 32768;
                const int64_t fy =
                    static_cast<int64_t>(chroma_v) - 32768;
                const int64_t x0 = ycbcr::texture_ycbcr_floor_shr(fx, 16);
                const int64_t y0 = ycbcr::texture_ycbcr_floor_shr(fy, 16);
                const uint32_t tx = static_cast<uint32_t>(fx) & 0xffffu;
                const uint32_t ty = static_cast<uint32_t>(fy) & 0xffffu;
                const uint32_t ix0 = clamp_idx(x0, chroma_w);
                const uint32_t ix1 = clamp_idx(x0 + 1, chroma_w);
                const uint32_t iy0 = clamp_idx(y0, chroma_h);
                const uint32_t iy1 = clamp_idx(y0 + 1, chroma_h);
                uint32_t cb00, cr00, cb10, cr10, cb01, cr01, cb11, cr11;
                if (!read_chroma(ix0, iy0, &cb00, &cr00) ||
                    !read_chroma(ix1, iy0, &cb10, &cr10) ||
                    !read_chroma(ix0, iy1, &cb01, &cr01) ||
                    !read_chroma(ix1, iy1, &cb11, &cr11))
                    return false;
                cb_raw = bilin(cb00, cb10, cb01, cb11, tx, ty);
                cr_raw = bilin(cr00, cr10, cr01, cr11, tx, ty);
            }
            uint32_t out[4] = {0, 0, 0, 0};
            ycbcr::texture_ycbcr_sample_bits_depth_q16(
                mip_stride, ybits, y_raw, cb_raw, cr_raw, out);
            apply_swizzle_words(out, false);
            for (int n = 0; n < 4; ++n)
                w.r[(rd + n) & 31][lane] = out[n];
        }
        return true;
    }
    const bool arrayed = (flags & abi::TEXTURE_FLAG_ARRAYED) != 0;
    const bool cube = (flags & abi::TEXTURE_FLAG_CUBE) != 0;
    const bool volume = (flags & abi::TEXTURE_FLAG_VOLUME) != 0;
    const bool non_seamless_cube =
        cube && !volume &&
        (flags & abi::TEXTURE_FLAG_CUBE_NON_SEAMLESS) != 0;
    const uint32_t wrap_w_raw =
        volume ? ((flags >> abi::TEXTURE_ADDRESS_W_SHIFT) &
                  abi::TEXTURE_ADDRESS_W_MASK)
               : 0u;
    // Volume descriptor W MIRROR_CLAMP_TO_EDGE uses FLAGS bits 31:29 = 110;
    // bit 31 is otherwise the ASTC HDR-profile selector (invalid on volumes).
    const bool w_mirror_clamp =
        volume && (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 &&
        wrap_w_raw == abi::TEXTURE_ADDRESS_MIRROR;
    const uint32_t wrap_w =
        w_mirror_clamp ? abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE
                       : wrap_w_raw;
    const bool integer_fmt = format == abi::TEXTURE_FORMAT_RGBA8_UINT ||
                             format == abi::TEXTURE_FORMAT_RGBA8_SINT;
    const bool astc_fmt = tex::is_astc_format(format);
    const bool astc_hdr_f16 = tex::is_astc_hdr_f16_format(format);
    const bool astc_any = astc_fmt || astc_hdr_f16;
    const bool astc_hdr_profile =
        (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 && !w_mirror_clamp;
    const bool compressed = tex::is_bc_format(format) || astc_any;
    const bool depth_fmt =
        format >= abi::TEXTURE_FORMAT_R8_UNORM &&
        format <= abi::TEXTURE_FORMAT_D32_SFLOAT;
    const uint32_t bpp = format == abi::TEXTURE_FORMAT_R8_UNORM
                             ? 1
                             : (format == abi::TEXTURE_FORMAT_R16_UNORM ||
                                format == abi::TEXTURE_FORMAT_D16_UNORM)
                                   ? 2
                                   : 4;
    const bool compare =
        depth_fmt && (flags & abi::TEXTURE_FLAG_COMPARE) != 0;
    const uint32_t cmp_op = compare
                                ? (flags >> abi::TEXTURE_COMPARE_OP_SHIFT) &
                                      0x7u
                                : 0u;
    // Bits 16..17 carry the sampler reduction mode when compare is disabled;
    // bit 18 is reserved in that case (Vulkan forbids compareEnable with the
    // MIN/MAX reduction modes, so the compare-op field is free).
    const uint32_t reduction =
        compare ? 0u
                : ((flags >> abi::TEXTURE_REDUCTION_SHIFT) &
                   abi::TEXTURE_REDUCTION_MASK);
    const bool reduction_reserved_bit =
        !compare && (((flags >> 18) & 1u) != 0);
    const uint32_t aniso_code =
        (flags >> abi::TEXTURE_ANISO_SHIFT) & abi::TEXTURE_ANISO_MASK;
    const uint32_t aniso = aniso_code == 1   ? 2u
                           : aniso_code == 2 ? 4u
                           : aniso_code == 3 ? 8u
                                             : 1u;
    const uint32_t block_bytes =
        compressed ? (astc_any ? 16u : tex::bc_block_bytes(format)) : 0u;
    uint32_t block_w = 4, block_h = 4;
    if (astc_any) tex::astc_block_dims(format, &block_w, &block_h);
    const uint32_t row_bytes =
        compressed
            ? ((width + block_w - 1) / block_w) * block_bytes
            : width * bpp;
    if (width == 0 || height == 0 || width > 4096 || height > 4096 ||
        row_pitch < row_bytes || wrap_u > 4 || wrap_v > 4) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX descriptor is invalid (1..4096, valid filter, "
                     "wrap 0..4, rowPitch >= the row size)");
    }
    if (volume && (flags & abi::TEXTURE_FLAG_ASTC_HDR) != 0 &&
        !w_mirror_clamp) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX volume W bit31 combination is reserved unless the "
                     "W field is 2 (MIRROR_CLAMP_TO_EDGE)");
    }
    if (format > ycbcr::TEXTURE_FORMAT_MAX ||
        (format >= 60u && format <= 63u) ||
        (format >= 92u && format <= 95u)) {
        const char* extra =
            (format >= 92u && format <= 95u)
                ? " (BC6H/BC7 IDs 92..95 are outside the bounded subset)"
                : "";
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX format " + std::to_string(format) +
                         " is not supported" + extra +
                         " (RGBA8_UNORM/SRGB/UINT/SINT, BC1..BC5, "
                         "R8/R16/D16/D32, ASTC LDR 16..59, ASTC HDR RGBA16F "
                         "2D 64..77, ASTC HDR RGBA16F 2D-slice volumes "
                         "78..91, YCbCr 96..119; 60..63 and 92..95 "
                         "reserved)");
    }
    if (astc_hdr_profile && (!astc_fmt || (format & 1u) != 0)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX ASTC HDR-profile flag requires an even (UNORM) "
                     "ASTC footprint format 16..59");
    }
    // R8_UNORM may be sampled as an ordinary single-channel colour texture
    // when compareEnable is off (used by YCbCr plane views); the other depth
    // formats remain compare-only in this bounded subset.
    if (depth_fmt && !compare &&
        format != abi::TEXTURE_FORMAT_R8_UNORM) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX depth formats need compareEnable");
    }
    if (!depth_fmt && (flags & abi::TEXTURE_FLAG_COMPARE) != 0) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX compareEnable needs an R8/R16/D16/D32 format");
    }

    if (aniso_code != 0 && (integer_fmt || compressed)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX anisotropy needs a colour or depth format and no "
                     "integer/BC/ASTC sampling");
    }
    if (aniso_code != 0 && op == aisa::tex::TLD) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX anisotropy does not apply to TLD fetches");
    }
    // Bounded B1 raw-depth fetch: TLD on a compare-enabled R8/R16/D16/D32
    // 2D/2D-array/cube descriptor returns the raw depth value in channel 0
    // (the compiler lowers OpImageDrefGather to four such fetches).  Compare
    // TXL is supported for non-cube 1D/2D/2D-array/3D descriptors with the
    // reference at ra+3; cube depth compare explicit Lod keeps the existing
    // TEX.CUBE (opcode 9) encoding and raw cube compare+TXL is rejected.
    const bool raw_depth_tld =
        compare && op == aisa::tex::TLD && format >= abi::TEXTURE_FORMAT_R8_UNORM &&
        format <= abi::TEXTURE_FORMAT_D32_SFLOAT && !volume;
    if (compare && op != aisa::tex::TEX && op != aisa::tex::TXL &&
        op != aisa::tex::TEX_GRAD && op != aisa::tex::TEX_CUBE &&
        !raw_depth_tld) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX depth compare supports TEX, non-cube TXL, TEX.GRAD "
                     "and TEX.CUBE only (no TLD except bounded "
                     "R8/R16/D16/D32 raw-depth TLD)");
    }
    if (cube && compare && op == aisa::tex::TXL) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "cube depth compare explicit Lod needs the TEX.CUBE "
                     "(opcode 9) encoding (raw compare+TXL is non-cube only)");
    }
    if (cube && compare && grad_op && !cube_grad_op) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "cube shadow implicit-LOD compare needs the TEX.CUBE "
                     "(opcode 9) reference-register encoding");
    }
    if (cube_grad_op && !(cube && compare)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX.CUBE requires a cube depth-compare descriptor");
    }
    if (compressed &&
        ((row_pitch % block_bytes) != 0 || (base % block_bytes) != 0 ||
         (mip_stride != 0 && (mip_stride % block_bytes) != 0))) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX compressed base/rowPitch/mipStride must be "
                     "aligned to " + std::to_string(block_bytes) + " bytes");
    }
    if (volume) {
        if (arrayed || cube) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX volume descriptors cannot be arrayed or cube");
        }
        if (compressed) {
            if (astc_hdr_f16) {
                if (!tex::is_astc_hdr_f16_volume_format(format)) {
                    return fault(
                        ctx, w, pc, FaultCode::IllegalInstruction, 0,
                        "TEX ASTC HDR RGBA16F volumes require additive "
                        "volume IDs 78..91");
                }
            } else {
                if (astc_fmt && !tex::is_astc_volume_format(format)) {
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "TEX ASTC volume footprint " +
                                     std::to_string(format) +
                                     " is not a standard 2D footprint "
                                     "(16..43 UNORM/sRGB)");
                }
                if (astc_hdr_profile) {
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "TEX ASTC HDR profile is not supported for "
                                 "volumes");
                }
            }
            if (!astc_fmt && !tex::is_bc_format(format)) {
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX volume compressed format " +
                                 std::to_string(format) + " is not supported");
            }
        }
        if (layer_count_raw < 1 ||
            layer_count_raw > abi::TEXTURE_MAX_DEPTH) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX 3D depth " +
                             std::to_string(layer_count_raw) +
                             " is outside 1.." +
                             std::to_string(abi::TEXTURE_MAX_DEPTH));
        }
    } else if ((flags & (1u << 30)) != 0 ||
               ((flags & abi::TEXTURE_FLAG_CUBE_NON_SEAMLESS) != 0 &&
                !cube)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX reserved W address mode / non-seamless cube bit "
                     "requires the volume/cube descriptor form");
    }
    if (astc_hdr_f16 && volume &&
        !tex::is_astc_hdr_f16_volume_format(format)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX ASTC HDR RGBA16F volume IDs 78..91 are required "
                     "with the volume flag");
    }
    if (astc_hdr_f16 && !volume &&
        tex::is_astc_hdr_f16_volume_format(format)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX ASTC HDR RGBA16F volume IDs 78..91 require the "
                     "volume flag");
    }
    if (cube) {
        if (width != height) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX cube faces must be square (width == height, got " +
                             std::to_string(width) + "x" +
                             std::to_string(height) + ")");
        }
        if (arrayed) {
            if (layer_count_raw < abi::TEXTURE_CUBE_FACES ||
                layer_count_raw > abi::TEXTURE_CUBE_MAX_LAYERS ||
                (layer_count_raw % abi::TEXTURE_CUBE_FACES) != 0) {
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX cube array layer count " +
                                 std::to_string(layer_count_raw) +
                                 " must be 6..60 and a multiple of 6");
            }
        } else if (layer_count_raw != abi::TEXTURE_CUBE_FACES) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX single-cube descriptor layer count must be 6 "
                         "(got " + std::to_string(layer_count_raw) + ")");
        }
    } else if (arrayed && !volume) {
        if (layer_count_raw < 1 || layer_count_raw > abi::TEXTURE_MAX_LAYERS) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX array layer count " +
                             std::to_string(layer_count_raw) +
                             " is outside 1.." +
                             std::to_string(abi::TEXTURE_MAX_LAYERS));
        }
    } else if (!volume && layer_count_raw != 0) {
        // Non-arrayed 4x/8x layer counts encode the multisampled layout:
        // one mip, nearest filtering, rowPitch == width * bpp * samples and
        // TLD-only sample-index fetches via ra+7.
        const bool ms_candidate =
            !arrayed && !cube && !volume &&
            (layer_count_raw == 4u || layer_count_raw == 8u);
        const bool ms =
            ms_candidate && mip_count_raw <= 1 && !compressed && !depth_fmt &&
            filter == 0 &&
            row_pitch == width * bpp * layer_count_raw &&
            (flags & abi::TEXTURE_FLAG_TRILINEAR) == 0;
        if (!ms) {
            if (ms_candidate)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "TEX multisampled descriptor requires one mip, "
                             "nearest filtering and rowPitch == width * bpp "
                             "* samples");
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX layer count must be 0 for a non-arrayed "
                         "descriptor");
        }
        if (op != aisa::tex::TLD) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX multisampled descriptors support TLD fetches "
                         "only");
        }
    }
    const bool ms =
        !arrayed && !cube && !volume && !compressed && !depth_fmt &&
        (layer_count_raw == 4u || layer_count_raw == 8u) &&
        mip_count_raw <= 1 && filter == 0 &&
        row_pitch == width * bpp * layer_count_raw &&
        (flags & abi::TEXTURE_FLAG_TRILINEAR) == 0;
    const uint32_t ms_samples = ms ? layer_count_raw : 1u;
    const uint32_t layer_count = volume
                                     ? 1u
                                     : ((cube || arrayed) ? layer_count_raw
                                                          : 1u);
    const uint32_t depth = volume ? layer_count_raw : 1u;
    const uint32_t mips = mip_count_raw <= 1 ? 1 : mip_count_raw;
    if (integer_fmt &&
        (any_linear ||
         (flags & (abi::TEXTURE_FLAG_SRGB | abi::TEXTURE_FLAG_TRILINEAR)) !=
             0)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX integer formats need nearest filtering, nearest "
                     "mipmapMode and no sRGB/trilinear sampling "
                     "(TEX/TLD/TXL/TEX.GRAD nearest-mip only)");
    }
    if (mips > abi::TEXTURE_MAX_MIPS) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX mip count " + std::to_string(mips) +
                         " exceeds the 4096-level ladder (max 13)");
    }
    if (astc_hdr_f16) {
        const uint32_t bad_flags =
            abi::TEXTURE_FLAG_SRGB | abi::TEXTURE_FLAG_TRILINEAR |
            abi::TEXTURE_FLAG_COMPARE | abi::TEXTURE_FLAG_ARRAYED |
            abi::TEXTURE_FLAG_CUBE;
        if (any_linear || (flags & bad_flags) != 0 || astc_hdr_profile ||
            (mip_count_raw > 1) || op == aisa::tex::TXL ||
            aniso_code != 0 || (!volume && layer_count_raw != 0)) {
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "TEX ASTC HDR RGBA16F needs nearest filtering, one "
                         "mip level, 2D/volume TEX/TEX.GRAD/TLD only and no "
                         "sRGB/trilinear/compare/aniso/array/cube/profile "
                         "flags");
        }
    }
    if (layer_stride_mode &&
        ((arrayed == false && cube == false) || volume ||
         mip_stride == 0)) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX layer-stride mode requires an array/cube "
                     "descriptor and non-zero layer stride");
    }
    if (!layer_stride_mode && mip_stride != 0 && (mip_stride % 4) != 0) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX mip stride " + std::to_string(mip_stride) +
                         " must be 0 or a multiple of 4");
    }
    if ((flags & ~abi::TEXTURE_FLAG_VALID) != 0 ||
        (!volume &&
         (((flags & 0x50000000u) != 0) ||
          (((flags & abi::TEXTURE_FLAG_CUBE_NON_SEAMLESS) != 0) && !cube)))) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX descriptor flags use reserved bits");
    }
    if (reduction > abi::TEXTURE_REDUCTION_MAX || reduction_reserved_bit) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX reduction mode 3 / flag bit 18 is reserved when "
                     "compare is disabled");
    }
    const uint32_t border_mode =
        (flags >> abi::TEXTURE_BORDER_SHIFT) & abi::TEXTURE_BORDER_MASK;
    if (border_mode > 2) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX border colour " + std::to_string(border_mode) +
                         " is not supported (0/1/2)");
    }
    const uint32_t min_lod_q8 =
        (((flags >> abi::TEXTURE_MIN_LOD_SHIFT) &
          abi::TEXTURE_LOD_CLAMP_MASK)
         << 8) |
        abi::texture_filter_min_frac(filter);
    const uint32_t max_lod_q8 =
        (((flags >> abi::TEXTURE_MAX_LOD_SHIFT) &
          abi::TEXTURE_LOD_CLAMP_MASK)
         << 8) |
        abi::texture_filter_max_frac(filter);
    const uint32_t min_lod = min_lod_q8 >> 8;
    const uint32_t max_lod = max_lod_q8 >> 8;
    if (min_lod_q8 > max_lod_q8) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "TEX minLod " + std::to_string(min_lod) +
                         " exceeds maxLod " + std::to_string(max_lod));
    }
    const bool srgb = format == abi::TEXTURE_FORMAT_RGBA8_SRGB ||
                      format == abi::TEXTURE_FORMAT_BC1_SRGB ||
                      format == abi::TEXTURE_FORMAT_BC2_SRGB ||
                      format == abi::TEXTURE_FORMAT_BC3_SRGB ||
                      (astc_fmt && (format & 1u) != 0) ||
                      (flags & abi::TEXTURE_FLAG_SRGB) != 0;
    // Mipmap LINEAR blends the two selected mip levels after per-level
    // minification/magnification filtering; reduction MIN/MAX combines the
    // two mip footprints instead of averaging them.
    const bool trilinear = (flags & abi::TEXTURE_FLAG_TRILINEAR) != 0 &&
                           mips > 1;
    const int8_t bias_q44 =
        static_cast<int8_t>((flags >> abi::TEXTURE_LOD_BIAS_SHIFT) & 0xff);

    auto level_width = [&](uint32_t l) {
        return std::max(1u, width >> l);
    };
    auto level_height = [&](uint32_t l) {
        return std::max(1u, height >> l);
    };
    auto level_depth = [&](uint32_t l) -> uint32_t {
        return volume ? std::max(1u, depth >> l) : 1u;
    };
    auto level_pitch = [&](uint32_t l) {
        if (l == 0) return row_pitch;
        const uint32_t lw = level_width(l);
        return compressed ? ((lw + block_w - 1) / block_w) * block_bytes
                          : lw * bpp;
    };
    auto level_rows = [&](uint32_t l) -> uint32_t {
        const uint32_t lh = level_height(l);
        return compressed ? (lh + block_h - 1) / block_h : lh;
    };
    auto level_slice_bytes = [&](uint32_t l) -> uint64_t {
        return static_cast<uint64_t>(level_pitch(l)) * level_rows(l);
    };
    auto volume_mip_offset = [&](uint32_t l) -> uint64_t {
        uint64_t off = 0;
        for (uint32_t i = 0; i < l; ++i)
            off += level_slice_bytes(i) * level_depth(i);
        return off;
    };
    auto packed_mip_offset = [&](uint32_t l) -> uint64_t {
        if (volume) return volume_mip_offset(l);
        if (compressed) {
            return abi::texture_mip_offset_compressed(
                width, height, row_pitch, block_w, block_h, block_bytes, l);
        }
        uint64_t off = 0;
        for (uint32_t i = 0; i < l; ++i) {
            const uint32_t w = level_width(i);
            const uint32_t h = level_height(i);
            const uint32_t pitch = i == 0 ? row_pitch : w * bpp;
            off += static_cast<uint64_t>(pitch) * h;
        }
        return off;
    };
    // Array layout: each layer holds a complete mip ladder at
    // base + layer * layerStride (mipStride*mips for a strided ladder or the
    // packed total of all levels for mipStride == 0).  Volume mip levels pack
    // depth_i z-slices each (slice = pitch_i * block rows_i).
    const uint64_t packed_layer_bytes = packed_mip_offset(mips);
    const uint64_t layer_stride =
        layer_stride_mode
            ? static_cast<uint64_t>(mip_stride)
            : (mip_stride != 0 ? static_cast<uint64_t>(mip_stride) * mips
                               : packed_layer_bytes);
    auto level_base = [&](uint32_t l, uint32_t layer) -> uint64_t {
        const uint64_t off =
            (mip_stride != 0 && !layer_stride_mode)
                ? static_cast<uint64_t>(l) * mip_stride
                : packed_mip_offset(l);
        return base + static_cast<uint64_t>(layer) * layer_stride + off;
    };

    // Wrap one normalized coordinate: repeat uses the fractional part, mirror
    // flips odd periods, clamp pins to [0,1] (edge texels are then selected by
    // the index clamp) and border is clamped here after the border test.
    auto wrap_coord = [](float x, uint32_t mode) -> float {
        if (!(x == x)) return 0.0f;  // NaN -> 0
        if (mode == abi::TEXTURE_ADDRESS_REPEAT) return x - std::floor(x);
        if (mode == abi::TEXTURE_ADDRESS_MIRROR) {
            const float f = x - std::floor(x);
            const int64_t period = static_cast<int64_t>(std::floor(x));
            return (period & 1) ? 1.0f - f : f;
        }
        if (mode == abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE) {
            const float a = std::fabs(x);
            if (a > 1.0f) return 1.0f;
            return a;
        }
        if (x < 0.0f) return 0.0f;
        if (x > 1.0f) return 1.0f;
        return x;
    };
    auto outside01 = [](float x) {
        return std::isnan(x) || std::isinf(x) || x < 0.0f || x > 1.0f;
    };
    uint32_t cur_ms_sample = 0;
    auto load_texel = [&](uint32_t level, uint32_t x, uint32_t y,
                          uint32_t lane, uint32_t layer, uint8_t* out,
                          uint32_t z = 0) {
        const uint64_t zoff =
            volume ? static_cast<uint64_t>(z) * level_slice_bytes(level) : 0;
        const uint64_t xoff =
            ms ? (static_cast<uint64_t>(x) * ms_samples + cur_ms_sample) * bpp
               : static_cast<uint64_t>(x) * bpp;
        const uint64_t addr =
            level_base(level, layer) + zoff +
            (compressed
                 ? static_cast<uint64_t>(y / block_h) * level_pitch(level) +
                       static_cast<uint64_t>(x / block_w) * block_bytes
                 : static_cast<uint64_t>(y) * level_pitch(level) + xoff);
        std::string err;
        if (compressed) {
            uint8_t block[16] = {0};
            if (!ctx.memory->check_protected_access(
                    addr, block_bytes, false, ctx.protected_operation, &err)) {
                fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
                return false;
            }
            if (!ctx.memory->read(addr, block, block_bytes, &err)) {
                fault(ctx, w, pc, FaultCode::PageFault, lane,
                      "TEX block read: " + err);
                return false;
            }
            tex::Rgba8 c{};
            if (astc_fmt) {
                if (!tex::decode_astc(format, block, x % block_w,
                                      y % block_h, &c, astc_hdr_profile,
                                      volume)) {
                    fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                          "TEX ASTC block at mip " +
                              std::to_string(level) + " (" +
                              std::to_string(x / block_w) + "," +
                              std::to_string(y / block_h) +
                              ") uses an unsupported or illegal mode");
                    return false;
                }
            } else {
                c = tex::decode_bc(format, block, (y & 3) * 4 + (x & 3));
            }
            out[0] = c.r;
            out[1] = c.g;
            out[2] = c.b;
            out[3] = c.a;
            return true;
        }
        if (format == abi::TEXTURE_FORMAT_R8_UNORM) {
            if (!ctx.memory->check_protected_access(
                    addr, 1, false, ctx.protected_operation, &err)) {
                fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
                return false;
            }
            uint8_t b = 0;
            if (!ctx.memory->read(addr, &b, 1, &err)) {
                fault(ctx, w, pc, FaultCode::PageFault, lane,
                      "TEX texel read: " + err);
                return false;
            }
            out[0] = b;
            out[1] = 0;
            out[2] = 0;
            out[3] = 255;
            return true;
        }
        if (!ctx.memory->check_protected_access(
                addr, 4, false, ctx.protected_operation, &err)) {
            fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
            return false;
        }
        if (!ctx.memory->read(addr, out, 4, &err)) {
            fault(ctx, w, pc, FaultCode::PageFault, lane,
                  "TEX texel read: " + err);
            return false;
        }
        return true;
    };
    auto load_texel_f32 = [&](uint32_t level, uint32_t x, uint32_t y,
                              uint32_t lane, uint32_t layer, uint32_t out[4],
                              uint32_t z = 0) -> bool {
        const uint64_t zoff =
            volume ? static_cast<uint64_t>(z) * level_slice_bytes(level) : 0;
        const uint64_t addr =
            level_base(level, layer) + zoff +
            static_cast<uint64_t>(y / block_h) * level_pitch(level) +
            static_cast<uint64_t>(x / block_w) * block_bytes;
        uint8_t block[16] = {0};
        std::string err;
        if (!ctx.memory->check_protected_access(
                addr, 16, false, ctx.protected_operation, &err)) {
            fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
            return false;
        }
        if (!ctx.memory->read(addr, block, 16, &err)) {
            fault(ctx, w, pc, FaultCode::PageFault, lane,
                  "TEX block read: " + err);
            return false;
        }
        tex::AstcF16 c{};
        if (!tex::decode_astc_hdr_f16(format, block, x % block_w,
                                      y % block_h, &c, volume)) {
            fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                  "TEX ASTC HDR RGBA16F block at mip " +
                      std::to_string(level) + " (" +
                      std::to_string(x / block_w) + "," +
                      std::to_string(y / block_h) +
                      ") uses an unsupported or illegal encoding");
            return false;
        }
        out[0] = tex::astc_half_to_f32(c.r);
        out[1] = tex::astc_half_to_f32(c.g);
        out[2] = tex::astc_half_to_f32(c.b);
        out[3] = tex::astc_half_to_f32(c.a);
        return true;
    };
    // Exact G6.6e paths.  Depth compare and multi-tap anisotropy are defined
    // by the same Q16.16 integer contract as the RTL TMU and the Python
    // emulator, so host and RTL results are word-for-word equal.
    auto load_raw = [&](uint32_t level, uint32_t x, uint32_t y,
                        uint32_t lane, uint32_t layer, uint32_t* out,
                        uint32_t z = 0) -> bool {
        const uint64_t zoff =
            volume ? static_cast<uint64_t>(z) * level_slice_bytes(level) : 0;
        const uint64_t addr = level_base(level, layer) + zoff +
                              static_cast<uint64_t>(y) * level_pitch(level) +
                              static_cast<uint64_t>(x) * bpp;
        uint8_t bytes[4] = {0};
        std::string err;
        if (!ctx.memory->check_protected_access(
                addr, bpp, false, ctx.protected_operation, &err)) {
            fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
            return false;
        }
        if (!ctx.memory->read(addr, bytes, bpp, &err)) {
            fault(ctx, w, pc, FaultCode::PageFault, lane,
                  "TEX depth read: " + err);
            return false;
        }
        uint32_t v = 0;
        for (uint32_t i = 0; i < bpp; ++i)
            v |= static_cast<uint32_t>(bytes[i]) << (8 * i);
        *out = v;
        return true;
    };
    auto bits_to_float = [](uint32_t b) {
        float f = 0.0f;
        std::memcpy(&f, &b, 4);
        return f;
    };
    auto q16_coord = [](float x, uint32_t mode) -> uint32_t {
        if (std::isnan(x)) return 0;
        if (mode == abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE) {
            const double a = std::fabs(static_cast<double>(x));
            if (a <= 0.0) return 0;
            if (!(a < 1.0)) return 1u << 16;  // includes +inf
            return static_cast<uint32_t>(std::floor(a * 65536.0));
        }
        if (std::isinf(x)) return 0;
        if (mode == abi::TEXTURE_ADDRESS_REPEAT) {
            const double f = static_cast<double>(x) -
                             std::floor(static_cast<double>(x));
            return static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
        }
        if (mode == abi::TEXTURE_ADDRESS_MIRROR) {
            const double f = static_cast<double>(x) -
                             std::floor(static_cast<double>(x));
            const uint32_t frac =
                static_cast<uint32_t>(std::floor(f * 65536.0)) & 0xffffu;
            const int64_t period = static_cast<int64_t>(
                std::floor(static_cast<double>(x)));
            return (period & 1) ? 65536u - frac : frac;
        }
        if (x <= 0.0f) return 0;
        if (x >= 1.0f) return 1u << 16;
        return static_cast<uint32_t>(
            std::floor(static_cast<double>(x) * 65536.0));
    };
    auto is_nan32 = [](uint32_t x) {
        return (x & 0x7f800000u) == 0x7f800000u &&
               (x & 0x007fffffu) != 0;
    };
    auto cmp_int = [](uint32_t op, uint64_t a, uint64_t b) {
        switch (op) {
            case 1: return a < b;
            case 2: return a == b;
            case 3: return a <= b;
            case 4: return a > b;
            case 5: return a != b;
            case 6: return a >= b;
            case 7: return true;
            default: return false;
        }
    };
    auto cmp_float = [&](uint32_t op, uint32_t a, uint32_t b) {
        const bool an = is_nan32(a), bn = is_nan32(b);
        const bool az = (a & 0x7fffffffu) == 0, bz = (b & 0x7fffffffu) == 0;
        const bool eq = (a == b) || (az && bz);
        const bool sa = (a >> 31) != 0, sb = (b >> 31) != 0;
        const bool lt =
            (sa != sb) ? (sa && !(az && bz))
                       : (sa ? (a & 0x7fffffffu) > (b & 0x7fffffffu)
                             : (a & 0x7fffffffu) < (b & 0x7fffffffu));
        const bool ordered = !an && !bn;
        switch (op) {
            case 1: return ordered && lt;
            case 2: return ordered && eq;
            case 3: return ordered && (lt || eq);
            case 4: return ordered && !lt && !eq;
            case 5: return !ordered || !eq;
            case 6: return ordered && !lt;
            case 7: return true;
            default: return false;
        }
    };
    const uint32_t cmp_max =
        format == abi::TEXTURE_FORMAT_R8_UNORM ? 255u : 65535u;
    auto cmp_bit = [&](uint32_t raw, uint32_t ref_bits) -> uint8_t {
        bool pass;
        if (format == abi::TEXTURE_FORMAT_D32_SFLOAT) {
            pass = cmp_float(cmp_op, ref_bits, raw);
        } else {
            const uint64_t q = q16_coord(bits_to_float(ref_bits),
                                         abi::TEXTURE_ADDRESS_CLAMP);
            const uint32_t refi =
                static_cast<uint32_t>((q * cmp_max + 32768) >> 16);
            pass = cmp_int(cmp_op, refi, raw);
        }
        return pass ? 255u : 0u;
    };
    // G6.6f implicit-LOD contract shared with the RTL TMU and the Python
    // emulator: mag(x) = floor(min(|x|,64)*65536), rho is the largest
    // axis-aligned derivative scaled to texels, and log2 is piecewise linear
    // with eight fractional bits.
    auto deriv_mag = [](uint32_t bits) -> uint32_t {
        const uint32_t exp = (bits >> 23) & 0xffu;
        const uint32_t frac = bits & 0x007fffffu;
        if (exp == 0xffu) return frac == 0 ? 0x400000u : 0u;
        uint64_t mant = exp == 0 ? frac : (frac | 0x00800000u);
        const int shift = exp == 0 ? -133 : static_cast<int>(exp) - 134;
        uint64_t val = shift >= 0 ? (mant << shift) : (mant >> -shift);
        return static_cast<uint32_t>(std::min<uint64_t>(val, 0x400000u));
    };
    auto scaled_deriv = [&](uint32_t bits, uint32_t dim) -> uint64_t {
        return std::min<uint64_t>(static_cast<uint64_t>(deriv_mag(bits)) * dim,
                                  0xffffffffull);
    };
    auto lod_from_rho = [](uint64_t rho) -> int64_t {
        return abi::texture_lod_from_rho_q16(rho);
    };
    bool lane_linear = min_linear;  // per-lane min/mag filter selection
    auto exact_level = [&](uint32_t level, uint32_t qu, uint32_t qv,
                           int32_t off_u, int32_t off_v, uint32_t lane,
                           uint32_t layer, uint32_t ref_bits,
                           uint32_t qw = 0, int32_t off_w = 0)
        -> std::array<uint8_t, 4> {
        const uint32_t lw = level_width(level);
        const uint32_t lh = level_height(level);
        auto clamp_index = [](int64_t i, uint32_t n) -> uint32_t {
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = n - 1;
            return static_cast<uint32_t>(i);
        };
        auto wrap_index = [&](int64_t i, uint32_t n, uint32_t mode)
            -> uint32_t {
            if (mode == abi::TEXTURE_ADDRESS_REPEAT) {
                i %= static_cast<int64_t>(n);
                if (i < 0) i += n;
                return static_cast<uint32_t>(i);
            }
            return clamp_index(i, n);
        };
        auto border_tap = [&]() -> std::array<uint8_t, 4> {
            if (compare) {
                const uint32_t white = border_mode == 2 ? 1u : 0u;
                uint32_t raw;
                if (format == abi::TEXTURE_FORMAT_D32_SFLOAT)
                    raw = white ? as_bits(1.0f) : 0u;
                else
                    raw = white ? cmp_max : 0u;
                const uint8_t b = cmp_bit(raw, ref_bits);
                return {b, b, b, b};
            }
            if (integer_fmt) {
                if (border_mode == 2) return {1, 1, 1, 1};
                return {0, 0, 0,
                        static_cast<uint8_t>(border_mode == 0 ? 0 : 1)};
            }
            if (border_mode == 2) return {255, 255, 255, 255};
            return {0, 0, 0, static_cast<uint8_t>(border_mode == 0 ? 0 : 255)};
        };
        auto reduce_tap = [&](std::array<uint8_t, 4>& acc, bool& have,
                              const std::array<uint8_t, 4>& v) {
            if (!have) {
                acc = v;
                have = true;
                return;
            }
            for (int c = 0; c < 4; ++c) {
                if (reduction == abi::TEXTURE_REDUCTION_MIN)
                    acc[c] = std::min(acc[c], v[c]);
                else
                    acc[c] = std::max(acc[c], v[c]);
            }
        };
        if (volume) {
            const uint32_t ld = level_depth(level);
            auto tap_at = [&](uint32_t x, uint32_t y, uint32_t z) {
                if (compare) {
                    uint32_t raw = 0;
                    if (!load_raw(level, x, y, lane, 0, &raw, z))
                        return std::array<uint8_t, 4>{0, 0, 0, 0};
                    const uint8_t b = cmp_bit(raw, ref_bits);
                    return std::array<uint8_t, 4>{b, b, b, b};
                }
                uint8_t c[4] = {0, 0, 0, 0};
                if (!load_texel(level, x, y, lane, 0, c, z))
                    return std::array<uint8_t, 4>{0, 0, 0, 0};
                return std::array<uint8_t, 4>{c[0], c[1], c[2], c[3]};
            };
            const int64_t sx = q16_signed(qu, wrap_u) * lw + off_u;
            const int64_t sy = q16_signed(qv, wrap_v) * lh + off_v;
            const int64_t sz = q16_signed(qw, wrap_w) * ld + off_w;
            if (!lane_linear) {
                const int64_t rx = sx >> 16;
                const int64_t ry = sy >> 16;
                const int64_t rz = sz >> 16;
                if ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                     (rx < 0 || static_cast<uint64_t>(rx) >= lw)) ||
                    (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                     (ry < 0 || static_cast<uint64_t>(ry) >= lh)) ||
                    (wrap_w == abi::TEXTURE_ADDRESS_BORDER &&
                     (rz < 0 || static_cast<uint64_t>(rz) >= ld)))
                    return border_tap();
                const uint32_t x = wrap_index(rx, lw, wrap_u);
                const uint32_t y = wrap_index(ry, lh, wrap_v);
                const uint32_t z = wrap_index(rz, ld, wrap_w);
                return tap_at(x, y, z);
            }
            const int64_t fxs = sx - 32768;
            const int64_t fys = sy - 32768;
            const int64_t fzs = sz - 32768;
            const int64_t x0 = fxs >> 16;
            const int64_t y0 = fys >> 16;
            const int64_t z0 = fzs >> 16;
            const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
            const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
            const uint32_t tz = static_cast<uint32_t>(fzs) & 0xffffu;
            auto tap_at_raw = [&](int64_t rx, int64_t ry, int64_t rz)
                -> std::array<uint8_t, 4> {
                if ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                     (rx < 0 || static_cast<uint64_t>(rx) >= lw)) ||
                    (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                     (ry < 0 || static_cast<uint64_t>(ry) >= lh)) ||
                    (wrap_w == abi::TEXTURE_ADDRESS_BORDER &&
                     (rz < 0 || static_cast<uint64_t>(rz) >= ld)))
                    return border_tap();
                return tap_at(wrap_index(rx, lw, wrap_u),
                              wrap_index(ry, lh, wrap_v),
                              wrap_index(rz, ld, wrap_w));
            };
            const uint32_t ix0 = wrap_index(x0, lw, wrap_u),
                           ix1 = wrap_index(x0 + 1, lw, wrap_u);
            const uint32_t iy0 = wrap_index(y0, lh, wrap_v),
                           iy1 = wrap_index(y0 + 1, lh, wrap_v);
            const uint32_t iz0 = wrap_index(z0, ld, wrap_w),
                           iz1 = wrap_index(z0 + 1, ld, wrap_w);
            (void)ix0; (void)ix1; (void)iy0; (void)iy1;
            (void)iz0; (void)iz1;
            if (reduction != 0) {
                // Component-wise MIN/MAX over the 2x2x2 filter footprint,
                // excluding taps with a zero bilinear weight (fraction 0).
                std::array<uint8_t, 4> acc{};
                bool have = false;
                auto add = [&](int64_t ix, int64_t iy, int64_t iz,
                               bool valid) {
                    if (!valid) return;
                    reduce_tap(acc, have, tap_at_raw(ix, iy, iz));
                };
                add(x0, y0, z0, true);
                add(x0 + 1, y0, z0, tx != 0);
                add(x0, y0 + 1, z0, ty != 0);
                add(x0 + 1, y0 + 1, z0, tx != 0 && ty != 0);
                add(x0, y0, z0 + 1, tz != 0);
                add(x0 + 1, y0, z0 + 1, tz != 0 && tx != 0);
                add(x0, y0 + 1, z0 + 1, tz != 0 && ty != 0);
                add(x0 + 1, y0 + 1, z0 + 1, tz != 0 && tx != 0 && ty != 0);
                return acc;
            }
            const int64_t invx = 65536 - tx, invy = 65536 - ty;
            auto bilin = [&](int64_t rz) {
                const auto c00 = tap_at_raw(x0, y0, rz);
                const auto c10 = tap_at_raw(x0 + 1, y0, rz);
                const auto c01 = tap_at_raw(x0, y0 + 1, rz);
                const auto c11 = tap_at_raw(x0 + 1, y0 + 1, rz);
                std::array<uint8_t, 4> out{};
                for (int c = 0; c < 4; ++c) {
                    const int64_t h0 = static_cast<int64_t>(c00[c]) * invx +
                                       static_cast<int64_t>(c10[c]) * tx;
                    const int64_t h1 = static_cast<int64_t>(c01[c]) * invx +
                                       static_cast<int64_t>(c11[c]) * tx;
                    const uint64_t v = static_cast<uint64_t>(h0) * invy +
                                       static_cast<uint64_t>(h1) * ty;
                    out[c] = static_cast<uint8_t>((v + (1ull << 31)) >> 32);
                }
                return out;
            };
            const auto b0 = bilin(z0);
            const auto b1 = bilin(z0 + 1);
            std::array<uint8_t, 4> out{};
            for (int c = 0; c < 4; ++c)
                out[c] = static_cast<uint8_t>(
                    (b0[c] * (65536 - tz) + b1[c] * tz + 32768) >> 16);
            return out;
        }
        const int64_t sx = q16_signed(qu, wrap_u) * lw + off_u;
        const int64_t sy = q16_signed(qv, wrap_v) * lh + off_v;
        // G6.6n seamless cube taps: only the face offset changes inside the
        // same cube base layer; non-cube descriptors keep their layer.
        const uint32_t cube_face = cube ? (layer % abi::TEXTURE_CUBE_FACES) : 0u;
        const uint32_t cube_layer = layer - cube_face;
        auto tap_addr = [&](int64_t tx, int64_t ty, uint32_t* ox,
                            uint32_t* oy, uint32_t* olayer) {
            if (cube && !non_seamless_cube) {
                const auto ct = abi::texture_cube_seamless_tap(
                    cube_face, tx, ty, lw);
                *ox = ct.x;
                *oy = ct.y;
                *olayer = cube_layer + ct.face;
            } else {
                *ox = wrap_index(tx, lw, wrap_u);
                *oy = wrap_index(ty, lh, wrap_v);
                *olayer = layer;
            }
        };
        if (!lane_linear) {
            const int64_t raw_x = sx >> 16;
            const int64_t raw_y = sy >> 16;
            if ((!cube || non_seamless_cube) &&
                ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                  (raw_x < 0 || static_cast<uint64_t>(raw_x) >= lw)) ||
                 (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                  (raw_y < 0 || static_cast<uint64_t>(raw_y) >= lh))))
                return border_tap();
            uint32_t x = 0, y = 0, tl = layer;
            if (cube && !non_seamless_cube &&
                (off_u != 0 || off_v != 0)) {
                tap_addr(raw_x, raw_y, &x, &y, &tl);
            } else {
                x = wrap_index(raw_x, lw, wrap_u);
                y = wrap_index(raw_y, lh, wrap_v);
                tl = layer;
            }
            if (compare) {
                uint32_t raw = 0;
                if (!load_raw(level, x, y, lane, tl, &raw))
                    return {0, 0, 0, 0};
                const uint8_t b = cmp_bit(raw, ref_bits);
                return {b, b, b, b};
            }
            uint8_t c[4];
            if (!load_texel(level, x, y, lane, tl, c)) return {0, 0, 0, 0};
            return {c[0], c[1], c[2], c[3]};
        }
        const int64_t fxs = sx - 32768;
        const int64_t fys = sy - 32768;
        const int64_t x0 = fxs >> 16;
        const int64_t y0 = fys >> 16;
        const uint32_t tx = static_cast<uint32_t>(fxs) & 0xffffu;
        const uint32_t ty = static_cast<uint32_t>(fys) & 0xffffu;
        auto tap = [&](int64_t qx, int64_t qy) {
            if ((!cube || non_seamless_cube) &&
                ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                  (qx < 0 || static_cast<uint64_t>(qx) >= lw)) ||
                 (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                  (qy < 0 || static_cast<uint64_t>(qy) >= lh))))
                return border_tap();
            uint32_t x = 0, y = 0, tl = layer;
            tap_addr(qx, qy, &x, &y, &tl);
            if (compare) {
                uint32_t raw = 0;
                if (!load_raw(level, x, y, lane, tl, &raw)) return std::array<uint8_t, 4>{0,0,0,0};
                const uint8_t b = cmp_bit(raw, ref_bits);
                return std::array<uint8_t, 4>{b, b, b, b};
            }
            uint8_t c[4] = {0, 0, 0, 0};
            if (!load_texel(level, x, y, lane, tl, c)) return std::array<uint8_t, 4>{0,0,0,0};
            return std::array<uint8_t, 4>{c[0], c[1], c[2], c[3]};
        };
        const auto c00 = tap(x0, y0), c10 = tap(x0 + 1, y0);
        const auto c01 = tap(x0, y0 + 1), c11 = tap(x0 + 1, y0 + 1);
        if (reduction != 0) {
            // Component-wise MIN/MAX over the 2x2 footprint with non-zero
            // linear weights (x1/y1 taps drop out at exact texel edges).
            std::array<uint8_t, 4> acc = c00;
            auto add = [&](const std::array<uint8_t, 4>& v, bool valid) {
                if (!valid) return;
                for (int c = 0; c < 4; ++c) {
                    if (reduction == abi::TEXTURE_REDUCTION_MIN)
                        acc[c] = std::min(acc[c], v[c]);
                    else
                        acc[c] = std::max(acc[c], v[c]);
                }
            };
            add(c10, tx != 0);
            add(c01, ty != 0);
            add(c11, tx != 0 && ty != 0);
            return acc;
        }
        std::array<uint8_t, 4> out{};
        const int64_t invx = 65536 - tx, invy = 65536 - ty;
        for (int c = 0; c < 4; ++c) {
            const int64_t h0 = static_cast<int64_t>(c00[c]) * invx +
                               static_cast<int64_t>(c10[c]) * tx;
            const int64_t h1 = static_cast<int64_t>(c01[c]) * invx +
                               static_cast<int64_t>(c11[c]) * tx;
            const uint64_t v = static_cast<uint64_t>(h0) * invy +
                               static_cast<uint64_t>(h1) * ty;
            out[c] = static_cast<uint8_t>((v + (1ull << 31)) >> 32);
        }
        return out;
    };
    // Bounded rotated elliptical anisotropy contract shared with the RTL,
    // emulator and TMU bench: derivative covariance/eigenvector rotation,
    // minor-axis implicit LOD and 1/2/4/8 taps capped by the descriptor
    // maximum (texture_aniso_ellipse in backend.hpp).
    auto exact_aniso = [&](uint32_t level, uint32_t qu, uint32_t qv,
                           uint32_t lane, uint32_t layer, bool ellipse,
                           int32_t cos_q16, int32_t sin_q16, uint32_t uv_taps,
                           uint32_t w_taps, uint32_t ref_bits,
                           uint32_t qw = 0) -> std::array<uint8_t, 4> {
        uint32_t sum[4] = {0, 0, 0, 0};
        const uint32_t subsamples = uv_taps * w_taps;
        std::array<uint8_t, 4> mm{};
        bool have_mm = false;
        for (uint32_t sw = 0; sw < w_taps; ++sw) {
            const int32_t off_w = w_taps > 1
                                      ? abi::texture_aniso_ellipse_offset(
                                            w_taps, sw)
                                      : 0;
            for (uint32_t s = 0; s < uv_taps; ++s) {
                int32_t off_u = 0, off_v = 0;
                if (ellipse) {
                    const int32_t off =
                        abi::texture_aniso_ellipse_offset(uv_taps, s);
                    abi::texture_aniso_rotate(cos_q16, sin_q16, off, &off_u,
                                              &off_v);
                } else {
                    off_u = abi::texture_aniso_fixed_offset(uv_taps, s);
                }
                const auto c = exact_level(level, qu, qv, off_u, off_v, lane,
                                           layer, ref_bits, qw, off_w);
                if (reduction != 0) {
                    if (!have_mm) {
                        mm = c;
                        have_mm = true;
                    } else {
                        for (int ch = 0; ch < 4; ++ch) {
                            if (reduction == abi::TEXTURE_REDUCTION_MIN)
                                mm[ch] = std::min(mm[ch], c[ch]);
                            else
                                mm[ch] = std::max(mm[ch], c[ch]);
                        }
                    }
                    continue;
                }
                for (int ch = 0; ch < 4; ++ch) sum[ch] += c[ch];
            }
        }
        if (reduction != 0) return mm;
        std::array<uint8_t, 4> out{};
        for (int ch = 0; ch < 4; ++ch)
            out[ch] = static_cast<uint8_t>(
                (sum[ch] + subsamples / 2) / subsamples);
        return out;
    };
    auto wrap_byte = [&](float encoded) -> uint8_t {
        if (!(encoded > 0.0f)) return 0;
        if (encoded > 255.0f) return 255;
        return static_cast<uint8_t>(std::lround(encoded));
    };
    // Filtered 8-bit colour at one mip level; sRGB decode is applied to this
    // result (the same bounded contract as the RTL/emulator: filtering happens
    // in encoded space).
    auto filtered8 = [&](uint32_t level, float u, float v, uint32_t lane,
                         uint32_t layer, uint8_t* out) {
        const uint32_t lw = level_width(level);
        const uint32_t lh = level_height(level);
        auto wrap_index = [&](float f, uint32_t n, uint32_t mode)
            -> uint32_t {
            int64_t i = static_cast<int64_t>(std::floor(f));
            if (mode == abi::TEXTURE_ADDRESS_REPEAT) {
                i %= static_cast<int64_t>(n);
                if (i < 0) i += n;
                return static_cast<uint32_t>(i);
            }
            if (i < 0) i = 0;
            if (static_cast<uint64_t>(i) >= n) i = n - 1;
            return static_cast<uint32_t>(i);
        };
        auto border8 = [&](uint8_t* dst) {
            if (border_mode == 2) {
                dst[0] = dst[1] = dst[2] = dst[3] = 255;
            } else {
                dst[0] = dst[1] = dst[2] = 0;
                dst[3] = border_mode == 0 ? 0 : 255;
            }
        };
        auto tap8 = [&](float fx, float fy, uint8_t* dst) -> bool {
            const int64_t ix = static_cast<int64_t>(std::floor(fx));
            const int64_t iy = static_cast<int64_t>(std::floor(fy));
            if ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                 (ix < 0 || static_cast<uint64_t>(ix) >= lw)) ||
                (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                 (iy < 0 || static_cast<uint64_t>(iy) >= lh))) {
                border8(dst);
                return true;
            }
            return load_texel(level, wrap_index(fx, lw, wrap_u),
                              wrap_index(fy, lh, wrap_v), lane, layer, dst);
        };
        if (!lane_linear) {
            const float ux = u * static_cast<float>(lw);
            const float vy = v * static_cast<float>(lh);
            const int64_t ix = static_cast<int64_t>(std::floor(ux));
            const int64_t iy = static_cast<int64_t>(std::floor(vy));
            if ((wrap_u == abi::TEXTURE_ADDRESS_BORDER &&
                 (ix < 0 || static_cast<uint64_t>(ix) >= lw)) ||
                (wrap_v == abi::TEXTURE_ADDRESS_BORDER &&
                 (iy < 0 || static_cast<uint64_t>(iy) >= lh))) {
                border8(out);
                return true;
            }
            const uint32_t x = wrap_index(ux, lw, wrap_u);
            const uint32_t y = wrap_index(vy, lh, wrap_v);
            return load_texel(level, x, y, lane, layer, out);
        }
        const float fx = u * static_cast<float>(lw) - 0.5f;
        const float fy = v * static_cast<float>(lh) - 0.5f;
        const float x0f = std::floor(fx);
        const float y0f = std::floor(fy);
        const float tx = fx - x0f;
        const float ty = fy - y0f;
        uint8_t c00[4], c10[4], c01[4], c11[4];
        if (!tap8(x0f, y0f, c00) || !tap8(x0f + 1.0f, y0f, c10) ||
            !tap8(x0f, y0f + 1.0f, c01) ||
            !tap8(x0f + 1.0f, y0f + 1.0f, c11))
            return false;
        for (int c = 0; c < 4; ++c) {
            const float top = static_cast<float>(c00[c]) *
                                  (1.0f - tx) + static_cast<float>(c10[c]) * tx;
            const float bot = static_cast<float>(c01[c]) *
                                  (1.0f - tx) + static_cast<float>(c11[c]) * tx;
            out[c] = wrap_byte(top * (1.0f - ty) + bot * ty);
        }
        return true;
    };
    auto encode = [&](uint8_t c) -> uint32_t {
        if (integer_fmt) {
            if (format == abi::TEXTURE_FORMAT_RGBA8_SINT)
                return static_cast<uint32_t>(static_cast<int32_t>(
                    static_cast<int8_t>(c)));
            return c;
        }
        return srgb ? as_bits(tex::srgb8_to_linear(c))
                    : as_bits(static_cast<float>(c) / 255.0f);
    };
    auto border_word = [&](int channel) -> uint32_t {
        if (integer_fmt) {
            if (border_mode == 2) return 1;
            return channel == 3 && border_mode == 1 ? 1u : 0u;
        }
        if (border_mode == 2) return as_bits(1.0f);
        if (channel == 3) return border_mode == 0 ? as_bits(0.0f)
                                                  : as_bits(1.0f);
        return as_bits(0.0f);
    };

    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(mask & (1ull << lane))) continue;
        uint32_t r[4] = {0, 0, 0, 0};
        uint32_t layer = 0;
        cur_ms_sample = 0;
        if (op == aisa::tex::TLD) {
            int32_t x = 0, y = 0;
            uint32_t z = 0;
            int32_t lod = 0;
            if (has_shader_bias)
                lod = static_cast<int32_t>(w.r[shader_bias_reg][lane]);
            if (lod < 0 || static_cast<uint32_t>(lod) >= mips)
                return fault(ctx, w, pc, FaultCode::PageFault, lane,
                             "TLD lod " + std::to_string(lod) +
                                 " outside 0.." + std::to_string(mips - 1));
            const uint32_t lw = level_width(static_cast<uint32_t>(lod));
            const uint32_t lh = level_height(static_cast<uint32_t>(lod));
            const uint32_t ld = level_depth(static_cast<uint32_t>(lod));
            bool tld_border = false;
            if (cube) {
                const int32_t tap = static_cast<int32_t>(
                    w.r[(i.ra + 2) & 31][lane]);
                if (tap == 4) {
                    // Bounded cube/cube-array integer texel fetch:
                    // ra+0/1 signed (u,v), ra+6 signed flattened face/layer
                    // selector (0..5 cube, 0..6N-1 cube array).
                    const int32_t li = static_cast<int32_t>(
                        w.r[(i.ra + 6) & 31][lane]);
                    if (li < 0 || static_cast<uint32_t>(li) >= layer_count) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "TLD cube layer " +
                                         std::to_string(li) + " outside 0.." +
                                         std::to_string(layer_count - 1));
                    }
                    x = static_cast<int32_t>(w.r[i.ra][lane]);
                    y = static_cast<int32_t>(w.r[(i.ra + 1) & 31][lane]);
                    if (x < 0 || y < 0 ||
                        static_cast<uint32_t>(x) >= lw ||
                        static_cast<uint32_t>(y) >= lh) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "TLD texel (" + std::to_string(x) + "," +
                                         std::to_string(y) + ") outside " +
                                         std::to_string(lw) + "x" +
                                         std::to_string(lh));
                    }
                    layer = static_cast<uint32_t>(li);
                } else {
                    if (tap < 0 || tap > 3) {
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "cube TLD tap selector " +
                                         std::to_string(tap) +
                                         " is outside 0..4 (4 = integer "
                                         "texel fetch)");
                    }
                    const uint32_t u_bits = w.r[i.ra][lane];
                    const uint32_t v_bits = w.r[(i.ra + 1) & 31][lane];
                    const uint32_t z_bits = w.r[(i.ra + 6) & 31][lane];
                    abi::TextureCubeCoord cc{};
                    if (!abi::texture_cube_map(u_bits, v_bits, z_bits, &cc)) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "cube direction is zero/NaN");
                    }
                    uint32_t cube_base = 0;
                    if (arrayed) {
                        const int32_t ci = static_cast<int32_t>(
                            w.r[(i.ra + 7) & 31][lane]);
                        const uint32_t cube_count =
                            layer_count / abi::TEXTURE_CUBE_FACES;
                        if (ci < 0 ||
                            static_cast<uint32_t>(ci) >= cube_count) {
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane,
                                         "TLD cube array index " +
                                             std::to_string(ci) +
                                             " outside 0.." +
                                             std::to_string(cube_count - 1));
                        }
                        cube_base = static_cast<uint32_t>(ci) *
                                    abi::TEXTURE_CUBE_FACES;
                    }
                    abi::TextureCubeTap ct;
                    if (non_seamless_cube) {
                        ct = abi::texture_cube_gather_tap_face(
                            cc.face, cc.s_q16, cc.t_q16, lw,
                            static_cast<uint32_t>(tap), wrap_u, wrap_v,
                            &tld_border);
                    } else {
                        ct = abi::texture_cube_gather_tap(
                            cc.face, cc.s_q16, cc.t_q16, lw,
                            static_cast<uint32_t>(tap));
                    }
                    x = static_cast<int32_t>(ct.x);
                    y = static_cast<int32_t>(ct.y);
                    layer = cube_base + ct.face;
                }
            } else {
                x = static_cast<int32_t>(w.r[i.ra][lane]);
                y = static_cast<int32_t>(w.r[(i.ra + 1) & 31][lane]);
                if (volume) {
                    const int32_t zz = static_cast<int32_t>(
                        w.r[(i.ra + 7) & 31][lane]);
                    if (zz < 0 || static_cast<uint32_t>(zz) >= ld) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "TLD z " + std::to_string(zz) +
                                         " outside 0.." +
                                         std::to_string(ld - 1));
                    }
                    z = static_cast<uint32_t>(zz);
                } else if (arrayed) {
                    const int32_t l = static_cast<int32_t>(
                        w.r[(i.ra + 7) & 31][lane]);
                    if (l < 0 || static_cast<uint32_t>(l) >= layer_count) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "TLD layer " + std::to_string(l) +
                                         " outside 0.." +
                                         std::to_string(layer_count - 1));
                    }
                    layer = static_cast<uint32_t>(l);
                } else if (ms) {
                    const int32_t s = static_cast<int32_t>(
                        w.r[(i.ra + 7) & 31][lane]);
                    if (s < 0 || static_cast<uint32_t>(s) >= ms_samples) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "TLD sample index " + std::to_string(s) +
                                         " outside 0.." +
                                         std::to_string(ms_samples - 1));
                    }
                    cur_ms_sample = static_cast<uint32_t>(s);
                }
                if (x < 0 || y < 0 ||
                    static_cast<uint32_t>(x) >= lw ||
                    static_cast<uint32_t>(y) >= lh) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TLD texel (" + std::to_string(x) + "," +
                                     std::to_string(y) + ") outside " +
                                     std::to_string(lw) + "x" +
                                     std::to_string(lh));
                }
            }
            if (tld_border) {
                if (raw_depth_tld) {
                    const bool white = border_mode == 2;
                    const uint32_t raw =
                        format == abi::TEXTURE_FORMAT_D32_SFLOAT
                            ? (white ? as_bits(1.0f) : 0u)
                            : (white ? cmp_max : 0u);
                    r[0] = raw;
                    r[1] = 0;
                    r[2] = 0;
                    r[3] = as_bits(1.0f);
                } else {
                    for (int n = 0; n < 4; ++n) r[n] = border_word(n);
                }
            } else if (raw_depth_tld) {
                uint32_t raw = 0;
                if (!load_raw(static_cast<uint32_t>(lod),
                              static_cast<uint32_t>(x),
                              static_cast<uint32_t>(y), lane, layer, &raw))
                    return false;
                r[0] = raw;
                r[1] = 0;
                r[2] = 0;
                r[3] = as_bits(1.0f);
            } else if (astc_hdr_f16) {
                uint32_t f[4] = {0, 0, 0, 0};
                if (!load_texel_f32(static_cast<uint32_t>(lod),
                                    static_cast<uint32_t>(x),
                                    static_cast<uint32_t>(y), lane, layer, f,
                                    z))
                    return false;
                for (int n = 0; n < 4; ++n) r[n] = f[n];
            } else {
                uint8_t c[4] = {0, 0, 0, 0};
                if (!load_texel(static_cast<uint32_t>(lod),
                                static_cast<uint32_t>(x),
                                static_cast<uint32_t>(y), lane, layer, c, z))
                    return false;
                for (int n = 0; n < 4; ++n) r[n] = encode(c[n]);
            }
        } else {
            const uint32_t raw_u_bits = w.r[i.ra][lane];
            const uint32_t raw_v_bits = w.r[(i.ra + 1) & 31][lane];
            const uint32_t raw_z_bits = w.r[(i.ra + 6) & 31][lane];
            const uint32_t raw_w_bits =
                volume ? w.r[(i.ra + 7) & 31][lane] : 0u;
            abi::TextureCubeCoord cube_coord{};
            bool cube_valid = true;
            if (cube) {
                cube_valid = abi::texture_cube_map(raw_u_bits, raw_v_bits,
                                                   raw_z_bits, &cube_coord);
                if (!cube_valid) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "cube direction is zero/NaN");
                }
                if (arrayed) {
                    uint32_t cube_index = 0;
                    const uint32_t bits = w.r[(i.ra + 7) & 31][lane];
                    const uint32_t cube_count =
                        layer_count / abi::TEXTURE_CUBE_FACES;
                    if (!abi::texture_layer_from_f32(bits, cube_count,
                                                     &cube_index)) {
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "cube array index 0x" +
                                         std::to_string(bits) +
                                         " is outside 0.." +
                                         std::to_string(cube_count - 1));
                    }
                    layer = cube_coord.face +
                            cube_index * abi::TEXTURE_CUBE_FACES;
                } else {
                    layer = cube_coord.face;
                }
            } else if (arrayed) {
                const uint32_t bits = w.r[(i.ra + 7) & 31][lane];
                if (!abi::texture_layer_from_f32(bits, layer_count, &layer)) {
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "TEX array layer coordinate 0x" +
                                     std::to_string(bits) +
                                     " is outside 0.." +
                                     std::to_string(layer_count - 1));
                }
            }
            const float raw_u = as_float(raw_u_bits);
            const float raw_v = as_float(raw_v_bits);
            const float raw_w = as_float(raw_w_bits);
            const uint32_t ref_reg =
                cube_grad_op           ? static_cast<uint32_t>(i.rc & 31)
                : op == aisa::tex::TEX_GRAD ? (i.ra + 6) & 31
                : op == aisa::tex::TXL    ? (i.ra + 3) & 31
                                          : (i.ra + 2) & 31;
            const uint32_t ref_bits = compare ? w.r[ref_reg][lane] : 0u;
            // CLAMP_TO_BORDER is resolved per filter tap below so linear/
            // anisotropic footprints near the edge blend with the border
            // color; nearest samples with a wholly outside coordinate take
            // the border tap in the sampler path.
            if (astc_hdr_f16) {
                const uint32_t qx = q16_coord(raw_u, wrap_u);
                const uint32_t qy = q16_coord(raw_v, wrap_v);
                const uint32_t qz =
                    volume ? q16_coord(raw_w, wrap_w) : 0u;
                auto clamp_idx = [](uint64_t v, uint32_t n) -> uint32_t {
                    const uint32_t i = static_cast<uint32_t>(v);
                    return i >= n ? n - 1u : i;
                };
                const uint32_t xh = clamp_idx(
                    (static_cast<uint64_t>(qx) * width) >> 16, width);
                const uint32_t yh = clamp_idx(
                    (static_cast<uint64_t>(qy) * height) >> 16, height);
                const uint32_t zh = volume
                    ? clamp_idx((static_cast<uint64_t>(qz) * depth) >> 16,
                                depth)
                    : 0u;
                uint32_t f[4] = {0, 0, 0, 0};
                if (!load_texel_f32(0, xh, yh, lane, layer, f, zh))
                    return false;
                apply_swizzle_words(f, false);
                for (int n = 0; n < 4; ++n)
                    w.r[(i.rd + n) & 31][lane] = f[n];
                continue;
            }
            const float u = wrap_coord(raw_u, wrap_u);
            const float v = wrap_coord(raw_v, wrap_v);
            const bool exact = compare || aniso > 1 || arrayed || cube ||
                               volume || grad_op || integer_fmt ||
                               reduction != 0 ||
                               wrap_u == abi::TEXTURE_ADDRESS_BORDER ||
                               wrap_v == abi::TEXTURE_ADDRESS_BORDER ||
                               wrap_w == abi::TEXTURE_ADDRESS_BORDER ||
                               wrap_u ==
                                   abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE ||
                               wrap_v ==
                                   abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE ||
                               wrap_w ==
                                   abi::TEXTURE_ADDRESS_MIRROR_CLAMP_TO_EDGE;
            const uint32_t qu =
                cube ? cube_coord.s_q16
                     : (wrap_u == abi::TEXTURE_ADDRESS_BORDER
                            ? border_q16_bits(raw_u)
                            : q16_coord(raw_u, wrap_u));
            const uint32_t qv =
                cube ? cube_coord.t_q16
                     : (wrap_v == abi::TEXTURE_ADDRESS_BORDER
                            ? border_q16_bits(raw_v)
                            : q16_coord(raw_v, wrap_v));
            const uint32_t qw =
                volume ? (wrap_w == abi::TEXTURE_ADDRESS_BORDER
                              ? border_q16_bits(raw_w)
                              : q16_coord(raw_w, wrap_w))
                       : 0u;
            (void)cube_valid;
            int64_t lq = 0;
            bool magnify = true;
            uint32_t eff_uv_taps = aniso;
            uint32_t eff_w_taps = 1;
            bool ellipse = false;
            int32_t ecos = 65536, esin = 0;
            if (grad_op) {
                if (aniso <= 1) {
                    const uint64_t da =
                        scaled_deriv(w.r[(i.ra + 2) & 31][lane], width);
                    const uint64_t db =
                        scaled_deriv(w.r[(i.ra + 3) & 31][lane], height);
                    const uint64_t dc =
                        scaled_deriv(w.r[(i.ra + 4) & 31][lane], width);
                    const uint64_t dd =
                        scaled_deriv(w.r[(i.ra + 5) & 31][lane], height);
                    uint64_t rho =
                        std::max(std::max(da, db), std::max(dc, dd));
                    if (volume) {
                        const uint64_t de = scaled_deriv(
                            w.r[i.rc & 31][lane], depth);
                        const uint64_t df = scaled_deriv(
                            w.r[(i.rc + 1) & 31][lane], depth);
                        rho = std::max(rho, std::max(de, df));
                    }
                    lq = lod_from_rho(rho);
                    magnify = rho <= (1ull << 16);
                    eff_uv_taps = 1;
                    eff_w_taps = 1;
                } else {
                    const int32_t da = abi::texture_scaled_deriv_signed(
                        w.r[(i.ra + 2) & 31][lane], width);
                    const int32_t db = abi::texture_scaled_deriv_signed(
                        w.r[(i.ra + 3) & 31][lane], height);
                    const int32_t dc = abi::texture_scaled_deriv_signed(
                        w.r[(i.ra + 4) & 31][lane], width);
                    const int32_t dd = abi::texture_scaled_deriv_signed(
                        w.r[(i.ra + 5) & 31][lane], height);
                    auto absv = [](int32_t v) -> uint64_t {
                        return v < 0
                                   ? static_cast<uint64_t>(
                                         -static_cast<int64_t>(v))
                                   : static_cast<uint64_t>(v);
                    };
                    uint64_t maxd = std::max(std::max(absv(da), absv(db)),
                                             std::max(absv(dc), absv(dd)));
                    if (volume) {
                        const int32_t de = abi::texture_scaled_deriv_signed(
                            w.r[i.rc & 31][lane], depth);
                        const int32_t df = abi::texture_scaled_deriv_signed(
                            w.r[(i.rc + 1) & 31][lane], depth);
                        maxd = std::max(maxd, std::max(absv(de), absv(df)));
                        const auto vol = abi::texture_aniso_volume(
                            da, db, dc, dd, de, df, aniso,
                            abi::texture_aniso_budget(min_linear ? 1u : 0u));
                        lq = lod_from_rho(vol.minor_len_q16);
                        eff_uv_taps = vol.uv_taps;
                        eff_w_taps = vol.w_taps;
                        ellipse = true;
                        ecos = vol.cos_q16;
                        esin = vol.sin_q16;
                    } else {
                        const auto ep = abi::texture_aniso_ellipse(
                            da, db, dc, dd, aniso);
                        lq = lod_from_rho(ep.minor_len_q16);
                        eff_uv_taps = ep.taps;
                        eff_w_taps = 1;
                        ellipse = true;
                        ecos = ep.cos_q16;
                        esin = ep.sin_q16;
                    }
                    magnify = maxd <= (1ull << 16);
                }
            } else if (op == aisa::tex::TXL) {
                float lodf = as_float(w.r[(i.ra + 2) & 31][lane]);
                if (!std::isfinite(lodf)) lodf = 0.0f;
                magnify = lodf <= 0.0f;
                lodf = std::min(std::max(lodf, 0.0f), 32.0f);
                lq = static_cast<int64_t>(std::floor(lodf * 65536.0f));
            }
            if (volume && !grad_op && aniso > 1) {
                // G6.6p fixed-axis volume anisotropy: no W derivative, so
                // the bounded contract caps UV taps by the raw-tap budget.
                const auto vol = abi::texture_aniso_volume_fixed(
                    aniso, abi::texture_aniso_budget(min_linear ? 1u : 0u));
                eff_uv_taps = vol.uv_taps;
                eff_w_taps = vol.w_taps;
                ellipse = false;
                ecos = 65536;
                esin = 0;
            }
            if (magnify) {
                // Anisotropic multi-tap reconstruction applies only during
                // minification; magnification collapses to the mag filter.
                eff_uv_taps = 1;
                eff_w_taps = 1;
                ellipse = false;
                ecos = 65536;
                esin = 0;
            }
            const bool eff_linear = magnify ? mag_linear : min_linear;
            lane_linear = eff_linear;
            if (has_shader_bias)
                lq += shader_bias_q16(w.r[shader_bias_reg][lane]);
            lq += static_cast<int64_t>(bias_q44) * 4096;
            {
                const uint64_t max_lod_q16 =
                    static_cast<uint64_t>(mips - 1) << 16;
                const uint64_t lo_u =
                    std::min<uint64_t>(
                        static_cast<uint64_t>(min_lod_q8) << 8,
                        max_lod_q16);
                const uint64_t hi_u =
                    std::min<uint64_t>(
                        static_cast<uint64_t>(max_lod_q8) << 8,
                        max_lod_q16);
                const int64_t lo = static_cast<int64_t>(lo_u);
                const int64_t hi = static_cast<int64_t>(hi_u);
                lq = std::min(std::max(lq, std::min(lo, hi)), hi);
            }
            uint8_t c[4] = {0, 0, 0, 0};
            if (trilinear) {
                const uint32_t a = static_cast<uint32_t>(lq >> 16);
                uint32_t wgt = static_cast<uint32_t>(lq & 0xffff);
                const uint32_t b = std::min(a + 1, mips - 1);
                if (a == b) wgt = 0;
                if (exact) {
                    const auto ca = exact_aniso(a, qu, qv, lane, layer,
                                                ellipse, ecos, esin,
                                                eff_uv_taps, eff_w_taps,
                                                ref_bits, qw);
                    const auto cb = exact_aniso(b, qu, qv, lane, layer,
                                                ellipse, ecos, esin,
                                                eff_uv_taps, eff_w_taps,
                                                ref_bits, qw);
                    if (reduction != 0) {
                        for (int n = 0; n < 4; ++n) {
                            if (wgt == 0) {
                                c[n] = ca[n];
                            } else if (reduction ==
                                       abi::TEXTURE_REDUCTION_MIN) {
                                c[n] = std::min(ca[n], cb[n]);
                            } else {
                                c[n] = std::max(ca[n], cb[n]);
                            }
                        }
                    } else {
                        for (int n = 0; n < 4; ++n)
                            c[n] = static_cast<uint8_t>(
                                (ca[n] * (65536 - wgt) + cb[n] * wgt +
                                 32768) >>
                                16);
                    }
                } else {
                    uint8_t ca[4], cb[4];
                    if (!filtered8(a, u, v, lane, layer, ca) ||
                        !filtered8(b, u, v, lane, layer, cb))
                        return false;
                    for (int n = 0; n < 4; ++n)
                        c[n] = static_cast<uint8_t>(
                            (ca[n] * (65536 - wgt) + cb[n] * wgt + 32768) >>
                            16);
                }
            } else {
                const uint32_t mip = std::min<uint32_t>(
                    static_cast<uint32_t>((lq + 0x8000) >> 16), mips - 1);
                if (exact) {
                    const auto e = exact_aniso(mip, qu, qv, lane, layer,
                                               ellipse, ecos, esin,
                                               eff_uv_taps, eff_w_taps,
                                               ref_bits, qw);
                    for (int n = 0; n < 4; ++n) c[n] = e[n];
                } else if (!filtered8(mip, u, v, lane, layer, c)) {
                    return false;
                }
            }
            for (int n = 0; n < 4; ++n) r[n] = encode(c[n]);
        }
        // Raw-depth TLD exposes the unswizzled depth word in channel 0 so the
        // compiler evaluates DrefGather's compare before applying the view
        // component swizzle to the compare result.
        if (!raw_depth_tld) apply_swizzle_words(r, integer_fmt);
        for (int n = 0; n < 4; ++n) w.r[(i.rd + n) & 31][lane] = r[n];
    }
    return true;
}


}  // namespace aurora
