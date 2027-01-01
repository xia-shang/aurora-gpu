#include "ycbcr_format.hpp"

namespace aurora {
namespace ycbcr_icd {

namespace {

bool valid_swizzle(VkComponentSwizzle s) {
    return s == VK_COMPONENT_SWIZZLE_IDENTITY ||
           s == VK_COMPONENT_SWIZZLE_R || s == VK_COMPONENT_SWIZZLE_G ||
           s == VK_COMPONENT_SWIZZLE_B || s == VK_COMPONENT_SWIZZLE_A ||
           s == VK_COMPONENT_SWIZZLE_ZERO || s == VK_COMPONENT_SWIZZLE_ONE;
}

bool is_rgb_component_swizzle(VkComponentSwizzle s) {
    return s == VK_COMPONENT_SWIZZLE_IDENTITY ||
           s == VK_COMPONENT_SWIZZLE_R || s == VK_COMPONENT_SWIZZLE_G ||
           s == VK_COMPONENT_SWIZZLE_B;
}

}  // namespace

bool build_ycbcr_config(const VkSamplerYcbcrConversionCreateInfo* ci,
                        YcbcrConfig* config, std::string* error) {
    if (!ci || !config) {
        if (error) *error = "null conversion create info/config";
        return false;
    }
    if (!is_ycbcr_planar_format(ci->format)) {
        if (error)
            *error = "format " + std::to_string(static_cast<int>(ci->format)) +
                     " is not a supported multi-planar UNORM format";
        return false;
    }
    const VkSamplerYcbcrModelConversion model = ci->ycbcrModel;
    if (model != VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY &&
        model != VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY &&
        model != VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709 &&
        model != VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601 &&
        model != VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020) {
        if (error)
            *error = "invalid ycbcrModel " +
                     std::to_string(static_cast<int>(model));
        return false;
    }
    if (ci->ycbcrRange != VK_SAMPLER_YCBCR_RANGE_ITU_FULL &&
        ci->ycbcrRange != VK_SAMPLER_YCBCR_RANGE_ITU_NARROW) {
        if (error)
            *error = "invalid ycbcrRange " +
                     std::to_string(static_cast<int>(ci->ycbcrRange));
        return false;
    }
    if (ci->xChromaOffset != VK_CHROMA_LOCATION_COSITED_EVEN &&
        ci->xChromaOffset != VK_CHROMA_LOCATION_MIDPOINT) {
        if (error)
            *error = "invalid xChromaOffset " +
                     std::to_string(static_cast<int>(ci->xChromaOffset));
        return false;
    }
    if (ci->yChromaOffset != VK_CHROMA_LOCATION_COSITED_EVEN &&
        ci->yChromaOffset != VK_CHROMA_LOCATION_MIDPOINT) {
        if (error)
            *error = "invalid yChromaOffset " +
                     std::to_string(static_cast<int>(ci->yChromaOffset));
        return false;
    }
    if (ci->chromaFilter != VK_FILTER_NEAREST &&
        ci->chromaFilter != VK_FILTER_LINEAR) {
        if (error)
            *error = "invalid chromaFilter " +
                     std::to_string(static_cast<int>(ci->chromaFilter));
        return false;
    }
    if (ci->forceExplicitReconstruction != VK_FALSE) {
        if (error)
            *error = "forceExplicitReconstruction requires the explicit "
                     "chroma reconstruction feature bit (not advertised)";
        return false;
    }
    const VkComponentMapping raw_cm = ci->components;
    if (!valid_swizzle(raw_cm.r) || !valid_swizzle(raw_cm.g) ||
        !valid_swizzle(raw_cm.b) || !valid_swizzle(raw_cm.a)) {
        if (error)
            *error = "invalid component swizzle (r=" +
                     std::to_string(static_cast<int>(raw_cm.r)) +
                     ", g=" + std::to_string(static_cast<int>(raw_cm.g)) +
                     ", b=" + std::to_string(static_cast<int>(raw_cm.b)) +
                     ", a=" + std::to_string(static_cast<int>(raw_cm.a)) + ")";
        return false;
    }
    // Explicit R/G/B/A mappings that select each component's own format
    // channel are semantically identical to VK_COMPONENT_SWIZZLE_IDENTITY.
    // Normalize them so downstream validation, config encoding and
    // conversion-equality checks treat both spellings identically.
    VkComponentMapping cm = raw_cm;
    if (cm.r == VK_COMPONENT_SWIZZLE_R) cm.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    if (cm.g == VK_COMPONENT_SWIZZLE_G) cm.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    if (cm.b == VK_COMPONENT_SWIZZLE_B) cm.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    if (cm.a == VK_COMPONENT_SWIZZLE_A) cm.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    const bool x_sub = ycbcr_x_subsampled(ci->format);
    const bool y_sub = ycbcr_y_subsampled(ci->format);
    if (x_sub || y_sub) {
        // VUID 02581..02585: 420/422 Y'CbCr conversion component mappings.
        if (cm.g != VK_COMPONENT_SWIZZLE_IDENTITY) {
            if (error)
                *error = "components.g must be identity for 420/422 formats";
            return false;
        }
        if (cm.a != VK_COMPONENT_SWIZZLE_IDENTITY &&
            cm.a != VK_COMPONENT_SWIZZLE_ONE &&
            cm.a != VK_COMPONENT_SWIZZLE_ZERO) {
            if (error)
                *error = "components.a must be identity/ONE/ZERO for 420/422 "
                         "formats";
            return false;
        }
        if (cm.r != VK_COMPONENT_SWIZZLE_IDENTITY &&
            cm.r != VK_COMPONENT_SWIZZLE_B) {
            if (error)
                *error = "components.r must be identity or B for 420/422 "
                         "formats";
            return false;
        }
        if (cm.b != VK_COMPONENT_SWIZZLE_IDENTITY &&
            cm.b != VK_COMPONENT_SWIZZLE_R) {
            if (error)
                *error = "components.b must be identity or R for 420/422 "
                         "formats";
            return false;
        }
        if ((cm.r == VK_COMPONENT_SWIZZLE_IDENTITY ||
             cm.b == VK_COMPONENT_SWIZZLE_IDENTITY) &&
            !(cm.r == VK_COMPONENT_SWIZZLE_IDENTITY &&
              cm.b == VK_COMPONENT_SWIZZLE_IDENTITY)) {
            if (error)
                *error = "components.r and components.b must both be identity "
                         "or both swap R/B for 420/422 formats";
            return false;
        }
    }
    const bool non_identity_model =
        model != VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
    if (non_identity_model) {
        // VUID 01655: R/G/B swizzles must correspond to real format
        // components (no ZERO/ONE/A substitution).
        if (!is_rgb_component_swizzle(cm.r) ||
            !is_rgb_component_swizzle(cm.g) ||
            !is_rgb_component_swizzle(cm.b)) {
            if (error)
                *error = "non-RGB-identity YCbCr models require R/G/B "
                         "component swizzles to select format R/G/B "
                         "components (no ZERO/ONE/A)";
            return false;
        }
    }
    if (ci->ycbcrRange == VK_SAMPLER_YCBCR_RANGE_ITU_NARROW) {
        // VUID 02748: narrow range requires >=8-bit R/G/B after swizzle; the
        // supported formats are all >=8-bit RGB, so ZERO/ONE/A cannot qualify.
        if (!is_rgb_component_swizzle(cm.r) ||
            !is_rgb_component_swizzle(cm.g) ||
            !is_rgb_component_swizzle(cm.b)) {
            if (error)
                *error = "ITU narrow range requires R/G/B swizzles to select "
                         "format R/G/B components (>=8-bit)";
            return false;
        }
    }
    YcbcrConfig cfg;
    cfg.format = ci->format;
    cfg.model = model;
    cfg.range = ci->ycbcrRange;
    cfg.components = cm;
    cfg.x_location = ci->xChromaOffset;
    cfg.y_location = ci->yChromaOffset;
    cfg.chroma_filter = ci->chromaFilter;
    cfg.force_explicit = false;
    uint32_t cw = static_cast<uint32_t>(model) &
                  aurora::ycbcr::TEXTURE_YCBCR_MODEL_MASK;
    if (ci->ycbcrRange == VK_SAMPLER_YCBCR_RANGE_ITU_NARROW)
        cw |= aurora::ycbcr::TEXTURE_YCBCR_FLAG_NARROW;
    if (ci->xChromaOffset == VK_CHROMA_LOCATION_COSITED_EVEN)
        cw |= aurora::ycbcr::TEXTURE_YCBCR_FLAG_X_COSITED;
    if (ci->yChromaOffset == VK_CHROMA_LOCATION_COSITED_EVEN)
        cw |= aurora::ycbcr::TEXTURE_YCBCR_FLAG_Y_COSITED;
    if (ci->chromaFilter == VK_FILTER_LINEAR)
        cw |= aurora::ycbcr::TEXTURE_YCBCR_FLAG_CHROMA_LINEAR;
    if (cm.a == VK_COMPONENT_SWIZZLE_ZERO)
        cw |= aurora::ycbcr::TEXTURE_YCBCR_FLAG_ALPHA_ZERO;
    cw |= static_cast<uint32_t>(cm.r) << 8;
    cw |= static_cast<uint32_t>(cm.g) << 11;
    cw |= static_cast<uint32_t>(cm.b) << 14;
    cw |= static_cast<uint32_t>(cm.a) << 17;
    cfg.config_word = cw;
    *config = cfg;
    return true;
}

}  // namespace ycbcr_icd
}  // namespace aurora
