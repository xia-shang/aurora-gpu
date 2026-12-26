// Raw-memory alias conversion helpers for mutable-format BGRA8 views.
//
// The bounded ICD stores B8G8R8A8_UNORM images in its canonical RGBA8 byte
// order internally and swaps R/B on buffer<->image transfers.  A mutable view
// whose format differs in BGRA-ness from the image format observes the raw
// memory layout instead: compatible 4-byte texel classes reinterpret the same
// bytes, which swaps byte 0 (R/B) and byte 2 (B/R) at the view boundary.
#ifndef AURORA_VULKAN_FORMAT_VIEW_ALIAS_HPP
#define AURORA_VULKAN_FORMAT_VIEW_ALIAS_HPP

#include <cstdint>
#include <cstddef>
#include <utility>

namespace aurora_icd_alias {

inline uint32_t swap_rb_word(uint32_t w) {
    return (w & 0xFF00FF00u) | ((w & 0x000000FFu) << 16) |
           ((w >> 16) & 0x000000FFu);
}

inline void swap_rb_bytes(uint8_t* p) {
    const uint8_t t = p[0];
    p[0] = p[2];
    p[2] = t;
}

inline void swap_rb_row(uint8_t* row, uint32_t texels) {
    for (uint32_t i = 0; i < texels; ++i)
        swap_rb_bytes(row + static_cast<size_t>(i) * 4);
}

inline uint32_t swap_rb_mask(uint32_t mask) {
    return (mask & ~0x5u) | ((mask & 1u) << 2) | ((mask & 4u) >> 2);
}

}  // namespace aurora_icd_alias

#endif  // AURORA_VULKAN_FORMAT_VIEW_ALIAS_HPP
