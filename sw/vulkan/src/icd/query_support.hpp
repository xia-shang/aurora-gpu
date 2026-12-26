// Query pool helpers shared by the Vulkan 1.1 query command paths.
//
// These routines keep the multi-view query index arithmetic, active-range
// overlap tests and result buffer alignment rules in one place instead of
// growing the loader-facing ICD entry points.
#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>

namespace aurora::query {

inline uint32_t popcount_u32(uint32_t value) {
    uint32_t n = 0;
    while (value) {
        value &= value - 1u;
        ++n;
    }
    return n;
}

// Vulkan multiview query operations consume one query per view bit.  Outside
// multiview (zero view mask) a query consumes exactly one pool entry.
inline uint32_t view_query_count(uint32_t view_mask) {
    const uint32_t n = popcount_u32(view_mask);
    return n ? n : 1u;
}

inline bool range_in_pool(uint32_t first, uint32_t count, uint32_t pool_count) {
    return first < pool_count && count <= pool_count - first;
}

inline bool ranges_overlap(uint32_t a_first, uint32_t a_count,
                           uint32_t b_first, uint32_t b_count) {
    if (a_count == 0 || b_count == 0) return false;
    return a_first < b_first + b_count && b_first < a_first + a_count;
}

inline bool result_flags_known(VkQueryResultFlags flags) {
    const VkQueryResultFlags known =
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
        VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_PARTIAL_BIT;
    return (flags & ~known) == 0;
}

inline uint64_t result_value_bytes(VkQueryResultFlags flags) {
    return (flags & VK_QUERY_RESULT_64_BIT) ? 8u : 4u;
}

// vkGetQueryPoolResults alignment: pData is aligned to the result value size,
// and a multi-query stride is a non-zero multiple of that size.
inline bool result_buffer_alignment_ok(VkQueryResultFlags flags,
                                       const void* data, VkDeviceSize stride,
                                       uint32_t query_count) {
    const uint64_t value_bytes = result_value_bytes(flags);
    if (reinterpret_cast<uintptr_t>(data) % value_bytes != 0) return false;
    if (query_count > 1 &&
        (stride == 0 || (stride % value_bytes) != 0))
        return false;
    return true;
}

// vkCmdCopyQueryPoolResults alignment: dstOffset is always aligned to the
// result value size, and a multi-query stride is a multiple of that size.
inline bool copy_result_alignment_ok(VkQueryResultFlags flags,
                                     VkDeviceSize dst_offset,
                                     VkDeviceSize stride,
                                     uint32_t query_count) {
    const uint64_t value_bytes = result_value_bytes(flags);
    if ((dst_offset % value_bytes) != 0) return false;
    if (query_count > 1 &&
        (stride == 0 || (stride % value_bytes) != 0))
        return false;
    return true;
}

}  // namespace aurora::query
