// Query pool and conditional rendering entry points.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// Query pools (timestamp)
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateQueryPool(
    VkDevice device, const VkQueryPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkQueryPool* pQueryPool) {
    if (!valid_device(device) || !pCreateInfo || !pQueryPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO ||
        pCreateInfo->pNext != nullptr) {
        ICD_ERROR("vkCreateQueryPool: bad sType or unsupported pNext");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->flags != 0) {
        ICD_ERROR("vkCreateQueryPool: unsupported flags 0x%x",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (pCreateInfo->queryType != VK_QUERY_TYPE_TIMESTAMP &&
        pCreateInfo->queryType != VK_QUERY_TYPE_OCCLUSION &&
        pCreateInfo->queryType != VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        ICD_ERROR("vkCreateQueryPool: query type %d is not implemented; only "
                  "timestamp, occlusion and pipeline-statistics pools are "
                  "supported",
                  static_cast<int>(pCreateInfo->queryType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->queryCount == 0) {
        ICD_ERROR("vkCreateQueryPool: queryCount must be non-zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkQueryPipelineStatisticFlags stats = pCreateInfo->pipelineStatistics;
    if (pCreateInfo->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        if (!d->pipeline_statistics) {
            ICD_ERROR("vkCreateQueryPool: a pipeline-statistics pool requires "
                      "the core pipelineStatisticsQuery feature to be enabled "
                      "at device creation");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (stats == 0) {
            ICD_ERROR("vkCreateQueryPool: pipelineStatistics must enable at "
                      "least one statistic for a pipeline-statistics pool");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((stats & ~static_cast<VkQueryPipelineStatisticFlags>(
                         kPipelineStatisticAllMask)) != 0) {
            ICD_ERROR("vkCreateQueryPool: unsupported pipelineStatistics "
                      "flags 0x%x (supported mask 0x%x)",
                      static_cast<unsigned>(stats),
                      static_cast<unsigned>(kPipelineStatisticAllMask));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    } else if (stats != 0) {
        ICD_ERROR("vkCreateQueryPool: pipelineStatistics must be zero for "
                  "timestamp and occlusion query pools");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uint32_t words =
        pCreateInfo->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS
            ? pipeline_statistic_words(stats)
            : 1u;
    const uint64_t bytes = static_cast<uint64_t>(pCreateInfo->queryCount) *
                           static_cast<uint64_t>(words) * 8ull;
    if (bytes > kHeapSize) {
        ICD_ERROR("vkCreateQueryPool: query pool is too large");
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    std::string err;
    const uint64_t base = d->memory.allocate(static_cast<size_t>(bytes), 16,
                                             &err, false, true);
    if (!base) {
        ICD_ERROR("vkCreateQueryPool: %s", err.c_str());
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkQueryPool_T* q = new_obj_alloc<VkQueryPool_T>(pAllocator);
    if (!q) {
        std::string release_err;
        d->memory.release(base, &release_err);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    q->h.type = ObjType::QueryPool;
    q->device = d;
    q->type = pCreateInfo->queryType;
    q->count = pCreateInfo->queryCount;
    q->words = words;
    q->statistics = stats;
    q->base = base;
    q->available.assign(q->count, 0);
    *pQueryPool = reinterpret_cast<VkQueryPool>(q);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyQueryPool(
    VkDevice device, VkQueryPool queryPool,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !queryPool) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) return;
    if (q->device && q->base) {
        std::string err;
        q->device->memory.release(q->base, &err);
        q->base = 0;
    }
    free_obj(q);
}


extern "C" VKAPI_ATTR void VKAPI_CALL vkResetQueryPool(
    VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
    uint32_t queryCount) {
    if (!valid_device(device)) return;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->host_query_reset) {
        ICD_ERROR("vkResetQueryPool: the hostQueryReset feature was not "
                  "enabled on this device");
        return;
    }
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool) || q->device != d) {
        ICD_ERROR("vkResetQueryPool: invalid query pool");
        return;
    }
    if (!aurora::query::range_in_pool(firstQuery, queryCount, q->count)) {
        ICD_ERROR("vkResetQueryPool: range [%u, %u) is outside the %u-query "
                  "pool (firstQuery must be less than the pool queryCount)",
                  firstQuery, firstQuery + queryCount, q->count);
        return;
    }
    // Host query reset writes the same device-memory result slots and
    // availability state that vkCmdResetQueryPool resets: queries become
    // unavailable with a zero result.  SimBackend mirrors device memory into
    // the RTL image for subsequent commands, so the device-visible reset is
    // coherent on both backends.
    std::string err;
    const uint64_t slots =
        static_cast<uint64_t>(queryCount) * static_cast<uint64_t>(q->words);
    std::vector<uint64_t> zero(static_cast<size_t>(slots), 0);
    if (slots &&
        !q->device->memory.write(
            q->base + static_cast<uint64_t>(firstQuery) * q->words * 8ull,
            zero.data(), zero.size() * sizeof(uint64_t), &err)) {
        ICD_ERROR("vkResetQueryPool: %s", err.c_str());
        return;
    }
    for (uint32_t i = 0; i < queryCount; ++i) q->available[firstQuery + i] = 0;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkResetQueryPoolEXT(
    VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
    uint32_t queryCount) {
    vkResetQueryPool(device, queryPool, firstQuery, queryCount);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetQueryPoolResults(
    VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
    uint32_t queryCount, size_t dataSize, void* pData, VkDeviceSize stride,
    VkQueryResultFlags flags) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkGetQueryPoolResults: invalid query pool");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!aurora::query::range_in_pool(firstQuery, queryCount, q->count)) {
        ICD_ERROR("vkGetQueryPoolResults: range [%u, %u) is outside the "
                  "%u-query pool (firstQuery must be less than the pool "
                  "queryCount)",
                  firstQuery, firstQuery + queryCount, q->count);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (queryCount == 0) return VK_SUCCESS;
    if (!pData) return VK_ERROR_INITIALIZATION_FAILED;
    // Spec query result layout: each query is its packed 32/64-bit values
    // followed optionally by a same-width availability value; the element
    // stride applies only between queries (single-query stride may be zero).
    if (!aurora::query::result_flags_known(flags)) {
        ICD_ERROR("vkGetQueryPoolResults: unsupported flags 0x%x",
                  static_cast<unsigned>(flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool with_availability =
        (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    const bool wide = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    const bool partial = (flags & VK_QUERY_RESULT_PARTIAL_BIT) != 0;
    const bool wait = (flags & VK_QUERY_RESULT_WAIT_BIT) != 0;
    if (partial && q->type == VK_QUERY_TYPE_TIMESTAMP) {
        ICD_ERROR("vkGetQueryPoolResults: VK_QUERY_RESULT_PARTIAL_BIT is not "
                  "valid for timestamp query pools");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (!aurora::query::result_buffer_alignment_ok(flags, pData, stride,
                                                   queryCount)) {
        ICD_ERROR("vkGetQueryPoolResults: pData/stride alignment or "
                  "multi-query stride validation failed (stride %llu, count "
                  "%u, flags 0x%x)",
                  static_cast<unsigned long long>(stride), queryCount,
                  static_cast<unsigned>(flags));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const size_t value_bytes = wide ? 8u : 4u;
    const size_t result_bytes =
        static_cast<size_t>(q->words) * value_bytes;
    const size_t avail_bytes = with_availability ? value_bytes : 0u;
    const size_t elem_bytes = result_bytes + avail_bytes;
    if (queryCount > 1 && stride < elem_bytes) {
        ICD_ERROR("vkGetQueryPoolResults: stride %llu is smaller than the "
                  "%zu-byte result element",
                  static_cast<unsigned long long>(stride), elem_bytes);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (dataSize < stride * (queryCount - 1) + elem_bytes) {
        ICD_ERROR("vkGetQueryPoolResults: dataSize %zu is too small for %u "
                  "queries at stride %llu (element %zu bytes)",
                  dataSize, queryCount,
                  static_cast<unsigned long long>(stride), elem_bytes);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    bool all_available = true;
    for (uint32_t i = 0; i < queryCount; ++i) {
        const uint32_t index = firstQuery + i;
        uint8_t* out = static_cast<uint8_t*>(pData) +
                       static_cast<size_t>(i) * static_cast<size_t>(stride);
        const bool avail = q->available[index] != 0;
        all_available = all_available && avail;
        // If WAIT and PARTIAL are both clear, result values for unavailable
        // queries are not written; availability is still returned if asked.
        const bool write_values = avail || partial;
        uint64_t values[kPipelineStatisticCount] = {};
        if (write_values && avail) {
            std::string err;
            for (uint32_t w = 0; w < q->words; ++w) {
                const uint64_t at =
                    q->base + (static_cast<uint64_t>(index) * q->words + w) *
                                  8ull;
                if (!q->device->memory.read(at, &values[w], sizeof values[w],
                                            &err)) {
                    ICD_ERROR("vkGetQueryPoolResults: %s", err.c_str());
                    return VK_ERROR_DEVICE_LOST;
                }
            }
        } else if (write_values) {
            // PARTIAL on an unavailable query returns a well-defined
            // intermediate value (zero counters in the bounded synchronous
            // implementation) without exposing stale pool storage.
        }
        if (write_values) {
            for (uint32_t w = 0; w < q->words; ++w) {
                uint8_t* dst = out + static_cast<size_t>(w) * value_bytes;
                if (wide) {
                    std::memcpy(dst, &values[w], 8);
                } else {
                    const uint32_t lo = static_cast<uint32_t>(values[w]);
                    std::memcpy(dst, &lo, 4);
                }
            }
        }
        if (with_availability) {
            const uint64_t a = avail ? 1ull : 0ull;
            uint8_t* dst = out + result_bytes;
            if (wide) {
                std::memcpy(dst, &a, 8);
            } else {
                const uint32_t lo = static_cast<uint32_t>(a);
                std::memcpy(dst, &lo, 4);
            }
        }
    }
    if (all_available) return VK_SUCCESS;
    if (partial) return VK_SUCCESS;
    if (wait) {
        // Submission is synchronous, so an unwritten query can only mean the
        // writer has not been submitted yet. Report it instead of blocking
        // forever (the same policy as vkWaitForFences).
        ICD_WARN("vkGetQueryPoolResults: WAIT_BIT on a query that is not "
                 "yet written; returning VK_NOT_READY");
    }
    return VK_NOT_READY;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
    uint32_t queryCount) {
    if (!check_recording(commandBuffer, "vkCmdResetQueryPool")) return;
    if (reject_secondary_inside_render_pass(commandBuffer, "vkCmdResetQueryPool")) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkCmdResetQueryPool: invalid query pool");
        return;
    }
    if (commandBuffer->active_render_pass ||
        commandBuffer->active_dynamic_rendering) {
        ICD_ERROR("vkCmdResetQueryPool: a query pool cannot be reset inside a "
                  "render pass");
        return;
    }
    if (!aurora::query::range_in_pool(firstQuery, queryCount, q->count)) {
        ICD_ERROR("vkCmdResetQueryPool: range [%u, %u) is outside the %u-query "
                  "pool (firstQuery must be less than the pool queryCount)",
                  firstQuery, firstQuery + queryCount, q->count);
        return;
    }
    for (const ActiveQueryRecord& aq : commandBuffer->active_queries) {
        if (aq.pool == q &&
            aurora::query::ranges_overlap(aq.index, aq.query_count,
                                           firstQuery, queryCount)) {
            ICD_ERROR("vkCmdResetQueryPool: cannot reset an active query");
            return;
        }
    }
    Cmd c;
    c.kind = Cmd::Kind::ResetQueryPool;
    c.query_pool = q;
    c.query_index = firstQuery;
    c.query_count = queryCount;
    if (!validate_protected_record(commandBuffer, c,
                                   "vkCmdResetQueryPool"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
}

namespace aurora_icd {
bool timestamp_command_common(VkCommandBuffer commandBuffer,
                              VkPipelineStageFlags2 stage,
                              VkQueryPool queryPool, uint32_t query,
                              bool sync2, const char* api) {
    if (!check_recording(commandBuffer, api)) return false;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(commandBuffer->device);
    if (sync2 && !dev->synchronization2) {
        ICD_ERROR("%s: the synchronization2 feature must be enabled at "
                  "device creation", api);
        return false;
    }
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool) || q->device != dev) {
        ICD_ERROR("%s: invalid query pool", api);
        return false;
    }
    if (q->type != VK_QUERY_TYPE_TIMESTAMP) {
        ICD_ERROR("%s: only timestamp query pools are supported", api);
        return false;
    }
    if (!validate_sync2_stage_mask(dev, stage, api, "stage")) return false;
    if (stage == 0 || (stage & (stage - 1)) != 0) {
        ICD_ERROR("%s: stage 0x%llx must name exactly one pipeline stage",
                  api, static_cast<unsigned long long>(stage));
        return false;
    }
    // The legacy vkCmdWriteTimestamp form accepts VK_PIPELINE_STAGE_HOST_BIT
    // (CTS transfer_tests.host_stage_*); the synchronization2 timestamp2 form
    // keeps the bounded host-stage rejection covered by the sync2 negative
    // matrix.
    if (sync2 && (stage & VK_PIPELINE_STAGE_2_HOST_BIT)) {
        ICD_ERROR("%s: stage must not be the HOST stage", api);
        return false;
    }
    // Multiview render-pass timestamp writes consume N consecutive queries,
    // one per set view bit.  The bounded implementation writes the timestamp
    // to the first query and zero to the remaining queries in the range.
    const uint32_t view_mask = recording_view_mask(commandBuffer);
    const uint32_t query_count = aurora::query::view_query_count(view_mask);
    if (!aurora::query::range_in_pool(query, query_count, q->count)) {
        ICD_ERROR("%s: queries [%u, %u) are outside the %u-query pool", api,
                  query, query + query_count, q->count);
        return false;
    }
    Cmd c;
    c.kind = Cmd::Kind::WriteTimestamp;
    c.query_pool = q;
    c.query_index = query;
    c.query_count = query_count;
    c.timestamp_stage = stage;
    if (!validate_protected_record(commandBuffer, c, api)) return false;
    commandBuffer->cmds.push_back(std::move(c));
    return true;
}
}  // namespace aurora_icd

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp(
    VkCommandBuffer commandBuffer, VkPipelineStageFlagBits pipelineStage,
    VkQueryPool queryPool, uint32_t query) {
    aurora::trace::Span trace_span(
        "vkCmdWriteTimestamp",
        aurora::trace::Args()
            .num("stage", static_cast<int>(pipelineStage))
            .u64("queryPool", reinterpret_cast<uintptr_t>(queryPool))
            .num("query", query));
    timestamp_command_common(commandBuffer,
                             static_cast<VkPipelineStageFlags2>(pipelineStage),
                             queryPool, query, false, "vkCmdWriteTimestamp");
}

// G6.9b occlusion and core pipeline-statistics queries. Only occlusion and
// pipeline-statistics pools can be begun/ended; timestamp pools use
// vkCmdWriteTimestamp. Begin/end may be recorded inside a render
// pass/dynamic rendering, outside, or in primary/secondary command buffers.
// Per the Vulkan query rules a query must begin and end in the same subpass
// or both outside a render-pass instance (so an outside query may contain
// entire render-pass/dynamic-rendering instances). Queries cannot be nested
// or overlap another active query. Secondary command buffers inherit a
// primary active query at execution time; local secondary queries must begin
// and end in the same secondary.
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBeginQuery(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query,
    VkQueryControlFlags flags) {
    if (!check_recording(commandBuffer, "vkCmdBeginQuery")) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkCmdBeginQuery: invalid query pool");
        return;
    }
    if (q->type != VK_QUERY_TYPE_OCCLUSION &&
        q->type != VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        ICD_ERROR("vkCmdBeginQuery: query type %d is not an occlusion or "
                  "pipeline-statistics pool (timestamp queries use "
                  "vkCmdWriteTimestamp)",
                  static_cast<int>(q->type));
        return;
    }
    if (flags & ~VK_QUERY_CONTROL_PRECISE_BIT) {
        ICD_ERROR("vkCmdBeginQuery: unsupported control flags 0x%x",
                  static_cast<unsigned>(flags));
        return;
    }
    if ((flags & VK_QUERY_CONTROL_PRECISE_BIT) != 0) {
        if (q->type != VK_QUERY_TYPE_OCCLUSION) {
            ICD_ERROR("vkCmdBeginQuery: VK_QUERY_CONTROL_PRECISE_BIT is only "
                      "valid for occlusion query pools");
            return;
        }
        if (!commandBuffer->device ||
            !commandBuffer->device->occlusion_query_precise) {
            ICD_ERROR("vkCmdBeginQuery: VK_QUERY_CONTROL_PRECISE_BIT "
                      "requires the occlusionQueryPrecise feature to be "
                      "enabled at device creation");
            return;
        }
    }
    const uint32_t view_mask = recording_view_mask(commandBuffer);
    const uint32_t query_count = aurora::query::view_query_count(view_mask);
    if (!aurora::query::range_in_pool(query, query_count, q->count)) {
        ICD_ERROR("vkCmdBeginQuery: queries [%u, %u) are outside the %u-query "
                  "pool",
                  query, query + query_count, q->count);
        return;
    }
    const int slot_idx = query_type_slot(q->type);
    ActiveQueryRecord& aq = commandBuffer->active_queries[slot_idx];
    if (aq.pool) {
        if (aq.pool == q && aq.index == query) {
            ICD_ERROR("vkCmdBeginQuery: nested begin of active %s query %u",
                      query_type_label(q->type), query);
        } else if (aq.pool == q) {
            ICD_ERROR("vkCmdBeginQuery: overlapping same-pool %s query begin "
                      "(query %u is active; the bounded path supports one "
                      "active query per query type)",
                      query_type_label(q->type), aq.index);
        } else {
            ICD_ERROR("vkCmdBeginQuery: a second concurrently active %s query "
                      "is outside the bounded one-active-query-per-type path "
                      "(query %u from another pool is active)",
                      query_type_label(q->type), aq.index);
        }
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::BeginQuery;
    c.query_pool = q;
    c.query_index = query;
    c.query_count = query_count;
    c.query_flags = flags;
    if (!validate_protected_record(commandBuffer, c, "vkCmdBeginQuery"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
    aq.pool = q;
    aq.index = query;
    aq.query_count = query_count;
    aq.flags = flags;
    aq.scope = recording_query_scope(commandBuffer);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdEndQuery(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t query) {
    if (!check_recording(commandBuffer, "vkCmdEndQuery")) return;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool)) {
        ICD_ERROR("vkCmdEndQuery: invalid query pool");
        return;
    }
    if (q->type != VK_QUERY_TYPE_OCCLUSION &&
        q->type != VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        ICD_ERROR("vkCmdEndQuery: query type %d is not an occlusion or "
                  "pipeline-statistics pool",
                  static_cast<int>(q->type));
        return;
    }
    if (!aurora::query::range_in_pool(query, 1u, q->count)) {
        ICD_ERROR("vkCmdEndQuery: query %u is outside the %u-query pool",
                  query, q->count);
        return;
    }
    const int slot_idx = query_type_slot(q->type);
    ActiveQueryRecord& aq = commandBuffer->active_queries[slot_idx];
    if (!aq.pool) {
        ICD_ERROR("vkCmdEndQuery: no active query of type %s (query %u has "
                  "no matching vkCmdBeginQuery)",
                  query_type_label(q->type), query);
        return;
    }
    if (aq.pool != q || aq.index != query) {
        ICD_ERROR("vkCmdEndQuery: query %u does not match the active %s query "
                  "%u from %s",
                  query, query_type_label(q->type), aq.index,
                  aq.pool == q ? "the same pool" : "another pool");
        return;
    }
    if (aq.scope != recording_query_scope(commandBuffer)) {
        ICD_ERROR("vkCmdEndQuery: query %u must begin and end in the same "
                  "render-pass subpass or dynamic-rendering scope, or both "
                  "outside a render pass", query);
        return;
    }
    Cmd c;
    c.kind = Cmd::Kind::EndQuery;
    c.query_pool = q;
    c.query_index = query;
    c.query_count = aq.query_count;
    if (!validate_protected_record(commandBuffer, c, "vkCmdEndQuery"))
        return;
    commandBuffer->cmds.push_back(std::move(c));
    aq = ActiveQueryRecord{};
}

// G6.9c conditional rendering. VK_EXT_conditional_rendering reads a 32-bit
// predicate from the bound buffer at offset; nonzero runs (zero skips) and the
// inverted bit flips the decision. The condition must not be nested, must be
// paired with vkCmdEndConditionalRenderingEXT, and may not span a render-pass
// or dynamic-rendering boundary. Conditional rendering commands are valid in
// primary command buffers and in bounded render-pass, dynamic-rendering and
// non-rendering secondary command buffers; a local secondary region must both
// begin and end in that secondary and executes in recorded order through the
// same backend/CP conditional path.
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdBeginConditionalRenderingEXT(
    VkCommandBuffer commandBuffer,
    const VkConditionalRenderingBeginInfoEXT* pConditionalRenderingBegin) {
    if (!check_recording(commandBuffer, "vkCmdBeginConditionalRenderingEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    VkDevice_T* dev = cb->device;
    if (!dev || !dev->conditional_rendering) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: requires the "
                  "VK_EXT_conditional_rendering extension and "
                  "conditionalRendering feature to be enabled at device "
                  "creation");
        return;
    }
    if (!pConditionalRenderingBegin ||
        pConditionalRenderingBegin->sType !=
            VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT ||
        pConditionalRenderingBegin->pNext != nullptr) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: bad or null "
                  "pConditionalRenderingBegin (or unsupported pNext chain)");
        return;
    }
    if (cb->active_conditional) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: nested conditional "
                  "rendering is not allowed");
        return;
    }
    VkBuffer_T* b =
        reinterpret_cast<VkBuffer_T*>(pConditionalRenderingBegin->buffer);
    if (!is_obj(&b->h, ObjType::Buffer) || b->device != dev) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: invalid predicate "
                  "buffer");
        return;
    }
    if (!b->bound || !b->device_address) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: predicate buffer is not "
                  "bound to device memory");
        return;
    }
    if (!(b->usage & VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT)) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: predicate buffer was "
                  "not created with VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT"
                  "_EXT");
        return;
    }
    const VkDeviceSize off = pConditionalRenderingBegin->offset;
    if (off % 4 != 0) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: predicate offset %llu "
                  "must be 4-byte aligned",
                  static_cast<unsigned long long>(off));
        return;
    }
    if (off > b->size || sizeof(uint32_t) > b->size - off) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: predicate range "
                  "[%llu, +4) is outside the %llu-byte buffer",
                  static_cast<unsigned long long>(off),
                  static_cast<unsigned long long>(b->size));
        return;
    }
    const VkConditionalRenderingFlagsEXT flags =
        pConditionalRenderingBegin->flags;
    if (flags & ~VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) {
        ICD_ERROR("vkCmdBeginConditionalRenderingEXT: unsupported flags 0x%x "
                  "(only the inverted bit is implemented)",
                  static_cast<unsigned>(flags));
        return;
    }
    aurora::trace::Span trace_span(
        "vkCmdBeginConditionalRenderingEXT",
        aurora::trace::Args()
            .u64("buffer", reinterpret_cast<uintptr_t>(b))
            .u64("offset", off)
            .num("inverted",
                 (flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) ? 1 : 0));
    Cmd c;
    c.kind = Cmd::Kind::BeginConditionalRendering;
    c.cond_buffer = b;
    c.cond_offset = off;
    c.cond_inverted =
        (flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;
    if (!validate_protected_record(
            cb, c, "vkCmdBeginConditionalRenderingEXT"))
        return;
    cb->cmds.push_back(std::move(c));
    cb->active_conditional = true;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkCmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer) {
    if (!check_recording(commandBuffer, "vkCmdEndConditionalRenderingEXT"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    if (!cb->device || !cb->device->conditional_rendering) {
        ICD_ERROR("vkCmdEndConditionalRenderingEXT: requires the "
                  "VK_EXT_conditional_rendering extension and "
                  "conditionalRendering feature to be enabled at device "
                  "creation");
        return;
    }
    if (!cb->active_conditional) {
        ICD_ERROR("vkCmdEndConditionalRenderingEXT: no conditional rendering "
                  "is active");
        return;
    }
    aurora::trace::Span trace_span(
        "vkCmdEndConditionalRenderingEXT", aurora::trace::Args());
    Cmd c;
    c.kind = Cmd::Kind::EndConditionalRendering;
    cb->cmds.push_back(std::move(c));
    cb->active_conditional = false;
}

// Copy query pool results into a device buffer. The conditional-rendering
// end-to-end test uses this to feed a previous occlusion-query result to
// vkCmdBeginConditionalRenderingEXT without a host round trip.
extern "C" VKAPI_ATTR void VKAPI_CALL vkCmdCopyQueryPoolResults(
    VkCommandBuffer commandBuffer, VkQueryPool queryPool,
    uint32_t firstQuery, uint32_t queryCount, VkBuffer dstBuffer,
    VkDeviceSize dstOffset, VkDeviceSize stride, VkQueryResultFlags flags) {
    if (!check_recording(commandBuffer, "vkCmdCopyQueryPoolResults")) return;
    if (reject_secondary_inside_render_pass(commandBuffer,
                                            "vkCmdCopyQueryPoolResults"))
        return;
    VkCommandBuffer_T* cb = commandBuffer;
    VkDevice_T* dev = cb->device;
    VkQueryPool_T* q = reinterpret_cast<VkQueryPool_T*>(queryPool);
    if (!is_obj(&q->h, ObjType::QueryPool) || q->device != dev) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: invalid query pool");
        return;
    }
    if (!aurora::query::range_in_pool(firstQuery, queryCount, q->count)) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: range [%u, %u) is outside the "
                  "%u-query pool (firstQuery must be less than the pool "
                  "queryCount)",
                  firstQuery, firstQuery + queryCount, q->count);
        return;
    }
    for (const ActiveQueryRecord& aq : cb->active_queries) {
        if (aq.pool == q &&
            aurora::query::ranges_overlap(aq.index, aq.query_count,
                                           firstQuery, queryCount)) {
            ICD_ERROR("vkCmdCopyQueryPoolResults: cannot copy an active "
                      "query");
            return;
        }
    }
    VkBuffer_T* dst = reinterpret_cast<VkBuffer_T*>(dstBuffer);
    if (!is_obj(&dst->h, ObjType::Buffer) || dst->device != dev) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: invalid destination buffer");
        return;
    }
    if (!dst->bound) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: destination buffer is not bound "
                  "to device memory");
        return;
    }
    if ((dst->usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) == 0) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: destination buffer was not "
                  "created with VK_BUFFER_USAGE_TRANSFER_DST_BIT");
        return;
    }
    if (!aurora::query::result_flags_known(flags)) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: unsupported flags 0x%x",
                  static_cast<unsigned>(flags));
        return;
    }
    if ((flags & VK_QUERY_RESULT_PARTIAL_BIT) != 0 &&
        q->type == VK_QUERY_TYPE_TIMESTAMP) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: VK_QUERY_RESULT_PARTIAL_BIT is "
                  "not valid for timestamp query pools");
        return;
    }
    if (!aurora::query::copy_result_alignment_ok(flags, dstOffset, stride,
                                                 queryCount)) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: destination offset %llu / "
                  "stride %llu alignment or multi-query stride validation "
                  "failed (count %u, flags 0x%x)",
                  static_cast<unsigned long long>(dstOffset),
                  static_cast<unsigned long long>(stride), queryCount,
                  static_cast<unsigned>(flags));
        return;
    }
    const bool wide = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    const bool with_avail =
        (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    const uint64_t value_bytes = wide ? 8u : 4u;
    const uint64_t result_bytes =
        static_cast<uint64_t>(q->words) * value_bytes;
    const uint64_t avail_bytes = with_avail ? value_bytes : 0u;
    const uint64_t elem_bytes = result_bytes + avail_bytes;
    if (queryCount > 1 && stride < elem_bytes) {
        ICD_ERROR("vkCmdCopyQueryPoolResults: stride %llu is smaller than the "
                  "%llu-byte result element",
                  static_cast<unsigned long long>(stride),
                  static_cast<unsigned long long>(elem_bytes));
        return;
    }
    if (queryCount > 0) {
        const uint64_t bytes =
            stride * static_cast<uint64_t>(queryCount - 1) + elem_bytes;
        if (dstOffset > dst->size || bytes > dst->size - dstOffset) {
            ICD_ERROR("vkCmdCopyQueryPoolResults: destination range "
                      "[%llu, +%llu) is outside the %llu-byte buffer",
                      static_cast<unsigned long long>(dstOffset),
                      static_cast<unsigned long long>(bytes),
                      static_cast<unsigned long long>(dst->size));
            return;
        }
    }
    Cmd c;
    c.kind = Cmd::Kind::CopyQueryPoolResults;
    c.query_pool = q;
    c.query_index = firstQuery;
    c.query_count = queryCount;
    c.query_dst = dst;
    c.query_dst_offset = dstOffset;
    c.query_stride = stride;
    c.query_result_flags = flags;
    if (!validate_protected_record(
            cb, c, "vkCmdCopyQueryPoolResults"))
        return;
    cb->cmds.push_back(std::move(c));
}
