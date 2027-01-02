// Queue submission, fences/semaphores/events, and external FD sync entry points.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

namespace {
void destroy_pending_jobs_locked(VkDevice_T* d);
}  // namespace

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device)) return;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    {
        std::lock_guard<std::mutex> lock(d->submit_mutex);
        destroy_pending_jobs_locked(d);
    }
    std::string scratch_err;
    if (d->robust_load_addr)
        d->memory.release(d->robust_load_addr, &scratch_err);
    if (d->robust_store_addr)
        d->memory.release(d->robust_store_addr, &scratch_err);
    if (d->zero_texel_addr)
        d->memory.release(d->zero_texel_addr, &scratch_err);
    if (d->memory.live_allocations() != 0) {
        ICD_WARN("vkDestroyDevice: %zu device memory allocation(s) were not "
                 "freed",
                 d->memory.live_allocations());
    }
    {
        const uint64_t leaked_vk_bytes =
            d->device_memory_live_bytes.exchange(0, std::memory_order_relaxed);
        if (leaked_vk_bytes != 0) {
            g_device_memory_live_bytes.fetch_sub(
                leaked_vk_bytes, std::memory_order_relaxed);
        }
    }
    {
        std::lock_guard<std::recursive_mutex> lock(d->descriptor_mutex);
        for (VkDescriptorUpdateTemplate_T* t :
             d->descriptor_update_templates) {
            if (t && is_obj(&t->h, ObjType::DescriptorUpdateTemplate)) {
                t->device = nullptr;
                free_obj(t);
            }
        }
        d->descriptor_update_templates.clear();
    }
    for (VkPipelineLayout_T* l : d->retired_pipeline_layouts) {
        for (VkDescriptorSetLayout_T* sl : l->set_layouts)
            release_descriptor_set_layout_ref(sl);
        l->set_layouts.clear();
        free_obj_force(l);
    }
    d->retired_pipeline_layouts.clear();
    free_obj(d);
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    const bool valid = valid_device(device);
    PFN_vkVoidFunction fn =
        valid ? lookup_device(reinterpret_cast<VkDevice_T*>(device), pName)
              : nullptr;
    if (fn && valid && pName &&
        (std::strcmp(pName, "vkCmdPushDescriptorSetKHR") == 0 ||
         std::strcmp(pName, "vkCmdPushDescriptorSet2KHR") == 0 ||
         std::strcmp(pName, "vkCmdPushDescriptorSetWithTemplateKHR") == 0 ||
         std::strcmp(pName, "vkCmdPushDescriptorSetWithTemplate2KHR") == 0)) {
        const VkDevice_T* d = reinterpret_cast<const VkDevice_T*>(device);
        if (!d->enabled_extensions.count("VK_KHR_push_descriptor"))
            fn = nullptr;
        if (fn &&
            (std::strcmp(pName,
                         "vkCmdPushDescriptorSetWithTemplateKHR") == 0 ||
             std::strcmp(pName,
                         "vkCmdPushDescriptorSetWithTemplate2KHR") == 0) &&
            !d->descriptor_update_template_available)
            fn = nullptr;
        if (fn && std::strstr(pName, "2KHR") != nullptr &&
            !d->enabled_extensions.count("VK_KHR_maintenance6"))
            fn = nullptr;
    }
    if (std::getenv("AURORA_ICD_TRACE") &&
        pName && std::strcmp(pName, "vkCreateBuffer") == 0)
        std::fprintf(stderr,
                     "aurora-icd-trace: vkGetDeviceProcAddr(%p, %s) valid=%d "
                     "found=%d\n",
                     static_cast<void*>(device), pName, valid ? 1 : 0,
                     fn ? 1 : 0);
    return fn;
}

namespace aurora_icd {
VkQueue_T* find_device_queue(VkDevice_T* d, uint32_t family,
                             VkDeviceQueueCreateFlags flags,
                             uint32_t queue_index) {
    if (!d) return nullptr;
    for (uint32_t i = 0; i < d->queue_count; ++i) {
        VkQueue_T* q = &d->queues[i];
        if (q->family == family && q->flags == flags &&
            q->queue_index == queue_index)
            return q;
    }
    return nullptr;
}
}  // namespace aurora_icd

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(
    VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex,
    VkQueue* pQueue) {
    if (!pQueue) return;
    if (!valid_device(device)) {
        *pQueue = VK_NULL_HANDLE;
        return;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkQueue_T* q = find_device_queue(d, queueFamilyIndex, 0, queueIndex);
    if (!q) {
        ICD_ERROR("vkGetDeviceQueue: no unprotected queue at family %u index "
                  "%u (use vkGetDeviceQueue2 with "
                  "VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT for protected queues)",
                  queueFamilyIndex, queueIndex);
        *pQueue = VK_NULL_HANDLE;
        return;
    }
    *pQueue = reinterpret_cast<VkQueue>(q);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue2(
    VkDevice device, const VkDeviceQueueInfo2* pQueueInfo, VkQueue* pQueue) {
    if (!pQueue) return;
    *pQueue = VK_NULL_HANDLE;
    if (!valid_device(device) || !pQueueInfo) {
        ICD_ERROR("vkGetDeviceQueue2: invalid device or queue info");
        return;
    }
    if (pQueueInfo->sType != VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2) {
        ICD_ERROR("vkGetDeviceQueue2: bad sType");
        return;
    }
    if ((pQueueInfo->flags & ~VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) != 0) {
        ICD_ERROR("vkGetDeviceQueue2: unsupported queue flags 0x%x",
                  static_cast<unsigned>(pQueueInfo->flags));
        return;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (d->instance_api_version < VK_API_VERSION_1_1) {
        ICD_ERROR("vkGetDeviceQueue2: requires a Vulkan 1.1 instance");
        return;
    }
    if (pQueueInfo->pNext) {
        ICD_ERROR("vkGetDeviceQueue2: non-null pQueueInfo pNext is not "
                  "supported");
        return;
    }
    VkQueue_T* q = find_device_queue(
        d, pQueueInfo->queueFamilyIndex, pQueueInfo->flags,
        pQueueInfo->queueIndex);
    if (!q) {
        ICD_ERROR("vkGetDeviceQueue2: no queue was created for family %u, "
                  "flags 0x%x, index %u", pQueueInfo->queueFamilyIndex,
                  static_cast<unsigned>(pQueueInfo->flags),
                  pQueueInfo->queueIndex);
        return;
    }
    *pQueue = reinterpret_cast<VkQueue>(q);
}

namespace aurora_icd {
// Queue submission and host waiting are bounded so an unreachable
// wait-before-signal dependency fails loudly (VK_ERROR_DEVICE_LOST) instead
// of hanging the process forever.
constexpr auto kTimelineWaitLimit = std::chrono::seconds(10);

// Applies an already-validated signal.  A concurrent host signal can raise the
// counter between validation and application; the counter never decreases and
// the submission is still considered retired.  With an external eventfd the
// shared counter is advanced under the same lock so another process importing
// the fd observes the same value.  Returns false only on a real fd failure.
bool timeline_signal(VkSemaphore_T* s, uint64_t value, const char* what) {
    std::string error;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lock(s->mutex);
        uint64_t current = 0;
        if (!sem_current_timeline_locked(s, &current, what)) return false;
        if (value <= current) {
            // A concurrent host signal already reached at least this value.
            s->cv.notify_all();
            return true;
        }
        ok = sem_timeline_signal_locked(s, value, what, &error);
    }
    s->cv.notify_all();
    if (!ok && !error.empty()) ICD_ERROR("%s: %s", what, error.c_str());
    return ok;
}

// Legacy plain binary semaphores are signaled by earlier queue submissions;
// externally backed binary semaphores honor the shared eventfd payload.
// Readiness is probed separately by the deferred-submission scheduler; this
// helper consumes an already-signaled wait (draining the fd, clearing the
// plain signaled bit and restoring temporary imports).  It never blocks, so a
// wait-before-signal submission can be parked without wedging the caller.
bool wait_binary_semaphore(VkSemaphore_T* s, const char* what) {
    if (s->type != VK_SEMAPHORE_TYPE_BINARY) return true;
    std::lock_guard<std::mutex> lock(s->mutex);
    if (s->fd >= 0) {
        if (!ext_fd_readable(s->fd)) return false;
        std::string error;
        if (!ext_fd_drain(s->fd, what)) return false;
        s->binary_signaled = false;
        if (s->temporary) {
            sem_close_current_locked(s);
            sem_restore_saved_locked(s);
        }
        return true;
    }
    if (s->fd < 0) {
        // Plain binary semaphores retain the synchronous no-op wait contract;
        // consume the signaled bit when present so later waits observe state.
        s->binary_signaled = false;
        return true;
    }
    return true;
}

bool binary_semaphore_wait_ready(VkSemaphore_T* s) {
    if (!s || s->type != VK_SEMAPHORE_TYPE_BINARY) return false;
    std::lock_guard<std::mutex> lock(s->mutex);
    if (s->fd >= 0) return ext_fd_readable(s->fd);
    // Internal binary semaphores have no external producer on the synchronous
    // backend; a same-submission signal follows the wait, preserving the
    // historical always-satisfied wait behavior for plain binary semaphores.
    return true;
}

void signal_fence_best_effort(VkFence_T* f, const char* what) {
    if (!f) return;
    std::string error;
    std::lock_guard<std::mutex> lock(f->mutex);
    if (!fence_signal_locked(f, what, &error)) {
        ICD_ERROR("%s: %s", what, error.c_str());
        f->signaled = true;
    }
}

const VkTimelineSemaphoreSubmitInfo* timeline_submit_info(const void* pnext) {
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pnext);
         b; b = b->pNext) {
        if (b->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
            return reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(b);
    }
    return nullptr;
}

const VkProtectedSubmitInfo* protected_submit_info(const void* pnext,
                                                   bool* duplicate) {
    if (duplicate) *duplicate = false;
    const VkProtectedSubmitInfo* found = nullptr;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pnext);
         b; b = b->pNext) {
        if (b->sType != VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO) continue;
        if (found) {
            if (duplicate) *duplicate = true;
            return nullptr;
        }
        found = reinterpret_cast<const VkProtectedSubmitInfo*>(b);
    }
    return found;
}

VkResult check_semaphore(const VkSemaphore& sem, VkDevice_T* device,
                         VkSemaphore_T** out, const char* what) {
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(sem);
    if (!is_obj(&s->h, ObjType::Semaphore)) {
        ICD_ERROR("%s: invalid semaphore", what);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (s->device != device) {
        ICD_ERROR("%s: semaphore belongs to a different device", what);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *out = s;
    return VK_SUCCESS;
}

// Applies one queue-submission signal.  On the RTL SimBackend a timeline
// signal is committed through a real CP FENCE command before the host counter
// advances; if that device-side signal fails, the submit fails and the host
// value is not published.
bool queue_signal(VkDevice_T* d, VkSemaphore_T* s, uint64_t value,
                  const char* what) {
    if (s->type == VK_SEMAPHORE_TYPE_TIMELINE) {
        std::string error;
        if (d->backend && !d->backend->signal_timeline(value, &error)) {
            ICD_ERROR("%s: device timeline signal %llu failed: %s", what,
                      static_cast<unsigned long long>(value),
                      error.c_str());
            d->lost = true;
            return false;
        }
        if (!timeline_signal(s, value, what)) {
            d->lost = true;
            return false;
        }
    } else {
        std::string error;
        std::lock_guard<std::mutex> lock(s->mutex);
        if (!sem_signal_binary_locked(s, what, &error)) {
            ICD_ERROR("%s: %s", what, error.c_str());
            d->lost = true;
            return false;
        }
    }
    return true;
}

bool timeline_value_at_least(VkSemaphore_T* s, uint64_t value) {
    if (!s || s->type != VK_SEMAPHORE_TYPE_TIMELINE) return true;
    std::lock_guard<std::mutex> lock(s->mutex);
    uint64_t current = 0;
    if (!sem_current_timeline_locked(s, &current,
                                     "pending timeline wait"))
        return false;
    return current >= value;
}

bool timeline_batch_ready(const PendingTimelineBatch& b) {
    for (size_t i = 0; i < b.wait_semaphores.size(); ++i) {
        VkSemaphore_T* s = b.wait_semaphores[i];
        if (!s || s->type != VK_SEMAPHORE_TYPE_TIMELINE) continue;
        if (!timeline_value_at_least(s, b.wait_values[i])) return false;
    }
    return true;
}

void pump_pending_timeline(VkDevice_T* d) {
    if (!d) return;
    for (;;) {
        if (d->lost) return;
        PendingTimelineSubmission active;
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(d->pending_mutex);
            for (auto it = d->pending_timeline_submissions.begin();
                 it != d->pending_timeline_submissions.end(); ++it) {
                if (!it->batches.empty() &&
                    timeline_batch_ready(it->batches.front())) {
                    active = std::move(*it);
                    d->pending_timeline_submissions.erase(it);
                    ++d->pending_completions;
                    found = true;
                    break;
                }
            }
        }
        if (!found) break;
        size_t executed = 0;
        bool failed = false;
        for (; executed < active.batches.size(); ++executed) {
            PendingTimelineBatch& b = active.batches[executed];
            if (!timeline_batch_ready(b)) break;
            for (size_t i = 0; i < b.wait_semaphores.size(); ++i) {
                VkSemaphore_T* semp = b.wait_semaphores[i];
                if (!semp) {
                    failed = true;
                    break;
                }
                if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE) {
                    if (!timeline_value_at_least(semp, b.wait_values[i])) {
                        failed = true;
                        break;
                    }
                } else if (semp->type == VK_SEMAPHORE_TYPE_BINARY) {
                    if (!wait_binary_semaphore(
                            semp, "vkQueueSubmit: pending binary wait")) {
                        failed = true;
                        break;
                    }
                }
            }
            if (failed) break;
            for (VkCommandBuffer_T* cb : b.command_buffers) {
                std::string error;
                VkResult r = execute_command_buffer(d, cb, &error);
                if (r != VK_SUCCESS) {
                    ICD_ERROR("pending vkQueueSubmit: %s", error.c_str());
                    d->lost = true;
                    failed = true;
                    break;
                }
            }
            if (failed) break;
            for (const PendingSemaphoreSignal& sig : b.signals) {
                if (!queue_signal(d, sig.semaphore, sig.value,
                                  "pending vkQueueSubmit")) {
                    failed = true;
                    break;
                }
            }
            if (failed) break;
        }
        const bool done = !failed && executed == active.batches.size();
        if (!done && !failed) {
            PendingTimelineSubmission remainder;
            remainder.queue = active.queue;
            remainder.fence = active.fence;
            remainder.batches.reserve(active.batches.size() - executed);
            for (size_t i = executed; i < active.batches.size(); ++i)
                remainder.batches.push_back(
                    std::move(active.batches[i]));
            std::lock_guard<std::mutex> lock(d->pending_mutex);
            d->pending_timeline_submissions.push_back(
                std::move(remainder));
        }
        if (failed) {
            if (active.fence &&
                is_obj(&active.fence->h, ObjType::Fence)) {
                signal_fence_best_effort(active.fence,
                                         "pending vkQueueSubmit");
                std::lock_guard<std::mutex> lock(active.fence->mutex);
                active.fence->pending_queue_completion = false;
            }
        } else if (done && active.fence &&
                   is_obj(&active.fence->h, ObjType::Fence)) {
            std::string error;
            std::lock_guard<std::mutex> lock(active.fence->mutex);
            active.fence->pending_queue_completion = false;
            if (!fence_signal_locked(active.fence,
                                     "pending vkQueueSubmit", &error)) {
                ICD_ERROR("pending vkQueueSubmit fence: %s",
                          error.c_str());
                d->lost = true;
            }
        }
        {
            std::lock_guard<std::mutex> lock(d->pending_mutex);
            --d->pending_completions;
        }
        d->pending_cv.notify_all();
        if (failed) break;
    }
}

bool queue_has_pending_submission(VkDevice_T* d, VkQueue_T* queue) {
    std::lock_guard<std::mutex> lock(d->pending_mutex);
    for (const PendingQueueSubmission& p : d->pending_submissions)
        if (p.queue == queue) return true;
    for (const PendingTimelineSubmission& p :
         d->pending_timeline_submissions)
        if (p.queue == queue) return true;
    return false;
}

// Completes queue submissions whose only outstanding dependency was a
// legacy vkCmdWaitEvents on `event`.  Called from vkSetEvent (host) and from
// vkCmdSetEvent execution (device) paths after the event becomes signaled.
void complete_pending_submissions(VkDevice_T* d, VkEvent_T* event) {
    if (!d || !event) return;
    std::vector<PendingQueueSubmission> ready;
    {
        std::lock_guard<std::mutex> lock(d->pending_mutex);
        for (auto it = d->pending_submissions.begin();
             it != d->pending_submissions.end();) {
            if (it->event == event) {
                ready.push_back(std::move(*it));
                it = d->pending_submissions.erase(it);
            } else {
                ++it;
            }
        }
        d->pending_completions +=
            static_cast<uint32_t>(ready.size());
    }
    for (PendingQueueSubmission& p : ready) {
        for (PendingSemaphoreSignal& sig : p.signals) {
            if (!queue_signal(d, sig.semaphore, sig.value,
                              "deferred queue-submit signal"))
                d->lost = true;
        }
        if (p.fence && is_obj(&p.fence->h, ObjType::Fence)) {
            std::string error;
            std::lock_guard<std::mutex> lock(p.fence->mutex);
            p.fence->pending_queue_completion = false;
            if (!fence_signal_locked(
                    p.fence, "deferred queue-submit fence", &error)) {
                ICD_ERROR("deferred queue-submit fence signal failed: %s",
                          error.c_str());
                d->lost = true;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock(d->pending_mutex);
        d->pending_completions -= static_cast<uint32_t>(ready.size());
    }
    pump_pending_timeline(d);
    d->pending_cv.notify_all();
}

VkResult wait_for_pending_idle(VkDevice_T* d, VkQueue_T* queue) {
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        if (d->lost) return VK_ERROR_DEVICE_LOST;
        pump_pending_timeline(d);
        bool busy = false;
        {
            std::lock_guard<std::mutex> lock(d->pending_mutex);
            busy = d->pending_completions != 0;
            if (!busy) {
                for (const PendingQueueSubmission& p :
                     d->pending_submissions) {
                    if (!queue || p.queue == queue) {
                        busy = true;
                        break;
                    }
                }
            }
            if (!busy) {
                for (const PendingTimelineSubmission& p :
                     d->pending_timeline_submissions) {
                    if (!queue || p.queue == queue) {
                        busy = true;
                        break;
                    }
                }
            }
        }
        if (!busy) return VK_SUCCESS;
        if (std::chrono::steady_clock::now() >= deadline) {
            ICD_ERROR("queue wait idle timed out waiting for a future "
                      "vkCmdWaitEvents event or timeline semaphore value");
            d->lost = true;
            return VK_ERROR_DEVICE_LOST;
        }
        std::unique_lock<std::mutex> lock(d->pending_mutex);
        d->pending_cv.wait_for(lock, std::chrono::milliseconds(5));
    }
}
}  // namespace aurora_icd

#include "sync_queue.hpp"

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkQueueSubmit(VkQueue queue, uint32_t submitCount,
              const VkSubmitInfo* pSubmits, VkFence fence) {
    aurora::trace::Span trace_span(
        "vkQueueSubmit",
        aurora::trace::Args()
            .num("submitCount", submitCount)
            .u64("fence", reinterpret_cast<uintptr_t>(fence)));
    if (!queue || !is_obj(&queue->h, ObjType::Queue)) {
        ICD_ERROR("vkQueueSubmit: invalid queue");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = queue->device;
    if (!d || device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (submitCount > 0 && !pSubmits) return VK_ERROR_INITIALIZATION_FAILED;
    VkFence_T* fence_obj = nullptr;
    if (fence) {
        fence_obj = reinterpret_cast<VkFence_T*>(fence);
        if (!is_obj(&fence_obj->h, ObjType::Fence) ||
            fence_obj->device != d) {
            ICD_ERROR("vkQueueSubmit: invalid fence");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    if (queue_has_pending_submission(d, queue)) {
        ICD_ERROR("vkQueueSubmit: queue %p already has a submission waiting "
                  "for a future vkCmdWaitEvents event",
                  static_cast<void*>(queue));
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    uint64_t batch_commands = 0;
    uint32_t batch_wait_semaphores = 0, batch_signal_semaphores = 0;
    for (uint32_t i = 0; i < submitCount; ++i) {
        batch_commands += pSubmits[i].commandBufferCount;
        batch_wait_semaphores += pSubmits[i].waitSemaphoreCount;
        batch_signal_semaphores += pSubmits[i].signalSemaphoreCount;
    }
    trace_span.arg(aurora::trace::Args()
                       .num("batchSize",
                            static_cast<int64_t>(batch_commands))
                       .num("waitSemaphoreCount", batch_wait_semaphores)
                       .num("signalSemaphoreCount", batch_signal_semaphores));

    // Validate the whole call before touching the device.  In particular, a
    // rejected timeline signal value must not run command buffers or signal
    // any other semaphore.  `staged` carries the highest value a submission
    // in this call has already promised to the same semaphore, so signalling
    // 5 then 4 in one vkQueueSubmit is rejected as non-monotonic.
    std::map<VkSemaphore_T*, uint64_t> staged;
    auto stage_signal = [&](VkSemaphore_T* semp, uint64_t value) {
        auto it = staged.find(semp);
        if (it == staged.end()) {
            uint64_t current = 0;
            {
                std::lock_guard<std::mutex> lock(semp->mutex);
                if (!sem_current_timeline_locked(semp, &current,
                                                 "vkQueueSubmit")) {
                    ICD_ERROR("vkQueueSubmit: could not read the timeline "
                              "semaphore value for %p", (void*)semp);
                    return false;
                }
            }
            it = staged.emplace(semp, current).first;
        }
        if (value <= it->second) {
            ICD_ERROR("vkQueueSubmit: timeline signal value %llu for "
                      "semaphore %p is not greater than the current/queued "
                      "value %llu",
                      static_cast<unsigned long long>(value), (void*)semp,
                      static_cast<unsigned long long>(it->second));
            return false;
        }
        it->second = value;
        return true;
    };
    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo& s = pSubmits[i];
        if (s.sType != VK_STRUCTURE_TYPE_SUBMIT_INFO) {
            ICD_ERROR("vkQueueSubmit: submit %u has bad sType %u", i,
                      static_cast<unsigned>(s.sType));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.waitSemaphoreCount > 0 && !s.pWaitSemaphores) {
            ICD_ERROR("vkQueueSubmit: pWaitSemaphores is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.signalSemaphoreCount > 0 && !s.pSignalSemaphores) {
            ICD_ERROR("vkQueueSubmit: pSignalSemaphores is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.commandBufferCount > 0 && !s.pCommandBuffers) {
            ICD_ERROR("vkQueueSubmit: pCommandBuffers is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        bool protected_duplicate = false;
        const VkProtectedSubmitInfo* psi = nullptr;
        const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
        const VkDeviceGroupSubmitInfo* dg = nullptr;
        int submit_chain_count = 0;
        for (const VkBaseInStructure* b =
                 reinterpret_cast<const VkBaseInStructure*>(s.pNext);
             b; b = b->pNext) {
            if (++submit_chain_count > 16) {
                ICD_ERROR("vkQueueSubmit: malformed or cyclic pNext chain");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b->sType ==
                VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO) {
                if (psi) {
                    ICD_ERROR("vkQueueSubmit: duplicate "
                              "VkProtectedSubmitInfo in pNext");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                psi = reinterpret_cast<const VkProtectedSubmitInfo*>(b);
            } else if (b->sType ==
                       VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                if (tsi) {
                    ICD_ERROR("vkQueueSubmit: duplicate "
                              "VkTimelineSemaphoreSubmitInfo in pNext");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                tsi = reinterpret_cast<
                    const VkTimelineSemaphoreSubmitInfo*>(b);
            } else if (b->sType ==
                       VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO) {
                if (dg) {
                    ICD_ERROR("vkQueueSubmit: duplicate "
                              "VkDeviceGroupSubmitInfo in pNext");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                dg = reinterpret_cast<const VkDeviceGroupSubmitInfo*>(b);
            } else {
                ICD_ERROR("vkQueueSubmit: unsupported pNext structure sType "
                          "%u", static_cast<unsigned>(b->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        (void)protected_duplicate;
        const bool protected_batch =
            psi && psi->protectedSubmit == VK_TRUE;
        if (protected_batch &&
            (queue->flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) == 0) {
            ICD_ERROR("vkQueueSubmit: VkProtectedSubmitInfo::protectedSubmit="
                      "VK_TRUE requires a queue created with "
                      "VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (tsi) {
            // Value counts apply to the corresponding semaphore arrays.  A
            // zero-length array ignores its value count (CTS timeline helpers
            // reuse one VkTimelineSemaphoreSubmitInfo for an empty fence
            // submit), while a non-empty array requires an exact count and a
            // non-null value pointer.
            const bool wait_bad =
                s.waitSemaphoreCount > 0 &&
                (tsi->waitSemaphoreValueCount != s.waitSemaphoreCount ||
                 !tsi->pWaitSemaphoreValues);
            const bool signal_bad =
                s.signalSemaphoreCount > 0 &&
                (tsi->signalSemaphoreValueCount != s.signalSemaphoreCount ||
                 !tsi->pSignalSemaphoreValues);
            if (wait_bad || signal_bad) {
                ICD_ERROR("vkQueueSubmit: VkTimelineSemaphoreSubmitInfo value "
                          "counts (%u/%u) do not match the semaphore counts "
                          "(%u/%u) or values are null",
                          tsi->waitSemaphoreValueCount,
                          tsi->signalSemaphoreValueCount,
                          s.waitSemaphoreCount, s.signalSemaphoreCount);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        if (dg) {
            if (!device_has_device_group(d)) {
                ICD_ERROR("vkQueueSubmit: VkDeviceGroupSubmitInfo requires "
                          "Vulkan 1.1 or VK_KHR_device_group");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (dg->waitSemaphoreCount != s.waitSemaphoreCount ||
                dg->commandBufferCount != s.commandBufferCount ||
                dg->signalSemaphoreCount != s.signalSemaphoreCount ||
                (dg->waitSemaphoreCount > 0 &&
                 !dg->pWaitSemaphoreDeviceIndices) ||
                (dg->commandBufferCount > 0 &&
                 !dg->pCommandBufferDeviceMasks) ||
                (dg->signalSemaphoreCount > 0 &&
                 !dg->pSignalSemaphoreDeviceIndices)) {
                ICD_ERROR("vkQueueSubmit: VkDeviceGroupSubmitInfo counts/"
                          "pointers do not match the submission");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            for (uint32_t wi = 0; wi < dg->waitSemaphoreCount; ++wi) {
                if (!valid_device_index(
                        dg->pWaitSemaphoreDeviceIndices[wi])) {
                    ICD_ERROR("vkQueueSubmit: wait semaphore device index %u "
                              "is outside the single-device group",
                              dg->pWaitSemaphoreDeviceIndices[wi]);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            for (uint32_t si = 0; si < dg->signalSemaphoreCount; ++si) {
                if (!valid_device_index(
                        dg->pSignalSemaphoreDeviceIndices[si])) {
                    ICD_ERROR("vkQueueSubmit: signal semaphore device index "
                              "%u is outside the single-device group",
                              dg->pSignalSemaphoreDeviceIndices[si]);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            for (uint32_t ci = 0; ci < dg->commandBufferCount; ++ci) {
                if (!valid_device_mask(
                        dg->pCommandBufferDeviceMasks[ci])) {
                    ICD_ERROR("vkQueueSubmit: command buffer device mask "
                              "0x%x is invalid for the single-device group",
                              dg->pCommandBufferDeviceMasks[ci]);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
        }
        for (uint32_t w = 0; w < s.waitSemaphoreCount; ++w) {
            VkSemaphore_T* semp = nullptr;
            VkResult sr = check_semaphore(s.pWaitSemaphores[w], d, &semp,
                                          "vkQueueSubmit");
            if (sr != VK_SUCCESS) return sr;
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE && !tsi) {
                ICD_ERROR("vkQueueSubmit: a timeline wait requires "
                          "VkTimelineSemaphoreSubmitInfo with a value for "
                          "every wait semaphore");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        std::set<VkSemaphore_T*> signals;
        for (uint32_t sn = 0; sn < s.signalSemaphoreCount; ++sn) {
            VkSemaphore_T* semp = nullptr;
            VkResult sr = check_semaphore(s.pSignalSemaphores[sn], d, &semp,
                                          "vkQueueSubmit");
            if (sr != VK_SUCCESS) return sr;
            if (!signals.insert(semp).second) {
                ICD_ERROR("vkQueueSubmit: semaphore %p is signalled more than "
                          "once in one submission", (void*)semp);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE) {
                if (!tsi) {
                    ICD_ERROR("vkQueueSubmit: a timeline signal requires "
                              "VkTimelineSemaphoreSubmitInfo with a value for "
                              "every signal semaphore");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (!stage_signal(semp, tsi->pSignalSemaphoreValues[sn]))
                    return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        std::set<VkCommandBuffer_T*> command_buffers;
        for (uint32_t c = 0; c < s.commandBufferCount; ++c) {
            VkCommandBuffer cb = s.pCommandBuffers[c];
            if (!is_obj(reinterpret_cast<ObjHeader*>(cb),
                        ObjType::CommandBuffer)) {
                ICD_ERROR("vkQueueSubmit: invalid command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkCommandBuffer_T* cmd = reinterpret_cast<VkCommandBuffer_T*>(cb);
            if (!command_buffers.insert(cmd).second) {
                ICD_ERROR("vkQueueSubmit: command buffer appears more than "
                          "once in one submission");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cmd->device != d) {
                ICD_ERROR("vkQueueSubmit: command buffer belongs to a "
                          "different device");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cmd->is_secondary) {
                ICD_ERROR("vkQueueSubmit: secondary command buffers cannot be "
                          "submitted directly; execute them from a primary "
                          "command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!cmd->executable) {
                ICD_ERROR("vkQueueSubmit: command buffer was not ended");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cmd->protected_cmdbuf != protected_batch) {
                ICD_ERROR("vkQueueSubmit: %s command buffer with %s submit "
                          "batch (VkProtectedSubmitInfo::protectedSubmit=%s)",
                          cmd->protected_cmdbuf ? "protected" : "unprotected",
                          protected_batch ? "protected" : "unprotected",
                          protected_batch ? "VK_TRUE" : "VK_FALSE");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    }

    std::lock_guard<std::mutex> submit_lock(d->submit_mutex);
    if (d->lost) return VK_ERROR_DEVICE_LOST;
    if (fence_obj) {
        std::lock_guard<std::mutex> flock(fence_obj->mutex);
        ++fence_obj->pending_jobs;
    }
    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo& s = pSubmits[i];
        aurora::trace::Span batch_span(
            "vkQueueSubmit.batch",
            aurora::trace::Args()
                .num("submitIndex", i)
                .num("commandBufferCount", s.commandBufferCount)
                .num("waitSemaphoreCount", s.waitSemaphoreCount)
                .num("signalSemaphoreCount", s.signalSemaphoreCount));
        const VkTimelineSemaphoreSubmitInfo* tsi =
            timeline_submit_info(s.pNext);
        PendingQueueJob* job = new PendingQueueJob();
        job->api = "vkQueueSubmit";
        for (uint32_t w = 0; w < s.waitSemaphoreCount; ++w) {
            VkSemaphore_T* semp = reinterpret_cast<VkSemaphore_T*>(
                s.pWaitSemaphores[w]);
            const uint64_t wait_value =
                (semp->type == VK_SEMAPHORE_TYPE_TIMELINE && tsi)
                    ? tsi->pWaitSemaphoreValues[w]
                    : 0;
            job->waits.push_back({semp, wait_value});
        }
        for (uint32_t c = 0; c < s.commandBufferCount; ++c)
            job->command_buffers.push_back(
                reinterpret_cast<VkCommandBuffer_T*>(s.pCommandBuffers[c]));
        for (uint32_t sn = 0; sn < s.signalSemaphoreCount; ++sn) {
            VkSemaphore_T* semp = reinterpret_cast<VkSemaphore_T*>(
                s.pSignalSemaphores[sn]);
            const uint64_t value =
                (tsi && semp->type == VK_SEMAPHORE_TYPE_TIMELINE)
                    ? tsi->pSignalSemaphoreValues[sn]
                    : 0;
            job->signals.push_back({semp, value});
        }
        if (fence_obj && i + 1 == submitCount) job->fence = fence_obj;
        enqueue_pending_job_locked(queue, job);
    }
    if (submitCount == 0 && fence_obj) {
        PendingQueueJob* job = new PendingQueueJob();
        job->api = "vkQueueSubmit";
        job->fence = fence_obj;
        enqueue_pending_job_locked(queue, job);
    }
    VkResult pr = progress_device_queues_locked(d);
    if (pr != VK_SUCCESS) return pr;
    trace_span.arg(aurora::trace::Args().str("result", "VK_SUCCESS"));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkQueueSubmit2(VkQueue queue, uint32_t submitCount,
               const VkSubmitInfo2* pSubmits, VkFence fence) {
    aurora::trace::Span trace_span(
        "vkQueueSubmit2",
        aurora::trace::Args()
            .num("submitCount", submitCount)
            .u64("fence", reinterpret_cast<uintptr_t>(fence)));
    if (!queue || !is_obj(&queue->h, ObjType::Queue)) {
        ICD_ERROR("vkQueueSubmit2: invalid queue");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = queue->device;
    if (!d || device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (!d->synchronization2) {
        ICD_ERROR("vkQueueSubmit2: the synchronization2 feature must be "
                  "enabled at device creation");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (submitCount > 0 && !pSubmits) return VK_ERROR_INITIALIZATION_FAILED;
    VkFence_T* fence_obj = nullptr;
    if (fence) {
        fence_obj = reinterpret_cast<VkFence_T*>(fence);
        if (!is_obj(&fence_obj->h, ObjType::Fence) ||
            fence_obj->device != d) {
            ICD_ERROR("vkQueueSubmit2: invalid fence");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }

    uint64_t batch_commands = 0;
    for (uint32_t i = 0; i < submitCount; ++i)
        batch_commands += pSubmits[i].commandBufferInfoCount;
    trace_span.arg(aurora::trace::Args().num(
        "batchSize", static_cast<int64_t>(batch_commands)));

    std::map<VkSemaphore_T*, uint64_t> staged;
    auto stage_signal = [&](VkSemaphore_T* semp, uint64_t value) {
        auto it = staged.find(semp);
        if (it == staged.end()) {
            uint64_t current = 0;
            {
                std::lock_guard<std::mutex> lock(semp->mutex);
                if (!sem_current_timeline_locked(semp, &current,
                                                 "vkQueueSubmit2")) {
                    ICD_ERROR("vkQueueSubmit2: could not read the timeline "
                              "semaphore value for %p", (void*)semp);
                    return false;
                }
            }
            it = staged.emplace(semp, current).first;
        }
        if (value <= it->second) {
            ICD_ERROR("vkQueueSubmit2: timeline signal value %llu for "
                      "semaphore %p is not greater than the current/queued "
                      "value %llu",
                      static_cast<unsigned long long>(value), (void*)semp,
                      static_cast<unsigned long long>(it->second));
            return false;
        }
        it->second = value;
        return true;
    };
    // A sync2 binary semaphore uses an implicit value and must pass 0.
    // Timeline waits/signals may not name the host pipeline stage.
    auto validate_info = [&](const VkSemaphoreSubmitInfo& info,
                             bool wait) -> VkResult {
        if (info.sType != VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO ||
            info.pNext != nullptr) {
            ICD_ERROR("vkQueueSubmit2: bad semaphore submit sType or pNext");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (info.deviceIndex != 0) {
            ICD_ERROR("vkQueueSubmit2: semaphore submit deviceIndex %u is "
                      "outside the single-device subset", info.deviceIndex);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!validate_sync2_stage_mask(
                d, info.stageMask, "vkQueueSubmit2",
                wait ? "semaphore wait stageMask"
                     : "semaphore signal stageMask"))
            return VK_ERROR_INITIALIZATION_FAILED;
        VkSemaphore_T* semp = nullptr;
        VkResult sr = check_semaphore(info.semaphore, d, &semp,
                                      "vkQueueSubmit2");
        if (sr != VK_SUCCESS) return sr;
        if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE) {
            if (info.stageMask & VK_PIPELINE_STAGE_2_HOST_BIT) {
                ICD_ERROR("vkQueueSubmit2: a timeline semaphore %s may not "
                          "use VK_PIPELINE_STAGE_2_HOST_BIT",
                          wait ? "wait" : "signal");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        // VkSemaphoreSubmitInfo::value is ignored for binary semaphores.  CTS
        // reuses one submit-info helper with a nonzero timeline value for
        // binary semaphores, so accept and ignore it instead of rejecting.
        return VK_SUCCESS;
    };

    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo2& s = pSubmits[i];
        if (s.sType != VK_STRUCTURE_TYPE_SUBMIT_INFO_2 || s.pNext != nullptr) {
            ICD_ERROR("vkQueueSubmit2: bad VkSubmitInfo2 sType or unsupported "
                      "pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((s.flags &
             ~static_cast<VkSubmitFlags>(VK_SUBMIT_PROTECTED_BIT)) != 0) {
            ICD_ERROR("vkQueueSubmit2: unsupported submit flags 0x%x",
                      static_cast<unsigned>(s.flags));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const bool protected_batch =
            (s.flags & VK_SUBMIT_PROTECTED_BIT) != 0;
        if (protected_batch &&
            (queue->flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) == 0) {
            ICD_ERROR("vkQueueSubmit2: VK_SUBMIT_PROTECTED_BIT requires a "
                      "queue created with "
                      "VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.waitSemaphoreInfoCount > 0 && !s.pWaitSemaphoreInfos) {
            ICD_ERROR("vkQueueSubmit2: pWaitSemaphoreInfos is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.signalSemaphoreInfoCount > 0 && !s.pSignalSemaphoreInfos) {
            ICD_ERROR("vkQueueSubmit2: pSignalSemaphoreInfos is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s.commandBufferInfoCount > 0 && !s.pCommandBufferInfos) {
            ICD_ERROR("vkQueueSubmit2: pCommandBufferInfos is null");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (uint32_t w = 0; w < s.waitSemaphoreInfoCount; ++w) {
            VkResult sr = validate_info(s.pWaitSemaphoreInfos[w], true);
            if (sr != VK_SUCCESS) return sr;
        }
        std::set<VkSemaphore_T*> signals;
        for (uint32_t sn = 0; sn < s.signalSemaphoreInfoCount; ++sn) {
            const VkSemaphoreSubmitInfo& info = s.pSignalSemaphoreInfos[sn];
            VkResult sr = validate_info(info, false);
            if (sr != VK_SUCCESS) return sr;
            VkSemaphore_T* semp = reinterpret_cast<VkSemaphore_T*>(
                info.semaphore);
            if (!signals.insert(semp).second) {
                ICD_ERROR("vkQueueSubmit2: semaphore %p is signalled more than "
                          "once in one submission", (void*)semp);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (semp->type == VK_SEMAPHORE_TYPE_TIMELINE &&
                !stage_signal(semp, info.value))
                return VK_ERROR_INITIALIZATION_FAILED;
        }
        std::set<VkCommandBuffer_T*> command_buffers;
        for (uint32_t c = 0; c < s.commandBufferInfoCount; ++c) {
            const VkCommandBufferSubmitInfo& cbi = s.pCommandBufferInfos[c];
            if (cbi.sType != VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO ||
                cbi.pNext != nullptr) {
                ICD_ERROR("vkQueueSubmit2: bad command buffer submit sType "
                          "or unsupported pNext chain");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cbi.deviceMask != 0 && cbi.deviceMask != 1) {
                ICD_ERROR("vkQueueSubmit2: command buffer deviceMask 0x%x is "
                          "outside the single-device subset",
                          cbi.deviceMask);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkCommandBuffer cb = reinterpret_cast<VkCommandBuffer>(
                cbi.commandBuffer);
            if (!is_obj(reinterpret_cast<ObjHeader*>(cb),
                        ObjType::CommandBuffer)) {
                ICD_ERROR("vkQueueSubmit2: invalid command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            VkCommandBuffer_T* cmd = reinterpret_cast<VkCommandBuffer_T*>(cb);
            if (!command_buffers.insert(cmd).second) {
                ICD_ERROR("vkQueueSubmit2: command buffer appears more than "
                          "once in one submission");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cmd->device != d) {
                ICD_ERROR("vkQueueSubmit2: command buffer belongs to a "
                          "different device");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cmd->is_secondary) {
                ICD_ERROR("vkQueueSubmit2: secondary command buffers cannot be "
                          "submitted directly; execute them from a primary "
                          "command buffer");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!cmd->executable) {
                ICD_ERROR("vkQueueSubmit2: command buffer was not ended");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (cmd->protected_cmdbuf != protected_batch) {
                ICD_ERROR("vkQueueSubmit2: %s command buffer with %s submit "
                          "batch (VK_SUBMIT_PROTECTED_BIT %s)",
                          cmd->protected_cmdbuf ? "protected" : "unprotected",
                          protected_batch ? "protected" : "unprotected",
                          protected_batch ? "set" : "clear");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
    }

    std::lock_guard<std::mutex> submit_lock(d->submit_mutex);
    if (d->lost) return VK_ERROR_DEVICE_LOST;
    if (fence_obj) {
        std::lock_guard<std::mutex> flock(fence_obj->mutex);
        ++fence_obj->pending_jobs;
    }
    for (uint32_t i = 0; i < submitCount; ++i) {
        const VkSubmitInfo2& s = pSubmits[i];
        aurora::trace::Span batch_span(
            "vkQueueSubmit2.batch",
            aurora::trace::Args()
                .num("submitIndex", i)
                .num("commandBufferCount", s.commandBufferInfoCount)
                .num("waitSemaphoreCount", s.waitSemaphoreInfoCount)
                .num("signalSemaphoreCount", s.signalSemaphoreInfoCount));
        PendingQueueJob* job = new PendingQueueJob();
        job->api = "vkQueueSubmit2";
        for (uint32_t w = 0; w < s.waitSemaphoreInfoCount; ++w) {
            const VkSemaphoreSubmitInfo& info = s.pWaitSemaphoreInfos[w];
            VkSemaphore_T* semp =
                reinterpret_cast<VkSemaphore_T*>(info.semaphore);
            const uint64_t wait_value =
                semp->type == VK_SEMAPHORE_TYPE_TIMELINE ? info.value : 0;
            job->waits.push_back({semp, wait_value});
        }
        for (uint32_t c = 0; c < s.commandBufferInfoCount; ++c)
            job->command_buffers.push_back(reinterpret_cast<VkCommandBuffer_T*>(
                s.pCommandBufferInfos[c].commandBuffer));
        for (uint32_t sn = 0; sn < s.signalSemaphoreInfoCount; ++sn) {
            const VkSemaphoreSubmitInfo& info = s.pSignalSemaphoreInfos[sn];
            VkSemaphore_T* semp =
                reinterpret_cast<VkSemaphore_T*>(info.semaphore);
            const uint64_t value =
                semp->type == VK_SEMAPHORE_TYPE_TIMELINE ? info.value : 0;
            job->signals.push_back({semp, value});
        }
        if (fence_obj && i + 1 == submitCount) job->fence = fence_obj;
        enqueue_pending_job_locked(queue, job);
    }
    if (submitCount == 0 && fence_obj) {
        PendingQueueJob* job = new PendingQueueJob();
        job->api = "vkQueueSubmit2";
        job->fence = fence_obj;
        enqueue_pending_job_locked(queue, job);
    }
    VkResult pr = progress_device_queues_locked(d);
    if (pr != VK_SUCCESS) return pr;
    trace_span.arg(aurora::trace::Args().str("result", "VK_SUCCESS"));
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkQueueSubmit2KHR(VkQueue queue, uint32_t submitCount,
                  const VkSubmitInfo2* pSubmits, VkFence fence) {
    return vkQueueSubmit2(queue, submitCount, pSubmits, fence);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue queue) {
    if (!queue || !is_obj(&queue->h, ObjType::Queue))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = queue->device;
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    return wait_for_queues_idle(d, queue, "vkQueueWaitIdle");
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkQueueBindSparse(VkQueue queue, uint32_t bindInfoCount,
                  const VkBindSparseInfo* pBindInfo, VkFence fence) {
    (void)fence;
    if (!queue || !is_obj(&queue->h, ObjType::Queue)) {
        ICD_ERROR("vkQueueBindSparse: invalid queue");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* d = queue->device;
    if (!d || device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (bindInfoCount > 0 && !pBindInfo) {
        ICD_ERROR("vkQueueBindSparse: bindInfoCount %u with null pBindInfo",
                  bindInfoCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    for (uint32_t i = 0; i < bindInfoCount; ++i) {
        // Sparse binding is not advertised (sparseAddressSpaceSize=0 and no
        // sparse flags); still validate the device-group pNext structure so
        // multi-device / unsupported masks fail loudly before the feature
        // rejection.
        const VkBaseInStructure* b = reinterpret_cast<const VkBaseInStructure*>(
            pBindInfo[i].pNext);
        bool group_seen = false;
        int chain_count = 0;
        while (b) {
            if (++chain_count > 16) {
                ICD_ERROR("vkQueueBindSparse: malformed or cyclic pNext "
                          "chain in bind info %u", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (b->sType !=
                VK_STRUCTURE_TYPE_DEVICE_GROUP_BIND_SPARSE_INFO) {
                ICD_ERROR("vkQueueBindSparse: bind info %u unsupported pNext "
                          "sType %u", i, static_cast<unsigned>(b->sType));
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (group_seen) {
                ICD_ERROR("vkQueueBindSparse: duplicate "
                          "VkDeviceGroupBindSparseInfo in bind info %u", i);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            group_seen = true;
            const auto* dg = reinterpret_cast<
                const VkDeviceGroupBindSparseInfo*>(b);
            if (!device_has_device_group(d)) {
                ICD_ERROR("vkQueueBindSparse: "
                          "VkDeviceGroupBindSparseInfo requires Vulkan 1.1 "
                          "or VK_KHR_device_group");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (!valid_device_index(dg->resourceDeviceIndex) ||
                !valid_device_index(dg->memoryDeviceIndex)) {
                ICD_ERROR("vkQueueBindSparse: device indices (%u, %u) are "
                          "outside the single-device group",
                          dg->resourceDeviceIndex, dg->memoryDeviceIndex);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            b = b->pNext;
        }
    }
    return unsupported("vkQueueBindSparse");
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice device) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    return wait_for_queues_idle(d, nullptr, "vkDeviceWaitIdle");
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetDeviceGroupPeerMemoryFeatures(
    VkDevice device, uint32_t heapIndex, uint32_t localDeviceIndex,
    uint32_t remoteDeviceIndex, VkPeerMemoryFeatureFlags* pPeerMemoryFeatures) {
    if (pPeerMemoryFeatures) *pPeerMemoryFeatures = 0;
    if (!pPeerMemoryFeatures) {
        ICD_ERROR("vkGetDeviceGroupPeerMemoryFeatures: null "
                  "pPeerMemoryFeatures");
        return;
    }
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!valid_device(device) || !device_has_device_group(d)) {
        ICD_ERROR("vkGetDeviceGroupPeerMemoryFeatures: invalid device or "
                  "device-group support unavailable");
        return;
    }
    if (heapIndex >= g_physical.memory.memoryHeapCount ||
        !valid_device_index(localDeviceIndex) ||
        !valid_device_index(remoteDeviceIndex) ||
        localDeviceIndex == remoteDeviceIndex) {
        ICD_ERROR("vkGetDeviceGroupPeerMemoryFeatures: heap %u / device "
                  "indices (%u, %u) are outside the single-device group "
                  "(only heap 0 and device index 0 exist and no peer "
                  "device exists)",
                  heapIndex, localDeviceIndex, remoteDeviceIndex);
        return;
    }
    // Unreachable for a single-device group; peer memory features are zero.
}


// ---------------------------------------------------------------------------
// Fences / semaphores / events
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateFence(VkDevice device, const VkFenceCreateInfo* pCreateInfo,
              const VkAllocationCallbacks* pAllocator, VkFence* pFence) {
    if (!valid_device(device) || !pFence || !pCreateInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_FENCE_CREATE_INFO ||
        (pCreateInfo->flags & ~VK_FENCE_CREATE_SIGNALED_BIT) != 0) {
        ICD_ERROR("vkCreateFence: bad sType/flags");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkExportFenceCreateInfo* export_info = nullptr;
    for (const VkBaseInStructure* b = reinterpret_cast<
             const VkBaseInStructure*>(pCreateInfo->pNext);
         b; b = b->pNext) {
        if (b->sType != VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO ||
            export_info) {
            ICD_ERROR("vkCreateFence: unsupported or duplicate pNext "
                      "structure sType %u",
                      static_cast<unsigned>(b->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        export_info =
            reinterpret_cast<const VkExportFenceCreateInfo*>(b);
    }
    bool exportable_opaque = false;
    if (export_info) {
        if (!ext_fence_core_available(d)) {
            ICD_ERROR("vkCreateFence: VkExportFenceCreateInfo requires "
                      "Vulkan 1.1 or the VK_KHR_external_fence extension "
                      "(and its capability instance extension on Vulkan 1.0)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (export_info->sType !=
            VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO) {
            ICD_ERROR("vkCreateFence: bad VkExportFenceCreateInfo sType");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (export_info->pNext != nullptr) {
            ICD_ERROR("vkCreateFence: VkExportFenceCreateInfo pNext must be "
                      "NULL");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((export_info->handleTypes &
             ~static_cast<VkExternalFenceHandleTypeFlags>(
                 VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT)) != 0) {
            ICD_ERROR("vkCreateFence: unsupported external fence handle "
                      "types 0x%x (only OPAQUE_FD is implemented; SYNC_FD, "
                      "Win32 and dma-buf handles are rejected)",
                      static_cast<unsigned>(export_info->handleTypes));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        exportable_opaque =
            (export_info->handleTypes &
             VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT) != 0;
    }
    VkFence_T* f = new_obj_alloc<VkFence_T>(pAllocator);
    if (!f) return VK_ERROR_OUT_OF_HOST_MEMORY;
    f->h.type = ObjType::Fence;
    f->device = d;
    f->signaled = (pCreateInfo->flags & VK_FENCE_CREATE_SIGNALED_BIT) != 0;
    f->exportable_opaque = exportable_opaque;
    *pFence = reinterpret_cast<VkFence>(f);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyFence(VkDevice device, VkFence fence,
               const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !fence) return;
    VkFence_T* f = reinterpret_cast<VkFence_T*>(fence);
    if (is_obj(&f->h, ObjType::Fence)) {
        {
            std::lock_guard<std::mutex> lock(f->mutex);
            fence_close_current_locked(f);
            fence_clear_saved_locked(f);
        }
        free_obj(f);
    }
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetFenceStatus(VkDevice device,
                                                            VkFence fence) {
    if (!valid_device(device) || !fence) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    VkFence_T* f = reinterpret_cast<VkFence_T*>(fence);
    if (!is_obj(&f->h, ObjType::Fence) || f->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkResult pr = progress_device_if_needed(d);
    if (pr != VK_SUCCESS) return pr;
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> lock(f->mutex);
    return fence_signaled_locked(f) ? VK_SUCCESS : VK_NOT_READY;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetFences(
    VkDevice device, uint32_t fenceCount, const VkFence* pFences) {
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    if (fenceCount > 0 && !pFences) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    for (uint32_t i = 0; i < fenceCount; ++i) {
        VkFence_T* f = reinterpret_cast<VkFence_T*>(pFences[i]);
        if (!is_obj(&f->h, ObjType::Fence) || f->device != d) {
            ICD_ERROR("vkResetFences: invalid fence");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    for (uint32_t i = 0; i < fenceCount; ++i) {
        VkFence_T* f = reinterpret_cast<VkFence_T*>(pFences[i]);
        {
            std::lock_guard<std::mutex> lock(f->mutex);
            if (f->pending_jobs > 0 || f->pending_queue_completion) {
                ICD_ERROR("vkResetFences: fence %p is still associated with "
                          "an uncompleted queue submission",
                          static_cast<void*>(f));
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        std::string error;
        std::lock_guard<std::mutex> lock(f->mutex);
        if (f->temporary) {
            // Restoring the prior permanent payload is distinct from the
            // following unsignal operation; both happen in this reset.
            fence_close_current_locked(f);
            fence_restore_saved_locked(f);
        }
        if (!fence_unsignal_locked(f, "vkResetFences", &error)) {
            ICD_ERROR("vkResetFences: %s", error.c_str());
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkWaitForFences(VkDevice device, uint32_t fenceCount, const VkFence* pFences,
                VkBool32 waitAll, uint64_t timeout) {
    aurora::trace::Span trace_span(
        "vkWaitForFences",
        aurora::trace::Args()
            .num("fenceCount", fenceCount)
            .boolean("waitAll", waitAll != VK_FALSE)
            .u64("timeout", timeout));
    if (!valid_device(device)) return VK_ERROR_INITIALIZATION_FAILED;
    if (fenceCount == 0) return VK_SUCCESS;
    if (!pFences) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    std::vector<VkFence_T*> fences(fenceCount);
    bool any_external = false;
    for (uint32_t i = 0; i < fenceCount; ++i) {
        VkFence_T* f = reinterpret_cast<VkFence_T*>(pFences[i]);
        if (!is_obj(&f->h, ObjType::Fence) || f->device != d) {
            ICD_ERROR("vkWaitForFences: invalid fence");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        fences[i] = f;
        std::lock_guard<std::mutex> lock(f->mutex);
        if (f->fd >= 0 || f->temporary || f->pending_queue_completion)
            any_external = true;
    }
    auto satisfied = [&](bool* any, bool* all, bool* pending) -> bool {
        *any = false;
        *all = true;
        *pending = false;
        for (VkFence_T* f : fences) {
            std::lock_guard<std::mutex> lock(f->mutex);
            if (f->pending_jobs > 0) *pending = true;
            if (fence_signaled_locked(f))
                *any = true;
            else
                *all = false;
        }
        return waitAll == VK_TRUE ? *all : *any;
    };
    std::unique_lock<std::mutex> lock(d->submit_mutex);
    {
        VkResult pr = progress_device_queues_locked(d);
        if (pr != VK_SUCCESS) return pr;
    }
    bool any = false, all = true, pending = false;
    if (satisfied(&any, &all, &pending)) {
        trace_span.arg(aurora::trace::Args().str("result", "VK_SUCCESS"));
        return VK_SUCCESS;
    }
    if (!any_external && !pending) {
        // Plain fences with no queued submission have no producer on this
        // backend; return VK_TIMEOUT immediately instead of blocking.
        ICD_WARN("vkWaitForFences: fences cannot become signaled (no pending "
                 "submission); returning VK_TIMEOUT");
        trace_span.arg(aurora::trace::Args().str("result", "VK_TIMEOUT"));
        return VK_TIMEOUT;
    }
    if (timeout == 0) {
        trace_span.arg(aurora::trace::Args().str("result", "VK_TIMEOUT"));
        return VK_TIMEOUT;
    }
    const auto now0 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point deadline;
    if (timeout == UINT64_MAX) {
        // Bound an indefinitely blocking wait like the queue-side timeline
        // wait so a malformed caller cannot wedge the test process.
        deadline = now0 + std::chrono::seconds(10);
    } else {
        constexpr uint64_t kMaxWaitNs =
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 4);
        deadline = now0 + std::chrono::nanoseconds(
                               static_cast<int64_t>(
                                   std::min(timeout, kMaxWaitNs)));
    }
    for (;;) {
        if (d->lost) return VK_ERROR_DEVICE_LOST;
        VkResult pr = progress_device_queues_locked(d);
        if (pr != VK_SUCCESS) return pr;
        if (satisfied(&any, &all, &pending)) {
            trace_span.arg(
                aurora::trace::Args().str("result", "VK_SUCCESS"));
            return VK_SUCCESS;
        }
        if (!any_external && !pending) {
            ICD_WARN("vkWaitForFences: fences cannot become signaled (no "
                     "pending submission); returning VK_TIMEOUT");
            trace_span.arg(aurora::trace::Args().str("result", "VK_TIMEOUT"));
            return VK_TIMEOUT;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        auto remain =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                deadline - now);
        auto wait_ns = std::min(remain,
                                std::chrono::duration_cast<
                                    std::chrono::nanoseconds>(
                                    std::chrono::milliseconds(2)));
        if (wait_ns.count() <= 0)
            wait_ns = std::chrono::nanoseconds(1);
        d->submit_cv.wait_for(lock, wait_ns);
    }
    if (satisfied(&any, &all, &pending)) {
        trace_span.arg(aurora::trace::Args().str("result", "VK_SUCCESS"));
        return VK_SUCCESS;
    }
    ICD_WARN("vkWaitForFences: timed out waiting for a pending/external "
             "fence");
    trace_span.arg(aurora::trace::Args().str("result", "VK_TIMEOUT"));
    return VK_TIMEOUT;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(
    VkDevice device, const VkSemaphoreCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSemaphore* pSemaphore) {
    if (!valid_device(device) || !pCreateInfo || !pSemaphore)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO ||
        pCreateInfo->flags != 0) {
        ICD_ERROR("vkCreateSemaphore: bad sType or non-zero flags");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkSemaphoreType type = VK_SEMAPHORE_TYPE_BINARY;
    uint64_t initial_value = 0;
    const VkSemaphoreTypeCreateInfo* type_info = nullptr;
    const VkExportSemaphoreCreateInfo* export_info = nullptr;
    int semaphore_chain_count = 0;
    for (const VkBaseInStructure* b =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         b; b = b->pNext) {
        if (++semaphore_chain_count > 64) {
            ICD_ERROR("vkCreateSemaphore: malformed or cyclic pNext chain");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (b->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
            if (type_info) {
                ICD_ERROR("vkCreateSemaphore: duplicate "
                          "VkSemaphoreTypeCreateInfo in the pNext chain");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            type_info =
                reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(b);
        } else if (b->sType == VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO) {
            if (export_info) {
                ICD_ERROR("vkCreateSemaphore: duplicate "
                          "VkExportSemaphoreCreateInfo in the pNext chain");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            export_info =
                reinterpret_cast<const VkExportSemaphoreCreateInfo*>(b);
        } else {
            ICD_ERROR("vkCreateSemaphore: unsupported pNext structure "
                      "sType %u", static_cast<unsigned>(b->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (type_info) {
        type = type_info->semaphoreType;
        initial_value = type_info->initialValue;
        if (type != VK_SEMAPHORE_TYPE_BINARY &&
            type != VK_SEMAPHORE_TYPE_TIMELINE) {
            ICD_ERROR("vkCreateSemaphore: unsupported semaphore type %d",
                      static_cast<int>(type));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (type == VK_SEMAPHORE_TYPE_BINARY && initial_value != 0) {
            ICD_ERROR("vkCreateSemaphore: a binary semaphore must have "
                      "initialValue 0, not %llu",
                      static_cast<unsigned long long>(initial_value));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (type == VK_SEMAPHORE_TYPE_TIMELINE && !d->timeline_semaphore) {
            ICD_ERROR("vkCreateSemaphore: a timeline semaphore requires the "
                      "timelineSemaphore feature to be enabled at device "
                      "creation");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    bool exportable_opaque = false;
    if (export_info) {
        if (!ext_sem_core_available(d)) {
            ICD_ERROR("vkCreateSemaphore: VkExportSemaphoreCreateInfo requires "
                      "Vulkan 1.1 or the VK_KHR_external_semaphore extension "
                      "(and its capability instance extension on Vulkan 1.0)");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (export_info->sType !=
            VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO) {
            ICD_ERROR("vkCreateSemaphore: bad "
                      "VkExportSemaphoreCreateInfo sType");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((export_info->handleTypes &
             ~static_cast<VkExternalSemaphoreHandleTypeFlags>(
                 VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT)) != 0) {
            ICD_ERROR("vkCreateSemaphore: unsupported external semaphore "
                      "handle types 0x%x (only OPAQUE_FD is implemented; "
                      "SYNC_FD, Win32, dma-buf/syncobj handles are rejected)",
                      static_cast<unsigned>(export_info->handleTypes));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        exportable_opaque =
            (export_info->handleTypes &
             VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) != 0;
    }
    VkSemaphore_T* s = new_obj_alloc<VkSemaphore_T>(pAllocator);
    if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->h.type = ObjType::Semaphore;
    s->device = d;
    s->type = type;
    s->value = initial_value;
    s->exportable_opaque = exportable_opaque;
    *pSemaphore = reinterpret_cast<VkSemaphore>(s);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroySemaphore(VkDevice device, VkSemaphore semaphore,
                   const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !semaphore) return;
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(semaphore);
    if (is_obj(&s->h, ObjType::Semaphore)) {
        {
            std::lock_guard<std::mutex> lock(s->mutex);
            sem_close_current_locked(s);
            sem_clear_saved_locked(s);
        }
        free_obj(s);
    }
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreCounterValue(
    VkDevice device, VkSemaphore semaphore, uint64_t* pValue) {
    if (!valid_device(device) || !pValue) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(semaphore);
    if (!is_obj(&s->h, ObjType::Semaphore) || s->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) {
        ICD_ERROR("vkGetSemaphoreCounterValue: only timeline semaphores have a "
                  "counter value");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkResult pr = progress_device_if_needed(d);
    if (pr != VK_SUCCESS) return pr;
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    std::lock_guard<std::mutex> lock(s->mutex);
    uint64_t v = 0;
    if (!sem_current_timeline_locked(s, &v,
                                     "vkGetSemaphoreCounterValue"))
        return VK_ERROR_INITIALIZATION_FAILED;
    *pValue = v;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphores(
    VkDevice device, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    aurora::trace::Span trace_span(
        "vkWaitSemaphores",
        aurora::trace::Args()
            .num("semaphoreCount", pWaitInfo ? pWaitInfo->semaphoreCount : 0)
            .num("flags", pWaitInfo ? static_cast<int>(pWaitInfo->flags) : 0)
            .u64("timeout", timeout));
    if (!valid_device(device) || !pWaitInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (pWaitInfo->semaphoreCount == 0) {
        ICD_ERROR("vkWaitSemaphores: semaphoreCount must be non-zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pWaitInfo->pSemaphores || !pWaitInfo->pValues) {
        ICD_ERROR("vkWaitSemaphores: pSemaphores and pValues must be non-null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pWaitInfo->flags & ~VK_SEMAPHORE_WAIT_ANY_BIT) {
        ICD_ERROR("vkWaitSemaphores: unsupported flags 0x%x",
                  static_cast<unsigned>(pWaitInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    std::vector<VkSemaphore_T*> sems(pWaitInfo->semaphoreCount);
    for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; ++i) {
        VkSemaphore_T* s =
            reinterpret_cast<VkSemaphore_T*>(pWaitInfo->pSemaphores[i]);
        if (!is_obj(&s->h, ObjType::Semaphore) || s->device != d)
            return VK_ERROR_INITIALIZATION_FAILED;
        if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) {
            ICD_ERROR("vkWaitSemaphores: only timeline semaphores can be "
                      "waited on");
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        sems[i] = s;
    }
    bool read_failed = false;
    auto satisfied = [&]() {
        bool all_ok = true, any_ok = false;
        for (uint32_t i = 0; i < sems.size(); ++i) {
            std::lock_guard<std::mutex> lock(sems[i]->mutex);
            uint64_t v = 0;
            if (!sem_current_timeline_locked(sems[i], &v,
                                             "vkWaitSemaphores")) {
                read_failed = true;
                return false;
            }
            if (v >= pWaitInfo->pValues[i])
                any_ok = true;
            else
                all_ok = false;
        }
        return (pWaitInfo->flags & VK_SEMAPHORE_WAIT_ANY_BIT) ? any_ok
                                                              : all_ok;
    };
    VkResult progress_result = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> lock(d->submit_mutex);
        if (d->lost) return VK_ERROR_DEVICE_LOST;
        progress_result = progress_device_queues_locked(d);
    }
    if (progress_result != VK_SUCCESS) return progress_result;
    if (satisfied()) return VK_SUCCESS;
    if (read_failed) return VK_ERROR_INITIALIZATION_FAILED;
    if (timeout == 0) return VK_TIMEOUT;
    auto deadline = std::chrono::steady_clock::time_point::max();
    if (timeout != UINT64_MAX) {
        // steady_clock's duration is signed; clamp a very large u64 timeout
        // instead of overflowing the addition.
        constexpr uint64_t kMaxWaitNs =
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 4);
        const auto ns = std::chrono::nanoseconds(
            static_cast<int64_t>(std::min(timeout, kMaxWaitNs)));
        deadline = std::chrono::steady_clock::now() + ns;
    }
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (timeout != UINT64_MAX && now >= deadline) return VK_TIMEOUT;
        auto wait_ns = std::chrono::nanoseconds(
            std::chrono::milliseconds(1));
        if (timeout != UINT64_MAX) {
            auto remain =
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    deadline - now);
            if (remain < wait_ns) wait_ns = remain;
            if (wait_ns.count() <= 0)
                wait_ns = std::chrono::nanoseconds(1);
        }
        {
            std::unique_lock<std::mutex> lock(d->submit_mutex);
            if (d->lost) return VK_ERROR_DEVICE_LOST;
            d->submit_cv.wait_for(lock, wait_ns);
            if (d->lost) return VK_ERROR_DEVICE_LOST;
            progress_result = progress_device_queues_locked(d);
        }
        if (progress_result != VK_SUCCESS) return progress_result;
        if (satisfied()) return VK_SUCCESS;
        if (read_failed) return VK_ERROR_INITIALIZATION_FAILED;
        if (timeout != UINT64_MAX &&
            std::chrono::steady_clock::now() >= deadline)
            return VK_TIMEOUT;
    }
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkSignalSemaphore(
    VkDevice device, const VkSemaphoreSignalInfo* pSignalInfo) {
    aurora::trace::Span trace_span(
        "vkSignalSemaphore",
        aurora::trace::Args()
            .u64("semaphore",
                 pSignalInfo
                     ? reinterpret_cast<uintptr_t>(pSignalInfo->semaphore)
                     : 0)
            .u64("value", pSignalInfo ? pSignalInfo->value : 0));
    if (!valid_device(device) || !pSignalInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkSemaphore_T* s =
        reinterpret_cast<VkSemaphore_T*>(pSignalInfo->semaphore);
    if (!is_obj(&s->h, ObjType::Semaphore) || s->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) {
        ICD_ERROR("vkSignalSemaphore: only timeline semaphores can be "
                  "signaled from the host");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pSignalInfo->sType != VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO ||
        pSignalInfo->pNext != nullptr) {
        ICD_ERROR("vkSignalSemaphore: bad sType or unsupported pNext");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::string error;
    {
        std::lock_guard<std::mutex> lock(s->mutex);
        if (!sem_timeline_signal_locked(s, pSignalInfo->value,
                                        "vkSignalSemaphore", &error)) {
            ICD_ERROR("vkSignalSemaphore: %s", error.c_str());
            return VK_ERROR_INITIALIZATION_FAILED;
        }
    }
    s->cv.notify_all();
    {
        std::lock_guard<std::mutex> lock(d->submit_mutex);
        VkResult pr = progress_device_queues_locked(d);
        d->submit_cv.notify_all();
        if (pr != VK_SUCCESS) return pr;
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreCounterValueKHR(
    VkDevice device, VkSemaphore semaphore, uint64_t* pValue) {
    return vkGetSemaphoreCounterValue(device, semaphore, pValue);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkWaitSemaphoresKHR(
    VkDevice device, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    return vkWaitSemaphores(device, pWaitInfo, timeout);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkSignalSemaphoreKHR(
    VkDevice device, const VkSemaphoreSignalInfo* pSignalInfo) {
    return vkSignalSemaphore(device, pSignalInfo);
}

// ---------------------------------------------------------------------------
// External fence/semaphore FD entry points (VK_KHR_external_*_fd)
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkImportFenceFdKHR(
    VkDevice device, const VkImportFenceFdInfoKHR* pImportFenceFdInfo) {
    if (!valid_device(device) || !pImportFenceFdInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    const VkImportFenceFdInfoKHR& info = *pImportFenceFdInfo;
    if (!ext_fence_fd_available(d)) {
        ICD_ERROR("vkImportFenceFdKHR: requires the "
                  "VK_KHR_external_fence_fd device extension (and its "
                  "external_fence/capabilities dependencies)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (info.sType != VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR ||
        info.pNext != nullptr) {
        ICD_ERROR("vkImportFenceFdKHR: bad sType or unsupported pNext");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((info.flags & ~VK_FENCE_IMPORT_TEMPORARY_BIT) != 0) {
        ICD_ERROR("vkImportFenceFdKHR: unsupported import flags 0x%x",
                  static_cast<unsigned>(info.flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (info.handleType != VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        ICD_ERROR("vkImportFenceFdKHR: unsupported external fence handle type "
                  "0x%x (only OPAQUE_FD is implemented; SYNC_FD and Win32 are "
                  "rejected)",
                  static_cast<unsigned>(info.handleType));
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    VkFence_T* f = reinterpret_cast<VkFence_T*>(info.fence);
    if (!is_obj(&f->h, ObjType::Fence) || f->device != d) {
        ICD_ERROR("vkImportFenceFdKHR: invalid or foreign fence");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info.fd < 0 || !ext_fd_valid(info.fd)) {
        ICD_ERROR("vkImportFenceFdKHR: invalid file descriptor %d", info.fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (!ext_owned_try_add(info.fd)) {
        ICD_ERROR("vkImportFenceFdKHR: file descriptor %d is already owned by "
                  "Vulkan", info.fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    bool known = false;
    if (!ext_check_kind(info.fd, ExtPayloadKind::Fence, &known)) {
        ext_owned_forget(info.fd);
        ICD_ERROR("vkImportFenceFdKHR: file descriptor %d refers to a "
                  "non-fence external synchronization payload", info.fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    {
        std::lock_guard<std::mutex> lock(f->mutex);
        if ((info.flags & VK_FENCE_IMPORT_TEMPORARY_BIT) != 0) {
            if (!f->temporary) {
                f->saved_valid = true;
                f->saved_fd = f->fd;
                f->saved_signaled = f->signaled;
                f->saved_exportable_opaque = f->exportable_opaque;
                f->saved_imported = f->imported;
                f->temporary = true;
            } else {
                fence_close_current_locked(f);
            }
            f->fd = info.fd;
            f->signaled = false;
            f->exportable_opaque = true;
            f->imported = true;
        } else {
            fence_close_current_locked(f);
            fence_clear_saved_locked(f);
            f->fd = info.fd;
            f->signaled = false;
            f->exportable_opaque = true;
            f->imported = true;
            f->temporary = false;
        }
    }
    ext_register_kind(info.fd, ExtPayloadKind::Fence);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetFenceFdKHR(
    VkDevice device, const VkFenceGetFdInfoKHR* pGetFdInfo, int* pFd) {
    if (!valid_device(device) || !pGetFdInfo || !pFd)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (!ext_fence_fd_available(d)) {
        ICD_ERROR("vkGetFenceFdKHR: requires the "
                  "VK_KHR_external_fence_fd device extension (and its "
                  "external_fence/capabilities dependencies)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkFenceGetFdInfoKHR& info = *pGetFdInfo;
    if (info.sType != VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR ||
        info.pNext != nullptr) {
        ICD_ERROR("vkGetFenceFdKHR: bad sType or unsupported pNext");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info.handleType != VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        ICD_ERROR("vkGetFenceFdKHR: unsupported external fence handle type "
                  "0x%x (only OPAQUE_FD is implemented; SYNC_FD and Win32 are "
                  "rejected)",
                  static_cast<unsigned>(info.handleType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkFence_T* f = reinterpret_cast<VkFence_T*>(info.fence);
    if (!is_obj(&f->h, ObjType::Fence) || f->device != d) {
        ICD_ERROR("vkGetFenceFdKHR: invalid or foreign fence");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::lock_guard<std::mutex> lock(f->mutex);
    if (!f->exportable_opaque) {
        ICD_ERROR("vkGetFenceFdKHR: fence was not created with OPAQUE_FD in "
                  "VkExportFenceCreateInfo::handleTypes (and its current "
                  "payload is not an imported OPAQUE_FD)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    std::string error;
    if (!fence_ensure_fd_locked(f, &error)) {
        ICD_ERROR("vkGetFenceFdKHR: %s", error.c_str());
        return VK_ERROR_TOO_MANY_OBJECTS;
    }
    int new_fd = ext_dup_cloexec(f->fd);
    if (new_fd < 0) {
        ICD_ERROR("vkGetFenceFdKHR: dup of fence fd failed: %s",
                  std::strerror(errno));
        return VK_ERROR_TOO_MANY_OBJECTS;
    }
    ext_note_exported_kind(new_fd, ExtPayloadKind::Fence);
    *pFd = new_fd;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkImportSemaphoreFdKHR(
    VkDevice device,
    const VkImportSemaphoreFdInfoKHR* pImportSemaphoreFdInfo) {
    if (!valid_device(device) || !pImportSemaphoreFdInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    const VkImportSemaphoreFdInfoKHR& info = *pImportSemaphoreFdInfo;
    if (!ext_sem_fd_available(d)) {
        ICD_ERROR("vkImportSemaphoreFdKHR: requires the "
                  "VK_KHR_external_semaphore_fd device extension (and its "
                  "external_semaphore/capabilities dependencies)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (info.sType != VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR ||
        info.pNext != nullptr) {
        ICD_ERROR("vkImportSemaphoreFdKHR: bad sType or unsupported pNext");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((info.flags & ~VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) != 0) {
        ICD_ERROR("vkImportSemaphoreFdKHR: unsupported import flags 0x%x",
                  static_cast<unsigned>(info.flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (info.handleType != VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        ICD_ERROR("vkImportSemaphoreFdKHR: unsupported external semaphore "
                  "handle type 0x%x (only OPAQUE_FD is implemented; SYNC_FD, "
                  "Win32, dma-buf/syncobj are rejected)",
                  static_cast<unsigned>(info.handleType));
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(info.semaphore);
    if (!is_obj(&s->h, ObjType::Semaphore) || s->device != d) {
        ICD_ERROR("vkImportSemaphoreFdKHR: invalid or foreign semaphore");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const bool temporary =
        (info.flags & VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) != 0;
    if (temporary && s->type == VK_SEMAPHORE_TYPE_TIMELINE) {
        ICD_ERROR("vkImportSemaphoreFdKHR: "
                  "VK_SEMAPHORE_IMPORT_TEMPORARY_BIT is invalid for a timeline "
                  "semaphore payload");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info.fd < 0 || !ext_fd_valid(info.fd)) {
        ICD_ERROR("vkImportSemaphoreFdKHR: invalid file descriptor %d",
                  info.fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    if (!ext_owned_try_add(info.fd)) {
        ICD_ERROR("vkImportSemaphoreFdKHR: file descriptor %d is already "
                  "owned by Vulkan", info.fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    const ExtPayloadKind expected =
        s->type == VK_SEMAPHORE_TYPE_TIMELINE
            ? ExtPayloadKind::SemaphoreTimeline
            : ExtPayloadKind::SemaphoreBinary;
    bool known = false;
    if (!ext_check_kind(info.fd, expected, &known)) {
        ext_owned_forget(info.fd);
        ICD_ERROR("vkImportSemaphoreFdKHR: file descriptor %d does not match "
                  "the destination semaphore type", info.fd);
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }
    uint64_t timeline_value = 0;
    if (s->type == VK_SEMAPHORE_TYPE_TIMELINE) {
        if (!ext_fd_read_timeline(info.fd, &timeline_value,
                                  "vkImportSemaphoreFdKHR")) {
            ext_owned_forget(info.fd);
            ICD_ERROR("vkImportSemaphoreFdKHR: file descriptor %d does not "
                      "carry a readable timeline value", info.fd);
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
    }
    {
        std::lock_guard<std::mutex> lock(s->mutex);
        if (temporary) {
            if (!s->temporary) {
                s->saved_valid = true;
                s->saved_fd = s->fd;
                s->saved_type = s->type;
                s->saved_value = s->value;
                s->saved_binary_signaled = s->binary_signaled;
                s->saved_exportable_opaque = s->exportable_opaque;
                s->saved_imported = s->imported;
                s->temporary = true;
            } else {
                sem_close_current_locked(s);
            }
            s->fd = info.fd;
            s->binary_signaled = false;
            s->exportable_opaque = true;
            s->imported = true;
        } else {
            sem_close_current_locked(s);
            sem_clear_saved_locked(s);
            s->fd = info.fd;
            s->exportable_opaque = true;
            s->imported = true;
            s->temporary = false;
            if (s->type == VK_SEMAPHORE_TYPE_TIMELINE)
                s->value = timeline_value;
            else
                s->binary_signaled = false;
        }
    }
    ext_register_kind(info.fd, expected);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetSemaphoreFdKHR(
    VkDevice device, const VkSemaphoreGetFdInfoKHR* pGetFdInfo, int* pFd) {
    if (!valid_device(device) || !pGetFdInfo || !pFd)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    if (!ext_sem_fd_available(d)) {
        ICD_ERROR("vkGetSemaphoreFdKHR: requires the "
                  "VK_KHR_external_semaphore_fd device extension (and its "
                  "external_semaphore/capabilities dependencies)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const VkSemaphoreGetFdInfoKHR& info = *pGetFdInfo;
    if (info.sType != VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR ||
        info.pNext != nullptr) {
        ICD_ERROR("vkGetSemaphoreFdKHR: bad sType or unsupported pNext");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (info.handleType !=
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        ICD_ERROR("vkGetSemaphoreFdKHR: unsupported external semaphore handle "
                  "type 0x%x (only OPAQUE_FD is implemented; SYNC_FD, Win32, "
                  "dma-buf/syncobj are rejected)",
                  static_cast<unsigned>(info.handleType));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkSemaphore_T* s = reinterpret_cast<VkSemaphore_T*>(info.semaphore);
    if (!is_obj(&s->h, ObjType::Semaphore) || s->device != d) {
        ICD_ERROR("vkGetSemaphoreFdKHR: invalid or foreign semaphore");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::lock_guard<std::mutex> lock(s->mutex);
    if (!s->exportable_opaque) {
        ICD_ERROR("vkGetSemaphoreFdKHR: semaphore was not created with "
                  "OPAQUE_FD in VkExportSemaphoreCreateInfo::handleTypes "
                  "(and its current payload is not an imported OPAQUE_FD)");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    std::string error;
    if (!sem_ensure_fd_locked(s, "vkGetSemaphoreFdKHR", &error)) {
        ICD_ERROR("vkGetSemaphoreFdKHR: %s", error.c_str());
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    int new_fd = ext_dup_cloexec(s->fd);
    if (new_fd < 0) {
        ICD_ERROR("vkGetSemaphoreFdKHR: dup of semaphore fd failed: %s",
                  std::strerror(errno));
        return VK_ERROR_TOO_MANY_OBJECTS;
    }
    ext_note_exported_kind(new_fd, s->type == VK_SEMAPHORE_TYPE_TIMELINE
                                     ? ExtPayloadKind::SemaphoreTimeline
                                     : ExtPayloadKind::SemaphoreBinary);
    *pFd = new_fd;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateEvent(VkDevice device, const VkEventCreateInfo* pCreateInfo,
              const VkAllocationCallbacks* pAllocator, VkEvent* pEvent) {
    if (!valid_device(device) || !pCreateInfo || !pEvent)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_EVENT_CREATE_INFO ||
        pCreateInfo->pNext ||
        (pCreateInfo->flags &
         ~VK_EVENT_CREATE_DEVICE_ONLY_BIT) != 0) {
        ICD_ERROR("vkCreateEvent: bad sType/flags/pNext");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkEvent_T* e = new_obj_alloc<VkEvent_T>(pAllocator);
    if (!e) return VK_ERROR_OUT_OF_HOST_MEMORY;
    e->h.type = ObjType::Event;
    e->device = reinterpret_cast<VkDevice_T*>(device);
    e->device_only =
        (pCreateInfo->flags & VK_EVENT_CREATE_DEVICE_ONLY_BIT) != 0;
    *pEvent = reinterpret_cast<VkEvent>(e);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyEvent(VkDevice device, VkEvent event,
               const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !event) return;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (is_obj(&e->h, ObjType::Event)) free_obj(e);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkGetEventStatus(VkDevice device,
                                                            VkEvent event) {
    if (!valid_device(device) || !event) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (!is_obj(&e->h, ObjType::Event) || e->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (e->device_only) {
        ICD_ERROR("vkGetEventStatus: a device-only event has no host status");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::lock_guard<std::mutex> lock(d->submit_mutex);
    return e->signaled ? VK_EVENT_SET : VK_EVENT_RESET;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkSetEvent(VkDevice device,
                                                      VkEvent event) {
    if (!valid_device(device) || !event) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (!is_obj(&e->h, ObjType::Event) || e->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (e->device_only) {
        ICD_ERROR("vkSetEvent: a device-only event cannot be set from the host");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    {
        std::lock_guard<std::mutex> lock(d->submit_mutex);
        e->signaled = true;
        e->signal_source = EventSignalSource::Host;
        e->legacy_stage_mask = 0;
        e->sync2_dependency = DependencySnapshot{};
        VkResult pr = progress_device_queues_locked(d);
        d->submit_cv.notify_all();
        if (pr != VK_SUCCESS) return pr;
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetEvent(VkDevice device,
                                                        VkEvent event) {
    if (!valid_device(device) || !event) return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (device_lost(d)) return VK_ERROR_DEVICE_LOST;
    VkEvent_T* e = reinterpret_cast<VkEvent_T*>(event);
    if (!is_obj(&e->h, ObjType::Event) || e->device != d)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (e->device_only) {
        ICD_ERROR("vkResetEvent: a device-only event cannot be reset from the "
                  "host");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    {
        std::lock_guard<std::mutex> lock(d->submit_mutex);
        e->signaled = false;
        e->signal_source = EventSignalSource::None;
        e->legacy_stage_mask = 0;
        e->sync2_dependency = DependencySnapshot{};
        d->submit_cv.notify_all();
    }
    return VK_SUCCESS;
}
