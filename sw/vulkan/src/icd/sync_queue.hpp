// Queue-submission scheduler helpers for the Aurora Vulkan ICD.
//
// This header is included inside icd.cpp's anonymous namespace after the
// command-buffer executor, semaphore/fence helpers and queue-signal helper are
// defined.  It implements the bounded asynchronous behavior required by
// Vulkan 1.1 synchronization:
//
//   * a submission whose wait semaphore/event values are already satisfied
//     executes immediately (preserving the synchronous RefBackend/RTL path);
//   * wait-before-signal submissions (host-set events, timeline wait values
//     signaled later by the host or another queue, external binary semaphore
//     fds) are parked in FIFO order per queue and executed once their waits are
//     satisfied, driven by subsequent API calls and host waits;
//   * multiple queues can make independent progress, including wait-before-
//     signal dependencies between queues;
//   * a fence signals only after every submission in its vkQueueSubmit batch
//     retires, and malformed/failed executions fail loudly (device lost).
#pragma once

#include <map>
#include <string>
#include <vector>

struct PendingQueueJob {
    struct SemWait {
        VkSemaphore_T* semaphore = nullptr;
        uint64_t value = 0;
    };
    struct SemSignal {
        VkSemaphore_T* semaphore = nullptr;
        uint64_t value = 0;
    };
    std::vector<SemWait> waits;
    std::vector<SemSignal> signals;
    std::vector<VkCommandBuffer_T*> command_buffers;
    // Attached to the final submission chunk of a vkQueueSubmit/vkQueueSubmit2
    // call; signals only after that chunk retires.
    VkFence_T* fence = nullptr;
    const char* api = "vkQueueSubmit";
};

namespace {

// Simulates the in-order event set/reset/wait transitions of a command buffer
// (including recursively executed secondaries) without mutating real event
// state.  Returns true when every WaitEvents is signaled at that point in the
// stream; a false return with an empty *error means "not yet signaled".
bool scan_event_waits_ready(VkCommandBuffer_T* cb,
                            std::map<VkEvent_T*, bool>& overrides,
                            std::string* error) {
    if (!cb || !is_obj(&cb->h, ObjType::CommandBuffer)) {
        if (error) *error = "queue submission references an invalid command "
                            "buffer";
        return false;
    }
    for (const Cmd& c : cb->cmds) {
        switch (c.kind) {
            case Cmd::Kind::SetEvent: {
                VkEvent_T* e = c.event;
                if (!e || !is_obj(&e->h, ObjType::Event)) {
                    if (error) *error = "vkCmdSetEvent references an invalid "
                                        "event at execution";
                    return false;
                }
                overrides[e] = true;
                break;
            }
            case Cmd::Kind::ResetEvent: {
                VkEvent_T* e = c.event;
                if (!e || !is_obj(&e->h, ObjType::Event)) {
                    if (error) *error = "vkCmdResetEvent references an invalid "
                                        "event at execution";
                    return false;
                }
                overrides[e] = false;
                break;
            }
            case Cmd::Kind::WaitEvents: {
                for (VkEvent_T* e : c.wait_events) {
                    if (!e || !is_obj(&e->h, ObjType::Event)) {
                        if (error)
                            *error = "vkCmdWaitEvents references an invalid "
                                     "event at execution";
                        return false;
                    }
                    auto it = overrides.find(e);
                    const bool signaled =
                        it != overrides.end() ? it->second : e->signaled;
                    if (!signaled) return false;
                }
                break;
            }
            case Cmd::Kind::ExecuteCommands: {
                for (VkCommandBuffer_T* sec : c.secondary_cmds) {
                    if (!scan_event_waits_ready(sec, overrides, error))
                        return false;
                }
                break;
            }
            default:
                break;
        }
    }
    return true;
}

enum class JobWaitState { Ready, NotReady, Invalid };

JobWaitState check_pending_job_ready(VkDevice_T* d, PendingQueueJob* job,
                                     std::string* error) {
    for (const PendingQueueJob::SemWait& w : job->waits) {
        VkSemaphore_T* s = w.semaphore;
        if (!s || !is_obj(&s->h, ObjType::Semaphore) || s->device != d) {
            if (error) *error = "queue wait references an invalid semaphore";
            return JobWaitState::Invalid;
        }
        if (s->type == VK_SEMAPHORE_TYPE_TIMELINE) {
            std::lock_guard<std::mutex> lock(s->mutex);
            uint64_t current = 0;
            if (!sem_current_timeline_locked(s, &current, job->api)) {
                if (error) *error = "timeline semaphore wait value is invalid";
                return JobWaitState::Invalid;
            }
            if (current < w.value) return JobWaitState::NotReady;
        } else {
            if (!binary_semaphore_wait_ready(s))
                return JobWaitState::NotReady;
        }
    }
    std::map<VkEvent_T*, bool> event_overrides;
    for (VkCommandBuffer_T* cb : job->command_buffers) {
        if (!scan_event_waits_ready(cb, event_overrides, error)) {
            return error && !error->empty() ? JobWaitState::Invalid
                                            : JobWaitState::NotReady;
        }
    }
    return JobWaitState::Ready;
}

bool complete_job_fence_locked(VkFence_T* f, const char* what,
                               std::string* error) {
    if (!f) return true;
    if (!is_obj(&f->h, ObjType::Fence)) {
        if (error) *error = std::string(what) +
                            ": fence was destroyed before submission retired";
        return false;
    }
    std::lock_guard<std::mutex> lock(f->mutex);
    if (f->pending_jobs > 0) --f->pending_jobs;
    if (!fence_signal_locked(f, what, error)) {
        if (error && error->empty()) *error = "fence signal failed";
        return false;
    }
    return true;
}

void abort_pending_jobs_locked(VkDevice_T* d, const char* why) {
    if (!d) return;
    for (uint32_t qi = 0; qi < d->queue_count; ++qi) {
        VkQueue_T& q = d->queues[qi];
        for (PendingQueueJob* job : q.pending_jobs) {
            if (!job) continue;
            if (job->fence) {
                VkFence_T* f = job->fence;
                if (is_obj(&f->h, ObjType::Fence)) {
                    std::lock_guard<std::mutex> lock(f->mutex);
                    if (f->pending_jobs > 0) --f->pending_jobs;
                    std::string error;
                    if (!fence_signal_locked(f, why, &error))
                        ICD_ERROR("%s: fence signal best-effort failed: %s",
                                  why, error.c_str());
                }
            }
            delete job;
        }
        q.pending_jobs.clear();
    }
    d->submit_cv.notify_all();
}

void destroy_pending_jobs_locked(VkDevice_T* d) {
    if (!d) return;
    for (uint32_t qi = 0; qi < d->queue_count; ++qi) {
        VkQueue_T& q = d->queues[qi];
        for (PendingQueueJob* job : q.pending_jobs) {
            if (!job) continue;
            if (job->fence && is_obj(&job->fence->h, ObjType::Fence)) {
                std::lock_guard<std::mutex> lock(job->fence->mutex);
                if (job->fence->pending_jobs > 0) --job->fence->pending_jobs;
            }
            delete job;
        }
        q.pending_jobs.clear();
    }
    d->submit_cv.notify_all();
}

VkResult execute_pending_job_locked(VkDevice_T* d, PendingQueueJob* job,
                                    std::string* error) {
    for (const PendingQueueJob::SemWait& w : job->waits) {
        VkSemaphore_T* s = w.semaphore;
        if (!s || !is_obj(&s->h, ObjType::Semaphore) || s->device != d) {
            *error = "queue wait semaphore was destroyed before submission";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (s->type == VK_SEMAPHORE_TYPE_TIMELINE) {
            std::lock_guard<std::mutex> lock(s->mutex);
            uint64_t current = 0;
            if (!sem_current_timeline_locked(s, &current, job->api) ||
                current < w.value) {
                *error = "timeline semaphore wait value is no longer "
                         "satisfied";
                return VK_ERROR_DEVICE_LOST;
            }
        } else if (!wait_binary_semaphore(s, job->api)) {
            *error = "binary semaphore wait was not signaled";
            return VK_ERROR_DEVICE_LOST;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (VkCommandBuffer_T* cb : job->command_buffers) {
        if (!cb || !is_obj(&cb->h, ObjType::CommandBuffer) ||
            cb->is_secondary || !cb->executable || cb->device != d) {
            *error = "queued command buffer is invalid or not executable";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        std::string err;
        VkResult r = execute_command_buffer(d, cb, &err);
        if (r != VK_SUCCESS) {
            *error = err.empty() ? "command buffer execution failed" : err;
            return r;
        }
    }
    for (const PendingQueueJob::SemSignal& s : job->signals) {
        VkSemaphore_T* sem = s.semaphore;
        if (!sem || !is_obj(&sem->h, ObjType::Semaphore) ||
            sem->device != d) {
            *error = "queue signal semaphore was destroyed before submission "
                     "retired";
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (!queue_signal(d, sem, s.value, job->api)) {
            if (error->empty()) *error = "queue semaphore signal failed";
            return VK_ERROR_DEVICE_LOST;
        }
    }
    if (job->fence) {
        std::string err;
        if (!complete_job_fence_locked(job->fence, job->api, &err)) {
            if (error->empty()) *error = err;
            return VK_ERROR_DEVICE_LOST;
        }
        d->submit_cv.notify_all();
    }
    return VK_SUCCESS;
}

VkResult progress_device_queues_locked(VkDevice_T* d) {
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    if (d->lost) return VK_ERROR_DEVICE_LOST;
    for (;;) {
        bool progressed = false;
        for (uint32_t qi = 0; qi < d->queue_count; ++qi) {
            VkQueue_T& q = d->queues[qi];
            while (!q.pending_jobs.empty()) {
                PendingQueueJob* job = q.pending_jobs.front();
                std::string error;
                JobWaitState state = check_pending_job_ready(d, job, &error);
                if (state == JobWaitState::NotReady) break;
                if (state == JobWaitState::Invalid) {
                    const std::string api =
                        job->api ? job->api : "queue submission";
                    ICD_ERROR("%s: %s", api.c_str(),
                              error.empty() ? "invalid queued wait" :
                                              error.c_str());
                    q.pending_jobs.erase(q.pending_jobs.begin());
                    if (job->fence) {
                        VkFence_T* f = job->fence;
                        if (is_obj(&f->h, ObjType::Fence)) {
                            std::lock_guard<std::mutex> lock(f->mutex);
                            if (f->pending_jobs > 0) --f->pending_jobs;
                            std::string ferr;
                            fence_signal_locked(f, api.c_str(), &ferr);
                        }
                    }
                    delete job;
                    abort_pending_jobs_locked(d, api.c_str());
                    d->lost = true;
                    d->submit_cv.notify_all();
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                q.pending_jobs.erase(q.pending_jobs.begin());
                VkResult r = execute_pending_job_locked(d, job, &error);
                if (r != VK_SUCCESS) {
                    const std::string api =
                        job->api ? job->api : "queue submission";
                    ICD_ERROR("%s: %s", api.c_str(),
                              error.empty() ? "queued execution failed" :
                                              error.c_str());
                    if (job->fence) {
                        VkFence_T* f = job->fence;
                        if (is_obj(&f->h, ObjType::Fence)) {
                            std::lock_guard<std::mutex> lock(f->mutex);
                            if (f->pending_jobs > 0) --f->pending_jobs;
                            std::string ferr;
                            fence_signal_locked(f, api.c_str(), &ferr);
                        }
                    }
                    delete job;
                    abort_pending_jobs_locked(d, api.c_str());
                    d->lost = true;
                    d->submit_cv.notify_all();
                    return r;
                }
                delete job;
                progressed = true;
            }
        }
        if (!progressed) break;
    }
    return VK_SUCCESS;
}

void enqueue_pending_job_locked(VkQueue_T* q, PendingQueueJob* job) {
    q->pending_jobs.push_back(job);
}

// Blocks until one queue (or every queue) has no pending submissions, driving
// ready work and bounded by the same safety cap as queue-side timeline waits
// so a malformed wait-before-signal chain fails loudly instead of wedging.
VkResult wait_for_queues_idle(VkDevice_T* d, VkQueue_T* only_queue,
                              const char* what) {
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    const auto deadline =
        std::chrono::steady_clock::now() + kTimelineWaitLimit;
    std::unique_lock<std::mutex> lock(d->submit_mutex);
    for (;;) {
        if (d->lost) return VK_ERROR_DEVICE_LOST;
        VkResult r = progress_device_queues_locked(d);
        if (r != VK_SUCCESS) return r;
        bool busy = false;
        if (only_queue) {
            busy = !only_queue->pending_jobs.empty();
        } else {
            for (uint32_t qi = 0; qi < d->queue_count; ++qi)
                if (!d->queues[qi].pending_jobs.empty()) busy = true;
        }
        if (!busy) return VK_SUCCESS;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            ICD_ERROR("%s: queued work did not become ready (unreachable "
                      "wait-before-signal dependency)",
                      what ? what : "wait idle");
            return VK_ERROR_DEVICE_LOST;
        }
        auto remain =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - now);
        int wait_ms = static_cast<int>(std::min<int64_t>(remain.count(), 5));
        if (wait_ms < 0) wait_ms = 0;
        d->submit_cv.wait_for(lock, std::chrono::milliseconds(wait_ms));
    }
}

VkResult progress_device_if_needed(VkDevice_T* d) {
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    std::lock_guard<std::mutex> lock(d->submit_mutex);
    return progress_device_queues_locked(d);
}
}  // namespace
