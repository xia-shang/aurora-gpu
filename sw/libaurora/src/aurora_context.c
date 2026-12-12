/*
 * G7.5 user-space context, VM, queue and timeline-fence ABI.
 *
 * Handles and the per-context GPU virtual-address map are managed here.  A
 * backend only has to ring one queue doorbell (aurora_backend_ops.queue_submit)
 * and advertise supports_contexts; it never owns handle lifetime or the
 * isolation rules.  The mock backend retires work synchronously, which makes
 * contexts, VM maps and fences deterministic for the unit tests.  A backend
 * without the hook (the current Verilator script backend) is rejected loudly by
 * aurora_context_create() instead of pretending to provide isolation.
 *
 * No kernel module or DRM is implemented here: this is the user-space half of
 * the ABI, shaped so an ioctl backend can implement the same entry points.
 */
#define _POSIX_C_SOURCE 200809L

#include "aurora_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* CP/ABI fault codes (docs/cp-abi.md section 7). */
#define AURORA_CTX_FAULT_BAD_DESCRIPTOR 0x41u

#define AURORA_MAX_ASID 255u
#define AURORA_MAX_RING_BYTES (1024u * 1024u)

static struct aurora_context *live_context(const aurora_context *ctx) {
    if (ctx == NULL || ctx->dev == NULL) {
        return NULL;
    }
    for (struct aurora_context *it = ctx->dev->contexts; it != NULL;
         it = it->next) {
        if (it == ctx) {
            return it;
        }
    }
    return NULL;
}

static struct aurora_queue *live_queue(const aurora_queue *q) {
    if (q == NULL || q->ctx == NULL) {
        return NULL;
    }
    for (struct aurora_queue *it = q->ctx->queues; it != NULL; it = it->next) {
        if (it == q) {
            return it;
        }
    }
    return NULL;
}

static unsigned vm_map_count(const aurora_context *ctx) {
    unsigned n = 0;
    for (const struct aurora_vm_map *m = ctx->maps; m != NULL; m = m->next) {
        n++;
    }
    return n;
}

static bool asid_in_use(const aurora_device *dev, uint16_t asid) {
    for (const struct aurora_context *it = dev->contexts; it != NULL;
         it = it->next) {
        if (it->asid == asid) {
            return true;
        }
    }
    return false;
}

static int allocate_asid(aurora_device *dev, uint16_t requested,
                         uint16_t *out) {
    if (requested != 0u) {
        if (requested > AURORA_MAX_ASID) {
            return aurora_set_error(AURORA_ERR_INVAL,
                                    "ASID %u exceeds the 8-bit ABI range",
                                    (unsigned)requested);
        }
        if (asid_in_use(dev, requested)) {
            return aurora_set_error(AURORA_ERR_BUSY,
                                    "ASID %u is already assigned",
                                    (unsigned)requested);
        }
        *out = requested;
        return AURORA_OK;
    }
    for (uint16_t candidate = 1; candidate <= AURORA_MAX_ASID; candidate++) {
        if (!asid_in_use(dev, candidate)) {
            *out = candidate;
            return AURORA_OK;
        }
    }
    return aurora_set_error(AURORA_ERR_NOMEM,
                            "no free ASID (max %u contexts)", AURORA_MAX_ASID);
}

/* ------------------------------------------------------------------------- */
/* Context lifecycle                                                         */
/* ------------------------------------------------------------------------- */

static int backend_contexts(const aurora_device *dev) {
    if (dev->ops == NULL || !dev->ops->supports_contexts ||
        dev->ops->queue_submit == NULL) {
        return aurora_set_error(
            AURORA_ERR_NOSYS,
            "backend '%s' has no G7.5 context/VM/queue hook: the simulator "
            "script has no CP_CTX doorbell/wait/readback command and MMIO does "
            "not persist across simulator runs (docs/driver-impl.md §3.4). "
            "A real context backend is required; refusing to fake isolation.",
            dev->ops != NULL ? dev->ops->name : "none");
    }
    return AURORA_OK;
}

int aurora_context_create(aurora_device *dev, const aurora_context_desc *desc,
                          aurora_context **out) {
    aurora_clear_error();
    if (dev == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or out pointer");
    }
    int rc = backend_contexts(dev);
    if (rc != AURORA_OK) {
        return rc;
    }
    if (desc != NULL && (desc->flags != 0u || desc->reserved != 0u)) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "unknown context descriptor flags 0x%x/0x%x",
                                desc->flags, (unsigned)desc->reserved);
    }
    uint16_t asid = 0;
    rc = allocate_asid(dev, desc != NULL ? desc->asid : 0u, &asid);
    if (rc != AURORA_OK) {
        return rc;
    }
    aurora_context *ctx = calloc(1, sizeof(*ctx));
    if (ctx == NULL) {
        return aurora_set_error(AURORA_ERR_NOMEM,
                                "cannot allocate context handle");
    }
    ctx->dev = dev;
    ctx->id = ++dev->next_context_id;
    ctx->asid = asid;
    ctx->next = dev->contexts;
    dev->contexts = ctx;
    *out = ctx;
    return AURORA_OK;
}

int aurora_context_destroy(aurora_context *ctx) {
    aurora_clear_error();
    if (ctx == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    if (live->queues != NULL || live->fences != NULL || live->private_bos != 0u) {
        return aurora_set_error(
            AURORA_ERR_BUSY,
            "context %u still owns %u queue(s), private BOs or fences",
            live->id, live->queue_count);
    }
    struct aurora_vm_map *m = live->maps;
    while (m != NULL) {
        struct aurora_vm_map *next = m->next;
        free(m);
        m = next;
    }
    struct aurora_context **pp = &live->dev->contexts;
    while (*pp != NULL && *pp != live) {
        pp = &(*pp)->next;
    }
    if (*pp == live) {
        *pp = live->next;
    }
    free(live);
    return AURORA_OK;
}

int aurora_context_query(const aurora_context *ctx, aurora_context_state *out) {
    aurora_clear_error();
    if (ctx == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context or out pointer");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    memset(out, 0, sizeof(*out));
    out->context_id = live->id;
    out->asid = live->asid;
    out->queue_count = (uint16_t)live->queue_count;
    out->vm_map_count = vm_map_count(live);
    out->flags = live->faulted ? AURORA_CTX_STATE_FAULTED : 0u;
    out->fault_code = live->fault_code;
    out->reset_count = live->reset_count;
    out->fault_addr = live->fault_addr;
    out->last_fence = live->timeline_seq;
    out->completed_fence = live->completed_seq;
    return AURORA_OK;
}

int aurora_context_reset(aurora_context *ctx) {
    aurora_clear_error();
    if (ctx == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    for (aurora_queue *q = live->queues; q != NULL; q = q->next) {
        q->submitted = 0;
        q->completed = 0;
        q->last_fence = 0;
        q->ring_head = 0;
        q->ring_tail = 0;
        q->reset_count++;
    }
    live->timeline_seq = 0;
    live->completed_seq = 0;
    live->faulted = false;
    live->fault_code = 0;
    live->fault_addr = 0;
    live->reset_count++;
    return AURORA_OK;
}

/* ------------------------------------------------------------------------- */
/* VM maps                                                                   */
/* ------------------------------------------------------------------------- */

static int validate_vm_range(uint64_t va, uint64_t size, uint64_t offset) {
    if (size == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "VM map size must be non-zero");
    }
    if ((va % AURORA_VM_PAGE_SIZE) != 0u ||
        (size % AURORA_VM_PAGE_SIZE) != 0u ||
        (offset % AURORA_VM_PAGE_SIZE) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "VM va/offset/size must be %llu-byte aligned",
                                (unsigned long long)AURORA_VM_PAGE_SIZE);
    }
    if (va >= AURORA_VM_VA_LIMIT || size > AURORA_VM_VA_LIMIT - va) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "VM range [0x%llx,+0x%llx) exceeds the 40-bit VA limit",
                                (unsigned long long)va,
                                (unsigned long long)size);
    }
    return AURORA_OK;
}

int aurora_vm_map(aurora_context *ctx, aurora_bo *bo, uint64_t va,
                  uint64_t offset, uint64_t size, uint32_t flags) {
    aurora_clear_error();
    if (ctx == NULL || bo == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context or BO");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    if (bo->dev != live->dev || aurora_find_bo(live->dev, bo) == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "BO does not belong to device");
    }
    if (bo->owner != NULL && bo->owner != live) {
        return aurora_set_error(
            AURORA_ERR_PERM,
            "private BO belongs to context %u, not context %u",
            bo->owner->id, live->id);
    }
    if ((flags & ~(uint32_t)(AURORA_VM_READ | AURORA_VM_WRITE | AURORA_VM_EXEC)) !=
        0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "unknown VM flag 0x%x", flags);
    }
    int rc = validate_vm_range(va, size, offset);
    if (rc != AURORA_OK) {
        return rc;
    }
    if (offset > (uint64_t)bo->size || size > (uint64_t)bo->size - offset) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "VM range [%llu,+%llu) exceeds BO size %zu",
                                (unsigned long long)offset,
                                (unsigned long long)size, bo->size);
    }
    struct aurora_vm_map **pp = &live->maps;
    while (*pp != NULL && (*pp)->va < va) {
        pp = &(*pp)->next;
    }
    for (struct aurora_vm_map *m = live->maps; m != NULL; m = m->next) {
        uint64_t end = m->va + m->size;
        if (va < end && m->va < va + size) {
            return aurora_set_error(AURORA_ERR_BUSY,
                                    "VA [0x%llx,+0x%llx) overlaps mapping "
                                    "[0x%llx,+0x%llx)",
                                    (unsigned long long)va,
                                    (unsigned long long)size,
                                    (unsigned long long)m->va,
                                    (unsigned long long)m->size);
        }
    }
    struct aurora_vm_map *m = calloc(1, sizeof(*m));
    if (m == NULL) {
        return aurora_set_error(AURORA_ERR_NOMEM,
                                "cannot allocate VM mapping");
    }
    m->bo = bo;
    m->va = va;
    m->size = size;
    m->offset = offset;
    m->flags = flags != 0u ? flags
                           : (AURORA_VM_READ | AURORA_VM_WRITE | AURORA_VM_EXEC);
    m->next = *pp;
    *pp = m;
    return AURORA_OK;
}

int aurora_vm_unmap(aurora_context *ctx, uint64_t va, uint64_t size) {
    aurora_clear_error();
    if (ctx == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    if (size == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "VM unmap size must be non-zero");
    }
    struct aurora_vm_map **pp = &live->maps;
    while (*pp != NULL) {
        struct aurora_vm_map *m = *pp;
        if (m->va == va && m->size == size) {
            *pp = m->next;
            free(m);
            return AURORA_OK;
        }
        pp = &(*pp)->next;
    }
    return aurora_set_error(AURORA_ERR_NOENT,
                            "no exact VM mapping at [0x%llx,+0x%llx) in context %u",
                            (unsigned long long)va, (unsigned long long)size,
                            live->id);
}

/* Find the mapping containing [va, va+size) with the required permissions. */
static struct aurora_vm_map *vm_resolve(aurora_context *ctx, uint64_t va,
                                        uint64_t size, uint32_t need) {
    for (struct aurora_vm_map *m = ctx->maps; m != NULL; m = m->next) {
        if (va < m->va) {
            break;
        }
        if (size > m->size || va - m->va > m->size - size) {
            continue;
        }
        if ((m->flags & need) == need) {
            return m;
        }
        return NULL;
    }
    return NULL;
}

int aurora_bo_alloc_ctx(aurora_context *ctx, size_t size, uint32_t flags,
                        aurora_bo **out) {
    aurora_clear_error();
    if (ctx == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context or out pointer");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    int rc = aurora_bo_alloc(live->dev, size, flags, out);
    if (rc != AURORA_OK) {
        return rc;
    }
    (*out)->owner = live;
    live->private_bos++;
    return AURORA_OK;
}

bool aurora_bo_has_vm_maps(const aurora_device *dev, const aurora_bo *bo) {
    if (dev == NULL || bo == NULL) {
        return false;
    }
    for (const aurora_context *ctx = dev->contexts; ctx != NULL; ctx = ctx->next) {
        for (const struct aurora_vm_map *m = ctx->maps; m != NULL; m = m->next) {
            if (m->bo == bo) {
                return true;
            }
        }
    }
    return false;
}

/* ------------------------------------------------------------------------- */
/* Queues                                                                    */
/* ------------------------------------------------------------------------- */

int aurora_queue_create(aurora_context *ctx, const aurora_queue_desc *desc,
                        aurora_queue **out) {
    aurora_clear_error();
    if (ctx == NULL || desc == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "null context, descriptor or out pointer");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    if (desc->flags != 0u || desc->reserved != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "unknown queue descriptor flags 0x%x/0x%x",
                                desc->flags, desc->reserved);
    }
    if (desc->priority > 3u) {
        return aurora_set_error(AURORA_ERR_RANGE,
                                "queue priority %u exceeds 3", desc->priority);
    }
    if (desc->ring_size < 64u || (desc->ring_size & (desc->ring_size - 1u)) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "ring size %u is not a power of two >= 64",
                                desc->ring_size);
    }
    if (desc->ring_size > AURORA_MAX_RING_BYTES) {
        return aurora_set_error(AURORA_ERR_RANGE,
                                "ring size %u exceeds %u bytes",
                                desc->ring_size, AURORA_MAX_RING_BYTES);
    }
    if (live->queue_count >= AURORA_MAX_QUEUES_PER_CONTEXT) {
        return aurora_set_error(AURORA_ERR_NOMEM,
                                "context %u already has %u queues",
                                live->id, live->queue_count);
    }
    aurora_bo *ring = NULL;
    int rc = aurora_bo_alloc(live->dev, desc->ring_size, AURORA_BO_HOST_VISIBLE,
                             &ring);
    if (rc != AURORA_OK) {
        return rc;
    }
    aurora_queue *q = calloc(1, sizeof(*q));
    if (q == NULL) {
        (void)aurora_bo_free(live->dev, ring);
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate queue handle");
    }
    memset(live->dev->mem + ring->addr, 0, desc->ring_size);
    q->ctx = live;
    q->ring = ring;
    q->id = ++live->next_queue_id;
    q->ring_size = desc->ring_size;
    q->priority = desc->priority;
    q->flags = AURORA_QUEUE_STATE_ENABLED;
    q->next = live->queues;
    live->queues = q;
    live->queue_count++;
    *out = q;
    return AURORA_OK;
}

int aurora_queue_destroy(aurora_queue *q) {
    aurora_clear_error();
    if (q == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null queue");
    }
    aurora_queue *live = live_queue(q);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "queue does not belong to a live context");
    }
    aurora_context *ctx = live->ctx;
    aurora_queue **pp = &ctx->queues;
    while (*pp != NULL && *pp != live) {
        pp = &(*pp)->next;
    }
    if (*pp == live) {
        *pp = live->next;
    }
    if (ctx->queue_count != 0u) {
        ctx->queue_count--;
    }
    (void)aurora_bo_free(ctx->dev, live->ring);
    free(live);
    return AURORA_OK;
}

int aurora_queue_reset(aurora_queue *q) {
    aurora_clear_error();
    if (q == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null queue");
    }
    aurora_queue *live = live_queue(q);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "queue does not belong to a live context");
    }
    live->submitted = 0;
    live->completed = 0;
    live->last_fence = 0;
    live->ring_head = 0;
    live->ring_tail = 0;
    live->reset_count++;
    live->flags = AURORA_QUEUE_STATE_ENABLED;
    return AURORA_OK;
}

int aurora_queue_set_priority(aurora_queue *q, uint32_t priority) {
    aurora_clear_error();
    if (q == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null queue");
    }
    aurora_queue *live = live_queue(q);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "queue does not belong to a live context");
    }
    if (priority > 3u) {
        return aurora_set_error(AURORA_ERR_RANGE,
                                "queue priority %u exceeds 3", priority);
    }
    live->priority = priority;
    return AURORA_OK;
}

int aurora_queue_query(const aurora_queue *q, aurora_queue_state *out) {
    aurora_clear_error();
    if (q == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null queue or out pointer");
    }
    aurora_queue *live = live_queue(q);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "queue does not belong to a live context");
    }
    memset(out, 0, sizeof(*out));
    out->queue_id = live->id;
    out->priority = live->priority;
    out->ring_size = live->ring_size;
    out->flags = live->flags;
    out->reset_count = live->reset_count;
    out->submitted = live->submitted;
    out->completed = live->completed;
    out->last_fence = live->last_fence;
    out->ring_head = live->ring_head;
    out->ring_tail = live->ring_tail;
    return AURORA_OK;
}

static int latch_fault(aurora_context *ctx, uint64_t addr, const char *what) {
    ctx->faulted = true;
    ctx->fault_code = AURORA_CTX_FAULT_BAD_DESCRIPTOR;
    ctx->fault_addr = addr;
    return aurora_set_error(AURORA_ERR_FAULT,
                            "context %u fault 0x%x: %s 0x%llx is not mapped "
                            "in this context's VM",
                            ctx->id, AURORA_CTX_FAULT_BAD_DESCRIPTOR, what,
                            (unsigned long long)addr);
}

int aurora_queue_submit(aurora_queue *q, const aurora_queue_work *work,
                        aurora_fence_obj **out_fence) {
    aurora_clear_error();
    if (out_fence != NULL) {
        *out_fence = NULL;
    }
    if (q == NULL || work == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null queue or work item");
    }
    aurora_queue *live = live_queue(q);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "queue does not belong to a live context");
    }
    aurora_context *ctx = live->ctx;
    if (ctx->faulted) {
        return aurora_set_error(AURORA_ERR_BUSY,
                                "context %u is faulted (code 0x%x); call "
                                "aurora_context_reset() first",
                                ctx->id, ctx->fault_code);
    }
    if ((work->flags &
         ~(uint32_t)(AURORA_WORK_FENCE_AFTER | AURORA_WORK_IRQ_ON_COMPLETE)) !=
        0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "unknown work flags 0x%x", work->flags);
    }

    uint32_t need = AURORA_VM_READ;
    uint64_t size = 0;
    switch (work->opcode) {
    case AURORA_WORK_NOP:
    case AURORA_WORK_FENCE:
        if (work->payload != 0u) {
            return aurora_set_error(AURORA_ERR_INVAL,
                                    "opcode %u takes no payload",
                                    work->opcode);
        }
        break;
    case AURORA_WORK_DISPATCH:
        size = 64u;
        break;
    case AURORA_WORK_DRAW:
        size = 128u;
        break;
    case AURORA_WORK_TIMESTAMP:
        size = 8u;
        need = AURORA_VM_WRITE;
        break;
    default:
        return aurora_set_error(AURORA_ERR_INVAL,
                                "unknown queue opcode %u", work->opcode);
    }
    if (size != 0u) {
        if (work->payload >= AURORA_VM_VA_LIMIT ||
            size > AURORA_VM_VA_LIMIT - work->payload ||
            vm_resolve(ctx, work->payload, size, need) == NULL) {
            return latch_fault(ctx, work->payload,
                               work->opcode == AURORA_WORK_TIMESTAMP
                                   ? "timestamp address"
                                   : "descriptor address");
        }
    }

    aurora_fence_obj *fence = NULL;
    if (out_fence != NULL) {
        fence = calloc(1, sizeof(*fence));
        if (fence == NULL) {
            return aurora_set_error(AURORA_ERR_NOMEM,
                                    "cannot allocate fence handle");
        }
    }
    int rc = live->ctx->dev->ops->queue_submit(live, work);
    if (rc != AURORA_OK) {
        free(fence);
        return rc;
    }
    uint64_t seq = ++ctx->timeline_seq;
    ctx->completed_seq = seq;
    live->submitted++;
    live->completed++;
    live->last_fence = seq;
    if (fence != NULL) {
        fence->ctx = ctx;
        fence->seq = seq;
        fence->signaled = true;
        fence->next = ctx->fences;
        ctx->fences = fence;
        *out_fence = fence;
    }
    return AURORA_OK;
}

/* ------------------------------------------------------------------------- */
/* Fences and timeline                                                       */
/* ------------------------------------------------------------------------- */

static int check_fence_context(aurora_context *live,
                               const aurora_fence_obj *f) {
    if (f == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null fence");
    }
    if (f->ctx != live) {
        return aurora_set_error(
            AURORA_ERR_PERM,
            "fence belongs to context %u, not context %u",
            f->ctx != NULL ? f->ctx->id : 0u, live->id);
    }
    return AURORA_OK;
}

int aurora_fence_wait(aurora_context *ctx, const aurora_fence_obj *f,
                      uint64_t timeout_ns) {
    aurora_clear_error();
    if (ctx == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    int rc = check_fence_context(live, f);
    if (rc != AURORA_OK) {
        return rc;
    }
    if (f->signaled) {
        return AURORA_OK;
    }
    (void)timeout_ns;
    return aurora_set_error(AURORA_ERR_TIMEDOUT,
                            "fence %llu is not signaled",
                            (unsigned long long)f->seq);
}

int aurora_fence_query(aurora_context *ctx, const aurora_fence_obj *f,
                       aurora_fence_info *out) {
    aurora_clear_error();
    if (ctx == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context or out pointer");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    int rc = check_fence_context(live, f);
    if (rc != AURORA_OK) {
        return rc;
    }
    out->seq = f->seq;
    out->signaled = f->signaled ? 1u : 0u;
    out->context_id = live->id;
    return AURORA_OK;
}

int aurora_fence_destroy(aurora_fence_obj *f) {
    aurora_clear_error();
    if (f == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null fence");
    }
    aurora_context *ctx = f->ctx;
    if (ctx == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "fence has no context");
    }
    aurora_fence_obj **pp = &ctx->fences;
    while (*pp != NULL && *pp != f) {
        pp = &(*pp)->next;
    }
    if (*pp != f) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "fence does not belong to its context list");
    }
    *pp = f->next;
    free(f);
    return AURORA_OK;
}

int aurora_context_timeline(aurora_context *ctx, uint64_t *completed,
                            uint64_t *submitted) {
    aurora_clear_error();
    if (ctx == NULL || (completed == NULL && submitted == NULL)) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "null context or output pointers");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    if (completed != NULL) {
        *completed = live->completed_seq;
    }
    if (submitted != NULL) {
        *submitted = live->timeline_seq;
    }
    return AURORA_OK;
}

int aurora_context_timeline_wait(aurora_context *ctx, uint64_t seq,
                                 uint64_t timeout_ns) {
    aurora_clear_error();
    if (ctx == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null context");
    }
    aurora_context *live = live_context(ctx);
    if (live == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "context does not belong to a live device");
    }
    if (seq <= live->completed_seq) {
        return AURORA_OK;
    }
    (void)timeout_ns;
    return aurora_set_error(
        AURORA_ERR_TIMEDOUT,
        "sequence %llu is past the completed sequence %llu",
        (unsigned long long)seq, (unsigned long long)live->completed_seq);
}

/* ------------------------------------------------------------------------- */
/* Device shutdown                                                           */
/* ------------------------------------------------------------------------- */

void aurora_contexts_free_all(aurora_device *dev) {
    if (dev == NULL) {
        return;
    }
    while (dev->contexts != NULL) {
        aurora_context *ctx = dev->contexts;
        dev->contexts = ctx->next;

        aurora_fence_obj *f = ctx->fences;
        while (f != NULL) {
            aurora_fence_obj *next = f->next;
            free(f);
            f = next;
        }
        aurora_queue *q = ctx->queues;
        while (q != NULL) {
            aurora_queue *next = q->next;
            (void)aurora_bo_free(dev, q->ring);
            free(q);
            q = next;
        }
        struct aurora_vm_map *m = ctx->maps;
        while (m != NULL) {
            struct aurora_vm_map *next = m->next;
            free(m);
            m = next;
        }
        free(ctx);
    }
}
