/*
 * Aurora bounded userspace driver shim: ioctl validation, state machine and
 * deterministic mock transport.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _POSIX_C_SOURCE 200809L

#include "aurora_shim_internal.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define SHIM_MEM_BYTES ((size_t)AURORA_IOCTL_DEVICE_MEMORY_BYTES)

/* ------------------------------------------------------------------------- */
/* Common helpers                                                            */
/* ------------------------------------------------------------------------- */

static char *shim_strdup(const char *text) {
    if (text == NULL) {
        return NULL;
    }
    size_t n = strlen(text) + 1u;
    char *copy = malloc(n);
    if (copy != NULL) {
        memcpy(copy, text, n);
    }
    return copy;
}

static char *shim_join_path(const char *dir, const char *name) {
    size_t dl = strlen(dir);
    size_t nl = strlen(name);
    bool slash = dl > 0 && dir[dl - 1] == '/';
    char *p = malloc(dl + (slash ? 0u : 1u) + nl + 1u);
    if (p == NULL) {
        return NULL;
    }
    memcpy(p, dir, dl);
    if (!slash) {
        p[dl++] = '/';
    }
    memcpy(p + dl, name, nl + 1u);
    return p;
}

static int shim_mkdir_p(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return -EINVAL;
    }
    char *tmp = shim_strdup(path);
    if (tmp == NULL) {
        return -ENOMEM;
    }
    size_t len = strlen(tmp);
    while (len > 1u && tmp[len - 1u] == '/') {
        tmp[--len] = '\0';
    }
    for (char *p = tmp + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
                int e = errno;
                free(tmp);
                return -e;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
        int e = errno;
        free(tmp);
        return -e;
    }
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
        free(tmp);
        return -ENOTDIR;
    }
    free(tmp);
    return 0;
}

static char *shim_make_temp_dir(void) {
    const char *base = getenv("TMPDIR");
    if (base == NULL || base[0] == '\0') {
        base = "/tmp";
    }
    size_t n = strlen(base) + sizeof("/aurora-shim-XXXXXX");
    char *buf = malloc(n);
    if (buf == NULL) {
        return NULL;
    }
    snprintf(buf, n, "%s/aurora-shim-XXXXXX", base);
    if (mkdtemp(buf) == NULL) {
        free(buf);
        return NULL;
    }
    return buf;
}

void aurora_shim_touch(struct aurora_shim *s, uint64_t end) {
    if (end > s->mem_high) {
        s->mem_high = end;
    }
}

uint32_t aurora_shim_read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

uint64_t aurora_shim_read_u64(const uint8_t *p) {
    return (uint64_t)aurora_shim_read_u32(p) |
           ((uint64_t)aurora_shim_read_u32(p + 4) << 32);
}

void aurora_shim_write_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

void aurora_shim_write_u64(uint8_t *p, uint64_t v) {
    aurora_shim_write_u32(p, (uint32_t)(v & 0xffffffffu));
    aurora_shim_write_u32(p + 4, (uint32_t)(v >> 32));
}

int aurora_shim_set_error(struct aurora_shim *s, int code, const char *fmt, ...) {
    if (s != NULL) {
        s->last_error = code;
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(s->last_error_string, sizeof(s->last_error_string), fmt, ap);
        va_end(ap);
    }
    return code;
}

void aurora_shim_clear_error(struct aurora_shim *s) {
    if (s != NULL) {
        s->last_error = 0;
        s->last_error_string[0] = '\0';
    }
}

struct shim_context *aurora_shim_live_context(aurora_shim *s, uint32_t id) {
    if (s == NULL || id == 0u) {
        return NULL;
    }
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
        if (s->contexts[i].used && s->contexts[i].id == id) {
            return &s->contexts[i];
        }
    }
    return NULL;
}

struct shim_queue *aurora_shim_live_queue(aurora_shim *s, uint32_t ctx_id,
                                          uint32_t queue_id) {
    if (s == NULL || ctx_id == 0u || queue_id == 0u) {
        return NULL;
    }
    struct shim_context *ctx = aurora_shim_live_context(s, ctx_id);
    if (ctx == NULL || ctx->queue_id != queue_id) {
        return NULL;
    }
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
        if (s->queues[i].used && s->queues[i].id == queue_id &&
            s->queues[i].context_id == ctx_id) {
            return &s->queues[i];
        }
    }
    return NULL;
}

uint32_t aurora_shim_any_doorbell_armed(const aurora_shim *s) {
    if (s == NULL) {
        return 0u;
    }
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
        const struct shim_queue *q = &s->queues[i];
        if (q->used && (q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) &&
            q->doorbell_armed) {
            return 1u;
        }
    }
    return 0u;
}

uint32_t aurora_shim_msi_status(const aurora_shim *s) {
    if (s == NULL) {
        return 0u;
    }
    const struct shim_msi *m = &s->msi;
    uint32_t pending = m->pending & 3u;
    uint32_t eligible = pending & (~m->mask & 3u);
    uint32_t status = 0u;
    if (m->enable_doorbell) {
        status |= 1u << 0;
    }
    if (m->enable_msi) {
        status |= 1u << 1;
    }
    if (aurora_shim_any_doorbell_armed(s)) {
        status |= 1u << 2;
    }
    if (pending != 0u) {
        status |= 1u << 3;
    }
    if (m->enable_msi && eligible != 0u) {
        status |= 1u << 4;
    }
    if (m->fault_latched) {
        status |= 1u << 6;
    }
    if (eligible != 0u) {
        status |= 1u << 7;
    }
    return status;
}

/* ------------------------------------------------------------------------- */
/* Mock transport                                                            */
/* ------------------------------------------------------------------------- */

static uint64_t mock_tag(const aurora_shim *s) {
    /* Deterministic marker for tests that need to distinguish a mock run. */
    return s != NULL ? (uint64_t)(uintptr_t)s : 0u;
}

static int mock_query_version(aurora_shim *s, struct aurora_ioctl_version *out) {
    (void)s;
    out->device_version = 0x00010000u;
    return AURORA_IOCTL_OK;
}

static int mock_ctx_reset(aurora_shim *s, struct shim_context *ctx) {
    (void)s;
    ctx->faulted = false;
    ctx->fault_code = 0u;
    ctx->fault_addr = 0u;
    ctx->timeline_seq = 0u;
    ctx->completed_seq = 0u;
    return AURORA_IOCTL_OK;
}

static int mock_queue_arm(aurora_shim *s, struct shim_queue *q) {
    if (q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) {
        q->doorbell_armed = true;
        q->generation = 1u;
        s->msi.enable_doorbell = 1u;
    } else {
        q->doorbell_armed = false;
        q->generation = 0u;
    }
    return AURORA_IOCTL_OK;
}

static int mock_queue_reset(aurora_shim *s, struct shim_queue *q) {
    (void)s;
    (void)q;
    return AURORA_IOCTL_OK;
}

static int mock_doorbell_arm(aurora_shim *s, struct shim_queue *q,
                             uint32_t new_generation) {
    (void)s;
    if ((q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) == 0u) {
        return AURORA_IOCTL_ERR_NOSYS;
    }
    q->generation = new_generation;
    q->doorbell_armed = true;
    return AURORA_IOCTL_OK;
}

static bool valid_dispatch_desc(const uint8_t *mem, uint64_t payload) {
    const uint8_t *d = mem + payload;
    uint64_t code = aurora_shim_read_u64(d + 0x00);
    uint64_t cconst = aurora_shim_read_u64(d + 0x10);
    uint32_t grid[3];
    uint32_t block[3];
    if ((code >> 32) != 0u || cconst >= AURORA_IOCTL_RING_ADDRESS_LIMIT) {
        return false;
    }
    if (aurora_shim_read_u32(d + 0x3cu) != 0u) {
        return false;
    }
    for (unsigned i = 0; i < 3; i++) {
        grid[i] = aurora_shim_read_u32(d + 0x20u + 4u * i);
        block[i] = aurora_shim_read_u32(d + 0x2cu + 4u * i);
        if (grid[i] < 1u || grid[i] > 65535u) {
            return false;
        }
        if (block[i] < 1u || block[i] > 128u) {
            return false;
        }
    }
    uint64_t total_grid = (uint64_t)grid[0] * grid[1] * grid[2];
    uint64_t total_block = (uint64_t)block[0] * block[1] * block[2];
    if (total_grid == 0u || total_grid > 0xffffffffull ||
        total_block == 0u || total_block > 128u) {
        return false;
    }
    return true;
}

static bool valid_draw_desc(const uint8_t *mem, uint64_t payload) {
    const uint8_t *d = mem + payload;
    uint64_t vs_code = aurora_shim_read_u64(d + 0x00);
    uint64_t vs_const = aurora_shim_read_u64(d + 0x08);
    uint64_t fs_code = aurora_shim_read_u64(d + 0x58);
    uint64_t fs_const = aurora_shim_read_u64(d + 0x60);
    uint64_t vertex_base = aurora_shim_read_u64(d + 0x30);
    uint64_t frag_base = aurora_shim_read_u64(d + 0x38);
    uint64_t fb_base = aurora_shim_read_u64(d + 0x40);
    uint64_t depth_base = aurora_shim_read_u64(d + 0x48);
    uint64_t count_addr = aurora_shim_read_u64(d + 0x50);
    uint32_t flags = aurora_shim_read_u32(d + 0x6c);
    uint32_t w = aurora_shim_read_u32(d + 0x70);
    uint32_t h = aurora_shim_read_u32(d + 0x74);
    if ((vs_code >> 32) != 0u || (fs_code >> 32) != 0u) {
        return false;
    }
    if (vs_const >= AURORA_IOCTL_RING_ADDRESS_LIMIT ||
        fs_const >= AURORA_IOCTL_RING_ADDRESS_LIMIT ||
        vertex_base >= AURORA_IOCTL_RING_ADDRESS_LIMIT ||
        frag_base >= AURORA_IOCTL_RING_ADDRESS_LIMIT ||
        fb_base >= AURORA_IOCTL_RING_ADDRESS_LIMIT ||
        depth_base >= AURORA_IOCTL_RING_ADDRESS_LIMIT ||
        count_addr >= AURORA_IOCTL_RING_ADDRESS_LIMIT) {
        return false;
    }
    if ((vertex_base & 0x3fu) != 0u || (frag_base & 0x3fu) != 0u ||
        (fb_base & 3u) != 0u || (count_addr & 7u) != 0u) {
        return false;
    }
    if ((flags & 1u) != 0u && (depth_base & 3u) != 0u) {
        return false;
    }
    uint32_t grid[3];
    uint32_t block[3];
    for (unsigned i = 0; i < 3; i++) {
        grid[i] = aurora_shim_read_u32(d + 0x10u + 4u * i);
        block[i] = aurora_shim_read_u32(d + 0x1cu + 4u * i);
        if (grid[i] < 1u || grid[i] > 65535u ||
            block[i] < 1u || block[i] > 128u) {
            return false;
        }
    }
    uint64_t total_grid = (uint64_t)grid[0] * grid[1] * grid[2];
    uint64_t total_block = (uint64_t)block[0] * block[1] * block[2];
    if (total_grid == 0u || total_grid > 0xffffffffull ||
        total_block == 0u || total_block > 128u) {
        return false;
    }
    if (w == 0u || w > 4096u || h == 0u || h > 4096u) {
        return false;
    }
    return true;
}

static void mock_msi_deliver_if_ready(aurora_shim *s,
                                      struct shim_submit_result *res,
                                      uint32_t source_bits) {
    struct shim_msi *m = &s->msi;
    if (!m->configured || !m->enable_msi) {
        return;
    }
    uint32_t ready = source_bits & (~m->mask & 3u);
    if (ready == 0u) {
        return;
    }
    /* One vector: deliver one 4-byte write per pending episode in priority
     * order bit0 then bit1, matching ProtectedDoorbell. */
    uint32_t bit = (ready & AURORA_IOCTL_MSI_SRC_DOORBELL) != 0u
                       ? AURORA_IOCTL_MSI_SRC_DOORBELL
                       : AURORA_IOCTL_MSI_SRC_FAULT;
    if ((m->address & 3u) == 0u && m->address != 0u &&
        m->address < AURORA_IOCTL_MSI_ADDRESS_LIMIT &&
        m->address + 4u <= (uint64_t)SHIM_MEM_BYTES) {
        aurora_shim_write_u32(s->mem + m->address, m->data);
        aurora_shim_touch(s, m->address + 4u);
        if (res != NULL) {
            res->msi_delivered_delta += 1u;
        }
        (void)bit;
    }
}

static int mock_queue_submit(aurora_shim *s, struct shim_queue *q,
                             const uint8_t cmd[16], uint32_t new_tail,
                             uint64_t seq, bool fence_requested,
                             struct shim_submit_result *out) {
    memset(out, 0, sizeof(*out));
    out->cp_head = q->ring_head;
    out->cp_status = 1u << 2; /* enabled */
    uint32_t opcode = aurora_shim_read_u32(cmd);
    uint32_t size = (uint32_t)cmd[6] | ((uint32_t)cmd[7] << 8);
    uint64_t payload = (uint64_t)aurora_shim_read_u32(cmd + 8) |
                       ((uint64_t)aurora_shim_read_u32(cmd + 12) << 32);

    uint32_t fault_code = 0u;
    uint64_t fault_addr = 0u;
    if (size != 0u && payload < AURORA_IOCTL_DEVICE_MEMORY_BYTES &&
        size <= AURORA_IOCTL_DEVICE_MEMORY_BYTES - payload) {
        if (opcode == AURORA_IOCTL_WORK_DISPATCH &&
            (!valid_dispatch_desc(s->mem, payload) ||
             aurora_shim_read_u64(s->mem + payload) >=
                 AURORA_IOCTL_DEVICE_MEMORY_BYTES)) {
            /* The mock transport does not execute AISA; a code address
             * outside the flat 256 MiB image is its deterministic stand-in
             * for a hardware launch fault. */
            fault_code = 0x41u;
            fault_addr = payload;
        } else if (opcode == AURORA_IOCTL_WORK_DRAW &&
                   !valid_draw_desc(s->mem, payload)) {
            fault_code = 0x41u;
            fault_addr = payload;
        }
    } else if (size != 0u) {
        fault_code = 0x41u;
        fault_addr = payload;
    }

    if (fault_code == 0u && (q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL)) {
        uint32_t tail = new_tail & (q->ring_size - 1u);
        if (!s->msi.enable_doorbell) {
            out->doorbell_faults_delta = 1u;
            out->doorbell_last_fault = AURORA_IOCTL_A2H_FAULT_DOORBELL_DISABLED;
            out->doorbell_last_reason = AURORA_IOCTL_DB_REASON_DISABLED;
            out->doorbell_fault_addr = q->ring_base;
            out->doorbell_fault_data =
                (tail << 16) | ((q->owner & 0xffu) << 8) |
                ((q->generation & 0xfu) << 4) | (q->doorbell_slot & 0xfu);
            out->msi_pending_new |= AURORA_IOCTL_MSI_SRC_FAULT;
            mock_msi_deliver_if_ready(s, out, AURORA_IOCTL_MSI_SRC_FAULT);
        } else if (!q->doorbell_armed) {
            out->doorbell_faults_delta = 1u;
            out->doorbell_last_fault = AURORA_IOCTL_A2H_FAULT_NOT_ARMED;
            out->doorbell_last_reason = AURORA_IOCTL_DB_REASON_NOT_ARMED;
            out->doorbell_fault_addr = q->ring_base;
        } else if (q->generation == 0u) {
            out->doorbell_faults_delta = 1u;
            out->doorbell_last_fault = AURORA_IOCTL_A2H_FAULT_NOT_ARMED;
            out->doorbell_last_reason = AURORA_IOCTL_DB_REASON_NOT_ARMED;
            out->doorbell_fault_addr = q->ring_base;
        } else if ((tail & 0xfu) != 0u || tail >= q->ring_size) {
            out->doorbell_faults_delta = 1u;
            out->doorbell_last_fault = AURORA_IOCTL_A2H_FAULT_BAD_TAIL;
            out->doorbell_last_reason = AURORA_IOCTL_DB_REASON_BAD_TAIL;
            out->doorbell_fault_addr = q->ring_base;
            out->doorbell_fault_data =
                (tail << 16) | ((q->owner & 0xffu) << 8) |
                ((q->generation & 0xfu) << 4) | (q->doorbell_slot & 0xfu);
            out->msi_pending_new |= AURORA_IOCTL_MSI_SRC_FAULT;
            mock_msi_deliver_if_ready(s, out, AURORA_IOCTL_MSI_SRC_FAULT);
        } else {
            out->doorbell_accepted_delta = 1u;
            out->doorbell_last_reason = AURORA_IOCTL_DB_REASON_ACCEPTED;
            out->msi_pending_new |= AURORA_IOCTL_MSI_SRC_DOORBELL;
            mock_msi_deliver_if_ready(s, out, AURORA_IOCTL_MSI_SRC_DOORBELL);
        }
        out->doorbell_q_state = (q->doorbell_armed ? 1u : 0u) |
                                ((q->engine & 3u) << 2) |
                                (((uint32_t)q->generation & 0xfu) << 4) |
                                ((out->doorbell_last_reason & 0xffu) << 8) |
                                ((tail & 0xffffu) << 16);
    }

    if (fault_code != 0u) {
        out->cp_fault_code = fault_code;
        out->cp_fault_addr = fault_addr;
        out->cp_status |= 1u << 1 | 1u << 3; /* fault + pending */
        return AURORA_IOCTL_ERR_FAULT;
    }
    out->cp_head = new_tail;
    if (fence_requested) {
        out->fence_ack = seq;
        out->fence_ack_valid = true;
    }
    (void)mock_tag(s);
    return AURORA_IOCTL_OK;
}

static int mock_doorbell_ring(aurora_shim *s, struct shim_queue *q,
                              uint32_t generation, uint32_t owner, uint32_t tail,
                              struct shim_doorbell_result *out) {
    memset(out, 0, sizeof(*out));
    if ((q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) == 0u) {
        return AURORA_IOCTL_ERR_NOSYS;
    }
    uint32_t raw = ((tail & 0xffffu) << 16) | ((owner & 0xffu) << 8) |
                   ((generation & 0xfu) << 4) | (q->doorbell_slot & 0xfu);
    uint32_t code = 0u;
    uint32_t reason = 0u;
    if (!s->msi.enable_doorbell) {
        code = AURORA_IOCTL_A2H_FAULT_DOORBELL_DISABLED;
        reason = AURORA_IOCTL_DB_REASON_DISABLED;
    } else if (!q->doorbell_armed) {
        code = AURORA_IOCTL_A2H_FAULT_NOT_ARMED;
        reason = AURORA_IOCTL_DB_REASON_NOT_ARMED;
    } else if ((generation & 0xfu) != (q->generation & 0xfu) ||
               generation > 15u) {
        code = AURORA_IOCTL_A2H_FAULT_STALE_GENERATION;
        reason = AURORA_IOCTL_DB_REASON_STALE_GENERATION;
    } else if ((owner & 0xffu) != (q->owner & 0xffu)) {
        code = AURORA_IOCTL_A2H_FAULT_OWNER_MISMATCH;
        reason = AURORA_IOCTL_DB_REASON_OWNER_MISMATCH;
    } else if ((tail & 0xfu) != 0u || tail >= q->ring_size) {
        code = AURORA_IOCTL_A2H_FAULT_BAD_TAIL;
        reason = AURORA_IOCTL_DB_REASON_BAD_TAIL;
    }
    out->q_state = ((uint32_t)q->doorbell_armed) |
                   ((q->engine & 3u) << 2) |
                   (((uint32_t)q->generation & 0xfu) << 4) |
                   ((reason & 0xffu) << 8) | ((tail & 0xffffu) << 16);
    if (code != 0u) {
        out->accepted = 0u;
        out->last_reason = reason;
        out->fault_code = code;
        out->fault_source = 0u;
        out->fault_addr = q->ring_base;
        out->fault_data = raw;
        out->faults_delta = 1u;
        out->msi_pending_new |= AURORA_IOCTL_MSI_SRC_FAULT;
        struct shim_submit_result tmp;
        memset(&tmp, 0, sizeof(tmp));
        mock_msi_deliver_if_ready(s, &tmp, AURORA_IOCTL_MSI_SRC_FAULT);
        out->msi_delivered_delta = tmp.msi_delivered_delta;
        return AURORA_IOCTL_ERR_FAULT;
    }
    out->accepted = 1u;
    out->last_reason = AURORA_IOCTL_DB_REASON_ACCEPTED;
    out->msi_pending_new |= AURORA_IOCTL_MSI_SRC_DOORBELL;
    struct shim_submit_result tmp;
    memset(&tmp, 0, sizeof(tmp));
    mock_msi_deliver_if_ready(s, &tmp, AURORA_IOCTL_MSI_SRC_DOORBELL);
    out->msi_delivered_delta = tmp.msi_delivered_delta;
    return AURORA_IOCTL_OK;
}

static int mock_msi_config(aurora_shim *s, struct shim_msi_result *out) {
    memset(out, 0, sizeof(*out));
    const struct shim_msi *m = &s->msi;
    if (m->enable_msi && (m->address == 0u || (m->address & 3u) != 0u ||
                          m->address >= AURORA_IOCTL_MSI_ADDRESS_LIMIT ||
                          (m->address >> 32) != 0u)) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    return AURORA_IOCTL_OK;
}

static int mock_msi_ack(aurora_shim *s, uint32_t mask,
                        struct shim_msi_result *out) {
    (void)s;
    (void)mask;
    memset(out, 0, sizeof(*out));
    return AURORA_IOCTL_OK;
}

static const struct shim_backend_ops mock_ops = {
    .name = "mock",
    .query_version = mock_query_version,
    .ctx_reset = mock_ctx_reset,
    .queue_arm = mock_queue_arm,
    .queue_reset = mock_queue_reset,
    .doorbell_arm = mock_doorbell_arm,
    .queue_submit = mock_queue_submit,
    .doorbell_ring = mock_doorbell_ring,
    .msi_config = mock_msi_config,
    .msi_ack = mock_msi_ack,
};

int aurora_shim_backend_mock_open(aurora_shim *s, const char *sim_path,
                                  const char *workdir) {
    (void)sim_path;
    (void)workdir;
    s->ops = &mock_ops;
    s->backend_data = NULL;
    return AURORA_IOCTL_OK;
}

void aurora_shim_backend_mock_close(aurora_shim *s) {
    (void)s;
}

const struct shim_backend_ops *aurora_shim_backend_mock(void) {
    return &mock_ops;
}

/* ------------------------------------------------------------------------- */
/* Open/close and public helpers                                             */
/* ------------------------------------------------------------------------- */

aurora_shim *aurora_shim_open(const char *sim_path, const char *workdir) {
    aurora_shim *s = calloc(1, sizeof(*s));
    if (s == NULL) {
        return NULL;
    }
    s->mem = calloc(1, SHIM_MEM_BYTES);
    if (s->mem == NULL) {
        free(s);
        return NULL;
    }
    s->msi.mask = 3u; /* A2H reset mask: both sources masked */
    bool mock = sim_path == NULL || sim_path[0] == '\0' ||
                strcmp(sim_path, "mock") == 0;
    int rc;
    if (mock) {
        rc = aurora_shim_backend_mock_open(s, sim_path, workdir);
    } else {
        if (workdir != NULL && workdir[0] != '\0') {
            int drc = shim_mkdir_p(workdir);
            if (drc != 0) {
                aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                      "cannot create workdir '%s': %s", workdir,
                                      strerror(-drc));
                free(s->mem);
                free(s);
                return NULL;
            }
            s->workdir = shim_strdup(workdir);
            s->workdir_owned = false;
        } else {
            s->workdir = shim_make_temp_dir();
            s->workdir_owned = true;
        }
        if (s->workdir == NULL) {
            aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                  "cannot create shim workdir");
            free(s->mem);
            free(s);
            return NULL;
        }
        rc = aurora_shim_backend_sim_open(s, sim_path, s->workdir);
    }
    if (rc != AURORA_IOCTL_OK) {
        if (s->workdir_owned && s->workdir != NULL) {
            rmdir(s->workdir);
        }
        free(s->workdir);
        free(s->mem);
        free(s);
        return NULL;
    }
    return s;
}

int aurora_shim_close(aurora_shim *s) {
    if (s == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    if (s->ops != NULL && s->ops == aurora_shim_backend_sim()) {
        aurora_shim_backend_sim_close(s);
    } else if (s->ops == aurora_shim_backend_mock()) {
        aurora_shim_backend_mock_close(s);
    }
    if (s->workdir_owned && s->workdir != NULL) {
        const char *names[] = {"image.bin", "script.sim", "device.bin",
                               "sim.log"};
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
            char *path = shim_join_path(s->workdir, names[i]);
            if (path != NULL) {
                (void)unlink(path);
                free(path);
            }
        }
        (void)rmdir(s->workdir);
    }
    free(s->workdir);
    free(s->mem);
    free(s);
    return AURORA_IOCTL_OK;
}

const char *aurora_shim_backend_name(const aurora_shim *s) {
    if (s == NULL || s->ops == NULL) {
        return NULL;
    }
    return s->ops->name;
}

int aurora_shim_last_error(const aurora_shim *s) {
    return s != NULL ? s->last_error : AURORA_IOCTL_ERR_INVAL;
}

const char *aurora_shim_last_error_string(const aurora_shim *s) {
    if (s == NULL) {
        return "invalid shim handle";
    }
    return s->last_error_string;
}

const char *aurora_shim_strerror(int status) {
    switch (status) {
    case AURORA_IOCTL_OK: return "success";
    case AURORA_IOCTL_ERR_PERM: return "operation not permitted";
    case AURORA_IOCTL_ERR_NOENT: return "no such object";
    case AURORA_IOCTL_ERR_IO: return "device I/O error";
    case AURORA_IOCTL_ERR_NOMEM: return "out of resources";
    case AURORA_IOCTL_ERR_FAULT: return "device fault";
    case AURORA_IOCTL_ERR_BUSY: return "resource busy";
    case AURORA_IOCTL_ERR_NODEV: return "device backend unavailable";
    case AURORA_IOCTL_ERR_INVAL: return "invalid argument";
    case AURORA_IOCTL_ERR_RANGE: return "value out of range";
    case AURORA_IOCTL_ERR_NOSYS: return "unsupported operation";
    case AURORA_IOCTL_ERR_PROTO: return "ABI or protocol mismatch";
    case AURORA_IOCTL_ERR_TIMEDOUT: return "timed out";
    default: return "unknown error";
    }
}

/* ------------------------------------------------------------------------- */
/* Ioctl header and request validation                                       */
/* ------------------------------------------------------------------------- */

static int check_hdr(aurora_shim *s, const struct aurora_ioctl_hdr *h,
                     size_t expect_size, uint32_t allowed_flags,
                     uint32_t unsupported_flags) {
    if (h->abi_version != AURORA_IOCTL_ABI_VERSION) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "unsupported ioctl ABI version %u (expected %u)", h->abi_version,
            AURORA_IOCTL_ABI_VERSION);
    }
    if (h->size != (uint32_t)expect_size) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "ioctl structure size %u does not match ABI size %zu", h->size,
            expect_size);
    }
    if (h->reserved != 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_INVAL,
            "ioctl header reserved field must be zero (0x%x)", h->reserved);
    }
    if ((h->flags & unsupported_flags) != 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_NOSYS,
            "ioctl flags 0x%x request a recognized but unsupported form",
            h->flags);
    }
    if ((h->flags & ~allowed_flags) != 0u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_INVAL,
                                     "unknown ioctl flags 0x%x", h->flags);
    }
    return AURORA_IOCTL_OK;
}

static int check_reserved(aurora_shim *s, const uint32_t *fields, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (fields[i] != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "request reserved word %zu must be zero (0x%x)", i, fields[i]);
        }
    }
    return AURORA_IOCTL_OK;
}

static bool mem_range_ok(uint64_t addr, uint64_t len) {
    return addr <= (uint64_t)SHIM_MEM_BYTES &&
           len <= (uint64_t)SHIM_MEM_BYTES - addr;
}

static bool ring_ranges_overlap(uint64_t a_base, uint64_t a_size,
                                uint64_t b_base, uint64_t b_size) {
    uint64_t a_end = a_base + a_size;
    uint64_t b_end = b_base + b_size;
    return a_base < b_end && b_base < a_end;
}

static int alloc_doorbell_slot(aurora_shim *s, uint32_t *out) {
    bool used[AURORA_IOCTL_MAX_DOORBELL_SLOTS];
    memset(used, 0, sizeof(used));
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
        if (s->queues[i].used &&
            s->queues[i].doorbell_slot < AURORA_IOCTL_MAX_DOORBELL_SLOTS) {
            used[s->queues[i].doorbell_slot] = true;
        }
    }
    for (uint32_t slot = 0; slot < AURORA_IOCTL_MAX_DOORBELL_SLOTS; slot++) {
        if (!used[slot]) {
            *out = slot;
            return AURORA_IOCTL_OK;
        }
    }
    return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                 "no free ProtectedDoorbell queue slot");
}

static bool asid_in_use(const aurora_shim *s, uint32_t asid) {
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
        if (s->contexts[i].used && s->contexts[i].asid == asid) {
            return true;
        }
    }
    return false;
}

static int allocate_asid(aurora_shim *s, uint32_t requested, uint32_t *out) {
    if (requested != 0u) {
        if (requested > 255u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "ASID %u exceeds the 8-bit ABI range", requested);
        }
        if (asid_in_use(s, requested)) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_BUSY,
                                         "ASID %u is already assigned",
                                         requested);
        }
        *out = requested;
        return AURORA_IOCTL_OK;
    }
    for (uint32_t candidate = s->next_asid == 0u ? 1u : s->next_asid;
         candidate <= 255u; candidate++) {
        if (!asid_in_use(s, candidate)) {
            *out = candidate;
            s->next_asid = candidate == 255u ? 1u : candidate + 1u;
            return AURORA_IOCTL_OK;
        }
    }
    for (uint32_t candidate = 1u; candidate < 255u; candidate++) {
        if (!asid_in_use(s, candidate)) {
            *out = candidate;
            s->next_asid = candidate + 1u;
            return AURORA_IOCTL_OK;
        }
    }
    return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                 "no free 8-bit ASID");
}

static int find_free_context_slot(aurora_shim *s) {
    for (int i = 0; i < (int)AURORA_IOCTL_MAX_CONTEXTS; i++) {
        if (!s->contexts[i].used) {
            return i;
        }
    }
    return -1;
}

static int find_free_queue_slot(aurora_shim *s) {
    for (int i = 0; i < (int)AURORA_IOCTL_MAX_CONTEXTS; i++) {
        if (!s->queues[i].used) {
            return i;
        }
    }
    return -1;
}

static int find_free_hw_context(aurora_shim *s) {
    for (uint32_t slot = 0; slot < AURORA_IOCTL_MAX_CONTEXTS; slot++) {
        bool used = false;
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
            if (s->contexts[i].used && s->contexts[i].hw_context == slot) {
                used = true;
                break;
            }
        }
        if (!used) {
            return (int)slot;
        }
    }
    return -1;
}

static uint32_t next_nonzero_id(uint32_t *next) {
    (*next)++;
    if (*next == 0u) {
        *next = 1u;
    }
    return *next;
}

/* ------------------------------------------------------------------------- */
/* Ioctl dispatch                                                            */
/* ------------------------------------------------------------------------- */

int aurora_shim_ioctl(aurora_shim *s, uint32_t request, void *arg) {
    if (s == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    aurora_shim_clear_error(s);
    if (arg == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_INVAL,
                                     "null ioctl argument");
    }
    if (AURORA_IOC_TYPE(request) != AURORA_IOCTL_MAGIC) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOSYS,
                                     "unknown ioctl request 0x%x", request);
    }
    struct aurora_ioctl_hdr *hdr = (struct aurora_ioctl_hdr *)arg;
    switch (request) {
    case AURORA_IOCTL_GET_VERSION: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_version), 0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_version *req =
            (struct aurora_ioctl_version *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        memset((uint8_t *)req + sizeof(req->hdr), 0,
               sizeof(*req) - sizeof(req->hdr));
        rc = s->ops->query_version(s, req);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        req->kernel_abi_version = AURORA_IOCTL_ABI_VERSION;
        req->driver_version = 0x00010000u;
        req->capability_flags =
            AURORA_IOCTL_CAP_CONTEXTS | AURORA_IOCTL_CAP_QUEUE_RING |
            AURORA_IOCTL_CAP_LEGACY_COMMAND_RING |
            AURORA_IOCTL_CAP_FENCE_TIMELINE |
            AURORA_IOCTL_CAP_PROTECTED_DOORBELL |
            AURORA_IOCTL_CAP_MSI_SINGLE | AURORA_IOCTL_CAP_MCU_MAILBOX_ABI;
        req->max_contexts = AURORA_IOCTL_MAX_CONTEXTS;
        req->max_queues_per_context = AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT;
        req->max_ring_bytes = AURORA_IOCTL_MAX_RING_BYTES;
        req->max_msi_vectors = AURORA_IOCTL_MAX_MSI_VECTORS;
        req->max_doorbell_slots = AURORA_IOCTL_MAX_DOORBELL_SLOTS;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_CTX_CREATE: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_ctx_create), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_ctx_create *req =
            (struct aurora_ioctl_ctx_create *)arg;
        if ((rc = check_reserved(s, req->reserved, 4u)) != AURORA_IOCTL_OK) return rc;
        int slot = find_free_context_slot(s);
        if (slot < 0) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOMEM,
                "context table full (max %u)", AURORA_IOCTL_MAX_CONTEXTS);
        }
        int hw = find_free_hw_context(s);
        if (hw < 0) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOMEM,
                "no free CP hardware context (max %u)",
                AURORA_IOCTL_MAX_CONTEXTS);
        }
        uint32_t asid = 0u;
        rc = allocate_asid(s, req->requested_asid, &asid);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_context *ctx = &s->contexts[slot];
        memset(ctx, 0, sizeof(*ctx));
        ctx->used = true;
        ctx->id = next_nonzero_id(&s->next_context_id);
        ctx->hw_context = (uint32_t)hw;
        ctx->asid = asid;
        req->context_id = ctx->id;
        req->hw_context = ctx->hw_context;
        req->asid = asid;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_CTX_DESTROY: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_ctx_destroy), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_ctx_destroy *req =
            (struct aurora_ioctl_ctx_destroy *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        struct shim_context *ctx = aurora_shim_live_context(s, req->context_id);
        if (ctx == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown context %u",
                                         req->context_id);
        }
        if (ctx->queue_id != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "context %u still owns queue %u; destroy it first",
                ctx->id, ctx->queue_id);
        }
        memset(ctx, 0, sizeof(*ctx));
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_CTX_QUERY: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_ctx_query), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_ctx_query *req =
            (struct aurora_ioctl_ctx_query *)arg;
        if ((rc = check_reserved(s, &req->reserved0, 1u)) != AURORA_IOCTL_OK) return rc;
        struct shim_context *ctx = aurora_shim_live_context(s, req->context_id);
        if (ctx == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown context %u",
                                         req->context_id);
        }
        req->hw_context = ctx->hw_context;
        req->asid = ctx->asid;
        req->state_flags = ctx->faulted ? AURORA_IOCTL_CTX_F_FAULTED : 0u;
        req->queue_count = ctx->queue_id != 0u ? 1u : 0u;
        req->fault_code = ctx->fault_code;
        req->reset_count = ctx->reset_count;
        req->fault_addr = ctx->fault_addr;
        req->last_fence = ctx->timeline_seq;
        req->completed_fence = ctx->completed_seq;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_CTX_RESET: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_ctx_reset), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_ctx_reset *req =
            (struct aurora_ioctl_ctx_reset *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        struct shim_context *ctx = aurora_shim_live_context(s, req->context_id);
        if (ctx == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown context %u",
                                         req->context_id);
        }
        rc = s->ops->ctx_reset(s, ctx);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        ctx->faulted = false;
        ctx->fault_code = 0u;
        ctx->fault_addr = 0u;
        ctx->timeline_seq = 0u;
        ctx->completed_seq = 0u;
        ctx->reset_count++;
        if (ctx->queue_id != 0u) {
            struct shim_queue *q =
                aurora_shim_live_queue(s, ctx->id, ctx->queue_id);
            if (q != NULL) {
                q->ring_head = 0u;
                q->ring_tail = 0u;
                q->submitted = 0u;
                q->completed = 0u;
                q->last_fence = 0u;
                q->faulted = false;
                q->reset_count++;
            }
        }
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_QUEUE_CREATE: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_queue_create),
                           AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                           AURORA_IOCTL_QUEUE_F_PACKET_RING);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_queue_create *req =
            (struct aurora_ioctl_queue_create *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        struct shim_context *ctx = aurora_shim_live_context(s, req->context_id);
        if (ctx == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown context %u",
                                         req->context_id);
        }
        if (ctx->queue_id != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "context %u already owns queue %u (bounded slice: one queue "
                "per context)",
                ctx->id, ctx->queue_id);
        }
        if (req->ring_size < AURORA_IOCTL_MIN_RING_BYTES ||
            (req->ring_size & (req->ring_size - 1u)) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "ring_size %u is not a power of two >= %u", req->ring_size,
                AURORA_IOCTL_MIN_RING_BYTES);
        }
        if (req->ring_size > AURORA_IOCTL_MAX_RING_BYTES) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "ring_size %u exceeds bounded maximum %u", req->ring_size,
                AURORA_IOCTL_MAX_RING_BYTES);
        }
        if (req->ring_base == 0u || (req->ring_base & 0x3fu) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "ring_base 0x%llx must be nonzero and 64-byte aligned",
                (unsigned long long)req->ring_base);
        }
        if (req->ring_base >= AURORA_IOCTL_RING_ADDRESS_LIMIT ||
            req->ring_size > AURORA_IOCTL_RING_ADDRESS_LIMIT - req->ring_base) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "ring [0x%llx,+0x%x) exceeds the 40-bit device address range",
                (unsigned long long)req->ring_base, req->ring_size);
        }
        if (!mem_range_ok(req->ring_base, req->ring_size)) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "ring [0x%llx,+0x%x) exceeds the 256 MiB device image",
                (unsigned long long)req->ring_base, req->ring_size);
        }
        if (req->priority > 3u) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                         "priority %u exceeds 3",
                                         req->priority);
        }
        if (req->engine > 2u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "engine class %u is reserved (valid: 0 shared, 1 graphics, "
                "2 compute)",
                req->engine);
        }
        if (req->owner > 255u) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                         "owner 0x%x exceeds the 8-bit field",
                                         req->owner);
        }
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
            const struct shim_queue *other = &s->queues[i];
            if (other->used &&
                ring_ranges_overlap(req->ring_base, req->ring_size,
                                    other->ring_base, other->ring_size)) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_BUSY,
                    "ring [0x%llx,+0x%x) overlaps live queue %u",
                    (unsigned long long)req->ring_base, req->ring_size,
                    other->id);
            }
        }
        int qslot = find_free_queue_slot(s);
        if (qslot < 0) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                         "queue table full");
        }
        uint32_t db_slot = 0u;
        rc = alloc_doorbell_slot(s, &db_slot);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_queue q;
        memset(&q, 0, sizeof(q));
        q.used = true;
        q.id = next_nonzero_id(&s->next_queue_id);
        q.context_id = ctx->id;
        q.hw_context = ctx->hw_context;
        q.ring_base = req->ring_base;
        q.ring_size = req->ring_size;
        q.priority = req->priority;
        q.engine = req->engine;
        q.flags = req->hdr.flags;
        uint32_t owner = req->owner;
        if (owner == 0u) {
            owner = ((q.id * 37u) % 255u) + 1u;
        }
        q.owner = owner;
        q.doorbell_slot = db_slot;
        q.generation =
            (q.flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) ? 1u : 0u;
        q.doorbell_armed =
            (q.flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) != 0u;
        /* Zero the ring window so stale bytes cannot be mistaken for work. */
        memset(s->mem + req->ring_base, 0, req->ring_size);
        aurora_shim_touch(s, req->ring_base + req->ring_size);
        rc = s->ops->queue_arm(s, &q);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        if (q.flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) {
            s->msi.enable_doorbell = 1u;
        }
        s->queues[qslot] = q;
        ctx->queue_id = q.id;
        req->queue_id = q.id;
        req->doorbell_slot = q.doorbell_slot;
        req->generation = q.generation;
        req->owner = q.owner;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_QUEUE_DESTROY: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_queue_destroy),
                           0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_queue_destroy *req =
            (struct aurora_ioctl_queue_destroy *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        struct shim_queue *q =
            aurora_shim_live_queue(s, req->context_id, req->queue_id);
        if (q == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown queue %u in context %u",
                                         req->queue_id, req->context_id);
        }
        struct shim_context *ctx = aurora_shim_live_context(s, req->context_id);
        if (ctx != NULL) {
            ctx->queue_id = 0u;
        }
        memset(q, 0, sizeof(*q));
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_QUEUE_RESET: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_queue_reset), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_queue_reset *req =
            (struct aurora_ioctl_queue_reset *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        struct shim_queue *q =
            aurora_shim_live_queue(s, req->context_id, req->queue_id);
        if (q == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown queue %u in context %u",
                                         req->queue_id, req->context_id);
        }
        rc = s->ops->queue_reset(s, q);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        q->ring_head = 0u;
        q->ring_tail = 0u;
        q->submitted = 0u;
        q->completed = 0u;
        q->last_fence = 0u;
        q->faulted = false;
        q->reset_count++;
        struct shim_context *ctx = aurora_shim_live_context(s, req->context_id);
        if (ctx != NULL) {
            ctx->timeline_seq = 0u;
            ctx->completed_seq = 0u;
            ctx->faulted = false;
            ctx->fault_code = 0u;
            ctx->fault_addr = 0u;
        }
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_QUEUE_SET_PRIORITY: {
        int rc = check_hdr(s, hdr,
                           sizeof(struct aurora_ioctl_queue_set_priority), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_queue_set_priority *req =
            (struct aurora_ioctl_queue_set_priority *)arg;
        if ((rc = check_reserved(s, &req->reserved, 1u)) != AURORA_IOCTL_OK) return rc;
        struct shim_queue *q =
            aurora_shim_live_queue(s, req->context_id, req->queue_id);
        if (q == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown queue %u in context %u",
                                         req->queue_id, req->context_id);
        }
        if (req->priority > 3u) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                         "priority %u exceeds 3",
                                         req->priority);
        }
        q->priority = req->priority;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_QUEUE_QUERY: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_queue_query), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_queue_query *req =
            (struct aurora_ioctl_queue_query *)arg;
        if ((rc = check_reserved(s, &req->reserved0, 1u)) != AURORA_IOCTL_OK ||
            (rc = check_reserved(s, &req->reserved1, 1u)) != AURORA_IOCTL_OK ||
            (rc = check_reserved(s, &req->reserved2, 1u)) != AURORA_IOCTL_OK) return rc;
        struct shim_queue *q =
            aurora_shim_live_queue(s, req->context_id, req->queue_id);
        if (q == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown queue %u in context %u",
                                         req->queue_id, req->context_id);
        }
        req->hw_context = q->hw_context;
        req->doorbell_slot = q->doorbell_slot;
        req->generation = q->generation;
        req->owner = q->owner;
        req->state_flags = AURORA_IOCTL_QUEUE_F_ENABLED;
        if (q->doorbell_armed) {
            req->state_flags |= AURORA_IOCTL_QUEUE_F_ARMED;
        }
        if (q->faulted) {
            req->state_flags |= AURORA_IOCTL_QUEUE_F_FAULTED;
        }
        req->priority = q->priority;
        req->engine = q->engine;
        req->ring_size = q->ring_size;
        req->ring_head = q->ring_head;
        req->ring_tail = q->ring_tail;
        req->reset_count = q->reset_count;
        req->submitted = q->submitted;
        req->completed = q->completed;
        req->last_fence = q->last_fence;
        req->doorbell_accepted = q->doorbell_accepted;
        req->doorbell_last_reason = q->doorbell_last_reason;
        req->doorbell_faults = q->doorbell_faults;
        req->doorbell_last_fault = q->doorbell_last_fault;
        req->doorbell_fault_addr = q->doorbell_fault_addr;
        req->doorbell_fault_data = q->doorbell_fault_data;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_QUEUE_SUBMIT: {
        int rc = check_hdr(
            s, hdr, sizeof(struct aurora_ioctl_queue_submit),
            AURORA_IOCTL_WORK_F_FENCE_AFTER |
                AURORA_IOCTL_WORK_F_IRQ_ON_COMPLETE,
            0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_queue_submit *req =
            (struct aurora_ioctl_queue_submit *)arg;
        if ((rc = check_reserved(s, &req->reserved0, 1u)) != AURORA_IOCTL_OK ||
            (rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        struct shim_queue *q =
            aurora_shim_live_queue(s, req->context_id, req->queue_id);
        if (q == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown queue %u in context %u",
                                         req->queue_id, req->context_id);
        }
        struct shim_context *ctx =
            aurora_shim_live_context(s, req->context_id);
        if (ctx == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown context %u",
                                         req->context_id);
        }
        if (ctx->faulted) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "context %u is faulted (code 0x%x); reset it first",
                ctx->id, ctx->fault_code);
        }
        uint32_t opcode = req->opcode;
        uint32_t work_flags = req->hdr.flags;
        uint64_t payload = req->payload;
        uint16_t size = 0u;
        uint64_t cmd_payload = payload;
        bool fence_requested = false;
        switch (opcode) {
        case AURORA_IOCTL_WORK_NOP:
            if (payload != 0u) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "NOP work requires payload == 0");
            }
            break;
        case AURORA_IOCTL_WORK_DISPATCH:
            if ((payload & 0x1fu) != 0u) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "DISPATCH descriptor 0x%llx is not 32-byte aligned",
                    (unsigned long long)payload);
            }
            if (!mem_range_ok(payload, 64u)) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_FAULT,
                    "DISPATCH descriptor 0x%llx lies outside device memory",
                    (unsigned long long)payload);
            }
            if (!valid_dispatch_desc(s->mem, payload)) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "DISPATCH descriptor 0x%llx violates the CP ABI "
                    "(grid/block/flags/code address)",
                    (unsigned long long)payload);
            }
            size = 64u;
            break;
        case AURORA_IOCTL_WORK_DRAW:
            if ((payload & 0x1fu) != 0u) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "DRAW descriptor 0x%llx is not 32-byte aligned",
                    (unsigned long long)payload);
            }
            if (!mem_range_ok(payload, 128u)) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_FAULT,
                    "DRAW descriptor 0x%llx lies outside device memory",
                    (unsigned long long)payload);
            }
            if (!valid_draw_desc(s->mem, payload)) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "DRAW descriptor 0x%llx violates the CP ABI "
                    "(VS/FS grid/block/addresses/viewport)",
                    (unsigned long long)payload);
            }
            size = 128u;
            break;
        case AURORA_IOCTL_WORK_FENCE:
            if (payload != 0u) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "FENCE work requires payload == 0 (sequence is assigned "
                    "by the shim)");
            }
            fence_requested = true;
            break;
        case AURORA_IOCTL_WORK_TIMESTAMP:
            if ((payload & 7u) != 0u) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "TIMESTAMP address 0x%llx is not 8-byte aligned",
                    (unsigned long long)payload);
            }
            if (!mem_range_ok(payload, 8u)) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_FAULT,
                    "TIMESTAMP address 0x%llx lies outside device memory",
                    (unsigned long long)payload);
            }
            break;
        default:
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOSYS,
                "work opcode %u is not supported by the bounded legacy ring "
                "ABI (supported: NOP, DISPATCH, DRAW, FENCE, TIMESTAMP)",
                opcode);
        }
        if ((work_flags & AURORA_IOCTL_WORK_F_FENCE_AFTER) != 0u ||
            opcode == AURORA_IOCTL_WORK_DRAW) {
            fence_requested = true;
        }
        uint64_t seq = 0u;
        if (fence_requested) {
            seq = ctx->timeline_seq + 1u;
            if (seq == 0u) {
                seq = 1u;
            }
        }
        if (opcode == AURORA_IOCTL_WORK_FENCE) {
            cmd_payload = seq;
        }
        uint8_t cmd[16];
        memset(cmd, 0, sizeof(cmd));
        uint32_t off = q->ring_tail & (q->ring_size - 1u);
        if (off > q->ring_size - 16u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PROTO,
                "ring offset %u cannot hold a 16-byte AuroraCmd header", off);
        }
        aurora_shim_write_u32(cmd, opcode);
        cmd[4] = (uint8_t)(work_flags & 0xffu);
        cmd[5] = (uint8_t)((work_flags >> 8) & 0xffu);
        cmd[6] = (uint8_t)(size & 0xffu);
        cmd[7] = (uint8_t)((size >> 8) & 0xffu);
        aurora_shim_write_u32(cmd + 8, (uint32_t)(cmd_payload & 0xffffffffu));
        aurora_shim_write_u32(cmd + 12, (uint32_t)(cmd_payload >> 32));
        uint64_t cmd_addr = q->ring_base + off;
        memcpy(s->mem + cmd_addr, cmd, sizeof(cmd));
        aurora_shim_touch(s, cmd_addr + 16u);
        uint32_t new_tail = q->ring_tail + 16u;
        struct shim_submit_result res;
        memset(&res, 0, sizeof(res));
        rc = s->ops->queue_submit(s, q, cmd, new_tail, seq, fence_requested,
                                  &res);
        if (rc != AURORA_IOCTL_OK && rc != AURORA_IOCTL_ERR_FAULT) {
            return rc;
        }
        /* Commit transport-visible queue/context state. */
        q->ring_tail = new_tail;
        q->submitted++;
        if (res.cp_fault_code != 0u) {
            ctx->faulted = true;
            ctx->fault_code = res.cp_fault_code;
            ctx->fault_addr = res.cp_fault_addr;
            q->faulted = true;
            q->ring_head = res.cp_head;
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "CP fault 0x%x at 0x%llx; context %u requires reset",
                ctx->fault_code, (unsigned long long)ctx->fault_addr,
                ctx->id);
        }
        q->ring_head = res.cp_head;
        q->completed++;
        if (fence_requested) {
            ctx->timeline_seq = seq;
            ctx->completed_seq = seq;
            q->last_fence = seq;
        }
        if (res.doorbell_accepted_delta != 0u) {
            q->doorbell_accepted += res.doorbell_accepted_delta;
            q->doorbell_last_reason = res.doorbell_last_reason;
        }
        if (res.doorbell_faults_delta != 0u) {
            q->doorbell_faults += res.doorbell_faults_delta;
            q->doorbell_last_fault = res.doorbell_last_fault;
            q->doorbell_fault_source = res.doorbell_fault_source;
            q->doorbell_last_reason = res.doorbell_last_reason;
            q->doorbell_fault_addr = res.doorbell_fault_addr;
            q->doorbell_fault_data = res.doorbell_fault_data;
            s->msi.faults += res.doorbell_faults_delta;
            s->msi.last_fault = res.doorbell_last_fault;
            s->msi.fault_source = res.doorbell_fault_source;
            s->msi.fault_addr = res.doorbell_fault_addr;
            s->msi.fault_data = res.doorbell_fault_data;
            s->msi.fault_latched = true;
        }
        s->msi.pending |= res.msi_pending_new & 3u;
        s->msi.delivered += res.msi_delivered_delta;
        if (res.doorbell_faults_delta != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "ProtectedDoorbell rejected submit for queue %u: fault 0x%x "
                "(reason %u)",
                q->id, res.doorbell_last_fault, res.doorbell_last_reason);
        }
        req->fence_seq = fence_requested ? seq : 0u;
        req->ring_tail = new_tail;
        req->fence_requested = fence_requested ? 1u : 0u;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_FENCE_WAIT: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_fence_wait), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_fence_wait *req =
            (struct aurora_ioctl_fence_wait *)arg;
        if ((rc = check_reserved(s, &req->reserved0, 1u)) != AURORA_IOCTL_OK ||
            (rc = check_reserved(s, &req->reserved1, 1u)) != AURORA_IOCTL_OK) return rc;
        struct shim_context *ctx = aurora_shim_live_context(s, req->context_id);
        if (ctx == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown context %u",
                                         req->context_id);
        }
        (void)req->timeout_ns;
        bool signaled = req->sequence <= ctx->completed_seq || req->sequence == 0u;
        req->signaled = signaled ? 1u : 0u;
        req->completed_sequence = ctx->completed_seq;
        req->state_flags = ctx->faulted ? AURORA_IOCTL_CTX_F_FAULTED : 0u;
        req->fault_code = ctx->fault_code;
        req->fault_addr = ctx->fault_addr;
        if (!signaled) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_TIMEDOUT,
                "fence sequence %llu has not completed (completed=%llu)",
                (unsigned long long)req->sequence,
                (unsigned long long)ctx->completed_seq);
        }
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_FENCE_QUERY: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_fence_query), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_fence_query *req =
            (struct aurora_ioctl_fence_query *)arg;
        if ((rc = check_reserved(s, &req->reserved0, 1u)) != AURORA_IOCTL_OK ||
            (rc = check_reserved(s, &req->reserved1, 1u)) != AURORA_IOCTL_OK) return rc;
        struct shim_context *ctx = aurora_shim_live_context(s, req->context_id);
        if (ctx == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown context %u",
                                         req->context_id);
        }
        req->submitted_sequence = ctx->timeline_seq;
        req->completed_sequence = ctx->completed_seq;
        req->fault_addr = ctx->fault_addr;
        req->signaled = req->sequence == 0u ||
                        req->sequence <= ctx->completed_seq ? 1u : 0u;
        req->state_flags = ctx->faulted ? AURORA_IOCTL_CTX_F_FAULTED : 0u;
        req->fault_code = ctx->fault_code;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_DOORBELL_ARM: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_doorbell_arm),
                           0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_doorbell_arm *req =
            (struct aurora_ioctl_doorbell_arm *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        struct shim_queue *q =
            aurora_shim_live_queue(s, req->context_id, req->queue_id);
        if (q == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown queue %u in context %u",
                                         req->queue_id, req->context_id);
        }
        if ((q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) == 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOSYS,
                "queue %u was not created with protected-doorbell mode", q->id);
        }
        uint32_t new_gen = q->generation >= 15u ? 1u : q->generation + 1u;
        if (new_gen == 0u) {
            new_gen = 1u;
        }
        rc = s->ops->doorbell_arm(s, q, new_gen);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        q->generation = new_gen;
        q->doorbell_armed = true;
        s->msi.enable_doorbell = 1u;
        req->generation = q->generation;
        req->doorbell_slot = q->doorbell_slot;
        req->owner = q->owner;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_DOORBELL_RING: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_doorbell_ring),
                           0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_doorbell_ring *req =
            (struct aurora_ioctl_doorbell_ring *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        struct shim_queue *q =
            aurora_shim_live_queue(s, req->context_id, req->queue_id);
        if (q == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown queue %u in context %u",
                                         req->queue_id, req->context_id);
        }
        if ((q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) == 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOSYS,
                "queue %u was not created with protected-doorbell mode", q->id);
        }
        if (req->generation > 15u) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                         "generation %u exceeds 4 bits",
                                         req->generation);
        }
        uint32_t owner = req->owner == 0u ? q->owner : req->owner;
        if (owner > 255u) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                         "owner 0x%x exceeds the 8-bit field",
                                         owner);
        }
        if (req->tail > 0xffffu) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                         "doorbell tail 0x%x exceeds 16 bits",
                                         req->tail);
        }
        struct shim_doorbell_result res;
        memset(&res, 0, sizeof(res));
        rc = s->ops->doorbell_ring(s, q, req->generation, owner, req->tail,
                                   &res);
        if (rc != AURORA_IOCTL_OK && rc != AURORA_IOCTL_ERR_FAULT &&
            rc != AURORA_IOCTL_ERR_NOSYS) {
            return rc;
        }
        if (res.accepted != 0u) {
            q->doorbell_accepted += res.accepted;
            q->doorbell_last_reason = res.last_reason;
        }
        if (res.faults_delta != 0u) {
            q->doorbell_faults += res.faults_delta;
            q->doorbell_last_fault = res.fault_code;
            q->doorbell_fault_source = res.fault_source;
            q->doorbell_last_reason = res.last_reason;
            q->doorbell_fault_addr = res.fault_addr;
            q->doorbell_fault_data = res.fault_data;
            s->msi.faults += res.faults_delta;
            s->msi.last_fault = res.fault_code;
            s->msi.fault_source = res.fault_source;
            s->msi.fault_addr = res.fault_addr;
            s->msi.fault_data = res.fault_data;
            s->msi.fault_latched = true;
        }
        s->msi.pending |= res.msi_pending_new & 3u;
        s->msi.delivered += res.msi_delivered_delta;
        req->accepted = res.accepted;
        req->doorbell_slot = q->doorbell_slot;
        req->last_reason = res.last_reason;
        req->fault_code = res.fault_code;
        req->fault_source = res.fault_source;
        req->fault_addr = res.fault_addr;
        req->fault_data = res.fault_data;
        if (rc == AURORA_IOCTL_ERR_FAULT || res.fault_code != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "ProtectedDoorbell rejected q%u g%u owner=0x%x tail=0x%x: "
                "fault 0x%x (reason %u)",
                q->doorbell_slot, req->generation, owner, req->tail,
                res.fault_code, res.last_reason);
        }
        return rc;
    }
    case AURORA_IOCTL_MSI_CONFIG: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_msi_config), 0u,
                           AURORA_IOCTL_MSI_F_MULTIVECTOR);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_msi_config *req =
            (struct aurora_ioctl_msi_config *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        if ((req->address >> 32) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOSYS,
                "64-bit MSI target 0x%llx is unsupported (A2H single-vector "
                "target is 32-bit, high word must be zero)",
                (unsigned long long)req->address);
        }
        if (req->address == 0u || (req->address & 3u) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "MSI target 0x%llx must be nonzero and 4-byte aligned",
                (unsigned long long)req->address);
        }
        if (req->address >= AURORA_IOCTL_MSI_ADDRESS_LIMIT) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "MSI target 0x%llx must be below 0x%llx",
                (unsigned long long)req->address,
                (unsigned long long)AURORA_IOCTL_MSI_ADDRESS_LIMIT);
        }
        if ((req->mask & ~3u) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "MSI mask 0x%x has reserved bits set", req->mask);
        }
        if (req->enable_doorbell > 1u || req->enable_msi > 1u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "enable_doorbell/enable_msi must be 0 or 1");
        }
        struct shim_msi old = s->msi;
        s->msi.configured = true;
        s->msi.address = req->address;
        s->msi.data = req->data;
        s->msi.mask = req->mask;
        s->msi.enable_doorbell = req->enable_doorbell;
        s->msi.enable_msi = req->enable_msi;
        struct shim_msi_result res;
        memset(&res, 0, sizeof(res));
        rc = s->ops->msi_config(s, &res);
        if (rc != AURORA_IOCTL_OK) {
            s->msi = old;
            return rc;
        }
        if (res.faults_delta != 0u) {
            s->msi = old;
            s->msi.faults += res.faults_delta;
            s->msi.last_fault = res.last_fault;
            s->msi.fault_source = res.fault_source;
            s->msi.fault_addr = res.fault_addr;
            s->msi.fault_data = res.fault_data;
            s->msi.fault_latched = true;
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "A2H rejected MSI configuration: fault 0x%x",
                res.last_fault);
        }
        s->msi.fault_latched = false;
        s->msi.last_fault = 0u;
        s->msi.fault_source = 0u;
        s->msi.fault_addr = 0u;
        s->msi.fault_data = 0u;
        s->msi.pending |= res.pending_new & 3u;
        s->msi.delivered += res.delivered_delta;
        req->status = aurora_shim_msi_status(s);
        req->pending = s->msi.pending;
        req->delivered = s->msi.delivered;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_MSI_ACK: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_msi_ack), 0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_msi_ack *req =
            (struct aurora_ioctl_msi_ack *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        if ((req->mask & ~3u) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "MSI ack mask 0x%x has reserved bits set", req->mask);
        }
        struct shim_msi_result res;
        memset(&res, 0, sizeof(res));
        rc = s->ops->msi_ack(s, req->mask, &res);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        if (res.faults_delta != 0u) {
            s->msi.faults += res.faults_delta;
            s->msi.last_fault = res.last_fault;
            s->msi.fault_latched = true;
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "A2H rejected MSI acknowledge: fault 0x%x", res.last_fault);
        }
        s->msi.pending &= ~(req->mask & 3u);
        s->msi.delivered += res.delivered_delta;
        req->pending = s->msi.pending;
        req->delivered = s->msi.delivered;
        req->status = aurora_shim_msi_status(s);
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_MSI_QUERY: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_msi_query), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_msi_query *req =
            (struct aurora_ioctl_msi_query *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        req->address = s->msi.configured ? s->msi.address : 0u;
        req->data = s->msi.configured ? s->msi.data : 0u;
        req->mask = s->msi.mask;
        req->enable_doorbell = s->msi.enable_doorbell;
        req->enable_msi = s->msi.enable_msi;
        req->status = aurora_shim_msi_status(s);
        req->pending = s->msi.pending;
        req->delivered = s->msi.delivered;
        req->faults = s->msi.faults;
        req->last_fault = s->msi.last_fault;
        req->fault_source = s->msi.fault_source;
        req->fault_addr = s->msi.fault_addr;
        req->fault_data = s->msi.fault_data;
        return AURORA_IOCTL_OK;
    }
    default:
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOSYS,
                                     "unsupported ioctl request 0x%x",
                                     request);
    }
}

/* ------------------------------------------------------------------------- */
/* Convenience wrappers                                                      */
/* ------------------------------------------------------------------------- */

#define FILL_HDR(ptr, type) \
    do { \
        memset((ptr), 0, sizeof(type)); \
        (ptr)->hdr.abi_version = AURORA_IOCTL_ABI_VERSION; \
        (ptr)->hdr.size = (uint32_t)sizeof(type); \
    } while (0)

int aurora_shim_get_version(aurora_shim *s, struct aurora_ioctl_version *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_version);
    return aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, out);
}

int aurora_shim_ctx_create(aurora_shim *s, uint32_t requested_asid,
                           struct aurora_ioctl_ctx_create *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_ctx_create);
    out->requested_asid = requested_asid;
    return aurora_shim_ioctl(s, AURORA_IOCTL_CTX_CREATE, out);
}

int aurora_shim_ctx_destroy(aurora_shim *s, uint32_t context_id) {
    struct aurora_ioctl_ctx_destroy req;
    FILL_HDR(&req, struct aurora_ioctl_ctx_destroy);
    req.context_id = context_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_CTX_DESTROY, &req);
}

int aurora_shim_ctx_reset(aurora_shim *s, uint32_t context_id) {
    struct aurora_ioctl_ctx_reset req;
    FILL_HDR(&req, struct aurora_ioctl_ctx_reset);
    req.context_id = context_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_CTX_RESET, &req);
}

int aurora_shim_ctx_query(aurora_shim *s, uint32_t context_id,
                          struct aurora_ioctl_ctx_query *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_ctx_query);
    out->context_id = context_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_CTX_QUERY, out);
}

int aurora_shim_queue_create(aurora_shim *s, uint32_t context_id,
                             uint32_t ring_size, uint64_t ring_base,
                             uint32_t priority, uint32_t engine, uint32_t flags,
                             uint32_t owner,
                             struct aurora_ioctl_queue_create *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_queue_create);
    out->context_id = context_id;
    out->ring_size = ring_size;
    out->ring_base = ring_base;
    out->priority = priority;
    out->engine = engine;
    out->owner = owner;
    out->hdr.flags = flags;
    return aurora_shim_ioctl(s, AURORA_IOCTL_QUEUE_CREATE, out);
}

int aurora_shim_queue_destroy(aurora_shim *s, uint32_t context_id,
                              uint32_t queue_id) {
    struct aurora_ioctl_queue_destroy req;
    FILL_HDR(&req, struct aurora_ioctl_queue_destroy);
    req.context_id = context_id;
    req.queue_id = queue_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_QUEUE_DESTROY, &req);
}

int aurora_shim_queue_reset(aurora_shim *s, uint32_t context_id,
                            uint32_t queue_id) {
    struct aurora_ioctl_queue_reset req;
    FILL_HDR(&req, struct aurora_ioctl_queue_reset);
    req.context_id = context_id;
    req.queue_id = queue_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_QUEUE_RESET, &req);
}

int aurora_shim_queue_set_priority(aurora_shim *s, uint32_t context_id,
                                   uint32_t queue_id, uint32_t priority) {
    struct aurora_ioctl_queue_set_priority req;
    FILL_HDR(&req, struct aurora_ioctl_queue_set_priority);
    req.context_id = context_id;
    req.queue_id = queue_id;
    req.priority = priority;
    return aurora_shim_ioctl(s, AURORA_IOCTL_QUEUE_SET_PRIORITY, &req);
}

int aurora_shim_queue_query(aurora_shim *s, uint32_t context_id,
                            uint32_t queue_id,
                            struct aurora_ioctl_queue_query *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_queue_query);
    out->context_id = context_id;
    out->queue_id = queue_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_QUEUE_QUERY, out);
}

int aurora_shim_queue_submit(aurora_shim *s, uint32_t context_id,
                             uint32_t queue_id, uint32_t opcode,
                             uint32_t flags, uint64_t payload,
                             struct aurora_ioctl_queue_submit *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_queue_submit);
    out->hdr.flags = flags;
    out->context_id = context_id;
    out->queue_id = queue_id;
    out->opcode = opcode;
    out->payload = payload;
    return aurora_shim_ioctl(s, AURORA_IOCTL_QUEUE_SUBMIT, out);
}

int aurora_shim_fence_wait(aurora_shim *s, uint32_t context_id, uint64_t seq,
                           uint64_t timeout_ns,
                           struct aurora_ioctl_fence_wait *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_fence_wait);
    out->context_id = context_id;
    out->sequence = seq;
    out->timeout_ns = timeout_ns;
    return aurora_shim_ioctl(s, AURORA_IOCTL_FENCE_WAIT, out);
}

int aurora_shim_fence_query(aurora_shim *s, uint32_t context_id,
                            uint64_t seq,
                            struct aurora_ioctl_fence_query *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_fence_query);
    out->context_id = context_id;
    out->sequence = seq;
    return aurora_shim_ioctl(s, AURORA_IOCTL_FENCE_QUERY, out);
}

int aurora_shim_doorbell_arm(aurora_shim *s, uint32_t context_id,
                             uint32_t queue_id,
                             struct aurora_ioctl_doorbell_arm *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_doorbell_arm);
    out->context_id = context_id;
    out->queue_id = queue_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_DOORBELL_ARM, out);
}

int aurora_shim_doorbell_ring(aurora_shim *s, uint32_t context_id,
                              uint32_t queue_id, uint32_t generation,
                              uint32_t owner, uint32_t tail,
                              struct aurora_ioctl_doorbell_ring *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_doorbell_ring);
    out->context_id = context_id;
    out->queue_id = queue_id;
    out->generation = generation;
    out->owner = owner;
    out->tail = tail;
    return aurora_shim_ioctl(s, AURORA_IOCTL_DOORBELL_RING, out);
}

int aurora_shim_msi_config(aurora_shim *s, uint32_t flags, uint64_t address,
                           uint32_t data, uint32_t mask,
                           uint32_t enable_doorbell, uint32_t enable_msi,
                           struct aurora_ioctl_msi_config *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_msi_config);
    out->hdr.flags = flags;
    out->address = address;
    out->data = data;
    out->mask = mask;
    out->enable_doorbell = enable_doorbell;
    out->enable_msi = enable_msi;
    return aurora_shim_ioctl(s, AURORA_IOCTL_MSI_CONFIG, out);
}

int aurora_shim_msi_ack(aurora_shim *s, uint32_t mask,
                        struct aurora_ioctl_msi_ack *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_msi_ack);
    out->mask = mask;
    return aurora_shim_ioctl(s, AURORA_IOCTL_MSI_ACK, out);
}

int aurora_shim_msi_query(aurora_shim *s,
                          struct aurora_ioctl_msi_query *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_msi_query);
    return aurora_shim_ioctl(s, AURORA_IOCTL_MSI_QUERY, out);
}

int aurora_shim_mem_write(aurora_shim *s, uint64_t addr, const void *buf,
                          size_t len) {
    if (s == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    aurora_shim_clear_error(s);
    if (len == 0u) {
        if (addr > (uint64_t)SHIM_MEM_BYTES) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_FAULT,
                                         "memory address out of range");
        }
        return AURORA_IOCTL_OK;
    }
    if (buf == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_INVAL,
                                     "null memory source buffer");
    }
    if (!mem_range_ok(addr, len)) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_FAULT,
            "memory write [0x%llx,+0x%zx) exceeds device memory",
            (unsigned long long)addr, len);
    }
    memcpy(s->mem + addr, buf, len);
    aurora_shim_touch(s, addr + len);
    return AURORA_IOCTL_OK;
}

int aurora_shim_mem_read(aurora_shim *s, uint64_t addr, void *buf, size_t len) {
    if (s == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    aurora_shim_clear_error(s);
    if (len == 0u) {
        if (addr > (uint64_t)SHIM_MEM_BYTES) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_FAULT,
                                         "memory address out of range");
        }
        return AURORA_IOCTL_OK;
    }
    if (buf == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_INVAL,
                                     "null memory destination buffer");
    }
    if (!mem_range_ok(addr, len)) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_FAULT,
            "memory read [0x%llx,+0x%zx) exceeds device memory",
            (unsigned long long)addr, len);
    }
    memcpy(buf, s->mem + addr, len);
    return AURORA_IOCTL_OK;
}
