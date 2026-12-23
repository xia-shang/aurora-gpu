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
#define SHIM_PAGE_BYTES ((size_t)AURORA_IOCTL_VM_PAGE_SIZE)
#define SHIM_PAGES (SHIM_MEM_BYTES / SHIM_PAGE_BYTES)
#define PTE_V 0x001ull
#define PTE_R 0x002ull
#define PTE_W 0x004ull
#define PTE_X 0x008ull
#define PTE_A 0x040ull
#define PTE_D 0x080ull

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

int aurora_shim_current_domain(const aurora_shim *s) {
    return s != NULL ? (int)s->active_process_id : 0;
}

static struct shim_context *raw_live_context(aurora_shim *s, uint32_t id) {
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

static void shim_note_domain_fault(aurora_shim *s, int code, uint64_t addr) {
    if (s == NULL || s->active_process_id == 0u) {
        return;
    }
    uint32_t pid = s->active_process_id;
    if (pid > AURORA_IOCTL_MAX_PROCESSES ||
        !s->processes[pid - 1u].used) {
        return;
    }
    struct shim_process *p = &s->processes[pid - 1u];
    p->fault_code = (uint32_t)(-code);
    p->fault_count++;
    p->fault_addr = addr;
}

struct shim_context *aurora_shim_live_context(aurora_shim *s, uint32_t id) {
    return raw_live_context(s, id);
}

static struct shim_context *require_live_context(aurora_shim *s,
                                                  uint32_t id) {
    struct shim_context *ctx = raw_live_context(s, id);
    if (ctx == NULL) {
        aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                              "unknown context %u", id);
        return NULL;
    }
    if (ctx->domain != s->active_process_id) {
        shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM, id);
        aurora_shim_set_error(s, AURORA_IOCTL_ERR_PERM,
                              "context %u is owned by another process domain",
                              id);
        return NULL;
    }
    return ctx;
}

struct shim_queue *aurora_shim_live_queue(aurora_shim *s, uint32_t ctx_id,
                                          uint32_t queue_id) {
    if (s == NULL || ctx_id == 0u || queue_id == 0u) {
        return NULL;
    }
    struct shim_context *ctx = raw_live_context(s, ctx_id);
    if (ctx == NULL || ctx->domain != s->active_process_id) {
        return NULL;
    }
    for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
        if (s->queues[i].used && s->queues[i].id == queue_id &&
            s->queues[i].context_id == ctx_id &&
            s->queues[i].domain == s->active_process_id) {
            return &s->queues[i];
        }
    }
    return NULL;
}

static unsigned queue_count_for_context(const aurora_shim *s,
                                        uint32_t ctx_id) {
    unsigned n = 0;
    for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
        if (s->queues[i].used && s->queues[i].context_id == ctx_id) {
            n++;
        }
    }
    return n;
}

static void refresh_primary_queue_id(aurora_shim *s,
                                     struct shim_context *ctx) {
    if (ctx == NULL) {
        return;
    }
    ctx->queue_id = 0u;
    for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
        if (s->queues[i].used && s->queues[i].context_id == ctx->id &&
            s->queues[i].domain == ctx->domain) {
            ctx->queue_id = s->queues[i].id;
            break;
        }
    }
}

uint32_t aurora_shim_any_doorbell_armed(const aurora_shim *s) {
    if (s == NULL) {
        return 0u;
    }
    for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
        const struct shim_queue *q = &s->queues[i];
        if (q->used && (q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) &&
            q->doorbell_armed) {
            return 1u;
        }
    }
    return 0u;
}

/* ------------------------------------------------------------------------- */
/* Bounded MSI-X mock delivery model                                         */
/* ------------------------------------------------------------------------- */

void aurora_shim_msix_mock_event(aurora_shim *s, uint32_t source) {
    if (s == NULL || source >= AURORA_IOCTL_MAX_MSIX_SOURCES) {
        return;
    }
    struct shim_msix *m = &s->msix;
    if ((m->src_mask & (1u << source)) != 0u) {
        return;
    }
    uint32_t vec = (m->src_route >> (3u * source)) & 7u;
    m->pending |= 1u << vec;
    m->last_source = (1u << 16) | (vec << 8) | source;
    (void)aurora_shim_msix_mock_pump(s);
}

int aurora_shim_msix_mock_pump(aurora_shim *s) {
    if (s == NULL) {
        return 0;
    }
    struct shim_msix *m = &s->msix;
    uint32_t delivered_now = 0u;
    if (!m->enabled) {
        return 0;
    }
    uint32_t eligible = m->pending & m->vec_enable & ~m->vec_mask & ~m->sent;
    while (eligible != 0u) {
        uint32_t v = 0u;
        for (uint32_t i = 0; i < AURORA_IOCTL_MAX_MSIX_VECTORS; i++) {
            if ((eligible & (1u << i)) != 0u) {
                v = i;
                break;
            }
        }
        m->sent |= 1u << v;
        if (m->vec_addr[v] != 0u &&
            m->vec_addr[v] + 4u <= (uint64_t)SHIM_MEM_BYTES) {
            aurora_shim_write_u32(s->mem + m->vec_addr[v], m->vec_data[v]);
            aurora_shim_touch(s, (uint64_t)m->vec_addr[v] + 4u);
        }
        m->delivered_vec[v]++;
        m->delivered_total++;
        m->last_vec = (1u << 3) | v;
        delivered_now++;
        eligible &= ~(1u << v);
    }
    return (int)delivered_now;
}

static uint32_t msix_status_word(const aurora_shim *s) {
    const struct shim_msix *m = &s->msix;
    uint32_t eligible = m->pending & m->vec_enable & ~m->vec_mask;
    uint32_t irq = eligible != 0u ? 1u : 0u;
    return (irq << 8) | ((m->fault_latched ? 1u : 0u) << 7) |
           (m->enabled ? 1u : 0u) |
           ((m->vec_enable != 0u) ? (1u << 1) : 0u) |
           ((m->pending != 0u) ? (1u << 2) : 0u) |
           ((eligible != 0u) ? (1u << 3) : 0u) |
           ((m->vec_enable != 0u) ? (1u << 4) : 0u) |
           ((m->faults != 0u) ? (1u << 5) : 0u) |
           (irq << 6);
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

static void mock_msix_event_if_active(aurora_shim *s, uint32_t source);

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
                             uint64_t payload_pa,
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
    if (size != 0u && payload_pa < AURORA_IOCTL_DEVICE_MEMORY_BYTES &&
        size <= AURORA_IOCTL_DEVICE_MEMORY_BYTES - payload_pa) {
        if (opcode == AURORA_IOCTL_WORK_DISPATCH &&
            (!valid_dispatch_desc(s->mem, payload_pa) ||
             aurora_shim_read_u64(s->mem + payload_pa) >=
                 AURORA_IOCTL_DEVICE_MEMORY_BYTES)) {
            /* The mock transport does not execute AISA; a code address
             * outside the flat 256 MiB image is its deterministic stand-in
             * for a hardware launch fault. */
            fault_code = 0x41u;
            fault_addr = payload;
        } else if (opcode == AURORA_IOCTL_WORK_DRAW &&
                   !valid_draw_desc(s->mem, payload_pa)) {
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
        if (out->doorbell_accepted_delta != 0u) {
            mock_msix_event_if_active(
                s, AURORA_IOCTL_MSIX_SRC_DOORBELL(q->doorbell_slot));
        } else if (out->doorbell_faults_delta != 0u) {
            mock_msix_event_if_active(s, AURORA_IOCTL_MSIX_SRC_FAULT);
        }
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

static void mock_msix_event_if_active(aurora_shim *s, uint32_t source) {
    if (s->msix.initialized) {
        aurora_shim_msix_mock_event(s, source);
    }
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
        mock_msix_event_if_active(s, AURORA_IOCTL_MSIX_SRC_FAULT);
        return AURORA_IOCTL_ERR_FAULT;
    }
    out->accepted = 1u;
    out->last_reason = AURORA_IOCTL_DB_REASON_ACCEPTED;
    out->msi_pending_new |= AURORA_IOCTL_MSI_SRC_DOORBELL;
    struct shim_submit_result tmp;
    memset(&tmp, 0, sizeof(tmp));
    mock_msi_deliver_if_ready(s, &tmp, AURORA_IOCTL_MSI_SRC_DOORBELL);
    out->msi_delivered_delta = tmp.msi_delivered_delta;
    mock_msix_event_if_active(s, AURORA_IOCTL_MSIX_SRC_DOORBELL(q->doorbell_slot));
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

static int mock_vm_program(aurora_shim *s, struct shim_context *ctx) {
    (void)s;
    (void)ctx;
    return AURORA_IOCTL_OK;
}

static int mock_msix_config(aurora_shim *s, uint32_t vector,
                            struct shim_msix_result *out) {
    (void)vector;
    (void)aurora_shim_msix_mock_pump(s);
    out->pending = s->msix.pending;
    out->status = msix_status_word(s);
    out->delivered_total = s->msix.delivered_total;
    out->faults_delta = 0u;
    return AURORA_IOCTL_OK;
}

static int mock_msix_ack(aurora_shim *s, uint32_t vector, uint32_t mask,
                         struct shim_msix_result *out) {
    (void)vector;
    s->msix.pending &= ~(mask & 0xffu);
    s->msix.sent &= ~(mask & 0xffu);
    out->pending = s->msix.pending;
    out->status = msix_status_word(s);
    out->delivered_total = s->msix.delivered_total;
    return AURORA_IOCTL_OK;
}

static int mock_msix_query(aurora_shim *s, uint32_t vector,
                           struct shim_msix_result *out) {
    (void)vector;
    out->pending = s->msix.pending;
    out->status = msix_status_word(s);
    out->delivered_total = s->msix.delivered_total;
    out->faults_delta = 0u;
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
    .vm_program = mock_vm_program,
    .msix_config = mock_msix_config,
    .msix_ack = mock_msix_ack,
    .msix_query = mock_msix_query,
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
    s->page_used = calloc(SHIM_PAGES, 1u);
    if (s->page_used == NULL) {
        free(s->mem);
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
                free(s->page_used);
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
            free(s->page_used);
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
        free(s->page_used);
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
    free(s->page_used);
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

static int check_hdr_versions(aurora_shim *s,
                              const struct aurora_ioctl_hdr *h,
                              size_t expect_size, uint32_t allowed_flags,
                              uint32_t unsupported_flags, bool require_v3) {
    bool version_ok = require_v3 ? (h->abi_version == AURORA_IOCTL_ABI_VERSION_V3)
                                 : (h->abi_version == AURORA_IOCTL_ABI_VERSION_V2 ||
                                    h->abi_version == AURORA_IOCTL_ABI_VERSION_V3);
    if (!version_ok) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "unsupported ioctl ABI version %u (expected %s)", h->abi_version,
            require_v3 ? "3" : "2..3");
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

static int check_hdr(aurora_shim *s, const struct aurora_ioctl_hdr *h,
                     size_t expect_size, uint32_t allowed_flags,
                     uint32_t unsupported_flags) {
    return check_hdr_versions(s, h, expect_size, allowed_flags,
                              unsupported_flags, false);
}

static int check_hdr_v3(aurora_shim *s, const struct aurora_ioctl_hdr *h,
                        size_t expect_size, uint32_t allowed_flags,
                        uint32_t unsupported_flags) {
    return check_hdr_versions(s, h, expect_size, allowed_flags,
                              unsupported_flags, true);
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

/* ------------------------------------------------------------------------- */
/* G7.5c memory-object, mmap and Sv39 VM helpers                             */
/* ------------------------------------------------------------------------- */

struct vm_pt_save {
    uint64_t off;
    uint64_t old_value;
};

struct vm_pt_txn {
    struct vm_pt_save *saves;
    size_t save_count;
    size_t save_cap;
    uint64_t new_pages[AURORA_IOCTL_MAX_VM_PT_PAGES];
    uint32_t new_page_count;
};

uint64_t aurora_shim_make_satp(uint64_t root, uint32_t asid) {
    return ((uint64_t)AURORA_IOCTL_VM_SATP_MODE_SV39 << 60) |
           (((uint64_t)(asid & 0x1ffu)) << 44) |
           ((root >> 12) & 0x000000ffffffffffull);
}

static bool valid_cache_policy(uint32_t policy) {
    return policy == AURORA_IOCTL_CACHE_DEFAULT ||
           policy == AURORA_IOCTL_CACHE_EVICT_FIRST ||
           policy == AURORA_IOCTL_CACHE_NO_ALLOCATE;
}

static uint32_t bo_map_count(const struct shim_bo *bo) {
    uint32_t n = 0;
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_BO_CPU_MAPS; i++) {
        if (bo->maps[i].used) {
            n++;
        }
    }
    return n;
}

static struct shim_bo *find_bo_any(aurora_shim *s, uint32_t handle) {
    if (s == NULL || handle == 0u) {
        return NULL;
    }
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_BUFFER_OBJECTS; i++) {
        if (s->bos[i].used && s->bos[i].id == handle) {
            return &s->bos[i];
        }
    }
    return NULL;
}

static struct shim_bo *require_live_bo(aurora_shim *s, uint32_t handle) {
    struct shim_bo *bo = find_bo_any(s, handle);
    if (bo == NULL) {
        aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                              "unknown BO handle %u", handle);
        return NULL;
    }
    if (bo->domain != s->active_process_id) {
        shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM, handle);
        aurora_shim_set_error(s, AURORA_IOCTL_ERR_PERM,
                              "BO handle %u is owned by another process domain",
                              handle);
        return NULL;
    }
    return bo;
}

static int find_free_bo_slot(aurora_shim *s) {
    for (int i = 0; i < (int)AURORA_IOCTL_MAX_BUFFER_OBJECTS; i++) {
        if (!s->bos[i].used) {
            return i;
        }
    }
    return -1;
}

static bool range_overlaps_live_rings(const aurora_shim *s, uint64_t addr,
                                      uint64_t len) {
    for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
        const struct shim_queue *q = &s->queues[i];
        if (!q->used) {
            continue;
        }
        if (ring_ranges_overlap(addr, len, q->ring_base, q->ring_size) ||
            ring_ranges_overlap(addr, len, q->ring_pa, q->ring_size)) {
            return true;
        }
    }
    return false;
}

static bool range_overlaps_live_bos(const aurora_shim *s, uint64_t addr,
                                    uint64_t len) {
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_BUFFER_OBJECTS; i++) {
        const struct shim_bo *bo = &s->bos[i];
        if (bo->used && ring_ranges_overlap(addr, len, bo->addr,
                                            bo->reserved_size)) {
            return true;
        }
    }
    return false;
}

static bool range_has_locked_page(const aurora_shim *s, uint64_t addr,
                                  uint64_t len) {
    if (len == 0u) {
        return false;
    }
    uint64_t end = addr + len;
    if (end < addr || end > (uint64_t)SHIM_MEM_BYTES) {
        return true;
    }
    uint64_t first = addr >> 12;
    uint64_t last = (end + SHIM_PAGE_BYTES - 1u) >> 12;
    for (uint64_t p = first; p < last; p++) {
        if (s->page_used[p] != 0u) {
            return true;
        }
    }
    return false;
}

static void release_device_pages(aurora_shim *s, uint64_t addr,
                                 uint64_t len) {
    if (len == 0u || (addr & (SHIM_PAGE_BYTES - 1u)) != 0u ||
        (len & (SHIM_PAGE_BYTES - 1u)) != 0u) {
        return;
    }
    uint64_t first = addr >> 12;
    uint64_t count = len >> 12;
    if (first > SHIM_PAGES || count > SHIM_PAGES - first) {
        return;
    }
    for (uint64_t p = 0; p < count; p++) {
        s->page_used[first + p] = 0u;
    }
}

static int reserve_device_pages(aurora_shim *s, uint64_t addr, uint64_t len) {
    if (len == 0u || (addr & (SHIM_PAGE_BYTES - 1u)) != 0u ||
        (len & (SHIM_PAGE_BYTES - 1u)) != 0u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_INVAL,
                                     "device page range is not aligned");
    }
    if (addr >= (uint64_t)SHIM_MEM_BYTES ||
        len > (uint64_t)SHIM_MEM_BYTES - addr) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_FAULT,
            "device page range [0x%llx,+0x%llx) exceeds the 256 MiB image",
            (unsigned long long)addr, (unsigned long long)len);
    }
    if (range_overlaps_live_rings(s, addr, len)) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_BUSY,
            "device page range [0x%llx,+0x%llx) overlaps a live ring",
            (unsigned long long)addr, (unsigned long long)len);
    }
    uint64_t first = addr >> 12;
    uint64_t count = len >> 12;
    for (uint64_t p = 0; p < count; p++) {
        if (s->page_used[first + p] != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "device page 0x%llx is already allocated",
                (unsigned long long)((first + p) << 12));
        }
    }
    for (uint64_t p = 0; p < count; p++) {
        s->page_used[first + p] = 1u;
    }
    memset(s->mem + addr, 0, (size_t)len);
    aurora_shim_touch(s, addr + len);
    return AURORA_IOCTL_OK;
}

static int alloc_device_pages(aurora_shim *s, uint64_t bytes,
                              uint64_t *out_addr) {
    if (bytes == 0u || (bytes & (SHIM_PAGE_BYTES - 1u)) != 0u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_INVAL,
                                     "allocation size is not page aligned");
    }
    uint64_t pages = bytes >> 12;
    if (pages == 0u || pages > (uint64_t)SHIM_PAGES) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                     "allocation exceeds device memory");
    }
    for (uint64_t idx = (uint64_t)SHIM_PAGES - pages + 1u; idx > 0u;
         idx--) {
        uint64_t start_page = idx - 1u;
        uint64_t addr = start_page << 12;
        bool free = true;
        for (uint64_t p = 0; p < pages; p++) {
            if (s->page_used[start_page + p] != 0u) {
                free = false;
                break;
            }
        }
        if (free && range_overlaps_live_rings(s, addr, bytes)) {
            free = false;
        }
        if (!free) {
            continue;
        }
        for (uint64_t p = 0; p < pages; p++) {
            s->page_used[start_page + p] = 1u;
        }
        memset(s->mem + addr, 0, (size_t)bytes);
        aurora_shim_touch(s, addr + bytes);
        *out_addr = addr;
        return AURORA_IOCTL_OK;
    }
    return aurora_shim_set_error(
        s, AURORA_IOCTL_ERR_NOMEM,
        "no free %llu-byte contiguous device allocation",
        (unsigned long long)bytes);
}

static uint64_t vm_leaf_flags(uint32_t flags) {
    uint64_t pte = PTE_V | PTE_A | PTE_D;
    if ((flags & (AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE)) != 0u) {
        pte |= PTE_R;
    }
    if ((flags & AURORA_IOCTL_VM_F_WRITE) != 0u) {
        pte |= PTE_W;
    }
    if ((flags & AURORA_IOCTL_VM_F_EXEC) != 0u) {
        pte |= PTE_X;
    }
    return pte;
}

static bool vm_resolve_pa(const aurora_shim *s, const struct shim_context *ctx,
                          uint64_t va, uint64_t size, uint32_t need,
                          uint64_t *pa_out) {
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_VM_MAPPINGS; i++) {
        const struct shim_vm_map *m = &ctx->vm_maps[i];
        if (!m->used) {
            continue;
        }
        if (va < m->va || va - m->va > m->size || size > m->size ||
            va - m->va > m->size - size) {
            continue;
        }
        if ((m->flags & need) != need) {
            return false;
        }
        if (m->bo_slot >= AURORA_IOCTL_MAX_BUFFER_OBJECTS) {
            return false;
        }
        const struct shim_bo *bo = &s->bos[m->bo_slot];
        if (!bo->used) {
            return false;
        }
        uint64_t off = m->bo_offset + (va - m->va);
        if (off < m->bo_offset || off > bo->size ||
            size > bo->size - off || bo->addr > (uint64_t)SHIM_MEM_BYTES ||
            off > (uint64_t)SHIM_MEM_BYTES - bo->addr ||
            size > (uint64_t)SHIM_MEM_BYTES - (bo->addr + off)) {
            return false;
        }
        *pa_out = bo->addr + off;
        return true;
    }
    return false;
}

static int vm_txn_write(aurora_shim *s, struct vm_pt_txn *txn, uint64_t off,
                        uint64_t value) {
    if (off > (uint64_t)SHIM_MEM_BYTES - 8u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_PROTO,
                                     "page-table write outside device image");
    }
    if (txn->save_count == txn->save_cap) {
        size_t ncap = txn->save_cap == 0u ? 32u : txn->save_cap * 2u;
        struct vm_pt_save *ns = realloc(txn->saves, ncap * sizeof(*ns));
        if (ns == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                         "cannot track page-table update");
        }
        txn->saves = ns;
        txn->save_cap = ncap;
    }
    txn->saves[txn->save_count].off = off;
    txn->saves[txn->save_count].old_value =
        aurora_shim_read_u64(s->mem + off);
    txn->save_count++;
    aurora_shim_write_u64(s->mem + off, value);
    aurora_shim_touch(s, off + 8u);
    return AURORA_IOCTL_OK;
}

static void vm_txn_rollback(aurora_shim *s, struct vm_pt_txn *txn) {
    for (size_t i = txn->save_count; i > 0u; i--) {
        const struct vm_pt_save *sv = &txn->saves[i - 1u];
        aurora_shim_write_u64(s->mem + sv->off, sv->old_value);
    }
    for (uint32_t i = 0; i < txn->new_page_count; i++) {
        release_device_pages(s, txn->new_pages[i], SHIM_PAGE_BYTES);
    }
    free(txn->saves);
    memset(txn, 0, sizeof(*txn));
}

static void vm_txn_commit(struct shim_context *ctx, struct vm_pt_txn *txn) {
    for (uint32_t i = 0; i < txn->new_page_count; i++) {
        if (ctx->pt_page_count < AURORA_IOCTL_MAX_VM_PT_PAGES) {
            ctx->pt_pages[ctx->pt_page_count++] = txn->new_pages[i];
        }
    }
    free(txn->saves);
    memset(txn, 0, sizeof(*txn));
}

static int vm_txn_alloc_table(aurora_shim *s, struct shim_context *ctx,
                              struct vm_pt_txn *txn, uint64_t *out) {
    if (ctx->pt_page_count + txn->new_page_count >=
        AURORA_IOCTL_MAX_VM_PT_PAGES) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_NOMEM,
            "context page-table page budget exhausted (%u pages)",
            AURORA_IOCTL_MAX_VM_PT_PAGES);
    }
    uint64_t page = 0u;
    int rc = alloc_device_pages(s, SHIM_PAGE_BYTES, &page);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    txn->new_pages[txn->new_page_count++] = page;
    *out = page;
    return AURORA_IOCTL_OK;
}

static int vm_walk_table(aurora_shim *s, struct shim_context *ctx,
                         struct vm_pt_txn *txn, uint64_t table_pa,
                         unsigned idx, bool create, uint64_t *next_pa) {
    if (table_pa > (uint64_t)SHIM_MEM_BYTES - 4096u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_PROTO,
                                     "page-table page outside device image");
    }
    uint64_t off = table_pa + 8u * (uint64_t)idx;
    uint64_t pte = aurora_shim_read_u64(s->mem + off);
    if ((pte & PTE_V) != 0u) {
        if ((pte & (PTE_R | PTE_W | PTE_X)) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "page-table entry 0x%llx is a leaf, expected a table",
                (unsigned long long)off);
        }
        uint64_t child = (pte >> 10) << 12;
        if (child >= (uint64_t)SHIM_MEM_BYTES ||
            child > (uint64_t)SHIM_MEM_BYTES - 4096u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PROTO,
                "page-table child 0x%llx is outside device image",
                (unsigned long long)child);
        }
        *next_pa = child;
        return AURORA_IOCTL_OK;
    }
    if (!create) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                     "page-table entry 0x%llx is not present",
                                     (unsigned long long)off);
    }
    uint64_t child = 0u;
    int rc = vm_txn_alloc_table(s, ctx, txn, &child);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    uint64_t entry = ((child >> 12) << 10) | PTE_V;
    rc = vm_txn_write(s, txn, off, entry);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    *next_pa = child;
    return AURORA_IOCTL_OK;
}

static int vm_install_range(aurora_shim *s, struct shim_context *ctx,
                            struct vm_pt_txn *txn, uint64_t root,
                            uint64_t va, uint64_t bo_pa, uint64_t size,
                            uint32_t flags) {
    uint64_t leaf_flags = vm_leaf_flags(flags);
    for (uint64_t off = 0u; off < size; off += SHIM_PAGE_BYTES) {
        uint64_t page_va = va + off;
        uint64_t page_pa = bo_pa + off;
        if (page_pa >= (uint64_t)SHIM_MEM_BYTES ||
            page_pa > (uint64_t)SHIM_MEM_BYTES - SHIM_PAGE_BYTES) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "mapped physical page 0x%llx is outside the device image",
                (unsigned long long)page_pa);
        }
        uint64_t l1 = 0u, l0 = 0u;
        int rc = vm_walk_table(s, ctx, txn, root,
                               (unsigned)((page_va >> 30) & 0x1ffu), true,
                               &l1);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        rc = vm_walk_table(s, ctx, txn, l1,
                           (unsigned)((page_va >> 21) & 0x1ffu), true, &l0);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        uint64_t leaf_off = l0 + 8u * ((page_va >> 12) & 0x1ffu);
        uint64_t old = aurora_shim_read_u64(s->mem + leaf_off);
        if ((old & PTE_V) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "VA 0x%llx already has a page-table leaf",
                (unsigned long long)page_va);
        }
        uint64_t pte = ((page_pa >> 12) << 10) | leaf_flags;
        rc = vm_txn_write(s, txn, leaf_off, pte);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
    }
    return AURORA_IOCTL_OK;
}

static int vm_clear_range(aurora_shim *s, struct shim_context *ctx,
                          struct vm_pt_txn *txn, uint64_t root, uint64_t va,
                          uint64_t size) {
    for (uint64_t off = 0u; off < size; off += SHIM_PAGE_BYTES) {
        uint64_t page_va = va + off;
        uint64_t l1 = 0u, l0 = 0u;
        int rc = vm_walk_table(s, ctx, txn, root,
                               (unsigned)((page_va >> 30) & 0x1ffu), false,
                               &l1);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        rc = vm_walk_table(s, ctx, txn, l1,
                           (unsigned)((page_va >> 21) & 0x1ffu), false, &l0);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        uint64_t leaf_off = l0 + 8u * ((page_va >> 12) & 0x1ffu);
        uint64_t old = aurora_shim_read_u64(s->mem + leaf_off);
        if ((old & PTE_V) == 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOENT,
                "VA 0x%llx has no page-table leaf",
                (unsigned long long)page_va);
        }
        rc = vm_txn_write(s, txn, leaf_off, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
    }
    return AURORA_IOCTL_OK;
}

static void vm_release_context_pages(aurora_shim *s,
                                     struct shim_context *ctx) {
    for (uint32_t i = 0; i < ctx->pt_page_count; i++) {
        release_device_pages(s, ctx->pt_pages[i], SHIM_PAGE_BYTES);
    }
    ctx->pt_page_count = 0u;
    if (ctx->pt_root != 0u) {
        release_device_pages(s, ctx->pt_root, SHIM_PAGE_BYTES);
        ctx->pt_root = 0u;
    }
    ctx->pt_size = 0u;
    ctx->vm_enabled = false;
    ctx->vm_mapping_count = 0u;
    ctx->vm_vmid = 0u;
    ctx->vm_cache_policy = 0u;
}

static int vm_latch_fault(aurora_shim *s, struct shim_context *ctx,
                          struct shim_queue *q, uint32_t code,
                          uint64_t addr) {
    ctx->faulted = true;
    ctx->fault_code = code;
    ctx->fault_addr = addr;
    if (q != NULL) {
        q->faulted = true;
    }
    return aurora_shim_set_error(
        s, AURORA_IOCTL_ERR_FAULT,
        "CP-VM translation fault 0x%x at VA 0x%llx; context %u requires reset",
        code, (unsigned long long)addr, ctx->id);
}

static int alloc_doorbell_slot(aurora_shim *s, uint32_t *out) {
    bool used[AURORA_IOCTL_MAX_DOORBELL_SLOTS];
    memset(used, 0, sizeof(used));
    for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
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
    for (int i = 0; i < (int)SHIM_MAX_QUEUE_SLOTS; i++) {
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

static int create_queue_impl(aurora_shim *s, uint32_t context_id,
                             uint32_t ring_size, uint64_t ring_base,
                             uint32_t priority, uint32_t engine,
                             uint32_t flags, uint32_t owner_in, bool multi,
                             uint32_t vector, struct shim_queue *out) {
    struct shim_context *ctx = require_live_context(s, context_id);
    if (ctx == NULL) {
        return s->last_error;
    }
    unsigned qcount = queue_count_for_context(s, ctx->id);
    unsigned limit = multi ? AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT_V3
                           : AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT;
    if (qcount >= limit) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_BUSY,
            "context %u already owns %u queue(s) (limit %u)", ctx->id, qcount,
            limit);
    }
    if (!multi && qcount != 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_BUSY,
            "context %u already owns queue %u (v2 bounded slice: one queue "
            "per context; use MQUEUE_CREATE for ABI v3)",
            ctx->id, ctx->queue_id);
    }
    if (ring_size < AURORA_IOCTL_MIN_RING_BYTES ||
        (ring_size & (ring_size - 1u)) != 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_INVAL,
            "ring_size %u is not a power of two >= %u", ring_size,
            AURORA_IOCTL_MIN_RING_BYTES);
    }
    if (ring_size > AURORA_IOCTL_MAX_RING_BYTES) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_RANGE,
            "ring_size %u exceeds bounded maximum %u", ring_size,
            AURORA_IOCTL_MAX_RING_BYTES);
    }
    if (ring_base == 0u || (ring_base & 0x3fu) != 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_INVAL,
            "ring_base 0x%llx must be nonzero and 64-byte aligned",
            (unsigned long long)ring_base);
    }
    if (ring_base >= AURORA_IOCTL_RING_ADDRESS_LIMIT ||
        ring_size > AURORA_IOCTL_RING_ADDRESS_LIMIT - ring_base) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_FAULT,
            "ring [0x%llx,+0x%x) exceeds the 40-bit device address range",
            (unsigned long long)ring_base, ring_size);
    }
    bool vm_active = ctx->vm_mapping_count != 0u;
    uint64_t ring_pa = ring_base;
    if (vm_active) {
        if (!vm_resolve_pa(s, ctx, ring_base, ring_size,
                           AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                           &ring_pa)) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "ring VA [0x%llx,+0x%x) is not mapped R/W in context %u",
                (unsigned long long)ring_base, ring_size, ctx->id);
        }
    } else {
        if (!mem_range_ok(ring_base, ring_size)) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "ring [0x%llx,+0x%x) exceeds the 256 MiB device image",
                (unsigned long long)ring_base, ring_size);
        }
        if (range_overlaps_live_bos(s, ring_base, ring_size)) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "ring [0x%llx,+0x%x) overlaps a live BO",
                (unsigned long long)ring_base, ring_size);
        }
        if (range_has_locked_page(s, ring_base, ring_size)) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "ring [0x%llx,+0x%x) overlaps allocated device pages",
                (unsigned long long)ring_base, ring_size);
        }
    }
    if (!mem_range_ok(ring_pa, ring_size)) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_FAULT,
            "ring backing [0x%llx,+0x%x) exceeds the 256 MiB image",
            (unsigned long long)ring_pa, ring_size);
    }
    if (priority > 3u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                     "priority %u exceeds 3", priority);
    }
    if (engine > 2u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_INVAL,
            "engine class %u is reserved (valid: 0 shared, 1 graphics, "
            "2 compute)", engine);
    }
    if (owner_in > 255u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_RANGE,
            "owner 0x%x exceeds the 8-bit field", owner_in);
    }
    for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
        const struct shim_queue *other = &s->queues[i];
        if (other->used &&
            ring_ranges_overlap(ring_pa, ring_size, other->ring_pa,
                                other->ring_size)) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "ring backing [0x%llx,+0x%x) overlaps live queue %u",
                (unsigned long long)ring_pa, ring_size, other->id);
        }
    }
    int qslot = find_free_queue_slot(s);
    if (qslot < 0) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                     "queue table full (max %u)",
                                     AURORA_IOCTL_MAX_QUEUES_TOTAL);
    }
    uint32_t db_slot = 0u;
    int rc = alloc_doorbell_slot(s, &db_slot);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    struct shim_queue q;
    memset(&q, 0, sizeof(q));
    q.used = true;
    q.id = next_nonzero_id(&s->next_queue_id);
    q.domain = s->active_process_id;
    q.context_id = ctx->id;
    q.hw_context = ctx->hw_context;
    q.ring_base = ring_base;
    q.ring_pa = ring_pa;
    q.ring_size = ring_size;
    q.priority = priority;
    q.engine = engine;
    q.flags = flags;
    uint32_t owner = owner_in;
    if (owner == 0u) {
        owner = ((q.id * 37u) % 255u) + 1u;
    }
    q.owner = owner;
    q.doorbell_slot = db_slot;
    q.generation =
        (flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) ? 1u : 0u;
    q.doorbell_armed =
        (flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) != 0u;
    memset(s->mem + ring_pa, 0, ring_size);
    aurora_shim_touch(s, ring_pa + ring_size);
    rc = s->ops->queue_arm(s, &q);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    if (q.flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) {
        s->msi.enable_doorbell = 1u;
    }
    s->queues[qslot] = q;
    if (ctx->queue_id == 0u) {
        ctx->queue_id = q.id;
    }
    if (multi && vector < AURORA_IOCTL_MAX_MSIX_VECTORS) {
        uint32_t shift = 3u * (db_slot & 7u);
        s->msix.src_route =
            (s->msix.src_route & ~(7u << shift)) |
            ((vector & 7u) << shift);
    }
    *out = q;
    return AURORA_IOCTL_OK;
}

static void destroy_domain_resources(aurora_shim *s, uint32_t domain) {
    for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
        if (s->queues[i].used && s->queues[i].domain == domain) {
            memset(&s->queues[i], 0, sizeof(s->queues[i]));
        }
    }
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
        struct shim_context *ctx = &s->contexts[i];
        if (!ctx->used || ctx->domain != domain) {
            continue;
        }
        for (unsigned m = 0; m < AURORA_IOCTL_MAX_VM_MAPPINGS; m++) {
            struct shim_vm_map *vm = &ctx->vm_maps[m];
            if (vm->used && vm->bo_slot < AURORA_IOCTL_MAX_BUFFER_OBJECTS &&
                s->bos[vm->bo_slot].used &&
                s->bos[vm->bo_slot].vm_count > 0u) {
                s->bos[vm->bo_slot].vm_count--;
            }
        }
        vm_release_context_pages(s, ctx);
        memset(ctx, 0, sizeof(*ctx));
    }
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_BUFFER_OBJECTS; i++) {
        struct shim_bo *bo = &s->bos[i];
        if (!bo->used || bo->domain != domain) {
            continue;
        }
        release_device_pages(s, bo->addr, bo->reserved_size);
        memset(bo, 0, sizeof(*bo));
    }
    for (uint32_t v = 0; v < AURORA_IOCTL_MAX_MSIX_VECTORS; v++) {
        if (s->msix.vec_owner[v] == domain) {
            s->msix.vec_owner[v] = 0u;
            s->msix.vec_enable &= ~(1u << v);
            s->msix.vec_mask |= 1u << v;
            s->msix.pending &= ~(1u << v);
            s->msix.sent &= ~(1u << v);
        }
    }
}


static struct shim_process *proc_lookup(aurora_shim *s, uint32_t pid) {
    if (s == NULL || pid == 0u || pid > AURORA_IOCTL_MAX_PROCESSES) {
        return NULL;
    }
    struct shim_process *p = &s->processes[pid - 1u];
    return p->used ? p : NULL;
}

static int check_process_scope(aurora_shim *s, uint32_t pid) {
    if (pid == 0u) {
        if (s->active_process_id != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PERM,
                "global (process_id 0) operation is not permitted from "
                "process domain %u", s->active_process_id);
        }
        return AURORA_IOCTL_OK;
    }
    if (proc_lookup(s, pid) == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                     "unknown process domain %u", pid);
    }
    if (s->active_process_id != 0u && s->active_process_id != pid) {
        shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM, pid);
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PERM,
            "process domain %u may not act as process %u",
            s->active_process_id, pid);
    }
    return AURORA_IOCTL_OK;
}

static void fill_msix_outputs(aurora_shim *s, uint32_t vector,
                              struct aurora_ioctl_msix_query *out) {
    const struct shim_msix *m = &s->msix;
    out->address = m->vec_addr[vector];
    out->data = m->vec_data[vector];
    out->enable = (m->vec_enable >> vector) & 1u;
    out->mask = (m->vec_mask >> vector) & 1u;
    out->enable_engine = m->enabled ? 1u : 0u;
    out->vec_enable_mask = m->vec_enable & 0xffu;
    out->vec_mask = m->vec_mask & 0xffu;
    out->src_route = m->src_route & 0x3fffffffu;
    out->src_mask = m->src_mask & 0x3ffu;
    out->pending = m->pending & 0xffu;
    out->delivered = m->delivered_vec[vector];
    out->delivered_vec = m->delivered_vec[vector];
    out->delivered_total = m->delivered_total;
    out->status = msix_status_word(s);
    out->faults = m->faults;
    out->last_fault = m->last_fault;
    out->fault_addr_lo = m->fault_addr_lo;
    out->fault_addr_hi = m->fault_addr_hi;
    out->fault_data = m->fault_data;
}

static void shim_merge_mv_result(aurora_shim *s, uint32_t used,
                                uint32_t pending_mask,
                                const uint32_t delivered[8],
                                uint32_t delivered_total,
                                uint32_t faults_delta) {
    if (!used) {
        return;
    }
    s->msix.pending |= pending_mask & 0xffu;
    for (uint32_t v = 0; v < AURORA_IOCTL_MAX_MSIX_VECTORS; v++) {
        s->msix.delivered_vec[v] += delivered[v];
    }
    s->msix.delivered_total += delivered_total;
    s->msix.faults += faults_delta;
}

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
        req->driver_version = 0x00020000u;
        req->capability_flags =
            AURORA_IOCTL_CAP_CONTEXTS | AURORA_IOCTL_CAP_QUEUE_RING |
            AURORA_IOCTL_CAP_LEGACY_COMMAND_RING |
            AURORA_IOCTL_CAP_FENCE_TIMELINE |
            AURORA_IOCTL_CAP_PROTECTED_DOORBELL |
            AURORA_IOCTL_CAP_MSI_SINGLE | AURORA_IOCTL_CAP_MCU_MAILBOX_ABI |
            AURORA_IOCTL_CAP_BUFFER_OBJECTS | AURORA_IOCTL_CAP_CPU_MMAP |
            AURORA_IOCTL_CAP_VM_BIND | AURORA_IOCTL_CAP_VM_PT_ROOT;
        req->max_contexts = AURORA_IOCTL_MAX_CONTEXTS;
        req->max_queues_per_context = AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT;
        req->max_ring_bytes = AURORA_IOCTL_MAX_RING_BYTES;
        req->max_msi_vectors = AURORA_IOCTL_MAX_MSI_VECTORS;
        req->max_doorbell_slots = AURORA_IOCTL_MAX_DOORBELL_SLOTS;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_GET_VERSION_V3: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_version_v3),
                              0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_version_v3 *req =
            (struct aurora_ioctl_version_v3 *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        struct aurora_ioctl_version base;
        memset(&base, 0, sizeof(base));
        rc = s->ops->query_version(s, &base);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        memset((uint8_t *)req + sizeof(req->hdr), 0,
               sizeof(*req) - sizeof(req->hdr));
        req->kernel_abi_version = AURORA_IOCTL_ABI_VERSION_V3;
        req->driver_version = AURORA_IOCTL_DRIVER_VERSION_V3;
        req->device_version = base.device_version;
        req->capability_flags =
            AURORA_IOCTL_CAP_CONTEXTS | AURORA_IOCTL_CAP_QUEUE_RING |
            AURORA_IOCTL_CAP_LEGACY_COMMAND_RING |
            AURORA_IOCTL_CAP_FENCE_TIMELINE |
            AURORA_IOCTL_CAP_PROTECTED_DOORBELL |
            AURORA_IOCTL_CAP_MSI_SINGLE | AURORA_IOCTL_CAP_MCU_MAILBOX_ABI |
            AURORA_IOCTL_CAP_BUFFER_OBJECTS | AURORA_IOCTL_CAP_CPU_MMAP |
            AURORA_IOCTL_CAP_VM_BIND | AURORA_IOCTL_CAP_VM_PT_ROOT |
            AURORA_IOCTL_CAP_PROCESS_DOMAINS |
            AURORA_IOCTL_CAP_MULTI_QUEUE |
            AURORA_IOCTL_CAP_MSIX_MULTIVECTOR |
            AURORA_IOCTL_CAP_MSIX_ROUTING | AURORA_IOCTL_CAP_ABI_V3;
        req->max_contexts = AURORA_IOCTL_MAX_CONTEXTS;
        req->max_queues_per_context =
            AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT_V3;
        req->max_ring_bytes = AURORA_IOCTL_MAX_RING_BYTES;
        req->max_msi_vectors = AURORA_IOCTL_MAX_MSI_VECTORS;
        req->max_doorbell_slots = AURORA_IOCTL_MAX_DOORBELL_SLOTS;
        req->max_processes = AURORA_IOCTL_MAX_PROCESSES;
        req->max_queues_total = AURORA_IOCTL_MAX_QUEUES_TOTAL;
        req->max_msix_vectors = AURORA_IOCTL_MAX_MSIX_VECTORS;
        req->max_msix_sources = AURORA_IOCTL_MAX_MSIX_SOURCES;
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
        ctx->domain = s->active_process_id;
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
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
        }
        if (queue_count_for_context(s, ctx->id) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "context %u still owns %u queue(s); destroy them first",
                ctx->id, queue_count_for_context(s, ctx->id));
        }
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_BUFFER_OBJECTS; i++) {
            if (s->bos[i].used &&
                s->bos[i].owner_context_id == ctx->id) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_BUSY,
                    "context %u still owns private BO handle %u; free it first",
                    ctx->id, s->bos[i].id);
            }
        }
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_VM_MAPPINGS; i++) {
            struct shim_vm_map *m = &ctx->vm_maps[i];
            if (m->used) {
                if (m->bo_slot < AURORA_IOCTL_MAX_BUFFER_OBJECTS &&
                    s->bos[m->bo_slot].used &&
                    s->bos[m->bo_slot].vm_count > 0u) {
                    s->bos[m->bo_slot].vm_count--;
                }
                memset(m, 0, sizeof(*m));
            }
        }
        vm_release_context_pages(s, ctx);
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
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
        }
        req->hw_context = ctx->hw_context;
        req->asid = ctx->asid;
        req->state_flags = ctx->faulted ? AURORA_IOCTL_CTX_F_FAULTED : 0u;
        req->queue_count = queue_count_for_context(s, ctx->id);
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
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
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
        for (unsigned qi = 0; qi < SHIM_MAX_QUEUE_SLOTS; qi++) {
            struct shim_queue *q = &s->queues[qi];
            if (q->used && q->context_id == ctx->id &&
                q->domain == ctx->domain) {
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
        struct shim_queue q;
        rc = create_queue_impl(s, req->context_id, req->ring_size,
                               req->ring_base, req->priority, req->engine,
                               req->hdr.flags, req->owner, false, 0u, &q);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        req->queue_id = q.id;
        req->doorbell_slot = q.doorbell_slot;
        req->generation = q.generation;
        req->owner = q.owner;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_MQUEUE_CREATE: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_mqueue_create),
                              AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                              AURORA_IOCTL_QUEUE_F_PACKET_RING);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_mqueue_create *req =
            (struct aurora_ioctl_mqueue_create *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        if (req->vector >= AURORA_IOCTL_MAX_MSIX_VECTORS) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "MSI-X vector %u exceeds the 8-vector A2H_MV table",
                req->vector);
        }
        struct shim_queue q;
        rc = create_queue_impl(s, req->context_id, req->ring_size,
                               req->ring_base, req->priority, req->engine,
                               req->hdr.flags, req->owner, true, req->vector,
                               &q);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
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
        struct shim_context *ctx = raw_live_context(s, req->context_id);
        memset(q, 0, sizeof(*q));
        refresh_primary_queue_id(s, ctx);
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
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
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
        uint64_t payload_pa = payload;
        uint16_t size = 0u;
        uint64_t cmd_payload = payload;
        bool fence_requested = false;
        bool vm_active = ctx->vm_mapping_count != 0u;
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
            if (vm_active &&
                !vm_resolve_pa(s, ctx, payload, 64u, AURORA_IOCTL_VM_F_READ,
                               &payload_pa)) {
                return vm_latch_fault(s, ctx, q, 0x4au, payload);
            }
            if (!mem_range_ok(payload_pa, 64u)) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_FAULT,
                    "DISPATCH descriptor 0x%llx lies outside device memory",
                    (unsigned long long)payload);
            }
            if (!valid_dispatch_desc(s->mem, payload_pa)) {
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
            if (vm_active &&
                !vm_resolve_pa(s, ctx, payload, 128u, AURORA_IOCTL_VM_F_READ,
                               &payload_pa)) {
                return vm_latch_fault(s, ctx, q, 0x4au, payload);
            }
            if (!mem_range_ok(payload_pa, 128u)) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_FAULT,
                    "DRAW descriptor 0x%llx lies outside device memory",
                    (unsigned long long)payload);
            }
            if (!valid_draw_desc(s->mem, payload_pa)) {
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
            if (vm_active &&
                !vm_resolve_pa(s, ctx, payload, 8u, AURORA_IOCTL_VM_F_WRITE,
                               &payload_pa)) {
                return vm_latch_fault(s, ctx, q, 0x4bu, payload);
            }
            if (!mem_range_ok(payload_pa, 8u)) {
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
        uint64_t cmd_addr = q->ring_pa + off;
        memcpy(s->mem + cmd_addr, cmd, sizeof(cmd));
        aurora_shim_touch(s, cmd_addr + 16u);
        uint32_t new_tail = q->ring_tail + 16u;
        struct shim_submit_result res;
        memset(&res, 0, sizeof(res));
        rc = s->ops->queue_submit(s, q, cmd, new_tail, seq, fence_requested,
                                  payload_pa, &res);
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
        shim_merge_mv_result(s, res.mv_used, res.mv_pending_mask,
                             res.mv_delivered, res.mv_delivered_total,
                             res.mv_faults_delta);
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
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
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
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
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
        shim_merge_mv_result(s, res.mv_used, res.mv_pending_mask,
                             res.mv_delivered, res.mv_delivered_total,
                             res.mv_faults_delta);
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
    case AURORA_IOCTL_BO_ALLOC: {
        int rc = check_hdr(
            s, hdr, sizeof(struct aurora_ioctl_bo_alloc),
            AURORA_IOCTL_BO_F_HOST_VISIBLE | AURORA_IOCTL_BO_F_UNCACHED, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_bo_alloc *req =
            (struct aurora_ioctl_bo_alloc *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) {
            return rc;
        }
        if (req->context_id != 0u &&
            require_live_context(s, req->context_id) == NULL) {
            return s->last_error;
        }
        if (req->size == 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL, "BO size must be non-zero");
        }
        if (req->size > AURORA_IOCTL_MAX_BO_BYTES) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "BO size %llu exceeds bounded maximum %llu",
                (unsigned long long)req->size,
                (unsigned long long)AURORA_IOCTL_MAX_BO_BYTES);
        }
        if (!valid_cache_policy(req->cache_policy)) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "cache policy %u is reserved (valid: 0 default, 1 evict-first, "
                "2 no-allocate)",
                req->cache_policy);
        }
        int slot = find_free_bo_slot(s);
        if (slot < 0) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOMEM,
                "buffer-object table full (max %u)",
                AURORA_IOCTL_MAX_BUFFER_OBJECTS);
        }
        uint64_t alloc_size =
            (req->size + (uint64_t)SHIM_PAGE_BYTES - 1u) &
            ~((uint64_t)SHIM_PAGE_BYTES - 1u);
        if (alloc_size < req->size) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                         "BO size overflow");
        }
        uint64_t addr = 0u;
        rc = alloc_device_pages(s, alloc_size, &addr);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        uint32_t handle = next_nonzero_id(&s->next_bo_id);
        while (find_bo_any(s, handle) != NULL) {
            handle = next_nonzero_id(&s->next_bo_id);
        }
        struct shim_bo *bo = &s->bos[slot];
        memset(bo, 0, sizeof(*bo));
        bo->used = true;
        bo->id = handle;
        bo->domain = s->active_process_id;
        bo->addr = addr;
        bo->size = req->size;
        bo->reserved_size = alloc_size;
        bo->flags = req->hdr.flags;
        bo->cache_policy = req->cache_policy;
        bo->owner_context_id = req->context_id;
        req->handle = handle;
        req->gpu_addr = addr;
        req->alloc_size = alloc_size;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_BO_FREE: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_bo_free), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_bo_free *req =
            (struct aurora_ioctl_bo_free *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_bo *bo = require_live_bo(s, req->handle);
        if (bo == NULL) {
            return s->last_error;
        }
        if (bo_map_count(bo) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "BO handle %u has %u live CPU mapping(s)", bo->id,
                bo_map_count(bo));
        }
        if (bo->vm_count != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_BUSY,
                "BO handle %u is referenced by %u VM mapping(s)", bo->id,
                bo->vm_count);
        }
        release_device_pages(s, bo->addr, bo->reserved_size);
        memset(bo, 0, sizeof(*bo));
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_BO_QUERY: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_bo_query), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_bo_query *req =
            (struct aurora_ioctl_bo_query *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_bo *bo = require_live_bo(s, req->handle);
        if (bo == NULL) {
            return s->last_error;
        }
        req->flags = bo->flags;
        req->size = bo->size;
        req->alloc_size = bo->reserved_size;
        req->gpu_addr = bo->addr;
        req->context_id = bo->owner_context_id;
        req->cache_policy = bo->cache_policy;
        req->map_count = bo_map_count(bo);
        req->vm_count = bo->vm_count;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_BO_MMAP: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_bo_mmap), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_bo_mmap *req =
            (struct aurora_ioctl_bo_mmap *)arg;
        if ((rc = check_reserved(s, &req->reserved0, 1u)) != AURORA_IOCTL_OK ||
            (rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_bo *bo = require_live_bo(s, req->handle);
        if (bo == NULL) {
            return s->last_error;
        }
        if ((bo->flags & AURORA_IOCTL_BO_F_HOST_VISIBLE) == 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOSYS,
                "BO handle %u is device-only (HOST_VISIBLE flag not set)",
                bo->id);
        }
        if (req->size == 0u || (req->offset & (SHIM_PAGE_BYTES - 1u)) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "CPU mmap offset 0x%llx must be 4 KiB aligned and size "
                "nonzero",
                (unsigned long long)req->offset);
        }
        if (req->offset > bo->size || req->size > bo->size - req->offset) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "CPU mmap [0x%llx,+0x%llx) exceeds BO size %llu",
                (unsigned long long)req->offset,
                (unsigned long long)req->size,
                (unsigned long long)bo->size);
        }
        uint32_t maps = bo_map_count(bo);
        if (maps >= AURORA_IOCTL_MAX_BO_CPU_MAPS) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOMEM,
                "BO handle %u already has %u CPU mappings (max %u)", bo->id,
                maps, AURORA_IOCTL_MAX_BO_CPU_MAPS);
        }
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_BO_CPU_MAPS; i++) {
            const struct shim_bo_cpu_map *m = &bo->maps[i];
            if (!m->used) {
                continue;
            }
            if (req->offset < m->offset + m->size &&
                m->offset < req->offset + req->size) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_BUSY,
                    "CPU mmap [0x%llx,+0x%llx) overlaps existing mapping "
                    "[0x%llx,+0x%llx)",
                    (unsigned long long)req->offset,
                    (unsigned long long)req->size,
                    (unsigned long long)m->offset,
                    (unsigned long long)m->size);
            }
        }
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_BO_CPU_MAPS; i++) {
            if (!bo->maps[i].used) {
                bo->maps[i].used = true;
                bo->maps[i].offset = req->offset;
                bo->maps[i].size = req->size;
                req->mmap_offset = bo->addr + req->offset;
                req->map_count = maps + 1u;
                return AURORA_IOCTL_OK;
            }
        }
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                     "no free BO CPU mapping slot");
    }
    case AURORA_IOCTL_BO_MUNMAP: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_bo_munmap), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_bo_munmap *req =
            (struct aurora_ioctl_bo_munmap *)arg;
        if ((rc = check_reserved(s, &req->reserved0, 1u)) != AURORA_IOCTL_OK ||
            (rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_bo *bo = require_live_bo(s, req->handle);
        if (bo == NULL) {
            return s->last_error;
        }
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_BO_CPU_MAPS; i++) {
            struct shim_bo_cpu_map *m = &bo->maps[i];
            if (m->used && m->offset == req->offset &&
                m->size == req->size) {
                memset(m, 0, sizeof(*m));
                req->map_count = bo_map_count(bo);
                return AURORA_IOCTL_OK;
            }
        }
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_NOENT,
            "no CPU mapping at [0x%llx,+0x%llx) for BO handle %u",
            (unsigned long long)req->offset,
            (unsigned long long)req->size, bo->id);
    }
    case AURORA_IOCTL_VM_BIND: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_vm_bind),
                           AURORA_IOCTL_VM_F_ALLPERM, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_vm_bind *req =
            (struct aurora_ioctl_vm_bind *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
        }
        struct shim_bo *bo = require_live_bo(s, req->bo_handle);
        if (bo == NULL) {
            return s->last_error;
        }
        if (bo->owner_context_id != 0u &&
            bo->owner_context_id != ctx->id) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PERM,
                "private BO handle %u belongs to context %u, not context %u",
                bo->id, bo->owner_context_id, ctx->id);
        }
        uint32_t perm = req->hdr.flags != 0u ? req->hdr.flags
                                             : AURORA_IOCTL_VM_F_ALLPERM;
        if (!valid_cache_policy(req->cache_policy)) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "cache policy %u is reserved (valid: 0..2)",
                req->cache_policy);
        }
        if (req->vmid > 255u) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_RANGE,
                                         "VMID %u exceeds the 8-bit field",
                                         req->vmid);
        }
        uint32_t vmid = req->vmid != 0u
                            ? req->vmid
                            : (ctx->pt_root != 0u && ctx->vm_vmid != 0u
                                   ? ctx->vm_vmid
                                   : ctx->asid);
        if (req->size == 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL, "VM bind size must be non-zero");
        }
        if ((req->va & (SHIM_PAGE_BYTES - 1u)) != 0u ||
            (req->bo_offset & (SHIM_PAGE_BYTES - 1u)) != 0u ||
            (req->size & (SHIM_PAGE_BYTES - 1u)) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "VM va/bo_offset/size must be 4 KiB aligned");
        }
        if (req->va >= AURORA_IOCTL_VM_VA_LIMIT ||
            req->size > AURORA_IOCTL_VM_VA_LIMIT - req->va) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "VM range [0x%llx,+0x%llx) exceeds the 40-bit VA limit",
                (unsigned long long)req->va,
                (unsigned long long)req->size);
        }
        if (req->bo_offset > bo->size ||
            req->size > bo->size - req->bo_offset) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "VM range [offset 0x%llx,+0x%llx) exceeds BO size %llu",
                (unsigned long long)req->bo_offset,
                (unsigned long long)req->size,
                (unsigned long long)bo->size);
        }
        if (req->pt_size != 0u &&
            req->pt_size != AURORA_IOCTL_VM_PT_ROOT_BYTES) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "page-table root size %u is unsupported (only %u-byte Sv39 "
                "root pages)",
                req->pt_size, AURORA_IOCTL_VM_PT_ROOT_BYTES);
        }
        if (req->pt_root != 0u &&
            req->pt_size != AURORA_IOCTL_VM_PT_ROOT_BYTES) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "explicit pt_root requires pt_size == %u",
                AURORA_IOCTL_VM_PT_ROOT_BYTES);
        }
        if (req->pt_root != 0u) {
            if ((req->pt_root & (SHIM_PAGE_BYTES - 1u)) != 0u) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "pt_root 0x%llx is not 4 KiB aligned",
                    (unsigned long long)req->pt_root);
            }
            if (req->pt_root >= (uint64_t)SHIM_MEM_BYTES ||
                req->pt_root > (uint64_t)SHIM_MEM_BYTES - SHIM_PAGE_BYTES) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_FAULT,
                    "pt_root 0x%llx is outside the 256 MiB device image",
                    (unsigned long long)req->pt_root);
            }
        }
        if (ctx->pt_root != 0u) {
            if (req->pt_root != 0u && req->pt_root != ctx->pt_root) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_BUSY,
                    "context %u already uses page-table root 0x%llx",
                    ctx->id, (unsigned long long)ctx->pt_root);
            }
            if (vmid != ctx->vm_vmid) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_BUSY,
                    "context %u already uses VMID %u (requested %u)", ctx->id,
                    ctx->vm_vmid, vmid);
            }
            if (ctx->vm_mapping_count != 0u &&
                req->cache_policy != ctx->vm_cache_policy) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_BUSY,
                    "context %u VM mappings already use cache policy %u",
                    ctx->id, ctx->vm_cache_policy);
            }
        }
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_VM_MAPPINGS; i++) {
            const struct shim_vm_map *m = &ctx->vm_maps[i];
            if (!m->used) {
                continue;
            }
            if (req->va < m->va + m->size && m->va < req->va + req->size) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_BUSY,
                    "VM range [0x%llx,+0x%llx) overlaps mapping "
                    "[0x%llx,+0x%llx)",
                    (unsigned long long)req->va,
                    (unsigned long long)req->size,
                    (unsigned long long)m->va,
                    (unsigned long long)m->size);
            }
        }
        int map_slot = -1;
        for (int i = 0; i < (int)AURORA_IOCTL_MAX_VM_MAPPINGS; i++) {
            if (!ctx->vm_maps[i].used) {
                map_slot = i;
                break;
            }
        }
        if (map_slot < 0) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOMEM,
                "context %u VM mapping table full (max %u)", ctx->id,
                AURORA_IOCTL_MAX_VM_MAPPINGS);
        }
        uint64_t old_root = ctx->pt_root;
        uint32_t old_pt_size = ctx->pt_size;
        uint32_t old_vmid = ctx->vm_vmid;
        uint32_t old_policy = ctx->vm_cache_policy;
        bool old_enabled = ctx->vm_enabled;
        uint32_t old_map_count = ctx->vm_mapping_count;
        bool new_root = false;
        uint64_t root = ctx->pt_root;
        if (root == 0u) {
            if (req->pt_root != 0u) {
                rc = reserve_device_pages(s, req->pt_root, SHIM_PAGE_BYTES);
                if (rc != AURORA_IOCTL_OK) {
                    return rc;
                }
                root = req->pt_root;
            } else {
                rc = alloc_device_pages(s, SHIM_PAGE_BYTES, &root);
                if (rc != AURORA_IOCTL_OK) {
                    return rc;
                }
            }
            new_root = true;
        }
        struct vm_pt_txn txn;
        memset(&txn, 0, sizeof(txn));
        uint64_t bo_pa = bo->addr + req->bo_offset;
        rc = vm_install_range(s, ctx, &txn, root, req->va, bo_pa, req->size,
                              perm);
        if (rc != AURORA_IOCTL_OK) {
            vm_txn_rollback(s, &txn);
            if (new_root) {
                release_device_pages(s, root, SHIM_PAGE_BYTES);
            }
            return rc;
        }
        uint32_t bo_slot = (uint32_t)(bo - s->bos);
        struct shim_vm_map *m = &ctx->vm_maps[map_slot];
        memset(m, 0, sizeof(*m));
        m->used = true;
        m->va = req->va;
        m->size = req->size;
        m->bo_offset = req->bo_offset;
        m->bo_slot = bo_slot;
        m->flags = perm;
        m->cache_policy = req->cache_policy;
        ctx->pt_root = root;
        ctx->pt_size = AURORA_IOCTL_VM_PT_ROOT_BYTES;
        ctx->vm_vmid = vmid;
        ctx->vm_cache_policy = req->cache_policy;
        ctx->vm_mapping_count = old_map_count + 1u;
        ctx->vm_enabled = true;
        bo->vm_count++;
        rc = s->ops->vm_program(s, ctx);
        if (rc != AURORA_IOCTL_OK) {
            bo->vm_count--;
            memset(m, 0, sizeof(*m));
            ctx->pt_root = old_root;
            ctx->pt_size = old_pt_size;
            ctx->vm_vmid = old_vmid;
            ctx->vm_cache_policy = old_policy;
            ctx->vm_mapping_count = old_map_count;
            ctx->vm_enabled = old_enabled;
            vm_txn_rollback(s, &txn);
            if (new_root) {
                release_device_pages(s, root, SHIM_PAGE_BYTES);
            }
            return rc;
        }
        vm_txn_commit(ctx, &txn);
        req->pt_root = root;
        req->pt_size = AURORA_IOCTL_VM_PT_ROOT_BYTES;
        req->vmid = vmid;
        req->mapping_count = ctx->vm_mapping_count;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_VM_UNBIND: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_vm_unbind), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_vm_unbind *req =
            (struct aurora_ioctl_vm_unbind *)arg;
        if ((rc = check_reserved(s, &req->reserved0, 1u)) != AURORA_IOCTL_OK ||
            (rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
        }
        if (req->size == 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL, "VM unbind size must be non-zero");
        }
        if ((req->va & (SHIM_PAGE_BYTES - 1u)) != 0u ||
            (req->size & (SHIM_PAGE_BYTES - 1u)) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "VM unbind va/size must be 4 KiB aligned");
        }
        if (req->va >= AURORA_IOCTL_VM_VA_LIMIT ||
            req->size > AURORA_IOCTL_VM_VA_LIMIT - req->va) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "VM unbind range exceeds the 40-bit VA limit");
        }
        int map_slot = -1;
        for (int i = 0; i < (int)AURORA_IOCTL_MAX_VM_MAPPINGS; i++) {
            if (ctx->vm_maps[i].used && ctx->vm_maps[i].va == req->va &&
                ctx->vm_maps[i].size == req->size) {
                map_slot = i;
                break;
            }
        }
        if (map_slot < 0) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOENT,
                "no exact VM mapping [0x%llx,+0x%llx) in context %u",
                (unsigned long long)req->va,
                (unsigned long long)req->size, ctx->id);
        }
        struct shim_vm_map saved_map = ctx->vm_maps[map_slot];
        uint32_t old_count = ctx->vm_mapping_count;
        uint32_t old_policy = ctx->vm_cache_policy;
        bool old_enabled = ctx->vm_enabled;
        struct shim_bo *bo = NULL;
        if (saved_map.bo_slot < AURORA_IOCTL_MAX_BUFFER_OBJECTS) {
            bo = &s->bos[saved_map.bo_slot];
        }
        struct vm_pt_txn txn;
        memset(&txn, 0, sizeof(txn));
        rc = vm_clear_range(s, ctx, &txn, ctx->pt_root, req->va, req->size);
        if (rc != AURORA_IOCTL_OK) {
            vm_txn_rollback(s, &txn);
            return rc;
        }
        memset(&ctx->vm_maps[map_slot], 0, sizeof(ctx->vm_maps[map_slot]));
        ctx->vm_mapping_count = old_count - 1u;
        ctx->vm_enabled = ctx->vm_mapping_count != 0u;
        if (ctx->vm_mapping_count == 0u) {
            ctx->vm_cache_policy = 0u;
        }
        if (bo != NULL && bo->vm_count > 0u) {
            bo->vm_count--;
        }
        rc = s->ops->vm_program(s, ctx);
        if (rc != AURORA_IOCTL_OK) {
            if (bo != NULL) {
                bo->vm_count++;
            }
            vm_txn_rollback(s, &txn);
            ctx->vm_maps[map_slot] = saved_map;
            ctx->vm_mapping_count = old_count;
            ctx->vm_cache_policy = old_policy;
            ctx->vm_enabled = old_enabled;
            (void)s->ops->vm_program(s, ctx);
            return rc;
        }
        free(txn.saves);
        req->mapping_count = ctx->vm_mapping_count;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_VM_QUERY: {
        int rc = check_hdr(s, hdr, sizeof(struct aurora_ioctl_vm_query), 0u,
                           0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_vm_query *req =
            (struct aurora_ioctl_vm_query *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) {
            return rc;
        }
        struct shim_context *ctx = require_live_context(s, req->context_id);
        if (ctx == NULL) {
            return s->last_error;
        }
        req->state_flags = ctx->vm_mapping_count != 0u
                               ? AURORA_IOCTL_VM_STATE_ENABLED
                               : 0u;
        req->pt_root = ctx->pt_root;
        req->pt_size = ctx->pt_root != 0u ? ctx->pt_size : 0u;
        req->vmid = ctx->vm_vmid;
        req->asid = ctx->asid;
        req->cache_policy = ctx->vm_cache_policy;
        req->mapping_count = ctx->vm_mapping_count;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_PROC_CREATE: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_proc_create),
                              0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_proc_create *req =
            (struct aurora_ioctl_proc_create *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        if (s->active_process_id != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PERM,
                "PROC_CREATE requires the root/device process domain");
        }
        if (req->flags != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "PROC_CREATE flags 0x%x are reserved", req->flags);
        }
        if (req->owner_key == 0u || req->owner_key > 255u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "owner_key 0x%x must be nonzero and 8-bit", req->owner_key);
        }
        int slot = -1;
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_PROCESSES; i++) {
            if (!s->processes[i].used) {
                slot = (int)i;
                break;
            }
        }
        if (slot < 0) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOMEM,
                "process domain table full (max %u)",
                AURORA_IOCTL_MAX_PROCESSES);
        }
        struct shim_process *p = &s->processes[slot];
        memset(p, 0, sizeof(*p));
        p->used = true;
        p->id = (uint32_t)slot + 1u;
        p->owner_key = req->owner_key;
        p->generation = 1u;
        req->process_id = p->id;
        req->domain = p->id;
        req->generation = p->generation;
        req->state_flags = AURORA_IOCTL_PROC_F_ENABLED;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_PROC_DESTROY: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_proc_destroy),
                              0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_proc_destroy *req =
            (struct aurora_ioctl_proc_destroy *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        struct shim_process *p = proc_lookup(s, req->process_id);
        if (p == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown process domain %u",
                                         req->process_id);
        }
        if (s->active_process_id != 0u &&
            s->active_process_id != req->process_id) {
            shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM,
                                   req->process_id);
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PERM,
                "process domain %u may only destroy itself",
                s->active_process_id);
        }
        uint32_t id = req->process_id;
        destroy_domain_resources(s, id);
        memset(p, 0, sizeof(*p));
        if (s->active_process_id == id) {
            s->active_process_id = 0u;
        }
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_PROC_SELECT: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_proc_select),
                              0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_proc_select *req =
            (struct aurora_ioctl_proc_select *)arg;
        if ((rc = check_reserved(s, req->reserved, 3u)) != AURORA_IOCTL_OK) return rc;
        if (req->process_id == 0u) {
            s->active_process_id = 0u;
            return AURORA_IOCTL_OK;
        }
        if (proc_lookup(s, req->process_id) == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                         "unknown process domain %u",
                                         req->process_id);
        }
        if (s->active_process_id != 0u &&
            s->active_process_id != req->process_id) {
            shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM,
                                   req->process_id);
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PERM,
                "process domain %u cannot switch to domain %u",
                s->active_process_id, req->process_id);
        }
        s->active_process_id = req->process_id;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_PROC_QUERY: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_proc_query),
                              0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_proc_query *req =
            (struct aurora_ioctl_proc_query *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        uint32_t pid = req->process_id;
        struct shim_process *p = NULL;
        if (pid != 0u) {
            p = proc_lookup(s, pid);
            if (p == NULL) {
                return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                             "unknown process domain %u", pid);
            }
            if (s->active_process_id != 0u &&
                s->active_process_id != pid) {
                shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM, pid);
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_PERM,
                    "process domain %u may not query domain %u",
                    s->active_process_id, pid);
            }
        }
        uint32_t domain = pid;
        uint32_t contexts = 0u, queues = 0u, bos = 0u;
        uint32_t cpu_maps = 0u, vm_maps = 0u;
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_CONTEXTS; i++) {
            if (s->contexts[i].used && s->contexts[i].domain == domain) {
                contexts++;
                vm_maps += s->contexts[i].vm_mapping_count;
            }
        }
        for (unsigned i = 0; i < SHIM_MAX_QUEUE_SLOTS; i++) {
            if (s->queues[i].used && s->queues[i].domain == domain) {
                queues++;
            }
        }
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_BUFFER_OBJECTS; i++) {
            if (s->bos[i].used && s->bos[i].domain == domain) {
                bos++;
                for (unsigned m = 0; m < AURORA_IOCTL_MAX_BO_CPU_MAPS; m++) {
                    if (s->bos[i].maps[m].used) {
                        cpu_maps++;
                    }
                }
            }
        }
        req->domain = domain;
        req->owner_key = p != NULL ? p->owner_key : 0u;
        req->generation = p != NULL ? p->generation : 0u;
        req->state_flags = AURORA_IOCTL_PROC_F_ENABLED;
        req->fault_code = p != NULL ? p->fault_code : 0u;
        req->fault_count = p != NULL ? p->fault_count : 0u;
        req->fault_addr = p != NULL ? p->fault_addr : 0u;
        req->context_count = contexts;
        req->queue_count = queues;
        req->bo_count = bos;
        req->cpu_map_count = cpu_maps;
        req->vm_map_count = vm_maps;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_MSIX_CONFIG: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_msix_config),
                              AURORA_IOCTL_MSIX_F_SET_ROUTE |
                              AURORA_IOCTL_MSIX_F_SET_SRC_MASK |
                              AURORA_IOCTL_MSIX_F_CLEAR_FAULT, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_msix_config *req =
            (struct aurora_ioctl_msix_config *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        if ((rc = check_process_scope(s, req->process_id)) != AURORA_IOCTL_OK) {
            return rc;
        }
        if (req->vector >= AURORA_IOCTL_MAX_MSIX_VECTORS) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "MSI-X vector %u exceeds 0..%u", req->vector,
                AURORA_IOCTL_MAX_MSIX_VECTORS - 1u);
        }
        uint32_t v = req->vector;
        if (s->msix.vec_owner[v] != 0u &&
            s->msix.vec_owner[v] != req->process_id) {
            shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM, v);
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PERM,
                "MSI-X vector %u is owned by process domain %u", v,
                s->msix.vec_owner[v]);
        }
        if (req->enable > 1u || req->mask > 1u || req->enable_engine > 1u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "MSI-X enable/mask/enable_engine must be 0 or 1");
        }
        if ((req->address >> 32) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NOSYS,
                "64-bit MSI-X target is unsupported (32-bit target only)");
        }
        if (req->enable != 0u || req->address != 0u) {
            if (req->address == 0u || (req->address & 3u) != 0u) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_INVAL,
                    "MSI-X target 0x%llx must be nonzero and 4-byte aligned",
                    (unsigned long long)req->address);
            }
            if (req->address >= AURORA_IOCTL_MSI_ADDRESS_LIMIT) {
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_RANGE,
                    "MSI-X target 0x%llx must be below 0x%llx",
                    (unsigned long long)req->address,
                    (unsigned long long)AURORA_IOCTL_MSI_ADDRESS_LIMIT);
            }
        }
        if ((req->hdr.flags & AURORA_IOCTL_MSIX_F_SET_ROUTE) != 0u &&
            (req->src_route & ~0x3fffffffu) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "MSI-X src_route 0x%x has reserved bits set", req->src_route);
        }
        if ((req->hdr.flags & AURORA_IOCTL_MSIX_F_SET_SRC_MASK) != 0u &&
            (req->src_mask & ~0x3ffu) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "MSI-X src_mask 0x%x has reserved bits set", req->src_mask);
        }
        struct shim_msix old = s->msix;
        if (req->process_id != 0u && s->msix.vec_owner[v] == 0u) {
            s->msix.vec_owner[v] = req->process_id;
        }
        s->msix.initialized = true;
        s->msix.vec_addr[v] = (uint32_t)req->address;
        s->msix.vec_data[v] = req->data;
        if (req->enable != 0u) {
            s->msix.vec_enable |= 1u << v;
        } else {
            s->msix.vec_enable &= ~(1u << v);
        }
        if (req->mask != 0u) {
            s->msix.vec_mask |= 1u << v;
        } else {
            s->msix.vec_mask &= ~(1u << v);
        }
        s->msix.enabled = req->enable_engine != 0u;
        if ((req->hdr.flags & AURORA_IOCTL_MSIX_F_SET_ROUTE) != 0u) {
            s->msix.src_route = req->src_route & 0x3fffffffu;
        }
        if ((req->hdr.flags & AURORA_IOCTL_MSIX_F_SET_SRC_MASK) != 0u) {
            s->msix.src_mask = req->src_mask & 0x3ffu;
        }
        s->msix.clear_fault_req =
            (req->hdr.flags & AURORA_IOCTL_MSIX_F_CLEAR_FAULT) != 0u;
        struct shim_msix_result res;
        memset(&res, 0, sizeof(res));
        rc = s->ops->msix_config(s, req->vector, &res);
        s->msix.clear_fault_req = 0u;
        if (rc != AURORA_IOCTL_OK) {
            s->msix = old;
            return rc;
        }
        if (res.faults_delta != 0u) {
            s->msix = old;
            s->msix.faults += res.faults_delta;
            s->msix.last_fault = res.last_fault;
            s->msix.fault_addr_lo = res.fault_addr_lo;
            s->msix.fault_addr_hi = res.fault_addr_hi;
            s->msix.fault_data = res.fault_data;
            s->msix.fault_latched = true;
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "A2H_MV rejected MSI-X configuration: fault 0x%x",
                res.last_fault);
        }
        if ((req->hdr.flags & AURORA_IOCTL_MSIX_F_CLEAR_FAULT) != 0u) {
            s->msix.fault_latched = false;
            s->msix.last_fault = 0u;
            s->msix.fault_addr_lo = 0u;
            s->msix.fault_addr_hi = 0u;
            s->msix.fault_data = 0u;
        }
        s->msix.pending |= res.pending & 0xffu;
        req->status = msix_status_word(s);
        req->pending = s->msix.pending & 0xffu;
        req->delivered = s->msix.delivered_vec[v];
        req->delivered_vec = s->msix.delivered_vec[v];
        req->delivered_total = s->msix.delivered_total;
        req->faults = s->msix.faults;
        req->last_fault = s->msix.last_fault;
        req->fault_addr_lo = s->msix.fault_addr_lo;
        req->fault_addr_hi = s->msix.fault_addr_hi;
        req->fault_data = s->msix.fault_data;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_MSIX_ACK: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_msix_ack),
                              0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_msix_ack *req =
            (struct aurora_ioctl_msix_ack *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        if ((rc = check_process_scope(s, req->process_id)) != AURORA_IOCTL_OK) {
            return rc;
        }
        if (req->vector >= AURORA_IOCTL_MAX_MSIX_VECTORS) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "MSI-X vector %u exceeds 0..%u", req->vector,
                AURORA_IOCTL_MAX_MSIX_VECTORS - 1u);
        }
        if ((req->ack_mask & ~0xffu) != 0u) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_INVAL,
                "MSI-X ack mask 0x%x has reserved bits set", req->ack_mask);
        }
        if (s->msix.vec_owner[req->vector] != 0u &&
            s->msix.vec_owner[req->vector] != req->process_id) {
            shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM, req->vector);
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PERM,
                "MSI-X vector %u is owned by process domain %u",
                req->vector, s->msix.vec_owner[req->vector]);
        }
        for (uint32_t v = 0; v < AURORA_IOCTL_MAX_MSIX_VECTORS; v++) {
            if ((req->ack_mask & (1u << v)) == 0u) {
                continue;
            }
            if (s->msix.vec_owner[v] != 0u &&
                s->msix.vec_owner[v] != req->process_id) {
                shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM, v);
                return aurora_shim_set_error(
                    s, AURORA_IOCTL_ERR_PERM,
                    "MSI-X ack mask includes vector %u owned by process %u",
                    v, s->msix.vec_owner[v]);
            }
        }
        struct shim_msix old = s->msix;
        s->msix.pending &= ~(req->ack_mask & 0xffu);
        s->msix.sent &= ~(req->ack_mask & 0xffu);
        struct shim_msix_result res;
        memset(&res, 0, sizeof(res));
        rc = s->ops->msix_ack(s, req->vector, req->ack_mask, &res);
        if (rc != AURORA_IOCTL_OK) {
            s->msix = old;
            return rc;
        }
        if (res.faults_delta != 0u) {
            s->msix = old;
            s->msix.faults += res.faults_delta;
            s->msix.last_fault = res.last_fault;
            s->msix.fault_latched = true;
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_FAULT,
                "A2H_MV rejected MSI-X acknowledge: fault 0x%x",
                res.last_fault);
        }
        req->pending = s->msix.pending & 0xffu;
        req->delivered = s->msix.delivered_vec[req->vector];
        req->delivered_vec = s->msix.delivered_vec[req->vector];
        req->delivered_total = s->msix.delivered_total;
        req->faults = s->msix.faults;
        req->last_fault = s->msix.last_fault;
        req->fault_addr_lo = s->msix.fault_addr_lo;
        req->fault_addr_hi = s->msix.fault_addr_hi;
        req->fault_data = s->msix.fault_data;
        return AURORA_IOCTL_OK;
    }
    case AURORA_IOCTL_MSIX_QUERY: {
        int rc = check_hdr_v3(s, hdr, sizeof(struct aurora_ioctl_msix_query),
                              0u, 0u);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        struct aurora_ioctl_msix_query *req =
            (struct aurora_ioctl_msix_query *)arg;
        if ((rc = check_reserved(s, req->reserved, 2u)) != AURORA_IOCTL_OK) return rc;
        if ((rc = check_process_scope(s, req->process_id)) != AURORA_IOCTL_OK) {
            return rc;
        }
        if (req->vector >= AURORA_IOCTL_MAX_MSIX_VECTORS) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_RANGE,
                "MSI-X vector %u exceeds 0..%u", req->vector,
                AURORA_IOCTL_MAX_MSIX_VECTORS - 1u);
        }
        if (s->msix.vec_owner[req->vector] != 0u &&
            s->msix.vec_owner[req->vector] != req->process_id) {
            shim_note_domain_fault(s, AURORA_IOCTL_ERR_PERM, req->vector);
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PERM,
                "MSI-X vector %u is owned by process domain %u",
                req->vector, s->msix.vec_owner[req->vector]);
        }
        struct shim_msix_result res;
        memset(&res, 0, sizeof(res));
        rc = s->ops->msix_query(s, req->vector, &res);
        if (rc != AURORA_IOCTL_OK) {
            return rc;
        }
        if (res.faults_delta != 0u) {
            s->msix.faults += res.faults_delta;
            s->msix.last_fault = res.last_fault;
            s->msix.fault_latched = true;
        }
        fill_msix_outputs(s, req->vector, req);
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

int aurora_shim_bo_alloc(aurora_shim *s, uint32_t context_id, uint64_t size,
                         uint32_t flags, uint32_t cache_policy,
                         struct aurora_ioctl_bo_alloc *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_bo_alloc);
    out->hdr.flags = flags;
    out->context_id = context_id;
    out->size = size;
    out->cache_policy = cache_policy;
    return aurora_shim_ioctl(s, AURORA_IOCTL_BO_ALLOC, out);
}

int aurora_shim_bo_free(aurora_shim *s, uint32_t handle) {
    struct aurora_ioctl_bo_free req;
    FILL_HDR(&req, struct aurora_ioctl_bo_free);
    req.handle = handle;
    return aurora_shim_ioctl(s, AURORA_IOCTL_BO_FREE, &req);
}

int aurora_shim_bo_query(aurora_shim *s, uint32_t handle,
                         struct aurora_ioctl_bo_query *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_bo_query);
    out->handle = handle;
    return aurora_shim_ioctl(s, AURORA_IOCTL_BO_QUERY, out);
}

int aurora_shim_bo_mmap(aurora_shim *s, uint32_t handle, uint64_t offset,
                        uint64_t size, struct aurora_ioctl_bo_mmap *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_bo_mmap);
    out->handle = handle;
    out->offset = offset;
    out->size = size;
    return aurora_shim_ioctl(s, AURORA_IOCTL_BO_MMAP, out);
}

int aurora_shim_bo_munmap(aurora_shim *s, uint32_t handle, uint64_t offset,
                          uint64_t size,
                          struct aurora_ioctl_bo_munmap *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_bo_munmap);
    out->handle = handle;
    out->offset = offset;
    out->size = size;
    return aurora_shim_ioctl(s, AURORA_IOCTL_BO_MUNMAP, out);
}

int aurora_shim_vm_bind(aurora_shim *s, uint32_t context_id,
                        uint32_t bo_handle, uint64_t va, uint64_t bo_offset,
                        uint64_t size, uint32_t flags, uint32_t cache_policy,
                        uint32_t vmid, uint64_t pt_root, uint32_t pt_size,
                        struct aurora_ioctl_vm_bind *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_vm_bind);
    out->hdr.flags = flags;
    out->context_id = context_id;
    out->bo_handle = bo_handle;
    out->va = va;
    out->bo_offset = bo_offset;
    out->size = size;
    out->cache_policy = cache_policy;
    out->vmid = vmid;
    out->pt_root = pt_root;
    out->pt_size = pt_size;
    return aurora_shim_ioctl(s, AURORA_IOCTL_VM_BIND, out);
}

int aurora_shim_vm_unbind(aurora_shim *s, uint32_t context_id, uint64_t va,
                          uint64_t size,
                          struct aurora_ioctl_vm_unbind *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_vm_unbind);
    out->context_id = context_id;
    out->va = va;
    out->size = size;
    return aurora_shim_ioctl(s, AURORA_IOCTL_VM_UNBIND, out);
}

int aurora_shim_vm_query(aurora_shim *s, uint32_t context_id,
                         struct aurora_ioctl_vm_query *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR(out, struct aurora_ioctl_vm_query);
    out->context_id = context_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_VM_QUERY, out);
}

#define FILL_HDR_V3(ptr, type) \
    do { \
        memset((ptr), 0, sizeof(type)); \
        (ptr)->hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V3; \
        (ptr)->hdr.size = (uint32_t)sizeof(type); \
    } while (0)

int aurora_shim_get_version_v3(aurora_shim *s,
                               struct aurora_ioctl_version_v3 *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR_V3(out, struct aurora_ioctl_version_v3);
    return aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION_V3, out);
}

int aurora_shim_proc_create(aurora_shim *s, uint32_t owner_key,
                            uint32_t flags,
                            struct aurora_ioctl_proc_create *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR_V3(out, struct aurora_ioctl_proc_create);
    out->owner_key = owner_key;
    out->flags = flags;
    return aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, out);
}

int aurora_shim_proc_destroy(aurora_shim *s, uint32_t process_id) {
    struct aurora_ioctl_proc_destroy req;
    FILL_HDR_V3(&req, struct aurora_ioctl_proc_destroy);
    req.process_id = process_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_PROC_DESTROY, &req);
}

int aurora_shim_proc_select(aurora_shim *s, uint32_t process_id) {
    struct aurora_ioctl_proc_select req;
    FILL_HDR_V3(&req, struct aurora_ioctl_proc_select);
    req.process_id = process_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_PROC_SELECT, &req);
}

int aurora_shim_proc_query(aurora_shim *s, uint32_t process_id,
                           struct aurora_ioctl_proc_query *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR_V3(out, struct aurora_ioctl_proc_query);
    out->process_id = process_id;
    return aurora_shim_ioctl(s, AURORA_IOCTL_PROC_QUERY, out);
}

int aurora_shim_mqueue_create(aurora_shim *s, uint32_t context_id,
                              uint32_t ring_size, uint64_t ring_base,
                              uint32_t priority, uint32_t engine,
                              uint32_t flags, uint32_t owner, uint32_t vector,
                              struct aurora_ioctl_mqueue_create *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR_V3(out, struct aurora_ioctl_mqueue_create);
    out->hdr.flags = flags;
    out->context_id = context_id;
    out->ring_size = ring_size;
    out->ring_base = ring_base;
    out->priority = priority;
    out->engine = engine;
    out->owner = owner;
    out->vector = vector;
    return aurora_shim_ioctl(s, AURORA_IOCTL_MQUEUE_CREATE, out);
}

int aurora_shim_msix_config(aurora_shim *s, uint32_t process_id,
                            uint32_t vector, uint64_t address, uint32_t data,
                            uint32_t enable, uint32_t mask,
                            uint32_t enable_engine, uint32_t flags,
                            uint32_t src_route, uint32_t src_mask,
                            struct aurora_ioctl_msix_config *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR_V3(out, struct aurora_ioctl_msix_config);
    out->hdr.flags = flags;
    out->process_id = process_id;
    out->vector = vector;
    out->address = address;
    out->data = data;
    out->enable = enable;
    out->mask = mask;
    out->enable_engine = enable_engine;
    out->src_route = src_route;
    out->src_mask = src_mask;
    return aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, out);
}

int aurora_shim_msix_ack(aurora_shim *s, uint32_t process_id, uint32_t vector,
                         uint32_t ack_mask,
                         struct aurora_ioctl_msix_ack *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR_V3(out, struct aurora_ioctl_msix_ack);
    out->process_id = process_id;
    out->vector = vector;
    out->ack_mask = ack_mask;
    return aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_ACK, out);
}

int aurora_shim_msix_query(aurora_shim *s, uint32_t process_id,
                           uint32_t vector,
                           struct aurora_ioctl_msix_query *out) {
    if (out == NULL) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    FILL_HDR_V3(out, struct aurora_ioctl_msix_query);
    out->process_id = process_id;
    out->vector = vector;
    return aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_QUERY, out);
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
