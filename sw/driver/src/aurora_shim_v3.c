/*
 * Aurora driver ABI v3: process domains, multi-vector MSI-X, bounded NVM/root
 * of trust, scatter-gather multi-ring CQ model and extended service split.
 *
 * This file implements the deterministic mock/shim semantics and shared
 * request validation.  Real RTL evidence for the hardware-facing slices lives
 * in the directed full-RTL differentials documented in docs/driver-ioctl.md.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "aurora_shim_internal.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define V3_OK AURORA_IOCTL_OK
#define V3_ERR(c) (-(c))

static int v3_err(aurora_shim *s, int code, const char *fmt, ...) {
    if (s != NULL) {
        s->last_error = code;
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(s->last_error_string, sizeof(s->last_error_string), fmt, ap);
        va_end(ap);
    }
    return code;
}

static int v3_hdr(aurora_shim *s, const struct aurora_ioctl_hdr *h,
                  size_t size, uint32_t allowed_flags) {
    if (h->abi_version != AURORA_IOCTL_ABI_VERSION) {
        return v3_err(s, AURORA_IOCTL_ERR_PROTO,
                      "v3 ioctl requires abi_version %u (got %u)",
                      AURORA_IOCTL_ABI_VERSION, h->abi_version);
    }
    if (h->size != (uint32_t)size) {
        return v3_err(s, AURORA_IOCTL_ERR_PROTO,
                      "v3 ioctl structure size %u != %zu", h->size, size);
    }
    if (h->reserved != 0u) {
        return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                      "v3 ioctl header reserved field must be zero");
    }
    if ((h->flags & ~allowed_flags) != 0u) {
        return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                      "unknown v3 ioctl flags 0x%x", h->flags);
    }
    return V3_OK;
}

static int v3_reserved(aurora_shim *s, const uint32_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (p[i] != 0u) {
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "v3 reserved word %zu must be zero", i);
        }
    }
    return V3_OK;
}

static uint32_t v3_rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void v3_wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

/* ------------------------------------------------------------------------- */
/* Compact SHA-256 for the bounded NVM/root-of-trust mock                    */
/* ------------------------------------------------------------------------- */
static const uint32_t v3_k[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};
static uint32_t v3_rr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
static void v3_sha256(const uint8_t *msg, size_t len, uint32_t out[8]) {
    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                     0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    size_t total = ((len + 9u + 63u) / 64u) * 64u;
    for (size_t off = 0u; off < total; off += 64u) {
        uint8_t block[64];
        for (size_t i = 0u; i < 64u; i++) {
            size_t p = off + i;
            uint8_t b = 0u;
            if (p < len) b = msg[p];
            else if (p == len) b = 0x80u;
            else if (p >= total - 8u) {
                uint64_t bits = (uint64_t)len * 8u;
                b = (uint8_t)(bits >> (8u * (total - 1u - p)));
            }
            block[i] = b;
        }
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = ((uint32_t)block[i*4] << 24) | ((uint32_t)block[i*4+1] << 16) |
                   ((uint32_t)block[i*4+2] << 8) | block[i*4+3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = v3_rr(w[i-15],7)^v3_rr(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = v3_rr(w[i-2],17)^v3_rr(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],q=h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = v3_rr(e,6)^v3_rr(e,11)^v3_rr(e,25);
            uint32_t ch = (e&f)^(~e&g);
            uint32_t t1 = q + S1 + ch + v3_k[i] + w[i];
            uint32_t S0 = v3_rr(a,2)^v3_rr(a,13)^v3_rr(a,22);
            uint32_t maj = (a&b)^(a&c)^(b&c);
            uint32_t t2 = S0 + maj;
            q=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=q;
    }
    for (int i = 0; i < 8; i++) out[i] = h[i];
}

/* ------------------------------------------------------------------------- */
/* Firmware mailbox / update validation mock                                */
/* ------------------------------------------------------------------------- */
int aurora_shim_mock_fw_mailbox(aurora_shim *s, uint32_t op, uint32_t arg,
                                uint32_t *reply, uint32_t *fw_status) {
    uint32_t rep = 0u, st = 0u;
    switch (op) {
    case 0x01u: /* PING */
        rep = arg;
        break;
    case 0x02u: /* HEARTBEAT (dynamic nonzero) */
        rep = 1u;
        break;
    case 0x19u: /* IRQ_STATS */
        rep = 0u;
        break;
    case 0x1du: /* BOOT_INFO */
        rep = 0x00000074u;
        break;
    case 0x43u: { /* SCHED_QUERY: arg = field<<8 | queue */
        uint32_t id = arg & 0xffu;
        uint32_t field = (arg >> 8) & 0xffu;
        if (id >= AURORA_IOCTL_FW_SCHED_QUEUES ||
            field > AURORA_IOCTL_FW_MAX_SCHED_FIELD) {
            rep = 7u; /* QERR_DESC */
            st = 1u;
        } else {
            rep = field == 0u ? 0x000000F0u : 0u;
        }
        break;
    }
    case 0x83u: { /* SVC_QUERY: arg = svc<<24 | field<<16 */
        uint32_t svc = (arg >> 24) & 0xffu;
        uint32_t field = (arg >> 16) & 0xffu;
        if ((arg & 0xffffu) != 0u || svc > 1u || field > 8u) {
            rep = 1u;
            st = 1u;
        } else if (svc == 1u && field == 7u) {
            rep = 0x00007474u;
        } else {
            rep = 0u;
        }
        break;
    }
    case 0x61u: { /* SVC_UPDATE_CHECK: real firmware SHA-256 validation */
        uint32_t hdr = arg & 0x0ffffffcu;
        uint32_t status = 0u;
        if (hdr > AURORA_IOCTL_DEVICE_MEMORY_BYTES - 64u) {
            rep = 0xdead0061u;
            st = 1u;
            break;
        }
        const uint8_t *p = s->mem + (size_t)hdr;
        uint32_t magic = v3_rd32(p + 0u);
        uint32_t version = v3_rd32(p + 4u);
        uint32_t length = v3_rd32(p + 8u);
        uint32_t entry = v3_rd32(p + 12u);
        uint32_t checksum = v3_rd32(p + 16u);
        if (magic != 0x47505546u) {
            status = 1u; /* BAD_MAGIC */
        } else if (length == 0u || length > AURORA_IOCTL_FW_MAX_UPDATE_BYTES ||
                   (length & 3u) != 0u) {
            status = 2u; /* BAD_LENGTH */
        } else if (v3_rd32(p + 20u) != 0u || v3_rd32(p + 24u) != 0u ||
                   v3_rd32(p + 28u) != 0u) {
            status = 8u; /* BAD_HDR */
        } else if (((magic + version + length + entry) & 0xffffffffu) !=
                   checksum) {
            status = 3u; /* BAD_CHECKSUM */
        } else if (version <= 0x74u) {
            status = 5u; /* BAD_VERSION */
        } else if ((uint64_t)hdr + 64u + length >
                   AURORA_IOCTL_DEVICE_MEMORY_BYTES) {
            status = 2u;
        } else {
            uint32_t digest[8];
            v3_sha256(p + 64u, length, digest);
            for (unsigned i = 0; i < 8u; i++) {
                if (digest[i] != v3_rd32(p + 32u + 4u * i)) {
                    status = 4u; /* BAD_HASH */
                    break;
                }
            }
        }
        rep = (length << 16) | ((status & 0xffu) << 8) | 0x74u;
        st = status == 0u ? 0u : 1u;
        break;
    }
    default:
        rep = 0xdead0000u | op;
        st = 1u;
        break;
    }
    if (reply != NULL) *reply = rep;
    if (fw_status != NULL) *fw_status = st;
    return V3_OK;
}

/* ------------------------------------------------------------------------- */
/* Process/domain state                                                      */
/* ------------------------------------------------------------------------- */
static struct shim_process *proc_by_id(aurora_shim *s, uint32_t id) {
    if (s == NULL || id == 0u) return NULL;
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_PROCESSES; i++)
        if (s->procs[i].used && s->procs[i].id == id) return &s->procs[i];
    return NULL;
}
static struct shim_process *proc_by_context(aurora_shim *s, uint32_t ctx) {
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_PROCESSES; i++)
        if (s->procs[i].used && s->procs[i].context_id == ctx)
            return &s->procs[i];
    return NULL;
}
struct shim_process *aurora_shim_proc_for_context(aurora_shim *s,
                                                   uint32_t ctx) {
    return proc_by_context(s, ctx);
}
int aurora_shim_proc_check_queue(aurora_shim *s, uint32_t ctx_id,
                                 uint32_t slot, uint32_t owner) {
    struct shim_process *p = proc_by_context(s, ctx_id);
    if (p == NULL) return V3_OK;
    if (slot >= 8u || (p->queue_mask & (1u << slot)) == 0u)
        return v3_err(s, AURORA_IOCTL_ERR_PERM,
                      "queue slot %u is outside process %u queue mask",
                      slot, p->id);
    if (owner != 0u && owner != p->owner_key)
        return v3_err(s, AURORA_IOCTL_ERR_PERM,
                      "owner %u does not match process %u owner %u",
                      owner, p->id, p->owner_key);
    return V3_OK;
}

/* ------------------------------------------------------------------------- */
/* Multi-vector MSI-X model                                                  */
/* ------------------------------------------------------------------------- */
static bool v3_msix_addr_ok(uint64_t a) {
    return a != 0u && (a & 3u) == 0u && (a >> 32) == 0u &&
           a < AURORA_IOCTL_MSI_ADDRESS_LIMIT;
}
static void v3_msix_fault(aurora_shim *s, uint32_t code, uint32_t vec,
                          uint64_t addr, uint32_t data) {
    struct shim_msix *m = &s->msix;
    m->fault_latched = true;
    m->faults++;
    m->last_fault = ((code & 0xffu) << 24) | ((vec & 0xffu) << 16) |
                    (3u << 8) | 0x69u;
    m->fault_addr = addr & ((1ull << 40) - 1ull);
    m->fault_data = data;
    m->status = ((1u << 5) | ((m->vec_enable_mask != 0u) << 1) |
                 (m->engine_enable ? 1u : 0u));
}
static void v3_msix_refresh_status(aurora_shim *s) {
    struct shim_msix *m = &s->msix;
    uint32_t irq = (m->vec_pending & m->vec_enable_mask & ~m->vec_mask) != 0u;
    uint32_t eligible = (m->vec_pending & m->vec_enable_mask &
                         ~m->vec_mask & ~m->vec_sent) != 0u;
    m->status = (irq << 6) | ((m->fault_latched ? 1u : 0u) << 5) |
                ((m->engine_enable ? 1u : 0u)) |
                ((m->vec_enable_mask != 0u) << 1) |
                ((m->vec_pending != 0u) << 2) | ((eligible ? 1u : 0u) << 3);
}
static void v3_msix_try_deliver(aurora_shim *s) {
    struct shim_msix *m = &s->msix;
    if (!m->engine_enable) return;
    for (unsigned v = 0; v < AURORA_IOCTL_MAX_MSIX_VECTORS; v++) {
        uint32_t bit = 1u << v;
        if ((m->vec_pending & bit) == 0u) continue;
        if ((m->vec_enable_mask & bit) == 0u) continue;
        if ((m->vec_mask & bit) != 0u) continue;
        if ((m->vec_sent & bit) != 0u) continue;
        uint64_t a = m->address[v];
        if (!v3_msix_addr_ok(a) || a + 4u > AURORA_IOCTL_DEVICE_MEMORY_BYTES)
            continue;
        v3_wr32(s->mem + (size_t)a, m->data[v]);
        m->delivered[v]++;
        m->delivered_total++;
        m->vec_sent |= bit;
    }
    v3_msix_refresh_status(s);
}
void aurora_shim_v3_msix_event(aurora_shim *s, uint32_t source) {
    if (s == NULL) return;
    struct shim_msix *m = &s->msix;
    if (source >= AURORA_IOCTL_MAX_MSIX_SOURCES) return;
    if ((m->src_mask & (1u << source)) != 0u) return;
    uint32_t vec = (m->src_route >> (3u * source)) & 7u;
    m->vec_pending |= 1u << vec;
    m->status = (m->status & ~(0x7u << 8)) | (vec << 8) | (1u << 16);
    v3_msix_try_deliver(s);
}
static int v3_proc_required(aurora_shim *s, uint32_t pid) {
    if (pid == 0u) return V3_OK;
    if (proc_by_id(s, pid) == NULL)
        return v3_err(s, AURORA_IOCTL_ERR_NOENT,
                      "unknown process %u", pid);
    return V3_OK;
}

/* ------------------------------------------------------------------------- */
/* NVM/root-of-trust model                                                   */
/* ------------------------------------------------------------------------- */
#define NVM_F_VALID 0x1u
#define NVM_F_ACTIVE 0x2u
#define NVM_F_PENDING 0x4u
#define NVM_F_BOOT_OK 0x8u
#define NVM_F_PREPARED 0x10u
#define NVM_F_PAYLOAD 0x20u
#define NVM_F_VERIFIED 0x30u
#define NVM_F_COMMITTED 0x80u
#define NVM_MAGIC 0x47505553u
#define NVM_KEY0 0x4155524Fu
#define NVM_KEY1 0x524F4F54u
#define NVM_OK 0u
#define NVM_BAD_MAGIC 1u
#define NVM_BAD_LENGTH 2u
#define NVM_BAD_CHECKSUM 3u
#define NVM_BAD_HASH 4u
#define NVM_BAD_VERSION 5u
#define NVM_ROLLED_BACK 6u
#define NVM_BAD_HDR 8u
#define NVM_INCOMPLETE 9u
#define NVM_UNVERIFIED 10u
#define NVM_UNCOMMITTED 11u
#define NVM_RECOVERED 12u
#define NVM_NOT_READY 13u

static uint32_t nvm_active(const struct shim_nvm *n) {
    return n->active_slot & 1u;
}
static uint32_t nvm_verify_manifest(aurora_shim *s, uint64_t addr,
                                    uint32_t want_len, uint32_t *out_ver,
                                    uint32_t *out_digest) {
    if (addr > AURORA_IOCTL_DEVICE_MEMORY_BYTES ||
        addr + 128u > AURORA_IOCTL_DEVICE_MEMORY_BYTES)
        return NVM_BAD_HDR;
    const uint8_t *p = s->mem + (size_t)addr;
    uint32_t w[32];
    for (unsigned i = 0; i < 32u; i++) w[i] = v3_rd32(p + 4u * i);
    if (w[0] != NVM_MAGIC) return NVM_BAD_MAGIC;
    uint32_t ver = w[1], len = w[2];
    if (len == 0u || len > (16u * 1024u) || (len & 3u) != 0u ||
        (want_len != 0u && want_len != len))
        return NVM_BAD_LENGTH;
    if (addr + 128u + len > AURORA_IOCTL_DEVICE_MEMORY_BYTES)
        return NVM_BAD_LENGTH;
    if (w[6] != 0u || w[7] != 0u || w[5] >= ver ||
        w[16] != NVM_KEY0 || w[17] != NVM_KEY1)
        return NVM_BAD_HDR;
    uint32_t sig[8], dig[8];
    v3_sha256(p, 72u, sig);
    for (unsigned i = 0; i < 8u; i++)
        if (w[18u + i] != sig[i]) return NVM_BAD_HASH;
    v3_sha256(p + 128u, len, dig);
    for (unsigned i = 0; i < 8u; i++)
        if (w[8u + i] != dig[i]) return NVM_BAD_HASH;
    if (out_ver != NULL) *out_ver = ver;
    if (out_digest != NULL)
        for (unsigned i = 0; i < 8u; i++) out_digest[i] = w[8u + i];
    return NVM_OK;
}
static void nvm_power_cycle_boot(aurora_shim *s) {
    struct shim_nvm *n = &s->nvm;
    n->boot_count++;
    if (n->power_cut) {
        n->power_cut = 0u;
    }
    uint32_t target = nvm_active(n) ^ 1u;
    struct shim_nvm_slot *sl = &n->slots[target];
    uint32_t ph = sl->flags & 0x70u;
    if (sl->flags & NVM_F_COMMITTED) {
        if (sl->version <= n->floor) {
            sl->flags = 0u;
            n->last_status = NVM_BAD_VERSION;
            n->update_rejected++;
            n->downgrade_rejected++;
            return;
        }
        uint32_t old = nvm_active(n);
        n->slots[old].flags = NVM_F_VALID | NVM_F_BOOT_OK;
        sl->flags = NVM_F_VALID | NVM_F_ACTIVE | NVM_F_BOOT_OK;
        n->active_slot = target;
        if (sl->version > n->floor) n->floor = sl->version;
        n->last_status = (sl->flags & NVM_F_PENDING) ? NVM_RECOVERED : NVM_OK;
        n->last_version = sl->version;
        n->update_accepted++;
    } else if (sl->flags & NVM_F_VALID && ph != 0u) {
        sl->flags = 0u;
        n->last_status = (ph == NVM_F_PREPARED) ? NVM_INCOMPLETE :
                         (ph == NVM_F_PAYLOAD) ? NVM_UNVERIFIED :
                         NVM_UNCOMMITTED;
        n->last_version = sl->version;
        n->update_rejected++;
    } else {
        n->last_status = NVM_OK;
    }
}

/* ------------------------------------------------------------------------- */
/* Multi-ring scatter-gather CQ model                                        */
/* ------------------------------------------------------------------------- */
#define CQ_CAP_VALUE 0x00108401u
#define CQ_F_BIT(n) (1u << (n))

static bool cq_ring_cfg_ok(const struct shim_cq_ring *r) {
    uint64_t size = r->size;
    if (r->base == 0u || (r->base & 63u) != 0u || r->base >= 0x10000000ull)
        return false;
    if (size < 64u || size > 65536u || (size & (size - 1u)) != 0u)
        return false;
    return r->base + size <= 0x10000000ull;
}
static void cq_fault(aurora_shim *s, uint32_t code, uint32_t source,
                     uint32_t ring, uint32_t detail, uint64_t addr,
                     uint32_t data) {
    struct shim_cq *c = &s->cq;
    c->faults++;
    c->fault_latched = true;
    c->last_fault = ((detail & 0xffu) << 24) | ((ring & 0xffu) << 16) |
                    ((source & 0xffu) << 8) | (code & 0xffu);
    c->fault_addr = addr;
    c->fault_data = data;
}
static uint32_t cq_status_word(const struct shim_cq *c) {
    uint32_t irq_mask = 0u, full_mask = 0u;
    for (unsigned i = 0; i < 4u; i++) {
        if (c->rings[i].irq) irq_mask |= 1u << i;
        if (c->rings[i].full) full_mask |= 1u << i;
    }
    uint32_t any_irq = irq_mask != 0u;
    return (uint32_t)((c->enable ? 1u : 0u) | ((c->fault_latched ? 1u : 0u) << 2) |
        (any_irq << 3) | ((c->done ? 1u : 0u) << 4) |
        ((c->aborted ? 1u : 0u) << 5) | (irq_mask << 8) |
        (full_mask << 12) | ((c->last_ring & 3u) << 16) |
        ((c->last_ring_valid ? 1u : 0u) << 20));
}
static int cq_submit_mock(aurora_shim *s, struct aurora_ioctl_cq *req) {
    struct shim_cq *c = &s->cq;
    if (req->sg_count == 0u || req->sg_count > 16u) {
        cq_fault(s, 3u, 2u, 0u, 0u, req->sg_addr, req->sg_count);
        return V3_OK;
    }
    if (!c->enable) {
        cq_fault(s, 8u, 0u, 0u, 0u, req->sg_addr, 0u);
        return V3_OK;
    }
    if (c->fault_latched) {
        cq_fault(s, 11u, 0u, 0u, 0u, req->sg_addr, 0u);
        return V3_OK;
    }
    if ((req->sg_addr & 31u) != 0u || req->sg_addr >= 0x10000000ull ||
        req->sg_addr + (uint64_t)req->sg_count * 32u > 0x10000000ull ||
        req->sg_addr + (uint64_t)req->sg_count * 32u >
            AURORA_IOCTL_DEVICE_MEMORY_BYTES) {
        cq_fault(s, 3u, 2u, 0u, 0u, req->sg_addr, req->sg_count);
        return V3_OK;
    }
    c->done = false;
    c->aborted = false;
    c->submitted += req->sg_count;
    for (uint32_t e = 0; e < req->sg_count; e++) {
        uint64_t ea = req->sg_addr + (uint64_t)e * 32u;
        uint32_t w[8];
        for (unsigned i = 0; i < 8u; i++) w[i] = v3_rd32(s->mem + ea + 4u * i);
        uint32_t ring = w[0] & 3u;
        uint32_t flags = (w[0] >> 16) & 0x3u;
        uint32_t words = (w[0] >> 8) & 0xffu;
        if ((w[0] & 0xfcu) != 0u || (w[0] >> 18) != 0u || w[1] != 0u ||
            w[3] != 0u || w[4] != 0u || w[5] != 0u || w[6] != 0u ||
            w[7] != 0u || words == 0u || words > 8u) {
            cq_fault(s, 4u, 2u, ring, e, w[2], w[0]);
            return V3_OK;
        }
        struct shim_cq_ring *r = &c->rings[ring];
        if (!cq_ring_cfg_ok(r)) {
            cq_fault(s, 2u, 1u, ring, e, r->base, r->size);
            return V3_OK;
        }
        uint64_t src = (uint64_t)w[2] | ((uint64_t)w[3] << 32);
        if ((src & 3u) != 0u || src >= 0x10000000ull ||
            src + (uint64_t)words * 4u > 0x10000000ull ||
            src + (uint64_t)words * 4u > AURORA_IOCTL_DEVICE_MEMORY_BYTES) {
            cq_fault(s, 5u, 2u, ring, e, src, w[2]);
            return V3_OK;
        }
        uint32_t need = words * 4u;
        if ((uint64_t)r->tail + need > r->size) {
            r->full = true;
            cq_fault(s, 6u, 1u, ring, e, r->base + r->tail, need);
            return V3_OK;
        }
        for (uint32_t i = 0; i < words; i++) {
            uint32_t v = v3_rd32(s->mem + src + 4u * i);
            v3_wr32(s->mem + r->base + r->tail + 4u * i, v);
        }
        r->tail += need;
        r->count++;
        if (flags & 1u) r->irq = true;
        c->last_ring = ring;
        c->last_ring_valid = true;
        c->last_latency = need + 8u;
        if (flags & 2u) {
            c->aborted = true;
            return V3_OK;
        }
    }
    c->done = true;
    return V3_OK;
}

/* ------------------------------------------------------------------------- */
/* Service split model                                                       */
/* ------------------------------------------------------------------------- */
static void svc_record_accept(struct shim_svc *v, uint32_t svc, uint32_t op,
                              uint32_t arg) {
    v->accepts = (v->accepts + 1u) & 0xffu;
    v->last_accept = ((svc & 0xffu) << 16) | (op & 0xffu);
    v->last_accept_arg = arg;
    v->last_op = op & 0xffu;
    v->last_err = 0u;
}
static void svc_record_reject(struct shim_svc *v, uint32_t svc, uint32_t op,
                              uint32_t arg, uint32_t err, uint32_t source) {
    v->rejects = (v->rejects + 1u) & 0xffu;
    v->faults = (v->faults + 1u) & 0xffu;
    v->fault_latched = true;
    v->last_reject = ((svc & 0xffu) << 24) | ((source & 0xffu) << 16) |
                     ((err & 0xffu) << 8) | (op & 0xffu);
    v->last_reject_arg = arg;
    v->last_fault = ((source & 0xffu) << 24) | ((svc & 0xffu) << 16) |
                    ((op & 0xffu) << 8) | (err & 0xffu);
    v->last_op = op & 0xffu;
    v->last_err = err & 0xffu;
}
static uint32_t svc_state_word(const struct shim_svc *v) {
    return ((v->last_op & 0xffu) << 24) | ((v->last_err & 0xffu) << 16) |
           ((v->owner & 0xffu) << 8) | ((v->fault_latched ? 1u : 0u) << 2) |
           ((v->auth_pending ? 1u : 0u) << 1) | (v->locked ? 1u : 0u);
}
static uint32_t svc_counters_word(const struct shim_svc *v) {
    return ((v->auths & 0xffu) << 24) | ((v->faults & 0xffu) << 16) |
           ((v->rejects & 0xffu) << 8) | (v->accepts & 0xffu);
}
static uint32_t svc_query_field(aurora_shim *s, uint32_t svc, uint32_t field) {
    struct shim_svc *v = &s->svc[svc];
    switch (field) {
    case 0: return svc_state_word(v);
    case 1: return svc_counters_word(v);
    case 2: return v->last_accept;
    case 3: return v->last_accept_arg;
    case 4: return v->last_reject;
    case 5: return v->last_reject_arg;
    case 6: return v->last_fault;
    case 7:
        if (svc == AURORA_IOCTL_SVC_NVM)
            return ((s->nvm.active_slot & 0xffu) << 24) |
                   ((s->nvm.last_status & 0xffu) << 16) |
                   ((s->nvm.floor & 0xffu) << 8) |
                   ((s->nvm.slots[nvm_active(&s->nvm)].version) & 0xffu);
        if (svc == AURORA_IOCTL_SVC_PM)
            return 0u;
        if (svc == AURORA_IOCTL_SVC_SEC)
            return ((nvm_active(&s->nvm)) << 24) |
                   ((s->nvm.last_status & 0xffu) << 16) |
                   ((s->nvm.floor & 0xffu) << 8) |
                   ((s->nvm.slots[nvm_active(&s->nvm)].version) & 0xffu);
        return 0u;
    case 8: return v->last_auth;
    default: return 0xffffffffu;
    }
}

/* ------------------------------------------------------------------------- */
/* Public init                                                               */
/* ------------------------------------------------------------------------- */
void aurora_shim_v3_init(aurora_shim *s) {
    if (s == NULL) return;
    s->active_min_abi = AURORA_IOCTL_ABI_VERSION_V1;
    s->next_process_id = 1u;
    memset(s->procs, 0, sizeof(s->procs));
    memset(&s->msix, 0, sizeof(s->msix));
    s->msix.vec_mask = 0xffu;
    s->msix.src_mask = 0x3ffu;
    memset(&s->nvm, 0, sizeof(s->nvm));
    s->nvm.active_slot = 0u;
    s->nvm.floor = 0x74u;
    s->nvm.slots[0].flags = NVM_F_VALID | NVM_F_ACTIVE | NVM_F_BOOT_OK;
    s->nvm.slots[0].version = 0x74u;
    s->nvm.last_version = 0x74u;
    memset(&s->cq, 0, sizeof(s->cq));
    memset(s->svc, 0, sizeof(s->svc));
}

/* ------------------------------------------------------------------------- */
/* Dispatch                                                                  */
/* ------------------------------------------------------------------------- */
static int v3_proc(aurora_shim *s, uint32_t request, void *arg) {
    if (request == AURORA_IOCTL_PROC_CREATE) {
        struct aurora_ioctl_proc_create *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 4u);
        if (rc != V3_OK) return rc;
        struct shim_context *ctx = aurora_shim_live_context(s, r->context_id);
        if (ctx == NULL)
            return v3_err(s, AURORA_IOCTL_ERR_NOENT, "unknown context %u",
                          r->context_id);
        if (proc_by_context(s, r->context_id) != NULL)
            return v3_err(s, AURORA_IOCTL_ERR_BUSY,
                          "context %u already has a process domain",
                          r->context_id);
        if (r->owner_key == 0u || r->owner_key > 255u)
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "owner_key must be 1..255");
        if (r->queue_mask == 0u || (r->queue_mask & ~0xffu) != 0u)
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "queue_mask must be a nonzero 8-bit mask");
        if ((r->vector_mask & ~0xffu) != 0u)
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "vector_mask must be an 8-bit mask");
        if (r->mmio_size != 0u &&
            (r->mmio_size < 4u || r->mmio_size > 256u ||
             (r->mmio_size & 3u) != 0u || (r->mmio_base & 3u) != 0u ||
             r->mmio_base + r->mmio_size > 0x10000ull))
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "invalid bounded MMIO window");
        if (r->msi_size != 0u &&
            (r->msi_size < 4u ||
             r->msi_size > AURORA_IOCTL_MSI_ADDRESS_LIMIT ||
             (r->msi_size & 3u) != 0u || (r->msi_base & 3u) != 0u ||
             r->msi_base + r->msi_size > AURORA_IOCTL_MSI_ADDRESS_LIMIT))
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "invalid bounded MSI target aperture");
        int slot = -1;
        for (unsigned i = 0; i < AURORA_IOCTL_MAX_PROCESSES; i++)
            if (!s->procs[i].used) { slot = (int)i; break; }
        if (slot < 0)
            return v3_err(s, AURORA_IOCTL_ERR_NOMEM,
                          "process table full (max %u)",
                          AURORA_IOCTL_MAX_PROCESSES);
        struct shim_process *p = &s->procs[slot];
        memset(p, 0, sizeof(*p));
        p->used = true;
        p->id = s->next_process_id++;
        if (s->next_process_id == 0u) s->next_process_id = 1u;
        p->context_id = r->context_id;
        p->owner_key = r->owner_key;
        p->domain = ctx->hw_context;
        p->generation = 1u;
        p->queue_mask = r->queue_mask;
        p->vector_mask = r->vector_mask;
        p->state_flags = AURORA_IOCTL_PROC_F_ENABLED;
        p->mmio_base = r->mmio_base;
        p->mmio_size = r->mmio_size;
        p->msi_base = r->msi_base;
        p->msi_size = r->msi_size;
        r->process_id = p->id;
        r->domain = p->domain;
        r->generation = p->generation;
        r->state_flags = p->state_flags;
        return V3_OK;
    }
    if (request == AURORA_IOCTL_PROC_DESTROY) {
        struct aurora_ioctl_proc_destroy *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 3u);
        if (rc != V3_OK) return rc;
        struct shim_process *p = proc_by_id(s, r->process_id);
        if (p == NULL)
            return v3_err(s, AURORA_IOCTL_ERR_NOENT,
                          "unknown process %u", r->process_id);
        struct shim_context *ctx = aurora_shim_live_context(s, p->context_id);
        if (ctx != NULL && ctx->queue_id != 0u)
            return v3_err(s, AURORA_IOCTL_ERR_BUSY,
                          "process %u still owns a live queue", p->id);
        memset(p, 0, sizeof(*p));
        return V3_OK;
    }
    if (request == AURORA_IOCTL_PROC_QUERY) {
        struct aurora_ioctl_proc_query *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 4u);
        if (rc != V3_OK) return rc;
        struct shim_process *p = proc_by_id(s, r->process_id);
        if (p == NULL)
            return v3_err(s, AURORA_IOCTL_ERR_NOENT,
                          "unknown process %u", r->process_id);
        struct shim_context *ctx = aurora_shim_live_context(s, p->context_id);
        if (ctx == NULL)
            return v3_err(s, AURORA_IOCTL_ERR_NOENT,
                          "process context vanished");
        r->context_id = p->context_id;
        r->domain = p->domain;
        r->owner_key = p->owner_key;
        r->generation = p->generation;
        r->queue_mask = p->queue_mask;
        r->vector_mask = p->vector_mask;
        r->state_flags = p->state_flags | (ctx->faulted ? 0x100u : 0u);
        r->fault_code = ctx->fault_code;
        r->mmio_size = p->mmio_size;
        r->msi_size = p->msi_size;
        r->queue_count = ctx->queue_id != 0u ? 1u : 0u;
        r->mmio_base = p->mmio_base;
        r->msi_base = p->msi_base;
        r->submitted = ctx->timeline_seq;
        r->completed = ctx->completed_seq;
        r->fault_addr = ctx->fault_addr;
        return V3_OK;
    }
    if (request == AURORA_IOCTL_PROC_MMIO) {
        struct aurora_ioctl_proc_mmio *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, &r->reserved0, 1u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 2u);
        if (rc != V3_OK) return rc;
        struct shim_process *p = proc_by_id(s, r->process_id);
        if (p == NULL)
            return v3_err(s, AURORA_IOCTL_ERR_NOENT,
                          "unknown process %u", r->process_id);
        if (r->width != 4u || (r->offset & 3u) != 0u ||
            r->offset >= 0x10000ull || r->write > 1u)
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "invalid MMIO access width/offset/write");
        bool inwin = p->mmio_size != 0u && r->offset >= p->mmio_base &&
                     r->offset + 4u <= p->mmio_base + p->mmio_size;
        r->allowed = inwin ? 1u : 0u;
        if (!inwin) {
            r->status = 1u;
            return v3_err(s, AURORA_IOCTL_ERR_PERM,
                          "MMIO 0x%llx outside process %u window",
                          (unsigned long long)r->offset, p->id);
        }
        uint32_t idx = (uint32_t)((r->offset - p->mmio_base) / 4u);
        if (r->write) p->mmio_regs[idx] = (uint32_t)r->data;
        else r->data = p->mmio_regs[idx];
        r->status = 0u;
        return V3_OK;
    }
    return V3_ERR(9999);
}

static int v3_msix(aurora_shim *s, uint32_t request, void *arg) {
    if (request == AURORA_IOCTL_MSIX_CONFIG) {
        struct aurora_ioctl_msix_config *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r),
                        AURORA_IOCTL_MSIX_F_SET_ROUTE |
                        AURORA_IOCTL_MSIX_F_SET_SRC_MASK);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 2u);
        if (rc != V3_OK) return rc;
        if (r->vector >= AURORA_IOCTL_MAX_MSIX_VECTORS)
            return v3_err(s, AURORA_IOCTL_ERR_RANGE,
                          "vector %u out of range", r->vector);
        rc = v3_proc_required(s, r->process_id);
        if (rc != V3_OK) return rc;
        struct shim_msix *m = &s->msix;
        struct shim_process *p = r->process_id != 0u ?
            proc_by_id(s, r->process_id) : NULL;
        if (p != NULL) {
            if ((p->vector_mask & (1u << r->vector)) == 0u) {
                v3_msix_fault(s, 4u, r->vector, r->address, r->hdr.flags);
                return v3_err(s, AURORA_IOCTL_ERR_PERM,
                              "vector %u outside process vector mask",
                              r->vector);
            }
            if (p->msi_size != 0u &&
                (r->address < p->msi_base ||
                 r->address + 4u > p->msi_base + p->msi_size)) {
                v3_msix_fault(s, 2u, r->vector, r->address, r->address >> 32);
                return v3_err(s, AURORA_IOCTL_ERR_PERM,
                              "MSI target outside process aperture");
            }
        }
        if ((r->hdr.flags & AURORA_IOCTL_MSIX_F_SET_ROUTE) != 0u &&
            (r->src_route >> 30) != 0u) {
            v3_msix_fault(s, 1u, r->vector, r->address, r->src_route);
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "reserved source route bits");
        }
        if ((r->hdr.flags & AURORA_IOCTL_MSIX_F_SET_SRC_MASK) != 0u &&
            (r->src_mask >> 10) != 0u) {
            v3_msix_fault(s, 1u, r->vector, r->address, r->src_mask);
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "reserved source mask bits");
        }
        struct shim_msix old = s->msix;
        if (r->clear_fault) {
            m->fault_latched = false;
            m->last_fault = 0u;
            m->fault_addr = 0u;
            m->fault_data = 0u;
        }
        if (!v3_msix_addr_ok(r->address)) {
            v3_msix_fault(s, 2u, r->vector, r->address, (uint32_t)r->address);
            return v3_err(s, AURORA_IOCTL_ERR_FAULT,
                          "invalid MSI-X target address");
        }
        m->configured = true;
        m->address[r->vector] = r->address;
        m->data[r->vector] = r->data;
        if (r->enable) m->vec_enable_mask |= 1u << r->vector;
        else m->vec_enable_mask &= ~(1u << r->vector);
        if (r->mask) m->vec_mask |= 1u << r->vector;
        else m->vec_mask &= ~(1u << r->vector);
        if ((r->hdr.flags & AURORA_IOCTL_MSIX_F_SET_ROUTE) != 0u)
            m->src_route = r->src_route & 0x3fffffffu;
        if ((r->hdr.flags & AURORA_IOCTL_MSIX_F_SET_SRC_MASK) != 0u)
            m->src_mask = r->src_mask & 0x3ffu;
        m->engine_enable = r->enable_engine != 0u;
        if (s->ops != NULL && s->ops->msix_config != NULL) {
            struct shim_msix_result res;
            memset(&res, 0, sizeof(res));
            rc = s->ops->msix_config(s, r->vector, r->clear_fault != 0u, &res);
            if (rc != V3_OK) {
                s->msix = old;
                return rc;
            }
            if (res.faults_delta != 0u) {
                s->msix = old;
                s->msix.faults += res.faults_delta;
                s->msix.last_fault = res.last_fault;
                s->msix.fault_addr =
                    ((uint64_t)res.fault_addr_hi << 32) | res.fault_addr_lo;
                s->msix.fault_data = res.fault_data;
                s->msix.fault_latched = true;
                return v3_err(s, AURORA_IOCTL_ERR_FAULT,
                              "A2H_MV rejected MSI-X configuration: fault 0x%x",
                              res.last_fault);
            }
            m->vec_pending |= res.pending & 0xffu;
        } else {
            v3_msix_try_deliver(s);
        }
        v3_msix_refresh_status(s);
        r->status = m->status;
        r->pending = m->vec_pending;
        r->delivered = m->delivered[r->vector];
        r->delivered_total = m->delivered_total;
        r->faults = m->faults;
        r->last_fault = m->last_fault;
        r->fault_addr_lo = (uint32_t)(m->fault_addr & 0xffffffffu);
        r->fault_addr_hi = (uint32_t)(m->fault_addr >> 32);
        r->fault_data = m->fault_data;
        return V3_OK;
    }
    if (request == AURORA_IOCTL_MSIX_ACK) {
        struct aurora_ioctl_msix_ack *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 3u);
        if (rc != V3_OK) return rc;
        if (r->vector >= AURORA_IOCTL_MAX_MSIX_VECTORS)
            return v3_err(s, AURORA_IOCTL_ERR_RANGE, "vector out of range");
        rc = v3_proc_required(s, r->process_id);
        if (rc != V3_OK) return rc;
        struct shim_msix *m = &s->msix;
        struct shim_msix old = *m;
        m->vec_pending &= ~r->ack_mask;
        m->vec_sent &= ~r->ack_mask;
        if (s->ops != NULL && s->ops->msix_ack != NULL) {
            struct shim_msix_result res;
            memset(&res, 0, sizeof(res));
            rc = s->ops->msix_ack(s, r->vector, r->ack_mask, &res);
            if (rc != V3_OK) {
                *m = old;
                return rc;
            }
            if (res.faults_delta != 0u) {
                *m = old;
                m->faults += res.faults_delta;
                m->last_fault = res.last_fault;
                m->fault_addr =
                    ((uint64_t)res.fault_addr_hi << 32) | res.fault_addr_lo;
                m->fault_data = res.fault_data;
                m->fault_latched = true;
                return v3_err(s, AURORA_IOCTL_ERR_FAULT,
                              "A2H_MV rejected MSI-X acknowledge: fault 0x%x",
                              res.last_fault);
            }
        }
        v3_msix_refresh_status(s);
        r->pending = m->vec_pending;
        r->delivered = m->delivered[r->vector];
        r->delivered_total = m->delivered_total;
        r->faults = m->faults;
        r->last_fault = m->last_fault;
        return V3_OK;
    }
    if (request == AURORA_IOCTL_MSIX_QUERY) {
        struct aurora_ioctl_msix_query *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 2u);
        if (rc != V3_OK) return rc;
        if (r->vector >= AURORA_IOCTL_MAX_MSIX_VECTORS)
            return v3_err(s, AURORA_IOCTL_ERR_RANGE, "vector out of range");
        rc = v3_proc_required(s, r->process_id);
        if (rc != V3_OK) return rc;
        struct shim_msix *m = &s->msix;
        if (s->ops != NULL && s->ops->msix_query != NULL) {
            struct shim_msix_result res;
            memset(&res, 0, sizeof(res));
            rc = s->ops->msix_query(s, r->vector, &res);
            if (rc != V3_OK) return rc;
            if (res.faults_delta != 0u) {
                m->faults += res.faults_delta;
                m->last_fault = res.last_fault;
                m->fault_addr =
                    ((uint64_t)res.fault_addr_hi << 32) | res.fault_addr_lo;
                m->fault_data = res.fault_data;
                m->fault_latched = true;
            }
        }
        v3_msix_refresh_status(s);
        r->address = m->address[r->vector];
        r->data = m->data[r->vector];
        r->vec_enable_mask = m->vec_enable_mask;
        r->vec_mask = m->vec_mask;
        r->src_route = m->src_route;
        r->src_mask = m->src_mask;
        r->pending = m->vec_pending;
        r->delivered = m->delivered[r->vector];
        r->delivered_total = m->delivered_total;
        r->status = m->status;
        r->faults = m->faults;
        r->last_fault = m->last_fault;
        r->fault_addr_lo = (uint32_t)(m->fault_addr & 0xffffffffu);
        r->fault_addr_hi = (uint32_t)(m->fault_addr >> 32);
        r->fault_data = m->fault_data;
        return V3_OK;
    }
    return V3_ERR(9999);
}

static int v3_nvm(aurora_shim *s, uint32_t request, void *arg) {
    if (request != AURORA_IOCTL_NVM) return V3_ERR(9999);
    struct aurora_ioctl_nvm *r = arg;
    int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
    if (rc != V3_OK) return rc;
    rc = v3_reserved(s, &r->reserved0, 1u);
    if (rc != V3_OK) return rc;
    rc = v3_reserved(s, r->reserved, 2u);
    if (rc != V3_OK) return rc;
    struct shim_nvm *n = &s->nvm;
    r->active_slot = nvm_active(n);
    r->version = n->slots[nvm_active(n)].version;
    r->floor = n->floor;
    r->fault_code = n->last_status;
    r->boot_count = n->boot_count;
    memcpy(r->digest, n->slots[nvm_active(n)].digest, sizeof(r->digest));
    memcpy(r->signature, n->slots[nvm_active(n)].signature,
           sizeof(r->signature));
    switch (r->command) {
    case AURORA_IOCTL_NVM_CMD_INFO:
        r->status = NVM_OK;
        return V3_OK;
    case AURORA_IOCTL_NVM_CMD_ERASE: {
        if (r->slot >= 2u)
            return v3_err(s, AURORA_IOCTL_ERR_RANGE, "NVM slot out of range");
        if (r->slot == nvm_active(n)) {
            r->status = NVM_NOT_READY;
            n->last_status = NVM_NOT_READY;
            return v3_err(s, AURORA_IOCTL_ERR_BUSY,
                          "cannot erase the active NVM slot");
        }
        memset(&n->slots[r->slot], 0, sizeof(n->slots[r->slot]));
        r->status = NVM_OK;
        return V3_OK;
    }
    case AURORA_IOCTL_NVM_CMD_SIGN_VERIFY: {
        uint32_t ver = 0u, dig[8];
        uint32_t st = nvm_verify_manifest(s, r->addr, (uint32_t)r->length,
                                          &ver, dig);
        if (st == NVM_OK && ver <= n->floor) st = NVM_BAD_VERSION;
        r->status = st;
        r->version = ver;
        memcpy(r->digest, dig, sizeof(dig));
        if (st != NVM_OK)
            return v3_err(s, AURORA_IOCTL_ERR_FAULT, "NVM signature/hash reject");
        return V3_OK;
    }
    case AURORA_IOCTL_NVM_CMD_PROGRAM: {
        uint32_t target = nvm_active(n) ^ 1u;
        if (r->slot != 0u && r->slot != target)
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "NVM program target must be the inactive slot");
        uint32_t ver = 0u, dig[8];
        uint32_t st = nvm_verify_manifest(s, r->addr, (uint32_t)r->length,
                                          &ver, dig);
        if (st == NVM_OK && ver <= n->floor) st = NVM_BAD_VERSION;
        if (st == NVM_OK) {
            struct shim_nvm_slot *sl = &n->slots[target];
            memset(sl, 0, sizeof(*sl));
            sl->version = ver;
            sl->length = (uint32_t)r->length;
            sl->addr = (uint32_t)r->addr + 128u;
            sl->floor_min = v3_rd32(s->mem + (size_t)r->addr + 20u);
            memcpy(sl->digest, dig, sizeof(dig));
            const uint8_t *p = s->mem + (size_t)r->addr;
            for (unsigned i = 0; i < 8u; i++)
                sl->signature[i] = v3_rd32(p + 72u + 4u * i);
            if (n->power_cut) {
                sl->flags = NVM_F_VALID | NVM_F_PREPARED;
                n->power_cut = 0u;
            } else {
                sl->flags = NVM_F_VALID | NVM_F_PENDING | NVM_F_COMMITTED |
                            NVM_F_VERIFIED;
                n->update_accepted++;
            }
            n->last_status = NVM_OK;
            n->last_version = ver;
        } else {
            n->update_rejected++;
            if (st == NVM_BAD_VERSION) n->downgrade_rejected++;
        }
        r->status = st;
        if (st != NVM_OK)
            return v3_err(s, AURORA_IOCTL_ERR_FAULT, "NVM program reject %u", st);
        return V3_OK;
    }
    case AURORA_IOCTL_NVM_CMD_BOOT:
    case AURORA_IOCTL_NVM_CMD_RECOVER:
        nvm_power_cycle_boot(s);
        r->active_slot = nvm_active(n);
        r->version = n->slots[nvm_active(n)].version;
        r->floor = n->floor;
        r->fault_code = n->last_status;
        r->boot_count = n->boot_count;
        memcpy(r->digest, n->slots[nvm_active(n)].digest, sizeof(r->digest));
        r->status = n->last_status;
        return n->last_status == NVM_OK || n->last_status == NVM_RECOVERED ?
               V3_OK : AURORA_IOCTL_ERR_FAULT;
    case AURORA_IOCTL_NVM_CMD_POWER_CUT:
        n->power_cut = 1u;
        r->status = NVM_OK;
        return V3_OK;
    case AURORA_IOCTL_NVM_CMD_TORN_WRITE: {
        if (r->slot >= 2u || r->slot == nvm_active(n))
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "torn-write injection requires inactive slot");
        n->slots[r->slot].flags = NVM_F_VALID | NVM_F_PAYLOAD;
        n->slots[r->slot].version = n->floor + 1u;
        r->status = NVM_OK;
        return V3_OK;
    }
    default:
        return v3_err(s, AURORA_IOCTL_ERR_NOSYS,
                      "unsupported NVM command %u", r->command);
    }
}

static int v3_cq(aurora_shim *s, uint32_t request, void *arg) {
    if (request != AURORA_IOCTL_CQ) return V3_ERR(9999);
    struct aurora_ioctl_cq *r = arg;
    int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
    if (rc != V3_OK) return rc;
    rc = v3_reserved(s, r->reserved, 2u);
    if (rc != V3_OK) return rc;
    struct shim_cq *c = &s->cq;
    if (r->command == AURORA_IOCTL_CQ_CMD_INFO) {
        r->cap = CQ_CAP_VALUE;
        r->status = cq_status_word(c);
        r->faults = c->faults;
        r->last_fault = c->last_fault;
        r->fault_data = c->fault_data;
        r->fault_addr = c->fault_addr;
        r->submitted = c->submitted;
        r->last_latency = c->last_latency;
        return V3_OK;
    }
    switch (r->command) {
    case AURORA_IOCTL_CQ_CMD_ENABLE:
        c->enable = (r->flags & AURORA_IOCTL_CQ_F_ENABLE) != 0u;
        c->irq_enable = (r->flags & AURORA_IOCTL_CQ_F_IRQ_ENABLE) != 0u;
        break;
    case AURORA_IOCTL_CQ_CMD_CONFIG_RING:
        if (r->ring >= 4u)
            return v3_err(s, AURORA_IOCTL_ERR_RANGE, "CQ ring out of range");
        if (r->ring_base == 0u || (r->ring_base & 63u) != 0u ||
            r->ring_size < 64u || r->ring_size > 65536u ||
            (r->ring_size & (r->ring_size - 1u)) != 0u ||
            r->ring_base + r->ring_size > 0x10000000ull)
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "invalid CQ ring base/size");
        c->rings[r->ring].base = r->ring_base;
        c->rings[r->ring].size = r->ring_size;
        break;
    case AURORA_IOCTL_CQ_CMD_WIPE_RING:
        if (r->ring >= 4u)
            return v3_err(s, AURORA_IOCTL_ERR_RANGE, "CQ ring out of range");
        memset(&c->rings[r->ring], 0, sizeof(c->rings[r->ring]));
        break;
    case AURORA_IOCTL_CQ_CMD_WIPE_ALL:
        for (unsigned i = 0; i < 4u; i++)
            memset(&c->rings[i], 0, sizeof(c->rings[i]));
        break;
    case AURORA_IOCTL_CQ_CMD_RESET:
        memset(c, 0, sizeof(*c));
        break;
    case AURORA_IOCTL_CQ_CMD_CLEAR_FAULT:
        c->fault_latched = false;
        c->last_fault = 0u;
        c->fault_addr = 0u;
        c->fault_data = 0u;
        break;
    case AURORA_IOCTL_CQ_CMD_CLEAR_IRQ:
        for (unsigned i = 0; i < 4u; i++) c->rings[i].irq = false;
        break;
    case AURORA_IOCTL_CQ_CMD_ABORT:
        c->aborted = true;
        c->done = false;
        break;
    case AURORA_IOCTL_CQ_CMD_SUBMIT:
        cq_submit_mock(s, r);
        break;
    case AURORA_IOCTL_CQ_CMD_GET_STATE:
        if (r->ring >= 4u)
            return v3_err(s, AURORA_IOCTL_ERR_RANGE, "CQ ring out of range");
        r->ring_tail = c->rings[r->ring].tail;
        r->ring_count = c->rings[r->ring].count;
        break;
    default:
        return v3_err(s, AURORA_IOCTL_ERR_NOSYS,
                      "unsupported CQ command %u", r->command);
    }
    if (r->ring < 4u) {
        r->ring_base = c->rings[r->ring].base;
        r->ring_size = c->rings[r->ring].size;
        r->ring_tail = c->rings[r->ring].tail;
        r->ring_count = c->rings[r->ring].count;
    }
    r->status = cq_status_word(c);
    r->faults = c->faults;
    r->last_fault = c->last_fault;
    r->fault_addr = c->fault_addr;
    r->fault_data = c->fault_data;
    r->submitted = c->submitted;
    r->last_latency = c->last_latency;
    r->cap = CQ_CAP_VALUE;
    return V3_OK;
}

static int v3_svc(aurora_shim *s, uint32_t request, void *arg) {
    if (request != AURORA_IOCTL_SVC) return V3_ERR(9999);
    struct aurora_ioctl_svc *r = arg;
    int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
    if (rc != V3_OK) return rc;
    rc = v3_reserved(s, r->reserved, 4u);
    if (rc != V3_OK) return rc;
    if (r->service >= 4u)
        return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                      "service id %u out of range", r->service);
    bool ext = r->opcode >= AURORA_IOCTL_SVC_EXT_CLAIM &&
               r->opcode <= AURORA_IOCTL_SVC_EXT_CAP;
    if (r->opcode == AURORA_IOCTL_SVC_EXT_CAP) {
        r->reply = AURORA_IOCTL_SVC_EXT_CAP_VALUE;
        r->status = 0u;
        r->fault_code = 0u;
        return V3_OK;
    }
    if (ext && r->service < 2u)
        return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                      "extended control requires service 2 or 3");
    if (!ext && r->service >= 2u)
        return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                      "legacy control accepts service 0 or 1 only");
    struct shim_svc *v = &s->svc[r->service];
    uint32_t op = r->opcode;
    uint32_t base = ext ? AURORA_IOCTL_SVC_EXT_CLAIM : AURORA_IOCTL_SVC_CLAIM;
    if (op < base || op > base + 4u)
        return v3_err(s, AURORA_IOCTL_ERR_NOSYS,
                      "unsupported service opcode 0x%x", op);
    uint32_t sub = op - base;
    uint32_t err = 0u;
    if (sub == 0u) { /* claim */
        if (r->owner == 0u) err = 1u;
        else if (v->locked) err = 2u;
        else {
            v->locked = true;
            v->owner = r->owner;
            v->auth_pending = false;
            v->last_op = op;
            v->last_err = 0u;
        }
    } else if (sub == 1u || sub == 2u) { /* auth / release */
        if (r->owner == 0u) err = 1u;
        else if (!v->locked) err = 3u;
        else if (r->owner != v->owner) err = 4u;
        if (sub == 1u)
            v->last_auth = ((r->service & 0xffu) << 24) |
                           ((r->owner & 0xffu) << 8) | err;
        if (err == 0u) {
            if (sub == 1u) {
                v->auth_pending = true;
                v->auths = (v->auths + 1u) & 0xffu;
            } else {
                v->locked = false;
                v->owner = 0u;
                v->auth_pending = false;
            }
            v->last_op = op;
            v->last_err = 0u;
        }
    } else if (sub == 3u) { /* query */
        if (r->field > 8u) err = 1u;
        else {
            r->reply = svc_query_field(s, r->service, r->field);
            r->status = 0u;
            r->fault_code = 0u;
            return V3_OK;
        }
    } else { /* clear */
        if (v->locked && r->owner != v->owner) err = 4u;
        else {
            uint32_t lk = v->locked ? 1u : 0u, ow = v->owner;
            memset(v, 0, sizeof(*v));
            v->locked = lk != 0u;
            v->owner = ow;
            r->reply = 0u;
            r->status = 0u;
            r->fault_code = 0u;
            return V3_OK;
        }
    }
    if (err != 0u)
        svc_record_reject(v, r->service, op, r->arg, err, 0u);
    else if (sub == 1u)
        svc_record_accept(v, r->service, op, r->arg);
    r->reply = err;
    r->status = err != 0u ? 1u : 0u;
    r->fault_code = err;
    return err == 0u ? V3_OK : AURORA_IOCTL_ERR_FAULT;
}

static int v3_fw(aurora_shim *s, uint32_t request, void *arg) {
    if (request == AURORA_IOCTL_FW_QUERY) {
        struct aurora_ioctl_fw_query *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 4u);
        if (rc != V3_OK) return rc;
        if (r->query > AURORA_IOCTL_FW_QUERY_MAX)
            return v3_err(s, AURORA_IOCTL_ERR_RANGE,
                          "firmware query %u out of range", r->query);
        uint32_t op = 0u, op_arg = r->arg;
        switch (r->query) {
        case AURORA_IOCTL_FW_QUERY_PING:
            op = 0x01u;
            break;
        case AURORA_IOCTL_FW_QUERY_HEARTBEAT:
            if (op_arg != 0u)
                return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                              "heartbeat query requires arg 0");
            op = 0x02u;
            break;
        case AURORA_IOCTL_FW_QUERY_BOOT_INFO:
            if (op_arg != 0u)
                return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                              "boot-info query requires arg 0");
            op = 0x1du;
            break;
        case AURORA_IOCTL_FW_QUERY_IRQ_STATS:
            if (op_arg != 0u)
                return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                              "irq-stats query requires arg 0");
            op = 0x19u;
            break;
        case AURORA_IOCTL_FW_QUERY_SCHED: {
            uint32_t queue = op_arg & 0xffu;
            uint32_t field = (op_arg >> 8) & 0xffu;
            if ((op_arg >> 16) != 0u)
                return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                              "sched query arg 0x%x has reserved bits",
                              op_arg);
            if (queue >= AURORA_IOCTL_FW_SCHED_QUEUES ||
                field > AURORA_IOCTL_FW_MAX_SCHED_FIELD)
                return v3_err(s, AURORA_IOCTL_ERR_RANGE,
                              "sched query queue/field out of range");
            op = 0x43u;
            break;
        }
        case AURORA_IOCTL_FW_QUERY_SERVICE: {
            uint32_t svc = (op_arg >> 24) & 0xffu;
            uint32_t field = (op_arg >> 16) & 0xffu;
            if ((op_arg & 0xffffu) != 0u)
                return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                              "service query arg 0x%x has reserved bits",
                              op_arg);
            if (svc > AURORA_IOCTL_FW_SVC_SEC ||
                field > AURORA_IOCTL_FW_MAX_SVC_FIELD)
                return v3_err(s, AURORA_IOCTL_ERR_RANGE,
                              "service query id/field out of range");
            op = 0x83u;
            break;
        }
        default:
            return v3_err(s, AURORA_IOCTL_ERR_RANGE,
                          "unsupported firmware query %u", r->query);
        }
        if (s->ops == NULL || s->ops->fw_mailbox == NULL)
            return v3_err(s, AURORA_IOCTL_ERR_NOSYS,
                          "firmware mailbox transport unavailable");
        uint32_t reply = 0u, fw_status = 0u;
        rc = s->ops->fw_mailbox(s, op, op_arg, &reply, &fw_status);
        if (rc != V3_OK) return rc;
        r->reply = reply;
        r->fw_status = fw_status;
        return V3_OK;
    }
    if (request == AURORA_IOCTL_FW_UPDATE_VALIDATE) {
        struct aurora_ioctl_fw_update_validate *r = arg;
        int rc = v3_hdr(s, &r->hdr, sizeof(*r), 0u);
        if (rc != V3_OK) return rc;
        rc = v3_reserved(s, r->reserved, 3u);
        if (rc != V3_OK) return rc;
        uint64_t addr = (uint64_t)r->header_addr_lo |
                        ((uint64_t)r->header_addr_hi << 32);
        if ((addr & 3u) != 0u)
            return v3_err(s, AURORA_IOCTL_ERR_INVAL,
                          "update header address 0x%llx is not 4-byte aligned",
                          (unsigned long long)addr);
        if (addr > AURORA_IOCTL_DEVICE_MEMORY_BYTES - 64u)
            return v3_err(s, AURORA_IOCTL_ERR_FAULT,
                          "update header 0x%llx is outside device image",
                          (unsigned long long)addr);
        uint32_t length = v3_rd32(s->mem + (size_t)addr + 8u);
        r->length = length;
        if (length != 0u && length <= AURORA_IOCTL_FW_MAX_UPDATE_BYTES &&
            (length & 3u) == 0u &&
            addr + 64u + (uint64_t)length >
                AURORA_IOCTL_DEVICE_MEMORY_BYTES)
            return v3_err(s, AURORA_IOCTL_ERR_FAULT,
                          "update payload 0x%llx/+%u exceeds device image",
                          (unsigned long long)addr, length);
        if (s->ops == NULL || s->ops->fw_mailbox == NULL)
            return v3_err(s, AURORA_IOCTL_ERR_NOSYS,
                          "firmware mailbox transport unavailable");
        uint32_t reply = 0u, fw_status = 0u;
        rc = s->ops->fw_mailbox(s, 0x61u, (uint32_t)addr, &reply, &fw_status);
        if (rc != V3_OK) return rc;
        r->reply = reply;
        r->fw_status = fw_status;
        return V3_OK;
    }
    return V3_ERR(9999);
}

int aurora_shim_v3_ioctl(aurora_shim *s, uint32_t request, void *arg) {
    if (s == NULL) return AURORA_IOCTL_ERR_INVAL;
    if (s->ops == aurora_shim_backend_sim()) {
        uint32_t nr = AURORA_IOC_NR(request);
        if (nr == 0xc0u || nr == 0xd0u || nr == 0xe0u) {
            return v3_err(s, AURORA_IOCTL_ERR_NOSYS,
                          "v3 request 0x%x is not wired to the Verilator "
                          "transport (use the directed full-RTL differential)",
                          request);
        }
    }
    int rc = v3_proc(s, request, arg);
    if (rc != V3_ERR(9999)) return rc;
    rc = v3_msix(s, request, arg);
    if (rc != V3_ERR(9999)) return rc;
    rc = v3_nvm(s, request, arg);
    if (rc != V3_ERR(9999)) return rc;
    rc = v3_cq(s, request, arg);
    if (rc != V3_ERR(9999)) return rc;
    rc = v3_svc(s, request, arg);
    if (rc != V3_ERR(9999)) return rc;
    rc = v3_fw(s, request, arg);
    if (rc != V3_ERR(9999)) return rc;
    return v3_err(s, AURORA_IOCTL_ERR_NOSYS,
                  "unsupported ioctl request 0x%x", request);
}
