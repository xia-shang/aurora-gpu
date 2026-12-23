/*
 * Host unit tests for the bounded G7.5a/G7.5c kernel/driver ioctl ABI and the
 * userspace submission shim's mock transport (no simulator required).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _POSIX_C_SOURCE 200809L

#include "aurora_ioctl.h"
#include "aurora_shim.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks;
static int failures;

#define CHECK(cond)                                                          \
    do {                                                                     \
        checks++;                                                            \
        if (!(cond)) {                                                       \
            failures++;                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                    \
    } while (0)

#define CHECK_MSG(cond, ...)                                                 \
    do {                                                                     \
        checks++;                                                            \
        if (!(cond)) {                                                       \
            failures++;                                                      \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                    \
            fputc('\n', stderr);                                             \
        }                                                                    \
    } while (0)

/* Pin the UAPI structure sizes and request encodings. */
_Static_assert(sizeof(struct aurora_ioctl_hdr) == 16u, "hdr size");
_Static_assert(sizeof(struct aurora_ioctl_version) == 64u, "version size");
_Static_assert(sizeof(struct aurora_ioctl_ctx_create) == 48u, "ctx create");
_Static_assert(sizeof(struct aurora_ioctl_ctx_destroy) == 32u, "ctx destroy");
_Static_assert(sizeof(struct aurora_ioctl_ctx_reset) == 32u, "ctx reset");
_Static_assert(sizeof(struct aurora_ioctl_ctx_query) == 72u, "ctx query");
_Static_assert(sizeof(struct aurora_ioctl_queue_create) == 64u, "q create");
_Static_assert(sizeof(struct aurora_ioctl_queue_destroy) == 32u, "q destroy");
_Static_assert(sizeof(struct aurora_ioctl_queue_reset) == 32u, "q reset");
_Static_assert(sizeof(struct aurora_ioctl_queue_set_priority) == 32u,
               "q priority");
_Static_assert(sizeof(struct aurora_ioctl_queue_query) == 136u, "q query");
_Static_assert(sizeof(struct aurora_ioctl_queue_submit) == 64u, "q submit");
_Static_assert(sizeof(struct aurora_ioctl_fence_wait) == 72u, "fence wait");
_Static_assert(sizeof(struct aurora_ioctl_fence_query) == 72u, "fence query");
_Static_assert(sizeof(struct aurora_ioctl_doorbell_arm) == 48u, "db arm");
_Static_assert(sizeof(struct aurora_ioctl_doorbell_ring) == 80u, "db ring");
_Static_assert(sizeof(struct aurora_ioctl_msi_config) == 64u, "msi config");
_Static_assert(sizeof(struct aurora_ioctl_msi_ack) == 40u, "msi ack");
_Static_assert(sizeof(struct aurora_ioctl_msi_query) == 88u, "msi query");
_Static_assert(sizeof(struct aurora_ioctl_bo_alloc) == 64u, "bo alloc");
_Static_assert(sizeof(struct aurora_ioctl_bo_free) == 32u, "bo free");
_Static_assert(sizeof(struct aurora_ioctl_bo_query) == 72u, "bo query");
_Static_assert(sizeof(struct aurora_ioctl_bo_mmap) == 64u, "bo mmap");
_Static_assert(sizeof(struct aurora_ioctl_bo_munmap) == 56u, "bo munmap");
_Static_assert(sizeof(struct aurora_ioctl_vm_bind) == 80u, "vm bind");
_Static_assert(sizeof(struct aurora_ioctl_vm_unbind) == 56u, "vm unbind");
_Static_assert(sizeof(struct aurora_ioctl_vm_query) == 64u, "vm query");
_Static_assert(sizeof(struct aurora_ioctl_version_v3) == 76u, "version v3");
_Static_assert(sizeof(struct aurora_ioctl_proc_create) == 48u, "proc create");
_Static_assert(sizeof(struct aurora_ioctl_proc_destroy) == 32u, "proc destroy");
_Static_assert(sizeof(struct aurora_ioctl_proc_query) == 80u, "proc query");
_Static_assert(sizeof(struct aurora_ioctl_proc_select) == 32u, "proc select");
_Static_assert(sizeof(struct aurora_ioctl_mqueue_create) == 72u, "mqueue create");
_Static_assert(sizeof(struct aurora_ioctl_msix_config) == 104u, "msix config");
_Static_assert(sizeof(struct aurora_ioctl_msix_ack) == 72u, "msix ack");
_Static_assert(sizeof(struct aurora_ioctl_msix_query) == 112u, "msix query");
_Static_assert(AURORA_IOC_TYPE(AURORA_IOCTL_GET_VERSION) == AURORA_IOCTL_MAGIC,
               "ioctl magic");
_Static_assert(AURORA_IOC_NR(AURORA_IOCTL_GET_VERSION) == 0x00u, "version nr");
_Static_assert(AURORA_IOC_SIZE(AURORA_IOCTL_GET_VERSION) ==
               sizeof(struct aurora_ioctl_version), "version encoded size");

static void put_u32(uint8_t *mem, size_t off, uint32_t value) {
    mem[off + 0] = (uint8_t)(value & 0xffu);
    mem[off + 1] = (uint8_t)((value >> 8) & 0xffu);
    mem[off + 2] = (uint8_t)((value >> 16) & 0xffu);
    mem[off + 3] = (uint8_t)((value >> 24) & 0xffu);
}

static uint32_t get_u32(const uint8_t *mem, size_t off) {
    return (uint32_t)mem[off] | ((uint32_t)mem[off + 1] << 8) |
           ((uint32_t)mem[off + 2] << 16) | ((uint32_t)mem[off + 3] << 24);
}

static void write_dispatch_desc(aurora_shim *s, uint64_t addr, uint32_t grid,
                                uint32_t block) {
    uint8_t desc[64];
    memset(desc, 0, sizeof(desc));
    put_u32(desc, 0x00, 0u);
    put_u32(desc, 0x04, 0u);
    put_u32(desc, 0x0c, 0u);
    put_u32(desc, 0x20, grid);
    put_u32(desc, 0x24, 1u);
    put_u32(desc, 0x28, 1u);
    put_u32(desc, 0x2c, block);
    put_u32(desc, 0x30, 1u);
    put_u32(desc, 0x34, 1u);
    put_u32(desc, 0x3c, 0u);
    CHECK(aurora_shim_mem_write(s, addr, desc, sizeof(desc)) ==
          AURORA_IOCTL_OK);
}

static void write_draw_desc(aurora_shim *s, uint64_t addr, uint32_t tris,
                            uint32_t w, uint32_t h) {
    uint8_t desc[128];
    memset(desc, 0, sizeof(desc));
    put_u32(desc, 0x00, 0x1000u);  /* vs_code_addr low */
    put_u32(desc, 0x04, 0u);       /* vs_code_addr high */
    put_u32(desc, 0x08, 0x1400u);  /* vs_const_addr low */
    put_u32(desc, 0x0c, 0u);
    put_u32(desc, 0x10, 1u);
    put_u32(desc, 0x14, 1u);
    put_u32(desc, 0x18, 1u);
    put_u32(desc, 0x1c, 1u);
    put_u32(desc, 0x20, 1u);
    put_u32(desc, 0x24, 1u);
    put_u32(desc, 0x28, 3u);
    put_u32(desc, 0x2c, tris);
    put_u32(desc, 0x30, 0x2000u);  /* vertex_base 64B aligned */
    put_u32(desc, 0x34, 0u);
    put_u32(desc, 0x38, 0x10000u); /* frag_base 64B aligned */
    put_u32(desc, 0x3c, 0u);
    put_u32(desc, 0x40, 0x80000u); /* fb_base 4B aligned */
    put_u32(desc, 0x44, 0u);
    put_u32(desc, 0x48, 0u);
    put_u32(desc, 0x4c, 0u);
    put_u32(desc, 0x50, 0x3000u);  /* count_addr 8B aligned */
    put_u32(desc, 0x54, 0u);
    put_u32(desc, 0x58, 0x1800u);  /* fs_code */
    put_u32(desc, 0x5c, 0u);
    put_u32(desc, 0x60, 0x1480u);  /* fs_const */
    put_u32(desc, 0x64, 0u);
    put_u32(desc, 0x68, 0u);
    put_u32(desc, 0x6c, 0xFu << 6);
    put_u32(desc, 0x70, w);
    put_u32(desc, 0x74, h);
    put_u32(desc, 0x78, 0u);
    put_u32(desc, 0x7c, 0u);
    CHECK(aurora_shim_mem_write(s, addr, desc, sizeof(desc)) ==
          AURORA_IOCTL_OK);
}

static void test_version_and_abi_errors(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    CHECK(strcmp(aurora_shim_backend_name(s), "mock") == 0);
    struct aurora_ioctl_version ver;
    CHECK(aurora_shim_get_version(s, &ver) == AURORA_IOCTL_OK);
    CHECK(ver.hdr.abi_version == AURORA_IOCTL_ABI_VERSION);
    CHECK(ver.hdr.size == sizeof(ver));
    CHECK(ver.kernel_abi_version == AURORA_IOCTL_ABI_VERSION);
    CHECK(AURORA_IOCTL_ABI_VERSION == 2u);
    CHECK(ver.driver_version == 0x00020000u);
    CHECK(ver.device_version == 0x00010000u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_CONTEXTS) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_QUEUE_RING) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_LEGACY_COMMAND_RING) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_FENCE_TIMELINE) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_PROTECTED_DOORBELL) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_MSI_SINGLE) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_BUFFER_OBJECTS) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_CPU_MMAP) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_VM_BIND) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_VM_PT_ROOT) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_PACKET_RING) == 0u);
    CHECK(ver.max_contexts == AURORA_IOCTL_MAX_CONTEXTS);
    CHECK(ver.max_queues_per_context == 1u);
    CHECK(ver.max_ring_bytes == AURORA_IOCTL_MAX_RING_BYTES);
    CHECK(ver.max_msi_vectors == 1u);
    CHECK(ver.max_doorbell_slots == 8u);

    /* Unknown request / wrong magic. */
    struct aurora_ioctl_version bad = ver;
    CHECK(aurora_shim_ioctl(s, 0x12345678u, &bad) == AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_shim_ioctl(s, AURORA_IOWR(0x11u, 0x00u,
                                           struct aurora_ioctl_version),
                            &bad) == AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, NULL) ==
          AURORA_IOCTL_ERR_INVAL);

    /* Unsupported ABI version and mismatched structure size fail loudly. */
    bad = ver;
    bad.hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V3 + 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, &bad) ==
          AURORA_IOCTL_ERR_PROTO);
    CHECK(strstr(aurora_shim_last_error_string(s), "version") != NULL);
    /* Version-1 requests are rejected loudly after the version-2 bump. */
    bad = ver;
    bad.hdr.abi_version = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, &bad) ==
          AURORA_IOCTL_ERR_PROTO);
    bad = ver;
    bad.hdr.size = (uint32_t)sizeof(ver) - 4u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, &bad) ==
          AURORA_IOCTL_ERR_PROTO);
    CHECK(strstr(aurora_shim_last_error_string(s), "size") != NULL);
    bad = ver;
    bad.hdr.reserved = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, &bad) ==
          AURORA_IOCTL_ERR_INVAL);
    {
        struct aurora_ioctl_ctx_create rc_req;
        memset(&rc_req, 0, sizeof(rc_req));
        rc_req.hdr = (struct aurora_ioctl_hdr)AURORA_IOCTL_HDR_INIT(
            aurora_ioctl_ctx_create);
        rc_req.reserved[0] = 1u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CTX_CREATE, &rc_req) ==
              AURORA_IOCTL_ERR_INVAL);
        rc_req.reserved[0] = 0u;
        rc_req.hdr.reserved = 1u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CTX_CREATE, &rc_req) ==
              AURORA_IOCTL_ERR_INVAL);
    }
    bad = ver;
    bad.hdr.flags = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, &bad) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_last_error(s) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_strerror(AURORA_IOCTL_ERR_NOSYS) != NULL);
    CHECK(aurora_shim_strerror(-123456) != NULL);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(NULL) == AURORA_IOCTL_ERR_INVAL);
}

static void test_contexts(void) {
    aurora_shim *s = aurora_shim_open("mock", NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_ctx_create cr;
    CHECK(aurora_shim_ctx_create(s, 0u, &cr) == AURORA_IOCTL_OK);
    CHECK(cr.context_id != 0u);
    CHECK(cr.hw_context < AURORA_IOCTL_MAX_CONTEXTS);
    CHECK(cr.asid >= 1u && cr.asid <= 255u);
    uint32_t ctx0 = cr.context_id;
    uint32_t asid0 = cr.asid;

    /* Explicit ASID, duplicate ASID and range checks. */
    struct aurora_ioctl_ctx_create dup;
    CHECK(aurora_shim_ctx_create(s, asid0, &dup) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_ctx_create(s, 300u, &dup) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_ctx_create(s, 200u, &dup) == AURORA_IOCTL_OK);
    CHECK(dup.asid == 200u);
    uint32_t ctx1 = dup.context_id;

    /* Fill the 4-entry bounded context table. */
    struct aurora_ioctl_ctx_create c2, c3, c4;
    CHECK(aurora_shim_ctx_create(s, 0u, &c2) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_create(s, 0u, &c3) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_create(s, 0u, &c4) == AURORA_IOCTL_ERR_NOMEM);
    CHECK(aurora_shim_last_error_string(s)[0] != '\0');

    /* Query and lifecycle. */
    struct aurora_ioctl_ctx_query q;
    CHECK(aurora_shim_ctx_query(s, ctx0, &q) == AURORA_IOCTL_OK);
    CHECK(q.hw_context == cr.hw_context);
    CHECK(q.asid == asid0);
    CHECK(q.queue_count == 0u);
    CHECK(q.fault_code == 0u);
    CHECK(aurora_shim_ctx_query(s, 9999u, &q) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_ctx_query(s, ctx0, NULL) == AURORA_IOCTL_ERR_INVAL);

    /* A live queue blocks context destruction. */
    struct aurora_ioctl_queue_create qc;
    CHECK(aurora_shim_queue_create(s, ctx0, 64u, 0x40000u, 0u, 0u, 0u, 0x11u,
                                   &qc) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx0) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_queue_destroy(s, ctx0, qc.queue_id) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx0) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx0) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_ctx_destroy(s, ctx1) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, c2.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, c3.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_queue_validation(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_ctx_create cr;
    CHECK(aurora_shim_ctx_create(s, 0u, &cr) == AURORA_IOCTL_OK);
    uint32_t ctx = cr.context_id;
    struct aurora_ioctl_queue_create qc;

    CHECK(aurora_shim_queue_create(s, ctx, 32u, 0x40000u, 0u, 0u, 0u, 0u,
                                   &qc) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_create(s, ctx, 96u, 0x40000u, 0u, 0u, 0u, 0u,
                                   &qc) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_create(s, ctx, 0x20000u, 0x40000u, 0u, 0u, 0u, 0u,
                                   &qc) == AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_queue_create(s, ctx, 64u, 0u, 0u, 0u, 0u, 0u, &qc) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_create(s, ctx, 64u, 0x40020u, 0u, 0u, 0u, 0u,
                                   &qc) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_create(s, ctx, 64u,
                                   AURORA_IOCTL_DEVICE_MEMORY_BYTES, 0u, 0u, 0u,
                                   0u, &qc) == AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_queue_create(s, ctx, 64u, 0x40000u, 4u, 0u, 0u, 0u,
                                   &qc) == AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_queue_create(s, ctx, 64u, 0x40000u, 0u, 3u, 0u, 0u,
                                   &qc) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_create(s, ctx, 64u, 0x40000u, 0u, 0u, 0u, 256u,
                                   &qc) == AURORA_IOCTL_ERR_RANGE);

    /* Recognized but unsupported packet rings fail with NOSYS. */
    CHECK(aurora_shim_queue_create(s, ctx, 64u, 0x40000u, 0u, 0u,
                                   AURORA_IOCTL_QUEUE_F_PACKET_RING, 0u,
                                   &qc) == AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_shim_queue_create(s, ctx, 64u, 0x40000u, 0u, 0u, 0x80u, 0u,
                                   &qc) == AURORA_IOCTL_ERR_INVAL);

    /* Valid non-protected queue. */
    CHECK(aurora_shim_queue_create(s, ctx, 256u, 0x40000u, 1u, 0u, 0u, 0x21u,
                                   &qc) == AURORA_IOCTL_OK);
    CHECK(qc.queue_id != 0u);
    CHECK(qc.doorbell_slot < 8u);
    CHECK(qc.owner == 0x21u);
    CHECK(qc.generation == 0u);

    struct aurora_ioctl_queue_query qq;
    CHECK(aurora_shim_queue_query(s, ctx, qc.queue_id, &qq) ==
          AURORA_IOCTL_OK);
    CHECK(qq.hw_context == cr.hw_context);
    CHECK(qq.priority == 1u && qq.ring_size == 256u);
    CHECK((qq.state_flags & AURORA_IOCTL_QUEUE_F_ENABLED) != 0u);
    CHECK((qq.state_flags & AURORA_IOCTL_QUEUE_F_ARMED) == 0u);
    CHECK(aurora_shim_queue_set_priority(s, ctx, qc.queue_id, 3u) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_set_priority(s, ctx, qc.queue_id, 4u) ==
          AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_queue_query(s, ctx, qc.queue_id, &qq) ==
          AURORA_IOCTL_OK && qq.priority == 3u);

    /* One queue per context and overlapping rings are rejected. */
    struct aurora_ioctl_queue_create qc2;
    CHECK(aurora_shim_queue_create(s, ctx, 64u, 0x50000u, 0u, 0u, 0u, 0u,
                                   &qc2) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_ctx_create(s, 0u, &cr) == AURORA_IOCTL_OK);
    uint32_t ctx2 = cr.context_id;
    CHECK(aurora_shim_queue_create(s, ctx2, 256u, 0x40080u, 0u, 0u, 0u, 0u,
                                   &qc2) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_queue_create(s, ctx2, 64u, 0x50000u, 0u, 0u, 0u, 0u,
                                   &qc2) == AURORA_IOCTL_OK);

    /* Non-protected queues cannot use protected-doorbell operations. */
    struct aurora_ioctl_doorbell_arm dba;
    CHECK(aurora_shim_doorbell_arm(s, ctx, qc.queue_id, &dba) ==
          AURORA_IOCTL_ERR_NOSYS);
    struct aurora_ioctl_doorbell_ring dbr;
    CHECK(aurora_shim_doorbell_ring(s, ctx, qc.queue_id, 1u, 0x21u, 0u,
                                    &dbr) == AURORA_IOCTL_ERR_NOSYS);

    CHECK(aurora_shim_queue_destroy(s, ctx, qc.queue_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_destroy(s, ctx2, qc2.queue_id) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx2) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_submit_fences_and_faults(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_ctx_create cr;
    CHECK(aurora_shim_ctx_create(s, 0u, &cr) == AURORA_IOCTL_OK);
    uint32_t ctx = cr.context_id;
    struct aurora_ioctl_queue_create qc;
    CHECK(aurora_shim_queue_create(s, ctx, 256u, 0x40000u, 2u, 2u, 0u, 0u,
                                   &qc) == AURORA_IOCTL_OK);
    uint32_t qid = qc.queue_id;

    write_dispatch_desc(s, 0x50000u, 1u, 32u);

    /* Unsupported opcode and malformed work reject without mutation. */
    struct aurora_ioctl_queue_submit sub;
    CHECK(aurora_shim_queue_submit(s, ctx, qid, 3u, 0u, 0u, &sub) ==
          AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   0u, 0x50004u, &sub) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   0u, AURORA_IOCTL_DEVICE_MEMORY_BYTES,
                                   &sub) == AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_NOP,
                                   0u, 1u, &sub) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_FENCE,
                                   0u, 8u, &sub) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_TIMESTAMP,
                                   0u, 0x2004u, &sub) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_NOP,
                                   0x100u, 0u, &sub) ==
          AURORA_IOCTL_ERR_INVAL);
    struct aurora_ioctl_queue_query qq;
    CHECK(aurora_shim_queue_query(s, ctx, qid, &qq) == AURORA_IOCTL_OK);
    CHECK(qq.submitted == 0u && qq.ring_tail == 0u);

    /* DISPATCH with FENCE_AFTER. */
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   AURORA_IOCTL_WORK_F_FENCE_AFTER, 0x50000u,
                                   &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_requested == 1u);
    CHECK(sub.fence_seq == 1u);
    CHECK(sub.ring_tail == 16u);
    uint8_t cmd[16];
    CHECK(aurora_shim_mem_read(s, 0x40000u, cmd, sizeof(cmd)) ==
          AURORA_IOCTL_OK);
    CHECK(get_u32(cmd, 0) == AURORA_IOCTL_WORK_DISPATCH);
    CHECK(cmd[4] == AURORA_IOCTL_WORK_F_FENCE_AFTER && cmd[5] == 0u);
    CHECK(cmd[6] == 64u && cmd[7] == 0u);
    CHECK(get_u32(cmd, 8) == 0x50000u && get_u32(cmd, 12) == 0u);
    CHECK(aurora_shim_queue_query(s, ctx, qid, &qq) == AURORA_IOCTL_OK);
    CHECK(qq.submitted == 1u && qq.completed == 1u);
    CHECK(qq.ring_head == 16u && qq.ring_tail == 16u);
    CHECK(qq.last_fence == 1u);
    struct aurora_ioctl_fence_wait fw;
    CHECK(aurora_shim_fence_wait(s, ctx, 1u, 1000000u, &fw) ==
          AURORA_IOCTL_OK);
    CHECK(fw.signaled == 1u && fw.completed_sequence == 1u);
    CHECK(aurora_shim_fence_wait(s, ctx, 2u, 0u, &fw) ==
          AURORA_IOCTL_ERR_TIMEDOUT);
    CHECK(fw.signaled == 0u && fw.completed_sequence == 1u);
    struct aurora_ioctl_fence_query fq;
    CHECK(aurora_shim_fence_query(s, ctx, 1u, &fq) == AURORA_IOCTL_OK);
    CHECK(fq.signaled == 1u && fq.submitted_sequence == 1u &&
          fq.completed_sequence == 1u);
    CHECK(aurora_shim_fence_query(s, ctx, 2u, &fq) == AURORA_IOCTL_OK);
    CHECK(fq.signaled == 0u);
    {
        struct aurora_ioctl_ctx_query badq;
        memset(&badq, 0, sizeof(badq));
        badq.hdr = (struct aurora_ioctl_hdr)AURORA_IOCTL_HDR_INIT(
            aurora_ioctl_ctx_query);
        badq.hdr.size = (uint32_t)sizeof(badq) - 8u;
        badq.context_id = ctx;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CTX_QUERY, &badq) ==
              AURORA_IOCTL_ERR_PROTO);
    }

    /* FENCE work gets the next sequence and no payload from caller. */
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_FENCE, 0u,
                                   0u, &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_requested == 1u && sub.fence_seq == 2u &&
          sub.ring_tail == 32u);
    CHECK(aurora_shim_mem_read(s, 0x40010u, cmd, sizeof(cmd)) ==
          AURORA_IOCTL_OK);
    CHECK(get_u32(cmd, 0) == AURORA_IOCTL_WORK_FENCE);
    CHECK(get_u32(cmd, 8) == 2u && get_u32(cmd, 12) == 0u);

    /* TIMESTAMP without FENCE_AFTER has no fence. */
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_TIMESTAMP,
                                   0u, 0x6000u, &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_requested == 0u && sub.fence_seq == 0u);
    CHECK(sub.ring_tail == 48u);

    /* Valid DRAW always fences. */
    write_draw_desc(s, 0x51000u, 1u, 16u, 16u);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DRAW,
                                   AURORA_IOCTL_WORK_F_IRQ_ON_COMPLETE,
                                   0x51000u, &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_requested == 1u && sub.fence_seq == 3u);
    CHECK(sub.ring_tail == 64u);
    CHECK(aurora_shim_mem_read(s, 0x40030u, cmd, sizeof(cmd)) ==
          AURORA_IOCTL_OK);
    CHECK(get_u32(cmd, 0) == AURORA_IOCTL_WORK_DRAW);
    CHECK(cmd[4] == AURORA_IOCTL_WORK_F_IRQ_ON_COMPLETE);
    CHECK(cmd[6] == 128u);

    /* Syntactically invalid descriptor (grid=0) is rejected by the shim's
     * CP-ABI validation before it can touch the ring. */
    uint8_t zero[64];
    memset(zero, 0, sizeof(zero));
    CHECK(aurora_shim_mem_write(s, 0x52000u, zero, sizeof(zero)) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   AURORA_IOCTL_WORK_F_FENCE_AFTER, 0x52000u,
                                   &sub) == AURORA_IOCTL_ERR_INVAL);

    /* A descriptor that passes CP syntax but points code outside the flat
     * 256 MiB image triggers the mock's deterministic hardware fault 0x41. */
    write_dispatch_desc(s, 0x52000u, 1u, 32u);
    uint8_t bad_code[4];
    put_u32(bad_code, 0, 0x20000000u);
    CHECK(aurora_shim_mem_write(s, 0x52000u, bad_code, 4u) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   AURORA_IOCTL_WORK_F_FENCE_AFTER, 0x52000u,
                                   &sub) == AURORA_IOCTL_ERR_FAULT);
    struct aurora_ioctl_ctx_query cq;
    CHECK(aurora_shim_ctx_query(s, ctx, &cq) == AURORA_IOCTL_OK);
    CHECK((cq.state_flags & AURORA_IOCTL_CTX_F_FAULTED) != 0u);
    CHECK(cq.fault_code == 0x41u && cq.fault_addr == 0x52000u);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_NOP, 0u, 0u,
                                   &sub) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_queue_query(s, ctx, qid, &qq) == AURORA_IOCTL_OK);
    CHECK((qq.state_flags & AURORA_IOCTL_QUEUE_F_FAULTED) != 0u);
    CHECK(qq.ring_tail == 80u && qq.ring_head == 64u);

    /* Context reset clears the fault/timeline and restarts the ring. */
    CHECK(aurora_shim_ctx_reset(s, ctx) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_query(s, ctx, &cq) == AURORA_IOCTL_OK);
    CHECK((cq.state_flags & AURORA_IOCTL_CTX_F_FAULTED) == 0u);
    CHECK(cq.fault_code == 0u && cq.reset_count == 1u);
    CHECK(cq.last_fence == 0u && cq.completed_fence == 0u);
    CHECK(aurora_shim_queue_query(s, ctx, qid, &qq) == AURORA_IOCTL_OK);
    CHECK(qq.ring_head == 0u && qq.ring_tail == 0u &&
          qq.submitted == 0u && qq.completed == 0u);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_NOP,
                                   AURORA_IOCTL_WORK_F_FENCE_AFTER, 0u,
                                   &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_seq == 1u);

    /* Queue reset restarts that queue only. */
    CHECK(aurora_shim_queue_reset(s, ctx, qid) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_query(s, ctx, qid, &qq) == AURORA_IOCTL_OK);
    CHECK(qq.reset_count == 2u && qq.ring_tail == 0u &&
          qq.submitted == 0u);
    CHECK(aurora_shim_queue_destroy(s, ctx, qid) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_protected_doorbell_and_msi(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_ctx_create cr;
    CHECK(aurora_shim_ctx_create(s, 0u, &cr) == AURORA_IOCTL_OK);
    uint32_t ctx = cr.context_id;
    struct aurora_ioctl_queue_create qc;
    CHECK(aurora_shim_queue_create(s, ctx, 256u, 0x40000u, 2u, 2u,
                                   AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                                   0x5Au, &qc) == AURORA_IOCTL_OK);
    uint32_t qid = qc.queue_id;
    CHECK(qc.generation == 1u && qc.doorbell_slot < 8u);
    CHECK(qc.owner == 0x5Au);

    /* MSI configuration validation matrix. */
    struct aurora_ioctl_msi_config mc;
    CHECK(aurora_shim_msi_config(s, AURORA_IOCTL_MSI_F_MULTIVECTOR, 0x30000u,
                                 0x11223344u, 0u, 1u, 1u, &mc) ==
          AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_shim_msi_config(s, 0u, 0x100000000ull, 0x11223344u, 0u, 1u,
                                 1u, &mc) == AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_shim_msi_config(s, 0u, 0u, 0u, 0u, 1u, 1u, &mc) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_msi_config(s, 0u, 0x30002u, 0u, 0u, 1u, 1u, &mc) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_msi_config(s, 0u, AURORA_IOCTL_MSI_ADDRESS_LIMIT, 0u, 0u,
                                 1u, 1u, &mc) == AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_msi_config(s, 0u, 0x30000u, 0x11223344u, 4u, 1u, 1u,
                                 &mc) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_msi_config(s, 0u, 0x30000u, 0x11223344u, 0u, 2u, 1u,
                                 &mc) == AURORA_IOCTL_ERR_INVAL);
    /* Start masked so the negative doorbell matrix does not deliver fault
     * events before we test delivery accounting. */
    CHECK(aurora_shim_msi_config(s, 0u, 0x30000u, 0x11223344u, 3u, 1u, 1u,
                                 &mc) == AURORA_IOCTL_OK);
    CHECK(mc.enable_doorbell == 1u && mc.enable_msi == 1u);
    CHECK((mc.status & 0x03u) == 0x03u);
    CHECK(mc.pending == 0u && mc.delivered == 0u);

    /* Seed sentinel words around the MSI target. */
    uint32_t sentinel = 0x5a5a5a5au;
    CHECK(aurora_shim_mem_write(s, 0x30000u - 4u, &sentinel, 4u) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_mem_write(s, 0x30000u + 4u, &sentinel, 4u) ==
          AURORA_IOCTL_OK);

    /* Protected doorbell generation rotation. */
    struct aurora_ioctl_doorbell_arm dba;
    CHECK(aurora_shim_doorbell_arm(s, ctx, qid, &dba) == AURORA_IOCTL_OK);
    CHECK(dba.generation == 2u && dba.owner == 0x5Au);
    struct aurora_ioctl_doorbell_ring dbr;
    CHECK(aurora_shim_doorbell_ring(s, ctx, qid, 1u, 0u, 16u, &dbr) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(dbr.accepted == 0u);
    CHECK(dbr.fault_code == AURORA_IOCTL_A2H_FAULT_STALE_GENERATION);
    CHECK(dbr.last_reason == AURORA_IOCTL_DB_REASON_STALE_GENERATION);
    CHECK(dbr.doorbell_slot == qc.doorbell_slot);
    CHECK(aurora_shim_doorbell_ring(s, ctx, qid, 2u, 0x5Bu, 16u, &dbr) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(dbr.fault_code == AURORA_IOCTL_A2H_FAULT_OWNER_MISMATCH &&
          dbr.last_reason == AURORA_IOCTL_DB_REASON_OWNER_MISMATCH);
    CHECK(aurora_shim_doorbell_ring(s, ctx, qid, 2u, 0x5Au, 18u, &dbr) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(dbr.fault_code == AURORA_IOCTL_A2H_FAULT_BAD_TAIL &&
          dbr.last_reason == AURORA_IOCTL_DB_REASON_BAD_TAIL);
    CHECK(aurora_shim_doorbell_ring(s, ctx, qid, 16u, 0x5Au, 16u, &dbr) ==
          AURORA_IOCTL_ERR_RANGE);

    /* The three rejected doorbells raised pending bit1 (fault source); clear
     * that sticky pending state before testing doorbell delivery. */
    struct aurora_ioctl_msi_ack ack_clear;
    CHECK(aurora_shim_msi_ack(s, 3u, &ack_clear) == AURORA_IOCTL_OK);
    CHECK(ack_clear.pending == 0u);
    CHECK(aurora_shim_msi_config(s, 0u, 0x30000u, 0x11223344u, 0u, 1u, 1u,
                                 &mc) == AURORA_IOCTL_OK);
    CHECK(mc.delivered == 0u);

    /* Valid doorbell + unmasked MSI writes the message word. */
    CHECK(aurora_shim_doorbell_ring(s, ctx, qid, 2u, 0x5Au, 16u, &dbr) ==
          AURORA_IOCTL_OK);
    CHECK(dbr.accepted == 1u &&
          dbr.last_reason == AURORA_IOCTL_DB_REASON_ACCEPTED &&
          dbr.fault_code == 0u);
    uint32_t word = 0;
    CHECK(aurora_shim_mem_read(s, 0x30000u, &word, 4u) == AURORA_IOCTL_OK);
    CHECK(word == 0x11223344u);
    uint32_t check = 0;
    CHECK(aurora_shim_mem_read(s, 0x30000u - 4u, &check, 4u) ==
          AURORA_IOCTL_OK && check == sentinel);
    CHECK(aurora_shim_mem_read(s, 0x30000u + 4u, &check, 4u) ==
          AURORA_IOCTL_OK && check == sentinel);
    struct aurora_ioctl_msi_query mq;
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.pending == AURORA_IOCTL_MSI_SRC_DOORBELL);
    CHECK(mq.delivered == 1u);
    CHECK((mq.status & (1u << 3)) != 0u);
    CHECK((mq.status & (1u << 7)) != 0u);
    CHECK(mq.faults == 3u); /* the three rejected doorbells above */

    /* Acknowledge clears pending; a new doorbell re-delivers. */
    struct aurora_ioctl_msi_ack ack;
    CHECK(aurora_shim_msi_ack(s, AURORA_IOCTL_MSI_SRC_DOORBELL, &ack) ==
          AURORA_IOCTL_OK);
    CHECK(ack.pending == 0u && ack.delivered == 1u);
    CHECK(aurora_shim_msi_ack(s, 4u, &ack) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_doorbell_ring(s, ctx, qid, 2u, 0u, 16u, &dbr) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.delivered == 2u && mq.pending == AURORA_IOCTL_MSI_SRC_DOORBELL);

    /* Mask source 0: accepted doorbell leaves pending set but no delivery. */
    CHECK(aurora_shim_msi_config(s, 0u, 0x30000u, 0x55667788u, 1u, 1u, 1u,
                                 &mc) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msi_ack(s, 3u, &ack) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_doorbell_ring(s, ctx, qid, 2u, 0x5Au, 16u, &dbr) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.delivered == 2u && mq.pending == AURORA_IOCTL_MSI_SRC_DOORBELL);
    CHECK(aurora_shim_mem_read(s, 0x30000u, &word, 4u) == AURORA_IOCTL_OK);
    CHECK(word == 0x11223344u); /* not overwritten while masked */

    /* Unmask source 0 and submit a real protected work item with fence. */
    CHECK(aurora_shim_msi_config(s, 0u, 0x30000u, 0xA1B2C3D4u, 0u, 1u, 1u,
                                 &mc) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msi_ack(s, 3u, &ack) == AURORA_IOCTL_OK);
    write_dispatch_desc(s, 0x50000u, 1u, 32u);
    struct aurora_ioctl_queue_submit sub;
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   AURORA_IOCTL_WORK_F_FENCE_AFTER, 0x50000u,
                                   &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_seq == 1u && sub.ring_tail == 16u);
    CHECK(aurora_shim_mem_read(s, 0x30000u, &word, 4u) == AURORA_IOCTL_OK);
    CHECK(word == 0xA1B2C3D4u);
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.delivered == 3u);
    CHECK(mq.pending == AURORA_IOCTL_MSI_SRC_DOORBELL);
    struct aurora_ioctl_queue_query qq;
    CHECK(aurora_shim_queue_query(s, ctx, qid, &qq) == AURORA_IOCTL_OK);
    CHECK(qq.doorbell_accepted == 4u);
    CHECK((qq.state_flags & AURORA_IOCTL_QUEUE_F_ARMED) != 0u);
    CHECK(qq.generation == 2u);

    /* Fault events set pending bit1 and can deliver when unmasked. */
    CHECK(aurora_shim_msi_ack(s, 3u, &ack) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msi_config(s, 0u, 0x30000u, 0xFACEB00Cu, 0u, 1u, 1u,
                                 &mc) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msi_ack(s, 3u, &ack) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_doorbell_ring(s, ctx, qid, 2u, 0x5Bu, 16u, &dbr) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(dbr.fault_code == AURORA_IOCTL_A2H_FAULT_OWNER_MISMATCH);
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.delivered == 4u);
    CHECK((mq.pending & AURORA_IOCTL_MSI_SRC_FAULT) != 0u);
    CHECK(mq.faults == 4u);
    CHECK(mq.last_fault == AURORA_IOCTL_A2H_FAULT_OWNER_MISMATCH);
    CHECK(mq.fault_addr == 0x40000u);
    CHECK(aurora_shim_mem_read(s, 0x30000u, &word, 4u) == AURORA_IOCTL_OK);
    CHECK(word == 0xFACEB00Cu);

    /* Disabling the doorbell engine makes protected submits fault loudly. */
    CHECK(aurora_shim_msi_config(s, 0u, 0x30000u, 0xFACEB00Cu, 0u, 0u, 0u,
                                 &mc) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_NOP, 0u, 0u,
                                   &sub) == AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_queue_query(s, ctx, qid, &qq) == AURORA_IOCTL_OK);
    CHECK(qq.doorbell_last_fault ==
          AURORA_IOCTL_A2H_FAULT_DOORBELL_DISABLED);

    CHECK(aurora_shim_queue_destroy(s, ctx, qid) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_memory_helpers(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    uint8_t in[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint8_t out[8] = {0};
    CHECK(aurora_shim_mem_write(s, 0x1000u, in, sizeof(in)) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_mem_read(s, 0x1000u, out, sizeof(out)) ==
          AURORA_IOCTL_OK);
    CHECK(memcmp(in, out, sizeof(in)) == 0);
    CHECK(aurora_shim_mem_write(s, AURORA_IOCTL_DEVICE_MEMORY_BYTES - 4u, in,
                                8u) == AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_mem_read(s, UINT64_MAX, out, 1u) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_mem_write(s, 0u, NULL, 4u) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_mem_read(s, 0u, NULL, 4u) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_mem_read(s, AURORA_IOCTL_DEVICE_MEMORY_BYTES, out, 0u) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_bo_and_cpu_mmap(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_ctx_create cr;
    CHECK(aurora_shim_ctx_create(s, 0u, &cr) == AURORA_IOCTL_OK);
    uint32_t ctx = cr.context_id;

    struct aurora_ioctl_bo_alloc ba;
    CHECK(aurora_shim_bo_alloc(s, 0u, 0u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &ba) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_bo_alloc(s, 0u, AURORA_IOCTL_MAX_BO_BYTES + 1u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &ba) ==
          AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_bo_alloc(s, 9999u, 4096u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &ba) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_bo_alloc(s, 0u, 4096u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT + 3u, &ba) ==
          AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_bo_alloc(s, 0u, 4096u, 0x80u,
                               AURORA_IOCTL_CACHE_DEFAULT, &ba) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_bo_free(s, 0u) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_bo_query(s, 123u, NULL) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_bo_mmap(s, 1u, 0u, 4096u, NULL) ==
          AURORA_IOCTL_ERR_INVAL);

    /* Device-global host-visible BO with a non-page-aligned requested size. */
    CHECK(aurora_shim_bo_alloc(
              s, 0u, 9000u,
              AURORA_IOCTL_BO_F_HOST_VISIBLE | AURORA_IOCTL_BO_F_UNCACHED,
              AURORA_IOCTL_CACHE_EVICT_FIRST, &ba) == AURORA_IOCTL_OK);
    uint32_t bo = ba.handle;
    uint64_t bo_addr = ba.gpu_addr;
    CHECK(bo != 0u);
    CHECK(bo_addr != 0u && (bo_addr & 4095u) == 0u);
    CHECK(ba.size == 9000u && ba.alloc_size == 12288u);
    CHECK(ba.cache_policy == AURORA_IOCTL_CACHE_EVICT_FIRST);
    CHECK(bo_addr + ba.alloc_size <= AURORA_IOCTL_DEVICE_MEMORY_BYTES);

    /* New BO memory is zeroed and readable/writable via flat-image helper. */
    uint8_t zeros[16];
    memset(zeros, 0xff, sizeof(zeros));
    CHECK(aurora_shim_mem_read(s, bo_addr, zeros, sizeof(zeros)) ==
          AURORA_IOCTL_OK);
    for (unsigned i = 0; i < sizeof(zeros); i++) {
        CHECK(zeros[i] == 0u);
    }
    uint8_t pattern[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    CHECK(aurora_shim_mem_write(s, bo_addr + 16u, pattern, sizeof(pattern)) ==
          AURORA_IOCTL_OK);

    /* Handle lookup/export metadata. */
    struct aurora_ioctl_bo_query bq;
    CHECK(aurora_shim_bo_query(s, bo, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.handle == bo);
    CHECK(bq.flags == (AURORA_IOCTL_BO_F_HOST_VISIBLE |
                       AURORA_IOCTL_BO_F_UNCACHED));
    CHECK(bq.size == 9000u && bq.alloc_size == 12288u);
    CHECK(bq.gpu_addr == bo_addr);
    CHECK(bq.context_id == 0u);
    CHECK(bq.cache_policy == AURORA_IOCTL_CACHE_EVICT_FIRST);
    CHECK(bq.map_count == 0u && bq.vm_count == 0u);
    CHECK(aurora_shim_bo_query(s, 0u, &bq) == AURORA_IOCTL_ERR_NOENT);

    /* Device-only BO rejects CPU mmap with NOSYS. */
    struct aurora_ioctl_bo_alloc bd;
    CHECK(aurora_shim_bo_alloc(s, 0u, 4096u, 0u,
                               AURORA_IOCTL_CACHE_DEFAULT, &bd) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_bo_mmap bm;
    CHECK(aurora_shim_bo_mmap(s, bd.handle, 0u, 4096u, &bm) ==
          AURORA_IOCTL_ERR_NOSYS);

    /* CPU mmap offset/range validation and overlapping-map rollback. */
    CHECK(aurora_shim_bo_mmap(s, bo, 1u, 4096u, &bm) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_bo_mmap(s, bo, 0u, 0u, &bm) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_bo_mmap(s, bo, 16384u, 4096u, &bm) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_bo_mmap(s, bo, 4096u, 8192u, &bm) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_bo_mmap(s, bo, 0u, UINT64_MAX, &bm) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_bo_mmap(s, bo, 0u, 4096u, &bm) == AURORA_IOCTL_OK);
    CHECK(bm.mmap_offset == bo_addr && bm.map_count == 1u);
    CHECK(aurora_shim_bo_mmap(s, bo, 4096u, 4096u, &bm) == AURORA_IOCTL_OK);
    CHECK(bm.mmap_offset == bo_addr + 4096u && bm.map_count == 2u);
    CHECK(aurora_shim_bo_mmap(s, bo, 0u, 4096u, &bm) ==
          AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_bo_mmap(s, bo, 0u, 8192u, &bm) ==
          AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_bo_mmap(s, bo, 4096u, 4096u, &bm) ==
          AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_bo_query(s, bo, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.map_count == 2u);
    CHECK(aurora_shim_bo_free(s, bo) == AURORA_IOCTL_ERR_BUSY);
    uint8_t readback[8];
    CHECK(aurora_shim_mem_read(s, bo_addr + 16u, readback,
                               sizeof(readback)) == AURORA_IOCTL_OK);
    CHECK(memcmp(pattern, readback, sizeof(pattern)) == 0);

    struct aurora_ioctl_bo_munmap bu;
    CHECK(aurora_shim_bo_munmap(s, bo, 0u, 8192u, &bu) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_bo_munmap(s, bo, 0u, 4096u, &bu) == AURORA_IOCTL_OK);
    CHECK(bu.map_count == 1u);
    CHECK(aurora_shim_bo_munmap(s, bo, 0u, 4096u, &bu) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_bo_munmap(s, bo, 4096u, 4096u, &bu) == AURORA_IOCTL_OK);
    CHECK(bu.map_count == 0u);
    CHECK(aurora_shim_bo_free(s, bo) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_query(s, bo, &bq) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_bo_free(s, bo) == AURORA_IOCTL_ERR_NOENT);

    /* Context-private BO ownership blocks context destruction until free. */
    struct aurora_ioctl_bo_alloc bp;
    CHECK(aurora_shim_bo_alloc(s, ctx, 4096u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &bp) ==
          AURORA_IOCTL_OK);
    CHECK(bp.handle != bo && bp.handle != bd.handle);
    CHECK(aurora_shim_bo_query(s, bp.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.context_id == ctx);
    CHECK(aurora_shim_ctx_destroy(s, ctx) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_bo_free(s, bp.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, bd.handle) == AURORA_IOCTL_OK);

    /* Bounded BO handle table exhausts with NOMEM and recovers on free. */
    uint32_t handles[AURORA_IOCTL_MAX_BUFFER_OBJECTS];
    unsigned allocated = 0;
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_BUFFER_OBJECTS; i++) {
        struct aurora_ioctl_bo_alloc tmp;
        int rc = aurora_shim_bo_alloc(s, 0u, 4096u, 0u,
                                      AURORA_IOCTL_CACHE_DEFAULT, &tmp);
        CHECK(rc == AURORA_IOCTL_OK);
        if (rc != AURORA_IOCTL_OK) {
            break;
        }
        handles[allocated++] = tmp.handle;
    }
    CHECK(allocated == AURORA_IOCTL_MAX_BUFFER_OBJECTS);
    struct aurora_ioctl_bo_alloc extra;
    CHECK(aurora_shim_bo_alloc(s, 0u, 4096u, 0u,
                               AURORA_IOCTL_CACHE_DEFAULT, &extra) ==
          AURORA_IOCTL_ERR_NOMEM);
    for (unsigned i = 0; i < allocated; i++) {
        CHECK(aurora_shim_bo_free(s, handles[i]) == AURORA_IOCTL_OK);
    }
    CHECK(aurora_shim_bo_alloc(s, 0u, 4096u, 0u,
                               AURORA_IOCTL_CACHE_DEFAULT, &extra) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, extra.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_vm_bind_unbind_and_page_tables(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_ctx_create c0, c1;
    CHECK(aurora_shim_ctx_create(s, 0u, &c0) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_create(s, 0u, &c1) == AURORA_IOCTL_OK);
    uint32_t ctx0 = c0.context_id;
    uint32_t ctx1 = c1.context_id;

    struct aurora_ioctl_bo_alloc ba, bp, b2;
    CHECK(aurora_shim_bo_alloc(s, 0u, 0x3000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &ba) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_alloc(s, ctx0, 0x2000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &bp) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_alloc(s, 0u, 0x1000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &b2) ==
          AURORA_IOCTL_OK);
    CHECK(ba.gpu_addr != bp.gpu_addr && ba.gpu_addr != b2.gpu_addr);

    struct aurora_ioctl_vm_query vq;
    CHECK(aurora_shim_vm_query(s, ctx0, &vq) == AURORA_IOCTL_OK);
    CHECK(vq.state_flags == 0u && vq.pt_root == 0u && vq.pt_size == 0u);
    CHECK(vq.asid == c0.asid && vq.mapping_count == 0u);
    CHECK(aurora_shim_vm_query(s, 9999u, &vq) == AURORA_IOCTL_ERR_NOENT);

    struct aurora_ioctl_vm_bind vb;
    const uint64_t va0 = 0x40000000ull;
    CHECK(aurora_shim_vm_bind(s, 9999u, ba.handle, va0, 0u, 0x2000u,
                              0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_vm_bind(s, ctx0, 9999u, va0, 0u, 0x2000u,
                              0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0 + 1u, 0u, 0x2000u,
                              0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 1u, 0x2000u,
                              0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0u,
                              0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x1001u,
                              0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle,
                              AURORA_IOCTL_VM_VA_LIMIT - 0x1000ull, 0u,
                              0x2000u, 0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0x2000u, 0x2000u,
                              0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x2000u,
                              0u, 3u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x2000u,
                              0u, 0u, 256u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x2000u,
                              0u, 0u, 0u, 0u, 8192u, &vb) ==
          AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x2000u,
                              0u, 0u, 0u, 0x1001u, 4096u, &vb) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x2000u,
                              0u, 0u, 0u, AURORA_IOCTL_DEVICE_MEMORY_BYTES,
                              4096u, &vb) == AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x2000u,
                              0u, 0u, 0u, 0x50000u, 0u, &vb) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x2000u,
                              0u, 0u, 0u, bp.gpu_addr, 4096u, &vb) ==
          AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0u, 0x2000u,
                              0x80u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_INVAL);
    /* Wrong context cannot bind a private BO. */
    CHECK(aurora_shim_vm_bind(s, ctx1, bp.handle, va0, 0u, 0x1000u,
                              0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_PERM);
    /* Failed requests leave no mapping/root/count behind. */
    CHECK(aurora_shim_vm_query(s, ctx0, &vq) == AURORA_IOCTL_OK);
    CHECK(vq.state_flags == 0u && vq.pt_root == 0u &&
          vq.mapping_count == 0u);
    struct aurora_ioctl_bo_query bq;
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.vm_count == 0u);

    /* Valid bind allocates a 4 KiB Sv39 root and installs real PTEs. */
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0x1000u, 0x2000u,
                              AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                              AURORA_IOCTL_CACHE_EVICT_FIRST, 0u, 0u, 0u,
                              &vb) == AURORA_IOCTL_OK);
    uint64_t root0 = vb.pt_root;
    CHECK(root0 != 0u && (root0 & 4095u) == 0u);
    CHECK(vb.pt_size == 4096u && vb.vmid == c0.asid);
    CHECK(vb.mapping_count == 1u);
    CHECK(root0 + 4096u <= AURORA_IOCTL_DEVICE_MEMORY_BYTES);
    CHECK(aurora_shim_vm_query(s, ctx0, &vq) == AURORA_IOCTL_OK);
    CHECK((vq.state_flags & AURORA_IOCTL_VM_STATE_ENABLED) != 0u);
    CHECK(vq.pt_root == root0 && vq.pt_size == 4096u);
    CHECK(vq.vmid == c0.asid && vq.asid == c0.asid);
    CHECK(vq.cache_policy == AURORA_IOCTL_CACHE_EVICT_FIRST);
    CHECK(vq.mapping_count == 1u);
    /* Root index 1 (VA 0x4000_0000) has a valid table pointer. */
    uint8_t root_entry[8];
    CHECK(aurora_shim_mem_read(s, root0 + 8u, root_entry, 8u) ==
          AURORA_IOCTL_OK);
    CHECK(get_u32(root_entry, 0) != 0u || get_u32(root_entry, 4) != 0u);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.vm_count == 1u);

    /* Overlapping/double-map requests fail BUSY with rollback. */
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0, 0x1000u, 0x2000u,
                              0u, AURORA_IOCTL_CACHE_EVICT_FIRST, 0u, 0u,
                              0u, &vb) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, va0 + 0x1000u, 0u, 0x1000u,
                              0u, AURORA_IOCTL_CACHE_EVICT_FIRST, 0u, 0u,
                              0u, &vb) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_vm_bind(s, ctx0, b2.handle, va0, 0u, 0x1000u,
                              0u, AURORA_IOCTL_CACHE_EVICT_FIRST, 0u, 0u,
                              0u, &vb) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_vm_query(s, ctx0, &vq) == AURORA_IOCTL_OK);
    CHECK(vq.pt_root == root0 && vq.mapping_count == 1u);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.vm_count == 1u);

    /* Disjoint second mapping reuses the context root; policy/vmid must
     * match a live VM. */
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, 0x50000000ull, 0u, 0x1000u,
                              AURORA_IOCTL_VM_F_READ,
                              AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u,
                              &vb) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, 0x50000000ull, 0u, 0x1000u,
                              AURORA_IOCTL_VM_F_READ,
                              AURORA_IOCTL_CACHE_EVICT_FIRST, 0x77u, 0u, 0u,
                              &vb) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_vm_bind(s, ctx0, ba.handle, 0x50000000ull, 0u, 0x1000u,
                              AURORA_IOCTL_VM_F_READ,
                              AURORA_IOCTL_CACHE_EVICT_FIRST, 0u, 0u, 0u,
                              &vb) == AURORA_IOCTL_OK);
    CHECK(vb.pt_root == root0 && vb.mapping_count == 2u);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.vm_count == 2u);

    /* Global BO can be mapped in a second context with its own root. */
    CHECK(aurora_shim_vm_bind(s, ctx1, ba.handle, va0, 0u, 0x2000u,
                              AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                              AURORA_IOCTL_CACHE_DEFAULT, 0x5au, 0u, 0u,
                              &vb) == AURORA_IOCTL_OK);
    uint64_t root1 = vb.pt_root;
    CHECK(root1 != 0u && root1 != root0 && vb.vmid == 0x5au);
    CHECK(aurora_shim_vm_bind(s, ctx1, b2.handle, 0x60000000ull, 0u, 0x1000u,
                              0u, AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u,
                              &vb) == AURORA_IOCTL_OK);
    CHECK(vb.pt_root == root1 && vb.mapping_count == 2u);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.vm_count == 3u);

    /* Unmap validation, rollback and exact-range semantics. */
    struct aurora_ioctl_vm_unbind vu;
    CHECK(aurora_shim_vm_unbind(s, ctx0, va0 + 0x1000u, 0x1000u, &vu) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_vm_unbind(s, ctx0, va0, 0x1000u, &vu) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_vm_unbind(s, ctx0, va0 + 1u, 0x2000u, &vu) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_vm_unbind(s, ctx0, va0, 0u, &vu) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_vm_unbind(s, ctx0, 0x50000000ull, 0x1000u, &vu) ==
          AURORA_IOCTL_OK);
    CHECK(vu.mapping_count == 1u);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.vm_count == 2u);
    CHECK(aurora_shim_vm_unbind(s, ctx0, va0, 0x2000u, &vu) ==
          AURORA_IOCTL_OK);
    CHECK(vu.mapping_count == 0u);
    CHECK(aurora_shim_vm_query(s, ctx0, &vq) == AURORA_IOCTL_OK);
    CHECK((vq.state_flags & AURORA_IOCTL_VM_STATE_ENABLED) == 0u);
    CHECK(vq.mapping_count == 0u && vq.cache_policy == 0u);
    CHECK(vq.pt_root == root0 && vq.pt_size == 4096u);

    /* BO referenced by another context cannot be freed yet. */
    CHECK(aurora_shim_bo_free(s, ba.handle) == AURORA_IOCTL_ERR_BUSY);

    /* Explicit root, root/size validation and context reset confinement. */
    struct aurora_ioctl_ctx_create c2;
    CHECK(aurora_shim_ctx_create(s, 0u, &c2) == AURORA_IOCTL_OK);
    uint32_t ctx2 = c2.context_id;
    const uint64_t explicit_root = 0x80000ull;
    CHECK(aurora_shim_vm_bind(s, ctx2, ba.handle, 0x70000000ull, 0u, 0x1000u,
                              0u, AURORA_IOCTL_CACHE_DEFAULT, 0x33u,
                              explicit_root, 4096u, &vb) == AURORA_IOCTL_OK);
    CHECK(vb.pt_root == explicit_root && vb.vmid == 0x33u);
    CHECK(aurora_shim_vm_bind(s, ctx2, ba.handle, 0x70001000ull, 0u, 0x1000u,
                              0u, AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u,
                              &vb) == AURORA_IOCTL_OK);
    CHECK(vb.pt_root == explicit_root && vb.mapping_count == 2u);
    CHECK(aurora_shim_vm_bind(s, ctx2, b2.handle, 0x70002000ull, 0u, 0x1000u,
                              0u, AURORA_IOCTL_CACHE_DEFAULT, 0u, 0x90000ull,
                              4096u, &vb) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_vm_query(s, ctx2, &vq) == AURORA_IOCTL_OK);
    CHECK(vq.mapping_count == 2u && vq.pt_root == explicit_root);

    /* Context destroy auto-unbinds global BO references and releases pages;
     * private BO ownership still blocks destroy until freed. */
    CHECK(aurora_shim_ctx_destroy(s, ctx2) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.vm_count == 1u); /* ctx0 unbound both; ctx2 auto-unbound */
    CHECK(aurora_shim_vm_unbind(s, ctx1, va0, 0x2000u, &vu) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_unbind(s, ctx1, 0x60000000ull, 0x1000u, &vu) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_query(s, ctx1, &vq) == AURORA_IOCTL_OK);
    CHECK((vq.state_flags & AURORA_IOCTL_VM_STATE_ENABLED) == 0u);
    CHECK(aurora_shim_ctx_destroy(s, ctx1) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx0) == AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_bo_free(s, bp.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx0) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, ba.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, b2.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_vm_submit_and_queue_mapping(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_ctx_create cr;
    CHECK(aurora_shim_ctx_create(s, 0u, &cr) == AURORA_IOCTL_OK);
    uint32_t ctx = cr.context_id;
    struct aurora_ioctl_bo_alloc ring_bo, data_bo, ro_bo;
    CHECK(aurora_shim_bo_alloc(s, 0u, 0x1000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &ring_bo) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_alloc(s, 0u, 0x2000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &data_bo) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_alloc(s, 0u, 0x1000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE,
                               AURORA_IOCTL_CACHE_DEFAULT, &ro_bo) ==
          AURORA_IOCTL_OK);
    const uint64_t va_ring = 0x40000000ull;
    const uint64_t va_data = 0x40001000ull;
    const uint64_t va_ts = 0x40001800ull;
    const uint64_t va_ro = 0x40003000ull;
    struct aurora_ioctl_vm_bind vb;
    CHECK(aurora_shim_vm_bind(
              s, ctx, ring_bo.handle, va_ring, 0u, 0x1000u,
              AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
              AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_bind(
              s, ctx, data_bo.handle, va_data, 0u, 0x2000u,
              AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE |
                  AURORA_IOCTL_VM_F_EXEC,
              AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_bind(s, ctx, ro_bo.handle, va_ro, 0u, 0x1000u,
                              AURORA_IOCTL_VM_F_READ,
                              AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u,
                              &vb) == AURORA_IOCTL_OK);

    /* Queue ring_base is a context VA while VM translation is active. */
    struct aurora_ioctl_queue_create qc;
    CHECK(aurora_shim_queue_create(s, ctx, 256u, va_ring, 0u, 0u, 0u, 0u,
                                   &qc) == AURORA_IOCTL_OK);
    uint32_t qid = qc.queue_id;
    uint8_t zero_ring[16];
    memset(zero_ring, 0xaa, sizeof(zero_ring));
    CHECK(aurora_shim_mem_read(s, ring_bo.gpu_addr, zero_ring,
                               sizeof(zero_ring)) == AURORA_IOCTL_OK);
    for (unsigned i = 0; i < sizeof(zero_ring); i++) {
        CHECK(zero_ring[i] == 0u);
    }

    /* Descriptor lives in the data BO at VA != PA. */
    write_dispatch_desc(s, data_bo.gpu_addr, 1u, 32u);
    struct aurora_ioctl_queue_submit sub;
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   AURORA_IOCTL_WORK_F_FENCE_AFTER, va_data,
                                   &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_requested == 1u && sub.fence_seq == 1u &&
          sub.ring_tail == 16u);
    /* The ring command stores the virtual payload, not the physical BO PA. */
    uint8_t cmd[16];
    CHECK(aurora_shim_mem_read(s, ring_bo.gpu_addr, cmd, sizeof(cmd)) ==
          AURORA_IOCTL_OK);
    CHECK(get_u32(cmd, 0) == AURORA_IOCTL_WORK_DISPATCH);
    CHECK(get_u32(cmd, 8) == (uint32_t)va_data &&
          get_u32(cmd, 12) == (uint32_t)(va_data >> 32));

    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_TIMESTAMP,
                                   0u, va_ts, &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_requested == 0u && sub.ring_tail == 32u);

    /* Unmapped descriptor VA latches CP-VM fault 0x4a without ring advance. */
    struct aurora_ioctl_queue_query qq;
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   AURORA_IOCTL_WORK_F_FENCE_AFTER,
                                   0x50000000ull, &sub) ==
          AURORA_IOCTL_ERR_FAULT);
    struct aurora_ioctl_ctx_query cq;
    CHECK(aurora_shim_ctx_query(s, ctx, &cq) == AURORA_IOCTL_OK);
    CHECK((cq.state_flags & AURORA_IOCTL_CTX_F_FAULTED) != 0u);
    CHECK(cq.fault_code == 0x4au && cq.fault_addr == 0x50000000ull);
    CHECK(aurora_shim_queue_query(s, ctx, qid, &qq) == AURORA_IOCTL_OK);
    CHECK(qq.ring_tail == 32u && qq.submitted == 2u);
    CHECK((qq.state_flags & AURORA_IOCTL_QUEUE_F_FAULTED) != 0u);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_NOP, 0u, 0u,
                                   &sub) == AURORA_IOCTL_ERR_BUSY);

    /* Context reset clears the fault/timeline and preserves VM mappings. */
    CHECK(aurora_shim_ctx_reset(s, ctx) == AURORA_IOCTL_OK);
    struct aurora_ioctl_vm_query vq;
    CHECK(aurora_shim_vm_query(s, ctx, &vq) == AURORA_IOCTL_OK);
    CHECK(vq.mapping_count == 3u &&
          (vq.state_flags & AURORA_IOCTL_VM_STATE_ENABLED) != 0u);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_DISPATCH,
                                   AURORA_IOCTL_WORK_F_FENCE_AFTER, va_data,
                                   &sub) == AURORA_IOCTL_OK);
    CHECK(sub.fence_seq == 1u);

    /* TIMESTAMP through read-only mapping and unmapped VA fault 0x4b. */
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_TIMESTAMP,
                                   0u, va_ro, &sub) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_ctx_query(s, ctx, &cq) == AURORA_IOCTL_OK);
    CHECK(cq.fault_code == 0x4bu && cq.fault_addr == va_ro);
    CHECK(aurora_shim_ctx_reset(s, ctx) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_submit(s, ctx, qid, AURORA_IOCTL_WORK_TIMESTAMP,
                                   0u, 0x60000000ull, &sub) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_ctx_query(s, ctx, &cq) == AURORA_IOCTL_OK);
    CHECK(cq.fault_code == 0x4bu && cq.fault_addr == 0x60000000ull);
    CHECK(aurora_shim_ctx_reset(s, ctx) == AURORA_IOCTL_OK);

    /* Queue create with an unmapped ring VA rejects before ring mutation. */
    struct aurora_ioctl_ctx_create c2;
    CHECK(aurora_shim_ctx_create(s, 0u, &c2) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_bind(s, c2.context_id, data_bo.handle,
                              0x70000000ull, 0u, 0x1000u,
                              AURORA_IOCTL_VM_F_READ,
                              AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u,
                              &vb) == AURORA_IOCTL_OK);
    struct aurora_ioctl_queue_create badq;
    CHECK(aurora_shim_queue_create(s, c2.context_id, 256u, 0x71000000ull,
                                   0u, 0u, 0u, 0u, &badq) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_ctx_destroy(s, c2.context_id) == AURORA_IOCTL_OK);

    CHECK(aurora_shim_queue_destroy(s, ctx, qid) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ctx) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, ring_bo.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, data_bo.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, ro_bo.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}


static void test_v3_abi_and_compat(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_version_v3 v3;
    CHECK(aurora_shim_get_version_v3(s, &v3) == AURORA_IOCTL_OK);
    CHECK(v3.hdr.abi_version == AURORA_IOCTL_ABI_VERSION_V3);
    CHECK(v3.kernel_abi_version == AURORA_IOCTL_ABI_VERSION_V3);
    CHECK(v3.driver_version == AURORA_IOCTL_DRIVER_VERSION_V3);
    CHECK(v3.capability_flags & AURORA_IOCTL_CAP_PROCESS_DOMAINS);
    CHECK(v3.capability_flags & AURORA_IOCTL_CAP_MULTI_QUEUE);
    CHECK(v3.capability_flags & AURORA_IOCTL_CAP_MSIX_MULTIVECTOR);
    CHECK(v3.capability_flags & AURORA_IOCTL_CAP_MSIX_ROUTING);
    CHECK(v3.capability_flags & AURORA_IOCTL_CAP_ABI_V3);
    CHECK(v3.max_processes == AURORA_IOCTL_MAX_PROCESSES);
    CHECK(v3.max_queues_total == AURORA_IOCTL_MAX_QUEUES_TOTAL);
    CHECK(v3.max_queues_per_context == AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT_V3);
    CHECK(v3.max_msix_vectors == AURORA_IOCTL_MAX_MSIX_VECTORS);
    CHECK(v3.max_msix_sources == AURORA_IOCTL_MAX_MSIX_SOURCES);

    /* Default/legacy v2 contract is exact and unchanged. */
    struct aurora_ioctl_version v2;
    CHECK(aurora_shim_get_version(s, &v2) == AURORA_IOCTL_OK);
    CHECK(v2.hdr.abi_version == 2u && v2.kernel_abi_version == 2u &&
          v2.driver_version == 0x00020000u);
    CHECK(v2.max_queues_per_context == 1u && v2.max_msi_vectors == 1u);
    CHECK((v2.capability_flags & AURORA_IOCTL_CAP_PROCESS_DOMAINS) == 0u);

    /* v3 header is additive-compatible with unchanged v2 request layouts. */
    struct aurora_ioctl_ctx_create cc;
    memset(&cc, 0, sizeof(cc));
    cc.hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V3;
    cc.hdr.size = (uint32_t)sizeof(cc);
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CTX_CREATE, &cc) ==
          AURORA_IOCTL_OK);
    CHECK(cc.context_id != 0u);
    struct aurora_ioctl_ctx_destroy cd;
    memset(&cd, 0, sizeof(cd));
    cd.hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V2;
    cd.hdr.size = (uint32_t)sizeof(cd);
    cd.context_id = cc.context_id;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CTX_DESTROY, &cd) ==
          AURORA_IOCTL_OK);

    /* v3-only requests require hdr.abi_version == 3. */
    struct aurora_ioctl_proc_create pc;
    memset(&pc, 0, sizeof(pc));
    pc.hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V2;
    pc.hdr.size = (uint32_t)sizeof(pc);
    pc.owner_key = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pc) ==
          AURORA_IOCTL_ERR_PROTO);
    pc.hdr.abi_version = 4u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pc) ==
          AURORA_IOCTL_ERR_PROTO);
    pc.hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V3;
    pc.hdr.size = (uint32_t)sizeof(pc) - 4u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pc) ==
          AURORA_IOCTL_ERR_PROTO);
    pc.hdr.size = (uint32_t)sizeof(pc);
    pc.hdr.reserved = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pc) ==
          AURORA_IOCTL_ERR_INVAL);
    pc.hdr.reserved = 0u;
    pc.flags = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pc) ==
          AURORA_IOCTL_ERR_INVAL);
    pc.flags = 0u;
    pc.owner_key = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pc) ==
          AURORA_IOCTL_ERR_RANGE);
    pc.owner_key = 256u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pc) ==
          AURORA_IOCTL_ERR_RANGE);
    pc.owner_key = 7u;
    memset(pc.reserved, 0, sizeof(pc.reserved));
    /* New v3 requests reject unknown flags loudly. */
    struct aurora_ioctl_msix_config mc;
    memset(&mc, 0, sizeof(mc));
    mc.hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V3;
    mc.hdr.size = (uint32_t)sizeof(mc);
    mc.hdr.flags = 1u << 20;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mc) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_ioctl(s, 0x00a700ffu, &mc) ==
          AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_shim_ioctl(s, AURORA_IOWR(0x10u, 0x53u,
                                           struct aurora_ioctl_msix_config),
                            &mc) == AURORA_IOCTL_ERR_NOSYS);
    /* Process table is bounded and loud on exhaustion. */
    struct aurora_ioctl_proc_create procs[AURORA_IOCTL_MAX_PROCESSES];
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_PROCESSES; i++) {
        CHECK(aurora_shim_proc_create(s, i + 1u, 0u, &procs[i]) ==
              AURORA_IOCTL_OK);
        CHECK(procs[i].process_id == i + 1u && procs[i].domain == i + 1u);
    }
    CHECK(aurora_shim_proc_create(s, 9u, 0u, &pc) == AURORA_IOCTL_ERR_NOMEM);
    for (unsigned i = 0; i < AURORA_IOCTL_MAX_PROCESSES; i++) {
        CHECK(aurora_shim_proc_destroy(s, procs[i].process_id) ==
              AURORA_IOCTL_OK);
    }
    CHECK(aurora_shim_proc_destroy(s, 1u) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_process_isolation(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_proc_create pa, pb;
    CHECK(aurora_shim_proc_create(s, 0x11u, 0u, &pa) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_create(s, 0x22u, 0u, &pb) == AURORA_IOCTL_OK);
    uint32_t pid_a = pa.process_id, pid_b = pb.process_id;

    CHECK(aurora_shim_proc_select(s, pid_a) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_select(s, pid_b) == AURORA_IOCTL_ERR_PERM);
    struct aurora_ioctl_ctx_create ca;
    CHECK(aurora_shim_ctx_create(s, 0u, &ca) == AURORA_IOCTL_OK);
    struct aurora_ioctl_bo_alloc ba;
    CHECK(aurora_shim_bo_alloc(s, ca.context_id, 0x2000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u, &ba) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_bo_mmap bm;
    CHECK(aurora_shim_bo_mmap(s, ba.handle, 0u, 0x1000u, &bm) ==
          AURORA_IOCTL_OK);
    CHECK(bm.map_count == 1u);
    /* Range/overlap/double-map errors roll back without state change. */
    CHECK(aurora_shim_bo_mmap(s, ba.handle, 0u, 0x1000u, &bm) ==
          AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_bo_mmap(s, ba.handle, 0x800u, 0x1000u, &bm) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_bo_mmap(s, ba.handle, 0u, 0x800u, &bm) ==
          AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_bo_mmap(s, ba.handle, 0x1000u, 0x2000u, &bm) ==
          AURORA_IOCTL_ERR_FAULT);
    struct aurora_ioctl_bo_query bq;
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.map_count == 1u);
    struct aurora_ioctl_vm_bind vb;
    CHECK(aurora_shim_vm_bind(s, ca.context_id, ba.handle, 0x40000000ull,
                              0u, 0x2000u, AURORA_IOCTL_VM_F_READ |
                              AURORA_IOCTL_VM_F_WRITE,
                              AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_OK);
    uint64_t root_a = vb.pt_root;
    CHECK(root_a != 0u && vb.mapping_count == 1u);
    /* Overlap / range / double-map failures keep mappings and BO refs. */
    CHECK(aurora_shim_vm_bind(s, ca.context_id, ba.handle, 0x40000000ull,
                              0u, 0x1000u, 0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_vm_bind(s, ca.context_id, ba.handle, 0x50000000ull,
                              0u, 0x4000u, 0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_vm_bind(s, ca.context_id, ba.handle, 0x60000000ull,
                              0u, 0x1000u, 0x80u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_INVAL);
    struct aurora_ioctl_vm_query vq;
    CHECK(aurora_shim_vm_query(s, ca.context_id, &vq) == AURORA_IOCTL_OK);
    CHECK(vq.mapping_count == 1u && vq.pt_root == root_a);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(bq.vm_count == 1u);
    struct aurora_ioctl_proc_query pq;
    CHECK(aurora_shim_proc_query(s, pid_a, &pq) == AURORA_IOCTL_OK);
    uint32_t a_faults_before = pq.fault_count;

    /* Switch to process B: every handle owned by A is rejected. */
    CHECK(aurora_shim_proc_select(s, 0u) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_select(s, pid_b) == AURORA_IOCTL_OK);
    struct aurora_ioctl_ctx_query cq;
    CHECK(aurora_shim_ctx_query(s, ca.context_id, &cq) ==
          AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_ctx_reset(s, ca.context_id) == AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_ctx_destroy(s, ca.context_id) == AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_bo_free(s, ba.handle) == AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_bo_mmap(s, ba.handle, 0u, 0x1000u, &bm) ==
          AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_bo_munmap(s, ba.handle, 0u, 0x1000u,
                                &(struct aurora_ioctl_bo_munmap){0}) ==
          AURORA_IOCTL_ERR_PERM);
    struct aurora_ioctl_ctx_create cb;
    CHECK(aurora_shim_ctx_create(s, 0u, &cb) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_bind(s, cb.context_id, ba.handle, 0x70000000ull,
                              0u, 0x1000u, 0u, 0u, 0u, 0u, 0u, &vb) ==
          AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_vm_query(s, ca.context_id, &vq) ==
          AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_proc_query(s, pid_b, &pq) == AURORA_IOCTL_OK);
    CHECK(pq.context_count == 1u && pq.bo_count == 0u &&
          pq.queue_count == 0u && pq.vm_map_count == 0u);
    CHECK(pq.fault_count > 0u && pq.fault_code == 1u);
    CHECK(aurora_shim_proc_query(s, pid_a, &pq) == AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_proc_destroy(s, pid_a) == AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_proc_select(s, pid_a) == AURORA_IOCTL_ERR_PERM);
    /* Project B's own objects are independent. */
    struct aurora_ioctl_bo_alloc bb;
    CHECK(aurora_shim_bo_alloc(s, cb.context_id, 0x1000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u, &bb) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_ERR_PERM);

    /* Back to root, verify A's object state untouched by B failures. */
    CHECK(aurora_shim_proc_select(s, 0u) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_query(s, pid_a, &pq) == AURORA_IOCTL_OK);
    CHECK(pq.context_count == 1u && pq.bo_count == 1u &&
          pq.queue_count == 0u && pq.cpu_map_count == 1u &&
          pq.vm_map_count == 1u);
    CHECK(pq.fault_count == a_faults_before);
    /* Process destroy tears down all owned objects without touching B/root. */
    CHECK(aurora_shim_proc_destroy(s, pid_a) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_query(s, pid_a, &pq) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_proc_select(s, pid_b) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_query(s, cb.context_id, &cq) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_query(s, bb.handle, &bq) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_query(s, ca.context_id, &cq) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_bo_query(s, ba.handle, &bq) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_proc_select(s, 0u) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_destroy(s, pid_b) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_query(s, 0u, &pq) == AURORA_IOCTL_OK);
    CHECK(pq.context_count == 0u && pq.bo_count == 0u &&
          pq.queue_count == 0u && pq.vm_map_count == 0u);
    /* Root/v2 legacy path remains functional. */
    struct aurora_ioctl_ctx_create cr;
    CHECK(aurora_shim_ctx_create(s, 0u, &cr) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, cr.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_multi_queue_msix(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct aurora_ioctl_ctx_create c;
    CHECK(aurora_shim_ctx_create(s, 0u, &c) == AURORA_IOCTL_OK);
    struct aurora_ioctl_queue_create q0;
    CHECK(aurora_shim_queue_create(s, c.context_id, 256u, 0x50000ull, 1u, 0u,
                                   AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL, 0u,
                                   &q0) == AURORA_IOCTL_OK);
    /* Legacy v2 still enforces one queue per context. */
    struct aurora_ioctl_queue_create q_extra;
    CHECK(aurora_shim_queue_create(s, c.context_id, 256u, 0x52000ull, 1u, 0u,
                                   0u, 0u, &q_extra) == AURORA_IOCTL_ERR_BUSY);
    /* Additive v3 multi-queue allows up to 4 per context/8 total. */
    struct aurora_ioctl_mqueue_create mq[3];
    uint32_t bases[3] = {0x52000u, 0x54000u, 0x56000u};
    for (unsigned i = 0; i < 3; i++) {
        CHECK(aurora_shim_mqueue_create(
                  s, c.context_id, 256u, bases[i], i, i % 3u,
                  AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL, 0u, i + 1u,
                  &mq[i]) == AURORA_IOCTL_OK);
        CHECK(mq[i].queue_id != 0u && mq[i].vector == i + 1u);
        CHECK(mq[i].doorbell_slot != q0.doorbell_slot);
    }
    struct aurora_ioctl_mqueue_create mq_extra;
    CHECK(aurora_shim_mqueue_create(s, c.context_id, 256u, 0x58000ull, 0u, 0u,
                                    AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL, 0u,
                                    0u, &mq_extra) == AURORA_IOCTL_ERR_BUSY);
    struct aurora_ioctl_ctx_query cq;
    CHECK(aurora_shim_ctx_query(s, c.context_id, &cq) == AURORA_IOCTL_OK);
    CHECK(cq.queue_count == 4u);
    /* Submits are queue-local on independent rings. */
    struct aurora_ioctl_queue_submit sub;
    CHECK(aurora_shim_queue_submit(s, c.context_id, mq[0].queue_id,
                                   AURORA_IOCTL_WORK_NOP, 0u, 0u, &sub) ==
          AURORA_IOCTL_OK);
    CHECK(sub.ring_tail == 16u);
    CHECK(aurora_shim_queue_submit(s, c.context_id, mq[1].queue_id,
                                   AURORA_IOCTL_WORK_NOP, 0u, 0u, &sub) ==
          AURORA_IOCTL_OK);
    CHECK(sub.ring_tail == 16u);
    struct aurora_ioctl_queue_query qq;
    CHECK(aurora_shim_queue_query(s, c.context_id, mq[0].queue_id, &qq) ==
          AURORA_IOCTL_OK);
    CHECK(qq.ring_tail == 16u && qq.doorbell_slot == mq[0].doorbell_slot);
    CHECK(aurora_shim_queue_query(s, c.context_id, mq[1].queue_id, &qq) ==
          AURORA_IOCTL_OK);
    CHECK(qq.ring_tail == 16u && qq.doorbell_slot == mq[1].doorbell_slot);

    /* MSI-X table: vectors 0/1, source routes, masks, ack, coalescing. */
    struct aurora_ioctl_msix_config mc;
    uint32_t route = 0u;
    route |= (1u & 7u) << (3u * 1u); /* queue slot1 -> vector1 */
    route |= (1u & 7u) << (3u * 2u); /* queue slot2 -> vector1 */
    route |= (1u & 7u) << (3u * 8u); /* fault source -> vector1 */
    CHECK(aurora_shim_msix_config(
              s, 0u, 0u, 0x30000u, 0x11111111u, 1u, 0u, 1u,
              AURORA_IOCTL_MSIX_F_SET_ROUTE | AURORA_IOCTL_MSIX_F_SET_SRC_MASK |
                  AURORA_IOCTL_MSIX_F_CLEAR_FAULT,
              route, 0u, &mc) == AURORA_IOCTL_OK);
    CHECK(mc.pending == 0u && mc.delivered_total == 0u);
    CHECK(aurora_shim_msix_config(
              s, 0u, 1u, 0x30040u, 0x22222222u, 1u, 0u, 1u, 0u, 0u, 0u,
              &mc) == AURORA_IOCTL_OK);
    /* mq[0] slot2 routes to vector1; mask vector1 = 1 before ring. */
    CHECK(aurora_shim_msix_config(s, 0u, 1u, 0x30040u, 0x22222222u, 1u, 1u,
                                  1u, 0u, 0u, 0u, &mc) == AURORA_IOCTL_OK);
    struct aurora_ioctl_doorbell_arm arm;
    CHECK(aurora_shim_doorbell_arm(s, c.context_id, mq[0].queue_id, &arm) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_doorbell_ring ring;
    CHECK(aurora_shim_doorbell_ring(s, c.context_id, mq[0].queue_id,
                                    arm.generation, 0u, 16u, &ring) ==
          AURORA_IOCTL_OK);
    CHECK(ring.accepted == 1u);
    struct aurora_ioctl_msix_query xq;
    CHECK(aurora_shim_msix_query(s, 0u, 1u, &xq) == AURORA_IOCTL_OK);
    CHECK((xq.pending & (1u << 1)) != 0u && xq.delivered_vec == 0u &&
          xq.delivered_total == 0u);
    /* Unmask vector1: retained pending is delivered once to vector1 target. */
    CHECK(aurora_shim_msix_config(s, 0u, 1u, 0x30040u, 0x22222222u, 1u, 0u,
                                  1u, 0u, 0u, 0u, &mc) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_query(s, 0u, 1u, &xq) == AURORA_IOCTL_OK);
    CHECK(xq.delivered_vec == 1u && xq.delivered_total == 1u);
    uint32_t word = 0u;
    CHECK(aurora_shim_mem_read(s, 0x30040u, &word, 4u) == AURORA_IOCTL_OK);
    CHECK(word == 0x22222222u);
    /* Pending/sent coalesce until ack: second ring does not redeliver. */
    CHECK(aurora_shim_doorbell_ring(s, c.context_id, mq[0].queue_id,
                                    arm.generation, 0u, 32u, &ring) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_query(s, 0u, 1u, &xq) == AURORA_IOCTL_OK);
    CHECK(xq.delivered_vec == 1u && xq.delivered_total == 1u);
    struct aurora_ioctl_msix_ack xa;
    CHECK(aurora_shim_msix_ack(s, 0u, 1u, 1u << 1u, &xa) ==
          AURORA_IOCTL_OK);
    CHECK((xa.pending & (1u << 1)) == 0u);
    CHECK(aurora_shim_doorbell_ring(s, c.context_id, mq[0].queue_id,
                                    arm.generation, 0u, 48u, &ring) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_query(s, 0u, 1u, &xq) == AURORA_IOCTL_OK);
    CHECK(xq.delivered_vec == 2u && xq.delivered_total == 2u);
    struct aurora_ioctl_msix_ack xa2;
    CHECK(aurora_shim_msix_ack(s, 0u, 1u, 1u << 1u, &xa2) ==
          AURORA_IOCTL_OK);
    /* Error isolation: invalid doorbell fault routes only to vector1. */
    CHECK(aurora_shim_doorbell_ring(s, c.context_id, mq[0].queue_id, 0u, 0u,
                                    0u, &ring) == AURORA_IOCTL_ERR_FAULT);
    CHECK(aurora_shim_msix_query(s, 0u, 1u, &xq) == AURORA_IOCTL_OK);
    CHECK(xq.delivered_vec == 3u && xq.delivered_total == 3u);
    CHECK(aurora_shim_msix_query(s, 0u, 0u, &xq) == AURORA_IOCTL_OK);
    CHECK(xq.delivered_vec == 0u && (xq.pending & 1u) == 0u);
    /* Source mask prevents event entirely (queue mq[0] is slot 1). */
    CHECK(aurora_shim_msix_ack(s, 0u, 1u, 0xffu, &xa2) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_config(
              s, 0u, 1u, 0x30040u, 0x22222222u, 1u, 0u, 1u,
              AURORA_IOCTL_MSIX_F_SET_SRC_MASK, 0u, 1u << 1u, &mc) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_doorbell_ring(s, c.context_id, mq[0].queue_id,
                                    arm.generation, 0u, 64u, &ring) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_query(s, 0u, 1u, &xq) == AURORA_IOCTL_OK);
    CHECK(xq.delivered_vec == 3u);

    /* Per-process vector ownership and loud range/flag errors. */
    struct aurora_ioctl_proc_create pa, pb;
    CHECK(aurora_shim_proc_create(s, 0x51u, 0u, &pa) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_create(s, 0x52u, 0u, &pb) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_select(s, pa.process_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_config(s, pa.process_id, 2u, 0x30080u, 0x33333333u,
                                  1u, 0u, 1u, 0u, 0u, 0u, &mc) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_config(s, pb.process_id, 2u, 0x30080u, 0x33333333u,
                                  1u, 0u, 1u, 0u, 0u, 0u, &mc) ==
          AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_msix_config(s, 0u, 2u, 0x30080u, 0x33333333u, 1u, 0u,
                                  1u, 0u, 0u, 0u, &mc) ==
          AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_msix_config(s, pa.process_id, 8u, 0x30080u, 1u, 1u, 0u,
                                  1u, 0u, 0u, 0u, &mc) ==
          AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_msix_config(s, pa.process_id, 2u, 0x30082u, 1u, 1u, 0u,
                                  1u, 0u, 0u, 0u, &mc) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_msix_config(s, pa.process_id, 2u,
                                  0x100000000ull, 1u, 1u, 0u, 1u, 0u, 0u, 0u,
                                  &mc) == AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_shim_msix_ack(s, pa.process_id, 2u, 0x100u, &xa) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_msix_query(s, 99u, 2u, &xq) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_shim_proc_select(s, 0u) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_select(s, pb.process_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_query(s, pb.process_id, 2u, &xq) ==
          AURORA_IOCTL_ERR_PERM);
    CHECK(aurora_shim_msix_config(s, pb.process_id, 3u, 0x300c0u, 0x44444444u,
                                  1u, 0u, 1u, 0u, 0u, 0u, &mc) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_select(s, 0u) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_proc_destroy(s, pa.process_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_msix_query(s, 0u, 2u, &xq) == AURORA_IOCTL_OK);
    CHECK((xq.vec_enable_mask & (1u << 2)) == 0u);
    CHECK(aurora_shim_proc_destroy(s, pb.process_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, c.context_id) == AURORA_IOCTL_ERR_BUSY);
    for (unsigned i = 0; i < 3; i++) {
        CHECK(aurora_shim_queue_destroy(s, c.context_id, mq[i].queue_id) ==
              AURORA_IOCTL_OK);
    }
    CHECK(aurora_shim_queue_destroy(s, c.context_id, q0.queue_id) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, c.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}


static void test_abi_request_matrix(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) {
        return;
    }
    struct {
        uint32_t req;
        size_t size;
        uint32_t allowed_flags;
    } v3reqs[] = {
        {AURORA_IOCTL_GET_VERSION_V3, sizeof(struct aurora_ioctl_version_v3), 0u},
        {AURORA_IOCTL_MQUEUE_CREATE, sizeof(struct aurora_ioctl_mqueue_create),
         AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL},
        {AURORA_IOCTL_MSIX_CONFIG, sizeof(struct aurora_ioctl_msix_config),
         AURORA_IOCTL_MSIX_F_SET_ROUTE | AURORA_IOCTL_MSIX_F_SET_SRC_MASK |
             AURORA_IOCTL_MSIX_F_CLEAR_FAULT},
        {AURORA_IOCTL_MSIX_ACK, sizeof(struct aurora_ioctl_msix_ack), 0u},
        {AURORA_IOCTL_MSIX_QUERY, sizeof(struct aurora_ioctl_msix_query), 0u},
        {AURORA_IOCTL_PROC_CREATE, sizeof(struct aurora_ioctl_proc_create), 0u},
        {AURORA_IOCTL_PROC_DESTROY, sizeof(struct aurora_ioctl_proc_destroy), 0u},
        {AURORA_IOCTL_PROC_QUERY, sizeof(struct aurora_ioctl_proc_query), 0u},
        {AURORA_IOCTL_PROC_SELECT, sizeof(struct aurora_ioctl_proc_select), 0u},
    };
    uint8_t buf[256];
    for (unsigned i = 0; i < sizeof(v3reqs) / sizeof(v3reqs[0]); i++) {
        CHECK(v3reqs[i].size <= sizeof(buf));
        CHECK(AURORA_IOC_TYPE(v3reqs[i].req) == AURORA_IOCTL_MAGIC);
        CHECK(AURORA_IOC_SIZE(v3reqs[i].req) == v3reqs[i].size);
        struct aurora_ioctl_hdr *h = (struct aurora_ioctl_hdr *)buf;
        memset(buf, 0, sizeof(buf));
        h->abi_version = AURORA_IOCTL_ABI_VERSION_V2;
        h->size = (uint32_t)v3reqs[i].size;
        CHECK(aurora_shim_ioctl(s, v3reqs[i].req, buf) ==
              AURORA_IOCTL_ERR_PROTO);
        h->abi_version = AURORA_IOCTL_ABI_VERSION_V3;
        h->size = (uint32_t)v3reqs[i].size - 4u;
        CHECK(aurora_shim_ioctl(s, v3reqs[i].req, buf) ==
              AURORA_IOCTL_ERR_PROTO);
        h->size = (uint32_t)v3reqs[i].size + 4u;
        CHECK(aurora_shim_ioctl(s, v3reqs[i].req, buf) ==
              AURORA_IOCTL_ERR_PROTO);
        h->size = (uint32_t)v3reqs[i].size;
        h->reserved = 1u;
        CHECK(aurora_shim_ioctl(s, v3reqs[i].req, buf) ==
              AURORA_IOCTL_ERR_INVAL);
        h->reserved = 0u;
        h->flags = 1u << 31u;
        if (v3reqs[i].allowed_flags != 0u) {
            CHECK(aurora_shim_ioctl(s, v3reqs[i].req, buf) ==
                  AURORA_IOCTL_ERR_INVAL);
        } else {
            CHECK(aurora_shim_ioctl(s, v3reqs[i].req, buf) ==
                  AURORA_IOCTL_ERR_INVAL);
        }
        /* Each v3-only request rejects the legacy version explicitly. */
        h->flags = 0u;
        h->abi_version = 1u;
        CHECK(aurora_shim_ioctl(s, v3reqs[i].req, buf) ==
              AURORA_IOCTL_ERR_PROTO);
    }
    /* Existing v2 requests accept both v2 and additive v3 headers. */
    for (uint32_t version = 2u; version <= 3u; version++) {
        struct aurora_ioctl_version ver;
        memset(&ver, 0, sizeof(ver));
        ver.hdr.abi_version = version;
        ver.hdr.size = (uint32_t)sizeof(ver);
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, &ver) ==
              AURORA_IOCTL_OK);
        CHECK(ver.kernel_abi_version == AURORA_IOCTL_ABI_VERSION);
        CHECK(ver.driver_version == 0x00020000u);
        struct aurora_ioctl_queue_create qc;
        memset(&qc, 0, sizeof(qc));
        qc.hdr.abi_version = version;
        qc.hdr.size = (uint32_t)sizeof(qc);
        qc.hdr.flags = AURORA_IOCTL_QUEUE_F_PACKET_RING;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_QUEUE_CREATE, &qc) ==
              AURORA_IOCTL_ERR_NOSYS);
        struct aurora_ioctl_msi_config mc;
        memset(&mc, 0, sizeof(mc));
        mc.hdr.abi_version = version;
        mc.hdr.size = (uint32_t)sizeof(mc);
        mc.hdr.flags = AURORA_IOCTL_MSI_F_MULTIVECTOR;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSI_CONFIG, &mc) ==
              AURORA_IOCTL_ERR_NOSYS);
    }
    /* Unknown NR/magic is loud even under a valid v3 header. */
    {
        struct aurora_ioctl_proc_create pc;
        memset(&pc, 0, sizeof(pc));
        pc.hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V3;
        pc.hdr.size = (uint32_t)sizeof(pc);
        CHECK(aurora_shim_ioctl(s, AURORA_IOWR(AURORA_IOCTL_MAGIC, 0xfeu,
                                               struct aurora_ioctl_proc_create),
                                &pc) == AURORA_IOCTL_ERR_NOSYS);
        CHECK(aurora_shim_ioctl(s, AURORA_IOWR(0x12u, 0x80u,
                                               struct aurora_ioctl_proc_create),
                                &pc) == AURORA_IOCTL_ERR_NOSYS);
    }
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

int main(void) {
    test_version_and_abi_errors();
    test_contexts();
    test_queue_validation();
    test_submit_fences_and_faults();
    test_protected_doorbell_and_msi();
    test_memory_helpers();
    test_bo_and_cpu_mmap();
    test_vm_bind_unbind_and_page_tables();
    test_vm_submit_and_queue_mapping();
    test_v3_abi_and_compat();
    test_process_isolation();
    test_multi_queue_msix();
    test_abi_request_matrix();
    if (failures != 0) {
        fprintf(stderr, "test_aurora_ioctl: %d/%d checks FAILED\n", failures,
                checks);
        return 1;
    }
    printf("test_aurora_ioctl: PASS (%d checks)\n", checks);
    return 0;
}
