/*
 * Host unit tests for the bounded G7.5a kernel/driver ioctl ABI and the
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
    CHECK(ver.driver_version == 0x00010000u);
    CHECK(ver.device_version == 0x00010000u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_CONTEXTS) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_QUEUE_RING) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_LEGACY_COMMAND_RING) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_FENCE_TIMELINE) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_PROTECTED_DOORBELL) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_MSI_SINGLE) != 0u);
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
    bad.hdr.abi_version = AURORA_IOCTL_ABI_VERSION + 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, &bad) ==
          AURORA_IOCTL_ERR_PROTO);
    CHECK(strstr(aurora_shim_last_error_string(s), "version") != NULL);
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

int main(void) {
    test_version_and_abi_errors();
    test_contexts();
    test_queue_validation();
    test_submit_fences_and_faults();
    test_protected_doorbell_and_msi();
    test_memory_helpers();
    if (failures != 0) {
        fprintf(stderr, "test_aurora_ioctl: %d/%d checks FAILED\n", failures,
                checks);
        return 1;
    }
    printf("test_aurora_ioctl: PASS (%d checks)\n", checks);
    return 0;
}
