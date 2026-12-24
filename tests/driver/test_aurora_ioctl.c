/*
 * Host unit tests for the bounded G7.5a/G7.5c kernel/driver ioctl ABI and the
 * userspace submission shim's mock transport (no simulator required).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _POSIX_C_SOURCE 200809L

#include "aurora_ioctl.h"
#include "aurora_shim.h"
#include "aurora_uapi.h"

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
_Static_assert(sizeof(struct aurora_ioctl_proc_create) == 88u, "proc create");
_Static_assert(sizeof(struct aurora_ioctl_proc_query) == 128u, "proc query");
_Static_assert(sizeof(struct aurora_ioctl_proc_mmio) == 64u, "proc mmio");
_Static_assert(sizeof(struct aurora_ioctl_msix_config) == 104u, "msix cfg");
_Static_assert(sizeof(struct aurora_ioctl_msix_ack) == 60u, "msix ack");
_Static_assert(sizeof(struct aurora_ioctl_msix_query) == 96u, "msix query");
_Static_assert(sizeof(struct aurora_ioctl_nvm) == 144u, "nvm");
_Static_assert(sizeof(struct aurora_ioctl_cq) == 120u, "cq");
_Static_assert(sizeof(struct aurora_ioctl_svc) == 64u, "svc");
_Static_assert(sizeof(struct aurora_ioctl_fw_query) == 48u, "fw query");
_Static_assert(sizeof(struct aurora_ioctl_fw_update_validate) == 48u,
               "fw update validate");
_Static_assert(AURORA_IOCTL_ABI_VERSION == 3u, "ABI v3");
_Static_assert(AURORA_IOC_NR(AURORA_IOCTL_PROC_CREATE) == 0xa0u, "proc nr");
_Static_assert(AURORA_IOC_NR(AURORA_IOCTL_CQ) == 0xd0u, "cq nr");
_Static_assert(AURORA_IOC_NR(AURORA_IOCTL_FW_QUERY) == 0xf0u, "fw query nr");
_Static_assert(AURORA_IOC_NR(AURORA_IOCTL_FW_UPDATE_VALIDATE) == 0xf1u,
               "fw update nr");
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

static const uint32_t FW_ZERO_DIGEST[8] = {
    0xdf3f6198u, 0x04a92fdbu, 0x4057192du, 0xc43dd748u,
    0xea778adcu, 0x52bc498cu, 0xe80524c0u, 0x14b81119u
};

static void write_fw_manifest(aurora_shim *s, uint64_t addr,
                              uint32_t version, uint32_t length,
                              uint32_t magic, uint32_t reserved_word,
                              uint32_t checksum_delta, int tamper) {
    uint8_t hdr[64];
    uint32_t w[16];
    memset(w, 0, sizeof(w));
    w[0] = magic;
    w[1] = version;
    w[2] = length;
    w[3] = 0u;
    w[4] = (magic + version + length + checksum_delta) & 0xffffffffu;
    w[5] = reserved_word;
    for (unsigned i = 0; i < 8u; i++) w[8u + i] = FW_ZERO_DIGEST[i];
    for (unsigned i = 0; i < 16u; i++) put_u32(hdr, 4u * i, w[i]);
    CHECK(aurora_shim_mem_write(s, addr, hdr, sizeof(hdr)) ==
          AURORA_IOCTL_OK);
    if (length == 4u) {
        uint32_t payload = tamper ? 1u : 0u;
        CHECK(aurora_shim_mem_write(s, addr + 64u, &payload, 4u) ==
              AURORA_IOCTL_OK);
    }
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
    CHECK(AURORA_IOCTL_ABI_VERSION == 3u);
    CHECK(ver.driver_version == AURORA_IOCTL_DRIVER_VERSION);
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
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_PROCESS_DOMAINS) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_MSI_MULTIVECTOR) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_NVM_ROOT_OF_TRUST) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_CQ_MULTIRING) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_SERVICE_SPLIT_EXT) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_SYS_TRANSPORT) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_GRAPHICS_CHECKPOINT) != 0u);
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
    /* Legacy v1/v2 requests remain accepted for their original families. */
    bad = ver;
    bad.hdr.abi_version = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_GET_VERSION, &bad) ==
          AURORA_IOCTL_OK);
    CHECK(bad.hdr.abi_version == 1u);
    CHECK(bad.kernel_abi_version == AURORA_IOCTL_ABI_VERSION);
    {
        struct aurora_ioctl_ctx_create c1;
        memset(&c1, 0, sizeof(c1));
        c1.hdr.abi_version = 1u;
        c1.hdr.size = (uint32_t)sizeof(c1);
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CTX_CREATE, &c1) ==
              AURORA_IOCTL_OK);
        struct aurora_ioctl_bo_alloc b1;
        memset(&b1, 0, sizeof(b1));
        b1.hdr.abi_version = 1u;
        b1.hdr.size = (uint32_t)sizeof(b1);
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_BO_ALLOC, &b1) ==
              AURORA_IOCTL_ERR_PROTO);
        memset(&b1, 0, sizeof(b1));
        b1.hdr.abi_version = 2u;
        b1.hdr.size = (uint32_t)sizeof(b1);
        b1.size = 4096u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_BO_ALLOC, &b1) ==
              AURORA_IOCTL_OK);
        CHECK(b1.handle != 0u);
        CHECK(aurora_shim_bo_free(s, b1.handle) == AURORA_IOCTL_OK);
        struct aurora_ioctl_cq cq1;
        memset(&cq1, 0, sizeof(cq1));
        cq1.hdr.abi_version = 2u;
        cq1.hdr.size = (uint32_t)sizeof(cq1);
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &cq1) ==
              AURORA_IOCTL_ERR_PROTO);
        CHECK(aurora_shim_ctx_destroy(s, c1.context_id) == AURORA_IOCTL_OK);
    }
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


static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static void fill_signed_manifest(aurora_shim *s, uint32_t addr) {
    static const uint32_t words[26] = {
        0x47505553u, 0x75u, 0x10u, 0u, 0x4750564cu, 0x74u, 0u, 0u,
        0x90888354u, 0x5ad41867u, 0x28fbfe00u, 0xee3d68a3u,
        0x00ebfea8u, 0xb4888a71u, 0x6d213177u, 0x2a165902u,
        0x4155524fu, 0x524f4f54u, 0xc369e372u, 0x0af1d223u,
        0x38502eabu, 0x9383eb00u, 0xcea263a3u, 0x477a3cb9u,
        0xc9751bd8u, 0xcc5f8abdu
    };
    static const uint8_t payload[16] = {
        0x11,0x22,0x33,0x44,0x55,0x66,0x77,0x88,
        0x99,0xaa,0xbb,0xcc,0xdd,0xee,0xff,0x00
    };
    uint8_t buf[128];
    memset(buf, 0, sizeof(buf));
    for (unsigned i = 0; i < 26u; i++) put_le32(buf + 4u * i, words[i]);
    CHECK(aurora_shim_mem_write(s, addr, buf, sizeof(buf)) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_mem_write(s, addr + 128u, payload, sizeof(payload)) ==
          AURORA_IOCTL_OK);
}

static void test_v3_process_msix(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) return;
    struct aurora_ioctl_ctx_create c;
    CHECK(aurora_shim_ctx_create(s, 7u, &c) == AURORA_IOCTL_OK);
    struct aurora_ioctl_proc_create pc;
    memset(&pc, 0, sizeof(pc));
    pc.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    pc.hdr.size = (uint32_t)sizeof(pc);
    pc.context_id = c.context_id;
    pc.owner_key = 0x5au;
    pc.queue_mask = 0x03u;
    pc.vector_mask = 0x0fu;
    pc.mmio_base = 0x24e0u;
    pc.mmio_size = 0x60u;
    pc.msi_base = 0x30000u;
    pc.msi_size = 0x2000u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pc) ==
          AURORA_IOCTL_OK);
    CHECK(pc.process_id != 0u && pc.domain == c.hw_context);
    CHECK(pc.generation == 1u);
    struct aurora_ioctl_proc_create dup = pc;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &dup) ==
          AURORA_IOCTL_ERR_BUSY);
    struct aurora_ioctl_proc_query pq;
    memset(&pq, 0, sizeof(pq));
    pq.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    pq.hdr.size = (uint32_t)sizeof(pq);
    pq.process_id = pc.process_id;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_QUERY, &pq) ==
          AURORA_IOCTL_OK);
    CHECK(pq.context_id == c.context_id && pq.owner_key == 0x5au);
    CHECK(pq.queue_mask == 0x03u && pq.vector_mask == 0x0fu);
    CHECK(pq.mmio_base == 0x24e0u && pq.mmio_size == 0x60u);
    CHECK(pq.msi_base == 0x30000u && pq.msi_size == 0x2000u);
    struct aurora_ioctl_proc_mmio pm;
    for (int pass = 0; pass < 2; pass++) {
        memset(&pm, 0, sizeof(pm));
        pm.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        pm.hdr.size = (uint32_t)sizeof(pm);
        pm.process_id = pc.process_id;
        pm.width = 4u;
        pm.write = pass == 0 ? 1u : 0u;
        pm.offset = 0x24e4u;
        pm.data = 0x1234u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_MMIO, &pm) ==
              AURORA_IOCTL_OK);
        CHECK(pm.allowed == 1u && pm.status == 0u);
        if (pass == 1) CHECK(pm.data == 0x1234u);
    }
    memset(&pm, 0, sizeof(pm));
    pm.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    pm.hdr.size = (uint32_t)sizeof(pm);
    pm.process_id = pc.process_id;
    pm.width = 4u;
    pm.offset = 0x2540u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_MMIO, &pm) ==
          AURORA_IOCTL_ERR_PERM);
    CHECK(pm.allowed == 0u && pm.status == 1u);
    /* MSI-X config, route, mask, query and negative vector/process matrix. */
    struct aurora_ioctl_msix_config mc;
    memset(&mc, 0, sizeof(mc));
    mc.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    mc.hdr.size = (uint32_t)sizeof(mc);
    mc.hdr.flags = AURORA_IOCTL_MSIX_F_SET_ROUTE |
                   AURORA_IOCTL_MSIX_F_SET_SRC_MASK;
    mc.process_id = pc.process_id;
    mc.vector = 0u;
    mc.address = 0x31000u;
    mc.data = 0x12345678u;
    mc.enable = 1u;
    mc.mask = 0u;
    mc.enable_engine = 1u;
    mc.src_route = 0x2u; /* q0 -> vector 2 */
    mc.src_mask = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mc) ==
          AURORA_IOCTL_OK);
    CHECK(mc.status != 0u);
    mc.vector = 8u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mc) ==
          AURORA_IOCTL_ERR_RANGE);
    mc.vector = 5u; /* process vector_mask only allows 0..3 */
    mc.address = 0x31040u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mc) ==
          AURORA_IOCTL_ERR_PERM);
    mc.vector = 1u;
    mc.address = 0x31002u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mc) ==
          AURORA_IOCTL_ERR_FAULT);
    mc.address = 0x31000u;
    mc.clear_fault = 1u;
    mc.vector = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mc) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_msix_ack ma;
    memset(&ma, 0, sizeof(ma));
    ma.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    ma.hdr.size = (uint32_t)sizeof(ma);
    ma.process_id = pc.process_id;
    ma.ack_mask = 0xffu;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_ACK, &ma) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_msix_query mq;
    memset(&mq, 0, sizeof(mq));
    mq.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    mq.hdr.size = (uint32_t)sizeof(mq);
    mq.process_id = pc.process_id;
    mq.vector = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_QUERY, &mq) ==
          AURORA_IOCTL_OK);
    CHECK(mq.address == 0x31000u && mq.data == 0x12345678u);
    CHECK(mq.src_route == 0x2u && mq.vec_enable_mask == 1u);
    /* Route q0 -> vector 0 and verify real mock delivery/coalescing/ack. */
    mc.hdr.flags = AURORA_IOCTL_MSIX_F_SET_ROUTE |
                   AURORA_IOCTL_MSIX_F_SET_SRC_MASK;
    mc.process_id = pc.process_id;
    mc.vector = 0u; mc.address = 0x31000u; mc.data = 0x12345678u;
    mc.enable = 1u; mc.mask = 0u; mc.enable_engine = 1u;
    mc.clear_fault = 0u; mc.src_route = 0u; mc.src_mask = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mc) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_queue_create qc;
    CHECK(aurora_shim_queue_create(s, c.context_id, 0x100u, 0x40000u,
                                   0u, 0u,
                                   AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                                   0u, &qc) == AURORA_IOCTL_OK);
    struct aurora_ioctl_doorbell_arm da;
    CHECK(aurora_shim_doorbell_arm(s, c.context_id, qc.queue_id, &da) ==
          AURORA_IOCTL_OK);
    CHECK(da.owner == 0x5au && da.doorbell_slot < 8u);
    struct aurora_ioctl_doorbell_ring dr;
    CHECK(aurora_shim_doorbell_ring(s, c.context_id, qc.queue_id,
                                    da.generation, 0x5au, 0u, &dr) ==
          AURORA_IOCTL_OK);
    uint8_t wbuf[4];
    CHECK(aurora_shim_mem_read(s, 0x31000u, wbuf, 4u) == AURORA_IOCTL_OK);
    CHECK(get_u32(wbuf, 0) == 0x12345678u);
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_QUERY, &mq) ==
          AURORA_IOCTL_OK);
    CHECK(mq.delivered >= 1u && (mq.pending & 1u) != 0u);
    /* Coalesced second event while pending does not deliver again until ack. */
    CHECK(aurora_shim_doorbell_ring(s, c.context_id, qc.queue_id,
                                    da.generation, 0x5au, 0x10u, &dr) ==
          AURORA_IOCTL_OK);
    ma.vector = 0u; ma.ack_mask = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_ACK, &ma) == AURORA_IOCTL_OK);
    CHECK((ma.pending & 1u) == 0u && ma.delivered >= 1u);
    CHECK(aurora_shim_queue_destroy(s, c.context_id, qc.queue_id) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_proc_destroy pd;
    memset(&pd, 0, sizeof(pd));
    pd.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    pd.hdr.size = (uint32_t)sizeof(pd);
    pd.process_id = pc.process_id;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_DESTROY, &pd) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, c.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_v3_nvm_rot(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) return;
    const uint32_t maddr = 0x10000u;
    fill_signed_manifest(s, maddr);
    struct aurora_ioctl_nvm n;
    memset(&n, 0, sizeof(n));
    n.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    n.hdr.size = (uint32_t)sizeof(n);
    n.command = AURORA_IOCTL_NVM_CMD_INFO;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_OK);
    CHECK(n.active_slot == 0u && n.version == 0x74u && n.floor == 0x74u);
    n.command = AURORA_IOCTL_NVM_CMD_SIGN_VERIFY;
    n.addr = maddr; n.length = 16u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_OK);
    CHECK(n.status == 0u && n.version == 0x75u);
    /* Tamper payload byte and require loud signature/hash reject. */
    uint8_t b = 0;
    CHECK(aurora_shim_mem_read(s, maddr + 128u, &b, 1u) == AURORA_IOCTL_OK);
    b ^= 0xffu;
    CHECK(aurora_shim_mem_write(s, maddr + 128u, &b, 1u) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_ERR_FAULT);
    CHECK(n.status == 4u);
    fill_signed_manifest(s, maddr);
    n.command = AURORA_IOCTL_NVM_CMD_ERASE; n.slot = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_ERR_BUSY);
    n.command = AURORA_IOCTL_NVM_CMD_TORN_WRITE; n.slot = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_OK);
    n.command = AURORA_IOCTL_NVM_CMD_RECOVER;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_ERR_FAULT);
    CHECK(n.status == 10u && n.active_slot == 0u);
    /* Power-cut injection in program stages an incomplete slot. */
    n.command = AURORA_IOCTL_NVM_CMD_POWER_CUT;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_OK);
    n.command = AURORA_IOCTL_NVM_CMD_PROGRAM; n.addr = maddr;
    n.length = 16u; n.slot = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_OK);
    n.command = AURORA_IOCTL_NVM_CMD_BOOT;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_ERR_FAULT);
    CHECK(n.status == 9u && n.active_slot == 0u);
    /* Clean program + boot activates 0x75 and raises the anti-rollback floor. */
    n.command = AURORA_IOCTL_NVM_CMD_PROGRAM;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_OK);
    n.command = AURORA_IOCTL_NVM_CMD_BOOT;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_OK);
    CHECK(n.active_slot == 1u && n.version == 0x75u && n.floor == 0x75u);
    CHECK(n.boot_count == 3u);
    /* Downgrade manifest (0x74) is rejected against floor 0x75. */
    {
        static const uint32_t oldw[26] = {
            0x47505553u, 0x00000074u, 0x00000010u, 0x00000000u,
            0x4750564au, 0x00000073u, 0x00000000u, 0x00000000u,
            0x90888354u, 0x5ad41867u, 0x28fbfe00u, 0xee3d68a3u,
            0x00ebfea8u, 0xb4888a71u, 0x6d213177u, 0x2a165902u,
            0x4155524fu, 0x524f4f54u, 0xc638bfebu, 0xc7bc5a59u,
            0x80259cf9u, 0xf8753707u, 0x4f01cf0fu, 0x942548a6u,
            0xe267c21cu, 0x760d9e1cu
        };
        uint8_t buf[128];
        memset(buf, 0, sizeof(buf));
        for (unsigned i = 0; i < 26u; i++) put_le32(buf + 4u * i, oldw[i]);
        CHECK(aurora_shim_mem_write(s, maddr, buf, sizeof(buf)) ==
              AURORA_IOCTL_OK);
    }
    n.command = AURORA_IOCTL_NVM_CMD_SIGN_VERIFY;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_ERR_FAULT);
    CHECK(n.status == 5u);
    n.command = AURORA_IOCTL_NVM_CMD_ERASE; n.slot = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_ERR_BUSY);
    n.command = AURORA_IOCTL_NVM_CMD_ERASE; n.slot = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &n) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_v3_cq_and_svc(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) return;
    struct aurora_ioctl_cq c;
    memset(&c, 0, sizeof(c));
    c.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    c.hdr.size = (uint32_t)sizeof(c);
    c.command = AURORA_IOCTL_CQ_CMD_ENABLE;
    c.flags = AURORA_IOCTL_CQ_F_ENABLE | AURORA_IOCTL_CQ_F_IRQ_ENABLE;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    for (unsigned i = 0; i < 2u; i++) {
        c.command = AURORA_IOCTL_CQ_CMD_CONFIG_RING;
        c.ring = i; c.ring_base = 0x80000u + i * 0x1000u;
        c.ring_size = 0x100u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    }
    uint8_t sg[128];
    memset(sg, 0, sizeof(sg));
    put_le32(sg + 0, 0u | (2u << 8) | (1u << 16)); /* ring0, 2 words, IRQ */
    put_le32(sg + 8, 0x60000u);
    put_le32(sg + 32, 1u | (1u << 8) | (1u << 16) | (1u << 17)); /* ring1, abort */
    put_le32(sg + 40, 0x60010u);
    put_le32(sg + 64, 0u | (1u << 8));
    put_le32(sg + 72, 0x60020u);
    uint8_t src[0x40];
    for (unsigned i = 0; i < sizeof(src); i++) src[i] = (uint8_t)(0xa0u + i);
    CHECK(aurora_shim_mem_write(s, 0x60000u, src, sizeof(src)) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_mem_write(s, 0x70000u, sg, sizeof(sg)) == AURORA_IOCTL_OK);
    c.command = AURORA_IOCTL_CQ_CMD_SUBMIT;
    c.sg_addr = 0x70000u; c.sg_count = 3u; c.ring = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    CHECK((c.status & 0x20u) != 0u); /* aborted after entry 1 */
    CHECK((c.status & 0x10u) == 0u);
    CHECK(c.status & (1u << 8)); /* ring0 IRQ pending */
    CHECK(c.ring_count == 1u && c.ring_tail == 8u);
    uint8_t out[8];
    CHECK(aurora_shim_mem_read(s, 0x80000u, out, sizeof(out)) == AURORA_IOCTL_OK);
    CHECK(memcmp(out, src, 8u) == 0);
    /* Submitted data on ring1 came from entry1. */
    CHECK(aurora_shim_mem_read(s, 0x81000u, out, 4u) == AURORA_IOCTL_OK);
    CHECK(out[0] == 0xb0u && out[3] == 0xb3u);
    /* Fault latch rejects further submit until cleared; wipe ring0 isolated. */
    c.command = AURORA_IOCTL_CQ_CMD_SUBMIT;
    c.sg_addr = 0x70000u; c.sg_count = 0u; c.ring = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    CHECK((c.status & 0x4u) != 0u);
    CHECK((c.last_fault & 0xffu) == 3u);
    c.command = AURORA_IOCTL_CQ_CMD_SUBMIT;
    c.sg_addr = 0x70000u; c.sg_count = 3u; c.ring = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    CHECK((c.last_fault & 0xffu) == 11u);
    c.command = AURORA_IOCTL_CQ_CMD_CLEAR_FAULT;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    c.command = AURORA_IOCTL_CQ_CMD_WIPE_RING; c.ring = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    c.command = AURORA_IOCTL_CQ_CMD_GET_STATE; c.ring = 1u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    CHECK(c.ring_count == 1u && c.ring_tail == 4u);
    /* Overflow/backpressure fault on a small ring. */
    c.command = AURORA_IOCTL_CQ_CMD_CONFIG_RING;
    c.ring = 2u; c.ring_base = 0x82000u; c.ring_size = 64u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    uint8_t big[128];
    memset(big, 0, sizeof(big));
    for (unsigned e = 0; e < 3u; e++) {
        put_le32(big + e * 32u, 2u | (8u << 8));
        put_le32(big + e * 32u + 8u, 0x60000u);
    }
    CHECK(aurora_shim_mem_write(s, 0x71000u, big, sizeof(big)) == AURORA_IOCTL_OK);
    c.command = AURORA_IOCTL_CQ_CMD_SUBMIT; c.sg_addr = 0x71000u; c.sg_count = 3u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    CHECK((c.last_fault & 0xffu) == 6u);
    CHECK(c.status & (1u << 14)); /* ring2 full */
    c.command = AURORA_IOCTL_CQ_CMD_RESET;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &c) == AURORA_IOCTL_OK);
    CHECK(c.status == 0u);

    /* Extended service split: legacy PM/SEC and ext NVM/TELEM ownership. */
    struct aurora_ioctl_svc v;
    memset(&v, 0, sizeof(v));
    v.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    v.hdr.size = (uint32_t)sizeof(v);
    v.opcode = AURORA_IOCTL_SVC_EXT_CAP;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_OK);
    CHECK(v.reply == AURORA_IOCTL_SVC_EXT_CAP_VALUE);
    v.opcode = AURORA_IOCTL_SVC_CLAIM; v.service = 2u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_ERR_INVAL);
    v.opcode = AURORA_IOCTL_SVC_EXT_CLAIM; v.service = 2u; v.owner = 0x11u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_OK);
    v.opcode = AURORA_IOCTL_SVC_EXT_CLAIM; v.owner = 0x22u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_ERR_FAULT);
    CHECK(v.reply == 2u);
    v.opcode = AURORA_IOCTL_SVC_EXT_QUERY; v.owner = 0u; v.field = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_OK);
    CHECK((v.reply & 0xffu) == 0x05u);
    v.opcode = AURORA_IOCTL_SVC_EXT_AUTH; v.owner = 0x11u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_OK);
    v.opcode = AURORA_IOCTL_SVC_EXT_RELEASE; v.owner = 0x11u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_OK);
    v.opcode = AURORA_IOCTL_SVC_EXT_CLAIM; v.service = 3u; v.owner = 0x33u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_OK);
    v.opcode = AURORA_IOCTL_SVC_EXT_CLEAR; v.owner = 0x33u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_OK);
    v.opcode = AURORA_IOCTL_SVC_EXT_RELEASE; v.owner = 0x33u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &v) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}


static void test_uapi_transport_boundary(void) {
    CHECK(aurora_uapi_open(NULL, 0u) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_uapi_open(NULL, 0x100u) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_uapi_ioctl(0, AURORA_IOCTL_GET_VERSION, NULL) ==
          AURORA_IOCTL_ERR_NOENT);
    int fd = aurora_uapi_open(NULL, AURORA_UAPI_F_RDWR);
    CHECK(fd > 0);
    if (fd <= 0) return;
    CHECK(strcmp(aurora_uapi_backend(fd), "mock") == 0);
    CHECK(aurora_uapi_ioctl(fd, AURORA_IOCTL_GET_VERSION, NULL) ==
          AURORA_IOCTL_ERR_INVAL);
    struct aurora_ioctl_version ver;
    memset(&ver, 0, sizeof(ver));
    ver.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    ver.hdr.size = (uint32_t)sizeof(ver);
    CHECK(aurora_uapi_ioctl(fd, AURORA_IOCTL_GET_VERSION, &ver) ==
          AURORA_IOCTL_OK);
    CHECK(ver.kernel_abi_version == 3u && ver.driver_version == 0x00030000u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_SYS_TRANSPORT) != 0u);
    /* Legacy v1/v2 through the transport boundary. */
    struct aurora_ioctl_ctx_create c;
    memset(&c, 0, sizeof(c));
    c.hdr.abi_version = 1u; c.hdr.size = (uint32_t)sizeof(c);
    CHECK(aurora_uapi_ioctl(fd, AURORA_IOCTL_CTX_CREATE, &c) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_bo_alloc ba;
    memset(&ba, 0, sizeof(ba));
    ba.hdr.abi_version = 2u; ba.hdr.size = (uint32_t)sizeof(ba);
    ba.size = 4096u;
    CHECK(aurora_uapi_ioctl(fd, AURORA_IOCTL_BO_ALLOC, &ba) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_bo_free bf;
    memset(&bf, 0, sizeof(bf));
    bf.hdr.abi_version = 2u;
    bf.hdr.size = (uint32_t)sizeof(bf);
    bf.handle = ba.handle;
    CHECK(aurora_uapi_ioctl(fd, AURORA_IOCTL_BO_FREE, &bf) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_cq cq;
    memset(&cq, 0, sizeof(cq));
    cq.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    cq.hdr.size = (uint32_t)sizeof(cq);
    cq.command = AURORA_IOCTL_CQ_CMD_INFO;
    CHECK(aurora_uapi_ioctl(fd, AURORA_IOCTL_CQ, &cq) == AURORA_IOCTL_OK);
    cq.hdr.abi_version = 2u;
    CHECK(aurora_uapi_ioctl(fd, AURORA_IOCTL_CQ, &cq) ==
          AURORA_IOCTL_ERR_PROTO);
    CHECK(aurora_uapi_ioctl(fd, 0x12345678u, &cq) == AURORA_IOCTL_ERR_NOSYS);
    CHECK(aurora_uapi_ioctl(fd + 100, AURORA_IOCTL_GET_VERSION, &ver) ==
          AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_uapi_close(fd) == AURORA_IOCTL_OK);
    CHECK(aurora_uapi_close(fd) == AURORA_IOCTL_ERR_NOENT);
    CHECK(aurora_uapi_backend(fd) == NULL);
}
static void test_v3_same_va_vm_isolation(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) return;
    struct aurora_ioctl_ctx_create ca, cb;
    CHECK(aurora_shim_ctx_create(s, 0x11u, &ca) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_create(s, 0x22u, &cb) == AURORA_IOCTL_OK);
    struct aurora_ioctl_proc_create pa, pb;
    memset(&pa, 0, sizeof(pa));
    pa.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    pa.hdr.size = (uint32_t)sizeof(pa);
    pa.context_id = ca.context_id;
    pa.owner_key = 0x21u;
    pa.queue_mask = 0x03u;
    pa.mmio_base = 0x24e0u;
    pa.mmio_size = 0x40u;
    pa.msi_base = 0x30000u;
    pa.msi_size = 0x1000u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pa) ==
          AURORA_IOCTL_OK);
    pb = pa;
    pb.context_id = cb.context_id;
    pb.owner_key = 0x42u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pb) ==
          AURORA_IOCTL_OK);
    CHECK(pa.domain == ca.hw_context && pb.domain == cb.hw_context);

    struct aurora_ioctl_bo_alloc boa, bob;
    CHECK(aurora_shim_bo_alloc(s, ca.context_id, 0x3000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u, &boa) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_alloc(s, cb.context_id, 0x3000u,
                               AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u, &bob) ==
          AURORA_IOCTL_OK);
    CHECK(boa.gpu_addr != bob.gpu_addr);
    const uint64_t VA = 0x60000000ull;
    struct aurora_ioctl_vm_bind bad;
    CHECK(aurora_shim_vm_bind(s, cb.context_id, boa.handle, VA, 0u, 0x3000u,
                              AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                              0u, 0u, 0u, 0u, &bad) == AURORA_IOCTL_ERR_PERM);
    struct aurora_ioctl_vm_bind vba, vbb;
    CHECK(aurora_shim_vm_bind(s, ca.context_id, boa.handle, VA, 0u, 0x3000u,
                              AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                              0u, 0u, 0u, 0u, &vba) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_bind(s, cb.context_id, bob.handle, VA, 0u, 0x3000u,
                              AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                              0u, 0u, 0u, 0u, &vbb) == AURORA_IOCTL_OK);
    CHECK(vba.pt_root != 0u && vbb.pt_root != 0u &&
          vba.pt_root != vbb.pt_root);
    struct aurora_ioctl_vm_query vqa, vqb;
    CHECK(aurora_shim_vm_query(s, ca.context_id, &vqa) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_query(s, cb.context_id, &vqb) == AURORA_IOCTL_OK);
    CHECK(vqa.vmid == 0x11u && vqb.vmid == 0x22u &&
          vqa.mapping_count == 1u && vqb.mapping_count == 1u);
    CHECK((vqa.state_flags & AURORA_IOCTL_VM_STATE_ENABLED) != 0u);
    CHECK(aurora_shim_vm_bind(s, ca.context_id, boa.handle, VA, 0u, 0x1000u,
                              AURORA_IOCTL_VM_F_READ, 0u, 0u, 0u, 0u,
                              &bad) == AURORA_IOCTL_ERR_BUSY);
    struct aurora_ioctl_queue_create qbad;
    CHECK(aurora_shim_queue_create(s, cb.context_id, 0x100u, VA, 1u, 2u,
                                   AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                                   0x21u, &qbad) == AURORA_IOCTL_ERR_PERM);
    struct aurora_ioctl_queue_create qa, qb;
    CHECK(aurora_shim_queue_create(s, ca.context_id, 0x100u, VA, 1u, 2u,
                                   AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                                   0u, &qa) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_create(s, cb.context_id, 0x100u, VA, 2u, 2u,
                                   AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                                   0u, &qb) == AURORA_IOCTL_OK);
    CHECK(qa.owner == 0x21u && qb.owner == 0x42u);
    CHECK(qa.doorbell_slot != qb.doorbell_slot);
    struct aurora_ioctl_proc_mmio pm;
    memset(&pm, 0, sizeof(pm));
    pm.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    pm.hdr.size = (uint32_t)sizeof(pm);
    pm.process_id = pa.process_id;
    pm.width = 4u;
    pm.offset = 0x24e4u;
    pm.write = 1u;
    pm.data = 0x55AA55AAu;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_MMIO, &pm) ==
          AURORA_IOCTL_OK && pm.allowed == 1u && pm.status == 0u);
    pm.write = 0u;
    pm.data = 0u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_MMIO, &pm) ==
          AURORA_IOCTL_OK && pm.data == 0x55AA55AAu);
    pm.offset = 0x2520u;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_MMIO, &pm) ==
          AURORA_IOCTL_ERR_PERM && pm.allowed == 0u && pm.status == 1u);

    CHECK(aurora_shim_queue_destroy(s, ca.context_id, qa.queue_id) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_destroy(s, cb.context_id, qb.queue_id) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_vm_unbind vu;
    CHECK(aurora_shim_vm_unbind(s, ca.context_id, VA, 0x3000u, &vu) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_vm_unbind(s, cb.context_id, VA, 0x3000u, &vu) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_proc_destroy pd;
    memset(&pd, 0, sizeof(pd));
    pd.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
    pd.hdr.size = (uint32_t)sizeof(pd);
    pd.process_id = pa.process_id;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_DESTROY, &pd) ==
          AURORA_IOCTL_OK);
    pd.process_id = pb.process_id;
    CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_DESTROY, &pd) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, boa.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, bob.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, ca.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, cb.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);
}

static void test_v3_fw_mailbox_and_update(void) {
    aurora_shim *s = aurora_shim_open(NULL, NULL);
    CHECK(s != NULL);
    if (s == NULL) return;
    struct aurora_ioctl_version ver;
    CHECK(aurora_shim_get_version(s, &ver) == AURORA_IOCTL_OK);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_FW_MAILBOX) != 0u);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_FW_UPDATE_VALIDATE) != 0u);

    struct aurora_ioctl_fw_query fq;
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_PING, 0x12345678u,
                               &fq) == AURORA_IOCTL_OK);
    CHECK(fq.fw_status == 0u && fq.reply == 0x12345678u);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_HEARTBEAT, 0u,
                               &fq) == AURORA_IOCTL_OK);
    CHECK(fq.fw_status == 0u && fq.reply != 0u);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_BOOT_INFO, 0u,
                               &fq) == AURORA_IOCTL_OK);
    CHECK(fq.fw_status == 0u && fq.reply == 0x00000074u);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_IRQ_STATS, 0u,
                               &fq) == AURORA_IOCTL_OK);
    CHECK(fq.fw_status == 0u && fq.reply == 0u);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SCHED, 0u, &fq) ==
          AURORA_IOCTL_OK);
    CHECK(fq.fw_status == 0u && fq.reply == 0x000000F0u);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SCHED,
                               (3u << 8) | 2u, &fq) == AURORA_IOCTL_OK);
    CHECK(fq.fw_status == 0u && fq.reply == 0u);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SERVICE,
                               (AURORA_IOCTL_FW_SVC_PM << 24) |
                                   (0u << 16),
                               &fq) == AURORA_IOCTL_OK);
    CHECK(fq.fw_status == 0u && fq.reply == 0u);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SERVICE,
                               (AURORA_IOCTL_FW_SVC_SEC << 24) |
                                   (7u << 16),
                               &fq) == AURORA_IOCTL_OK);
    CHECK(fq.fw_status == 0u && fq.reply == 0x00007474u);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SERVICE,
                               (AURORA_IOCTL_FW_SVC_SEC << 24) |
                                   (9u << 16),
                               &fq) == AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SERVICE,
                               (2u << 24), &fq) == AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SERVICE, 1u, &fq) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SCHED, 8u, &fq) ==
          AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SCHED, 5u << 8,
                               &fq) == AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SCHED, 1u << 16,
                               &fq) == AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_fw_query(s, 6u, 0u, &fq) == AURORA_IOCTL_ERR_RANGE);
    CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_HEARTBEAT, 1u,
                               &fq) == AURORA_IOCTL_ERR_INVAL);

    const uint64_t HDR = 0x10000u;
    struct aurora_ioctl_fw_update_validate fu;
    write_fw_manifest(s, HDR, 0x75u, 4u, 0x47505546u, 0u, 0u, 0);
    CHECK_MSG(aurora_shim_fw_update_validate(s, HDR, &fu) ==
                  AURORA_IOCTL_OK,
              "fw validate failed: %s", aurora_shim_last_error_string(s));
    CHECK(fu.fw_status == 0u && fu.length == 4u &&
          fu.reply == 0x00040074u);
    write_fw_manifest(s, HDR, 0x75u, 4u, 0x47505546u, 0u, 0u, 1);
    CHECK(aurora_shim_fw_update_validate(s, HDR, &fu) == AURORA_IOCTL_OK);
    CHECK(fu.fw_status == 1u && fu.length == 4u &&
          fu.reply == 0x00040474u);
    write_fw_manifest(s, HDR, 0x75u, 4u, 0x12345678u, 0u, 0u, 0);
    CHECK(aurora_shim_fw_update_validate(s, HDR, &fu) == AURORA_IOCTL_OK);
    CHECK(fu.fw_status == 1u && fu.reply == 0x00040174u);
    write_fw_manifest(s, HDR, 0x75u, 4u, 0x47505546u, 1u, 0u, 0);
    CHECK(aurora_shim_fw_update_validate(s, HDR, &fu) == AURORA_IOCTL_OK);
    CHECK(fu.fw_status == 1u && fu.reply == 0x00040874u);
    write_fw_manifest(s, HDR, 0x75u, 4u, 0x47505546u, 0u, 1u, 0);
    CHECK(aurora_shim_fw_update_validate(s, HDR, &fu) == AURORA_IOCTL_OK);
    CHECK(fu.fw_status == 1u && fu.reply == 0x00040374u);
    write_fw_manifest(s, HDR, 0x74u, 4u, 0x47505546u, 0u, 0u, 0);
    CHECK(aurora_shim_fw_update_validate(s, HDR, &fu) == AURORA_IOCTL_OK);
    CHECK(fu.fw_status == 1u && fu.reply == 0x00040574u);
    write_fw_manifest(s, HDR, 0x75u, 0u, 0x47505546u, 0u, 0u, 0);
    CHECK(aurora_shim_fw_update_validate(s, HDR, &fu) == AURORA_IOCTL_OK);
    CHECK(fu.fw_status == 1u && fu.length == 0u &&
          fu.reply == 0x00000274u);
    write_fw_manifest(s, HDR, 0x75u, 0x4004u, 0x47505546u, 0u, 0u, 0);
    CHECK(aurora_shim_fw_update_validate(s, HDR, &fu) == AURORA_IOCTL_OK);
    CHECK(fu.fw_status == 1u && fu.reply == 0x40040274u);
    CHECK(aurora_shim_fw_update_validate(s, HDR + 2u, &fu) ==
          AURORA_IOCTL_ERR_INVAL);
    CHECK(aurora_shim_fw_update_validate(s, 0x10000000ull, &fu) ==
          AURORA_IOCTL_ERR_FAULT);
    {
        struct aurora_ioctl_fw_query badq;
        memset(&badq, 0, sizeof(badq));
        badq.hdr.abi_version = AURORA_IOCTL_ABI_VERSION_V2;
        badq.hdr.size = (uint32_t)sizeof(badq);
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_FW_QUERY, &badq) ==
              AURORA_IOCTL_ERR_PROTO);
        badq.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        badq.hdr.size = (uint32_t)sizeof(badq) - 4u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_FW_QUERY, &badq) ==
              AURORA_IOCTL_ERR_PROTO);
        badq.hdr.size = (uint32_t)sizeof(badq);
        badq.hdr.reserved = 1u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_FW_QUERY, &badq) ==
              AURORA_IOCTL_ERR_INVAL);
        badq.hdr.reserved = 0u;
        badq.reserved[0] = 1u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_FW_QUERY, &badq) ==
              AURORA_IOCTL_ERR_INVAL);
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
    test_v3_process_msix();
    test_v3_nvm_rot();
    test_v3_cq_and_svc();
    test_uapi_transport_boundary();
    test_v3_same_va_vm_isolation();
    test_v3_fw_mailbox_and_update();
    if (failures != 0) {
        fprintf(stderr, "test_aurora_ioctl: %d/%d checks FAILED\n", failures,
                checks);
        return 1;
    }
    printf("test_aurora_ioctl: PASS (%d checks)\n", checks);
    return 0;
}
