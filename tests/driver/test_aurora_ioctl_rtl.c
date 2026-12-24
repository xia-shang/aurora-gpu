/*
 * Real Verilator RTL integration test for the bounded G7.5a/G7.5c ioctl shim.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Drives the existing aurora_sim script interface through sw/driver's
 * verilator-sim transport:
 *   - version/CP_CTX/A2H capability probe from real RTL registers;
 *   - MSI configuration/readback, then per-context queue/ring arm;
 *   - real vecadd DISPATCH through CP_CTX ring + fence + protected doorbell +
 *     MSI memory write, with exact 32-word output check;
 *   - protected doorbell generation rotation and hardware-negative stale
 *     generation rejection with A2H fault evidence;
 *   - real 16x16 triangle DRAW (VS -> rasterizer -> FS -> ROP) through a
 *     second graphics context/queue with byte-exact pixel checks;
 *   - G7.5c BO/VM bind: shim-built Sv39 page tables mapped at VA 0 and
 *     0x4000_0000, CP_CTX_PT_ENABLE/SATP/VMID + L2 policy readback, and a
 *     translated vecadd DISPATCH + TIMESTAMP whose ring/descriptor/data all
 *     traverse the real CP-VM and CU MMU paths.
 *
 * Exit 77 when the simulator or assembled fixtures are unavailable.
 */
#define _POSIX_C_SOURCE 200809L

#include "aurora_ioctl.h"
#include "aurora_shim.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

static uint8_t *read_file(const char *path, size_t *len_out) {
    if (path == NULL || path[0] == '\0') {
        return NULL;
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long n = ftell(f);
    if (n <= 0 || n > 1024 * 1024) {
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    uint8_t *buf = malloc((size_t)n);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        return NULL;
    }
    *len_out = got;
    return buf;
}

static void put_u32(uint8_t *p, size_t off, uint32_t v) {
    p[off + 0] = (uint8_t)(v & 0xffu);
    p[off + 1] = (uint8_t)((v >> 8) & 0xffu);
    p[off + 2] = (uint8_t)((v >> 16) & 0xffu);
    p[off + 3] = (uint8_t)((v >> 24) & 0xffu);
}

static void put_u64(uint8_t *p, size_t off, uint64_t v) {
    put_u32(p, off, (uint32_t)(v & 0xffffffffu));
    put_u32(p, off + 4, (uint32_t)(v >> 32));
}

static uint32_t get_u32(const uint8_t *p, size_t off) {
    return (uint32_t)p[off] | ((uint32_t)p[off + 1] << 8) |
           ((uint32_t)p[off + 2] << 16) | ((uint32_t)p[off + 3] << 24);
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

static void put_f32(uint8_t *p, size_t off, float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    put_u32(p, off, bits);
}

static void build_dispatch_desc(uint8_t *desc, uint64_t code,
                                uint32_t grid, uint32_t block) {
    memset(desc, 0, 64);
    put_u64(desc, 0x00, code);
    put_u32(desc, 0x08, 0u);
    put_u32(desc, 0x0c, 0u);
    put_u64(desc, 0x10, 0u);
    put_u32(desc, 0x20, grid);
    put_u32(desc, 0x24, 1u);
    put_u32(desc, 0x28, 1u);
    put_u32(desc, 0x2c, block);
    put_u32(desc, 0x30, 1u);
    put_u32(desc, 0x34, 1u);
    put_u32(desc, 0x3c, 0u);
}

/*
 * Triangle layout.  The checked-in gfx_triangle_fs.s shader hardcodes the
 * fragment buffer at 0x10000 and count address at 0x3000, so shader code and
 * constants live at 0x60000+ while those two buffers keep their checked-in
 * addresses.  The layout stays clear of vecadd (0..0x2000), its descriptor
 * (0x30000), rings (0x40000/0x41000), MSI target (0x38000), and colour
 * buffer (0x80000).
 */
#define TRI_VS_CODE 0x60000ull
#define TRI_FS_CODE 0x60800ull
#define TRI_VERTEX_IN 0x61000ull
#define TRI_VS_CONST 0x61400ull
#define TRI_FS_CONST 0x61480ull
#define TRI_VERTEX_OUT 0x62000ull
#define TRI_COUNT_ADDR 0x3000ull
#define TRI_FRAG_BASE 0x10000ull
#define TRI_COLOR 0x80000ull
#define TRI_DESC 0x63000ull
#define TRI_VIEW 16u
#define TRI_FILL_COLOR 0xFF00FF00u

static void build_triangle_scene(aurora_shim *s, const uint8_t *vs,
                                 size_t vs_len, const uint8_t *fs,
                                 size_t fs_len) {
    CHECK(aurora_shim_mem_write(s, TRI_VS_CODE, vs, vs_len) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_mem_write(s, TRI_FS_CODE, fs, fs_len) ==
          AURORA_IOCTL_OK);

    uint8_t vs_const[32];
    memset(vs_const, 0, sizeof(vs_const));
    put_f32(vs_const, 0, 0.5f);
    put_f32(vs_const, 4, -0.5f);
    put_f32(vs_const, 8, (float)TRI_VIEW);
    put_f32(vs_const, 12, 65536.0f);
    put_f32(vs_const, 16, 16777215.0f);
    put_f32(vs_const, 20, 1.0f);
    put_u32(vs_const, 24, (uint32_t)TRI_VERTEX_IN);
    put_u32(vs_const, 28, (uint32_t)TRI_VERTEX_OUT);
    CHECK(aurora_shim_mem_write(s, TRI_VS_CONST, vs_const, sizeof(vs_const)) ==
          AURORA_IOCTL_OK);
    uint8_t fs_const[4];
    put_u32(fs_const, 0, 1u);
    CHECK(aurora_shim_mem_write(s, TRI_FS_CONST, fs_const, sizeof(fs_const)) ==
          AURORA_IOCTL_OK);

    const float verts[3][3] = {
        {-0.8f, -0.8f, 0.0f}, {0.8f, -0.8f, 0.0f}, {0.0f, 0.8f, 0.0f}};
    uint8_t vin[3 * 16];
    memset(vin, 0, sizeof(vin));
    for (unsigned i = 0; i < 3; i++) {
        put_f32(vin, 16u * i + 0, verts[i][0]);
        put_f32(vin, 16u * i + 4, verts[i][1]);
        put_u32(vin, 16u * i + 8, TRI_FILL_COLOR);
        put_f32(vin, 16u * i + 12, verts[i][2]);
    }
    CHECK(aurora_shim_mem_write(s, TRI_VERTEX_IN, vin, sizeof(vin)) ==
          AURORA_IOCTL_OK);

    uint8_t desc[128];
    memset(desc, 0, sizeof(desc));
    put_u64(desc, 0x00, TRI_VS_CODE);
    put_u64(desc, 0x08, TRI_VS_CONST);
    put_u32(desc, 0x10, 1u);
    put_u32(desc, 0x14, 1u);
    put_u32(desc, 0x18, 1u);
    put_u32(desc, 0x1c, 3u);
    put_u32(desc, 0x20, 1u);
    put_u32(desc, 0x24, 1u);
    put_u32(desc, 0x28, 3u);
    put_u32(desc, 0x2c, 1u);
    put_u64(desc, 0x30, TRI_VERTEX_OUT);
    put_u64(desc, 0x38, TRI_FRAG_BASE);
    put_u64(desc, 0x40, TRI_COLOR);
    put_u64(desc, 0x48, 0u);
    put_u64(desc, 0x50, TRI_COUNT_ADDR);
    put_u64(desc, 0x58, TRI_FS_CODE);
    put_u64(desc, 0x60, TRI_FS_CONST);
    put_u32(desc, 0x68, 0u);
    put_u32(desc, 0x6c, 0xFu << 6); /* RGBA write mask, depth off */
    put_u32(desc, 0x70, TRI_VIEW);
    put_u32(desc, 0x74, TRI_VIEW);
    put_u64(desc, 0x78, 0u);
    CHECK(aurora_shim_mem_write(s, TRI_DESC, desc, sizeof(desc)) ==
          AURORA_IOCTL_OK);
}

int main(void) {
    const char *sim = getenv("AURORA_SIM");
    if (sim == NULL || sim[0] == '\0') {
        fprintf(stderr, "test_aurora_ioctl_rtl: SKIP: AURORA_SIM unset\n");
        return 77;
    }
    if (access(sim, X_OK) != 0) {
        fprintf(stderr, "test_aurora_ioctl_rtl: SKIP: simulator not found at '%s'\n",
                sim);
        return 77;
    }
    const char *vecadd_path = getenv("AURORA_VECADD_IMG");
    const char *vs_path = getenv("AURORA_TRIANGLE_VS_BIN");
    const char *fs_path = getenv("AURORA_TRIANGLE_FS_BIN");
    if (vecadd_path == NULL || vs_path == NULL || fs_path == NULL) {
        fprintf(stderr,
                "test_aurora_ioctl_rtl: SKIP: fixture paths not configured\n");
        return 77;
    }
    size_t vecadd_len = 0, vs_len = 0, fs_len = 0;
    uint8_t *vecadd = read_file(vecadd_path, &vecadd_len);
    uint8_t *vs = read_file(vs_path, &vs_len);
    uint8_t *fs = read_file(fs_path, &fs_len);
    if (vecadd == NULL || vs == NULL || fs == NULL) {
        fprintf(stderr, "test_aurora_ioctl_rtl: SKIP: fixtures missing "
                        "(vecadd=%s vs=%s fs=%s)\n",
                vecadd_path, vs_path, fs_path);
        free(vecadd);
        free(vs);
        free(fs);
        return 77;
    }
    {
        const char *fw = getenv("AURORA_GPU_FW");
        if ((fw == NULL || access(fw, R_OK) != 0) &&
            access("build/gpu-fw/gpu_fw.bin", R_OK) != 0) {
            fprintf(stderr, "test_aurora_ioctl_rtl: SKIP: firmware image "
                            "missing (set AURORA_GPU_FW)\n");
            free(vecadd);
            free(vs);
            free(fs);
            return 77;
        }
    }

    const char *workdir = getenv("AURORA_TEST_WORKDIR");
    aurora_shim *s = aurora_shim_open(sim, workdir);
    if (s == NULL) {
        fprintf(stderr, "test_aurora_ioctl_rtl: cannot open simulator '%s'\n",
                sim);
        free(vecadd);
        free(vs);
        free(fs);
        return 1;
    }
    printf("test_aurora_ioctl_rtl: backend=%s\n",
           aurora_shim_backend_name(s));

    /* Real RTL capability/version probe (MAGIC/VERSION/CP_CTX_COUNT/A2H_CAP). */
    struct aurora_ioctl_version ver;
    CHECK_MSG(aurora_shim_get_version(s, &ver) == AURORA_IOCTL_OK,
              "version probe failed: %s", aurora_shim_last_error_string(s));
    CHECK(ver.device_version == 0x00010000u);
    CHECK(ver.capability_flags & AURORA_IOCTL_CAP_PROTECTED_DOORBELL);
    CHECK(ver.capability_flags & AURORA_IOCTL_CAP_MSI_SINGLE);
    CHECK((ver.capability_flags & AURORA_IOCTL_CAP_PACKET_RING) == 0u);

    /* Configure the single A2H MSI target (source 0 unmasked, fault masked). */
    struct aurora_ioctl_msi_config mc;
    CHECK_MSG(aurora_shim_msi_config(s, 0u, 0x38000u, 0xCAFEBABEu, 2u, 1u, 1u,
                                     &mc) == AURORA_IOCTL_OK,
              "msi config failed: %s", aurora_shim_last_error_string(s));
    CHECK(mc.enable_doorbell == 1u && mc.enable_msi == 1u);
    CHECK((mc.status & 0x03u) == 0x03u);
    uint32_t sentinel = 0x5a5a5a5au;
    CHECK(aurora_shim_mem_write(s, 0x38000u - 4u, &sentinel, 4u) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_mem_write(s, 0x38000u + 4u, &sentinel, 4u) ==
          AURORA_IOCTL_OK);

    /* Context 0 / protected compute queue. */
    struct aurora_ioctl_ctx_create c0;
    CHECK(aurora_shim_ctx_create(s, 0u, &c0) == AURORA_IOCTL_OK);
    struct aurora_ioctl_queue_create q0;
    CHECK_MSG(aurora_shim_queue_create(s, c0.context_id, 0x100u, 0x40000u, 2u,
                                       2u,
                                       AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                                       0xA1u, &q0) == AURORA_IOCTL_OK,
              "queue create failed: %s", aurora_shim_last_error_string(s));
    CHECK(q0.generation == 1u && q0.doorbell_slot < 8u && q0.owner == 0xA1u);

    /* Stage vecadd image + descriptor and submit a real CP DISPATCH+fence. */
    CHECK(aurora_shim_mem_write(s, 0u, vecadd, vecadd_len) == AURORA_IOCTL_OK);
    uint8_t desc[64];
    build_dispatch_desc(desc, 0u, 1u, 32u);
    CHECK(aurora_shim_mem_write(s, 0x30000u, desc, sizeof(desc)) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_queue_submit sub;
    CHECK_MSG(aurora_shim_queue_submit(s, c0.context_id, q0.queue_id,
                                       AURORA_IOCTL_WORK_DISPATCH,
                                       AURORA_IOCTL_WORK_F_FENCE_AFTER,
                                       0x30000u, &sub) == AURORA_IOCTL_OK,
              "vecadd submit failed: %s (%d)",
              aurora_shim_last_error_string(s), aurora_shim_last_error(s));
    CHECK(sub.fence_requested == 1u && sub.fence_seq == 1u &&
          sub.ring_tail == 16u);
    uint32_t cwords[32];
    CHECK(aurora_shim_mem_read(s, 0x2000u, cwords, sizeof(cwords)) ==
          AURORA_IOCTL_OK);
    for (unsigned i = 0; i < 32; i++) {
        CHECK_MSG(cwords[i] == i, "vecadd C[%u]=%u, expected %u", i,
                  cwords[i], i);
    }
    uint32_t msg = 0;
    CHECK(aurora_shim_mem_read(s, 0x38000u, &msg, 4u) == AURORA_IOCTL_OK);
    CHECK_MSG(msg == 0xCAFEBABEu, "MSI target=0x%x, expected 0xCAFEBABE", msg);
    uint32_t neighbor = 0;
    CHECK(aurora_shim_mem_read(s, 0x38000u - 4u, &neighbor, 4u) ==
          AURORA_IOCTL_OK && neighbor == sentinel);
    CHECK(aurora_shim_mem_read(s, 0x38000u + 4u, &neighbor, 4u) ==
          AURORA_IOCTL_OK && neighbor == sentinel);

    struct aurora_ioctl_fence_wait fw;
    CHECK(aurora_shim_fence_wait(s, c0.context_id, 1u, 1000000u, &fw) ==
          AURORA_IOCTL_OK);
    CHECK(fw.signaled == 1u && fw.completed_sequence == 1u);
    CHECK(aurora_shim_fence_wait(s, c0.context_id, 2u, 0u, &fw) ==
          AURORA_IOCTL_ERR_TIMEDOUT);
    struct aurora_ioctl_queue_query qq;
    CHECK(aurora_shim_queue_query(s, c0.context_id, q0.queue_id, &qq) ==
          AURORA_IOCTL_OK);
    CHECK(qq.ring_head == 16u && qq.ring_tail == 16u);
    CHECK(qq.submitted == 1u && qq.completed == 1u && qq.last_fence == 1u);
    CHECK(qq.doorbell_accepted == 1u);
    CHECK((qq.state_flags & AURORA_IOCTL_QUEUE_F_ARMED) != 0u);
    struct aurora_ioctl_msi_query mq;
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.delivered == 1u);
    CHECK((mq.pending & AURORA_IOCTL_MSI_SRC_DOORBELL) != 0u);
    struct aurora_ioctl_msi_ack ack;
    CHECK(aurora_shim_msi_ack(s, 3u, &ack) == AURORA_IOCTL_OK);
    CHECK(ack.pending == 0u && ack.delivered == 1u);

    /* Re-arm rotates the A2H generation (real RTL Q_STATE readback). */
    struct aurora_ioctl_doorbell_arm dba;
    CHECK_MSG(aurora_shim_doorbell_arm(s, c0.context_id, q0.queue_id, &dba) ==
                  AURORA_IOCTL_OK,
              "doorbell arm failed: %s", aurora_shim_last_error_string(s));
    CHECK(dba.generation == 2u);
    struct aurora_ioctl_doorbell_ring dbr;
    CHECK(aurora_shim_doorbell_ring(s, c0.context_id, q0.queue_id, 1u, 0xA1u,
                                    16u, &dbr) == AURORA_IOCTL_ERR_FAULT);
    CHECK(dbr.accepted == 0u);
    CHECK(dbr.fault_code == AURORA_IOCTL_A2H_FAULT_STALE_GENERATION);
    CHECK(dbr.last_reason == AURORA_IOCTL_DB_REASON_STALE_GENERATION);
    CHECK_MSG(dbr.fault_data ==
                  ((16u << 16) | (0xA1u << 8) | (1u << 4) |
                   (q0.doorbell_slot & 0xfu)),
              "doorbell fault_data=0x%x", dbr.fault_data);
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.delivered == 1u);
    CHECK((mq.pending & AURORA_IOCTL_MSI_SRC_FAULT) != 0u);
    CHECK(mq.faults == 1u &&
          mq.last_fault == AURORA_IOCTL_A2H_FAULT_STALE_GENERATION);
    CHECK(aurora_shim_msi_ack(s, 3u, &ack) == AURORA_IOCTL_OK);

    /* A valid protected doorbell with the rotated generation is accepted. */
    CHECK(aurora_shim_doorbell_ring(s, c0.context_id, q0.queue_id, 2u, 0u,
                                    16u, &dbr) == AURORA_IOCTL_OK);
    CHECK(dbr.accepted == 1u);
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.delivered == 2u);
    CHECK((mq.pending & AURORA_IOCTL_MSI_SRC_DOORBELL) != 0u);
    CHECK(aurora_shim_msi_ack(s, 3u, &ack) == AURORA_IOCTL_OK);

    /* Reconfigure the MSI data word for the graphics submission. */
    CHECK(aurora_shim_msi_config(s, 0u, 0x38000u, 0x12345678u, 2u, 1u, 1u,
                                 &mc) == AURORA_IOCTL_OK);

    /* Context 1 / protected graphics queue: real triangle DRAW. */
    struct aurora_ioctl_ctx_create c1;
    CHECK(aurora_shim_ctx_create(s, 0u, &c1) == AURORA_IOCTL_OK);
    CHECK(c1.hw_context != c0.hw_context);
    struct aurora_ioctl_queue_create q1;
    CHECK_MSG(aurora_shim_queue_create(s, c1.context_id, 0x100u, 0x41000u, 2u,
                                       1u,
                                       AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL,
                                       0xB2u, &q1) == AURORA_IOCTL_OK,
              "graphics queue create failed: %s",
              aurora_shim_last_error_string(s));
    build_triangle_scene(s, vs, vs_len, fs, fs_len);
    CHECK_MSG(aurora_shim_queue_submit(s, c1.context_id, q1.queue_id,
                                       AURORA_IOCTL_WORK_DRAW,
                                       AURORA_IOCTL_WORK_F_FENCE_AFTER,
                                       TRI_DESC, &sub) == AURORA_IOCTL_OK,
              "triangle submit failed: %s (%d)",
              aurora_shim_last_error_string(s), aurora_shim_last_error(s));
    CHECK(sub.fence_requested == 1u && sub.fence_seq == 1u);
    uint8_t color[TRI_VIEW * TRI_VIEW * 4];
    CHECK(aurora_shim_mem_read(s, TRI_COLOR, color, sizeof(color)) ==
          AURORA_IOCTL_OK);
    unsigned nonzero = 0;
    int bad_color = 0;
    for (unsigned i = 0; i < TRI_VIEW * TRI_VIEW; i++) {
        uint32_t px = get_u32(color, 4u * i);
        if (px != 0u) {
            if (px != TRI_FILL_COLOR) {
                bad_color = 1;
            }
            nonzero++;
        }
    }
    CHECK_MSG(nonzero >= 50u, "triangle painted %u pixels", nonzero);
    CHECK(bad_color == 0);
    uint32_t center = get_u32(color, 4u * (TRI_VIEW / 2u +
                                           TRI_VIEW * (TRI_VIEW / 2u)));
    CHECK_MSG(center == TRI_FILL_COLOR, "triangle center=0x%08x", center);
    CHECK(get_u32(color, 0) == 0u);
    CHECK(aurora_shim_mem_read(s, 0x38000u, &msg, 4u) == AURORA_IOCTL_OK);
    CHECK_MSG(msg == 0x12345678u, "MSI target after triangle=0x%x", msg);
    CHECK(aurora_shim_fence_wait(s, c1.context_id, 1u, 1000000u, &fw) ==
          AURORA_IOCTL_OK);
    {
        struct aurora_ioctl_fence_query badq;
        memset(&badq, 0, sizeof(badq));
        badq.hdr = (struct aurora_ioctl_hdr)AURORA_IOCTL_HDR_INIT(
            aurora_ioctl_fence_query);
        badq.hdr.size = (uint32_t)sizeof(badq) - 4u;
        badq.context_id = c1.context_id;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_FENCE_QUERY, &badq) ==
              AURORA_IOCTL_ERR_PROTO);
    }
    struct aurora_ioctl_fence_query fq;
    CHECK(aurora_shim_fence_query(s, c1.context_id, 1u, &fq) ==
          AURORA_IOCTL_OK);
    CHECK(fq.signaled == 1u && fq.submitted_sequence == 1u &&
          fq.completed_sequence == 1u);
    CHECK(aurora_shim_queue_query(s, c1.context_id, q1.queue_id, &qq) ==
          AURORA_IOCTL_OK);
    CHECK(qq.ring_head == 16u && qq.ring_tail == 16u);
    CHECK(qq.doorbell_accepted == 1u && qq.last_fence == 1u);
    CHECK(aurora_shim_msi_query(s, &mq) == AURORA_IOCTL_OK);
    CHECK(mq.delivered == 3u);
    CHECK((mq.pending & AURORA_IOCTL_MSI_SRC_DOORBELL) != 0u);
    CHECK(aurora_shim_msi_ack(s, 3u, &ack) == AURORA_IOCTL_OK);

    CHECK(aurora_shim_queue_destroy(s, c0.context_id, q0.queue_id) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_queue_destroy(s, c1.context_id, q1.queue_id) ==
          AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, c0.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_ctx_destroy(s, c1.context_id) == AURORA_IOCTL_OK);

    /* ---- G7.5c BO + VM mapping through the real CP-VM path. ----
     * The default profile keeps CU fetch/data physical pass-through
     * (`useMmu=false`), so kernel code/data stay at their low physical
     * addresses while the CP ring, DISPATCH descriptor and TIMESTAMP target
     * live in BOs mapped at VA != PA through shim-built Sv39 page tables. */
    struct aurora_ioctl_bo_alloc vbo_ring, vbo_ts;
    CHECK_MSG(aurora_shim_bo_alloc(s, 0u, 0x2000u,
                                   AURORA_IOCTL_BO_F_HOST_VISIBLE,
                                   AURORA_IOCTL_CACHE_DEFAULT,
                                   &vbo_ring) == AURORA_IOCTL_OK,
              "ring BO alloc failed: %s", aurora_shim_last_error_string(s));
    CHECK_MSG(aurora_shim_bo_alloc(s, 0u, 0x1000u,
                                   AURORA_IOCTL_BO_F_HOST_VISIBLE,
                                   AURORA_IOCTL_CACHE_DEFAULT,
                                   &vbo_ts) == AURORA_IOCTL_OK,
              "timestamp BO alloc failed: %s",
              aurora_shim_last_error_string(s));
    CHECK(vbo_ring.gpu_addr != vbo_ts.gpu_addr);
    CHECK(aurora_shim_mem_write(s, 0u, vecadd, vecadd_len) ==
          AURORA_IOCTL_OK);
    uint8_t vdesc[64];
    build_dispatch_desc(vdesc, 0u, 1u, 32u);
    CHECK(aurora_shim_mem_write(s, vbo_ring.gpu_addr + 0x1000u, vdesc,
                                sizeof(vdesc)) == AURORA_IOCTL_OK);

    struct aurora_ioctl_ctx_create c2;
    CHECK(aurora_shim_ctx_create(s, 0u, &c2) == AURORA_IOCTL_OK);
    const uint64_t VM_RING_VA = 0x40000000ull;
    const uint64_t VM_DESC_VA = VM_RING_VA + 0x1000ull;
    const uint64_t VM_TS_VA = 0x40002000ull;
    struct aurora_ioctl_vm_bind vb;
    CHECK_MSG(aurora_shim_vm_bind(
                  s, c2.context_id, vbo_ring.handle, VM_RING_VA, 0u, 0x2000u,
                  AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                  AURORA_IOCTL_CACHE_EVICT_FIRST, 0u, 0u, 0u, &vb) ==
                  AURORA_IOCTL_OK,
              "ring VM bind failed: %s", aurora_shim_last_error_string(s));
    uint64_t vm_root = vb.pt_root;
    CHECK(vm_root != 0u && (vm_root & 4095u) == 0u);
    CHECK(vb.pt_size == AURORA_IOCTL_VM_PT_ROOT_BYTES);
    CHECK(vb.vmid == c2.asid && vb.mapping_count == 1u);
    CHECK_MSG(aurora_shim_vm_bind(
                  s, c2.context_id, vbo_ts.handle, VM_TS_VA, 0u, 0x1000u,
                  AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                  AURORA_IOCTL_CACHE_EVICT_FIRST, 0u, 0u, 0u, &vb) ==
                  AURORA_IOCTL_OK,
              "timestamp VM bind failed: %s",
              aurora_shim_last_error_string(s));
    CHECK(vb.pt_root == vm_root && vb.mapping_count == 2u);
    struct aurora_ioctl_vm_query vq;
    CHECK(aurora_shim_vm_query(s, c2.context_id, &vq) == AURORA_IOCTL_OK);
    CHECK((vq.state_flags & AURORA_IOCTL_VM_STATE_ENABLED) != 0u);
    CHECK(vq.pt_root == vm_root && vq.pt_size == 4096u &&
          vq.mapping_count == 2u);
    CHECK(vq.cache_policy == AURORA_IOCTL_CACHE_EVICT_FIRST);

    struct aurora_ioctl_queue_create q2;
    CHECK_MSG(aurora_shim_queue_create(s, c2.context_id, 0x100u, VM_RING_VA,
                                       3u, 2u, 0u, 0u, &q2) ==
                  AURORA_IOCTL_OK,
              "VM queue create failed: %s", aurora_shim_last_error_string(s));
    CHECK_MSG(aurora_shim_queue_submit(s, c2.context_id, q2.queue_id,
                                       AURORA_IOCTL_WORK_DISPATCH,
                                       AURORA_IOCTL_WORK_F_FENCE_AFTER,
                                       VM_DESC_VA, &sub) == AURORA_IOCTL_OK,
              "VM vecadd submit failed: %s (%d)",
              aurora_shim_last_error_string(s), aurora_shim_last_error(s));
    CHECK(sub.fence_requested == 1u && sub.fence_seq == 1u &&
          sub.ring_tail == 16u);
    CHECK(aurora_shim_mem_read(s, 0x2000u, cwords, sizeof(cwords)) ==
          AURORA_IOCTL_OK);
    for (unsigned i = 0; i < 32; i++) {
        CHECK_MSG(cwords[i] == i,
                  "VM vecadd C[%u]=%u, expected %u", i, cwords[i], i);
    }
    CHECK_MSG(aurora_shim_queue_submit(
                  s, c2.context_id, q2.queue_id,
                  AURORA_IOCTL_WORK_TIMESTAMP,
                  AURORA_IOCTL_WORK_F_FENCE_AFTER, VM_TS_VA, &sub) ==
                  AURORA_IOCTL_OK,
              "VM timestamp submit failed: %s (%d)",
              aurora_shim_last_error_string(s), aurora_shim_last_error(s));
    CHECK(sub.fence_seq == 2u && sub.ring_tail == 32u);
    uint64_t ts_val = 0u;
    CHECK(aurora_shim_mem_read(s, vbo_ts.gpu_addr, &ts_val, 8u) ==
          AURORA_IOCTL_OK);
    CHECK_MSG(ts_val != 0u, "VM TIMESTAMP did not write translated page");
    CHECK(aurora_shim_fence_wait(s, c2.context_id, 2u, 1000000u, &fw) ==
          AURORA_IOCTL_OK);
    CHECK(fw.signaled == 1u && fw.completed_sequence == 2u);
    CHECK(aurora_shim_queue_query(s, c2.context_id, q2.queue_id, &qq) ==
          AURORA_IOCTL_OK);
    CHECK(qq.ring_head == 32u && qq.ring_tail == 32u &&
          qq.submitted == 2u && qq.completed == 2u);

    struct aurora_ioctl_bo_query vbq;
    CHECK(aurora_shim_bo_query(s, vbo_ring.handle, &vbq) ==
          AURORA_IOCTL_OK);
    CHECK(vbq.vm_count == 1u);
    CHECK(aurora_shim_bo_free(s, vbo_ring.handle) ==
          AURORA_IOCTL_ERR_BUSY);
    CHECK(aurora_shim_queue_destroy(s, c2.context_id, q2.queue_id) ==
          AURORA_IOCTL_OK);
    struct aurora_ioctl_vm_unbind vu;
    CHECK(aurora_shim_vm_unbind(s, c2.context_id, VM_RING_VA, 0x2000u,
                                &vu) == AURORA_IOCTL_OK);
    CHECK(vu.mapping_count == 1u);
    CHECK(aurora_shim_vm_unbind(s, c2.context_id, VM_TS_VA, 0x1000u,
                                &vu) == AURORA_IOCTL_OK);
    CHECK(vu.mapping_count == 0u);
    CHECK(aurora_shim_vm_query(s, c2.context_id, &vq) == AURORA_IOCTL_OK);
    CHECK((vq.state_flags & AURORA_IOCTL_VM_STATE_ENABLED) == 0u);
    CHECK(aurora_shim_ctx_destroy(s, c2.context_id) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, vbo_ring.handle) == AURORA_IOCTL_OK);
    CHECK(aurora_shim_bo_free(s, vbo_ts.handle) == AURORA_IOCTL_OK);

    /* ---- Batch-15 residual S1: real-RTL dual-process/context same-VA
     * CP-VM isolation.  Two process domains own private contexts/BOs that
     * map the *same* Sv39 VA range to distinct physical BO pages.  The CP
     * ring, DISPATCH descriptor and TIMESTAMP target all traverse the real
     * CP-VM walker; distinct timestamp target pages and exact vecadd output
     * prove the per-context page tables/walker isolate the processes. ---- */
    {
        const uint64_t ISO_VA = 0x60000000ull;
        struct aurora_ioctl_ctx_create ca, cb;
        CHECK(aurora_shim_ctx_create(s, 0u, &ca) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_ctx_create(s, 0u, &cb) == AURORA_IOCTL_OK);
        CHECK(ca.hw_context != cb.hw_context);

        struct aurora_ioctl_proc_create pa, pb;
        memset(&pa, 0, sizeof(pa));
        pa.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        pa.hdr.size = (uint32_t)sizeof(pa);
        pa.context_id = ca.context_id;
        pa.owner_key = 0x21u;
        pa.queue_mask = 0x03u;
        CHECK_MSG(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pa) ==
                      AURORA_IOCTL_OK,
                  "proc A create failed: %s",
                  aurora_shim_last_error_string(s));
        memset(&pb, 0, sizeof(pb));
        pb.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        pb.hdr.size = (uint32_t)sizeof(pb);
        pb.context_id = cb.context_id;
        pb.owner_key = 0x42u;
        pb.queue_mask = 0x03u;
        CHECK_MSG(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pb) ==
                      AURORA_IOCTL_OK,
                  "proc B create failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK(pa.domain == ca.hw_context && pb.domain == cb.hw_context);

        struct aurora_ioctl_bo_alloc boa, bob;
        CHECK_MSG(aurora_shim_bo_alloc(s, ca.context_id, 0x3000u,
                                       AURORA_IOCTL_BO_F_HOST_VISIBLE,
                                       AURORA_IOCTL_CACHE_DEFAULT, &boa) ==
                      AURORA_IOCTL_OK,
                  "private BO A failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK_MSG(aurora_shim_bo_alloc(s, cb.context_id, 0x3000u,
                                       AURORA_IOCTL_BO_F_HOST_VISIBLE,
                                       AURORA_IOCTL_CACHE_DEFAULT, &bob) ==
                      AURORA_IOCTL_OK,
                  "private BO B failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK(boa.gpu_addr != bob.gpu_addr);

        /* Re-stage the shared physical vecadd image; CU fetch/data stay
         * physical pass-through in the default profile. */
        CHECK(aurora_shim_mem_write(s, 0u, vecadd, vecadd_len) ==
              AURORA_IOCTL_OK);
        uint8_t iso_desc[64];
        build_dispatch_desc(iso_desc, 0u, 1u, 32u);
        CHECK(aurora_shim_mem_write(s, boa.gpu_addr + 0x1000u, iso_desc,
                                    sizeof(iso_desc)) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_mem_write(s, bob.gpu_addr + 0x1000u, iso_desc,
                                    sizeof(iso_desc)) == AURORA_IOCTL_OK);

        struct aurora_ioctl_vm_bind vba, vbb;
        struct aurora_ioctl_vm_bind badvb;
        CHECK_MSG(aurora_shim_vm_bind(
                      s, cb.context_id, boa.handle, ISO_VA, 0u, 0x3000u,
                      AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                      AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u, &badvb) ==
                      AURORA_IOCTL_ERR_PERM,
                  "foreign private BO bind did not reject: %s",
                  aurora_shim_last_error_string(s));
        CHECK_MSG(aurora_shim_vm_bind(
                      s, ca.context_id, boa.handle, ISO_VA, 0u, 0x3000u,
                      AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                      AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u, &vba) ==
                      AURORA_IOCTL_OK,
                  "VM bind A failed: %s", aurora_shim_last_error_string(s));
        CHECK_MSG(aurora_shim_vm_bind(
                      s, cb.context_id, bob.handle, ISO_VA, 0u, 0x3000u,
                      AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE,
                      AURORA_IOCTL_CACHE_DEFAULT, 0u, 0u, 0u, &vbb) ==
                      AURORA_IOCTL_OK,
                  "VM bind B failed: %s", aurora_shim_last_error_string(s));
        CHECK(vba.pt_root != 0u && vbb.pt_root != 0u &&
              vba.pt_root != vbb.pt_root);

        struct aurora_ioctl_queue_create badq;
        CHECK_MSG(aurora_shim_queue_create(
                      s, cb.context_id, 0x100u, ISO_VA, 1u, 2u,
                      AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL, 0x21u, &badq) ==
                      AURORA_IOCTL_ERR_PERM,
                  "foreign queue owner did not reject: %s",
                  aurora_shim_last_error_string(s));
        struct aurora_ioctl_queue_create qa, qb;
        CHECK_MSG(aurora_shim_queue_create(
                      s, ca.context_id, 0x100u, ISO_VA, 1u, 2u,
                      AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL, 0u, &qa) ==
                      AURORA_IOCTL_OK,
                  "iso queue A failed: %s", aurora_shim_last_error_string(s));
        CHECK_MSG(aurora_shim_queue_create(
                      s, cb.context_id, 0x100u, ISO_VA, 2u, 2u,
                      AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL, 0u, &qb) ==
                      AURORA_IOCTL_OK,
                  "iso queue B failed: %s", aurora_shim_last_error_string(s));
        CHECK(qa.owner == 0x21u && qb.owner == 0x42u);
        CHECK(qa.doorbell_slot != qb.doorbell_slot);

        const uint64_t ISO_TS_VA = ISO_VA + 0x2000u;
        const uint64_t ISO_DESC_VA = ISO_VA + 0x1000u;
        CHECK_MSG(aurora_shim_queue_submit(
                      s, ca.context_id, qa.queue_id,
                      AURORA_IOCTL_WORK_TIMESTAMP,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, ISO_TS_VA, &sub) ==
                      AURORA_IOCTL_OK,
                  "iso timestamp A failed: %s (%d)",
                  aurora_shim_last_error_string(s), aurora_shim_last_error(s));
        uint64_t ts_a = 0u, ts_b = 0u;
        CHECK(aurora_shim_mem_read(s, boa.gpu_addr + 0x2000u, &ts_a, 8u) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_mem_read(s, bob.gpu_addr + 0x2000u, &ts_b, 8u) ==
              AURORA_IOCTL_OK);
        CHECK_MSG(ts_a != 0u, "iso A timestamp did not write BO A");
        CHECK_MSG(ts_b == 0u, "iso A timestamp leaked into BO B: 0x%llx",
                  (unsigned long long)ts_b);
        const uint64_t ts_a_first = ts_a;
        CHECK_MSG(aurora_shim_queue_submit(
                      s, cb.context_id, qb.queue_id,
                      AURORA_IOCTL_WORK_TIMESTAMP,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, ISO_TS_VA, &sub) ==
                      AURORA_IOCTL_OK,
                  "iso timestamp B failed: %s (%d)",
                  aurora_shim_last_error_string(s), aurora_shim_last_error(s));
        CHECK(aurora_shim_mem_read(s, boa.gpu_addr + 0x2000u, &ts_a, 8u) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_mem_read(s, bob.gpu_addr + 0x2000u, &ts_b, 8u) ==
              AURORA_IOCTL_OK);
        CHECK_MSG(ts_a == ts_a_first, "iso B timestamp modified BO A");
        CHECK_MSG(ts_b != 0u, "iso B timestamp did not write BO B");

        uint32_t sentinel32[32];
        for (unsigned i = 0; i < 32u; i++) sentinel32[i] = 0xDEADBEEFu;
        CHECK(aurora_shim_mem_write(s, 0x2000u, sentinel32,
                                    sizeof(sentinel32)) == AURORA_IOCTL_OK);
        CHECK_MSG(aurora_shim_queue_submit(
                      s, ca.context_id, qa.queue_id,
                      AURORA_IOCTL_WORK_DISPATCH,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, ISO_DESC_VA, &sub) ==
                      AURORA_IOCTL_OK,
                  "iso vecadd A failed: %s (%d)",
                  aurora_shim_last_error_string(s), aurora_shim_last_error(s));
        CHECK(aurora_shim_mem_read(s, 0x2000u, cwords, sizeof(cwords)) ==
              AURORA_IOCTL_OK);
        for (unsigned i = 0; i < 32u; i++)
            CHECK_MSG(cwords[i] == i, "iso A C[%u]=%u expected %u", i,
                      cwords[i], i);
        CHECK(aurora_shim_mem_write(s, 0x2000u, sentinel32,
                                    sizeof(sentinel32)) == AURORA_IOCTL_OK);
        CHECK_MSG(aurora_shim_queue_submit(
                      s, cb.context_id, qb.queue_id,
                      AURORA_IOCTL_WORK_DISPATCH,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, ISO_DESC_VA, &sub) ==
                      AURORA_IOCTL_OK,
                  "iso vecadd B failed: %s (%d)",
                  aurora_shim_last_error_string(s), aurora_shim_last_error(s));
        CHECK(aurora_shim_mem_read(s, 0x2000u, cwords, sizeof(cwords)) ==
              AURORA_IOCTL_OK);
        for (unsigned i = 0; i < 32u; i++)
            CHECK_MSG(cwords[i] == i, "iso B C[%u]=%u expected %u", i,
                      cwords[i], i);
        CHECK(aurora_shim_fence_wait(s, ca.context_id, 2u, 1000000u, &fw) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_fence_wait(s, cb.context_id, 2u, 1000000u, &fw) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_queue_query(s, ca.context_id, qa.queue_id, &qq) ==
              AURORA_IOCTL_OK);
        CHECK(qq.ring_head == 32u && qq.ring_tail == 32u && qq.completed == 2u);
        CHECK(aurora_shim_queue_query(s, cb.context_id, qb.queue_id, &qq) ==
              AURORA_IOCTL_OK);
        CHECK(qq.ring_head == 32u && qq.ring_tail == 32u && qq.completed == 2u);

        CHECK(aurora_shim_queue_destroy(s, ca.context_id, qa.queue_id) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_queue_destroy(s, cb.context_id, qb.queue_id) ==
              AURORA_IOCTL_OK);
        struct aurora_ioctl_vm_unbind vu;
        CHECK(aurora_shim_vm_unbind(s, ca.context_id, ISO_VA, 0x3000u,
                                    &vu) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_unbind(s, cb.context_id, ISO_VA, 0x3000u,
                                    &vu) == AURORA_IOCTL_OK);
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
    }

    /* ---- Batch-15 residual S2: real-RTL CP-VM permission/unmapped fault
     * containment, context reset, unbind/rebind stale-mapping rejection and
     * isolation of an independent process context. ---- */
    {
        const uint64_t RING_A_VA = 0x62000000ull;
        const uint64_t RING_B_VA = 0x64000000ull;
        const uint64_t RO_VA = 0x61000000ull;
        const uint64_t TS_B_VA = 0x65000000ull;
        const uint64_t DESC_VA = 0x63000000ull;

        struct aurora_ioctl_ctx_create ca, cb;
        CHECK(aurora_shim_ctx_create(s, 0u, &ca) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_ctx_create(s, 0u, &cb) == AURORA_IOCTL_OK);
        struct aurora_ioctl_proc_create pa, pb;
        memset(&pa, 0, sizeof(pa));
        pa.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        pa.hdr.size = (uint32_t)sizeof(pa);
        pa.context_id = ca.context_id;
        pa.owner_key = 0x31u;
        pa.queue_mask = 0x03u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pa) ==
              AURORA_IOCTL_OK);
        pb = pa;
        pb.context_id = cb.context_id;
        pb.owner_key = 0x52u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pb) ==
              AURORA_IOCTL_OK);

        struct aurora_ioctl_bo_alloc boa_ring, boa_ro, boa_desc, boa_new,
            bob_ring, bob_ts;
        CHECK(aurora_shim_bo_alloc(s, ca.context_id, 0x1000u,
                                   AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u,
                                   &boa_ring) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_bo_alloc(s, ca.context_id, 0x1000u,
                                   AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u,
                                   &boa_ro) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_bo_alloc(s, ca.context_id, 0x1000u,
                                   AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u,
                                   &boa_desc) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_bo_alloc(s, ca.context_id, 0x1000u,
                                   AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u,
                                   &boa_new) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_bo_alloc(s, cb.context_id, 0x1000u,
                                   AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u,
                                   &bob_ring) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_bo_alloc(s, cb.context_id, 0x1000u,
                                   AURORA_IOCTL_BO_F_HOST_VISIBLE, 0u,
                                   &bob_ts) == AURORA_IOCTL_OK);
        uint64_t ro_sentinel = 0x1122334455667788ull;
        CHECK(aurora_shim_mem_write(s, boa_ro.gpu_addr, &ro_sentinel, 8u) ==
              AURORA_IOCTL_OK);
        uint8_t fault_desc[64];
        build_dispatch_desc(fault_desc, 0u, 1u, 32u);
        CHECK(aurora_shim_mem_write(s, boa_desc.gpu_addr, fault_desc,
                                    sizeof(fault_desc)) == AURORA_IOCTL_OK);

        struct aurora_ioctl_vm_bind vb;
        CHECK(aurora_shim_vm_bind(s, ca.context_id, boa_ring.handle,
                                  RING_A_VA, 0u, 0x1000u,
                                  AURORA_IOCTL_VM_F_READ |
                                      AURORA_IOCTL_VM_F_WRITE,
                                  0u, 0u, 0u, 0u, &vb) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_bind(s, ca.context_id, boa_ro.handle, RO_VA,
                                  0u, 0x1000u, AURORA_IOCTL_VM_F_READ, 0u, 0u,
                                  0u, 0u, &vb) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_bind(s, ca.context_id, boa_desc.handle,
                                  DESC_VA, 0u, 0x1000u,
                                  AURORA_IOCTL_VM_F_READ |
                                      AURORA_IOCTL_VM_F_WRITE,
                                  0u, 0u, 0u, 0u, &vb) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_bind(s, cb.context_id, bob_ring.handle,
                                  RING_B_VA, 0u, 0x1000u,
                                  AURORA_IOCTL_VM_F_READ |
                                      AURORA_IOCTL_VM_F_WRITE,
                                  0u, 0u, 0u, 0u, &vb) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_bind(s, cb.context_id, bob_ts.handle, TS_B_VA,
                                  0u, 0x1000u,
                                  AURORA_IOCTL_VM_F_READ |
                                      AURORA_IOCTL_VM_F_WRITE,
                                  0u, 0u, 0u, 0u, &vb) == AURORA_IOCTL_OK);

        struct aurora_ioctl_queue_create qa, qb;
        CHECK(aurora_shim_queue_create(s, ca.context_id, 0x100u, RING_A_VA,
                                       1u, 2u, 0u, 0u, &qa) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_queue_create(s, cb.context_id, 0x100u, RING_B_VA,
                                       1u, 2u, 0u, 0u, &qb) ==
              AURORA_IOCTL_OK);

        /* A read-only timestamp target must fault 0x4b without ring mutation. */
        CHECK_MSG(aurora_shim_queue_submit(
                      s, ca.context_id, qa.queue_id,
                      AURORA_IOCTL_WORK_TIMESTAMP,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, RO_VA, &sub) ==
                      AURORA_IOCTL_ERR_FAULT,
                  "RO timestamp did not reject: %s",
                  aurora_shim_last_error_string(s));
        struct aurora_ioctl_ctx_query cq;
        CHECK(aurora_shim_ctx_query(s, ca.context_id, &cq) ==
              AURORA_IOCTL_OK);
        CHECK((cq.state_flags & AURORA_IOCTL_CTX_F_FAULTED) != 0u);
        CHECK(cq.fault_code == 0x4bu && cq.fault_addr == RO_VA);
        CHECK(aurora_shim_queue_query(s, ca.context_id, qa.queue_id, &qq) ==
              AURORA_IOCTL_OK);
        CHECK(qq.ring_tail == 0u && qq.ring_head == 0u &&
              (qq.state_flags & AURORA_IOCTL_QUEUE_F_FAULTED) != 0u);
        CHECK_MSG(aurora_shim_queue_submit(
                      s, ca.context_id, qa.queue_id,
                      AURORA_IOCTL_WORK_TIMESTAMP,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, RO_VA, &sub) ==
                      AURORA_IOCTL_ERR_BUSY,
                  "faulted context accepted new work");
        /* B remains healthy while A is faulted. */
        CHECK_MSG(aurora_shim_queue_submit(
                      s, cb.context_id, qb.queue_id,
                      AURORA_IOCTL_WORK_TIMESTAMP,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, TS_B_VA, &sub) ==
                      AURORA_IOCTL_OK,
                  "healthy B submit failed: %s (%d)",
                  aurora_shim_last_error_string(s), aurora_shim_last_error(s));
        uint64_t ts_b = 0u;
        CHECK(aurora_shim_mem_read(s, bob_ts.gpu_addr, &ts_b, 8u) ==
              AURORA_IOCTL_OK);
        CHECK(ts_b != 0u);

        /* Context reset clears only A's fault; VM maps remain intact. */
        CHECK(aurora_shim_ctx_reset(s, ca.context_id) == AURORA_IOCTL_OK);
        struct aurora_ioctl_vm_query vq;
        CHECK(aurora_shim_vm_query(s, ca.context_id, &vq) ==
              AURORA_IOCTL_OK);
        CHECK(vq.mapping_count == 3u);
        struct aurora_ioctl_vm_unbind vu;
        CHECK(aurora_shim_vm_unbind(s, ca.context_id, RO_VA, 0x1000u, &vu) ==
              AURORA_IOCTL_OK);
        CHECK(vu.mapping_count == 2u);
        /* Rebind the same VA to a fresh BO: the old page must not be used. */
        CHECK(aurora_shim_vm_bind(s, ca.context_id, boa_new.handle, RO_VA,
                                  0u, 0x1000u,
                                  AURORA_IOCTL_VM_F_READ |
                                      AURORA_IOCTL_VM_F_WRITE,
                                  0u, 0u, 0u, 0u, &vb) == AURORA_IOCTL_OK);
        CHECK(vb.pt_root == vq.pt_root && vb.mapping_count == 3u);
        CHECK_MSG(aurora_shim_queue_submit(
                      s, ca.context_id, qa.queue_id,
                      AURORA_IOCTL_WORK_TIMESTAMP,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, RO_VA, &sub) ==
                      AURORA_IOCTL_OK,
                  "rebound timestamp failed: %s (%d)",
                  aurora_shim_last_error_string(s), aurora_shim_last_error(s));
        uint64_t ts_new = 0u, ts_old = 0u;
        CHECK(aurora_shim_mem_read(s, boa_new.gpu_addr, &ts_new, 8u) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_mem_read(s, boa_ro.gpu_addr, &ts_old, 8u) ==
              AURORA_IOCTL_OK);
        CHECK_MSG(ts_new != 0u, "rebound mapping did not write new BO");
        CHECK_MSG(ts_old == ro_sentinel,
                  "stale mapping wrote old BO: 0x%llx",
                  (unsigned long long)ts_old);

        /* Unmapped descriptor must fault 0x4a before ring mutation. */
        CHECK(aurora_shim_vm_unbind(s, ca.context_id, DESC_VA, 0x1000u,
                                    &vu) == AURORA_IOCTL_OK);
        CHECK_MSG(aurora_shim_queue_submit(
                      s, ca.context_id, qa.queue_id,
                      AURORA_IOCTL_WORK_DISPATCH,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, DESC_VA, &sub) ==
                      AURORA_IOCTL_ERR_FAULT,
                  "unmapped descriptor did not fault");
        CHECK(aurora_shim_ctx_query(s, ca.context_id, &cq) ==
              AURORA_IOCTL_OK);
        CHECK(cq.fault_code == 0x4au && cq.fault_addr == DESC_VA);
        CHECK(aurora_shim_queue_query(s, ca.context_id, qa.queue_id, &qq) ==
              AURORA_IOCTL_OK);
        CHECK(qq.ring_tail == 16u && qq.ring_head == 16u);
        CHECK(aurora_shim_ctx_reset(s, ca.context_id) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_query(s, ca.context_id, &vq) ==
              AURORA_IOCTL_OK);
        CHECK(vq.mapping_count == 2u);

        /* Process B still executes after A's faults/reset/rebind. */
        CHECK(aurora_shim_queue_submit(s, cb.context_id, qb.queue_id,
                                       AURORA_IOCTL_WORK_TIMESTAMP,
                                       AURORA_IOCTL_WORK_F_FENCE_AFTER,
                                       TS_B_VA, &sub) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_queue_query(s, cb.context_id, qb.queue_id, &qq) ==
              AURORA_IOCTL_OK);
        CHECK(qq.ring_tail == 32u && qq.ring_head == 32u);

        CHECK(aurora_shim_queue_destroy(s, ca.context_id, qa.queue_id) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_queue_destroy(s, cb.context_id, qb.queue_id) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_unbind(s, ca.context_id, RING_A_VA, 0x1000u,
                                    &vu) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_unbind(s, ca.context_id, RO_VA, 0x1000u, &vu) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_unbind(s, cb.context_id, RING_B_VA, 0x1000u,
                                    &vu) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_vm_unbind(s, cb.context_id, TS_B_VA, 0x1000u,
                                    &vu) == AURORA_IOCTL_OK);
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
        struct aurora_ioctl_bo_alloc *all_bo[] = {
            &boa_ring, &boa_ro, &boa_desc, &boa_new, &bob_ring, &bob_ts};
        for (unsigned i = 0; i < sizeof(all_bo) / sizeof(all_bo[0]); i++)
            CHECK(aurora_shim_bo_free(s, all_bo[i]->handle) ==
                  AURORA_IOCTL_OK);
        CHECK(aurora_shim_ctx_destroy(s, ca.context_id) == AURORA_IOCTL_OK);
        CHECK(aurora_shim_ctx_destroy(s, cb.context_id) == AURORA_IOCTL_OK);
    }

    /* ---- Batch-15 residual S3: v3 multi-vector MSI-X ioctl wired to the
     * real A2H_MV window through the Verilator transport.  Queue doorbells
     * and a hardware fault event route to two distinct 32-bit target words;
     * mask/ack/query and process aperture/vector-mask negatives are checked
     * against real RTL readback. ---- */
    {
        struct aurora_ioctl_version v3caps;
        CHECK(aurora_shim_get_version(s, &v3caps) == AURORA_IOCTL_OK);
        CHECK((v3caps.capability_flags & AURORA_IOCTL_CAP_MSI_MULTIVECTOR) != 0u);
        struct aurora_ioctl_ctx_create cm;
        CHECK(aurora_shim_ctx_create(s, 0u, &cm) == AURORA_IOCTL_OK);
        struct aurora_ioctl_proc_create pm;
        memset(&pm, 0, sizeof(pm));
        pm.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        pm.hdr.size = (uint32_t)sizeof(pm);
        pm.context_id = cm.context_id;
        pm.owner_key = 0x55u;
        pm.queue_mask = 0x03u;
        pm.vector_mask = 0x03u;
        pm.msi_base = 0x3A000u;
        pm.msi_size = 0x100u;
        CHECK_MSG(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_CREATE, &pm) ==
                      AURORA_IOCTL_OK,
                  "msix proc create failed: %s",
                  aurora_shim_last_error_string(s));
        struct aurora_ioctl_queue_create qm;
        CHECK_MSG(aurora_shim_queue_create(
                      s, cm.context_id, 0x100u, 0x43000u, 1u, 2u,
                      AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL, 0u, &qm) ==
                      AURORA_IOCTL_OK,
                  "msix queue create failed: %s",
                  aurora_shim_last_error_string(s));
        const uint32_t MV_T0 = 0x3A000u, MV_T1 = 0x3A040u;
        uint32_t mv_route = 0u;
        mv_route |= 0u << (3u * (qm.doorbell_slot & 7u)); /* q -> vector0 */
        mv_route |= 1u << (3u * 8u);                     /* fault -> vector1 */
        struct aurora_ioctl_msix_config mx;
        memset(&mx, 0, sizeof(mx));
        mx.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        mx.hdr.size = (uint32_t)sizeof(mx);
        mx.hdr.flags = AURORA_IOCTL_MSIX_F_SET_ROUTE |
                       AURORA_IOCTL_MSIX_F_SET_SRC_MASK;
        mx.process_id = pm.process_id;
        mx.vector = 0u;
        mx.address = MV_T0;
        mx.data = 0x13572468u;
        mx.enable = 1u;
        mx.mask = 0u;
        mx.enable_engine = 1u;
        mx.clear_fault = 1u;
        mx.src_route = mv_route;
        mx.src_mask = 0u;
        CHECK_MSG(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mx) ==
                      AURORA_IOCTL_OK,
                  "msix config v0 failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK((mx.status & 0x07u) != 0u);
        mx.vector = 1u;
        mx.address = MV_T1;
        mx.data = 0x24681357u;
        mx.enable = 1u;
        mx.mask = 1u;
        mx.clear_fault = 0u;
        mx.hdr.flags = 0u;
        mx.src_route = 0u;
        mx.src_mask = 0u;
        CHECK_MSG(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mx) ==
                      AURORA_IOCTL_OK,
                  "msix config v1 failed: %s",
                  aurora_shim_last_error_string(s));
        /* Negative process vector-mask and aperture checks (loud). */
        struct aurora_ioctl_msix_config badmx = mx;
        badmx.vector = 5u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &badmx) ==
              AURORA_IOCTL_ERR_PERM);
        badmx = mx;
        badmx.vector = 0u;
        badmx.address = 0x3B000u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &badmx) ==
              AURORA_IOCTL_ERR_PERM);
        badmx = mx;
        badmx.vector = 0u;
        badmx.address = MV_T0 + 2u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &badmx) ==
              AURORA_IOCTL_ERR_FAULT);
        badmx = mx;
        badmx.process_id = 0u;
        badmx.vector = 0u;
        badmx.address = 0x100000000ull;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &badmx) ==
              AURORA_IOCTL_ERR_FAULT);

        /* Real queue doorbell event -> vector0 -> target word. */
        CHECK_MSG(aurora_shim_queue_submit(
                      s, cm.context_id, qm.queue_id, AURORA_IOCTL_WORK_NOP,
                      AURORA_IOCTL_WORK_F_FENCE_AFTER, 0u, &sub) ==
                      AURORA_IOCTL_OK,
                  "msix queue submit failed: %s (%d)",
                  aurora_shim_last_error_string(s), aurora_shim_last_error(s));
        uint32_t mv_word = 0u;
        CHECK(aurora_shim_mem_read(s, MV_T0, &mv_word, 4u) ==
              AURORA_IOCTL_OK);
        CHECK_MSG(mv_word == 0x13572468u, "mv target0=0x%x", mv_word);
        struct aurora_ioctl_msix_query qx;
        memset(&qx, 0, sizeof(qx));
        qx.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        qx.hdr.size = (uint32_t)sizeof(qx);
        qx.process_id = pm.process_id;
        qx.vector = 0u;
        CHECK_MSG(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_QUERY, &qx) ==
                      AURORA_IOCTL_OK,
                  "msix query failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK(qx.address == MV_T0 && qx.data == 0x13572468u);
        CHECK_MSG(qx.vec_enable_mask == 0x03u && qx.vec_mask == 0xfeu,
                  "msix masks en=0x%x mask=0x%x", qx.vec_enable_mask,
                  qx.vec_mask);
        CHECK(qx.src_route == mv_route && qx.src_mask == 0u);
        CHECK((qx.pending & 1u) != 0u && qx.delivered >= 1u);
        CHECK((qx.status & 1u) != 0u && (qx.status & 2u) != 0u);
        struct aurora_ioctl_msix_ack ma;
        memset(&ma, 0, sizeof(ma));
        ma.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        ma.hdr.size = (uint32_t)sizeof(ma);
        ma.process_id = pm.process_id;
        ma.vector = 0u;
        ma.ack_mask = 1u;
        CHECK_MSG(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_ACK, &ma) ==
                      AURORA_IOCTL_OK,
                  "msix ack failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK((ma.pending & 1u) == 0u);

        /* Fault-source event -> masked vector1 holds pending, no delivery. */
        struct aurora_ioctl_doorbell_arm dba;
        CHECK(aurora_shim_doorbell_arm(s, cm.context_id, qm.queue_id, &dba) ==
              AURORA_IOCTL_OK);
        struct aurora_ioctl_doorbell_ring dbr;
        CHECK_MSG(aurora_shim_doorbell_ring(
                      s, cm.context_id, qm.queue_id, 1u, 0u, 16u, &dbr) ==
                      AURORA_IOCTL_ERR_FAULT,
                  "stale doorbell did not fault");
        CHECK(dbr.fault_code == AURORA_IOCTL_A2H_FAULT_STALE_GENERATION);
        memset(&qx, 0, sizeof(qx));
        qx.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        qx.hdr.size = (uint32_t)sizeof(qx);
        qx.process_id = pm.process_id;
        qx.vector = 1u;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_QUERY, &qx) ==
              AURORA_IOCTL_OK);
        CHECK((qx.pending & 2u) != 0u && qx.delivered == 0u);
        CHECK(aurora_shim_mem_read(s, MV_T1, &mv_word, 4u) ==
              AURORA_IOCTL_OK);
        CHECK(mv_word == 0u);
        /* Clear fault, unmask vector1 and generate a new fault event: the
         * real hardware delivers the second target word. */
        mx.hdr.flags = 0u;
        mx.process_id = pm.process_id;
        mx.vector = 1u;
        mx.address = MV_T1;
        mx.data = 0x24681357u;
        mx.enable = 1u;
        mx.mask = 0u;
        mx.enable_engine = 1u;
        mx.clear_fault = 1u;
        mx.src_route = 0u;
        mx.src_mask = 0u;
        CHECK_MSG(aurora_shim_ioctl(s, AURORA_IOCTL_MSIX_CONFIG, &mx) ==
                      AURORA_IOCTL_OK,
                  "msix unmask v1 failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK(aurora_shim_doorbell_ring(s, cm.context_id, qm.queue_id, 1u,
                                        0u, 16u, &dbr) ==
              AURORA_IOCTL_ERR_FAULT);
        CHECK(aurora_shim_mem_read(s, MV_T1, &mv_word, 4u) ==
              AURORA_IOCTL_OK);
        CHECK_MSG(mv_word == 0x24681357u, "mv target1=0x%x", mv_word);
        CHECK(aurora_shim_mem_read(s, MV_T0, &mv_word, 4u) ==
              AURORA_IOCTL_OK);
        CHECK_MSG(mv_word == 0x13572468u, "mv target0 changed=0x%x", mv_word);
        CHECK(aurora_shim_queue_destroy(s, cm.context_id, qm.queue_id) ==
              AURORA_IOCTL_OK);
        struct aurora_ioctl_proc_destroy pdm;
        memset(&pdm, 0, sizeof(pdm));
        pdm.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        pdm.hdr.size = (uint32_t)sizeof(pdm);
        pdm.process_id = pm.process_id;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_PROC_DESTROY, &pdm) ==
              AURORA_IOCTL_OK);
        CHECK(aurora_shim_ctx_destroy(s, cm.context_id) == AURORA_IOCTL_OK);
    }

    /* ---- Batch-15 residual S4: real firmware mailbox runtime path and
     * bounded update-image SHA-256 validation through the Verilator
     * transport (existing MCU mailbox opcodes, no firmware/RTL change). ---- */
    {
        struct aurora_ioctl_version fcaps;
        CHECK(aurora_shim_get_version(s, &fcaps) == AURORA_IOCTL_OK);
        CHECK((fcaps.capability_flags & AURORA_IOCTL_CAP_FW_MAILBOX) != 0u);
        CHECK((fcaps.capability_flags &
               AURORA_IOCTL_CAP_FW_UPDATE_VALIDATE) != 0u);
        struct aurora_ioctl_fw_query fq;
        /* One real-RTL service query proves the firmware mailbox transport
         * and existing G74 query surface; other selector mappings are covered
         * by the mock matrix and directed g73/g74 RTL rows. */
        CHECK_MSG(aurora_shim_fw_query(
                      s, AURORA_IOCTL_FW_QUERY_SERVICE,
                      (AURORA_IOCTL_FW_SVC_SEC << 24) | (7u << 16),
                      &fq) == AURORA_IOCTL_OK,
                  "fw service query failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK(fq.fw_status == 0u && fq.reply == 0x00007474u);
        CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SERVICE,
                                   2u << 24, &fq) == AURORA_IOCTL_ERR_RANGE);
        CHECK(aurora_shim_fw_query(s, AURORA_IOCTL_FW_QUERY_SCHED, 8u, &fq) ==
              AURORA_IOCTL_ERR_RANGE);

        const uint64_t HDR = 0x10000u;
        struct aurora_ioctl_fw_update_validate fu;
        write_fw_manifest(s, HDR, 0x75u, 4u, 0x47505546u, 0u, 0u, 0);
        CHECK_MSG(aurora_shim_fw_update_validate(s, HDR, &fu) ==
                      AURORA_IOCTL_OK,
                  "fw update validate failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK(fu.fw_status == 0u && fu.length == 4u &&
              fu.reply == 0x00040074u);
        write_fw_manifest(s, HDR, 0x75u, 4u, 0x47505546u, 0u, 0u, 1);
        CHECK_MSG(aurora_shim_fw_update_validate(s, HDR, &fu) ==
                      AURORA_IOCTL_OK,
                  "fw tampered validate failed: %s",
                  aurora_shim_last_error_string(s));
        CHECK(fu.fw_status == 1u && fu.length == 4u &&
              fu.reply == 0x00040474u);
        /* Validation-only negative matrix rejected by the shim before any
         * mailbox boot; full hash/header matrix is in the mock suite. */
        CHECK(aurora_shim_fw_update_validate(s, HDR + 1u, &fu) ==
              AURORA_IOCTL_ERR_INVAL);
        CHECK(aurora_shim_fw_update_validate(s, 0x10000000ull, &fu) ==
              AURORA_IOCTL_ERR_FAULT);
    }

    /* ---- Batch-15 residual S5: honest simulator capability matrix.  The
     * Verilator transport wires PROC/MSIX/FW but rejects unwired hardware-
     * facing v3 families (NVM/CQ/SVC) with NOSYS instead of faking them in
     * host shadow state; mock retains those models. ---- */
    {
        struct aurora_ioctl_version hc;
        CHECK(aurora_shim_get_version(s, &hc) == AURORA_IOCTL_OK);
        CHECK((hc.capability_flags & AURORA_IOCTL_CAP_NVM_ROOT_OF_TRUST) == 0u);
        CHECK((hc.capability_flags & AURORA_IOCTL_CAP_CQ_MULTIRING) == 0u);
        CHECK((hc.capability_flags & AURORA_IOCTL_CAP_SERVICE_SPLIT_EXT) == 0u);
        struct aurora_ioctl_nvm nv;
        memset(&nv, 0, sizeof(nv));
        nv.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        nv.hdr.size = (uint32_t)sizeof(nv);
        nv.command = AURORA_IOCTL_NVM_CMD_INFO;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_NVM, &nv) ==
              AURORA_IOCTL_ERR_NOSYS);
        struct aurora_ioctl_cq cq;
        memset(&cq, 0, sizeof(cq));
        cq.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        cq.hdr.size = (uint32_t)sizeof(cq);
        cq.command = AURORA_IOCTL_CQ_CMD_INFO;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_CQ, &cq) ==
              AURORA_IOCTL_ERR_NOSYS);
        struct aurora_ioctl_svc sv;
        memset(&sv, 0, sizeof(sv));
        sv.hdr.abi_version = AURORA_IOCTL_ABI_VERSION;
        sv.hdr.size = (uint32_t)sizeof(sv);
        sv.opcode = AURORA_IOCTL_SVC_EXT_CAP;
        CHECK(aurora_shim_ioctl(s, AURORA_IOCTL_SVC, &sv) ==
              AURORA_IOCTL_ERR_NOSYS);
    }

    CHECK(aurora_shim_close(s) == AURORA_IOCTL_OK);

    free(vecadd);
    free(vs);
    free(fs);
    if (failures != 0) {
        fprintf(stderr, "test_aurora_ioctl_rtl: %d/%d checks FAILED\n",
                failures, checks);
        return 1;
    }
    printf("test_aurora_ioctl_rtl: PASS (%d checks, real RTL vecadd + triangle "
           "+ VM mapping)\n",
           checks);
    return 0;
}
