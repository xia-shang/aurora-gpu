/*
 * Aurora SoC bare-metal firmware.
 *
 * Two build flavours share this file:
 *   - default:        vecadd compute kernel
 *   - -DSOC_TRIANGLE: vertex shader -> hardware rasterizer -> fragment shader
 *                     -> ROP, with a 128x128 framebuffer at 0x200000
 *
 * Runs on the RV32I core, copies the embedded AISA kernel(s) into SRAM, fills
 * the inputs, programs the Aurora MMIO registers, polls for completion, checks
 * the result and reports through:
 *   - the memory-mapped UART (0xF0000000)
 *   - the simulation exit register (0xF0000004)
 *   - a status word at 0x3000 (read by the Verilator testbench)
 *
 * No libc is used: the image is linked with -nostdlib -nostartfiles.
 */
typedef unsigned int u32;
typedef unsigned long long u64;
typedef volatile u32 vu32;

#ifdef SOC_CP_RING_MULTI
#ifndef SOC_CP_RING
#define SOC_CP_RING
#endif
#endif

#ifdef SOC_CP_RING_MULTI
#include "cp_fault_kernel.h"
#include "vecadd_mmu_kernel.h"
#endif

#ifdef SOC_TRIANGLE
#include "triangle_vs_kernel.h"
#ifdef SOC_TRIANGLE_SMALL
#include "triangle_fs32_kernel.h"
#define TRI_FS_KERNEL triangle_fs32_kernel
#define TRI_FS_KERNEL_WORDS TRIANGLE_FS32_KERNEL_WORDS
#define TRI_W 32u
#define TRI_H 32u
#else
#include "triangle_fs_kernel.h"
#define TRI_FS_KERNEL triangle_fs_kernel
#define TRI_FS_KERNEL_WORDS TRIANGLE_FS_KERNEL_WORDS
#define TRI_W 128u
#define TRI_H 128u
#endif
#else
#include "vecadd_kernel.h"
#endif

#ifdef SOC_MMU
#include "vecadd_mmu_kernel.h"
#include "vecadd_mmu64_kernel.h"
#include "mmu_fault_kernel.h"
#endif

#ifdef SOC_UMA
#include "vecadd_uma_kernel.h"
#endif

#define GPU_BASE 0x80000000u
#define GPU_REG(off) (*(vu32 *)(GPU_BASE + (off)))

#define R_MAGIC 0x0000u
#define R_VERSION 0x0004u
#define R_STATUS 0x0008u
#define R_CONTROL 0x000cu
#define R_CODE_ADDR 0x0010u
#define R_CONST_ADDR 0x0014u
#define R_GRID 0x0018u
#define R_BLOCK 0x001cu
#define R_ENTRY 0x0020u
#define R_FENCE_SEQ 0x0024u
#define R_FENCE_ACK 0x0028u
#define R_IRQ_STATUS 0x002cu

#define R_RASTER_VBASE 0x0080u
#define R_RASTER_TRIS 0x0084u
#define R_RASTER_FBASE 0x0088u
#define R_RASTER_COUNTADDR 0x008cu
#define R_RASTER_WIDTH 0x0090u
#define R_RASTER_HEIGHT 0x0094u
#define R_RASTER_START 0x0098u
#define R_RASTER_STATUS 0x009cu
#define R_RASTER_COUNT 0x00a8u

#define R_ROP_FRAG_BASE 0x0140u
#define R_ROP_COLOR_BASE 0x0144u
#define R_ROP_DEPTH_BASE 0x0148u
#define R_ROP_FRAG_COUNT 0x014cu
#define R_ROP_WIDTH 0x0150u
#define R_ROP_HEIGHT 0x0154u
#define R_ROP_DEPTH_ENABLE 0x0158u
#define R_ROP_DEPTH_WRITE 0x015cu
#define R_ROP_DEPTH_FUNC 0x0160u
#define R_ROP_BLEND_MODE 0x0164u
#define R_ROP_WRITE_MASK 0x0168u
#define R_ROP_START 0x016cu
#define R_ROP_STATUS 0x0170u
#define R_ROP_PASSED 0x0174u
#define R_ROP_FAULT 0x0178u

/* Command-processor window (docs/cp-abi.md 9.3). */
#define R_CP_ENABLE 0x0180u
#define R_CP_RING_BASE 0x0184u
#define R_CP_RING_SIZE 0x0188u
#define R_CP_RING_TAIL 0x018cu
#define R_CP_RING_HEAD 0x0190u
#define R_CP_FENCE_SEQ_LO 0x0194u
#define R_CP_FENCE_SEQ_HI 0x0198u
#define R_CP_FENCE_ACK_LO 0x019cu
#define R_CP_FENCE_ACK_HI 0x01a0u
#define R_CP_IRQ_STATUS 0x01a4u
#define R_CP_IRQ_MASK 0x01a8u
#define R_CP_IRQ_CLEAR 0x01acu
#define R_CP_STATUS 0x01b0u
#define R_CP_FAULT 0x01b4u
#define R_CP_CLEAR_FAULT 0x01b8u
#define R_CP_ROP_PASSED 0x01bcu

/* G7 per-context CP window. The legacy registers above always address context
 * 0; this bank addresses the context selected by R_CP_CTX_SEL. */
#define R_CP_CTX_SEL 0x1350u
#define R_CP_CTX_ENABLE 0x1354u
#define R_CP_CTX_BASE_LO 0x1358u
#define R_CP_CTX_BASE_HI 0x135cu
#define R_CP_CTX_SIZE 0x1360u
#define R_CP_CTX_TAIL 0x1364u
#define R_CP_CTX_HEAD 0x1368u
#define R_CP_CTX_FENCE_SEQ_LO 0x136cu
#define R_CP_CTX_FENCE_SEQ_HI 0x1370u
#define R_CP_CTX_FENCE_ACK_LO 0x1374u
#define R_CP_CTX_FENCE_ACK_HI 0x1378u
#define R_CP_CTX_IRQ_STATUS 0x137cu
#define R_CP_CTX_IRQ_MASK 0x1380u
#define R_CP_CTX_FAULT 0x1384u
#define R_CP_CTX_STATUS 0x1388u
#define R_CP_CTX_CLEAR_FAULT 0x138cu
#define R_CP_CTX_IRQ_CLEAR 0x1390u
#define R_CP_CTX_RESET 0x1394u
#define R_CP_CTX_PRIORITY 0x1398u
#define R_CP_CTX_PREEMPT 0x139cu
#define R_CP_CTX_PENDING 0x13a0u
#define R_CP_CTX_ACTIVE 0x13a4u
#define R_CP_CTX_COUNT 0x13a8u
#define R_CP_CTX_PUBLISHED 0x13acu
/* G7.6 per-context hang watchdog (cp-abi.md 9.4). */
#define R_CP_CTX_WATCHDOG 0x13ecu
#define R_CP_CTX_HANG_HEAD 0x13f0u
#define R_CP_CTX_HANG_OPCODE 0x13f4u
/* G7.2 per-context GPU page-table state (selected by R_CP_CTX_SEL). */
#define R_CP_CTX_PT_ENABLE 0x13b0u
#define R_CP_CTX_PT_SATP_LO 0x13b4u
#define R_CP_CTX_PT_SATP_HI 0x13b8u
#define R_CP_CTX_PT_VMID 0x13bcu
/* G7.6b precise fault evidence (docs/cp-abi.md 7.2). */
#define R_CP_CTX_FAULT_PC 0x1410u
#define R_CP_CTX_FAULT_ADDR_LO 0x1414u
#define R_CP_CTX_FAULT_ADDR_HI 0x1418u
#define R_CP_CTX_FAULT_OPCODE 0x141cu
#define R_CP_CTX_FAULT_INFO 0x1420u
#define R_CU_FAULT 0x1424u
#define R_CU_FAULT_PC 0x1428u
#define R_CU_FAULT_ADDR_LO 0x142cu
#define R_CU_FAULT_ADDR_HI 0x1430u

/* G4.3 coherent host-write aperture counters (L2 extension window). */
#define R_L2_STATUS 0x1304u
#define R_L2_COH_WRITES 0x13d8u
#define R_L2_COH_HITS 0x13dcu
#define R_L2_COH_WRITEBACKS 0x13e0u
#define R_L2_COH_INVALIDATIONS 0x13e4u
#define R_L2_COH_WAIT_CYCLES 0x13e8u

/* Sv39 MMU control/status window (docs/mmu-integration.md 3.5). */
#define R_MMU_PRIV 0x01dcu
#define R_MMU_ENABLE 0x01e0u
#define R_MMU_SATP_LO 0x01e4u
#define R_MMU_SATP_HI 0x01e8u
#define R_MMU_FLUSH 0x01ecu
#define R_MMU_FAULT 0x01f0u
#define R_MMU_FAULT_ADDR_LO 0x01f4u
#define R_MMU_FAULT_ADDR_HI 0x01f8u
#define R_MMU_FLUSH_ASID 0x01fcu

#define STATUS_DONE (1u << 1)
#define STATUS_FAULT (1u << 2)

#define GPU_KERNEL_CODE 0x00040000u
#define GPU_FAULT_CODE 0x00041000u
#define STATUS_WORD_ADDR 0x00003000u
/* G7 multi-ring result block read by the Verilator testbench through the debug
 * port. The debug port reaches SRAM directly, so the firmware publishes the
 * heads/fences/faults it observed instead of the TB peeking at GPU CSRs. */
#define RING_EVIDENCE_ADDR 0x00003100u

#define UART_TX (*(vu32 *)0xF0000000u)
#define SIM_EXIT (*(vu32 *)0xF0000004u)

static void uart_putc(char c) {
    UART_TX = (u32)(unsigned char)c;
}

static void uart_puts(const char *s) {
    while (*s) {
        uart_putc(*s++);
    }
}

static void uart_hex(u32 v) {
    static const char hex[] = "0123456789abcdef";
    int i;
    uart_puts("0x");
    for (i = 7; i >= 0; --i) {
        uart_putc(hex[(v >> (i * 4)) & 0xfu]);
    }
}

static void sim_exit(u32 code) {
    *(vu32 *)STATUS_WORD_ADDR = code;
    SIM_EXIT = code;
    for (;;) {
    }
}

static void fail(u32 code, u32 detail) {
    uart_puts("SOC FAIL code=");
    uart_hex(code);
    uart_puts(" detail=");
    uart_hex(detail);
    uart_puts("\n");
    sim_exit(0xBAD00000u | ((code & 0xfffu) << 8) | (detail & 0xffu));
}

#ifdef SOC_CP_RING
/* ---------------------------------------------------------- command ring */
#define CP_RING_BASE 0x00030000u
#define CP_RING_SIZE 0x100u
#define CP_DESC 0x00030100u
#define CP_FENCE 0x31u

#ifndef SOC_CP_RING_MULTI
/* Write one 16-byte ring header. `off` is the byte offset within the ring. */
static void cp_ring_cmd(u32 off, u32 opcode, u32 flags, u32 size, u32 lo,
                        u32 hi) {
    vu32 *p = (vu32 *)(CP_RING_BASE + off);
    p[0] = opcode;
    p[1] = flags | (size << 16);
    p[2] = lo;
    p[3] = hi;
}

/* Program the CP and leave it enabled with the ring empty (head == tail). */
static void cp_start(u32 seq) {
    GPU_REG(R_CP_ENABLE) = 0u;
    GPU_REG(R_CP_RING_BASE) = CP_RING_BASE;
    GPU_REG(R_CP_RING_SIZE) = CP_RING_SIZE;
    GPU_REG(R_CP_FENCE_SEQ_LO) = seq;
    GPU_REG(R_CP_FENCE_SEQ_HI) = 0u;
    GPU_REG(R_CP_IRQ_MASK) = 7u;
    GPU_REG(R_CP_IRQ_CLEAR) = 1u;
    GPU_REG(R_CP_CLEAR_FAULT) = 1u;
    GPU_REG(R_CP_ENABLE) = 1u;
}

/* Wait for the DRAW/DISPATCH fence, then check the IRQ and head writeback. */
static void cp_wait_fence(u32 seq, u32 tail, u32 limit) {
    u32 i;
    u32 st = 0u;

    for (i = 0;; ++i) {
        if (GPU_REG(R_CP_FAULT) != 0u) {
            fail(0x20u, GPU_REG(R_CP_FAULT));
        }
        st = GPU_REG(R_CP_IRQ_STATUS);
        if ((st & 0x2u) != 0u) {
            fail(0x21u, st);
        }
        /* Wait for both the fence and the head writeback: DISPATCH with
         * fence-after acknowledges the fence one command early, so the fence
         * alone does not prove later ring entries have retired. */
        if (GPU_REG(R_CP_FENCE_ACK_LO) >= seq &&
            GPU_REG(R_CP_RING_HEAD) == tail) {
            break;
        }
        if (i > limit) {
            fail(0x22u, GPU_REG(R_CP_STATUS));
        }
    }
    /* Re-read: the break above can happen a few cycles after the fence IRQ is
     * raised, so the status sampled at the top of that iteration may be stale. */
    st = GPU_REG(R_CP_IRQ_STATUS);
    if ((st & 0x4u) == 0u) {
        fail(0x23u, st);
    }
    if (GPU_REG(R_CP_RING_HEAD) != tail) {
        fail(0x24u, GPU_REG(R_CP_RING_HEAD));
    }
    uart_puts("CP ring drained, irq_status=");
    uart_hex(st);
    uart_puts("\n");
}
#endif /* SOC_CP_RING_MULTI */

#ifdef SOC_CP_RING_MULTI
/* Write one 16-byte header into an arbitrary ring base. */
static void cp_cmd(u32 base, u32 off, u32 opcode, u32 flags, u32 size, u32 lo,
                   u32 hi) {
    vu32 *p = (vu32 *)(base + off);
    p[0] = opcode;
    p[1] = flags | (size << 16);
    p[2] = lo;
    p[3] = hi;
}

static void cp_ctx_select(u32 id) {
    GPU_REG(R_CP_CTX_SEL) = id;
}

/* Program one hardware context without ringing its doorbell. */
static void cp_ctx_config(u32 id, u32 base, u32 seq) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_ENABLE) = 0u;
    GPU_REG(R_CP_CTX_BASE_LO) = base;
    GPU_REG(R_CP_CTX_BASE_HI) = 0u;
    GPU_REG(R_CP_CTX_SIZE) = CP_RING_SIZE;
    GPU_REG(R_CP_CTX_FENCE_SEQ_LO) = seq;
    GPU_REG(R_CP_CTX_FENCE_SEQ_HI) = 0u;
    GPU_REG(R_CP_CTX_IRQ_MASK) = 7u;
    GPU_REG(R_CP_CTX_IRQ_CLEAR) = 1u;
    GPU_REG(R_CP_CTX_CLEAR_FAULT) = 1u;
    GPU_REG(R_CP_CTX_PRIORITY) = 0u;
    GPU_REG(R_CP_CTX_PREEMPT) = 0u;
}

static void cp_ctx_doorbell(u32 id, u32 tail) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_TAIL) = tail;
}

static void cp_ctx_enable(u32 id, u32 en) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_ENABLE) = en;
}

static void cp_ctx_wait_fence(u32 id, u32 seq, u32 tail, u32 limit) {
    u32 i;
    for (i = 0;; ++i) {
        cp_ctx_select(id);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            fail(0x50u, (id << 16) | GPU_REG(R_CP_CTX_FAULT));
        }
        if ((GPU_REG(R_CP_CTX_IRQ_STATUS) & 0x2u) != 0u) {
            fail(0x51u, id);
        }
        if (GPU_REG(R_CP_CTX_FENCE_ACK_LO) >= seq &&
            GPU_REG(R_CP_CTX_HEAD) == tail) {
            break;
        }
        if (i > limit) {
            fail(0x52u, id);
        }
    }
}

/* Write a DISPATCH descriptor for a 1x1x1 grid with one 32-thread block. */
static void cp_ctx_dispatch_desc(u32 addr, u32 code, u32 cst, u32 grid,
                                 u32 block) {
    vu32 *d = (vu32 *)addr;
    d[0] = code;
    d[1] = 0u;
    d[2] = 0x100u; /* code_size (informational) */
    d[3] = 0u; /* entry_pc */
    d[4] = cst;
    d[5] = 0u;
    d[6] = 0u;
    d[7] = 0u;
    d[8] = grid;
    d[9] = 1u;
    d[10] = 1u;
    d[11] = block;
    d[12] = 1u;
    d[13] = 1u;
    d[14] = 32u;
    d[15] = 0u;
}

#define CP0_RING 0x00030000u
#define CP1_RING 0x00032000u
#define CP0_TS 0x00030140u
#define CP1_TS 0x00032140u
#define CP0_FENCE 0x11u
#define CP1_FENCE 0x22u
#define CP1_RING2 0x00032400u
#define CP1_RING3 0x00032800u
#define CP1_RING4 0x00032c00u
#define CP0_RING5 0x00033000u
#define CP1_RING5 0x00033400u
#define CP_DESC5 0x00033600u
/* Per-context hang threshold in CP cycles. Short enough for the directed
 * test, long enough that ordinary NOP/FENCE/WAIT-retire commands do not trip
 * it. */
#define CP_HANG_CYCLES 2000u

/* ---------------- G7.2 per-context page tables (same VA, different PA) ------
 * Gas in both hardware contexts: DISPATCH vecadd_mmu through a private Sv39
 * tree. VA 0x4000_0000 / 0x4000_1000 map to different physical A/C pages per
 * context, while the identity 1 GiB leaf keeps the kernel code and B input
 * reachable. The two contexts deliberately reuse ASID 3: the CP must pulse
 * flush-by-ASID when the root changes or the second context would hit the
 * first context's cached translation. */
#define CP_PT_PTE_V 0x001u
#define CP_PT_PTE_R 0x002u
#define CP_PT_PTE_W 0x004u
#define CP_PT_PTE_X 0x008u
#define CP_PT_PTE_A 0x040u
#define CP_PT_PTE_D 0x080u

#define CP_PT_B 0x00010080u
#define CP_PT_A0 0x00010000u
#define CP_PT_C0 0x00011000u
#define CP_PT_A1 0x00017000u
#define CP_PT_C1 0x00018000u
#define CP_PT_ROOT0 0x00060000u
#define CP_PT_L10 0x00061000u
#define CP_PT_L00 0x00062000u
#define CP_PT_ROOT1 0x00063000u
#define CP_PT_L11 0x00064000u
#define CP_PT_L01 0x00065000u
#define CP_PT_RING0 0x00034000u
#define CP_PT_RING1 0x00034400u
#define CP_PT_DESC0 0x00034800u
#define CP_PT_DESC1 0x00034c00u

#define CP_PT_ASID 3u
#define CP_PT_FAULT_ASID 6u
#define CP_PT_VMID0 0x10u
#define CP_PT_VMID1 0x20u

static void cp_pt_zero(vu32 *p) {
    u32 i;
    for (i = 0; i < 1024u; ++i) {
        p[i] = 0u;
    }
}

static void cp_pt_set(vu32 *table, u32 index, u32 pte) {
    table[index * 2u] = pte;
    table[index * 2u + 1u] = 0u;
}

/* Build root -> L1 -> L0 with the identity 1 GiB leaf for [0, 1 GiB). The two
 * remapped 4 KiB leaves are the same VA in every tree and differ only in PA,
 * which is exactly the isolation property under test. `a_valid` clears the A
 * leaf for the fault-isolation stage. */
static void cp_pt_build(u32 root, u32 l1, u32 l0, u32 pa_a, u32 pa_c,
                        u32 a_valid) {
    vu32 *rt = (vu32 *)root;
    vu32 *lv1 = (vu32 *)l1;
    vu32 *lv0 = (vu32 *)l0;
    u32 rw = CP_PT_PTE_V | CP_PT_PTE_R | CP_PT_PTE_W | CP_PT_PTE_A |
             CP_PT_PTE_D;

    cp_pt_zero(rt);
    cp_pt_zero(lv1);
    cp_pt_zero(lv0);

    cp_pt_set(rt, 0u, (0u << 10) | (rw | CP_PT_PTE_X));
    cp_pt_set(rt, 1u, ((l1 >> 12) << 10) | CP_PT_PTE_V);
    cp_pt_set(lv1, 0u, ((l0 >> 12) << 10) | CP_PT_PTE_V);
    cp_pt_set(lv0, 0u, a_valid ? (((pa_a >> 12) << 10) | rw) : 0u);
    cp_pt_set(lv0, 1u, ((pa_c >> 12) << 10) | rw);
}

/* Program one hardware context's satp/ASID/VMID and translation enable. The
 * context must be disabled; the CP applies it on the next schedule. */
static void cp_pt_program(u32 id, u32 root, u32 asid, u32 vmid, u32 enable) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_PT_SATP_LO) = root >> 12;
    GPU_REG(R_CP_CTX_PT_SATP_HI) = (8u << 28) | ((asid & 0x1ffu) << 12);
    GPU_REG(R_CP_CTX_PT_VMID) = vmid;
    GPU_REG(R_CP_CTX_PT_ENABLE) = enable;
}

/* One DISPATCH + FENCE pair on a fresh ring. */
static void cp_pt_queue(u32 ring, u32 desc, u32 fence) {
    cp_cmd(ring, 0x00u, 1u, 0u, 64u, desc, 0u);
    cp_cmd(ring, 0x10u, 5u, 0u, 0u, fence, 0u);
}

static u32 cp_pt_verify(vu32 *c, vu32 *a, vu32 *b) {
    u32 i;
    u32 errors = 0;
    for (i = 0; i < 32u; ++i) {
        if (c[i] != (a[i] + b[i])) {
            ++errors;
        }
    }
    return errors;
}

static void cp_pt_fill(vu32 *a, u32 base) {
    u32 i;
    for (i = 0; i < 32u; ++i) {
        a[i] = base + i;
    }
}

static void cp_pt_sentinel(vu32 *c, u32 value) {
    u32 i;
    for (i = 0; i < 32u; ++i) {
        c[i] = value;
    }
}

/* L2 control/status (docs/03-memory-model.md, docs/perf.md 3.3). */
#define R_L2_CTL 0x1300u
#define R_L2_STATUS 0x1304u

/* The RV32I host publishes ring memory through the SoC SRAM, while the CP
 * reads it through the GPU L2. A ring line the CP already fetched therefore
 * hides a later host rewrite until the L2 is flushed and invalidated. The
 * fence release already wrote dirty lines back, so this is a clean
 * invalidation; the invalidate has no completion bit, so the bounded read
 * loop below gives it time to retire on an otherwise idle L2. */
static void l2_publish_ring(void) {
    u32 i;

    GPU_REG(R_L2_CTL) = 0x3u; /* enable + flush */
    for (i = 0; i < 4000000u; ++i) {
        u32 st = GPU_REG(R_L2_STATUS);
        if ((st & 0x1u) != 0u && (st & 0x2u) == 0u && (st & 0x4u) != 0u) {
            break;
        }
    }
    if (i >= 4000000u) {
        fail(0x61u, GPU_REG(R_L2_STATUS));
    }
    GPU_REG(R_L2_CTL) = 0x5u; /* enable + invalidate */
    for (i = 0; i < 64u; ++i) {
        (void)GPU_REG(R_CP_CTX_STATUS);
    }
}

/* G7 multi-ring SoC test: two hardware contexts with independent rings,
 * doorbells, heads and fences, then a fault in context 1 while context 0
 * keeps draining, followed by clear-fault recovery and an isolated reset.
 *
 * G4.3: every CPU store is published through the GPU's coherent host-write
 * aperture before it commits, so the firmware appends commands to lines the
 * CP has already fetched without any manual flush/invalidate. The repair of
 * context 1 at its faulting head and the final context-0 commands at 0x60/0x70
 * deliberately rewrite an already-cached 64-byte line; the CP must observe
 * them (command/fence) after the doorbell. The explicit flush+invalidate path
 * is still exercised once at the end as a diagnostic. */
static void run_ring_multi(void) {
    u32 i;
    u32 count = GPU_REG(R_CP_CTX_COUNT);

    if (count != 4u) {
        fail(0x55u, count);
    }
    uart_puts("ring-multi: 4 contexts, configuring 0 and 1\n");

    /* Context 0: NOP, TIMESTAMP, FENCE 0x11, and a trailing NOP so the first
     * two rings end on a 64-byte line boundary (head 0x40). */
    cp_ctx_config(0u, CP0_RING, CP0_FENCE);
    cp_cmd(CP0_RING, 0x00u, 0u, 0u, 0u, 0u, 0u);
    cp_cmd(CP0_RING, 0x10u, 7u, 0u, 0u, CP0_TS, 0u);
    cp_cmd(CP0_RING, 0x20u, 5u, 0u, 0u, CP0_FENCE, 0u);
    cp_cmd(CP0_RING, 0x30u, 0u, 0u, 0u, 0u, 0u);
    *(vu32 *)CP0_TS = 0u;
    *((vu32 *)CP0_TS + 1) = 0u;

    /* Context 1: NOP, TIMESTAMP, FENCE 0x22, trailing NOP. */
    cp_ctx_config(1u, CP1_RING, CP1_FENCE);
    cp_cmd(CP1_RING, 0x00u, 0u, 0u, 0u, 0u, 0u);
    cp_cmd(CP1_RING, 0x10u, 7u, 0u, 0u, CP1_TS, 0u);
    cp_cmd(CP1_RING, 0x20u, 5u, 0u, 0u, CP1_FENCE, 0u);
    cp_cmd(CP1_RING, 0x30u, 0u, 0u, 0u, 0u, 0u);
    *(vu32 *)CP1_TS = 0u;
    *((vu32 *)CP1_TS + 1) = 0u;

    /* Ring both doorbells, then enable both contexts so the scheduler really
     * interleaves two runnable rings at command boundaries. */
    cp_ctx_doorbell(0u, 0x40u);
    cp_ctx_doorbell(1u, 0x40u);
    cp_ctx_enable(0u, 1u);
    cp_ctx_enable(1u, 1u);
    uart_puts("ring-multi: both doorbells rung\n");

    cp_ctx_wait_fence(0u, CP0_FENCE, 0x40u, 4000000u);
    cp_ctx_wait_fence(1u, CP1_FENCE, 0x40u, 4000000u);

    cp_ctx_select(0u);
    if (GPU_REG(R_CP_CTX_HEAD) != 0x40u) {
        fail(0x56u, GPU_REG(R_CP_CTX_HEAD));
    }
    cp_ctx_select(1u);
    if (GPU_REG(R_CP_CTX_HEAD) != 0x40u) {
        fail(0x57u, GPU_REG(R_CP_CTX_HEAD));
    }
    if ((*(vu32 *)CP0_TS == 0u && *((vu32 *)CP0_TS + 1) == 0u) ||
        (*(vu32 *)CP1_TS == 0u && *((vu32 *)CP1_TS + 1) == 0u)) {
        fail(0x58u, 0u);
    }
    uart_puts("ring-multi: two rings drained independently\n");

    /* Fault isolation: context 1 hits an unknown opcode on the fresh 0x40 line
     * (0x40..0x7f, never fetched before); context 0 still retires its next
     * NOP+FENCE pair written on the same line. */
    cp_cmd(CP1_RING, 0x40u, 0xEEu, 0u, 0u, 0u, 0u);
    cp_cmd(CP0_RING, 0x40u, 0u, 0u, 0u, 0u, 0u);
    cp_cmd(CP0_RING, 0x50u, 5u, 0u, 0u, 0x33u, 0u);
    cp_ctx_doorbell(0u, 0x60u);
    cp_ctx_doorbell(1u, 0x50u);

    for (i = 0; i < 4000000u; ++i) {
        cp_ctx_select(0u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            fail(0x59u, GPU_REG(R_CP_CTX_FAULT));
        }
        if (GPU_REG(R_CP_CTX_HEAD) == 0x60u &&
            GPU_REG(R_CP_CTX_FENCE_ACK_LO) >= 0x33u) {
            break;
        }
    }
    if (i >= 4000000u) {
        fail(0x5au, 0u);
    }
    cp_ctx_select(0u);
    uart_puts("ring-multi: ctx0 h=");
    uart_hex(GPU_REG(R_CP_CTX_HEAD));
    cp_ctx_select(1u);
    uart_puts(" ctx1 h=");
    uart_hex(GPU_REG(R_CP_CTX_HEAD));
    uart_puts(" f=");
    uart_hex(GPU_REG(R_CP_CTX_FAULT));
    uart_puts(" s=");
    uart_hex(GPU_REG(R_CP_CTX_STATUS));
    uart_puts("\n");
    /* Wait for context 1 to reach (and fault on) its bad command. */
    for (i = 0; i < 500000u; ++i) {
        cp_ctx_select(1u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            break;
        }
    }
    if (i >= 500000u) {
        fail(0x5bu, GPU_REG(R_CP_CTX_STATUS));
    }
    cp_ctx_select(1u);
    if (GPU_REG(R_CP_CTX_FAULT) == 0u ||
        GPU_REG(R_CP_CTX_FAULT) != 0x40u ||
        GPU_REG(R_CP_CTX_HEAD) != 0x40u) {
        fail(0x5cu, GPU_REG(R_CP_CTX_FAULT));
    }
    cp_ctx_select(0u);
    if (GPU_REG(R_CP_CTX_HEAD) != 0x60u ||
        GPU_REG(R_CP_CTX_FENCE_ACK_LO) != 0x33u) {
        fail(0x5du, GPU_REG(R_CP_CTX_HEAD));
    }
    uart_puts("ring-multi: context fault isolated, context 0 drained\n");

    /* Publish the isolation snapshot for the external testbench. */
    {
        vu32 *ev = (vu32 *)RING_EVIDENCE_ADDR;
        cp_ctx_select(0u);
        ev[0] = 0x47370001u; /* magic/version */
        ev[1] = GPU_REG(R_CP_CTX_HEAD);
        ev[2] = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        ev[3] = GPU_REG(R_CP_CTX_FAULT);
        cp_ctx_select(1u);
        ev[4] = GPU_REG(R_CP_CTX_HEAD);
        ev[5] = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        ev[6] = GPU_REG(R_CP_CTX_FAULT);
        ev[7] = GPU_REG(R_CP_CTX_STATUS);
    }

    /* Repair context 1 at the faulting entry. This rewrites a line the CP
     * already fetched; the coherent host-write path invalidates the cached
     * copy per store, so no manual flush/invalidate is needed and the context
     * resumes at the saved head observing the repaired NOP. */
    cp_cmd(CP1_RING, 0x40u, 0u, 0u, 0u, 0u, 0u);
    cp_ctx_select(1u);
    GPU_REG(R_CP_CTX_CLEAR_FAULT) = 1u;
    for (i = 0; i < 4000000u; ++i) {
        cp_ctx_select(1u);
        if (GPU_REG(R_CP_CTX_HEAD) == 0x50u) {
            break;
        }
    }
    if (i >= 4000000u) {
        fail(0x5eu, GPU_REG(R_CP_CTX_HEAD));
    }
    uart_puts("ring-multi: context 1 recovered at the saved head\n");

    /* reset(ctx1) clears only context 1 runtime state; context 0's head,
     * fence and fault state must survive. */
    cp_ctx_enable(1u, 0u);
    cp_ctx_select(1u);
    GPU_REG(R_CP_CTX_RESET) = 1u;
    cp_ctx_select(1u);
    if (GPU_REG(R_CP_CTX_HEAD) != 0u || GPU_REG(R_CP_CTX_FENCE_ACK_LO) != 0u) {
        fail(0x5fu, GPU_REG(R_CP_CTX_HEAD));
    }
    cp_ctx_select(0u);
    if (GPU_REG(R_CP_CTX_HEAD) != 0x60u || GPU_REG(R_CP_CTX_FAULT) != 0u) {
        fail(0x60u, GPU_REG(R_CP_CTX_HEAD));
    }

    /* Post-reset recovery: context 0 appends NOP+FENCE 0x55 at 0x60/0x70 into
     * the 0x40 line the CP fetched (and has cached) long ago, then rings the
     * doorbell. This is the cached-line publication test: the coherence path
     * must make the new commands visible without a manual flush. Context 1
     * restarts from a brand-new, never-fetched ring base. */
    cp_cmd(CP0_RING, 0x60u, 0u, 0u, 0u, 0u, 0u);
    cp_cmd(CP0_RING, 0x70u, 5u, 0u, 0u, 0x55u, 0u);
    cp_ctx_doorbell(0u, 0x80u);
    cp_ctx_config(1u, CP1_RING2, 0x44u);
    cp_cmd(CP1_RING2, 0x00u, 0u, 0u, 0u, 0u, 0u);
    cp_cmd(CP1_RING2, 0x10u, 5u, 0u, 0u, 0x44u, 0u);
    cp_ctx_doorbell(1u, 0x20u);
    cp_ctx_enable(1u, 1u);
    cp_ctx_wait_fence(0u, 0x55u, 0x80u, 4000000u);
    cp_ctx_wait_fence(1u, 0x44u, 0x20u, 4000000u);
    cp_ctx_select(0u);
    if (GPU_REG(R_CP_CTX_HEAD) != 0x80u ||
        GPU_REG(R_CP_CTX_FENCE_ACK_LO) != 0x55u) {
        fail(0x62u, GPU_REG(R_CP_CTX_HEAD));
    }
    cp_ctx_select(1u);
    if (GPU_REG(R_CP_CTX_HEAD) != 0x20u ||
        GPU_REG(R_CP_CTX_FENCE_ACK_LO) != 0x44u ||
        GPU_REG(R_CP_CTX_FAULT) != 0u) {
        fail(0x63u, GPU_REG(R_CP_CTX_HEAD));
    }
    uart_puts("ring-multi: reset isolated, both contexts recovered\n");

    /* Publish the final per-context state and a completion marker. */
    {
        vu32 *ev = (vu32 *)RING_EVIDENCE_ADDR;
        cp_ctx_select(0u);
        ev[8] = GPU_REG(R_CP_CTX_HEAD);
        ev[9] = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        ev[10] = GPU_REG(R_CP_CTX_FAULT);
        cp_ctx_select(1u);
        ev[11] = GPU_REG(R_CP_CTX_HEAD);
        ev[12] = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        ev[13] = GPU_REG(R_CP_CTX_FAULT);
        ev[14] = 0xc0deu;
        /* G4.3 evidence: host-coherence counters and per-context doorbell
         * publication count. A nonzero hit count proves that at least one
         * host store rewrote an already-cached ring line. */
        ev[15] = GPU_REG(R_L2_COH_WRITES);
        ev[16] = GPU_REG(R_L2_COH_HITS);
        ev[17] = GPU_REG(R_L2_COH_WRITEBACKS);
        ev[18] = GPU_REG(R_L2_COH_INVALIDATIONS);
        ev[19] = GPU_REG(R_L2_COH_WAIT_CYCLES);
        cp_ctx_select(0u);
        ev[20] = GPU_REG(R_CP_CTX_PUBLISHED);
        cp_ctx_select(1u);
        ev[21] = GPU_REG(R_CP_CTX_PUBLISHED);
        ev[22] = GPU_REG(R_L2_STATUS);
        /* Fallback/diagnostic: the explicit flush+invalidate path still works.
         * Nothing is in flight here, so this exercises the registers only. */
        l2_publish_ring();
        ev[23] = 0xfa11u;
    }

    /* ---------------- G7.6 per-context hang watchdog --------------------- */
    /* Context 1 waits on a fence that never arrives. With the watchdog armed
     * the CP latches fault 0x48 (HANG) with the command head/opcode evidence
     * while context 0 keeps its own ring. clearFault recovers the repaired
     * command, then a second hang is recovered by the per-context reset. */
    {
        vu32 *ev = (vu32 *)RING_EVIDENCE_ADDR;
        u32 fault_code;
        u32 hang_head;
        u32 hang_opcode;
        u32 hang_status;

        /* Queue context 0's NOP+FENCE 0x77 on a fresh line, but ring its
         * doorbell only after context 1's WAIT is already in flight. */
        cp_cmd(CP0_RING, 0x80u, 0u, 0u, 0u, 0u, 0u);
        cp_cmd(CP0_RING, 0x90u, 5u, 0u, 0u, 0x77u, 0u);

        cp_ctx_config(1u, CP1_RING3, 0x66u);
        cp_cmd(CP1_RING3, 0x00u, 6u, 0u, 0u, 0xdeadu, 0u); /* WAIT forever */
        cp_cmd(CP1_RING3, 0x10u, 0u, 0u, 0u, 0u, 0u);
        cp_cmd(CP1_RING3, 0x20u, 5u, 0u, 0u, 0x66u, 0u);
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u; /* fresh base, head 0 */
        GPU_REG(R_CP_CTX_WATCHDOG) = CP_HANG_CYCLES;
        GPU_REG(R_CP_CTX_PRIORITY) = 3u; /* the WAIT wins the scheduler */
        GPU_REG(R_CP_CTX_ENABLE) = 1u;

        /* An armed watchdog must not fire while no command is in flight. */
        for (i = 0; i < 3000u; ++i) {
            cp_ctx_select(1u);
            (void)GPU_REG(R_CP_CTX_STATUS);
        }
        cp_ctx_select(1u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            fail(0x64u, GPU_REG(R_CP_CTX_FAULT));
        }
        cp_ctx_select(0u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            fail(0x65u, GPU_REG(R_CP_CTX_FAULT));
        }

        /* Start the hung context first (priority 3), then the healthy one. */
        cp_ctx_doorbell(1u, 0x30u);
        cp_ctx_doorbell(0u, 0xa0u);

        for (i = 0; i < 4000000u; ++i) {
            cp_ctx_select(1u);
            if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
                break;
            }
        }
        if (i >= 4000000u) {
            fail(0x66u, GPU_REG(R_CP_CTX_STATUS));
        }
        cp_ctx_select(1u);
        fault_code = GPU_REG(R_CP_CTX_FAULT);
        hang_head = GPU_REG(R_CP_CTX_HANG_HEAD);
        hang_opcode = GPU_REG(R_CP_CTX_HANG_OPCODE);
        hang_status = GPU_REG(R_CP_CTX_STATUS);
        if (fault_code != 0x48u || hang_head != 0u || hang_opcode != 6u ||
            (hang_status & 0x10u) == 0u ||
            GPU_REG(R_CP_CTX_HEAD) != 0u) {
            fail(0x67u, fault_code);
        }
        uart_puts("ring-multi: ctx1 hang fault=");
        uart_hex(fault_code);
        uart_puts(" head=");
        uart_hex(hang_head);
        uart_puts(" opcode=");
        uart_hex(hang_opcode);
        uart_puts("\n");

        /* The hung context leaves the runnable set, so the healthy ring
         * drains behind it without any host recovery action. */
        for (i = 0; i < 4000000u; ++i) {
            cp_ctx_select(0u);
            if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
                fail(0x68u, GPU_REG(R_CP_CTX_FAULT));
            }
            if (GPU_REG(R_CP_CTX_HEAD) == 0xa0u &&
                GPU_REG(R_CP_CTX_FENCE_ACK_LO) >= 0x77u) {
                break;
            }
        }
        if (i >= 4000000u) {
            fail(0x69u, GPU_REG(R_CP_CTX_HEAD));
        }
        cp_ctx_select(0u);
        ev[28] = GPU_REG(R_CP_CTX_HEAD);
        ev[29] = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        ev[24] = fault_code;
        ev[25] = hang_head;
        ev[26] = hang_opcode;
        ev[27] = hang_status;
        uart_puts("ring-multi: ctx0 drained while ctx1 hung\n");

        /* Repair the wedged head and clear the hang. The rewritten line is
         * already cached by the CP, so this also exercises the G4.3 coherent
         * host-write repair path; ctx1 resumes at its saved head. */
        cp_cmd(CP1_RING3, 0x00u, 0u, 0u, 0u, 0u, 0u);
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_CLEAR_FAULT) = 1u;
        for (i = 0; i < 4000000u; ++i) {
            cp_ctx_select(1u);
            if (GPU_REG(R_CP_CTX_HEAD) == 0x30u &&
                GPU_REG(R_CP_CTX_FENCE_ACK_LO) >= 0x66u) {
                break;
            }
        }
        if (i >= 4000000u) {
            fail(0x6au, GPU_REG(R_CP_CTX_HEAD));
        }
        cp_ctx_select(1u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u ||
            (GPU_REG(R_CP_CTX_STATUS) & 0x10u) != 0u ||
            GPU_REG(R_CP_CTX_HANG_HEAD) != 0u ||
            GPU_REG(R_CP_CTX_HANG_OPCODE) != 0u) {
            fail(0x6bu, GPU_REG(R_CP_CTX_FAULT));
        }
        ev[30] = GPU_REG(R_CP_CTX_HEAD);
        ev[31] = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        ev[36] = GPU_REG(R_CP_CTX_STATUS);
        uart_puts("ring-multi: hang cleared, ctx1 recovered\n");

        /* The watchdog stays armed after recovery; an idle ring must not fire. */
        for (i = 0; i < 3000u; ++i) {
            cp_ctx_select(1u);
            (void)GPU_REG(R_CP_CTX_STATUS);
        }
        cp_ctx_select(1u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u ||
            (GPU_REG(R_CP_CTX_STATUS) & 0x10u) != 0u) {
            fail(0x6cu, GPU_REG(R_CP_CTX_FAULT));
        }

        /* Second hang on a fresh ring (NOP, WAIT, FENCE), recovered by
         * reset(ctx1) alone; context 0 stays untouched. */
        cp_ctx_config(1u, CP1_RING4, 0x88u);
        cp_cmd(CP1_RING4, 0x00u, 0u, 0u, 0u, 0u, 0u);
        cp_cmd(CP1_RING4, 0x10u, 6u, 0u, 0u, 0xbeefu, 0u); /* WAIT forever */
        cp_cmd(CP1_RING4, 0x20u, 5u, 0u, 0u, 0x88u, 0u);
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;
        GPU_REG(R_CP_CTX_WATCHDOG) = CP_HANG_CYCLES;
        GPU_REG(R_CP_CTX_PRIORITY) = 3u;
        GPU_REG(R_CP_CTX_ENABLE) = 1u;
        cp_ctx_doorbell(1u, 0x30u);
        for (i = 0; i < 4000000u; ++i) {
            cp_ctx_select(1u);
            if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
                break;
            }
        }
        if (i >= 4000000u) {
            fail(0x6du, GPU_REG(R_CP_CTX_STATUS));
        }
        cp_ctx_select(1u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0x48u ||
            GPU_REG(R_CP_CTX_HANG_HEAD) != 0x10u ||
            GPU_REG(R_CP_CTX_HANG_OPCODE) != 6u ||
            GPU_REG(R_CP_CTX_HEAD) != 0x10u) {
            fail(0x6eu, GPU_REG(R_CP_CTX_FAULT));
        }
        ev[32] = GPU_REG(R_CP_CTX_FAULT);
        ev[33] = GPU_REG(R_CP_CTX_HANG_HEAD);
        ev[34] = GPU_REG(R_CP_CTX_HANG_OPCODE);
        cp_ctx_enable(1u, 0u);
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;
        cp_ctx_select(1u);
        if (GPU_REG(R_CP_CTX_HEAD) != 0u ||
            GPU_REG(R_CP_CTX_FAULT) != 0u ||
            (GPU_REG(R_CP_CTX_STATUS) & 0x10u) != 0u ||
            GPU_REG(R_CP_CTX_HANG_HEAD) != 0u) {
            fail(0x6fu, GPU_REG(R_CP_CTX_HEAD));
        }
        ev[35] = GPU_REG(R_CP_CTX_HEAD);
        ev[37] = GPU_REG(R_CP_CTX_STATUS);
        cp_ctx_select(0u);
        ev[38] = GPU_REG(R_CP_CTX_HEAD);
        ev[39] = GPU_REG(R_CP_CTX_FAULT);
        if (ev[38] != 0xa0u || ev[39] != 0u) {
            fail(0x70u, GPU_REG(R_CP_CTX_HEAD));
        }
        uart_puts("ring-multi: second hang reset, both contexts healthy\n");
    }

    /* ---------------- G7.6b precise per-context fault evidence ----------- */
    /* Context 0 dispatches a kernel whose second instruction is TRAP. The CU
     * must report PC=GPU_KERNEL_CODE+8, code 6, lane 0/warp 0 and no memory
     * operand; the CP must latch that in context 0's evidence registers plus
     * the DISPATCH opcode, while context 1 keeps draining its own ring. */
    {
        vu32 *ev = (vu32 *)RING_EVIDENCE_ADDR;
        vu32 *code = (vu32 *)GPU_KERNEL_CODE;
        u32 fcode, fpc, finfo, fop, flo, fhi;
        u32 cuinfo, cupc, evinfo;

        for (i = 0; i < CP_FAULT_KERNEL_WORDS; ++i) {
            code[i] = cp_fault_kernel[i];
        }

        /* Context 0: fresh ring, dispatch the trap kernel. */
        cp_ctx_enable(0u, 0u);
        cp_ctx_select(0u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;
        cp_ctx_config(0u, CP0_RING5, 0x99u);
        cp_ctx_dispatch_desc(CP_DESC5, GPU_KERNEL_CODE, 0u, 1u, 32u);
        cp_cmd(CP0_RING5, 0x00u, 1u, 0u, 64u, CP_DESC5, 0u);
        cp_ctx_select(0u);
        GPU_REG(R_CP_CTX_PRIORITY) = 3u;
        GPU_REG(R_CP_CTX_WATCHDOG) = 0u;

        /* Context 1: a healthy NOP + FENCE 0xaa ring to prove isolation. */
        cp_ctx_enable(1u, 0u);
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;
        cp_ctx_config(1u, CP1_RING5, 0xaau);
        cp_cmd(CP1_RING5, 0x00u, 0u, 0u, 0u, 0u, 0u);
        cp_cmd(CP1_RING5, 0x10u, 5u, 0u, 0u, 0xaau, 0u);
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_PRIORITY) = 0u;
        GPU_REG(R_CP_CTX_WATCHDOG) = 0u;

        cp_ctx_doorbell(0u, 0x10u);
        cp_ctx_enable(0u, 1u);
        cp_ctx_doorbell(1u, 0x20u);
        cp_ctx_enable(1u, 1u);

        for (i = 0; i < 4000000u; ++i) {
            cp_ctx_select(0u);
            if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
                break;
            }
        }
        if (i >= 4000000u) {
            fail(0x71u, GPU_REG(R_CP_CTX_STATUS));
        }
        cp_ctx_select(0u);
        fcode = GPU_REG(R_CP_CTX_FAULT);
        fpc = GPU_REG(R_CP_CTX_FAULT_PC);
        finfo = GPU_REG(R_CP_CTX_FAULT_INFO);
        fop = GPU_REG(R_CP_CTX_FAULT_OPCODE);
        flo = GPU_REG(R_CP_CTX_FAULT_ADDR_LO);
        fhi = GPU_REG(R_CP_CTX_FAULT_ADDR_HI);

        /* Exact CP evidence: ISA TRAP code 6, PC codeAddr+8, context 0, lane 0,
         * warp 0, no access, DISPATCH opcode, address 0. INFO is exactly the
         * valid bit when every other field is zero. */
        if (fcode != 6u || fpc != (GPU_KERNEL_CODE + 8u) || finfo != 0x1u ||
            fop != 1u || flo != 0u || fhi != 0u) {
            fail(0x72u, fcode);
        }
        /* The CU window carries the same first-fault record. */
        cuinfo = GPU_REG(R_CU_FAULT);
        cupc = GPU_REG(R_CU_FAULT_PC);
        if (cuinfo != 0x00060001u || cupc != (GPU_KERNEL_CODE + 8u) ||
            GPU_REG(R_CU_FAULT_ADDR_LO) != 0u ||
            GPU_REG(R_CU_FAULT_ADDR_HI) != 0u) {
            fail(0x73u, cuinfo);
        }
        if (GPU_REG(R_CP_CTX_HEAD) != 0u) {
            fail(0x74u, GPU_REG(R_CP_CTX_HEAD));
        }

        /* Context 1 must have drained its own ring with no fault/evidence. */
        for (i = 0; i < 4000000u; ++i) {
            cp_ctx_select(1u);
            if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
                fail(0x75u, GPU_REG(R_CP_CTX_FAULT));
            }
            if (GPU_REG(R_CP_CTX_HEAD) == 0x20u &&
                GPU_REG(R_CP_CTX_FENCE_ACK_LO) >= 0xaau) {
                break;
            }
        }
        if (i >= 4000000u) {
            fail(0x76u, GPU_REG(R_CP_CTX_STATUS));
        }
        cp_ctx_select(1u);
        evinfo = GPU_REG(R_CP_CTX_FAULT_INFO);
        ev[40] = fcode;
        ev[41] = fpc;
        ev[42] = finfo;
        ev[43] = fop;
        ev[44] = flo;
        ev[45] = fhi;
        ev[46] = cuinfo;
        ev[47] = cupc;
        ev[48] = GPU_REG(R_CP_CTX_HEAD);
        ev[49] = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        ev[50] = GPU_REG(R_CP_CTX_FAULT);
        ev[51] = evinfo;
        if (evinfo != 0u) {
            fail(0x77u, evinfo);
        }
        uart_puts("ring-multi: cu fault pc=");
        uart_hex(fpc);
        uart_puts(" code=");
        uart_hex(fcode);
        uart_puts(" info=");
        uart_hex(finfo);
        uart_puts("\n");

        /* clearFault(ctx0) clears only its evidence; ctx1 stays untouched. */
        cp_ctx_select(0u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_CLEAR_FAULT) = 1u;
        for (i = 0; i < 256u; ++i) {
            cp_ctx_select(0u);
            if (GPU_REG(R_CP_CTX_FAULT) == 0u) {
                break;
            }
        }
        cp_ctx_select(0u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u ||
            GPU_REG(R_CP_CTX_FAULT_PC) != 0u ||
            GPU_REG(R_CP_CTX_FAULT_INFO) != 0u ||
            GPU_REG(R_CP_CTX_FAULT_OPCODE) != 0u ||
            GPU_REG(R_CP_CTX_FAULT_ADDR_LO) != 0u) {
            fail(0x78u, GPU_REG(R_CP_CTX_FAULT_INFO));
        }
        cp_ctx_select(1u);
        if (GPU_REG(R_CP_CTX_HEAD) != 0x20u ||
            GPU_REG(R_CP_CTX_FENCE_ACK_LO) != 0xaau ||
            GPU_REG(R_CP_CTX_FAULT) != 0u ||
            GPU_REG(R_CP_CTX_FAULT_INFO) != 0u) {
            fail(0x79u, GPU_REG(R_CP_CTX_HEAD));
        }
        ev[52] = GPU_REG(R_CP_CTX_HEAD);
        ev[53] = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        uart_puts("ring-multi: fault evidence cleared, ctx1 untouched\n");
    }

    /* ---------------- G7.2 per-context page tables ----------------------- */
    /* Two hardware contexts run the same vecadd_mmu kernel over the SAME
     * virtual addresses (A=0x4000_0000, C=0x4000_1000) but private Sv39
     * trees. Context 0 maps A/C to (A0,C0), context 1 to (A1,C1). The second
     * context deliberately reuses ASID 3 with a different root: the CP must
     * shoot that ASID down before ctx1 executes. A final stage leaves ctx1's
     * A leaf invalid so the same kernel page-faults only in ctx1 while ctx0
     * completes. */
    {
        vu32 *ev = (vu32 *)RING_EVIDENCE_ADDR;
        vu32 *code = (vu32 *)GPU_KERNEL_CODE;
        vu32 *a0 = (vu32 *)CP_PT_A0;
        vu32 *c0 = (vu32 *)CP_PT_C0;
        vu32 *a1 = (vu32 *)CP_PT_A1;
        vu32 *c1 = (vu32 *)CP_PT_C1;
        vu32 *bb = (vu32 *)CP_PT_B;
        u32 err0, err1, f0, f1, h0, h1, fa0, fa1;

        cp_ctx_enable(0u, 0u);
        cp_ctx_enable(1u, 0u);
        cp_ctx_select(0u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;

        for (i = 0; i < VECADD_MMU_KERNEL_WORDS; ++i) {
            code[i] = vecadd_mmu_kernel[i];
        }
        cp_pt_fill(a0, 0x100u);
        cp_pt_fill(a1, 0x200u);
        cp_pt_fill(bb, 0x1000u);
        cp_pt_sentinel(c0, 0xdeadbeefu);
        cp_pt_sentinel(c1, 0xdeadbeefu);
        cp_pt_build(CP_PT_ROOT0, CP_PT_L10, CP_PT_L00, CP_PT_A0, CP_PT_C0,
                    1u);
        cp_pt_build(CP_PT_ROOT1, CP_PT_L11, CP_PT_L01, CP_PT_A1, CP_PT_C1,
                    1u);

        /* Context 0 alone: same VA -> PA A0/C0. */
        cp_ctx_config(0u, CP_PT_RING0, 0x120u);
        cp_ctx_dispatch_desc(CP_PT_DESC0, GPU_KERNEL_CODE, 0u, 1u, 32u);
        cp_pt_queue(CP_PT_RING0, CP_PT_DESC0, 0x120u);
        cp_pt_program(0u, CP_PT_ROOT0, CP_PT_ASID, CP_PT_VMID0, 1u);
        cp_ctx_select(0u);
        GPU_REG(R_CP_CTX_PRIORITY) = 3u;
        GPU_REG(R_CP_CTX_WATCHDOG) = 0u;
        cp_ctx_doorbell(0u, 0x20u);
        cp_ctx_enable(0u, 1u);
        cp_ctx_wait_fence(0u, 0x120u, 0x20u, 8000000u);

        err0 = cp_pt_verify(c0, a0, bb);
        if (err0 != 0u) {
            fail(0x80u, err0);
        }
        /* ctx1 never ran: its private output page is still the sentinel. */
        if (c1[0] != 0xdeadbeefu || c1[31] != 0xdeadbeefu) {
            fail(0x81u, c1[0]);
        }
        cp_ctx_select(0u);
        f0 = GPU_REG(R_CP_CTX_FAULT);
        h0 = GPU_REG(R_CP_CTX_HEAD);
        fa0 = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        uart_puts("ring-multi: ctx0 VA 0x40000000 -> PA A0, C0 written\n");

        /* Context 1: same ASID, different root, same VA -> PA A1/C1. */
        cp_ctx_enable(0u, 0u);
        cp_ctx_config(1u, CP_PT_RING1, 0x130u);
        cp_ctx_dispatch_desc(CP_PT_DESC1, GPU_KERNEL_CODE, 0u, 1u, 32u);
        cp_pt_queue(CP_PT_RING1, CP_PT_DESC1, 0x130u);
        cp_pt_program(1u, CP_PT_ROOT1, CP_PT_ASID, CP_PT_VMID1, 1u);
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_PRIORITY) = 3u;
        GPU_REG(R_CP_CTX_WATCHDOG) = 0u;
        cp_ctx_doorbell(1u, 0x20u);
        cp_ctx_enable(1u, 1u);
        cp_ctx_wait_fence(1u, 0x130u, 0x20u, 8000000u);

        err1 = cp_pt_verify(c1, a1, bb);
        if (err1 != 0u) {
            fail(0x82u, err1);
        }
        if (cp_pt_verify(c0, a0, bb) != 0u) {
            fail(0x83u, 0x0u);
        }
        cp_ctx_select(1u);
        f1 = GPU_REG(R_CP_CTX_FAULT);
        h1 = GPU_REG(R_CP_CTX_HEAD);
        fa1 = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        uart_puts("ring-multi: ctx1 same ASID/VA -> PA A1, C1 written\n");

        ev[54] = 0x47320001u;
        ev[55] = f0;
        ev[56] = h0;
        ev[57] = fa0;
        ev[58] = f1;
        ev[59] = h1;
        ev[60] = fa1;
        ev[61] = err0;
        ev[62] = err1;
        ev[63] = c0[0];
        ev[64] = c1[0];

        /* Fault isolation: ctx1's A leaf is invalid, ctx0's tree still valid.
         * ctx1 uses a fresh ASID so no stale ctx1 TLB entry can satisfy the
         * access; the walk must fault with ISA code 3. ctx0 then completes. */
        cp_ctx_enable(0u, 0u);
        cp_ctx_enable(1u, 0u);
        cp_ctx_select(0u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;

        cp_pt_sentinel(c0, 0xcafef00du);
        cp_pt_sentinel(c1, 0xcafef00du);
        cp_pt_build(CP_PT_ROOT1, CP_PT_L11, CP_PT_L01, CP_PT_A1, CP_PT_C1,
                    0u);

        cp_ctx_config(0u, CP_PT_RING0, 0x140u);
        cp_ctx_dispatch_desc(CP_PT_DESC0, GPU_KERNEL_CODE, 0u, 1u, 32u);
        cp_pt_queue(CP_PT_RING0, CP_PT_DESC0, 0x140u);
        cp_pt_program(0u, CP_PT_ROOT0, CP_PT_ASID, CP_PT_VMID0, 1u);
        cp_ctx_select(0u);
        GPU_REG(R_CP_CTX_PRIORITY) = 0u;
        GPU_REG(R_CP_CTX_WATCHDOG) = 0u;

        cp_ctx_config(1u, CP_PT_RING1, 0x150u);
        cp_ctx_dispatch_desc(CP_PT_DESC1, GPU_KERNEL_CODE, 0u, 1u, 32u);
        cp_pt_queue(CP_PT_RING1, CP_PT_DESC1, 0x150u);
        cp_pt_program(1u, CP_PT_ROOT1, CP_PT_FAULT_ASID, CP_PT_VMID1, 1u);
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_PRIORITY) = 3u;
        GPU_REG(R_CP_CTX_WATCHDOG) = 0u;

        cp_ctx_doorbell(0u, 0x20u);
        cp_ctx_doorbell(1u, 0x20u);
        cp_ctx_enable(0u, 1u);
        cp_ctx_enable(1u, 1u);

        for (i = 0; i < 8000000u; ++i) {
            cp_ctx_select(1u);
            if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
                break;
            }
        }
        if (i >= 8000000u) {
            fail(0x84u, GPU_REG(R_CP_CTX_STATUS));
        }
        cp_ctx_select(1u);
        f1 = GPU_REG(R_CP_CTX_FAULT);
        h1 = GPU_REG(R_CP_CTX_HEAD);
        if (f1 != 3u || h1 != 0u) {
            fail(0x85u, f1);
        }
        cp_ctx_wait_fence(0u, 0x140u, 0x20u, 8000000u);
        cp_ctx_select(0u);
        f0 = GPU_REG(R_CP_CTX_FAULT);
        h0 = GPU_REG(R_CP_CTX_HEAD);
        fa0 = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
        if (f0 != 0u || h0 != 0x20u || fa0 != 0x140u) {
            fail(0x86u, f0);
        }
        err0 = cp_pt_verify(c0, a0, bb);
        if (err0 != 0u) {
            fail(0x87u, err0);
        }
        if (c1[0] != 0xcafef00du || c1[31] != 0xcafef00du) {
            fail(0x88u, c1[0]);
        }
        uart_puts("ring-multi: ctx1 page fault isolated, ctx0 completed\n");

        ev[65] = f1;
        ev[66] = h1;
        ev[67] = f0;
        ev[68] = h0;
        ev[69] = fa0;
        ev[70] = err0;
        ev[71] = c1[0];

        cp_ctx_enable(0u, 0u);
        cp_ctx_enable(1u, 0u);
        cp_ctx_select(0u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;
        cp_ctx_select(1u);
        GPU_REG(R_CP_CTX_TAIL) = 0u;
        GPU_REG(R_CP_CTX_RESET) = 1u;
    }
    uart_puts("CP RING MULTI OK\n");
}
#endif /* SOC_CP_RING_MULTI */
#endif /* SOC_CP_RING */

#if defined(SOC_TRIANGLE) && !defined(SOC_CP_RING)
static u32 wait_gpu_done(u32 limit) {
    u32 status = 0;
    u32 timeout = 0;
    u32 printAt = 0;
    for (;;) {
        status = GPU_REG(R_STATUS);
        if (status & STATUS_DONE) {
            return status;
        }
        if (status & STATUS_FAULT) {
            fail(2u, GPU_REG(R_IRQ_STATUS));
        }
        if (++timeout > limit) {
            fail(3u, status);
        }
        if (++printAt == 100000u) {
            printAt = 0;
            uart_puts("wait status=");
            uart_hex(status);
            uart_puts(" irq=");
            uart_hex(GPU_REG(R_IRQ_STATUS));
            uart_puts("\n");
        }
    }
}
#endif

#ifndef SOC_TRIANGLE
/* ------------------------------------------------------------------ vecadd */
#define GPU_A 0x00010000u
#define GPU_B 0x00010080u
#define GPU_C 0x00011000u
#define GPU_ELEMS 32u

#ifdef SOC_UMA
/* G4.6: general-purpose system-memory (UMA/DRAM) aperture. The CPU and GPU
 * use the same physical addresses; only the kernel code stays in SRAM. */
#define UMA_BASE 0x40000000u
#define UMA_A (UMA_BASE + 0x00000100u)
#define UMA_B (UMA_BASE + 0x00000200u)
#define UMA_C (UMA_BASE + 0x00000400u)
/* One SRAM word and one DRAM word with the same low offset: if the apertures
 * aliased, writing one would change the other. 0x70000 is free SRAM. */
#define UMA_ALIAS_OFF 0x00070000u
/* Firmware-published evidence block read by the testbench through the debug
 * port (SRAM, next to the status/ring evidence words). */
#define UMA_EVIDENCE_ADDR 0x00003400u
#endif

#ifdef SOC_MMU
/* ------------------------------------------------------- Sv39 page tables */
/* Three 4 KiB tables live above the firmware image and GPU buffers. The 1 GiB
 * identity leaf also covers them, so they are reachable after translation is
 * on if the CU ever needed to read them (it does not; the walker is physical). */
#define MMU_ROOT 0x00050000u
#define MMU_L1 0x00051000u
#define MMU_L0 0x00052000u
/* Context B tables for the ASID/context-switch test (MMU v2). */
#define MMU_ROOT_B 0x00053000u
#define MMU_L1_B 0x00054000u
#define MMU_L0_B 0x00055000u

/* Extra physical pages used by the context-switch test. */
#define GPU_A2 0x00012000u
#define GPU_C2 0x00013000u
#define GPU_A3 0x00014000u

/* G4.4c two-warp MMU stage: 64-element A/B/C buffers, disjoint from the
 * 32-element fixtures above so the testbench's final checks stay valid. A and
 * C are reached through their own remapped 4 KiB leaves (l0[4], l0[5]); B is
 * identity-mapped so the stage covers both mapping kinds on both warps. */
#define GPU_A2W 0x00015000u
#define GPU_B2W 0x00015800u
#define GPU_C2W 0x00016000u
#define GPU_VA_A2W 0x40004000u
#define GPU_VA_C2W 0x40005000u
#define GPU_ELEMS2W 64u
/* Firmware-published G4.4c evidence block read by the testbench. */
#define MMU_2W_EVIDENCE_ADDR 0x00003060u
/* G8.3a SoC V2 matrix evidence: observed remap/data/fetch fault words. */
#define MMU_EVIDENCE_ADDR 0x00003080u

/* Remapped instruction-fetch window: VA 0x4000_3000 -> PA GPU_KERNEL_CODE.
 * `root[1] -> l1[0] -> l0[3]` is a second mapping of the same code page, so a
 * kernel launched at this VA must translate fetch before the L1I. */
#define GPU_CODE_VA 0x40003000u

#define PTE_V 0x001u
#define PTE_R 0x002u
#define PTE_W 0x004u
#define PTE_X 0x008u
#define PTE_U 0x010u
#define PTE_A 0x040u
#define PTE_D 0x080u

static void mmu_zero_page(vu32 *p) {
    u32 i;
    /* 512 8-byte PTEs = 4096 bytes = 1024 32-bit words. */
    for (i = 0; i < 1024u; ++i) {
        p[i] = 0u;
    }
}

/* PTEs are 8 bytes little-endian; only the low word is non-zero here. */
static void mmu_set_pte(vu32 *table, u32 index, u32 pte) {
    table[index * 2u] = pte;
    table[index * 2u + 1u] = 0u;
}

/* Build the exact table the TB and tests/soc/test_mmu_layout.py expect:
 *   root[0]  1 GiB identity leaf, VA [0, 1 GiB) -> PA [0, 1 GiB)
 *   root[1]  pointer to the level-1 table for VA [1 GiB, 2 GiB)
 *   l1[0]    pointer to the level-0 table for VA [1 GiB, 1 GiB+2 MiB)
 *   l0[0]    4 KiB leaf VA 0x4000_0000 -> PA 0x0001_0000 (A, read)
 *   l0[1]    4 KiB leaf VA 0x4000_1000 -> PA 0x0001_1000 (C, written)
 *   l0[3]    4 KiB leaf VA 0x4000_3000 -> PA 0x0004_0000 (remapped code)
 *   l0[4]    4 KiB leaf VA 0x4000_4000 -> PA 0x0001_5000 (G4.4c A, 64 words)
 *   l0[5]    4 KiB leaf VA 0x4000_5000 -> PA 0x0001_6000 (G4.4c C, 64 words)
 * A/D are preset because the RTL checks but does not update them. */
static void mmu_build_tables(void) {
    vu32 *root = (vu32 *)MMU_ROOT;
    vu32 *l1 = (vu32 *)MMU_L1;
    vu32 *l0 = (vu32 *)MMU_L0;
    u32 rw = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;
    u32 rx = PTE_V | PTE_R | PTE_X | PTE_A | PTE_D;

    mmu_zero_page(root);
    mmu_zero_page(l1);
    mmu_zero_page(l0);

    mmu_set_pte(root, 0u, (0u << 10) | (rw | PTE_X));
    mmu_set_pte(root, 1u, ((MMU_L1 >> 12) << 10) | PTE_V);
    mmu_set_pte(l1, 0u, ((MMU_L0 >> 12) << 10) | PTE_V);
    mmu_set_pte(l0, 0u, ((GPU_A >> 12) << 10) | rw);
    mmu_set_pte(l0, 1u, ((GPU_C >> 12) << 10) | rw);
    mmu_set_pte(l0, 3u, ((GPU_KERNEL_CODE >> 12) << 10) | rx);
    mmu_set_pte(l0, 4u, ((GPU_A2W >> 12) << 10) | rw);
    mmu_set_pte(l0, 5u, ((GPU_C2W >> 12) << 10) | rw);
}

/* Repoint the remapped code leaf while keeping the other entries intact. The
 * fetch tests below vary X/U/A/V to force each fault class. */
static u32 mmu_fetch_fault_obs[4];
static u32 mmu_fetch_va_obs[4];
static u32 mmu_data_fault_obs;
static u32 mmu_data_va_obs;
static u32 mmu_data_va_hi_obs;
static u32 mmu_data_flush_valid_obs;

static void mmu_set_code_pte(u32 flags) {
    mmu_set_pte((vu32 *)MMU_L0, 3u, ((GPU_KERNEL_CODE >> 12) << 10) | flags);
}

/* Program satp = (MODE=8) << 60 | ASID << 44 | root PPN, enable translation,
 * then optionally flush the per-CU TLB/page-walk cache. All writes happen
 * while the GPU is quiescent. */
static void mmu_set_satp(u32 root, u32 asid, u32 flush) {
    /* satp[63:32]: MODE in [31:28], ASID in [27:12]; root PPN[43:32] is zero
     * for every table in this test. */
    GPU_REG(R_MMU_SATP_HI) = (8u << 28) | ((asid & 0x1ffu) << 12);
    GPU_REG(R_MMU_SATP_LO) = root >> 12;
    GPU_REG(R_MMU_ENABLE) = 1u;
    if (flush != 0u) {
        GPU_REG(R_MMU_FLUSH) = 1u;
    }
}

static void mmu_enable(void) {
    mmu_set_satp(MMU_ROOT, 0u, 1u);
}

/* Build context B: the same identity 1 GiB leaf, but the remapped A/C pages
 * point at different physical pages (A2/C2). */
static void mmu_build_tables_b(void) {
    vu32 *root = (vu32 *)MMU_ROOT_B;
    vu32 *l1 = (vu32 *)MMU_L1_B;
    vu32 *l0 = (vu32 *)MMU_L0_B;
    u32 rw = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;

    mmu_zero_page(root);
    mmu_zero_page(l1);
    mmu_zero_page(l0);

    mmu_set_pte(root, 0u, (0u << 10) | (rw | PTE_X));
    mmu_set_pte(root, 1u, ((MMU_L1_B >> 12) << 10) | PTE_V);
    mmu_set_pte(l1, 0u, ((MMU_L0_B >> 12) << 10) | PTE_V);
    mmu_set_pte(l0, 0u, ((GPU_A2 >> 12) << 10) | rw);
    mmu_set_pte(l0, 1u, ((GPU_C2 >> 12) << 10) | rw);
}

/* Add/remove U on the data leaves the vecadd_mmu kernel touches: the two
 * remapped A/C pages. The identity 1 GiB leaf also maps the B input and the
 * instruction stream, so it gets its own helper: a data-only U test must keep
 * code/B supervisor so the first fault is the intended data access. */
static void mmu_make_user_data(u32 on) {
    u32 u = (on != 0u) ? PTE_U : 0u;
    u32 rw = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D | u;

    mmu_set_pte((vu32 *)MMU_L0, 0u, ((GPU_A >> 12) << 10) | rw);
    mmu_set_pte((vu32 *)MMU_L0, 1u, ((GPU_C >> 12) << 10) | rw);
}

/* Add/remove U on the identity 1 GiB leaf, which covers the code window and
 * the B input. U-mode execution needs this plus mmu_make_user_data(1). */
static void mmu_make_user_code(u32 on) {
    u32 u = (on != 0u) ? PTE_U : 0u;
    u32 rw = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D | u;

    mmu_set_pte((vu32 *)MMU_ROOT, 0u, (0u << 10) | (rw | PTE_X));
}

static void mmu_launch_vecadd_at(u32 code_va, u32 fence) {
    GPU_REG(R_CODE_ADDR) = code_va;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = fence;
    GPU_REG(R_CONTROL) = 0x3u;
}

static void mmu_launch_vecadd(u32 fence) {
    mmu_launch_vecadd_at(GPU_KERNEL_CODE, fence);
}

static u32 mmu_wait_done(u32 limit) {
    u32 i;
    for (i = 0;; ++i) {
        u32 status = GPU_REG(R_STATUS);
        if ((status & (STATUS_DONE | STATUS_FAULT)) != 0u) {
            return status;
        }
        if (i > limit) {
            return 0xffffffffu;
        }
    }
}

static u32 mmu_verify_c_a(vu32 *C) {
    u32 i;
    u32 errors = 0;
    for (i = 0; i < GPU_ELEMS; ++i) {
        if (C[i] != ((i << 2) + 7u)) {
            ++errors;
        }
    }
    return errors;
}

static u32 mmu_verify_c_b(vu32 *C, u32 a_base) {
    u32 i;
    u32 errors = 0;
    for (i = 0; i < GPU_ELEMS; ++i) {
        if (C[i] != (a_base + (i << 1) + 7u)) {
            ++errors;
        }
    }
    return errors;
}

/* G4.4 MMU v2 SoC evidence: ASID isolation with no flush, flush-by-ASID
 * shootdown, and U/S + sstatus.SUM enforcement on real page tables. Runs after
 * the base vecadd and deliberate-page-fault stages. */
static void run_mmu_v2_tests(void) {    vu32 *A2 = (vu32 *)GPU_A2;
    vu32 *A3 = (vu32 *)GPU_A3;
    vu32 *C = (vu32 *)GPU_C;
    vu32 *C2 = (vu32 *)GPU_C2;
    u32 i;
    u32 status;

    mmu_build_tables_b();
    for (i = 0; i < GPU_ELEMS; ++i) {
        A2[i] = 0x100u + i;
        A3[i] = 0x200u + i;
        C2[i] = 0xdeadbeefu;
    }

    /* 1. Warm context A (ASID 0); its TLB entries must survive the switches. */
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    mmu_launch_vecadd(3u);
    status = mmu_wait_done(400000u);
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x49u, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u || mmu_verify_c_a(C) != 0u) {
        fail(0x4au, status);
    }

    /* 2. Switch to ASID 1 / context B without flushing. An ASID-blind TLB
     * would hit context A's entries and leave C2 at its sentinel. */
    mmu_set_satp(MMU_ROOT_B, 1u, 0u);
    mmu_launch_vecadd(4u);
    status = mmu_wait_done(400000u);
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x4bu, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u || mmu_verify_c_b(C2, 0x100u) != 0u) {
        fail(0x4cu, status);
    }

    /* 3. Switch back to ASID 0 without a flush: sentinel C proves the
     * context-A translation is still resident and correct. */
    for (i = 0; i < GPU_ELEMS; ++i) {
        C[i] = 0xdeadbeefu;
    }
    mmu_set_satp(MMU_ROOT, 0u, 0u);
    mmu_launch_vecadd(5u);
    status = mmu_wait_done(400000u);
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x4du, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u || mmu_verify_c_a(C) != 0u) {
        fail(0x4eu, status);
    }

    /* 4. Repoint context B's A page at A3, flush only ASID 1, re-run. A stale
     * ASID-1 entry would still read A2, so the C2 values would differ. */
    mmu_set_pte((vu32 *)MMU_L0_B, 0u,
                ((GPU_A3 >> 12) << 10) |
                    (PTE_V | PTE_R | PTE_W | PTE_A | PTE_D));
    for (i = 0; i < GPU_ELEMS; ++i) {
        C2[i] = 0xdeadbeefu;
    }
    mmu_set_satp(MMU_ROOT_B, 1u, 0u);
    GPU_REG(R_MMU_FLUSH_ASID) = 1u;
    mmu_launch_vecadd(6u);
    status = mmu_wait_done(400000u);
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x4fu, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u || mmu_verify_c_b(C2, 0x200u) != 0u) {
        fail(0x50u, status);
    }

    /* 5. Flush-by-ASID 1 must not have dropped ASID 0: context A still runs
     * through its resident translation. */
    for (i = 0; i < GPU_ELEMS; ++i) {
        C[i] = 0xdeadbeefu;
    }
    mmu_set_satp(MMU_ROOT, 0u, 0u);
    mmu_launch_vecadd(7u);
    status = mmu_wait_done(400000u);
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x51u, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u || mmu_verify_c_a(C) != 0u) {
        fail(0x52u, status);
    }

    /* 6. U/S: mark the three data leaves U, run in user mode (works), then
     * S-mode without SUM (privilege fault, detailed code 8), then with SUM. */
    mmu_make_user_code(1u);
    mmu_make_user_data(1u);
    GPU_REG(R_MMU_PRIV) = 1u; /* U-mode */
    for (i = 0; i < GPU_ELEMS; ++i) {
        C[i] = 0xdeadbeefu;
    }
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    mmu_launch_vecadd(8u);
    status = mmu_wait_done(400000u);
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x53u, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u || mmu_verify_c_a(C) != 0u) {
        fail(0x54u, status);
    }

    GPU_REG(R_MMU_PRIV) = 0u; /* S-mode, SUM=0: the U data leaves now fault */
    /* Keep code/B supervisor so the first fault is the A-page data access. */
    mmu_make_user_code(0u);
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    mmu_launch_vecadd(9u);
    status = mmu_wait_done(400000u);
    if (status == 0xffffffffu) {
        fail(0x55u, status);
    }
    if ((status & STATUS_FAULT) == 0u) {
        fail(0x56u, status);
    }
    if (GPU_REG(R_MMU_FAULT) != 0x03000801u) {
        fail(0x57u, GPU_REG(R_MMU_FAULT));
    }
    if ((GPU_REG(R_MMU_FAULT_ADDR_LO) & 0xfffff000u) != 0x40000000u) {
        fail(0x58u, GPU_REG(R_MMU_FAULT_ADDR_LO));
    }
    GPU_REG(R_MMU_FLUSH) = 1u;

    GPU_REG(R_MMU_PRIV) = 2u; /* S-mode with SUM: U data pages are allowed */
    for (i = 0; i < GPU_ELEMS; ++i) {
        C[i] = 0xdeadbeefu;
    }
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    mmu_launch_vecadd(10u);
    status = mmu_wait_done(400000u);
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x59u, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u || mmu_verify_c_a(C) != 0u) {
        fail(0x5au, status);
    }

    /* Restore the supervisor-only base layout for the TB's PTE-word check. */
    mmu_make_user_code(0u);
    mmu_make_user_data(0u);
    GPU_REG(R_MMU_PRIV) = 0u;
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    uart_puts("MMU CTX OK\n");
}

/* G4.4b instruction-fetch translation. The base vecadd above is the identity
 * launch baseline; here the same code page is reached through a second VA
 * (0x4000_3000) so a fetch path that ignores translation cannot execute. The
 * fault stages vary the code leaf flags and check the packed MMU_FAULT word
 * (bit 17 is the new exec access type). */
static u32 mmu_launch_and_wait(u32 code_va, u32 fence) {
    mmu_launch_vecadd_at(code_va, fence);
    return mmu_wait_done(400000u);
}

static void mmu_expect_fetch_fault(u32 flags, u32 expect, u32 fail_code,
                                   u32 fence, u32 slot) {
    u32 status;
    u32 fault;
    u32 va;

    mmu_set_code_pte(flags);
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    status = mmu_launch_and_wait(GPU_CODE_VA, fence);
    if (status == 0xffffffffu) {
        fail(fail_code, status);
    }
    if ((status & STATUS_FAULT) == 0u) {
        fail(fail_code, status);
    }
    fault = GPU_REG(R_MMU_FAULT);
    va = GPU_REG(R_MMU_FAULT_ADDR_LO);
    if (slot < 4u) {
        mmu_fetch_fault_obs[slot] = fault;
        mmu_fetch_va_obs[slot] = va;
    }
    uart_puts("mmu: ifetch fault=");
    uart_hex(fault);
    uart_puts(" va=");
    uart_hex(va);
    uart_puts("\n");
    if (fault != expect) {
        fail(fail_code, fault);
    }
    if (va != GPU_CODE_VA) {
        fail(fail_code + 1u, va);
    }
    /* G7.6b negative fetch/MMU case: the CU fault record must name the fetch
     * access exactly (PC = faulting VA, lane 0, warp 0, access=3 fetch, code 3)
     * and the CP-facing WgDone record is the same CU record. */
    {
        u32 cu = GPU_REG(R_CU_FAULT);
        if ((cu & 0x1u) == 0u || ((cu >> 16) & 0xffu) != 3u ||
            ((cu >> 1) & 0x3u) != 3u ||
            GPU_REG(R_CU_FAULT_PC) != GPU_CODE_VA ||
            GPU_REG(R_CU_FAULT_ADDR_LO) != GPU_CODE_VA ||
            GPU_REG(R_CU_FAULT_ADDR_HI) != 0u) {
            fail(fail_code, cu);
        }
    }
}

static void run_mmu_ifetch_tests(void) {
    vu32 *C = (vu32 *)GPU_C;
    u32 status;
    u32 i;
    u32 rx = PTE_V | PTE_R | PTE_X | PTE_A | PTE_D;
    u32 rw = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;

    mmu_set_code_pte(rx);
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    for (i = 0; i < GPU_ELEMS; ++i) {
        C[i] = 0xdeadbeefu;
    }
    status = mmu_launch_and_wait(GPU_CODE_VA, 0x20u);
    if (status == 0xffffffffu) {
        fail(0x60u, status);
    }
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x61u, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u || mmu_verify_c_a(C) != 0u) {
        fail(0x62u, status);
    }
    uart_puts("IFETCH OK\n");

    /* X=0 permission, A=0 A/D, V=0 invalid, U code in S-mode privilege. */
    mmu_expect_fetch_fault(rw, 0x03020301u, 0x63u, 0x21u, 0u);
    mmu_expect_fetch_fault(PTE_V | PTE_R | PTE_X | PTE_D, 0x03020701u,
                           0x65u, 0x22u, 1u);
    mmu_expect_fetch_fault(0u, 0x03020201u, 0x67u, 0x23u, 2u);
    mmu_expect_fetch_fault(rx | PTE_U, 0x03020801u, 0x69u, 0x24u, 3u);

    /* Restore the supervisor base layout for the TB's PTE-word check. The
     * flush also clears the sticky MMU_FAULT VALID bit. */
    mmu_set_code_pte(rx);
    GPU_REG(R_MMU_PRIV) = 0u;
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    uart_puts("IFETCH FAULT OK\n");
}

/* G4.4c: two-warp (block=64) validation of fetch and data translation under
 * real LSU/fetch MMU-port contention. Both 32-lane warps execute the same
 * 64-element vecadd, so each warp translates its own instruction fetches and
 * its own remapped A/C loads/stores; the identity-mapped B load covers the
 * non-remapped data path. The firmware checks all 64 physical C words and
 * publishes an evidence word for the testbench. This is the integration-level
 * contention evidence; the MmuArbiterSpec adds the sustained unit-level run. */
static void run_mmu_2warp_tests(void) {
    vu32 *A = (vu32 *)GPU_A2W;
    vu32 *B = (vu32 *)GPU_B2W;
    vu32 *C = (vu32 *)GPU_C2W;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    u32 errors = 0;
    u32 status;
    u32 i;

    for (i = 0; i < VECADD_MMU64_KERNEL_WORDS; ++i) {
        code[i] = vecadd_mmu64_kernel[i];
    }
    for (i = 0; i < GPU_ELEMS2W; ++i) {
        A[i] = (i << 1) + i; /* 3*i */
        B[i] = i + 7u;
        C[i] = 0xdeadbeefu;
    }
    /* The final ifetch stage flushed the TLB and restored the supervisor
     * layout and the remapped code leaf, so only SATP needs re-programming. */
    mmu_set_satp(MMU_ROOT, 0u, 1u);
    GPU_REG(R_CODE_ADDR) = GPU_CODE_VA;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = GPU_ELEMS2W; /* 64 threads = two 32-lane warps */
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = 0x30u;
    GPU_REG(R_CONTROL) = 0x3u;
    uart_puts("mmu: 2-warp launch block=64 through remapped code VA\n");

    status = mmu_wait_done(400000u);
    if (status == 0xffffffffu) {
        fail(0x6au, status);
    }
    if ((status & STATUS_FAULT) != 0u) {
        fail(0x6bu, GPU_REG(R_MMU_FAULT));
    }
    if ((status & STATUS_DONE) == 0u) {
        fail(0x6cu, status);
    }
    if ((GPU_REG(R_FENCE_ACK) & 0x3fu) != 0x30u) {
        fail(0x6du, GPU_REG(R_FENCE_ACK));
    }

    for (i = 0; i < GPU_ELEMS2W; ++i) {
        if (C[i] != ((i << 2) + 7u)) {
            ++errors;
        }
    }
    if (errors != 0u) {
        fail(0x6eu, errors);
    }
    if ((GPU_REG(R_MMU_FAULT) & 1u) != 0u) {
        fail(0x6fu, GPU_REG(R_MMU_FAULT));
    }

    /* Publish what the firmware verified so the testbench can cross-check the
     * 64 output words through the debug port. */
    {
        vu32 *ev = (vu32 *)MMU_2W_EVIDENCE_ADDR;
        ev[0] = 0x47334401u; /* G4.4c evidence magic */
        ev[1] = GPU_ELEMS2W;
        ev[2] = GPU_REG(R_FENCE_ACK);
        ev[3] = status;
    }
    uart_puts("MMU 2WARP OK\n");
}

static void run_vecadd_mmu(void) {
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    u32 errors = 0;
    u32 status = 0;
    u32 fault = 0;
    u32 i;
    u32 printAt = 0;

    for (i = 0; i < VECADD_MMU_KERNEL_WORDS; ++i) {
        code[i] = vecadd_mmu_kernel[i];
    }
    for (i = 0; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i; /* 3*i, physical */
        B[i] = i + 7u;
        C[i] = 0xdeadbeefu;
    }

    mmu_build_tables();
    mmu_enable();
    uart_puts("mmu: satp hi=");
    uart_hex(GPU_REG(R_MMU_SATP_HI));
    uart_puts(" lo=");
    uart_hex(GPU_REG(R_MMU_SATP_LO));
    uart_puts(" enabled\n");

    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = 1u;
    GPU_REG(R_CONTROL) = 0x3u;
    uart_puts("mmu: GPU launched with virtual A/C\n");

    for (i = 0;; ++i) {
        status = GPU_REG(R_STATUS);
        if (status & STATUS_DONE) {
            break;
        }
        if (status & STATUS_FAULT) {
            fault = GPU_REG(R_MMU_FAULT);
            uart_puts("mmu: fault status=");
            uart_hex(fault);
            uart_puts(" va=");
            uart_hex(GPU_REG(R_MMU_FAULT_ADDR_HI));
            uart_puts(":");
            uart_hex(GPU_REG(R_MMU_FAULT_ADDR_LO));
            uart_puts("\n");
            fail(0x40u, fault);
        }
        if (i > 200000u) {
            uart_puts("mmu: poll timeout status=");
            uart_hex(status);
            uart_puts("\n");
            fail(0x41u, status);
        }
        if (++printAt == 5000u) {
            printAt = 0;
            uart_puts("mmu: waiting status=");
            uart_hex(status);
            uart_puts("\n");
        }
    }
    fault = GPU_REG(R_MMU_FAULT);
    uart_puts("mmu: done, fault=");
    uart_hex(fault);
    uart_puts("\n");
    if (fault != 0u) {
        uart_puts("mmu: fault va=");
        uart_hex(GPU_REG(R_MMU_FAULT_ADDR_HI));
        uart_puts(":");
        uart_hex(GPU_REG(R_MMU_FAULT_ADDR_LO));
        uart_puts("\n");
        fail(0x42u, fault);
    }

    for (i = 0; i < GPU_ELEMS; ++i) {
        u32 expected = (i << 2) + 7u; /* 3*i + (i + 7) */
        if (C[i] != expected) {
            ++errors;
        }
    }
    if (errors != 0u) {
        fail(0x43u, errors);
    }
    uart_puts("VECADD OK (mmu)\n");

    /* Deliberate unmapped access: the CU must report ISA fault 3, the MMU
     * detail (invalid PTE = 2) and the faulting VA, then clear on MMU_FLUSH. */
    {
        u32 fstatus;
        u32 fmmu;
        u32 fva;
        u32 j;

        for (j = 0; j < MMU_FAULT_KERNEL_WORDS; ++j) {
            ((vu32 *)GPU_FAULT_CODE)[j] = mmu_fault_kernel[j];
        }
        GPU_REG(R_CODE_ADDR) = GPU_FAULT_CODE;
        GPU_REG(R_CONST_ADDR) = 0u;
        GPU_REG(R_GRID) = 1u;
        GPU_REG(R_BLOCK) = 1u;
        GPU_REG(R_ENTRY) = 0u;
        GPU_REG(R_FENCE_SEQ) = 2u;
        GPU_REG(R_CONTROL) = 0x3u;

        for (j = 0;; ++j) {
            fstatus = GPU_REG(R_STATUS);
            if ((fstatus & (STATUS_DONE | STATUS_FAULT)) != 0u) {
                break;
            }
            if (j > 200000u) {
                fail(0x44u, fstatus);
            }
        }
        fmmu = GPU_REG(R_MMU_FAULT);
        fva = GPU_REG(R_MMU_FAULT_ADDR_LO);
        mmu_data_fault_obs = fmmu;
        mmu_data_va_obs = fva;
        mmu_data_va_hi_obs = GPU_REG(R_MMU_FAULT_ADDR_HI);
        uart_puts("mmu: fault status=");
        uart_hex(fstatus);
        uart_puts(" fault=");
        uart_hex(fmmu);
        uart_puts(" va=");
        uart_hex(GPU_REG(R_MMU_FAULT_ADDR_HI));
        uart_puts(":");
        uart_hex(fva);
        uart_puts("\n");
        if ((fstatus & STATUS_FAULT) == 0u) {
            fail(0x45u, fstatus);
        }
        /* bit31:24 ISA code 3, bit16 write=0, bits15:8 MMU code 2, bit0 valid */
        if (fmmu != 0x03000201u) {
            fail(0x46u, fmmu);
        }
        if (fva != 0x40002000u) {
            fail(0x47u, fva);
        }
        GPU_REG(R_MMU_FLUSH) = 1u;
        /* MMU_FLUSH clears VALID; the latched detail/address stay readable. */
        mmu_data_flush_valid_obs = GPU_REG(R_MMU_FAULT) & 1u;
        if (mmu_data_flush_valid_obs != 0u) {
            fail(0x48u, GPU_REG(R_MMU_FAULT));
        }
        uart_puts("MMU FAULT OK\n");
    }

    run_mmu_v2_tests();
    run_mmu_ifetch_tests();
    run_mmu_2warp_tests();
    {
        vu32 *ev = (vu32 *)MMU_EVIDENCE_ADDR;
        ev[0] = 0x47346d01u;
        ev[1] = mmu_data_fault_obs;
        ev[2] = mmu_data_va_obs;
        ev[3] = mmu_data_va_hi_obs;
        ev[4] = mmu_data_flush_valid_obs;
        ev[5] = mmu_fetch_fault_obs[0];
        ev[6] = mmu_fetch_fault_obs[1];
        ev[7] = mmu_fetch_fault_obs[2];
        ev[8] = mmu_fetch_fault_obs[3];
        ev[9] = mmu_fetch_va_obs[0];
        ev[10] = mmu_fetch_va_obs[1];
        ev[11] = mmu_fetch_va_obs[2];
        ev[12] = mmu_fetch_va_obs[3];
        ev[13] = 4u;
        ev[14] = GPU_ELEMS2W;
        ev[15] = 0xc0deu;
    }
}
#endif /* SOC_MMU */

#ifdef SOC_CP_RING
#define CP_TS 0x00030140u

#ifndef SOC_CP_RING_MULTI
static void cp_dispatch_desc(u32 addr, u32 code, u32 cst, u32 grid,
                             u32 block) {
    vu32 *d = (vu32 *)addr;
    d[0] = code;
    d[1] = 0u; /* code_addr high */
    d[2] = 0x100u; /* code_size (informational) */
    d[3] = 0u; /* entry_pc */
    d[4] = cst;
    d[5] = 0u; /* const_addr high */
    d[6] = 0u; /* const_size */
    d[7] = 0u; /* smem_bytes */
    d[8] = grid;
    d[9] = 1u;
    d[10] = 1u;
    d[11] = block;
    d[12] = 1u;
    d[13] = 1u;
    d[14] = 32u; /* num_gprs */
    d[15] = 0u; /* flags */
}
#endif /* SOC_CP_RING_MULTI */

#ifndef SOC_CP_RING_MULTI
/* Same vecadd workload as the MMIO path, submitted through the command ring:
 * DISPATCH (fence+IRQ) -> TIMESTAMP -> FENCE. */
static void run_vecadd_ring(void) {
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    u32 errors = 0;
    u32 i;

    for (i = 0; i < VECADD_KERNEL_WORDS; ++i) {
        code[i] = vecadd_kernel[i];
    }
    for (i = 0; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i; /* 3*i */
        B[i] = i + 7u;
        C[i] = 0xdeadbeefu;
    }
    *(vu32 *)CP_TS = 0u;
    *((vu32 *)CP_TS + 1) = 0u;
    uart_puts("ring: kernel copied, buffers filled\n");

    cp_dispatch_desc(CP_DESC, GPU_KERNEL_CODE, 0u, 1u, 32u);
    cp_ring_cmd(0x00u, 1u, 3u, 64u, CP_DESC, 0u); /* DISPATCH, fence+irq */
    cp_ring_cmd(0x10u, 7u, 0u, 0u, CP_TS, 0u);    /* TIMESTAMP */
    cp_ring_cmd(0x20u, 5u, 0u, 0u, CP_FENCE, 0u); /* FENCE */

    cp_start(CP_FENCE);
    GPU_REG(R_CP_RING_TAIL) = 0x30u;
    uart_puts("ring: doorbell rung\n");
    cp_wait_fence(CP_FENCE, 0x30u, 4000000u);

    if (*(vu32 *)CP_TS == 0u && *((vu32 *)CP_TS + 1) == 0u) {
        fail(0x25u, 0u);
    }
    for (i = 0; i < GPU_ELEMS; ++i) {
        u32 expected = (i << 2) + 7u; /* 3*i + (i + 7) */
        if (C[i] != expected) {
            ++errors;
        }
    }
    if (errors != 0u) {
        fail(4u, errors);
    }
    uart_puts("VECADD OK (ring)\n");
}
#endif /* SOC_CP_RING_MULTI */
#endif /* SOC_CP_RING */

#ifdef SOC_UMA
/* Program and start one legacy-path vecadd launch. */
static void uma_launch(u32 fence_seq) {
    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = fence_seq;
    /* bit0 start, bit1 IRQ enable; bit2 clears the previous done/fault so the
     * second launch is distinguishable from the first. */
    GPU_REG(R_CONTROL) = 0x7u;
}

static void uma_wait_done(u32 limit) {
    u32 status;
    u32 polls = 0u;
    for (;;) {
        status = GPU_REG(R_STATUS);
        if (status & STATUS_DONE) {
            return;
        }
        if (status & STATUS_FAULT) {
            fail(0x63u, GPU_REG(R_IRQ_STATUS));
        }
        if (++polls > limit) {
            fail(0x64u, status);
        }
    }
}

/* G4.6 UMA increment: a vecadd whose A/B/C buffers live in the DRAM aperture
 * at 0x4000_0000. The CPU initialises them in place, the GPU reads/writes the
 * same physical addresses and the CPU reads the result in place (no copy).
 *
 * Coherence policy at the submission boundary: every CPU store into shared
 * memory is announced on the G4.3 host-write aperture, so the L2 cleans and
 * invalidates the matching line before the store commits to the DRAM model.
 * The CPU has no data cache. GPU completion is released only after the L2
 * flush, so the later CPU reads see the GPU's writes. */
static void run_vecadd_uma(void) {
    vu32 *A = (vu32 *)UMA_A;
    vu32 *B = (vu32 *)UMA_B;
    vu32 *C = (vu32 *)UMA_C;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    vu32 *ev = (vu32 *)UMA_EVIDENCE_ADDR;
    vu32 *sram_alias = (vu32 *)(UMA_ALIAS_OFF);
    vu32 *dram_alias = (vu32 *)(UMA_BASE + UMA_ALIAS_OFF);
    u32 i;
    u32 errors = 0u;

    for (i = 0u; i < VECADD_UMA_KERNEL_WORDS; ++i) {
        code[i] = vecadd_uma_kernel[i];
    }

    /* Negative/aliasing probe: the two apertures are separate arrays. */
    *sram_alias = 0x5a5a5a5au;
    *dram_alias = 0xa5a5a5a5u;
    if (*sram_alias != 0x5a5a5a5au) {
        fail(0x60u, *sram_alias);
    }
    if (*dram_alias != 0xa5a5a5a5u) {
        fail(0x61u, *dram_alias);
    }

    /* The CPU initialises the shared UMA buffers through its own stores. */
    for (i = 0u; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i; /* 3*i */
        B[i] = i + 7u;
        C[i] = 0xdeadbeefu;
    }
    for (i = 0u; i < GPU_ELEMS; ++i) {
        if (A[i] != (i << 1) + i || B[i] != i + 7u) {
            fail(0x62u, i);
        }
    }
    uart_puts("uma: buffers initialised in DRAM\n");

    uma_launch(1u);
    uma_wait_done(200000u);
    uart_puts("uma: GPU done, fence_ack=");
    uart_hex(GPU_REG(R_FENCE_ACK));
    uart_puts("\n");

    /* CPU observes the GPU's writes at the same DRAM addresses, no copy. */
    for (i = 0u; i < GPU_ELEMS; ++i) {
        u32 expected = (i << 2) + 7u;
        if (C[i] != expected) {
            ++errors;
        }
    }
    if (errors != 0u) {
        fail(0x65u, errors);
    }

    ev[0] = 0x554d4101u;
    ev[1] = GPU_ELEMS;
    ev[2] = C[0];
    ev[3] = C[GPU_ELEMS - 1u];
    ev[4] = *sram_alias;
    ev[5] = *dram_alias;

    /* Second submission: the CPU rewrites A in place (the aperture must
     * invalidate the L2 line that the first launch cached), then relaunches
     * and checks that the GPU observed the new data in place. */
    for (i = 0u; i < GPU_ELEMS; ++i) {
        A[i] = ((i << 1) + i) + 100u;
        C[i] = 0xdeadbeefu;
    }
    uma_launch(2u);
    uma_wait_done(200000u);

    errors = 0u;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        u32 expected = (i << 2) + 107u; /* (3*i + 100) + (i + 7) */
        if (C[i] != expected) {
            ++errors;
        }
    }
    if (errors != 0u) {
        fail(0x66u, errors);
    }

    ev[6] = 0x554d4102u;
    ev[7] = A[0];
    ev[8] = C[0];
    ev[9] = C[GPU_ELEMS - 1u];
    uart_puts("UMA OK\n");
}
#endif /* SOC_UMA */

static void run_workload(void) {
#ifdef SOC_UMA
    run_vecadd_uma();
#elif defined(SOC_MMU)
    run_vecadd_mmu();
#elif defined(SOC_CP_RING_MULTI)
    run_ring_multi();
#elif defined(SOC_CP_RING)
    run_vecadd_ring();
#else
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    u32 errors = 0;
    u32 status = 0;
    u32 i;

    for (i = 0; i < VECADD_KERNEL_WORDS; ++i) {
        code[i] = vecadd_kernel[i];
    }
    for (i = 0; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i; /* 3*i */
        B[i] = i + 7u;
        C[i] = 0xdeadbeefu;
    }
    uart_puts("kernel copied, buffers filled\n");

    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = 1u;
    GPU_REG(R_CONTROL) = 0x3u;
    uart_puts("GPU launched\n");

    {
        u32 polls = 0;
        u32 printAt = 0;
        for (;;) {
            status = GPU_REG(R_STATUS);
            if (status & STATUS_DONE) {
                break;
            }
            if (status & STATUS_FAULT) {
                fail(2u, GPU_REG(R_IRQ_STATUS));
            }
            ++polls;
            ++printAt;
            if (printAt == 5000u) {
                printAt = 0;
                uart_puts("poll status=");
                uart_hex(status);
                uart_puts(" irq=");
                uart_hex(GPU_REG(R_IRQ_STATUS));
                uart_puts("\n");
            }
            if (polls > 50000u) {
                uart_puts("poll timeout status=");
                uart_hex(status);
                uart_puts(" irq=");
                uart_hex(GPU_REG(R_IRQ_STATUS));
                uart_puts("\n");
                fail(3u, status);
            }
        }
    }
    uart_puts("GPU done, fence_ack=");
    uart_hex(GPU_REG(R_FENCE_ACK));
    uart_puts("\n");

    for (i = 0; i < GPU_ELEMS; ++i) {
        u32 expected = (i << 2) + 7u; /* 3*i + (i + 7) */
        if (C[i] != expected) {
            ++errors;
        }
    }
    if (errors != 0u) {
        fail(4u, errors);
    }
    uart_puts("VECADD OK\n");
#endif
}
#else
/* ---------------------------------------------------------------- triangle */
#define TRI_VERTEX_IN 0x00010000u
#define TRI_CONST 0x00010100u
#define TRI_VERTEX_OUT 0x00011000u
#define TRI_COUNT 0x00012000u
#define TRI_FRAG 0x00020000u
#define TRI_FB 0x00200000u
#define TRI_VS_CODE 0x00040000u
#define TRI_FS_CODE 0x00040800u

#ifdef SOC_CP_RING
/* The whole VS -> raster -> FS -> ROP pipeline as one DRAW command. The ROP
 * configuration is carried in the DRAW descriptor `flags` word (offset
 * 0x6c): bit0 depth_enable, bit1 depth_write, bits3:2 depth_func,
 * bits5:4 blend_mode, bits9:6 write_mask. This demo is opaque with depth
 * disabled, so only write_mask = 0xF is set. fb_base/depth_base are the
 * color/depth targets. */
static void run_triangle_ring(void) {
    vu32 *vin = (vu32 *)TRI_VERTEX_IN;
    vu32 *cst = (vu32 *)TRI_CONST;
    vu32 *fb = (vu32 *)TRI_FB;
    vu32 *vs = (vu32 *)TRI_VS_CODE;
    vu32 *fs = (vu32 *)TRI_FS_CODE;
    vu32 *d = (vu32 *)CP_DESC;
    u32 i;
    u32 count;
    u32 passed;

    for (i = 0; i < TRIANGLE_VS_KERNEL_WORDS; ++i) {
        vs[i] = triangle_vs_kernel[i];
    }
    for (i = 0; i < TRI_FS_KERNEL_WORDS; ++i) {
        fs[i] = TRI_FS_KERNEL[i];
    }

    vin[0] = 0xbf59999au; /* -0.85 */
    vin[1] = 0xbf59999au;
    vin[2] = 0x000000ffu; /* blue */
    vin[3] = 0x00000000u;
    vin[4] = 0x3f59999au; /* 0.85 */
    vin[5] = 0xbf59999au;
    vin[6] = 0x0000ff00u; /* green */
    vin[7] = 0x00000000u;
    vin[8] = 0x00000000u;
    vin[9] = 0x3f59999au;
    vin[10] = 0x00ff0000u; /* red */
    vin[11] = 0x00000000u;

    cst[0] = 0x3f000000u; /* 0.5 */
    cst[1] = 0xbf000000u; /* -0.5 */
#ifdef SOC_TRIANGLE_SMALL
    cst[2] = 0x42000000u; /* 32.0 viewport scale */
#else
    cst[2] = 0x43000000u; /* 128.0 */
#endif
    cst[3] = 0x47800000u; /* 65536.0 */
    cst[4] = 0x4b7fffffu; /* 16777215.0 */
    cst[5] = 0x3f800000u; /* 1.0 */

    /* DRAW descriptor (128 bytes). */
    d[0] = TRI_VS_CODE;
    d[1] = 0u; /* vs_code_addr high */
    d[2] = TRI_CONST;
    d[3] = 0u; /* vs_const_addr high */
    d[4] = 1u; /* vs_grid x */
    d[5] = 1u;
    d[6] = 1u;
    d[7] = 3u; /* vs_block x: three vertices */
    d[8] = 1u;
    d[9] = 1u;
    d[10] = 3u; /* vertex_count */
    d[11] = 1u; /* tri_count */
    d[12] = TRI_VERTEX_OUT;
    d[13] = 0u;
    d[14] = TRI_FRAG;
    d[15] = 0u;
    d[16] = TRI_FB; /* fb_base -> ROP colorBase */
    d[17] = 0u;
    d[18] = 0u; /* depth_base (unused, depth disabled) */
    d[19] = 0u;
    d[20] = TRI_COUNT;
    d[21] = 0u;
    d[22] = TRI_FS_CODE;
    d[23] = 0u;
    d[24] = 0u; /* fs_const_addr */
    d[25] = 0u;
    d[26] = 0u;                   /* fs_entry_pc */
    d[27] = 0xFu << 6;            /* ROP: write mask 0xF, no depth/blend */
    d[28] = TRI_W;                /* viewport width */
    d[29] = TRI_H;                /* viewport height */
    d[30] = 0u;                   /* reserved */
    d[31] = 0u;

    cp_ring_cmd(0x00u, 2u, 3u, 128u, CP_DESC, 0u); /* DRAW */
    cp_start(CP_FENCE);
    GPU_REG(R_CP_RING_TAIL) = 0x10u;
    uart_puts("ring: DRAW doorbell rung\n");
    cp_wait_fence(CP_FENCE, 0x10u, 20000000u);

    count = *(vu32 *)TRI_COUNT;
    uart_puts("ring: raster fragments=");
    uart_hex(count);
    uart_puts("\n");
    if (count == 0u) {
        fail(0x30u, 0u);
    }
    passed = GPU_REG(R_CP_ROP_PASSED);
    uart_puts("ring: ROP passed=");
    uart_hex(passed);
    uart_puts("\n");
    if (passed != count) {
        fail(0x31u, passed);
    }
    if (fb[(TRI_H / 2u) * TRI_W + TRI_W / 2u] == 0u) {
        fail(0x32u, 0u);
    }
    uart_puts("TRIANGLE OK (ring)\n");
}
#endif /* SOC_CP_RING */

static void run_workload(void) {
#ifdef SOC_CP_RING
    run_triangle_ring();
#else
    vu32 *vin = (vu32 *)TRI_VERTEX_IN;
    vu32 *cst = (vu32 *)TRI_CONST;
    vu32 *fb = (vu32 *)TRI_FB;
    vu32 *vs = (vu32 *)TRI_VS_CODE;
    vu32 *fs = (vu32 *)TRI_FS_CODE;
    u32 i;
    u32 count;
    u32 grid;

    for (i = 0; i < TRIANGLE_VS_KERNEL_WORDS; ++i) {
        vs[i] = triangle_vs_kernel[i];
    }
    for (i = 0; i < TRI_FS_KERNEL_WORDS; ++i) {
        fs[i] = TRI_FS_KERNEL[i];
    }
    /* The SRAM powers up zeroed in the Verilator model; the fragment shader
     * writes every covered pixel, so an explicit 16K-word clear is not needed
     * for the simulation (it dominated the bring-up run time). */
    uart_puts("triangle kernels copied\n");

    /* Three vertices: (ndc x, y), RGBA8 color, z. Bit patterns are written
     * directly to avoid pulling a soft-float library into the firmware. */
    vin[0] = 0xbf59999au; /* -0.85 */
    vin[1] = 0xbf59999au;
    vin[2] = 0x000000ffu; /* blue */
    vin[3] = 0x00000000u; /* z = 0 */
    vin[4] = 0x3f59999au; /* 0.85 */
    vin[5] = 0xbf59999au;
    vin[6] = 0x0000ff00u; /* green */
    vin[7] = 0x00000000u;
    vin[8] = 0x00000000u; /* 0.0 */
    vin[9] = 0x3f59999au;
    vin[10] = 0x00ff0000u; /* red */
    vin[11] = 0x00000000u;

    cst[0] = 0x3f000000u; /* 0.5 */
    cst[1] = 0xbf000000u; /* -0.5 */
#ifdef SOC_TRIANGLE_SMALL
    cst[2] = 0x42000000u; /* 32.0 viewport scale */
#else
    cst[2] = 0x43000000u; /* 128.0 */
#endif
    cst[3] = 0x47800000u; /* 65536.0 */
    cst[4] = 0x4b7fffffu; /* 16777215.0 */
    cst[5] = 0x3f800000u; /* 1.0 */
    uart_puts("triangle inputs ready\n");

    /* Vertex shader: one workgroup of 3 threads. */
    GPU_REG(R_CODE_ADDR) = TRI_VS_CODE;
    GPU_REG(R_CONST_ADDR) = TRI_CONST;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 3u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = 1u;
    GPU_REG(R_CONTROL) = 0x3u;
    uart_puts("VS launched\n");
    (void)wait_gpu_done(2000000u);
    uart_puts("VS done\n");

    /* Hardware rasterizer: one triangle, 128x128 target. */
    GPU_REG(R_RASTER_VBASE) = TRI_VERTEX_OUT;
    GPU_REG(R_RASTER_TRIS) = 1u;
    GPU_REG(R_RASTER_FBASE) = TRI_FRAG;
    GPU_REG(R_RASTER_COUNTADDR) = TRI_COUNT;
    GPU_REG(R_RASTER_WIDTH) = TRI_W;
    GPU_REG(R_RASTER_HEIGHT) = TRI_H;
    GPU_REG(R_RASTER_START) = 1u;

    for (i = 0;; ++i) {
        u32 st = GPU_REG(R_RASTER_STATUS);
        if (st & 0x2u) {
            break;
        }
        if (st & 0x4u) {
            fail(5u, st);
        }
        if (i > 2000000u) {
            fail(6u, st);
        }
    }

    count = GPU_REG(R_RASTER_COUNT);
    uart_puts("raster fragments=");
    uart_hex(count);
    uart_puts("\n");
    if (count == 0u) {
        fail(7u, 0u);
    }

    /* Fragment shader: one thread per covered pixel. */
    grid = (count + 31u) >> 5;
    GPU_REG(R_CODE_ADDR) = TRI_FS_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = grid;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = 2u;
    GPU_REG(R_CONTROL) = 0x3u;
    (void)wait_gpu_done(4000000u);
    uart_puts("FS done, shaded colors in fragment word 6\n");

    /* Fixed-function ROP: copy the shaded fragments into the framebuffer.
     * The single demo triangle is opaque, so depth and blending are disabled
     * (the 128x128 depth buffer is not cleared by this firmware). */
    GPU_REG(R_ROP_FRAG_BASE) = TRI_FRAG;
    GPU_REG(R_ROP_COLOR_BASE) = TRI_FB;
    GPU_REG(R_ROP_DEPTH_BASE) = 0u;
    GPU_REG(R_ROP_FRAG_COUNT) = count;
    GPU_REG(R_ROP_WIDTH) = TRI_W;
    GPU_REG(R_ROP_HEIGHT) = TRI_H;
    GPU_REG(R_ROP_DEPTH_ENABLE) = 0u;
    GPU_REG(R_ROP_DEPTH_WRITE) = 0u;
    GPU_REG(R_ROP_DEPTH_FUNC) = 0u;
    GPU_REG(R_ROP_BLEND_MODE) = 0u;
    GPU_REG(R_ROP_WRITE_MASK) = 0xFu;
    GPU_REG(R_ROP_START) = 1u;
    for (i = 0;; ++i) {
        u32 st = GPU_REG(R_ROP_STATUS);
        if (st & STATUS_DONE) {
            break;
        }
        if (st & STATUS_FAULT) {
            fail(8u, st);
        }
        if (i > 4000000u) {
            fail(8u, st);
        }
    }
    if (GPU_REG(R_ROP_FAULT) != 0u) {
        fail(8u, GPU_REG(R_ROP_FAULT));
    }
    if (GPU_REG(R_ROP_PASSED) != count) {
        fail(8u, GPU_REG(R_ROP_PASSED));
    }
    uart_puts("ROP done, passed=");
    uart_hex(GPU_REG(R_ROP_PASSED));
    uart_puts("\n");

    /* The testbench verifies the full framebuffer through the debug port;
     * the firmware just checks that the triangle reached the centre pixel. */
    if (fb[(TRI_H / 2u) * TRI_W + TRI_W / 2u] == 0u) {
        fail(9u, 0u);
    }
    uart_puts("TRIANGLE OK\n");
#endif
}
#endif

int main(void) {
    u32 magic;
    u32 version;

    uart_puts("Aurora SoC boot: RV32I + GPU\n");

    magic = GPU_REG(R_MAGIC);
    version = GPU_REG(R_VERSION);
    uart_puts("GPU magic=");
    uart_hex(magic);
    uart_puts(" version=");
    uart_hex(version);
    uart_puts("\n");
    if (magic != 0x4155524fu) {
        fail(1u, magic);
    }

    run_workload();

#ifdef SOC_TRIANGLE
    *(vu32 *)STATUS_WORD_ADDR = 0x7A110000u;
    sim_exit(0x7A110000u);
#elif defined(SOC_UMA)
    *(vu32 *)STATUS_WORD_ADDR = 0x554D0000u;
    sim_exit(0x554D0000u);
#else
    *(vu32 *)STATUS_WORD_ADDR = 0x600D0000u;
    sim_exit(0x600D0000u);
#endif
    return 0;
}
