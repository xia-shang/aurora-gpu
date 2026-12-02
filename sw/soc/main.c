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
#ifndef SOC_MMU_FETCH
#include "copy64_mmu_kernel.h"
#include "mmu_fault_kernel.h"
#endif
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

/* Sv39 MMU control/status window (docs/mmu-integration.md 3.5). */
#define R_MMU_ENABLE 0x01e0u
#define R_MMU_SATP_LO 0x01e4u
#define R_MMU_SATP_HI 0x01e8u
#define R_MMU_FLUSH 0x01ecu
#define R_MMU_FAULT 0x01f0u
#define R_MMU_FAULT_ADDR_LO 0x01f4u
#define R_MMU_FAULT_ADDR_HI 0x01f8u

#define STATUS_DONE (1u << 1)
#define STATUS_FAULT (1u << 2)

#define GPU_KERNEL_CODE 0x00040000u
#define GPU_FAULT_CODE 0x00041000u
#define STATUS_WORD_ADDR 0x00003000u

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

#ifdef SOC_MMU
/* 64-bit global-memory stage (SOC_MMU, not the fetch-only build). */
#ifndef SOC_MMU_FETCH
#define GPU_A2 0x00013000u
#define GPU_D 0x00014000u
#define GPU_COPY64_CODE 0x00043000u
#endif
/* Non-identity instruction page: the code is copied to the physical
 * GPU_KERNEL_CODE page and fetched through a level-0 leaf at this VA. */
#ifdef SOC_MMU_FETCH
#define MMU_CODE_VA 0x40002000u
#define MMU_BAD_FETCH_VA 0x40004000u
#else
#define MMU_CODE_VA GPU_KERNEL_CODE
#endif

/* ------------------------------------------------------- Sv39 page tables */
/* Three 4 KiB tables live above the firmware image and GPU buffers. The 1 GiB
 * identity leaf also covers them, so they are reachable after translation is
 * on if the CU ever needed to read them (it does not; the walker is physical). */
#define MMU_ROOT 0x00050000u
#define MMU_L1 0x00051000u
#define MMU_L0 0x00052000u

#define PTE_V 0x001u
#define PTE_R 0x002u
#define PTE_W 0x004u
#define PTE_X 0x008u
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
 *   l0[2]    (SOC_MMU_FETCH) 4 KiB leaf VA 0x4000_2000 -> PA 0x0004_0000
 *            with X: the vecadd code is fetched through a non-identity map
 *   l0[5]/[6] (SOC_MMU) 4 KiB leaves VA 0x4000_5000/0x4000_6000 ->
 *            PA A2/D for the 64-bit LDG.64/STG.64 stage
 * A/D are preset because the RTL checks but does not update them. */
static void mmu_build_tables(void) {
    vu32 *root = (vu32 *)MMU_ROOT;
    vu32 *l1 = (vu32 *)MMU_L1;
    vu32 *l0 = (vu32 *)MMU_L0;
    u32 rw = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;

    mmu_zero_page(root);
    mmu_zero_page(l1);
    mmu_zero_page(l0);

    mmu_set_pte(root, 0u, (0u << 10) | (rw | PTE_X));
    mmu_set_pte(root, 1u, ((MMU_L1 >> 12) << 10) | PTE_V);
    mmu_set_pte(l1, 0u, ((MMU_L0 >> 12) << 10) | PTE_V);
    mmu_set_pte(l0, 0u, ((GPU_A >> 12) << 10) | rw);
    mmu_set_pte(l0, 1u, ((GPU_C >> 12) << 10) | rw);
#ifdef SOC_MMU_FETCH
    mmu_set_pte(l0, 2u, ((GPU_KERNEL_CODE >> 12) << 10) | rw | PTE_X);
#else
    mmu_set_pte(l0, 5u, ((GPU_A2 >> 12) << 10) | rw);
    mmu_set_pte(l0, 6u, ((GPU_D >> 12) << 10) | rw);
#endif
}

/* Program satp = (MODE=8) << 60 | root PPN, enable translation, then flush the
 * per-CU TLB/page-walk cache. All writes happen while the GPU is quiescent. */
static void mmu_enable(void) {
    GPU_REG(R_MMU_SATP_HI) = 8u << 28; /* satp[63:32], MODE in [31:28] */
    GPU_REG(R_MMU_SATP_LO) = MMU_ROOT >> 12;
    GPU_REG(R_MMU_ENABLE) = 1u;
    GPU_REG(R_MMU_FLUSH) = 1u;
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

    GPU_REG(R_CODE_ADDR) = MMU_CODE_VA;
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
}

/* Launch `code_addr` with the usual 1-D geometry and wait for the CUs. */
static u32 mmu_launch_and_wait(u32 code_addr, u32 block, u32 seq, u32 timeout_code) {
    u32 status = 0;
    u32 j;

    GPU_REG(R_CODE_ADDR) = code_addr;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = block;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = seq;
    GPU_REG(R_CONTROL) = 0x3u;
    for (j = 0;; ++j) {
        status = GPU_REG(R_STATUS);
        if ((status & (STATUS_DONE | STATUS_FAULT)) != 0u) {
            break;
        }
        if (j > 200000u) {
            fail(timeout_code, status);
        }
    }
    return status;
}

#ifndef SOC_MMU_FETCH
/* 64-bit global memory through translation: LDG.64/STG.64 on remapped pages. */
static void run_copy64_mmu(void) {
    vu32 *A2 = (vu32 *)GPU_A2;
    vu32 *D = (vu32 *)GPU_D;
    vu32 *code = (vu32 *)GPU_COPY64_CODE;
    u32 status;
    u32 i;
    u32 errors = 0;

    for (i = 0; i < COPY64_MMU_KERNEL_WORDS; ++i) {
        code[i] = copy64_mmu_kernel[i];
    }
    for (i = 0; i < GPU_ELEMS; ++i) {
        A2[2u * i] = 0x9e3779b9u + i;
        A2[2u * i + 1u] = 0x7f4a7c15u ^ i;
        D[2u * i] = 0u;
        D[2u * i + 1u] = 0u;
    }
    status = mmu_launch_and_wait(GPU_COPY64_CODE, 32u, 2u, 0x49u);
    if ((status & STATUS_FAULT) != 0u) {
        uart_puts("copy64: fault=");
        uart_hex(GPU_REG(R_MMU_FAULT));
        uart_puts("\n");
        fail(0x4au, GPU_REG(R_MMU_FAULT));
    }
    for (i = 0; i < GPU_ELEMS; ++i) {
        if (D[2u * i] != A2[2u * i] || D[2u * i + 1u] != A2[2u * i + 1u]) {
            ++errors;
        }
    }
    if (errors != 0u) {
        fail(0x4bu, errors);
    }
    uart_puts("COPY64 OK (mmu)\n");
}

/* Deliberate unmapped data access: the CU must report ISA fault 3, the MMU
 * detail (invalid PTE = 2) and the faulting VA, then clear on MMU_FLUSH. */
static void run_mmu_fault(void) {
    u32 fstatus;
    u32 fmmu;
    u32 fva;
    u32 j;

    for (j = 0; j < MMU_FAULT_KERNEL_WORDS; ++j) {
        ((vu32 *)GPU_FAULT_CODE)[j] = mmu_fault_kernel[j];
    }
    fstatus = mmu_launch_and_wait(GPU_FAULT_CODE, 1u, 3u, 0x44u);
    fmmu = GPU_REG(R_MMU_FAULT);
    fva = GPU_REG(R_MMU_FAULT_ADDR_LO);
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
    if ((GPU_REG(R_MMU_FAULT) & 1u) != 0u) {
        fail(0x48u, GPU_REG(R_MMU_FAULT));
    }
    uart_puts("MMU FAULT OK\n");
}
#else
/* Instruction-fetch translation: launch a kernel whose code page is mapped at
 * a non-identity VA (0x4000_2000 -> PA 0x4_0000) and then try to fetch from an
 * unmapped VA, which must raise ISA fault 3 with the exec access recorded. */
static void run_fetch_fault(void) {
    u32 fstatus;
    u32 fmmu;
    u32 fva;

    fstatus = mmu_launch_and_wait(MMU_BAD_FETCH_VA, 1u, 2u, 0x4cu);
    fmmu = GPU_REG(R_MMU_FAULT);
    fva = GPU_REG(R_MMU_FAULT_ADDR_LO);
    uart_puts("mmu: fetch fault status=");
    uart_hex(fstatus);
    uart_puts(" fault=");
    uart_hex(fmmu);
    uart_puts(" va=");
    uart_hex(GPU_REG(R_MMU_FAULT_ADDR_HI));
    uart_puts(":");
    uart_hex(fva);
    uart_puts("\n");
    if ((fstatus & STATUS_FAULT) == 0u) {
        fail(0x4du, fstatus);
    }
    /* ISA fault 3, MMU detail invalid PTE 2, exec (write=0), valid. */
    if (fmmu != 0x03000201u) {
        fail(0x4eu, fmmu);
    }
    if (fva != MMU_BAD_FETCH_VA) {
        fail(0x4fu, fva);
    }
    GPU_REG(R_MMU_FLUSH) = 1u;
    if ((GPU_REG(R_MMU_FAULT) & 1u) != 0u) {
        fail(0x50u, GPU_REG(R_MMU_FAULT));
    }
    uart_puts("MMU FETCH FAULT OK\n");
}
#endif /* SOC_MMU_FETCH */
#endif /* SOC_MMU */

#ifdef SOC_CP_RING
#define CP_TS 0x00030140u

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
#endif /* SOC_CP_RING */

static void run_workload(void) {
#ifdef SOC_MMU
    run_vecadd_mmu();
#ifndef SOC_MMU_FETCH
    run_copy64_mmu();
    run_mmu_fault();
#else
    run_fetch_fault();
#endif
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
#else
    *(vu32 *)STATUS_WORD_ADDR = 0x600D0000u;
    sim_exit(0x600D0000u);
#endif
    return 0;
}
