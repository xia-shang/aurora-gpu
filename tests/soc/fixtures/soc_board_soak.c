/* SoC board/bounded-soak row: repeated CPU/GPU UMA coherence iterations.
 *
 * Eight deterministic iterations initialise A/B/C in the DRAM aperture from
 * the host CPU, launch the real GPU vecadd kernel over the same physical
 * addresses, wait for completion and verify every output word.  Periodic
 * explicit L2 flush/invalidate cycles force clean refill paths between
 * iterations.  The row is a bounded full-system soak proxy: it does not claim
 * a 24 h hardware/board soak.  All polling is bounded and deterministic. */
#include "soc_fw_common.h"
#include "vecadd_uma_kernel.h"

#define GPU_A 0x40000100u
#define GPU_B 0x40000200u
#define GPU_C 0x40000400u
#define GPU_KERNEL_CODE 0x00040000u
#define GPU_ELEMS 32u
#define SRAM_ALIAS 0x00070000u
#define DRAM_ALIAS 0x40070000u
#define R_L2_CTL 0x1300u
#define R_L2_STATUS 0x1304u
#define SOAK_EVIDENCE_ADDR 0x00003500u
#define SOAK_ITERS 8u

static u32 soak_pattern_a(u32 iter, u32 i) {
    return (i << 1) + i + iter * 11u;
}

static u32 soak_pattern_b(u32 iter, u32 i) {
    return i + iter + 7u;
}

static u32 soak_checksum(void) {
    vu32 *C = (vu32 *)GPU_C;
    u32 acc = 0x12345678u;
    u32 i;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        acc = acc * 131u + C[i] + i;
    }
    return acc;
}

static void soak_l2_flush_invalidate(u32 *flushes) {
    u32 i;
    u32 st;
    GPU_REG(R_L2_CTL) = 3u; /* enable + flush */
    for (i = 0u; i < 200000u; ++i) {
        st = GPU_REG(R_L2_STATUS);
        if ((st & 0x1u) != 0u && (st & 0x2u) == 0u &&
            (st & 0x4u) != 0u) {
            break;
        }
    }
    if (i >= 200000u) {
        fail(0x71u, GPU_REG(R_L2_STATUS));
    }
    GPU_REG(R_L2_CTL) = 5u; /* enable + invalidate */
    for (i = 0u; i < 64u; ++i) {
        (void)GPU_REG(R_L2_STATUS);
    }
    st = GPU_REG(R_L2_STATUS);
    if ((st & 0x1u) == 0u || (st & 0x2u) != 0u) {
        fail(0x72u, st);
    }
    *flushes += 1u;
}

int main(void) {
    vu32 *ev = (vu32 *)SOAK_EVIDENCE_ADDR;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    u32 i, iter;
    u32 errors = 0u;
    u32 flushes = 0u;
    u32 acc = 0u;
    u32 last_fence = 0u;

    if (GPU_REG(R_MAGIC) != 0x4155524fu) {
        fail(0x73u, GPU_REG(R_MAGIC));
    }
    uart_puts("soak-board: bounded CPU/GPU/DRAM coherence iterations\n");
    for (i = 0u; i < VECADD_UMA_KERNEL_WORDS; ++i) {
        code[i] = vecadd_uma_kernel[i];
    }
    *(vu32 *)SRAM_ALIAS = 0x5a5a5a5au;
    *(vu32 *)DRAM_ALIAS = 0xa5a5a5a5u;
    if (*(vu32 *)SRAM_ALIAS != 0x5a5a5a5au ||
        *(vu32 *)DRAM_ALIAS != 0xa5a5a5a5u) {
        fail(0x74u, *(vu32 *)DRAM_ALIAS);
    }

    for (iter = 0u; iter < SOAK_ITERS; ++iter) {
        u32 fence = iter + 1u;
        for (i = 0u; i < GPU_ELEMS; ++i) {
            A[i] = soak_pattern_a(iter, i);
            B[i] = soak_pattern_b(iter, i);
            C[i] = 0xdeadbeefu;
        }
        GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
        GPU_REG(R_CONST_ADDR) = 0u;
        GPU_REG(R_GRID) = 1u;
        GPU_REG(R_BLOCK) = 32u;
        GPU_REG(R_ENTRY) = 0u;
        GPU_REG(R_FENCE_SEQ) = fence;
        GPU_REG(R_CONTROL) = 7u;
        for (u32 poll = 0u; poll < 500000u; ++poll) {
            u32 st = GPU_REG(R_STATUS);
            if ((st & STATUS_FAULT) != 0u) {
                fail(0x75u, (iter << 16) | GPU_REG(R_IRQ_STATUS));
            }
            if ((st & STATUS_DONE) != 0u) {
                break;
            }
            if (poll + 1u == 500000u) {
                fail(0x76u, (iter << 16) | st);
            }
        }
        if (GPU_REG(R_FENCE_ACK) != fence) {
            fail(0x77u, (iter << 16) | GPU_REG(R_FENCE_ACK));
        }
        last_fence = fence;
        for (i = 0u; i < GPU_ELEMS; ++i) {
            u32 expected = (i << 2) + iter * 12u + 7u;
            if (C[i] != expected || A[i] != soak_pattern_a(iter, i) ||
                B[i] != soak_pattern_b(iter, i)) {
                ++errors;
            }
        }
        acc = soak_checksum();
        if ((iter & 3u) == 3u) {
            soak_l2_flush_invalidate(&flushes);
        }
    }
    if (errors != 0u || flushes != 2u) {
        fail(0x78u, (errors << 8) | flushes);
    }

    ev[0] = 0x534f414bu;
    ev[1] = SOAK_ITERS;
    ev[2] = SOAK_ITERS * GPU_ELEMS;
    ev[3] = acc;
    ev[4] = C[0];
    ev[5] = C[GPU_ELEMS - 1u];
    ev[6] = last_fence;
    ev[7] = flushes;
    ev[8] = errors;
    ev[9] = *(vu32 *)SRAM_ALIAS;
    ev[10] = *(vu32 *)DRAM_ALIAS;
    ev[11] = 0u;
    ev[12] = 0u;
    ev[13] = 0u;
    ev[14] = 0u;
    ev[15] = 0xc0deu;

    uart_puts("SOAK BOARD OK\n");
    sim_exit(0x600D0000u);
    return 0;
}
