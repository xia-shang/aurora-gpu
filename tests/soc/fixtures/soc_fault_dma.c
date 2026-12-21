/* SoC V2 matrix row: scripted async-DMA descriptor fault, isolation, recovery.
 *
 * Queue 0 (legacy DMA_* window) runs one successful COPY and then a descriptor
 * with a non-zero reserved word: the engine latches the precise 0x57 fault and
 * writes an error completion record without advancing its ring head.  While the
 * fault is latched the independent legacy GPU path still executes a clean
 * vecadd; the descriptor is then repaired, DMA clear-fault resumes at the saved
 * head, and a soft reset + re-init proves full reset/recovery.  Finally the
 * legacy vecadd path is rerun cleanly.  All polling is bounded. */
#include "soc_fw_common.h"
#include "vecadd_kernel.h"

#define DMA_BASE 0x2200u
#define R_DMA_CAP 0x2200u
#define R_DMA_CTL 0x2204u
#define R_DMA_CMD 0x2208u
#define R_DMA_STATUS 0x220cu
#define R_DMA_IRQ_STATUS 0x2210u
#define R_DMA_IRQ_MASK 0x2214u
#define R_DMA_IRQ_CLEAR 0x2218u
#define R_DMA_RING_BASE_LO 0x221cu
#define R_DMA_RING_BASE_HI 0x2220u
#define R_DMA_RING_SIZE 0x2224u
#define R_DMA_RING_TAIL 0x2228u
#define R_DMA_RING_HEAD 0x222cu
#define R_DMA_DOORBELL 0x2230u
#define R_DMA_DOORBELLS 0x2234u
#define R_DMA_REJECTS 0x2238u
#define R_DMA_FENCE_SEQ_LO 0x223cu
#define R_DMA_FENCE_SEQ_HI 0x2240u
#define R_DMA_FENCE_ACK_LO 0x2244u
#define R_DMA_FENCE_ACK_HI 0x2248u
#define R_DMA_CQ_BASE_LO 0x224cu
#define R_DMA_CQ_BASE_HI 0x2250u
#define R_DMA_CQ_SIZE 0x2254u
#define R_DMA_CQ_TAIL 0x2258u
#define R_DMA_CQ_COUNT 0x225cu
#define R_DMA_CQ_SEQ 0x2260u
#define R_DMA_CQ_LAST_RECORD 0x2264u
#define R_DMA_CQ_FAULTS 0x2268u
#define R_DMA_COMPLETIONS 0x226cu
#define R_DMA_ABORTS 0x2270u
#define R_DMA_FAULT_COUNT 0x2274u
#define R_DMA_LAST_FAULT 0x2278u
#define R_DMA_LAST_FAULT_ADDR_LO 0x227cu
#define R_DMA_LAST_FAULT_ADDR_HI 0x2280u
#define R_DMA_LAST_DESC_LO 0x2284u
#define R_DMA_LAST_DESC_HI 0x2288u
#define R_DMA_LAST_SRC_LO 0x228cu
#define R_DMA_LAST_SRC_HI 0x2290u
#define R_DMA_LAST_DST_LO 0x2294u
#define R_DMA_LAST_DST_HI 0x2298u
#define R_DMA_LAST_LEN 0x229cu
#define R_DMA_LAST_BYTES 0x22a0u
#define R_DMA_LAST_CYCLES 0x22a4u
#define R_DMA_LAST_OP 0x22a8u
#define R_DMA_BYTES_COPIED 0x22acu
#define R_DMA_BYTES_FILLED 0x22b0u
#define R_DMA_LINE_READS 0x22b4u
#define R_DMA_LINE_WRITES 0x22b8u
#define R_DMA_LIST_CMDS 0x22bcu
#define R_DMA_LIST_ENTRIES 0x22c0u
#define R_DMA_ACTIVE_CYCLES 0x22c4u
#define R_DMA_OVERLAP_COMPUTE_CYCLES 0x22c8u
#define R_DMA_OVERLAP_GRAPHICS_CYCLES 0x22ccu

#define GPU_A 0x00010000u
#define GPU_B 0x00010080u
#define GPU_C 0x00011000u
#define GPU_KERNEL_CODE 0x00040000u
#define GPU_ELEMS 32u
#define DMA_SRC 0x00030000u
#define DMA_DST 0x00031000u
#define DMA_RING 0x00032000u
#define DMA_CQ 0x00033000u
#define DMA_RECOVER2 0x00034000u
#define DMA_RING_POST 0x00035000u
#define DMA_CQ_POST 0x00036000u
#define DMA_RING_SIZE_VAL 0x1000u
#define DMA_CQ_SIZE_VAL 0x1000u
#define DMA_COPY_BYTES 0x80u
#define DMA_POST_BYTES 0x40u
#define FAULT_DMA_EVIDENCE_ADDR 0x00003500u

static void dma_desc(u32 addr, u32 src, u32 dst, u32 len) {
    vu32 *d = (vu32 *)addr;
    d[0] = src;
    d[1] = 0u;
    d[2] = dst;
    d[3] = 0u;
    d[4] = len;
    d[5] = 0u;
    d[6] = 0u; /* COPY */
    d[7] = 0u;
    d[8] = 0u;
    d[9] = 0u;
    d[10] = 0u;
    d[11] = 0u;
    d[12] = 0u;
    d[13] = 0u;
    d[14] = 0u;
    d[15] = 0u;
}

static void fill_buffers(u32 a_base, u32 b_base) {
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    u32 i;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i + a_base;
        B[i] = i + b_base;
        C[i] = 0xdeadbeefu;
    }
}

static u32 count_c_errors(u32 sum_offset) {
    vu32 *C = (vu32 *)GPU_C;
    u32 i;
    u32 errors = 0u;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        if (C[i] != ((i << 2) + sum_offset)) {
            ++errors;
        }
    }
    return errors;
}

static void legacy_launch_and_wait(u32 fence, u32 limit) {
    u32 i;
    u32 status;
    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = fence;
    GPU_REG(R_CONTROL) = 0x3u;
    for (i = 0u; i < limit; ++i) {
        status = GPU_REG(R_STATUS);
        if ((status & STATUS_FAULT) != 0u) {
            fail(0x10u, GPU_REG(R_IRQ_STATUS));
        }
        if ((status & STATUS_DONE) != 0u) {
            if (GPU_REG(R_FENCE_ACK) < fence) {
                fail(0x11u, GPU_REG(R_FENCE_ACK));
            }
            return;
        }
    }
    fail(0x12u, status);
}

static u32 pattern_u32(u32 byte_off) {
    u32 v = 0u;
    u32 b;
    for (b = 0u; b < 4u; ++b) {
        u32 idx = byte_off + b;
        v |= ((idx * 13u + 7u) & 0xffu) << (8u * b);
    }
    return v;
}

static u32 check_pattern_words(u32 dst, u32 byte_off, u32 words) {
    vu32 *d = (vu32 *)dst;
    u32 i;
    u32 errors = 0u;
    for (i = 0u; i < words; ++i) {
        if (d[i] != pattern_u32(byte_off + i * 4u)) {
            ++errors;
        }
    }
    return errors;
}

int main(void) {
    vu32 *ev = (vu32 *)FAULT_DMA_EVIDENCE_ADDR;
    u32 i;
    u32 cap;
    u32 fault_status, fault_count, last_fault, last_lo, last_hi, last_desc;
    u32 last_op, head_at_fault, comp_at_fault, cq_count_at_fault;
    u32 cq_seq_at_fault, iso_errors, fault_after_iso, head_after_iso;
    u32 rec_comp, rec_head, rec_cq_count, rec_cq_seq, rec_fault;
    u32 rec_last_bytes, rec_last_op;
    u32 reset_ctl, reset_status, reset_ring_base, reset_ring_size;
    u32 reset_cq_base, reset_cq_size, reset_cq_seq, reset_fault_count;
    u32 reset_completions;
    u32 post_comp, post_head, post_cq_count, post_cq_seq, post_fault_count;
    u32 post_fault, post_copy_errors, legacy_errors;

    if (GPU_REG(R_MAGIC) != 0x4155524fu) {
        fail(0x20u, GPU_REG(R_MAGIC));
    }
    uart_puts("fault-dma: scripted async-DMA fault/isolation/reset\n");

    for (i = 0u; i < VECADD_KERNEL_WORDS; ++i) {
        ((vu32 *)GPU_KERNEL_CODE)[i] = vecadd_kernel[i];
    }
    {
        vu32 *src = (vu32 *)DMA_SRC;
        vu32 *dst = (vu32 *)DMA_DST;
        vu32 *r2 = (vu32 *)DMA_RECOVER2;
        for (i = 0u; i < 64u; ++i) {
            src[i] = pattern_u32(i * 4u);
        }
        for (i = 0u; i < 128u; ++i) {
            dst[i] = 0xaaaaaaaau;
        }
        for (i = 0u; i < 32u; ++i) {
            r2[i] = 0x55555555u;
        }
    }

    cap = GPU_REG(R_DMA_CAP);
    if (cap != 0x40104001u) {
        fail(0x21u, cap);
    }

    GPU_REG(R_DMA_RING_BASE_LO) = DMA_RING;
    GPU_REG(R_DMA_RING_BASE_HI) = 0u;
    GPU_REG(R_DMA_RING_SIZE) = DMA_RING_SIZE_VAL;
    GPU_REG(R_DMA_CQ_BASE_LO) = DMA_CQ;
    GPU_REG(R_DMA_CQ_BASE_HI) = 0u;
    GPU_REG(R_DMA_CQ_SIZE) = DMA_CQ_SIZE_VAL;
    GPU_REG(R_DMA_FENCE_SEQ_LO) = 2u;
    GPU_REG(R_DMA_FENCE_SEQ_HI) = 0u;
    GPU_REG(R_DMA_IRQ_MASK) = 0xfu;
    GPU_REG(R_DMA_CTL) = 1u;

    dma_desc(DMA_RING + 0u, DMA_SRC, DMA_DST, DMA_COPY_BYTES);
    dma_desc(DMA_RING + 64u, DMA_SRC + DMA_COPY_BYTES,
             DMA_DST + DMA_COPY_BYTES, DMA_COPY_BYTES);
    ((vu32 *)(DMA_RING + 64u))[8] = 1u; /* reserved word -> 0x57 fault */
    GPU_REG(R_DMA_DOORBELL) = 128u;

    for (i = 0u; i < 400000u; ++i) {
        if ((GPU_REG(R_DMA_STATUS) & 0x4u) != 0u) {
            break;
        }
    }
    if (i >= 400000u) {
        fail(0x22u, GPU_REG(R_DMA_STATUS));
    }
    fault_status = GPU_REG(R_DMA_STATUS) & 0x7u;
    fault_count = GPU_REG(R_DMA_FAULT_COUNT);
    last_fault = GPU_REG(R_DMA_LAST_FAULT);
    last_lo = GPU_REG(R_DMA_LAST_FAULT_ADDR_LO);
    last_hi = GPU_REG(R_DMA_LAST_FAULT_ADDR_HI);
    last_desc = GPU_REG(R_DMA_LAST_DESC_LO);
    last_op = GPU_REG(R_DMA_LAST_OP);
    head_at_fault = GPU_REG(R_DMA_RING_HEAD);
    comp_at_fault = GPU_REG(R_DMA_COMPLETIONS);
    cq_count_at_fault = GPU_REG(R_DMA_CQ_COUNT);
    cq_seq_at_fault = GPU_REG(R_DMA_CQ_SEQ);
    if (fault_status != 0x5u || fault_count != 1u ||
        last_fault != 0x03000057u || last_hi != 0u ||
        last_desc != (DMA_RING + 64u) || last_op != 0x01005701u ||
        last_lo != (DMA_RING + 64u) ||
        head_at_fault != 64u || comp_at_fault != 1u ||
        cq_count_at_fault != 2u || cq_seq_at_fault != 3u) {
        fail(0x23u, last_fault);
    }

    /* Fault isolation: independent legacy GPU path completes while DMA halts. */
    fill_buffers(6u, 1u);
    legacy_launch_and_wait(0x66u, 500000u);
    iso_errors = count_c_errors(7u);
    fault_after_iso = (GPU_REG(R_DMA_STATUS) & 0x4u) != 0u ? 1u : 0u;
    head_after_iso = GPU_REG(R_DMA_RING_HEAD);
    if (iso_errors != 0u || fault_after_iso != 1u || head_after_iso != 64u) {
        fail(0x24u, iso_errors);
    }

    /* Repair the descriptor, clear the latched fault, retry saved head. */
    ((vu32 *)(DMA_RING + 64u))[8] = 0u;
    GPU_REG(R_DMA_CMD) = 0x8u;
    for (i = 0u; i < 400000u; ++i) {
        if ((GPU_REG(R_DMA_STATUS) & 0x2u) == 0u &&
            (GPU_REG(R_DMA_STATUS) & 0x4u) == 0u &&
            GPU_REG(R_DMA_COMPLETIONS) >= 2u) {
            break;
        }
        if ((GPU_REG(R_DMA_STATUS) & 0x4u) != 0u) {
            fail(0x25u, GPU_REG(R_DMA_LAST_FAULT));
        }
    }
    if (i >= 400000u) {
        fail(0x26u, GPU_REG(R_DMA_STATUS));
    }
    rec_comp = GPU_REG(R_DMA_COMPLETIONS);
    rec_head = GPU_REG(R_DMA_RING_HEAD);
    rec_cq_count = GPU_REG(R_DMA_CQ_COUNT);
    rec_cq_seq = GPU_REG(R_DMA_CQ_SEQ);
    rec_fault = (GPU_REG(R_DMA_STATUS) & 0x4u) != 0u ? 1u : 0u;
    rec_last_bytes = GPU_REG(R_DMA_LAST_BYTES);
    rec_last_op = GPU_REG(R_DMA_LAST_OP);
    if (rec_comp != 2u || rec_head != 128u || rec_cq_count != 3u ||
        rec_cq_seq != 4u || rec_fault != 0u ||
        rec_last_bytes != DMA_COPY_BYTES || rec_last_op != 0u ||
        check_pattern_words(DMA_DST, 0u, 64u) != 0u) {
        fail(0x27u, rec_comp);
    }

    /* Soft reset clears all DMA configuration/counters; full re-init recovery. */
    GPU_REG(R_DMA_CMD) = 0x4u;
    reset_ctl = GPU_REG(R_DMA_CTL);
    reset_status = GPU_REG(R_DMA_STATUS) & 0x7u;
    reset_ring_base = GPU_REG(R_DMA_RING_BASE_LO);
    reset_ring_size = GPU_REG(R_DMA_RING_SIZE);
    reset_cq_base = GPU_REG(R_DMA_CQ_BASE_LO);
    reset_cq_size = GPU_REG(R_DMA_CQ_SIZE);
    reset_cq_seq = GPU_REG(R_DMA_CQ_SEQ);
    reset_fault_count = GPU_REG(R_DMA_FAULT_COUNT);
    reset_completions = GPU_REG(R_DMA_COMPLETIONS);
    if (reset_ctl != 0u || reset_status != 0u || reset_ring_base != 0u ||
        reset_ring_size != 0u || reset_cq_base != 0u ||
        reset_cq_size != 0u || reset_cq_seq != 1u ||
        reset_fault_count != 0u || reset_completions != 0u) {
        fail(0x28u, reset_status);
    }

    GPU_REG(R_DMA_RING_BASE_LO) = DMA_RING_POST;
    GPU_REG(R_DMA_RING_BASE_HI) = 0u;
    GPU_REG(R_DMA_RING_SIZE) = DMA_RING_SIZE_VAL;
    GPU_REG(R_DMA_CQ_BASE_LO) = DMA_CQ_POST;
    GPU_REG(R_DMA_CQ_BASE_HI) = 0u;
    GPU_REG(R_DMA_CQ_SIZE) = DMA_CQ_SIZE_VAL;
    GPU_REG(R_DMA_FENCE_SEQ_LO) = 1u;
    GPU_REG(R_DMA_FENCE_SEQ_HI) = 0u;
    GPU_REG(R_DMA_IRQ_MASK) = 0xfu;
    GPU_REG(R_DMA_CTL) = 1u;
    dma_desc(DMA_RING_POST, DMA_SRC, DMA_RECOVER2, DMA_POST_BYTES);
    GPU_REG(R_DMA_DOORBELL) = 64u;
    for (i = 0u; i < 400000u; ++i) {
        if (GPU_REG(R_DMA_COMPLETIONS) >= 1u &&
            (GPU_REG(R_DMA_STATUS) & 0x6u) == 0u &&
            GPU_REG(R_DMA_RING_HEAD) == 64u) {
            break;
        }
    }
    if (i >= 400000u) {
        fail(0x29u, GPU_REG(R_DMA_STATUS));
    }
    post_comp = GPU_REG(R_DMA_COMPLETIONS);
    post_head = GPU_REG(R_DMA_RING_HEAD);
    post_cq_count = GPU_REG(R_DMA_CQ_COUNT);
    post_cq_seq = GPU_REG(R_DMA_CQ_SEQ);
    post_fault_count = GPU_REG(R_DMA_FAULT_COUNT);
    post_fault = (GPU_REG(R_DMA_STATUS) & 0x4u) != 0u ? 1u : 0u;
    post_copy_errors = check_pattern_words(DMA_RECOVER2, 0u,
                                           DMA_POST_BYTES / 4u);
    if (post_comp != 1u || post_head != 64u || post_cq_count != 1u ||
        post_cq_seq != 2u || post_fault_count != 0u || post_fault != 0u ||
        post_copy_errors != 0u) {
        fail(0x2au, post_copy_errors);
    }

    /* Final clean legacy rerun after DMA reset/recovery. */
    fill_buffers(8u, 2u);
    legacy_launch_and_wait(0x67u, 500000u);
    legacy_errors = count_c_errors(10u);
    if (legacy_errors != 0u) {
        fail(0x2bu, legacy_errors);
    }

    ev[0] = 0x47384204u;
    ev[1] = cap;
    ev[2] = fault_status;
    ev[3] = fault_count;
    ev[4] = last_fault;
    ev[5] = last_lo;
    ev[6] = last_hi;
    ev[7] = last_desc;
    ev[8] = last_op;
    ev[9] = head_at_fault;
    ev[10] = comp_at_fault;
    ev[11] = cq_count_at_fault;
    ev[12] = cq_seq_at_fault;
    ev[13] = iso_errors;
    ev[14] = fault_after_iso;
    ev[15] = head_after_iso;
    ev[16] = rec_comp;
    ev[17] = rec_head;
    ev[18] = rec_cq_count;
    ev[19] = rec_cq_seq;
    ev[20] = rec_fault;
    ev[21] = rec_last_bytes;
    ev[22] = rec_last_op;
    ev[23] = reset_ctl;
    ev[24] = reset_status;
    ev[25] = reset_ring_base;
    ev[26] = reset_ring_size;
    ev[27] = reset_cq_base;
    ev[28] = reset_cq_size;
    ev[29] = reset_cq_seq;
    ev[30] = reset_fault_count;
    ev[31] = reset_completions;
    ev[32] = post_comp;
    ev[33] = post_head;
    ev[34] = post_cq_count;
    ev[35] = post_cq_seq;
    ev[36] = post_fault_count;
    ev[37] = post_fault;
    ev[38] = legacy_errors;
    ev[39] = 0xc0deu;

    uart_puts("FAULT DMA OK\n");
    sim_exit(0x600D0000u);
    return 0;
}
