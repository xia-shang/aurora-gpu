/* SoC V2 matrix row: scripted memory/ECC/L2 fault injection and recovery.
 *
 * Every fault below is an explicit firmware script against existing RTL
 * control/status windows: unmapped CPU reads/writes, L2 SECDED single- and
 * double-bit injection, scrub-fault injection, invalid cache-policy control,
 * the coherent host-write aperture after a GPU-cached line, the explicit
 * L2 flush/invalidate path, and a final clean legacy vecadd rerun.  Bounded
 * polls guard every asynchronous scrub/flush operation.  The RV32I SoC has
 * no AXI SLVERR/DECERR or CPU trap channel; unmapped CPU accesses are checked
 * against the documented deterministic return-zero/no-write contract rather
 * than claimed as hardware bus-error injection. */
#include "soc_fw_common.h"
#include "vecadd_kernel.h"

#define R_L2_CTL 0x1300u
#define R_L2_STATUS 0x1304u
#define R_L2_ECC_CORRECTED 0x13ccu
#define R_L2_ECC_UNCORRECTED 0x13d0u
#define R_L2_COH_WRITES 0x13d8u
#define R_L2_COH_HITS 0x13dcu
#define R_L2_COH_WRITEBACKS 0x13e0u
#define R_L2_COH_INVALIDATIONS 0x13e4u
#define R_L2_ECC_CTL 0x13f8u
#define R_L2_ECC_ADDR 0x13fcu
#define R_L2_ECC_FAULT 0x140cu
#define R_L2_POLICY_CTL 0x1980u
#define R_L2_POLICY_STATUS 0x1984u
#define R_L2_POLICY_FAULTS 0x1988u
#define R_L2_POLICY_LAST 0x198cu
#define R_L2_SCRUB_CTL 0x1998u
#define R_L2_SCRUB_STATUS 0x199cu
#define R_L2_SCRUB_SCHEDULED 0x19a0u
#define R_L2_SCRUB_COMPLETED 0x19a4u
#define R_L2_SCRUB_ARRAY_REPAIRS 0x19a8u
#define R_L2_SCRUB_FAULTS 0x19acu

#define GPU_A 0x00010000u
#define GPU_B 0x00010080u
#define GPU_C 0x00011000u
#define GPU_KERNEL_CODE 0x00040000u
#define GPU_ELEMS 32u
#define FAULT_MEM_EVIDENCE_ADDR 0x00003500u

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

static void launch_legacy(u32 fence) {
    u32 i;
    u32 status;
    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = fence;
    GPU_REG(R_CONTROL) = 0x3u;
    for (i = 0u; i < 500000u; ++i) {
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

static void wait_scrub_idle(u32 min_completed, u32 min_repairs) {
    u32 i;
    for (i = 0u; i < 400000u; ++i) {
        if ((GPU_REG(R_L2_SCRUB_STATUS) & 0x2u) == 0u &&
            GPU_REG(R_L2_SCRUB_COMPLETED) >= min_completed &&
            GPU_REG(R_L2_SCRUB_ARRAY_REPAIRS) >= min_repairs) {
            return;
        }
    }
    fail(0x13u, GPU_REG(R_L2_SCRUB_STATUS));
}

int main(void) {
    vu32 *C = (vu32 *)GPU_C;
    vu32 *ev = (vu32 *)FAULT_MEM_EVIDENCE_ADDR;
    u32 i;
    u32 unmapped_before, unmapped_after;
    u32 baseline_errors;
    u32 corr0, unc0, sched0, comp0, repair0, sf0;
    u32 corr1, unc1, sched1, comp1, repair1;
    u32 single_corr_delta, single_unc_delta, single_fault;
    u32 single_scrub_sched_delta, single_scrub_comp_delta;
    u32 single_scrub_repair_delta, single_errors;
    u32 double_corr_delta, double_unc_delta, double_fault;
    u32 double_l2_fault, double_errors, double_scrub_sched_delta;
    u32 double_scrub_comp_delta, double_fault_after_clear;
    u32 double_recover_errors;
    u32 scrubfault_fault_delta, scrubfault_comp_delta;
    u32 scrubfault_repair_delta, scrubfault_status_fault;
    u32 scrubfault_errors, scrubfault_clear_status;
    u32 policy_faults0, policy_fault_status, policy_fault_count;
    u32 policy_last, policy_clear_status, policy_valid_status;
    u32 policy_restore_status;
    u32 coh_w0, coh_h0, coh_i0, coh_w_delta, coh_h_delta, coh_i_delta;
    u32 coh_ok, coh_errors;
    u32 l2_flush_inv_ok, legacy_errors;
    u32 status_snapshot;

    if (GPU_REG(R_MAGIC) != 0x4155524fu) {
        fail(0x20u, GPU_REG(R_MAGIC));
    }
    uart_puts("fault-mem: scripted CPU/L2/ECC/coherence faults\n");

    /* Scripted invalid CPU accesses: the SoC bus returns zero and ignores the
     * write with no hang/fault (there is no CPU bus-error channel). */
    unmapped_before = *(vu32 *)0x60000000u;
    *(vu32 *)0x60000000u = 0xdeadbeefu;
    unmapped_after = *(vu32 *)0x60000000u;
    if (unmapped_before != 0u || unmapped_after != 0u) {
        fail(0x21u, unmapped_after);
    }

    for (i = 0u; i < VECADD_KERNEL_WORDS; ++i) {
        ((vu32 *)GPU_KERNEL_CODE)[i] = vecadd_kernel[i];
    }

    /* Clean baseline primes both A lines into L2. */
    fill_buffers(1u, 7u);
    launch_legacy(1u);
    baseline_errors = count_c_errors(8u);
    if (baseline_errors != 0u) {
        fail(0x22u, baseline_errors);
    }

    /* Single-bit SECDED injection: corrected data + one scrub repair. */
    corr0 = GPU_REG(R_L2_ECC_CORRECTED);
    unc0 = GPU_REG(R_L2_ECC_UNCORRECTED);
    sched0 = GPU_REG(R_L2_SCRUB_SCHEDULED);
    comp0 = GPU_REG(R_L2_SCRUB_COMPLETED);
    repair0 = GPU_REG(R_L2_SCRUB_ARRAY_REPAIRS);
    GPU_REG(R_L2_ECC_ADDR) = GPU_A;
    GPU_REG(R_L2_ECC_CTL) = 1u | (5u << 3); /* arm, single-bit, word0 bit5 */
    launch_legacy(2u);
    GPU_REG(R_L2_ECC_CTL) = 0u;
    single_errors = count_c_errors(8u);
    if (single_errors != 0u) {
        fail(0x23u, single_errors);
    }
    wait_scrub_idle(comp0 + 1u, repair0 + 1u);
    corr1 = GPU_REG(R_L2_ECC_CORRECTED);
    unc1 = GPU_REG(R_L2_ECC_UNCORRECTED);
    sched1 = GPU_REG(R_L2_SCRUB_SCHEDULED);
    comp1 = GPU_REG(R_L2_SCRUB_COMPLETED);
    repair1 = GPU_REG(R_L2_SCRUB_ARRAY_REPAIRS);
    single_corr_delta = corr1 - corr0;
    single_unc_delta = unc1 - unc0;
    single_fault = GPU_REG(R_L2_ECC_FAULT) & 1u;
    single_scrub_sched_delta = sched1 - sched0;
    single_scrub_comp_delta = comp1 - comp0;
    single_scrub_repair_delta = repair1 - repair0;
    if (single_corr_delta != 1u || single_unc_delta != 0u ||
        single_fault != 0u || single_scrub_sched_delta != 1u ||
        single_scrub_comp_delta != 1u || single_scrub_repair_delta != 1u) {
        fail(0x24u, single_corr_delta);
    }

    /* Double-bit SECDED injection: uncorrectable fault, line dropped, zero
     * data fails closed, sticky fault cleared explicitly, next launch refills. */
    corr0 = GPU_REG(R_L2_ECC_CORRECTED);
    unc0 = GPU_REG(R_L2_ECC_UNCORRECTED);
    sched0 = GPU_REG(R_L2_SCRUB_SCHEDULED);
    comp0 = GPU_REG(R_L2_SCRUB_COMPLETED);
    repair0 = GPU_REG(R_L2_SCRUB_ARRAY_REPAIRS);
    GPU_REG(R_L2_ECC_ADDR) = GPU_A;
    GPU_REG(R_L2_ECC_CTL) = 1u | 2u | (13u << 3); /* arm, double, bits 13/14 */
    launch_legacy(3u);
    double_errors = count_c_errors(8u);
    GPU_REG(R_L2_ECC_CTL) = 0u;
    corr1 = GPU_REG(R_L2_ECC_CORRECTED);
    unc1 = GPU_REG(R_L2_ECC_UNCORRECTED);
    sched1 = GPU_REG(R_L2_SCRUB_SCHEDULED);
    comp1 = GPU_REG(R_L2_SCRUB_COMPLETED);
    repair1 = GPU_REG(R_L2_SCRUB_ARRAY_REPAIRS);
    double_corr_delta = corr1 - corr0;
    double_unc_delta = unc1 - unc0;
    double_fault = GPU_REG(R_L2_ECC_FAULT) & 1u;
    double_l2_fault = (GPU_REG(R_L2_STATUS) >> 5) & 1u;
    double_scrub_sched_delta = sched1 - sched0;
    double_scrub_comp_delta = comp1 - comp0;
    if (double_errors != 16u || double_corr_delta != 0u ||
        double_unc_delta != 1u || double_fault != 1u ||
        double_l2_fault != 1u || double_scrub_sched_delta != 0u ||
        double_scrub_comp_delta != 0u) {
        fail(0x25u, double_errors);
    }
    GPU_REG(R_L2_ECC_CTL) = 4u; /* clear sticky ECC fault, disarm */
    double_fault_after_clear = GPU_REG(R_L2_ECC_FAULT) & 1u;
    if (double_fault_after_clear != 0u ||
        ((GPU_REG(R_L2_STATUS) >> 5) & 1u) != 0u) {
        fail(0x26u, double_fault_after_clear);
    }
    GPU_REG(R_L2_ECC_CTL) = 0u;
    launch_legacy(4u);
    double_recover_errors = count_c_errors(8u);
    if (double_recover_errors != 0u) {
        fail(0x27u, double_recover_errors);
    }

    /* Injected scrub failure: corrected read still returns data, raw array is
     * repaired, scrub completion is not claimed, sticky scrub fault latches. */
    sf0 = GPU_REG(R_L2_SCRUB_FAULTS);
    comp0 = GPU_REG(R_L2_SCRUB_COMPLETED);
    repair0 = GPU_REG(R_L2_SCRUB_ARRAY_REPAIRS);
    GPU_REG(R_L2_SCRUB_CTL) = 5u; /* enable + inject failure on next scrub */
    GPU_REG(R_L2_ECC_ADDR) = GPU_B;
    GPU_REG(R_L2_ECC_CTL) = 1u | (7u << 3);
    launch_legacy(5u);
    GPU_REG(R_L2_ECC_CTL) = 0u;
    scrubfault_errors = count_c_errors(8u);
    for (i = 0u; i < 400000u; ++i) {
        if (GPU_REG(R_L2_SCRUB_FAULTS) >= sf0 + 1u &&
            (GPU_REG(R_L2_SCRUB_STATUS) & 0x2u) == 0u) {
            break;
        }
    }
    if (i >= 400000u || scrubfault_errors != 0u) {
        fail(0x28u, GPU_REG(R_L2_SCRUB_STATUS));
    }
    scrubfault_fault_delta = GPU_REG(R_L2_SCRUB_FAULTS) - sf0;
    scrubfault_comp_delta = GPU_REG(R_L2_SCRUB_COMPLETED) - comp0;
    scrubfault_repair_delta = GPU_REG(R_L2_SCRUB_ARRAY_REPAIRS) - repair0;
    status_snapshot = GPU_REG(R_L2_SCRUB_STATUS);
    scrubfault_status_fault = (status_snapshot >> 2) & 1u;
    if (scrubfault_fault_delta != 1u || scrubfault_comp_delta != 0u ||
        scrubfault_repair_delta != 1u || scrubfault_status_fault != 1u) {
        fail(0x29u, status_snapshot);
    }
    GPU_REG(R_L2_SCRUB_CTL) = 3u; /* enable + clear sticky control fault */
    scrubfault_clear_status = GPU_REG(R_L2_SCRUB_STATUS) & 0x7u;
    if (scrubfault_clear_status != 1u) {
        fail(0x2au, scrubfault_clear_status);
    }

    /* Invalid L2 policy encoding is rejected loudly with sticky status/count/
     * last-value evidence; valid policies and clear/recovery work afterward. */
    policy_faults0 = GPU_REG(R_L2_POLICY_FAULTS);
    GPU_REG(R_L2_POLICY_CTL) = 3u;
    policy_fault_status = GPU_REG(R_L2_POLICY_STATUS);
    policy_fault_count = GPU_REG(R_L2_POLICY_FAULTS) - policy_faults0;
    policy_last = GPU_REG(R_L2_POLICY_LAST);
    if (policy_fault_status != 4u || policy_fault_count != 1u ||
        policy_last != 3u) {
        fail(0x2bu, policy_fault_status);
    }
    GPU_REG(R_L2_POLICY_CTL) = 4u;
    policy_clear_status = GPU_REG(R_L2_POLICY_STATUS);
    GPU_REG(R_L2_POLICY_CTL) = 1u;
    policy_valid_status = GPU_REG(R_L2_POLICY_STATUS);
    GPU_REG(R_L2_POLICY_CTL) = 0u;
    policy_restore_status = GPU_REG(R_L2_POLICY_STATUS);
    if (policy_clear_status != 0u || policy_valid_status != 1u ||
        policy_restore_status != 0u) {
        fail(0x2cu, policy_valid_status);
    }

    /* Host coherent write invalidates cached GPU lines: rewrite A in place,
     * relaunch, and require exact new results + coherence counter movement. */
    coh_w0 = GPU_REG(R_L2_COH_WRITES);
    coh_h0 = GPU_REG(R_L2_COH_HITS);
    coh_i0 = GPU_REG(R_L2_COH_INVALIDATIONS);
    {
        vu32 *A = (vu32 *)GPU_A;
        for (i = 0u; i < GPU_ELEMS; ++i) {
            A[i] = (i << 1) + i + 5u;
        }
    }
    launch_legacy(6u);
    coh_errors = count_c_errors(12u);
    coh_w_delta = GPU_REG(R_L2_COH_WRITES) - coh_w0;
    coh_h_delta = GPU_REG(R_L2_COH_HITS) - coh_h0;
    coh_i_delta = GPU_REG(R_L2_COH_INVALIDATIONS) - coh_i0;
    coh_ok = (coh_w_delta != 0u && coh_h_delta != 0u &&
              coh_i_delta != 0u) ? 1u : 0u;
    if (coh_errors != 0u || coh_ok != 1u) {
        fail(0x2du, coh_errors);
    }

    /* Explicit L2 flush then invalidate with bounded status polling. */
    GPU_REG(R_L2_CTL) = 3u; /* enable + flush */
    for (i = 0u; i < 200000u; ++i) {
        u32 st = GPU_REG(R_L2_STATUS);
        if ((st & 0x1u) != 0u && (st & 0x2u) == 0u && (st & 0x4u) != 0u) {
            break;
        }
    }
    if (i >= 200000u) {
        fail(0x2eu, GPU_REG(R_L2_STATUS));
    }
    GPU_REG(R_L2_CTL) = 5u; /* enable + invalidate */
    for (i = 0u; i < 64u; ++i) {
        (void)GPU_REG(R_L2_STATUS);
    }
    status_snapshot = GPU_REG(R_L2_STATUS);
    l2_flush_inv_ok = ((status_snapshot & 0x1u) != 0u &&
                       (status_snapshot & 0x2u) == 0u) ? 1u : 0u;
    if (l2_flush_inv_ok != 1u) {
        fail(0x2fu, status_snapshot);
    }

    /* Final clean legacy rerun after every injected/cleared fault. */
    fill_buffers(7u, 11u);
    launch_legacy(7u);
    legacy_errors = count_c_errors(18u);
    if (legacy_errors != 0u) {
        fail(0x30u, legacy_errors);
    }

    ev[0] = 0x47384201u;
    ev[1] = unmapped_before;
    ev[2] = unmapped_after;
    ev[3] = baseline_errors;
    ev[4] = single_corr_delta;
    ev[5] = single_unc_delta;
    ev[6] = single_fault;
    ev[7] = single_scrub_sched_delta;
    ev[8] = single_scrub_comp_delta;
    ev[9] = single_scrub_repair_delta;
    ev[10] = single_errors;
    ev[11] = double_unc_delta;
    ev[12] = double_corr_delta;
    ev[13] = double_fault;
    ev[14] = double_l2_fault;
    ev[15] = double_errors;
    ev[16] = double_scrub_sched_delta;
    ev[17] = double_scrub_comp_delta;
    ev[18] = double_fault_after_clear;
    ev[19] = double_recover_errors;
    ev[20] = scrubfault_fault_delta;
    ev[21] = scrubfault_comp_delta;
    ev[22] = scrubfault_repair_delta;
    ev[23] = scrubfault_status_fault;
    ev[24] = scrubfault_clear_status;
    ev[25] = scrubfault_errors;
    ev[26] = policy_fault_status;
    ev[27] = policy_fault_count;
    ev[28] = policy_last;
    ev[29] = policy_clear_status;
    ev[30] = policy_valid_status;
    ev[31] = policy_restore_status;
    ev[32] = coh_ok;
    ev[33] = coh_errors;
    ev[34] = l2_flush_inv_ok;
    ev[35] = legacy_errors;
    ev[36] = C[0];
    ev[37] = C[GPU_ELEMS - 1u];
    ev[38] = 0xc0deu;
    ev[39] = (u32)(GPU_REG(R_L2_COH_WRITES) == 0u);

    uart_puts("FAULT MEM L2 OK\n");
    sim_exit(0x600D0000u);
    return 0;
}
