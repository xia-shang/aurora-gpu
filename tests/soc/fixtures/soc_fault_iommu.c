/* SoC board/fault matrix row: device-IOMMU self-test, host-visible state,
 * clear, warm reset/recovery and legacy rerun through the real GPU MCU.
 *
 * The MCU boots the real firmware image and runs its G4.5 boot self-test:
 * eight directed stages cover identity/remapped read+write, read-only
 * permission fault (code 3), invalid PTE read fault (code 2, all-ones),
 * PASID isolation, missing-PASID context fault (code 9, PASID 7) and
 * flush-by-PASID, reporting the result bitmap through IOMMU_TEST_RESULT.
 * The RV32I host verifies the bitmap `0xff` and IOMMU state through the
 * existing MCU mailbox (IOMMU_REG), reads a mapped identity word through the
 * aperture (MEM_READ), checks the retained post-mortem fault record
 * (code 9/PASID 7/read at IOVA 0x40000000) after IOMMU_CLEAR, rejects a bad
 * IOMMU_REG argument, performs a warm MCU reset/reboot that reruns the
 * self-test, and finishes with a clean legacy MMIO vecadd.  All polling is
 * bounded.  It is not a general hardware IOMMU fault-injection model. */
#include "soc_fw_common.h"
#include "vecadd_kernel.h"

#define R_MCU_CTL 0x02c0u
#define R_MCU_STATUS 0x02c4u
#define R_MCU_HEARTBEAT 0x02c8u
#define R_MCU_MBOX_IN 0x02ccu
#define R_MCU_MBOX_IN_CTL 0x02d0u
#define R_MCU_MBOX_OUT 0x02d4u
#define R_MCU_MBOX_OUT_CTL 0x02d8u
#define R_MCU_RAM_ADDR 0x02e4u
#define R_MCU_RAM_DATA 0x02e8u
#define R_MCU_RAM_WE 0x02ecu

#define GPU_A 0x00010000u
#define GPU_B 0x00010080u
#define GPU_C 0x00011000u
#define GPU_KERNEL_CODE 0x00040000u
#define GPU_ELEMS 32u
#define MCU_FW_INFO_ADDR 0x00003040u
#define MCU_FW_PRELOAD_BASE 0x00080000u
#define MCU_FW_INFO_MAGIC 0x4d435531u
#define FAULT_IOMMU_EVIDENCE_ADDR 0x00003500u
#define IOMMU_PROBE_ADDR 0x00036000u
#define IOMMU_PROBE_VALUE 0x13572468u

#define MCU_CMD_PING 0x01u
#define MCU_CMD_MEM_READ 0x04u
#define MCU_CMD_IOMMU_REG 0x1au
#define MCU_CMD_IOMMU_CLEAR 0x1bu

#define R_IOMMU_CTL 0xa4u
#define R_IOMMU_PASID 0xa8u
#define R_IOMMU_TABLE_BASE_LO 0xacu
#define R_IOMMU_TABLE_SIZE 0xb4u
#define R_IOMMU_STATUS 0xc4u
#define R_IOMMU_FAULT_ADDR_LO 0xc8u
#define R_IOMMU_FAULT_ADDR_HI 0xccu
#define R_IOMMU_TEST_RESULT 0xd4u

#define IOMMU_STATUS_EXPECTED 0x00070983u
#define IOMMU_LAST_FAULT_IOVA 0x40000000u
#define IOMMU_LAST_FAULT_CODE 9u
#define IOMMU_LAST_FAULT_PASID 7u

static u32 mcu_send(u32 op, u32 arg, u32 limit, u32 *reply,
                    u32 *status, u32 *error) {
    u32 i;
    u32 ctl;
    GPU_REG(R_MCU_MBOX_IN) = arg;
    GPU_REG(R_MCU_MBOX_IN_CTL) = 1u | (op << 8);
    for (i = 0u; i < limit; ++i) {
        ctl = GPU_REG(R_MCU_MBOX_OUT_CTL);
        if ((ctl & 1u) != 0u) {
            *reply = GPU_REG(R_MCU_MBOX_OUT);
            *status = (ctl >> 8) & 0xffu;
            *error = (ctl >> 1) & 1u;
            GPU_REG(R_MCU_MBOX_OUT_CTL) = 1u;
            return 0u;
        }
        if ((GPU_REG(R_MCU_STATUS) & 0x4u) != 0u) {
            fail(0x50u, (op << 16) | GPU_REG(R_MCU_STATUS));
        }
    }
    return 1u;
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
            fail(0x51u, GPU_REG(R_IRQ_STATUS));
        }
        if ((status & STATUS_DONE) != 0u) {
            if (GPU_REG(R_FENCE_ACK) < fence) {
                fail(0x52u, GPU_REG(R_FENCE_ACK));
            }
            return;
        }
    }
    fail(0x53u, status);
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

static void boot_firmware(const vu32 *info, u32 *fw_words_out) {
    u32 i;
    u32 fw_words, fw_bytes, fw_base;
    if (info[0] != MCU_FW_INFO_MAGIC || info[1] != MCU_FW_PRELOAD_BASE) {
        fail(0x54u, info[0]);
    }
    fw_base = info[1];
    fw_words = info[2];
    fw_bytes = info[3];
    if (fw_words == 0u || fw_words > 4096u || fw_bytes == 0u ||
        fw_bytes > 16384u || fw_words != ((fw_bytes + 3u) >> 2)) {
        fail(0x55u, fw_words);
    }
    GPU_REG(R_MCU_CTL) = 2u;
    GPU_REG(R_MCU_RAM_ADDR) = 0u;
    {
        const vu32 *src = (const vu32 *)fw_base;
        for (i = 0u; i + 4u <= fw_words; i += 4u) {
            GPU_REG(R_MCU_RAM_DATA) = src[i + 0u];
            GPU_REG(R_MCU_RAM_WE) = 1u;
            GPU_REG(R_MCU_RAM_DATA) = src[i + 1u];
            GPU_REG(R_MCU_RAM_WE) = 1u;
            GPU_REG(R_MCU_RAM_DATA) = src[i + 2u];
            GPU_REG(R_MCU_RAM_WE) = 1u;
            GPU_REG(R_MCU_RAM_DATA) = src[i + 3u];
            GPU_REG(R_MCU_RAM_WE) = 1u;
        }
        for (; i < fw_words; ++i) {
            GPU_REG(R_MCU_RAM_DATA) = src[i];
            GPU_REG(R_MCU_RAM_WE) = 1u;
        }
    }
    GPU_REG(R_MCU_CTL) = 1u;
    for (i = 0u; i < 2000000u; ++i) {
        u32 st = GPU_REG(R_MCU_STATUS);
        if ((st & 0x4u) != 0u) {
            fail(0x56u, st);
        }
        if ((st & 0x3u) == 0x3u) {
            break;
        }
    }
    if (i >= 2000000u) {
        fail(0x57u, GPU_REG(R_MCU_STATUS));
    }
    *fw_words_out = fw_words;
}

int main(void) {
    vu32 *ev = (vu32 *)FAULT_IOMMU_EVIDENCE_ADDR;
    vu32 *info = (vu32 *)MCU_FW_INFO_ADDR;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    u32 i;
    u32 fw_words, boot_status, heartbeat;
    u32 test_result, init_status, ctl, pasid, table_base, table_size;
    u32 mapped_word, mapped_status, clear_reply, clear_status;
    u32 post_status, fault_low, fault_hi, fault_code, fault_pasid;
    u32 fault_write, post_word;
    u32 badarg_reply, badarg_status, badarg_error;
    u32 warm_status, warm_test, warm_ping, warm_ping_status, warm_ping_error;
    u32 legacy_errors, legacy_fence;

    if (GPU_REG(R_MAGIC) != 0x4155524fu) {
        fail(0x58u, GPU_REG(R_MAGIC));
    }
    uart_puts("fault-iommu: MCU self-test, fault record/clear/reset\n");

    for (i = 0u; i < VECADD_KERNEL_WORDS; ++i) {
        code[i] = vecadd_kernel[i];
    }
    *(vu32 *)IOMMU_PROBE_ADDR = IOMMU_PROBE_VALUE;

    boot_firmware(info, &fw_words);
    boot_status = GPU_REG(R_MCU_STATUS) & 0x7u;
    heartbeat = GPU_REG(R_MCU_HEARTBEAT);
    if (mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_TEST_RESULT, 2000000u,
                 &test_result, &badarg_status, &badarg_error) != 0u ||
        test_result != 0xffu) {
        fail(0x59u, test_result);
    }
    (void)mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_STATUS, 2000000u,
                   &init_status, &badarg_status, &badarg_error);
    (void)mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_CTL, 2000000u,
                   &ctl, &badarg_status, &badarg_error);
    (void)mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_PASID, 2000000u,
                   &pasid, &badarg_status, &badarg_error);
    (void)mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_TABLE_BASE_LO, 2000000u,
                   &table_base, &badarg_status, &badarg_error);
    (void)mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_TABLE_SIZE, 2000000u,
                   &table_size, &badarg_status, &badarg_error);
    if (init_status != IOMMU_STATUS_EXPECTED || ctl != 1u || pasid != 0u ||
        table_base != 0x3c00u || table_size != 8u) {
        fail(0x5au, init_status);
    }

    /* Mapped identity read through the MCU aperture (MEM_BASE=0). */
    if (mcu_send(MCU_CMD_MEM_READ, IOMMU_PROBE_ADDR, 2000000u,
                 &mapped_word, &mapped_status, &badarg_error) != 0u ||
        mapped_word != IOMMU_PROBE_VALUE || mapped_status != 0u ||
        badarg_error != 0u) {
        fail(0x5bu, mapped_word);
    }

    /* Retained post-mortem record from the firmware self-test fault stages:
     * code 9 (missing PASID7 context), PASID 7, read, IOVA 0x40000000. */
    fault_code = (init_status >> 8) & 0xffu;
    fault_pasid = (init_status >> 16) & 0x7u;
    fault_write = (init_status >> 3) & 1u;
    (void)mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_FAULT_ADDR_LO, 2000000u,
                   &fault_low, &badarg_status, &badarg_error);
    (void)mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_FAULT_ADDR_HI, 2000000u,
                   &fault_hi, &badarg_status, &badarg_error);
    if ((init_status & 0x4u) != 0u || fault_code != IOMMU_LAST_FAULT_CODE ||
        fault_pasid != IOMMU_LAST_FAULT_PASID || fault_write != 0u ||
        fault_low != IOMMU_LAST_FAULT_IOVA || fault_hi != 0u) {
        fail(0x5cu, fault_low);
    }

    /* Clear the sticky fault; valid clears while post-mortem fields retain. */
    if (mcu_send(MCU_CMD_IOMMU_CLEAR, 0u, 2000000u,
                 &clear_reply, &clear_status, &badarg_error) != 0u ||
        clear_reply != 0u || clear_status != 0u || badarg_error != 0u) {
        fail(0x5du, clear_reply);
    }
    (void)mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_STATUS, 2000000u,
                   &post_status, &badarg_status, &badarg_error);
    (void)mcu_send(MCU_CMD_MEM_READ, IOMMU_PROBE_ADDR, 2000000u,
                   &post_word, &badarg_status, &badarg_error);
    if (post_status != IOMMU_STATUS_EXPECTED ||
        (post_status & 0x4u) != 0u || post_word != IOMMU_PROBE_VALUE ||
        badarg_status != 0u || badarg_error != 0u) {
        fail(0x5eu, post_status);
    }

    /* Out-of-range IOMMU_REG offset is rejected as a mailbox error. */
    if (mcu_send(MCU_CMD_IOMMU_REG, 0xffu, 2000000u,
                 &badarg_reply, &badarg_status, &badarg_error) != 0u ||
        badarg_reply != 0xffffffffu || badarg_status != 1u ||
        badarg_error != 1u) {
        fail(0x5fu, badarg_reply);
    }

    /* Warm MCU reset/reboot reruns firmware and IOMMU self-test. */
    GPU_REG(R_MCU_CTL) = 2u;
    GPU_REG(R_MCU_CTL) = 1u;
    for (i = 0u; i < 2000000u; ++i) {
        warm_status = GPU_REG(R_MCU_STATUS);
        if ((warm_status & 0x4u) != 0u) {
            fail(0x60u, warm_status);
        }
        if ((warm_status & 0x3u) == 0x3u) {
            break;
        }
    }
    if (i >= 2000000u) {
        fail(0x61u, GPU_REG(R_MCU_STATUS));
    }
    if (mcu_send(MCU_CMD_IOMMU_REG, R_IOMMU_TEST_RESULT, 2000000u,
                 &warm_test, &warm_ping_status, &warm_ping_error) != 0u ||
        warm_test != 0xffu) {
        fail(0x62u, warm_test);
    }
    if (mcu_send(MCU_CMD_PING, 0x13579bdfu, 2000000u, &warm_ping,
                 &warm_ping_status, &warm_ping_error) != 0u ||
        warm_ping != 0x13579bdfu || warm_ping_status != 0u ||
        warm_ping_error != 0u) {
        fail(0x63u, warm_ping);
    }

    /* Final clean legacy MMIO vecadd rerun. */
    fill_buffers(2u, 7u);
    legacy_launch_and_wait(0x5au, 500000u);
    legacy_errors = count_c_errors(9u);
    if (legacy_errors != 0u) {
        fail(0x64u, legacy_errors);
    }
    legacy_fence = GPU_REG(R_FENCE_ACK);
    if (legacy_fence != 0x5au) {
        fail(0x65u, legacy_fence);
    }

    ev[0] = 0x47384205u;
    ev[1] = fw_words;
    ev[2] = boot_status;
    ev[3] = heartbeat;
    ev[4] = test_result;
    ev[5] = init_status;
    ev[6] = ctl;
    ev[7] = pasid;
    ev[8] = table_base;
    ev[9] = table_size;
    ev[10] = mapped_word;
    ev[11] = mapped_status;
    ev[12] = clear_reply;
    ev[13] = clear_status;
    ev[14] = post_status;
    ev[15] = fault_low;
    ev[16] = fault_hi;
    ev[17] = fault_code;
    ev[18] = fault_pasid;
    ev[19] = fault_write;
    ev[20] = post_status;
    ev[21] = fault_low;
    ev[22] = badarg_reply;
    ev[23] = badarg_status;
    ev[24] = badarg_error;
    ev[25] = warm_status & 0x7u;
    ev[26] = warm_test;
    ev[27] = warm_ping;
    ev[28] = warm_ping_status;
    ev[29] = warm_ping_error;
    ev[30] = legacy_errors;
    ev[31] = 0xc0deu;

    uart_puts("FAULT IOMMU OK\n");
    sim_exit(0x600D0000u);
    return 0;
}
