/* SoC V2 matrix row: scripted MCU boot/mailbox fault, timeout and recovery.
 *
 * Before a valid firmware image is loaded, the host firmware provokes:
 *  - a boot trap by enabling the PicoRV32 on an illegal instruction word,
 *  - a bounded mailbox timeout while the MCU is unbooted/reset, then cancels it.
 * It then streams the real GPU MCU firmware, boots it, checks valid PING/
 * HEARTBEAT, invalid-opcode and invalid-argument error replies, a rejected
 * bad-magic boot/update header with persistent fault evidence, a warm MCU reset/
 * reboot, and finally a clean legacy MMIO vecadd rerun.  The testbench preloads
 * the real firmware image and info block; all waits are bounded. */
#include "soc_fw_common.h"
#include "vecadd_kernel.h"

#define R_MCU_CTL 0x02c0u
#define R_MCU_STATUS 0x02c4u
#define R_MCU_HEARTBEAT 0x02c8u
#define R_MCU_MBOX_IN 0x02ccu
#define R_MCU_MBOX_IN_CTL 0x02d0u
#define R_MCU_MBOX_OUT 0x02d4u
#define R_MCU_MBOX_OUT_CTL 0x02d8u
#define R_MCU_IRQ_STATUS 0x02dcu
#define R_MCU_RAM_ADDR 0x02e4u
#define R_MCU_RAM_DATA 0x02e8u
#define R_MCU_RAM_WE 0x02ecu

#define R_A2C_BOOT_UPDATE_REJECTED 0x1830u
#define R_A2C_BOOT_LAST_STATUS 0x1838u
#define R_A2C_BOOT_LAST_VERSION 0x183cu
#define R_A2C_BOOT_LAST_FAULT 0x1840u
#define R_A2C_BOOT_COUNT 0x1844u

#define GPU_A 0x00010000u
#define GPU_B 0x00010080u
#define GPU_C 0x00011000u
#define GPU_KERNEL_CODE 0x00040000u
#define GPU_ELEMS 32u
#define MCU_FW_INFO_ADDR 0x00003040u
#define MCU_FW_PRELOAD_BASE 0x00080000u
#define MCU_FW_INFO_MAGIC 0x4d435531u
#define UPDATE_HDR_ADDR 0x00036000u
#define FAULT_MCU_EVIDENCE_ADDR 0x00003500u

#define MCU_CMD_PING 0x01u
#define MCU_CMD_HEARTBEAT 0x02u
#define MCU_CMD_IOMMU_REG 0x1au
#define MCU_CMD_UPDATE_CHECK 0x1eu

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
            fail(0x30u, (op << 16) | GPU_REG(R_MCU_STATUS));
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
            fail(0x31u, GPU_REG(R_IRQ_STATUS));
        }
        if ((status & STATUS_DONE) != 0u) {
            if (GPU_REG(R_FENCE_ACK) < fence) {
                fail(0x32u, GPU_REG(R_FENCE_ACK));
            }
            return;
        }
    }
    fail(0x33u, status);
}

int main(void) {
    vu32 *ev = (vu32 *)FAULT_MCU_EVIDENCE_ADDR;
    vu32 *info = (vu32 *)MCU_FW_INFO_ADDR;
    vu32 *upd = (vu32 *)UPDATE_HDR_ADDR;
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    u32 i;
    u32 fw_words, fw_bytes, fw_base;
    u32 trap_status, trap_irq, trap_heartbeat;
    u32 reset_status, timeout_status, timeout_out_ctl, timeout_polls;
    u32 cancel_status, boot_status, heartbeat;
    u32 ping_reply, ping_status, ping_error;
    u32 ping2_reply, ping2_status, ping2_error;
    u32 hb_reply, hb_status, hb_error;
    u32 badop_reply, badop_status, badop_error;
    u32 badarg_reply, badarg_status, badarg_error;
    u32 upd_reply, upd_status, upd_error;
    u32 upd_last_status, upd_last_fault, upd_rejected, boot_count_before;
    u32 warm_status, warm_heartbeat, warm_ping, warm_ping_status;
    u32 warm_ping_error, boot_count_after;
    u32 legacy_errors, legacy_fence;

    if (GPU_REG(R_MAGIC) != 0x4155524fu) {
        fail(0x20u, GPU_REG(R_MAGIC));
    }
    uart_puts("fault-mcu: scripted boot/mailbox fault/timeout matrix\n");

    /* ---- 1. boot trap: illegal instruction word at MCU reset vector ------ */
    GPU_REG(R_MCU_CTL) = 2u; /* reset/disable */
    GPU_REG(R_MCU_RAM_ADDR) = 0u;
    GPU_REG(R_MCU_RAM_DATA) = 0xffffffffu;
    GPU_REG(R_MCU_RAM_WE) = 1u;
    GPU_REG(R_MCU_CTL) = 1u; /* enable/boot */
    for (i = 0u; i < 5000u; ++i) {
        trap_status = GPU_REG(R_MCU_STATUS);
        if ((trap_status & 0x4u) != 0u) {
            break;
        }
    }
    if (i >= 5000u || (trap_status & 0x7u) != 0x5u) {
        fail(0x21u, GPU_REG(R_MCU_STATUS));
    }
    trap_irq = GPU_REG(R_MCU_IRQ_STATUS);
    trap_heartbeat = GPU_REG(R_MCU_HEARTBEAT);
    if (trap_irq != 0x4u || trap_heartbeat != 0u) {
        fail(0x22u, trap_irq);
    }
    GPU_REG(R_MCU_CTL) = 2u;
    GPU_REG(R_MCU_CTL) = 4u; /* clear the trap latch while held disabled */
    reset_status = GPU_REG(R_MCU_STATUS);
    if (reset_status != 0u) {
        fail(0x23u, reset_status);
    }

    /* ---- 2. mailbox timeout while MCU is not booted: bounded wait + cancel */
    GPU_REG(R_MCU_MBOX_IN) = 0x55aa1234u;
    GPU_REG(R_MCU_MBOX_IN_CTL) = 1u | (MCU_CMD_PING << 8);
    timeout_polls = 0u;
    timeout_out_ctl = 0u;
    for (i = 0u; i < 512u; ++i) {
        timeout_polls = i + 1u;
        timeout_out_ctl = GPU_REG(R_MCU_MBOX_OUT_CTL);
        if ((timeout_out_ctl & 1u) != 0u) {
            fail(0x24u, i);
        }
    }
    timeout_status = GPU_REG(R_MCU_STATUS);
    if (timeout_status != 0x8u || timeout_out_ctl != 0u ||
        timeout_polls != 512u) {
        fail(0x25u, timeout_status);
    }
    GPU_REG(R_MCU_MBOX_IN_CTL) = 2u; /* cancel pending command */
    cancel_status = GPU_REG(R_MCU_STATUS);
    if (cancel_status != 0u || (GPU_REG(R_MCU_MBOX_OUT_CTL) & 1u) != 0u) {
        fail(0x26u, cancel_status);
    }

    /* ---- 3. stream the real GPU MCU firmware and boot it ----------------- */
    if (info[0] != MCU_FW_INFO_MAGIC || info[1] != MCU_FW_PRELOAD_BASE) {
        fail(0x27u, info[0]);
    }
    fw_base = info[1];
    fw_words = info[2];
    fw_bytes = info[3];
    if (fw_words == 0u || fw_words > 4096u || fw_bytes == 0u ||
        fw_bytes > 16384u || fw_words != ((fw_bytes + 3u) >> 2)) {
        fail(0x28u, fw_words);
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
        boot_status = GPU_REG(R_MCU_STATUS);
        if ((boot_status & 0x4u) != 0u) {
            fail(0x29u, boot_status);
        }
        if ((boot_status & 0x3u) == 0x3u) {
            break;
        }
    }
    if (i >= 2000000u || (boot_status & 0x7u) != 0x3u) {
        fail(0x2au, GPU_REG(R_MCU_STATUS));
    }
    heartbeat = GPU_REG(R_MCU_HEARTBEAT);
    if (heartbeat == 0u) {
        fail(0x2bu, heartbeat);
    }

    /* Valid mailbox round-trips before fault injection. */
    if (mcu_send(MCU_CMD_PING, 0x12345678u, 2000000u, &ping_reply,
                 &ping_status, &ping_error) != 0u ||
        ping_reply != 0x12345678u || ping_status != 0u || ping_error != 0u) {
        fail(0x2cu, ping_reply);
    }
    if (mcu_send(MCU_CMD_HEARTBEAT, 0u, 2000000u, &hb_reply,
                 &hb_status, &hb_error) != 0u ||
        hb_reply == 0u || hb_status != 0u || hb_error != 0u) {
        fail(0x2du, hb_reply);
    }

    /* ---- 4. mailbox error replies: unknown opcode and bad IOMMU arg ----- */
    if (mcu_send(0x07u, 0u, 2000000u, &badop_reply, &badop_status,
                 &badop_error) != 0u ||
        badop_reply != 0xdead0007u || badop_status != 1u ||
        badop_error != 1u) {
        fail(0x2eu, badop_reply);
    }
    if (mcu_send(MCU_CMD_PING, 0x2468ace0u, 2000000u, &ping2_reply,
                 &ping2_status, &ping2_error) != 0u ||
        ping2_reply != 0x2468ace0u || ping2_status != 0u ||
        ping2_error != 0u) {
        fail(0x2fu, ping2_reply);
    }
    if (mcu_send(MCU_CMD_IOMMU_REG, 0xffu, 2000000u, &badarg_reply,
                 &badarg_status, &badarg_error) != 0u ||
        badarg_reply != 0xffffffffu || badarg_status != 1u ||
        badarg_error != 1u) {
        fail(0x34u, badarg_reply);
    }

    /* ---- 5. bad boot/update header: precise persistent fault evidence --- */
    for (i = 0u; i < 16u; ++i) {
        upd[i] = 0u;
    }
    upd[0] = 0u;          /* wrong magic (expected GPUF) */
    upd[1] = 1u;          /* version */
    upd[2] = 0x1000u;     /* length */
    upd[3] = 0u;
    upd[4] = 0u;
    if (mcu_send(MCU_CMD_UPDATE_CHECK, UPDATE_HDR_ADDR, 2000000u,
                 &upd_reply, &upd_status, &upd_error) != 0u ||
        upd_reply != 0x10000174u || upd_status != 1u || upd_error != 1u) {
        fail(0x35u, upd_reply);
    }
    upd_last_status = GPU_REG(R_A2C_BOOT_LAST_STATUS);
    upd_last_fault = GPU_REG(R_A2C_BOOT_LAST_FAULT);
    upd_rejected = GPU_REG(R_A2C_BOOT_UPDATE_REJECTED);
    boot_count_before = GPU_REG(R_A2C_BOOT_COUNT);
    if (upd_last_status != 1u || upd_last_fault != 0x101u ||
        upd_rejected != 1u || boot_count_before != 1u ||
        GPU_REG(R_A2C_BOOT_LAST_VERSION) != 1u) {
        fail(0x36u, upd_last_fault);
    }

    /* ---- 6. warm MCU reset/reboot recovery (firmware stays in SRAM) ----- */
    GPU_REG(R_MCU_CTL) = 2u;
    GPU_REG(R_MCU_CTL) = 1u;
    for (i = 0u; i < 2000000u; ++i) {
        warm_status = GPU_REG(R_MCU_STATUS);
        if ((warm_status & 0x4u) != 0u) {
            fail(0x37u, warm_status);
        }
        if ((warm_status & 0x3u) == 0x3u) {
            break;
        }
    }
    if (i >= 2000000u || (warm_status & 0x7u) != 0x3u) {
        fail(0x38u, GPU_REG(R_MCU_STATUS));
    }
    warm_heartbeat = GPU_REG(R_MCU_HEARTBEAT);
    if (mcu_send(MCU_CMD_PING, 0x13579bdfu, 2000000u, &warm_ping,
                 &warm_ping_status, &warm_ping_error) != 0u ||
        warm_ping != 0x13579bdfu || warm_ping_status != 0u ||
        warm_ping_error != 0u || warm_heartbeat == 0u) {
        fail(0x39u, warm_ping);
    }
    boot_count_after = GPU_REG(R_A2C_BOOT_COUNT);
    if (boot_count_after != 2u) {
        fail(0x3au, boot_count_after);
    }

    /* ---- 7. final clean legacy MMIO vecadd rerun ------------------------ */
    for (i = 0u; i < VECADD_KERNEL_WORDS; ++i) {
        ((vu32 *)GPU_KERNEL_CODE)[i] = vecadd_kernel[i];
    }
    fill_buffers(0u, 7u);
    legacy_launch_and_wait(0x5au, 500000u);
    legacy_errors = 0u;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        if (C[i] != ((i << 2) + 7u) || A[i] != ((i << 1) + i) ||
            B[i] != (i + 7u)) {
            ++legacy_errors;
        }
    }
    if (legacy_errors != 0u) {
        fail(0x3bu, legacy_errors);
    }
    legacy_fence = GPU_REG(R_FENCE_ACK);

    ev[0] = 0x47384203u;
    ev[1] = fw_words;
    ev[2] = trap_status;
    ev[3] = trap_irq;
    ev[4] = trap_heartbeat;
    ev[5] = reset_status;
    ev[6] = timeout_status;
    ev[7] = timeout_out_ctl;
    ev[8] = timeout_polls;
    ev[9] = cancel_status;
    ev[10] = boot_status;
    ev[11] = heartbeat;
    ev[12] = ping_reply;
    ev[13] = ping_status;
    ev[14] = ping_error;
    ev[15] = ping2_reply;
    ev[16] = ping2_status;
    ev[17] = ping2_error;
    ev[18] = hb_reply;
    ev[19] = hb_status;
    ev[20] = hb_error;
    ev[21] = badop_reply;
    ev[22] = badop_status;
    ev[23] = badop_error;
    ev[24] = badarg_reply;
    ev[25] = badarg_status;
    ev[26] = badarg_error;
    ev[27] = upd_reply;
    ev[28] = upd_status;
    ev[29] = upd_error;
    ev[30] = upd_last_status;
    ev[31] = upd_last_fault;
    ev[32] = upd_rejected;
    ev[33] = boot_count_before;
    ev[34] = warm_status;
    ev[35] = warm_ping;
    ev[36] = warm_ping_status;
    ev[37] = warm_ping_error;
    ev[38] = boot_count_after;
    ev[39] = legacy_errors;
    ev[40] = legacy_fence;
    ev[41] = warm_heartbeat;
    ev[42] = 0xc0deu;
    ev[43] = 0u;

    uart_puts("FAULT MCU OK\n");
    sim_exit(0x600D0000u);
    return 0;
}
