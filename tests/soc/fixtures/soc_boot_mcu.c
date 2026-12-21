/* SoC V2 matrix row: firmware boot, mailbox and CP ownership handoff.
 *
 * The RV32I host firmware (this file) first runs the legacy MMIO vecadd path,
 * then streams the real GPU MCU firmware image from shared SRAM
 * into the MCU's private SRAM via the host BAR0 RAM-load window, boots the
 * MCU, checks fw_ready/heartbeat/mailbox PING+HEARTBEAT, hands CP ownership
 * to the MCU with MCU_CTL.cp_owner, submits a vecadd ring through the MCU
 * mailbox (CTX_CONFIG/DOORBELL/FENCE_WAIT/CP_STATUS/CP_HEAD), hands CP
 * ownership back to the host, and runs the legacy MMIO path again. The
 * testbench preloads the GPU firmware at MCU_FW_PRELOAD_BASE and the info
 * block at MCU_FW_INFO_ADDR; all results are re-checked independently through
 * the debug port. */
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

#define R_CP_RING_HEAD 0x0190u
#define R_CP_FENCE_ACK_LO 0x019cu
#define R_CP_STATUS 0x01b0u
#define R_CP_FAULT 0x01b4u

#define GPU_A 0x00010000u
#define GPU_B 0x00010080u
#define GPU_C 0x00011000u
#define GPU_KERNEL_CODE 0x00040000u
#define GPU_ELEMS 32u

#define CP_RING 0x00030000u
#define CP_DESC 0x00030100u
#define MCU_CTX_DESC 0x00030200u

#define MCU_FW_INFO_ADDR 0x00003040u
#define MCU_FW_PRELOAD_BASE 0x00080000u
#define MCU_FW_INFO_MAGIC 0x4d435531u
#define BOOT_MCU_EVIDENCE_ADDR 0x00003500u

#define MCU_CMD_PING 0x01u
#define MCU_CMD_HEARTBEAT 0x02u
#define MCU_CMD_CTX_CONFIG 0x10u
#define MCU_CMD_DOORBELL 0x11u
#define MCU_CMD_FENCE_WAIT 0x12u
#define MCU_CMD_CP_STATUS 0x13u
#define MCU_CMD_CP_HEAD 0x14u

#define CP_FENCE_MCU 0x21u

static u32 mcu_cmd_count;

static void legacy_launch_and_wait(u32 fence) {
    u32 i;
    u32 status;
    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = fence;
    GPU_REG(R_CONTROL) = 0x7u;
    for (i = 0u; i < 500000u; ++i) {
        status = GPU_REG(R_STATUS);
        if ((status & STATUS_FAULT) != 0u) {
            fail(0x30u, GPU_REG(R_IRQ_STATUS));
        }
        if ((status & STATUS_DONE) != 0u) {
            return;
        }
    }
    fail(0x31u, GPU_REG(R_STATUS));
}

static u32 run_legacy_vecadd(u32 a_off, u32 b_off, u32 fence) {
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    u32 i;
    u32 errors = 0u;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i + a_off;
        B[i] = i + b_off;
        C[i] = 0xdeadbeefu;
    }
    legacy_launch_and_wait(fence);
    for (i = 0u; i < GPU_ELEMS; ++i) {
        u32 expected = (i << 2) + a_off + b_off;
        if (C[i] != expected) {
            ++errors;
        }
    }
    return errors;
}

static u32 mcu_cmd(u32 op, u32 arg, u32 *status, u32 *error) {
    u32 i;
    u32 ctl;
    u32 out;
    GPU_REG(R_MCU_MBOX_IN) = arg;
    GPU_REG(R_MCU_MBOX_IN_CTL) = 1u | (op << 8);
    for (i = 0u; i < 2000000u; ++i) {
        ctl = GPU_REG(R_MCU_MBOX_OUT_CTL);
        if ((ctl & 1u) != 0u) {
            break;
        }
        if ((GPU_REG(R_MCU_STATUS) & 0x4u) != 0u) {
            fail(0x32u, GPU_REG(R_MCU_STATUS));
        }
    }
    if (i >= 2000000u) {
        fail(0x33u, op);
    }
    ctl = GPU_REG(R_MCU_MBOX_OUT_CTL);
    out = GPU_REG(R_MCU_MBOX_OUT);
    if (status != (u32 *)0) {
        *status = (ctl >> 8) & 0xffu;
    }
    if (error != (u32 *)0) {
        *error = (ctl >> 1) & 1u;
    }
    GPU_REG(R_MCU_MBOX_OUT_CTL) = 1u;
    ++mcu_cmd_count;
    return out;
}

static void cp_cmd(u32 off, u32 opcode, u32 flags, u32 size, u32 lo, u32 hi) {
    vu32 *p = (vu32 *)(CP_RING + off);
    p[0] = opcode;
    p[1] = flags | (size << 16);
    p[2] = lo;
    p[3] = hi;
}

static void write_dispatch_desc(u32 addr) {
    vu32 *d = (vu32 *)addr;
    d[0] = GPU_KERNEL_CODE;
    d[1] = 0u;
    d[2] = 0x100u;
    d[3] = 0u;
    d[4] = 0u;
    d[5] = 0u;
    d[6] = 0u;
    d[7] = 0u;
    d[8] = 1u;
    d[9] = 1u;
    d[10] = 1u;
    d[11] = 32u;
    d[12] = 1u;
    d[13] = 1u;
    d[14] = 32u;
    d[15] = 0u;
}

int main(void) {
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    vu32 *info = (vu32 *)MCU_FW_INFO_ADDR;
    vu32 *ev = (vu32 *)BOOT_MCU_EVIDENCE_ADDR;
    vu32 *ctxd = (vu32 *)MCU_CTX_DESC;
    u32 i;
    u32 fw_words;
    u32 fw_bytes;
    u32 fw_base;
    u32 boot_status;
    u32 heartbeat_reg;
    u32 ping_reply, ping_status, ping_error;
    u32 hb_reply, hb_status, hb_error;
    u32 owned_status;
    u32 ctx_reply, ctx_status, ctx_error;
    u32 door_reply, door_status, door_error;
    u32 fence_reply, fence_status, fence_error;
    u32 cp_status, cp_status_reply, cp_status_reply_status, cp_status_reply_error;
    u32 cp_head, cp_head_status, cp_head_error;
    u32 handback_status;
    u32 legacy_pre_errors, ring_c_errors, legacy_post_errors;
    u32 ring_c_first, ring_c_last;

    if (GPU_REG(R_MAGIC) != 0x4155524fu) {
        fail(0x20u, GPU_REG(R_MAGIC));
    }
    uart_puts("boot-mcu: legacy path before MCU boot\n");
    for (i = 0u; i < VECADD_KERNEL_WORDS; ++i) {
        code[i] = vecadd_kernel[i];
    }
    legacy_pre_errors = run_legacy_vecadd(0u, 7u, 1u);
    if (legacy_pre_errors != 0u) {
        fail(0x21u, legacy_pre_errors);
    }
    uart_puts("BOOT-MCU: legacy pre OK\n");

    /* Stream the real GPU MCU firmware image from shared SRAM into MCU SRAM. */
    if (info[0] != MCU_FW_INFO_MAGIC || info[1] != MCU_FW_PRELOAD_BASE) {
        fail(0x22u, info[0]);
    }
    fw_base = info[1];
    fw_words = info[2];
    fw_bytes = info[3];
    if (fw_words == 0u || fw_words > 4096u || fw_bytes == 0u ||
        fw_bytes > 16384u || fw_words != ((fw_bytes + 3u) >> 2)) {
        fail(0x23u, fw_words);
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
            fail(0x24u, boot_status);
        }
        if ((boot_status & 0x3u) == 0x3u) {
            break;
        }
    }
    if (i >= 2000000u) {
        fail(0x25u, GPU_REG(R_MCU_STATUS));
    }
    boot_status = GPU_REG(R_MCU_STATUS);
    if ((boot_status & 0x83u) != 0x03u) {
        fail(0x26u, boot_status);
    }
    heartbeat_reg = GPU_REG(R_MCU_HEARTBEAT);
    if (heartbeat_reg == 0u) {
        fail(0x27u, heartbeat_reg);
    }
    uart_puts("MCU BOOT OK\n");

    /* Mailbox round-trip before handing over CP ownership. */
    ping_reply = mcu_cmd(MCU_CMD_PING, 0x12345678u, &ping_status, &ping_error);
    if (ping_reply != 0x12345678u || ping_status != 0u || ping_error != 0u) {
        fail(0x28u, ping_reply);
    }
    hb_reply = mcu_cmd(MCU_CMD_HEARTBEAT, 0u, &hb_status, &hb_error);
    if (hb_reply == 0u || hb_status != 0u || hb_error != 0u) {
        fail(0x29u, hb_reply);
    }

    /* Hand CP ownership to the MCU and submit a real vecadd ring via the
     * firmware mailbox. The MCU reads descriptors/ring out of shared SRAM. */
    GPU_REG(R_MCU_CTL) = 1u | 8u;
    for (i = 0u; i < 200000u; ++i) {
        owned_status = GPU_REG(R_MCU_STATUS);
        if ((owned_status & 0x80u) != 0u) {
            break;
        }
    }
    if (i >= 200000u || (owned_status & 0x87u) != 0x83u) {
        fail(0x2au, owned_status);
    }

    for (i = 0u; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i + 5u; /* 3*i + 5 */
        B[i] = i + 9u;
        C[i] = 0xdeadbeefu;
    }
    ctxd[0] = CP_RING;
    ctxd[1] = 0x100u;
    ctxd[2] = 0u;
    ctxd[3] = CP_FENCE_MCU;
    ctxd[4] = 0u;
    ctxd[5] = 0u;
    ctxd[6] = 0u;
    write_dispatch_desc(CP_DESC);
    cp_cmd(0x00u, 1u, 0u, 64u, CP_DESC, 0u);
    cp_cmd(0x10u, 5u, 0u, 0u, CP_FENCE_MCU, 0u);

    ctx_reply = mcu_cmd(MCU_CMD_CTX_CONFIG, MCU_CTX_DESC, &ctx_status, &ctx_error);
    if (ctx_reply != 0u || ctx_status != 0u || ctx_error != 0u) {
        fail(0x2bu, ctx_reply);
    }
    door_reply = mcu_cmd(MCU_CMD_DOORBELL, 0x20u, &door_status, &door_error);
    if (door_reply != 0x20u || door_status != 0u || door_error != 0u) {
        fail(0x2cu, door_reply);
    }
    fence_reply = mcu_cmd(MCU_CMD_FENCE_WAIT, CP_FENCE_MCU, &fence_status, &fence_error);
    if (fence_reply != CP_FENCE_MCU || fence_status != 0u || fence_error != 0u) {
        fail(0x2du, fence_reply);
    }
    cp_status_reply = mcu_cmd(MCU_CMD_CP_STATUS, 0u, &cp_status_reply_status,
                              &cp_status_reply_error);
    if (cp_status_reply_status != 0u || cp_status_reply_error != 0u ||
        (cp_status_reply & 0x1ffu) != 0x4u || (cp_status_reply >> 16) != 0x20u) {
        fail(0x2eu, cp_status_reply);
    }
    cp_status = cp_status_reply;
    cp_head = mcu_cmd(MCU_CMD_CP_HEAD, 0u, &cp_head_status, &cp_head_error);
    if (cp_head != 0x20u || cp_head_status != 0u || cp_head_error != 0u) {
        fail(0x2fu, cp_head);
    }
    ring_c_errors = 0u;
    for (i = 0u; i < GPU_ELEMS; ++i) {
        if (C[i] != ((i << 2) + 14u)) {
            ++ring_c_errors;
        }
    }
    if (ring_c_errors != 0u) {
        fail(0x34u, ring_c_errors);
    }
    ring_c_first = C[0];
    ring_c_last = C[GPU_ELEMS - 1u];
    uart_puts("MCU OWNER OK\n");

    /* Hand ownership back to the host and prove the legacy MMIO path still
     * works after MCU firmware boot/ownership. */
    GPU_REG(R_MCU_CTL) = 1u;
    for (i = 0u; i < 200000u; ++i) {
        handback_status = GPU_REG(R_MCU_STATUS);
        if ((handback_status & 0x80u) == 0u) {
            break;
        }
    }
    if (i >= 200000u || (handback_status & 0x83u) != 0x03u) {
        fail(0x35u, handback_status);
    }
    legacy_post_errors = run_legacy_vecadd(40u, 11u, 3u);
    if (legacy_post_errors != 0u) {
        fail(0x36u, legacy_post_errors);
    }
    uart_puts("MCU HANDBACK OK\n");

    ev[0] = MCU_FW_INFO_MAGIC;
    ev[1] = fw_words;
    ev[2] = boot_status;
    ev[3] = heartbeat_reg;
    ev[4] = ping_reply;
    ev[5] = ping_status;
    ev[6] = hb_reply;
    ev[7] = hb_status;
    ev[8] = owned_status;
    ev[9] = ctx_reply;
    ev[10] = ctx_status;
    ev[11] = door_reply;
    ev[12] = door_status;
    ev[13] = fence_reply;
    ev[14] = fence_status;
    ev[15] = cp_status;
    ev[16] = cp_head;
    ev[17] = handback_status;
    ev[18] = legacy_pre_errors;
    ev[19] = ring_c_errors;
    ev[20] = legacy_post_errors;
    ev[21] = ring_c_first;
    ev[22] = ring_c_last;
    ev[23] = 0xc0deu;
    ev[24] = mcu_cmd_count;
    ev[25] = (u32)((vu32 *)GPU_C)[0];
    uart_puts("BOOT MCU OK\n");
    sim_exit(0x4D430000u);
    return 0;
}
