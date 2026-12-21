/* SoC V2 matrix row: multi-context CP ring + mid-grid preemption/restore.
 *
 * Two hardware CP contexts run independent compute grids over private SRAM
 * output regions. Context 0 is paused at a workgroup boundary via
 * CP_CTX_PREEMPT, context 1 drains a second grid while context 0 is held,
 * and context 0 resumes from the saved next-workgroup cursor via
 * CP_CTX_RESUME. Both complete output grids are checked word-for-word by the
 * firmware and independently by tests/soc/soc_tb.cpp. */
#include "soc_fw_common.h"
#include "preempt_grid_kernel.h"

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
#define R_CP_CTX_IRQ_STATUS 0x137cu
#define R_CP_CTX_IRQ_MASK 0x1380u
#define R_CP_CTX_FAULT 0x1384u
#define R_CP_CTX_CLEAR_FAULT 0x138cu
#define R_CP_CTX_IRQ_CLEAR 0x1390u
#define R_CP_CTX_RESET 0x1394u
#define R_CP_CTX_PRIORITY 0x1398u
#define R_CP_CTX_PREEMPT 0x139cu
#define R_CP_CTX_COUNT 0x13a8u
#define R_CP_CTX_WATCHDOG 0x13ecu
#define R_CP_CTX_WG_PROGRESS 0x14f8u
#define R_CP_CTX_SAVED_WG 0x14fcu
#define R_CP_CTX_PREEMPT_STATUS 0x1500u
#define R_CP_CTX_PREEMPT_CYCLES 0x1504u
#define R_CP_CTX_RESUME 0x1508u

#define GPU_KERNEL_CODE 0x00040000u
#define RING_A 0x00036000u
#define RING_B 0x00036400u
#define DESC_A 0x00036800u
#define DESC_B 0x00036c00u
#define OUT_A 0x00018000u
#define OUT_B 0x00018800u
#define PREEMPT_EVIDENCE_ADDR 0x00003500u
#define GRID_A 8u
#define GRID_B 6u
#define BLOCK 32u
#define CP_FENCE_A 0xA1u
#define CP_FENCE_B 0xB1u

static void cp_cmd(u32 base, u32 off, u32 opcode, u32 flags, u32 size,
                   u32 lo, u32 hi) {
    vu32 *p = (vu32 *)(base + off);
    p[0] = opcode;
    p[1] = flags | (size << 16);
    p[2] = lo;
    p[3] = hi;
}

static void cp_ctx_select(u32 id) {
    GPU_REG(R_CP_CTX_SEL) = id;
}

static void cp_ctx_config(u32 id, u32 base, u32 seq) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_ENABLE) = 0u;
    GPU_REG(R_CP_CTX_BASE_LO) = base;
    GPU_REG(R_CP_CTX_BASE_HI) = 0u;
    GPU_REG(R_CP_CTX_SIZE) = 0x100u;
    GPU_REG(R_CP_CTX_TAIL) = 0u;
    GPU_REG(R_CP_CTX_FENCE_SEQ_LO) = seq;
    GPU_REG(R_CP_CTX_FENCE_SEQ_HI) = 0u;
    GPU_REG(R_CP_CTX_IRQ_MASK) = 7u;
    GPU_REG(R_CP_CTX_IRQ_CLEAR) = 1u;
    GPU_REG(R_CP_CTX_CLEAR_FAULT) = 1u;
    GPU_REG(R_CP_CTX_RESET) = 1u;
    GPU_REG(R_CP_CTX_PRIORITY) = 0u;
    GPU_REG(R_CP_CTX_PREEMPT) = 0u;
    GPU_REG(R_CP_CTX_WATCHDOG) = 0u;
}

static void cp_ctx_doorbell(u32 id, u32 tail) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_TAIL) = tail;
}

static void cp_ctx_enable(u32 id, u32 en) {
    cp_ctx_select(id);
    GPU_REG(R_CP_CTX_ENABLE) = en;
}

static void cp_dispatch_desc(u32 addr, u32 grid, u32 block, u32 entry) {
    vu32 *d = (vu32 *)addr;
    d[0] = GPU_KERNEL_CODE;
    d[1] = 0u;
    d[2] = 0x400u;
    d[3] = entry;
    d[4] = 0u;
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

static void cp_ctx_wait_fence(u32 id, u32 seq, u32 tail, u32 limit) {
    u32 i;
    for (i = 0; i <= limit; ++i) {
        cp_ctx_select(id);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            fail(0x13u, (id << 16) | GPU_REG(R_CP_CTX_FAULT));
        }
        if ((GPU_REG(R_CP_CTX_IRQ_STATUS) & 0x2u) != 0u) {
            fail(0x14u, id);
        }
        if (GPU_REG(R_CP_CTX_FENCE_ACK_LO) >= seq &&
            GPU_REG(R_CP_CTX_HEAD) == tail) {
            return;
        }
    }
    fail(0x15u, id);
}

static u32 verify_grid(u32 base, u32 grid, u32 mult, u32 add) {
    vu32 *out = (vu32 *)base;
    u32 wg;
    u32 lane;
    u32 errors = 0u;
    for (wg = 0u; wg < grid; ++wg) {
        for (lane = 0u; lane < BLOCK; ++lane) {
            u32 idx = wg * BLOCK + lane;
            u32 expected = wg * mult + idx + add;
            if (out[idx] != expected) {
                ++errors;
            }
        }
    }
    return errors;
}

int main(void) {
    u32 i;
    u32 count = GPU_REG(R_CP_CTX_COUNT);
    u32 head_paused, pause_status, saved_wg, drain;
    u32 saved_after_b, head_after_b, status_after_b;
    u32 ctx1_head, ctx1_fence, ctx1_fault;
    u32 final_head, final_fence, final_status, final_fault;
    u32 a_errors, b_errors;
    vu32 *ev = (vu32 *)PREEMPT_EVIDENCE_ADDR;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;

    if (count != 4u) {
        fail(0x10u, count);
    }
    uart_puts("ring-preempt: copying grid kernel\n");
    for (i = 0u; i < PREEMPT_GRID_KERNEL_WORDS; ++i) {
        code[i] = preempt_grid_kernel[i];
    }

    /* Context 0: DISPATCH grid A (8 WGs) + FENCE, priority 3. */
    cp_ctx_config(0u, RING_A, CP_FENCE_A);
    cp_dispatch_desc(DESC_A, GRID_A, BLOCK, 0u);
    cp_cmd(RING_A, 0x00u, 1u, 0u, 64u, DESC_A, 0u);
    cp_cmd(RING_A, 0x10u, 5u, 0u, 0u, CP_FENCE_A, 0u);
    cp_ctx_select(0u);
    GPU_REG(R_CP_CTX_PRIORITY) = 3u;
    cp_ctx_doorbell(0u, 0x20u);
    cp_ctx_enable(0u, 1u);

    /* Wait until at least one workgroup has launched, then request a
     * workgroup-boundary pause. */
    for (i = 0u; i < 4000000u; ++i) {
        cp_ctx_select(0u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            fail(0x11u, GPU_REG(R_CP_CTX_FAULT));
        }
        if (GPU_REG(R_CP_CTX_WG_PROGRESS) >= 1u) {
            break;
        }
    }
    if (i >= 4000000u) {
        fail(0x12u, GPU_REG(R_CP_CTX_WG_PROGRESS));
    }
    cp_ctx_select(0u);
    GPU_REG(R_CP_CTX_PREEMPT) = 1u;
    for (i = 0u; i < 4000000u; ++i) {
        cp_ctx_select(0u);
        if (GPU_REG(R_CP_CTX_FAULT) != 0u) {
            fail(0x16u, GPU_REG(R_CP_CTX_FAULT));
        }
        if ((GPU_REG(R_CP_CTX_PREEMPT_STATUS) & 0x1u) != 0u) {
            break;
        }
    }
    if (i >= 4000000u) {
        fail(0x17u, GPU_REG(R_CP_CTX_PREEMPT_STATUS));
    }
    cp_ctx_select(0u);
    head_paused = GPU_REG(R_CP_CTX_HEAD);
    pause_status = GPU_REG(R_CP_CTX_PREEMPT_STATUS);
    saved_wg = GPU_REG(R_CP_CTX_SAVED_WG);
    drain = GPU_REG(R_CP_CTX_PREEMPT_CYCLES);
    if (head_paused != 0u || (pause_status & 0x1u) == 0u ||
        (pause_status & 0xcu) != 0u || saved_wg == 0u || saved_wg >= GRID_A ||
        drain == 0u || drain > 1000u) {
        fail(0x18u, saved_wg);
    }
    uart_puts("ring-preempt: ctx0 paused saved_wg=");
    uart_hex(saved_wg);
    uart_puts(" drain=");
    uart_hex(drain);
    uart_puts("\n");

    /* Context 1: DISPATCH grid B (6 WGs) + FENCE while ctx0 is paused. */
    cp_ctx_config(1u, RING_B, CP_FENCE_B);
    cp_dispatch_desc(DESC_B, GRID_B, BLOCK, 0x200u);
    cp_cmd(RING_B, 0x00u, 1u, 0u, 64u, DESC_B, 0u);
    cp_cmd(RING_B, 0x10u, 5u, 0u, 0u, CP_FENCE_B, 0u);
    cp_ctx_select(1u);
    GPU_REG(R_CP_CTX_PRIORITY) = 0u;
    cp_ctx_doorbell(1u, 0x20u);
    cp_ctx_enable(1u, 1u);
    cp_ctx_wait_fence(1u, CP_FENCE_B, 0x20u, 4000000u);

    cp_ctx_select(1u);
    ctx1_head = GPU_REG(R_CP_CTX_HEAD);
    ctx1_fence = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
    ctx1_fault = GPU_REG(R_CP_CTX_FAULT);
    if (ctx1_head != 0x20u || ctx1_fence != CP_FENCE_B || ctx1_fault != 0u) {
        fail(0x19u, ctx1_fault);
    }
    b_errors = verify_grid(OUT_B, GRID_B, 53u, 7u);
    if (b_errors != 0u) {
        fail(0x1au, b_errors);
    }

    /* Context 0 must still be paused at the same saved cursor/head. */
    cp_ctx_select(0u);
    saved_after_b = GPU_REG(R_CP_CTX_SAVED_WG);
    head_after_b = GPU_REG(R_CP_CTX_HEAD);
    status_after_b = GPU_REG(R_CP_CTX_PREEMPT_STATUS);
    if (saved_after_b != saved_wg || head_after_b != 0u ||
        (status_after_b & 0x1u) == 0u) {
        fail(0x1bu, saved_after_b);
    }

    /* Resume context 0 through the explicit resume command. */
    cp_ctx_select(0u);
    GPU_REG(R_CP_CTX_RESUME) = 1u;
    cp_ctx_wait_fence(0u, CP_FENCE_A, 0x20u, 4000000u);
    cp_ctx_select(0u);
    final_head = GPU_REG(R_CP_CTX_HEAD);
    final_fence = GPU_REG(R_CP_CTX_FENCE_ACK_LO);
    final_status = GPU_REG(R_CP_CTX_PREEMPT_STATUS);
    final_fault = GPU_REG(R_CP_CTX_FAULT);
    if (final_head != 0x20u || final_fence != CP_FENCE_A || final_fault != 0u ||
        (final_status & 0x1u) != 0u || (final_status & 0x2u) == 0u) {
        fail(0x1cu, final_status);
    }
    a_errors = verify_grid(OUT_A, GRID_A, 37u, 0u);
    if (a_errors != 0u) {
        fail(0x1du, a_errors);
    }

    ev[0] = 0x47377001u;
    ev[1] = saved_wg;
    ev[2] = pause_status;
    ev[3] = drain;
    ev[4] = head_paused;
    ev[5] = saved_after_b;
    ev[6] = ctx1_head;
    ev[7] = ctx1_fence;
    ev[8] = final_head;
    ev[9] = final_fence;
    ev[10] = final_status;
    ev[11] = final_fault;
    ev[12] = ctx1_fault;
    ev[13] = a_errors;
    ev[14] = b_errors;
    ev[15] = 0xc0deu;
    uart_puts("CP RING PREEMPT OK\n");
    sim_exit(0x600D0000u);
    return 0;
}
