/*
 * Aurora GPU firmware: control-plane / scheduler for the GPU.
 *
 * This is not a heartbeat demo: the firmware is the GPU's front-end control
 * processor.  It owns four context descriptors in its private SRAM, can
 * reconfigure the command processor and ring, ring the doorbell, wait for
 * fences, observe CP faults/IRQs, and switch contexts at command boundaries.
 * The host talks to it through a single-outstanding mailbox; the firmware
 * processes commands, updates the heartbeat, and returns a status word.
 *
 * Context descriptor layout in GPU/system memory (read through the MCU
 * 0x8000_0000 aperture), see gpu_mcu.h:
 *   [0] ring base [31:0]      [1] ring size (bytes)
 *   [2] initial tail          [3] fence sequence [31:0]
 *   [4] context id            [5] ring base [39:32]
 *   [6] fence sequence [63:32]
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "gpu_mcu.h"

typedef unsigned int u32;

#define NUM_CONTEXTS 4u
#define CP_IRQ_FENCE 0x4u
#define CP_STATUS_BUSY 0x1u
#define CP_STATUS_FAULT 0x2u
#define CP_STATUS_ENABLE 0x4u

struct gpu_ctx {
    u32 base_lo;
    u32 base_hi;
    u32 size;
    u32 tail;
    u32 fence_lo;
    u32 fence_hi;
};

static struct gpu_ctx ctx[NUM_CONTEXTS];
static u32 current_ctx;
static u32 ctx_switches;
static u32 heartbeat;

static void delay(u32 n)
{
    for (volatile u32 i = 0; i < n; i++)
        __asm__ volatile("nop");
}

static void put_heartbeat(void)
{
    MCU_MMIO(MCU_REG_HEARTBEAT) = heartbeat;
}

static void respond(u32 value, u32 status)
{
    MCU_MMIO(MCU_REG_MBOX_OUT) = value;
    MCU_MMIO(MCU_REG_MBOX_OUT_SET) =
        1u | ((status ? 1u : 0u) << 1) | ((status & 0xffu) << 8);
    heartbeat++;
    put_heartbeat();
}

static void save_cp_to_ctx(struct gpu_ctx *c)
{
    c->base_lo = MCU_MMIO(MCU_REG_CP_RING_BASE);
    c->base_hi = MCU_MMIO(MCU_REG_CP_RING_BASE_HI);
    c->size = MCU_MMIO(MCU_REG_CP_RING_SIZE);
    c->tail = MCU_MMIO(MCU_REG_CP_RING_TAIL);
    c->fence_lo = MCU_MMIO(MCU_REG_CP_FENCE_SEQ_LO);
    c->fence_hi = MCU_MMIO(MCU_REG_CP_FENCE_SEQ_HI);
}

/* Program the CP from a context descriptor.  Disable while reprogramming,
 * clear a stale fault, then enable with the new ring and fence sequence.  A
 * context with no ring (size 0) leaves the CP disabled: enabling it would
 * make the (still valid) config check fail on the stale head pointer, and an
 * empty context should not consume ring commands. */
static void program_cp(const struct gpu_ctx *c)
{
    MCU_MMIO(MCU_REG_CP_ENABLE) = 0;
    MCU_MMIO(MCU_REG_CP_CLEAR_FAULT) = 1;
    MCU_MMIO(MCU_REG_CP_RING_BASE) = c->base_lo;
    MCU_MMIO(MCU_REG_CP_RING_BASE_HI) = c->base_hi;
    MCU_MMIO(MCU_REG_CP_RING_SIZE) = c->size;
    MCU_MMIO(MCU_REG_CP_RING_TAIL) = c->tail;
    MCU_MMIO(MCU_REG_CP_FENCE_SEQ_LO) = c->fence_lo;
    MCU_MMIO(MCU_REG_CP_FENCE_SEQ_HI) = c->fence_hi;
    MCU_MMIO(MCU_REG_CP_IRQ_MASK) = 7;
    MCU_MMIO(MCU_REG_CP_IRQ_CLEAR) = 1;
    if (c->size != 0)
        MCU_MMIO(MCU_REG_CP_ENABLE) = 1;
}

static int cp_idle(void)
{
    return (MCU_MMIO(MCU_REG_CP_STATUS) & CP_STATUS_BUSY) == 0;
}

static int wait_cp_idle(u32 iterations)
{
    for (u32 i = 0; i < iterations; i++) {
        if (cp_idle())
            return 1;
    }
    return 0;
}

static int fence_done(u32 seq_lo, u32 seq_hi)
{
    u32 lo = MCU_MMIO(MCU_REG_CP_FENCE_ACK_LO);
    u32 hi = MCU_MMIO(MCU_REG_CP_FENCE_ACK_HI);
    if (hi != seq_hi)
        return hi > seq_hi;
    return lo >= seq_lo;
}

static void context_switch(u32 target)
{
    target &= (NUM_CONTEXTS - 1u);
    save_cp_to_ctx(&ctx[current_ctx]);
    current_ctx = target;
    program_cp(&ctx[current_ctx]);
    ctx_switches++;
    MCU_MMIO(MCU_REG_CONTEXT_ID) = current_ctx;
    MCU_MMIO(MCU_REG_CONTEXT_SWITCHES) = ctx_switches;
}

/* Host PREEMPT register: switch at the next command boundary (the CP is
 * single-outstanding, so waiting for idle is the preemption hook). */
static void do_preempt(void)
{
    if (wait_cp_idle(2000000u)) {
        context_switch((current_ctx + 1u) & (NUM_CONTEXTS - 1u));
    }
    MCU_MMIO(MCU_REG_PREEMPT_ACK) = 1;
}

static void handle_command(u32 ctl)
{
    u32 arg = MCU_MMIO(MCU_REG_MBOX_IN);
    u32 op = (ctl >> 8) & 0xffu;

    switch (op) {
    case MCU_CMD_PING:
        respond(arg, 0);
        break;

    case MCU_CMD_HEARTBEAT:
        respond(heartbeat, 0);
        break;

    case MCU_CMD_GPU_STATUS:
        respond(MCU_MMIO(MCU_REG_GPU_STATUS), 0);
        break;

    case MCU_CMD_MEM_READ:
        respond(MCU_APERTURE(arg), 0);
        break;

    case MCU_CMD_CTX_CONFIG: {
        u32 desc = arg & 0x0fffffffu;
        u32 id = MCU_APERTURE(desc + 4u * MCU_CTX_DESC_CONTEXT_ID) &
                 (NUM_CONTEXTS - 1u);
        struct gpu_ctx *c = &ctx[id];
        c->base_lo = MCU_APERTURE(desc + 4u * MCU_CTX_DESC_RING_BASE_LO);
        c->size = MCU_APERTURE(desc + 4u * MCU_CTX_DESC_RING_SIZE);
        c->tail = MCU_APERTURE(desc + 4u * MCU_CTX_DESC_TAIL);
        c->fence_lo = MCU_APERTURE(desc + 4u * MCU_CTX_DESC_FENCE_SEQ_LO);
        c->base_hi = MCU_APERTURE(desc + 4u * MCU_CTX_DESC_RING_BASE_HI);
        c->fence_hi = MCU_APERTURE(desc + 4u * MCU_CTX_DESC_FENCE_SEQ_HI);
        current_ctx = id;
        program_cp(c);
        MCU_MMIO(MCU_REG_CONTEXT_ID) = current_ctx;
        respond(0, 0);
        break;
    }

    case MCU_CMD_DOORBELL: {
        u32 tail = arg & 0xfffffff0u;
        ctx[current_ctx].tail = tail;
        MCU_MMIO(MCU_REG_CP_RING_TAIL) = tail;
        respond(tail, 0);
        break;
    }

    case MCU_CMD_FENCE_WAIT: {
        u32 seq = arg;
        u32 ok = 0;
        for (u32 i = 0; i < 5000000u; i++) {
            if (fence_done(seq, 0) && cp_idle()) {
                ok = 1;
                break;
            }
            if (MCU_MMIO(MCU_REG_CP_STATUS) & CP_STATUS_FAULT)
                break;
        }
        respond(ok ? seq : 0xffffffffu, ok ? 0 : 1);
        break;
    }

    case MCU_CMD_CP_STATUS: {
        u32 st = MCU_MMIO(MCU_REG_CP_STATUS);
        u32 fault = MCU_MMIO(MCU_REG_CP_FAULT);
        u32 head = MCU_MMIO(MCU_REG_CP_RING_HEAD);
        respond(st | (fault << 8) | ((head & 0xffffu) << 16), 0);
        break;
    }

    case MCU_CMD_CP_HEAD:
        respond(MCU_MMIO(MCU_REG_CP_RING_HEAD), 0);
        break;

    case MCU_CMD_PREEMPT:
    case MCU_CMD_CTX_SWITCH:
        if (wait_cp_idle(2000000u)) {
            context_switch(arg);
            respond(current_ctx, 0);
        } else {
            respond(0xfffffffeu, 1);
        }
        break;

    default:
        respond(0xdead0000u | op, 1);
        break;
    }
}

int main(void)
{
    current_ctx = 0;
    ctx_switches = 0;
    heartbeat = 0x1000u;

    /* Publish the first heartbeat before telling the host we are ready, so a
     * host that polls STATUS cannot observe READY with a zero heartbeat. */
    put_heartbeat();
    MCU_MMIO(MCU_REG_STATUS) = 1;
    MCU_MMIO(MCU_REG_CONTEXT_ID) = current_ctx;
    MCU_MMIO(MCU_REG_CONTEXT_SWITCHES) = ctx_switches;

    for (;;) {
        if (MCU_MMIO(MCU_REG_PREEMPT) & 1u) {
            do_preempt();
        }

        u32 ctl = MCU_MMIO(MCU_REG_MBOX_IN_CTL);
        if (ctl & 1u) {
            /* Consume the command before acting on it.  MBOX_IN_ACK is a
             * write-one-to-clear of the valid bit shared with the host, so a
             * late ACK races with the host issuing its next command and can
             * swallow it (the host is single-outstanding and only issues the
             * next command after seeing this reply). */
            MCU_MMIO(MCU_REG_MBOX_IN_ACK) = 1;
            handle_command(ctl);
        } else {
            delay(500);
            heartbeat++;
            put_heartbeat();
        }
    }
}
