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

/* G4.5 device-IOMMU self-test (boot time, before fw_ready). The page tables
 * live in the low 2 MiB, which the root leaves identity-map so the rest of
 * the firmware and the host tests keep working unchanged. IOVA 0x4000_0000 is
 * the remapped window: PASID 0 maps it to PA 0x2_0000/0x2_1000, PASID 1 maps
 * it to PA 0x2_2000. */
#define IOMMU_PT_ROOT0   0x4000u
#define IOMMU_PT_L1_0    0x5000u
#define IOMMU_PT_L0_0    0x6000u
#define IOMMU_PT_ROOT1   0x7000u
#define IOMMU_PT_L1_1    0x8000u
#define IOMMU_PT_L0_1    0x9000u
#define IOMMU_TABLE_PA   0x3c00u

#define IOMMU_REMAP_BASE 0x40000000u
#define IOMMU_PAGE0_PA   0x20000u
#define IOMMU_PAGE1_PA   0x21000u
#define IOMMU_PAGE1B_PA  0x23000u
#define IOMMU_PAGE2_PA   0x22000u

#define IOMMU_MAGIC0     0x10910000u
#define IOMMU_MAGIC1     0x10912000u

/* Sv39 leaf/pointer helpers: page-aligned PA -> PTE. */
#define PTE_RW           0x000000c7u  /* V R W A D */
#define PTE_RO           0x000000c3u  /* V R A D */
#define PTE_LEAF(pa, f)  (((pa) >> 2) | (f))
#define PTE_PTR(pa)      (((pa) >> 2) | 1u)

#define IOMMU_STATUS_LOADED 0x2u
#define IOMMU_STATUS_FAULT  0x4u

struct gpu_ctx {
    u32 id;
    u32 base_lo;
    u32 base_hi;
    u32 size;
    u32 tail;
    u32 fence_lo;
    u32 fence_hi;
};

/* IRQ_STATUS bits (MCU-internal MMIO). */
#define IRQ_STATUS_CMD      0x1u
#define IRQ_STATUS_CP       0x10u   /* bit4: any CP fence/fault IRQ */
#define IRQ_STATUS_PREEMPT  0x8u    /* bit3: host preemption pending */

static struct gpu_ctx ctx[NUM_CONTEXTS];
static u32 current_ctx;
static u32 ctx_switches;
static u32 heartbeat;
/* Snapshot of MBOX_IN taken before the ACK. A command that arrives while a
 * handler is still running may overwrite MBOX_IN; the in-flight command must
 * keep the argument it was dispatched with. */
static u32 mbox_arg;
static volatile u32 irq_count;
static u32 irq_mode;

/* G7.4 nested-IRQ accounting. `irq_depth` is > 1 only when a long command
 * calls irq_service_nested() at a safe point; hardware entries are serialised
 * by PicoRV32's irq_active latch, so a new command that arrives during a
 * handler stays pending and is taken immediately after retirq (tail-chained,
 * never lost). */
static u32 irq_depth;
static u32 irq_nest_max;
static u32 irq_nested_total;
static u32 irq_pending_nest;
static u32 irq_pending_marked;
static u32 irq_lost;
static u32 irq_fence_count;
static u32 irq_cmd_count;
static u32 irq_order;
static u32 boot_info;

static void irq_service_nested(void);

/* maskirq x0: clear the PicoRV32 IRQ mask so the mailbox IRQ can be taken.
 * The core resets with all IRQs masked. */
static void irq_enable(void)
{
    __asm__ volatile(".word 0x0600000b");
}

static void delay(u32 n)
{
    for (volatile u32 i = 0; i < n; i++)
        __asm__ volatile("nop");
}

static void put_heartbeat(void)
{
    MCU_MMIO(MCU_REG_HEARTBEAT) = heartbeat;
}

/* ---------------------------------------------------------------- G4.5 IOMMU
 * Write one 8-byte Sv39 PTE (the upper word is reserved/zero here).
 * The aperture adapter turns a 32-bit store into a strobed line beat, so two
 * stores update the two halves atomically enough for the single-threaded
 * firmware (no walker is using the table while it is built). */
static void pte_write(u32 addr, u32 lo)
{
    MCU_APERTURE(addr) = lo;
    MCU_APERTURE(addr + 4u) = 0u;
}

static void iommu_set_base(u32 base)
{
    MCU_MMIO(MCU_REG_MEM_BASE_LO) = base;
    MCU_MMIO(MCU_REG_MEM_BASE_HI) = 0u;
}

/* Check the sticky fault record against an expected access. */
static int iommu_fault_is(u32 status, u32 code, u32 pasid, u32 write, u32 addr)
{
    u32 lo = MCU_MMIO(MCU_REG_IOMMU_FAULT_ADDR_LO);
    u32 hi = MCU_MMIO(MCU_REG_IOMMU_FAULT_ADDR_HI) & 0xffu;
    return (status & IOMMU_STATUS_FAULT) != 0u &&
           ((status >> 8) & 0xffu) == code &&
           ((status >> 16) & 0x7u) == pasid &&
           ((status >> 3) & 1u) == write &&
           lo == addr && hi == 0u;
}

/* Build one identity + remapped page table per PASID and a 64-byte PASID
 * table. The low 2 MiB is one 2 MiB identity leaf, which covers firmware code,
 * the existing ring/descriptor buffers and these tables. */
static void iommu_build_tables(void)
{
    pte_write(IOMMU_PT_ROOT0 + 0u, PTE_LEAF(0x00000000u, PTE_RW));
    pte_write(IOMMU_PT_ROOT0 + 8u, PTE_PTR(IOMMU_PT_L1_0));
    pte_write(IOMMU_PT_L1_0 + 0u, PTE_PTR(IOMMU_PT_L0_0));
    pte_write(IOMMU_PT_L0_0 + 0u, PTE_LEAF(IOMMU_PAGE0_PA, PTE_RW));
    pte_write(IOMMU_PT_L0_0 + 8u, PTE_LEAF(IOMMU_PAGE1_PA, PTE_RO));
    pte_write(IOMMU_PT_L0_0 + 16u, 0u);   /* invalid level-0 entry */

    pte_write(IOMMU_PT_ROOT1 + 0u, PTE_LEAF(0x00000000u, PTE_RW));
    pte_write(IOMMU_PT_ROOT1 + 8u, PTE_PTR(IOMMU_PT_L1_1));
    pte_write(IOMMU_PT_L1_1 + 0u, PTE_PTR(IOMMU_PT_L0_1));
    pte_write(IOMMU_PT_L0_1 + 0u, PTE_LEAF(IOMMU_PAGE2_PA, PTE_RW));

    pte_write(IOMMU_TABLE_PA + 0u, 0x80000000u | (IOMMU_PT_ROOT0 >> 12));
    pte_write(IOMMU_TABLE_PA + 8u, 0x80000000u | (IOMMU_PT_ROOT1 >> 12));
    for (u32 i = 2u; i < 8u; i++)
        pte_write(IOMMU_TABLE_PA + 8u * i, 0u);
}

static int iommu_setup(void)
{
    iommu_build_tables();
    iommu_set_base(0u);
    MCU_MMIO(MCU_REG_IOMMU_PASID) = 0u;
    MCU_MMIO(MCU_REG_IOMMU_TABLE_BASE_LO) = IOMMU_TABLE_PA;
    MCU_MMIO(MCU_REG_IOMMU_TABLE_BASE_HI) = 0u;
    MCU_MMIO(MCU_REG_IOMMU_TABLE_SIZE) = 8u;
    MCU_MMIO(MCU_REG_IOMMU_TABLE_LOAD) = 1u;
    for (u32 i = 0; i < 100000u; i++) {
        if (MCU_MMIO(MCU_REG_IOMMU_STATUS) & IOMMU_STATUS_LOADED)
            break;
    }
    if (!(MCU_MMIO(MCU_REG_IOMMU_STATUS) & IOMMU_STATUS_LOADED))
        return 0;
    MCU_MMIO(MCU_REG_IOMMU_CTL) = 1u;
    MCU_MMIO(MCU_REG_IOMMU_FLUSH) = 1u;
    return 1;
}

/* Run the directed aperture tests through IOVA and return a one-bit-per-stage
 * bitmap (0xff = all pass). Called before fw_ready, so every later host
 * command already exercises the translated path. The testbench preloads the
 * remapped pages with IOMMU_MAGIC0/IOMMU_MAGIC1. */
static u32 iommu_selftest(void)
{
    u32 bits = 0u;
    u32 status;
    u32 value;

    iommu_set_base(0u);
    MCU_MMIO(MCU_REG_IOMMU_PASID) = 0u;

    /* Identity mapping: a scratch word round-trips through the aperture. */
    MCU_APERTURE(0x2c00u) = 0xa5a50001u;
    if (MCU_APERTURE(0x2c00u) == 0xa5a50001u)
        bits |= 1u;

    /* Remapped read: IOVA 0x4000_0000 -> PA 0x2_0000. */
    iommu_set_base(IOMMU_REMAP_BASE);
    if (MCU_APERTURE(0u) == IOMMU_MAGIC0)
        bits |= 2u;

    /* Remapped write lands at PA 0x2_0004, visible under identity. */
    MCU_APERTURE(4u) = 0x5a5a0002u;
    iommu_set_base(0u);
    if (MCU_APERTURE(IOMMU_PAGE0_PA + 4u) == 0x5a5a0002u)
        bits |= 4u;

    /* A read-only leaf rejects a write: precise permission fault. */
    iommu_set_base(IOMMU_REMAP_BASE);
    MCU_MMIO(MCU_REG_IOMMU_FAULT_CLEAR) = 1u;
    MCU_APERTURE(0x1000u) = 0xdeadbeefu;
    status = MCU_MMIO(MCU_REG_IOMMU_STATUS);
    if (iommu_fault_is(status, 3u, 0u, 1u, IOMMU_REMAP_BASE + 0x1000u))
        bits |= 8u;

    /* The invalid level-0 entry is contained: read returns all ones. */
    MCU_MMIO(MCU_REG_IOMMU_FAULT_CLEAR) = 1u;
    value = MCU_APERTURE(0x2000u);
    status = MCU_MMIO(MCU_REG_IOMMU_STATUS);
    if (value == 0xffffffffu &&
        iommu_fault_is(status, 2u, 0u, 0u, IOMMU_REMAP_BASE + 0x2000u))
        bits |= 16u;

    /* PASID 1 has a different root: the same IOVA maps elsewhere. */
    MCU_MMIO(MCU_REG_IOMMU_PASID) = 1u;
    MCU_MMIO(MCU_REG_IOMMU_FAULT_CLEAR) = 1u;
    if (MCU_APERTURE(0u) == IOMMU_MAGIC1)
        bits |= 32u;

    /* PASID 7 has no valid table entry: missing-context fault. */
    MCU_MMIO(MCU_REG_IOMMU_PASID) = 7u;
    MCU_MMIO(MCU_REG_IOMMU_FAULT_CLEAR) = 1u;
    value = MCU_APERTURE(0u);
    status = MCU_MMIO(MCU_REG_IOMMU_STATUS);
    if (value == 0xffffffffu &&
        iommu_fault_is(status, 9u, 7u, 0u, IOMMU_REMAP_BASE))
        bits |= 64u;

    /* Flush-by-PASID is observable: warm the read-only translation, repoint
     * the leaf at a writable page, shoot PASID 0 down and retry the store. */
    MCU_MMIO(MCU_REG_IOMMU_PASID) = 0u;
    MCU_MMIO(MCU_REG_IOMMU_FAULT_CLEAR) = 1u;
    (void)MCU_APERTURE(0x1000u);
    /* The PTE edit itself must use the identity window (MEM_BASE=0); the
     * firmware only switches MEM_BASE back to the remapped window for the
     * device accesses. */
    iommu_set_base(0u);
    pte_write(IOMMU_PT_L0_0 + 8u, PTE_LEAF(IOMMU_PAGE1B_PA, PTE_RW));
    MCU_MMIO(MCU_REG_IOMMU_FLUSH_PASID) = 1u;
    iommu_set_base(IOMMU_REMAP_BASE);
    MCU_APERTURE(0x1000u) = 0x12345678u;
    iommu_set_base(0u);
    if (MCU_APERTURE(IOMMU_PAGE1B_PA) == 0x12345678u)
        bits |= 128u;

    /* Restore the read-only leaf for the post-boot host tests. */
    pte_write(IOMMU_PT_L0_0 + 8u, PTE_LEAF(IOMMU_PAGE1_PA, PTE_RO));
    MCU_MMIO(MCU_REG_IOMMU_FLUSH_PASID) = 1u;
    MCU_MMIO(MCU_REG_IOMMU_PASID) = 0u;
    MCU_MMIO(MCU_REG_IOMMU_FAULT_CLEAR) = 1u;
    iommu_set_base(0u);
    return bits;
}

/* Select the hardware CP context that the legacy CP_RING_* shadow registers
 * address. Context 0 is the reset default. */
static void select_ctx(u32 id)
{
    MCU_MMIO(MCU_REG_CP_CTX_SEL) = id & (NUM_CONTEXTS - 1u);
}

/* ------------------------------------------------------------- G7.4 IRQ/PM
 * Publish the firmware-owned interrupt evidence words the host reads from the
 * second MCU window (0x1520..). Keeping the packing here means the RTL only
 * mirrors registers and never invents counters. */
static void irq_note(u32 event)
{
    irq_order = (irq_order << 2) | (event & 3u);
}

static void irq_publish(void)
{
    MCU_MMIO(MCU_REG_IRQ_STATS0) =
        (irq_nest_max & 0xffu) |
        ((irq_pending_nest & 0xffu) << 8) |
        ((irq_lost & 0xffu) << 16) |
        (0u << 24);                       /* reserved/trap-event count */
    MCU_MMIO(MCU_REG_IRQ_STATS1) =
        (irq_count & 0xffffu) | ((irq_nested_total & 0xffffu) << 16);
    MCU_MMIO(MCU_REG_IRQ_ORDER) = irq_order;
}

/* Acknowledge the CP's sticky fence/fault IRQ in every context. The fence
 * itself is read from CP_FENCE_ACK by the command that waits for it, so
 * clearing the IRQ here cannot lose completion. */
static void cp_irq_drain(u32 nested)
{
    for (u32 i = 0; i < NUM_CONTEXTS; i++) {
        select_ctx(i);
        if (MCU_MMIO(MCU_REG_CP_IRQ_STATUS) & 7u) {
            MCU_MMIO(MCU_REG_CP_IRQ_CLEAR) = 1;
            /* CP_IRQ_CLEAR is a W1P pulse latched per selected context; keep
             * the selection stable for a few cycles so the pulse cannot land
             * on the next context. */
            delay(4);
        }
    }
    select_ctx(current_ctx);
    irq_fence_count++;
    irq_note(MCU_IRQ_EV_FENCE);
    if (nested)
        irq_nested_total++;
}

/* Bounded cooperative nesting at command safe points. A mailbox command that
 * arrives while a handler is active is only counted here: dispatching it would
 * overwrite the in-flight reply. It stays latched in MBOX_IN and is serviced
 * by the next hardware entry, so it is delayed, not lost. */
static void irq_service_nested(void)
{
    if (!irq_mode || irq_depth == 0u)
        return;

    if (MCU_MMIO(MCU_REG_IRQ_STATUS) & IRQ_STATUS_CP) {
        irq_depth++;
        if (irq_depth > irq_nest_max)
            irq_nest_max = irq_depth;
        cp_irq_drain(1u);
        irq_depth--;
    }
    if (MCU_MMIO(MCU_REG_IRQ_STATUS) & IRQ_STATUS_PREEMPT) {
        irq_depth++;                      /* preemption is handled by the main loop */
        if (irq_depth > irq_nest_max)
            irq_nest_max = irq_depth;
        irq_note(MCU_IRQ_EV_PREEMPT);
        irq_depth--;
    }
    if ((MCU_MMIO(MCU_REG_MBOX_IN_CTL) & 1u) && !irq_pending_marked) {
        irq_pending_marked = 1;
        irq_pending_nest++;
        irq_note(MCU_IRQ_EV_MAILBOX);
    }
    irq_publish();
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
    select_ctx(c->id);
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
    select_ctx(c->id);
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
    select_ctx(current_ctx);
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
    select_ctx(current_ctx);
    u32 lo = MCU_MMIO(MCU_REG_CP_FENCE_ACK_LO);
    u32 hi = MCU_MMIO(MCU_REG_CP_FENCE_ACK_HI);
    if (hi != seq_hi)
        return hi > seq_hi;
    return lo >= seq_lo;
}

/* Build a DISPATCH command in the current ring and submit it to the CP.
 *
 * The firmware, not the host, owns the ring layout here: it writes the
 * 16-byte command header and the 64-byte launch descriptor through the
 * aperture, programs base/size/tail/fence into the CP shadow, rings the
 * doorbell and waits for the command's fence.  `flags.bit0` on the header
 * makes the CP publish the fence on retire (DISPATCH does not enter the
 * standalone FENCE state).
 *
 * Ring/descriptor placement: the descriptor lives at LAUNCH_DESC_ADDR, just
 * past the 256-byte test ring, so it cannot collide with command headers.
 */
#define LAUNCH_DESC_ADDR 0x3100u

static int submit_dispatch(u32 code, u32 cbase, u32 grid, u32 block, u32 seq)
{
    select_ctx(current_ctx);
    u32 base = MCU_MMIO(MCU_REG_CP_RING_BASE);
    u32 base_hi = MCU_MMIO(MCU_REG_CP_RING_BASE_HI);
    u32 size = MCU_MMIO(MCU_REG_CP_RING_SIZE);
    u32 head = MCU_MMIO(MCU_REG_CP_RING_HEAD);
    struct gpu_ctx lc;

    if (size < 64u || (size & (size - 1u)) != 0)
        return 0;
    if (grid == 0u || grid > 65535u || block == 0u || block > 128u)
        return 0;

    u32 hdr = base + (head & (size - 1u));
    MCU_APERTURE(hdr + 0u) = 1u;                  /* DISPATCH */
    MCU_APERTURE(hdr + 4u) = (64u << 16) | 1u;    /* size 64, fence on retire */
    MCU_APERTURE(hdr + 8u) = LAUNCH_DESC_ADDR;
    MCU_APERTURE(hdr + 12u) = 0u;

    MCU_APERTURE(LAUNCH_DESC_ADDR + 0u) = code;   /* code_addr */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 4u) = 0u;
    MCU_APERTURE(LAUNCH_DESC_ADDR + 8u) = 0u;     /* code_size (informational) */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 12u) = 0u;    /* entry_pc */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 16u) = cbase; /* const_addr */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 20u) = 0u;
    MCU_APERTURE(LAUNCH_DESC_ADDR + 24u) = 0u;    /* const_size */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 28u) = 0u;    /* smem_bytes */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 32u) = grid;  /* grid x */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 36u) = 1u;    /* grid y */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 40u) = 1u;    /* grid z */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 44u) = block; /* block x */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 48u) = 1u;    /* block y */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 52u) = 1u;    /* block z */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 56u) = 0u;    /* num_gprs */
    MCU_APERTURE(LAUNCH_DESC_ADDR + 60u) = 0u;    /* flags */

    lc.base_lo = base;
    lc.base_hi = base_hi;
    lc.size = size;
    lc.tail = head + 16u;
    lc.fence_lo = seq;
    lc.fence_hi = 0u;
    lc.id = current_ctx;
    program_cp(&lc);

    for (u32 i = 0; i < 5000000u; i++) {
        irq_service_nested();
        if (fence_done(seq, 0u) && cp_idle()) {
            /* The completion IRQ may assert in the same cycle the fence
             * becomes visible; service it once more so the nested-fence case
             * is dispatched while this command is still active. */
            irq_service_nested();
            return 1;
        }
        if (MCU_MMIO(MCU_REG_CP_STATUS) & CP_STATUS_FAULT)
            return 0;
    }
    return 0;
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
    u32 arg = mbox_arg;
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
        c->id = id;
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
        select_ctx(current_ctx);
        MCU_MMIO(MCU_REG_CP_RING_TAIL) = tail;
        respond(tail, 0);
        break;
    }

    case MCU_CMD_FENCE_WAIT: {
        u32 seq = arg;
        u32 ok = 0;
        for (u32 i = 0; i < 5000000u; i++) {
            irq_service_nested();
            if (fence_done(seq, 0) && cp_idle()) {
                irq_service_nested();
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
        select_ctx(current_ctx);
        u32 st = MCU_MMIO(MCU_REG_CP_STATUS);
        u32 fault = MCU_MMIO(MCU_REG_CP_FAULT);
        u32 head = MCU_MMIO(MCU_REG_CP_RING_HEAD);
        respond(st | (fault << 8) | ((head & 0xffffu) << 16), 0);
        break;
    }

    case MCU_CMD_CP_HEAD:
        select_ctx(current_ctx);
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

    case MCU_CMD_LAUNCH: {
        /* arg = address of a 5-word launch spec:
         *   [0] code address   [1] constant-bank base
         *   [2] workgroups     [3] threads/workgroup   [4] fence sequence */
        u32 spec = arg & 0x0fffffffu;
        u32 code = MCU_APERTURE(spec + 0u);
        u32 cbase = MCU_APERTURE(spec + 4u);
        u32 grid = MCU_APERTURE(spec + 8u);
        u32 block = MCU_APERTURE(spec + 12u);
        u32 seq = MCU_APERTURE(spec + 16u);

        if (seq == 0u)
            seq = 1u;
        if (submit_dispatch(code, cbase, grid, block, seq))
            respond(seq, 0);
        else
            respond(0xffffffffu, 1);
        break;
    }

    case MCU_CMD_IRQ_MODE:
        irq_mode = arg & 1u;
        if (irq_mode)
            irq_enable();
        respond(irq_mode, 0);
        break;

    case MCU_CMD_IRQ_STATS:
        respond(irq_count, 0);
        break;

    case MCU_CMD_IRQ_HOLD: {
        /* Bounded hold window: lets the host post a second command while an
         * IRQ-mode command is active, and lets a CP fence IRQ nest at a safe
         * point. The loop count is capped so a malformed host cannot wedge
         * the firmware. */
        u32 loops = arg & 0x0000ffffu;
        if (loops == 0u)
            loops = 1u;
        for (u32 i = 0; i < loops; i++) {
            if ((i & 31u) == 0u)
                irq_service_nested();
            __asm__ volatile("nop");
        }
        respond(arg, 0);
        break;
    }

    case MCU_CMD_BOOT_INFO:
        respond(boot_info, 0);
        break;

    case MCU_CMD_UPDATE_CHECK: {
        /* Safe-boot handshake, not a live SRAM update: validate a staged image
         * header in GPU memory, latch the verdict/len, and let the host reset
         * and reload through the existing RAM window only when accepted. */
        u32 hdr = arg & 0x0fffffffu;
        u32 magic = MCU_APERTURE(hdr + 4u * MCU_UPD_HDR_MAGIC);
        u32 version = MCU_APERTURE(hdr + 4u * MCU_UPD_HDR_VERSION);
        u32 length = MCU_APERTURE(hdr + 4u * MCU_UPD_HDR_LENGTH);
        u32 entry = MCU_APERTURE(hdr + 4u * MCU_UPD_HDR_ENTRY);
        u32 checksum = MCU_APERTURE(hdr + 4u * MCU_UPD_HDR_CHECKSUM);
        u32 status = MCU_UPD_OK;
        if (magic != MCU_UPD_MAGIC)
            status = MCU_UPD_BAD_MAGIC;
        else if (length == 0u || length > MCU_RAM_BYTES)
            status = MCU_UPD_BAD_LENGTH;
        else if ((magic + version + length + entry) != checksum)
            status = MCU_UPD_BAD_CHECKSUM;
        boot_info = (boot_info & 0xffu) |
                    ((status & 0xffu) << MCU_BOOT_STATUS_SHIFT) |
                    ((length & 0xffffu) << MCU_BOOT_LEN_SHIFT);
        MCU_MMIO(MCU_REG_BOOT_INFO) = boot_info;
        respond(boot_info, status == MCU_UPD_OK ? 0 : 1);
        break;
    }

    case MCU_CMD_IOMMU_REG: {
        u32 off = arg & 0xffu;
        if (off >= MCU_REG_IOMMU_CTL && off <= MCU_REG_IOMMU_TEST_RESULT)
            respond(MCU_MMIO(off), 0);
        else
            respond(0xffffffffu, 1);
        break;
    }

    case MCU_CMD_IOMMU_CLEAR:
        MCU_MMIO(MCU_REG_IOMMU_FAULT_CLEAR) = 1;
        respond(0, 0);
        break;

    default:
        respond(0xdead0000u | op, 1);
        break;
    }
}

/* IRQ handler (entered from start.S at PROGADDR_IRQ). It consumes the command
 * before dispatching it, exactly like the polled path, so a late ACK cannot
 * swallow the host's next command.
 *
 * Nested delivery: start.S saves/restores q0..q3, so a second hardware entry
 * after retirq is safe. While this handler runs, PicoRV32 holds irq_active and
 * a new command stays latched in MBOX_IN; the handler detects that at safe
 * points (irq_service_nested) and the core tail-chains the new entry after
 * retirq. Fence IRQs are dispatched *inside* the active command at depth 2,
 * which is the bounded nested case this increment implements. */
void irq_handler(void)
{
    u32 ctl;
    u32 irq_status;

    irq_depth++;
    irq_pending_marked = 0;
    if (irq_depth > irq_nest_max)
        irq_nest_max = irq_depth;
    if (irq_depth > 1u)
        irq_nested_total++;

    /* Wake path: an interrupt is the fastest idle exit, so clear the idle
     * declaration before doing any work. The RTL latches the wake latency at
     * this store. */
    if (MCU_MMIO(MCU_REG_PWR_CTL) & 1u)
        MCU_MMIO(MCU_REG_PWR_STATE) = 0;

    irq_status = MCU_MMIO(MCU_REG_IRQ_STATUS);
    if (irq_status & IRQ_STATUS_CP)
        cp_irq_drain(0u);
    if (irq_status & IRQ_STATUS_PREEMPT) {
        irq_note(MCU_IRQ_EV_PREEMPT);
        do_preempt();
    }

    ctl = MCU_MMIO(MCU_REG_MBOX_IN_CTL);
    if (ctl & 1u) {
        mbox_arg = MCU_MMIO(MCU_REG_MBOX_IN);
        MCU_MMIO(MCU_REG_MBOX_IN_ACK) = 1;
        irq_count++;
        irq_cmd_count++;
        irq_note(MCU_IRQ_EV_MAILBOX);
        handle_command(ctl);
    }
    irq_publish();
    irq_depth--;
}

int main(void)
{
    for (u32 i = 0; i < NUM_CONTEXTS; i++)
        ctx[i].id = i;
    current_ctx = 0;
    ctx_switches = 0;
    heartbeat = 0x1000u;

    /* G4.5: bring the device IOMMU up before advertising ready. The result
     * bitmap is readable through MCU_CMD_IOMMU_REG so the host can prove the
     * translated path, isolation and faults. Even if setup fails, the
     * aperture falls back to the bypass path and the rest of the firmware
     * still boots. */
    u32 iommu_bits = 0u;
    if (iommu_setup())
        iommu_bits = iommu_selftest();
    MCU_MMIO(MCU_REG_IOMMU_TEST_RESULT) = iommu_bits;

    /* G7.4 boot/update identity. Boot is always the last-resort image; the
     * host may stage and validate a replacement header with UPDATE_CHECK and
     * only then reset/reload through the RAM window. */
    boot_info = MCU_BOOT_VERSION | ((u32)MCU_UPD_OK << MCU_BOOT_STATUS_SHIFT);
    MCU_MMIO(MCU_REG_BOOT_INFO) = boot_info;
    irq_publish();

    /* Publish the first heartbeat before telling the host we are ready, so a
     * host that polls STATUS cannot observe READY with a zero heartbeat. */
    put_heartbeat();
    MCU_MMIO(MCU_REG_STATUS) = 1;
    MCU_MMIO(MCU_REG_CONTEXT_ID) = current_ctx;
    MCU_MMIO(MCU_REG_CONTEXT_SWITCHES) = ctx_switches;

    u32 quiet = 0;
    for (;;) {
        u32 ctl = MCU_MMIO(MCU_REG_MBOX_IN_CTL);
        u32 preempt = MCU_MMIO(MCU_REG_PREEMPT) & 1u;
        u32 cpirq = MCU_MMIO(MCU_REG_IRQ_STATUS) & IRQ_STATUS_CP;
        u32 cpbusy = MCU_MMIO(MCU_REG_CP_STATUS) & CP_STATUS_BUSY;

        if ((ctl & 1u) || preempt || cpirq || cpbusy) {
            quiet = 0;
            /* A polled wake: the RTL counted the event, now leave idle. */
            if ((MCU_MMIO(MCU_REG_PWR_CTL) & 1u) &&
                (MCU_MMIO(MCU_REG_PWR_STATE) & 1u))
                MCU_MMIO(MCU_REG_PWR_STATE) = 0;

            if (irq_mode) {
                /* The core takes the IRQ; the poll loop must not consume the
                 * same command (that would lose the reply ordering). */
                delay(500);
                heartbeat++;
                put_heartbeat();
                continue;
            }
            if (preempt)
                do_preempt();
            if (cpirq)
                cp_irq_drain(0u);
            if (ctl & 1u) {
                /* Snapshot the argument, then consume the command before
                 * acting on it.  MBOX_IN_ACK is a write-one-to-clear of the
                 * valid bit shared with the host, so a late ACK races with the
                 * host issuing its next command and can swallow it.  The
                 * snapshot also keeps the in-flight argument intact if a
                 * nested/late command overwrites MBOX_IN while this command's
                 * handler is still running. */
                mbox_arg = MCU_MMIO(MCU_REG_MBOX_IN);
                MCU_MMIO(MCU_REG_MBOX_IN_ACK) = 1;
                handle_command(ctl);
            }
            continue;
        }

        /* G7.4 idle policy: after a quiet period with no mailbox, preemption,
         * CP IRQ or busy context, declare the MCU idle. One MCU-level state is
         * gated (not per-context yet); the CP busy mask is the context
         * activity input. A mailbox/doorbell, preemption or fence IRQ wakes
         * it. The threshold is host-programmed through MCU_EXT_IDLE_CTL. */
        u32 pctl = MCU_MMIO(MCU_REG_PWR_CTL);
        if (pctl & 1u) {
            u32 threshold = (pctl >> 8) & 0xffu;
            if (threshold == 0u)
                threshold = 1u;
            if (quiet < threshold)
                quiet++;
            if (quiet >= threshold) {
                MCU_MMIO(MCU_REG_PWR_STATE) = 1;
                while (MCU_MMIO(MCU_REG_PWR_STATE) & 1u) {
                    if (MCU_MMIO(MCU_REG_MBOX_IN_CTL) & 1u)
                        break;
                    if (MCU_MMIO(MCU_REG_PREEMPT) & 1u)
                        break;
                    if (MCU_MMIO(MCU_REG_IRQ_STATUS) & IRQ_STATUS_CP)
                        break;
                    if (!(MCU_MMIO(MCU_REG_PWR_CTL) & 1u))
                        break;
                    delay(1);
                }
                if (MCU_MMIO(MCU_REG_PWR_STATE) & 1u)
                    MCU_MMIO(MCU_REG_PWR_STATE) = 0;
                quiet = 0;
                continue;
            }
        } else {
            quiet = 0;
        }

        delay(500);
        heartbeat++;
        put_heartbeat();
    }
}
