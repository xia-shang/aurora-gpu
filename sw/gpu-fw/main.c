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

/* Firmware-owned hardware queue descriptor table (A2). The descriptor lives
 * in MCU SRAM; the CP hardware ring contexts remain the execution datapath. */
struct hw_queue {
    u32 state;
    u32 owner;
    u32 base_lo;
    u32 base_hi;
    u32 size;
    u32 tail;
    u32 fence_lo;
    u32 fence_hi;
    u32 priority;
    u32 packet_mode;
    u32 pt_enable;
    u32 satp_lo;
    u32 satp_hi;
    u32 vmid;
    u32 cp_ctx;
    u32 resume_pending;
    u32 dispatch_seq;
    u32 fault_code;
    u32 last_head;
    u32 last_fence_lo;
    u32 last_fence_hi;
    u32 last_irq_status;
    u32 preempt_status;
    u32 preempt_saved_wg;
    u32 preempt_cycles;
    u32 irq_latched;
    u32 engine;
    u32 enabled;
    u32 slice_start;
    u32 slice_active;
    u32 auto_requeue;
    u32 preempt_requested;
};

#define NUM_QUEUES MCU_SCHED_QUEUES
#define CP_CTX_NONE 0xffu
#define CP_CTX_NUM  NUM_CONTEXTS
#define QERR_BAD_ID     1u
#define QERR_BUSY       2u
#define QERR_SIZE       3u
#define QERR_BASE       4u
#define QERR_TAIL       5u
#define QERR_STATE      6u
#define QERR_DESC       7u
#define QERR_PRIORITY   8u
#define QERR_FLAGS      9u
#define QERR_ENGINE     10u
#define QERR_VM         11u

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

/* A2 firmware queue scheduler state. */
static struct hw_queue queues[NUM_QUEUES];
static u32 sched_enabled;
static u32 sched_active_q;
static u32 sched_last_done_q;
static u32 sched_last_dispatch_q;
static u32 sched_cp_owner[CP_CTX_NUM];
static u32 sched_rr;
static u32 sched_submits;
static u32 sched_dispatches;
static u32 sched_completions;
static u32 sched_preemptions;
static u32 sched_faults;
static u32 sched_order;
static u32 sched_cp_irqs;
static u32 sched_last_fault_q;
static u32 sched_last_fault_code;
static u32 sched_last_preempt_q;
static u32 sched_last_preempt_saved_wg;
static u32 sched_last_preempt_cycles;
static u32 sched_last_preempt_status;
static u32 sched_quantum;
static u32 sched_slices;
static u32 sched_quantum_expiries;
static u32 sched_slice_cycles;
static u32 sched_max_slice_cycles;
static u32 sched_preempt_deferred;
static u32 db_accepted;
static u32 db_invalid;
static u32 db_faults;
static u32 db_last;

/* A1c kernel command-interface ring state (firmware-owned control queue). */
static u32 kcmd_configured;
static u32 kcmd_base_lo;
static u32 kcmd_base_hi;
static u32 kcmd_size;
static u32 kcmd_head;
static u32 kcmd_tail;
static u32 kcmd_doorbells;
static u32 kcmd_cmds;
static u32 kcmd_faults;
static u32 kcmd_fault_latched;
static u32 kcmd_last_fault;
static u32 kcmd_last_op;
static u32 kcmd_last_qid;
static u32 kcmd_fault_off;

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
            /* A scheduler-owned context's sticky IRQ is consumed by
             * sched_tick() and recorded in its queue descriptor; clearing it
             * here could race with a newly dispatched queue's fence IRQ. */
            if (!(sched_enabled && sched_cp_owner[i] != CP_CTX_NONE)) {
                MCU_MMIO(MCU_REG_CP_IRQ_CLEAR) = 1;
                /* CP_IRQ_CLEAR is a W1P pulse latched per selected context;
                 * keep the selection stable for a few cycles so the pulse
                 * cannot land on the next context. */
                delay(4);
            }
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

/* ------------------------------------------------------- A2 queue scheduler
 * The firmware owns the queue-descriptor table and scheduling policy; the CP
 * hardware contexts execute the rings unchanged. A descriptor is loaded from
 * GPU memory by MCU_CMD_SCHED_CONFIG, armed by MCU_CMD_SCHED_DOORBELL, and
 * dispatched to a free CP context by the scheduler loop. Completion, fault
 * and workgroup-boundary preemption are observed through the per-context CP
 * status/preempt registers; legacy direct-ring commands remain untouched
 * while the scheduler is disabled. */
static void kcmd_publish(void)
{
    u32 active_sh = 0u, active_gf = 0u, active_cp = 0u;
    u32 active_q = 0u;
    for (u32 i = 0; i < NUM_QUEUES; i++) {
        if (queues[i].state == MCU_QUEUE_RUNNING) {
            active_q |= 1u << i;
            if (queues[i].engine == MCU_QUEUE_ENGINE_GRAPHICS)
                active_gf |= 1u << i;
            else if (queues[i].engine == MCU_QUEUE_ENGINE_COMPUTE)
                active_cp |= 1u << i;
            else
                active_sh |= 1u << i;
        }
    }
    u32 active_eng = (active_sh ? 1u : 0u) | (active_gf ? 2u : 0u) |
                     (active_cp ? 4u : 0u);
    u32 state = (kcmd_configured & 1u) |
                (((kcmd_head != kcmd_tail) ? 1u : 0u) << 1) |
                ((kcmd_fault_latched & 1u) << 2) |
                ((active_eng & 0xfu) << 4) |
                ((active_q & 0xffu) << 8);
    /* Publish head last so a host polling KCMD_HEAD sees consistent
     * counters/last-QID evidence from the same record; publish state after
     * the fault evidence so a polled fault bit sees the matching code. */
    MCU_MMIO(MCU_REG_KCMD_TAIL) = kcmd_tail;
    MCU_MMIO(MCU_REG_KCMD_DOORBELLS) = kcmd_doorbells;
    MCU_MMIO(MCU_REG_KCMD_CMDS) = kcmd_cmds;
    MCU_MMIO(MCU_REG_KCMD_FAULTS) = kcmd_faults;
    MCU_MMIO(MCU_REG_KCMD_LAST_FAULT) =
        (kcmd_last_fault & 0xffu) | ((kcmd_last_op & 0xffu) << 8) |
        ((kcmd_last_qid & 0xffu) << 16);
    MCU_MMIO(MCU_REG_KCMD_FAULT_OFF) = kcmd_fault_off;
    MCU_MMIO(MCU_REG_KCMD_ENGINE_ACTIVE) =
        (active_sh & 0xffu) | ((active_gf & 0xffu) << 8) |
        ((active_cp & 0xffu) << 16);
    MCU_MMIO(MCU_REG_KCMD_RING_BASE) = kcmd_base_lo;
    MCU_MMIO(MCU_REG_KCMD_RING_SIZE) = kcmd_size;
    MCU_MMIO(MCU_REG_KCMD_LAST_QID) =
        (kcmd_last_qid & 0xffu) | ((kcmd_last_op & 0xffu) << 8);
    MCU_MMIO(MCU_REG_KCMD_STATE) = state;
    MCU_MMIO(MCU_REG_KCMD_HEAD) = kcmd_head;
}

static u32 sched_pack_state(void)
{
    u32 owned = 0u;
    for (u32 c = 0; c < CP_CTX_NUM; c++) {
        if (sched_cp_owner[c] != CP_CTX_NONE)
            owned |= 1u << c;
    }
    return (sched_enabled & 1u) |
           ((sched_active_q & 0xfu) << 4) |
           ((sched_last_done_q & 0xfu) << 8) |
           ((sched_last_dispatch_q & 0xfu) << 12) |
           ((owned & 0xfu) << 16);
}

static u32 sched_pack_qstate(void)
{
    u32 word = 0u;
    for (u32 i = 0; i < NUM_QUEUES; i++)
        word |= (queues[i].state & 0xfu) << (4u * i);
    return word;
}

static void sched_publish(void)
{
    /* Publish the A2b mirrors before the scheduler state/qstate words so a
     * host polling qstate observes the matching quantum/doorbell evidence. */
    MCU_MMIO(MCU_REG_A2B_SCHED_QUANTUM) = sched_quantum;
    MCU_MMIO(MCU_REG_A2B_SCHED_SLICES) = sched_slices;
    MCU_MMIO(MCU_REG_A2B_SCHED_QUANTUM_EXPIRIES) = sched_quantum_expiries;
    MCU_MMIO(MCU_REG_A2B_SCHED_SLICE_CYCLES) = sched_slice_cycles;
    MCU_MMIO(MCU_REG_A2B_SCHED_MAX_SLICE_CYCLES) = sched_max_slice_cycles;
    MCU_MMIO(MCU_REG_A2B_SCHED_PREEMPT_DEFERRED) = sched_preempt_deferred;
    MCU_MMIO(MCU_REG_A2B_DOORBELL_ACCEPTED) = db_accepted;
    MCU_MMIO(MCU_REG_A2B_DOORBELL_INVALID) = db_invalid;
    MCU_MMIO(MCU_REG_A2B_DOORBELL_FAULTS) = db_faults;
    MCU_MMIO(MCU_REG_A2B_DOORBELL_LAST) = db_last;
    MCU_MMIO(MCU_REG_SCHED_STATE) = sched_pack_state();
    MCU_MMIO(MCU_REG_SCHED_SUBMITS) = sched_submits;
    MCU_MMIO(MCU_REG_SCHED_DISPATCHES) = sched_dispatches;
    MCU_MMIO(MCU_REG_SCHED_COMPLETIONS) = sched_completions;
    MCU_MMIO(MCU_REG_SCHED_PREEMPTIONS) = sched_preemptions;
    MCU_MMIO(MCU_REG_SCHED_FAULTS) = sched_faults;
    MCU_MMIO(MCU_REG_SCHED_QSTATE) = sched_pack_qstate();
    MCU_MMIO(MCU_REG_SCHED_ORDER) = sched_order;
    MCU_MMIO(MCU_REG_SCHED_CP_IRQS) = sched_cp_irqs;
    MCU_MMIO(MCU_REG_SCHED_LAST_FAULT) =
        (sched_last_fault_q & 0xffu) |
        ((sched_last_fault_code & 0xffu) << 8);
    MCU_MMIO(MCU_REG_SCHED_PREEMPT_INFO) =
        (sched_last_preempt_q & 0xffu) |
        ((sched_last_preempt_saved_wg & 0xffu) << 8) |
        ((sched_last_preempt_status & 0xffu) << 16);
    MCU_MMIO(MCU_REG_SCHED_PREEMPT_CYCLES) = sched_last_preempt_cycles;
    kcmd_publish();
}

static void sched_clear_stats(void)
{
    sched_submits = 0u;
    sched_dispatches = 0u;
    sched_completions = 0u;
    sched_preemptions = 0u;
    sched_faults = 0u;
    sched_order = 0u;
    sched_cp_irqs = 0u;
    sched_last_done_q = CP_CTX_NONE;
    sched_last_dispatch_q = CP_CTX_NONE;
    sched_last_fault_q = CP_CTX_NONE;
    sched_last_fault_code = 0u;
    sched_last_preempt_q = CP_CTX_NONE;
    sched_last_preempt_saved_wg = 0u;
    sched_last_preempt_cycles = 0u;
    sched_last_preempt_status = 0u;
    sched_slices = 0u;
    sched_quantum_expiries = 0u;
    sched_slice_cycles = 0u;
    sched_max_slice_cycles = 0u;
    sched_preempt_deferred = 0u;
    db_accepted = 0u;
    db_invalid = 0u;
    db_faults = 0u;
    db_last = 0u;
    for (u32 i = 0; i < NUM_QUEUES; i++)
        queues[i].dispatch_seq = 0u;
}

static void sched_init(void)
{
    for (u32 i = 0; i < NUM_QUEUES; i++) {
        queues[i].state = MCU_QUEUE_EMPTY;
        queues[i].cp_ctx = CP_CTX_NONE;
        queues[i].owner = 0u;
        queues[i].priority = 0u;
        queues[i].packet_mode = 0u;
        queues[i].pt_enable = 0u;
        queues[i].resume_pending = 0u;
        queues[i].dispatch_seq = 0u;
        queues[i].fault_code = 0u;
        queues[i].last_head = 0u;
        queues[i].last_fence_lo = 0u;
        queues[i].last_fence_hi = 0u;
        queues[i].last_irq_status = 0u;
        queues[i].preempt_status = 0u;
        queues[i].preempt_saved_wg = 0u;
        queues[i].preempt_cycles = 0u;
        queues[i].irq_latched = 0u;
        queues[i].engine = MCU_QUEUE_ENGINE_SHARED;
        queues[i].enabled = 1u;
        queues[i].slice_start = 0u;
        queues[i].slice_active = 0u;
        queues[i].auto_requeue = 0u;
        queues[i].preempt_requested = 0u;
    }
    sched_quantum = 0u;
    kcmd_configured = 0u;
    kcmd_base_lo = 0u;
    kcmd_base_hi = 0u;
    kcmd_size = 0u;
    kcmd_head = 0u;
    kcmd_tail = 0u;
    kcmd_doorbells = 0u;
    kcmd_cmds = 0u;
    kcmd_faults = 0u;
    kcmd_fault_latched = 0u;
    kcmd_last_fault = 0u;
    kcmd_last_op = 0u;
    kcmd_last_qid = 0u;
    kcmd_fault_off = 0u;
    for (u32 c = 0; c < CP_CTX_NUM; c++)
        sched_cp_owner[c] = CP_CTX_NONE;
    sched_enabled = 0u;
    sched_active_q = CP_CTX_NONE;
    sched_rr = NUM_QUEUES - 1u;
    sched_clear_stats();
    sched_publish();
}

static int queue_fence_reached(const struct hw_queue *q, u32 ack_lo, u32 ack_hi)
{
    if (q->fence_hi != 0u)
        return ack_hi > q->fence_hi ||
               (ack_hi == q->fence_hi && ack_lo >= q->fence_lo);
    return ack_hi > 0u || ack_lo >= q->fence_lo;
}

static u32 sched_alloc_ctx(void)
{
    for (u32 c = 0; c < CP_CTX_NUM; c++) {
        if (sched_cp_owner[c] == CP_CTX_NONE)
            return c;
    }
    return CP_CTX_NONE;
}

static void sched_start_queue(u32 qid, u32 enable_now)
{
    struct hw_queue *q = &queues[qid];
    u32 c = q->cp_ctx;

    select_ctx(c);
    if (q->resume_pending) {
        /* G7.7 resume: clear the CP preempt request; the CP re-issues its
         * saved workgroup cursor while head/fence/page-table state stay. */
        MCU_MMIO(MCU_REG_CP_CTX_RESUME) = 1;
        MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 0;
        if (enable_now)
            MCU_MMIO(MCU_REG_CP_ENABLE) = 1;
    } else {
        MCU_MMIO(MCU_REG_CP_ENABLE) = 0;
        MCU_MMIO(MCU_REG_CP_CLEAR_FAULT) = 1;
        MCU_MMIO(MCU_REG_CP_IRQ_CLEAR) = 1;
        MCU_MMIO(MCU_REG_CP_CTX_RESET) = 1;
        select_ctx(c);
        /* Let the CP context reset settle and wait for the host-visible
         * fence acknowledgement of any previous queue on this context to be
         * released back to zero. Reusing a context with a stale visible
         * fence ack could satisfy a new queue's completion early. */
        for (u32 i = 0; i < 100000u; i++) {
            if (MCU_MMIO(MCU_REG_CP_RING_HEAD) == 0u &&
                (MCU_MMIO(MCU_REG_CP_IRQ_STATUS) & 7u) == 0u &&
                MCU_MMIO(MCU_REG_CP_FENCE_ACK_LO) == 0u &&
                MCU_MMIO(MCU_REG_CP_FENCE_ACK_HI) == 0u)
                break;
        }
        select_ctx(c);
        MCU_MMIO(MCU_REG_CP_RING_BASE) = q->base_lo;
        MCU_MMIO(MCU_REG_CP_RING_BASE_HI) = q->base_hi;
        MCU_MMIO(MCU_REG_CP_RING_SIZE) = q->size;
        MCU_MMIO(MCU_REG_CP_RING_TAIL) = q->tail;
        MCU_MMIO(MCU_REG_CP_FENCE_SEQ_LO) = q->fence_lo;
        MCU_MMIO(MCU_REG_CP_FENCE_SEQ_HI) = q->fence_hi;
        MCU_MMIO(MCU_REG_CP_IRQ_MASK) = 7u;
        MCU_MMIO(MCU_REG_CP_CTX_PRIORITY) = q->priority & 3u;
        MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 0;
        MCU_MMIO(MCU_REG_CP_CTX_RING_MODE) = q->packet_mode & 1u;
        MCU_MMIO(MCU_REG_CP_CTX_ENGINE) = q->engine & 3u;
        MCU_MMIO(MCU_REG_CP_CTX_PT_ENABLE) = q->pt_enable & 1u;
        MCU_MMIO(MCU_REG_CP_CTX_PT_SATP_LO) = q->satp_lo;
        MCU_MMIO(MCU_REG_CP_CTX_PT_SATP_HI) = q->satp_hi;
        MCU_MMIO(MCU_REG_CP_CTX_PT_VMID) = q->vmid & 0xffu;
        MCU_MMIO(MCU_REG_CP_IRQ_CLEAR) = 1;
        if (enable_now) {
            delay(4);
            MCU_MMIO(MCU_REG_CP_ENABLE) = 1;
        }
    }
    q->state = MCU_QUEUE_RUNNING;
    q->resume_pending = 0u;
    q->irq_latched = 0u;
    q->last_irq_status = 0u;
    q->dispatch_seq++;
    sched_active_q = qid;
    sched_last_dispatch_q = qid;
    sched_dispatches++;
    sched_order = (sched_order << 4) | (qid & 0xfu);
    sched_rr = qid;
    q->preempt_requested = 0u;
    q->auto_requeue = 0u;
    if (sched_quantum != 0u) {
        q->slice_start = MCU_MMIO(MCU_REG_CYCLE_COUNT);
        q->slice_active = 1u;
        sched_slices++;
    } else {
        q->slice_active = 0u;
    }
}

static int sched_engine_running(u32 eng)
{
    for (u32 i = 0; i < NUM_QUEUES; i++) {
        if (queues[i].state == MCU_QUEUE_RUNNING && queues[i].engine == eng)
            return 1;
    }
    return 0;
}

static int sched_dispatch(void)
{
    if (!sched_enabled)
        return 0;

    /* Fast path: if every READY queue's engine class already has a RUNNING
     * queue, there is nothing this scheduler tick can start. Keeping this
     * check short matters because the firmware scheduler is polled around
     * mailbox service while a long grid runs. */
    u32 running_eng = 0u, ready_eng = 0u;
    for (u32 i = 0u; i < NUM_QUEUES; i++) {
        if (queues[i].state == MCU_QUEUE_RUNNING)
            running_eng |= 1u << (queues[i].engine & 3u);
        else if (queues[i].state == MCU_QUEUE_READY && queues[i].enabled)
            ready_eng |= 1u << (queues[i].engine & 3u);
    }
    if ((ready_eng & ~running_eng) == 0u)
        return 0;

    u32 started_ctx[3];
    u32 nstarted = 0u;
    for (u32 eng = 0u; eng < 3u; eng++) {
        if (sched_engine_running(eng))
            continue;
        u32 best = CP_CTX_NONE;
        u32 best_prio = 0u;
        for (u32 k = 1u; k <= NUM_QUEUES; k++) {
            u32 idx = (sched_rr + k) % NUM_QUEUES;
            struct hw_queue *q = &queues[idx];
            if (q->state != MCU_QUEUE_READY || q->engine != eng || !q->enabled)
                continue;
            if (best == CP_CTX_NONE || q->priority > best_prio) {
                best = idx;
                best_prio = q->priority;
            }
        }
        if (best == CP_CTX_NONE)
            continue;
        struct hw_queue *q = &queues[best];
        if (q->cp_ctx == CP_CTX_NONE) {
            u32 c = sched_alloc_ctx();
            if (c == CP_CTX_NONE)
                continue;
            q->cp_ctx = c;
            sched_cp_owner[c] = best;
            q->resume_pending = 0u;
        } else if (q->cp_ctx < CP_CTX_NUM) {
            sched_cp_owner[q->cp_ctx] = best;
        } else {
            continue;
        }
        started_ctx[nstarted++] = q->cp_ctx;
        sched_start_queue(best, 0u);
    }
    /* Enable every newly dispatched CP context back-to-back after all queue
     * contexts are programmed, so graphics and compute queues become pending
     * in the same window rather than the first queue draining while the
     * second is still being configured. */
    for (u32 i = 0u; i < nstarted; i++) {
        select_ctx(started_ctx[i]);
        MCU_MMIO(MCU_REG_CP_ENABLE) = 1;
    }
    return nstarted != 0u;
}

static int sched_competing_ready(u32 qid)
{
    struct hw_queue *q = &queues[qid];
    int equal = 0;
    for (u32 i = 0u; i < NUM_QUEUES; i++) {
        if (i == qid)
            continue;
        struct hw_queue *o = &queues[i];
        if (o->state != MCU_QUEUE_READY || !o->enabled ||
            o->engine != q->engine)
            continue;
        if (o->priority > q->priority)
            return 2;
        if (o->priority == q->priority)
            equal = 1;
    }
    return equal;
}

static void sched_tick(void)
{
    if (!sched_enabled)
        return;

    u32 changed = 0u;
    for (u32 qid = 0; qid < NUM_QUEUES; qid++) {
        struct hw_queue *q = &queues[qid];
        if (q->state != MCU_QUEUE_RUNNING || q->cp_ctx >= CP_CTX_NUM)
            continue;
        select_ctx(q->cp_ctx);
        u32 st = MCU_MMIO(MCU_REG_CP_STATUS);
        u32 head = MCU_MMIO(MCU_REG_CP_RING_HEAD);
        u32 ack_lo = MCU_MMIO(MCU_REG_CP_FENCE_ACK_LO);
        u32 ack_hi = MCU_MMIO(MCU_REG_CP_FENCE_ACK_HI);
        u32 irq = MCU_MMIO(MCU_REG_CP_IRQ_STATUS);
        u32 pst = MCU_MMIO(MCU_REG_CP_CTX_PREEMPT_STATUS);
        q->last_head = head;
        q->last_fence_lo = ack_lo;
        q->last_fence_hi = ack_hi;
        q->last_irq_status |= irq;
        if ((irq & CP_IRQ_FENCE) != 0u && !q->irq_latched) {
            q->irq_latched = 1u;
            sched_cp_irqs++;
            changed = 1u;
        }

        if ((st & CP_STATUS_FAULT) != 0u) {
            q->fault_code = MCU_MMIO(MCU_REG_CP_FAULT) & 0xffu;
            q->state = MCU_QUEUE_FAULT;
            q->resume_pending = 0u;
            q->preempt_requested = 0u;
            q->auto_requeue = 0u;
            q->slice_active = 0u;
            sched_faults++;
            sched_last_fault_q = qid;
            sched_last_fault_code = q->fault_code;
            MCU_MMIO(MCU_REG_CP_ENABLE) = 0;
            MCU_MMIO(MCU_REG_CP_CLEAR_FAULT) = 1;
            MCU_MMIO(MCU_REG_CP_CTX_RESET) = 1;
            if (sched_cp_owner[q->cp_ctx] == qid)
                sched_cp_owner[q->cp_ctx] = CP_CTX_NONE;
            q->cp_ctx = CP_CTX_NONE;
            if (sched_active_q == qid)
                sched_active_q = CP_CTX_NONE;
            changed = 1u;
        } else if ((pst & 1u) != 0u && q->preempt_requested != 0u) {
            q->preempt_status = pst & 0xffu;
            q->preempt_saved_wg =
                MCU_MMIO(MCU_REG_CP_CTX_SAVED_WG) & 0xffu;
            q->preempt_cycles = MCU_MMIO(MCU_REG_CP_CTX_PREEMPT_CYCLES);
            sched_preemptions++;
            sched_last_preempt_q = qid;
            sched_last_preempt_saved_wg = q->preempt_saved_wg;
            sched_last_preempt_cycles = q->preempt_cycles;
            sched_last_preempt_status = q->preempt_status;
            q->preempt_requested = 0u;
            q->slice_active = 0u;
            if (q->auto_requeue) {
                q->state = MCU_QUEUE_READY;
                q->resume_pending = 1u;
                q->auto_requeue = 0u;
            } else {
                q->state = MCU_QUEUE_PAUSED;
                q->resume_pending = 0u;
            }
            if (sched_active_q == qid)
                sched_active_q = CP_CTX_NONE;
            changed = 1u;
        } else if ((st & CP_STATUS_BUSY) == 0u &&
                   head == q->tail &&
                   queue_fence_reached(q, ack_lo, ack_hi)) {
            q->state = MCU_QUEUE_DONE;
            q->resume_pending = 0u;
            q->preempt_requested = 0u;
            q->auto_requeue = 0u;
            q->slice_active = 0u;
            sched_completions++;
            sched_last_done_q = qid;
            MCU_MMIO(MCU_REG_CP_ENABLE) = 0;
            MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 0;
            if (sched_cp_owner[q->cp_ctx] == qid)
                sched_cp_owner[q->cp_ctx] = CP_CTX_NONE;
            q->cp_ctx = CP_CTX_NONE;
            if (sched_active_q == qid)
                sched_active_q = CP_CTX_NONE;
            changed = 1u;
        } else if ((st & CP_STATUS_BUSY) == 0u &&
                   q->preempt_requested != 0u &&
                   (pst & 0x0cu) != 0u) {
            /* Command-boundary fallback: DRAW and other commands without a
             * mid-command boundary finish the current command, preserve the
             * next ring head, and report deferred/unsupported status. */
            q->preempt_status = pst & 0xffu;
            q->preempt_saved_wg = 0u;
            q->preempt_cycles = MCU_MMIO(MCU_REG_CP_CTX_PREEMPT_CYCLES);
            sched_preempt_deferred++;
            sched_preemptions++;
            sched_last_preempt_q = qid;
            sched_last_preempt_saved_wg = 0u;
            sched_last_preempt_cycles = q->preempt_cycles;
            sched_last_preempt_status = q->preempt_status;
            q->slice_active = 0u;
            q->preempt_requested = 0u;
            if (q->auto_requeue) {
                q->state = MCU_QUEUE_READY;
                q->resume_pending = 1u;
                q->auto_requeue = 0u;
            } else {
                q->state = MCU_QUEUE_PAUSED;
                q->resume_pending = 0u;
            }
            if (sched_active_q == qid)
                sched_active_q = CP_CTX_NONE;
            changed = 1u;
        } else if (sched_quantum != 0u && q->preempt_requested == 0u) {
            u32 now = MCU_MMIO(MCU_REG_CYCLE_COUNT);
            if (!q->slice_active) {
                q->slice_start = now;
                q->slice_active = 1u;
                sched_slices++;
                changed = 1u;
            }
            u32 peer = (u32)sched_competing_ready(qid);
            u32 elapsed = now - q->slice_start;
            int trigger = (peer == 2u);
            if (peer == 1u && elapsed >= sched_quantum) {
                trigger = 1;
                sched_quantum_expiries++;
                changed = 1u;
            } else if (peer == 0u && elapsed >= sched_quantum) {
                q->slice_start = now;
            }
            if (trigger) {
                q->preempt_requested = 1u;
                q->auto_requeue = 1u;
                sched_slice_cycles = elapsed;
                if (elapsed > sched_max_slice_cycles)
                    sched_max_slice_cycles = elapsed;
                MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 1u;
                changed = 1u;
            }
        }
    }
    changed |= (u32)sched_dispatch();
    if (changed)
        sched_publish();
}

static int sched_work_pending(void)
{
    if (!sched_enabled)
        return 0;
    for (u32 i = 0; i < NUM_QUEUES; i++) {
        if (queues[i].state == MCU_QUEUE_READY ||
            queues[i].state == MCU_QUEUE_RUNNING)
            return 1;
    }
    return 0;
}

static void doorbell_publish_last(u32 qid, u32 reason, u32 owner, u32 engine)
{
    db_last = (qid & 0xfu) | ((reason & 0xfu) << 4) |
              ((owner & 0xffu) << 8) | ((engine & 0x3u) << 16);
}

/* Service host/user-mode doorbell MMIO writes latched by the RTL. Each
 * pending queue bit carries the owner token and expected engine class. */
static void doorbell_service(void)
{
    u32 pending = MCU_MMIO(MCU_REG_DOORBELL_PENDING);
    if (pending == 0u)
        return;
    u32 ack_mask = 0u;
    for (u32 bit = 0u; bit < 9u; bit++) {
        u32 mask = 1u << bit;
        if ((pending & mask) == 0u)
            continue;
        MCU_MMIO(MCU_REG_DOORBELL_SEL) = bit;
        u32 info = MCU_MMIO(MCU_REG_DOORBELL_INFO);
        u32 owner = info & 0xffu;
        u32 engine = (info >> 8) & 3u;
        u32 malformed = (info >> 10) & 1u;
        u32 reason = MCU_DB_REASON_OK;
        if (malformed || bit >= NUM_QUEUES) {
            db_faults++;
            reason = MCU_DB_REASON_BAD_BITS;
        } else {
            struct hw_queue *q = &queues[bit];
            if (q->state == MCU_QUEUE_EMPTY)
                reason = MCU_DB_REASON_EMPTY;
            else if (!q->enabled)
                reason = MCU_DB_REASON_DISABLED;
            else if (q->owner != owner)
                reason = MCU_DB_REASON_OWNER;
            else if (engine > MCU_QUEUE_ENGINE_COMPUTE ||
                     q->engine != engine)
                reason = MCU_DB_REASON_ENGINE;
            else if (q->state != MCU_QUEUE_CONFIGURED)
                reason = MCU_DB_REASON_STATE;
            if (reason == MCU_DB_REASON_OK) {
                q->state = MCU_QUEUE_READY;
                sched_submits++;
                db_accepted++;
            } else {
                db_invalid++;
            }
        }
        doorbell_publish_last(bit, reason, owner, engine);
        ack_mask |= mask;
    }
    /* Publish the updated queue/evidence state before clearing the RTL
     * pending bits so a host that sees pending==0 also sees the result. */
    sched_publish();
    MCU_MMIO(MCU_REG_DOORBELL_ACK) = ack_mask;
}

static int queue_size_ok(u32 size)
{
    return size >= 64u && size <= 0x1000000u && (size & (size - 1u)) == 0u;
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

/* ------------------------------------------------ A2 service command spaces
 * Scheduler (0x40..0x4f), power/idle (0x50..0x5f) and boot/update
 * (0x60..0x6f) are isolated opcode spaces. The historical 0x10..0x1e opcodes
 * remain valid aliases so existing hosts/firmware tests keep working. */

static u32 queue_desc_apply(u32 arg, u32 *qerr)
{
    u32 desc = arg & 0x0ffffffcu;
    if ((arg & 3u) != 0u || desc == 0u) {
        *qerr = QERR_DESC;
        return 1;
    }
    u32 id = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_QUEUE_ID);
    u32 base_lo = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_RING_BASE_LO);
    u32 base_hi = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_RING_BASE_HI);
    u32 size = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_RING_SIZE);
    u32 tail = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_TAIL);
    u32 fence_lo = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_FENCE_LO);
    u32 fence_hi = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_FENCE_HI);
    u32 prio = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_PRIORITY);
    u32 flags = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_FLAGS);
    u32 owner = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_OWNER);
    u32 satp_lo = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_PT_SATP_LO);
    u32 satp_hi = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_PT_SATP_HI);
    u32 vmid = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_PT_VMID);
    u32 engine = MCU_APERTURE(desc + 4u * MCU_QUEUE_DESC_ENGINE);

    if (id >= NUM_QUEUES) {
        *qerr = QERR_BAD_ID;
        return 1;
    }
    struct hw_queue *q = &queues[id];
    if (q->state == MCU_QUEUE_RUNNING || q->state == MCU_QUEUE_PAUSED) {
        *qerr = QERR_BUSY;
        return 1;
    }
    if (!queue_size_ok(size)) {
        *qerr = QERR_SIZE;
        return 1;
    }
    if ((base_lo & 0x3fu) != 0u || base_hi > 0xffu) {
        *qerr = QERR_BASE;
        return 1;
    }
    if (prio > 3u) {
        *qerr = QERR_PRIORITY;
        return 1;
    }
    if ((flags & ~(MCU_QUEUE_FLAG_PACKET | MCU_QUEUE_FLAG_PT_ENABLE)) != 0u) {
        *qerr = QERR_FLAGS;
        return 1;
    }
    if (engine > MCU_QUEUE_ENGINE_COMPUTE) {
        *qerr = QERR_ENGINE;
        return 1;
    }
    u32 pt_enable = (flags & MCU_QUEUE_FLAG_PT_ENABLE) != 0u ? 1u : 0u;
    if (pt_enable && (((satp_hi >> 28) & 0xfu) != 8u)) {
        *qerr = QERR_VM;
        return 1;
    }
    u32 packet = (flags & MCU_QUEUE_FLAG_PACKET) != 0u ? 1u : 0u;
    u32 align = packet ? 4u : 16u;
    if ((tail & (align - 1u)) != 0u || tail > size) {
        *qerr = QERR_TAIL;
        return 1;
    }

    q->state = MCU_QUEUE_CONFIGURED;
    q->owner = owner & 0xffu;
    q->base_lo = base_lo;
    q->base_hi = base_hi;
    q->size = size;
    q->tail = tail;
    q->fence_lo = fence_lo;
    q->fence_hi = fence_hi;
    q->priority = prio;
    q->packet_mode = packet;
    q->pt_enable = pt_enable;
    q->satp_lo = satp_lo;
    q->satp_hi = satp_hi;
    q->vmid = vmid & 0xffu;
    q->cp_ctx = CP_CTX_NONE;
    q->resume_pending = 0u;
    q->dispatch_seq = 0u;
    q->fault_code = 0u;
    q->last_head = 0u;
    q->last_fence_lo = 0u;
    q->last_fence_hi = 0u;
    q->last_irq_status = 0u;
    q->preempt_status = 0u;
    q->preempt_saved_wg = 0u;
    q->preempt_cycles = 0u;
    q->irq_latched = 0u;
    q->engine = engine;
    q->enabled = 1u;
    q->slice_start = 0u;
    q->slice_active = 0u;
    q->auto_requeue = 0u;
    q->preempt_requested = 0u;
    *qerr = 0u;
    return 0;
}

static void sched_cmd_config(u32 arg)
{
    u32 qerr = 0u;
    if (queue_desc_apply(arg, &qerr) == 0u) {
        sched_publish();
        respond(0u, 0);
    } else {
        respond(qerr, 1);
    }
}

static void sched_cmd_doorbell(u32 arg)
{
    u32 id = arg & 0xffffu;
    if (id >= NUM_QUEUES) {
        respond(QERR_BAD_ID, 1);
        return;
    }
    struct hw_queue *q = &queues[id];
    if (q->state != MCU_QUEUE_CONFIGURED) {
        respond(QERR_STATE, 1);
        return;
    }
    q->state = MCU_QUEUE_READY;
    sched_submits++;
    sched_publish();
    respond(id, 0);
}

static void sched_cmd_preempt(u32 arg)
{
    u32 id = arg & 0xffffu;
    if (id >= NUM_QUEUES) {
        respond(QERR_BAD_ID, 1);
        return;
    }
    struct hw_queue *q = &queues[id];
    if (q->state != MCU_QUEUE_RUNNING || q->cp_ctx >= CP_CTX_NUM) {
        respond(QERR_STATE, 1);
        return;
    }
    q->preempt_requested = 1u;
    q->auto_requeue = 0u;
    select_ctx(q->cp_ctx);
    MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 1;
    respond(id, 0);
}

static void sched_cmd_resume(u32 arg)
{
    u32 id = arg & 0xffffu;
    if (id >= NUM_QUEUES) {
        respond(QERR_BAD_ID, 1);
        return;
    }
    struct hw_queue *q = &queues[id];
    if (q->state != MCU_QUEUE_PAUSED || q->cp_ctx >= CP_CTX_NUM) {
        respond(QERR_STATE, 1);
        return;
    }
    q->state = MCU_QUEUE_READY;
    q->resume_pending = 1u;
    sched_publish();
    respond(id, 0);
}

static void sched_cmd_reset(u32 arg)
{
    u32 id = arg & 0xffffu;
    if (id >= NUM_QUEUES) {
        respond(QERR_BAD_ID, 1);
        return;
    }
    struct hw_queue *q = &queues[id];
    if (q->cp_ctx < CP_CTX_NUM) {
        select_ctx(q->cp_ctx);
        MCU_MMIO(MCU_REG_CP_ENABLE) = 0;
        MCU_MMIO(MCU_REG_CP_CLEAR_FAULT) = 1;
        MCU_MMIO(MCU_REG_CP_IRQ_CLEAR) = 1;
        MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 0;
        MCU_MMIO(MCU_REG_CP_CTX_RESET) = 1;
        if (sched_cp_owner[q->cp_ctx] == id)
            sched_cp_owner[q->cp_ctx] = CP_CTX_NONE;
    }
    if (sched_active_q == id)
        sched_active_q = CP_CTX_NONE;
    q->state = MCU_QUEUE_EMPTY;
    q->owner = 0u;
    q->base_lo = 0u;
    q->base_hi = 0u;
    q->size = 0u;
    q->tail = 0u;
    q->fence_lo = 0u;
    q->fence_hi = 0u;
    q->priority = 0u;
    q->packet_mode = 0u;
    q->pt_enable = 0u;
    q->satp_lo = 0u;
    q->satp_hi = 0u;
    q->vmid = 0u;
    q->cp_ctx = CP_CTX_NONE;
    q->resume_pending = 0u;
    q->dispatch_seq = 0u;
    q->fault_code = 0u;
    q->last_head = 0u;
    q->last_fence_lo = 0u;
    q->last_fence_hi = 0u;
    q->last_irq_status = 0u;
    q->preempt_status = 0u;
    q->preempt_saved_wg = 0u;
    q->preempt_cycles = 0u;
    q->irq_latched = 0u;
    q->engine = MCU_QUEUE_ENGINE_SHARED;
    q->enabled = 1u;
    q->slice_start = 0u;
    q->slice_active = 0u;
    q->auto_requeue = 0u;
    q->preempt_requested = 0u;
    sched_publish();
    respond(0u, 0);
}

static void sched_cmd_query(u32 arg)
{
    u32 id = arg & 0xffu;
    u32 field = (arg >> 8) & 0xffu;
    if (id >= NUM_QUEUES) {
        respond(QERR_BAD_ID, 1);
        return;
    }
    struct hw_queue *q = &queues[id];
    u32 val = 0u;
    if (field == MCU_QUEUE_QUERY_STATUS) {
        val = (q->state & 0xfu) |
              ((q->cp_ctx & 0xfu) << 4) |
              ((q->priority & 0x3u) << 8) |
              ((q->packet_mode & 1u) << 10) |
              ((q->pt_enable & 1u) << 11) |
              ((q->fault_code & 0xffu) << 12) |
              ((q->dispatch_seq & 0xffu) << 20) |
              ((q->resume_pending & 1u) << 28) |
              ((q->engine & 0x3u) << 29);
    } else if (field == MCU_QUEUE_QUERY_FENCE_LO) {
        val = q->last_fence_lo;
    } else if (field == MCU_QUEUE_QUERY_IRQ) {
        val = (q->last_irq_status & 0xfu) |
              ((q->fault_code & 0xffu) << 8) |
              ((q->state & 0xfu) << 16);
    } else if (field == MCU_QUEUE_QUERY_PREEMPT) {
        val = (q->preempt_status & 0xffu) |
              ((q->preempt_saved_wg & 0xffu) << 8) |
              ((q->preempt_cycles & 0xffffu) << 16);
    } else if (field == 4u) {
        val = q->preempt_cycles;
    } else {
        respond(QERR_DESC, 1);
        return;
    }
    respond(val, 0);
}

static void sched_cmd_mode(u32 arg)
{
    if ((arg & 1u) == 0u) {
        if (sched_active_q != CP_CTX_NONE) {
            respond(QERR_BUSY, 1);
            return;
        }
        for (u32 i = 0; i < NUM_QUEUES; i++) {
            if (queues[i].state == MCU_QUEUE_RUNNING ||
                queues[i].state == MCU_QUEUE_PAUSED) {
                respond(QERR_BUSY, 1);
                return;
            }
        }
        sched_enabled = 0u;
    } else {
        sched_enabled = 1u;
    }
    if ((arg & 2u) != 0u)
        sched_clear_stats();
    sched_publish();
    respond(sched_enabled, 0);
}

static void sched_cmd_quantum(u32 arg)
{
    sched_quantum = arg;
    sched_publish();
    respond(sched_quantum, 0);
}

static void handle_sched_command(u32 op, u32 arg)
{
    switch (op) {
    case MCU_CMD_SCHED_CONFIG:
        sched_cmd_config(arg);
        break;
    case MCU_CMD_SCHED_DOORBELL:
        sched_cmd_doorbell(arg);
        break;
    case MCU_CMD_SCHED_PREEMPT:
        sched_cmd_preempt(arg);
        break;
    case MCU_CMD_SCHED_QUERY:
        sched_cmd_query(arg);
        break;
    case MCU_CMD_SCHED_RESET:
        sched_cmd_reset(arg);
        break;
    case MCU_CMD_SCHED_MODE:
        sched_cmd_mode(arg);
        break;
    case MCU_CMD_SCHED_STATUS:
        respond(sched_pack_state(), 0);
        break;
    case MCU_CMD_SCHED_RESUME:
        sched_cmd_resume(arg);
        break;
    case MCU_CMD_SCHED_QUANTUM:
        sched_cmd_quantum(arg);
        break;
    default:
        respond(0xdead0000u | op, 1);
        break;
    }
}

static void handle_power_command(u32 op, u32 arg)
{
    switch (op) {
    case MCU_CMD_PWR_CTL:
        MCU_MMIO(MCU_REG_PWR_CTL) = arg;
        respond(arg, 0);
        break;
    case MCU_CMD_PWR_STATUS: {
        u32 pctl = MCU_MMIO(MCU_REG_PWR_CTL);
        u32 state = MCU_MMIO(MCU_REG_PWR_STATE) & 1u;
        respond((pctl & 0xffffu) | (state << 16) | ((irq_mode & 1u) << 17),
                0);
        break;
    }
    case MCU_CMD_PWR_IRQ_MODE:
        irq_mode = arg & 1u;
        if (irq_mode)
            irq_enable();
        respond(irq_mode, 0);
        break;
    default:
        respond(0xdead0000u | op, 1);
        break;
    }
}

static void do_update_check(u32 arg)
{
    u32 hdr = arg & 0x0ffffffcu;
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
}

static void handle_boot_command(u32 op, u32 arg)
{
    switch (op) {
    case MCU_CMD_SVC_BOOT_INFO:
        respond(boot_info, 0);
        break;
    case MCU_CMD_SVC_UPDATE_CHECK:
        do_update_check(arg);
        break;
    default:
        respond(0xdead0000u | op, 1);
        break;
    }
}


/* ------------------------------------ A1c kernel command interface ring
 * The host configures a 64-byte-aligned power-of-two control ring through the
 * kernel service mailbox (0x70..0x73), stages 16-byte control records and
 * rings the control doorbell. The firmware processes records in the main
 * scheduler loop and applies engine/queue/ring control operations to the
 * same hardware queue-descriptor table the A2 scheduler owns, including
 * independent graphics/compute engine classes and per-queue owner checks.
 * A malformed record latches a fault without advancing the ring head; the
 * host repairs the record and clears the fault to resume. */
static u32 kcmd_pending_work(void)
{
    return kcmd_configured && !kcmd_fault_latched &&
           (kcmd_head != kcmd_tail);
}

static void kcmd_fault_set(u32 code, u32 op, u32 qid, u32 off)
{
    kcmd_fault_latched = 1u;
    kcmd_faults++;
    kcmd_last_fault = code;
    kcmd_last_op = op;
    kcmd_last_qid = qid;
    kcmd_fault_off = off;
    kcmd_publish();
}

static u32 kcmd_map_qerr(u32 qerr)
{
    switch (qerr) {
    case QERR_BAD_ID:  return KCMD_ERR_QID;
    case QERR_SIZE:
    case QERR_BASE:
    case QERR_TAIL:    return KCMD_ERR_RING;
    case QERR_ENGINE:  return KCMD_ERR_ENGINE;
    case QERR_VM:      return KCMD_ERR_VM;
    case QERR_BUSY:    return KCMD_ERR_STATE;
    case QERR_STATE:   return KCMD_ERR_STATE;
    default:           return KCMD_ERR_CMD;
    }
}

static void kcmd_ring_config(u32 arg, u32 *err)
{
    u32 desc = arg & 0x0ffffffcu;
    if ((arg & 3u) != 0u || desc == 0u || (arg & 0xf0000000u) != 0u) {
        *err = KCMD_ERR_ADDR;
        return;
    }
    u32 base_lo = MCU_APERTURE(desc + 4u * KCMD_RING_CTL_BASE_LO);
    u32 base_hi = MCU_APERTURE(desc + 4u * KCMD_RING_CTL_BASE_HI);
    u32 size = MCU_APERTURE(desc + 4u * KCMD_RING_CTL_SIZE);
    u32 tail = MCU_APERTURE(desc + 4u * KCMD_RING_CTL_TAIL);
    if ((base_lo & 0x3fu) != 0u || base_lo == 0u || base_hi != 0u ||
        !queue_size_ok(size) || base_lo > 0x10000000u - size) {
        *err = KCMD_ERR_RING;
        return;
    }
    if ((tail & 0xfu) != 0u || tail > size) {
        *err = KCMD_ERR_RING;
        return;
    }
    kcmd_configured = 1u;
    kcmd_base_lo = base_lo;
    kcmd_base_hi = base_hi;
    kcmd_size = size;
    kcmd_head = 0u;
    kcmd_tail = tail;
    kcmd_fault_latched = 0u;
    kcmd_last_fault = 0u;
    kcmd_last_op = 0u;
    kcmd_last_qid = 0u;
    kcmd_fault_off = 0u;
    *err = KCMD_ERR_NONE;
    kcmd_publish();
}

static u32 kcmd_pack_qstatus(const struct hw_queue *q)
{
    return (q->state & 0xfu) |
           ((q->cp_ctx & 0xfu) << 4) |
           ((q->engine & 0x3u) << 8) |
           ((q->priority & 0x3u) << 10) |
           ((q->packet_mode & 1u) << 12) |
           ((q->pt_enable & 1u) << 13) |
           ((q->enabled & 1u) << 14) |
           ((q->resume_pending & 1u) << 15) |
           ((q->fault_code & 0xffu) << 16) |
           ((q->dispatch_seq & 0xffu) << 24);
}

static void kcmd_poll(void)
{
    if (!kcmd_pending_work())
        return;
    u32 budget = 8u;
    while (budget-- > 0u && kcmd_pending_work()) {
        u32 off = kcmd_head & (kcmd_size - 1u);
        u32 base = kcmd_base_lo + off;
        u32 w0 = MCU_APERTURE(base + 0u);
        u32 arg0 = MCU_APERTURE(base + 4u);
        u32 plo = MCU_APERTURE(base + 8u);
        u32 phi = MCU_APERTURE(base + 12u);
        u32 op = w0 & 0xffffu;
        u32 flags = (w0 >> 16) & 0xffffu;
        u32 owner = flags & 0xffu;
        u32 qerr = KCMD_ERR_NONE;
        u32 done = 1u;
        u32 qid = 0xffffu;
        if ((flags & 0xff00u) != 0u) {
            kcmd_fault_set(KCMD_ERR_CMD, op, 0u, off);
            break;
        }
        if (op == KCMD_OP_NOP) {
            qid = 0xffu;
        } else if (op == KCMD_OP_QUEUE_CONFIG) {
            if (phi != 0u || (plo & 3u) != 0u || plo == 0u ||
                plo >= 0x10000000u) {
                kcmd_fault_set(KCMD_ERR_ADDR, op, 0u, off);
                break;
            }
            u32 dqid = MCU_APERTURE(plo + 4u * MCU_QUEUE_DESC_QUEUE_ID);
            u32 downer = MCU_APERTURE(plo + 4u * MCU_QUEUE_DESC_OWNER);
            qid = dqid & 0xffu;
            if (dqid >= NUM_QUEUES) {
                kcmd_fault_set(KCMD_ERR_QID, op, qid, off);
                break;
            }
            if ((downer & 0xffu) != owner) {
                kcmd_fault_set(KCMD_ERR_PERM, op, qid, off);
                break;
            }
            u32 rc = queue_desc_apply(plo, &qerr);
            if (rc != 0u) {
                kcmd_fault_set(kcmd_map_qerr(qerr), op, qid, off);
                break;
            }
            sched_publish();
        } else if (op == KCMD_OP_QUEUE_ENABLE ||
                   op == KCMD_OP_QUEUE_DISABLE ||
                   op == KCMD_OP_QUEUE_DOORBELL ||
                   op == KCMD_OP_QUEUE_PREEMPT ||
                   op == KCMD_OP_QUEUE_RESET ||
                   op == KCMD_OP_QUEUE_QUERY) {
            u32 id = arg0 & 0xffu;
            qid = id;
            if (id >= NUM_QUEUES) {
                kcmd_fault_set(KCMD_ERR_QID, op, qid, off);
                break;
            }
            struct hw_queue *q = &queues[id];
            if ((q->owner & 0xffu) != owner) {
                kcmd_fault_set(KCMD_ERR_PERM, op, qid, off);
                break;
            }
            if (op == KCMD_OP_QUEUE_ENABLE) {
                if (q->state == MCU_QUEUE_EMPTY ||
                    q->state == MCU_QUEUE_FAULT) {
                    kcmd_fault_set(KCMD_ERR_STATE, op, qid, off);
                    break;
                }
                q->enabled = 1u;
                sched_publish();
            } else if (op == KCMD_OP_QUEUE_DISABLE) {
                if (q->state == MCU_QUEUE_RUNNING ||
                    q->state == MCU_QUEUE_PAUSED) {
                    kcmd_fault_set(KCMD_ERR_STATE, op, qid, off);
                    break;
                }
                q->enabled = 0u;
                sched_publish();
            } else if (op == KCMD_OP_QUEUE_DOORBELL) {
                if (!q->enabled ||
                    (q->state != MCU_QUEUE_CONFIGURED &&
                     q->state != MCU_QUEUE_READY)) {
                    kcmd_fault_set(KCMD_ERR_STATE, op, qid, off);
                    break;
                }
                if (phi != 0u) {
                    kcmd_fault_set(KCMD_ERR_RING, op, qid, off);
                    break;
                }
                u32 tail = plo;
                u32 align = q->packet_mode ? 4u : 16u;
                if ((tail & (align - 1u)) != 0u || tail > q->size) {
                    kcmd_fault_set(KCMD_ERR_RING, op, qid, off);
                    break;
                }
                q->tail = tail;
                q->state = MCU_QUEUE_READY;
                sched_submits++;
                sched_publish();
            } else if (op == KCMD_OP_QUEUE_PREEMPT) {
                if (q->state != MCU_QUEUE_RUNNING ||
                    q->cp_ctx >= CP_CTX_NUM) {
                    kcmd_fault_set(KCMD_ERR_STATE, op, qid, off);
                    break;
                }
                q->preempt_requested = 1u;
                q->auto_requeue = 0u;
                select_ctx(q->cp_ctx);
                MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 1u;
            } else if (op == KCMD_OP_QUEUE_RESET) {
                if (q->cp_ctx < CP_CTX_NUM) {
                    select_ctx(q->cp_ctx);
                    MCU_MMIO(MCU_REG_CP_ENABLE) = 0;
                    MCU_MMIO(MCU_REG_CP_CLEAR_FAULT) = 1;
                    MCU_MMIO(MCU_REG_CP_IRQ_CLEAR) = 1;
                    MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 0;
                    MCU_MMIO(MCU_REG_CP_CTX_RESET) = 1;
                    if (sched_cp_owner[q->cp_ctx] == id)
                        sched_cp_owner[q->cp_ctx] = CP_CTX_NONE;
                }
                if (sched_active_q == id)
                    sched_active_q = CP_CTX_NONE;
                q->state = MCU_QUEUE_EMPTY;
                q->owner = 0u;
                q->base_lo = 0u;
                q->base_hi = 0u;
                q->size = 0u;
                q->tail = 0u;
                q->fence_lo = 0u;
                q->fence_hi = 0u;
                q->priority = 0u;
                q->packet_mode = 0u;
                q->pt_enable = 0u;
                q->satp_lo = 0u;
                q->satp_hi = 0u;
                q->vmid = 0u;
                q->cp_ctx = CP_CTX_NONE;
                q->resume_pending = 0u;
                q->dispatch_seq = 0u;
                q->fault_code = 0u;
                q->last_head = 0u;
                q->last_fence_lo = 0u;
                q->last_fence_hi = 0u;
                q->last_irq_status = 0u;
                q->preempt_status = 0u;
                q->preempt_saved_wg = 0u;
                q->preempt_cycles = 0u;
                q->irq_latched = 0u;
                q->engine = MCU_QUEUE_ENGINE_SHARED;
                q->enabled = 1u;
                q->slice_start = 0u;
                q->slice_active = 0u;
                q->auto_requeue = 0u;
                q->preempt_requested = 0u;
                sched_publish();
            } else { /* KCMD_OP_QUEUE_QUERY */
                if (phi != 0u || (plo != 0u &&
                    ((plo & 3u) != 0u || plo >= 0x10000000u))) {
                    kcmd_fault_set(KCMD_ERR_ADDR, op, qid, off);
                    break;
                }
                if (plo != 0u)
                    MCU_APERTURE(plo) = kcmd_pack_qstatus(q);
            }
        } else {
            done = 0u;
            kcmd_fault_set(KCMD_ERR_CMD, op, 0u, off);
            break;
        }
        (void)done;
        if (qerr != KCMD_ERR_NONE) {
            kcmd_fault_set(kcmd_map_qerr(qerr), op, qid, off);
            break;
        }
        kcmd_last_op = op;
        kcmd_last_qid = (qid == 0xffffu) ? 0xffu : (qid & 0xffu);
        kcmd_cmds++;
        kcmd_head += 16u;
        kcmd_publish();
    }
    kcmd_publish();
}

static void handle_kcmd_command(u32 op, u32 arg)
{
    if (op == MCU_CMD_KCMD_RING_CTL) {
        u32 err = KCMD_ERR_NONE;
        kcmd_ring_config(arg, &err);
        respond(err, err == KCMD_ERR_NONE ? 0 : 1);
    } else if (op == MCU_CMD_KCMD_DOORBELL) {
        if (!kcmd_configured) {
            respond(KCMD_ERR_RING, 1);
            return;
        }
        if ((arg & 0xfu) != 0u || arg < kcmd_head ||
            (arg - kcmd_head) > kcmd_size) {
            respond(KCMD_ERR_RING, 1);
            return;
        }
        kcmd_tail = arg;
        kcmd_doorbells++;
        kcmd_publish();
        respond(arg, 0);
    } else if (op == MCU_CMD_KCMD_CLEAR_FAULT) {
        kcmd_fault_latched = 0u;
        kcmd_last_fault = 0u;
        kcmd_fault_off = 0u;
        kcmd_publish();
        respond(0u, 0);
    } else if (op == MCU_CMD_KCMD_QUERY) {
        u32 field = arg;
        u32 val = 0u;
        if (field == 0u) {
            val = (kcmd_configured & 1u) |
                  (((kcmd_head != kcmd_tail) ? 1u : 0u) << 1) |
                  ((kcmd_fault_latched & 1u) << 2) |
                  ((kcmd_last_fault & 0xffu) << 8) |
                  ((kcmd_last_op & 0xffu) << 16) |
                  ((kcmd_last_qid & 0xffu) << 24);
        } else if (field == 1u) {
            val = kcmd_head;
        } else if (field == 2u) {
            val = kcmd_tail;
        } else if (field == 3u) {
            val = kcmd_doorbells;
        } else if (field == 4u) {
            val = kcmd_cmds;
        } else if (field == 5u) {
            val = kcmd_faults;
        } else if (field == 6u) {
            val = (kcmd_last_fault & 0xffu) |
                  ((kcmd_last_op & 0xffu) << 8) |
                  ((kcmd_last_qid & 0xffu) << 16);
        } else if (field == 7u) {
            val = kcmd_fault_off;
        } else {
            respond(0xdead0000u | op, 1);
            return;
        }
        respond(val, 0);
    } else {
        respond(0xdead0000u | op, 1);
    }
}

static void handle_command(u32 ctl)
{
    u32 arg = mbox_arg;
    u32 op = (ctl >> 8) & 0xffu;

    if (op >= MCU_CMD_SCHED_CONFIG && op <= 0x4fu) {
        handle_sched_command(op, arg);
        return;
    }
    if (op >= MCU_CMD_PWR_CTL && op <= 0x5fu) {
        handle_power_command(op, arg);
        return;
    }
    if (op >= MCU_CMD_SVC_BOOT_INFO && op <= 0x6fu) {
        handle_boot_command(op, arg);
        return;
    }
    if (op >= MCU_CMD_KCMD_RING_CTL && op <= 0x7fu) {
        handle_kcmd_command(op, arg);
        return;
    }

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

    case MCU_CMD_UPDATE_CHECK:
        /* Safe-boot handshake, not a live SRAM update: validate a staged image
         * header in GPU memory, latch the verdict/len, and let the host reset
         * and reload through the existing RAM window only when accepted. */
        do_update_check(arg);
        break;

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
    sched_init();
    kcmd_publish();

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
        u32 sched_busy = (u32)sched_work_pending();
        u32 kcmd_work = kcmd_pending_work();
        u32 db_work = MCU_MMIO(MCU_REG_DOORBELL_PENDING);

        if ((ctl & 1u) || preempt || cpirq || cpbusy || sched_busy ||
            kcmd_work || db_work) {
            quiet = 0;
            /* A polled wake: the RTL counted the event, now leave idle. */
            if ((MCU_MMIO(MCU_REG_PWR_CTL) & 1u) &&
                (MCU_MMIO(MCU_REG_PWR_STATE) & 1u))
                MCU_MMIO(MCU_REG_PWR_STATE) = 0;

            /* Process kernel-interface ring control commands, then advance
             * queue completion/preemption before draining sticky CP IRQ
             * status so the scheduler observes the fence event. */
            kcmd_poll();
            doorbell_service();
            if (sched_enabled)
                sched_tick();
            if (irq_mode) {
                /* The core takes the IRQ; the poll loop must not consume the
                 * same command (that would lose the reply ordering). */
                delay(50);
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
                kcmd_poll();
                doorbell_service();
                if (sched_enabled)
                    sched_tick();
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
                    if (MCU_MMIO(MCU_REG_DOORBELL_PENDING) != 0u)
                        break;
                    if (sched_work_pending() || kcmd_pending_work())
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

        delay(50);
        heartbeat++;
        put_heartbeat();
    }
}
