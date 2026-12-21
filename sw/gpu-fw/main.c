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
    /* Hot 32-bit fields first, then packed 8-bit metadata to keep the
     * firmware-owned eight-slot table compact in the 16 KiB SRAM. */
    u32 base_lo;
    u32 base_hi;
    u32 size;
    u32 tail;
    u32 fence_lo;
    u32 fence_hi;
    u32 satp_lo;
    u32 satp_hi;
    u32 last_head;
    u32 last_fence_lo;
    u32 last_fence_hi;
    u32 preempt_cycles;
    u32 slice_start;
    unsigned char state;
    unsigned char owner;
    unsigned char priority;
    unsigned char packet_mode;
    unsigned char pt_enable;
    unsigned char vmid;
    unsigned char cp_ctx;
    unsigned char resume_pending;
    unsigned char dispatch_seq;
    unsigned char fault_code;
    unsigned char last_irq_status;
    unsigned char preempt_status;
    unsigned char preempt_saved_wg;
    unsigned char irq_latched;
    unsigned char engine;
    unsigned char enabled;
    unsigned char slice_active;
    unsigned char auto_requeue;
    unsigned char preempt_requested;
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
static u32 sched_last_fault_q;
static u32 sched_last_fault_code;
static u32 sched_last_preempt_q;
static u32 sched_last_preempt_saved_wg;
static u32 sched_last_preempt_status;
/* Published evidence mirrors grouped in host register order so publish and
 * clear-stats are compact loops instead of dozens of individual MMIO stores.
 * The macros keep the rest of the firmware source readable. */
enum {
    A2B_QUANTUM_E = 0, A2B_SLICES_E, A2B_QEXP_E, A2B_SLICE_CYC_E,
    A2B_MAX_SLICE_E, A2B_DEFERRED_E, A2B_DB_ACC_E, A2B_DB_INV_E,
    A2B_DB_FLT_E, A2B_DB_LAST_E, A2B_NUM_REGS
};
static u32 sched_a2b[A2B_NUM_REGS];
#define sched_quantum             sched_a2b[A2B_QUANTUM_E]
#define sched_slices              sched_a2b[A2B_SLICES_E]
#define sched_quantum_expiries    sched_a2b[A2B_QEXP_E]
#define sched_slice_cycles        sched_a2b[A2B_SLICE_CYC_E]
#define sched_max_slice_cycles    sched_a2b[A2B_MAX_SLICE_E]
#define sched_preempt_deferred    sched_a2b[A2B_DEFERRED_E]
#define db_accepted               sched_a2b[A2B_DB_ACC_E]
#define db_invalid                sched_a2b[A2B_DB_INV_E]
#define db_faults                 sched_a2b[A2B_DB_FLT_E]
#define db_last                   sched_a2b[A2B_DB_LAST_E]
enum {
    SR_STATE_E = 0, SR_SUBMITS_E, SR_DISPATCHES_E, SR_COMPLETIONS_E,
    SR_PREEMPTIONS_E, SR_FAULTS_E, SR_QSTATE_E, SR_ORDER_E, SR_CP_IRQS_E,
    SR_LAST_FAULT_E, SR_PREEMPT_INFO_E, SR_PREEMPT_CYCLES_E, SR_NUM_REGS
};
static u32 sched_regs[SR_NUM_REGS];
#define sched_submits             sched_regs[SR_SUBMITS_E]
#define sched_dispatches          sched_regs[SR_DISPATCHES_E]
#define sched_completions         sched_regs[SR_COMPLETIONS_E]
#define sched_preemptions         sched_regs[SR_PREEMPTIONS_E]
#define sched_faults              sched_regs[SR_FAULTS_E]
#define sched_order               sched_regs[SR_ORDER_E]
#define sched_cp_irqs             sched_regs[SR_CP_IRQS_E]
#define sched_last_preempt_cycles sched_regs[SR_PREEMPT_CYCLES_E]

/* A1c kernel command-interface ring state (firmware-owned control queue).
 * Published registers live in host-window order for a single publish loop. */
enum {
    KR_STATE_E = 0, KR_HEAD_E, KR_TAIL_E, KR_DOORBELLS_E, KR_CMDS_E,
    KR_FAULTS_E, KR_LAST_FAULT_E, KR_FAULT_OFF_E, KR_ENGINE_E,
    KR_RING_BASE_E, KR_RING_SIZE_E, KR_LAST_QID_E, KR_NUM_REGS
};
static u32 kcmd_regs[KR_NUM_REGS];
static u32 kcmd_configured;
static u32 kcmd_fault_latched;
static u32 kcmd_last_fault;
static u32 kcmd_last_op;
static u32 kcmd_last_qid;
#define kcmd_head       kcmd_regs[KR_HEAD_E]
#define kcmd_tail       kcmd_regs[KR_TAIL_E]
#define kcmd_doorbells  kcmd_regs[KR_DOORBELLS_E]
#define kcmd_cmds       kcmd_regs[KR_CMDS_E]
#define kcmd_faults     kcmd_regs[KR_FAULTS_E]
#define kcmd_fault_off  kcmd_regs[KR_FAULT_OFF_E]
#define kcmd_base_lo    kcmd_regs[KR_RING_BASE_E]
#define kcmd_size       kcmd_regs[KR_RING_SIZE_E]

/* A2c firmware packet-producer evidence (published through the A2C window). */
enum {
    PKT_JOBS_E = 0, PKT_BUILT_E, PKT_DWORDS_E, PKT_LAST_E, PKT_TAIL_E,
    PKT_HEAD_E, PKT_BASE_E, PKT_BYTES_E, PKT_FENCE_E, PKT_NUM_REGS
};
static u32 sched_pkt[PKT_NUM_REGS];
#define pkt_jobs   sched_pkt[PKT_JOBS_E]
#define pkt_built  sched_pkt[PKT_BUILT_E]
#define pkt_dwords sched_pkt[PKT_DWORDS_E]
#define pkt_last   sched_pkt[PKT_LAST_E]
#define pkt_tail   sched_pkt[PKT_TAIL_E]
#define pkt_head   sched_pkt[PKT_HEAD_E]
#define pkt_base   sched_pkt[PKT_BASE_E]
#define pkt_bytes  sched_pkt[PKT_BYTES_E]
#define pkt_fence  sched_pkt[PKT_FENCE_E]

/* A2d queue-state persistence restore evidence and device-memory completion
 * queue state. The persistent slot storage itself is modelled in MCU-surviving
 * RTL registers behind MCU_REG_PERSIST_SLOT_BASE; the firmware saves each
 * queue slot on mutation and restores/validates the table at boot. */
enum {
    CQ_BASE_LO_E = 0, CQ_BASE_HI_E, CQ_SIZE_E, CQ_ENTRY_E, CQ_TAIL_E,
    CQ_COUNT_E, CQ_SEQ_E, CQ_FAULTS_E, CQ_STATUS_E, CQ_LAST_FAULT_E,
    CQ_LAST_RECORD_E, CQ_NUM_REGS
};
static u32 cq[CQ_NUM_REGS];
static u32 hw_cq_pending;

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
static void hw_cq_wait_drain(void);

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

/* --------------------------------------------------------- A2c SHA-256
 * Compact one-shot SHA-256 over `len` bytes at GPU address `addr` (len must
 * be 4-byte aligned; payload max 16 KiB). Output words are the standard
 * SHA-256 digest words (big-endian byte significance). This is a real hash
 * gate in the firmware image, not a checksum; it has no hardware root of
 * trust and no live-SRAM update claim. */
static const u32 sha_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcFu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};
static const u32 sha_iv[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};
static u32 sha_rr(u32 x, u32 n) { return (x >> n) | (x << (32u - n)); }
static __attribute__((noinline)) u32 sha_bswap(u32 x)
{
    return (x << 24) | ((x & 0xff00u) << 8) | ((x >> 8) & 0xff00u) |
           (x >> 24);
}
static void sha_comp(u32 *h, u32 *w)
{
    u32 a = h[0], b = h[1], c = h[2], d = h[3];
    u32 e = h[4], f = h[5], g = h[6], q = h[7];
    for (u32 i = 0; i < 64u; i++) {
        u32 x;
        if (i < 16u) {
            x = w[i];
        } else {
            u32 w15 = w[(i - 15u) & 15u], w2 = w[(i - 2u) & 15u];
            u32 s0 = sha_rr(w15, 7) ^ sha_rr(w15, 18) ^ (w15 >> 3);
            u32 s1 = sha_rr(w2, 17) ^ sha_rr(w2, 19) ^ (w2 >> 10);
            x = w[i & 15u] = w[(i - 16u) & 15u] + s0 +
                w[(i - 7u) & 15u] + s1;
        }
        u32 t1 = q + (sha_rr(e, 6) ^ sha_rr(e, 11) ^ sha_rr(e, 25)) +
                 ((e & f) ^ (~e & g)) + sha_k[i] + x;
        u32 t2 = (sha_rr(a, 2) ^ sha_rr(a, 13) ^ sha_rr(a, 22)) +
                 ((a & b) ^ (a & c) ^ (b & c));
        q = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += q;
}
static void sha256(u32 addr, u32 len, u32 *out)
{
    u32 h[8], w[16];
    for (u32 i = 0; i < 8u; i++)
        h[i] = sha_iv[i];
    u32 n = len >> 6, rem = len & 63u;
    for (u32 b = 0; b < n; b++) {
        for (u32 i = 0; i < 16u; i++)
            w[i] = sha_bswap(MCU_APERTURE(addr + (b << 6) + (i << 2)));
        sha_comp(h, w);
    }
    for (u32 i = 0; i < 16u; i++)
        w[i] = 0u;
    for (u32 i = 0; i < (rem >> 2); i++)
        w[i] = sha_bswap(MCU_APERTURE(addr + (n << 6) + (i << 2)));
    w[rem >> 2] = 0x80000000u;
    if (rem >= 56u) {
        sha_comp(h, w);
        for (u32 i = 0; i < 16u; i++)
            w[i] = 0u;
    }
    w[15] = len << 3;
    sha_comp(h, w);
    for (u32 i = 0; i < 8u; i++)
        out[i] = h[i];
}

/* ---------------------------------------------------------------- G4.5 IOMMU
 * Write one 8-byte Sv39 PTE (the upper word is reserved/zero here).
 * The aperture adapter turns a 32-bit store into a strobed line beat, so two
 * stores update the two halves atomically enough for the single-threaded
 * firmware (no walker is using the table while it is built). */
static __attribute__((noinline)) void pte_write(u32 addr, u32 lo)
{
    MCU_APERTURE(addr) = lo;
    MCU_APERTURE(addr + 4u) = 0u;
}

static __attribute__((noinline)) void iommu_set_base(u32 base)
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
    hw_cq_wait_drain();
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
    kcmd_regs[KR_STATE_E] = (kcmd_configured & 1u) |
                (((kcmd_head != kcmd_tail) ? 1u : 0u) << 1) |
                ((kcmd_fault_latched & 1u) << 2) |
                ((active_eng & 0xfu) << 4) |
                ((active_q & 0xffu) << 8);
    kcmd_regs[KR_LAST_FAULT_E] =
        (kcmd_last_fault & 0xffu) | ((kcmd_last_op & 0xffu) << 8) |
        ((kcmd_last_qid & 0xffu) << 16);
    kcmd_regs[KR_ENGINE_E] =
        (active_sh & 0xffu) | ((active_gf & 0xffu) << 8) |
        ((active_cp & 0xffu) << 16);
    kcmd_regs[KR_LAST_QID_E] =
        (kcmd_last_qid & 0xffu) | ((kcmd_last_op & 0xffu) << 8);
    /* Tail/counters/fault evidence first, packed state next and head last so
     * a host polling KCMD_HEAD observes the complete record result. */
    volatile u32 *dst = &MCU_MMIO(MCU_REG_KCMD_STATE);
    dst[2] = kcmd_regs[2]; dst[3] = kcmd_regs[3];
    dst[4] = kcmd_regs[4]; dst[5] = kcmd_regs[5];
    dst[6] = kcmd_regs[6]; dst[7] = kcmd_regs[7];
    dst[8] = kcmd_regs[8]; dst[9] = kcmd_regs[9];
    dst[10] = kcmd_regs[10]; dst[11] = kcmd_regs[11];
    dst[0] = kcmd_regs[0];
    dst[1] = kcmd_regs[1];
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
    /* Fill the packed scheduler registers, then publish each contiguous
     * window in one loop: A2b mirrors, packet evidence, scheduler mirrors
     * (state/qstate last within that window). Head/state ordering inside each
     * window still publishes the packed state after the counters it refers
     * to. */
    sched_regs[SR_STATE_E] = sched_pack_state();
    sched_regs[SR_QSTATE_E] = sched_pack_qstate();
    sched_regs[SR_LAST_FAULT_E] =
        (sched_last_fault_q & 0xffu) |
        ((sched_last_fault_code & 0xffu) << 8);
    sched_regs[SR_PREEMPT_INFO_E] =
        (sched_last_preempt_q & 0xffu) |
        ((sched_last_preempt_saved_wg & 0xffu) << 8) |
        ((sched_last_preempt_status & 0xffu) << 16);
    /* Two-way unrolled loops keep the compact array publication while
     * avoiding the per-word loop overhead that would otherwise lengthen the
     * scheduler tick between dispatch and time-slice accounting. */
    /* Publish each contiguous window with unrolled stores (source arrays are
     * contiguous, so the compiler uses one base register and keeps the
     * scheduler tick short). Packed state/qstate words are written after the
     * raw evidence so a host polling QSTATE never observes stale counters. */
    volatile u32 *dst = &MCU_MMIO(MCU_REG_A2B_SCHED_QUANTUM);
    for (u32 i = 0; i < A2B_NUM_REGS; i++)
        dst[i] = sched_a2b[i];
    dst = &MCU_MMIO(MCU_REG_PKT_JOBS);
    for (u32 i = 0; i < PKT_NUM_REGS; i++)
        dst[i] = sched_pkt[i];
    dst = &MCU_MMIO(MCU_REG_SCHED_SUBMITS);
    for (u32 i = 0; i < 5u; i++)
        dst[i] = sched_regs[i];
    dst = &MCU_MMIO(MCU_REG_SCHED_ORDER);
    dst[0] = sched_regs[SR_ORDER_E];
    dst[1] = sched_regs[SR_CP_IRQS_E];
    dst = &MCU_MMIO(MCU_REG_SCHED_LAST_FAULT);
    for (u32 i = 0; i < 3u; i++)
        dst[i] = sched_regs[SR_LAST_FAULT_E + i];
    dst = &MCU_MMIO(MCU_REG_SCHED_STATE);
    dst[0] = sched_regs[SR_STATE_E];
    dst[6] = sched_regs[SR_QSTATE_E];
    kcmd_publish();
}

static void sched_clear_stats(void)
{
    for (u32 i = 0; i < SR_NUM_REGS; i++)
        sched_regs[i] = 0u;
    for (u32 i = 1; i < A2B_NUM_REGS; i++)
        sched_a2b[i] = 0u;
    for (u32 i = 0; i < PKT_NUM_REGS; i++)
        sched_pkt[i] = 0u;
    sched_last_done_q = CP_CTX_NONE;
    sched_last_dispatch_q = CP_CTX_NONE;
    sched_last_fault_q = CP_CTX_NONE;
    sched_last_fault_code = 0u;
    sched_last_preempt_q = CP_CTX_NONE;
    sched_last_preempt_saved_wg = 0u;
    sched_last_preempt_status = 0u;
    for (u32 i = 0; i < NUM_QUEUES; i++)
        queues[i].dispatch_seq = 0u;
}

static int queue_size_ok(u32 size)
{
    return size >= 64u && size <= 0x1000000u && (size & (size - 1u)) == 0u;
}

static void queue_clear(struct hw_queue *q)
{
    u32 *p = (u32 *)q;
    for (u32 i = 0; i < sizeof(*q) / 4u; i++)
        p[i] = 0u;
    q->state = MCU_QUEUE_EMPTY;
    q->cp_ctx = CP_CTX_NONE;
    q->engine = MCU_QUEUE_ENGINE_SHARED;
    q->enabled = 1u;
}

/* ------------------------------------------- A2d queue-state persistence
 * Each slot is saved explicitly on descriptor/state mutation into ten
 * MCU-surviving RTL words keyed by queue id. The restore path at boot
 * validates the persisted descriptor and re-arms CONFIGURED/READY/DONE/FAULT
 * queues; an in-flight RUNNING/PAUSED (or auto-requeued resume_pending)
 * record cannot safely continue on the physical CP context, so it is marked
 * FAULT with MCU_QUEUE_FAULT_RESTORE and counted as a restore fault. Invalid
 * descriptors are cleared to EMPTY, counted, and recorded in the fault word. */
static __attribute__((noinline)) void persist_save_global(void)
{
    MCU_MMIO(MCU_REG_PERSIST_GSTATE) = sched_enabled & 1u;
    MCU_MMIO(MCU_REG_PERSIST_QUANTUM) = sched_quantum;
}

static void persist_save_q(u32 id)
{
    struct hw_queue *q = &queues[id];
    volatile u32 *dst = &MCU_MMIO(MCU_REG_PERSIST_SLOT_BASE +
                                  id * MCU_PERSIST_SLOT_STRIDE);
    if (q->state == MCU_QUEUE_EMPTY) {
        for (u32 i = 0; i < MCU_PERSIST_SLOT_WORDS; i++)
            dst[i] = 0u;
        return;
    }
    u32 *p = (u32 *)q;
    for (u32 i = 0; i < 8u; i++)
        dst[i] = p[i];
    dst[MCU_PERSIST_AUX / 4u] =
        (q->fault_code & 0xffu) | ((q->dispatch_seq & 0xffu) << 8);
    dst[MCU_PERSIST_META / 4u] =
        (q->state & 0xfu) |
        ((q->enabled & 1u) << 4) |
        ((q->owner & 0xffu) << 5) |
        ((q->priority & 3u) << 13) |
        ((q->packet_mode & 1u) << 15) |
        ((q->pt_enable & 1u) << 16) |
        ((q->engine & 3u) << 17) |
        ((q->resume_pending & 1u) << 19) |
        ((q->vmid & 0xffu) << 20) |
        MCU_PERSIST_META_VALID;
}

/* Completion-ring configuration/evidence helpers. Records are 32-byte
 * little-endian entries written through the MCU aperture (real memory path). */
static void cq_publish(void)
{
    volatile u32 *dst = &MCU_MMIO(MCU_REG_CQ_BASE_LO);
    for (u32 i = 0; i < CQ_NUM_REGS; i++)
        dst[i] = cq[i];
}

static u32 cq_fail(u32 code, u32 source)
{
    cq[CQ_FAULTS_E]++;
    cq[CQ_STATUS_E] = (cq[CQ_STATUS_E] & 1u) | 2u;
    cq[CQ_LAST_FAULT_E] = (code & 0xffu) | ((source & 0xffu) << 8);
    cq_publish();
    return code;
}

static u32 cq_config_desc(u32 arg, u32 source)
{
    if ((arg & 3u) != 0u || arg == 0u ||
        arg > 0x10000000u - 4u * MCU_CQ_CFG_WORDS)
        return cq_fail(MCU_CQ_ERR_DESC, source);
    volatile u32 *d = &MCU_APERTURE(arg);
    u32 base_lo = d[MCU_CQ_CFG_BASE_LO];
    u32 base_hi = d[MCU_CQ_CFG_BASE_HI];
    u32 size = d[MCU_CQ_CFG_SIZE];
    u32 entry = d[MCU_CQ_CFG_ENTRY_SIZE];
    if (base_hi != 0u || base_lo == 0u || (base_lo & 0x3fu) != 0u)
        return cq_fail(MCU_CQ_ERR_ADDR, source);
    if (!queue_size_ok(size))
        return cq_fail(MCU_CQ_ERR_SIZE, source);
    if (base_lo > 0x10000000u - size)
        return cq_fail(MCU_CQ_ERR_ADDR, source);
    if ((entry != MCU_CQ_ENTRY_32 && entry != MCU_CQ_ENTRY_64) ||
        size < entry)
        return cq_fail(MCU_CQ_ERR_ENTRY, source);
    u32 old_faults = cq[CQ_FAULTS_E];
    for (u32 i = 0; i < CQ_NUM_REGS; i++)
        cq[i] = 0u;
    cq[CQ_FAULTS_E] = old_faults;
    cq[CQ_BASE_LO_E] = base_lo;
    cq[CQ_BASE_HI_E] = base_hi;
    cq[CQ_SIZE_E] = size;
    cq[CQ_ENTRY_E] = entry;
    cq[CQ_STATUS_E] = 1u;
    cq_publish();
    return MCU_CQ_OK;
}

/* A2e hardware completion-queue path. When the host-configured HWCQ window
 * is enabled (STATUS bit1), the scheduler stages the event descriptor here
 * and the RTL engine builds and DMA-writes the record through the MCU
 * aperture/device IOMMU. The legacy A2d firmware-write path below remains the
 * default when the hardware engine is not enabled. */
static void hw_cq_wait_drain(void)
{
    if (!hw_cq_pending)
        return;
    hw_cq_pending = 0u;
    for (u32 i = 0; i < 200000u; i++) {
        u32 st = MCU_MMIO(MCU_REG_HWCQ_STATUS);
        if ((st & MCU_HWCQ_STATUS_BUSY) == 0u)
            break;
    }
}

static void hw_cq_write_record(u32 qid, u32 status, u32 flags, u32 head,
                               u32 payload)
{
    struct hw_queue *q = &queues[qid];
    u32 w1 = (qid & 0xffu) | ((q->engine & 3u) << 8) |
             ((status & 0xffu) << 16) | ((flags & 0xffu) << 24);
    /* Wait only for a free FIFO slot; the RTL drains queued records in order
     * and commits each atomically after all dwords complete. A full queue
     * backpressures the scheduler without losing events. */
    for (u32 i = 0; i < 100000u; i++) {
        u32 st = MCU_MMIO(MCU_REG_HWCQ_STATUS);
        if ((st & MCU_HWCQ_STATUS_ENABLED) == 0u)
            return;
        if ((st & MCU_HWCQ_STATUS_FULL) == 0u)
            break;
    }
    MCU_MMIO(MCU_REG_HWCQ_EV_W1) = w1;
    MCU_MMIO(MCU_REG_HWCQ_EV_HEAD) = head;
    MCU_MMIO(MCU_REG_HWCQ_EV_PAYLOAD) = payload;
    MCU_MMIO(MCU_REG_HWCQ_EV_FENCE_LO) = q->fence_lo;
    MCU_MMIO(MCU_REG_HWCQ_EV_FENCE_HI) = q->fence_hi;
    MCU_MMIO(MCU_REG_HWCQ_EV_SUBMIT) = 1u;
    hw_cq_pending = 1u;
}

static void cq_write_record(u32 qid, u32 status, u32 flags, u32 head,
                            u32 payload)
{
    if ((MCU_MMIO(MCU_REG_HWCQ_STATUS) & MCU_HWCQ_STATUS_ENABLED) != 0u) {
        hw_cq_write_record(qid, status, flags, head, payload);
        return;
    }
    if ((cq[CQ_STATUS_E] & 3u) != 1u)
        return;
    struct hw_queue *q = &queues[qid];
    u32 addr = cq[CQ_BASE_LO_E] + cq[CQ_TAIL_E];
    u32 w1 = (qid & 0xffu) | ((q->engine & 3u) << 8) |
             ((status & 0xffu) << 16) | ((flags & 0xffu) << 24);
    volatile u32 *dst = &MCU_APERTURE(addr);
    dst[0] = MCU_CQ_MAGIC;
    dst[1] = w1;
    dst[2] = cq[CQ_SEQ_E];
    dst[3] = q->fence_lo;
    dst[4] = q->fence_hi;
    dst[5] = head;
    dst[6] = payload;
    dst[7] = 0u;
    u32 entry = cq[CQ_ENTRY_E];
    if (entry == MCU_CQ_ENTRY_64) {
        for (u32 i = 8u; i < 16u; i++)
            dst[i] = 0u;
    }
    cq[CQ_TAIL_E] = (cq[CQ_TAIL_E] + entry) & (cq[CQ_SIZE_E] - 1u);
    cq[CQ_COUNT_E]++;
    cq[CQ_SEQ_E]++;
    cq[CQ_LAST_RECORD_E] = w1;
    cq_publish();
}

static __attribute__((noinline)) void persist_restore(void)
{
    MCU_MMIO(MCU_REG_PERSIST_RESTORED) = 0u;
    MCU_MMIO(MCU_REG_PERSIST_RESTORE_FAULTS) = 0u;
    MCU_MMIO(MCU_REG_PERSIST_LAST_FAULT) = 0u;
    sched_quantum = MCU_MMIO(MCU_REG_PERSIST_QUANTUM);
    sched_enabled = MCU_MMIO(MCU_REG_PERSIST_GSTATE) & 1u;
    for (u32 id = 0; id < NUM_QUEUES; id++) {
        volatile u32 *src = &MCU_MMIO(MCU_REG_PERSIST_SLOT_BASE +
                                      id * MCU_PERSIST_SLOT_STRIDE);
        u32 meta = src[MCU_PERSIST_META / 4u];
        if ((meta & MCU_PERSIST_META_VALID) == 0u)
            continue;
        struct hw_queue *q = &queues[id];
        u32 *p = (u32 *)q;
        for (u32 i = 0; i < (u32)(sizeof(*q) / 4u); i++)
            p[i] = 0u;
        q->state = MCU_QUEUE_EMPTY;
        q->cp_ctx = CP_CTX_NONE;
        q->enabled = 1u;
        u32 st = meta & 0xfu;
        u32 resume = (meta >> 19) & 1u;
        u32 size = src[2];
        u32 tail = src[3];
        u32 code = 0u;
        if ((st - 1u) >= MCU_QUEUE_FAULT || (meta & 0x70000000u) != 0u)
            code = MCU_PERSIST_F_BAD_STATE;
        else if (size < 64u || size > 0x1000000u ||
                 (size & (size - 1u)) != 0u || (src[0] & 0x3fu) != 0u ||
                 src[1] > 0xffu ||
                 (((meta >> 17) & 3u) > MCU_QUEUE_ENGINE_COMPUTE) ||
                 tail > size ||
                 (tail & ((meta & (1u << 15)) ? 3u : 15u)) != 0u ||
                 (((meta >> 16) & 1u) &&
                  (((src[7] >> 28) & 0xfu) != 8u)) ||
                 (st == MCU_QUEUE_READY && !((meta >> 4) & 1u)) ||
                 (resume && st != MCU_QUEUE_READY))
            code = MCU_PERSIST_F_RING;
        if (code != 0u) {
            src[MCU_PERSIST_META / 4u] = 0u;
            MCU_MMIO(MCU_REG_PERSIST_RESTORE_FAULTS) =
                MCU_MMIO(MCU_REG_PERSIST_RESTORE_FAULTS) + 1u;
            MCU_MMIO(MCU_REG_PERSIST_LAST_FAULT) =
                (code & 0xffu) | ((id & 0xffu) << 8) | (st << 16);
            continue;
        }
        for (u32 i = 0; i < 8u; i++)
            p[i] = src[i];
        q->state = (unsigned char)st;
        q->enabled = (unsigned char)((meta >> 4) & 1u);
        q->owner = (unsigned char)((meta >> 5) & 0xffu);
        q->priority = (unsigned char)((meta >> 13) & 3u);
        q->packet_mode = (unsigned char)((meta >> 15) & 1u);
        q->pt_enable = (unsigned char)((meta >> 16) & 1u);
        q->engine = (unsigned char)((meta >> 17) & 3u);
        q->vmid = (unsigned char)((meta >> 20) & 0xffu);
        u32 aux = src[MCU_PERSIST_AUX / 4u];
        q->fault_code = (unsigned char)(aux & 0xffu);
        q->dispatch_seq = (unsigned char)((aux >> 8) & 0xffu);
        q->cp_ctx = CP_CTX_NONE;
        q->resume_pending = 0u;
        if (st == MCU_QUEUE_RUNNING || st == MCU_QUEUE_PAUSED ||
            (st == MCU_QUEUE_READY && resume)) {
            q->state = MCU_QUEUE_FAULT;
            q->fault_code = MCU_QUEUE_FAULT_RESTORE;
            src[MCU_PERSIST_META / 4u] =
                (meta & ~(0xfu | (1u << 19))) | MCU_QUEUE_FAULT;
            src[MCU_PERSIST_AUX / 4u] = MCU_QUEUE_FAULT_RESTORE;
            MCU_MMIO(MCU_REG_PERSIST_RESTORE_FAULTS) =
                MCU_MMIO(MCU_REG_PERSIST_RESTORE_FAULTS) + 1u;
            MCU_MMIO(MCU_REG_PERSIST_LAST_FAULT) =
                MCU_PERSIST_F_INFLIGHT | ((id & 0xffu) << 8) | (st << 16);
        } else {
            MCU_MMIO(MCU_REG_PERSIST_RESTORED) =
                MCU_MMIO(MCU_REG_PERSIST_RESTORED) + 1u;
        }
    }
}

static void sched_init(void)
{
    for (u32 i = 0; i < NUM_QUEUES; i++)
        queue_clear(&queues[i]);
    sched_quantum = 0u;
    kcmd_configured = 0u;
    kcmd_base_lo = 0u;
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
    /* Save the persistent slot before reading the slice start so the
     * persistent-save MMIO sequence is not charged against the first quantum
     * slice (A2b bounded time-slice evidence expects a single scheduler tick
     * plus the configured quantum). */
    persist_save_q(qid);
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
            cq_write_record(qid, MCU_CQ_STATUS_FAULT, MCU_CQ_FLAG_FAULT,
                            head, q->fault_code);
            MCU_MMIO(MCU_REG_CP_ENABLE) = 0;
            MCU_MMIO(MCU_REG_CP_CLEAR_FAULT) = 1;
            MCU_MMIO(MCU_REG_CP_CTX_RESET) = 1;
            if (sched_cp_owner[q->cp_ctx] == qid)
                sched_cp_owner[q->cp_ctx] = CP_CTX_NONE;
            q->cp_ctx = CP_CTX_NONE;
            if (sched_active_q == qid)
                sched_active_q = CP_CTX_NONE;
            persist_save_q(qid);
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
            cq_write_record(qid, MCU_CQ_STATUS_PREEMPT, MCU_CQ_FLAG_PREEMPT,
                            q->last_head,
                            (q->preempt_saved_wg & 0xffu) |
                                ((q->preempt_status & 0xffu) << 8));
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
            persist_save_q(qid);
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
            pkt_head = head;
            cq_write_record(qid, MCU_CQ_STATUS_COMPLETE, 0u, head, 0u);
            MCU_MMIO(MCU_REG_CP_ENABLE) = 0;
            MCU_MMIO(MCU_REG_CP_CTX_PREEMPT) = 0;
            if (sched_cp_owner[q->cp_ctx] == qid)
                sched_cp_owner[q->cp_ctx] = CP_CTX_NONE;
            q->cp_ctx = CP_CTX_NONE;
            if (sched_active_q == qid)
                sched_active_q = CP_CTX_NONE;
            persist_save_q(qid);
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
            cq_write_record(qid, MCU_CQ_STATUS_PREEMPT,
                            MCU_CQ_FLAG_PREEMPT | MCU_CQ_FLAG_DEFERRED,
                            q->last_head,
                            (q->preempt_status & 0xffu) << 8);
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
            persist_save_q(qid);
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
    hw_cq_wait_drain();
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
                persist_save_q(bit);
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

    queue_clear(q);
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
    q->engine = engine;
    persist_save_q(id);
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
    persist_save_q(id);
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
    persist_save_q(id);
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
    if (q->state != MCU_QUEUE_EMPTY)
        cq_write_record(id, MCU_CQ_STATUS_RESET, MCU_CQ_FLAG_RESET,
                        q->last_head, q->state);
    queue_clear(q);
    persist_save_q(id);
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
    persist_save_global();
    sched_publish();
    respond(sched_enabled, 0);
}

static void sched_cmd_quantum(u32 arg)
{
    sched_quantum = arg;
    persist_save_global();
    sched_publish();
    respond(sched_quantum, 0);
}

static __attribute__((noinline)) void sched_cmd_persist(u32 arg)
{
    if ((arg & MCU_PERSIST_ARG_WIPE) != 0u) {
        for (u32 i = 0; i < NUM_QUEUES; i++)
            queue_clear(&queues[i]);
        for (u32 c = 0; c < CP_CTX_NUM; c++)
            sched_cp_owner[c] = CP_CTX_NONE;
        sched_enabled = 0u;
        sched_quantum = 0u;
        sched_active_q = CP_CTX_NONE;
        MCU_MMIO(MCU_REG_PERSIST_CTL) = 1u;
        sched_publish();
    }
    respond(0u, 0);
}

/* ------------------------------------------------ A2c firmware packet producer
 * MCU_CMD_PKT_JOB reads a compact job spec from GPU memory, constructs the
 * bounded packet stream (type-3 headers + payload dwords) and, for DISPATCH
 * or DRAW, the descriptor itself in GPU memory, then installs a packet-mode
 * queue descriptor in the firmware table and arms it READY for the normal
 * scheduler/CP path. The host never writes packet headers or payloads. */
static __attribute__((noinline)) void pkt_emit(u32 ring, u32 *off, u32 *np, u32 *nd, u32 op,
                     u32 count, u32 a, u32 b, u32 c)
{
    u32 o = *off;
    MCU_APERTURE(ring + o) =
        (3u << 30) | ((count & 0x3fffu) << 16) | (op & 0xffffu);
    if (count >= 1u)
        MCU_APERTURE(ring + o + 4u) = a;
    if (count >= 2u)
        MCU_APERTURE(ring + o + 8u) = b;
    if (count >= 3u)
        MCU_APERTURE(ring + o + 12u) = c;
    *off = o + 4u * (1u + count);
    (*np)++;
    *nd += 1u + count;
}

static __attribute__((noinline)) void pkt_job_cmd(u32 arg)
{
    u32 job = arg & 0x0ffffffcu;
    if ((arg & 3u) != 0u || job == 0u ||
        job > 0x10000000u - 4u * MCU_PKT_JOB_WORDS) {
        respond(MCU_PKT_ERR_DESC, 1);
        return;
    }
    u32 j[MCU_PKT_JOB_WORDS];
    for (u32 i = 0; i < MCU_PKT_JOB_WORDS; i++)
        j[i] = MCU_APERTURE(job + 4u * i);
    u32 kind = j[MCU_PKT_JOB_KIND];
    u32 qid = j[MCU_PKT_JOB_QID];
    u32 ring = j[MCU_PKT_JOB_RING_BASE];
    u32 size = j[MCU_PKT_JOB_RING_SIZE];
    u32 prio = j[MCU_PKT_JOB_PRIORITY];
    u32 owner = j[MCU_PKT_JOB_OWNER];
    u32 engine = j[MCU_PKT_JOB_ENGINE];
    u32 desc = j[MCU_PKT_JOB_DESC];
    u32 ts = j[MCU_PKT_JOB_TS_ADDR];
    u32 err = MCU_PKT_OK;
    if (kind > MCU_PKT_KIND_FILL)
        err = MCU_PKT_ERR_KIND;
    else if (qid >= NUM_QUEUES)
        err = MCU_PKT_ERR_QID;
    else if ((ring & 63u) != 0u || ring == 0u || !queue_size_ok(size) ||
             ring > 0x10000000u - size)
        err = MCU_PKT_ERR_RING;
    else if (prio > 3u || engine > MCU_QUEUE_ENGINE_COMPUTE)
        err = MCU_PKT_ERR_FLAGS;
    else if (queues[qid].state == MCU_QUEUE_RUNNING ||
             queues[qid].state == MCU_QUEUE_PAUSED)
        err = MCU_PKT_ERR_STATE;
    else if (ts != 0u && ((ts & 7u) != 0u || ts >= 0x10000000u ||
                          (ts & 63u) > 56u))
        err = MCU_PKT_ERR_DESC;
    if (err == MCU_PKT_OK && kind != MCU_PKT_KIND_CONTROL) {
        u32 dsz = (kind == MCU_PKT_KIND_DRAW) ? 128u : 64u;
        if ((desc & 31u) != 0u || desc == 0u ||
            desc > 0x10000000u - dsz)
            err = MCU_PKT_ERR_DESC;
    }
    u32 bytes = (kind == MCU_PKT_KIND_CONTROL) ? 24u : 32u;
    if (ts != 0u)
        bytes += 16u;
    if (err == MCU_PKT_OK && bytes > size)
        err = MCU_PKT_ERR_RING;
    if (err != MCU_PKT_OK) {
        pkt_last = (kind & 0xffu) | ((qid & 0xffu) << 8) | (err << 16);
        sched_publish();
        respond(err, 1);
        return;
    }

    if (kind == MCU_PKT_KIND_DISPATCH) {
        volatile u32 *dw = &MCU_APERTURE(desc);
        for (u32 i = 0; i < 16u; i++)
            dw[i] = 0u;
        dw[0] = j[MCU_PKT_DISP_CODE];
        dw[3] = j[MCU_PKT_DISP_ENTRY];
        dw[4] = j[MCU_PKT_DISP_CONST];
        for (u32 i = 0; i < 6u; i++)
            dw[8u + i] = j[MCU_PKT_DISP_GX + i];
    } else if (kind == MCU_PKT_KIND_DRAW) {
        volatile u32 *dw = &MCU_APERTURE(desc);
        for (u32 i = 0; i < 32u; i++)
            dw[i] = 0u;
        static const unsigned char dmap[] = {
            0,11, 2,12, 4,13, 5,14, 6,15, 7,16, 8,17, 9,18,
            10,30, 11,19, 12,20, 14,21, 16,22, 18,29,
            20,23, 22,24, 24,25, 27,26, 28,27, 29,28 };
        for (u32 i = 0; i < sizeof(dmap); i += 2u)
            dw[dmap[i]] = j[dmap[i + 1u]];
    } else if (kind == MCU_PKT_KIND_COPY || kind == MCU_PKT_KIND_FILL) {
        u32 jb = MCU_PKT_COPY_SRC_LO;
        u32 nw = (j[jb + 6u] & MCU_PKT_COPY_MODE_LIST) != 0u ? 10u : 7u;
        for (u32 i = 0; i < 16u; i++)
            MCU_APERTURE(desc + 4u * i) = i < nw ? j[jb + i] : 0u;
    }

    u32 off = 0u, np = 0u, nd = 0u;
    u32 f_lo = j[MCU_PKT_JOB_FENCE_LO];
    u32 f_hi = j[MCU_PKT_JOB_FENCE_HI];
    if (kind == MCU_PKT_KIND_CONTROL)
        pkt_emit(ring, &off, &np, &nd, 0u, 1u, 0u, 0u, 0u);
    else {
        u32 op = (kind == MCU_PKT_KIND_DISPATCH) ? 1u :
                 (kind == MCU_PKT_KIND_DRAW) ? 2u :
                 (kind == MCU_PKT_KIND_COPY) ? 3u : 4u;
        pkt_emit(ring, &off, &np, &nd, op, 3u, desc, 0u, 0u);
    }
    if (ts != 0u)
        pkt_emit(ring, &off, &np, &nd, 7u, 3u, ts, 0u, 0u);
    pkt_emit(ring, &off, &np, &nd, 5u, 3u, f_lo, f_hi, 0u);

    struct hw_queue *q = &queues[qid];
    queue_clear(q);
    q->state = MCU_QUEUE_READY;
    q->owner = owner & 0xffu;
    q->base_lo = ring;
    q->size = size;
    q->tail = off;
    q->fence_lo = f_lo;
    q->fence_hi = f_hi;
    q->priority = prio;
    q->packet_mode = 1u;
    q->engine = engine;
    sched_submits++;
    pkt_jobs++;
    pkt_built += np;
    pkt_dwords += nd;
    pkt_last = (kind & 0xffu) | ((qid & 0xffu) << 8);
    pkt_tail = off;
    pkt_head = 0u;
    pkt_base = ring;
    pkt_bytes = off;
    pkt_fence = f_lo;
    persist_save_q(qid);
    sched_publish();
    respond(((np & 0xffu) << 8) | (qid & 0xffu), 0);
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
    case MCU_CMD_SCHED_PERSIST:
        sched_cmd_persist(arg);
        break;
    case MCU_CMD_CQ_CONFIG: {
        u32 r = cq_config_desc(arg, 0u);
        respond(r, r == MCU_CQ_OK ? 0 : 1);
        break;
    }
    case MCU_CMD_PKT_JOB:
        pkt_job_cmd(arg);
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

#define BOOT_SLOT0_W ((volatile u32 *)&MCU_MMIO(MCU_REG_BOOT_SLOT0))
#define BOOT_SLOT1_W ((volatile u32 *)&MCU_MMIO(MCU_REG_BOOT_SLOT1))
#define BOOT_SLOT_BASE(s) (MCU_REG_BOOT_SLOT0 + ((s) ? \
    (MCU_REG_BOOT_SLOT1 - MCU_REG_BOOT_SLOT0) : 0u))
#define BOOT_SLOT_FLAGS(s) MCU_MMIO(BOOT_SLOT_BASE(s) + MCU_BOOT_SLOT_FLAGS)
#define BOOT_SLOT_VER(s) MCU_MMIO(BOOT_SLOT_BASE(s) + MCU_BOOT_SLOT_VERSION)
#define BOOT_SLOT_LEN(s) MCU_MMIO(BOOT_SLOT_BASE(s) + MCU_BOOT_SLOT_LEN)
#define BOOT_SLOT_ADDR(s) MCU_MMIO(BOOT_SLOT_BASE(s) + MCU_BOOT_SLOT_ADDR)
#define BOOT_SLOT_SET_FLAGS(s, v) \
    (MCU_MMIO(BOOT_SLOT_BASE(s) + MCU_BOOT_SLOT_FLAGS) = (v))
#define BSLOT_FLAGS(w)  ((w)[0])
#define BSLOT_VER(w)    ((w)[1])
#define BSLOT_LEN(w)    ((w)[2])
#define BSLOT_ADDR(w)   ((w)[3])
#define BSLOT_HASH(w)   ((w) + 4)
static int boot_slot_hash_eq(const volatile u32 *h, const u32 *digest)
{
    for (u32 i = 0; i < 8u; i++) {
        if (h[i] != digest[i])
            return 0;
    }
    return 1;
}
static void boot_slot_stage(volatile u32 *w, u32 flags, u32 ver, u32 len,
                            u32 addr, const u32 *digest)
{
    w[1] = ver; w[2] = len; w[3] = addr;
    for (u32 i = 0; i < 8u; i++)
        w[4u + i] = digest[i];
    w[0] = flags;
}
static void boot_fault(u32 status, u32 slot, u32 source, u32 version)
{
    MCU_MMIO(MCU_REG_BOOT_LAST_STATUS) = status & 0xffu;
    MCU_MMIO(MCU_REG_BOOT_LAST_VERSION) = version;
    MCU_MMIO(MCU_REG_BOOT_LAST_FAULT) =
        (status & 0xffu) | ((slot & 0xffu) << 8) |
        ((source & 0xffu) << 16);
}
static __attribute__((noinline)) u32 boot_info_pack(u32 ver, u32 status, u32 len)
{
    boot_info = (ver & 0xffu) | ((status & 0xffu) << MCU_BOOT_STATUS_SHIFT) |
                ((len & 0xffffu) << MCU_BOOT_LEN_SHIFT);
    MCU_MMIO(MCU_REG_BOOT_INFO) = boot_info;
    return boot_info;
}
static __attribute__((noinline)) u32 boot_active(void)
{
    return (BSLOT_FLAGS(BOOT_SLOT1_W) & MCU_BOOT_F_ACTIVE) ? 1u : 0u;
}
static u32 boot_header(u32 hdr, u32 *ver_p, u32 *len_p)
{
    volatile u32 *h = &MCU_APERTURE(hdr);
    u32 magic = h[MCU_UPD_HDR_MAGIC];
    u32 version = h[MCU_UPD_HDR_VERSION];
    u32 length = h[MCU_UPD_HDR_LENGTH];
    *ver_p = version; *len_p = length;
    if (magic != MCU_UPD_MAGIC)
        return MCU_UPD_BAD_MAGIC;
    if (length == 0u || length > MCU_RAM_BYTES || (length & 3u) != 0u)
        return MCU_UPD_BAD_LENGTH;
    if (h[5] | h[6] | h[7])
        return MCU_UPD_BAD_HDR;
    if ((magic + version + length + h[MCU_UPD_HDR_ENTRY]) !=
        h[MCU_UPD_HDR_CHECKSUM])
        return MCU_UPD_BAD_CHECKSUM;
    if (version <= MCU_MMIO(MCU_REG_BOOT_ROLLBACK_CTR))
        return MCU_UPD_BAD_VERSION;
    return MCU_UPD_OK;
}
static u32 boot_hash_slot(const volatile u32 *w, u32 addr, u32 len)
{
    u32 digest[8];
    sha256(addr, len, digest);
    return boot_slot_hash_eq(BSLOT_HASH(w), digest) ?
        MCU_UPD_OK : MCU_UPD_BAD_HASH;
}
static __attribute__((noinline)) void boot_reply(u32 slot, u32 ver,
                                                 u32 len, u32 status)
{
    if (status != MCU_UPD_OK) {
        MCU_MMIO(MCU_REG_BOOT_UPDATE_REJECTED) =
            MCU_MMIO(MCU_REG_BOOT_UPDATE_REJECTED) + 1u;
        if (status == MCU_UPD_BAD_VERSION)
            MCU_MMIO(MCU_REG_BOOT_DOWNGRADE_REJECTED) =
                MCU_MMIO(MCU_REG_BOOT_DOWNGRADE_REJECTED) + 1u;
    }
    boot_fault(status, slot, MCU_UPD_SRC_UPDATE, ver);
    boot_info_pack(BOOT_SLOT_VER(boot_active()), status, len);
    respond(boot_info, status != 0u);
}
static __attribute__((noinline)) void boot_apply_slot(volatile u32 *p, volatile u32 *o, u32 ver)
{
    if (ver > MCU_MMIO(MCU_REG_BOOT_ROLLBACK_CTR))
        MCU_MMIO(MCU_REG_BOOT_ROLLBACK_CTR) = ver;
    BSLOT_FLAGS(p) = MCU_BOOT_F_VALID | MCU_BOOT_F_ACTIVE |
                     MCU_BOOT_F_BOOT_OK | MCU_BOOT_F_COMMITTED;
    BSLOT_FLAGS(o) = MCU_BOOT_F_VALID | MCU_BOOT_F_BOOT_OK;
    BSLOT_FLAGS(p) = MCU_BOOT_F_VALID | MCU_BOOT_F_ACTIVE |
                     MCU_BOOT_F_BOOT_OK;
}
static u32 boot_check_slot(const volatile u32 *w, u32 pf, u32 ver, u32 len,
                           u32 addr, u32 allow_floor_eq)
{
    if (!(pf & MCU_BOOT_F_VALID) || len == 0u || len > MCU_RAM_BYTES ||
        (len & 3u) != 0u || addr >= 0x10000000u)
        return MCU_UPD_BAD_LENGTH;
    if (allow_floor_eq ?
        (ver < MCU_MMIO(MCU_REG_BOOT_ROLLBACK_CTR)) :
        (ver <= MCU_MMIO(MCU_REG_BOOT_ROLLBACK_CTR)))
        return MCU_UPD_BAD_VERSION;
    return boot_hash_slot(w, addr, len);
}

/* Called once at firmware entry. All durable state lives in the persistent
 * A2c boot slot/floor registers which survive MCU_CTL reset. A G7.5b
 * committed journal slot completes activation/floor persistence; a legacy
 * A2c pending slot is re-hashed unchanged; an uncommitted prepared/payload/
 * verified candidate is discarded with deterministic status evidence. */
static __attribute__((noinline)) void boot_start(void)
{
    MCU_MMIO(MCU_REG_BOOT_COUNT) = MCU_MMIO(MCU_REG_BOOT_COUNT) + 1u;
    u32 f0 = BSLOT_FLAGS(BOOT_SLOT0_W), f1 = BSLOT_FLAGS(BOOT_SLOT1_W);
    u32 cur_active = (f1 & MCU_BOOT_F_ACTIVE) ? 1u : 0u;
    u32 status = MCU_UPD_OK;
    volatile u32 *p = 0;
    u32 kind = 0u;
    if (f0 & MCU_BOOT_F_COMMITTED) { p = BOOT_SLOT0_W; kind = 2u; }
    else if (f1 & MCU_BOOT_F_COMMITTED) { p = BOOT_SLOT1_W; kind = 2u; }
    else if (f0 & MCU_BOOT_F_PENDING) { p = BOOT_SLOT0_W; kind = 1u; }
    else if (f1 & MCU_BOOT_F_PENDING) { p = BOOT_SLOT1_W; kind = 1u; }
    if (p != 0) {
        volatile u32 *o = (p == BOOT_SLOT0_W) ? BOOT_SLOT1_W : BOOT_SLOT0_W;
        u32 pf = p == BOOT_SLOT0_W ? f0 : f1;
        u32 of = o == BOOT_SLOT0_W ? f0 : f1;
        u32 ver = BSLOT_VER(p), len = BSLOT_LEN(p);
        status = boot_check_slot(p, pf, ver, len, BSLOT_ADDR(p),
                                 kind == 2u);
        if (status == MCU_UPD_OK) {
            if (kind == 2u) {
                boot_apply_slot(p, o, ver);
                boot_fault(MCU_UPD_RECOVERED, p == BOOT_SLOT0_W ? 0u : 1u,
                           MCU_UPD_SRC_BOOT, ver);
                status = MCU_UPD_RECOVERED;
            } else {
                BSLOT_FLAGS(o) = of & ~MCU_BOOT_F_ACTIVE;
                BSLOT_FLAGS(p) = (pf | MCU_BOOT_F_ACTIVE |
                    MCU_BOOT_F_BOOT_OK | MCU_BOOT_F_VALID) &
                    ~MCU_BOOT_F_PENDING;
                MCU_MMIO(MCU_REG_BOOT_ROLLBACK_CTR) = ver;
                boot_fault(MCU_UPD_OK, p == BOOT_SLOT0_W ? 0u : 1u, 1u, ver);
            }
            cur_active = p == BOOT_SLOT0_W ? 0u : 1u;
        } else {
            BSLOT_FLAGS(p) = 0u;
            if (kind == 2u)
                BSLOT_FLAGS(o) = MCU_BOOT_F_VALID |
                    MCU_BOOT_F_ACTIVE | MCU_BOOT_F_BOOT_OK;
            else
                BSLOT_FLAGS(o) = of | MCU_BOOT_F_ACTIVE |
                    MCU_BOOT_F_VALID | MCU_BOOT_F_BOOT_OK;
            MCU_MMIO(MCU_REG_BOOT_ROLLBACK_COUNT) =
                MCU_MMIO(MCU_REG_BOOT_ROLLBACK_COUNT) + 1u;
            boot_fault(status, p == BOOT_SLOT0_W ? 0u : 1u, 1u, ver);
            cur_active = o == BOOT_SLOT0_W ? 0u : 1u;
        }
    } else {
        volatile u32 *target = cur_active ? BOOT_SLOT0_W : BOOT_SLOT1_W;
        u32 cf = cur_active ? f0 : f1;
        u32 ph = cf & MCU_BOOT_F_PHASE_MASK;
        if (ph) {
            u32 ver = BSLOT_VER(target);
            status = 8u + (ph >> 4);
            BSLOT_FLAGS(target) = 0u;
            boot_fault(status, cur_active ? 0u : 1u, MCU_UPD_SRC_BOOT, ver);
        } else {
            boot_fault(MCU_UPD_OK, cur_active, 1u,
                       BOOT_SLOT_VER(cur_active));
        }
    }
    (void)boot_info_pack(BOOT_SLOT_VER(cur_active), status,
                         BOOT_SLOT_LEN(cur_active));
}

static void do_update_check(u32 arg)
{
    u32 hdr = arg & 0x0ffffffcu;
    u32 version = 0u, length = 0u;
    u32 status = boot_header(hdr, &version, &length);
    u32 digest[8];
    u32 active = boot_active();
    volatile u32 *tw = active ? BOOT_SLOT0_W : BOOT_SLOT1_W;
    if (status == MCU_UPD_OK) {
        volatile u32 *h = &MCU_APERTURE(hdr);
        sha256(hdr + MCU_UPD_PAYLOAD_OFFSET, length, digest);
        for (u32 i = 0; i < 8u; i++) {
            if (h[MCU_UPD_HDR_HASH + i] != digest[i]) {
                status = MCU_UPD_BAD_HASH;
                break;
            }
        }
    }
    if (status == MCU_UPD_OK) {
        boot_slot_stage(tw, MCU_BOOT_F_VALID | MCU_BOOT_F_PENDING,
                        version, length, hdr + MCU_UPD_PAYLOAD_OFFSET,
                        digest);
        volatile u32 *aw = active ? BOOT_SLOT1_W : BOOT_SLOT0_W;
        BSLOT_FLAGS(aw) &= ~MCU_BOOT_F_PENDING;
        MCU_MMIO(MCU_REG_BOOT_UPDATE_ACCEPTED) =
            MCU_MMIO(MCU_REG_BOOT_UPDATE_ACCEPTED) + 1u;
    }
    boot_reply(active ^ 1u, version, length, status);
}

static __attribute__((noinline)) void do_update_proto(u32 op, u32 arg)
{
    u32 active = boot_active(), t = active ^ 1u;
    volatile u32 *w = active ? BOOT_SLOT0_W : BOOT_SLOT1_W;
    u32 f = BSLOT_FLAGS(w), ver = BSLOT_VER(w), len = BSLOT_LEN(w);
    u32 st = MCU_UPD_OK;
    if (op == MCU_CMD_SVC_UPDATE_PREPARE) {
        u32 hdr = arg & 0x0ffffffcu, hv = 0u, hl = 0u;
        st = boot_header(hdr, &hv, &hl);
        if (st != MCU_UPD_OK) {
            boot_reply(t, hv, hl, st);
            return;
        }
        volatile u32 *h = &MCU_APERTURE(hdr);
        w[1] = hv; w[2] = hl; w[3] = hdr + MCU_UPD_PAYLOAD_OFFSET;
        for (u32 i = 0; i < 8u; i++)
            w[4u + i] = h[MCU_UPD_HDR_HASH + i];
        w[0] = MCU_BOOT_F_VALID | MCU_BOOT_F_PREPARED;
        MCU_MMIO(MCU_REG_BOOT_UPDATE_ACCEPTED) =
            MCU_MMIO(MCU_REG_BOOT_UPDATE_ACCEPTED) + 1u;
        boot_reply(t, hv, hl, MCU_UPD_OK);
        return;
    }
    if (op == MCU_CMD_SVC_UPDATE_ACTIVATE) {
        if (!(f & MCU_BOOT_F_VALID) || !(f & MCU_BOOT_F_COMMITTED)) {
            boot_reply(t, ver, len, MCU_UPD_NOT_READY);
            return;
        }
        st = boot_check_slot(w, f, ver, len, BSLOT_ADDR(w), 0u);
        if (st != MCU_UPD_OK) {
            BSLOT_FLAGS(w) = 0u;
            MCU_MMIO(MCU_REG_BOOT_ROLLBACK_COUNT) =
                MCU_MMIO(MCU_REG_BOOT_ROLLBACK_COUNT) + 1u;
            boot_reply(t, ver, len, st);
            return;
        }
        boot_apply_slot(w, active ? BOOT_SLOT1_W : BOOT_SLOT0_W, ver);
        boot_reply(t, ver, len, MCU_UPD_OK);
        return;
    }
    u32 need = (op == MCU_CMD_SVC_UPDATE_PAYLOAD) ?
        (MCU_BOOT_F_VALID | MCU_BOOT_F_PREPARED) :
        ((op == MCU_CMD_SVC_UPDATE_VERIFY) ?
         (MCU_BOOT_F_VALID | MCU_BOOT_F_PAYLOAD) :
         (MCU_BOOT_F_VALID | MCU_BOOT_F_VERIFIED));
    if (f != need) {
        boot_reply(t, ver, len, MCU_UPD_NOT_READY);
        return;
    }
    if (op == MCU_CMD_SVC_UPDATE_PAYLOAD) {
        BSLOT_FLAGS(w) = MCU_BOOT_F_VALID | MCU_BOOT_F_PAYLOAD;
        boot_reply(t, ver, len, MCU_UPD_OK);
        return;
    }
    st = boot_check_slot(w, f, ver, len, BSLOT_ADDR(w), 0u);
    if (st != MCU_UPD_OK) {
        BSLOT_FLAGS(w) = 0u;
        boot_reply(t, ver, len, st);
        return;
    }
    if (op == MCU_CMD_SVC_UPDATE_VERIFY)
        BSLOT_FLAGS(w) = MCU_BOOT_F_VALID | MCU_BOOT_F_VERIFIED;
    else
        BSLOT_FLAGS(w) = MCU_BOOT_F_VALID | MCU_BOOT_F_PENDING |
            MCU_BOOT_F_VERIFIED | MCU_BOOT_F_COMMITTED;
    boot_reply(t, ver, len, MCU_UPD_OK);
}

static void do_boot_rollback(void)
{
    u32 f0 = BOOT_SLOT_FLAGS(0), f1 = BOOT_SLOT_FLAGS(1);
    u32 active = (f1 & MCU_BOOT_F_ACTIVE) ? 1u : 0u;
    u32 other = active ^ 1u;
    u32 of = other ? f1 : f0;
    if (!(of & MCU_BOOT_F_VALID) || !(of & MCU_BOOT_F_BOOT_OK)) {
        boot_fault(MCU_UPD_NO_ROLLBACK_SLOT, other, 2u,
                   BOOT_SLOT_VER(active));
        u32 v = boot_info_pack(BOOT_SLOT_VER(active),
                               MCU_UPD_NO_ROLLBACK_SLOT,
                               BOOT_SLOT_LEN(active));
        respond(v, 1);
        return;
    }
    /* Clear boot_ok on the slot being left so explicit rollback cannot
     * ping-pong back to an unconfirmed slot; the rollback floor does not
     * decrease. */
    if (active)
        BOOT_SLOT_SET_FLAGS(1, f1 & ~(MCU_BOOT_F_ACTIVE |
                                      MCU_BOOT_F_BOOT_OK));
    else
        BOOT_SLOT_SET_FLAGS(0, f0 & ~(MCU_BOOT_F_ACTIVE |
                                      MCU_BOOT_F_BOOT_OK));
    BOOT_SLOT_SET_FLAGS(other, (of | MCU_BOOT_F_ACTIVE |
                                MCU_BOOT_F_BOOT_OK | MCU_BOOT_F_VALID) &
                               ~MCU_BOOT_F_PENDING);
    MCU_MMIO(MCU_REG_BOOT_ROLLBACK_COUNT) =
        MCU_MMIO(MCU_REG_BOOT_ROLLBACK_COUNT) + 1u;
    boot_fault(MCU_UPD_ROLLED_BACK, other, 2u, BOOT_SLOT_VER(other));
    u32 v = boot_info_pack(BOOT_SLOT_VER(other), MCU_UPD_ROLLED_BACK,
                           BOOT_SLOT_LEN(other));
    respond(v, 0);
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
    case MCU_CMD_SVC_BOOT_ROLLBACK:
        do_boot_rollback();
        break;
    case MCU_CMD_SVC_UPDATE_PREPARE:
    case MCU_CMD_SVC_UPDATE_PAYLOAD:
    case MCU_CMD_SVC_UPDATE_VERIFY:
    case MCU_CMD_SVC_UPDATE_COMMIT:
    case MCU_CMD_SVC_UPDATE_ACTIVATE:
        do_update_proto(op, arg);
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

static __attribute__((noinline)) u32 kcmd_map_qerr(u32 qerr)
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
                persist_save_q(id);
                sched_publish();
            } else if (op == KCMD_OP_QUEUE_DISABLE) {
                if (q->state == MCU_QUEUE_RUNNING ||
                    q->state == MCU_QUEUE_PAUSED) {
                    kcmd_fault_set(KCMD_ERR_STATE, op, qid, off);
                    break;
                }
                q->enabled = 0u;
                persist_save_q(id);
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
                persist_save_q(id);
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
                if (q->state != MCU_QUEUE_EMPTY)
                    cq_write_record(id, MCU_CQ_STATUS_RESET,
                                    MCU_CQ_FLAG_RESET, q->last_head,
                                    q->state);
                queue_clear(q);
                persist_save_q(id);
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
        } else if (op == KCMD_OP_CQ_CONFIG) {
            qid = 0xffu;
            if (phi != 0u || plo == 0u || (plo & 3u) != 0u ||
                plo > 0x10000000u - 4u * MCU_CQ_CFG_WORDS) {
                kcmd_fault_set(KCMD_ERR_ADDR, op, qid, off);
                break;
            }
            if (cq_config_desc(plo, 1u) != MCU_CQ_OK) {
                kcmd_fault_set(KCMD_ERR_CQ, op, qid, off);
                break;
            }
            sched_publish();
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
    hw_cq_wait_drain();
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

    /* A2c verified boot/update entry: re-verify a staged pending slot, apply
     * or roll back, and derive the active version/length from persistent
     * metadata. This is a functional verification model, not a hardware root
     * of trust or live SRAM updater. */
    boot_start();
    persist_restore();
    sched_publish();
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
