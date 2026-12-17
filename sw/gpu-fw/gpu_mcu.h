/*
 * Aurora GPU firmware / front-end processor ABI.
 *
 * The MCU is a PicoRV32 (RV32I) core inside AuroraTop.  It boots from a
 * private 16 KiB SRAM, owns the GPU context/scheduler state, and drives the
 * command processor ring.  This header is shared by the bare-metal firmware
 * and the host-side tests; keep the offsets in sync with
 * hw/src/main/scala/aurora/GpuMcu.scala, hw/src/main/scala/aurora/Host.scala,
 * sim/main.cpp and docs/11-gpu-mcu.md.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef AURORA_GPU_MCU_H
#define AURORA_GPU_MCU_H

/* MCU address map (PicoRV32 view). */
#define MCU_RAM_BASE        0x00000000u
#define MCU_RAM_BYTES       0x00004000u   /* 16 KiB private firmware SRAM */
#define MCU_MMIO_BASE       0x00004000u
#define MCU_MMIO_BYTES      0x00000200u
#define MCU_APERTURE_BASE   0x80000000u   /* 256 MiB GPU/system-memory window */

#define MCU_MMIO(off)       (*(volatile unsigned int *)(MCU_MMIO_BASE + (off)))
#define MCU_APERTURE(off)   (*(volatile unsigned int *)(MCU_APERTURE_BASE + ((off) & 0x0fffffffu)))

/* MCU-internal MMIO offsets (docs/11-gpu-mcu.md). */
#define MCU_REG_STATUS          0x00u  /* bit0 fw_ready; write bit0=1 */
#define MCU_REG_HEARTBEAT       0x04u
#define MCU_REG_MBOX_IN         0x08u
#define MCU_REG_MBOX_IN_CTL     0x0cu  /* bit0 valid, [15:8] opcode */
#define MCU_REG_MBOX_IN_ACK     0x10u  /* W1P */
#define MCU_REG_MBOX_OUT        0x14u
#define MCU_REG_MBOX_OUT_SET    0x18u  /* W1P: bit0 valid, bit1 error, [15:8] status */
#define MCU_REG_IRQ_STATUS      0x1cu
#define MCU_REG_IRQ_CLEAR       0x20u  /* W1P: bit0 command, bit1 reply */
#define MCU_REG_MEM_BASE_LO     0x24u
#define MCU_REG_MEM_BASE_HI     0x28u
#define MCU_REG_GPU_STATUS      0x2cu
#define MCU_REG_GPU_LAUNCH      0x30u  /* W1P: direct legacy launch (bring-up) */
#define MCU_REG_CONTEXT_ID      0x34u
#define MCU_REG_CONTEXT_SWITCHES 0x38u
#define MCU_REG_PREEMPT         0x3cu  /* RO bit0 pending */
#define MCU_REG_PREEMPT_ACK     0x40u  /* W1P */
#define MCU_REG_CP_ENABLE       0x44u
#define MCU_REG_CP_RING_BASE    0x48u
#define MCU_REG_CP_RING_BASE_HI 0x4cu
#define MCU_REG_CP_RING_SIZE    0x50u
#define MCU_REG_CP_RING_TAIL    0x54u
#define MCU_REG_CP_RING_HEAD    0x58u
#define MCU_REG_CP_FENCE_SEQ_LO 0x5cu
#define MCU_REG_CP_FENCE_SEQ_HI 0x60u
#define MCU_REG_CP_FENCE_ACK_LO 0x64u
#define MCU_REG_CP_FENCE_ACK_HI 0x68u
#define MCU_REG_CP_IRQ_STATUS   0x6cu
#define MCU_REG_CP_IRQ_MASK     0x70u
#define MCU_REG_CP_IRQ_CLEAR    0x74u
#define MCU_REG_CP_STATUS       0x78u  /* bit0 busy, bit1 fault, bit2 enable */
#define MCU_REG_CP_FAULT        0x7cu
#define MCU_REG_CP_CLEAR_FAULT  0x80u
#define MCU_REG_CP_ROP_PASSED   0x84u
#define MCU_REG_CP_OWNER        0x88u
#define MCU_REG_SCHED_SCRATCH   0x8cu  /* legacy firmware scratch */
/* G7: the CP ring/fence/status/fault registers above address the context
 * selected here. The reset default is context 0, preserving the single-ring
 * firmware ABI. */
#define MCU_REG_CP_CTX_SEL      0x90u
#define MCU_REG_CP_CTX_PRIORITY 0x94u
#define MCU_REG_CP_CTX_PREEMPT  0x98u
#define MCU_REG_CP_CTX_RESET    0x9cu
#define MCU_REG_CP_CTX_COUNT    0xa0u
/* G4.5 device IOMMU for the MCU aperture. See docs/11-gpu-mcu.md §3.4 and
 * docs/mmu-integration.md §7. The aperture IOVA is MEM_BASE + offset. */
#define MCU_REG_IOMMU_CTL            0xa4u  /* RW bit0 enable */
#define MCU_REG_IOMMU_PASID          0xa8u  /* RW bits[2:0] aperture PASID */
#define MCU_REG_IOMMU_TABLE_BASE_LO  0xacu  /* RW PASID table base [31:0] */
#define MCU_REG_IOMMU_TABLE_BASE_HI  0xb0u  /* RW PASID table base [39:32] */
#define MCU_REG_IOMMU_TABLE_SIZE     0xb4u  /* RW entries (0..8) */
#define MCU_REG_IOMMU_TABLE_LOAD     0xb8u  /* W1P: load the 64-byte line */
#define MCU_REG_IOMMU_FLUSH          0xbcu  /* W1P: flush all translations */
#define MCU_REG_IOMMU_FLUSH_PASID    0xc0u  /* W1P: flush the current PASID */
#define MCU_REG_IOMMU_STATUS         0xc4u  /* RO enable/loaded/fault/code/pasid */
#define MCU_REG_IOMMU_FAULT_ADDR_LO  0xc8u  /* RO faulting IOVA [31:0] */
#define MCU_REG_IOMMU_FAULT_ADDR_HI  0xccu  /* RO faulting IOVA [39:32] */
#define MCU_REG_IOMMU_FAULT_CLEAR    0xd0u  /* W1P: clear the sticky fault */
#define MCU_REG_IOMMU_TEST_RESULT    0xd4u  /* RW firmware self-test bitmap */
/* G7.2 per-context GPU page-table state (selected by CP_CTX_SEL). */
#define MCU_REG_CP_CTX_PT_ENABLE     0xd8u  /* RW bit0 translation enable */
#define MCU_REG_CP_CTX_PT_SATP_LO    0xdcu  /* RW satp[31:0] root PPN */
#define MCU_REG_CP_CTX_PT_SATP_HI    0xe0u  /* RW satp[63:32] mode/asid */
#define MCU_REG_CP_CTX_PT_VMID       0xe4u  /* RW software VMID tag */
/* G7.4 power/idle policy and interrupt diagnostics (docs/11-gpu-mcu.md §3.5). */
#define MCU_REG_PWR_CTL              0xe8u  /* RW bit0 enable, [15:8] threshold */
#define MCU_REG_PWR_STATE            0xecu  /* W: bit0 1=idle, 0=active */
#define MCU_REG_IRQ_STATS0           0xf0u  /* RW depth/pending/lost/fence stats */
#define MCU_REG_IRQ_STATS1           0xf4u  /* RW handler/nested totals */
#define MCU_REG_IRQ_ORDER            0xf8u  /* RW last four IRQ sources */
#define MCU_REG_BOOT_INFO            0xfcu  /* RW version/update status/len */
/* A2 extended MCU MMIO (0x100..0x14f): per-context packet/preemption control
 * and firmware-owned scheduler evidence mirrors. */
#define MCU_REG_CP_CTX_RING_MODE         0x100u /* RW selected CP ctx packet mode */
#define MCU_REG_CP_CTX_PREEMPT_STATUS    0x104u /* RO selected ctx preempt status */
#define MCU_REG_CP_CTX_PREEMPT_CYCLES    0x108u /* RO selected ctx preempt cycles */
#define MCU_REG_CP_CTX_RESUME            0x10cu /* W1P clear selected ctx preempt */
#define MCU_REG_CP_CTX_WG_PROGRESS       0x110u /* RO selected ctx WG progress */
#define MCU_REG_CP_CTX_SAVED_WG          0x114u /* RO selected ctx saved WG */
#define MCU_REG_CP_CTX_ENGINE            0x118u /* RW selected ctx engine class */
#define MCU_REG_SCHED_STATE              0x120u /* RW packed scheduler state */
#define MCU_REG_SCHED_SUBMITS            0x124u
#define MCU_REG_SCHED_DISPATCHES         0x128u
#define MCU_REG_SCHED_COMPLETIONS        0x12cu
#define MCU_REG_SCHED_PREEMPTIONS        0x130u
#define MCU_REG_SCHED_FAULTS             0x134u
#define MCU_REG_SCHED_QSTATE             0x138u
#define MCU_REG_SCHED_ORDER              0x13cu
#define MCU_REG_SCHED_CP_IRQS            0x140u
#define MCU_REG_SCHED_LAST_FAULT         0x144u
#define MCU_REG_SCHED_PREEMPT_INFO       0x148u
#define MCU_REG_SCHED_PREEMPT_CYCLES     0x14cu
/* A1c kernel command-interface ring evidence mirrors. */
#define MCU_REG_KCMD_STATE               0x150u
#define MCU_REG_KCMD_HEAD                0x154u
#define MCU_REG_KCMD_TAIL                0x158u
#define MCU_REG_KCMD_DOORBELLS           0x15cu
#define MCU_REG_KCMD_CMDS                0x160u
#define MCU_REG_KCMD_FAULTS              0x164u
#define MCU_REG_KCMD_LAST_FAULT          0x168u
#define MCU_REG_KCMD_FAULT_OFF           0x16cu
#define MCU_REG_KCMD_ENGINE_ACTIVE       0x170u
#define MCU_REG_KCMD_RING_BASE           0x174u
#define MCU_REG_KCMD_RING_SIZE           0x178u
#define MCU_REG_KCMD_LAST_QID            0x17cu
/* A2b host doorbell service, MCU cycle counter and time-slice evidence
 * mirrors (docs/11-gpu-mcu.md §4.11). */
#define MCU_REG_CYCLE_COUNT              0x180u /* RO free-running MCU cycles */
#define MCU_REG_DOORBELL_PENDING         0x184u /* RO queue bitmask, bit8 malformed */
#define MCU_REG_DOORBELL_SEL             0x188u /* RW info selector 0..8 */
#define MCU_REG_DOORBELL_INFO            0x18cu /* RO owner/engine/malformed */
#define MCU_REG_DOORBELL_ACK             0x190u /* W1P clear pending bitmask */
#define MCU_REG_A2B_SCHED_QUANTUM        0x194u
#define MCU_REG_A2B_SCHED_SLICES         0x198u
#define MCU_REG_A2B_SCHED_QUANTUM_EXPIRIES 0x19cu
#define MCU_REG_A2B_SCHED_SLICE_CYCLES   0x1a0u
#define MCU_REG_A2B_SCHED_MAX_SLICE_CYCLES 0x1a4u
#define MCU_REG_A2B_SCHED_PREEMPT_DEFERRED 0x1a8u
#define MCU_REG_A2B_DOORBELL_ACCEPTED    0x1acu
#define MCU_REG_A2B_DOORBELL_INVALID     0x1b0u
#define MCU_REG_A2B_DOORBELL_FAULTS      0x1b4u
#define MCU_REG_A2B_DOORBELL_LAST        0x1b8u

/* Host-visible MCU window (AuroraTop BAR0, host map). */
#define MCU_HOST_CTL            0x02c0u
#define MCU_HOST_STATUS         0x02c4u
#define MCU_HOST_HEARTBEAT      0x02c8u
#define MCU_HOST_MBOX_IN        0x02ccu
#define MCU_HOST_MBOX_IN_CTL    0x02d0u
#define MCU_HOST_MBOX_OUT       0x02d4u
#define MCU_HOST_MBOX_OUT_CTL   0x02d8u
#define MCU_HOST_IRQ_STATUS     0x02dcu
#define MCU_HOST_IRQ_MASK       0x02e0u
#define MCU_HOST_RAM_ADDR       0x02e4u
#define MCU_HOST_RAM_DATA       0x02e8u
#define MCU_HOST_RAM_WE         0x02ecu
#define MCU_HOST_MEM_BASE_LO    0x02f0u
#define MCU_HOST_MEM_BASE_HI    0x02f4u
#define MCU_HOST_CONTEXT        0x02f8u
#define MCU_HOST_PREEMPT        0x02fcu

/* G7.4 second MCU host window (idle/wake and IRQ evidence). */
#define MCU_HOST_EXT_IDLE_CTL       0x1520u
#define MCU_HOST_EXT_IDLE_STATUS    0x1524u
#define MCU_HOST_EXT_IDLE_COUNT     0x1528u
#define MCU_HOST_EXT_WAKE_COUNT     0x152cu
#define MCU_HOST_EXT_IDLE_CYCLES    0x1530u
#define MCU_HOST_EXT_WAKE_LAT_LAST  0x1534u
#define MCU_HOST_EXT_WAKE_LAT_MAX   0x1538u
#define MCU_HOST_EXT_IRQ_NEST_MAX   0x153cu
#define MCU_HOST_EXT_IRQ_COUNT      0x1540u
#define MCU_HOST_EXT_IRQ_PENDING_NEST 0x1544u
#define MCU_HOST_EXT_IRQ_LOST       0x1548u
#define MCU_HOST_EXT_IRQ_ORDER      0x154cu
#define MCU_HOST_EXT_CP_BUSY_MASK   0x1550u
#define MCU_HOST_EXT_IRQ_NESTED_TOTAL 0x1554u
#define MCU_HOST_EXT_BOOT_INFO      0x1558u

/* A2 firmware queue scheduler evidence window (0x1680..0x16af). */
#define MCU_SCHED_BASE              0x1680u
#define MCU_HOST_SCHED_STATE        0x1680u
#define MCU_HOST_SCHED_SUBMITS      0x1684u
#define MCU_HOST_SCHED_DISPATCHES   0x1688u
#define MCU_HOST_SCHED_COMPLETIONS  0x168cu
#define MCU_HOST_SCHED_PREEMPTIONS  0x1690u
#define MCU_HOST_SCHED_FAULTS       0x1694u
#define MCU_HOST_SCHED_QSTATE       0x1698u
#define MCU_HOST_SCHED_ORDER        0x169cu
#define MCU_HOST_SCHED_CP_IRQS      0x16a0u
#define MCU_HOST_SCHED_LAST_FAULT   0x16a4u
#define MCU_HOST_SCHED_PREEMPT_INFO 0x16a8u
#define MCU_HOST_SCHED_PREEMPT_CYCLES 0x16acu
#define MCU_HOST_SCHED_END          0x16b0u

/* A1c kernel command-interface ring evidence window (0x1710..0x173f). */
#define KCMD_HOST_BASE              0x1710u
#define KCMD_HOST_STATE             0x1710u
#define KCMD_HOST_HEAD              0x1714u
#define KCMD_HOST_TAIL              0x1718u
#define KCMD_HOST_DOORBELLS         0x171cu
#define KCMD_HOST_CMDS              0x1720u
#define KCMD_HOST_FAULTS            0x1724u
#define KCMD_HOST_LAST_FAULT        0x1728u
#define KCMD_HOST_FAULT_OFF         0x172cu
#define KCMD_HOST_ENGINE_ACTIVE     0x1730u
#define KCMD_HOST_RING_BASE         0x1734u
#define KCMD_HOST_RING_SIZE         0x1738u
#define KCMD_HOST_LAST_QID          0x173cu
#define KCMD_HOST_END               0x1740u

/* A2b time-slice quantum and host/user-mode doorbell window (0x1760..0x178f). */
#define A2B_HOST_BASE               0x1760u
#define A2B_HOST_SCHED_QUANTUM      0x1760u
#define A2B_HOST_SCHED_SLICES       0x1764u
#define A2B_HOST_SCHED_QUANTUM_EXPIRIES 0x1768u
#define A2B_HOST_SCHED_SLICE_CYCLES 0x176cu
#define A2B_HOST_SCHED_MAX_SLICE_CYCLES 0x1770u
#define A2B_HOST_SCHED_PREEMPT_DEFERRED 0x1774u
#define A2B_HOST_DOORBELL_ACCEPTED  0x1778u
#define A2B_HOST_DOORBELL_INVALID   0x177cu
#define A2B_HOST_DOORBELL_FAULTS    0x1780u
#define A2B_HOST_DOORBELL_LAST      0x1784u
#define A2B_HOST_DOORBELL_PENDING   0x1788u
#define A2B_HOST_DOORBELL_RING      0x178cu
#define A2B_HOST_END                0x1790u

/* Host MCU_STATUS bits. */
#define MCU_STATUS_ENABLED      0x00000001u
#define MCU_STATUS_FW_READY     0x00000002u
#define MCU_STATUS_TRAP         0x00000004u
#define MCU_STATUS_CMD_PENDING  0x00000008u
#define MCU_STATUS_REPLY_PENDING 0x00000010u
#define MCU_STATUS_HOST_IRQ     0x00000020u
#define MCU_STATUS_MCU_IRQ      0x00000040u
#define MCU_STATUS_CP_OWNER     0x00000080u

/* Mailbox commands.  The opcode travels in MBOX_IN_CTL[15:8] and the
 * argument is the full 32-bit MBOX_IN word. */
#define MCU_CMD_PING            0x01u  /* echo arg */
#define MCU_CMD_HEARTBEAT       0x02u  /* return firmware heartbeat */
#define MCU_CMD_GPU_STATUS      0x03u  /* return legacy AuroraTop STATUS */
#define MCU_CMD_MEM_READ        0x04u  /* arg = system addr; return word */
#define MCU_CMD_CTX_CONFIG      0x10u  /* arg = GPU descriptor address */
#define MCU_CMD_DOORBELL        0x11u  /* arg = new CP ring tail */
#define MCU_CMD_FENCE_WAIT      0x12u  /* arg = fence sequence */
#define MCU_CMD_CP_STATUS       0x13u  /* return CP status word */
#define MCU_CMD_CP_HEAD         0x14u  /* return CP ring head */
#define MCU_CMD_PREEMPT         0x15u  /* arg = target context id */
#define MCU_CMD_CTX_SWITCH      0x16u  /* arg = target context id */
#define MCU_CMD_LAUNCH          0x17u  /* arg = 5-word launch spec; builds + submits a DISPATCH */

/* MCU_CMD_LAUNCH spec (5 words in GPU/system memory; arg is the byte address):
 *   [0] code address        [1] constant-bank base
 *   [2] workgroups (x)      [3] threads/workgroup (x)
 *   [4] fence sequence (0 -> 1)
 * The firmware writes the ring header and 64-byte DISPATCH descriptor through
 * the aperture, programs the CP, rings the doorbell and waits for the fence. */
#define MCU_LAUNCH_SPEC_WORDS   5u

#define MCU_CMD_IRQ_MODE        0x18u  /* arg bit0: 1 = handle mailbox in IRQ, 0 = poll */
#define MCU_CMD_IRQ_STATS       0x19u  /* return the IRQ handler entry count */
#define MCU_CMD_IOMMU_REG       0x1au  /* arg = IOMMU MMIO offset (0xa4..0xd4); return it */
#define MCU_CMD_IOMMU_CLEAR     0x1bu  /* clear the sticky IOMMU fault */
#define MCU_CMD_IRQ_HOLD        0x1cu  /* arg = bounded loop count; test nested IRQ */
#define MCU_CMD_BOOT_INFO       0x1du  /* return boot/version/update word */
#define MCU_CMD_UPDATE_CHECK    0x1eu  /* arg = 8-word image header; validate */

/* A2 service split: scheduler, power/idle and boot/update use disjoint
 * mailbox opcode spaces. The legacy opcodes above remain valid aliases. */
#define MCU_CMD_SCHED_CONFIG    0x40u  /* arg = 16-word hardware queue descriptor */
#define MCU_CMD_SCHED_DOORBELL  0x41u  /* arg = queue id */
#define MCU_CMD_SCHED_PREEMPT   0x42u  /* arg = queue id */
#define MCU_CMD_SCHED_QUERY     0x43u  /* arg = field<<8 | queue id */
#define MCU_CMD_SCHED_RESET     0x44u  /* arg = queue id */
#define MCU_CMD_SCHED_MODE      0x45u  /* arg bit0 enable, bit1 clear stats */
#define MCU_CMD_SCHED_STATUS    0x46u  /* arg = 0; packed scheduler state */
#define MCU_CMD_SCHED_RESUME    0x47u  /* arg = queue id */
#define MCU_CMD_SCHED_QUANTUM   0x48u  /* arg = quantum cycles (0 disables) */

#define MCU_CMD_PWR_CTL         0x50u  /* arg = PWR_CTL value */
#define MCU_CMD_PWR_STATUS      0x51u  /* arg = 0; control/idle/irq-mode word */
#define MCU_CMD_PWR_IRQ_MODE    0x52u  /* arg bit0 IRQ vs polled mailbox */

#define MCU_CMD_SVC_BOOT_INFO    0x60u /* arg = 0; boot/update word */
#define MCU_CMD_SVC_UPDATE_CHECK 0x61u /* arg = 8-word image header; validate */

/* A1c kernel command-interface ring service space (0x70..0x7f). */
#define MCU_CMD_KCMD_RING_CTL    0x70u /* arg = 4-word ring config descriptor */
#define MCU_CMD_KCMD_DOORBELL    0x71u /* arg = new producer tail bytes */
#define MCU_CMD_KCMD_CLEAR_FAULT 0x72u /* clear latched ring-command fault */
#define MCU_CMD_KCMD_QUERY       0x73u /* arg = field selector (0..7) */

/* Firmware-owned hardware queue descriptor table (MCU SRAM). */
#define MCU_SCHED_QUEUES        8u
#define MCU_QUEUE_DESC_WORDS    16u
#define MCU_QUEUE_DESC_RING_BASE_LO 0u
#define MCU_QUEUE_DESC_RING_BASE_HI 1u
#define MCU_QUEUE_DESC_RING_SIZE    2u
#define MCU_QUEUE_DESC_TAIL         3u
#define MCU_QUEUE_DESC_FENCE_LO     4u
#define MCU_QUEUE_DESC_FENCE_HI     5u
#define MCU_QUEUE_DESC_QUEUE_ID     6u
#define MCU_QUEUE_DESC_PRIORITY     7u
#define MCU_QUEUE_DESC_FLAGS        8u
#define MCU_QUEUE_DESC_OWNER        9u
#define MCU_QUEUE_DESC_PT_SATP_LO   10u
#define MCU_QUEUE_DESC_PT_SATP_HI   11u
#define MCU_QUEUE_DESC_PT_VMID      12u
#define MCU_QUEUE_DESC_ENGINE       13u
#define MCU_QUEUE_FLAG_PACKET       0x1u
#define MCU_QUEUE_FLAG_PT_ENABLE    0x2u
/* Queue-engine classes (word 13 bits[1:0]). */
#define MCU_QUEUE_ENGINE_SHARED     0u
#define MCU_QUEUE_ENGINE_GRAPHICS   1u
#define MCU_QUEUE_ENGINE_COMPUTE    2u
/* Kernel command-interface ring config descriptor (4 words in GPU memory). */
#define KCMD_RING_CTL_WORDS         4u
#define KCMD_RING_CTL_BASE_LO       0u
#define KCMD_RING_CTL_BASE_HI       1u
#define KCMD_RING_CTL_SIZE          2u
#define KCMD_RING_CTL_TAIL          3u
/* Kernel command-interface ring record (16 bytes): w0 opcode[15:0] |
 * flags[31:16] (flags[7:0] caller owner token, flags[15:8] reserved zero),
 * w1 arg0, w2/w3 little-endian u64 payload. */
#define KCMD_OP_NOP                 0u
#define KCMD_OP_QUEUE_CONFIG        1u
#define KCMD_OP_QUEUE_ENABLE        2u
#define KCMD_OP_QUEUE_DISABLE       3u
#define KCMD_OP_QUEUE_DOORBELL      4u
#define KCMD_OP_QUEUE_PREEMPT       5u
#define KCMD_OP_QUEUE_RESET         6u
#define KCMD_OP_QUEUE_QUERY         7u
/* Kernel ring command fault codes (KCMD_FAULT / LAST_FAULT low byte). */
#define KCMD_ERR_NONE               0u
#define KCMD_ERR_CMD                1u
#define KCMD_ERR_QID                2u
#define KCMD_ERR_ENGINE             3u
#define KCMD_ERR_RING               4u
#define KCMD_ERR_VM                 5u
#define KCMD_ERR_PERM               6u
#define KCMD_ERR_STATE              7u
#define KCMD_ERR_ADDR               8u

/* Queue states (4 bits in MCU_SCHED_QSTATE and SCHED_QUERY field 0). */
#define MCU_QUEUE_EMPTY       0u
#define MCU_QUEUE_CONFIGURED  1u
#define MCU_QUEUE_READY       2u
#define MCU_QUEUE_RUNNING     3u
#define MCU_QUEUE_PAUSED      4u
#define MCU_QUEUE_DONE        5u
#define MCU_QUEUE_FAULT       6u

/* MCU_CMD_SCHED_QUERY field selector: arg = (field << 8) | queue_id. */
#define MCU_QUEUE_QUERY_STATUS    0u
#define MCU_QUEUE_QUERY_FENCE_LO  1u
#define MCU_QUEUE_QUERY_IRQ       2u
#define MCU_QUEUE_QUERY_PREEMPT   3u

/* A2b doorbell service reason codes (A2B_HOST_DOORBELL_LAST[7:4]). */
#define MCU_DB_REASON_OK        0u
#define MCU_DB_REASON_BAD_BITS  1u  /* malformed reserved bits / empty queue mask */
#define MCU_DB_REASON_EMPTY     2u  /* queue slot not configured / unmapped */
#define MCU_DB_REASON_STATE     3u  /* queue present but not CONFIGURED */
#define MCU_DB_REASON_DISABLED  4u  /* queue disabled */
#define MCU_DB_REASON_OWNER     5u  /* owner token mismatch */
#define MCU_DB_REASON_ENGINE    6u  /* engine class mismatch or invalid class */

/* MCU_CMD_UPDATE_CHECK header (8 words in GPU memory). */
#define MCU_UPD_MAGIC           0x47505546u  /* "GPUF" */
#define MCU_UPD_HDR_MAGIC       0u
#define MCU_UPD_HDR_VERSION     1u
#define MCU_UPD_HDR_LENGTH      2u
#define MCU_UPD_HDR_ENTRY       3u
#define MCU_UPD_HDR_CHECKSUM    4u
#define MCU_UPD_HDR_WORDS       8u
#define MCU_UPD_OK              0u
#define MCU_UPD_BAD_MAGIC       1u
#define MCU_UPD_BAD_LENGTH      2u
#define MCU_UPD_BAD_CHECKSUM    3u

/* MCU_REG_BOOT_INFO fields. */
#define MCU_BOOT_VERSION        0x74u   /* G7.4 firmware version */
#define MCU_BOOT_STATUS_SHIFT   8u
#define MCU_BOOT_LEN_SHIFT      16u

/* MCU_REG_IRQ_STATS event codes (2 bits each in IRQ_ORDER). */
#define MCU_IRQ_EV_MAILBOX      1u
#define MCU_IRQ_EV_FENCE        2u
#define MCU_IRQ_EV_PREEMPT      3u

/* Context descriptor in GPU memory (MCU_CMD_CTX_CONFIG reads these words
 * through the 0x8000_0000 aperture). */
#define MCU_CTX_DESC_RING_BASE_LO  0u
#define MCU_CTX_DESC_RING_SIZE     1u
#define MCU_CTX_DESC_TAIL          2u
#define MCU_CTX_DESC_FENCE_SEQ_LO  3u
#define MCU_CTX_DESC_CONTEXT_ID    4u
#define MCU_CTX_DESC_RING_BASE_HI  5u
#define MCU_CTX_DESC_FENCE_SEQ_HI  6u
#define MCU_CTX_DESC_WORDS         7u

#endif /* AURORA_GPU_MCU_H */
