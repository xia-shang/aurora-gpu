/*
 * Aurora GPU firmware / front-end processor ABI.
 *
 * The MCU is a PicoRV32 (RV32IC: RV32I + compact extension) core inside AuroraTop.  It boots from a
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
#define MCU_MMIO_BYTES      0x00000400u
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
/* A2c firmware packet-producer evidence mirrors (0x1c0..0x1e0). */
#define MCU_REG_PKT_JOBS                 0x1c0u
#define MCU_REG_PKT_BUILT                0x1c4u
#define MCU_REG_PKT_DWORDS               0x1c8u
#define MCU_REG_PKT_LAST                 0x1ccu
#define MCU_REG_PKT_TAIL                 0x1d0u
#define MCU_REG_PKT_HEAD                 0x1d4u
#define MCU_REG_PKT_BASE                 0x1d8u
#define MCU_REG_PKT_BYTES                0x1dcu
#define MCU_REG_PKT_FENCE                0x1e0u
/* A2c persistent boot/update metadata (0x1e4..0x264). Slot block layout:
 * flags, version, length, payload GPU address, SHA-256 digest words 0..7. */
#define MCU_REG_BOOT_SLOT0               0x1e4u
#define MCU_REG_BOOT_SLOT1               0x214u
#define MCU_BOOT_SLOT_FLAGS              0x0u
#define MCU_BOOT_SLOT_VERSION            0x4u
#define MCU_BOOT_SLOT_LEN                0x8u
#define MCU_BOOT_SLOT_ADDR               0xcu
#define MCU_BOOT_SLOT_HASH               0x10u
#define MCU_BOOT_F_VALID                 0x1u
#define MCU_BOOT_F_ACTIVE                0x2u
#define MCU_BOOT_F_PENDING               0x4u
#define MCU_BOOT_F_BOOT_OK               0x8u
/* G7.5b live-update candidate phase in [6:4] (1 header prepared, 2 payload
 * staged, 3 SHA-256 verified) plus bit7 atomic commit journal marker. */
#define MCU_BOOT_F_PHASE_MASK            0x70u
#define MCU_BOOT_F_PREPARED              0x10u
#define MCU_BOOT_F_PAYLOAD               0x20u
#define MCU_BOOT_F_VERIFIED              0x30u
#define MCU_BOOT_F_COMMITTED             0x80u
#define MCU_REG_BOOT_ROLLBACK_CTR        0x244u
#define MCU_REG_BOOT_ROLLBACK_COUNT      0x248u
#define MCU_REG_BOOT_UPDATE_ACCEPTED     0x24cu
#define MCU_REG_BOOT_UPDATE_REJECTED     0x250u
#define MCU_REG_BOOT_DOWNGRADE_REJECTED  0x254u
#define MCU_REG_BOOT_LAST_STATUS         0x258u
#define MCU_REG_BOOT_LAST_VERSION        0x25cu
#define MCU_REG_BOOT_LAST_FAULT          0x260u
#define MCU_REG_BOOT_COUNT               0x264u
/* A2d persistent queue-state store (0x268..0x3bf) and completion-ring
 * evidence mirrors (0x3c0..0x3f4). The slot registers and the global
 * scheduler state are MCU-surviving RTL registers written by the firmware
 * on descriptor/state mutations; they survive MCU_CTL reset. PERSIST_CTL
 * bit0 (W1P) wipes every persisted slot/global and increments the wipe
 * counter; the same pulse is generated by the host A2D_PERSIST_CTL W1P. */
#define MCU_REG_PERSIST_CTL              0x268u /* W1P bit0 wipe persisted state */
#define MCU_REG_PERSIST_GSTATE           0x26cu /* RW bit0 scheduler enabled */
#define MCU_REG_PERSIST_QUANTUM          0x270u /* RW persisted time-slice quantum */
#define MCU_REG_PERSIST_STATUS           0x274u /* RO [7:0] valid slot mask */
#define MCU_REG_PERSIST_WIPE_COUNT       0x278u /* RO explicit wipe events */
#define MCU_REG_PERSIST_SLOT_BASE        0x280u /* 8 slots, stride 40 bytes */
#define MCU_PERSIST_SLOT_STRIDE          0x28u
#define MCU_PERSIST_SLOT_WORDS           10u
#define MCU_PERSIST_RING_BASE_LO         0x00u
#define MCU_PERSIST_RING_BASE_HI         0x04u
#define MCU_PERSIST_RING_SIZE            0x08u
#define MCU_PERSIST_TAIL                 0x0cu
#define MCU_PERSIST_FENCE_LO             0x10u
#define MCU_PERSIST_FENCE_HI             0x14u
#define MCU_PERSIST_PT_SATP_LO           0x18u
#define MCU_PERSIST_PT_SATP_HI           0x1cu
#define MCU_PERSIST_META                 0x20u
#define MCU_PERSIST_AUX                  0x24u
#define MCU_PERSIST_META_VALID           0x80000000u
/* Completion-ring evidence mirrors (firmware-owned, host read-only via A2D). */
#define MCU_REG_CQ_BASE_LO               0x3c0u
#define MCU_REG_CQ_BASE_HI               0x3c4u
#define MCU_REG_CQ_SIZE                  0x3c8u
#define MCU_REG_CQ_ENTRY_SIZE            0x3ccu
#define MCU_REG_CQ_TAIL                  0x3d0u
#define MCU_REG_CQ_COUNT                 0x3d4u
#define MCU_REG_CQ_SEQ                   0x3d8u
#define MCU_REG_CQ_FAULTS                0x3dcu
#define MCU_REG_CQ_STATUS                0x3e0u
#define MCU_REG_CQ_LAST_FAULT            0x3e4u
#define MCU_REG_CQ_LAST_RECORD           0x3e8u
#define MCU_REG_PERSIST_RESTORED         0x3ecu
#define MCU_REG_PERSIST_RESTORE_FAULTS   0x3f0u
#define MCU_REG_PERSIST_LAST_FAULT       0x3f4u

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

/* G7.4 service-split ownership/access-control and isolated evidence window
 * (0x2780..0x27df), assigned disjoint tail. Two service groups share the same
 * layout: PM (power/clock) at +0x10 and SEC (update/security) at +0x38. */
#define MCU_HOST_G74_BASE           0x2780u
#define MCU_HOST_G74_CAP            0x2780u
#define MCU_HOST_G74_STATUS         0x2784u
#define MCU_HOST_G74_RESERVED0      0x2788u
#define MCU_HOST_G74_RESERVED1      0x278cu
#define MCU_HOST_G74_PM_STATE       0x2790u
#define MCU_HOST_G74_PM_COUNTERS    0x2794u
#define MCU_HOST_G74_PM_LAST_ACCEPT 0x2798u
#define MCU_HOST_G74_PM_LAST_ACCEPT_ARG 0x279cu
#define MCU_HOST_G74_PM_LAST_REJECT 0x27a0u
#define MCU_HOST_G74_PM_LAST_REJECT_ARG 0x27a4u
#define MCU_HOST_G74_PM_LAST_FAULT  0x27a8u
#define MCU_HOST_G74_PM_DOMAIN_STATE 0x27acu
#define MCU_HOST_G74_PM_LAST_AUTH   0x27b0u
#define MCU_HOST_G74_PM_RESERVED    0x27b4u
#define MCU_HOST_G74_SEC_STATE      0x27b8u
#define MCU_HOST_G74_SEC_COUNTERS   0x27bcu
#define MCU_HOST_G74_SEC_LAST_ACCEPT 0x27c0u
#define MCU_HOST_G74_SEC_LAST_ACCEPT_ARG 0x27c4u
#define MCU_HOST_G74_SEC_LAST_REJECT 0x27c8u
#define MCU_HOST_G74_SEC_LAST_REJECT_ARG 0x27ccu
#define MCU_HOST_G74_SEC_LAST_FAULT 0x27d0u
#define MCU_HOST_G74_SEC_DOMAIN_STATE 0x27d4u
#define MCU_HOST_G74_SEC_LAST_AUTH  0x27d8u
#define MCU_HOST_G74_SEC_RESERVED   0x27dcu
#define MCU_HOST_G74_END            0x27e0u
#define MCU_G74_CAP_VALUE           0x0008A201u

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

/* A2c packet-producer evidence and persistent boot/update metadata window
 * (0x17a0..0x184f). */
#define A2C_HOST_BASE               0x17a0u
#define A2C_HOST_PKT_JOBS           0x17a0u
#define A2C_HOST_PKT_BUILT          0x17a4u
#define A2C_HOST_PKT_DWORDS         0x17a8u
#define A2C_HOST_PKT_LAST           0x17acu
#define A2C_HOST_PKT_TAIL           0x17b0u
#define A2C_HOST_PKT_HEAD           0x17b4u
#define A2C_HOST_PKT_BASE           0x17b8u
#define A2C_HOST_PKT_BYTES          0x17bcu
#define A2C_HOST_PKT_FENCE          0x17c0u
#define A2C_HOST_BOOT_SLOT0_FLAGS   0x17c4u
#define A2C_HOST_BOOT_SLOT0_VERSION 0x17c8u
#define A2C_HOST_BOOT_SLOT0_LEN     0x17ccu
#define A2C_HOST_BOOT_SLOT0_ADDR    0x17d0u
#define A2C_HOST_BOOT_SLOT0_HASH    0x17d4u
#define A2C_HOST_BOOT_SLOT1_FLAGS   0x17f4u
#define A2C_HOST_BOOT_SLOT1_VERSION 0x17f8u
#define A2C_HOST_BOOT_SLOT1_LEN     0x17fcu
#define A2C_HOST_BOOT_SLOT1_ADDR    0x1800u
#define A2C_HOST_BOOT_SLOT1_HASH    0x1804u
#define A2C_HOST_BOOT_ROLLBACK_CTR  0x1824u
#define A2C_HOST_BOOT_ROLLBACK_COUNT 0x1828u
#define A2C_HOST_BOOT_UPDATE_ACCEPTED 0x182cu
#define A2C_HOST_BOOT_UPDATE_REJECTED 0x1830u
#define A2C_HOST_BOOT_DOWNGRADE_REJECTED 0x1834u
#define A2C_HOST_BOOT_LAST_STATUS   0x1838u
#define A2C_HOST_BOOT_LAST_VERSION  0x183cu
#define A2C_HOST_BOOT_LAST_FAULT    0x1840u
#define A2C_HOST_BOOT_COUNT         0x1844u
#define A2C_HOST_END                0x1850u

/* A2d queue-state persistence and completion-queue evidence window
 * (0x1900..0x197f). Persisted slot storage and global scheduler state are
 * RTL registers; completion config/tail/count/fault evidence are firmware
 * mirrors. See docs/11-gpu-mcu.md section 3.1f. */
#define A2D_HOST_BASE               0x1900u
#define A2D_HOST_PERSIST_CTL        0x1900u
#define A2D_HOST_PERSIST_VALID      0x1904u
#define A2D_HOST_PERSIST_WIPE_COUNT 0x1908u
#define A2D_HOST_QDESC_SEL          0x190cu
#define A2D_HOST_QDESC_META         0x1910u
#define A2D_HOST_QDESC_BASE_LO      0x1914u
#define A2D_HOST_QDESC_BASE_HI      0x1918u
#define A2D_HOST_QDESC_SIZE         0x191cu
#define A2D_HOST_QDESC_TAIL         0x1920u
#define A2D_HOST_QDESC_FENCE_LO     0x1924u
#define A2D_HOST_QDESC_FENCE_HI     0x1928u
#define A2D_HOST_QDESC_SATP_LO      0x192cu
#define A2D_HOST_QDESC_SATP_HI      0x1930u
#define A2D_HOST_QDESC_AUX          0x1934u
#define A2D_HOST_PERSIST_RESTORED   0x1938u
#define A2D_HOST_PERSIST_RESTORE_FAULTS 0x193cu
#define A2D_HOST_PERSIST_LAST_FAULT 0x1940u
#define A2D_HOST_PERSIST_GSTATE     0x1944u
#define A2D_HOST_PERSIST_QUANTUM    0x1948u
#define A2D_HOST_RESERVED_0         0x194cu
#define A2D_HOST_CQ_BASE_LO         0x1950u
#define A2D_HOST_CQ_BASE_HI         0x1954u
#define A2D_HOST_CQ_SIZE            0x1958u
#define A2D_HOST_CQ_ENTRY_SIZE      0x195cu
#define A2D_HOST_CQ_TAIL            0x1960u
#define A2D_HOST_CQ_COUNT           0x1964u
#define A2D_HOST_CQ_SEQ             0x1968u
#define A2D_HOST_CQ_FAULTS          0x196cu
#define A2D_HOST_CQ_STATUS          0x1970u
#define A2D_HOST_CQ_LAST_FAULT      0x1974u
#define A2D_HOST_CQ_LAST_RECORD     0x1978u
#define A2D_HOST_RESERVED_1         0x197cu
#define A2D_HOST_END                0x1980u

/* A2e hardware completion-queue writer evidence/control mirrors. The firmware
 * mirror block lives at absolute CPU address 0x5000..0x50ff (MCU_MMIO offset
 * 0x1000..0x10ff): registers 0x00..0x7c mirror the host HWCQ window and
 * 0x80..0x94 stage/submit a queue-scheduler completion event. The hardware
 * engine validates config/event fields, builds the little-endian 32/64-byte
 * record and writes it through the MCU aperture/device IOMMU DMA path. */
#define MCU_HWCQ_BASE                     0x1000u
#define MCU_REG_HWCQ_CTL                  0x1000u
#define MCU_REG_HWCQ_CMD                  0x1004u
#define MCU_REG_HWCQ_CFG_BASE_LO          0x1008u
#define MCU_REG_HWCQ_CFG_BASE_HI          0x100cu
#define MCU_REG_HWCQ_CFG_SIZE             0x1010u
#define MCU_REG_HWCQ_CFG_ENTRY_SIZE       0x1014u
#define MCU_REG_HWCQ_BASE_LO              0x1018u
#define MCU_REG_HWCQ_BASE_HI              0x101cu
#define MCU_REG_HWCQ_SIZE                 0x1020u
#define MCU_REG_HWCQ_ENTRY_SIZE           0x1024u
#define MCU_REG_HWCQ_STATUS               0x1028u
#define MCU_REG_HWCQ_TAIL                 0x102cu
#define MCU_REG_HWCQ_COUNT                0x1030u
#define MCU_REG_HWCQ_SEQ                  0x1034u
#define MCU_REG_HWCQ_LAST_RECORD          0x1038u
#define MCU_REG_HWCQ_FAULTS               0x103cu
#define MCU_REG_HWCQ_LAST_FAULT           0x1040u
#define MCU_REG_HWCQ_FAULT_ADDR_LO        0x1044u
#define MCU_REG_HWCQ_FAULT_ADDR_HI        0x1048u
#define MCU_REG_HWCQ_FAULT_DATA           0x104cu
#define MCU_REG_HWCQ_IRQ_STATUS           0x1050u
#define MCU_REG_HWCQ_IRQ_MASK             0x1054u
#define MCU_REG_HWCQ_IRQ_CLEAR            0x1058u
#define MCU_REG_HWCQ_WRITES               0x105cu
#define MCU_REG_HWCQ_LAST_CYCLES           0x1060u
#define MCU_REG_HWCQ_COMMITS              0x1064u
#define MCU_REG_HWCQ_CFG_COUNT            0x1068u
#define MCU_REG_HWCQ_ABORTS               0x106cu
#define MCU_REG_HWCQ_EV_W1                0x1080u
#define MCU_REG_HWCQ_EV_HEAD              0x1084u
#define MCU_REG_HWCQ_EV_PAYLOAD           0x1088u
#define MCU_REG_HWCQ_EV_FENCE_LO          0x108cu
#define MCU_REG_HWCQ_EV_FENCE_HI          0x1090u
#define MCU_REG_HWCQ_EV_SUBMIT            0x1094u
#define MCU_HWCQ_STATUS_CONFIGURED        0x1u
#define MCU_HWCQ_STATUS_ENABLED           0x2u
#define MCU_HWCQ_STATUS_BUSY              0x4u
#define MCU_HWCQ_STATUS_FAULT             0x8u
#define MCU_HWCQ_STATUS_EVENT_DONE        0x10u
#define MCU_HWCQ_STATUS_IRQ_PENDING       0x20u
#define MCU_HWCQ_STATUS_IRQ_LINE          0x80u
#define MCU_HWCQ_STATUS_FULL              0x40u
#define MCU_HWCQ_IRQ_COMPLETE             0x1u
#define MCU_HWCQ_IRQ_FAULT                0x2u
#define MCU_HWCQ_ERR_NONE                 0u
#define MCU_HWCQ_ERR_ADDR                 1u
#define MCU_HWCQ_ERR_SIZE                 2u
#define MCU_HWCQ_ERR_ENTRY                3u
#define MCU_HWCQ_ERR_NOT_READY            4u
#define MCU_HWCQ_ERR_BUSY                 5u
#define MCU_HWCQ_ERR_EVENT                6u
#define MCU_HWCQ_ERR_DMA                  8u
#define MCU_HWCQ_ERR_FULL                 7u

/* A2e hardware completion-queue host window (0x1a00..0x1a7f). */
#define HWCQ_HOST_BASE              0x1a00u
#define HWCQ_HOST_CTL               0x1a00u
#define HWCQ_HOST_CMD               0x1a04u
#define HWCQ_HOST_CFG_BASE_LO       0x1a08u
#define HWCQ_HOST_CFG_BASE_HI       0x1a0cu
#define HWCQ_HOST_CFG_SIZE          0x1a10u
#define HWCQ_HOST_CFG_ENTRY_SIZE    0x1a14u
#define HWCQ_HOST_BASE_LO           0x1a18u
#define HWCQ_HOST_BASE_HI           0x1a1cu
#define HWCQ_HOST_SIZE              0x1a20u
#define HWCQ_HOST_ENTRY_SIZE        0x1a24u
#define HWCQ_HOST_STATUS            0x1a28u
#define HWCQ_HOST_TAIL              0x1a2cu
#define HWCQ_HOST_COUNT             0x1a30u
#define HWCQ_HOST_SEQ               0x1a34u
#define HWCQ_HOST_LAST_RECORD       0x1a38u
#define HWCQ_HOST_FAULTS            0x1a3cu
#define HWCQ_HOST_LAST_FAULT        0x1a40u
#define HWCQ_HOST_FAULT_ADDR_LO     0x1a44u
#define HWCQ_HOST_FAULT_ADDR_HI     0x1a48u
#define HWCQ_HOST_FAULT_DATA        0x1a4cu
#define HWCQ_HOST_IRQ_STATUS        0x1a50u
#define HWCQ_HOST_IRQ_MASK          0x1a54u
#define HWCQ_HOST_IRQ_CLEAR         0x1a58u
#define HWCQ_HOST_WRITES            0x1a5cu
#define HWCQ_HOST_LAST_CYCLES       0x1a60u
#define HWCQ_HOST_COMMITS           0x1a64u
#define HWCQ_HOST_CFG_COUNT         0x1a68u
#define HWCQ_HOST_ABORTS            0x1a6cu
#define HWCQ_HOST_END               0x1a80u

/* A2g bounded multi-entry event-queue + completion IRQ coalescing host window
 * (0x1a80..0x1aff). The queue holds 8 pending staged events beyond the active
 * DMA record; completion IRQ coalescing is opt-in and fault IRQ stays
 * immediate. Exact contract in docs/11-gpu-mcu.md sections 3.1h/4.16. */
#define EVQ_HOST_BASE               0x1a80u
#define EVQ_HOST_CTL                0x1a80u
#define EVQ_HOST_THRESHOLD          0x1a84u
#define EVQ_HOST_TIMER              0x1a88u
#define EVQ_HOST_PERSIST_CTL        0x1a8cu
#define EVQ_HOST_STATUS             0x1a90u
#define EVQ_HOST_QUEUE_COUNT        0x1a94u
#define EVQ_HOST_QUEUE_DEPTH        0x1a98u
#define EVQ_HOST_ENQUEUED           0x1a9cu
#define EVQ_HOST_DISCARDED          0x1aa0u
#define EVQ_HOST_FULL_REJECTS       0x1aa4u
#define EVQ_HOST_HIGH_WATER         0x1aa8u
#define EVQ_HOST_IRQ_PENDING        0x1aacu
#define EVQ_HOST_IRQ_EVENTS         0x1ab0u
#define EVQ_HOST_IRQ_RAISED         0x1ab4u
#define EVQ_HOST_IRQ_THRESHOLD_HITS 0x1ab8u
#define EVQ_HOST_IRQ_TIMER_HITS     0x1abcu
#define EVQ_HOST_IRQ_LAST_CYCLES    0x1ac0u
#define EVQ_HOST_IRQ_CLEAR          0x1ac4u
#define EVQ_HOST_EV_W1              0x1ac8u
#define EVQ_HOST_EV_HEAD            0x1accu
#define EVQ_HOST_EV_PAYLOAD         0x1ad0u
#define EVQ_HOST_EV_FENCE_LO        0x1ad4u
#define EVQ_HOST_EV_FENCE_HI        0x1ad8u
#define EVQ_HOST_EV_SUBMIT          0x1adcu
#define EVQ_HOST_EV_RESULT          0x1ae0u
#define EVQ_HOST_END                0x1b00u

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
#define MCU_CMD_SCHED_PERSIST   0x4au  /* arg: bit0 wipe, bit1 save all */
#define MCU_CMD_CQ_CONFIG       0x4bu  /* arg = 4-word completion ring cfg */

#define MCU_CMD_PWR_CTL         0x50u  /* arg = PWR_CTL value */
#define MCU_CMD_PWR_STATUS      0x51u  /* arg = 0; control/idle/irq-mode word */
#define MCU_CMD_PWR_IRQ_MODE    0x52u  /* arg bit0 IRQ vs polled mailbox */

#define MCU_CMD_SVC_BOOT_INFO    0x60u /* arg = 0; boot/update word */
#define MCU_CMD_SVC_UPDATE_CHECK 0x61u /* arg = 16-word image header; validate */
#define MCU_CMD_SVC_BOOT_ROLLBACK 0x62u /* arg = 0; explicit rollback to prior valid slot */
/* G7.5b bounded live-update protocol (SEC service space 0x60..0x6f):
 * PREPARE header -> PAYLOAD staged -> VERIFY hash -> COMMIT atomic slot
 * switch -> boot or ACTIVATE completes floor persistence/activation.
 * Each step persists durable state; power loss between steps is recovered
 * deterministically by boot_start(). */
#define MCU_CMD_SVC_UPDATE_PREPARE  0x63u /* arg = 16-word header GPU address */
#define MCU_CMD_SVC_UPDATE_PAYLOAD  0x64u /* arg = 0; mark payload staged */
#define MCU_CMD_SVC_UPDATE_VERIFY   0x65u /* arg = 0; SHA-256 verify candidate */
#define MCU_CMD_SVC_UPDATE_COMMIT   0x66u /* arg = 0; atomic commit record */
#define MCU_CMD_SVC_UPDATE_ACTIVATE 0x67u /* arg = 0; activate committed slot */

/* G7.5c/G7.4c bounded NVM/root-of-trust and extended service split:
 * signed manifest magic/header at 128-byte payload offset, NVM erase/info and
 * telemetry query over new service ids 2 (NVM) and 3 (TELEM). The legacy
 * 0x80..0x84 PM/SEC control commands and G74 window remain unchanged. */
#define MCU_UPD_MAGIC_SIGNED       0x47505553u /* "GPUS" */
#define MCU_UPD_SIGNED_HDR_WORDS   32u
#define MCU_UPD_SIGNED_PAYLOAD_OFFSET 128u
#define MCU_UPD_HDR_FLOOR          5u
#define MCU_UPD_SIGNED_KEY         16u
#define MCU_UPD_SIGNED_SIG         18u
#define MCU_ROT_KEY0               0x4155524Fu
#define MCU_ROT_KEY1               0x524F4F54u
#define MCU_ROT_SIG_BYTES          72u
#define MCU_BOOT_F_SIGNED          0x80000000u
#define MCU_CMD_SVC_NVM_ERASE      0x90u
#define MCU_CMD_SVC_NVM_INFO       0x91u
#define MCU_CMD_SVC_TELEM_QUERY    0xa0u
#define MCU_CMD_SVC_EXT_CLAIM      0x85u
#define MCU_CMD_SVC_EXT_AUTH       0x86u
#define MCU_CMD_SVC_EXT_RELEASE    0x87u
#define MCU_CMD_SVC_EXT_QUERY      0x88u
#define MCU_CMD_SVC_EXT_CLEAR      0x89u
#define MCU_CMD_SVC_EXT_CAP        0x8au
#define MCU_SVC_NVM                2u
#define MCU_SVC_TELEM              3u
#define MCU_SVC_EXT_CAP_VALUE      0x00000301u

/* G7.4 service-split access control and isolated evidence mailbox space
 * (0x80..0x84). The MCU mailbox front-end enforces per-service ownership,
 * one-shot authorization and isolated fault/status evidence around the
 * existing power/clock (0x50..0x5f) and update/security (0x60..0x6f) service
 * spaces. Default reset state is open (legacy opcodes behave as before). */
#define MCU_CMD_SVC_CLAIM       0x80u /* arg = (svc<<24)|(owner<<16); reserve service */
#define MCU_CMD_SVC_AUTH        0x81u /* arg = (svc<<24)|(owner<<16); one-shot grant */
#define MCU_CMD_SVC_RELEASE     0x82u /* arg = (svc<<24)|(owner<<16); release lock */
#define MCU_CMD_SVC_QUERY       0x83u /* arg = (svc<<24)|(field<<16); read evidence */
#define MCU_CMD_SVC_CLEAR       0x84u /* arg = (svc<<24)|(owner<<16); clear evidence */
#define MCU_SVC_PM              0u    /* power/clock service channel */
#define MCU_SVC_SEC             1u    /* update/security service channel */
#define MCU_SVC_QUERY_STATE     0u
#define MCU_SVC_QUERY_COUNTERS  1u
#define MCU_SVC_QUERY_LAST_ACCEPT 2u
#define MCU_SVC_QUERY_LAST_ACCEPT_ARG 3u
#define MCU_SVC_QUERY_LAST_REJECT 4u
#define MCU_SVC_QUERY_LAST_REJECT_ARG 5u
#define MCU_SVC_QUERY_LAST_FAULT 6u
#define MCU_SVC_QUERY_DOMAIN    7u
#define MCU_SVC_QUERY_LAST_AUTH 8u
#define MCU_SVC_OK              0u
#define MCU_SVC_ERR_ARG         1u    /* bad service id / owner / reserved field */
#define MCU_SVC_ERR_LOCKED      2u    /* claim while already locked */
#define MCU_SVC_ERR_OPEN        3u    /* auth/release while service is open */
#define MCU_SVC_ERR_OWNER       4u    /* owner token mismatch */
#define MCU_SVC_ERR_AUTH        5u    /* service command without fresh auth */
#define MCU_SVC_ERR_OP          6u    /* unknown service/control opcode */

/* A1c kernel command-interface ring service space (0x70..0x7f). */
#define MCU_CMD_KCMD_RING_CTL    0x70u /* arg = 4-word ring config descriptor */
#define MCU_CMD_KCMD_DOORBELL    0x71u /* arg = new producer tail bytes */
#define MCU_CMD_KCMD_CLEAR_FAULT 0x72u /* clear latched ring-command fault */
#define MCU_CMD_KCMD_QUERY       0x73u /* arg = field selector (0..7) */

/* A2c firmware packet-producer job (scheduler service space). arg is the GPU
 * address of a little-endian job spec built by the firmware into packets and
 * descriptors in GPU memory; the spec layout is documented in
 * docs/11-gpu-mcu.md §4.12 and implemented by MCU_CMD_PKT_JOB. */
#define MCU_CMD_PKT_JOB          0x49u
#define MCU_PKT_KIND_CONTROL     0u
#define MCU_PKT_KIND_DISPATCH    1u
#define MCU_PKT_KIND_DRAW        2u
#define MCU_PKT_KIND_COPY        3u
#define MCU_PKT_KIND_FILL        4u
#define MCU_PKT_JOB_WORDS        31u
#define MCU_PKT_JOB_KIND         0u
#define MCU_PKT_JOB_QID          1u
#define MCU_PKT_JOB_RING_BASE    2u
#define MCU_PKT_JOB_RING_SIZE    3u
#define MCU_PKT_JOB_FENCE_LO     4u
#define MCU_PKT_JOB_FENCE_HI     5u
#define MCU_PKT_JOB_PRIORITY     6u
#define MCU_PKT_JOB_OWNER        7u
#define MCU_PKT_JOB_ENGINE       8u
#define MCU_PKT_JOB_DESC         9u
#define MCU_PKT_JOB_TS_ADDR      10u
/* DISPATCH layout words 11..19; DRAW layout words 11..30. */
#define MCU_PKT_DISP_CODE        11u
#define MCU_PKT_DISP_CONST       12u
#define MCU_PKT_DISP_ENTRY       13u
#define MCU_PKT_DISP_GX          14u
#define MCU_PKT_DISP_GY          15u
#define MCU_PKT_DISP_GZ          16u
#define MCU_PKT_DISP_BX          17u
#define MCU_PKT_DISP_BY          18u
#define MCU_PKT_DISP_BZ          19u
#define MCU_PKT_DRAW_VS_CODE     11u
#define MCU_PKT_DRAW_VS_CONST    12u
#define MCU_PKT_DRAW_VS_GX       13u
#define MCU_PKT_DRAW_VS_GY       14u
#define MCU_PKT_DRAW_VS_GZ       15u
#define MCU_PKT_DRAW_VS_BX       16u
#define MCU_PKT_DRAW_VS_BY       17u
#define MCU_PKT_DRAW_VS_BZ       18u
#define MCU_PKT_DRAW_TRI_COUNT   19u
#define MCU_PKT_DRAW_VERTEX_BASE 20u
#define MCU_PKT_DRAW_FRAG_BASE   21u
#define MCU_PKT_DRAW_FB_BASE     22u
#define MCU_PKT_DRAW_COUNT_ADDR  23u
#define MCU_PKT_DRAW_FS_CODE     24u
#define MCU_PKT_DRAW_FS_CONST    25u
#define MCU_PKT_DRAW_FLAGS       26u
#define MCU_PKT_DRAW_VIEW_W      27u
#define MCU_PKT_DRAW_VIEW_H      28u
#define MCU_PKT_DRAW_DEPTH_BASE  29u
#define MCU_PKT_DRAW_VERTEX_COUNT 30u
/* A5c COPY/FILL layout words 11..20. COPY/FILL descriptors are built in GPU
 * memory at MCU_PKT_JOB_DESC (64 bytes, 32-byte aligned); mode bit1 requests a
 * scatter-gather list descriptor with list_count/list_addr fields. */
#define MCU_PKT_COPY_SRC_LO       11u
#define MCU_PKT_COPY_SRC_HI       12u
#define MCU_PKT_COPY_DST_LO       13u
#define MCU_PKT_COPY_DST_HI       14u
#define MCU_PKT_COPY_LEN          15u
#define MCU_PKT_COPY_PATTERN      16u
#define MCU_PKT_COPY_MODE         17u
#define MCU_PKT_COPY_LIST_COUNT   18u
#define MCU_PKT_COPY_LIST_ADDR_LO 19u
#define MCU_PKT_COPY_LIST_ADDR_HI 20u
#define MCU_PKT_COPY_MODE_LIST    0x2u
/* Packet fault/status codes returned by MCU_CMD_PKT_JOB. */
#define MCU_PKT_OK               0u
#define MCU_PKT_ERR_KIND         1u
#define MCU_PKT_ERR_QID          2u
#define MCU_PKT_ERR_STATE        3u
#define MCU_PKT_ERR_RING         4u
#define MCU_PKT_ERR_DESC         5u
#define MCU_PKT_ERR_FLAGS        6u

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
#define KCMD_OP_CQ_CONFIG           8u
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
#define KCMD_ERR_CQ                 9u
/* A2d completion-ring config descriptor (4 words in GPU memory). */
#define MCU_CQ_CFG_WORDS            4u
#define MCU_CQ_CFG_BASE_LO          0u
#define MCU_CQ_CFG_BASE_HI          1u
#define MCU_CQ_CFG_SIZE             2u
#define MCU_CQ_CFG_ENTRY_SIZE       3u
#define MCU_CQ_OK                   0u
#define MCU_CQ_ERR_ADDR             1u
#define MCU_CQ_ERR_SIZE             2u
#define MCU_CQ_ERR_ENTRY            3u
#define MCU_CQ_ERR_DESC             4u
/* A2d device-memory completion record format (little-endian u32 words).
 * 32-byte canonical record, optionally padded to a 64-byte entry stride.
 *   w0 magic (MCU_CQ_MAGIC)
 *   w1 qid[7:0] | engine[15:8] | status[23:16] | flags[31:24]
 *   w2 record sequence
 *   w3 queue fence low, w4 queue fence high
 *   w5 queue head byte index
 *   w6 payload/tag (status-specific), w7 reserved zero
 * Entry sizes 32 and 64 are supported; bytes 32..63 of a 64-byte entry are
 * zero-filled. */
#define MCU_CQ_MAGIC                0xA2D0C001u
#define MCU_CQ_RECORD_BYTES         32u
#define MCU_CQ_ENTRY_32             32u
#define MCU_CQ_ENTRY_64             64u
#define MCU_CQ_STATUS_COMPLETE      0u
#define MCU_CQ_STATUS_PREEMPT       1u
#define MCU_CQ_STATUS_FAULT         2u
#define MCU_CQ_STATUS_RESET         3u
#define MCU_CQ_FLAG_FAULT           0x01u
#define MCU_CQ_FLAG_PREEMPT         0x02u
#define MCU_CQ_FLAG_RESET           0x04u
#define MCU_CQ_FLAG_DEFERRED        0x08u
/* A2d queue-restore status/fault codes (PERSIST_RESTORE_* evidence). */
#define MCU_PERSIST_F_NONE          0u
#define MCU_PERSIST_F_BAD_STATE     1u
#define MCU_PERSIST_F_INFLIGHT      2u
#define MCU_PERSIST_F_RING          3u
#define MCU_PERSIST_F_TAIL          4u
#define MCU_PERSIST_F_FLAGS         5u
#define MCU_PERSIST_F_ENGINE        6u
#define MCU_PERSIST_F_PRIORITY      7u
#define MCU_PERSIST_F_VM            8u
#define MCU_QUEUE_FAULT_RESTORE     0x60u
#define MCU_PERSIST_ARG_WIPE        0x1u
#define MCU_PERSIST_ARG_SAVE_ALL    0x2u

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

/* MCU_CMD_UPDATE_CHECK extended header (16 words = 64 bytes in GPU memory).
 * Words 0..4 keep the G7.4 header; words 5..7 are reserved zero; words 8..15
 * carry the SHA-256 digest of the payload (length bytes at header+64), each
 * word the big-endian 32-bit SHA-256 digest word. The payload length must be
 * 4-byte aligned and <= MCU_RAM_BYTES. */
#define MCU_UPD_MAGIC           0x47505546u  /* "GPUF" */
#define MCU_UPD_HDR_MAGIC       0u
#define MCU_UPD_HDR_VERSION     1u
#define MCU_UPD_HDR_LENGTH      2u
#define MCU_UPD_HDR_ENTRY       3u
#define MCU_UPD_HDR_CHECKSUM    4u
#define MCU_UPD_HDR_HASH        8u
#define MCU_UPD_HDR_WORDS       16u
#define MCU_UPD_PAYLOAD_OFFSET  64u
#define MCU_UPD_OK              0u
#define MCU_UPD_BAD_MAGIC       1u
#define MCU_UPD_BAD_LENGTH      2u
#define MCU_UPD_BAD_CHECKSUM    3u
#define MCU_UPD_BAD_HASH        4u
#define MCU_UPD_BAD_VERSION     5u
#define MCU_UPD_ROLLED_BACK     6u
#define MCU_UPD_NO_ROLLBACK_SLOT 7u
#define MCU_UPD_BAD_HDR         8u
#define MCU_UPD_INCOMPLETE      9u  /* header prepared (payload absent) discarded at boot */
#define MCU_UPD_UNVERIFIED      10u /* payload staged but not hash-verified discarded at boot */
#define MCU_UPD_UNCOMMITTED     11u /* verified but uncommitted candidate discarded at boot */
#define MCU_UPD_RECOVERED       12u /* committed candidate activated at boot after interruption */
#define MCU_UPD_NOT_READY       13u /* out-of-order protocol step / no candidate */
#define MCU_UPD_SRC_UPDATE      0u
#define MCU_UPD_SRC_BOOT        1u
#define MCU_UPD_SRC_ROLLBACK    2u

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
