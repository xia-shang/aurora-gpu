"""Host MMIO window layout checks.

These guard a class of bug we hit during the G6.3/G7.4 integration: a new
multi-register block silently overlapped an existing counter block, so the
driver read one block's counters as another's. The simulator constants in
``sim/main.cpp`` must also match ``HostRegs`` exactly.
"""

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOST_SCALA = ROOT / "hw/src/main/scala/aurora/Host.scala"
SIM_MAIN = ROOT / "sim/main.cpp"


def read(path):
    return path.read_text()


def host_regs():
    text = read(HOST_SCALA)
    # Keep only the HostRegs object: it ends at the next top-level object.
    start = text.index("object HostRegs")
    end = text.find("\nobject ", start + 1)
    body = text[start:end if end != -1 else len(text)]
    return {
        name: int(value, 16)
        for name, value in re.findall(r"val (\w+) = (0x[0-9a-fA-F]+)", body)
    }


class TestHostMmioWindows(unittest.TestCase):
    def setUp(self):
        self.regs = host_regs()

    def window(self, lo, hi):
        return range(self.regs[lo], self.regs[hi])

    def test_pipeline_stats_window_closure(self):
        self.assertEqual(self.regs["PS_BASE"], self.regs["PS_ADDR"])
        win = range(self.regs["PS_BASE"], self.regs["PS_END"])
        for name, addr in self.regs.items():
            if name in ("PS_BASE", "PS_END"):
                continue
            if addr in win:
                self.assertTrue(name.startswith("PS_"),
                                f"{name} overlaps the pipeline-statistics window")
        self.assertEqual(self.regs["PS_END"] - self.regs["PS_BASE"], 0x18)

    def test_registers_present(self):
        for name in (
            "L2_SLICE_BASE", "L2_SLICE_STRIDE", "L2_SLICE_END",
            "L2_SLICE_EX_BASE", "L2_SLICE_EX_STRIDE", "L2_SLICE_EX_END",
            "L2_QOS_BASE", "L2_QOS_CTL", "L2_QOS_GRANTS",
            "L2_QOS_ROW_HITS", "L2_QOS_ROW_MISSES", "L2_QOS_AGE_PICKS",
            "L2_QOS_READ_PICKS", "L2_QOS_WRITE_PICKS",
            "L2_QOS_ATOMIC_PICKS", "L2_BANK_PARALLEL_CYCLES",
            "L2_BANK_CONFLICT_CYCLES", "L2_QOS_END",
            "COPY_BASE", "COPY_STATUS", "COPY_CMDS", "COPY_BYTES_COPIED",
            "COPY_BYTES_FILLED", "COPY_LINE_READS", "COPY_LINE_WRITES",
            "COPY_FAULTS", "COPY_LAST_OP_CTX", "COPY_LAST_SIZE",
            "COPY_LAST_SRC_LO", "COPY_LAST_SRC_HI", "COPY_LAST_DST_LO",
            "COPY_LAST_DST_HI", "COPY_LAST_PATTERN", "COPY_LAST_MODE",
            "COPY_LAST_FAULT", "COPY_LAST_FAULT_ADDR_LO",
            "COPY_LAST_FAULT_ADDR_HI", "COPY_LAST_CYCLES", "COPY_LAST_BYTES",
            "COPY_LAST_LINES_READ", "COPY_LAST_LINES_WRITTEN",
            "COPY_LIST_CMDS", "COPY_LIST_ENTRIES", "COPY_LIST_LAST_COUNT",
            "COPY_LIST_LAST_HEAD", "COPY_LIST_LAST_TAIL",
            "COPY_LIST_LAST_STATUS", "COPY_LIST_LAST_BYTES", "COPY_END",
            "GFX_VM_BASE", "GFX_VM_REQUESTS", "GFX_VM_TLB_HITS",
            "GFX_VM_TLB_MISSES", "GFX_VM_WALKS", "GFX_VM_WALK_LINES",
            "GFX_VM_FAULTS", "GFX_VM_FLUSH_ASID_COUNT",
            "GFX_VM_FLUSH_ALL_COUNT", "GFX_VM_LAST_FAULT_CODE",
            "GFX_VM_LAST_FAULT_ADDR_LO", "GFX_VM_LAST_FAULT_ADDR_HI",
            "GFX_VM_LAST_FAULT_TAGS", "GFX_VM_FAULT_CLEAR",
            "GFX_VM_SHARED_FAULT_COUNT", "GFX_VM_END",
            "ROP_EARLY_Z", "ROP_EZ_COUNT_OUT", "ROP_EZ_TESTED",
            "ROP_EZ_REJECTED", "ROP_EZ_SHADED", "ROP_EZ_CYCLES",
            "ROP_DEPTH_BOUNDS", "ROP_DEPTH_BOUNDS_MIN",
            "ROP_DEPTH_BOUNDS_MAX", "ROP_DEPTH_BIAS", "ROP_HIZ",
            "ROP_HIZ_TILES", "ROP_HIZ_TILES_REJECTED",
            "ROP_HIZ_FRAGS_SKIPPED", "ROP_HIZ_CYCLES",
            "ROP_HIZ_L1_TILES", "ROP_HIZ_L1_TILES_REJECTED",
            "ROP_HIZ_L2_TILES", "ROP_HIZ_L2_TILES_REJECTED",
            "ROP_HIZ_LEVELS",
            "ROP_WIDE_BASE", "ROP_WIDE_CFG", "ROP_WIDE_CTL",
            "ROP_WIDE_JOBS", "ROP_WIDE_FAST_JOBS", "ROP_WIDE_PAIRS",
            "ROP_WIDE_FAST_FRAGS", "ROP_WIDE_FALLBACK_FRAGS",
            "ROP_WIDE_HAZARD_PAIRS", "ROP_WIDE_COLLISIONS",
            "ROP_WIDE_COLOR_SKIPS", "ROP_WIDE_END",
            "ROP_WIDE2_BASE", "ROP_WIDE2_CFG", "ROP_WIDE2_CTL",
            "ROP_WIDE2_FAST_JOBS", "ROP_WIDE2_QUADS",
            "ROP_WIDE2_FAST_FRAGS", "ROP_WIDE2_FALLBACK_FRAGS",
            "ROP_WIDE2_HAZARD_QUADS", "ROP_WIDE2_COLLISIONS",
            "ROP_WIDE2_END",
            "ROP_WIDE3_BASE", "ROP_WIDE3_CFG", "ROP_WIDE3_CTL",
            "ROP_WIDE3_JOBS", "ROP_WIDE3_FAST_JOBS", "ROP_WIDE3_GROUPS",
            "ROP_WIDE3_FAST_FRAGS", "ROP_WIDE3_PASSED_FRAGS",
            "ROP_WIDE3_FALLBACK_FRAGS", "ROP_WIDE3_HAZARD_GROUPS",
            "ROP_WIDE3_COLLISIONS", "ROP_WIDE3_END",
            "ROP_WIDE4_BASE", "ROP_WIDE4_CFG", "ROP_WIDE4_CTL",
            "ROP_WIDE4_JOBS", "ROP_WIDE4_FAST_JOBS", "ROP_WIDE4_GROUPS",
            "ROP_WIDE4_FAST_FRAGS", "ROP_WIDE4_PASSED_FRAGS",
            "ROP_WIDE4_REJECTED_FRAGS", "ROP_WIDE4_FALLBACK_FRAGS",
            "ROP_WIDE4_HAZARD_GROUPS", "ROP_WIDE4_COLLISIONS",
            "ROP_WIDE4_HIZ_SKIPS", "ROP_WIDE4_END",
            "ROP_ATOM_BASE", "ROP_ATOM_CFG", "ROP_ATOM_CTL", "ROP_ATOM_OP",
            "ROP_ATOM_JOBS", "ROP_ATOM_FAST_JOBS", "ROP_ATOM_GROUPS",
            "ROP_ATOM_FAST_FRAGS", "ROP_ATOM_SERIAL_FRAGS",
            "ROP_ATOM_FALLBACK_JOBS", "ROP_ATOM_FALLBACK_FRAGS",
            "ROP_ATOM_LINE_LOADS", "ROP_ATOM_LINE_HITS",
            "ROP_ATOM_LINE_WRITES", "ROP_ATOM_HAZARD_GROUPS",
            "ROP_ATOM_COLLISIONS", "ROP_ATOM_UPDATES",
            "ROP_ATOM_MASK_SKIPS", "ROP_ATOM_CAS_OK", "ROP_ATOM_CAS_FAIL",
            "ROP_ATOM_REJECTS", "ROP_ATOM_END",
            "ROP_FULL_BASE", "ROP_FULL_CFG", "ROP_FULL_CTL",
            "ROP_FULL_BLEND0", "ROP_FULL_BLEND1", "ROP_FULL_BLEND2",
            "ROP_FULL_BLEND3", "ROP_FULL_CONST", "ROP_FULL_PARTIAL",
            "ROP_FULL_RESOLVE", "ROP_FULL_JOBS", "ROP_FULL_GROUPS",
            "ROP_FULL_FAST_FRAGS", "ROP_FULL_FALLBACK_FRAGS",
            "ROP_FULL_HAZARDS", "ROP_FULL_COLLISIONS", "ROP_FULL_REJECTS",
            "ROP_FULL_END",
            "ROP_BLEND_BASE", "ROP_BLEND_CFG", "ROP_BLEND_CTL",
            "ROP_BLEND_CONST0", "ROP_BLEND_CONST1", "ROP_BLEND0",
            "ROP_BLEND1", "ROP_BLEND2", "ROP_BLEND3", "ROP_BLEND_END",
            "MCU_EXT_BASE", "MCU_EXT_IDLE_CTL", "MCU_EXT_BOOT_INFO",
            "MCU_EXT_END", "L1_V2_BASE", "L1_READ_MISSES", "L1_LINE_BYTES",
            "L1_V2_END", "L1I_V2_BASE", "L1I_REQS", "L1I_LINE_BYTES",
            "L1I_V2_END", "CP_CTX_WG_PROGRESS", "CP_CTX_RESUME",
            "ROP_DEPTH_BOUNDS", "ROP_DEPTH_BOUNDS_MAX", "ROP_HIZ",
            "ROP_HIZ_TILES", "ROP_HIZ_CYCLES", "ASM_DEPTH_CLAMP",
            "ASM_ATTR3_OFF", "ASM_ATTR4_OFF",
            "ROP_COLOR_COUNT", "ROP_COLOR_BASE3", "ROP_CLEAR_COLOR0_3",
            "ROP_COLOR_FORMAT", "ROP_CLEAR_COLOR0", "ROP_CLEAR_COLOR1",
            "ROP_CLEAR_COLOR0_HI", "ROP_CLEAR_COLOR1_HI",
            "ROP_RESOLVE_BASE1", "ROP_RESOLVE_BASE3", "ROP_QUERY_ADDR",
            "ROP_QUERY_LAST", "ROP_RESOLVE_DEPTH_MODE",
            "PS_BASE", "PS_ADDR", "PS_MASK", "PS_KIND", "PS_CMD",
            "PS_ZERO_WORDS", "PS_STATUS", "PS_END",
            "ROP_RESOLVE_STENCIL_MODE", "ROP_RESOLVE_DEPTH_BASE",
            "ROP_RESOLVE_STENCIL_BASE", "CP_CTX_WG_PROGRESS", "CP_CTX_SAVED_WG",
            "RASTER_PRIMKIND", "RASTER_POINTSIZE", "RASTER_LINEWIDTH",
            "RASTER_SAMPLE_SHADING", "RASTER_SHADED_SAMPLES",
            "CP_CTX_PREEMPT_STATUS", "CP_CTX_PREEMPT_CYCLES",
            "CP_CTX_RESUME",
            "CP_VM_BASE", "CP_VM_REQUESTS", "CP_VM_TLB_HITS",
            "CP_VM_TLB_MISSES", "CP_VM_WALKS", "CP_VM_WALK_LINES",
            "CP_VM_FAULTS", "CP_VM_FLUSH_ASID_COUNT",
            "CP_VM_FLUSH_ALL_COUNT", "CP_VM_LAST_FAULT_CODE",
            "CP_VM_LAST_FAULT_ADDR_LO", "CP_VM_LAST_FAULT_ADDR_HI",
            "CP_VM_FLUSH", "CP_VM_FLUSH_ASID", "CP_VM_END",
            "SH_MMU_BASE", "SH_MMU_REQUESTS", "SH_MMU_TLB_HITS",
            "SH_MMU_TLB_MISSES", "SH_MMU_WALKS", "SH_MMU_PWC_HITS",
            "SH_MMU_WALK_LINES", "SH_MMU_FAULTS", "SH_MMU_SHOOTDOWNS",
            "SH_MMU_FLUSH_ALL_COUNT", "SH_MMU_FLUSH_ASID_COUNT",
            "SH_MMU_FLUSH_VMID_COUNT", "SH_MMU_INVALIDATED",
            "SH_MMU_DRAIN_CYCLES", "SH_MMU_MAX_DRAIN",
            "SH_MMU_LAST_FAULT_INFO", "SH_MMU_LAST_FAULT_TAGS",
            "SH_MMU_LAST_FAULT_ADDR_LO", "SH_MMU_LAST_FAULT_ADDR_HI",
            "SH_MMU_FAULT_CP", "SH_MMU_FAULT_CU_DATA",
            "SH_MMU_FAULT_CU_FETCH", "SH_MMU_FAULT_MCU", "SH_MMU_STATUS",
            "SH_MMU_FLUSH_ALL",
            "SH_MMU_FLUSH_ASID", "SH_MMU_FLUSH_VMID", "SH_MMU_VMID",
            "SH_MMU_END",
            "CP_PKT_BASE", "CP_PKT_CAP", "CP_PKT_OPCODES",
            "CP_CTX_RING_MODE", "CP_PKT_PACKETS",
            "CP_PKT_PAYLOAD_DWORDS", "CP_PKT_FAULTS",
            "CP_CTX_FAULT_PKT_HDR", "CP_CTX_FAULT_PKT_OFF", "CP_PKT_END",
            "CP_COND_BASE", "CP_CTX_COND", "CP_COND_END",
            "LAUNCH3D_BASE", "GRID_X", "GRID_Y", "GRID_Z", "BLOCK_X",
            "BLOCK_Y", "BLOCK_Z", "LAUNCH3D_END",
            "MCU_SCHED_BASE", "MCU_SCHED_STATE", "MCU_SCHED_SUBMITS",
            "MCU_SCHED_DISPATCHES", "MCU_SCHED_COMPLETIONS",
            "MCU_SCHED_PREEMPTIONS", "MCU_SCHED_FAULTS", "MCU_SCHED_QSTATE",
            "MCU_SCHED_ORDER", "MCU_SCHED_CP_IRQS", "MCU_SCHED_LAST_FAULT",
            "MCU_SCHED_PREEMPT_INFO", "MCU_SCHED_PREEMPT_CYCLES",
            "MCU_SCHED_END",
            "L2_PIPE_BASE", "L2_PIPE_CFG", "L2_PIPE_MAX_OUT",
            "L2_PIPE_BUSY_CYCLES", "L2_PIPE_RESP_CYCLES",
            "L2_PIPE_RESP_COUNT", "L2_PIPE_INFLIGHT_CYCLES",
            "L2_PIPE_CONFLICT_STALLS", "L2_PIPE_DEPTH_STALLS",
            "L2_PIPE_END",
            "CP_CTX_ENGINE", "CP_ENG_BASE", "CP_ENG_STATE",
            "CP_ENG_GFX_RETIRED", "CP_ENG_CMP_RETIRED",
            "CP_ENG_GFX_PENDING_CYCLES", "CP_ENG_CMP_PENDING_CYCLES",
            "CP_ENG_BOTH_PENDING_CYCLES", "CP_ENG_SWITCHES",
            "CP_ENG_SERIAL_CYCLES", "CP_ENG_GFX_FAULTS",
            "CP_ENG_CMP_FAULTS", "CP_ENG_END",
            "KCMD_BASE", "KCMD_STATE", "KCMD_HEAD", "KCMD_TAIL",
            "KCMD_DOORBELLS", "KCMD_CMDS", "KCMD_FAULTS",
            "KCMD_LAST_FAULT", "KCMD_FAULT_OFF", "KCMD_ENGINE_ACTIVE",
            "KCMD_RING_BASE", "KCMD_RING_SIZE", "KCMD_LAST_QID",
            "KCMD_END",
            "A2B_BASE", "A2B_SCHED_QUANTUM", "A2B_SCHED_SLICES",
            "A2B_SCHED_QUANTUM_EXPIRIES", "A2B_SCHED_SLICE_CYCLES",
            "A2B_SCHED_MAX_SLICE_CYCLES", "A2B_SCHED_PREEMPT_DEFERRED",
            "A2B_DOORBELL_ACCEPTED", "A2B_DOORBELL_INVALID",
            "A2B_DOORBELL_FAULTS", "A2B_DOORBELL_LAST",
            "A2B_DOORBELL_PENDING", "A2B_DOORBELL_RING", "A2B_END",
            "A2C_BASE", "A2C_PKT_JOBS", "A2C_PKT_BUILT", "A2C_PKT_DWORDS",
            "A2C_PKT_LAST", "A2C_PKT_TAIL", "A2C_PKT_HEAD", "A2C_PKT_BASE",
            "A2C_PKT_BYTES", "A2C_PKT_FENCE",
            "A2C_BOOT_SLOT0_FLAGS", "A2C_BOOT_SLOT0_VERSION",
            "A2C_BOOT_SLOT0_LEN", "A2C_BOOT_SLOT0_ADDR",
            "A2C_BOOT_SLOT0_HASH", "A2C_BOOT_SLOT1_FLAGS",
            "A2C_BOOT_SLOT1_VERSION", "A2C_BOOT_SLOT1_LEN",
            "A2C_BOOT_SLOT1_ADDR", "A2C_BOOT_SLOT1_HASH",
            "A2C_BOOT_ROLLBACK_CTR", "A2C_BOOT_ROLLBACK_COUNT",
            "A2C_BOOT_UPDATE_ACCEPTED", "A2C_BOOT_UPDATE_REJECTED",
            "A2C_BOOT_DOWNGRADE_REJECTED", "A2C_BOOT_LAST_STATUS",
            "A2C_BOOT_LAST_VERSION", "A2C_BOOT_LAST_FAULT",
            "A2C_BOOT_COUNT", "A2C_END",
            "A2D_BASE", "A2D_PERSIST_CTL", "A2D_PERSIST_VALID",
            "A2D_PERSIST_WIPE_COUNT", "A2D_QDESC_SEL", "A2D_QDESC_META",
            "A2D_QDESC_BASE_LO", "A2D_QDESC_BASE_HI", "A2D_QDESC_SIZE",
            "A2D_QDESC_TAIL", "A2D_QDESC_FENCE_LO", "A2D_QDESC_FENCE_HI",
            "A2D_QDESC_SATP_LO", "A2D_QDESC_SATP_HI", "A2D_QDESC_AUX",
            "A2D_PERSIST_RESTORED", "A2D_PERSIST_RESTORE_FAULTS",
            "A2D_PERSIST_LAST_FAULT", "A2D_PERSIST_GSTATE",
            "A2D_PERSIST_QUANTUM", "A2D_RESERVED_0", "A2D_CQ_BASE_LO",
            "A2D_CQ_BASE_HI", "A2D_CQ_SIZE", "A2D_CQ_ENTRY_SIZE",
            "A2D_CQ_TAIL", "A2D_CQ_COUNT", "A2D_CQ_SEQ", "A2D_CQ_FAULTS",
            "A2D_CQ_STATUS", "A2D_CQ_LAST_FAULT", "A2D_CQ_LAST_RECORD",
            "A2D_RESERVED_1", "A2D_END",
            "HWCQ_BASE", "HWCQ_CTL", "HWCQ_CMD", "HWCQ_CFG_BASE_LO",
            "HWCQ_CFG_BASE_HI", "HWCQ_CFG_SIZE", "HWCQ_CFG_ENTRY_SIZE",
            "HWCQ_BASE_LO", "HWCQ_BASE_HI", "HWCQ_SIZE", "HWCQ_ENTRY_SIZE",
            "HWCQ_STATUS", "HWCQ_TAIL", "HWCQ_COUNT", "HWCQ_SEQ",
            "HWCQ_LAST_RECORD", "HWCQ_FAULTS", "HWCQ_LAST_FAULT",
            "HWCQ_FAULT_ADDR_LO", "HWCQ_FAULT_ADDR_HI", "HWCQ_FAULT_DATA",
            "HWCQ_IRQ_STATUS", "HWCQ_IRQ_MASK", "HWCQ_IRQ_CLEAR",
            "HWCQ_WRITES", "HWCQ_LAST_CYCLES", "HWCQ_COMMITS",
            "HWCQ_CFG_COUNT", "HWCQ_ABORTS", "HWCQ_END",

            "EVQ_BASE", "EVQ_CTL", "EVQ_THRESHOLD", "EVQ_TIMER",
            "EVQ_PERSIST_CTL", "EVQ_STATUS", "EVQ_QUEUE_COUNT",
            "EVQ_QUEUE_DEPTH", "EVQ_ENQUEUED", "EVQ_DISCARDED",
            "EVQ_FULL_REJECTS", "EVQ_HIGH_WATER", "EVQ_IRQ_PENDING",
            "EVQ_IRQ_EVENTS", "EVQ_IRQ_RAISED", "EVQ_IRQ_THRESHOLD_HITS",
            "EVQ_IRQ_TIMER_HITS", "EVQ_IRQ_LAST_CYCLES", "EVQ_IRQ_CLEAR",
            "EVQ_EV_W1", "EVQ_EV_HEAD", "EVQ_EV_PAYLOAD", "EVQ_EV_FENCE_LO",
            "EVQ_EV_FENCE_HI", "EVQ_EV_SUBMIT", "EVQ_EV_RESULT", "EVQ_END",
            "A2F_BASE", "A2F_CTL", "A2F_CTX_SEL", "A2F_SPILL_BASE_LO", "A2F_SPILL_BASE_HI", "A2F_SPILL_SIZE", "A2F_CTX_CTL", "A2F_STATUS", "A2F_FAULT", "A2F_LAST_CTX", "A2F_LAST_WG", "A2F_LAST_PC", "A2F_LAST_ACTIVE", "A2F_LAST_WARPS", "A2F_CHECKPOINTS", "A2F_RESTORES", "A2F_REJECTS", "A2F_FAULTS", "A2F_BYTES_SPILLED", "A2F_BYTES_RESTORED", "A2F_LAST_CYCLES", "A2F_LAST_SMEM_WORDS", "A2F_LAST_STATE_WORDS", "A2F_LAST_SEQ", "A2F_LAST_RESTORE_WG", "A2F_LAST_RESTORE_PC", "A2F_LAST_FAULT_PC", "A2F_LAST_SPILL_BASE_LO", "A2F_LAST_SPILL_BASE_HI", "A2F_LAST_SPILL_BYTES", "A2F_CTX_STATE", "A2F_VERSION", "A2F_RESERVED", "A2F_END",
            "TS_MMU_BASE", "TS_MMU_CAP", "TS_MMU_CTL",
            "TS_MMU_S2_SATP_LO", "TS_MMU_S2_SATP_HI", "TS_MMU_FLUSH",
            "TS_MMU_FLUSH_ASID", "TS_MMU_STATUS", "TS_MMU_REQUESTS",
            "TS_MMU_STAGE1_TLB_HITS", "TS_MMU_STAGE1_TLB_MISSES",
            "TS_MMU_STAGE2_TLB_HITS", "TS_MMU_STAGE2_TLB_MISSES",
            "TS_MMU_STAGE1_WALKS", "TS_MMU_STAGE2_WALKS",
            "TS_MMU_WALK_LINES", "TS_MMU_TRANSLATIONS",
            "TS_MMU_STAGE1_FAULTS", "TS_MMU_STAGE2_FAULTS",
            "TS_MMU_REJECTS", "TS_MMU_LAST_FAULT_INFO",
            "TS_MMU_LAST_FAULT_VA_LO", "TS_MMU_LAST_FAULT_VA_HI",
            "TS_MMU_LAST_FAULT_GPA_LO", "TS_MMU_LAST_FAULT_GPA_HI",
            "TS_MMU_LAST_FAULT_TAGS", "TS_MMU_FAULT_CLEAR",
            "TS_MMU_FLUSH_COUNT", "TS_MMU_FLUSH_ASID_COUNT",
            "TS_MMU_END", "TS_MMU_CAP_VALUE",
            "DTLB_BASE", "DTLB_CAP", "DTLB_CTL", "DTLB_DOORBELL",
            "DTLB_TAGS", "DTLB_VA_LO", "DTLB_VA_HI", "DTLB_RANGE",
            "DTLB_TIMEOUT", "DTLB_STATUS", "DTLB_QUEUE_COUNT",
            "DTLB_QUEUE_TAIL", "DTLB_QUEUE_ACK", "DTLB_COMPLETED",
            "DTLB_FLUSH_ALL", "DTLB_FLUSH_ASID", "DTLB_FLUSH_VMID",
            "DTLB_FLUSH_VA", "DTLB_TIMEOUTS", "DTLB_DEFERRALS",
            "DTLB_FAULTS", "DTLB_LAST_FAULT", "DTLB_LAST_COMPLETION",
            "DTLB_EPOCH", "DTLB_IRQ", "DTLB_END", "DTLB_CAP_VALUE",
            "COH_IO_BASE", "COH_IO_CAP", "COH_IO_CTL", "COH_IO_DOORBELL",
            "COH_IO_DESC", "COH_IO_TIMEOUT", "COH_IO_FENCE_SEQ",
            "COH_IO_FENCE_ACK", "COH_IO_STATUS", "COH_IO_QUEUE_COUNT",
            "COH_IO_QUEUE_SEQ", "COH_IO_COMPLETED", "COH_IO_INVALIDATES",
            "COH_IO_FLUSHES", "COH_IO_FENCES", "COH_IO_ACK_CP",
            "COH_IO_ACK_CU", "COH_IO_ACK_MCU", "COH_IO_ACK_DMA",
            "COH_IO_TIMEOUTS", "COH_IO_FAULTS", "COH_IO_LAST_FAULT",
            "COH_IO_LAST_COMPLETION", "COH_IO_EPOCH", "COH_IO_IRQ",
            "COH_IO_END", "COH_IO_CAP_VALUE",
            "ATSPRI_BASE", "ATSPRI_CAP", "ATSPRI_CTL", "ATSPRI_DOORBELL",
            "ATSPRI_DESC", "ATSPRI_VA_LO", "ATSPRI_VA_HI",
            "ATSPRI_RANGE_TIMEOUT", "ATSPRI_STATUS", "ATSPRI_QUEUE",
            "ATSPRI_COMPLETED", "ATSPRI_COUNTERS", "ATSPRI_EVENTS",
            "ATSPRI_LAST_COMPLETION", "ATSPRI_LAST_FAULT", "ATSPRI_IRQ",
            "ATSPRI_END", "ATSPRI_CAP_VALUE",
            "L2_POLICY_BASE", "L2_POLICY_CTL", "L2_POLICY_STATUS",
            "L2_POLICY_FAULTS", "L2_POLICY_LAST", "L2_POLICY_BYPASS_FILLS",
            "L2_POLICY_EVICT_FIRST", "L2_POLICY_END",
            "L2_SCRUB_BASE", "L2_SCRUB_CTL", "L2_SCRUB_STATUS",
            "L2_SCRUB_SCHEDULED", "L2_SCRUB_COMPLETED",
            "L2_SCRUB_ARRAY_REPAIRS", "L2_SCRUB_FAULTS", "L2_SCRUB_END",
            "MEMCTL_BASE", "MEMCTL_CAP", "MEMCTL_CTL", "MEMCTL_STATUS",
            "MEMCTL_FAULTS", "MEMCTL_LAST", "MEMCTL_REQUESTS",
            "MEMCTL_ROW_HITS", "MEMCTL_ROW_MISSES", "MEMCTL_BANK_CONFLICTS",
            "MEMCTL_REFRESHES", "MEMCTL_REFRESH_DEFERRED",
            "MEMCTL_AGING_PICKS", "MEMCTL_READ_GRANTS",
            "MEMCTL_WRITE_GRANTS", "MEMCTL_ATOMIC_GRANTS",
            "MEMCTL_QUEUE_CYCLES", "MEMCTL_MAX_QUEUE",
            "MEMCTL_ACTIVE_CYCLES", "MEMCTL_REFRESH_ACTIVE_CYCLES",
            "MEMCTL_LAST_ADDR_LO", "MEMCTL_END",
            "L1T_SHARED_BASE", "L1T_SHARED_CTL", "L1T_SHARED_CAPACITY",
            "L1T_SHARED_SETS", "L1T_SHARED_WAYS", "L1T_SHARED_MSHRS",
            "L1T_SHARED_REQS", "L1T_SHARED_HITS", "L1T_SHARED_MISSES",
            "L1T_SHARED_MERGES", "L1T_SHARED_MSHR_FULL", "L1T_SHARED_FILLS",
            "L1T_SHARED_EVICTIONS", "L1T_SHARED_MEM_REQS",
            "L1T_SHARED_MEM_BYTES", "L1T_SHARED_INVALIDATIONS",
            "L1T_SHARED_LINE_INVALIDATIONS", "L1T_SHARED_HOST_INVALIDATIONS",
            "L1T_SHARED_WRITE_INVALIDATIONS", "L1T_SHARED_INVALIDATED_LINES",
            "L1T_SHARED_HIT_UNDER_MISS", "L1T_SHARED_ARB_STALL_CYCLES",
            "L1T_SHARED_RESP_STALL_CYCLES", "L1T_SHARED_END",
            "L1T_SHARED_PORT_BASE", "L1T_SHARED_PORT_STRIDE",
            "L1T_SHARED_PORT_REQS", "L1T_SHARED_PORT_HITS",
            "L1T_SHARED_PORT_MISSES", "L1T_SHARED_PORT_MERGES",
            "L1T_SHARED_PORT_END",
            "TMU_SLICE_BASE", "TMU_SLICE_CTL", "TMU_SLICE_SLICES",
            "TMU_SLICE_CUS", "TMU_SLICE_REQS", "TMU_SLICE_RESPS",
            "TMU_SLICE_TEXELS", "TMU_SLICE_FAULTS", "TMU_SLICE_STALLS",
            "TMU_SLICE_PORT_BASE", "TMU_SLICE_PORT_STRIDE",
            "TMU_SLICE_PORT_REQS", "TMU_SLICE_PORT_RESPS",
            "TMU_SLICE_PORT_TEXELS", "TMU_SLICE_PORT_FAULTS",
            "TMU_SLICE_END",
            "TMU_ARB_BASE", "TMU_ARB_CTL", "TMU_ARB_GRANT_CYCLES",
            "TMU_ARB_CONTENTION_CYCLES", "TMU_ARB_STARVATION_CYCLES",
            "TMU_ARB_MAX_WAIT_AGE", "TMU_ARB_GRANTS_BASE",
            "TMU_ARB_GRANTS_STRIDE", "TMU_ARB_GRANTS_END",
            "TMU_ARB_WAITS_BASE", "TMU_ARB_WAITS_STRIDE",
            "TMU_ARB_WAITS_END", "TMU_ARB_END",
            "L0T_SHARED_BASE", "L0T_SHARED_CTL", "L0T_SHARED_CAPACITY",
            "L0T_SHARED_SETS", "L0T_SHARED_WAYS", "L0T_SHARED_MSHRS",
            "L0T_SHARED_REQS", "L0T_SHARED_HITS", "L0T_SHARED_MISSES",
            "L0T_SHARED_MERGES", "L0T_SHARED_MSHR_FULL", "L0T_SHARED_FILLS",
            "L0T_SHARED_EVICTIONS", "L0T_SHARED_L1_REQS",
            "L0T_SHARED_L1_BYTES", "L0T_SHARED_INVALIDATIONS",
            "L0T_SHARED_LINE_INVALIDATIONS",
            "L0T_SHARED_HOST_INVALIDATIONS",
            "L0T_SHARED_WRITE_INVALIDATIONS",
            "L0T_SHARED_INVALIDATED_LINES", "L0T_SHARED_FILL_POISONED",
            "L0T_SHARED_HIT_UNDER_MISS", "L0T_SHARED_RESP_STALL_CYCLES",
            "L0T_SHARED_L1_STALL_CYCLES", "L0T_SHARED_ARB_STALL_CYCLES",
            "L0T_SHARED_END",
            "L0I_SHARED_BASE", "L0I_SHARED_CTL", "L0I_SHARED_CAPACITY",
            "L0I_SHARED_SETS", "L0I_SHARED_WAYS", "L0I_SHARED_MSHRS",
            "L0I_SHARED_REQS", "L0I_SHARED_HITS", "L0I_SHARED_MISSES",
            "L0I_SHARED_MERGES", "L0I_SHARED_MSHR_FULL", "L0I_SHARED_FILLS",
            "L0I_SHARED_EVICTIONS", "L0I_SHARED_DOWN_REQS",
            "L0I_SHARED_DOWN_BYTES", "L0I_SHARED_INVALIDATIONS",
            "L0I_SHARED_LINE_INVALIDATIONS",
            "L0I_SHARED_HOST_INVALIDATIONS",
            "L0I_SHARED_WRITE_INVALIDATIONS",
            "L0I_SHARED_INVALIDATED_LINES", "L0I_SHARED_FILL_POISONED",
            "L0I_SHARED_HIT_UNDER_MISS", "L0I_SHARED_RESP_STALL_CYCLES",
            "L0I_SHARED_DOWN_STALL_CYCLES", "L0I_SHARED_ARB_STALL_CYCLES",
            "L0I_SHARED_END",
            "DMA_BASE", "DMA_CAP", "DMA_CTL", "DMA_CMD", "DMA_STATUS",
            "DMA_IRQ_STATUS", "DMA_IRQ_MASK", "DMA_IRQ_CLEAR",
            "DMA_RING_BASE_LO", "DMA_RING_BASE_HI", "DMA_RING_SIZE",
            "DMA_RING_TAIL", "DMA_RING_HEAD", "DMA_DOORBELL",
            "DMA_DOORBELLS", "DMA_REJECTS", "DMA_FENCE_SEQ_LO",
            "DMA_FENCE_SEQ_HI", "DMA_FENCE_ACK_LO", "DMA_FENCE_ACK_HI",
            "DMA_CQ_BASE_LO", "DMA_CQ_BASE_HI", "DMA_CQ_SIZE",
            "DMA_CQ_TAIL", "DMA_CQ_COUNT", "DMA_CQ_SEQ",
            "DMA_CQ_LAST_RECORD", "DMA_CQ_FAULTS", "DMA_COMPLETIONS",
            "DMA_ABORTS", "DMA_FAULT_COUNT", "DMA_LAST_FAULT",
            "DMA_LAST_FAULT_ADDR_LO", "DMA_LAST_FAULT_ADDR_HI",
            "DMA_LAST_DESC_LO", "DMA_LAST_DESC_HI", "DMA_LAST_SRC_LO",
            "DMA_LAST_SRC_HI", "DMA_LAST_DST_LO", "DMA_LAST_DST_HI",
            "DMA_LAST_LEN", "DMA_LAST_BYTES", "DMA_LAST_CYCLES",
            "DMA_LAST_OP", "DMA_BYTES_COPIED", "DMA_BYTES_FILLED",
            "DMA_LINE_READS", "DMA_LINE_WRITES", "DMA_LIST_CMDS",
            "DMA_LIST_ENTRIES", "DMA_ACTIVE_CYCLES",
            "DMA_OVERLAP_COMPUTE_CYCLES", "DMA_OVERLAP_GRAPHICS_CYCLES",
            "DMA_END",
            "DMAQ_BASE", "DMAQ_CAP", "DMAQ_CTL", "DMAQ_CMD", "DMAQ_STATUS",
            "DMAQ_IRQ_STATUS", "DMAQ_IRQ_MASK", "DMAQ_IRQ_CLEAR",
            "DMAQ_RING_BASE_LO", "DMAQ_RING_BASE_HI", "DMAQ_RING_SIZE",
            "DMAQ_RING_TAIL", "DMAQ_RING_HEAD", "DMAQ_DOORBELL",
            "DMAQ_DOORBELLS", "DMAQ_REJECTS", "DMAQ_FENCE_SEQ_LO",
            "DMAQ_FENCE_SEQ_HI", "DMAQ_FENCE_ACK_LO", "DMAQ_FENCE_ACK_HI",
            "DMAQ_CQ_BASE_LO", "DMAQ_CQ_BASE_HI", "DMAQ_CQ_SIZE",
            "DMAQ_CQ_TAIL", "DMAQ_LAST_FAULT", "DMAQ_END",
            "A2H_BASE", "A2H_CAP", "A2H_CTL", "A2H_STATUS", "A2H_FAULTS",
            "A2H_LAST_FAULT", "A2H_FAULT_ADDR_LO", "A2H_FAULT_ADDR_HI",
            "A2H_FAULT_DATA", "A2H_Q_SEL", "A2H_Q_BASE_LO", "A2H_Q_SIZE",
            "A2H_Q_OWNER", "A2H_Q_ATTR", "A2H_Q_ARM", "A2H_Q_STATE",
            "A2H_DB_RING", "A2H_DB_ACCEPTED", "A2H_MSI_ADDR_LO",
            "A2H_MSI_ADDR_HI", "A2H_MSI_DATA", "A2H_MSI_MASK",
            "A2H_MSI_PENDING", "A2H_MSI_ACK", "A2H_MSI_DELIVERED",
            "A2H_END",
            "A2H_MV_BASE", "A2H_MV_CAP", "A2H_MV_CTL", "A2H_MV_STATUS",
            "A2H_MV_FAULTS", "A2H_MV_LAST_FAULT", "A2H_MV_FAULT_ADDR_LO",
            "A2H_MV_FAULT_ADDR_HI", "A2H_MV_FAULT_DATA", "A2H_MV_VEC_SEL",
            "A2H_MV_VEC_ADDR_LO", "A2H_MV_VEC_ADDR_HI", "A2H_MV_VEC_DATA",
            "A2H_MV_VEC_ENABLE", "A2H_MV_VEC_MASK", "A2H_MV_VEC_PENDING",
            "A2H_MV_VEC_ACK", "A2H_MV_VEC_DELIVERED", "A2H_MV_VEC_STATE",
            "A2H_MV_SRC_ROUTE", "A2H_MV_SRC_MASK",
            "A2H_MV_DELIVERED_TOTAL", "A2H_MV_LAST_VEC",
            "A2H_MV_LAST_SOURCE", "A2H_MV_RESERVED", "A2H_MV_END",
            "A5D2_BASE", "A5D2_CAP", "A5D2_CTL", "A5D2_STATUS",
            "A5D2_REJECTS", "A5D2_FAULT", "A5D2_LAST_REJECT",
            "A5D2_PARKS", "A5D2_PARKED_CYCLES", "A5D2_GFX_FIXED_CYCLES",
            "A5D2_OVERLAP_CYCLES", "A5D2_BOTH_BUSY_CYCLES",
            "A5D2_BRAID_RETIRED", "A5D2_HAZARD_COUNT",
            "A5D2_HAZARD_LINE_LO", "A5D2_HAZARD_LINE_HI",
            "A5D2_LAST_PARK_CTX", "A5D2_LAST_PARK_OPCODE", "A5D2_END",
            "L2X_BASE",
            "L2X_CAP",
            "L2X_CTL",
            "L2X_STATUS",
            "L2X_FAULTS",
            "L2X_LAST",
            "L2X_LINE_BYTES",
            "L2X_LINE_SECTORS",
            "L2X_LINE_BEATS",
            "L2X_SETS",
            "L2X_L2_BUSY_CYCLES",
            "L2X_SIDEBAND_REQS",
            "L2X_SIDEBAND_REJECTS",
            "L2X_COMP_ENTRIES",
            "L2X_COMP_OCCUPANCY",
            "L2X_COMP_PEAK",
            "L2X_COMP_WRITES",
            "L2X_COMP_AVOID_WRITES",
            "L2X_COMP_AVOID_WRITE_BYTES",
            "L2X_COMP_READ_HITS",
            "L2X_COMP_AVOID_READS",
            "L2X_COMP_AVOID_READ_BYTES",
            "L2X_COMP_EXPANSIONS",
            "L2X_COMP_DRAINS",
            "L2X_COMP_BACKING_REQS",
            "L2X_END",
            "MEMHINT_BASE", "MEMHINT_CAP", "MEMHINT_CTL", "MEMHINT_STATUS",
            "MEMHINT_FAULTS", "MEMHINT_LAST", "MEMHINT_CP_READ_REQS",
            "MEMHINT_CP_WRITE_REQS", "MEMHINT_DMA_READ_REQS",
            "MEMHINT_DMA_WRITE_REQS", "MEMHINT_END",
            "FABRIC_BASE", "FABRIC_CAP", "FABRIC_CTL", "FABRIC_STATUS",
            "FABRIC_FAULTS", "FABRIC_LAST", "FABRIC_SNOOP_ADDR_LO",
            "FABRIC_SNOOP_ADDR_HI", "FABRIC_MEMCTL_PACK",
            "FABRIC_MEMCTL_BANK_WAIT", "FABRIC_SNOOPS",
            "FABRIC_POLICY_EMITS", "FABRIC_L1_WRITEBACKS",
            "FABRIC_L1_EVICTIONS", "FABRIC_COMP_GENERAL",
            "FABRIC_COMP_FAULTS", "FABRIC_COMP_ADDR", "FABRIC_END",
            "FABRIC_CAP_VALUE",
        ):
            self.assertIn(name, self.regs, name)
        # Bounded RGBA32F clear colour high words sit in the free tail before
        # the rasterizer scissor window and are wired in the top.
        self.assertEqual(self.regs["ROP_CLEAR_COLOR0"], 0x041C)
        self.assertEqual(self.regs["ROP_CLEAR_COLOR1"], 0x0420)
        self.assertEqual(self.regs["ROP_CLEAR_COLOR0_HI"], 0x04B4)
        self.assertEqual(self.regs["ROP_CLEAR_COLOR1_HI"], 0x04B8)
        self.assertEqual(
            [n for n, a in self.regs.items()
             if a in (0x04B4, 0x04B8)], ["ROP_CLEAR_COLOR0_HI", "ROP_CLEAR_COLOR1_HI"])
        self.assertLess(self.regs["ROP_CLEAR_COLOR1_HI"], 0x0500)
        top = read(ROOT / "hw/src/main/scala/aurora/AuroraTop.scala")
        self.assertIn("HostRegs.ROP_CLEAR_COLOR0_HI", top)
        self.assertIn("HostRegs.ROP_CLEAR_COLOR1_HI", top)


    def test_shared_l1t_window_disjoint(self):
        agg = set(self.window("L1T_SHARED_BASE", "L1T_SHARED_END"))
        port = set(self.window("L1T_SHARED_PORT_BASE", "L1T_SHARED_PORT_END"))
        self.assertEqual(len(agg), 0x58)
        self.assertEqual(len(port), 0x40)
        copy_win = set(self.window("COPY_BASE", "COPY_END"))
        gfx_vm = set(self.window("GFX_VM_BASE", "GFX_VM_END"))
        self.assertFalse(agg & port, "shared L1T windows overlap each other")
        self.assertFalse(agg & copy_win, "shared L1T aggregate overlaps COPY/FILL")
        self.assertFalse(agg & gfx_vm, "shared L1T aggregate overlaps graphics VM")
        self.assertFalse(port & gfx_vm, "shared L1T ports overlap graphics VM")
        self.assertFalse(port & copy_win, "shared L1T ports overlap COPY/FILL")
        self.assertTrue(all(0x1E80 <= a < 0x1F00 for a in agg))
        self.assertTrue(all(0x1F40 <= a < 0x2000 for a in port))
        # No other named register shares a word with the two new windows.
        for name, addr in self.regs.items():
            if name.startswith("L1T_SHARED"):
                continue
            self.assertNotIn(addr, agg, f"{name} overlaps shared L1T aggregate")
            self.assertNotIn(addr, port, f"{name} overlaps shared L1T ports")

    def test_tmu_slice_window_disjoint(self):
        win = set(self.window("TMU_SLICE_BASE", "TMU_SLICE_END"))
        self.assertEqual(len(win), 0x60)
        self.assertEqual(self.regs["TMU_SLICE_BASE"], 0x2160)
        self.assertEqual(self.regs["TMU_SLICE_CTL"], 0x2160)
        self.assertEqual(self.regs["TMU_SLICE_STALLS"], 0x217C)
        self.assertEqual(self.regs["TMU_SLICE_PORT_BASE"], 0x2180)
        self.assertEqual(self.regs["TMU_SLICE_PORT_STRIDE"], 0x10)
        self.assertEqual(self.regs["TMU_SLICE_PORT_FAULTS"], 0x218C)
        self.assertEqual(self.regs["TMU_SLICE_END"], 0x21C0)
        self.assertTrue(all(0x2160 <= a < 0x21C0 for a in win))
        # Reserved free range only: disjoint from ATS 0x2100..0x215f, RF,
        # assembly to 0x2090, MEMCTL, TS_MMU and ROP_WIDE.
        ats = set(range(0x2100, 0x2160))
        self.assertFalse(win & ats, "TMU slice window overlaps ATS range")
        for name, addr in self.regs.items():
            if (name.startswith("TMU_SLICE") or name.startswith("DTLB_") or
                    name.endswith("_END")):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps TMU slice window")
            self.assertNotIn(addr, ats, f"{name} overlaps reserved ATS range")
        for lo, hi, label in (
            (0x1D80, 0x1DF0, "TS_MMU"),
            (0x1ED8, 0x1F00, "ROP_WIDE"),
            (0x20A0, 0x20D8, "RF"),
            (0x19B0, 0x1A00, "MEMCTL"),
        ):
            self.assertFalse(win & set(range(lo, hi)),
                             f"TMU slice window overlaps {label}")

    def test_tmu_arb_window_disjoint(self):
        # G6.9g physical 4-TMU arbitration window occupies the assigned free
        # 0x2a40..0x2a7f range (16 words, end 0x2a80), disjoint from ROP_FULL
        # below and VAIOMMU above.
        win = set(self.window("TMU_ARB_BASE", "TMU_ARB_END"))
        self.assertEqual(len(win), 0x40)
        self.assertEqual(self.regs["TMU_ARB_BASE"], 0x2A40)
        self.assertEqual(self.regs["TMU_ARB_CTL"], 0x2A40)
        self.assertEqual(self.regs["TMU_ARB_GRANT_CYCLES"], 0x2A44)
        self.assertEqual(self.regs["TMU_ARB_CONTENTION_CYCLES"], 0x2A48)
        self.assertEqual(self.regs["TMU_ARB_STARVATION_CYCLES"], 0x2A4C)
        self.assertEqual(self.regs["TMU_ARB_MAX_WAIT_AGE"], 0x2A50)
        self.assertEqual(self.regs["TMU_ARB_GRANTS_BASE"], 0x2A54)
        self.assertEqual(self.regs["TMU_ARB_GRANTS_STRIDE"], 0x4)
        self.assertEqual(self.regs["TMU_ARB_GRANTS_END"], 0x2A64)
        self.assertEqual(self.regs["TMU_ARB_WAITS_BASE"], 0x2A64)
        self.assertEqual(self.regs["TMU_ARB_WAITS_STRIDE"], 0x4)
        self.assertEqual(self.regs["TMU_ARB_WAITS_END"], 0x2A74)
        self.assertEqual(self.regs["TMU_ARB_END"], 0x2A80)
        self.assertTrue(all(0x2A40 <= a < 0x2A80 for a in win))
        for name, addr in self.regs.items():
            if name.startswith("TMU_ARB") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps TMU_ARB window")
        self.assertFalse(win & set(self.window("ROP_FULL_BASE",
                                               "ROP_FULL_END")))
        self.assertFalse(win & set(self.window("VAIOMMU_BASE",
                                               "VAIOMMU_END")))

    def test_recent_windows_are_disjoint(self):
        # Four hashed L2 slices, the G6.3 early-Z block and the G7.4 MCU
        # evidence block must not share a single word.
        slices = set(
            range(self.regs["L2_SLICE_BASE"],
                  self.regs["L2_SLICE_BASE"] + 4 * self.regs["L2_SLICE_STRIDE"])
        )
        earlyz = set(range(self.regs["ROP_EARLY_Z"],
                           self.regs["ROP_EZ_CYCLES"] + 4))
        mcu = set(self.window("MCU_EXT_BASE", "MCU_EXT_END"))
        self.assertFalse(slices & earlyz, "early-Z overlaps the L2 slices")
        self.assertFalse(slices & mcu, "the MCU window overlaps the L2 slices")
        self.assertFalse(earlyz & mcu, "the MCU window overlaps early-Z")
        depth_state = set(range(self.regs["ROP_DEPTH_BOUNDS"],
                                self.regs["ROP_HIZ"] + 4, 4))
        hiz = set(range(self.regs["ROP_HIZ_TILES"],
                        self.regs["ROP_HIZ_CYCLES"] + 4, 4))
        self.assertFalse(depth_state & earlyz, "depth state overlaps early-Z")
        self.assertFalse(depth_state & mcu, "depth state overlaps MCU_EXT")
        l1 = set(self.window("L1_V2_BASE", "L1_V2_END"))
        l1i = set(self.window("L1I_V2_BASE", "L1I_V2_END"))
        self.assertFalse(hiz & l1, "Hi-Z counters overlap L1D v2")
        self.assertFalse(l1 & mcu, "the L1D counter window overlaps the MCU window")
        self.assertFalse(l1 & earlyz, "the L1D counter window overlaps early-Z")
        self.assertFalse(l1i & l1, "the L1I window overlaps L1D v2")
        self.assertFalse(l1i & hiz, "the L1I window overlaps Hi-Z")
        self.assertFalse(l1i & mcu, "the L1I window overlaps the MCU window")
        self.assertFalse(l1i & earlyz, "the L1I window overlaps early-Z")
        hiz_levels = set(range(self.regs["ROP_HIZ_L1_TILES"],
                               self.regs["ROP_HIZ_LEVELS"] + 4))
        self.assertFalse(hiz_levels & l1i, "Hi-Z level counters overlap L1I")
        self.assertFalse(hiz_levels & earlyz,
                         "Hi-Z level counters overlap early-Z")
        self.assertFalse(hiz_levels & depth_state,
                         "Hi-Z level counters overlap depth state")
        self.assertFalse(hiz_levels & hiz,
                         "Hi-Z level counters overlap base Hi-Z counters")
        pre = set(range(self.regs["CP_CTX_WG_PROGRESS"],
                        self.regs["CP_CTX_RESUME"] + 4))
        self.assertFalse(pre & earlyz, "the preemption window overlaps early-Z")
        self.assertFalse(pre & mcu, "the preemption window overlaps the MCU")
        self.assertFalse(pre & l1, "the preemption window overlaps L1D")
        bounds = set(range(self.regs["ROP_DEPTH_BOUNDS"],
                           self.regs["ROP_DEPTH_BOUNDS_MAX"] + 4))
        hiz = set(range(self.regs["ROP_HIZ_TILES"],
                        self.regs["ROP_HIZ_CYCLES"] + 4))
        mrt = set(range(self.regs["ROP_COLOR_COUNT"],
                        self.regs["ROP_RESOLVE_BASE3"] + 4))
        for name, block in (("depth bounds", bounds), ("Hi-Z", hiz),
                            ("MRT", mrt), ("L1I", l1i)):
            self.assertFalse(block & pre, f"{name} overlaps preemption")
            self.assertFalse(block & mcu, f"{name} overlaps the MCU")
            self.assertFalse(block & l1, f"{name} overlaps L1D")
            self.assertFalse(block & earlyz, f"{name} overlaps early-Z")
        # G7.7 mid-grid preemption evidence sits after early-Z and before the
        # G7.4 MCU extension.
        g77 = set(range(self.regs["CP_CTX_WG_PROGRESS"],
                        self.regs["CP_CTX_RESUME"] + 4, 4))
        self.assertEqual(len(g77), 5)
        self.assertFalse(g77 & earlyz, "the G7.7 preempt window overlaps early-Z")
        self.assertFalse(g77 & mcu, "the G7.7 preempt window overlaps MCU_EXT")
        self.assertFalse(g77 & l1, "the G7.7 preempt window overlaps L1D v2")
        self.assertFalse(g77 & l1i, "the G7.7 preempt window overlaps L1I v2")
        # A1a CP-VM window follows L1I v2 and must not overlap any earlier
        # block. It lives in the free tail after 0x15ec.
        cp_vm = set(self.window("CP_VM_BASE", "CP_VM_END"))
        self.assertEqual(len(cp_vm), 52)  # 13 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("Hi-Z levels", hiz_levels), ("MRT", mrt)):
            self.assertFalse(cp_vm & block,
                             f"CP-VM window overlaps {name}")
        self.assertFalse(cp_vm & depth_state,
                         "CP-VM window overlaps depth state")
        # A1b packet-stream capability/mode/counter window follows the CP-VM
        # window (0x1640..0x165f) and is disjoint from every earlier block.
        cp_pkt = set(self.window("CP_PKT_BASE", "CP_PKT_END"))
        self.assertEqual(len(cp_pkt), 32)  # eight 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm)):
            self.assertFalse(cp_pkt & block,
                             f"CP packet window overlaps {name}")
        self.assertFalse(cp_pkt & depth_state,
                         "CP packet window overlaps depth state")
        # A2 firmware scheduler evidence window follows the packet-stream
        # block and is disjoint from every earlier block.
        mcu_sched = set(self.window("MCU_SCHED_BASE", "MCU_SCHED_END"))
        self.assertEqual(len(mcu_sched), 48)  # twelve 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt)):
            self.assertFalse(mcu_sched & block,
                             f"MCU scheduler window overlaps {name}")
        self.assertFalse(mcu_sched & depth_state,
                         "MCU scheduler window overlaps depth state")
        # A3b pipelined L2/fabric window sits between the packet-stream and
        # firmware scheduler windows (0x16c0..0x16df) and is disjoint from all
        # earlier blocks.
        l2_pipe = set(self.window("L2_PIPE_BASE", "L2_PIPE_END"))
        self.assertEqual(len(l2_pipe), 32)  # eight 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched)):
            self.assertFalse(l2_pipe & block,
                             f"L2 pipe window overlaps {name}")
        self.assertFalse(l2_pipe & depth_state,
                         "L2 pipe window overlaps depth state")
        # The host-path 3-D launch shape window (0x1664..0x167b) sits between
        # the packet conditional status and the firmware scheduler window.
        launch3d = set(self.window("LAUNCH3D_BASE", "LAUNCH3D_END"))
        self.assertEqual(len(launch3d), 24)  # six 32-bit registers
        for name, block in (("CP packet", cp_pkt), ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe), ("CP-VM", cp_vm),
                            ("L1D", l1), ("MCU", mcu)):
            self.assertFalse(launch3d & block,
                             f"3-D launch window overlaps {name}")
        # A1c CP queue-engine and kernel command ring evidence windows sit in
        # the free tail after the A3b pipelined-L2 window and are disjoint from
        # every earlier block.
        cp_eng = set(self.window("CP_ENG_BASE", "CP_ENG_END"))
        self.assertEqual(len(cp_eng), 40)  # ten 32-bit registers
        kcmd = set(self.window("KCMD_BASE", "KCMD_END"))
        self.assertEqual(len(kcmd), 48)  # twelve 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe)):
            self.assertFalse(cp_eng & block,
                             f"CP engine window overlaps {name}")
            self.assertFalse(kcmd & block,
                             f"kernel command ring window overlaps {name}")
        self.assertFalse(cp_eng & kcmd,
                         "CP engine window overlaps the kernel command ring")
        for name, block in (("CP engine", cp_eng), ("kernel ring", kcmd)):
            self.assertFalse(block & depth_state,
                             f"{name} window overlaps depth state")
        self.assertEqual(self.regs["CP_CTX_ENGINE"] & 3, 0)
        self.assertNotIn(self.regs["CP_CTX_ENGINE"], cp_eng | kcmd)
        self.assertNotIn(self.regs["CP_CTX_ENGINE"], cp_eng | kcmd | launch3d)
        # A2b time-slice quantum and host doorbell window sits after
        # CP_CTX_ENGINE in the free tail before the assembler window at 0x2000.
        a2b = set(self.window("A2B_BASE", "A2B_END"))
        self.assertEqual(len(a2b), 48)  # twelve 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe),
                            ("launch3d", launch3d), ("CP engine", cp_eng),
                            ("kernel ring", kcmd)):
            self.assertFalse(a2b & block,
                             f"A2b window overlaps {name}")
        self.assertFalse(a2b & depth_state,
                         "A2b window overlaps depth state")
        self.assertNotIn(self.regs["CP_CTX_ENGINE"], a2b)
        self.assertTrue(all(0x1760 <= a < 0x2000 for a in a2b))
        # A2c packet-producer evidence and persistent boot/update window
        # sits after the A2b window and before the assembler block at 0x2000.
        a2c = set(self.window("A2C_BASE", "A2C_END"))
        self.assertEqual(len(a2c), 0xB0)  # 44 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe),
                            ("launch3d", launch3d), ("CP engine", cp_eng),
                            ("kernel ring", kcmd), ("A2b", a2b)):
            self.assertFalse(a2c & block,
                             f"A2c window overlaps {name}")
        self.assertFalse(a2c & depth_state,
                         "A2c window overlaps depth state")
        self.assertTrue(all(0x17a0 <= a < 0x2000 for a in a2c))
        self.assertEqual(self.regs["A2C_BASE"], 0x17A0)
        # A2c slot blocks are 12 words each (four fields + eight hash words).
        self.assertEqual(self.regs["A2C_BOOT_SLOT0_HASH"], 0x17D4)
        self.assertEqual(self.regs["A2C_BOOT_SLOT0_ADDR"], 0x17D0)
        self.assertEqual(self.regs["A2C_BOOT_SLOT1_FLAGS"], 0x17F4)
        self.assertEqual(self.regs["A2C_BOOT_SLOT1_HASH"], 0x1804)
        # The blocks sit inside the documented tail of the aperture.
        self.assertTrue(all(0x1400 <= a < 0x1790
                            for a in slices | earlyz | mcu | l1 | l1i | g77 |
                            cp_vm | cp_pkt | mcu_sched | l2_pipe | launch3d |
                            cp_eng | kcmd | a2b))
        # A1d shared GPU MMU/TLB hierarchy window (0x1880..0x18e7), between
        # the A2c block and the assembler window at 0x2000.
        sh_mmu = set(self.window("SH_MMU_BASE", "SH_MMU_END"))
        self.assertEqual(len(sh_mmu), 0x6c)  # 27 32-bit registers
        # A2d queue-state persistence and completion-queue window sits after
        # A2c and before the assembler window at 0x2000 (32 registers).
        a2d = set(self.window("A2D_BASE", "A2D_END"))
        self.assertEqual(len(a2d), 0x80)  # 32 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe),
                            ("launch3d", launch3d), ("CP engine", cp_eng),
                            ("kernel ring", kcmd), ("A2b", a2b), ("A2c", a2c)):
            self.assertFalse(sh_mmu & block,
                             f"shared-MMU window overlaps {name}")
            self.assertFalse(a2d & block, f"A2d window overlaps {name}")
        self.assertFalse(sh_mmu & a2d, "shared-MMU window overlaps A2d")
        self.assertFalse(a2d & depth_state,
                         "A2d window overlaps depth state")
        self.assertTrue(all(0x1880 <= a < 0x2000 for a in sh_mmu))
        self.assertTrue(all(0x1900 <= a < 0x2000 for a in a2d))
        self.assertEqual(self.regs["A2D_BASE"], 0x1900)
        self.assertEqual(self.regs["A2D_QDESC_SEL"], 0x190C)
        self.assertEqual(self.regs["A2D_CQ_BASE_LO"], 0x1950)
        self.assertEqual(self.regs["A2D_CQ_LAST_RECORD"], 0x1978)
        self.assertEqual(self.regs["A2D_END"], 0x1980)
        # A3b extended 16-slice counter window (0x1b00..0x1cff) and the
        # scheduler/banked-slice window (0x1d00..0x1d27), after the A2d block
        # and before the assembler window at 0x2000.
        slice_ex = set(self.window("L2_SLICE_EX_BASE", "L2_SLICE_EX_END"))
        self.assertEqual(len(slice_ex), 16 * self.regs["L2_SLICE_EX_STRIDE"])
        qos = set(self.window("L2_QOS_BASE", "L2_QOS_END"))
        self.assertEqual(len(qos), 0x28)
        for name, block in (("shared MMU", sh_mmu), ("L2 slices", slices),
                            ("A2c", a2c), ("A2d", a2d)):
            self.assertFalse(slice_ex & block,
                             f"extended L2 slice window overlaps {name}")
            self.assertFalse(qos & block,
                             f"L2 QoS window overlaps {name}")
        self.assertFalse(slice_ex & qos,
                         "L2 QoS window overlaps the extended slice window")
        self.assertEqual(self.regs["L2_SLICE_EX_END"],
                         self.regs["L2_QOS_BASE"])
        self.assertTrue(all(0x1b00 <= a < 0x2000
                            for a in slice_ex | qos))
        self.assertFalse(slice_ex & a2d, "extended L2 slice window overlaps A2d")
        self.assertFalse(qos & a2d, "L2 QoS window overlaps A2d")
        # A2e hardware completion-queue window (0x1a00..0x1a7f) sits between
        # A2d and the extended L2 window and is disjoint from every prior block.
        hwcq = set(self.window("HWCQ_BASE", "HWCQ_END"))
        self.assertEqual(len(hwcq), 0x80)  # 32 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe), ("launch3d", launch3d),
                            ("CP engine", cp_eng), ("kernel ring", kcmd),
                            ("A2b", a2b), ("A2c", a2c),
                            ("shared MMU", sh_mmu), ("A2d", a2d),
                            ("extended L2 slices", slice_ex),
                            ("L2 QoS", qos)):
            self.assertFalse(hwcq & block,
                             f"hardware CQ window overlaps {name}")
        self.assertFalse(hwcq & depth_state,
                         "hardware CQ window overlaps depth state")
        self.assertTrue(all(0x1a00 <= a < 0x1b00 for a in hwcq))
        self.assertEqual(self.regs["HWCQ_BASE"], 0x1a00)
        self.assertEqual(self.regs["HWCQ_CMD"], 0x1a04)
        self.assertEqual(self.regs["HWCQ_STATUS"], 0x1a28)
        self.assertEqual(self.regs["HWCQ_IRQ_STATUS"], 0x1a50)
        self.assertEqual(self.regs["HWCQ_ABORTS"], 0x1a6c)
        self.assertEqual(self.regs["HWCQ_END"], 0x1a80)
        # A2g bounded multi-entry event queue + completion IRQ coalescing
        # window (0x1a80..0x1aff) sits directly after HWCQ and before the
        # extended L2 window, disjoint from every other block.
        evq = set(self.window("EVQ_BASE", "EVQ_END"))
        self.assertEqual(len(evq), 0x80)  # 32 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe), ("launch3d", launch3d),
                            ("CP engine", cp_eng), ("kernel ring", kcmd),
                            ("A2b", a2b), ("A2c", a2c),
                            ("shared MMU", sh_mmu), ("A2d", a2d),
                            ("extended L2 slices", slice_ex),
                            ("L2 QoS", qos), ("hardware CQ", hwcq)):
            self.assertFalse(evq & block,
                             f"event-queue window overlaps {name}")
        self.assertFalse(evq & depth_state,
                         "event-queue window overlaps depth state")
        self.assertEqual(self.regs["HWCQ_END"], self.regs["EVQ_BASE"])
        self.assertTrue(all(0x1a80 <= a < 0x1b00 for a in evq))
        self.assertEqual(self.regs["EVQ_BASE"], 0x1a80)
        self.assertEqual(self.regs["EVQ_CTL"], 0x1a80)
        self.assertEqual(self.regs["EVQ_STATUS"], 0x1a90)
        self.assertEqual(self.regs["EVQ_IRQ_CLEAR"], 0x1ac4)
        self.assertEqual(self.regs["EVQ_EV_SUBMIT"], 0x1adc)
        self.assertEqual(self.regs["EVQ_EV_RESULT"], 0x1ae0)
        self.assertEqual(self.regs["EVQ_END"], 0x1b00)
        # A5b/A5c bounded COPY/FILL evidence window (0x1e00..0x1e73) sits after
        # L2 QoS (0x1d28) and before the assembler window at 0x2000.
        copy_win = set(self.window("COPY_BASE", "COPY_END"))
        self.assertEqual(len(copy_win), 0x74)  # 29 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe), ("launch3d", launch3d),
                            ("CP engine", cp_eng), ("kernel ring", kcmd),
                            ("A2b", a2b), ("A2c", a2c),
                            ("shared MMU", sh_mmu), ("A2d", a2d),
                            ("extended L2 slices", slice_ex),
                            ("L2 QoS", qos), ("hardware CQ", hwcq),
                            ("event queue", evq)):
            self.assertFalse(copy_win & block,
                             f"COPY/FILL window overlaps {name}")
        self.assertFalse(copy_win & depth_state,
                         "COPY/FILL window overlaps depth state")
        self.assertTrue(all(0x1e00 <= a < 0x2000 for a in copy_win))
        self.assertEqual(self.regs["COPY_BASE"], 0x1E00)
        self.assertEqual(self.regs["COPY_STATUS"], 0x1E00)
        self.assertEqual(self.regs["COPY_LAST_FAULT"], 0x1E3C)
        self.assertEqual(self.regs["COPY_LIST_CMDS"], 0x1E58)
        self.assertEqual(self.regs["COPY_LIST_LAST_BYTES"], 0x1E70)
        self.assertEqual(self.regs["COPY_END"], 0x1E74)
        # G4.2f L2 policy/scrub window (0x1980..0x19af) sits between A2d and
        # A2e and is disjoint from every earlier window and the A2e block.
        l2_policy = set(self.window("L2_POLICY_BASE", "L2_POLICY_END"))
        l2_scrub = set(self.window("L2_SCRUB_BASE", "L2_SCRUB_END"))
        self.assertEqual(len(l2_policy), 24)
        self.assertEqual(len(l2_scrub), 24)
        self.assertEqual(self.regs["L2_POLICY_BASE"], 0x1980)
        self.assertEqual(self.regs["L2_POLICY_END"], 0x1998)
        self.assertEqual(self.regs["L2_SCRUB_BASE"], 0x1998)
        self.assertEqual(self.regs["L2_SCRUB_END"], 0x19b0)
        self.assertEqual(self.regs["L2_POLICY_BASE"], self.regs["A2D_END"])
        self.assertFalse(l2_policy & l2_scrub,
                         "L2 policy/scrub windows overlap each other")
        # G4.2f L2 policy/scrub window (0x1980..0x19af) sits between A2d and
        # A2e and is disjoint from every earlier window and the A2e block.
        l2_policy = set(self.window("L2_POLICY_BASE", "L2_POLICY_END"))
        l2_scrub = set(self.window("L2_SCRUB_BASE", "L2_SCRUB_END"))
        self.assertEqual(len(l2_policy), 24)
        self.assertEqual(len(l2_scrub), 24)
        self.assertEqual(self.regs["L2_POLICY_BASE"], 0x1980)
        self.assertEqual(self.regs["L2_POLICY_END"], 0x1998)
        self.assertEqual(self.regs["L2_SCRUB_BASE"], 0x1998)
        self.assertEqual(self.regs["L2_SCRUB_END"], 0x19b0)
        self.assertEqual(self.regs["L2_POLICY_BASE"], self.regs["A2D_END"])
        self.assertFalse(l2_policy & l2_scrub,
                         "L2 policy/scrub windows overlap each other")
        # A4a/A1e graphics memory translation window (0x1f00..0x1f37), in the
        # free tail after COPY/FILL and before the assembler window.
        gfx_vm = set(self.window("GFX_VM_BASE", "GFX_VM_END"))
        self.assertEqual(len(gfx_vm), 0x38)  # 14 32-bit registers
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe), ("launch3d", launch3d),
                            ("CP engine", cp_eng), ("kernel ring", kcmd),
                            ("A2b", a2b), ("A2c", a2c),
                            ("shared MMU", sh_mmu), ("A2d", a2d),
                            ("extended L2 slices", slice_ex),
                            ("L2 QoS", qos), ("hardware CQ", hwcq),
                            ("event queue", evq), ("COPY/FILL", copy_win)):
            self.assertFalse((l2_policy | l2_scrub) & block,
                             f"G4.2f L2 window overlaps {name}")
        self.assertFalse((l2_policy | l2_scrub) & depth_state,
                         "G4.2f L2 window overlaps depth state")
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe), ("launch3d", launch3d),
                            ("CP engine", cp_eng), ("kernel ring", kcmd),
                            ("A2b", a2b), ("A2c", a2c),
                            ("shared MMU", sh_mmu), ("A2d", a2d),
                            ("extended L2 slices", slice_ex),
                            ("L2 QoS", qos), ("hardware CQ", hwcq),
                            ("event queue", evq), ("COPY/FILL", copy_win),
                            ("L2 policy", l2_policy),
                            ("L2 scrub", l2_scrub)):
            self.assertFalse(gfx_vm & block,
                             f"graphics VM window overlaps {name}")
        self.assertFalse(gfx_vm & depth_state,
                         "graphics VM window overlaps depth state")
        self.assertTrue(all(0x1f00 <= a < 0x2000 for a in gfx_vm))
        self.assertEqual(self.regs["GFX_VM_BASE"], 0x1F00)
        self.assertEqual(self.regs["GFX_VM_LAST_FAULT_CODE"], 0x1F20)
        self.assertEqual(self.regs["GFX_VM_FAULT_CLEAR"], 0x1F30)
        self.assertEqual(self.regs["GFX_VM_END"], 0x1F38)
        # G3.5d sector-fill evidence window (0x1d40..0x1d7c) sits between the
        # L2 QoS window and COPY/FILL; check it is disjoint from both.
        sector = set(self.window("SECTOR_BASE", "SECTOR_END"))
        self.assertEqual(len(sector), 0x40)  # sixteen 32-bit registers
        self.assertEqual(self.regs["SECTOR_BASE"], 0x1D40)
        self.assertEqual(self.regs["SECTOR_END"], 0x1D80)
        self.assertFalse(sector & copy_win, "sector window overlaps COPY/FILL")
        self.assertFalse(sector & qos, "sector window overlaps L2 QoS")
        self.assertTrue(all(0x1d40 <= a < 0x1e00 for a in sector))
        # G6.5j opt-in wide ROP profile evidence window (0x1ed8..0x1efc) sits
        # in the free tail after the shared-L1T aggregate window and before
        # the graphics-VM window at 0x1f00 (disjoint from TS_MMU/copy/sector).
        wide_rop = set(self.window("ROP_WIDE_BASE", "ROP_WIDE_END"))
        self.assertEqual(len(wide_rop), 0x28)  # ten 32-bit registers
        self.assertEqual(self.regs["ROP_WIDE_BASE"], 0x1ED8)
        self.assertEqual(self.regs["ROP_WIDE_CTL"], 0x1EDC)
        self.assertEqual(self.regs["ROP_WIDE_COLOR_SKIPS"], 0x1EFC)
        self.assertEqual(self.regs["ROP_WIDE_END"], 0x1F00)
        self.assertFalse(wide_rop & sector,
                         "wide ROP window overlaps SECTOR")
        self.assertFalse(wide_rop & copy_win,
                         "wide ROP window overlaps COPY/FILL")
        self.assertFalse(wide_rop & qos, "wide ROP window overlaps L2 QoS")
        self.assertFalse(wide_rop & depth_state,
                         "wide ROP window overlaps depth state")
        self.assertFalse(wide_rop & gfx_vm,
                         "wide ROP window overlaps graphics VM")
        for name, addr in self.regs.items():
            if name.startswith("ROP_WIDE") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, wide_rop,
                             f"{name} overlaps the wide ROP window")
        self.assertTrue(all(0x1ed8 <= a < 0x1f00 for a in wide_rop))
        # G6.5j continuation quad ROP group window (0x20e0..0x20fc) occupies
        # the reserved free tail after RF_END (0x20d8), disjoint from all
        # existing graphics/ROP windows.
        wide2_rop = set(self.window("ROP_WIDE2_BASE", "ROP_WIDE2_END"))
        self.assertEqual(len(wide2_rop), 0x20)  # eight 32-bit registers
        self.assertEqual(self.regs["ROP_WIDE2_BASE"], 0x20E0)
        self.assertEqual(self.regs["ROP_WIDE2_CFG"], 0x20E0)
        self.assertEqual(self.regs["ROP_WIDE2_CTL"], 0x20E4)
        self.assertEqual(self.regs["ROP_WIDE2_COLLISIONS"], 0x20FC)
        self.assertEqual(self.regs["ROP_WIDE2_END"], 0x2100)
        rf_win = set(self.window("RF_BASE", "RF_END"))
        self.assertFalse(wide2_rop & rf_win,
                         "wide2 ROP window overlaps RF")
        self.assertFalse(wide2_rop & wide_rop,
                         "wide2 ROP window overlaps wide ROP")
        self.assertFalse(wide2_rop & gfx_vm,
                         "wide2 ROP window overlaps graphics VM")
        self.assertFalse(wide2_rop & sector,
                         "wide2 ROP window overlaps SECTOR")
        self.assertFalse(wide2_rop & copy_win,
                         "wide2 ROP window overlaps COPY/FILL")
        for name, addr in self.regs.items():
            if name.startswith("ROP_WIDE2") or name.startswith("ROP_WIDE_") or name in ("ROP_WIDE_BASE", "ROP_WIDE_END"):
                continue
            self.assertNotIn(addr, wide2_rop,
                             f"{name} overlaps the wide2 ROP window")
        self.assertTrue(all(0x20e0 <= a < 0x2100 for a in wide2_rop))

        # A2f mid-workgroup checkpoint window (0x1f80..0x1fff) sits after the
        # shared-L1T per-requester window and before the assembler window.
        a2f = set(self.window("A2F_BASE", "A2F_END"))
        self.assertEqual(len(a2f), 0x80)
        for name, block in (("L2 slices", slices), ("early-Z", earlyz),
                            ("MCU", mcu), ("L1D", l1), ("L1I", l1i),
                            ("preemption", pre), ("Hi-Z", hiz),
                            ("MRT", mrt), ("CP-VM", cp_vm),
                            ("CP packet", cp_pkt),
                            ("MCU scheduler", mcu_sched),
                            ("L2 pipe", l2_pipe), ("launch3d", launch3d),
                            ("CP engine", cp_eng), ("kernel ring", kcmd),
                            ("A2b", a2b), ("A2c", a2c),
                            ("shared MMU", sh_mmu), ("A2d", a2d),
                            ("extended L2 slices", slice_ex),
                            ("L2 QoS", qos), ("hardware CQ", hwcq),
                            ("COPY/FILL", copy_win), ("L2 policy", l2_policy),
                            ("L2 scrub", l2_scrub), ("graphics VM", gfx_vm)):
            self.assertFalse(a2f & block,
                             f"A2f checkpoint window overlaps {name}")
        self.assertFalse(a2f & depth_state,
                         "A2f checkpoint window overlaps depth state")
        self.assertTrue(all(0x1f80 <= a < 0x2000 for a in a2f))
        self.assertEqual(self.regs["A2F_BASE"], 0x1F80)
        self.assertEqual(self.regs["A2F_CTL"], 0x1F80)
        self.assertEqual(self.regs["A2F_SPILL_BASE_LO"], 0x1F88)
        self.assertEqual(self.regs["A2F_CTX_CTL"], 0x1F94)
        self.assertEqual(self.regs["A2F_STATUS"], 0x1F98)
        self.assertEqual(self.regs["A2F_CHECKPOINTS"], 0x1FB4)
        self.assertEqual(self.regs["A2F_VERSION"], 0x1FF8)
        self.assertEqual(self.regs["A2F_END"], 0x2000)
        # EVQ (0x1a80..0x1aff) remains disjoint from A2f and HWCQ.
        evq = set(self.window("EVQ_BASE", "EVQ_END"))
        self.assertEqual(len(evq), 0x80)
        self.assertFalse(evq & a2f, "EVQ overlaps A2f")
        self.assertFalse(evq & hwcq, "EVQ overlaps A2e HWCQ")
        self.assertTrue(all(0x1a80 <= a < 0x1b00 for a in evq))



    def test_two_stage_mmu_window_disjoint(self):
        ts = set(self.window("TS_MMU_BASE", "TS_MMU_END"))
        self.assertEqual(len(ts), 0x70)  # 28 32-bit registers
        self.assertEqual(self.regs["TS_MMU_BASE"], 0x1D80)
        self.assertEqual(self.regs["TS_MMU_CAP"], 0x1D80)
        self.assertEqual(self.regs["TS_MMU_CTL"], 0x1D84)
        self.assertEqual(self.regs["TS_MMU_S2_SATP_LO"], 0x1D88)
        self.assertEqual(self.regs["TS_MMU_S2_SATP_HI"], 0x1D8C)
        self.assertEqual(self.regs["TS_MMU_FLUSH"], 0x1D90)
        self.assertEqual(self.regs["TS_MMU_FLUSH_ASID"], 0x1D94)
        self.assertEqual(self.regs["TS_MMU_STATUS"], 0x1D98)
        self.assertEqual(self.regs["TS_MMU_REQUESTS"], 0x1D9C)
        self.assertEqual(self.regs["TS_MMU_STAGE2_WALKS"], 0x1DB4)
        self.assertEqual(self.regs["TS_MMU_TRANSLATIONS"], 0x1DBC)
        self.assertEqual(self.regs["TS_MMU_LAST_FAULT_INFO"], 0x1DCC)
        self.assertEqual(self.regs["TS_MMU_LAST_FAULT_TAGS"], 0x1DE0)
        self.assertEqual(self.regs["TS_MMU_FAULT_CLEAR"], 0x1DE4)
        self.assertEqual(self.regs["TS_MMU_FLUSH_ASID_COUNT"], 0x1DEC)
        self.assertEqual(self.regs["TS_MMU_END"], 0x1DF0)
        self.assertEqual(self.regs["TS_MMU_CAP_VALUE"], 0x27193F)
        blocks = [
            ("sector fill", self.window("SECTOR_BASE", "SECTOR_END")),
            ("COPY/FILL", self.window("COPY_BASE", "COPY_END")),
            ("shared L1T", self.window("L1T_SHARED_BASE", "L1T_SHARED_END")),
            ("L1T port", self.window("L1T_SHARED_PORT_BASE",
                                     "L1T_SHARED_PORT_END")),
            ("graphics VM", self.window("GFX_VM_BASE", "GFX_VM_END")),
            ("A2f", self.window("A2F_BASE", "A2F_END")),
            ("shared MMU", self.window("SH_MMU_BASE", "SH_MMU_END")),
            ("A2d", self.window("A2D_BASE", "A2D_END")),
        ]
        for name, rng in blocks:
            self.assertFalse(ts & set(rng),
                             f"two-stage MMU window overlaps {name}")
        depth_state = set(range(self.regs["ROP_DEPTH_BOUNDS"],
                                self.regs["ROP_DEPTH_BOUNDS"] + 0x18))
        self.assertFalse(ts & depth_state,
                         "two-stage MMU window overlaps depth state")
    def test_memctl_window_disjoint(self):
        # G4.2g memory-controller window (0x19b0..0x19ff) sits between the
        # G4.2f L2 scrub block and the A2e HWCQ block, above the reserved
        # pending atsmmu range (0x1d80..0x1def).
        win = set(self.window("MEMCTL_BASE", "MEMCTL_END"))
        self.assertEqual(len(win), 0x50)  # twenty 32-bit registers
        self.assertEqual(self.regs["MEMCTL_BASE"], 0x19B0)
        self.assertEqual(self.regs["MEMCTL_CAP"], 0x19B0)
        self.assertEqual(self.regs["MEMCTL_CTL"], 0x19B4)
        self.assertEqual(self.regs["MEMCTL_STATUS"], 0x19B8)
        self.assertEqual(self.regs["MEMCTL_LAST_ADDR_LO"], 0x19FC)
        self.assertEqual(self.regs["MEMCTL_END"], 0x1A00)
        self.assertEqual(self.regs["MEMCTL_BASE"], self.regs["L2_SCRUB_END"])
        self.assertEqual(self.regs["MEMCTL_END"], self.regs["HWCQ_BASE"])
        for name, addr in self.regs.items():
            if name.startswith("MEMCTL_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps the MEMCTL window")
        self.assertFalse(win & set(range(0x1D80, 0x1DF0)),
                         "MEMCTL window overlaps the reserved atsmmu range")
    def test_dma_async_window_disjoint(self):
        dma = set(self.window("DMA_BASE", "DMA_END"))
        self.assertEqual(len(dma), 0xD0)  # 52 32-bit registers
        self.assertEqual(self.regs["DMA_BASE"], 0x2200)
        self.assertEqual(self.regs["DMA_END"], 0x22D0)
        for name, value in self.regs.items():
            if name.startswith("DMA_"):
                continue
            self.assertNotIn(value, dma, f"{name} overlaps the DMA window")
        # The reserved 0x1d80..0x1def range and every documented window stay
        # disjoint from the DMA aperture.
        self.assertTrue(all(0x2200 <= a < 0x2300 for a in dma))
        self.assertFalse(any(0x1d80 <= a < 0x1df0 for a in dma))

    def test_dma_queue_window_disjoint(self):
        dmaq = set(self.window("DMAQ_BASE", "DMAQ_END"))
        self.assertEqual(len(dmaq), 0x60)  # 24 32-bit registers
        self.assertEqual(self.regs["DMAQ_BASE"], 0x27E0)
        self.assertEqual(self.regs["DMAQ_CAP"], 0x27E0)
        self.assertEqual(self.regs["DMAQ_STATUS"], 0x27EC)
        self.assertEqual(self.regs["DMAQ_DOORBELL"], 0x2810)
        self.assertEqual(self.regs["DMAQ_CQ_TAIL"], 0x2838)
        self.assertEqual(self.regs["DMAQ_LAST_FAULT"], 0x283C)
        self.assertEqual(self.regs["DMAQ_END"], 0x2840)
        self.assertTrue(all(0x27E0 <= a < 0x2840 for a in dmaq))
        dma = set(self.window("DMA_BASE", "DMA_END"))
        for name, value in self.regs.items():
            if name.startswith("DMAQ_") or name.endswith("_END"):
                continue
            self.assertNotIn(value, dmaq, f"{name} overlaps the DMAQ window")
        # Legacy DMA window is untouched and disjoint; peer reservations below
        # the new assigned tail stay free.
        self.assertFalse(dmaq & dma, "DMAQ overlaps legacy DMA")
        for lo, hi, owner in (
            (0x2200, 0x22D0, "DMA"),
            (0x2360, 0x23C0, "A5d.2"),
            (0x2420, 0x2480, "L2X"),
            (0x2480, 0x24E0, "SCALAR"),
            (0x24E0, 0x2540, "A2H"),
        ):
            self.assertFalse(dmaq & set(range(lo, hi)),
                             f"DMAQ window overlaps {owner}")

    def test_a2h_window_disjoint(self):
        # A2h hardware-protected queue doorbell / message-interrupt window
        # occupies the assigned disjoint reservation 0x24e0..0x253f.
        a2h = set(self.window("A2H_BASE", "A2H_END"))
        self.assertEqual(len(a2h), 0x60)  # 24 32-bit registers
        self.assertEqual(self.regs["A2H_BASE"], 0x24E0)
        self.assertEqual(self.regs["A2H_CAP"], 0x24E0)
        self.assertEqual(self.regs["A2H_CTL"], 0x24E4)
        self.assertEqual(self.regs["A2H_Q_SEL"], 0x2500)
        self.assertEqual(self.regs["A2H_DB_RING"], 0x251C)
        self.assertEqual(self.regs["A2H_MSI_ADDR_LO"], 0x2524)
        self.assertEqual(self.regs["A2H_MSI_DELIVERED"], 0x253C)
        self.assertEqual(self.regs["A2H_END"], 0x2540)
        self.assertTrue(all(0x24E0 <= a < 0x2540 for a in a2h))
        for name, value in self.regs.items():
            if name.startswith("A2H_") or name.endswith("_END"):
                continue
            self.assertNotIn(value, a2h, f"{name} overlaps the A2H window")
        # Peer-owned and planned reservations remain disjoint.
        for lo, hi, owner in (
            (0x2160, 0x21C0, "tmu4"),
            (0x21C0, 0x2200, "free"),
            (0x2200, 0x22D0, "DMA"),
            (0x22D0, 0x2300, "rpsub"),
            (0x2300, 0x2360, "robustdesc"),
            (0x2360, 0x23C0, "A5d.2"),
            (0x23C0, 0x2420, "ASTC2"),
            (0x2420, 0x2480, "L2-128B"),
            (0x2480, 0x24E0, "A3.2"),
        ):
            self.assertFalse(a2h & set(range(lo, hi)),
                             f"A2H window overlaps {owner}")
        self.assertEqual(self.regs["A2H_CAP_VALUE"], 0x00070801)

    def test_a2h_mv_window_disjoint(self):
        # A2h.2 bounded multi-vector message-interrupt table occupies only
        # the assigned free reservation 0x26c0..0x271f.
        win = set(self.window("A2H_MV_BASE", "A2H_MV_END"))
        self.assertEqual(len(win), 0x60)  # 24 32-bit registers
        self.assertEqual(self.regs["A2H_MV_BASE"], 0x26C0)
        self.assertEqual(self.regs["A2H_MV_CAP"], 0x26C0)
        self.assertEqual(self.regs["A2H_MV_CTL"], 0x26C4)
        self.assertEqual(self.regs["A2H_MV_VEC_SEL"], 0x26E0)
        self.assertEqual(self.regs["A2H_MV_VEC_ACK"], 0x26FC)
        self.assertEqual(self.regs["A2H_MV_SRC_ROUTE"], 0x2708)
        self.assertEqual(self.regs["A2H_MV_LAST_SOURCE"], 0x2718)
        self.assertEqual(self.regs["A2H_MV_END"], 0x2720)
        self.assertTrue(all(0x26C0 <= a < 0x2720 for a in win))
        self.assertEqual(self.regs["A2H_MV_CAP_VALUE"], 0x070A0801)
        a2h = set(self.window("A2H_BASE", "A2H_END"))
        self.assertFalse(win & a2h, "MV window overlaps the legacy A2H window")
        for name, value in self.regs.items():
            if name.startswith("A2H_MV_") or name.endswith("_END"):
                continue
            self.assertNotIn(value, win, f"{name} overlaps the A2H MV window")
        for lo, hi, owner in (
            (0x2480, 0x24E0, "SCALAR"),
            (0x24E0, 0x2540, "A2H"),
            (0x2540, 0x2590, "ROP_ATOM"),
            (0x2590, 0x26C0, "free"),  # untouched gap
            (0x2720, 0x2800, "free"),
        ):
            self.assertFalse(win & set(range(lo, hi)),
                             f"MV window overlaps {owner}")

    def test_every_window_word_is_4_byte_aligned(self):
        for name, value in self.regs.items():
            if name.endswith("_VALUE"):
                continue  # data constants such as MAGIC_VALUE are not addresses
            self.assertEqual(value % 4, 0, f"{name} is not word aligned")

    def test_sim_constants_match_host_regs(self):
        sim = read(SIM_MAIN)
        mapping = {
            "REG_ROP_EARLY_Z": "ROP_EARLY_Z",
            "REG_ROP_EZ_COUNT_OUT": "ROP_EZ_COUNT_OUT",
            "REG_ROP_EZ_TESTED": "ROP_EZ_TESTED",
            "REG_ROP_EZ_REJECTED": "ROP_EZ_REJECTED",
            "REG_ROP_EZ_SHADED": "ROP_EZ_SHADED",
            "REG_ROP_EZ_CYCLES": "ROP_EZ_CYCLES",
            "REG_ROP_DEPTH_BOUNDS": "ROP_DEPTH_BOUNDS",
            "REG_ROP_DEPTH_BOUNDS_MIN": "ROP_DEPTH_BOUNDS_MIN",
            "REG_ROP_DEPTH_BOUNDS_MAX": "ROP_DEPTH_BOUNDS_MAX",
            "REG_ROP_DEPTH_BIAS": "ROP_DEPTH_BIAS",
            "REG_ROP_HIZ": "ROP_HIZ",
            "REG_ROP_HIZ_TILES": "ROP_HIZ_TILES",
            "REG_ROP_HIZ_TILES_REJECTED": "ROP_HIZ_TILES_REJECTED",
            "REG_ROP_HIZ_FRAGS_SKIPPED": "ROP_HIZ_FRAGS_SKIPPED",
            "REG_ROP_HIZ_CYCLES": "ROP_HIZ_CYCLES",
            "REG_ROP_HIZ_L1_TILES": "ROP_HIZ_L1_TILES",
            "REG_ROP_HIZ_L1_TILES_REJECTED": "ROP_HIZ_L1_TILES_REJECTED",
            "REG_ROP_HIZ_L2_TILES": "ROP_HIZ_L2_TILES",
            "REG_ROP_HIZ_L2_TILES_REJECTED": "ROP_HIZ_L2_TILES_REJECTED",
            "REG_ROP_HIZ_LEVELS": "ROP_HIZ_LEVELS",
            "REG_ROP_BLEND_BASE": "ROP_BLEND_BASE",
            "REG_ROP_BLEND_CFG": "ROP_BLEND_CFG",
            "REG_ROP_BLEND_CTL": "ROP_BLEND_CTL",
            "REG_ROP_BLEND_CONST0": "ROP_BLEND_CONST0",
            "REG_ROP_BLEND_CONST1": "ROP_BLEND_CONST1",
            "REG_ROP_BLEND0": "ROP_BLEND0",
            "REG_ROP_BLEND1": "ROP_BLEND1",
            "REG_ROP_BLEND2": "ROP_BLEND2",
            "REG_ROP_BLEND3": "ROP_BLEND3",
            "REG_ROP_BLEND_END": "ROP_BLEND_END",
            "REG_MCU_EXT_IDLE_CTL": "MCU_EXT_IDLE_CTL",
            "REG_MCU_EXT_IDLE_STATUS": "MCU_EXT_IDLE_STATUS",
            "REG_MCU_EXT_IDLE_COUNT": "MCU_EXT_IDLE_COUNT",
            "REG_MCU_EXT_WAKE_COUNT": "MCU_EXT_WAKE_COUNT",
            "REG_MCU_EXT_IDLE_CYCLES": "MCU_EXT_IDLE_CYCLES",
            "REG_MCU_EXT_WAKE_LAT_LAST": "MCU_EXT_WAKE_LAT_LAST",
            "REG_MCU_EXT_WAKE_LAT_MAX": "MCU_EXT_WAKE_LAT_MAX",
            "REG_MCU_EXT_IRQ_NEST_MAX": "MCU_EXT_IRQ_NEST_MAX",
            "REG_MCU_EXT_IRQ_COUNT": "MCU_EXT_IRQ_COUNT",
            "REG_MCU_EXT_IRQ_PENDING_NEST": "MCU_EXT_IRQ_PENDING_NEST",
            "REG_MCU_EXT_IRQ_LOST": "MCU_EXT_IRQ_LOST",
            "REG_MCU_EXT_IRQ_ORDER": "MCU_EXT_IRQ_ORDER",
            "REG_MCU_EXT_CP_BUSY_MASK": "MCU_EXT_CP_BUSY_MASK",
            "REG_MCU_EXT_IRQ_NESTED_TOTAL": "MCU_EXT_IRQ_NESTED_TOTAL",
            "REG_MCU_EXT_BOOT_INFO": "MCU_EXT_BOOT_INFO",
            "REG_G74_BASE": "G74_BASE",
            "REG_G74_CAP": "G74_CAP",
            "REG_G74_STATUS": "G74_STATUS",
            "REG_G74_RESERVED0": "G74_RESERVED0",
            "REG_G74_RESERVED1": "G74_RESERVED1",
            "REG_G74_PM_STATE": "G74_PM_STATE",
            "REG_G74_PM_COUNTERS": "G74_PM_COUNTERS",
            "REG_G74_PM_LAST_ACCEPT": "G74_PM_LAST_ACCEPT",
            "REG_G74_PM_LAST_ACCEPT_ARG": "G74_PM_LAST_ACCEPT_ARG",
            "REG_G74_PM_LAST_REJECT": "G74_PM_LAST_REJECT",
            "REG_G74_PM_LAST_REJECT_ARG": "G74_PM_LAST_REJECT_ARG",
            "REG_G74_PM_LAST_FAULT": "G74_PM_LAST_FAULT",
            "REG_G74_PM_DOMAIN_STATE": "G74_PM_DOMAIN_STATE",
            "REG_G74_PM_LAST_AUTH": "G74_PM_LAST_AUTH",
            "REG_G74_PM_RESERVED": "G74_PM_RESERVED",
            "REG_G74_SEC_STATE": "G74_SEC_STATE",
            "REG_G74_SEC_COUNTERS": "G74_SEC_COUNTERS",
            "REG_G74_SEC_LAST_ACCEPT": "G74_SEC_LAST_ACCEPT",
            "REG_G74_SEC_LAST_ACCEPT_ARG": "G74_SEC_LAST_ACCEPT_ARG",
            "REG_G74_SEC_LAST_REJECT": "G74_SEC_LAST_REJECT",
            "REG_G74_SEC_LAST_REJECT_ARG": "G74_SEC_LAST_REJECT_ARG",
            "REG_G74_SEC_LAST_FAULT": "G74_SEC_LAST_FAULT",
            "REG_G74_SEC_DOMAIN_STATE": "G74_SEC_DOMAIN_STATE",
            "REG_G74_SEC_LAST_AUTH": "G74_SEC_LAST_AUTH",
            "REG_G74_SEC_RESERVED": "G74_SEC_RESERVED",
            "REG_G74_END": "G74_END",
            "REG_L1_READ_MISSES": "L1_READ_MISSES",
            "REG_L1_WRITE_HITS": "L1_WRITE_HITS",
            "REG_L1_SECTOR_READS": "L1_SECTOR_READS",
            "REG_L1_SECTOR_HITS": "L1_SECTOR_HITS",
            "REG_L1_SECTOR_MISSES": "L1_SECTOR_MISSES",
            "REG_L1_EVICTIONS": "L1_EVICTIONS",
            "REG_L1_MSHR_ALLOCS": "L1_MSHR_ALLOCS",
            "REG_L1_MSHR_MERGES": "L1_MSHR_MERGES",
            "REG_L1_MSHR_FULL": "L1_MSHR_FULL",
            "REG_L1_HIT_UNDER_MISS": "L1_HIT_UNDER_MISS",
            "REG_L1_SETS": "L1_SETS",
            "REG_L1_WAYS": "L1_WAYS",
            "REG_L1_MSHR_ENTRIES": "L1_MSHR_ENTRIES",
            "REG_L1_SECTOR_BYTES": "L1_SECTOR_BYTES",
            "REG_L1_LINE_BYTES": "L1_LINE_BYTES",
            "REG_L1I_REQS": "L1I_REQS",
            "REG_L1I_HITS": "L1I_HITS",
            "REG_L1I_MISSES": "L1I_MISSES",
            "REG_L1I_MEM_REQS": "L1I_MEM_REQS",
            "REG_L1I_MEM_BYTES": "L1I_MEM_BYTES",
            "REG_L1I_MSHR_ALLOCS": "L1I_MSHR_ALLOCS",
            "REG_L1I_MSHR_MERGES": "L1I_MSHR_MERGES",
            "REG_L1I_MSHR_FULL": "L1I_MSHR_FULL",
            "REG_L1I_HIT_UNDER_MISS": "L1I_HIT_UNDER_MISS",
            "REG_L1I_LINE_FILLS": "L1I_LINE_FILLS",
            "REG_L1I_EVICTIONS": "L1I_EVICTIONS",
            "REG_L1I_SETS": "L1I_SETS",
            "REG_L1I_WAYS": "L1I_WAYS",
            "REG_L1I_MSHR_ENTRIES": "L1I_MSHR_ENTRIES",
            "REG_L1I_LINE_BYTES": "L1I_LINE_BYTES",
            "REG_ROP_DEPTH_BOUNDS": "ROP_DEPTH_BOUNDS",
            "REG_ROP_DEPTH_BOUNDS_MIN": "ROP_DEPTH_BOUNDS_MIN",
            "REG_ROP_DEPTH_BOUNDS_MAX": "ROP_DEPTH_BOUNDS_MAX",
            "REG_ROP_DEPTH_BIAS": "ROP_DEPTH_BIAS",
            "REG_ROP_HIZ": "ROP_HIZ",
            "REG_ROP_HIZ_TILES": "ROP_HIZ_TILES",
            "REG_ROP_HIZ_TILES_REJECTED": "ROP_HIZ_TILES_REJECTED",
            "REG_ROP_HIZ_FRAGS_SKIPPED": "ROP_HIZ_FRAGS_SKIPPED",
            "REG_ROP_HIZ_CYCLES": "ROP_HIZ_CYCLES",
            "REG_ROP_HIZ_L1_TILES": "ROP_HIZ_L1_TILES",
            "REG_ROP_HIZ_L1_TILES_REJECTED": "ROP_HIZ_L1_TILES_REJECTED",
            "REG_ROP_HIZ_L2_TILES": "ROP_HIZ_L2_TILES",
            "REG_ROP_HIZ_L2_TILES_REJECTED": "ROP_HIZ_L2_TILES_REJECTED",
            "REG_ROP_HIZ_LEVELS": "ROP_HIZ_LEVELS",
            "REG_ASM_DEPTH_CLAMP": "ASM_DEPTH_CLAMP",
            "REG_ASM_ATTR3_OFF": "ASM_ATTR3_OFF",
            "REG_ASM_ATTR4_OFF": "ASM_ATTR4_OFF",
            "REG_ROP_COLOR_COUNT": "ROP_COLOR_COUNT",
            "REG_ROP_RESOLVE_BASE1": "ROP_RESOLVE_BASE1",
            "REG_ROP_RESOLVE_BASE2": "ROP_RESOLVE_BASE2",
            "REG_ROP_RESOLVE_BASE3": "ROP_RESOLVE_BASE3",
            "REG_ROP_QUERY_ADDR": "ROP_QUERY_ADDR",
            "REG_ROP_QUERY_LAST": "ROP_QUERY_LAST",
            "REG_ROP_RESOLVE_DEPTH_MODE": "ROP_RESOLVE_DEPTH_MODE",
            "REG_ROP_RESOLVE_STENCIL_MODE": "ROP_RESOLVE_STENCIL_MODE",
            "REG_ROP_RESOLVE_DEPTH_BASE": "ROP_RESOLVE_DEPTH_BASE",
            "REG_ROP_RESOLVE_STENCIL_BASE": "ROP_RESOLVE_STENCIL_BASE",
            "REG_ROP_COLOR_BASE1": "ROP_COLOR_BASE1",
            "REG_ROP_COLOR_FORMAT3": "ROP_COLOR_FORMAT3",
            "REG_ROP_CLEAR_COLOR0": "ROP_CLEAR_COLOR0",
            "REG_ROP_CLEAR_COLOR1": "ROP_CLEAR_COLOR1",
            "REG_ROP_CLEAR_COLOR0_HI": "ROP_CLEAR_COLOR0_HI",
            "REG_ROP_CLEAR_COLOR1_HI": "ROP_CLEAR_COLOR1_HI",
            "REG_ROP_BLEND_MODE2": "ROP_BLEND_MODE2",
            "REG_ROP_WRITE_MASK3": "ROP_WRITE_MASK3",
            "REG_CP_VM_REQUESTS": "CP_VM_REQUESTS",
            "REG_CP_VM_TLB_HITS": "CP_VM_TLB_HITS",
            "REG_CP_VM_TLB_MISSES": "CP_VM_TLB_MISSES",
            "REG_CP_VM_WALKS": "CP_VM_WALKS",
            "REG_CP_VM_WALK_LINES": "CP_VM_WALK_LINES",
            "REG_CP_VM_FAULTS": "CP_VM_FAULTS",
            "REG_CP_VM_FLUSH_ASID_COUNT": "CP_VM_FLUSH_ASID_COUNT",
            "REG_CP_VM_FLUSH_ALL_COUNT": "CP_VM_FLUSH_ALL_COUNT",
            "REG_CP_VM_LAST_FAULT_CODE": "CP_VM_LAST_FAULT_CODE",
            "REG_CP_VM_LAST_FAULT_ADDR_LO": "CP_VM_LAST_FAULT_ADDR_LO",
            "REG_CP_VM_LAST_FAULT_ADDR_HI": "CP_VM_LAST_FAULT_ADDR_HI",
            "REG_CP_VM_FLUSH": "CP_VM_FLUSH",
            "REG_CP_VM_FLUSH_ASID": "CP_VM_FLUSH_ASID",
            "REG_SH_MMU_REQUESTS": "SH_MMU_REQUESTS",
            "REG_SH_MMU_TLB_HITS": "SH_MMU_TLB_HITS",
            "REG_SH_MMU_TLB_MISSES": "SH_MMU_TLB_MISSES",
            "REG_SH_MMU_WALKS": "SH_MMU_WALKS",
            "REG_SH_MMU_PWC_HITS": "SH_MMU_PWC_HITS",
            "REG_SH_MMU_WALK_LINES": "SH_MMU_WALK_LINES",
            "REG_SH_MMU_FAULTS": "SH_MMU_FAULTS",
            "REG_SH_MMU_SHOOTDOWNS": "SH_MMU_SHOOTDOWNS",
            "REG_SH_MMU_FLUSH_ALL_COUNT": "SH_MMU_FLUSH_ALL_COUNT",
            "REG_SH_MMU_FLUSH_ASID_COUNT": "SH_MMU_FLUSH_ASID_COUNT",
            "REG_SH_MMU_FLUSH_VMID_COUNT": "SH_MMU_FLUSH_VMID_COUNT",
            "REG_SH_MMU_INVALIDATED": "SH_MMU_INVALIDATED",
            "REG_SH_MMU_DRAIN_CYCLES": "SH_MMU_DRAIN_CYCLES",
            "REG_SH_MMU_MAX_DRAIN": "SH_MMU_MAX_DRAIN",
            "REG_SH_MMU_LAST_FAULT_INFO": "SH_MMU_LAST_FAULT_INFO",
            "REG_SH_MMU_LAST_FAULT_TAGS": "SH_MMU_LAST_FAULT_TAGS",
            "REG_SH_MMU_LAST_FAULT_ADDR_LO": "SH_MMU_LAST_FAULT_ADDR_LO",
            "REG_SH_MMU_LAST_FAULT_ADDR_HI": "SH_MMU_LAST_FAULT_ADDR_HI",
            "REG_SH_MMU_FAULT_CP": "SH_MMU_FAULT_CP",
            "REG_SH_MMU_FAULT_CU_DATA": "SH_MMU_FAULT_CU_DATA",
            "REG_SH_MMU_FAULT_CU_FETCH": "SH_MMU_FAULT_CU_FETCH",
            "REG_SH_MMU_FAULT_MCU": "SH_MMU_FAULT_MCU",
            "REG_SH_MMU_STATUS": "SH_MMU_STATUS",
            "REG_SH_MMU_FLUSH_ALL": "SH_MMU_FLUSH_ALL",
            "REG_SH_MMU_FLUSH_ASID": "SH_MMU_FLUSH_ASID",
            "REG_SH_MMU_FLUSH_VMID": "SH_MMU_FLUSH_VMID",
            "REG_SH_MMU_VMID": "SH_MMU_VMID",
            "REG_CP_PKT_CAP": "CP_PKT_CAP",
            "REG_CP_PKT_OPCODES": "CP_PKT_OPCODES",
            "REG_CP_CTX_RING_MODE": "CP_CTX_RING_MODE",
            "REG_CP_PKT_PACKETS": "CP_PKT_PACKETS",
            "REG_RASTER_PRIMKIND": "RASTER_PRIMKIND",
            "REG_RASTER_POINTSIZE": "RASTER_POINTSIZE",
            "REG_RASTER_LINEWIDTH": "RASTER_LINEWIDTH",
            "REG_RASTER_SAMPLE_SHADING": "RASTER_SAMPLE_SHADING",
            "REG_RASTER_SHADED_SAMPLES": "RASTER_SHADED_SAMPLES",
            "REG_CP_PKT_PAYLOAD_DWORDS": "CP_PKT_PAYLOAD_DWORDS",
            "REG_CP_PKT_FAULTS": "CP_PKT_FAULTS",
            "REG_CP_CTX_FAULT_PKT_HDR": "CP_CTX_FAULT_PKT_HDR",
            "REG_CP_CTX_FAULT_PKT_OFF": "CP_CTX_FAULT_PKT_OFF",
            "REG_GRID_X": "GRID_X",
            "REG_GRID_Y": "GRID_Y",
            "REG_GRID_Z": "GRID_Z",
            "REG_BLOCK_X": "BLOCK_X",
            "REG_BLOCK_Y": "BLOCK_Y",
            "REG_BLOCK_Z": "BLOCK_Z",
            "REG_MCU_SCHED_STATE": "MCU_SCHED_STATE",
            "REG_MCU_SCHED_SUBMITS": "MCU_SCHED_SUBMITS",
            "REG_MCU_SCHED_DISPATCHES": "MCU_SCHED_DISPATCHES",
            "REG_MCU_SCHED_COMPLETIONS": "MCU_SCHED_COMPLETIONS",
            "REG_MCU_SCHED_PREEMPTIONS": "MCU_SCHED_PREEMPTIONS",
            "REG_MCU_SCHED_FAULTS": "MCU_SCHED_FAULTS",
            "REG_MCU_SCHED_QSTATE": "MCU_SCHED_QSTATE",
            "REG_MCU_SCHED_ORDER": "MCU_SCHED_ORDER",
            "REG_MCU_SCHED_CP_IRQS": "MCU_SCHED_CP_IRQS",
            "REG_MCU_SCHED_LAST_FAULT": "MCU_SCHED_LAST_FAULT",
            "REG_MCU_SCHED_PREEMPT_INFO": "MCU_SCHED_PREEMPT_INFO",
            "REG_MCU_SCHED_PREEMPT_CYCLES": "MCU_SCHED_PREEMPT_CYCLES",
            "REG_L2_SLICE_EX_BASE": "L2_SLICE_EX_BASE",
            "REG_L2_SLICE_EX_STRIDE": "L2_SLICE_EX_STRIDE",
            "REG_L2_QOS_CTL": "L2_QOS_CTL",
            "REG_L2_QOS_GRANTS": "L2_QOS_GRANTS",
            "REG_L2_QOS_ROW_HITS": "L2_QOS_ROW_HITS",
            "REG_L2_QOS_ROW_MISSES": "L2_QOS_ROW_MISSES",
            "REG_L2_QOS_AGE_PICKS": "L2_QOS_AGE_PICKS",
            "REG_L2_QOS_READ_PICKS": "L2_QOS_READ_PICKS",
            "REG_L2_QOS_WRITE_PICKS": "L2_QOS_WRITE_PICKS",
            "REG_L2_QOS_ATOMIC_PICKS": "L2_QOS_ATOMIC_PICKS",
            "REG_COPY_BASE": "COPY_BASE",
            "REG_COPY_STATUS": "COPY_STATUS",
            "REG_COPY_CMDS": "COPY_CMDS",
            "REG_COPY_BYTES_COPIED": "COPY_BYTES_COPIED",
            "REG_COPY_BYTES_FILLED": "COPY_BYTES_FILLED",
            "REG_COPY_LINE_READS": "COPY_LINE_READS",
            "REG_COPY_LINE_WRITES": "COPY_LINE_WRITES",
            "REG_COPY_FAULTS": "COPY_FAULTS",
            "REG_COPY_LAST_OP_CTX": "COPY_LAST_OP_CTX",
            "REG_COPY_LAST_SIZE": "COPY_LAST_SIZE",
            "REG_COPY_LAST_SRC_LO": "COPY_LAST_SRC_LO",
            "REG_COPY_LAST_SRC_HI": "COPY_LAST_SRC_HI",
            "REG_COPY_LAST_DST_LO": "COPY_LAST_DST_LO",
            "REG_COPY_LAST_DST_HI": "COPY_LAST_DST_HI",
            "REG_COPY_LAST_PATTERN": "COPY_LAST_PATTERN",
            "REG_COPY_LAST_MODE": "COPY_LAST_MODE",
            "REG_COPY_LAST_FAULT": "COPY_LAST_FAULT",
            "REG_COPY_LAST_FAULT_ADDR_LO": "COPY_LAST_FAULT_ADDR_LO",
            "REG_COPY_LAST_FAULT_ADDR_HI": "COPY_LAST_FAULT_ADDR_HI",
            "REG_COPY_LAST_CYCLES": "COPY_LAST_CYCLES",
            "REG_COPY_LAST_BYTES": "COPY_LAST_BYTES",
            "REG_COPY_LAST_LINES_READ": "COPY_LAST_LINES_READ",
            "REG_COPY_LAST_LINES_WRITTEN": "COPY_LAST_LINES_WRITTEN",
            "REG_COPY_LIST_CMDS": "COPY_LIST_CMDS",
            "REG_COPY_LIST_ENTRIES": "COPY_LIST_ENTRIES",
            "REG_COPY_LIST_LAST_COUNT": "COPY_LIST_LAST_COUNT",
            "REG_COPY_LIST_LAST_HEAD": "COPY_LIST_LAST_HEAD",
            "REG_COPY_LIST_LAST_TAIL": "COPY_LIST_LAST_TAIL",
            "REG_COPY_LIST_LAST_STATUS": "COPY_LIST_LAST_STATUS",
            "REG_COPY_LIST_LAST_BYTES": "COPY_LIST_LAST_BYTES",
            "REG_COPY_END": "COPY_END",
            "REG_L2_BANK_PARALLEL_CYCLES": "L2_BANK_PARALLEL_CYCLES",
            "REG_L2_BANK_CONFLICT_CYCLES": "L2_BANK_CONFLICT_CYCLES",
            "REG_SECTOR_BASE": "SECTOR_BASE",
            "REG_SECTOR_CFG": "SECTOR_CFG",
            "REG_SECTOR_L1_FILLS": "SECTOR_L1_FILLS",
            "REG_SECTOR_L1_FILL_SECTORS": "SECTOR_L1_FILL_SECTORS",
            "REG_SECTOR_L1_INSTALLS": "SECTOR_L1_INSTALLS",
            "REG_SECTOR_L1_REPLAYS": "SECTOR_L1_REPLAYS",
            "REG_SECTOR_L1_PARTIAL_FILLS": "SECTOR_L1_PARTIAL_FILLS",
            "REG_SECTOR_L2_READS": "SECTOR_L2_READS",
            "REG_SECTOR_L2_HITS": "SECTOR_L2_HITS",
            "REG_SECTOR_L2_MISSES": "SECTOR_L2_MISSES",
            "REG_SECTOR_L2_FILLS": "SECTOR_L2_FILLS",
            "REG_SECTOR_L2_FILL_SECTORS": "SECTOR_L2_FILL_SECTORS",
            "REG_SECTOR_L2_INSTALLS": "SECTOR_L2_INSTALLS",
            "REG_SECTOR_L2_PARTIAL_FILLS": "SECTOR_L2_PARTIAL_FILLS",
            "REG_SECTOR_L2_PARTIAL_INSTALLS": "SECTOR_L2_PARTIAL_INSTALLS",
            "REG_SECTOR_L2_UPGRADES": "SECTOR_L2_UPGRADES",
            "REG_SECTOR_L2_MASK_MERGES": "SECTOR_L2_MASK_MERGES",
            "REG_SECTOR_END": "SECTOR_END",
            "REG_RF_BASE": "RF_BASE",
            "REG_RF_CFG": "RF_CFG",
            "REG_RF_CTL": "RF_CTL",
            "REG_RF_READS": "RF_READS",
            "REG_RF_UNIFORM_READS": "RF_UNIFORM_READS",
            "REG_RF_BANK_CONFLICTS": "RF_BANK_CONFLICTS",
            "REG_RF_CONFLICT_CYCLES": "RF_CONFLICT_CYCLES",
            "REG_RF_COLLECT_CYCLES": "RF_COLLECT_CYCLES",
            "REG_RF_COLLECTOR_ENTERED": "RF_COLLECTOR_ENTERED",
            "REG_RF_COLLECTOR_ISSUED": "RF_COLLECTOR_ISSUED",
            "REG_RF_COLLECTOR_BYPASS": "RF_COLLECTOR_BYPASS",
            "REG_RF_COLLECTOR_STALLS": "RF_COLLECTOR_STALLS",
            "REG_RF_COLLECTOR_DISCARDS": "RF_COLLECTOR_DISCARDS",
            "REG_RF_BANKED_WRITES": "RF_BANKED_WRITES",
            "REG_RF_LAST_INFO": "RF_LAST_INFO",
            "REG_RF_END": "RF_END",
            "REG_TMU_SLICE_BASE": "TMU_SLICE_BASE",
            "REG_TMU_SLICE_CTL": "TMU_SLICE_CTL",
            "REG_TMU_SLICE_SLICES": "TMU_SLICE_SLICES",
            "REG_TMU_SLICE_CUS": "TMU_SLICE_CUS",
            "REG_TMU_SLICE_REQS": "TMU_SLICE_REQS",
            "REG_TMU_SLICE_RESPS": "TMU_SLICE_RESPS",
            "REG_TMU_SLICE_TEXELS": "TMU_SLICE_TEXELS",
            "REG_TMU_SLICE_FAULTS": "TMU_SLICE_FAULTS",
            "REG_TMU_SLICE_STALLS": "TMU_SLICE_STALLS",
            "REG_TMU_SLICE_PORT_BASE": "TMU_SLICE_PORT_BASE",
            "REG_TMU_SLICE_PORT_STRIDE": "TMU_SLICE_PORT_STRIDE",
            "REG_TMU_SLICE_PORT_REQS": "TMU_SLICE_PORT_REQS",
            "REG_TMU_SLICE_PORT_RESPS": "TMU_SLICE_PORT_RESPS",
            "REG_TMU_SLICE_PORT_TEXELS": "TMU_SLICE_PORT_TEXELS",
            "REG_TMU_SLICE_PORT_FAULTS": "TMU_SLICE_PORT_FAULTS",
            "REG_TMU_SLICE_END": "TMU_SLICE_END",
            "REG_TMU_ARB_BASE": "TMU_ARB_BASE",
            "REG_TMU_ARB_CTL": "TMU_ARB_CTL",
            "REG_TMU_ARB_GRANT_CYCLES": "TMU_ARB_GRANT_CYCLES",
            "REG_TMU_ARB_CONTENTION_CYCLES": "TMU_ARB_CONTENTION_CYCLES",
            "REG_TMU_ARB_STARVATION_CYCLES": "TMU_ARB_STARVATION_CYCLES",
            "REG_TMU_ARB_MAX_WAIT_AGE": "TMU_ARB_MAX_WAIT_AGE",
            "REG_TMU_ARB_GRANTS_BASE": "TMU_ARB_GRANTS_BASE",
            "REG_TMU_ARB_GRANTS_STRIDE": "TMU_ARB_GRANTS_STRIDE",
            "REG_TMU_ARB_GRANTS_END": "TMU_ARB_GRANTS_END",
            "REG_TMU_ARB_WAITS_BASE": "TMU_ARB_WAITS_BASE",
            "REG_TMU_ARB_WAITS_STRIDE": "TMU_ARB_WAITS_STRIDE",
            "REG_TMU_ARB_WAITS_END": "TMU_ARB_WAITS_END",
            "REG_TMU_ARB_END": "TMU_ARB_END",
            "REG_SCALAR_BASE": "SCALAR_BASE",
            "REG_SCALAR_CAP": "SCALAR_CAP",
            "REG_SCALAR_CFG": "SCALAR_CFG",
            "REG_SCALAR_CTL": "SCALAR_CTL",
            "REG_SCALAR_STATUS": "SCALAR_STATUS",
            "REG_SCALAR_ACCEPTED": "SCALAR_ACCEPTED",
            "REG_SCALAR_POPPED": "SCALAR_POPPED",
            "REG_SCALAR_OCCUPANCY": "SCALAR_OCCUPANCY",
            "REG_SCALAR_STALLS": "SCALAR_STALLS",
            "REG_SCALAR_REJECTS": "SCALAR_REJECTS",
            "REG_SCALAR_FAULTS": "SCALAR_FAULTS",
            "REG_SCALAR_LAST_FAULT": "SCALAR_LAST_FAULT",
            "REG_SCALAR_LAST_REJECT": "SCALAR_LAST_REJECT",
            "REG_SCALAR_INSTS": "SCALAR_INSTS",
            "REG_SCALAR_READS": "SCALAR_READS",
            "REG_SCALAR_EXPORTS": "SCALAR_EXPORTS",
            "REG_SCALAR_EXPORT_STALLS": "SCALAR_EXPORT_STALLS",
            "REG_SCALAR_INST_REJECTS": "SCALAR_INST_REJECTS",
            "REG_SCALAR_LAST_INFO": "SCALAR_LAST_INFO",
            "REG_SCALAR_HEAD": "SCALAR_HEAD",
            "REG_SCALAR_TAIL": "SCALAR_TAIL",
            "REG_SCALAR_REC_SEL": "SCALAR_REC_SEL",
            "REG_SCALAR_REC_META": "SCALAR_REC_META",
            "REG_SCALAR_REC_VALUE": "SCALAR_REC_VALUE",
            "REG_SCALAR_POP": "SCALAR_POP",
            "REG_SCALAR_END": "SCALAR_END",
            "REG_L2_PIPE_CFG": "L2_PIPE_CFG",
            "REG_L2_PIPE_MAX_OUT": "L2_PIPE_MAX_OUT",
            "REG_L2_PIPE_BUSY_CYCLES": "L2_PIPE_BUSY_CYCLES",
            "REG_L2_PIPE_RESP_CYCLES": "L2_PIPE_RESP_CYCLES",
            "REG_L2_PIPE_RESP_COUNT": "L2_PIPE_RESP_COUNT",
            "REG_L2_PIPE_INFLIGHT_CYCLES": "L2_PIPE_INFLIGHT_CYCLES",
            "REG_L2_PIPE_CONFLICT_STALLS": "L2_PIPE_CONFLICT_STALLS",
            "REG_L2_PIPE_DEPTH_STALLS": "L2_PIPE_DEPTH_STALLS",
            "REG_CP_CTX_ENGINE": "CP_CTX_ENGINE",
            "REG_CP_ENG_STATE": "CP_ENG_STATE",
            "REG_CP_ENG_GFX_RETIRED": "CP_ENG_GFX_RETIRED",
            "REG_CP_ENG_CMP_RETIRED": "CP_ENG_CMP_RETIRED",
            "REG_CP_ENG_GFX_PENDING_CYCLES": "CP_ENG_GFX_PENDING_CYCLES",
            "REG_CP_ENG_CMP_PENDING_CYCLES": "CP_ENG_CMP_PENDING_CYCLES",
            "REG_CP_ENG_BOTH_PENDING_CYCLES": "CP_ENG_BOTH_PENDING_CYCLES",
            "REG_CP_ENG_SWITCHES": "CP_ENG_SWITCHES",
            "REG_CP_ENG_SERIAL_CYCLES": "CP_ENG_SERIAL_CYCLES",
            "REG_CP_ENG_GFX_FAULTS": "CP_ENG_GFX_FAULTS",
            "REG_CP_ENG_CMP_FAULTS": "CP_ENG_CMP_FAULTS",
            "REG_KCMD_STATE": "KCMD_STATE",
            "REG_KCMD_HEAD": "KCMD_HEAD",
            "REG_KCMD_TAIL": "KCMD_TAIL",
            "REG_KCMD_DOORBELLS": "KCMD_DOORBELLS",
            "REG_KCMD_CMDS": "KCMD_CMDS",
            "REG_KCMD_FAULTS": "KCMD_FAULTS",
            "REG_KCMD_LAST_FAULT": "KCMD_LAST_FAULT",
            "REG_KCMD_FAULT_OFF": "KCMD_FAULT_OFF",
            "REG_KCMD_ENGINE_ACTIVE": "KCMD_ENGINE_ACTIVE",
            "REG_KCMD_RING_BASE": "KCMD_RING_BASE",
            "REG_KCMD_RING_SIZE": "KCMD_RING_SIZE",
            "REG_KCMD_LAST_QID": "KCMD_LAST_QID",
            "REG_A2B_SCHED_QUANTUM": "A2B_SCHED_QUANTUM",
            "REG_A2B_SCHED_SLICES": "A2B_SCHED_SLICES",
            "REG_A2B_SCHED_QUANTUM_EXPIRIES": "A2B_SCHED_QUANTUM_EXPIRIES",
            "REG_A2B_SCHED_SLICE_CYCLES": "A2B_SCHED_SLICE_CYCLES",
            "REG_A2B_SCHED_MAX_SLICE_CYCLES": "A2B_SCHED_MAX_SLICE_CYCLES",
            "REG_A2B_SCHED_PREEMPT_DEFERRED": "A2B_SCHED_PREEMPT_DEFERRED",
            "REG_A2B_DOORBELL_ACCEPTED": "A2B_DOORBELL_ACCEPTED",
            "REG_A2B_DOORBELL_INVALID": "A2B_DOORBELL_INVALID",
            "REG_A2B_DOORBELL_FAULTS": "A2B_DOORBELL_FAULTS",
            "REG_A2B_DOORBELL_LAST": "A2B_DOORBELL_LAST",
            "REG_A2B_DOORBELL_PENDING": "A2B_DOORBELL_PENDING",
            "REG_A2B_DOORBELL_RING": "A2B_DOORBELL_RING",
            "REG_A2C_PKT_JOBS": "A2C_PKT_JOBS",
            "REG_A2C_PKT_BUILT": "A2C_PKT_BUILT",
            "REG_A2C_PKT_DWORDS": "A2C_PKT_DWORDS",
            "REG_A2C_PKT_LAST": "A2C_PKT_LAST",
            "REG_A2C_PKT_TAIL": "A2C_PKT_TAIL",
            "REG_A2C_PKT_HEAD": "A2C_PKT_HEAD",
            "REG_A2C_PKT_BASE": "A2C_PKT_BASE",
            "REG_A2C_PKT_BYTES": "A2C_PKT_BYTES",
            "REG_A2C_PKT_FENCE": "A2C_PKT_FENCE",
            "REG_A2C_BOOT_SLOT0_FLAGS": "A2C_BOOT_SLOT0_FLAGS",
            "REG_A2C_BOOT_SLOT0_VERSION": "A2C_BOOT_SLOT0_VERSION",
            "REG_A2C_BOOT_SLOT0_LEN": "A2C_BOOT_SLOT0_LEN",
            "REG_A2C_BOOT_SLOT0_ADDR": "A2C_BOOT_SLOT0_ADDR",
            "REG_A2C_BOOT_SLOT0_HASH": "A2C_BOOT_SLOT0_HASH",
            "REG_A2C_BOOT_SLOT1_FLAGS": "A2C_BOOT_SLOT1_FLAGS",
            "REG_A2C_BOOT_SLOT1_VERSION": "A2C_BOOT_SLOT1_VERSION",
            "REG_A2C_BOOT_SLOT1_LEN": "A2C_BOOT_SLOT1_LEN",
            "REG_A2C_BOOT_SLOT1_ADDR": "A2C_BOOT_SLOT1_ADDR",
            "REG_A2C_BOOT_SLOT1_HASH": "A2C_BOOT_SLOT1_HASH",
            "REG_A2C_BOOT_ROLLBACK_CTR": "A2C_BOOT_ROLLBACK_CTR",
            "REG_A2C_BOOT_ROLLBACK_COUNT": "A2C_BOOT_ROLLBACK_COUNT",
            "REG_A2C_BOOT_UPDATE_ACCEPTED": "A2C_BOOT_UPDATE_ACCEPTED",
            "REG_A2C_BOOT_UPDATE_REJECTED": "A2C_BOOT_UPDATE_REJECTED",
            "REG_A2C_BOOT_DOWNGRADE_REJECTED": "A2C_BOOT_DOWNGRADE_REJECTED",
            "REG_A2C_BOOT_LAST_STATUS": "A2C_BOOT_LAST_STATUS",
            "REG_A2C_BOOT_LAST_VERSION": "A2C_BOOT_LAST_VERSION",
            "REG_A2C_BOOT_LAST_FAULT": "A2C_BOOT_LAST_FAULT",
            "REG_A2C_BOOT_COUNT": "A2C_BOOT_COUNT",
            "REG_A2D_BASE": "A2D_BASE",
            "REG_A2D_PERSIST_CTL": "A2D_PERSIST_CTL",
            "REG_A2D_PERSIST_VALID": "A2D_PERSIST_VALID",
            "REG_A2D_PERSIST_WIPE_COUNT": "A2D_PERSIST_WIPE_COUNT",
            "REG_A2D_QDESC_SEL": "A2D_QDESC_SEL",
            "REG_A2D_QDESC_META": "A2D_QDESC_META",
            "REG_A2D_QDESC_BASE_LO": "A2D_QDESC_BASE_LO",
            "REG_A2D_QDESC_BASE_HI": "A2D_QDESC_BASE_HI",
            "REG_A2D_QDESC_SIZE": "A2D_QDESC_SIZE",
            "REG_A2D_QDESC_TAIL": "A2D_QDESC_TAIL",
            "REG_A2D_QDESC_FENCE_LO": "A2D_QDESC_FENCE_LO",
            "REG_A2D_QDESC_FENCE_HI": "A2D_QDESC_FENCE_HI",
            "REG_A2D_QDESC_SATP_LO": "A2D_QDESC_SATP_LO",
            "REG_A2D_QDESC_SATP_HI": "A2D_QDESC_SATP_HI",
            "REG_A2D_QDESC_AUX": "A2D_QDESC_AUX",
            "REG_A2D_PERSIST_RESTORED": "A2D_PERSIST_RESTORED",
            "REG_A2D_PERSIST_RESTORE_FAULTS": "A2D_PERSIST_RESTORE_FAULTS",
            "REG_A2D_PERSIST_LAST_FAULT": "A2D_PERSIST_LAST_FAULT",
            "REG_A2D_PERSIST_GSTATE": "A2D_PERSIST_GSTATE",
            "REG_A2D_PERSIST_QUANTUM": "A2D_PERSIST_QUANTUM",
            "REG_A2D_RESERVED_0": "A2D_RESERVED_0",
            "REG_A2D_CQ_BASE_LO": "A2D_CQ_BASE_LO",
            "REG_A2D_CQ_BASE_HI": "A2D_CQ_BASE_HI",
            "REG_A2D_CQ_SIZE": "A2D_CQ_SIZE",
            "REG_A2D_CQ_ENTRY_SIZE": "A2D_CQ_ENTRY_SIZE",
            "REG_A2D_CQ_TAIL": "A2D_CQ_TAIL",
            "REG_A2D_CQ_COUNT": "A2D_CQ_COUNT",
            "REG_A2D_CQ_SEQ": "A2D_CQ_SEQ",
            "REG_A2D_CQ_FAULTS": "A2D_CQ_FAULTS",
            "REG_A2D_CQ_STATUS": "A2D_CQ_STATUS",
            "REG_A2D_CQ_LAST_FAULT": "A2D_CQ_LAST_FAULT",
            "REG_A2D_CQ_LAST_RECORD": "A2D_CQ_LAST_RECORD",
            "REG_A2D_RESERVED_1": "A2D_RESERVED_1",
            "REG_A2D_END": "A2D_END",
            "REG_HWCQ_BASE": "HWCQ_BASE",
            "REG_HWCQ_CTL": "HWCQ_CTL",
            "REG_HWCQ_CMD": "HWCQ_CMD",
            "REG_HWCQ_CFG_BASE_LO": "HWCQ_CFG_BASE_LO",
            "REG_HWCQ_CFG_BASE_HI": "HWCQ_CFG_BASE_HI",
            "REG_HWCQ_CFG_SIZE": "HWCQ_CFG_SIZE",
            "REG_HWCQ_CFG_ENTRY_SIZE": "HWCQ_CFG_ENTRY_SIZE",
            "REG_HWCQ_BASE_LO": "HWCQ_BASE_LO",
            "REG_HWCQ_BASE_HI": "HWCQ_BASE_HI",
            "REG_HWCQ_SIZE": "HWCQ_SIZE",
            "REG_HWCQ_ENTRY_SIZE": "HWCQ_ENTRY_SIZE",
            "REG_HWCQ_STATUS": "HWCQ_STATUS",
            "REG_HWCQ_TAIL": "HWCQ_TAIL",
            "REG_HWCQ_COUNT": "HWCQ_COUNT",
            "REG_HWCQ_SEQ": "HWCQ_SEQ",
            "REG_HWCQ_LAST_RECORD": "HWCQ_LAST_RECORD",
            "REG_HWCQ_FAULTS": "HWCQ_FAULTS",
            "REG_HWCQ_LAST_FAULT": "HWCQ_LAST_FAULT",
            "REG_HWCQ_FAULT_ADDR_LO": "HWCQ_FAULT_ADDR_LO",
            "REG_HWCQ_FAULT_ADDR_HI": "HWCQ_FAULT_ADDR_HI",
            "REG_HWCQ_FAULT_DATA": "HWCQ_FAULT_DATA",
            "REG_HWCQ_IRQ_STATUS": "HWCQ_IRQ_STATUS",
            "REG_HWCQ_IRQ_MASK": "HWCQ_IRQ_MASK",
            "REG_HWCQ_IRQ_CLEAR": "HWCQ_IRQ_CLEAR",
            "REG_HWCQ_WRITES": "HWCQ_WRITES",
            "REG_HWCQ_LAST_CYCLES": "HWCQ_LAST_CYCLES",
            "REG_HWCQ_COMMITS": "HWCQ_COMMITS",
            "REG_HWCQ_CFG_COUNT": "HWCQ_CFG_COUNT",
            "REG_HWCQ_ABORTS": "HWCQ_ABORTS",
            "REG_HWCQ_END": "HWCQ_END",
            "REG_EVQ_BASE": "EVQ_BASE",
            "REG_EVQ_CTL": "EVQ_CTL",
            "REG_EVQ_THRESHOLD": "EVQ_THRESHOLD",
            "REG_EVQ_TIMER": "EVQ_TIMER",
            "REG_EVQ_PERSIST_CTL": "EVQ_PERSIST_CTL",
            "REG_EVQ_STATUS": "EVQ_STATUS",
            "REG_EVQ_QUEUE_COUNT": "EVQ_QUEUE_COUNT",
            "REG_EVQ_QUEUE_DEPTH": "EVQ_QUEUE_DEPTH",
            "REG_EVQ_ENQUEUED": "EVQ_ENQUEUED",
            "REG_EVQ_DISCARDED": "EVQ_DISCARDED",
            "REG_EVQ_FULL_REJECTS": "EVQ_FULL_REJECTS",
            "REG_EVQ_HIGH_WATER": "EVQ_HIGH_WATER",
            "REG_EVQ_IRQ_PENDING": "EVQ_IRQ_PENDING",
            "REG_EVQ_IRQ_EVENTS": "EVQ_IRQ_EVENTS",
            "REG_EVQ_IRQ_RAISED": "EVQ_IRQ_RAISED",
            "REG_EVQ_IRQ_THRESHOLD_HITS": "EVQ_IRQ_THRESHOLD_HITS",
            "REG_EVQ_IRQ_TIMER_HITS": "EVQ_IRQ_TIMER_HITS",
            "REG_EVQ_IRQ_LAST_CYCLES": "EVQ_IRQ_LAST_CYCLES",
            "REG_EVQ_IRQ_CLEAR": "EVQ_IRQ_CLEAR",
            "REG_EVQ_EV_W1": "EVQ_EV_W1",
            "REG_EVQ_EV_HEAD": "EVQ_EV_HEAD",
            "REG_EVQ_EV_PAYLOAD": "EVQ_EV_PAYLOAD",
            "REG_EVQ_EV_FENCE_LO": "EVQ_EV_FENCE_LO",
            "REG_EVQ_EV_FENCE_HI": "EVQ_EV_FENCE_HI",
            "REG_EVQ_EV_SUBMIT": "EVQ_EV_SUBMIT",
            "REG_EVQ_EV_RESULT": "EVQ_EV_RESULT",
            "REG_EVQ_END": "EVQ_END",
            "REG_L2_POLICY_BASE": "L2_POLICY_BASE",
            "REG_L2_POLICY_CTL": "L2_POLICY_CTL",
            "REG_L2_POLICY_STATUS": "L2_POLICY_STATUS",
            "REG_L2_POLICY_FAULTS": "L2_POLICY_FAULTS",
            "REG_L2_POLICY_LAST": "L2_POLICY_LAST",
            "REG_L2_POLICY_BYPASS_FILLS": "L2_POLICY_BYPASS_FILLS",
            "REG_L2_POLICY_EVICT_FIRST": "L2_POLICY_EVICT_FIRST",
            "REG_L2_POLICY_END": "L2_POLICY_END",
            "REG_L2_SCRUB_BASE": "L2_SCRUB_BASE",
            "REG_L2_SCRUB_CTL": "L2_SCRUB_CTL",
            "REG_L2_SCRUB_STATUS": "L2_SCRUB_STATUS",
            "REG_L2_SCRUB_SCHEDULED": "L2_SCRUB_SCHEDULED",
            "REG_L2_SCRUB_COMPLETED": "L2_SCRUB_COMPLETED",
            "REG_L2_SCRUB_ARRAY_REPAIRS": "L2_SCRUB_ARRAY_REPAIRS",
            "REG_L2_SCRUB_FAULTS": "L2_SCRUB_FAULTS",
            "REG_L2_SCRUB_END": "L2_SCRUB_END",
            "REG_MEMCTL_BASE": "MEMCTL_BASE",
            "REG_MEMCTL_CAP": "MEMCTL_CAP",
            "REG_MEMCTL_CTL": "MEMCTL_CTL",
            "REG_MEMCTL_STATUS": "MEMCTL_STATUS",
            "REG_MEMCTL_FAULTS": "MEMCTL_FAULTS",
            "REG_MEMCTL_LAST": "MEMCTL_LAST",
            "REG_MEMCTL_REQUESTS": "MEMCTL_REQUESTS",
            "REG_MEMCTL_ROW_HITS": "MEMCTL_ROW_HITS",
            "REG_MEMCTL_ROW_MISSES": "MEMCTL_ROW_MISSES",
            "REG_MEMCTL_BANK_CONFLICTS": "MEMCTL_BANK_CONFLICTS",
            "REG_MEMCTL_REFRESHES": "MEMCTL_REFRESHES",
            "REG_MEMCTL_REFRESH_DEFERRED": "MEMCTL_REFRESH_DEFERRED",
            "REG_MEMCTL_AGING_PICKS": "MEMCTL_AGING_PICKS",
            "REG_MEMCTL_READ_GRANTS": "MEMCTL_READ_GRANTS",
            "REG_MEMCTL_WRITE_GRANTS": "MEMCTL_WRITE_GRANTS",
            "REG_MEMCTL_ATOMIC_GRANTS": "MEMCTL_ATOMIC_GRANTS",
            "REG_MEMCTL_QUEUE_CYCLES": "MEMCTL_QUEUE_CYCLES",
            "REG_MEMCTL_MAX_QUEUE": "MEMCTL_MAX_QUEUE",
            "REG_MEMCTL_ACTIVE_CYCLES": "MEMCTL_ACTIVE_CYCLES",
            "REG_MEMCTL_REFRESH_ACTIVE_CYCLES": "MEMCTL_REFRESH_ACTIVE_CYCLES",
            "REG_MEMCTL_LAST_ADDR_LO": "MEMCTL_LAST_ADDR_LO",
            "REG_MEMCTL_END": "MEMCTL_END",
            "REG_GFX_VM_BASE": "GFX_VM_BASE",
            "REG_GFX_VM_REQUESTS": "GFX_VM_REQUESTS",
            "REG_GFX_VM_TLB_HITS": "GFX_VM_TLB_HITS",
            "REG_GFX_VM_TLB_MISSES": "GFX_VM_TLB_MISSES",
            "REG_GFX_VM_WALKS": "GFX_VM_WALKS",
            "REG_GFX_VM_WALK_LINES": "GFX_VM_WALK_LINES",
            "REG_GFX_VM_FAULTS": "GFX_VM_FAULTS",
            "REG_GFX_VM_FLUSH_ASID_COUNT": "GFX_VM_FLUSH_ASID_COUNT",
            "REG_GFX_VM_FLUSH_ALL_COUNT": "GFX_VM_FLUSH_ALL_COUNT",
            "REG_GFX_VM_LAST_FAULT_CODE": "GFX_VM_LAST_FAULT_CODE",
            "REG_GFX_VM_LAST_FAULT_ADDR_LO": "GFX_VM_LAST_FAULT_ADDR_LO",
            "REG_GFX_VM_LAST_FAULT_ADDR_HI": "GFX_VM_LAST_FAULT_ADDR_HI",
            "REG_GFX_VM_LAST_FAULT_TAGS": "GFX_VM_LAST_FAULT_TAGS",
            "REG_GFX_VM_FAULT_CLEAR": "GFX_VM_FAULT_CLEAR",
            "REG_GFX_VM_SHARED_FAULT_COUNT": "GFX_VM_SHARED_FAULT_COUNT",
            "REG_A2F_BASE": "A2F_BASE",
            "REG_A2F_CTL": "A2F_CTL",
            "REG_A2F_CTX_SEL": "A2F_CTX_SEL",
            "REG_A2F_SPILL_BASE_LO": "A2F_SPILL_BASE_LO",
            "REG_A2F_SPILL_BASE_HI": "A2F_SPILL_BASE_HI",
            "REG_A2F_SPILL_SIZE": "A2F_SPILL_SIZE",
            "REG_A2F_CTX_CTL": "A2F_CTX_CTL",
            "REG_A2F_STATUS": "A2F_STATUS",
            "REG_A2F_FAULT": "A2F_FAULT",
            "REG_A2F_LAST_CTX": "A2F_LAST_CTX",
            "REG_A2F_LAST_WG": "A2F_LAST_WG",
            "REG_A2F_LAST_PC": "A2F_LAST_PC",
            "REG_A2F_LAST_ACTIVE": "A2F_LAST_ACTIVE",
            "REG_A2F_LAST_WARPS": "A2F_LAST_WARPS",
            "REG_A2F_CHECKPOINTS": "A2F_CHECKPOINTS",
            "REG_A2F_RESTORES": "A2F_RESTORES",
            "REG_A2F_REJECTS": "A2F_REJECTS",
            "REG_A2F_FAULTS": "A2F_FAULTS",
            "REG_A2F_BYTES_SPILLED": "A2F_BYTES_SPILLED",
            "REG_A2F_BYTES_RESTORED": "A2F_BYTES_RESTORED",
            "REG_A2F_LAST_CYCLES": "A2F_LAST_CYCLES",
            "REG_A2F_LAST_SMEM_WORDS": "A2F_LAST_SMEM_WORDS",
            "REG_A2F_LAST_STATE_WORDS": "A2F_LAST_STATE_WORDS",
            "REG_A2F_LAST_SEQ": "A2F_LAST_SEQ",
            "REG_A2F_LAST_RESTORE_WG": "A2F_LAST_RESTORE_WG",
            "REG_A2F_LAST_RESTORE_PC": "A2F_LAST_RESTORE_PC",
            "REG_A2F_LAST_FAULT_PC": "A2F_LAST_FAULT_PC",
            "REG_A2F_LAST_SPILL_BASE_LO": "A2F_LAST_SPILL_BASE_LO",
            "REG_A2F_LAST_SPILL_BASE_HI": "A2F_LAST_SPILL_BASE_HI",
            "REG_A2F_LAST_SPILL_BYTES": "A2F_LAST_SPILL_BYTES",
            "REG_A2F_CTX_STATE": "A2F_CTX_STATE",
            "REG_A2F_VERSION": "A2F_VERSION",
            "REG_A2F_RESERVED": "A2F_RESERVED",
            "REG_A2F_END": "A2F_END",
            "REG_GFX_VM_END": "GFX_VM_END",


            "REG_TS_MMU_BASE": "TS_MMU_BASE",
            "REG_TS_MMU_CAP": "TS_MMU_CAP",
            "REG_TS_MMU_CTL": "TS_MMU_CTL",
            "REG_TS_MMU_S2_SATP_LO": "TS_MMU_S2_SATP_LO",
            "REG_TS_MMU_S2_SATP_HI": "TS_MMU_S2_SATP_HI",
            "REG_TS_MMU_FLUSH": "TS_MMU_FLUSH",
            "REG_TS_MMU_FLUSH_ASID": "TS_MMU_FLUSH_ASID",
            "REG_TS_MMU_STATUS": "TS_MMU_STATUS",
            "REG_TS_MMU_REQUESTS": "TS_MMU_REQUESTS",
            "REG_TS_MMU_STAGE1_TLB_HITS": "TS_MMU_STAGE1_TLB_HITS",
            "REG_TS_MMU_STAGE1_TLB_MISSES": "TS_MMU_STAGE1_TLB_MISSES",
            "REG_TS_MMU_STAGE2_TLB_HITS": "TS_MMU_STAGE2_TLB_HITS",
            "REG_TS_MMU_STAGE2_TLB_MISSES": "TS_MMU_STAGE2_TLB_MISSES",
            "REG_TS_MMU_STAGE1_WALKS": "TS_MMU_STAGE1_WALKS",
            "REG_TS_MMU_STAGE2_WALKS": "TS_MMU_STAGE2_WALKS",
            "REG_TS_MMU_WALK_LINES": "TS_MMU_WALK_LINES",
            "REG_TS_MMU_TRANSLATIONS": "TS_MMU_TRANSLATIONS",
            "REG_TS_MMU_STAGE1_FAULTS": "TS_MMU_STAGE1_FAULTS",
            "REG_TS_MMU_STAGE2_FAULTS": "TS_MMU_STAGE2_FAULTS",
            "REG_TS_MMU_REJECTS": "TS_MMU_REJECTS",
            "REG_TS_MMU_LAST_FAULT_INFO": "TS_MMU_LAST_FAULT_INFO",
            "REG_TS_MMU_LAST_FAULT_VA_LO": "TS_MMU_LAST_FAULT_VA_LO",
            "REG_TS_MMU_LAST_FAULT_VA_HI": "TS_MMU_LAST_FAULT_VA_HI",
            "REG_TS_MMU_LAST_FAULT_GPA_LO": "TS_MMU_LAST_FAULT_GPA_LO",
            "REG_TS_MMU_LAST_FAULT_GPA_HI": "TS_MMU_LAST_FAULT_GPA_HI",
            "REG_TS_MMU_LAST_FAULT_TAGS": "TS_MMU_LAST_FAULT_TAGS",
            "REG_TS_MMU_FAULT_CLEAR": "TS_MMU_FAULT_CLEAR",
            "REG_TS_MMU_FLUSH_COUNT": "TS_MMU_FLUSH_COUNT",
            "REG_TS_MMU_FLUSH_ASID_COUNT": "TS_MMU_FLUSH_ASID_COUNT",
            "REG_TS_MMU_END": "TS_MMU_END",
            "REG_COH_IO_BASE": "COH_IO_BASE",
            "REG_COH_IO_CAP": "COH_IO_CAP",
            "REG_COH_IO_CTL": "COH_IO_CTL",
            "REG_COH_IO_DOORBELL": "COH_IO_DOORBELL",
            "REG_COH_IO_DESC": "COH_IO_DESC",
            "REG_COH_IO_TIMEOUT": "COH_IO_TIMEOUT",
            "REG_COH_IO_FENCE_SEQ": "COH_IO_FENCE_SEQ",
            "REG_COH_IO_FENCE_ACK": "COH_IO_FENCE_ACK",
            "REG_COH_IO_STATUS": "COH_IO_STATUS",
            "REG_COH_IO_QUEUE_COUNT": "COH_IO_QUEUE_COUNT",
            "REG_COH_IO_QUEUE_SEQ": "COH_IO_QUEUE_SEQ",
            "REG_COH_IO_COMPLETED": "COH_IO_COMPLETED",
            "REG_COH_IO_INVALIDATES": "COH_IO_INVALIDATES",
            "REG_COH_IO_FLUSHES": "COH_IO_FLUSHES",
            "REG_COH_IO_FENCES": "COH_IO_FENCES",
            "REG_COH_IO_ACK_CP": "COH_IO_ACK_CP",
            "REG_COH_IO_ACK_CU": "COH_IO_ACK_CU",
            "REG_COH_IO_ACK_MCU": "COH_IO_ACK_MCU",
            "REG_COH_IO_ACK_DMA": "COH_IO_ACK_DMA",
            "REG_COH_IO_TIMEOUTS": "COH_IO_TIMEOUTS",
            "REG_COH_IO_FAULTS": "COH_IO_FAULTS",
            "REG_COH_IO_LAST_FAULT": "COH_IO_LAST_FAULT",
            "REG_COH_IO_LAST_COMPLETION": "COH_IO_LAST_COMPLETION",
            "REG_COH_IO_EPOCH": "COH_IO_EPOCH",
            "REG_COH_IO_IRQ": "COH_IO_IRQ",
            "REG_COH_IO_END": "COH_IO_END",
            "REG_DTLB_BASE": "DTLB_BASE",
            "REG_DTLB_CAP": "DTLB_CAP",
            "REG_DTLB_CTL": "DTLB_CTL",
            "REG_DTLB_DOORBELL": "DTLB_DOORBELL",
            "REG_DTLB_TAGS": "DTLB_TAGS",
            "REG_DTLB_VA_LO": "DTLB_VA_LO",
            "REG_DTLB_VA_HI": "DTLB_VA_HI",
            "REG_DTLB_RANGE": "DTLB_RANGE",
            "REG_DTLB_TIMEOUT": "DTLB_TIMEOUT",
            "REG_DTLB_STATUS": "DTLB_STATUS",
            "REG_DTLB_QUEUE_COUNT": "DTLB_QUEUE_COUNT",
            "REG_DTLB_QUEUE_TAIL": "DTLB_QUEUE_TAIL",
            "REG_DTLB_QUEUE_ACK": "DTLB_QUEUE_ACK",
            "REG_DTLB_COMPLETED": "DTLB_COMPLETED",
            "REG_DTLB_FLUSH_ALL": "DTLB_FLUSH_ALL",
            "REG_DTLB_FLUSH_ASID": "DTLB_FLUSH_ASID",
            "REG_DTLB_FLUSH_VMID": "DTLB_FLUSH_VMID",
            "REG_DTLB_FLUSH_VA": "DTLB_FLUSH_VA",
            "REG_DTLB_TIMEOUTS": "DTLB_TIMEOUTS",
            "REG_DTLB_DEFERRALS": "DTLB_DEFERRALS",
            "REG_DTLB_FAULTS": "DTLB_FAULTS",
            "REG_DTLB_LAST_FAULT": "DTLB_LAST_FAULT",
            "REG_DTLB_LAST_COMPLETION": "DTLB_LAST_COMPLETION",
            "REG_DTLB_EPOCH": "DTLB_EPOCH",
            "REG_DTLB_IRQ": "DTLB_IRQ",
            "REG_DTLB_END": "DTLB_END",
            "REG_ROP_WIDE_BASE": "ROP_WIDE_BASE",
            "REG_ROP_WIDE_CFG": "ROP_WIDE_CFG",
            "REG_ROP_WIDE_CTL": "ROP_WIDE_CTL",
            "REG_ROP_WIDE_JOBS": "ROP_WIDE_JOBS",
            "REG_ROP_WIDE_FAST_JOBS": "ROP_WIDE_FAST_JOBS",
            "REG_ROP_WIDE_PAIRS": "ROP_WIDE_PAIRS",
            "REG_ROP_WIDE_FAST_FRAGS": "ROP_WIDE_FAST_FRAGS",
            "REG_ROP_WIDE_FALLBACK_FRAGS": "ROP_WIDE_FALLBACK_FRAGS",
            "REG_ROP_WIDE_HAZARD_PAIRS": "ROP_WIDE_HAZARD_PAIRS",
            "REG_ROP_WIDE_COLLISIONS": "ROP_WIDE_COLLISIONS",
            "REG_ROP_WIDE_COLOR_SKIPS": "ROP_WIDE_COLOR_SKIPS",
            "REG_ROP_WIDE_END": "ROP_WIDE_END",
            "REG_ROP_WIDE2_BASE": "ROP_WIDE2_BASE",
            "REG_ROP_WIDE2_CFG": "ROP_WIDE2_CFG",
            "REG_ROP_WIDE2_CTL": "ROP_WIDE2_CTL",
            "REG_ROP_WIDE2_FAST_JOBS": "ROP_WIDE2_FAST_JOBS",
            "REG_ROP_WIDE2_QUADS": "ROP_WIDE2_QUADS",
            "REG_ROP_WIDE2_FAST_FRAGS": "ROP_WIDE2_FAST_FRAGS",
            "REG_ROP_WIDE2_FALLBACK_FRAGS": "ROP_WIDE2_FALLBACK_FRAGS",
            "REG_ROP_WIDE2_HAZARD_QUADS": "ROP_WIDE2_HAZARD_QUADS",
            "REG_ROP_WIDE2_COLLISIONS": "ROP_WIDE2_COLLISIONS",
            "REG_ROP_WIDE2_END": "ROP_WIDE2_END",
            "REG_ROP_WIDE3_BASE": "ROP_WIDE3_BASE",
            "REG_ROP_WIDE3_CFG": "ROP_WIDE3_CFG",
            "REG_ROP_WIDE3_CTL": "ROP_WIDE3_CTL",
            "REG_ROP_WIDE3_JOBS": "ROP_WIDE3_JOBS",
            "REG_ROP_WIDE3_FAST_JOBS": "ROP_WIDE3_FAST_JOBS",
            "REG_ROP_WIDE3_GROUPS": "ROP_WIDE3_GROUPS",
            "REG_ROP_WIDE3_FAST_FRAGS": "ROP_WIDE3_FAST_FRAGS",
            "REG_ROP_WIDE3_PASSED_FRAGS": "ROP_WIDE3_PASSED_FRAGS",
            "REG_ROP_WIDE3_FALLBACK_FRAGS": "ROP_WIDE3_FALLBACK_FRAGS",
            "REG_ROP_WIDE3_HAZARD_GROUPS": "ROP_WIDE3_HAZARD_GROUPS",
            "REG_ROP_WIDE3_COLLISIONS": "ROP_WIDE3_COLLISIONS",
            "REG_ROP_WIDE3_END": "ROP_WIDE3_END",
            "REG_TEX_MMU_BASE": "TEX_MMU_BASE",
            "REG_TEX_MMU_CAP": "TEX_MMU_CAP",
            "REG_TEX_MMU_CTL": "TEX_MMU_CTL",
            "REG_TEX_MMU_REQUESTS": "TEX_MMU_REQUESTS",
            "REG_TEX_MMU_MAPPED": "TEX_MMU_MAPPED",
            "REG_TEX_MMU_TLB_HITS": "TEX_MMU_TLB_HITS",
            "REG_TEX_MMU_WALKS": "TEX_MMU_WALKS",
            "REG_TEX_MMU_FAULTS": "TEX_MMU_FAULTS",
            "REG_TEX_MMU_REJECTS": "TEX_MMU_REJECTS",
            "REG_TEX_MMU_FLUSHES": "TEX_MMU_FLUSHES",
            "REG_TEX_MMU_LAST_FAULT_INFO": "TEX_MMU_LAST_FAULT_INFO",
            "REG_TEX_MMU_LAST_FAULT_ADDR_LO": "TEX_MMU_LAST_FAULT_ADDR_LO",
            "REG_TEX_MMU_LAST_FAULT_ADDR_HI": "TEX_MMU_LAST_FAULT_ADDR_HI",
            "REG_TEX_MMU_LAST_FAULT_TAGS": "TEX_MMU_LAST_FAULT_TAGS",
            "REG_TEX_MMU_END": "TEX_MMU_END",
            "REG_ROP_WIDE4_BASE": "ROP_WIDE4_BASE",
            "REG_ROP_WIDE4_CFG": "ROP_WIDE4_CFG",
            "REG_ROP_WIDE4_CTL": "ROP_WIDE4_CTL",
            "REG_ROP_WIDE4_JOBS": "ROP_WIDE4_JOBS",
            "REG_ROP_WIDE4_FAST_JOBS": "ROP_WIDE4_FAST_JOBS",
            "REG_ROP_WIDE4_GROUPS": "ROP_WIDE4_GROUPS",
            "REG_ROP_WIDE4_FAST_FRAGS": "ROP_WIDE4_FAST_FRAGS",
            "REG_ROP_WIDE4_PASSED_FRAGS": "ROP_WIDE4_PASSED_FRAGS",
            "REG_ROP_WIDE4_REJECTED_FRAGS": "ROP_WIDE4_REJECTED_FRAGS",
            "REG_ROP_WIDE4_FALLBACK_FRAGS": "ROP_WIDE4_FALLBACK_FRAGS",
            "REG_ROP_WIDE4_HAZARD_GROUPS": "ROP_WIDE4_HAZARD_GROUPS",
            "REG_ROP_WIDE4_COLLISIONS": "ROP_WIDE4_COLLISIONS",
            "REG_ROP_WIDE4_HIZ_SKIPS": "ROP_WIDE4_HIZ_SKIPS",
            "REG_ROP_WIDE4_END": "ROP_WIDE4_END",
            "REG_ROP_ATOM_BASE": "ROP_ATOM_BASE",
            "REG_ROP_ATOM_CFG": "ROP_ATOM_CFG",
            "REG_ROP_ATOM_CTL": "ROP_ATOM_CTL",
            "REG_ROP_ATOM_OP": "ROP_ATOM_OP",
            "REG_ROP_ATOM_JOBS": "ROP_ATOM_JOBS",
            "REG_ROP_ATOM_FAST_JOBS": "ROP_ATOM_FAST_JOBS",
            "REG_ROP_ATOM_GROUPS": "ROP_ATOM_GROUPS",
            "REG_ROP_ATOM_FAST_FRAGS": "ROP_ATOM_FAST_FRAGS",
            "REG_ROP_ATOM_SERIAL_FRAGS": "ROP_ATOM_SERIAL_FRAGS",
            "REG_ROP_ATOM_FALLBACK_JOBS": "ROP_ATOM_FALLBACK_JOBS",
            "REG_ROP_ATOM_FALLBACK_FRAGS": "ROP_ATOM_FALLBACK_FRAGS",
            "REG_ROP_ATOM_LINE_LOADS": "ROP_ATOM_LINE_LOADS",
            "REG_ROP_ATOM_LINE_HITS": "ROP_ATOM_LINE_HITS",
            "REG_ROP_ATOM_LINE_WRITES": "ROP_ATOM_LINE_WRITES",
            "REG_ROP_ATOM_HAZARD_GROUPS": "ROP_ATOM_HAZARD_GROUPS",
            "REG_ROP_ATOM_COLLISIONS": "ROP_ATOM_COLLISIONS",
            "REG_ROP_ATOM_UPDATES": "ROP_ATOM_UPDATES",
            "REG_ROP_ATOM_MASK_SKIPS": "ROP_ATOM_MASK_SKIPS",
            "REG_ROP_ATOM_CAS_OK": "ROP_ATOM_CAS_OK",
            "REG_ROP_ATOM_CAS_FAIL": "ROP_ATOM_CAS_FAIL",
            "REG_ROP_ATOM_REJECTS": "ROP_ATOM_REJECTS",
            "REG_ROP_ATOM_END": "ROP_ATOM_END",
            "REG_DMA_BASE": "DMA_BASE",
            "REG_DMA_CAP": "DMA_CAP",
            "REG_DMA_CTL": "DMA_CTL",
            "REG_DMA_CMD": "DMA_CMD",
            "REG_DMA_STATUS": "DMA_STATUS",
            "REG_DMA_IRQ_STATUS": "DMA_IRQ_STATUS",
            "REG_DMA_IRQ_MASK": "DMA_IRQ_MASK",
            "REG_DMA_IRQ_CLEAR": "DMA_IRQ_CLEAR",
            "REG_DMA_RING_BASE_LO": "DMA_RING_BASE_LO",
            "REG_DMA_RING_BASE_HI": "DMA_RING_BASE_HI",
            "REG_DMA_RING_SIZE": "DMA_RING_SIZE",
            "REG_DMA_RING_TAIL": "DMA_RING_TAIL",
            "REG_DMA_RING_HEAD": "DMA_RING_HEAD",
            "REG_DMA_DOORBELL": "DMA_DOORBELL",
            "REG_DMA_DOORBELLS": "DMA_DOORBELLS",
            "REG_DMA_REJECTS": "DMA_REJECTS",
            "REG_DMA_FENCE_SEQ_LO": "DMA_FENCE_SEQ_LO",
            "REG_DMA_FENCE_SEQ_HI": "DMA_FENCE_SEQ_HI",
            "REG_DMA_FENCE_ACK_LO": "DMA_FENCE_ACK_LO",
            "REG_DMA_FENCE_ACK_HI": "DMA_FENCE_ACK_HI",
            "REG_DMA_CQ_BASE_LO": "DMA_CQ_BASE_LO",
            "REG_DMA_CQ_BASE_HI": "DMA_CQ_BASE_HI",
            "REG_DMA_CQ_SIZE": "DMA_CQ_SIZE",
            "REG_DMA_CQ_TAIL": "DMA_CQ_TAIL",
            "REG_DMA_CQ_COUNT": "DMA_CQ_COUNT",
            "REG_DMA_CQ_SEQ": "DMA_CQ_SEQ",
            "REG_DMA_CQ_LAST_RECORD": "DMA_CQ_LAST_RECORD",
            "REG_DMA_CQ_FAULTS": "DMA_CQ_FAULTS",
            "REG_DMA_COMPLETIONS": "DMA_COMPLETIONS",
            "REG_DMA_ABORTS": "DMA_ABORTS",
            "REG_DMA_FAULT_COUNT": "DMA_FAULT_COUNT",
            "REG_DMA_LAST_FAULT": "DMA_LAST_FAULT",
            "REG_DMA_LAST_FAULT_ADDR_LO": "DMA_LAST_FAULT_ADDR_LO",
            "REG_DMA_LAST_FAULT_ADDR_HI": "DMA_LAST_FAULT_ADDR_HI",
            "REG_DMA_LAST_DESC_LO": "DMA_LAST_DESC_LO",
            "REG_DMA_LAST_DESC_HI": "DMA_LAST_DESC_HI",
            "REG_DMA_LAST_SRC_LO": "DMA_LAST_SRC_LO",
            "REG_DMA_LAST_SRC_HI": "DMA_LAST_SRC_HI",
            "REG_DMA_LAST_DST_LO": "DMA_LAST_DST_LO",
            "REG_DMA_LAST_DST_HI": "DMA_LAST_DST_HI",
            "REG_DMA_LAST_LEN": "DMA_LAST_LEN",
            "REG_DMA_LAST_BYTES": "DMA_LAST_BYTES",
            "REG_DMA_LAST_CYCLES": "DMA_LAST_CYCLES",
            "REG_DMA_LAST_OP": "DMA_LAST_OP",
            "REG_DMA_BYTES_COPIED": "DMA_BYTES_COPIED",
            "REG_DMA_BYTES_FILLED": "DMA_BYTES_FILLED",
            "REG_DMA_LINE_READS": "DMA_LINE_READS",
            "REG_DMA_LINE_WRITES": "DMA_LINE_WRITES",
            "REG_DMA_LIST_CMDS": "DMA_LIST_CMDS",
            "REG_DMA_LIST_ENTRIES": "DMA_LIST_ENTRIES",
            "REG_DMA_ACTIVE_CYCLES": "DMA_ACTIVE_CYCLES",
            "REG_DMA_OVERLAP_COMPUTE_CYCLES": "DMA_OVERLAP_COMPUTE_CYCLES",
            "REG_DMA_OVERLAP_GRAPHICS_CYCLES": "DMA_OVERLAP_GRAPHICS_CYCLES",
            "REG_DMA_END": "DMA_END",
            "REG_DMAQ_BASE": "DMAQ_BASE",
            "REG_DMAQ_CAP": "DMAQ_CAP",
            "REG_DMAQ_CTL": "DMAQ_CTL",
            "REG_DMAQ_CMD": "DMAQ_CMD",
            "REG_DMAQ_STATUS": "DMAQ_STATUS",
            "REG_DMAQ_IRQ_STATUS": "DMAQ_IRQ_STATUS",
            "REG_DMAQ_IRQ_MASK": "DMAQ_IRQ_MASK",
            "REG_DMAQ_IRQ_CLEAR": "DMAQ_IRQ_CLEAR",
            "REG_DMAQ_RING_BASE_LO": "DMAQ_RING_BASE_LO",
            "REG_DMAQ_RING_BASE_HI": "DMAQ_RING_BASE_HI",
            "REG_DMAQ_RING_SIZE": "DMAQ_RING_SIZE",
            "REG_DMAQ_RING_TAIL": "DMAQ_RING_TAIL",
            "REG_DMAQ_RING_HEAD": "DMAQ_RING_HEAD",
            "REG_DMAQ_DOORBELL": "DMAQ_DOORBELL",
            "REG_DMAQ_DOORBELLS": "DMAQ_DOORBELLS",
            "REG_DMAQ_REJECTS": "DMAQ_REJECTS",
            "REG_DMAQ_FENCE_SEQ_LO": "DMAQ_FENCE_SEQ_LO",
            "REG_DMAQ_FENCE_SEQ_HI": "DMAQ_FENCE_SEQ_HI",
            "REG_DMAQ_FENCE_ACK_LO": "DMAQ_FENCE_ACK_LO",
            "REG_DMAQ_FENCE_ACK_HI": "DMAQ_FENCE_ACK_HI",
            "REG_DMAQ_CQ_BASE_LO": "DMAQ_CQ_BASE_LO",
            "REG_DMAQ_CQ_BASE_HI": "DMAQ_CQ_BASE_HI",
            "REG_DMAQ_CQ_SIZE": "DMAQ_CQ_SIZE",
            "REG_DMAQ_CQ_TAIL": "DMAQ_CQ_TAIL",
            "REG_DMAQ_LAST_FAULT": "DMAQ_LAST_FAULT",
            "REG_DMAQ_END": "DMAQ_END",
            "REG_A2H_BASE": "A2H_BASE",
            "REG_A2H_CAP": "A2H_CAP",
            "REG_A2H_CTL": "A2H_CTL",
            "REG_A2H_STATUS": "A2H_STATUS",
            "REG_A2H_FAULTS": "A2H_FAULTS",
            "REG_A2H_LAST_FAULT": "A2H_LAST_FAULT",
            "REG_A2H_FAULT_ADDR_LO": "A2H_FAULT_ADDR_LO",
            "REG_A2H_FAULT_ADDR_HI": "A2H_FAULT_ADDR_HI",
            "REG_A2H_FAULT_DATA": "A2H_FAULT_DATA",
            "REG_A2H_Q_SEL": "A2H_Q_SEL",
            "REG_A2H_Q_BASE_LO": "A2H_Q_BASE_LO",
            "REG_A2H_Q_SIZE": "A2H_Q_SIZE",
            "REG_A2H_Q_OWNER": "A2H_Q_OWNER",
            "REG_A2H_Q_ATTR": "A2H_Q_ATTR",
            "REG_A2H_Q_ARM": "A2H_Q_ARM",
            "REG_A2H_Q_STATE": "A2H_Q_STATE",
            "REG_A2H_DB_RING": "A2H_DB_RING",
            "REG_A2H_DB_ACCEPTED": "A2H_DB_ACCEPTED",
            "REG_A2H_MSI_ADDR_LO": "A2H_MSI_ADDR_LO",
            "REG_A2H_MSI_ADDR_HI": "A2H_MSI_ADDR_HI",
            "REG_A2H_MSI_DATA": "A2H_MSI_DATA",
            "REG_A2H_MSI_MASK": "A2H_MSI_MASK",
            "REG_A2H_MSI_PENDING": "A2H_MSI_PENDING",
            "REG_A2H_MSI_ACK": "A2H_MSI_ACK",
            "REG_A2H_MSI_DELIVERED": "A2H_MSI_DELIVERED",
            "REG_A2H_END": "A2H_END",
            "REG_A2H_MV_BASE": "A2H_MV_BASE",
            "REG_A2H_MV_CAP": "A2H_MV_CAP",
            "REG_A2H_MV_CTL": "A2H_MV_CTL",
            "REG_A2H_MV_STATUS": "A2H_MV_STATUS",
            "REG_A2H_MV_FAULTS": "A2H_MV_FAULTS",
            "REG_A2H_MV_LAST_FAULT": "A2H_MV_LAST_FAULT",
            "REG_A2H_MV_FAULT_ADDR_LO": "A2H_MV_FAULT_ADDR_LO",
            "REG_A2H_MV_FAULT_ADDR_HI": "A2H_MV_FAULT_ADDR_HI",
            "REG_A2H_MV_FAULT_DATA": "A2H_MV_FAULT_DATA",
            "REG_A2H_MV_VEC_SEL": "A2H_MV_VEC_SEL",
            "REG_A2H_MV_VEC_ADDR_LO": "A2H_MV_VEC_ADDR_LO",
            "REG_A2H_MV_VEC_ADDR_HI": "A2H_MV_VEC_ADDR_HI",
            "REG_A2H_MV_VEC_DATA": "A2H_MV_VEC_DATA",
            "REG_A2H_MV_VEC_ENABLE": "A2H_MV_VEC_ENABLE",
            "REG_A2H_MV_VEC_MASK": "A2H_MV_VEC_MASK",
            "REG_A2H_MV_VEC_PENDING": "A2H_MV_VEC_PENDING",
            "REG_A2H_MV_VEC_ACK": "A2H_MV_VEC_ACK",
            "REG_A2H_MV_VEC_DELIVERED": "A2H_MV_VEC_DELIVERED",
            "REG_A2H_MV_VEC_STATE": "A2H_MV_VEC_STATE",
            "REG_A2H_MV_SRC_ROUTE": "A2H_MV_SRC_ROUTE",
            "REG_A2H_MV_SRC_MASK": "A2H_MV_SRC_MASK",
            "REG_A2H_MV_DELIVERED_TOTAL": "A2H_MV_DELIVERED_TOTAL",
            "REG_A2H_MV_LAST_VEC": "A2H_MV_LAST_VEC",
            "REG_A2H_MV_LAST_SOURCE": "A2H_MV_LAST_SOURCE",
            "REG_A2H_MV_RESERVED": "A2H_MV_RESERVED",
            "REG_A2H_MV_END": "A2H_MV_END",
            "REG_A5D2_BASE": "A5D2_BASE",
            "REG_A5D2_CAP": "A5D2_CAP",
            "REG_A5D2_CTL": "A5D2_CTL",
            "REG_A5D2_STATUS": "A5D2_STATUS",
            "REG_A5D2_REJECTS": "A5D2_REJECTS",
            "REG_A5D2_FAULT": "A5D2_FAULT",
            "REG_A5D2_LAST_REJECT": "A5D2_LAST_REJECT",
            "REG_A5D2_PARKS": "A5D2_PARKS",
            "REG_A5D2_PARKED_CYCLES": "A5D2_PARKED_CYCLES",
            "REG_A5D2_GFX_FIXED_CYCLES": "A5D2_GFX_FIXED_CYCLES",
            "REG_A5D2_OVERLAP_CYCLES": "A5D2_OVERLAP_CYCLES",
            "REG_A5D2_BOTH_BUSY_CYCLES": "A5D2_BOTH_BUSY_CYCLES",
            "REG_A5D2_BRAID_RETIRED": "A5D2_BRAID_RETIRED",
            "REG_A5D2_HAZARD_COUNT": "A5D2_HAZARD_COUNT",
            "REG_A5D2_HAZARD_LINE_LO": "A5D2_HAZARD_LINE_LO",
            "REG_A5D2_HAZARD_LINE_HI": "A5D2_HAZARD_LINE_HI",
            "REG_A5D2_LAST_PARK_CTX": "A5D2_LAST_PARK_CTX",
            "REG_A5D2_LAST_PARK_OPCODE": "A5D2_LAST_PARK_OPCODE",
            "REG_A5D2_END": "A5D2_END",
            "REG_L2X_BASE": "L2X_BASE",
            "REG_L2X_CAP": "L2X_CAP",
            "REG_L2X_CTL": "L2X_CTL",
            "REG_L2X_STATUS": "L2X_STATUS",
            "REG_L2X_FAULTS": "L2X_FAULTS",
            "REG_L2X_LAST": "L2X_LAST",
            "REG_L2X_LINE_BYTES": "L2X_LINE_BYTES",
            "REG_L2X_LINE_SECTORS": "L2X_LINE_SECTORS",
            "REG_L2X_LINE_BEATS": "L2X_LINE_BEATS",
            "REG_L2X_SETS": "L2X_SETS",
            "REG_L2X_L2_BUSY_CYCLES": "L2X_L2_BUSY_CYCLES",
            "REG_L2X_SIDEBAND_REQS": "L2X_SIDEBAND_REQS",
            "REG_L2X_SIDEBAND_REJECTS": "L2X_SIDEBAND_REJECTS",
            "REG_L2X_COMP_ENTRIES": "L2X_COMP_ENTRIES",
            "REG_L2X_COMP_OCCUPANCY": "L2X_COMP_OCCUPANCY",
            "REG_L2X_COMP_PEAK": "L2X_COMP_PEAK",
            "REG_L2X_COMP_WRITES": "L2X_COMP_WRITES",
            "REG_L2X_COMP_AVOID_WRITES": "L2X_COMP_AVOID_WRITES",
            "REG_L2X_COMP_AVOID_WRITE_BYTES": "L2X_COMP_AVOID_WRITE_BYTES",
            "REG_L2X_COMP_READ_HITS": "L2X_COMP_READ_HITS",
            "REG_L2X_COMP_AVOID_READS": "L2X_COMP_AVOID_READS",
            "REG_L2X_COMP_AVOID_READ_BYTES": "L2X_COMP_AVOID_READ_BYTES",
            "REG_L2X_COMP_EXPANSIONS": "L2X_COMP_EXPANSIONS",
            "REG_L2X_COMP_DRAINS": "L2X_COMP_DRAINS",
            "REG_L2X_COMP_BACKING_REQS": "L2X_COMP_BACKING_REQS",
            "REG_L2X_END": "L2X_END",
            "REG_MEMHINT_BASE": "MEMHINT_BASE",
            "REG_MEMHINT_CAP": "MEMHINT_CAP",
            "REG_MEMHINT_CTL": "MEMHINT_CTL",
            "REG_MEMHINT_STATUS": "MEMHINT_STATUS",
            "REG_MEMHINT_FAULTS": "MEMHINT_FAULTS",
            "REG_MEMHINT_LAST": "MEMHINT_LAST",
            "REG_MEMHINT_CP_READ_REQS": "MEMHINT_CP_READ_REQS",
            "REG_MEMHINT_CP_WRITE_REQS": "MEMHINT_CP_WRITE_REQS",
            "REG_MEMHINT_DMA_READ_REQS": "MEMHINT_DMA_READ_REQS",
            "REG_MEMHINT_DMA_WRITE_REQS": "MEMHINT_DMA_WRITE_REQS",
            "REG_MEMHINT_END": "MEMHINT_END",
            "REG_ATSPRI_BASE": "ATSPRI_BASE",
            "REG_ATSPRI_CAP": "ATSPRI_CAP",
            "REG_ATSPRI_CTL": "ATSPRI_CTL",
            "REG_ATSPRI_DOORBELL": "ATSPRI_DOORBELL",
            "REG_ATSPRI_DESC": "ATSPRI_DESC",
            "REG_ATSPRI_VA_LO": "ATSPRI_VA_LO",
            "REG_ATSPRI_VA_HI": "ATSPRI_VA_HI",
            "REG_ATSPRI_RANGE_TIMEOUT": "ATSPRI_RANGE_TIMEOUT",
            "REG_ATSPRI_STATUS": "ATSPRI_STATUS",
            "REG_ATSPRI_QUEUE": "ATSPRI_QUEUE",
            "REG_ATSPRI_COMPLETED": "ATSPRI_COMPLETED",
            "REG_ATSPRI_COUNTERS": "ATSPRI_COUNTERS",
            "REG_ATSPRI_EVENTS": "ATSPRI_EVENTS",
            "REG_ATSPRI_LAST_COMPLETION": "ATSPRI_LAST_COMPLETION",
            "REG_ATSPRI_LAST_FAULT": "ATSPRI_LAST_FAULT",
            "REG_ATSPRI_IRQ": "ATSPRI_IRQ",
            "REG_ATSPRI_END": "ATSPRI_END",
            "REG_VAIOMMU_BASE": "VAIOMMU_BASE",
            "REG_VAIOMMU_CAP": "VAIOMMU_CAP",
            "REG_VAIOMMU_CTL": "VAIOMMU_CTL",
            "REG_VAIOMMU_CMD": "VAIOMMU_CMD",
            "REG_VAIOMMU_DESC": "VAIOMMU_DESC",
            "REG_VAIOMMU_VA_LO": "VAIOMMU_VA_LO",
            "REG_VAIOMMU_VA_HI": "VAIOMMU_VA_HI",
            "REG_VAIOMMU_SATP1_LO": "VAIOMMU_SATP1_LO",
            "REG_VAIOMMU_SATP1_HI": "VAIOMMU_SATP1_HI",
            "REG_VAIOMMU_SATP2_LO": "VAIOMMU_SATP2_LO",
            "REG_VAIOMMU_SATP2_HI": "VAIOMMU_SATP2_HI",
            "REG_VAIOMMU_CFG": "VAIOMMU_CFG",
            "REG_VAIOMMU_RANGE": "VAIOMMU_RANGE",
            "REG_VAIOMMU_STATUS": "VAIOMMU_STATUS",
            "REG_VAIOMMU_RESULT_LO": "VAIOMMU_RESULT_LO",
            "REG_VAIOMMU_GPA_LO": "VAIOMMU_GPA_LO",
            "REG_VAIOMMU_DIAG": "VAIOMMU_DIAG",
            "REG_VAIOMMU_END": "VAIOMMU_END",
            "REG_L0I_SHARED_BASE": "L0I_SHARED_BASE",
            "REG_L0I_SHARED_CTL": "L0I_SHARED_CTL",
            "REG_L0I_SHARED_CAPACITY": "L0I_SHARED_CAPACITY",
            "REG_L0I_SHARED_SETS": "L0I_SHARED_SETS",
            "REG_L0I_SHARED_WAYS": "L0I_SHARED_WAYS",
            "REG_L0I_SHARED_MSHRS": "L0I_SHARED_MSHRS",
            "REG_L0I_SHARED_REQS": "L0I_SHARED_REQS",
            "REG_L0I_SHARED_HITS": "L0I_SHARED_HITS",
            "REG_L0I_SHARED_MISSES": "L0I_SHARED_MISSES",
            "REG_L0I_SHARED_MERGES": "L0I_SHARED_MERGES",
            "REG_L0I_SHARED_MSHR_FULL": "L0I_SHARED_MSHR_FULL",
            "REG_L0I_SHARED_FILLS": "L0I_SHARED_FILLS",
            "REG_L0I_SHARED_EVICTIONS": "L0I_SHARED_EVICTIONS",
            "REG_L0I_SHARED_DOWN_REQS": "L0I_SHARED_DOWN_REQS",
            "REG_L0I_SHARED_DOWN_BYTES": "L0I_SHARED_DOWN_BYTES",
            "REG_L0I_SHARED_INVALIDATIONS": "L0I_SHARED_INVALIDATIONS",
            "REG_L0I_SHARED_LINE_INVALIDATIONS": "L0I_SHARED_LINE_INVALIDATIONS",
            "REG_L0I_SHARED_HOST_INVALIDATIONS": "L0I_SHARED_HOST_INVALIDATIONS",
            "REG_L0I_SHARED_WRITE_INVALIDATIONS": "L0I_SHARED_WRITE_INVALIDATIONS",
            "REG_L0I_SHARED_INVALIDATED_LINES": "L0I_SHARED_INVALIDATED_LINES",
            "REG_L0I_SHARED_FILL_POISONED": "L0I_SHARED_FILL_POISONED",
            "REG_L0I_SHARED_HIT_UNDER_MISS": "L0I_SHARED_HIT_UNDER_MISS",
            "REG_L0I_SHARED_RESP_STALL_CYCLES": "L0I_SHARED_RESP_STALL_CYCLES",
            "REG_L0I_SHARED_DOWN_STALL_CYCLES": "L0I_SHARED_DOWN_STALL_CYCLES",
            "REG_L0I_SHARED_ARB_STALL_CYCLES": "L0I_SHARED_ARB_STALL_CYCLES",
            "REG_L0I_SHARED_END": "L0I_SHARED_END",
        }
        for sim_name, host_name in mapping.items():
            match = re.search(
                rf"static constexpr uint16_t {sim_name} = (0x[0-9a-fA-F]+);", sim
            )
            self.assertIsNotNone(match, sim_name)
            self.assertEqual(
                int(match.group(1), 16), self.regs[host_name],
                f"{sim_name} does not match HostRegs.{host_name}",
            )


    def test_coh_io_window_disjoint(self):
        # G4.4.4a opt-in coherent I/O coordinator window occupies
        # 0x25a0..0x25ff (24 32-bit registers), disjoint from A2h
        # (ends 0x2540) and the shared L0T window (starts 0x2600).
        win = set(self.window("COH_IO_BASE", "COH_IO_END"))
        self.assertEqual(len(win), 0x60)
        self.assertEqual(self.regs["COH_IO_BASE"], 0x25A0)
        self.assertEqual(self.regs["COH_IO_CAP"], 0x25A0)
        self.assertEqual(self.regs["COH_IO_CTL"], 0x25A4)
        self.assertEqual(self.regs["COH_IO_DOORBELL"], 0x25A8)
        self.assertEqual(self.regs["COH_IO_DESC"], 0x25AC)
        self.assertEqual(self.regs["COH_IO_TIMEOUT"], 0x25B0)
        self.assertEqual(self.regs["COH_IO_FENCE_SEQ"], 0x25B4)
        self.assertEqual(self.regs["COH_IO_FENCE_ACK"], 0x25B8)
        self.assertEqual(self.regs["COH_IO_STATUS"], 0x25BC)
        self.assertEqual(self.regs["COH_IO_QUEUE_COUNT"], 0x25C0)
        self.assertEqual(self.regs["COH_IO_QUEUE_SEQ"], 0x25C4)
        self.assertEqual(self.regs["COH_IO_COMPLETED"], 0x25C8)
        self.assertEqual(self.regs["COH_IO_INVALIDATES"], 0x25CC)
        self.assertEqual(self.regs["COH_IO_FLUSHES"], 0x25D0)
        self.assertEqual(self.regs["COH_IO_FENCES"], 0x25D4)
        self.assertEqual(self.regs["COH_IO_ACK_CP"], 0x25D8)
        self.assertEqual(self.regs["COH_IO_ACK_CU"], 0x25DC)
        self.assertEqual(self.regs["COH_IO_ACK_MCU"], 0x25E0)
        self.assertEqual(self.regs["COH_IO_ACK_DMA"], 0x25E4)
        self.assertEqual(self.regs["COH_IO_TIMEOUTS"], 0x25E8)
        self.assertEqual(self.regs["COH_IO_FAULTS"], 0x25EC)
        self.assertEqual(self.regs["COH_IO_LAST_FAULT"], 0x25F0)
        self.assertEqual(self.regs["COH_IO_LAST_COMPLETION"], 0x25F4)
        self.assertEqual(self.regs["COH_IO_EPOCH"], 0x25F8)
        self.assertEqual(self.regs["COH_IO_IRQ"], 0x25FC)
        self.assertEqual(self.regs["COH_IO_END"], 0x2600)
        self.assertEqual(self.regs["COH_IO_CAP_VALUE"], 0x010F04FF)
        self.assertTrue(all(0x25A0 <= a < 0x2600 for a in win))
        blocks = {
            "DTLB": set(self.window("DTLB_BASE", "DTLB_END")),
            "L0T": set(self.window("L0T_SHARED_BASE", "L0T_SHARED_END")),
            "A2H": set(self.window("A2H_BASE", "A2H_END")),
            "A2H_MV": set(self.window("A2H_MV_BASE", "A2H_MV_END")),
            "DMA": set(self.window("DMA_BASE", "DMA_END")),
            "L2X": set(self.window("L2X_BASE", "L2X_END")),
            "SCALAR": set(self.window("SCALAR_BASE", "SCALAR_END")),
        }
        for name, block in blocks.items():
            self.assertFalse(win & block, f"COH_IO overlaps {name}")
        for name, addr in self.regs.items():
            if name.startswith("COH_IO_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps COH_IO window")
        # The simulator constant mirror and capability value must match.
        sim = read(SIM_MAIN)
        self.assertIn("static constexpr uint32_t REG_COH_IO_CAP_VALUE = 0x010f04ff;",
                      sim)
        self.assertEqual(self.regs["COH_IO_END"], self.regs["L0T_SHARED_BASE"])

    def test_dtlb_window_disjoint(self):
        # G4.4 continuation remote/device-TLB invalidation protocol window
        # (0x2100..0x215f), directly after the RF window.
        dtlb = set(self.window("DTLB_BASE", "DTLB_END"))
        self.assertEqual(len(dtlb), 0x60)  # 24 32-bit registers
        self.assertEqual(self.regs["DTLB_BASE"], 0x2100)
        self.assertEqual(self.regs["DTLB_CAP"], 0x2100)
        self.assertEqual(self.regs["DTLB_CTL"], 0x2104)
        self.assertEqual(self.regs["DTLB_DOORBELL"], 0x2108)
        self.assertEqual(self.regs["DTLB_TAGS"], 0x210c)
        self.assertEqual(self.regs["DTLB_VA_LO"], 0x2110)
        self.assertEqual(self.regs["DTLB_VA_HI"], 0x2114)
        self.assertEqual(self.regs["DTLB_RANGE"], 0x2118)
        self.assertEqual(self.regs["DTLB_TIMEOUT"], 0x211c)
        self.assertEqual(self.regs["DTLB_STATUS"], 0x2120)
        self.assertEqual(self.regs["DTLB_QUEUE_COUNT"], 0x2124)
        self.assertEqual(self.regs["DTLB_QUEUE_TAIL"], 0x2128)
        self.assertEqual(self.regs["DTLB_QUEUE_ACK"], 0x212c)
        self.assertEqual(self.regs["DTLB_COMPLETED"], 0x2130)
        self.assertEqual(self.regs["DTLB_FLUSH_ALL"], 0x2134)
        self.assertEqual(self.regs["DTLB_FLUSH_ASID"], 0x2138)
        self.assertEqual(self.regs["DTLB_FLUSH_VMID"], 0x213c)
        self.assertEqual(self.regs["DTLB_FLUSH_VA"], 0x2140)
        self.assertEqual(self.regs["DTLB_TIMEOUTS"], 0x2144)
        self.assertEqual(self.regs["DTLB_DEFERRALS"], 0x2148)
        self.assertEqual(self.regs["DTLB_FAULTS"], 0x214c)
        self.assertEqual(self.regs["DTLB_LAST_FAULT"], 0x2150)
        self.assertEqual(self.regs["DTLB_LAST_COMPLETION"], 0x2154)
        self.assertEqual(self.regs["DTLB_EPOCH"], 0x2158)
        self.assertEqual(self.regs["DTLB_IRQ"], 0x215c)
        self.assertEqual(self.regs["DTLB_END"], 0x2160)
        self.assertEqual(self.regs["DTLB_CAP_VALUE"], 0x0140043F)
        rf = set(self.window("RF_BASE", "RF_END"))
        ts = set(self.window("TS_MMU_BASE", "TS_MMU_END"))
        for name, rng in (("RF", rf), ("TS_MMU", ts)):
            self.assertFalse(dtlb & rng, f"DTLB window overlaps {name}")
        for name, addr in self.regs.items():
            if name.startswith("DTLB_") or name.endswith("_VALUE") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, dtlb, f"{name} overlaps the DTLB window")
        self.assertTrue(all(0x2100 <= a < 0x2160 for a in dtlb))
        self.assertEqual(self.regs["RF_END"], 0x20d8)
        self.assertEqual(self.regs["DTLB_BASE"], 0x2100)

    def test_rf_window_disjoint(self):
        rf = set(self.window("RF_BASE", "RF_END"))
        self.assertEqual(len(rf), 0x38)  # 14 32-bit registers
        self.assertEqual(self.regs["RF_BASE"], 0x20A0)
        self.assertEqual(self.regs["RF_CFG"], 0x20A0)
        self.assertEqual(self.regs["RF_CTL"], 0x20A4)
        self.assertEqual(self.regs["RF_LAST_INFO"], 0x20D4)
        self.assertEqual(self.regs["RF_END"], 0x20D8)
        self.assertTrue(all(0x20a0 <= a < 0x2100 for a in rf))
        sector = set(self.window("SECTOR_BASE", "SECTOR_END"))
        copy_win = set(self.window("COPY_BASE", "COPY_END"))
        gfx_vm = set(self.window("GFX_VM_BASE", "GFX_VM_END"))
        self.assertFalse(rf & sector, "RF window overlaps SECTOR")
        self.assertFalse(rf & copy_win, "RF window overlaps COPY/FILL")
        self.assertFalse(rf & gfx_vm, "RF window overlaps GFX_VM")
        for name, addr in self.regs.items():
            if name.startswith("RF_") or name in ("RF_BASE", "RF_END"):
                continue
            self.assertNotIn(addr, rf, f"{name} overlaps the RF window")
        # RF_CFG fields are documented: banks [3:0], entries [7:4], enable bit8;
        # A3.4b extends bits 9/10 (gpr64/wave64) inside the same window with no
        # new MMIO address or ABI change.
        self.assertEqual(self.regs["RF_BASE"], 0x20A0)
        top = read(ROOT / "hw/src/main/scala/aurora/AuroraTop.scala")
        self.assertIn("c.rfWave64.B", top)
        self.assertIn("(c.gprs > 32).B", top)

    def test_a5d2_window_disjoint(self):
        # A5d.2 opt-in overlap window occupies only the disjoint reservation
        # 0x2360..0x23bf, after DMA and before the planned ASTC2 window.
        a5d2 = set(self.window("A5D2_BASE", "A5D2_END"))
        self.assertEqual(len(a5d2), 0x60)
        self.assertEqual(self.regs["A5D2_BASE"], 0x2360)
        self.assertEqual(self.regs["A5D2_CAP"], 0x2360)
        self.assertEqual(self.regs["A5D2_CTL"], 0x2364)
        self.assertEqual(self.regs["A5D2_STATUS"], 0x2368)
        self.assertEqual(self.regs["A5D2_HAZARD_LINE_HI"], 0x2398)
        self.assertEqual(self.regs["A5D2_LAST_PARK_OPCODE"], 0x23A0)
        self.assertEqual(self.regs["A5D2_END"], 0x23C0)
        self.assertTrue(all(0x2360 <= a < 0x23c0 for a in a5d2))
        self.assertEqual(self.regs["DMA_END"], 0x22d0)
        for name, lo, hi in (("DMA", 0x22d0, 0x2300),
                             ("RPSUB", 0x22d0, 0x2300),
                             ("robustdesc", 0x2300, 0x2360),
                             ("ASTC2 planned", 0x23c0, 0x2420),
                             ("L2-128B planned", 0x2420, 0x2480),
                             ("A3.2 planned", 0x2480, 0x24e0),
                             ("A2h planned", 0x24e0, 0x2540)):
            self.assertFalse(a5d2 & set(range(lo, hi)),
                             f"A5d.2 window overlaps {name}")
        for name, addr in self.regs.items():
            if name.startswith("A5D2_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, a5d2, f"{name} overlaps the A5d.2 window")


    def test_scalar_export_window_disjoint(self):
        # A3.2 scalar/uniform datapath + export bus window uses the assigned
        # disjoint 0x2480..0x24dc reservation (24 32-bit registers).
        win = set(self.window("SCALAR_BASE", "SCALAR_END"))
        self.assertEqual(len(win), 0x60)
        self.assertEqual(self.regs["SCALAR_BASE"], 0x2480)
        self.assertEqual(self.regs["SCALAR_CAP"], 0x2480)
        self.assertEqual(self.regs["SCALAR_CTL"], 0x2488)
        self.assertEqual(self.regs["SCALAR_STATUS"], 0x248c)
        self.assertEqual(self.regs["SCALAR_INSTS"], 0x24b0)
        self.assertEqual(self.regs["SCALAR_REC_SEL"], 0x24d0)
        self.assertEqual(self.regs["SCALAR_REC_META"], 0x24d4)
        self.assertEqual(self.regs["SCALAR_REC_VALUE"], 0x24d8)
        self.assertEqual(self.regs["SCALAR_POP"], 0x24dc)
        self.assertEqual(self.regs["SCALAR_END"], 0x24e0)
        self.assertTrue(all(0x2480 <= a < 0x24e0 for a in win))
        # Reserved neighbors stay free for planned A2h (0x24e0..0x253f).
        self.assertFalse(win & set(range(0x24e0, 0x2540)))
        for name, addr in self.regs.items():
            if name.startswith("SCALAR_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps the SCALAR window")


    def test_rop_wide3_window_disjoint(self):
        # G6.5j.3 bounded wide early-Z pairing window in the assigned free
        # reservation 0x2660..0x26bf (11 32-bit registers, end 0x2688).
        win = set(self.window("ROP_WIDE3_BASE", "ROP_WIDE3_END"))
        self.assertEqual(len(win), 0x28)
        self.assertEqual(self.regs["ROP_WIDE3_BASE"], 0x2660)
        self.assertEqual(self.regs["ROP_WIDE3_CFG"], 0x2660)
        self.assertEqual(self.regs["ROP_WIDE3_CTL"], 0x2664)
        self.assertEqual(self.regs["ROP_WIDE3_JOBS"], 0x2668)
        self.assertEqual(self.regs["ROP_WIDE3_FAST_JOBS"], 0x266c)
        self.assertEqual(self.regs["ROP_WIDE3_GROUPS"], 0x2670)
        self.assertEqual(self.regs["ROP_WIDE3_FAST_FRAGS"], 0x2674)
        self.assertEqual(self.regs["ROP_WIDE3_PASSED_FRAGS"], 0x2678)
        self.assertEqual(self.regs["ROP_WIDE3_FALLBACK_FRAGS"], 0x267c)
        self.assertEqual(self.regs["ROP_WIDE3_HAZARD_GROUPS"], 0x2680)
        self.assertEqual(self.regs["ROP_WIDE3_COLLISIONS"], 0x2684)
        self.assertEqual(self.regs["ROP_WIDE3_END"], 0x2688)
        self.assertTrue(all(0x2660 <= a < 0x26c0 for a in win))
        for name, addr in self.regs.items():
            if name.startswith("ROP_WIDE3_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win,
                             f"{name} overlaps ROP_WIDE3 window")
        self.assertFalse(win & set(self.window("ROP_WIDE_BASE",
                                               "ROP_WIDE_END")))
        self.assertFalse(win & set(self.window("ROP_WIDE2_BASE",
                                               "ROP_WIDE2_END")))

    def test_rop_wide4_window_disjoint(self):
        # G6.5j.4a bounded wide 4x MSAA early-Z/Hi-Z grouping window in the
        # assigned free reservation 0x2720..0x277f (12 32-bit registers, end
        # 0x2750), immediately after A2H_MV_END and before G74_BASE.
        win = set(self.window("ROP_WIDE4_BASE", "ROP_WIDE4_END"))
        self.assertEqual(len(win), 0x30)
        self.assertEqual(self.regs["ROP_WIDE4_BASE"], 0x2720)
        self.assertEqual(self.regs["ROP_WIDE4_CFG"], 0x2720)
        self.assertEqual(self.regs["ROP_WIDE4_CTL"], 0x2724)
        self.assertEqual(self.regs["ROP_WIDE4_JOBS"], 0x2728)
        self.assertEqual(self.regs["ROP_WIDE4_FAST_JOBS"], 0x272c)
        self.assertEqual(self.regs["ROP_WIDE4_GROUPS"], 0x2730)
        self.assertEqual(self.regs["ROP_WIDE4_FAST_FRAGS"], 0x2734)
        self.assertEqual(self.regs["ROP_WIDE4_PASSED_FRAGS"], 0x2738)
        self.assertEqual(self.regs["ROP_WIDE4_REJECTED_FRAGS"], 0x273c)
        self.assertEqual(self.regs["ROP_WIDE4_FALLBACK_FRAGS"], 0x2740)
        self.assertEqual(self.regs["ROP_WIDE4_HAZARD_GROUPS"], 0x2744)
        self.assertEqual(self.regs["ROP_WIDE4_COLLISIONS"], 0x2748)
        self.assertEqual(self.regs["ROP_WIDE4_HIZ_SKIPS"], 0x274c)
        self.assertEqual(self.regs["ROP_WIDE4_END"], 0x2750)
        self.assertTrue(all(0x2720 <= a < 0x2780 for a in win))
        for name, addr in self.regs.items():
            if name.startswith("ROP_WIDE4_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win,
                             f"{name} overlaps ROP_WIDE4 window")
        self.assertFalse(win & set(self.window("ROP_WIDE_BASE",
                                               "ROP_WIDE_END")))
        self.assertFalse(win & set(self.window("ROP_WIDE2_BASE",
                                               "ROP_WIDE2_END")))
        self.assertFalse(win & set(self.window("ROP_WIDE3_BASE",
                                               "ROP_WIDE3_END")))
        self.assertFalse(win & set(range(0x2780, 0x27e0)))

    def test_rop_atom_window_disjoint(self):
        # G6.5j.4b opt-in bounded per-fragment atomic colour RMW window in the
        # assigned disjoint reservation 0x2540..0x259f (20 32-bit registers,
        # 0x2540..0x258c, END 0x2590; leaves 0x2590..0x25a0 free).
        win = set(self.window("ROP_ATOM_BASE", "ROP_ATOM_END"))
        self.assertEqual(len(win), 0x50)
        self.assertEqual(self.regs["ROP_ATOM_BASE"], 0x2540)
        self.assertEqual(self.regs["ROP_ATOM_CFG"], 0x2540)
        self.assertEqual(self.regs["ROP_ATOM_CTL"], 0x2544)
        self.assertEqual(self.regs["ROP_ATOM_OP"], 0x2548)
        self.assertEqual(self.regs["ROP_ATOM_JOBS"], 0x254c)
        self.assertEqual(self.regs["ROP_ATOM_FAST_JOBS"], 0x2550)
        self.assertEqual(self.regs["ROP_ATOM_GROUPS"], 0x2554)
        self.assertEqual(self.regs["ROP_ATOM_FAST_FRAGS"], 0x2558)
        self.assertEqual(self.regs["ROP_ATOM_SERIAL_FRAGS"], 0x255c)
        self.assertEqual(self.regs["ROP_ATOM_FALLBACK_JOBS"], 0x2560)
        self.assertEqual(self.regs["ROP_ATOM_FALLBACK_FRAGS"], 0x2564)
        self.assertEqual(self.regs["ROP_ATOM_LINE_LOADS"], 0x2568)
        self.assertEqual(self.regs["ROP_ATOM_LINE_HITS"], 0x256c)
        self.assertEqual(self.regs["ROP_ATOM_LINE_WRITES"], 0x2570)
        self.assertEqual(self.regs["ROP_ATOM_HAZARD_GROUPS"], 0x2574)
        self.assertEqual(self.regs["ROP_ATOM_COLLISIONS"], 0x2578)
        self.assertEqual(self.regs["ROP_ATOM_UPDATES"], 0x257c)
        self.assertEqual(self.regs["ROP_ATOM_MASK_SKIPS"], 0x2580)
        self.assertEqual(self.regs["ROP_ATOM_CAS_OK"], 0x2584)
        self.assertEqual(self.regs["ROP_ATOM_CAS_FAIL"], 0x2588)
        self.assertEqual(self.regs["ROP_ATOM_REJECTS"], 0x258c)
        self.assertEqual(self.regs["ROP_ATOM_END"], 0x2590)
        self.assertTrue(all(0x2540 <= a < 0x2590 for a in win))
        for name, addr in self.regs.items():
            if name.startswith("ROP_ATOM_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win,
                             f"{name} overlaps ROP_ATOM window")
        self.assertFalse(win & set(self.window("A2H_BASE", "A2H_END")))
        self.assertFalse(win & set(self.window("A2H_MV_BASE", "A2H_MV_END")))
        self.assertFalse(win & set(self.window("ROP_WIDE_BASE",
                                               "ROP_WIDE_END")))
        self.assertFalse(win & set(self.window("ROP_WIDE2_BASE",
                                               "ROP_WIDE2_END")))
        self.assertFalse(win & set(self.window("ROP_WIDE3_BASE",
                                               "ROP_WIDE3_END")))
        self.assertFalse(win & set(self.window("ROP_WIDE4_BASE",
                                               "ROP_WIDE4_END")))
        self.assertFalse(win & set(range(0x25A0, 0x2600)))

    def test_l2x_window_disjoint(self):
        # G4.2g.2 opt-in 128 B L2 / compressed backing / per-request sideband
        # window at the assigned disjoint reservation 0x2420..0x247f.
        win = set(self.window("L2X_BASE", "L2X_END"))
        self.assertEqual(len(win), 0x60)  # 24 32-bit registers
        self.assertEqual(self.regs["L2X_BASE"], 0x2420)
        self.assertEqual(self.regs["L2X_CAP"], 0x2420)
        self.assertEqual(self.regs["L2X_COMP_BACKING_REQS"], 0x247c)
        self.assertEqual(self.regs["L2X_END"], 0x2480)
        self.assertTrue(all(0x2420 <= a < 0x2480 for a in win))
        blocks = {
            "DMA": set(self.window("DMA_BASE", "DMA_END")),
            "L2 policy": set(self.window("L2_POLICY_BASE", "L2_POLICY_END")),
            "L2 scrub": set(self.window("L2_SCRUB_BASE", "L2_SCRUB_END")),
            "MEMCTL": set(self.window("MEMCTL_BASE", "MEMCTL_END")),
            "TS_MMU": set(self.window("TS_MMU_BASE", "TS_MMU_END")),
        }
        for name, block in blocks.items():
            self.assertFalse(win & block, f"L2X overlaps {name}")
        for name, addr in self.regs.items():
            if name.startswith("L2X_"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps the L2X window")
        # A5d owns 0x2200..0x22cf (beside 0x2300..0x235f robustdesc and
        # 0x2360..0x23bf A5d.2); 0x2420 must stay disjoint from all peers.
        self.assertGreaterEqual(self.regs["L2X_BASE"], 0x2420)
        self.assertLessEqual(self.regs["L2X_END"], 0x2480)

    def test_g74_service_window_disjoint(self):
        # G7.4 service-split ownership/access-control and isolated evidence
        # window occupies the assigned disjoint reservation 0x2780..0x27df
        # (24 32-bit registers: 4 shared + 10 PM + 10 SEC).
        win = set(self.window("G74_BASE", "G74_END"))
        self.assertEqual(len(win), 0x60)
        self.assertEqual(self.regs["G74_BASE"], 0x2780)
        self.assertEqual(self.regs["G74_CAP"], 0x2780)
        self.assertEqual(self.regs["G74_STATUS"], 0x2784)
        self.assertEqual(self.regs["G74_PM_STATE"], 0x2790)
        self.assertEqual(self.regs["G74_PM_COUNTERS"], 0x2794)
        self.assertEqual(self.regs["G74_PM_DOMAIN_STATE"], 0x27AC)
        self.assertEqual(self.regs["G74_SEC_STATE"], 0x27B8)
        self.assertEqual(self.regs["G74_SEC_COUNTERS"], 0x27BC)
        self.assertEqual(self.regs["G74_SEC_DOMAIN_STATE"], 0x27D4)
        self.assertEqual(self.regs["G74_SEC_RESERVED"], 0x27DC)
        self.assertEqual(self.regs["G74_END"], 0x27E0)
        self.assertEqual(self.regs["G74_CAP_VALUE"], 0x0008A201)
        self.assertTrue(all(0x2780 <= a < 0x27E0 for a in win))
        for name, value in self.regs.items():
            if name.startswith("G74_") or name.endswith("_END"):
                continue
            self.assertNotIn(value, win,
                             f"{name} overlaps the G74 service window")
        for lo, hi, owner in (
            (0x2540, 0x2590, "ROP_ATOM"),
            (0x2590, 0x2600, "post-A2H free tail"),
            (0x2600, 0x2780, "pre-G74 free tail"),
            (0x27E0, 0x2800, "post-G74 free tail"),
        ):
            self.assertFalse(win & set(range(lo, hi)),
                             f"G74 window overlaps {owner}")
        # Header host offsets agree with Host.scala.
        hdr = read(ROOT / "sw/gpu-fw/gpu_mcu.h")
        hdr_g74 = {
            name: int(value, 16)
            for name, value in re.findall(
                r"#define\s+(MCU_HOST_G74_\w+)\s+(0x[0-9a-fA-F]+)u", hdr
            )
        }
        self.assertTrue(hdr_g74)
        for name, value in hdr_g74.items():
            key = name.replace("MCU_HOST_", "", 1)
            self.assertIn(key, self.regs, f"{key} missing from Host.scala")
            self.assertEqual(self.regs[key], value, f"{key} offset mismatch")
        self.assertEqual(int(re.search(
            r"#define\s+MCU_G74_CAP_VALUE\s+(0x[0-9a-fA-F]+)u", hdr
        ).group(1), 16), self.regs["G74_CAP_VALUE"])

    def test_memhint_window_disjoint(self):
        # G4.2g.3 opt-in request cache-policy hint emission window sits in
        # the assigned disjoint free reservation 0x28a0..0x28ff.
        win = set(self.window("MEMHINT_BASE", "MEMHINT_END"))
        self.assertEqual(len(win), 0x24)  # nine 32-bit registers
        self.assertEqual(self.regs["MEMHINT_BASE"], 0x28A0)
        self.assertEqual(self.regs["MEMHINT_CAP"], 0x28A0)
        self.assertEqual(self.regs["MEMHINT_CTL"], 0x28A4)
        self.assertEqual(self.regs["MEMHINT_STATUS"], 0x28A8)
        self.assertEqual(self.regs["MEMHINT_DMA_WRITE_REQS"], 0x28C0)
        self.assertEqual(self.regs["MEMHINT_END"], 0x28C4)
        self.assertTrue(all(0x28A0 <= a < 0x2900 for a in win))
        for name, addr in self.regs.items():
            if name.startswith("MEMHINT_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps the MEMHINT window")
        self.assertFalse(win & set(self.window("L2X_BASE", "L2X_END")),
                         "MEMHINT window overlaps L2X")
        self.assertFalse(win & set(self.window("A2H_BASE", "A2H_END")),
                         "MEMHINT window overlaps A2H")
        self.assertFalse(win & set(self.window("SCALAR_BASE", "SCALAR_END")),
                         "MEMHINT window overlaps SCALAR")

    def test_atspri_window_disjoint(self):
        # G4.4.4c opt-in bounded ATS/PRI page-request/invalidation service
        # occupies only the assigned free reservation 0x28c4..0x28ff (15
        # 32-bit registers; end sentinel 0x2900).
        win = set(self.window("ATSPRI_BASE", "ATSPRI_END"))
        self.assertEqual(len(win), 0x3C)
        self.assertEqual(self.regs["ATSPRI_BASE"], 0x28C4)
        self.assertEqual(self.regs["ATSPRI_CAP"], 0x28C4)
        self.assertEqual(self.regs["ATSPRI_CTL"], 0x28C8)
        self.assertEqual(self.regs["ATSPRI_DOORBELL"], 0x28CC)
        self.assertEqual(self.regs["ATSPRI_DESC"], 0x28D0)
        self.assertEqual(self.regs["ATSPRI_VA_LO"], 0x28D4)
        self.assertEqual(self.regs["ATSPRI_VA_HI"], 0x28D8)
        self.assertEqual(self.regs["ATSPRI_RANGE_TIMEOUT"], 0x28DC)
        self.assertEqual(self.regs["ATSPRI_STATUS"], 0x28E0)
        self.assertEqual(self.regs["ATSPRI_QUEUE"], 0x28E4)
        self.assertEqual(self.regs["ATSPRI_COMPLETED"], 0x28E8)
        self.assertEqual(self.regs["ATSPRI_COUNTERS"], 0x28EC)
        self.assertEqual(self.regs["ATSPRI_EVENTS"], 0x28F0)
        self.assertEqual(self.regs["ATSPRI_LAST_COMPLETION"], 0x28F4)
        self.assertEqual(self.regs["ATSPRI_LAST_FAULT"], 0x28F8)
        self.assertEqual(self.regs["ATSPRI_IRQ"], 0x28FC)
        self.assertEqual(self.regs["ATSPRI_END"], 0x2900)
        self.assertEqual(self.regs["ATSPRI_CAP_VALUE"], 0x014004FF)
        self.assertTrue(all(0x28C4 <= a < 0x2900 for a in win))
        self.assertEqual(self.regs["MEMHINT_END"], self.regs["ATSPRI_BASE"])
        blocks = {
            "MEMHINT": set(self.window("MEMHINT_BASE", "MEMHINT_END")),
            "L0I": set(self.window("L0I_SHARED_BASE", "L0I_SHARED_END")),
            "DTLB": set(self.window("DTLB_BASE", "DTLB_END")),
            "COH_IO": set(self.window("COH_IO_BASE", "COH_IO_END")),
        }
        for name, block in blocks.items():
            self.assertFalse(win & block, f"ATSPRI overlaps {name}")
        for name, addr in self.regs.items():
            if name.startswith("ATSPRI_") or name.endswith("_VALUE") or \
                    name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps ATSPRI window")
        sim = read(SIM_MAIN)
        self.assertIn(
            "static constexpr uint32_t REG_ATSPRI_CAP_VALUE = 0x014004ff;",
            sim)

    def test_fabric_window_disjoint(self):
        # S5.x memfabric combined evidence/control window occupies the assigned
        # disjoint free reservation 0x2ac0..0x2aff (16 words, end 0x2b00).
        win = set(self.window("FABRIC_BASE", "FABRIC_END"))
        self.assertEqual(len(win), 0x40)
        self.assertEqual(self.regs["FABRIC_BASE"], 0x2AC0)
        self.assertEqual(self.regs["FABRIC_CAP"], 0x2AC0)
        self.assertEqual(self.regs["FABRIC_COMP_ADDR"], 0x2AFC)
        self.assertEqual(self.regs["FABRIC_END"], 0x2B00)
        self.assertEqual(self.regs["FABRIC_CAP_VALUE"], 0x0000011F)
        peers = {
            "L2X": set(self.window("L2X_BASE", "L2X_END")),
            "MEMCTL": set(self.window("MEMCTL_BASE", "MEMCTL_END")),
            "MEMHINT": set(self.window("MEMHINT_BASE", "MEMHINT_END")),
            "COH_IO": set(self.window("COH_IO_BASE", "COH_IO_END")),
            "ATSPRI": set(self.window("ATSPRI_BASE", "ATSPRI_END")),
            "SCALAR": set(self.window("SCALAR_BASE", "SCALAR_END")),
        }
        for name, w in peers.items():
            self.assertFalse(win & w, f"FABRIC overlaps {name}")
        for name, addr in self.regs.items():
            if name.startswith("FABRIC") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps FABRIC window")

    def test_l0t_shared_window_disjoint(self):
        # G6.6q.3 opt-in shared read-only L0 texture-cache window occupies the
        # assigned free reservation 0x2600..0x265f (24 32-bit registers).
        win = set(self.window("L0T_SHARED_BASE", "L0T_SHARED_END"))
        self.assertEqual(len(win), 0x60)
        self.assertEqual(self.regs["L0T_SHARED_BASE"], 0x2600)
        self.assertEqual(self.regs["L0T_SHARED_CTL"], 0x2600)
        self.assertEqual(self.regs["L0T_SHARED_CAPACITY"], 0x2604)
        self.assertEqual(self.regs["L0T_SHARED_L1_STALL_CYCLES"], 0x2658)
        self.assertEqual(self.regs["L0T_SHARED_ARB_STALL_CYCLES"], 0x265c)
        self.assertEqual(self.regs["L0T_SHARED_END"], 0x2660)
        self.assertTrue(all(0x2600 <= a < 0x2660 for a in win))
        blocks = {
            "TMU slice": set(self.window("TMU_SLICE_BASE", "TMU_SLICE_END")),
            "shared L1T": set(self.window("L1T_SHARED_BASE",
                                          "L1T_SHARED_END")),
            "L1T ports": set(self.window("L1T_SHARED_PORT_BASE",
                                         "L1T_SHARED_PORT_END")),
            "L2X": set(self.window("L2X_BASE", "L2X_END")),
            "SCALAR": set(self.window("SCALAR_BASE", "SCALAR_END")),
            "A2H": set(self.window("A2H_BASE", "A2H_END")),
            "DMA": set(self.window("DMA_BASE", "DMA_END")),
            "A5D2": set(self.window("A5D2_BASE", "A5D2_END")),
        }
        for name, block in blocks.items():
            self.assertFalse(win & block, f"L0T window overlaps {name}")
        for name, addr in self.regs.items():
            if name.startswith("L0T_SHARED") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps the L0T window")
        self.assertGreaterEqual(self.regs["L0T_SHARED_BASE"], 0x2600)
        self.assertLessEqual(self.regs["L0T_SHARED_END"], 0x2660)

    def test_l0i_shared_window_disjoint(self):
        # G6.6q.4a opt-in shared read-only L0 instruction-cache window occupies
        # the assigned free reservation 0x2840..0x289f (24 32-bit registers).
        win = set(self.window("L0I_SHARED_BASE", "L0I_SHARED_END"))
        self.assertEqual(len(win), 0x60)
        self.assertEqual(self.regs["L0I_SHARED_BASE"], 0x2840)
        self.assertEqual(self.regs["L0I_SHARED_CTL"], 0x2840)
        self.assertEqual(self.regs["L0I_SHARED_CAPACITY"], 0x2844)
        self.assertEqual(self.regs["L0I_SHARED_SETS"], 0x2848)
        self.assertEqual(self.regs["L0I_SHARED_WAYS"], 0x284c)
        self.assertEqual(self.regs["L0I_SHARED_MSHRS"], 0x2850)
        self.assertEqual(self.regs["L0I_SHARED_DOWN_REQS"], 0x2870)
        self.assertEqual(self.regs["L0I_SHARED_DOWN_STALL_CYCLES"], 0x2898)
        self.assertEqual(self.regs["L0I_SHARED_ARB_STALL_CYCLES"], 0x289c)
        self.assertEqual(self.regs["L0I_SHARED_END"], 0x28a0)
        self.assertTrue(all(0x2840 <= a < 0x28a0 for a in win))
        self.assertEqual(self.regs["DMAQ_END"], self.regs["L0I_SHARED_BASE"])
        self.assertEqual(self.regs["L0I_SHARED_END"], self.regs["MEMHINT_BASE"])
        blocks = {
            "DMAQ": set(self.window("DMAQ_BASE", "DMAQ_END")),
            "MEMHINT": set(self.window("MEMHINT_BASE", "MEMHINT_END")),
            "L0T": set(self.window("L0T_SHARED_BASE", "L0T_SHARED_END")),
            "L1T": set(self.window("L1T_SHARED_BASE", "L1T_SHARED_END")),
            "L2X": set(self.window("L2X_BASE", "L2X_END")),
            "SCALAR": set(self.window("SCALAR_BASE", "SCALAR_END")),
        }
        for name, block in blocks.items():
            self.assertFalse(win & block, f"L0I window overlaps {name}")
        for name, addr in self.regs.items():
            if name.startswith("L0I_SHARED") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps the L0I window")

    def test_l0i_shared_hierarchy_uses_existing_control_bits(self):
        # G6.6q.4c reuses the existing L0I_SHARED_CTL word (no new MMIO
        # window): bit2 adds private-L1I-only invalidation and CTL read bit8
        # reports the hierarchy profile, while default/flat behavior stays.
        host = read(HOST_SCALA)
        top = read(ROOT / "hw/src/main/scala/aurora/AuroraTop.scala")
        cu = read(ROOT / "hw/src/main/scala/aurora/ComputeUnit.scala")
        cfg = read(ROOT / "hw/src/main/scala/aurora/Config.scala")
        self.assertIn("private-L1I hierarchy profile, bit2", host)
        self.assertIn("sharedL0iCtlL1", top)
        self.assertIn("c.sharedL0iHier.B && io.host.wdata(2)", top)
        self.assertIn("c.sharedL0iHier.B, c.numCU.U(4.W)", top)
        self.assertIn("sharedL0iL1InvalidateGlobal", cu)
        self.assertIn("L1ISharedL0IAdapter", cu)
        self.assertIn("sharedL0iHier: Boolean = false", cfg)
        self.assertIn("sharedL0iHier requires sharedL0i=true", cfg)
        # No extra register was added to the L0I window.
        l0i_names = [n for n in self.regs if n.startswith("L0I_SHARED")]
        self.assertEqual(len(l0i_names), 26)


    def test_tex_mmu_window_disjoint(self):
        # G6.6q.4b opt-in MMU-translated texture-address window occupies the
        # assigned disjoint 0x268c..0x26bf reservation (13 words, end 0x26c0).
        win = set(self.window("TEX_MMU_BASE", "TEX_MMU_END"))
        self.assertEqual(len(win), 0x34)
        self.assertEqual(self.regs["TEX_MMU_BASE"], 0x268C)
        self.assertEqual(self.regs["TEX_MMU_CAP"], 0x268C)
        self.assertEqual(self.regs["TEX_MMU_CTL"], 0x2690)
        self.assertEqual(self.regs["TEX_MMU_REQUESTS"], 0x2694)
        self.assertEqual(self.regs["TEX_MMU_MAPPED"], 0x2698)
        self.assertEqual(self.regs["TEX_MMU_TLB_HITS"], 0x269C)
        self.assertEqual(self.regs["TEX_MMU_WALKS"], 0x26A0)
        self.assertEqual(self.regs["TEX_MMU_FAULTS"], 0x26A4)
        self.assertEqual(self.regs["TEX_MMU_REJECTS"], 0x26A8)
        self.assertEqual(self.regs["TEX_MMU_FLUSHES"], 0x26AC)
        self.assertEqual(self.regs["TEX_MMU_LAST_FAULT_INFO"], 0x26B0)
        self.assertEqual(self.regs["TEX_MMU_LAST_FAULT_ADDR_LO"], 0x26B4)
        self.assertEqual(self.regs["TEX_MMU_LAST_FAULT_ADDR_HI"], 0x26B8)
        self.assertEqual(self.regs["TEX_MMU_LAST_FAULT_TAGS"], 0x26BC)
        self.assertEqual(self.regs["TEX_MMU_END"], 0x26C0)
        self.assertEqual(self.regs["TEX_MMU_CAP_VALUE"], 0x1C27191F)
        self.assertTrue(all(0x268C <= a < 0x26C0 for a in win))
        self.assertEqual(self.regs["ROP_WIDE3_END"], 0x2688)
        self.assertEqual(self.regs["A2H_MV_BASE"], 0x26C0)
        for name, addr in self.regs.items():
            if name.startswith("TEX_MMU_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps TEX_MMU window")
        for name, lo, hi in (
            ("ROP_WIDE3", 0x2660, 0x2688),
            ("A2H_MV", 0x26C0, 0x2720),
            ("COH_IO", 0x25A0, 0x2600),
            ("L0T_SHARED", 0x2600, 0x2660),
        ):
            self.assertFalse(win & set(range(lo, hi)),
                             f"TEX_MMU window overlaps {name}")


    def test_vaiommu_window_disjoint(self):
        # G4.4.4d opt-in 48-bit/four-level VA, hardware A/D, nested two-stage
        # and scanout translation window uses the free disjoint reservation
        # 0x2a80..0x2abf (16 words, end 0x2ac0).
        win = set(self.window("VAIOMMU_BASE", "VAIOMMU_END"))
        self.assertEqual(len(win), 0x40)
        self.assertEqual(self.regs["VAIOMMU_BASE"], 0x2A80)
        self.assertEqual(self.regs["VAIOMMU_CAP"], 0x2A80)
        self.assertEqual(self.regs["VAIOMMU_DIAG"], 0x2ABC)
        self.assertEqual(self.regs["VAIOMMU_END"], 0x2AC0)
        self.assertEqual(self.regs["VAIOMMU_CAP_VALUE"], 0x014040FF)
        for name, addr in self.regs.items():
            if name.startswith("VAIOMMU_") or name.endswith("_END") or                     name.endswith("_VALUE"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps VAIOMMU window")
        for name, block in {
            "ATSPRI": set(self.window("ATSPRI_BASE", "ATSPRI_END")),
            "TS_MMU": set(self.window("TS_MMU_BASE", "TS_MMU_END")),
            "DTLB": set(self.window("DTLB_BASE", "DTLB_END")),
            "SH_MMU": set(self.window("SH_MMU_BASE", "SH_MMU_END")),
        }.items():
            self.assertFalse(win & block, f"VAIOMMU overlaps {name}")

    def test_l1_line128_reuses_existing_windows(self):
        # G4.2g.4 opt-in 128 B L1D line mode reports geometry/evidence through
        # the existing L1_V2 and SECTOR windows and allocates no new MMIO
        # (the free 0x2940..0x297f tail stays unused/reserved).
        self.assertEqual(self.regs["L1_LINE_BYTES"], 0x1598)
        self.assertEqual(self.regs["L1_SECTOR_BYTES"], 0x1594)
        self.assertEqual(self.regs["L1_SETS"], 0x1588)
        self.assertEqual(self.regs["SECTOR_CFG"], 0x1D40)
        used = set(self.regs.values())
        self.assertFalse(
            [a for a in used if 0x2940 <= a < 0x2980],
            "L1 line128 must not allocate new MMIO in 0x2940..0x297f")


    def test_rop_full_window_disjoint(self):
        # Batch 13 G6 full-width ROP breadth window occupies the assigned
        # disjoint 0x2a00..0x2a3f free range (16 words, end 0x2a40).
        win = set(self.window("ROP_FULL_BASE", "ROP_FULL_END"))
        self.assertEqual(len(win), 0x40)
        self.assertEqual(self.regs["ROP_FULL_BASE"], 0x2A00)
        self.assertEqual(self.regs["ROP_FULL_CFG"], 0x2A00)
        self.assertEqual(self.regs["ROP_FULL_CTL"], 0x2A04)
        self.assertEqual(self.regs["ROP_FULL_BLEND0"], 0x2A08)
        self.assertEqual(self.regs["ROP_FULL_BLEND3"], 0x2A14)
        self.assertEqual(self.regs["ROP_FULL_CONST"], 0x2A18)
        self.assertEqual(self.regs["ROP_FULL_PARTIAL"], 0x2A1C)
        self.assertEqual(self.regs["ROP_FULL_RESOLVE"], 0x2A20)
        self.assertEqual(self.regs["ROP_FULL_JOBS"], 0x2A24)
        self.assertEqual(self.regs["ROP_FULL_REJECTS"], 0x2A3C)
        self.assertEqual(self.regs["ROP_FULL_END"], 0x2A40)
        self.assertTrue(all(0x2A00 <= a < 0x2A40 for a in win))
        self.assertEqual(self.regs["ROP_FULL_BASE"], 0x2A00)
        self.assertFalse(
            [n for n, a in self.regs.items()
             if not n.startswith("ROP_FULL") and not n.endswith("_END")
             and a in win], "another register overlaps ROP_FULL")
        self.assertEqual(self.regs["ROP_FULL_END"], 0x2A40)
        self.assertGreaterEqual(self.regs["ROP_FULL_BASE"], 0x2A00)
        self.assertLessEqual(self.regs["ROP_FULL_END"], 0x2A40)
    def test_rop_blend_window_disjoint(self):
        # Default-profile extended blend/logic/dual-source window occupies the
        # disjoint 0x2900..0x291f reservation (8 words, end 0x2920).
        win = set(self.window("ROP_BLEND_BASE", "ROP_BLEND_END"))
        self.assertEqual(len(win), 0x20)
        self.assertEqual(self.regs["ROP_BLEND_BASE"], 0x2900)
        self.assertEqual(self.regs["ROP_BLEND_CFG"], 0x2900)
        self.assertEqual(self.regs["ROP_BLEND_CTL"], 0x2904)
        self.assertEqual(self.regs["ROP_BLEND_CONST0"], 0x2908)
        self.assertEqual(self.regs["ROP_BLEND_CONST1"], 0x290C)
        self.assertEqual(self.regs["ROP_BLEND0"], 0x2910)
        self.assertEqual(self.regs["ROP_BLEND3"], 0x291C)
        self.assertEqual(self.regs["ROP_BLEND_END"], 0x2920)
        self.assertTrue(all(0x2900 <= a < 0x2920 for a in win))
        for name, addr in self.regs.items():
            if name.startswith("ROP_BLEND") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps ROP_BLEND window")
        blocks = {
            "ATSPRI": set(self.window("ATSPRI_BASE", "ATSPRI_END")),
            "ROP_FULL": set(self.window("ROP_FULL_BASE", "ROP_FULL_END")),
            "CQ": set(self.window("CQ_BASE", "CQ_END")),
            "L0I": set(self.window("L0I_SHARED_BASE", "L0I_SHARED_END")),
        }
        for name, block in blocks.items():
            self.assertFalse(win & block, f"ROP_BLEND overlaps {name}")
        # The L1 line128 free tail at 0x2940..0x297f stays unallocated.
        self.assertFalse([a for a in self.regs.values()
                          if 0x2940 <= a < 0x2980])
        top = read(ROOT / "hw/src/main/scala/aurora/AuroraTop.scala")
        self.assertIn("HostRegs.ROP_BLEND_CTL", top)
        self.assertIn("HostRegs.ROP_BLEND3", top)

    def test_cq_multiring_window_disjoint(self):
        # G7.4b scatter-gather multi-ring CQ writer/DMA in the assigned free
        # reservation 0x2b40..0x2b7f (16 32-bit registers).
        win = set(self.window("CQ_BASE", "CQ_END"))
        self.assertEqual(len(win), 0x40)
        self.assertEqual(self.regs["CQ_BASE"], 0x2B40)
        self.assertEqual(self.regs["CQ_CAP"], 0x2B40)
        self.assertEqual(self.regs["CQ_SG_CTL"], 0x2B7C)
        self.assertEqual(self.regs["CQ_END"], 0x2B80)
        self.assertEqual(self.regs["CQ_CAP_VALUE"], 0x00108401)
        self.assertTrue(all(0x2B40 <= a < 0x2B80 for a in win))
        for name, addr in self.regs.items():
            if name.startswith("CQ_") or name.endswith("_END"):
                continue
            self.assertNotIn(addr, win, f"{name} overlaps CQ window")
        # Respect the assigned neighbour reservations/tails.
        for lo, hi, owner in (
            (0x2900, 0x2B40, "free pre-CQ tail"),
            (0x2B80, 0x2C00, "free post-CQ tail"),
        ):
            self.assertFalse(win & set(range(lo, hi)),
                             f"CQ window overlaps {owner}")
        top = read(ROOT / "hw/src/main/scala/aurora/AuroraTop.scala")
        self.assertIn("HostRegs.CQ_BASE", top)
        self.assertIn("HostRegs.CQ_END", top)


if __name__ == "__main__":
    unittest.main()
