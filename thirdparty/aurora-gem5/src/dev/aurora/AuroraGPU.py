# -*- mode:python -*-
# Copyright (c) 2026 Aurora GPU contributors
# SPDX-License-Identifier: Apache-2.0
"""gem5 SimObject: Aurora GPU compute device.

The device is a DmaDevice on the SoC: the BAR0 ABI is exposed as a plain
MMIO aperture (no PCIe), and kernel code,
descriptor data and result buffers are fetched from/written to guest memory
through a DMA port.  Execution is a tick-driven, cycle-approximate model of
the AISA SIMT core: each workgroup is scheduled onto a CU and retired with a
modeled duration derived from instruction counts and warp scheduling, while
all memory accesses go through gem5's memory system.
"""

from m5.objects.Device import DmaDevice
from m5.params import *
from m5.proxy import *


class AuroraGPU(DmaDevice):
    type = "AuroraGPU"
    cxx_header = "dev/aurora/aurora_gpu.hh"
    cxx_class = "gem5::AuroraGPU"

    pio_addr = Param.Addr("Aurora MMIO aperture base (SoC physical address)")
    pio_size = Param.Addr(0x1000, "Aurora MMIO aperture size in bytes")
    platform = Param.Platform(Parent.any, "Platform for PLIC interrupts")
    interrupt_id = Param.Int(
        11, "PLIC source id used for the completion/fence interrupt"
    )

    num_cus = Param.Unsigned(1, "Number of compute units")
    warps_per_cu = Param.Unsigned(4, "Warp slots per compute unit")
    lanes = Param.Unsigned(32, "Lanes per warp (AISA v1 requires 32)")
    smem_bytes = Param.Unsigned(32 * 1024, "Shared memory per workgroup")
    const_bytes = Param.Unsigned(64 * 1024, "Constant bank window size")
    gpu_cycle = Param.Latency("1ns", "GPU model cycle period")
    pio_delay = Param.Latency("10ns", "MMIO register access latency")
    issue_cost = Param.Unsigned(1, "Modeled cycles per warp instruction")
    mem_cost = Param.Unsigned(24, "Modeled extra cycles per global memory op")
    smem_cost = Param.Unsigned(8, "Modeled extra cycles per shared memory op")
    fp_cost = Param.Unsigned(4, "Modeled extra cycles per FP op")
    branch_cost = Param.Unsigned(6, "Modeled extra cycles per control op")
    barrier_cost = Param.Unsigned(20, "Modeled cost of BAR.SYNC")
    max_steps = Param.Unsigned(
        50000000, "AISA watchdog: maximum warp instructions per launch"
    )
    max_blocks = Param.Unsigned(
        65535, "Maximum workgroups per launch (ABI limit)"
    )
    max_threads_per_block = Param.Unsigned(
        128, "Maximum threads per workgroup (ABI limit)"
    )
    trace_launches = Param.Bool(False, "Print one line per launch to stderr")

    # ------------------------------------------------------------ timing model
    # Selector (docs/10-gem5.md §5):
    #   functional  legacy L0 model: semantics plus the fixed adders above.
    #   analytical  structural issue/class/memory model with defaults.
    #   calibrated  same model with the RTL-calibrated parameters below.
    timing_mode = Param.String(
        "functional", "functional | analytical | calibrated | queued"
    )
    timing_inst_cost = Param.Unsigned(
        2, "Kernel cycles per warp instruction (issue + execute)"
    )
    timing_mma_cost = Param.Unsigned(16, "Extra cycles per MMA instruction")
    timing_barrier_cost = Param.Unsigned(20, "Extra cycles per BAR.SYNC")
    timing_global_miss = Param.Unsigned(
        7, "Global-memory line miss cost; 0 uses the gem5 DMA latency"
    )
    timing_global_hit = Param.Unsigned(0, "Global-memory L1 hit cost")
    timing_global_mem = Param.Unsigned(
        47, "Fixed cost per global-memory instruction"
    )
    timing_global_word = Param.Unsigned(
        0, "Cost per 32-bit lane word of global traffic"
    )
    timing_global_word_milli = Param.Unsigned(
        0, "Global lane word cost in thousandths of a cycle"
    )
    timing_wide_store_word = Param.Unsigned(
        0, "Cost per 32-bit lane word of a 128-bit global store"
    )
    timing_wide_store_word_milli = Param.Unsigned(
        8630, "128-bit store word cost in thousandths of a cycle"
    )
    timing_shared_line = Param.Unsigned(
        0, "Cost per unique 64-byte shared-memory line"
    )
    timing_shared_word = Param.Unsigned(
        0, "Cost per 32-bit lane word of shared-memory traffic"
    )
    timing_shared_word_milli = Param.Unsigned(
        2520, "Shared-memory lane word cost in thousandths of a cycle"
    )
    timing_launch_overhead = Param.Unsigned(
        0, "Fixed per-kernel launch overhead in GPU cycles"
    )
    timing_issue_slot_cost = Param.Unsigned(
        1, "Issue slots consumed per warp instruction"
    )
    timing_l1_lines = Param.Unsigned(
        256, "Per-CU direct-mapped L1 tag lines (0 disables hits)"
    )
    timing_l1_line_bytes = Param.Unsigned(64, "L1 line size in bytes")
    timing_l1_write_allocate = Param.Bool(
        False, "Model write-allocate in the L1 tag model"
    )
    timing_fetch_cost = Param.Unsigned(
        0, "Calibrated: cost per warp-instruction L1I fetch (hit latency)"
    )
    timing_ic_miss_cost = Param.Unsigned(
        0, "Calibrated: extra cost per L1I line miss"
    )
    timing_i_lines = Param.Unsigned(
        128, "Per-CU direct-mapped L1I lines (0 disables the tag model)"
    )
    timing_i_line_bytes = Param.Unsigned(64, "L1I line size in bytes")
    timing_ctrl_cost = Param.Unsigned(
        0, "Calibrated: extra cost per control-flow warp instruction"
    )
    timing_global_atomic = Param.Unsigned(
        0, "Calibrated: extra cost per uncached global atomic instruction"
    )
    timing_global_request_model = Param.Bool(
        False, "Count RTL-style L1 requests instead of one charge per line"
    )
    timing_global_store = Param.Unsigned(
        0, "Calibrated: extra cost per global store request"
    )
    timing_shared_bank_milli = Param.Unsigned(
        0, "Calibrated: bank-conflict cost per conflict cycle (milli-cycles)"
    )
    timing_shared_banks = Param.Unsigned(
        32, "Shared-memory banks used by the warp bank probe"
    )

    # ------------------------------------------------- V3 queued hierarchy
    timing_l1_hit_latency = Param.Unsigned(
        4, "Queued model: L1 data hit latency in GPU cycles"
    )
    timing_l2_hit_latency = Param.Unsigned(
        12, "Queued model: L2 hit latency in GPU cycles"
    )
    timing_l2_lines = Param.Unsigned(
        1024, "Queued model: shared L2 tag lines (0 disables L2 hits)"
    )
    timing_l2_assoc = Param.Unsigned(4, "Queued model: L2 set associativity")
    timing_l2_line_bytes = Param.Unsigned(64, "Queued model: L2 line size")
    timing_l2_write_allocate = Param.Bool(
        True, "Queued model: allocate an L2 line on a store miss"
    )
    timing_l1_mshrs = Param.Unsigned(
        8, "Queued model: outstanding L1 line fills (MSHR entries)"
    )
    timing_l2_mshrs = Param.Unsigned(
        4, "Queued model: outstanding L2 misses (MSHR entries)"
    )
    timing_queue_depth = Param.Unsigned(
        16, "Queued model: per-CU request queue depth"
    )
    timing_dram_latency = Param.Unsigned(
        60, "Queued model: DRAM access latency in GPU cycles"
    )
    timing_dram_bandwidth = Param.Unsigned(
        32, "Queued model: DRAM streaming bandwidth in bytes per GPU cycle"
    )
    timing_dram_concurrency = Param.Unsigned(
        4, "Queued model: independent DRAM requests in flight"
    )
