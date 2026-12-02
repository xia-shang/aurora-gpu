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
