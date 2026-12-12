#!/usr/bin/env python3
# Copyright (c) 2026 Aurora GPU contributors
# SPDX-License-Identifier: Apache-2.0
"""Aurora GPU full-system gem5 configuration.

A minimal RISC-V bare-metal platform (HiFive CLINT/PLIC/UART from gem5's
library) with the AuroraGPU SimObject on the I/O bus and a DMA port on the
system bus.

Example::

    build/RISCV/gem5.opt --outdir=build/gem5/out \\
        thirdparty/aurora-gem5/configs/aurora_fs.py \\
        --firmware build/gem5/aurora_firmware.elf

The firmware drives BAR0 and exits through the gem5 m5_exit pseudo
instruction; the process exit code is the firmware's test status.
"""

import argparse
import json
import os
import sys

import m5
from m5.objects import (
    AddrRange,
    Bridge,
    HiFive,
    Cache,
    IOXBar,
    PMAChecker,
    RiscvBareMetal,
    RiscvRTC,
    RiscvSemihosting,
    RiscvSystem,
    Root,
    SimpleMemory,
    SrcClockDomain,
    SystemXBar,
    VoltageDomain,
)
from m5.objects.RiscvCPU import RiscvAtomicSimpleCPU, RiscvTimingSimpleCPU
from m5.util.convert import toMemorySize


class AuroraL1Cache(Cache):
    """Small classic L1 cache for the bare-metal platform."""

    size = "32KiB"
    assoc = 4
    tag_latency = 1
    data_latency = 1
    response_latency = 1
    mshrs = 16
    tgts_per_mshr = 20
    writeback_clean = False

try:
    from m5.objects.AuroraGPU import AuroraGPU
except ImportError:
    sys.stderr.write(
        "error: m5.objects.AuroraGPU is missing.  Build gem5 with the Aurora\n"
        "       extras directory, e.g.:\n"
        "         scons build/RISCV/gem5.opt \\\n"
        "             EXTRAS=$(pwd)/thirdparty/aurora-gem5/src -j$(nproc)\n"
    )
    raise

BAR0_BASE = 0x10040000
BAR0_SIZE = 0x1000
M5OPS_BASE = 0x10010000
M5OPS_SIZE = 0x10000
AISA_SCRATCH_BASE = 0x00001000
AISA_SCRATCH_SIZE = 0x0001f000
AISA_CODE_BASE = 0x00040000
AISA_CODE_SIZE = 0x00040000

parser = argparse.ArgumentParser(description="Aurora GPU gem5 full-system run")
parser.add_argument("--firmware", required=True,
                    help="bare-metal RISC-V ELF to run")
parser.add_argument("--cpu", choices=["atomic", "timing"], default="timing",
                    help="RISC-V CPU model (default: timing)")
parser.add_argument("--caches", action=argparse.BooleanOptionalAction,
                    default=True, help="attach L1 I/D caches")
parser.add_argument("--mem-size", default="16MiB",
                    help="physical memory size at address 0")
parser.add_argument("--max-ticks", type=int, default=0,
                    help="optional simulation tick limit")
parser.add_argument("--stats", action="store_true",
                    help="dump gem5 statistics into the --outdir")
parser.add_argument("--gpu-cus", type=int, default=4)
parser.add_argument("--gpu-warps", type=int, default=4)
parser.add_argument("--gpu-cycle", default="1ns")
parser.add_argument("--gpu-mem-cost", type=int, default=24)
parser.add_argument("--gpu-smem-cost", type=int, default=8)
parser.add_argument("--gpu-fp-cost", type=int, default=4)
parser.add_argument("--gpu-timing",
                    choices=["functional", "analytical", "calibrated",
                             "queued"],
                    default="functional",
                    help="GPU timing model (default: functional)")
parser.add_argument("--gpu-inst-cost", type=int, default=None,
                    help="calibrated: cycles per warp instruction")
parser.add_argument("--gpu-global-miss", type=int, default=None,
                    help="calibrated: global line miss cost (0 = gem5 DMA)")
parser.add_argument("--gpu-global-hit", type=int, default=None,
                    help="calibrated: global L1 hit cost")
parser.add_argument("--gpu-global-mem", type=int, default=None,
                    help="calibrated: fixed cost per global memory instruction")
parser.add_argument("--gpu-global-word-milli", type=int, default=None,
                    help="calibrated: global lane word cost (milli-cycles)")
parser.add_argument("--gpu-global-word", type=int, default=None,
                    help="calibrated: cost per global lane word")
parser.add_argument("--gpu-wide-store-word", type=int, default=None,
                    help="calibrated: cost per word of a 128-bit store")
parser.add_argument("--gpu-wide-store-word-milli", type=int, default=None,
                    help="calibrated: 128-bit store word cost (milli-cycles)")
parser.add_argument("--gpu-shared-line", type=int, default=None,
                    help="calibrated: cost per shared-memory line")
parser.add_argument("--gpu-shared-word-milli", type=int, default=None,
                    help="calibrated: shared lane word cost (milli-cycles)")
parser.add_argument("--gpu-mma-cost", type=int, default=None,
                    help="calibrated: extra cost per MMA instruction")
parser.add_argument("--gpu-l1-lines", type=int, default=None,
                    help="calibrated: L1 tag lines (0 disables hits)")
parser.add_argument("--gpu-launch-overhead", type=int, default=None,
                    help="calibrated: fixed per-kernel launch overhead")
parser.add_argument("--gpu-fetch-cost", type=int, default=None,
                    help="calibrated: cost per warp-instruction L1I fetch")
parser.add_argument("--gpu-ic-miss-cost", type=int, default=None,
                    help="calibrated: extra cost per L1I line miss")
parser.add_argument("--gpu-ctrl-cost", type=int, default=None,
                    help="calibrated: extra cost per control-flow instruction")
parser.add_argument("--gpu-global-atomic", type=int, default=None,
                    help="calibrated: extra cost per global atomic instruction")
parser.add_argument("--gpu-global-request-model", action="store_true",
                    help="calibrated: count RTL-style L1 requests per word/line")
parser.add_argument("--gpu-global-store", type=int, default=None,
                    help="calibrated: extra cost per global store request")
parser.add_argument("--gpu-shared-bank-milli", type=int, default=None,
                    help="calibrated: shared bank-conflict cost (milli-cycles)")
parser.add_argument("--gpu-i-lines", type=int, default=None,
                    help="calibrated: per-CU direct-mapped L1I lines")
parser.add_argument("--gpu-l1-hit-latency", type=int, default=None,
                    help="queued: L1 data hit latency (cycles)")
parser.add_argument("--gpu-l2-hit-latency", type=int, default=None,
                    help="queued: L2 hit latency (cycles)")
parser.add_argument("--gpu-l2-lines", type=int, default=None,
                    help="queued: shared L2 tag lines")
parser.add_argument("--gpu-l2-assoc", type=int, default=None,
                    help="queued: L2 set associativity")
parser.add_argument("--gpu-l2-line-bytes", type=int, default=None,
                    help="queued: L2 line size in bytes")
parser.add_argument("--gpu-l1-mshrs", type=int, default=None,
                    help="queued: outstanding L1 line fills")
parser.add_argument("--gpu-l2-mshrs", type=int, default=None,
                    help="queued: outstanding L2 misses")
parser.add_argument("--gpu-queue-depth", type=int, default=None,
                    help="queued: per-CU request queue depth")
parser.add_argument("--gpu-dram-latency", type=int, default=None,
                    help="queued: DRAM latency (cycles)")
parser.add_argument("--gpu-dram-bandwidth", type=int, default=None,
                    help="queued: DRAM bandwidth (bytes per GPU cycle)")
parser.add_argument("--gpu-dram-concurrency", type=int, default=None,
                    help="queued: independent DRAM requests in flight")
parser.add_argument("--gpu-timing-json", default="",
                    help="baseline JSON whose timing_* parameters configure "
                         "the calibrated model (e.g. timing_baseline_v2.json)")
parser.add_argument("--mem-latency", default="30ns",
                    help="SimpleMemory latency (default: 30ns)")
parser.add_argument("--gpu-trace", action="store_true",
                    help="print one line per kernel launch")
parser.add_argument("--interrupt-id", type=int, default=11,
                    help="PLIC source id for the Aurora completion interrupt")

args = parser.parse_args()

mem_size = toMemorySize(args.mem_size)
if mem_size < 0x00100000:
    parser.error("--mem-size must be at least 1MiB (firmware + test buffers)")
if mem_size > 0x02000000:
    parser.error("--mem-size must stay below 32MiB (CLINT at 0x02000000)")

system = RiscvSystem()
system.mem_mode = "timing" if args.cpu == "timing" else "atomic"
system.mem_ranges = [AddrRange(start=0x0, size=mem_size)]

system.workload = RiscvBareMetal(
    bootloader=args.firmware,
    semihosting=RiscvSemihosting(cmd_line=args.firmware),
)

system.iobus = IOXBar()
system.membus = SystemXBar()
system.system_port = system.membus.cpu_side_ports

system.platform = HiFive()
system.platform.rtc = RiscvRTC(frequency="100MHz")
system.platform.clint.int_pin = system.platform.rtc.int_pin
system.platform.pci_host.internal_connect()
system.platform.pci_host.connect_upper_bus(system.iobus, True)
system.platform.attachOnChipIO(system.membus)
system.platform.attachOffChipIO(system.iobus)
system.platform.attachPlic()
system.platform.setNumCores(1)
system.platform.plic.n_src = 32
# Send firmware console output to the gem5 process stdout so the test harness
# can match the PASS line.
system.platform.terminal.outfile = "stdoutput"
system.platform.uart.device = system.platform.terminal

system.bridge = Bridge(delay="10ns")
system.bridge.mem_side_port = system.iobus.cpu_side_ports
system.bridge.cpu_side_port = system.membus.mem_side_ports
system.bridge.ranges = list(system.platform._off_chip_ranges()) + [
    AddrRange(BAR0_BASE, size=BAR0_SIZE),
    AddrRange(M5OPS_BASE, size=M5OPS_SIZE),
]

system.cache_line_size = 64
system.voltage_domain = VoltageDomain(voltage="1V")
system.clk_domain = SrcClockDomain(
    clock="1GHz", voltage_domain=system.voltage_domain
)
system.cpu_voltage_domain = VoltageDomain()
system.cpu_clk_domain = SrcClockDomain(
    clock="1GHz", voltage_domain=system.cpu_voltage_domain
)

if args.cpu == "timing":
    system.cpu = RiscvTimingSimpleCPU(
        clk_domain=system.cpu_clk_domain, cpu_id=0
    )
else:
    system.cpu = RiscvAtomicSimpleCPU(
        clk_domain=system.cpu_clk_domain, cpu_id=0
    )

system.cpu.createInterruptController()
system.cpu.createThreads()

if args.cpu == "timing" and args.caches:
    system.cpu.icache = AuroraL1Cache()
    system.cpu.dcache = AuroraL1Cache()
    system.cpu.icache.cpu_side = system.cpu.icache_port
    system.cpu.dcache.cpu_side = system.cpu.dcache_port
    system.cpu.icache.mem_side = system.membus.cpu_side_ports
    system.cpu.dcache.mem_side = system.membus.cpu_side_ports
else:
    system.cpu.icache_port = system.membus.cpu_side_ports
    system.cpu.dcache_port = system.membus.cpu_side_ports

timing = {}
if args.gpu_timing_json:
    with open(args.gpu_timing_json, encoding="utf-8") as fh:
        data = json.load(fh)
    params = data.get("parameters", data)
    for key, value in params.items():
        if key.startswith("timing_"):
            timing[key] = value
for arg, param in (
        ("gpu_inst_cost", "timing_inst_cost"),
        ("gpu_global_miss", "timing_global_miss"),
        ("gpu_global_hit", "timing_global_hit"),
        ("gpu_global_mem", "timing_global_mem"),
        ("gpu_global_word", "timing_global_word"),
        ("gpu_global_word_milli", "timing_global_word_milli"),
        ("gpu_wide_store_word", "timing_wide_store_word"),
        ("gpu_wide_store_word_milli", "timing_wide_store_word_milli"),
        ("gpu_shared_line", "timing_shared_line"),
        ("gpu_shared_word_milli", "timing_shared_word_milli"),
        ("gpu_mma_cost", "timing_mma_cost"),
        ("gpu_l1_lines", "timing_l1_lines"),
        ("gpu_launch_overhead", "timing_launch_overhead"),
        ("gpu_fetch_cost", "timing_fetch_cost"),
        ("gpu_ic_miss_cost", "timing_ic_miss_cost"),
        ("gpu_ctrl_cost", "timing_ctrl_cost"),
        ("gpu_global_atomic", "timing_global_atomic"),
        ("gpu_global_store", "timing_global_store"),
        ("gpu_shared_bank_milli", "timing_shared_bank_milli"),
        ("gpu_i_lines", "timing_i_lines"),
        ("gpu_l1_hit_latency", "timing_l1_hit_latency"),
        ("gpu_l2_hit_latency", "timing_l2_hit_latency"),
        ("gpu_l2_lines", "timing_l2_lines"),
        ("gpu_l2_assoc", "timing_l2_assoc"),
        ("gpu_l2_line_bytes", "timing_l2_line_bytes"),
        ("gpu_l1_mshrs", "timing_l1_mshrs"),
        ("gpu_l2_mshrs", "timing_l2_mshrs"),
        ("gpu_queue_depth", "timing_queue_depth"),
        ("gpu_dram_latency", "timing_dram_latency"),
        ("gpu_dram_bandwidth", "timing_dram_bandwidth"),
        ("gpu_dram_concurrency", "timing_dram_concurrency")):
    if getattr(args, arg) is not None:
        timing[param] = getattr(args, arg)
if args.gpu_global_request_model:
    timing["timing_global_request_model"] = True

system.aurora = AuroraGPU(
    pio_addr=BAR0_BASE,
    pio_size=BAR0_SIZE,
    platform=system.platform,
    interrupt_id=args.interrupt_id,
    num_cus=args.gpu_cus,
    warps_per_cu=args.gpu_warps,
    gpu_cycle=args.gpu_cycle,
    mem_cost=args.gpu_mem_cost,
    smem_cost=args.gpu_smem_cost,
    fp_cost=args.gpu_fp_cost,
    timing_mode=args.gpu_timing,
    trace_launches=args.gpu_trace,
    **timing,
)
system.aurora.pio = system.iobus.mem_side_ports
system.aurora.dma = system.membus.cpu_side_ports

uncacheable = (
    list(system.platform._on_chip_ranges())
    + list(system.platform._off_chip_ranges())
    + [
        AddrRange(BAR0_BASE, size=BAR0_SIZE),
        AddrRange(M5OPS_BASE, size=M5OPS_SIZE),
        AddrRange(AISA_SCRATCH_BASE, size=AISA_SCRATCH_SIZE),
        AddrRange(AISA_CODE_BASE, size=AISA_CODE_SIZE),
    ]
)
system.cpu.mmu.pma_checker = PMAChecker(uncacheable=uncacheable)

system.mem_ctrl = SimpleMemory(
    range=system.mem_ranges[0], latency=args.mem_latency,
    bandwidth="0GiB/s"
)
system.mem_ctrl.port = system.membus.mem_side_ports

root = Root(full_system=True, system=system)

m5.instantiate()

if args.max_ticks:
    exit_event = m5.simulate(args.max_ticks)
else:
    exit_event = m5.simulate()
print(
    "gem5: exiting @ tick %d, cause: %s, code: %d"
    % (m5.curTick(), exit_event.getCause(), exit_event.getCode())
)

if args.stats:
    m5.stats.dump()

if exit_event.getCause() == "simulate() limit reached":
    sys.exit(2)
sys.exit(exit_event.getCode())
