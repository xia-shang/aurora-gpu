# Aurora GPU — RV32I SoC

Status: **implemented; vecadd and the 32×32 triangle pass in Verilator, and a
CPU+GPU vecadd shares buffers in the new UMA/DRAM aperture (G4.6 first
increment)**. `AuroraSoC` integrates the Aurora GPU with a compact RV32I host
CPU, 4 MiB of shared on-chip SRAM, a 16 MiB general-purpose system-memory
(DRAM/UMA) model, an AXI4-Lite MMIO path into the GPU BAR0 CSR file, and
AXI4 memory bridges for the GPU's two memory masters. The bare-metal firmware
boots, copies AISA kernels, fills buffers, launches the GPU and polls
completion. `tests/soc/run_soc.sh` prints `soc_tb: PASS` for vecadd,
`tests/soc/run_soc.sh --uma` passes a CPU-initialised, GPU-computed buffer in
the DRAM aperture with no copy, and `tests/soc/run_soc.sh --triangle32` passes
the full VS → rasterizer → FS → ROP → framebuffer path.

**Scope.** This is the **bring-up SoC**. The UMA/DRAM aperture is a bounded
flat-array model with fixed latency, not a DDR controller: it has no banks,
refresh, ECC or QoS, and CPU↔GPU coherence is maintenance-based at submission
boundaries (no cache-coherent fabric, no CPU data cache). An IOMMU (only the
G4.5 MCU aperture), hardware contexts and multi-process isolation remain
G4/G7 work in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan);
the full-system (V2) evidence required for them is in
[`14-verification-plan.md`](14-verification-plan.md).

The command processor is integrated into `AuroraTop`, so the same workloads
can also be submitted through an in-SRAM command ring:
`tests/soc/run_soc.sh --ring` submits a DISPATCH + TIMESTAMP + FENCE ring for
vecadd, and `tests/soc/run_soc.sh --ring --triangle32` submits a single DRAW
command that runs VS → rasterizer → FS → ROP. The CPU programs the CP BAR0
window (0x0180..0x01bc), rings `CP_RING_TAIL` and polls the fence/IRQ/head
registers. The legacy MMIO launch path remains the default and still passes
unchanged.

The 128×128 triangle variant is implemented and reaches the fragment-shader
stage, but is too slow in the `-O0` bring-up Verilator model for the automated
test; the 32×32 variant is the testable graphics case for this milestone.

This replaces the earlier PCIe/BAR/MSI/DRM plan for M6: the target is an
SoC-integrated GPU sharing general-purpose system memory (UMA) with the CPU.
AXI4-Lite and AXI4 bridge RTL written for the earlier plan is reused here; a
PCIe endpoint, discrete VRAM, MSI and Linux DRM work are **not** part of this
plan.

## 1. Block diagram

```
+----------------------------------------------------------------------+
| AuroraSoC                                                            |
|                                                                      |
|  +-------------+   AXI4-Lite   +----------------+                    |
|  |  Rv32iCore  |<-------------->| AXI4-Lite slave |--> AuroraTop.host |
|  |  RV32I      |   MMIO 0x8000  | (BAR0 CSRs)     |                   |
|  |  (Chisel)   |                +----------------+                   |
|  |             |                                                      |
|  |             |   direct      +----------------+                    |
|  |             |<------------->| SramArbiter    | 4 MiB SRAM         |
|  +-------------+   64-bit      | round-robin    | (64-bit words)     |
|                               +----^----^------+                    |
|  |             |   direct      +----------------+                    |
|  |             |<------------->| DramArbiter    | 16 MiB DRAM/UMA    |
|  +-------------+   64-bit      | round-robin    | (fixed latency)    |
|                               +----^----^------+                    |
|  +----------------+  AXI4     +----+    |                            |
|  | Axi4Master x2  |<--------->| Axi4Ram x2  (GPU mem / raster mem)   |
|  | (AuroraMemPort)|           | routes each 64 B line to SRAM/DRAM   |
|  +----------------+           +-------------+                         |
|  UART / EXIT / cycle counter at 0xF000_0000                            |
+----------------------------------------------------------------------+
```

## 2. Memory map

| Address | Size | Device |
|---|---|---|
| `0x0000_0000`–`0x003f_ffff` | 4 MiB | Shared 64-bit-word SRAM (CPU, GPU, debug) |
| `0x4000_0000`–`0x40ff_ffff` | 16 MiB | General-purpose system memory / DRAM/UMA model (CPU, GPU, debug) |
| `0x8000_0000`–`0x8000_ffff` | 64 KiB | Aurora BAR0 CSR window (via AXI4-Lite) |
| `0xf000_0000` + `0x0` | 4 B | UART transmit (write byte 0..255) |
| `0xf000_0000` + `0x4` | 4 B | Simulation exit status (write; TB stops) |
| `0xf000_0000` + `0x8` | 4 B | Cycle counter low 32 bits (read) |
| `0xf000_0000` + `0xc` | 4 B | Cycle counter high 32 bits (read) |
| anything else | — | Unmapped: CPU reads return 0 (no bus-error channel) |

The two memory apertures are **separate storage arrays**, so the same low
offset in SRAM and DRAM is not an alias. The GPU sees the same physical
addresses through its 40-bit AXI masters; the CPU sees them through its 32-bit
RV32I load/store port. Both apertures are 64-byte aligned and larger than an
AXI line, so a GPU line burst never straddles the SRAM/DRAM boundary.

The DRAM model is a 16 MiB flat array of 64-bit words with byte strobes and a
fixed timing stand-in: a read returns after 8 cycles and an acknowledged write
after 4 cycles, with one transaction outstanding per arbiter. It deliberately
models **no** banks/rows, refresh, ECC, compression or QoS; those are G4.2/G4.7
gaps, not hidden behaviour.

BAR0 offsets are the existing Aurora register file (`docs/04-driver-api.md`):
`MAGIC=0x00`, `VERSION=0x04`, `STATUS=0x08`, `CONTROL=0x0c`, `CODE_ADDR=0x10`,
`CONST_ADDR=0x14`, `GRID=0x18`, `BLOCK=0x1c`, `ENTRY=0x20`, `FENCE_SEQ=0x24`,
`FENCE_ACK=0x28`, `IRQ_STATUS=0x2c`, rasterizer registers at `0x80`–`0xa8`,
ROP registers at `0x140`–`0x178` (`FRAG_BASE`…`WRITE_MASK`, `START`, `STATUS`,
`PASSED`, `FAULT`).
The AXI4-Lite slave supports independent AW/W and AR channels, byte strobes
(via a HostBus read-modify-write for partial words) and one outstanding read
and write.

## 3. CPU

`hw/src/main/scala/aurora/Cpu.scala` implements a compact, multi-cycle RV32I
core in Chisel. It is original code under the repository's Apache-2.0 license;
no PicoRV32 or other third-party core is vendored.

Implemented:
- RV32I base integer instructions: LUI, AUIPC, JAL, JALR, all six branches,
  LB/LH/LW/LBU/LHU, SB/SH/SW, all OP-IMM and OP ALU operations.
- `FENCE`/`FENCE.I` are no-ops (single-core, no caches).
- ECALL/EBREAK and illegal instructions halt the core and set `haltCode`
  (1 = ECALL/EBREAK, 2 = illegal instruction) so a testbench cannot hang
  silently.
- One in-order shared memory port for fetch and data; a request completes
  before the next starts. Every request, including stores, receives a
  response.
- Reset vector `0x0000_0000`; byte/half/word stores produce byte strobes.

Not implemented in the RV32I CPU core (deliberate, documented gaps):
- Compressed (RVC) instructions, M/A/F/D extensions, CSR instructions,
  interrupts/PLIC/CLINT, traps, MMU, caches, fetch pipelining, multiple
  outstanding accesses. Firmware is compiled with `-march=rv32i -mabi=ilp32
  -mno-relax`.

## 4. Interconnect and memory

- `SramArbiter` owns the SRAM port and `DramArbiter` the UMA/DRAM port. Each
  has four requesters (CPU, GPU mem, GPU raster mem, debug) served
  round-robin. An SRAM transaction takes three cycles end to end; a DRAM read
  takes 8 and a write 4. This is enough for the bring-up SoC and keeps
  arbitration deterministic.
- Both apertures are 64-bit wide with 8-bit write strobes. The CPU's 32-bit
  word is placed in the low/high half according to address bit 2; the debug
  port and AXI beats use full 64-bit words.
- `Axi4Master` converts each `AuroraMemPort` 512-bit line request into eight
  8-byte INCR beats and reassembles read responses. Non-line-aligned writes
  (the L1D write-through store path) are rotated into up to two line-aligned
  strobed bursts. Reads are assumed line-aligned, which holds for all current
  producers (L1I/L1D fills, rasterizer).
- `Axi4Ram` is the matching AXI4 slave: one 8-byte word per beat, byte
  strobes, INCR bursts, B/R responses, and backpressure. At AW/AR it selects
  the SRAM or DRAM backing port from the line base address; the whole burst
  stays in that aperture.
- The GPU is unchanged apart from the launch-boundary L1D invalidate (§4.1):
  `AuroraTop` exposes `HostBus` and two `AuroraMemPort`s exactly as before.

### 4.1 Host coherence (G4.3/G4.6)

The CPU writes shared memory (SRAM and, since G4.6, the DRAM/UMA aperture)
through its load/store port while every GPU master reads it through the L2, so
a plain CPU store to a cached line would be invisible to the GPU. Every CPU
store into either aperture is announced on `AuroraTop.coh` (`HostCohPort`)
before it commits:

- the SoC raises `coh.valid` with the store address and holds the RV32I core
  in `sMemReq` (the store is not issued to the arbiter yet);
- `L2` stops accepting device requests, drains to idle, writes back a dirty
  copy of the matching line, invalidates it, and asserts `coh.done`;
- the SoC issues the store to the SRAM or DRAM backing port and only then
  drops `coh.valid`, so the next GPU line fetch misses and reads the host
  data from that aperture.

The non-coherent GPU L1D is the second stale-copy window. Since G4.6,
`AuroraTop` pulses the selected CU's L1D invalidate at each kernel launch
(before its first fetch), and releases kernel completion only after the L2
flush. The CPU has no data cache, so the explicit policy at a submission
boundary is: **CPU stores are write-through to the point of coherence via the
host-write aperture; the GPU L2 is cleaned/invalidated per host-written line;
the non-coherent L1D is invalidated at launch; GPU writes are visible after
the completion L2 flush.** No hardware-coherent L1 or fabric is claimed.

MMIO stores (including `CP_CTX_TAIL`) bypass the aperture; because the RV32I
core is in-order and single-outstanding, a doorbell is issued after all
preceding coherent ring stores have committed. This is what lets the command
ring append to an already-fetched line without the old
"fresh-line or flush+invalidate" workaround. `L2_STATUS` bits 3/4 report the
aperture busy/done state; `L2_COH_WRITES/HITS/WRITEBACKS/INVALIDATIONS/
WAIT_CYCLES` (`0x13d8..0x13e8`) and `CP_CTX_PUBLISHED` (`0x13ac`) are the
evidence counters. The explicit `L2_CTL` flush/invalidate path stays as a
diagnostic fallback. See
[`03-memory-model.md` §3.3](03-memory-model.md#33-coherent-host-write-aperture-g43-first-increment)
for the protocol and the remaining gaps (no CPU cache, no coherent fabric,
no IOMMU, no real DRAM controller).

For testbench diagnosis `AuroraSoC` also exposes the aperture internals as
top-level debug outputs: `dbgCohPend`, `dbgCohDoneSeen`,
`dbgCohStoreIssued`, `dbgCohDone` and `dbgCohState` (the 7-state L2
host-coherence FSM, 0 = idle). `soc_tb` prints them on its periodic progress
and timeout lines; they are not part of the architectural ABI.

## 5. Firmware (`sw/soc/`)

| File | Purpose |
|---|---|
| `start.S` | Reset entry, stack pointer, BSS clear, `call main` |
| `main.c` | GPU probe, kernel copy, buffer fill, launch, poll, result check, UART/EXIT |
| `link.ld` | Firmware at 0, stack top at `0xF000`, GPU buffers at fixed addresses |
| `kernels/vecadd.s` | AISA vecadd kernel for the SoC address map |
| `kernels/vecadd_uma.s` | vecadd with A/B/C in the 0x4000_0000 UMA aperture (G4.6) |
| `kernels/shared_reduce_soc.s` | shared-memory reduction with `BAR.SYNC` for the `legacy-shared` SoC row |
| `kernels/triangle_vs.s` | AISA vertex shader for the SoC address map |
| `kernels/triangle_fs.s` | AISA fragment shader; writes shaded RGBA8 to fragment word 6 |
| `kernels/triangle_fs32.s` | 32×32 variant (now identical apart from the count/buffer addresses) |
| `gen_kernel_blob.py` | Converts the assembled AISA `.bin` into a C word array |
| `Makefile` | Kernel assembly + firmware build |

Layout used by the test:

| Address | Contents |
|---|---|
| `0x0000_0000` | firmware `.text`/`.rodata`/`.data`/`.bss` (< 60 KiB) |
| `0x0000_3000` | status word written by firmware (`0x600D_0000` on success) |
| `0x0000_f000` | initial stack pointer |
| `0x0001_0000` | A[0..31] (int32) |
| `0x0001_0080` | B[0..31] (int32) |
| `0x0001_1000` | C[0..31] (int32) |
| `0x0004_0000` | GPU kernel code (copied from the embedded blob) |
| `0x0004_0800` | triangle fragment-shader code |
| `0x0001_0000` | triangle vertex input (3 × 16 B) |
| `0x0001_0100` | triangle constants (6 floats) |
| `0x0001_1000` | triangle VS output (3 × 32 B) |
| `0x0001_2000` | rasterizer fragment count |
| `0x0002_0000` | triangle fragment buffer (64 B/fragment) |
| `0x0020_0000` | triangle 128×128 BGRA framebuffer |
| `0x0000_3400` | G4.6 UMA evidence block (10 words) |
| `0x4000_0100` | UMA A[0..31] (SOC_UMA) |
| `0x4000_0200` | UMA B[0..31] (SOC_UMA) |
| `0x4000_0400` | UMA C[0..31] (SOC_UMA) |
| `0x0007_0000` / `0x4007_0000` | alias probe: same low offset in SRAM / DRAM |

Firmware sequence:
1. Read `MAGIC`/`VERSION`, fail on `MAGIC != 0x4155524F`.
2. Copy `VECADD_KERNEL_WORDS` 32-bit words from the embedded blob to `0x40000`.
3. Fill `A[i] = 3*i`, `B[i] = i+7`, poison `C`.
4. Write `CODE_ADDR=0x40000`, `CONST_ADDR=0`, `GRID=1`, `BLOCK=32`,
   `ENTRY=0`, `FENCE_SEQ=1`, then `CONTROL=0x3` (start + IRQ enable).
5. Poll `STATUS` until `done` or `fault`, with a bounded poll count.
6. Check `C[i] == 4*i+7`; on failure write `0xBAD0_XXXX`; on success write
   `0x600D_0000` to the status word and the exit register, and print
   `VECADD OK` on the UART.

The `SOC_UMA` flavour (`soc_uma.bin`, `--uma`) keeps the kernel code in SRAM
but moves A/B/C to `0x4000_0100/0200/0400` and runs `vecadd_uma.s`. The CPU:

1. copies the kernel to `0x40000` and writes a distinct word to SRAM
   `0x70000` and DRAM `0x4007_0000` to prove the apertures do not alias;
2. initialises A/B and poisons C through its own stores, then reads them back;
3. launches the GPU, waits for `STATUS.done` (released after the L2 flush) and
   checks C **in place** at the same DRAM addresses (`4*i+7`);
4. rewrites A in place (`3*i+100`) and C, relaunches with a new fence sequence,
   and checks `4*i+107`. This second submission exercises the host-write
   aperture plus launch-boundary L1D invalidate on lines the first launch
   cached;
5. publishes the observed C values, alias probe and second-launch results at
   `0x3400`, prints `UMA OK` and exits with `0x554D_0000`.

The testbench also reads A/C directly out of the DRAM model through the debug
port and checks the DRAM transaction/write counters, so the pass does not rely
only on the firmware's own observations.

## 6. Toolchain

The tree's `scripts/bootstrap-toolchain.sh` gives JDK + sbt + Verilator. The
RISC-V cross compiler is installed rootless from Ubuntu packages:

```sh
mkdir -p .tools/riscv/debs
cd .tools/riscv/debs
apt-get download gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf
for d in *.deb; do dpkg-deb -x "$d" ..; done
```

This installs `.tools/riscv/usr/bin/riscv64-unknown-elf-gcc` (14.2.0) and
binutils. The firmware is freestanding (`-nostdlib -nostartfiles`) and needs
neither newlib nor libgcc for the current code (no multiply/divide or memcpy
calls are emitted). If a system cross-GCC is available, pass
`RISCV=/path/to/bin` to `make -C sw/soc`.

License note: GCC and binutils are GPLv3 build tools; they are downloaded into
the ignored `.tools/` directory and are not part of the repository. The RV32I
core and all SoC RTL are original Apache-2.0 code in this repository. No
third-party CPU core is vendored.

## 7. Build and test

```sh
# Build firmware + RTL + Verilator model, then run the vecadd test:
tests/soc/run_soc.sh

# Or separately:
make -C sw/soc
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.SoCGen build/rtl-soc"
scripts/build_soc.sh
build/soc_obj/aurora_soc_sim --firmware build/soc/soc_firmware.bin
```

The triangle firmware is built by the same `make`. The 32×32 variant
(recommended, ~150k SoC cycles including firmware load) runs with:

```sh
tests/soc/run_soc.sh --triangle32
```

and writes `build/soc/triangle32.ppm`/`.png`. The 128×128 variant is
`tests/soc/run_soc.sh --triangle`; it is functional but too slow for the
default local test window.

The command-ring variants are built as `soc_ring.bin` (vecadd DISPATCH),
`soc_ring_triangle32.bin` (one DRAW command) and `soc_ring_multi.bin` (two
hardware CP contexts with fault isolation and reset):

```sh
tests/soc/run_soc.sh --ring
tests/soc/run_soc.sh --ring --triangle32
tests/soc/run_soc.sh --ring-multi
```

The Sv39 MMU variant is built as `soc_mmu.bin` (`-DSOC_MMU`) from
`sw/soc/kernels/vecadd_mmu.s` plus the deliberate-fault kernel
`sw/soc/kernels/mmu_fault.s`. `SoCGen` elaborates the SoC with
`AuroraConfig.useMmu = true`:

```sh
tests/soc/run_soc.sh --mmu
```

The G4.6 UMA variant is built as `soc_uma.bin` (`-DSOC_UMA`) from
`sw/soc/kernels/vecadd_uma.s`:

```sh
tests/soc/run_soc.sh --uma
```

The G8.3a bounded SoC V2 matrix adds two firmware fixtures built by the same
`make -C sw/soc` (no new RTL/MMIO registers):

- `soc_ring_preempt.bin` (`tests/soc/fixtures/soc_ring_preempt.c` plus the
  two-grid `preempt_grid_soc.s` kernel) pauses context 0 at a workgroup
  boundary via `CP_CTX_PREEMPT`, runs context 1's independent grid, resumes
  context 0 through `CP_CTX_RESUME` from the saved cursor, and checks all
  256+192 output words. Its result is checked by firmware and independently by
  `tests/soc/soc_tb.cpp` through the debug port. Run with
  `tests/soc/run_soc.sh --ring-preempt` (or the matrix runner below).
- `soc_boot_mcu.bin` (`tests/soc/fixtures/soc_boot_mcu.c`) first runs the
  legacy MMIO vecadd path, then the testbench preloads the real
  `build/gpu-fw/gpu_fw.bin` into the free shared-SRAM window at `0x0008_0000`.
  The host firmware streams it into the GPU MCU private SRAM through the BAR0 RAM-load
  window, boots the MCU, checks `fw_ready`/heartbeat/mailbox `PING` and
  `HEARTBEAT`, hands CP ownership to the MCU (`MCU_CTL.cp_owner`) to submit a
  real vecadd ring through the mailbox (`CTX_CONFIG`/`DOORBELL`/`FENCE_WAIT`/
  `CP_STATUS`/`CP_HEAD`), hands ownership back to the host, and re-runs the
  legacy MMIO path. Run with `tests/soc/run_soc.sh --boot-mcu` or the matrix.

The batch-15 residual `legacy-shared` row adds `soc_shared_reduce.bin`
(`tests/soc/fixtures/soc_shared_reduce.c` plus
`sw/soc/kernels/shared_reduce_soc.s`): one 32-lane workgroup writes lane ids
to shared memory, synchronises with `BAR.SYNC`, reduces the 32 shared words to
496, and lane 0 stores the result at `0x14000`.  The testbench independently
re-reads the result word and eight evidence words.  It uses the existing legacy
MMIO launch path and adds no RTL/ISA/MMIO register.

The G8.3b increment extends the same bounded matrix with four scripted
fault-injection/recovery firmware fixtures (again no new RTL/MMIO/ISA scope):

- `soc_fault_mem.bin` (`soc_fault_mem.c`, `--fault-mem`) scripts unmapped CPU
  reads/writes, L2 SECDED single-bit correction + scrub repair, double-bit
  containment/drop/clear/refill, injected scrub failure + clear, invalid L2
  policy rejection + clear, a host-coherent write after GPU-cached lines, and
  an explicit L2 flush/invalidate path, then checks a clean legacy vecadd.
- `soc_fault_cp.bin` (`soc_fault_cp.c`, `--fault-cp`) scripts bad CP ring
  configuration (`0x42`), unknown command (`0x40`), bad descriptor (`0x41`),
  CP-VM ring (`0x49`) and descriptor (`0x4a`) translation faults with detailed
  walker code `2`, and a CU `TRAP` fault (`6`) with precise CP/CU records;
  each stage repairs/clears or resets its context, then reruns legacy vecadd.
- `soc_fault_mcu.bin` (`soc_fault_mcu.c`, `--fault-mcu`) scripts an MCU boot
  trap on an illegal reset-vector word, a bounded mailbox timeout before boot
  plus cancellation, streaming/boot of the real GPU MCU firmware, valid PING/
  HEARTBEAT, invalid opcode and argument error replies, a rejected bad-magic
  boot/update header with persistent fault evidence, a warm MCU reboot, and a
  final clean legacy vecadd.
- `soc_fault_dma.bin` (`soc_fault_dma.c`, `--fault-dma`) scripts an async-DMA
  successful COPY followed by a reserved-word descriptor fault (`0x57`) with
  its completion record and non-advancing head, verifies the legacy GPU path
  still completes while the DMA fault is latched, repairs + clears to resume
  at the saved head, performs a soft-reset/re-init recovery COPY, and reruns
  legacy vecadd.
- `soc_fault_iommu.bin` (`soc_fault_iommu.c`, `--fault-iommu`) boots the real
  MCU firmware, verifies its G4.5 device-IOMMU boot self-test bitmap (`0xff`:
  identity/remapped read+write, read-only permission fault 3, invalid-PTE
  fault 2, PASID isolation, missing-PASID fault 9/PASID7, flush-by-PASID),
  reads the host-visible `IOMMU_REG` state through the mailbox, performs an
  identity aperture read, checks the retained post-mortem fault record
  (code 9/PASID 7/read at IOVA `0x40000000`, status `0x70983`), clears the
  sticky valid bit with `IOMMU_CLEAR` (fields retained), rejects an
  out-of-range register argument, warm-resets/reboots the MCU (re-running the
  self-test) and reruns legacy vecadd. The testbench preloads the two
  self-test remapped pages at PA `0x0002_0000`/`0x0002_2000`.
- `soc_board_soak.bin` (`soc_board_soak.c`, `--soak-board`) is a bounded
  board/soak proxy: eight deterministic CPU/GPU/DRAM UMA coherence iterations
  with CPU in-place initialisation, GPU vecadd launches, exact output checks,
  aggregate checksum and periodic explicit L2 flush/invalidate cycles. It is
  **not** a 24 h hardware/board soak.

The bounded deterministic matrix runner drives all fifteen SoC rows and
records per-row exact cycles, checked word/pixel/fault counts, firmware/sim
hashes and raw logs; `tests/soc/run_soak.py` repeats the matrix rows for a
bounded number of deterministic iterations under an overall wall-time budget
and requires identical evidence digests (schema `aurora-soc-board-soak/1`):

```sh
# Build once under the shared build lock, then run the matrix
flock /tmp/opencode/aurora-build.lock env JOBS=2 VERILATOR_OPT=-O0 scripts/build_soc.sh
python3 tests/soc/run_matrix.py --json build/soc/soc_matrix.json
python3 tests/soc/run_matrix.py --list
python3 tests/soc/run_matrix.py --only legacy-vecadd,ring-preempt,boot-mcu
python3 tests/soc/run_matrix.py --only fault-iommu,soak-board
python3 tests/soc/run_soak.py --iterations 2 --out build/soc/board_soak.json
```

The firmware builds a 1 GiB identity leaf plus two remapped 4 KiB vecadd pages
at PA `0x50000`/`0x51000`/`0x52000`, programs `SATP` (`MODE=8`, root PPN
`0x50`), sets `MMU_ENABLE`, pulses `MMU_FLUSH`, and launches `vecadd_mmu.s`
with virtual A (`0x4000_0000 -> 0x1_0000`) and C (`0x4000_1000 -> 0x1_1000`)
addresses while B stays identity-mapped. It then runs `mmu_fault.s` against
the unmapped VA `0x4000_2000` and checks ISA fault 3, MMU detail 2 (invalid
PTE), the faulting VA, and that `MMU_FLUSH` clears `MMU_FAULT.VALID`. The
testbench also reads the three page tables back through the debug port. See
[`docs/mmu-integration.md`](mmu-integration.md) for the CSR map and page-table
ABI.

Under `SOC_MMU` instruction fetch is also translated when `MMU_ENABLE=1`
(G4.4b): the firmware launches the kernel through an identity code VA and a
remapped code VA (`0x4000_3000 -> PA 0x0004_0000`), then checks X/A/invalid/
privilege fetch faults (`IFETCH OK`, `IFETCH FAULT OK`). The code VA is
32-bit; there is no fetch uTLB, shared GPU MMU or remote shootdown yet.

The testbench pulses reset, keeps the CPU parked with the SoC `run` input low,
writes the firmware image through the debug port (64-bit words at byte
offsets), then raises `run` to start the CPU. After the exit register write it
parks the CPU again and reads back `C[]` and the status word through the same
port. The debug port and `run` are test aids; they are not mapped into the CPU
address space.

## 8. Verification status

- `hw compile` and `AuroraSoC` elaboration pass.
- `tests/soc/run_soc.sh` passes:
  ```
  Aurora SoC boot: RV32I + GPU
  GPU magic=0x4155524f version=0x00010000
  kernel copied, buffers filled
  GPU launched
  GPU done, fence_ack=0x00000001
  VECADD OK
  soc_tb: PASS (exit=0x600d0000 status=0x600d0000 errors=0 ab_errors=0 cycles=10697)
  ```
- The G4.6 UMA mode passes a CPU-initialised / GPU-computed / CPU-read-back
  vecadd in the DRAM aperture, including the in-place second submission and
  the SRAM-vs-DRAM alias probe:
  ```
  uma: buffers initialised in DRAM
  uma: GPU done, fence_ack=0x00000001
  UMA OK
  soc_tb: PASS (mode=uma exit=0x554d0000 status=0x554d0000 C_errors=0
                A_errors=0 ev=554d4101/32/7/131 alias=5a5a5a5a/a5a5a5a5
                ev2=554d4102/100/107/231 dram_acc=440 dram_wr=193
                cycles=18795)
  ```
- The triangle firmware reaches `VS done`; the rasterizer/FS stages are
  implemented, and the 32×32 variant passes end-to-end:
  ```
  raster fragments=0x00000188
  FS done
  TRIANGLE OK
  soc_tb: PASS (triangle32x32 exit=0x7a110000 status=0x7a110000
                fragments=392 pixels=392 center=0xffff2020 cycles=109529)
  ```

- Command-ring integration (`CP_ENABLE=1`): the DISPATCH ring retires through
  `TIMESTAMP` and `FENCE`, `CP_FENCE_ACK_LO == 0x31`, `CP_IRQ_STATUS == 0x5`
  (done|fence), and the head writeback equals the tail:
  ```
  ring: kernel copied, buffers filled
  ring: doorbell rung
  CP ring drained, irq_status=0x00000005
  VECADD OK (ring)
  soc_tb: PASS (exit=0x600d0000 status=0x600d0000 errors=0 ab_errors=0 cycles=12004)
  ```
- Two hardware contexts (`--ring-multi`): contexts 0 and 1 drain independent
  NOP/TIMESTAMP/FENCE rings, context 1 faults on an unknown opcode while
  context 0 finishes, the repair rewrites the **already-fetched** ring line
  and resumes through the G4.3 coherent host write with no manual flush (see
  [cp-abi.md §9.2](cp-abi.md#92-caveats)), and a reset of context 1 leaves
  context 0 untouched before context 0 appends `0x60`/`0x70` to its cached
  line and context 1 restarts on a new ring. The firmware publishes the
  observed heads/fences/faults, the `L2_COH_*` counters and the per-context
  `CP_CTX_PUBLISHED` counts at `0x3100`, and the testbench re-checks them
  through the debug port:
  ```
  ring-multi: two rings drained independently
  ring-multi: ctx0 h=0x00000060 ctx1 h=0x00000040 f=0x00000040 s=0x0000000e
  ring-multi: context fault isolated, context 0 drained
  ring-multi: context 1 recovered at the saved head
  ring-multi: reset isolated, both contexts recovered
  CP RING MULTI OK
  soc_tb: PASS (mode=ring-multi exit=0x600d0000 status=0x600d0000
                iso ctx0 h=0x60 f=0x33 fault=0x0 ctx1 h=0x40 f=0x22 fault=0x40
                | final ctx0 h=0x80 f=0x55 fault=0x0 ctx1 h=0x20 f=0x44 fault=0x0
                | coh w=100 hit=2 wb=0 inv=2 wait=432 pub0=3 pub1=3
                cycles=20075)
  ```
- The Sv39 MMU mode passes end to end (translation active, remapped pages,
  a deliberate fault mapped to ISA code 3, and the G4.4 ASID/context-switch +
  U/S stage):
  ```
  mmu: satp hi=0x80000000 lo=0x00000050 enabled
  mmu: GPU launched with virtual A/C
  mmu: done, fault=0x00000000
  VECADD OK (mmu)
  mmu: fault status=0x00000006 fault=0x03000201 va=0x00000000:0x40002000
  MMU FAULT OK
  MMU CTX OK
  soc_tb: PASS (mode=mmu exit=0x600d0000 status=0x600d0000 errors=0
                ab_errors=0 ptes_ok=1 cycles=211097)
  ```
- One ring DRAW command runs the whole 32×32 pipeline. The CP reports 392
  rasterized fragments and 392 ROP-passed fragments, and the framebuffer is
  pixel-identical to the MMIO path:
  ```
  ring: DRAW doorbell rung
  CP ring drained, irq_status=0x00000005
  ring: raster fragments=0x00000188
  ring: ROP passed=0x00000188
  TRIANGLE OK (ring)
  soc_tb: PASS (triangle32x32 exit=0x7a110000 status=0x7a110000
                fragments=392 pixels=392 center=0xffff2020 cycles=145873)
  ```

  The ring DRAW measures 145,873 cycles vs 145,732 for the MMIO path in these
  runs (earlier revisions reported 150,191 for MMIO; counts move with the
  firmware/RTL revision). The CP sequences the three stages in hardware rather
  than the CPU polling each one. This is a functional bring-up number, not a
  performance claim.

  ![SoC 32×32 triangle](images/soc-triangle32.png)

  The 128×128 variant reaches FS but runs at only a few hundred SoC
  cycles/second in the `-O0` model, so it is not part of the automated pass
  result yet; an optimized Verilator build is the next step for it.

## 8.1 Bounded SoC V2 integration and scripted fault injection matrix (G8.3a/G8.3b)

`tests/soc/run_matrix.py` is a host-side orchestrator only; every row executes
the full-system Verilator `AuroraSoC` model (RV32I CPU + GPU RTL/firmware) and
parses exact testbench evidence. It is not a host/model substitute, not an
arbitrary hardware fault-injection model, not the full hardware fault-injection
matrix, a 24 h soak, a board/FPGA run, or a CTS claim. The bounded
board/fault/soak-proxy matrix is not a 24 h hardware/board soak and keeps the
scripted fault rows plus a clean legacy vecadd rerun as its exact evidence.
The table below records the bounded matrix and is updated with the measured
cycle evidence in
[`06-verification.md` §11](06-verification.md#11-command-processor-integration-verilator).

| Row | Coverage | Bounded full-system evidence (final default SoC build) |
|---|---|---|
| `legacy-vecadd` | legacy MMIO, CPU boot, compute | PASS, **10,695 cycles**, 64 words (32 A + 32 C) and status/exit `0x600d0000` exact; UART `VECADD OK` |
| `legacy-ring` | legacy CP ring DISPATCH/TIMESTAMP/FENCE | PASS, **11,998 cycles**, 64 words, `CP_IRQ_STATUS=0x5`, head==tail; UART `VECADD OK (ring)` |
| `legacy-triangle32` | legacy 32×32 triangle (VS→raster→FS→ROP) | PASS, **109,107 cycles**, 392 fragments / 392 pixels, center `0xffff2020`, 1,024 framebuffer words checked |
| `legacy-shared` | legacy shared-memory reduction with workgroup barrier | PASS, **6,775 cycles / 9 words** (8 evidence + 1 output), `shared[0..31]` reduction sum `496` written to `0x14000`, fence `0x33`, kernel blob 36 u32 words (18 AISA instructions), zero errors; fresh-build evidence in [`06-verification.md` §9](06-verification.md#9-measured-bring-up-results-simulator) |
| `uma-dram` | UMA/DRAM shared memory, coherence, alias probe | PASS, **18,750 cycles**, 74 words; CPU init / GPU compute / CPU read-back in place, second in-place launch `4*i+107`, SRAM/DRAM alias probes `5a5a5a5a`/`a5a5a5a5`, DRAM accesses=440 / writes=193 |
| `mmu-sv39` | Sv39 remap, ASID/context, data+fetch faults, 2-warp | PASS, **212,132 cycles**, 151 words; data fault `0x03000201` at VA `0x40002000` cleared by `MMU_FLUSH`, fetch faults `0x03020301`/`0x03020701`/`0x03020201`/`0x03020801` at VA `0x40003000`, ASID/context/US+SUM stages, 64-word two-warp output, 7 PTE checks |
| `ring-multi` | multi-context CP, per-context PT, fault/hang/reset isolation, L2 invalidate/repair | PASS, **489,550 cycles**, 200 words; isolation ctx0 h=0x60/f=0x33/fault=0, ctx1 h=0x40/f=0x22/fault=0x40; final ctx0 h=0x80/f=0x55, ctx1 h=0x20/f=0x44; hang fault 0x48 head=0/opcode=6; CU fault code=6 pc=0x40008 info=0x1; per-context page fault code=3; `coh w=100 hit=2 wb=0 inv=2 wait=432 pub0=3 pub1=3` (coherent host-write/L2 invalidate repair active) |
| `ring-preempt` | multi-context CP mid-grid preemption + cursor restore | PASS, **35,178 cycles**, 464 words (16 evidence + 448 output); saved_wg=1, drain=233 cycles, pause status `0x1` → resume status `0x2`, ctx1 head/fence `0x20`/`0xb1`, ctx0 head/fence `0x20`/`0xa1`, 256 A + 192 B words exact |
| `boot-mcu` | GPU MCU firmware download/boot, mailbox, CP ownership handoff/handback, legacy fallback | PASS, **184,956 cycles**, 90 words; 3,676 firmware words streamed to MCU SRAM, heartbeat `0x1000`, PING echo `0x12345678`, 7 mailbox commands, `MCU_STATUS` owner `0x83`→handback `0x03`, MCU-owned ring fence `0x21`/head `0x20`, ring/legacy output word errors 0, final legacy C/A words exact |
| `fault-mem-l2` | scripted CPU unmapped access, L2 ECC/scrub fault injection, coherence invalidate | PASS, **27,246 cycles**, 136 words (40 evidence + 96 result words); CPU unmapped read/write returns zero/no-halt; single-bit corrected + scrub repair (`1/1/1`), double-bit uncorrectable fault/clear/refill (`16` injected result errors then `0`), injected scrub failure + clear, invalid policy rejection (`status=4`, `count=1`, `last=3`) + clear/valid/restore, host coherent invalidate counters active, explicit L2 flush/invalidate, final legacy errors 0 |
| `fault-cp` | CP ring/descriptor/CP-VM/CU-trap faults, precise evidence, clear/reset recovery | PASS, **37,591 cycles**, 256 words (64 evidence + 192 output words); fault codes `0x42/0x40/0x41/0x49/0x4a/0x6`, CP-VM detailed code `0x102` at ring/descriptor VAs, CU window `0x00060001`/PC `0x41008`, repaired/cleared contexts drain to heads `0x20` and fences `0x90..0x93`, all C/A/B checks exact |
| `fault-mcu` | MCU boot trap, mailbox timeout/cancel, invalid op/arg, rejected boot/update, warm reboot | PASS, **217,355 cycles**, 140 words (44 evidence + 96 result words); trap status `0x5`/IRQ `0x4`, 512-poll unbooted mailbox timeout + cancel, real firmware boot `0x3`, PING/HEARTBEAT, error replies `0xdead0007/0xffffffff`, bad-header reply `0x10000174` with last fault `0x101`/rejected 1, warm reboot boot_count 2 + PING, final legacy errors 0 |
| `fault-dma` | async-DMA descriptor fault/record, isolation, clear/repair, soft reset/reinit | PASS, **46,315 cycles**, 248 words (40 evidence + 208 data/CQ/result words); fault status `0x5`, `last_fault=0x03000057`, `last_addr=0x32040`, error record `0x01005701`, head stalled `0x40`, legacy GPU isolation errors 0, repair/clear completion `2`/head `0x80`, soft reset clears config/counters, re-init COPY + exact CQ/data, final legacy errors 0 |
| `fault-iommu` | MCU firmware device-IOMMU self-test/fault record, host clear, warm reboot, legacy rerun | PASS, **201,032 cycles / 128 words** (max 1,000,000); 32 evidence + 96 result words; `test_result=0xff`, status `0x70983` (code 9/PASID 7/read retained, IOVA `0x40000000`), identity read `0x13572468`, clear reply 0 with post state `0x70983`, bad arg `0xffffffff/1/1`, warm reboot `0xff`+PING, final legacy errors 0 |
| `soak-board` | bounded 8-iteration CPU/GPU/DRAM UMA coherence soak, periodic L2 flush/invalidate | PASS, **74,655 cycles / 112 words** (max 200,000); 16 evidence + 96 result words; 256 output words checked, checksum `0x308ac408`, last `C[0]=91`/`C[31]=215`, fence 8, 2 flush/invalidate cycles, alias probes `5a5a5a5a`/`a5a5a5a5`, errors 0 (not a 24 h hardware/board soak) |

### 8.2 Board/soak proxy and external-blocked boundaries

`tests/soc/run_soak.py` is a deterministic host-side orchestrator only: it
repeats selected/full matrix rows for bounded iterations under a wall-time
budget, requires identical per-iteration row evidence/cycle digests, and
records schema `aurora-soc-board-soak/1` (`evidence_sha256`, per-iteration
hashes, total cycles/words, deterministic/all_ok). The default two-iteration
run covers all fifteen rows; a mismatch, non-positive evidence, timeout or
budget overrun fails loudly. It is a bounded soak proxy, not a 24 h hardware
soak or a board/FPGA result.

- **FPGA feasibility (`tests/fpga/run_fpga_trial.py`)**: without a supplied
  synthesis toolchain and target board/emulator (set explicit
  `--synth-cmd`/`AURORA_FPGA_SYNTH` and `--target`/`AURORA_FPGA_BOARD`), the
  harness always performs a deterministic portable SoC/RTL constraints audit
  (source inventory/hash, legacy exclusion, forbidden path-token check,
  memory/clock header scan and simulation-only construct count) and writes an
  explicit **external-blocked** record with a 5-item resource/flow
  `requirements` list (synthesis command/flow, target device/board,
  clock/pin/reset and BRAM/DDR/UMA memory constraints, timing/power reports,
  physical board boot/fault/soak validation), explicit `missing` requirements
  and the 6-item `gaps` list, exiting 77 (SKIP). It makes no synthesis,
  timing, power, bitstream, board or conformance claim. Supplying both a
  command and target runs it under a bounded timeout and records log
  SHA-256/exit status; only exit 0 with an explicit `SYNTHESIS OK` marker is
  recorded as feasibility evidence, while the physical memory-constraint,
  timing/power and board-validation requirements remain explicitly missing.
- **Pinned Vulkan CTS (`tests/cts/run_cts.py`)**: without a user-supplied
  pinned `DEQP_VK_BIN`, the tracked 43-case subset reports
  `CTS: SKIP external-blocked ...` (exit 77) with
  `external_blocker.dependency=DEQP_VK_BIN`, `status=external-blocked`,
  `conformance_claim=false`; no pass is claimed and no conformance result is
  inferred. A real run requires the operator's pinned binary and validation
  layers; see [`17-conformance.md`](17-conformance.md).

The rows are deliberately focused: `ring-preempt` covers workgroup-boundary
CP preemption and saved-cursor restore (not the opt-in A2f mid-workgroup CU
spill/restore profile, which remains a separate host-window test);
`boot-mcu` covers GPU MCU firmware download/boot, mailbox and CP-ownership
handoff/handback in the simulated SoC (not a hardware root of trust, secure
boot, live-flash update or OS bootloader); `ring-multi` covers coherent
host-write L2 invalidate/repair plus explicit flush/invalidate diagnostic
registers; the UMA/DRAM aperture remains a flat functional/timing model, not
a DDR controller or board memory system. The G8.3b fault rows are explicit
scripted harness/firmware injections through existing MMIO/descriptor/
mailbox interfaces with bounded polls, not an arbitrary hardware fault model:
the RV32I SoC has no AXI SLVERR/DECERR or CPU trap bus-error channel, so
unmapped CPU accesses are tested only for the documented deterministic
zero/no-write/no-hang contract, while GPU-visible faults use the existing
L2 ECC/scrub/policy controls, CP/CP-VM/CU fault paths, async-DMA descriptor
validation and MCU firmware failure paths. Each fault stage checks its exact
fault record/status and is followed by clear/reset/repair recovery and a clean
legacy vecadd rerun; no FPGA/board fault injection, flash/ECC/IOMMU hardware
fault model, arbitrary memory corruption, 24 h soak or CTS claim is made. The
`fault-iommu` row exercises real firmware self-test plus exact host-visible
contained faults through the existing MCU device-IOMMU; it is not a general
system IOMMU or arbitrary DMA fault-injection model. The `soak-board` row and
`run_soak.py` are bounded deterministic proxies, not a 24 h board run.

## 8.3 Portable/board/fault/24h-plan/FPGA-lint runner (batch 14 G3)

`tests/soc/run_portable.py` is the host-side deterministic companion to the
15-row full-system matrix.  It does **not** substitute for RTL/board/FPGA
evidence; its rows are explicitly scoped contracts with per-row wall/log
bounds and SHA-256 log/evidence digests:

| Row | Coverage | Evidence |
|---|---|---|
| `portable-matrix-contract` | 15 matrix rows / 43 coverage tags / 15 verifiers / bounds | PASS; all rows have positive cycle/word/wall/log bounds |
| `portable-board` | firmware/testbench/fixture address agreement, RV32I flags, clean-room scan | PASS; 9 fixtures, 6,994 source lines, 0 host-absolute paths, 0 vendor tokens; `board_evidence=false` |
| `portable-fault` | fault rows/tags/verifiers and malformed-evidence rejection | PASS; 4 fault rows / 22 tags, 8/8 negative rejections; host contract only |
| `portable-soak-24h` | deterministic 24 h schedule/resource-bound plan | PASS; 24 buckets / 1,440 slots, cycle bound 15,000,000,000, log bound 2,880,000,000 B, wall bound 86,400 s; `executed=false`, `claims_24h_soak=false` |
| `portable-fpga` | static SoC/top-level portability lint | PASS; 6,921 source lines, 0 vendor tokens, 0 external blackboxes, 5 internal block-elaboration stubs; `synthesis_claim=false`, `board_claim=false` |

`tests/soc/run_matrix.py` now also enforces per-row `max_wall_seconds` and
`max_log_bytes`, checks the cycle bound, records raw-log/evidence SHA-256
digests and emits `resource_bounds` plus row order in its JSON summary.  Exact
logging is reproducible: repeated runs with separate log directories produce
identical row/evidence/log digests.

Honest gaps: these portable rows are planning/contract/static-lint evidence
only.  They are not an executed 24 h soak, board run, FPGA synthesis/bitstream
or arbitrary hardware fault injection; the full SoC matrix still needs the
fresh Verilator `AuroraSoC` build and is not replaced by host-side rows.

## 9. Real-hardware gaps

- No DDR controller or external memory: the UMA aperture is a 16 MiB flat
  array with fixed latency. Banks/rows, refresh, ECC, zero/constant
  compression, FR-FCFS scheduling and QoS are **not** modelled; the memory map
  and bus contract are the parts that are real.
- No cache-coherent fabric and no CPU data cache. Shared-buffer correctness
  relies on the documented maintenance policy: the CPU is uncached, host
  stores go through the L2 host-write aperture, and the GPU L1D is invalidated
  at each kernel launch. Full CPU/GPU MESI, acquire/release at arbitrary
  points, and a hardware-coherent interconnect remain G4 work.
- No IOMMU protection for general CPU/GPU shared buffers. The G4.5 device
  IOMMU covers only the MCU aperture; CP, raster/ROP and CU access still use
  physical addresses (with the per-CU Sv39 MMU where enabled).
- No interrupt controller: the CPU polls GPU `STATUS`, and `IRQ` is only an
  output for test/debug.
- No UART receiver, timer or boot ROM; the firmware image is loaded by the
  testbench.
- CPU is RV32I only; no compressed instructions, atomics, FPU, MMU or
  privilege modes. Firmware must stay freestanding.
- The AXI4 master assumes 64-byte-aligned reads and a memory that implements
  8-byte beats; unaligned writes are split into at most two line bursts.
- GPU atomics on the SoC AXI path are a bridge-side read-modify-write (read
  line, patch one word, write line) and are not atomic across the two GPU
  masters or the CPU. Device-scope SoC atomics need a memory-side atomic unit
  or AXI5 atomics (phase 2); the standalone Verilator memory model is the
  supported atomic platform today.
- No PCIe (not planned), discrete BAR/VRAM, MSI/MSI-X, DMA descriptor ring or
  Linux driver. The IOMMU is a production-roadmap item (G4 in
  [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md)), not part of this SoC
  bring-up. The 16 MiB UMA/DRAM aperture is the first step towards the target
  general-purpose system memory; replacing the flat model with a real DDR
  controller, coherent fabric and IOMMU remains future work. See
  `docs/09-host-integration.md` for the target description.
