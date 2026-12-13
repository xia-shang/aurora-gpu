# Command-processor unit testbenches

`cp_tb.cpp` is a Verilator bench for
[`CommandProcessor`](../../hw/src/main/scala/aurora/CommandProcessor.scala). It
drives the module's host-visible ports directly (no MMIO shim) and provides:

- a 64 KiB flat memory model with 64-byte line reads and strobed writes,
- a fake launch/CU backend that completes every `KernelLaunch` after two idle
  cycles,
- a fake rasterizer that reports 70 fragments after six cycles.

The submitted ring exercises `NOP`, `DISPATCH`, `FENCE`, `DRAW`, `WRITE_REG` and
`TIMESTAMP`. The checks cover:

- the exact launch sequence for the dispatch grid (3 workgroups), VS grid
  (2 workgroups) and FS grid (ceil(70/32) = 3 workgroups),
- the rasterizer programming (`vertexBase`, `triCount`, `fragBase`,
  `countAddr`, `width`, `height`),
- fence acknowledgement history (`FENCE 0x11`, DRAW's host fence `0x77`,
  `FENCE 0x88`), IRQ status and the IRQ output,
- `WRITE_REG` into the scratch register file and the 64-bit `TIMESTAMP` store.

The bench drives **context 0** and therefore doubles as the regression for the
pre-G7 single-ring ABI; the other three contexts are held disabled.

`cp_ctx_tb.cpp` is the G7 multi-context bench. It drives all four hardware
contexts and checks:

- two rings with independent heads, fences, IRQ status and `TIMESTAMP`
  destinations, plus per-context `WRITE_REG` scratch isolation,
- strict-priority scheduling and a boundary-first `preempt`: context 1 stops
  exactly at a command boundary while context 0 drains, then resumes at its
  saved head with its scratch/fence intact,
- fault isolation: an unknown opcode in context 1 latches `0x40`, leaves its
  head at the faulting command and lets context 0 finish; `clearFault(1)`
  resumes context 1 at the same head after repair,
- `reset(0)` clears only context 0's head/fence/IRQ/scratch,
- equal-priority round-robin drains both rings,
- `reset(1)` while context 1 has a DISPATCH stuck waiting for `wgDone`:
  the in-flight command is aborted without a fault, context 1's state is
  cleared, and the queued context 0 ring then drains. (A hung command holds
  the whole CP, so the reset is what unblocks the other context.)
- the per-context hang watchdog (G7.6a): threshold trip, head/opcode evidence,
  other-context continuation, clearFault/reset recovery and no idle trigger.
- precise per-context fault evidence (G7.6b): two launches complete with
  explicit `WgDone` fault records (PC/lane/warp/address/access). Each context's
  `CP_CTX_FAULT_PC/ADDR/OPCODE/INFO` record is exact and independent of the
  other context; `clearFault`/`reset` of one context does not clear the other.
- per-context GPU page-table state (G7.2): the CP presents the active
  context's satp/enable/VMID before its first command, resets to the legacy
  bypass ABI, and pulses flush-by-ASID exactly once when a context reuses an
  ASID with a different root. A direct-mapped ASID→satp shadow means an ASID
  that is still bound to the same root (and was seen before) switches without
  a shootdown; a first use or collision flushes safely.

## Run

From the repository root, with the toolchain and Chisel cache in place:

```sh
tests/cp/run.sh
tests/cp/run_ctx.sh
```

The script elaborates `hw/build/rtl-cp/CommandProcessor.sv` through
`aurora.CommandProcessorGen` unless `SKIP_RTL=1` is set and the file already
exists, then builds`build/cp_obj_dir/cp_tb` (or
`build/cp_ctx_obj_dir/cp_ctx_tb` for `run_ctx.sh`) with Verilator and runs it.
Both scripts default to `JOBS=2`; export `JOBS` to change the Verilator
compile parallelism. A passing run prints:

```
CP unit test: 0 failure(s), ... cycles, ... mem reqs, 8 launches, 1 raster starts
PASS
```

or for the multi-context bench:

```
CP context test: 0 failure(s), ... cycles, ... mem writes, ... ctx0 active, ... ctx1 active
PASS
```
