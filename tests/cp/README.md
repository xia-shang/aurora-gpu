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

`cp_vm_tb.cpp` is the A1a CP-side unified virtual-memory bench. It serves two
CP memory masters (`io_mem` for translated/physical data and `io_mmuMem` for
page-table line reads) from one backing store and checks:

- legacy context 0 (`ptEnable=0`) stays physical with zero CP-VM requests;
- a ring, DISPATCH descriptor and TIMESTAMP target mapped at VA != PA
  (`ptEnable=1`) execute correctly, while the physical VA alias stays
  untouched;
- two contexts mapping the same VAs through private roots fetch disjoint
  rings/descriptors and write private TIMESTAMP pages; same-ASID root changes
  pulse flush-by-ASID, warm distinct ASIDs switch without a shootdown;
- explicit `flushAsid`/`flush` after a PTE update makes the new mapping
  visible;
- unmapped, non-canonical and permission-denied ring/descriptor/TIMESTAMP
  accesses latch distinct `0x49`/`0x4a`/`0x4b` faults with detailed walker
  code, VA/access/opcode evidence and head preservation, and recover through
  `clearFault`/`reset`;
- the translation request/hit/miss/walk/walk-line/fault counters on
  `io.vmStats`.

`cp_pkt_tb.cpp` is the A1b packet-stream bench. It checks the legacy ring
regression byte/cycle is unchanged, a packet ring with
NOP/DISPATCH/FENCE/DRAW/FENCE/WRITE_REG/TIMESTAMP matching the legacy
launch/raster/ROP/fence/scratch output, multi-packet and line-crossing
sequences, ring wrap-around, a translated VA packet ring (`ptEnable=1`),
simultaneous legacy and packet contexts, and the negative matrix with
precise fault codes/evidence and clearFault/reset recovery (`0x4c` bad type,
`0x4d` bad opcode, `0x4e` zero/oversized/mismatched count, `0x4f` truncated,
`0x50` wrap, `0x51` bad flags, `0x42` non-dword ring alignment). The G6.9c
conditional phase covers `COND_BEGIN`/`COND_END` skip/run/invert, query and
fence progression during skip, nested `0x40`, misaligned predicate `0x54`,
CP-VM-unmapped predicate `0x53` and a translated predicate read that runs the
following DISPATCH.

It also contains the G7.7/A2f mid-grid CP bench: A is preempted at a
workgroup boundary after N workgroups with B interleaved and resumed to
word-exact outputs; the opt-in A2f profile requests a mid-WG checkpoint
(CU handshake, spill base/size/context forwarding, `PREEMPT_STATUS.bit4`,
saved in-flight WG cursor, `checkpointRestore` re-launch on resume, exact
output), and a rejected checkpoint falls back to the default WG-boundary pause
without corrupting output; held-WG watchdog and DRAW command-boundary
negatives remain covered.

`tests/cp/run_overlap.sh` builds and runs `tests/cp/cp_overlap_tb.cpp`, the
A5d.2 CP-level physical graphics/compute overlap bench. With `overlapEnable`
set it parks a DRAW on the graphics engine's controlled fixed-function stage
while independent compute-class commands retire on the second physical
engine (checking independent heads/fences, overlap/both-busy/braid counters
and relative completion order), injects a hazard pulse to verify both contexts
fault with `0x5f` while preserving their heads and evidence, resets the parked
graphics context while compute continues unaffected, and injects a parked
rasterizer fault that latches `0x45` only on the parked context. With overlap
disabled the original serial launch/raster/ROP path is exercised unchanged.

`tests/cp/run_copy.sh` builds and runs `tests/cp/cp_copy_tb.cpp` (A5b/A5c
bounded COPY/FILL engine and CP integration). It covers physical legacy
COPY/FILL word/byte patterns, zero-length no-op, line-crossing boundaries,
byte-granular unaligned COPY/FILL with odd lengths and sentinels,
deterministic overlapping memmove COPY in both directions, the 64 KiB bound,
strict no-overlap `0x59` rejection and `clearFault` recovery, the
descriptor/argument/list fault matrix (`0x57`/`0x58`/`0x59`) plus
unknown-opcode `0x40`, packet COPY/FILL/list framing and counters, 4/16-entry
scatter-gather COPY/FILL lists with `COPY_LIST_*` head/tail/count/status/bytes
evidence, and CP-VM translated cross-page COPY/FILL/list execution plus
`0x4a` descriptor-list, `0x5a` source and `0x5b` destination translation
faults with detailed walker evidence and `copyStats` counters.

A5d's asynchronous COPY/FILL/list DMA engine is separate from the CP command
engine (`hw/src/main/scala/aurora/DmaEngine.scala`): its directed full-RTL test
is `tests/run_dma_async_sim.py` (CTest `dma_async_rtl`), with independent model
tests in `tests/test_dma_async.py`. It exercises a host-configured physical
ring/CQ with a dedicated top-level memory master, concurrent compute overlap,
completion records/fence/IRQ/fault evidence and abort/wipe/reset recovery.

## Run

From the repository root, with the toolchain and Chisel cache in place:

```sh
tests/cp/run.sh
tests/cp/run_ctx.sh
tests/cp/run_preempt.sh
tests/cp/run_vm.sh
tests/cp/run_pkt.sh
tests/cp/run_copy.sh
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

For the packet bench:

```
CP packet test: 0 failure(s), ... cycles, ... packets, ... payload dwords, ... faults
PASS
```
