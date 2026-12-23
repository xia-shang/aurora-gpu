# Aurora Command Processor ABI

Status: **integrated into `AuroraTop` and the RV32I SoC, verified in
Verilator**. This document is normative for `CommandProcessor`, `DrawEngine`,
the command ring and the descriptors. `AuroraTop` instantiates the CP and the
RV32I firmware drives it through BAR0; see §9 for the MMIO map and wiring.

**G7 multi-ring slice.** The CP now holds four hardware ring contexts
(`AuroraConfig.cpContexts = 4`). Each context owns its own ring
base/size/head/tail, doorbell tail, fence sequence/ack, IRQ status/mask,
fault latch and debug scratch. A scheduler picks a runnable context at every
command boundary: strict 2-bit priority first, round-robin among equal
priorities. Context 0 keeps the pre-G7 single-ring register meaning, so the
bring-up driver/firmware ABI is unchanged. Contexts 1..3 are reached through
the per-context CSR bank in §9.4 (host) or `CP_CTX_SEL` (MCU, §10 of
[`11-gpu-mcu.md`](11-gpu-mcu.md)).

**G7.2 first increment.** Each hardware context now owns a GPU page-table
record (satp root/MODE/ASID, translation enable and a software VMID tag). The
CP muxes the active context's record onto the CU MMUs before that context's
first command can launch, and pulses flush-by-ASID when an incoming context
reuses the same ASID with a different root. Two contexts can map the same GPU
virtual address to different physical pages; context 0 resets to the legacy
`ptEnable=0` physical-address ABI. The record is programmed through the
`CP_CTX_PT_*` registers (§9.4) or the MCU aperture; the end-to-end proof is the
`--ring-multi` SoC stage that runs the same vecadd kernel over the same VAs in
two contexts with private page tables.

G7.7 adds **mid-grid (workgroup-boundary) preemption for compute DISPATCH**
with a per-context save/restore record (§9.6). A DISPATCH may stop after its
current workgroup retires; the next workgroup index and the validated
descriptor are saved, another context runs, and the grid resumes with the same
workgroup sequence. It is deliberately not register-file- or
mid-instruction preemption, and graphics DRAW remains command-boundary.

**A2f bounded mid-workgroup checkpoint/restore (opt-in profile).** The
per-context `CP_CTX_PREEMPT` request can, when the A2f profile is enabled for
that context, stop a `DISPATCH` inside its in-flight workgroup: the CU
quiesces at a safe instruction boundary, drains outstanding memory, rejects
unsupported states loudly, or spills the full SIMT architectural state plus
the touched shared-memory words through a real 64-byte-line memory master into
the context's configured GPU/system-memory window. The CP latches whether the
saved cursor is the in-flight workgroup (`CP_CTX_PREEMPT_STATUS.bit4`) and
re-launches that same workgroup on resume with `checkpointRestore`; the CU
restores GPRs, predicates, masks/divergence/PC, workgroup/thread metadata and
active LDS before execution continues. The reset default profile is off, so
the G7.7 WG-boundary path, graphics DRAW command-boundary fallback and every
default cycle contract are unchanged. The disjoint `A2F_*` host window
(`0x1f80..0x1fff`) holds per-context spill base/size, checkpoint/restore
counters, precise metadata and rejection/fault evidence; details and the
memory side-effect contract are in §9.6.

**A1a command-processor virtual memory.** The per-context page-table record
now also drives a CP-side Sv39 translation unit (`CpVMU`, §1.2.1 and §9.7).
When a context has `ptEnable=1`, ring header fetches, descriptor reads and
`TIMESTAMP` writes use virtual addresses from that context's page table; the
page-table walker has its own memory master joined to the shared L2 path in
`AuroraTop`. Context 0 still resets to `ptEnable=0` and the legacy physical
copy, so existing ring drivers, firmware and tests keep their address ABI
unchanged. The concept/phase reference is
[`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md) (A1a).

**A4a/A1e graphics memory translation.** The per-context page-table record
now also drives the DrawEngine/ROP graphics memory path: when the active
context has `ptEnable=1`, rasterizer vertex/fragment/count traffic, ROP
framebuffer/colour/depth/stencil/resolve/clear/query traffic and
primitive-assembler index/vertex/triangle/TV/count traffic translate through
the active context's Sv39 `satp` (or the opt-in shared GPU hierarchy). The
legacy physical path (`ptEnable=0`, reset default) and the legacy host
graphics path (`MMU_ENABLE=0`) bypass the translator with zero latency.
Detailed graphics fault evidence is in `GFX_VM_*` (`0x1f00..0x1f37`) and a
graphics page fault latches CP fault `0x5c`; see §1.2.1, §5, §7, §9.12 and
[`mmu-integration.md`](mmu-integration.md) §3.8.

**A1b additive packet-stream ring.** Each hardware ring context has a
framing mode bit (`CP_CTX_RING_MODE`, reset 0 = the legacy 16-byte command
ring). Setting it selects Aurora's own type-3-style packet stream (§2.1): a
32-bit header (`type`/payload `count`/`opcode`) followed by payload dwords.
The legacy ring, its 16-byte alignment, its fault codes and the reset default
are unchanged. The packet stream currently ports NOP, DISPATCH, DRAW, COPY,
FILL, FENCE, WAIT, TIMESTAMP, WRITE_REG, QUERY_BEGIN/END, COND_BEGIN/END and
WAIT_OTHER onto the same descriptor/execution paths, with
precise packet validation faults (`0x4c..0x51`), CP-VM translation of packet
header/payload lines when `ptEnable=1`, a capability/version window
(`CP_PKT_*`, §9.8) and host-side packet-builder helpers
(`tests/packet_builder.py`, `tests/cp/cp_pkt_tb.cpp`). Indirect command
buffers inside packets, dedicated queue engines and an MCU firmware packet
producer are not implemented yet.

**A2 firmware queue scheduler (first increment).** Scheduling policy moved
additively into the GPU MCU firmware: eight hardware queue descriptors live in
MCU SRAM (ring base/size, legacy or packet framing, priority, VMID/page-table
root, fence sequence, owner, state) and are submitted through the scheduler
service mailbox (`0x40..0x47`). The firmware validates each descriptor,
programs the selected CP hardware context (`CP_CTX_*`, including the new
firmware-side `CP_CTX_RING_MODE` at MCU offset `0x100` and the existing
per-context page-table record), and dispatches the highest-priority ready
queue. Completion/fence and fault isolation are observed per queue; preemption
uses the existing G7.7 workgroup-boundary `CP_CTX_PREEMPT`/`CP_CTX_RESUME`
mechanism and resumes the saved cursor. The CP command datapath, ring formats
and legacy direct-ring ABI are unchanged. Evidence lives in the host
`MCU_SCHED_*` window `0x1680..0x16af` (see `docs/11-gpu-mcu.md` and
`docs/perf.md`). A1c adds dedicated queue engines and the kernel
command-interface ring; A2b adds bounded time-slicing and host doorbell MMIO
(below); an MCU firmware packet builder remains future work.

**A1c dedicated queue engines and kernel command interface ring.**
Each hardware ring context now has a 2-bit queue-engine class
(`CP_CTX_ENGINE`, reset 0): 0 is the shared/legacy compatibility class that
accepts every pre-A1c command, 1 is the dedicated graphics queue engine
(DRAW plus graphics control/fence/query commands; DISPATCH faults `0x55`) and
2 is the dedicated compute queue engine (DISPATCH plus compute
control/fence/timestamp commands; DRAW and QUERY_BEGIN/QUERY_END fault
`0x55`). Value 3 is reserved and faults `0x56` at schedule time. Two logical
engine schedulers pick runnable contexts per class with priority/RR and a fair
command-boundary arbiter alternates classes when both have work; the shared
single-`DrawEngine` execution resource still serializes one command at a time
(no matching hardware overlap claim). Per-context heads, fences, IRQs,
faults, reset/preempt state and packed/legacy framing remain independent, and
the new `WAIT_OTHER` command (legacy and packet opcode 13) lets one engine
context yield and wait for a fence sequence retired by the opposite engine
class. The CP also exposes a per-engine evidence window (`0x16e0..0x1704`).
The MCU firmware adds a kernel command-interface ring (configured through
service mailbox opcodes `0x70..0x73`, with host evidence at `0x1700..0x173f`)
through which the host submits queue configure/enable/disable/doorbell/
preempt/reset/query control records; firmware owns the queue table and supports
independent active graphics and compute queues per engine class. The direct
4-context CSR ABI and legacy ring remain fully usable. Details are in §6.3,
§9.5, §9.9 and [`11-gpu-mcu.md`](11-gpu-mcu.md) §4.10.

**A2b bounded time-slice quantum and host/user-mode doorbell MMIO.** The MCU
firmware scheduler adds a configurable quantum in MCU clock cycles
(`MCU_CMD_SCHED_QUANTUM`, mailbox `0x48`; reset default 0 = off). With a
nonzero quantum, strict priority still dominates within an engine class: a
higher-priority READY queue preempts the runner at the next safe point, and
equal-priority READY peers are round-robin time-sliced when the running
queue's quantum expires. The preemption request reuses the existing
`CP_CTX_PREEMPT` input: compute DISPATCH pauses at a workgroup boundary with
G7.7 save/restore; DRAW and other commands without a mid-command boundary run
to command completion and report deferred/unsupported preemption, which the
firmware treats as a command-boundary pause before the next ring command.
There is no mid-workgroup/mid-DRAW preemption and no simultaneous execution;
paused queues retain CP contexts (four total). The firmware exposes quantum/
slice/expiry/cycle and command-boundary-fallback counters plus a host/user
doorbell MMIO trigger at `A2B_BASE` `0x1760..0x178f` (`A2B_DOORBELL_RING` =
queue bitmask + engine class + owner token, `A2B_DOORBELL_PENDING` latched
bitmask and accepted/invalid/fault/last evidence). The firmware services
doorbells in its loop, validates queue existence/state/enable/owner/engine,
arms a valid configured queue READY and reports precise rejection reasons;
the mailbox doorbell (`0x41`) and kernel command-interface ring (`0x71` /
record op 4) remain unchanged and functional. Details are in
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1d/§4.8/§4.11 and [`perf.md`](perf.md)
§3.12.

**A2c bounded firmware packet producer and verified boot/update rollback.**
The MCU firmware gains a packet producer mailbox command (`MCU_CMD_PKT_JOB`,
`0x49`) that reads a compact job spec from GPU memory and builds valid A1b
type-3 packet streams (`NOP`/`TIMESTAMP`/`FENCE`, `DISPATCH`/`FENCE` and
`DRAW`/`FENCE`, optional `TIMESTAMP` before `FENCE`; all flags zero, explicit
`FENCE`) plus the complete 64-byte DISPATCH or 128-byte DRAW descriptor in
GPU memory, then installs a packet-mode queue record in its SRAM table and
arms it `READY`. The host never writes packet headers/payloads. The CP
executes these firmware-produced packets through the normal packet path with
word-exact compute/draw outputs and fences equal to the legacy/direct path;
firmware evidence (`A2C_PKT_JOBS/BUILT/DWORDS/LAST/TAIL/HEAD/BASE/BYTES/
FENCE`) and the CP's `CP_PKT_*` counters advance. The bounded job subset and
exact alignment/ring-write layout are in
[`11-gpu-mcu.md`](11-gpu-mcu.md) §4.12. A2c also replaces the checksum-only
update handshake with a real SHA-256 digest gate over the payload (16-word
header with digest words 8..15), persistent A/B slot flags/version/length/
address/digest in MCU-modeled RTL registers that survive firmware reboot, a
monotonic anti-rollback version floor, explicit and failed-boot rollback,
and precise rejection evidence in the `A2C_*` window `0x17a0..0x184f`; see
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1e/§4.7/§4.13. This is a functional
integrity and metadata model, not a hardware root of trust, signature chain,
live SRAM update or NVM/flash persistence claim.

**A2d bounded queue-state persistence and device-memory completion records.**
The queue descriptor table and essential scheduler/queue state now persist
across an MCU reset/reload in eight MCU-surviving RTL slots keyed by queue id
(ring base/size/tail, fence, VM root, state/enabled/owner/priority/mode/engine,
VMID, fault code/dispatch sequence) plus global scheduler enabled/quantum
registers. Firmware saves a slot on every queue mutation; boot restore
validates descriptors, re-arms clean CONFIGURED/READY/DONE/FAULT queues (a
restored READY queue dispatches when persisted scheduler enable is set),
marks in-flight RUNNING/PAUSED/auto-requeued slots `FAULT` with
`MCU_QUEUE_FAULT_RESTORE=0x60` and restore-fault evidence, and clears invalid
records; explicit firmware (`SCHED_PERSIST 0x4a`) and host W1P
(`A2D_PERSIST_CTL 0x1900`) wipe paths clear persisted state. Separately,
firmware writes little-endian completion records through the MCU aperture
into a host-configured GPU-memory ring (`CQ_CONFIG 0x4b` or kernel-ring
`KCMD_OP_CQ_CONFIG=8`; 32-byte canonical record, configurable 32/64-byte
entry stride, base/size/entry validation with loud `MCU_CQ_ERR_*` /
`KCMD_ERR_CQ` faults). Record word 0 is magic `0xA2D0C001`, word 1 packs queue
id/engine/status/flags, word 2 is record sequence, words 3/4 queue fence
low/high, word 5 queue head byte index, word 6 status-specific payload/tag
(CP fault code for FAULT, saved-WG/preempt-status for PREEMPT, old queue state
for RESET, 0 for COMPLETE) and word 7 is zero; exact status/flags, counters and
the host `A2D_*` window `0x1900..0x197f` are specified in
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1f/§4.14. This is a bounded
firmware-written record log plus MCU-reset persistence in model registers, not
a hardware DMA completion queue, completion interrupt, power-fail/flash store
or protected user doorbell.

**A5b/A5c bounded hardware COPY/FILL command engine.** Legacy opcodes
`COPY (3)` and `FILL (4)` and the same packet opcodes are implemented through
a bounded single-outstanding line engine (`CopyEngine.scala`, integrated into
the CP) that uses the CP memory master and, when `ptEnable=1`, the active
context's CP-VM translation (`CP_VM_*` and precise `0x5a`/`0x5b` faults).
Both commands consume a 64-byte descriptor (32-byte aligned address, header
`size=64`). A5c extends A5b with byte-granular addresses and lengths
(0..64 KiB, exact per-byte strobes with no destination read-modify-write),
deterministic overlapping-`memmove` COPY direction (high-to-low when
`dst > src` overlaps, low-to-high otherwise), an explicit strict
no-overlap mode (`0x59`), destination-phase-aligned word/byte FILL patterns,
and scatter-gather/batch list descriptors of 1..16 64-byte entries with
all-or-nothing validation, sequential execution, stop-at-fault semantics and
`COPY_LIST_*` head/tail/count/status/bytes evidence. Validation/argument/
strict-overlap/list faults are precise (`0x57`/`0x58`/`0x59`) with
per-context fault evidence and a disjoint `COPY_*` MMIO evidence window
`0x1e00..0x1e73` (§9.11). Completion follows normal command retirement:
`flags.fence-after`/`irq-on-complete`, explicit `FENCE`/`WAIT`/`WAIT_OTHER`
and per-context `fenceAck`/IRQ/status work unchanged. This is a bounded
synchronous copy/fill command engine, not an asynchronous multi-queue DMA
engine with independent completion queues, cache-policy hints or its own
translation master; true graphics/compute overlap remains future work.

**A5d bounded asynchronous COPY/FILL/list DMA engine.** Separate from the CP
synchronous path, `DmaEngine.scala` instantiates an independent physical
64-byte-line memory master in `AuroraTop` (joined after every existing master
on the shared memory arbiter/L2 path) and a host-visible control/doorbell/
status window at `0x2200..0x22cf` (§9.14). The host stages 64-byte descriptors
in a physical power-of-two ring, writes a completion-ring base/size, enables
`DMA_CTL.bit0` and rings `DMA_DOORBELL` with the new producer tail. The engine
fetches descriptors through its own master (one active descriptor at a time,
strict FIFO), executes byte-exact COPY/FILL/memmove/scatter-gather list
semantics using the same descriptor layout plus DMA opcode bits `mode[9:8]`
(§5.1a), writes one little-endian 32-byte completion record per attempted
descriptor into the completion ring before advancing the ring head, completion
sequence/fence acknowledgement or IRQ status, and counts real overlap cycles
while compute/graphics execution is active. Translation is explicitly not
implemented: requesting it in `DMA_CTL` is rejected loudly with fault `0x5d`
(and descriptor/argument/overlap faults reuse `0x57`/`0x58`/`0x59`;
configuration/doorbell faults use `0x5e`). The default disabled engine emits
no memory/arbiter traffic and leaves every legacy path and cycle contract
unchanged.

**A5d.3 two-queue DMA breadth.** `DmaEngine` now contains two independent
`DmaQueueEngine` contexts sharing the single serialized 64-byte-line master.
Queue 0 retains the legacy `DMA_*` window (`0x2200..0x22cf`) unchanged; queue
1 is reached through a compact 24-register `DMAQ_*` window
(`0x27e0..0x283f`, §9.14a) with independent descriptor/completion-ring
geometry, doorbell/fence/IRQ/fault state and completion records. A fair
descriptor-level round-robin scheduler alternates startable queues; each
queue remains strict FIFO within its ring. One descriptor executes globally at
a time (serialized physical data path, so no queue-vs-queue line race), a
latched fault halts only that queue while the other continues, and the legacy
queue window's active/overlap counters remain engine-wide. Queue 1 uses the
same physical-only COPY/FILL/list semantics and fault codes; translation
rejection remains loud (`0x5d`).

### 9.16 A2h protected queue doorbell and message-interrupt window (`0x24e0..0x253f`)

The 24-register `A2H_*` window occupies the assigned disjoint reservation
`0x24e0..0x253f` and is served by the top-level `ProtectedDoorbell` engine
(`ProtectedDoorbell.scala`) with a dedicated line master appended after the
DMA master. Reset state is disabled, masked (`A2H_MSI_MASK=3`), zero pending
and zero accepted/delivered; default builds therefore emit no added
memory/arbiter traffic and keep all legacy cycle contracts. It is not part of
`PERF_CTL.clear`.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x24e0` | `A2H_CAP` | RO | `0x0007_0801`: version 1, 8 queue slots, owner validation, message interrupt, external IRQ event source |
| `0x24e4` | `A2H_CTL` | RW/W1P | bit0 doorbell enable, bit1 MSI delivery enable, bit2 W1P clear fault latch/evidence; reserved bits reject `0x68` |
| `0x24e8` | `A2H_STATUS` | RO | bit0/1 enables, bit2 any armed, bit3 any pending, bit4 pending waiting, bit5 write busy, bit6 fault latched, bit7 unmasked pending IRQ line |
| `0x24ec` | `A2H_FAULTS` | RO | cumulative faults |
| `0x24f0` | `A2H_LAST_FAULT` | RO | `[7:0]` code, `[15:8]` source, `[23:16]` qid, `[31:24]` detail/reason |
| `0x24f4`/`0x24f8` | `A2H_FAULT_ADDR_LO/HI` | RO | fault address evidence |
| `0x24fc` | `A2H_FAULT_DATA` | RO | offending doorbell/config word |
| `0x2500` | `A2H_Q_SEL` | RW | selected queue 0..7 |
| `0x2504` | `A2H_Q_BASE_LO` | RW | selected queue base `[31:0]` (locked while armed) |
| `0x2508` | `A2H_Q_SIZE` | RW | ring size bytes, power of two 64..65536 (locked while armed) |
| `0x250c` | `A2H_Q_OWNER` | WO | 8-bit owner key; reads 0; locked while armed |
| `0x2510` | `A2H_Q_ATTR` | RW | `[1:0]` engine 0/1/2 (3 rejects), `[31:24]` base `[39:32]`, other bits reserved; locked while armed |
| `0x2514` | `A2H_Q_ARM` | W1P | bit0 arm/configure, bit1 disarm; reserved/mutually exclusive bits reject; reads 0 |
| `0x2518` | `A2H_Q_STATE` | RO | `[0]` armed, `[1]` tail valid, `[3:2]` engine, `[7:4]` generation, `[15:8]` last doorbell reason, `[31:16]` last accepted tail |
| `0x251c` | `A2H_DB_RING` | W | `[3:0]` qid, `[7:4]` generation, `[15:8]` owner, `[31:16]` tail bytes; reads 0 |
| `0x2520` | `A2H_DB_ACCEPTED` | RO | accepted doorbells |
| `0x2524` | `A2H_MSI_ADDR_LO` | RW | target `[31:0]` (4-byte aligned, nonzero, `< 0x1000_0000`; busy writes reject) |
| `0x2528` | `A2H_MSI_ADDR_HI` | RW | must be 0; wider targets reject `0x68` detail 2 |
| `0x252c` | `A2H_MSI_DATA` | RW | 32-bit message word (busy writes reject) |
| `0x2530` | `A2H_MSI_MASK` | RW | bits `[1:0]` per-source mask (1 = masked), reset 3; reserved bits reject |
| `0x2534` | `A2H_MSI_PENDING` | RO | sticky pending bits: bit0 doorbell accepted, bit1 fault or rising device-IRQ edge |
| `0x2538` | `A2H_MSI_ACK` | W1P | bits `[1:0]` acknowledge pending/sent; busy or reserved bits reject; reads 0 |
| `0x253c` | `A2H_MSI_DELIVERED` | RO | completed message memory writes |
| `0x2540` | `A2H_END` | — | end of window |

Fault codes: doorbell `0x61` disabled, `0x62` bad queue, `0x63` not armed,
`0x64` stale generation, `0x65` owner mismatch, `0x66` bad tail (source 0,
detail = reason 1..6, qid raw 4-bit field, address = target queue base, data =
raw doorbell word); queue config `0x67`, source 1, detail 1 bad selector,
2 reserved bits, 3 locked/armed, 4 bad base, 5 bad size, 6 bad engine,
7 owner zero, 8 bad arm bits, 9 already armed; message config `0x68`, source
2, qid `0xf`, detail 1 reserved bits, 2 bad address, 3 busy, 4 enable without
address. Faults set pending bit1, update only the addressed queue's
last-reason byte (doorbell faults), preserve cumulative faults, and never
block valid traffic on other queues. A message write is a single 64-byte line
write with one 4-byte word strobe to the exact validated target address; one
write is issued per pending/mask/ack episode (new events coalesce until ack),
and unmasked pending also drives the top-level `io.irq` line as a level view.
Precise semantics and honest boundaries are in
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1i/§4.17; evidence is the model suite
`tests/test_protected_doorbell.py` and full-RTL differential
`tests/run_a2h_protdoor_sim.py` (CTest `a2h_protdoor_rtl`). The bounded
multi-vector extension is in §9.18.

### 9.17 A5d.2 physical graphics/compute overlap window (`0x2360..0x23bf`)

The 24-register `A5D2_*` window uses only the assigned disjoint reservation
after the A5d DMA window (`0x2200..0x22cf`) and before the planned ASTC2
window (`0x23c0..0x241f`); `tests/test_host_regs.py` checks the disjointness
and the `sim/main.cpp` constants. Its runtime enable resets clear, so the
default build and every legacy cycle contract are unchanged. While enabled,
the graphics queue context (`engine` 0/1) runs `DRAW` on the original
`DrawEngine`; when that engine reaches the fixed-function raster/early-Z/ROP
states its command is parked with its ring head/fence unretired, and the CP
schedules only dedicated compute-class (`engine=2`) contexts on a second
physical `DrawEngine`. The two engines share the top's single launch/wgDone
port through a one-outstanding tagged arbiter (strictly in-order per engine,
round-robin when both request). Compute commands retire and advance their own
heads/fences while the graphics command remains parked (braided timeline),
and `sParkFinish` restores/finalizes the parked graphics command with normal
DRAW fencing and fault evidence. Only one graphics command can be parked at a
time; shared/legacy contexts are not scheduled during a park, and a parked
command is outside the per-context hang-watchdog counter until it finalizes
(use the bounded OB/command timeouts or reset for recovery). Resetting the
parked graphics context abandons only that park and aborts its engine; the
active compute context is unaffected.

A bounded same-line write monitor in `AuroraTop` observes committed 64-byte
line writes from the CU data masters versus the rasterizer/ROP graphics
masters while a graphics command is parked and overlap is enabled. CU writes
are attributed to the compute pipeline only when the compute engine owns the
current CU launch (`overlapStats.computeLaunch`); otherwise (graphics VS/FS
shader writes during the parked DRAW) they count on the graphics side. It
keeps the last four written lines per pipeline and, on a same-line write
collision, raises a one-cycle hazard pulse: the parked graphics context and
any currently active overlapping compute context latch fault `0x5f` with the
colliding line address in their fault evidence (`access=2`), both heads are
preserved, both engines abort and the park clears (a compute command that
already retired before the collision has advanced its head normally and is
not retroactively faulted). The monitor is
bounded: read/write races, more than four distinct lines, DMA traffic and
cache-line ownership/coherence are not tracked; hosts use disjoint output
ranges or explicit fences/submission ordering unless they intend the hazard
path. `A5D2_CTL.bit1` clears counters/hazard/reject evidence while idle.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x2360` | `A5D2_CAP` | RO | `[7:0]` version 1, `[15:8]` physical pipelines 2, `[23:16]` queue contexts 2, `[31:24]` hazard guard 1 = `0x01020201` |
| `0x2364` | `A5D2_CTL` | RW/W1P | bit0 enable overlap (idle write only); bit1 W1P clear counters/evidence/hazard latch (idle only); bits `[31:2]` reserved reject (`0x5f`) |
| `0x2368` | `A5D2_STATUS` | RO | bit0 enabled, bit1 graphics DRAW parked, bit2 graphics fixed-function active, bit3 graphics engine busy, bit4 compute engine busy, bit5 hazard latched, bit6 overlap cycles observed, bit7 config reject latched |
| `0x236c` | `A5D2_REJECTS` | RO | rejected control/read-only writes |
| `0x2370` | `A5D2_FAULT` | RO | `[7:0]` last overlap fault/reject code (`0x5f`) |
| `0x2374` | `A5D2_LAST_REJECT` | RO | `[3:0]` reject detail: 1 reserved CTL bits, 2 CTL write while CP busy/parked, 3 write to read-only/reserved A5D2 register |
| `0x2378` | `A5D2_PARKS` | RO | graphics commands parked |
| `0x237c` | `A5D2_PARKED_CYCLES` | RO | cycles a graphics command was parked |
| `0x2380` | `A5D2_GFX_FIXED_CYCLES` | RO | parked cycles in the fixed-function stage |
| `0x2384` | `A5D2_OVERLAP_CYCLES` | RO | parked fixed-function cycles with the compute engine busy |
| `0x2388` | `A5D2_BOTH_BUSY_CYCLES` | RO | cycles both physical engines busy (including launch waits) |
| `0x238c` | `A5D2_BRAID_RETIRED` | RO | compute-class commands retired while a graphics command was parked |
| `0x2390` | `A5D2_HAZARD_COUNT` | RO | overlapping same-line write hazard events |
| `0x2394`/`0x2398` | `A5D2_HAZARD_LINE_LO/HI` | RO | colliding 64-byte line address (aligned) |
| `0x239c` | `A5D2_LAST_PARK_CTX` | RO | last parked graphics context id |
| `0x23a0` | `A5D2_LAST_PARK_OPCODE` | RO | last parked opcode (`DRAW=2`) |
| `0x23a4..0x23bc` | reserved | RO | zero |
| `0x23c0` | `A5D2_END` | — | end of window |

Evidence: CP-level bench `tests/cp/run_overlap.sh`; independent model
`tests/overlap.py` / `tests/test_overlap.py`; full-RTL differential
`tests/run_a5d2_overlap_sim.py` (CTest `a5d2_overlap_rtl`); see
`docs/06-verification.md` §9.

### 9.18 A2h.2 bounded multi-vector message-interrupt window (`0x26c0..0x271f`)

The 24-register `A2H_MV_*` window occupies the assigned disjoint free
reservation `0x26c0..0x271f`; `tests/test_host_regs.py` pins every offset,
disjointness from `0x24e0..0x253f` and all other windows, and the
`sim/main.cpp` constants. It is served by the same top-level
`ProtectedDoorbell` engine and shares its deterministic legacy-priority line
master (no extra arbiter slot/block ABI). Reset state is disabled and masked
(`A2H_MV_CTL=0`, `A2H_MV_VEC_ENABLE=0`, `A2H_MV_VEC_MASK=0xff`,
`A2H_MV_SRC_MASK=0x3ff`, zero pending/delivered); the legacy `A2H_*`
single-vector window, A2b firmware doorbell and every default cycle contract
are unchanged. It is not part of `PERF_CTL.clear`.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x26c0` | `A2H_MV_CAP` | RO | `0x070a_0801`: version 1, 8 vectors, 10 sources, feature flags 0x07 |
| `0x26c4` | `A2H_MV_CTL` | RW/W1P | bit0 engine enable, bit1 W1P clear fault latch/evidence; `[31:2]` reserved reject `0x69`/detail 1 |
| `0x26c8` | `A2H_MV_STATUS` | RO | bit0 enable, bit1 any vector enabled, bit2 any pending, bit3 eligible waiting, bit4 write busy, bit5 fault latched, bit6 unmasked pending IRQ line |
| `0x26cc` | `A2H_MV_FAULTS` | RO | cumulative multi-vector faults |
| `0x26d0` | `A2H_MV_LAST_FAULT` | RO | `[7:0]` code `0x69`, `[15:8]` source 3, `[23:16]` vector/raw id, `[31:24]` detail |
| `0x26d4`/`0x26d8` | `A2H_MV_FAULT_ADDR_LO/HI` | RO | fault evidence address |
| `0x26dc` | `A2H_MV_FAULT_DATA` | RO | offending configuration word |
| `0x26e0` | `A2H_MV_VEC_SEL` | RW | selected vector 0..7; invalid selector rejects detail 4 |
| `0x26e4` | `A2H_MV_VEC_ADDR_LO` | RW | selected vector target `[31:0]` (4-byte aligned, nonzero, `< 0x1000_0000`; busy/bad writes reject) |
| `0x26e8` | `A2H_MV_VEC_ADDR_HI` | RW | must be 0 (wider targets reject detail 2); reads 0 |
| `0x26ec` | `A2H_MV_VEC_DATA` | RW | selected vector 32-bit data word (busy writes reject) |
| `0x26f0` | `A2H_MV_VEC_ENABLE` | RW | bits `[7:0]` per-vector enable, reset 0; enabling a vector without a valid target rejects detail 5; reserved bits reject |
| `0x26f4` | `A2H_MV_VEC_MASK` | RW | bits `[7:0]` per-vector mask (1 = masked), reset `0xff`; reserved bits reject |
| `0x26f8` | `A2H_MV_VEC_PENDING` | RO | bits `[7:0]` sticky per-vector pending |
| `0x26fc` | `A2H_MV_VEC_ACK` | W1P | bits `[7:0]` W1C pending/sent; busy or reserved bits reject; reads 0 |
| `0x2700` | `A2H_MV_VEC_DELIVERED` | RO | selected vector delivered count |
| `0x2704` | `A2H_MV_VEC_STATE` | RO | selected vector `[0]` enable, `[1]` mask, `[2]` pending, `[3]` sent |
| `0x2708` | `A2H_MV_SRC_ROUTE` | RW | ten packed 3-bit source->vector routes in `[29:0]`; `[31:30]` reserved reject |
| `0x270c` | `A2H_MV_SRC_MASK` | RW | bits `[9:0]` per-source mask (1 = masked), reset `0x3ff`; reserved bits reject |
| `0x2710` | `A2H_MV_DELIVERED_TOTAL` | RO | total completed vector message writes |
| `0x2714` | `A2H_MV_LAST_VEC` | RO | bit3 valid, `[2:0]` last delivered vector |
| `0x2718` | `A2H_MV_LAST_SOURCE` | RO | bit16 valid, `[10:8]` routed vector, `[3:0]` source id |
| `0x271c` | `A2H_MV_RESERVED` | RO | reserved zero |
| `0x2720` | `A2H_MV_END` | — | end of window |

Sources: 0..7 accepted protected doorbells per queue slot, 8 any legacy or
multi-vector fault pulse, 9 rising edge of the existing device IRQ line
(including A2g HWCQ/EVQ completion IRQ paths). An unmasked source pulse sets
its routed vector's sticky pending bit (masked sources are ignored; unmasking
does not replay); `MV_VEC_ACK` clears pending/sent per vector. With
`MV_CTL.bit0` set the engine delivers the lowest-index eligible vector
(pending, enabled, unmasked, not sent) as a real 64-byte-line write with one
4-byte word strobe, incrementing per-vector/total counters and `LAST_VEC`;
legacy single-vector delivery has priority when both are eligible and the
master holds one write at a time. Fault code `0x69`, source 3: detail 1
reserved bits, 2 bad address/high word, 3 busy, 4 invalid vector, 5 enable
without valid address. Precise semantics/honest boundary are in
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1j/§4.18; evidence is the model
`tests/multi_vector_irq.py`, model tests `tests/test_multi_vector_irq.py`
and full-RTL differential `tests/run_a2h2_mvec_sim.py` (CTest
`a2h2_mvec_rtl`).

Still target, not in this slice: a shared GPU MMU/TLB hierarchy across
engines (A1d is opt-in), two-stage (first-level/second-level) translation,
exact per-device shootdown outside the bounded invalidation protocol
(`docs/mmu-integration.md` §10), a PCIe-class page-request path, a translated/
multi-queue asynchronous DMA/copy engine with barriers and cache-policy hints
(A5d lands a bounded physical single-ring async DMA engine with completion
records/fences/IRQ and compute overlap), scanout translation,
hardware completion queues, full per-process hardware-protected per-user
doorbells and multi-vector message interrupts (A2h adds a bounded
hardware-validated owner/generation doorbell table and single message vector;
A2h.2 adds a bounded eight-vector, ten-source routing table), packet indirect
buffers, a general
multi-job packet encoder, a hardware root of trust/secure boot, and
instruction/warp/triangle preemption or full context save/restore of
RF/shared/scores. Rasterizer/ROP/primitive-assembler graphics
traffic is now covered by the per-context/shared graphics translator
(A4a/A1e, §9.12). The policy and remaining work are in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#g7--front-end-contexts-preemption-and-firmware).

Files:

- `hw/src/main/scala/aurora/CommandProcessor.scala` — ring, command decode,
  per-context ring/scheduler state, descriptors, fences, IRQ, timestamp,
  watchdog, COPY/FILL decode/adaptation/evidence, memory master.
- `hw/src/main/scala/aurora/CopyEngine.scala` — bounded COPY/FILL descriptor
  constants and single-outstanding memmove/byte-granular line engine.
- `hw/src/main/scala/aurora/DrawEngine.scala` — DISPATCH and
  VS→raster→FS→ROP sequencing.
- `hw/src/main/scala/aurora/ProtectedDoorbell.scala` — A2h hardware-validated
  queue doorbell table and single-vector message-interrupt engine.
- `hw/src/main/scala/aurora/GfxMemTranslator.scala` — top-level graphics
  memory Sv39 translator for rasterizer/ROP/primitive-assembler line ports,
  with `GFX_VM_*` counter/fault evidence and optional shared-MMU client.
- `hw/src/main/scala/aurora/CommandProcessorGen.scala` — elaboration to
  `CommandProcessor.sv`.
- `hw/src/main/scala/aurora/GfxVmGen.scala` — elaboration of the standalone
  `GfxMemTranslator` for `tests/gfx_vm/`.
- `tests/cp/cp_tb.cpp` — legacy single-ring Verilator bench on context 0
  (64 KiB memory model, fake launch/CU, rasterizer and ROP).
- `tests/cp/cp_ctx_tb.cpp` — G7 multi-context Verilator bench: independent
  heads/fences, priority/preemption, per-context fault isolation/reset.
- `tests/cp/cp_vm_tb.cpp` — A1a CP-VM Verilator bench: remapped Sv39
  ring/descriptor/TIMESTAMP, two-context isolation, TLB/flush-by-ASID,
  precise faults and translation counters.
- `tests/cp/cp_pkt_tb.cpp` — A1b packet-stream Verilator bench: legacy
  byte/cycle regression, packet/legacy output equivalence, multi-packet,
  line-crossing and ring-wrap sequences, translated VA packet ring,
  mixed-mode contexts and the packet fault/recovery matrix.
- `tests/cp/cp_copy_tb.cpp` — A5b/A5c COPY/FILL Verilator bench: physical
  byte-granular/memmove/overlap/zero/boundary, scatter-gather lists and list
  negative matrix, packet framing and CP-VM translated per-entry transfers/
  faults (`0x4a`/`0x5a`/`0x5b`).
- `tests/copy_engine.py`, `tests/test_copy_engine.py` — host Python reference
  model and unit tests for descriptor validation/fault priority, line chunks
  and word-exact COPY/FILL semantics.
- `tests/run_copy_sim.py` — A5b/A5c full-RTL COPY/FILL system test.
- `tests/run_copy_sg_sim.py` — A5c full-RTL byte-granular/memmove/list/CP-VM
  list system test (`copy_sg_rtl`).
- `tests/run_copy_fw_sim.py` — A5c firmware COPY/FILL packet-producer test
  (`copy_fw_rtl`).
- `hw/src/main/scala/aurora/DmaEngine.scala` — A5d bounded asynchronous
  COPY/FILL/list DMA engine (independent physical line master, host ring/CQ
  registers, completion record writer, fence/IRQ/overlap/fault evidence).
- `tests/dma_async.py` and `tests/test_dma_async.py` — independent Python
  model of DMA descriptor validation/execution/completion records.
- `tests/run_dma_async_sim.py` — A5d full-RTL host-doorbell DMA system test
  (`dma_async_rtl`): concurrent compute overlap, byte-exact dumps, completion
  records, negative matrix, abort/disable/wipe/reset/recovery.
- `tests/cp/cp_overlap_tb.cpp` and `tests/cp/run_overlap.sh` — A5d.2
  CP-level overlap bench: parked graphics DRAW braided with independent
  compute commands, overlap counters/fences, injected hazard fault matrix,
  parked reset isolation and parked rasterizer fault evidence.
- `tests/overlap.py` and `tests/test_overlap.py` — independent Python
  scheduler/hazard/control model and unit tests for A5d.2.
- `tests/run_a5d2_overlap_sim.py` — A5d.2 full-RTL graphics/compute overlap
  system test (`a5d2_overlap_rtl`): real triangle DRAW + real vecadd
  DISPATCHes, independent head/fence/byte-exact outputs, overlap counters,
  same-line write hazard negative and A5D2 control reject matrix.
- `tests/packet_builder.py` — host-side reference builder for packet headers
  and payloads (used by `tests/run_packet_sim.py`).

The CP's own ring/descriptor/TIMESTAMP requests use **logical addresses**
that are translated by the CP-side Sv39 unit when the active context has
`ptEnable=1` (A1a, §1.2.1); when `ptEnable=0` the unit is bypassed and the
legacy physical-address ABI is used with no added latency. The same
per-context page-table record is also applied to the CU MMUs (G7.2), so a
context's CP metadata and its launched kernel share one virtual address
space.

## 1. Top-level interfaces

`CommandProcessor` has one clock and one synchronous active-high reset, plus
the following ports.

### 1.1 Host-visible configuration and status

The `rings` port is a `Vec(cpContexts)` of `CpRingConfig`; every row below is
instantiated once per context and has no cross-context side effect.

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `rings[i].enable` | in | 1 | Gate for starting new commands from context `i`; in-flight commands finish |
| `rings[i].base` | in | `addrBits` (40) | Byte address of the ring; must be 64-byte aligned |
| `rings[i].size` | in | 32 | Ring size in bytes; power of two, at least 64 |
| `rings[i].tail` | in | 32 | Per-context doorbell / producer byte offset; 16-byte aligned |
| `rings[i].fenceSeq` | in | 64 | Host fence sequence for context `i`; sampled on DRAW and `flags.fence-after` |
| `rings[i].irqMask` | in | 4 | Per-bit IRQ mask for context `i` |
| `rings[i].priority` | in | 2 | Strict scheduler priority, 3 highest; ties are round-robin |
| `rings[i].preempt` | in | 1 | Preempt request: for a DISPATCH stop after the current workgroup drains (G7.7); other commands finish at their command boundary. The context is skipped until cleared |
| `rings[i].reset` | in | 1 | Clear context `i`'s head/fence/IRQ/fault/scratch (and abort its in-flight command) |
| `rings[i].clearFault` | in | 1 | Clear context `i`'s fault and resume it at the saved head |
| `rings[i].irqClear` | in | 1 | Clear context `i`'s sticky `irqStatus` (one-cycle pulse or level) |
| `rings[i].packetMode` | in | 1 | A1b framing mode: 0 = legacy 16-byte command ring (reset default), 1 = packet stream (§2.1) |
| `rings[i].engine` | in | 2 | A1c queue-engine class: 0 shared/legacy (reset default), 1 dedicated graphics, 2 dedicated compute; 3 reserved and faults `0x56` |
| `rings[i].ckptEnable` | in | 1 | A2f opt-in mid-WG checkpoint profile for context `i` (default 0: G7.7 workgroup-boundary path unchanged) |
| `rings[i].ckptSpillBase` | in | `addrBits` (40) | A2f spill window base; 64-byte aligned, checked by the CU configuration validator |
| `rings[i].ckptSpillSize` | in | 32 | A2f spill window budget in bytes; must hold the fixed state region plus padded touched-LDS bytes |
| `ringStatus[i].head` | out | 32 | Consumer byte offset written back for context `i`; free-running |
| `ringStatus[i].fenceAck` | out | 64 | Monotonic completed-fence sequence for context `i` |
| `ringStatus[i].irqStatus` | out | 4 | Sticky IRQ status for context `i`, see §7 |
| `ringStatus[i].busy` | out | 1 | Context `i` is executing a command right now |
| `ringStatus[i].fault` | out | 1 | Sticky fault for context `i`; only that context stops |
| `ringStatus[i].faultCode` | out | 8 | Fault code for context `i`, see §7 |
| `ringStatus[i].enable` | out | 1 | Echo of the configuration enable bit |
| `ringStatus[i].pending` | out | 1 | `head != tail` (producer doorbell) |
| `ringStatus[i].active` | out | 1 | The scheduler owns context `i` for the current command |
| `irq[i]` | out | 1 | `(irqStatus[i] & irqMask[i]) != 0` |
| `busy` | out | 1 | Any context is executing a command |
| `activeCtx` | out | `log2(cpContexts)` | Context that owns the in-flight command (diagnostics) |
| `clockCount` | in | 64 | Timestamp source for the `TIMESTAMP` command |
| `scratch[i]` | out | 8 × 32 | Per-context debug registers writable by `WRITE_REG` |

There is intentionally **no AXI/MMIO bus** here. An integrator maps these
ports onto its existing 32-bit host register file (or a simple
`write/addr/wdata/rdata` CSR interface) and exposes `irq` to the interrupt
controller. `fenceSeq`/`fenceAck` are 64-bit because the command payload is
64-bit; a 32-bit CSR file can use two adjacent registers and must zero-extend
the upper half.

### 1.2 Memory master

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `mem.req.valid` | out | 1 | One 64-byte line request |
| `mem.req.bits.write` | out | 1 | 1 = write, 0 = read |
| `mem.req.bits.addr` | out | 40 | Byte address (line-aligned for reads) |
| `mem.req.bits.data` | out | 512 | Write data, low byte at `addr` |
| `mem.req.bits.strb` | out | 64 | Byte strobes, `strb[i]` applies to `addr+i` |
| `mem.req.bits.id` | out | 4 | Always 0 |
| `mem.resp.valid` | in | 1 | Response for the outstanding request |
| `mem.resp.bits.data` | in | 512 | 64-byte line |
| `mem.resp.bits.id` | in | 4 | Ignored |
| `mem.resp.ready` | out | 1 | Always 1 |

Exactly one request is outstanding at a time. Header and descriptor reads use
64-byte aligned lines; a descriptor is consumed in 32-byte granules (the low or
high half of the line depending on address bit 5). `TIMESTAMP` writes 8 bytes
with a byte strobe, and requires an 8-byte aligned address whose 8 bytes stay
inside one 64-byte line.

The CP also exposes a second single-outstanding master `mmuMem` of the same
`AuroraMemPort` type (`req.valid/write/addr/data/strb/id`,
`resp.valid/data/id/ready`) for CP-VM page-table line reads. `AuroraTop`
connects it to the same merged arbiter/L2 stream as every other device master,
so walks are ordinary shared memory traffic; the CP never reads page tables
through a host-only shortcut.

### 1.2.1 CP-side page-table translation (A1a)

When the active context has `ptEnable=1`, each logical CP memory access is
translated before the physical `mem` request is issued:

- **Translated accesses:** ring header line fetch (`ringBase + ringOffset`),
  packet header and payload line fetches in packet mode (§2.1), each 32-byte
  descriptor granule (`descriptorAddress + 32*chunk`), the `TIMESTAMP`
  destination, the `QUERY_BEGIN` result address and the `COND_BEGIN`
  predicate address (`payload`) are translated through the active context's
  `satp`
  (MODE/ASID/root, §9.4). The 40-bit logical address is
  zero-extended into the 64-bit Sv39 container, so bit 39 set is
  non-canonical and faults with detailed code 1. The translation preserves the
  12-bit page offset; the line fetch uses the translated aligned line.
- **Walker path:** the CP instantiates the shared Sv39 `MMU` walker/TLB/PWC
  as `CpVMU`, emits PTE line reads on `mmuMem`, and feeds its response back to
  the CP FSM. A walk fault is a normal translated response, not a hang.
- **Privilege and permissions:** CP accesses are supervisor (`user=0`)
  data accesses with `SUM=1`, `MXR=0`, `exec=0`. Reads require `R`; writes
  require `W`; `A` is required for both and `D` for writes; `G` leaves are
  global. `A`/`D` use the same fault-and-software-manage policy as the CU and
  device IOMMUs (the walker never writes a PTE).
- **Legacy default:** context 0 resets to `ptEnable=0`; the CP bypasses the
  translation unit and drives `PA = VA[39:0]` exactly as before, with no
  extra FSM latency. Firmware that writes physical rings/descriptors on
  context 0 keeps working; the MCU aperture already exposes the
  `CP_CTX_PT_*` registers for firmware that wants to program a translated
  context.
- **Graphics path:** the same active-context record is applied to the
  `GfxMemTranslator` enforcement point in front of the rasterizer, ROP and
  primitive-assembler line ports (A4a/A1e). `ptEnable=1` translates
  rasterizer vertex/fragment/count, ROP fragment/colour/depth/stencil/resolve/
  clear/query and assembler index/vertex/triangle/TV/count accesses; `ptEnable=0`
  passes them physically through unaffected. The descriptor's
  `vertex_base`/`frag_base`/`fb_base`/`depth_base`/`count_addr` and the active
  query address are logical virtual addresses in a translated context; the
  `QUERY_BEGIN` zeroing and ROP accumulation both translate the same logical
  query address. VS/FS code and constant-bank addresses follow the existing
  CU MMU path (`useMmu=true`), not this graphics translator. A translation
  fault surfaces as CP fault `0x5c`, with the detailed `GFX_VM_*` record
  described in §9.12.
- **Counters and shootdown:** see §9.7 for the `CP_VM_*` MMIO window and
  `CP_VM_FLUSH`/`CP_VM_FLUSH_ASID` controls; the graphics counters/fault
  record use the `GFX_VM_*` window in §9.12. The same flush controls also
  invalidate the graphics TLB/PWC (and the shared hierarchy when enabled).

### 1.3 Kernel-launch master

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `launch.valid` | out | 1 | A workgroup launch is offered |
| `launch.bits` | out | — | `KernelLaunch`: `codeAddr[32]`, `constAddr[40]`, `wgId[32]`, legacy `gridDim[16]`/`blockDim[10]` totals, per-axis `gridX/Y/Z[16]`, `blockX/Y/Z[10]`, `entryPc[32]` |
| `launch.ready` | in | 1 | Scheduler accepted the launch |
| `wgDone.valid` | in | 1 | A workgroup completed |
| `wgDone.bits.wgId` | in | 32 | Must match the workgroup the engine launched |
| `wgDone.bits.fault` | in | 1 | Workgroup faulted |
| `wgDone.bits.faultCode` | in | 8 | AISA fault code 1–7 |
| `wgDone.ready` | out | 1 | Engine is waiting for a completion |

The CP uses this interface for DISPATCH workgroups, the VS grid and the FS
grid. It launches **one workgroup at a time**: the next launch is issued only
after the previous `WgDone` is accepted. A scheduler that can overlap
workgroups can queue launches outside the CP, but the CP itself is
single-outstanding.

`wgId` is the linear workgroup index within the current grid, starting at 0,
in x-fastest order (`x` then `y` then `z`). The per-axis fields carry the
bounded 3-D shape: each grid axis is 1..65535 with a total product in
1..2^32-1 workgroups, and each block axis is 1..128 with a block product in
1..128 threads. For a legacy 1-D launch the y/z axes are 1, x equals the
legacy total, and `gridDim`/`blockDim` keep that total unchanged. For the VS
stage the existing SIMT core derives `VERTEXID` as
`wgId * blockDim + warp * 32 + lane`, so a VS grid of
`ceil(vertex_count / blockDim)` workgroups covers the vertex range.

### 1.4 Rasterizer control

`raster` is a `RasterCtl` bundle with the `RasterizerIO` field set, excluding
the rasterizer's own memory port:

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `raster.start` | out | 1 | One-cycle start pulse (only when `busy` is low) |
| `raster.vertexBase` | out | 40 | Vertex output buffer base, 64-byte aligned |
| `raster.triCount` | out | 32 | Number of triangles |
| `raster.fragBase` | out | 40 | Fragment buffer base, 64-byte aligned |
| `raster.countAddr` | out | 40 | Address for the final fragment-count store, 4-byte aligned |
| `raster.widthIn` | out | 16 | Viewport width, 1–4096 (`RasterizerIO` hardware name `width`) |
| `raster.heightIn` | out | 16 | Viewport height, 1–4096 (hardware name `height`) |
| `raster.busy` | in | 1 | Rasterizer busy |
| `raster.done` | in | 1 | One-cycle completion pulse |
| `raster.fragCount` | in | 32 | Final covered-fragment count |
| `raster.fault` | in | 8 | 0 none, 1 fragment cap, 2 bad config |

The rasterizer keeps its own `AuroraMemPort` behind the top-level graphics
memory translator (A4a/A1e); the CP only drives control and observes
`fragCount`. In a translated CP context `vertexBase`, `fragBase` and
`countAddr` are virtual addresses; in a physical/legacy context they are
physical. The CP does **not** read `countAddr` back from memory; the fragment
count used for the FS grid and the ROP is the live `fragCount` port value at
`done`.

### 1.5 ROP control

`rop` is a `RopCtl` bundle with the [[ROP]] configuration fields, `start` and
the status outputs, excluding the ROP's memory port:

| Port | Dir | Width | Meaning |
|---|---|---|---|
| `rop.start` | out | 1 | One-cycle start pulse (only when `busy` is low) |
| `rop.fragBase` | out | 40 | Shaded fragment buffer, 64-byte aligned |
| `rop.colorBase` | out | 40 | Color target (`fb_base`), 4-byte aligned |
| `rop.depthBase` | out | 40 | Depth target, 4-byte aligned when depth is enabled |
| `rop.fragCount` | out | 32 | Fragments produced by the rasterizer for this DRAW |
| `rop.widthIn` | out | 16 | Viewport width (hardware name `width`) |
| `rop.heightIn` | out | 16 | Viewport height (hardware name `height`) |
| `rop.depthEnable` | out | 1 | Depth test enable (DRAW `flags` bit 0) |
| `rop.depthWrite` | out | 1 | Depth write enable (bit 1) |
| `rop.depthFunc` | out | 2 | 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER (bits 3:2) |
| `rop.blendMode` | out | 2 | 0 none, 1 src-alpha, 2 additive (bits 5:4) |
| `rop.writeMask` | out | 4 | Per-channel write mask (bits 9:6) |
| `rop.busy` | in | 1 | ROP busy |
| `rop.done` | in | 1 | One-cycle completion pulse |
| `rop.fault` | in | 8 | 0 none, 1 bad config, 2 out-of-range fragment, 3 unsupported config |
| `rop.passed` | in | 32 | Fragments that passed the depth test |
| `rop.queryAddr` | out | 40 | G6.9b active occlusion-query u64 result address (0 = none); driven on the final ROP job only, never on the early-Z pass |

The ROP memory port is likewise behind the top-level graphics translator
(A4a/A1e): `fragBase`, `colorBase`, `depthBase`, `stencilBase`, MRT/resolve
bases, clear targets, early-Z count output and `queryAddr` are translated
per active context when `ptEnable=1` and remain physical otherwise. A
translation fault on any of them returns ROP fault code 4, mapped by
DrawEngine to CP fault `0x5c` and recorded in `GFX_VM_*` (§9.12).

The CP DRAW descriptor drives the legacy 1x path (`samples = 1`, full sample
mask, no resolve). G6.5 fixed-pattern 4x/8x MSAA is selected through the host
MMIO window (`RASTER_SAMPLES 0x0514`, `ROP_SAMPLES 0x0438`,
`ROP_SAMPLE_MASK 0x043c` bits 7:0, `ROP_RESOLVE_BASE 0x0440`,
`ROP_RESOLVE_ENABLE 0x0444`), as used by the ICD SimBackend; the CP path still
programs `samples = 1` when ring control is enabled. The two samples fields
are four bits wide, so 8 is representable; 2x and every count other than
1/4/8 fault instead of silently rendering 1x.

## 2. Ring format

Commands are 16-byte headers in device memory:

```c
struct AuroraCmd {           /* 16 bytes, 16-byte aligned */
    uint32_t opcode;
    uint16_t flags;          /* bit0: fence-after, bit1: irq-on-complete */
    uint16_t size;           /* descriptor bytes for DISPATCH/DRAW, else 0 */
    uint64_t payload;        /* descriptor address or inline value */
};
```

Ring rules:

- Every rule below applies **per context**; from the CP's point of view a
  context is one independent producer/consumer ring.
- `ringBase` is 64-byte aligned; `ringSize` is a power of two and at least 64.
- `ringHead` and `ringTail` are free-running 32-bit **byte offsets**. Only the
  low `log2(ringSize)` bits index into the ring.
- Both pointers are 16-byte aligned. Each command advances the head by 16
  bytes after retirement.
- A command header is read from the 64-byte line containing it; 16-byte
  alignment guarantees that a header never crosses a 64-byte line.
- The host writes context `i`'s tail register to submit; the doorbell is the
  `head[i] != tail[i]` condition. Writing one context's tail never wakes
  another context. The CP writes `head[i]` back only after successful
  retirement of context `i`'s command.
- The host must not overwrite ring entries between `head` and `tail`.
  `(tail - head) > ringSize` is treated as an overrun and faults (`0x42`).
- Descriptors are **not** inline. `payload` is the device address of a
  descriptor; `size` is its byte length. Descriptor addresses are 32-byte
  aligned.
- On a fault only that context's head is not advanced and only that context
  stops; the same command is retried after `clearFault(ctx)`.

### 2.1 Additive packet-stream ring format (A1b)

When `CP_CTX_RING_MODE.bit0 = 1` (or the `rings[i].packetMode` port) for a
context, that context's ring uses Aurora's own packet framing. This is an
additive, opt-in mode: context 0 and every context reset to the legacy
16-byte command ring above, and a legacy context never pays packet-fetch
cycles. The mode is per context; resetting a context clears its runtime
head/fence/fault/scratch state but does not change its framing mode.

A packet is a little-endian 32-bit header followed by `count` little-endian
32-bit payload dwords:

```c
struct AuroraPacketHeader {  /* 32-bit little-endian */
    uint32_t opcode   : 16;  /* bits [15:0]  */
    uint32_t count    : 14;  /* bits [29:16] payload dwords */
    uint32_t type     : 2;   /* bits [31:30] must be 3 */
};
```

- Header `type` must be `3`; any other value faults `0x4c`.
- `count` is the number of payload dwords, including the trailing flags
  dword. `count == 0`, `count > 16` (the implementation limit; a maximum
  packet is 1 + 16 = 17 dwords = 68 bytes and spans at most two 64-byte
  lines) or a count that does not match the opcode's fixed layout faults
  `0x4e`.
- The 16-bit packet opcode uses the same numeric values as the legacy
  command opcodes. Unsupported opcodes fault `0x4d`. Supported opcode bitmap:
  bits 0..13 (`0x3fff`; includes COPY/FILL 3/4; G6.9b adds
  `QUERY_BEGIN`/`QUERY_END`, G6.9c adds `COND_BEGIN`/`COND_END`, A1c adds
  `WAIT_OTHER`).
- The final payload dword is the flags word: bit 0 is legacy `fence-after`
  and bit 1 is `irq-on-complete`; bit 2 is legal only on `COND_BEGIN` and
  selects the inverted-predicate test. Bits `[31:3]` are reserved and must be
  zero, and bit 2 on any other opcode also faults `0x51`. `DRAW` still fences
  at completion in addition to these flags; a skipped `DRAW` retires through
  that same fence path.
- Ring pointers in packet mode are 4-byte (dword) aligned; `ringBase`,
  `ringSize`, free-running head/tail and the overrun rule `(tail - head) >
  ringSize` (`0x42`) are otherwise identical to the legacy ring. A packet
  must not cross the ring wrap boundary: if `ringOffset + packetBytes >
  ringSize` the CP faults `0x50` (even if the bytes exist in the ring). A
  packet whose total bytes exceed the producer-committed `tail - head` faults
  `0x4f` (this includes a truncated header-only/partial-payload packet).
- The CP fetches the 64-byte line containing the packet header, validates the
  header, and fetches the next line only when the packet extends past the line
  boundary. When the context has `ptEnable=1`, both the header line and any
  payload line are translated through the context's CP-VM unit just like a
  legacy ring header; a translation fault reports `0x49` and leaves the head
  unchanged.

Payload layouts (payload dwords are little-endian; `lo`/`hi` are a 64-bit
value split into low/high dwords):

| Opcode | Name | `count` | Payload dwords | Action |
|---|---|---|---|---|
| 0 | `NOP` | 1 | `[flags]` | Retire |
| 1 | `DISPATCH` | 3 | `[desc_addr_lo, desc_addr_hi, flags]` | Same 64-byte `aurora_dispatch_desc` path as legacy |
| 2 | `DRAW` | 3 | `[desc_addr_lo, desc_addr_hi, flags]` | Same 128-byte `aurora_draw_desc` path as legacy |
| 3 | `COPY` | 3 | `[desc_addr_lo, desc_addr_hi, flags]` | Same 64-byte `aurora_copy_fill_desc` bounded copy path as legacy |
| 4 | `FILL` | 3 | `[desc_addr_lo, desc_addr_hi, flags]` | Same 64-byte `aurora_copy_fill_desc` bounded fill path as legacy |
| 5 | `FENCE` | 3 | `[seq_lo, seq_hi, flags]` | `fenceAck = max(ack, seq)` |
| 6 | `WAIT` | 3 | `[seq_lo, seq_hi, flags]` | Stall until `fenceAck >= seq` |
| 7 | `TIMESTAMP` | 3 | `[addr_lo, addr_hi, flags]` | Store `clockCount` at `addr` |
| 8 | `WRITE_REG` | 3 | `[value, offset, flags]` | Write `scratch[offset]` if `offset < 8` |
| 9 | `QUERY_BEGIN` | 3 | `[addr_lo, addr_hi, flags]` | Zero the u64 result at `addr` and arm it as the active occlusion range for following `DRAW`s |
| 10 | `QUERY_END` | 3 | `[addr_lo, addr_hi, flags]` | Clear the active range (idempotent; result was already accumulated by the ROP) |
| 11 | `COND_BEGIN` | 3 | `[pred_lo, pred_hi, flags]` | Read the 32-bit predicate at `pred`, evaluate run/skip and arm conditional skip until `COND_END` (flag bit 2 inverts) |
| 12 | `COND_END` | 3 | `[0, 0, flags]` | Clear the context's conditional state (idempotent) |
| 13 | `WAIT_OTHER` | 3 | `[seq_lo, seq_hi, flags]` | Yield until the opposite engine class retires `fenceAck >= seq`; bounded timer faults `0x44` |
| other | — | — | — | Fault `0x4d` |

For DISPATCH/DRAW the descriptor address must still be 32-byte aligned and
fit in the 40-bit device address space (`0x41` on a bad descriptor); the
descriptor body and its validation are unchanged from §4/§5. For TIMESTAMP
and QUERY_BEGIN/QUERY_END the address must be 8-byte aligned and inside one
64-byte line (`0x41` otherwise). For COND_BEGIN the predicate address must be
4-byte aligned and fit the device address space (`0x54` otherwise). For
COPY/FILL the descriptor address must be 32-byte aligned and fit the device
address space, and the packet carries `size=64` internally like DISPATCH/DRAW
(§5.1). Packets have no inline descriptors and no indirect-buffer opcode yet.
After validation the decoded fields feed the same `sDecode`/descriptor/
execution/retire path as legacy commands,
so a packet ring and a legacy ring produce identical launches, raster/ROP
programming, fences, scratch writes and TIMESTAMP destinations. The head
advances by `4 * (1 + count)` bytes only after the packet retires.

Validation/fault order is deterministic: type (`0x4c`), zero/oversized count
(`0x4e`), unsupported opcode (`0x4d`), opcode/count mismatch (`0x4e`), ring
wrap (`0x50`), truncation (`0x4f`), then unknown flags (`0x51`) after the
payload is fetched. On any fault the head does not advance; the fault
evidence records the context, raw 32-bit header, ring byte offset, packet
opcode and the logical packet address (§7.2/§9.8), and `clearFault` resumes
at the same packet (after the host repairs the packet) or `reset` clears the
context and restarts from head 0. Legacy fault codes are unchanged.

## 3. Commands

| Opcode | Name | `size` | `payload` / action |
|---|---|---|---|
| 0 | `NOP` | 0 | Ignored; retire |
| 1 | `DISPATCH` | 64 | Address of `aurora_dispatch_desc`; launch a compute grid |
| 2 | `DRAW` | 128 | Address of `aurora_draw_desc`; run VS → raster → FS |
| 3 | `COPY` | 64 | Address of `aurora_copy_fill_desc`; bounded GPU-memory-to-GPU-memory copy (§5.1) |
| 4 | `FILL` | 64 | Address of `aurora_copy_fill_desc`; bounded constant word/byte-pattern fill (§5.1) |
| 5 | `FENCE` | 0 | Inline 64-bit sequence; set `fenceAck = max(ack, seq)` |
| 6 | `WAIT` | 0 | Inline 64-bit sequence; stall until `fenceAck >= seq` |
| 7 | `TIMESTAMP` | 0 | 64-bit device address; store `clockCount` there |
| 8 | `WRITE_REG` | 0 | `(offset << 32) \| value`; write `scratch[offset]` if `offset < 8` |
| 9 | `QUERY_BEGIN` | 0 | 8-byte-aligned u64 result address; zero it and arm the context's occlusion query range |
| 10 | `QUERY_END` | 0 | 8-byte-aligned u64 result address; clear the context's active occlusion query range |
| 11 | `COND_BEGIN` | 0 | 4-byte-aligned 32-bit predicate address; read/evaluate run/skip and arm conditional skip until `COND_END` |
| 12 | `COND_END` | 0 | Clear the context's conditional state (idempotent) |
| 13 | `WAIT_OTHER` | 0 | 64-bit fence sequence; yield until any context of the opposite engine class retires `fenceAck >= seq` (bounded timeout `0x44`) |
| other | — | — | Fault `0x40` |

`flags` bit 0 (`fence-after`) makes any command retire by setting
`fenceAck = max(fenceAck, fenceSeq)` and raising the fence IRQ. Bit 1
(`irq-on-complete`) sets the done IRQ on retirement. On `COND_BEGIN` bit 2
(`COND_INVERTED`) inverts the predicate test and `COND_END` requires bits
`[15:2]` zero; other legacy commands ignore reserved flag bits above bit 1
(matching the pre-G6.9c ABI). `DRAW` always fences at the end in addition to
these flags (also when the command is skipped by conditional rendering).

Strict size checking is deliberate: a mismatch faults instead of guessing.

## 4. DISPATCH descriptor (64 bytes)

Little-endian; all addresses are device physical addresses.

| Offset | Size | Field | Notes |
|---|---|---|---|
| `0x00` | 8 | `code_addr` | Low 32 bits used; upper 32 bits must be 0 |
| `0x08` | 4 | `code_size` | Informational; not consumed by the CP |
| `0x0c` | 4 | `entry_pc` | Entry byte offset; passed through |
| `0x10` | 8 | `const_addr` | 40-bit constant-bank base |
| `0x18` | 4 | `const_size` | Informational |
| `0x1c` | 4 | `smem_bytes` | Informational (CU launch today does not take it) |
| `0x20` | 4 | `grid[0]` (x) | Workgroups in x |
| `0x24` | 4 | `grid[1]` (y) | Workgroups in y |
| `0x28` | 4 | `grid[2]` (z) | Workgroups in z |
| `0x2c` | 4 | `block[0]` (x) | Threads per workgroup in x |
| `0x30` | 4 | `block[1]` (y) | Threads per workgroup in y |
| `0x34` | 4 | `block[2]` (z) | Threads per workgroup in z |
| `0x38` | 4 | `num_gprs` | Informational |
| `0x3c` | 4 | `flags` | Reserved; ignored |

Validation (faults `0x41` on any failure):

- each grid axis is in `1..65535` and the total workgroups
  `grid[0]*grid[1]*grid[2]` is in `1..2^32-1` (the linear `wgId` runs
  0..N-1 in x-fastest order); a total that overflows 32 bits is rejected,
- each block axis is in `1..128` and total threads per workgroup
  `block[0]*block[1]*block[2]` is in `1..128`,
- `code_addr < 2^32` and `const_addr < 2^addrBits`,
- `flags` (word 15) must be zero: descriptor version 0 is the only supported
  version and reserved flags are rejected loudly rather than ignored.

`code_size`, `const_size`, `smem_bytes` and `num_gprs` are part of the
64-byte ABI for the driver but are not yet used by the launch port. The
SHADER ABI exposes per-axis workgroup/local IDs through the AISA special
registers (`CTAID_X/Y/Z`, `NTID_X/Y/Z`, `NCTAID_X/Y/Z`, `TID_X/Y/Z`), and the
compiler's `WorkgroupId`, `NumWorkgroups`, `LocalInvocationId`,
`WorkgroupSize`, `GlobalInvocationId` and `LocalInvocationIndex` builtins
lower to them; the RTL, reference emulator and RefBackend implement the same
3-D mapping.

## 5. DRAW descriptor (128 bytes)

| Offset | Size | Field | Notes |
|---|---|---|---|
| `0x00` | 8 | `vs_code_addr` | VS code address; low 32 bits, upper must be 0 |
| `0x08` | 8 | `vs_const_addr` | VS constant-bank base |
| `0x10` | 4 | `vs_grid[0]` (x) | VS workgroups |
| `0x14` | 4 | `vs_grid[1]` (y) | |
| `0x18` | 4 | `vs_grid[2]` (z) | |
| `0x1c` | 4 | `vs_block[0]` (x) | VS threads per workgroup |
| `0x20` | 4 | `vs_block[1]` (y) | |
| `0x24` | 4 | `vs_block[2]` (z) | |
| `0x28` | 4 | `vertex_count` | Informational; VS grid is explicit |
| `0x2c` | 4 | `tri_count` | Triangles passed to the rasterizer |
| `0x30` | 8 | `vertex_base` | Vertex buffer, 64-byte aligned |
| `0x38` | 8 | `frag_base` | Fragment buffer, 64-byte aligned |
| `0x40` | 8 | `fb_base` | ROP color target, 4-byte aligned |
| `0x48` | 8 | `depth_base` | ROP depth target, 4-byte aligned when depth is enabled |
| `0x50` | 8 | `count_addr` | Fragment-count store address, 4-byte aligned |
| `0x58` | 8 | `fs_code_addr` | FS code address; low 32 bits, upper must be 0 |
| `0x60` | 8 | `fs_const_addr` | FS constant-bank base |
| `0x68` | 4 | `fs_entry_pc` | FS entry byte offset |
| `0x6c` | 4 | `flags` | ROP configuration, see below |
| `0x70` | 4 | `viewport_width` | 1–4096 |
| `0x74` | 4 | `viewport_height` | 1–4096 |
| `0x78` | 8 | `reserved` | Must be ignored; future extension |

Validation:

- each `vs_grid` axis in `1..65535` with total in `1..2^32-1`; each
  `vs_block` axis in `1..128` with total in `1..128` (3-D vertex-stage
  grids/blocks follow the same mapping as DISPATCH);
- `vs_code_addr`/`fs_code_addr` fit in 32 bits, all other addresses fit in
  `addrBits`;
- `vertex_base` and `frag_base` are 64-byte aligned; `count_addr` is 4-byte
  aligned;
- `fb_base` is 4-byte aligned and `depth_base` is 4-byte aligned when
  `flags.bit0` (depth enable) is set;
- viewport dimensions are in `1..4096`;
- descriptor address is 32-byte aligned and the header `size` is exactly 128.

The VS entry PC is fixed at 0; there is no VS entry field. The fragment shader
workgroup size is fixed at **32** threads, matching the AISA warp size. The FS
grid size is derived at runtime as `ceil(frag_count / 32)`.

`flags` (offset `0x6c`) configures the ROP started after the fragment stage:

| Bits | Field | Meaning |
|---|---|---|
| 0 | `depth_enable` | Compare fragment depth against `depth_base` |
| 1 | `depth_write` | Write passing fragment depth to `depth_base` |
| 3:2 | `depth_func` | 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER |
| 5:4 | `blend_mode` | 0 none, 1 src-alpha, 2 additive, 3 reserved (= none) |
| 9:6 | `write_mask` | bit0 R, bit1 G, bit2 B, bit3 A |
| other | reserved | Must be zero; not checked |

With depth disabled the depth target is neither read nor written, but
`depth_base` must still be 4-byte aligned only when `depth_enable` is set.
`fb_base` is the ROP color target and the shaded fragment color is fragment
record word 6. The fragment count passed to the ROP is the rasterizer's live
`fragCount` (the same value that sizes the FS grid).

The DRAW descriptor carries only the legacy subset: RGB8 colour, D24 depth,
`blend_mode` 0..2 and the 4-bit channel mask. The G6.4 ROP v2 state (RGB10A2/
sRGB8_ALPHA8/RGBA16 colour, D24S8/D32 depth, nine blend modes, stencil and
fast clear) is programmed through the host MMIO window `0x0400..0x0434`
(`docs/perf.md` §3.4) while `CP_ENABLE` is clear; a CP DRAW leaves those
registers at their legacy defaults. G6.8 makes the Vulkan ICD select the same
fields per draw through the `SimBackend` ROP job (the job carries the same
format/blend/stencil/clear words), so `vkCmdDraw` reaches the ROP v2 surface
without changing the CP descriptor. Extending the descriptor is deferred with
the G6.4 driver work.

The CP DRAW path also remains a pre-transformed triangle-list rasterizer: it
consumes the packed triangle records produced by the earlier VS/raster
sequence and does not program `PrimitiveAssembler`. Triangle strips/fans,
indexed input assembly (G6.1b) and indexed strip/fan primitive restart
(G6.1c) are reachable through the host assembler window
(`docs/vulkan-rtl-backend.md` §5.2) and the Vulkan ICD; no CP descriptor field
changed. The G6.1c MMIO bit is `ASM_RESTART` (`0x207c`): bit 0 enables the
format's reset value (0xFFFF/0xFFFFFFFF) as a strip/fan segment boundary, and
the `P` script block gains an optional trailing restart word.

### 5.1 COPY/FILL descriptor (64 bytes)

COPY (opcode 3) and FILL (opcode 4) use the same 64-byte, 32-byte-aligned
descriptor for legacy and packet framing (packet payload is `[desc_addr_lo,
desc_addr_hi, flags]`; header `size` must be 64 in legacy mode). All fields
are little-endian:

| Offset | Size | Field | Notes |
|---|---|---|---|
| `0x00` | 8 | `src_addr` | COPY source address; FILL requires zero |
| `0x08` | 8 | `dst_addr` | Destination address |
| `0x10` | 4 | `length_bytes` | `0..65536` (64 KiB bound), any byte length |
| `0x14` | 4 | `pattern` | FILL pattern word; COPY requires zero |
| `0x18` | 4 | `mode` | bit0 FILL byte mode (FILL only), bit1 scatter-gather list, bit2 COPY strict no-overlap; other bits reserved zero |
| `0x1c` | 4 | `list_count` (list mode) / reserved | Non-list descriptors require zero; list descriptors carry `1..16` |
| `0x20` | 8 | `list_addr` (list mode) / reserved | Non-list descriptors require zero; list descriptors carry a 32-byte-aligned u64 list address |
| `0x28` | 24 | reserved | Words 10..15 must be zero |

Modes are validated per opcode: COPY single-entry allows only bit2
(`MODE_REJECT_OVERLAP`), requires `pattern=0`, and requires all of words 7..15
zero. FILL single-entry allows only bit0 (`MODE_BYTE_FILL`), requires
`src_addr=0`, and requires words 7..15 zero. List mode sets bit1 for both
opcodes, requires `src_addr`, `dst_addr`, `length_bytes` and `pattern` zero,
`mode == bit1`, `list_count` in 1..16, a 32-byte-aligned in-space
`list_addr`, and `list_addr + 64*list_count` inside the 40-bit device address
space. Nested list mode in an entry is rejected (`0x57`).

A list is an array of `list_count` consecutive 64-byte entry descriptors in
GPU memory (entry `i` at `list_addr + 64*i`, fetched/translated through the
CP-VM path when `ptEnable=1`). Entries use the same descriptor layout and the
list command's opcode (all COPY or all FILL), with entry `mode` allowing only
COPY bit2 or FILL bit0 and words 7..15 zero. All entries are fetched and
validated up front (all-or-nothing validation): any bad entry descriptor,
argument/range/total-size failure or overlap-policy violation faults the
command before the first entry executes. The sum of entry lengths must be
`<= 65536` bytes. A5c's list overlap policy is deterministic: destination
ranges of distinct non-empty entries must be pairwise disjoint (otherwise
`0x59`), while an individual entry may overlap internally under the normal
COPY memmove or strict-overlap rule. After validation, entries execute in
list order with stop-at-fault on a CP-VM or engine fault (earlier entries
remain committed; the faulting entry's partial write/read behavior is the
normal engine stop behavior). A zero-length list entry is valid and issues no
line request.

Validation is strict and ordered; any failure leaves the ring head at the
faulted command, latches the per-context fault/evidence and does not touch
memory for the failed descriptor/entry:

| Code | Meaning |
|---|---|
| `0x57` | bad COPY/FILL descriptor/list framing: legacy header `size != 64`, descriptor/list/entry address not 32-byte aligned or outside the device address space, list count `0` or `>16`, list range overflow, non-zero non-list reserved words, list fields non-zero on a non-list descriptor, COPY non-zero `pattern`/mode bit0, FILL non-zero `src_addr`/reserved mode bits, nested list mode, entry reserved words non-zero (a CP-VM fault fetching the descriptor or a list entry descriptor remains `0x4a`) |
| `0x58` | bad COPY/FILL argument: `src_addr`/`dst_addr` outside the 40-bit device address space, `length_bytes > 65536`, source/destination range beyond the device address space, or list entry total length `> 65536` |
| `0x59` | overlap policy violation: single COPY with mode bit2 whose non-empty source/destination ranges overlap, a list entry with strict mode bit2 overlap, or two non-empty list entries whose destination ranges overlap |
| `0x5a` | CP-VM translation fault on a COPY source line |
| `0x5b` | CP-VM translation fault on a COPY or FILL destination line |

A5c supports arbitrary byte-granular `src_addr`, `dst_addr` and
`length_bytes` (no data-address alignment restriction; exact byte strobes
replace destination read-modify-write). Ranges are `[addr, addr+length)` and
adjacent ranges are legal. A zero-length command is a no-op **after**
descriptor and address/length validation: it issues no line reads or writes,
retires immediately, applies the command's normal `flags`/IRQ/fence behavior
and counts in `COPY_CMDS` (with zero bytes and zero lines). A zero-length
request still rejects out-of-range addresses or an invalid list.

**Execution and memory path.** The CP decodes the descriptor and drives a
bounded single-outstanding line engine (`CopyEngine.scala`) over the existing
CP memory master (`io.mem` through the shared arbiter/L2 path in
`AuroraTop`). Each chunk contains 1..64 bytes and is clamped to stay within
one 64-byte source line and one destination line; COPY reads one source line
and writes the selected bytes into one destination line with exact byte
strobes, while FILL writes the repeated 32-bit word or repeated low byte with
byte strobes. Word-pattern FILL is phase-aligned to the original destination
start address: byte `k` at `dst+k` is pattern byte `k mod 4`, including
unaligned head/tail bytes and line-crossing chunks. COPY overlapping ranges
use deterministic memmove direction: when `dst > src` and the ranges overlap
(`src < dst+len` and `dst < src+len`, length non-zero), chunks run
high-to-low ending at source/destination line boundaries; otherwise the
forward low-to-high pass runs (including adjacent and `dst <= src` overlaps).
The 4-byte-aligned forward fast path keeps the A5b chunking/line-request
counts. The engine never modifies source bytes outside the destination range
and waits for every write response before reporting completion. It is
bounded to `64 KiB` per command (at most 1024 destination line writes) and
one outstanding line request; list execution chains validated entries through
the same engine with stop-at-fault and no nested/async queue.

**Virtual memory.** When the active context has `ptEnable=1`, each 64-byte
descriptor/list-entry line and each data line address requested by the engine
is translated through the same per-context CP-VM Sv39 unit (and `sharedMmu`
port 0 when that opt-in build is selected) before the physical line request;
each translation counts in `CP_VM_REQUESTS`/TLB/walk counters. Descriptor and
list-entry fetch faults report `0x4a`; data translation faults return the
detailed walker code through the normal CP-VM fault path but map to
`0x5a`/`0x5b` with the faulting logical transfer address and load (1) / store
(2) access in `CP_CTX_FAULT_*` and `CP_VM_LAST_FAULT_*`, and no physical data
request is issued for that line. Context `ptEnable=0` bypasses translation
and uses the physical-address ABI with no added CP-VM requests.

**Completion, fences and evidence.** COPY/FILL are synchronous commands: the
CP waits for the engine's done pulse (or all list entries), then retires
through the normal `sRetire` path (advance head, apply
`flags.fence-after`/`irq-on-complete`, clear paused records). They do not
auto-fence; use `flags.bit0` or a following `FENCE`, and `WAIT`/`WAIT_OTHER`
order against those acknowledgements like any other command. The per-context
hang watchdog and global timeout cover a stalled engine (`0x48`/`0x43`);
`preempt` is boundary-first and does not abort a COPY/FILL mid-transfer.
Fault evidence sets `addr` to the descriptor address for `0x57`/`0x58` on a
single command (or the offending list-entry descriptor address / source /
destination for list validation), the offending source/destination address
for address/range faults (source load, destination store), the destination
address for `0x59` (`access=2`), and the failing logical transfer address for
`0x5a`/`0x5b` (`access=1`/`2`, `mmuCode` = detailed Sv39 walker code);
`opcode` is always 3 or 4 for COPY/FILL faults and `pc/lane/warp` are zero.
Counters and last-command/fault plus list head/tail/count/status evidence live
in the disjoint `0x1e00..0x1e73` window (§9.11). For list commands
`COPY_LAST_SIZE` is the total validated entry length, `COPY_LAST_MODE` shows
the descriptor mode bits (bit1 marks list mode), and `COPY_LAST_SRC/DST` and
`COPY_LAST_PATTERN` reflect the top-level list descriptor (zero). A list
validation fault does not increment `COPY_CMDS`; a list command with a
started engine does.

### 5.1a A5d asynchronous DMA ring descriptor/completion ABI

The A5d DMA ring slot is a 64-byte descriptor at `ring_base + (ring_head &
(ring_size-1))` with ring sizes power-of-two 64 bytes..16 MiB and 64-byte
aligned base/slot addresses. Words 0..6 use the §5.1 COPY/FILL layout with one
additive opcode field: **`mode[9:8]`** = 0 COPY, 1 FILL (values 2/3 rejected
`0x57`); `mode[2:0]` keeps the §5.1 meaning (bit0 FILL byte mode, bit1
scatter-gather list, bit2 COPY strict no-overlap) and all other mode bits are
reserved zero. Non-list descriptors use words 7..15 zero, `src=0` for FILL and
`pattern=0` for COPY. List descriptors use `mode[1]=1` with `mode[0]=0`,
`mode[2]=0`, `src=dst=length=pattern=0`, word 7 `list_count` 1..16, words 8..9
`list_addr` (32-byte aligned, `list_addr+64*count` in the 40-bit space, words
10..15 zero); list entries are CP-format 64-byte descriptors (no opcode bits).
Validation, byte-exact memmove/FILL/list semantics, fault codes/evidence and
the 64 KiB bound are identical to §5.1; validation faults execute no entry.

A configuration/doorbell/descriptor fault latches `DMA_STATUS.bit2` and
`DMA_LAST_FAULT` (`[7:0]` code, `[15:8]` source 0=descriptor/op or
1=configuration/control, `[23:16]` detail/list index, `[31:24]` opcode 3/4).
Codes: `0x57` bad descriptor/list framing, `0x58` bad argument/range/total
length, `0x59` overlap policy, `0x5d` unsupported translation request
(`DMA_CTL.bit1`; control is rejected without enabling), `0x5e` bad
configuration/doorbell/command (`LAST_FAULT[23:16]` detail 1 unsupported
translation, 2 reserved CTL bits, 3 config write while busy, 4 wipe while busy,
5 bad doorbell/ring/CQ config, 6 reserved CMD bits). On a descriptor fault
the ring head does not advance and the engine halts until `DMA_CMD` clear-fault
(`bit3`) after the descriptor is repaired; a faulted descriptor still writes an
error completion record. The completion record is 32 bytes little-endian, at
`cq_base + (cq_tail & (cq_size-1))` (32-byte-aligned base, power-of-two size
32..16 MiB or size 0 = no records):

| Word | Contents |
|---|---|
| 0 | magic `0x414D4431` ("1DMA" in memory order) |
| 1 | status: bit0 fault, bit1 FILL, bit2 list, bit3 strict overlap, `[15:8]` fault code, `[23:16]` fault list index, `[25:24]` access (0 none, 1 source/descriptor, 2 destination), bits 7:4 and 31:26 zero |
| 2 | completion record sequence (starts 1; increments on every record including faults) |
| 3 | descriptor physical address `[31:0]` |
| 4 | descriptor physical address `[63:32]` (upper bits zero for 40-bit PA) |
| 5 | bytes moved (0 for validation faults, sum of entry lengths for lists) |
| 6 | fault evidence address `[31:0]` |
| 7 | fault evidence address `[63:32]` |

`DMA_FENCE_ACK` counts contiguous successfully completed descriptors; writing
`DMA_FENCE_SEQ` and waiting for `ACK >= seq` is a device-level completion
fence for prior ring descriptors (it does not replace a host L2 flush for
reading backing-store data out of band). Completion records and data writes
use the same ordered master, so the record and ack cannot be visible before
the transfer's line writes. Concurrency with compute/graphics is allowed on
disjoint live ranges at submission/fence boundaries; the CU L1s remain
non-coherent, so overlapping concurrent same-range CU/DMA accesses are
unsupported and must be ordered by a CU fence/submission boundary or coherent
host writes.

**A5d.3 two-queue scheduling.** Queue 0 (legacy `DMA_*` window) and queue 1
(compact `DMAQ_*` window) each hold independent ring base/size/head/tail,
completion-ring base/size/tail/count/sequence, `fenceSeq`/completed sequence
(`FENCE_ACK`), 4-bit sticky IRQ status/mask/clear, fault latch and cumulative
completion/fault/byte/line/list state (queue 1's compact view exposes
completion geometry/tail and last fault, with full per-descriptor evidence in
the completion record). Both queues use the same 64-byte descriptor and
completion-record formats above. Startable queues (`enable && !fault &&
!abort-hold && head != tail`) are selected round-robin per descriptor; only
one descriptor executes at a time globally so lines never interleave between
queues, while each queue stays strict FIFO. A descriptor fault in one queue
latches that queue, leaves its head unadvanced and writes its error record, but
does not block the other queue; clearing that queue's fault allows repair and
retry. Runtime wipe, soft reset and abort apply per queue window. Queue 1
capability word `DMAQ_CAP` is `0x40024001` (`[7:0]` version 1, `[15:8]`
descriptor bytes 64, `[23:16]` queue contexts 2, `[31:24]` max KiB 64).

## 6. Execution sequences

### 6.1 DISPATCH

1. Fetch the 64-byte descriptor.
2. Launch workgroups `n = 0 .. total_grid-1` sequentially in x-fastest order.
   Each launch carries the legacy `gridDim = total_grid`,
   `blockDim = total_block`, the per-axis `gridX/Y/Z` and `blockX/Y/Z`, and
   `wgId = n`; the SIMT core derives `CTAID_X/Y/Z` and `TID_X/Y/Z` from them.
3. Wait for each matching `WgDone`; propagate a CU fault immediately.
4. Retire: apply `flags`, advance `ringHead`.

### 6.2 DRAW

1. Fetch the 128-byte descriptor.
2. Launch the VS grid (`vs_grid` total workgroups, `vs_block` total threads)
   sequentially; wait for each `WgDone`.
3. Pulse `raster.start` with the descriptor's
   `vertexBase/triCount/fragBase/countAddr/width/height`; wait for
   `raster.done`.
4. If `raster.fault != 0`, fault with `0x45`.
5. Compute `fs_workgroups = ceil(raster.fragCount / 32)` and launch that many
   FS workgroups with `blockDim = 32`, the descriptor's FS code/const and
   `fs_entry_pc`; wait for each `WgDone`. If `fragCount == 0`, skip the FS
   launch.
6. Start the ROP with `fragBase`, `fb_base` (color), `depth_base`, the
   rasterizer's `fragCount`, viewport width/height and the `flags`-decoded
   depth/blend/write-mask configuration; wait for `rop.done`. A non-zero
   `rop.fault` raises `0x47`. The ROP runs even when `fragCount == 0`, where it
   completes immediately with `passed = 0`.
7. Fence: `fenceAck = max(fenceAck, fenceSeq)`, set `IRQ_STATUS.fence`, then
   retire and advance `ringHead`.

The whole sequence is a single command: the host no longer writes separate
launch/raster/FS register sets.

### 6.3 FENCE and WAIT

`FENCE seq` sets `fenceAck[ctx] = max(fenceAck[ctx], seq)` and sets that
context's fence IRQ. It retires immediately because all preceding commands in
that context are synchronous.

`WAIT seq` stalls until the *same context's* `fenceAck >= seq`. A context
cannot wait on another same-class context's fence; producer-side ordering
between same-class rings is the host/MCU scheduler's responsibility (program
the dependent context's tail only after observing the other fence). Because
one context owns the only producer of its `fenceAck`, a WAIT for a future
sequence would deadlock; the watchdog faults it with `0x44` after
`timeoutCycles`.

`WAIT_OTHER seq` is the A1c cross-engine-class ordering primitive. A context
of the graphics class (shared/legacy 0 or graphics 1) waits for the maximum
`fenceAck` among enabled compute-class (2) contexts; a compute-class context
waits for the maximum `fenceAck` among graphics-class contexts. If the target
is not yet retired, the waiting context leaves the runnable set **without
advancing its head**, letting the opposite engine class run; when the target
fence is acknowledged it is re-scheduled, re-fetches the same `WAIT_OTHER`
command and retires it. A bounded per-context timer faults only the waiting
context with `0x44` if the sequence never arrives; `reset` clears the blocked
state. This is a scheduler yield, not concurrent execution of two commands on
the shared execution resource.

### 6.4 TIMESTAMP, QUERY_BEGIN/END and WRITE_REG

`TIMESTAMP addr` writes the 64-bit `clockCount` input to `addr` as two
little-endian words. `addr` must be 8-byte aligned and the write must stay
within one 64-byte line. The CP waits for the memory write response before
retiring.

`QUERY_BEGIN addr` is the G6.9b hardware occlusion-query range start. `addr`
must be 8-byte aligned and fit the device address space (`0x41` otherwise).
The CP issues a real 64-byte-line memory write with an 8-byte strobe that
zeroes the little-endian u64 at `addr`, waits for the write response, records
`addr` as the context's active query result address, and retires. A second
`QUERY_BEGIN` on a context that already has an active range faults `0x40`.
Following `DRAW`s pass that active address to the final ROP job (never the
early-Z pass); the ROP adds its passed-fragment count (1x) or passed-sample
count (4x/8x) to the u64 in device memory with carry across the low/high
words. `QUERY_END addr` clears the context's active range and retires; the
result is already in device memory, so there is no end-of-query writeback.
`QUERY_END` is idempotent (including after a context reset) because the
simulator executes each Vulkan query boundary as an independent CP invocation
while the accumulated count lives in device memory. `QUERY_END` still checks
the 8-byte-aligned in-range address (`0x41`). When `ptEnable=1`, the result
address of `QUERY_BEGIN` is translated through the context's CP-VM unit like
`TIMESTAMP` (a translation fault reports `0x52`) and the translated physical
address is what the ROP increments; `QUERY_END` does not issue a memory
access. One active occlusion range exists per hardware context; this bounded
mechanism covers single/multiple draws until `QUERY_END`, not nested or
asynchronous overlapping queries.

`WRITE_REG (offset << 32) | value` writes `value` to `scratch[offset]` when
`offset < 8`, then retires. Other offsets are ignored. This is a debug command,
not a general CSR write path; it cannot corrupt the CP configuration.

### 6.5 COND_BEGIN/COND_END conditional skip (G6.9c)

`COND_BEGIN addr` is the hardware conditional-rendering predicate check. `addr`
must be 4-byte aligned and fit the device address space; a bad/misaligned
predicate address faults `0x54` with the command payload latched in the
context's fault evidence (`opcode = 11`, `access = 1`). The CP issues a real
64-byte-line memory read through its memory master (when `ptEnable=1` the
predicate address is first translated by the CP-VM unit; a translation fault
reports `0x53` and leaves the head unchanged), selects the addressed 32-bit
word, and computes `run = (word != 0) ^ inverted` where `inverted` is flags
bit 2. It then retires with the context's conditional state active.

While conditional skip is active, following `DISPATCH` and `DRAW` commands
are skipped: the CP validates only the header size/payload and advances the
head without fetching the descriptor or starting the launch/raster/FS/ROP
engines. `DRAW` still retires through the normal `sFence` path so its fence
sequence/IRQ behavior is preserved. `NOP`, `FENCE`, `WAIT`, `TIMESTAMP`,
`WRITE_REG` and `QUERY_BEGIN`/`QUERY_END` still execute normally (so a skipped
draw cannot increment an active occlusion query, while the query command
itself zeroes/arms/ends its result slot). `COND_END` clears the active/skip
state and retires; it is idempotent like `QUERY_END` (the simulator issues
each Vulkan conditional boundary as its own CP invocation). A nested
`COND_BEGIN` while the context is already conditional faults `0x40`. The
per-context status is readable from `CP_CTX_COND` (§9.8): bit0 active,
bit1 skipping, bit2 latched inverted flag, bit3 last predicate nonzero.

### 6.6 COPY and FILL (A5b/A5c)

1. Fetch the 64-byte `aurora_copy_fill_desc` at the command's descriptor
   address (CP-VM translated when `ptEnable=1`; read fault is `0x4a`).
2. Validate framing/reserved/mode fields (`0x57`), 40-bit address-space bounds
   and `length_bytes <= 65536` (`0x58`), strict overlap mode bit2 (`0x59` if
   overlapped), then (for list mode) validate `list_count`/`list_addr`, fetch
   and validate every 64-byte entry up front (entry framing `0x57`, entry
   argument/range/total-length `0x58`, pairwise destination overlap or strict
   intra-entry overlap `0x59`). A zero-length single command skips the memory
   loop and retires as a no-op after validation.
3. For each entry (or the single command), process chunks of 1..64 bytes
   clamped to one source and one destination 64-byte line. COPY with overlap
   and `dst > src` runs chunks high-to-low (backwards memmove) and otherwise
   low-to-high (aligned forward fast path unchanged); reads the source line
   (one CP-VM translation when enabled), shifts/masks the chunk into the
   destination byte lanes and writes the destination line with exact byte
   strobes. FILL builds the repeated 32-bit word (phase-aligned to the original
   destination start) or repeated low byte and writes only the chunk's
   destination byte strobes. Translation faults on a source/destination line
   stop the entry/command with `0x5a`/`0x5b` and precise evidence; no later
   line/entry is requested. List execution updates `COPY_LIST_LAST_HEAD` and
   `COPY_LIST_LAST_BYTES` after each completed entry and stops at the faulting
   entry with status state 5 and that entry index.
4. After the final entry's write response (or immediately for zero length),
   retire: apply `flags` (`fence-after`/`irq-on-complete`), advance the head
   by 16 legacy bytes or the packet length, and clear any paused record.
   `FENCE`, `WAIT` and `WAIT_OTHER` observe the normal context
   `fenceAck`/IRQ flow.

## 7. Fences, interrupts and faults

`fenceAck[i]` is monotonic per context; it never decreases. Contexts have
independent fence sequences and IRQ status.

`IRQ_STATUS` bits:

| Bit | Name | Set by |
|---|---|---|
| 0 | done | Command `flags.bit1`, on retirement |
| 1 | fault | Any latched fault |
| 2 | fence | `FENCE`, `DRAW` completion, or `flags.bit0` |
| 3 | reserved | 0 |

`irq[i] = (irqStatus[i] & irqMask[i]) != 0`. `irqClear(i)` clears that
context's sticky status bits; it does not clear `fault` or the head pointer.

Fault codes:

| Code | Meaning |
|---|---|
| 0 | none |
| 1–7 | AISA/CU fault, passed through from `WgDone.faultCode` |
| `0x40` | bad/unsupported command, or wrong `size` |
| `0x41` | bad descriptor (address, alignment, limits) |
| `0x42` | bad ring configuration (size/base/alignment/overrun) |
| `0x43` | memory/launch/rasterizer timeout |
| `0x44` | `WAIT` timeout |
| `0x45` | rasterizer reported a fault |
| `0x46` | launch fault with no CU fault code |
| `0x47` | ROP reported a fault (bad config or out-of-range fragment) |
| `0x48` | per-context hang watchdog expired (§9.4) |
| `0x49` | CP-VM fault on ring header fetch or packet header/payload fetch (A1a/A1b, §1.2.1) |
| `0x4a` | CP-VM fault on descriptor read (A1a, §1.2.1) |
| `0x4b` | CP-VM fault on `TIMESTAMP` write (A1a, §1.2.1) |
| `0x4c` | packet header type is not 3 (A1b, §2.1) |
| `0x4d` | unsupported/unknown packet opcode (A1b, §2.1) |
| `0x4e` | packet payload count zero, over the 16-dword limit, or mismatched for the opcode (A1b, §2.1) |
| `0x4f` | truncated packet: packet bytes exceed producer-committed `tail - head` (A1b, §2.1) |
| `0x50` | packet straddles the ring wrap boundary (A1b, §2.1) |
| `0x51` | reserved/non-zero packet flags bits (A1b, §2.1) |
| `0x52` | CP-VM fault on `QUERY_BEGIN` result-address translation (G6.9b, §1.2.1/§6.4) |
| `0x53` | CP-VM fault on `COND_BEGIN` predicate-address translation (G6.9c, §1.2.1/§6.5) |
| `0x54` | bad `COND_BEGIN` predicate address (out of range or not 4-byte aligned; G6.9c, §6.5) |
| `0x55` | command is not legal on this dedicated queue-engine class (A1c, e.g. DISPATCH on graphics, DRAW/query on compute) |
| `0x56` | reserved queue-engine class value 3 (A1c, rejected at schedule time) |
| `0x57` | bad COPY/FILL descriptor/list/entry framing (A5b/A5c, §5.1) |
| `0x58` | bad COPY/FILL argument (size bound, address range or list total length; A5b/A5c, §5.1) |
| `0x59` | overlap policy violation: strict COPY mode bit2 overlap, list entry strict overlap, or overlapping destination ranges between list entries (A5c, §5.1) |
| `0x5a` | CP-VM fault translating a COPY source line (A5b/A5c, §5.1) |
| `0x5b` | CP-VM fault translating a COPY/FILL destination line (A5b/A5c, §5.1) |
| `0x5c` | Graphics (rasterizer/ROP/primitive-assembler) CP-VM translation fault (A4a/A1e, §9.12) |
| `0x5e` | A2f mid-workgroup checkpoint restore fault (bad/truncated spill header or insufficient spill window) |
| `0x5f` | A5d.2 physical-overlap hazard (compute/fixed-function same-line write collision during a parked graphics command) or unsupported/reserved A5D2 control configuration (§9.17); both offending heads are preserved |

The CP-VM fault codes are separate from CU/AISA faults and from the CU MMU
`MMU_FAULT` window. Their detailed walker code is latched in the per-context
fault evidence (`CP_CTX_FAULT_INFO` bits `[24:17]`, §7.2) and in the global
`CP_VM_LAST_FAULT_*` registers (§9.7). A graphics translation fault `0x5c`
latches `GFX_VM_LAST_FAULT_*` (§9.12) with the faulting VA, detailed walker
code, load/store access, engine (rasterizer/ROP/assembler) and context/ASID/
VMID tags; its physical request is suppressed and the context head is not
advanced.

On a fault:

- `fault[i]`/`faultCode[i]` latch for the active context,
  `IRQ_STATUS[i].fault` is set and `ringStatus[i].busy` drops;
- the first-fault evidence record (`CP_CTX_FAULT_PC/ADDR/OPCODE/INFO`, §7.2)
  latches for that context, carrying the CU PC/lane/address/access for a launch
  fault or the command opcode for a CP fault;
- the engine is aborted and that context's head pointer is **not** advanced;
- the faulted context is removed from the runnable set, but the CP returns to
  idle and keeps serving the other contexts;
- no further commands are fetched from the faulted context until
  `clearFault(i)`; the other contexts are unaffected;
- the CU/rasterizer may still be busy (the CP only aborts its own engine), so
  a clean recovery should reset or drain the launch/raster blocks before
  clearing the CP fault. `reset(i)` clears the context's runtime state
  (head, fence ack, IRQ status, fault, scratch) without touching the others.

Every wait — memory response, launch acceptance, `WgDone`, raster completion
and `WAIT` — is bounded by the `timeoutCycles` constructor parameter
(default `1 << 24` cycles). A timeout raises `0x43`/`0x44` instead of hanging.

**Per-context hang watchdog (G7.6).** Independently of the per-state
`timeoutCycles`, each context has an optional cycle threshold
`CP_CTX_WATCHDOG` (§9.4). Its cycle counter is armed only while that context
owns an in-flight command (fetch through retirement) and is zeroed whenever
the CP is idle, so an enabled-but-empty ring never trips it. When the counter
reaches the threshold the CP latches fault `0x48` **for that context only**,
records the command head and opcode (`CP_CTX_HANG_HEAD` /
`CP_CTX_HANG_OPCODE`; opcode 0 means the command header never arrived), sets
`CP_CTX_STATUS` bit 4 and that context's fault IRQ. The head is not advanced,
the wedged context leaves the runnable set, and the other contexts keep
draining. `CP_CTX_CLEAR_FAULT` clears the fault, hang status and evidence and
resumes at the saved head; `CP_CTX_RESET` additionally clears
head/fence/IRQ/scratch. A threshold of 0 disables the watchdog (the default),
so the legacy per-state timeout above remains the only bound.

### 7.2 Precise per-context fault evidence (G7.6b)

A fault latches a **first-fault record** for the faulting context only. Unlike
`CP_CTX_FAULT` (which keeps the existing 8-bit code space of §7), the evidence
window names the exact PC, thread, address and command:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1410` | `CP_CTX_FAULT_PC` | RO | faulting CU instruction virtual PC |
| `0x1414` | `CP_CTX_FAULT_ADDR_LO` | RO | faulting virtual address `[31:0]` |
| `0x1418` | `CP_CTX_FAULT_ADDR_HI` | RO | faulting virtual address `[63:32]` |
| `0x141c` | `CP_CTX_FAULT_OPCODE` | RO | opcode of the command at the saved head |
| `0x1420` | `CP_CTX_FAULT_INFO` | RO | bit0 valid, `[4:1]` context id, `[10:5]` lane, `[14:11]` warp, `[16:15]` access |
| `0x1424` | `CU_FAULT` | RO | CU0 record: bit0 valid, `[2:1]` access, `[6:3]` warp, `[12:7]` lane, `[23:16]` fault code |
| `0x1428` | `CU_FAULT_PC` | RO | CU0 faulting instruction PC |
| `0x142c` | `CU_FAULT_ADDR_LO` | RO | CU0 faulting virtual address `[31:0]` |
| `0x1430` | `CU_FAULT_ADDR_HI` | RO | CU0 faulting virtual address `[63:32]` |

`CP_CTX_*_FAULT_*` is selected by `CP_CTX_SEL`, exactly like the rest of the
G7 bank. Fields:

- `valid` is 1 only while a record is latched. All other fields are meaningful
  only when it is set; `clearFault`/`reset` drive the whole record to zero.
- `context id` is the context that faulted. Because the registers are
  per-context, this field is redundant but makes a single read self-describing.
- `lane` is the first faulting lane within the warp; `warp` is the CU warp.
  Warp-wide faults (illegal instruction, divergence, barrier) report the lowest
  active lane of the executing warp.
- `access` is `0` none, `1` load, `2` store, `3` fetch. It is meaningful for
  data/fetch faults; a non-memory fault reports 0 and address 0.
- `opcode` is the 32-bit command opcode at the faulting head (`CP_CTX_HEAD`).
  It is set for every fault, including CP-originated faults (bad command,
  descriptor, config, timeout, hang), so a CP fault still has context-local
  evidence. For a CU launch fault it is the `DISPATCH`/`DRAW` opcode; for a
  CP-VM ring-header fault the header was not decoded, so it reads 0.
- `PC/lane/warp/address` come from the CU completion (`WgDone`) for a launch
  fault. A CP-originated fault has no CU record; those fields read 0, except
  that an A1a CP-VM fault records the faulting virtual address in `ADDR` and
  `access` = 1 (load, ring/descriptor/query-cond predicate read) or 2 (store,
  `TIMESTAMP`). A `0x54` bad `COND_BEGIN` address also records that predicate
  address in `ADDR` with `access = 1`.
- `CP_CTX_FAULT_INFO` bits `[24:17]` carry the detailed CP-VM walker fault
  code (0 for non-CP-VM faults): 1 non-canonical, 2 invalid PTE, 3 permission,
  4 reserved, 5 misaligned superpage, 6 bad `satp`, 7 A/D, 8 privilege.
  The per-context record is cleared by `clearFault`/`reset`; the global
  `CP_VM_LAST_FAULT_*` registers keep the last CP-VM fault for post-mortem
  inspection.
- For an A1b packet validation fault (`0x4c..0x51`), `opcode` carries the
  16-bit packet opcode, `ADDR` carries the logical ring address of the packet
  header (`ringBase + ringOffset`), and the dedicated
  `CP_CTX_FAULT_PKT_HDR`/`CP_CTX_FAULT_PKT_OFF` registers hold the raw 32-bit
  header word and the ring byte offset (§9.8). A CP-VM fault while fetching a
  packet header/payload line uses the normal A1a fields (`0x49`, faulting VA,
  detailed walker code) and reports opcode 0 if the header never arrived.

The same CU first-fault record is exported continuously on the CU block port
`io.faultRecord` and through the host window `CU_FAULT*` (CU0). The CU latches
it only for the first fault of a launch and clears it at the next launch.
`code` uses the existing ISA/WgDone codes 1–7; no code changes.

Isolation: a fault in one context writes only that context's evidence. Another
context's fault (or a clear/reset of another context) cannot overwrite or clear
it. `CP_CTX_CLEAR_FAULT` clears the fault code, hang evidence and precise
evidence of the selected context; `CP_CTX_RESET` clears the same plus
head/fence/IRQ/scratch.

Example: a kernel that executes `TRAP` at `codeAddr + 8` with block 32 reports
`CP_CTX_FAULT = 6`, `CP_CTX_FAULT_PC = codeAddr + 8`,
`CP_CTX_FAULT_OPCODE = 1` (DISPATCH), `CP_CTX_FAULT_ADDR_* = 0` and
`CP_CTX_FAULT_INFO = 0x1` (valid, context 0, lane 0, warp 0, no access). A
read-only instruction fetch that faults reports `access = 3` and
`PC = address = faulting VA`; a data page fault reports `1`/`2` and the
faulting VA.

This increment deliberately does **not** save/restore RF, shared memory,
scoreboards or reconvergence state, and does not implement mid-command
preemption. The record is diagnostic evidence, not a replayable architectural
snapshot.

## 8. Reset and ordering

- Reset clears the head pointer to 0, `fenceAck` to 0, IRQ status, fault and
  scratch registers. The host should also set `ringTail = 0` (or the intended
  producer position) at reset.
- Commands execute strictly in ring order within each context. The default
  serial mode has no prefetch of the next command and no out-of-order
  completion. In the opt-in A5d.2 overlap mode (§9.17) two independent queue
  contexts (a parked graphics DRAW and compute-class commands) can make
  progress concurrently on separate physical engines; each context still
  retires its own ring strictly in order and has independent head/fence/IRQ
  state. The default (all A5D2_CTL clear) remains strictly one command at a
  time.
- The CP issues `MEMBAR.GPU`-equivalent ordering by construction: a command
  observes all memory effects of its predecessor because it does not start
  until the predecessor retires. There is no separate cache to flush; the
  memory master is the point of coherence.

## 9. Integration notes

### 9.1 Implemented top-level wiring

- `AuroraTop` instantiates `CommandProcessor`, which instantiates its
  `DrawEngine`, `Rasterizer` and `ROP` are the same blocks the legacy host
  path uses.
- The CP memory master is the `(numCU+1)`-th input of the CU `MemArbiter`, so
  it shares the existing primary GPU memory port. No top-level port was added;
  the rasterizer and ROP keep sharing the second graphics port as before.
- The workgroup scheduler takes one launch stream. `CP_ENABLE` selects it:
  clear = the legacy host path generates `launchGrid` micro-workgroups from
  the `CODE_ADDR`/`CONST_ADDR`/`GRID`/`BLOCK`/`ENTRY` registers on
  `CONTROL.start`; set = the CP's `launch` port is forwarded instead and the
  host path is gated off. `wgDone` is returned to the CP only in CP mode and
  always counted by the host completion counter, but the host
  `STATUS.done`/`FENCE_ACK` completion is gated off in CP mode, so a
  completion is never counted by both paths.
- `raster` and `rop` control are muxed by `CP_ENABLE` between the CP and the
  legacy host registers. The host `RASTER_*`/`ROP_*` registers are ignored
  while CP mode is enabled.
- `clockCount` is the top's free-running 64-bit cycle counter.

`CP_ENABLE` must only change while the GPU is idle. Toggling it mid-grid
leaves the scheduler's per-CU busy state tracking the old source; there is no
live hand-over.

### 9.2 Caveats

- **Single outstanding memory request.** Header and descriptor fetches are
  serialized. A 128-byte DRAW descriptor takes four line reads. This is
  functional, not performance-optimal.
- **Sequential workgroup launches.** DISPATCH/VS/FS throughput is limited by
  one launch + completion per workgroup. Pipelining is a later optimization;
  the ABI does not change.
- **Code addresses are 32-bit.** `KernelLaunch.codeAddr`/`entryPc` are 32-bit
  in the current CU. Descriptors carry a 64-bit field but the upper 32 bits
  must be zero. Data addresses are 40-bit.
- **Grid/block limits.** Bounded 3-D dispatch is supported: each grid axis is
  `1..65535` with total workgroups `1..2^32-1` (overflow rejected), and each
  block axis is `1..128` with a total of `1..128` threads per workgroup. The
  legacy `gridDim`/`blockDim` totals remain 16/10-bit outputs for 1-D
  consumers; the per-axis `gridX/Y/Z` and `blockX/Y/Z` fields carry the full
  shape. Workgroup IDs are x-fastest, and CP preemption saves/restores the
  same linear next-workgroup cursor, so a paused 3-D grid resumes at the exact
  next workgroup.
- **Ring constraints.** Power-of-two size, 64-byte base alignment, 16-byte
  pointer alignment in the legacy mode and 4-byte (dword) pointer alignment
  in packet mode. These are checked and fault rather than silently
  misbehaving. Packet mode additionally rejects zero/oversized/mismatched
  counts, unknown opcodes/flags, truncated packets and packets that cross the
  ring wrap boundary (§2.1).
- **Ring memory publication (SoC).** The CP fetches a 64-byte line for every
  command header. On the RV32I SoC the host CPU writes the backing SRAM
  directly while the CP reads through the GPU L2. Since G4.3 every CPU store
  to SRAM is announced on the GPU's coherent host-write aperture: the L2
  writes back a dirty ring line, invalidates it, and quiesces device requests
  until the store has committed (see
  [`03-memory-model.md` §3.3](03-memory-model.md#33-coherent-host-write-aperture-g43-first-increment)).
  A command appended to a line the CP already fetched is therefore visible on
  the next ring fetch, with no host-side maintenance. The per-context rule is:
  **all ring stores below the new `CP_CTX_TAIL` complete before the doorbell
  MMIO store is issued**, so the doorbell is a release-like publication point
  for that context; `CP_CTX_PUBLISHED` counts rung doorbells and the L2
  `L2_COH_*` counters report the coherence work.
  The explicit fallback is still available for diagnostics and for hosts
  without the aperture: publish into a fresh 64-byte line, or flush the L2
  (`L2_CTL` bit1, poll `L2_STATUS` bit2), invalidate it (`L2_CTL` bit2), then
  ring `CP_CTX_TAIL`. `tests/cp/cp_ctx_tb.cpp` uses a coherent TB memory
  model; `tests/soc/run_soc.sh --ring-multi` rewrites already-fetched ring
  lines (fault repair at `0x40`, final `0x60`/`0x70` commands) and checks that
  the CP observes them without the flush/invalidate sequence.
- **A5d.2 overlap boundary.** The opt-in `A5D2_CTL.bit0` overlap path only
  runs dedicated compute-class (`engine=2`) contexts while a graphics `DRAW`
  is parked; shared/legacy contexts and further graphics commands wait until
  the park finalizes. One graphics command may be parked at a time, at most
  one compute-class command is in the CP front-end at a time, and the two
  engines share the top's single launch/wgDone stream (one outstanding
  workgroup launch overall; with the default single CU this overlaps compute
  shading with the graphics fixed-function raster/early-Z/ROP pipeline, not
  two simultaneous CU workgroups). The bounded hazard monitor checks at most
  the last four lines written by each pipeline and only write/write
  collisions during the parked window; use disjoint ranges or explicit
  fences for ordering, and treat a detected hazard (`0x5f` on both
  contexts) as a fatal overlap error requiring clear/repair/reset. Parked
  commands are outside the per-context hang-watchdog counter while parked;
  `reset` of the parked context aborts only that pipeline. Default serial
  behavior is unchanged when `A5D2_CTL` is clear.
- **COPY/FILL bounds (A5b/A5c).** Opcodes 3 and 4 are bounded synchronous
  COPY/FILL commands (§5.1), not a general async DMA engine: arbitrary
  byte-granular addresses/lengths up to 64 KiB, descriptor 32-byte alignment,
  deterministic overlapping memmove COPY direction, optional strict
  no-overlap mode (`0x59`), and bounded lists of 1..16 64-byte entries with
  all-or-nothing validation, pairwise-disjoint destination ranges,
  stop-at-fault sequential execution, per-entry CP-VM translation and
  `COPY_LIST_*` evidence (`0x1e58..0x1e73`). There is still no async
  multi-queue overlap, cache-policy hint or separate DMA/device-IOMMU
  translation. Unsupported/unknown opcodes still fault `0x40`; a bad
  COPY/FILL descriptor/argument/list faults `0x57`/`0x58`/`0x59`.
- **WAIT is single-producer per context; WAIT_OTHER is cross-class only.**
  See §6.3; a same-context WAIT for a sequence this context cannot produce
  times out, and WAIT_OTHER waits only on the opposite engine class (not an
  arbitrary named context). Cross-ring dependencies within one class remain
  the scheduler's job.
- **Fault recovery.** `clearFault(i)` only clears context `i`'s CP state.
  In-flight CU work for that context is not cancelled; reset/drain it first if
  a clean restart is required. `reset(i)` clears the same CP runtime state
  and aborts its in-flight CP command, but still does not cancel launches that
  the CUs/rasterizer/ROP may be executing.
- **Unified virtual memory scope (A1a).** When at least one ring context has
  `CP_CTX_PT_ENABLE=1`, the CP applies the active context's `CP_CTX_PT_*`
  record to the per-CU MMUs (G7.2) **and** to its own Sv39 translation unit
  (§1.2.1, §9.7). Kernel instruction fetch/data and CP ring, descriptor and
  `TIMESTAMP`, `QUERY_BEGIN`/`QUERY_END` and COPY/FILL descriptor, list-entry
  and line addresses are translated; rasterizer/ROP and scratch/register
  traffic are not. The COPY/FILL engine uses the CP memory/translation path
  (`0x4a` descriptor/list-entry and `0x5a`/`0x5b` data faults)
  but there is still no independent DMA/device-IOMMU master or translation for
  rasterizer/ROP/MCU-apart-from-its-own-IOMMU traffic, full nested two-stage
  translation across engines (the bounded graphics-path VA->GPA->HPA two-stage
  slice is described in §9.13 and `docs/mmu-integration.md` §9), or a
  PCIe-class page-request path; the bounded invalidation protocol is §9.14 /
  `docs/mmu-integration.md` §10.
  The host must reprogram the record only while the context is idle. A
  schedule-time root/ASID change is detected by the ASID→satp shadow and
  pulse flush-by-ASID to the CU MMUs, CP-VM unit and graphics TLB; a PTE
  update under the same root/ASID needs an explicit
  `CP_VM_FLUSH_ASID`/`CP_VM_FLUSH` (or the legacy
  `MMU_FLUSH_ASID`/`MMU_FLUSH`, which also reaches the CP-VM and graphics
  units). Otherwise the legacy global `MMU_*` window still drives the CU MMUs
  unchanged, so a single-ring driver that used `MMU_ENABLE` with the CP keeps
  its old behaviour. With all CP rings disabled, the legacy host graphics path
  uses `MMU_ENABLE`/`SATP`/`SH_MMU_VMID` for graphics translation (reset
  `MMU_ENABLE=0` stays physical).
- **No memory error response.** `AuroraMemPort` has no error channel; a
  non-responding or malformed memory target is detected only by the watchdog.
- **Fence sampling.** `fenceSeq` is sampled when the fence is retired (DRAW
  completion or `fence-after`), so the host should program it before ringing
  `ringTail` if a specific sequence must be acknowledged.
- **Host-path coexistence.** The legacy MMIO launch/raster/ROP registers still
  work while `CP_ENABLE` is clear, but they are not usable concurrently with
  the ring. Use one source at a time (the `CP_ENABLE` bit enforces the mux).
- **`busy` semantics.** `ringStatus[i].busy` is high while that context's
  command is executing and drops between commands and in the fault state.
  `busy` is the OR over contexts. Between two commands of the same context
  the CP is idle for at least one cycle; a scheduler that waits for `busy`
  rather than the head falling should step one more cycle before concluding
  the ring drained.
- **Boundary-first preemption.** `rings[i].preempt` is sampled by the
  scheduler at a command boundary. The CP cannot abort a command in flight,
  so a long DISPATCH/DRAW finishes before the context yields. Clearing
  `preempt` resumes the context at its saved head.

### 9.3 BAR0 register map (RV32I SoC)

The CP window is `0x0180..0x01bc`, above the ROP block and below the
rasterizer debug registers. All registers are 32-bit little-endian; the RV32I
SoC reaches them through AXI4-Lite (`0x8000_0180` etc.).

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x0180` | `CP_ENABLE` | R/W | bit0: 1 = ring owns launch/raster/ROP |
| `0x0184` | `CP_RING_BASE` | R/W | ring base, 64-byte aligned (low 32 bits; upper bits zero-extended/read as 0) |
| `0x0188` | `CP_RING_SIZE` | R/W | ring bytes, power of two, >= 64 |
| `0x018c` | `CP_RING_TAIL` | R/W | doorbell: 16-byte-aligned producer byte offset |
| `0x0190` | `CP_RING_HEAD` | RO | consumer byte offset, advanced after each retired command |
| `0x0194` | `CP_FENCE_SEQ_LO` | R/W | host fence sequence, low 32 bits |
| `0x0198` | `CP_FENCE_SEQ_HI` | R/W | host fence sequence, high 32 bits |
| `0x019c` | `CP_FENCE_ACK_LO` | RO | completed fence, low 32 bits |
| `0x01a0` | `CP_FENCE_ACK_HI` | RO | completed fence, high 32 bits |
| `0x01a4` | `CP_IRQ_STATUS` | RO | bit0 done, bit1 fault, bit2 fence |
| `0x01a8` | `CP_IRQ_MASK` | R/W | per-bit interrupt mask |
| `0x01ac` | `CP_IRQ_CLEAR` | W1P | write bit0=1 to clear the sticky status |
| `0x01b0` | `CP_STATUS` | RO | bit0 busy, bit1 fault, bit2 enable, bit3 hang (context 0) |
| `0x01b4` | `CP_FAULT` | RO | 8-bit fault code (§7) |
| `0x01b8` | `CP_CLEAR_FAULT` | W1P | write bit0=1 to clear the fault and resume |
| `0x01bc` | `CP_ROP_PASSED` | RO | fragments passed by the last CP-driven ROP job |

`CPU` here means the integrated RV32I SoC; an SoC AXI4-Lite bridge exposes the
same layout. `fenceSeq`/`fenceAck` are 64-bit in the CP and split into two
32-bit registers; write `_HI` before `_LO` only if the low half could
transiently acknowledge a fence the host has not yet finished preparing (the
CP samples `fenceSeq` when a fence retires, so programming both halves before
ringing `RING_TAIL` is sufficient).

### 9.4 Per-context BAR0 register bank (`0x1350..0x13ac`)

The legacy window above always addresses **context 0**. The G7 bank selects
any hardware context with `CP_CTX_SEL`; `CP_CTX_SEL` resets to 0, so a
single-ring driver that never touches the bank is unaffected. Out-of-range
selector writes are ignored (the field is `log2(cpContexts)` bits).

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1350` | `CP_CTX_SEL` | R/W | selected context index (0..3) |
| `0x1354` | `CP_CTX_ENABLE` | R/W | bit0 enable of the selected context |
| `0x1358` | `CP_CTX_BASE_LO` | R/W | ring base `[31:0]`, 64-byte aligned |
| `0x135c` | `CP_CTX_BASE_HI` | R/W | ring base `[39:32]` |
| `0x1360` | `CP_CTX_SIZE` | R/W | ring bytes, power of two, >= 64 |
| `0x1364` | `CP_CTX_TAIL` | R/W | per-context doorbell, 16-byte aligned |
| `0x1368` | `CP_CTX_HEAD` | RO | consumer byte offset for the selection |
| `0x136c` | `CP_CTX_FENCE_SEQ_LO` | R/W | host fence sequence, low 32 bits |
| `0x1370` | `CP_CTX_FENCE_SEQ_HI` | R/W | host fence sequence, high 32 bits |
| `0x1374` | `CP_CTX_FENCE_ACK_LO` | RO | completed fence, low 32 bits |
| `0x1378` | `CP_CTX_FENCE_ACK_HI` | RO | completed fence, high 32 bits |
| `0x137c` | `CP_CTX_IRQ_STATUS` | RO | bit0 done, bit1 fault, bit2 fence |
| `0x1380` | `CP_CTX_IRQ_MASK` | R/W | per-bit interrupt mask |
| `0x1384` | `CP_CTX_FAULT` | RO | 8-bit fault code (§7) |
| `0x1388` | `CP_CTX_STATUS` | RO | bit0 busy, bit1 fault, bit2 enable, bit3 pending, bit4 hang |
| `0x138c` | `CP_CTX_CLEAR_FAULT` | W1P | clear the selected context's fault/hang (and hang evidence) and resume at its head |
| `0x1390` | `CP_CTX_IRQ_CLEAR` | W1P | clear the selected context's sticky IRQ status |
| `0x1394` | `CP_CTX_RESET` | W1P | reset the selected context's head/fence/IRQ/fault/scratch |
| `0x1398` | `CP_CTX_PRIORITY` | R/W | 2-bit scheduler priority, 3 highest |
| `0x139c` | `CP_CTX_PREEMPT` | R/W | bit0 boundary-first preempt request |
| `0x13a0` | `CP_CTX_PENDING` | RO | bitmask of contexts with `head != tail` |
| `0x13a4` | `CP_CTX_ACTIVE` | RO | context executing a command (stale when idle) |
| `0x13a8` | `CP_CTX_COUNT` | RO | number of hardware contexts (4) |
| `0x13ac` | `CP_CTX_PUBLISHED` | RO | doorbells rung for the selected context (G4.3 publication evidence) |
| `0x13b0` | `CP_CTX_PT_ENABLE` | R/W | bit0: 1 = this context runs with CP and CU translation (G7.2/A1a) |
| `0x13b4` | `CP_CTX_PT_SATP_LO` | R/W | `satp[31:0]`: root PPN for the selected context |
| `0x13b8` | `CP_CTX_PT_SATP_HI` | R/W | `satp[63:32]`: MODE `[31:28]`, ASID `[27:12]` |
| `0x13bc` | `CP_CTX_PT_VMID` | R/W | VMID tag `[7:0]`; consumed as a shared-TLB/PWC tag in `sharedMmu=true` builds (stored/provenance otherwise) |
| `0x1740` | `CP_CTX_ENGINE` | R/W | selected context queue-engine class: 0 shared/legacy (reset default), 1 graphics, 2 compute, 3 reserved (faults `0x56`) (A1c) |
| `0x13ec` | `CP_CTX_WATCHDOG` | R/W | hang threshold in CP clock cycles; 0 disables (G7.6) |
| `0x13f0` | `CP_CTX_HANG_HEAD` | RO | head of the command that tripped the watchdog |
| `0x13f4` | `CP_CTX_HANG_OPCODE` | RO | opcode at that head; 0 = header never arrived |
| `0x1410` | `CP_CTX_FAULT_PC` | RO | precise fault evidence: faulting CU PC (§7.2) |
| `0x1414` | `CP_CTX_FAULT_ADDR_LO` | RO | faulting virtual address `[31:0]` |
| `0x1418` | `CP_CTX_FAULT_ADDR_HI` | RO | faulting virtual address `[63:32]` |
| `0x141c` | `CP_CTX_FAULT_OPCODE` | RO | opcode at the faulting command head |
| `0x1420` | `CP_CTX_FAULT_INFO` | RO | valid/context/lane/warp/access (§7.2); bits `[24:17]` detailed CP-VM code |
| `0x14f8` | `CP_CTX_WG_PROGRESS` | RO | next workgroup index while a DISPATCH runs, saved cursor while paused (G7.7) |
| `0x14fc` | `CP_CTX_SAVED_WG` | RO | saved next-workgroup cursor; valid when `CP_CTX_PREEMPT_STATUS.bit0` |
| `0x1500` | `CP_CTX_PREEMPT_STATUS` | RO | bit0 paused at a WG boundary (or mid-WG checkpoint), bit1 resumed, bit2 deferred, bit3 unsupported mid-command (G7.7), bit4 A2f mid-WG checkpointed cursor |
| `0x1504` | `CP_CTX_PREEMPT_CYCLES` | RO | last request-to-pause drain in CP cycles (or to the command boundary) |
| `0x1508` | `CP_CTX_RESUME` | W1P | write bit0=1 to clear the selected context's preempt request and resume its saved cursor |

The evidence rows sit after the L2 sector/ECC window but are still addressed by
`CP_CTX_SEL`; `CU_FAULT*` (`0x1424..0x1430`) is a separate CU0 window. The G7.7
rows live in the free slots after the G6.3 early-Z block (`0x14e0..0x14f4`)
and before the G7.4 MCU extension (`0x1520`).

### 9.5 Context scheduler, isolation and preemption

- A context is **runnable** when `enable=1`, `fault=0`, `preempt=0`,
  `reset=0` and `head != tail`.
- Every command is executed to completion for one context; the scheduler runs
  only at the command boundary. A1c splits contexts into two engine classes:
  the graphics class (shared/legacy 0 and dedicated graphics 1) and the
  compute class (dedicated compute 2). Within each class the scheduler picks
  the highest `priority`, with round-robin ties from `lastServed` (priority 3
  can starve lower priorities). When both classes have runnable work a fair
  command-boundary arbiter alternates classes (one command from each in turn).
  By default only one command owns the shared `DrawEngine`/raster/ROP/CU
  execution path at a time, so execution serializes at that resource while
  each engine's doorbell/head/fence/IRQ/fault state stays independent. With
  `A5D2_CTL.bit0` enabled (off by default, §9.17), a graphics `DRAW` parks on
  the graphics engine's fixed-function stages and a dedicated compute context
  executes on a second physical `DrawEngine`, giving real concurrent/braided
  progress with independent heads/fences/IRQs; the two engines still share
  the single CU launch/wgDone port through a bounded arbiter. The evidence
  window §9.9 counts per-class pending/both-pending/serial-block cycles,
  retired commands, arbitration switches and class faults; the A5D2 window
  adds parked/overlap/both-busy/braid/hazard counters.
- Head, fence ack, IRQ status, fault latch/status, scratch and the GPU
  page-table record are per-context registers, so a context switch never loses
  ring or address-space state; a YIELD only needs the scheduler to choose
  another runnable context.
- **Page tables (G7.2/A4a/A1e).** `CP_CTX_PT_ENABLE/SATP_LO/SATP_HI/VMID`
  hold the selected context's Sv39 `satp` and enable. The CP drives the CU
  MMU, CP-VM unit and graphics memory translator with the executing context's
  record, so the satp is stable before that context's first command can
  launch. A small direct-mapped ASID→satp shadow remembers which satp filled
  the cached entries for recent ASIDs. If the incoming ASID's shadow entry
  still matches its satp, the TLB/PWC entries are reusable and the switch
  needs no flush; otherwise (same ASID repointed at a new root, first use of
  the ASID, or a shadow collision) the CP pulses `flushAsid` for the incoming
  ASID before the command executes. A collision only adds a safe extra flush
  never an alias. The VMID is consumed as a shared-TLB/PWC tag when
  `sharedMmu=true` and otherwise stored as a provenance tag. Program the
  record while the context is disabled or idle. A kernel/DRAW in each context
  can map the same GPU VA to a different PA; the SoC `--ring-multi` mode and
  `gfxvm_rtl` prove this for CU/CP and graphics buffers, and a page fault in
  one context does not disturb the other.
- A fault removes only the active context from the runnable set, leaves its
  head at the faulting command and sets its IRQ fault bit. Others keep
  draining. `clearFault(i)` resumes that context at the same head. If a
  context reset/fault aborts the CP while a CP-VM or shared-MMU translation
  is already in flight, the orphan response is drained (the CP only observes a
  response in its translation-wait states) so repair+`clearFault` retry
  cannot wedge the single-response unit.
- `reset(i)` clears context `i`'s head/fence/IRQ/fault/scratch and aborts its
  in-flight CP command (including the launch the shared `DrawEngine` is
  waiting on), but does not touch any other context and does not reset the
  base/size/tail configuration or the `CP_CTX_PT_*` page-table record.
  Already-launched CU/rasterizer/ROP work is
  **not** cancelled; drain it separately. The host should disable the context
  or set `tail = 0` first if the reset ring should not replay.
- `preempt(i)` is a preemption request. For a **DISPATCH** it now stops at the
  next workgroup boundary (§9.6) and saves the cursor; with the opt-in A2f
  profile it instead checkpoints the in-flight workgroup at a safe instruction
  boundary (or rejects the unsupported state and falls back to the workgroup
  boundary); for `DRAW` and every
  other command it remains command-boundary: the current command finishes, the
  context is skipped while `preempt` is set, and clearing it resumes at the
  saved head. `CP_CTX_RESUME` is an explicit equivalent of clearing the bit.
  This is a software-scheduling tool; it cannot abort a long DRAW or an
  individual workgroup that does not drain (the watchdog reports that case).
- Hang detection is per context: `CP_CTX_WATCHDOG` is a cycle threshold that
  arms only while that context owns an in-flight command and clears at
  completion. On expiry it latches `0x48` for that context, records
  `CP_CTX_HANG_HEAD`/`_OPCODE` for diagnostics, sets the hang status and fault
  IRQ, and removes only that context from the runnable set. `clearFault(i)`
  clears the hang and resumes at the saved head; the host must repair or
  disable the offending command first or it will trip again. `reset(i)` is the
  full recovery path. The counter is not armed for an idle/enabled ring, and
  a non-zero threshold is ignored while the command is not in flight.

### 9.6 Mid-grid preemption and context restore (G7.7)

A compute grid is a sequence of workgroups launched one at a time by the shared
`DrawEngine`. G7.7 adds a **workgroup-boundary** stop for a `DISPATCH`; no
workgroup is ever split and no instruction, warp, register file or shared
memory is saved.

Request and resume:

- Set `CP_CTX_PREEMPT.bit0` (or drive `rings[i].preempt`). The CP samples it
  only after the in-flight workgroup returns `WgDone` and before the next WG
  launches. The paused command records the validated descriptor, the next-WG
  cursor, its engine phase/counts and the opcode; the ring head stays at the
  DISPATCH command, so the context is not retired and its fence sequence/ack,
  fault evidence, page table and scratch remain untouched.
- `CP_CTX_WG_PROGRESS` reports the live next-WG index while the grid runs and
  the saved index after the pause. `CP_CTX_SAVED_WG` is that saved cursor;
  `CP_CTX_PREEMPT_STATUS.bit0` says it is valid.
- The context is skipped while the request is held, so another context's ring
  can run. Clear the request (or write `CP_CTX_RESUME`) to make it runnable
  again; the CP re-issues the saved descriptor with `startIdx=savedWg` and the
  grid continues at exactly that workgroup. Head advances only when the
  DISPATCH finally retires.
- `CP_CTX_PREEMPT_CYCLES` records the request-to-pause drain (one workgroup's
  completion). The drain is bounded by the normal `WgDone` latency; a
  workgroup that never drains is not silently paused — the per-context hang
  watchdog (`0x48`) reports it, as in §9.5.
- Rejection/reporting: a request during `DRAW` or another multi-phase command
  sets `PREEMPT_STATUS.bit2` (deferred) and `.bit3` (unsupported mid-command)
  and takes effect only at the command boundary. A `DISPATCH` that reaches its
  final workgroup before pausing sets only `.bit2`. `reset(i)` drops any saved
  record. Attempts inside a workgroup, with barriers outstanding, or with any
  other unsupported state therefore report and drain/abort; they never corrupt
  a partial workgroup.

The state saved per context is exactly what can change between workgroups:
the CP ring head (implicitly, by not advancing it), fence sequence/ack, IRQ and
fault records, the selected page-table record, the dispatch descriptor
(`codeAddr`, `constAddr`, `entryPc`, `GRID`/`BLOCK` dimensions) and the
next-workgroup index. CU state is not saved because the CP waits for `WgDone`,
which is emitted only after the workgroup's CU state has drained.

#### 9.6.1 A2f bounded mid-workgroup checkpoint/restore (opt-in)

The A2f profile is configured per context through the disjoint host window
`A2F_*` at `0x1f80..0x1fff`; `A2F_CTL.bit0` is the global profile enable and
`A2F_CTX_CTL.bit0` enables the selected context (`A2F_CTX_SEL`). Each enabled
context supplies `A2F_SPILL_BASE_LO/HI` and `A2F_SPILL_SIZE`; the CU receives
the active context's config from the top together with `CP_CTX_PREEMPT`.
The A2F window also exposes status, last checkpoint/restore metadata, sequence,
cycle/byte counters, rejection/fault code/context and per-context state
readback. All of it is host-observable evidence; no host backdoor writes or
reads the CU state directly.

**Quiesce and side-effect contract.** On an accepted request the CU stops
issuing new instructions and waits at a safe instruction boundary: no
instruction is in decode/execute/path-walk state, no LSU slot or response is
outstanding, no texture/fence/multi-cycle unit is active, and no pending
SHARED/GLOBAL request remains. Existing in-flight instructions run to
completion, so completed stores are architecturally committed and persist
through the checkpoint; there is no partially executed instruction or partial
store captured. On rejection the CU simply resumes the unchanged in-flight
workgroup.

**Spilled format (little-endian, 64-byte lines through the CU `spill` master,
which joins the top arbiter/L2 path like any other device master).** The
fixed state region starts with a 16-word header: magic `0x41324631`, version
`1`, `wgId`, context id, `codeAddr`, `entryPc`, 64-bit `constAddr`,
grid/block counts and 3-D axes, `smemWords` (touched LDS high-water words),
`stateWords` (fixed `3272` raw words including the header for the
1-CU/2-warp/32-lane build) and flags. The section-aligned header/state region
continues with per-warp metadata (PC, active/exited masks, mask depth and
barrier flags), `W*8` predicate masks, `W*16` uniform registers, all
`W*L*32` GPRs ordered per warp/register with 16 lanes per line, exit codes,
and the complete mask/reconvergence stack (`msReconv`, `msSaved`, `msWait`,
`msPendCount`, `msPendMask`, `msPendPc`, 16 pending entries per line), padded
to a line boundary (raw `3272` words, padded state bytes `13,120` on the
default 1-CU/2-warp/32-lane build).
The shared-memory section follows at `align64(state)` and contains the touched
LDS words only (high-water bounded, final line strobed). Spill
budget validation is loud: an unaligned/zero/out-of-range/overflowing window
rejects code `8`, a too-small state/warp budget rejects code `6`, and a
window that fits the state but not the touched LDS rejects code `7`.

**Unsupported states.** Active/in-flight global/shared atomics reject code `1`;
active barriers or fences reject code `2`; active texture operations reject
code `3`; texture-gradient/derivative operations reject code `4`; and active
multi-cycle fragment-unit state rejects code `5`; quiesce timeout rejects code
`9`. A reject pulses `ckptDone` with `ckptAccept=0` and the code, leaves the
CU running unchanged, and increments `A2F_REJECTS`/latches `A2F_FAULT`; the CP
marks the request rejected for that assertion and falls back to the normal
workgroup-boundary pause (so the host still sees a bounded pause and can
resume). `reset(i)`, `clearFault(i)` or a new preempt request clears the
one-shot rejection latch.

**Resume and restore.** After an accepted checkpoint the CU stays halted with
`CP_CTX_SAVED_WG = in-flight wgId`, `CP_CTX_PREEMPT_STATUS.bit0|bit4` set and
the CP head still at the `DISPATCH`. Clearing `preempt`/writing
`CP_CTX_RESUME` re-launches that same workgroup with `checkpointRestore=1`.
The CU reads the header/state lines and touched LDS back, validates
magic/version/context/wg/code/entry-PC/state-word/smem-word/budget fields
(bad header faults `0x5e` with
`A2F_FAULT` evidence and the normal per-context fault path), restores every
architectural field before the first fetch, and then runs to `WgDone`; later
workgroups continue normally. `A2F_RESTORES`/`A2F_BYTES_RESTORED` and
last-restore wg/PC evidence are updated on completion. A reset clears
per-context checkpoint-valid state; spill memory contents remain ordinary GPU
memory until overwritten.

### 9.7 CP-side page-table translation, TLB policy and evidence (A1a)

The CP-side unified virtual-memory translation follows the concept in
[`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md) (A1a) and the
semantics in §1.2.1. Translation is per active context: `ptEnable=0` bypasses
the CP-VM unit (context 0's reset default), while `ptEnable=1` translates
`ring.base + ringOffset`, descriptor granules and `TIMESTAMP` payloads through
that context's `satp`. The same record still drives the CU MMUs, so a context
has one address space for CP metadata and shader accesses.

**TLB/PWC policy.** The CP-VM unit is the shared Sv39 `MMU` block under the
`CpVMU` module name: 32-entry fully associative TLB and 8-entry fully
associative page-walk cache, both ASID-tagged (`G` leaves match every ASID).
The walker emits PTE line reads on `mmuMem`, which joins the shared
arbiter/L2 stream in `AuroraTop`. On a context switch the existing 16-entry
direct-mapped ASID→satp shadow decides whether the incoming ASID is known to
belong to the incoming `satp`:

- Shadow hit (same ASID still bound to the same `satp`, including a stable
  root): no shootdown; cached entries remain valid.
- Shadow miss (first use after reset, same ASID repointed at a different
  root, or a collision): the CP pulses flush-by-ASID for the incoming ASID
  before the first ring fetch; this reaches both the CP-VM unit and the CU
  MMUs. A collision can only add a safe extra flush, never alias.
- Distinct ASIDs are isolated by the TLB/PWC tags even without a flush.
- The CP does not automatically flush when a PTE changes under an unchanged
  root/ASID. The host must update the PTE, make it visible, then pulse
  `CP_VM_FLUSH_ASID` (or `CP_VM_FLUSH`, or the legacy `MMU_FLUSH_ASID`/
  `MMU_FLUSH`, which also reaches the CP-VM unit) before resuming affected
  work. Program `CP_CTX_PT_*` only while the context is disabled/idle.
- `CP_VM_FLUSH` is a one-shot flush-all (including global entries);
  `CP_VM_FLUSH_ASID` takes `wdata[8:0]` as the ASID and drops only its
  non-global entries. Both use the walker's flush-epoch rule so an in-flight
  walk cannot refill a stale entry after the shootdown.

**Counters and shootdown window `0x1600..0x1633`** (free tail after the L1I v2
counters; not a per-CU performance window):

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1600` | `CP_VM_REQUESTS` | RO | CP metadata and COPY/FILL line operations sent through the CP-VM unit (ptEnable=1 only) |
| `0x1604` | `CP_VM_TLB_HITS` | RO | CP-VM TLB hits |
| `0x1608` | `CP_VM_TLB_MISSES` | RO | CP-VM TLB misses that entered the walker |
| `0x160c` | `CP_VM_WALKS` | RO | page walk sequences started |
| `0x1610` | `CP_VM_WALK_LINES` | RO | PTE line reads issued on `mmuMem` |
| `0x1614` | `CP_VM_FAULTS` | RO | CP-VM translation faults delivered |
| `0x1618` | `CP_VM_FLUSH_ASID_COUNT` | RO | flush-by-ASID pulses applied to CP-VM (automatic + host) |
| `0x161c` | `CP_VM_FLUSH_ALL_COUNT` | RO | flush-all pulses applied to CP-VM |
| `0x1620` | `CP_VM_LAST_FAULT_CODE` | RO | bit8 valid, bits `[7:0]` last detailed CP-VM walker code |
| `0x1624` | `CP_VM_LAST_FAULT_ADDR_LO` | RO | last CP-VM faulting virtual address `[31:0]` |
| `0x1628` | `CP_VM_LAST_FAULT_ADDR_HI` | RO | last CP-VM faulting virtual address `[63:32]` |
| `0x162c` | `CP_VM_FLUSH` | W1P | write bit0=1 for a CP-VM flush-all |
| `0x1630` | `CP_VM_FLUSH_ASID` | W | writing `wdata[8:0]` pulses CP-VM flush-by-ASID for that ASID |

The counters are free-running since reset (the per-context fault evidence is
cleared by `clearFault`/`reset`; the `CP_VM_LAST_FAULT_*` registers are
post-mortem state). `tests/test_host_regs.py` checks this window is disjoint
from the L1D/L1I/early-Z/Hi-Z/MCU/preemption blocks.

**Shared hierarchy (`sharedMmu=true`, A1d).** The CP becomes port 0 of the
top-level shared translation service (`docs/mmu-integration.md` §8). Its
requests carry `CP_CTX_PT_SATP` ASID(PASID) plus `CP_CTX_PT_VMID`, the CP
context index and engine class, and the `CP_VM_*` counter fields reflect the
service's port-0 counters. `CP_VM_FLUSH*`, `MMU_FLUSH*`, the automatic
same-ASID root-change flush and the new `SH_MMU_FLUSH_ALL/ASID/VMID` controls
all reach the service; a shootdown drains the hierarchy and invalidates
matching entries filled by the CP or any CU. The shared evidence/control
window is `0x1880..0x18e7` (`SH_MMU_*`: requests, TLB hits/misses/walks, PWC
hits, walk lines, faults, shootdown/flush/invalidation/drain counters,
engine/context/ASID/VMID last-fault attribution, and the three flush controls
plus `SH_MMU_VMID` for the legacy host CU path; see `docs/perf.md` and
`docs/mmu-integration.md` §8.3). With the default `sharedMmu=false` build this
window reads zero and the existing per-engine behavior is unchanged.

**Precise CP-VM faults.** A CP-VM fault latches the faulting context's
`CP_CTX_FAULT` as `0x49` (ring header), `0x4a` (descriptor), `0x4b`
(`TIMESTAMP`), `0x52` (`QUERY_BEGIN` result address), `0x53` (`COND_BEGIN`
predicate address), `0x5a` (COPY source line) or `0x5b` (COPY/FILL
destination line), does **not** advance
that context's head, does not issue a physical data request or consume
garbage, and sets the context's fault IRQ;
other contexts keep draining. `CP_CTX_FAULT_ADDR_*` carries the faulting
virtual address, `CP_CTX_FAULT_INFO.access` is 1 for a ring/descriptor read
and 2 for a `TIMESTAMP` write, `CP_CTX_FAULT_OPCODE` is the current command
opcode (0 if the header never arrived), and `CP_CTX_FAULT_INFO` bits
`[24:17]` carry the detailed walker code. `clearFault` resumes at the saved
head once the page table/configuration is repaired; `reset` clears the
context's VM runtime state and evidence. CU MMU faults still use the separate
`MMU_FAULT`/`CU_FAULT` windows and CU/AISA codes 1–7; CP-VM faults never
overwrite them.

Firmware/MCU: the default context 0 remains physical so existing firmware ring
code is unchanged. The MCU aperture exposes the per-context
`CP_CTX_PT_*` registers (`0xd8..0xe4`) and `CP_CTX_SEL`; the A2 queue
descriptor (`SCHED_CONFIG` words 10..12) carries the same `satp`, translation
enable and VMID fields, and the firmware scheduler programs them into the
selected CP context before enabling a queue.

### 9.8 Packet-stream capability, mode, counters and fault evidence (A1b)

The A1b MMIO window sits in the free tail `0x1640..0x1663` after the A1a
`CP_VM_*` block and before the primitive-assembler window at `0x2000`.
Context-scoped rows are selected by `CP_CTX_SEL` like the rest of the CP bank.
`CP_CTX_COND` at `0x1660` is the G6.9c conditional-rendering status word added
at the end of this block (packet window ends at `0x1660`, condition window
`0x1660..0x1663`).

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1640` | `CP_PKT_CAP` | RO | packet ABI capability/version: `[7:0]` version (`1`), `[11:8]` header type (`3`), `[19:12]` max payload dwords (`16`). Reset value `0x00010301` |
| `0x1644` | `CP_PKT_OPCODES` | RO | supported packet-opcode bitmap: bits 0..13 = `0x3fff` |
| `0x1648` | `CP_CTX_RING_MODE` | RW | selected context framing mode: bit0 `0` = legacy 16-byte ring (reset default), `1` = packet stream |
| `0x164c` | `CP_PKT_PACKETS` | RO | free-running count of decoded packet commands (header+payload accepted into command decode) |
| `0x1650` | `CP_PKT_PAYLOAD_DWORDS` | RO | free-running count of payload dwords consumed by decoded packets |
| `0x1654` | `CP_PKT_FAULTS` | RO | free-running count of packet validation faults (`0x4c..0x51`) |
| `0x1658` | `CP_CTX_FAULT_PKT_HDR` | RO | selected context: raw 32-bit header word of the last packet validation fault (0 if none/cleared) |
| `0x165c` | `CP_CTX_FAULT_PKT_OFF` | RO | selected context: ring byte offset of that faulted packet header |
| `0x1660` | `CP_CTX_COND` | RO | selected context conditional state: bit0 active, bit1 skipping, bit2 latched inverted flag, bit3 last predicate nonzero |

`CP_PKT_PACKETS`/`CP_PKT_PAYLOAD_DWORDS` count packets at decode time (a
preempted and resumed DISPATCH is counted once); `CP_PKT_FAULTS` increments on
the packet validation faults only, not on CP-VM faults during packet fetch.
All three reset with the block reset and are not cleared by `PERF_CTL.clear`.
`CP_CTX_CLEAR_FAULT`/`CP_CTX_RESET` clear that context's fault and packet
evidence registers. `tests/test_host_regs.py` checks this window is disjoint
from the L2/L1/early-Z/Hi-Z/MCU/CP-VM blocks and that `sim/main.cpp` mirrors
the offsets.

**Packet producers and firmware scope.** `tests/packet_builder.py` is the
reference host-side helper (`header()`, `nop()`, `dispatch()`, `draw()`,
`fence()`, `wait()`, `timestamp()`, `write_reg()`, `query_begin()`,
`query_end()`, `cond_begin()`, `cond_end()`), and the C++ benches carry their
own equivalent builders. A2 adds firmware-side packet framing control:
the MCU `CP_CTX_RING_MODE` register (`0x100`, selected by `CP_CTX_SEL`) is
programmed from a queue descriptor's framing flag, so a scheduler-owned queue
can run a host/GPU-memory-built packet stream (covered by `--mcu-test`). A2c
adds the firmware packet producer: `MCU_CMD_PKT_JOB` (`0x49`) builds
type-3 packet header+payload streams and DISPATCH/DRAW/control descriptors in
GPU memory from a compact 31-word job spec, arms a packet-mode queue and
publishes ring base/tail/head/count evidence in the `A2C_PKT_*` window; see
[`11-gpu-mcu.md`](11-gpu-mcu.md) §4.12 for the exact bounded subset,
alignment and ring-write rules. The `MCU_CMD_LAUNCH` shortcut remains
legacy-framed; host-side packet production, indirect buffers inside packets
and multi-job firmware packet chaining are unchanged future work.

### 9.9 Dedicated queue-engine evidence and kernel command interface ring (A1c)

`CP_CTX_ENGINE` (`0x1740`, selected by `CP_CTX_SEL`) holds the 2-bit context
engine class. Reset value 0 keeps every existing four-context ring on the
shared/legacy graphics-capable class, so the pre-A1c single-ring and
four-context ABIs are unchanged. Dedicated class 1 accepts DRAW/NOP/FENCE/
WAIT/WAIT_OTHER/TIMESTAMP/WRITE_REG/QUERY/COND and rejects DISPATCH with
`0x55`; class 2 accepts DISPATCH/NOP/FENCE/WAIT/WAIT_OTHER/TIMESTAMP/
WRITE_REG/COND and rejects DRAW/QUERY_BEGIN/QUERY_END with `0x55`. Class 3
faults `0x56` before any ring access. Both classes share the same ring
formats, CP-VM translation, packet-stream framing, fence/IRQ/fault semantics
and mid-grid preemption mechanism.

The free-running A1c CP evidence window sits at `0x16e0..0x1704` and is
disjoint from the earlier CP/L2/MCU/L1 windows:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x16e0` | `CP_ENG_STATE` | RO | bit0 graphics runnable, bit1 compute runnable, bit2 active command is compute; bits `[15:8]` graphics pending context mask, `[23:16]` compute pending context mask |
| `0x16e4` | `CP_ENG_GFX_RETIRED` | RO | graphics-class commands retired |
| `0x16e8` | `CP_ENG_CMP_RETIRED` | RO | compute-class commands retired |
| `0x16ec` | `CP_ENG_GFX_PENDING_CYCLES` | RO | cycles with a runnable graphics-class context |
| `0x16f0` | `CP_ENG_CMP_PENDING_CYCLES` | RO | cycles with a runnable compute-class context |
| `0x16f4` | `CP_ENG_BOTH_PENDING_CYCLES` | RO | cycles both classes had runnable work |
| `0x16f8` | `CP_ENG_SWITCHES` | RO | command-boundary arbitration switches between classes |
| `0x16fc` | `CP_ENG_SERIAL_CYCLES` | RO | cycles the active engine blocked a pending command of the other class on the shared execution resource |
| `0x1700` | `CP_ENG_GFX_FAULTS` | RO | graphics-class context faults |
| `0x1704` | `CP_ENG_CMP_FAULTS` | RO | compute-class context faults |

The **kernel command interface ring** is the firmware-owned control queue
introduced with A1c (detailed in [`11-gpu-mcu.md`](11-gpu-mcu.md) §4.10). The
host configures a 64-byte-aligned power-of-two control ring with mailbox
opcode `MCU_CMD_KCMD_RING_CTL` (`0x70`, a 4-word GPU-memory descriptor:
base_lo/base_hi/size/tail), submits new producer tails with
`MCU_CMD_KCMD_DOORBELL` (`0x71`), clears a latched command fault with
`MCU_CMD_KCMD_CLEAR_FAULT` (`0x72`) and queries packed state with
`MCU_CMD_KCMD_QUERY` (`0x73`). The ring contains 16-byte control records:
word0 `opcode[15:0] | flags[31:16]` (flags low byte is the caller owner token,
high byte reserved zero), word1 `arg0`, words 2/3 little-endian 64-bit
payload. Opcodes are `NOP 0`, `QUEUE_CONFIG 1` (payload = 16-word hardware
queue descriptor address; extends the A2 descriptor with word 13 engine class
and validates ring/VM/owner fields), `QUEUE_ENABLE 2`, `QUEUE_DISABLE 3`,
`QUEUE_DOORBELL 4` (arg0 = queue id, payload = tail bytes), `QUEUE_PREEMPT 5`,
`QUEUE_RESET 6` and `QUEUE_QUERY 7` (payload = output GPU address, 0 = no
write; writes a packed status word with state `[3:0]`, CP context `[7:4]`,
engine `[9:8]`, priority `[11:10]`, packet `[12]`, PT `[13]`, enabled `[14]`,
resume-pending `[15]`, fault code `[23:16]`, dispatch sequence `[31:24]`).
Malformed records latch precise firmware faults `KCMD_ERR_CMD 1`, `QID 2`,
`ENGINE 3`, `RING 4`, `VM 5`, `PERM 6`, `STATE 7`, `ADDR 8` with opcode,
queue id and ring-offset evidence; the ring head does not advance until the
record is repaired and `MCU_CMD_KCMD_CLEAR_FAULT` is issued. The host-visible
firmware mirrors are `KCMD_STATE 0x1710`, `KCMD_HEAD 0x1714`, `KCMD_TAIL
0x1718`, `KCMD_DOORBELLS 0x171c`, `KCMD_CMDS 0x1720`, `KCMD_FAULTS 0x1724`,
`KCMD_LAST_FAULT 0x1728`, `KCMD_FAULT_OFF 0x172c`, `KCMD_ENGINE_ACTIVE
0x1730`, `KCMD_RING_BASE 0x1734`, `KCMD_RING_SIZE 0x1738` and `KCMD_LAST_QID
0x173c`. `MCU_CMD_SCHED_CONFIG`/existing direct CSR context programming remain
supported; the kernel ring is an additive control path, not a security
boundary. A2b adds the `A2B_BASE` window at `0x1760..0x178f` for quantum/
time-slice evidence and the host/user doorbell MMIO trigger; see
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1d/§4.11 and [`perf.md`](perf.md) §3.12.
A2c adds the `A2C_BASE` window at `0x17a0..0x184f` for firmware packet
producer evidence and persistent A/B boot/update/rollback metadata; see
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1e/§4.7/§4.12/§4.13 and
[`perf.md`](perf.md) §3.13.
A2d adds the `A2D_BASE` window at `0x1900..0x197f` for persisted queue-slot
readback/wipe/restore evidence and completion-ring config/tail/count/fault/
last-record evidence; the kernel command-interface ring gains
`KCMD_OP_CQ_CONFIG=8` (payload low word = 4-word config descriptor address,
high word zero; failure latches `KCMD_ERR_CQ=9` plus `CQ_*` source-1 fault
evidence). See [`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1f/§4.14 and
[`perf.md`](perf.md) §3.14.

### 9.10 A2d persisted queue state and device-memory completion records

**Queue-state persistence.** Eight 10-word queue slots live in MCU-surviving
RTL registers (`PERSIST_SLOT_BASE=0x280` MCU MMIO, stride 40 bytes; host
readback via `A2D_QDESC_SEL`/`A2D_QDESC_*`): base low/high, size, tail, fence
low/high, `satp` low/high, packed meta (state, enabled, owner, priority,
packet mode, pt_enable, engine, resume_pending, VMID, valid) and aux (fault
code, dispatch sequence). Persisted global registers hold scheduler enabled
and quantum; the persistent wipe counter counts explicit wipes. Firmware
writes a slot on every descriptor/state mutation (`meta` valid bit last),
runs `persist_restore()` before ready on every boot, validates state/reserved
bits, ring geometry/alignment, engine/priority, tail alignment, Sv39 mode when
translation is enabled, `READY` enabled and `resume_pending`-only-with-READY,
and then restores `CONFIGURED`/`READY`/`DONE`/`FAULT` slots with fresh
transient CP binding (`READY` re-arms when persisted scheduler enable is 1).
Invalid slots are cleared to `EMPTY` and invalidated (`MCU_PERSIST_F_RING=3`
or `BAD_STATE=1`); in-flight `RUNNING`/`PAUSED`/auto-requeued `READY` slots
are marked `FAULT` with `MCU_QUEUE_FAULT_RESTORE=0x60`, persisted as faulted,
and counted via `MCU_PERSIST_F_INFLIGHT=2`, with queue id/observed state in
`A2D_PERSIST_LAST_FAULT` and `A2D_PERSIST_RESTORE_FAULTS`;
`A2D_PERSIST_RESTORED` counts cleanly restored slots. `MCU_CTL.reset` alone
preserves slots/global state and the wipe counter; chip reset zeroes them.
`MCU_CMD_SCHED_PERSIST` (`0x4a` bit0) clears the RAM queue table and wipes the
RTL persisted store/global state; writing `A2D_PERSIST_CTL` bit0 is the host
W1P direct RTL wipe. Either increments `A2D_PERSIST_WIPE_COUNT`.

**Completion ring and record layout.** Configuration is a 4-word little-endian
GPU-memory descriptor (`base_lo`, `base_hi=0`, `size` power-of-two in
`64..0x1000000`, `entry_size` 32 or 64 and `<= size`) with non-zero 64-byte
aligned base and `base+size <= 0x10000000` (256 MiB MCU aperture). It is
applied by mailbox `CQ_CONFIG` (`0x4b`) or kernel-ring `KCMD_OP_CQ_CONFIG=8`
(record low payload word = descriptor address, high word zero; owner byte
ignored, flags high byte reserved zero). Bad pointer/base/size/entry return
`MCU_CQ_ERR_DESC=4`/`ADDR=1`/`SIZE=2`/`ENTRY=3` with status 1 (kernel ring:
`KCMD_ERR_ADDR=8` for bad pointer, `KCMD_ERR_CQ=9` for descriptor validation),
increment `A2D_CQ_FAULTS`, latch `A2D_CQ_STATUS` bit1 and record code/source in
`A2D_CQ_LAST_FAULT`; while fault-latched record writes are suppressed. A valid
config clears the fault latch, resets tail/count/sequence/last-record and sets
`A2D_CQ_STATUS=1`. Firmware writes exact 32-byte little-endian records through
the MCU aperture at `base+tail` (64-byte stride writes 16 words with words
8..15 zero):

| Word | Field |
|---|---|
| 0 | magic `0xA2D0C001` |
| 1 | queue id `[7:0]`, engine `[15:8]` (0 shared, 1 graphics, 2 compute), status `[23:16]`, flags `[31:24]` |
| 2 | monotonic record sequence (`CQ_SEQ` before increment) |
| 3/4 | queue fence low/high |
| 5 | queue head byte index (`last_head`) |
| 6 | payload/tag: COMPLETE 0; FAULT low byte CP fault code; PREEMPT `saved_wg \| (cp_preempt_status<<8)` (or `cp_preempt_status<<8` for deferred/command-boundary fallback); RESET low byte old queue state |
| 7 | reserved zero |

Status/flags: `COMPLETE=0`/flags 0; `PREEMPT=1`/flag bit1 (`0x02`) plus bit3
(`0x08`) for deferred fallback; `FAULT=2`/flag bit0 (`0x01`); `RESET=3`/flag
bit2 (`0x04`). Both mailbox queue reset and kernel-ring queue reset emit a
RESET record for non-empty queues. After writing record words, firmware sets
`tail=(tail+entry)&(size-1)`, increments `CQ_COUNT` and `CQ_SEQ`, stores word
1 in `A2D_CQ_LAST_RECORD`, and publishes `A2D_CQ_*`. Completion config and
evidence are firmware SRAM state reset by MCU reset; the device-memory
records already written remain readable. This is a bounded firmware-written
record log, not a hardware DMA completion ring or completion interrupt.

### 9.11 COPY/FILL engine evidence window (A5b/A5c)

The disjoint `COPY_*` window sits in the free tail `0x1e00..0x1e73` after the
L2 QoS window (`0x1d28`) and before the primitive-assembler window at
`0x2000`. It is block-reset-scoped (not cleared by `PERF_CTL.clear`, context
reset or context fault clear), host read-only, and every 32-bit word is
aligned:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1e00` | `COPY_STATUS` | RO | bit0 busy (`COPY`/`FILL` executing), bit1 last command completed, bit2 last command faulted, bit3 zero, `[7:4]` last context, `[15:8]` last opcode, `[23:16]` most recent fault code, `[25:24]` most recent fault access, `[31:26]` zero |
| `0x1e04` | `COPY_CMDS` | RO | COPY/FILL commands that passed descriptor/argument validation and started the engine (zero-length included; validation faults excluded) |
| `0x1e08` | `COPY_BYTES_COPIED` | RO | cumulative COPY destination bytes completed |
| `0x1e0c` | `COPY_BYTES_FILLED` | RO | cumulative FILL destination bytes completed |
| `0x1e10` | `COPY_LINE_READS` | RO | cumulative successful source line reads (COPY) |
| `0x1e14` | `COPY_LINE_WRITES` | RO | cumulative successful destination line writes |
| `0x1e18` | `COPY_FAULTS` | RO | cumulative faults on COPY/FILL commands (framing/descriptor/argument/overlap/CP-VM/timeouts) |
| `0x1e1c` | `COPY_LAST_OP_CTX` | RO | `[7:0]` last started opcode, `[11:8]` last context, `[12]` last was FILL |
| `0x1e20` | `COPY_LAST_SIZE` | RO | last started command `length_bytes` |
| `0x1e24` | `COPY_LAST_SRC_LO` | RO | last started source address `[31:0]` |
| `0x1e28` | `COPY_LAST_SRC_HI` | RO | last started source address `[63:32]` (zero-extended device address) |
| `0x1e2c` | `COPY_LAST_DST_LO` | RO | last started destination address `[31:0]` |
| `0x1e30` | `COPY_LAST_DST_HI` | RO | last started destination address `[63:32]` |
| `0x1e34` | `COPY_LAST_PATTERN` | RO | last started FILL pattern word |
| `0x1e38` | `COPY_LAST_MODE` | RO | last started descriptor mode bits (bit0 FILL byte mode, bit1 list, bit2 strict overlap) |
| `0x1e3c` | `COPY_LAST_FAULT` | RO | `[7:0]` most recent fault code, `[15:8]` opcode, `[19:16]` context, `[21:20]` access (0 none, 1 load/source, 2 store/destination) |
| `0x1e40` | `COPY_LAST_FAULT_ADDR_LO` | RO | most recent COPY/FILL fault evidence address `[31:0]` |
| `0x1e44` | `COPY_LAST_FAULT_ADDR_HI` | RO | most recent COPY/FILL fault evidence address `[63:32]` |
| `0x1e48` | `COPY_LAST_CYCLES` | RO | CP-clock cycles of the last started COPY/FILL command (start to done/fault/abort) |
| `0x1e4c` | `COPY_LAST_BYTES` | RO | bytes completed by the last started command |
| `0x1e50` | `COPY_LAST_LINES_READ` | RO | source lines read by the last started command |
| `0x1e54` | `COPY_LAST_LINES_WRITTEN` | RO | destination lines written by the last started command |
| `0x1e58` | `COPY_LIST_CMDS` | RO | list-mode COPY/FILL commands that entered execution |
| `0x1e5c` | `COPY_LIST_ENTRIES` | RO | cumulative completed list entries (successful entries) |
| `0x1e60` | `COPY_LIST_LAST_COUNT` | RO | declared entry count of the most recent list attempt |
| `0x1e64` | `COPY_LIST_LAST_HEAD` | RO | completed entries of the last started list (head progress) |
| `0x1e68` | `COPY_LIST_LAST_TAIL` | RO | validated entries of the most recent list attempt (tail progress) |
| `0x1e6c` | `COPY_LIST_LAST_STATUS` | RO | [7:0] state (0 none, 1 validating, 2 active, 3 done, 4 validation fault, 5 execution fault), [15:8] current/fault entry index, [23:16] fault code, [31:24] zero |
| `0x1e70` | `COPY_LIST_LAST_BYTES` | RO | bytes completed by the last started list command |

Started-command fields (`COPY_LAST_OP_CTX`/`SIZE`/`SRC`/`DST`/`PATTERN`/`MODE`
and `COPY_LAST_BYTES`/`LINES_*`/`CYCLES`) update for the most recent command
that entered execution, including one that later faults on CP-VM translation.
For a list command `COPY_LAST_SIZE` is the total validated entry length,
`COPY_LAST_MODE` carries the list descriptor mode (bit1), and the list-*
fields track its declared count, validated tail, completed head, terminal
state/fault index/code and completed bytes. Validation faults before the
engine starts update `COPY_LAST_FAULT*`, `COPY_FAULTS`, the list-* attempt
evidence and the fault bits of `COPY_STATUS` but do not increment `COPY_CMDS`
(or `COPY_LIST_CMDS`). `COPY_LAST_FAULT*` and `COPY_LIST_*` retain the most
recent list/fault evidence after later commands; `COPY_STATUS` bits 1/2
report the latest started/faulted terminal outcome.

### 9.12 Graphics memory translation evidence window (A4a/A1e)

The graphics memory translator is the top-level `GfxMemTranslator` covering
the rasterizer, ROP and primitive-assembler memory ports. The window lives in
the free tail `0x1f00..0x1f37`, after COPY/FILL and before the assembler
window at `0x2000`; `tests/test_host_regs.py` checks it is disjoint.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1f00` | `GFX_VM_REQUESTS` | RO | graphics line requests accepted for translation (`enable=1` only) |
| `0x1f04` | `GFX_VM_TLB_HITS` | RO | graphics TLB hits |
| `0x1f08` | `GFX_VM_TLB_MISSES` | RO | graphics TLB misses entering the walker |
| `0x1f0c` | `GFX_VM_WALKS` | RO | graphics page-walk sequences started |
| `0x1f10` | `GFX_VM_WALK_LINES` | RO | graphics PTE line reads on `mmuMem`/shared walker |
| `0x1f14` | `GFX_VM_FAULTS` | RO | graphics translation faults delivered |
| `0x1f18` | `GFX_VM_FLUSH_ASID_COUNT` | RO | graphics flush-by-ASID pulses (automatic + host) |
| `0x1f1c` | `GFX_VM_FLUSH_ALL_COUNT` | RO | graphics flush-all pulses |
| `0x1f20` | `GFX_VM_LAST_FAULT_CODE` | RO | bit8 valid, `[7:0]` detailed walker code (0..8) or 9 unsupported graphics attribute, bit9 write, `[11:10]` engine (0 rasterizer, 1 ROP, 2 assembler), `[19:12]` context |
| `0x1f24` | `GFX_VM_LAST_FAULT_ADDR_LO` | RO | faulting virtual address `[31:0]` |
| `0x1f28` | `GFX_VM_LAST_FAULT_ADDR_HI` | RO | faulting virtual address `[63:32]` |
| `0x1f2c` | `GFX_VM_LAST_FAULT_TAGS` | RO | `[8:0]` ASID, `[16:9]` VMID, `[21:17]` context, `[23:22]` engine |
| `0x1f30` | `GFX_VM_FAULT_CLEAR` | W1P | bit0: clear sticky `valid`; code/address/tags retained post-mortem |
| `0x1f34` | `GFX_VM_SHARED_FAULT_COUNT` | RO | shared-hierarchy graphics fault count (0 in per-engine builds) |

The counters are free-running since reset. A graphics translation fault
latches CP fault `0x5c`, does not advance the context head, suppresses the
physical memory request and latches the first fault's VA/code/access/engine/
context/tags in this window. A flush-all (`CP_VM_FLUSH`, `MMU_FLUSH`,
`SH_MMU_FLUSH_ALL`) or `GFX_VM_FAULT_CLEAR` clears `valid` while preserving
post-mortem fields; repair the PTE, pulse a flush (e.g. `CP_VM_FLUSH_ASID`),
clear the CP fault and retry. Unsupported graphics line attributes (an atomic
sideband), reserved PTEs, noncanonical 40-bit VAs, bad `satp` MODE and missing
permissions/A-D bits are all rejected loudly with the corresponding detailed
code; the physical path (`ptEnable=0` or legacy `MMU_ENABLE=0`) never counts
requests or walks. See [`mmu-integration.md`](mmu-integration.md) §3.8 for the
complete coverage matrix and tests.


### 9.13 Bounded two-stage translation window (G4.4 slice, `0x1d80..0x1def`)

`TwoStageMmu` extends the per-engine graphics memory translator (`GfxMemTranslator`,
A4a/A1e) with an opt-in stage-2 Sv39 walk from stage-1 GPA to HPA. The 28-word
window lives in the free gap after `SECTOR_END` (`0x1d80`) and before the
COPY/FILL window (`0x1e00`); `tests/test_host_regs.py` checks it disjoint and
`sim/main.cpp` constants mirror `HostRegs`. See `docs/mmu-integration.md` §9
for the full contract and honest limits (opt-in nested stage-1 PTE GPA->HPA
fetch translation in G4.4.3, no ATS/PRI).

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1d80` | `TS_MMU_CAP` | RO | capability word: bit0 present, bit1 Sv39xSv39, bit2 graphics path, bit3 fault-stage, bit4 host flush, bit5 nested stage-1 PTE GPA->HPA walk, `[11:8]` ASID bits=9, `[15:12]` version=1, `[23:16]` max stage-2 VA bits=39 (`0x0027_193f`; zero in `sharedMmu=true` builds) |
| `0x1d84` | `TS_MMU_CTL` | RW | bit0: enable stage 2; bit1: nested stage-1 PTE GPA->HPA walk (requires bit0; reset 0) |
| `0x1d88` | `TS_MMU_S2_SATP_LO` | RW | stage-2 `satp[31:0]` |
| `0x1d8c` | `TS_MMU_S2_SATP_HI` | RW | stage-2 `satp[63:32]`; MODE must be 8 (Sv39) and root PPN within 40-bit PA |
| `0x1d90` | `TS_MMU_FLUSH` | W1P | bit0: flush both stage TLBs/PWCs |
| `0x1d94` | `TS_MMU_FLUSH_ASID` | W | flush non-global entries of `wdata[8:0]` in both stages |
| `0x1d98` | `TS_MMU_STATUS` | RO | bit0 enabled, bit1 stage-2 config valid, bit2 busy, bit3 path available, bit4 nested walk active (enabled+configured+path) |
| `0x1d9c` | `TS_MMU_REQUESTS` | RO | accepted graphics translation requests |
| `0x1da0` | `TS_MMU_STAGE1_TLB_HITS` | RO | stage-1 TLB hits |
| `0x1da4` | `TS_MMU_STAGE1_TLB_MISSES` | RO | stage-1 TLB misses |
| `0x1da8` | `TS_MMU_STAGE2_TLB_HITS` | RO | stage-2 TLB hits |
| `0x1dac` | `TS_MMU_STAGE2_TLB_MISSES` | RO | stage-2 TLB misses |
| `0x1db0` | `TS_MMU_STAGE1_WALKS` | RO | stage-1 walk starts |
| `0x1db4` | `TS_MMU_STAGE2_WALKS` | RO | stage-2 walk starts |
| `0x1db8` | `TS_MMU_WALK_LINES` | RO | total stage-1 + stage-2 PTE line reads |
| `0x1dbc` | `TS_MMU_TRANSLATIONS` | RO | completed VA->GPA->HPA translations |
| `0x1dc0` | `TS_MMU_STAGE1_FAULTS` | RO | stage-1 faults |
| `0x1dc4` | `TS_MMU_STAGE2_FAULTS` | RO | stage-2 walker faults |
| `0x1dc8` | `TS_MMU_REJECTS` | RO | loud stage-2 config/range/nested-config rejections (codes 10/11/12) |
| `0x1dcc` | `TS_MMU_LAST_FAULT_INFO` | RO | bit8 valid, `[7:0]` detailed code, bit9 write, bit10 exec, `[12:11]` stage (0 reject, 1 stage 1, 2 stage 2) |
| `0x1dd0` | `TS_MMU_LAST_FAULT_VA_LO` | RO | faulting VA `[31:0]` |
| `0x1dd4` | `TS_MMU_LAST_FAULT_VA_HI` | RO | faulting VA `[63:32]` |
| `0x1dd8` | `TS_MMU_LAST_FAULT_GPA_LO` | RO | intermediate GPA `[31:0]` |
| `0x1ddc` | `TS_MMU_LAST_FAULT_GPA_HI` | RO | GPA `[39:32]` zero-extended (faulting stage-1 PTE GPA for a nested PTE-fetch fault) |
| `0x1de0` | `TS_MMU_LAST_FAULT_TAGS` | RO | `[8:0]` ASID, `[16:9]` VMID, `[21:17]` context, `[23:22]` engine, `[25:24]` stage |
| `0x1de4` | `TS_MMU_FAULT_CLEAR` | W1P | bit0: clear sticky fault valid (also `GFX_VM_FAULT_CLEAR` semantics; fields retained) |
| `0x1de8` | `TS_MMU_FLUSH_COUNT` | RO | flush-all pulses applied to both stages |
| `0x1dec` | `TS_MMU_FLUSH_ASID_COUNT` | RO | flush-by-ASID pulses applied to both stages |

Writes to the stage-2 configuration registers must occur while the graphics
path is quiescent (no in-flight translated request). `TS_MMU_FLUSH` or a
global/legacy flush makes remapped stage-2 leaves visible; changing
`TS_MMU_S2_SATP_*` requires a flush before reuse. Unsupported stage-2 `MODE`
(or bare MODE 0), root PPN outside the 40-bit PA, a stage-1 leaf/PTE fetch GPA
with bit 39 set, or nested mode without stage-2 enable are rejected loudly with
code 10/11/12 and no memory request (`TS_MMU_REJECTS++`); `sharedMmu=true`
builds report capability 0 and reject an enabled stage-2/nested graphics
request with code 10/12. Stage-2-disabled behavior is the existing single-stage
translator with no added latency.

Nested mode (`TS_MMU_CTL` bit1) treats the stage-1 root and non-leaf pointers
as guest-physical addresses; each stage-1 PTE line fetch is translated
GPA->HPA through the stage-2 unit (supervisor read with `SUM=1`, `MXR=0`,
reusing stage-2 TLB/PWC and epoch checks) and read at the resulting HPA on the
stage-1 walker master. Stage-2 page tables remain physical. A stage-2 fault
while translating a PTE fetch is attributed to stage 2 and records the
faulting PTE GPA in the GPA field; stage-1 PTE/leaf checks still attribute to
stage 1. Stage-2-only flush keeps stage-1 entries; changing a stage-2 mapping
of a stage-1 table GPA requires a both-stage flush (`TS_MMU_FLUSH`) or an
equivalent ASID flush.

### 9.14 A5d asynchronous DMA engine window (0x2200..0x22cf)

The 52-register `DMA_*` window sits directly after the primitive-assembler
window (`0x2000..0x2090`) and is disjoint from every existing aperture and from
the reserved `0x1d80..0x1def` range (checked by `tests/test_host_regs.py`).
The engine is disabled at reset (`DMA_CTL=0`) and all rows are engine-reset
scoped; soft reset (`DMA_CMD bit2`) clears every register, wipe
(`DMA_CMD bit1`, idle only) clears runtime/counters/evidence while keeping
programmed geometry/enable/IRQ mask.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x2200` | `DMA_CAP` | RO | `[7:0]` version 1, `[15:8]` descriptor bytes 64, `[23:16]` max list entries 16, `[31:24]` max KiB 64 |
| `0x2204` | `DMA_CTL` | RW | bit0 enable; bit1 translation request (unsupported, rejected `0x5d`); bits 31:2 reserved (rejected `0x5e`) |
| `0x2208` | `DMA_CMD` | W1P | bit0 abort active, bit1 wipe runtime state (idle only), bit2 soft reset all config/counters, bit3 clear fault/abort hold |
| `0x220c` | `DMA_STATUS` | RO | bit0 enable, bit1 busy, bit2 fault latched, bit3 masked IRQ line, bit4 ring pending, bit5 CQ configured, bit6 last op fault, bit7 abort hold |
| `0x2210` | `DMA_IRQ_STATUS` | RO | sticky W1C bits: bit0 completion, bit1 fault, bit2 fence reached, bit3 abort |
| `0x2214` | `DMA_IRQ_MASK` | RW | bits 3:0 IRQ mask; masked status OR drives `io.irq` and `DMA_STATUS.bit3` |
| `0x2218` | `DMA_IRQ_CLEAR` | W1C | bits 3:0 clear corresponding `DMA_IRQ_STATUS` bits |
| `0x221c`/`0x2220` | `DMA_RING_BASE_LO/HI` | RW | physical descriptor-ring base (idle writes only) |
| `0x2224` | `DMA_RING_SIZE` | RW | ring size bytes, power-of-two 64..16 MiB |
| `0x2228` | `DMA_RING_TAIL` | RO | accepted producer tail byte offset |
| `0x222c` | `DMA_RING_HEAD` | RO | consumer head byte offset (advances 64 on success) |
| `0x2230` | `DMA_DOORBELL` | W | new 64-byte-aligned producer tail; validates enable, fault/abort state, ring/CQ geometry, monotonic tail and tail-head <= size |
| `0x2234` | `DMA_DOORBELLS` | RO | accepted doorbells |
| `0x2238` | `DMA_REJECTS` | RO | rejected doorbells/config/control writes |
| `0x223c`/`0x2240` | `DMA_FENCE_SEQ_LO/HI` | RW | target successfully completed descriptor count |
| `0x2244`/`0x2248` | `DMA_FENCE_ACK_LO/HI` | RO | contiguous successfully completed descriptors |
| `0x224c`/`0x2250` | `DMA_CQ_BASE_LO/HI` | RW | completion-ring physical base (32-byte aligned) |
| `0x2254` | `DMA_CQ_SIZE` | RW | completion-ring bytes (power-of-two 32..16 MiB, 0 disables records) |
| `0x2258` | `DMA_CQ_TAIL` | RO | next completion record byte offset |
| `0x225c` | `DMA_CQ_COUNT` | RO | completion records committed |
| `0x2260` | `DMA_CQ_SEQ` | RO | next completion record sequence (reset 1) |
| `0x2264` | `DMA_CQ_LAST_RECORD` | RO | packed word 1 of the last committed record |
| `0x2268` | `DMA_CQ_FAULTS` | RO | completion-record write faults |
| `0x226c` | `DMA_COMPLETIONS` | RO | successfully completed descriptors |
| `0x2270` | `DMA_ABORTS` | RO | active operations aborted by command/disable/reset/wait |
| `0x2274` | `DMA_FAULT_COUNT` | RO | cumulative op/config faults |
| `0x2278` | `DMA_LAST_FAULT` | RO | `[7:0]` code, `[15:8]` source (0 op/descriptor, 1 config/control), `[23:16]` detail/list index, `[31:24]` opcode |
| `0x227c`/`0x2280` | `DMA_LAST_FAULT_ADDR_LO/HI` | RO | fault evidence address |
| `0x2284`/`0x2288` | `DMA_LAST_DESC_LO/HI` | RO | last descriptor physical address |
| `0x228c`/`0x2290` | `DMA_LAST_SRC_LO/HI` | RO | last descriptor source field |
| `0x2294`/`0x2298` | `DMA_LAST_DST_LO/HI` | RO | last descriptor destination field |
| `0x229c` | `DMA_LAST_LEN` | RO | last descriptor length field |
| `0x22a0` | `DMA_LAST_BYTES` | RO | bytes moved by last descriptor |
| `0x22a4` | `DMA_LAST_CYCLES` | RO | engine cycles of last descriptor |
| `0x22a8` | `DMA_LAST_OP` | RO | packed status word equal to completion-record word 1 of the last op |
| `0x22ac`/`0x22b0` | `DMA_BYTES_COPIED/FILLED` | RO | cumulative completed COPY/FILL bytes |
| `0x22b4`/`0x22b8` | `DMA_LINE_READS/WRITES` | RO | cumulative data-line reads/writes |
| `0x22bc`/`0x22c0` | `DMA_LIST_CMDS/ENTRIES` | RO | completed list descriptors/entries |
| `0x22c4` | `DMA_ACTIVE_CYCLES` | RO | cycles engine is busy |
| `0x22c8` | `DMA_OVERLAP_COMPUTE_CYCLES` | RO | busy cycles with compute active (`running`/CU/CP busy) |
| `0x22cc` | `DMA_OVERLAP_GRAPHICS_CYCLES` | RO | busy cycles with rasterizer/ROP/assembler active |
| `0x22d0` | `DMA_END` | — | end of window |

Evidence: full-RTL `tests/run_dma_async_sim.py` (CTest `dma_async_rtl`) and
model tests `tests/test_dma_async.py`; see `docs/06-verification.md` §9.

### 9.14a A5d.3 second DMA queue window (`0x27e0..0x283f`)

The 24-register `DMAQ_*` window occupies only the assigned disjoint tail
reservation `0x27e0..0x283f`; the legacy 52-register `DMA_*` window and all
earlier apertures are unchanged. It is a compact view of queue 1 (queue 0
remains the legacy window): the first 23 rows match legacy semantics in order
through `CQ_TAIL`, and the final row exposes last-fault evidence. Queue 1
retains full internal completion/fault/byte/line/list counters, but the
compact host view exposes only the completion-ring tail, doorbells/rejects,
fence sequence/ack, status/IRQ and last fault; per-descriptor bytes/status and
fault addresses are available from the 32-byte completion records in memory.
Both queues share the single ordered physical master and fair round-robin
descriptor scheduler. Reset state is disabled, so default builds emit no added
traffic and preserve all legacy cycle contracts.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x27e0` | `DMAQ_CAP` | RO | `0x40024001`: `[7:0]` version 1, `[15:8]` descriptor 64, `[23:16]` queue contexts 2, `[31:24]` max KiB 64 |
| `0x27e4` | `DMAQ_CTL` | RW | bit0 enable; bit1 translation request (rejected `0x5d`); bits 31:2 reserved (rejected `0x5e`) |
| `0x27e8` | `DMAQ_CMD` | W1P | bit0 abort, bit1 wipe runtime (idle only), bit2 soft reset, bit3 clear fault/abort hold |
| `0x27ec` | `DMAQ_STATUS` | RO | queue-1 copy of `DMA_STATUS` bits (enable/busy/fault/IRQ line/pending/CQ configured/last-op fault/abort hold) |
| `0x27f0` | `DMAQ_IRQ_STATUS` | RO | sticky W1C bits: completion, fault, fence reached, abort |
| `0x27f4` | `DMAQ_IRQ_MASK` | RW | bits 3:0 IRQ mask; masked queue-1 IRQ ORs into the engine IRQ line |
| `0x27f8` | `DMAQ_IRQ_CLEAR` | W1C | bits 3:0 clear corresponding queue-1 IRQ status |
| `0x27fc`/`0x2800` | `DMAQ_RING_BASE_LO/HI` | RW | queue-1 physical descriptor-ring base (idle writes only) |
| `0x2804` | `DMAQ_RING_SIZE` | RW | queue-1 ring size bytes, power-of-two 64..16 MiB |
| `0x2808` | `DMAQ_RING_TAIL` | RO | accepted queue-1 producer tail byte offset |
| `0x280c` | `DMAQ_RING_HEAD` | RO | queue-1 consumer head byte offset |
| `0x2810` | `DMAQ_DOORBELL` | W | queue-1 new 64-byte-aligned tail; validates queue geometry/enable/fault/abort state |
| `0x2814` | `DMAQ_DOORBELLS` | RO | accepted queue-1 doorbells |
| `0x2818` | `DMAQ_REJECTS` | RO | rejected queue-1 doorbells/config/control writes |
| `0x281c`/`0x2820` | `DMAQ_FENCE_SEQ_LO/HI` | RW | queue-1 target completed-descriptor count |
| `0x2824`/`0x2828` | `DMAQ_FENCE_ACK_LO/HI` | RO | queue-1 contiguous successful completion sequence |
| `0x282c`/`0x2830` | `DMAQ_CQ_BASE_LO/HI` | RW | queue-1 completion-ring physical base (32-byte aligned) |
| `0x2834` | `DMAQ_CQ_SIZE` | RW | queue-1 completion-ring bytes (power-of-two 32..16 MiB, 0 disables records) |
| `0x2838` | `DMAQ_CQ_TAIL` | RO | queue-1 next completion record byte offset (completions = tail/32) |
| `0x283c` | `DMAQ_LAST_FAULT` | RO | queue-1 last fault word with the `DMA_LAST_FAULT` packing; `DMAQ_CQ_COUNT`/`DMAQ_CQ_SEQ` are derivable as tail/32 and tail/32+1 |
| `0x2840` | `DMAQ_END` | — | end of window |

Evidence: full-RTL `tests/run_dma_mq_sim.py` (CTest `dma_mq_rtl`), model
`tests/dma_queues.py` and tests `tests/test_dma_queues.py`; see
`docs/06-verification.md` §9.

### 9.15 Bounded remote/device-TLB invalidation protocol window (G4.4 continuation, `0x2100..0x215f`)

The opt-in `TlbInvalidation` unit (`AuroraConfig.tlbInvalidation`,
`AURORA_TLB_INV=1`) exposes a four-entry invalidation FIFO and completion
protocol in a 24-word window disjoint from every earlier block (RF ends at
`0x20d8`). Global, VMID, ASID(PASID) and bounded VA-range scopes are wired
into the CP-VM, CU, graphics two-stage, shared-MMU and MCU device-IOMMU flush
paths; completion waits for the device-IOMMU ack (and shared drain applied
pulse in shared builds). `DTLB_CTL` resets clear; the default build instantiates
nothing and the window reads zero. Full semantics, fault codes, timeout/retry,
stale-epoch and IRQ rules are in `docs/mmu-integration.md` §10.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x2100` | `DTLB_CAP` | RO | capability/geometry `0x0140_043f` (bits0..5 present/queue/retry/stale/IRQ/VA-range, `[15:8]` depth 4, `[23:16]` max VA pages 64, `[31:24]` version 1); zero in default build |
| `0x2104` | `DTLB_CTL` | RW | bit0 enable, bit1 hold/defer ack, bit2 IRQ enable |
| `0x2108` | `DTLB_DOORBELL` | W1P | bit0 enqueue current descriptor |
| `0x210c` | `DTLB_TAGS` | RW | `[1:0]` scope 0 global/1 VMID/2 ASID/3 VA-range, `[10:2]` ASID, `[18:11]` VMID, `[31:19]` reserved zero |
| `0x2110`/`0x2114` | `DTLB_VA_LO`/`HI` | RW | descriptor VA (must be 4 KiB aligned for VA-range) |
| `0x2118` | `DTLB_RANGE` | RW | `[7:0]` VA-range pages 1..64, `[31:8]` reserved zero |
| `0x211c` | `DTLB_TIMEOUT` | RW | `[15:0]` timeout cycles (0 behaves as 1), `[19:16]` max retries |
| `0x2120` | `DTLB_STATUS` | RO | bit0 enabled, bit1 busy, bit2 idle/empty, bit3 hold, bit4 completion IRQ pending, bit5 fault IRQ pending, bit6 irq, bit7 retrying |
| `0x2124` | `DTLB_QUEUE_COUNT` | RO | pending descriptors 0..4 |
| `0x2128`/`0x212c` | `DTLB_QUEUE_TAIL`/`QUEUE_ACK` | RO | next enqueue / completed sequence (8-bit wrap) |
| `0x2130` | `DTLB_COMPLETED` | RO | retired descriptors (clean/stale/failed) |
| `0x2134`..`0x2140` | `DTLB_FLUSH_ALL`/`ASID`/`VMID`/`VA` | RO | clean applied invalidations per scope |
| `0x2144` | `DTLB_TIMEOUTS` | RO | timeout events |
| `0x2148` | `DTLB_DEFERRALS` | RO | active cycles waiting for drain/ack |
| `0x214c` | `DTLB_FAULTS` | RO | fault events (rejects + timeout events) |
| `0x2150` | `DTLB_LAST_FAULT` | RO | `[7:0]` code (1 bad desc, 2 disabled, 3 queue full, 4 ack timeout/retry, 5 retry exhausted), `[15:8]` seq, `[17:16]` scope, bit18 terminal, `[31:24]` attempt |
| `0x2154` | `DTLB_LAST_COMPLETION` | RO | `[7:0]` seq, `[9:8]` scope, bit10 stale, bit11 faulted, bit12 retry exhausted, `[16:13]` retries used, `[31:24]` epoch |
| `0x2158` | `DTLB_EPOCH` | RO | `[7:0]` current epoch, `[15:8]` last completion epoch, `[23:16]` stale count, `[31:24]` total retries |
| `0x215c` | `DTLB_IRQ` | RW/W1C | read `[1:0]` mask, `[9:8]` pending; write `[1:0]` mask, W1C `[9:8]` clear |

The MCU aperture device IOMMU also gains `DeviceIommu.flushAck` and
`GpuMcuIO.iommuInvAll`/`iommuInvPasid`/`iommuInvPasidVal`/`iommuInvAck` so the
protocol's invalidation reaches the device IOTLB and waits for its ack; the
existing MCU `IOMMU_*` registers and `0x40a4..0x40d4` ABI are unchanged.

**A2h hardware-protected queue doorbell and message-signalled interrupt.**
`ProtectedDoorbell.scala` adds a top-level RTL engine with its own 64-byte-line
memory master and the disjoint `A2H_*` host window `0x24e0..0x253f` (§9.16).
The engine owns an eight-slot queue table with write-only owner keys,
arm-lock/disarm, 4-bit generation rotation, validated ring base/size/engine
fields and isolated per-queue last-reason/tail state; malformed config and
owner/queue/generation/tail doorbell mismatches reject loudly with precise
fault evidence and do not disturb other queues or valid traffic. A single
validated 32-bit target/data pair delivers a real 4-byte device-memory write
with sticky pending bits (protected doorbell accepted; fault or rising edge of
the existing device IRQ line), per-source mask, W1C acknowledge and delivered
count; reserved bits, invalid/wide addresses and busy target/data/ack writes
fault. The engine is reset disabled/masked with no legacy traffic and leaves
the A2b firmware doorbell window and all existing CP/firmware/cycle contracts
unchanged. Honest boundary: flat host MMIO has no per-process page-permission
boundary, there is one message vector, and the protected doorbell commits
queue tail/notification state without executing the referenced ring itself.

**A5d.2 opt-in physical graphics/compute overlap.** Building on the A1c
engine classes and the A5d independent async master, the CP can elaborate a
second physical `DrawEngine` instance for compute-class commands. The runtime
host control bit `A5D2_CTL.bit0` (reset default 0) enables the overlap path:
a graphics `DRAW` parks once its graphics engine enters the autonomous
rasterizer/early-Z/ROP stages, leaving the CP free to execute compute-class
(`CP_CTX_ENGINE=2`) queue commands on the compute engine with independent
per-context heads, fence acks, IRQs and fault records. The graphics head and
fence stay at the parked `DRAW` until its engine completes; compute commands
can retire while it is parked (braided timeline). A bounded top-level
same-line write monitor compares committed 64-byte-line writes from the CU and
rasterizer/ROP paths during the parked window; a collision faults both
overlapping contexts loudly with code `0x5f`, preserves both heads and aborts
both engines. Reserved control bits and control writes while the CP is busy
reject with `0x5f` and precise evidence in the disjoint `A5D2_*` window
`0x2360..0x23bf` (§9.16). With the control bit clear the second engine is held
idle and the original single-engine serial path and every cycle contract are
unchanged; unsupported combinations (shared/legacy contexts do not overlap
while a park is active, one parked graphics command maximum, one shared
launch stream) are documented honestly rather than silently claimed.

### 9.18 G7.4 service-split ownership/access and isolated evidence window (`0x2780..0x27df`)

The 24-register `G74_*` window occupies the assigned disjoint reservation
`0x2780..0x27df` (4 shared words, 10 PM words at `0x2790`, 10 SEC words at
`0x27b8`). It is read-only from the host and implemented inside `GpuMcu.scala`
(both the register storage and the mailbox front-end gate/control dispatch), so
it adds no block file, block port, top-level port or firmware image change. It
is not part of `PERF_CTL.clear`; `MCU_CTL.reset` clears the service sessions
and evidence, while the A2c persistent boot slot/rollback registers remain
untouched. Reset state is open (`G74_STATUS=0`), so all legacy power/update
opcodes and firmware behavior are unchanged.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x2780` | `G74_CAP` | RO | `0x0008_A201`: version 1, 2 services, 10 regs/service, 8 owner bits |
| `0x2784` | `G74_STATUS` | RO | bit0 PM locked, bit1 SEC locked, bit2 PM auth pending, bit3 SEC auth pending, bit4 PM fault latched, bit5 SEC fault latched |
| `0x2788`/`0x278c` | `G74_RESERVED0/1` | RO | reserved zero |
| `0x2790` | `G74_PM_STATE` | RO | bit0 locked, bit1 auth pending, bit2 fault latched, `[15:8]` owner, `[23:16]` last error, `[31:24]` last opcode |
| `0x2794` | `G74_PM_COUNTERS` | RO | `[7:0]` accepted, `[15:8]` rejected, `[23:16]` faults, `[31:24]` auth grants (8-bit wrapping) |
| `0x2798`/`0x279c` | `G74_PM_LAST_ACCEPT`/`_ARG` | RO | last accepted service opcode/status/service id and full 32-bit argument |
| `0x27a0`/`0x27a4` | `G74_PM_LAST_REJECT`/`_ARG` | RO | `[7:0]` opcode, `[15:8]` error, `[23:16]` source (0 front-end, 1 firmware reply), `[31:24]` service id, plus argument |
| `0x27a8` | `G74_PM_LAST_FAULT` | RO | `[7:0]` code, `[15:8]` opcode, `[23:16]` service id, `[31:24]` source |
| `0x27ac` | `G74_PM_DOMAIN_STATE` | RO | live functional `PWR_CTL` value |
| `0x27b0` | `G74_PM_LAST_AUTH` | RO | `[7:0]` last auth result (0 grant, else error), `[15:8]` owner, `[31:24]` service id |
| `0x27b4` | `G74_PM_RESERVED` | RO | reserved zero |
| `0x27b8..0x27dc` | `G74_SEC_*` | RO | same PM sequence at `0x27b8` (`STATE`, `COUNTERS`, `LAST_ACCEPT`, `LAST_ACCEPT_ARG`, `LAST_REJECT`, `LAST_REJECT_ARG`, `LAST_FAULT`, `DOMAIN_STATE`, `LAST_AUTH`, `RESERVED`); SEC domain `[7:0]` active version, `[15:8]` floor, `[23:16]` last status, `[31:24]` active slot |
| `0x27e0` | `G74_END` | — | end of window |

Mailbox control opcodes `0x80` `SVC_CLAIM`, `0x81` `SVC_AUTH`, `0x82`
`SVC_RELEASE`, `0x83` `SVC_QUERY` and `0x84` `SVC_CLEAR` carry
`(service << 24) | (owner_or_field << 16)` with low 16 reserved zero. Once
locked, a PM (`0x50..0x5f`) or SEC (`0x60..0x6f`) service command requires a
fresh matching one-shot `SVC_AUTH` grant, consumed at dispatch; rejected calls
return status 1 with `MCU_SVC_ERR_*` from the MCU front-end without waking
firmware, so they cannot change `PWR_CTL`, A2c boot slots/counters, or the
other service's evidence. Admitted commands run in the existing firmware
handlers and record accept/reject from the reply outcome. Boundaries: one MCU
and flat host MMIO, functional software-enforced tokens (not secrets/MPU),
8-bit wrapping counters, reset-clears sessions, no signature/live-flash update.
Evidence: `tests/service_split_model.py`, `tests/test_service_split.py`,
`tests/run_g74_svc_sim.py` (CTest `g74_svc_rtl`), extended `--mcu-test`
stages, and `docs/11-gpu-mcu.md` §3.1j/§4.9.

## 10. Build and verification

```sh
# Repository root, toolchain under .tools/.
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.CommandProcessorGen build/rtl-cp"
JOBS=2 tests/cp/run.sh          # legacy single-ring (context 0) bench
JOBS=2 tests/cp/run_ctx.sh      # multi-context G7 bench
JOBS=2 tests/cp/run_preempt.sh  # G7.7 mid-grid preempt/restore bench
JOBS=2 tests/cp/run_vm.sh       # A1a CP-side page-table translation bench
JOBS=2 tests/cp/run_pkt.sh      # A1b packet-stream ring bench
JOBS=2 tests/cp/run_copy.sh     # A5b/A5c bounded COPY/FILL engine bench
python3 tests/run_preempt_sim.py --sim build/obj_dir/aurora_sim
python3 tests/run_cpvm_sim.py --sim build/obj_dir/aurora_sim  # A1a system test
python3 tests/run_packet_sim.py --sim build/obj_dir/aurora_sim  # A1b system test
python3 tests/run_copy_sim.py --sim build/obj_dir/aurora_sim  # A5b/A5c COPY/FILL system test
python3 tests/run_copy_sg_sim.py --sim build/obj_dir/aurora_sim  # A5c byte/memmove/list/CP-VM system test
python3 tests/run_copy_fw_sim.py --sim build/obj_dir/aurora_sim  # A5c firmware COPY/FILL producer test
python3 tests/run_dma_async_sim.py --sim build/obj_dir/aurora_sim  # A5d async DMA host-doorbell RTL test
PYTHONPATH=sw:tests python3 -m unittest tests.test_dma_async  # A5d DMA model tests
python3 tests/run_a1c_engine_sim.py --sim build/obj_dir/aurora_sim  # A1c engine/control test
python3 tests/run_a2d_qpersist_sim.py --sim build/obj_dir/aurora_sim  # A2d persistence/CQ records
python3 tests/run_a2g_evq_sim.py --sim build/obj_dir/aurora_sim  # A2g queue/coalescing/backpressure

# Full GPU + CP integration in the RV32I SoC (DISPATCH and DRAW through the ring)
scripts/build_soc.sh
tests/soc/run_soc.sh --ring
tests/soc/run_soc.sh --ring-multi   # multi-ring + per-context page tables
tests/soc/run_soc.sh --ring --triangle32
```

`tests/cp/run.sh` reuses `hw/build/rtl-cp/CommandProcessor.sv` when
`SKIP_RTL=1` is set and the file exists, builds
`build/cp_obj_dir/cp_tb`, and runs the bench. A passing run prints:

```
CP unit test: 0 failure(s), ... cycles, ... mem reqs, 8 launches, 1 raster starts, 1 ROP starts
PASS
```

`tests/cp/run_ctx.sh` does the same for `build/cp_ctx_obj_dir/cp_ctx_tb` and
prints:

```
CP context test: 0 failure(s), ... cycles, ... mem writes, ... ctx0 active, ... ctx1 active
PASS
```

The multi-context bench runs two rings with independent fences and
timestamp destinations, checks per-context scratch isolation, verifies the
priority scheduler, preempts one context exactly at a command boundary and
resumes it with its head/fence/scratch intact, injects an unknown opcode in
one context and checks the other drains and the faulted head does not move,
clears the fault and resumes at the same head, and finally resets one context
while checking the other is untouched. It also starts a DISPATCH on one
context that never completes, verifies the other context is blocked behind
it, then pulses that context's reset: the hung command is aborted without a
fault, the aborted context's head/fence/IRQ/scratch are cleared, and the
other context resumes and drains (the context-switch/no-loss coverage is the
preempt phase that preserves head/fence/scratch across the switch).
It then arms context 1's hang watchdog on a DISPATCH that never completes:
the watchdog must latch `0x48` at the configured threshold with
`_HANG_HEAD`/`_HANG_OPCODE` evidence, leave context 0 running, resume
context 1 after `clearFault`, prove an idle armed ring does not fire, and
finally recover a second hang with `CP_CTX_RESET`.

`tests/cp/run_preempt.sh` is the focused G7.7 bench. A fake one-workgroup CU
backend writes a deterministic output word per lane. The bench runs grid A
alone (golden), grid B alone (golden), then preempts A after three launched
workgroups, runs B to completion, resumes A, and compares every output word to
the uninterrupted runs. It checks the saved cursor, the measured drain
(`CP_CTX_PREEMPT_CYCLES`, bounded by one workgroup), that A's head does not
advance while paused, and that B cannot disturb the saved cursor. It also
checks two negative paths: a held workgroup (barrier-outstanding analogue)
is never paused mid-workgroup and instead reports watchdog `0x48`, and a DRAW
request is reported deferred/unsupported and stops only at its command
boundary. A passing run prints `CP preempt test: 0 failure(s)` and `PASS`.

`tests/cp/run_vm.sh` builds and runs `tests/cp/cp_vm_tb.cpp` against
`hw/build/rtl-cp/CommandProcessor.sv`. It proves legacy physical context 0
still drains with zero CP-VM requests, remapped Sv39 ring/descriptor/TIMESTAMP
execution (`VA != PA`, physical alias untouched), two-context same-VA
disjoint rings/descriptors/TIMESTAMP writes, automatic flush-by-ASID on a
same-ASID root change, warm distinct-ASID switching without shootdown,
explicit `flushAsid`/`flush` after a PTE update, precise `0x49`/`0x4a`/`0x4b`
faults with detailed codes and evidence, and recovery via
`clearFault`/`reset`.

`tests/cp/run_pkt.sh` builds and runs `tests/cp/cp_pkt_tb.cpp`. It checks the
legacy ring regression cycle/request/output-identical (109-cycle ring, full
131-cycle/19-request cp_tb sequence including its bad-DRAW negative), a
packet ring with NOP/DISPATCH/FENCE/DRAW/FENCE/WRITE_REG/TIMESTAMP that
matches the legacy launch/raster/ROP/fence/scratch outputs, multiple
back-to-back packets, a packet spanning a 64-byte line boundary, ring
wrap-around, a translated VA packet ring (`ptEnable=1`, including a second
line payload fetch), simultaneous legacy+packet contexts, and the negative
matrix: bad type `0x4c`, bad opcode `0x4d`, zero/oversized/mismatched count
`0x4e`, truncated `0x4f`, wrap `0x50`, bad flags `0x51` and non-dword ring
alignment `0x42`, each with head preservation, header/offset/opcode evidence
and clearFault/reset recovery. The G6.9c phase adds packet-ring conditional
skip/run/invert with QUERY_BEGIN/END still executing and fence/head progress,
nested `COND_BEGIN` (`0x40`), misaligned predicate `0x54` address evidence,
CP-VM unmapped predicate `0x53` evidence, and a CP-VM translated nonzero
predicate read that executes the following `DISPATCH`. A passing run prints
`CP packet test: 0 failure(s), ... packets, ... payload dwords, ... faults`
and `PASS`.

`tests/run_packet_sim.py` is the full RTL packet-stream system test: it runs a
real physical packet ring on context 0 (NOP/DISPATCH/FENCE/TIMESTAMP with a
fence-after flag) executing vecadd, a translated packet ring on context 1
(`ptEnable=1`, VA!=PA across packet/descriptor/TIMESTAMP pages), and a bad
packet header fault on context 2 with evidence reads, in-place repair and
`CP_CTX_CLEAR_FAULT` recovery. It checks the capability/opcode registers, the
packet counters and the 32-word vecadd outputs. It exits 77 without
`AURORA_SIM` and is the `packet_ring_rtl` CTest row and `packet-rtl` in
`tests/run_all_sim.sh`.

`tests/cp/run_copy.sh` builds and runs `tests/cp/cp_copy_tb.cpp` (A5b/A5c).
It covers physical legacy COPY/FILL word- and byte-pattern word-exact outputs,
zero-length no-op, line-crossing offsets, byte-granular unaligned COPY/FILL
with odd lengths and sentinels, deterministic overlapping memmove in both
directions, the 64 KiB bound, strict no-overlap `0x59` rejection with
unchanged memory and `clearFault` recovery after descriptor repair, the
descriptor/argument/list validation matrix (`0x57`/`0x58`/`0x59`/`0x40`,
unknown opcode preserved), 4/16-entry scatter-gather COPY/FILL lists and
`COPY_LIST_*` evidence, packet COPY/FILL/list framing, and CP-VM translated
cross-page COPY/FILL/list plus descriptor-list/source/destination translation
faults (`0x4a`/`0x5a`/`0x5b`) with detailed walker/evidence checks. A
passing run prints `CP copy test: 0 failure(s), ... cmds=... copied=...
filled=... faults=...` and `PASS`.

`tests/run_copy_sim.py` is the full-RTL COPY/FILL system test (CTest
`copy_ring_rtl`, `copy-rtl` in `tests/run_all_sim.sh`): it stages legacy,
packet and Sv39-translated rings/descriptors through the host aperture,
checks word-exact physical and CP-VM cross-page transfers against
`tests/copy_engine.py`, exercises source-range and strict-overlap faults with
evidence and descriptor repair/`clearFault` recovery, and reads the `COPY_*`
MMIO window (`0x1e00..0x1e73`). It exits 77 when the simulator is absent.
`tests/run_copy_sg_sim.py` (CTest `copy_sg_rtl`, `copy-sg-rtl`) is the A5c
full-RTL system test for byte-granular unaligned COPY/FILL, memmove overlap,
4/16-entry scatter-gather COPY/FILL lists, packet-mode list packets,
`COPY_LIST_*` evidence, CP-VM translated lists plus stop-at-fault entry source
translation and the list negative matrix. `tests/run_copy_fw_sim.py` (CTest
`copy_fw_rtl`, `copy-fw-rtl`) boots the real MCU firmware and drives
`MCU_CMD_PKT_JOB` COPY/FILL/list jobs through the full CP/engine path. Both
exit 77 when the simulator/firmware image is absent.
`tests/test_copy_engine.py` is the host Python model test for descriptor/list
layout, validation priority, byte-granular chunking, memmove direction,
phase-aligned FILL, list overlap policy and word-exact COPY/FILL effects.

`tests/run_cpvm_sim.py` is the full RTL system test: it assembles `vecadd.s`,
builds Sv39 trees and a translated ring/descriptor/TIMESTAMP in device
memory, runs a real DISPATCH/FENCE/TIMESTAMP ring on context 0, verifies the
32-word output and translated TIMESTAMP page, runs a second context with the
same VA and ASID under a private root, injects an unmapped-ring fault on a
third context (fault `0x49`, detailed code 2, address/INFO evidence), repairs
with an identity leaf + `CP_VM_FLUSH` + `clearFault`, and checks the
`CP_VM_*` counters. It exits 77 when `AURORA_SIM`/the simulator is absent and
is registered as the `cp_vm_rtl` CTest row and `cpvm-rtl` in
`tests/run_all_sim.sh`.

`tests/run_preempt_sim.py` is the full RTL version: it assembles two real
compute grids (`tests/programs/preempt_grid.s`), runs the Verilator top with
A preempted after three workgroups and B interleaved, and requires the complete
448-word output region (A `0x2000`, B `0x2400`) to be word-identical to the
uninterrupted run and to the AISA reference emulator. It reads the saved
cursor, drain and resume evidence through the host window. It is registered as
the `preempt_rtl` CTest when the Vulkan build is configured with
`AURORA_SIM`, and as `preempt-rtl` in `tests/run_all_sim.sh`.

`tests/run_preempt_ckpt_sim.py` is the full-RTL A2f test: it assembles
`tests/programs/preempt_ckpt.s` and `preempt_ckpt_neg.s`, preempts a two-warp
`DISPATCH` inside its in-flight workgroup while an open BSSY/BSYNC region and
shared-memory writes are live, checkpoints two contexts into disjoint spill
windows, checks the spilled header/state/LDS dump and the completed-store
markers at checkpoint, resumes repeated times, and requires all outputs to be
byte-identical to the uninterrupted run and the AISA emulator. It also runs the
rejection matrix (state/warp budget `6`, LDS budget `7`, config `8`, active
barrier `2`, active atomic `1`) with boundary fallback or clean release
recovery. `tests/cp/run_preempt.sh` extends the CP bench with the mid-WG
checkpoint handshake, `checkpointRestore` launch, and rejected-request
fallback checks. The full RTL row is registered as `a2f_wg_preempt_rtl`
(skips 77 without a simulator).

The bench covers NOP, DISPATCH (3 workgroups), FENCE (twice, including the
DRAW fence with the host sequence), DRAW (2 VS workgroups, raster with
`fragCount=70`, 3 FS workgroups, then the ROP over those 70 fragments with
`fb_base`/`depth_base`/`flags` decoded from the descriptor), WRITE_REG and
TIMESTAMP. It checks the ROP programming (bases, count, viewport, depth/blend
mode and write mask) and that `ropPassed` reaches the CP. It also submits a
DRAW descriptor with a zero VS grid and checks that the CP faults with `0x41`,
does not launch work, does not start the rasterizer or ROP, and does not
advance the head.

The SoC ring firmware builds the ring and descriptors in SRAM, programs the CP
window, rings `CP_RING_TAIL`, and polls `CP_FENCE_ACK_LO`/`CP_IRQ_STATUS`.
`--ring` submits a DISPATCH for the vecadd kernel plus TIMESTAMP and FENCE
commands; `--ring --triangle32` submits a single DRAW that runs the whole
VS→raster→FS→ROP pipeline. Both verify results in firmware and the testbench
re-checks them through the debug port. `--ring-multi` submits NOP/TIMESTAMP/
FENCE/NOP commands on contexts 0 and 1 (both doorbells rung before either is
enabled), verifies the two heads/fences independently, then faults context 1
with an unknown opcode while context 0 finishes on the same line, repairs
context 1 by rewriting the **already-fetched** ring line at its faulted head
(G4.3 coherent host write, no manual flush; see §9.2), clears the fault and
resumes at the saved head, resets context 1 to prove context 0 is unaffected,
and finally appends the NOP+FENCE `0x55` pair to the same already-cached
context-0 line at `0x60`/`0x70` and rings the doorbell, while context 1
restarts from a fresh ring base. Both contexts recover with independent
heads/fences. The firmware also reads the `L2_COH_*` and `CP_CTX_PUBLISHED`
counters into its evidence block and exercises the explicit flush+invalidate
registers once as a diagnostic.
Finally it arms context 1's `CP_CTX_WATCHDOG` on a `WAIT` for a fence that
never arrives: the CP must latch `0x48` with head/opcode evidence while
context 0's queued NOP+FENCE drains, `clearFault` must recover the repaired
command, an idle armed ring must not re-trip, and `CP_CTX_RESET` must recover
a second hang on a fresh ring. The evidence block carries the fault, the
evidence registers and both contexts' recovery heads/fences for the
testbench.

### G7.4c scoped mid-DRAW graphics checkpoint boundary

`CP_CTX_PREEMPT_STATUS` bit5 reports a scoped graphics checkpoint: a preempt
requested during a DRAW before fragment shading stops the engine at the
vertex/raster (or early-Z) -> fragment stage boundary, saves the descriptor
and fragment-stage cursor (`svPhase=pFs`, saved launch/frag counts, `svIdx=0`),
and holds the ring head at the DRAW. `CP_CTX_RESUME` resumes directly at the
fragment stage and retires the DRAW/FENCE normally. Mid-vertex/mid-ROP
boundaries remain unsupported and continue to use the command-boundary
deferred/unsupported reporting; every legacy compute/DISPATCH preemption
contract and default cycle count is unchanged.
