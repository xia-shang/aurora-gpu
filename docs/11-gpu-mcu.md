# GPU firmware processor (GPU MCU)

Status: **RTL-verified control path.** The PicoRV32 submodule is pinned, the
RV32IC (RV32I + compact-instruction extension) firmware image builds, the design elaborates, and the Verilator
`--mcu-test` runs the complete boot → heartbeat/mailbox → aperture → CP
ownership → TIMESTAMP+FENCE ring → head/fence readback → preemption → context
restore → second ring sequence → firmware-built `DISPATCH` of a real `vecadd`
kernel, and reports `GPU MCU TEST PASS`. The **G4.5 first increment** moves
the MCU aperture under a per-PASID device IOMMU (identity + remapped page
tables, PASID isolation, precise faults, flush-by-PASID); the firmware sets it
up and self-tests it at boot, and the host verifies it through new mailbox
commands. **G7.4** adds bounded software-nested IRQ dispatch (fence IRQs at
depth 2, mailbox tail-chaining, q0..q3 saved/restored) and a functional
idle/clock-gating policy with host-visible idle/wake counters and wake
latency. **A2 (first increment)** adds a firmware-owned eight-slot hardware
queue descriptor table in MCU SRAM, a firmware queue scheduler loop (doorbell ->
highest-priority ready queue -> CP context programming -> completion/fault/
preemption), a kernel-facing scheduler/power/boot service opcode split, and a
host `MCU_SCHED_*` evidence window at `0x1680..0x16af`; the legacy direct-ring
and `LAUNCH` paths remain additive and green. **A1c (first increment)** adds
the kernel command-interface control ring (service mailbox `0x70..0x73`,
16-byte control records over the same firmware queue table) with a host
evidence window at `0x1710..0x173f`, per-queue engine-class fields and
independent active graphics/compute queues (one active queue per engine class,
up to four CP contexts), and precise ring-command fault/recovery semantics;
the legacy direct-ring and A2 mailbox paths remain green. **A2b** adds a
firmware-scheduler time-slice quantum with workgroup-boundary preemption for
compute DISPATCH (command-boundary completion fallback for DRAW/unsupported
commands), a host/user-mode doorbell MMIO register window (`0x1760..0x178f`)
serviced by the firmware with validation/fault evidence, and cycle/slice/
doorbell counters in the same window. **A2c** adds the firmware packet producer
(MCU_CMD_PKT_JOB builds type-3-style packet streams and DISPATCH/DRAW/control
descriptors in GPU memory from compact job specs and arms packet-mode queues;
**A5c** extends the producer with COPY/FILL jobs that build 64-byte COPY/FILL
or scatter-gather list descriptors and emit type-3 COPY/FILL packets),
verified boot/update with a real SHA-256 payload digest, A/B slot metadata and
a monotonic anti-rollback floor in persistent MCU-modeled registers, explicit
and failed-boot rollback with precise fault/status evidence, and the host
`A2C_*` window at `0x17a0..0x184f`. **A2d** adds bounded queue-state
persistence across MCU reset/reload (eight queue slots + global scheduler
enabled/quantum in MCU-surviving RTL registers with firmware save-on-mutate,
boot validation/restore, in-flight fault handling, and explicit firmware/host
wipe) and firmware-written device-memory completion queue records (configurable
32/64-byte entry stride ring configured through the mailbox or kernel command
ring, exact completion/fault/preempt/reset records, invalid-config fault
evidence, and the host `A2D_*` window at `0x1900..0x197f`). **A2e** adds a
bounded hardware completion-queue writer/DMA path: host-configured through the
disjoint `HWCQ_*` window at `0x1a00..0x1a7f` with precise base/size/entry/range
fault evidence; the RTL engine validates scheduler events, builds the same
little-endian 32/64-byte records itself and DMA-writes them through the MCU
aperture master/device IOMMU, advancing tail/count/sequence/last-record and
raising completion/fault IRQ status plus the top-level host IRQ line. Firmware
submits scheduler completion/fault/preempt/reset events through a small MCU
mirror/event block at CPU addresses `0x5000..0x50ff` only when the hardware
engine is enabled; the legacy A2d firmware-written path remains the default
when the new window is not enabled. **A2g** extends the engine with a bounded
8-entry pending-event FIFO (one active DMA record plus up to eight staged
events), precise full/rejection evidence and firmware backpressure, and
opt-in completion-IRQ coalescing by threshold or deterministic cycle timer;
its disjoint `EVQ_*` host window at `0x1a80..0x1aff` exposes queue/coalescing
status and counters, host-directed staging through the same validation/queue
path, and opt-in warm-reset persistence of HWCQ/EVQ configuration (default
remains reset-clears). **A2h** adds a separate top-level hardware-protected
queue doorbell and message-signalled interrupt engine (`ProtectedDoorbell.scala`,
disjoint `A2H_*` window at `0x24e0..0x253f`): an eight-slot RTL queue table
with write-only owner keys, arm-lock/disarm, generation rotation and per-queue
tail/result isolation; isolated owner/queue/tail validation faults; and a
one-vector message interrupt with validated 32-bit target address/data,
sticky per-source pending bits, per-source mask, W1C acknowledge and a real
4-byte device-memory write through its own line master. The existing device
IRQ line (including the MCU mailbox/fence/fault IRQ and the A2g HWCQ/EVQ
completion IRQ paths) is an edge source for the message pending bit, while
the legacy A2b firmware-serviced doorbell and all existing windows/cycle
contracts remain unchanged (the A2H engine is reset disabled and masked).
**A2h.2** adds the bounded opt-in multi-vector message-interrupt table in the
disjoint `A2H_MV_*` window at `0x26c0..0x271f`: eight validated target/data
vectors with per-vector enable/mask, sticky pending/W1C acknowledge and
delivered counters, ten routed event sources (eight per-queue accepted
protected doorbells, fault and rising external device-IRQ edge), lowest-vector
delivery arbitration sharing the legacy line master and loud
reserved/vector/address/busy faults. Its reset state is disabled/masked and
the legacy single-vector `A2H_*` window is unchanged. See §3.1i/§3.1j,
§4.17/§4.18 and `docs/cp-abi.md` §9.16/§9.18. **G7.4 service-split breadth** adds
two independent logical service channels (power/clock `PM` and update/security
`SEC`) around the existing firmware service opcode spaces, with MCU mailbox
front-end ownership locks, one-shot authorization, isolated
accept/reject/fault/auth counters and domain-state evidence in the new host
window `G74_*` at `0x2780..0x27df`, plus service-control mailbox opcodes
`0x80..0x84`. Reset default is open so legacy opcodes/firmware behavior are
unchanged (the RV32IC firmware image is byte-identical); rejected or
front-end-handled commands never wake the firmware and cannot mutate the
service-domain registers (`PWR_CTL` or A2c boot/update metadata) or the other
service's evidence. See §3.1k/§4.9. **G7.5b** extends the A2c verified
boot/update model with a bounded live-update and power-fail atomicity protocol
over the same persistent A/B slot/floor registers and the existing SEC service
opcode space (`SVC_UPDATE_PREPARE/PAYLOAD/VERIFY/COMMIT/ACTIVATE`,
`0x63..0x67`): durable candidate phases in the existing slot flags, a
single-word atomic commit journal marker, explicit interruption points
(header/payload/verify/slot-switch), deterministic boot recovery, explicit
activation and precise status/error evidence for tampered, downgraded,
incomplete and out-of-order images. It adds no host MMIO window and no new
firmware-visible register, and preserves the legacy A2c update-check/boot/
rollback paths; see §4.7/§4.9/§4.13. The firmware is
built with the PicoRV32 compact instruction extension
(`COMPRESSED_ISA=1`, `-march=rv32ic`) and linker relaxation so the full
SHA-256/A2c/A2d/A2e control plane fits the 16 KiB SRAM image; this is a
size/encoding choice, not a reduction in verification strength. The gem5
overlay models the original host window functionally (it does not execute
RV32IC and does not model the newer evidence windows); the RTL firmware is the
end-to-end implementation.
See [§9](#9-build-and-verification-status).

**Scope.** This is the **A2e hardware completion-queue writer/DMA increment
over the A2d queue-state persistence + device-memory completion-record slice,
A2c packet producer/verified rollback, A2b time-slice/doorbell, A1c
queue-engine classes / kernel-interface ring, A2 firmware scheduler and G7
hardware multi-ring slice**: the CP exposes four hardware ring contexts with
independent heads/tails/fences/IRQs/faults, per-context graphics/compute/shared
engine classes (plus a cross-engine `WAIT_OTHER` fence wait), and the firmware
owns the queue-descriptor table, independent per-engine-class dispatch, a
kernel command control ring and a host/user doorbell MMIO latch with time-slice
policy on top of them, plus a firmware packet producer, a SHA-256-verified
A/B update/rollback model and MCU-reset queue-state persistence (legacy direct
CP programming remains available while the scheduler is disabled). Production
front-end work still missing: true overlapping graphics+compute execution on
separate physical engines, full scatter/gather hardware completion queues,
full multi-vector/per-process doorbell and MSI ecosystems, shared CP/DMA
IOMMU translation across all engines,
PCIe-class page-request transport (bounded device-TLB invalidation/ack landed
in `DTLB_*`), full CU state
save/restore for DRAW, CU/raster/ROP
drain on reset, host-coherent (or uncached) ring publication, MCU I-cache/MPU/
ECC, real clock/power-domain gating (G7.4/A2 provide the functional idle
state/counters and separated service opcode space only), authenticated boot
with a hardware root of trust/signed live flash/real chip-power-loss store
(G7.5b adds only a bounded functional journal/power-fail-recovery model),
indirect packet
buffers, and a full per-process MMIO/IOMMU-protected doorbell/vector space
(A2h adds a bounded hardware-validated owner/generation doorbell table and a
single message-interrupt vector; A2h.2 adds a bounded eight-vector,
ten-source routing table over it, without per-process MMIO page permissions
or an arbitrary-scale vector space). A2d persists bounded queue/scheduler
state in MCU-surviving model registers (works across MCU reset/reload, not
chip power loss). A2e moves completion record construction and aperture writes
out of firmware into one hardware DMA engine with interrupt/status evidence,
but the queue itself is a single 32/64-byte-stride record ring written through
the existing MCU aperture/device-IOMMU master. A2g adds a bounded 8-entry
pending-event FIFO and completion-IRQ coalescing on that same single DMA
channel, with firmware backpressure and opt-in warm-reset configuration
persistence; it is still not a full scatter/gather DMA engine, a multi-writer
fabric master, or a general host/page-table translated DMA channel. It is
defined in
[`13-real-gpu-roadmap.md` G7](13-real-gpu-roadmap.md#g7--front-end-contexts-preemption-and-firmware)
and [`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md) A2; its
full-system evidence is V1/V2 in
[`14-verification-plan.md`](14-verification-plan.md). The separate **A2f**
mid-workgroup compute checkpoint/restore profile is a host CP/CU feature (not
an MCU firmware change): it adds the `A2F_*` host window (`0x1f80..0x1fff`)
and leaves the MCU-owned CP shadow's checkpoint fields disabled. See
[`cp-abi.md`](cp-abi.md) §9.6.1 and `tests/run_preempt_ckpt_sim.py`.
The separate **A5d** bounded asynchronous COPY/FILL/list DMA engine
(`DmaEngine.scala`, host window `0x2200..0x22cf`, §`docs/cp-abi.md` §9.14) is
a host-doorbell-driven physical memory master, not an MCU firmware feature:
no firmware/command-format change was needed and the RV32IC firmware image is
unchanged (no `scripts/build_gpu_fw.sh` rebuild in this slice; the base
`gpu_fw.bin` remains **14,703 B**, SHA-256
`62515a1eece9b4f31e75ac5085efbc8183f9647572063a8e8d1330869c457417`,
`.bss` end `0x3d84` / 636-byte stack headroom). The MCU could later drive the
same doorbell/ring registers through its aperture, but no firmware COPY/DMA
producer integration is claimed here; translation remains unsupported and
rejected (`0x5d`).

Aurora has a GPU-internal RISC-V **firmware / front-end processor** (the
"GPU MCU") that runs GPU firmware, owns the GPU context and scheduler state,
and drives/observes the command processor (CP) ring. This is the same role
Imagination GPUs give their firmware processors and Arm GPUs give their
firmware/controller MCUs; it is **not** a host CPU and not a replacement for
the RV32I `AuroraSoC` bring-up CPU.

## 1. Core choice

| Candidate | License | Language | Why / why not |
|---|---|---|---|
| **PicoRV32** (selected) | **ISC** | Verilog-2005 | Small, single-file, permissive, well understood, no SystemVerilog requirement, native `mem_valid`/`mem_ready` bus maps cleanly onto the local SRAM/MMIO/aperture adapter. Upstream repo is archived but the pinned commit is stable. |
| Ibex | Apache-2.0 | SystemVerilog | Clean RV32IMC core with a proper bus (possibly too large/complex for the bring-up; SystemVerilog adds Verilator/lint constraints). A good production migration target if the firmware grows beyond a control processor. |
| VexRiscv | MIT | SpinalHDL (Verilog out) | Excellent plugin architecture, but generated Verilog/SpinalHDL integration is a heavier build dependency. |
| SERV | ISC | Verilog | Smallest, but bit-serial and too slow for a control plane that must service fences/rings; better suited to always-on power domains. |

The selected core is pinned as a git submodule:

```
thirdparty/picorv32   https://github.com/YosysHQ/picorv32.git
                      ef203c2b0a3fb793280f5114941416c425c5b461
```

No core source is vendored; the RTL build adds
`thirdparty/picorv32/picorv32.v` to the Verilator file list. PicoRV32 keeps
its ISC license; the Aurora wrapper/sub-system remains Apache-2.0.

## 2. Block diagram

```
 host BAR0 (0x02c0..0x02ff)                     GPU firmware SRAM (16 KiB)
        │  boot / RAM load / mailbox / IRQ              ▲
        ▼                                               │
 ┌────────────────────────── GpuMcu ────────────────────┴─────────────┐
 │  PicoRV32 (RV32IC) ── mem_valid/ready ── address decoder            │
 │      │                                   ├─ 0x0000..0x3fff SRAM      │
 │      │                                   ├─ 0x4000..0x43ff MCU MMIO  │
 │      │                                   └─ 0x8000_0000+ aperture    │
 │      │                                                   │           │
 │  context table / scheduler / preemption hook             │           │
 │      │                                                   ▼           │
 │      └── CP shadow, 4 contexts (selected by CP_CTX_SEL)       MemArbiter
 └───────────────┬───────────────────────────────────────────────┬────┘
                 │ CP config / doorbell / fence                  │ GPU/system
                 ▼                                               ▼ memory
          CommandProcessor ── launches ── CUs/raster/ROP     (existing top port)
```

## 3. Memory map

### 3.1 Host-visible MCU window (Aurora BAR0, 16 registers)

The window lives in the free 0x02c0..0x02ff slot between the global perf block
(ends at 0x02b0) and the per-CU perf block (starts at 0x0300).

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x02c0` | `MCU_CTL` | RW | bit0 enable/boot, bit1 reset, bit2 clear trap, bit3 hand CP ownership to the MCU |
| `0x02c4` | `MCU_STATUS` | RO | bit0 enabled, bit1 firmware ready, bit2 trap, bit3 command pending, bit4 reply pending, bit5 host IRQ, bit6 MCU IRQ, bit7 CP owner |
| `0x02c8` | `MCU_HEARTBEAT` | RO | firmware heartbeat |
| `0x02cc` | `MCU_MBOX_IN` | RW | host -> MCU command argument |
| `0x02d0` | `MCU_MBOX_IN_CTL` | RW | write bit0=1 to post a command; opcode in `[15:8]`; bit1=1 cancels |
| `0x02d4` | `MCU_MBOX_OUT` | RO | MCU -> host reply argument |
| `0x02d8` | `MCU_MBOX_OUT_CTL` | RO | bit0 valid, bit1 error, `[15:8]` status; write bit0=1 to release |
| `0x02dc` | `MCU_IRQ_STATUS` | RO | bit0 command pending, bit1 reply, bit2 trap, bit3 preemption, bit4 any CP IRQ |
| `0x02e0` | `MCU_IRQ_MASK` | RW | bit0 deliver command IRQ to the MCU, bit1 reply IRQ to the host, bit3 CP fence/fault IRQ to the MCU, bit4 trap IRQ, bit5 preemption IRQ |
| `0x02e4` | `MCU_RAM_ADDR` | RW | firmware SRAM byte address (word aligned) |
| `0x02e8` | `MCU_RAM_DATA` | RW | firmware SRAM load data |
| `0x02ec` | `MCU_RAM_WE` | W1P | write `RAM_DATA` at `RAM_ADDR`, then auto-increment by 4 |
| `0x02f0` | `MCU_MEM_BASE_LO` | RW | GPU aperture base `[31:0]` |
| `0x02f4` | `MCU_MEM_BASE_HI` | RW | GPU aperture base `[39:32]` |
| `0x02f8` | `MCU_CONTEXT` | RO | current context `[15:0]`, completed switches `[31:16]` |
| `0x02fc` | `MCU_PREEMPT` | W1P/RO | write bit0=1 requests a context switch; read bit0 pending, bit1 acknowledged |

### 3.1a G7.4 idle/IRQ evidence window (`0x1520..0x155b`)

The original 16-register window is full, so G7.4 adds a second, read-mostly
window after the L2 slice counters. It is RTL/firmware only; the gem5
functional model keeps the original window.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1520` | `MCU_EXT_IDLE_CTL` | RW | bit0 enable idle policy, `[15:8]` quiet threshold in poll iterations |
| `0x1524` | `MCU_EXT_IDLE_STATUS` | RO | bit0 idle, bit1 wake event pending, bit2 gated-state model, `[7:4]` state (0 active/1 idle/2 waking), `[11:8]` CP-busy mask |
| `0x1528` | `MCU_EXT_IDLE_COUNT` | RO | idle entries |
| `0x152c` | `MCU_EXT_WAKE_COUNT` | RO | idle exits caused by a wake event |
| `0x1530` | `MCU_EXT_IDLE_CYCLES` | RO | MCU clock cycles spent in the idle state |
| `0x1534` | `MCU_EXT_WAKE_LAT_LAST` | RO | cycles from the wake event to the firmware's idle-exit store |
| `0x1538` | `MCU_EXT_WAKE_LAT_MAX` | RO | worst observed wake latency |
| `0x153c` | `MCU_EXT_IRQ_NEST_MAX` | RO | deepest software nested-IRQ depth |
| `0x1540` | `MCU_EXT_IRQ_COUNT` | RO | IRQ handler entries (low 16 bits) |
| `0x1544` | `MCU_EXT_IRQ_PENDING_NEST` | RO | commands that arrived during an active handler |
| `0x1548` | `MCU_EXT_IRQ_LOST` | RO | lost commands/IRQs; must stay 0 |
| `0x154c` | `MCU_EXT_IRQ_ORDER` | RO | last four IRQ sources, 2 bits each (1 mailbox, 2 fence, 3 preempt) |
| `0x1550` | `MCU_EXT_CP_BUSY_MASK` | RO | per-CP-context activity input (busy bits) |
| `0x1554` | `MCU_EXT_IRQ_NESTED_TOTAL` | RO | nested dispatches serviced |
| `0x1558` | `MCU_EXT_BOOT_INFO` | RO | `[7:0]` firmware version, `[15:8]` update status, `[31:16]` staged image length |

### 3.1b A2 firmware queue-scheduler evidence window (`0x1680..0x16af`)

The A2 scheduler evidence mirrors are firmware-owned and read-only from the
host; the firmware writes them through the extended MCU MMIO offsets
`0x4120..0x414c`. They are not part of `PERF_CTL.clear` and reset with the MCU
reset or block reset.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1680` | `MCU_SCHED_STATE` | RO | `[0]` scheduler enabled, `[7:4]` active queue, `[11:8]` last completed queue, `[15:12]` last dispatched queue, `[19:16]` CP-context owner mask (0xf queue id = none) |
| `0x1684` | `MCU_SCHED_SUBMITS` | RO | queue doorbells accepted |
| `0x1688` | `MCU_SCHED_DISPATCHES` | RO | queue dispatches/resumes programmed into a CP context |
| `0x168c` | `MCU_SCHED_COMPLETIONS` | RO | queues that completed with head=tail and fence reached |
| `0x1690` | `MCU_SCHED_PREEMPTIONS` | RO | preemption requests honored at a workgroup boundary |
| `0x1694` | `MCU_SCHED_FAULTS` | RO | queues removed after a CP fault |
| `0x1698` | `MCU_SCHED_QSTATE` | RO | 4-bit state per queue (8 queues: `[3:0]` queue 0 ... `[31:28]` queue 7) |
| `0x169c` | `MCU_SCHED_ORDER` | RO | last eight dispatched queue ids, 4 bits each, newest in `[3:0]` |
| `0x16a0` | `MCU_SCHED_CP_IRQS` | RO | scheduler-owned dispatches that observed a CP fence IRQ |
| `0x16a4` | `MCU_SCHED_LAST_FAULT` | RO | `[7:0]` last faulted queue id, `[15:8]` CP fault code |
| `0x16a8` | `MCU_SCHED_PREEMPT_INFO` | RO | `[7:0]` last preempted queue, `[15:8]` saved next-workgroup cursor, `[23:16]` CP preempt status |
| `0x16ac` | `MCU_SCHED_PREEMPT_CYCLES` | RO | CP cycles from preempt request to workgroup-boundary pause for the last honored preemption |

These are event counters and firmware mirrors, not a calibrated performance
model: cycle evidence for preemption comes from the CP's
`CP_CTX_PREEMPT_CYCLES`, and the host benchmark/test measures
doorbell-to-completion cycles in simulation.

### 3.1c A1c kernel command-interface ring evidence window (`0x1710..0x173f`)

Firmware-owned, host read-only mirrors of the A1c control ring and faults.
They live in the free tail after the CP queue-engine window (`0x16e0..0x1704`)
and before the primitive-assembler window (`0x2000`) and are disjoint from
all earlier blocks (checked by `tests/test_host_regs.py`). They are not part of
`PERF_CTL.clear` and reset with MCU reset.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1710` | `KCMD_STATE` | RO | bit0 ring configured, bit1 pending (`head != tail`), bit2 fault latched, `[7:4]` active-engine mask (bit0 shared, bit1 graphics, bit2 compute), `[15:8]` active queue mask |
| `0x1714` | `KCMD_HEAD` | RO | control ring consumer byte offset |
| `0x1718` | `KCMD_TAIL` | RO | host-committed control ring producer tail |
| `0x171c` | `KCMD_DOORBELLS` | RO | accepted mailbox control-ring doorbells |
| `0x1720` | `KCMD_CMDS` | RO | control records processed |
| `0x1724` | `KCMD_FAULTS` | RO | control-record faults latched |
| `0x1728` | `KCMD_LAST_FAULT` | RO | `[7:0]` last fault code, `[15:8]` last processed opcode, `[23:16]` last processed queue id |
| `0x172c` | `KCMD_FAULT_OFF` | RO | ring offset of the last faulted control record |
| `0x1730` | `KCMD_ENGINE_ACTIVE` | RO | active queue mask per engine: `[7:0]` shared, `[15:8]` graphics, `[23:16]` compute |
| `0x1734` | `KCMD_RING_BASE` | RO | configured control ring base low 32 bits |
| `0x1738` | `KCMD_RING_SIZE` | RO | configured control ring size in bytes |
| `0x173c` | `KCMD_LAST_QID` | RO | `[7:0]` last processed queue id, `[15:8]` last processed opcode |

### 3.1d A2b time-slice quantum and host doorbell window (`0x1760..0x178f`)

Firmware-owned time-slice quantum/evidence mirrors and the host/user-mode
doorbell register live in the free tail after `CP_CTX_ENGINE` (`0x1740`) and
before the primitive-assembler window (`0x2000`). They are disjoint from all
earlier blocks (checked by `tests/test_host_regs.py`) and are not part of
`PERF_CTL.clear`. The firmware writes the mirrors through MCU MMIO
`0x4194..0x41b8`; `A2B_DOORBELL_PENDING` is the RTL-latched pending mask and
`A2B_DOORBELL_RING` is the host write trigger.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1760` | `A2B_SCHED_QUANTUM` | RO | configured quantum in MCU clock cycles (`0` = time-slicing off) |
| `0x1764` | `A2B_SCHED_SLICES` | RO | time-slice dispatch/resume starts under a nonzero quantum |
| `0x1768` | `A2B_SCHED_QUANTUM_EXPIRIES` | RO | quantum expiry decisions with an equal-priority same-class peer ready |
| `0x176c` | `A2B_SCHED_SLICE_CYCLES` | RO | measured MCU cycles of the last slice expiry/priority-preempt decision |
| `0x1770` | `A2B_SCHED_MAX_SLICE_CYCLES` | RO | worst observed slice length |
| `0x1774` | `A2B_SCHED_PREEMPT_DEFERRED` | RO | command-boundary fallback pauses (DRAW/unsupported commands) |
| `0x1778` | `A2B_DOORBELL_ACCEPTED` | RO | host doorbell requests accepted and armed to READY |
| `0x177c` | `A2B_DOORBELL_INVALID` | RO | well-formed doorbells rejected by queue validation |
| `0x1780` | `A2B_DOORBELL_FAULTS` | RO | malformed doorbell requests (empty queue mask / reserved bits) |
| `0x1784` | `A2B_DOORBELL_LAST` | RO | `[3:0]` queue id (8 = malformed slot), `[7:4]` reason, `[15:8]` owner, `[17:16]` engine |
| `0x1788` | `A2B_DOORBELL_PENDING` | RO | RTL-latched pending mask: bits `0..7` queues, bit `8` malformed request |
| `0x178c` | `A2B_DOORBELL_RING` | W | `[7:0]` queue bitmask, `[9:8]` engine class (0/1/2), `[23:16]` owner token; reserved bits fault |

Reasons in `A2B_DOORBELL_LAST[7:4]`: `0` accepted, `1` malformed bits/fault,
`2` empty/unmapped queue, `3` queue not in CONFIGURED state, `4` disabled,
`5` owner-token mismatch, `6` engine-class mismatch/invalid class. See §4.11.

### 3.1e A2c firmware packet-producer and boot/rollback window (`0x17a0..0x184f`)

Firmware-owned packet-producer evidence mirrors and persistent boot/update
metadata live in the free tail after the A2b window and before the assembler
window at `0x2000`. They are disjoint from all earlier blocks (checked by
`tests/test_host_regs.py`) and reset only with block/chip reset; the boot
metadata deliberately survives `MCU_CTL.reset` (firmware reboot) to model a
persistent slot store and anti-rollback counter. They are not part of
`PERF_CTL.clear`.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x17a0` | `A2C_PKT_JOBS` | RO | accepted firmware packet jobs |
| `0x17a4` | `A2C_PKT_BUILT` | RO | packet headers+payloads built by firmware |
| `0x17a8` | `A2C_PKT_DWORDS` | RO | packet header+payload dwords written by firmware |
| `0x17ac` | `A2C_PKT_LAST` | RO | `[7:0]` last kind, `[15:8]` queue id, `[23:16]` error code (0 ok) |
| `0x17b0` | `A2C_PKT_TAIL` | RO | last job packet-stream tail bytes (`ring_base + tail` is committed) |
| `0x17b4` | `A2C_PKT_HEAD` | RO | last observed CP head bytes at a scheduled queue completion |
| `0x17b8` | `A2C_PKT_BASE` | RO | last job ring base low 32 bits |
| `0x17bc` | `A2C_PKT_BYTES` | RO | last job packet-stream byte length |
| `0x17c0` | `A2C_PKT_FENCE` | RO | last job fence sequence low 32 bits |
| `0x17c4`/`0x17c8`/`0x17cc`/`0x17d0` | `A2C_BOOT_SLOT0_{FLAGS,VERSION,LEN,ADDR}` | RO | slot A metadata: flags (bit0 valid, bit1 active, bit2 pending, bit3 boot_ok, `[6:4]` G7.5b candidate phase 1 prepared/2 payload/3 verified, bit7 atomic commit journal marker), version, length, payload GPU address |
| `0x17d4..0x17f0` | `A2C_BOOT_SLOT0_HASH` | RO | slot A SHA-256 digest words 0..7 (big-endian digest words) |
| `0x17f4`/`0x17f8`/`0x17fc`/`0x1800` | `A2C_BOOT_SLOT1_{FLAGS,VERSION,LEN,ADDR}` | RO | slot B metadata (same layout) |
| `0x1804..0x1820` | `A2C_BOOT_SLOT1_HASH` | RO | slot B SHA-256 digest words 0..7 |
| `0x1824` | `A2C_BOOT_ROLLBACK_CTR` | RO | monotonic anti-rollback version floor (highest booted slot version; initially `0x74`) |
| `0x1828` | `A2C_BOOT_ROLLBACK_COUNT` | RO | rollback events (failed-boot rollback + explicit rollback) |
| `0x182c` | `A2C_BOOT_UPDATE_ACCEPTED` | RO | update checks accepted and staged |
| `0x1830` | `A2C_BOOT_UPDATE_REJECTED` | RO | update checks rejected |
| `0x1834` | `A2C_BOOT_DOWNGRADE_REJECTED` | RO | update checks rejected for version <= rollback floor |
| `0x1838` | `A2C_BOOT_LAST_STATUS` | RO | `[7:0]` last update/boot status code (`MCU_UPD_*`, including G7.5b boot-recovery codes `INCOMPLETE=9`, `UNVERIFIED=10`, `UNCOMMITTED=11`, `RECOVERED=12`, `NOT_READY=13`) |
| `0x183c` | `A2C_BOOT_LAST_VERSION` | RO | version associated with the last update/boot event |
| `0x1840` | `A2C_BOOT_LAST_FAULT` | RO | `[7:0]` fault code, `[15:8]` fault slot (0 or 1), `[23:16]` source (0 update check, 1 boot, 2 rollback) |
| `0x1844` | `A2C_BOOT_COUNT` | RO | firmware boot entries observed |

The write-side firmware view is at MCU MMIO `0x41c0..0x4264` (same order,
packet counters at `0x41c0..0x41e0`, slot blocks at `0x41e4`/`0x4214`,
boot counters/status at `0x4244..0x4264`); the firmware owns these registers
and the host reads the window above. A5c COPY/FILL jobs reuse the same
`A2C_PKT_*` evidence with `A2C_PKT_LAST[7:0]` = 3/4 and advance the CP
packet and `COPY_*` counters (no separate host window is added). G7.5b also
reuses this same 44-word `A2C_*` window and the existing slot/floor/status
registers for its live-update transaction evidence; no new host window or
register offset is introduced, so the existing disjointness checks are
unchanged (the reserved `0x268c..0x26bf` tail is not used).

### 3.1f A2d queue-persistence and completion-queue window (`0x1900..0x197f`)

This 32-register window follows A2c and ends before the assembler window at
`0x2000`. Persistent queue slots/global state are RTL registers that survive an
`MCU_CTL.reset`; completion-ring config/tail/count/fault and restore evidence
are firmware-owned host read-only mirrors (they reset with `MCU_CTL.reset`).
`A2D_PERSIST_CTL` bit0 is a host W1P direct wipe of the persisted RTL slots and
global scheduler state; `MCU_CTL = 2` alone never clears them.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1900` | `A2D_PERSIST_CTL` | W1P | bit0 wipe persisted slots/global state and increment wipe count; reads 0 |
| `0x1904` | `A2D_PERSIST_VALID` | RO | bitmask of valid persisted slots (`meta[31]` per slot) |
| `0x1908` | `A2D_PERSIST_WIPE_COUNT` | RO | explicit wipe events (firmware or host W1P); survives MCU reset |
| `0x190c` | `A2D_QDESC_SEL` | RW | host selector `0..7` for the persisted slot readback below |
| `0x1910` | `A2D_QDESC_META` | RO | selected slot meta: `[3:0]` state, `[4]` enabled, `[12:5]` owner, `[14:13]` priority, `[15]` packet, `[16]` pt_enable, `[18:17]` engine, `[19]` resume_pending, `[27:20]` vmid, `[31]` valid |
| `0x1914`/`0x1918` | `A2D_QDESC_BASE_LO`/`_HI` | RO | persisted ring base `[31:0]` / `[39:32]` |
| `0x191c` | `A2D_QDESC_SIZE` | RO | persisted ring size bytes |
| `0x1920` | `A2D_QDESC_TAIL` | RO | persisted producer tail bytes |
| `0x1924`/`0x1928` | `A2D_QDESC_FENCE_LO`/`_HI` | RO | persisted fence sequence |
| `0x192c`/`0x1930` | `A2D_QDESC_SATP_LO`/`_HI` | RO | persisted VM root `satp` |
| `0x1934` | `A2D_QDESC_AUX` | RO | selected slot aux: `[7:0]` fault code, `[15:8]` dispatch sequence |
| `0x1938` | `A2D_PERSIST_RESTORED` | RO | slots accepted/restored on the last firmware boot |
| `0x193c` | `A2D_PERSIST_RESTORE_FAULTS` | RO | slots rejected or in-flight-faulted on the last firmware boot |
| `0x1940` | `A2D_PERSIST_LAST_FAULT` | RO | `[7:0]` restore fault code, `[15:8]` queue id, `[23:16]` observed state |
| `0x1944` | `A2D_PERSIST_GSTATE` | RO | persisted scheduler global: bit0 `sched_enabled` |
| `0x1948` | `A2D_PERSIST_QUANTUM` | RO | persisted time-slice quantum cycles |
| `0x194c` | `A2D_RESERVED_0` | RO | reserved zero |
| `0x1950`/`0x1954` | `A2D_CQ_BASE_LO`/`_HI` | RO | completion ring base low/high (high validated zero) |
| `0x1958` | `A2D_CQ_SIZE` | RO | completion ring size bytes |
| `0x195c` | `A2D_CQ_ENTRY_SIZE` | RO | completion record stride bytes (`32` or `64`) |
| `0x1960` | `A2D_CQ_TAIL` | RO | next completion record write offset (`(tail+entry)&(size-1)`) |
| `0x1964` | `A2D_CQ_COUNT` | RO | completion records written since last valid config |
| `0x1968` | `A2D_CQ_SEQ` | RO | next completion record sequence number |
| `0x196c` | `A2D_CQ_FAULTS` | RO | invalid completion-ring config/address faults |
| `0x1970` | `A2D_CQ_STATUS` | RO | bit0 configured, bit1 fault latched (record writes suppressed while latched) |
| `0x1974` | `A2D_CQ_LAST_FAULT` | RO | `[7:0]` error code, `[15:8]` source (`0` mailbox, `1` kernel command ring) |
| `0x1978` | `A2D_CQ_LAST_RECORD` | RO | packed `w1` of the last written completion record (same encoding as record word 1) |
| `0x197c` | `A2D_RESERVED_1` | RO | reserved zero |

### 3.1g A2e hardware completion-queue writer window (`0x1a00..0x1a7f`)

This 32-register window sits in the free tail between A2d and the extended L2
slice window (`0x1b00..0x1cff`), and is disjoint from every other host window.
Host writes are RW/W1P per the table; the engine state (active/staging config,
tail/count/sequence, fault latch/evidence, IRQ status, DMA FSM and event
staging) is cleared by `MCU_CTL.reset`. A firmware mirror of offsets
`0x00..0x7c` plus the event registers at `+0x80..+0x94` lives at MCU CPU
addresses `0x5000..0x50ff` (`MCU_MMIO` offset `0x1000..0x10ff`). While
`HWCQ_STATUS.enabled` (bit1) is set, the MCU scheduler stages each completion/
fault/preempt/reset event in the mirror event registers and the RTL engine
builds and DMA-writes the record; otherwise it uses the A2d firmware-written
path unchanged.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1a00` | `HWCQ_CTL` | RW | bit0 enable the hardware completion-queue engine |
| `0x1a04` | `HWCQ_CMD` | W1P | bit0 apply staged config, bit1 wipe ring state (tail/count/seq/last-record/IRQ), bit2 reset/abort engine (config/state/latch/event/IRQ; keeps diagnostic counters and fault evidence); reads 0; one-hot expected (reset > wipe > apply) |
| `0x1a08`/`0x1a0c` | `HWCQ_CFG_BASE_LO`/`_HI` | RW | staged ring base low/high; base must be nonzero, 64-byte aligned, high must be 0, and `base+size <= 0x10000000` |
| `0x1a10` | `HWCQ_CFG_SIZE` | RW | staged ring size bytes: power of two in `64..0x1000000` |
| `0x1a14` | `HWCQ_CFG_ENTRY_SIZE` | RW | staged record stride bytes: `32` or `64`, `<= size` |
| `0x1a18`/`0x1a1c` | `HWCQ_BASE_LO`/`_HI` | RO | active ring base low/high |
| `0x1a20` | `HWCQ_SIZE` | RO | active ring size bytes |
| `0x1a24` | `HWCQ_ENTRY_SIZE` | RO | active record stride bytes |
| `0x1a28` | `HWCQ_STATUS` | RO | bit0 configured, bit1 enabled (configured && CTL.enable && !fault latched), bit2 engine busy (active DMA or queued events), bit3 fault latched, bit4 event done (all accepted submits drained/rejected, or an abort with pending work), bit5 any IRQ pending, bit6 pending FIFO full (8 staged events), bit7 masked IRQ line asserted (`io.irq` contribution) |
| `0x1a2c` | `HWCQ_TAIL` | RO | next record write offset `(tail+entry)&(size-1)` |
| `0x1a30` | `HWCQ_COUNT` | RO | records committed since last valid apply/wipe |
| `0x1a34` | `HWCQ_SEQ` | RO | next record sequence number |
| `0x1a38` | `HWCQ_LAST_RECORD` | RO | packed `w1` of the last committed record |
| `0x1a3c` | `HWCQ_FAULTS` | RO | cumulative config/event/DMA faults (preserved across valid apply/wipe/reset; cleared by MCU reset) |
| `0x1a40` | `HWCQ_LAST_FAULT` | RO | `[7:0]` code (`1` addr/base, `2` size, `3` entry, `4` event while not ready, `5` legacy event-while-busy reserved/not emitted by A2g, `6` invalid event fields, `7` event while FIFO full, `8` DMA/IOMMU fault), `[15:8]` source (`0` host config, `1` event submit, `2` DMA), `[23:16]` field (`1` base, `2` size, `3` entry, `4` event, `5` DMA target), `[31:24]` zero |
| `0x1a44`/`0x1a48` | `HWCQ_FAULT_ADDR_LO`/`_HI` | RO | offending config base (low/high), event `w1` (low), or DMA target address (low) |
| `0x1a4c` | `HWCQ_FAULT_DATA` | RO | offending value: base low for base/range faults, size, entry, event `w1`, or DMA word index |
| `0x1a50` | `HWCQ_IRQ_STATUS` | RO | sticky bit0 completion record committed, bit1 fault; cleared by `HWCQ_IRQ_CLEAR` or valid apply/wipe/reset |
| `0x1a54` | `HWCQ_IRQ_MASK` | RW | bit0 completion IRQ enable, bit1 fault IRQ enable; masked pending asserts the top-level host IRQ line via `HWCQ_STATUS.bit7` and `mcu.io.irq` |
| `0x1a58` | `HWCQ_IRQ_CLEAR` | W1P | clear IRQ status bits `[1:0]`; fault latch remains until valid apply/reset |
| `0x1a5c` | `HWCQ_WRITES` | RO | cumulative 32-bit DMA dword writes completed |
| `0x1a60` | `HWCQ_LAST_CYCLES` | RO | MCU clock cycles of the last committed record |
| `0x1a64` | `HWCQ_COMMITS` | RO | cumulative committed records since MCU reset |
| `0x1a68` | `HWCQ_CFG_COUNT` | RO | valid configs applied since MCU reset |
| `0x1a6c` | `HWCQ_ABORTS` | RO | active records aborted by a command/disable (partial bytes may remain; tail/count/seq are not advanced) |

`HWCQ_IRQ_STATUS` raw pending is also visible as `MCU_IRQ_STATUS` bit5; when
masked it drives the real `io.irq` top-level host interrupt line (OR'd with the
existing host/MCU IRQ sources). The existing `MCU_IRQ_STATUS` bits `[4:0]` are
unchanged.

### 3.1h A2g event-queue and interrupt-coalescing window (`0x1a80..0x1aff`)

This 32-register window sits directly after HWCQ (`0x1a7f`) and before the
extended L2 slice window (`0x1b00..0x1cff`), disjoint from every other host
window. It exposes the bounded 8-entry pending-event FIFO plus the active DMA
record, completion-IRQ coalescing controls/status/counters, host validation
staging that shares the firmware mirror event staging registers, and the
opt-in warm-reset configuration persistence control. The engine drains FIFO
entries strictly in order; each accepted event snapshots its fields at submit
and each record commits its own tail/count/sequence/last-record/IRQ state
atomically only after all 8 or 16 dwords complete. `EVQ_EV_*` staging writes
update the same registers as firmware mirror offsets `0x80..0x94`; writes to
`EVQ_EV_SUBMIT` (bit0) or the firmware mirror submit register ring the same
validation/enqueue path. Completion coalescing is disabled by default, which
preserves the A2e immediate-completion IRQ behavior; fault IRQ is always
immediate. Full contract and exact error/abort/persistence semantics are in
§4.16.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1a80` | `EVQ_CTL` | RW | bit0 enable completion-IRQ coalescing (reset 0 = legacy immediate raise) |
| `0x1a84` | `EVQ_THRESHOLD` | RW | completion coalesce threshold count; writes clamp to 1..16 (`0`→`1`, `>16`→`16`), reset 1 |
| `0x1a88` | `EVQ_TIMER` | RW | completion coalesce timer in MCU cycles, `0` disables timer-only coalescing, reset 0 |
| `0x1a8c` | `EVQ_PERSIST_CTL` | RW | bit0 opt-in: preserve HWCQ/EVQ configuration across warm `MCU_CTL.reset`; survives MCU reset, cleared by host write 0/chip reset, reset 0 |
| `0x1a90` | `EVQ_STATUS` | RO | bit0 FIFO empty, bit1 FIFO full, bit2 active DMA busy, bit3 engine busy (DMA or FIFO nonempty), bit4 coalesce pending, bit5 coalesce timer active, bit6 coalesce enabled, bit7 completion IRQ status pending (`HWCQ_IRQ_STATUS.bit0`), bit8 persist enabled, bit9 fault latched |
| `0x1a94` | `EVQ_QUEUE_COUNT` | RO | pending staged events in FIFO (`0..8`, excludes active DMA record) |
| `0x1a98` | `EVQ_QUEUE_DEPTH` | RO | constant FIFO capacity (`8`) |
| `0x1a9c` | `EVQ_ENQUEUED` | RO | cumulative accepted event submissions (survives apply/wipe/reset, cleared by MCU reset) |
| `0x1aa0` | `EVQ_DISCARDED` | RO | cumulative queued events discarded by abort/wipe/disable/reset/apply/DMA fault (excludes the active record counted by `HWCQ_ABORTS`) |
| `0x1aa4` | `EVQ_FULL_REJECTS` | RO | cumulative submissions rejected while FIFO full (code 7) |
| `0x1aa8` | `EVQ_HIGH_WATER` | RO | peak pending FIFO count (`0..8`) since last reset/apply/wipe/disable/DMA-fault/abort lifecycle |
| `0x1aac` | `EVQ_IRQ_PENDING` | RO | completion events accumulated in the current IRQ batch since last completion W1C/clear/apply/wipe/reset |
| `0x1ab0` | `EVQ_IRQ_EVENTS` | RO | cumulative committed completion events counted for IRQ coalescing |
| `0x1ab4` | `EVQ_IRQ_RAISED` | RO | cumulative completion IRQ 0→1 raises (immediate/threshold/timer) |
| `0x1ab8` | `EVQ_IRQ_THRESHOLD_HITS` | RO | cumulative raises caused by reaching `EVQ_THRESHOLD` |
| `0x1abc` | `EVQ_IRQ_TIMER_HITS` | RO | cumulative raises caused by timer expiry |
| `0x1ac0` | `EVQ_IRQ_LAST_CYCLES` | RO | cycles from first pending completion in the batch to the most recent completion IRQ raise (`0` for an immediate first-commit raise) |
| `0x1ac4` | `EVQ_IRQ_CLEAR` | W1P | alias of `HWCQ_IRQ_CLEAR` W1C bits `[1:0]`; bit0 clears completion status + pending/timer batch, bit1 clears fault IRQ status (fault latch remains); reads 0 |
| `0x1ac8` | `EVQ_EV_W1` | RW | shared staged event word 1 (`qid/engine/status/flags`, same encoding as `HWCQ` event mirror) |
| `0x1acc` | `EVQ_EV_HEAD` | RW | shared staged observed head |
| `0x1ad0` | `EVQ_EV_PAYLOAD` | RW | shared staged payload |
| `0x1ad4` | `EVQ_EV_FENCE_LO` | RW | shared staged fence sequence low |
| `0x1ad8` | `EVQ_EV_FENCE_HI` | RW | shared staged fence sequence high |
| `0x1adc` | `EVQ_EV_SUBMIT` | W1P | bit0 submit the shared staged event into the FIFO; reads 0 |
| `0x1ae0` | `EVQ_EV_RESULT` | RO | last submit result code: `0` accepted, `4` not ready, `6` invalid fields, `7` FIFO full (cleared by reset/wipe/apply) |

### 3.1i A2h protected queue doorbell and message-interrupt window (`0x24e0..0x253f`)

This 24-register window occupies the assigned disjoint reservation
`0x24e0..0x253f` after the DMA window at `0x22cf`; it does not overlap the
active/planned peer reservations in `0x2160..0x24df`, and is not part of
`PERF_CTL.clear`. It is implemented by the top-level
`ProtectedDoorbell` engine, not by the MCU firmware; the legacy A2b window
(`0x1760..0x178f`) and all existing MMIO windows remain unchanged. Full
semantics, fault codes and honest boundaries are in §4.17 and
[`cp-abi.md`](cp-abi.md) §9.16.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x24e0` | `A2H_CAP` | RO | capability `0x0007_0801`: `[7:0]` version 1, `[15:8]` 8 queues, bit16 owner validation, bit17 message interrupt, bit18 external IRQ event source |
| `0x24e4` | `A2H_CTL` | RW/W1P | bit0 doorbell engine enable, bit1 message-interrupt delivery enable, bit2 W1P clear fault latch/evidence (reads 0); bits `[31:3]` reserved, rejected loudly as an MSI-config fault |
| `0x24e8` | `A2H_STATUS` | RO | bit0 doorbell enable, bit1 MSI enable, bit2 any queue armed, bit3 any pending event, bit4 pending unmasked event waiting for write, bit5 message write busy, bit6 fault latched, bit7 unmasked pending IRQ line |
| `0x24ec` | `A2H_FAULTS` | RO | cumulative rejected doorbell/queue-config/MSI-config faults (not cleared by `CTL.bit2`) |
| `0x24f0` | `A2H_LAST_FAULT` | RO | `[7:0]` code, `[15:8]` source (0 doorbell, 1 queue config, 2 MSI config), `[23:16]` queue id, `[31:24]` detail/reason |
| `0x24f4` | `A2H_FAULT_ADDR_LO` | RO | fault evidence address low 32 bits |
| `0x24f8` | `A2H_FAULT_ADDR_HI` | RO | fault evidence address high bits |
| `0x24fc` | `A2H_FAULT_DATA` | RO | offending doorbell/config word |
| `0x2500` | `A2H_Q_SEL` | RW | selected queue 0..7; writes with reserved bits or index >=8 reject with config fault |
| `0x2504` | `A2H_Q_BASE_LO` | RW | selected queue ring base `[31:0]` (locked while armed) |
| `0x2508` | `A2H_Q_SIZE` | RW | selected queue ring size bytes, power of two 64..65536 (locked while armed) |
| `0x250c` | `A2H_Q_OWNER` | WO | selected queue 8-bit owner key; always reads 0; upper bits reject loudly; locked while armed |
| `0x2510` | `A2H_Q_ATTR` | RW | `[1:0]` engine class (0 shared/1 graphics/2 compute; 3 rejected), `[31:24]` base `[39:32]`, other bits reserved rejected; locked while armed |
| `0x2514` | `A2H_Q_ARM` | W1P | bit0 arm/configure selected queue, bit1 disarm; other bits or both bits rejected; reads 0; successful arm rotates the 4-bit generation |
| `0x2518` | `A2H_Q_STATE` | RO | selected queue: `[0]` armed, `[1]` tail valid, `[3:2]` engine, `[7:4]` generation, `[15:8]` last doorbell reason (0 accepted, 1 disabled, 2 bad queue, 3 unarmed, 4 stale generation, 5 owner mismatch, 6 bad tail), `[31:16]` last accepted tail |
| `0x251c` | `A2H_DB_RING` | W | protected doorbell word: `[3:0]` queue id, `[7:4]` expected generation, `[15:8]` owner key, `[31:16]` producer tail bytes; reads 0 |
| `0x2520` | `A2H_DB_ACCEPTED` | RO | accepted protected doorbells |
| `0x2524` | `A2H_MSI_ADDR_LO` | RW | message target `[31:0]`: 4-byte aligned, nonzero, `< 0x1000_0000` (writes while busy reject) |
| `0x2528` | `A2H_MSI_ADDR_HI` | RW | must be 0; nonzero (64-bit target) rejected loudly as unsupported |
| `0x252c` | `A2H_MSI_DATA` | RW | 32-bit message data (writes while busy reject) |
| `0x2530` | `A2H_MSI_MASK` | RW | per-source mask bits `[1:0]` (1 = masked), reset `0x3`; reserved bits reject |
| `0x2534` | `A2H_MSI_PENDING` | RO | sticky pending bits: bit0 protected doorbell accepted, bit1 fault or rising edge of the existing device IRQ line |
| `0x2538` | `A2H_MSI_ACK` | W1P | bits `[1:0]` W1C acknowledge (clears pending and delivery-sent state); reserved bits or writes while busy reject; reads 0 |
| `0x253c` | `A2H_MSI_DELIVERED` | RO | completed message memory writes |
| `0x2540` | `A2H_END` | — | end of window |

### 3.1j A2h.2 bounded multi-vector message-interrupt window (`0x26c0..0x271f`)

This 24-register window occupies the assigned disjoint reservation
`0x26c0..0x271f`; it is served by the same top-level `ProtectedDoorbell`
engine and shares its deterministic legacy-priority line master (no extra
arbiter slot or block ABI change). Reset state is disabled and fully masked
(`A2H_MV_CTL=0`, `A2H_MV_VEC_ENABLE=0`, `A2H_MV_VEC_MASK=0xff`,
`A2H_MV_SRC_MASK=0x3ff`, zero pending/delivered), so the legacy `A2H_*`
single-vector window, A2b firmware doorbell and every default cycle contract
are unchanged. Exact semantics and faults are in §4.18 and
[`cp-abi.md`](cp-abi.md) §9.18.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x26c0` | `A2H_MV_CAP` | RO | `0x070a_0801`: `[7:0]` version 1, `[15:8]` 8 vectors, `[23:16]` 10 sources, `[31:24]` feature flags 0x07 (routing, per-vector enable/mask, per-vector counters) |
| `0x26c4` | `A2H_MV_CTL` | RW/W1P | bit0 multi-vector engine enable, bit1 W1P clear fault latch/evidence (reads 0); bits `[31:2]` reserved, rejected `0x69`/detail 1 |
| `0x26c8` | `A2H_MV_STATUS` | RO | bit0 enable, bit1 any vector enabled, bit2 any pending, bit3 eligible pending waiting, bit4 vector write busy, bit5 fault latched, bit6 unmasked pending IRQ line (bit7 zero) |
| `0x26cc` | `A2H_MV_FAULTS` | RO | cumulative multi-vector config faults (not cleared by `CTL.bit1`) |
| `0x26d0` | `A2H_MV_LAST_FAULT` | RO | `[7:0]` code `0x69`, `[15:8]` source 3, `[23:16]` vector/raw id, `[31:24]` detail |
| `0x26d4`/`0x26d8` | `A2H_MV_FAULT_ADDR_LO/HI` | RO | fault evidence address |
| `0x26dc` | `A2H_MV_FAULT_DATA` | RO | offending configuration word |
| `0x26e0` | `A2H_MV_VEC_SEL` | RW | selected vector 0..7; reserved bits or value >=8 reject detail 4 |
| `0x26e4` | `A2H_MV_VEC_ADDR_LO` | RW | selected vector target `[31:0]`: 4-byte aligned, nonzero, `< 0x1000_0000`; busy/bad writes reject |
| `0x26e8` | `A2H_MV_VEC_ADDR_HI` | RW | must be 0; wider targets reject detail 2; reads 0 |
| `0x26ec` | `A2H_MV_VEC_DATA` | RW | selected vector 32-bit data word; busy writes reject |
| `0x26f0` | `A2H_MV_VEC_ENABLE` | RW | bits `[7:0]` per-vector enable, reset 0; enabling a vector without a valid target rejects detail 5; `[31:8]` reserved |
| `0x26f4` | `A2H_MV_VEC_MASK` | RW | bits `[7:0]` per-vector mask (1 = masked), reset `0xff`; reserved bits reject |
| `0x26f8` | `A2H_MV_VEC_PENDING` | RO | bits `[7:0]` sticky per-vector pending |
| `0x26fc` | `A2H_MV_VEC_ACK` | W1P | bits `[7:0]` W1C acknowledge clearing pending and delivery-sent latches; busy or reserved bits reject; reads 0 |
| `0x2700` | `A2H_MV_VEC_DELIVERED` | RO | delivered count of the selected vector (reset 0) |
| `0x2704` | `A2H_MV_VEC_STATE` | RO | selected vector: `[0]` enable, `[1]` mask, `[2]` pending, `[3]` sent |
| `0x2708` | `A2H_MV_SRC_ROUTE` | RW | 10 packed 3-bit source-to-vector routes in `[29:0]` (source 0..7 queue accepted doorbells, 8 fault, 9 external IRQ edge), reset 0; `[31:30]` reserved |
| `0x270c` | `A2H_MV_SRC_MASK` | RW | bits `[9:0]` per-source mask (1 = masked/ignored), reset `0x3ff`; reserved bits reject |
| `0x2710` | `A2H_MV_DELIVERED_TOTAL` | RO | total completed vector message memory writes |
| `0x2714` | `A2H_MV_LAST_VEC` | RO | bit3 valid, `[2:0]` last delivered vector |
| `0x2718` | `A2H_MV_LAST_SOURCE` | RO | bit16 valid, `[10:8]` routed vector, `[3:0]` source id of last unmasked event |
| `0x271c` | `A2H_MV_RESERVED` | RO | reserved zero |
| `0x2720` | `A2H_MV_END` | — | end of window |

### 3.1k G7.4 service-split ownership/access and isolated evidence window (`0x2780..0x27df`)

This 24-register window sits in the assigned disjoint tail after the earlier
MCU windows and is read-only from the host (`HostRegs.G74_*`). It is owned by
the MCU mailbox front-end together with the existing firmware service opcode
spaces: `PM` covers power/clock commands `0x50..0x5f` and `SEC` covers
update/security commands `0x60..0x6f` (opcode aliases `0x10..0x1e` are not
service-gated). Both services share one 10-word layout starting at `0x2790`
(PM) and `0x27b8` (SEC). Writes to this window are ignored; state resets with
`MCU_CTL.reset` (no chip-power-loss persistence). The firmware binary is not
changed: authorized service commands still execute in the existing firmware
handlers, while ownership/auth enforcement and rejected/control replies live
in the MCU front-end.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x2780` | `G74_CAP` | RO | capability `0x0008_A201`: `[7:0]` version 1, `[11:8]` 2 services, `[15:12]` 10 registers/service, `[23:16]` 8 owner bits |
| `0x2784` | `G74_STATUS` | RO | bit0 PM locked, bit1 SEC locked, bit2 PM auth pending, bit3 SEC auth pending, bit4 PM fault latched, bit5 SEC fault latched |
| `0x2788` | `G74_RESERVED0` | RO | reserved zero |
| `0x278c` | `G74_RESERVED1` | RO | reserved zero |
| `0x2790` | `G74_PM_STATE` | RO | bit0 locked, bit1 auth pending, bit2 fault latched, `[15:8]` owner token, `[23:16]` last error code, `[31:24]` last opcode |
| `0x2794` | `G74_PM_COUNTERS` | RO | `[7:0]` accepted service calls, `[15:8]` rejected, `[23:16]` faults, `[31:24]` successful auth grants (8-bit wrapping) |
| `0x2798` | `G74_PM_LAST_ACCEPT` | RO | `[7:0]` last accepted opcode, `[15:8]` status, `[23:16]` service id (0 PM/1 SEC) |
| `0x279c` | `G74_PM_LAST_ACCEPT_ARG` | RO | full 32-bit argument of the last accepted service command |
| `0x27a0` | `G74_PM_LAST_REJECT` | RO | `[7:0]` opcode, `[15:8]` error code, `[23:16]` source (0 front-end gate/control, 1 firmware reply), `[31:24]` service id |
| `0x27a4` | `G74_PM_LAST_REJECT_ARG` | RO | full 32-bit argument of the last rejected command |
| `0x27a8` | `G74_PM_LAST_FAULT` | RO | `[7:0]` fault code (gate `MCU_SVC_ERR_*` or handler status/update code), `[15:8]` opcode, `[23:16]` service id, `[31:24]` source |
| `0x27ac` | `G74_PM_DOMAIN_STATE` | RO | live functional `PWR_CTL` domain value |
| `0x27b0` | `G74_PM_LAST_AUTH` | RO | `[7:0]` last auth result (0 grant, else error), `[15:8]` supplied owner, `[31:24]` service id |
| `0x27b4` | `G74_PM_RESERVED` | RO | reserved zero |
| `0x27b8` | `G74_SEC_STATE` | RO | same layout as `G74_PM_STATE` |
| `0x27bc` | `G74_SEC_COUNTERS` | RO | same layout as `G74_PM_COUNTERS` |
| `0x27c0` | `G74_SEC_LAST_ACCEPT` | RO | same layout as `G74_PM_LAST_ACCEPT` |
| `0x27c4` | `G74_SEC_LAST_ACCEPT_ARG` | RO | same layout as `G74_PM_LAST_ACCEPT_ARG` |
| `0x27c8` | `G74_SEC_LAST_REJECT` | RO | same layout as `G74_PM_LAST_REJECT` |
| `0x27cc` | `G74_SEC_LAST_REJECT_ARG` | RO | same layout as `G74_PM_LAST_REJECT_ARG` |
| `0x27d0` | `G74_SEC_LAST_FAULT` | RO | same layout as `G74_PM_LAST_FAULT` |
| `0x27d4` | `G74_SEC_DOMAIN_STATE` | RO | `[7:0]` active slot version, `[15:8]` rollback floor, `[23:16]` last boot/update status, `[31:24]` active slot |
| `0x27d8` | `G74_SEC_LAST_AUTH` | RO | same layout as `G74_PM_LAST_AUTH` |
| `0x27dc` | `G74_SEC_RESERVED` | RO | reserved zero |
| `0x27e0` | `G74_END` | — | end of window |

### 3.2 MCU (PicoRV32) address map

| Range | Size | Use |
|---|---|---|
| `0x0000_0000..0x0000_3fff` | 16 KiB | private firmware SRAM, boot vector at 0, stack top `0x4000` (grows down from the top of SRAM) |
| `0x0000_4000..0x0000_43ff` | 1 KiB | MCU control/status, CP shadow, A2/A2b/A2c scheduler, packet and boot registers (table below) |
| `0x0000_5000..0x0000_50ff` | 256 B | A2e hardware completion-queue mirror/event block (`MCU_HWCQ_BASE`; host HWCQ offsets `0x00..0x7c` plus event staging `0x80..0x94`) |
| `0x8000_0000..0x8fff_ffff` | 256 MiB | GPU/system-memory aperture; IOVA = `MCU_MEM_BASE + (addr & 0x0fff_ffff)`. When the G4.5 IOMMU is enabled the IOVA is translated through the selected PASID; otherwise it bypasses to `PA = IOVA` |

The aperture is **not** a separate memory: the MCU memory master joins the
existing top-level `MemArbiter` next to the CUs and CP, so MCU loads/stores use
the same UMA path as every other GPU master.

### 3.3 MCU-internal MMIO (firmware view)

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x4000` | `STATUS` | RW | read: fw_ready/pending/trap/preempt/CP-owner; write bit0=1 sets fw_ready |
| `0x4004` | `HEARTBEAT` | RW | firmware heartbeat |
| `0x4008` | `MBOX_IN` | RO | host command argument |
| `0x400c` | `MBOX_IN_CTL` | RO | bit0 valid, `[15:8]` opcode |
| `0x4010` | `MBOX_IN_ACK` | W1P | clear the command |
| `0x4014` | `MBOX_OUT` | RW | reply argument |
| `0x4018` | `MBOX_OUT_SET` | W1P | bit0 valid, bit1 error, `[15:8]` status |
| `0x401c` | `IRQ_STATUS` | RO | command/reply/trap/preempt bits |
| `0x4020` | `IRQ_CLEAR` | W1P | clear command/reply IRQ |
| `0x4024`/`0x4028` | `MEM_BASE_LO/HI` | RW | aperture base |
| `0x402c` | `GPU_STATUS` | RO | legacy AuroraTop STATUS |
| `0x4030` | `GPU_LAUNCH` | W1P | optional direct legacy launch (bring-up only; ignored in CP mode) |
| `0x4034`/`0x4038` | `CONTEXT_ID`/`CONTEXT_SWITCHES` | RW | software context state |
| `0x403c`/`0x4040` | `PREEMPT`/`PREEMPT_ACK` | RO/W1P | host preemption request / firmware ack |
| `0x4044` | `CP_ENABLE` | RW | CP enable shadow |
| `0x4048`/`0x404c` | `CP_RING_BASE`/`CP_RING_BASE_HI` | RW | CP ring base (40-bit) |
| `0x4050` | `CP_RING_SIZE` | RW | ring size in bytes |
| `0x4054` | `CP_RING_TAIL` | RW | CP doorbell / producer offset |
| `0x4058` | `CP_RING_HEAD` | RO | CP consumer offset |
| `0x405c`/`0x4060` | `CP_FENCE_SEQ_LO/HI` | RW | fence sequence |
| `0x4064`/`0x4068` | `CP_FENCE_ACK_LO/HI` | RO | completed fence |
| `0x406c` | `CP_IRQ_STATUS` | RO | CP IRQ status |
| `0x4070` | `CP_IRQ_MASK` | RW | CP IRQ mask |
| `0x4074` | `CP_IRQ_CLEAR` | W1P | clear CP IRQ status |
| `0x4078` | `CP_STATUS` | RO | bit0 busy, bit1 fault, bit2 enable |
| `0x407c` | `CP_FAULT` | RO | CP fault code |
| `0x4080` | `CP_CLEAR_FAULT` | W1P | clear CP fault |
| `0x4084` | `CP_ROP_PASSED` | RO | last ROP pass count |
| `0x4088` | `CP_OWNER` | RO | MCU currently owns CP config |
| `0x408c` | `SCHED_SCRATCH` | RW | legacy firmware scratch (no hardware state) |
| `0x4090` | `CP_CTX_SEL` | RW | hardware CP context addressed by the `CP_*` shadow above |
| `0x4094` | `CP_CTX_PRIORITY` | RW | 2-bit scheduler priority of `CP_CTX_SEL` |
| `0x4098` | `CP_CTX_PREEMPT` | RW | bit0 boundary-first preempt of `CP_CTX_SEL` |
| `0x409c` | `CP_CTX_RESET` | W1P | reset `CP_CTX_SEL`'s runtime state only |
| `0x40a0` | `CP_CTX_COUNT` | RO | number of hardware CP contexts (4) |
| `0x40d8` | `CP_CTX_PT_ENABLE` | RW | bit0: `CP_CTX_SEL` runs with CU translation (G7.2) |
| `0x40dc`/`0x40e0` | `CP_CTX_PT_SATP_LO/HI` | RW | `satp` root PPN / MODE+ASID for `CP_CTX_SEL` |
| `0x40e4` | `CP_CTX_PT_VMID` | RW | software VMID tag `[7:0]` (no MMU effect yet) |
| `0x40e8` | `PWR_CTL` | RW | G7.4 idle policy: bit0 enable, `[15:8]` quiet threshold |
| `0x40ec` | `PWR_STATE` | W | write bit0=1 to declare idle, bit0=0 to leave idle |
| `0x40f0` | `IRQ_STATS0` | RW | `[7:0]` max depth, `[15:8]` pending-nested, `[23:16]` lost, `[31:24]` fence events |
| `0x40f4` | `IRQ_STATS1` | RW | `[15:0]` handler entries, `[31:16]` nested dispatches |
| `0x40f8` | `IRQ_ORDER` | RW | last four IRQ sources, 2 bits each |
| `0x40fc` | `BOOT_INFO` | RW | version/update-status/staged-length word |
| `0x4100` | `CP_CTX_RING_MODE` | RW | bit0: selected context legacy (0) / packet-stream (1) framing |
| `0x4104` | `CP_CTX_PREEMPT_STATUS` | RO | selected context G7.7 preempt status (bit0 paused, bit1 resumed, bit2 deferred, bit3 unsupported) |
| `0x4108` | `CP_CTX_PREEMPT_CYCLES` | RO | selected context preempt request-to-pause/drain cycles |
| `0x410c` | `CP_CTX_RESUME` | W1P | write bit0=1 to clear the selected context's preempt request and resume its saved cursor |
| `0x4110` | `CP_CTX_WG_PROGRESS` | RO | selected context live/saved next workgroup index |
| `0x4114` | `CP_CTX_SAVED_WG` | RO | selected context saved next workgroup cursor while paused |
| `0x4118` | `CP_CTX_ENGINE` | RW | selected context queue-engine class (0 shared/legacy, 1 graphics, 2 compute; 3 reserved) |
| `0x4120` | `SCHED_STATE` | RW | packed scheduler state mirror (`MCU_SCHED_STATE`) |
| `0x4124` | `SCHED_SUBMITS` | RW | queue doorbell count mirror |
| `0x4128` | `SCHED_DISPATCHES` | RW | queue dispatch count mirror |
| `0x412c` | `SCHED_COMPLETIONS` | RW | queue completion count mirror |
| `0x4130` | `SCHED_PREEMPTIONS` | RW | honored preemption count mirror |
| `0x4134` | `SCHED_FAULTS` | RW | queue fault count mirror |
| `0x4138` | `SCHED_QSTATE` | RW | per-queue state nibble mirror |
| `0x413c` | `SCHED_ORDER` | RW | dispatch order log mirror |
| `0x4140` | `SCHED_CP_IRQS` | RW | scheduler-observed CP fence IRQ count |
| `0x4144` | `SCHED_LAST_FAULT` | RW | last faulted queue/CP fault code mirror |
| `0x4148` | `SCHED_PREEMPT_INFO` | RW | last preempted queue/saved WG/status mirror |
| `0x414c` | `SCHED_PREEMPT_CYCLES` | RW | last preempt drain cycles mirror |
| `0x4150` | `KCMD_STATE` | RW | kernel command ring packed state mirror (`KCMD_STATE`) |
| `0x4154` | `KCMD_HEAD` | RW | control ring consumer offset mirror |
| `0x4158` | `KCMD_TAIL` | RW | control ring producer tail mirror |
| `0x415c` | `KCMD_DOORBELLS` | RW | accepted doorbell count mirror |
| `0x4160` | `KCMD_CMDS` | RW | processed control record count mirror |
| `0x4164` | `KCMD_FAULTS` | RW | control-record fault count mirror |
| `0x4168` | `KCMD_LAST_FAULT` | RW | last fault/opcode/queue mirror |
| `0x416c` | `KCMD_FAULT_OFF` | RW | faulted record offset mirror |
| `0x4170` | `KCMD_ENGINE_ACTIVE` | RW | active queue masks per engine mirror |
| `0x4174` | `KCMD_RING_BASE` | RW | configured control ring base low mirror |
| `0x4178` | `KCMD_RING_SIZE` | RW | configured control ring size mirror |
| `0x417c` | `KCMD_LAST_QID` | RW | last processed queue id/opcode mirror |
| `0x4180` | `CYCLE_COUNT` | RO | free-running MCU clock cycle counter (quantum accounting) |
| `0x4184` | `DOORBELL_PENDING` | RO | pending host doorbell mask (queues `0..7`, bit8 malformed) |
| `0x4188` | `DOORBELL_SEL` | RW | doorbell info selector `0..8` |
| `0x418c` | `DOORBELL_INFO` | RO | `[7:0]` owner, `[9:8]` engine, `[10]` malformed |
| `0x4190` | `DOORBELL_ACK` | W1P | clear selected pending bitmask |
| `0x4194` | `A2B_SCHED_QUANTUM` | RW | configured quantum cycles mirror |
| `0x4198` | `A2B_SCHED_SLICES` | RW | time-slice start count mirror |
| `0x419c` | `A2B_SCHED_QUANTUM_EXPIRIES` | RW | quantum expiry count mirror |
| `0x41a0` | `A2B_SCHED_SLICE_CYCLES` | RW | last slice cycle count mirror |
| `0x41a4` | `A2B_SCHED_MAX_SLICE_CYCLES` | RW | worst slice cycle count mirror |
| `0x41a8` | `A2B_SCHED_PREEMPT_DEFERRED` | RW | command-boundary fallback count mirror |
| `0x41ac` | `A2B_DOORBELL_ACCEPTED` | RW | accepted host doorbells mirror |
| `0x41b0` | `A2B_DOORBELL_INVALID` | RW | invalid host doorbells mirror |
| `0x41b4` | `A2B_DOORBELL_FAULTS` | RW | malformed host doorbell faults mirror |
| `0x41b8` | `A2B_DOORBELL_LAST` | RW | last doorbell result mirror |
| `0x41c0..0x41e0` | `PKT_JOBS`/`PKT_BUILT`/`PKT_DWORDS`/`PKT_LAST`/`PKT_TAIL`/`PKT_HEAD`/`PKT_BASE`/`PKT_BYTES`/`PKT_FENCE` | RW | A2c firmware packet-producer evidence mirrors (`A2C_PKT_*`) |
| `0x41e4..0x4210` | `BOOT_SLOT0` block (flags, version, length, addr, hash0..7) | RW | persistent slot A metadata (see §3.1e) |
| `0x4214..0x4240` | `BOOT_SLOT1` block (flags, version, length, addr, hash0..7) | RW | persistent slot B metadata |
| `0x4244..0x4264` | `BOOT_ROLLBACK_CTR`/`ROLLBACK_COUNT`/`UPDATE_ACCEPTED`/`UPDATE_REJECTED`/`DOWNGRADE_REJECTED`/`LAST_STATUS`/`LAST_VERSION`/`LAST_FAULT`/`BOOT_COUNT` | RW | A2c boot/update counters and precise status/fault evidence |
| `0x4268` | `PERSIST_CTL` | W1P | bit0 wipe persisted slots/global state and increment wipe count (firmware wipe command path) |
| `0x426c`/`0x4270` | `PERSIST_GSTATE`/`PERSIST_QUANTUM` | RW | MCU-surviving global scheduler enabled bit / quantum cycles |
| `0x4274`/`0x4278` | `PERSIST_STATUS`/`PERSIST_WIPE_COUNT` | RO | valid slot mask `[7:0]` / explicit wipe count |
| `0x4280..0x43bf` | `PERSIST_SLOT0..7` (10 words each, stride `0x28`) | RW | MCU-surviving persistent queue slots keyed by queue id: base_lo, base_hi, size, tail, fence_lo, fence_hi, satp_lo, satp_hi, meta, aux |
| `0x43c0..0x43e8` | `CQ_BASE_LO`/`BASE_HI`/`SIZE`/`ENTRY_SIZE`/`TAIL`/`COUNT`/`SEQ`/`FAULTS`/`STATUS`/`LAST_FAULT`/`LAST_RECORD` | RW | A2d completion-ring configuration/evidence mirrors (`A2D_CQ_*`) |
| `0x43ec..0x43f4` | `PERSIST_RESTORED`/`RESTORE_FAULTS`/`LAST_FAULT` | RW | A2d boot-restore evidence mirrors (`A2D_PERSIST_*`) |

The `CP_CTX_SEL` default is 0, so firmware that never writes it keeps the
pre-G7 single-ring view: all `CP_RING_*`/`CP_FENCE_*`/`CP_STATUS`/`CP_FAULT`
registers then address context 0 exactly as before. `CP_STATUS` bit0 is the
global "any context busy" flag (used by the firmware's command-boundary
preemption wait), while bits1..3 describe the selected context. The
`CP_CTX_PT_*` rows program the selected context's GPU page table; the CP
applies it to the CU MMUs at the next schedule and the legacy global `MMU_*`
window is only used when no ring context requests translation (see
[`cp-abi.md` §9.5](cp-abi.md#95-context-scheduler-isolation-and-preemption)).
The legacy bring-up context commands do not program them; the A2 queue
descriptor (`SCHED_CONFIG` words 10..12) carries the same `satp`/translation
enable/VMID record and the scheduler programs it into the selected CP context
before enabling a queue.

### 3.4 Device IOMMU (G4.5)

The aperture data path goes through a per-PASID device IOMMU
(`DeviceIommu.scala`; the full module/PTE contract is in
[`mmu-integration.md` §7](mmu-integration.md#7-device-iommu-g45-first-increment)).
The firmware owns it: it builds the page tables and the PASID table in system
memory, loads the table, enables translation and runs a directed self-test.
The MMIO registers are at `0x40a4..0x40d4` in the MCU window:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x40a4` | `IOMMU_CTL` | RW | bit0: global enable (0 = bypass, `PA = IOVA`); bit1: shared-MMU mode when built (`AURORA_MCU_SHARED_MMU=1`); other bits reserved and fault code 10 |
| `0x40a8` | `IOMMU_PASID` | RW | bits[2:0]: PASID used by the aperture (also shared ASID); bits[10:3]: explicit 8-bit VMID for shared mode; bits[31:11] reserved/fault 10 |
| `0x40ac`/`0x40b0` | `IOMMU_TABLE_BASE_LO/HI` | RW | PASID-table physical base (64-byte aligned) |
| `0x40b4` | `IOMMU_TABLE_SIZE` | RW | number of valid table entries (0..8) |
| `0x40b8` | `IOMMU_TABLE_LOAD` | W1P | load the table's 64-byte line; pulses a flush-all (shared flush-all in shared mode) |
| `0x40bc` | `IOMMU_FLUSH` | W1P | flush every PASID's IOTLB/page-walk entries (shared flush-all in shared mode) |
| `0x40c0` | `IOMMU_FLUSH_PASID` | W1P | flush the current `IOMMU_PASID`'s non-global entries (shared flush-by-ASID in shared mode) |
| `0x40c4` | `IOMMU_STATUS` | RO | bit0 enable, bit1 table loaded, bit2 fault valid, bit3 fault was a write, `[7:4]` table size, `[15:8]` fault code, `[18:16]` fault PASID, bit19 shared-mode build capability, bit20 shared mode selected |
| `0x40c8`/`0x40cc` | `IOMMU_FAULT_ADDR_LO/HI` | RO | exact faulting IOVA (40 bits) |
| `0x40d0` | `IOMMU_FAULT_CLEAR` | W1P | clear the sticky fault `VALID` (including code 10 control faults) |
| `0x40d4` | `IOMMU_TEST_RESULT` | RW | firmware self-test bitmap (`0xff` = all stages pass) |

The aperture is single-outstanding, so one PASID is in flight at a time; the
firmware changes `IOMMU_PASID` only while quiescent. A fault is contained: the
faulting aperture read returns `0xffff_ffff`, a faulting write is dropped, and
the fault record keeps the code, exact IOVA, PASID and access type. The CP and
its ring/descriptor fetches are **not** translated by this block; they have
their own per-context CP-VM / shared hierarchy path. The top-level bounded
two-stage slice (`TS_MMU_*`, `0x1d80..0x1def`) covers only the per-engine
graphics memory translator (`GfxMemTranslator`), not this MCU aperture. The
opt-in `G4.4` invalidation protocol (`AURORA_TLB_INV=1`, `DTLB_*` at
`0x2100..0x215f`) also reaches this device IOMMU: `DeviceIommu` exposes a
one-cycle `flushAck` after a flush/flushPasid/table-load flush is applied, and
`GpuMcuIO` adds external `iommuInvAll`/`iommuInvPasid`/`iommuInvPasidVal`
inputs plus `iommuInvAck`; protocol completion waits for that device-MMU ack.

**G4.4.4b opt-in shared-MMU unification.** The opt-in
`AURORA_MCU_SHARED_MMU=1` profile (`AuroraConfig.mcuSharedMmu`, requiring
`sharedMmu=true`; no new MMIO window) lets firmware write `IOMMU_CTL` bit1 to
route aperture translation through the shared GPU MMU/TLB/PWC service while
keeping the legacy private `DeviceIommu` path as the reset/default selection.
Requests carry ASID=PASID, the VMID from `IOMMU_PASID[10:3]`, MCU
`CONTEXT_ID[7:0]`, engine=3, and preserve the device permission policy
(`user=0`, `SUM=1`, `MXR=1`); the shared service checks R/W/X and A/D and
matches only entries with the same ASID+VMID (or global leaves), so MCU and
CP/CU/graphics entries share on identical tags. Table load, `IOMMU_FLUSH`,
`IOMMU_FLUSH_PASID` and entering shared mode pulse the shared flush-all or
flush-by-ASID controller, and host/CP/CU/graphics shared shootdowns invalidate
MCU entries in the same hierarchy. Shared faults are recorded in
`SH_MMU_LAST_FAULT_*` with engine=3/context/ASID/VMID/access/address/code and
counted in `SH_MMU_FAULT_MCU` (`0x18e8`); the MCU retains its exact-IOVA
sticky record and returns `0xffff_ffff` on faulting reads.

Unsupported combinations reject loudly: reserved `IOMMU_CTL`/`IOMMU_PASID`
bits or selecting shared mode in a build without `mcuSharedMmu` latch fault
code 10 and leave state unchanged; a shared-mode 40-bit aperture IOVA sum
carrying out of bit 39 latches code 11 instead of wrapping; a bit-39-set IOVA
faults non-canonical code 1; missing/invalid/not-loaded PASID context faults
code 9. The 40-bit aperture/39-bit Sv39 container is still the limit (no
48-bit VA); there is no ATS/PRI, scanout translation or nested two-stage on
the MCU. The firmware image and boot self-test are unchanged: they exercise
the legacy private path; the opt-in full-RTL differential
`tests/mcu/run_mcuio.py` and independent model
`tests/test_mcu_shared_mmu_model.py` cover the unified path without a firmware
change. Exact commands/results are in `docs/06-verification.md`.

## 4. Firmware ABI (mailbox)

The mailbox is single-outstanding: the host writes `MBOX_IN`, then writes
`MBOX_IN_CTL = 1 | (opcode << 8)`, and polls `MBOX_OUT_CTL` until bit0 is set.
The reply is `MBOX_OUT`, with status `[15:8]` and the error bit at bit1. The
host releases the reply by writing 1 to `MBOX_OUT_CTL`.

The firmware consumes the command (`MBOX_IN_ACK = 1`) **before** executing it
and only produces the reply afterwards. `MBOX_IN_ACK` is a write-one-to-clear
of the same valid bit the host sets, so acknowledging after `respond()` would
race with the host posting its next command after seeing the reply: the late
ack clears the new command and both sides wait forever. Keeping the host
single-outstanding and acking first makes the handshake safe (verified by the
back-to-back mailbox commands in `--mcu-test`).

| Opcode | Command | Argument | Reply |
|---|---|---|---|
| `0x01` | `PING` | arbitrary | argument (echo) |
| `0x02` | `HEARTBEAT` | 0 | firmware heartbeat |
| `0x03` | `GPU_STATUS` | 0 | legacy `STATUS` (busy/done/fault) |
| `0x04` | `MEM_READ` | system byte address | 32-bit word read through the aperture |
| `0x10` | `CTX_CONFIG` | GPU address of a 7-word descriptor | 0, or error status |
| `0x11` | `DOORBELL` | new ring tail (16-byte aligned) | programmed tail |
| `0x12` | `FENCE_WAIT` | fence sequence | completed sequence, or `0xffff_ffff` on timeout |
| `0x13` | `CP_STATUS` | 0 | CP status `[7:0]`, fault `[15:8]`, head `[31:16]` |
| `0x14` | `CP_HEAD` | 0 | CP ring head |
| `0x15` | `PREEMPT` | target context | new context id, or `0xffff_fffe` if the CP never goes idle |
| `0x16` | `CTX_SWITCH` | target context | new context id |
| `0x17` | `LAUNCH` | address of a 5-word launch spec | fence sequence, or `0xffff_ffff` on timeout/fault |
| `0x18` | `IRQ_MODE` | bit0: 1 = handle the mailbox in IRQ, 0 = poll | new mode |
| `0x19` | `IRQ_STATS` | 0 | IRQ handler entry count |
| `0x1a` | `IOMMU_REG` | MCU IOMMU MMIO offset (`0xa4..0xd4`) | the 32-bit IOMMU register, or `0xffff_ffff`/error for an out-of-range offset |
| `0x1b` | `IOMMU_CLEAR` | 0 | 0, after clearing the sticky IOMMU fault record |
| `0x1c` | `IRQ_HOLD` | bounded loop count (`& 0xffff`, 0 -> 1) | argument, after servicing nested sources at safe points |
| `0x1d` | `BOOT_INFO` | 0 | `[7:0]` active slot version, `[15:8]` last update/boot status, `[31:16]` staged/active length |
| `0x1e` | `UPDATE_CHECK` | GPU address of a 16-word extended image header (64 bytes) | status word: active version, verified/staged status, staged length; status 1 on rejection |
| `0x40` | `SCHED_CONFIG` | GPU address of a 16-word queue descriptor | 0, or validation error code with status 1 |
| `0x41` | `SCHED_DOORBELL` | queue id `0..7` | queue id on success; marks a configured queue ready and increments submits |
| `0x42` | `SCHED_PREEMPT` | queue id of the running queue | queue id; requests CP workgroup-boundary preemption |
| `0x43` | `SCHED_QUERY` | `field<<8 \| queue_id` | field 0 packed status, 1 last fence ack low, 2 last IRQ/state/fault, 3 preempt status+saved WG+cycles low, 4 preempt cycles |
| `0x44` | `SCHED_RESET` | queue id | 0; aborts/resets that queue's CP context, clears its fault and frees the context |
| `0x45` | `SCHED_MODE` | bit0 enable scheduler, bit1 clear counters/order | new enable bit |
| `0x46` | `SCHED_STATUS` | 0 | packed scheduler state (`MCU_SCHED_STATE` format) |
| `0x47` | `SCHED_RESUME` | queue id of a paused queue | queue id; clears CP preemption and makes the queue ready to resume its saved cursor |
| `0x48` | `SCHED_QUANTUM` | quantum in MCU clock cycles (`0` disables time-slicing) | written quantum value; published at `A2B_SCHED_QUANTUM` |
| `0x49` | `PKT_JOB` | GPU address of a 31-word packet job spec (§4.12) | `(packets_built << 8) \| queue_id` on success, or `MCU_PKT_ERR_*` with status 1 |
| `0x4a` | `SCHED_PERSIST` | bit0: wipe persisted slots/global state and clear the RAM queue table; other values return 0 | 0 |
| `0x4b` | `CQ_CONFIG` | GPU address of a 4-word completion-ring config descriptor (§4.14) | 0, or `MCU_CQ_ERR_*` with status 1 |
| `0x50` | `PWR_CTL` | new `PWR_CTL` value | written value (firmware-visible idle policy control) |
| `0x51` | `PWR_STATUS` | 0 | `[15:0]` PWR_CTL, `[16]` idle state, `[17]` IRQ mailbox mode |
| `0x52` | `PWR_IRQ_MODE` | bit0 | new mailbox IRQ/poll mode (alias of `IRQ_MODE`) |
| `0x60` | `SVC_BOOT_INFO` | 0 | boot/version/update word (alias of `BOOT_INFO`) |
| `0x61` | `SVC_UPDATE_CHECK` | GPU address of a 16-word extended image header | update validation verdict (alias of `UPDATE_CHECK`) |
| `0x62` | `SVC_BOOT_ROLLBACK` | 0 | explicit rollback to the valid known-good alternate slot; reply boot-info word, status 1 with `NO_ROLLBACK_SLOT` if none |
| `0x80` | `SVC_CLAIM` | `(service << 24) \| (owner << 16)`, low 16 reserved zero | 0 on claim; status 1 with `MCU_SVC_ERR_ARG`/`LOCKED` on bad service/owner/reserved or already locked |
| `0x81` | `SVC_AUTH` | `(service << 24) \| (owner << 16)`, low 16 reserved zero | 0 after a one-shot authorization grant; status 1 with `ARG`/`OPEN`/`OWNER` |
| `0x82` | `SVC_RELEASE` | `(service << 24) \| (owner << 16)`, low 16 reserved zero | 0 on unlock; status 1 with `ARG`/`OPEN`/`OWNER`; unauthenticated service behavior returns to open default |
| `0x83` | `SVC_QUERY` | `(service << 24) \| (field << 16)`, low 16 reserved zero, field 0..8 | selected isolated service evidence word (state/counters/last accept/reject/fault/domain/auth), status 1 `ARG` on bad selector |
| `0x84` | `SVC_CLEAR` | `(service << 24) \| (owner << 16)`, low 16 reserved zero | 0 after clearing that service's fault latch/counters/last evidence while preserving its lock/owner/auth state; locked owner must match |
| `0x70` | `KCMD_RING_CTL` | GPU address of a 4-word control-ring descriptor (base_lo/base_hi/size/tail) | 0, or `KCMD_ERR_RING`/`KCMD_ERR_ADDR` with status 1 |
| `0x71` | `KCMD_DOORBELL` | new control ring producer tail (16-byte aligned, within head+size) | committed tail, or `KCMD_ERR_RING` with status 1 |
| `0x72` | `KCMD_CLEAR_FAULT` | 0 | 0; clears the latched control-record fault so the repaired head record is retried |
| `0x73` | `KCMD_QUERY` | field selector 0..7 | packed state / head / tail / doorbells / cmds / faults / last-fault / fault offset |

The A2 service split gives scheduling (`0x40..0x4b`), power/idle + mailbox
IRQ (`0x50..0x52`) and boot/update (`0x60..0x62`) disjoint opcode spaces. The
legacy opcodes `0x10..0x1e` remain valid aliases and are still used by
existing tests/firmware. These are firmware service boundaries on one MCU,
not separate processors or hardware protection domains; boot/update is a
functional SHA-256 integrity gate and A/B metadata model, not a hardware root
of trust or secure-boot implementation (§4.7).

### 4.1 Context descriptor

`CTX_CONFIG` reads 7 words from GPU/system memory (little-endian, 4 bytes each):

| Word | Field |
|---|---|
| 0 | ring base `[31:0]` |
| 1 | ring size in bytes |
| 2 | initial tail (doorbell) |
| 3 | fence sequence `[31:0]` |
| 4 | context id (`& 3`) |
| 5 | ring base `[39:32]` |
| 6 | fence sequence `[63:32]` |

`program_cp()` first selects the descriptor's hardware context with
`CP_CTX_SEL`, disables that context, clears its stale fault, updates ring
base/size/tail/fence sequence and IRQ mask, then re-enables it when the
descriptor has a non-zero ring size. A context with no ring (size 0) is left
disabled. Context descriptors in firmware SRAM are the authoritative copy;
the selected context's shadow is saved back into the old context on every
switch. Because the CP holds the head/fence/fault state per hardware context,
a switch preserves the ring even if firmware's software copy is stale. The host must set
`MCU_CTL.cp_owner` (bit3) before the MCU's CP shadow is used by `AuroraTop`;
otherwise the host CP registers remain authoritative.

### 4.2 Scheduling / context state

The firmware keeps four context descriptors in its private SRAM
(`struct gpu_ctx`: id, base, size, tail, fence sequence, plus current id and
switch count). `CTX_CONFIG` sets `CP_CTX_SEL` and programs that hardware
context; `DOORBELL`, `CP_HEAD`, `CP_STATUS` and `FENCE_WAIT` address the
current context's shadow. `PREEMPT` waits for the CP to become globally idle
(command-boundary preemption), saves the selected shadow into the old context,
programs the target context, increments `CONTEXT_SWITCHES`, and reports the
new context id. The host can also request the same operation through
`MCU_PREEMPT`; the firmware polls that bit in its scheduler loop and
acknowledges through `PREEMPT_ACK`.

Two hardware contexts can be enabled and rung at the same time. The CP
scheduler then interleaves their commands (priority then round-robin) and
each context's head/fence advances independently; `CP_STATUS` bit0 stays high
while either is executing, which is exactly the boundary the firmware waits
for before a preemption.

### 4.3 Firmware-driven launch

`MCU_CMD_LAUNCH` turns the firmware into the submission path, not just a CP
register proxy. The host supplies only a 5-word launch spec in GPU memory
(`arg` is its byte address):

| Word | Field |
|---|---|
| 0 | kernel code address |
| 1 | constant-bank base |
| 2 | workgroups (x) |
| 3 | threads per workgroup (x) |
| 4 | fence sequence (0 is coerced to 1) |

The firmware reads the spec through the aperture, checks the ring geometry and
grid/block limits, writes a 16-byte `DISPATCH` header and the 64-byte
descriptor into GPU memory through the aperture, programs the current context
ring (base/size/tail/fence), rings the doorbell and waits for the command's
fence plus CP idle. The `DISPATCH` header sets `flags.bit0` so the CP publishes
the fence when the command retires (DISPATCH does not enter the standalone
FENCE state). The reply is the completed sequence, or `0xffff_ffff` on
timeout/fault. This path is covered by the real `vecadd` kernel in
`--mcu-test`; the test checks all 32 output words, the ring head and the fence.

### 4.4 Interrupt-driven mailbox

The default scheduler loop polls the mailbox. `IRQ_MODE 1` switches the
mailbox to the interrupt path:

1. the host sets `MCU_IRQ_MASK.bit0` (host window) so a posted command raises
   the MCU IRQ;
2. the firmware executes `maskirq x0` to unmask the PicoRV32 IRQ input and
   stops polling;
3. `start.S` enters at `PROGADDR_IRQ` (`0x10`), saves the caller-saved
   registers, calls `irq_handler()` and executes `retirq`. The handler ACKs the
   command before dispatching it, exactly like the polled path.

`IRQ_MODE 0` returns to polling; the host should also clear `MCU_IRQ_MASK.bit0`.
`IRQ_STATS` returns the handler entry count, which the test uses to prove the
command was serviced by the interrupt path rather than the poll loop.

**G7.4 nested/re-entrant handling.** `MCU_IRQ_MASK` now also gates the CP
fence/fault IRQ on bit3 (core IRQ line bit1), the fatal trap latch on bit4
(line bit2) and host preemption on bit5 (line bit3). `start.S` saves q0..q3
(return PC and EOI mask) in addition to the caller-saved GPRs and restores
them before `retirq`, so a second entry cannot corrupt the outer return state.
PicoRV32 serialises hardware entries while `irq_active` is set, so:

- a *fence* IRQ that arrives during a long command (LAUNCH/FENCE_WAIT) is
  dispatched at a safe point inside that command by `irq_service_nested()` at
  depth 2, recorded in `IRQ_NEST_MAX`/`IRQ_NESTED_TOTAL`, and the command keeps
  waiting on the same fence;
- a *mailbox* command that arrives during an active handler is counted in
  `IRQ_PENDING_NEST` and left latched; the core takes a second entry
  immediately after `retirq` (tail-chaining) and services it then. The
  in-flight command uses an argument snapshot taken before `MBOX_IN_ACK`, so
  the late command cannot corrupt it;
- an event seen by both the inner and outer handler is acknowledged exactly
  once; `IRQ_LOST` stays 0.

This is bounded cooperative nesting, not mid-command CU preemption: nested
dispatch only happens at the command's wait safe points, and the handler does
not interrupt arbitrary ring/descriptor updates.

### 4.5 Device-IOMMU boot self-test

Before setting `fw_ready`, the firmware builds and enables the device IOMMU
and stores a one-bit-per-stage result in `IOMMU_TEST_RESULT`; the host reads
it with `IOMMU_REG(0xd4)` and expects `0xff`. The stages are:

| Bit | Stage |
|---|---|
| 0 | identity aperture write/read (2 MiB identity leaf) |
| 1 | remapped 4 KiB read (IOVA `0x4000_0000` → PA `0x2_0000`) |
| 2 | remapped write observed at PA `0x2_0004` under identity |
| 3 | read-only leaf write faults with code 3 and the exact IOVA |
| 4 | invalid level-0 PTE read returns `0xffff_ffff` and faults with code 2 |
| 5 | PASID 1 maps the same IOVA to PA `0x2_2000` (isolation) |
| 6 | PASID 7 (not in the table) faults with code 9 |
| 7 | after repointing the read-only leaf and flushing PASID 0, the write succeeds (shootdown observed) |

The page tables live in the low 2 MiB, which the PASID roots identity-map, so
the rest of the firmware and every existing MCU host stage keep using their
original addresses; the only behavioural change is that the aperture now
translates them. The testbench preloads the remapped pages with sentinels
(`0x1091_0000`, `0x1091_1000`, `0x1091_2000`); the self-test restores the
read-only leaf and leaves PASID 0 selected, translation enabled and the fault
record clear.

### 4.6 G7.4 idle and functional clock gating

Idle policy is host-controlled through `MCU_EXT_IDLE_CTL`/`PWR_CTL` (bit0
enable, `[15:8]` quiet threshold). When enabled and the scheduler has no
mailbox command, host preemption, CP IRQ or busy CP context for the threshold
number of poll iterations, firmware writes `PWR_STATE=1`. One MCU-level state
is used; the context-activity input is the per-CP-ring busy mask
(`MCU_EXT_CP_BUSY_MASK`). Per-context power domains are explicitly deferred.

The RTL models gating functionally rather than stopping the PicoRV32 clock:
while `PWR_STATE.bit0` is set it counts `IDLE_CYCLES`, and on the first wake
event (mailbox command, including `DOORBELL`, host preemption, or any CP IRQ)
it starts measuring cycles until firmware writes `PWR_STATE=0`. That cycle
count is `WAKE_LAT_LAST`/`WAKE_LAT_MAX`; `IDLE_COUNT`/`WAKE_COUNT` count
entries and event-driven exits. No power or energy numbers are fabricated.
Default policy is disabled, preserving the always-on heartbeat behaviour for
older hosts; `--mcu-test` enables it explicitly.

### 4.7 G7.4 safe-boot / update handshake, extended verified boot/update + rollback (A2c)

The original G7.4 handshake validated an 8-word header (magic `0x4750_5546`
"GPUF", version, length `1..16384`, entry and an additive checksum of the
first four words) and latched the verdict/version/length in `BOOT_INFO`
(`0x40fc`/`MCU_EXT_BOOT_INFO`). **A2c extends this into a real integrity gate
and A/B rollback model** while keeping the same mailbox opcodes (`0x1e`,
`0x1d`, service aliases `0x60..0x62`) and `BOOT_INFO` field layout:

- **Extended header (16 words = 64 bytes at the header GPU address).** Words
  0..4 are unchanged (`magic`, `version`, `length`, `entry`, additive
  `checksum`). Words 5..7 are reserved and must be zero (`BAD_HDR` otherwise).
  Words 8..15 are the **SHA-256** digest of the payload at `header + 64`,
  `length` bytes, each word the standard SHA-256 32-bit digest word
  (big-endian byte significance, i.e. `int.from_bytes(digest[4i:4i+4], "big")`).
  The payload length must be 4-byte aligned and `<= 16384`; firmware computes
  SHA-256 in its own code over the aperture payload bytes and compares all
  eight digest words (plus the legacy magic/length/checksum checks). Because
  the boot IOMMU self-test leaves the aperture identity-mapped for the low
  2 MiB, update headers/payloads (and A2c packet rings/descriptors) must live
  in that low address window. This is a
  real cryptographic-strength hash gate, not a checksum-only path.
- **Persistent slot metadata (modeled in RTL registers that survive
  `MCU_CTL.reset`/firmware reboot).** Two slots A/B each hold flags
  (`valid`, `active`, `pending`, `boot_ok`), a 32-bit version, length, payload
  GPU address and the 8-word SHA-256 digest; see §3.1e for the host/MCU
  layout. Reset factory state is slot A `valid|active|boot_ok`, version
  `0x74`; slot B invalid. A monotonic **anti-rollback floor**
  (`BOOT_ROLLBACK_CTR`, initially `0x74`) is the minimum accepted update
  version and never decreases.
- **Update check (`UPDATE_CHECK` / `SVC_UPDATE_CHECK`).** Validation order:
  magic (`BAD_MAGIC=1`), length/alignment (`BAD_LENGTH=2`), reserved header
  words (`BAD_HDR=8`), legacy additive checksum (`BAD_CHECKSUM=3`),
  `version > rollback_floor` (`BAD_VERSION=5`; increments
  `DOWNGRADE_REJECTED`, checked before hashing so rejected downgrades need no
  hash work), then SHA-256 payload digest (`BAD_HASH=4`). A valid update is
  staged into the inactive slot with flags `valid|pending`, version/length/
  address/digest, leaving the active slot and `BOOT_INFO` version unchanged
  until reboot; `BOOT_INFO` reports status 0 and the staged length. On any
  rejection the persistent slot metadata is unchanged, precise status/version/
  fault-slot/source evidence is latched in the A2C window, and status 1 is
  returned. Repeated staging is allowed; the inactive slot is overwritten.
- **Boot verification and apply.** On every firmware entry `boot_start()`
  increments `BOOT_COUNT` and, if a slot is pending, re-computes SHA-256 over
  the stored payload address/length and re-checks the digest and version
  floor (the payload is not trusted just because update-check accepted it).
  On success the pending slot becomes active/boot_ok, the other slot keeps
  valid/boot_ok without active, `BOOT_ROLLBACK_CTR` is raised to the new
  version, and `BOOT_INFO` reports the new active version with status 0. On
  failure the pending slot is invalidated (flags cleared), the previous
  active slot remains in control, `BOOT_ROLLBACK_COUNT` increments, the
  last status is the precise failure (`BAD_HASH` / `BAD_LENGTH` /
  `BAD_VERSION`), and `A2C_BOOT_LAST_FAULT` records code/slot/source.
- **Explicit rollback (`SVC_BOOT_ROLLBACK`, `0x62`).** Switches active back
  to the alternate slot only if it is `valid|boot_ok`; clears the left slot's
  active+boot_ok bits (it stays valid), increments `BOOT_ROLLBACK_COUNT`, sets
  status `ROLLED_BACK=6`, and leaves the rollback floor unchanged (so the
  rolled-back-to old version cannot be re-staged as an update). With no valid
  known-good alternate slot it rejects with `NO_ROLLBACK_SLOT=7`, status 1.
- **G7.5b bounded live-update / power-fail atomicity protocol.** The same
  `SEC` service space adds five bounded opcodes (no new MMIO window and no new
  MCU register): `SVC_UPDATE_PREPARE` (`0x63`, header GPU address) validates
  the 16-word header (magic/length/reserved/checksum/version floor), stages
  version/length/payload-address/SHA-256 digest into the inactive slot and
  commits phase `1` (`valid|prepared`); `SVC_UPDATE_PAYLOAD` (`0x64`) records
  phase `2` (`valid|payload`) after the payload is staged; `SVC_UPDATE_VERIFY`
  (`0x65`) re-checks metadata/floor/SHA-256 and records phase `3`
  (`valid|verified`); `SVC_UPDATE_COMMIT` (`0x66`) re-checks metadata/floor/
  SHA-256 and persists the single-word atomic commit marker
  `valid|pending|verified|committed` (bit7); `SVC_UPDATE_ACTIVATE` (`0x67`)
  verifies a committed slot and completes floor persistence + activation
  without reboot. A committed slot is also completed by the next boot.
  Candidate metadata is written before the phase word so a prepared image is
  never partially visible, and the commit marker is one store (the journal/
  slot-switch point). Boot recovery is deterministic at the defined
  interruption points: prepared-header loss discards the candidate with
  `INCOMPLETE=9`; payload-stage loss discards with `UNVERIFIED=10`;
  verified-but-uncommitted loss discards with `UNCOMMITTED=11`; committed
  slot-switch loss completes verification, floor persistence and activation
  with `RECOVERED=12`; out-of-order protocol steps reject with `NOT_READY=13`.
  Discarded uncommitted candidates never change the active slot or rollback
  floor; committed activation persists the floor before finalising the active
  flags and is idempotent if interrupted inside the switch (the `committed`
  bit remains as the recovery journal until the old active bit is cleared).
  Tampering at verify/commit/activate/boot rejects with `BAD_HASH=4`,
  downgrades reject with `BAD_VERSION=5` + `DOWNGRADE_REJECTED`, and all
  rejections latch precise `A2C_BOOT_LAST_STATUS/VERSION/FAULT` and isolated
  `G74_SEC_*` accept/reject/fault evidence (the front-end maps handler status
  codes for the whole `0x60..0x6f` SEC range). The legacy `UPDATE_CHECK`
  (`0x61`/`0x1e`), pending-slot boot apply, explicit rollback (`0x62`) and
  exact slot flags (`pending=0x05`, `active/ok=0x0b`, inactive ok `0x09`)
  remain unchanged.
- **Honest limits.** This models slot metadata and persistent state in RTL
  registers that survive MCU reset, and re-hashes a payload still present in
  GPU memory; it is **not** a hardware root of trust, signed firmware chain,
  one-way OTP/fuse anti-rollback, flash/NVM slot store, real chip-power-loss
  flash/DMA engine, or live SRAM overwrite. G7.5b's atomicity is a bounded
  functional journal protocol at defined interruption points between steps
  (simulated by MCU reset/reload with persistent model registers), not
  hardware transactional flash, a flash controller, or a signed secure-boot
  chain; the host still loads firmware and update payloads through ordinary
  memory. The SHA-256 algorithm and firmware itself are
  host-loaded through the existing RAM window, so an attacker with host RAM
  access is outside the threat model. The original 8-word header and its
  tests were extended to the 16-word header; an 8-word header with zero or
  missing digest words is rejected as `BAD_HASH` (verification strength is not
  silently reduced).

### 4.8 A2 hardware queue descriptor table and scheduler

The firmware keeps an eight-slot `struct hw_queue` table in its private SRAM.
`SCHED_CONFIG` reads a 16-word descriptor from GPU memory through the aperture
and validates it before touching the slot; a malformed descriptor returns
status 1 with a nonzero error code and leaves the table unchanged.

| Word | Field |
|---|---|
| 0/1 | ring base `[31:0]` / `[39:32]` (64-byte aligned) |
| 2 | ring size in bytes (power of two, `64..0x1000000`) |
| 3 | producer tail / doorbell offset (16-byte aligned legacy, 4-byte packet; `<= size`) |
| 4/5 | fence sequence `[31:0]` / `[63:32]` |
| 6 | queue id (`0..7`) |
| 7 | scheduler priority (`0..3`, 3 highest) |
| 8 | flags: bit0 packet-stream framing, bit1 page-table translation enable |
| 9 | owner/process tag `[7:0]` (software metadata) |
| 10/11 | per-context `satp[31:0]` / `satp[63:32]` (root PPN, MODE/ASID) |
| 12 | per-context VMID tag `[7:0]` |
| 13 | queue-engine class `[1:0]` (A1c: 0 shared/legacy, 1 graphics, 2 compute; 3 rejected with `QERR_ENGINE=10`) |

Queue states are `EMPTY 0`, `CONFIGURED 1`, `READY 2`, `RUNNING 3`,
`PAUSED 4`, `DONE 5` and `FAULT 6`. `SCHED_CONFIG` stores the descriptor in
`CONFIGURED`; `SCHED_DOORBELL` arms it to `READY` and increments submits.
A1c validation adds `QERR_ENGINE=10` for an invalid engine class and
`QERR_VM=11` for translation enabled with a `satp` MODE other than Sv39 (8);
the engine/enable fields are mirrored in `SCHED_QUERY` field 0 at status bits
`[30:29]` (engine) and bit 31 (enabled). The firmware tracks a per-queue
`enabled` flag (config/reset set it to 1; the kernel control ring can clear or
set it) and only dispatches enabled READY queues.

When `SCHED_MODE.enable` is set, the scheduler loop:

1. polls the active queue's CP context for fault, workgroup-boundary pause,
   and completion (`head == tail`, CP idle, and fence ack >= descriptor
   fence). A fault records the CP fault code and marks only that queue
   `FAULT`; completion marks `DONE` and records the fence/IRQ evidence;
2. on a pause, stores the CP saved next-workgroup cursor, preempt status and
   drain cycles, marks the queue `PAUSED`, keeps its CP context reserved and
   increments preemptions;
3. for each engine class that has no `RUNNING` queue, picks the highest-
   priority enabled `READY` queue of that class (ties round-robin from the
   last dispatched queue), allocates a free CP context, resets/programs it
   from the descriptor (`base/size/tail/fence`, priority, IRQ mask, packet
   mode, engine class, page-table record) and enables it. A resumed queue
   keeps its CP context and clears the CP preempt request without resetting
   head/fence/page-table state. One shared/legacy-class queue and one graphics
   plus one compute queue can therefore be active on distinct CP contexts in
   the same scheduler pass (up to four CP contexts); the CP still serializes
   actual command execution on its shared datapath with fair per-class
   alternation, so this is independent pending/head/fence progress rather than
   overlapping execution. `sched_tick` monitors every `RUNNING` queue each
   pass and dispatches newly runnable queues without waiting for an unrelated
   class to finish.

`SCHED_PREEMPT(q)` sets the selected CP context's `CP_CTX_PREEMPT` bit; for a
compute DISPATCH the CP stops at the next workgroup boundary using the
existing G7.7 save/restore mechanism (head/fence/descriptor/cursor preserved).
`SCHED_RESUME(q)` clears the request and marks the queue `READY` with
`resume_pending`, so the next dispatch re-issues the saved cursor.
`SCHED_RESET(q)` disables/resets only that queue's CP context, clears its
fault/IRQ/preemption state and frees the context; other queues and legacy
contexts are untouched. The scheduler enforces one firmware-dispatched
running queue per engine class (a paused queue may hold another CP context
while another queue runs); strict CP priority is also programmed per context
but firmware selection is the scheduling policy.

**A2b time-slice quantum.** `SCHED_QUANTUM` (`0x48`) configures a nonzero
quantum in MCU clock cycles (`0`, the reset default, disables time-slicing
and preserves the strict-priority A2/A1c behavior). The firmware scheduler
uses `CYCLE_COUNT` (`0x4180`) to measure the current slice. Policy: priority
is strict within an engine class; a higher-priority READY queue causes the
running queue to request preemption at the next safe point immediately when a
quantum is configured, and among equal-priority READY queues the runner-up is
chosen round-robin after the running queue's quantum expires. A queue is only
preempted for an equal-priority peer when one exists; with no same-class peer
the slice window restarts so a later arrival still receives a full quantum.
On a quantum/priority preemption the firmware sets the selected CP context's
`CP_CTX_PREEMPT` bit. For a compute DISPATCH the CP pauses at the next
workgroup boundary (bounded by one workgroup drain, recorded in
`MCU_SCHED_PREEMPT_CYCLES`); for DRAW and other commands without a mid-command
boundary the current command finishes and the CP reports deferred/unsupported
preemption, which the firmware treats as a command-boundary pause
(`A2B_SCHED_PREEMPT_DEFERRED`) with the next ring head preserved. An
auto-requeued time-slice pause keeps the queue's CP context/saved cursor,
returns it to `READY` with `resume_pending`, and the scheduler dispatches the
peer; resuming clears `CP_CTX_PREEMPT` and re-issues the saved cursor (or the
next command for a command-boundary pause). This is bounded workgroup-boundary
(or command-boundary fallback) time-slicing, not mid-workgroup / mid-DRAW
preemption and not simultaneous execution: each engine class still has one
firmware-running queue and the shared execution datapath still serializes
commands. Since paused queues retain their CP contexts (four total), at most
four suspended compute queues can hold saved cursors at once; additional
READY queues wait for a context to be freed. `A2B_SCHED_SLICES`,
`A2B_SCHED_QUANTUM_EXPIRIES`, `A2B_SCHED_SLICE_CYCLES`,
`A2B_SCHED_MAX_SLICE_CYCLES` and `A2B_SCHED_PREEMPT_DEFERRED` expose the
evidence; manual `SCHED_PREEMPT`/`SCHED_RESUME` retain the `PAUSED` state and
do not auto-requeue. The kernel command interface ring described in §4.10
uses the same queue table and validation path; it is an additive control
path, not a privilege boundary (the owner token is functional metadata and
all firmware executes on the same MCU).

Legacy `CTX_CONFIG`/`DOORBELL`/`FENCE_WAIT`/`LAUNCH` and the four software
contexts continue to work while the scheduler is disabled (the boot default);
the scheduler owns CP contexts only after `SCHED_MODE` is enabled. The MCU
now programs the CP's per-context framing mode through `CP_CTX_RING_MODE`, so
a scheduler queue descriptor with the packet flag executes a packet-stream
ring built in GPU memory; A2c adds the firmware packet producer (§4.12).

### 4.9 A2/G7.4 service split (functional model)

The mailbox service split is structural in firmware, not a security
boundary: all service spaces run on the same PicoRV32 MCU with the same
privilege and SRAM. Scheduler commands are `0x40..0x4b`, power/idle and
mailbox IRQ commands are `0x50..0x52`, and boot/update commands are
`0x60..0x67` (legacy opcodes remain aliases; `0x63..0x67` are the G7.5b
live-update prepare/payload/verify/commit/activate steps in §4.7). Power/idle service writes the
same functional `PWR_CTL` register the host window uses; the RTL still models
idle/clock gating functionally with counters, not real clock/power-domain
gating. Boot/update service is the A2c SHA-256-verified A/B slot/rollback
model (§4.7): it rejects bad headers/hashes and downgrades with precise
evidence, but there is no signature, hardware root of trust, secure-boot ROM
or live flash update, so no secure-boot strength is claimed.

**G7.4 service-split breadth.** The MCU mailbox front-end wraps the existing
`PM` (`0x50..0x5f`) and `SEC` (`0x60..0x6f`) firmware service spaces in two
independent logical service channels with ownership/access state and isolated
evidence (`G74_*`, §3.1k). Reset state is open (`locked=0`), so existing
opcodes and firmware behavior are byte-for-byte unaffected. Control commands
`SVC_CLAIM/AUTH/RELEASE/QUERY/CLEAR` (`0x80..0x84`) are answered by the
front-end without waking firmware. Once a service is claimed with an 8-bit
owner token, a service-space command is admitted only after a fresh matching
one-shot `SVC_AUTH` grant; the grant is consumed on dispatch. Unauthorized or
front-end-rejected commands synthesize an error reply (status 1, error code
`MCU_SVC_ERR_*`) and never reach the firmware: they cannot change `PWR_CTL`,
boot slot metadata or A2c update counters, and they update only the addressed
service's reject/fault counters and last-reject/fault/argument evidence. An
admitted command still executes in the existing firmware handler, and its
reply outcome updates the same service's accept/reject counters and last
accept/fault evidence (handler failures use the firmware reply status or the
A2c update status code; the SEC front-end maps nonzero `BOOT_INFO` status for
all `0x60..0x6f` SEC opcodes, including G7.5b prepare/payload/verify/commit/
activate errors). The SEC domain word reflects active slot/version,
monotonic rollback floor and last boot/update status; the PM domain word
reflects the functional `PWR_CTL`. `SVC_CLEAR` clears one service's fault
latch/counters/last evidence while preserving lock/owner (requires owner match
when locked); `MCU_CTL.reset` clears both service sessions and evidence, while
A2c persistent slot/floor registers remain unchanged. Honest boundary: this is
a bounded software-enforced ownership/access model on one MCU with one
single-outstanding mailbox and flat host MMIO, not separate processors or
hardware protection domains; owner tokens are not cryptographic credentials,
counters are 8-bit wrapping, and no signature/live flash/power-fail update was
added.

### 4.10 A1c kernel command-interface ring (firmware-owned control queue)

The service mailbox space `0x70..0x73` configures and rings a dedicated
kernel command interface ring in GPU memory. This is a control queue handled
by the firmware main loop (polling, like the rest of the firmware), not an
MMIO register bank and not a hardware protection boundary.

Ring configuration (`KCMD_RING_CTL`, mailbox `0x70`) reads four words from GPU
memory: `base_lo`, `base_hi`, `size` and `tail`. `base_lo` is 64-byte aligned
and non-zero, `base_hi` must be zero (the firmware reads the ring through its
256 MiB aperture), `size` is a power of two in `64..0x1000000` and
`base_lo + size` must stay inside the aperture, and the initial 16-byte-aligned
tail must be `<= size`. Reconfiguring resets the consumer head to zero and
clears the fault latch/evidence but keeps the free-running doorbell/command/
fault counters. `KCMD_DOORBELL` (`0x71`) commits a new 16-byte-aligned tail
with `0 <= tail - head <= size` and increments `KCMD_DOORBELLS`. The firmware
processes up to eight records per main-loop turn whenever the ring is
configured, not faulted and `head != tail`.

Each record is 16 bytes (four little-endian dwords): word0 is
`opcode[15:0] | flags[31:16]` where `flags[7:0]` is the caller owner token and
`flags[15:8]` is reserved zero; word1 is `arg0`; words 2/3 are the low/high
halves of a 64-bit payload.

| Opcode | Name | `arg0` | Payload | Action |
|---|---|---|---|---|
| 0 | `NOP` | ignored | ignored | Retire |
| 1 | `QUEUE_CONFIG` | 0 | 32-bit GPU address of a 16-word hardware queue descriptor | Validate/apply via the same path as `SCHED_CONFIG` (including engine class/VM checks); caller owner must equal descriptor owner word 9 before applying |
| 2 | `QUEUE_ENABLE` | queue id | — | Set the queue's enabled flag (rejected when EMPTY/FAULT) |
| 3 | `QUEUE_DISABLE` | queue id | — | Clear the enabled flag (rejected while RUNNING/PAUSED) |
| 4 | `QUEUE_DOORBELL` | queue id | new tail (low 32 bits; high must be 0) | Validate enabled/state/alignment/size and arm the queue `READY`, incrementing submits |
| 5 | `QUEUE_PREEMPT` | queue id | — | Request CP workgroup-boundary preemption for a RUNNING queue's CP context |
| 6 | `QUEUE_RESET` | queue id | — | Disable/reset only that queue's CP context and clear its queue record/enabled flag; other queues/contexts are untouched |
| 7 | `QUEUE_QUERY` | queue id | optional 32-bit GPU output address (0 = no write) | Write the packed queue status word to GPU memory (state `[3:0]`, CP context `[7:4]`, engine `[9:8]`, priority `[11:10]`, packet `[12]`, PT `[13]`, enabled `[14]`, resume-pending `[15]`, fault code `[23:16]`, dispatch sequence `[31:24]`) |

Every control record with a queue argument checks the caller owner token
against the queue's owner tag (mismatch faults `KCMD_ERR_PERM`). Malformed
records latch a precise fault and leave the ring head unchanged:

| Code | Name | Meaning |
|---|---|---|
| 0 | `KCMD_ERR_NONE` | no error |
| 1 | `KCMD_ERR_CMD` | unknown opcode, reserved flag bits, or malformed operation/descriptor |
| 2 | `KCMD_ERR_QID` | queue id outside `0..7` |
| 3 | `KCMD_ERR_ENGINE` | invalid queue-engine class (3) |
| 4 | `KCMD_ERR_RING` | invalid ring geometry/alignment/size/tail/overlap or control-ring doorbell overrun |
| 5 | `KCMD_ERR_VM` | translation enabled with a non-Sv39 `satp` MODE |
| 6 | `KCMD_ERR_PERM` | owner-token mismatch |
| 7 | `KCMD_ERR_STATE` | operation illegal in the queue's current state |
| 8 | `KCMD_ERR_ADDR` | descriptor/output address out of aperture/alignment constraints |

The fault latch records the code, opcode, queue id and ring offset in
`KCMD_LAST_FAULT`/`KCMD_FAULT_OFF` and increments `KCMD_FAULTS`. The host
repairs the record/descriptor, sends `KCMD_CLEAR_FAULT` (`0x72`) and the
firmware retries the same head record; `KCMD_QUERY` (`0x73`) returns packed
state, head, tail, doorbell count, command count, fault count, last-fault or
fault offset for fields 0..7. The legacy direct CSR context programming,
`CTX_CONFIG`/`DOORBELL`/`LAUNCH`, and A2 `SCHED_*` mailbox commands remain
available; the kernel ring is an additive control path.

### 4.11 A2b host/user-mode doorbell MMIO (firmware-serviced queue doorbells)

The host/user doorbell window `0x1760..0x178f` (see §3.1d) adds a direct
MMIO doorbell trigger alongside the existing mailbox `SCHED_DOORBELL` (`0x41`)
and kernel-ring `QUEUE_DOORBELL` record (`0x4`). A host write to
`A2B_DOORBELL_RING` (`0x178c`) encodes `[7:0]` queue bitmask, `[9:8]` engine
class (0 shared, 1 graphics, 2 compute) and `[23:16]` owner token; other bits
are reserved and mark the request malformed. The RTL latches one pending bit
per selected queue (bits `0..7`) with that owner/engine, or pending bit `8`
with the malformed flag when the queue mask is zero; reserved bits with a
nonempty mask mark the selected queue slot malformed. A malformed request
with an empty mask latches slot `8` (latest malformed request collapses into
that slot). The firmware polls `DOORBELL_PENDING` in its main scheduler loop
(and it is a wake event from the functional idle state), selects each bit
through `DOORBELL_SEL`, reads `DOORBELL_INFO`, validates it against the queue
table, reports evidence, and acknowledges the bit through `DOORBELL_ACK`.

Validation order and `A2B_DOORBELL_LAST[7:4]` reason codes: malformed
protocol (`1`, counted as a fault) or unmapped/EMPTY slot (`2`) or disabled
queue (`4`) or owner mismatch (`5`) or engine-class mismatch/invalid class
(`6`) or a present queue not in `CONFIGURED` state (`3`), all counted as
invalid; a valid request arms the queue `READY`, increments
`MCU_SCHED_SUBMITS` and increments accepted. The accepted queue then follows
the normal scheduler dispatch/quantum path. Accepted, invalid and fault
counters plus the last result and pending mask are host-readable in the A2b
window. The mailbox doorbell (`0x41`) and kernel command-interface ring
(`0x71`/record op `4`) keep their existing semantics and share the same queue
table/submits counter; the doorbell MMIO is a functional firmware-serviced
register, not a hardware-protected user/kernel boundary (there is no MMU/PMEM
between host and firmware), and host writes to an already-pending bit update
the latched owner/engine for that queue.

### 4.12 A2c firmware packet producer (`MCU_CMD_PKT_JOB`, `0x49`)

`MCU_CMD_PKT_JOB` (`0x49`, scheduler service opcode space) takes the GPU
address of a 31-word little-endian job spec. The host stages only the job
spec, workload kernels/constants/vertex data and zeroed destination memory;
the **firmware itself** writes every packet header, payload dword and (for
DISPATCH/DRAW) the complete descriptor through its aperture, then installs a
packet-mode queue record in its SRAM table and arms it `READY` for the normal
scheduler/CP path. The host never writes packet headers or payloads.

Job spec layout (word offsets, all 32-bit little-endian):

| Word | Field | Notes |
|---|---|---|
| 0 | `kind` | 0 control, 1 `DISPATCH`, 2 `DRAW`, 3 `COPY`, 4 `FILL`; others rejected `MCU_PKT_ERR_KIND=1` |
| 1 | `queue_id` | `0..7`, else `MCU_PKT_ERR_QID=2` |
| 2 | `ring_base` | GPU address, 64-byte aligned, non-zero, `ring_base+size <= 256 MiB` |
| 3 | `ring_size` | power of two in `64..0x1000000`; total stream must fit |
| 4/5 | `fence_lo`/`fence_hi` | queue fence sequence; FENCE packet retires this sequence |
| 6 | `priority` | `0..3` |
| 7 | `owner` | `[7:0]` owner tag stored in the queue record |
| 8 | `engine` | 0 shared, 1 graphics, 2 compute; 3 rejected `MCU_PKT_ERR_FLAGS=6` |
| 9 | `descriptor_addr` | GPU address; 32-byte aligned, fits; required for kinds 1/2/3/4 (64 bytes for DISPATCH/COPY/FILL, 128 bytes for DRAW) |
| 10 | `timestamp_addr` | optional; if non-zero 8-byte aligned inside one 64-byte line; emits TIMESTAMP before FENCE |
| 11..19 | DISPATCH fields | `code, const, entry, grid_x, grid_y, grid_z, block_x, block_y, block_z` (kind=1) |
| 11..30 | DRAW fields | `vs_code, vs_const, vs_grid_{x,y,z}, vs_block_{x,y,z}, tri_count, vertex_base, frag_base, fb_base, count_addr, fs_code, fs_const, flags, viewport_w, viewport_h, depth_base, vertex_count` (kind=2) |
| 11..20 | COPY/FILL fields | `src_lo, src_hi, dst_lo, dst_hi, length, pattern, mode, list_count, list_addr_lo, list_addr_hi` (kind=3/4); firmware writes a 64-byte COPY/FILL descriptor and, when mode bit1 is set, the list fields in words 7..9 |

Bounded packet subset and exact layout (all headers type `3`, payload counts
as defined in `docs/cp-abi.md` §2.1; every final flags word is zero, ordering
is enforced with an explicit FENCE packet rather than header flags):

| kind | Firmware-built packets (ring order) | Firmware-built descriptor | Bytes |
|---|---|---|---|
| 0 control | `NOP(count=1,flags=0)`, optional `TIMESTAMP(count=3, addr_lo,0,0)`, `FENCE(count=3, seq_lo,seq_hi,0)` | none | 24 or 40 |
| 1 DISPATCH | `DISPATCH(count=3, desc_lo,0,0)`, optional `TIMESTAMP`, `FENCE` | 64-byte DISPATCH descriptor at `descriptor_addr` (zeroed then code/entry/const/grid 3-D/block 3-D filled) | 32 or 48 |
| 2 DRAW | `DRAW(count=3, desc_lo,0,0)`, optional `TIMESTAMP`, `FENCE` | 128-byte DRAW descriptor at `descriptor_addr` (zeroed then VS/FS code+const, 3-D grid/block, vertex_count/tri_count/vertex_base/frag_base/fb_base/depth_base/count_addr, ROP flags, viewport width/height filled) | 32 or 48 |
| 3 COPY | `COPY(count=3, desc_lo,0,0)`, optional `TIMESTAMP`, `FENCE` | 64-byte COPY descriptor at `descriptor_addr` (src/dst/length/pattern/mode; list_count/list_addr when mode bit1) | 32 or 48 |
| 4 FILL | `FILL(count=3, desc_lo,0,0)`, optional `TIMESTAMP`, `FENCE` | 64-byte FILL descriptor at `descriptor_addr` (src zero, dst/length/pattern/mode) | 32 or 48 |

Exact write/alignment/ring behavior:

- Firmware writes the stream starting at ring offset `0` (one job per queue
  arm), in little-endian 32-bit aperture stores: header word
  `(3<<30)|((count&0x3fff)<<16)|opcode`, then `count` payload dwords. The
  entire stream must fit in `ring_size` (no wrap inside a firmware job; total
  bytes are 24/32/40/48 as above); a bad ring base/alignment/geometry or a
  stream that does not fit returns `MCU_PKT_ERR_RING=4`. Descriptor
  size/alignment failures return
  `MCU_PKT_ERR_DESC=5`; busy (`RUNNING`/`PAUSED`) queues return
  `MCU_PKT_ERR_STATE=3`. Validation errors leave the queue table unchanged
  and return status 1; errors after the job spec has been fetched also publish
  the error in `A2C_PKT_LAST[23:16]` (a malformed/out-of-range job-spec
  pointer returns `MCU_PKT_ERR_DESC` before latching `PKT_LAST`).
- The CP validates the resulting headers with the normal A1b rules: header
  type 3 (`0x4c`), count 1/3/opcode fixed layout (`0x4e`), supported packet
  opcodes (`0x4d`), ring wrap (`0x50`), truncation vs committed tail (`0x4f`),
  and reserved flag bits (`0x51`). The queue tail is the exact byte length
  written and the queue record selects packet framing (`CP_CTX_RING_MODE=1`).
- The CP executes the firmware-built stream identically to a host-built
  packet ring and the legacy path: DISPATCH launches the same kernel with
  word-exact outputs, DRAW produces the same raster/FS/ROP colour buffer,
  COPY/FILL execute byte-granular/memmove/list descriptors through the A5c
  bounded engine, and TIMESTAMP/FENCE retire to the same destination/fence
  sequence. Evidence is published in `A2C_PKT_*` (§3.1e): `PKT_JOBS`,
  cumulative `PKT_BUILT` packets and `PKT_DWORDS`, and the last job's
  kind/queue/error, ring base, stream bytes/tail, fence and observed CP head
  at queue completion (A2c/A5c tests stage complete only the firmware packet
  queue before reading it). The CP's own
  `CP_PKT_PACKETS`/`CP_PKT_PAYLOAD_DWORDS` counters and the A5b/A5c `COPY_*`
  window also advance.
- Bounded scope: only the five job kinds and packet layouts above; no
  indirect command buffers, no multi-job chaining in one ring, and each job
  occupies the queue's ring from offset 0. Host-created packet rings (A1b),
  firmware COPY/FILL jobs through the A5c descriptor/list ABI and legacy rings
  remain available unchanged.

### 4.13 A2c verified boot/update rollback model and evidence

The boot/update protocol, 16-word header, SHA-256 digest, A/B slot flags,
monotonic rollback floor and fault codes are specified in §4.7; the
host-visible window is §3.1e. The SHA-256 compression and one-shot streaming
over the aperture payload are in firmware (`sw/gpu-fw/main.c`), so the digest
is recomputed over the actual payload bytes both at `UPDATE_CHECK` and again
at the next boot for a pending slot; slot metadata is stored in persistent
MCU-modeled RTL registers that are not cleared by `MCU_CTL.reset`, and the
firmware loads/stores them through the MCU MMIO window `0x41e4..0x4264`.
`BOOT_INFO` keeps its existing packing (`[7:0]` active version, `[15:8]`
last status code, `[31:16]` staged/active length). **G7.5b** adds the bounded
live-update transaction state machine and power-fail recovery model described
in §4.7 over those same persistent registers and the existing `A2C_*`/`G74_*`
windows; header/payload/verify/slot-switch interruption points, committed
recovery, explicit activation, tampered/downgraded/incomplete/out-of-order
rejection and legacy update-check staging are covered by
`tests/run_fwpwr_sim.py`. No signature key, certificate, secure-boot ROM,
live SRAM overwrite, flash controller, hardware root of trust, or real
chip-power-loss NVM store is implemented or claimed.

### 4.14 A2d queue-state persistence, boot restore and completion records

**Persisted state and scope.** Each of the eight queue ids has a 10-word slot
in MCU-surviving RTL registers (`PERSIST_SLOT_BASE = 0x280`, stride `0x28`;
host readback through `A2D_QDESC_*` selected by `A2D_QDESC_SEL`). The words are:

| Word | Offset | Contents |
|---|---|---|
| 0 | `0x00` | ring base low `[31:0]` |
| 1 | `0x04` | ring base high `[39:32]` |
| 2 | `0x08` | ring size bytes |
| 3 | `0x0c` | producer tail bytes |
| 4/5 | `0x10`/`0x14` | fence sequence low/high |
| 6/7 | `0x18`/`0x1c` | page-table root `satp` low/high |
| 8 | `0x20` | meta: `[3:0]` state, `[4]` enabled, `[12:5]` owner, `[14:13]` priority, `[15]` packet mode, `[16]` pt_enable, `[18:17]` engine class, `[19]` resume_pending, `[27:20]` vmid, bits `[30:28]` reserved 0, `[31]` valid |
| 9 | `0x24` | aux: `[7:0]` fault code, `[15:8]` dispatch sequence |

The firmware writes the slot with a meta-valid bit last on every descriptor or
queue-state mutation (`SCHED_CONFIG`, packet job, mailbox/kernel-ring
doorbell/arm, scheduler dispatch/completion/fault/preempt/resume, queue reset
clears the slot to zero). The global persistent registers hold `PERSIST_GSTATE`
bit0 (`sched_enabled`) and `PERSIST_QUANTUM`; they are written on `SCHED_MODE`
and `SCHED_QUANTUM`. The RTL also keeps a persistent `PERSIST_WIPE_COUNT`.
All of these are explicitly not cleared by `MCU_CTL.reset` (warm MCU reset or
cold RAM reload); chip reset initializes them to zero. Transient fields are
deliberately not persisted: the assigned CP context binding (`cp_ctx`),
observed head/last fence/IRQ latches, preemption status/saved-WG/drain cycles,
auto-requeue/slice timing, firmware completion/packet/kernel-ring counters, and
the completion-ring configuration/evidence. Only clean rings are expected to
survive: a persisted `RUNNING`/`PAUSED` queue, or a `READY` auto-requeued queue
with `resume_pending=1`, is treated as in-flight at restore.

**Restore path.** `main()` runs `persist_restore()` on every firmware boot
before advertising `fw_ready`. It reads the persisted global
enabled/quantum, then each valid slot and validates:
state in `CONFIGURED..FAULT`, reserved meta bits zero, ring size power-of-two
in `64..0x1000000`, base 64-byte aligned with `base_hi <= 0xff`, engine class
`<= 2`, `tail <= size` and aligned (4 bytes packet / 16 bytes legacy),
translation-enabled `satp` MODE `8` (Sv39), `READY` requires `enabled=1`, and
`resume_pending` is only legal with `READY`. Outcomes:

- Invalid slot: the RAM queue is cleared to `EMPTY`, its persistent meta is
  zeroed (invalid), `PERSIST_RESTORE_FAULTS` increments, and
  `PERSIST_LAST_FAULT` records code `MCU_PERSIST_F_RING=3` (bad descriptor
  fields/geometry) or `MCU_PERSIST_F_BAD_STATE=1` (bad state/reserved bits)
  plus queue id and observed state.
- In-flight slot (`RUNNING`, `PAUSED`, or `READY` with `resume_pending`): the
  queue is restored as `FAULT` with fault code `MCU_QUEUE_FAULT_RESTORE=0x60`,
  the persistent slot is updated to that faulted state with aux `0x60`, the
  restore-fault counter increments, and `PERSIST_LAST_FAULT` records code
  `MCU_PERSIST_F_INFLIGHT=2`, queue id and old state. The firmware never
  claims to resume a CP mid-command/mid-WG cursor across reset.
- Valid `CONFIGURED`/`READY`/`DONE`/`FAULT` slot: fields are loaded, the
  transient CP context binding/resume/slice state resets, `PERSIST_RESTORED`
  increments, and the queue stays in its restored state. A restored `READY`
  queue is re-armed and dispatched by the scheduler if the restored global
  `sched_enabled` bit is 1; if it was 0 the queue waits `READY` until the host
  re-enables the scheduler. The host must re-establish `MCU_CTL.cp_owner` and
  reconfigure the completion ring after an MCU reset, as with other
  firmware-owned state.
- `PERSIST_VALID` is the mask of slots whose persisted meta valid bit is set;
  `PERSIST_RESTORED`, `PERSIST_RESTORE_FAULTS` and `PERSIST_LAST_FAULT` are
  per-boot evidence registers published before ready. `PERSIST_LAST_FAULT` is
  zero when no restore fault occurred.

**Explicit wipe.** `SCHED_PERSIST` (`0x4a`) with bit0 set clears all eight RAM
queue records, the scheduler CP-owner map and global enable/quantum, writes
`PERSIST_CTL=1` to wipe the RTL slots/global state, increments
`PERSIST_WIPE_COUNT`, and publishes zero queue state. Host write
`A2D_PERSIST_CTL=1` is the direct RTL W1P equivalent (wipes all persisted RTL
slots and global state and increments the same count; the running firmware's
RAM table is not modified until reset/wipe command). After either wipe, a warm
reset or cold reload restores zero queues.

**Completion ring configuration.** The ring is configured by a 4-word
little-endian descriptor in GPU memory: word 0 `base_lo`, word 1 `base_hi`
(must be 0), word 2 `size` (power of two `64..0x1000000`), word 3 `entry_size`
(`32` or `64`, `<= size`). `base_lo` must be non-zero, 64-byte aligned, and
`base_lo + size <= 0x10000000` (the 256 MiB MCU aperture); the descriptor
pointer itself must be 4-byte aligned, non-zero, and within
`0x10000000 - 16`. The ring is configured with `MCU_CMD_CQ_CONFIG` (`0x4b`)
or an A1c kernel command-interface record with `KCMD_OP_CQ_CONFIG=8`
(`w1` arg0 ignored, payload low word = config-descriptor address, high word
must be 0; flags high byte reserved zero). Validation faults are loud:

| Condition | Mailbox reply/code | Kernel ring fault | `CQ_LAST_FAULT` |
|---|---|---|---|
| descriptor pointer invalid/out of range | `MCU_CQ_ERR_DESC=4`, status 1 | `KCMD_ERR_ADDR=8` | code 4, source 0/1 |
| base zero/non-64-aligned/nonzero hi/out of range | `MCU_CQ_ERR_ADDR=1`, status 1 | `KCMD_ERR_CQ=9` | code 1, source |
| size not power-of-two in range | `MCU_CQ_ERR_SIZE=2`, status 1 | `KCMD_ERR_CQ=9` | code 2, source |
| entry not 32/64 or larger than size | `MCU_CQ_ERR_ENTRY=3`, status 1 | `KCMD_ERR_CQ=9` | code 3, source |

An invalid config leaves any previous ring fields unchanged, increments
`CQ_FAULTS`, latches `CQ_STATUS.fault` (bit1) and records code/source in
`CQ_LAST_FAULT`; while faulted, completion writes are suppressed. A valid
config clears the latch, resets `CQ_TAIL=0`, `CQ_COUNT=0`, `CQ_SEQ=0`,
`CQ_LAST_RECORD=0`, sets `CQ_STATUS=1`, and publishes the configured base,
size and entry stride. The config is firmware SRAM state and is lost on MCU
reset (device memory records already written remain readable).

**Completion record format and writes.** Records are written by firmware
through the MCU aperture at `base + tail` — there is no host-side peeking or
simulator shortcut in the directed test (the host reads the resulting device
memory dump). Each record is little-endian u32 words:

| Word | Bytes | Field |
|---|---|---|
| 0 | `0..3` | magic `0xA2D0C001` |
| 1 | `4..7` | queue id `[7:0]`, engine class `[15:8]` (0 shared, 1 graphics, 2 compute), status `[23:16]`, flags `[31:24]` |
| 2 | `8..11` | monotonic record sequence (`CQ_SEQ` before increment) |
| 3/4 | `12..19` | queue fence sequence low/high |
| 5 | `20..23` | queue head byte index observed by the scheduler (`last_head`) |
| 6 | `24..27` | payload/tag (status-specific, below) |
| 7 | `28..31` | reserved zero |

Status/flags/payload values: `COMPLETE=0` with flags 0 and payload 0 (written
on scheduler completion); `FAULT=2` with flag bit0 (`0x01`) and payload low
byte = CP fault code (written on CP fault); `PREEMPT=1` with flag bit1
(`0x02`) and payload = `saved_wg | (cp_preempt_status << 8)` for a
workgroup-boundary pause, or flags `0x02|0x08` (`DEFERRED` flag bit3 =
deferred/command-boundary fallback) and payload = `cp_preempt_status << 8` for
a command-boundary fallback; `RESET=3` with flag bit2 (`0x04`) and payload low
byte = the queue state before reset (written by both mailbox queue reset and
kernel-ring queue reset for non-empty queues). A queue reset/fault/preempt
with no configured ring writes nothing. `entry_size=64` writes 16 words with
words 8..15 zero-filled; words 0..7 are identical. After writing the record
words the firmware updates `tail = (tail + entry_size) & (size - 1)`,
increments `CQ_COUNT` and `CQ_SEQ`, sets `CQ_LAST_RECORD` to record word 1, and
publishes all `CQ_*` evidence mirrors. The ring is a firmware-visible
completion record log with no interrupt or hardware consumer doorbell; it is
not a hardware DMA completion queue.

### 4.15 A2e hardware completion-queue writer/DMA contract

The A2e engine is a bounded hardware writer inside `GpuMcu`; A2g extends it
with an 8-entry pending-event FIFO, full/backpressure evidence, completion-IRQ
coalescing and opt-in warm-reset configuration persistence (§4.16), while the
single-event configuration/validation semantics below remain the base contract
for each record. It shares the MCU aperture master and the G4.5 device IOMMU
with the firmware core's own aperture traffic (core requests win arbitration);
it has no separate top-level memory master or scatter/gather descriptor fetch.
While the engine is enabled, the firmware scheduler no longer writes record
words through the aperture: `cq_write_record` stages the event fields in the
MCU block and rings submit. With A2g firmware it queues up to eight pending
events and waits on the full status bit instead of waiting for each record's
completion, then synchronizes once before publishing host-visible state. The
RTL builds each record itself, issues one 32-bit-strobed aperture write per
little-endian dword, and commits that record's ring state only after its last
dword write succeeds.

**Host configuration and validation.** The host writes the four staging
registers (`HWCQ_CFG_BASE_LO/HI`, `HWCQ_CFG_SIZE`, `HWCQ_CFG_ENTRY_SIZE`) and
`HWCQ_CMD` bit0 (`apply`). The engine copies staging to the active readback
registers only if all checks pass, in this order: base nonzero, 64-byte
aligned and high word zero (code `1`, field `1`); size power-of-two in
`64..0x1000000` (code `2`, field `2`); `base+size <= 0x10000000` (code `1`,
field `1`); entry `32` or `64` and `<= size` (code `3`, field `3`). A fault
increments `HWCQ_FAULTS`, latches `HWCQ_STATUS.fault`, sets `HWCQ_IRQ_STATUS`
bit1 and records `code/source=0/field` plus the offending address/value in
`HWCQ_LAST_FAULT`/`FAULT_ADDR_LO`/`_HI`/`FAULT_DATA`. An invalid apply leaves
the previous active config, tail/count/sequence/last-record untouched; while
the fault is latched `HWCQ_STATUS.enabled` is 0 and record events are rejected.
A valid apply clears the fault latch, IRQ status and (for an idle apply)
event-done, resets tail/count/sequence/last-record/last-cycles, sets
configured and increments `HWCQ_CFG_COUNT`; if the apply aborted an active
event, event-done stays set so the firmware submitter exits after the
at-most-one in-flight word drains. `HWCQ_CMD` bit1 (`wipe`) clears tail/count/sequence/
last-record/last-cycles and IRQ, aborts any active event and leaves event-done
set while preserving config/fault evidence; bit2 (`reset`) aborts and clears
config/state/fault-latch/event/IRQ and staging while preserving the diagnostic
counters and last-fault evidence. `MCU_CTL`
reset clears every HWCQ register and counter (the engine config is not
persistent; the host must reconfigure after an MCU reset).

**Firmware event submission.** The MCU block stages `EV_W1` (the same packed
record word 1: `qid[7:0] | engine[9:8] | status[23:16] | flags[31:24]`),
`EV_HEAD`, `EV_PAYLOAD`, `EV_FENCE_LO`, `EV_FENCE_HI`, then writes
`EV_SUBMIT=1`; the A2g host window exposes the same staging registers plus
`EVQ_EV_SUBMIT`. An event is accepted only when configured, enabled, valid
(qid `< 8`, engine `<= 2`, reserved bits zero, status `<= 3`, flags only bits
0..3) and the pending FIFO is not full. A2g acceptance snapshots the event
into the FIFO and drains it in order (§4.16); rejection is loud with code `4`
(not ready/fault latched), `6` (bad event fields) or `7` (FIFO full; code `5`
is reserved as the legacy A2e event-while-busy code), source `1`, field `4`,
and `w1` in the fault address/data registers. The recorded fields are identical
to A2d §4.14: magic `0xA2D0C001`, `w1`, record sequence, 64-bit fence, observed
head, payload, reserved zero; a 64-byte entry writes words 0..7 and zero-fills
words 8..15. The firmware continues to supply the scheduler's queue id, engine
class, status/flags, head, payload and fence; the RTL supplies magic, sequence,
record layout, wrap, counts and DMA.

**Completion, IRQ and cleanup.** After all 8 or 16 dword DMA writes complete,
`tail := (tail + entry) & (size - 1)`, `count++`, `seq++`,
`last_record := w1`, `commits++`, `last_cycles` records the event wall cycles,
and `HWCQ_IRQ_STATUS` bit0 is set. `HWCQ_STATUS.bit7` reports the masked IRQ
line (`(irq_status.bit0 && mask.bit0) || (irq_status.bit1 && mask.bit1)`),
which also drives the top-level host `io.irq` line; raw pending is visible at
`HWCQ_IRQ_STATUS` and `MCU_IRQ_STATUS` bit5. `HWCQ_IRQ_CLEAR` is W1C for the
status bits. A device-IOMMU fault on a DMA write aborts the event without
advancing tail/count/seq, records code `8`, source `2`, field `5`, target
address and word index, latches fault and raises the fault IRQ. Applying
config, wiping, disabling CTL or resetting while an event is active aborts it
cleanly (after at most the already-issued word drains): `HWCQ_ABORTS`
increments once, no commit occurs, and the partial record may remain in memory
until the next event overwrites it from the unchanged tail (or wipe/reset
restarts at offset 0). A wipe during busy is the directed test case for this
path; after the in-flight word finishes busy clears and the next event commits
from tail 0.

**Honest boundary.** This is one bounded hardware record writer on the
existing MCU aperture/device-IOMMU channel, extended by A2g to an 8-entry
pending-event FIFO and completion-IRQ coalescing (§4.16), not a general DMA
ring engine: no scatter/gather descriptors, no multiple rings/queues in
hardware, no MSI or message-signalled interrupt, no protected consumer
doorbell, no separate top-level DMA master, no cache-maintenance/fence beyond
the normal MCU aperture/L2 path and device-IOMMU translation, and no chip-
power-loss persistence (A2g offers opt-in warm-MCU-reset configuration
persistence only; default remains reset-clears). Aborts can leave partially
written bytes in device memory because an outstanding word cannot be
cancelled; tail/count/sequence/IRQ evidence never advances for an aborted
event or discarded queued event. Legacy A2d firmware-written records remain
the default whenever the HWCQ window is unconfigured/disabled, so existing A2d
tests and cycle behavior are preserved.

### 4.16 A2g bounded multi-entry event queue and interrupt coalescing

**Queue model.** The A2e single-event writer becomes a bounded FIFO of eight
pending staged events plus one active DMA record (up to nine events in flight:
one being written and eight waiting). `EVQ_QUEUE_DEPTH` reads 8; a submission
snapshots `w1`, observed head, payload and 64-bit fence from the shared
staging registers, so firmware or host staging can be rewritten immediately
for the next event. Acceptance requires the engine enabled (configured,
`HWCQ_CTL.enable`, not fault-latched), valid event fields (qid `< 8`, engine
`<= 2`, reserved bits zero, status `<= 3`, flags only bits 0..3) and a non-full
FIFO. Validation order is not-ready (code `4`), invalid-fields (code `6`),
then FIFO-full (code `7`); all event rejections use source `1`, field `4`, the
event `w1` in `HWCQ_FAULT_ADDR_LO`/`HWCQ_FAULT_DATA` and latch the fault/IRQ
bit like A2e. A full rejection also increments `EVQ_FULL_REJECTS` and sets
`EVQ_EV_RESULT=7`; accepted submissions set `EVQ_EV_RESULT=0` and increment
`EVQ_ENQUEUED`. Accepted events already in flight continue to drain when a
later submission is rejected. Code `5` remains reserved as the legacy A2e
event-while-busy code and is not emitted now that submits queue while an event
is active.

**Ordered drain and atomic commit.** The DMA FSM pops the oldest FIFO entry
only when idle, snapshots the active ring base/tail/stride/sequence and writes
all 8 (32-byte) or 16 (64-byte, zero-padded words 8..15) little-endian dwords
in order through the shared MCU aperture/device IOMMU. Only after the final
dword response does it advance `tail`, `count`, `seq`, `last_record`,
`commits`, `last_cycles` and completion/IRQ accounting for that record; a
queued next record cannot start before that edge, so records commit in strict
submission order and each commit is all-or-nothing. `HWCQ_STATUS.busy`
(bit2) is true while a DMA record is active or any event is queued;
`HWCQ_STATUS.full` (bit6) mirrors `EVQ_STATUS.full`. `EVQ_HIGH_WATER` records
the peak pending FIFO depth (`0..8`) over the interval since MCU reset or the
last reset/apply/wipe/disable/abort/fault lifecycle event. The firmware
`hw_cq_write_record` path checks the full bit and waits (bounded) for a slot
instead of waiting for each record's completion; scheduler ticks, kernel-ring
poll batches and mailbox replies synchronize once with `hw_cq_wait_drain`
before publishing host-visible completion state, so a burst can stage several
events while the RTL drains them in order without losing or reordering any.

**Abort/wipe/disable/reset/DMA-fault metadata.** Apply, wipe, reset,
`HWCQ_CTL` disable or a DMA/IOMMU fault stops the active record after at most
the already-issued word drains and flushes all queued FIFO entries.
`HWCQ_ABORTS` increments once for the active record (if present and not
already aborting); `EVQ_DISCARDED` increments by the number of queued events
discarded (not including the active record). No aborted/discarded event
advances tail/count/sequence/last-record or completion IRQ; partial bytes may
remain in device memory until overwritten from the unchanged tail. Wipe
clears tail/count/sequence/last-record/last-cycles/IRQ pending/timer/highwater
and sets event-done; valid apply additionally clears the fault latch/IRQ and
resets event-done when idle/empty (or keeps it set when aborting active/queued
work); disable keeps config and last committed ring state but sets event-done
when work was aborted; reset clears config/staging/CTL enable/fault latch/IRQ
and coalescing controls to defaults (`EVQ_CTL=0`, threshold 1, timer 0),
preserves cumulative HWCQ/EVQ diagnostics, fault evidence and the persistence
opt-in, and sets event-done to whether active/queued work was aborted. A DMA
fault records code `8`, source `2`, field `5`, target address and word index,
increments `HWCQ_FAULTS`, latches fault/fault IRQ, aborts the active record and
discards queued events with exact `EVQ_DISCARDED` count. Valid apply/wipe/reset
preserve cumulative diagnostic counters (`HWCQ` writes/commits/cfg-count/
aborts and `EVQ` enqueued/discarded/full-rejects/IRQ events/raises/threshold/
timer/last-cycles) except runtime state and `EVQ_HIGH_WATER`; MCU reset clears
all of them.

**Completion IRQ coalescing.** `EVQ_CTL.bit0` defaults 0, preserving A2e:
with coalescing disabled every commit that transitions
`HWCQ_IRQ_STATUS.bit0` from 0 to 1 raises the completion IRQ immediately and
updates `EVQ_IRQ_LAST_CYCLES` to 0 for that first event (subsequent commits
while bit0 is still set increment pending/events but do not re-raise).
With coalescing enabled, each commit increments `EVQ_IRQ_PENDING` and
`EVQ_IRQ_EVENTS`; the first pending commit captures a start cycle and arms
the timer if `EVQ_TIMER != 0`. If pending reaches `EVQ_THRESHOLD`, the engine
sets `HWCQ_IRQ_STATUS.bit0`, increments `EVQ_IRQ_RAISED` and
`EVQ_IRQ_THRESHOLD_HITS`, records the elapsed cycles in
`EVQ_IRQ_LAST_CYCLES`, and deactivates the timer. Otherwise, while any
completion is pending, status bit0 is clear and the timer is enabled, the
engine compares `mcuCycleCount - start` against `EVQ_TIMER` every MCU cycle;
on expiry it sets bit0, increments `EVQ_IRQ_RAISED` and
`EVQ_IRQ_TIMER_HITS`, records the elapsed cycle count (deterministic and
bounded at the configured timer threshold) and deactivates the timer. Faults
always set `HWCQ_IRQ_STATUS.bit1` immediately regardless of coalescing.
`HWCQ_IRQ_CLEAR` and `EVQ_IRQ_CLEAR` are equivalent W1C aliases: bit0 clears
completion status bit0 and resets `EVQ_IRQ_PENDING=0` and the timer/start
state, bit1 clears fault IRQ status bit1 while leaving the fault latch, and
other bits are ignored. Valid apply/wipe/reset also clear pending/timer/IRQ
status. Masking and the top-level line are unchanged: `HWCQ_IRQ_MASK[1:0]`
gates `HWCQ_STATUS.bit7`/`io.irq`; raw any pending drives
`HWCQ_IRQ_STATUS` and `MCU_IRQ_STATUS.bit5`.

**Opt-in warm-reset persistence.** By default `MCU_CTL.reset` clears every
HWCQ and EVQ register and counter exactly as A2e. When the host sets
`EVQ_PERSIST_CTL.bit0=1`, a warm MCU reset preserves only the configuration:
staged and active ring base/size/entry fields, configured flag, `HWCQ_CTL`
enable, `HWCQ_IRQ_MASK`, coalescing controls (`EVQ_CTL`, threshold, timer)
and the persist bit itself. It always clears the FIFO/DMA state,
tail/count/sequence/last-record/last-cycles, fault latch/evidence, IRQ status,
event-done, event staging, coalescing pending/timer state and all HWCQ/EVQ
diagnostic counters; the preserved active ring restarts cleanly at tail 0
with configured/enabled status set so firmware can immediately use the
hardware path after a warm reboot. Writing `EVQ_PERSIST_CTL.bit0=0` (or a chip
reset) restores default reset-clears behavior. This models bounded MCU-reset
configuration survival in RTL registers, not chip power loss or flash/NVM.

**Honest boundary.** A2g adds an 8-entry pending FIFO, precise full/backpressure
evidence, deterministic completion-IRQ threshold/timer coalescing, and opt-in
warm-reset configuration persistence on the same single MCU aperture/device-
IOMMU DMA channel. It is still not a scatter/gather descriptor engine, multiple
hardware rings, MSI/message-signalled interrupts, a protected consumer
doorbell, a separate top-level DMA master, or chip-power-loss persistence;
aborts can leave partial record bytes while metadata never advances. Legacy A2d
firmware-written records remain the default whenever the HWCQ window is not
enabled.

### 4.17 A2h hardware-protected queue doorbell and message-signalled interrupt

**Hardware-protected queue doorbell.** `ProtectedDoorbell` is a top-level RTL
engine with a dedicated 64-byte-line memory master (appended after the DMA
master in the top arbiter; disabled at reset so the default round-robin order
and cycle contracts are unchanged) and the disjoint `A2H_*` host window
`0x24e0..0x253f` (see §3.1i). It owns an eight-slot queue table: per-slot
40-bit ring base (64-byte aligned, nonzero, base+size within 40 bits),
power-of-two size 64 B..64 KiB, 2-bit engine class 0/1/2, write-only 8-bit
owner key, armed latch, 4-bit generation and last accepted producer tail plus
last doorbell reason. Configuration writes are accepted only while the
selected slot is disarmed; arming validates base/size/engine/owner and rotates
the generation (1..15, wrapping past 0), disarming clears armed/tail state
while keeping geometry. Reading `A2H_Q_OWNER` always returns zero so the owner
token is not exposed through the window.

A protected doorbell write packs `qid[3:0]`, expected generation `[7:4]`,
owner key `[15:8]` and tail bytes `[31:16]`. Hardware validates in order:
doorbell engine enabled, queue index `< 8`, queue armed, generation match,
owner match, and 4-byte-aligned tail within the configured ring size. On
acceptance only the addressed slot's committed tail/tail-valid/last-reason
state changes and `A2H_DB_ACCEPTED` increments; pending bit0 is raised for the
message-interrupt side. Every rejection latches global fault evidence
(`A2H_FAULTS`, `A2H_LAST_FAULT` code `0x61`..`0x66`, source 0, raw queue id,
reason detail, target queue base and raw doorbell word), updates only the
addressed valid queue's last-reason byte, does not change any queue's tail or
armed configuration, and does not block valid doorbells to other queues.
Malformed configuration writes reject loudly with code `0x67`/source 1
(selector, reserved bits, engine 3, bad base/size/owner, bad arm bits, already
armed, or configuration write while armed) without changing the stored config.
`A2H_CTL.bit2` clears the global fault latch/evidence while preserving the
cumulative `A2H_FAULTS` counter and queue state.

**Message-signalled interrupt.** The engine has one validated 32-bit target
address (`A2H_MSI_ADDR_LO`: nonzero, 4-byte aligned, below `0x1000_0000`;
`A2H_MSI_ADDR_HI` must be zero — wider targets are rejected `0x68`/detail 2)
and one 32-bit data word. It drives a real 64-byte line write with exactly one
4-byte word strobe through its own memory master, so the message becomes
device memory visible through the shared L2/coherent path (not a host-only
register model). Two sticky pending bits are defined: bit0 = protected
doorbell accepted, bit1 = any fault or a rising edge of the existing device
IRQ line (CP/MCU/DMA/legacy top IRQ view). `A2H_MSI_MASK` bits `[1:0]` are
per-source masks (reset `0x3`, 1 = masked). With delivery enabled
(`A2H_CTL.bit1`) and the source unmasked, the engine delivers one write per
pending episode in priority order (bit0 then bit1); the pending bit remains
sticky until software writes `A2H_MSI_ACK` bits `[1:0]` (W1C), which clears
both pending and delivery-sent state so a later event re-delivers. New events
that arrive before acknowledge coalesce into the already-pending bit (no
second write). `A2H_MSI_DELIVERED` counts completed writes. Unmasked pending
also drives `A2H_STATUS.bit7` and the top-level `io.irq` line as a level view
for existing line-IRQ consumers; legacy IRQ paths are not otherwise changed.

Unsupported controls reject loudly as code `0x68`/source 2: reserved bits in
`A2H_CTL`/`A2H_MSI_MASK`/`A2H_MSI_ACK`, enabling message delivery without a
valid target address, invalid/unaligned/zero/out-of-range/high target writes,
and writes to target/data or acknowledge while a message write is in flight
(`A2H_MSI_BUSY`). Mask and `A2H_CTL` changes are allowed while busy (an
already-issued memory transaction completes; no new delivery starts while
disabled); `A2H_CTL.bit2` fault clear is also allowed while busy. The engine
is reset disabled/masked and captures no legacy traffic; the A2b firmware
doorbell window, mailbox, kernel ring, HWCQ/EVQ, DMA and CP/cycle contracts
are unchanged.

**Honest boundary.** A2h is a bounded hardware-validated doorbell queue table
and single-vector message interrupt, not a full per-process protected
doorbell/MSI ecosystem: host MMIO is still a flat register window with no
per-process page-permission/IOMMU enforcement, the owner key/generation check
is a hardware token/lock rather than an address-translation boundary, there
is one message data/address vector (the bounded multi-vector table in A2h.2
below is opt-in and documented separately), and the
protected doorbell commits queue tail/notification state but does not itself
execute the referenced ring (firmware/CP ring execution remains the consumer
path). Message write failures are not separately fault-injected beyond the
line-master response; there is no coalescing counter beyond sticky pending and
delivered count.

### 4.18 A2h.2 bounded multi-vector message-interrupt table

**Scope and reset.** `ProtectedDoorbell` also owns a runtime-opt-in,
bounded eight-vector message-interrupt table in `A2H_MV_*`
(`0x26c0..0x271f`, §3.1j) using the same dedicated line master as the legacy
single-vector path. `A2H_MV_CTL.bit0` resets clear, all eight vectors are
disabled (`A2H_MV_VEC_ENABLE=0`) and masked (`A2H_MV_VEC_MASK=0xff`), and all
ten event sources are masked (`A2H_MV_SRC_MASK=0x3ff`), so reset/default
configurations emit no added traffic and preserve the legacy `A2H_*`
single-vector window, A2b firmware doorbell and every checked-in cycle
contract. It is not part of `PERF_CTL.clear`.

**Vector table and validation.** Each of the eight vectors owns a 32-bit
target address (4-byte aligned, nonzero, below `0x1000_0000`; `ADDR_HI` must
be zero) and a 32-bit data word, selected by `A2H_MV_VEC_SEL` 0..7. Per-vector
enable and mask are 8-bit masks (`VEC_ENABLE` reset 0, `VEC_MASK` reset
`0xff`, 1 = masked). Enabling any vector whose stored target is invalid
rejects the whole `VEC_ENABLE` write with code `0x69`/source 3/detail 5 and
preserves the previous enable mask. Vector target/data writes while a vector
message write is in flight reject with detail 3 (busy) without changing state;
control/enable/mask updates and `MV_CTL.bit1` fault clear are allowed while
busy. All reserved-bit, invalid-selector (`VEC_SEL >= 8` or high bits),
bad-address/high-word and busy writes are loud faults (`A2H_MV_LAST_FAULT`,
`A2H_MV_FAULT_ADDR_LO/HI`, `A2H_MV_FAULT_DATA`, cumulative `A2H_MV_FAULTS`;
`MV_CTL.bit1` clears the latch/evidence while preserving the counter).

**Sources and routing.** Ten event sources feed the table: sources 0..7 are
accepted protected doorbells for queue slots 0..7 (the same accepted pulse
that raises legacy pending bit0), source 8 is any legacy or multi-vector
fault pulse, and source 9 is a rising edge of the existing device IRQ line
(including CP/MCU/DMA/legacy top IRQ and the A2g HWCQ/EVQ completion IRQ
paths). `A2H_MV_SRC_ROUTE` packs ten 3-bit vector indices in bits `[29:0]`
(reserved `[31:30]` reject) and `A2H_MV_SRC_MASK` masks individual sources
(bits `[9:0]`, reserved bits reject). An unmasked source pulse sets its
routed vector's sticky pending bit and updates `A2H_MV_LAST_SOURCE` (lowest
active source priority if simultaneous); masked sources are ignored (unmasking
does not replay a dropped pulse). A source event may route multiple sources to
one vector, where pending/coalescing follows the same sticky rule as the
single-vector path.

**Pending, acknowledge, delivery and arbitration.** `A2H_MV_VEC_PENDING`
holds per-vector sticky pending bits; `A2H_MV_VEC_ACK` bits `[7:0]` are W1C
for pending and the delivery-sent latch (busy/reserved writes reject).
Per-vector `A2H_MV_VEC_DELIVERED` (selected vector), total
`A2H_MV_DELIVERED_TOTAL`, selected `A2H_MV_VEC_STATE` and `A2H_MV_LAST_VEC`
provide observation. When `MV_CTL.bit0` is set, the engine arbitrates the
lowest-index eligible vector (pending, enabled, unmasked, not sent), latches
its target/data, and issues one real 64-byte-line write with a single 4-byte
word strobe; on response completion it marks that vector sent, increments its
per-vector and total counters, and records `LAST_VEC` (bit3 valid). Every
eligible pending vector drains in lowest-index order; new events before
acknowledge stay coalesced in the pending/sent bit and do not issue a second
write until `MV_VEC_ACK` clears the vector. Unmasked pending with an enabled
vector drives `io.mvIrq` and `A2H_MV_STATUS.bit6` as a level view. The legacy
single-vector path has priority when both engines are eligible, and the master
holds only one write at a time; legacy-only behavior is cycle-identical when
the multi-vector engine is disabled.

**Honest boundary.** A2h.2 is a bounded table of eight fixed target/data
vectors with ten fixed event sources; there is no per-vector address
translation/IOMMU permission boundary, no per-vector coalescing counter beyond
sticky pending/sent, no interrupt-remapping or message-format interpretation,
and no remapping of the legacy single-vector window. Routing/arbitration are
fixed-function (lowest source priority for `LAST_SOURCE`, lowest vector for
delivery); message-write failure injection beyond line-master response is not
separately modelled. Ownership/generation protection remains the flat-MMIO
hardware token/lock from A2h rather than a per-process page-permission
boundary.

## 5. Boot flow

1. Host holds the MCU in reset (`MCU_CTL = 2`).
2. Host streams `gpu_fw.bin` through `MCU_RAM_ADDR/DATA/WE` (auto-increment).
3. Host writes `MCU_CTL = 1`: PicoRV32 leaves reset at `PROGADDR_RESET = 0`.
4. `start.S` sets `sp = 0x4000`, zeroes `.bss` (including `.sbss`), calls `main`.
5. `main` initialises the IOMMU self-test, runs `boot_start()` (re-verifies
   a pending update slot with SHA-256 and applies or rolls it back), runs
   `persist_restore()` (validates persisted queue slots, re-arms clean
   CONFIGURED/READY/DONE/FAULT queues, faults in-flight queues with
   `MCU_QUEUE_FAULT_RESTORE`, clears invalid descriptors, restores the
   persisted scheduler enabled/quantum globals and publishes restore
   evidence plus `sched_publish()`), writes `STATUS.fw_ready = 1`,
   initialises the heartbeat and enters the scheduler loop.
6. Host polls `MCU_STATUS.fw_ready`, then uses the mailbox. For ring work it
   sets `MCU_CTL.cp_owner`, writes a context descriptor in GPU memory, sends
   `CTX_CONFIG`, then `DOORBELL`, then `FENCE_WAIT`/`CP_HEAD`/`CP_STATUS`.
   For a real kernel it writes the 5-word launch spec and sends `LAUNCH`; the
   firmware builds and submits the `DISPATCH` command itself.
7. Optionally, the host enables `MCU_IRQ_MASK.bit0` and sends `IRQ_MODE 1` to
   move the mailbox onto the interrupt handler.

The firmware image is linked at 0 and must stay below `0x4000`; the linker
script asserts this.

## 6. What is credible / production-shaped

Implemented and exercised end-to-end in RTL by `--mcu-test`:

- Real open-source PicoRV32 RV32IC core executing firmware from private SRAM.
- Host boot/RAM-download, reset, heartbeat, single-outstanding mailbox with
  explicit valid/error/status bits and a race-free ack-before-process order.
- Four-entry GPU context table and four hardware CP contexts, context
  switching, preemption at command boundaries, context/switch counters
  visible to the host. Both the mailbox `PREEMPT`/`CTX_SWITCH` commands and
  the hardware `MCU_PREEMPT` hook are exercised; a restored context runs a
  second doorbell/fence pair, and two contexts run concurrently with
  independent heads/fences.
- MCU owns/reprograms any CP context through `CP_CTX_SEL` (base/size/
  doorbell/fence/IRQ/priority/reset) with an ownership handover bit; CP
  status/head/fence-ack/fault/ROP counters feed back to the firmware per
  selected context. The host CP CSR view is checked against the firmware's
  view in the same test.
- MCU memory master on the existing top arbiter with a 256 MiB aperture, and
  `MEM_READ`/descriptor fetch through it. Aperture requests are 64-byte line
  aligned with word selection in the response, matching the CP and CU memory
  protocol.
- G4.5 device IOMMU on that aperture: 8 PASID contexts loaded from a 64-byte
  memory table, Sv39 through the MMU v2 walker/TLB, per-PASID IOTLB flush,
  exact-IOVA contained faults (code 9 for a missing PASID context) and a
  firmware boot self-test that the host reads back. The existing MCU stages
  run through identity leaves; a remapped IOVA and a deliberate fault prove
  the translated path and isolation.
- Firmware command set that a real driver could use: configure a context,
  ring the doorbell, wait for a fence, inspect the CP, switch/preempt, and
  launch a real kernel via `MCU_CMD_LAUNCH`. The bounded G7.5a kernel/driver
  ioctl ABI + userspace submission shim maps context/queue/ring/fence
  operations onto the CP context bank (`CP_CTX_*`) and protected
  doorbell/MSI onto the A2h window, with the equivalent MCU mailbox commands
  documented in [`docs/driver-ioctl.md`](driver-ioctl.md) §3.1; no mailbox
  opcode or wire format changed. G7.5c extends the clean-room ioctl UAPI
  (ABI v2) additively with bounded buffer objects (alloc/free/query/export
  metadata), CPU mmap offset/size bounds and per-context Sv39 VM
  bind/unbind/query. VM bind allocates/reserves bounded BO and page-table
  pages inside the existing flat 256 MiB aperture, builds 4 KiB Sv39 tables
  and programs the existing `CP_CTX_PT_ENABLE/SATP_LO/SATP_HI/VMID`,
  `CP_VM_FLUSH` and `L2_POLICY_CTL` registers (or the existing A2 queue
  descriptor page-table/VMID fields when firmware owns queue setup). No new
  MCU mailbox opcode, MMIO register or firmware image field is added; the
  shim enforces bounded roots/sizes/cache policies, overlap rollback and the
  documented unsupported matrix, and the default `useMmu=false` profile keeps
  CU fetch/data physical pass-through while CP-VM translates ring/descriptor/
  TIMESTAMP metadata (no per-process IOMMU isolation or persistent kernel page
  tables are claimed).
- A2 firmware queue scheduler: eight SRAM hardware queue descriptors with
  validation, owner/state/priority/framing/page-table fields; doorbell-driven
  highest-priority dispatch to the four CP contexts; completion and fence-IRQ
  accounting; workgroup-boundary preemption/resume using the G7.7 CP hook;
  per-queue fault isolation and reset; legacy direct-ring coexistence; and a
  disjoint scheduler/power/boot mailbox opcode split with host evidence
  mirrors at `0x1680..0x16ac`. Queue submission executes real vecadd and
  multi-workgroup compute grids through the CP with exact outputs.
- G7.4 service-split ownership/access and isolated evidence: PM (power/clock)
  and SEC (update/security) channels have independent lock/owner, one-shot
  authorization, 8-bit accept/reject/fault/auth counters, last
  accept/reject/fault/auth words and domain state in `G74_*`
  (`0x2780..0x27df`). Rejected commands are answered at the MCU mailbox
  front-end without waking the firmware, so they cannot mutate `PWR_CTL`,
  A2c boot/update slots/counters or the other service's evidence; admitted
  commands execute in the existing firmware handlers and record their reply
  outcome. A full-RTL differential (`g74_svc_rtl`) matches every reply and
  all 24 window words to an independent model and exercises a Python
  `hashlib` update plus pending-slot boot activation.
- G7.5b live-update/power-fail atomicity and service protocol: SEC opcodes
  `0x63..0x67` stage header/payload/verified phases in persistent slot flags,
  atomically commit with a single journal word, activate explicitly or on
  boot, and recover deterministically after simulated power loss between
  steps (`INCOMPLETE=9`, `UNVERIFIED=10`, `UNCOMMITTED=11`, `RECOVERED=12`,
  `NOT_READY=13`); tampered, downgraded and incomplete images reject with
  A2C status/fault and isolated G74 SEC evidence, while legacy update-check/
  boot/rollback paths remain unchanged. Full-RTL differential
  `tests/run_fwpwr_sim.py` PASS (477,001 cycles, 38 actions, 2,552 reads)
  models every reply and all persistent A2C/G74 words; legacy `a2c_fw_rtl`
  (320,861 cycles) and `g74_svc_rtl` (118,899 cycles) also pass; no new MMIO
  window/register was added.
- A1c kernel command-interface ring and dedicated engine scheduling:
  four-word ring configuration/control records with owner checks, precise
  faults and recovery, positive enable/disable/doorbell/query/reset/preempt
  operations over the queue table, independent graphics and compute queue
  dispatch to distinct CP contexts, and real vecadd/TIMESTAMP/FENCE
  completion; CP engine classes, cross-engine `WAIT_OTHER` and the A1c CP +
  KCMD evidence windows are covered by the A1c RTL system test.
- Firmware-built `DISPATCH` submission: the host supplies a small launch spec;
  the firmware writes the ring header/descriptor through the aperture,
  programs the CP, rings the doorbell and waits for launch+fence. The
  `--mcu-test` `vecadd` verifies all 32 output words.
- A2c/A5c firmware packet producer: the host supplies compact job specs and
  workload data; firmware builds valid type-3 packet streams and full
  DISPATCH/DRAW/COPY/FILL descriptors (including scatter-gather list
  descriptors) in GPU memory and arms packet-mode queues. Real vecadd,
  triangle DRAW and COPY/FILL/list jobs execute through the CP with word-exact
  outputs, exact colour buffers, fences, timestamps, CP packet counters and
  firmware ring base/tail/head/count evidence.
- A2c verified boot/update + rollback: SHA-256 over the update payload
  (host-computed digest checked by firmware), persistent A/B slot metadata in
  MCU-modeled RTL registers surviving MCU reboot, monotonic anti-rollback
  version floor, precise rejection at update-check (bad magic/length/header/
  checksum/hash/version) and at boot-time re-verification, explicit rollback,
  failed-boot rollback to the prior slot, and recovery with a fresh valid
  update. All of this is a functional integrity model, not a hardware root of
  trust or live flash updater.
- A2d queue-state persistence + device-memory completion records: the
  eight-slot descriptor table and essential scheduler/queue fields are saved
  on every mutation into MCU-surviving RTL registers keyed by queue id, with
  an explicit boot restore path that validates descriptors, re-arms clean
  enabled READY/CONFIGURED/DONE/FAULT queues, marks in-flight/preempted
  queues `FAULT` with `MCU_QUEUE_FAULT_RESTORE`, clears invalid records and
  publishes restored/faulted/fault-code evidence; explicit firmware and host
  W1P wipe paths clear persisted state and increment the wipe count. A
  configurable completion ring (base/size/entry 32 or 64, configured via
  mailbox or kernel command ring, invalid addresses/sizes/entries fault
  loudly) receives exact little-endian 32-byte completion records written by
  firmware through the MCU aperture for completion, fault, preemption and
  reset events, with host-readable tail/count/sequence/fault evidence. MCU
  reset alone preserves configured queues; active rings are expected clean
  and in-flight state is faulted, not silently resumed.
- A2e hardware completion-queue writer/DMA: a host-configured `HWCQ_*` window
  validates base/size/entry/range with precise fault evidence, enables one
  single-event RTL writer on the existing MCU aperture master/device IOMMU,
  builds the same little-endian 32/64-byte completion records from scheduler
  events staged through the `0x5000..0x50ff` mirror/event block, commits
  tail/count/sequence/last-record only after all 8/16 dword writes succeed,
  and raises completion/fault IRQ status/mask/clear plus the host `io.irq`
  line and `MCU_IRQ_STATUS` bit5. Wipe/reconfig/disable/reset abort an active
  record cleanly; legacy A2d firmware-written records remain the default when
  the window is not enabled.
- A2g multi-entry event queue + completion-IRQ coalescing: a bounded 8-entry
  pending FIFO plus one active DMA record drains accepted events in strict
  order and commits each record atomically; full submissions reject with code
  `7` and firmware backpressure on `HWCQ_STATUS.full`, while 0x1a80..0x1aff
  `EVQ_*` exposes queue/coalescing status and counters, host staging through
  the same validation path, opt-in threshold/timer completion-IRQ coalescing
  with W1C/mask preservation (fault IRQ immediate, default immediate
  completion) and opt-in warm-reset configuration persistence (default
  reset-clears); apply/wipe/disable/reset/DMA-fault report exact active-abort
  + queued-discard metadata and legacy A2d remains the default when HWCQ is
  disabled.
- Interrupt-driven mailbox mode: PicoRV32 `maskirq` + a real `retirq` handler
  in `start.S`; `IRQ_STATS` proves the command was serviced by the handler.
- CP `TIMESTAMP` stores are line aligned internally, so timestamps at any
  8-byte-aligned offset within a 64-byte line land in the backing store.
- gem5 functional representation of the MCU window, boot/heartbeat/mailbox,
  context state and CP status.

The **RV32I-host** integration tests cover the parts the MCU cannot: ring
publication is host-coherent since G4.3 (each CPU store into SRAM cleans and
invalidates the matching GPU L2 line before it commits, so a command appended
to a line the CP already fetched is visible without a manual
flush+invalidate, cp-abi §9.2 — `tests/soc/run_soc.sh --ring-multi` rewrites
already-fetched lines and also exercises the explicit fallback), and
`tests/cp/cp_ctx_tb.cpp` shows `reset(ctx)` aborting an in-flight CP command
without touching another context.

## 7. Explicit limitations (bring-up vs production)

- **No instruction cache / no MCU-local MMU.** Firmware executes from local
  SRAM; external instruction fetch works through the aperture but is slow and
  untested. The G4.5 IOMMU translates only the MCU aperture's *data* path, not
  instruction fetches or the SRAM bus, and remains single-stage (the G4.4
  two-stage slice is confined to the top-level graphics translator; the
  opt-in invalidation protocol can flush its IOTLB with device acknowledge
  but does not add stage-2 translation here). No
  user/kernel isolation, no MPU/PMEM, no ECC on the SRAM.
- **Preemption is at command boundaries.** The CP executes one command at a
  time and `preempt` takes effect only between commands; there is no
  mid-command abort/drain. A production GPU needs CP command-abort/drain plus
  per-context page tables and isolation (IOMMU/SMMU) on every engine's DMA
  path; only the MCU aperture has that so far.
  `reset(ctx)` aborts the CP's in-flight command, but CU/rasterizer/ROP work
  already launched for that context is not drained or reset.
- **Four hardware contexts, but no CP process isolation yet.** Each context
  has its own ring/fence/IRQ/fault/reset state. The G4.5 device IOMMU gives
  the MCU aperture PASID isolation, but the CP still fetches rings and
  descriptors by physical address and has no VMID/PASID field, so contexts
  remain a scheduling foundation, not a security boundary for CP traffic.
- **A2/A1c/A2b scheduler is priority-based with one running queue per engine
  class and bounded time-slicing.** The firmware owns eight queue descriptors,
  allocates four CP contexts and supports a graphics/compute/shared class per
  queue with one active firmware queue per class; the CP serializes one
  command at a time on its shared execution datapath (fair alternation,
  independent heads/fences, no overlapping execution claim). The A2b quantum
  preempts compute DISPATCH at workgroup boundaries (G7.7 save/restore) and
  falls back to command-boundary completion for DRAW/unsupported commands;
  the MCU path has no default mid-workgroup or mid-DRAW preemption (the
  separate host-owned opt-in A2f profile adds bounded mid-workgroup compute
  checkpoint/restore on the CP/CU path; see `cp-abi.md` §9.6.1), and paused
  queues consume
  the four CP contexts (at most four suspended queues). Still missing: true
  concurrent graphics+compute execution on separate physical engines,
  hardware completion queues, indirect command buffers inside packets, a
  general multi-job packet encoder, shared GPU MMU/TLB hierarchy, and
  per-queue hardware doorbells with full user/kernel MMIO protection (the A2b
  doorbell is a firmware-serviced MMIO latch; A2h adds a separate
  hardware-validated owner/generation doorbell table and one message interrupt
  but no per-process MMIO permission boundary; the mailbox and kernel ring
  remain additive paths). The firmware packet producer is bounded to the §4.12 job
  kinds/layouts. A2d persists bounded queue slots and scheduler
  enabled/quantum in MCU-surviving model registers (across MCU reset/reload,
  not chip power loss or flash): transient CP context bindings, observed
  head/fence/IRQ/preempt-cursor state and firmware SRAM counters still reset,
  and an in-flight or preempted queue is restored as FAULT rather than
  resumed mid-command/mid-WG. Completion records are firmware-written log
  entries in host-configured GPU memory, not a hardware completion queue,
  completion interrupt or protected DMA ring; completion config itself is not
  persisted across MCU reset. A preempt request should target a queue that has
  actually begun CP execution (the tests wait for workgroup progress): a
  request issued between firmware dispatch and the first CP scheduling cycle
  can gate the context before a pause boundary while firmware still sees the
  queue as RUNNING. A2c boot slot/counter metadata is modeled in RTL registers
  that survive MCU reset but not chip reset. A2h adds a bounded
  hardware-validated protected queue doorbell table and one message-interrupt
  vector, without per-process MMIO page permissions or multiple vectors;
  full protected per-user doorbell/multi-vector message-interrupt semantics, live update,
  power-fail/flash persistence and true graphics/compute execution overlap
  remain future work.
- **Launch spec is deliberately small.** `MCU_CMD_LAUNCH` takes one x-dimension
  grid/block pair (no 2-D/3-D dispatch, no shared-memory size, no priority)
  and submits into the current context ring. Extending the spec to the full
  DISPATCH descriptor is future work. A2b provides a firmware-serviced host
  doorbell MMIO window over the queue table; A2h adds a separate
  hardware-validated protected doorbell table and single message-interrupt
  vector (`0x24e0..0x253f`), while a full per-process protected per-ring user
  doorbell/multi-vector message-interrupt boundary remains future work.
- **Mailbox is single-outstanding; nesting is bounded and cooperative.** The
  default path polls; `IRQ_MODE` installs a real PicoRV32 IRQ handler. G7.4
  saves q0..q3, dispatches fence IRQs inside long commands at depth 2, and
  tail-chains a mailbox command that arrives during a handler without losing
  it. There is no arbitrary-depth hardware nesting (PicoRV32 holds
  `irq_active`), no shared-memory multi-slot mailbox, and no per-command
  latency bound. A trap is a fatal latched event, not a recoverable IRQ.
- **SRAM is a combinational-read `Mem` in Chisel.** Verilator-correct and
  synthesizable as distributed RAM; production should use a registered-read
  block RAM (the PicoRV32 ready handshake already supports the extra cycle).
- **gem5 MCU model does not execute RV32IC** and does not perform the aperture
  DMA read from the mailbox path (it returns an error); it models the
  firmware-visible control plane and CP status. Mailbox commands are handled
  synchronously in the SimObject, so the RTL ack-ordering race cannot occur
  there. The RTL firmware is the end-to-end implementation. The gem5 model
  also does not kick the CP ring on `DOORBELL`; it exposes the tail/head/fence
  registers. `LAUNCH` returns the explicit unsupported error in gem5 (it does
  not execute the firmware or a CP dispatch); `IRQ_MODE` reports the requested
  mode and `IRQ_STATS` returns 0 because the model processes commands
  synchronously. The host MMIO window is unchanged.
- **Idle/clock gating is a functional model, not a power domain.** G7.4
  declares idle, counts gated cycles and measures wake latency, but the
  PicoRV32 clock is not physically stopped and there is no power/thermal
  telemetry or per-context power state. The A2 power/idle service opcode
  space is a firmware-service split only. A2c verification uses a real
  SHA-256 hash gate over the update payload and persistent A/B slot flags plus
  a monotonic rollback floor, but there is no signature/public key, hardware
  root of trust, secure-boot ROM, OTP/fuse counter, flash/NVM slot store,
  live SRAM overwrite, or power-loss atomicity; slot metadata and payloads
  are modeled in RTL registers and GPU memory. There is no autonomous reset
  sequencer in firmware; per-context hang detection lives in the CP (G7.6),
  not in a scheduler-level policy.
- **G7.4 service split is a bounded single-MCU ownership model.** PM and SEC
  are independent logical service channels with separate lock/owner/auth and
  evidence, not separate processors, SRAMs or physical mailboxes; both are
  front-ended by the same MCU with flat host MMIO and no per-process page or
  hardware MPU boundary. Owner tokens are functional software-enforced
  credentials (not secrets/cryptography), counters are 8-bit wrapping, and
  `MCU_CTL.reset` clears service sessions/evidence (only the A2c slot/floor
  registers persist). G7.4 adds no signature/public key, hardware root of
  trust, live flash/NVM update or power-fail atomicity.
- **Compact instruction extension and stack budget.** The firmware core enables
  PicoRV32 `COMPRESSED_ISA=1` and builds RV32IC (`-march=rv32ic`) with linker
  relaxation (`-mrelax`) and save/restore millicode (`-msave-restore`) so the
  full SHA-256, A/B rollback, packet-producer, A2d persistence/completion and
  A2e hardware-CQ event integration control plane stays inside the 16 KiB
  private SRAM; the hand-written `start.S` uses `.option norvc` for fixed
  32-bit entry/IRQ instructions. This is an encoding/size optimization, not a
  reduction in the verification gate. `link.ld` discards the unused bare-metal
  `.eh_frame` table; the G7.5b firmware is 14,788 bytes with `.bss` end
  `0x3dd8` and 552 bytes of stack headroom below `_stack_top=0x4000`
  (the G7.5b protocol helpers stay within the existing worst-case call chain;
  SHA-256 remains the deepest frame). Persistent queue slots and completion state also fit in the existing
  1 KiB MCU MMIO window (`0x4268..0x43f4`); the A2e mirror/event block uses the
  separate `0x5000..0x50ff` range.
- **The direct `GPU_LAUNCH` doorbell** is a bring-up path for running a legacy
  kernel from firmware; it is ignored while the CP is enabled. Production
  firmware uses the CP ring.

## 8. Files

| Path | Contents |
|---|---|
| `thirdparty/picorv32/` | pinned PicoRV32 submodule (ISC) |
| `hw/src/main/scala/aurora/PicoRV32.scala` | BlackBox, `McuCpCtrl`, `McuCpStatus` |
| `hw/src/main/scala/aurora/GpuMcu.scala` | SRAM, decoder, mailbox, CP shadow, aperture adapter |
| `hw/src/main/scala/aurora/DeviceIommu.scala` | G4.5 per-PASID device IOMMU (PASID table, Sv39 wrapper, IOTLB flush, fault record) |
| `hw/src/main/scala/aurora/AuroraTop.scala` | MCU integration, arbiter port, CP ownership mux |
| `hw/src/main/scala/aurora/Host.scala` | host MCU window constants |
| `sw/gpu-fw/` | `link.ld`, `start.S`, `main.c`, `gpu_mcu.h` (IOMMU self-test, A2c SHA-256/boot/A-B/rollback and packet producer, A2d persistence/completion, A2e hardware-CQ event staging in `main.c`) |
| `scripts/build_gpu_fw.sh` | RV32IC (RV32I + compact extension) firmware build (drops unused `.eh_frame` via `link.ld` for SRAM stack headroom) |
| `sim/main.cpp` | `--gpu-fw`, `--mcu-test`, `FW` script command |
| `tests/run_gpu_mcu_sim.py` | Verilator end-to-end MCU runner; asserts every stage |
| `tests/programs/sched_grid.s` | A2 scheduler preemption two-grid compute kernel |
| `tests/run_a1c_engine_sim.py` | A1c dedicated graphics/compute engine + kernel-ring RTL system test |
| `tests/run_a2b_sched_sim.py` | A2b directed simulator-script test for mailbox quantum config, MMIO doorbells and time-slicing |
| `tests/run_a2c_fw_sim.py` | A2c directed simulator-script test for firmware-built packets, verified update, explicit/failed-boot rollback and recovery |
| `tests/run_fwpwr_sim.py` | G7.5b full-RTL differential for bounded live-update protocol steps, header/payload/verify/slot-switch power-loss recovery, tampered/downgraded/incomplete rejection, G74 SEC service evidence and legacy UPDATE_CHECK staging |
| `tests/run_copy_fw_sim.py` | A5c directed simulator-script test for firmware-built type-3 COPY/FILL packets/descriptors/lists executing through the full CP/engine path |
| `tests/run_a2d_qpersist_sim.py` | A2d directed simulator-script test for persisted queue descriptors across MCU reset/reload, device-memory completion records, invalid completion-ring faults, explicit firmware/host persist wipe and legacy path regression |
| `tests/run_a2e_hwcq_sim.py` | A2e directed simulator-script test for the host HWCQ window validation/IRQ evidence, hardware DMA-written 32/64-byte records, wipe/reconfig/abort and warm-reset cleanup |
| `tests/run_a2g_evq_sim.py` | A2g directed simulator-script test for the bounded 8-entry event FIFO order/fill/full/backpressure, firmware burst/backpressure, completion-IRQ threshold/timer coalescing and W1C/mask/clear, abort/wipe/disable/reset metadata, opt-in warm-reset persistence and legacy A2d fallback |
| `hw/src/main/scala/aurora/ProtectedDoorbell.scala` | A2h/A2h.2 hardware-protected queue doorbell table, legacy single-vector path and bounded multi-vector message-interrupt table (independent line master in `AuroraTop`, disjoint `0x24e0..0x253f` and `0x26c0..0x271f` windows) |
| `tests/protected_doorbell.py` | A2h independent Python reference model (queue/owner/generation validation, isolation, message pending/mask/ack/busy) |
| `tests/test_protected_doorbell.py` | A2h Python model unit tests (positive/negative/malformed matrices and isolated doorbell behavior) |
| `tests/run_a2h_protdoor_sim.py` | A2h full-RTL differential script: model-checked register reads and device-memory dumps, firmware IRQ -> message write, legacy A2b path isolation |
| `tests/multi_vector_irq.py` | A2h.2 independent Python model extending A2h with eight vectors, ten routed sources, per-vector counters/faults and shared-master arbitration |
| `tests/test_multi_vector_irq.py` | A2h.2 model unit tests (defaults, validation/faults, routing, gating, arbitration, busy/control and legacy coexistence) |
| `tests/run_a2h2_mvec_sim.py` | A2h.2 full-RTL differential script: model-checked MMIO reads/device-memory dumps, firmware/A2g EVQ IRQ -> vector writes, negative/fault/control matrix |
| `tests/service_split_model.py` | G7.4 independent Python model of the PM/SEC service ownership, one-shot auth, isolated counters/last/fault/auth/domain evidence and control-command semantics |
| `tests/test_service_split.py` | G7.4 Python model unit tests (reset/open default, claim/lock/auth/release, isolation/clear, query/invalid-argument and handler-failure matrix) |
| `tests/run_g74_svc_sim.py` | G7.4 full-RTL MCU/firmware differential script: model-checked mailbox replies and all 24 G74 registers, authorized power/update integration, Python `hashlib` updates and pending-slot reboot |
| `hw/src/main/scala/aurora/DmaEngine.scala` | A5d bounded asynchronous COPY/FILL/list DMA engine (independent physical line master in `AuroraTop`, host ring/CQ window, completion records/fences/IRQ/overlap counters) |
| `tests/run_dma_async_sim.py` | A5d full-RTL host-doorbell DMA test: concurrent compute overlap, byte/memmove/list dumps, completion records, negative matrix, abort/disable/wipe/reset/recovery |
| `tests/test_dma_async.py` | A5d independent Python model tests for DMA descriptor validation, execution semantics and completion records |
| `tests/iommu/` | standalone device-IOMMU Verilator TB + differential runner |
| `tests/test_iommu_model.py` | independent Python model of the PASID table and translation |
| `tests/mcu/` | G4.4.4b clean-room RV32I firmware emitter, full-RTL MCU aperture shared-MMU differential (`run_mcuio.py`) and README |
| `tests/test_mcu_shared_mmu_model.py` | independent Python model/unit tests for MCU shared tags, permission/fault/width rejection, flush/root-change and seeded random differential |
| `thirdparty/aurora-gem5/` | functional MCU model + `mcu-mailbox` smoke test |

## 9. Build and verification status

Verified in this worktree (branch `feature/qpersist`, based on `84821b4`)
with the serial, memory-capped build flow:

| Check | Result |
|---|---|
| PicoRV32 submodule pinned (`ef203c2...`, ISC) | pass |
| RV32IC firmware build (`scripts/build_gpu_fw.sh`, `-Os -mrelax -msave-restore`, unused `.eh_frame` discarded by `link.ld`) | pass, `gpu_fw.bin` = **14,788 B** on branch `feature/fwpwr` (G7.5b live-update/power-fail atomicity protocol + unchanged legacy A2c/A5c/A2g/A2d paths; 16 KiB limit; `.bss` ends at `0x3dd8`, 552-byte stack headroom; SHA-256 `4ea36f5b4a99a81fbef69ea2bb2aa7a3c036ca4c44051ac6e939af8ca6c33370`; prior A2g 14,703 B / `62515a...457417` retained) |
| Chisel compile + firtool elaboration (`scripts/build_blocks.sh` + `aurora.Generator build/rtl`) | pass, block ABI check OK (`L2 251`, `GpuMcu 215`, `CP 391`, `ROP 106`, `CU 173` ports) |
| Verilator model (`scripts/build_sim.sh`, `JOBS=2`, 28 GB `ulimit -v`, `-O0`) | pass, 439.5 s verilator walltime (2 compile jobs); see [08-build.md](08-build.md) for the `-O0` default |
| `aurora_sim --gpu-fw ... --mcu-test` | **PASS**: full 202 named stages on the A2e/A5c firmware build via CTest `mcu_fw_rtl` (**5,304.98 s** on the batch-4 merged master; earlier 4,396.49 s and 5,420.93 s runs retained; historical A2d full-run cycle reference **1,337,984 cycles**); bounded A2d-only 25-stage subset also passes |
| `python3 tests/run_gpu_mcu_sim.py` (asserts every stage) | **PASS**: 202-stage A2e-build run (all required stages present, latest batch-4 CTest 5,304.98 s wall on merged master; earlier 4,396.49 s and 5,420.93 s runs retained); historical A2d-build PASS retained |
| Directed RTL scripts (`run_a1c_engine_sim.py`, `run_a2b_sched_sim.py`, `run_a2c_fw_sim.py`, `run_a2d_qpersist_sim.py`, `run_a2e_hwcq_sim.py`, `run_a2g_evq_sim.py`, `run_a2h_protdoor_sim.py`, `run_a2h2_mvec_sim.py`, same commands wrapped by CTest `a1c_engines_rtl`/`a2b_sched_rtl`/`a2c_fw_rtl`/`a2d_qpersist_rtl`/`a2e_hwcq_rtl`/`a2g_evq_rtl`/`a2h_protdoor_rtl`/`a2h2_mvec_rtl`/`mcu_fw_rtl`) | **PASS**: historical rows retained above; current A2g-branch reruns: A2d 260,957 cycles (968.79 s), A2e 207,651 cycles (727.98 s), A2g 159,477 cycles (553.02 s); bounded A2d-only 25 stages / 261,699 cycles PASS (891.28 s); 202-stage full MCU row not rerun on the bounded A2g batch (reported honestly); CTest row definitions and SKIP-77 behavior retained (`a2g_evq_rtl`, `a2h_protdoor_rtl`, `a2h2_mvec_rtl` defined); A2h/A2h.2 full model-differential rows and firmware IRQ phases are recorded in this branch and see docs/06 §9 for exact counts/cycles |
| Host CTest (`ctest --test-dir build/vulkan -E 'sim|rtl'`) | 57 host-filtered rows on the configured A2g branch (unchanged; host C++ rows not rebuilt/rerun on the bounded A2g batch; historical batch-4 run 55 pass + `shared_mmu_unit`/`cts_deqp_api` skip, 21.76 s) |
| Python suite (`PYTHONPATH=sw:tests python3 -m unittest discover -s tests`) | **732 tests, 5 skipped, OK (7.762 s)** on the fresh A2h.2 default build, including updated host-register window disjointness/sim-constant checks, A2h.2 model tests and scope-doc checks |
| CP benches (`tests/cp/run.sh`, `run_ctx.sh`, `run_preempt.sh`, `run_vm.sh`, `run_pkt.sh`) | all PASS; A1c adds phases 12–14 to `cp_ctx_tb` (1,681 cycles) |
| A2b directed script RTL (`tests/run_a2b_sched_sim.py` / CTest `a2b_sched_rtl`) | **PASS**: `quantum=1000`, compute `slices=3`/`expiries=2`/`slice_cycles=2754`, graphics `deferred=2`/`pixels=72/72`, doorbell `accepted=2`/`invalid=3`/`faults=1` |
| A2c directed script RTL (`tests/run_a2c_fw_sim.py` / CTest `a2c_fw_rtl`) | **PASS**: 309,001 cycles, firmware-built packets=2/bytes=32, real 4-WG vecadd outputs exact, firmware-built DRAW descriptor/stream renders exact 16x16 colour buffer, SHA-256 update accepted/activated across cold firmware reload (v0x75), explicit rollback (v0x74, floor 0x75), downgrade/corrupt-payload rejected, failed-boot rollback (code 4/slot 1/source 1), recovery v0x76 active, independent Python `hashlib` digest |
| A5c firmware COPY/FILL packet-producer script RTL (`tests/run_copy_fw_sim.py` / CTest `copy_fw_rtl`) | **PASS** (A5c firmware 14,651 B, SHA-256 `85d770808303ff6dee784591eff7df60198caf4a46908e241271452b0bb3255f`): **78,510 cycles**, `jobs=3 packets=6 copy_cmds=3 list_entries=2`; job 0 builds COPY packet+descriptor and executes an overlapping unaligned memmove, job 1 builds FILL and executes odd-length unaligned word fill with phase exact, job 2 builds a mode-bit1 2-entry COPY list descriptor/packets and executes both entries; `A2C_PKT_*` jobs=3/built=6/dwords=24/last kind 3/qid 2, CP packet counters 6 packets / 18 payload dwords / 0 faults, `COPY_CMDS=3`, `COPY_BYTES_COPIED=0xBB`, `COPY_BYTES_FILLED=0x45`, list count/head/tail/bytes 2/2/2/0x7A state 3, word-exact descriptor/ring dumps. The full 202-stage `mcu_fw_rtl` and long A2c/A2d/A2e directed rows were not rerun in the A5c slice; existing A2c/A2d/A2e stages/defaults were preserved in firmware. |
| A5d bounded asynchronous COPY/FILL/list DMA RTL (`tests/run_dma_async_sim.py` / CTest `dma_async_rtl`) | **PASS**: PASS dma_async_rtl cycles=13,231, overlap_compute=422, active=3,132, completions=6, copied=0x20fd, filled=0xc9, line_reads=137, line_writes=142, list_entries=3, c1_fault=0x57/c2_fault=0x59/c4_fault=0x5d; host-doorbell physical ring, independent master/L2 path, 5-descriptor compound queue plus compute-output follow-up copy, exact completion records/fence/IRQ/counters, negative matrix (`0x57`/`0x58`/`0x59`/`0x5d`/`0x5e`), abort/disable/wipe/soft-reset/recovery; full evidence in `docs/06-verification.md` §9 and `docs/cp-abi.md` §9.14 |
| A2d directed script RTL (`tests/run_a2d_qpersist_sim.py` / CTest `a2d_qpersist_rtl`) | **PASS**: 259,629 cycles (850.01 s direct on the A2e firmware build; prior build 260,205); `PASS a2d_qpersist: cycles=259629 records=6+1 restored=5 wipe_count=2 inflight_fault=0x30002`; kernel-ring CQ config (`KCMD_CMD`/head 0x10, last QID/op 0x8ff), invalid CQ address/size (`CQ_FAULTS` 1/2, codes 1/2), exact device-memory 32-byte records for compute DISPATCH completion, DONE reset, graphics DRAW completion, bad-ring fault, 128-WG workgroup-boundary preemption and resumed completion (6 records, tail `0xc0`), 64-byte-stride rearmed packet DISPATCH completion with zero padding, persisted READY/DONE/FAULT/VM-root descriptors restored across warm reset (`valid=0x3e`, `restored=5`, QSTATE `0x126550`), firmware/host W1P wipes (`wipe_count=2`, no restore after reset), cold-reload in-flight RUNNING queue faulted (`last_fault=0x30002`, aux `0x60`), and legacy mailbox/kernel-ring/A2b/A2c paths |
| A2f mid-workgroup checkpoint/restore RTL (`tests/run_preempt_ckpt_sim.py` / CTest `a2f_wg_preempt_rtl`) | **PASS**: supported `checkpoints=3 restores=3 cycles=23055`, spill windows `0x10000`/`0x20000` with header/state/LDS dump evidence and byte-identical outputs; repeated/multi-context/reset/fault/random seeds and atomic/barrier/texture/gradient/budget rejection matrix pass; CP bench extended PASS 1,307 cycles; details docs/06 §9 |
| A2e directed script RTL (`tests/run_a2e_hwcq_sim.py` / CTest `a2e_hwcq_rtl`) | **PASS**: 207,187 cycles (677.52 s direct); `PASS a2e_hwcq: cycles=207187 records=6+1+1+1 writes=89 faults=5 aborts=1`; config faults 5 (base alignment/high/range code 1, size code 2, entry code 3) with status `0xA8`, code/source/field/addr/data, IRQ status `2` + masked line/MCU bit5, W1C keeps latch; 32-byte records 0..5 for compute completion/reset/fault/preempt/resumed completion/graphics completion (bit-exact device memory, tail `0xC0`, count/seq 6, writes 48, completion IRQ `0x1`/status `0xB3`/MCU bit5, clear→`0x13`), wipe restart (`tail 0x20`, writes 56), 64-byte reconfig record with zero padding (`STATUS=0x03`, writes 72, bit-exact), busy-wipe abort (`ABORTS=1`, no ring-state commit) then clean 64-byte restart record (`COMMITS=9`, writes 89), warm MCU reset clears every HWCQ config/state/fault/IRQ register, legacy mailbox ping passes |
| A2g directed script RTL (`tests/run_a2g_evq_sim.py` / CTest `a2g_evq_rtl`) | **PASS**: 159,477 cycles / 553.02 s direct; `PASS a2g_evq: cycles=159477 records=14+10+9 enq=16 disc=12 aborts=3 high=8 thr_hits=1 timer_cycles=2000`; bounded 8-entry FIFO host fill/drain order/high-water 5, 8-event firmware kernel-ring reset burst in order (`KCMD_CMDS=8`), 64-byte full-queue firmware backpressure (`HIGH_WATER=8`, faults 0/full rejects 0), host overfill full rejection code 7 `0x00040107` with result 7/status `0x39`/IRQ `0x3` and valid-apply recovery, threshold-4 and timer-2000 completion IRQ coalescing (`EVQ_IRQ_LAST_CYCLES=2000`, `EVQ_STATUS=0xD1`, `HWCQ_STATUS=0xB3`, W1C `0x41`/`0x13`, mask line/MCU bit5), immediate default completion and immediate fault IRQ, wipe/disable/reset abort metadata (`ABORTS=3`, `DISCARDED=12`, `ENQUEUED=16`, clean restart record, diagnostics preserved), opt-in warm-reset config persistence (`EVQ_STATUS=0x141`, post-reset record `0x171`) and default reset-clears after disabling, plus legacy A2d fallback record with HWCQ commits/status 0. |
| A2h protected queue doorbell + message-signalled interrupt (model tests, full-RTL differential, firmware IRQ -> MSI, fresh default build) | `PYTHONPATH=sw:tests python3 -m unittest tests.test_protected_doorbell tests.test_host_regs`; `python3 tests/run_a2h_protdoor_sim.py --sim build/obj_dir/aurora_sim` / CTest `a2h_protdoor_rtl` | **PASS**: `tests/protected_doorbell.py` model 7 tests + host-register window/disjointness checks PASS (18 tests, 0.163 s). Full-RTL differential **PASS** 137.94 s direct, **32,085 cycles**, `PASS a2h_protdoor_rtl: cycles=32085 checks=98 dumps=4 accepted=6 faults=34 msi_delivered=6`: all 98 register reads and four device-memory dumps match the independent model; arm/config negative matrix, isolated owner/queue/generation/tail faults with valid traffic on other queues, MSI target/data/mask/pending/coalescing/W1C-ack/busy/reserved-control faults, real 4-byte non-line-aligned memory writes with neighboring sentinels intact, and firmware boot + mailbox reply IRQ edge -> MSI write twice with A2b legacy doorbell pending/accepted remaining zero. Fresh default build ABI `L2 266 / GpuMcu 237 / CP 416 / ROP 124 / CU 236` OK, Verilator 483.550 s / 73 modules / 326 C++ files; firmware unchanged 14,703 B SHA-256 `62515a...457417`; Python 684 tests / 5 skipped; CTest row `a2h_protdoor_rtl` PASS 120.85 s; default contracts smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D 410 / L1I 306 / L2 1,064 exact. Detailed evidence in `docs/06-verification.md` §9. |
| A2h.2 bounded multi-vector message-interrupt table (model tests, full-RTL differential with firmware/A2g EVQ IRQ, negative/fault/control matrix, fresh default build) | `PYTHONPATH=sw:tests python3 -m unittest tests.test_multi_vector_irq tests.test_protected_doorbell tests.test_host_regs tests.test_scope_docs`; `python3 tests/run_a2h2_mvec_sim.py --sim build/obj_dir/aurora_sim` / CTest `a2h2_mvec_rtl` | **PASS**: model 8 new tests + existing A2h/host/scope checks (32 tests, 0.231 s). Full-RTL differential **PASS** 121.64 s direct, **34,115 cycles**, `PASS a2h2_mvec_rtl: cycles=34115 checks=152 dumps=4 mv_total=18 mv_faults=16 legacy_delivered=1`: all 152 register reads and four byte-exact device-memory dumps match `tests/multi_vector_irq.py`; covers defaults, full reserved/invalid-vector/bad-address/high-word/enable-without-address/busy fault matrix, per-queue/fault/external source routing, per-vector pending/W1C ack/delivered/state counters, mask/enable gating, deterministic lowest-vector arbitration, legacy+multi-vector shared-master coexistence, and real firmware boot + A2g HWCQ/EVQ completion IRQ + firmware mailbox reply IRQ edges writing through the external-IRQ route (data change after ack) with legacy A2b doorbell pending/accepted zero. Fresh default build `JOBS=2 scripts/build_sim.sh` ABI `L2 275 / GpuMcu 240 / CP 437 / ROP 125 / CU 238` OK, Verilator 476.262 s / 73 modules / 328 C++ files / 2,499.531 MB alloc; firmware unchanged 14,703 B SHA-256 `62515a...457417` (`.bss` end `0x3d84`, 636-byte stack headroom); Python 732 tests / 5 skipped OK; CTest configured 190 rows / 116 skip entries, targeted `a2h_protdoor_rtl` PASS 124.90 s and `a2h2_mvec_rtl` PASS 153.26 s; default contracts smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D 410 / L1I 306 / L2 1,064 exact. Detailed evidence in `docs/06-verification.md` §9. |
| G7.4 service-split ownership/access + isolated evidence (model/unit/full-RTL differential, build/regressions) | `PYTHONPATH=sw:tests python3 -m unittest tests.test_service_split tests.test_gpu_mcu tests.test_host_regs`; `python3 tests/run_g74_svc_sim.py --sim build/obj_dir/aurora_sim` / CTest `g74_svc_rtl`; `python3 tests/run_smoke_sim.py --sim build/obj_dir/aurora_sim`; `python3 tests/run_g3_sim.py --sim build/obj_dir/aurora_sim`; `PYTHONPATH=sw python3 -m unittest discover -s tests` | **PASS**: `tests/service_split_model.py` + `tests/test_service_split.py` (5 tests) and host/ABI checks pass; full-RTL differential **PASS** `cycles=115897 actions=35 reads=894 cap=0x0008a201 final_status=0x00000000 accepted=1 rejected=2 rollback_floor=0x75` (7m23.88 s direct / CTest 441.29 s), matching 35 mailbox replies and 894 G74 reads to the independent model across PM/SEC claim/lock/auth/release/query/clear, unauthorized fault isolation (no `PWR_CTL`/A2c slot/counter/domain mutation), handler failure codes, Python `hashlib` update accept/reject and pending-slot 0x75 reboot. Fresh default build block ABI `L2 275 / GpuMcu 240 / CP 437 / ROP 125 / CU 238` OK, Verilator 659.968 s / 73 modules / 328 C++ files; firmware unchanged **14,703 B** SHA-256 `62515a1eece9b4f31e75ac5085efbc8183f9647572063a8e8d1330869c457417`, `.bss` end `0x3d84` / 636-byte stack headroom; Python 731 tests / 5 skipped; CTest JSON 190 rows / 116 skip; default contracts smoke 1,018/6,138/3,066, G3 `g3_dual_mem` 297/`max_pending=2`, L1D/L1I/L2 sources untouched; legacy `a2b_sched_rtl` rerun PASS (`slice_cycles=2713`, graphics `72/72`, `accepted=2/invalid=3/faults=1`). Detailed evidence in `docs/06-verification.md` §9. |
| A1c engine RTL (`tests/run_a1c_engine_sim.py` / CTest `a1c_engines_rtl`) | **PASS** 50.35 s: real triangle DRAW + vecadd on dedicated graphics/compute engines in both submission orders, cross-engine `WAIT_OTHER`, preempt/reset isolation, wrong-engine `0x55`/reserved `0x56`, legacy shared ring; `both_pending=13251`, `switches=10`, `gfx_retired=6`, `cmp_retired=6` |
| `python3 tests/iommu/run_iommu.py` (standalone device IOMMU) | **PASS**, 150/150 requests vs. the Python model |
| `PYTHONPATH=sw python3 -m unittest tests.test_gpu_mcu tests.test_iommu_model` | pass |
| SoC build + regression modes (`scripts/build_soc.sh`, direct `aurora_soc_sim` runs) | historical G7/A1a measurements retained: `--mmu` 198,946 cycles, default 10,697, `--ring` 12,004, `--ring-multi` 231,565, `--triangle32` 108,530 |
| 202-stage MCU full run (A5c firmware) + combined default contracts | `ctest --test-dir build/vulkan -R '^mcu_fw_rtl$'`; `python3 tests/run_smoke_sim.py --sim build/obj_dir/aurora_sim`; `python3 tests/run_g3_sim.py --sim build/obj_dir/aurora_sim`; `ctest --test-dir build/vulkan -E 'sim|rtl'`; `ctest --test-dir build/vulkan --show-only=json-v1`; `PYTHONPATH=sw python3 -m unittest discover -s tests` | PASS: CTest `mcu_fw_rtl` **5,304.98 s** (all 202 named stages on the 14,651-byte A5c firmware in batch-4 merged master; earlier 4,396.49 s batch-3 run retained); host CTest 57 rows: 55 pass + 2 skip (`shared_mmu_unit`, `cts_deqp_api`) in 21.76 s; Python 583 tests / 5 skipped in 7.50 s; CTest json **145 rows / 86 skip**; smoke 1,018/6,138/3,066 cycles, G3 297 grid cycles / `max_pending=2`, 9-kernel coalescer, CP unit/VM, L1D 410 and L1I 306 cycles all PASS. |
| gem5 functional MCU model | not rebuilt/run; the new A2e host window/event block and hardware-CQ IRQ evidence are RTL/firmware only. The RTL test above is the end-to-end reference. |
| G4.4 continuation device-IOMMU invalidation/ack | `AURORA_TLB_INV=1 JOBS=2 scripts/build_sim.sh`; `python3 tests/iommu/run_iommu.py`; `python3 tests/run_tlb_inv_sim.py --sim build/obj_dir_tlb_inv/aurora_sim`; `PYTHONPATH=sw:tests python3 -m unittest tests.test_tlb_invalidation_model tests.test_host_regs` | **PASS**: `GpuMcuIO` adds `iommuInvAll`/`iommuInvPasid`/`iommuInvPasidVal`/`iommuInvAck` and `DeviceIommu` adds one-cycle `flushAck` after flush/flushPasid/table-load; opt-in ABI `L2 266 / GpuMcu 237 / CP 416 / ROP 117 / CU 236` OK; standalone device IOMMU 150/150 requests still match; full-RTL protocol test completes only after device-IOMMU ack (30,994 cycles, 14 completions, 5 timeouts, 12 fault events, epoch `0x04010c0c`, concurrent two-stage DRAW healthy); MCU `IOMMU_*` register ABI and firmware unchanged. |

The 202 stages include the nine G4.5 `mcu-iommu-*` stages (boot self-test
bitmap, live status, remapped/read-only IOVA reads, contained fault
code/address, clear), the G7 two-context group (`ctx1`
config/doorbell/fence/head/timestamp, `ctx-count`/`ctx-state`, `ctx0`
switch/head/fence), the firmware-built `DISPATCH`, the original IRQ-mode
group, and the G7.4 groups:

- nested IRQ: `mcu-irq-nested-hold` (a second command posted during an active
  handler survives), `mcu-irq-nested-ping` (tail-chained reply),
  `mcu-irq-pending-nest`, `mcu-irq-nested-launch`/`-output` (fence IRQ
  serviced at depth 2 during LAUNCH, 32 output words still exact),
  `mcu-irq-nest-max` (>=2), `mcu-irq-nested-total`, `mcu-irq-order`,
  `mcu-irq-lost` (0) and `mcu-irq-no-trap`;
- idle/wake: `mcu-idle-enter`, `-count`, `-cycles` (counter advances while
  idle), `-cp-mask` (no CP busy), `-wake-ping`/`-wake-count`, `-latency`
  (`WAKE_LAT_MAX` nonzero and bounded), `-wake-doorbell` and
  `-wake-doorbell-count`, `-disabled`, `-final-counters`;
- safe boot: `mcu-boot-info`, `mcu-update-bad` (bad magic rejected),
  `mcu-update-good` (length/checksum accepted) and `mcu-update-status`;
- A1c kernel command-interface ring: `mcu-kcmd-config`,
  `mcu-kcmd-bad-ring-cfg`, `mcu-kcmd-bad-doorbell`, `mcu-kcmd-doorbell`,
  `mcu-kcmd-ring-drain`, `mcu-kcmd-queues-ready`, `mcu-kcmd-parallel-done`,
  `mcu-kcmd-parallel-output`, `mcu-kcmd-bad-engine`, `mcu-kcmd-fault-recovery`,
  `mcu-kcmd-bad-ring`, `mcu-kcmd-bad-vm`, `mcu-kcmd-bad-perm`,
  `mcu-kcmd-enable-ops`, `mcu-kcmd-query-status`, `mcu-kcmd-reset`,
  `mcu-kcmd-preempt-running`, `mcu-kcmd-preempt-paused`, `mcu-kcmd-preempt-reset`
  (control-ring configure/doorbell/drain, engine-class queue config with real
  vecadd/TIMESTAMP/FENCE, precise `KCMD_ERR_ENGINE/RING/VM/PERM` faults and
  repair/clear-fault recovery, enable/disable/query/reset/preempt ops and
  legacy direct-ring regression);
- A2b time-slice quantum + host doorbell MMIO: `mcu-a2b-init`,
  `mcu-a2b-db-config`, `mcu-a2b-db-unmapped`, `mcu-a2b-db-owner`,
  `mcu-a2b-db-engine`, `mcu-a2b-db-fault`, `mcu-a2b-db-reserved`,
  `mcu-a2b-db-disabled`, `mcu-a2b-db-accepted`, `mcu-a2b-db-state`,
  `mcu-a2b-ts-ready`, `mcu-a2b-quantum-config`, `mcu-a2b-timeslice-done`
  (two equal-priority compute queues armed via the MMIO doorbell window with
  real multi-WG DISPATCHes time-sliced under a 1,000-cycle quantum, word-exact
  outputs and bounded slice/preempt cycle evidence), and
  `mcu-a2b-graphics-fallback` (two real triangle DRAWs pause at command
  boundaries with deferred/unsupported preemption evidence and exact colour
  buffers);
- A2 queue scheduler: `mcu-sched-init`, `mcu-sched-bad-desc` (validation
  reject), `mcu-sched-q0/q1-config` + `-doorbell`, `mcu-sched-ready`,
  `mcu-sched-priority-enable`/`-done`/`-order` (priority-3 queue dispatched
  before priority-1 despite doorbell order; `SCHED_ORDER` log),
  `mcu-sched-fence-irq` (both queues record fence ack `0x51`/`0x52` and
  fence IRQ bit), `mcu-sched-priority-output` (32/32 real vecadd words),
  `mcu-sched-packet-mode`/`-done` (descriptor selects packet framing; packet
  NOP/FENCE/TIMESTAMP executes and packet counters advance),
  `mcu-sched-preempt-running`/`-launched`/`-request`/`-paused` (128-WG compute
  grid pauses at a workgroup boundary with saved cursor and bounded CP drain
  cycles), `mcu-sched-preempt-paused-output`/`-b-output`/`-resume`/
  `-resumed` (16-WG second grid runs while the first is paused; explicit
  resume completes the first and both outputs are word-exact),
  `mcu-sched-fault-isolated`/`-reset` (bad-ring queue faults `0x40`, the good
  queue still completes, reset clears only the faulted queue),
  `mcu-sched-legacy-doorbell`/`-direct`/`-regression` (legacy direct CP ring
  still works with scheduler disabled), and `mcu-svc-*` (power/idle and
  boot/update service opcode spaces);
- A2c firmware packet producer + verified boot/update rollback:
  `mcu-a2c-pkt-control-job`/`-ring-hdr`/`-ring-ts`/`-ring-fence`/`-done`
  (firmware-built NOP/TIMESTAMP/FENCE stream, ring memory evidence,
  timestamp/fence, CP packet counters and PKT_HEAD), `mcu-a2c-pkt-dispatch-*`
  (firmware-built DISPATCH descriptor and packets execute real vecadd 32/32),
  `mcu-a2c-boot-pending`/`-hash-evidence`
  (persistent slot B metadata/digest), `mcu-a2c-reboot-ready`/
  `-update-applied` (SHA-256 boot re-verification applies version 0x75 and
  raises the floor), `mcu-a2c-explicit-rollback`, `-downgrade-rejected`,
  `-bad-payload`, `-stage-076`, `-boot-failed-reboot`/`-boot-rollback`
  (tampered pending payload rejected at boot with rollback to slot A),
  `-rollback-none`, `-rollback-ping`, and `-recovery-update`/`-ping`
  (fresh valid 0x76 update is accepted after rollback and the control plane
  keeps responding);
- A2d queue-state persistence + device-memory completion records:
  `mcu-a2d-cq-bad-addr`/`-size`/`-entry` (invalid completion-ring config
  codes/evidence), `mcu-a2d-cq-config` (valid config evidence),
  `mcu-a2d-q0-complete`/`mcu-a2d-cq-record-complete`/`-reset` (real vecadd
  DISPATCH completion record and DONE-queue reset record),
  `mcu-a2d-cq-record-fault`/`-preempt`/`-resumed` (fault record for bad ring,
  workgroup-boundary preemption record and resumed completion record with
  word-exact 128-WG grid), `mcu-a2d-persist-valid`/`-reboot`/`-restore`/
  `-ready-queue`/`-vm-queue`/`-fault-queue` (slot mask, persisted meta/fields
  and restore counters across warm MCU reboot), `mcu-a2d-rearm-done`
  (restored READY queue re-runs timestamp/fence and writes completion record),
  `mcu-a2d-persist-wipe`/`-host-wipe`/`-wipe-reboot` (firmware and host W1P
  wipe clear slots and restore nothing), `mcu-a2d-inflight-reboot`/`-fault`/
  `-meta`/`-query` (RUNNING queue at reset restored as persisted FAULT with
  `MCU_QUEUE_FAULT_RESTORE=0x60` and restore-fault evidence), and
  `mcu-a2d-final-ping`;
- A2e hardware completion-queue directed coverage (`tests/run_a2e_hwcq_sim.py`
  / CTest `a2e_hwcq_rtl`) is a separate simulator-script row (not part of the
  202-stage firmware test): host window config faults/IRQ, real compute/
  graphics/fault/preempt/reset records through the hardware DMA path, exact
  32/64-byte dumps, wipe/reconfig/busy-abort and warm-reset cleanup.

The priority/dispatch launch executes 32 threads of the `vecadd` kernel
(`C[i] = A[i] + B[i] = 100 + 2*i`, `C[0] = 0x64`); the preempt stage uses
`tests/programs/sched_grid.s` (128-WG grid A at `0x10000`, 16-WG grid B at
`0x18000`) and checks all 4608 output words. The wall time is dominated by the
`-O0` Verilator model for the long MCU run, not by the firmware.

### 9.1 Defects found by the end-to-end test

These are real control-path bugs, found by enabling the full sequence rather
than stopping at the heartbeat:

1. **Mailbox ack/reply race.** The firmware acknowledged `MBOX_IN` *after*
   `respond()`. The host could see the reply, post its next command, and then
   the late ack cleared the new command's valid bit: the MCU stayed alive and
   heartbeating while the host timed out. Fix: consume the command
   (`MBOX_IN_ACK`) before executing it (single-outstanding host contract).
2. **MCU aperture word read.** The aperture adapter sent the unaligned word
   address on the 64-byte-line memory port and then selected `addr[5:2]` from
   the response. Reads at +4/+12 of a descriptor line returned the word at
   +8/+16, so the ring size and fence sequence read as zero and the CP faulted
   with `0x42` (`BadConfig`). Fix: align the line address down and select the
   requested word from the line (`extPaddrLine` + `extWord`).
3. **CP TIMESTAMP line write.** `TIMESTAMP` also sent the unaligned payload
   address with in-line strobes, so a timestamp at `+8` landed at `+16` in the
   backing store. This was caught by the second ring's timestamp at `0x2408`.
   Fix: issue the 64-byte-aligned line address in `CommandProcessor.sTimestamp`.
4. **IOMMU self-test PTE edit while MEM_BASE was remapped.** The flush-by-PASID
   stage warmed the read-only translation, then wrote the new leaf PTE through
   the aperture while `MEM_BASE` was still `0x4000_0000`, so the PTE store
   targeted the (unmapped) `0x4000_6008` and was dropped; the retried store
   still hit the old read-only TLB entry. The self-test bitmap came back
   `0x7f` instead of `0xff`. Fix: switch `MEM_BASE` back to 0 for the PTE edit
   (and to the remapped window only for the device accesses), then flush and
   retry. This is exactly the kind of table-update ordering the shootdown test
   is meant to catch.

Commands used (one heavy build at a time; `build_sim.sh` applies the memory
cap):

```sh
# toolchain
source scripts/env.sh

# firmware
scripts/build_gpu_fw.sh

# Chisel compile + elaborate + Verilator (JOBS=2; capped at 28 GB, serial)
JOBS=2 scripts/build_sim.sh
./build/obj_dir/aurora_sim --gpu-fw build/gpu-fw/gpu_fw.bin --mcu-test

# Python end-to-end + static
python3 tests/run_gpu_mcu_sim.py
PYTHONPATH=sw python3 -m unittest tests.test_gpu_mcu
```

## 12. G7.4 completion additions: NVM/root-of-trust model, extended services/telemetry and multi-ring CQ DMA

**Bounded NVM/live-flash/root-of-trust persistence model (S7.3).**
`tests/nvm_flash_model.py` models two persistent flash slots at word
granularity with explicit torn-write injection (partial last word/masked byte
writes), chip power-cut injection at any metadata word, a signed manifest
format (`GPUS` magic, payload at +128 bytes, SHA-256 payload digest at words
8..15, 72-byte header prefix signature at words 18..25 with fixed root anchor
words 16..17, floor_min < version and anti-rollback floor), and boot recovery:
committed candidates activate/raise the floor, prepared/payload/verified
incomplete candidates are discarded with deterministic statuses, and valid
signed candidates are re-verified against payload/hash/floor before boot.
`tests/run_g73_nvm_sim.py` drives the real MCU firmware full-RTL update path
with a committed slot followed by a warm firmware reload (power loss before
activation: boot RECOVERED, active slot B version 0x75, floor 0x75), then a
downgrade manifest rejected BAD_VERSION with exact counters/evidence. Honest
limits: the RTL persistent state is MCU-surviving slot/floor registers, not a
real flash cell array; torn-write and asymmetric-style signature verification
are bounded model gates (firmware performs SHA-256 digest verification and
slot/floor persistence; no secure-boot ROM, key store or flash DMA engine).

**Extended service split (NVM/TELEM), hardware NVM erase/info and telemetry
query (S7.5).** `GpuMcu.scala` extends the front-end service table to four
logical channels without changing the legacy G74 window or capability value
(`0x0008a201`). Extended control opcodes `0x85..0x8a` manage services 2 (NVM)
and 3 (TELEM) with the same ownership, one-shot auth, query/clear and isolated
counters/fault evidence contract; `0x8a` reports extended capability
`0x00000301`. Service-space opcodes `0x90` NVM_ERASE / `0x91` NVM_INFO and
`0xa0` TELEM_QUERY are served at the front-end without waking firmware:
NVM_ERASE clears only the inactive slot (active/out-of-range rejects 13),
NVM_INFO returns active slot/version/floor/status, slot flags/versions/lengths/
addresses; TELEM_QUERY returns deterministic boot/update/rollback and power
fields (field 0 bootInfo/bootCount, 1 rollback/update counters, 2 downgrade/
last status/version/fault, 3 `PWR_CTL` low 16). Unauthorized calls are
rejected with code 5 and recorded on that service only; reset clears sessions.
Honest limits: logical channels share one MCU/flat-MMIO front-end, counters
wrap at 8 bits, no per-service hardware protection domain/MPU/cryptographic
credentials; telemetry is deterministic hardware register evidence, not a
general tracing/perf transport.

**Scatter-gather multi-ring hardware CQ writer/DMA (S7.4).** The top-only
`ProtectedDoorbell` engine adds the disjoint `CQ_*` window
`0x2b40..0x2b7f` (16 registers; cap `0x00108401`: v1, 4 rings, max 8 dwords,
max 16 SG entries) sharing the existing 64-byte-line master (priority legacy
A2H > multi-vector > CQ, CQ only starts while the other engines are idle; a
disabled CQ leaves every default cycle contract unchanged). Four independent
power-of-two rings (64 B..64 KiB, base 64-byte aligned < 0x10000000) consume
contiguous 32-byte SG entries in device memory (`w0`: ring[1:0], words[15:8]
1..8, IRQ bit16, ABORT bit17, reserved bits zero; `w1,w4..w7` reserved zero;
`w2/w3` 64-bit source address, 4-byte aligned < 0x10000000). Strict SG order
is preserved; each entry DMA-copies source dwords to the selected ring tail
with real 64-byte line reads/writes, updates per-ring tail/record count,
per-ring sticky IRQ pending and last-ring/latency evidence. Faults (reserved,
ring config, SG address, entry, source, overflow/backpressure, busy, disabled,
fault-latched) latch exact code/source/ring/detail/address/data and stop at
the entry boundary leaving the committed prefix; overflow sets per-ring full;
W1P selected/all wipe and reset isolate rings/config/evidence; abort/ABORT flag
stops after the current entry with aborted status. `tests/multi_ring_cq.py`
is the independent model; `tests/test_multi_ring_cq.py` covers defaults,
fault/control matrix, independent ring ordering, IRQ/abort/overflow, isolation
and reset; `tests/run_cq_sg_sim.py` is the exact model/RTL differential
(register reads + byte-exact L2-flushed dumps; latency field separately
bounded/nonzero). Honest limits: four rings with no consumer-head freeing
(tail is a bounded producer buffer; overflow faults loudly), 32-byte SG
entries limited to 8 dwords, 16-bit submitted/latency fields, fixed priority
sharing with A2H/MSI-X, no write-combining/atomic record tagging/IOMMU
translation on the CQ master (physical addresses only).

**Scoped mid-DRAW graphics checkpoint boundary (S7.5).** `DrawEngine` exposes
`preemptReq`/`gfxBoundary`; when a preempt is requested while a DRAW is before
the fragment stage, the engine stops at the raster-complete boundary (or
after the optional early-Z pass) before launching FS, returning the saved
fragment-stage cursor (`phase=pFs`, launchCount, fragCount). `CommandProcessor`
latches the saved descriptor/cursor, sets `CP_CTX_PREEMPT_STATUS` bit5 (graphics
checkpoint) and pauses the context; clearing via `CP_CTX_RESUME` resumes
directly at the fragment stage and retires the original DRAW/FENCE. No state
is saved mid-vertex-raster or mid-ROP; preempt during FS/ROP keeps the existing
command-boundary deferred/unsupported behavior, loudly reported. Full-RTL
`tests/run_preempt_gfx_sim.py` compares uninterrupted and preempt/resume 16x16
triangle colour byte-exact and checks status bit5/drain/head/fence evidence.

## 13. Batch-15 residual driver firmware mailbox runtime path (G7.5)

No firmware source, binary, opcode, wire format or MMIO window changed. The
unchanged RV32IC image remains **14,788 B** with SHA-256
`4ea36f5b4a99a81fbef69ea2bb2aa7a3c036ca4c44051ac6e939af8ca6c33370`, and the
existing firmware boot/mailbox contract (`docs/11-gpu-mcu.md` §4) is reused.
The bounded userspace shim (`sw/driver/src/aurora_shim_sim.c`) now has a real
firmware mailbox path: `AURORA_IOCTL_FW_QUERY` (v3 additive request `0xf0`)
maps selectors to existing MCU mailbox opcodes `0x01` PING, `0x02` HEARTBEAT,
`0x1d` BOOT_INFO, `0x19` IRQ_STATS, `0x43` SCHED_QUERY and `0x83` SVC_QUERY;
`AURORA_IOCTL_FW_UPDATE_VALIDATE` (`0xf1`) validates a device-image `GPUF`
header/payload through existing firmware opcode `0x61` (`SVC_UPDATE_CHECK`)
using the firmware's SHA-256 implementation. The Verilator transport invokes
the simulator with `--gpu-fw` (path from `AURORA_GPU_FW` or default
`build/gpu-fw/gpu_fw.bin`), waits for the MCU status ready bit and parses the
existing `MB` reply/status line; the deterministic mock models the same
selector/header/SHA-256 results for host unit tests.

Positive/negative coverage: mock suite checks PING/HEARTBEAT/BOOT_INFO/
IRQ_STATS/SCHED/SERVICE mapping, initial values (`BOOT_INFO 0x74`, IRQ 0,
SCHED state `0xF0`, SEC domain `0x7474`), invalid selector/arg ranges, valid
0x75 header/payload SHA-256 acceptance (`reply 0x00040074`, status 0), plus
tampered payload `BAD_HASH` (4), bad magic (1), reserved header word (8), bad
checksum (3), downgrade `0x74` `BAD_VERSION` (5), zero/oversized length (2),
unaligned/out-of-image address, ABI version/size/reserved rejects. Real-RTL
integration additionally boots the unchanged firmware and checks one real
service query plus valid and tampered update validation through the shim, and
confirms the Verilator transport still rejects unwired v3 `NVM`/`CQ`/`SVC`
requests with `NOSYS` and does not advertise their capabilities.

Honest limits: each `FW_QUERY`/`FW_UPDATE_VALIDATE` call starts a fresh
simulator/firmware process, so mailbox/session/auth state does not persist
across ioctl calls; the transport is synchronous and has no async IRQ wait.
`FW_UPDATE_VALIDATE` is validation-only (it never commits or activates a
slot), and update protocol/power-fail persistence remains the directed
`fwpwr_rtl`/`g73_nvm_rtl` evidence. `NVM`/`CQ`/`SVC` v3 ioctls remain
mock-only and are explicitly deferred to the directed full-RTL differentials;
there is no real flash/ECC/wear/brownout media, asymmetric key store,
fuse/OTP/measured boot, production secure boot ROM or kernel/DRM interface.
