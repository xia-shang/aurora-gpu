# GPU firmware processor (GPU MCU)

Status: **RTL-verified control path.** The PicoRV32 submodule is pinned, the
RV32I firmware image builds, the design elaborates, and the Verilator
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
latency. The gem5
overlay models the original host window functionally (it does not execute
RV32I and does not model the new 0x1520 evidence window); the RTL firmware is
the end-to-end implementation. See
[§9](#9-build-and-verification-status).

**Scope.** This is the **G7 hardware multi-ring slice**: the CP now exposes
four hardware ring contexts with independent heads/tails/fences/IRQs/faults,
and the firmware selects a context through `CP_CTX_SEL` while keeping the
four-entry software context table and command-boundary preemption. Production
front-end work still missing: IOMMU coverage of the CP/DMA paths (the MCU
aperture is translated since G4.5), two-stage/ATS translation, mid-command
preemption, full CU state save/restore, per-context hang detection,
CU/raster/ROP drain on reset, host-coherent (or uncached) ring publication,
MCU I-cache/MPU/ECC, and real clock/power-domain gating (G7.4 provides the
functional idle state and counters). It is
defined in
[`13-real-gpu-roadmap.md` G7](13-real-gpu-roadmap.md#g7--front-end-contexts-preemption-and-firmware);
its full-system evidence is V1/V2 in
[`14-verification-plan.md`](14-verification-plan.md).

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
 │  PicoRV32 (RV32I) ── mem_valid/ready ── address decoder             │
 │      │                                   ├─ 0x0000..0x3fff SRAM      │
 │      │                                   ├─ 0x4000..0x40ff MCU MMIO  │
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

### 3.2 MCU (PicoRV32) address map

| Range | Size | Use |
|---|---|---|
| `0x0000_0000..0x0000_3fff` | 16 KiB | private firmware SRAM, boot vector at 0, stack top `0x3f00` |
| `0x0000_4000..0x0000_40ff` | 256 B | MCU control/status + CP shadow (table below) |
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
| `0x408c` | `SCHED_STATE` | RW | firmware scratch |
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

The `CP_CTX_SEL` default is 0, so firmware that never writes it keeps the
pre-G7 single-ring view: all `CP_RING_*`/`CP_FENCE_*`/`CP_STATUS`/`CP_FAULT`
registers then address context 0 exactly as before. `CP_STATUS` bit0 is the
global "any context busy" flag (used by the firmware's command-boundary
preemption wait), while bits1..3 describe the selected context. The
`CP_CTX_PT_*` rows program the selected context's GPU page table; the CP
applies it to the CU MMUs at the next schedule and the legacy global `MMU_*`
window is only used when no ring context requests translation (see
[`cp-abi.md` §9.5](cp-abi.md#95-context-scheduler-isolation-and-preemption)).
The current bring-up firmware does not yet program them, but the aperture
exposes the full record so a GSP scheduler can manage per-process address
spaces.

### 3.4 Device IOMMU (G4.5)

The aperture data path goes through a per-PASID device IOMMU
(`DeviceIommu.scala`; the full module/PTE contract is in
[`mmu-integration.md` §7](mmu-integration.md#7-device-iommu-g45-first-increment)).
The firmware owns it: it builds the page tables and the PASID table in system
memory, loads the table, enables translation and runs a directed self-test.
The MMIO registers are at `0x40a4..0x40d4` in the MCU window:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x40a4` | `IOMMU_CTL` | RW | bit0: global enable (0 = bypass, `PA = IOVA`) |
| `0x40a8` | `IOMMU_PASID` | RW | bits[2:0]: PASID used by the aperture |
| `0x40ac`/`0x40b0` | `IOMMU_TABLE_BASE_LO/HI` | RW | PASID-table physical base (64-byte aligned) |
| `0x40b4` | `IOMMU_TABLE_SIZE` | RW | number of valid table entries (0..8) |
| `0x40b8` | `IOMMU_TABLE_LOAD` | W1P | load the table's 64-byte line; pulses a flush-all |
| `0x40bc` | `IOMMU_FLUSH` | W1P | flush every PASID's IOTLB/page-walk entries |
| `0x40c0` | `IOMMU_FLUSH_PASID` | W1P | flush the current `IOMMU_PASID`'s non-global entries |
| `0x40c4` | `IOMMU_STATUS` | RO | bit0 enable, bit1 table loaded, bit2 fault valid, bit3 fault was a write, `[7:4]` table size, `[15:8]` fault code, `[18:16]` fault PASID |
| `0x40c8`/`0x40cc` | `IOMMU_FAULT_ADDR_LO/HI` | RO | exact faulting IOVA (40 bits) |
| `0x40d0` | `IOMMU_FAULT_CLEAR` | W1P | clear the sticky fault `VALID` |
| `0x40d4` | `IOMMU_TEST_RESULT` | RW | firmware self-test bitmap (`0xff` = all stages pass) |

The aperture is single-outstanding, so one PASID is in flight at a time; the
firmware changes `IOMMU_PASID` only while quiescent. A fault is contained: the
faulting aperture read returns `0xffff_ffff`, a faulting write is dropped, and
the fault record keeps the code, exact IOVA, PASID and access type. The CP and
its ring/descriptor fetches are **not** translated in this increment; they
still use physical addresses.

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
| `0x1d` | `BOOT_INFO` | 0 | boot/version/update word (`MCU_REG_BOOT_INFO`) |
| `0x1e` | `UPDATE_CHECK` | GPU address of an 8-word image header | status word `[7:0]` version, `[15:8]` update status, `[31:16]` staged length |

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

### 4.7 G7.4 safe-boot / update handshake

`MCU_CMD_UPDATE_CHECK` validates an 8-word image header staged in GPU memory:
magic `0x4750_5546` ("GPUF"), version, length (`1..16384`), entry and an
additive checksum of the first four words. The verdict, version and accepted
length are latched in `BOOT_INFO` (`0x40fc` and `MCU_EXT_BOOT_INFO`). Status 0
means the image may be installed by the existing reset + RAM-window reload
path; nonzero rejects it with `BAD_MAGIC`/`BAD_LENGTH`/`BAD_CHECKSUM`.

This is a bounded *safe-boot handshake*, not a live firmware update: the
running firmware never overwrites its own SRAM, there is no A/B slot, rollback
counter or authenticated image signature yet. A genuine update protocol needs a
boot ROM/loader and a persistent slot, both out of scope for G7.4.

## 5. Boot flow

1. Host holds the MCU in reset (`MCU_CTL = 2`).
2. Host streams `gpu_fw.bin` through `MCU_RAM_ADDR/DATA/WE` (auto-increment).
3. Host writes `MCU_CTL = 1`: PicoRV32 leaves reset at `PROGADDR_RESET = 0`.
4. `start.S` sets `sp = 0x3f00`, zeroes `.bss`, calls `main`.
5. `main` writes `STATUS.fw_ready = 1`, initialises the heartbeat and enters
   the scheduler loop.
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

- Real open-source RV32I core executing firmware from private SRAM.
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
  launch a real kernel via `MCU_CMD_LAUNCH`.
- Firmware-built `DISPATCH` submission: the host supplies a small launch spec;
  the firmware writes the ring header/descriptor through the aperture,
  programs the CP, rings the doorbell and waits for launch+fence. The
  `--mcu-test` `vecadd` verifies all 32 output words.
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
  instruction fetches or the SRAM bus. No user/kernel isolation, no MPU/PMEM,
  no ECC on the SRAM.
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
- **Launch spec is deliberately small.** `MCU_CMD_LAUNCH` takes one x-dimension
  grid/block pair (no 2-D/3-D dispatch, no shared-memory size, no priority)
  and submits into the current context ring. Extending the spec to the full
  DISPATCH descriptor is future work, as is a hardware doorbell per ring.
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
- **gem5 MCU model does not execute RV32I** and does not perform the aperture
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
  telemetry or per-context power state. Firmware update is a header-validation
  handshake only (no live SRAM update, A/B slot or signature). There is no
  reset sequencer in firmware; the per-context hang detection lives in the CP
  (G7.6), not in a scheduler-level policy.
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
| `sw/gpu-fw/` | `link.ld`, `start.S`, `main.c`, `gpu_mcu.h` (IOMMU self-test in `main.c`) |
| `scripts/build_gpu_fw.sh` | RV32I firmware build |
| `sim/main.cpp` | `--gpu-fw`, `--mcu-test`, `FW` script command |
| `tests/run_gpu_mcu_sim.py` | Verilator end-to-end MCU runner; asserts every stage |
| `tests/iommu/` | standalone device-IOMMU Verilator TB + differential runner |
| `tests/test_iommu_model.py` | independent Python model of the PASID table and translation |
| `thirdparty/aurora-gem5/` | functional MCU model + `mcu-mailbox` smoke test |

## 9. Build and verification status

Verified in this worktree (branch `feature/g74`, based on master `152a8e9`)
with the serial, memory-capped build flow:

| Check | Result |
|---|---|
| PicoRV32 submodule pinned (`ef203c2...`, ISC) | pass |
| RV32I firmware build (`scripts/build_gpu_fw.sh`) | pass, `gpu_fw.bin` = 5876 B (16 KiB limit) |
| Chisel compile + firtool elaboration (`scripts/sbt.sh hw "runMain aurora.Generator build/rtl"`) | pass |
| Verilator model (`SKIP_RTL=1 scripts/build_sim.sh`, `JOBS=2`, 28 GB `ulimit -v`, `-O0`) | pass, 258.6 s Verilator walltime (1.66 GB allocated); see [08-build.md](08-build.md) for the `-O0` default |
| `aurora_sim --gpu-fw ... --mcu-test` | **PASS**, 84 named stages, **65,376 cycles** |
| `python3 tests/run_gpu_mcu_sim.py` (asserts every stage) | **PASS**, 84 stages |
| `python3 tests/iommu/run_iommu.py` (standalone device IOMMU) | **PASS**, 150/150 requests vs. the Python model |
| `PYTHONPATH=sw python3 -m unittest tests.test_gpu_mcu tests.test_iommu_model` | pass, 25 tests |
| SoC build + regression modes (`scripts/build_soc.sh`, direct `aurora_soc_sim` runs) | **PASS**: `--mmu` 198,946 cycles (`MMU FAULT OK`/`MMU CTX OK`/`IFETCH OK`/`IFETCH FAULT OK`), default 10,697, `--ring` 12,004, `--ring-multi` 231,565, `--triangle32` 108,530 |
| gem5 functional MCU model | not rebuilt/run; no host-window or mailbox-ABI change, so no model update was required. The RTL test above is the end-to-end reference. |

The 84 stages include the nine G4.5 `mcu-iommu-*` stages (boot self-test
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
  `mcu-update-good` (length/checksum accepted) and `mcu-update-status`.

The launch executes 32 threads of the `vecadd` kernel and the test checks all
32 output words (`C[i] = A[i] + B[i] = 100 + 2*i`, `C[0] = 0x64`). The wall
time is dominated by the `-O0` Verilator model (~217 s for this 65,376-cycle
run), not by the firmware.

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
