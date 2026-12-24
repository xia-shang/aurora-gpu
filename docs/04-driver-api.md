# Aurora GPU — Driver API (`libaurora`)
Status: **the ring/command-processor ABI, a user-space library and a bounded
kernel/driver ioctl ABI header + userspace submission shim are implemented**.
The CP, DrawEngine and 16-byte ring are in the RTL (`docs/cp-abi.md`);
`libaurora` has a mock and a Verilator-simulator backend
(`docs/driver-impl.md`). G7.5a adds the versioned bounded ioctl UAPI header
(`sw/driver/include/aurora_ioctl.h`) and a userspace shim
(`sw/driver/include/aurora_shim.h`, `sw/driver/src/`) with mock and Verilator
transports; G7.5c extends it additively to **ABI version 2** with bounded
buffer objects (BO alloc/free/query/export metadata), CPU mmap offset/size
bounds and per-context Sv39 VM bind/unbind/query mapped onto the existing
CP-VM (`CP_CTX_PT_*`, `CP_VM_FLUSH*`) and L2 policy registers. Both are
validated by host/unit and real-RTL tests
([`docs/driver-ioctl.md`](driver-ioctl.md)). The §2/§7 sketch remains a target
shape for additional ioctls (real kernel BO/VM backing, asynchronous wait);
the active host direction is SoC/UMA. The implemented C API differs from the
target sketch below — use `docs/driver-impl.md` for the `libaurora` functions
and `docs/driver-ioctl.md` for the bounded ioctl contract.

**Production note.** The current driver is a **bring-up** user-space library
with **no kernel module, DRM, `/dev/aurora` ioctl entry or hardware
page-table root allocation by an OS kernel**. G7.5 adds a user-space
**context/VM/queue/timeline ABI** (opaque context handles, ASID/VMID,
per-context GPU virtual-address maps, hardware queues, sequence fences,
per-context fault/reset query) and the bounded clean-room **ioctl ABI +
submission shim** maps its context, queue/ring, fence, protected doorbell and
single-vector MSI operations onto the existing CP context bank and A2h
ProtectedDoorbell registers (or the documented MCU mailbox equivalents),
while G7.5c's shim builds bounded BO/CPU-mmap metadata and Sv39 page tables in
the flat device image and programs the existing per-context CP-VM and L2
policy registers. The additive v3 surface adds process-domain policy masks,
A2H_MV multi-vector MSI-X routing/ack/query wired to the existing hardware
window, and a bounded firmware mailbox/update-validation path over existing
MCU opcodes; unwired NVM/CQ/SVC v3 ioctls remain mock-only and reject
`NOSYS` on the Verilator transport. The mock backend enforces the bounded
context/queue/fence/doorbell/MSI/BO/VM/process/MSIX/FW state
deterministically and the Verilator transport validates real RTL
vecadd/triangle submissions, translated CP-VM same-VA isolation/fault/rebind
flows and hardware A2H_MV routing. Those are G7
requirements in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#g7--front-end-contexts-preemption-and-firmware);
their full-system evidence is V1/V2 in
[`14-verification-plan.md`](14-verification-plan.md).

## 1. Status
| Layer | Current | Target |
|---|---|---|
| MMIO register file | Implemented: 32-bit `HostBus`, legacy launch + CP window | Implemented (`docs/cp-abi.md` §9) |
| Command processor | Implemented: `AuroraCmd` ring, descriptors, fences, IRQ (`docs/cp-abi.md`) | — |
| `libaurora` | Implemented: C API over a mock/simulator backend (`docs/driver-impl.md`) | C ABI over `/dev/aurora` |
| Kernel descriptors | Implemented 64-byte DISPATCH and 128-byte DRAW descriptors; launch registers for the legacy path | ioctl wrappers |
| Fences / IRQ | Implemented CP sequence fences + level IRQ; host `FENCE_SEQ`/`FENCE_ACK` on the legacy path | SoC interrupt controller |
| Thread safety | Implemented per-object rules in `docs/driver-impl.md` §5 | Same rules across ioctls |
| Contexts / VM / queues (G7.5) | Implemented in user space: opaque `aurora_context`, ASID/VMID, per-context VA map, queues, sequence fences, fault/reset query; mock backend only | Kernel shim over `/dev/aurora` + shared GPU page tables |
| Bounded kernel/driver ioctl ABI + shim (G7.5a/G7.5c/G7.4/G7.5 residual) | Implemented clean-room header (`sw/driver/include/aurora_ioctl.h`, default ABI v3 with v1/v2 layouts preserved) and userspace `aurora_shim` over mock + Verilator RTL transports for contexts, queues (v2 one/context; additive v3 logical/multi-queue model), legacy `AuroraCmd`, fences, protected doorbell, single-vector + A2H_MV multi-vector MSI/MSI-X (v3 ioctl wired to real A2H_MV hardware), bounded BO alloc/free/query, CPU mmap bounds and per-context Sv39 VM bind/unbind/query mapped onto existing CP-VM/L2-policy registers; additive v3 process-domain policy, real-RTL dual-context same-VA CP-VM isolation/fault/rebind evidence, firmware mailbox query/update-validation (`FW_QUERY`/`FW_UPDATE_VALIDATE`, existing MCU opcodes), and honest `NOSYS` gating of unwired NVM/CQ/SVC v3 families on the Verilator transport (`docs/driver-ioctl.md` §8–§9) | Linux kernel module/DRM ioctl entry + real GEM/IOMMU-backed BO/VM memory + persistent NVM/real flash/asymmetric root of trust + asynchronous IRQ wait |

## 2. Userspace API (target ioctl shape)
Opaque handles: `aurora_device`, `aurora_bo`, `aurora_cmdbuf`, `aurora_fence`.
Functions return `0` or a negative `errno`-style code; pointers are non-NULL on
success. This is the future ioctl-facing API; the implemented simulator
library in `docs/driver-impl.md` has `aurora_device_open`, `aurora_bo_alloc`,
`aurora_launch`, `aurora_raster_start`, `aurora_fence`/`aurora_wait`, and a
script escape hatch instead.

```c
aurora_device *aurora_open(const char *path);       /* NULL: first device */
void aurora_close(aurora_device *dev);
int  aurora_alloc(aurora_device *dev, uint64_t size, uint64_t align,
                  uint32_t flags, aurora_bo **out);
int  aurora_free(aurora_device *dev, aurora_bo *bo);
int  aurora_map(aurora_device *dev, aurora_bo *bo, void **ptr);  /* CPU VA */
int  aurora_unmap(aurora_device *dev, aurora_bo *bo);
uint64_t aurora_bo_gpu_addr(const aurora_bo *bo);
aurora_cmdbuf *aurora_cmdbuf_create(aurora_device *dev, uint32_t flags);
int  aurora_cmdbuf_destroy(aurora_cmdbuf *cb);
int  aurora_dispatch(aurora_cmdbuf *cb, const aurora_dispatch_desc *d);
int  aurora_draw(aurora_cmdbuf *cb, const aurora_draw_desc *d);
int  aurora_copy(aurora_cmdbuf *cb, uint64_t dst, uint64_t src, uint64_t size);
int  aurora_fence(aurora_cmdbuf *cb, uint64_t *seq);
int  aurora_timestamp(aurora_device *dev, uint64_t *ns);
int  aurora_submit(aurora_device *dev, aurora_cmdbuf *cb, aurora_fence **f);
int  aurora_wait(aurora_device *dev, aurora_fence *f, uint64_t timeout_ns);
int  aurora_reset(aurora_device *dev);
```

`aurora_alloc` flags: `AURORA_BO_DEVICE` (default), `AURORA_BO_HOST_VISIBLE`,
`AURORA_BO_UNCACHED`; `aurora_map` on a device-only BO returns `-EOPNOTSUPP`.
Command buffers are single-producer; `aurora_submit` detaches the buffer and
returns a fence, after which it must be reset or destroyed.

## 2.1 Implemented G7.5 context/VM/queue ABI (user space)

G7.5 defines the user-space half of the production context ABI. It is
implemented in `sw/libaurora/src/aurora_context.c`, exported from
`sw/libaurora/include/aurora.h` and exercised by
`tests/driver/test_libaurora.c`. `AURORA_ABI_VERSION` is **2**.

**No kernel module or DRM is included.** The calls are shaped so a future
ioctl backend can implement the same entry points, but the active
implementation is the deterministic mock backend. The Verilator script backend
does **not** provide the hook and rejects `aurora_context_create()` with
`AURORA_ERR_NOSYS` (see §2.1.4).

### 2.1.1 Handles and calls

Opaque handles: `aurora_context`, `aurora_queue`, `aurora_fence_obj`
(separate from the legacy `aurora_fence()` device-sequence call).

```c
int aurora_context_create(aurora_device *dev, const aurora_context_desc *desc,
                          aurora_context **out);
int aurora_context_destroy(aurora_context *ctx);
int aurora_context_query(const aurora_context *ctx, aurora_context_state *out);
int aurora_context_reset(aurora_context *ctx);

int aurora_bo_alloc_ctx(aurora_context *ctx, size_t size, uint32_t flags,
                        aurora_bo **out);

int aurora_vm_map(aurora_context *ctx, aurora_bo *bo, uint64_t va,
                  uint64_t offset, uint64_t size, uint32_t flags);
int aurora_vm_unmap(aurora_context *ctx, uint64_t va, uint64_t size);

int aurora_queue_create(aurora_context *ctx, const aurora_queue_desc *desc,
                        aurora_queue **out);
int aurora_queue_destroy(aurora_queue *q);
int aurora_queue_reset(aurora_queue *q);
int aurora_queue_set_priority(aurora_queue *q, uint32_t priority);
int aurora_queue_query(const aurora_queue *q, aurora_queue_state *out);
int aurora_queue_submit(aurora_queue *q, const aurora_queue_work *work,
                        aurora_fence_obj **out_fence);

int aurora_fence_wait(aurora_context *ctx, const aurora_fence_obj *f,
                      uint64_t timeout_ns);
int aurora_fence_query(aurora_context *ctx, const aurora_fence_obj *f,
                       aurora_fence_info *out);
int aurora_fence_destroy(aurora_fence_obj *f);

int aurora_context_timeline(aurora_context *ctx, uint64_t *completed,
                            uint64_t *submitted);
int aurora_context_timeline_wait(aurora_context *ctx, uint64_t seq,
                                 uint64_t timeout_ns);
```

`aurora_context_desc` is `{flags, asid, reserved}`: `flags`/`reserved` must be
zero; `asid == 0` allocates a free 8-bit ASID, an explicit `1..255` must be
unused. `aurora_context_state` reports the context id, ASID, live queue and
VM-map counts, `AURORA_CTX_STATE_FAULTED`, `fault_code`, `fault_addr`,
`reset_count`, `last_fence` and `completed_fence`.

`aurora_vm_map` maps a BO range into the context's **own** GPU virtual-address
space. VA, BO offset and size are 4 KiB aligned and must fit in the BO and in
the 40-bit VA limit (`AURORA_VM_VA_LIMIT`). Flags are
`AURORA_VM_READ|WRITE|EXEC` (zero means all three). Overlapping VA ranges in
one context fail with `AURORA_ERR_BUSY`; unmapping requires an exact range and
is per-context (`AURORA_ERR_NOENT` otherwise).

A context-private BO (`aurora_bo_alloc_ctx`) may only be mapped by its owning
context (`AURORA_ERR_PERM`). Device-global BOs remain shareable, but each
context needs its own `aurora_vm_map`; mapping in one context never makes the
VA visible in another. A BO cannot be freed while any context maps it or while
a host mapping is outstanding (`AURORA_ERR_BUSY`).

`aurora_queue_desc` is `{ring_size, priority, flags, reserved}`. `ring_size` is
a power of two in `64..1 MiB`; `priority` is `0..3` (3 highest); unknown flags
are rejected. Queue creation allocates an internal host-visible ring BO and
zeroes it. `aurora_queue_submit` is the doorbell: it validates one
`aurora_queue_work`, writes the 16-byte `AuroraCmd` header into the ring,
advances tail/head and returns a signaled sequence fence on the mock backend.
Work opcodes match `AuroraCmd`: `NOP`, `DISPATCH` (64-byte descriptor VA),
`DRAW` (128-byte descriptor VA), `FENCE` (no payload) and `TIMESTAMP`
(8-byte writable VA). Flags are `FENCE_AFTER` and `IRQ_ON_COMPLETE`.

A descriptor/timestamp VA is resolved **only in the submitting queue's
context**. An unmapped or cross-context VA latches CP/ABI fault `0x41` on that
context, sets its faulted flag and address, and returns `AURORA_ERR_FAULT`.
Further submits on that context return `AURORA_ERR_BUSY` until
`aurora_context_reset()`. Queue state reports id, priority, ring size, flags,
reset count, submitted/completed counts, last fence and ring head/tail.

`aurora_context_reset()` aborts only that context's pending work, clears its
fault and restarts its sequence timeline at 0 while preserving VM maps and
queue objects. `aurora_queue_reset()` resets only one queue's counters and
ring pointers. Other contexts keep their fences, faults and counters. Fence
wait/query through a different context fails with `AURORA_ERR_PERM`; a fence
sequence already retired is satisfied immediately, a future sequence returns
`AURORA_ERR_TIMEDOUT` on a synchronous backend.

Lifecycle: `aurora_context_destroy()` fails with `AURORA_ERR_BUSY` while the
context still owns a queue, a fence object or a private BO. Destroy those
first. Closing the device tears everything down.

### 2.1.2 Isolation rules

1. One context cannot address another context's VA: each context has an
   independent map and queue submissions resolve in their own map.
2. One context cannot signal or wait on another context's fence: fence objects
   carry their owner and reject cross-context wait/query with `EPERM`.
3. Per-context reset affects only its own work/fault/timeline; per-queue reset
   affects only that queue.
4. A context cannot map another context's private BO, and a BO cannot be freed
   while a context maps it.
5. Handles from another device are rejected like existing BO handles.

### 2.1.3 Kernel-shim readiness

The ABI keeps all isolation decisions in the core (`aurora_context.c`) and
needs only one backend operation: ring a queue doorbell and retire or queue one
work item. An ioctl/SoC backend maps: context create → ASID/page-table root
allocation; VM map → page-table update; queue create → ring BO + CP_CTX
programming; submit → `CP_CTX_TAIL` doorbell; fence wait → `CP_CTX_FENCE_ACK`
and the context IRQ; reset → `CP_CTX_RESET`/`CP_CTX_CLEAR_FAULT`.

The bounded G7.5a/G7.5c ioctl UAPI header and userspace shim implement this
mapping for a clean-room subset: `sw/driver/include/aurora_ioctl.h` (ABI
version 2; version-1 layouts unchanged and version-1 requests rejected with
`PROTO`) and `docs/driver-ioctl.md` specify `GET_VERSION`, context
create/destroy/query/reset, queue/ring create/destroy/reset/priority/query,
legacy `AuroraCmd` submit, fence wait/query, protected doorbell arm/ring,
single-vector A2h MSI config/ack/query, bounded BO alloc/free/query
(handle/export metadata), CPU mmap/munmap offset/size bounds and per-context
Sv39 VM bind/unbind/query. VM bind builds real page tables in the flat device
image and programs the existing `CP_CTX_PT_ENABLE/SATP_LO/SATP_HI/VMID`,
`CP_VM_FLUSH` and `L2_POLICY_CTL` registers; invalid/overlapping/double-map
requests and transport failures roll back with no partial mapping/BO/root
state. Unsupported forms (packet ring, >32-bit MSI target, multi-vector MSI,
more than four contexts or one queue per context, ring >64 KiB, unsupported
opcodes, oversized/out-of-range/overlapping BO/VM forms) return
`NOSYS`/`INVAL`/`RANGE`/`FAULT`/`BUSY` loudly. The shim runs over the
deterministic mock transport and a Verilator RTL transport that programs the
existing `CP_CTX_*`/`CP_CTX_PT_*`/`CP_VM_*`/`L2_POLICY_*`/`A2H_*` registers
through the simulator script interface; there is still no Linux kernel
module, DRM, real ioctl syscall path or hardware IOMMU isolation. In the
default profile CU fetch/data remain physical pass-through while CP-VM
translates ring/descriptor/TIMESTAMP metadata; BO/VM are bounded flat-image
operations rather than a full GEM/VMA/page-fault implementation.

### 2.1.4 Current backend support and the missing simulator hook

| Backend | Contexts/VM/queues | Submission |
|---|---|---|
| `mock` | Implemented and enforced | Synchronous, deterministic ABI/isolation model: retires headers without executing AISA; sequence fence signaled on return |
| `verilator-sim` | `aurora_context_create()` returns `AURORA_ERR_NOSYS` in `libaurora` | Not implemented in `libaurora`; the separate bounded `sw/driver` shim runs real CP_CTX/A2H vecadd and triangle submissions plus bounded BO/VM translated CP-VM ring/descriptor/TIMESTAMP submissions through existing simulator scripts with per-process state replay (`docs/driver-ioctl.md` §5) |

The RTL already has the per-context bank (`CP_CTX_*`, `docs/cp-abi.md` §9.4)
and per-context fences/reset. `libaurora`'s `verilator-sim` backend still has
no persistent `CP_CTX` hook and refuses to fake context isolation. The bounded
`sw/driver` shim instead re-programs validated CP/A2H/CP-VM state per simulator
script and parses `RG` results, validating real vecadd/triangle submissions,
hardware A2H doorbell faults and bounded BO/Sv39-VM mapped CP-VM work; a
persistent kernel backend, true async fence/IRQ wait and hardware IOMMU
isolation remain future work.

## 3. MMIO map (implemented)
BAR0 is a 32-bit little-endian register window; writes to other offsets are
ignored.

| Offset | Register | Access / meaning |
|---|---|---|
| `0x0000` | `MAGIC` | RO `0x4155524F` ("AURO") |
| `0x0004` | `VERSION` | RO `0x00010000` (1.0) |
| `0x0008` | `STATUS` | RO: bit0 running, bit1 done, bit2 fault |
| `0x000C` | `CONTROL` | WO: bit0 start, bit1 IRQ enable, bit2 clear done/fault |
| `0x0010` | `CODE_ADDR` | RW code base |
| `0x0014` | `CONST_ADDR` | RW constant-bank base |
| `0x0018` | `GRID` | RW workgroup count; kernel-visible `NCTAID` is `[15:0]` |
| `0x001C` | `BLOCK` | RW threads/workgroup; descriptor field is `[9:0]` |
| `0x0020` | `ENTRY` | RW entry PC offset |
| `0x0024` | `FENCE_SEQ` | RW host fence sequence |
| `0x0028` | `FENCE_ACK` | RO, latched at grid completion |
| `0x002C` | `IRQ_STATUS` | RO: bit0 done, bit1 fault |
| `0x0030` | `FB_BASE` | RW framebuffer base (ROP/draw path) |
| `0x0034` | `FB_WIDTH` | RW, default 256 |
| `0x0038` | `FB_HEIGHT` | RW, default 256 |
| `0x0040–0x005C` | `SCRATCH[0..7]` | RW scratch registers |

Subsystem windows in the same BAR0 CSR space (all 32-bit):

| Range | Subsystem |
|---|---|
| `0x0060–0x00d0` | debug registers, coalescer control/counters |
| `0x0080–0x00a8` | rasterizer launch/status/count |
| `0x0140–0x0178` | ROP depth/blend configuration, status, passed/fault |
| `0x0400–0x0444` | ROP v2 formats, stencil, fast clear, job counters and 4× MSAA samples/resolve (G6.4/G6.5, `docs/perf.md` §3.4) |
| `0x0500–0x0514` | rasterizer scissor, interpolation mode and sample count (G6.2/G6.5) |
| `0x0180–0x01bc` | command processor (`docs/cp-abi.md` §9) |
| `0x01c0–0x01d4` | rasterizer/arbiter debug, coalescer memory counter |
| `0x01e0–0x01f8` | MMU enable/SATP/flush/fault (`docs/mmu-integration.md` §3.5) |
| `0x0200–0x12ff` | performance counters, trace ring, PC hotspots (`docs/perf.md`) |

The performance-counter window (`0x0200..0x12ff`: global counters, grid/kernel
lifetime, per-CU counters, the 512-entry per-CU workgroup trace and the 64-entry
PC hotspot tables) is documented separately in
[`docs/perf.md`](perf.md). It is read-only apart from `PERF_CTL` and the
trace/PC index registers, so it does not change the launch ABI.

Writing `CONTROL[0]` snapshots code/const/grid/block/entry, clears done/fault,
and starts workgroup 0. `CONTROL[1]` enables a level IRQ (`done || fault`); no
separate mask exists. There is no busy-write protection: a start while running
restarts the grid, so software must not do that.

The earlier target sketch (`RING_BASE=0x10`, `RING_SIZE=0x18`, `RING_HEAD=0x20`,
`RING_TAIL=0x28`, `IRQ_STATUS=0x30`, `IRQ_MASK=0x34`, `FENCE_SEQ=0x38`,
`FENCE_ACK=0x3C`) was never implemented: those offsets are the legacy launch
registers. The implemented CP window is `0x0180–0x01bc` and is documented in
`docs/cp-abi.md` §9.

## 4. Command-buffer ABI (target ioctl shape)
The CP consumes 16-byte headers from a device-memory ring. The implemented CP
uses the same header shape with a 128-byte DRAW descriptor; `docs/cp-abi.md`
is authoritative for the fields this revision executes.

```c
struct AuroraCmd {          /* 16 bytes, 16-byte aligned */
    uint32_t opcode;        /* 0..8 below */
    uint16_t flags;         /* bit0: fence-after, bit1: irq-on-complete */
    uint16_t size;          /* descriptor bytes following this header */
    uint64_t payload;       /* descriptor address, or immediate */
};
```

| Opcode | Name | `payload` / descriptor | State |
|---|---|---|---|
| 0 | `NOP` | ignored | Implemented |
| 1 | `DISPATCH` | 64-byte `aurora_dispatch_desc` | Implemented |
| 2 | `DRAW` | 128-byte draw descriptor | Implemented |
| 3 | `COPY` | `aurora_copy_desc` (32 B) | Reserved; CP faults `0x40` |
| 4 | `FILL` | `aurora_fill_desc` (24 B) | Reserved; CP faults `0x40` |
| 5 | `FENCE` | 64-bit sequence (inline) | Implemented |
| 6 | `WAIT` | 64-bit sequence (inline) | Implemented (single producer; timeout faults) |
| 7 | `TIMESTAMP` | device address for a 64-bit ns value | Implemented |
| 8 | `WRITE_REG` | `(offset << 32) \| value` (debug scratch) | Implemented |

```c
struct aurora_dispatch_desc {       /* 64 B */
    uint64_t code_addr;  uint32_t code_size;  uint32_t entry_pc;
    uint64_t const_addr; uint32_t const_size; uint32_t smem_bytes;
    uint32_t grid[3];    uint32_t block[3];
    uint32_t num_gprs;   uint32_t flags;
};
struct aurora_copy_desc {           /* 32 B */
    uint64_t dst; uint64_t src; uint64_t size; uint32_t flags; uint32_t rsvd;
};
struct aurora_fill_desc {           /* 24 B */
    uint64_t dst; uint64_t size; uint32_t value; uint32_t flags;
};
```

`DRAW` carries VS/FS code and constant addresses, vertex/index buffers,
framebuffer/depth bases, dimensions, cull/blend/write-mask state, and primitive
count; the implemented 128-byte layout is in `docs/cp-abi.md` §5. The CP fetches
descriptors through its own memory master (which joins the shared L2 with the
CU, MMU, MCU and graphics masters), validates `size`, and writes `RING_HEAD`
only after retirement.

When the GPU MMU is enabled (`MMU_ENABLE=1`), the instruction stream is
translated (G4.4b): `CODE_ADDR + ENTRY` is a **virtual** code address, not a
physical one, and the CU fetches through the per-CU page tables just like
global data. The implemented code address is **32-bit** (`KernelLaunch.codeAddr`
and `entryPc` are `UInt(32.W)`), so a kernel must live below 4 GiB; the 64-bit
`code_addr` in the dispatch descriptor is truncated to that window. There is no
fetch uTLB, shared GPU MMU/PASID, two-stage translation or remote shootdown
yet, and a code rewrite at the same PA is made visible by `MMU_FLUSH` or a new
launch (which flushes the PA-tagged L1I). With `MMU_ENABLE=0` the same fields
are physical/identity addresses.
The implemented command-processor and descriptor ABI is in
[`docs/cp-abi.md`](cp-abi.md).
The CP derives the AISA kernel-descriptor fields (`docs/01-isa.md §12`) and the
launch state from this dispatch descriptor; the 64-byte size here is the CP
ABI, not the ISA descriptor.

## 5. Fence and IRQ flow
1. Host writes `FENCE_SEQ = N`, then rings `RING_TAIL`.
2. The CP executes in order; `FENCE N` performs `MEMBAR.GPU`.
3. On retirement the CP writes `FENCE_ACK = N` and raises `IRQ_STATUS.fence`
   (masked by `IRQ_MASK`).
4. `WAIT N` stalls the CP until `FENCE_ACK >= N`; the host may poll instead.
5. Ring wrap is only at a 64-byte boundary; head/tail are free-running 32-bit
   indices modulo `RING_SIZE`.

## 6. Raw-compute sequence (current top)
```c
volatile uint32_t *bar = mmap_bar0(dev);
bar[0x10/4] = code_pa;  bar[0x14/4] = const_pa;
bar[0x18/4] = 1;        bar[0x1c/4] = 32;
bar[0x20/4] = 0;        bar[0x0c/4] = 0x2;   /* IRQ enable */
bar[0x0c/4] = 0x3;                            /* start */
while (!(bar[0x08/4] & 0x2)) {                /* STATUS.done */
    if (bar[0x08/4] & 0x4) break;             /* fault */
}
uint32_t ack = bar[0x28/4];  uint32_t irq = bar[0x2c/4];
```

Read results through a host mapping or DMA (target). The current Verilator TB
preloads/dumps the flat 256 MiB store and `libaurora` reloads `--save`; there is
no host-visible result path in hardware yet.
The target equivalent is a mapped BO containing `AuroraCmd{DISPATCH}`, a
`RING_TAIL` write, then a poll or interrupt wait and `FENCE_ACK` read.

The Vulkan `SimBackend` drives exactly this sequence today through the
testbench script (`L code grid block const entry`) and `--save` image
reloading; see [`vulkan-rtl-backend.md`](vulkan-rtl-backend.md).

## 7. Errors, thread safety, versioning
Errors: `0`; `-EINVAL`; `-ENOMEM`; `-EFAULT`; `-EBUSY`; `-ETIMEDOUT`; `-EIO`
(ISA fault codes 1–7); `-ENODEV`; `-ENOSYS`; `-EPROTO` (ABI mismatch).

Thread safety: `aurora_device` is safe for independent command buffers; a BO's
`map`/`unmap` and a command buffer's record/submit calls are caller-serialized.
One context per thread is recommended. G7.5 fence objects are owned by their
submitting context (not reference-counted); destroy them before destroying
the context. The context/VM/queue handles are caller-serialized: a context, its
VM map, its queues and its fences must not be mutated concurrently from two
threads.
Cross-context operations are rejected by the API (`EPERM`) rather than being
silently retargeted.

Versioning: `MAGIC`/`VERSION` gate the register ABI; ioctls carry a size field
and reject unknown sizes; `AURORA_ABI_VERSION` (currently **2**) is exported
from `libaurora`. A major mismatch fails loudly instead of probing.

See [`docs/05-vulkan.md`](05-vulkan.md) and
[`docs/09-host-integration.md`](09-host-integration.md).

## 8. ABI v3 completion note (G7.4)

`AURORA_IOCTL_ABI_VERSION` is **3**. Version 3 is additive: every v1/v2
request layout and ioctl number is unchanged and accepted by the dispatcher.
New families cover bounded per-process domain policy (`PROC_*`), the
multi-vector A2H_MV interrupt table (`MSIX_*`), bounded NVM/root-of-trust
operations (`NVM`), scatter-gather multi-ring completion-queue DMA (`CQ`) and
extended PM/SEC/NVM/TELEM service ownership/query (`SVC`), with a clean-room
open/ioctl/close userspace transport boundary in `sw/driver/include/
aurora_uapi.h`. See [`docs/driver-ioctl.md`](driver-ioctl.md) §8 for the
request matrix, capability/version rules, backend capability split and honest
hardware limits. Legacy v1/v2 compatibility, unsupported-request loud
rejection and the v3 mock semantics are covered by `tests/driver/
test_aurora_ioctl.c`; real hardware behavior is covered by directed full-RTL
differentials referenced from `docs/06-verification.md`.
