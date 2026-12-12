# Aurora GPU — Driver API (`libaurora`)
Status: **the ring/command-processor ABI and a user-space library are
implemented**. The CP, DrawEngine and 16-byte ring are in the RTL
(`docs/cp-abi.md`); `libaurora` has a mock and a Verilator-simulator backend
(`docs/driver-impl.md`). The Linux ioctl ABI sketch in §2 and §7 remains a
future backend option; the active host direction is SoC/UMA. The implemented C
API differs from the target sketch below — use `docs/driver-impl.md` for the
current functions.

**Production note.** The current driver is a **bring-up** user-space library
with no kernel interface, so there are no real per-process contexts, isolation
or preemption. Those are G7 requirements in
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
| `0x0400–0x0434` | ROP v2 formats, stencil, fast clear and job counters (G6.4, `docs/perf.md` §3.4) |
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
One context per thread is recommended; fences are reference-counted.

Versioning: `MAGIC`/`VERSION` gate the register ABI; ioctls carry a size field
and reject unknown sizes; `AURORA_ABI_VERSION` is exported from `libaurora`. A
major mismatch fails loudly instead of probing.

See [`docs/05-vulkan.md`](05-vulkan.md) and
[`docs/09-host-integration.md`](09-host-integration.md).
