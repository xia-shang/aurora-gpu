# Aurora GPU — Driver API (`libaurora`)
Status: **the userspace library and ring/command-processor ABI do not exist
yet**. The only implemented host interface is the 32-bit MMIO register file in
`hw/src/main/scala/aurora/Host.scala`, driven directly by the Verilator TB
(`sim/main.cpp`). The target ABI below is normative for M4.

## 1. Status
| Layer | Current | Target |
|---|---|---|
| MMIO register file | Implemented: 32-bit `HostBus`, simplified launch | Ring/doorbell, IRQ mask, fences |
| Command processor | Absent | `AuroraCmd` ring, descriptor fetch, CP |
| `libaurora` | Absent | C ABI over `/dev/aurora` |
| Kernel descriptors | Not consumed; launch registers | 64-byte dispatch descriptor |
| Fences / IRQ | `FENCE_SEQ`/`FENCE_ACK`, level IRQ | Sequence fences, MSI |
| Thread safety | N/A | Per-object rules in §7 |

## 2. Userspace API (target)
Opaque handles: `aurora_device`, `aurora_bo`, `aurora_cmdbuf`, `aurora_fence`.
Functions return `0` or a negative `errno`-style code; pointers are non-NULL on
success.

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
| `0x0030` | `FB_BASE` | RW framebuffer base (target draw path) |
| `0x0034` | `FB_WIDTH` | RW, default 256 |
| `0x0038` | `FB_HEIGHT` | RW, default 256 |
| `0x0040–0x005C` | `SCRATCH[0..7]` | RW scratch registers |

The performance-counter window (`0x0200..0x12ff`: global counters, grid/kernel
lifetime, per-CU counters, the 512-entry per-CU workgroup trace and the 64-entry
PC hotspot tables) is documented separately in
[`docs/perf.md`](perf.md). It is read-only apart from `PERF_CTL` and the
trace/PC index registers, so it does not change the launch ABI.

Writing `CONTROL[0]` snapshots code/const/grid/block/entry, clears done/fault,
and starts workgroup 0. `CONTROL[1]` enables a level IRQ (`done || fault`); no
separate mask exists. There is no busy-write protection: a start while running
restarts the grid, so software must not do that.

Target ring map (`docs/02-architecture.md §6`): `RING_BASE` (64-bit) `0x10`,
`RING_SIZE` `0x18`, `RING_HEAD` `0x20`, `RING_TAIL` `0x28`, `IRQ_STATUS`
`0x30`, `IRQ_MASK` `0x34`, `FENCE_SEQ` `0x38`, `FENCE_ACK` `0x3C`.

## 4. Command-buffer ABI (target)
The CP consumes 16-byte headers from a device-memory ring:

```c
struct AuroraCmd {          /* 16 bytes, 16-byte aligned */
    uint32_t opcode;        /* 0..8 below */
    uint16_t flags;         /* bit0: fence-after, bit1: irq-on-complete */
    uint16_t size;          /* descriptor bytes following this header */
    uint64_t payload;       /* descriptor address, or immediate */
};
```

| Opcode | Name | `payload` / descriptor |
|---|---|---|
| 0 | `NOP` | ignored |
| 1 | `DISPATCH` | `aurora_dispatch_desc` (64 B) |
| 2 | `DRAW` | `aurora_draw_desc` (80 B) |
| 3 | `COPY` | `aurora_copy_desc` (32 B) |
| 4 | `FILL` | `aurora_fill_desc` (24 B) |
| 5 | `FENCE` | 64-bit sequence (inline) |
| 6 | `WAIT` | 64-bit sequence (inline) |
| 7 | `TIMESTAMP` | device address for a 64-bit ns value |
| 8 | `WRITE_REG` | `(offset << 32) | value` (debug) |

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
count; its layout is owned by M3. The CP fetches descriptors through L2,
validates `size`, and writes `RING_HEAD` only after retirement.
The implemented command-processor and descriptor ABI is in
[`docs/cp-abi.md`](cp-abi.md).
The CP derives the AISA kernel-descriptor fields (`docs/01-isa.md §12`) and the
launch state from this dispatch descriptor; the 64-byte size here is the CP
ABI, not the ISA descriptor.

## 5. Fence and IRQ flow (target)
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
preloads/dumps the flat 256 MiB store; there is no host-visible result path.
The target equivalent is a mapped BO containing `AuroraCmd{DISPATCH}`, a
`RING_TAIL` write, then a poll or MSI wait and `FENCE_ACK` read.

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
