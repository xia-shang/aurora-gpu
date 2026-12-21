# libaurora — Aurora GPU user-space driver

C11, dependency-free library that lets applications run AISA kernels on the
Aurora GPU.  The current device backend is the Verilator simulator
(`build/obj_dir/aurora_sim`); a pure-C `mock` backend is used when the
simulator is absent.  The same API is the layer the Vulkan ICD will call.

See [`docs/driver-impl.md`](../../docs/driver-impl.md) for the backend protocol,
threading model, error codes and the ioctl mapping. The G7.5 user-space
context ABI is described in
[`docs/04-driver-api.md`](../../docs/04-driver-api.md) §2.1.

**No kernel module, DRM or ioctl layer is included.** G7.5 here is the
user-space half of the future driver/kernel ABI; the mock backend implements
and enforces it, and the Verilator script backend rejects it loudly. The
separate bounded G7.5a kernel/driver ioctl UAPI header and userspace submission
shim live in [`../driver/`](../driver/) and are specified in
[`docs/driver-ioctl.md`](../../docs/driver-ioctl.md); they drive real CP_CTX
and ProtectedDoorbell/MSI registers through the existing simulator script
interface.

## Build

```sh
make                 # build/libaurora.a + build/aurora_run
make test-unit       # mock API tests, no simulator required
make test-integration SIM=/path/to/aurora_sim
make test SIM=/path/to/aurora_sim
```

Compiler flags: `-std=c11 -Wall -Wextra -Werror -pedantic`.

## Quick start

```c
#include "aurora.h"

aurora_device *dev = aurora_device_open("/path/to/aurora_sim", NULL);
if (!dev) return 1;

aurora_bo *bo = NULL;
aurora_bo_alloc(dev, 4096, AURORA_BO_HOST_VISIBLE, &bo);

void *ptr = NULL;
aurora_bo_map(dev, bo, &ptr);
/* fill ptr, then upload code and launch */
aurora_kernel_load(dev, code, code_len, 0);
aurora_launch(dev, 0, /*grid=*/1, /*block=*/32, /*const=*/0, /*entry=*/0);
/* results are back in dev->memory; read via aurora_bo_read/aurora_mem_read */
aurora_bo_unmap(dev, bo);
aurora_bo_free(dev, bo);
aurora_device_close(dev);
```

`aurora_device_open(NULL, NULL)` selects the mock backend.  Errors are negative
`enum aurora_error` values; `aurora_last_error()` and
`aurora_last_error_string()` are thread-local.

## Contexts, VM, queues and fences (G7.5)

`aurora.h` ABI version 2 adds opaque contexts, per-context GPU virtual-address
maps, hardware queues, sequence timeline fences and per-context reset/fault
query. They are implemented by the `mock` backend and covered by the C tests.

```c
aurora_context *ctx = NULL;
aurora_context_create(dev, NULL, &ctx);       /* ASID/VMID allocated */

aurora_bo *bo = NULL;
aurora_bo_alloc_ctx(ctx, 4096, AURORA_BO_HOST_VISIBLE, &bo); /* private */
aurora_vm_map(ctx, bo, 0x100000, 0, 4096, 0); /* ctx-local VA */

aurora_queue_desc qd = { .ring_size = 256, .priority = 2 };
aurora_queue *q = NULL;
aurora_queue_create(ctx, &qd, &q);

aurora_queue_work w = { .opcode = AURORA_WORK_NOP };
aurora_fence_obj *f = NULL;
aurora_queue_submit(q, &w, &f);               /* doorbell; seq fence */
aurora_fence_wait(ctx, f, 0);                 /* signaled on mock */

aurora_context_state st;
aurora_context_query(ctx, &st);               /* fault/reset/fence state */
aurora_context_reset(ctx);                    /* only this context */
aurora_fence_destroy(f);
aurora_queue_destroy(q);
aurora_vm_unmap(ctx, 0x100000, 4096);
aurora_bo_free(dev, bo);
aurora_context_destroy(ctx);
```

Isolation rules enforced by the core:

* each context has its own VA map; a queue resolves descriptor VAs only in its
  own context, and an unmapped/cross-context VA faults that context;
* a private BO cannot be mapped by another context (`AURORA_ERR_PERM`);
* a fence can only be waited/queried through its owning context (`EPERM`);
* `aurora_context_reset()`/`aurora_queue_reset()` affect only their own work,
  fault and timeline; other contexts are untouched;
* a context cannot be destroyed while it still owns queues, fences or private
  BOs (`AURORA_ERR_BUSY`).

Backend status:

| Backend | G7.5 support |
|---|---|
| `mock` | Full deterministic implementation; ring doorbell + sequence fences; isolation tests (retires ABI headers, does not execute AISA) |
| `verilator-sim` | Rejected at `aurora_context_create()` with `AURORA_ERR_NOSYS` |

The simulator's script interface has no `CP_CTX` program/doorbell/wait/readback
command and MMIO does not persist across runs, so the backend refuses to fake
context isolation. The RTL `CP_CTX_*` bank itself exists
([`docs/cp-abi.md`](../../docs/cp-abi.md) §9.4); the missing piece is the
simulator/kernel transport hook. No Linux kernel module or DRM is part of this
work.

## CLI

```sh
./build/aurora_run info
./build/aurora_run --sim /path/to/aurora_sim vecadd --repeat 2
./build/aurora_run --sim /path/to/aurora_sim --image img --script script.sim \
    --dump 0x2000:0x20:out.bin
./build/aurora_run --mock triangle
```

`aurora_run` exits 77 when the simulator or a requested hardware feature is
unavailable.  The RTL contains the rasterizer/ROP; the CLI's triangle raster
probe is opt-in because the `R` completion contract is not settled
(`docs/driver-impl.md` §7).
