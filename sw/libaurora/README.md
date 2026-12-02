# libaurora — Aurora GPU user-space driver

C11, dependency-free library that lets applications run AISA kernels on the
Aurora GPU.  The current device backend is the Verilator simulator
(`build/obj_dir/aurora_sim`); a pure-C `mock` backend is used when the
simulator is absent.  The same API is the layer the Vulkan ICD will call.

See [`docs/driver-impl.md`](../../docs/driver-impl.md) for the backend protocol,
threading model, error codes and the ioctl mapping.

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
