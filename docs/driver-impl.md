# libaurora — user-space driver implementation

Status: **implemented and tested against the current Verilator simulator**.
The library, mock backend, simulator backend, CLI and tests live under
`sw/libaurora/` and `tests/driver/`.  The ring/command-processor ABI in
[`04-driver-api.md`](04-driver-api.md) is implemented in RTL
([`cp-abi.md`](cp-abi.md)); a bounded versioned kernel/driver ioctl ABI header
and userspace submission shim (mock + Verilator transports) live under
`sw/driver/` and are specified in [`docs/driver-ioctl.md`](driver-ioctl.md).
A Linux kernel module/DRM ioctl entry remains optional.  The active host
direction is an SoC-integrated GPU with unified system memory.
This document describes what exists today and how it maps forward.

This is a **bring-up user-space driver**: it has no kernel interface, so no
per-process contexts, VM isolation or preemption. Those are G7 in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#g7--front-end-contexts-preemption-and-firmware);
V1/V2 full-system evidence is in
[`14-verification-plan.md`](14-verification-plan.md).

## 1. What is implemented

| Piece | Path | Purpose |
|---|---|---|
| Public C API | `sw/libaurora/include/aurora.h` | Device/BO/launch/raster/script API |
| Core | `sw/libaurora/src/aurora.c` | Device lifecycle, 256 MiB memory, BO allocator, bounds checks, launch/raster script construction, script validation, errors |
| Context/VM/queue ABI | `sw/libaurora/src/aurora_context.c` | G7.5 contexts, ASID/VMID, per-context VA maps, private BOs, queues/rings, timeline fences, reset/fault query |
| Simulator backend | `sw/libaurora/src/backend_sim.c` | Runs `aurora_sim --image … --script … --save …` once per submission and reloads `device.bin` |
| Mock backend | `sw/libaurora/src/backend_mock.c` | Pure C in-memory model for unit tests (no simulator) |
| CLI | `sw/libaurora/src/aurora_run.c` | `info`, `vecadd`, `triangle`, raw image+script mode, dumps |
| Embedded kernel | `sw/libaurora/src/embedded_kernels.h` | Pre-assembled `vecadd` from `tests/programs/vecadd.s` |
| Build | `sw/libaurora/Makefile` | `make`, `make test`, `make test-unit`, `make test-integration` |
| Unit tests | `tests/driver/test_libaurora.c` | 415 checks over the mock API (including G7.5 isolation) |
| Integration test | `tests/driver/test_vecadd.c` | Runs vecadd on the simulator; checks the G7.5 loud-fail; exits 77 when unavailable |
| Bounded ioctl ABI + shim | `sw/driver/include/aurora_ioctl.h`, `sw/driver/include/aurora_shim.h`, `sw/driver/src/aurora_shim*.c` | Versioned clean-room ioctl UAPI (ABI v2) for contexts/queues/rings/fences/protected doorbell/single-vector MSI plus bounded BO/CPU-mmap/Sv39 VM bind operations, userspace shim over mock + Verilator transports |
| Bounded ioctl tests | `tests/driver/test_aurora_ioctl.c`, `tests/driver/test_aurora_ioctl_rtl.c` | Mock-transport host unit matrix (669 checks) and real-RTL vecadd+triangle+BO/VM CP-VM submission (193 checks); exit 77 without simulator |

ABI version: `AURORA_ABI_VERSION == 2` (G7.5 added contexts/VM/queues/fences).
The bounded ioctl UAPI has its own versioned header (`AURORA_IOCTL_ABI_VERSION
== 2`) and driver/shim version `0x00020000`; version-1 request layouts remain
unchanged and old-version requests are rejected with `PROTO`.
The device-memory size is
`AURORA_DEVICE_MEMORY_BYTES == 256 MiB`, matching `sim/main.cpp` and the RTL
bring-up memory.

## 2. Layering

```
application / future Vulkan ICD
        │  aurora.h (C11, no dependencies)
        ▼
aurora_device  ──  flat 256 MiB device memory + BO allocator + script builder
        │
        ▼  struct aurora_backend_ops { open, close, run_script }
   ┌────┴───────────────────────────────┐
   ▼                                    ▼
verilator-sim backend               mock backend
one aurora_sim process per          pure C, no subprocess,
submission; image.bin ↔              same memory model and
device.bin state sharing             script grammar
```

Every public call clears the thread-local error, validates all arguments and
lengths, and returns `0` or a negative `enum aurora_error`.  Out-parameters are
only written on success.  There is no silent truncation: any address/length
that leaves the 256 MiB window, a BO, or the 16-bit MMIO window is rejected.

### Memory layout used by the library

| Range | Use |
|---|---|
| `0x0000_0000` | code (assembler default text base) |
| `0x0000_1000` | data (assembler default data base) |
| `0x0000_2000` | sample result area |
| `0x0200_0000` | default framebuffer (`aurora_run triangle`) |
| `0x0400_0000–0x0FFF_FFFF` | BO heap (`AURORA_HEAP_BASE`, first-fit free list, 4 KiB aligned) |

BOs are page-rounded internally but `aurora_bo_size()` reports the requested
size, and `aurora_bo_read/write` bounds-check against the requested size.  A
freed BO's page-rounded range is returned to the free list and coalesced with
adjacent free ranges.  Device-only BOs are mappable in the simulation backends
(the whole memory image is host-shared); a future OS/ioctl backend will reject
`aurora_bo_map()` for them per `04-driver-api.md`.

### 2.1 G7.5 contexts, VM, queues and fences

`aurora_context.c` implements the public ABI from
[`04-driver-api.md`](04-driver-api.md) §2.1. Handles, the per-context VA map
and the isolation rules live in the core; the backend supplies only
`aurora_backend_ops.queue_submit()` (doorbell/retire) and advertises
`supports_contexts`.

* **Context** — opaque handle, auto/explicit 8-bit ASID, monotonic context id,
  fault/reset/fence state, owner of maps, queues, fences and private BOs.
* **VM** — sorted per-context map of 4 KiB-aligned VA ranges to BO ranges with
  READ/WRITE/EXEC permissions, 40-bit VA limit. Overlapping maps are
  `AURORA_ERR_BUSY`; unmap is exact and per-context (`ENOENT`).
* **BO ownership** — `aurora_bo_alloc_ctx()` marks a BO private to one context;
  other contexts get `EPERM`. A BO cannot be freed while a host map or a
  context VM map references it (`EBUSY`).
* **Queue** — internal host-visible ring BO, power-of-two size, priority 0..3,
  per-queue counters/reset. Submit validates the work, writes the 16-byte
  `AuroraCmd` header, advances tail/head and retires synchronously on the mock.
* **Fences** — one timeline per context. Every successful submit returns a
  signaled `aurora_fence_obj` with a sequence number; wait/query is only valid
  through the owning context (`EPERM` otherwise). A future sequence times out.
* **Reset/fault** — an unmapped or cross-context descriptor/timestamp VA latches
  CP code `0x41` on that context and returns `EFAULT`; further submits return
  `EBUSY` until `aurora_context_reset()`, which clears only that context's
  fault/timeline. Queue reset touches only that queue.

The mock implements the doorbell deterministically and counts context submits.
The Verilator backend sets `supports_contexts = false`; context creation fails
with `AURORA_ERR_NOSYS` and an error string naming the missing `CP_CTX`
program/doorbell/poll/readback script hook. This is deliberate: the RTL
`CP_CTX_*` bank exists, but the simulator transport cannot drive it and MMIO is
not persisted across runs (§3.4), so faking isolation would be wrong. No
kernel module or DRM is provided.

## 3. Simulator backend protocol

### 3.1 Hand-off files

Each `aurora_device` owns a working directory (created with `mkdtemp` when the
caller passes `NULL`).  One submission is one simulator process:

| File | Written by | Meaning |
|---|---|---|
| `<workdir>/image.bin` | driver | flat little-endian device image, byte 0 at device address 0; length is the current flush extent |
| `<workdir>/script.sim` | driver | script for this submission |
| `<workdir>/device.bin` | simulator (`--save`) | **full 256 MiB** updated device memory image |
| `<workdir>/sim.log` | driver (redirected stdout/stderr) | simulator diagnostics; queried by the driver for errors/version |

Invocation (paths are passed as separate argv entries, never through a shell):

```
aurora_sim --image <workdir>/image.bin \
           --script <workdir>/script.sim \
           --save   <workdir>/device.bin \
           [--max-cycles <n>]          # only if AURORA_SIM_MAX_CYCLES is set
```

The driver writes `image.bin` from its in-memory 256 MiB image up to
`max(host_written_extent, highest_nonzero_after_last_load)`.  After a successful
run it requires `stat(device.bin).st_size == 268435456`; a short or missing save
is `AURORA_ERR_PROTO`.  It then reads the full file into the driver image and
rescans backwards for the highest non-zero byte to trim the next flush extent.
This is what makes successive `aurora_launch()` calls share device memory.

### 3.2 Script grammar

One command per line; blank lines are ignored; `#` starts a comment (the
simulator strips from the first `#`; the driver strips `#` only at start of
line or after whitespace, and rejects `#` inside `D`/`P` paths to avoid silent
truncation).  Numbers are parsed with base 0 and the driver always emits a `0x`
prefix, so both base-16 and base-0 parsers agree.

```
W  <mmio addr> <u32 data>                        host MMIO write (16-bit window)
S  <addr> <u32 data>                             device memory poke, little-endian u32
L  <code> <grid> <block> <const> <entry>         launch kernel and wait for completion
LF <code> <block> <const> <entry> <count_mmio>   grid=ceil(count/32), launch and wait
R  <vbase> <tris> <fbase> <countaddr> <w> <h>    raster start and wait
D  <addr> <size> <path>                          dump device memory
P  <addr> <width> <height> <path>                dump PPM
C  <cycles>                                      idle
G                                                print backend debug registers
```

The driver's validator enforces the field counts, numeric ranges, alignment
(code 8 B, const 4 B, entry 8 B, MMIO/count register 4 B), `block` in
`1..1024`, grid >= 1, and that all memory spans stay inside the device.  It
also enforces the current single-outstanding-submission model: a raw script may
contain several commands, but `aurora_launch()` emits exactly one `L`,
`aurora_raster_start()` exactly one `R`, and `aurora_launch_count()` exactly one
`LF`.

Examples generated by the library:

```
L 0x0 0x1 0x20 0x0 0x0
LF 0x0 0x20 0x0 0x0 0x40
R 0x1000 0x1 0x2000000 0x3000 0x100 0x100
```

### 3.3 Exit codes and failure mapping

| Simulator result | Driver result |
|---|---|
| exit 0, full 256 MiB `device.bin` | success, image reloaded |
| exit 0, missing/short `device.bin` | `AURORA_ERR_PROTO` |
| exit 3 (script fault/timeout) | `AURORA_ERR_IO` with the log tail in `aurora_last_error_string()` |
| exit 2, **no** `L`/`LF`/`R` executed (or every LF skipped with count=0), no FAULT/TIMEOUT in the log | success (a no-op script never sets `STATUS.done`, so the simulator exits 2 for it) |
| exit 2 with a launch/raster or a FAULT/TIMEOUT | `AURORA_ERR_IO` |
| exit 127 (exec failed) | `AURORA_ERR_NOENT`/`AURORA_ERR_IO` |
| log contains `unknown arg` | `AURORA_ERR_NOSYS` (simulator predates `--script`/`--save`) |
| log contains `unknown command` | `AURORA_ERR_PROTO` (script grammar mismatch) |
| child killed by signal, or wall-clock timeout | `AURORA_ERR_IO` / `AURORA_ERR_TIMEDOUT` |

The child's stdout/stderr go to `sim.log`; the last 64 KiB is read after the
run and the last ~640 characters are included in the error string on failure.

### 3.4 State-sharing caveat: MMIO is not persistent

Only device memory is saved to `device.bin`.  Host MMIO register state
(SCRATCH, GRID, BLOCK, FENCE_ACK, …) is re-initialised in each simulator
process.  Therefore:

* `S` pokes and kernel writes persist across submissions; `W` writes do not.
* `LF` reads `<count_mmio>` in the **same** simulator process.  To use it from
  the host, submit a script that sets the register first, e.g.
  `W 0x40 0x21\nLF 0x0 0x20 0x0 0x0 0x40\n`, or let hardware (rasterizer/CP)
  write the register in the same run.  A standalone `aurora_launch_count()`
  after a previous run is only meaningful when the count register is written
  by hardware during that run.

### 3.5 Environment variables

| Variable | Effect |
|---|---|
| `AURORA_BACKEND=mock` | Force the mock backend even when a simulator path is given |
| `AURORA_SIM_TIMEOUT_MS` | Wall-clock timeout for one simulator process (default 300000) |
| `AURORA_SIM_MAX_CYCLES` | Pass `--max-cycles N` to the simulator (useful to bound `R` probes) |
| `AURORA_SIM_VERBOSE=1` | Echo the simulator log to stderr after each run |
| `AURORA_TEST_WORKDIR` | Integration test: use this workdir instead of a temp dir |
| `AURORA_TEST_RASTER=1` | Integration test: probe the `R` command (default: skipped) |
| `AURORA_ENABLE_RASTER=1` | `aurora_run triangle`: allow `R` (also `--raster`) |

## 4. Launch / raster flows

`aurora_launch(dev, code, grid, block, const, entry)`:

1. Validate `grid >= 1`, `1 <= block <= 1024`, code/const inside the 256 MiB
   image, code 8-byte aligned, entry 8-byte aligned, const 4-byte aligned.
2. Emit `L` and run the backend synchronously (the simulator polls `STATUS.done`
   itself).
3. Record the parameters; `aurora_get_last_launch()` exposes them.

`aurora_launch_count(dev, code, block, const, entry, count_mmio)` emits `LF`;
the simulator reads the count register itself and derives
`grid = ceil(count / 32)`.  The host does **not** write that register (per the
backend contract).  `aurora_get_last_launch().grid` is `0` for an `LF` launch
because the grid is derived on-device.

`aurora_raster_start(dev, vbase, tris, fbase, count_addr, w, h)` validates the
framebuffer span (`w*h*4 <= 256 MiB - fbase`), the 4-byte-aligned count address,
and the vertex base, then emits `R`.  `aurora_get_frag_count()` reads a
little-endian u32 from the device-memory address passed as `count_addr`.  The
current RTL does contain the rasterizer/ROP; the probe is opt-in because the
`R` completion contract is not settled (see §7 item 6).

`aurora_fence()` and `aurora_wait()` are satisfied immediately because every
current backend submission is synchronous.  The fence sequence is maintained
host-side for the future timeline/IRQ backend.

## 5. Threading model

* `aurora_device` is **not internally locked**.  Use one device per thread, and
  serialize calls on a device and on each BO.  The simulator backend also owns
  a fixed set of hand-off filenames, so two devices must not share a workdir.
* `aurora_last_error()` and `aurora_last_error_string()` are `_Thread_local`;
  an error in one thread cannot overwrite another thread's error.
* BO `map`/`unmap` are caller-serialized; each map must be paired with exactly
  one unmap, and a mapped BO cannot be freed (`AURORA_ERR_BUSY`).
* The future ioctl backend can relax this to per-object locks, but the C API
  makes no promise beyond the above.

## 6. Error codes

All errors are negative errno-style enum values in `aurora.h`:

| Value | Name | Typical cause |
|---|---|---|
| 0 | `AURORA_OK` | success |
| -1 | `AURORA_ERR_PERM` | permission |
| -2 | `AURORA_ERR_NOENT` | simulator/image/script not found |
| -5 | `AURORA_ERR_IO` | simulator fault/timeout, file I/O |
| -12 | `AURORA_ERR_NOMEM` | device heap or host allocation exhausted |
| -14 | `AURORA_ERR_FAULT` | address/length outside device or BO |
| -16 | `AURORA_ERR_BUSY` | BO still mapped |
| -19 | `AURORA_ERR_NODEV` | backend unavailable |
| -22 | `AURORA_ERR_INVAL` | bad argument, malformed script, bad alignment |
| -34 | `AURORA_ERR_RANGE` | value outside the representable/device range |
| -38 | `AURORA_ERR_NOSYS` | backend does not implement the operation |
| -71 | `AURORA_ERR_PROTO` | missing/short `device.bin`, script grammar mismatch |
| -110 | `AURORA_ERR_TIMEDOUT` | wait or simulator process timeout |

## 7. Contract clarifications and known deviations

These are the places where this implementation pins down or works around the
written contract:

1. **`LF` does not write the count register.**  Per the lead's correction, the
   driver never emits `W <count_mmio> <count>`; the simulator reads the
   register itself.  The host cannot know the count.  Because MMIO does not
   persist across simulator processes, LF is only useful in a script that sets
   the register earlier in the same run (or when hardware writes it).
2. **`--save` must be a full 256 MiB image.**  The backend rejects a short file
   with `AURORA_ERR_PROTO` rather than guessing a partial-dump format.
3. **No-op scripts exit 2 from the simulator.**  A script containing only
   `W/S/D/P/C/G` never sets `STATUS.done`, so `sim/main.cpp` exits 2.  The
   backend treats that as success when no launch/raster ran and the log has no
   FAULT/TIMEOUT.  Scripts with a launch/raster still require `STATUS.done`.
4. **Grid/block are 1-D scalars** (`L code grid block const entry`), matching
   the current MMIO launch registers.  `docs/04-driver-api.md` describes 3-D
   `grid[3]`/`block[3]` for the future dispatch descriptor; the driver API can
   grow a 3-D entry point without changing the backend grammar.
5. **`R`'s `<countaddr>`** is used as a device-memory address by
   `aurora_get_frag_count()`.  The simulator's script contract has no generic
   MMIO-read command; if the rasterizer only exposes the fragment count in an
   MMIO register, a read-back path must be added.  This is an open contract
   question (see the lead checkpoint).
6. **The raster probe is opt-in.**  The RTL top does contain the rasterizer/ROP
   and `R` runs it, but `R` does not set `STATUS.done` in this revision, so the
   simulator's script-level completion check exits 2 after a completed raster
   and the integration test reports a skip.  The probe therefore stays opt-in
   (`AURORA_TEST_RASTER=1`) and `aurora_run triangle` requires `--raster` /
   `AURORA_ENABLE_RASTER=1`; without it the command exits 77 with a clear
   message.  This is a contract gap, not a missing rasterizer.
7. **The former RTL second-indexed-load deviation is fixed.**  With
   `A[i]=100+i`, `B[i]=200+i`, the current RTL returns `C[i]=300+2i`; the
   integration test's strict check now prints `strict indexed-load PASS`.  The
   test still prints a non-fatal note if a future RTL revision regresses.
8. **`#` in `D`/`P` paths is rejected.**  The simulator truncates a line at the
   first `#`, so allowing it in a path would silently change the target file.
9. **`aurora_submit()` is a debug/raw escape hatch.**  It executes arbitrary
   `D`/`P` file writes and MMIO writes with the caller's privileges; it is not
   intended for untrusted input.

## 8. Future ioctl / SoC backend mapping

The public API is deliberately backend-agnostic.  A `linux` backend replaces
`backend_sim.c` with an ioctl-based implementation behind the same
`struct aurora_backend_ops` (or a richer vtable with asynchronous submit):

| Current simulation mechanism | Target ioctl/SoC mechanism |
|---|---|
| `aurora_device_open(path, workdir)` | `open("/dev/aurora")`; `AURORA_IOCTL_VERSION`/`AURORA_IOCTL_INFO`; workdir unused |
| `calloc` 256 MiB image | map system memory (UMA) shared with the CPU; `aurora_mem_*` becomes copy ioctls or direct mappings |
| BO bump/free-list in one image | GEM-like handles: `AURORA_IOCTL_BO_ALLOC/FREE/MMAP`; GPU addresses from the device MMU |
| `aurora_kernel_load` memcpy | `AURORA_IOCTL_BO_WRITE` into a code BO in system memory |
| `aurora_launch` writes script `L` | build `AuroraCmd{DISPATCH}` + `aurora_dispatch_desc` in a BO, write `RING_TAIL`, wait for `FENCE_ACK`/IRQ |
| `aurora_raster_start` writes `R` | `AuroraCmd{DRAW}` + draw descriptor |
| `aurora_fence`/`aurora_wait` | timeline fence object; `WAIT`/IRQ; timeout in ms converted to ns |
| `aurora_context_create/destroy/reset/query` | `AURORA_IOCTL_CTX_*`; ASID/page-table root allocation; `CP_CTX_RESET`/`CP_CTX_CLEAR_FAULT` |
| `aurora_vm_map/unmap` | `AURORA_IOCTL_VM_MAP/UNMAP`; update the per-context GPU page table (G4.4/G4.5) |
| `aurora_bo_alloc_ctx` | GEM-like private handle tied to the context; owner check in the shim |
| `aurora_queue_create/submit/reset/set_priority` | `AURORA_IOCTL_QUEUE_*`; `CP_CTX_BASE/SIZE/TAIL/PRIORITY/RESET` |
| `aurora_fence_*`/`aurora_context_timeline*` | `CP_CTX_FENCE_SEQ/ACK`, `CP_CTX_IRQ_STATUS/MASK`; fence handles owner-scoped in the shim |
| `aurora_submit` raw script | debug-only ioctl (`AURORA_IOCTL_SUBMIT_SCRIPT`), compiled out in production |
| simulator exit code → error | ioctl errno + `IRQ_STATUS`/fault-code mapping to `-EIO`/`-EFAULT`/… |

This ioctl path is optional (the active host direction is the bare-metal
SoC/UMA path); a discrete PCIe card is not in the roadmap.  The script grammar
is a bring-up transport only.  The C API calls
(`aurora_bo_*`, `aurora_kernel_load`, `aurora_launch`, `aurora_raster_*`,
`aurora_fence`, `aurora_wait`) are the stable surface that the Vulkan ICD will
use; none of them exposes a script.

**Bounded G7.5a/G7.5c ioctl header and submission shim.** The clean-room UAPI
header `sw/driver/include/aurora_ioctl.h` pins ABI version 2 and the request
structures/ioctl numbers for `GET_VERSION`, context create/destroy/query/
reset, queue/ring create/destroy/reset/priority/query, legacy `AuroraCmd`
submit, fence wait/query, protected-doorbell arm/ring, single-vector MSI
config/ack/query and the additive G7.5c buffer-object (alloc/free/query),
CPU mmap/munmap offset bounds and Sv39 VM bind/unbind/query families.
`sw/driver/src/` implements the same validation/state machine in-process
(`aurora_shim_ioctl`) over a deterministic mock transport and a Verilator
script transport that drives existing `CP_CTX_*`/`CP_CTX_PT_*`/`CP_VM_*`/
`L2_POLICY_*`/`A2H_*` registers. It records the 256 MiB image through `--save`
and re-programs validated CP/A2H/CP-VM state per script because MMIO does not
persist across simulator processes; real-RTL tests submit vecadd `DISPATCH`,
a 16×16 triangle `DRAW`, protected doorbell/MSI fault evidence, and a bounded
BO/VM-mapped `DISPATCH`+`TIMESTAMP` through the real CP-VM page walker (default
profile CU fetch/data remain physical pass-through). Unsupported forms
(packet rings, >32-bit/multi-vector MSI, >4 contexts, >1 queue per context,
ring >64 KiB, unsupported opcodes, oversized/misaligned/overlapping BO/VM
requests and conflicting roots/VMIDs/cache policies) are rejected loudly with
rollback; no kernel module, DRM ioctl entry, hardware IOMMU/per-process memory
isolation, asynchronous IRQ wait, NVM/live-update or power-fail atomicity is
included. See [`docs/driver-ioctl.md`](driver-ioctl.md) for the exact UAPI,
mapping table, rejection matrix and honest gaps.

## 9. Build, test and run

From `sw/libaurora/`:

```sh
make                       # libaurora.a + aurora_run
make test-unit             # mock-only unit tests (no simulator)
make test-integration SIM=/path/to/aurora_sim
                           # vecadd against the simulator; exit 77 if absent
make test SIM=/path/to/aurora_sim
                           # both; reports a skip when the simulator is absent
```

The compiler flags are `-std=c11 -Wall -Wextra -Werror -pedantic` (plus
`-O2 -g`).  `make` in a checkout without `build/obj_dir/aurora_sim` still builds
everything; `make test` prints the integration skip and succeeds.

Current results (this worktree):

```
$ make test-unit
test_libaurora: PASS (415 checks)

$ make test SIM=/home/aq/ws/gpu/build/obj_dir/aurora_sim
test_libaurora: PASS (415 checks)
test_vecadd: G7.5 context ABI loud-fail PASS (missing CP_CTX hook)
test_vecadd: first launch PASS (C[0..7] = 0 1 2 3 4 5 6 7)
test_vecadd: second launch PASS (state persisted)
test_vecadd: raw script S/pass-through PASS
test_vecadd: LF (count-driven launch) PASS
test_vecadd: strict indexed-load PASS (C[i] = A[i] + B[i])
test_vecadd: raster subtest SKIP: opt-in probe (set AURORA_TEST_RASTER=1)
test_vecadd: PASS (112 checks)
```

Without the simulator (`build/obj_dir/aurora_sim` absent in this worktree):

```
test_libaurora: PASS (415 checks)
test_vecadd: SKIP: simulator not found at '.../build/obj_dir/aurora_sim'
integration test skipped (simulator missing or backend contract not implemented yet)
```

### CLI examples

```sh
# Device/backend information (falls back to the mock if no simulator is found)
./build/aurora_run info

# Self-contained vecadd (embedded kernel, two launches prove state sharing)
./build/aurora_run --sim /path/to/aurora_sim vecadd --repeat 2

# Raw simulator script against an image; dump 32 bytes of results
./build/aurora_run --sim /path/to/aurora_sim \
    --image build/vecadd.img --script my.sim --dump 0x2000:0x20:out.bin

# Rasterizer plumbing (requires a rasterizer; otherwise exits 77)
./build/aurora_run --sim /path/to/aurora_sim --raster triangle
```

`aurora_run` returns 0 on success, 1 on a driver/backend error, 2 on a usage
error, and 77 when the simulator or requested hardware feature is unavailable.
