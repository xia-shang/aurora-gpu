# Bounded kernel/driver ioctl ABI and submission shim (G7.5a)

Status: **implemented as a versioned UAPI header and userspace submission
shim, validated by host/unit tests and a real Verilator RTL end-to-end
submission**. There is **no Linux kernel module, DRM device or `/dev/aurora`
syscall entry** in this tree; `aurora_shim_ioctl()` is an in-process ioctl
dispatcher implementing the same validation/state machine for the bounded
slice. The mock transport is deterministic and the Verilator transport drives
the existing `CP_CTX_*` ring bank and the top-level `ProtectedDoorbell`
(`A2H_*`) window through the existing simulator script interface (no RTL,
MMIO-window or wire-format change).

## 1. Files and layout

| Path | Purpose |
|---|---|
| `sw/driver/include/aurora_ioctl.h` | Versioned clean-room UAPI header: request header, fixed-width request/response structs, flags, limits, error codes and Linux-compatible ioctl request numbers |
| `sw/driver/include/aurora_shim.h` | Userspace submission shim API (`aurora_shim_open/close`, raw `aurora_shim_ioctl`, typed wrappers, flat-image memory helpers) |
| `sw/driver/src/aurora_shim.c` | Request/version/size/flag/handle validation, bounded state machine, deterministic mock transport |
| `sw/driver/src/aurora_shim_sim.c` | Verilator transport using `aurora_sim` scripts (`W/S/C/X/Y/RG/D/E`) to program existing CP/A2H registers and parse `RG` results |
| `sw/driver/Makefile` | Builds `libaurora_driver.a`, `test_aurora_ioctl` and `test_aurora_ioctl_rtl` |
| `tests/driver/test_aurora_ioctl.c` | 283-check host unit test over the ioctl ABI, version/size/unsupported matrix, mock contexts/queues/fences/doorbell/MSI and negative paths |
| `tests/driver/test_aurora_ioctl_rtl.c` | 120-check real-RTL integration test: capability probe, real vecadd DISPATCH + fence, protected doorbell/MSI, generation rotation/fault, real 16×16 triangle DRAW |

The header is deliberately independent of `<linux/ioctl.h>`: it defines the
standard `_IOC` field layout itself (`AURORA_IOC*`, magic `0xA7`) so the same
header can later be included by a kernel module with `_IOWR(AURORA_IOCTL_MAGIC,
nr, struct ...)` unchanged.

## 2. Conventions and versioning

Every request begins with `struct aurora_ioctl_hdr`:

```c
struct aurora_ioctl_hdr {
    uint32_t abi_version; /* AURORA_IOCTL_ABI_VERSION = 1 */
    uint32_t size;        /* sizeof(enclosing request struct) */
    uint32_t flags;       /* per-command bits; zero if none defined */
    uint32_t reserved;    /* must be zero */
};
```

The dispatcher checks all four fields before touching any other member:

| Case | Result |
|---|---|
| Unknown request number or wrong magic | `AURORA_IOCTL_ERR_NOSYS` (`-ENOSYS`) |
| `abi_version != AURORA_IOCTL_ABI_VERSION` | `AURORA_IOCTL_ERR_PROTO` (`-EPROTO`), error names the version |
| `size != sizeof(request struct)` | `AURORA_IOCTL_ERR_PROTO`, error names the size |
| `reserved != 0` | `AURORA_IOCTL_ERR_INVAL` (`-EINVAL`) |
| Recognized but unsupported flag (packet ring, multi-vector MSI) | `AURORA_IOCTL_ERR_NOSYS` |
| Unknown flag bit | `AURORA_IOCTL_ERR_INVAL` |

All status values are negative errno-style codes
(`AURORA_IOCTL_ERR_PERM/NOENT/IO/NOMEM/FAULT/BUSY/NODEV/INVAL/RANGE/NOSYS/
PROTO/TIMEDOUT`), matching the rest of the driver stack. Out-parameters are
documented per structure; failure does not silently truncate or ignore a
request to become a no-op.

Requests and typed wrappers clear a per-handle thread-local-style error
(`aurora_shim_last_error()` / `aurora_shim_last_error_string()`); successful
calls clear it to `OK`.

## 3. Ioctl operations and hardware mapping

All operations map onto existing documented ABI surfaces; no new register,
MCU mailbox opcode or CP format is introduced.

| Ioctl | Request | Hardware / ABI mapping |
|---|---|---|
| `AURORA_IOCTL_GET_VERSION` (`0x00`) | `aurora_ioctl_version` | Reads `MAGIC` (`0x0000`), `VERSION` (`0x0004`), `CP_CTX_COUNT` (`0x13a8`, expects 4) and `A2H_CAP` (`0x24e0`, expects `0x0007_0801`) on RTL; returns ABI/driver/device version, capability bits and limits |
| `AURORA_IOCTL_CTX_CREATE` (`0x10`) | `aurora_ioctl_ctx_create` | Allocates an 8-bit ASID and a bounded context handle; reserves one of the four CP hardware contexts (`CP_CTX_SEL` 0..3) and returns its id |
| `AURORA_IOCTL_CTX_DESTROY` (`0x11`) | `aurora_ioctl_ctx_destroy` | Rejects while a queue is live (`EBUSY`); releases handle/slot bookkeeping |
| `AURORA_IOCTL_CTX_RESET` (`0x12`) | `aurora_ioctl_ctx_reset` | `CP_CTX_SEL` + `CP_CTX_RESET=1` + `CP_CTX_CLEAR_FAULT` + `CP_CTX_IRQ_CLEAR`; clears fault/timeline/ring runtime state for that context only |
| `AURORA_IOCTL_CTX_QUERY` (`0x13`) | `aurora_ioctl_ctx_query` | Returns `hw_context`, ASID, queue count, fault code/address, reset count, submitted/completed fence timeline |
| `AURORA_IOCTL_QUEUE_CREATE` (`0x20`) | `aurora_ioctl_queue_create` | Validates a power-of-two ring 64 B..64 KiB, 64 B-aligned nonzero base `< 2^40`, priority 0..3, engine 0/1/2; programs `CP_CTX_BASE_LO/HI`, `CP_CTX_SIZE`, `CP_CTX_PRIORITY`, `CP_CTX_ENGINE`, legacy ring mode, physical pass-through (`PT_ENABLE=0`); with `QUEUE_F_PROTECTED_DOORBELL` also arms an `A2H_*` slot (`Q_SEL/Q_BASE_LO/Q_SIZE/Q_OWNER/Q_ATTR/Q_ARM`) and returns its 4-bit generation |
| `AURORA_IOCTL_QUEUE_DESTROY` (`0x21`) | `aurora_ioctl_queue_destroy` | Removes the queue/ring handle (bounded slice: one queue per context) |
| `AURORA_IOCTL_QUEUE_RESET` (`0x22`) | `aurora_ioctl_queue_reset` | `CP_CTX_RESET`/clear-fault/IRQ-clear for the owning context; resets ring head/tail/fence counters |
| `AURORA_IOCTL_QUEUE_SET_PRIORITY` (`0x23`) | `aurora_ioctl_queue_set_priority` | Updates 2-bit CP priority used on subsequent programming |
| `AURORA_IOCTL_QUEUE_QUERY` (`0x24`) | `aurora_ioctl_queue_query` | Returns ring base/size/head/tail, priority/engine, flags, counters and ProtectedDoorbell slot/generation/owner/accepted/fault evidence |
| `AURORA_IOCTL_QUEUE_SUBMIT` (`0x25`) | `aurora_ioctl_queue_submit` | Writes one 16-byte `AuroraCmd` header at `ring_tail & (ring_size-1)`; validates opcode (`NOP/DISPATCH/DRAW/FENCE/TIMESTAMP`), flags (`FENCE_AFTER`, `IRQ_ON_COMPLETE`), descriptor CP-ABI syntax and address ranges; programs `CP_CTX_FENCE_SEQ` when fenced, `CP_CTX_TAIL`, waits for `CP_CTX_HEAD` and `CP_CTX_FENCE_ACK`; in protected mode rings `A2H_DB_RING` first and returns doorbell/CP fault evidence |
| `AURORA_IOCTL_FENCE_WAIT` (`0x30`) | `aurora_ioctl_fence_wait` | Waits on the per-context sequence timeline; a completed/zero sequence succeeds, a future sequence returns `TIMEDOUT` with `completed_sequence` |
| `AURORA_IOCTL_FENCE_QUERY` (`0x31`) | `aurora_ioctl_fence_query` | Queries submitted/completed timeline and signaling/fault state for a context |
| `AURORA_IOCTL_DOORBELL_ARM` (`0x40`) | `aurora_ioctl_doorbell_arm` | Rotates the `A2H` generation (1..15, wrapping) and arms the queue’s slot; returns slot/owner/generation |
| `AURORA_IOCTL_DOORBELL_RING` (`0x41`) | `aurora_ioctl_doorbell_ring` | Writes `A2H_DB_RING` with `qid/generation/owner/tail`; hardware validates and either accepts or latches `A2H_FAULTS/LAST_FAULT/FAULT_ADDR/DATA` (codes `0x61..0x68`), returned in the same request with `ERR_FAULT` |
| `AURORA_IOCTL_MSI_CONFIG` (`0x50`) | `aurora_ioctl_msi_config` | Validates a single 32-bit target (`nonzero`, 4 B aligned, `< 0x1000_0000`), data word and 2-bit source mask; programs `A2H_MSI_ADDR_LO/HI`, `DATA`, `MASK`, `CTL` (bit2 clears the fault latch/evidence) and returns `A2H_STATUS/PENDING/DELIVERED` |
| `AURORA_IOCTL_MSI_ACK` (`0x51`) | `aurora_ioctl_msi_ack` | W1C pending/sent bits `[1:0]` through `A2H_MSI_ACK` |
| `AURORA_IOCTL_MSI_QUERY` (`0x52`) | `aurora_ioctl_msi_query` | Returns configured address/data/mask/enable, reconstructed `A2H_STATUS` bit view, pending, delivered and fault evidence |

### 3.1 MCU mailbox / CP / ProtectedDoorbell mapping

The bounded shim uses the direct CP context bank and `ProtectedDoorbell`
window because its Verilator transport cannot persist host MMIO across
processes. The same operations correspond to existing MCU firmware surfaces
when a firmware-mediated boot path is used (no firmware format changes):

| Shim ioctl | Direct host path (implemented) | Existing MCU mailbox equivalent (`docs/11-gpu-mcu.md` §4) |
|---|---|---|
| context create/config/reset | `CP_CTX_SEL/BASE/SIZE/PRIORITY/ENGINE/PT/TAIL`, `CP_CTX_RESET` | `MCU_CMD_CTX_CONFIG` (`0x10`), `MCU_CMD_CTX_SWITCH` (`0x16`), context/reset fields |
| queue submit + fence | ring header + `CP_CTX_FENCE_SEQ_*` + `CP_CTX_TAIL` | `MCU_CMD_DOORBELL` (`0x11`), `MCU_CMD_FENCE_WAIT` (`0x12`), `MCU_CMD_CP_HEAD` (`0x14`), `MCU_CMD_CP_STATUS` (`0x13`) |
| protected doorbell | `A2H_Q_*` + `A2H_DB_RING` | A2h hardware-protected engine on the same queue table (firmware legacy doorbell window remains independent) |
| MSI | `A2H_MSI_*` + `A2H_CTL` | same A2h single-vector engine; firmware/MCU IRQ edges feed pending bit1 |
| fence query/reset | `CP_CTX_FENCE_ACK_*`, `CP_CTX_FAULT`, `CP_CTX_RESET` | `MCU_CMD_FENCE_WAIT`, `MCU_CMD_CP_STATUS`, `MCU_CMD_SCHED_RESET` (`0x44`) |

The protected doorbell commits queue tail/notification state and raises the
MSI event; it does **not** execute the ring itself. `QUEUE_SUBMIT` therefore
writes the ring header and rings `CP_CTX_TAIL` for execution after the
protected-doorbell validation, matching the documented A2h consumer path.

## 4. Bounded forms and explicit rejection matrix

Limits are returned by `GET_VERSION` and enforced by the dispatcher:
4 contexts, 1 queue/ring per context in this bounded slice, ring 64 B..64 KiB
power of two, 8 A2H queue slots, 1 MSI vector and a 32-bit MSI target below
`0x1000_0000`. Unsupported/invalid forms fail with no partial hidden state:

| Form | Result |
|---|---|
| `abi_version` other than 1, or wrong request `size` | `ERR_PROTO` |
| Unknown request/magic, unknown descriptor opcode (`COPY/FILL/WAIT/...`) | `ERR_NOSYS` |
| `QUEUE_F_PACKET_RING` (type-3 packet stream) | `ERR_NOSYS`; legacy 16-byte `AuroraCmd` only |
| `MSI_F_MULTIVECTOR` or MSI target with nonzero upper 32 bits | `ERR_NOSYS`; single 32-bit vector only |
| >4 live contexts, >1 queue per context, no free A2H slot | `ERR_NOMEM` / `ERR_BUSY` |
| Ring size <64, not power of two, >64 KiB, base zero/unaligned, outside 256 MiB image | `ERR_INVAL` / `ERR_RANGE` / `ERR_FAULT` |
| Overlapping live rings | `ERR_BUSY` |
| Priority >3, engine class 3, owner >255, ASID >255 | `ERR_RANGE` / `ERR_INVAL` |
| Duplicate/explicit-in-use ASID | `ERR_BUSY` |
| Submit to faulted context, or destroy context with live queue | `ERR_BUSY`; reset/queue-destroy first |
| Misaligned/out-of-range descriptor or timestamp address, malformed descriptor grid/block/flags/alignment/viewport | `ERR_INVAL` / `ERR_FAULT` before ringing the ring |
| NOP/FENCE with nonzero caller payload; FENCE sequence is shim-assigned | `ERR_INVAL` |
| Future fence sequence wait | `ERR_TIMEDOUT` with `completed_sequence` |
| A2H stale generation/owner mismatch/bad queue/unarmed/disabled/bad tail/config/MSI fault | `ERR_FAULT`, with `fault_code`, `fault_source`, `fault_addr`, `fault_data` and queue last-reason returned/preserved |
| Missing simulator executable / missing fixture | open fails (`NOENT`), integration test exits 77 (skip) |
| Simulator script protocol mismatch / short image | `ERR_PROTO`; device script failure `ERR_IO` |

Hardware faults latch per-context fault code/address (CP path) or A2H global
fault evidence (doorbell/MSI path); they are not silently turned into success.
`CTX_RESET`/`QUEUE_RESET`/`MSI_CONFIG` clear the documented state only.

## 5. Simulator transport contract and limits

The Verilator transport runs one existing `aurora_sim` process per operation
using already-supported script commands (`W`, `S`, `C`, `X`, `Y`, `RG`, `E`,
`FW`) and existing registers only. Because the bring-up simulator starts a new
process and reinitializes host MMIO each time (`docs/driver-impl.md` §3.4),
the shim:

* writes the flat device image before each script and reloads the full 256 MiB
  `--save` image after scripts that can write device memory;
* re-programs the validated CP context and A2H slot/MSI state from its host
  state before each script, rotating the A2H generation to the host-tracked
  value with `A2H_Q_ARM` writes;
* stages the ring so the fresh CP process executes only the newly submitted
  command: earlier 16-byte ring slots are temporarily NOP-staged while the CP
  runs and the user’s ring bytes are restored afterward, so ring wrap works
  and completed commands are not replayed;
* waits inside the script on real `CP_CTX_HEAD` and `CP_CTX_FENCE_ACK` for
  submission operations (the CP/A2H fence and MSI write really execute), while
  `FENCE_WAIT`/`FENCE_QUERY` report the host-tracked completed timeline;
* verifies `MAGIC`, `VERSION`, `CP_CTX_COUNT` and `A2H_CAP` on the RTL probe
  and parses all `RG` register results in order.

This is an honest bring-up transport, not a claim of an asynchronous kernel
backend: `QUEUE_SUBMIT` completes synchronously before returning, MMIO is
replayed rather than persistent, and MSI pending/delivered counters are
accumulated from per-script deltas. A real kernel backend would keep MMIO
live, wait on the fence IRQ, and preserve pending state across calls.

## 6. Honest gaps (separate backlog)

* **No Linux kernel module, DRM device, `/dev/aurora` char device or real
  ioctl syscall handler**; the UAPI header is ready for one and the shim
  implements the exact request validation/state machine in user space.
* **No BO/VM/mmap ioctl family** in this bounded slice; `aurora_shim_mem_read`
  and `aurora_shim_mem_write` stage/read the flat bring-up device image
  (explicitly not an ioctl) and a production module would replace them with
  buffer-object/VM operations. The CP descriptor path assumes physical
  pass-through (the default profile); `CP_CTX_PT_ENABLE` is programmed 0.
* **One queue/ring per context** and legacy 16-byte `AuroraCmd` only; packet
  streams, COPY/FILL/WAIT commands, multiple queues per context and indirect
  command buffers are rejected with `NOSYS`.
* **Single A2H MSI vector with 32-bit target only**; multi-vector routing and
  64-bit/wider MSI targets are rejected with `NOSYS`.
* **No firmware/mailbox runtime path in the shim**; the equivalent MCU
  mailbox commands are documented in §3.1 but no new firmware opcode or wire
  format was added. Direct CP/A2H programming is used so the simulator
  transport can run without booting firmware for every ioctl.
* **No NVM/live firmware update, power-fail atomicity, per-process
  MMIO/IOMMU permission boundary or asynchronous interrupt-driven fence
  wait**; owner/generation and MSI pending are the existing bounded hardware
  token/state contracts, not a security boundary.
* **Simulator transport replay semantics** above (synchronous submissions,
  per-script state reprogramming, host-accumulated MSI counters, bounded ring
  staging).

## 7. Build and tests

From the repository root (simulator previously built with `JOBS=2
scripts/build_sim.sh`):

```sh
make -C sw/driver test-unit     # 283 checks, mock transport (no simulator)
make -C sw/driver test-rtl      # 120 checks, real RTL vecadd + triangle
make driver                     # libaurora tests + bounded ioctl shim tests
```

Or via CTest after configuring `sw/vulkan` with `AURORA_SIM`:

```sh
cmake -S sw/vulkan -B build/vulkan -DAURORA_SIM="$PWD/build/obj_dir/aurora_sim"
cmake --build build/vulkan --target test_aurora_ioctl test_aurora_ioctl_rtl
ctest --test-dir build/vulkan -R '^driver_ioctl_(unit|rtl)$' --output-on-failure
```

The RTL integration test (`tests/driver/test_aurora_ioctl_rtl.c`) requires the
simulator and assembled vecadd/triangle fixtures; without them it exits 77
(CTest SKIP). It checks the real version/capability probe, real vecadd
`DISPATCH`+fence output (32 words), protected doorbell/MSI delivery into device
memory with neighbor sentinels, generation rotation and hardware stale-
generation fault evidence, and a real 16×16 triangle `DRAW` pixel buffer.
