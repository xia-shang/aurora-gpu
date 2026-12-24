# Bounded kernel/driver ioctl ABI and submission shim (G7.5a/G7.5c)

Status: **implemented as a versioned UAPI header and userspace submission
shim, validated by host/unit tests and a real Verilator RTL end-to-end
submission**. There is **no Linux kernel module, DRM device or `/dev/aurora`
syscall entry** in this tree; `aurora_shim_ioctl()` is an in-process ioctl
dispatcher implementing the same validation/state machine for the bounded
slice. The mock transport is deterministic and the Verilator transport drives
the existing `CP_CTX_*` ring bank, the existing per-context CP-VM/page-table
registers (`CP_CTX_PT_*`, `CP_VM_FLUSH*`), the existing L2 policy registers
and the top-level `ProtectedDoorbell` (`A2H_*`) window through the existing
simulator script interface (no RTL, MMIO-window or wire-format change).

G7.5c extends the ABI additively to **ABI version 2**: bug-free version-1
request layouts are unchanged, and the new buffer-object (BO), CPU-mmap and
Sv39 virtual-memory bind/unbind/query request families are added with pinned
structure sizes and loud rejection for version/size/flag/unsupported forms.
The default hardware profile remains physical pass-through on CU fetch/data
(`useMmu=false`); contexts without VM bindings keep the legacy physical CP
ring/descriptor path unchanged.

## 1. Files and layout

| Path | Purpose |
|---|---|
| `sw/driver/include/aurora_ioctl.h` | Versioned clean-room UAPI header: request header, fixed-width request/response structs, flags, limits, error codes and Linux-compatible ioctl request numbers |
| `sw/driver/include/aurora_shim.h` | Userspace submission shim API (`aurora_shim_open/close`, raw `aurora_shim_ioctl`, typed wrappers for contexts/queues/fences/doorbell/MSI/BO/MMAP/VM, flat-image memory helpers) |
| `sw/driver/src/aurora_shim.c` | Request/version/size/flag/handle validation, bounded state machine, deterministic mock transport, BO/page allocator and Sv39 page-table builder |
| `sw/driver/src/aurora_shim_sim.c` | Verilator transport using `aurora_sim` scripts (`W/S/C/X/Y/RG/D/E`) to program existing CP/A2H/CP-VM/L2-policy registers and parse `RG` results |
| `sw/driver/Makefile` | Builds `libaurora_driver.a`, `test_aurora_ioctl` and `test_aurora_ioctl_rtl` |
| `tests/driver/test_aurora_ioctl.c` | 669-check host unit test over the ABI, version/size/unsupported matrix, mock contexts/queues/fences/doorbell/MSI, BO/CPU-mmap bounds and VM bind/unbind/page-table rollback |
| `tests/driver/test_aurora_ioctl_rtl.c` | 193-check real-RTL integration test: capability probe, real vecadd DISPATCH + fence, protected doorbell/MSI, generation rotation/fault, real 16×16 triangle DRAW, and G7.5c BO/VM translated CP-VM ring/descriptor/TIMESTAMP mapping |

The header is deliberately independent of `<linux/ioctl.h>`: it defines the
standard `_IOC` field layout itself (`AURORA_IOC*`, magic `0xA7`) so the same
header can later be included by a kernel module with `_IOWR(AURORA_IOCTL_MAGIC,
nr, struct ...)` unchanged.

## 2. Conventions and versioning

Every request begins with `struct aurora_ioctl_hdr`:

```c
struct aurora_ioctl_hdr {
    uint32_t abi_version; /* AURORA_IOCTL_ABI_VERSION = 2 */
    uint32_t size;        /* sizeof(enclosing request struct) */
    uint32_t flags;       /* per-command bits; zero if none defined */
    uint32_t reserved;    /* must be zero */
};
```

The dispatcher checks all four fields before touching any other member:

| Case | Result |
|---|---|
| Unknown request number or wrong magic | `AURORA_IOCTL_ERR_NOSYS` (`-ENOSYS`) |
| `abi_version != AURORA_IOCTL_ABI_VERSION` (including old version 1) | `AURORA_IOCTL_ERR_PROTO` (`-EPROTO`), error names the version |
| `size != sizeof(request struct)` | `AURORA_IOCTL_ERR_PROTO`, error names the size |
| `reserved != 0` (header or request reserved words) | `AURORA_IOCTL_ERR_INVAL` (`-EINVAL`) |
| Recognized but unsupported flag (packet ring, multi-vector MSI) | `AURORA_IOCTL_ERR_NOSYS` |
| Unknown flag bit | `AURORA_IOCTL_ERR_INVAL` |

All status values are negative errno-style codes
(`AURORA_IOCTL_ERR_PERM/NOENT/IO/NOMEM/FAULT/BUSY/NODEV/INVAL/RANGE/NOSYS/
PROTO/TIMEDOUT`), matching the rest of the driver stack. Out-parameters are
documented per structure; failure does not silently truncate or ignore a
request to become a no-op.

Requests and typed wrappers clear a per-handle error
(`aurora_shim_last_error()` / `aurora_shim_last_error_string()`); successful
calls clear it to `OK`.

## 3. Ioctl operations and hardware mapping

All operations map onto existing documented ABI surfaces; no new register,
MCU mailbox opcode or CP format is introduced.

| Ioctl | Request | Hardware / ABI mapping |
|---|---|---|
| `AURORA_IOCTL_GET_VERSION` (`0x00`) | `aurora_ioctl_version` | Reads `MAGIC` (`0x0000`), `VERSION` (`0x0004`), `CP_CTX_COUNT` (`0x13a8`, expects 4) and `A2H_CAP` (`0x24e0`, expects `0x0007_0801`) on RTL; returns ABI version 2 (`0x0002_0000` driver), capability bits (including BO/CPU-mmap/VM-bind/root bits) and limits |
| `AURORA_IOCTL_CTX_CREATE` (`0x10`) | `aurora_ioctl_ctx_create` | Allocates an 8-bit ASID and a bounded context handle; reserves one of the four CP hardware contexts (`CP_CTX_SEL` 0..3) and returns its id |
| `AURORA_IOCTL_CTX_DESTROY` (`0x11`) | `aurora_ioctl_ctx_destroy` | Rejects while a queue or context-private BO is live (`EBUSY`); releases VM bindings/page tables, private root reservation and handle/slot bookkeeping |
| `AURORA_IOCTL_CTX_RESET` (`0x12`) | `aurora_ioctl_ctx_reset` | `CP_CTX_SEL` + `CP_CTX_RESET=1` + `CP_CTX_CLEAR_FAULT` + `CP_CTX_IRQ_CLEAR`; clears fault/timeline/ring runtime state for that context only while preserving VM bindings/page tables |
| `AURORA_IOCTL_CTX_QUERY` (`0x13`) | `aurora_ioctl_ctx_query` | Returns `hw_context`, ASID, queue count, fault code/address, reset count, submitted/completed fence timeline |
| `AURORA_IOCTL_QUEUE_CREATE` (`0x20`) | `aurora_ioctl_queue_create` | Validates a power-of-two ring 64 B..64 KiB, 64 B-aligned nonzero base `< 2^40`, priority 0..3, engine 0/1/2; programs `CP_CTX_BASE_LO/HI`, `CP_CTX_SIZE`, `CP_CTX_PRIORITY`, `CP_CTX_ENGINE`, legacy ring mode; with no VM binding the base is physical and `PT_ENABLE=0`, with active VM bindings the base is a context VA resolved R/W to the ring BO backing; with `QUEUE_F_PROTECTED_DOORBELL` also arms an `A2H_*` slot (`Q_SEL/Q_BASE_LO/Q_SIZE/Q_OWNER/Q_ATTR/Q_ARM`) and returns its 4-bit generation |
| `AURORA_IOCTL_QUEUE_DESTROY` (`0x21`) | `aurora_ioctl_queue_destroy` | Removes the queue/ring handle (bounded slice: one queue per context) |
| `AURORA_IOCTL_QUEUE_RESET` (`0x22`) | `aurora_ioctl_queue_reset` | `CP_CTX_RESET`/clear-fault/IRQ-clear for the owning context; resets ring head/tail/fence counters |
| `AURORA_IOCTL_QUEUE_SET_PRIORITY` (`0x23`) | `aurora_ioctl_queue_set_priority` | Updates 2-bit CP priority used on subsequent programming |
| `AURORA_IOCTL_QUEUE_QUERY` (`0x24`) | `aurora_ioctl_queue_query` | Returns ring size/head/tail, priority/engine, flags, counters and ProtectedDoorbell slot/generation/owner/accepted/fault evidence |
| `AURORA_IOCTL_QUEUE_SUBMIT` (`0x25`) | `aurora_ioctl_queue_submit` | Writes one 16-byte `AuroraCmd` header at `ring_tail & (ring_size-1)`; validates opcode (`NOP/DISPATCH/DRAW/FENCE/TIMESTAMP`), flags (`FENCE_AFTER`, `IRQ_ON_COMPLETE`), descriptor CP-ABI syntax and address ranges; with active VM bindings resolves descriptor/timestamp payload VAs in the owning context (READ for DISPATCH/DRAW, WRITE for TIMESTAMP) and latches CP-VM fault `0x4a`/`0x4b` on unmapped/wrong-permission payloads without ring mutation; programs `CP_CTX_FENCE_SEQ` when fenced, `CP_CTX_TAIL`, waits for `CP_CTX_HEAD` and `CP_CTX_FENCE_ACK`; in protected mode rings `A2H_DB_RING` first and returns doorbell/CP fault evidence |
| `AURORA_IOCTL_FENCE_WAIT` (`0x30`) | `aurora_ioctl_fence_wait` | Waits on the per-context sequence timeline; a completed/zero sequence succeeds, a future sequence returns `TIMEDOUT` with `completed_sequence` |
| `AURORA_IOCTL_FENCE_QUERY` (`0x31`) | `aurora_ioctl_fence_query` | Queries submitted/completed timeline and signaling/fault state for a context |
| `AURORA_IOCTL_DOORBELL_ARM` (`0x40`) | `aurora_ioctl_doorbell_arm` | Rotates the `A2H` generation (1..15, wrapping) and arms the queue’s slot; returns slot/owner/generation |
| `AURORA_IOCTL_DOORBELL_RING` (`0x41`) | `aurora_ioctl_doorbell_ring` | Writes `A2H_DB_RING` with `qid/generation/owner/tail`; hardware validates and either accepts or latches `A2H_FAULTS/LAST_FAULT/FAULT_ADDR/DATA` (codes `0x61..0x68`), returned in the same request with `ERR_FAULT` |
| `AURORA_IOCTL_MSI_CONFIG` (`0x50`) | `aurora_ioctl_msi_config` | Validates a single 32-bit target (`nonzero`, 4 B aligned, `< 0x1000_0000`), data word and 2-bit source mask; programs `A2H_MSI_ADDR_LO/HI`, `DATA`, `MASK`, `CTL` (bit2 clears the fault latch/evidence) and returns `A2H_STATUS/PENDING/DELIVERED` |
| `AURORA_IOCTL_MSI_ACK` (`0x51`) | `aurora_ioctl_msi_ack` | W1C pending/sent bits `[1:0]` through `A2H_MSI_ACK` |
| `AURORA_IOCTL_MSI_QUERY` (`0x52`) | `aurora_ioctl_msi_query` | Returns configured address/data/mask/enable, reconstructed `A2H_STATUS` bit view, pending, delivered and fault evidence |
| `AURORA_IOCTL_BO_ALLOC` (`0x60`) | `aurora_ioctl_bo_alloc` | Validates nonzero BO size `<= 16 MiB`, BO flags (`HOST_VISIBLE`, `UNCACHED`; unknown rejected), cache policy `0..2`, optional private owner context (0 = device-global); allocates a page-aligned zeroed contiguous region in the 256 MiB device image, returns a monotonic process-local handle, `gpu_addr`, page-rounded `alloc_size`; no new MMIO |
| `AURORA_IOCTL_BO_FREE` (`0x61`) | `aurora_ioctl_bo_free` | Rejects while any CPU mapping or VM binding references the BO (`EBUSY`); releases the reserved image pages |
| `AURORA_IOCTL_BO_QUERY` (`0x62`) | `aurora_ioctl_bo_query` | Handle lookup/export metadata: flags, requested size, allocated size, GPU address, owner context id, cache policy, live CPU-map and VM-binding counts |
| `AURORA_IOCTL_BO_MMAP` (`0x63`) | `aurora_ioctl_bo_mmap` | Requires `HOST_VISIBLE`; validates 4 KiB-aligned offset, nonzero size and `offset+size <= BO size`; rejects overlapping/double maps (`EBUSY`) and bounded map-slot exhaustion; returns the flat-image `mmap_offset` (`gpu_addr+offset`) and map count (bounds/offset metadata over the flat device image, not an OS VMA) |
| `AURORA_IOCTL_BO_MUNMAP` (`0x64`) | `aurora_ioctl_bo_munmap` | Requires an exact live `(offset,size)` CPU mapping (`NOENT` otherwise) and returns the remaining map count |
| `AURORA_IOCTL_VM_BIND` (`0x70`) | `aurora_ioctl_vm_bind` | Validates context, BO ownership (private BO only in owner context; `EPERM` otherwise), 4 KiB-aligned nonzero VA/BO-offset/size within the 40-bit VA limit and BO bounds, permission flags (`0` = RWX), cache policy `0..2` and VMID `0..255` (0 = context default ASID); validates page-table root (auto 4 KiB root or explicit 4 KiB-aligned root inside the 256 MiB aperture not overlapping live allocations; `pt_size` must be 4096, `0` only for auto); builds real Sv39 root/L1/L0 page tables in device memory with A/D + permission leaves; rejects overlapping/double maps (`EBUSY`); programs existing `CP_CTX_SEL`, `CP_CTX_PT_ENABLE=0`, `CP_CTX_PT_SATP_LO/HI` (MODE=8 Sv39 + context ASID + root PPN), `CP_CTX_PT_VMID`, `L2_POLICY_CTL` policy, `CP_CTX_PT_ENABLE=1` and pulses `CP_VM_FLUSH`; returns root/size/effective VMID/mapping count; rollback restores page tables/counts/BO refs on failure |
| `AURORA_IOCTL_VM_UNBIND` (`0x71`) | `aurora_ioctl_vm_unbind` | Requires an exact live VA+size mapping (`NOENT` otherwise); clears leaf PTEs, decrements the BO VM reference, disables translation when the last mapping is removed and reprograms `CP_CTX_PT_ENABLE=0`; rollback restores PTEs/mapping on failure |
| `AURORA_IOCTL_VM_QUERY` (`0x72`) | `aurora_ioctl_vm_query` | Returns context VM state flags, page-table root/size, effective VMID, ASID, cache policy and live mapping count |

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
| BO/CPU mmap/VM bind | flat 256 MiB device-image BO pages + `CP_CTX_PT_ENABLE/SATP_LO/SATP_HI/VMID` + `CP_VM_FLUSH` + `L2_POLICY_CTL` | queue descriptor page-table/VMID fields (`SCHED_CONFIG` words 10..12) and MCU aperture memory; no new firmware command added |

The protected doorbell commits queue tail/notification state and raises the
MSI event; it does **not** execute the ring itself. `QUEUE_SUBMIT` therefore
writes the ring header and rings `CP_CTX_TAIL` for execution after the
protected-doorbell validation, matching the documented A2h consumer path.

## 4. Bounded forms and explicit rejection matrix

Limits are returned by `GET_VERSION` and enforced by the dispatcher:
4 contexts, 1 queue/ring per context in this bounded slice, ring 64 B..64 KiB
power of two, 8 A2H queue slots, 1 MSI vector and a 32-bit MSI target below
`0x1000_0000`; up to 64 BOs, 16 MiB per BO, 4 CPU maps per BO, 16 VM mappings
and 64 page-table pages per context, 4 KiB Sv39 pages and a 40-bit VA/PA
limit. Unsupported/invalid forms fail with no partial hidden state:

| Form | Result |
|---|---|
| `abi_version` other than 2 (including version 1), or wrong request `size` | `ERR_PROTO` |
| Unknown request/magic, unknown descriptor opcode (`COPY/FILL/WAIT/...`) | `ERR_NOSYS` |
| `QUEUE_F_PACKET_RING` (type-3 packet stream) | `ERR_NOSYS`; legacy 16-byte `AuroraCmd` only |
| `MSI_F_MULTIVECTOR` or MSI target with nonzero upper 32 bits | `ERR_NOSYS`; single 32-bit vector only |
| >4 live contexts, >1 queue per context, no free A2H slot | `ERR_NOMEM` / `ERR_BUSY` |
| Ring size <64, not power of two, >64 KiB, base zero/unaligned, outside 256 MiB image | `ERR_INVAL` / `ERR_RANGE` / `ERR_FAULT` |
| Overlapping live rings | `ERR_BUSY` |
| Priority >3, engine class 3, owner >255, ASID >255 | `ERR_RANGE` / `ERR_INVAL` |
| Duplicate/explicit-in-use ASID | `ERR_BUSY` |
| Submit to faulted context, destroy context with live queue/private BO | `ERR_BUSY`; reset/free first |
| Misaligned/out-of-range descriptor or timestamp address, malformed descriptor grid/block/flags/alignment/viewport | `ERR_INVAL` / `ERR_FAULT` before ringing the ring |
| NOP/FENCE with nonzero caller payload; FENCE sequence is shim-assigned | `ERR_INVAL` |
| Future fence sequence wait | `ERR_TIMEDOUT` with `completed_sequence` |
| A2H stale generation/owner mismatch/bad queue/unarmed/disabled/bad tail/config/MSI fault | `ERR_FAULT`, with `fault_code`, `fault_source`, `fault_addr`, `fault_data` and queue last-reason returned/preserved |
| BO alloc size 0 / >16 MiB, unknown BO flag, cache policy >2, missing owner context | `ERR_INVAL` / `ERR_RANGE` / `ERR_NOENT` |
| BO table full, device image exhausted, CPU-map slots full, page-table table/page budget exhausted | `ERR_NOMEM` |
| BO free while CPU-mapped or VM-bound; BO mmap of device-only BO | `ERR_BUSY` / `ERR_NOSYS` |
| CPU mmap zero size, unaligned offset, `offset+size` overflow/outside BO; overlapping or duplicate CPU map; munmap without exact match | `ERR_INVAL` / `ERR_FAULT` / `ERR_BUSY` / `ERR_NOENT` |
| VM bind zero/misaligned VA/offset/size, VA >40-bit, range outside BO, unknown flags, invalid cache policy/VMID | `ERR_INVAL` / `ERR_FAULT` / `ERR_RANGE` |
| VM bind invalid explicit root (misaligned/outside aperture/overlapping live allocation), root size !=4096, explicit root with size 0 | `ERR_INVAL` / `ERR_FAULT` / `ERR_RANGE` / `ERR_BUSY` |
| VM bind wrong private-BO owner; overlapping/double map; conflicting root/VMID/cache policy in a context with live mappings | `ERR_PERM` / `ERR_BUSY` |
| VM unbind non-exact VA/size or no mapping; wrong permissions/VA on active-VM queue ring or submit payload | `ERR_NOENT` / `ERR_INVAL` / `ERR_FAULT` |
| Missing simulator executable / missing fixture | open fails (`NOENT`), integration test exits 77 (skip) |
| Simulator script protocol mismatch / short image | `ERR_PROTO`; device script failure `ERR_IO` |

Hardware faults latch per-context fault code/address (CP path) or A2H global
fault evidence (doorbell/MSI path); they are not silently turned into success.
`CTX_RESET`/`QUEUE_RESET`/`MSI_CONFIG` clear the documented state only.
Failed BO/VM/mmap requests commit nothing: mapping counts, BO references,
root reservation, page tables and ring/queue state roll back or remain
untouched as documented above.

## 5. Simulator transport contract and limits

The Verilator transport runs one existing `aurora_sim` process per operation
using already-supported script commands (`W`, `S`, `C`, `X`, `Y`, `RG`, `E`,
`FW`) and existing registers only. Because the bring-up simulator starts a new
process and reinitializes host MMIO each time (`docs/driver-impl.md` §3.4),
the shim:

* writes the flat device image before each script and reloads the full 256 MiB
  `--save` image after scripts that can write device memory; BO/page-table
  pages are tracked in a 4 KiB bitmap inside the flat image and zeroed on
  allocation, while raw non-VM ring ranges are excluded from BO/PT allocation;
* re-programs the validated CP context and A2H slot/MSI state from its host
  state before each script; when a context has live VM mappings it also
  programs `CP_CTX_PT_ENABLE=0`, the context's Sv39 `satp` (MODE=8, ASID, root
  PPN), `CP_CTX_PT_VMID`, the context's `L2_POLICY_CTL` encoding and
  `CP_CTX_PT_ENABLE=1`; VM bind/unbind pulses `CP_VM_FLUSH` and reads back the
  distinct `L2_POLICY_STATUS` and `CP_VM_FLUSH_ALL_COUNT` registers (the
  existing top-level `L2_EXT` read window shares `0x13b0..` offsets, so
  `CP_CTX_PT_*` write-path validation is behavioral through translated
  execution rather than a raw CP_PT readback);
* stages the ring at the resolved physical ring backing so the fresh CP
  process executes only the newly submitted command: earlier 16-byte ring
  slots are temporarily NOP-staged while the CP runs and the user’s ring bytes
  are restored afterward, so ring wrap works and completed commands are not
  replayed; with VM active the ring/descriptor/timestamp addresses traverse
  the real CP-VM walker and `CP_VM_*` evidence advances;
* waits inside the script on real `CP_CTX_HEAD` and `CP_CTX_FENCE_ACK` for
  submission operations (the CP/A2H fence, MSI write, CP-VM translated ring,
  descriptor and TIMESTAMP really execute), while `FENCE_WAIT`/`FENCE_QUERY`
  report the host-tracked completed timeline;
* verifies `MAGIC`, `VERSION`, `CP_CTX_COUNT` and `A2H_CAP` on the RTL probe
  and parses all `RG` register results in order.

This is an honest bring-up transport, not a claim of an asynchronous kernel
backend: `QUEUE_SUBMIT` completes synchronously before returning, MMIO is
replayed rather than persistent, and MSI pending/delivered counters are
accumulated from per-script deltas. A real kernel backend would keep MMIO
live, wait on the fence IRQ, preserve pending state across calls and own the
page tables across process lifetimes. In the default profile (`useMmu=false`)
CU fetch/data remain physical pass-through; CP-VM translates CP ring/descriptor/
TIMESTAMP metadata. An opt-in CU-MMU profile is not required by or claimed by
this bounded ioctl slice.

## 6. Honest gaps (separate backlog)

* **No Linux kernel module, DRM device, `/dev/aurora` char device or real
  ioctl syscall handler**; the UAPI header is ready for one and the shim
  implements the exact request validation/state machine in user space.
* **BO/CPU-mmap/VM are bounded shim-level operations over the flat 256 MiB
  device image**, not a real GEM/DRM buffer manager: handle IDs are
  process-local monotonic numbers, CPU mmap is validated offset/size metadata
  returning a device-image offset (no host VMA, `mmap()` syscall, page fault,
  swap, COW or DMA-BUF/fd export), BOs are single contiguous page allocations
  with a 16 MiB cap, and there is no hardware IOMMU/per-process memory
  protection boundary. `aurora_shim_mem_read/write` remain debug helpers and
  are not ioctls.
* **VM bind supports bounded Sv39 4 KiB pages only**: one 4 KiB root page per
  context, at most 16 mappings and 64 page-table pages per context, no huge/
  super pages, no 5-level/48-bit VA, no nested/IOMMU translation, no per-page
  hardware A/D writeback or page-fault/swap model. A work descriptor/ring
  range must lie within one live mapping; explicit roots must be a reserved
  4 KiB page outside live BO/ring allocations and are locked by the context.
  Overlapping/double maps and root/VMID/cache-policy conflicts fail loudly.
* **Cache policy is validated against the existing L2 policy encoding**
  (`0` default, `1` evict-first, `2` no-allocate/write-through; `3` rejected),
  stored in shim metadata and programmed to the existing global
  `L2_POLICY_CTL` register in the per-context simulator scripts; the default
  RTL has no per-PTE/per-context cache attribute, and a persistent hardware
  path would need per-context policy arbitration not provided here.
* **One hardware queue/ring per context** and legacy 16-byte `AuroraCmd` on
  the Verilator transport; packet streams, COPY/FILL/WAIT commands, indirect
  command buffers and multiple hardware rings are rejected with `NOSYS`. The
  additive v3 multi-queue/NVM/CQ/SVC models are mock/directed-RTL only; see
  §8–§9 for the exact capability split.
* **Legacy v1/v2 MSI is one 32-bit vector.** Additive v3 MSI-X (`0xb0..0xb2`)
  is wired to the existing eight-vector/ten-source `A2H_MV_*` window on real
  RTL and the mock; 64-bit targets, a separate PBA or interrupt remapping are
  still rejected.
* **Firmware mailbox runtime path is one-shot and bounded in v3**:
  `FW_QUERY` and `FW_UPDATE_VALIDATE` invoke existing MCU mailbox opcodes
  through a fresh `--gpu-fw` simulator process per call, so mailbox/auth/session
  state does not persist across ioctls; no new firmware opcode or wire format
  was added. Update validation never commits or activates a slot.
* **No persistent NVM/live firmware update, power-fail atomicity, hardware
  per-process MMIO/IOMMU permission boundary or asynchronous interrupt-driven
  fence wait**; the NVM model and persistent live-update protocol remain
  mock/directed-RTL evidence, and owner/generation and MSI pending are bounded
  hardware token/state contracts, not a security boundary.
* **Simulator transport replay semantics** above (synchronous submissions,
  per-script state reprogramming, host-accumulated MSI counters, bounded ring
  staging, default-profile CU physical pass-through).

## 7. Build and tests

From the repository root (simulator previously built with `JOBS=2
scripts/build_sim.sh`):

```sh
make -C sw/driver test-unit     # 926 checks, mock transport (no simulator)
make -C sw/driver test-rtl      # real RTL vecadd/triangle/CP-VM/MSI-X/FW checks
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
generation fault evidence, a real 16×16 triangle `DRAW` pixel buffer, and a
G7.5c BO/VM bind where shim-built Sv39 page tables map two BOs at VA
`0x4000_0000`/`0x4000_2000` (policy `evict-first`, L2 status readback and
`CP_VM_FLUSH` counter checks) and a real `DISPATCH` + `TIMESTAMP` runs through
the CP-VM walker with exact 32-word vecadd output and nonzero translated
timestamp.

## 8. Additive ABI v3: syscall boundary, process domains, MSI-X, NVM, CQ and extended services (G7.4)

ABI version 3 keeps every v1/v2 request structure and ioctl number unchanged.
`sw/driver/include/aurora_uapi.h` + `src/aurora_uapi.c` add a clean-room
userspace Linux/DRM-style open/ioctl/close transport boundary over the shim:
open validates read/write/nonblock flags and maps `NULL`/`""`/`/dev/aurora` to
the deterministic mock (or a simulator path to the Verilator transport);
ioctl rejects bad descriptors/arguments/unknown requests loudly; get-version
reports kernel ABI 3, driver `0x00030000` and a per-backend capability matrix.
Legacy v1 requests are accepted for every v1 family and rejected with `PROTO`
for v2/v3-only families; v2 requests are accepted for BO/VM and v1 families and
rejected for v3-only families; v3 requests require version 3. `tests/
driver/test_aurora_ioctl.c` covers the capability/version/size matrix, v1/v2
compatibility, v3 mock semantics, firmware mailbox/update-validation and the transport boundary (926 checks).

New v3 request families (all structures fixed-width and version-3 stamped):

| Ioctl | Service | Bounded contract / mapping |
|---|---|---|
| `PROC_CREATE/DESTROY/QUERY/MMIO` (`0xa0..0xa3`) | per-process domain policy | binds a live context to a domain, owner key (1..255), 8-bit queue/vector masks, 64 KiB-bounded MMIO window and MSI target aperture; cross-process/queue/window accesses reject with `PERM`; mock register window is bounded to 64 words |
| `MSIX_CONFIG/ACK/QUERY` (`0xb0..0xb2`) | A2H_MV multi-vector interrupt table | eight 32-bit vectors, 10-source 3-bit route table, per-vector enable/mask, sticky pending/W1C ack, delivered/coalesced counters, fault evidence; process vector mask/aperture and reserved bits reject loudly |
| `NVM` (`0xc0`) | bounded NVM/root-of-trust model | `INFO`, `ERASE`, `PROGRAM`, `SIGN_VERIFY`, `BOOT`, `POWER_CUT`, `RECOVER`, `TORN_WRITE`; two slots, signed manifest layout (magic `GPUS`, 128-byte payload offset, SHA-256 digest/signature over 72-byte header prefix, anti-rollback floor), torn/power-cut injection |
| `CQ` (`0xd0`) | scatter-gather multi-ring CQ writer/DMA | `ENABLE`, `CONFIG_RING`, `WIPE_RING/ALL`, `RESET`, `CLEAR_FAULT/IRQ`, `SUBMIT`, `ABORT`, `GET_STATE`; four rings, 1..16 32-byte SG entries, 1..8 dwords per entry, exact fault codes and partial-prefix semantics |
| `SVC` (`0xe0`) | extended service split | legacy PM/SEC control `0x80..0x84` and extended NVM/TELEM control `0x85..0x8a` (claim/auth/release/query/clear/cap = `0x301`), per-service owner/one-shot auth/isolated counters/last/domain evidence |

**Backend capability matrix and honest limits:** the mock transport implements
all v3 state machines and advertises all v3 capability bits; the Verilator shim
transport advertises only the v3 families actually wired to the transport
(process-domain policy, multi-vector MSI-X, firmware mailbox/update validation,
and the userspace syscall boundary). Unwired hardware-facing `NVM` (`0xc0`),
`CQ` (`0xd0`) and `SVC` (`0xe0`) requests reject with `NOSYS` on the Verilator
transport before any host shadow state is touched; those families remain
available in the deterministic mock and are exercised on real hardware by the
directed full-RTL differentials (`tests/run_g72_iso_sim.py`,
`tests/run_g73_nvm_sim.py`, `tests/run_cq_sg_sim.py`,
`tests/run_preempt_gfx_sim.py`). Flat host MMIO has no hardware per-process
page-permission boundary: process MMIO/MSI windows and queue/vector masks are
enforced by the driver/transport boundary, while CP-VM page tables provide
per-process virtual-memory isolation and A2H hardware enforces
owner/generation and A2H_MV routing/masks. The NVM signature/root-of-trust and
torn-write injection are bounded model gates (real firmware verifies SHA-256
payload digests and persistent slot/anti-rollback/boot recovery); no hardware
asymmetric key store, real flash cell/DMA engine or production secure boot ROM
is claimed.

## 9. Batch-15 residual closure (G7.5 ABI, NVM/update and firmware residual)

Status: **bounded residual closure implemented and verified on real Verilator
RTL plus the deterministic mock; default ABI and default contracts unchanged.**
No RTL, Scala, ISA, firmware or new MMIO window was changed. The work reuses
existing `CP_CTX_*`/`CP_VM_*`/`A2H_*`/`A2H_MV_*` (`0x26c0..0x271f`), and MCU
mailbox surfaces (`MCU_CMD_*`). Default ABI remains **v3** (`ABI_VERSION == 3`,
v1/v2 layouts/requests untouched). Additive v3 request numbers `0xf0`
`AURORA_IOCTL_FW_QUERY` and `0xf1` `AURORA_IOCTL_FW_UPDATE_VALIDATE` (48-byte
structs) and capability bits `CAP_FW_MAILBOX` `(1u << 19)` /
`CAP_FW_UPDATE_VALIDATE` `(1u << 20)` were added; no existing request number,
structure size, flag or capability bit changed.

Owned files: `sw/driver/include/aurora_ioctl.h`,
`sw/driver/include/aurora_shim.h`,
`sw/driver/src/{aurora_shim.c,aurora_shim_internal.h,aurora_shim_sim.c,aurora_shim_v3.c}`,
`sw/driver/Makefile`, `sw/vulkan/CMakeLists.txt`,
`tests/driver/{test_aurora_ioctl.c,test_aurora_ioctl_rtl.c}`,
`tests/test_drvres_contract.py`,
`docs/{driver-ioctl.md,11-gpu-mcu.md,04-driver-api.md,06-verification.md}`.

### 9.1 S1 — real-RTL dual-process/context same-VA CP-VM isolation

Two process domains own separate contexts and private BOs whose Sv39 page
tables map the **same VA** (`0x6000_0000`) to distinct physical BO pages. The
real RTL executes each context's CP ring, DISPATCH descriptor and TIMESTAMP
target through the real CP-VM walker: both vectors execute real vecadd (exact
32/32 output), each timestamp lands only in its own BO target page, and the
other process's BO is untouched. Negative checks reject a foreign private BO
binding (`PERM`) and a queue owner token outside the process owner key
(`PERM`). Mock coverage repeats the same-VA/private-root/owner/aperture checks.
Owned: driver shim v3 process/VM integration, `test_aurora_ioctl.c`,
`test_aurora_ioctl_rtl.c`.

### 9.2 S2 — CP-VM permission/unmapped faults, reset and stale-mapping rejection

Real-RTL integration submits a TIMESTAMP to a read-only mapped page (latches
CP-VM fault `0x4b`, ring tail/head unchanged, queue faulted flag set, no new
work while faulted) and a DISPATCH to an unbound page (`0x4a`, ring unchanged).
Context reset clears only that context's fault while preserving its VM
mappings; unbinding the old VA and rebinding the same VA to a fresh BO writes
only the new BO (old sentinel preserved), proving stale mapping/TLB rejection.
An independent healthy process context continues to submit and complete while
the first context is faulted and after reset/rebind. Negative checks include
foreign private-BO bind and wrong-owner queue creation.

### 9.3 S3 — v3 MSI-X ioctl wired to real A2H_MV hardware

`AURORA_IOCTL_MSIX_CONFIG/ACK/QUERY` now drive the existing `A2H_MV_*` window
through the Verilator transport script interface instead of mutating only host
shadow state. The transport programs the full validated table/routes/masks/CTL
and reads back hardware config/status/pending/fault evidence; queue
submissions and protected doorbell rings program the table and merge per-script
hardware event deltas (per-vector delivered counts, pending/sent state, fault
counts). Real-RTL test: two vectors route a queue doorbell and a hardware
fault event to distinct 32-bit target words, masked vector holds pending with
no delivery, W1C ack clears pending, unmask delivers the second target, and
the other target is unchanged. Negative checks reject a vector outside the
process vector mask, a target outside the process MSI aperture, misaligned
target and 64-bit target. `CAP_MSI_MULTIVECTOR` is now advertised by the
simulator backend; mock behavior is unchanged.

### 9.4 S4 — firmware mailbox runtime path and update-image validation

Additive v3 `AURORA_IOCTL_FW_QUERY` maps `query`/`arg` to existing firmware
mailbox opcodes without new firmware opcodes or windows:

| Query selector | Firmware opcode | Bounded contract |
|---|---|---|
| `0 PING` | `0x01` | echo `arg` (`fw_status 0`) |
| `1 HEARTBEAT` | `0x02` | dynamic nonzero reply, `arg` must be 0 |
| `2 BOOT_INFO` | `0x1d` | read-only boot/update word (`0x00000074` initial) |
| `3 IRQ_STATS` | `0x19` | read-only IRQ diagnostics count |
| `4 SCHED` | `0x43` | `arg = field<<8 | queue`, queue 0..7, field 0..4 (initial `0xF0` state) |
| `5 SERVICE` | `0x83` | `arg = svc<<24 | field<<16`, PM/SEC svc 0/1, field 0..8 (SEC field 7 `0x00007474`) |

`AURORA_IOCTL_FW_UPDATE_VALIDATE` takes a 4-byte-aligned device-image header
address (`hi` must be 0; header+64 and valid payload must fit the 256 MiB
image), reads the existing 16-word `GPUF` header/checksum/version/digest and
invokes existing firmware opcode `0x61` (`SVC_UPDATE_CHECK`) on a real
`--gpu-fw` simulator process. It is validation-only: it returns the firmware
boot-info reply (`version/status/length`) and `fw_status` and does not commit
or activate a slot. The simulator transport boots the firmware image through
`--gpu-fw` and parses the existing `MB` reply line (`AURORA_GPU_FW`, default
relative `build/gpu-fw/gpu_fw.bin`). Mock transport models the same selectors
and SHA-256 update check deterministically. Real-RTL coverage was minimized to
one service query, one valid update image and one tampered/payload-rejected
image (firmware boot per fresh simulator process is slow at `-O0`); full
selector/header/checksum/magic/reserved/downgrade/tamper matrix is covered by
the mock suite and `tests/test_drvres_contract.py`, while the directed
firmware surfaces remain covered by `g73_nvm_rtl`/`fwpwr_rtl`.

### 9.5 S5 — honest simulator capability gating, contract freeze and deferrals

The Verilator transport now rejects the unwired v3 hardware families `NVM`
(`0xc0`), `CQ` (`0xd0`) and `SVC` (`0xe0`) with `NOSYS` before touching host
state, and does not advertise `CAP_NVM_ROOT_OF_TRUST`, `CAP_CQ_MULTIRING` or
`CAP_SERVICE_SPLIT_EXT`; the mock retains those deterministic models. A new
contract test pins ABI v1/v2/v3 compatibility constants, request numbers,
capability bits, new struct sizes (48 bytes), clean-room headers/no vendor
names, no new MMIO window addresses and the simulator gating rule.

**Honest gaps and explicit deferrals (not implemented / not claimed):**

* No Linux kernel module, DRM device, `/dev/aurora` char device or real
  `ioctl()` syscall handler; the syscall boundary is the userspace
  `aurora_uapi`/shim dispatcher and Verilator transport.
* No hardware per-process memory/MMIO protection domain, cgroup, IOMMU
  translation of BO/mmap or interrupt remapping; same-VA isolation is CP-VM
  page tables plus shim process policy/masks/ownership; default CU fetch/data
  remain physical pass-through. The firmware path and process ownership tokens
  are not cryptographic credentials.
* No real NVM/flash media, ECC/wear/brownout/power-rail study, asymmetric
  signature/key/fuse/OTP/measured boot or hardware anti-rollback counter;
  firmware live-update integrity is SHA-256 payload integrity only, with
  persistent slot/floor evidence in MCU-surviving registers. The `NVM` v3
  ioctl remains a mock/directed-hardware validation model, not a persistent
  NVM ioctl; `FW_UPDATE_VALIDATE` is validation-only and each ioctl starts a
  fresh simulator/firmware process (no persistent mailbox auth/queue/slot
  state across ioctls). Multi-step NVM commit/activate/power-cut ioctls,
  flash/ECC/wear hardware and persistent cross-process firmware state are
  deferred.
* `CQ` v3 ioctls remain mock-only and are rejected `NOSYS` on the Verilator
  transport; real hardware CQ behavior remains the directed `cq_sg_rtl`
  differential (four rings, bounded 32-byte SG entries, physical addresses).
* `SVC` extended service ioctls remain mock-only and are rejected `NOSYS` on
  the Verilator transport; real PM/SEC/NVM/TELEM logical service channels
  share one MCU/flat MMIO front-end with 8-bit wrapping counters and no
  hardware protection domain/crypto credentials.
* MSI-X remains the existing eight 32-bit vectors / ten sources window with
  no 64-bit target, separate PBA table, interrupt remapping or persistent
  host IRQ handler; per-script simulator replay accumulates pending/delivered
  counters host-side. Firmware boot per `FW_QUERY`/`FW_UPDATE_VALIDATE` call
  is one-shot (no persistent queue/auth state across calls).
* Existing v2/v3 bounded limits remain: four contexts, max 4 logical
  queues/context v3 mock / one legacy queue per context on the Verilator
  transport, legacy 16-byte `AuroraCmd` rings only, packet/COPY/FILL/WAIT
  rejected `NOSYS`, BO/VM bounded flat-image Sv39 4 KiB pages only and no
  GEM/VMA/DMA-BUF/page-fault/huge-page/48-bit/IOMMU support. No new MMIO
  window was allocated (free `0x2c80..` ranges untouched).

### 9.6 Build/test commands and measured result

```sh
make -C sw/driver test-unit
make -C sw/driver test-rtl SIM="$PWD/build/obj_dir/aurora_sim" \
    AURORA_GPU_FW="$PWD/build/gpu-fw/gpu_fw.bin"
PYTHONPATH=sw:tests python3 -m unittest \
    tests.test_drvres_contract tests.test_host_regs
```

`tests/test_drvres_contract.py` **4 tests PASS** (constants/ABI/clean-room/
gate); host mock suite **926 checks PASS**; real-RTL suite **442
checks PASS** (two prior slices plus MSI-X wiring, firmware mailbox/update
validation and capability gating; exact per-check counts in
`docs/06-verification.md` §13). No RTL/Scala/firmware/MMIO changes: default
contracts remain smoke `1,018 / 6,138 / 3,066`, G3 `297 / max_pending=2`,
L1D/L1I/L2 `410 / 306 / 1,064`, default ABI v3 unchanged.
