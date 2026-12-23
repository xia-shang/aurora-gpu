/*
 * Aurora GPU bounded userspace submission shim (G7.5a/G7.5c).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * The shim is the userspace side of sw/driver/include/aurora_ioctl.h.  It
 * validates every ioctl request (ABI version, structure size, flags, ranges,
 * handles, ownership) and drives one of two transports:
 *
 *   - "mock": a deterministic in-process model used by host unit tests.
 *   - "verilator-sim": the existing Verilator simulator script interface
 *     (W/S/C/X/Y/RG/D/FW/MB/E commands) driving the real CP_CTX ring bank and
 *     the top-level ProtectedDoorbell (A2H) window.  No RTL/MMIO change is
 *     required and no host-only feature is claimed for that backend.
 *
 * Simulator transport caveat: the existing bring-up simulator starts a fresh
 * Verilator process per submission and does not persist host MMIO across
 * processes (docs/driver-impl.md section 3.4).  The shim therefore records the
 * device image through --save and re-programs the CP/A2H registers from its
 * validated request state for each script, including rotating the Protected-
 * Doorbell generation to the host-tracked value.  A kernel backend would
 * instead keep MMIO live and wait on the real fence IRQ.
 *
 * G7.5c adds bounded buffer objects with handle lookup/export metadata and
 * CPU mmap offset bounds, plus per-context Sv39 VM bind/unbind that builds
 * real page tables in the flat device image and programs the existing
 * CP_CTX_PT_* / L2_POLICY_CTL registers.  Contexts with no VM bindings keep
 * the legacy physical-address pass-through profile unchanged.
 *
 * Memory helpers (aurora_shim_mem_write/read) stage/read the flat 256 MiB
 * device image used by the bring-up transport.  They remain debug/test
 * helpers, not substitutes for the BO/VM ioctls.
 */
#ifndef AURORA_SHIM_H
#define AURORA_SHIM_H

#include "aurora_ioctl.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aurora_shim aurora_shim;

/*
 * Open a shim device.  sim_path == NULL, "" or "mock" selects the
 * deterministic mock transport.  Otherwise sim_path is the path to
 * aurora_sim (or a PATH command name).  workdir is the hand-off directory for
 * simulator files; NULL creates a private temporary directory removed on
 * close.  Returns NULL on failure (query is unavailable on NULL; the text can
 * be obtained only from a valid handle, so callers should treat NULL as a
 * device-open failure).
 */
aurora_shim *aurora_shim_open(const char *sim_path, const char *workdir);
int aurora_shim_close(aurora_shim *s);

/* "mock" or "verilator-sim". */
const char *aurora_shim_backend_name(const aurora_shim *s);

/* Most recent status (<0 on error, 0 after success) and human-readable text. */
int aurora_shim_last_error(const aurora_shim *s);
const char *aurora_shim_last_error_string(const aurora_shim *s);
const char *aurora_shim_strerror(int status);

/*
 * Raw ioctl entry point.  request is one of AURORA_IOCTL_* above; arg points to
 * the matching request structure.  The header's abi_version, size and flags
 * are checked exactly.  Unknown requests return NOSYS; an ABI version or
 * structure-size mismatch returns PROTO.
 */
int aurora_shim_ioctl(aurora_shim *s, uint32_t request, void *arg);

/* Convenience wrappers that fill the common header before calling ioctl. */
int aurora_shim_get_version(aurora_shim *s, struct aurora_ioctl_version *out);

int aurora_shim_ctx_create(aurora_shim *s, uint32_t requested_asid,
                           struct aurora_ioctl_ctx_create *out);
int aurora_shim_ctx_destroy(aurora_shim *s, uint32_t context_id);
int aurora_shim_ctx_reset(aurora_shim *s, uint32_t context_id);
int aurora_shim_ctx_query(aurora_shim *s, uint32_t context_id,
                          struct aurora_ioctl_ctx_query *out);

int aurora_shim_queue_create(aurora_shim *s, uint32_t context_id,
                             uint32_t ring_size, uint64_t ring_base,
                             uint32_t priority, uint32_t engine, uint32_t flags,
                             uint32_t owner,
                             struct aurora_ioctl_queue_create *out);
int aurora_shim_queue_destroy(aurora_shim *s, uint32_t context_id,
                              uint32_t queue_id);
int aurora_shim_queue_reset(aurora_shim *s, uint32_t context_id,
                            uint32_t queue_id);
int aurora_shim_queue_set_priority(aurora_shim *s, uint32_t context_id,
                                   uint32_t queue_id, uint32_t priority);
int aurora_shim_queue_query(aurora_shim *s, uint32_t context_id,
                            uint32_t queue_id,
                            struct aurora_ioctl_queue_query *out);
int aurora_shim_queue_submit(aurora_shim *s, uint32_t context_id,
                             uint32_t queue_id, uint32_t opcode,
                             uint32_t flags, uint64_t payload,
                             struct aurora_ioctl_queue_submit *out);

int aurora_shim_fence_wait(aurora_shim *s, uint32_t context_id, uint64_t seq,
                           uint64_t timeout_ns,
                           struct aurora_ioctl_fence_wait *out);
int aurora_shim_fence_query(aurora_shim *s, uint32_t context_id,
                            uint64_t seq,
                            struct aurora_ioctl_fence_query *out);

int aurora_shim_doorbell_arm(aurora_shim *s, uint32_t context_id,
                             uint32_t queue_id,
                             struct aurora_ioctl_doorbell_arm *out);
int aurora_shim_doorbell_ring(aurora_shim *s, uint32_t context_id,
                              uint32_t queue_id, uint32_t generation,
                              uint32_t owner, uint32_t tail,
                              struct aurora_ioctl_doorbell_ring *out);

int aurora_shim_msi_config(aurora_shim *s, uint32_t flags, uint64_t address,
                           uint32_t data, uint32_t mask,
                           uint32_t enable_doorbell, uint32_t enable_msi,
                           struct aurora_ioctl_msi_config *out);
int aurora_shim_msi_ack(aurora_shim *s, uint32_t mask,
                        struct aurora_ioctl_msi_ack *out);
int aurora_shim_msi_query(aurora_shim *s,
                          struct aurora_ioctl_msi_query *out);

/* G7.5c buffer objects, CPU mmap bounds and virtual memory. */
int aurora_shim_bo_alloc(aurora_shim *s, uint32_t context_id, uint64_t size,
                         uint32_t flags, uint32_t cache_policy,
                         struct aurora_ioctl_bo_alloc *out);
int aurora_shim_bo_free(aurora_shim *s, uint32_t handle);
int aurora_shim_bo_query(aurora_shim *s, uint32_t handle,
                         struct aurora_ioctl_bo_query *out);
int aurora_shim_bo_mmap(aurora_shim *s, uint32_t handle, uint64_t offset,
                        uint64_t size, struct aurora_ioctl_bo_mmap *out);
int aurora_shim_bo_munmap(aurora_shim *s, uint32_t handle, uint64_t offset,
                          uint64_t size,
                          struct aurora_ioctl_bo_munmap *out);

int aurora_shim_vm_bind(aurora_shim *s, uint32_t context_id,
                        uint32_t bo_handle, uint64_t va, uint64_t bo_offset,
                        uint64_t size, uint32_t flags, uint32_t cache_policy,
                        uint32_t vmid, uint64_t pt_root, uint32_t pt_size,
                        struct aurora_ioctl_vm_bind *out);
int aurora_shim_vm_unbind(aurora_shim *s, uint32_t context_id, uint64_t va,
                          uint64_t size,
                          struct aurora_ioctl_vm_unbind *out);
int aurora_shim_vm_query(aurora_shim *s, uint32_t context_id,
                         struct aurora_ioctl_vm_query *out);


/* Additive ABI v3 wrappers (process domains, multi-queue and multi-vector MSI-X). */
int aurora_shim_get_version_v3(aurora_shim *s,
                               struct aurora_ioctl_version_v3 *out);

int aurora_shim_proc_create(aurora_shim *s, uint32_t owner_key,
                            uint32_t flags,
                            struct aurora_ioctl_proc_create *out);
int aurora_shim_proc_destroy(aurora_shim *s, uint32_t process_id);
int aurora_shim_proc_select(aurora_shim *s, uint32_t process_id);
int aurora_shim_proc_query(aurora_shim *s, uint32_t process_id,
                           struct aurora_ioctl_proc_query *out);

int aurora_shim_mqueue_create(aurora_shim *s, uint32_t context_id,
                              uint32_t ring_size, uint64_t ring_base,
                              uint32_t priority, uint32_t engine,
                              uint32_t flags, uint32_t owner, uint32_t vector,
                              struct aurora_ioctl_mqueue_create *out);

int aurora_shim_msix_config(aurora_shim *s, uint32_t process_id,
                            uint32_t vector, uint64_t address, uint32_t data,
                            uint32_t enable, uint32_t mask,
                            uint32_t enable_engine, uint32_t flags,
                            uint32_t src_route, uint32_t src_mask,
                            struct aurora_ioctl_msix_config *out);
int aurora_shim_msix_ack(aurora_shim *s, uint32_t process_id, uint32_t vector,
                         uint32_t ack_mask,
                         struct aurora_ioctl_msix_ack *out);
int aurora_shim_msix_query(aurora_shim *s, uint32_t process_id,
                           uint32_t vector,
                           struct aurora_ioctl_msix_query *out);

/* Bring-up flat-image helpers (not ioctls; see file header). */
int aurora_shim_mem_write(aurora_shim *s, uint64_t addr, const void *buf,
                          size_t len);
int aurora_shim_mem_read(aurora_shim *s, uint64_t addr, void *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* AURORA_SHIM_H */
