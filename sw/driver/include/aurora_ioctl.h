/*
 * Aurora GPU kernel/driver ioctl ABI (clean-room, versioned, bounded).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * This header defines the userspace <-> kernel ioctl contract for the bounded
 * G7.5a/G7.5c driver slice: contexts, one ring/queue per context, legacy
 * 16-byte AuroraCmd submissions, timeline fences, the ProtectedDoorbell queue
 * doorbell and single-vector message-signalled interrupt, plus G7.5c buffer
 * objects, CPU mmap bounds and per-context Sv39 virtual-memory bind/unbind.
 * It deliberately maps onto the existing host MMIO/CP_CTX/CP-VM, L2 policy
 * and A2H_* hardware contracts documented in docs/cp-abi.md and
 * docs/11-gpu-mcu.md; no new MMIO window or RTL register is introduced.
 *
 * There is no kernel module in this tree.  sw/driver implements the same
 * request validation and state machine in a userspace submission shim with a
 * deterministic mock backend and a Verilator simulator backend.  The header is
 * suitable for a future Linux kernel module without hidden vendor layouts.
 *
 * Conventions:
 *   - Every request starts with struct aurora_ioctl_hdr.  The caller sets
 *     abi_version to AURORA_IOCTL_ABI_VERSION, size to sizeof(request struct),
 *     and flags to zero or the documented per-command bits.  reserved must be
 *     zero.  The shim/kernel rejects a mismatched version or size loudly.
 *   - All fields are fixed-width little-endian integer types; padding is
 *     explicit in the structures and every structure size is pinned by
 *     _Static_assert in the implementation tests.
 *   - Commands return 0 on success or a negative enum aurora_ioctl_status
 *     value (-errno style).  Unsupported commands return NOSYS; recognized
 *     but unsupported request forms (packet rings, multi-vector MSI, >32-bit
 *     MSI targets) are rejected with NOSYS instead of being silently ignored.
 *   - Handles are process-local nonzero 32-bit ids.  They are validated on
 *     every call; stale/foreign handles never reach the backend.
 */
#ifndef AURORA_IOCTL_H
#define AURORA_IOCTL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* UAPI version.  Bumped on incompatible structure/command changes.
 * Version 2 adds the additive G7.5c BO/CPU-mmap/VM request families while
 * keeping every version-1 request structure and encoding unchanged. */
#define AURORA_IOCTL_ABI_VERSION 2u
#define AURORA_IOCTL_ABI_VERSION_V2 2u
#define AURORA_IOCTL_ABI_VERSION_V3 3u
#define AURORA_IOCTL_DRIVER_VERSION_V3 0x00030000u

/* Linux-style ioctl request encoding (self-contained; no kernel headers).
 * The encoding matches the standard _IOC layout so a future module can use
 * _IOWR(AURORA_IOCTL_MAGIC, nr, type) directly. */
#define AURORA_IOCTL_MAGIC 0xA7u
#define AURORA_IOC_NRBITS 8u
#define AURORA_IOC_TYPEBITS 8u
#define AURORA_IOC_SIZEBITS 14u
#define AURORA_IOC_DIRBITS 2u
#define AURORA_IOC_NRSHIFT 0u
#define AURORA_IOC_TYPESHIFT (AURORA_IOC_NRSHIFT + AURORA_IOC_NRBITS)
#define AURORA_IOC_SIZESHIFT (AURORA_IOC_TYPESHIFT + AURORA_IOC_TYPEBITS)
#define AURORA_IOC_DIRSHIFT (AURORA_IOC_SIZESHIFT + AURORA_IOC_SIZEBITS)
#define AURORA_IOC_NONE 0u
#define AURORA_IOC_WRITE 1u
#define AURORA_IOC_READ 2u
#define AURORA_IOC(dir, type, nr, size) \
    (((uint32_t)(dir) << AURORA_IOC_DIRSHIFT) | \
     ((uint32_t)(type) << AURORA_IOC_TYPESHIFT) | \
     ((uint32_t)(nr) << AURORA_IOC_NRSHIFT) | \
     ((uint32_t)(size) << AURORA_IOC_SIZESHIFT))
#define AURORA_IOW(type, nr, datatype) \
    AURORA_IOC(AURORA_IOC_WRITE, (type), (nr), sizeof(datatype))
#define AURORA_IOR(type, nr, datatype) \
    AURORA_IOC(AURORA_IOC_READ, (type), (nr), sizeof(datatype))
#define AURORA_IOWR(type, nr, datatype) \
    AURORA_IOC(AURORA_IOC_READ | AURORA_IOC_WRITE, (type), (nr), \
               sizeof(datatype))
#define AURORA_IOC_NR(req) \
    (((uint32_t)(req) >> AURORA_IOC_NRSHIFT) & ((1u << AURORA_IOC_NRBITS) - 1u))
#define AURORA_IOC_TYPE(req) \
    (((uint32_t)(req) >> AURORA_IOC_TYPESHIFT) & ((1u << AURORA_IOC_TYPEBITS) - 1u))
#define AURORA_IOC_SIZE(req) \
    (((uint32_t)(req) >> AURORA_IOC_SIZESHIFT) & ((1u << AURORA_IOC_SIZEBITS) - 1u))

/* Negative errno-style status values returned by the shim/ioctl dispatcher. */
enum aurora_ioctl_status {
    AURORA_IOCTL_OK = 0,
    AURORA_IOCTL_ERR_PERM = -1,
    AURORA_IOCTL_ERR_NOENT = -2,
    AURORA_IOCTL_ERR_IO = -5,
    AURORA_IOCTL_ERR_NOMEM = -12,
    AURORA_IOCTL_ERR_FAULT = -14,
    AURORA_IOCTL_ERR_BUSY = -16,
    AURORA_IOCTL_ERR_NODEV = -19,
    AURORA_IOCTL_ERR_INVAL = -22,
    AURORA_IOCTL_ERR_RANGE = -34,
    AURORA_IOCTL_ERR_NOSYS = -38,
    AURORA_IOCTL_ERR_PROTO = -71,
    AURORA_IOCTL_ERR_TIMEDOUT = -110
};

/* Bounded hardware/ABI limits for this slice.  They match the existing RTL:
 * four CP hardware contexts/rings (CP_CTX_COUNT), one legacy ring per
 * context, 64 KiB ProtectedDoorbell ring maximum, eight A2H queue slots and
 * one A2H single-vector MSI target. */
#define AURORA_IOCTL_MAX_CONTEXTS 4u
#define AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT 1u
#define AURORA_IOCTL_MIN_RING_BYTES 64u
#define AURORA_IOCTL_MAX_RING_BYTES (64u * 1024u)
#define AURORA_IOCTL_MAX_DOORBELL_SLOTS 8u
#define AURORA_IOCTL_MAX_MSI_VECTORS 1u
#define AURORA_IOCTL_MSI_ADDRESS_LIMIT 0x10000000ull
#define AURORA_IOCTL_RING_ADDRESS_LIMIT (1ull << 40)
#define AURORA_IOCTL_DEVICE_MEMORY_BYTES (256ull * 1024ull * 1024ull)

/* Additive G7.4/G7.5 closure (ABI v3) bounded limits. */
#define AURORA_IOCTL_MAX_PROCESSES 4u
#define AURORA_IOCTL_MAX_QUEUES_TOTAL 8u
#define AURORA_IOCTL_MAX_QUEUES_PER_CONTEXT_V3 4u
#define AURORA_IOCTL_MAX_MSIX_VECTORS 8u
#define AURORA_IOCTL_MAX_MSIX_SOURCES 10u
#define AURORA_IOCTL_PROC_F_ENABLED (1u << 0)
#define AURORA_IOCTL_MSIX_SRC_DOORBELL(q) ((q) & 7u)
#define AURORA_IOCTL_MSIX_SRC_FAULT 8u
#define AURORA_IOCTL_MSIX_SRC_EXTERNAL 9u
#define AURORA_IOCTL_MSIX_F_SET_ROUTE (1u << 0)
#define AURORA_IOCTL_MSIX_F_SET_SRC_MASK (1u << 1)
#define AURORA_IOCTL_MSIX_F_CLEAR_FAULT (1u << 2)

/* G7.5c bounded memory-object and virtual-memory limits. */
#define AURORA_IOCTL_MAX_BUFFER_OBJECTS 64u
#define AURORA_IOCTL_MAX_BO_BYTES (16ull * 1024ull * 1024ull)
#define AURORA_IOCTL_MAX_BO_CPU_MAPS 4u
#define AURORA_IOCTL_VM_PAGE_SIZE 4096ull
#define AURORA_IOCTL_VM_VA_LIMIT (1ull << 40)
#define AURORA_IOCTL_MAX_VM_MAPPINGS 16u
#define AURORA_IOCTL_MAX_VM_PT_PAGES 64u
#define AURORA_IOCTL_VM_PT_ROOT_BYTES 4096u
#define AURORA_IOCTL_VM_SATP_MODE_SV39 8u

/* Version ioctl capability bits. */
#define AURORA_IOCTL_CAP_CONTEXTS (1u << 0)
#define AURORA_IOCTL_CAP_QUEUE_RING (1u << 1)
#define AURORA_IOCTL_CAP_LEGACY_COMMAND_RING (1u << 2)
#define AURORA_IOCTL_CAP_FENCE_TIMELINE (1u << 3)
#define AURORA_IOCTL_CAP_PROTECTED_DOORBELL (1u << 4)
#define AURORA_IOCTL_CAP_MSI_SINGLE (1u << 5)
#define AURORA_IOCTL_CAP_MCU_MAILBOX_ABI (1u << 6)
#define AURORA_IOCTL_CAP_PACKET_RING (1u << 7) /* not implemented by this slice */
#define AURORA_IOCTL_CAP_BUFFER_OBJECTS (1u << 8)
#define AURORA_IOCTL_CAP_CPU_MMAP (1u << 9)
#define AURORA_IOCTL_CAP_VM_BIND (1u << 10)
#define AURORA_IOCTL_CAP_VM_PT_ROOT (1u << 11)
/* Additive ABI v3 capabilities (reported by GET_VERSION_V3). */
#define AURORA_IOCTL_CAP_PROCESS_DOMAINS (1u << 12)
#define AURORA_IOCTL_CAP_MULTI_QUEUE (1u << 13)
#define AURORA_IOCTL_CAP_MSIX_MULTIVECTOR (1u << 14)
#define AURORA_IOCTL_CAP_MSIX_ROUTING (1u << 15)
#define AURORA_IOCTL_CAP_ABI_V3 (1u << 16)

/* BO allocation/query flags (carried in aurora_ioctl_hdr.flags for ALLOC and
 * returned in bo_query.flags).  These mirror the libaurora BO flags. */
#define AURORA_IOCTL_BO_F_HOST_VISIBLE (1u << 0)
#define AURORA_IOCTL_BO_F_UNCACHED (1u << 1)

/* Cache-policy encoding shared with the existing G4.2f L2_POLICY_CTL ABI
 * (0 default, 1 evict-first, 2 no-allocate/write-through; 3 reserved). */
#define AURORA_IOCTL_CACHE_DEFAULT 0u
#define AURORA_IOCTL_CACHE_EVICT_FIRST 1u
#define AURORA_IOCTL_CACHE_NO_ALLOCATE 2u

/* VM bind permission flags (aurora_ioctl_hdr.flags).  Zero means RWX. */
#define AURORA_IOCTL_VM_F_READ (1u << 0)
#define AURORA_IOCTL_VM_F_WRITE (1u << 1)
#define AURORA_IOCTL_VM_F_EXEC (1u << 2)
#define AURORA_IOCTL_VM_F_ALLPERM \
    (AURORA_IOCTL_VM_F_READ | AURORA_IOCTL_VM_F_WRITE | AURORA_IOCTL_VM_F_EXEC)

/* VM query state flags. */
#define AURORA_IOCTL_VM_STATE_ENABLED (1u << 0)

/* Queue/ring creation flags (carried in aurora_ioctl_hdr.flags). */
#define AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL (1u << 0)
/* Recognized but unsupported bounded form: rejected with NOSYS. */
#define AURORA_IOCTL_QUEUE_F_PACKET_RING (1u << 1)

/* AuroraCmd work opcodes (docs/cp-abi.md section 3). */
#define AURORA_IOCTL_WORK_NOP 0u
#define AURORA_IOCTL_WORK_DISPATCH 1u
#define AURORA_IOCTL_WORK_DRAW 2u
#define AURORA_IOCTL_WORK_FENCE 5u
#define AURORA_IOCTL_WORK_TIMESTAMP 7u

/* Work flags (AuroraCmd header flags[1:0], docs/cp-abi.md section 3). */
#define AURORA_IOCTL_WORK_F_FENCE_AFTER (1u << 0)
#define AURORA_IOCTL_WORK_F_IRQ_ON_COMPLETE (1u << 1)

/* Context state flags (aurora_ioctl_ctx_query.state_flags). */
#define AURORA_IOCTL_CTX_F_FAULTED (1u << 0)

/* Queue state flags (aurora_ioctl_queue_query.state_flags). */
#define AURORA_IOCTL_QUEUE_F_ENABLED (1u << 0)
#define AURORA_IOCTL_QUEUE_F_ARMED (1u << 1)
#define AURORA_IOCTL_QUEUE_F_FAULTED (1u << 2)

/* Doorbell last-reason values (A2H_Q_STATE[15:8]). */
#define AURORA_IOCTL_DB_REASON_ACCEPTED 0u
#define AURORA_IOCTL_DB_REASON_DISABLED 1u
#define AURORA_IOCTL_DB_REASON_BAD_QUEUE 2u
#define AURORA_IOCTL_DB_REASON_NOT_ARMED 3u
#define AURORA_IOCTL_DB_REASON_STALE_GENERATION 4u
#define AURORA_IOCTL_DB_REASON_OWNER_MISMATCH 5u
#define AURORA_IOCTL_DB_REASON_BAD_TAIL 6u

/* A2H fault codes surfaced by the doorbell/MSI ops. */
#define AURORA_IOCTL_A2H_FAULT_DOORBELL_DISABLED 0x61u
#define AURORA_IOCTL_A2H_FAULT_BAD_QUEUE 0x62u
#define AURORA_IOCTL_A2H_FAULT_NOT_ARMED 0x63u
#define AURORA_IOCTL_A2H_FAULT_STALE_GENERATION 0x64u
#define AURORA_IOCTL_A2H_FAULT_OWNER_MISMATCH 0x65u
#define AURORA_IOCTL_A2H_FAULT_BAD_TAIL 0x66u
#define AURORA_IOCTL_A2H_FAULT_QUEUE_CONFIG 0x67u
#define AURORA_IOCTL_A2H_FAULT_MSI_CONFIG 0x68u

/* MSI request flags (carried in aurora_ioctl_hdr.flags). */
#define AURORA_IOCTL_MSI_F_MULTIVECTOR (1u << 0) /* recognized unsupported */

/* MSI mask/pending bit names (A2H_MSI_MASK bits; 1 = masked). */
#define AURORA_IOCTL_MSI_SRC_DOORBELL (1u << 0)
#define AURORA_IOCTL_MSI_SRC_FAULT (1u << 1)

/*
 * Common request header.  abi_version must equal AURORA_IOCTL_ABI_VERSION,
 * size must equal sizeof(the enclosing request struct), reserved must be
 * zero.  flags is command-specific (zero unless documented above).
 */
struct aurora_ioctl_hdr {
    uint32_t abi_version;
    uint32_t size;
    uint32_t flags;
    uint32_t reserved;
};

#define AURORA_IOCTL_HDR_INIT(type) \
    { AURORA_IOCTL_ABI_VERSION, (uint32_t)sizeof(struct type), 0u, 0u }

/* ------------------------------------------------------------------------- */
/* GET_VERSION                                                               */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_version {
    struct aurora_ioctl_hdr hdr;
    uint32_t kernel_abi_version;
    uint32_t driver_version;
    uint32_t device_version;
    uint32_t capability_flags;
    uint32_t max_contexts;
    uint32_t max_queues_per_context;
    uint32_t max_ring_bytes;
    uint32_t max_msi_vectors;
    uint32_t max_doorbell_slots;
    uint32_t reserved[3];
};

/* ------------------------------------------------------------------------- */
/* Contexts                                                                  */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_ctx_create {
    struct aurora_ioctl_hdr hdr;
    uint32_t requested_asid; /* 0 = allocate; 1..255 explicit */
    uint32_t context_id;     /* out */
    uint32_t hw_context;     /* out: CP_CTX_SEL slot 0..3 */
    uint32_t asid;           /* out */
    uint32_t reserved[4];
};

struct aurora_ioctl_ctx_destroy {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t reserved[3];
};

struct aurora_ioctl_ctx_reset {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t reserved[3];
};

struct aurora_ioctl_ctx_query {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id; /* in */
    uint32_t hw_context; /* out */
    uint32_t asid;       /* out */
    uint32_t state_flags; /* out: AURORA_IOCTL_CTX_F_* */
    uint32_t queue_count; /* out */
    uint32_t fault_code;  /* out */
    uint32_t reset_count; /* out */
    uint32_t reserved0;
    uint64_t fault_addr;
    uint64_t last_fence;
    uint64_t completed_fence;
};

/* ------------------------------------------------------------------------- */
/* Queues / rings                                                            */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_queue_create {
    struct aurora_ioctl_hdr hdr; /* flags: QUEUE_F_* */
    uint32_t context_id;
    uint32_t ring_size; /* power of two, 64..65536 */
    uint64_t ring_base; /* 64-byte aligned, nonzero, < 2^40 */
    uint32_t priority;  /* 0..3 */
    uint32_t engine;    /* 0 shared, 1 graphics, 2 compute */
    uint32_t owner;     /* 0 = auto nonzero, else 1..255 */
    uint32_t queue_id;  /* out */
    uint32_t doorbell_slot; /* out: A2H slot 0..7 */
    uint32_t generation;    /* out: A2H generation 1..15 */
    uint32_t reserved[2];
};

struct aurora_ioctl_queue_destroy {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t queue_id;
    uint32_t reserved[2];
};

struct aurora_ioctl_queue_reset {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t queue_id;
    uint32_t reserved[2];
};

struct aurora_ioctl_queue_set_priority {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t queue_id;
    uint32_t priority;
    uint32_t reserved;
};

struct aurora_ioctl_queue_query {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t queue_id;
    uint32_t hw_context;
    uint32_t doorbell_slot;
    uint32_t generation;
    uint32_t owner;
    uint32_t state_flags;
    uint32_t priority;
    uint32_t engine;
    uint32_t ring_size;
    uint32_t ring_head;
    uint32_t ring_tail;
    uint32_t reset_count;
    uint32_t reserved0;
    uint64_t submitted;
    uint64_t completed;
    uint64_t last_fence;
    uint64_t doorbell_accepted;
    uint32_t doorbell_last_reason;
    uint32_t doorbell_faults;
    uint32_t doorbell_last_fault;
    uint32_t reserved1;
    uint64_t doorbell_fault_addr;
    uint32_t doorbell_fault_data;
    uint32_t reserved2;
};

struct aurora_ioctl_queue_submit {
    struct aurora_ioctl_hdr hdr; /* flags: WORK_F_* */
    uint32_t context_id;
    uint32_t queue_id;
    uint32_t opcode; /* AURORA_IOCTL_WORK_* */
    uint32_t reserved0;
    uint64_t payload;    /* descriptor/timestamp GPU address; FENCE/NOP = 0 */
    uint64_t fence_seq;  /* out: assigned sequence, 0 if no fence requested */
    uint32_t ring_tail;  /* out: free-running producer tail after this work */
    uint32_t fence_requested; /* out: 1 if a CP fence was programmed */
    uint32_t reserved[2];
};

/* ------------------------------------------------------------------------- */
/* Fences / timeline                                                         */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_fence_wait {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t reserved0;
    uint64_t sequence;
    uint64_t timeout_ns;
    uint64_t completed_sequence; /* out */
    uint64_t fault_addr;         /* out */
    uint32_t signaled;           /* out */
    uint32_t state_flags;        /* out */
    uint32_t fault_code;         /* out */
    uint32_t reserved1;
};

struct aurora_ioctl_fence_query {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t reserved0;
    uint64_t sequence;           /* in: queried sequence (0 = latest) */
    uint64_t submitted_sequence; /* out */
    uint64_t completed_sequence; /* out */
    uint64_t fault_addr;         /* out */
    uint32_t signaled;           /* out */
    uint32_t state_flags;        /* out */
    uint32_t fault_code;         /* out */
    uint32_t reserved1;
};

/* ------------------------------------------------------------------------- */
/* Protected doorbell                                                        */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_doorbell_arm {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t queue_id;
    uint32_t generation; /* out: rotated A2H generation */
    uint32_t doorbell_slot; /* out */
    uint32_t owner; /* out */
    uint32_t reserved[3];
};

struct aurora_ioctl_doorbell_ring {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t queue_id;
    uint32_t generation; /* in */
    uint32_t owner;      /* in; 0 means use queue's configured owner */
    uint32_t tail;       /* in; 16-byte aligned, < ring_size */
    uint32_t accepted;   /* out: 1 if hardware accepted */
    uint32_t doorbell_slot; /* out */
    uint32_t last_reason;   /* out: AURORA_IOCTL_DB_REASON_* */
    uint32_t fault_code;    /* out: A2H fault code or 0 */
    uint32_t fault_source;  /* out */
    uint64_t fault_addr;    /* out */
    uint32_t fault_data;    /* out */
    uint32_t reserved[3];
};

/* ------------------------------------------------------------------------- */
/* Single-vector message-signalled interrupt                                 */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_msi_config {
    struct aurora_ioctl_hdr hdr; /* flags: MSI_F_* */
    uint64_t address; /* 32-bit nonzero 4-byte-aligned < 0x1000_0000 */
    uint32_t data;
    uint32_t mask;           /* bits [1:0], 1 = masked */
    uint32_t enable_doorbell;
    uint32_t enable_msi;
    uint32_t status;         /* out: A2H_STATUS raw */
    uint32_t pending;        /* out: A2H_MSI_PENDING */
    uint32_t delivered;      /* out: A2H_MSI_DELIVERED */
    uint32_t reserved[3];
};

struct aurora_ioctl_msi_ack {
    struct aurora_ioctl_hdr hdr;
    uint32_t mask;      /* bits [1:0] W1C acknowledge */
    uint32_t pending;   /* out */
    uint32_t delivered; /* out */
    uint32_t status;    /* out */
    uint32_t reserved[2];
};

struct aurora_ioctl_msi_query {
    struct aurora_ioctl_hdr hdr;
    uint64_t address;
    uint32_t data;
    uint32_t mask;
    uint32_t enable_doorbell;
    uint32_t enable_msi;
    uint32_t status;
    uint32_t pending;
    uint32_t delivered;
    uint32_t faults;
    uint32_t last_fault;
    uint32_t fault_source;
    uint64_t fault_addr;
    uint32_t fault_data;
    uint32_t reserved[3];
};

/* ------------------------------------------------------------------------- */
/* G7.5c buffer objects and CPU mmap (additive, ABI version 2)               */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_bo_alloc {
    struct aurora_ioctl_hdr hdr; /* flags: AURORA_IOCTL_BO_F_* */
    uint32_t context_id; /* in: 0 = device-global, nonzero = private owner */
    uint32_t handle;     /* out: process-local nonzero BO handle */
    uint64_t size;       /* in: requested bytes, 1..MAX_BO_BYTES */
    uint64_t gpu_addr;   /* out: page-aligned device byte address */
    uint64_t alloc_size; /* out: page-rounded reserved bytes */
    uint32_t cache_policy; /* in/out: AURORA_IOCTL_CACHE_* (0..2) */
    uint32_t reserved[3];
};

struct aurora_ioctl_bo_free {
    struct aurora_ioctl_hdr hdr;
    uint32_t handle;
    uint32_t reserved[3];
};

struct aurora_ioctl_bo_query {
    struct aurora_ioctl_hdr hdr;
    uint32_t handle; /* in */
    uint32_t flags;  /* out: AURORA_IOCTL_BO_F_* */
    uint64_t size;   /* out: requested bytes */
    uint64_t alloc_size; /* out: reserved page-rounded bytes */
    uint64_t gpu_addr;   /* out: GPU/device address (export metadata) */
    uint32_t context_id; /* out: owner context id, 0 = device-global */
    uint32_t cache_policy; /* out: AURORA_IOCTL_CACHE_* */
    uint32_t map_count;    /* out: live CPU mappings */
    uint32_t vm_count;     /* out: live VM bindings referencing this BO */
    uint32_t reserved[2];
};

struct aurora_ioctl_bo_mmap {
    struct aurora_ioctl_hdr hdr;
    uint32_t handle; /* in */
    uint32_t reserved0;
    uint64_t offset; /* in: 4 KiB-aligned offset inside BO */
    uint64_t size;   /* in: nonzero mapped length, offset+size <= BO size */
    uint64_t mmap_offset; /* out: device-image byte offset for the CPU map */
    uint32_t map_count;   /* out: live CPU mappings after success */
    uint32_t reserved[3];
};

struct aurora_ioctl_bo_munmap {
    struct aurora_ioctl_hdr hdr;
    uint32_t handle; /* in */
    uint32_t reserved0;
    uint64_t offset; /* in: exact offset of a live CPU mapping */
    uint64_t size;   /* in: exact size of a live CPU mapping */
    uint32_t map_count; /* out: live CPU mappings after success */
    uint32_t reserved[3];
};

/* ------------------------------------------------------------------------- */
/* G7.5c virtual memory bind/unbind/query (additive, ABI version 2)          */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_vm_bind {
    struct aurora_ioctl_hdr hdr; /* flags: AURORA_IOCTL_VM_F_*; 0 = RWX */
    uint32_t context_id;
    uint32_t bo_handle;
    uint64_t va;        /* GPU VA, 4 KiB aligned */
    uint64_t bo_offset; /* BO offset, 4 KiB aligned */
    uint64_t size;      /* mapping bytes, nonzero 4 KiB multiple */
    uint32_t cache_policy; /* in: AURORA_IOCTL_CACHE_* (0..2) */
    uint32_t vmid;      /* in: 0 = default context ASID; out: effective */
    uint64_t pt_root;   /* in: 0 = auto-allocate; out: Sv39 root PA */
    uint32_t pt_size;   /* in: 0 auto / 4096 explicit; out: 4096 */
    uint32_t mapping_count; /* out: live mappings in the context */
    uint32_t reserved[2];
};

struct aurora_ioctl_vm_unbind {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id;
    uint32_t reserved0;
    uint64_t va;   /* exact VA of a live mapping */
    uint64_t size; /* exact size of a live mapping */
    uint32_t mapping_count; /* out: live mappings after success */
    uint32_t reserved[3];
};

struct aurora_ioctl_vm_query {
    struct aurora_ioctl_hdr hdr;
    uint32_t context_id; /* in */
    uint32_t state_flags; /* out: AURORA_IOCTL_VM_STATE_* */
    uint64_t pt_root;     /* out: Sv39 root PA (0 if unmapped) */
    uint32_t pt_size;     /* out: root bytes (0 or 4096) */
    uint32_t vmid;        /* out: effective 8-bit VMID tag */
    uint32_t asid;        /* out: context 8-bit ASID (SATP.ASID) */
    uint32_t cache_policy; /* out: context VM cache policy */
    uint32_t mapping_count; /* out: live mappings */
    uint32_t reserved[3];
};


/* ------------------------------------------------------------------------- */
/* Additive ABI v3: process domains, multi-queue and multi-vector MSI-X      */
/* ------------------------------------------------------------------------- */

struct aurora_ioctl_version_v3 {
    struct aurora_ioctl_hdr hdr;
    uint32_t kernel_abi_version;
    uint32_t driver_version;
    uint32_t device_version;
    uint32_t capability_flags;
    uint32_t max_contexts;
    uint32_t max_queues_per_context;
    uint32_t max_ring_bytes;
    uint32_t max_msi_vectors;
    uint32_t max_doorbell_slots;
    uint32_t max_processes;
    uint32_t max_queues_total;
    uint32_t max_msix_vectors;
    uint32_t max_msix_sources;
    uint32_t reserved[2];
};

struct aurora_ioctl_proc_create {
    struct aurora_ioctl_hdr hdr;
    uint32_t owner_key;   /* in: nonzero 1..255 process/domain token */
    uint32_t flags;       /* in: must be zero */
    uint32_t process_id;  /* out: bounded process handle 1..MAX_PROCESSES */
    uint32_t domain;      /* out: domain id (same as process_id) */
    uint32_t generation;  /* out: initial domain generation (1) */
    uint32_t state_flags; /* out: AURORA_IOCTL_PROC_F_ENABLED */
    uint32_t reserved[2];
};

struct aurora_ioctl_proc_destroy {
    struct aurora_ioctl_hdr hdr;
    uint32_t process_id;
    uint32_t reserved[3];
};

struct aurora_ioctl_proc_query {
    struct aurora_ioctl_hdr hdr;
    uint32_t process_id;
    uint32_t domain;
    uint32_t owner_key;
    uint32_t generation;
    uint32_t state_flags;
    uint32_t fault_code;
    uint32_t fault_count;
    uint32_t context_count;
    uint32_t queue_count;
    uint32_t bo_count;
    uint32_t cpu_map_count;
    uint32_t vm_map_count;
    uint64_t fault_addr;
    uint32_t reserved[2];
};

struct aurora_ioctl_proc_select {
    struct aurora_ioctl_hdr hdr;
    uint32_t process_id; /* 0 = legacy/root domain, else live process */
    uint32_t reserved[3];
};

struct aurora_ioctl_mqueue_create {
    struct aurora_ioctl_hdr hdr; /* flags: QUEUE_F_PROTECTED_DOORBELL */
    uint32_t context_id;
    uint32_t ring_size;
    uint64_t ring_base;
    uint32_t priority;
    uint32_t engine;
    uint32_t owner;
    uint32_t vector; /* 0..7 MSI-X source route for the assigned slot */
    uint32_t queue_id;
    uint32_t doorbell_slot;
    uint32_t generation;
    uint32_t reserved[2];
};

struct aurora_ioctl_msix_config {
    struct aurora_ioctl_hdr hdr; /* flags: MSIX_F_* */
    uint32_t process_id; /* 0 = legacy/root, else live process owner */
    uint32_t vector;     /* 0..7 */
    uint64_t address;    /* 32-bit nonzero 4-byte aligned < 0x1000_0000 */
    uint32_t data;
    uint32_t enable;
    uint32_t mask;
    uint32_t enable_engine;
    uint32_t src_route;  /* 10 x 3-bit source -> vector routes */
    uint32_t src_mask;   /* bits 9:0 per-source mask (1 = masked) */
    uint32_t status;
    uint32_t pending;
    uint32_t delivered;
    uint32_t delivered_vec;
    uint32_t delivered_total;
    uint32_t faults;
    uint32_t last_fault;
    uint32_t fault_addr_lo;
    uint32_t fault_addr_hi;
    uint32_t fault_data;
    uint32_t reserved[2];
};

struct aurora_ioctl_msix_ack {
    struct aurora_ioctl_hdr hdr;
    uint32_t process_id;
    uint32_t vector;
    uint32_t ack_mask; /* W1C per-vector pending/sent bits [7:0] */
    uint32_t pending;
    uint32_t delivered;
    uint32_t delivered_vec;
    uint32_t delivered_total;
    uint32_t faults;
    uint32_t last_fault;
    uint32_t fault_addr_lo;
    uint32_t fault_addr_hi;
    uint32_t fault_data;
    uint32_t reserved[2];
};

struct aurora_ioctl_msix_query {
    struct aurora_ioctl_hdr hdr;
    uint32_t process_id;
    uint32_t vector;
    uint64_t address;
    uint32_t data;
    uint32_t enable;
    uint32_t mask;
    uint32_t enable_engine;
    uint32_t vec_enable_mask;
    uint32_t vec_mask;
    uint32_t src_route;
    uint32_t src_mask;
    uint32_t pending;
    uint32_t delivered;
    uint32_t delivered_vec;
    uint32_t delivered_total;
    uint32_t status;
    uint32_t faults;
    uint32_t last_fault;
    uint32_t fault_addr_lo;
    uint32_t fault_addr_hi;
    uint32_t fault_data;
    uint32_t reserved[2];
};

/* ------------------------------------------------------------------------- */
/* Ioctl request numbers                                                     */
/* ------------------------------------------------------------------------- */

#define AURORA_IOCTL_GET_VERSION \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x00u, struct aurora_ioctl_version)
#define AURORA_IOCTL_GET_VERSION_V3 \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x01u, struct aurora_ioctl_version_v3)
#define AURORA_IOCTL_CTX_CREATE \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x10u, struct aurora_ioctl_ctx_create)
#define AURORA_IOCTL_CTX_DESTROY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x11u, struct aurora_ioctl_ctx_destroy)
#define AURORA_IOCTL_CTX_RESET \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x12u, struct aurora_ioctl_ctx_reset)
#define AURORA_IOCTL_CTX_QUERY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x13u, struct aurora_ioctl_ctx_query)
#define AURORA_IOCTL_QUEUE_CREATE \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x20u, struct aurora_ioctl_queue_create)
#define AURORA_IOCTL_QUEUE_DESTROY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x21u, struct aurora_ioctl_queue_destroy)
#define AURORA_IOCTL_QUEUE_RESET \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x22u, struct aurora_ioctl_queue_reset)
#define AURORA_IOCTL_QUEUE_SET_PRIORITY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x23u, struct aurora_ioctl_queue_set_priority)
#define AURORA_IOCTL_QUEUE_QUERY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x24u, struct aurora_ioctl_queue_query)
#define AURORA_IOCTL_QUEUE_SUBMIT \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x25u, struct aurora_ioctl_queue_submit)
#define AURORA_IOCTL_MQUEUE_CREATE \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x26u, struct aurora_ioctl_mqueue_create)
#define AURORA_IOCTL_FENCE_WAIT \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x30u, struct aurora_ioctl_fence_wait)
#define AURORA_IOCTL_FENCE_QUERY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x31u, struct aurora_ioctl_fence_query)
#define AURORA_IOCTL_DOORBELL_ARM \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x40u, struct aurora_ioctl_doorbell_arm)
#define AURORA_IOCTL_DOORBELL_RING \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x41u, struct aurora_ioctl_doorbell_ring)
#define AURORA_IOCTL_MSI_CONFIG \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x50u, struct aurora_ioctl_msi_config)
#define AURORA_IOCTL_MSI_ACK \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x51u, struct aurora_ioctl_msi_ack)
#define AURORA_IOCTL_MSI_QUERY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x52u, struct aurora_ioctl_msi_query)
#define AURORA_IOCTL_MSIX_CONFIG \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x53u, struct aurora_ioctl_msix_config)
#define AURORA_IOCTL_MSIX_ACK \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x54u, struct aurora_ioctl_msix_ack)
#define AURORA_IOCTL_MSIX_QUERY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x55u, struct aurora_ioctl_msix_query)
#define AURORA_IOCTL_BO_ALLOC \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x60u, struct aurora_ioctl_bo_alloc)
#define AURORA_IOCTL_BO_FREE \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x61u, struct aurora_ioctl_bo_free)
#define AURORA_IOCTL_BO_QUERY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x62u, struct aurora_ioctl_bo_query)
#define AURORA_IOCTL_BO_MMAP \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x63u, struct aurora_ioctl_bo_mmap)
#define AURORA_IOCTL_BO_MUNMAP \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x64u, struct aurora_ioctl_bo_munmap)
#define AURORA_IOCTL_VM_BIND \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x70u, struct aurora_ioctl_vm_bind)
#define AURORA_IOCTL_VM_UNBIND \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x71u, struct aurora_ioctl_vm_unbind)
#define AURORA_IOCTL_VM_QUERY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x72u, struct aurora_ioctl_vm_query)
#define AURORA_IOCTL_PROC_CREATE \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x80u, struct aurora_ioctl_proc_create)
#define AURORA_IOCTL_PROC_DESTROY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x81u, struct aurora_ioctl_proc_destroy)
#define AURORA_IOCTL_PROC_QUERY \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x82u, struct aurora_ioctl_proc_query)
#define AURORA_IOCTL_PROC_SELECT \
    AURORA_IOWR(AURORA_IOCTL_MAGIC, 0x83u, struct aurora_ioctl_proc_select)

#ifdef __cplusplus
}
#endif

#endif /* AURORA_IOCTL_H */
