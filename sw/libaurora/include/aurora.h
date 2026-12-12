/*
 * libaurora - userspace driver library for the Aurora GPU.
 *
 * The library talks to a device backend. Two backends ship in this tree:
 *
 *   - "verilator-sim": runs the Verilator model (build/obj_dir/aurora_sim)
 *     once per submitted script, using a flat 256 MiB device memory image.
 *   - "mock": an in-memory, pure C model used by unit tests when the
 *     simulator binary is not available.
 *
 * All functions return 0 (AURORA_OK) on success or a negative
 * enum aurora_error value on failure.  Out-parameters are only written on
 * success.  Every device-memory access is bounds checked; no length is
 * silently truncated.
 *
 * Threading: a device is not internally locked.  Use one device per thread,
 * and serialize calls on a device (and on each BO) yourself.  The last-error
 * state is thread-local, so errors from one thread never overwrite another's.
 */
#ifndef AURORA_H
#define AURORA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ABI version exported by this library.  Bumped on incompatible API changes. */
#define AURORA_ABI_VERSION 2u

/* Register-file magic value ("AURO") and version of the current RTL. */
#define AURORA_MAGIC 0x4155524Fu
#define AURORA_DEVICE_VERSION 0x00010000u

/* The simulator and the current RTL expose a flat 256 MiB device memory. */
#define AURORA_DEVICE_MEMORY_BYTES (256ull * 1024ull * 1024ull)

/* Hardware limit from the launch descriptor (BLOCK is [9:0] in the RTL). */
#define AURORA_MAX_BLOCK_THREADS 1024u

/* Upper bound on a raw script accepted by aurora_submit(). */
#define AURORA_MAX_SCRIPT_BYTES (1024u * 1024u)

/* ------------------------------------------------------------------------- */
/* Error codes                                                               */
/* ------------------------------------------------------------------------- */

/* Errors are negative errno-style values, as documented in docs/04-driver-api.md. */
typedef enum aurora_error {
    AURORA_OK = 0,
    AURORA_ERR_PERM = -1,     /* -EPERM: not permitted */
    AURORA_ERR_NOENT = -2,    /* -ENOENT: simulator / file not found */
    AURORA_ERR_IO = -5,       /* -EIO: device fault, subprocess or I/O error */
    AURORA_ERR_NOMEM = -12,   /* -ENOMEM: out of device or host memory */
    AURORA_ERR_FAULT = -14,   /* -EFAULT: address out of range */
    AURORA_ERR_BUSY = -16,    /* -EBUSY: object still mapped/in use */
    AURORA_ERR_NODEV = -19,   /* -ENODEV: no device backend available */
    AURORA_ERR_INVAL = -22,   /* -EINVAL: bad argument or malformed script */
    AURORA_ERR_RANGE = -34,   /* -ERANGE: value outside the representable range */
    AURORA_ERR_NOSYS = -38,   /* -ENOSYS: backend does not implement the op */
    AURORA_ERR_PROTO = -71,   /* -EPROTO: backend protocol / ABI mismatch */
    AURORA_ERR_TIMEDOUT = -110 /* -ETIMEDOUT: wait or simulator timed out */
} aurora_error;

/* BO allocation flags.  AURORA_BO_DEVICE is the zero/default value. */
typedef enum aurora_bo_flags {
    AURORA_BO_DEVICE = 0u,
    AURORA_BO_HOST_VISIBLE = 1u << 0,
    AURORA_BO_UNCACHED = 1u << 1
} aurora_bo_flags;

typedef struct aurora_device aurora_device;
typedef struct aurora_bo aurora_bo;
typedef struct aurora_context aurora_context;
typedef struct aurora_queue aurora_queue;
typedef struct aurora_fence_obj aurora_fence_obj;

/* Description of the most recent launch (diagnostics and tests).
 * grid is 0 when it was derived on-device by an "LF" launch and is therefore
 * not known to the host. */
typedef struct aurora_launch_info {
    uint64_t code_addr;
    uint64_t const_addr;
    uint32_t grid;
    uint32_t block;
    uint32_t entry;
} aurora_launch_info;

/* Description of the most recent raster pass (diagnostics and tests). */
typedef struct aurora_raster_info {
    uint64_t vertex_base;
    uint64_t frag_base;
    uint64_t count_addr;
    uint32_t tri_count;
    uint32_t width;
    uint32_t height;
} aurora_raster_info;

/* ------------------------------------------------------------------------- */
/* Device                                                                    */
/* ------------------------------------------------------------------------- */

/*
 * Open a device.
 *
 *   sim_path  Path to the Verilator simulator, or NULL/"" to select the
 *             in-memory mock backend.  The literal "mock" also selects it.
 *             AURORA_BACKEND=mock overrides a non-NULL sim_path.
 *   workdir   Directory used for the simulator hand-off files
 *             (image.bin, script.sim, device.bin, sim.log).  If NULL, a
 *             private temporary directory is created and removed on close.
 *             Each device must have its own workdir.
 *
 * Returns NULL on failure; query aurora_last_error()/aurora_last_error_string().
 */
aurora_device *aurora_device_open(const char *sim_path, const char *workdir);

/* Close a device.  NULL returns AURORA_ERR_INVAL. */
int aurora_device_close(aurora_device *dev);

/* Backend name ("mock" or "verilator-sim"), never NULL for a valid device. */
const char *aurora_backend_name(const aurora_device *dev);

/* Size of the flat device address space in bytes (256 MiB). */
uint64_t aurora_device_memory_size(const aurora_device *dev);

/* Device VERSION register value reported by the backend (0x00010000 for mock). */
uint32_t aurora_device_version(const aurora_device *dev);

/* ------------------------------------------------------------------------- */
/* Buffer objects                                                            */
/* ------------------------------------------------------------------------- */

/*
 * Allocate a device buffer.  size must be non-zero; allocations are
 * page-aligned and never overlap code/data/other BOs.  flags is a bitwise OR
 * of enum aurora_bo_flags; unknown bits are rejected.
 */
int aurora_bo_alloc(aurora_device *dev, size_t size, uint32_t flags, aurora_bo **out);

/* Free a BO.  Fails with AURORA_ERR_BUSY while it is mapped. */
int aurora_bo_free(aurora_device *dev, aurora_bo *bo);

/* GPU/device byte address of a BO (constant for the lifetime of the BO). */
uint64_t aurora_bo_gpu_addr(const aurora_bo *bo);

/* Size passed to aurora_bo_alloc(). */
size_t aurora_bo_size(const aurora_bo *bo);

/* Map a BO for CPU access.  *ptr receives the host address. */
int aurora_bo_map(aurora_device *dev, aurora_bo *bo, void **ptr);

/* Unmap a BO.  Each map must be paired with exactly one unmap. */
int aurora_bo_unmap(aurora_device *dev, aurora_bo *bo);

/* Bounds-checked partial read/write of a BO.  No API mapping is required. */
int aurora_bo_read(aurora_device *dev, const aurora_bo *bo, size_t offset,
                   void *buf, size_t len);
int aurora_bo_write(aurora_device *dev, aurora_bo *bo, size_t offset,
                    const void *buf, size_t len);

/*
 * Allocate a context-private BO (G7.5).  A private BO may only be mapped into
 * its owning context; mapping it from another context fails with
 * AURORA_ERR_PERM.  Device-global BOs from aurora_bo_alloc() remain shareable
 * through each context's own GPU page table.  The context cannot be destroyed
 * while a private BO is still allocated.
 */
int aurora_bo_alloc_ctx(aurora_context *ctx, size_t size, uint32_t flags,
                        aurora_bo **out);

/* ------------------------------------------------------------------------- */
/* Contexts, VM, queues and fences (G7.5 user-space ABI)                     */
/* ------------------------------------------------------------------------- */

/*
 * This is the user-space half of the G7.5 driver/kernel ABI.  It is shaped so
 * that a kernel shim (ioctl/DRM) can implement the same calls later.  No
 * kernel module or DRM is included in this tree.
 *
 * Isolation rules:
 *   - each context owns a private GPU virtual-address map (an ASID/VMID and a
 *     future page-table root); a VA mapped in one context is not visible in
 *     another;
 *   - a private BO cannot be mapped outside its owning context;
 *   - a queue resolves descriptor VAs only in its own context, so a submit
 *     with another context's VA faults that context (and only that context);
 *   - a fence belongs to the context that submitted it; waiting on or querying
 *     it through another context fails with AURORA_ERR_PERM;
 *   - aurora_context_reset() and aurora_queue_reset() destroy only their own
 *     pending work and fault state.
 */

/* GPU virtual-address page size and limit used by the context VM map. */
#define AURORA_VM_PAGE_SIZE 4096ull
#define AURORA_VM_VA_LIMIT (1ull << 40)

/* VM mapping permissions.  flags == 0 means read|write|execute. */
typedef enum aurora_vm_flags {
    AURORA_VM_READ = 1u << 0,
    AURORA_VM_WRITE = 1u << 1,
    AURORA_VM_EXEC = 1u << 2
} aurora_vm_flags;

/* Context creation descriptor.  flags and reserved must be zero. */
typedef struct aurora_context_desc {
    uint32_t flags;
    uint16_t asid; /* 0: allocate automatically; 1..255: explicit, must be free */
    uint16_t reserved;
} aurora_context_desc;

/* Context state.  flags: bit0 faulted. */
#define AURORA_CTX_STATE_FAULTED (1u << 0)

typedef struct aurora_context_state {
    uint32_t context_id;
    uint16_t asid;
    uint16_t queue_count;
    uint32_t vm_map_count;
    uint32_t flags;
    uint32_t fault_code; /* 0 = none, otherwise a CP/ABI fault code */
    uint32_t reset_count;
    uint64_t fault_addr;
    uint64_t last_fence;      /* most recently submitted timeline sequence */
    uint64_t completed_fence; /* highest completed timeline sequence */
} aurora_context_state;

/* Maximum number of hardware queues per context (matches the CP context pool). */
#define AURORA_MAX_QUEUES_PER_CONTEXT 8u

/* Queue creation descriptor.  flags and reserved must be zero. */
typedef struct aurora_queue_desc {
    uint32_t ring_size; /* bytes, power of two, >= 64 */
    uint32_t priority;  /* 0 (lowest) .. 3 (highest) */
    uint32_t flags;
    uint32_t reserved;
} aurora_queue_desc;

/* Queue state.  flags: bit0 enabled, bit1 faulted. */
#define AURORA_QUEUE_STATE_ENABLED (1u << 0)
#define AURORA_QUEUE_STATE_FAULTED (1u << 1)

typedef struct aurora_queue_state {
    uint32_t queue_id;
    uint32_t priority;
    uint32_t ring_size;
    uint32_t flags;
    uint32_t reset_count;
    uint64_t submitted;
    uint64_t completed;
    uint64_t last_fence;
    uint32_t ring_head;
    uint32_t ring_tail;
} aurora_queue_state;

/* Queue work opcodes.  Values match the AuroraCmd header in docs/cp-abi.md. */
typedef enum aurora_work_opcode {
    AURORA_WORK_NOP = 0,
    AURORA_WORK_DISPATCH = 1,  /* payload = GPU VA of a 64-byte dispatch descriptor */
    AURORA_WORK_DRAW = 2,      /* payload = GPU VA of a 128-byte draw descriptor */
    AURORA_WORK_FENCE = 5,     /* payload must be 0; submits a sequence fence */
    AURORA_WORK_TIMESTAMP = 7  /* payload = GPU VA of an 8-byte writable timestamp */
} aurora_work_opcode;

/* Work flags.  Backends may retire synchronously (mock) or asynchronously. */
#define AURORA_WORK_FENCE_AFTER (1u << 0)
#define AURORA_WORK_IRQ_ON_COMPLETE (1u << 1)

typedef struct aurora_queue_work {
    uint32_t opcode; /* enum aurora_work_opcode */
    uint32_t flags;  /* AURORA_WORK_* */
    uint64_t payload;
} aurora_queue_work;

/* Fence query result.  signaled is 0 or 1. */
typedef struct aurora_fence_info {
    uint64_t seq;
    uint32_t signaled;
    uint32_t context_id;
} aurora_fence_info;

/*
 * Create/destroy a context.  desc may be NULL for defaults.  Destroy fails
 * with AURORA_ERR_BUSY while the context still owns queues, fences or private
 * BOs; destroy those first.  It is also forbidden to use a context handle
 * after destruction.
 */
int aurora_context_create(aurora_device *dev, const aurora_context_desc *desc,
                          aurora_context **out);
int aurora_context_destroy(aurora_context *ctx);
int aurora_context_query(const aurora_context *ctx, aurora_context_state *out);

/*
 * Map a BO range into a context's GPU virtual-address space at va.
 * va, offset and size must be page aligned and non-zero; the range must fit
 * inside the BO.  Mapping into one context never changes another context.
 */
int aurora_vm_map(aurora_context *ctx, aurora_bo *bo, uint64_t va,
                  uint64_t offset, uint64_t size, uint32_t flags);
int aurora_vm_unmap(aurora_context *ctx, uint64_t va, uint64_t size);

/* Create/destroy/reset a hardware queue owned by ctx. */
int aurora_queue_create(aurora_context *ctx, const aurora_queue_desc *desc,
                        aurora_queue **out);
int aurora_queue_destroy(aurora_queue *q);
int aurora_queue_reset(aurora_queue *q);
int aurora_queue_set_priority(aurora_queue *q, uint32_t priority);
int aurora_queue_query(const aurora_queue *q, aurora_queue_state *out);

/*
 * Ring the queue doorbell with one work item.  On success *out_fence (optional)
 * receives a signaled sequence fence.  Synchronous backends have completed the
 * work before returning; an asynchronous backend returns an unsignaled fence.
 * A descriptor VA that is not mapped in this queue's context latches a fault
 * on that context (AURORA_ERR_FAULT) and requires aurora_context_reset().
 */
int aurora_queue_submit(aurora_queue *q, const aurora_queue_work *work,
                        aurora_fence_obj **out_fence);

/* Wait for (or query) a fence through its owning context. */
int aurora_fence_wait(aurora_context *ctx, const aurora_fence_obj *f,
                      uint64_t timeout_ns);
int aurora_fence_query(aurora_context *ctx, const aurora_fence_obj *f,
                       aurora_fence_info *out);
int aurora_fence_destroy(aurora_fence_obj *f);

/* Read the context timeline or wait for an already-submitted sequence. */
int aurora_context_timeline(aurora_context *ctx, uint64_t *completed,
                            uint64_t *submitted);
int aurora_context_timeline_wait(aurora_context *ctx, uint64_t seq,
                                 uint64_t timeout_ns);

/*
 * Reset a context's CP/timeline state: abort pending work, clear faults and
 * reset its sequence timeline.  VM mappings and queue objects are preserved;
 * other contexts are untouched.  Returns AURORA_OK.
 */
int aurora_context_reset(aurora_context *ctx);

/* ------------------------------------------------------------------------- */
/* Raw device memory (bring-up/debug / flat-image model)                     */
/* ------------------------------------------------------------------------- */

/* Copy host bytes to/from device memory at an absolute device address. */
int aurora_mem_write(aurora_device *dev, uint64_t addr, const void *buf, size_t len);
int aurora_mem_read(aurora_device *dev, uint64_t addr, void *buf, size_t len);

/* ------------------------------------------------------------------------- */
/* Kernels                                                                   */
/* ------------------------------------------------------------------------- */

/*
 * Load AISA code into device memory.  addr must be 8-byte aligned and len a
 * non-zero multiple of 8 (one 64-bit instruction).  The code is visible to the
 * next launch and persists in the device image.
 */
int aurora_kernel_load(aurora_device *dev, const void *bin, size_t len, uint64_t addr);

/*
 * Launch a kernel and wait for completion.
 *
 *   code_addr   byte address of the first instruction
 *   grid        number of 1-D workgroups (>= 1)
 *   block       threads per workgroup (1..1024)
 *   const_addr  constant-bank byte address (4-byte aligned; 0 if unused)
 *   entry       entry PC byte offset from code_addr (8-byte aligned)
 */
int aurora_launch(aurora_device *dev, uint64_t code_addr, uint32_t grid,
                  uint32_t block, uint64_t const_addr, uint32_t entry);

/*
 * Count-driven launch: maps to the simulator's "LF" script command.  The
 * device count register at count_mmio must already hold the element count
 * (it is written by the rasterizer or by an explicit "W" script command);
 * the simulator reads it itself and derives grid = ceil(count / 32).  The
 * host driver does not read or write that register.  count_mmio must be
 * 4-byte aligned and within the 16-bit MMIO window.
 */
int aurora_launch_count(aurora_device *dev, uint64_t code_addr, uint32_t block,
                        uint64_t const_addr, uint32_t entry, uint32_t count_mmio);

/* Wait for the most recent submission.  Synchronous backends return at once. */
int aurora_wait(aurora_device *dev, uint32_t timeout_ms);

/* Issue a device fence; *seq (optional) receives the host fence sequence. */
int aurora_fence(aurora_device *dev, uint64_t *seq);

/* ------------------------------------------------------------------------- */
/* Rasterizer                                                                */
/* ------------------------------------------------------------------------- */

/*
 * Start a raster pass and wait for it (maps to the simulator "R" command).
 *
 *   vertex_base  device address of the vertex output records
 *   tri_count    number of triangles in the pass
 *   frag_base    device address of the fragment buffer
 *   count_addr   device address where the fragment count is written (u32)
 *   width,height framebuffer dimensions in pixels (BGRA8)
 */
int aurora_raster_start(aurora_device *dev, uint64_t vertex_base,
                        uint32_t tri_count, uint64_t frag_base,
                        uint64_t count_addr, uint32_t width, uint32_t height);

/* Wait for the raster pass.  Synchronous backends return at once. */
int aurora_raster_wait(aurora_device *dev, uint32_t timeout_ms);

/* Read the fragment count written by the most recent raster pass. */
int aurora_get_frag_count(aurora_device *dev, uint32_t *count);

/* ------------------------------------------------------------------------- */
/* Raw scripts and diagnostics                                               */
/* ------------------------------------------------------------------------- */

/*
 * Submit a raw backend script synchronously.  Grammar (one command per line,
 * '#' starts a comment):
 *
 *   W  <mmio addr> <u32 data>                     host MMIO write
 *   S  <addr> <u32 data>                          device memory poke (LE u32)
 *   L  <code> <grid> <block> <const> <entry>      launch and wait
 *   LF <code> <block> <const> <entry> <count_mmio>  grid=ceil(count/32)
 *   R  <vbase> <tris> <fbase> <countaddr> <w> <h> raster and wait
 *   D  <addr> <size> <path>                       dump device memory
 *   P  <addr> <w> <h> <path>                      dump PPM
 *   C  <cycles>                                   idle
 *   G                                             print backend debug info
 *
 * Numeric tokens are parsed with base 0; this library emits every number with
 * a 0x prefix.  Paths may not contain whitespace or '#'.
 */
int aurora_submit(aurora_device *dev, const char *script);

/* Read a script from a file and submit it (max AURORA_MAX_SCRIPT_BYTES). */
int aurora_submit_file(aurora_device *dev, const char *path);

/* Most recent thread-local error code (0 after a successful call). */
int aurora_last_error(void);

/* Human-readable text for the most recent thread-local error (never NULL). */
const char *aurora_last_error_string(void);

/* Text for a negative enum aurora_error value (never NULL). */
const char *aurora_strerror(int err);

/* Copy the last launch parameters for diagnostics. */
int aurora_get_last_launch(const aurora_device *dev, aurora_launch_info *out);

/* Copy the last raster parameters for diagnostics. */
int aurora_get_last_raster(const aurora_device *dev, aurora_raster_info *out);

#ifdef __cplusplus
}
#endif

#endif /* AURORA_H */
