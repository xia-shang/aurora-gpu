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
#define AURORA_ABI_VERSION 1u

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
