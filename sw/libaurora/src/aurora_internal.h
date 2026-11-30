/* Internal definitions for libaurora.  Not part of the public ABI. */
#ifndef AURORA_INTERNAL_H
#define AURORA_INTERNAL_H

#include "aurora.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Device-memory layout used by the library for BO allocations.  Code, data
 * and the framebuffer live below the heap; docs/03-memory-model.md reserves
 * 0x0300_0000+ for buffers, and we start at 64 MiB to leave room for
 * code/constant banks and a 32 MiB framebuffer. */
#define AURORA_HEAP_BASE 0x04000000ull
#define AURORA_BO_ALIGN 4096ull
#define AURORA_DEFAULT_FB_BASE 0x02000000ull

/* The 16-bit MMIO window is 64 KiB. */
#define AURORA_MMIO_BYTES 0x10000u

struct aurora_backend_ops {
    const char *name;
    /* Optional: validate/attach backend state.  Called after dev->mem exists. */
    int (*open)(aurora_device *dev, const char *sim_path, const char *workdir);
    void (*close)(aurora_device *dev);
    /* Execute an already validated script and synchronously update dev->mem. */
    int (*run_script)(aurora_device *dev, const char *script);
    /* True if a device-only BO may be mapped to a host pointer by this backend. */
    bool map_device_only;
};

struct aurora_free_range {
    uint64_t addr;
    uint64_t size; /* reserved size, aligned */
    struct aurora_free_range *next;
};

struct aurora_bo {
    aurora_device *dev;
    uint64_t addr;
    size_t size;     /* user-requested size (bounds checks) */
    uint64_t reserved; /* page-rounded size (free-list accounting) */
    uint32_t flags;
    unsigned map_count;
    struct aurora_bo *next;
};

struct aurora_device {
    const struct aurora_backend_ops *ops;

    uint8_t *mem;
    size_t mem_bytes;

    /* Highest byte ever written by the host (image flush extent). */
    uint64_t host_hi;
    /* Highest non-zero byte observed after reloading device.bin. */
    uint64_t state_hi;

    uint64_t heap_next;
    struct aurora_free_range *free_list;
    struct aurora_bo *bos;

    char *workdir;
    bool workdir_owned;
    char *sim_path;

    uint64_t fence_seq;
    uint32_t version;

    bool last_launch_valid;
    aurora_launch_info last_launch;
    bool last_raster_valid;
    aurora_raster_info last_raster;

    void *backend_data;
};

/* Backends. */
const struct aurora_backend_ops *aurora_backend_mock(void);
const struct aurora_backend_ops *aurora_backend_sim(void);

/* Error plumbing (thread-local).  aurora_note_error() overwrites the message
 * of an existing error only if the new code is non-zero. */
void aurora_clear_error(void);
int aurora_set_error(int code, const char *fmt, ...);

uint64_t aurora_image_extent(const aurora_device *dev);
void aurora_note_host_write(aurora_device *dev, uint64_t end);
void aurora_note_state_write(aurora_device *dev, uint64_t end);

uint32_t aurora_read_u32_le(const uint8_t *p);
void aurora_write_u32_le(uint8_t *p, uint32_t value);

/* Validate a raw script against the documented grammar and device bounds.
 * Returns AURORA_OK or a negative error. */
int aurora_validate_script(const aurora_device *dev, const char *script);

/* Update last_launch/last_raster diagnostics by scanning a validated script. */
void aurora_record_script(aurora_device *dev, const char *script);

/* Execute a raw script (validation included) through the backend. */
int aurora_exec_script(aurora_device *dev, const char *script);

#endif /* AURORA_INTERNAL_H */
