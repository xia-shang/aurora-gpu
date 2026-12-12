/*
 * libaurora core: device lifecycle, buffer objects, device memory, launch and
 * raster submission, raw script validation/execution, and diagnostics.
 *
 * Backend-specific work (running the Verilator simulator, or the in-memory
 * mock) lives in backend_sim.c / backend_mock.c behind struct
 * aurora_backend_ops.
 */
#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700

#include "aurora_internal.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Thread-local error state                                                  */
/* ------------------------------------------------------------------------- */

static _Thread_local int tl_error;
static _Thread_local char tl_error_msg[768];

void aurora_clear_error(void) {
    tl_error = 0;
    tl_error_msg[0] = '\0';
}

int aurora_set_error(int code, const char *fmt, ...) {
    if (code == 0) {
        return 0;
    }
    tl_error = code;
    if (fmt != NULL) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(tl_error_msg, sizeof(tl_error_msg), fmt, ap);
        va_end(ap);
    } else {
        snprintf(tl_error_msg, sizeof(tl_error_msg), "%s", strerror(-code));
    }
    return code;
}

int aurora_last_error(void) {
    return tl_error;
}

const char *aurora_last_error_string(void) {
    return tl_error_msg;
}

const char *aurora_strerror(int err) {
    switch (err) {
    case AURORA_OK: return "success";
    case AURORA_ERR_PERM: return "operation not permitted";
    case AURORA_ERR_NOENT: return "file or simulator not found";
    case AURORA_ERR_IO: return "device or I/O error";
    case AURORA_ERR_NOMEM: return "out of memory";
    case AURORA_ERR_FAULT: return "address out of range";
    case AURORA_ERR_BUSY: return "resource busy";
    case AURORA_ERR_NODEV: return "no device backend";
    case AURORA_ERR_INVAL: return "invalid argument or malformed script";
    case AURORA_ERR_RANGE: return "value out of range";
    case AURORA_ERR_NOSYS: return "operation not supported by backend";
    case AURORA_ERR_PROTO: return "backend protocol mismatch";
    case AURORA_ERR_TIMEDOUT: return "timed out";
    default: return "unknown error";
    }
}

/* ------------------------------------------------------------------------- */
/* Small helpers                                                             */
/* ------------------------------------------------------------------------- */

uint32_t aurora_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

void aurora_write_u32_le(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)(value & 0xffu);
    p[1] = (uint8_t)((value >> 8) & 0xffu);
    p[2] = (uint8_t)((value >> 16) & 0xffu);
    p[3] = (uint8_t)((value >> 24) & 0xffu);
}

uint64_t aurora_image_extent(const aurora_device *dev) {
    uint64_t hi = dev->host_hi > dev->state_hi ? dev->host_hi : dev->state_hi;
    if (hi > dev->mem_bytes) {
        hi = dev->mem_bytes;
    }
    return hi;
}

void aurora_note_host_write(aurora_device *dev, uint64_t end) {
    if (end > dev->host_hi) {
        dev->host_hi = end;
    }
    if (end > dev->mem_bytes) {
        dev->host_hi = dev->mem_bytes;
    }
}

void aurora_note_state_write(aurora_device *dev, uint64_t end) {
    if (end > dev->state_hi) {
        dev->state_hi = end;
    }
    if (end > dev->mem_bytes) {
        dev->state_hi = dev->mem_bytes;
    }
}

static uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1u;
    char *p = malloc(n);
    if (p != NULL) {
        memcpy(p, s, n);
    }
    return p;
}

static char *path_join(const char *dir, const char *name) {
    size_t dl = strlen(dir);
    size_t nl = strlen(name);
    bool slash = dl > 0 && dir[dl - 1] == '/';
    char *p = malloc(dl + (slash ? 0u : 1u) + nl + 1u);
    if (p == NULL) {
        return NULL;
    }
    memcpy(p, dir, dl);
    if (!slash) {
        p[dl++] = '/';
    }
    memcpy(p + dl, name, nl + 1u);
    return p;
}

static int ensure_directory(const char *path) {
    char *tmp = xstrdup(path);
    if (tmp == NULL) {
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate path");
    }
    size_t len = strlen(tmp);
    while (len > 1 && tmp[len - 1] == '/') {
        tmp[--len] = '\0';
    }
    for (char *p = tmp + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
                int e = errno;
                free(tmp);
                return aurora_set_error(AURORA_ERR_IO, "cannot create '%s': %s",
                                        path, strerror(e));
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
        int e = errno;
        free(tmp);
        return aurora_set_error(AURORA_ERR_IO, "cannot create '%s': %s",
                                path, strerror(e));
    }
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
        int e = errno;
        free(tmp);
        return aurora_set_error(AURORA_ERR_IO, "'%s' is not a directory: %s",
                                path, strerror(e));
    }
    free(tmp);
    return AURORA_OK;
}

static char *make_temp_dir(void) {
    const char *base = getenv("TMPDIR");
    if (base == NULL || base[0] == '\0') {
        base = "/tmp";
    }
    size_t n = strlen(base) + sizeof("/aurora-XXXXXX");
    char *buf = malloc(n);
    if (buf == NULL) {
        aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate temporary path");
        return NULL;
    }
    snprintf(buf, n, "%s/aurora-XXXXXX", base);
    if (mkdtemp(buf) == NULL) {
        int e = errno;
        free(buf);
        aurora_set_error(AURORA_ERR_IO, "cannot create temporary directory: %s",
                         strerror(e));
        return NULL;
    }
    return buf;
}

/* ------------------------------------------------------------------------- */
/* Buffer objects                                                            */
/* ------------------------------------------------------------------------- */

struct aurora_bo *aurora_find_bo(const aurora_device *dev,
                                 const aurora_bo *bo) {
    if (dev == NULL || bo == NULL) {
        return NULL;
    }
    for (struct aurora_bo *it = dev->bos; it != NULL; it = it->next) {
        if (it == bo) {
            return it;
        }
    }
    return NULL;
}

static void free_range_insert(aurora_device *dev, uint64_t addr, uint64_t size) {
    struct aurora_free_range *prev = NULL;
    struct aurora_free_range *cur = dev->free_list;
    while (cur != NULL && cur->addr < addr) {
        prev = cur;
        cur = cur->next;
    }
    struct aurora_free_range *range = calloc(1, sizeof(*range));
    if (range == NULL) {
        /* Allocation bookkeeping failed; leaking the range is preferable to
         * corrupting the free list.  The BO itself is still freed. */
        return;
    }
    range->addr = addr;
    range->size = size;
    range->next = cur;
    if (prev != NULL) {
        prev->next = range;
    } else {
        dev->free_list = range;
    }
    if (cur != NULL && range->addr + range->size == cur->addr) {
        range->size += cur->size;
        range->next = cur->next;
        free(cur);
    }
    if (prev != NULL && prev->addr + prev->size == range->addr) {
        prev->size += range->size;
        prev->next = range->next;
        free(range);
    }
}

int aurora_bo_alloc(aurora_device *dev, size_t size, uint32_t flags,
                    aurora_bo **out) {
    aurora_clear_error();
    if (dev == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or out pointer");
    }
    if (size == 0) {
        return aurora_set_error(AURORA_ERR_INVAL, "BO size must be non-zero");
    }
    if ((flags & ~(uint32_t)(AURORA_BO_HOST_VISIBLE | AURORA_BO_UNCACHED)) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "unknown BO flag 0x%x", flags);
    }
    if ((uint64_t)size > (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_NOMEM,
                                "BO size %zu exceeds device memory %zu",
                                size, dev->mem_bytes);
    }
    uint64_t need = align_up_u64((uint64_t)size, AURORA_BO_ALIGN);
    if (need < (uint64_t)size) {
        return aurora_set_error(AURORA_ERR_NOMEM, "BO size overflow");
    }

    uint64_t addr = 0;
    bool found = false;
    struct aurora_free_range **pp = &dev->free_list;
    while (*pp != NULL) {
        struct aurora_free_range *r = *pp;
        if (r->size >= need) {
            addr = r->addr;
            found = true;
            if (r->size == need) {
                *pp = r->next;
                free(r);
            } else {
                r->addr += need;
                r->size -= need;
            }
            break;
        }
        pp = &(*pp)->next;
    }
    if (!found) {
        if (dev->heap_next > (uint64_t)dev->mem_bytes ||
            need > (uint64_t)dev->mem_bytes - dev->heap_next) {
            return aurora_set_error(AURORA_ERR_NOMEM,
                                    "device heap exhausted (need %llu, free %llu)",
                                    (unsigned long long)need,
                                    (unsigned long long)((uint64_t)dev->mem_bytes -
                                                         dev->heap_next));
        }
        addr = dev->heap_next;
        dev->heap_next += need;
    }

    struct aurora_bo *bo = calloc(1, sizeof(*bo));
    if (bo == NULL) {
        free_range_insert(dev, addr, need);
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate BO handle");
    }
    bo->dev = dev;
    bo->addr = addr;
    bo->size = size;
    bo->reserved = need;
    bo->flags = flags;
    bo->next = dev->bos;
    dev->bos = bo;
    *out = bo;
    return AURORA_OK;
}

int aurora_bo_free(aurora_device *dev, aurora_bo *bo) {
    aurora_clear_error();
    if (dev == NULL || bo == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or BO");
    }
    if (bo->dev != dev || aurora_find_bo(dev, bo) == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "BO does not belong to device");
    }
    if (bo->map_count != 0u) {
        return aurora_set_error(AURORA_ERR_BUSY,
                                "BO is mapped (%u outstanding maps)",
                                bo->map_count);
    }
    if (aurora_bo_has_vm_maps(dev, bo)) {
        return aurora_set_error(AURORA_ERR_BUSY,
                                "BO is mapped into a context VM");
    }
    if (bo->owner != NULL) {
        bo->owner->private_bos--;
        bo->owner = NULL;
    }
    struct aurora_bo **pp = &dev->bos;
    while (*pp != NULL && *pp != bo) {
        pp = &(*pp)->next;
    }
    if (*pp == bo) {
        *pp = bo->next;
    }
    free_range_insert(dev, bo->addr, bo->reserved);
    free(bo);
    return AURORA_OK;
}

uint64_t aurora_bo_gpu_addr(const aurora_bo *bo) {
    return bo != NULL ? bo->addr : 0u;
}

size_t aurora_bo_size(const aurora_bo *bo) {
    return bo != NULL ? bo->size : 0u;
}

int aurora_bo_map(aurora_device *dev, aurora_bo *bo, void **ptr) {
    aurora_clear_error();
    if (dev == NULL || bo == NULL || ptr == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device, BO or out pointer");
    }
    if (bo->dev != dev || aurora_find_bo(dev, bo) == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "BO does not belong to device");
    }
    if ((bo->flags & AURORA_BO_HOST_VISIBLE) == 0u && !dev->ops->map_device_only) {
        return aurora_set_error(AURORA_ERR_NOSYS,
                                "device-only BO is not mappable on this backend");
    }
    *ptr = dev->mem + bo->addr;
    bo->map_count++;
    return AURORA_OK;
}

int aurora_bo_unmap(aurora_device *dev, aurora_bo *bo) {
    aurora_clear_error();
    if (dev == NULL || bo == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or BO");
    }
    if (bo->dev != dev || aurora_find_bo(dev, bo) == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "BO does not belong to device");
    }
    if (bo->map_count == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "BO is not mapped");
    }
    bo->map_count--;
    return AURORA_OK;
}

static int bo_range(const aurora_bo *bo, size_t offset, size_t len) {
    if (offset > bo->size || len > bo->size - offset) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "BO range [%zu,%zu) exceeds size %zu",
                                offset, offset + len, bo->size);
    }
    return AURORA_OK;
}

int aurora_bo_read(aurora_device *dev, const aurora_bo *bo, size_t offset,
                   void *buf, size_t len) {
    aurora_clear_error();
    if (dev == NULL || bo == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or BO");
    }
    if (bo->dev != dev || aurora_find_bo(dev, bo) == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "BO does not belong to device");
    }
    if (len == 0u) {
        return AURORA_OK;
    }
    if (buf == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null destination buffer");
    }
    int rc = bo_range(bo, offset, len);
    if (rc != AURORA_OK) {
        return rc;
    }
    memcpy(buf, dev->mem + bo->addr + offset, len);
    return AURORA_OK;
}

int aurora_bo_write(aurora_device *dev, aurora_bo *bo, size_t offset,
                    const void *buf, size_t len) {
    aurora_clear_error();
    if (dev == NULL || bo == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or BO");
    }
    if (bo->dev != dev || aurora_find_bo(dev, bo) == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "BO does not belong to device");
    }
    if (len == 0u) {
        return AURORA_OK;
    }
    if (buf == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null source buffer");
    }
    int rc = bo_range(bo, offset, len);
    if (rc != AURORA_OK) {
        return rc;
    }
    memcpy(dev->mem + bo->addr + offset, buf, len);
    aurora_note_host_write(dev, bo->addr + offset + len);
    return AURORA_OK;
}

/* ------------------------------------------------------------------------- */
/* Raw device memory                                                         */
/* ------------------------------------------------------------------------- */

int aurora_mem_write(aurora_device *dev, uint64_t addr, const void *buf,
                     size_t len) {
    aurora_clear_error();
    if (dev == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device");
    }
    if (addr > (uint64_t)dev->mem_bytes ||
        (uint64_t)len > (uint64_t)dev->mem_bytes - addr) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "write [0x%llx,+%zu) exceeds device memory",
                                (unsigned long long)addr, len);
    }
    if (len == 0u) {
        return AURORA_OK;
    }
    if (buf == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null source buffer");
    }
    memcpy(dev->mem + addr, buf, len);
    aurora_note_host_write(dev, addr + len);
    return AURORA_OK;
}

int aurora_mem_read(aurora_device *dev, uint64_t addr, void *buf, size_t len) {
    aurora_clear_error();
    if (dev == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device");
    }
    if (addr > (uint64_t)dev->mem_bytes ||
        (uint64_t)len > (uint64_t)dev->mem_bytes - addr) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "read [0x%llx,+%zu) exceeds device memory",
                                (unsigned long long)addr, len);
    }
    if (len == 0u) {
        return AURORA_OK;
    }
    if (buf == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null destination buffer");
    }
    memcpy(buf, dev->mem + addr, len);
    return AURORA_OK;
}

/* ------------------------------------------------------------------------- */
/* Kernel load                                                               */
/* ------------------------------------------------------------------------- */

int aurora_kernel_load(aurora_device *dev, const void *bin, size_t len,
                       uint64_t addr) {
    aurora_clear_error();
    if (dev == NULL || bin == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or kernel image");
    }
    if (len == 0u || (len % 8u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "kernel length %zu is not a non-zero multiple of 8",
                                len);
    }
    if (addr >= (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "kernel address 0x%llx exceeds device memory",
                                (unsigned long long)addr);
    }
    if ((addr % 8u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "kernel address 0x%llx is not 8-byte aligned",
                                (unsigned long long)addr);
    }
    if ((uint64_t)len > (uint64_t)dev->mem_bytes - addr) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "kernel [0x%llx,+%zu) exceeds device memory",
                                (unsigned long long)addr, len);
    }
    memcpy(dev->mem + addr, bin, len);
    aurora_note_host_write(dev, addr + len);
    return AURORA_OK;
}

/* ------------------------------------------------------------------------- */
/* Script validation                                                         */
/* ------------------------------------------------------------------------- */

static int parse_u64(const char *token, uint64_t max, uint64_t *out,
                     unsigned line_no, const char *what) {
    if (token[0] == '-') {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "line %u: %s must be unsigned", line_no, what);
    }
    errno = 0;
    char *end = NULL;
    unsigned long long value = strtoull(token, &end, 0);
    if (errno != 0 || end == token || *end != '\0') {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "line %u: invalid %s '%s'", line_no, what, token);
    }
    if (value > max) {
        return aurora_set_error(AURORA_ERR_RANGE,
                                "line %u: %s '%s' exceeds maximum 0x%llx",
                                line_no, what, token, (unsigned long long)max);
    }
    *out = (uint64_t)value;
    return AURORA_OK;
}

static int check_mem_span(const aurora_device *dev, uint64_t addr, uint64_t len,
                          unsigned line_no, const char *what) {
    if (addr > (uint64_t)dev->mem_bytes ||
        len > (uint64_t)dev->mem_bytes - addr) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "line %u: %s [0x%llx,+%llu) exceeds device memory",
                                line_no, what, (unsigned long long)addr,
                                (unsigned long long)len);
    }
    return AURORA_OK;
}

static int validate_launch_fields(const aurora_device *dev, const char *code_s,
                                  const char *grid_s, const char *block_s,
                                  const char *const_s, const char *entry_s,
                                  unsigned line_no, bool has_grid) {
    uint64_t code = 0, grid = 1, block = 0, cconst = 0, entry = 0;
    int rc;
    if ((rc = parse_u64(code_s, UINT32_MAX, &code, line_no, "code address")) != 0) {
        return rc;
    }
    if (has_grid && (rc = parse_u64(grid_s, UINT32_MAX, &grid, line_no, "grid")) != 0) {
        return rc;
    }
    if ((rc = parse_u64(block_s, UINT32_MAX, &block, line_no, "block")) != 0) {
        return rc;
    }
    if ((rc = parse_u64(const_s, UINT32_MAX, &cconst, line_no, "constant address")) != 0) {
        return rc;
    }
    if ((rc = parse_u64(entry_s, UINT32_MAX, &entry, line_no, "entry")) != 0) {
        return rc;
    }
    if (has_grid && grid == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "line %u: grid must be >= 1", line_no);
    }
    if (block == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "line %u: block must be >= 1", line_no);
    }
    if (block > AURORA_MAX_BLOCK_THREADS) {
        return aurora_set_error(AURORA_ERR_RANGE,
                                "line %u: block %llu exceeds %u", line_no,
                                (unsigned long long)block,
                                AURORA_MAX_BLOCK_THREADS);
    }
    if ((entry % 8u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "line %u: entry 0x%llx is not 8-byte aligned",
                                line_no, (unsigned long long)entry);
    }
    if ((code % 8u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "line %u: code address 0x%llx is not 8-byte aligned",
                                line_no, (unsigned long long)code);
    }
    if (code >= (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "line %u: code address 0x%llx exceeds device memory",
                                line_no, (unsigned long long)code);
    }
    if (cconst != 0u) {
        if ((cconst % 4u) != 0u) {
            return aurora_set_error(AURORA_ERR_INVAL,
                                    "line %u: constant address 0x%llx is not 4-byte aligned",
                                    line_no, (unsigned long long)cconst);
        }
        if (cconst >= (uint64_t)dev->mem_bytes) {
            return aurora_set_error(AURORA_ERR_FAULT,
                                    "line %u: constant address 0x%llx exceeds device memory",
                                    line_no, (unsigned long long)cconst);
        }
    }
    return AURORA_OK;
}

static int validate_raster_fields(const aurora_device *dev, const char *vbase_s,
                                  const char *tris_s, const char *fbase_s,
                                  const char *count_s, const char *width_s,
                                  const char *height_s, unsigned line_no) {
    uint64_t vbase = 0, tris = 0, fbase = 0, count = 0, width = 0, height = 0;
    int rc;
    if ((rc = parse_u64(vbase_s, UINT32_MAX, &vbase, line_no, "vertex base")) != 0 ||
        (rc = parse_u64(tris_s, UINT32_MAX, &tris, line_no, "triangle count")) != 0 ||
        (rc = parse_u64(fbase_s, UINT32_MAX, &fbase, line_no, "fragment base")) != 0 ||
        (rc = parse_u64(count_s, UINT32_MAX, &count, line_no, "count address")) != 0 ||
        (rc = parse_u64(width_s, UINT32_MAX, &width, line_no, "width")) != 0 ||
        (rc = parse_u64(height_s, UINT32_MAX, &height, line_no, "height")) != 0) {
        return rc;
    }
    if (width == 0u || height == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "line %u: raster width/height must be non-zero",
                                line_no);
    }
    if (width > UINT64_MAX / height || width * height > UINT64_MAX / 4u) {
        return aurora_set_error(AURORA_ERR_RANGE,
                                "line %u: framebuffer dimensions overflow", line_no);
    }
    uint64_t fb_bytes = width * height * 4u;
    if ((rc = check_mem_span(dev, fbase, fb_bytes, line_no, "framebuffer")) != 0) {
        return rc;
    }
    if ((count % 4u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "line %u: count address 0x%llx is not 4-byte aligned",
                                line_no, (unsigned long long)count);
    }
    if ((rc = check_mem_span(dev, count, 4u, line_no, "fragment count")) != 0) {
        return rc;
    }
    if (vbase >= (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "line %u: vertex base 0x%llx exceeds device memory",
                                line_no, (unsigned long long)vbase);
    }
    if (tris != 0u && (uint64_t)32u > (uint64_t)dev->mem_bytes - vbase) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "line %u: vertex buffer exceeds device memory",
                                line_no);
    }
    return AURORA_OK;
}

int aurora_validate_script(const aurora_device *dev, const char *script) {
    if (dev == NULL || script == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or script");
    }
    size_t total = strlen(script);
    if (total > AURORA_MAX_SCRIPT_BYTES) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "script is %zu bytes (max %u)", total,
                                AURORA_MAX_SCRIPT_BYTES);
    }
    const char *cursor = script;
    unsigned line_no = 0;
    char line[4096];
    while (*cursor != '\0') {
        line_no++;
        const char *nl = strchr(cursor, '\n');
        size_t len = nl != NULL ? (size_t)(nl - cursor) : strlen(cursor);
        if (len >= sizeof(line)) {
            return aurora_set_error(AURORA_ERR_INVAL,
                                    "line %u: line longer than %zu bytes",
                                    line_no, sizeof(line) - 1u);
        }
        memcpy(line, cursor, len);
        line[len] = '\0';
        cursor = nl != NULL ? nl + 1 : cursor + len;

        while (len > 0 && line[len - 1] == '\r') {
            line[--len] = '\0';
        }
        for (size_t i = 0; i < len; i++) {
            if (line[i] == '#' &&
                (i == 0u || line[i - 1] == ' ' || line[i - 1] == '\t')) {
                line[i] = '\0';
                len = i;
                break;
            }
        }
        char *s = line;
        while (*s == ' ' || *s == '\t') {
            s++;
        }
        size_t slen = strlen(s);
        while (slen > 0 && (s[slen - 1] == ' ' || s[slen - 1] == '\t')) {
            s[--slen] = '\0';
        }
        if (*s == '\0') {
            continue;
        }

        char *tok[8] = {NULL};
        int ntok = 0;
        char *save = NULL;
        for (char *t = strtok_r(s, " \t", &save); t != NULL;
             t = strtok_r(NULL, " \t", &save)) {
            if (ntok == (int)(sizeof(tok) / sizeof(tok[0]))) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: too many fields", line_no);
            }
            tok[ntok++] = t;
        }
        if (ntok == 0) {
            continue;
        }
        const char *cmd = tok[0];
        int rc = AURORA_OK;
        if (strcmp(cmd, "W") == 0) {
            uint64_t addr = 0, data = 0;
            if (ntok != 3) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: W needs 2 fields", line_no);
            }
            if ((rc = parse_u64(tok[1], 0xFFFCu, &addr, line_no, "MMIO address")) != 0 ||
                (rc = parse_u64(tok[2], UINT32_MAX, &data, line_no, "MMIO data")) != 0) {
                return rc;
            }
            if ((addr % 4u) != 0u) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: MMIO address 0x%llx is not 4-byte aligned",
                                        line_no, (unsigned long long)addr);
            }
        } else if (strcmp(cmd, "S") == 0) {
            uint64_t addr = 0, data = 0;
            if (ntok != 3) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: S needs 2 fields", line_no);
            }
            if ((rc = parse_u64(tok[1], UINT32_MAX, &addr, line_no, "poke address")) != 0 ||
                (rc = parse_u64(tok[2], UINT32_MAX, &data, line_no, "poke data")) != 0) {
                return rc;
            }
            if ((rc = check_mem_span(dev, addr, 4u, line_no, "poke")) != 0) {
                return rc;
            }
        } else if (strcmp(cmd, "L") == 0) {
            if (ntok != 6) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: L needs 5 fields", line_no);
            }
            if ((rc = validate_launch_fields(dev, tok[1], tok[2], tok[3], tok[4],
                                             tok[5], line_no, true)) != 0) {
                return rc;
            }
        } else if (strcmp(cmd, "LF") == 0) {
            uint64_t count_mmio = 0;
            if (ntok != 6) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: LF needs 5 fields", line_no);
            }
            if ((rc = validate_launch_fields(dev, tok[1], NULL, tok[2], tok[3],
                                             tok[4], line_no, false)) != 0) {
                return rc;
            }
            if ((rc = parse_u64(tok[5], 0xFFFCu, &count_mmio, line_no,
                                "count MMIO address")) != 0) {
                return rc;
            }
            if ((count_mmio % 4u) != 0u) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: count MMIO address 0x%llx is not 4-byte aligned",
                                        line_no, (unsigned long long)count_mmio);
            }
        } else if (strcmp(cmd, "R") == 0) {
            if (ntok != 7) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: R needs 6 fields", line_no);
            }
            if ((rc = validate_raster_fields(dev, tok[1], tok[2], tok[3], tok[4],
                                             tok[5], tok[6], line_no)) != 0) {
                return rc;
            }
        } else if (strcmp(cmd, "D") == 0) {
            uint64_t addr = 0, size = 0;
            if (ntok != 4) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: D needs 3 fields", line_no);
            }
            if ((rc = parse_u64(tok[1], UINT32_MAX, &addr, line_no, "dump address")) != 0 ||
                (rc = parse_u64(tok[2], UINT32_MAX, &size, line_no, "dump size")) != 0) {
                return rc;
            }
            if ((rc = check_mem_span(dev, addr, size, line_no, "dump")) != 0) {
                return rc;
            }
            if (strchr(tok[3], '#') != NULL) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: dump path may not contain '#'",
                                        line_no);
            }
        } else if (strcmp(cmd, "P") == 0) {
            uint64_t addr = 0, width = 0, height = 0;
            if (ntok != 5) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: P needs 4 fields", line_no);
            }
            if ((rc = parse_u64(tok[1], UINT32_MAX, &addr, line_no, "PPM address")) != 0 ||
                (rc = parse_u64(tok[2], UINT32_MAX, &width, line_no, "PPM width")) != 0 ||
                (rc = parse_u64(tok[3], UINT32_MAX, &height, line_no, "PPM height")) != 0) {
                return rc;
            }
            if (width == 0u || height == 0u) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: PPM width/height must be non-zero",
                                        line_no);
            }
            if (width > UINT64_MAX / height || width * height > UINT64_MAX / 4u) {
                return aurora_set_error(AURORA_ERR_RANGE,
                                        "line %u: PPM dimensions overflow", line_no);
            }
            if ((rc = check_mem_span(dev, addr, width * height * 4u, line_no,
                                     "PPM image")) != 0) {
                return rc;
            }
            if (strchr(tok[4], '#') != NULL) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: PPM path may not contain '#'",
                                        line_no);
            }
        } else if (strcmp(cmd, "C") == 0) {
            uint64_t cycles = 0;
            if (ntok != 2) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: C needs 1 field", line_no);
            }
            if ((rc = parse_u64(tok[1], UINT64_MAX, &cycles, line_no,
                                "cycle count")) != 0) {
                return rc;
            }
        } else if (strcmp(cmd, "G") == 0) {
            if (ntok != 1) {
                return aurora_set_error(AURORA_ERR_INVAL,
                                        "line %u: G takes no fields", line_no);
            }
        } else {
            return aurora_set_error(AURORA_ERR_INVAL,
                                    "line %u: unknown command '%s'", line_no, cmd);
        }
    }
    return AURORA_OK;
}

/* ------------------------------------------------------------------------- */
/* Script diagnostics recording                                              */
/* ------------------------------------------------------------------------- */

void aurora_record_script(aurora_device *dev, const char *script) {
    const char *cursor = script;
    char line[4096];
    while (*cursor != '\0') {
        const char *nl = strchr(cursor, '\n');
        size_t len = nl != NULL ? (size_t)(nl - cursor) : strlen(cursor);
        if (len >= sizeof(line)) {
            break;
        }
        memcpy(line, cursor, len);
        line[len] = '\0';
        cursor = nl != NULL ? nl + 1 : cursor + len;
        char *s = line;
        while (*s == ' ' || *s == '\t') {
            s++;
        }
        if (*s == '\0' || *s == '#') {
            continue;
        }
        char *save = NULL;
        char *cmd = strtok_r(s, " \t", &save);
        if (cmd == NULL) {
            continue;
        }
        char *f[7];
        int n = 0;
        for (char *t = strtok_r(NULL, " \t", &save); t != NULL && n < 7;
             t = strtok_r(NULL, " \t", &save)) {
            f[n++] = t;
        }
        if (strcmp(cmd, "L") == 0 && n == 5) {
            dev->last_launch.code_addr = strtoull(f[0], NULL, 0);
            dev->last_launch.grid = (uint32_t)strtoul(f[1], NULL, 0);
            dev->last_launch.block = (uint32_t)strtoul(f[2], NULL, 0);
            dev->last_launch.const_addr = strtoull(f[3], NULL, 0);
            dev->last_launch.entry = (uint32_t)strtoul(f[4], NULL, 0);
            dev->last_launch_valid = true;
        } else if (strcmp(cmd, "LF") == 0 && n == 5) {
            dev->last_launch.code_addr = strtoull(f[0], NULL, 0);
            dev->last_launch.grid = 0; /* derived on-device */
            dev->last_launch.block = (uint32_t)strtoul(f[1], NULL, 0);
            dev->last_launch.const_addr = strtoull(f[2], NULL, 0);
            dev->last_launch.entry = (uint32_t)strtoul(f[3], NULL, 0);
            dev->last_launch_valid = true;
        } else if (strcmp(cmd, "R") == 0 && n == 6) {
            dev->last_raster.vertex_base = strtoull(f[0], NULL, 0);
            dev->last_raster.tri_count = (uint32_t)strtoul(f[1], NULL, 0);
            dev->last_raster.frag_base = strtoull(f[2], NULL, 0);
            dev->last_raster.count_addr = strtoull(f[3], NULL, 0);
            dev->last_raster.width = (uint32_t)strtoul(f[4], NULL, 0);
            dev->last_raster.height = (uint32_t)strtoul(f[5], NULL, 0);
            dev->last_raster_valid = true;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Script execution                                                          */
/* ------------------------------------------------------------------------- */

int aurora_exec_script(aurora_device *dev, const char *script) {
    int rc = aurora_validate_script(dev, script);
    if (rc != AURORA_OK) {
        return rc;
    }
    rc = dev->ops->run_script(dev, script);
    if (rc != AURORA_OK) {
        return rc;
    }
    aurora_record_script(dev, script);
    return AURORA_OK;
}

int aurora_submit(aurora_device *dev, const char *script) {
    aurora_clear_error();
    if (dev == NULL || script == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or script");
    }
    return aurora_exec_script(dev, script);
}

int aurora_submit_file(aurora_device *dev, const char *path) {
    aurora_clear_error();
    if (dev == NULL || path == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or path");
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return aurora_set_error(AURORA_ERR_NOENT, "cannot open script '%s': %s",
                                path, strerror(errno));
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_IO, "cannot seek script '%s'", path);
    }
    long length = ftell(f);
    if (length < 0) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_IO, "cannot size script '%s'", path);
    }
    if ((unsigned long)length > AURORA_MAX_SCRIPT_BYTES) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_INVAL,
                                "script '%s' is %ld bytes (max %u)", path, length,
                                AURORA_MAX_SCRIPT_BYTES);
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_IO, "cannot rewind script '%s'", path);
    }
    size_t n = (size_t)length;
    char *buf = malloc(n + 1u);
    if (buf == NULL) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate script buffer");
    }
    size_t got = fread(buf, 1, n, f);
    fclose(f);
    if (got != n) {
        free(buf);
        return aurora_set_error(AURORA_ERR_IO,
                                "short read on script '%s' (%zu/%zu)", path,
                                got, n);
    }
    buf[n] = '\0';
    int rc = aurora_exec_script(dev, buf);
    free(buf);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Launch, fence, raster                                                     */
/* ------------------------------------------------------------------------- */

static int checked_format(char *out, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(out, cap, fmt, ap);
    va_end(ap);
    if (n < 0) {
        return aurora_set_error(AURORA_ERR_IO, "script formatting failed");
    }
    if ((size_t)n >= cap) {
        return aurora_set_error(AURORA_ERR_RANGE,
                                "script command does not fit in %zu bytes", cap);
    }
    return AURORA_OK;
}

int aurora_launch(aurora_device *dev, uint64_t code_addr, uint32_t grid,
                  uint32_t block, uint64_t const_addr, uint32_t entry) {
    aurora_clear_error();
    if (dev == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device");
    }
    if (grid == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "grid must be >= 1");
    }
    if (block == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "block must be >= 1");
    }
    if (block > AURORA_MAX_BLOCK_THREADS) {
        return aurora_set_error(AURORA_ERR_RANGE, "block %u exceeds %u", block,
                                AURORA_MAX_BLOCK_THREADS);
    }
    if (code_addr >= (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "code address 0x%llx exceeds device memory",
                                (unsigned long long)code_addr);
    }
    if ((code_addr % 8u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "code address 0x%llx is not 8-byte aligned",
                                (unsigned long long)code_addr);
    }
    if (const_addr >= (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "constant address 0x%llx exceeds device memory",
                                (unsigned long long)const_addr);
    }
    if ((const_addr % 4u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "constant address 0x%llx is not 4-byte aligned",
                                (unsigned long long)const_addr);
    }
    if ((entry % 8u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "entry 0x%x is not 8-byte aligned", entry);
    }
    char script[256];
    int rc = checked_format(script, sizeof(script),
                            "L 0x%llx 0x%x 0x%x 0x%llx 0x%x\n",
                            (unsigned long long)code_addr, grid, block,
                            (unsigned long long)const_addr, entry);
    if (rc != AURORA_OK) {
        return rc;
    }
    return aurora_exec_script(dev, script);
}

int aurora_launch_count(aurora_device *dev, uint64_t code_addr, uint32_t block,
                        uint64_t const_addr, uint32_t entry,
                        uint32_t count_mmio) {
    aurora_clear_error();
    if (dev == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device");
    }
    if (block == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL, "block must be >= 1");
    }
    if (block > AURORA_MAX_BLOCK_THREADS) {
        return aurora_set_error(AURORA_ERR_RANGE, "block %u exceeds %u", block,
                                AURORA_MAX_BLOCK_THREADS);
    }
    if (code_addr >= (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "code address 0x%llx exceeds device memory",
                                (unsigned long long)code_addr);
    }
    if ((code_addr % 8u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "code address 0x%llx is not 8-byte aligned",
                                (unsigned long long)code_addr);
    }
    if (const_addr >= (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "constant address 0x%llx exceeds device memory",
                                (unsigned long long)const_addr);
    }
    if ((const_addr % 4u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "constant address 0x%llx is not 4-byte aligned",
                                (unsigned long long)const_addr);
    }
    if ((entry % 8u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "entry 0x%x is not 8-byte aligned", entry);
    }
    if (count_mmio > 0xFFFCu || (count_mmio % 4u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "count MMIO address 0x%x is not an aligned 16-bit register",
                                count_mmio);
    }
    char script[256];
    int rc = checked_format(script, sizeof(script),
                            "LF 0x%llx 0x%x 0x%llx 0x%x 0x%x\n",
                            (unsigned long long)code_addr, block,
                            (unsigned long long)const_addr, entry, count_mmio);
    if (rc != AURORA_OK) {
        return rc;
    }
    return aurora_exec_script(dev, script);
}

int aurora_wait(aurora_device *dev, uint32_t timeout_ms) {
    (void)timeout_ms;
    aurora_clear_error();
    if (dev == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device");
    }
    /* All current backends execute submissions synchronously, so there is
     * never outstanding work here.  A queued backend will use timeout_ms. */
    return AURORA_OK;
}

int aurora_fence(aurora_device *dev, uint64_t *seq) {
    aurora_clear_error();
    if (dev == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device");
    }
    dev->fence_seq++;
    if (seq != NULL) {
        *seq = dev->fence_seq;
    }
    /* The simulator backend is synchronous: every launch has already waited
     * for STATUS.done and read FENCE_ACK.  A future ring/ioctl backend will
     * map this to a timeline fence. */
    return AURORA_OK;
}

int aurora_raster_start(aurora_device *dev, uint64_t vertex_base,
                        uint32_t tri_count, uint64_t frag_base,
                        uint64_t count_addr, uint32_t width, uint32_t height) {
    aurora_clear_error();
    if (dev == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device");
    }
    if (width == 0u || height == 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "raster width/height must be non-zero");
    }
    if ((uint64_t)width > UINT64_MAX / (uint64_t)height ||
        (uint64_t)width * height > UINT64_MAX / 4u) {
        return aurora_set_error(AURORA_ERR_RANGE,
                                "framebuffer dimensions overflow");
    }
    uint64_t fb_bytes = (uint64_t)width * height * 4u;
    if (frag_base > (uint64_t)dev->mem_bytes ||
        fb_bytes > (uint64_t)dev->mem_bytes - frag_base) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "framebuffer [0x%llx,+%llu) exceeds device memory",
                                (unsigned long long)frag_base,
                                (unsigned long long)fb_bytes);
    }
    if (count_addr > (uint64_t)dev->mem_bytes ||
        4u > (uint64_t)dev->mem_bytes - count_addr) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "fragment count address 0x%llx exceeds device memory",
                                (unsigned long long)count_addr);
    }
    if ((count_addr % 4u) != 0u) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "fragment count address 0x%llx is not 4-byte aligned",
                                (unsigned long long)count_addr);
    }
    if (vertex_base >= (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "vertex base 0x%llx exceeds device memory",
                                (unsigned long long)vertex_base);
    }
    char script[256];
    int rc = checked_format(script, sizeof(script),
                            "R 0x%llx 0x%x 0x%llx 0x%llx 0x%x 0x%x\n",
                            (unsigned long long)vertex_base, tri_count,
                            (unsigned long long)frag_base,
                            (unsigned long long)count_addr, width, height);
    if (rc != AURORA_OK) {
        return rc;
    }
    return aurora_exec_script(dev, script);
}

int aurora_raster_wait(aurora_device *dev, uint32_t timeout_ms) {
    return aurora_wait(dev, timeout_ms);
}

int aurora_get_frag_count(aurora_device *dev, uint32_t *count) {
    aurora_clear_error();
    if (dev == NULL || count == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or out pointer");
    }
    if (!dev->last_raster_valid) {
        return aurora_set_error(AURORA_ERR_INVAL,
                                "no raster pass has been submitted");
    }
    if (dev->last_raster.count_addr > (uint64_t)dev->mem_bytes ||
        4u > (uint64_t)dev->mem_bytes - dev->last_raster.count_addr) {
        return aurora_set_error(AURORA_ERR_FAULT,
                                "fragment count address is outside device memory");
    }
    *count = aurora_read_u32_le(dev->mem + dev->last_raster.count_addr);
    return AURORA_OK;
}

int aurora_get_last_launch(const aurora_device *dev, aurora_launch_info *out) {
    aurora_clear_error();
    if (dev == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or out pointer");
    }
    if (!dev->last_launch_valid) {
        return aurora_set_error(AURORA_ERR_INVAL, "no launch has been submitted");
    }
    *out = dev->last_launch;
    return AURORA_OK;
}

int aurora_get_last_raster(const aurora_device *dev, aurora_raster_info *out) {
    aurora_clear_error();
    if (dev == NULL || out == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device or out pointer");
    }
    if (!dev->last_raster_valid) {
        return aurora_set_error(AURORA_ERR_INVAL, "no raster pass has been submitted");
    }
    *out = dev->last_raster;
    return AURORA_OK;
}

/* ------------------------------------------------------------------------- */
/* Device lifecycle                                                          */
/* ------------------------------------------------------------------------- */

static void device_destroy(aurora_device *dev) {
    if (dev == NULL) {
        return;
    }
    if (dev->ops != NULL && dev->ops->close != NULL) {
        dev->ops->close(dev);
    }
    /* Contexts own VM maps, queues (with their internal ring BOs) and fences;
     * tear them down before the remaining BO list. */
    aurora_contexts_free_all(dev);
    struct aurora_bo *bo = dev->bos;
    while (bo != NULL) {
        struct aurora_bo *next = bo->next;
        free(bo);
        bo = next;
    }
    struct aurora_free_range *range = dev->free_list;
    while (range != NULL) {
        struct aurora_free_range *next = range->next;
        free(range);
        range = next;
    }
    if (dev->workdir_owned && dev->workdir != NULL) {
        static const char *const files[] = {"image.bin", "script.sim",
                                            "device.bin", "sim.log"};
        for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
            char *path = path_join(dev->workdir, files[i]);
            if (path != NULL) {
                unlink(path);
                free(path);
            }
        }
        rmdir(dev->workdir);
    }
    free(dev->workdir);
    free(dev->sim_path);
    free(dev->mem);
    free(dev);
}

aurora_device *aurora_device_open(const char *sim_path, const char *workdir) {
    aurora_clear_error();
    bool use_mock = sim_path == NULL || sim_path[0] == '\0' ||
                    strcmp(sim_path, "mock") == 0;
    const char *backend_env = getenv("AURORA_BACKEND");
    if (backend_env != NULL && strcmp(backend_env, "mock") == 0) {
        use_mock = true;
    }

    aurora_device *dev = calloc(1, sizeof(*dev));
    if (dev == NULL) {
        aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate device");
        return NULL;
    }
    dev->mem_bytes = (size_t)AURORA_DEVICE_MEMORY_BYTES;
    dev->mem = calloc(1, dev->mem_bytes);
    if (dev->mem == NULL) {
        aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate %zu bytes of device memory",
                         dev->mem_bytes);
        free(dev);
        return NULL;
    }
    dev->heap_next = AURORA_HEAP_BASE;
    dev->version = AURORA_DEVICE_VERSION;
    dev->ops = use_mock ? aurora_backend_mock() : aurora_backend_sim();

    if (!use_mock) {
        if (workdir != NULL && workdir[0] != '\0') {
            int rc = ensure_directory(workdir);
            if (rc != AURORA_OK) {
                free(dev->mem);
                free(dev);
                return NULL;
            }
            dev->workdir = xstrdup(workdir);
            dev->workdir_owned = false;
        } else {
            dev->workdir = make_temp_dir();
            dev->workdir_owned = true;
        }
        if (dev->workdir == NULL) {
            free(dev->mem);
            free(dev);
            return NULL;
        }
    }

    if (dev->ops->open != NULL) {
        int rc = dev->ops->open(dev, sim_path, dev->workdir);
        if (rc != AURORA_OK) {
            device_destroy(dev);
            return NULL;
        }
    }
    return dev;
}

int aurora_device_close(aurora_device *dev) {
    if (dev == NULL) {
        return aurora_set_error(AURORA_ERR_INVAL, "null device");
    }
    device_destroy(dev);
    aurora_clear_error();
    return AURORA_OK;
}

const char *aurora_backend_name(const aurora_device *dev) {
    return (dev != NULL && dev->ops != NULL) ? dev->ops->name : "none";
}

uint64_t aurora_device_memory_size(const aurora_device *dev) {
    return dev != NULL ? (uint64_t)dev->mem_bytes : 0u;
}

uint32_t aurora_device_version(const aurora_device *dev) {
    return dev != NULL ? dev->version : 0u;
}
