/* Clean-room userspace syscall-transport boundary over the bounded shim.
 * SPDX-License-Identifier: Apache-2.0 */
#include "aurora_uapi.h"
#include "aurora_shim.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

struct uapi_fd {
    bool used;
    uint32_t flags;
    aurora_shim *shim;
};

static struct uapi_fd uapi_fds[AURORA_UAPI_MAX_FDS];

int aurora_uapi_open(const char *path, uint32_t flags) {
    if ((flags & ~(AURORA_UAPI_F_RDWR | AURORA_UAPI_F_NONBLOCK)) != 0u ||
        (flags & AURORA_UAPI_F_RDWR) == 0u) {
        return AURORA_IOCTL_ERR_INVAL;
    }
    int slot = -1;
    for (int i = 0; i < (int)AURORA_UAPI_MAX_FDS; i++) {
        if (!uapi_fds[i].used) { slot = i; break; }
    }
    if (slot < 0) return AURORA_IOCTL_ERR_NOMEM;
    const char *dev = path;
    if (dev == NULL || dev[0] == '\0' || strcmp(dev, "/dev/aurora") == 0)
        dev = "mock";
    aurora_shim *s = aurora_shim_open(dev, NULL);
    if (s == NULL) return AURORA_IOCTL_ERR_NODEV;
    uapi_fds[slot].used = true;
    uapi_fds[slot].flags = flags;
    uapi_fds[slot].shim = s;
    return slot + 1;
}

int aurora_uapi_ioctl(int fd, uint32_t request, void *arg) {
    if (fd <= 0 || fd > (int)AURORA_UAPI_MAX_FDS)
        return AURORA_IOCTL_ERR_NOENT;
    struct uapi_fd *f = &uapi_fds[fd - 1];
    if (!f->used || f->shim == NULL) return AURORA_IOCTL_ERR_NOENT;
    if (arg == NULL) return AURORA_IOCTL_ERR_INVAL;
    if ((request & 0x3fffu) == 0u) return AURORA_IOCTL_ERR_INVAL;
    return aurora_shim_ioctl(f->shim, request, arg);
}

int aurora_uapi_close(int fd) {
    if (fd <= 0 || fd > (int)AURORA_UAPI_MAX_FDS)
        return AURORA_IOCTL_ERR_NOENT;
    struct uapi_fd *f = &uapi_fds[fd - 1];
    if (!f->used || f->shim == NULL) return AURORA_IOCTL_ERR_NOENT;
    int rc = aurora_shim_close(f->shim);
    memset(f, 0, sizeof(*f));
    return rc;
}

const char *aurora_uapi_backend(int fd) {
    if (fd <= 0 || fd > (int)AURORA_UAPI_MAX_FDS) return NULL;
    struct uapi_fd *f = &uapi_fds[fd - 1];
    if (!f->used || f->shim == NULL) return NULL;
    return aurora_shim_backend_name(f->shim);
}

const char *aurora_uapi_error_string(int fd) {
    if (fd <= 0 || fd > (int)AURORA_UAPI_MAX_FDS) return "bad descriptor";
    struct uapi_fd *f = &uapi_fds[fd - 1];
    if (!f->used || f->shim == NULL) return "bad descriptor";
    return aurora_shim_last_error_string(f->shim);
}
