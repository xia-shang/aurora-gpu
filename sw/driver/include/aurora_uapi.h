/*
 * Aurora clean-room userspace syscall-transport boundary (ABI v3).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * A bounded, Linux/DRM-style open/ioctl/close dispatch surface over the
 * versioned aurora_ioctl ABI.  This is a userspace transport boundary (there
 * is no kernel module in this tree): open() resolves a device path to the
 * mock or Verilator-sim shim, returns a process-local descriptor, and ioctl()
 * validates descriptor state and dispatches the exact request/version/size/
 * capability contract.  Unknown descriptors, flags, requests, versions and
 * sizes fail loudly without touching device state.
 */
#ifndef AURORA_UAPI_H
#define AURORA_UAPI_H

#include "aurora_ioctl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AURORA_UAPI_F_RDONLY 0x1u
#define AURORA_UAPI_F_WRONLY 0x2u
#define AURORA_UAPI_F_RDWR (AURORA_UAPI_F_RDONLY | AURORA_UAPI_F_WRONLY)
#define AURORA_UAPI_F_NONBLOCK 0x4u
#define AURORA_UAPI_MAX_FDS 8u

/* Open a device transport. path NULL/""/"mock" selects the deterministic mock;
 * otherwise path is the Verilator simulator executable. Returns a positive
 * descriptor or a negative enum aurora_ioctl_status. */
int aurora_uapi_open(const char *path, uint32_t flags);
/* Operate on an open descriptor: request is one of AURORA_IOCTL_*; arg points
 * to the matching v1/v2/v3 request structure. */
int aurora_uapi_ioctl(int fd, uint32_t request, void *arg);
int aurora_uapi_close(int fd);
const char *aurora_uapi_backend(int fd);
const char *aurora_uapi_error_string(int fd);

#ifdef __cplusplus
}
#endif
#endif /* AURORA_UAPI_H */
