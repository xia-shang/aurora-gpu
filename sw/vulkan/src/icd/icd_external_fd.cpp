// External fence/semaphore OPAQUE_FD payload helpers.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

#include <dirent.h>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

namespace aurora_icd {

// ---------------------------------------------------------------------------
// External fence/semaphore OPAQUE_FD helpers
//
// OPAQUE_FD payloads are real Linux eventfds (or, for imported foreign
// descriptors, any pollable descriptor).  Fence and binary-semaphore state is
// encoded by readability (the eventfd counter is nonzero when signaled);
// timeline-semaphore state is encoded by the eventfd counter value itself.
// Every descriptor Vulkan owns is tracked so duplicate imports are rejected
// and teardown never leaks descriptors.  A small process-wide inode -> payload
// kind table catches importing a fence fd as a semaphore (or a binary
// semaphore fd as a timeline semaphore) within the process.
// ---------------------------------------------------------------------------




std::mutex g_ext_fd_mutex;
// Serializes timeline eventfd read-modify-write probes within this process so
// two Vulkan objects sharing one opaque timeline fd never observe the brief
// restore window or lose an update.
std::mutex g_ext_timeline_mutex;
std::set<int> g_ext_owned_fds;
std::vector<ExtFdKindInfo> g_ext_payloads;

int ext_dup_cloexec(int fd);

bool ext_same_file(int a, int b) {
    if (a < 0 || b < 0) return false;
    long r;
    do {
        r = syscall(__NR_kcmp, getpid(), getpid(), 0 /* KCMP_FILE */, a, b);
    } while (r < 0 && errno == EINTR);
    return r == 0;
}

// True when any descriptor in this process other than `exclude_a`/`exclude_b`
// refers to the same file description as `canary_fd`.  Used to keep cross-kind
// metadata alive while an application-owned OPAQUE_FD export is still open even
// after all Vulkan objects referencing the payload were destroyed.
bool ext_other_fd_shares_canary_locked(int canary_fd, int exclude_a,
                                       int exclude_b) {
    if (canary_fd < 0) return false;
    DIR* dir = opendir("/proc/self/fd");
    if (!dir) return false;
    bool found = false;
    const int dir_fd = dirfd(dir);
    for (;;) {
        errno = 0;
        struct dirent* ent = readdir(dir);
        if (!ent) break;
        char* end = nullptr;
        long fd = std::strtol(ent->d_name, &end, 10);
        if (!end || *end != '\0' || fd < 0 || fd > 0x7fffffffL) continue;
        const int cand = static_cast<int>(fd);
        if (cand == canary_fd || cand == exclude_a || cand == exclude_b ||
            cand == dir_fd)
            continue;
        if (ext_same_file(cand, canary_fd)) {
            found = true;
            break;
        }
    }
    closedir(dir);
    return found;
}

void ext_prune_unreferenced_locked() {
    for (size_t i = 0; i < g_ext_payloads.size();) {
        ExtFdKindInfo& e = g_ext_payloads[i];
        if (e.refs > 0 ||
            ext_other_fd_shares_canary_locked(e.canary_fd, -1, -1)) {
            ++i;
            continue;
        }
        if (e.canary_fd >= 0) ::close(e.canary_fd);
        g_ext_payloads.erase(g_ext_payloads.begin() + i);
    }
}

bool ext_owned_try_add(int fd) {
    if (fd < 0) return false;
    std::lock_guard<std::mutex> lock(g_ext_fd_mutex);
    ext_prune_unreferenced_locked();
    return g_ext_owned_fds.insert(fd).second;
}

void ext_owned_forget(int fd) {
    if (fd < 0) return;
    std::lock_guard<std::mutex> lock(g_ext_fd_mutex);
    g_ext_owned_fds.erase(fd);
}

void ext_close_owned(int fd) {
    if (fd < 0) return;
    int close_canary = -1;
    {
        std::lock_guard<std::mutex> lock(g_ext_fd_mutex);
        g_ext_owned_fds.erase(fd);
        size_t found = g_ext_payloads.size();
        for (size_t i = 0; i < g_ext_payloads.size(); ++i) {
            if (!ext_same_file(fd, g_ext_payloads[i].canary_fd)) continue;
            found = i;
            break;
        }
        ::close(fd);
        if (found < g_ext_payloads.size()) {
            ExtFdKindInfo& e = g_ext_payloads[found];
            if (e.refs > 0) --e.refs;
            if (e.refs <= 0 &&
                !ext_other_fd_shares_canary_locked(e.canary_fd, -1, -1)) {
                close_canary = e.canary_fd;
                g_ext_payloads.erase(g_ext_payloads.begin() + found);
            }
        }
        ext_prune_unreferenced_locked();
    }
    if (close_canary >= 0) ::close(close_canary);
}

void ext_register_kind(int fd, ExtPayloadKind kind) {
    if (fd < 0) return;
    std::lock_guard<std::mutex> lock(g_ext_fd_mutex);
    ext_prune_unreferenced_locked();
    for (ExtFdKindInfo& e : g_ext_payloads) {
        if (!ext_same_file(fd, e.canary_fd)) continue;
        if (e.kind == kind) ++e.refs;
        return;
    }
    ExtFdKindInfo info;
    info.kind = kind;
    info.refs = 1;
    info.canary_fd = ext_dup_cloexec(fd);
    if (info.canary_fd >= 0) g_ext_payloads.push_back(info);
}

void ext_note_exported_kind(int fd, ExtPayloadKind kind) {
    // The owning object already registered the payload kind before dup; an
    // exported app-owned fd inherits that metadata through kcmp while the
    // canary is retained for as long as any exported descriptor stays open.
    (void)fd;
    (void)kind;
}

// Returns false when this fd is known to belong to a different payload kind.
bool ext_check_kind(int fd, ExtPayloadKind expected, bool* known) {
    *known = false;
    if (fd < 0) return false;
    std::lock_guard<std::mutex> lock(g_ext_fd_mutex);
    ext_prune_unreferenced_locked();
    for (const ExtFdKindInfo& e : g_ext_payloads) {
        if (!ext_same_file(fd, e.canary_fd)) continue;
        *known = true;
        return e.kind == expected;
    }
    return true;
}

int ext_make_eventfd(uint64_t initial) {
    if (initial > kEventfdMaxValue) return -1;
    int fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (fd < 0) return -1;
    if (!ext_owned_try_add(fd)) {
        ::close(fd);
        return -1;
    }
    if (initial > 0) {
        uint64_t v = initial;
        ssize_t n;
        do {
            n = ::write(fd, &v, sizeof v);
        } while (n < 0 && errno == EINTR);
        if (n != static_cast<ssize_t>(sizeof v)) {
            ext_close_owned(fd);
            return -1;
        }
    }
    return fd;
}

int ext_dup_cloexec(int fd) {
    if (fd < 0) return -1;
    int out;
    do {
        out = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    } while (out < 0 && errno == EINTR);
    return out;
}

bool ext_fd_valid(int fd) {
    if (fd < 0) return false;
    int flags;
    do {
        flags = fcntl(fd, F_GETFD);
    } while (flags < 0 && errno == EINTR);
    return flags >= 0;
}

bool ext_fd_readable(int fd) {
    if (fd < 0) return false;
    struct pollfd p {};
    p.fd = fd;
    p.events = POLLIN;
    for (;;) {
        int r = ::poll(&p, 1, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        return (p.revents & POLLIN) != 0;
    }
}

bool ext_fd_write_u64(int fd, uint64_t value) {
    if (fd < 0 || value == 0) return value == 0;
    ssize_t n;
    do {
        n = ::write(fd, &value, sizeof value);
    } while (n < 0 && errno == EINTR);
    return n == static_cast<ssize_t>(sizeof value);
}

bool ext_fd_signal(int fd, uint64_t value, const char* what) {
    if (ext_fd_write_u64(fd, value)) return true;
    int err = errno;
    ICD_ERROR("%s: signaling the external file descriptor %d failed: %s",
              what, fd, std::strerror(err));
    return false;
}

bool ext_fd_drain(int fd, const char* what) {
    if (fd < 0) return true;
    for (int spin = 0; spin < 4096; ++spin) {
        struct pollfd p {};
        p.fd = fd;
        p.events = POLLIN;
        int r;
        do {
            r = ::poll(&p, 1, 0);
        } while (r < 0 && errno == EINTR);
        if (r < 0) {
            ICD_ERROR("%s: poll(%d) failed: %s", what, fd,
                      std::strerror(errno));
            return false;
        }
        if (r == 0 || (p.revents & POLLIN) == 0) return true;
        uint64_t buf[32];
        ssize_t n;
        do {
            n = ::read(fd, buf, sizeof buf);
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            ICD_ERROR("%s: read(%d) failed: %s", what, fd,
                      std::strerror(errno));
            return false;
        }
        if (n == 0) return true;
    }
    return true;
}

// Reads the timeline value stored in an eventfd without permanently consuming
// it.  A descriptor with no pending counter (not readable) represents 0.
// Caller must hold g_ext_timeline_mutex.
bool ext_fd_read_timeline_locked(int fd, uint64_t* out, const char* what) {
    *out = 0;
    if (fd < 0) return false;
    if (!ext_fd_readable(fd)) return true;
    uint64_t v = 0;
    ssize_t n;
    do {
        n = ::read(fd, &v, sizeof v);
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) return true;
        ICD_ERROR("%s: reading timeline fd %d failed: %s", what, fd,
                  std::strerror(errno));
        return false;
    }
    if (n == 0) {
        *out = 0;
        return true;
    }
    if (n != static_cast<ssize_t>(sizeof v)) {
        ICD_ERROR("%s: timeline fd %d returned %zd bytes (expected 8)", what,
                  fd, n);
        return false;
    }
    // Restore the shared counter immediately.  This is an internal probe of
    // our own eventfd; the write cannot block because the counter is empty.
    if (v > 0) {
        ssize_t w;
        do {
            w = ::write(fd, &v, sizeof v);
        } while (w < 0 && errno == EINTR);
        if (w != static_cast<ssize_t>(sizeof v)) {
            ICD_ERROR("%s: restoring timeline fd %d failed: %s", what, fd,
                      std::strerror(errno));
            return false;
        }
    }
    *out = v;
    return true;
}

bool ext_fd_read_timeline(int fd, uint64_t* out, const char* what) {
    std::lock_guard<std::mutex> lock(g_ext_timeline_mutex);
    return ext_fd_read_timeline_locked(fd, out, what);
}

// Atomically advances a shared timeline eventfd to `next`.  `advanced` is
// false (with *current set) when next does not increase the payload.  Returns
// false only for a real IO/range failure.
bool ext_fd_timeline_signal(int fd, uint64_t next, uint64_t* current_out,
                            bool* advanced, const char* what) {
    std::lock_guard<std::mutex> lock(g_ext_timeline_mutex);
    *current_out = 0;
    *advanced = false;
    if (!ext_fd_read_timeline_locked(fd, current_out, what)) return false;
    if (next <= *current_out) return true;
    if (next > kEventfdMaxValue) {
        ICD_ERROR("%s: timeline value %llu exceeds the bounded external "
                  "semaphore range", what,
                  static_cast<unsigned long long>(next));
        return false;
    }
    if (!ext_fd_signal(fd, next - *current_out, what)) return false;
    *advanced = true;
    return true;
}

// Fence payload helpers (caller holds fence->mutex).
bool fence_signaled_locked(VkFence_T* f) {
    if (f->fd >= 0) return ext_fd_readable(f->fd);
    return f->signaled;
}

bool fence_ensure_fd_locked(VkFence_T* f, std::string* error) {
    if (f->fd >= 0) return true;
    int fd = ext_make_eventfd(f->signaled ? 1ull : 0ull);
    if (fd < 0) {
        if (error) *error = "eventfd creation failed";
        return false;
    }
    f->fd = fd;
    f->signaled = false;
    ext_register_kind(fd, ExtPayloadKind::Fence);
    return true;
}

bool fence_signal_locked(VkFence_T* f, const char* what, std::string* error) {
    if (f->fd >= 0) {
        if (!ext_fd_signal(f->fd, 1, what)) {
            if (error) *error = "external fence signal failed";
            return false;
        }
        return true;
    }
    f->signaled = true;
    return true;
}

bool fence_unsignal_locked(VkFence_T* f, const char* what, std::string* error) {
    if (f->fd >= 0) {
        if (!ext_fd_drain(f->fd, what)) {
            if (error) *error = "external fence reset failed";
            return false;
        }
    }
    f->signaled = false;
    return true;
}

void fence_close_current_locked(VkFence_T* f) {
    if (f->fd >= 0) {
        ext_close_owned(f->fd);
        f->fd = -1;
    }
}

void fence_clear_saved_locked(VkFence_T* f) {
    if (f->saved_fd >= 0) {
        ext_close_owned(f->saved_fd);
        f->saved_fd = -1;
    }
    f->saved_valid = false;
    f->saved_signaled = false;
    f->saved_exportable_opaque = false;
    f->saved_imported = false;
}

void fence_restore_saved_locked(VkFence_T* f) {
    f->fd = f->saved_fd;
    f->signaled = f->saved_signaled;
    f->exportable_opaque = f->saved_exportable_opaque;
    f->imported = f->saved_imported;
    f->saved_fd = -1;
    f->saved_valid = false;
    f->saved_signaled = false;
    f->saved_exportable_opaque = false;
    f->saved_imported = false;
    f->temporary = false;
}

// Semaphore payload helpers (caller holds semaphore->mutex).
bool sem_current_timeline_locked(VkSemaphore_T* s, uint64_t* out,
                                 const char* what) {
    if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) return false;
    if (s->fd >= 0) {
        uint64_t v = 0;
        if (!ext_fd_read_timeline(s->fd, &v, what)) return false;
        s->value = v;
        *out = v;
        return true;
    }
    *out = s->value;
    return true;
}

bool sem_ensure_fd_locked(VkSemaphore_T* s, const char* what,
                          std::string* error) {
    if (s->fd >= 0) return true;
    int fd = -1;
    if (s->type == VK_SEMAPHORE_TYPE_TIMELINE) {
        if (s->value > kEventfdMaxValue) {
            ICD_ERROR("%s: timeline value %llu cannot be represented in an "
                      "external eventfd", what,
                      static_cast<unsigned long long>(s->value));
            if (error) *error = "timeline value out of external fd range";
            return false;
        }
        fd = ext_make_eventfd(s->value);
        if (fd < 0) {
            if (error) *error = "eventfd creation failed";
            return false;
        }
        ext_register_kind(fd, ExtPayloadKind::SemaphoreTimeline);
    } else {
        fd = ext_make_eventfd(s->binary_signaled ? 1ull : 0ull);
        if (fd < 0) {
            if (error) *error = "eventfd creation failed";
            return false;
        }
        ext_register_kind(fd, ExtPayloadKind::SemaphoreBinary);
    }
    s->fd = fd;
    return true;
}

bool sem_signal_binary_locked(VkSemaphore_T* s, const char* what,
                              std::string* error) {
    if (s->type != VK_SEMAPHORE_TYPE_BINARY) return false;
    if (s->fd >= 0) {
        if (!ext_fd_signal(s->fd, 1, what)) {
            if (error) *error = "external binary semaphore signal failed";
            return false;
        }
        return true;
    }
    s->binary_signaled = true;
    return true;
}

bool sem_timeline_signal_locked(VkSemaphore_T* s, uint64_t value,
                                const char* what, std::string* error) {
    if (s->type != VK_SEMAPHORE_TYPE_TIMELINE) return false;
    if (s->fd >= 0) {
        uint64_t current = 0;
        bool advanced = false;
        if (!ext_fd_timeline_signal(s->fd, value, &current, &advanced,
                                    what)) {
            if (error) *error = "external timeline semaphore signal failed";
            return false;
        }
        if (!advanced) {
            ICD_ERROR("%s: timeline signal value %llu is not greater than the "
                      "current value %llu", what,
                      static_cast<unsigned long long>(value),
                      static_cast<unsigned long long>(current));
            if (error) *error = "timeline signal value does not advance";
            return false;
        }
        s->value = value;
        return true;
    }
    uint64_t current = s->value;
    if (value <= current) {
        ICD_ERROR("%s: timeline signal value %llu is not greater than the "
                  "current value %llu", what,
                  static_cast<unsigned long long>(value),
                  static_cast<unsigned long long>(current));
        if (error) *error = "timeline signal value does not advance";
        return false;
    }
    s->value = value;
    return true;
}

void sem_close_current_locked(VkSemaphore_T* s) {
    if (s->fd >= 0) {
        ext_close_owned(s->fd);
        s->fd = -1;
    }
}

void sem_clear_saved_locked(VkSemaphore_T* s) {
    if (s->saved_fd >= 0) {
        ext_close_owned(s->saved_fd);
        s->saved_fd = -1;
    }
    s->saved_valid = false;
    s->saved_type = VK_SEMAPHORE_TYPE_BINARY;
    s->saved_value = 0;
    s->saved_binary_signaled = false;
    s->saved_exportable_opaque = false;
    s->saved_imported = false;
}

void sem_restore_saved_locked(VkSemaphore_T* s) {
    s->fd = s->saved_fd;
    s->saved_fd = -1;
    s->value = s->saved_value;
    s->binary_signaled = s->saved_binary_signaled;
    s->exportable_opaque = s->saved_exportable_opaque;
    s->imported = s->saved_imported;
    s->temporary = false;
    s->saved_valid = false;
    s->saved_type = VK_SEMAPHORE_TYPE_BINARY;
    s->saved_value = 0;
    s->saved_binary_signaled = false;
    s->saved_exportable_opaque = false;
    s->saved_imported = false;
}


}  // namespace aurora_icd
