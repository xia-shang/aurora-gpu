/*
 * Verilator simulator backend.
 *
 * Every submission becomes one simulator process:
 *
 *   aurora_sim --image <workdir>/image.bin --script <workdir>/script.sim \
 *              --save <workdir>/device.bin
 *
 * The flat device image is written before the run and device.bin (a full
 * 256 MiB image, per the backend contract) is loaded afterwards.  This makes
 * successive launches share device state.
 */
#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700

#include "aurora_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define SIM_DEFAULT_TIMEOUT_MS 300000u
#define SIM_LOG_SNIPPET 640u

struct sim_state {
    char *image_path;
    char *script_path;
    char *device_path;
    char *log_path;
};

static struct sim_state *state_of(aurora_device *dev) {
    return (struct sim_state *)dev->backend_data;
}

static char *dup_string(const char *s) {
    size_t n = strlen(s) + 1u;
    char *p = malloc(n);
    if (p != NULL) {
        memcpy(p, s, n);
    }
    return p;
}

static char *join_path(const char *dir, const char *name) {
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

/* Resolve a simulator path, searching PATH only when the name has no '/'. */
static char *resolve_executable(const char *path) {
    if (strchr(path, '/') != NULL) {
        return access(path, X_OK) == 0 ? dup_string(path) : NULL;
    }
    const char *penv = getenv("PATH");
    if (penv == NULL || penv[0] == '\0') {
        penv = "/usr/local/bin:/usr/bin:/bin";
    }
    const char *cursor = penv;
    for (;;) {
        const char *colon = strchr(cursor, ':');
        size_t len = colon != NULL ? (size_t)(colon - cursor) : strlen(cursor);
        const char *dir = cursor;
        char *candidate = NULL;
        if (len == 0) {
            candidate = join_path(".", path);
        } else {
            char *tmp = malloc(len + 1u);
            if (tmp == NULL) {
                return NULL;
            }
            memcpy(tmp, dir, len);
            tmp[len] = '\0';
            candidate = join_path(tmp, path);
            free(tmp);
        }
        if (candidate == NULL) {
            return NULL;
        }
        if (access(candidate, X_OK) == 0) {
            return candidate;
        }
        free(candidate);
        if (colon == NULL) {
            break;
        }
        cursor = colon + 1;
    }
    return NULL;
}

static int sim_open(aurora_device *dev, const char *sim_path, const char *workdir) {
    if (sim_path == NULL || sim_path[0] == '\0' || workdir == NULL) {
        return aurora_set_error(AURORA_ERR_NODEV,
                                "simulator backend needs a path and workdir");
    }
    dev->sim_path = resolve_executable(sim_path);
    if (dev->sim_path == NULL) {
        return aurora_set_error(AURORA_ERR_NOENT,
                                "simulator '%s' not found or not executable",
                                sim_path);
    }
    struct sim_state *st = calloc(1, sizeof(*st));
    if (st == NULL) {
        return aurora_set_error(AURORA_ERR_NOMEM,
                                "cannot allocate simulator backend state");
    }
    st->image_path = join_path(workdir, "image.bin");
    st->script_path = join_path(workdir, "script.sim");
    st->device_path = join_path(workdir, "device.bin");
    st->log_path = join_path(workdir, "sim.log");
    if (st->image_path == NULL || st->script_path == NULL ||
        st->device_path == NULL || st->log_path == NULL) {
        free(st->image_path);
        free(st->script_path);
        free(st->device_path);
        free(st->log_path);
        free(st);
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate simulator paths");
    }
    dev->backend_data = st;
    return AURORA_OK;
}

static void sim_close(aurora_device *dev) {
    struct sim_state *st = state_of(dev);
    if (st == NULL) {
        return;
    }
    free(st->image_path);
    free(st->script_path);
    free(st->device_path);
    free(st->log_path);
    free(st);
    dev->backend_data = NULL;
    /* dev->sim_path is owned by the device core. */
}

static int write_all(int fd, const void *data, size_t len) {
    const uint8_t *p = data;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            errno = EIO;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static int write_image(aurora_device *dev) {
    struct sim_state *st = state_of(dev);
    uint64_t extent = aurora_image_extent(dev);
    if (extent > (uint64_t)dev->mem_bytes) {
        return aurora_set_error(AURORA_ERR_PROTO, "image extent exceeds device memory");
    }
    int fd = open(st->image_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return aurora_set_error(AURORA_ERR_IO, "cannot create image '%s': %s",
                                st->image_path, strerror(errno));
    }
    int rc = write_all(fd, dev->mem, (size_t)extent);
    int saved = errno;
    if (close(fd) != 0 && rc == 0) {
        rc = -1;
        saved = errno;
    }
    if (rc != 0) {
        return aurora_set_error(AURORA_ERR_IO, "cannot write image '%s': %s",
                                st->image_path, strerror(saved));
    }
    return AURORA_OK;
}

static int write_script_file(aurora_device *dev, const char *script) {
    struct sim_state *st = state_of(dev);
    size_t len = strlen(script);
    bool newline = len == 0 || script[len - 1] != '\n';
    int fd = open(st->script_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return aurora_set_error(AURORA_ERR_IO, "cannot create script '%s': %s",
                                st->script_path, strerror(errno));
    }
    int rc = write_all(fd, script, len);
    if (rc == 0 && newline) {
        rc = write_all(fd, "\n", 1);
    }
    int saved = errno;
    if (close(fd) != 0 && rc == 0) {
        rc = -1;
        saved = errno;
    }
    if (rc != 0) {
        return aurora_set_error(AURORA_ERR_IO, "cannot write script '%s': %s",
                                st->script_path, strerror(saved));
    }
    return AURORA_OK;
}

static uint32_t sim_timeout_ms(void) {
    const char *env = getenv("AURORA_SIM_TIMEOUT_MS");
    if (env != NULL && env[0] != '\0') {
        char *end = NULL;
        unsigned long value = strtoul(env, &end, 10);
        if (end != env && *end == '\0' && value > 0 && value <= 0xFFFFFFFFul) {
            return (uint32_t)value;
        }
    }
    return SIM_DEFAULT_TIMEOUT_MS;
}

/* Run one simulator process.  Returns 0, or a negative aurora error. */
static int run_process(aurora_device *dev, char *const argv[],
                       uint32_t timeout_ms, int *exit_code, int *term_signal) {
    struct sim_state *st = state_of(dev);
    *exit_code = -1;
    *term_signal = 0;

    int log_fd = open(st->log_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (log_fd < 0) {
        return aurora_set_error(AURORA_ERR_IO, "cannot create log '%s': %s",
                                st->log_path, strerror(errno));
    }

    pid_t pid = fork();
    if (pid < 0) {
        int saved = errno;
        close(log_fd);
        return aurora_set_error(AURORA_ERR_IO, "cannot fork simulator: %s",
                                strerror(saved));
    }
    if (pid == 0) {
        (void)setpgid(0, 0);
        if (dup2(log_fd, STDOUT_FILENO) < 0 || dup2(log_fd, STDERR_FILENO) < 0) {
            _exit(127);
        }
        close(log_fd);
        execv(argv[0], argv);
        fprintf(stderr, "libaurora: cannot exec '%s': %s\n", argv[0],
                strerror(errno));
        _exit(127);
    }
    close(log_fd);

    const struct timespec pause = {0, 10 * 1000 * 1000}; /* 10 ms */
    uint64_t waited_ms = 0;
    int status = 0;
    for (;;) {
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            break;
        }
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            int saved = errno;
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            return aurora_set_error(AURORA_ERR_IO, "waitpid failed: %s",
                                    strerror(saved));
        }
        if (waited_ms >= timeout_ms) {
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            return aurora_set_error(AURORA_ERR_TIMEDOUT,
                                    "simulator exceeded %u ms (AURORA_SIM_TIMEOUT_MS)",
                                    timeout_ms);
        }
        nanosleep(&pause, NULL);
        waited_ms += 10;
    }
    if (WIFEXITED(status)) {
        *exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        *term_signal = WTERMSIG(status);
    }
    return AURORA_OK;
}

/* Read up to the last 64 KiB of the simulator log into a malloc'd string. */
static char *read_log(aurora_device *dev) {
    struct sim_state *st = state_of(dev);
    int fd = open(st->log_path, O_RDONLY);
    if (fd < 0) {
        return NULL;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 0) {
        close(fd);
        return NULL;
    }
    off_t size = sb.st_size;
    off_t start = size > 65536 ? size - 65536 : 0;
    if (lseek(fd, start, SEEK_SET) < 0) {
        close(fd);
        return NULL;
    }
    size_t want = (size_t)(size - start);
    char *buf = malloc(want + 1u);
    if (buf == NULL) {
        close(fd);
        return NULL;
    }
    size_t got = 0;
    while (got < want) {
        ssize_t n = read(fd, buf + got, want - got);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (n == 0) {
            break;
        }
        got += (size_t)n;
    }
    close(fd);
    buf[got] = '\0';
    return buf;
}

/* One-line tail of the log for aurora_last_error_string(). */
static void log_snippet(const char *log, char *out, size_t cap) {
    out[0] = '\0';
    if (log == NULL || cap == 0) {
        return;
    }
    size_t n = strlen(log);
    size_t start = n > SIM_LOG_SNIPPET ? n - SIM_LOG_SNIPPET : 0;
    size_t o = 0;
    for (size_t i = start; i < n && o + 1 < cap; i++) {
        char c = log[i];
        if (c == '\n' || c == '\r' || c == '\t') {
            c = ' ';
        }
        out[o++] = c;
    }
    out[o] = '\0';
}

static void maybe_print_log(const char *log) {
    const char *verbose = getenv("AURORA_SIM_VERBOSE");
    if (verbose != NULL && verbose[0] != '\0' && verbose[0] != '0' && log != NULL) {
        fprintf(stderr, "--- aurora_sim log ---\n%s\n", log);
    }
}


/* True if a script contains an L/LF/R command (commands that set STATUS.done).
 * The simulator exits 2 ("kernel did not complete") for a script that only
 * pokes memory, because STATUS.done is still clear; such a script is a
 * successful no-op, not a device failure. */
static bool script_has_device_work(const char *script) {
    const char *cursor = script;
    while (*cursor != '\0') {
        const char *nl = strchr(cursor, '\n');
        size_t len = nl != NULL ? (size_t)(nl - cursor) : strlen(cursor);
        char line[512];
        if (len < sizeof(line)) {
            memcpy(line, cursor, len);
            line[len] = '\0';
            char *s = line;
            while (*s == ' ' || *s == '\t') {
                s++;
            }
            if (*s == 'L' && (s[1] == ' ' || s[1] == '\t' || s[1] == 'F')) {
                return true;
            }
            if (*s == 'R' && (s[1] == ' ' || s[1] == '\t')) {
                return true;
            }
        }
        cursor = nl != NULL ? nl + 1 : cursor + len;
    }
    return false;
}

static void parse_version(aurora_device *dev, const char *log) {
    const char *p = log;
    while (p != NULL && (p = strstr(p, "version 0x")) != NULL) {
        p += 10; /* strlen("version 0x") */
        char *end = NULL;
        unsigned long value = strtoul(p, &end, 16);
        if (end != p && value <= 0xFFFFFFFFul) {
            dev->version = (uint32_t)value;
        }
        if (end == p) {
            break;
        }
        p = end;
    }
}

static int load_device_image(aurora_device *dev) {
    struct sim_state *st = state_of(dev);
    int fd = open(st->device_path, O_RDONLY);
    if (fd < 0) {
        return aurora_set_error(
            AURORA_ERR_PROTO,
            "simulator did not write '%s' (does it implement --save?)",
            st->device_path);
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        int saved = errno;
        close(fd);
        return aurora_set_error(AURORA_ERR_IO, "cannot stat '%s': %s",
                                st->device_path, strerror(saved));
    }
    if ((uint64_t)sb.st_size != (uint64_t)dev->mem_bytes) {
        close(fd);
        return aurora_set_error(
            AURORA_ERR_PROTO,
            "'%s' is %lld bytes; the backend contract requires a full %zu-byte image",
            st->device_path, (long long)sb.st_size, dev->mem_bytes);
    }
    size_t off = 0;
    while (off < dev->mem_bytes) {
        ssize_t n = read(fd, dev->mem + off, dev->mem_bytes - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            int saved = errno;
            close(fd);
            return aurora_set_error(AURORA_ERR_IO, "cannot read '%s': %s",
                                    st->device_path, strerror(saved));
        }
        if (n == 0) {
            close(fd);
            return aurora_set_error(AURORA_ERR_PROTO,
                                    "short read on '%s' after %zu bytes",
                                    st->device_path, off);
        }
        off += (size_t)n;
    }
    close(fd);

    /* Trim the image flush extent: everything above the last non-zero byte is
     * known zero both in our buffer and in a freshly loaded simulator. */
    size_t hi = dev->mem_bytes;
    while (hi > 0 && dev->mem[hi - 1] == 0) {
        hi--;
    }
    dev->state_hi = (uint64_t)hi;
    return AURORA_OK;
}

static int sim_run_script(aurora_device *dev, const char *script) {
    struct sim_state *st = state_of(dev);
    if (st == NULL) {
        return aurora_set_error(AURORA_ERR_NODEV, "simulator backend state missing");
    }
    int rc = write_script_file(dev, script);
    if (rc != AURORA_OK) {
        return rc;
    }
    rc = write_image(dev);
    if (rc != AURORA_OK) {
        return rc;
    }
    (void)unlink(st->device_path);
    (void)unlink(st->log_path);

    char *argv[12];
    int argc = 0;
    char max_cycles[32];
    const char *max_cycles_env = getenv("AURORA_SIM_MAX_CYCLES");
    argv[argc++] = dev->sim_path;
    argv[argc++] = "--image";
    argv[argc++] = st->image_path;
    argv[argc++] = "--script";
    argv[argc++] = st->script_path;
    argv[argc++] = "--save";
    argv[argc++] = st->device_path;
    if (max_cycles_env != NULL && max_cycles_env[0] != '\0') {
        char *end = NULL;
        unsigned long long value = strtoull(max_cycles_env, &end, 10);
        if (end != max_cycles_env && *end == '\0' && value > 0) {
            snprintf(max_cycles, sizeof(max_cycles), "%llu", value);
            argv[argc++] = "--max-cycles";
            argv[argc++] = max_cycles;
        }
    }
    argv[argc] = NULL;
    int exit_code = -1;
    int term_signal = 0;
    uint32_t timeout_ms = sim_timeout_ms();
    rc = run_process(dev, argv, timeout_ms, &exit_code, &term_signal);
    if (rc != AURORA_OK) {
        char *log = read_log(dev);
        maybe_print_log(log);
        free(log);
        return rc;
    }

    char *log = read_log(dev);
    maybe_print_log(log);
    parse_version(dev, log != NULL ? log : "");

    char snippet[SIM_LOG_SNIPPET + 1];
    log_snippet(log, snippet, sizeof(snippet));

    if (term_signal != 0) {
        int e = aurora_set_error(AURORA_ERR_IO,
                                 "simulator killed by signal %d: %s", term_signal,
                                 snippet);
        free(log);
        return e;
    }
    if (exit_code != 0) {
        bool no_work = !script_has_device_work(script);
        bool skipped_lf = log != NULL && strstr(log, "LF count=0, skipped") != NULL;
        bool fault_or_timeout = log != NULL &&
                                (strstr(log, "FAULT") != NULL ||
                                 strstr(log, "TIMEOUT") != NULL);
        if (exit_code == 2 && (no_work || skipped_lf) && !fault_or_timeout) {
            /* No launch/raster ran (or every LF was skipped because its count
             * register was zero).  STATUS.done is consequently clear and the
             * simulator returns 2; the memory image is still valid. */
            free(log);
            log = NULL;
            rc = load_device_image(dev);
            return rc;
        }
        int code = AURORA_ERR_IO;
        const char *what = "simulator script failed";
        if (log != NULL &&
            (strstr(log, "unknown arg") != NULL ||
             strstr(log, "unrecognized option") != NULL ||
             strstr(log, "unknown option") != NULL)) {
            code = AURORA_ERR_NOSYS;
            what = "simulator does not implement --script/--save";
        } else if (log != NULL && strstr(log, "unknown command") != NULL) {
            code = AURORA_ERR_PROTO;
            what = "simulator rejected a script command (protocol mismatch)";
        } else if (exit_code == 3) {
            what = "simulator script failed (fault/timeout)";
        } else if (exit_code == 2) {
            what = "kernel did not complete";
        }
        int e = aurora_set_error(code, "%s (exit %d): %s", what, exit_code,
                                 snippet);
        free(log);
        return e;
    }

    /* Even with exit 0, refuse to accept a fault status if the simulator
     * printed one. */
    if (log != NULL) {
        const char *p = strstr(log, "status=0x");
        if (p != NULL) {
            unsigned long status = strtoul(p + 9, NULL, 16);
            if ((status & 0x4u) != 0u) {
                int e = aurora_set_error(AURORA_ERR_IO,
                                         "device reported a fault: %s", snippet);
                free(log);
                return e;
            }
        }
    }
    free(log);

    rc = load_device_image(dev);
    if (rc != AURORA_OK) {
        return rc;
    }
    return AURORA_OK;
}

static const struct aurora_backend_ops sim_ops = {
    .name = "verilator-sim",
    .open = sim_open,
    .close = sim_close,
    .run_script = sim_run_script,
    .map_device_only = true,
    /*
     * G7.5 is not supported by this backend in this revision.  The RTL has
     * CP_CTX_* registers, but sim/main.cpp's script grammar has no
     * "write CP_CTX registers, ring CP_CTX_TAIL, poll CP_CTX_FENCE_ACK/FAULT"
     * command and no MMIO readback, and MMIO does not persist across simulator
     * processes (docs/driver-impl.md section 3.4).  Advertising context
     * support here would fake isolation, so aurora_context_create() fails with
     * AURORA_ERR_NOSYS and names the missing hook.
     */
    .supports_contexts = false,
};

const struct aurora_backend_ops *aurora_backend_sim(void) {
    return &sim_ops;
}
