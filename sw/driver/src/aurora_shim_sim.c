/*
 * Verilator simulator transport for the Aurora bounded driver shim.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Each operation runs the existing aurora_sim script interface with the
 * current flat device image.  Scripts only use already-implemented commands
 * (W, C, Y, X, RG, E, FW) and only touch existing host registers (CP_CTX_* and
 * A2H_*).  No RTL, MMIO window or wire format is changed.  Because the
 * bring-up simulator reinitializes host MMIO per process, every script
 * re-programs the needed CP/A2H state from validated shim state; the
 * ProtectedDoorbell generation is rotated to the host-tracked value with
 * existing A2H_Q_ARM writes.
 */
#define _POSIX_C_SOURCE 200809L
#define _XOPEN_SOURCE 700

#include "aurora_shim_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define SIM_MEM_BYTES ((size_t)AURORA_IOCTL_DEVICE_MEMORY_BYTES)
#define SIM_DEFAULT_TIMEOUT_MS 600000u

struct sim_backend {
    char *sim_path;
    char *image_path;
    char *script_path;
    char *device_path;
    char *log_path;
    char *fw_path;
    unsigned runs;
    unsigned long long last_cycles;
};

struct sb {
    char *buf;
    size_t len;
    size_t cap;
    bool failed;
};

static struct sim_backend *sim_of(aurora_shim *s) {
    return (struct sim_backend *)s->backend_data;
}

static char *sim_strdup(const char *text) {
    if (text == NULL) {
        return NULL;
    }
    size_t n = strlen(text) + 1u;
    char *copy = malloc(n);
    if (copy != NULL) {
        memcpy(copy, text, n);
    }
    return copy;
}

static char *sim_join_path(const char *dir, const char *name) {
    size_t dl = strlen(dir);
    size_t nl = strlen(name);
    bool slash = dl > 0u && dir[dl - 1u] == '/';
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

static char *sim_resolve_executable(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return NULL;
    }
    if (strchr(path, '/') != NULL) {
        return access(path, X_OK) == 0 ? sim_strdup(path) : NULL;
    }
    const char *penv = getenv("PATH");
    if (penv == NULL || penv[0] == '\0') {
        penv = "/usr/local/bin:/usr/bin:/bin";
    }
    const char *cursor = penv;
    for (;;) {
        const char *colon = strchr(cursor, ':');
        size_t len = colon != NULL ? (size_t)(colon - cursor) : strlen(cursor);
        char *dir = malloc(len + 1u);
        if (dir == NULL) {
            return NULL;
        }
        memcpy(dir, cursor, len);
        dir[len] = '\0';
        char *candidate = sim_join_path(len == 0u ? "." : dir, path);
        free(dir);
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

static void sb_init(struct sb *b) {
    b->buf = NULL;
    b->len = 0;
    b->cap = 0;
    b->failed = false;
}

static void sb_free(struct sb *b) {
    free(b->buf);
    b->buf = NULL;
    b->len = 0;
    b->cap = 0;
}

static void sb_reserve(struct sb *b, size_t extra) {
    if (b->failed) {
        return;
    }
    if (b->len + extra + 1u <= b->cap) {
        return;
    }
    size_t ncap = b->cap == 0u ? 4096u : b->cap;
    while (ncap < b->len + extra + 1u) {
        ncap *= 2u;
    }
    char *nb = realloc(b->buf, ncap);
    if (nb == NULL) {
        b->failed = true;
        return;
    }
    b->buf = nb;
    b->cap = ncap;
}

static void sb_addf(struct sb *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        b->failed = true;
        va_end(ap2);
        return;
    }
    sb_reserve(b, (size_t)need);
    if (!b->failed) {
        vsnprintf(b->buf + b->len, b->cap - b->len, fmt, ap2);
        b->len += (size_t)need;
    }
    va_end(ap2);
}

static void sb_w(struct sb *b, uint32_t addr, uint32_t value) {
    sb_addf(b, "W 0x%x 0x%x\n", addr, value);
}

static void sb_rg(struct sb *b, uint16_t *reads, size_t *nreads,
                  size_t max_reads, uint32_t addr) {
    if (*nreads < max_reads) {
        reads[*nreads] = (uint16_t)addr;
    }
    (*nreads)++;
    sb_addf(b, "RG 0x%x\n", addr);
}

static void sb_wait_ge(struct sb *b, uint32_t addr, uint32_t mask,
                       uint32_t value, uint64_t cycles) {
    sb_addf(b, "Y 0x%x 0x%x 0x%x %llu\n", addr, mask, value,
            (unsigned long long)cycles);
}

static void sb_delay(struct sb *b, uint64_t cycles) {
    sb_addf(b, "C %llu\n", (unsigned long long)cycles);
}

static void sim_backend_free(struct sim_backend *st) {
    if (st == NULL) {
        return;
    }
    free(st->sim_path);
    free(st->image_path);
    free(st->script_path);
    free(st->device_path);
    free(st->log_path);
    free(st->fw_path);
    free(st);
}

int aurora_shim_backend_sim_open(aurora_shim *s, const char *sim_path,
                                 const char *workdir) {
    struct sim_backend *st = calloc(1, sizeof(*st));
    if (st == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                     "cannot allocate simulator state");
    }
    st->sim_path = sim_resolve_executable(sim_path);
    if (st->sim_path == NULL) {
        sim_backend_free(st);
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_NOENT,
            "simulator '%s' not found or not executable",
            sim_path != NULL ? sim_path : "(null)");
    }
    st->image_path = sim_join_path(workdir, "image.bin");
    st->script_path = sim_join_path(workdir, "script.sim");
    st->device_path = sim_join_path(workdir, "device.bin");
    st->log_path = sim_join_path(workdir, "sim.log");
    if (st->image_path == NULL || st->script_path == NULL ||
        st->device_path == NULL || st->log_path == NULL) {
        sim_backend_free(st);
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                     "cannot allocate simulator paths");
    }
    const char *env_fw = getenv("AURORA_GPU_FW");
    if (env_fw != NULL && env_fw[0] != '\0') {
        st->fw_path = sim_strdup(env_fw);
    } else if (access("build/gpu-fw/gpu_fw.bin", R_OK) == 0) {
        st->fw_path = sim_strdup("build/gpu-fw/gpu_fw.bin");
    }
    s->ops = aurora_shim_backend_sim();
    s->backend_data = st;
    return AURORA_IOCTL_OK;
}

void aurora_shim_backend_sim_close(aurora_shim *s) {
    sim_backend_free(sim_of(s));
    s->backend_data = NULL;
}

static const struct shim_backend_ops sim_ops;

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

static int sim_write_files(aurora_shim *s, const char *script) {
    struct sim_backend *st = sim_of(s);
    uint64_t extent = s->mem_high;
    if (extent > (uint64_t)SIM_MEM_BYTES) {
        extent = (uint64_t)SIM_MEM_BYTES;
    }
    if (extent == 0u) {
        extent = 1u; /* an explicit empty image is avoided for old loaders */
    }
    int fd = open(st->image_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                     "cannot create image '%s': %s",
                                     st->image_path, strerror(errno));
    }
    int rc = write_all(fd, s->mem, (size_t)extent);
    int saved = errno;
    if (close(fd) != 0 && rc == 0) {
        rc = -1;
        saved = errno;
    }
    if (rc != 0) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                     "cannot write image '%s': %s",
                                     st->image_path, strerror(saved));
    }

    size_t len = strlen(script);
    bool newline = len == 0u || script[len - 1u] != '\n';
    fd = open(st->script_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                     "cannot create script '%s': %s",
                                     st->script_path, strerror(errno));
    }
    rc = write_all(fd, script, len);
    if (rc == 0 && newline) {
        rc = write_all(fd, "\n", 1);
    }
    saved = errno;
    if (close(fd) != 0 && rc == 0) {
        rc = -1;
        saved = errno;
    }
    if (rc != 0) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                     "cannot write script '%s': %s",
                                     st->script_path, strerror(saved));
    }
    return AURORA_IOCTL_OK;
}

static uint32_t sim_timeout_ms(void) {
    const char *env = getenv("AURORA_SIM_TIMEOUT_MS");
    if (env != NULL && env[0] != '\0') {
        char *end = NULL;
        unsigned long v = strtoul(env, &end, 10);
        if (end != env && *end == '\0' && v > 0 && v <= 0xfffffffful) {
            return (uint32_t)v;
        }
    }
    return SIM_DEFAULT_TIMEOUT_MS;
}

static char *sim_read_log(aurora_shim *s) {
    struct sim_backend *st = sim_of(s);
    int fd = open(st->log_path, O_RDONLY);
    if (fd < 0) {
        return sim_strdup("");
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 0) {
        close(fd);
        return sim_strdup("");
    }
    off_t size = sb.st_size;
    off_t start = size > 262144 ? size - 262144 : 0;
    if (lseek(fd, start, SEEK_SET) < 0) {
        close(fd);
        return sim_strdup("");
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

static void sim_snippet(const char *log, char *out, size_t cap) {
    out[0] = '\0';
    if (log == NULL || cap == 0u) {
        return;
    }
    size_t n = strlen(log);
    size_t start = n > 500u ? n - 500u : 0u;
    size_t o = 0;
    for (size_t i = start; i < n && o + 1u < cap; i++) {
        char c = log[i];
        if (c == '\n' || c == '\r' || c == '\t') {
            c = ' ';
        }
        out[o++] = c;
    }
    out[o] = '\0';
}

static int sim_run_process(aurora_shim *s, char *const argv[],
                           uint32_t timeout_ms, int *exit_code,
                           int *term_signal) {
    struct sim_backend *st = sim_of(s);
    *exit_code = -1;
    *term_signal = 0;
    int log_fd = open(st->log_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (log_fd < 0) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                     "cannot create simulator log: %s",
                                     strerror(errno));
    }
    pid_t pid = fork();
    if (pid < 0) {
        int e = errno;
        close(log_fd);
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                     "cannot fork simulator: %s", strerror(e));
    }
    if (pid == 0) {
        (void)setpgid(0, 0);
        if (dup2(log_fd, STDOUT_FILENO) < 0 ||
            dup2(log_fd, STDERR_FILENO) < 0) {
            _exit(127);
        }
        close(log_fd);
        execv(argv[0], argv);
        _exit(127);
    }
    close(log_fd);
    const struct timespec pause = {0, 10 * 1000 * 1000};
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
            int e = errno;
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                         "waitpid failed: %s", strerror(e));
        }
        if (waited_ms >= timeout_ms) {
            (void)kill(pid, SIGKILL);
            (void)waitpid(pid, &status, 0);
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_TIMEDOUT,
                "simulator exceeded %u ms", timeout_ms);
        }
        nanosleep(&pause, NULL);
        waited_ms += 10u;
    }
    if (WIFEXITED(status)) {
        *exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        *term_signal = WTERMSIG(status);
    }
    return AURORA_IOCTL_OK;
}

static int sim_load_image(aurora_shim *s) {
    struct sim_backend *st = sim_of(s);
    int fd = open(st->device_path, O_RDONLY);
    if (fd < 0) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "simulator did not write device image (missing --save support?)");
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        int e = errno;
        close(fd);
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                     "cannot stat device image: %s",
                                     strerror(e));
    }
    if ((uint64_t)sb.st_size != (uint64_t)SIM_MEM_BYTES) {
        close(fd);
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "device image is %lld bytes, expected %zu",
            (long long)sb.st_size, SIM_MEM_BYTES);
    }
    size_t off = 0;
    while (off < SIM_MEM_BYTES) {
        ssize_t n = read(fd, s->mem + off, SIM_MEM_BYTES - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            int e = errno;
            close(fd);
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                         "cannot read device image: %s",
                                         strerror(e));
        }
        if (n == 0) {
            close(fd);
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_PROTO,
                                         "short read of device image");
        }
        off += (size_t)n;
    }
    close(fd);
    size_t hi = SIM_MEM_BYTES;
    while (hi > 0u && s->mem[hi - 1u] == 0u) {
        hi--;
    }
    s->mem_high = (uint64_t)hi;
    return AURORA_IOCTL_OK;
}

/*
 * Execute one script and parse `nreads` RG register results in order.
 * save_image controls --save/device-image reload (only needed when the script
 * can write device memory through CP/CU/A2H).
 */
static int sim_exec_ex(aurora_shim *s, struct sb *script,
                       const uint16_t *reads, size_t nreads, uint32_t *values,
                       bool save_image, bool use_fw, uint32_t expect_op,
                       uint32_t expect_arg, uint32_t *mb_reply,
                       uint32_t *mb_status) {
    if (script->failed || script->buf == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                     "script builder ran out of memory");
    }
    int rc = sim_write_files(s, script->buf);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    struct sim_backend *st = sim_of(s);
    (void)unlink(st->device_path);
    (void)unlink(st->log_path);

    char max_cycles[32];
    snprintf(max_cycles, sizeof(max_cycles), "%s",
             use_fw ? "30000000" : "2000000");
    const char *env_cycles = getenv("AURORA_SIM_MAX_CYCLES");
    if (env_cycles != NULL && env_cycles[0] != '\0') {
        char *end = NULL;
        unsigned long long v = strtoull(env_cycles, &end, 10);
        if (end != env_cycles && *end == '\0' && v > 0u) {
            snprintf(max_cycles, sizeof(max_cycles), "%llu", v);
        }
    }
    char *argv[16];
    int argc = 0;
    argv[argc++] = st->sim_path;
    argv[argc++] = (char *)"--image";
    argv[argc++] = st->image_path;
    argv[argc++] = (char *)"--script";
    argv[argc++] = st->script_path;
    if (save_image) {
        argv[argc++] = (char *)"--save";
        argv[argc++] = st->device_path;
    }
    if (use_fw) {
        if (st->fw_path == NULL || access(st->fw_path, R_OK) != 0) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_NODEV,
                "no readable firmware image (set AURORA_GPU_FW)");
        }
        argv[argc++] = (char *)"--gpu-fw";
        argv[argc++] = st->fw_path;
    }
    argv[argc++] = (char *)"--max-cycles";
    argv[argc++] = max_cycles;
    argv[argc] = NULL;

    int exit_code = -1;
    int term_signal = 0;
    rc = sim_run_process(s, argv, sim_timeout_ms(), &exit_code, &term_signal);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    char *log = sim_read_log(s);
    if (log == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                     "cannot read simulator log");
    }
    if (term_signal != 0) {
        char snippet[512];
        sim_snippet(log, snippet, sizeof(snippet));
        free(log);
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_IO,
                                     "simulator killed by signal %d: %s",
                                     term_signal, snippet);
    }
    if (exit_code != 0) {
        char snippet[512];
        sim_snippet(log, snippet, sizeof(snippet));
        int code = AURORA_IOCTL_ERR_IO;
        if (strstr(log, "unknown command") != NULL ||
            strstr(log, "unknown arg") != NULL) {
            code = AURORA_IOCTL_ERR_PROTO;
        }
        free(log);
        return aurora_shim_set_error(s, code,
                                     "simulator exited %d: %s", exit_code,
                                     snippet);
    }

    /* Parse RG lines. */
    size_t parsed = 0;
    const char *p = log;
    while ((p = strstr(p, "reg[0x")) != NULL) {
        unsigned addr = 0, val = 0;
        if (sscanf(p, "reg[0x%x]=0x%x", &addr, &val) == 2) {
            if (parsed < nreads) {
                if ((uint16_t)addr != reads[parsed]) {
                    int rc2 = aurora_shim_set_error(
                        s, AURORA_IOCTL_ERR_PROTO,
                        "simulator register read mismatch at index %zu: "
                        "0x%x != 0x%x",
                        parsed, addr, reads[parsed]);
                    free(log);
                    return rc2;
                }
                values[parsed] = (uint32_t)val;
            }
            parsed++;
        }
        p += 4;
    }
    if (parsed != nreads) {
        int rc2 = aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "simulator returned %zu register reads, expected %zu",
            parsed, nreads);
        free(log);
        return rc2;
    }
    if (use_fw) {
        const char *mp = strstr(log, "script: mcu op=");
        unsigned op = 0u, arg = 0u, rep = 0u, st = 0u;
        if (mp == NULL ||
            sscanf(mp, "script: mcu op=0x%x arg=0x%x reply=0x%x status=0x%x",
                   &op, &arg, &rep, &st) != 4) {
            int rc2 = aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PROTO,
                "simulator returned no parseable MCU mailbox reply");
            free(log);
            return rc2;
        }
        if (op != expect_op || arg != expect_arg) {
            int rc2 = aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PROTO,
                "simulator mailbox reply mismatch op=0x%x arg=0x%x "
                "(expected 0x%x/0x%x)",
                op, arg, expect_op, expect_arg);
            free(log);
            return rc2;
        }
        if (mb_reply != NULL) *mb_reply = rep;
        if (mb_status != NULL) *mb_status = st;
    }
    const char *cyc = strstr(log, "cycles=");
    if (cyc != NULL) {
        st->last_cycles = strtoull(cyc + 7, NULL, 10);
    }
    free(log);
    st->runs++;
    if (save_image) {
        rc = sim_load_image(s);
    }
    return rc;
}

static int sim_exec(aurora_shim *s, struct sb *script, const uint16_t *reads,
                    size_t nreads, uint32_t *values, bool save_image) {
    return sim_exec_ex(s, script, reads, nreads, values, save_image, false,
                       0u, 0u, NULL, NULL);
}

static int sim_fw_mailbox(aurora_shim *s, uint32_t op, uint32_t arg,
                          uint32_t *reply, uint32_t *fw_status) {
    struct sb sb;
    sb_init(&sb);
    sb_addf(&sb, "E\n");
    sb_addf(&sb, "X 0x02c4 0x2 0x2 5000000\n");
    sb_addf(&sb, "MB 0x%x 0x%x 20000000\n", op, arg);
    int rc = sim_exec_ex(s, &sb, NULL, 0u, NULL, false, true, op, arg, reply,
                         fw_status);
    sb_free(&sb);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Script emitters                                                           */
/* ------------------------------------------------------------------------- */

static void emit_cp_config(struct sb *sb, const struct shim_context *ctx,
                           const struct shim_queue *q, uint32_t tail,
                           uint64_t seq) {
    sb_w(sb, REG_CP_CTX_SEL, ctx->hw_context);
    sb_w(sb, REG_CP_CTX_ENABLE, 0u);
    sb_w(sb, REG_CP_CTX_TAIL, 0u);
    sb_w(sb, REG_CP_CTX_PREEMPT, 0u);
    sb_w(sb, REG_CP_CTX_CLEAR_FAULT, 1u);
    sb_w(sb, REG_CP_CTX_RESET, 1u);
    sb_w(sb, REG_CP_CTX_BASE_LO, (uint32_t)(q->ring_base & 0xffffffffu));
    sb_w(sb, REG_CP_CTX_BASE_HI, (uint32_t)((q->ring_base >> 32) & 0xffu));
    sb_w(sb, REG_CP_CTX_SIZE, q->ring_size);
    sb_w(sb, REG_CP_CTX_TAIL, 0u);
    sb_w(sb, REG_CP_CTX_FENCE_SEQ_LO, (uint32_t)(seq & 0xffffffffu));
    sb_w(sb, REG_CP_CTX_FENCE_SEQ_HI, (uint32_t)(seq >> 32));
    sb_w(sb, REG_CP_CTX_IRQ_MASK, 0xfu);
    sb_w(sb, REG_CP_CTX_PRIORITY, q->priority & 3u);
    sb_w(sb, REG_CP_CTX_WATCHDOG, 0u);
    sb_w(sb, REG_CP_CTX_PT_ENABLE, 0u);
    if (ctx->vm_mapping_count != 0u) {
        uint64_t satp = aurora_shim_make_satp(ctx->pt_root, ctx->asid);
        sb_w(sb, REG_CP_CTX_PT_SATP_LO, (uint32_t)(satp & 0xffffffffu));
        sb_w(sb, REG_CP_CTX_PT_SATP_HI, (uint32_t)(satp >> 32));
        sb_w(sb, REG_CP_CTX_PT_VMID, ctx->vm_vmid & 0xffu);
        sb_w(sb, REG_L2_POLICY_CTL, ctx->vm_cache_policy & 3u);
        sb_w(sb, REG_CP_CTX_PT_ENABLE, 1u);
    } else {
        sb_w(sb, REG_CP_CTX_PT_SATP_LO, 0u);
        sb_w(sb, REG_CP_CTX_PT_SATP_HI, 0u);
        sb_w(sb, REG_CP_CTX_PT_VMID, 0u);
        sb_w(sb, REG_CP_CTX_PT_ENABLE, 0u);
    }
    sb_w(sb, REG_CP_CTX_RING_MODE, 0u);
    sb_w(sb, REG_CP_CTX_ENGINE, q->engine);
    (void)tail;
}

static void emit_a2h_queue_geometry(struct sb *sb, const struct shim_queue *q) {
    sb_w(sb, REG_A2H_Q_SEL, q->doorbell_slot);
    sb_w(sb, REG_A2H_Q_BASE_LO, (uint32_t)(q->ring_base & 0xffffffffu));
    sb_w(sb, REG_A2H_Q_SIZE, q->ring_size);
    sb_w(sb, REG_A2H_Q_OWNER, q->owner & 0xffu);
    uint32_t attr = ((uint32_t)((q->ring_base >> 32) & 0xffu) << 24) |
                    (q->engine & 3u);
    sb_w(sb, REG_A2H_Q_ATTR, attr);
}

static void emit_a2h_arm_to_gen(struct sb *sb, const struct shim_queue *q,
                                uint32_t target_gen) {
    emit_a2h_queue_geometry(sb, q);
    sb_w(sb, REG_A2H_Q_ARM, 1u); /* gen = 1 */
    for (uint32_t g = 2u; g <= target_gen; g++) {
        sb_w(sb, REG_A2H_Q_ARM, 2u); /* disarm */
        sb_w(sb, REG_A2H_Q_ARM, 1u); /* arm -> next generation */
    }
}

static void emit_a2h_msi_and_ctl(struct sb *sb, const aurora_shim *s,
                                 bool enable_doorbell, bool clear_fault) {
    uint32_t ctl = (enable_doorbell ? 1u : 0u);
    if (s->msi.configured) {
        sb_w(sb, REG_A2H_MSI_ADDR_LO,
             (uint32_t)(s->msi.address & 0xffffffffu));
        sb_w(sb, REG_A2H_MSI_ADDR_HI, 0u);
        sb_w(sb, REG_A2H_MSI_DATA, s->msi.data);
        sb_w(sb, REG_A2H_MSI_MASK, s->msi.mask & 3u);
        if (s->msi.enable_msi) {
            ctl |= 2u;
        }
    }
    if (clear_fault) {
        ctl |= 4u;
    }
    sb_w(sb, REG_A2H_CTL, ctl);
}

static void emit_a2h_mv_config(struct sb *sb, const aurora_shim *s,
                               bool clear_fault) {
    const struct shim_msix *m = &s->msix;
    if (!m->configured) {
        return;
    }
    for (uint32_t v = 0; v < AURORA_IOCTL_MAX_MSIX_VECTORS; v++) {
        if (m->address[v] == 0u) {
            continue;
        }
        sb_w(sb, REG_A2H_MV_VEC_SEL, v);
        sb_w(sb, REG_A2H_MV_VEC_ADDR_LO, m->address[v]);
        sb_w(sb, REG_A2H_MV_VEC_ADDR_HI, 0u);
        sb_w(sb, REG_A2H_MV_VEC_DATA, m->data[v]);
    }
    sb_w(sb, REG_A2H_MV_VEC_ENABLE, m->vec_enable_mask & 0xffu);
    sb_w(sb, REG_A2H_MV_VEC_MASK, m->vec_mask & 0xffu);
    sb_w(sb, REG_A2H_MV_SRC_ROUTE, m->src_route & 0x3fffffffu);
    sb_w(sb, REG_A2H_MV_SRC_MASK, m->src_mask & 0x3ffu);
    uint32_t ctl = (m->engine_enable ? 1u : 0u) |
                   (clear_fault ? 2u : 0u);
    sb_w(sb, REG_A2H_MV_CTL, ctl);
}

static void emit_mv_event_reads(struct sb *sb, uint16_t *reads,
                                size_t *nreads, size_t max_reads,
                                size_t *base_out) {
    *base_out = *nreads;
    sb_rg(sb, reads, nreads, max_reads, REG_A2H_MV_FAULTS);
    sb_rg(sb, reads, nreads, max_reads, REG_A2H_MV_VEC_PENDING);
    sb_rg(sb, reads, nreads, max_reads, REG_A2H_MV_DELIVERED_TOTAL);
    sb_rg(sb, reads, nreads, max_reads, REG_A2H_MV_STATUS);
    for (uint32_t v = 0; v < AURORA_IOCTL_MAX_MSIX_VECTORS; v++) {
        sb_w(sb, REG_A2H_MV_VEC_SEL, v);
        sb_rg(sb, reads, nreads, max_reads, REG_A2H_MV_VEC_DELIVERED);
        sb_rg(sb, reads, nreads, max_reads, REG_A2H_MV_VEC_STATE);
    }
}

static void sim_merge_mv_events(aurora_shim *s, const uint32_t *vals,
                                size_t base) {
    struct shim_msix *m = &s->msix;
    m->faults += vals[base + 0u];
    m->vec_pending |= vals[base + 1u] & 0xffu;
    m->delivered_total += vals[base + 2u];
    for (uint32_t v = 0; v < AURORA_IOCTL_MAX_MSIX_VECTORS; v++) {
        m->delivered[v] += vals[base + 4u + 2u * v];
        uint32_t state = vals[base + 5u + 2u * v];
        if ((state & 0x8u) != 0u) {
            m->vec_sent |= 1u << v;
        }
    }
}

static uint32_t a2h_doorbell_word(const struct shim_queue *q, uint32_t gen,
                                  uint32_t owner, uint32_t tail) {
    return ((tail & 0xffffu) << 16) | ((owner & 0xffu) << 8) |
           (((gen & 0xfu) << 4)) | (q->doorbell_slot & 0xfu);
}

/* ------------------------------------------------------------------------- */
/* Backend operations                                                        */
/* ------------------------------------------------------------------------- */

static int sim_query_version(aurora_shim *s, struct aurora_ioctl_version *out) {
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[8];
    uint32_t vals[8];
    size_t nreads = 0;
    sb_rg(&sb, reads, &nreads, 8, REG_MAGIC);
    sb_rg(&sb, reads, &nreads, 8, REG_VERSION);
    sb_rg(&sb, reads, &nreads, 8, REG_CP_CTX_COUNT);
    sb_rg(&sb, reads, &nreads, 8, REG_A2H_CAP);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    if (vals[0] != AURORA_MAGIC_EXPECTED) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_PROTO,
                                     "bad device magic 0x%x", vals[0]);
    }
    if (vals[2] != AURORA_IOCTL_MAX_CONTEXTS) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "CP_CTX_COUNT is %u, expected %u", vals[2],
            AURORA_IOCTL_MAX_CONTEXTS);
    }
    if (vals[3] != AURORA_A2H_CAP_EXPECTED) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "A2H_CAP is 0x%x, expected 0x%x", vals[3],
            AURORA_A2H_CAP_EXPECTED);
    }
    out->device_version = vals[1];
    return AURORA_IOCTL_OK;
}

static int sim_ctx_reset(aurora_shim *s, struct shim_context *ctx) {
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[8];
    uint32_t vals[8];
    size_t nreads = 0;
    sb_w(&sb, REG_CP_CTX_SEL, ctx->hw_context);
    sb_w(&sb, REG_CP_CTX_ENABLE, 0u);
    sb_w(&sb, REG_CP_CTX_TAIL, 0u);
    sb_w(&sb, REG_CP_CTX_CLEAR_FAULT, 1u);
    sb_w(&sb, REG_CP_CTX_RESET, 1u);
    sb_w(&sb, REG_CP_CTX_IRQ_CLEAR, 1u);
    sb_rg(&sb, reads, &nreads, 8, REG_CP_CTX_HEAD);
    sb_rg(&sb, reads, &nreads, 8, REG_CP_CTX_FAULT);
    sb_rg(&sb, reads, &nreads, 8, REG_CP_CTX_STATUS);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    if (vals[0] != 0u || vals[1] != 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_FAULT,
            "CP_CTX reset did not clear head/fault (head=%u fault=0x%x)",
            vals[0], vals[1]);
    }
    return AURORA_IOCTL_OK;
}

static int sim_queue_arm(aurora_shim *s, struct shim_queue *q) {
    struct shim_context *ctx = aurora_shim_live_context(s, q->context_id);
    if (ctx == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                     "queue %u context vanished", q->id);
    }
    bool protected_mode =
        (q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) != 0u;
    if (protected_mode && (q->generation < 1u || q->generation > 15u)) {
        q->generation = 1u;
    }
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[16];
    uint32_t vals[16];
    size_t nreads = 0;
    emit_cp_config(&sb, ctx, q, 0u, 0u);
    if (protected_mode) {
        emit_a2h_arm_to_gen(&sb, q, q->generation);
        sb_w(&sb, REG_A2H_CTL, 1u);
    }
    sb_rg(&sb, reads, &nreads, 16, REG_CP_CTX_SIZE);
    sb_rg(&sb, reads, &nreads, 16, REG_CP_CTX_BASE_LO);
    sb_rg(&sb, reads, &nreads, 16, REG_CP_CTX_FAULT);
    sb_rg(&sb, reads, &nreads, 16, REG_CP_CTX_STATUS);
    if (protected_mode) {
        sb_rg(&sb, reads, &nreads, 16, REG_A2H_Q_STATE);
        sb_rg(&sb, reads, &nreads, 16, REG_A2H_FAULTS);
    }
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    if (vals[0] != q->ring_size ||
        vals[1] != (uint32_t)(q->ring_base & 0xffffffffu) ||
        vals[2] != 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "CP_CTX arm readback mismatch (size=0x%x base=0x%x fault=0x%x)",
            vals[0], vals[1], vals[2]);
    }
    if (protected_mode) {
        uint32_t qstate = vals[4];
        uint32_t faults = vals[5];
        uint32_t gen = (qstate >> 4) & 0xfu;
        if (faults != 0u || (qstate & 1u) == 0u || gen != q->generation) {
            return aurora_shim_set_error(
                s, AURORA_IOCTL_ERR_PROTO,
                "A2H arm readback mismatch (state=0x%x faults=%u)", qstate,
                faults);
        }
        q->doorbell_armed = true;
    }
    return AURORA_IOCTL_OK;
}

static int sim_queue_reset(aurora_shim *s, struct shim_queue *q) {
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[8];
    uint32_t vals[8];
    size_t nreads = 0;
    sb_w(&sb, REG_CP_CTX_SEL, q->hw_context);
    sb_w(&sb, REG_CP_CTX_ENABLE, 0u);
    sb_w(&sb, REG_CP_CTX_TAIL, 0u);
    sb_w(&sb, REG_CP_CTX_CLEAR_FAULT, 1u);
    sb_w(&sb, REG_CP_CTX_RESET, 1u);
    sb_w(&sb, REG_CP_CTX_IRQ_CLEAR, 1u);
    sb_rg(&sb, reads, &nreads, 8, REG_CP_CTX_HEAD);
    sb_rg(&sb, reads, &nreads, 8, REG_CP_CTX_FAULT);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    if (vals[0] != 0u || vals[1] != 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_FAULT,
            "queue reset did not clear head/fault (head=%u fault=0x%x)",
            vals[0], vals[1]);
    }
    return AURORA_IOCTL_OK;
}

static int sim_doorbell_arm(aurora_shim *s, struct shim_queue *q,
                            uint32_t new_generation) {
    if ((q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) == 0u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOSYS,
                                     "queue is not in protected mode");
    }
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[8];
    uint32_t vals[8];
    size_t nreads = 0;
    emit_a2h_arm_to_gen(&sb, q, new_generation);
    emit_a2h_msi_and_ctl(&sb, s,
                         s->msi.enable_doorbell != 0u, false);
    sb_rg(&sb, reads, &nreads, 8, REG_A2H_Q_STATE);
    sb_rg(&sb, reads, &nreads, 8, REG_A2H_FAULTS);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    uint32_t qstate = vals[0];
    uint32_t faults = vals[1];
    uint32_t gen = (qstate >> 4) & 0xfu;
    if (faults != 0u || (qstate & 1u) == 0u || gen != new_generation) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "A2H re-arm mismatch (state=0x%x faults=%u want_gen=%u)", qstate,
            faults, new_generation);
    }
    return AURORA_IOCTL_OK;
}

static void decode_a2h_fault(uint32_t last_fault, uint32_t *code,
                             uint32_t *source) {
    *code = last_fault & 0xffu;
    *source = (last_fault >> 8) & 0xffu;
}

static int sim_queue_submit(aurora_shim *s, struct shim_queue *q,
                            const uint8_t cmd[16], uint32_t new_tail,
                            uint64_t seq, bool fence_requested,
                            uint64_t payload_pa,
                            struct shim_submit_result *out) {
    (void)cmd; /* the command bytes are already in s->mem at the ring offset */
    (void)payload_pa;
    struct shim_context *ctx = aurora_shim_live_context(s, q->context_id);
    if (ctx == NULL) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOENT,
                                     "queue %u context vanished", q->id);
    }
    bool protected_mode =
        (q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) != 0u;
    if (protected_mode && (q->generation < 1u || q->generation > 15u)) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_PROTO,
                                     "invalid doorbell generation %u",
                                     q->generation);
    }
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[64];
    uint32_t vals[64];
    size_t nreads = 0;
    size_t mv_base = 0;
    bool mv_used = false;

    /* The simulator process starts with CP head = 0.  Execute only the new
     * command by staging NOPs in earlier 16-byte ring slots (and restoring
     * the user's ring bytes after the run); this handles ring wrap and avoids
     * replaying already-completed commands.  The ProtectedDoorbell still sees
     * the logical (modulo-ring) producer tail. */
    uint32_t off = (new_tail - 16u) & (q->ring_size - 1u);
    if (off > q->ring_size - 16u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_PROTO,
                                     "staged ring offset %u is invalid", off);
    }
    uint32_t cp_tail = off + 16u;
    uint32_t db_tail = new_tail & (q->ring_size - 1u);
    uint8_t *saved_prefix = NULL;
    if (off > 0u) {
        saved_prefix = malloc(off);
        if (saved_prefix == NULL) {
            return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOMEM,
                                         "cannot stage ring prefix");
        }
        memcpy(saved_prefix, s->mem + q->ring_pa, off);
        memset(s->mem + q->ring_pa, 0, off);
    }

    emit_cp_config(&sb, ctx, q, cp_tail, fence_requested ? seq : 0u);
    if (protected_mode) {
        emit_a2h_arm_to_gen(&sb, q, q->generation);
        emit_a2h_msi_and_ctl(&sb, s, s->msi.enable_doorbell != 0u, false);
        emit_a2h_mv_config(&sb, s, false);
        uint32_t word = a2h_doorbell_word(q, q->generation, q->owner,
                                          db_tail);
        sb_w(&sb, REG_A2H_DB_RING, word);
    }
    sb_w(&sb, REG_CP_CTX_ENABLE, 1u);
    sb_w(&sb, REG_CP_CTX_TAIL, cp_tail);
    sb_wait_ge(&sb, REG_CP_CTX_HEAD, 0xffffffffu, cp_tail,
               AURORA_SIM_WAIT_CYCLES);
    if (fence_requested) {
        sb_wait_ge(&sb, REG_CP_CTX_FENCE_ACK_LO, 0xffffffffu,
                   (uint32_t)(seq & 0xffffffffu), AURORA_SIM_WAIT_CYCLES);
        sb_addf(&sb, "X 0x%x 0xffffffff 0x%x %llu\n", REG_CP_CTX_FENCE_ACK_HI,
                (uint32_t)(seq >> 32),
                (unsigned long long)AURORA_SIM_WAIT_CYCLES);
    }
    if (protected_mode) {
        sb_delay(&sb, 64u);
    }
    sb_rg(&sb, reads, &nreads, 32, REG_CP_CTX_HEAD);
    sb_rg(&sb, reads, &nreads, 32, REG_CP_CTX_FAULT);
    sb_rg(&sb, reads, &nreads, 32, REG_CP_CTX_STATUS);
    sb_rg(&sb, reads, &nreads, 32, REG_CP_CTX_IRQ_STATUS);
    sb_rg(&sb, reads, &nreads, 32, REG_CP_CTX_FENCE_ACK_LO);
    sb_rg(&sb, reads, &nreads, 32, REG_CP_CTX_FENCE_ACK_HI);
    sb_rg(&sb, reads, &nreads, 32, REG_CP_CTX_FAULT_ADDR_LO);
    sb_rg(&sb, reads, &nreads, 32, REG_CP_CTX_FAULT_ADDR_HI);
    if (protected_mode) {
        sb_rg(&sb, reads, &nreads, 32, REG_A2H_Q_STATE);
        sb_rg(&sb, reads, &nreads, 32, REG_A2H_FAULTS);
        sb_rg(&sb, reads, &nreads, 32, REG_A2H_LAST_FAULT);
        sb_rg(&sb, reads, &nreads, 32, REG_A2H_FAULT_ADDR_LO);
        sb_rg(&sb, reads, &nreads, 32, REG_A2H_FAULT_ADDR_HI);
        sb_rg(&sb, reads, &nreads, 32, REG_A2H_FAULT_DATA);
        sb_rg(&sb, reads, &nreads, 32, REG_A2H_DB_ACCEPTED);
        sb_rg(&sb, reads, &nreads, 32, REG_A2H_STATUS);
        sb_rg(&sb, reads, &nreads, 64, REG_A2H_MSI_PENDING);
        sb_rg(&sb, reads, &nreads, 64, REG_A2H_MSI_DELIVERED);
        if (s->msix.configured) {
            emit_mv_event_reads(&sb, reads, &nreads, 64, &mv_base);
            mv_used = true;
        }
    }
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, true);
    sb_free(&sb);
    if (saved_prefix != NULL) {
        memcpy(s->mem + q->ring_pa, saved_prefix, off);
        free(saved_prefix);
    }
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    if (vals[0] != cp_tail) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "CP head readback 0x%x, expected staged tail 0x%x", vals[0],
            cp_tail);
    }
    memset(out, 0, sizeof(*out));
    out->cp_head = new_tail;
    out->cp_fault_code = vals[1] & 0xffu;
    out->cp_status = vals[2];
    out->cp_irq_status = vals[3];
    out->fence_ack = ((uint64_t)vals[5] << 32) | vals[4];
    out->fence_ack_valid = fence_requested;
    out->cp_fault_addr = ((uint64_t)vals[7] << 32) | vals[6];
    if (out->cp_fault_code != 0u) {
        return AURORA_IOCTL_OK;
    }
    if (fence_requested && out->fence_ack < seq) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "CP fence ack %llu is behind submitted sequence %llu",
            (unsigned long long)out->fence_ack, (unsigned long long)seq);
    }
    if (protected_mode) {
        uint32_t qstate = vals[8];
        uint32_t faults = vals[9];
        uint32_t last_fault = vals[10];
        uint32_t faddr = ((uint64_t)vals[12] << 32) | vals[11];
        uint32_t fdata = vals[13];
        uint32_t accepted = vals[14];
        uint32_t status = vals[15];
        uint32_t pending = vals[16];
        uint32_t delivered = vals[17];
        uint32_t code = 0u, source = 0u;
        decode_a2h_fault(last_fault, &code, &source);
        out->doorbell_accepted_delta = accepted;
        out->doorbell_faults_delta = faults;
        out->doorbell_last_fault = code;
        out->doorbell_fault_source = source;
        out->doorbell_fault_addr = faddr;
        out->doorbell_fault_data = fdata;
        out->doorbell_last_reason = (qstate >> 8) & 0xffu;
        out->doorbell_q_state = qstate;
        out->msi_pending_new = pending & 3u;
        out->msi_delivered_delta = delivered;
        out->msi_status = status;
        if (mv_used) {
            sim_merge_mv_events(s, vals, mv_base);
        }
    }
    return AURORA_IOCTL_OK;
}

static int sim_doorbell_ring(aurora_shim *s, struct shim_queue *q,
                             uint32_t generation, uint32_t owner, uint32_t tail,
                             struct shim_doorbell_result *out) {
    if ((q->flags & AURORA_IOCTL_QUEUE_F_PROTECTED_DOORBELL) == 0u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_NOSYS,
                                     "queue is not in protected mode");
    }
    if (q->generation < 1u || q->generation > 15u) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_PROTO,
                                     "queue has invalid armed generation %u",
                                     q->generation);
    }
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[64];
    uint32_t vals[64];
    size_t nreads = 0;
    size_t mv_base = 0;
    bool mv_used = false;
    emit_a2h_arm_to_gen(&sb, q, q->generation);
    emit_a2h_msi_and_ctl(&sb, s, s->msi.enable_doorbell != 0u, false);
    emit_a2h_mv_config(&sb, s, false);
    uint32_t word = a2h_doorbell_word(q, generation, owner, tail);
    sb_w(&sb, REG_A2H_DB_RING, word);
    sb_delay(&sb, 64u);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_Q_STATE);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_FAULTS);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_LAST_FAULT);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_FAULT_ADDR_LO);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_FAULT_ADDR_HI);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_FAULT_DATA);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_DB_ACCEPTED);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_STATUS);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_MSI_PENDING);
    sb_rg(&sb, reads, &nreads, 64, REG_A2H_MSI_DELIVERED);
    if (s->msix.configured) {
        emit_mv_event_reads(&sb, reads, &nreads, 64, &mv_base);
        mv_used = true;
    }
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, true);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    memset(out, 0, sizeof(*out));
    uint32_t qstate = vals[0];
    uint32_t faults = vals[1];
    uint32_t last_fault = vals[2];
    uint32_t code = 0u, source = 0u;
    decode_a2h_fault(last_fault, &code, &source);
    out->accepted = vals[6];
    out->last_reason = (qstate >> 8) & 0xffu;
    out->fault_code = code;
    out->fault_source = source;
    out->fault_addr = ((uint64_t)vals[4] << 32) | vals[3];
    out->fault_data = vals[5];
    out->faults_delta = faults;
    out->q_state = qstate;
    out->msi_pending_new = vals[8] & 3u;
    out->msi_delivered_delta = vals[9];
    out->msi_status = vals[7];
    if (mv_used) {
        sim_merge_mv_events(s, vals, mv_base);
    }
    if (faults == 0u && out->accepted == 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "A2H accepted=0 with no fault evidence (state=0x%x)", qstate);
    }
    return AURORA_IOCTL_OK;
}

static int sim_msi_config(aurora_shim *s, struct shim_msi_result *out) {
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[24];
    uint32_t vals[24];
    size_t nreads = 0;
    sb_w(&sb, REG_A2H_MSI_ADDR_LO,
         (uint32_t)(s->msi.address & 0xffffffffu));
    sb_w(&sb, REG_A2H_MSI_ADDR_HI, 0u);
    sb_w(&sb, REG_A2H_MSI_DATA, s->msi.data);
    sb_w(&sb, REG_A2H_MSI_MASK, s->msi.mask & 3u);
    uint32_t ctl = (s->msi.enable_doorbell ? 1u : 0u) |
                   (s->msi.enable_msi ? 2u : 0u) | 4u; /* bit2 clear fault */
    sb_w(&sb, REG_A2H_CTL, ctl);
    sb_delay(&sb, 8u);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_CAP);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_CTL);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_STATUS);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_FAULTS);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_LAST_FAULT);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_FAULT_ADDR_LO);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_FAULT_ADDR_HI);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_FAULT_DATA);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MSI_ADDR_LO);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MSI_ADDR_HI);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MSI_DATA);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MSI_MASK);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MSI_PENDING);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MSI_DELIVERED);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    memset(out, 0, sizeof(*out));
    if (vals[0] != AURORA_A2H_CAP_EXPECTED) {
        return aurora_shim_set_error(s, AURORA_IOCTL_ERR_PROTO,
                                     "A2H_CAP mismatch 0x%x", vals[0]);
    }
    uint32_t faults = vals[3];
    uint32_t last_fault = vals[4];
    uint32_t code = 0u, source = 0u;
    decode_a2h_fault(last_fault, &code, &source);
    out->faults_delta = faults;
    out->last_fault = code;
    out->fault_source = source;
    out->fault_addr = ((uint64_t)vals[6] << 32) | vals[5];
    out->fault_data = vals[7];
    out->pending_new = vals[12] & 3u;
    out->delivered_delta = vals[13];
    out->status = vals[2];
    if (faults != 0u) {
        return AURORA_IOCTL_OK;
    }
    uint32_t expect_ctl = (s->msi.enable_doorbell ? 1u : 0u) |
                          (s->msi.enable_msi ? 2u : 0u);
    if (vals[1] != expect_ctl ||
        vals[8] != (uint32_t)(s->msi.address & 0xffffffffu) ||
        vals[9] != 0u || vals[10] != s->msi.data ||
        vals[11] != (s->msi.mask & 3u)) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "A2H MSI readback mismatch (ctl=0x%x addr=0x%x data=0x%x "
            "mask=0x%x)",
            vals[1], vals[8], vals[10], vals[11]);
    }
    return AURORA_IOCTL_OK;
}

static int sim_msi_ack(aurora_shim *s, uint32_t mask,
                       struct shim_msi_result *out) {
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[12];
    uint32_t vals[12];
    size_t nreads = 0;
    if (s->msi.configured) {
        sb_w(&sb, REG_A2H_MSI_ADDR_LO,
             (uint32_t)(s->msi.address & 0xffffffffu));
        sb_w(&sb, REG_A2H_MSI_ADDR_HI, 0u);
        sb_w(&sb, REG_A2H_MSI_DATA, s->msi.data);
        sb_w(&sb, REG_A2H_MSI_MASK, s->msi.mask & 3u);
        uint32_t ctl = (s->msi.enable_doorbell ? 1u : 0u) |
                       (s->msi.enable_msi ? 2u : 0u);
        sb_w(&sb, REG_A2H_CTL, ctl);
    }
    sb_w(&sb, REG_A2H_MSI_ACK, mask & 3u);
    sb_delay(&sb, 8u);
    sb_rg(&sb, reads, &nreads, 12, REG_A2H_STATUS);
    sb_rg(&sb, reads, &nreads, 12, REG_A2H_FAULTS);
    sb_rg(&sb, reads, &nreads, 12, REG_A2H_LAST_FAULT);
    sb_rg(&sb, reads, &nreads, 12, REG_A2H_FAULT_ADDR_LO);
    sb_rg(&sb, reads, &nreads, 12, REG_A2H_FAULT_ADDR_HI);
    sb_rg(&sb, reads, &nreads, 12, REG_A2H_FAULT_DATA);
    sb_rg(&sb, reads, &nreads, 12, REG_A2H_MSI_PENDING);
    sb_rg(&sb, reads, &nreads, 12, REG_A2H_MSI_DELIVERED);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    memset(out, 0, sizeof(*out));
    uint32_t code = 0u, source = 0u;
    decode_a2h_fault(vals[2], &code, &source);
    out->status = vals[0];
    out->faults_delta = vals[1];
    out->last_fault = code;
    out->fault_source = source;
    out->fault_addr = ((uint64_t)vals[4] << 32) | vals[3];
    out->fault_data = vals[5];
    out->pending_new = vals[6] & 3u;
    out->delivered_delta = vals[7];
    return AURORA_IOCTL_OK;
}

static int sim_vm_program(aurora_shim *s, struct shim_context *ctx) {
    bool enabled = ctx->vm_mapping_count != 0u;
    uint64_t satp = aurora_shim_make_satp(ctx->pt_root, ctx->asid);
    uint32_t satp_lo = (uint32_t)(satp & 0xffffffffu);
    uint32_t satp_hi = (uint32_t)(satp >> 32);
    uint32_t vmid = ctx->vm_vmid & 0xffu;
    uint32_t policy = enabled ? (ctx->vm_cache_policy & 3u) : 0u;
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[4];
    uint32_t vals[4];
    size_t nreads = 0;
    sb_w(&sb, REG_CP_CTX_SEL, ctx->hw_context);
    sb_w(&sb, REG_CP_CTX_PT_ENABLE, 0u);
    sb_w(&sb, REG_CP_CTX_PT_SATP_LO, satp_lo);
    sb_w(&sb, REG_CP_CTX_PT_SATP_HI, satp_hi);
    sb_w(&sb, REG_CP_CTX_PT_VMID, vmid);
    sb_w(&sb, REG_L2_POLICY_CTL, policy);
    if (enabled) {
        sb_w(&sb, REG_CP_CTX_PT_ENABLE, 1u);
        sb_w(&sb, REG_CP_VM_FLUSH, 1u);
    }
    sb_delay(&sb, 8u);
    /* CP_CTX_PT_* readback is shadowed by the existing L2_EXT window at the
     * same offsets in the default top-level host mux, so the transport
     * proves the write path behaviorally through translated execution. The
     * L2 policy status and CP-VM flush counters have distinct read offsets. */
    sb_rg(&sb, reads, &nreads, 4, REG_L2_POLICY_STATUS);
    sb_rg(&sb, reads, &nreads, 4, REG_CP_VM_FLUSH_ALL_COUNT);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    if ((vals[0] & 0x4u) != 0u || (vals[0] & 3u) != policy) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "L2_POLICY_STATUS readback 0x%x, expected policy %u with no "
            "fault",
            vals[0], policy);
    }
    if (enabled && vals[1] == 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "CP_VM_FLUSH did not increment CP_VM_FLUSH_ALL_COUNT");
    }
    return AURORA_IOCTL_OK;
}

static int sim_msix_config(aurora_shim *s, uint32_t vector,
                           bool clear_fault,
                           struct shim_msix_result *out) {
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[24];
    uint32_t vals[24];
    size_t nreads = 0;
    emit_a2h_mv_config(&sb, s, clear_fault);
    sb_w(&sb, REG_A2H_MV_VEC_SEL, vector);
    sb_delay(&sb, 16u);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_CAP);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_CTL);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_STATUS);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_FAULTS);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_LAST_FAULT);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_FAULT_ADDR_LO);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_FAULT_ADDR_HI);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_FAULT_DATA);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_ENABLE);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_MASK);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_PENDING);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_SRC_ROUTE);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_SRC_MASK);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_DELIVERED_TOTAL);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_SEL);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_ADDR_LO);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_ADDR_HI);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_DATA);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_DELIVERED);
    sb_rg(&sb, reads, &nreads, 24, REG_A2H_MV_VEC_STATE);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    memset(out, 0, sizeof(*out));
    if (vals[0] != AURORA_A2H_MV_CAP_EXPECTED) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "A2H_MV_CAP mismatch 0x%x (expected 0x%x)", vals[0],
            AURORA_A2H_MV_CAP_EXPECTED);
    }
    out->address = vals[15];
    out->data = vals[17];
    out->vec_enable_mask = vals[8] & 0xffu;
    out->vec_mask = vals[9] & 0xffu;
    out->src_route = vals[11] & 0x3fffffffu;
    out->src_mask = vals[12] & 0x3ffu;
    out->delivered_vec = vals[18];
    if (vals[3] != 0u) {
        out->faults_delta = vals[3];
        out->last_fault = vals[4];
        out->fault_addr_lo = vals[5];
        out->fault_addr_hi = vals[6];
        out->fault_data = vals[7];
        return AURORA_IOCTL_OK;
    }
    if (vals[1] != (s->msix.engine_enable ? 1u : 0u) ||
        vals[8] != (s->msix.vec_enable_mask & 0xffu) ||
        vals[9] != (s->msix.vec_mask & 0xffu) ||
        vals[11] != (s->msix.src_route & 0x3fffffffu) ||
        vals[12] != (s->msix.src_mask & 0x3ffu)) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "A2H_MV readback mismatch (ctl=0x%x en=0x%x mask=0x%x route=0x%x "
            "srcmask=0x%x)",
            vals[1], vals[8], vals[9], vals[11], vals[12]);
    }
    if (vals[15] != (s->msix.address[vector] & 0xffffffffu) ||
        vals[16] != 0u || vals[17] != s->msix.data[vector]) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "A2H_MV vector %u readback mismatch addr=0x%x/0x%x data=0x%x",
            vector, vals[15], vals[16], vals[17]);
    }
    if (((s->msix.vec_enable_mask >> vector) & 1u) != 0u &&
        (vals[19] & 1u) == 0u) {
        return aurora_shim_set_error(
            s, AURORA_IOCTL_ERR_PROTO,
            "A2H_MV enabled vector %u state=0x%x", vector, vals[19]);
    }
    out->status = vals[2];
    out->pending = vals[10] & 0xffu;
    out->delivered_total = vals[13];
    return AURORA_IOCTL_OK;
}

static int sim_msix_ack(aurora_shim *s, uint32_t vector, uint32_t ack_mask,
                        struct shim_msix_result *out) {
    struct sb sb;
    sb_init(&sb);
    uint16_t reads[16];
    uint32_t vals[16];
    size_t nreads = 0;
    emit_a2h_mv_config(&sb, s, false);
    sb_w(&sb, REG_A2H_MV_VEC_SEL, vector);
    sb_w(&sb, REG_A2H_MV_VEC_ACK, ack_mask & 0xffu);
    sb_delay(&sb, 16u);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_STATUS);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_FAULTS);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_LAST_FAULT);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_FAULT_ADDR_LO);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_FAULT_ADDR_HI);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_FAULT_DATA);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_VEC_PENDING);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_DELIVERED_TOTAL);
    sb_rg(&sb, reads, &nreads, 16, REG_A2H_MV_VEC_DELIVERED);
    sb_addf(&sb, "E\n");
    int rc = sim_exec(s, &sb, reads, nreads, vals, false);
    sb_free(&sb);
    if (rc != AURORA_IOCTL_OK) {
        return rc;
    }
    memset(out, 0, sizeof(*out));
    if (vals[1] != 0u) {
        out->faults_delta = vals[1];
        out->last_fault = vals[2];
        out->fault_addr_lo = vals[3];
        out->fault_addr_hi = vals[4];
        out->fault_data = vals[5];
        return AURORA_IOCTL_OK;
    }
    out->status = vals[0];
    out->pending = vals[6] & 0xffu;
    out->delivered_total = vals[7];
    out->delivered_vec = vals[8];
    return AURORA_IOCTL_OK;
}

static int sim_msix_query(aurora_shim *s, uint32_t vector,
                          struct shim_msix_result *out) {
    return sim_msix_config(s, vector, false, out);
}

static const struct shim_backend_ops sim_ops = {
    .name = "verilator-sim",
    .query_version = sim_query_version,
    .ctx_reset = sim_ctx_reset,
    .queue_arm = sim_queue_arm,
    .queue_reset = sim_queue_reset,
    .doorbell_arm = sim_doorbell_arm,
    .queue_submit = sim_queue_submit,
    .doorbell_ring = sim_doorbell_ring,
    .msi_config = sim_msi_config,
    .msi_ack = sim_msi_ack,
    .vm_program = sim_vm_program,
    .msix_config = sim_msix_config,
    .msix_ack = sim_msix_ack,
    .msix_query = sim_msix_query,
    .fw_mailbox = sim_fw_mailbox,
};

const struct shim_backend_ops *aurora_shim_backend_sim(void) {
    return &sim_ops;
}
