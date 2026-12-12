/*
 * MockBackend: a pure C, in-memory implementation of the Aurora device used by
 * unit tests when the Verilator simulator is not available.
 *
 * It implements the same flat 256 MiB memory model and the same script
 * grammar as the simulator backend.  It does not execute AISA code: L/LF/R
 * complete immediately with STATUS.done set, so tests can exercise the API,
 * script generation, bounds checking and state sharing without a simulator.
 */
#define _POSIX_C_SOURCE 200809L

#include "aurora_internal.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* MMIO register offsets (docs/04-driver-api.md, hw/.../Host.scala). */
#define MOCK_REG_STATUS 0x0008u
#define MOCK_REG_CONTROL 0x000Cu
#define MOCK_REG_GRID 0x0018u
#define MOCK_REG_BLOCK 0x001Cu
#define MOCK_REG_FENCE_SEQ 0x0024u
#define MOCK_REG_FENCE_ACK 0x0028u
#define MOCK_REG_IRQ_STATUS 0x002Cu

struct mock_state {
    uint32_t regs[AURORA_MMIO_BYTES / 4u];
    unsigned launches;
    unsigned rasters;
    unsigned pokes;
    unsigned ctx_submits;
    unsigned ctx_nops;
    unsigned ctx_fences;
};

static struct mock_state *state_of(aurora_device *dev) {
    return (struct mock_state *)dev->backend_data;
}

static int mock_open(aurora_device *dev, const char *sim_path, const char *workdir) {
    (void)sim_path;
    (void)workdir;
    struct mock_state *st = calloc(1, sizeof(*st));
    if (st == NULL) {
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate mock backend state");
    }
    dev->backend_data = st;
    return AURORA_OK;
}

static void mock_close(aurora_device *dev) {
    free(dev->backend_data);
    dev->backend_data = NULL;
}

static uint32_t mock_reg(const struct mock_state *st, uint32_t addr) {
    return st->regs[(addr & 0xFFFFu) / 4u];
}

static void mock_set_reg(struct mock_state *st, uint32_t addr, uint32_t value) {
    st->regs[(addr & 0xFFFFu) / 4u] = value;
}

static void mock_complete(struct mock_state *st) {
    mock_set_reg(st, MOCK_REG_STATUS, 0x2u); /* done */
    mock_set_reg(st, MOCK_REG_IRQ_STATUS, 0x2u);
    mock_set_reg(st, MOCK_REG_FENCE_ACK, mock_reg(st, MOCK_REG_FENCE_SEQ));
    mock_set_reg(st, MOCK_REG_CONTROL, mock_reg(st, MOCK_REG_CONTROL) & ~1u);
}

static int write_file(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return aurora_set_error(AURORA_ERR_IO, "cannot open '%s': %s", path,
                                strerror(errno));
    }
    if (len != 0u && fwrite(data, 1, len, f) != len) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_IO, "short write to '%s'", path);
    }
    if (fclose(f) != 0) {
        return aurora_set_error(AURORA_ERR_IO, "cannot close '%s': %s", path,
                                strerror(errno));
    }
    return AURORA_OK;
}

/* Strip CR, comments and surrounding whitespace in place. */
static char *clean_line(char *line) {
    size_t len = strlen(line);
    while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n')) {
        line[--len] = '\0';
    }
    for (size_t i = 0; i < len; i++) {
        if (line[i] == '#' &&
            (i == 0u || line[i - 1] == ' ' || line[i - 1] == '\t')) {
            line[i] = '\0';
            break;
        }
    }
    char *s = line;
    while (*s == ' ' || *s == '\t') {
        s++;
    }
    len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) {
        s[--len] = '\0';
    }
    return s;
}

static int mock_run_script(aurora_device *dev, const char *script) {
    struct mock_state *st = state_of(dev);
    if (st == NULL) {
        return aurora_set_error(AURORA_ERR_NODEV, "mock backend state missing");
    }
    char *copy = NULL;
    size_t n = strlen(script) + 1u;
    copy = malloc(n);
    if (copy == NULL) {
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate script copy");
    }
    memcpy(copy, script, n);

    int result = AURORA_OK;
    char *cursor = copy;
    unsigned line_no = 0;
    while (*cursor != '\0') {
        line_no++;
        char *nl = strchr(cursor, '\n');
        char *line = cursor;
        if (nl != NULL) {
            *nl = '\0';
            cursor = nl + 1;
        } else {
            cursor += strlen(cursor);
        }
        char *s = clean_line(line);
        if (*s == '\0') {
            continue;
        }
        char *tok[7] = {NULL};
        int ntok = 0;
        char *save = NULL;
        for (char *t = strtok_r(s, " \t", &save); t != NULL;
             t = strtok_r(NULL, " \t", &save)) {
            if (ntok == 7) {
                result = aurora_set_error(AURORA_ERR_INVAL,
                                          "line %u: too many fields", line_no);
                goto done;
            }
            tok[ntok++] = t;
        }
        if (ntok == 0) {
            continue;
        }
        const char *cmd = tok[0];
        if (strcmp(cmd, "W") == 0 && ntok == 3) {
            uint32_t addr = (uint32_t)strtoul(tok[1], NULL, 0);
            uint32_t data = (uint32_t)strtoul(tok[2], NULL, 0);
            mock_set_reg(st, addr, data);
            if (addr == MOCK_REG_CONTROL && (data & 1u) != 0u) {
                mock_complete(st);
            }
        } else if (strcmp(cmd, "S") == 0 && ntok == 3) {
            uint64_t addr = strtoull(tok[1], NULL, 0);
            uint32_t data = (uint32_t)strtoul(tok[2], NULL, 0);
            aurora_write_u32_le(dev->mem + addr, data);
            aurora_note_state_write(dev, addr + 4u);
            st->pokes++;
        } else if (strcmp(cmd, "L") == 0 && ntok == 6) {
            mock_set_reg(st, MOCK_REG_GRID, (uint32_t)strtoul(tok[2], NULL, 0));
            mock_set_reg(st, MOCK_REG_BLOCK, (uint32_t)strtoul(tok[3], NULL, 0));
            mock_complete(st);
            st->launches++;
        } else if (strcmp(cmd, "LF") == 0 && ntok == 6) {
            uint32_t count_addr = (uint32_t)strtoul(tok[5], NULL, 0);
            uint32_t count = mock_reg(st, count_addr);
            uint32_t grid = (count + 31u) / 32u;
            mock_set_reg(st, MOCK_REG_GRID, grid);
            mock_set_reg(st, MOCK_REG_BLOCK, (uint32_t)strtoul(tok[2], NULL, 0));
            mock_complete(st);
            st->launches++;
        } else if (strcmp(cmd, "R") == 0 && ntok == 7) {
            uint64_t count_addr = strtoull(tok[4], NULL, 0);
            aurora_write_u32_le(dev->mem + count_addr, 0u);
            aurora_note_state_write(dev, count_addr + 4u);
            mock_complete(st);
            st->rasters++;
        } else if (strcmp(cmd, "D") == 0 && ntok == 4) {
            uint64_t addr = strtoull(tok[1], NULL, 0);
            uint64_t size = strtoull(tok[2], NULL, 0);
            result = write_file(tok[3], dev->mem + addr, (size_t)size);
            if (result != AURORA_OK) {
                goto done;
            }
        } else if (strcmp(cmd, "P") == 0 && ntok == 5) {
            uint64_t addr = strtoull(tok[1], NULL, 0);
            uint32_t width = (uint32_t)strtoul(tok[2], NULL, 0);
            uint32_t height = (uint32_t)strtoul(tok[3], NULL, 0);
            FILE *f = fopen(tok[4], "wb");
            if (f == NULL) {
                result = aurora_set_error(AURORA_ERR_IO, "cannot open '%s': %s",
                                          tok[4], strerror(errno));
                goto done;
            }
            fprintf(f, "P6\n%u %u\n255\n", width, height);
            for (uint32_t y = 0; y < height && result == AURORA_OK; y++) {
                for (uint32_t x = 0; x < width; x++) {
                    const uint8_t *p = dev->mem + addr + 4ull * (y * (uint64_t)width + x);
                    uint8_t rgb[3] = {p[2], p[1], p[0]}; /* BGRA8 -> RGB */
                    if (fwrite(rgb, 1, 3, f) != 3) {
                        result = aurora_set_error(AURORA_ERR_IO,
                                                  "short write to '%s'", tok[4]);
                        break;
                    }
                }
            }
            if (fclose(f) != 0 && result == AURORA_OK) {
                result = aurora_set_error(AURORA_ERR_IO, "cannot close '%s'",
                                          tok[4]);
            }
            if (result != AURORA_OK) {
                goto done;
            }
        } else if (strcmp(cmd, "C") == 0 && ntok == 2) {
            /* Idle: nothing to do in the mock. */
        } else if (strcmp(cmd, "G") == 0 && ntok == 1) {
            fprintf(stderr,
                    "[aurora-mock] launches=%u rasters=%u pokes=%u fence=%u "
                    "ctx-submits=%u\n",
                    st->launches, st->rasters, st->pokes,
                    mock_reg(st, MOCK_REG_FENCE_SEQ), st->ctx_submits);
        } else {
            result = aurora_set_error(AURORA_ERR_INVAL,
                                      "line %u: unknown or malformed command '%s'",
                                      line_no, cmd);
            goto done;
        }
    }
done:
    free(copy);
    return result;
}

/*
 * Doorbell for the G7.5 context/queue ABI.  The mock retires the work
 * synchronously and publishes a 16-byte AuroraCmd header in the queue's ring
 * BO so the ring head/tail bookkeeping is exercised exactly as a real backend
 * would: the host writes the header, then advances the tail (doorbell) and the
 * synchronous model retires it immediately (head == tail).
 */
static int mock_queue_submit(struct aurora_queue *q,
                             const aurora_queue_work *work) {
    struct mock_state *st = state_of(q->ctx->dev);
    if (st == NULL || q->ring == NULL) {
        return aurora_set_error(AURORA_ERR_NODEV, "mock backend state missing");
    }
    if (q->ring_tail > q->ring_size || q->ring_size - q->ring_tail < 16u) {
        return aurora_set_error(AURORA_ERR_PROTO,
                                "mock ring tail %u is outside ring size %u",
                                q->ring_tail, q->ring_size);
    }
    uint8_t *p = q->ctx->dev->mem + q->ring->addr + q->ring_tail;
    aurora_write_u32_le(p, work->opcode);
    p[4] = (uint8_t)(work->flags & 0xffu);
    p[5] = (uint8_t)((work->flags >> 8) & 0xffu);
    p[6] = 0u; /* descriptor size: the mock validates only the header */
    p[7] = 0u;
    aurora_write_u32_le(p + 8, (uint32_t)(work->payload & 0xffffffffu));
    aurora_write_u32_le(p + 12, (uint32_t)(work->payload >> 32));
    q->ring_tail = (q->ring_tail + 16u) % q->ring_size;
    q->ring_head = q->ring_tail;
    st->ctx_submits++;
    if (work->opcode == AURORA_WORK_NOP) {
        st->ctx_nops++;
    } else if (work->opcode == AURORA_WORK_FENCE) {
        st->ctx_fences++;
    }
    return AURORA_OK;
}

static const struct aurora_backend_ops mock_ops = {
    .name = "mock",
    .open = mock_open,
    .close = mock_close,
    .run_script = mock_run_script,
    .map_device_only = true,
    .supports_contexts = true,
    .queue_submit = mock_queue_submit,
};

const struct aurora_backend_ops *aurora_backend_mock(void) {
    return &mock_ops;
}
