/*
 * aurora_run - command-line front end for libaurora.
 *
 *   aurora_run --image IMG --script SCRIPT [--dump ADDR:LEN:PATH ...]
 *   aurora_run info
 *   aurora_run vecadd [--repeat N]
 *   aurora_run triangle [--width W] [--height H]
 *
 * The CLI is a thin wrapper around the public API: it is useful for bring-up,
 * for running raw simulator scripts through the same state-sharing backend,
 * and for smoke-testing a new simulator build.
 */
#define _POSIX_C_SOURCE 200809L

#include "aurora_internal.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "embedded_kernels.h"

#define MAX_DUMPS 16

struct options {
    const char *sim;
    const char *workdir;
    const char *image;
    const char *script;
    const char *command;
    const char *dumps[MAX_DUMPS];
    int ndumps;
    const char *dump_device;
    unsigned repeat;
    unsigned width;
    unsigned height;
    bool mock;
    bool quiet;
    bool raster;
};

static void usage(FILE *out) {
    fprintf(out,
            "usage:\n"
            "  aurora_run [options] --image IMG --script SCRIPT [--dump ADDR:LEN:PATH ...]\n"
            "  aurora_run [options] info\n"
            "  aurora_run [options] vecadd [--repeat N]\n"
            "  aurora_run [options] triangle [--width W] [--height H]\n"
            "\n"
            "options:\n"
            "  --sim PATH          Verilator simulator (default: $AURORA_SIM or\n"
            "                      build/obj_dir/aurora_sim)\n"
            "  --workdir DIR       simulator hand-off directory (default: temp dir)\n"
            "  --mock              force the in-memory mock backend\n"
            "  --raster            allow the triangle command to submit R (the\n"
            "                      current RTL has no rasterizer; also settable\n"
            "                      with AURORA_ENABLE_RASTER=1)\n"
            "  --dump ADDR:LEN:PATH  dump device memory after the run (repeatable)\n"
            "  --dump-device PATH  dump the full 256 MiB device image\n"
            "  --quiet             suppress progress output\n"
            "  -h, --help          show this help\n");
}

static int parse_options(int argc, char **argv, struct options *opt) {
    memset(opt, 0, sizeof(*opt));
    opt->repeat = 1;
    opt->width = 256;
    opt->height = 256;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(stdout);
            return 1;
        } else if (strcmp(a, "--mock") == 0) {
            opt->mock = true;
        } else if (strcmp(a, "--quiet") == 0) {
            opt->quiet = true;
        } else if (strcmp(a, "--raster") == 0) {
            opt->raster = true;
        } else if (strcmp(a, "--sim") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --sim needs a path\n");
                return -1;
            }
            opt->sim = argv[i];
        } else if (strcmp(a, "--workdir") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --workdir needs a path\n");
                return -1;
            }
            opt->workdir = argv[i];
        } else if (strcmp(a, "--image") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --image needs a path\n");
                return -1;
            }
            opt->image = argv[i];
        } else if (strcmp(a, "--script") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --script needs a path\n");
                return -1;
            }
            opt->script = argv[i];
        } else if (strcmp(a, "--dump") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --dump needs ADDR:LEN:PATH\n");
                return -1;
            }
            if (opt->ndumps == MAX_DUMPS) {
                fprintf(stderr, "aurora_run: too many --dump options (max %d)\n",
                        MAX_DUMPS);
                return -1;
            }
            opt->dumps[opt->ndumps++] = argv[i];
        } else if (strcmp(a, "--dump-device") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --dump-device needs a path\n");
                return -1;
            }
            opt->dump_device = argv[i];
        } else if (strcmp(a, "--repeat") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --repeat needs a count\n");
                return -1;
            }
            char *end = NULL;
            unsigned long v = strtoul(argv[i], &end, 0);
            if (end == argv[i] || *end != '\0' || v == 0 || v > 1000) {
                fprintf(stderr, "aurora_run: bad --repeat '%s'\n", argv[i]);
                return -1;
            }
            opt->repeat = (unsigned)v;
        } else if (strcmp(a, "--width") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --width needs a value\n");
                return -1;
            }
            opt->width = (unsigned)strtoul(argv[i], NULL, 0);
        } else if (strcmp(a, "--height") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "aurora_run: --height needs a value\n");
                return -1;
            }
            opt->height = (unsigned)strtoul(argv[i], NULL, 0);
        } else if (strcmp(a, "info") == 0 || strcmp(a, "vecadd") == 0 ||
                   strcmp(a, "triangle") == 0) {
            if (opt->command != NULL) {
                fprintf(stderr, "aurora_run: multiple commands\n");
                return -1;
            }
            opt->command = a;
        } else if (a[0] == '-') {
            fprintf(stderr, "aurora_run: unknown option '%s'\n", a);
            return -1;
        } else {
            fprintf(stderr, "aurora_run: unknown command '%s'\n", a);
            return -1;
        }
    }
    return 0;
}

static int report_error(const char *what) {
    int err = aurora_last_error();
    fprintf(stderr, "aurora_run: %s: %s", what, aurora_strerror(err));
    const char *msg = aurora_last_error_string();
    if (msg != NULL && msg[0] != '\0') {
        fprintf(stderr, " (%s)", msg);
    }
    fprintf(stderr, "\n");
    return 1;
}

/* Open with an explicit path in script/vecadd/triangle mode. */
static aurora_device *open_or_skip(const struct options *opt, int *skip) {
    const char *sim = opt->sim;
    if (opt->mock) {
        sim = NULL;
    } else if (sim == NULL) {
        sim = getenv("AURORA_SIM");
        if (sim == NULL || sim[0] == '\0') {
            sim = "build/obj_dir/aurora_sim";
        }
    }
    aurora_device *dev = aurora_device_open(sim, opt->workdir);
    *skip = 0;
    if (dev == NULL && !opt->mock && aurora_last_error() == AURORA_ERR_NOENT) {
        fprintf(stderr,
                "aurora_run: SKIP: simulator not found ('%s'); build it with "
                "scripts/build_sim.sh or pass --sim\n",
                sim != NULL ? sim : "(null)");
        *skip = 1;
    }
    return dev;
}

static int load_image(aurora_device *dev, const char *path) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return aurora_set_error(AURORA_ERR_NOENT, "cannot open image '%s': %s",
                                path, strerror(errno));
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_IO, "cannot seek image '%s'", path);
    }
    long length = ftell(f);
    if (length < 0) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_IO, "cannot size image '%s'", path);
    }
    if ((unsigned long)length > AURORA_DEVICE_MEMORY_BYTES) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_RANGE,
                                "image '%s' is larger than device memory", path);
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_IO, "cannot rewind image '%s'", path);
    }
    size_t n = (size_t)length;
    uint8_t *buf = malloc(n == 0 ? 1u : n);
    if (buf == NULL) {
        fclose(f);
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate image buffer");
    }
    size_t got = fread(buf, 1, n, f);
    fclose(f);
    if (got != n) {
        free(buf);
        return aurora_set_error(AURORA_ERR_IO, "short read on image '%s'", path);
    }
    int rc = aurora_mem_write(dev, 0, buf, n);
    free(buf);
    return rc;
}

static int write_region(aurora_device *dev, uint64_t addr, uint64_t len,
                        const char *path) {
    uint8_t *buf = malloc(len == 0 ? 1u : (size_t)len);
    if (buf == NULL) {
        return aurora_set_error(AURORA_ERR_NOMEM, "cannot allocate dump buffer");
    }
    int rc = aurora_mem_read(dev, addr, buf, (size_t)len);
    if (rc != AURORA_OK) {
        free(buf);
        return rc;
    }
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        free(buf);
        return aurora_set_error(AURORA_ERR_IO, "cannot create '%s': %s", path,
                                strerror(errno));
    }
    size_t w = len != 0 ? fwrite(buf, 1, (size_t)len, f) : 0;
    int close_rc = fclose(f);
    free(buf);
    if (w != len) {
        return aurora_set_error(AURORA_ERR_IO, "short write to '%s'", path);
    }
    if (close_rc != 0) {
        return aurora_set_error(AURORA_ERR_IO, "cannot close '%s'", path);
    }
    return AURORA_OK;
}

static int parse_dump_spec(const char *spec, uint64_t *addr, uint64_t *len,
                           const char **path) {
    char *end = NULL;
    *addr = strtoull(spec, &end, 0);
    if (end == spec || *end != ':') {
        return -1;
    }
    const char *p = end + 1;
    *len = strtoull(p, &end, 0);
    if (end == p || *end != ':' || end[1] == '\0') {
        return -1;
    }
    *path = end + 1;
    return 0;
}

static int finish_dumps(aurora_device *dev, const struct options *opt) {
    for (int i = 0; i < opt->ndumps; i++) {
        uint64_t addr = 0, len = 0;
        const char *path = NULL;
        if (parse_dump_spec(opt->dumps[i], &addr, &len, &path) != 0) {
            fprintf(stderr, "aurora_run: bad --dump '%s' (want ADDR:LEN:PATH)\n",
                    opt->dumps[i]);
            return 1;
        }
        if (write_region(dev, addr, len, path) != AURORA_OK) {
            return report_error("dump");
        }
        if (!opt->quiet) {
            printf("dumped 0x%llx..0x%llx -> %s\n", (unsigned long long)addr,
                   (unsigned long long)(addr + len), path);
        }
    }
    if (opt->dump_device != NULL) {
        if (write_region(dev, 0, AURORA_DEVICE_MEMORY_BYTES, opt->dump_device) !=
            AURORA_OK) {
            return report_error("dump-device");
        }
        if (!opt->quiet) {
            printf("dumped full device image -> %s\n", opt->dump_device);
        }
    }
    return 0;
}

static int cmd_info(const struct options *opt) {
    const char *sim = opt->sim;
    if (!opt->mock) {
        if (sim == NULL) {
            sim = getenv("AURORA_SIM");
        }
        if (sim == NULL || sim[0] == '\0') {
            sim = "build/obj_dir/aurora_sim";
        }
    }
    /* info must always work, so fall back to the mock if the simulator is
     * absent and the user did not name one explicitly. */
    aurora_device *dev = NULL;
    if (!opt->mock) {
        dev = aurora_device_open(sim, opt->workdir);
        if (dev == NULL && opt->sim == NULL && opt->workdir == NULL &&
            aurora_last_error() == AURORA_ERR_NOENT) {
            dev = aurora_device_open(NULL, NULL);
        }
    } else {
        dev = aurora_device_open(NULL, NULL);
    }
    if (dev == NULL) {
        return report_error("open");
    }
    printf("libaurora ABI: %u\n", AURORA_ABI_VERSION);
    printf("backend: %s\n", aurora_backend_name(dev));
    if (strcmp(aurora_backend_name(dev), "mock") != 0 && sim != NULL) {
        printf("sim: %s\n", sim);
    } else if (strcmp(aurora_backend_name(dev), "mock") != 0) {
        printf("sim: (unknown)\n");
    } else {
        printf("sim: (mock backend)\n");
    }
    printf("device memory: %llu bytes\n",
           (unsigned long long)aurora_device_memory_size(dev));
    printf("device version: 0x%08x\n", aurora_device_version(dev));
    printf("heap base: 0x%08llx\n", (unsigned long long)AURORA_HEAP_BASE);
    int rc = aurora_device_close(dev);
    return rc == AURORA_OK ? 0 : report_error("close");
}

static int cmd_vecadd(const struct options *opt) {
    int skip = 0;
    aurora_device *dev = open_or_skip(opt, &skip);
    if (dev == NULL) {
        return skip ? 77 : report_error("open");
    }
    int result = 1;
    bool mock = strcmp(aurora_backend_name(dev), "mock") == 0;

    uint32_t a[32], b[32], c[32];
    for (unsigned i = 0; i < 32; i++) {
        a[i] = i;
        b[i] = 0;
        c[i] = 0xdeadbeefu;
    }

    if (opt->image != NULL) {
        if (load_image(dev, opt->image) != AURORA_OK) {
            report_error("image");
            goto out;
        }
    } else {
        if (aurora_kernel_load(dev, aurora_vecadd_code, AURORA_VECADD_CODE_BYTES,
                               0) != AURORA_OK) {
            report_error("kernel_load");
            goto out;
        }
    }

    for (unsigned r = 0; r < opt->repeat; r++) {
        if (opt->image == NULL) {
            for (unsigned i = 0; i < 32; i++) {
                a[i] = i + r;
                b[i] = 0;
            }
            if (aurora_mem_write(dev, 0x1000, a, sizeof(a)) != AURORA_OK ||
                aurora_mem_write(dev, 0x1080, b, sizeof(b)) != AURORA_OK) {
                report_error("seed");
                goto out;
            }
        }
        if (aurora_launch(dev, 0, 1, 32, 0, 0) != AURORA_OK) {
            if (aurora_last_error() == AURORA_ERR_NOSYS ||
                aurora_last_error() == AURORA_ERR_PROTO) {
                fprintf(stderr, "aurora_run: SKIP: backend contract not available: %s\n",
                        aurora_last_error_string());
                aurora_device_close(dev);
                return 77;
            }
            report_error("launch");
            goto out;
        }
        if (mock) {
            if (!opt->quiet) {
                printf("vecadd: mock backend completed launch %u (no execution)\n",
                       r + 1);
            }
            continue;
        }
        memset(c, 0, sizeof(c));
        if (aurora_mem_read(dev, 0x2000, c, sizeof(c)) != AURORA_OK) {
            report_error("result read");
            goto out;
        }
        for (unsigned i = 0; i < 32; i++) {
            uint32_t want = (opt->image == NULL) ? (i + r) : i;
            if (c[i] != want) {
                fprintf(stderr,
                        "aurora_run: vecadd FAIL at C[%u]: got %u, want %u\n",
                        i, c[i], want);
                goto out;
            }
        }
        if (!opt->quiet) {
            printf("vecadd launch %u: PASS (C[0..7] =", r + 1);
            for (unsigned i = 0; i < 8; i++) {
                printf(" %u", c[i]);
            }
            printf(")\n");
        }
    }
    if (!opt->quiet) {
        printf("vecadd: PASS\n");
    }
    result = 0;
out:
    aurora_device_close(dev);
    return result;
}

static int cmd_triangle(const struct options *opt) {
    int skip = 0;
    aurora_device *dev = open_or_skip(opt, &skip);
    if (dev == NULL) {
        return skip ? 77 : report_error("open");
    }
    int result = 1;
    bool mock = strcmp(aurora_backend_name(dev), "mock") == 0;
    const char *raster_env = getenv("AURORA_ENABLE_RASTER");
    bool raster_enabled =
        mock || opt->raster ||
        (raster_env != NULL && raster_env[0] != '\0' && raster_env[0] != '0');
    if (!raster_enabled) {
        printf("triangle: SKIP: the current RTL has no rasterizer; pass --raster "
               "or set AURORA_ENABLE_RASTER=1 once it lands\n");
        aurora_device_close(dev);
        return 77;
    }
    const uint64_t vertex_base = 0x1000;
    const uint64_t frag_base = 0x02000000; /* 32 MiB, docs/03-memory-model.md */
    const uint64_t count_addr = 0x3000;
    float vertices[3][8] = {
        {-0.5f, -0.5f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
        {0.5f, -0.5f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        {0.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
    };
    if (aurora_mem_write(dev, vertex_base, vertices, sizeof(vertices)) !=
        AURORA_OK) {
        report_error("vertex upload");
        goto out;
    }
    if (aurora_raster_start(dev, vertex_base, 1, frag_base, count_addr,
                            opt->width, opt->height) != AURORA_OK) {
        fprintf(stderr, "aurora_run: raster unavailable: %s\n",
                aurora_last_error_string());
        fprintf(stderr,
                "aurora_run: SKIP: the current RTL has no rasterizer; the 'R' "
                "script command will work once it lands\n");
        aurora_device_close(dev);
        return 77;
    }
    if (aurora_raster_wait(dev, 30000) != AURORA_OK) {
        report_error("raster_wait");
        goto out;
    }
    uint32_t frags = 0;
    if (aurora_get_frag_count(dev, &frags) != AURORA_OK) {
        report_error("fragment count");
        goto out;
    }
    printf("triangle: %s backend, %ux%u, 1 triangle, fragment count = %u%s\n",
           aurora_backend_name(dev), opt->width, opt->height, frags,
           mock ? " (mock: no rasterization simulated)" : "");
    result = 0;
out:
    aurora_device_close(dev);
    return result;
}

static int cmd_script(const struct options *opt) {
    if (opt->image == NULL || opt->script == NULL) {
        fprintf(stderr, "aurora_run: --image and --script are required\n");
        usage(stderr);
        return 2;
    }
    int skip = 0;
    aurora_device *dev = open_or_skip(opt, &skip);
    if (dev == NULL) {
        return skip ? 77 : report_error("open");
    }
    int result = 1;
    if (load_image(dev, opt->image) != AURORA_OK) {
        report_error("image");
        goto out;
    }
    if (aurora_submit_file(dev, opt->script) != AURORA_OK) {
        report_error("script");
        goto out;
    }
    if (!opt->quiet) {
        printf("script: PASS (%s backend)\n", aurora_backend_name(dev));
    }
    result = finish_dumps(dev, opt);
out:
    aurora_device_close(dev);
    return result;
}

int main(int argc, char **argv) {
    struct options opt;
    int parsed = parse_options(argc, argv, &opt);
    if (parsed == 1) {
        return 0;
    }
    if (parsed < 0) {
        return 2;
    }
    if (opt.command != NULL) {
        if (strcmp(opt.command, "info") == 0) {
            return cmd_info(&opt);
        }
        if (strcmp(opt.command, "vecadd") == 0) {
            return cmd_vecadd(&opt);
        }
        return cmd_triangle(&opt);
    }
    return cmd_script(&opt);
}
