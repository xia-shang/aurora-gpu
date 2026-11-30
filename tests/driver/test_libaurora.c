/*
 * Unit tests for libaurora's public API using the in-memory MockBackend.
 *
 * These tests always run (no simulator required).  They cover device
 * lifecycle, device memory, BO allocation/mapping/bounds, kernel loading,
 * launch/raster argument validation, raw script execution, error reporting and
 * the script/file diagnostics.  The simulator-backed vecadd test lives in
 * test_vecadd.c.
 */
#define _POSIX_C_SOURCE 200809L

#include "aurora.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int checks;
static int failures;

#define CHECK(cond)                                                          \
    do {                                                                     \
        checks++;                                                            \
        if (!(cond)) {                                                       \
            failures++;                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                    \
    } while (0)

#define CHECK_MSG(cond, ...)                                                 \
    do {                                                                     \
        checks++;                                                            \
        if (!(cond)) {                                                       \
            failures++;                                                      \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                    \
            fputc('\n', stderr);                                             \
        }                                                                    \
    } while (0)

static void test_open_close(void) {
    aurora_device *dev = aurora_device_open(NULL, NULL);
    CHECK(dev != NULL);
    if (dev == NULL) {
        return;
    }
    CHECK(strcmp(aurora_backend_name(dev), "mock") == 0);
    CHECK(aurora_device_memory_size(dev) == AURORA_DEVICE_MEMORY_BYTES);
    CHECK(aurora_device_version(dev) == AURORA_DEVICE_VERSION);
    CHECK(aurora_device_close(dev) == AURORA_OK);

    dev = aurora_device_open("mock", NULL);
    CHECK(dev != NULL);
    if (dev != NULL) {
        CHECK(strcmp(aurora_backend_name(dev), "mock") == 0);
        CHECK(aurora_device_close(dev) == AURORA_OK);
    }

    CHECK(aurora_device_close(NULL) == AURORA_ERR_INVAL);
    CHECK(aurora_last_error() == AURORA_ERR_INVAL);
    CHECK(aurora_last_error_string()[0] != '\0');

    CHECK(strcmp(aurora_strerror(AURORA_OK), "success") == 0);
    CHECK(strcmp(aurora_strerror(AURORA_ERR_NOSYS),
                 "operation not supported by backend") == 0);
    CHECK(aurora_strerror(-12345) != NULL);
}

static void test_device_memory(void) {
    aurora_device *dev = aurora_device_open(NULL, NULL);
    CHECK(dev != NULL);
    if (dev == NULL) {
        return;
    }
    uint8_t out[8] = {0};
    const uint8_t in[8] = {1, 2, 3, 4, 5, 6, 7, 8};

    CHECK(aurora_mem_write(dev, 0x1000, in, sizeof(in)) == AURORA_OK);
    CHECK(aurora_mem_read(dev, 0x1000, out, sizeof(out)) == AURORA_OK);
    CHECK(memcmp(in, out, sizeof(in)) == 0);

    /* Zero-length access at the one-past-the-end address is legal. */
    CHECK(aurora_mem_read(dev, AURORA_DEVICE_MEMORY_BYTES, NULL, 0) == AURORA_OK);
    CHECK(aurora_mem_write(dev, AURORA_DEVICE_MEMORY_BYTES, NULL, 0) == AURORA_OK);

    /* Out-of-bounds and overflow-checked accesses are rejected, not truncated. */
    CHECK(aurora_mem_read(dev, AURORA_DEVICE_MEMORY_BYTES - 4, out, 8) ==
          AURORA_ERR_FAULT);
    CHECK(aurora_mem_write(dev, AURORA_DEVICE_MEMORY_BYTES - 4, in, 8) ==
          AURORA_ERR_FAULT);
    CHECK(aurora_mem_read(dev, UINT64_MAX, out, 1) == AURORA_ERR_FAULT);
    CHECK(aurora_mem_write(dev, UINT64_MAX, in, 1) == AURORA_ERR_FAULT);
    CHECK(aurora_mem_read(dev, 0, NULL, 4) == AURORA_ERR_INVAL);
    CHECK(aurora_mem_write(dev, 0, NULL, 4) == AURORA_ERR_INVAL);
    CHECK(aurora_mem_read(dev, AURORA_DEVICE_MEMORY_BYTES - 4, out, 4) ==
          AURORA_OK);

    /* Readable/writable last word, but not one byte beyond. */
    CHECK(aurora_mem_read(dev, AURORA_DEVICE_MEMORY_BYTES, out, 1) ==
          AURORA_ERR_FAULT);

    CHECK(aurora_mem_read(NULL, 0, out, 4) == AURORA_ERR_INVAL);
    CHECK(aurora_device_close(dev) == AURORA_OK);
}

static void test_bo(void) {
    aurora_device *dev = aurora_device_open(NULL, NULL);
    CHECK(dev != NULL);
    if (dev == NULL) {
        return;
    }

    aurora_bo *bo = NULL;
    CHECK(aurora_bo_alloc(dev, 1000, AURORA_BO_HOST_VISIBLE, &bo) == AURORA_OK);
    CHECK(bo != NULL);
    if (bo == NULL) {
        aurora_device_close(dev);
        return;
    }
    uint64_t addr = aurora_bo_gpu_addr(bo);
    CHECK(aurora_bo_size(bo) == 1000);
    CHECK(addr >= 0x04000000ull);
    CHECK((addr % 4096u) == 0u);
    CHECK(addr < AURORA_DEVICE_MEMORY_BYTES);

    void *ptr = NULL;
    CHECK(aurora_bo_map(dev, bo, &ptr) == AURORA_OK);
    CHECK(ptr != NULL);
    if (ptr != NULL) {
        ((uint8_t *)ptr)[0] = 0xAB;
        ((uint8_t *)ptr)[999] = 0xCD;
    }
    uint8_t byte = 0;
    CHECK(aurora_bo_read(dev, bo, 0, &byte, 1) == AURORA_OK);
    CHECK(byte == 0xAB);
    CHECK(aurora_bo_read(dev, bo, 999, &byte, 1) == AURORA_OK);
    CHECK(byte == 0xCD);
    CHECK(aurora_bo_unmap(dev, bo) == AURORA_OK);
    CHECK(aurora_bo_unmap(dev, bo) == AURORA_ERR_INVAL);

    const uint8_t pattern[4] = {0x11, 0x22, 0x33, 0x44};
    CHECK(aurora_bo_write(dev, bo, 500, pattern, 4) == AURORA_OK);
    uint8_t got[4] = {0};
    CHECK(aurora_bo_read(dev, bo, 500, got, 4) == AURORA_OK);
    CHECK(memcmp(pattern, got, 4) == 0);

    CHECK(aurora_bo_read(dev, bo, 1000, got, 1) == AURORA_ERR_FAULT);
    CHECK(aurora_bo_read(dev, bo, 999, got, 4) == AURORA_ERR_FAULT);
    CHECK(aurora_bo_write(dev, bo, 1000, got, 1) == AURORA_ERR_FAULT);
    CHECK(aurora_bo_write(dev, bo, 0, NULL, 4) == AURORA_ERR_INVAL);
    CHECK(aurora_bo_read(dev, bo, 0, NULL, 4) == AURORA_ERR_INVAL);
    CHECK(aurora_bo_read(dev, bo, 1000, NULL, 0) == AURORA_OK);

    /* Mapped BOs cannot be freed. */
    CHECK(aurora_bo_map(dev, bo, &ptr) == AURORA_OK);
    CHECK(aurora_bo_free(dev, bo) == AURORA_ERR_BUSY);
    CHECK(aurora_bo_unmap(dev, bo) == AURORA_OK);
    CHECK(aurora_bo_free(dev, bo) == AURORA_OK);
    CHECK(aurora_bo_free(dev, NULL) == AURORA_ERR_INVAL);

    /* Allocation argument checks. */
    CHECK(aurora_bo_alloc(dev, 0, 0, &bo) == AURORA_ERR_INVAL);
    CHECK(aurora_bo_alloc(dev, 1, 0x80000000u, &bo) == AURORA_ERR_INVAL);
    CHECK(aurora_bo_alloc(dev, AURORA_DEVICE_MEMORY_BYTES, 0, &bo) ==
          AURORA_ERR_NOMEM);
    CHECK(aurora_bo_alloc(NULL, 4096, 0, &bo) == AURORA_ERR_INVAL);
    CHECK(aurora_bo_alloc(dev, 4096, 0, NULL) == AURORA_ERR_INVAL);

    /* Device-only BOs are mappable on the flat simulation backends. */
    aurora_bo *devonly = NULL;
    CHECK(aurora_bo_alloc(dev, 4096, AURORA_BO_DEVICE, &devonly) == AURORA_OK);
    if (devonly != NULL) {
        void *dp = NULL;
        CHECK(aurora_bo_map(dev, devonly, &dp) == AURORA_OK);
        CHECK(dp != NULL);
        CHECK(aurora_bo_unmap(dev, devonly) == AURORA_OK);
        CHECK(aurora_bo_free(dev, devonly) == AURORA_OK);
    }

    /* A BO from another device is rejected. */
    aurora_device *other = aurora_device_open(NULL, NULL);
    if (other != NULL) {
        CHECK(aurora_bo_alloc(other, 64, AURORA_BO_HOST_VISIBLE, &bo) ==
              AURORA_OK);
        if (bo != NULL) {
            CHECK(aurora_bo_free(dev, bo) == AURORA_ERR_INVAL);
            CHECK(aurora_bo_free(other, bo) == AURORA_OK);
        }
        aurora_device_close(other);
    }
    aurora_device_close(dev);
}

static void test_bo_reuse(void) {
    aurora_device *dev = aurora_device_open(NULL, NULL);
    CHECK(dev != NULL);
    if (dev == NULL) {
        return;
    }
    aurora_bo *a = NULL;
    CHECK(aurora_bo_alloc(dev, 4096, AURORA_BO_HOST_VISIBLE, &a) == AURORA_OK);
    uint64_t a_addr = aurora_bo_gpu_addr(a);
    CHECK(aurora_bo_free(dev, a) == AURORA_OK);

    aurora_bo *b = NULL;
    CHECK(aurora_bo_alloc(dev, 4096, AURORA_BO_HOST_VISIBLE, &b) == AURORA_OK);
    CHECK(aurora_bo_gpu_addr(b) == a_addr);
    CHECK(aurora_bo_free(dev, b) == AURORA_OK);

    /* Free-list coalescing: allocate three, free all, reallocate a large one. */
    aurora_bo *x = NULL, *y = NULL, *z = NULL;
    CHECK(aurora_bo_alloc(dev, 4096, 0, &x) == AURORA_OK);
    CHECK(aurora_bo_alloc(dev, 4096, 0, &y) == AURORA_OK);
    CHECK(aurora_bo_alloc(dev, 4096, 0, &z) == AURORA_OK);
    uint64_t x_addr = aurora_bo_gpu_addr(x);
    CHECK(aurora_bo_free(dev, x) == AURORA_OK);
    CHECK(aurora_bo_free(dev, y) == AURORA_OK);
    CHECK(aurora_bo_free(dev, z) == AURORA_OK);
    aurora_bo *big = NULL;
    CHECK(aurora_bo_alloc(dev, 3 * 4096, 0, &big) == AURORA_OK);
    if (big != NULL) {
        CHECK(aurora_bo_gpu_addr(big) == x_addr);
        CHECK(aurora_bo_free(dev, big) == AURORA_OK);
    }
    aurora_device_close(dev);
}

static void test_kernel_and_launch(void) {
    aurora_device *dev = aurora_device_open(NULL, NULL);
    CHECK(dev != NULL);
    if (dev == NULL) {
        return;
    }
    /* Two NOP-ish instructions (EXIT words from the ISA are fine as data). */
    const uint8_t code[16] = {0x30, 0xc0, 0, 0, 0, 0, 0, 0,
                              0x30, 0xc0, 0, 0, 0, 0, 0, 0};
    CHECK(aurora_kernel_load(dev, code, sizeof(code), 0) == AURORA_OK);
    uint8_t back[16] = {0};
    CHECK(aurora_mem_read(dev, 0, back, sizeof(back)) == AURORA_OK);
    CHECK(memcmp(code, back, sizeof(code)) == 0);

    CHECK(aurora_kernel_load(dev, code, 12, 0) == AURORA_ERR_INVAL);
    CHECK(aurora_kernel_load(dev, code, 0, 0) == AURORA_ERR_INVAL);
    CHECK(aurora_kernel_load(dev, code, sizeof(code), 4) == AURORA_ERR_INVAL);
    CHECK(aurora_kernel_load(dev, code, sizeof(code), AURORA_DEVICE_MEMORY_BYTES) ==
          AURORA_ERR_FAULT);
    CHECK(aurora_kernel_load(dev, code, sizeof(code), AURORA_DEVICE_MEMORY_BYTES - 8) ==
          AURORA_ERR_FAULT);
    CHECK(aurora_kernel_load(dev, NULL, sizeof(code), 0) == AURORA_ERR_INVAL);

    aurora_launch_info info;
    CHECK(aurora_get_last_launch(dev, &info) == AURORA_ERR_INVAL);

    CHECK(aurora_launch(dev, 0, 1, 32, 0, 0) == AURORA_OK);
    CHECK(aurora_get_last_launch(dev, &info) == AURORA_OK);
    CHECK(info.code_addr == 0);
    CHECK(info.grid == 1);
    CHECK(info.block == 32);
    CHECK(info.const_addr == 0);
    CHECK(info.entry == 0);

    CHECK(aurora_launch(dev, 0, 2, 64, 0x1000, 8) == AURORA_OK);
    CHECK(aurora_get_last_launch(dev, &info) == AURORA_OK);
    CHECK(info.grid == 2 && info.block == 64 && info.const_addr == 0x1000 &&
          info.entry == 8);

    CHECK(aurora_launch(dev, 0, 0, 32, 0, 0) == AURORA_ERR_INVAL);
    CHECK(aurora_launch(dev, 0, 1, 0, 0, 0) == AURORA_ERR_INVAL);
    CHECK(aurora_launch(dev, 0, 1, 1025, 0, 0) == AURORA_ERR_RANGE);
    CHECK(aurora_launch(dev, 0, 1, 32, 0, 4) == AURORA_ERR_INVAL);
    CHECK(aurora_launch(dev, 4, 1, 32, 0, 0) == AURORA_ERR_INVAL);
    CHECK(aurora_launch(dev, AURORA_DEVICE_MEMORY_BYTES, 1, 32, 0, 0) ==
          AURORA_ERR_FAULT);
    CHECK(aurora_launch(dev, 0, 1, 32, 2, 0) == AURORA_ERR_INVAL);
    CHECK(aurora_launch(NULL, 0, 1, 32, 0, 0) == AURORA_ERR_INVAL);

    CHECK(aurora_launch_count(dev, 0, 32, 0, 0, 0x40) == AURORA_OK);
    CHECK(aurora_get_last_launch(dev, &info) == AURORA_OK);
    CHECK(info.grid == 0); /* derived on-device */
    CHECK(info.block == 32 && info.entry == 0);
    CHECK(aurora_launch_count(dev, 0, 32, 0, 0, 0x41) == AURORA_ERR_INVAL);
    CHECK(aurora_launch_count(dev, 0, 32, 0, 0, 0x10000) == AURORA_ERR_INVAL);
    CHECK(aurora_launch_count(dev, 0, 2048, 0, 0, 0x40) == AURORA_ERR_RANGE);

    uint64_t seq = 0;
    CHECK(aurora_fence(dev, &seq) == AURORA_OK);
    CHECK(seq == 1);
    CHECK(aurora_fence(dev, &seq) == AURORA_OK);
    CHECK(seq == 2);
    CHECK(aurora_fence(dev, NULL) == AURORA_OK);
    CHECK(aurora_wait(dev, 0) == AURORA_OK);
    CHECK(aurora_wait(dev, 1000) == AURORA_OK);
    CHECK(aurora_wait(NULL, 0) == AURORA_ERR_INVAL);

    CHECK(aurora_get_last_launch(NULL, &info) == AURORA_ERR_INVAL);
    CHECK(aurora_get_last_launch(dev, NULL) == AURORA_ERR_INVAL);

    aurora_device_close(dev);
}

static void test_raster(void) {
    aurora_device *dev = aurora_device_open(NULL, NULL);
    CHECK(dev != NULL);
    if (dev == NULL) {
        return;
    }
    aurora_raster_info info;
    uint32_t count = 0xdeadbeefu;
    CHECK(aurora_get_last_raster(dev, &info) == AURORA_ERR_INVAL);
    CHECK(aurora_get_frag_count(dev, &count) == AURORA_ERR_INVAL);

    CHECK(aurora_raster_start(dev, 0x1000, 1, 0x02000000, 0x3000, 256, 256) ==
          AURORA_OK);
    CHECK(aurora_get_last_raster(dev, &info) == AURORA_OK);
    CHECK(info.vertex_base == 0x1000);
    CHECK(info.tri_count == 1);
    CHECK(info.frag_base == 0x02000000);
    CHECK(info.count_addr == 0x3000);
    CHECK(info.width == 256 && info.height == 256);
    CHECK(aurora_get_frag_count(dev, &count) == AURORA_OK);
    CHECK(count == 0); /* the mock does not rasterize */

    CHECK(aurora_raster_start(dev, 0x1000, 1, 0x02000000, 0x3000, 0, 256) ==
          AURORA_ERR_INVAL);
    CHECK(aurora_raster_start(dev, 0x1000, 1, 0x02000000, 0x3000, 256, 0) ==
          AURORA_ERR_INVAL);
    CHECK(aurora_raster_start(dev, 0x1000, 1, 0x02000000, 0x3002, 256, 256) ==
          AURORA_ERR_INVAL);
    CHECK(aurora_raster_start(dev, 0x1000, 1, AURORA_DEVICE_MEMORY_BYTES - 16,
                              0x3000, 256, 256) == AURORA_ERR_FAULT);
    CHECK(aurora_raster_start(dev, AURORA_DEVICE_MEMORY_BYTES, 1, 0x02000000,
                              0x3000, 256, 256) == AURORA_ERR_FAULT);
    CHECK(aurora_raster_start(dev, 0x1000, 1, 0x02000000,
                              AURORA_DEVICE_MEMORY_BYTES, 256, 256) ==
          AURORA_ERR_FAULT);
    CHECK(aurora_raster_wait(dev, 1000) == AURORA_OK);
    CHECK(aurora_raster_wait(NULL, 1000) == AURORA_ERR_INVAL);

    CHECK(aurora_get_frag_count(dev, NULL) == AURORA_ERR_INVAL);
    CHECK(aurora_get_last_raster(NULL, &info) == AURORA_ERR_INVAL);
    CHECK(aurora_get_last_raster(dev, NULL) == AURORA_ERR_INVAL);
    aurora_device_close(dev);
}

static int read_file(const char *path, uint8_t *buf, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return -1;
    }
    size_t n = fread(buf, 1, cap, f);
    fclose(f);
    return (int)n;
}

static void test_scripts(void) {
    aurora_device *dev = aurora_device_open(NULL, NULL);
    CHECK(dev != NULL);
    if (dev == NULL) {
        return;
    }
    (void)mkdir("build", 0755);

    /* S pokes little-endian u32. */
    CHECK(aurora_submit(dev, "# comment\nS 0x2000 0xdeadbeef\n") == AURORA_OK);
    uint32_t word = 0;
    CHECK(aurora_mem_read(dev, 0x2000, &word, sizeof(word)) == AURORA_OK);
    CHECK(word == 0xdeadbeefu);

    /* Unaligned poke is allowed and byte-addressable. */
    CHECK(aurora_submit(dev, "S 0x2001 0x11223344\n") == AURORA_OK);
    uint8_t bytes[8] = {0};
    CHECK(aurora_mem_read(dev, 0x2000, bytes, sizeof(bytes)) == AURORA_OK);
    CHECK(bytes[0] == 0xef);
    CHECK(bytes[1] == 0x44 && bytes[2] == 0x33 && bytes[3] == 0x22 &&
          bytes[4] == 0x11);

    /* W is a host MMIO write: accepted but not visible as device memory. */
    CHECK(aurora_submit(dev, "W 0x40 0x12345678\n") == AURORA_OK);

    /* Launch records diagnostics. */
    aurora_launch_info li;
    CHECK(aurora_submit(dev, "L 0x0 0x2 0x40 0x1000 0x0\n") == AURORA_OK);
    CHECK(aurora_get_last_launch(dev, &li) == AURORA_OK);
    CHECK(li.grid == 2 && li.block == 64 && li.const_addr == 0x1000);

    CHECK(aurora_submit(dev, "LF 0x0 0x20 0x0 0x0 0x40\n") == AURORA_OK);
    CHECK(aurora_get_last_launch(dev, &li) == AURORA_OK);
    CHECK(li.grid == 0 && li.block == 32);

    aurora_raster_info ri;
    CHECK(aurora_submit(dev,
                        "R 0x1000 0x1 0x2000000 0x3000 0x100 0x100\n") ==
          AURORA_OK);
    CHECK(aurora_get_last_raster(dev, &ri) == AURORA_OK);
    CHECK(ri.tri_count == 1 && ri.width == 256);

    /* Idle/debug commands. */
    CHECK(aurora_submit(dev, "C 0x1000\nG\n") == AURORA_OK);
    CHECK(aurora_submit(dev, "") == AURORA_OK);
    CHECK(aurora_submit(dev, "  \n\r\n# only a comment\n") == AURORA_OK);

    /* D dumps device memory. */
    CHECK(aurora_submit(dev, "D 0x2000 0x4 build/mock-dump.bin\n") == AURORA_OK);
    uint8_t dumped[4] = {0};
    CHECK(read_file("build/mock-dump.bin", dumped, sizeof(dumped)) == 4);
    CHECK(dumped[0] == 0xef && dumped[1] == 0x44 && dumped[2] == 0x33 &&
          dumped[3] == 0x22);

    /* P writes a PPM; memory at 0x2000 is ef 44 33 22 (BGRA) -> RGB 33 44 ef. */
    CHECK(aurora_submit(dev, "P 0x2000 0x1 0x1 build/mock.ppm\n") == AURORA_OK);
    uint8_t ppm[32] = {0};
    int n = read_file("build/mock.ppm", ppm, sizeof(ppm));
    CHECK(n > 3);
    if (n > 3) {
        CHECK(strncmp((const char *)ppm, "P6\n", 3) == 0);
        CHECK(ppm[n - 3] == 0x33 && ppm[n - 2] == 0x44 && ppm[n - 1] == 0xef);
    }
    unlink("build/mock-dump.bin");
    unlink("build/mock.ppm");

    /* Malformed scripts are rejected before reaching the backend. */
    CHECK(aurora_submit(dev, "X 0x1\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "W 0x10\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "W 0x3 0x1\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "S 0x1000\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "S 0xffffffd 0x1\n") == AURORA_ERR_FAULT);
    CHECK(aurora_submit(dev, "L 0x0 0x0 0x20 0x0 0x0\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "L 0x0 0x1 0x0 0x0 0x0\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "L 0x0 0x1 0x20 0x0 0x4\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "LF 0x0 0x20 0x0 0x0 0x41\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "R 0x1000 0x1 0x2000000 0x3000 0x0 0x100\n") ==
          AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "D 0x2000 0x4\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "D 0x2000 0x4 build/x#y\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "P 0x2000 0x1 0x1\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "P 0x2000 0x1 0x1 build/x#y\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "C\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "G 0x1\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, "L 0x0 0x1 0x20 0x0 0x0 trailing\n") ==
          AURORA_ERR_INVAL);
    CHECK(aurora_submit(NULL, "G\n") == AURORA_ERR_INVAL);
    CHECK(aurora_submit(dev, NULL) == AURORA_ERR_INVAL);

    /* Submit from a file. */
    const char *script_path = "build/mock-script.sim";
    FILE *f = fopen(script_path, "wb");
    CHECK(f != NULL);
    if (f != NULL) {
        fputs("# file-based script\nS 0x4000 0x0badf00d\n", f);
        fclose(f);
        CHECK(aurora_submit_file(dev, script_path) == AURORA_OK);
        CHECK(aurora_mem_read(dev, 0x4000, &word, sizeof(word)) == AURORA_OK);
        CHECK(word == 0x0badf00du);
        unlink(script_path);
    }
    CHECK(aurora_submit_file(dev, "build/does-not-exist.sim") ==
          AURORA_ERR_NOENT);

    /* A successful call clears the thread-local error. */
    CHECK(aurora_last_error() == AURORA_ERR_NOENT);
    CHECK(aurora_mem_read(dev, 0x2000, bytes, sizeof(bytes)) == AURORA_OK);
    CHECK(aurora_last_error() == AURORA_OK);
    CHECK(aurora_last_error_string()[0] == '\0');

    aurora_device_close(dev);
}

int main(void) {
    test_open_close();
    test_device_memory();
    test_bo();
    test_bo_reuse();
    test_kernel_and_launch();
    test_raster();
    test_scripts();

    if (failures != 0) {
        fprintf(stderr, "test_libaurora: %d/%d checks FAILED\n", failures, checks);
        return 1;
    }
    printf("test_libaurora: PASS (%d checks)\n", checks);
    return 0;
}
