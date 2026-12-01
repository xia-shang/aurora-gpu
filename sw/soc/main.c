/*
 * Aurora SoC bare-metal firmware.
 *
 * Two build flavours share this file:
 *   - default:        vecadd compute kernel
 *   - -DSOC_TRIANGLE: vertex shader -> hardware rasterizer -> fragment shader
 *                     -> ROP, with a 128x128 framebuffer at 0x200000
 *
 * Runs on the RV32I core, copies the embedded AISA kernel(s) into SRAM, fills
 * the inputs, programs the Aurora MMIO registers, polls for completion, checks
 * the result and reports through:
 *   - the memory-mapped UART (0xF0000000)
 *   - the simulation exit register (0xF0000004)
 *   - a status word at 0x3000 (read by the Verilator testbench)
 *
 * No libc is used: the image is linked with -nostdlib -nostartfiles.
 */
typedef unsigned int u32;
typedef unsigned long long u64;
typedef volatile u32 vu32;

#ifdef SOC_TRIANGLE
#include "triangle_vs_kernel.h"
#ifdef SOC_TRIANGLE_SMALL
#include "triangle_fs32_kernel.h"
#define TRI_FS_KERNEL triangle_fs32_kernel
#define TRI_FS_KERNEL_WORDS TRIANGLE_FS32_KERNEL_WORDS
#define TRI_W 32u
#define TRI_H 32u
#else
#include "triangle_fs_kernel.h"
#define TRI_FS_KERNEL triangle_fs_kernel
#define TRI_FS_KERNEL_WORDS TRIANGLE_FS_KERNEL_WORDS
#define TRI_W 128u
#define TRI_H 128u
#endif
#else
#include "vecadd_kernel.h"
#endif

#define GPU_BASE 0x80000000u
#define GPU_REG(off) (*(vu32 *)(GPU_BASE + (off)))

#define R_MAGIC 0x0000u
#define R_VERSION 0x0004u
#define R_STATUS 0x0008u
#define R_CONTROL 0x000cu
#define R_CODE_ADDR 0x0010u
#define R_CONST_ADDR 0x0014u
#define R_GRID 0x0018u
#define R_BLOCK 0x001cu
#define R_ENTRY 0x0020u
#define R_FENCE_SEQ 0x0024u
#define R_FENCE_ACK 0x0028u
#define R_IRQ_STATUS 0x002cu

#define R_RASTER_VBASE 0x0080u
#define R_RASTER_TRIS 0x0084u
#define R_RASTER_FBASE 0x0088u
#define R_RASTER_COUNTADDR 0x008cu
#define R_RASTER_WIDTH 0x0090u
#define R_RASTER_HEIGHT 0x0094u
#define R_RASTER_START 0x0098u
#define R_RASTER_STATUS 0x009cu
#define R_RASTER_COUNT 0x00a8u

#define R_ROP_FRAG_BASE 0x0140u
#define R_ROP_COLOR_BASE 0x0144u
#define R_ROP_DEPTH_BASE 0x0148u
#define R_ROP_FRAG_COUNT 0x014cu
#define R_ROP_WIDTH 0x0150u
#define R_ROP_HEIGHT 0x0154u
#define R_ROP_DEPTH_ENABLE 0x0158u
#define R_ROP_DEPTH_WRITE 0x015cu
#define R_ROP_DEPTH_FUNC 0x0160u
#define R_ROP_BLEND_MODE 0x0164u
#define R_ROP_WRITE_MASK 0x0168u
#define R_ROP_START 0x016cu
#define R_ROP_STATUS 0x0170u
#define R_ROP_PASSED 0x0174u
#define R_ROP_FAULT 0x0178u

#define STATUS_DONE (1u << 1)
#define STATUS_FAULT (1u << 2)

#define GPU_KERNEL_CODE 0x00040000u
#define STATUS_WORD_ADDR 0x00003000u

#define UART_TX (*(vu32 *)0xF0000000u)
#define SIM_EXIT (*(vu32 *)0xF0000004u)

static void uart_putc(char c) {
    UART_TX = (u32)(unsigned char)c;
}

static void uart_puts(const char *s) {
    while (*s) {
        uart_putc(*s++);
    }
}

static void uart_hex(u32 v) {
    static const char hex[] = "0123456789abcdef";
    int i;
    uart_puts("0x");
    for (i = 7; i >= 0; --i) {
        uart_putc(hex[(v >> (i * 4)) & 0xfu]);
    }
}

static void sim_exit(u32 code) {
    *(vu32 *)STATUS_WORD_ADDR = code;
    SIM_EXIT = code;
    for (;;) {
    }
}

static void fail(u32 code, u32 detail) {
    uart_puts("SOC FAIL code=");
    uart_hex(code);
    uart_puts(" detail=");
    uart_hex(detail);
    uart_puts("\n");
    sim_exit(0xBAD00000u | ((code & 0xfffu) << 8) | (detail & 0xffu));
}

#ifdef SOC_TRIANGLE
static u32 wait_gpu_done(u32 limit) {
    u32 status = 0;
    u32 timeout = 0;
    u32 printAt = 0;
    for (;;) {
        status = GPU_REG(R_STATUS);
        if (status & STATUS_DONE) {
            return status;
        }
        if (status & STATUS_FAULT) {
            fail(2u, GPU_REG(R_IRQ_STATUS));
        }
        if (++timeout > limit) {
            fail(3u, status);
        }
        if (++printAt == 100000u) {
            printAt = 0;
            uart_puts("wait status=");
            uart_hex(status);
            uart_puts(" irq=");
            uart_hex(GPU_REG(R_IRQ_STATUS));
            uart_puts("\n");
        }
    }
}
#endif

#ifndef SOC_TRIANGLE
/* ------------------------------------------------------------------ vecadd */
#define GPU_A 0x00010000u
#define GPU_B 0x00010080u
#define GPU_C 0x00011000u
#define GPU_ELEMS 32u

static void run_workload(void) {
    vu32 *A = (vu32 *)GPU_A;
    vu32 *B = (vu32 *)GPU_B;
    vu32 *C = (vu32 *)GPU_C;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    u32 errors = 0;
    u32 status = 0;
    u32 i;

    for (i = 0; i < VECADD_KERNEL_WORDS; ++i) {
        code[i] = vecadd_kernel[i];
    }
    for (i = 0; i < GPU_ELEMS; ++i) {
        A[i] = (i << 1) + i; /* 3*i */
        B[i] = i + 7u;
        C[i] = 0xdeadbeefu;
    }
    uart_puts("kernel copied, buffers filled\n");

    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = 1u;
    GPU_REG(R_CONTROL) = 0x3u;
    uart_puts("GPU launched\n");

    {
        u32 polls = 0;
        u32 printAt = 0;
        for (;;) {
            status = GPU_REG(R_STATUS);
            if (status & STATUS_DONE) {
                break;
            }
            if (status & STATUS_FAULT) {
                fail(2u, GPU_REG(R_IRQ_STATUS));
            }
            ++polls;
            ++printAt;
            if (printAt == 5000u) {
                printAt = 0;
                uart_puts("poll status=");
                uart_hex(status);
                uart_puts(" irq=");
                uart_hex(GPU_REG(R_IRQ_STATUS));
                uart_puts("\n");
            }
            if (polls > 50000u) {
                uart_puts("poll timeout status=");
                uart_hex(status);
                uart_puts(" irq=");
                uart_hex(GPU_REG(R_IRQ_STATUS));
                uart_puts("\n");
                fail(3u, status);
            }
        }
    }
    uart_puts("GPU done, fence_ack=");
    uart_hex(GPU_REG(R_FENCE_ACK));
    uart_puts("\n");

    for (i = 0; i < GPU_ELEMS; ++i) {
        u32 expected = (i << 2) + 7u; /* 3*i + (i + 7) */
        if (C[i] != expected) {
            ++errors;
        }
    }
    if (errors != 0u) {
        fail(4u, errors);
    }
    uart_puts("VECADD OK\n");
}
#else
/* ---------------------------------------------------------------- triangle */
#define TRI_VERTEX_IN 0x00010000u
#define TRI_CONST 0x00010100u
#define TRI_VERTEX_OUT 0x00011000u
#define TRI_COUNT 0x00012000u
#define TRI_FRAG 0x00020000u
#define TRI_FB 0x00200000u
#define TRI_VS_CODE 0x00040000u
#define TRI_FS_CODE 0x00040800u

static void run_workload(void) {
    vu32 *vin = (vu32 *)TRI_VERTEX_IN;
    vu32 *cst = (vu32 *)TRI_CONST;
    vu32 *fb = (vu32 *)TRI_FB;
    vu32 *vs = (vu32 *)TRI_VS_CODE;
    vu32 *fs = (vu32 *)TRI_FS_CODE;
    u32 i;
    u32 count;
    u32 grid;

    for (i = 0; i < TRIANGLE_VS_KERNEL_WORDS; ++i) {
        vs[i] = triangle_vs_kernel[i];
    }
    for (i = 0; i < TRI_FS_KERNEL_WORDS; ++i) {
        fs[i] = TRI_FS_KERNEL[i];
    }
    /* The SRAM powers up zeroed in the Verilator model; the fragment shader
     * writes every covered pixel, so an explicit 16K-word clear is not needed
     * for the simulation (it dominated the bring-up run time). */
    uart_puts("triangle kernels copied\n");

    /* Three vertices: (ndc x, y), RGBA8 color, z. Bit patterns are written
     * directly to avoid pulling a soft-float library into the firmware. */
    vin[0] = 0xbf59999au; /* -0.85 */
    vin[1] = 0xbf59999au;
    vin[2] = 0x000000ffu; /* blue */
    vin[3] = 0x00000000u; /* z = 0 */
    vin[4] = 0x3f59999au; /* 0.85 */
    vin[5] = 0xbf59999au;
    vin[6] = 0x0000ff00u; /* green */
    vin[7] = 0x00000000u;
    vin[8] = 0x00000000u; /* 0.0 */
    vin[9] = 0x3f59999au;
    vin[10] = 0x00ff0000u; /* red */
    vin[11] = 0x00000000u;

    cst[0] = 0x3f000000u; /* 0.5 */
    cst[1] = 0xbf000000u; /* -0.5 */
#ifdef SOC_TRIANGLE_SMALL
    cst[2] = 0x42000000u; /* 32.0 viewport scale */
#else
    cst[2] = 0x43000000u; /* 128.0 */
#endif
    cst[3] = 0x47800000u; /* 65536.0 */
    cst[4] = 0x4b7fffffu; /* 16777215.0 */
    cst[5] = 0x3f800000u; /* 1.0 */
    uart_puts("triangle inputs ready\n");

    /* Vertex shader: one workgroup of 3 threads. */
    GPU_REG(R_CODE_ADDR) = TRI_VS_CODE;
    GPU_REG(R_CONST_ADDR) = TRI_CONST;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 3u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = 1u;
    GPU_REG(R_CONTROL) = 0x3u;
    uart_puts("VS launched\n");
    (void)wait_gpu_done(2000000u);
    uart_puts("VS done\n");

    /* Hardware rasterizer: one triangle, 128x128 target. */
    GPU_REG(R_RASTER_VBASE) = TRI_VERTEX_OUT;
    GPU_REG(R_RASTER_TRIS) = 1u;
    GPU_REG(R_RASTER_FBASE) = TRI_FRAG;
    GPU_REG(R_RASTER_COUNTADDR) = TRI_COUNT;
    GPU_REG(R_RASTER_WIDTH) = TRI_W;
    GPU_REG(R_RASTER_HEIGHT) = TRI_H;
    GPU_REG(R_RASTER_START) = 1u;

    for (i = 0;; ++i) {
        u32 st = GPU_REG(R_RASTER_STATUS);
        if (st & 0x2u) {
            break;
        }
        if (st & 0x4u) {
            fail(5u, st);
        }
        if (i > 2000000u) {
            fail(6u, st);
        }
    }

    count = GPU_REG(R_RASTER_COUNT);
    uart_puts("raster fragments=");
    uart_hex(count);
    uart_puts("\n");
    if (count == 0u) {
        fail(7u, 0u);
    }

    /* Fragment shader: one thread per covered pixel. */
    grid = (count + 31u) >> 5;
    GPU_REG(R_CODE_ADDR) = TRI_FS_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = grid;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = 2u;
    GPU_REG(R_CONTROL) = 0x3u;
    (void)wait_gpu_done(4000000u);
    uart_puts("FS done, shaded colors in fragment word 6\n");

    /* Fixed-function ROP: copy the shaded fragments into the framebuffer.
     * The single demo triangle is opaque, so depth and blending are disabled
     * (the 128x128 depth buffer is not cleared by this firmware). */
    GPU_REG(R_ROP_FRAG_BASE) = TRI_FRAG;
    GPU_REG(R_ROP_COLOR_BASE) = TRI_FB;
    GPU_REG(R_ROP_DEPTH_BASE) = 0u;
    GPU_REG(R_ROP_FRAG_COUNT) = count;
    GPU_REG(R_ROP_WIDTH) = TRI_W;
    GPU_REG(R_ROP_HEIGHT) = TRI_H;
    GPU_REG(R_ROP_DEPTH_ENABLE) = 0u;
    GPU_REG(R_ROP_DEPTH_WRITE) = 0u;
    GPU_REG(R_ROP_DEPTH_FUNC) = 0u;
    GPU_REG(R_ROP_BLEND_MODE) = 0u;
    GPU_REG(R_ROP_WRITE_MASK) = 0xFu;
    GPU_REG(R_ROP_START) = 1u;
    for (i = 0;; ++i) {
        u32 st = GPU_REG(R_ROP_STATUS);
        if (st & STATUS_DONE) {
            break;
        }
        if (st & STATUS_FAULT) {
            fail(8u, st);
        }
        if (i > 4000000u) {
            fail(8u, st);
        }
    }
    if (GPU_REG(R_ROP_FAULT) != 0u) {
        fail(8u, GPU_REG(R_ROP_FAULT));
    }
    if (GPU_REG(R_ROP_PASSED) != count) {
        fail(8u, GPU_REG(R_ROP_PASSED));
    }
    uart_puts("ROP done, passed=");
    uart_hex(GPU_REG(R_ROP_PASSED));
    uart_puts("\n");

    /* The testbench verifies the full framebuffer through the debug port;
     * the firmware just checks that the triangle reached the centre pixel. */
    if (fb[(TRI_H / 2u) * TRI_W + TRI_W / 2u] == 0u) {
        fail(9u, 0u);
    }
    uart_puts("TRIANGLE OK\n");
}
#endif

int main(void) {
    u32 magic;
    u32 version;

    uart_puts("Aurora SoC boot: RV32I + GPU\n");

    magic = GPU_REG(R_MAGIC);
    version = GPU_REG(R_VERSION);
    uart_puts("GPU magic=");
    uart_hex(magic);
    uart_puts(" version=");
    uart_hex(version);
    uart_puts("\n");
    if (magic != 0x4155524fu) {
        fail(1u, magic);
    }

    run_workload();

#ifdef SOC_TRIANGLE
    *(vu32 *)STATUS_WORD_ADDR = 0x7A110000u;
    sim_exit(0x7A110000u);
#else
    *(vu32 *)STATUS_WORD_ADDR = 0x600D0000u;
    sim_exit(0x600D0000u);
#endif
    return 0;
}
