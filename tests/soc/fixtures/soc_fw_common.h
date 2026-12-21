/* Shared bare-metal helpers for the SoC V2 matrix test firmware fixtures.
 *
 * These fixtures run on the AuroraSoC RV32I host CPU alongside the real GPU
 * RTL. They are small directed programs for tests/soc/run_matrix.py; they do
 * not add product firmware features or MMIO registers. */
#ifndef SOC_FW_COMMON_H
#define SOC_FW_COMMON_H

typedef unsigned int u32;
typedef unsigned long long u64;
typedef volatile u32 vu32;

#define GPU_BASE 0x80000000u
#define GPU_REG(off) (*(vu32 *)(GPU_BASE + (off)))

#define STATUS_WORD_ADDR 0x00003000u
#define UART_TX (*(vu32 *)0xF0000000u)
#define SIM_EXIT (*(vu32 *)0xF0000004u)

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
#define R_L2_CTL 0x1300u
#define R_L2_STATUS 0x1304u

#define STATUS_DONE (1u << 1)
#define STATUS_FAULT (1u << 2)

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
    uart_puts("SOC MATRIX FAIL code=");
    uart_hex(code);
    uart_puts(" detail=");
    uart_hex(detail);
    uart_puts("\n");
    sim_exit(0xBAD00000u | ((code & 0xfffu) << 8) | (detail & 0xffu));
}

#endif
