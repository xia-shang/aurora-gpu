/*
 * Aurora gem5 test firmware common definitions.
 *
 * Bare-metal RV64I(M) firmware.  The Aurora MMIO register file is mapped at
 * 0x1004_0000 in this SoC configuration; the device model shares the same
 * system memory as the CPU (UMA), so AISA code and data live at ordinary
 * physical addresses (0x40000 code, 0x1000 data, 0x20000 results).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef AURORA_GEM5_H
#define AURORA_GEM5_H

typedef unsigned int u32;
typedef unsigned long long u64;
typedef volatile u32 vu32;

#define AURORA_BASE 0x10040000u
#define AURORA_REG(off) (*(vu32 *)(AURORA_BASE + (off)))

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

#define R_CP_ENABLE 0x0180u
#define R_CP_RING_BASE 0x0184u
#define R_CP_RING_SIZE 0x0188u
#define R_CP_RING_TAIL 0x018cu
#define R_CP_RING_HEAD 0x0190u
#define R_CP_FENCE_SEQ_LO 0x0194u
#define R_CP_FENCE_SEQ_HI 0x0198u
#define R_CP_FENCE_ACK_LO 0x019cu
#define R_CP_FENCE_ACK_HI 0x01a0u
#define R_CP_IRQ_STATUS 0x01a4u
#define R_CP_IRQ_MASK 0x01a8u
#define R_CP_IRQ_CLEAR 0x01acu
#define R_CP_STATUS 0x01b0u
#define R_CP_FAULT 0x01b4u
#define R_CP_CLEAR_FAULT 0x01b8u

#define R_MCU_CTL 0x02c0u
#define R_MCU_STATUS 0x02c4u
#define R_MCU_HEARTBEAT 0x02c8u
#define R_MCU_MBOX_IN 0x02ccu
#define R_MCU_MBOX_IN_CTL 0x02d0u
#define R_MCU_MBOX_OUT 0x02d4u
#define R_MCU_MBOX_OUT_CTL 0x02d8u
#define R_MCU_IRQ_STATUS 0x02dcu
#define R_MCU_IRQ_MASK 0x02e0u
#define R_MCU_RAM_ADDR 0x02e4u
#define R_MCU_RAM_DATA 0x02e8u
#define R_MCU_RAM_WE 0x02ecu
#define R_MCU_MEM_BASE_LO 0x02f0u
#define R_MCU_MEM_BASE_HI 0x02f4u
#define R_MCU_CONTEXT 0x02f8u
#define R_MCU_PREEMPT 0x02fcu

#define MCU_STATUS_ENABLED 0x1u
#define MCU_STATUS_FW_READY 0x2u
#define MCU_STATUS_TRAP 0x4u
#define MCU_STATUS_CMD_PENDING 0x8u
#define MCU_STATUS_REPLY_PENDING 0x10u

#define MCU_CMD_PING 0x01u
#define MCU_CMD_HEARTBEAT 0x02u
#define MCU_CMD_GPU_STATUS 0x03u
#define MCU_CMD_CP_STATUS 0x13u
#define MCU_CMD_PREEMPT 0x15u

#define R_GEM5_CYCLES_LO 0x0400u
#define R_GEM5_CYCLES_HI 0x0404u
#define R_GEM5_INSTS_LO 0x0408u
#define R_GEM5_TIMING_MODE 0x0428u
#define R_GEM5_LAST_CYCLES_LO 0x042cu
#define R_GEM5_LAST_CYCLES_HI 0x0430u
#define R_GEM5_LAST_INSTS_LO 0x0434u
#define R_GEM5_LAST_INSTS_HI 0x0438u
#define R_GEM5_LAST_ALU 0x043cu
#define R_GEM5_LAST_FP 0x0440u
#define R_GEM5_LAST_LSU 0x0444u
#define R_GEM5_LAST_CTRL 0x0448u
#define R_GEM5_LAST_MMA 0x044cu
#define R_GEM5_LAST_GMEM_INSTS 0x0450u
#define R_GEM5_LAST_GLINES 0x0454u
#define R_GEM5_LAST_GHITS 0x0458u
#define R_GEM5_LAST_GMISSES 0x045cu
#define R_GEM5_LAST_GWORDS 0x0460u
#define R_GEM5_LAST_GSTORE_WORDS 0x0464u
#define R_GEM5_LAST_GWIDE_STORE_WORDS 0x0468u
#define R_GEM5_LAST_SMEM_INSTS 0x046cu
#define R_GEM5_LAST_SLINES 0x0470u
#define R_GEM5_LAST_SWORDS 0x0474u
#define R_GEM5_LAST_BARRIERS 0x0478u
#define R_GEM5_LAST_CODE_LINES 0x047cu
#define R_GEM5_LAST_MEM_STALL_LO 0x0480u
#define R_GEM5_LAST_MEM_STALL_HI 0x0484u
#define R_GEM5_LAST_GEM5_MISS_LO 0x0488u
#define R_GEM5_LAST_GEM5_MISS_HI 0x048cu
#define R_GEM5_LAST_LAUNCH 0x0490u
#define R_GEM5_LAST_GLOAD_LINES 0x0494u
#define R_GEM5_LAST_GSTORE_LINES 0x0498u

#define UART_BASE 0x10000000u
#define UART_THR (*(vu32 *)(UART_BASE + 0u))

#define AISA_CODE_ADDR 0x40000u
#define AISA_DATA_ADDR 0x1000u
#define AISA_OUT_ADDR 0x2000u
#define RING_BASE 0x3000u
#define RING_DESC 0x3100u
#define TIMESTAMP_ADDR 0x1300u

#define STATUS_BUSY 0x1u
#define STATUS_DONE 0x2u
#define STATUS_FAULT 0x4u

static inline void uart_putc(int c)
{
    UART_THR = (u32)(c & 0xff);
}

static inline void uart_puts(const char *s)
{
    while (*s)
        uart_putc(*s++);
}

static inline void uart_hex(u64 value, int digits)
{
    static const char hex[] = "0123456789abcdef";
    uart_puts("0x");
    for (int i = digits - 1; i >= 0; i--)
        uart_putc(hex[(value >> (4 * i)) & 0xf]);
}

static inline void m5_exit(u64 code)
{
    register u64 a0 asm("a0") = code;
    asm volatile(".word 0x4200007b" : : "r"(a0) : "memory");
    for (;;)
        ;
}

static inline void zero_range(u32 addr, u32 bytes)
{
    vu32 *p = (vu32 *)(unsigned long)addr;
    for (u32 i = 0; i < bytes / 4; i++)
        p[i] = 0;
}

static inline void copy_words(u32 addr, const u32 *src, u32 words)
{
    vu32 *dst = (vu32 *)(unsigned long)addr;
    for (u32 i = 0; i < words; i++)
        dst[i] = src[i];
}

static inline void write64(u32 addr, u64 value)
{
    *(vu32 *)(unsigned long)(addr) = (u32)value;
    *(vu32 *)(unsigned long)(addr + 4) = (u32)(value >> 32);
}

static inline u64 read64(u32 addr)
{
    return (u64)(*(vu32 *)(unsigned long)(addr)) |
           ((u64)(*(vu32 *)(unsigned long)(addr + 4)) << 32);
}

static inline u32 wait_legacy(void)
{
    for (u32 i = 0; i < 20000000u; i++) {
        u32 status = AURORA_REG(R_STATUS);
        if (status & (STATUS_DONE | STATUS_FAULT))
            return status;
    }
    return 0xffffffffu;
}

static inline void launch_legacy(u32 code, u32 grid, u32 block, u32 entry)
{
    AURORA_REG(R_CODE_ADDR) = code;
    AURORA_REG(R_CONST_ADDR) = 0;
    AURORA_REG(R_GRID) = grid;
    AURORA_REG(R_BLOCK) = block;
    AURORA_REG(R_ENTRY) = entry;
    AURORA_REG(R_FENCE_SEQ) = 1;
    AURORA_REG(R_CONTROL) = 0x2u;   /* clear START so the next write is an edge */
    AURORA_REG(R_CONTROL) = 0x3u;
}

#endif
