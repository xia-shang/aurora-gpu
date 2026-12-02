/*
 * Aurora gem5 smoke-test firmware.
 *
 * Runs four end-to-end tests on the gem5 AuroraGPU model:
 *   1. legacy MMIO launch of the AISA vecadd kernel,
 *   2. legacy MMIO launch of the FP32 SAXPY kernel,
 *   3. command-processor ring submission (DISPATCH + TIMESTAMP + FENCE),
 *   4. GPU firmware/front-end MCU mailbox (ready/heartbeat/context/CP state).
 *
 * Results are checked against deterministic integer / exact-binary32 values.
 * The firmware prints through the HiFive UART and exits via m5_exit(0/1).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "aurora_gem5.h"
#include "saxpy_data.h"
#include "saxpy_kernel.h"
#include "vecadd_kernel.h"

static int failures;

static void report(const char *name, int ok)
{
    uart_puts(ok ? "PASS " : "FAIL ");
    uart_puts(name);
    uart_puts("\n");
    if (!ok)
        failures++;
}

static void check_legacy_status(const char *name, u32 status)
{
    if (status == 0xffffffffu) {
        uart_puts("TIMEOUT ");
        uart_puts(name);
        uart_puts("\n");
        failures++;
    } else if (status & STATUS_FAULT) {
        uart_puts("FAULT ");
        uart_puts(name);
        uart_puts(" status=");
        uart_hex(status, 8);
        uart_puts(" cp_fault=");
        uart_hex(AURORA_REG(R_CP_FAULT), 2);
        uart_puts(" dbg_pc=");
        uart_hex(AURORA_REG(0x60), 8);
        uart_puts("\n");
        failures++;
    }
}

static int test_vecadd_legacy(void)
{
    volatile u32 *a = (volatile u32 *)(unsigned long)AISA_DATA_ADDR;
    volatile u32 *b = (volatile u32 *)(unsigned long)(AISA_DATA_ADDR + 0x80);
    volatile u32 *c = (volatile u32 *)(unsigned long)AISA_OUT_ADDR;

    zero_range(AISA_DATA_ADDR, 0x2000);
    copy_words(AISA_CODE_ADDR, vecadd_kernel, VECADD_KERNEL_WORDS);
    for (u32 i = 0; i < 32; i++) {
        a[i] = i + 1;
        b[i] = 2 * i + 3;
        c[i] = 0xdeadbeefu;
    }

    launch_legacy(AISA_CODE_ADDR, 1, 32, 0);
    const u32 status = wait_legacy();
    check_legacy_status("vecadd-legacy", status);
    if (status != STATUS_DONE)
        return 0;
    for (u32 i = 0; i < 32; i++) {
        if (c[i] != 3 * i + 4) {
            uart_puts("FAIL vecadd C[");
            uart_hex(i, 2);
            uart_puts("]=");
            uart_hex(c[i], 8);
            uart_puts(" expected ");
            uart_hex(3 * i + 4, 8);
            uart_puts("\n");
            return 0;
        }
    }
    return 1;
}

static int test_saxpy_legacy(void)
{
    volatile u32 *x = (volatile u32 *)(unsigned long)AISA_DATA_ADDR;
    volatile u32 *y = (volatile u32 *)(unsigned long)(AISA_DATA_ADDR + 0x100);
    volatile u32 *a = (volatile u32 *)(unsigned long)(AISA_DATA_ADDR + 0x200);

    zero_range(AISA_DATA_ADDR, 0x2000);
    copy_words(AISA_CODE_ADDR, saxpy_kernel, SAXPY_KERNEL_WORDS);
    for (u32 i = 0; i < 64; i++) {
        x[i] = SAXPY_X[i];
        y[i] = SAXPY_Y[i];
    }
    a[0] = SAXPY_A;

    launch_legacy(AISA_CODE_ADDR, 1, 32, 0);
    const u32 status = wait_legacy();
    check_legacy_status("saxpy-legacy", status);
    if (status != STATUS_DONE)
        return 0;
    for (u32 i = 0; i < 64; i++) {
        if (y[i] != SAXPY_EXPECTED[i]) {
            uart_puts("FAIL saxpy Y[");
            uart_hex(i, 2);
            uart_puts("]=");
            uart_hex(y[i], 8);
            uart_puts(" expected ");
            uart_hex(SAXPY_EXPECTED[i], 8);
            uart_puts("\n");
            return 0;
        }
    }
    return 1;
}

/* GPU firmware/front-end MCU mailbox.  The gem5 model boots the firmware
 * functionally: ready/heartbeat are set on MCU_CTL.start and mailbox commands
 * are processed synchronously.  This checks the same protocol the RTL
 * firmware implements (PING, HEARTBEAT, GPU_STATUS, CP_STATUS, PREEMPT). */
static int mcu_cmd(u32 op, u32 arg, u32 *out)
{
    AURORA_REG(R_MCU_MBOX_IN) = arg;
    AURORA_REG(R_MCU_MBOX_IN_CTL) = 1u | (op << 8);
    for (u32 i = 0; i < 10000u; i++) {
        const u32 ctl = AURORA_REG(R_MCU_MBOX_OUT_CTL);
        if (ctl & 1u) {
            *out = AURORA_REG(R_MCU_MBOX_OUT);
            AURORA_REG(R_MCU_MBOX_OUT_CTL) = 1u;
            return (ctl & 2u) ? 0 : 1;
        }
    }
    return 0;
}

static int test_mcu_mailbox(void)
{
    u32 v = 0;

    AURORA_REG(R_MCU_CTL) = 2u;           /* hold reset */
    AURORA_REG(R_MCU_RAM_ADDR) = 0;
    AURORA_REG(R_MCU_RAM_DATA) = 0x00000013u;
    AURORA_REG(R_MCU_RAM_WE) = 1u;
    AURORA_REG(R_MCU_CTL) = 1u;           /* boot */

    u32 status = 0;
    for (u32 i = 0; i < 10000u; i++) {
        status = AURORA_REG(R_MCU_STATUS);
        if (status & MCU_STATUS_FW_READY)
            break;
    }
    if (!(status & MCU_STATUS_FW_READY) || (status & MCU_STATUS_TRAP))
        return 0;

    const u32 hb0 = AURORA_REG(R_MCU_HEARTBEAT);
    if (hb0 == 0)
        return 0;

    if (!mcu_cmd(MCU_CMD_PING, 0x12345678u, &v) || v != 0x12345678u)
        return 0;
    const u32 hb1 = AURORA_REG(R_MCU_HEARTBEAT);
    if (hb1 == hb0)
        return 0;
    if (!mcu_cmd(MCU_CMD_HEARTBEAT, 0, &v) ||
        v != AURORA_REG(R_MCU_HEARTBEAT))
        return 0;
    if (!mcu_cmd(MCU_CMD_GPU_STATUS, 0, &v) ||
        v != AURORA_REG(R_STATUS))
        return 0;

    AURORA_REG(R_CP_ENABLE) = 1u;
    if (!mcu_cmd(MCU_CMD_CP_STATUS, 0, &v) || (v & 4u) == 0)
        return 0;

    if (!mcu_cmd(MCU_CMD_PREEMPT, 1u, &v) || v != 1u)
        return 0;
    const u32 context = AURORA_REG(R_MCU_CONTEXT);
    if ((context & 0xffffu) != 1u || (context >> 16) == 0)
        return 0;
    return 1;
}

static void ring_command(u32 off, u32 opcode, u32 flags, u32 size, u64 payload)
{
    *(vu32 *)(unsigned long)(RING_BASE + off) = opcode;
    *(vu32 *)(unsigned long)(RING_BASE + off + 4) = (flags & 0xffffu) | (size << 16);
    write64(RING_BASE + off + 8, payload);
}

static void ring_descriptor(u64 code, u32 code_size, u32 entry, u64 const_addr,
                            u32 const_size, u32 smem, u32 gx, u32 gy, u32 gz,
                            u32 bx, u32 by, u32 bz)
{
    write64(RING_DESC + 0x00, code);
    *(vu32 *)(unsigned long)(RING_DESC + 0x08) = code_size;
    *(vu32 *)(unsigned long)(RING_DESC + 0x0c) = entry;
    write64(RING_DESC + 0x10, const_addr);
    *(vu32 *)(unsigned long)(RING_DESC + 0x18) = const_size;
    *(vu32 *)(unsigned long)(RING_DESC + 0x1c) = smem;
    *(vu32 *)(unsigned long)(RING_DESC + 0x20) = gx;
    *(vu32 *)(unsigned long)(RING_DESC + 0x24) = gy;
    *(vu32 *)(unsigned long)(RING_DESC + 0x28) = gz;
    *(vu32 *)(unsigned long)(RING_DESC + 0x2c) = bx;
    *(vu32 *)(unsigned long)(RING_DESC + 0x30) = by;
    *(vu32 *)(unsigned long)(RING_DESC + 0x34) = bz;
    *(vu32 *)(unsigned long)(RING_DESC + 0x38) = 32;
    *(vu32 *)(unsigned long)(RING_DESC + 0x3c) = 0;
}

static int test_ring(void)
{
    volatile u32 *a = (volatile u32 *)(unsigned long)AISA_DATA_ADDR;
    volatile u32 *b = (volatile u32 *)(unsigned long)(AISA_DATA_ADDR + 0x80);
    volatile u32 *c = (volatile u32 *)(unsigned long)AISA_OUT_ADDR;

    zero_range(AISA_DATA_ADDR, 0x2000);
    copy_words(AISA_CODE_ADDR, vecadd_kernel, VECADD_KERNEL_WORDS);
    for (u32 i = 0; i < 32; i++) {
        a[i] = i + 5;
        b[i] = 3 * i + 1;
        c[i] = 0xdeadbeefu;
    }

    ring_descriptor(AISA_CODE_ADDR, VECADD_KERNEL_WORDS * 4, 0, 0, 0, 0,
                    1, 1, 1, 32, 1, 1);
    ring_command(0x00, 1, 3, 64, RING_DESC);        // DISPATCH
    ring_command(0x10, 7, 0, 0, TIMESTAMP_ADDR);    // TIMESTAMP
    ring_command(0x20, 5, 0, 0, 7);                 // FENCE seq=7

    AURORA_REG(R_CP_CLEAR_FAULT) = 1;
    AURORA_REG(R_CP_IRQ_CLEAR) = 1;
    AURORA_REG(R_CP_ENABLE) = 1;
    AURORA_REG(R_CP_RING_BASE) = RING_BASE;
    AURORA_REG(R_CP_RING_SIZE) = 0x100;
    AURORA_REG(R_CP_FENCE_SEQ_LO) = 7;
    AURORA_REG(R_CP_FENCE_SEQ_HI) = 0;
    AURORA_REG(R_CP_IRQ_MASK) = 7;
    AURORA_REG(R_CP_RING_TAIL) = 0x30;

    u32 status = 0;
    for (u32 i = 0; i < 20000000u; i++) {
        status = AURORA_REG(R_CP_STATUS);
        if (!(status & 1))
            break;
    }
    if (status & 1) {
        uart_puts("TIMEOUT ring dispatch\n");
        return 0;
    }
    if (status & 2) {
        uart_puts("FAIL ring CP fault=");
        uart_hex(AURORA_REG(R_CP_FAULT), 2);
        uart_puts("\n");
        return 0;
    }
    if (AURORA_REG(R_CP_FAULT) != 0) {
        uart_puts("FAIL ring CP fault=");
        uart_hex(AURORA_REG(R_CP_FAULT), 2);
        uart_puts("\n");
        return 0;
    }
    if (AURORA_REG(R_CP_RING_HEAD) != 0x30) {
        uart_puts("FAIL ring head=");
        uart_hex(AURORA_REG(R_CP_RING_HEAD), 4);
        uart_puts("\n");
        return 0;
    }
    if ((AURORA_REG(R_CP_FENCE_ACK_LO) & 0xffffffffu) != 7) {
        uart_puts("FAIL ring fence ack=");
        uart_hex(AURORA_REG(R_CP_FENCE_ACK_LO), 8);
        uart_puts("\n");
        return 0;
    }
    if ((AURORA_REG(R_CP_IRQ_STATUS) & 4) == 0) {
        uart_puts("FAIL ring fence IRQ status=");
        uart_hex(AURORA_REG(R_CP_IRQ_STATUS), 2);
        uart_puts("\n");
        return 0;
    }
    if (read64(TIMESTAMP_ADDR) == 0) {
        uart_puts("FAIL ring timestamp is zero\n");
        return 0;
    }
    for (u32 i = 0; i < 32; i++) {
        if (c[i] != 4 * i + 6) {
            uart_puts("FAIL ring C[");
            uart_hex(i, 2);
            uart_puts("]=");
            uart_hex(c[i], 8);
            uart_puts(" expected ");
            uart_hex(4 * i + 6, 8);
            uart_puts("\n");
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    uart_puts("\nAurora gem5 firmware starting\n");
    const u32 magic = AURORA_REG(R_MAGIC);
    const u32 version = AURORA_REG(R_VERSION);
    uart_puts("magic=");
    uart_hex(magic, 8);
    uart_puts(" version=");
    uart_hex(version, 8);
    uart_puts("\n");
    if (magic != 0x4155524fu) {
        report("probe", 0);
        m5_exit(1);
    }

    report("vecadd-legacy", test_vecadd_legacy());
    report("saxpy-legacy", test_saxpy_legacy());
    report("ring-dispatch", test_ring());
    report("mcu-mailbox", test_mcu_mailbox());

    uart_puts("gpu cycles=");
    uart_hex(read64(0x10040000u + R_GEM5_CYCLES_LO), 16);
    uart_puts(" insts=");
    uart_hex(AURORA_REG(R_GEM5_INSTS_LO), 8);
    uart_puts("\n");

    if (failures) {
        uart_puts("GEM5 SMOKE FAIL (");
        uart_hex(failures, 2);
        uart_puts(" failures)\n");
        m5_exit(1);
    }
    uart_puts("GEM5 SMOKE PASS\n");
    m5_exit(0);
    return 0;
}
