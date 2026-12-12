/*
 * Aurora gem5 timing-measurement firmware.
 *
 * Runs a generated kernel set through the native gem5 AuroraGPU model, one
 * legacy launch each, and prints the per-kernel timing diagnostics from the
 * gem5-only MMIO window.  The default include is the calibration fit set
 * (timing_vectors.h); the held-out validation build compiles the same source
 * with -DAURORA_VECTOR_HEADER='"holdout_vectors.h"'.
 *
 *   TIMING <name> cycles=N insts=N alu=N fp=N lsu=N ctrl=N mma=N
 *          gmem=N glines=N ghits=N gmisses=N gwords=N gwide=N
 *          smem=N slines=N swords=N barriers=N code_lines=N
 *          ifetch=N ihits=N imisses=N fetch_cycles=N sbanks=N sconf=N
 *          gatomic=N greq=N grhit=N grmiss=N grstore=N
 *          mem_stall=N gem5_miss=N rtl_active=N rtl_total=N
 *
 * The report script compares ``cycles`` with the RTL kernel-active number
 * (recorded in timing_baseline.json for the fit set, measured live for the
 * held-out set).  This firmware is a measurement harness, not a correctness
 * gate: the arch gate owns result-window equality.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "aurora_gem5.h"

#ifndef AURORA_VECTOR_HEADER
#define AURORA_VECTOR_HEADER "timing_vectors.h"
#endif
#include AURORA_VECTOR_HEADER

static int failures;

static void uart_dec(u64 value)
{
    char buf[24];
    int n = 0;
    if (value == 0) {
        uart_putc('0');
        return;
    }
    while (value && n < (int)sizeof(buf)) {
        buf[n++] = (char)('0' + (value % 10));
        value /= 10;
    }
    while (n--)
        uart_putc(buf[n]);
}

static void kv(const char *key, u64 value)
{
    uart_putc(' ');
    uart_puts(key);
    uart_putc('=');
    uart_dec(value);
}

static u64 reg64(u32 lo)
{
    const vu32 *base = (vu32 *)(unsigned long)AURORA_BASE;
    return (u64)base[lo / 4] | ((u64)base[(lo + 4) / 4] << 32);
}

static void copy_code64(const unsigned long long *code, unsigned words)
{
    for (unsigned i = 0; i < words; i++)
        write64(AISA_CODE_ADDR + 8 * i, code[i]);
}

static const char *timing_mode_name(void)
{
    switch (AURORA_REG(R_GEM5_TIMING_MODE) & 3u) {
      case 0: return "functional";
      case 1: return "analytical";
      case 2: return "calibrated";
      case 3: return "queued";
      default: return "unknown";
    }
}

static int run_vector(const aurora_timing_vector_t *vec)
{
    zero_range(0x1000, 0x2000);
    copy_code64(vec->code, vec->code_words);
    for (unsigned i = 0; i < vec->data_words; i++)
        *(vu32 *)(unsigned long)(0x1000 + 4 * i) = vec->data[i];

    launch_legacy(AISA_CODE_ADDR, vec->grid, vec->block, 0);
    const u32 status = wait_legacy();
    if (status != STATUS_DONE) {
        uart_puts("TIMING FAIL ");
        uart_puts(vec->name);
        uart_puts(" status=");
        uart_hex(status, 8);
        uart_puts(" fault=");
        uart_hex(AURORA_REG(0x1b4), 2);
        uart_puts("\n");
        return 0;
    }

    uart_puts("TIMING ");
    uart_puts(vec->name);
    kv("cycles", reg64(R_GEM5_LAST_CYCLES_LO));
    kv("insts", reg64(R_GEM5_LAST_INSTS_LO));
    kv("alu", AURORA_REG(0x43c));
    kv("fp", AURORA_REG(0x440));
    kv("lsu", AURORA_REG(0x444));
    kv("ctrl", AURORA_REG(0x448));
    kv("mma", AURORA_REG(0x44c));
    kv("gmem", AURORA_REG(0x450));
    kv("glines", AURORA_REG(0x454));
    kv("ghits", AURORA_REG(0x458));
    kv("gmisses", AURORA_REG(0x45c));
    kv("gwords", AURORA_REG(0x460));
    kv("gwide", AURORA_REG(0x468));
    kv("gload", AURORA_REG(0x494));
    kv("gstore", AURORA_REG(0x498));
    kv("smem", AURORA_REG(0x46c));
    kv("slines", AURORA_REG(0x470));
    kv("swords", AURORA_REG(0x474));
    kv("barriers", AURORA_REG(0x478));
    kv("code_lines", AURORA_REG(0x47c));
    kv("ifetch", AURORA_REG(0x49c));
    kv("ihits", AURORA_REG(0x4a0));
    kv("imisses", AURORA_REG(0x4a4));
    kv("fetch_cycles", AURORA_REG(0x4a8));
    kv("sbanks", AURORA_REG(0x4ac));
    kv("sconf", AURORA_REG(0x4b0));
    kv("gatomic", AURORA_REG(0x4b4));
    kv("greq", AURORA_REG(0x4b8));
    kv("grhit", AURORA_REG(0x4bc));
    kv("grmiss", AURORA_REG(0x4c0));
    kv("grstore", AURORA_REG(0x4c4));
    kv("mem_stall", reg64(R_GEM5_LAST_MEM_STALL_LO));
    kv("gem5_miss", reg64(R_GEM5_LAST_GEM5_MISS_LO));
    kv("rtl_active", vec->rtl_active_cycles);
    kv("rtl_total", vec->rtl_total_cycles);
    uart_puts("\n");
    return 1;
}

int main(void)
{
    uart_puts("\nAurora gem5 timing calibration (");
    uart_puts(timing_mode_name());
    uart_puts(" mode)\n");
    if (AURORA_REG(R_MAGIC) != 0x4155524fu) {
        uart_puts("TIMING FAIL probe: bad magic\n");
        m5_exit(1);
    }

    for (unsigned i = 0; i < AURORA_TIMING_VECTOR_COUNT; i++) {
        if (!run_vector(&AURORA_TIMING_VECTORS[i]))
            failures++;
    }

    if (failures) {
        uart_puts("TIMING FAIL (");
        uart_hex(failures, 2);
        uart_puts(" kernel(s))\n");
        m5_exit(1);
    }
    uart_puts("TIMING PASS all ");
    uart_hex(AURORA_TIMING_VECTOR_COUNT, 2);
    uart_puts(" kernels\n");
    m5_exit(0);
    return 0;
}
