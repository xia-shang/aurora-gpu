/*
 * Aurora gem5 architecture-gate firmware.
 *
 * Runs every golden vector emitted by gem5/tests/gen_gate_vectors.py through
 * the native gem5 AuroraGPU model and compares the result window against the
 * reference emulator's image.  Exits 0 only if every vector matches.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "aurora_gem5.h"
#include "gate_vectors.h"

static int failures;

static void report(const char *name, int ok)
{
    uart_puts(ok ? "GATE PASS " : "GATE FAIL ");
    uart_puts(name);
    uart_puts("\n");
    if (!ok)
        failures++;
}

static void copy_code64(const unsigned long long *code, unsigned words)
{
    for (unsigned i = 0; i < words; i++)
        write64(AISA_CODE_ADDR + 8 * i, code[i]);
}

static int run_vector(const aurora_gate_vector_t *vec)
{
    /* Clear the whole test scratch window; vectors may rely on zeroes. */
    zero_range(0x1000, 0x2000);
    copy_code64(vec->code, vec->code_words);
    for (unsigned i = 0; i < vec->data_words; i++)
        *(vu32 *)(unsigned long)(vec->data_base + 4 * i) = vec->data[i];

    launch_legacy(AISA_CODE_ADDR, vec->grid, vec->block, 0);
    const u32 status = wait_legacy();
    if (status == 0xffffffffu) {
        uart_puts("GATE TIMEOUT ");
        uart_puts(vec->name);
        uart_puts("\n");
        return 0;
    }
    if (status != STATUS_DONE) {
        uart_puts("GATE FAULT ");
        uart_puts(vec->name);
        uart_puts(" status=");
        uart_hex(status, 8);
        uart_puts(" dbg_pc=");
        uart_hex(AURORA_REG(0x60), 8);
        uart_puts("\n");
        return 0;
    }

    for (unsigned i = 0; i < vec->gold_words; i++) {
        const u32 got = *(vu32 *)(unsigned long)(vec->gold_base + 4 * i);
        if (got != vec->gold[i]) {
            uart_puts("GATE MISMATCH ");
            uart_puts(vec->name);
            uart_puts(" [");
            uart_hex(i, 3);
            uart_puts("] @");
            uart_hex(vec->gold_base + 4 * i, 5);
            uart_puts(" got=");
            uart_hex(got, 8);
            uart_puts(" want=");
            uart_hex(vec->gold[i], 8);
            uart_puts("\n");
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    uart_puts("\nAurora gem5 arch gate\n");
    if (AURORA_REG(R_MAGIC) != 0x4155524fu) {
        uart_puts("GATE FAIL probe: bad magic\n");
        m5_exit(1);
    }

    for (unsigned i = 0; i < AURORA_VECTOR_COUNT; i++) {
        const int ok = run_vector(&AURORA_VECTORS[i]);
        report(AURORA_VECTORS[i].name, ok);
    }

    if (failures) {
        uart_puts("GATE FAIL (");
        uart_hex(failures, 2);
        uart_puts(" vector(s))\n");
        m5_exit(1);
    }
    uart_puts("GATE PASS all ");
    uart_hex(AURORA_VECTOR_COUNT, 2);
    uart_puts(" vectors\n");
    m5_exit(0);
    return 0;
}
