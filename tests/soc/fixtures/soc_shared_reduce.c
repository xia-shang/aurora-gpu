/* SoC V2 matrix row: legacy shared-memory reduction with workgroup barrier.
 *
 * The RV32I firmware copies the AISA kernel to 0x0004_0000, launches one
 * 32-lane workgroup through the legacy MMIO path, and checks that the kernel
 * reduced shared[0..31] to the exact sum 496 in the global result word at
 * 0x0001_4000.  Eight evidence words are published for tests/soc/soc_tb.cpp;
 * the testbench independently re-reads the result word through the debug
 * port.  Bounded polls guard completion.  No new MMIO/ISA feature is used. */
#include "soc_fw_common.h"
#include "shared_reduce_soc_kernel.h"

#define GPU_KERNEL_CODE 0x00040000u
#define SHARED_OUT_ADDR 0x00014000u
#define SHARED_EVIDENCE_ADDR 0x00003500u
#define EXPECTED_SUM 496u
#define LAUNCH_FENCE 0x33u

int main(void) {
    vu32 *ev = (vu32 *)SHARED_EVIDENCE_ADDR;
    vu32 *out = (vu32 *)SHARED_OUT_ADDR;
    vu32 *code = (vu32 *)GPU_KERNEL_CODE;
    u32 i;
    u32 status = 0u;
    u32 fence = 0u;
    u32 sum;
    u32 errors = 0u;

    if (GPU_REG(R_MAGIC) != 0x4155524fu) {
        fail(0x90u, GPU_REG(R_MAGIC));
    }
    uart_puts("shared-reduce: copying kernel\n");
    for (i = 0u; i < SHARED_REDUCE_SOC_KERNEL_WORDS; ++i) {
        code[i] = shared_reduce_soc_kernel[i];
    }
    *out = 0xdeadbeefu;

    GPU_REG(R_CODE_ADDR) = GPU_KERNEL_CODE;
    GPU_REG(R_CONST_ADDR) = 0u;
    GPU_REG(R_GRID) = 1u;
    GPU_REG(R_BLOCK) = 32u;
    GPU_REG(R_ENTRY) = 0u;
    GPU_REG(R_FENCE_SEQ) = LAUNCH_FENCE;
    GPU_REG(R_CONTROL) = 0x3u;
    for (i = 0u; i < 500000u; ++i) {
        status = GPU_REG(R_STATUS);
        if ((status & STATUS_FAULT) != 0u) {
            fail(0x91u, GPU_REG(R_IRQ_STATUS));
        }
        if ((status & STATUS_DONE) != 0u) {
            break;
        }
    }
    if (i >= 500000u) {
        fail(0x92u, status);
    }
    fence = GPU_REG(R_FENCE_ACK);
    if (fence != LAUNCH_FENCE) {
        fail(0x93u, fence);
    }
    sum = *out;
    if (sum != EXPECTED_SUM) {
        fail(0x94u, sum);
    }
    if ((status & 0x2u) == 0u || (status & 0x4u) != 0u) {
        fail(0x95u, status);
    }

    ev[0] = 0x53485244u; /* 'SHRD' */
    ev[1] = sum;
    ev[2] = SHARED_REDUCE_SOC_KERNEL_WORDS;
    ev[3] = fence;
    ev[4] = errors;
    ev[5] = status;
    ev[6] = 0u;
    ev[7] = 0xc0deu;

    uart_puts("SHARED REDUCE OK\n");
    sim_exit(0x600D0000u);
    return 0;
}
