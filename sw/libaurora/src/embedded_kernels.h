/*
 * Pre-assembled AISA kernels embedded so that aurora_run and the integration
 * test can run a vector add without invoking the Python assembler.
 *
 * Generated from tests/programs/vecadd.s (16 instructions, 128 bytes):
 *
 *   S2R R1, %tid.x ; SHL R2,R1,2 ; loads A[i] (0x1000) and B[i] (0x1080)
 *   IADD R6,R6,R7 ; STG [0x2000 + R2], R6 ; EXIT
 *
 * Launch: grid=1, block=32, const=0, entry=0.
 * Inputs: A[i]=i at 0x1000, B[i] at 0x1080.  Output: C[i] at 0x2000.
 */
#ifndef AURORA_EMBEDDED_KERNELS_H
#define AURORA_EMBEDDED_KERNELS_H

#include <stddef.h>
#include <stdint.h>

static const uint64_t aurora_vecadd_code[] = {
    0x4040080000000200ULL, /*  0: S2R R1, %tid.x */
    0x09c0102000000200ULL, /*  1: SHL R2, R1, 2 */
    0x4800200000100000ULL, /*  2: MOV R4, 0x1000 */
    0x4800280000000000ULL, /*  3: MOV R5, 0 */
    0x0000208100000000ULL, /*  4: IADD R4, R4, R2 */
    0x2000308000000080ULL, /*  5: LDG R6, [R4] */
    0x4800400000108000ULL, /*  6: MOV R8, 0x1080 */
    0x4800480000000000ULL, /*  7: MOV R9, 0 */
    0x0000410100000000ULL, /*  8: IADD R8, R8, R2 */
    0x2000390000000080ULL, /*  9: LDG R7, [R8] */
    0x000030c380000000ULL, /* 10: IADD R6, R6, R7 */
    0x4800500000200000ULL, /* 11: MOV R10, 0x2000 */
    0x4800580000000000ULL, /* 12: MOV R11, 0 */
    0x0000514100000000ULL, /* 13: IADD R10, R10, R2 */
    0x2040014300000080ULL, /* 14: STG [R10], R6 */
    0x30c0000000000000ULL, /* 15: EXIT */
};

#define AURORA_VECADD_CODE_BYTES (sizeof(aurora_vecadd_code))

#endif /* AURORA_EMBEDDED_KERNELS_H */
