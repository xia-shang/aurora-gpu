; g3_warp_dual.s -- G3.1 two-warp issue/scoreboard microbenchmark.
;
; Launch: grid (1,1,1), block (64,1,1) -> two resident warps on the CU.
; Every thread loads A[tid] (a global load with a dependency), computes an
; independent integer value while the load is outstanding, then stores the sum
; to C[tid]. The system runner checks C[i] = 2*i + 3 and that the per-warp
; scoreboard saw one outstanding memory instruction at a time.
;
;   A at 0x1000: 64 x int32, A[i] = i
;   C at 0x2000: 64 x int32, C[i] = A[i] + (i + 3)

    .text
    .kernel g3_warp_dual

    S2R R1, %tid.x
    SHL R2, R1, 2

    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]            ; dependent global load

    ; Independent work while the load is in flight.
    MOV R7, 3
    IADD R7, R7, R1

    IADD R6, R6, R7

    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6
    EXIT

    .data
    .org 0x1000
A:
    .word 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    .word 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    .word 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47
    .word 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
