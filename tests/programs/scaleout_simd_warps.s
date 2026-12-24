; scaleout_simd_warps.s -- A3.4c multi-warp physical slice differential.
; Launch grid (1,1,1), block (128,1,1): four wave32 warps interleaved across
; two physical scheduler slices (two resident warps per slice). Each thread
; writes its id to shared memory, synchronizes the whole workgroup across
; slices, then reads its neighbour's word. Outputs at 0x1000 + tid*4:
;   (tid + 7) + (tid ^ 1) + 3.
    .text
    .kernel scaleout_simd_warps

    S2R R1, %tid.x
    SHL R4, R1, 2
    STS [R4+0], R1
    IADD R2, R1, 7
    IADD R3, R1, 11
    IADD R5, R2, R3
    MOV R6, R5
    XOR R7, R1, 1
    SHL R8, R7, 2
    BAR.SYNC
    LDS R9, [R8+0]
    IADD R10, R6, R9
    MOV R12, 0x1000
    MOV R13, 0
    IADD R12, R12, R4
    STG [R12], R10
    EXIT
