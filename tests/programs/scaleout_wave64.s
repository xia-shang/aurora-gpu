; scaleout_wave64.s -- A3.4c wave64 execution differential.
; Launch block 64 (one wave64) or 128 (two wave64 warps). Outputs:
;   0x2000 + tid*4:       %tid.x
;   0x2200 + tid*4:       %laneid
;   0x2400 + tid*4:       %warpid
;   0x2600 + tid*4:       predicated v2-L ALU result
;   0x2800 + tid*4:       divergent BSSY/BSYNC result
;   0x2a00 + tid*4:       %lanemask
;   0x2c00 + tid*4:       subgroup shuffle / reduction result
;   0x2e00/3000/3200/3400 + tid*4: v2-L VLD.128 result planes
;   0x3600 + tid*4:       barrier-reconverged XOR result
    .isa v2
    .text
    .kernel scaleout_wave64
    S2R R1, %tid.x
    S2R R2, %laneid
    S2R R3, %warpid
    MOV R30, 0x2000
    MOV R31, 0
    SHL R24, R1, 2
    MOV R25, 0
    IADD64 R30, R30, R24

    STG [R30], R1
    STG [R30+0x200], R2
    STG [R30+0x400], R3

    ; Predicated v2-L scalar ALU across all 64 lanes.
    SETP.LT.U32 P0, R2, 32
    .align 16
    MOV.S32 R40, 0x100
    .align 16
    MOV.S32 R41, 7
    .align 16
    @P0  IADD.S32 R42, R40, R1
    @!P0 IADD.S32 R42, R41, R2
    IADD.S32 R4, R42, R0
    STG [R30+0x600], R4

    ; Divergent region: even/odd lanes add different values then reconverge.
    AND R5, R2, 1
    MOV R6, 0
    BSSY div_join
    SETP.EQ P1, R5, 0
    @P1 BRA div_even
    IADD R6, R6, 0x22
    BRA div_join
div_even:
    IADD R6, R6, 0x11
div_join:
    BSYNC
    STG [R30+0x800], R6
    S2R R7, %lanemask
    STG [R30+0xa00], R7

    ; Subgroup shuffle xor + redux add (64-lane warp metadata/control).
    MOV R8, 1
    SHFL.XOR R9, R8, 1
    SHFL.IDX R10, R1, 0
    REDUX.ADD UR1, R8
    MOV R11, UR1
    IADD R12, R9, R10
    IADD R12, R12, R11
    STG [R30+0xc00], R12

    ; v2-L 128-bit vector store/load via global memory (per-lane distinct).
    ; V0 aliases R0..R3 = [0, tid, laneid, warpid]; V4 aliases R16..R19.
    MOV R20, 0x4000
    MOV R21, 0
    SHL R22, R1, 4
    MOV R23, 0
    IADD64 R20, R20, R22
    .align 16
    VMOV.128 V0, V0
    .align 16
    VST.128 [R20], V0
    .align 16
    VLD.128 V4, [R20]
    STG [R30+0xe00], R16
    STG [R30+0x1000], R17
    STG [R30+0x1200], R18
    STG [R30+0x1400], R19

    BAR.SYNC
    MOV R20, 0x5a5a
    XOR R21, R1, R20
    STG [R30+0x1600], R21
    EXIT
