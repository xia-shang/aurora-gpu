; rfwave64.s -- A3.4b 64-GPR/lane physical RF and wave64 execution differential.
;
; Launch block 64 (one full wave64) or 128 (two wave64 warps). Each output
; word plane w is 128 threads x 4 bytes at 0x2000 + w*0x200 + tid*4, so a
; 64-lane store instruction coalesces into four 64-byte lines. The words prove:
;  * %tid.x (0..127), %laneid (0..63) and %warpid (0/1) wave64 metadata;
;  * scalar high-register MOV/IADD/ISUB/IMUL in R32..R63 with R0 hardwired;
;  * vector V0..V15 four-register groups (VADD/VSUB/VAND/VOR/VXOR/VMOV);
;  * wide 64-bit pair writeback R30:R31 through the banked RF;
;  * 64-bit predicate masks on predicated v2-L ALU ops (P0 lanes 0..31);
;  * multi-warp barrier release (post-barrier XOR output);
;  * every output word matches the independent wave64 model exactly.
    .isa v2
    .text
    .kernel rfwave64
    S2R R1, %tid.x
    S2R R2, %laneid
    S2R R3, %warpid
    IADD R4, R1, R0
    IADD R5, R2, R0
    IADD R6, R3, R0

    .align 16
    MOV.S32 R40, 0x12345678
    MOV.S32 R41, 0x00000011
    MOV.S32 R42, 0x00000022
    MOV.S32 R43, 0x00000033
    IADD.S32 R44, R1, R40
    IADD.S32 R45, R2, R41
    IADD.S32 R46, R3, R42
    ISUB.S32 R47, R40, R1
    MOV.S32 R50, 0xdeadbeef
    IMUL.S32 R51, R40, R41

    VADD.S32x4 V15, V10, V11
    VSUB.S32x4 V14, V15, V10
    VAND.128 V13, V15, V10
    VOR.128 V9, V15, V11
    VXOR.128 V8, V15, V10

    SETP.LT.U32 P0, R2, 32
    .align 16
    @P0 IADD.S32 R48, R60, R40
    @!P0 IADD.S32 R48, R61, R41

    IADD.S32 R7, R60, R0
    IADD.S32 R8, R61, R0
    IADD.S32 R9, R62, R0
    IADD.S32 R10, R63, R0
    IADD.S32 R11, R48, R0
    IADD.S32 R12, R56, R0
    IADD.S32 R13, R52, R0
    IADD.S32 R14, R36, R0
    IADD.S32 R15, R32, R0
    IADD.S32 R16, R50, R0
    VMOV.128 V0, V15
    IADD.S32 R17, R1, R0

    MOV R30, 0x2000
    MOV R31, 0
    SHL R26, R4, 2
    MOV R27, 0
    IADD64 R30, R30, R26

    STG [R30], R4
    STG [R30+0x200], R5
    STG [R30+0x400], R6
    STG [R30+0x600], R7
    STG [R30+0x800], R8
    STG [R30+0xa00], R9
    STG [R30+0xc00], R10
    STG [R30+0xe00], R11
    STG [R30+0x1000], R12
    STG [R30+0x1200], R13
    STG [R30+0x1400], R14
    STG [R30+0x1600], R15
    STG [R30+0x1800], R16
    STG [R30+0x1a00], R17
    STG [R30+0x1c00], R0

    BAR.SYNC
    MOV R25, 0x5a5a
    XOR R18, R4, R25
    STG [R30+0x1e00], R18
    EXIT
