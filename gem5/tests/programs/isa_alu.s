; isa_alu.s -- gem5 arch-gate instruction vector for the AISA ALU class.
;
; One thread (block 1) writes 32 deterministic results to 0x2000.
; The expected image is produced by sw/aurora_asm/emu.py; nothing here is
; hand-computed.
    .text
    .kernel isa_alu

    MOV R10, 0x2000
    MOV R11, 0
    MOV R1, 7
    MOV R2, 3

    IADD R3, R1, R2
    STG [R10], R3
    IADD R10, R10, 4

    IADD R3, R1, 100
    STG [R10], R3
    IADD R10, R10, 4

    ISUB R3, R1, R2
    STG [R10], R3
    IADD R10, R10, 4

    IMUL R3, R1, R2
    STG [R10], R3
    IADD R10, R10, 4

    IMAD R3, R1, R2, R1
    STG [R10], R3
    IADD R10, R10, 4

    AND R3, R1, R2
    STG [R10], R3
    IADD R10, R10, 4

    OR R3, R1, R2
    STG [R10], R3
    IADD R10, R10, 4

    XOR R3, R1, R2
    STG [R10], R3
    IADD R10, R10, 4

    SHL R3, R1, 2
    STG [R10], R3
    IADD R10, R10, 4

    SHR R3, R1, 1
    STG [R10], R3
    IADD R10, R10, 4

    SAR R3, R1, 1
    STG [R10], R3
    IADD R10, R10, 4

    MIN R3, R1, R2
    STG [R10], R3
    IADD R10, R10, 4

    MAX R3, R1, R2
    STG [R10], R3
    IADD R10, R10, 4

    MOV R4, -5
    IABS R3, R4
    STG [R10], R3
    IADD R10, R10, 4

    POPC R3, R1
    STG [R10], R3
    IADD R10, R10, 4

    CLZ R3, R1
    STG [R10], R3
    IADD R10, R10, 4

    BREV R3, R1
    STG [R10], R3
    IADD R10, R10, 4

    SEXT.U8 R3, R4
    STG [R10], R3
    IADD R10, R10, 4

    SEXT.S8 R3, R4
    STG [R10], R3
    IADD R10, R10, 4

    SHF R3, R1, R2, R2
    STG [R10], R3
    IADD R10, R10, 4

    LOP3 R3, R1, R2, R1, 0x96
    STG [R10], R3
    IADD R10, R10, 4

    MOV R6, 1
    MOV R7, 0
    IMAD.WIDE R4, R1, R2, R6
    STG [R10], R4
    IADD R10, R10, 4
    STG [R10], R5
    IADD R10, R10, 4

    MOV R8, 2
    MOV R9, 0
    IADD64 R4, R6, R8
    STG [R10], R4
    IADD R10, R10, 4
    STG [R10], R5
    IADD R10, R10, 4

    ISUB64 R4, R8, R6
    STG [R10], R4
    IADD R10, R10, 4
    STG [R10], R5
    IADD R10, R10, 4

    SETP.EQ64 P0, R6, R8
    @P0 STG [R10], R1
    IADD R10, R10, 4

    SETP.LT P1, R1, R2
    R2P P2, R1
    P2R R3, P2
    STG [R10], R3
    IADD R10, R10, 4

    NOT R3, R1
    STG [R10], R3
    IADD R10, R10, 4

    BMSK R3, R1
    STG [R10], R3
    IADD R10, R10, 4

    EXIT
