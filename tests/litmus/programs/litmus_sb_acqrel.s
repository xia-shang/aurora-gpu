
; SB (store buffering): P: x=1; r1=y   Q: y=1; r2=x
; The weak outcome is r1=0, r2=0 (each store is still buffered).
    .text
    .kernel litmus_sb
    S2R R9, %warpid
    SETP.EQ P0, R9, 0
    @P0 BRA role_p
    SETP.EQ P0, R9, 1
    @P0 BRA role_q
    EXIT

role_p:
    MOV R10, 0x1000
    MOV R11, 0
    MOV R2, 1
    STG.REL.GPU [R10], R2

    MOV R12, 0x1004
    MOV R13, 0
    LDG.ACQ.GPU R5, [R12]
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14], R5
    EXIT

role_q:
    MOV R10, 0x1004
    MOV R11, 0
    MOV R2, 1
    STG.REL.GPU [R10], R2

    MOV R12, 0x1000
    MOV R13, 0
    LDG.ACQ.GPU R6, [R12]
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14+4], R6
    EXIT
