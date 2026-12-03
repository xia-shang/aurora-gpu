
; WRC (write-to-read causality): P: x=1   Q: r1=x; y=1   R: r2=y; r3=x
; The weak outcome is r1=1, r2=1, r3=0: the x=1 release is visible to Q but
; not (yet) to R.
    .text
    .kernel litmus_wrc
    S2R R9, %warpid
    SETP.EQ P0, R9, 0
    @P0 BRA role_p
    SETP.EQ P0, R9, 1
    @P0 BRA role_q
    SETP.EQ P0, R9, 2
    @P0 BRA role_r
    EXIT

role_p:
    MOV R10, 0x1000
    MOV R11, 0
    MOV R2, 1
    STG.REL.GPU [R10], R2

    EXIT

role_q:
    MOV R10, 0x1000
    MOV R11, 0
    LDG.ACQ.GPU R5, [R10]

    MOV R12, 0x1004
    MOV R13, 0
    MOV R2, 1
    STG.REL.GPU [R12], R2
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14], R5
    EXIT

role_r:
    MOV R10, 0x1004
    MOV R11, 0
    LDG.ACQ.GPU R6, [R10]

    MOV R12, 0x1000
    MOV R13, 0
    LDG.RELAXED.GPU R7, [R12]
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14+4], R6
    STG [R14+8], R7
    EXIT
