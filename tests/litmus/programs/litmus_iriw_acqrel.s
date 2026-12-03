
; IRIW: P: x=1   Q: y=1   R: r1=x; r2=y   S: r3=y; r4=x
; The weak outcome is the readers disagreeing: r1=1, r2=0, r3=1, r4=0.
    .text
    .kernel litmus_iriw
    S2R R9, %warpid
    SETP.EQ P0, R9, 0
    @P0 BRA role_p
    SETP.EQ P0, R9, 1
    @P0 BRA role_q
    SETP.EQ P0, R9, 2
    @P0 BRA role_r
    SETP.EQ P0, R9, 3
    @P0 BRA role_s
    EXIT

role_p:
    MOV R10, 0x1000
    MOV R11, 0
    MOV R2, 1
    STG.REL.GPU [R10], R2

    EXIT

role_q:
    MOV R10, 0x1004
    MOV R11, 0
    MOV R2, 1
    STG.REL.GPU [R10], R2

    EXIT

role_r:
    MOV R10, 0x1000
    MOV R11, 0
    LDG.ACQ.GPU R5, [R10]

    MOV R12, 0x1004
    MOV R13, 0
    LDG.RELAXED.GPU R6, [R12]
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14], R5
    STG [R14+4], R6
    EXIT

role_s:
    MOV R10, 0x1004
    MOV R11, 0
    LDG.ACQ.GPU R7, [R10]

    MOV R12, 0x1000
    MOV R13, 0
    LDG.RELAXED.GPU R8, [R12]
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14+8], R7
    STG [R14+12], R8
    EXIT
