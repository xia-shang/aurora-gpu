
; LB (load buffering): P: r1=x; y=1   Q: r2=y; x=1
; The weak outcome is r1=1, r2=1 (each load is satisfied by the other
; thread's later store).
    .text
    .kernel litmus_lb
    S2R R9, %warpid
    SETP.EQ P0, R9, 0
    @P0 BRA role_p
    SETP.EQ P0, R9, 1
    @P0 BRA role_q
    EXIT

role_p:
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

role_q:
    MOV R10, 0x1004
    MOV R11, 0
    LDG.ACQ.GPU R6, [R10]

    MOV R12, 0x1000
    MOV R13, 0
    MOV R2, 1
    STG.REL.GPU [R12], R2
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14+4], R6
    EXIT
