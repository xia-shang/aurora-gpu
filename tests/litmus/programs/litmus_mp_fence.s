
; MP (message passing): P: x=1; flag=1   Q: r1=flag; r2=x
; The weak outcome is r1=1, r2=0 (the flag is observed before the data).
    .text
    .kernel litmus_mp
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
    STG.RELAXED.GPU [R10], R2
    MEMBAR.ACQ_REL.GPU
    MOV R12, 0x1004
    MOV R13, 0
    STG [R12], R2
    EXIT

role_q:
    MOV R10, 0x1004
    MOV R11, 0
    LDG R5, [R10]
    MEMBAR.ACQ_REL.GPU
    MOV R12, 0x1000
    MOV R13, 0
    LDG.RELAXED.GPU R6, [R12]
    MOV R14, 0x2000
    MOV R15, 0
        STG [R14], R5
        STG [R14+4], R6
    EXIT
