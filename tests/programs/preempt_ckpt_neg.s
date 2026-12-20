; preempt_ckpt_neg.s -- A2f unsupported-state rejection kernels.
;
; Two independent entry points exercise loud mid-workgroup rejection:
;   0x000 barrier: warp 0 waits at BAR.SYNC while warp 1 runs a long loop;
;                  a preempt request in that state rejects (code 2) and the
;                  released workload completes normally. Output at 0x2400.
;   0x400 atomic:  every lane runs a tight global ATOM.ADD loop; a preempt
;                  request during the active atomic slot rejects (code 1) and
;                  the released workload completes with exact sums. Output at
;                  0x2500.

    .text
    .kernel preempt_ckpt_neg

    S2R R1, %tid.x
    SETP.GE P0, R1, 32
    @P0 BRA warp1_side
    ; ---- warp 0: arrive at the barrier while warp 1 is still working ----
    BAR.SYNC
    BRA neg_done

warp1_side:
    MOV R7, 128
    MOV R8, 1
    MOV R9, 0
bar_loop:
    IADD R9, R9, R7
    ISUB R7, R7, R8
    SETP.GT P1, R7, 0
    @P1 BRA bar_loop
    BAR.SYNC

neg_done:
    SHL R10, R1, 2
    MOV R14, 0x2400
    MOV R15, 0
    IADD R14, R14, R10
    MOV R13, 0xB0
    IADD R13, R13, R1
    STG [R14], R13
    EXIT

    .org 0x400
atomic_kernel:
    S2R R1, %tid.x
    SHL R4, R1, 2
    MOV R2, 0x1200
    MOV R3, 0
    IADD R2, R2, R4
    MOV R5, 4
    MOV R6, 1
atom_loop:
    ATOM.ADD R7, [R2], R6
    ISUB R5, R5, R6
    SETP.GT P0, R5, 0
    @P0 BRA atom_loop
    LDG R8, [R2]
    MOV R10, 0x2500
    MOV R11, 0
    IADD R10, R10, R4
    STG [R10], R8
    EXIT

    .org 0x800
tex_kernel:
    S2R R1, %tid.x
    SHL R2, R1, 4
    MOV R6, 0
    MOV R7, 0
    MOV R3, 0x1000
    TEX R8, R6, R3
    MOV R16, 0x2600
    MOV R17, 0
    IADD R16, R16, R2
    STG [R16], R8
    STG [R16+4], R9
    STG [R16+8], R10
    STG [R16+12], R11
    EXIT

    .org 0xA00
tex_grad_kernel:
    S2R R1, %tid.x
    SHL R2, R1, 4
    MOV R6, 0
    MOV R7, 0
    MOV R8, 0
    MOV R9, 0
    MOV R10, 0
    MOV R11, 0
    MOV R3, 0x1100
    TEX.GRAD R12, R6, R3
    MOV R16, 0x2800
    MOV R17, 0
    IADD R16, R16, R2
    STG [R16], R12
    STG [R16+4], R13
    STG [R16+8], R14
    STG [R16+12], R15
    EXIT
