; preempt_grid_soc.s -- two independent compute grids for the SoC V2
; workgroup-boundary preemption/context-restore matrix row.
;
; Grid A starts at entry offset 0 and writes 8 x 32 output words to 0x18000:
;   outA[wg*32 + lane] = wg*37 + wg*32 + lane
; Grid B starts at entry offset 0x200 and writes 6 x 32 words to 0x18800:
;   outB[wg*32 + lane] = wg*53 + wg*32 + lane + 7
;
; The SoC firmware runs both grids on separate hardware CP contexts, pauses A
; at a workgroup boundary, runs B to completion, then resumes A and checks the
; complete output regions against the same golden formula used by the
; testbench.

    .text
    .kernel preempt_grid_soc
kernel_a:
    S2R R1, %tid.x
    S2R R2, %ctaid.x
    SHL R3, R2, 5
    IADD R1, R1, R3
    SHL R4, R1, 2
    MOV R6, 0x18000
    MOV R7, 0
    IADD R6, R6, R4
    IMAD R5, R2, 37, R1
    STG [R6], R5
    EXIT

    .org 0x200
kernel_b:
    S2R R1, %tid.x
    S2R R2, %ctaid.x
    SHL R3, R2, 5
    IADD R1, R1, R3
    SHL R4, R1, 2
    MOV R6, 0x18800
    MOV R7, 0
    IADD R6, R6, R4
    IMAD R5, R2, 53, R1
    IADD R5, R5, 7
    STG [R6], R5
    EXIT
