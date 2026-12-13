; preempt_grid.s -- two independent compute grids for the G7.7 test.
;
; Grid A starts at offset 0 and writes 8 x 32 output words to 0x2000:
;   outA[wg*32 + lane] = wg*37 + wg*32 + lane
; Grid B starts at offset 0x200 (entry PC in its DISPATCH descriptor) and
; writes 6 x 32 words to 0x2400:
;   outB[wg*32 + lane] = wg*53 + wg*32 + lane + 7
;
; The test preempts A at a workgroup boundary, runs B to completion, then
; resumes A, and requires every output word to match the uninterrupted runs.
; Each thread writes exactly one word, so the output region is the complete
; architectural result of each grid.

    .text
    .kernel preempt_grid
kernel_a:
    S2R R1, %tid.x          ; lane
    S2R R2, %ctaid.x        ; workgroup id
    SHL R3, R2, 5           ; wg * 32
    IADD R1, R1, R3         ; flat element index
    SHL R4, R1, 2           ; byte offset
    MOV R6, 0x2000          ; output A base
    MOV R7, 0               ; high 32 bits
    IADD R6, R6, R4
    IMAD R5, R2, 37, R1     ; wg*37 + flat index
    STG [R6], R5
    EXIT

    .org 0x200
kernel_b:
    S2R R1, %tid.x
    S2R R2, %ctaid.x
    SHL R3, R2, 5
    IADD R1, R1, R3
    SHL R4, R1, 2
    MOV R6, 0x2400          ; output B base
    MOV R7, 0
    IADD R6, R6, R4
    IMAD R5, R2, 53, R1     ; wg*53 + flat index
    IADD R5, R5, 7
    STG [R6], R5
    EXIT
