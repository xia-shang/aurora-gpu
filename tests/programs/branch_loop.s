; branch_loop.s -- AISA v1 countdown loop
;
; Launch: grid (1,1,1), block (1,1,1).
; Counts down from 100 to 1, accumulating the values, then stores the sum to
; global memory 0x1000.
;
; Expected result: memory[0x1000] = 100 + 99 + ... + 1 = 5050.

    .text
    .kernel branch_loop

    MOV R1, 100             ; countdown value
    MOV R2, 0               ; accumulator
loop:
    IADD R2, R2, R1
    IADD R1, R1, -1
    SETP.GT P0, R1, R0      ; continue while R1 > 0
    @P0 BRA loop
    MOV R6, 0x1000
    MOV R7, 0
    STG [R6], R2            ; store 5050
    EXIT
