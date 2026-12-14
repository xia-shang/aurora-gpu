; sched_grid.s -- two independent compute grids for the A2 firmware scheduler.
;
; Grid A (entry offset 0) writes 64 x 32 output words to 0x10000:
;   outA[wg*32 + lane] = wg*37 + wg*32 + lane
; Grid B (entry offset 0x200) writes 16 x 32 output words to 0x18000:
;   outB[wg*32 + lane] = wg*53 + wg*32 + lane + 7
;
; Each thread writes exactly one word. The larger grids keep a compute grid
; running long enough for the firmware mailbox preemption request to arrive
; while it is mid-grid, without changing the compute datapath.

    .text
    .kernel sched_grid
kernel_a:
    S2R R1, %tid.x          ; lane
    S2R R2, %ctaid.x        ; workgroup id
    SHL R3, R2, 5           ; wg * 32
    IADD R1, R1, R3         ; flat element index
    SHL R4, R1, 2           ; byte offset
    MOV R6, 0x10000         ; output A base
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
    MOV R6, 0x18000         ; output B base
    MOV R7, 0
    IADD R6, R6, R4
    IMAD R5, R2, 53, R1
    IADD R5, R5, 7
    STG [R6], R5
    EXIT
