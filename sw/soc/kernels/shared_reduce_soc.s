; shared_reduce_soc.s -- SoC V2 matrix shared-memory reduction kernel.
;
; Launch: grid (1,1,1), block (32,1,1).
; Each lane writes its lane id to shared memory, synchronizes with BAR.SYNC,
; sums all 32 shared words, and lane 0 stores the total (496) to the global
; result word at 0x0001_4000. This exercises the local shared-memory path and
; workgroup barrier in the full-system SoC without touching the AXI aperture.
    .text
    .kernel shared_reduce_soc

    S2R R1, %tid.x          ; lane id / value
    SHL R4, R1, 2           ; shared byte offset
    STS [R4+0], R1          ; shared[lane] = lane id
    BAR.SYNC

    MOV R10, 0              ; sum
    MOV R11, 0              ; i
    MOV R12, 32             ; count
loop:
    SHL R13, R11, 2
    LDS R14, [R13+0]
    IADD R10, R10, R14
    IADD R11, R11, 1
    SETP.LT P0, R11, R12
    @P0 BRA loop

    SETP.EQ P1, R1, R0      ; P1 = (laneid == 0)
    MOV R6, 0x14000         ; global result word
    MOV R7, 0
    @P1 STG [R6], R10       ; only lane 0 stores the reduction
    EXIT
