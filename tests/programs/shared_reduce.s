; shared_reduce.s -- AISA v1 shared-memory reduction with a workgroup barrier
;
; Launch: grid (1,1,1), block (32,1,1).
; Each lane writes its lane id (0..31) to shared memory at offset lane*4,
; waits on BAR.SYNC, then lane 0 sums all 32 shared words and stores the total
; to global memory 0x2000.
;
; Expected result: memory[0x2000] = sum(0..31) = 496.
;
; The summation loop is executed by every lane (control flow must stay
; warp-uniform in AISA v1); the final store is predicated with @P1 so only
; lane 0 writes.

    .text
    .kernel shared_reduce

    S2R R1, %tid.x          ; lane id / value
    SHL R4, R1, 2           ; shared byte offset
    STS [R4+0], R1          ; shared[lane] = lane id
    BAR.SYNC

    MOV R10, 0              ; sum
    MOV R11, 0              ; i
    MOV R12, 32             ; N
loop:
    SHL R13, R11, 2
    LDS R14, [R13+0]
    IADD R10, R10, R14
    IADD R11, R11, 1
    SETP.LT P0, R11, R12
    @P0 BRA loop

    SETP.EQ P1, R1, R0      ; P1 = (laneid == 0)
    MOV R6, 0x2000
    MOV R7, 0
    @P1 STG [R6], R10       ; only lane 0 stores the reduction
    EXIT
