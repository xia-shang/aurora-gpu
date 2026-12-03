; isa_v2_loop_break.s -- gem5 arch-gate vector for PBREAK reconvergence.
;
; Every lane loops until its own limit (2 + (laneid & 3)) and then executes
; @P2 PBREAK.  Broken lanes wait at the region's BSYNC; the remaining lanes
; keep iterating and execute a uniform back-edge.  When the last lane breaks,
; the region reconverges and every lane continues after the BSYNC with the
; full mask restored.
;
; Per-lane results (all at 0x2000 + 4*laneid):
;   0x2000  final counter = 2 + (laneid & 3)
;   0x2080  sum of 0..counter-1
;   0x2100  %lanemask after reconvergence = 0xffffffff
;
; The expected image is produced by the reference emulator.
    .text
    .kernel isa_v2_loop_break

    S2R R1, %laneid
    AND R2, R1, 3
    IADD R6, R2, 2             ; per-lane limit 2..5
    MOV R5, 0                  ; i
    MOV R7, 0                  ; sum

    BSSY loop_done
loop:
    SETP.GE P2, R5, R6
    @P2 PBREAK                 ; this lane leaves the region
    IADD R7, R7, R5
    IADD R5, R5, 1
    BRA loop                   ; uniform over the remaining lanes
loop_done:
    BSYNC

    SHL R3, R1, 2
    MOV R10, 0x2000
    MOV R11, 0
    LEA.64 R12, R10, R3
    STG [R12], R5
    STG [R12+0x80], R7
    S2R R8, %lanemask
    STG [R12+0x100], R8
    EXIT
