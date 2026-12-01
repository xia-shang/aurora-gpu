; atomic_sum.s -- AISA v1 atomics end-to-end kernel (global ATOM/RED + shared ATOMS)
;
; Launch: grid (1,1,1), block (32,1,1)  (one warp, all 32 lanes active).
;
; Phases:
;   1. Global  ATOM.ADD: every lane increments one global counter and keeps
;      the returned old value.  The LSU serialises lanes 0..31, so the old
;      values are 0..31 and the counter ends at 32.
;   2. Shared  ATOMS.ADD: every lane increments shared word 0, keeps the old
;      value, then (after BAR.SYNC) lane 0 reads the shared counter back.
;   3. Global  ATOM.CAS: lane 0 succeeds with expected=32, lane 1 fails with
;      expected=32 after lane 0 changed the word to 100.
;   4. Global  RED.ADD: all 32 lanes reduce into a second counter (5 -> 37).
;      RED returns no value.
;   5. Global  lane-0 MIN/MAX/AND/OR/XOR/EXCH exercise the remaining RMW ops.
;
; Data layout (flat image):
;   0x1000 CNT     u32 = 0       (global ATOM.ADD counter)
;   0x1004 MISC    u32 = 10      (lane-0 MIN/MAX/AND/OR/XOR/EXCH counter)
;   0x1008 REDCNT  u32 = 5       (RED.ADD counter)
;   0x2000 u32 = 32              CNT after ATOM.ADD
;   0x2004 u32 = 32              shared counter after ATOMS.ADD
;   0x2008 u32 = 100             CNT after CAS success/failure
;   0x200c u32 = 37              REDCNT after RED.ADD
;   0x2010 u32 = 0x1234          MISC after EXCH
;   0x2100..0x217f               32 ATOM.ADD old values (0..31)
;   0x2200..0x227f               32 ATOMS.ADD old values (0..31)
;   0x2300 u32 = 32              CAS success old value
;   0x2304 u32 = 100             CAS failure old value
;   0x2400..0x2414               MIN/MAX/AND/OR/XOR/EXCH old values
;                                (10,3,9,8,13,10)
;
; All lanes run the same instruction stream; the only divergence is lane
; predication (@P1 = lane 0, @P2 = lane 1), which AISA v1 supports.

    .text
    .kernel atomic_sum

    S2R R1, %tid.x          ; lane id
    SHL R2, R1, 2           ; lane byte offset
    SETP.EQ P1, R1, R0      ; P1 = (lane == 0)

    ; ---------------------------------------------------------------- phase 1
    MOV R6, CNT
    MOV R7, 0
    MOV R8, 1
    ATOM.ADD R9, [R6], R8   ; R9 = old CNT, CNT = old + 1

    MOV R6, 0x2100
    IADD R6, R6, R2
    MOV R7, 0
    STG [R6], R9            ; old[lane] = R9

    MOV R6, CNT
    MOV R7, 0
    LDG R10, [R6]           ; every lane reads the final counter
    MOV R6, 0x2000
    MOV R7, 0
    @P1 STG [R6], R10       ; lane 0 records it

    ; ---------------------------------------------------------------- phase 2
    MOV R4, 0               ; shared counter at offset 0
    MOV R8, 1
    ATOMS.ADD R9, [R4], R8  ; R9 = old shared value

    MOV R5, 0x100
    IADD R5, R5, R2
    STS [R5], R9            ; shared old[lane] = R9
    BAR.SYNC

    LDS R10, [R0]           ; lane 0 reads shared[0] (= 32)
    MOV R6, 0x2004
    MOV R7, 0
    @P1 STG [R6], R10

    LDS R10, [R5]           ; copy this lane's shared old value out
    MOV R6, 0x2200
    IADD R6, R6, R2
    MOV R7, 0
    STG [R6], R10

    ; ---------------------------------------------------------------- phase 3
    MOV R12, 1
    SETP.EQ P2, R1, R12     ; P2 = (lane == 1)

    ; CAS success on lane 0: CNT == 32 -> 100, returns 32.
    MOV R6, CNT
    MOV R7, 0
    MOV R8, 100
    MOV R12, 32
    @P1 ATOM.CAS R9, [R6], R8, R12
    MOV R6, 0x2300
    MOV R7, 0
    @P1 STG [R6], R9

    ; CAS failure on lane 1: CNT is already 100, expected 32 -> no update.
    MOV R6, CNT
    MOV R7, 0
    MOV R8, 200
    MOV R12, 32
    @P2 ATOM.CAS R9, [R6], R8, R12
    MOV R6, 0x2304
    MOV R7, 0
    @P2 STG [R6], R9

    MOV R6, CNT
    MOV R7, 0
    LDG R10, [R6]
    MOV R6, 0x2008
    MOV R7, 0
    @P1 STG [R6], R10       ; CNT is still 100

    ; ---------------------------------------------------------------- phase 4
    MOV R6, REDCNT
    MOV R7, 0
    MOV R8, 1
    RED.ADD [R6], R8        ; no return value; 32 lanes add 1 (5 -> 37)
    MOV R6, REDCNT
    MOV R7, 0
    LDG R10, [R6]
    MOV R6, 0x200c
    MOV R7, 0
    @P1 STG [R6], R10

    ; ---------------------------------------------------------------- phase 5
    ; Lane-0 only so the sequence, and therefore the returned old values, is
    ; deterministic.  MISC starts at 10.
    MOV R6, MISC
    MOV R7, 0
    MOV R8, 3
    @P1 ATOM.MIN R9, [R6], R8
    MOV R6, 0x2400
    MOV R7, 0
    @P1 STG [R6], R9        ; old = 10

    MOV R6, MISC
    MOV R7, 0
    MOV R8, 9
    @P1 ATOM.MAX R9, [R6], R8
    MOV R6, 0x2404
    MOV R7, 0
    @P1 STG [R6], R9        ; old = 3

    MOV R6, MISC
    MOV R7, 0
    MOV R8, 12
    @P1 ATOM.AND R9, [R6], R8
    MOV R6, 0x2408
    MOV R7, 0
    @P1 STG [R6], R9        ; old = 9

    MOV R6, MISC
    MOV R7, 0
    MOV R8, 5
    @P1 ATOM.OR R9, [R6], R8
    MOV R6, 0x240c
    MOV R7, 0
    @P1 STG [R6], R9        ; old = 8

    MOV R6, MISC
    MOV R7, 0
    MOV R8, 7
    @P1 ATOM.XOR R9, [R6], R8
    MOV R6, 0x2410
    MOV R7, 0
    @P1 STG [R6], R9        ; old = 13

    MOV R6, MISC
    MOV R7, 0
    MOV R8, 0x1234
    @P1 ATOM.EXCH R9, [R6], R8
    MOV R6, 0x2414
    MOV R7, 0
    @P1 STG [R6], R9        ; old = 10

    MOV R6, MISC
    MOV R7, 0
    LDG R10, [R6]
    MOV R6, 0x2010
    MOV R7, 0
    @P1 STG [R6], R10       ; MISC is now 0x1234

    EXIT

    .data
    .org 0x1000
CNT:
    .word 0
MISC:
    .word 10
REDCNT:
    .word 5
