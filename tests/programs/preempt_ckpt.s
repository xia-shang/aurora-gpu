; preempt_ckpt.s -- A2f mid-workgroup checkpoint/restore kernel.
;
; Launch: grid (4,1,1), block (64,1,1) = two warps per workgroup.
; Each thread:
;   1. stores a pre-loop marker to 0x3000 + flat*4 (completed store evidence);
;   2. writes a per-thread pattern into shared memory (offsets 0x100..0x1fc);
;   3. opens a BSSY/BSYNC region with a data-dependent split and runs a long
;      arithmetic loop inside each path, so a mid-workgroup checkpoint captures
;      GPRs, predicates, PC, active masks and an open divergence stack;
;   4. reads the shared value back, mixes it with the loop state and writes
;      the final result to 0x2000 + flat*4.
;
; The output is deterministic and independent of where the preemption lands,
; so an uninterrupted run, a single mid-WG preempt/resume and repeated
; preempt/resume runs must all produce byte-identical dumps.

    .text
    .kernel preempt_ckpt

    S2R R1, %tid.x          ; thread id within WG (0..63)
    S2R R2, %ctaid.x        ; workgroup id
    SHL R3, R2, 6           ; wg * 64
    IADD R1, R1, R3         ; flat id = wg*64 + tid
    SHL R4, R1, 2           ; byte offset = flat * 4

    ; ---- completed-store marker before the long in-flight section ----
    MOV R6, 0x3000
    MOV R7, 0
    IADD R6, R6, R4
    MOV R5, 0x5A5A
    SHL R5, R5, 16
    AND R8, R1, 0xFF
    IADD R5, R5, R8
    STG [R6], R5

    ; ---- shared-memory pattern at byte offset 0x100 + tid*4 ----
    S2R R9, %tid.x
    SHL R9, R9, 2
    MOV R10, 0x100
    IADD R9, R9, R10        ; shared byte offset
    IMAD R11, R2, 17, R1    ; wg*17 + flat
    MOV R12, 12345
    IADD R13, R11, R12      ; shared value
    STS [R9], R13

    ; ---- initialize loop and predicate state ----
    MOV R14, 0              ; loop counter
    MOV R15, 8              ; loop limit
    MOV R16, 0              ; accumulator 0
    MOV R17, 1              ; accumulator 1
    MOV R18, 3              ; accumulator 2
    AND R19, R1, 1
    SETP.EQ P0, R19, 0      ; even flat ids
    AND R20, R2, 1
    SETP.EQ P1, R20, 0      ; even workgroups
    MOV R21, 0
    MOV R22, 0

    ; ---- open divergent region; both paths run a long loop ----
    BSSY join
    @P0 BRA even_path

odd_path:
    MOV R21, 0x0F0F
    MOV R22, 7
odd_loop:
    IADD R16, R16, R14
    XOR R17, R17, R16
    IADD R17, R17, R22
    SHL R18, R18, 1
    SHR R23, R18, 3
    IADD R18, R18, R23
    IADD R14, R14, 1
    SETP.LT P2, R14, R15
    @P2 BRA odd_loop
    BRA join

even_path:
    MOV R21, 0xF0F0
    MOV R22, 11
even_loop:
    IADD R16, R16, R14
    XOR R17, R17, R16
    IADD R17, R17, R22
    SHR R18, R18, 1
    SHL R23, R18, 2
    IADD R18, R18, R23
    IADD R14, R14, 1
    SETP.LT P2, R14, R15
    @P2 BRA even_loop

join:
    BSYNC

    ; ---- read shared memory back and form the final output ----
    LDS R24, [R9]
    IADD R25, R16, R17
    XOR R25, R25, R18
    IADD R25, R25, R21
    IADD R25, R25, R22
    IADD R25, R25, R24
    IADD R25, R25, R11
    MOV R26, 0x2000
    MOV R27, 0
    IADD R26, R26, R4
    STG [R26], R25
    EXIT

    .org 0x800
kernel_b:
    S2R R1, %tid.x
    S2R R2, %ctaid.x
    SHL R3, R2, 5           ; wg*32
    IADD R1, R1, R3
    SHL R4, R1, 2
    MOV R5, 16
    MOV R6, 0
    MOV R7, 1
    MOV R10, 1
b_loop:
    IADD R6, R6, R7
    XOR R7, R7, R6
    SHL R7, R7, 1
    IADD R7, R7, R1
    ISUB R5, R5, R10
    SETP.GT P0, R5, 0
    @P0 BRA b_loop
    MOV R8, 0x4000
    MOV R9, 0
    IADD R8, R8, R4
    XOR R6, R6, R7
    STG [R8], R6
    EXIT
