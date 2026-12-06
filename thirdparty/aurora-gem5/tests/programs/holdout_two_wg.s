; holdout_two_wg.s -- held-out timing kernel: two workgroups on one launch.
;
; Launch: grid (2,1,1), block (32,1,1).  Workgroup g writes
; Y[32*g + t] = X[32*g + t] + g, so the 64-element output covers both
; workgroups.  With one CU the RTL serialises the two workgroups; the gem5
; model must reproduce that serialisation.  Not part of the g8timing-v1 fit.
;
; Memory layout (flat image):
;   0x1000  X   64 x INT32, X[i] = 2*i + 1
;   0x2000  Y   64 x INT32, Y[i] = X[i] + (i >> 5)

    .text
    .kernel holdout_two_wg

    S2R R1, %ctaid.x        ; workgroup 0..1
    S2R R2, %tid.x          ; lane 0..31
    SHL R3, R1, 5           ; 32*g
    IADD R4, R2, R3         ; idx
    SHL R5, R4, 2           ; byte offset 4*idx
    MOV R6, 0x1000
    MOV R7, 0
    IADD R6, R6, R5
    LDG R8, [R6]
    IADD R8, R8, R1         ; X[idx] + g
    MOV R6, 0x2000
    MOV R7, 0
    IADD R6, R6, R5
    STG [R6], R8
    EXIT

    .data
    .org 0x1000
X:
    .word 1, 3, 5, 7, 9, 11, 13, 15
    .word 17, 19, 21, 23, 25, 27, 29, 31
    .word 33, 35, 37, 39, 41, 43, 45, 47
    .word 49, 51, 53, 55, 57, 59, 61, 63
    .word 65, 67, 69, 71, 73, 75, 77, 79
    .word 81, 83, 85, 87, 89, 91, 93, 95
    .word 97, 99, 101, 103, 105, 107, 109, 111
    .word 113, 115, 117, 119, 121, 123, 125, 127
    .org 0x2000
Y:
    .org 0x2100
