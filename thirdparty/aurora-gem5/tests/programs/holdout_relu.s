; holdout_relu.s -- held-out timing kernel: vectorised INT32 ReLU.
;
; Launch: grid (1,1,1), block (32,1,1).  Each lane owns one aligned 16-byte
; vector X[4t..4t+3] and writes max(X, 0) to Y[4t..4t+3].  This is the
; 128-bit global load/store path at full-warp occupancy; it is *not* one of
; the eight kernels used to fit g8timing-v1.
;
; Memory layout (flat image):
;   0x1000  X   128 x INT32, X[i] = 3*i - 160
;   0x2000  Y   128 x INT32, Y[i] = max(X[i], 0)
;
; AISA v1 only (no MMA).

    .text
    .kernel holdout_relu

    S2R R1, %tid.x          ; t = 0..31
    SHL R2, R1, 4           ; byte offset 16*t

    MOV R6, X               ; R6:R7 = X base
    MOV R7, 0
    IADD R8, R6, R2
    MOV R9, R7
    LDG.128 R10, [R8]       ; R10..R13 = X[4t..4t+3]

    MAX R10, R10, R0        ; signed max with 0
    MAX R11, R11, R0
    MAX R12, R12, R0
    MAX R13, R13, R0

    MOV R6, Y               ; R6:R7 = Y base
    MOV R7, 0
    IADD R8, R6, R2
    MOV R9, R7
    STG.128 [R8], R10       ; Y[4t..4t+3]
    EXIT

    .data
    .org 0x1000
X:
    .word -160, -157, -154, -151, -148, -145, -142, -139
    .word -136, -133, -130, -127, -124, -121, -118, -115
    .word -112, -109, -106, -103, -100, -97, -94, -91
    .word -88, -85, -82, -79, -76, -73, -70, -67
    .word -64, -61, -58, -55, -52, -49, -46, -43
    .word -40, -37, -34, -31, -28, -25, -22, -19
    .word -16, -13, -10, -7, -4, -1, 2, 5
    .word 8, 11, 14, 17, 20, 23, 26, 29
    .word 32, 35, 38, 41, 44, 47, 50, 53
    .word 56, 59, 62, 65, 68, 71, 74, 77
    .word 80, 83, 86, 89, 92, 95, 98, 101
    .word 104, 107, 110, 113, 116, 119, 122, 125
    .word 128, 131, 134, 137, 140, 143, 146, 149
    .word 152, 155, 158, 161, 164, 167, 170, 173
    .word 176, 179, 182, 185, 188, 191, 194, 197
    .word 200, 203, 206, 209, 212, 215, 218, 221
    .org 0x2000
Y:
    .org 0x2200
