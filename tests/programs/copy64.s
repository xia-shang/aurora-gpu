; copy64.s -- RTL system-test kernel for 64-bit global loads/stores.
;
; One thread per int64 element, grid (1,1,1), block (32,1,1).  Exercises the
; typ=6 (LDG.64/STG.64/LD.64/ST.64) path in both directions:
;   C[i]  = A[i]               (LDG.64 -> STG.64, 0x2000)
;   D[i]  = B[i] + 1           (LDG.64 -> IADD -> STG.64, 0x2200)
;   E[i]  = A[i+1] (imm18=8)   (LD.64 with an offset -> ST.64, 0x2400)
;
; A is at 0x1000 and B at 0x1200, so the immediate-offset read A[i+1] stays
; inside the image for i < 31 (i = 31 reads the zeroed word past A).
    .text
    .kernel copy64

    S2R R1, %tid.x
    SHL R2, R1, 3           ; byte offset 8*i

    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG.64 R6, [R4]         ; R6:R7 = A[i]

    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG.64 [R10], R6        ; C[i] = A[i]

    MOV R8, 0x1200
    MOV R9, 0
    IADD R8, R8, R2
    LDG.64 R12, [R8]        ; B[i]
    IADD R12, R12, 1        ; low word + 1
    MOV R14, 0x2200
    MOV R15, 0
    IADD R14, R14, R2
    STG.64 [R14], R12       ; D[i] = B[i] + 1

    LD.64 R18, [R4+8]       ; A[i+1]
    MOV R20, 0x2400
    MOV R21, 0
    IADD R20, R20, R2
    ST.64 [R20], R18        ; E[i] = A[i+1]

    EXIT

    .data
    .org 0x1000
A:
    .dword 0x0123456789abcdef
    .dword 0xfedcba9876543210
    .dword 0x00000000deadbeef
    .dword 0xffffffffffffffff
    .dword 0x8000000000000000
    .dword 0x7fffffffffffffff
    .dword 0x1111222233334444
    .dword 0x5555666677778888
    .dword 0x0000000100000000
    .dword 0x0000000000000001
    .dword 0xa5a5a5a5a5a5a5a5
    .dword 0x5a5a5a5a5a5a5a5a
    .dword 0x00000000ffffffff
    .dword 0xffffffff00000000
    .dword 0x0f0f0f0f0f0f0f0f
    .dword 0xf0f0f0f0f0f0f0f0
    .dword 0x123456789abcdef0
    .dword 0x0fedcba987654321
    .dword 0xcafebabedeadbeef
    .dword 0x0000000000000000
    .dword 0xffffffffffffffff
    .dword 0x0123456789abcdef
    .dword 0xfedcba9876543210
    .dword 0x0badf00d0badf00d
    .dword 0x1111111111111111
    .dword 0x2222222222222222
    .dword 0x3333333333333333
    .dword 0x4444444444444444
    .dword 0x5555555555555555
    .dword 0x6666666666666666
    .dword 0x7777777777777777
    .dword 0x8888888888888888
B:
    .org 0x1200
    .dword 0x0000000000000000
    .dword 0x0000000000000001
    .dword 0x0000000000000002
    .dword 0x0000000000000003
    .dword 0x0000000000000004
    .dword 0x0000000000000005
    .dword 0x0000000000000006
    .dword 0x0000000000000007
    .dword 0x0000000000000008
    .dword 0x0000000000000009
    .dword 0x000000000000000a
    .dword 0x000000000000000b
    .dword 0x000000000000000c
    .dword 0x000000000000000d
    .dword 0x000000000000000e
    .dword 0x000000000000000f
    .dword 0x0000000000000010
    .dword 0x0000000000000011
    .dword 0x0000000000000012
    .dword 0x0000000000000013
    .dword 0x0000000000000014
    .dword 0x0000000000000015
    .dword 0x0000000000000016
    .dword 0x0000000000000017
    .dword 0x0000000000000018
    .dword 0x0000000000000019
    .dword 0x000000000000001a
    .dword 0x000000000000001b
    .dword 0x000000000000001c
    .dword 0x000000000000001d
    .dword 0x000000000000001e
    .dword 0x000000000000001f
    .dword 0x0000000000000020
