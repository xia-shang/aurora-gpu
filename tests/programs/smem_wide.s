; smem_wide.s -- AISA v1 64-bit shared-memory staging + 128-bit global vector.
;
; One warp (block 32) writes a lane-tagged 128-bit pattern (as two 64-bit
; shared transactions; shared 128-bit is unsupported) and a 64-bit pattern to
; shared memory, then every lane reads a *different* lane's words back and
; stores them to global memory with STG.128/STG.64:
;
;   A_s[16*t .. 16*t+15] = 0x40000000 + 16*t + (0,1,2,3)   (two STS.64)
;   B_s[ 8*t ..  8*t+ 7] = 0x80000000 +  8*t + (0,1)       (STS.64)
;   C[16*t .. 16*t+15]   = A_s[16*((t+7)%32) .. +15]        (two LDS.64/STG.128)
;   D[ 8*t ..  8*t+ 7]   = B_s[ 8*((t+3)%32) .. +7]         (LDS.64/STG.64)
;
; Memory layout (flat image):
;   0x2000  C   32 lanes x 16 bytes (512 bytes), 128-bit results
;   0x2400  D   32 lanes x  8 bytes (256 bytes),  64-bit results
;
; Shared memory:
;   0x000..0x1FF  A_s  32 x 16 bytes (16 KiB staging tile shape)
;   0x200..0x2FF  B_s  32 x  8 bytes
;
; This is the cooperative-matrix staging width used by the Vulkan
; VK_KHR_cooperative_matrix path (docs/mma.md section 11): A fragments are
; four registers / 16 bytes per lane and B fragments are two registers /
; 8 bytes per lane.
;
; Expected results for lane t are fully determined by the rotation formulas
; above, so the reference emulator's image is the golden output.

    .text
    .kernel smem_wide

    S2R R1, %laneid         ; t = 0..31
    SHL R2, R1, 4           ; 16*t (A_s byte offset)
    SHL R3, R1, 3           ;  8*t (B_s byte offset)

    ; A_s: 128-bit lane-tagged pattern.
    MOV R4, 0x4000
    SHL R4, R4, 16          ; 0x40000000
    IADD R4, R4, R2         ; word 0 = base + 16*t
    IADD R5, R4, 1
    IADD R6, R4, 2
    IADD R7, R4, 3
    STS.64 [R2+0], R4
    STS.64 [R2+8], R6

    ; B_s: 64-bit lane-tagged pattern.
    MOV R8, 0x8000
    SHL R8, R8, 16          ; 0x80000000
    IADD R8, R8, R3         ; word 0 = base + 8*t
    IADD R9, R8, 1
    STS.64 [R3+512], R8

    BAR.SYNC

    ; Cross-lane 128-bit read of lane (t+7)%32 -> C[16*t].
    IADD R12, R1, 7
    AND R12, R12, 31
    SHL R12, R12, 4         ; 16*src
    LDS.64 R4, [R12+0]
    LDS.64 R6, [R12+8]
    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG.128 [R10+0], R4

    ; Cross-lane 64-bit read of lane (t+3)%32 -> D[8*t].
    IADD R13, R1, 3
    AND R13, R13, 31
    SHL R13, R13, 3         ; 8*src
    LDS.64 R8, [R13+512]
    MOV R10, 0x2400
    MOV R11, 0
    IADD R10, R10, R3
    STG.64 [R10+0], R8

    EXIT
