; cluster_warps.s -- 4-warp (block 128) / multi-workgroup smoke for A3.
;
; Launch: grid (2,1,1), block (128,1,1). Two workgroups are distributed over
; the two CUs of the wide shader cluster; each CU runs 4 resident wave32
; streams. Every thread loads A[wg*128 + tid] and stores
;   C[wg*128 + tid] = A[wg*128 + tid] + (wg*128 + tid) + 3
; with A[i] = i, so C[i] = 2*i + 3. The whole output window is compared with
; the reference emulator byte-exactly by tests/run_cluster_sim.py.

    .text
    .kernel cluster_warps

    S2R R1, %tid.x
    S2R R2, %ctaid.x
    SHL R3, R2, 7           ; wg * 128
    IADD R1, R1, R3         ; flat thread index
    SHL R4, R1, 2           ; byte offset
    MOV R6, 0x1000          ; A base
    MOV R7, 0
    IADD R6, R6, R4
    LDG R8, [R6]
    IADD R5, R1, 3
    IADD R8, R8, R5
    MOV R10, 0x2000         ; C base
    MOV R11, 0
    IADD R10, R10, R4
    STG [R10], R8
    EXIT

    .data
    .org 0x1000
A:
    .word 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    .word 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    .word 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47
    .word 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
    .word 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79
    .word 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95
    .word 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111
    .word 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127
    .word 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143
    .word 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159
    .word 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175
    .word 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191
    .word 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207
    .word 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223
    .word 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239
    .word 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255
