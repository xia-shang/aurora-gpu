; coalesce_contig.s -- 32-lane contiguous 4-byte load + store.
;
; Launch: grid (1,1,1), block (32,1,1).
;   A at 0x1000: 32 x u32, A[i] = 100 + i  (128 contiguous bytes)
;   C at 0x2000: 32 x u32, C[i] = A[i] + 1 (128 contiguous bytes)
;
; This is the canonical coalescer win: the serialised LSU issues 32 word
; requests per instruction, the coalescer issues two 64-byte line requests
; (one per line) for the load and two masked line stores for the store.

    .text
    .kernel coalesce_contig

    S2R R1, %tid.x          ; lane
    SHL R2, R1, 2           ; byte offset
    MOV R4, 0x1000          ; A base pair
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]            ; A[lane]
    IADD R6, R6, 1          ; C[lane] = A[lane] + 1
    MOV R10, 0x2000         ; C base pair
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6
    EXIT

    .data
    .org 0x1000
A:
    .word 100, 101, 102, 103, 104, 105, 106, 107
    .word 108, 109, 110, 111, 112, 113, 114, 115
    .word 116, 117, 118, 119, 120, 121, 122, 123
    .word 124, 125, 126, 127, 128, 129, 130, 131
