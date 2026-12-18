; coalesce_64_contig.s -- 32-lane contiguous 64-bit load + store.
;
; Launch: grid (1,1,1), block (32,1,1).
;   A at 0x1000: 32 x u64 (256 contiguous bytes, four 64-byte lines).
;   C at 0x2000: 32 x u64, each lane's pair with both words incremented.
;
; The serialised 64-bit path issues two word requests per lane per access
; (128 L1 requests total).  The 64-bit line coalescer groups eight lanes per
; 64-byte line: four line loads + four line stores = 8 L1 requests.

    .text
    .kernel coalesce_64_contig

    S2R R1, %tid.x
    SHL R2, R1, 3           ; lane * 8
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG.U64 R6, [R4]        ; pair R6:R7
    IADD R6, R6, 1          ; low word
    IADD R7, R7, 2          ; high word
    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG.U64 [R10], R6
    EXIT

    .data
    .org 0x1000
A:
    .word 0x89abcdef, 0x01234567, 0x98badcfe, 0x10325476
    .word 0xab89efcd, 0x23016745, 0xba98fedc, 0x32107654
    .word 0xcdef89ab, 0x45670123, 0xdcfe98ba, 0x54761032
    .word 0xefcdab89, 0x67452301, 0xfedcba98, 0x76543210
    .word 0x01234567, 0x89abcdef, 0x10325476, 0x98badcfe
    .word 0x23016745, 0xab89efcd, 0x32107654, 0xba98fedc
    .word 0x45670123, 0xcdef89ab, 0x54761032, 0xdcfe98ba
    .word 0x67452301, 0xefcdab89, 0x76543210, 0xfedcba98
    .word 0x98badcff, 0x10325476, 0xab89efce, 0x23016745
    .word 0xba98fedd, 0x32107654, 0xcdef89ac, 0x45670123
    .word 0xdcfe98bb, 0x54761032, 0xefcdab8a, 0x67452301
    .word 0xfedcba99, 0x76543210, 0x01234568, 0x89abcdef
    .word 0x10325477, 0x98badcfe, 0x23016746, 0xab89efcd
    .word 0x32107655, 0xba98fedc, 0x45670124, 0xcdef89ab
    .word 0x54761033, 0xdcfe98ba, 0x67452302, 0xefcdab89
    .word 0x76543211, 0xfedcba98, 0x98badce0, 0x10325476
