; coalesce_128_contig.s -- 32-lane contiguous 128-bit load + store (G2.10).
;
; Launch: grid (1,1,1), block (32,1,1).
;   A at 0x1000: 32 x 16 bytes (512 contiguous bytes, eight 64-byte lines).
;   C at 0x2000: 32 x 16 bytes, each block's four words incremented 1..4.
;
; The serialised 128-bit path issues four 32-bit word requests per lane per
; access (256 L1 requests).  A naturally 16-byte-aligned 128-bit access never
; crosses a 64-byte line, so the conservative coalescer groups four lanes per
; line: eight line loads + eight line stores = 16 L1 requests.

    .text
    .kernel coalesce_128_contig

    S2R R1, %tid.x
    SHL R2, R1, 4           ; lane * 16
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG.128 R8, [R4]        ; R8..R11 = four little-endian words
    IADD R8, R8, 1
    IADD R9, R9, 2
    IADD R10, R10, 3
    IADD R11, R11, 4
    MOV R12, 0x2000
    MOV R13, 0
    IADD R12, R12, R2
    STG.128 [R12], R8
    EXIT

    .data
    .org 0x1000
A:
    .word 0x10203040, 0x11213141, 0x12223242, 0x13233343, 0x14243444, 0x15253545, 0x16263646, 0x17273747
    .word 0x18283848, 0x19293949, 0x1a2a3a4a, 0x1b2b3b4b, 0x1c2c3c4c, 0x1d2d3d4d, 0x1e2e3e4e, 0x1f2f3f4f
    .word 0x20304050, 0x21314151, 0x22324252, 0x23334353, 0x24344454, 0x25354555, 0x26364656, 0x27374757
    .word 0x28384858, 0x29394959, 0x2a3a4a5a, 0x2b3b4b5b, 0x2c3c4c5c, 0x2d3d4d5d, 0x2e3e4e5e, 0x2f3f4f5f
    .word 0x30405060, 0x31415161, 0x32425262, 0x33435363, 0x34445464, 0x35455565, 0x36465666, 0x37475767
    .word 0x38485868, 0x39495969, 0x3a4a5a6a, 0x3b4b5b6b, 0x3c4c5c6c, 0x3d4d5d6d, 0x3e4e5e6e, 0x3f4f5f6f
    .word 0x40506070, 0x41516171, 0x42526272, 0x43536373, 0x44546474, 0x45556575, 0x46566676, 0x47576777
    .word 0x48586878, 0x49596979, 0x4a5a6a7a, 0x4b5b6b7b, 0x4c5c6c7c, 0x4d5d6d7d, 0x4e5e6e7e, 0x4f5f6f7f
    .word 0x50607080, 0x51617181, 0x52627282, 0x53637383, 0x54647484, 0x55657585, 0x56667686, 0x57677787
    .word 0x58687888, 0x59697989, 0x5a6a7a8a, 0x5b6b7b8b, 0x5c6c7c8c, 0x5d6d7d8d, 0x5e6e7e8e, 0x5f6f7f8f
    .word 0x60708090, 0x61718191, 0x62728292, 0x63738393, 0x64748494, 0x65758595, 0x66768696, 0x67778797
    .word 0x68788898, 0x69798999, 0x6a7a8a9a, 0x6b7b8b9b, 0x6c7c8c9c, 0x6d7d8d9d, 0x6e7e8e9e, 0x6f7f8f9f
    .word 0x708090a0, 0x718191a1, 0x728292a2, 0x738393a3, 0x748494a4, 0x758595a5, 0x768696a6, 0x778797a7
    .word 0x788898a8, 0x798999a9, 0x7a8a9aaa, 0x7b8b9bab, 0x7c8c9cac, 0x7d8d9dad, 0x7e8e9eae, 0x7f8f9faf
    .word 0x8090a0b0, 0x8191a1b1, 0x8292a2b2, 0x8393a3b3, 0x8494a4b4, 0x8595a5b5, 0x8696a6b6, 0x8797a7b7
    .word 0x8898a8b8, 0x8999a9b9, 0x8a9aaaba, 0x8b9babbb, 0x8c9cacbc, 0x8d9dadbd, 0x8e9eaebe, 0x8f9fafbf
