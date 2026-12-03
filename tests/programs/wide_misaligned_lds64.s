; wide_misaligned_lds64.s -- 64-bit shared load at a non-8-byte address.
;
; The dedicated LDS.64 opcode (18) shares the wide alignment rule: byte offset
; 4 is MISALIGNED_ACCESS (ISA fault code 2), matching the emulator.
    .text
    .kernel wide_misaligned_lds64

    MOV R4, 4
    LDS.64 R6, [R4]
    EXIT
