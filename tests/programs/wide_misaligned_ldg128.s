; wide_misaligned_ldg128.s -- 128-bit global load at a non-16-byte address.
;
; The emulator rejects this with MISALIGNED_ACCESS (ISA fault code 2); the RTL
; LSU must raise the same fault before issuing any word request.
    .text
    .kernel wide_misaligned_ldg128

    MOV R10, 0x1008
    MOV R11, 0
    LDG.128 R4, [R10]
    EXIT
