; isa_v2_scoped_mem.s -- gem5 arch-gate vector for the G1.4 scoped-memory
; reference slice: explicit-scope acquire/release loads and stores, scoped
; 32/64-bit atomics, shared atomics and the MEMBAR/FENCE orders.
;
; One thread (block 1) exercises every new opcode.  Results are packed in the
; conventional 0x2000 window; the expected image is produced by the reference
; emulator.  The model is sequentially consistent, so the fences are decode/
; validation no-ops and every operation's value is the v1 value.
;
;   0x2000  u32 0x11223344  STG.RELAXED.CTA + LDG.ACQ.GPU round-trip
;   0x2004  u64 0x0123456789abcdef  STG.REL.SYS.64 + LDG.ACQ.CTA.64
;   0x200c  u32 0x00000100  ATOM.ADD.RELAXED.CTA old value
;   0x2010  u32 0x00000105  ... new value
;   0x2014  u32 0x00000105  ATOM.OR.ACQ.GPU old value
;   0x2018  u32 0x00000115  ... new value
;   0x201c  u32 0x00000115  ATOM.CAS.ACQ_REL.SYS old value (success)
;   0x2020  u32 0x00000200  ... new value
;   0x2024  u32 0x00000207  RED.ADD.REL.GPU (no return value)
;   0x2028  u64 0x0000000000000000  ATOM.ADD.ACQ_REL.GPU.64 old value
;   0x2030  u64 0x0000000100000002  ... new value
;   0x2038  u64 0x1111111122222222  ATOM.CAS.REL.SYS.64 old value
;   0x2040  u64 0x4444444433333333  ... new value
;   0x2048  u32 0x00000000  ATOMS.ADD.ACQ_REL.GPU old value
;   0x204c  u32 0x00000003  ... new value
    .text
    .kernel isa_v2_scoped_mem

    MOV R20, 0x2000
    MOV R21, 0

    ; ---- scoped 32-bit store/load ----
    MOV R4, 0x1000
    MOV R5, 0
    MOV R6, 0x1122
    SHL R6, R6, 16
    IADD R6, R6, 0x3344
    STG.RELAXED.CTA [R4], R6
    MEMBAR.ACQ_REL.GPU
    LDG.ACQ.GPU R7, [R4]
    MEMBAR.REL.SYS
    STG [R20], R7

    ; ---- scoped 64-bit store/load ----
    MOV R4, 0x1030
    MOV R5, 0
    MOV R10, 0x89ab
    SHL R10, R10, 16
    IADD R10, R10, 0xcdef
    MOV R11, 0x0123
    SHL R11, R11, 16
    IADD R11, R11, 0x4567
    STG.REL.SYS.64 [R4], R10
    MEMBAR.ACQ.CTA
    LDG.ACQ.CTA.64 R12, [R4]
    MEMBAR.RELAXED.GPU
    STG [R20+4], R12
    STG [R20+8], R13

    ; ---- 32-bit global atomics ----
    MOV R4, 0x1010
    MOV R5, 0
    MOV R8, 0x100
    STG [R4], R8
    MOV R8, 5
    ATOM.ADD.RELAXED.CTA R6, [R4], R8
    STG [R20+12], R6
    LDG R6, [R4]
    STG [R20+16], R6
    MOV R8, 0x10
    ATOM.OR.ACQ.GPU R6, [R4], R8
    STG [R20+20], R6
    LDG R6, [R4]
    STG [R20+24], R6
    MOV R8, 0x200
    MOV R9, 0x115
    ATOM.CAS.ACQ_REL.SYS R6, [R4], R8, R9
    STG [R20+28], R6
    LDG R6, [R4]
    STG [R20+32], R6
    MOV R8, 7
    RED.ADD.REL.GPU [R4], R8
    LDG R6, [R4]
    STG [R20+36], R6

    ; ---- 64-bit global atomics ----
    MOV R4, 0x1018
    MOV R5, 0
    MOV R8, 0
    MOV R9, 0
    STG.64 [R4], R8
    MOV R8, 2
    MOV R9, 1
    ATOM.ADD.ACQ_REL.GPU.64 R6, [R4], R8
    STG [R20+40], R6
    STG [R20+44], R7
    LDG.64 R10, [R4]
    STG [R20+48], R10
    STG [R20+52], R11

    ; 64-bit CAS: compare matches, so the exchange succeeds.
    MOV R8, 0x2222
    SHL R8, R8, 16
    IADD R8, R8, 0x2222        ; 0x22222222
    MOV R9, 0x1111
    SHL R9, R9, 16
    IADD R9, R9, 0x1111        ; 0x11111111
    STG.64 [R4], R8            ; 0x1111111122222222
    MOV R10, 0x3333
    SHL R10, R10, 16
    IADD R10, R10, 0x3333      ; 0x33333333
    MOV R11, 0x4444
    SHL R11, R11, 16
    IADD R11, R11, 0x4444      ; 0x44444444
    ATOM.CAS.REL.SYS.64 R12, [R4], R10, R8
    STG [R20+56], R12
    STG [R20+60], R13
    LDG.64 R14, [R4]
    STG [R20+64], R14
    STG [R20+68], R15

    ; ---- shared atomic ----
    MOV R1, 0
    MOV R8, 3
    ATOMS.ADD.ACQ_REL.GPU R6, [R1], R8
    STG [R20+72], R6
    LDS R6, [R1]
    STG [R20+76], R6

    ; ---- every fence order/scope form decodes and validates ----
    MEMBAR.ACQ_REL.CTA
    FENCE.ACQ_REL.SYS
    MEMBAR.ACQ.GPU
    MEMBAR.REL.CTA
    MEMBAR.RELAXED.SYS
    EXIT
