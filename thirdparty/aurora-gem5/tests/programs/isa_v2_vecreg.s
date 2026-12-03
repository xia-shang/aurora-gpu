; AISA v2-L 128-bit vector-register reference vector.
;
; Exercises the frozen 128-bit word, the 8-bit rd/ra/rb/rc fields and the
; V0..V15 = R4n..R4n+3 aliasing: VMOV/VADD/VSUB/VAND/VOR/VXOR and 128-bit
; global loads/stores (including the scoped ACQ/REL forms and a signed imm32
; byte offset).  Each lane writes its own 0x100-byte result block at
; 0x1000 + lane*0x100; the gate checks the whole 0x1000..0x3000 window.
;
;   V1 = R4..R7    = [0x11+l, 0x12+l, 0x13+l, 0x14+l]
;   V2 = R8..R11   = [0x100+l, 0x200, 0x300, 0x400]
;   V3 = V1 + V2   V4 = V3 - V1 (= V2)   V8 = V4 (R32..R35)
;   V5 = V3 & V2   V6 = V3 | V2          V7 = V3 ^ V2
;   V9 = VLD.128.ACQ.GPU [V3 slot]       V11 = VLD.128 [V5 slot]
;   V15 = V9 + V1  (R60..R63)            V0 = V1 (R0 stays hardwired zero)
;
; SPDX-License-Identifier: Apache-2.0
.kernel vec_reg
            S2R  R1, %laneid
            SHL  R2, R1, 8              ; lane * 0x100
            IADD R2, R2, 0x1000         ; per-lane result block
            MOV  R3, 0x11
            IADD R4, R3, R1             ; V1..V2 inputs
            IADD R5, R4, 1
            IADD R6, R5, 1
            IADD R7, R6, 1
            MOV  R8, 0x100
            IADD R8, R8, R1
            MOV  R9, 0x200
            MOV  R10, 0x300
            MOV  R11, 0x400
            .align 16
            VADD.S32x4 V3, V1, V2       ; V3 = R12..R15
            VSUB.S32x4 V4, V3, V1       ; V4 = R16..R19
            VAND.128   V5, V3, V2       ; V5 = R20..R23
            VOR.128    V6, V3, V2       ; V6 = R24..R27
            VXOR.128   V7, V3, V2       ; V7 = R28..R31
            VMOV.128   V8, V4           ; V8 = R32..R35
            MOV.S32    R40, 0
            IADD.S32   R40, R2, R40     ; 64-bit base R40:R41
            MOV.S32    R41, 0
            VST.128          [R40],      V3
            VST.128          [R40+0x10], V8
            VST.128.REL.GPU  [R40+0x20], V5
            VST.128          [R40+0x30], V6
            VST.128          [R40+0x40], V7
            VLD.128.ACQ.GPU  V9, [R40]
            VLD.128          V11, [R40+0x20]
            VADD.S32x4 V15, V9, V1       ; V15 = R60..R63
            VMOV.128   V0, V1            ; V0 = R0..R3, R0 stays zero
            VST.128 [R40+0x50], V9
            VST.128 [R40+0x60], V11
            VST.128 [R40+0x70], V15
            VST.128 [R40+0x80], V0
            EXIT
