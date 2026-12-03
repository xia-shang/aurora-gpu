; AISA v2-L 64-register addressing reference vector.
;
; Exercise the 8-bit register fields of the 128-bit word by keeping every
; value in R32..R63: scalar IADD/ISUB/IMUL/MOV.S32 (imm32), the V10/V12/V15
; views (R40..R43, R48..R51, R60..R63), and V0 (R0..R3) to prove R0 stays
; hardwired zero through a vector write.  Results are stored with VST.128 at
; 0x100; the gate checks 0x100..0x160.
;
; SPDX-License-Identifier: Apache-2.0
.kernel r64
            MOV  R10, 0
            MOV  R11, 0
            .align 16
            MOV.S32  R40, 0x12345678
            IADD.S32 R41, R40, R40      ; 0x2468acf0
            IMUL.S32 R42, R41, R40
            ISUB.S32 R43, R40, R41      ; -0x12345678 (mod 2^32)
            MOV.S32  R48, 0x7fffffff
            MOV.S32  R46, 1
            IADD.S32 R49, R48, R46      ; wraps to 0x80000000
            MOV.S32  R60, 0xdeadbeef
            IADD.S32 R61, R60, R60
            MOV.S32  R44, -1
            MOV.S32  R45, 0x7fffffff
            MOV.S32  R0,  0xdead        ; ignored: R0 is hardwired zero
            VST.128 [R10+0x100], V10     ; R40..R43
            VST.128 [R10+0x110], V12     ; R48..R51
            VST.128 [R10+0x120], V15     ; R60..R63
            VST.128 [R10+0x130], V0      ; R0..R3 (R0 = 0)
            VST.128 [R10+0x150], V11     ; R44..R47 (imm32 forms)
            VLD.128 V11, [R10+0x100]     ; write a fresh R32..R63 group
            VADD.S32x4 V11, V11, V12
            VST.128 [R10+0x140], V11
            EXIT
