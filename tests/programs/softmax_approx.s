; softmax_approx.s -- AISA v1 approximate softmax over 64 FP32 elements
; using shared memory and workgroup barriers.
;
; Launch: grid (1,1,1), block (64,1,1)  (2 warps; one element per thread).
;
; Semantics:
;   out[i] = exp_approx(x[i] - max(x)) / sum_j exp_approx(x[j] - max(x))
;
; exp_approx is the classic base-2 bit trick:
;
;   t = clamp(x - max, -16, 0) * log2(e)        ; t in [-23.09, 0]
;   n = trunc(t)                                ; F2I.S32 rounds toward zero
;   f = t - (float)n                            ; f in (-1, 0]
;   2^f ~= Horner(f) with the degree-6 exp2 Taylor polynomial
;          p(f) = c0 + f*(c1 + f*(c2 + ... + f*c6)),  ck = ln(2)^k / k!
;   2^n   = float bits ((n + 127) << 23)        ; exact for n in [-23, 0]
;   exp_approx = 2^n * p(f)
;
; Documented error: the degree-6 Taylor polynomial has a maximum relative
; error of ~2.8e-5 over f in [-1, 0] (worst at f = -1); binary32 rounding adds
; < 1 ulp.  Renormalising x-max is exact enough: d = x - max uses one FSUB.
; Inputs whose max-relative difference is below -16 are clamped to
; exp(-16) ~= 1.1e-7 instead of their true (smaller) value; the absolute error
; this introduces in any softmax output is < 1.2e-7.  Overall the kernel stays
; within 1e-3 absolute of the exact FP64 reference softmax for ordinary inputs
; (tests use 1e-3).
;
; Shared memory layout (SMEM, 32 KiB available):
;   0x000..0x0FF  s[64] F32: first the inputs, then exp values, then the
;                 pairwise max/sum tree.  The tree reduction writes
;                 s[tid] = op(s[tid], s[tid+stride]) for tid < stride and
;                 BAR.SYNCs between strides 32,16,8,4,2,1.  Because the writer
;                 set {0..stride-1} and reader set {stride..2*stride-1} are
;                 disjoint, no intra-step race exists.
;
; Synchronisation: one BAR.SYNC after the input staging, one per reduction
; stride (6 per reduction), one after staging the exp values, and one after
; reading max before s[] is reused for exp values.
;
; Memory layout (flat image; labels resolve to these addresses):
;   0x1000  X       64 x F32, row-major (256 bytes)
;   0x1100  CONST   9 x F32: clamp, log2(e), c6, c5, c4, c3, c2, c1, c0
;   0x1124  GUARD0  u32 = 0xDEADBEEF
;   0x1128  GUARD1  u32 = 0xCAFEBABE
;   0x2000  Y       64 x F32, row-major (256 bytes)
;   0x2100  GUARD2  u32 = 0x5EED1234
;
; Expected result for the data committed below (X[i] = 0.5*(i - 32)):
;   exact FP64 reference: out[0] = 8.2155e-15, out[32] = 7.3004e-08,
;   out[63] = 0.39346934, and sum(out) = 1.0.  The emulator kernel matches
;   these within 1e-3 absolute (out[63] is the dominant term).
;   GUARD0..2 remain 0xDEADBEEF / 0xCAFEBABE / 0x5EED1234.
;
; AISA v1 only (no TEX/MMA); tests patch X with randomized data.

    .text
    .kernel softmax_approx

    ; ------------------------------------------------------------------
    ; Stage x[i] into shared, then reduce max over s[0..63].
    ; ------------------------------------------------------------------
    S2R R1, %tid.x          ; i = 0..63
    SHL R2, R1, 2           ; byte offset 4*i
    MOV R6, X               ; R6:R7 = X base
    MOV R7, 0
    MOV R8, R6
    MOV R9, R7
    IADD R8, R8, R2
    LDG R10, [R8]           ; x[i]
    STS [R2+0], R10         ; s[i] = x[i]
    BAR.SYNC

    MOV R22, 32             ; stride = 32
max_loop:
    SETP.LT P1, R1, R22     ; only tid < stride participates
    SHL R23, R22, 2         ; stride*4 bytes
    IADD R24, R2, R23       ; &s[i + stride]
    @P1 LDS R25, [R2+0]
    @P1 LDS R26, [R24+0]
    @P1 FMAX R25, R25, R26
    @P1 STS [R2+0], R25
    BAR.SYNC
    SHR R22, R22, 1
    SETP.GT P2, R22, R0
    @P2 BRA max_loop

    LDS R11, [R0+0]         ; max = s[0]
    BAR.SYNC                ; every lane has read max before s[] is reused

    ; ------------------------------------------------------------------
    ; d = x - max; exp_approx(d) via the exp2 bit trick.
    ; ------------------------------------------------------------------
    MOV R6, CONST           ; R6:R7 = constant pool base
    MOV R7, 0
    LDG R12, [R6+0]         ; -16.0f clamp
    FSUB R13, R10, R11      ; d = x[i] - max            (<= 0)
    FMAX R13, R13, R12      ; d = max(d, -16.0f)
    LDG R14, [R6+4]         ; log2(e)
    FMUL R14, R13, R14      ; t = d * log2(e)            (in [-23.09, 0])
    F2I.S32 R15, R14        ; n = trunc(t)
    I2F.S32 R16, R15        ; float(n)
    FSUB R16, R14, R16      ; f = t - float(n)           (in (-1, 0])
    IADD R17, R15, 127
    SHL R17, R17, 23        ; F32 bits of 2^n (exact for n >= -23)

    LDG R18, [R6+8]         ; c6
    LDG R19, [R6+12]        ; c5
    FFMA R18, R18, R16, R19
    LDG R19, [R6+16]        ; c4
    FFMA R18, R18, R16, R19
    LDG R19, [R6+20]        ; c3
    FFMA R18, R18, R16, R19
    LDG R19, [R6+24]        ; c2
    FFMA R18, R18, R16, R19
    LDG R19, [R6+28]        ; c1
    FFMA R18, R18, R16, R19
    LDG R19, [R6+32]        ; c0
    FFMA R18, R18, R16, R19 ; p(f) ~= 2^f
    FMUL R19, R18, R17      ; e[i] ~= 2^f * 2^n = exp(d)

    STS [R2+0], R19         ; s[i] = e[i]
    BAR.SYNC

    ; ------------------------------------------------------------------
    ; Reduce sum over s[0..63].
    ; ------------------------------------------------------------------
    MOV R22, 32
sum_loop:
    SETP.LT P1, R1, R22
    SHL R23, R22, 2
    IADD R24, R2, R23
    @P1 LDS R25, [R2+0]
    @P1 LDS R26, [R24+0]
    @P1 FADD R25, R25, R26
    @P1 STS [R2+0], R25
    BAR.SYNC
    SHR R22, R22, 1
    SETP.GT P2, R22, R0
    @P2 BRA sum_loop

    LDS R20, [R0+0]         ; sum = s[0]
    FRCP R21, R20           ; 1/sum
    FMUL R19, R19, R21      ; out[i] = e[i] / sum

    MOV R6, Y               ; R6:R7 = Y base
    MOV R7, 0
    MOV R8, R6
    MOV R9, R7
    IADD R8, R8, R2
    STG [R8], R19
    EXIT

    ; ------------------------------------------------------------------
    ; Data.  X is X[i] = 0.5*(i-32); the constant pool holds the clamp, the
    ; base-2 conversion factor and the degree-6 exp2 Taylor coefficients.
    ; ------------------------------------------------------------------
    .data
    .org 0x1000
X:
    .word 0xc1800000, 0xc1780000, 0xc1700000, 0xc1680000, 0xc1600000, 0xc1580000, 0xc1500000, 0xc1480000
    .word 0xc1400000, 0xc1380000, 0xc1300000, 0xc1280000, 0xc1200000, 0xc1180000, 0xc1100000, 0xc1080000
    .word 0xc1000000, 0xc0f00000, 0xc0e00000, 0xc0d00000, 0xc0c00000, 0xc0b00000, 0xc0a00000, 0xc0900000
    .word 0xc0800000, 0xc0600000, 0xc0400000, 0xc0200000, 0xc0000000, 0xbfc00000, 0xbf800000, 0xbf000000
    .word 0x00000000, 0x3f000000, 0x3f800000, 0x3fc00000, 0x40000000, 0x40200000, 0x40400000, 0x40600000
    .word 0x40800000, 0x40900000, 0x40a00000, 0x40b00000, 0x40c00000, 0x40d00000, 0x40e00000, 0x40f00000
    .word 0x41000000, 0x41080000, 0x41100000, 0x41180000, 0x41200000, 0x41280000, 0x41300000, 0x41380000
    .word 0x41400000, 0x41480000, 0x41500000, 0x41580000, 0x41600000, 0x41680000, 0x41700000, 0x41780000
CONST:
    .word 0xc1800000    ; clamp -16.0f
    .word 0x3fb8aa3b    ; log2(e)
    .word 0x39218489    ; c6 = ln2^6/720
    .word 0x3aaec3ff    ; c5
    .word 0x3c1d955b    ; c4
    .word 0x3d635847    ; c3
    .word 0x3e75fdf0    ; c2
    .word 0x3f317218    ; c1 = ln2
    .word 0x3f800000    ; c0 = 1.0
GUARD0:
    .word 0xDEADBEEF
GUARD1:
    .word 0xCAFEBABE
    .org 0x2000
Y:
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .org 0x2100
GUARD2:
    .word 0x5EED1234
