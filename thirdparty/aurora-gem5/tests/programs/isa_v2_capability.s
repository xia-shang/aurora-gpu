; isa_v2_capability.s -- gem5 arch-gate vector for the AISA capability ABI.
;
; Reads the v2 capability descriptor through the special-register file and
; stores it for the gate to compare:
;
;   0x2000  S2R %isa_version   = 0x00020000 (AISA v2.0, major/minor in 15:8/7:0)
;   0x2004  S2R %isa_features  = 0x000001ff (bits 0..8, docs/16 §3.4/§8.3)
;   0x2008  S2R %warps_per_cta = 1 for this single-warp dispatch
;
; The same constants are emitted by the toolchain in the .note.aurora.isa
; ELF note and the `--capability` JSON file (sw/aurora_asm/capability.py).
;
; SPDX-License-Identifier: Apache-2.0
    .text
    .kernel isa_v2_capability

    S2R R2, %isa_version
    S2R R3, %isa_features
    S2R R4, %warps_per_cta
    MOV R10, 0x2000
    MOV R11, 0
    STG [R10], R2
    STG [R10+4], R3
    STG [R10+8], R4
    EXIT
