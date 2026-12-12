; cp_fault.s -- deliberate ISA trap for the G7.6b SoC fault-evidence test.
;
; The kernel is copied to GPU_KERNEL_CODE (0x40000) and dispatched through a
; CP ring. The first instruction is a MOV, the second is TRAP, so the CU must
; report ISA fault code 6 at PC = codeAddr + 8, lane 0 / warp 0, with no memory
; operand (address 0, access 0). That makes the CP's per-context PC/opcode
; evidence exact and checkable from firmware.
    .text
    .kernel cp_fault

    MOV R1, 0x1234
    TRAP
    EXIT
