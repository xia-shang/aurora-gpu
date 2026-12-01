; mmu_fault.s -- deliberate Sv39 page fault for the SoC MMU test.
;
; The firmware maps VA 0x4000_0000..0x4000_1fff (two 4 KiB leaves) and leaves
; VA 0x4000_2000 unmapped. This kernel loads from the unmapped page; the CU must
; report ISA fault code 3 (page fault), export the faulting virtual address on
; MMU_FAULT_ADDR and leave the detailed MMU code (invalid PTE) on MMU_FAULT.
    .text
    .kernel mmu_fault

    MOV R4, 0x2000          ; low 32 bits of 0x40002000
    MOV R5, 0               ; high half of the 64-bit VA
    MOV R6, 1
    SHL R6, R6, 30          ; 0x40000000
    IADD R4, R4, R6         ; VA = 0x40002000
    LDG R7, [R4]            ; unmapped: page fault
    EXIT
