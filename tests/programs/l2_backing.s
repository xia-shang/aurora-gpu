; l2_backing.s -- G4.2g.2 compressed backing read elision (opt-in L2X).
;
; Launch: grid (1,1,1), block (32,1,1) so 32 lanes cover one 128 B L2 line.
; Lane i reads+same-value-stores an all-zero 128 B line A at 0x30000
; (allocate + dirty), then reads four nonzero lines B..E at 0x40000..0x70000
; which alias the same 512-set L2 set (stride 0x10000). Filling B..E evicts A,
; so L2 writes its dirty zero line to the compressed backing sidecar (absorbed
; without a backing write). The final read of A misses L2 but hits the
; compressed backing entry (no backing read) and returns zero. The lane
; stores that zero to 0x2000+4*tid so tests/run_l2_line128_sim.py proves the
; on/off/emulator result and the compressed-backing counters.

    .text
    .kernel l2_backing

    S2R R1, %tid.x
    SHL R2, R1, 2
    MOV R4, 3
    SHL R4, R4, 16
    IADD R4, R4, R2
    LDG R6, [R4]            ; allocate zero line A in L2
    STG [R4], R6            ; same-zero store -> A dirty (already compressed)
    MOV R16, 4
    SHL R16, R16, 16
    IADD R16, R16, R2
    LDG R8, [R16]           ; B
    MOV R16, 5
    SHL R16, R16, 16
    IADD R16, R16, R2
    LDG R9, [R16]           ; C
    MOV R16, 6
    SHL R16, R16, 16
    IADD R16, R16, R2
    LDG R10, [R16]          ; D
    MOV R16, 7
    SHL R16, R16, 16
    IADD R16, R16, R2
    LDG R11, [R16]          ; E evicts A -> compressed backing absorbs zero line
    LDG R12, [R4]           ; reread A -> L2 miss + compressed backing read hit
    MOV R14, 0x2000
    IADD R14, R14, R2
    STG [R14], R12
    EXIT

    .data
    .org 0x40000
    .word 0x11110000, 0x11110001, 0x11110002, 0x11110003, 0x11110004, 0x11110005, 0x11110006, 0x11110007
    .word 0x11110008, 0x11110009, 0x1111000a, 0x1111000b, 0x1111000c, 0x1111000d, 0x1111000e, 0x1111000f
    .word 0x11110010, 0x11110011, 0x11110012, 0x11110013, 0x11110014, 0x11110015, 0x11110016, 0x11110017
    .word 0x11110018, 0x11110019, 0x1111001a, 0x1111001b, 0x1111001c, 0x1111001d, 0x1111001e, 0x1111001f
    .org 0x50000
    .word 0x22220000, 0x22220001, 0x22220002, 0x22220003, 0x22220004, 0x22220005, 0x22220006, 0x22220007
    .word 0x22220008, 0x22220009, 0x2222000a, 0x2222000b, 0x2222000c, 0x2222000d, 0x2222000e, 0x2222000f
    .word 0x22220010, 0x22220011, 0x22220012, 0x22220013, 0x22220014, 0x22220015, 0x22220016, 0x22220017
    .word 0x22220018, 0x22220019, 0x2222001a, 0x2222001b, 0x2222001c, 0x2222001d, 0x2222001e, 0x2222001f
    .org 0x60000
    .word 0x33330000, 0x33330001, 0x33330002, 0x33330003, 0x33330004, 0x33330005, 0x33330006, 0x33330007
    .word 0x33330008, 0x33330009, 0x3333000a, 0x3333000b, 0x3333000c, 0x3333000d, 0x3333000e, 0x3333000f
    .word 0x33330010, 0x33330011, 0x33330012, 0x33330013, 0x33330014, 0x33330015, 0x33330016, 0x33330017
    .word 0x33330018, 0x33330019, 0x3333001a, 0x3333001b, 0x3333001c, 0x3333001d, 0x3333001e, 0x3333001f
    .org 0x70000
    .word 0x44440000, 0x44440001, 0x44440002, 0x44440003, 0x44440004, 0x44440005, 0x44440006, 0x44440007
    .word 0x44440008, 0x44440009, 0x4444000a, 0x4444000b, 0x4444000c, 0x4444000d, 0x4444000e, 0x4444000f
    .word 0x44440010, 0x44440011, 0x44440012, 0x44440013, 0x44440014, 0x44440015, 0x44440016, 0x44440017
    .word 0x44440018, 0x44440019, 0x4444001a, 0x4444001b, 0x4444001c, 0x4444001d, 0x4444001e, 0x4444001f
