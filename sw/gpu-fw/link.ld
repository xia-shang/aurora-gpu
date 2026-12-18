/*
 * Aurora GPU firmware link script.
 *
 * The image is loaded at 0x0000_0000 into the MCU's private 16 KiB SRAM and
 * must stay below 0x4000 (the MCU MMIO window starts there).  The stack grows
 * down from 0x4000, the top of SRAM and immediately below the MMIO window.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
OUTPUT_ARCH("riscv")
ENTRY(_start)

SECTIONS
{
    . = 0x00000000;
    .text : {
        *(.text.init)
        *(.text*)
    }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    .bss : {
        __bss_start = .;
        *(.bss*)
        *(.sbss*)
        *(.scommon*)
        *(COMMON)
        __bss_end = .;
    }

    _stack_top = 0x00004000;

    /* Bare-metal firmware uses no C unwind tables; keep them out of the
     * 16 KiB SRAM image to preserve stack headroom. */
    /DISCARD/ : { *(.eh_frame*) *(.comment) }

    ASSERT(. <= 0x00004000, "gpu firmware image exceeds the 16 KiB MCU SRAM")
}
