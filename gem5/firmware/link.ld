/* Aurora gem5 bare-metal firmware linker script.
 *
 * The firmware is linked at 0x20000, above the AISA scratch window
 * (0x1000..0x3000) and below the AISA code buffer (0x40000).  The stack grows
 * down from 0x1f000, so the firmware image must stay below 0x40000. */
OUTPUT_ARCH("riscv")
ENTRY(_start)

SECTIONS
{
    . = 0x20000;
    .text : {
        *(.text.init)
        *(.text*)
    }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    .bss : {
        __bss_start = .;
        *(.bss*)
        *(COMMON)
        __bss_end = .;
    }

    _stack_top = 0x0001f000;

    ASSERT(. < 0x40000, "firmware image overlaps the AISA code buffer at 0x40000")
}
