/* SoC linker script.
 *
 * Firmware lives at the bottom of the 4 MiB SRAM. The GPU code buffer is at
 * 0x40000, GPU data buffers at 0x10000..0x12000, and the stack grows down from
 * 0xF000. The firmware image must stay below 0xF000. */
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
        *(COMMON)
        __bss_end = .;
    }

    /* Keep the reset/stack region out of the image. */
    _stack_top = 0x0000F000;
}
