/* Aurora SoC bare-metal firmware entry point. */
    .section .text.init, "ax", @progbits
    .globl _start
    .type _start, @function
_start:
    la sp, _stack_top
    la t0, __bss_start
    la t1, __bss_end
    j 2f
1:
    sw zero, 0(t0)
    addi t0, t0, 4
2:
    bltu t0, t1, 1b
    call main
    /* main normally never returns; report a failure if it does. */
    li t0, 0xF0000004
    li t1, 0x0000DEAD
    sw t1, 0(t0)
3:
    j 3b
    .size _start, . - _start
