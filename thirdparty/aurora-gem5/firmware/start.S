/* Aurora gem5 bare-metal firmware entry point (RV64). */
    .section .text.init, "ax", @progbits
    .globl _start
    .type _start, @function
_start:
    la sp, _stack_top
    la t0, __bss_start
    la t1, __bss_end
    j 2f
1:
    sd zero, 0(t0)
    addi t0, t0, 8
2:
    bltu t0, t1, 1b
    call main
    /* main normally never returns; exit with a failure marker if it does. */
    li a0, 0xdead
    .word 0x4200007b
3:
    j 3b
    .size _start, . - _start
