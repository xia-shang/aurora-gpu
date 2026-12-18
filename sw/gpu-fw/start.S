/*
 * Aurora GPU firmware entry point (RV32IC with fixed 32-bit entry/IRQ code, PicoRV32).
 *
 * The core boots from the private 16 KiB SRAM at 0x0000_0000.  PicoRV32 enters
 * at PROGADDR_RESET (0) and takes IRQs at PROGADDR_IRQ (0x10); the firmware
 * installs a tiny trap stub there even though the demo scheduler polls the
 * mailbox/status registers instead of taking interrupts.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
    .section .text.init, "ax", @progbits
    .option norvc
    .globl _start
    .type _start, @function
_start:
    j       _boot
    .org    0x10
    j       _irq_entry

_boot:
    la      sp, _stack_top
    la      t0, __bss_start
    la      t1, __bss_end
1:
    bgeu    t0, t1, 2f
    sw      zero, 0(t0)
    addi    t0, t0, 4
    j       1b

2:
    call    main
3:
    j       3b

_irq_entry:
    /* PicoRV32 jumps here with the interrupted PC saved in q0 (x32) and the
     * serviced IRQ mask in q1 because ENABLE_REGS_16_31/QREGS are on.  Save
     * every caller-saved register the C handler may clobber *and* all four q
     * registers: the firmware supports nested/re-entrant IRQ dispatch, so a
     * later entry or a handler helper may overwrite q0/q1.  The C handler
     * restores q0/q1 before retirq, which is what makes nested delivery safe. */
    addi    sp, sp, -80
    sw      ra, 60(sp)
    sw      t0, 56(sp)
    sw      t1, 52(sp)
    sw      t2, 48(sp)
    sw      a0, 44(sp)
    sw      a1, 40(sp)
    sw      a2, 36(sp)
    sw      a3, 32(sp)
    sw      a4, 28(sp)
    sw      a5, 24(sp)
    sw      a6, 20(sp)
    sw      a7, 16(sp)
    sw      t3, 12(sp)
    sw      t4, 8(sp)
    sw      t5, 4(sp)
    sw      t6, 0(sp)
    /* Save the interrupt-controller q registers (getq t0, qN). */
    .word   0x0000428b          /* getq t0, q0 */
    sw      t0, 64(sp)
    .word   0x0000c28b          /* getq t0, q1 */
    sw      t0, 68(sp)
    .word   0x0001428b          /* getq t0, q2 */
    sw      t0, 72(sp)
    .word   0x0001c28b          /* getq t0, q3 */
    sw      t0, 76(sp)
    call    irq_handler
    lw      t0, 64(sp)
    .word   0x0202a00b          /* setq q0, t0 */
    lw      t0, 68(sp)
    .word   0x0202a08b          /* setq q1, t0 */
    lw      t0, 72(sp)
    .word   0x0202a10b          /* setq q2, t0 */
    lw      t0, 76(sp)
    .word   0x0202a18b          /* setq q3, t0 */
    lw      ra, 60(sp)
    lw      t0, 56(sp)
    lw      t1, 52(sp)
    lw      t2, 48(sp)
    lw      a0, 44(sp)
    lw      a1, 40(sp)
    lw      a2, 36(sp)
    lw      a3, 32(sp)
    lw      a4, 28(sp)
    lw      a5, 24(sp)
    lw      a6, 20(sp)
    lw      a7, 16(sp)
    lw      t3, 12(sp)
    lw      t4, 8(sp)
    lw      t5, 4(sp)
    lw      t6, 0(sp)
    addi    sp, sp, 80
    .word   0x0400000b          /* retirq */

    .size _start, .-_start
