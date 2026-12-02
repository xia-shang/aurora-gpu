/*
 * Aurora GPU firmware entry point (RV32I, PicoRV32).
 *
 * The core boots from the private 16 KiB SRAM at 0x0000_0000.  PicoRV32 enters
 * at PROGADDR_RESET (0) and takes IRQs at PROGADDR_IRQ (0x10); the firmware
 * installs a tiny trap stub there even though the demo scheduler polls the
 * mailbox/status registers instead of taking interrupts.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
    .section .text.init, "ax", @progbits
    .globl _start
    .type _start, @function
_start:
    j       _boot
    .org    0x10
    j       _irq_stub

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

_irq_stub:
    /* No IRQ handler in the bring-up firmware: a spurious interrupt parks
     * here.  The scheduler is polled, so no IRQ should arrive unless the host
     * explicitly enables MCU_IRQ_MASK bit 0. */
    j       _irq_stub

    .size _start, .-_start
