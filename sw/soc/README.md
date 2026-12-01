# Aurora SoC firmware

Bare-metal RV32I firmware for `AuroraSoC`.

## Build

```sh
make            # assembles the AISA kernel, builds build/soc/soc_firmware.bin
make clean
```

The RISC-V toolchain is expected at `../../.tools/riscv/usr/bin`; override with
`make RISCV=/path/to/riscv64-unknown-elf/bin`. See [`docs/soc.md`](../../docs/soc.md)
for the rootless toolchain install commands.

The build produces:

| File | Contents |
|---|---|
| `build/soc/vecadd.bin` | assembled AISA kernel |
| `build/soc/vecadd_kernel.h` | kernel as a C `unsigned int[]` |
| `build/soc/soc_firmware.elf` | firmware ELF |
| `build/soc/soc_firmware.bin` | flat binary loaded by the testbench at 0 |
| `build/soc/soc_firmware.lst` | disassembly |

## Memory layout

| Address | Contents |
|---|---|
| `0x0000_0000` | firmware image (load address) |
| `0x0000_3000` | status word (`0x600D_0000` on success) |
| `0x0000_f000` | initial stack pointer |
| `0x0001_0000` | A[32] |
| `0x0001_0080` | B[32] |
| `0x0001_1000` | C[32] |
| `0x0004_0000` | GPU kernel code copied by `main()` |

GPU CSRs are reached at `0x8000_0000` through the SoC's AXI4-Lite bridge.
UART TX is at `0xF000_0000`; writing `0xF000_0004` stops the simulation.

## Flow

1. Probe GPU `MAGIC`/`VERSION`.
2. Copy the embedded AISA kernel to `0x40000`.
3. Fill A/B and poison C.
4. Program `CODE_ADDR`, `GRID`, `BLOCK`, `ENTRY`, `FENCE_SEQ`, `CONTROL`.
5. Poll `STATUS` for done/fault.
6. Verify `C[i] == 4*i + 10` and report through UART and the exit register.

The firmware is freestanding: `-nostdlib -nostartfiles -ffreestanding`, no
libc, no libgcc calls. `start.S` sets `sp`, clears `.bss`, and calls `main`.
