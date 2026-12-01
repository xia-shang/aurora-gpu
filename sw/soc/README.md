# Aurora SoC firmware

Bare-metal RV32I firmware for `AuroraSoC`.

## Build

```sh
make            # assembles the AISA kernels; builds vecadd, triangle and ring images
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
| `build/soc/soc_triangle.bin` | 128×128 triangle firmware |
| `build/soc/soc_triangle32.bin` | 32×32 triangle firmware |
| `build/soc/soc_ring.bin` | vecadd submitted through the command ring (`SOC_CP_RING`) |
| `build/soc/soc_ring_triangle32.bin` | one ring DRAW for the 32×32 triangle |
| `build/soc/triangle_*.bin` | assembled vertex/fragment shaders |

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
| `0x0004_0800` | fragment-shader code (triangle builds) |
| `0x0001_0100` | triangle constants (6 floats) |
| `0x0001_2000` | rasterizer fragment count |
| `0x0002_0000` | triangle fragment buffer |
| `0x0020_0000` | triangle framebuffer |
| `0x0003_0000` | command ring, 256 bytes (ring builds) |
| `0x0003_0100` | DISPATCH/DRAW descriptor (ring builds) |
| `0x0003_0140` | TIMESTAMP target (ring vecadd) |

GPU CSRs are reached at `0x8000_0000` through the SoC's AXI4-Lite bridge.
UART TX is at `0xF000_0000`; writing `0xF000_0004` stops the simulation.

## Flow

1. Probe GPU `MAGIC`/`VERSION`.
2. Copy the embedded AISA kernel to `0x40000`.
3. Fill A/B and poison C.
4. Program `CODE_ADDR`, `GRID`, `BLOCK`, `ENTRY`, `FENCE_SEQ`, `CONTROL`.
5. Poll `STATUS` for done/fault.
6. Verify `C[i] == 4*i + 7` and report through UART and the exit register.

The ring builds (`-DSOC_CP_RING`) replace steps 4–5: they write the command
headers and DISPATCH/DRAW descriptors to `0x30000`, program `CP_RING_BASE`,
`CP_RING_SIZE`, `CP_FENCE_SEQ` and `CP_ENABLE`, ring `CP_RING_TAIL`, then poll
`CP_FENCE_ACK`/`CP_IRQ_STATUS`/`CP_RING_HEAD` until the ring drains. The
triangle ring build submits one DRAW and leaves VS → raster → FS → ROP to the
command processor. Run them with `tests/soc/run_soc.sh --ring` and
`tests/soc/run_soc.sh --ring --triangle32`.

The firmware is freestanding: `-nostdlib -nostartfiles -ffreestanding`, no
libc, no libgcc calls. `start.S` sets `sp`, clears `.bss`, and calls `main`.

## Triangle variants

`soc_triangle.bin` uses a 128×128 target and VS output scale; it reaches the
fragment shader but is too slow for the current `-O0` SoC simulation window.
`soc_triangle32.bin` (`-DSOC_TRIANGLE_SMALL`) uses a 32×32 viewport scale and a
32-pixel FS row stride, and completes in ~146k SoC cycles (including firmware
load). The command-ring DRAW variant completes in ~141k cycles. The testbench
verifies the framebuffer and writes `build/soc/triangle32.ppm`.
