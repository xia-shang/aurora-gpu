# Command-processor unit testbench

`cp_tb.cpp` is a Verilator bench for
[`CommandProcessor`](../../hw/src/main/scala/aurora/CommandProcessor.scala). It
drives the module's host-visible ports directly (no MMIO shim) and provides:

- a 64 KiB flat memory model with 64-byte line reads and strobed writes,
- a fake launch/CU backend that completes every `KernelLaunch` after two idle
  cycles,
- a fake rasterizer that reports 70 fragments after six cycles.

The submitted ring exercises `NOP`, `DISPATCH`, `FENCE`, `DRAW`, `WRITE_REG` and
`TIMESTAMP`. The checks cover:

- the exact launch sequence for the dispatch grid (3 workgroups), VS grid
  (2 workgroups) and FS grid (ceil(70/32) = 3 workgroups),
- the rasterizer programming (`vertexBase`, `triCount`, `fragBase`,
  `countAddr`, `width`, `height`),
- fence acknowledgement history (`FENCE 0x11`, DRAW's host fence `0x77`,
  `FENCE 0x88`), IRQ status and the IRQ output,
- `WRITE_REG` into the scratch register file and the 64-bit `TIMESTAMP` store.

## Run

From the repository root, with the toolchain and Chisel cache in place:

```sh
tests/cp/run.sh
```

The script elaborates `hw/build/rtl-cp/CommandProcessor.sv` through
`aurora.CommandProcessorGen` unless `SKIP_RTL=1` is set and the file already
exists, then builds `build/cp_obj_dir/cp_tb` with Verilator and runs it. A
passing run prints:

```
CP unit test: 0 failure(s), ... cycles, ... mem reqs, 8 launches, 1 raster starts
PASS
```
