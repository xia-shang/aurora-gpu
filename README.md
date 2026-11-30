# Aurora GPU
Aurora is a clean-sheet, fully open-source SIMT GPU: a Chisel-generated RTL core
simulated with Verilator, the AISA v1 instruction set, a dependency-free Python
assembler and reference emulator, and a documented path from raw command
buffers to a Vulkan 1.3 ICD. It is deliberately built layer by layer so that
the ISA, memory model, driver ABI, and verification claims can all be read and
reproduced end to end; the compute path is the current bring-up focus, graphics
and Vulkan are specified targets rather than working features, and every
interface that does not exist yet is labelled as such.

## Architecture
```
 Vulkan application                         (planned: libvulkan_aurora.so)
        │
        ▼
 libaurora: BOs, command buffers, fences    (planned)
        │  AISA code + Aurora command buffer (ACB)
 ───────┼──────────────────────────────────────────────────────────────
        │  PCIe BAR0 (MMIO) + bus-master DMA (planned)
 ┌──────▼──────────────────────────────────────────────────────────────┐
 │ AuroraTop (implemented subset)                                      │
 │  HostBus → launch regs → per-CU scheduler → CU0..CU1                 │
 │                                      │  SIMT core + L1I/L1D + smem  │
 │                                      └────────────► shared L2       │
 │  CommandProcessor → DrawEngine → raster → FS → ROP   (planned)      │
 └─────────────────────────────────────────────────────────────────────┘
        │
        ▼
   AXI4 master → DRAM (target; Verilator TB models 256 MiB)
```

The current `AuroraTop` implements the host register file, workgroup launch,
two `ComputeUnit`s with 32-lane SIMT cores, private 8 KiB L1I/16 KiB L1D, 32 KiB
shared memory, a shared 256 KiB L2, and a 512-bit memory port. The command
processor, MMU/TLB, rasterizer, ROP, texture unit, MMA unit, PCIe, and driver
do not exist yet.

## Repository layout
| Path | Contents |
|---|---|
| `docs/` | Vision, ISA, architecture, memory model, driver API, Vulkan, verification, roadmap, build, host integration |
| `hw/src/main/scala/aurora/` | Chisel RTL: `SIMTCore`, `ALU`, `FPU`, `Memory`, `ComputeUnit`, `AuroraTop`, `ISA`, `Host`, config/bundles |
| `hw/src/test/scala/aurora/` | Empty; module testbenches are a roadmap item |
| `sw/aurora_asm/` | AISA assembler, encoder (`isa.py`), reference emulator, CLI |
| `tests/` | 57 Python tests, five sample AISA programs, smoke-image generator |
| `sim/main.cpp` | Verilator testbench: flat 256 MiB memory, host MMIO, dumps/PPM |
| `scripts/` | `env.sh`, `sbt.sh`, `build_sim.sh` |
| `build/`, `hw/build/`, `.tools/` | Generated artifacts and the self-contained toolchain cache (git-ignored) |

## Quick start
```sh
source scripts/env.sh

# Python assembler/emulator tests (57 tests)
PYTHONPATH=sw python3 -m unittest discover -s tests

# Assemble and run vecadd in the reference emulator
PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/vecadd.s \
    -o build/vecadd.hex --bin build/vecadd.bin --image build/vecadd.img
PYTHONPATH=sw python3 -m aurora_asm.emu build/vecadd.bin \
    --grid 1,1,1 --block 32,1,1 --load build/vecadd.img --dump 0x2000:0x20

# Build the RTL and Verilator simulator
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"
scripts/build_sim.sh

# Run the smoke image (writes to 0x1200; completion is still under debug)
python3 tests/make_smoke.py build/smoke.img
./build/obj_dir/aurora_sim --image build/smoke.img --grid 1 --block 32 \
    --dump build/smoke.out --dump-addr 0x1200 --dump-size 128
```

## Current status
| Component | Status |
|---|---|
| AISA v1 spec, assembler, reference emulator | Implemented; 57 tests pass |
| Chisel SIMT core (ALU/FP/MEM/CTRL/MISC subset) | In progress; RTL completion/placement under debug |
| L1I/L1D/L2/shared memory | Implemented, direct-mapped, 64 B lines, no MMU/coalescer |
| Workgroup launch and barriers | Implemented / in progress |
| MMU, TLB, atomics, coalescer | Planned |
| Graphics (VS/PA/raster/FS/ROP) | Planned |
| Command processor, ring, DMA, PCIe | Planned; simplified MMIO launch exists |
| `libaurora`, Linux driver | Planned |
| Vulkan 1.3 ICD and SPIR-V lowering | Planned; no conformance claim |
| MMA / AI matrix unit | Planned |
| Host integration (XiangShan, IOMMU, MSI) | Planned |
| CI, module testbenches, coverage | Planned |

## Documentation
- [Vision and scope](docs/00-vision.md)
- [AISA v1 ISA](docs/01-isa.md)
- [Architecture](docs/02-architecture.md) — target view; see the status notes
- [Memory model](docs/03-memory-model.md)
- [Driver API](docs/04-driver-api.md)
- [Vulkan 1.3 subset](docs/05-vulkan.md)
- [Verification](docs/06-verification.md)
- [Roadmap](docs/07-roadmap.md)
- [Build and run](docs/08-build.md)
- [Host integration](docs/09-host-integration.md)

## License and contributing
Aurora is licensed under the **Apache License 2.0**; see `LICENSE`.

Contributions are welcome. Start with `docs/00-vision.md`,
`docs/01-isa.md`, and `docs/08-build.md`, run the Python tests before and after
your change, and keep the RTL, `sw/aurora_asm/isa.py`, and `docs/01-isa.md`
in sync. New interfaces must be labelled implemented or target, as the rest of
these documents are.
