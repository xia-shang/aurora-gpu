# Third-party notices and provenance

Aurora itself is licensed under the Apache License 2.0 (see `LICENSE`).
External components used or referenced by this repository keep their own
licences; nothing here relicenses them.

## Vendored/submodule components

- `thirdparty/picorv32` — PicoRV32 (ISC License, see
  `thirdparty/picorv32/COPYING`). Used as the GPU MCU core.
- `thirdparty/gem5` and `thirdparty/aurora-gem5` — gem5 and Aurora's gem5
  overlay (BSD-3-Clause style licence, see `thirdparty/gem5/LICENSE` and the
  overlay's own files).

## External tools (not redistributed here)

Build and verification tools installed under `.tools/` or the host system
(Verilator, LLVM, glslang, Vulkan headers/loader, SBT/Scala/Chisel/firtool,
the RISC-V toolchain, Python packages) are not part of Aurora's source and
retain their respective licences. Do not copy their sources into this tree.

## Architecture provenance

`docs/22-modern-gpu-architecture.md` is Aurora's own generic architecture
description using common GPU discipline terms. No vendor source code,
firmware/microcode blob, register table or documentation text/table/figure is
copied into this repository. Any code adapted from a permissively licensed
open-source project must preserve its notice and be recorded here before
merging; GPL-only driver code must not be copied into this Apache-2.0 tree.
Aurora has its own ISA/ABI and claims no compatibility with any other GPU or
driver.
