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

## Architecture references (documentation only)

`docs/22-amd-open-architecture.md` refers to publicly available AMD GPU
documentation (RDNA 4 / CDNA 4 ISA reference guides, AMD GPU ISA XML, GPUOpen
material) and to open-source projects (Mesa RADV/RadeonSI, LLVM AMDGPU,
Linux `amdgpu`) only as architectural references.

- No AMD source code, firmware/microcode blob, VBIOS table, proprietary
  register header or manual text/table/figure is copied into this repository.
- Linux kernel `amdgpu` code (GPL-2.0) must not be copied into this
  Apache-2.0 tree.
- If any code is ever adapted from a permissively licensed open-source
  project (e.g. MIT Mesa or Apache-2.0-with-LLVM-exception LLVM), preserve the
  original copyright/licence notice and add an entry here before merging.
- Aurora does not claim AMD ISA/ABI/driver compatibility and does not use AMD
  trademarks to promote the project.
