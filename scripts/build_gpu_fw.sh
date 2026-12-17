#!/usr/bin/env bash
# Build the GPU firmware image for the in-GPU PicoRV32 control processor.
#
#   scripts/build_gpu_fw.sh [--clean]
#
# Outputs:
#   build/gpu-fw/gpu_fw.elf   linked RV32I ELF
#   build/gpu-fw/gpu_fw.bin   flat image loaded into the 16 KiB MCU SRAM
#   build/gpu-fw/gpu_fw.lst   disassembly
#
# Uses the repository toolchain under .tools/riscv; override RISCV=/path/to/bin.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RISCV="${RISCV:-$ROOT/.tools/riscv/usr/bin}"
CC="$RISCV/riscv64-unknown-elf-gcc"
OBJCOPY="$RISCV/riscv64-unknown-elf-objcopy"
OBJDUMP="$RISCV/riscv64-unknown-elf-objdump"
SRC="$ROOT/sw/gpu-fw"
OUT="$ROOT/build/gpu-fw"

if [[ "${1:-}" == "--clean" ]]; then
    rm -rf "$OUT"
    exit 0
fi

if [[ ! -x "$CC" ]]; then
    echo "error: $CC not found" >&2
    echo "       run scripts/bootstrap-toolchain.sh or set RISCV=/path/to/bin" >&2
    exit 1
fi

mkdir -p "$OUT"
ARCH=(-march=rv32i -mabi=ilp32 -mno-relax)
# The MCU has a 16 KiB private SRAM; -Os keeps the control-plane image
# (scheduler + kernel command interface ring + IOMMU self-test) bounded.
CFLAGS=(-Os -g -ffreestanding -fno-builtin -nostdlib -nostartfiles
        -Wall -Wextra -Werror -I"$SRC")
LDFLAGS=(-T "$SRC/link.ld" -nostdlib -nostartfiles -Wl,--no-relax)

echo "== building GPU firmware (RV32I) =="
"$CC" "${ARCH[@]}" "${CFLAGS[@]}" "${LDFLAGS[@]}" \
    "$SRC/start.S" "$SRC/main.c" -o "$OUT/gpu_fw.elf"
"$OBJCOPY" -O binary "$OUT/gpu_fw.elf" "$OUT/gpu_fw.bin"
"$OBJDUMP" -d "$OUT/gpu_fw.elf" > "$OUT/gpu_fw.lst"

size=$(wc -c < "$OUT/gpu_fw.bin")
echo "== gpu_fw.bin: ${size} bytes (limit 16384) =="
if (( size > 16384 )); then
    echo "error: firmware image exceeds the 16 KiB MCU SRAM" >&2
    exit 1
fi
echo "   elf: $OUT/gpu_fw.elf"
echo "   bin: $OUT/gpu_fw.bin"
