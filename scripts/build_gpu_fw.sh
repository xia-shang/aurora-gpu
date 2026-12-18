#!/usr/bin/env bash
# Build the GPU firmware image for the in-GPU PicoRV32 control processor.
#
#   scripts/build_gpu_fw.sh [--clean]
#
# Outputs:
#   build/gpu-fw/gpu_fw.elf   linked RV32IC ELF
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
ARCH=(-march=rv32ic -mabi=ilp32 -mrelax)
# The MCU has a 16 KiB private SRAM; the PicoRV32 core enables the compact
# instruction extension (RV32IC) and -Os keeps the control-plane image
# (scheduler + control ring + IOMMU self-test + SHA-256/rollback + packet
# producer + hardware CQ integration) inside the 16 KiB image limit.
# The firmware is freestanding and uses no C++ exceptions/unwinding, so drop
# the unused .eh_frame table (248 B) to preserve SRAM stack headroom.
CFLAGS=(-Os -fno-optimize-sibling-calls -msave-restore
        -fno-asynchronous-unwind-tables -fno-unwind-tables -g
        -ffreestanding -fno-builtin -nostdlib -nostartfiles -Wall -Wextra
        -Werror -I"$SRC")
LDFLAGS=(-T "$SRC/link.ld" -nostdlib -nostartfiles)
# -msave-restore uses the toolchain's tiny RV32 save/restore millicode.
GCCLIB="$("$CC" "${ARCH[@]}" -print-libgcc-file-name)"

# -mrelax lets the linker shrink intra-image calls to JAL/JALR forms; the
# packed CRC/relaxed call targets stay inside the 16 KiB image and PicoRV32
# executes the resulting RV32IC instructions unchanged.
echo "== building GPU firmware (RV32IC) =="
"$CC" "${ARCH[@]}" "${CFLAGS[@]}" "${LDFLAGS[@]}" \
    "$SRC/start.S" "$SRC/main.c" "$GCCLIB" -o "$OUT/gpu_fw.elf"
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
