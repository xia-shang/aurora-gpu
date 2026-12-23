# Aurora SoC firmware build.
#
#   make            build build/soc/soc_firmware.bin (and .elf/.lst)
#   make clean
#
# Requires the rootless RISC-V toolchain under .tools/riscv (see
# docs/soc.md). Override RISCV=/path/to/bin if a system cross-GCC is used.

ROOT := ../..
BUILD := $(ROOT)/build/soc
RISCV ?= $(ROOT)/.tools/riscv/usr/bin
CC := $(RISCV)/riscv64-unknown-elf-gcc
OBJCOPY := $(RISCV)/riscv64-unknown-elf-objcopy
OBJDUMP := $(RISCV)/riscv64-unknown-elf-objdump
PYTHON ?= python3

KERNEL_SRC := kernels/vecadd.s
KERNEL_BIN := $(BUILD)/vecadd.bin
KERNEL_HDR := $(BUILD)/vecadd_kernel.h
UMA_KERNEL_SRC := kernels/vecadd_uma.s
UMA_KERNEL_BIN := $(BUILD)/vecadd_uma.bin
UMA_KERNEL_HDR := $(BUILD)/vecadd_uma_kernel.h
MMU_KERNEL_SRC := kernels/vecadd_mmu.s
MMU_KERNEL_BIN := $(BUILD)/vecadd_mmu.bin
MMU_KERNEL_HDR := $(BUILD)/vecadd_mmu_kernel.h
MMU64_KERNEL_SRC := kernels/vecadd_mmu64.s
MMU64_KERNEL_BIN := $(BUILD)/vecadd_mmu64.bin
MMU64_KERNEL_HDR := $(BUILD)/vecadd_mmu64_kernel.h
FAULT_KERNEL_SRC := kernels/mmu_fault.s
FAULT_KERNEL_BIN := $(BUILD)/mmu_fault.bin
FAULT_KERNEL_HDR := $(BUILD)/mmu_fault_kernel.h
CP_FAULT_KERNEL_SRC := kernels/cp_fault.s
CP_FAULT_KERNEL_BIN := $(BUILD)/cp_fault.bin
CP_FAULT_KERNEL_HDR := $(BUILD)/cp_fault_kernel.h
FIXTURE_DIR := $(ROOT)/tests/soc/fixtures
PREEMPT_KERNEL_SRC := $(FIXTURE_DIR)/preempt_grid_soc.s
PREEMPT_KERNEL_BIN := $(BUILD)/preempt_grid_soc.bin
PREEMPT_KERNEL_HDR := $(BUILD)/preempt_grid_kernel.h
VS_SRC := kernels/triangle_vs.s
FS_SRC := kernels/triangle_fs.s
FS32_SRC := kernels/triangle_fs32.s
VS_BIN := $(BUILD)/triangle_vs.bin
FS_BIN := $(BUILD)/triangle_fs.bin
FS32_BIN := $(BUILD)/triangle_fs32.bin
VS_HDR := $(BUILD)/triangle_vs_kernel.h
FS_HDR := $(BUILD)/triangle_fs_kernel.h
FS32_HDR := $(BUILD)/triangle_fs32_kernel.h
ELF := $(BUILD)/soc_firmware.elf
BIN := $(BUILD)/soc_firmware.bin
TRI_ELF := $(BUILD)/soc_triangle.elf
TRI_BIN := $(BUILD)/soc_triangle.bin
TRI32_ELF := $(BUILD)/soc_triangle32.elf
TRI32_BIN := $(BUILD)/soc_triangle32.bin
RING_ELF := $(BUILD)/soc_ring.elf
RING_BIN := $(BUILD)/soc_ring.bin
RING_MULTI_ELF := $(BUILD)/soc_ring_multi.elf
RING_MULTI_BIN := $(BUILD)/soc_ring_multi.bin
RING_TRI32_ELF := $(BUILD)/soc_ring_triangle32.elf
RING_TRI32_BIN := $(BUILD)/soc_ring_triangle32.bin
MMU_ELF := $(BUILD)/soc_mmu.elf
MMU_BIN := $(BUILD)/soc_mmu.bin
UMA_ELF := $(BUILD)/soc_uma.elf
UMA_BIN := $(BUILD)/soc_uma.bin
RING_PREEMPT_ELF := $(BUILD)/soc_ring_preempt.elf
RING_PREEMPT_BIN := $(BUILD)/soc_ring_preempt.bin
BOOT_MCU_ELF := $(BUILD)/soc_boot_mcu.elf
BOOT_MCU_BIN := $(BUILD)/soc_boot_mcu.bin
FAULT_MEM_ELF := $(BUILD)/soc_fault_mem.elf
FAULT_MEM_BIN := $(BUILD)/soc_fault_mem.bin
FAULT_CP_ELF := $(BUILD)/soc_fault_cp.elf
FAULT_CP_BIN := $(BUILD)/soc_fault_cp.bin
FAULT_MCU_ELF := $(BUILD)/soc_fault_mcu.elf
FAULT_MCU_BIN := $(BUILD)/soc_fault_mcu.bin
FAULT_DMA_ELF := $(BUILD)/soc_fault_dma.elf
FAULT_DMA_BIN := $(BUILD)/soc_fault_dma.bin
FAULT_IOMMU_ELF := $(BUILD)/soc_fault_iommu.elf
FAULT_IOMMU_BIN := $(BUILD)/soc_fault_iommu.bin
SHARED_REDUCE_KERNEL_SRC := kernels/shared_reduce_soc.s
SHARED_REDUCE_KERNEL_BIN := $(BUILD)/shared_reduce_soc.bin
SHARED_REDUCE_KERNEL_HDR := $(BUILD)/shared_reduce_soc_kernel.h
SHARED_REDUCE_ELF := $(BUILD)/soc_shared_reduce.elf
SHARED_REDUCE_BIN := $(BUILD)/soc_shared_reduce.bin
BOARD_SOAK_ELF := $(BUILD)/soc_board_soak.elf
BOARD_SOAK_BIN := $(BUILD)/soc_board_soak.bin
GPU_FW_BIN := $(ROOT)/build/gpu-fw/gpu_fw.bin

ARCH := -march=rv32i -mabi=ilp32 -mno-relax
CFLAGS := $(ARCH) -O2 -g -ffreestanding -fno-builtin -nostdlib -nostartfiles \
          -Wall -Wextra -Werror -I$(BUILD)
LDFLAGS := $(ARCH) -T link.ld -nostdlib -nostartfiles -Wl,--no-relax

.PHONY: all clean check-toolchain

all: $(BIN) $(TRI_BIN) $(TRI32_BIN) $(RING_BIN) $(RING_MULTI_BIN) \
     $(RING_TRI32_BIN) $(MMU_BIN) $(UMA_BIN) $(RING_PREEMPT_BIN) \
     $(BOOT_MCU_BIN) $(FAULT_MEM_BIN) $(FAULT_CP_BIN) $(FAULT_MCU_BIN) \
     $(FAULT_DMA_BIN) $(FAULT_IOMMU_BIN) $(SHARED_REDUCE_BIN) $(BOARD_SOAK_BIN)

check-toolchain:
	@if [ ! -x "$(CC)" ]; then \
	    echo "error: $(CC) not found."; \
	    echo "Install the rootless toolchain described in docs/soc.md, or run"; \
	    echo "  make RISCV=/path/to/riscv64-unknown-elf/bin"; \
	    exit 1; \
	fi

$(BUILD):
	mkdir -p $(BUILD)

$(KERNEL_BIN): $(KERNEL_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(KERNEL_HDR): $(KERNEL_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< vecadd_kernel > $@

$(UMA_KERNEL_BIN): $(UMA_KERNEL_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(UMA_KERNEL_HDR): $(UMA_KERNEL_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< vecadd_uma_kernel > $@

$(MMU_KERNEL_BIN): $(MMU_KERNEL_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(MMU_KERNEL_HDR): $(MMU_KERNEL_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< vecadd_mmu_kernel > $@

$(MMU64_KERNEL_BIN): $(MMU64_KERNEL_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(MMU64_KERNEL_HDR): $(MMU64_KERNEL_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< vecadd_mmu64_kernel > $@

$(FAULT_KERNEL_BIN): $(FAULT_KERNEL_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(FAULT_KERNEL_HDR): $(FAULT_KERNEL_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< mmu_fault_kernel > $@

$(CP_FAULT_KERNEL_BIN): $(CP_FAULT_KERNEL_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(CP_FAULT_KERNEL_HDR): $(CP_FAULT_KERNEL_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< cp_fault_kernel > $@

$(PREEMPT_KERNEL_BIN): $(PREEMPT_KERNEL_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(PREEMPT_KERNEL_HDR): $(PREEMPT_KERNEL_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< preempt_grid_kernel > $@

$(VS_BIN): $(VS_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(FS_BIN): $(FS_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(FS32_BIN): $(FS32_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(VS_HDR): $(VS_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< triangle_vs_kernel > $@

$(FS_HDR): $(FS_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< triangle_fs_kernel > $@

$(FS32_HDR): $(FS32_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< triangle_fs32_kernel > $@

$(ELF): start.S main.c link.ld $(KERNEL_HDR) check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -T link.ld -o $@ start.S main.c

$(TRI_ELF): start.S main.c link.ld $(VS_HDR) $(FS_HDR) check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -DSOC_TRIANGLE -T link.ld -o $@ start.S main.c

$(TRI32_ELF): start.S main.c link.ld $(VS_HDR) $(FS32_HDR) check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -DSOC_TRIANGLE -DSOC_TRIANGLE_SMALL -T link.ld -o $@ start.S main.c

$(RING_ELF): start.S main.c link.ld $(KERNEL_HDR) check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -DSOC_CP_RING -T link.ld -o $@ start.S main.c

$(RING_MULTI_ELF): start.S main.c link.ld $(KERNEL_HDR) $(CP_FAULT_KERNEL_HDR) \
                   $(MMU_KERNEL_HDR) check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -DSOC_CP_RING_MULTI -T link.ld -o $@ start.S main.c

$(RING_TRI32_ELF): start.S main.c link.ld $(VS_HDR) $(FS32_HDR) check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -DSOC_TRIANGLE -DSOC_TRIANGLE_SMALL -DSOC_CP_RING \
	    -T link.ld -o $@ start.S main.c

$(MMU_ELF): start.S main.c link.ld $(MMU_KERNEL_HDR) $(MMU64_KERNEL_HDR) $(FAULT_KERNEL_HDR) check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -DSOC_MMU -T link.ld -o $@ start.S main.c

$(UMA_ELF): start.S main.c link.ld $(UMA_KERNEL_HDR) check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -DSOC_UMA -T link.ld -o $@ start.S main.c

$(RING_PREEMPT_ELF): start.S link.ld $(PREEMPT_KERNEL_HDR) \
                     $(FIXTURE_DIR)/soc_ring_preempt.c \
                     $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_ring_preempt.c

$(BOOT_MCU_ELF): start.S link.ld $(KERNEL_HDR) \
                 $(FIXTURE_DIR)/soc_boot_mcu.c \
                 $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_boot_mcu.c

$(FAULT_MEM_ELF): start.S link.ld $(KERNEL_HDR) \
                  $(FIXTURE_DIR)/soc_fault_mem.c \
                  $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_fault_mem.c

$(FAULT_CP_ELF): start.S link.ld $(KERNEL_HDR) $(CP_FAULT_KERNEL_HDR) \
                 $(FIXTURE_DIR)/soc_fault_cp.c \
                 $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_fault_cp.c

$(FAULT_MCU_ELF): start.S link.ld $(KERNEL_HDR) \
                  $(FIXTURE_DIR)/soc_fault_mcu.c \
                  $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_fault_mcu.c

$(FAULT_DMA_ELF): start.S link.ld $(KERNEL_HDR) \
                  $(FIXTURE_DIR)/soc_fault_dma.c \
                  $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_fault_dma.c

$(FAULT_IOMMU_ELF): start.S link.ld $(KERNEL_HDR) \
                    $(FIXTURE_DIR)/soc_fault_iommu.c \
                    $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_fault_iommu.c

$(BOARD_SOAK_ELF): start.S link.ld $(UMA_KERNEL_HDR) \
                   $(FIXTURE_DIR)/soc_board_soak.c \
                   $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_board_soak.c

$(GPU_FW_BIN): $(ROOT)/scripts/build_gpu_fw.sh $(wildcard $(ROOT)/sw/gpu-fw/*)
	$(ROOT)/scripts/build_gpu_fw.sh

$(BIN): $(ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_firmware.lst
	@ls -l $@

$(TRI_BIN): $(TRI_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_triangle.lst
	@ls -l $@

$(TRI32_BIN): $(TRI32_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_triangle32.lst
	@ls -l $@

$(RING_BIN): $(RING_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_ring.lst
	@ls -l $@

$(RING_MULTI_BIN): $(RING_MULTI_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_ring_multi.lst
	@ls -l $@

$(RING_TRI32_BIN): $(RING_TRI32_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_ring_triangle32.lst
	@ls -l $@

$(MMU_BIN): $(MMU_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_mmu.lst
	@ls -l $@

$(UMA_BIN): $(UMA_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_uma.lst
	@ls -l $@

$(RING_PREEMPT_BIN): $(RING_PREEMPT_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_ring_preempt.lst
	@ls -l $@

$(BOOT_MCU_BIN): $(BOOT_MCU_ELF) $(GPU_FW_BIN)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_boot_mcu.lst
	@bytes=$$(wc -c < $@); \
	 if [ $$bytes -gt 11264 ]; then \
	   echo "error: soc_boot_mcu.bin ($$bytes B) overlaps MCU IOMMU self-test scratch at 0x2c00" >&2; \
	   rm -f $@; exit 1; \
	 fi
	@ls -l $@

$(FAULT_MEM_BIN): $(FAULT_MEM_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_fault_mem.lst
	@ls -l $@

$(FAULT_CP_BIN): $(FAULT_CP_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_fault_cp.lst
	@ls -l $@

$(FAULT_MCU_BIN): $(FAULT_MCU_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_fault_mcu.lst
	@ls -l $@

$(FAULT_DMA_BIN): $(FAULT_DMA_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_fault_dma.lst
	@ls -l $@

$(FAULT_IOMMU_BIN): $(FAULT_IOMMU_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_fault_iommu.lst
	@ls -l $@

$(SHARED_REDUCE_KERNEL_BIN): $(SHARED_REDUCE_KERNEL_SRC) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(SHARED_REDUCE_KERNEL_HDR): $(SHARED_REDUCE_KERNEL_BIN) gen_kernel_blob.py
	$(PYTHON) gen_kernel_blob.py $< shared_reduce_soc_kernel > $@

$(SHARED_REDUCE_ELF): start.S link.ld $(SHARED_REDUCE_KERNEL_HDR) \
                      $(FIXTURE_DIR)/soc_shared_reduce.c \
                      $(FIXTURE_DIR)/soc_fw_common.h check-toolchain | $(BUILD)
	$(CC) $(CFLAGS) -I$(FIXTURE_DIR) -T link.ld -o $@ start.S \
	    $(FIXTURE_DIR)/soc_shared_reduce.c

$(SHARED_REDUCE_BIN): $(SHARED_REDUCE_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_shared_reduce.lst
	@ls -l $@

$(BOARD_SOAK_BIN): $(BOARD_SOAK_ELF)
	$(OBJCOPY) -O binary $< $@
	$(OBJDUMP) -d $< > $(BUILD)/soc_board_soak.lst
	@ls -l $@

clean:
	rm -rf $(BUILD)
