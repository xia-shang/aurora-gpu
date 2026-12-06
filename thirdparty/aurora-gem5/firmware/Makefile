# Aurora gem5 firmware build.
#
#   make                # build both smoke and gate firmware
#   make smoke          # build/gem5/aurora_firmware.elf
#   make gate           # build/gem5/gate_firmware.elf
#
# Requires a RISC-V bare-metal GCC.  By default uses the rootless toolchain
# under .tools/riscv (see docs/soc.md); override RISCV=/path/to/bin.
#
# Layout: this Makefile lives in thirdparty/aurora-gem5/firmware; the
# repository root is four levels up.

ROOT := ../../..
AURORA := ..
BUILD := $(ROOT)/build/gem5
GATE_BUILD := $(BUILD)/gate
RISCV ?= $(ROOT)/.tools/riscv/usr/bin
CC := $(RISCV)/riscv64-unknown-elf-gcc
OBJCOPY := $(RISCV)/riscv64-unknown-elf-objcopy
PYTHON ?= python3

ARCH := -march=rv64im -mabi=lp64 -mno-relax
CFLAGS := $(ARCH) -O2 -g -ffreestanding -fno-builtin -nostdlib \
          -nostartfiles -Wall -Wextra -Werror -I. -I$(BUILD)
LDFLAGS := $(ARCH) -T link.ld -nostdlib -nostartfiles -Wl,--no-relax

KERNEL_SRCS := $(ROOT)/tests/programs/vecadd.s $(ROOT)/tests/programs/saxpy_f32.s
VECADD_BIN := $(BUILD)/vecadd.bin
SAXPY_BIN := $(BUILD)/saxpy.bin
VECADD_HDR := $(BUILD)/vecadd_kernel.h
SAXPY_HDR := $(BUILD)/saxpy_kernel.h
SAXPY_DATA_HDR := $(BUILD)/saxpy_data.h
GATE_HDR := $(GATE_BUILD)/gate_vectors.h
TIMING_HDR := $(BUILD)/timing_vectors.h
# Optional model baseline recorded in the calibration header (the v2 workflow
# passes timing_baseline_v2.json); the same run also emits the RTL images and
# emulator gold windows used by run_gem5_timing.sh --model v2.
TIMING_BASELINE ?=
ifneq ($(TIMING_BASELINE),)
TIMING_HDR_DEPS += $(TIMING_BASELINE)
endif

SMOKE_OBJS := $(BUILD)/start.o $(BUILD)/main.o
GATE_OBJS := $(BUILD)/start.o $(BUILD)/gate_main.o
TIMING_OBJS := $(BUILD)/start.o $(BUILD)/timing_main.o
HOLDOUT_DIR := $(BUILD)/holdout
HOLDOUT_HDR := $(HOLDOUT_DIR)/holdout_vectors.h
HOLDOUT_OBJS := $(BUILD)/start.o $(BUILD)/holdout_timing_main.o
SMOKE_ELF := $(BUILD)/aurora_firmware.elf
GATE_ELF := $(BUILD)/gate_firmware.elf
TIMING_ELF := $(BUILD)/timing_firmware.elf
HOLDOUT_ELF := $(BUILD)/holdout_firmware.elf
HOLDOUT_SRCS := $(wildcard $(AURORA)/tests/programs/holdout_*.s)

.PHONY: all smoke gate timing holdout clean check-toolchain

all: smoke gate timing holdout

check-toolchain:
	@if [ ! -x "$(CC)" ]; then \
	    echo "error: $(CC) not found."; \
	    echo "Install the rootless toolchain described in docs/soc.md, or run"; \
	    echo "  make RISCV=/path/to/riscv64-unknown-elf/bin"; \
	    exit 1; \
	fi

$(BUILD):
	mkdir -p $(BUILD)

$(GATE_BUILD):
	mkdir -p $(GATE_BUILD)

$(VECADD_BIN): $(ROOT)/tests/programs/vecadd.s | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(SAXPY_BIN): $(ROOT)/tests/programs/saxpy_f32.s | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(VECADD_HDR): $(VECADD_BIN) $(ROOT)/sw/soc/gen_kernel_blob.py
	$(PYTHON) $(ROOT)/sw/soc/gen_kernel_blob.py $< vecadd_kernel > $@

$(SAXPY_HDR): $(SAXPY_BIN) $(ROOT)/sw/soc/gen_kernel_blob.py
	$(PYTHON) $(ROOT)/sw/soc/gen_kernel_blob.py $< saxpy_kernel > $@

$(SAXPY_DATA_HDR): gen_saxpy_data.py | $(BUILD)
	$(PYTHON) gen_saxpy_data.py $@

$(GATE_HDR): $(AURORA)/tests/gen_gate_vectors.py $(ROOT)/sw/aurora_asm/golden.py | $(GATE_BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) $(AURORA)/tests/gen_gate_vectors.py --out $@

$(TIMING_HDR): $(AURORA)/tests/gen_timing_vectors.py $(TIMING_HDR_DEPS) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) $(AURORA)/tests/gen_timing_vectors.py \
	    --out $@ --images $(BUILD)/timing-set/images \
	    --gold $(BUILD)/timing-set/gold --json $(BUILD)/timing-set/vectors.json \
	    $(if $(TIMING_BASELINE),--baseline $(TIMING_BASELINE))

$(HOLDOUT_HDR): $(AURORA)/tests/gen_holdout_vectors.py \
                $(ROOT)/sw/aurora_asm/golden.py $(HOLDOUT_SRCS) | $(BUILD)
	PYTHONPATH=$(ROOT)/sw $(PYTHON) $(AURORA)/tests/gen_holdout_vectors.py \
	    --out $@ --images $(HOLDOUT_DIR)/images --gold $(HOLDOUT_DIR)/gold \
	    --json $(HOLDOUT_DIR)/vectors.json

$(BUILD)/start.o: start.S | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/main.o: main.c aurora_gem5.h $(VECADD_HDR) $(SAXPY_HDR) $(SAXPY_DATA_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/gate_main.o: gate_main.c aurora_gem5.h $(GATE_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -I$(GATE_BUILD) -c $< -o $@

$(BUILD)/timing_main.o: timing_main.c aurora_gem5.h $(TIMING_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -Wno-array-bounds -c $< -o $@

$(BUILD)/holdout_timing_main.o: timing_main.c aurora_gem5.h $(HOLDOUT_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -I$(HOLDOUT_DIR) -Wno-array-bounds \
	    -DAURORA_VECTOR_HEADER='"holdout_vectors.h"' -c $< -o $@

$(SMOKE_ELF): $(SMOKE_OBJS) link.ld
	$(CC) $(LDFLAGS) $(SMOKE_OBJS) -o $@
	$(OBJCOPY) -O binary $@ $(BUILD)/aurora_firmware.bin
	$(RISCV)/riscv64-unknown-elf-objdump -d $@ > $(BUILD)/aurora_firmware.lst

$(GATE_ELF): $(GATE_OBJS) link.ld
	$(CC) $(LDFLAGS) $(GATE_OBJS) -o $@
	$(OBJCOPY) -O binary $@ $(BUILD)/gate_firmware.bin
	$(RISCV)/riscv64-unknown-elf-objdump -d $@ > $(BUILD)/gate_firmware.lst

$(TIMING_ELF): $(TIMING_OBJS) link.ld
	$(CC) $(LDFLAGS) $(TIMING_OBJS) -o $@
	$(OBJCOPY) -O binary $@ $(BUILD)/timing_firmware.bin
	$(RISCV)/riscv64-unknown-elf-objdump -d $@ > $(BUILD)/timing_firmware.lst

$(HOLDOUT_ELF): $(HOLDOUT_OBJS) link.ld
	$(CC) $(LDFLAGS) $(HOLDOUT_OBJS) -o $@
	$(OBJCOPY) -O binary $@ $(BUILD)/holdout_firmware.bin
	$(RISCV)/riscv64-unknown-elf-objdump -d $@ > $(BUILD)/holdout_firmware.lst

smoke: check-toolchain $(SMOKE_ELF)

gate: check-toolchain $(GATE_ELF)

timing: check-toolchain $(TIMING_ELF)

holdout: check-toolchain $(HOLDOUT_ELF)

clean:
	rm -rf $(BUILD)
