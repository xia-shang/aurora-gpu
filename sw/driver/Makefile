# Aurora bounded kernel/driver ioctl ABI + userspace submission shim.
#
#   make            build libaurora_driver.a
#   make test-unit  run ioctl/shim host unit tests (mock transport, no sim)
#   make test-rtl   run real Verilator RTL submission tests (exit 77 = skip)
#   make test       run both
#
# Override the simulator with: make SIM=/path/to/aurora_sim

CC ?= gcc
AR ?= ar
PYTHON ?= python3

WARN := -std=c11 -Wall -Wextra -Werror -pedantic
OPT ?= -O2 -g
CPPFLAGS += -Iinclude -Isrc
CFLAGS += $(WARN) $(OPT)
LDFLAGS ?=

BUILD := build
LIB := $(BUILD)/libaurora_driver.a
SIM ?= ../../build/obj_dir/aurora_sim
FW_BIN ?= $(if $(AURORA_GPU_FW),$(AURORA_GPU_FW),../../build/gpu-fw/gpu_fw.bin)

OBJS := $(BUILD)/aurora_shim.o $(BUILD)/aurora_shim_sim.o $(BUILD)/aurora_shim_v3.o $(BUILD)/aurora_uapi.o
TEST_UNIT := $(BUILD)/test_aurora_ioctl
TEST_RTL := $(BUILD)/test_aurora_ioctl_rtl
VECADD_IMG := $(BUILD)/vecadd.img
TRI_VS_BIN := $(BUILD)/triangle_vs.bin
TRI_FS_BIN := $(BUILD)/triangle_fs.bin
FIXTURES := $(VECADD_IMG) $(TRI_VS_BIN) $(TRI_FS_BIN)

.PHONY: all lib test test-unit test-rtl clean

all: lib

lib: $(LIB)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c include/aurora_ioctl.h include/aurora_shim.h \
              include/aurora_uapi.h src/aurora_shim_internal.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(TEST_UNIT): ../../tests/driver/test_aurora_ioctl.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDFLAGS) -o $@

test-unit: $(TEST_UNIT)
	./$(TEST_UNIT)

$(VECADD_IMG): ../../tests/programs/vecadd.s | $(BUILD)
	PYTHONPATH=.. $(PYTHON) -m aurora_asm.assembler $< --image $@ \
	    --bin $(BUILD)/vecadd.bin --listing $(BUILD)/vecadd.lst --quiet

$(TRI_VS_BIN): ../../tests/programs/gfx_triangle_vs.s | $(BUILD)
	PYTHONPATH=.. $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(TRI_FS_BIN): ../../tests/programs/gfx_triangle_fs.s | $(BUILD)
	PYTHONPATH=.. $(PYTHON) -m aurora_asm.assembler $< --bin $@ --quiet

$(TEST_RTL): ../../tests/driver/test_aurora_ioctl_rtl.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDFLAGS) -o $@

test-rtl: $(TEST_RTL) $(FIXTURES)
	@AURORA_SIM="$(abspath $(SIM))" \
	 AURORA_VECADD_IMG="$(abspath $(VECADD_IMG))" \
	 AURORA_TRIANGLE_VS_BIN="$(abspath $(TRI_VS_BIN))" \
	 AURORA_TRIANGLE_FS_BIN="$(abspath $(TRI_FS_BIN))" \
	 AURORA_GPU_FW="$(abspath $(FW_BIN))" \
	 ./$(TEST_RTL); rc=$$?; \
	    if [ $$rc -eq 77 ]; then \
	        echo "ioctl RTL integration test skipped (simulator missing)"; \
	    elif [ $$rc -ne 0 ]; then \
	        exit $$rc; \
	    fi

test: test-unit test-rtl

clean:
	rm -rf $(BUILD)
