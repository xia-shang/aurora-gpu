# libaurora - user-space driver library, CLI and tests.
#
#   make            build libaurora.a and aurora_run
#   make test       run the mock unit tests and the vecadd integration test
#   make test-unit  run the pure-C mock tests (no simulator required)
#   make test-integration
#                   run vecadd against build/obj_dir/aurora_sim (exit 77 = skip)
#
# Override the simulator with:  make test SIM=/path/to/aurora_sim

CC ?= gcc
AR ?= ar
PYTHON ?= python3

WARN := -std=c11 -Wall -Wextra -Werror -pedantic
OPT ?= -O2 -g
CPPFLAGS += -Iinclude -Isrc
CFLAGS += $(WARN) $(OPT)
LDFLAGS ?=

BUILD := build
LIB := $(BUILD)/libaurora.a
CLI := $(BUILD)/aurora_run

CORE_OBJS := $(BUILD)/aurora.o $(BUILD)/aurora_context.o \
             $(BUILD)/backend_mock.o $(BUILD)/backend_sim.o
CLI_OBJS := $(BUILD)/aurora_run.o

TEST_LIB := $(BUILD)/test_libaurora
TEST_VEC := $(BUILD)/test_vecadd
VECADD_BIN := $(BUILD)/vecadd.bin
SIM ?= ../../build/obj_dir/aurora_sim

.PHONY: all lib cli test test-unit test-integration clean

all: lib cli

lib: $(LIB)

cli: $(CLI)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c include/aurora.h src/aurora_internal.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(LIB): $(CORE_OBJS)
	$(AR) rcs $@ $^

$(CLI): $(CLI_OBJS) $(LIB)
	$(CC) $(CFLAGS) $(CLI_OBJS) $(LIB) $(LDFLAGS) -o $@

$(TEST_LIB): ../../tests/driver/test_libaurora.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDFLAGS) -o $@

$(TEST_VEC): ../../tests/driver/test_vecadd.c $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) $(LDFLAGS) -o $@

$(VECADD_BIN): ../../tests/programs/vecadd.s | $(BUILD)
	PYTHONPATH=.. $(PYTHON) -m aurora_asm.assembler $< --bin $@ \
	    --image $(BUILD)/vecadd.img --listing $(BUILD)/vecadd.lst

test: test-unit test-integration

test-unit: $(TEST_LIB)
	./$(TEST_LIB)

test-integration: $(TEST_VEC) $(VECADD_BIN)
	@AURORA_SIM="$(abspath $(SIM))" AURORA_VECADD_BIN="$(abspath $(VECADD_BIN))" \
	    ./$(TEST_VEC); rc=$$?; \
	    if [ $$rc -eq 77 ]; then \
	        echo "integration test skipped (simulator missing or backend contract not implemented yet)"; \
	    elif [ $$rc -ne 0 ]; then \
	        exit $$rc; \
	    fi

clean:
	rm -rf $(BUILD)
