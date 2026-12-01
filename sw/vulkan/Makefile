# Convenience wrapper around the CMake build.  The canonical commands are in
# README.md; this Makefile exists for `make` users.
#
#   make            configure + build
#   make test       build + ctest
#   make demo       build + run the demos through the Vulkan loader
#   make sim        build + run the RTL simulator tests (needs aurora_sim)
#   make clean      remove the build directory
BUILD ?= ../../build/vulkan
CMAKE ?= cmake
SIM ?= ../../build/obj_dir/aurora_sim

.PHONY: all test demo sim clean fetch

all: fetch
	$(CMAKE) -S . -B $(BUILD)
	$(CMAKE) --build $(BUILD) -j

fetch:
	./scripts/fetch-vulkan.sh

test: all
	ctest --test-dir $(BUILD) --output-on-failure

demo: all
	./run.sh $(BUILD)

sim: all
	AURORA_SIM=$(abspath $(SIM)) ctest --test-dir $(BUILD) \
	  -R 'demo_vecadd_sim|demo_saxpy_sim|sim_backend_unit' \
	  --output-on-failure

clean:
	rm -rf $(BUILD)
