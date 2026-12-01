# Convenience wrapper around the CMake build.  The canonical commands are in
# README.md; this Makefile exists for `make` users.
#
#   make            configure + build
#   make test       build + ctest
#   make demo       build + run the demos through the Vulkan loader
#   make clean      remove the build directory
BUILD ?= ../../build/vulkan
CMAKE ?= cmake

.PHONY: all test demo clean fetch

all: fetch
	$(CMAKE) -S . -B $(BUILD)
	$(CMAKE) --build $(BUILD) -j

fetch:
	./scripts/fetch-vulkan.sh

test: all
	ctest --test-dir $(BUILD) --output-on-failure

demo: all
	./run.sh $(BUILD)

clean:
	rm -rf $(BUILD)
