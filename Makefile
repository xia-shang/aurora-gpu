# Aurora GPU developer entry points. The toolchain lives in .tools/.
SHELL := /bin/bash
.PHONY: help test asm sim triangle vulkan driver clean

help:
	@echo "make test      - Python assembler/emulator/AI tests"
	@echo "make sim       - elaborate RTL and build the Verilator simulator"
	@echo "make triangle  - run VS -> raster -> FS and write build/triangle.png"
	@echo "make vulkan    - build + ctest the Vulkan compute ICD"
	@echo "make driver    - libaurora + bounded ioctl shim mock/simulator tests"

test:
	PYTHONPATH=sw python3 -m unittest discover -s tests

asm:
	PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/vecadd.s \
	  -o build/vecadd.hex --image build/vecadd.img

sim: asm
	source scripts/env.sh && scripts/build_sim.sh

triangle: sim
	python3 tests/graphics/run_triangle.py --max-cycles 500000

vulkan:
	cmake -S sw/vulkan -B build/vulkan -DCMAKE_BUILD_TYPE=Release
	cmake --build build/vulkan -j"$$(nproc)"
	ctest --test-dir build/vulkan --output-on-failure

driver:
	$(MAKE) -C sw/libaurora test SIM=$(PWD)/build/obj_dir/aurora_sim
	$(MAKE) -C sw/driver test SIM=$(PWD)/build/obj_dir/aurora_sim

clean:
	rm -rf build hw/build
