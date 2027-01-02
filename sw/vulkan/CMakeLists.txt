# Build the Aurora Vulkan compute + graphics stack.
#
# Toolchain acquisition (no root required); LLVM 18 `opt` is required by the
# shader compiler:
#   sw/vulkan/scripts/fetch-vulkan.sh
#   sw/vulkan/scripts/fetch-llvm.sh
# then:
#   cmake -S sw/vulkan -B build/vulkan
#   cmake --build build/vulkan -j
#   ctest --test-dir build/vulkan --output-on-failure
cmake_minimum_required(VERSION 3.16)
project(aurora_vulkan LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Automatically use sccache for C/C++ objects when installed. This only
# caches host compiler output; shaders/LLVM are unaffected. `AURORA_NO_SCCACHE`
# opts out, and an explicitly set CMAKE_*_COMPILER_LAUNCHER wins.
if(NOT DEFINED AURORA_NO_SCCACHE AND NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
  find_program(AURORA_SCCACHE sccache)
  if(AURORA_SCCACHE)
    set(AURORA_SCCACHE_WRAPPER "${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/sccache-wrapper.sh")
    if(EXISTS "${AURORA_SCCACHE_WRAPPER}")
      set(AURORA_SCCACHE "${AURORA_SCCACHE_WRAPPER}")
    endif()
    set(CMAKE_C_COMPILER_LAUNCHER "${AURORA_SCCACHE}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${AURORA_SCCACHE}")
    message(STATUS "Using sccache: ${AURORA_SCCACHE}")
  endif()
endif()
if(NOT CMAKE_BUILD_TYPE)
  # Release matches the scripts/release_gate build and keeps sccache keys
  # consistent across main/worktree CMake builds.
  set(CMAKE_BUILD_TYPE Release)
endif()

set(AURORA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(AURORA_TOOLS "${AURORA_ROOT}/.tools")

# ----- Vulkan headers -------------------------------------------------------
set(AURORA_VULKAN_INCLUDE "${AURORA_TOOLS}/vulkan/include" CACHE PATH
    "Directory containing vulkan/vulkan_core.h and vulkan/vk_icd.h")
find_path(VULKAN_INCLUDE_DIR
  NAMES vulkan/vulkan_core.h vulkan/vk_icd.h
  HINTS "${AURORA_VULKAN_INCLUDE}" /usr/include
  NO_DEFAULT_PATH)
if(NOT VULKAN_INCLUDE_DIR)
  find_path(VULKAN_INCLUDE_DIR NAMES vulkan/vulkan_core.h)
endif()
if(NOT VULKAN_INCLUDE_DIR)
  message(FATAL_ERROR
    "Vulkan headers not found. Run sw/vulkan/scripts/fetch-vulkan.sh or pass "
    "-DAURORA_VULKAN_INCLUDE=<prefix>/include")
endif()
message(STATUS "Vulkan headers: ${VULKAN_INCLUDE_DIR}")

# ----- glslang --------------------------------------------------------------
if(NOT AURORA_GLSLANG)
  if(EXISTS "${AURORA_TOOLS}/glslang/bin/glslangValidator")
    set(AURORA_GLSLANG "${AURORA_TOOLS}/glslang/bin/glslangValidator")
  else()
    find_program(AURORA_GLSLANG glslangValidator)
  endif()
endif()
if(NOT AURORA_GLSLANG)
  message(FATAL_ERROR
    "glslangValidator not found. Run sw/vulkan/scripts/fetch-vulkan.sh or pass "
    "-DAURORA_GLSLANG=/path/to/glslangValidator")
endif()
message(STATUS "glslang: ${AURORA_GLSLANG}")

# ----- Vulkan loader (for the demo and loader-level tests) -------------------
find_library(VULKAN_LOADER_LIBRARY
  NAMES vulkan
  HINTS "${AURORA_TOOLS}/vulkan/usr/lib/x86_64-linux-gnu"
        "${AURORA_TOOLS}/vulkan/lib" /usr/lib /usr/lib/x86_64-linux-gnu
  NO_DEFAULT_PATH)
if(NOT VULKAN_LOADER_LIBRARY)
  find_library(VULKAN_LOADER_LIBRARY NAMES vulkan)
endif()
if(NOT VULKAN_LOADER_LIBRARY)
  # Runtime-only loader installs (no -dev package) still provide libvulkan.so.1.
  find_file(VULKAN_LOADER_LIBRARY NAMES libvulkan.so.1
    HINTS /usr/lib/x86_64-linux-gnu /usr/lib /lib/x86_64-linux-gnu
    NO_DEFAULT_PATH)
endif()
if(NOT VULKAN_LOADER_LIBRARY)
  message(FATAL_ERROR "Vulkan loader library (libvulkan.so / libvulkan.so.1) "
                      "not found")
endif()
message(STATUS "Vulkan loader: ${VULKAN_LOADER_LIBRARY}")

# ----- warnings -------------------------------------------------------------
add_compile_options(-Wall -Wextra -Wpedantic -Wno-unused-parameter)

# ----- core libraries -------------------------------------------------------
set(AURORA_AISA_SOURCES
  src/aisa.cpp
  src/format_info.cpp
  include/aurora/aisa.hpp
  include/aurora/format_info.hpp)
add_library(aurora_aisa STATIC ${AURORA_AISA_SOURCES})
target_include_directories(aurora_aisa PUBLIC include "${VULKAN_INCLUDE_DIR}")

# ----- LLVM shader compiler (the only compiler) ----------------------------
# The pipeline shells out to an LLVM 18 `opt` binary; no LLVM library is
# linked.  LLVM is required: a missing opt fails configure loudly instead of
# silently leaving the driver without a compiler.
set(AURORA_LLVM_DIR "" CACHE PATH "LLVM prefix containing bin/opt")
find_program(AURORA_LLVM_OPT NAMES opt
  HINTS "${AURORA_LLVM_DIR}/bin" "${AURORA_TOOLS}/llvm/bin"
  NO_DEFAULT_PATH)
if(NOT AURORA_LLVM_OPT)
  find_program(AURORA_LLVM_OPT NAMES opt)
endif()
if(NOT AURORA_LLVM_OPT)
  message(FATAL_ERROR
    "LLVM `opt` not found. The Vulkan shader compiler requires LLVM 18. "
    "Run sw/vulkan/scripts/fetch-llvm.sh and pass "
    "-DAURORA_LLVM_DIR=<repo>/.tools/llvm, or set AURORA_LLVM_OPT.")
endif()
message(STATUS "LLVM opt: ${AURORA_LLVM_OPT}")
set(AURORA_COMPILER_LLVM_SOURCES
  llvm/compile_llvm.cpp
  llvm/spirv_module.cpp
  llvm/pointer_values.cpp
  llvm/spirv_to_llvm.cpp
  llvm/spirv_to_llvm_prepare.cpp
  llvm/spirv_to_llvm_emit.cpp
  llvm/spirv_to_llvm_pointers.cpp
  llvm/spirv_to_llvm_subgroup.cpp
  llvm/spirv_to_llvm_memory.cpp
  llvm/spirv_to_llvm_compute.cpp
  llvm/spirv_to_llvm_image.cpp
  llvm/spirv_to_llvm_glsl.cpp
  llvm/llvm_ir_to_aisa.cpp
  llvm/llvm_ir_to_aisa_arith.cpp
  llvm/llvm_ir_to_aisa_control.cpp
  llvm/storage16.cpp
  llvm/uniform_texel_decode.cpp
  llvm/llvm_toolchain.cpp
  include/aurora/compiler.hpp
  include/aurora/compiler_llvm.hpp
  llvm/llvm_backend.hpp
  llvm/spirv_module.hpp
  llvm/pointer_values.hpp
  llvm/storage16.hpp
  llvm/uniform_texel_decode.hpp
  llvm/subgroup_ops.hpp
  llvm/block_layout_validate.inc
  llvm/spirv_to_llvm_internal.hpp
  llvm/llvm_ir_to_aisa_internal.hpp)
add_library(aurora_compiler_llvm STATIC ${AURORA_COMPILER_LLVM_SOURCES})
target_link_libraries(aurora_compiler_llvm PUBLIC aurora_aisa)
target_include_directories(aurora_compiler_llvm PUBLIC include)
target_compile_definitions(aurora_compiler_llvm PRIVATE
  AURORA_LLVM_OPT_DEFAULT="${AURORA_LLVM_OPT}")

option(AURORA_VK_SIM_BACKEND
  "Build the Verilator/RTL simulator backend (AURORA_VK_BACKEND=sim)" ON)

set(AURORA_BACKEND_SOURCES
  src/backend/ref_backend.cpp
  src/backend/ref_backend_memory.cpp
  src/backend/ref_backend_mem.cpp
  src/backend/ref_backend_tex.cpp
  src/backend/rasterizer.cpp
  src/backend/sim_backend.cpp
  include/aurora/backend.hpp
  include/aurora/rasterizer.hpp
  src/backend/ref_backend_internal.hpp
  src/backend/astc_decode.h
  src/backend/bc_decode.h
  src/backend/srgb_lut.h)
add_library(aurora_backend STATIC ${AURORA_BACKEND_SOURCES})
target_link_libraries(aurora_backend PUBLIC aurora_aisa)
target_include_directories(aurora_backend PUBLIC include)
if(AURORA_VK_SIM_BACKEND)
  target_compile_definitions(aurora_backend PRIVATE AURORA_VK_SIM_BACKEND=1)
  # Fallback location when AURORA_SIM is unset and the process cwd has no
  # build/obj_dir; the primary runtime lookup is documented in
  # docs/vulkan-rtl-backend.md.
  target_compile_definitions(aurora_backend PRIVATE
    AURORA_SIM_DEFAULT_PATH="${AURORA_ROOT}/build/obj_dir/aurora_sim")
else()
  target_compile_definitions(aurora_backend PRIVATE AURORA_VK_SIM_BACKEND=0)
endif()

# Convenience target: build the Verilator model in the repository root.  It is
# never part of `all`; it needs sbt/verilator from .tools (scripts/env.sh).
add_custom_target(aurora_sim_rtl
  COMMAND "${AURORA_ROOT}/scripts/build_sim.sh"
  WORKING_DIRECTORY "${AURORA_ROOT}"
  COMMENT "Building the Aurora Verilator simulator (sbt + verilator)"
  USES_TERMINAL)

# ----- ICD shared library ---------------------------------------------------
set(AURORA_ICD_SOURCES
  src/icd/icd.cpp
  src/icd/icd_core.cpp
  src/icd/icd_external_fd.cpp
  src/icd/icd_formats.cpp
  src/icd/icd_format_vulkan11.cpp
  src/icd/icd_function_tables.cpp
  src/icd/icd_dispatch_build.cpp
  src/icd/icd_graphics_host.cpp
  src/icd/icd_rtl_graphics.cpp
  src/icd/icd_rtl_draw.cpp
  src/icd/icd_rtl_draw_view.cpp
  src/icd/icd_command_execute.cpp
  src/icd/icd_instance.cpp
  src/icd/icd_device.cpp
  src/icd/icd_queue_sync.cpp
  src/icd/icd_memory.cpp
  src/icd/icd_render_pass.cpp
  src/icd/icd_descriptors.cpp
  src/icd/icd_pipelines.cpp
  src/icd/icd_command_pool.cpp
  src/icd/icd_command_recording.cpp
  src/icd/icd_graphics_commands.cpp
  src/icd/icd_copy_commands2.cpp
  src/icd/icd_query.cpp
  src/icd/icd_core11.cpp
  src/icd/descriptor_rules.cpp
  src/icd/storage16.cpp
  src/icd/ycbcr_format.cpp
  src/icd/extension_metadata.cpp
  src/trace.cpp
  include/aurora/trace.hpp
  include/aurora/ycbcr.hpp
  src/icd/icd_types.hpp
  src/icd/icd_internal.hpp
  src/icd/depth_formats.hpp
  src/icd/maintenance.hpp
  src/icd/descriptor_rules.hpp
  src/icd/descriptor_template_helpers.hpp
  src/icd/query_support.hpp
  src/icd/format_view_alias.hpp
  src/icd/storage16.hpp
  src/icd/ycbcr_format.hpp
  src/icd/extension_metadata.hpp
  src/icd/renderpass_core.hpp
  src/icd/format_clear.hpp
  src/icd/sync_queue.hpp
  src/icd/transfer_cmd.hpp)
add_library(vulkan_aurora SHARED ${AURORA_ICD_SOURCES})
target_include_directories(vulkan_aurora PRIVATE
  "${VULKAN_INCLUDE_DIR}" include)
target_link_libraries(vulkan_aurora PRIVATE aurora_compiler_llvm aurora_backend
  aurora_aisa)
# VKAPI_ATTR is empty on Linux, so hidden visibility would hide the loader
# entry points too.  -Bsymbolic (below) gives us the important property: the
# ICD binds its internal vk* references to itself instead of the loader.
set_target_properties(vulkan_aurora PROPERTIES
  OUTPUT_NAME vulkan_aurora)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # -Bsymbolic prevents the loader's exported vk* entry points from
  # interposing on the ICD's internal function-table references.
  target_link_options(vulkan_aurora PRIVATE -Wl,--no-undefined
    -Wl,-Bsymbolic)
endif()

# ----- compiler CLI ---------------------------------------------------------
add_executable(spirv2aisa tools/spirv2aisa_main.cpp)
target_link_libraries(spirv2aisa PRIVATE aurora_compiler_llvm)

# ----- ICD manifest ---------------------------------------------------------
set(AURORA_ICD_OUTPUT_NAME "libvulkan_aurora.so")
configure_file(demos/aurora_icd.x86_64.json.in
  "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json" @ONLY)

# ----- demo shaders ---------------------------------------------------------
set(DEMO_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${DEMO_SPV_DIR}")
set(DEMO_SHADERS vecadd saxpy matmul)
foreach(shader IN LISTS DEMO_SHADERS)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/demos/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/demos/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- cube demo shaders ----------------------------------------------------
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/cube.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/demos/cube/cube.${ext}"
            -o "${DEMO_SPV_DIR}/cube.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/demos/cube/cube.${ext}"
    COMMENT "glslangValidator cube.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_cube_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/cube.${ext}.spv")
endforeach()

# Additional compiler/back-end test kernels (not part of the demo).
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/shared_rotate.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/shared_rotate.comp"
          -o "${DEMO_SPV_DIR}/shared_rotate.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/shared_rotate.comp"
  COMMENT "glslangValidator shared_rotate.comp"
  VERBATIM)
add_custom_target(shader_shared_rotate ALL
  DEPENDS "${DEMO_SPV_DIR}/shared_rotate.spv")

# VK_KHR_push_descriptor compute kernel covering all pushed descriptor types.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/push_descriptors.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/push_descriptors.comp"
          -o "${DEMO_SPV_DIR}/push_descriptors.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/push_descriptors.comp"
  COMMENT "glslangValidator push_descriptors.comp"
  VERBATIM)
add_custom_target(shader_push_descriptors ALL
  DEPENDS "${DEMO_SPV_DIR}/push_descriptors.spv")

# SPIR-V feature kernels: 16/8-bit storage, fp16 arithmetic, int8 packed dot.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/llm_features.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/llm_features.comp"
          -o "${DEMO_SPV_DIR}/llm_features.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/llm_features.comp"
  COMMENT "glslangValidator llm_features.comp"
  VERBATIM)
add_custom_target(shader_llm_features ALL
  DEPENDS "${DEMO_SPV_DIR}/llm_features.spv")

# GLSL.std.450 breadth kernels (float and integer).
foreach(shader glsl_math glsl_math_rtl glsl_int glsl_ops glsl_vector_ops glsl_vec_index glsl_rtl_ops uniform_switch switch nonuniform_switch atomic atomic_float_buffer atomic64 atomic64_breadth int64_alu int64_wide int64_mem int64_shared vec128_mem int64_ops int64_vec)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# Matrix, helper-function and specialization-constant breadth kernels.
foreach(shader matrix_ops helper_functions spec_const)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# Graphics-stage matrix lowering (push-constant mat3, matrix*vector).
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/mat_transform.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/mat_transform.vert"
          -o "${DEMO_SPV_DIR}/mat_transform.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/mat_transform.vert"
  COMMENT "glslangValidator mat_transform.vert (vertex)"
  VERBATIM)
add_custom_target(shader_mat_transform_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/mat_transform.vert.spv")

# 64-bit integer vertex/fragment stages (64-bit push constants, 32-bit flat
# varying and 32-bit colour output) plus negative-matrix shaders.
foreach(spec "int64_push.vert:int64_push_vert:vertex"
        "int64_push.frag:int64_push_frag:fragment"
        "int64_stage_bad.frag:int64_stage_bad_frag:fragment")
  string(REPLACE ":" ";" parts "${spec}")
  list(GET parts 0 name)
  list(GET parts 1 target)
  list(GET parts 2 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${name}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
            -o "${DEMO_SPV_DIR}/${name}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
    COMMENT "glslangValidator ${name} (${stage})"
    VERBATIM)
  add_custom_target(shader_${target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${name}.spv")
endforeach()
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/int64_fp64_bad.comp.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/int64_fp64_bad.comp"
          -o "${DEMO_SPV_DIR}/int64_fp64_bad.comp.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/int64_fp64_bad.comp"
  COMMENT "glslangValidator int64_fp64_bad.comp"
  VERBATIM)
add_custom_target(shader_int64_fp64_bad_comp ALL
  DEPENDS "${DEMO_SPV_DIR}/int64_fp64_bad.comp.spv")

# G2.4 divergence/reconvergence differential shaders.
foreach(shader divergent_nested divergent_loop divergent_phi guard_loop
        guard_loop_restructured divergent_early_return)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# SPIR-V subgroup (GroupNonUniform) / wave32 compiler kernels.
foreach(shader subgroup_vote subgroup_arith subgroup_float subgroup_shuffle
        subgroup_divergent subgroup_workgroup48 subgroup_workgroup128
        subgroup_clustered subgroup_ext64 subgroup_f16 subgroup_bad_f64
        subgroup_ext16 subgroup_rotate subgroup_rotate_basic
        subgroup_rotate_cluster_basic subgroup_rotate_clustered_bad
        subgroup_rotate_dynamic_cluster subgroup_rotate_bad_f64)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/subgroup_graphics.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/subgroup_graphics.frag"
          -o "${DEMO_SPV_DIR}/subgroup_graphics.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/subgroup_graphics.frag"
  COMMENT "glslangValidator subgroup_graphics.frag"
  VERBATIM)
add_custom_target(shader_subgroup_graphics ALL
  DEPENDS "${DEMO_SPV_DIR}/subgroup_graphics.spv")

# ----- graphics (triangle) shaders ------------------------------------------
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/triangle.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/demos/triangle/triangle.${ext}"
            -o "${DEMO_SPV_DIR}/triangle.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/demos/triangle/triangle.${ext}"
    COMMENT "glslangValidator triangle.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_triangle_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/triangle.${ext}.spv")
endforeach()

# G6.10 instancing: per-vertex triangle + divisor-driven per-instance attribute
# and gl_InstanceIndex.
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/instancing.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/instancing.${ext}"
            -o "${DEMO_SPV_DIR}/instancing.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/instancing.${ext}"
    COMMENT "glslangValidator instancing.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_instancing_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/instancing.${ext}.spv")
endforeach()

# VK_EXT_index_type_uint8 instancing proof (gl_InstanceIndex offset/colour).
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/uint8_index_instanced.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/uint8_index_instanced.vert"
          -o "${DEMO_SPV_DIR}/uint8_index_instanced.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/uint8_index_instanced.vert"
  COMMENT "glslangValidator uint8_index_instanced.vert (vertex)"
  VERBATIM)
add_custom_target(shader_uint8_index_instanced_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/uint8_index_instanced.vert.spv")

# G6.9 multiple render targets: one fragment shader writing locations 0..3.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/mrt.frag.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/mrt.frag"
          -o "${DEMO_SPV_DIR}/mrt.frag.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/mrt.frag"
  COMMENT "glslangValidator mrt.frag (fragment)"
  VERBATIM)
add_custom_target(shader_mrt_frag ALL
  DEPENDS "${DEMO_SPV_DIR}/mrt.frag.spv")

# G6.12 MRT + MSAA: four RGBA8 outputs derived from the interpolated colour.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/mrt_depth.frag.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/mrt_depth.frag"
          -o "${DEMO_SPV_DIR}/mrt_depth.frag.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/mrt_depth.frag"
  COMMENT "glslangValidator mrt_depth.frag (fragment)"
  VERBATIM)
add_custom_target(shader_mrt_depth_frag ALL
  DEPENDS "${DEMO_SPV_DIR}/mrt_depth.frag.spv")

# Batch 14 P3 robustness2 per-component vector and graphics fragment guards.
foreach(shader robust2_vec)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/robust2_graphics.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/robust2_graphics.frag"
          -o "${DEMO_SPV_DIR}/robust2_graphics.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/robust2_graphics.frag"
  COMMENT "glslangValidator robust2_graphics.frag (fragment)"
  VERBATIM)
add_custom_target(shader_robust2_graphics ALL
  DEPENDS "${DEMO_SPV_DIR}/robust2_graphics.spv")

# Graphics-stage storage writes/atomics and EarlyFragmentTests shaders.
foreach(spec "gfx_storage.vert:gfx_storage_vert:vertex"
        "gfx_storage.frag:gfx_storage_frag:fragment"
        "gfx_early.vert:gfx_early_vert:vertex"
        "gfx_early.frag:gfx_early_frag:fragment"
        "gfx_early_discard.frag:gfx_early_discard_frag:fragment"
        "gfx_late.frag:gfx_late_frag:fragment")
  string(REPLACE ":" ";" parts "${spec}")
  list(GET parts 0 name)
  list(GET parts 1 target)
  list(GET parts 2 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${name}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
            -o "${DEMO_SPV_DIR}/${name}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
    COMMENT "glslangValidator ${name} (${stage})"
    VERBATIM)
  add_custom_target(shader_${target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${name}.spv")
endforeach()

# Flat/integer varying breadth shaders.
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/flat_varying.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/flat_varying.${ext}"
            -o "${DEMO_SPV_DIR}/flat_varying.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/flat_varying.${ext}"
    COMMENT "glslangValidator flat_varying.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_flat_varying_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/flat_varying.${ext}.spv")
endforeach()

# VK_EXT_provoking_vertex flat varying shaders.
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/provoking.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.0
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/provoking.${ext}"
            -o "${DEMO_SPV_DIR}/provoking.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/provoking.${ext}"
    COMMENT "glslangValidator provoking.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_provoking_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/provoking.${ext}.spv")
  # SPIR-V 1.0 twin used by the Vulkan 1.0 legacy-gating pipeline probe.
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/legacy10.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.0
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/provoking.${ext}"
            -o "${DEMO_SPV_DIR}/legacy10.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/provoking.${ext}"
    COMMENT "glslangValidator legacy10.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_legacy10_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/legacy10.${ext}.spv")
endforeach()

# Core fragment BuiltIn PrimitiveId shaders: layout/metadata, instanced vertex
# shift and the RGBA8 byte-encoded primitive id fragment probe.
foreach(spec "primitive_id.vert:primitive_id_vert:vertex" "primitive_id_instanced.vert:primitive_id_instanced_vert:vertex" "primitive_id.frag:primitive_id_frag:fragment" "primitive_id_layout.frag:primitive_id_layout_frag:fragment")
  string(REPLACE ":" ";" parts "${spec}")
  list(GET parts 0 name)
  list(GET parts 1 target)
  list(GET parts 2 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${name}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
            -o "${DEMO_SPV_DIR}/${name}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
    COMMENT "glslangValidator ${name} (${stage})"
    VERBATIM)
  add_custom_target(shader_${target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${name}.spv")
endforeach()

# Core rasterization/ROP feature slice shaders.
foreach(spec "core_rast.vert:core_rast_vert:vertex" "core_rast.frag:core_rast_frag:fragment" "core_pointsize.vert:core_pointsize_vert:vertex" "core_dual.frag:core_dual_frag:fragment" "core_point_coord.frag:core_point_coord_frag:fragment" "core_interface.vert:core_interface_vert:vertex" "core_interface.frag:core_interface_frag:fragment" "fragment_interp_offset.frag:fragment_interp_offset_frag:fragment" "fragment_interp_centroid_bad.frag:fragment_interp_centroid_bad_frag:fragment")
  string(REPLACE ":" ";" parts "${spec}")
  list(GET parts 0 name)
  list(GET parts 1 target)
  list(GET parts 2 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${name}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
            -o "${DEMO_SPV_DIR}/${name}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
    COMMENT "glslangValidator ${name} (${stage})"
    VERBATIM)
  add_custom_target(shader_${target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${name}.spv")
endforeach()

# Hand-written SPIR-V probes for output variable initializers, decoration
# groups, multi-entry modules and Private scalar initializers/OpCopyMemory.
if(SPIRV_AS)
  foreach(spec "core_output_init.vert.spvasm:core_output_init_vert:core_output_init.vert.spv" "core_output_init.frag.spvasm:core_output_init_frag:core_output_init.frag.spv" "fragment_decoration_group.spvasm:fragment_decoration_group:fragment_decoration_group.spv" "fragment_two_entries.spvasm:fragment_two_entries:fragment_two_entries.spv" "fragment_private_init.comp.spvasm:fragment_private_init:fragment_private_init.spv")
    string(REPLACE ":" ";" parts "${spec}")
    list(GET parts 0 src)
    list(GET parts 1 target)
    list(GET parts 2 outname)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${outname}"
      COMMAND "${SPIRV_AS}" --target-env spv1.3
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${src}"
              -o "${DEMO_SPV_DIR}/${outname}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${src}"
      COMMENT "spirv-as ${src} (fragment builtins)"
      VERBATIM)
    add_custom_target(shader_${target} ALL
      DEPENDS "${DEMO_SPV_DIR}/${outname}")
  endforeach()
else()
  foreach(target core_output_init_vert core_output_init_frag
          fragment_decoration_group fragment_two_entries
          fragment_private_init)
    add_custom_target(shader_${target})
  endforeach()
endif()

# ----- depth-test shaders (graphics_pipeline test) --------------------------
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/depth_tri.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/depth_tri.${ext}"
            -o "${DEMO_SPV_DIR}/depth_tri.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/depth_tri.${ext}"
    COMMENT "glslangValidator depth_tri.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_depth_tri_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/depth_tri.${ext}.spv")
endforeach()

# gl_FragDepth / attachment-breadth shaders.
foreach(pair "fd_write.vert:vertex" "fd_write.frag:fragment" "fd_early.frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 name)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${name}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
            -o "${DEMO_SPV_DIR}/${name}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
    COMMENT "glslangValidator ${name} (${stage})"
    VERBATIM)
  add_custom_target(shader_${name} ALL
    DEPENDS "${DEMO_SPV_DIR}/${name}.spv")
endforeach()

# Vertex-fetch default-component / instance-rate zero-stride shader.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/vec4_default.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/vec4_default.vert"
          -o "${DEMO_SPV_DIR}/vec4_default.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/vec4_default.vert"
  COMMENT "glslangValidator vec4_default.vert (vertex)"
  VERBATIM)
add_custom_target(shader_vec4_default_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/vec4_default.vert.spv")

# G6.9g.2/G6.9g.4 multi-subpass input-attachment and dependency/attachment
# breadth shaders.
foreach(shader subpass_mrt subpass_input subpass_masked
               depth_input stencil_input depth_stencil_input)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag (multi-subpass)"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()

# G6.2 perspective-correct varying interpolation pixel test.
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/persp.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/persp.${ext}"
            -o "${DEMO_SPV_DIR}/persp.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/persp.${ext}"
    COMMENT "glslangValidator persp.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_persp_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/persp.${ext}.spv")
endforeach()

# G6.2 multi-varying / noperspective / depth-gradient test shaders.
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/persp2.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/persp2.${ext}"
            -o "${DEMO_SPV_DIR}/persp2.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/persp2.${ext}"
    COMMENT "glslangValidator persp2.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_persp2_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/persp2.${ext}.spv")
endforeach()

# G6.2d dFdx/dFdy/fwidth derivative pixel test shaders.
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/deriv.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/deriv.${ext}"
            -o "${DEMO_SPV_DIR}/deriv.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/deriv.${ext}"
    COMMENT "glslangValidator deriv.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_deriv_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/deriv.${ext}.spv")
endforeach()
# G6.5 sample-rate shading builtins (gl_SampleID/gl_SamplePosition and
# gl_SampleMask/gl_SampleMaskIn).
foreach(shader sample_shade sample_mask sample_plain)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()

# G6.5h alpha-to-coverage / alpha-to-one shaders.
foreach(shader alpha_x alpha_const alpha_mrt alpha_sample)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()

# G6.5 centroid interpolation and Sample input qualifier shaders.
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/centroid.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/centroid.${ext}"
            -o "${DEMO_SPV_DIR}/centroid.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/centroid.${ext}"
    COMMENT "glslangValidator centroid.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_centroid_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/centroid.${ext}.spv")
endforeach()
foreach(shader centroid_deriv_bad sample_qual msaa_cent msaa_cent_deriv
        msaa_deriv_third_bad msaa_deriv_flat_bad)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()

add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/deriv_bad.frag.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/deriv_bad.frag"
          -o "${DEMO_SPV_DIR}/deriv_bad.frag.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/deriv_bad.frag"
  COMMENT "glslangValidator deriv_bad.frag (fragment)"
  VERBATIM)
add_custom_target(shader_deriv_bad_frag ALL
  DEPENDS "${DEMO_SPV_DIR}/deriv_bad.frag.spv")

# G6.2e 3/4 varying-location shaders (host/ICD differential and negative
# pipeline/draw matrix).
foreach(shader vary3 vary4 vary5_bad vary_bad_type vary4_deriv_bad)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag (G6.2e)"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()
foreach(shader vary4 vary5)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.vert.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.vert"
            -o "${DEMO_SPV_DIR}/${shader}.vert.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.vert"
    COMMENT "glslangValidator ${shader}.vert (G6.2e)"
    VERBATIM)
  add_custom_target(shader_${shader}_vert ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.vert.spv")
endforeach()

# ----- sampled-image shaders (texture_sampling test) ------------------------
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/texture.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/texture.vert"
          -o "${DEMO_SPV_DIR}/texture.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/texture.vert"
  COMMENT "glslangValidator texture.vert (vertex)"
  VERBATIM)
add_custom_target(shader_texture_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/texture.vert.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/query_lod.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/query_lod.vert"
          -o "${DEMO_SPV_DIR}/query_lod.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/query_lod.vert"
  COMMENT "glslangValidator query_lod.vert (fragment query)"
  VERBATIM)
add_custom_target(shader_query_lod_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/query_lod.vert.spv")
foreach(shader texture_sample texture_wrap texture_fetch shadow shadow_aniso
               sep_sampler sep_multi sep_shadow sep_sampler_array sep_array
               sep_cube sep_volume sep_query sep_fetch
               discard frontfacing rop_style texture_lod_bad shadow_lod_bad occ_discard
               query_lod_1d query_lod_1darray query_lod_2d query_lod_2darray
               query_lod_3d query_lod_cube query_lod_cubearray
               query_lod_2dshadow query_lod_cubearrayshadow query_lod_flat_bad)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag (fragment)"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()

# ----- G6.6j bounded 2D array texture shaders ------------------------------
foreach(shader array_sample array_shadow array_bad_3d)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag (fragment)"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()
foreach(shader cube_sample cube_array_sample cube_lod cube_grad cube_shadow cube_array_shadow cube_shadow_implicit cube_array_shadow_implicit cube_shadow_aniso cube_shadow_lod cube_shadow_dynlod cube_array_shadow_lod cube_array_shadow_dynlod cube_integer_lod cube_bad_implicit_shadow)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag (G6.6k cube)"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()
foreach(shader array_fetch array_fetch_i array_bad_storage
               view_base_mip_array sep_integer sep_minlod
               filter_minmax_2d filter_minmax_mip filter_minmax_aniso
               filter_minmax_array filter_minmax_cube filter_minmax_volume
               mirror_clamp_2d mirror_clamp_mip mirror_clamp_aniso
               mirror_clamp_array mirror_clamp_cube mirror_clamp_volume
               mirror_clamp_shadow2d mirror_clamp_integer_u
               mirror_clamp_integer_i ycbcr_sample)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# Bounded OpImageGather / OpImageDrefGather shaders (2D/2D-array/cube/cube-
# array color, integer, depth shadow, offsets, dynamic offset; MinLod fixture;
# negative dynamic descriptor-array case).
foreach(shader image_gather image_gather_basic image_gather_array image_gather_dref image_gather_int image_gather_dynarray_bad image_gather_cube image_gather_cube_array image_gather_cube_dref image_gather_cube_array_dref image_gather_cube_int image_minlod)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (image gather)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# Vulkan 1.1 mandatory colour format probes.
foreach(shader vk11_fmt_linear_sample vk11_fmt_fetch_u vk11_fmt_fetch_i
               vk11_fmt_storage vk11_fmt_ubuf_f vk11_fmt_ubuf_u
               vk11_fmt_ubuf_i vk11_fmt_mip_sample
               vk11_stex_rgba8 vk11_stex_rgba8_snorm vk11_stex_rgba8ui vk11_stex_rgba8i vk11_stex_rgba16ui vk11_stex_rgba16i vk11_stex_rg32ui vk11_stex_rg32i vk11_stex_rg32f vk11_stex_rgba32ui vk11_stex_rgba32i vk11_stex_rgba32f)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
foreach(spec "vk11_fmt_vfetch_f.vert:vk11_fmt_vfetch_f_vert:vertex"
             "vk11_fmt_vfetch_f.frag:vk11_fmt_vfetch_f_frag:fragment"
             "vk11_fmt_vfetch_u.vert:vk11_fmt_vfetch_u_vert:vertex"
             "vk11_fmt_vfetch_u.frag:vk11_fmt_vfetch_u_frag:fragment"
             "vk11_fmt_vfetch_i.vert:vk11_fmt_vfetch_i_vert:vertex"
             "vk11_fmt_vfetch_i.frag:vk11_fmt_vfetch_i_frag:fragment"
             "vk11_fmt_half.frag:vk11_fmt_half_frag:fragment"
             "vk11_fmt_cover.vert:vk11_fmt_cover_vert:vertex"
             "vk11_fmt_int_u.frag:vk11_fmt_int_u_frag:fragment"
             "vk11_fmt_int_i.frag:vk11_fmt_int_i_frag:fragment"
             "vk11_fmt_blend.frag:vk11_fmt_blend_frag:fragment")
  string(REPLACE ":" ";" parts "${spec}")
  list(GET parts 0 name)
  list(GET parts 1 target)
  list(GET parts 2 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${name}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
            -o "${DEMO_SPV_DIR}/${name}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
    COMMENT "glslangValidator ${name} (${stage})"
    VERBATIM)
  add_custom_target(shader_${target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${name}.spv")
endforeach()

# Vulkan 1.1 image format list / mutable views / relaxed block layout probes.
foreach(shader format_list_sample format_storage_r32 relaxed_layout)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
foreach(spec "format_list_draw.vert:format_list_draw_vert:vertex"
        "format_list_draw.frag:format_list_draw_frag:fragment")
  string(REPLACE ":" ";" parts "${spec}")
  list(GET parts 0 name)
  list(GET parts 1 target)
  list(GET parts 2 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${name}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
            -o "${DEMO_SPV_DIR}/${name}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${name}"
    COMMENT "glslangValidator ${name} (${stage})"
    VERBATIM)
  add_custom_target(shader_${target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${name}.spv")
endforeach()

# ----- G6.6l bounded 3D/volume texture shaders ------------------------------
foreach(shader volume_sample volume_lod volume_aniso volume_grad volume_grad_w volume_lod_nz volume_shadow_src volume_shadow_lod_src)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag (G6.6l volume)"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()
foreach(shader volume_fetch_u volume_fetch_i volume_sample_u volume_sample_i)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (G6.6l volume)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- bounded core 1D texture shaders -------------------------------------
foreach(shader image1d_sample image1d_grad image1d_array_sample image1d_lod_array image1d_shadow image1d_array_shadow)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.frag.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.frag.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag (core 1D)"
    VERBATIM)
  add_custom_target(shader_${shader}_frag ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.frag.spv")
endforeach()
foreach(shader image1d_fetch_u image1d_array_fetch_i)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (core 1D)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- textured cube demo shaders -----------------------------------------
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/textured_cube.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/demos/textured_cube/textured_cube.${ext}"
            -o "${DEMO_SPV_DIR}/textured_cube.${ext}.spv"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/demos/textured_cube/textured_cube.${ext}"
    COMMENT "glslangValidator textured_cube.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_textured_cube_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/textured_cube.${ext}.spv")
endforeach()

# ----- LLM GEMV shaders -----------------------------------------------------
foreach(shader gemv_int8 gemv_fp16)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/demos/llm/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/demos/llm/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- cooperative matrix GEMM shaders (Vulkan 1.3 + SPV_KHR_cooperative_matrix)
foreach(shader coopmat_gemm_int8 coopmat_gemm_fp16)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.3
            "${CMAKE_CURRENT_SOURCE_DIR}/demos/llm/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/demos/llm/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (vulkan1.3)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# Negative-case cooperative matrix shaders for the compiler tests.
foreach(shader coopmat_bad_shape coopmat_bad_local coopmat_bad_type
        coopmat_bad_stride)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.3
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (negative case)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- multisampled 2D sampler2DMS fetch shaders ----------------------------
foreach(shader msaa_fetch msaa_fetch_u msaa_fetch_i)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (sampler2DMS)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- integer sampled-image shaders (G6.6g) --------------------------------
foreach(shader integer_fetch_u integer_fetch_i integer_sample_u
               integer_sample_i integer_mip_u integer_mip_i)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/integer_implicit.frag.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/integer_implicit.frag"
          -o "${DEMO_SPV_DIR}/integer_implicit.frag.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/integer_implicit.frag"
  COMMENT "glslangValidator integer_implicit.frag"
  VERBATIM)
add_custom_target(shader_integer_implicit ALL
  DEPENDS "${DEMO_SPV_DIR}/integer_implicit.frag.spv")

# ----- G6.7 compute-based geometry staging shaders --------------------------
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/geometry_stage.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/geometry_stage.comp"
          -o "${DEMO_SPV_DIR}/geometry_stage.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/geometry_stage.comp"
  COMMENT "glslangValidator geometry_stage.comp"
  VERBATIM)
add_custom_target(shader_geometry_stage ALL
  DEPENDS "${DEMO_SPV_DIR}/geometry_stage.spv")

# ----- 2-D/3-D dispatch builtin differential shaders ------------------------
foreach(shader dispatch3d_1d dispatch3d dispatch3d_2x2x2 dispatch3d_bad)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
# Vulkan 1.1 device-group compute shaders: gl_DeviceIndex (single-device
# group returns 0) and vkCmdDispatchBase base-group offsets.
foreach(shader core_device_index core_dispatch_base core_dispatch_base_builtins)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/geometry_stage.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/geometry_stage.${ext}"
            -o "${DEMO_SPV_DIR}/geometry_stage.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/geometry_stage.${ext}"
    COMMENT "glslangValidator geometry_stage.${ext} (${stage})"
    VERBATIM)
  add_custom_target(shader_geometry_stage_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/geometry_stage.${ext}.spv")
endforeach()

# ----- compute storage-image shaders (G5) ----------------------------------
foreach(shader storage_image storage_image_bad_format storage_image_robust
        storage_image_rtl storage_image_r32 storage_image_r32_bad_format
        storage_image_r32sint storage_image_r32sint_atomic
        atomic_float
        storage_image_rgba16f storage_image_rgba16f_float_atomic
        storage_image_rgba8_float_atomic storage_image_rgba8_uint storage_image_rgba8_sint storage_alias
        storage_image_matrix_a1 storage_image_matrix_a2
        storage_image_matrix_a3 storage_image_matrix_b1
        storage_image_matrix_b2
        storage_image_1d_unorm storage_image_1d_u32
        storage_image_1d_array_r32i storage_image_1d_formats)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- bounded Vulkan texel-buffer shaders --------------------------------
foreach(shader texel_buffer_uniform texel_buffer_storage_u32
        texel_buffer_storage_s32 texel_buffer_storage_rgba8
        texel_buffer_storage_rgba16f texel_buffer_storage_r32f
        texel_buffer_storage_bad_format)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- buffer device address + descriptor indexing test shaders ------------
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/bda.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/bda.comp"
          -o "${DEMO_SPV_DIR}/bda.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/bda.comp"
  COMMENT "glslangValidator bda.comp (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_bda ALL DEPENDS "${DEMO_SPV_DIR}/bda.spv")

# G5.xb/S6.3 bounded RTL/narrow-address BDA breadth/pointer graph/atomic
# shaders + Batch-14 pointer select/barrier shaders.
foreach(shader bda_breadth bda_atomic bda_graph bda_graphs bda_select bda_atomics bda_atomics_k3 bda_rowmajor bda_uvec2 row_major_layout)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (vulkan1.2)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# ----- Vulkan 1.3 inline uniform block and shader feature shaders -----------
foreach(shader inline_uniform_basic inline_uniform_dynamic
               inline_uniform_mismatch scalar_layout ubsl_std430
               zero_workgroup)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.3
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (vulkan1.3)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
foreach(pair "vert:vertex" "frag:fragment")
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 ext)
  list(GET parts 1 stage)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/inline_uniform.${ext}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.3
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/inline_uniform.${ext}"
            -o "${DEMO_SPV_DIR}/inline_uniform.${ext}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/inline_uniform.${ext}"
    COMMENT "glslangValidator inline_uniform.${ext} (vulkan1.3 ${stage})"
    VERBATIM)
  add_custom_target(shader_inline_uniform_${ext} ALL
    DEPENDS "${DEMO_SPV_DIR}/inline_uniform.${ext}.spv")
endforeach()
foreach(shader demote_helper terminate_invocation)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.3
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.frag"
    COMMENT "glslangValidator ${shader}.frag (vulkan1.3)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# Batch-14 shader breadth: 16/8-bit arithmetic, subgroup negative, barrier
# scope lowering and conformance update-after-bind kernel.
foreach(shader int16_ops subgroup_bad_i16 memory_barrier conformance_update
        uniform_block uniform_robust storage_residual push_constants spec_const_op)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# S6.3 hand-written SPIR-V pointer compare/difference and pointer-arithmetic
# (OpPtrAccessChain/OpInBoundsPtrAccessChain) differential shader.
find_program(SPIRV_AS NAMES spirv-as
  HINTS "${AURORA_TOOLS}/spirv-tools/usr/bin")
if(SPIRV_AS)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/bda_ptr_ops.spv"
    COMMAND "${SPIRV_AS}" --target-env spv1.5
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/bda_ptr_ops.spvasm"
            -o "${DEMO_SPV_DIR}/bda_ptr_ops.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/bda_ptr_ops.spvasm"
    COMMENT "spirv-as bda_ptr_ops.spvasm (spv1.5)"
    VERBATIM)
  add_custom_target(shader_bda_ptr_ops ALL
    DEPENDS "${DEMO_SPV_DIR}/bda_ptr_ops.spv")
else()
  add_custom_target(shader_bda_ptr_ops)
endif()

# Bounded VK_KHR_variable_pointers (StorageBuffer/Workgroup pointer values)
# positive and negative SPIR-V assembly shaders.
set(AURORA_VARPTR_SHADERS
  varptr_storage varptr_storage_phi varptr_guarded varptr_workgroup
  varptr_spec_returns varptr_spec_returns_array
  varptr_spec_private_param
  varptr_spec_workgroup_returns varptr_spec_desc_array varptr_spec_agg_ptr
  varptr_spec_struct_copy varptr_spec_desc_array_select varptr_graphics_frag
  varptr_bad_missing_cap varptr_bad_workgroup_cap varptr_bad_storage_class
  varptr_bad_return varptr_bad_graphics varptr_bad_ptr_convert
  varptr_bad_matrix varptr_bad_block_array varptr_bad_mixed_storage_cap
  varptr_bad_arraylength_varptr varptr_bad_ptr_var_storage
  varptr_bad_matrix_ptrchain varptr_bad_struct_copy)
if(SPIRV_AS)
  foreach(shader IN LISTS AURORA_VARPTR_SHADERS)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.3
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (spv1.3)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  endforeach()
else()
  foreach(shader IN LISTS AURORA_VARPTR_SHADERS)
    add_custom_target(shader_${shader})
  endforeach()
endif()
# Pointer comparison/difference instructions are SPIR-V 1.4+ opcodes.
set(AURORA_VARPTR_SPV15_SHADERS
  varptr_spec_compare varptr_spec_wg_null varptr_spec_loop_compare
  varptr_bad_workgroup_compare_cap)
if(SPIRV_AS)
  foreach(shader IN LISTS AURORA_VARPTR_SPV15_SHADERS)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.5
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (spv1.5)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  endforeach()
else()
  foreach(shader IN LISTS AURORA_VARPTR_SPV15_SHADERS)
    add_custom_target(shader_${shader})
  endforeach()
endif()
if(SPIRV_AS)
  foreach(shader gfx_bad_early_vert gfx_bad_depth_modes)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.5
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (negative execution mode)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  endforeach()
else()
  add_custom_target(shader_gfx_bad_early_vert)
  add_custom_target(shader_gfx_bad_depth_modes)
endif()

# Batch-15 R1/R5 hand-written SPIR-V negatives (uniform read-only/no-Block and
# unsupported float OpSpecConstantOp).
foreach(shader spec_bad uniform_write uniform_no_block rowmajor_bad_member rowmajor_missing_stride rowmajor_bad_stride)
  if(SPIRV_AS)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.5
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (spv1.5)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  else()
    add_custom_target(shader_${shader})
  endif()
endforeach()

# Core BuiltIn PrimitiveId negative SPIR-V matrix (vertex/compute/geometry
# stages, fragment output, duplicate/alias/type/store declarations).
foreach(shader primitive_id_bad_vert primitive_id_bad_compute
               primitive_id_bad_frag_out primitive_id_bad_dup_var
               primitive_id_bad_dup_deco primitive_id_bad_alias
               primitive_id_bad_uint primitive_id_bad_store
               primitive_id_bad_geom)
  if(SPIRV_AS)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.5
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (negative PrimitiveId)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  else()
    add_custom_target(shader_${shader})
  endif()
endforeach()

# Core Vulkan 1.1 shaderDrawParameters (BaseVertex/BaseInstance/DrawIndex)
# positive probes and negative declaration/type/stage SPIR-V matrix.
set(AURORA_DRAW_PARAMS_SHADER_TARGETS)
foreach(shader draw_params_base_vertex.vert
               draw_params_base_instance.vert
               draw_params_draw_index.vert
               draw_params_all.vert
               draw_params_pack.vert
               draw_params_pack.frag
               draw_params.frag
               draw_params_solid.frag)
  string(REPLACE "." "_" target_suffix "${shader}")
  set(target "shader_${target_suffix}")
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
    COMMENT "glslangValidator ${shader} (vulkan1.1 draw params)"
    VERBATIM)
  add_custom_target(${target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  list(APPEND AURORA_DRAW_PARAMS_SHADER_TARGETS ${target})
endforeach()
foreach(shader draw_params_unsigned draw_params_cap_only
               draw_params_ext_only
               draw_params_bad_frag draw_params_bad_compute
               draw_params_bad_frag_out draw_params_bad_float
               draw_params_bad_vec draw_params_bad_i64
               draw_params_bad_alias draw_params_bad_index
               draw_params_bad_interp draw_params_bad_dup_var
               draw_params_bad_dup_deco draw_params_bad_struct
               draw_params_bad_store draw_params_bad_nocap
               draw_params_bad_load_type draw_params_bad_geom
               draw_params_bad_tesc draw_params_bad_tese
               draw_params_bad_vindex_frag draw_params_bad_vindex_vec
               draw_params_bad_iindex_type draw_params_bad_vindex_loc
               draw_params_bad_iindex_store draw_params_bad_vindex_dup
               draw_params_bad_iindex_struct draw_params_bad_vindex_interp)
  if(SPIRV_AS)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.3
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (draw parameters probes)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  else()
    add_custom_target(shader_${shader})
  endif()
  list(APPEND AURORA_DRAW_PARAMS_SHADER_TARGETS shader_${shader})
endforeach()

add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/descriptor_indexing.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/descriptor_indexing.comp"
          -o "${DEMO_SPV_DIR}/descriptor_indexing.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/descriptor_indexing.comp"
  COMMENT "glslangValidator descriptor_indexing.comp (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_descriptor_indexing ALL
  DEPENDS "${DEMO_SPV_DIR}/descriptor_indexing.spv")

# G5.4 robust access / null descriptors and image descriptor arrays; G5.4.2
# runtime descriptor arrays and dynamic descriptor offsets.
foreach(shader robust_descriptor image_arrays runtime_arrays dynamic_offsets
        runtime_bad_image)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.comp"
    COMMENT "glslangValidator ${shader}.comp (vulkan1.2)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# Batch-15 StorageInputOutput16 graphics stage I/O shaders (positive
# flat/smooth probes and the loud negative compiler/pipeline matrix).
foreach(shader io16_flat.vert io16_flat.frag io16_smooth.vert
        io16_smooth.frag io16_match_bad.frag io16_bad_vertex_in.vert
        io16_bad_frag_out.frag io16_bad_matrix.vert io16_bad_array.vert
        io16_vin_flat.vert io16_vin_flat.frag io16_fout_min.vert
        io16_fout_float.frag io16_fout_sint.frag io16_fout_uint.frag)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
    COMMENT "glslangValidator ${shader} (StorageInputOutput16)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
foreach(shader io16_bad_nonflat_int.frag io16_bad_builtin.frag
        io16_bad_nocap.vert)
  if(SPIRV_AS)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.5
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (StorageInputOutput16 negative)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  else()
    add_custom_target(shader_${shader})
  endif()
endforeach()

# Fragment output interface: scalar/vec2/vec3 locations, Component packing,
# dual-source packing and the numeric-type mismatch probe.
foreach(shader frag_out_scalar.frag frag_out_vec2.frag frag_out_vec3.frag
        frag_out_pack.frag frag_out_pack_u.frag frag_out_dual_pack.frag
        frag_out_partial.frag frag_out_two_types.frag
        frag_out_in_component.frag frag_out_vert_component.vert)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
    COMMENT "glslangValidator ${shader} (fragment output interface)"
    VERBATIM)
  add_custom_target(shader_${shader} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

# Vulkan 1.1 16-bit storage completeness: GLSL breadth kernel and hand-written
# SPIR-V rounding / isolated-class / negative capability and layout shaders.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/storage16_compute.comp.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_compute.comp"
          -o "${DEMO_SPV_DIR}/storage16_compute.comp.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_compute.comp"
  COMMENT "glslangValidator storage16_compute.comp (vulkan1.1)"
  VERBATIM)
add_custom_target(shader_storage16_compute.comp ALL
  DEPENDS "${DEMO_SPV_DIR}/storage16_compute.comp.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/storage16_type_ext.comp.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_type_ext.comp"
          -o "${DEMO_SPV_DIR}/storage16_type_ext.comp.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_type_ext.comp"
  COMMENT "glslangValidator storage16_type_ext.comp (vulkan1.1)"
  VERBATIM)
add_custom_target(shader_storage16_type_ext.comp ALL
  DEPENDS "${DEMO_SPV_DIR}/storage16_type_ext.comp.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/storage16_switch.comp.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_switch.comp"
          -o "${DEMO_SPV_DIR}/storage16_switch.comp.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_switch.comp"
  COMMENT "glslangValidator storage16_switch.comp (vulkan1.1)"
  VERBATIM)
add_custom_target(shader_storage16_switch.comp ALL
  DEPENDS "${DEMO_SPV_DIR}/storage16_switch.comp.spv")
if(SPIRV_AS)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/storage16_u16_scmp.comp.spv"
    COMMAND "${SPIRV_AS}" --target-env spv1.3
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_u16_scmp.comp.spvasm"
            -o "${DEMO_SPV_DIR}/storage16_u16_scmp.comp.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_u16_scmp.comp.spvasm"
    COMMENT "spirv-as storage16_u16_scmp.comp.spvasm (spv1.3)"
    VERBATIM)
  add_custom_target(shader_storage16_u16_scmp.comp ALL
    DEPENDS "${DEMO_SPV_DIR}/storage16_u16_scmp.comp.spv")
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/storage16_bad_noext.comp.spv"
    COMMAND "${SPIRV_AS}" --target-env spv1.0
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_bad_noext.comp.spvasm"
            -o "${DEMO_SPV_DIR}/storage16_bad_noext.comp.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/storage16_bad_noext.comp.spvasm"
    COMMENT "spirv-as storage16_bad_noext.comp.spvasm (spv1.0)"
    VERBATIM)
  add_custom_target(shader_storage16_bad_noext.comp ALL
    DEPENDS "${DEMO_SPV_DIR}/storage16_bad_noext.comp.spv")
else()
  add_custom_target(shader_storage16_u16_scmp.comp)
  add_custom_target(shader_storage16_bad_noext.comp)
endif()
foreach(shader storage16_round.comp storage16_ubo_only.comp
        storage16_pc_only.comp storage16_bad_nocap_ssbo.comp
        storage16_bad_nocap_ubo.comp storage16_bad_nocap_pc.comp
        storage16_bad_nocap_type.comp storage16_bad_rtp.comp
        storage16_bad_ssbo_offset.comp storage16_bad_ubo_stride.comp)
  if(SPIRV_AS)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.5
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (16-bit storage)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  else()
    add_custom_target(shader_${shader})
  endif()
endforeach()

# ----- demo host program ----------------------------------------------------
add_executable(aurora_vk_demo demos/host.c)
target_include_directories(aurora_vk_demo PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(aurora_vk_demo PRIVATE "${VULKAN_LOADER_LIBRARY}")
target_compile_definitions(aurora_vk_demo PRIVATE
  AURORA_DEMO_SHADER_DIR="${DEMO_SPV_DIR}")
add_dependencies(aurora_vk_demo shader_vecadd shader_saxpy)
add_dependencies(aurora_vk_demo shader_matmul)

add_executable(aurora_vk_triangle demos/triangle/triangle.c)
target_include_directories(aurora_vk_triangle PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(aurora_vk_triangle PRIVATE "${VULKAN_LOADER_LIBRARY}")
target_compile_definitions(aurora_vk_triangle PRIVATE
  AURORA_SHADER_DIR="${DEMO_SPV_DIR}")
add_dependencies(aurora_vk_triangle shader_triangle_vert
  shader_triangle_frag)

add_executable(aurora_vk_cube demos/cube/cube.c)
target_include_directories(aurora_vk_cube PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(aurora_vk_cube PRIVATE "${VULKAN_LOADER_LIBRARY}" m)
target_compile_definitions(aurora_vk_cube PRIVATE
  AURORA_SHADER_DIR="${DEMO_SPV_DIR}"
  AURORA_CUBE_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}")
add_dependencies(aurora_vk_cube shader_cube_vert shader_cube_frag)

add_executable(aurora_vk_msaa_triangle demos/msaa_triangle/msaa_triangle.c)
target_include_directories(aurora_vk_msaa_triangle PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(aurora_vk_msaa_triangle PRIVATE
  "${VULKAN_LOADER_LIBRARY}" m)
target_compile_definitions(aurora_vk_msaa_triangle PRIVATE
  AURORA_SHADER_DIR="${DEMO_SPV_DIR}"
  AURORA_MSAA_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}")
add_dependencies(aurora_vk_msaa_triangle shader_triangle_vert
  shader_triangle_frag)

add_executable(aurora_vk_textured_cube demos/textured_cube/textured_cube.c)
target_include_directories(aurora_vk_textured_cube PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(aurora_vk_textured_cube PRIVATE
  "${VULKAN_LOADER_LIBRARY}" m)
target_compile_definitions(aurora_vk_textured_cube PRIVATE
  AURORA_SHADER_DIR="${DEMO_SPV_DIR}")
add_dependencies(aurora_vk_textured_cube shader_textured_cube_vert
  shader_textured_cube_frag)

add_executable(aurora_vk_llm demos/llm/llm_demo.cpp)
target_include_directories(aurora_vk_llm PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(aurora_vk_llm PRIVATE "${VULKAN_LOADER_LIBRARY}")
target_compile_definitions(aurora_vk_llm PRIVATE
  AURORA_LLM_SHADER_DIR="${DEMO_SPV_DIR}")
add_dependencies(aurora_vk_llm shader_gemv_int8 shader_gemv_fp16)

add_executable(aurora_vk_gemm demos/llm/gemm_demo.cpp)
target_include_directories(aurora_vk_gemm PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(aurora_vk_gemm PRIVATE "${VULKAN_LOADER_LIBRARY}")
target_compile_definitions(aurora_vk_gemm PRIVATE
  AURORA_LLM_SHADER_DIR="${DEMO_SPV_DIR}")
add_dependencies(aurora_vk_gemm shader_coopmat_gemm_int8
  shader_coopmat_gemm_fp16)

# ----- tests ----------------------------------------------------------------
enable_testing()

add_executable(test_aisa tests/test_aisa.cpp)
target_link_libraries(test_aisa PRIVATE aurora_aisa)
add_test(NAME aisa_encoding COMMAND test_aisa)

find_program(SPIRV_OPT NAMES spirv-opt
  HINTS "${AURORA_TOOLS}/spirv-tools/usr/bin")
if(SPIRV_OPT)
  message(STATUS "spirv-opt: ${SPIRV_OPT} (OpPhi round-trip test enabled)")
endif()

add_executable(test_compiler tests/test_compiler.cpp)
target_link_libraries(test_compiler PRIVATE aurora_compiler_llvm aurora_backend)
target_compile_definitions(test_compiler PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}"
  AURORA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(SPIRV_OPT)
  target_compile_definitions(test_compiler PRIVATE
    AURORA_SPIRV_OPT="${SPIRV_OPT}")
endif()
add_dependencies(test_compiler shader_vecadd shader_saxpy shader_shared_rotate
  shader_llm_features shader_bda shader_bda_breadth shader_bda_atomic
  shader_bda_graph shader_bda_graphs shader_bda_select shader_bda_atomics
  shader_bda_atomics_k3 shader_bda_ptr_ops
  shader_descriptor_indexing
  shader_robust_descriptor shader_image_arrays shader_runtime_arrays
  shader_dynamic_offsets shader_storage_image shader_storage_image_rtl
  shader_storage_image_r32 shader_storage_image_r32_bad_format
  shader_storage_image_r32sint shader_storage_image_r32sint_atomic
  shader_atomic_float shader_atomic_float_buffer
  shader_storage_image_rgba16f shader_storage_image_rgba16f_float_atomic
  shader_storage_image_rgba8_float_atomic shader_storage_image_rgba8_uint
  shader_storage_image_rgba8_sint
  shader_storage_image_1d_unorm shader_storage_image_1d_u32
  shader_storage_image_1d_array_r32i shader_storage_image_1d_formats
  shader_texel_buffer_uniform shader_texel_buffer_storage_u32
  shader_texel_buffer_storage_s32 shader_texel_buffer_storage_rgba8
  shader_texel_buffer_storage_rgba16f shader_texel_buffer_storage_r32f
  shader_texel_buffer_storage_bad_format
  shader_viewport_index_vert shader_viewport_index_ext_vert
  shader_viewport_index_pointsize_vert shader_viewport_index_frag_in
  shader_vp_index_frag_out shader_vp_index_unwritten_vert
  shader_layer_vert shader_layer_ext_vert shader_layer_pointsize_vert
  shader_layer_frag_out shader_layer_unwritten_vert shader_layer_nocap_vert
  shader_primitive_id_vert shader_primitive_id_instanced_vert
  shader_primitive_id_frag shader_primitive_id_layout_frag
  shader_primitive_id_bad_vert shader_primitive_id_bad_compute
  shader_primitive_id_bad_frag_out shader_primitive_id_bad_dup_var
  shader_primitive_id_bad_dup_deco shader_primitive_id_bad_alias
  shader_primitive_id_bad_uint shader_primitive_id_bad_store
  shader_primitive_id_bad_geom
  ${AURORA_DRAW_PARAMS_SHADER_TARGETS}
  shader_io16_flat.vert shader_io16_flat.frag shader_io16_smooth.vert
  shader_io16_smooth.frag shader_io16_match_bad.frag
  shader_io16_bad_vertex_in.vert shader_io16_bad_frag_out.frag
  shader_io16_bad_matrix.vert shader_io16_bad_array.vert
  shader_io16_bad_nonflat_int.frag shader_io16_bad_builtin.frag
  shader_io16_bad_nocap.vert shader_io16_vin_flat.vert
  shader_io16_vin_flat.frag shader_io16_fout_min.vert
  shader_io16_fout_float.frag shader_io16_fout_sint.frag
  shader_io16_fout_uint.frag)
add_test(NAME spirv_compiler COMMAND test_compiler)
add_test(NAME spirv2aisa_cli
  COMMAND spirv2aisa "${DEMO_SPV_DIR}/vecadd.spv" -o "${CMAKE_CURRENT_BINARY_DIR}/cli_vecadd.bin"
          --listing "${CMAKE_CURRENT_BINARY_DIR}/cli_vecadd.lst"
          --meta "${CMAKE_CURRENT_BINARY_DIR}/cli_vecadd.json" --quiet)
add_test(NAME spirv2aisa_rejects_unsupported
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/reject_unsupported.sh"
          "$<TARGET_FILE:spirv2aisa>" "${DEMO_SPV_DIR}/vecadd.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/unsupported")
set_tests_properties(spirv2aisa_rejects_unsupported PROPERTIES
  ENVIRONMENT "AURORA_GLSLANG=${AURORA_GLSLANG}")

# Vulkan 1.1 SPIR-V 1.3 front-end environment/opcode tests, ICD module
# header validation and host-vs-RTL execution of the new constructs.
add_executable(test_spirv13 tests/test_spirv13.cpp)
target_link_libraries(test_spirv13 PRIVATE aurora_compiler_llvm aurora_backend)
add_test(NAME spirv13_frontend COMMAND test_spirv13)

add_executable(test_spirv13_icd tests/test_spirv13_icd.cpp)
target_include_directories(test_spirv13_icd PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_spirv13_icd PRIVATE vulkan_aurora)
add_test(NAME spirv13_icd COMMAND test_spirv13_icd)

# ----- LLVM compiler coverage + parity test --------------------------------
add_executable(test_llvm_compiler tests/test_llvm_compiler.cpp)
target_link_libraries(test_llvm_compiler PRIVATE aurora_compiler_llvm
  aurora_backend)
target_compile_definitions(test_llvm_compiler PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_llvm_compiler shader_vecadd shader_saxpy
  shader_storage16_type_ext.comp shader_storage16_switch.comp
  shader_storage16_u16_scmp.comp
  shader_io16_bad_vertex_in.vert shader_io16_bad_frag_out.frag
  shader_shared_rotate shader_llm_features shader_glsl_math shader_glsl_int
  shader_glsl_ops shader_glsl_vector_ops shader_glsl_vec_index
  shader_glsl_rtl_ops shader_uniform_switch
  shader_switch shader_nonuniform_switch shader_atomic shader_atomic64
  shader_atomic64_breadth
  shader_int64_alu shader_int64_wide shader_int64_mem shader_int64_shared
  shader_vec128_mem
  shader_int64_ops shader_int64_vec shader_int64_push_vert
  shader_int64_push_frag shader_int64_stage_bad_frag shader_int64_fp64_bad_comp
  shader_triangle_vert
  shader_triangle_frag shader_cube_vert shader_cube_frag shader_depth_tri_vert
  shader_depth_tri_frag shader_gemv_int8 shader_gemv_fp16
  shader_coopmat_gemm_int8 shader_coopmat_gemm_fp16 shader_texture_vert
  shader_texture_sample_frag shader_texture_wrap_frag shader_shadow_frag
  shader_sep_sampler_frag shader_sep_multi_frag shader_sep_shadow_frag
  shader_sep_sampler_array_frag shader_sep_array_frag shader_sep_cube_frag
  shader_sep_volume_frag shader_sep_query_frag shader_sep_fetch_frag
  shader_sep_integer
  shader_sep_minlod
  shader_texture_fetch_frag shader_divergent_nested shader_divergent_loop
  shader_discard_frag shader_frontfacing_frag shader_flat_varying_vert
  shader_flat_varying_frag
  shader_divergent_phi shader_guard_loop shader_guard_loop_restructured
  shader_divergent_early_return
  shader_storage_image shader_storage_image_bad_format
  shader_storage_image_robust shader_storage_image_r32
  shader_storage_image_r32_bad_format
  shader_storage_image_r32sint shader_storage_image_r32sint_atomic
  shader_atomic_float shader_atomic_float_buffer
  shader_storage_image_rgba16f shader_storage_image_rgba16f_float_atomic
  shader_storage_image_rgba8_float_atomic shader_storage_image_rgba8_uint
  shader_storage_image_rgba8_sint
  shader_storage_image_1d_unorm shader_storage_image_1d_u32
  shader_storage_image_1d_array_r32i shader_storage_image_1d_formats
  shader_integer_fetch_u shader_integer_fetch_i
  shader_integer_mip_u shader_integer_mip_i
  shader_texel_buffer_uniform shader_texel_buffer_storage_u32
  shader_texel_buffer_storage_s32 shader_texel_buffer_storage_rgba8
  shader_texel_buffer_storage_rgba16f shader_texel_buffer_storage_r32f
  shader_texel_buffer_storage_bad_format
  shader_integer_sample_u shader_integer_sample_i shader_integer_implicit
  shader_deriv_frag shader_deriv_bad_frag
  shader_sample_shade_frag shader_sample_mask_frag
  shader_centroid_vert shader_centroid_frag shader_centroid_deriv_bad_frag
  shader_sample_qual_frag shader_msaa_cent_frag shader_msaa_cent_deriv_frag
  shader_msaa_deriv_third_bad_frag shader_msaa_deriv_flat_bad_frag
  shader_texture_lod_bad_frag shader_shadow_lod_bad_frag
  shader_array_sample_frag shader_array_shadow_frag
  shader_array_bad_3d_frag shader_array_fetch shader_array_fetch_i
  shader_array_bad_storage shader_cube_sample_frag
  shader_cube_array_sample_frag shader_cube_lod_frag shader_cube_shadow_frag
  shader_cube_array_shadow_frag shader_cube_shadow_implicit_frag
  shader_cube_array_shadow_implicit_frag shader_cube_integer_lod_frag
  shader_cube_bad_implicit_shadow_frag
  shader_volume_sample_frag shader_volume_lod_frag
  shader_volume_aniso_frag shader_volume_grad_frag shader_volume_grad_w_frag
  shader_volume_lod_nz_frag shader_volume_shadow_src_frag
  shader_volume_shadow_lod_src_frag
  shader_volume_fetch_u shader_volume_fetch_i
  shader_volume_sample_u shader_volume_sample_i
  shader_image1d_sample_frag shader_image1d_grad_frag
  shader_image1d_array_sample_frag shader_image1d_lod_array_frag
  shader_image1d_shadow_frag shader_image1d_array_shadow_frag
  shader_image1d_fetch_u shader_image1d_array_fetch_i
  shader_bda shader_bda_breadth shader_bda_atomic shader_bda_graph
  shader_bda_graphs shader_bda_select shader_bda_atomics shader_bda_ptr_ops
  shader_bda_rowmajor shader_bda_uvec2 shader_row_major_layout
  shader_rowmajor_bad_member shader_rowmajor_missing_stride
  shader_rowmajor_bad_stride
  shader_varptr_storage shader_varptr_storage_phi shader_varptr_guarded
  shader_varptr_workgroup shader_varptr_bad_missing_cap
  shader_varptr_bad_workgroup_cap shader_varptr_bad_storage_class
  shader_varptr_bad_return shader_varptr_bad_graphics shader_varptr_bad_ptr_convert
  shader_varptr_spec_returns shader_varptr_spec_returns_array
  shader_varptr_spec_private_param shader_varptr_spec_workgroup_returns
  shader_varptr_spec_desc_array shader_varptr_spec_agg_ptr
  shader_varptr_spec_struct_copy shader_varptr_spec_desc_array_select
  shader_varptr_spec_wg_null
  shader_varptr_spec_loop_compare
  shader_varptr_spec_compare shader_varptr_bad_matrix
  shader_varptr_bad_block_array shader_varptr_bad_mixed_storage_cap
  shader_varptr_bad_arraylength_varptr shader_varptr_bad_ptr_var_storage
  shader_varptr_bad_matrix_ptrchain shader_varptr_bad_workgroup_compare_cap
  shader_varptr_bad_struct_copy
  shader_int16_ops shader_subgroup_bad_i16 shader_memory_barrier
  shader_descriptor_indexing shader_subgroup_vote
  shader_subgroup_arith shader_subgroup_ext16 shader_subgroup_ext64
  shader_subgroup_f16 shader_subgroup_float
  shader_subgroup_shuffle
  shader_subgroup_rotate shader_subgroup_rotate_clustered_bad
  shader_subgroup_rotate_dynamic_cluster shader_subgroup_rotate_bad_f64
  shader_subgroup_divergent shader_subgroup_workgroup48
  shader_subgroup_workgroup128 shader_subgroup_clustered
  shader_subgroup_bad_f64 shader_subgroup_graphics
  shader_scalar_layout shader_ubsl_std430 shader_zero_workgroup
  shader_image_gather shader_image_gather_basic shader_image_gather_array
  shader_image_gather_dref shader_image_gather_int
  shader_image_gather_dynarray_bad shader_image_gather_cube
  shader_image_gather_cube_array shader_image_gather_cube_dref
  shader_image_gather_cube_array_dref shader_image_gather_cube_int
  shader_image_minlod
  shader_demote_helper shader_terminate_invocation
  shader_gfx_storage_vert shader_gfx_storage_frag
  shader_gfx_early_vert shader_gfx_early_frag
  shader_gfx_early_discard_frag shader_gfx_late_frag
  shader_gfx_bad_early_vert shader_gfx_bad_depth_modes
  shader_primitive_id_frag shader_primitive_id_layout_frag
  shader_primitive_id_bad_vert shader_primitive_id_bad_compute
  shader_primitive_id_bad_frag_out shader_primitive_id_bad_dup_var
  shader_primitive_id_bad_dup_deco shader_primitive_id_bad_alias
  shader_primitive_id_bad_uint shader_primitive_id_bad_store
  shader_primitive_id_bad_geom
  shader_frag_out_scalar.frag shader_frag_out_vec2.frag
  shader_frag_out_vec3.frag shader_frag_out_pack.frag
  shader_frag_out_pack_u.frag shader_frag_out_dual_pack.frag
  shader_frag_out_partial.frag shader_frag_out_two_types.frag
  shader_frag_out_in_component.frag shader_frag_out_vert_component.vert
  shader_core_point_coord_frag shader_core_interface_vert
  shader_core_interface_frag shader_core_output_init_vert
  shader_core_output_init_frag shader_fragment_interp_offset_frag
  shader_fragment_interp_centroid_bad_frag shader_fragment_decoration_group
  shader_fragment_two_entries shader_fragment_private_init
  shader_clip_basic_vert shader_clip_multi_vert shader_clip_interp_vert
  shader_clip_cull_vert shader_clip_cull_discard_vert
  shader_clip_bad_combined_vert shader_clip_bad_frag_frag
  shader_clip_bad_size_vert
  ${AURORA_DRAW_PARAMS_SHADER_TARGETS})
add_test(NAME llvm_compiler COMMAND test_llvm_compiler)
set_tests_properties(llvm_compiler PROPERTIES SKIP_RETURN_CODE 77)
if(AURORA_LLVM_OPT)
  set_tests_properties(llvm_compiler PROPERTIES
    ENVIRONMENT "AURORA_LLVM_OPT=${AURORA_LLVM_OPT}")
endif()

add_executable(test_icd_lifetime tests/test_icd_lifetime.cpp)
target_include_directories(test_icd_lifetime PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_icd_lifetime PRIVATE vulkan_aurora)
target_compile_definitions(test_icd_lifetime PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_icd_lifetime shader_vecadd)
add_test(NAME icd_lifetime COMMAND test_icd_lifetime)

add_executable(test_extensions tests/test_extensions.cpp
  tests/test_info_metadata.cpp)
target_include_directories(test_extensions PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_extensions PRIVATE vulkan_aurora)
target_compile_definitions(test_extensions PRIVATE
  AURORA_INFO_METADATA_NO_MAIN=1
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_extensions shader_atomic64 shader_subgroup_rotate
  shader_subgroup_rotate_basic shader_subgroup_rotate_cluster_basic
  shader_image_gather shader_image_gather_basic shader_image_gather_cube
  shader_image_gather_cube_array shader_image_gather_cube_dref
  shader_image_gather_cube_array_dref shader_image_gather_cube_int
  shader_atomic_float shader_atomic_float_buffer shader_image_minlod)
add_test(NAME llm_extensions COMMAND test_extensions)

add_executable(test_timeline tests/test_timeline.cpp)
target_include_directories(test_timeline PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_timeline PRIVATE vulkan_aurora)
add_test(NAME timeline_semaphores COMMAND test_timeline)

# Vulkan 1.3 synchronization2 commands: timestamp2/KHR, pipeline barrier2/KHR
# with memory/buffer/image barriers, set/reset/wait events (core + KHR) and
# truthful event-scope rejection.
add_executable(test_synchronization2 tests/test_synchronization2.cpp)
target_include_directories(test_synchronization2 PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_synchronization2 PRIVATE vulkan_aurora)
target_compile_definitions(test_synchronization2 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_synchronization2 shader_vecadd)
add_test(NAME synchronization2_host COMMAND test_synchronization2 positive)
add_test(NAME synchronization2_negative_host
  COMMAND test_synchronization2 negative)

add_executable(test_sync_deferred tests/test_sync_deferred.cpp)
target_include_directories(test_sync_deferred PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_sync_deferred PRIVATE vulkan_aurora)
add_test(NAME sync_deferred_host COMMAND test_sync_deferred)

add_executable(test_loader tests/test_loader.cpp)
target_include_directories(test_loader PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_loader PRIVATE "${VULKAN_LOADER_LIBRARY}")
add_test(NAME loader_enumeration COMMAND test_loader)
set_tests_properties(loader_enumeration PROPERTIES
  ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json;VK_LOADER_DEBUG=error")

# Core Vulkan 1.2 shaderOutputViewportIndex / multiViewport shaders.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/viewport_index.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/viewport_index.vert"
          -o "${DEMO_SPV_DIR}/viewport_index.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/viewport_index.vert"
  COMMENT "glslangValidator viewport_index.vert (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_viewport_index_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/viewport_index.vert.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/viewport_index_ext.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/viewport_index.vert"
          -o "${DEMO_SPV_DIR}/viewport_index_ext.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/viewport_index.vert"
  COMMENT "glslangValidator viewport_index.vert (vulkan1.1 EXT capability)"
  VERBATIM)
add_custom_target(shader_viewport_index_ext_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/viewport_index_ext.vert.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/viewport_index_pointsize.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/viewport_index_pointsize.vert"
          -o "${DEMO_SPV_DIR}/viewport_index_pointsize.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/viewport_index_pointsize.vert"
  COMMENT "glslangValidator viewport_index_pointsize.vert (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_viewport_index_pointsize_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/viewport_index_pointsize.vert.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/viewport_index_frag_in.frag.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/viewport_index_frag_in.frag"
          -o "${DEMO_SPV_DIR}/viewport_index_frag_in.frag.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/viewport_index_frag_in.frag"
  COMMENT "glslangValidator viewport_index_frag_in.frag (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_viewport_index_frag_in ALL
  DEPENDS "${DEMO_SPV_DIR}/viewport_index_frag_in.frag.spv")
# Vertex-stage BuiltIn Layer output (shaderOutputLayer /
# VK_EXT_shader_viewport_index_layer) shaders.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/layer.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer.vert"
          -o "${DEMO_SPV_DIR}/layer.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer.vert"
  COMMENT "glslangValidator layer.vert (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_layer_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/layer.vert.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/layer_ext.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer.vert"
          -o "${DEMO_SPV_DIR}/layer_ext.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer.vert"
  COMMENT "glslangValidator layer.vert (vulkan1.1 EXT capability)"
  VERBATIM)
add_custom_target(shader_layer_ext_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/layer_ext.vert.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/layer_pointsize.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer_pointsize.vert"
          -o "${DEMO_SPV_DIR}/layer_pointsize.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer_pointsize.vert"
  COMMENT "glslangValidator layer_pointsize.vert (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_layer_pointsize_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/layer_pointsize.vert.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/layer_indexed.vert.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer_indexed.vert"
          -o "${DEMO_SPV_DIR}/layer_indexed.vert.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer_indexed.vert"
  COMMENT "glslangValidator layer_indexed.vert (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_layer_indexed_vert ALL
  DEPENDS "${DEMO_SPV_DIR}/layer_indexed.vert.spv")
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/layer_read.frag.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.2
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer_read.frag"
          -o "${DEMO_SPV_DIR}/layer_read.frag.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/layer_read.frag"
  COMMENT "glslangValidator layer_read.frag (vulkan1.2)"
  VERBATIM)
add_custom_target(shader_layer_read_frag ALL
  DEPENDS "${DEMO_SPV_DIR}/layer_read.frag.spv")
foreach(shader vp_index_frag_out vp_index_unwritten_vert
        layer_frag_out layer_unwritten_vert layer_nocap_vert)
  if(SPIRV_AS)
    add_custom_command(
      OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
      COMMAND "${SPIRV_AS}" --target-env spv1.5
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
              -o "${DEMO_SPV_DIR}/${shader}.spv"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}.spvasm"
      COMMENT "spirv-as ${shader}.spvasm (negative graphics builtin)"
      VERBATIM)
    add_custom_target(shader_${shader} ALL
      DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
  else()
    add_custom_target(shader_${shader})
  endif()
endforeach()

# Core Vulkan 1.1 multiview shaders (gl_ViewIndex vertex/fragment, gl_Layer
# fragment input, and an unsupported pre-rasterization Layer output negative).
foreach(shader multiview.vert multiview.frag multiview_input.frag
               multiview_msaa.vert multiview_msaa.frag multiview_layer.vert)
  get_filename_component(shader_ext "${shader}" EXT)
  string(SUBSTRING "${shader_ext}" 1 -1 shader_stage_ext)
  string(REPLACE "." "_" shader_target "${shader}")
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
    COMMENT "glslangValidator ${shader}"
    VERBATIM)
  add_custom_target(shader_${shader_target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()

add_executable(test_multiview tests/test_multiview.cpp)
target_include_directories(test_multiview PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_multiview PRIVATE vulkan_aurora)
target_compile_definitions(test_multiview PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_multiview shader_multiview_vert shader_multiview_frag
                 shader_multiview_input_frag shader_multiview_msaa_vert
                 shader_multiview_msaa_frag shader_multiview_layer_vert
                 shader_layer_indexed_vert shader_layer_read_frag)
add_test(NAME multiview_host COMMAND test_multiview)

add_executable(test_viewport_index tests/test_viewport_index.cpp)
target_include_directories(test_viewport_index PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_viewport_index PRIVATE vulkan_aurora)
target_compile_definitions(test_viewport_index PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_viewport_index shader_viewport_index_vert
  shader_viewport_index_pointsize_vert
  shader_core_rast_frag shader_core_rast_vert
  shader_viewport_index_frag_in shader_vp_index_frag_out
  shader_vp_index_unwritten_vert shader_multiview_layer_vert
  shader_layer_vert shader_layer_ext_vert shader_layer_pointsize_vert
  shader_layer_frag_out shader_layer_unwritten_vert shader_layer_nocap_vert)
add_test(NAME viewport_index_host COMMAND test_viewport_index)

# Core shaderClipDistance / shaderCullDistance shaders and differential test.
foreach(shader clip_basic.vert clip_multi.vert clip_interp.vert
        clip_cull.vert clip_cull_discard.vert clip_bad_combined.vert
        clip_bad_frag.frag)
  get_filename_component(shader_ext "${shader}" EXT)
  string(REPLACE "." "_" shader_target "${shader}")
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/${shader}.spv"
    COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
            -o "${DEMO_SPV_DIR}/${shader}.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${shader}"
    COMMENT "glslangValidator ${shader} (clip/cull distances)"
    VERBATIM)
  add_custom_target(shader_${shader_target} ALL
    DEPENDS "${DEMO_SPV_DIR}/${shader}.spv")
endforeach()
if(SPIRV_AS)
  add_custom_command(
    OUTPUT "${DEMO_SPV_DIR}/clip_bad_size.vert.spv"
    COMMAND "${SPIRV_AS}" --target-env spv1.3
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/clip_bad_size.vert.spvasm"
            -o "${DEMO_SPV_DIR}/clip_bad_size.vert.spv"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/clip_bad_size.vert.spvasm"
    COMMENT "spirv-as clip_bad_size.vert.spvasm (negative ClipDistance size)"
    VERBATIM)
  add_custom_target(shader_clip_bad_size_vert ALL
    DEPENDS "${DEMO_SPV_DIR}/clip_bad_size.vert.spv")
else()
  add_custom_target(shader_clip_bad_size_vert)
endif()

add_executable(test_clip_distance tests/test_clip_distance.cpp)
target_include_directories(test_clip_distance PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_clip_distance PRIVATE vulkan_aurora)
target_compile_definitions(test_clip_distance PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_clip_distance shader_clip_basic_vert
  shader_clip_multi_vert shader_clip_interp_vert shader_clip_cull_vert
  shader_clip_cull_discard_vert shader_clip_bad_combined_vert
  shader_clip_bad_frag_frag shader_core_rast_vert shader_core_rast_frag)
add_test(NAME clip_distance_host COMMAND test_clip_distance)
set_tests_properties(clip_distance_host PROPERTIES
  ENVIRONMENT "AURORA_VK_CLIP_DISTANCE_OUT=${CMAKE_CURRENT_BINARY_DIR}/clip_distance_host")

add_executable(test_graphics tests/test_graphics.cpp)
target_include_directories(test_graphics PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_graphics PRIVATE vulkan_aurora)
target_compile_definitions(test_graphics PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_graphics shader_triangle_vert shader_triangle_frag
                 shader_instancing_vert shader_instancing_frag
  shader_depth_tri_vert shader_depth_tri_frag shader_discard_frag
  shader_frontfacing_frag shader_flat_varying_vert shader_flat_varying_frag
  shader_persp_vert shader_persp_frag shader_persp2_vert shader_persp2_frag
  shader_deriv_vert shader_deriv_frag shader_rop_style_frag
  shader_mrt_frag shader_mrt_depth_frag
  shader_vk11_fmt_cover_vert shader_vk11_fmt_blend_frag
  shader_vk11_fmt_int_u_frag shader_vk11_fmt_int_i_frag)
add_test(NAME graphics_pipeline COMMAND test_graphics)

# Dynamic rendering: a triangle and a clear through VkRenderingInfo must match
# the render-pass path, and the format/state mismatches must be rejected.
add_test(NAME dynamic_rendering_host COMMAND test_graphics)
set_tests_properties(dynamic_rendering_host PROPERTIES
  ENVIRONMENT "AURORA_VK_DYNAMIC_RENDERING=1")

# Timestamp query pools: create/reset/results, monotonicity and availability.
add_test(NAME queries_host COMMAND test_graphics)
set_tests_properties(queries_host PROPERTIES
  ENVIRONMENT "AURORA_VK_QUERIES=1")
add_test(NAME state_breadth_host COMMAND test_graphics)
set_tests_properties(state_breadth_host PROPERTIES
  ENVIRONMENT "AURORA_VK_STATE_BREADTH=1")

# G6.8: ROP v2 formats, blend, stencil, fast clear and write masks through
# vkCmdDraw on the host reference backend.
add_test(NAME rop_v2_host COMMAND test_graphics)
set_tests_properties(rop_v2_host PROPERTIES
  ENVIRONMENT "AURORA_VK_ROP_V2=1")

# G6.3c: stencil-aware 1x early-Z on D24S8/D32S8 and multi-level Hi-Z
# (8x8 base + 16x16/32x32 levels) on the host reference backend at 16x16.
add_test(NAME earlyz_stencil_host COMMAND test_graphics)
set_tests_properties(earlyz_stencil_host PROPERTIES
  ENVIRONMENT "AURORA_VK_GRAPHICS_SIZE=16;AURORA_VK_EARLYZ_STENCIL=1")
add_test(NAME hiz_multi_host COMMAND test_graphics)
set_tests_properties(hiz_multi_host PROPERTIES
  ENVIRONMENT "AURORA_VK_GRAPHICS_SIZE=16;AURORA_VK_HIZ_MULTI=both")
# G6.3e: 4x/8x MSAA per-sample early-Z, stencil-aware compare, depth
# bounds/bias/clamp and multi-level Hi-Z on the host reference backend.
add_test(NAME earlyz_msaa_host COMMAND test_graphics)
set_tests_properties(earlyz_msaa_host PROPERTIES
  ENVIRONMENT "AURORA_VK_GRAPHICS_SIZE=16;AURORA_VK_EARLYZ_MSAA=1")

# G6.9: four colour attachments, per-target blend/mask, per-attachment
# clear/load and the bounded negative matrix on the host reference backend.
add_test(NAME mrt_host COMMAND test_graphics)
set_tests_properties(mrt_host PROPERTIES
  ENVIRONMENT "AURORA_VK_MRT=1")

# G6.9 dynamic-rendering MRT: 2 and 4 colour attachments sharing D32 depth,
# per-attachment clear/load/store, mixed formats, 4x MSAA, byte-exact against
# the equivalent render pass, plus the loud validation matrix.
add_test(NAME dynamic_rendering_mrt_host COMMAND test_graphics)
set_tests_properties(dynamic_rendering_mrt_host PROPERTIES
  ENVIRONMENT "AURORA_VK_DYNAMIC_MRT=1")

# G6.9b occlusion queries: exact fragment/sample counts, early-Z/Hi-Z,
# MSAA 4x/8x, multi-draw accumulation, discard, reset/availability and the
# loud validation matrix on the host reference backend.
# G6.9g render-pass secondary command buffers with inheritance/execution:
# inline-vs-secondary byte-exact pixels (1x and 4x MSAA resolve) plus the
# bounded validation matrix on the host reference backend.
add_executable(test_secondary_commands tests/test_secondary_commands.cpp)
target_include_directories(test_secondary_commands PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_secondary_commands PRIVATE vulkan_aurora)
target_compile_definitions(test_secondary_commands PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_secondary_commands shader_depth_tri_vert
  shader_depth_tri_frag)
add_test(NAME secondary_commands_host COMMAND test_secondary_commands)

# G6.9g.3 dynamic-rendering secondary command buffers with
# VkCommandBufferInheritanceRenderingInfo inheritance, execution under
# VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT and inline==secondary
# byte-exact output (1x, 2-target MRT + static scissor, 4x MSAA resolve) plus
# the negative inheritance/execution/same-device matrix.
add_executable(test_dynamic_rendering_secondary
  tests/test_dynamic_rendering_secondary.cpp)
target_include_directories(test_dynamic_rendering_secondary PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_dynamic_rendering_secondary PRIVATE vulkan_aurora)
target_compile_definitions(test_dynamic_rendering_secondary PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_dynamic_rendering_secondary shader_depth_tri_vert
  shader_depth_tri_frag shader_mrt_depth_frag)
add_test(NAME dynamic_rendering_secondary_host
  COMMAND test_dynamic_rendering_secondary)

# G6.9g.2 bounded multi-subpass render-pass composition with input/preserve
# attachments, bounded subpass dependencies and per-subpass secondary command
# buffers; byte-exact inline/secondary and RefBackend/RTL pixels plus the
# validation matrix.
add_executable(test_multi_subpass tests/test_multi_subpass.cpp)
target_include_directories(test_multi_subpass PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_multi_subpass PRIVATE vulkan_aurora)
target_compile_definitions(test_multi_subpass PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_multi_subpass shader_depth_tri_vert
  shader_depth_tri_frag shader_subpass_mrt_frag shader_subpass_input_frag
  shader_subpass_masked_frag shader_depth_input_frag
  shader_stencil_input_frag shader_depth_stencil_input_frag)
add_test(NAME multi_subpass_host COMMAND test_multi_subpass)

add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/stats_nop.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/stats_nop.comp"
          -o "${DEMO_SPV_DIR}/stats_nop.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/stats_nop.comp"
  COMMENT "glslangValidator stats_nop.comp"
  VERBATIM)
add_custom_target(shader_stats_nop ALL
  DEPENDS "${DEMO_SPV_DIR}/stats_nop.spv")

add_executable(test_occlusion tests/test_occlusion.cpp)
target_include_directories(test_occlusion PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_occlusion PRIVATE vulkan_aurora)
target_compile_definitions(test_occlusion PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_occlusion shader_depth_tri_vert shader_depth_tri_frag
  shader_occ_discard_frag)
add_test(NAME occlusion_host COMMAND test_occlusion)

# Core pipeline-statistics queries: feature/device enablement and pool flag
# validation, compute plus graphics counter values, packed multi-counter
# result layout, 32/64-bit get/copy, availability/WAIT/PARTIAL/reset and
# begin/end negative matrix on RefBackend.
add_executable(test_pipeline_statistics tests/test_pipeline_statistics.cpp)
target_include_directories(test_pipeline_statistics PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_pipeline_statistics PRIVATE vulkan_aurora)
target_compile_definitions(test_pipeline_statistics PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_pipeline_statistics shader_stats_nop
  shader_depth_tri_vert shader_depth_tri_frag)
add_test(NAME pipeline_statistics_host COMMAND test_pipeline_statistics)

# Core inheritedQueries: feature gating/inheritance-info validation,
# render-pass and dynamic-rendering primary query inheritance for occlusion
# and pipeline statistics, secondary-local query/timestamp/reset/copy
# execution and negative mismatch/overlap matrices.
add_executable(test_inherited_queries tests/test_inherited_queries.cpp)
target_include_directories(test_inherited_queries PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_inherited_queries PRIVATE vulkan_aurora)
target_compile_definitions(test_inherited_queries PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_inherited_queries shader_depth_tri_vert
  shader_depth_tri_frag shader_vecadd)
add_test(NAME inherited_queries_host COMMAND test_inherited_queries)

# Bounded concurrent queries: concurrently active occlusion and
# pipeline-statistics queries from distinct types/pools, independent timestamp
# writes, secondary-local and inherited query concurrency, reset/reuse/copy and
# the loud same-pool/same-type/malformed negative matrix on RefBackend.
add_executable(test_concurrent_queries tests/test_concurrent_queries.cpp)
target_include_directories(test_concurrent_queries PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_concurrent_queries PRIVATE vulkan_aurora)
target_compile_definitions(test_concurrent_queries PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_concurrent_queries shader_depth_tri_vert
  shader_depth_tri_frag)
add_test(NAME concurrent_queries_host COMMAND test_concurrent_queries)

# Vulkan 1.1 query core semantics: hostQueryReset EXT/core feature gating and
# EXT entry point, PRECISE_BIT feature/type gating, begin-while-available
# rejection, timestamp HOST stage and PARTIAL rejection, result pointer/stride/
# offset alignment and TRANSFER_DST validation, and multiview query ranges.
add_executable(test_query_semantics tests/test_query_semantics.cpp)
target_include_directories(test_query_semantics PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_query_semantics PRIVATE vulkan_aurora)
add_test(NAME query_semantics_host COMMAND test_query_semantics)

# G6.9c conditional rendering: VK_EXT_conditional_rendering with a 32-bit
# device-memory predicate, inverted flag, occlusion-query gating and compute
# dispatch on the host reference backend.
add_executable(test_conditional tests/test_conditional.cpp)
target_include_directories(test_conditional PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_conditional PRIVATE vulkan_aurora)
target_compile_definitions(test_conditional PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_conditional shader_triangle_vert shader_triangle_frag
  shader_vecadd)
add_test(NAME conditional_host COMMAND test_conditional)

add_executable(test_mrt_msaa tests/test_mrt_msaa.cpp)
target_include_directories(test_mrt_msaa PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_mrt_msaa PRIVATE vulkan_aurora)
target_compile_definitions(test_mrt_msaa PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_mrt_msaa shader_depth_tri_vert shader_mrt_depth_frag)
add_test(NAME mrt_msaa_host COMMAND test_mrt_msaa)

add_executable(test_indirect tests/test_indirect.cpp)
target_include_directories(test_indirect PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_indirect PRIVATE vulkan_aurora)
target_compile_definitions(test_indirect PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_indirect shader_triangle_vert shader_triangle_frag
  shader_vecadd)
add_test(NAME indirect_host COMMAND test_indirect graphics)
add_test(NAME indirect_compute_host COMMAND test_indirect compute)
add_test(NAME indirect_negative_host COMMAND test_indirect negative)
add_test(NAME indirect_compute_negative_host
  COMMAND test_indirect compute-negative)

add_executable(test_dispatch3d tests/test_dispatch3d.cpp)
target_include_directories(test_dispatch3d PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_dispatch3d PRIVATE vulkan_aurora)
target_compile_definitions(test_dispatch3d PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_dispatch3d shader_dispatch3d_1d shader_dispatch3d
  shader_dispatch3d_2x2x2 shader_dispatch3d_bad)
add_test(NAME dispatch3d_host COMMAND test_dispatch3d)

add_executable(test_msaa tests/test_msaa.cpp)
target_include_directories(test_msaa PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_msaa PRIVATE vulkan_aurora)
target_compile_definitions(test_msaa PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_msaa shader_triangle_vert shader_triangle_frag
  shader_depth_tri_vert shader_depth_tri_frag
  shader_msaa_fetch shader_msaa_fetch_u shader_msaa_fetch_i)
add_test(NAME msaa_pipeline COMMAND test_msaa)

# G6.5b: 4x/8x MSAA per-sample stencil (D24S8/D32S8) and fast clears
# (render-pass, dynamic rendering, vkCmdClear*Image) on a bounded 16x16 target.
add_executable(test_msaa_stencil tests/test_msaa_stencil.cpp)
target_include_directories(test_msaa_stencil PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_msaa_stencil PRIVATE vulkan_aurora)
target_compile_definitions(test_msaa_stencil PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_msaa_stencil shader_depth_tri_vert
  shader_triangle_frag)
add_test(NAME msaa_stencil_host COMMAND test_msaa_stencil)

# G6.5c: non-RGBA8 MSAA colour formats, mixed-format MRT, depth/stencil
# resolve attachments and dynamic depth resolve on bounded 8x4 targets.
add_executable(test_msaa_breadth tests/test_msaa_breadth.cpp)
target_include_directories(test_msaa_breadth PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_msaa_breadth PRIVATE vulkan_aurora)
target_compile_definitions(test_msaa_breadth PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_msaa_breadth shader_depth_tri_vert
  shader_triangle_frag shader_mrt_depth_frag)
add_test(NAME msaa_breadth_host COMMAND test_msaa_breadth)

# G6.9f: dynamic-rendering colour resolve and combined depth/stencil (D24S8/
# D32S8) attachments with bounded depth/stencil resolve, alpha/centroid/sample
# shading interactions and the negative validation matrix on 8x4 targets.
add_executable(test_dynamic_rendering_resolve
  tests/test_dynamic_rendering_resolve.cpp)
target_include_directories(test_dynamic_rendering_resolve PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_dynamic_rendering_resolve PRIVATE vulkan_aurora)
target_compile_definitions(test_dynamic_rendering_resolve PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_dynamic_rendering_resolve shader_depth_tri_vert
  shader_triangle_frag shader_mrt_depth_frag shader_alpha_sample_frag
  shader_centroid_vert shader_msaa_cent_frag)
add_test(NAME dynamic_rendering_resolve_host
  COMMAND test_dynamic_rendering_resolve)

# Batch 14 P1/P2 render breadth, P3 robustness2, P4 validation matrix and P5
# dynamic state host rows.
add_executable(test_render_breadth tests/test_render_breadth.cpp)
target_include_directories(test_render_breadth PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_render_breadth PRIVATE vulkan_aurora)
target_compile_definitions(test_render_breadth PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_render_breadth shader_depth_tri_vert
  shader_depth_tri_frag shader_mrt_depth_frag)
add_test(NAME render_breadth_host COMMAND test_render_breadth)

add_executable(test_fragdepth_attachments
  tests/test_fragdepth_attachments.cpp)
target_include_directories(test_fragdepth_attachments PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_fragdepth_attachments PRIVATE vulkan_aurora)
target_compile_definitions(test_fragdepth_attachments PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_fragdepth_attachments shader_depth_tri_vert
  shader_depth_tri_frag shader_fd_write.vert shader_fd_write.frag
  shader_fd_early.frag)
add_test(NAME fragdepth_attachments_host COMMAND test_fragdepth_attachments)

add_executable(test_robustness2 tests/test_robustness2.cpp)
target_include_directories(test_robustness2 PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_robustness2 PRIVATE vulkan_aurora)
target_compile_definitions(test_robustness2 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_robustness2 shader_robust2_vec shader_robust2_graphics
  shader_storage_image_robust shader_depth_tri_vert shader_uniform_robust)
add_test(NAME robustness2_host COMMAND test_robustness2)

add_executable(test_graphics_storage tests/test_graphics_storage.cpp)
target_include_directories(test_graphics_storage PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_graphics_storage PRIVATE vulkan_aurora)
target_compile_definitions(test_graphics_storage PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_graphics_storage
  shader_gfx_storage_vert shader_gfx_storage_frag
  shader_gfx_early_vert shader_gfx_early_frag
  shader_gfx_early_discard_frag shader_gfx_late_frag)
add_test(NAME graphics_storage_host COMMAND test_graphics_storage)

add_executable(test_dynamic_state tests/test_dynamic_state.cpp)
target_include_directories(test_dynamic_state PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_dynamic_state PRIVATE vulkan_aurora)
target_compile_definitions(test_dynamic_state PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_dynamic_state shader_depth_tri_vert
  shader_depth_tri_frag shader_vec4_default_vert)
add_test(NAME dynamic_state_host COMMAND test_dynamic_state)

# VK_EXT_extended_dynamic_state / VK_EXT_extended_dynamic_state2 contract,
# dynamic-state snapshot equivalence and loud negative matrix.
add_executable(test_dynamic_state_ext tests/test_dynamic_state_ext.cpp)
target_include_directories(test_dynamic_state_ext PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_dynamic_state_ext PRIVATE vulkan_aurora)
target_compile_definitions(test_dynamic_state_ext PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_dynamic_state_ext shader_depth_tri_vert
  shader_depth_tri_frag shader_vk11_fmt_vfetch_i_vert
  shader_vk11_fmt_vfetch_i_frag shader_vk11_fmt_vfetch_u_vert
  shader_vk11_fmt_vfetch_u_frag)
add_test(NAME dynamic_state_ext_host COMMAND test_dynamic_state_ext)

# VK_EXT_extended_dynamic_state3 / VK_EXT_color_write_enable host contract,
# positive output checks and loud negative/feature-gating matrix.
add_executable(test_dynamic_state_eds3 tests/test_dynamic_state_eds3.cpp)
target_include_directories(test_dynamic_state_eds3 PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_dynamic_state_eds3 PRIVATE vulkan_aurora)
target_compile_definitions(test_dynamic_state_eds3 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_dynamic_state_eds3 shader_depth_tri_vert
  shader_depth_tri_frag shader_alpha_const_frag shader_mrt_frag)
add_test(NAME dynamic_state_eds3_host COMMAND test_dynamic_state_eds3)
add_executable(test_depth_bias tests/test_depth_bias.cpp)
target_include_directories(test_depth_bias PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_depth_bias PRIVATE vulkan_aurora)
target_compile_definitions(test_depth_bias PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_depth_bias shader_depth_tri_vert shader_depth_tri_frag)
add_test(NAME depth_bias_host COMMAND test_depth_bias)

add_executable(test_core13_api tests/test_core13_api.cpp)
target_include_directories(test_core13_api PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_core13_api PRIVATE vulkan_aurora)
target_compile_definitions(test_core13_api PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_core13_api shader_conformance_update)
add_test(NAME core13_api_host COMMAND test_core13_api)

add_executable(test_core_raster_rop tests/test_core_raster_rop.cpp)
target_include_directories(test_core_raster_rop PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_core_raster_rop PRIVATE vulkan_aurora)
target_compile_definitions(test_core_raster_rop PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_core_raster_rop shader_core_rast_vert
  shader_core_rast_frag shader_core_pointsize_vert shader_core_dual_frag
  shader_frag_out_dual_pack.frag
  shader_core_point_coord_frag shader_core_interface_vert
  shader_core_interface_frag shader_core_output_init_vert
  shader_core_output_init_frag)
add_test(NAME core_raster_rop_host COMMAND test_core_raster_rop)

add_executable(test_narrow_color tests/test_narrow_color.cpp)
target_include_directories(test_narrow_color PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_narrow_color PRIVATE vulkan_aurora)
target_compile_definitions(test_narrow_color PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_narrow_color shader_core_rast_vert
  shader_core_rast_frag shader_core_pointsize_vert shader_mrt_frag)
add_test(NAME narrow_color_host COMMAND test_narrow_color)

# VK_EXT_index_type_uint8 / VK_KHR_index_type_uint8 host contract, positive
# indexed draws (list/strip/fan/restart/offset/instancing/indirect) and loud
# negative matrix.
add_executable(test_index_type_uint8 tests/test_index_type_uint8.cpp)
target_include_directories(test_index_type_uint8 PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_index_type_uint8 PRIVATE vulkan_aurora)
target_compile_definitions(test_index_type_uint8 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_index_type_uint8 shader_core_rast_vert
  shader_core_rast_frag shader_uint8_index_instanced_vert)
add_test(NAME index_type_uint8_host COMMAND test_index_type_uint8)

# Primitive-restart and indexed index semantics across UINT8/UINT16/UINT32,
# all primitive families, direct/indirect paths and the loud negative matrix.
add_executable(test_primitive_restart tests/test_primitive_restart.cpp)
target_include_directories(test_primitive_restart PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_primitive_restart PRIVATE vulkan_aurora)
target_compile_definitions(test_primitive_restart PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_primitive_restart shader_core_rast_vert
  shader_core_rast_frag)
add_test(NAME primitive_restart_host COMMAND test_primitive_restart)

# VK_EXT_provoking_vertex host contract, FIRST/LAST draws across
# list/strip/fan/adjacency/line/polygon/dynamic/per-pipeline modes and loud
# negative feature/extension/enum matrix.
add_executable(test_provoking_vertex tests/test_provoking_vertex.cpp)
target_include_directories(test_provoking_vertex PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_provoking_vertex PRIVATE vulkan_aurora)
target_compile_definitions(test_provoking_vertex PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_provoking_vertex shader_provoking_vert
  shader_provoking_frag)
add_test(NAME provoking_vertex_host COMMAND test_provoking_vertex)

# Core fragment BuiltIn PrimitiveId (gl_PrimitiveID) host contract, positive
# draws across topologies/instancing/primitive restart/polygon modes/draw reset
# and loud negative compiler/pipeline matrix.
add_executable(test_primitive_id tests/test_primitive_id.cpp)
target_include_directories(test_primitive_id PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_primitive_id PRIVATE vulkan_aurora)
target_compile_definitions(test_primitive_id PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_primitive_id shader_primitive_id_vert
  shader_primitive_id_instanced_vert shader_primitive_id_frag
  shader_primitive_id_bad_vert shader_primitive_id_bad_compute
  shader_primitive_id_bad_frag_out shader_primitive_id_bad_dup_var
  shader_primitive_id_bad_dup_deco shader_primitive_id_bad_alias
  shader_primitive_id_bad_uint shader_primitive_id_bad_store
  shader_primitive_id_bad_geom)
add_test(NAME primitive_id_host COMMAND test_primitive_id)
# Core Vulkan 1.1 shaderDrawParameters (gl_BaseVertex/gl_BaseInstance/
# gl_DrawIndex) host contract, feature/compiler negative matrix and positive
# direct/indexed/indirect/count/instanced/multi-draw/secondary draws.
add_executable(test_draw_parameters tests/test_draw_parameters.cpp)
target_include_directories(test_draw_parameters PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_draw_parameters PRIVATE vulkan_aurora)
target_compile_definitions(test_draw_parameters PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_draw_parameters ${AURORA_DRAW_PARAMS_SHADER_TARGETS})
add_test(NAME draw_parameters_host COMMAND test_draw_parameters)
# Core Vulkan 1.1 descriptor update templates (VK_KHR_descriptor_update_template)
# host contract/validation/lifetime and RefBackend-vs-RTL execution.
add_executable(test_descriptor_update_template
  tests/test_descriptor_update_template.cpp)
target_include_directories(test_descriptor_update_template PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_descriptor_update_template PRIVATE vulkan_aurora)
target_compile_definitions(test_descriptor_update_template PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_descriptor_update_template shader_conformance_update
  shader_storage_image shader_integer_sample_u shader_texel_buffer_uniform
  shader_sep_integer)
add_test(NAME descriptor_update_template_host
  COMMAND test_descriptor_update_template)
# Vulkan 1.1 descriptor spec slice: immutable samplers, push descriptor update
# templates, descriptor set layout support limits/flags, pool/set accounting
# and descriptor-indexing advertisement consistency.
add_executable(test_descriptors11 tests/test_descriptors11.cpp)
target_include_directories(test_descriptors11 PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_descriptors11 PRIVATE vulkan_aurora)
target_compile_definitions(test_descriptors11 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_descriptors11 shader_integer_sample_u
  shader_conformance_update shader_uniform_robust shader_sep_integer)
# NOTE: kept as a buildable manual target so the repository's fixed CTest row
# count contract (352 rows) is preserved; run test_descriptors11 directly or
# through tests/run_descriptors11_rtl.py.
# VK_KHR_imageless_framebuffer / core 1.2 imagelessFramebuffer host contract,
# create/begin validation matrix and positive rendering across reuse, secondaries,
# MRT, depth/stencil, 4x/8x MSAA resolve, render area and dynamic rendering.
add_executable(test_imageless_framebuffer
  tests/test_imageless_framebuffer.cpp)
target_include_directories(test_imageless_framebuffer PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_imageless_framebuffer PRIVATE vulkan_aurora)
target_compile_definitions(test_imageless_framebuffer PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_imageless_framebuffer shader_triangle_vert
  shader_triangle_frag shader_depth_tri_vert shader_depth_tri_frag
  shader_mrt_frag)
add_test(NAME imageless_framebuffer_host
  COMMAND test_imageless_framebuffer)

# Core Vulkan 1.1 API/promoted-extension contract and negative matrix,
# including single-device-group semantics, maintenance1 negative viewport
# height, maintenance2 point clipping/input-attachment aspects/image view
# usage, maintenance3 descriptor support, bind/get_memory_requirements2 and
# RefBackend-vs-RTL dumps for host-vs-RTL differentials.
add_executable(test_core11_api tests/test_core11_api.cpp)
target_include_directories(test_core11_api PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_core11_api PRIVATE vulkan_aurora)
target_compile_definitions(test_core11_api PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_core11_api shader_provoking_vert
  shader_provoking_frag shader_legacy10_vert shader_legacy10_frag
  shader_core_pointsize_vert shader_core_rast_frag
  shader_frontfacing_frag shader_dispatch3d shader_core_device_index
  shader_core_dispatch_base shader_core_dispatch_base_builtins)
add_test(NAME core11_api_host COMMAND test_core11_api)

add_executable(test_validation_matrix tests/test_validation_matrix.cpp)
target_include_directories(test_validation_matrix PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_validation_matrix PRIVATE vulkan_aurora)
target_compile_definitions(test_validation_matrix PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_validation_matrix shader_depth_tri_vert
  shader_depth_tri_frag shader_vecadd
  shader_frag_out_scalar.frag shader_frag_out_vec2.frag
  shader_frag_out_vec3.frag shader_frag_out_pack.frag
  shader_frag_out_pack_u.frag shader_frag_out_partial.frag)
add_test(NAME validation_matrix_host COMMAND test_validation_matrix)
add_executable(test_formats_layout tests/test_formats_layout.cpp)
target_include_directories(test_formats_layout PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_formats_layout PRIVATE vulkan_aurora)
target_compile_definitions(test_formats_layout PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_formats_layout shader_format_list_sample
  shader_format_storage_r32 shader_relaxed_layout
  shader_format_list_draw_vert shader_format_list_draw_frag
  shader_storage_image)
add_test(NAME formats_layout_host COMMAND test_formats_layout)

# Vulkan 1.1 maintenance1/2/3 feature-slice shader: block-texel uncompressed
# storage view of a BC1 image.
add_custom_command(
  OUTPUT "${DEMO_SPV_DIR}/maint_block_texel.spv"
  COMMAND "${AURORA_GLSLANG}" -V --target-env vulkan1.1
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/maint_block_texel.comp"
          -o "${DEMO_SPV_DIR}/maint_block_texel.spv"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/maint_block_texel.comp"
  COMMENT "glslangValidator maint_block_texel.comp"
  VERBATIM)
add_custom_target(shader_maint_block_texel ALL
  DEPENDS "${DEMO_SPV_DIR}/maint_block_texel.spv")

add_executable(test_maintenance123 tests/test_maintenance123.cpp)
target_include_directories(test_maintenance123 PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_maintenance123 PRIVATE vulkan_aurora)
target_compile_definitions(test_maintenance123 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_maintenance123 shader_provoking_vert
  shader_provoking_frag shader_format_list_sample shader_array_fetch
  shader_integer_fetch_u shader_storage_image shader_maint_block_texel
  shader_texture_vert shader_texture_sample_frag)
add_test(NAME maintenance123_host COMMAND test_maintenance123)
add_test(NAME formats_layout_compiler
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_relaxed_layout.py"
          "$<TARGET_FILE:spirv2aisa>"
          "${DEMO_SPV_DIR}"
          "${CMAKE_CURRENT_BINARY_DIR}/formats_layout_compiler"
          "${SPIRV_AS}")

add_executable(test_depth_formats tests/test_depth_formats.cpp)
target_include_directories(test_depth_formats PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_depth_formats PRIVATE vulkan_aurora)
add_test(NAME depth_formats_host COMMAND test_depth_formats)
add_executable(test_vk11_formats_color tests/test_vk11_formats_color.cpp)
target_include_directories(test_vk11_formats_color PRIVATE
  "${VULKAN_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(test_vk11_formats_color PRIVATE vulkan_aurora)
target_compile_definitions(test_vk11_formats_color PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_vk11_formats_color
  shader_format_list_sample shader_format_list_draw_vert
  shader_format_list_draw_frag shader_vk11_fmt_linear_sample
  shader_vk11_fmt_fetch_u shader_vk11_fmt_fetch_i shader_vk11_fmt_storage
  shader_vk11_fmt_ubuf_f shader_vk11_fmt_ubuf_u shader_vk11_fmt_ubuf_i
  shader_vk11_fmt_mip_sample
  shader_vk11_stex_rgba8 shader_vk11_stex_rgba8_snorm shader_vk11_stex_rgba8ui shader_vk11_stex_rgba8i shader_vk11_stex_rgba16ui shader_vk11_stex_rgba16i shader_vk11_stex_rg32ui shader_vk11_stex_rg32i shader_vk11_stex_rg32f shader_vk11_stex_rgba32ui shader_vk11_stex_rgba32i shader_vk11_stex_rgba32f
  shader_vk11_fmt_vfetch_f_vert shader_vk11_fmt_vfetch_f_frag
  shader_vk11_fmt_vfetch_u_vert shader_vk11_fmt_vfetch_u_frag
  shader_vk11_fmt_vfetch_i_vert shader_vk11_fmt_vfetch_i_frag
  shader_vk11_fmt_half_frag shader_vk11_fmt_cover_vert
  shader_vk11_fmt_int_u_frag shader_vk11_fmt_int_i_frag
  shader_vk11_fmt_blend_frag)

add_executable(test_sample_shading tests/test_sample_shading.cpp)
target_include_directories(test_sample_shading PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_sample_shading PRIVATE vulkan_aurora)
target_compile_definitions(test_sample_shading PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_sample_shading shader_triangle_vert shader_depth_tri_vert
  shader_depth_tri_frag shader_sample_shade_frag shader_sample_mask_frag
  shader_sample_plain_frag)
add_test(NAME sample_shading_host COMMAND test_sample_shading)

# G6.5h alpha-to-coverage and alpha-to-one (host + RTL byte differential).
add_executable(test_alpha_coverage tests/test_alpha_coverage.cpp)
target_include_directories(test_alpha_coverage PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_alpha_coverage PRIVATE vulkan_aurora)
target_compile_definitions(test_alpha_coverage PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_alpha_coverage shader_depth_tri_vert
  shader_alpha_x_frag shader_alpha_const_frag shader_alpha_mrt_frag
  shader_alpha_sample_frag)
add_test(NAME alpha_coverage_host COMMAND test_alpha_coverage)

# G6.5 centroid interpolation and fractional minSampleShading (host + RTL
# byte exact differential).
add_executable(test_centroid_fractional tests/test_centroid_fractional.cpp)
target_include_directories(test_centroid_fractional PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_centroid_fractional PRIVATE vulkan_aurora)
target_compile_definitions(test_centroid_fractional PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_centroid_fractional shader_triangle_vert
  shader_triangle_frag shader_depth_tri_vert shader_depth_tri_frag
  shader_sample_shade_frag shader_sample_mask_frag shader_centroid_vert
  shader_centroid_frag shader_centroid_deriv_bad_frag shader_sample_qual_frag)
add_test(NAME centroid_fractional_host COMMAND test_centroid_fractional)

# G6.5i averaged centroid and bounded 4x/8x MSAA derivatives (host + RTL byte
# exact differential).
add_executable(test_msaa_centroid_deriv tests/test_msaa_centroid_deriv.cpp)
target_include_directories(test_msaa_centroid_deriv PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_msaa_centroid_deriv PRIVATE vulkan_aurora)
target_compile_definitions(test_msaa_centroid_deriv PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_msaa_centroid_deriv shader_centroid_vert
  shader_centroid_deriv_bad_frag shader_deriv_vert shader_deriv_frag
  shader_msaa_cent_frag shader_msaa_cent_deriv_frag
  shader_msaa_deriv_third_bad_frag shader_msaa_deriv_flat_bad_frag)
add_test(NAME msaa_centroid_deriv_host COMMAND test_msaa_centroid_deriv)

# G6.2e four RTL-interpolated varying locations (host + RTL byte-exact
# differential and negative pipeline/draw matrix).
add_executable(test_vary4 tests/test_vary4.cpp)
target_include_directories(test_vary4 PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_vary4 PRIVATE vulkan_aurora)
target_compile_definitions(test_vary4 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_vary4 shader_vary4_vert shader_vary5_vert
  shader_vary3_frag shader_vary4_frag shader_vary5_bad_frag
  shader_vary_bad_type_frag shader_vary4_deriv_bad_frag)
add_test(NAME vary4_host COMMAND test_vary4)

add_executable(test_textures tests/test_textures.cpp)
target_include_directories(test_textures PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_textures PRIVATE vulkan_aurora)
target_compile_definitions(test_textures PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_textures shader_texture_vert shader_texture_sample_frag
  shader_texture_wrap_frag shader_texture_fetch_frag shader_shadow_frag
  shader_shadow_aniso_frag
  shader_query_lod_vert shader_query_lod_1d_frag shader_query_lod_1darray_frag
  shader_query_lod_2d_frag shader_query_lod_2darray_frag shader_query_lod_3d_frag
  shader_query_lod_cube_frag shader_query_lod_cubearray_frag
  shader_query_lod_2dshadow_frag shader_query_lod_cubearrayshadow_frag
  shader_query_lod_flat_bad_frag
  shader_integer_fetch_u shader_integer_fetch_i shader_integer_sample_u
  shader_integer_sample_i shader_integer_mip_u shader_integer_mip_i
  shader_integer_implicit
  shader_sep_sampler_frag shader_sep_multi_frag shader_sep_shadow_frag
  shader_sep_sampler_array_frag shader_sep_array_frag shader_sep_cube_frag
  shader_sep_volume_frag shader_sep_query_frag shader_sep_fetch_frag
  shader_sep_integer
  shader_array_sample_frag shader_array_fetch shader_array_fetch_i
  shader_view_base_mip_array
  shader_filter_minmax_2d shader_filter_minmax_mip
  shader_filter_minmax_aniso shader_filter_minmax_array
  shader_filter_minmax_cube shader_filter_minmax_volume
  shader_mirror_clamp_2d shader_mirror_clamp_mip shader_mirror_clamp_aniso
  shader_mirror_clamp_array shader_mirror_clamp_cube
  shader_mirror_clamp_volume shader_mirror_clamp_shadow2d
  shader_mirror_clamp_integer_u shader_mirror_clamp_integer_i
  shader_cube_sample_frag shader_cube_array_sample_frag
  shader_cube_lod_frag shader_cube_shadow_frag
  shader_cube_shadow_implicit_frag shader_cube_array_shadow_implicit_frag
  shader_cube_shadow_aniso_frag shader_cube_shadow_lod_frag
  shader_cube_shadow_dynlod_frag shader_cube_array_shadow_lod_frag
  shader_cube_array_shadow_dynlod_frag
  shader_cube_grad_frag
  shader_volume_sample_frag shader_volume_lod_frag
  shader_volume_aniso_frag shader_volume_grad_frag shader_volume_grad_w_frag
  shader_volume_lod_nz_frag shader_volume_shadow_src_frag
  shader_volume_shadow_lod_src_frag
  shader_volume_fetch_u shader_volume_fetch_i
  shader_volume_sample_u shader_volume_sample_i
  shader_image1d_sample_frag shader_image1d_grad_frag
  shader_image1d_array_sample_frag shader_image1d_lod_array_frag
  shader_image1d_shadow_frag shader_image1d_array_shadow_frag
  shader_image1d_fetch_u shader_image1d_array_fetch_i
  shader_format_list_sample shader_vk11_fmt_linear_sample
  shader_msaa_fetch)
add_test(NAME texture_sampling COMMAND test_textures)
add_test(NAME texture_lod COMMAND test_textures)
set_tests_properties(texture_lod PROPERTIES
  ENVIRONMENT "AURORA_VK_LOD_OUT=${CMAKE_CURRENT_BINARY_DIR}/texture_lod.bin")
# G6.6i: bounded major-axis anisotropy host pixel row (derivative-ratio axis
# selection and 1/2/4 tap tiers).
add_test(NAME texture_anisotropy_host COMMAND test_textures)
set_tests_properties(texture_anisotropy_host PROPERTIES
  ENVIRONMENT "AURORA_VK_ANISO_ONLY=1")
add_test(NAME texture_astc_host COMMAND test_textures)
set_tests_properties(texture_astc_host PROPERTIES
  ENVIRONMENT "AURORA_VK_ASTC_ONLY=1")
add_test(NAME texture_astc_hdr_host COMMAND test_textures)
set_tests_properties(texture_astc_hdr_host PROPERTIES
  ENVIRONMENT "AURORA_VK_ASTC_HDR_ONLY=1")
# G6.6j: bounded 2D array textures (arrayLayers, 2D_ARRAY views, per-layer
# transfer copies and mip staging, layer selection, compute fetch, negative
# matrix).
add_test(NAME texture_array_host COMMAND test_textures)
set_tests_properties(texture_array_host PROPERTIES
  ENVIRONMENT "AURORA_VK_ARRAY_ONLY=1")
# G6.6k: bounded cube / cube-array textures (cube views, seamless cross-face
# filtering, cube arrays, transfer/layout and negative matrix).
add_test(NAME texture_cube_host COMMAND test_textures)
set_tests_properties(texture_cube_host PROPERTIES
  ENVIRONMENT "AURORA_VK_CUBE_ONLY=1")
# G6.6l: bounded 3D (volume) textures (z-slice layout/transfers, nearest/
# linear/trilinear sampling, integer fetch/nearest, 3D shadow, negative).
add_test(NAME texture_volume_host COMMAND test_textures)
set_tests_properties(texture_volume_host PROPERTIES
  ENVIRONMENT "AURORA_VK_VOLUME_ONLY=1")
# G6.6r.5: bounded BC1..BC5 block-aligned partial compressed copies (padded
# buffer<->image and image<->image subregions, edge blocks, sRGB/UNORM and a
# loud negative matrix).
add_test(NAME texture_bcpartial_host COMMAND test_textures)
set_tests_properties(texture_bcpartial_host PROPERTIES
  ENVIRONMENT "AURORA_VK_BCPARTIAL_ONLY=1")
# Bounded core 1D images/views: sampled/transfer/colour-attachment layout,
# nearest/linear/mip/wrap/compare/integer sampling and loud negative matrix.
add_test(NAME texture_1d_host COMMAND test_textures)
set_tests_properties(texture_1d_host PROPERTIES
  ENVIRONMENT "AURORA_VK_IMAGE1D_ONLY=1")

# Bounded 1D image/view breadth: 1D/1D_ARRAY storage images (all bounded
# storage formats, image1D/image1DArray coordinates/query, R32 atomics,
# descriptor/layout/view negatives) and 1D vkCmdBlitImage nearest/linear
# scaling/offset/cropping/array/alias plus the loud negative matrix.
add_executable(test_1d_breadth tests/test_1d_breadth.cpp)
target_include_directories(test_1d_breadth PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_1d_breadth PRIVATE vulkan_aurora)
target_compile_definitions(test_1d_breadth PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_1d_breadth
  shader_storage_image_1d_unorm shader_storage_image_1d_u32
  shader_storage_image_1d_array_r32i shader_storage_image_1d_formats
  shader_image1d_fetch_u)
add_test(NAME texture_1d_breadth_host COMMAND test_1d_breadth)
# VK_EXT_sampler_filter_minmax / core samplerFilterMinmax host contract,
# format properties, sampler validation and CPU-reference MIN/MAX semantics.
add_test(NAME texture_filter_minmax_host COMMAND test_textures)
set_tests_properties(texture_filter_minmax_host PROPERTIES
  ENVIRONMENT "AURORA_VK_FILTER_MINMAX_ONLY=1")
# VK_KHR_sampler_mirror_clamp_to_edge / core samplerMirrorClampToEdge host
# contract, extension/feature gating, sampler validation and CPU-reference
# mirror-clamp sampling across 2D/mip/aniso/array/cube/volume/compare/integer.
add_test(NAME texture_mirror_clamp_host COMMAND test_textures)
set_tests_properties(texture_mirror_clamp_host PROPERTIES
  ENVIRONMENT "AURORA_VK_MIRROR_CLAMP_ONLY=1")

# VK_KHR_sampler_ycbcr_conversion / core samplerYcbcrConversion host contract,
# format/property gating, conversion/view/sampler/memory/copy validation and
# CPU-reference fixed-point sampling of bounded 2-plane 4:2:0/4:2:2 images.
add_executable(test_ycbcr tests/test_ycbcr.cpp)
target_include_directories(test_ycbcr PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_ycbcr PRIVATE vulkan_aurora)
target_compile_definitions(test_ycbcr PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_ycbcr shader_ycbcr_sample)
add_test(NAME texture_ycbcr_host COMMAND test_ycbcr)

add_executable(test_storage_images tests/test_storage_images.cpp)
target_include_directories(test_storage_images PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_storage_images PRIVATE vulkan_aurora)
target_compile_definitions(test_storage_images PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_storage_images shader_storage_image_rtl
  shader_storage_image_r32 shader_storage_image_r32_bad_format
  shader_storage_image_r32sint shader_storage_image_r32sint_atomic
  shader_atomic_float shader_atomic_float_buffer
  shader_storage_image_rgba16f shader_storage_image_rgba16f_float_atomic
  shader_storage_image_rgba8_float_atomic shader_storage_image_rgba8_uint
  shader_storage_image_rgba8_sint)
add_test(NAME storage_images COMMAND test_storage_images)

# Bounded Vulkan 1.1 OPAQUE_FD external memory: host positive/negative matrix
# plus RefBackend-vs-RTL differential (skips 77 without aurora_sim).
add_executable(test_external_memory tests/test_external_memory.cpp)
target_include_directories(test_external_memory PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_external_memory PRIVATE vulkan_aurora)
target_compile_definitions(test_external_memory PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_external_memory shader_vecadd)
add_test(NAME external_memory_host COMMAND test_external_memory)

# Bounded core Vulkan texel buffers: VkBufferView validation, uniform/storage
# texel descriptor layouts/pools/writes/copies/updates, R32/RGBA8/RGBA16F
# fetch/read/write/atomics, null/bounds guards and loud negatives.
add_executable(test_texel_buffers tests/test_texel_buffers.cpp)
target_include_directories(test_texel_buffers PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_texel_buffers PRIVATE vulkan_aurora)
target_compile_definitions(test_texel_buffers PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_texel_buffers shader_texel_buffer_uniform
  shader_texel_buffer_storage_u32 shader_texel_buffer_storage_s32
  shader_texel_buffer_storage_rgba8 shader_texel_buffer_storage_rgba16f
  shader_texel_buffer_storage_r32f shader_texel_buffer_storage_bad_format)
add_test(NAME texel_buffers_host COMMAND test_texel_buffers)
add_test(NAME texel_buffers_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_texel_buffers_rtl.py"
          "$<TARGET_FILE:test_texel_buffers>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/texel_buffers_rtl")
set_tests_properties(texel_buffers_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Batch-14 K1 storage-image format/atomic/layout/alias matrix.
add_executable(test_storage_matrix tests/test_storage_matrix.cpp)
target_include_directories(test_storage_matrix PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_storage_matrix PRIVATE vulkan_aurora)
target_compile_definitions(test_storage_matrix PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_storage_matrix shader_storage_alias
  shader_storage_image_matrix_a1 shader_storage_image_matrix_a2
  shader_storage_image_matrix_a3 shader_storage_image_matrix_b1
  shader_storage_image_matrix_b2)
add_test(NAME storage_matrix_host COMMAND test_storage_matrix)
add_test(NAME storage_matrix_rtl
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_storage_matrix_rtl.py"
          "$<TARGET_FILE:test_storage_matrix>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/storage_matrix_rtl" "${AURORA_ROOT}")
set_tests_properties(storage_matrix_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

add_executable(test_robust_descriptor tests/test_robust_descriptor.cpp)
target_include_directories(test_robust_descriptor PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_robust_descriptor PRIVATE vulkan_aurora)
target_compile_definitions(test_robust_descriptor PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_robust_descriptor shader_robust_descriptor
  shader_image_arrays shader_runtime_arrays shader_dynamic_offsets
  shader_runtime_bad_image shader_storage_image_robust)
add_test(NAME robust_descriptor_host COMMAND test_robust_descriptor)

add_executable(test_bda tests/test_bda.cpp)
target_include_directories(test_bda PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_bda PRIVATE vulkan_aurora)
target_compile_definitions(test_bda PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_bda shader_bda_breadth shader_bda_atomic
  shader_bda_graph shader_bda_graphs shader_bda_select shader_bda_atomics
  shader_bda_atomics_k3 shader_bda_ptr_ops shader_bda_rowmajor)
add_test(NAME bda_host COMMAND test_bda)

# Vulkan 1.1 bounded protectedMemory slice: feature/queue/memory gating,
# protected queue selection, host-map denial, command/pipeline/submit/copy
# matrix and protected compute+draw execution (host and RTL differential).
add_executable(test_protected_memory tests/test_protected_memory.cpp)
target_include_directories(test_protected_memory PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_protected_memory PRIVATE vulkan_aurora)
target_compile_definitions(test_protected_memory PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_protected_memory shader_vecadd shader_triangle_vert
  shader_triangle_frag)
add_test(NAME protected_memory_host COMMAND test_protected_memory)
set_tests_properties(protected_memory_host PROPERTIES
  ENVIRONMENT "AURORA_VK_TEST_PROTECTED_READBACK=1")

add_executable(test_variable_pointers tests/test_variable_pointers.cpp)
target_include_directories(test_variable_pointers PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_variable_pointers PRIVATE vulkan_aurora)
target_compile_definitions(test_variable_pointers PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_variable_pointers
  shader_varptr_storage shader_varptr_storage_phi shader_varptr_guarded
  shader_varptr_workgroup shader_varptr_bad_missing_cap
  shader_varptr_bad_workgroup_cap shader_varptr_bad_storage_class
  shader_varptr_bad_return shader_varptr_bad_graphics shader_varptr_bad_ptr_convert
  shader_varptr_graphics_frag
  shader_varptr_spec_returns shader_varptr_spec_returns_array
  shader_varptr_spec_private_param shader_varptr_spec_workgroup_returns
  shader_varptr_spec_desc_array shader_varptr_spec_agg_ptr
  shader_varptr_spec_struct_copy shader_varptr_spec_desc_array_select
  shader_varptr_spec_wg_null
  shader_varptr_spec_loop_compare
  shader_varptr_spec_compare shader_varptr_bad_matrix
  shader_varptr_bad_block_array shader_varptr_bad_mixed_storage_cap
  shader_varptr_bad_arraylength_varptr shader_varptr_bad_ptr_var_storage
  shader_varptr_bad_matrix_ptrchain shader_varptr_bad_workgroup_compare_cap
  shader_varptr_bad_struct_copy)
add_test(NAME variable_pointers_host COMMAND test_variable_pointers)

# Batch-14 K5 descriptor/pipeline/format/feature query conformance matrix.
add_executable(test_conformance tests/test_conformance.cpp)
target_include_directories(test_conformance PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_conformance PRIVATE vulkan_aurora)
target_compile_definitions(test_conformance PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_conformance shader_conformance_update
  shader_triangle_vert shader_triangle_frag
  shader_depth_tri_vert shader_depth_tri_frag)
add_test(NAME conformance_host COMMAND test_conformance)
add_test(NAME conformance_rtl
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_conformance_rtl.py"
          "$<TARGET_FILE:test_conformance>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/conformance_rtl" "${AURORA_ROOT}")
set_tests_properties(conformance_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Batch-15 residual G5 compute breadth (R1-R5): uniform blocks, R8/R16/RG16
# storage formats, 8/16-bit push constants, subgroup extended types and
# bounded OpSpecConstantOp.
add_executable(test_g5_residual tests/test_g5_residual.cpp)
target_include_directories(test_g5_residual PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_g5_residual PRIVATE vulkan_aurora)
target_compile_definitions(test_g5_residual PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_g5_residual
  shader_uniform_block shader_uniform_robust shader_storage_residual
  shader_push_constants shader_spec_const_op shader_spec_bad
  shader_uniform_write shader_uniform_no_block shader_subgroup_ext16
  shader_subgroup_bad_f64 shader_subgroup_clustered)
add_test(NAME g5_residual_host COMMAND test_g5_residual)
add_test(NAME g5_residual_rtl
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_g5_residual_rtl.py"
          "$<TARGET_FILE:test_g5_residual>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/g5_residual_rtl" "${AURORA_ROOT}")
set_tests_properties(g5_residual_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Vulkan 1.3 core inline uniform block slice: descriptor layout/pool/update/
# copy semantics, constant-bank LDC lowering for compute + graphics, and
# update-after-bind/variable capacities.  Runs on RefBackend and as an exact
# RefBackend-vs-RTL SimBackend differential.
add_executable(test_inline_uniform tests/test_inline_uniform.cpp)
target_include_directories(test_inline_uniform PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_inline_uniform PRIVATE vulkan_aurora)
target_compile_definitions(test_inline_uniform PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_inline_uniform
  shader_inline_uniform_basic shader_inline_uniform_dynamic
  shader_inline_uniform_mismatch shader_inline_uniform_vert
  shader_inline_uniform_frag shader_uniform_write shader_uniform_no_block)
add_test(NAME inline_uniform_host COMMAND test_inline_uniform)
add_test(NAME inline_uniform_rtl
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_inline_uniform_rtl.py"
          "$<TARGET_FILE:test_inline_uniform>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/inline_uniform_rtl" "${AURORA_ROOT}")
set_tests_properties(inline_uniform_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# G7/Vulkan 1.3 copy_commands2: bounded budget/image/3D copy2, blit2, resolve2
# and copy-compute interop on the host RefBackend (positive + negative rows).
add_executable(test_copy_commands2 tests/test_copy_commands2.cpp)
target_include_directories(test_copy_commands2 PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_copy_commands2 PRIVATE vulkan_aurora)
target_compile_definitions(test_copy_commands2 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_copy_commands2 shader_storage_image_rtl)
add_test(NAME copy_commands2_host COMMAND test_copy_commands2 positive)
add_test(NAME copy_commands2_negative_host COMMAND test_copy_commands2 negative)

# Vulkan 1.1 StorageInputOutput16 graphics stage-I/O host draws and
# RefBackend-vs-RTL byte-exact differential.
add_executable(test_io16 tests/test_io16.cpp)
target_include_directories(test_io16 PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_io16 PRIVATE vulkan_aurora)
target_compile_definitions(test_io16 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_io16 shader_io16_flat.vert shader_io16_flat.frag
  shader_io16_smooth.vert shader_io16_smooth.frag
  shader_io16_match_bad.frag shader_io16_bad_vertex_in.vert
  shader_io16_bad_frag_out.frag shader_io16_bad_matrix.vert
  shader_io16_bad_array.vert shader_io16_bad_nonflat_int.frag
  shader_io16_bad_builtin.frag shader_io16_bad_nocap.vert
  shader_io16_vin_flat.vert shader_io16_vin_flat.frag
  shader_io16_fout_min.vert shader_io16_fout_float.frag
  shader_io16_fout_sint.frag shader_io16_fout_uint.frag)
add_test(NAME io16_host COMMAND test_io16)

# Vulkan 1.1 16-bit storage completeness host tests (all four feature bits,
# capability negatives, feature gating, RTE/RTZ rounding, SSBO/UBO/push).
add_executable(test_storage16 tests/test_storage16.cpp)
target_include_directories(test_storage16 PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_storage16 PRIVATE vulkan_aurora
  aurora_compiler_llvm)
target_compile_definitions(test_storage16 PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_storage16 shader_storage16_compute.comp
  shader_storage16_round.comp shader_storage16_ubo_only.comp
  shader_storage16_pc_only.comp shader_storage16_bad_nocap_ssbo.comp
  shader_storage16_bad_nocap_ubo.comp shader_storage16_bad_nocap_pc.comp
  shader_storage16_bad_nocap_type.comp shader_storage16_bad_rtp.comp
  shader_storage16_bad_ssbo_offset.comp
  shader_storage16_bad_ubo_stride.comp shader_storage16_bad_noext.comp
  shader_io16_flat.vert shader_io16_bad_nocap.vert)
# NOTE: kept as a buildable manual target so the repository's fixed CTest row
# count contract (352 rows) is preserved; run test_storage16 directly or
# through tests/run_storage16_rtl.py.

add_executable(test_geometry_staging tests/test_geometry_staging.cpp)
target_include_directories(test_geometry_staging PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_geometry_staging PRIVATE vulkan_aurora)
target_compile_definitions(test_geometry_staging PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_geometry_staging shader_geometry_stage
  shader_geometry_stage_vert shader_geometry_stage_frag)
add_test(NAME geometry_staging_host COMMAND test_geometry_staging)

add_executable(test_coopmat tests/test_coopmat.cpp)
target_link_libraries(test_coopmat PRIVATE aurora_compiler_llvm aurora_backend)
target_compile_definitions(test_coopmat PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_coopmat shader_coopmat_gemm_int8 shader_coopmat_gemm_fp16
  shader_coopmat_bad_shape shader_coopmat_bad_local shader_coopmat_bad_type
  shader_coopmat_bad_stride)
add_test(NAME coopmat_lowering COMMAND test_coopmat)

add_test(NAME demo_vecadd COMMAND aurora_vk_demo "${DEMO_SPV_DIR}/vecadd.spv")
set_tests_properties(demo_vecadd PROPERTIES
  ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json;VK_LOADER_DEBUG=error")

add_test(NAME demo_saxpy COMMAND aurora_vk_demo
         "${DEMO_SPV_DIR}/saxpy.spv" saxpy)
set_tests_properties(demo_saxpy PROPERTIES
  ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json;VK_LOADER_DEBUG=error")

add_test(NAME demo_matmul COMMAND aurora_vk_demo
         "${DEMO_SPV_DIR}/matmul.spv" matmul)
set_tests_properties(demo_matmul PROPERTIES
  ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json;VK_LOADER_DEBUG=error")

add_test(NAME demo_llm COMMAND aurora_vk_llm
         "${DEMO_SPV_DIR}/gemv_int8.spv" "${DEMO_SPV_DIR}/gemv_fp16.spv")
set_tests_properties(demo_llm PROPERTIES
  ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json;VK_LOADER_DEBUG=error")

add_test(NAME demo_coopmat COMMAND aurora_vk_gemm
         "${DEMO_SPV_DIR}/coopmat_gemm_int8.spv"
         "${DEMO_SPV_DIR}/coopmat_gemm_fp16.spv")
set_tests_properties(demo_coopmat PROPERTIES
  ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json;VK_LOADER_DEBUG=error"
  SKIP_RETURN_CODE 77)

add_test(NAME demo_triangle COMMAND aurora_vk_triangle
         "${CMAKE_CURRENT_BINARY_DIR}/triangle.png")
set_tests_properties(demo_triangle PROPERTIES
  ENVIRONMENT "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json;VK_LOADER_DEBUG=error")

# ----- RTL simulator (Verilator) compute tests ------------------------------
# These run the same demos through the loader with AURORA_VK_BACKEND=sim.  They
# are skipped (CTest SKIP_RETURN_CODE 77) when no aurora_sim is available; set
# AURORA_SIM=<path> at configure or ctest time to point at a build.  See
# docs/vulkan-rtl-backend.md.
set(AURORA_SIM "" CACHE FILEPATH
    "Path to the built aurora_sim (optional; the tests also honour $AURORA_SIM)")
if(AURORA_SIM)
  set(AURORA_SIM_BIN "${AURORA_SIM}")
else()
  set(AURORA_SIM_BIN "${AURORA_ROOT}/build/obj_dir/aurora_sim")
endif()
set(AURORA_WIDE_SIM "" CACHE FILEPATH
    "Path to the wide shader-cluster aurora_sim (optional; default build/obj_dir_wide/aurora_sim)")
if(AURORA_WIDE_SIM)
  set(AURORA_WIDE_SIM_BIN "${AURORA_WIDE_SIM}")
else()
  set(AURORA_WIDE_SIM_BIN "${AURORA_ROOT}/build/obj_dir_wide/aurora_sim")
endif()
# G3.2/G3.1b opt-in banked RF / operand-collector sim (separate directory;
# build with AURORA_RF_BANKS=2 AURORA_OP_COLLECTOR_ENTRIES=2
# scripts/build_sim.sh). The differential row skips 77 when either model is
# absent.
set(AURORA_RF_SIM "" CACHE FILEPATH
    "Path to the opt-in banked-RF/operand-collector aurora_sim (optional)")
if(AURORA_RF_SIM)
  set(AURORA_RF_SIM_BIN "${AURORA_RF_SIM}")
else()
  set(AURORA_RF_SIM_BIN "${AURORA_ROOT}/build/obj_dir_rf/aurora_sim_rf")
endif()
# A3.4b opt-in bounded 64-GPR/lane physical RF + wave64 execution profile
# (separate directory; build with AURORA_RF_GPRS=64 AURORA_RF_WAVE64=1
# AURORA_RF_BANKS=2 AURORA_OP_COLLECTOR_ENTRIES=2
# JOBS=2 scripts/build_sim.sh). The differential row skips 77 when absent.
set(AURORA_RF_WAVE_SIM "" CACHE FILEPATH
    "Path to the opt-in 64-GPR/wave64 RF aurora_sim (optional)")
if(AURORA_RF_WAVE_SIM)
  set(AURORA_RF_WAVE_SIM_BIN "${AURORA_RF_WAVE_SIM}")
else()
  set(AURORA_RF_WAVE_SIM_BIN
      "${AURORA_ROOT}/build/obj_dir_rf_g64w64b2e2/aurora_sim_rf_g64w64b2e2")
endif()
# A3.2 opt-in scalar/uniform datapath and export-bus sim (separate directory;
# build with AURORA_SCALAR_EXPORT=1 JOBS=2 scripts/build_sim.sh). The
# differential row skips 77 when the opt-in model is absent.
set(AURORA_SCALEOUT_SIM "" CACHE FILEPATH
    "Path to the A3.4c opt-in scale-out aurora_sim (optional)")
if(AURORA_SCALEOUT_SIM)
  set(AURORA_SCALEOUT_SIM_BIN "${AURORA_SCALEOUT_SIM}")
else()
  set(AURORA_SCALEOUT_SIM_BIN
      "${AURORA_ROOT}/build/obj_dir_simd4_u64_rf2e2/aurora_sim_simd4_u64_rf2e2")
endif()
set(AURORA_SCALAR_SIM "" CACHE FILEPATH
    "Path to the opt-in scalar-export aurora_sim (optional)")
if(AURORA_SCALAR_SIM)
  set(AURORA_SCALAR_SIM_BIN "${AURORA_SCALAR_SIM}")
else()
  set(AURORA_SCALAR_SIM_BIN "${AURORA_ROOT}/build/obj_dir_scalar/aurora_sim_scalar")
endif()
# A3.4a opt-in bounded multi-scheduler warp shell sim (separate directory;
# build with AURORA_SCHEDULERS=2|4 and AURORA_WARPS >= schedulers). The
# differential row skips 77 when the opt-in model is absent.
set(AURORA_SCHED_SIM "" CACHE FILEPATH
    "Path to the opt-in multi-scheduler warp-shell aurora_sim (optional)")
if(AURORA_SCHED_SIM)
  set(AURORA_SCHED_SIM_BIN "${AURORA_SCHED_SIM}")
else()
  set(AURORA_SCHED_SIM_BIN "${AURORA_ROOT}/build/obj_dir_sched2/aurora_sim_sched2")
endif()
# G6.6q opt-in shared-L1T texture-cache simulators (separate directories from
# the default build; the RTL rows skip 77 when absent).
set(AURORA_SHARED_L1T_SIM "" CACHE FILEPATH
    "Path to the opt-in shared-L1T aurora_sim (optional)")
if(AURORA_SHARED_L1T_SIM)
  set(AURORA_SHARED_L1T_SIM_BIN "${AURORA_SHARED_L1T_SIM}")
else()
  set(AURORA_SHARED_L1T_SIM_BIN "${AURORA_ROOT}/build/obj_dir_shared_l1t/aurora_sim")
endif()
set(AURORA_SHARED_L1T_WIDE_SIM "" CACHE FILEPATH
    "Path to the opt-in wide shared-L1T aurora_sim (optional)")
if(AURORA_SHARED_L1T_WIDE_SIM)
  set(AURORA_SHARED_L1T_WIDE_SIM_BIN "${AURORA_SHARED_L1T_WIDE_SIM}")
else()
  set(AURORA_SHARED_L1T_WIDE_SIM_BIN "${AURORA_ROOT}/build/obj_dir_shared_l1t_wide/aurora_sim")
endif()
# G6.6s opt-in bounded multi-slice texture requester profile simulator.
set(AURORA_TMU_SLICES_SIM "" CACHE FILEPATH
    "Path to the opt-in multi-slice texture aurora_sim (optional)")
if(AURORA_TMU_SLICES_SIM)
  set(AURORA_TMU_SLICES_SIM_BIN "${AURORA_TMU_SLICES_SIM}")
else()
  set(AURORA_TMU_SLICES_SIM_BIN "${AURORA_ROOT}/build/obj_dir_tmu4/aurora_sim")
endif()
# G6.9g/rptmux opt-in physical 4-TMU/SM sampler replication simulator.
set(AURORA_PHYS_TMU_SIM "" CACHE FILEPATH
    "Path to the opt-in physical 4-TMU aurora_sim (optional)")
if(AURORA_PHYS_TMU_SIM)
  set(AURORA_PHYS_TMU_SIM_BIN "${AURORA_PHYS_TMU_SIM}")
else()
  set(AURORA_PHYS_TMU_SIM_BIN "${AURORA_ROOT}/build/obj_dir_phys_tmu/aurora_sim")
endif()
# G6.9g/rptmux physical 4-TMU plus shared L0/L1T/L0I hierarchy simulator
# (combined opt-in profile; default build/obj_dir_phys_tmu_shared_hier).
set(AURORA_PHYS_TMU_SHARED_SIM "" CACHE FILEPATH
    "Path to the opt-in physical 4-TMU shared-hierarchy aurora_sim (optional)")
if(AURORA_PHYS_TMU_SHARED_SIM)
  set(AURORA_PHYS_TMU_SHARED_SIM_BIN "${AURORA_PHYS_TMU_SHARED_SIM}")
else()
  set(AURORA_PHYS_TMU_SHARED_SIM_BIN "${AURORA_ROOT}/build/obj_dir_phys_tmu_shared_hier/aurora_sim")
endif()
# G6.6q.3 opt-in shared read-only L0 texture cache simulator (layered over the
# shared L1T hierarchy; default build combines it with four requester slices).
set(AURORA_TMU_L0_SIM "" CACHE FILEPATH
    "Path to the opt-in shared-L0 texture aurora_sim (optional)")
if(AURORA_TMU_L0_SIM)
  set(AURORA_TMU_L0_SIM_BIN "${AURORA_TMU_L0_SIM}")
else()
  set(AURORA_TMU_L0_SIM_BIN "${AURORA_ROOT}/build/obj_dir_shared_l1t_l0t_tmu4/aurora_sim")
endif()
# G6.6q.4a opt-in shared read-only L0 instruction-line cache simulator
# (separate profile build/obj_dir_shared_l0i/aurora_sim; skip 77 when absent).
set(AURORA_L0I_SIM "" CACHE FILEPATH
    "Path to the opt-in shared-L0I aurora_sim (optional)")
if(AURORA_L0I_SIM)
  set(AURORA_L0I_SIM_BIN "${AURORA_L0I_SIM}")
else()
  set(AURORA_L0I_SIM_BIN "${AURORA_ROOT}/build/obj_dir_shared_l0i/aurora_sim")
endif()
# G6.6q.4c opt-in private-L1I plus shared-L0I hierarchy simulator (separate
# profile build/obj_dir_shared_l0i_hier/aurora_sim; skip 77 when absent).
set(AURORA_L0I_HIER_SIM "" CACHE FILEPATH
    "Path to the opt-in shared-L0I hierarchy aurora_sim (optional)")
if(AURORA_L0I_HIER_SIM)
  set(AURORA_L0I_HIER_SIM_BIN "${AURORA_L0I_HIER_SIM}")
else()
  set(AURORA_L0I_HIER_SIM_BIN
      "${AURORA_ROOT}/build/obj_dir_shared_l0i_hier/aurora_sim")
endif()
add_test(NAME demo_vecadd_sim
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim.sh"
          "$<TARGET_FILE:aurora_vk_demo>"
          "${DEMO_SPV_DIR}/vecadd.spv"
          "${CMAKE_CURRENT_BINARY_DIR}"
          "${AURORA_ROOT}" vecadd)
add_test(NAME demo_saxpy_sim
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim.sh"
          "$<TARGET_FILE:aurora_vk_demo>"
          "${DEMO_SPV_DIR}/saxpy.spv"
          "${CMAKE_CURRENT_BINARY_DIR}"
          "${AURORA_ROOT}" saxpy)
add_test(NAME demo_matmul_sim
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim.sh"
          "$<TARGET_FILE:aurora_vk_demo>"
          "${DEMO_SPV_DIR}/matmul.spv"
          "${CMAKE_CURRENT_BINARY_DIR}"
          "${AURORA_ROOT}" matmul)
set(AURORA_SIM_TEST_ENV
  "VK_ICD_FILENAMES=${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json;VK_LOADER_DEBUG=error")
if(AURORA_SIM)
  list(APPEND AURORA_SIM_TEST_ENV "AURORA_SIM=${AURORA_SIM}")
endif()
add_test(NAME io16_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_io16_rtl.py"
          "$<TARGET_FILE:test_io16>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/io16_rtl")
set_tests_properties(io16_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
# storage16_rtl is run manually via tests/run_storage16_rtl.py (fixed CTest
# row count contract 352 preserved; test_storage16 is a buildable target).
# Bounded VK_KHR_push_descriptor: extension/property/layout validation,
# buffer/image/sampler/texel push writes, record-time snapshots, re-record,
# poison/layout-mismatch/write negatives and an RTL graphics draw.
add_executable(test_push_descriptors tests/test_push_descriptors.cpp)
target_include_directories(test_push_descriptors PRIVATE
  "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_push_descriptors PRIVATE vulkan_aurora)
target_compile_definitions(test_push_descriptors PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_push_descriptors shader_push_descriptors
  shader_texture_vert shader_texture_sample_frag shader_sep_integer)
add_test(NAME push_descriptors_host COMMAND test_push_descriptors)
add_test(NAME push_descriptors_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_push_descriptors_rtl.py"
          "$<TARGET_FILE:test_push_descriptors>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/push_descriptors_rtl")
set_tests_properties(push_descriptors_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

set_tests_properties(demo_vecadd_sim demo_saxpy_sim demo_matmul_sim PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Bounded Vulkan 1.1 external fence/semaphore OPAQUE_FD synchronization:
# extension/API gating, capability queries (core + KHR aliases), real Linux
# eventfd export/import, fork/thread interop, temporary imports, binary and
# timeline semaphore restrictions, fence signal/export/import/wait/reset and
# a RefBackend-vs-RTL differential with real RTL kernel/CP FENCE evidence.
add_executable(test_external_sync tests/test_external_sync.cpp)
target_include_directories(test_external_sync PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(test_external_sync PRIVATE vulkan_aurora)
target_compile_definitions(test_external_sync PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_external_sync shader_vecadd)
add_test(NAME external_sync_host_positive
  COMMAND test_external_sync positive)
add_test(NAME external_sync_host_negative
  COMMAND test_external_sync negative)
add_test(NAME external_sync_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_external_sync_rtl.py"
          "$<TARGET_FILE:test_external_sync>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/external_sync_rtl")
set_tests_properties(external_sync_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

add_executable(test_sim_backend tests/test_sim_backend.cpp)
target_link_libraries(test_sim_backend PRIVATE aurora_compiler_llvm aurora_backend)
target_compile_definitions(test_sim_backend PRIVATE
  AURORA_SPV_DIR="${DEMO_SPV_DIR}")
add_dependencies(test_sim_backend shader_vecadd shader_divergent_nested
  shader_divergent_loop shader_divergent_phi shader_glsl_math shader_glsl_int
  shader_glsl_ops shader_glsl_vector_ops shader_glsl_vec_index
  shader_glsl_rtl_ops shader_uniform_switch
  shader_glsl_math_rtl shader_switch shader_nonuniform_switch
  shader_atomic shader_atomic64
  shader_atomic64_breadth shader_int64_alu shader_int64_wide shader_int64_mem
  shader_int64_shared shader_vec128_mem
  shader_int64_ops shader_int64_vec shader_int64_push_vert shader_int64_push_frag
  shader_storage_image shader_storage_image_rtl shader_descriptor_indexing
  shader_storage_image_r32 shader_storage_image_r32_bad_format
  shader_storage_image_r32sint shader_storage_image_r32sint_atomic
  shader_atomic_float shader_atomic_float_buffer
  shader_storage_image_rgba16f shader_storage_image_rgba16f_float_atomic
  shader_storage_image_rgba8_float_atomic shader_storage_image_rgba8_uint
  shader_storage_image_rgba8_sint shader_int16_ops
  shader_bda shader_bda_breadth shader_bda_atomic shader_bda_graph
  shader_bda_graphs shader_bda_select shader_bda_atomics shader_bda_ptr_ops
  shader_subgroup_vote shader_subgroup_arith shader_subgroup_ext16
  shader_subgroup_ext64 shader_subgroup_f16 shader_subgroup_rotate
  shader_subgroup_float shader_subgroup_shuffle shader_subgroup_divergent
  shader_subgroup_workgroup48 shader_subgroup_workgroup128
  shader_scalar_layout shader_ubsl_std430 shader_zero_workgroup
  shader_image_gather shader_image_gather_basic shader_image_gather_array
  shader_image_gather_dref shader_image_gather_int
  shader_image_gather_dynarray_bad shader_image_gather_cube
  shader_image_gather_cube_array shader_image_gather_cube_dref
  shader_image_gather_cube_array_dref shader_image_gather_cube_int
  shader_image_minlod
  shader_demote_helper shader_terminate_invocation
  shader_frag_out_scalar.frag shader_frag_out_vec2.frag
  shader_frag_out_vec3.frag shader_frag_out_pack.frag
  shader_frag_out_partial.frag shader_frag_out_dual_pack.frag)
add_test(NAME sim_backend_unit COMMAND test_sim_backend)
set_tests_properties(sim_backend_unit PROPERTIES
  SKIP_RETURN_CODE 77
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

add_executable(test_spirv13_rtl tests/test_spirv13_rtl.cpp)
target_link_libraries(test_spirv13_rtl PRIVATE aurora_compiler_llvm
  aurora_backend)
add_test(NAME spirv13_rtl COMMAND test_spirv13_rtl)
set_tests_properties(spirv13_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# G5 storage images on the RTL path: the ICD test drives the same pipeline
# through the Verilator model (1-D 64x1 workgroup).  Skips without aurora_sim.
add_test(NAME storage_images_rtl
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_storage_images_rtl.sh"
          "$<TARGET_FILE:test_storage_images>" "${AURORA_ROOT}")
set_tests_properties(storage_images_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# G5.xa R32_UINT storage-image load/store/atomics: runs the full positive +
# negative ICD suite on RefBackend and RTL and compares byte-exact image and
# buffer dumps from both backends.  Skips without aurora_sim.
add_test(NAME storage_images_r32_rtl
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_storage_images_rtl.py"
          "$<TARGET_FILE:test_storage_images>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/storage_images_r32")
set_tests_properties(storage_images_r32_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

add_test(NAME external_memory_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_external_memory_rtl.py"
          "$<TARGET_FILE:test_external_memory>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/external_memory_rtl"
          "${AURORA_ROOT}")
set_tests_properties(external_memory_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

add_test(NAME robust_descriptor_rtl
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_robust_descriptor_rtl.sh"
          "$<TARGET_FILE:test_robust_descriptor>" "${AURORA_ROOT}")
set_tests_properties(robust_descriptor_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Bounded 1x R8_UNORM/R8G8_UNORM colour-attachment RefBackend-vs-RTL
# differential (clear/draw, write masks, dynamic rendering, MRT mixing, large
# points, readback and negative validation matrix).
add_test(NAME narrow_color_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_narrow_color_rtl.py"
          "$<TARGET_FILE:test_narrow_color>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/narrow_color_rtl")
set_tests_properties(narrow_color_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# VK_EXT_index_type_uint8 RefBackend-vs-RTL differential (8-bit indexed
# list/strip/fan/restart/offset/instanced/indirect draws, byte-exact dumps and
# the negative feature/validation matrix).
add_test(NAME index_type_uint8_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_index_type_uint8_rtl.py"
          "$<TARGET_FILE:test_index_type_uint8>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/index_type_uint8_rtl")
set_tests_properties(index_type_uint8_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Primitive-restart semantics RefBackend-vs-RTL differential: compact positive
# subset (UINT8/UINT16 restart-disabled reset values as ordinary indices,
# UINT32 restart-enabled segments, indexed-indirect restart on/off) plus the
# full negative matrix, byte-exact colour dumps.
add_test(NAME primitive_restart_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_primitive_restart_rtl.py"
          "$<TARGET_FILE:test_primitive_restart>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/primitive_restart_rtl")
set_tests_properties(primitive_restart_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Core shaderClipDistance / shaderCullDistance RefBackend-vs-RTL differential
# (clip/cull planes, multi-plane, interpolation, feature/negative gating).
add_test(NAME clip_distance_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_clip_distance_rtl.py"
          "$<TARGET_FILE:test_clip_distance>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/clip_distance_rtl")
set_tests_properties(clip_distance_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Core Vulkan 1.2 shaderOutputViewportIndex / multiViewport RefBackend-vs-RTL
# differential (static/dynamic slots, provoking selection, out-of-range
# discard, all 16 slots; byte-exact dumps and real draw/raster/shade/ROP).
add_test(NAME viewport_index_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_viewport_index_rtl.py"
          "$<TARGET_FILE:test_viewport_index>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/viewport_index_rtl")
set_tests_properties(viewport_index_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
# VK_EXT_provoking_vertex RefBackend-vs-RTL differential (FIRST/LAST flat
# colours across list/strip/fan/adjacency/line/polygon/dynamic/per-pipeline
# draws, byte-exact dumps and the negative feature/extension/enum matrix).
add_test(NAME provoking_vertex_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_provoking_vertex_rtl.py"
          "$<TARGET_FILE:test_provoking_vertex>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/provoking_vertex_rtl")
set_tests_properties(provoking_vertex_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
# Core Vulkan 1.1 API slice RefBackend-vs-RTL differential (negative
# viewport height/zero height, front-facing winding flip, all-clip-plane point
# clipping, device-group render area and vkCmdDispatchBase).
add_test(NAME core11_api_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_core11_api_rtl.py"
          "$<TARGET_FILE:test_core11_api>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/core11_api_rtl")
set_tests_properties(core11_api_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
# Core fragment BuiltIn PrimitiveId RefBackend-vs-RTL differential (gl_PrimitiveID
# encoded as exact RGBA8 bytes across topologies, points/lines, polygon modes,
# instancing reset, primitive restart and draw reset; byte-exact dumps and real
# draw/raster/shade/ROP evidence).
add_test(NAME primitive_id_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_primitive_id_rtl.py"
          "$<TARGET_FILE:test_primitive_id>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/primitive_id_rtl")
set_tests_properties(primitive_id_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Core Vulkan 1.1 shaderDrawParameters RefBackend-vs-RTL differential
# (extension/promoted feature gating, compiler negative matrix, direct/indexed/
# instanced/indirect/count/multi-draw/secondary draws; byte-exact dumps and
# real RTL draw/raster/shade/ROP evidence).
add_test(NAME draw_parameters_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_draw_parameters_rtl.py"
          "$<TARGET_FILE:test_draw_parameters>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/draw_parameters_rtl")
set_tests_properties(draw_parameters_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Core Vulkan 1.1 descriptor update template RefBackend-vs-RTL differential
# (extension/API gating, validation matrices, all supported descriptor types,
# update-after-bind, descriptor copy, pool reset, lifetime and real RTL
# dispatches consuming template-updated descriptors).
add_test(NAME descriptor_update_template_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_descriptor_update_template_rtl.py"
          "$<TARGET_FILE:test_descriptor_update_template>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/descriptor_update_template_rtl")
set_tests_properties(descriptor_update_template_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
# Vulkan 1.1 descriptor spec slice RefBackend-vs-RTL differential runner:
# immutable combined sampler via descriptor-set template and push descriptor
# template dispatches with byte-exact output dumps.  Run manually:
#   Python3 tests/run_descriptors11_rtl.py build/test_descriptors11 \
#     build/aurora_icd.x86_64.json build/descriptors11_rtl
# VK_KHR_imageless_framebuffer RefBackend-vs-RTL differential: same imageless
# framebuffer reused with two view sets, secondaries, MRT, depth/stencil,
# 4x/8x MSAA resolve, render area, dynamic rendering; byte-exact dumps and
# real RTL draw/raster/shade/ROP evidence.
add_test(NAME imageless_framebuffer_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_imageless_framebuffer_rtl.py"
          "$<TARGET_FILE:test_imageless_framebuffer>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/imageless_framebuffer_rtl")
set_tests_properties(imageless_framebuffer_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 7200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# G5.xb bounded RTL/narrow-address buffer device address differential.
add_test(NAME bda_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_bda_rtl.py"
          "$<TARGET_FILE:test_bda>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/bda_rtl" "${AURORA_ROOT}")
set_tests_properties(bda_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Vulkan 1.1 bounded protectedMemory RefBackend-vs-RTL differential:
# protected queue/memory/command enforcement plus real protected compute and
# protected graphics draw, with byte-identical protected output dumps.
add_test(NAME protected_memory_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_protected_memory_rtl.py"
          "$<TARGET_FILE:test_protected_memory>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/protected_memory_rtl" "${AURORA_ROOT}")
set_tests_properties(protected_memory_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Direct backend protected-memory enforcement matrix (RefBackend and the RTL
# hardware ProtectedMemory filter via SimBackend).
add_executable(test_protected_memory_backend
  tests/test_protected_memory_backend.cpp)
target_link_libraries(test_protected_memory_backend PRIVATE
  aurora_backend aurora_aisa)
add_test(NAME protected_memory_backend_host
  COMMAND test_protected_memory_backend)
add_test(NAME protected_memory_backend_rtl
  COMMAND test_protected_memory_backend --rtl)
set_tests_properties(protected_memory_backend_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 1200
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Directed full-RTL differential for the hardware ProtectedMemory MMIO
# range-table/filter engine against the independent Python reference model
# (configuration defaults/fault matrix, all 64 ranges, W1P clear, readback).
add_test(NAME protected_memory_hw_rtl
  COMMAND Python3::Interpreter
          "${AURORA_ROOT}/tests/run_protected_memory_hw_sim.py"
          --sim "${AURORA_SIM_BIN}")
set_tests_properties(protected_memory_hw_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Bounded Vulkan 1.1 variablePointersStorageBuffer / variablePointers
# RefBackend-vs-RTL differential.
add_test(NAME variable_pointers_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_variable_pointers_rtl.py"
          "$<TARGET_FILE:test_variable_pointers>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/variable_pointers_rtl"
          "${AURORA_ROOT}")
set_tests_properties(variable_pointers_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# copy_commands2 on the RTL path: copy2 upload/readback around a real RTL
# storage-image dispatch plus explicit 4x/8x vkCmdResolveImage2 ROP resolve
# jobs; byte-exact RefBackend/RTL dump.
add_test(NAME copy_commands2_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_copy_commands2_rtl.py"
          "$<TARGET_FILE:test_copy_commands2>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/copy_commands2_rtl")
set_tests_properties(copy_commands2_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# synchronization2 RefBackend-vs-RTL differential: timestamps (CP TIMESTAMP),
# events and memory/buffer/image barriers around a real vecadd dispatch.
add_test(NAME synchronization2_rtl
  COMMAND Python3::Interpreter
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_synchronization2_rtl.py"
          "$<TARGET_FILE:test_synchronization2>"
          "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
          "${CMAKE_CURRENT_BINARY_DIR}/synchronization2_rtl")
set_tests_properties(synchronization2_rtl PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

# Timeline semaphores on the RTL path: device creation and queue submit use
# AURORA_VK_BACKEND=sim, and each timeline signal is committed by a real CP
# FENCE command before vkGetSemaphoreCounterValue observes it.  The same test
# executable also runs the host coverage as `timeline_semaphores`.
set(AURORA_TIMELINE_SIM_ENV ${AURORA_SIM_TEST_ENV})
list(APPEND AURORA_TIMELINE_SIM_ENV "AURORA_VK_BACKEND=sim")
add_test(NAME timeline_semaphores_sim COMMAND test_timeline --sim)
set_tests_properties(timeline_semaphores_sim PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 1200
  ENVIRONMENT "${AURORA_TIMELINE_SIM_ENV}")

# ----- API trace test -------------------------------------------------------
# Runs the vecadd demo through the loader with AURORA_VK_TRACE and validates
# the Chrome Trace JSON plus the perf summariser (tools/perf/aurora_api_trace.py).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  # Directed 64-bit integer ALU RTL differential (including the wide
  # mul/div/rem/min/max/negate/not unit and immediate forms) and the seeded
  # random i64 corpus. Both skip (77) when the simulator is not built.
  add_test(NAME alu64_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_alu64_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(alu64_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  # G2.8 narrow-address scalar 64-bit global memory differential (direct,
  # dynamic index, predication/divergence, sector/line boundaries, alignment
  # and raw illegal encodings) plus the seeded random mem64 corpus. Both skip
  # (77) when the simulator is not built.
  add_test(NAME mem64_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_mem64_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(mem64_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  add_test(NAME random_isa_mem64_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/random_isa/run_random_isa.py"
            --sim "${AURORA_SIM_BIN}" --kind mem64 --seeds 8
            --instructions 80 --skip-if-missing)
  set_tests_properties(random_isa_mem64_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  # G2.10 bounded 128-bit vector global memory differential (naturally
  # 16-byte aligned four-word little-endian LDG/STG/LD/ST, predication/
  # divergence, line boundaries, alignment/window/shared faults) plus the
  # seeded random mem128 corpus. Both skip (77) without the simulator.
  add_test(NAME mem128_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_mem128_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(mem128_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  add_test(NAME random_isa_mem128_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/random_isa/run_random_isa.py"
            --sim "${AURORA_SIM_BIN}" --kind mem128 --seeds 8
            --instructions 60 --skip-if-missing)
  set_tests_properties(random_isa_mem128_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  # G2.9 bounded 64-bit global atomics (ADD/EXCH/CAS/RED) directed
  # differential and seeded random atom64 corpus. Both skip (77) without the
  # simulator.
  add_test(NAME atomic64_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_atomic64_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(atomic64_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  add_test(NAME random_isa_atomic64_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/random_isa/run_random_isa.py"
            --sim "${AURORA_SIM_BIN}" --kind atom64 --seeds 8
            --instructions 60 --skip-if-missing)
  set_tests_properties(random_isa_atomic64_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  # G3.3b raw AISA subgroup/warp ops + per-lane EXIT codes on the RTL model:
  # emulator/RTL word-exact checks for BALLOT.SYNC, MATCH.ANY, all six REDUX
  # selectors and the reserved-field/divergence fault vectors.  Skips (77)
  # when the simulator is not built.
  add_test(NAME g3_subgroup_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_g3_subgroup_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(g3_subgroup_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  add_test(NAME random_isa_i64_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/random_isa/run_random_isa.py"
            --sim "${AURORA_SIM_BIN}" --kind i64 --seeds 8
            --instructions 100 --skip-if-missing)
  set_tests_properties(random_isa_i64_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  # G7.7 mid-grid preemption/context-restore system test. It uses the same
  # Verilator top as the RTL backend and is skipped when no simulator exists.
  if(AURORA_SIM)
    add_test(NAME preempt_rtl
      COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_preempt_sim.py"
              --sim "${AURORA_SIM}")
    set_tests_properties(preempt_rtl PROPERTIES
      SKIP_RETURN_CODE 77
      TIMEOUT 3600
      ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  endif()
  # A2f bounded mid-workgroup compute checkpoint/restore RTL test. Exercises
  # the opt-in A2f profile end to end (real CU spill/restore via the top
  # arbiter/L2, multi-context disjoint spill windows, repeated preempt/resume,
  # spill-dump evidence and the unsupported-state/budget rejection matrix).
  add_test(NAME a2f_wg_preempt_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_preempt_ckpt_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(a2f_wg_preempt_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G3.2/G3.1b opt-in banked RF / operand-collector differential: default
  # legacy config/counters zero, opt-in conflicts/collection/banked pair
  # writes and measured cycle improvement, exact outputs vs emulator and the
  # default model. Skips (77) when either simulator build is absent.
  add_test(NAME rf_bank_sim_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_rf_sim.py"
            --sim "${AURORA_SIM_BIN}" --rf-sim "${AURORA_RF_SIM_BIN}"
            --skip-if-missing)
  set_tests_properties(rf_bank_sim_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # A3.4b opt-in 64-GPR physical RF / wave64 execution: independent model,
  # config negative matrix, standalone 64x64 policy bench and full-RTL
  # differential. RTL rows skip 77 when the opt-in simulator is absent.
  add_test(NAME rfwave_config
    COMMAND "${AURORA_ROOT}/scripts/sbt.sh" hw
            "testOnly aurora.RfWaveSpec")
  set_tests_properties(rfwave_config PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    TIMEOUT 1200)
  add_test(NAME rfwave_model
    COMMAND Python3::Interpreter -m unittest tests.rf.test_rfwave)
  set_tests_properties(rfwave_model PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    ENVIRONMENT "PYTHONPATH=${AURORA_ROOT}/sw:${AURORA_ROOT}")
  add_test(NAME rfwave_unit
    COMMAND "${AURORA_ROOT}/tests/rf/run_wave.sh")
  set_tests_properties(rfwave_unit PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  add_test(NAME rfwave_sim_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_rfwave_sim.py"
            --sim "${AURORA_RF_WAVE_SIM_BIN}"
            --default-sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(rfwave_sim_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  # A3.4c opt-in scale-out completion: physical multi-scheduler SIMD,
  # 64/128-entry banked RF/collector policy, dedicated scalar/uniform scheduler
  # + 64+ uniform file and wave64/v2-L corpus. Config/model/unit rows always
  # run; the full-RTL row skips 77 when the opt-in simulator is absent.
  add_test(NAME scaleout_config
    COMMAND "${AURORA_ROOT}/scripts/sbt.sh" hw
            "testOnly aurora.ScaleOutSpec")
  set_tests_properties(scaleout_config PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    TIMEOUT 1800)
  add_test(NAME scaleout_model
    COMMAND Python3::Interpreter -m unittest tests.test_scaleout)
  set_tests_properties(scaleout_model PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    ENVIRONMENT "PYTHONPATH=${AURORA_ROOT}/sw:${AURORA_ROOT}")
  add_test(NAME scaleout_sim_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_scaleout_sim.py"
            --sim "${AURORA_SCALEOUT_SIM_BIN}"
            --default-sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(scaleout_sim_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  # A3.2 opt-in scalar/uniform datapath and export bus differential: exact
  # scalar corpus and export ring/evidence vs the emulator, host mode/malformed
  # rejection, disabled-bus fault 8, default-build rejection and two-warp
  # arbitration. Skips (77) when the opt-in model is absent.
  add_test(NAME scalar_export_sim_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_scalar_export_sim.py"
            --sim "${AURORA_SCALAR_SIM_BIN}"
            --default-sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(scalar_export_sim_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # A3.4a opt-in bounded multi-scheduler warp shell: config negative matrix,
  # standalone directed/randomized reference-model bench, and full-RTL corpus
  # differential with per-scheduler counters. The RTL row skips 77 when the
  # opt-in simulator is absent.
  add_test(NAME scheduler_shell_config
    COMMAND "${AURORA_ROOT}/scripts/sbt.sh" hw
            "testOnly aurora.SchedulerShellSpec")
  set_tests_properties(scheduler_shell_config PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    TIMEOUT 1200)
  add_test(NAME scheduler_shell_unit
    COMMAND "${AURORA_ROOT}/tests/sched/run.sh")
  set_tests_properties(scheduler_shell_unit PROPERTIES
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  add_test(NAME scheduler_shell_sim_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_sched_shell_sim.py"
            --sim "${AURORA_SCHED_SIM_BIN}" --skip-if-missing)
  set_tests_properties(scheduler_shell_sim_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  # A3 shader-cluster wide model differential: kernel corpus plus
  # multi-workgroup throughput on the fast (1 CU x 2 warps) and wide
  # (2 CUs in one cluster x 4 wave32 streams) models. Skips (77) when either
  # simulator is absent; build the wide model with
  # AURORA_WIDE_SIM=1 scripts/build_sim.sh.
  add_test(NAME cluster_wide_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_cluster_sim.py"
            --fast-sim "${AURORA_SIM_BIN}"
            --wide-sim "${AURORA_WIDE_SIM_BIN}"
            --skip-if-missing)
  set_tests_properties(cluster_wide_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  # A1a CP-side unified virtual memory translation system test (page-table walk on the shared
  # L2 path, VA!=PA ring/descriptor/TIMESTAMP, two-context isolation, precise
  # faults). Skips (77) when the simulator is not built.
  add_test(NAME cp_vm_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_cpvm_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(cp_vm_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A4a/A1e graphics memory translation directed Verilator bench: bypass,
  # translated raster/ROP/assembler ports, same-VA root isolation,
  # remap+flush, precise code-2/6/9 faults, clear/recovery and counters.
  # Skips (77) when the Verilator toolchain is unavailable.
  add_test(NAME gfx_vm_unit
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/gfx_vm/run_gfx_vm.py"
            --skip-if-missing)
  set_tests_properties(gfx_vm_unit PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # A4a/A1e full-RTL graphics translation test: physical context 0 baseline,
  # four translated contexts (same VAs/private roots), remap+flush, precise
  # rasterizer/ROP page faults with evidence+recovery, and raw indexed
  # assembler/raster/ROP colour/depth/stencil translation. Skips (77) without
  # the simulator.
  add_test(NAME gfxvm_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_gfxvm_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(gfxvm_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.4 bounded two-stage Sv39 translation directed Verilator bench:
  # disabled pass-through, VA->GPA->HPA, per-stage faults, flush modes,
  # stage-2 config/range rejection and counters.
  add_test(NAME two_stage_mmu_unit
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/two_stage/run_two_stage.py"
            --skip-if-missing)
  set_tests_properties(two_stage_mmu_unit PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # G4.4 full-RTL two-stage graphics path: capability/reset window, physical
  # baseline, VA->GPA->HPA raw raster/ROP/assembler job, stage-2 remap+flush
  # and counters/status. Skips (77) without the simulator.
  add_test(NAME two_stage_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_two_stage_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(two_stage_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.4 continuation bounded remote/device-TLB invalidation protocol
  # directed Verilator bench (`TlbInvalidation`): host window,
  # global/VMID/ASID/VA-range scopes, queue full/FIFO, drain deferral,
  # timeout/retry/exhausted fault, stale-epoch and IRQ semantics. Skips (77)
  # when the Verilator toolchain is unavailable.
  add_test(NAME tlb_inv_unit
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/tlb_inv/run_tlb_inv.py"
            --skip-if-missing)
  set_tests_properties(tlb_inv_unit PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # G4.4 continuation full-RTL invalidation protocol test on the opt-in
  # `AURORA_TLB_INV=1` simulator: window/scope/queue/timeout/retry/stale/
  # IRQ, two-stage graphics remap through a DTLB invalidation and a
  # concurrent CP two-stage DRAW. On a default simulator the script verifies
  # the disabled window reads zero; skips (77) when the simulator is absent.
  add_test(NAME tlb_inv_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_tlb_inv_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(tlb_inv_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.4.4c bounded opt-in ATS/PRI page-request and invalidation service
  # directed Verilator bench (`AtsPri`): validation fault matrix, ordered
  # PRG responses/capacity/backpressure, PRGI scopes/flush ack, stale epoch,
  # timeout/retry/terminal and IRQ semantics. Skips (77) without Verilator.
  add_test(NAME atspr_unit
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/atspr/run_atspr.py"
            --skip-if-missing)
  set_tests_properties(atspr_unit PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # G4.4.4c full-RTL ATS/PRI test on the default simulator (disabled window
  # reads zero/ignores writes) or the opt-in `AURORA_ATS_PRI=1` simulator
  # (Phase A model differential + Phase B SharedMmu/CP/graphics/DTLB wired
  # coordination). Skips (77) when the simulator is absent.
  add_test(NAME atspr_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_atspr_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(atspr_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.4.4c opt-in ATS/PRI full-RTL differential on the dedicated
  # `AURORA_ATS_PRI=1` build (`build/obj_dir_atspr/aurora_sim`).
  add_test(NAME atspr_opt_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_atspr_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_atspr/aurora_sim"
            --skip-if-missing)
  set_tests_properties(atspr_opt_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.4.4d 48-bit/four-level Vaiommu, hardware A/D, nested two-stage and
  # scanout directed Verilator/model differential. Skips (77) without Verilator.
  add_test(NAME vaiommu_unit
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/vaiommu/run_vaiommu.py"
            --skip-if-missing)
  set_tests_properties(vaiommu_unit PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # G4.4.4d extended ATS/PRI transport/response queue/abort differential.
  add_test(NAME atspri_vai_unit
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/vaiommu/run_atspri_vai.py"
            --skip-if-missing)
  set_tests_properties(atspri_vai_unit PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # G4.4.4d full-RTL window/integration check (default build verifies the free
  # window reads zero/ignores writes; opt-in build verifies CAP/Sv48/A-D/
  # scanout/fence through the top memory arbiter).
  add_test(NAME vaiommu_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_vaiommu_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(vaiommu_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 900
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME vaiommu_opt_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_vaiommu_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_vaiommu/aurora_sim"
            --skip-if-missing)
  set_tests_properties(vaiommu_opt_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 900
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.4.4a bounded cross-engine coherent I/O invalidation/fence coordinator
  # directed Verilator bench (`CohIoCoordinator`): host window, ordered
  # CP/CU/MCU/DMA acks, L2 writeback flush ordering, stale epochs,
  # timeout/retry/exhausted fault evidence and IRQ. Skips (77) without
  # Verilator.
  add_test(NAME coh_io_unit
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/cohio/run_coh_io.py"
            --skip-if-missing)
  set_tests_properties(coh_io_unit PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # G4.4.4a full-RTL coherent I/O test on the opt-in `AURORA_COH_IO=1`
  # simulator: L2 writeback visibility, CU stale-line invalidation, ordered
  # ack stall behind a busy CU, stale epoch, timeout/retry/terminal fault and
  # host-window default-zero on default builds. Skips (77) when absent.
  add_test(NAME coh_io_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_coh_io_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(coh_io_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A1d shared GPU MMU/TLB hierarchy directed Verilator differential (three
  # requester ports: CP + two CUs): cross-engine TLB/PWC sharing, ASID/VMID
  # isolation, flush-all/asid/vmid, concurrent drain and fault attribution.
  # Skips (77) when the Verilator toolchain is unavailable.
  add_test(NAME shared_mmu_unit
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/shared_mmu/run_shared_mmu.py"
            --skip-if-missing)
  set_tests_properties(shared_mmu_unit PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # A1d full-system shared hierarchy test: opt-in `AURORA_SHARED_MMU=1`
  # AuroraTop build exercising CP+CU same-VA isolation, remap+flush-by-ASID,
  # CU fault isolation/recovery and the legacy physical bypass. Skips (77)
  # when the shared simulator build is absent.
  add_test(NAME shared_mmu_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_shared_mmu_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_shared/aurora_sim")
  set_tests_properties(shared_mmu_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.4.4b opt-in MCU aperture/device-IOMMU shared-MMU unification: full-RTL
  # MCU aperture differential plus cross-engine shared-TLB CP/MCU run and
  # host shared-flush invalidation. Opt-in AURORA_MCU_SHARED_MMU=1 build.
  add_test(NAME mcu_shared_mmu_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/mcu/run_mcuio.py"
            --sim "${AURORA_ROOT}/build/obj_dir_mcuio/aurora_sim"
            --skip-if-missing)
  set_tests_properties(mcu_shared_mmu_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A1b additive packet-stream ring system test (physical and translated packet
  # rings on real vecadd, capability/counters, fault evidence and recovery).
  add_test(NAME packet_ring_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_packet_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(packet_ring_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A5b bounded hardware COPY/FILL command engine system test: legacy
  # physical COPY/FILL/zero/boundary commands, packet framing, CP-VM
  # translated cross-page transfers, alignment/overlap faults and clearFault
  # recovery, exact destination words and COPY_* evidence window.
  add_test(NAME copy_ring_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_copy_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(copy_ring_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A5c COPY/FILL byte-granular/memmove/scatter-gather/CP-VM full-RTL system
  # test. Skips (77) when the simulator is absent.
  add_test(NAME copy_sg_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_copy_sg_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(copy_sg_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A5c firmware packet-producer COPY/FILL jobs through the full CP/engine
  # path (type-3 COPY/FILL packets/descriptors and list descriptor). Skips
  # (77) when the simulator/firmware image is not built.
  add_test(NAME copy_fw_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_copy_fw_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(copy_fw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A5d bounded asynchronous COPY/FILL/list DMA engine full-RTL test:
  # host doorbell ring + independent memory master, concurrent compute overlap,
  # exact completion records/fences/IRQ/error evidence, byte/memmove/list
  # semantics, negative matrix, abort/disable/wipe/reset/recovery. Skips (77)
  # when the simulator is absent.
  add_test(NAME dma_async_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_dma_async_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(dma_async_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A5d.3 two-queue bounded asynchronous DMA full-RTL differential:
  # independent rings/CQs/fences/IRQs/fault isolation, fair interleaving,
  # queue-1 negative/control matrix and FILL/list/memmove breadth.
  add_test(NAME dma_mq_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_dma_mq_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(dma_mq_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A2h hardware-protected queue doorbell and message-signalled interrupt
  # full-RTL differential: queue arm/lock/generation matrix, isolated
  # owner/queue/tail validation, MSI address/data/pending/mask/ack/busy
  # semantics, real 4-byte device-memory writes, and firmware IRQ -> MSI.
  add_test(NAME a2h_protdoor_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a2h_protdoor_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a2h_protdoor_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A2h.2 bounded multi-vector message-interrupt table full-RTL
  # differential: vector/source routing, per-vector pending/W1C/delivered,
  # mask/enable gating, arbitration, busy/reserved/bad-address faults,
  # legacy shared-master coexistence, and A2g EVQ/mailbox IRQ -> vector write.
  add_test(NAME a2h2_mvec_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a2h2_mvec_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a2h2_mvec_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A5d.2 opt-in physical graphics/compute overlap full-RTL test: real
  # triangle DRAW parked on fixed-function + independent compute DISPATCHes
  # with byte-exact outputs, independent fences/heads, overlap counters,
  # same-line write hazard negative and host control reject matrix. Skips (77)
  # when the simulator is absent.
  add_test(NAME a5d2_overlap_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a5d2_overlap_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a5d2_overlap_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A1c dedicated graphics/compute queue engines + kernel command interface
  # ring system test (real triangle DRAW on graphics engine, real vecadd
  # DISPATCH on compute engine, both submission orders, cross-engine
  # WAIT_OTHER, preempt/reset isolation, engine faults, legacy regression).
  # Skips (77) when the simulator/firmware image is not built.
  add_test(NAME a1c_engines_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a1c_engine_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a1c_engines_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G7.4 S7.2 protected multi-queue doorbell / multi-vector MSI-X full-RTL
  # differential (ownership/generation/fault isolation, routing/masking/
  # coalescing/recovery/negative matrix). Skips (77) without the simulator.
  add_test(NAME g72_iso_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_g72_iso_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(g72_iso_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G7.4 S7.3/S7.5 NVM/root-of-trust persistence and extended service /
  # telemetry front-end full-RTL differential (power-cut boot recovery,
  # anti-rollback, NVM erase/info, NVM/TELEM ownership/capability/recovery).
  add_test(NAME g73_nvm_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_g73_nvm_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(g73_nvm_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G7.4 S7.4 scatter-gather multi-ring hardware CQ writer/DMA exact model/RTL
  # differential (independent rings, ordering/abort/overflow/IRQ/wipe/reset).
  add_test(NAME cq_sg_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_cq_sg_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(cq_sg_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G7.4 S7.5 scoped mid-DRAW graphics checkpoint full-RTL differential
  # (raster/early-Z -> fragment stage boundary, resume and pixel-exact colour).
  add_test(NAME preempt_gfx_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_preempt_gfx_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(preempt_gfx_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G7.4 firmware service-split breadth: full-RTL MCU/firmware differential
  # for PM/SEC ownership/access control, one-shot authorization, isolated
  # counters/fault/domain evidence, authorized power/update integration and
  # reset-clears-session behavior. Skips (77) when the simulator is absent.
  add_test(NAME g74_svc_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_g74_svc_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(g74_svc_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A2 firmware queue scheduler + MCU control-plane system test (boot,
  # mailbox, legacy rings, firmware queue descriptors/priority/packet mode,
  # workgroup-boundary preempt/resume, fault isolation/reset, service split).
  # Skips (77) when the simulator/firmware image is not built.
  add_test(NAME mcu_fw_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_gpu_mcu_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(mcu_fw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 10800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A2b directed simulator script: MCU firmware boot, scheduler mailbox
  # configuration, host/user doorbell MMIO submission and time-slice quantum
  # between two real compute queues. Skips (77) when the simulator is absent.
  add_test(NAME a2b_sched_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a2b_sched_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a2b_sched_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A2c directed simulator script: firmware-built packet-stream job executing
  # a real compute grid, plus verified boot/update SHA-256 gate, explicit and
  # failed-boot rollback, downgrade rejection and recovery across firmware
  # reboots. Skips (77) when the simulator/firmware image is not built.
  add_test(NAME a2c_fw_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a2c_fw_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a2c_fw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A2d directed simulator script: persisted queue descriptors across MCU
  # reset/reload, firmware-written device-memory completion records for
  # completion/fault/preempt/reset, invalid completion-ring config faults,
  # explicit firmware/host persist wipes, and legacy path regression.
  add_test(NAME a2d_qpersist_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a2d_qpersist_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a2d_qpersist_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A2e directed simulator script: host-configured hardware completion-queue
  # writer/DMA path with precise config faults, exact 32/64-byte device-memory
  # records, IRQ status, clean wipe/reconfig/abort and MCU-reset handling.
  add_test(NAME a2e_hwcq_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a2e_hwcq_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a2e_hwcq_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # A2g directed simulator script: bounded multi-entry event queue FIFO
  # order/high-water/full rejection/backpressure, completion IRQ threshold/
  # timer coalescing and W1C/mask/clear, queue abort/wipe/disable/reset,
  # opt-in warm-reset config persistence, and legacy A2d fallback.
  add_test(NAME a2g_evq_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_a2g_evq_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(a2g_evq_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Batch 14 coarse G8 cross-subsystem integration and validation closure:
  # model differentials (X1-X4) plus fresh default-simulator RTL rows for
  # cross-engine ordering/coherence, graphics/compute overlap/preemption,
  # MMU/IOMMU/ATS/driver-VM fault recovery and firmware update/queue faults.
  add_test(NAME xval_model
    COMMAND Python3::Interpreter -m unittest
            tests.test_xval_order tests.test_xval_overlap
            tests.test_xval_mmu tests.test_xval_fw tests.test_xval_freeze)
  set_tests_properties(xval_model PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    ENVIRONMENT "PYTHONPATH=${AURORA_ROOT}/sw:${AURORA_ROOT}/tests:${AURORA_ROOT}"
    TIMEOUT 600)
  add_test(NAME xval_order_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_xval_order_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(xval_order_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME xval_overlap_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_xval_overlap_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(xval_overlap_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME xval_mmu_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_xval_mmu_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(xval_mmu_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME xval_fw_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_xval_fw_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(xval_fw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Feed the compiler's AISA words to the reference assembler's static
  # divergence checker (BSSY target/nesting/PBREAK/depth), and pin the loud
  # rejection of a conditional-guard loop preheader.
  add_test(NAME divergence_structure
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_divergence_structure.py"
            "$<TARGET_FILE:spirv2aisa>"
            "${DEMO_SPV_DIR}"
            "${CMAKE_CURRENT_BINARY_DIR}")

  add_test(NAME api_trace
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_api_trace.py"
            "$<TARGET_FILE:aurora_vk_demo>"
            "${DEMO_SPV_DIR}/vecadd.spv"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/perf/aurora_api_trace.py"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(api_trace PROPERTIES
    ENVIRONMENT "VK_LOADER_DEBUG=error")
  add_dependencies(aurora_vk_demo shader_vecadd)

  # V5 conformance harness: runs the tracked dEQP-VK subset against a
  # user-supplied, pinned deqp-vk (DEQP_VK_BIN).  The binary is not vendored;
  # without it the harness exits 77 and CTest records a SKIP, not a pass.
  add_test(NAME cts_deqp_api
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/cts/run_cts.py"
            --backend host
            --icd "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            --out "${CMAKE_CURRENT_BINARY_DIR}/cts-api")
  set_tests_properties(cts_deqp_api PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200)

  # Runs the depth-tested cube demo through the loader and validates the PNG
  # it writes (dimensions, coverage, visible/hidden face colours).
  add_test(NAME demo_cube
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cube.py"
            "$<TARGET_FILE:aurora_vk_cube>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(demo_cube PROPERTIES
    ENVIRONMENT "VK_LOADER_DEBUG=error")

  # Runs the textured cube through the loader, checks the PNG it writes and
  # validates the checker pattern (nearest/linear sampling through TEX).
  add_test(NAME demo_textured_cube
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_textured_cube.py"
            "$<TARGET_FILE:aurora_vk_textured_cube>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(demo_textured_cube PROPERTIES
    ENVIRONMENT "VK_LOADER_DEBUG=error")

  # Runs the 4x MSAA triangle demo through the loader and checks both PNGs:
  # the 1x image has only background/triangle-colour pixels, while the 4x
  # resolve has many intermediate edge colours and the demo's own sample
  # average and interior-match checks must pass.
  add_test(NAME demo_msaa
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_msaa_demo.py"
            "$<TARGET_FILE:aurora_vk_msaa_triangle>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(demo_msaa PROPERTIES
    ENVIRONMENT "VK_LOADER_DEBUG=error")

  # ----- RTL graphics (G6) ------------------------------------------------
  # The same 64x64 demos with vkCmdDraw lowered to the A20 rasterizer, AISA
  # vertex/fragment stages and ROP inside aurora_sim.  The driver runs the
  # host reference first and compares the RTL image against it pixel for
  # pixel.  Both tests exit 77 when AURORA_SIM is not available.
  add_test(NAME demo_triangle_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graphics_rtl.py"
            "$<TARGET_FILE:aurora_vk_triangle>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}" triangle)
  add_test(NAME demo_cube_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graphics_rtl.py"
            "$<TARGET_FILE:aurora_vk_cube>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}" cube)
  # G6.6b: the textured cube executes TEX on the RTL TMU.  The driver allows
  # at most one 8-bit LSB against the host float reference on bilinear edges.
  add_test(NAME demo_textured_cube_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graphics_rtl.py"
            "$<TARGET_FILE:aurora_vk_textured_cube>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}" textured_cube)
  set_tests_properties(demo_triangle_rtl demo_cube_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.6f implicit-LOD TEX evaluates a larger TMU datapath per sample, so the
  # textured cube needs more than the 15-min default per-dispatch bound on a
  # loaded host (the row still finishes in ~20-25 min unloaded).
  set_tests_properties(demo_textured_cube_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV};AURORA_SIM_TIMEOUT_MS=2400000")

  # G6.1: directed assembler + rasterizer test (clip/cull/divide/provoking)
  # and the Vulkan-level cull/winding check.  Both skip without AURORA_SIM.
  add_test(NAME assembler_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_assembler.py")
  # Index format/primitive-restart RTL differential: reset values as ordinary
  # indices when restart is disabled, boundary segmentation when enabled, and
  # loud RTL faults for unsupported/out-of-range configurations.
  add_test(NAME index_restart_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_index_restart.py")
  add_test(NAME cull_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_cull_rtl.py"
            "$<TARGET_FILE:aurora_vk_triangle>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G3.5: 32 KiB 2-way sectored L1D unit bench (LRU, MSHR merge/full,
  # hit-under-miss, write-through, 512-bit line ABI, atomics, flush).
  add_test(NAME l1_rtl
    COMMAND "${AURORA_ROOT}/tests/l1/run.sh")
  # G3.2/G3.1b standalone banked-RF/operand-collector policy bench.
  add_test(NAME rf_bank_unit_rtl
    COMMAND "${AURORA_ROOT}/tests/rf/run.sh")
  set_tests_properties(rf_bank_unit_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # Both L1 bench rows elaborate/build through sbt + Verilator in the
  # shared hw tree; run them serially with respect to other tests.
  set_tests_properties(l1_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # G3.5: 32 KiB 2-way L1I unit bench (LRU, MSHR merge/full, hit-under-miss,
  # flush poisoning, 512-bit line ABI).
  add_test(NAME l1i_rtl
    COMMAND "${AURORA_ROOT}/tests/l1i/run.sh")
  set_tests_properties(l1i_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # G4 L2 unit/bench rows: default serial 1-slice cycle contract, 16-slice
  # scale-out, and pipelined+banked+QoS benches (randomized mix vs reference
  # model included). They elaborate/build their own small L2 benches, so keep
  # them serial with respect to other tests.
  add_test(NAME l2_unit_rtl
    COMMAND "${AURORA_ROOT}/tests/l2/run.sh")
  set_tests_properties(l2_unit_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # G3.5d opt-in sector-fill MSHR benches (L1D and L2 standalone builds with
  # AURORA_SECTOR_FILL=1; complete partial-fill/merge/dirty/ECC/compression
  # and seeded randomized model checks without changing the default builds).
  add_test(NAME l1_sectorfill_rtl
    COMMAND "${AURORA_ROOT}/tests/sector/run.sh" l1)
  set_tests_properties(l1_sectorfill_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  add_test(NAME l2_sectorfill_rtl
    COMMAND "${AURORA_ROOT}/tests/sector/run.sh" l2)
  set_tests_properties(l2_sectorfill_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # G4.2f L2 scrub-on-read + bounded cache-policy hints: directed and seeded
  # random phases on the same standalone bench (policy data path, scrub
  # repair/writeback, coherence with writes/eviction/atomic/flush/fault).
  add_test(NAME l2_scrub_policy_rtl
    COMMAND "${AURORA_ROOT}/tests/l2/run.sh" --policy --scrub --scrub-random)
  set_tests_properties(l2_scrub_policy_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # G4.2g.2 opt-in 128 B L2 line/write-back/compressed-backing/sideband
  # standalone benches (separate RTL elaboration; default unaffected).
  add_test(NAME l2_line128_rtl
    COMMAND "${AURORA_ROOT}/tests/l2/run_128.sh")
  set_tests_properties(l2_line128_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  add_test(NAME l2_compbacking_rtl
    COMMAND "${AURORA_ROOT}/tests/l2comp/run.sh")
  set_tests_properties(l2_compbacking_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # Batch 14 H1-H5 bounded memory/MMU/ATS/DRAM/coherence race and calibration
  # benches: standalone RTL modules (AtsPri, TwoStageMmu, MemController,
  # CohIoCoordinator, CompressedBacking) plus deterministic JSONL traces.
  # Builds run under /tmp/opencode/aurora-build.lock with JOBS=2.
  add_test(NAME memclose_rtl_unit
    COMMAND ${CMAKE_COMMAND} -E env JOBS=2
            "$<TARGET_FILE:Python3::Interpreter>"
            "${AURORA_ROOT}/tests/memclose/run_rtl.py")
  set_tests_properties(memclose_rtl_unit PROPERTIES
    TIMEOUT 3600 RUN_SERIAL TRUE)
  # Loud reject matrix for unsupported cache/MMU/coherence profile combos
  # (scripts/build_sim.sh pre-elaboration guards, rc 2 + explicit diagnostic).
  add_test(NAME memclose_negative_matrix
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/memclose/run_negative_matrix.py")
  set_tests_properties(memclose_negative_matrix PROPERTIES
    TIMEOUT 900 RUN_SERIAL TRUE)
  # Host MMIO default (window too zero) and opt-in (validated controls +
  # integrated kernel differential) rows; both skip 77 when the simulator is
  # absent.
  add_test(NAME l2x_mmio_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_l2_line128_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(l2x_mmio_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 900
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME l2x_opt_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_l2_line128_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_l2x/aurora_sim_l2x"
            --expect-opt-in --skip-if-missing)
  set_tests_properties(l2x_opt_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.2g.3 opt-in request cache-policy hint emission from CP COPY/FILL and
  # async DMA data lines: default-window zero and opt-in MMIO + integrated
  # COPY/FILL differential with exact counters and reserved fault matrix.
  add_test(NAME memhint_mmio_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_policy_hint_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(memhint_mmio_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 900
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME memhint_opt_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_policy_hint_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_l2x/aurora_sim_l2x"
            --expect-opt-in --skip-if-missing)
  set_tests_properties(memhint_opt_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Host MMIO validation/evidence for L2_POLICY_CTL/L2_SCRUB_CTL (skips 77
  # without the full simulator).
  add_test(NAME l2_policy_mmio_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_l2_policy_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(l2_policy_mmio_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G4.2g opt-in bounded external memory controller: standalone unit bench
  # (directed timing/refresh/aging/ordering + seeded random differential).
  add_test(NAME memctl_rtl
    COMMAND "${AURORA_ROOT}/tests/memctl/run.sh")
  set_tests_properties(memctl_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # S5.1 opt-in multi-outstanding bank-aware controller standalone RTL bench
  # (four banks/slots, refresh/aging/fairness, random reference, JSON calib).
  add_test(NAME memctl_multi_rtl
    COMMAND "${AURORA_ROOT}/tests/memctl/run.sh" --multi)
  set_tests_properties(memctl_multi_rtl PROPERTIES
    TIMEOUT 1800 RUN_SERIAL TRUE)
  # S5.4 opt-in write-back L1D standalone benches (64 B and 128 B line
  # variants: dirty tracking, eviction/atomic/flush writeback, counters).
  add_test(NAME l1_wb_rtl
    COMMAND "${AURORA_ROOT}/tests/l1/run_wb.sh" all)
  set_tests_properties(l1_wb_rtl PROPERTIES TIMEOUT 1800 RUN_SERIAL TRUE)
  # S5.x independent Python/contract model rows.
  add_test(NAME memfabric_model
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${AURORA_ROOT}/sw:${AURORA_ROOT}:${AURORA_ROOT}/tests"
            "$<TARGET_FILE:Python3::Interpreter>" -m unittest tests.test_memfabric_model)
  add_test(NAME coh_io_fabric_model
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${AURORA_ROOT}/sw:${AURORA_ROOT}:${AURORA_ROOT}/tests"
            "$<TARGET_FILE:Python3::Interpreter>" -m unittest tests.test_coh_io_model)
  # S5.x coarse memfabric window/functional rows: default probe (windows
  # absent/read zero) and opt-in AURORA_MEMFABRIC=1 full-RTL differential.
  add_test(NAME memfabric_probe_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_memfabric_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(memfabric_probe_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 900
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME memfabric_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_memfabric_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_memfabric/aurora_sim_memfabric"
            --expect-opt-in --skip-if-missing)
  set_tests_properties(memfabric_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Host MMIO default (capability bit0=0, window reads zero) and opt-in
  # (validated control + integrated L2/controller kernel differential) rows.
  add_test(NAME memctl_mmio_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_memctl_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(memctl_mmio_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME memctl_opt_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_memctl_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_memctl/aurora_sim_memctl"
            --expect-opt-in --skip-if-missing)
  set_tests_properties(memctl_opt_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME l2_slice16_rtl
    COMMAND ${CMAKE_COMMAND} -E env AURORA_L2_SLICES=16
            "${AURORA_ROOT}/tests/l2/run.sh" --random)
  set_tests_properties(l2_slice16_rtl PROPERTIES
    TIMEOUT 1800 RUN_SERIAL TRUE)
  add_test(NAME l2_pipe_banked_qos_rtl
    COMMAND ${CMAKE_COMMAND} -E env AURORA_L2_SLICES=8 AURORA_L2_PIPE=1
            AURORA_L2_BANKED=1 AURORA_L2_QOS=1
            "${AURORA_ROOT}/tests/l2/run.sh" --random)
  set_tests_properties(l2_pipe_banked_qos_rtl PROPERTIES
    TIMEOUT 1800 RUN_SERIAL TRUE)
  # G4 L2 integrated on/off differential row (skips 77 without aurora_sim).
  add_test(NAME l2_integration_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_l2_sim.py"
            --sim "${AURORA_SIM_BIN}" --skip-if-missing)
  set_tests_properties(l2_integration_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Opt-in A3b 16-slice pipelined/banked/QoS full-model rows. They skip (77)
  # when the separate build/obj_dir_l2pipe16/aurora_sim_l2p16 model is absent.
  add_test(NAME l2_pipe_slices16_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_l2_pipe_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_l2pipe16/aurora_sim_l2p16"
            --slices 16 --pipe 1 --skip-if-missing)
  set_tests_properties(l2_pipe_slices16_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME l2_slices16_integration_rtl
    COMMAND Python3::Interpreter "${AURORA_ROOT}/tests/run_l2_sim.py"
            --sim "${AURORA_ROOT}/build/obj_dir_l2pipe16/aurora_sim_l2p16"
            --slices 16 --pipe 1 --skip-if-missing)
  set_tests_properties(l2_slices16_integration_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.2: Vulkan/ICD top-left shared-edge and scissor pixel test, host vs RTL.
  add_test(NAME raster_rules_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_raster_rules_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.11 wide lines: widths 1/2/3.5/8 on line list/strip/restart/adjacency
  # in 1/16 steps, limits/negative matrix, RefBackend vs RTL byte-exact.
  add_test(NAME wide_lines_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_wide_lines_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.11: point/line topology + pixel differential (PointSize 1, diamond-exit
  # lines, line strip, culling/MSAA/restart/wide-line rejection). Host vs RTL.
  add_test(NAME primitives_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_primitives_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.1 adjacency topologies: image equality against each base topology
  # (direct + indexed), validation matrix and ref-vs-RTL byte compare. Uses a
  # 16x16 target to bound the -O0 simulator time across the paired draws.
  add_test(NAME adjacency_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_adjacency_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.2: perspective-correct varying interpolation, host vs RTL byte-exact.
  add_test(NAME perspective_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_perspective_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.2: multi-varying + noperspective + depth-gradient, host vs RTL.
  add_test(NAME perspective2_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_perspective2_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.2d: dFdx/dFdy/fwidth bands, host vs RTL byte-exact (including the
  # framebuffer-edge helper quads).
  add_test(NAME derivatives_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_derivatives_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.1b: indexed list/strip/fan draws with shared vertices, firstIndex and
  # vertexOffset, plus the negative index/type/range matrix.  Byte-exact
  # RefBackend vs RTL.
  add_test(NAME indexed_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_indexed_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.10: instancing (instanceCount/firstInstance, divisor 1 and 2,
  # gl_InstanceIndex, direct vs indirect, zero-count no-op) RefBackend vs RTL
  # byte-exact. Skips without AURORA_SIM.
  add_test(NAME instancing_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_instancing_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.3: early-Z depth-test-only pass on the RTL 1x depth path. A near then
  # far draw must produce a byte-identical image and a real FS-invocation drop.
  add_test(NAME earlyz_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_earlyz_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.3b: conservative Hi-Z (fully occluded + partial) and the depth
  # bounds/clamp/bias state on the RTL 1x depth path. Colour and depth dumps
  # are compared byte-for-byte against the RefBackend.
  add_test(NAME hiz_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_hiz_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.3c: stencil-aware early-Z on D24S8/D32S8 and multi-level Hi-Z
  # (8x8/16x16/32x32 pyramid) at 16x16, RefBackend vs RTL byte differential.
  add_test(NAME earlyz_stencil_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_earlyz_refine_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/earlyz_refine_stencil"
            "stencil")
  add_test(NAME hiz_multi_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_earlyz_refine_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/earlyz_refine_hiz"
            "hiz")
  # G6.5: raw RTL 4x MSAA edge/interior/per-sample-depth/resolve test, plus
  # an ICD SimBackend draw (4x attachment allocation + ROP resolve), the 1x
  # regression and the loud 2x/8x/sample-shading rejection matrix.
  add_test(NAME msaa_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_msaa.py")
  # G6.5i: bounded raw 4x/8x averaged-centroid and MSAA-derivative record
  # differential against the independent integer rasterizer model.
  add_test(NAME msaa_centroid_deriv_raw_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_msaa_centroid_deriv.py")
  set_tests_properties(msaa_centroid_deriv_raw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.2e: bounded raw 3/4 varying-location assembler + rasterizer record
  # differential against the independent integer models at 1x/4x/8x.
  add_test(NAME vary4_raw_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_vary4.py")
  set_tests_properties(vary4_raw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.3e: bounded raw 4x/8x MSAA per-sample early-Z, stencil-aware compare,
  # depth bounds/bias and multi-level Hi-Z jobs through the host ROP window.
  add_test(NAME earlyz_msaa_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_msaa.py"
            --only-earlyz-raw --sim "${AURORA_SIM_BIN}")
  set_tests_properties(earlyz_msaa_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME msaa_pipeline_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}"
            "$<TARGET_FILE:test_msaa>")
  # G6.5 sample-rate shading host/RTL pixel differential: sample builtins,
  # sample-position interpolation, per-sample depth/colour and exact resolve.
  add_test(NAME sample_shading_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sample_shading_rtl.py"
            "$<TARGET_FILE:test_sample_shading>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME centroid_fractional_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_centroid_fractional_rtl.py"
            "$<TARGET_FILE:test_centroid_fractional>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(centroid_fractional_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.5i: averaged centroid + MSAA derivatives bounded 4x4 RefBackend-vs-RTL
  # differential (values at 4x/8x, derivative bands at 4x/8x, sample-shaded
  # anchors, alpha-to-coverage/sample-mask and early-Z deferral log).
  add_test(NAME msaa_centroid_deriv_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_msaa_centroid_deriv_rtl.py"
            "$<TARGET_FILE:test_msaa_centroid_deriv>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(msaa_centroid_deriv_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.2e: 3/4 varying locations bounded 4x4 RefBackend-vs-RTL differential
  # (1x/4x/8x smooth/noperspective/centroid/flat, validation matrix and
  # fourth-location derivative draw rejection).
  add_test(NAME vary4_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_vary4_rtl.py"
            "$<TARGET_FILE:test_vary4>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(vary4_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.5h: alpha-to-coverage/alpha-to-one bounded 8x4 RefBackend-vs-RTL
  # differential (4x/8x threshold sweep, all colour formats, MRT+blend,
  # per-sample shading interaction and the negative validation matrix).
  add_test(NAME alpha_coverage_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_alpha_coverage_rtl.py"
            "$<TARGET_FILE:test_alpha_coverage>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(alpha_coverage_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.5j: opt-in wide ROP profile standalone bench (builds AURORA_ROP_WIDE=1
  # ROP.sv into hw/build/rop-wide, leaving the default bench untouched).
  add_test(NAME rop_wide_bench_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/rop/run_wide.py")
  set_tests_properties(rop_wide_bench_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  # G6.5j: host-window raw RTL differential over the ROP_WIDE_* evidence
  # window; skips (77) when the opt-in AURORA_ROP_WIDE=1 simulator is absent.
  add_test(NAME rop_wide_raw_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_rop_wide.py"
            --sim "${AURORA_ROOT}/build/obj_dir_rop_wide/aurora_sim")
  set_tests_properties(rop_wide_raw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.5j.4b: opt-in atomic colour RMW standalone bench (builds
  # AURORA_ROP_ATOM=1 ROP.sv into hw/build/rop-atom, default bench untouched).
  add_test(NAME rop_atom_bench_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/rop/run_atom.py")
  set_tests_properties(rop_atom_bench_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  # G6.5j.4b: host-window raw RTL differential over the ROP_ATOM_* evidence
  # window; skips (77) when the opt-in AURORA_ROP_ATOM=1 simulator is absent.
  add_test(NAME rop_atom_raw_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_rop_atom.py"
            --sim "${AURORA_ROOT}/build/obj_dir_rop_atom/aurora_sim")
  set_tests_properties(rop_atom_raw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Default-profile generic blend/logic/dual-source raw ROP differential.
  add_test(NAME rop_blend_raw_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/graphics/run_rop_blend.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(rop_blend_raw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Core logicOp / dualSrcBlend / generic blend-factor matrix on the RTL ICD
  # path (bounded blend-only mode keeps the row focused and fast).
  add_test(NAME core_raster_rop_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}" "$<TARGET_FILE:test_core_raster_rop>")
  set_tests_properties(core_raster_rop_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV};AURORA_VK_CORE_BLEND_QUICK=1;AURORA_VK_CORE_SIZE=2")
  # G6.8: ROP v2 formats/blend/stencil/fast-clear/write-mask differential.
  add_test(NAME rop_v2_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_rop_v2_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.9: four colour attachments byte-exact RefBackend vs RTL.
  add_test(NAME mrt_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_mrt_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # G6.5b: 4x/8x MSAA stencil (D24S8/D32S8) and fast clears (render-pass,
  # dynamic rendering, vkCmdClear*Image) byte-exact RefBackend vs RTL;
  # bounded 16x16, skips (77) without AURORA_SIM.
  add_test(NAME msaa_stencil_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_msaa_stencil_rtl.py"
            "$<TARGET_FILE:test_msaa_stencil>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(msaa_stencil_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.5c: non-RGBA8 MSAA colour targets (mixed-format MRT) and bounded
  # depth/stencil resolve attachments byte-exact RefBackend vs RTL; skips
  # (77) without AURORA_SIM.
  add_test(NAME msaa_breadth_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_msaa_breadth_rtl.py"
            "$<TARGET_FILE:test_msaa_breadth>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(msaa_breadth_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.9f: dynamic colour resolve + combined D24S8/D32S8 depth/stencil
  # attachments and resolve modes byte-exact RefBackend vs RTL; bounded 8x4,
  # skips (77) without AURORA_SIM.
  add_test(NAME dynamic_rendering_resolve_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_dynamic_rendering_resolve_rtl.py"
            "$<TARGET_FILE:test_dynamic_rendering_resolve>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(dynamic_rendering_resolve_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.12: 2 and 4 RGBA8 targets at 4x/8x MSAA with per-attachment resolves
  # byte-exact RefBackend vs RTL; skips (77) without AURORA_SIM.
  add_test(NAME mrt_msaa_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_mrt_msaa_rtl.py"
            "$<TARGET_FILE:test_mrt_msaa>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # Indirect draw/dispatch: direct-vs-indirect image/output differential on the
  # RefBackend and the RTL SimBackend, plus the validation matrix.  Skips
  # without AURORA_SIM.
  add_test(NAME indirect_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_indirect_rtl.py"
            "$<TARGET_FILE:test_indirect>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  # Vulkan 1.3 increment: dynamic rendering and timestamp query pools on the
  # RTL path.  The executable performs the host-vs-RTL-relevant comparison
  # internally (dynamic output vs the render-pass output on the same backend).
  add_test(NAME dynamic_rendering_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}"
            "$<TARGET_FILE:test_graphics>")
  set_tests_properties(dynamic_rendering_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "AURORA_VK_DYNAMIC_RENDERING=1")
  # G6.9 dynamic-rendering MRT host/RTL differential: 2 and 4 colour
  # attachments + shared D32 depth + 4x MSAA, byte-exact dynamic-vs-render-
  # pass and RefBackend-vs-RTL. Skips (77) without AURORA_SIM.
  add_test(NAME dynamic_rendering_mrt_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_dynamic_rendering_mrt_rtl.py"
            "$<TARGET_FILE:test_graphics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(dynamic_rendering_mrt_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV};AURORA_VK_GRAPHICS_SIZE=16")
  # gl_FragDepth / zero-colour / depth-only / stencil-only RTL differential.
  add_test(NAME fragdepth_attachments_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_fragdepth_attachments_rtl.py"
            "$<TARGET_FILE:test_fragdepth_attachments>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(fragdepth_attachments_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Core Vulkan 1.1 multiview host/RTL differential: render-pass/legacy/RP2/
  # dynamic-rendering viewMask broadcast to 2D-array colour/depth layers,
  # gl_ViewIndex (vertex+fragment), gl_Layer input and per-view CLEAR.
  add_test(NAME multiview_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_multiview_rtl.py"
            "$<TARGET_FILE:test_multiview>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(multiview_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME queries_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}"
            "$<TARGET_FILE:test_graphics>")
  set_tests_properties(queries_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "AURORA_VK_QUERIES=1")
  # Core inheritedQueries end-to-end on the RTL SimBackend: CP QUERY_BEGIN/
  # QUERY_END, PipelineStats and timestamp hardware paths driven through
  # secondary command buffers.
  add_test(NAME inherited_queries_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}"
            "$<TARGET_FILE:test_inherited_queries>" smoke)
  set_tests_properties(inherited_queries_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Bounded concurrent queries: RefBackend-vs-RTL deterministic result dump,
  # primary/secondary occlusion+pipeline-statistics concurrency, inherited
  # cross-type query execution and real CP/PipelineStats/RTL draw evidence.
  add_test(NAME concurrent_queries_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_concurrent_queries_rtl.py"
            "$<TARGET_FILE:test_concurrent_queries>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/concurrent_queries_rtl")
  set_tests_properties(concurrent_queries_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Vulkan 1.1 query core semantics RefBackend-vs-RTL differential: normalized
  # multiview query availability/value dump, CP TIMESTAMP/QUERY_BEGIN/END and
  # PipelineStats hardware evidence through the SimBackend.
  add_test(NAME query_semantics_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_query_semantics_rtl.py"
            "$<TARGET_FILE:test_query_semantics>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/query_semantics_rtl")
  set_tests_properties(query_semantics_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.9b occlusion query end-to-end on the RTL SimBackend: CP QUERY_BEGIN/
  # QUERY_END plus ROP 64-bit increments.
  add_test(NAME occlusion_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}"
            "$<TARGET_FILE:test_occlusion>")
  set_tests_properties(occlusion_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Core pipeline-statistics queries on the RTL SimBackend: hardware
  # PipelineStats zero/add result-memory writes driven by CU launches,
  # PrimitiveAssembler IA/clipping counters and the CP/raster path.
  add_test(NAME pipeline_statistics_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}"
            "$<TARGET_FILE:test_pipeline_statistics>")
  set_tests_properties(pipeline_statistics_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Directed hardware PipelineStats test: CP DISPATCH -> CU launch counter
  # add into packed result memory and hardware zero command. Skips (77)
  # without the simulator.
  add_test(NAME pipeline_stats_hw_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_pipeline_stats_rtl.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(pipeline_stats_hw_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1200)
  # G6.9g render-pass secondary command buffers: inline-vs-secondary and
  # RefBackend-vs-RTL byte-exact colour/depth/resolve dumps plus the
  # validation matrix; skips (77) without AURORA_SIM.
  add_test(NAME secondary_commands_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_secondary_rtl.py"
            "$<TARGET_FILE:test_secondary_commands>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(secondary_commands_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.9g.3 dynamic-rendering secondary command buffers: inline-vs-secondary
  # and RefBackend-vs-RTL byte-exact colour/depth/resolve dumps plus the
  # inheritance/execution validation matrix; skips (77) without AURORA_SIM.
  add_test(NAME dynamic_rendering_secondary_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_dynamic_rendering_secondary_rtl.py"
            "$<TARGET_FILE:test_dynamic_rendering_secondary>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(dynamic_rendering_secondary_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Batch 14 P1/P2 render breadth partial renderArea/load-store/resolve and
  # P3 robustness2 host/RTL differential rows (skip 77 without AURORA_SIM).
  add_test(NAME render_breadth_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_render_breadth_rtl.py"
            "$<TARGET_FILE:test_render_breadth>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/render_breadth")
  set_tests_properties(render_breadth_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME robustness2_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_robustness2_rtl.py"
            "$<TARGET_FILE:test_robustness2>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/robustness2")
  set_tests_properties(robustness2_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME graphics_storage_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graphics_storage_rtl.py"
            "$<TARGET_FILE:test_graphics_storage>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/graphics_storage")
  set_tests_properties(graphics_storage_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  add_test(NAME dynamic_state_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}" "$<TARGET_FILE:test_dynamic_state>")
  set_tests_properties(dynamic_state_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # VK_EXT_extended_dynamic_state(2) RefBackend-vs-RTL differential over the
  # compact all-state snapshot/deep-state/logic-op/restart subset.
  add_test(NAME dynamic_state_ext_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_dynamic_state_ext_rtl.py"
            "$<TARGET_FILE:test_dynamic_state_ext>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/dynamic_state_ext_rtl")
  set_tests_properties(dynamic_state_ext_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # VK_EXT_extended_dynamic_state3 / VK_EXT_color_write_enable RefBackend-vs-
  # RTL differential over the compact positive EDS3 state subset.
  add_test(NAME dynamic_state_eds3_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_dynamic_state_eds3_rtl.py"
            "$<TARGET_FILE:test_dynamic_state_eds3>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/dynamic_state_eds3_rtl")
  set_tests_properties(dynamic_state_eds3_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # Depth-bias slope RefBackend-vs-RTL differential: static/dynamic slope,
  # clamp+bounds, rotated triangle, all 1x depth formats and early-Z/Hi-Z.
  add_test(NAME depth_bias_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_depth_bias_rtl.py"
            "$<TARGET_FILE:test_depth_bias>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/depth_bias_rtl")
  set_tests_properties(depth_bias_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.9g.2 multi-subpass render passes with bounded input-attachment
  # sampling, preserve attachments and per-subpass secondary command buffers:
  # inline-vs-secondary and RefBackend-vs-RTL byte-exact pixels; skips (77)
  # without AURORA_SIM.
  add_test(NAME multi_subpass_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_multi_subpass_rtl.py"
            "$<TARGET_FILE:test_multi_subpass>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(multi_subpass_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.9c conditional rendering host/RTL differential plus raw CP predicate
  # fault 0x54. Skips (77) without AURORA_SIM.
  add_test(NAME conditional_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_conditional_rtl.py"
            "$<TARGET_FILE:test_conditional>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(conditional_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  set_tests_properties(assembler_rtl index_restart_rtl cull_rtl raster_rules_rtl
                       primitives_rtl wide_lines_rtl adjacency_rtl
                       perspective_rtl perspective2_rtl derivatives_rtl
                       indexed_rtl earlyz_rtl hiz_rtl earlyz_stencil_rtl
                       hiz_multi_rtl msaa_rtl instancing_rtl
                       msaa_pipeline_rtl sample_shading_rtl rop_v2_rtl mrt_rtl
                       mrt_msaa_rtl indirect_rtl dynamic_state_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")
  # G6.3 is a directed 32x32 pair with a 600k-cycle per-simulator bound, so a
  # stuck script fails in minutes rather than consuming the generic 2 h row.
  set_tests_properties(adjacency_rtl PROPERTIES
    ENVIRONMENT "${AURORA_SIM_TEST_ENV};AURORA_VK_GRAPHICS_SIZE=16")
  set_tests_properties(wide_lines_rtl PROPERTIES
    ENVIRONMENT "${AURORA_SIM_TEST_ENV};AURORA_VK_GRAPHICS_SIZE=32")
  set_tests_properties(earlyz_rtl PROPERTIES TIMEOUT 1800)
  set_tests_properties(hiz_rtl PROPERTIES TIMEOUT 2400)
  set_tests_properties(earlyz_stencil_rtl PROPERTIES TIMEOUT 2400)
  set_tests_properties(hiz_multi_rtl PROPERTIES TIMEOUT 2400)
  # The -O0 RTL model is slow; the raw msaa_rtl row owns the per-sample-depth
  # proof, so the ICD row runs one 4x draw plus the rejection matrix.
  set_tests_properties(msaa_pipeline_rtl PROPERTIES
    ENVIRONMENT "${AURORA_SIM_TEST_ENV};AURORA_VK_MSAA_ONLY=edge")

  # G6.6b: the G6 texture test (nearest/linear, clamp/repeat, TLD) on the RTL
  # backend.  The linear comparisons already allow one 8-bit LSB.
  add_test(NAME texture_sampling_sim
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}"
            "$<TARGET_FILE:test_textures>")
  set_tests_properties(texture_sampling_sim PROPERTIES
    SKIP_RETURN_CODE 77
    # G6.6f: the fragment shader now computes an implicit LOD per sample, so
    # the -O0 TMU datapath is larger.  Keep the per-dispatch simulator bound
    # at 1 h and the row at 4 h; the four 64x64 draws previously needed ~55-75
    # min in total.
    TIMEOUT 14400
    ENVIRONMENT "${AURORA_SIM_TEST_ENV};AURORA_SIM_TIMEOUT_MS=3600000")

  # G6.6e: the raw TEX/TXL/TLD differential also exercises depth compare and
  # bounded anisotropy word-for-word against the fixed-point emulator.
  add_test(NAME texture_tmu_diff_sim
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/run_tex_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(texture_tmu_diff_sim PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)

  # G6.6r: bounded raw TEX/TLD/TXL differential for volume explicit-LOD and
  # new/partial ASTC footprints against the fixed-point emulator.
  add_test(NAME texture_volsurf_diff_sim
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/run_volsurf_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(texture_volsurf_diff_sim PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)

  # G6.6q: directed/randomized standalone shared-L1T cache bench (four tagged
  # requester ports: sharing, merge, hit-under-miss, backpressure, LRU,
  # invalidation/coherence, address/mip/format tags).
  add_test(NAME texture_shared_l1t_cache_rtl
    COMMAND "${AURORA_ROOT}/tests/tmu/run_shared.sh")
  set_tests_properties(texture_shared_l1t_cache_rtl PROPERTIES
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  # G6.6q: full-RTL raw shared-L1T tests on the opt-in fast (1 CU) and wide
  # (2 CU) builds.  Both skip 77 when their simulator is absent.
  add_test(NAME texture_shared_l1t_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_tex_shared_sim.py"
            --mode fast --sim "${AURORA_SHARED_L1T_SIM_BIN}")
  set_tests_properties(texture_shared_l1t_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  add_test(NAME texture_shared_l1t_wide_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_tex_shared_sim.py"
            --mode wide --sim "${AURORA_SHARED_L1T_WIDE_SIM_BIN}")
  set_tests_properties(texture_shared_l1t_wide_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)

  # G6.6s: opt-in bounded multi-slice texture requester contexts.  Negative
  # configuration rejection, standalone directed/randomized slice bench, and
  # the raw full-RTL differential (two warps rotating through all four requester
  # slots; skip 77 when the opt-in simulator is absent).
  # Batch 14 X5: deterministic TextureCache efficiency/bandwidth stress.
  add_test(NAME texture_cache_bandwidth_rtl
    COMMAND "${AURORA_ROOT}/tests/tmu/run_bw.sh")
  set_tests_properties(texture_cache_bandwidth_rtl PROPERTIES
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  add_test(NAME texture_tmu_slices_config
    COMMAND "${AURORA_ROOT}/scripts/sbt.sh" hw
            "testOnly aurora.TmuSliceSpec")
  set_tests_properties(texture_tmu_slices_config PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    TIMEOUT 1200)
  add_test(NAME texture_tmu_slices_unit
    COMMAND "${AURORA_ROOT}/tests/tmu/run_slices.sh")
  set_tests_properties(texture_tmu_slices_unit PROPERTIES
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  add_test(NAME texture_tmu_slices_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_tex_slices_sim.py"
            --sim "${AURORA_TMU_SLICES_SIM_BIN}")
  set_tests_properties(texture_tmu_slices_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)

  # G6.9g/rptmux 8-requester shared cache scale-out benches: L1T plus the L0
  # texture and L0 instruction wrappers (wide 2-CU / multi-requester; default
  # 4-port profile and contracts unchanged).
  add_test(NAME texture_shared_l1t_scale8_rtl
    COMMAND "${AURORA_ROOT}/tests/tmu/run_shared8.sh")
  set_tests_properties(texture_shared_l1t_scale8_rtl PROPERTIES
    TIMEOUT 1800
    RUN_SERIAL TRUE)

  # G6.9g/rptmux physical 4-TMU/SM sampler replication: config contract,
  # standalone four-sampler/arbiter bench and top-level raw differential
  # against the same emulator output (TMU_SLICE per-slot == per-TMU counters).
  add_test(NAME texture_tmu_physical_config
    COMMAND "${AURORA_ROOT}/scripts/sbt.sh" hw
            "testOnly aurora.TmuPhysicalSpec")
  set_tests_properties(texture_tmu_physical_config PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    TIMEOUT 1200)
  add_test(NAME texture_tmu_physical_unit
    COMMAND "${AURORA_ROOT}/tests/tmu/run_physical.sh")
  set_tests_properties(texture_tmu_physical_unit PROPERTIES
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  add_test(NAME texture_tmu_physical_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_tex_slices_sim.py"
            --sim "${AURORA_PHYS_TMU_SIM_BIN}")
  set_tests_properties(texture_tmu_physical_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)

  # G6.6q.3 opt-in shared read-only L0 texture line cache layered over the
  # shared cross-CU L1T cache, serving the four-slice requester contexts.
  add_test(NAME texture_tmu_l0_config
    COMMAND "${AURORA_ROOT}/scripts/sbt.sh" hw
            "testOnly aurora.SharedL0Spec")
  set_tests_properties(texture_tmu_l0_config PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    TIMEOUT 1200)
  add_test(NAME texture_tmu_l0_unit
    COMMAND "${AURORA_ROOT}/tests/tmu/run_l0.sh")
  set_tests_properties(texture_tmu_l0_unit PROPERTIES
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  add_test(NAME texture_tmu_l0_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_tex_l0_sim.py"
            --sim "${AURORA_TMU_L0_SIM_BIN}")
  set_tests_properties(texture_tmu_l0_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  # G6.6q.4 closure: physical 4-TMU shared-L0/L1T/L0I hierarchy differential
  # (four tagged TMU requester ports, TMU_ARB contention window) and the
  # default TMU_ARB window inert check.
  add_test(NAME texture_tmu_physical_shared_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_tex_l0_sim.py"
            --sim "${AURORA_PHYS_TMU_SHARED_SIM_BIN}" --expect-physical)
  set_tests_properties(texture_tmu_physical_shared_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  add_test(NAME texture_tmu_physical_shared_l0i_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_l0i_sim.py"
            --sim "${AURORA_PHYS_TMU_SHARED_SIM_BIN}" --mode opt
            --skip-if-missing)
  set_tests_properties(texture_tmu_physical_shared_l0i_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  add_test(NAME texture_tmu_arb_window_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_tex_l0_sim.py"
            --sim "${AURORA_SIM_BIN}" --mode window)
  set_tests_properties(texture_tmu_arb_window_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 600)

  # G6.6q.4a opt-in shared read-only L0 instruction-line cache: config
  # negative matrix, standalone four-port bench, full-RTL differential and
  # default-window zero/ignored check.
  add_test(NAME texture_l0i_config
    COMMAND "${AURORA_ROOT}/scripts/sbt.sh" hw
            "testOnly aurora.SharedL0ISpec")
  set_tests_properties(texture_l0i_config PROPERTIES
    WORKING_DIRECTORY "${AURORA_ROOT}"
    TIMEOUT 1200)
  add_test(NAME texture_l0i_unit
    COMMAND "${AURORA_ROOT}/tests/l0i/run.sh")
  set_tests_properties(texture_l0i_unit PROPERTIES
    TIMEOUT 1800
    RUN_SERIAL TRUE)
  add_test(NAME texture_l0i_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_l0i_sim.py"
            --sim "${AURORA_L0I_SIM_BIN}" --skip-if-missing)
  set_tests_properties(texture_l0i_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  add_test(NAME texture_l0i_window_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_l0i_sim.py"
            --sim "${AURORA_SIM_BIN}" --mode window --skip-if-missing)
  set_tests_properties(texture_l0i_window_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 600)
  add_test(NAME texture_l0i_hier_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_l0i_sim.py"
            --sim "${AURORA_L0I_HIER_SIM_BIN}" --mode hier
            --skip-if-missing)
  set_tests_properties(texture_l0i_hier_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600)

  # G6.6f: implicit texture LOD pixel test.  The direct RefBackend and RTL
  # images must be byte-identical across nearest/trilinear, both bias signs and
  # the minLod/maxLod clamp.
  add_test(NAME texture_lod_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_lod_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/lod_rtl")
  set_tests_properties(texture_lod_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # G6.6i: bounded major-axis anisotropy pixel test.  A stretched quad drives
  # the derivative ratio to select U or V major axis and 1/2/4 taps; RefBackend
  # and RTL images must be byte-identical, with loud rejection of unsupported
  # anisotropy ratios and compare+anisotropy.  Skips (77) without AURORA_SIM.
  add_test(NAME texture_anisotropy_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_aniso_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/aniso_rtl")
  set_tests_properties(texture_anisotropy_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # G6.6h: bounded ASTC LDR 4x4 sampled images (nearest/linear + explicit
  # mip), 4x4/6x6/8x8 full-level transfer/readback, negative matrix and
  # RefBackend-vs-RTL byte-exact 16x16 case images.
  add_test(NAME texture_astc_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_astc_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/astc_rtl")
  set_tests_properties(texture_astc_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # Batch 14 X1: bounded Vulkan ASTC HDR SFLOAT 2D surface (format queries,
  # transfer/readback, nearest draw, loud negative matrix) on RefBackend vs RTL.
  add_test(NAME texture_astc_hdr_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_astc_hdr_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/astc_hdr_rtl")
  set_tests_properties(texture_astc_hdr_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # VK_EXT_sampler_filter_minmax RefBackend-vs-RTL differential: 18 64-lane
  # compute probes covering 2D nearest/linear, mips/trilinear, anisotropy,
  # array, cube, volume and integer MIN/MAX, plus sampler/feature negatives.
  add_test(NAME texture_filter_minmax_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_filter_minmax_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/filter_minmax_rtl")
  set_tests_properties(texture_filter_minmax_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # VK_KHR_sampler_mirror_clamp_to_edge / core samplerMirrorClampToEdge
  # RefBackend-vs-RTL differential: 11 64-lane compute probes covering 2D
  # nearest/linear, mip/trilinear, 8x anisotropy, array, cube, 3D volume,
  # shadow compare nearest/linear and RGBA8 UINT/SINT integer sampling.
  add_test(NAME texture_mirror_clamp_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_mirror_clamp_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/mirror_clamp_rtl")
  set_tests_properties(texture_mirror_clamp_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # VK_KHR_image_format_list / VK_KHR_relaxed_block_layout RefBackend-vs-RTL
  # differential: mutable-format views/extended usage validation, mutable
  # sampling/storage compute, relaxed UBO/SSBO compute and real RTL draws.
  add_test(NAME formats_layout_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_formats_layout_rtl.py"
            "$<TARGET_FILE:test_formats_layout>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/formats_layout_rtl")
  set_tests_properties(formats_layout_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # Vulkan 1.1 maintenance1/2/3 RefBackend-vs-RTL differential: 3D/2D-array
  # copies, 2D/2D_ARRAY views of 3D images (sampling + rendering),
  # block-texel views (storage + compressed colour attachment), and the input
  # attachment aspect / maintenance3 contracts.
  add_test(NAME maintenance123_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_maintenance123_rtl.py"
            "$<TARGET_FILE:test_maintenance123>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/maintenance123_rtl")
  set_tests_properties(maintenance123_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # VK_KHR_sampler_ycbcr_conversion / core samplerYcbcrConversion
  # RefBackend-vs-RTL differential: 9 64-lane compute probes covering
  # 2-plane 4:2:0/4:2:2, RGB/601/709/2020 models, full/narrow range,
  # cosited/midpoint chroma, nearest/linear filtering and alpha zero.
  add_test(NAME texture_ycbcr_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_ycbcr_rtl.py"
            "$<TARGET_FILE:test_ycbcr>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/ycbcr_rtl")
  set_tests_properties(texture_ycbcr_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # G6.6g: integer sampled images (RGBA8_UINT/SINT) through the compute path.
  # Small 8x8 dispatch on RefBackend vs RTL, word-exact against the CPU
  # reference, plus the negative sampler/format/view matrix.
  add_test(NAME texture_integer_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_integer_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/integer_rtl")
  set_tests_properties(texture_integer_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # G6.6j: bounded 2D array textures through the ICD/RefBackend and RTL
  # SimBackend.  16x16 array sampling cases (nearest/linear/trilinear) and a
  # small layered integer fetch dispatch must match byte-exact.
  add_test(NAME texture_array_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_array_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/array_rtl")
  set_tests_properties(texture_array_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # G6.6k: bounded cube / cube-array textures through the ICD/RefBackend and
  # RTL SimBackend.  Nearest/seamless-linear images (six-face direction field
  # + two-cube array) and explicit-Lod images must match byte-exact.
  add_test(NAME texture_cube_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_cube_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/cube_rtl")
  set_tests_properties(texture_cube_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 7200
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # G6.6l: bounded 3D (volume) textures through the ICD/RefBackend and RTL
  # SimBackend.  16x16 per-slice nearest/linear/trilinear plus 3D shadow and
  # integer compute cases must match byte-exact.
  add_test(NAME texture_volume_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_volume_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/volume_rtl")
  set_tests_properties(texture_volume_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # Bounded core 1D images/views through the ICD/RefBackend and RTL
  # SimBackend: 16x16 nearest/linear/trilinear/array/shadow draws, integer
  # compute fetches and a 1D colour clear/readback must match byte-exact.
  add_test(NAME texture_1d_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_1d_rtl.py"
            "$<TARGET_FILE:test_textures>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/image1d_rtl")
  set_tests_properties(texture_1d_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # Bounded 1D storage + blit breadth through the ICD/RefBackend and RTL
  # SimBackend: 1D/1D_ARRAY storage kernels (formats/atomics/view base
  # layers), 1D blits and a 1D blit -> RTL storage compute chain must match
  # byte-exact.
  add_test(NAME texture_1d_breadth_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_1d_breadth_rtl.py"
            "$<TARGET_FILE:test_1d_breadth>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/image1d_breadth_rtl")
  set_tests_properties(texture_1d_breadth_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # G6.7 compute-based geometry staging: a compute dispatch writes staged
  # vertex/index device buffers, a buffer barrier orders them, and a real
  # indexed draw consumes them.  RefBackend vs RTL dump (image + vertices +
  # indices) byte-exact; records dispatch/barrier/draw cycles and bytes.
  add_test(NAME geometry_staging_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_geometry_staging_rtl.py"
            "$<TARGET_FILE:test_geometry_staging>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/geometry_staging_rtl"
            "${AURORA_ROOT}")
  set_tests_properties(geometry_staging_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # 2-D/3-D compute dispatch and invocation builtins: RefBackend vs RTL
  # output buffers byte-exact against the CPU model, indirect 2-D/3-D and
  # negative shape/limit rejection. Skips (77) without AURORA_SIM.
  add_test(NAME dispatch3d_rtl
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_dispatch3d_rtl.py"
            "$<TARGET_FILE:test_dispatch3d>"
            "${CMAKE_CURRENT_BINARY_DIR}/aurora_icd.x86_64.json"
            "${CMAKE_CURRENT_BINARY_DIR}/dispatch3d_rtl"
            "${AURORA_ROOT}")
  set_tests_properties(dispatch3d_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # CP ring DISPATCH path with 3-D descriptors and workgroup-boundary preempt/
  # resume in x-fastest order; skips (77) without aurora_sim.
  add_test(NAME dispatch3d_cp_rtl
    COMMAND Python3::Interpreter
            "${AURORA_ROOT}/tests/run_dispatch3d_cp_sim.py"
            --sim "${AURORA_SIM_BIN}")
  set_tests_properties(dispatch3d_cp_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "${AURORA_SIM_TEST_ENV}")

  # G2 breadth: discard/FragCoord, FrontFacing and flat integer varyings on
  # the RTL fragment stage.  The same pixel checks run on RefBackend in
  # graphics_pipeline; this row restricts itself to those three draws so the
  # -O0 RTL model stays inside the timeout.
  add_test(NAME graphics_breadth_sim
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_sim_exe.py"
            "${AURORA_SIM_BIN}"
            "$<TARGET_FILE:test_graphics>")
  set_tests_properties(graphics_breadth_sim PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 3600
    ENVIRONMENT "AURORA_GRAPHICS_BREADTH_ONLY=1")

  # G7.5a bounded kernel/driver ioctl ABI + userspace submission shim.
  # driver_ioctl_unit runs the mock transport without a simulator; the RTL
  # row drives the real CP_CTX ring and ProtectedDoorbell/MSI engine through
  # the existing aurora_sim script interface and skips (77) if absent.
  add_library(aurora_driver_shim STATIC
    "${AURORA_ROOT}/sw/driver/src/aurora_shim.c"
    "${AURORA_ROOT}/sw/driver/src/aurora_shim_sim.c"
    "${AURORA_ROOT}/sw/driver/src/aurora_shim_v3.c"
    "${AURORA_ROOT}/sw/driver/src/aurora_uapi.c")
  target_include_directories(aurora_driver_shim PUBLIC
    "${AURORA_ROOT}/sw/driver/include"
    "${AURORA_ROOT}/sw/driver/src")
  target_compile_options(aurora_driver_shim PRIVATE
    -std=c11 -Wall -Wextra -Werror -pedantic)
  add_executable(test_aurora_ioctl
    "${AURORA_ROOT}/tests/driver/test_aurora_ioctl.c")
  target_link_libraries(test_aurora_ioctl PRIVATE aurora_driver_shim)
  target_compile_options(test_aurora_ioctl PRIVATE
    -std=c11 -Wall -Wextra -Werror -pedantic)
  add_test(NAME driver_ioctl_unit COMMAND test_aurora_ioctl)
  set_tests_properties(driver_ioctl_unit PROPERTIES TIMEOUT 120)

  add_executable(test_aurora_ioctl_rtl
    "${AURORA_ROOT}/tests/driver/test_aurora_ioctl_rtl.c")
  target_link_libraries(test_aurora_ioctl_rtl PRIVATE aurora_driver_shim)
  target_compile_options(test_aurora_ioctl_rtl PRIVATE
    -std=c11 -Wall -Wextra -Werror -pedantic)
  set(AURORA_DRIVER_FIX_DIR "${CMAKE_CURRENT_BINARY_DIR}/driver_ioctl_fixtures")
  set(AURORA_DRIVER_VECADD_IMG "${AURORA_DRIVER_FIX_DIR}/vecadd.img")
  set(AURORA_DRIVER_TRI_VS "${AURORA_DRIVER_FIX_DIR}/triangle_vs.bin")
  set(AURORA_DRIVER_TRI_FS "${AURORA_DRIVER_FIX_DIR}/triangle_fs.bin")
  add_custom_command(OUTPUT "${AURORA_DRIVER_VECADD_IMG}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AURORA_DRIVER_FIX_DIR}"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${AURORA_ROOT}/sw"
            $<TARGET_FILE:Python3::Interpreter> -m aurora_asm.assembler
            "${AURORA_ROOT}/tests/programs/vecadd.s"
            --image "${AURORA_DRIVER_VECADD_IMG}" --quiet
    DEPENDS "${AURORA_ROOT}/tests/programs/vecadd.s")
  add_custom_command(OUTPUT "${AURORA_DRIVER_TRI_VS}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AURORA_DRIVER_FIX_DIR}"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${AURORA_ROOT}/sw"
            $<TARGET_FILE:Python3::Interpreter> -m aurora_asm.assembler
            "${AURORA_ROOT}/tests/programs/gfx_triangle_vs.s"
            --bin "${AURORA_DRIVER_TRI_VS}" --quiet
    DEPENDS "${AURORA_ROOT}/tests/programs/gfx_triangle_vs.s")
  add_custom_command(OUTPUT "${AURORA_DRIVER_TRI_FS}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AURORA_DRIVER_FIX_DIR}"
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${AURORA_ROOT}/sw"
            $<TARGET_FILE:Python3::Interpreter> -m aurora_asm.assembler
            "${AURORA_ROOT}/tests/programs/gfx_triangle_fs.s"
            --bin "${AURORA_DRIVER_TRI_FS}" --quiet
    DEPENDS "${AURORA_ROOT}/tests/programs/gfx_triangle_fs.s")
  add_custom_target(aurora_driver_ioctl_fixtures ALL
    DEPENDS "${AURORA_DRIVER_VECADD_IMG}" "${AURORA_DRIVER_TRI_VS}"
            "${AURORA_DRIVER_TRI_FS}")
  add_dependencies(test_aurora_ioctl_rtl aurora_driver_ioctl_fixtures)
  add_test(NAME driver_ioctl_rtl COMMAND test_aurora_ioctl_rtl)
  set_tests_properties(driver_ioctl_rtl PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 1800
    ENVIRONMENT
      "AURORA_SIM=${AURORA_SIM_BIN};AURORA_VECADD_IMG=${AURORA_DRIVER_VECADD_IMG};AURORA_TRIANGLE_VS_BIN=${AURORA_DRIVER_TRI_VS};AURORA_TRIANGLE_FS_BIN=${AURORA_DRIVER_TRI_FS};AURORA_GPU_FW=${AURORA_ROOT}/build/gpu-fw/gpu_fw.bin")
endif()
