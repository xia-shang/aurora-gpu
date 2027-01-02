// Generated from the Khronos Vulkan registry (vk.xml) and the ICD extension table.
// Keep this file as the single source of truth for extension/profile and
// entry-point metadata.
#include "extension_metadata.hpp"

#include <vulkan/vulkan.h>
#include <cstring>

namespace aurora_icd {
namespace {

const ExtensionEntry kDeviceExtensions[] = {
    {"VK_KHR_shader_float16_int8", 1},
    {"VK_KHR_external_memory", 1},
    {"VK_KHR_external_memory_fd", 1},
    {"VK_KHR_16bit_storage", 1},
    {"VK_KHR_8bit_storage", 1},
    {"VK_KHR_storage_buffer_storage_class", 1},
    {"VK_KHR_multiview", 1},
    {"VK_KHR_dedicated_allocation", 3},
    {"VK_KHR_device_group", 4},
    {"VK_KHR_maintenance1", 2},
    {"VK_KHR_maintenance2", 1},
    {"VK_KHR_maintenance3", 1},
    {"VK_KHR_bind_memory2", 1},
    {"VK_KHR_get_memory_requirements2", 1},
    {"VK_KHR_shader_float_controls", 1},
    {"VK_KHR_shader_float_controls2", 1},
    {"VK_KHR_shader_non_semantic_info", 1},
    {"VK_KHR_shader_integer_dot_product", 1},
    {"VK_KHR_timeline_semaphore", 1},
    {"VK_KHR_synchronization2", 1},
    {"VK_KHR_external_fence", 1},
    {"VK_KHR_external_fence_fd", 1},
    {"VK_KHR_external_semaphore", 1},
    {"VK_KHR_external_semaphore_fd", 1},
    {"VK_KHR_copy_commands2", 1},
    {"VK_KHR_create_renderpass2", 1},
    {"VK_KHR_depth_stencil_resolve", 1},
    {"VK_KHR_imageless_framebuffer", 1},
    {"VK_KHR_shader_subgroup_extended_types", 1},
    {"VK_KHR_shader_subgroup_rotate", 2},
    {"VK_KHR_shader_subgroup_uniform_control_flow", 1},
    {"VK_KHR_shader_maximal_reconvergence", 1},
    {"VK_KHR_draw_indirect_count", 1},
    {"VK_EXT_vertex_attribute_divisor", 3},
    {"VK_KHR_vertex_attribute_divisor", 1},
    {"VK_EXT_descriptor_indexing", 2},
    {"VK_KHR_descriptor_update_template", 1},
    {"VK_EXT_mutable_descriptor_type", 1},
    {"VK_EXT_conditional_rendering", 2},
    {"VK_EXT_depth_bias_control", 1},
    {"VK_EXT_depth_range_unrestricted", 1},
    // VK_EXT_discard_rectangles (registry 100, ratified, spec 2): static and
    // dynamic framebuffer-space discard rectangles, featureless.
    {"VK_EXT_discard_rectangles", 2},
    // VK_EXT_non_seamless_cube_map (registry 423, ratified, spec 1): per
    // sampler non-seamless cube-map filtering.
    {"VK_EXT_non_seamless_cube_map", 1},
    // VK_EXT_legacy_vertex_attributes (registry 496, ratified, spec 1):
    // unaligned/non-matching-numeric-type non-64-bit vertex attributes when
    // dynamic vertex input state is active.  Depends on
    // VK_EXT_vertex_input_dynamic_state.
    {"VK_EXT_legacy_vertex_attributes", 1},
    // VK_EXT_depth_clamp_control (registry 583, spec 1); no promoted KHR
    // alias exists in the current Khronos registry.
    {"VK_EXT_depth_clamp_control", 1},
    // VK_EXT_depth_clamp_zero_one (registry 422) and its promoted
    // VK_KHR_depth_clamp_zero_one alias (registry 605) share the same
    // VkPhysicalDeviceDepthClampZeroOneFeaturesKHR/EXT structure and rules.
    {"VK_EXT_depth_clamp_zero_one", 1},
    {"VK_KHR_depth_clamp_zero_one", 1},
    {"VK_EXT_memory_budget", 1},
    {"VK_EXT_memory_priority", 1},
    {"VK_KHR_map_memory2", 1},
    // VK_EXT_pageable_device_local_memory is intentionally NOT advertised:
    // this UMA implementation exposes one 256 MiB host-backed device-local
    // heap with no OS pageable device-local memory or host-local heap to
    // migrate to, so pageableDeviceLocalMemory / vkSetDeviceMemoryPriorityEXT
    // cannot be claimed truthfully.
    {"VK_EXT_depth_clip_control", 1},
    {"VK_EXT_depth_clip_enable", 1},
    {"VK_EXT_robustness2", 1},
    {"VK_EXT_image_robustness", 1},
    {"VK_EXT_shader_module_identifier", 1},
    {"VK_EXT_subpass_merge_feedback", 2},
    {"VK_KHR_shader_expect_assume", 1},
    {"VK_KHR_shader_relaxed_extended_instruction", 1},
    {"VK_EXT_shader_replicated_composites", 1},
    {"VK_EXT_shader_stencil_export", 1},
    {"VK_KHR_workgroup_memory_explicit_layout", 1},
    {"VK_KHR_line_rasterization", 1},
    {"VK_EXT_line_rasterization", 1},
    {"VK_KHR_global_priority", 1},
    {"VK_EXT_global_priority_query", 1},
    {"VK_EXT_global_priority", 2},
    {"VK_EXT_pipeline_robustness", 1},
    {"VK_KHR_buffer_device_address", 1},
    {"VK_KHR_variable_pointers", 1},
    {"VK_EXT_multi_draw", 1},
    {"VK_EXT_host_query_reset", 1},
    {"VK_EXT_texture_compression_astc_hdr", 1},
    {"VK_EXT_astc_decode_mode", 1},
    {"VK_EXT_image_compression_control", 1},
    {"VK_EXT_texel_buffer_alignment", 1},
    {"VK_EXT_sampler_filter_minmax", 2},
    {"VK_KHR_sampler_mirror_clamp_to_edge", 3},
    {"VK_KHR_sampler_ycbcr_conversion", 14},
    {"VK_EXT_ycbcr_2plane_444_formats", 1},
    {"VK_EXT_ycbcr_image_arrays", 1},
    {"VK_EXT_4444_formats", 1},
    {"VK_EXT_rgba10x6_formats", 1},
    {"VK_EXT_index_type_uint8", 1},
    {"VK_KHR_index_type_uint8", 1},
    {"VK_EXT_extended_dynamic_state", 1},
    {"VK_EXT_extended_dynamic_state2", 1},
    {"VK_EXT_extended_dynamic_state3", 2},
    {"VK_EXT_color_write_enable", 1},
    {"VK_EXT_vertex_input_dynamic_state", 2},
    {"VK_EXT_provoking_vertex", 1},
    {"VK_KHR_push_descriptor", 2},
    {"VK_KHR_separate_depth_stencil_layouts", 1},
    {"VK_EXT_private_data", 1},
    {"VK_EXT_pipeline_creation_cache_control", 3},
    {"VK_EXT_pipeline_creation_feedback", 1},
    {"VK_EXT_load_store_op_none", 1},
    {"VK_KHR_maintenance4", 2},
    {"VK_KHR_maintenance5", 1},
    {"VK_KHR_maintenance6", 1},
    {"VK_KHR_maintenance7", 1},
    {"VK_EXT_inline_uniform_block", 1},
    {"VK_EXT_scalar_block_layout", 1},
    {"VK_KHR_uniform_buffer_standard_layout", 1},
    {"VK_KHR_image_format_list", 1},
    {"VK_KHR_relaxed_block_layout", 1},
    {"VK_EXT_shader_demote_to_helper_invocation", 1},
    {"VK_KHR_shader_terminate_invocation", 1},
    {"VK_KHR_zero_initialize_workgroup_memory", 1},
    {"VK_KHR_shader_draw_parameters", 1},
    {"VK_KHR_driver_properties", 1},
    {"VK_KHR_shader_atomic_int64", 1},
    {"VK_KHR_spirv_1_4", 1},
    {"VK_KHR_pipeline_executable_properties", 1},
    {"VK_EXT_image_2d_view_of_3d", 1},
    {"VK_EXT_image_sliced_view_of_3d", 1},
    {"VK_EXT_image_view_min_lod", 1},
    {"VK_EXT_pipeline_protected_access", 1},
    {"VK_EXT_pipeline_properties", 1},
    {"VK_EXT_primitive_topology_list_restart", 1},
    {"VK_EXT_subgroup_size_control", 2},
    {"VK_EXT_shader_atomic_float", 1},
    {"VK_EXT_shader_atomic_float2", 1},
    {"VK_EXT_shader_viewport_index_layer", 1},
    {"VK_EXT_separate_stencil_usage", 1},
};
const ExtensionEntry kInstanceExtensions[] = {
    {"VK_KHR_get_physical_device_properties2", 2},
    {"VK_KHR_external_fence_capabilities", 1},
    {"VK_KHR_external_semaphore_capabilities", 1},
    {"VK_KHR_external_memory_capabilities", 1},
    {"VK_KHR_device_group_creation", 1},
};

const char* const kHiddenBelow12[] = {
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_synchronization2",
    "VK_KHR_copy_commands2",
    "VK_KHR_index_type_uint8",
    "VK_KHR_maintenance4",
    "VK_KHR_shader_terminate_invocation",
    "VK_KHR_zero_initialize_workgroup_memory",
};

struct DepAtom {
    const char* name;
    uint32_t api_version;  // nonzero for core version atoms
    bool instance_extension;
};
struct DepTerm {
    uint32_t first_atom;
    uint32_t atom_count;
};
struct DepExtension {
    const char* name;
    uint32_t first_term;
    uint32_t term_count;
};

const DepAtom kDepAtoms[] = {
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_KHR_maintenance3", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_KHR_maintenance1", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_KHR_storage_buffer_storage_class", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_KHR_storage_buffer_storage_class", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_KHR_device_group", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_memory_requirements2", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_device_group_creation", 0u, true},
    {"VK_KHR_external_fence_capabilities", 0u, true},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_external_fence", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_external_memory_capabilities", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_external_memory", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_external_semaphore_capabilities", 0u, true},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_external_semaphore", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_KHR_maintenance2", 0u, false},
    {"VK_KHR_image_format_list", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_image_format_list", 0u, false},
    {"VK_VERSION_1_2", 0x00402000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_maintenance1", 0u, false},
    {"VK_KHR_bind_memory2", 0u, false},
    {"VK_KHR_get_memory_requirements2", 0u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_KHR_create_renderpass2", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_create_renderpass2", 0u, false},
    {"VK_VERSION_1_2", 0x00402000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_KHR_storage_buffer_storage_class", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_KHR_spirv_1_4: (VK_VERSION_1_1 AND VK_KHR_shader_float_controls) OR (VK_VERSION_1_2)
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_shader_float_controls", 0u, false},
    {"VK_VERSION_1_2", 0x00402000u, false},
    // VK_EXT_pipeline_protected_access: (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_primitive_topology_list_restart: (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_shader_atomic_float: (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_shader_atomic_float2: VK_EXT_shader_atomic_float
    {"VK_EXT_shader_atomic_float", 0u, false},
    // VK_EXT_ycbcr_2plane_444_formats: (VK_KHR_sampler_ycbcr_conversion) OR (VK_VERSION_1_1)
    {"VK_KHR_sampler_ycbcr_conversion", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_vertex_input_dynamic_state: (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_4444_formats: (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_rgba10x6_formats: (VK_KHR_sampler_ycbcr_conversion) OR (VK_VERSION_1_1)
    {"VK_KHR_sampler_ycbcr_conversion", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_texel_buffer_alignment: (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_pipeline_robustness: (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_image_sliced_view_of_3d: (VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_maintenance1", 0u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_mutable_descriptor_type: (VK_KHR_maintenance3) OR (VK_VERSION_1_1)
    {"VK_KHR_maintenance3", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_image_2d_view_of_3d: (VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_maintenance1", 0u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_KHR_shader_subgroup_uniform_control_flow: VK_VERSION_1_1
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_shader_module_identifier:
    // (((VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)) AND
    //  (VK_EXT_pipeline_creation_cache_control)) OR (VK_VERSION_1_3)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_EXT_pipeline_creation_cache_control", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_EXT_pipeline_creation_cache_control", 0u, false},
    {"VK_VERSION_1_3", 0x00403000u, false},
    // VK_KHR_shader_maximal_reconvergence: VK_VERSION_1_1
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_subpass_merge_feedback:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_KHR_shader_expect_assume:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_image_view_min_lod:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_KHR_workgroup_memory_explicit_layout:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_global_priority_query:
    // VK_EXT_global_priority AND ((VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1))
    {"VK_EXT_global_priority", 0u, false},
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_EXT_global_priority", 0u, false},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_KHR_maintenance6: VK_VERSION_1_1
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_memory_priority: (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_image_compression_control:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_KHR_shader_relaxed_extended_instruction:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_EXT_shader_replicated_composites:
    // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_get_physical_device_properties2", 0u, true},
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_KHR_shader_float_controls2:
    // VK_VERSION_1_1 AND VK_KHR_shader_float_controls
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_shader_float_controls", 0u, false},
    // VK_KHR_maintenance7: VK_VERSION_1_1
    {"VK_VERSION_1_1", 0x00401000u, false},
    // VK_KHR_maintenance5: (VK_VERSION_1_1 AND VK_KHR_dynamic_rendering) OR
    // VK_VERSION_1_3
    {"VK_VERSION_1_1", 0x00401000u, false},
    {"VK_KHR_dynamic_rendering", 0u, false},
    {"VK_VERSION_1_3", 0x00403000u, false},
    // VK_EXT_legacy_vertex_attributes: VK_EXT_vertex_input_dynamic_state
    {"VK_EXT_vertex_input_dynamic_state", 0u, false},
};
const DepTerm kDepTerms[] = {
    {0, 1},  // VK_KHR_get_physical_device_properties2
    {1, 1},  // VK_VERSION_1_1
    {2, 1},  // VK_KHR_get_physical_device_properties2
    {3, 1},  // VK_VERSION_1_1
    {4, 2},  // VK_KHR_get_physical_device_properties2 AND VK_KHR_maintenance3
    {6, 1},  // VK_VERSION_1_1
    {7, 1},  // VK_KHR_get_physical_device_properties2
    {8, 1},  // VK_VERSION_1_1
    {9, 1},  // VK_KHR_get_physical_device_properties2
    {10, 1},  // VK_VERSION_1_1
    {11, 1},  // VK_KHR_get_physical_device_properties2
    {12, 1},  // VK_VERSION_1_1
    {13, 1},  // VK_KHR_get_physical_device_properties2
    {14, 1},  // VK_VERSION_1_1
    {15, 1},  // VK_KHR_get_physical_device_properties2
    {16, 1},  // VK_VERSION_1_1
    {17, 2},  // VK_KHR_get_physical_device_properties2 AND VK_KHR_maintenance1
    {19, 1},  // VK_VERSION_1_1
    {20, 1},  // VK_KHR_get_physical_device_properties2
    {21, 1},  // VK_VERSION_1_1
    {22, 1},  // VK_KHR_get_physical_device_properties2
    {23, 1},  // VK_VERSION_1_1
    {24, 1},  // VK_KHR_get_physical_device_properties2
    {25, 1},  // VK_VERSION_1_1
    {26, 1},  // VK_KHR_get_physical_device_properties2
    {27, 1},  // VK_VERSION_1_1
    {28, 1},  // VK_KHR_get_physical_device_properties2
    {29, 1},  // VK_VERSION_1_1
    {30, 1},  // VK_KHR_get_physical_device_properties2
    {31, 1},  // VK_VERSION_1_1
    {32, 1},  // VK_KHR_get_physical_device_properties2
    {33, 1},  // VK_VERSION_1_1
    {34, 1},  // VK_KHR_get_physical_device_properties2
    {35, 1},  // VK_VERSION_1_1
    {36, 1},  // VK_KHR_get_physical_device_properties2
    {37, 1},  // VK_VERSION_1_1
    {38, 1},  // VK_KHR_get_physical_device_properties2
    {39, 1},  // VK_VERSION_1_1
    {40, 2},  // VK_KHR_get_physical_device_properties2 AND VK_KHR_storage_buffer_storage_class
    {42, 1},  // VK_VERSION_1_1
    {43, 2},  // VK_KHR_get_physical_device_properties2 AND VK_KHR_storage_buffer_storage_class
    {45, 1},  // VK_VERSION_1_1
    {46, 2},  // VK_KHR_get_physical_device_properties2 AND VK_KHR_device_group
    {48, 1},  // VK_VERSION_1_1
    {49, 1},  // VK_KHR_get_physical_device_properties2
    {50, 1},  // VK_VERSION_1_1
    {51, 1},  // VK_KHR_get_physical_device_properties2
    {52, 1},  // VK_VERSION_1_1
    {53, 1},  // VK_KHR_get_memory_requirements2
    {54, 1},  // VK_VERSION_1_1
    {55, 1},  // VK_KHR_device_group_creation
    {56, 1},  // VK_KHR_external_fence_capabilities
    {57, 1},  // VK_KHR_get_physical_device_properties2
    {58, 1},  // VK_VERSION_1_1
    {59, 1},  // VK_KHR_external_fence
    {60, 1},  // VK_VERSION_1_1
    {61, 1},  // VK_KHR_external_memory_capabilities
    {62, 1},  // VK_VERSION_1_1
    {63, 1},  // VK_KHR_get_physical_device_properties2
    {64, 1},  // VK_VERSION_1_1
    {65, 1},  // VK_KHR_external_memory
    {66, 1},  // VK_VERSION_1_1
    {67, 1},  // VK_KHR_external_semaphore_capabilities
    {68, 1},  // VK_KHR_get_physical_device_properties2
    {69, 1},  // VK_VERSION_1_1
    {70, 1},  // VK_KHR_external_semaphore
    {71, 1},  // VK_VERSION_1_1
    {72, 3},  // VK_KHR_get_physical_device_properties2 AND VK_KHR_maintenance2 AND VK_KHR_image_format_list
    {75, 2},  // VK_VERSION_1_1 AND VK_KHR_image_format_list
    {77, 1},  // VK_VERSION_1_2
    {78, 1},  // VK_KHR_get_physical_device_properties2
    {79, 1},  // VK_VERSION_1_1
    {80, 1},  // VK_KHR_get_physical_device_properties2
    {81, 1},  // VK_VERSION_1_1
    {82, 1},  // VK_VERSION_1_1
    {83, 1},  // VK_KHR_get_physical_device_properties2
    {84, 1},  // VK_VERSION_1_1
    {85, 1},  // VK_KHR_get_physical_device_properties2
    {86, 1},  // VK_VERSION_1_1
    {87, 4},  // VK_KHR_maintenance1 AND VK_KHR_bind_memory2 AND VK_KHR_get_memory_requirements2 AND VK_KHR_get_physical_device_properties2
    {91, 1},  // VK_VERSION_1_1
    {92, 2},  // VK_KHR_get_physical_device_properties2 AND VK_KHR_create_renderpass2
    {94, 2},  // VK_VERSION_1_1 AND VK_KHR_create_renderpass2
    {96, 1},  // VK_VERSION_1_2
    {97, 1},  // VK_KHR_get_physical_device_properties2
    {98, 1},  // VK_VERSION_1_1
    {99, 1},  // VK_KHR_get_physical_device_properties2
    {100, 1},  // VK_VERSION_1_1
    {101, 1},  // VK_KHR_get_physical_device_properties2
    {102, 1},  // VK_VERSION_1_1
    {103, 1},  // VK_VERSION_1_1
    {104, 1},  // VK_KHR_get_physical_device_properties2
    {105, 1},  // VK_VERSION_1_1
    {106, 1},  // VK_KHR_get_physical_device_properties2
    {107, 1},  // VK_VERSION_1_1
    {108, 1},  // VK_KHR_get_physical_device_properties2
    {109, 1},  // VK_VERSION_1_1
    {110, 1},  // VK_KHR_get_physical_device_properties2
    {111, 1},  // VK_VERSION_1_1
    {112, 2},  // VK_KHR_get_physical_device_properties2 AND VK_KHR_storage_buffer_storage_class
    {114, 1},  // VK_VERSION_1_1
    {115, 1},  // VK_KHR_get_physical_device_properties2
    {116, 1},  // VK_VERSION_1_1
    {117, 2},  // VK_VERSION_1_1 AND VK_KHR_shader_float_controls
    {119, 1},  // VK_VERSION_1_2
    {121, 1},  // VK_VERSION_1_1
    {122, 1},  // VK_KHR_get_physical_device_properties2
    {122, 1},  // VK_KHR_get_physical_device_properties2
    {123, 1},  // VK_VERSION_1_1
    {124, 1},  // VK_KHR_get_physical_device_properties2
    {125, 1},  // VK_VERSION_1_1
    {126, 1},  // VK_EXT_shader_atomic_float
    {127, 1},  // VK_KHR_sampler_ycbcr_conversion
    {128, 1},  // VK_VERSION_1_1
    {129, 1},  // VK_KHR_get_physical_device_properties2
    {130, 1},  // VK_VERSION_1_1
    {131, 1},  // VK_KHR_get_physical_device_properties2
    {132, 1},  // VK_VERSION_1_1
    {133, 1},  // VK_KHR_sampler_ycbcr_conversion
    {134, 1},  // VK_VERSION_1_1
    {135, 1},  // VK_KHR_get_physical_device_properties2
    {136, 1},  // VK_VERSION_1_1
    {137, 1},  // VK_KHR_get_physical_device_properties2
    {138, 1},  // VK_VERSION_1_1
    {139, 2},  // VK_KHR_maintenance1 AND VK_KHR_get_physical_device_properties2
    {141, 1},  // VK_VERSION_1_1
    {142, 1},  // VK_KHR_maintenance3
    {143, 1},  // VK_VERSION_1_1
    {144, 2},  // VK_KHR_maintenance1 AND VK_KHR_get_physical_device_properties2
    {146, 1},  // VK_VERSION_1_1
    {147, 1},  // VK_VERSION_1_1
    {148, 2},  // VK_KHR_get_physical_device_properties2 AND VK_EXT_pipeline_creation_cache_control
    {150, 2},  // VK_VERSION_1_1 AND VK_EXT_pipeline_creation_cache_control
    {152, 1},  // VK_VERSION_1_3
    {153, 1},  // VK_VERSION_1_1
    {154, 1},  // VK_KHR_get_physical_device_properties2
    {155, 1},  // VK_VERSION_1_1
    {156, 1},  // VK_KHR_get_physical_device_properties2
    {157, 1},  // VK_VERSION_1_1
    {158, 1},  // VK_KHR_get_physical_device_properties2
    {159, 1},  // VK_VERSION_1_1
    {160, 1},  // VK_KHR_get_physical_device_properties2
    {161, 1},  // VK_VERSION_1_1
    {162, 2},  // VK_EXT_global_priority AND VK_KHR_get_physical_device_properties2
    {164, 2},  // VK_EXT_global_priority AND VK_VERSION_1_1
    {82, 1},  // VK_EXT_subgroup_size_control: VK_VERSION_1_1
    {166, 1},  // VK_KHR_maintenance6: VK_VERSION_1_1
    {167, 1},  // VK_EXT_memory_priority: VK_KHR_get_physical_device_properties2
    {168, 1},  // VK_EXT_memory_priority: VK_VERSION_1_1
    {169, 1},  // VK_EXT_image_compression_control: VK_KHR_get_physical_device_properties2
    {170, 1},  // VK_EXT_image_compression_control: VK_VERSION_1_1
    {171, 1},  // VK_KHR_shader_relaxed_extended_instruction: VK_KHR_get_physical_device_properties2
    {172, 1},  // VK_KHR_shader_relaxed_extended_instruction: VK_VERSION_1_1
    {173, 1},  // VK_EXT_shader_replicated_composites: VK_KHR_get_physical_device_properties2
    {174, 1},  // VK_EXT_shader_replicated_composites: VK_VERSION_1_1
    {175, 2},  // VK_KHR_shader_float_controls2: VK_VERSION_1_1 AND VK_KHR_shader_float_controls
    {177, 1},  // VK_KHR_maintenance7: VK_VERSION_1_1
    {178, 2},  // VK_KHR_maintenance5: VK_VERSION_1_1 AND VK_KHR_dynamic_rendering
    {180, 1},  // VK_KHR_maintenance5: VK_VERSION_1_3
    {181, 1},  // VK_EXT_legacy_vertex_attributes: VK_EXT_vertex_input_dynamic_state
};
const DepExtension kDepExtensions[] = {
    {"VK_EXT_color_write_enable", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_conditional_rendering", 2, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_depth_bias_control", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_memory_budget", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_depth_clip_control", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_depth_clip_enable", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_depth_clamp_control", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_depth_clamp_zero_one", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_depth_clamp_zero_one", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_discard_rectangles", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_non_seamless_cube_map", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_legacy_vertex_attributes", 159, 1},  // VK_EXT_vertex_input_dynamic_state
    {"VK_EXT_descriptor_indexing", 4, 2},  // (VK_KHR_get_physical_device_properties2 & VK_KHR_maintenance3) OR (VK_VERSION_1_1)
    {"VK_EXT_extended_dynamic_state", 6, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_extended_dynamic_state2", 8, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_extended_dynamic_state3", 10, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_host_query_reset", 12, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_index_type_uint8", 14, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_inline_uniform_block", 16, 2},  // (VK_KHR_get_physical_device_properties2 & VK_KHR_maintenance1) OR (VK_VERSION_1_1)
    {"VK_EXT_multi_draw", 18, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_pipeline_creation_cache_control", 20, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_private_data", 22, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_provoking_vertex", 24, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_robustness2", 26, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_image_robustness", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_sampler_filter_minmax", 28, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_scalar_block_layout", 30, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_shader_demote_to_helper_invocation", 32, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_texture_compression_astc_hdr", 34, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_vertex_attribute_divisor", 36, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_vertex_attribute_divisor", 36, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_16bit_storage", 38, 2},  // (VK_KHR_get_physical_device_properties2 & VK_KHR_storage_buffer_storage_class) OR (VK_VERSION_1_1)
    {"VK_KHR_8bit_storage", 40, 2},  // (VK_KHR_get_physical_device_properties2 & VK_KHR_storage_buffer_storage_class) OR (VK_VERSION_1_1)
    {"VK_KHR_buffer_device_address", 42, 2},  // (VK_KHR_get_physical_device_properties2 & VK_KHR_device_group) OR (VK_VERSION_1_1)
    {"VK_KHR_copy_commands2", 46, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_dedicated_allocation", 48, 2},  // (VK_KHR_get_memory_requirements2) OR (VK_VERSION_1_1)
    {"VK_KHR_device_group", 50, 1},  // (VK_KHR_device_group_creation)
    {"VK_KHR_external_fence", 51, 1},  // (VK_KHR_external_fence_capabilities)
    {"VK_KHR_external_fence_capabilities", 52, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_external_fence_fd", 54, 2},  // (VK_KHR_external_fence) OR (VK_VERSION_1_1)
    {"VK_KHR_external_memory", 56, 2},  // (VK_KHR_external_memory_capabilities) OR (VK_VERSION_1_1)
    {"VK_KHR_external_memory_capabilities", 58, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_external_memory_fd", 60, 2},  // (VK_KHR_external_memory) OR (VK_VERSION_1_1)
    {"VK_KHR_external_semaphore", 62, 1},  // (VK_KHR_external_semaphore_capabilities)
    {"VK_KHR_external_semaphore_capabilities", 63, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_external_semaphore_fd", 65, 2},  // (VK_KHR_external_semaphore) OR (VK_VERSION_1_1)
    {"VK_KHR_imageless_framebuffer", 67, 3},  // (VK_KHR_get_physical_device_properties2 & VK_KHR_maintenance2 & VK_KHR_image_format_list) OR (VK_VERSION_1_1 & VK_KHR_image_format_list) OR (VK_VERSION_1_2)
    {"VK_KHR_index_type_uint8", 70, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_maintenance3", 72, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_maintenance4", 74, 1},  // (VK_VERSION_1_1)
    {"VK_KHR_multiview", 75, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_push_descriptor", 77, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_sampler_ycbcr_conversion", 79, 2},  // (VK_KHR_maintenance1 & VK_KHR_bind_memory2 & VK_KHR_get_memory_requirements2 & VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_separate_depth_stencil_layouts", 81, 3},  // (VK_KHR_get_physical_device_properties2 & VK_KHR_create_renderpass2) OR (VK_VERSION_1_1 & VK_KHR_create_renderpass2) OR (VK_VERSION_1_2)
    {"VK_KHR_shader_float16_int8", 84, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_shader_float_controls", 86, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_shader_integer_dot_product", 88, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_shader_subgroup_extended_types", 90, 1},  // (VK_VERSION_1_1)
    {"VK_KHR_shader_terminate_invocation", 91, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_synchronization2", 93, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_timeline_semaphore", 95, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_uniform_buffer_standard_layout", 97, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_variable_pointers", 99, 2},  // (VK_KHR_get_physical_device_properties2 & VK_KHR_storage_buffer_storage_class) OR (VK_VERSION_1_1)
    {"VK_KHR_zero_initialize_workgroup_memory", 101, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_driver_properties", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_shader_atomic_int64", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_spirv_1_4", 103, 2},  // (VK_VERSION_1_1 AND VK_KHR_shader_float_controls) OR (VK_VERSION_1_2)
    {"VK_EXT_pipeline_protected_access", 105, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_pipeline_properties", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_pipeline_executable_properties", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_primitive_topology_list_restart", 107, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_shader_atomic_float", 109, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_shader_atomic_float2", 111, 1},  // VK_EXT_shader_atomic_float
    {"VK_EXT_ycbcr_2plane_444_formats", 112, 2},  // (VK_KHR_sampler_ycbcr_conversion) OR (VK_VERSION_1_1)
    {"VK_EXT_ycbcr_image_arrays", 112, 2},  // (VK_KHR_sampler_ycbcr_conversion) OR (VK_VERSION_1_1)
    {"VK_EXT_vertex_input_dynamic_state", 114, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_4444_formats", 116, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_rgba10x6_formats", 118, 2},  // (VK_KHR_sampler_ycbcr_conversion) OR (VK_VERSION_1_1)
    {"VK_EXT_texel_buffer_alignment", 120, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_pipeline_robustness", 122, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_image_sliced_view_of_3d", 124, 2},  // (VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_mutable_descriptor_type", 126, 2},  // (VK_KHR_maintenance3) OR (VK_VERSION_1_1)
    {"VK_EXT_image_2d_view_of_3d", 128, 2},  // (VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_shader_subgroup_uniform_control_flow", 130, 1},  // (VK_VERSION_1_1)
    {"VK_EXT_shader_module_identifier", 131, 3},  // ((VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)) AND (VK_EXT_pipeline_creation_cache_control) OR (VK_VERSION_1_3)
    {"VK_EXT_subgroup_size_control", 145, 1},  // VK_VERSION_1_1
    {"VK_KHR_shader_maximal_reconvergence", 134, 1},  // (VK_VERSION_1_1)
    {"VK_EXT_subpass_merge_feedback", 135, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_shader_expect_assume", 137, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_image_view_min_lod", 139, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_workgroup_memory_explicit_layout", 141, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_line_rasterization", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_line_rasterization", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_global_priority", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_global_priority_query", 143, 2},  // VK_EXT_global_priority AND ((VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1))
    {"VK_EXT_astc_decode_mode", 0, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_maintenance6", 146, 1},  // VK_VERSION_1_1
    {"VK_EXT_memory_priority", 147, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_image_compression_control", 149, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_shader_relaxed_extended_instruction", 151, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_EXT_shader_replicated_composites", 153, 2},  // (VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)
    {"VK_KHR_shader_float_controls2", 155, 1},  // VK_VERSION_1_1 AND VK_KHR_shader_float_controls
    {"VK_KHR_maintenance7", 156, 1},  // VK_VERSION_1_1
    {"VK_KHR_maintenance5", 157, 2},  // (VK_VERSION_1_1 AND VK_KHR_dynamic_rendering) OR VK_VERSION_1_3
};

struct CommandEntry {
    const char* name;
    uint32_t core_version;  // 0 for extension-only commands
    const char* const* extension_owners;
    const bool* extension_is_instance;
    uint32_t extension_owner_count;
};

const char* const kOwners_6[] = {"VK_KHR_bind_memory2"};
const bool kOwnerIsInstance_6[] = {false};
const char* const kOwners_9[] = {"VK_KHR_bind_memory2"};
const bool kOwnerIsInstance_9[] = {false};
const char* const kOwners_10[] = {"VK_EXT_conditional_rendering"};
const bool kOwnerIsInstance_10[] = {false};
const char* const kOwners_20[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_20[] = {false, false};
const char* const kOwners_23[] = {"VK_KHR_copy_commands2"};
const bool kOwnerIsInstance_23[] = {false};
const char* const kOwners_29[] = {"VK_KHR_copy_commands2"};
const bool kOwnerIsInstance_29[] = {false};
const char* const kOwners_32[] = {"VK_KHR_copy_commands2"};
const bool kOwnerIsInstance_32[] = {false};
const char* const kOwners_35[] = {"VK_KHR_copy_commands2"};
const bool kOwnerIsInstance_35[] = {false};
const char* const kOwners_38[] = {"VK_KHR_copy_commands2"};
const bool kOwnerIsInstance_38[] = {false};
const char* const kOwners_42[] = {"VK_KHR_device_group"};
const bool kOwnerIsInstance_42[] = {false};
const char* const kOwners_48[] = {"VK_KHR_draw_indirect_count"};
const bool kOwnerIsInstance_48[] = {false};
const char* const kOwners_51[] = {"VK_KHR_draw_indirect_count"};
const bool kOwnerIsInstance_51[] = {false};
const char* const kOwners_52[] = {"VK_EXT_multi_draw"};
const bool kOwnerIsInstance_52[] = {false};
const char* const kOwners_53[] = {"VK_EXT_multi_draw"};
const bool kOwnerIsInstance_53[] = {false};
const char* const kOwners_54[] = {"VK_EXT_conditional_rendering"};
const bool kOwnerIsInstance_54[] = {false};
const char* const kOwners_65[] = {"VK_KHR_synchronization2"};
const bool kOwnerIsInstance_65[] = {false};
const char* const kOwners_67[] = {"VK_KHR_push_descriptor"};
const bool kOwnerIsInstance_67[] = {false};
const char* const kOwners_68[] = {"VK_KHR_push_descriptor", "VK_KHR_descriptor_update_template"};
const bool kOwnerIsInstance_68[] = {false, false};
const char* const kOwners_71[] = {"VK_KHR_synchronization2"};
const bool kOwnerIsInstance_71[] = {false};
const char* const kOwners_75[] = {"VK_KHR_copy_commands2"};
const bool kOwnerIsInstance_75[] = {false};
const char* const kOwners_76[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_76[] = {false, false};
const char* const kOwners_77[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_77[] = {false, false};
const char* const kOwners_79[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_79[] = {false, false};
const char* const kOwners_80[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_80[] = {false, false};
const char* const kOwners_81[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_81[] = {false, false};
const char* const kOwners_82[] = {"VK_EXT_color_write_enable"};
const bool kOwnerIsInstance_82[] = {false};
const char* const kOwners_83[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_83[] = {false, false};
const char* const kOwners_84[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_84[] = {false, false};
const char* const kOwners_86[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_86[] = {false, false};
const char* const kOwners_89[] = {"VK_EXT_extended_dynamic_state2", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_89[] = {false, false};
const char* const kOwners_92[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_92[] = {false, false};
const char* const kOwners_93[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_93[] = {false, false};
const char* const kOwners_94[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_94[] = {false, false};
const char* const kOwners_95[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_95[] = {false, false};
const char* const kOwners_97[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_97[] = {false, false};
const char* const kOwners_99[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_99[] = {false, false};
const char* const kOwners_101[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_101[] = {false, false};
const char* const kOwners_103[] = {"VK_KHR_device_group"};
const bool kOwnerIsInstance_103[] = {false};
const char* const kOwners_106[] = {"VK_KHR_synchronization2"};
const bool kOwnerIsInstance_106[] = {false};
const char* const kOwners_107[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_107[] = {false, false};
const char* const kOwners_109[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_109[] = {false, false};
const char* const kOwners_110[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_110[] = {false, false};
const char* const kOwners_111[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_111[] = {false, false};
const char* const kOwners_113[] = {"VK_EXT_extended_dynamic_state2", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_113[] = {false, false};
const char* const kOwners_114[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_114[] = {false, false};
const char* const kOwners_115[] = {"VK_EXT_extended_dynamic_state2", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_115[] = {false, false};
const char* const kOwners_116[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_116[] = {false, false};
const char* const kOwners_118[] = {"VK_EXT_extended_dynamic_state2", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_118[] = {false, false};
const char* const kOwners_120[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_120[] = {false, false};
const char* const kOwners_121[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_121[] = {false, false};
const char* const kOwners_122[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_122[] = {false, false};
const char* const kOwners_123[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_123[] = {false, false};
const char* const kOwners_125[] = {"VK_EXT_extended_dynamic_state2", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_125[] = {false, false};
const char* const kOwners_126[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_126[] = {false, false};
const char* const kOwners_127[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_127[] = {false, false};
const char* const kOwners_130[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_130[] = {false, false};
const char* const kOwners_133[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_133[] = {false, false};
const char* const kOwners_136[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_136[] = {false, false};
const char* const kOwners_138[] = {"VK_EXT_extended_dynamic_state3", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_138[] = {false, false};
const char* const kOwners_141[] = {"VK_EXT_extended_dynamic_state", "VK_EXT_shader_object"};
const bool kOwnerIsInstance_141[] = {false, false};
const char* const kOwners_145[] = {"VK_KHR_synchronization2"};
const bool kOwnerIsInstance_145[] = {false};
const char* const kOwners_148[] = {"VK_KHR_synchronization2"};
const bool kOwnerIsInstance_148[] = {false};
const char* const kOwners_156[] = {"VK_KHR_descriptor_update_template"};
const bool kOwnerIsInstance_156[] = {false};
const char* const kOwners_167[] = {"VK_EXT_private_data"};
const bool kOwnerIsInstance_167[] = {false};
const char* const kOwners_173[] = {"VK_KHR_sampler_ycbcr_conversion"};
const bool kOwnerIsInstance_173[] = {false};
const char* const kOwners_182[] = {"VK_KHR_descriptor_update_template"};
const bool kOwnerIsInstance_182[] = {false};
const char* const kOwners_194[] = {"VK_EXT_private_data"};
const bool kOwnerIsInstance_194[] = {false};
const char* const kOwners_199[] = {"VK_KHR_sampler_ycbcr_conversion"};
const bool kOwnerIsInstance_199[] = {false};
const char* const kOwners_207[] = {"VK_KHR_device_group_creation"};
const bool kOwnerIsInstance_207[] = {true};
const char* const kOwners_214[] = {"VK_KHR_buffer_device_address"};
const bool kOwnerIsInstance_214[] = {false};
const char* const kOwners_217[] = {"VK_KHR_get_memory_requirements2"};
const bool kOwnerIsInstance_217[] = {false};
const char* const kOwners_219[] = {"VK_KHR_buffer_device_address"};
const bool kOwnerIsInstance_219[] = {false};
const char* const kOwners_221[] = {"VK_KHR_maintenance3"};
const bool kOwnerIsInstance_221[] = {false};
const char* const kOwners_223[] = {"VK_KHR_maintenance4"};
const bool kOwnerIsInstance_223[] = {false};
const char* const kOwners_225[] = {"VK_KHR_device_group"};
const bool kOwnerIsInstance_225[] = {false};
const char* const kOwners_227[] = {"VK_KHR_maintenance4"};
const bool kOwnerIsInstance_227[] = {false};
const char* const kOwners_229[] = {"VK_KHR_maintenance4"};
const bool kOwnerIsInstance_229[] = {false};
const char* const kOwners_232[] = {"VK_KHR_buffer_device_address"};
const bool kOwnerIsInstance_232[] = {false};
const char* const kOwners_237[] = {"VK_KHR_external_fence_fd"};
const bool kOwnerIsInstance_237[] = {false};
const char* const kOwners_241[] = {"VK_KHR_get_memory_requirements2"};
const bool kOwnerIsInstance_241[] = {false};
const char* const kOwners_244[] = {"VK_KHR_get_memory_requirements2"};
const bool kOwnerIsInstance_244[] = {false};
const char* const kOwners_246[] = {"VK_KHR_external_memory_fd"};
const bool kOwnerIsInstance_246[] = {false};
const char* const kOwners_247[] = {"VK_KHR_external_memory_fd"};
const bool kOwnerIsInstance_247[] = {false};
const char* const kOwners_250[] = {"VK_KHR_external_memory_capabilities"};
const bool kOwnerIsInstance_250[] = {true};
const char* const kOwners_252[] = {"VK_KHR_external_fence_capabilities"};
const bool kOwnerIsInstance_252[] = {true};
const char* const kOwners_254[] = {"VK_KHR_external_semaphore_capabilities"};
const bool kOwnerIsInstance_254[] = {true};
const char* const kOwners_257[] = {"VK_KHR_get_physical_device_properties2"};
const bool kOwnerIsInstance_257[] = {true};
const char* const kOwners_260[] = {"VK_KHR_get_physical_device_properties2"};
const bool kOwnerIsInstance_260[] = {true};
const char* const kOwners_263[] = {"VK_KHR_get_physical_device_properties2"};
const bool kOwnerIsInstance_263[] = {true};
const char* const kOwners_266[] = {"VK_KHR_get_physical_device_properties2"};
const bool kOwnerIsInstance_266[] = {true};
const char* const kOwners_269[] = {"VK_KHR_get_physical_device_properties2"};
const bool kOwnerIsInstance_269[] = {true};
const char* const kOwners_272[] = {"VK_KHR_get_physical_device_properties2"};
const bool kOwnerIsInstance_272[] = {true};
const char* const kOwners_275[] = {"VK_KHR_get_physical_device_properties2"};
const bool kOwnerIsInstance_275[] = {true};
const char* const kOwners_279[] = {"VK_EXT_private_data"};
const bool kOwnerIsInstance_279[] = {false};
const char* const kOwners_283[] = {"VK_KHR_timeline_semaphore"};
const bool kOwnerIsInstance_283[] = {false};
const char* const kOwners_284[] = {"VK_KHR_external_semaphore_fd"};
const bool kOwnerIsInstance_284[] = {false};
const char* const kOwners_285[] = {"VK_KHR_external_fence_fd"};
const bool kOwnerIsInstance_285[] = {false};
const char* const kOwners_286[] = {"VK_KHR_external_semaphore_fd"};
const bool kOwnerIsInstance_286[] = {false};
const char* const kOwners_293[] = {"VK_KHR_synchronization2"};
const bool kOwnerIsInstance_293[] = {false};
const char* const kOwners_301[] = {"VK_EXT_host_query_reset"};
const bool kOwnerIsInstance_301[] = {false};
const char* const kOwners_304[] = {"VK_EXT_private_data"};
const bool kOwnerIsInstance_304[] = {false};
const char* const kOwners_306[] = {"VK_KHR_timeline_semaphore"};
const bool kOwnerIsInstance_306[] = {false};
const char* const kOwners_308[] = {"VK_KHR_maintenance1"};
const bool kOwnerIsInstance_308[] = {false};
const char* const kOwners_311[] = {"VK_KHR_descriptor_update_template"};
const bool kOwnerIsInstance_311[] = {false};
const char* const kOwners_315[] = {"VK_KHR_timeline_semaphore"};
const bool kOwnerIsInstance_315[] = {false};
const char* const kOwners_316[] = {"VK_KHR_create_renderpass2"};
const bool kOwnerIsInstance_316[] = {false};
const char* const kOwners_317[] = {"VK_EXT_vertex_input_dynamic_state"};
const bool kOwnerIsInstance_317[] = {false};
const char* const kOwners_318[] = {"VK_EXT_depth_bias_control"};
const bool kOwnerIsInstance_318[] = {false};
const char* const kOwners_depth_clamp_control[] = {
    "VK_EXT_depth_clamp_control"};
const bool kOwnerIsInstance_depth_clamp_control[] = {false};
const char* const kOwners_319[] = {"VK_EXT_shader_module_identifier"};
const bool kOwnerIsInstance_319[] = {false};
const char* const kOwners_320[] = {"VK_EXT_shader_module_identifier"};
const bool kOwnerIsInstance_320[] = {false};
const char* const kOwners_321[] = {"VK_KHR_line_rasterization", "VK_EXT_line_rasterization"};
const bool kOwnerIsInstance_321[] = {false, false};
const char* const kOwners_322[] = {"VK_EXT_pipeline_properties"};
const bool kOwnerIsInstance_322[] = {false};
const char* const kOwners_323[] = {"VK_KHR_pipeline_executable_properties"};
const bool kOwnerIsInstance_323[] = {false};
const char* const kOwners_324[] = {"VK_KHR_maintenance6"};
const bool kOwnerIsInstance_324[] = {false};
const char* const kOwners_325[] = {"VK_EXT_image_compression_control"};
const bool kOwnerIsInstance_325[] = {false};
const char* const kOwners_326[] = {"VK_KHR_maintenance5"};
const bool kOwnerIsInstance_326[] = {false};
const char* const kOwners_map_memory2[] = {"VK_KHR_map_memory2"};
const bool kOwnerIsInstance_map_memory2[] = {false};
const char* const kOwners_discard_rectangles[] = {
    "VK_EXT_discard_rectangles"};
const bool kOwnerIsInstance_discard_rectangles[] = {false};

const CommandEntry kCommands[] = {
    {"vkAllocateCommandBuffers", 0x00400000u, nullptr, nullptr, 0},
    {"vkAllocateDescriptorSets", 0x00400000u, nullptr, nullptr, 0},
    {"vkAllocateMemory", 0x00400000u, nullptr, nullptr, 0},
    {"vkBeginCommandBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkBindBufferMemory", 0x00400000u, nullptr, nullptr, 0},
    {"vkBindBufferMemory2", 0x00401000u, nullptr, nullptr, 0},
    {"vkBindBufferMemory2KHR", 0u, kOwners_6, kOwnerIsInstance_6, 1},
    {"vkBindImageMemory", 0x00400000u, nullptr, nullptr, 0},
    {"vkBindImageMemory2", 0x00401000u, nullptr, nullptr, 0},
    {"vkBindImageMemory2KHR", 0u, kOwners_9, kOwnerIsInstance_9, 1},
    {"vkCmdBeginConditionalRenderingEXT", 0u, kOwners_10, kOwnerIsInstance_10, 1},
    {"vkCmdBeginQuery", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdBeginRenderPass", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdBeginRenderPass2", 0x00402000u, nullptr, nullptr, 0},
    {"vkCmdBeginRenderPass2KHR", 0u, kOwners_316, kOwnerIsInstance_316, 1},
    {"vkCmdBeginRendering", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdBindDescriptorSets", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdBindDescriptorSets2KHR", 0u, kOwners_324, kOwnerIsInstance_324, 1},
    {"vkCmdBindIndexBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdBindIndexBuffer2KHR", 0u, kOwners_326, kOwnerIsInstance_326, 1},
    {"vkCmdBindPipeline", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdBindVertexBuffers", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdBindVertexBuffers2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdBindVertexBuffers2EXT", 0u, kOwners_20, kOwnerIsInstance_20, 2},
    {"vkCmdBlitImage", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdBlitImage2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdBlitImage2KHR", 0u, kOwners_23, kOwnerIsInstance_23, 1},
    {"vkCmdClearAttachments", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdClearColorImage", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdClearDepthStencilImage", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdCopyBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdCopyBuffer2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdCopyBuffer2KHR", 0u, kOwners_29, kOwnerIsInstance_29, 1},
    {"vkCmdCopyBufferToImage", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdCopyBufferToImage2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdCopyBufferToImage2KHR", 0u, kOwners_32, kOwnerIsInstance_32, 1},
    {"vkCmdCopyImage", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdCopyImage2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdCopyImage2KHR", 0u, kOwners_35, kOwnerIsInstance_35, 1},
    {"vkCmdCopyImageToBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdCopyImageToBuffer2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdCopyImageToBuffer2KHR", 0u, kOwners_38, kOwnerIsInstance_38, 1},
    {"vkCmdCopyQueryPoolResults", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdDispatch", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdDispatchBase", 0x00401000u, nullptr, nullptr, 0},
    {"vkCmdDispatchBaseKHR", 0u, kOwners_42, kOwnerIsInstance_42, 1},
    {"vkCmdDispatchIndirect", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdDraw", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdDrawIndexed", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdDrawIndexedIndirect", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdDrawIndexedIndirectCount", 0x00402000u, nullptr, nullptr, 0},
    {"vkCmdDrawIndexedIndirectCountKHR", 0u, kOwners_48, kOwnerIsInstance_48, 1},
    {"vkCmdDrawIndirect", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdDrawIndirectCount", 0x00402000u, nullptr, nullptr, 0},
    {"vkCmdDrawIndirectCountKHR", 0u, kOwners_51, kOwnerIsInstance_51, 1},
    {"vkCmdDrawMultiEXT", 0u, kOwners_52, kOwnerIsInstance_52, 1},
    {"vkCmdDrawMultiIndexedEXT", 0u, kOwners_53, kOwnerIsInstance_53, 1},
    {"vkCmdEndConditionalRenderingEXT", 0u, kOwners_54, kOwnerIsInstance_54, 1},
    {"vkCmdEndQuery", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdEndRenderPass", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdEndRenderPass2", 0x00402000u, nullptr, nullptr, 0},
    {"vkCmdEndRenderPass2KHR", 0u, kOwners_316, kOwnerIsInstance_316, 1},
    {"vkCmdEndRendering", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdExecuteCommands", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdFillBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdNextSubpass", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdNextSubpass2", 0x00402000u, nullptr, nullptr, 0},
    {"vkCmdNextSubpass2KHR", 0u, kOwners_316, kOwnerIsInstance_316, 1},
    {"vkCmdPipelineBarrier", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdPipelineBarrier2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdPipelineBarrier2KHR", 0u, kOwners_65, kOwnerIsInstance_65, 1},
    {"vkCmdPushConstants", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdPushConstants2KHR", 0u, kOwners_324, kOwnerIsInstance_324, 1},
    {"vkCmdPushDescriptorSetKHR", 0u, kOwners_67, kOwnerIsInstance_67, 1},
    {"vkCmdPushDescriptorSet2KHR", 0u, kOwners_324, kOwnerIsInstance_324, 1},
    {"vkCmdPushDescriptorSetWithTemplateKHR", 0u, kOwners_68, kOwnerIsInstance_68, 2},
    {"vkCmdPushDescriptorSetWithTemplate2KHR", 0u, kOwners_324, kOwnerIsInstance_324, 1},
    {"vkCmdResetEvent", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdResetEvent2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdResetEvent2KHR", 0u, kOwners_71, kOwnerIsInstance_71, 1},
    {"vkCmdResetQueryPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdResolveImage", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdResolveImage2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdResolveImage2KHR", 0u, kOwners_75, kOwnerIsInstance_75, 1},
    {"vkCmdSetAlphaToCoverageEnableEXT", 0u, kOwners_76, kOwnerIsInstance_76, 2},
    {"vkCmdSetAlphaToOneEnableEXT", 0u, kOwners_77, kOwnerIsInstance_77, 2},
    {"vkCmdSetBlendConstants", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetColorBlendAdvancedEXT", 0u, kOwners_79, kOwnerIsInstance_79, 2},
    {"vkCmdSetColorBlendEnableEXT", 0u, kOwners_80, kOwnerIsInstance_80, 2},
    {"vkCmdSetColorBlendEquationEXT", 0u, kOwners_81, kOwnerIsInstance_81, 2},
    {"vkCmdSetColorWriteEnableEXT", 0u, kOwners_82, kOwnerIsInstance_82, 1},
    {"vkCmdSetColorWriteMaskEXT", 0u, kOwners_83, kOwnerIsInstance_83, 2},
    {"vkCmdSetConservativeRasterizationModeEXT", 0u, kOwners_84, kOwnerIsInstance_84, 2},
    {"vkCmdSetCullMode", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetCullModeEXT", 0u, kOwners_86, kOwnerIsInstance_86, 2},
    {"vkCmdSetDepthBias", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetDepthBias2EXT", 0u, kOwners_318, kOwnerIsInstance_318, 1},
    {"vkCmdSetDepthBiasEnable", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetDepthBiasEnableEXT", 0u, kOwners_89, kOwnerIsInstance_89, 2},
    {"vkCmdSetDepthBounds", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetDepthBoundsTestEnable", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetDepthBoundsTestEnableEXT", 0u, kOwners_92, kOwnerIsInstance_92, 2},
    {"vkCmdSetDepthClampEnableEXT", 0u, kOwners_93, kOwnerIsInstance_93, 2},
    {"vkCmdSetDepthClampRangeEXT", 0u, kOwners_depth_clamp_control,
     kOwnerIsInstance_depth_clamp_control, 1},
    {"vkCmdSetDepthClipEnableEXT", 0u, kOwners_94, kOwnerIsInstance_94, 2},
    {"vkCmdSetDepthClipNegativeOneToOneEXT", 0u, kOwners_95, kOwnerIsInstance_95, 2},
    {"vkCmdSetDepthCompareOp", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetDepthCompareOpEXT", 0u, kOwners_97, kOwnerIsInstance_97, 2},
    {"vkCmdSetDepthTestEnable", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetDepthTestEnableEXT", 0u, kOwners_99, kOwnerIsInstance_99, 2},
    {"vkCmdSetDepthWriteEnable", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetDepthWriteEnableEXT", 0u, kOwners_101, kOwnerIsInstance_101, 2},
    {"vkCmdSetDeviceMask", 0x00401000u, nullptr, nullptr, 0},
    {"vkCmdSetDeviceMaskKHR", 0u, kOwners_103, kOwnerIsInstance_103, 1},
    {"vkCmdSetDiscardRectangleEXT", 0u, kOwners_discard_rectangles,
     kOwnerIsInstance_discard_rectangles, 1},
    {"vkCmdSetDiscardRectangleEnableEXT", 0u, kOwners_discard_rectangles,
     kOwnerIsInstance_discard_rectangles, 1},
    {"vkCmdSetDiscardRectangleModeEXT", 0u, kOwners_discard_rectangles,
     kOwnerIsInstance_discard_rectangles, 1},
    {"vkCmdSetEvent", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetEvent2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetEvent2KHR", 0u, kOwners_106, kOwnerIsInstance_106, 1},
    {"vkCmdSetExtraPrimitiveOverestimationSizeEXT", 0u, kOwners_107, kOwnerIsInstance_107, 2},
    {"vkCmdSetFrontFace", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetFrontFaceEXT", 0u, kOwners_109, kOwnerIsInstance_109, 2},
    {"vkCmdSetLineRasterizationModeEXT", 0u, kOwners_110, kOwnerIsInstance_110, 2},
    {"vkCmdSetLineStippleEnableEXT", 0u, kOwners_111, kOwnerIsInstance_111, 2},
    {"vkCmdSetLineStippleEXT", 0u, kOwners_321, kOwnerIsInstance_321, 2},
    {"vkCmdSetLineStippleKHR", 0u, kOwners_321, kOwnerIsInstance_321, 2},
    {"vkCmdSetLineWidth", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetLogicOpEXT", 0u, kOwners_113, kOwnerIsInstance_113, 2},
    {"vkCmdSetLogicOpEnableEXT", 0u, kOwners_114, kOwnerIsInstance_114, 2},
    {"vkCmdSetPatchControlPointsEXT", 0u, kOwners_115, kOwnerIsInstance_115, 2},
    {"vkCmdSetPolygonModeEXT", 0u, kOwners_116, kOwnerIsInstance_116, 2},
    {"vkCmdSetPrimitiveRestartEnable", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetPrimitiveRestartEnableEXT", 0u, kOwners_118, kOwnerIsInstance_118, 2},
    {"vkCmdSetPrimitiveTopology", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetPrimitiveTopologyEXT", 0u, kOwners_120, kOwnerIsInstance_120, 2},
    {"vkCmdSetProvokingVertexModeEXT", 0u, kOwners_121, kOwnerIsInstance_121, 2},
    {"vkCmdSetRasterizationSamplesEXT", 0u, kOwners_122, kOwnerIsInstance_122, 2},
    {"vkCmdSetRasterizationStreamEXT", 0u, kOwners_123, kOwnerIsInstance_123, 2},
    {"vkCmdSetRasterizerDiscardEnable", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetRasterizerDiscardEnableEXT", 0u, kOwners_125, kOwnerIsInstance_125, 2},
    {"vkCmdSetSampleLocationsEnableEXT", 0u, kOwners_126, kOwnerIsInstance_126, 2},
    {"vkCmdSetSampleMaskEXT", 0u, kOwners_127, kOwnerIsInstance_127, 2},
    {"vkCmdSetScissor", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetScissorWithCount", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetScissorWithCountEXT", 0u, kOwners_130, kOwnerIsInstance_130, 2},
    {"vkCmdSetStencilCompareMask", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetStencilOp", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetStencilOpEXT", 0u, kOwners_133, kOwnerIsInstance_133, 2},
    {"vkCmdSetStencilReference", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetStencilTestEnable", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetStencilTestEnableEXT", 0u, kOwners_136, kOwnerIsInstance_136, 2},
    {"vkCmdSetStencilWriteMask", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetTessellationDomainOriginEXT", 0u, kOwners_138, kOwnerIsInstance_138, 2},
    {"vkCmdSetVertexInputEXT", 0u, kOwners_317, kOwnerIsInstance_317, 1},
    {"vkCmdSetViewport", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdSetViewportWithCount", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdSetViewportWithCountEXT", 0u, kOwners_141, kOwnerIsInstance_141, 2},
    {"vkCmdUpdateBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdWaitEvents", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdWaitEvents2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdWaitEvents2KHR", 0u, kOwners_145, kOwnerIsInstance_145, 1},
    {"vkCmdWriteTimestamp", 0x00400000u, nullptr, nullptr, 0},
    {"vkCmdWriteTimestamp2", 0x00403000u, nullptr, nullptr, 0},
    {"vkCmdWriteTimestamp2KHR", 0u, kOwners_148, kOwnerIsInstance_148, 1},
    {"vkCreateBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateBufferView", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateCommandPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateComputePipelines", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateDescriptorPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateDescriptorSetLayout", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateDescriptorUpdateTemplate", 0x00401000u, nullptr, nullptr, 0},
    {"vkCreateDescriptorUpdateTemplateKHR", 0u, kOwners_156, kOwnerIsInstance_156, 1},
    {"vkCreateDevice", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateEvent", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateFence", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateFramebuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateGraphicsPipelines", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateImage", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateImageView", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreatePipelineCache", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreatePipelineLayout", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreatePrivateDataSlot", 0x00403000u, nullptr, nullptr, 0},
    {"vkCreatePrivateDataSlotEXT", 0u, kOwners_167, kOwnerIsInstance_167, 1},
    {"vkCreateQueryPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateRenderPass", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateRenderPass2", 0x00402000u, nullptr, nullptr, 0},
    {"vkCreateRenderPass2KHR", 0u, kOwners_316, kOwnerIsInstance_316, 1},
    {"vkCreateSampler", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateSamplerYcbcrConversion", 0x00401000u, nullptr, nullptr, 0},
    {"vkCreateSamplerYcbcrConversionKHR", 0u, kOwners_173, kOwnerIsInstance_173, 1},
    {"vkCreateSemaphore", 0x00400000u, nullptr, nullptr, 0},
    {"vkCreateShaderModule", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyBufferView", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyCommandPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyDescriptorPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyDescriptorSetLayout", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyDescriptorUpdateTemplate", 0x00401000u, nullptr, nullptr, 0},
    {"vkDestroyDescriptorUpdateTemplateKHR", 0u, kOwners_182, kOwnerIsInstance_182, 1},
    {"vkDestroyDevice", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyEvent", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyFence", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyFramebuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyImage", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyImageView", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyInstance", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyPipeline", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyPipelineCache", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyPipelineLayout", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyPrivateDataSlot", 0x00403000u, nullptr, nullptr, 0},
    {"vkDestroyPrivateDataSlotEXT", 0u, kOwners_194, kOwnerIsInstance_194, 1},
    {"vkDestroyQueryPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyRenderPass", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroySampler", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroySamplerYcbcrConversion", 0x00401000u, nullptr, nullptr, 0},
    {"vkDestroySamplerYcbcrConversionKHR", 0u, kOwners_199, kOwnerIsInstance_199, 1},
    {"vkDestroySemaphore", 0x00400000u, nullptr, nullptr, 0},
    {"vkDestroyShaderModule", 0x00400000u, nullptr, nullptr, 0},
    {"vkDeviceWaitIdle", 0x00400000u, nullptr, nullptr, 0},
    {"vkEndCommandBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkEnumerateDeviceExtensionProperties", 0x00400000u, nullptr, nullptr, 0},
    {"vkEnumerateDeviceLayerProperties", 0x00400000u, nullptr, nullptr, 0},
    {"vkEnumeratePhysicalDeviceGroups", 0x00401000u, nullptr, nullptr, 0},
    {"vkEnumeratePhysicalDeviceGroupsKHR", 0u, kOwners_207, kOwnerIsInstance_207, 1},
    {"vkEnumeratePhysicalDevices", 0x00400000u, nullptr, nullptr, 0},
    {"vkFlushMappedMemoryRanges", 0x00400000u, nullptr, nullptr, 0},
    {"vkFreeCommandBuffers", 0x00400000u, nullptr, nullptr, 0},
    {"vkFreeDescriptorSets", 0x00400000u, nullptr, nullptr, 0},
    {"vkFreeMemory", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetBufferDeviceAddress", 0x00402000u, nullptr, nullptr, 0},
    {"vkGetBufferDeviceAddressKHR", 0u, kOwners_214, kOwnerIsInstance_214, 1},
    {"vkGetBufferMemoryRequirements", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetBufferMemoryRequirements2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetBufferMemoryRequirements2KHR", 0u, kOwners_217, kOwnerIsInstance_217, 1},
    {"vkGetBufferOpaqueCaptureAddress", 0x00402000u, nullptr, nullptr, 0},
    {"vkGetBufferOpaqueCaptureAddressKHR", 0u, kOwners_219, kOwnerIsInstance_219, 1},
    {"vkGetDescriptorSetLayoutSupport", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetDescriptorSetLayoutSupportKHR", 0u, kOwners_221, kOwnerIsInstance_221, 1},
    {"vkGetDeviceBufferMemoryRequirements", 0x00403000u, nullptr, nullptr, 0},
    {"vkGetDeviceBufferMemoryRequirementsKHR", 0u, kOwners_223, kOwnerIsInstance_223, 1},
    {"vkGetDeviceGroupPeerMemoryFeatures", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetDeviceGroupPeerMemoryFeaturesKHR", 0u, kOwners_225, kOwnerIsInstance_225, 1},
    {"vkGetDeviceImageMemoryRequirements", 0x00403000u, nullptr, nullptr, 0},
    {"vkGetDeviceImageMemoryRequirementsKHR", 0u, kOwners_227, kOwnerIsInstance_227, 1},
    {"vkGetDeviceImageSparseMemoryRequirements", 0x00403000u, nullptr, nullptr, 0},
    {"vkGetDeviceImageSparseMemoryRequirementsKHR", 0u, kOwners_229, kOwnerIsInstance_229, 1},
    {"vkGetDeviceImageSubresourceLayoutKHR", 0u, kOwners_326, kOwnerIsInstance_326, 1},
    {"vkGetDeviceMemoryCommitment", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetDeviceMemoryOpaqueCaptureAddress", 0x00402000u, nullptr, nullptr, 0},
    {"vkGetDeviceMemoryOpaqueCaptureAddressKHR", 0u, kOwners_232, kOwnerIsInstance_232, 1},
    {"vkGetDeviceProcAddr", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetDeviceQueue", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetDeviceQueue2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetEventStatus", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetFenceFdKHR", 0u, kOwners_237, kOwnerIsInstance_237, 1},
    {"vkGetFenceStatus", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetImageMemoryRequirements", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetImageMemoryRequirements2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetImageMemoryRequirements2KHR", 0u, kOwners_241, kOwnerIsInstance_241, 1},
    {"vkGetImageSparseMemoryRequirements", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetImageSparseMemoryRequirements2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetImageSparseMemoryRequirements2KHR", 0u, kOwners_244, kOwnerIsInstance_244, 1},
    {"vkGetImageSubresourceLayout", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetImageSubresourceLayout2EXT", 0u, kOwners_325, kOwnerIsInstance_325, 1},
    {"vkGetImageSubresourceLayout2KHR", 0u, kOwners_326, kOwnerIsInstance_326, 1},
    {"vkGetMemoryFdKHR", 0u, kOwners_246, kOwnerIsInstance_246, 1},
    {"vkGetMemoryFdPropertiesKHR", 0u, kOwners_247, kOwnerIsInstance_247, 1},
    {"vkGetPhysicalDeviceExternalBufferProperties", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceExternalBufferPropertiesKHR", 0u, kOwners_250, kOwnerIsInstance_250, 1},
    {"vkGetPhysicalDeviceExternalFenceProperties", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceExternalFencePropertiesKHR", 0u, kOwners_252, kOwnerIsInstance_252, 1},
    {"vkGetPhysicalDeviceExternalSemaphoreProperties", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceExternalSemaphorePropertiesKHR", 0u, kOwners_254, kOwnerIsInstance_254, 1},
    {"vkGetPhysicalDeviceFeatures", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceFeatures2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceFeatures2KHR", 0u, kOwners_257, kOwnerIsInstance_257, 1},
    {"vkGetPhysicalDeviceFormatProperties", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceFormatProperties2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceFormatProperties2KHR", 0u, kOwners_260, kOwnerIsInstance_260, 1},
    {"vkGetPhysicalDeviceImageFormatProperties", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceImageFormatProperties2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceImageFormatProperties2KHR", 0u, kOwners_263, kOwnerIsInstance_263, 1},
    {"vkGetPhysicalDeviceMemoryProperties", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceMemoryProperties2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceMemoryProperties2KHR", 0u, kOwners_266, kOwnerIsInstance_266, 1},
    {"vkGetPhysicalDeviceProperties", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceProperties2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceProperties2KHR", 0u, kOwners_269, kOwnerIsInstance_269, 1},
    {"vkGetPhysicalDeviceQueueFamilyProperties", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceQueueFamilyProperties2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceQueueFamilyProperties2KHR", 0u, kOwners_272, kOwnerIsInstance_272, 1},
    {"vkGetPhysicalDeviceSparseImageFormatProperties", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceSparseImageFormatProperties2", 0x00401000u, nullptr, nullptr, 0},
    {"vkGetPhysicalDeviceSparseImageFormatProperties2KHR", 0u, kOwners_275, kOwnerIsInstance_275, 1},
    {"vkGetPhysicalDeviceToolProperties", 0x00403000u, nullptr, nullptr, 0},
    {"vkGetPipelineCacheData", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetPipelineExecutableInternalRepresentationsKHR", 0u, kOwners_323, kOwnerIsInstance_323, 1},
    {"vkGetPipelineExecutablePropertiesKHR", 0u, kOwners_323, kOwnerIsInstance_323, 1},
    {"vkGetPipelineExecutableStatisticsKHR", 0u, kOwners_323, kOwnerIsInstance_323, 1},
    {"vkGetPipelinePropertiesEXT", 0u, kOwners_322, kOwnerIsInstance_322, 1},
    {"vkGetPrivateData", 0x00403000u, nullptr, nullptr, 0},
    {"vkGetPrivateDataEXT", 0u, kOwners_279, kOwnerIsInstance_279, 1},
    {"vkGetQueryPoolResults", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetRenderAreaGranularity", 0x00400000u, nullptr, nullptr, 0},
    {"vkGetRenderingAreaGranularityKHR", 0u, kOwners_326, kOwnerIsInstance_326, 1},
    {"vkGetShaderModuleCreateInfoIdentifierEXT", 0u, kOwners_319, kOwnerIsInstance_319, 1},
    {"vkGetShaderModuleIdentifierEXT", 0u, kOwners_320, kOwnerIsInstance_320, 1},
    {"vkGetSemaphoreCounterValue", 0x00402000u, nullptr, nullptr, 0},
    {"vkGetSemaphoreCounterValueKHR", 0u, kOwners_283, kOwnerIsInstance_283, 1},
    {"vkGetSemaphoreFdKHR", 0u, kOwners_284, kOwnerIsInstance_284, 1},
    {"vkImportFenceFdKHR", 0u, kOwners_285, kOwnerIsInstance_285, 1},
    {"vkImportSemaphoreFdKHR", 0u, kOwners_286, kOwnerIsInstance_286, 1},
    {"vkInvalidateMappedMemoryRanges", 0x00400000u, nullptr, nullptr, 0},
    {"vkMapMemory", 0x00400000u, nullptr, nullptr, 0},
    {"vkMapMemory2KHR", 0u, kOwners_map_memory2, kOwnerIsInstance_map_memory2,
     1},
    {"vkMergePipelineCaches", 0x00400000u, nullptr, nullptr, 0},
    {"vkQueueBindSparse", 0x00400000u, nullptr, nullptr, 0},
    {"vkQueueSubmit", 0x00400000u, nullptr, nullptr, 0},
    {"vkQueueSubmit2", 0x00403000u, nullptr, nullptr, 0},
    {"vkQueueSubmit2KHR", 0u, kOwners_293, kOwnerIsInstance_293, 1},
    {"vkQueueWaitIdle", 0x00400000u, nullptr, nullptr, 0},
    {"vkResetCommandBuffer", 0x00400000u, nullptr, nullptr, 0},
    {"vkResetCommandPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkResetDescriptorPool", 0x00400000u, nullptr, nullptr, 0},
    {"vkResetEvent", 0x00400000u, nullptr, nullptr, 0},
    {"vkResetFences", 0x00400000u, nullptr, nullptr, 0},
    {"vkResetQueryPool", 0x00402000u, nullptr, nullptr, 0},
    {"vkResetQueryPoolEXT", 0u, kOwners_301, kOwnerIsInstance_301, 1},
    {"vkSetEvent", 0x00400000u, nullptr, nullptr, 0},
    {"vkSetPrivateData", 0x00403000u, nullptr, nullptr, 0},
    {"vkSetPrivateDataEXT", 0u, kOwners_304, kOwnerIsInstance_304, 1},
    {"vkSignalSemaphore", 0x00402000u, nullptr, nullptr, 0},
    {"vkSignalSemaphoreKHR", 0u, kOwners_306, kOwnerIsInstance_306, 1},
    {"vkTrimCommandPool", 0x00401000u, nullptr, nullptr, 0},
    {"vkTrimCommandPoolKHR", 0u, kOwners_308, kOwnerIsInstance_308, 1},
    {"vkUnmapMemory", 0x00400000u, nullptr, nullptr, 0},
    {"vkUnmapMemory2KHR", 0u, kOwners_map_memory2,
     kOwnerIsInstance_map_memory2, 1},
    {"vkUpdateDescriptorSetWithTemplate", 0x00401000u, nullptr, nullptr, 0},
    {"vkUpdateDescriptorSetWithTemplateKHR", 0u, kOwners_311, kOwnerIsInstance_311, 1},
    {"vkUpdateDescriptorSets", 0x00400000u, nullptr, nullptr, 0},
    {"vkWaitForFences", 0x00400000u, nullptr, nullptr, 0},
    {"vkWaitSemaphores", 0x00402000u, nullptr, nullptr, 0},
    {"vkWaitSemaphoresKHR", 0u, kOwners_315, kOwnerIsInstance_315, 1},
};

// Commands whose use additionally requires another device extension to be
// enabled (registry <require depends="...">), on top of their owning extension.
struct CommandRequirement {
    const char* name;
    const char* const* extensions;
    uint32_t count;
};
const char* const kRequirePushDescriptor[] = {"VK_KHR_push_descriptor"};
const CommandRequirement kCommandRequirements[] = {
    {"vkCmdPushDescriptorSet2KHR", kRequirePushDescriptor, 1},
    {"vkCmdPushDescriptorSetWithTemplate2KHR", kRequirePushDescriptor, 1},
};

const CommandRequirement* find_command_requirement(const char* name) {
    if (!name) return nullptr;
    for (const CommandRequirement& r : kCommandRequirements)
        if (std::strcmp(r.name, name) == 0) return &r;
    return nullptr;
}

const ExtensionEntry* find_in_table(const ExtensionEntry* table, size_t count,
                                    const char* name) {
    if (!name) return nullptr;
    for (size_t i = 0; i < count; ++i)
        if (std::strcmp(table[i].name, name) == 0) return &table[i];
    return nullptr;
}

const CommandEntry* find_command(const char* name) {
    if (!name) return nullptr;
    for (const CommandEntry& c : kCommands)
        if (std::strcmp(c.name, name) == 0) return &c;
    return nullptr;
}

const DepExtension* find_dependency(const char* name) {
    if (!name) return nullptr;
    for (const DepExtension& d : kDepExtensions)
        if (std::strcmp(d.name, name) == 0) return &d;
    return nullptr;
}

bool atom_satisfied(const DepAtom& a, uint32_t api_version,
                    const std::set<std::string>& enabled_instance_extensions,
                    const std::set<std::string>& enabled_device_extensions) {
    if (a.api_version != 0) return api_version >= a.api_version;
    if (a.instance_extension) {
        if (enabled_instance_extensions.count(a.name) != 0) return true;
    } else if (enabled_device_extensions.count(a.name) != 0) {
        return true;
    }
    // Vulkan 55.6: when a dependency extension has been promoted to core, the
    // dependency is generally satisfied by the promoted core version.
    struct PromotedExtension {
        const char* name;
        uint32_t core_version;
    };
    static const PromotedExtension kPromoted[] = {
        {"VK_KHR_external_fence_capabilities", VK_API_VERSION_1_1},
        {"VK_KHR_external_fence", VK_API_VERSION_1_1},
        {"VK_KHR_external_memory_capabilities", VK_API_VERSION_1_1},
        {"VK_KHR_external_memory", VK_API_VERSION_1_1},
        {"VK_KHR_external_semaphore_capabilities", VK_API_VERSION_1_1},
        {"VK_KHR_external_semaphore", VK_API_VERSION_1_1},
        {"VK_KHR_device_group_creation", VK_API_VERSION_1_1},
        {"VK_KHR_device_group", VK_API_VERSION_1_1},
        {"VK_KHR_get_memory_requirements2", VK_API_VERSION_1_1},
        {"VK_KHR_get_physical_device_properties2", VK_API_VERSION_1_1},
        {"VK_KHR_maintenance1", VK_API_VERSION_1_1},
        {"VK_KHR_maintenance2", VK_API_VERSION_1_1},
        {"VK_KHR_maintenance3", VK_API_VERSION_1_1},
        {"VK_KHR_bind_memory2", VK_API_VERSION_1_1},
        {"VK_KHR_storage_buffer_storage_class", VK_API_VERSION_1_1},
        {"VK_KHR_image_format_list", VK_API_VERSION_1_2},
        {"VK_KHR_create_renderpass2", VK_API_VERSION_1_2},
    };
    for (const PromotedExtension& pe : kPromoted)
        if (std::strcmp(a.name, pe.name) == 0)
            return api_version >= pe.core_version;
    return false;
}

}  // namespace

bool extension_hidden_for_api_profile(const char* name, uint32_t api_version) {
    if (!name) return true;
    // VK_KHR_maintenance5 depends on
    // (VK_VERSION_1_1 AND VK_KHR_dynamic_rendering) OR VK_VERSION_1_3.
    // This ICD does not advertise VK_KHR_dynamic_rendering, so the extension
    // is only available on the Vulkan 1.3 profile.
    if (api_version != 0 && api_version < VK_API_VERSION_1_3 &&
        std::strcmp(name, "VK_KHR_maintenance5") == 0)
        return true;
    if (api_version != 0 && api_version < VK_API_VERSION_1_1 &&
        (std::strcmp(name, "VK_KHR_shader_subgroup_rotate") == 0 ||
         std::strcmp(name,
                     "VK_KHR_shader_subgroup_uniform_control_flow") == 0 ||
         std::strcmp(name,
                     "VK_KHR_shader_maximal_reconvergence") == 0 ||
         std::strcmp(name, "VK_EXT_subgroup_size_control") == 0 ||
         std::strcmp(name, "VK_KHR_maintenance6") == 0 ||
         std::strcmp(name, "VK_KHR_maintenance7") == 0 ||
         std::strcmp(name, "VK_KHR_shader_float_controls2") == 0))
        return true;  // requires the Vulkan 1.1 / SPIR-V 1.3 environment
    if (api_version == 0 || api_version >= VK_API_VERSION_1_2) return false;
    for (const char* hidden : kHiddenBelow12)
        if (std::strcmp(name, hidden) == 0) return true;
    return false;
}

const ExtensionEntry* find_device_extension(const char* name, uint32_t api_version) {
    if (extension_hidden_for_api_profile(name, api_version)) return nullptr;
    return find_in_table(kDeviceExtensions,
                         sizeof(kDeviceExtensions) / sizeof(kDeviceExtensions[0]),
                         name);
}

const ExtensionEntry* find_instance_extension(const char* name, uint32_t api_version) {
    if (extension_hidden_for_api_profile(name, api_version)) return nullptr;
    return find_in_table(kInstanceExtensions,
                         sizeof(kInstanceExtensions) / sizeof(kInstanceExtensions[0]),
                         name);
}

std::vector<const ExtensionEntry*> advertised_device_extensions(uint32_t api_version) {
    std::vector<const ExtensionEntry*> out;
    for (const ExtensionEntry& e : kDeviceExtensions)
        if (!extension_hidden_for_api_profile(e.name, api_version))
            out.push_back(&e);
    return out;
}

std::vector<const ExtensionEntry*> advertised_instance_extensions(uint32_t api_version) {
    std::vector<const ExtensionEntry*> out;
    for (const ExtensionEntry& e : kInstanceExtensions)
        if (!extension_hidden_for_api_profile(e.name, api_version))
            out.push_back(&e);
    return out;
}

bool extension_dependencies_satisfied(
    const char* extension_name, uint32_t api_version,
    const std::set<std::string>& enabled_instance_extensions,
    const std::set<std::string>& enabled_device_extensions,
    std::string* missing) {
    const DepExtension* dep = find_dependency(extension_name);
    if (!dep) return true;
    bool satisfied = false;
    std::string first_missing;
    for (uint32_t ti = 0; ti < dep->term_count; ++ti) {
        const DepTerm& term = kDepTerms[dep->first_term + ti];
        bool term_ok = true;
        std::string term_missing;
        for (uint32_t ai = 0; ai < term.atom_count; ++ai) {
            const DepAtom& atom = kDepAtoms[term.first_atom + ai];
            if (!atom_satisfied(atom, api_version, enabled_instance_extensions,
                                enabled_device_extensions)) {
                term_ok = false;
                if (term_missing.empty()) term_missing = atom.name;
            }
        }
        if (term_ok) {
            satisfied = true;
            break;
        }
        if (first_missing.empty()) first_missing = term_missing;
    }
    if (!satisfied && missing) *missing = first_missing;
    return satisfied;
}

bool global_command_available(const char* name, uint32_t implementation_api_version) {
    if (!name) return false;
    if (std::strcmp(name, "vkCreateInstance") == 0 ||
        std::strcmp(name, "vkEnumerateInstanceExtensionProperties") == 0 ||
        std::strcmp(name, "vkEnumerateInstanceLayerProperties") == 0)
        return true;
    if (std::strcmp(name, "vkEnumerateInstanceVersion") == 0)
        return implementation_api_version >= VK_API_VERSION_1_1;
    if (std::strcmp(name, "vkGetInstanceProcAddr") == 0)
        return implementation_api_version >= VK_API_VERSION_1_2;
    return false;
}

bool instance_command_available(
    const char* name, uint32_t api_version,
    const std::set<std::string>& enabled_instance_extensions,
    bool (*device_extension_advertised)(const char*)) {
    const CommandEntry* c = find_command(name);
    if (!c) return false;
    if (c->core_version != 0)
        return api_version >= c->core_version;
    const CommandRequirement* req = find_command_requirement(name);
    if (req && !device_extension_advertised) return false;
    if (req)
        for (uint32_t i = 0; i < req->count; ++i)
            if (!device_extension_advertised(req->extensions[i]))
                return false;
    for (uint32_t i = 0; i < c->extension_owner_count; ++i) {
        if (c->extension_is_instance[i]) {
            if (enabled_instance_extensions.count(c->extension_owners[i]) != 0)
                return true;
        } else if (device_extension_advertised &&
                   device_extension_advertised(c->extension_owners[i])) {
            return true;
        }
    }
    return false;
}

bool device_command_available(
    const char* name, uint32_t api_version,
    const std::set<std::string>& enabled_device_extensions) {
    const CommandEntry* c = find_command(name);
    if (!c) return false;
    if (c->core_version != 0)
        return api_version >= c->core_version;
    const CommandRequirement* req = find_command_requirement(name);
    if (req)
        for (uint32_t i = 0; i < req->count; ++i)
            if (enabled_device_extensions.count(req->extensions[i]) == 0)
                return false;
    for (uint32_t i = 0; i < c->extension_owner_count; ++i)
        if (enabled_device_extensions.count(c->extension_owners[i]) != 0)
            return true;
    return false;
}

}  // namespace aurora_icd
