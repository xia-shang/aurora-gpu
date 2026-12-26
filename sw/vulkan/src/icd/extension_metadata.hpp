// Vulkan extension/profile and command metadata for the Aurora ICD.
//
// This module is the single source of truth for advertised extension names,
// API-profile filtering, extension dependency validation, and entry-point
// gating (core versions, enabled extensions, and available device extensions).
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace aurora_icd {

struct ExtensionEntry {
    const char* name;
    uint32_t spec_version;
};

// True when an extension is hidden under the active API profile (for example
// extensions introduced after Vulkan 1.1 in a Vulkan 1.1 milestone run).
bool extension_hidden_for_api_profile(const char* name, uint32_t api_version);

const ExtensionEntry* find_device_extension(const char* name, uint32_t api_version);
const ExtensionEntry* find_instance_extension(const char* name, uint32_t api_version);

std::vector<const ExtensionEntry*> advertised_device_extensions(uint32_t api_version);
std::vector<const ExtensionEntry*> advertised_instance_extensions(uint32_t api_version);

// Evaluates an extension's Vulkan dependency expression against the enabled
// instance/device extension sets and negotiated API version.  On failure,
// *missing (when non-null) receives the name of an unsatisfied requirement.
bool extension_dependencies_satisfied(
    const char* extension_name, uint32_t api_version,
    const std::set<std::string>& enabled_instance_extensions,
    const std::set<std::string>& enabled_device_extensions,
    std::string* missing);

// Global commands usable through vkGetInstanceProcAddr(NULL, name).
bool global_command_available(const char* name, uint32_t implementation_api_version);

// Instance/physical-device command availability for vkGetInstanceProcAddr and
// vk_icdGetPhysicalDeviceProcAddr: core commands are gated by api_version and
// extension aliases by enabled instance extensions or advertised device
// extensions.
bool instance_command_available(
    const char* name, uint32_t api_version,
    const std::set<std::string>& enabled_instance_extensions,
    bool (*device_extension_advertised)(const char*));

// Device command availability for vkGetDeviceProcAddr: core commands are
// gated by api_version and extension aliases by enabled device extensions.
bool device_command_available(
    const char* name, uint32_t api_version,
    const std::set<std::string>& enabled_device_extensions);

}  // namespace aurora_icd
