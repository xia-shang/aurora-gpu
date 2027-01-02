// Vulkan 1.1 SPIR-V 1.3 front-end/environment tests.
//
// Covers header/version validation, Vulkan 1.1 capabilities/extensions,
// capability/type gating, memory model rules, entry point interface and
// execution mode rules, OpCopyLogical, GroupNonUniform base forms, and the
// OpCopyLogical/DeviceIndex execution path on RefBackend.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#include "aurora/backend.hpp"
#include "aurora/compiler.hpp"
#include "aurora/compiler_llvm.hpp"
#include "spirv13_modules.hpp"

namespace {

using aurora_spirv13_test::Module;
using aurora_spirv13_test::kVersion10;
using aurora_spirv13_test::kVersion12;
using aurora_spirv13_test::kVersion13;
using aurora_spirv13_test::kVersion14;

int g_failures = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,        \
                         __LINE__);                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

aurora::CompileResult compile_words(const std::vector<uint32_t>& words,
                                    const aurora::CompileOptions& opts = {}) {
    return aurora::compile_spirv(
        reinterpret_cast<const uint8_t*>(words.data()),
        words.size() * sizeof(uint32_t), opts);
}

aurora::CompileResult compile_bytes(const std::vector<uint8_t>& bytes,
                                    const aurora::CompileOptions& opts = {}) {
    return aurora::compile_spirv(bytes.data(), bytes.size(), opts);
}

bool error_has(const aurora::CompileResult& r, const char* needle) {
    return !r.ok && r.error.find(needle) != std::string::npos;
}

struct MinimalSpec {
    uint32_t version = kVersion13;
    std::vector<uint32_t> caps = {1};
    std::vector<std::string> exts;
    bool memory_model = true;
    uint32_t addressing = 0;
    uint32_t memory = 1;
    bool entry = true;
    bool execution = true;
    uint32_t exec_model = 5;  // GLCompute
    std::string name = "main";
    std::vector<uint32_t> iface;
};

std::vector<uint32_t> minimal_module(const MinimalSpec& s) {
    Module m(s.version);
    for (uint32_t cap : s.caps) m.ins(17, {cap});
    for (const std::string& ext : s.exts) m.ins(10, Module::str_words(ext));
    if (s.memory_model) m.ins(14, {s.addressing, s.memory});
    if (s.entry) m.entry_point_vec(s.exec_model, 5, s.name, s.iface);
    if (s.execution) {
        if (s.exec_model == 5)
            m.ins(16, {5, 17, 1, 1, 1});  // LocalSize 1 1 1
        else if (s.exec_model == 4)
            m.ins(16, {5, 7});  // OriginUpperLeft
    }
    m.ins(19, {1});          // OpTypeVoid %1
    m.ins(33, {2, 1});       // OpTypeFunction %2 %1
    m.ins(54, {1, 5, 0, 2});  // OpFunction %1 %5 None %2
    m.ins(248, {6});         // OpLabel %6
    m.ins(253, {});          // OpReturn
    m.ins(56, {});           // OpFunctionEnd
    m.set_bound(7);
    return m.w;
}

uint32_t read_word(const std::vector<uint8_t>& buf, size_t off) {
    uint32_t v = 0;
    std::memcpy(&v, buf.data() + off, 4);
    return v;
}

// Runs a one-binding, one-invocation compute shader on RefBackend and returns
// the first output word.
bool run_compute_word(const aurora::CompileResult& cr, uint32_t* out) {
    if (!cr.ok || cr.bindings.size() != 1) return false;
    aurora::Memory mem;
    std::string err;
    const uint64_t buf = mem.allocate(64, 16, &err);
    if (!buf) return false;
    std::vector<uint8_t> zero(64, 0);
    if (!mem.write(buf, zero.data(), zero.size(), &err)) return false;
    aurora::Kernel k;
    k.name = "spirv13";
    k.code = cr.code;
    k.entry_pc = cr.entry_pc[0];
    k.constants.assign(aurora::abi::CONST_BANK_BYTES, 0);
    k.smem_bytes = cr.smem_bytes;
    k.num_gprs = cr.num_gprs;
    k.launch.grid[0] = 1;
    k.launch.grid[1] = 1;
    k.launch.grid[2] = 1;
    k.launch.block[0] = cr.local_size[0];
    k.launch.block[1] = cr.local_size[1];
    k.launch.block[2] = cr.local_size[2];
    const aurora::BindingSlot& slot = cr.bindings[0];
    std::memcpy(k.constants.data() + slot.const_bank_offset, &buf, 8);
    const uint64_t range = 64;
    std::memcpy(k.constants.data() + slot.const_bank_offset + 8, &range, 8);
    auto backend = aurora::make_ref_backend();
    const aurora::DispatchResult r = backend->dispatch(k, mem);
    if (!r.ok) {
        std::fprintf(stderr, "dispatch failed: %s\n", r.fault.message.c_str());
        return false;
    }
    std::vector<uint8_t> result(64, 0);
    if (!mem.read(buf, result.data(), result.size(), &err)) return false;
    *out = read_word(result, 0);
    return true;
}

void test_header() {
    const uint32_t versions[] = {0x00010000u, 0x00010100u, 0x00010200u,
                                 0x00010300u, 0x00010400u, 0x00010500u,
                                 0x00010600u};
    for (uint32_t v : versions) {
        MinimalSpec s;
        s.version = v;
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("SPIR-V header version " + std::to_string(v) +
                     " accepted: " + r.error)
                        .c_str());
    }
    const uint32_t bad_versions[] = {0x00000000u, 0x00000300u, 0x00020000u,
                                     0x00010700u, 0x00010301u, 0x01010300u};
    for (uint32_t v : bad_versions) {
        MinimalSpec s;
        s.version = v;
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(!r.ok, "bad SPIR-V version rejected");
        CHECK(!r.error.empty(), "bad SPIR-V version has diagnostic");
    }
    // Byte-size/alignment and header fields.
    {
        std::vector<uint32_t> w = minimal_module({});
        std::vector<uint8_t> b(w.size() * 4);
        std::memcpy(b.data(), w.data(), b.size());
        b.resize(b.size() + 2);
        aurora::CompileResult r = compile_bytes(b);
        CHECK(!r.ok && r.error.find("multiple of 4") != std::string::npos,
              "non-word-sized SPIR-V rejected");
    }
    {
        std::vector<uint32_t> w = minimal_module({});
        w[0] = 0x03022307u;
        CHECK(!compile_words(w).ok, "big-endian SPIR-V rejected");
    }
    {
        std::vector<uint32_t> w = minimal_module({});
        w[4] = 1;
        aurora::CompileResult r = compile_words(w);
        CHECK(error_has(r, "schema"), "non-zero schema word rejected");
    }
    {
        std::vector<uint32_t> w = minimal_module({});
        w[3] = 0;
        aurora::CompileResult r = compile_words(w);
        CHECK(error_has(r, "bound"), "zero bound header rejected");
    }
    {
        aurora::CompileResult r = aurora::compile_spirv(nullptr, 20);
        CHECK(!r.ok && r.error.find("null") != std::string::npos,
              "null SPIR-V data rejected");
    }
    {
        std::string err;
        std::vector<uint32_t> w = minimal_module({});
        CHECK(aurora::validate_spirv_header(
                  reinterpret_cast<const uint8_t*>(w.data()),
                  w.size() * 4, &err),
              "validate_spirv_header accepts valid header");
        w[1] = 0x00010700u;
        CHECK(!aurora::validate_spirv_header(
                  reinterpret_cast<const uint8_t*>(w.data()),
                  w.size() * 4, &err),
              "validate_spirv_header rejects SPIR-V 1.7");
        CHECK(err.find("1.7") != std::string::npos,
              "validate_spirv_header diagnostic names version");
    }
}

void test_environment() {
    // All Vulkan 1.1 promoted SPIR-V environments are accepted together.
    {
        MinimalSpec s;
        s.caps = {1,    4427, 4433, 4434, 4435, 4436, 4437, 4439,
                  4441, 4442, 4448, 4449, 4450, 61,   62,   63,
                  64,   65,   66,   68,   6026};
        s.exts = {"SPV_KHR_storage_buffer_storage_class",
                  "SPV_KHR_variable_pointers",
                  "SPV_KHR_16bit_storage",
                  "SPV_KHR_8bit_storage",
                  "SPV_KHR_shader_draw_parameters",
                  "SPV_KHR_multiview",
                  "SPV_KHR_device_group"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("Vulkan 1.1 SPIR-V environment accepted: " + r.error)
                        .c_str());
    }
    {
        MinimalSpec s;
        s.exts = {"SPV_KHR_subgroup_uniform_control_flow"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("SPV_KHR_subgroup_uniform_control_flow extension "
                     "accepted: " +
                     r.error)
                        .c_str());
        CHECK(!r.uses_subgroup_uniform_control_flow,
              "extension declaration alone does not require the feature");
    }
    {
        MinimalSpec s;
        s.exts = {"SPV_KHR_expect_assume"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("SPV_KHR_expect_assume extension accepted: " +
                     r.error)
                        .c_str());
        CHECK(!r.uses_shader_expect_assume,
              "extension declaration alone does not require "
              "shaderExpectAssume");
    }
    {
        MinimalSpec s;
        s.caps = {1, 5629};
        s.exts = {"SPV_KHR_expect_assume"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("ExpectAssumeKHR capability accepted: " + r.error)
                        .c_str());
        CHECK(r.uses_shader_expect_assume,
              "ExpectAssumeKHR capability records shaderExpectAssume "
              "requirement");
    }
    {
        MinimalSpec s;
        s.caps = {1, 5629};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "SPV_KHR_expect_assume"),
              "ExpectAssumeKHR capability without extension rejected");
    }
    {
        MinimalSpec s;
        s.exts = {"SPV_KHR_ray_tracing"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "extension") && error_has(r, "ray_tracing"),
              "unsupported SPIR-V extension rejected");
    }
    {
        MinimalSpec s;
        s.exts = {"SPV_KHR_multiview", "SPV_KHR_multiview"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("duplicate OpExtension accepted: " + r.error).c_str());
    }
    {
        MinimalSpec s;
        s.caps = {1, 6};  // Kernel
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "capability") && error_has(r, "Kernel"),
              "Kernel capability rejected");
    }
    {
        MinimalSpec s;
        s.caps = {1, 10};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "Float64"), "Float64 capability rejected");
    }
    {
        MinimalSpec s;
        s.caps = {1, 67};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "clustered"),
              "GroupNonUniformClustered capability rejected");
    }
    {
        MinimalSpec s;
        s.caps = {1, 9999};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "unknown") && error_has(r, "9999"),
              "unknown capability rejected");
    }
    {
        MinimalSpec s;
        s.caps = {1, 25};  // ImageGatherExtended
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("ImageGatherExtended capability accepted: " + r.error)
                        .c_str());
        CHECK(r.uses_image_gather_extended,
              "ImageGatherExtended capability metadata recorded");
    }
    {
        MinimalSpec s;
        s.caps = {62};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "Shader"), "missing Shader capability rejected");
    }
    {
        MinimalSpec s;
        s.memory_model = false;
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "OpMemoryModel"),
              "missing OpMemoryModel rejected");
    }
    {
        MinimalSpec s;
        s.memory = 2;  // OpenCL
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "memory model"),
              "OpenCL memory model rejected");
    }
    {
        MinimalSpec s;
        s.addressing = 2;  // Physical64
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "addressing model"),
              "Physical64 addressing model rejected");
    }
    {
        MinimalSpec s;
        s.addressing = 5348;  // PhysicalStorageBuffer64
        s.memory = 1;
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "PhysicalStorageBufferAddresses"),
              "PhysicalStorageBuffer64 without capability rejected");
    }
    {
        MinimalSpec s;
        s.memory = 3;  // Vulkan memory model
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "VulkanMemoryModel"),
              "Vulkan memory model without capability rejected");
    }
    {
        MinimalSpec s;
        s.version = 0x00010500u;
        s.memory = 3;
        s.caps = {1, 5345};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("Vulkan memory model accepted: " + r.error).c_str());
        CHECK(r.uses_vulkan_memory_model,
              "Vulkan memory model reported for feature gating");
    }
    {
        MinimalSpec s;
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok && !r.uses_vulkan_memory_model,
              "GLSL450 module does not report Vulkan memory model");
    }
}

void test_type_capabilities() {
    auto with_type = [](uint16_t type_op, std::initializer_list<uint32_t> args,
                        std::vector<uint32_t> caps) {
        MinimalSpec s;
        s.caps = std::move(caps);
        Module m(s.version);
        for (uint32_t c : s.caps) m.ins(17, {c});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(type_op, args);
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(8);
        return m.w;
    };
    {
        aurora::CompileResult r =
            compile_words(with_type(21, {3, 64, 0}, {1}));
        CHECK(error_has(r, "Int64"), "64-bit int without Int64 rejected");
        r = compile_words(with_type(21, {3, 64, 0}, {1, 11}));
        CHECK(r.ok, ("64-bit int with Int64 accepted: " + r.error).c_str());
    }
    {
        aurora::CompileResult r =
            compile_words(with_type(21, {3, 16, 0}, {1}));
        CHECK(error_has(r, "Int16"), "16-bit int without Int16 rejected");
        aurora::CompileResult r8 =
            compile_words(with_type(21, {3, 8, 0}, {1}));
        CHECK(error_has(r8, "Int8"), "8-bit int without Int8 rejected");
    }
    {
        aurora::CompileResult r =
            compile_words(with_type(22, {3, 16}, {1}));
        CHECK(error_has(r, "Float16"),
              "16-bit float without Float16 rejected");
        r = compile_words(with_type(22, {3, 16}, {1, 9}));
        CHECK(r.ok, ("16-bit float with Float16 accepted: " + r.error)
                        .c_str());
    }
    {
        aurora::CompileResult r =
            compile_words(with_type(22, {3, 64}, {1}));
        CHECK(error_has(r, "Float64"), "Float64 type rejected");
    }
    {
        MinimalSpec s;
        s.caps = {1};
        Module m(s.version);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(32, {3, 5349, 1});  // ptr PhysicalStorageBuffer void
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(8);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "PhysicalStorageBufferAddresses"),
              "PhysicalStorageBuffer pointer without capability rejected");
    }
}

void test_entry_and_execution_modes() {
    {
        MinimalSpec s;
        s.entry = false;
        s.execution = false;
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "entry point"), "missing OpEntryPoint rejected");
    }
    {
        MinimalSpec s;
        s.name = "";
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "name"), "empty entry point name rejected");
    }
    {
        MinimalSpec s;
        s.exec_model = 4;  // Fragment
        s.execution = false;
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(error_has(r, "OriginUpperLeft"),
              "fragment shader without OriginUpperLeft rejected");
    }
    {
        MinimalSpec s;
        s.version = kVersion13;
        Module m(s.version);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(4, 5, "main");
        m.ins(16, {5, 8});  // OriginLowerLeft
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "OriginLowerLeft"),
              "OriginLowerLeft execution mode rejected");
    }
    {
        MinimalSpec s;
        s.exec_model = 0;  // Vertex
        s.execution = false;
        Module m(s.version);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(0, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});  // LocalSize on vertex
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "LocalSize"),
              "LocalSize on vertex shader rejected");
    }
    {
        MinimalSpec s;
        s.execution = false;
        Module m(s.version);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "LocalSize"),
              "compute shader without LocalSize rejected");
        // A WorkgroupSize builtin constant satisfies the requirement.
        Module w = m;
        // Rebuild with the BuiltIn WorkgroupSize constant composite.
        Module wm(s.version);
        wm.ins(17, {1});
        wm.ins(14, {0, 1});
        wm.entry_point(5, 5, "main");
        wm.ins(71, {9, 11, 25});  // %9 BuiltIn WorkgroupSize
        wm.ins(19, {7});
        wm.ins(33, {8, 7});
        wm.ins(21, {6, 32, 0});
        wm.ins(23, {10, 6, 3});
        wm.ins(43, {6, 11, 1});
        wm.ins(44, {10, 9, 11, 11, 11});  // OpConstantComposite
        wm.ins(54, {7, 5, 0, 8});
        wm.ins(248, {12});
        wm.ins(253, {});
        wm.ins(56, {});
        wm.set_bound(13);
        aurora::CompileResult wr = compile_words(wm.w);
        CHECK(wr.ok, ("WorkgroupSize builtin satisfies compute mode: " +
                      wr.error)
                         .c_str());
        (void)w;
    }
    {
        // Execution mode before OpEntryPoint.
        Module m;
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.ins(16, {5, 17, 1, 1, 1});
        m.entry_point(5, 5, "main");
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "OpEntryPoint"),
              "execution mode before entry point rejected");
    }
    {
        MinimalSpec s;
        s.execution = false;
        Module m(s.version);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {9, 17, 1, 1, 1});  // wrong target
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "not the entry point"),
              "execution mode targeting non-entry id rejected");
    }
    {
        Module m(kVersion10);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 4, "main");
        m.ins(331, {4, 38, 5, 6, 7});  // OpExecutionModeId LocalSizeId
        m.ins(71, {5, 1, 0});
        m.ins(71, {6, 1, 1});
        m.ins(71, {7, 1, 2});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(50, {3, 5, 1});
        m.ins(50, {3, 6, 1});
        m.ins(50, {3, 7, 1});
        m.ins(54, {1, 4, 0, 2});
        m.ins(248, {8});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(9);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "SPIR-V 1.2"),
              "OpExecutionModeId requires SPIR-V 1.2");
    }
    {
        MinimalSpec s;
        Module m(s.version);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(16, {5, 99});  // unsupported mode
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "unsupported execution mode"),
              "unsupported execution mode rejected");
    }
    // VK_KHR_shader_subgroup_uniform_control_flow execution mode validation.
    {
        auto make_ucf = [&](uint32_t version, uint32_t model,
                            bool with_ext, bool with_shader_cap,
                            uint32_t fn_id, uint32_t mode_target,
                            std::initializer_list<uint32_t> mode_operands,
                            bool duplicate) {
            Module m(version);
            if (with_shader_cap)
                m.ins(17, {1});
            else
                m.ins(17, {0});  // Matrix: module without Shader capability
            if (with_ext)
                m.ins(10, Module::str_words(
                              "SPV_KHR_subgroup_uniform_control_flow"));
            m.ins(14, {0, 1});
            m.entry_point(model, fn_id, "main");
            if (model == 5) m.ins(16, {fn_id, 17, 1, 1, 1});
            if (mode_target) {
                std::vector<uint32_t> args = {mode_target, 4421};
                args.insert(args.end(), mode_operands.begin(),
                            mode_operands.end());
                m.ins(16, args);
                if (duplicate) m.ins(16, {mode_target, 4421});
            }
            m.ins(19, {1});
            m.ins(33, {2, 1});
            m.ins(54, {1, fn_id, 0, 2});
            m.ins(248, {6});
            m.ins(253, {});
            m.ins(56, {});
            m.set_bound(7);
            return m.w;
        };
        aurora::CompileResult r =
            compile_words(make_ucf(kVersion13, 5, true, true, 5, 5, {}, false));
        CHECK(r.ok, ("compute SubgroupUniformControlFlowKHR accepted: " +
                     r.error)
                        .c_str());
        CHECK(r.uses_subgroup_uniform_control_flow,
              "SubgroupUniformControlFlowKHR metadata recorded");
        // Extension-only module does not set feature metadata.
        r = compile_words(make_ucf(kVersion13, 5, true, true, 5, 0, {}, false));
        CHECK(r.ok, ("compute shader with extension only accepted: " + r.error)
                         .c_str());
        CHECK(!r.uses_subgroup_uniform_control_flow,
              "extension without execution mode does not require feature");
        // Missing OpExtension declaration.
        r = compile_words(
            make_ucf(kVersion13, 5, false, true, 5, 5, {}, false));
        CHECK(error_has(r, "SPV_KHR_subgroup_uniform_control_flow"),
              "SubgroupUniformControlFlowKHR without extension rejected");
        // SPV_KHR_subgroup_uniform_control_flow requires SPIR-V 1.3.
        r = compile_words(make_ucf(kVersion12, 5, true, true, 5, 5, {}, false));
        CHECK(error_has(r, "SPIR-V 1.3"),
              "SubgroupUniformControlFlowKHR in SPIR-V 1.2 rejected");
        // Shader capability is required.
        r = compile_words(
            make_ucf(kVersion13, 5, true, false, 5, 5, {}, false));
        CHECK(error_has(r, "Shader capability"),
              "SubgroupUniformControlFlowKHR without Shader capability "
              "rejected");
        // Only compute stages advertise subgroup support.
        r = compile_words(make_ucf(kVersion13, 0, true, true, 5, 5, {}, false));
        CHECK(error_has(r, "compute"),
              "SubgroupUniformControlFlowKHR on vertex rejected");
        r = compile_words(make_ucf(kVersion13, 4, true, true, 5, 5, {}, false));
        CHECK(error_has(r, "compute"),
              "SubgroupUniformControlFlowKHR on fragment rejected");
        // Malformed extra operand, duplicate mode, non-entry target.
        r = compile_words(
            make_ucf(kVersion13, 5, true, true, 5, 5, {0}, false));
        CHECK(error_has(r, "malformed"),
              "malformed SubgroupUniformControlFlowKHR rejected");
        r = compile_words(
            make_ucf(kVersion13, 5, true, true, 5, 5, {}, true));
        CHECK(error_has(r, "more than once") || error_has(r, "duplicate"),
              "duplicate SubgroupUniformControlFlowKHR rejected");
        r = compile_words(
            make_ucf(kVersion13, 5, true, true, 5, 9, {}, false));
        CHECK(error_has(r, "not the entry point"),
              "SubgroupUniformControlFlowKHR targeting non-entry id rejected");
        // OpExecutionModeId cannot encode SubgroupUniformControlFlowKHR.
        {
            Module idm;
            idm.ins(17, {1});
            idm.ins(10, Module::str_words(
                            "SPV_KHR_subgroup_uniform_control_flow"));
            idm.ins(14, {0, 1});
            idm.entry_point(5, 5, "main");
            idm.ins(16, {5, 17, 1, 1, 1});
            idm.ins(331, {5, 4421});
            idm.ins(19, {1});
            idm.ins(33, {2, 1});
            idm.ins(54, {1, 5, 0, 2});
            idm.ins(248, {6});
            idm.ins(253, {});
            idm.ins(56, {});
            idm.set_bound(7);
            r = compile_words(idm.w);
            CHECK(error_has(r, "OpExecutionModeId"),
                  "OpExecutionModeId SubgroupUniformControlFlowKHR rejected");
        }
    }
    // VK_KHR_shader_maximal_reconvergence execution mode validation
    // (SPV_KHR_maximal_reconvergence, MaximallyReconvergesKHR = 6023).
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::maximal_reconvergence_module());
        CHECK(r.ok, ("compute MaximallyReconvergesKHR accepted: " + r.error)
                        .c_str());
        CHECK(r.uses_maximal_reconvergence,
              "MaximallyReconvergesKHR metadata recorded");
        // Extension declaration alone (no execution mode) is accepted but does
        // not require the feature.
        r = compile_bytes(aurora_spirv13_test::maximal_reconvergence_module(
            false, true));
        CHECK(r.ok, ("extension-only maximal reconvergence module accepted: " +
                     r.error)
                        .c_str());
        CHECK(!r.uses_maximal_reconvergence,
              "extension without execution mode does not require feature");
        // SPV_KHR_maximal_reconvergence requires only SPIR-V 1.0 (mode grammar
        // version None); accept the execution mode in a SPIR-V 1.0 module.
        {
            Module m(kVersion10);
            m.ins(17, {1});
            m.ins(10,
                  Module::str_words("SPV_KHR_maximal_reconvergence"));
            m.ins(14, {0, 1});
            m.entry_point(5, 5, "main");
            m.ins(16, {5, 17, 1, 1, 1});
            m.ins(16, {5, 6023});
            m.ins(19, {1});
            m.ins(33, {2, 1});
            m.ins(54, {1, 5, 0, 2});
            m.ins(248, {6});
            m.ins(253, {});
            m.ins(56, {});
            m.set_bound(7);
            r = compile_words(m.w);
            CHECK(r.ok, ("SPIR-V 1.0 MaximallyReconvergesKHR accepted: " +
                         r.error)
                            .c_str());
            CHECK(r.uses_maximal_reconvergence,
                  "SPIR-V 1.0 mode records metadata");
        }
        // Missing OpExtension "SPV_KHR_maximal_reconvergence".
        r = compile_bytes(aurora_spirv13_test::maximal_reconvergence_module(
            true, false));
        CHECK(error_has(r, "SPV_KHR_maximal_reconvergence"),
              "MaximallyReconvergesKHR without extension rejected");
        // Shader capability is required.
        r = compile_bytes(aurora_spirv13_test::maximal_reconvergence_module(
            true, true, kVersion13, 5, false, false));
        CHECK(error_has(r, "Shader capability"),
              "MaximallyReconvergesKHR without Shader capability rejected");
        // Only the supported compute stage is accepted.
        r = compile_bytes(aurora_spirv13_test::maximal_reconvergence_module(
            true, true, kVersion13, 0));
        CHECK(error_has(r, "compute"),
              "MaximallyReconvergesKHR on vertex rejected");
        r = compile_bytes(aurora_spirv13_test::maximal_reconvergence_module(
            true, true, kVersion13, 4));
        CHECK(error_has(r, "compute"),
              "MaximallyReconvergesKHR on fragment rejected");
        // Malformed extra operand and duplicate mode.
        r = compile_bytes(aurora_spirv13_test::maximal_reconvergence_module(
            true, true, kVersion13, 5, false, true, 6023, {0}));
        CHECK(error_has(r, "malformed"),
              "malformed MaximallyReconvergesKHR rejected");
        r = compile_bytes(aurora_spirv13_test::maximal_reconvergence_module(
            true, true, kVersion13, 5, true));
        CHECK(error_has(r, "more than once") || error_has(r, "duplicate"),
              "duplicate MaximallyReconvergesKHR rejected");
        // Unknown execution mode number stays a loud unsupported-mode error.
        r = compile_bytes(aurora_spirv13_test::maximal_reconvergence_module(
            true, true, kVersion13, 5, false, true, 6022));
        CHECK(error_has(r, "unsupported execution mode"),
              "unknown maximal-reconvergence mode number rejected");
        // Non-entry target.
        {
            Module m;
            m.ins(17, {1});
            m.ins(10,
                  Module::str_words("SPV_KHR_maximal_reconvergence"));
            m.ins(14, {0, 1});
            m.entry_point(5, 5, "main");
            m.ins(16, {5, 17, 1, 1, 1});
            m.ins(16, {9, 6023});
            m.ins(19, {1});
            m.ins(33, {2, 1});
            m.ins(54, {1, 5, 0, 2});
            m.ins(248, {6});
            m.ins(253, {});
            m.ins(56, {});
            m.set_bound(7);
            r = compile_words(m.w);
            CHECK(error_has(r, "not the entry point"),
                  "MaximallyReconvergesKHR targeting non-entry id rejected");
        }
        // OpExecutionModeId cannot encode the operand-less mode 6023.
        {
            Module idm;
            idm.ins(17, {1});
            idm.ins(10,
                    Module::str_words("SPV_KHR_maximal_reconvergence"));
            idm.ins(14, {0, 1});
            idm.entry_point(5, 5, "main");
            idm.ins(16, {5, 17, 1, 1, 1});
            idm.ins(331, {5, 6023});
            idm.ins(19, {1});
            idm.ins(33, {2, 1});
            idm.ins(54, {1, 5, 0, 2});
            idm.ins(248, {6});
            idm.ins(253, {});
            idm.ins(56, {});
            idm.set_bound(7);
            r = compile_words(idm.w);
            CHECK(error_has(r, "OpExecutionModeId"),
                  "OpExecutionModeId MaximallyReconvergesKHR rejected");
        }
        // SPV_KHR_maximal_reconvergence requires OpBranchConditional True
        // Label and False Label to differ in reachable functions.
        {
            Module m;
            m.ins(17, {1});
            m.ins(10,
                  Module::str_words("SPV_KHR_maximal_reconvergence"));
            m.ins(14, {0, 1});
            m.entry_point(5, 5, "main");
            m.ins(16, {5, 17, 1, 1, 1});
            m.ins(16, {5, 6023});
            m.ins(19, {1});
            m.ins(33, {2, 1});
            m.ins(20, {3});       // bool %3
            m.ins(41, {3, 4});    // OpConstantTrue %4
            m.ins(54, {1, 5, 0, 2});
            m.ins(248, {10});
            m.ins(247, {11, 0});  // OpSelectionMerge %11 None
            m.ins(250, {4, 11, 11});  // identical true/false labels
            m.ins(248, {11});
            m.ins(253, {});
            m.ins(56, {});
            m.set_bound(12);
            r = compile_words(m.w);
            CHECK(error_has(r, "True Label") ||
                      error_has(r, "False Label") ||
                      error_has(r, "different"),
                  "MaximallyReconvergesKHR same branch labels rejected");
        }
        // SPV_KHR_maximal_reconvergence structured-CFG rule: a block with
        // multiple unique predecessors must be a loop header, merge block,
        // continue target or switch target/default.
        {
            Module m;
            m.ins(17, {1});
            m.ins(10,
                  Module::str_words("SPV_KHR_maximal_reconvergence"));
            m.ins(14, {0, 1});
            m.entry_point(5, 5, "main");
            m.ins(16, {5, 17, 1, 1, 1});
            m.ins(16, {5, 6023});
            m.ins(19, {1});
            m.ins(33, {2, 1});
            m.ins(20, {3});
            m.ins(41, {3, 4});
            m.ins(54, {1, 5, 0, 2});
            m.ins(248, {20});
            m.ins(247, {24, 0});  // declared merge is %24, not %23
            m.ins(250, {4, 21, 22});
            m.ins(248, {21});
            m.ins(249, {23});
            m.ins(248, {22});
            m.ins(249, {23});     // %23 has two unique predecessors
            m.ins(248, {23});
            m.ins(249, {24});
            m.ins(248, {24});
            m.ins(253, {});
            m.ins(56, {});
            m.set_bound(25);
            r = compile_words(m.w);
            CHECK(error_has(r, "structured control-flow") ||
                      error_has(r, "multiple unique predecessors"),
                  "MaximallyReconvergesKHR invalid multi-predecessor block "
                  "rejected");
        }
    }
}

void test_expect_assume() {
    // SPV_KHR_expect_assume instructions are optimization hints:
    // OpExpectKHR returns Value unchanged and OpAssumeTrueKHR has no
    // observable effect.  Verify positive compute/graphics lowering, AISA
    // invariance, result execution and the full operand/type/capability
    // validation matrix.
    const std::vector<uint8_t> positive =
        aurora_spirv13_test::shader_expect_assume_module(true, true, true);
    const std::vector<uint8_t> baseline =
        aurora_spirv13_test::shader_expect_assume_module(false, false, false);
    aurora::CompileResult pr = compile_bytes(positive);
    aurora::CompileResult br = compile_bytes(baseline);
    CHECK(pr.ok, ("expect/assume compute shader accepted: " + pr.error)
                     .c_str());
    CHECK(br.ok, ("baseline compute shader accepted: " + br.error).c_str());
    if (pr.ok && br.ok) {
        CHECK(pr.uses_shader_expect_assume,
              "ExpectAssumeKHR capability metadata recorded");
        CHECK(!br.uses_shader_expect_assume,
              "baseline shader has no shaderExpectAssume requirement");
        CHECK(pr.code == br.code,
              "OpExpectKHR/OpAssumeTrueKHR leave AISA words unchanged");
        uint32_t word = 0xFFFFFFFFu;
        CHECK(run_compute_word(pr, &word),
              "expect/assume compute dispatch on RefBackend");
        CHECK(word == 7u,
              "OpExpectKHR returns Value unchanged and ignores hint");
    }
    // SPV_KHR_expect_assume requires SPIR-V 1.0: all supported environments
    // (1.0..1.6) are valid.
    for (uint32_t v : {kVersion10, kVersion13, 0x00010600u}) {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_expect_assume_module(true, true, true,
                                                             v));
        CHECK(r.ok, ("expect/assume SPIR-V version accepted: " + r.error)
                        .c_str());
        CHECK(r.uses_shader_expect_assume,
              "expect/assume capability metadata recorded across versions");
    }
    // Extension-only and capability-only declarations.
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_expect_assume_module(false, false,
                                                             true));
        CHECK(r.ok, ("SPV_KHR_expect_assume extension-only accepted: " +
                     r.error)
                        .c_str());
        CHECK(!r.uses_shader_expect_assume,
              "extension-only module does not require shaderExpectAssume");
    }
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_expect_assume_module(false, true,
                                                             true));
        CHECK(r.ok, ("ExpectAssumeKHR capability declaration accepted: " +
                     r.error)
                        .c_str());
        CHECK(r.uses_shader_expect_assume,
              "capability declaration requires shaderExpectAssume");
    }
    // Graphics stage lowering: SPV_KHR_expect_assume has no stage
    // restrictions per spec; a vertex shader with the ops compiles unchanged.
    {
        const std::vector<uint8_t> vpos =
            aurora_spirv13_test::shader_expect_assume_vertex_module(
                true, true, true);
        const std::vector<uint8_t> vbase =
            aurora_spirv13_test::shader_expect_assume_vertex_module(
                false, false, false);
        aurora::CompileResult vr = compile_bytes(vpos);
        aurora::CompileResult vb = compile_bytes(vbase);
        CHECK(vr.ok, ("expect/assume vertex shader accepted: " + vr.error)
                         .c_str());
        CHECK(vb.ok, ("baseline vertex shader accepted: " + vb.error)
                         .c_str());
        if (vr.ok && vb.ok) {
            CHECK(vr.uses_shader_expect_assume,
                  "expect/assume vertex metadata recorded");
            CHECK(vr.code == vb.code,
                  "expect/assume hints preserve vertex AISA words");
        }
    }
    // Module requiring the capability but omitting the extension declaration.
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_expect_assume_module(true, true,
                                                             false));
        CHECK(error_has(r, "SPV_KHR_expect_assume"),
              "expect/assume without OpExtension rejected");
    }
    // Instructions requiring the ExpectAssumeKHR capability.
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_expect_assume_module(true, false,
                                                             true));
        CHECK(error_has(r, "ExpectAssumeKHR") &&
                  error_has(r, "capability"),
              "expect/assume without ExpectAssumeKHR capability rejected");
    }

    auto build_probe = [](std::function<void(Module&)> body,
                          bool with_ext = true, bool with_cap = true,
                          uint32_t version = kVersion13) {
        Module m(version);
        m.ins(17, {1});  // Shader
        if (with_cap) m.ins(17, {5629});  // ExpectAssumeKHR
        if (with_ext)
            m.ins(10, Module::str_words("SPV_KHR_expect_assume"));
        m.ins(14, {0, 1});
        m.entry_point(5, 20, "main");
        m.ins(16, {20, 17, 1, 1, 1});
        m.ins(19, {1});          // void
        m.ins(33, {2, 1});       // fn
        m.ins(21, {3, 32, 1});   // int
        m.ins(21, {4, 32, 0});   // uint
        m.ins(22, {5, 32});      // float
        m.ins(20, {6});          // bool
        m.ins(43, {3, 7, 1});    // int 1
        m.ins(43, {4, 8, 1});    // uint 1
        m.ins(43, {5, 9, 0x3F800000u});  // float 1
        m.ins(41, {6, 10});      // bool true
        m.ins(23, {11, 3, 2});   // v2int
        m.ins(44, {11, 12, 7, 7});  // v2int (1,1)
        m.ins(23, {13, 6, 2});   // v2bool
        m.ins(44, {13, 14, 10, 10});  // v2bool(true,true)
        m.ins(32, {15, 7, 3});   // ptr Function int (for rejected pointer result)
        m.ins(54, {1, 20, 0, 2});
        m.ins(248, {21});
        body(m);
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(30);
        return m.w;
    };
    auto compile_probe = [&](std::function<void(Module&)> body,
                             bool with_ext = true, bool with_cap = true) {
        return compile_words(build_probe(body, with_ext, with_cap));
    };

    // Valid scalar/vector integer and Boolean forms.
    {
        aurora::CompileResult r = compile_probe([](Module& m) {
            m.ins(5631, {3, 22, 7, 7});    // int expect
            m.ins(5630, {10});             // bool assume true
            m.ins(5631, {6, 23, 10, 10});  // bool expect
            m.ins(5631, {11, 24, 12, 12}); // vector int expect
            m.ins(5631, {13, 25, 14, 14}); // vector bool expect
        });
        CHECK(r.ok, ("valid expect/assume scalar/vector forms accepted: " +
                     r.error)
                        .c_str());
    }
    // Malformed operand counts.
    {
        aurora::CompileResult r =
            compile_probe([](Module& m) { m.ins(5631, {3, 22, 7}); });
        CHECK(error_has(r, "malformed OpExpectKHR"),
              "missing ExpectedValue operand rejected");
        r = compile_probe(
            [](Module& m) { m.ins(5631, {3, 22, 7, 7, 7}); });
        CHECK(error_has(r, "malformed OpExpectKHR"),
              "extra OpExpectKHR operand rejected");
        r = compile_probe([](Module& m) { m.ins(5631, {3, 22}); });
        CHECK(error_has(r, "malformed OpExpectKHR"),
              "OpExpectKHR without Value/ExpectedValue rejected");
        r = compile_probe([](Module& m) { m.ins(5630, {}); });
        CHECK(error_has(r, "malformed OpAssumeTrueKHR"),
              "OpAssumeTrueKHR without Condition rejected");
        r = compile_probe([](Module& m) { m.ins(5630, {10, 10}); });
        CHECK(error_has(r, "malformed OpAssumeTrueKHR"),
              "extra OpAssumeTrueKHR operand rejected");
    }
    // Type rules.
    {
        aurora::CompileResult r =
            compile_probe([](Module& m) { m.ins(5631, {5, 22, 9, 9}); });
        CHECK(error_has(r, "scalar or vector of integer type or Boolean"),
              "OpExpectKHR float result type rejected");
        r = compile_probe([](Module& m) { m.ins(5631, {15, 22, 7, 7}); });
        CHECK(!r.ok, "OpExpectKHR pointer result type rejected");
        r = compile_probe([](Module& m) { m.ins(5631, {3, 22, 8, 7}); });
        CHECK(error_has(r, "Value operand of OpExpectKHR"),
              "OpExpectKHR Value type mismatch rejected");
        r = compile_probe([](Module& m) { m.ins(5631, {3, 22, 7, 8}); });
        CHECK(error_has(r, "ExpectedValue operand of OpExpectKHR"),
              "OpExpectKHR ExpectedValue type mismatch rejected");
        r = compile_probe([](Module& m) { m.ins(5630, {7}); });
        CHECK(error_has(r, "boolean scalar"),
              "OpAssumeTrueKHR non-Boolean condition rejected");
        r = compile_probe([](Module& m) { m.ins(5630, {14}); });
        CHECK(error_has(r, "boolean scalar"),
              "OpAssumeTrueKHR vector Boolean condition rejected");
        r = compile_probe([](Module& m) { m.ins(5631, {3, 22, 7, 7}); },
                          true, false);
        CHECK(error_has(r, "ExpectAssumeKHR") &&
                  error_has(r, "capability"),
              "OpExpectKHR without capability rejected");
        r = compile_probe([](Module& m) { m.ins(5630, {10}); }, true, false);
        CHECK(error_has(r, "ExpectAssumeKHR") &&
                  error_has(r, "capability"),
              "OpAssumeTrueKHR without capability rejected");
        r = compile_probe([](Module& m) { m.ins(5631, {3, 22, 7, 7}); },
                          false, true);
        CHECK(error_has(r, "SPV_KHR_expect_assume"),
              "OpExpectKHR without extension rejected");
    }
    // Instructions are not valid at module scope.
    {
        Module m;
        m.ins(17, {1});
        m.ins(17, {5629});
        m.ins(10, Module::str_words("SPV_KHR_expect_assume"));
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(5631, {1, 6, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {7});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(8);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "module scope"),
              "module-scope OpExpectKHR rejected");
    }
}

void test_entry_interface() {
    // A compute shader with a GlobalInvocationId input.
    auto make = [](bool list_interface, bool duplicate, bool unknown_id) {
        Module m;
        m.ins(17, {1});
        m.ins(14, {0, 1});
        if (unknown_id)
            m.entry_point(5, 11, "main", {42});
        else if (duplicate)
            m.entry_point(5, 11, "main", {10, 10});
        else if (list_interface)
            m.entry_point(5, 11, "main", {10});
        else
            m.entry_point(5, 11, "main");
        m.ins(16, {11, 17, 1, 1, 1});
        m.ins(71, {10, 11, 28});  // BuiltIn GlobalInvocationId
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(23, {4, 3, 3});
        m.ins(32, {5, 1, 4});
        m.ins(59, {5, 10, 1});
        m.ins(54, {1, 11, 0, 2});
        m.ins(248, {12});
        m.ins(61, {4, 13, 10});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(14);
        return m.w;
    };
    {
        aurora::CompileResult r = compile_words(make(true, false, false));
        CHECK(r.ok, ("listed input interface accepted: " + r.error).c_str());
        r = compile_words(make(false, false, false));
        CHECK(error_has(r, "interface"),
              "used Input variable missing from interface rejected");
        r = compile_words(make(true, true, false));
        CHECK(error_has(r, "duplicate"),
              "duplicate OpEntryPoint interface id rejected");
        r = compile_words(make(false, false, true));
        CHECK(error_has(r, "OpEntryPoint interface") ||
                  error_has(r, "global OpVariable"),
              "unknown interface id rejected");
    }
    {
        // Function-scoped variable listed in the entry interface.
        Module m;
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main", {7});
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(32, {4, 7, 3});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(59, {4, 7, 7});  // OpVariable inside function
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(8);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "function-scoped"),
              "function-scoped interface variable rejected");
    }
}

void test_subgroup_and_copy_logical() {
    // Positive GroupNonUniformElect.
    {
        Module m;
        m.ins(17, {1});
        m.ins(17, {61});
        m.ins(14, {0, 1});
        m.entry_point(5, 7, "main");
        m.ins(16, {7, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(20, {4});
        m.ins(43, {3, 5, 3});  // scope Subgroup
        m.ins(54, {1, 7, 0, 2});
        m.ins(248, {8});
        m.ins(333, {4, 9, 5});  // OpGroupNonUniformElect
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(10);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("GroupNonUniformElect accepted: " + r.error).c_str());
        // Missing GroupNonUniform base capability.
        Module n;
        n.ins(17, {1});
        n.ins(14, {0, 1});
        n.entry_point(5, 7, "main");
        n.ins(16, {7, 17, 1, 1, 1});
        n.ins(19, {1});
        n.ins(33, {2, 1});
        n.ins(21, {3, 32, 0});
        n.ins(20, {4});
        n.ins(43, {3, 5, 3});
        n.ins(54, {1, 7, 0, 2});
        n.ins(248, {8});
        n.ins(333, {4, 9, 5});
        n.ins(253, {});
        n.ins(56, {});
        n.set_bound(10);
        aurora::CompileResult nr = compile_words(n.w);
        CHECK(error_has(nr, "GroupNonUniform"),
              "missing GroupNonUniform capability rejected");
        // SPIR-V 1.0 cannot contain SPIR-V 1.3 subgroup opcodes.
        m.set_version(kVersion10);
        aurora::CompileResult old = compile_words(m.w);
        CHECK(error_has(old, "SPIR-V 1.3"),
              "GroupNonUniform opcode in SPIR-V 1.0 rejected");
    }
    // SPV_KHR_subgroup_rotate / OpGroupNonUniformRotateKHR (SPIR-V 1.3).
    {
        Module m;
        m.ins(17, {1});
        m.ins(17, {6026});  // GroupNonUniformRotateKHR (implies GroupNonUniform)
        m.ins(10, Module::str_words("SPV_KHR_subgroup_rotate"));
        m.ins(14, {0, 1});
        m.entry_point(5, 7, "main");
        m.ins(16, {7, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(43, {3, 4, 3});   // scope Subgroup
        m.ins(43, {3, 5, 1});   // delta 1
        m.ins(43, {3, 6, 7});   // value 7
        m.ins(54, {1, 7, 0, 2});
        m.ins(248, {8});
        m.ins(4431, {3, 9, 4, 6, 5});  // OpGroupNonUniformRotateKHR
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(10);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("GroupNonUniformRotateKHR accepted: " + r.error).c_str());
        CHECK(r.uses_subgroup_rotate && !r.uses_subgroup_rotate_clustered,
              "GroupNonUniformRotateKHR metadata recorded");

        // Constant ClusterSize operand (4) sets the clustered flag.
        Module c;
        c.ins(17, {1});
        c.ins(17, {6026});
        c.ins(10, Module::str_words("SPV_KHR_subgroup_rotate"));
        c.ins(14, {0, 1});
        c.entry_point(5, 7, "main");
        c.ins(16, {7, 17, 1, 1, 1});
        c.ins(19, {1});
        c.ins(33, {2, 1});
        c.ins(21, {3, 32, 0});
        c.ins(43, {3, 4, 3});
        c.ins(43, {3, 5, 1});
        c.ins(43, {3, 6, 7});
        c.ins(43, {3, 10, 4});
        c.ins(54, {1, 7, 0, 2});
        c.ins(248, {8});
        c.ins(4431, {3, 9, 4, 6, 5, 10});
        c.ins(253, {});
        c.ins(56, {});
        c.set_bound(11);
        aurora::CompileResult cr = compile_words(c.w);
        CHECK(cr.ok, ("clustered rotate accepted: " + cr.error).c_str());
        CHECK(cr.uses_subgroup_rotate && cr.uses_subgroup_rotate_clustered,
              "clustered rotate metadata recorded");

        // ClusterSize greater than the wave32 subgroup size is SPIR-V
        // undefined behavior but must still compile (unreachable switch arms
        // and required-size modules use such constants).
        Module big;
        big.ins(17, {1});
        big.ins(17, {6026});
        big.ins(10, Module::str_words("SPV_KHR_subgroup_rotate"));
        big.ins(14, {0, 1});
        big.entry_point(5, 7, "main");
        big.ins(16, {7, 17, 1, 1, 1});
        big.ins(19, {1});
        big.ins(33, {2, 1});
        big.ins(21, {3, 32, 0});
        big.ins(43, {3, 4, 3});
        big.ins(43, {3, 5, 1});
        big.ins(43, {3, 6, 7});
        big.ins(43, {3, 10, 64});
        big.ins(54, {1, 7, 0, 2});
        big.ins(248, {8});
        big.ins(4431, {3, 9, 4, 6, 5, 10});
        big.ins(253, {});
        big.ins(56, {});
        big.set_bound(11);
        aurora::CompileResult bigr = compile_words(big.w);
        CHECK(bigr.ok, ("ClusterSize > subgroup size compiles: " +
                        bigr.error).c_str());

        // Missing GroupNonUniformRotateKHR capability is rejected loudly.
        Module nocap;
        nocap.ins(17, {1});
        nocap.ins(17, {61});  // GroupNonUniform only
        nocap.ins(10, Module::str_words("SPV_KHR_subgroup_rotate"));
        nocap.ins(14, {0, 1});
        nocap.entry_point(5, 7, "main");
        nocap.ins(16, {7, 17, 1, 1, 1});
        nocap.ins(19, {1});
        nocap.ins(33, {2, 1});
        nocap.ins(21, {3, 32, 0});
        nocap.ins(43, {3, 4, 3});
        nocap.ins(43, {3, 5, 1});
        nocap.ins(43, {3, 6, 7});
        nocap.ins(54, {1, 7, 0, 2});
        nocap.ins(248, {8});
        nocap.ins(4431, {3, 9, 4, 6, 5});
        nocap.ins(253, {});
        nocap.ins(56, {});
        nocap.set_bound(10);
        aurora::CompileResult nr = compile_words(nocap.w);
        CHECK(error_has(nr, "GroupNonUniformRotateKHR"),
              ("missing GroupNonUniformRotateKHR capability rejected: " +
               nr.error).c_str());

        // Non-power-of-two ClusterSize rejects loudly.
        Module badc;
        badc.ins(17, {1});
        badc.ins(17, {6026});
        badc.ins(10, Module::str_words("SPV_KHR_subgroup_rotate"));
        badc.ins(14, {0, 1});
        badc.entry_point(5, 7, "main");
        badc.ins(16, {7, 17, 1, 1, 1});
        badc.ins(19, {1});
        badc.ins(33, {2, 1});
        badc.ins(21, {3, 32, 0});
        badc.ins(43, {3, 4, 3});
        badc.ins(43, {3, 5, 1});
        badc.ins(43, {3, 6, 7});
        badc.ins(43, {3, 10, 3});  // invalid cluster size 3
        badc.ins(54, {1, 7, 0, 2});
        badc.ins(248, {8});
        badc.ins(4431, {3, 9, 4, 6, 5, 10});
        badc.ins(253, {});
        badc.ins(56, {});
        badc.set_bound(11);
        aurora::CompileResult br = compile_words(badc.w);
        CHECK(error_has(br, "ClusterSize"),
              ("non-power-of-two ClusterSize rejected: " + br.error).c_str());
    }
    // SPV_KHR_subgroup_uniform_control_flow: the execution mode declaration
    // preserves subgroup lowering and executes unchanged on RefBackend.
    {
        const std::vector<uint8_t> mode_blob =
            aurora_spirv13_test::subgroup_uniform_control_flow_module(true,
                                                                      true);
        const std::vector<uint8_t> base_blob =
            aurora_spirv13_test::subgroup_uniform_control_flow_module(false,
                                                                      false);
        aurora::CompileResult mr = compile_bytes(mode_blob);
        aurora::CompileResult br = compile_bytes(base_blob);
        CHECK(mr.ok, ("uniform-control-flow subgroup shader accepted: " +
                      mr.error)
                         .c_str());
        CHECK(br.ok, ("baseline subgroup shader accepted: " + br.error)
                         .c_str());
        CHECK(mr.uses_subgroup_uniform_control_flow,
              "SubgroupUniformControlFlowKHR metadata recorded");
        CHECK(!br.uses_subgroup_uniform_control_flow,
              "baseline shader has no uniform-control-flow requirement");
        CHECK(mr.code == br.code,
              "SubgroupUniformControlFlowKHR leaves AISA words unchanged");
        uint32_t word = 0;
        CHECK(run_compute_word(mr, &word),
              "uniform-control-flow subgroup dispatch");
        CHECK(word == 496u,
              "uniform-control-flow subgroup reduction result");
    }
    // OpCopyLogical positive and execution.
    {
        const auto blob = aurora_spirv13_test::copy_logical_module();
        aurora::CompileResult r = compile_bytes(blob);
        CHECK(r.ok, ("OpCopyLogical scalar accepted: " + r.error).c_str());
        uint32_t word = 0;
        CHECK(run_compute_word(r, &word), "OpCopyLogical dispatch");
        CHECK(word == 42u, "OpCopyLogical result copied");
    }
    // OpCopyLogical requires SPIR-V 1.4.
    {
        auto blob = aurora_spirv13_test::copy_logical_module();
        uint32_t version = kVersion13;
        std::memcpy(blob.data() + 4, &version, 4);
        aurora::CompileResult r = compile_bytes(blob);
        CHECK(error_has(r, "SPIR-V 1.4"),
              "OpCopyLogical in SPIR-V 1.3 rejected");
    }
    // OpCopyLogical result type must logically match operand.
    {
        Module m(kVersion14);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(22, {4, 32});
        m.ins(43, {3, 6, 7});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {8});
        m.ins(400, {4, 7, 6});  // float = OpCopyLogical(float, uint)
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(9);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "logically match"),
              "OpCopyLogical mismatched types rejected");
    }
    // OpCopyLogical of a vector (SPIR-V 1.4 logical type match).
    {
        Module m(kVersion14);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 7, "main");
        m.ins(16, {7, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(23, {4, 3, 2});  // uvec2
        m.ins(43, {3, 5, 11});
        m.ins(43, {3, 6, 22});
        m.ins(44, {4, 8, 5, 6});  // OpConstantComposite uvec2
        m.ins(54, {1, 7, 0, 2});
        m.ins(248, {9});
        m.ins(400, {4, 10, 8});  // OpCopyLogical uvec2
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(11);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("OpCopyLogical vector accepted: " + r.error).c_str());
    }
    // Spec-valid OpCopyLogical between two logically matching array types
    // (result type must differ from the operand type).
    {
        Module m(kVersion14);
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 8, "main");
        m.ins(16, {8, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(43, {3, 4, 1});
        m.ins(28, {5, 3, 4});
        m.ins(28, {6, 3, 4});
        m.ins(44, {5, 7, 4});
        m.ins(54, {1, 8, 0, 2});
        m.ins(248, {9});
        m.ins(400, {6, 10, 7});  // OpCopyLogical %a2 %ca
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(11);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("OpCopyLogical logically matching array accepted: " +
                     r.error)
                        .c_str());
    }
    // OpPtrEqual/OpPtrNotEqual on logical StorageBuffer pointer values
    // (SPV_KHR_variable_pointers).
    {
        Module m;
        m.ins(17, {1});
        m.ins(17, {4441});  // VariablePointersStorageBuffer
        m.ins(14, {0, 1});
        m.entry_point(5, 13, "main");
        m.ins(16, {13, 17, 1, 1, 1});
        m.ins(71, {9, 2});  // struct Block
        m.ins(72, {9, 0, 35, 0});
        m.ins(72, {9, 1, 35, 4});
        m.ins(71, {11, 34, 0});
        m.ins(71, {11, 33, 0});
        m.ins(19, {1});
        m.ins(20, {2});  // bool
        m.ins(33, {3, 1});
        m.ins(21, {4, 32, 0});
        m.ins(43, {4, 5, 0});
        m.ins(43, {4, 6, 1});
        m.ins(30, {9, 4, 4});
        m.ins(32, {8, 12, 9});
        m.ins(32, {10, 12, 4});
        m.ins(59, {8, 11, 12});
        m.ins(54, {1, 13, 0, 3});
        m.ins(248, {14});
        m.ins(65, {10, 15, 11, 5});
        m.ins(65, {10, 16, 11, 6});
        m.ins(401, {2, 17, 15, 16});  // OpPtrEqual
        m.ins(402, {2, 18, 15, 15});  // OpPtrNotEqual
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(19);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("logical OpPtrEqual/OpPtrNotEqual accepted: " +
                     r.error)
                        .c_str());
    }
    // DeviceIndex module compiles and executes as constant zero.
    {
        const auto blob = aurora_spirv13_test::device_index_module();
        aurora::CompileResult r = compile_bytes(blob);
        CHECK(r.ok, ("DeviceIndex module accepted: " + r.error).c_str());
        uint32_t word = 1234;
        CHECK(run_compute_word(r, &word), "DeviceIndex dispatch");
        CHECK(word == 0, "DeviceIndex is zero on the single-device group");
    }
    // DeviceIndex without DeviceGroup capability rejected.
    {
        auto blob = aurora_spirv13_test::device_index_module();
        std::vector<uint32_t> w(blob.size() / 4);
        std::memcpy(w.data(), blob.data(), blob.size());
        // Remove the OpCapability DeviceGroup instruction (opcode 17 cap 4437).
        std::vector<uint32_t> out(w.begin(), w.begin() + 5);
        for (size_t i = 5; i < w.size();) {
            const uint32_t wc = w[i] >> 16;
            const uint16_t op = static_cast<uint16_t>(w[i] & 0xFFFF);
            if (!(op == 17 && wc == 2 && w[i + 1] == 4437)) {
                out.insert(out.end(), w.begin() + i, w.begin() + i + wc);
            }
            i += wc;
        }
        aurora::CompileResult r = compile_words(out);
        CHECK(error_has(r, "DeviceGroup"),
              "DeviceIndex without DeviceGroup capability rejected");
    }
    // Entry point selection API option.
    {
        MinimalSpec s;
        aurora::CompileOptions opts;
        opts.entry_point_name = "main";
        aurora::CompileResult ok = compile_words(minimal_module(s), opts);
        CHECK(ok.ok, ("matching entry_point_name accepted: " + ok.error)
                         .c_str());
        opts.entry_point_name = "other";
        aurora::CompileResult bad = compile_words(minimal_module(s), opts);
        CHECK(error_has(bad, "requested entry point") &&
                  error_has(bad, "other"),
              "mismatched entry_point_name rejected");
    }
}

void test_decorations_and_module_scope() {
    auto base = minimal_module({});
    {
        // Unknown OpDecorate decoration 99 on %5.
        Module m;
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(71, {5, 99, 0});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "decoration"),
              "unknown SPIR-V decoration rejected");
    }
    {
        Module m;
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(71, {5, 30});  // Location missing operand
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "Location"),
              "malformed Location decoration rejected");
    }
    {
        Module m;
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(332, {5, 6, 4});  // OpDecorateId
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "OpDecorateId"),
              "OpDecorateId rejected loudly");
    }
    {
        Module m;
        m.ins(17, {1});
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(999, {5});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "module scope") || error_has(r, "not supported"),
              "unknown module-scope opcode rejected");
    }
    (void)base;
}

void test_terminate_extension() {
    Module m;
    m.ins(17, {1});
    m.ins(14, {0, 1});
    m.entry_point(4, 5, "main");
    m.ins(16, {5, 7});  // OriginUpperLeft
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(54, {1, 5, 0, 2});
    m.ins(248, {6});
    m.ins(4416, {});  // OpTerminateInvocation without extension
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(7);
    aurora::CompileOptions opts;
    opts.shader_terminate_invocation = true;
    aurora::CompileResult r = compile_words(m.w, opts);
    CHECK(error_has(r, "SPV_KHR_terminate_invocation"),
          "OpTerminateInvocation without extension rejected");
}

void test_float_controls_modes() {
    auto compile_modes =
        [&](std::vector<uint32_t> caps,
            std::vector<std::vector<uint32_t>> modes) {
            Module m;
            for (uint32_t cap : caps) m.ins(17, {cap});
            m.ins(14, {0, 1});
            m.entry_point(5, 5, "main");
            for (const auto& mode : modes) m.ins(16, mode);
            m.ins(19, {1});
            m.ins(33, {2, 1});
            m.ins(54, {1, 5, 0, 2});
            m.ins(248, {6});
            m.ins(253, {});
            m.ins(56, {});
            m.set_bound(7);
            return compile_words(m.w);
        };
    // IEEE-default modes (RNE rounding, denormals preserved) are accepted for
    // 16- and 32-bit floats with their required capabilities.
    for (uint32_t width : {16u, 32u}) {
        aurora::CompileResult denorm = compile_modes(
            {1, 4464}, {{5, 17, 1, 1, 1}, {5, 4459, width}});
        CHECK(denorm.ok, ("DenormPreserve accepted: " + denorm.error).c_str());
        aurora::CompileResult rte = compile_modes(
            {1, 4467}, {{5, 17, 1, 1, 1}, {5, 4462, width}});
        CHECK(rte.ok, ("RoundingModeRTE accepted: " + rte.error).c_str());
        aurora::CompileResult sz =
            compile_modes({1, 4466}, {{5, 17, 1, 1, 1}, {5, 4461, width}});
        CHECK(sz.ok, ("SignedZeroInfNanPreserve accepted: " + sz.error)
                         .c_str());
    }
    {
        aurora::CompileResult r = compile_modes(
            {1, 4464, 4467},
            {{5, 17, 1, 1, 1}, {5, 4459, 16}, {5, 4462, 32}});
        CHECK(r.ok, ("combined IEEE-default float modes accepted: " + r.error)
                        .c_str());
    }
    // Missing capability, wider than 32-bit and non-default modes reject.
    {
        aurora::CompileResult r =
            compile_modes({1}, {{5, 17, 1, 1, 1}, {5, 4459, 32}});
        CHECK(error_has(r, "DenormPreserve"),
              "DenormPreserve without capability rejected");
        r = compile_modes({1}, {{5, 17, 1, 1, 1}, {5, 4462, 32}});
        CHECK(error_has(r, "RoundingModeRTE"),
              "RoundingModeRTE without capability rejected");
        r = compile_modes({1, 4464}, {{5, 17, 1, 1, 1}, {5, 4459, 64}});
        CHECK(error_has(r, "width"), "DenormPreserve float64 rejected");
        r = compile_modes({1}, {{5, 17, 1, 1, 1}, {5, 4460, 32}});
        CHECK(error_has(r, "DenormFlushToZero"),
              "DenormFlushToZero mode rejected loudly");
        r = compile_modes({1}, {{5, 17, 1, 1, 1}, {5, 4463, 32}});
        CHECK(error_has(r, "RoundingModeRTZ"),
              "RoundingModeRTZ mode rejected loudly");
        r = compile_modes({1, 4465}, {{5, 17, 1, 1, 1}, {5, 4460, 32}});
        CHECK(error_has(r, "DenormFlushToZero"),
              "DenormFlushToZero capability rejected loudly");
        r = compile_modes({1, 4468}, {{5, 17, 1, 1, 1}, {5, 4463, 32}});
        CHECK(error_has(r, "RoundingModeRTZ"),
              "RoundingModeRTZ capability rejected loudly");
    }
}

void test_float_controls2_modes() {
    using aurora_spirv13_test::FloatControls2ProbeOptions;
    auto probe = [&](const FloatControls2ProbeOptions& o) {
        return aurora_spirv13_test::shader_float_controls2_probe(o);
    };
    auto check = [&](const std::vector<uint8_t>& blob, bool want_ok,
                     const char* needle, const char* name) {
        aurora::CompileResult r = compile_bytes(blob);
        if (want_ok) {
            CHECK(r.ok, (std::string(name) + ": " + r.error).c_str());
        } else {
            CHECK(!r.ok, name);
            if (!r.ok)
                CHECK(r.error.find(needle) != std::string::npos,
                      (std::string(name) + " error '" + r.error +
                       "' must mention " + needle)
                          .c_str());
        }
        return r;
    };

    // Full extension module compiles, metadata is recorded, AISA is
    // byte-identical to baseline and the RefBackend result is 3.
    {
        const auto pos = aurora_spirv13_test::shader_float_controls2_module();
        const auto base =
            aurora_spirv13_test::shader_float_controls2_module(
                false, false, false, false);
        const auto ext_only =
            aurora_spirv13_test::shader_float_controls2_module(
                false, true, false, false);
        auto cp = compile_bytes(pos);
        auto cb = compile_bytes(base);
        auto ce = compile_bytes(ext_only);
        CHECK(cp.ok, ("float-controls2 front-end: " + cp.error).c_str());
        CHECK(cb.ok, ("float-controls2 baseline: " + cb.error).c_str());
        CHECK(ce.ok, ("float-controls2 extension-only: " + ce.error).c_str());
        if (cp.ok && cb.ok) {
            CHECK(cp.uses_shader_float_controls2 &&
                      cp.uses_shader_float_controls2_extension,
                  "float-controls2 metadata bits recorded");
            CHECK(!cb.uses_shader_float_controls2 &&
                      !cb.uses_shader_float_controls2_extension,
                  "baseline float-controls2 metadata clear");
            CHECK(cp.code == cb.code,
                  "float-controls2 mode/decorations keep AISA byte-identical");
            uint32_t out = 0;
            CHECK(run_compute_word(cp, &out) && out == 3u,
                  "float-controls2 RefBackend result is 3");
        }
        if (ce.ok)
            CHECK(ce.uses_shader_float_controls2_extension &&
                      !ce.uses_shader_float_controls2,
                  "extension-only module sets only extension metadata");
    }

    // Capability/extension/version and encoding rules.
    {
        FloatControls2ProbeOptions o;
        o.with_default_mode = false;
        o.with_decoration = false;
        check(probe(o), true, "", "declaration-only float-controls2 accepted");
        o = {};
        o.float_controls2_capability = false;
        check(probe(o), false, "FloatControls2",
              "FPFastMathDefault without capability rejected");
        o = {};
        o.with_default_mode = false;
        o.with_decoration = true;
        o.decoration_mask = 0;
        o.float_controls2_capability = false;
        check(probe(o), false, "FloatControls2",
              "FPFastMathMode without capability rejected");
        o = {};
        o.extension = false;
        o.with_default_mode = false;
        o.with_decoration = false;
        check(probe(o), false, "SPV_KHR_float_controls2",
              "FloatControls2 capability without extension rejected");
        o = {};
        o.with_default_mode = false;
        o.with_decoration = false;
        o.version = 0x00010100u;  // SPIR-V 1.1
        check(probe(o), false, "1.2",
              "SPV_KHR_float_controls2 on SPIR-V 1.1 rejected");
        o = {};
        o.literal_default_mode = true;
        check(probe(o), false, "OpExecutionModeId",
              "FPFastMathDefault requires OpExecutionModeId encoding");
    }

    // FPFastMathDefault numeric type/mode constant/duplicate rules.
    {
        FloatControls2ProbeOptions o;
        o.float16_capability = true;
        o.default_target = 3;
        check(probe(o), true, "", "FPFastMathDefault float16 target accepted");
        o = {};
        o.default_target = 1;
        check(probe(o), false, "scalar",
              "FPFastMathDefault vector target rejected");
        o = {};
        o.default_target = 2;
        check(probe(o), false, "scalar",
              "FPFastMathDefault integer target rejected");
        o = {};
        o.mode_opcode = 50;
        check(probe(o), false, "specialization",
              "FPFastMathDefault spec-constant mode rejected");
        o = {};
        o.mode_type = 1;
        check(probe(o), false, "32-bit integer",
              "FPFastMathDefault float mode constant rejected");
        o = {};
        o.mode_opcode = 46;
        check(probe(o), true, "",
              "FPFastMathDefault OpConstantNull mode accepted");
        o = {};
        o.duplicate_default_mode = true;
        check(probe(o), false, "more than once",
              "duplicate FPFastMathDefault target rejected");
        o = {};
        o.mode_value = 0x80000u;
        check(probe(o), false, "mask",
              "FPFastMathDefault unknown bit rejected");
        o = {};
        o.mode_value = 0x40000u;
        check(probe(o), false, "AllowTransform",
              "FPFastMathDefault AllowTransform requires bits");
        o = {};
        o.mode_value = 0x10u;
        check(probe(o), false, "Fast",
              "FPFastMathDefault Fast bit rejected");
        o = {};
        o.mode_value = 0x7000Fu;
        check(probe(o), true, "",
              "FPFastMathDefault full relaxed mask accepted");
    }

    // Decoration target/mask rules and old-mode interactions.
    {
        FloatControls2ProbeOptions o;
        o.with_default_mode = false;
        o.with_decoration = true;
        o.decoration_mask = 0x7001Fu;
        check(probe(o), true, "",
              "FPFastMathMode Fast decoration without default accepted");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0;
        o.with_default_mode = true;
        check(probe(o), true, "",
              "FPFastMathMode decoration with default accepted");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0x7001Fu;
        o.with_default_mode = false;
        o.body_opcode = 128;  // OpIAdd
        check(probe(o), false, "floating-point",
              "FPFastMathMode on integer instruction rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0;
        o.with_default_mode = false;
        o.decorate_type = true;
        check(probe(o), false, "FPFastMathMode",
              "FPFastMathMode on type id rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0;
        o.with_default_mode = false;
        o.decorate_duplicate = true;
        check(probe(o), false, "duplicate",
              "duplicate FPFastMathMode decoration rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0x40000u;
        o.with_default_mode = false;
        check(probe(o), false, "AllowTransform",
              "FPFastMathMode AllowTransform requires bits");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0x80000u;
        o.with_default_mode = false;
        check(probe(o), false, "mask",
              "FPFastMathMode unknown bit rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0;
        o.with_default_mode = false;
        o.no_contraction_on_body = true;
        check(probe(o), false, "NoContraction",
              "FPFastMathMode + NoContraction same target rejected");
        o = {};
        o.with_default_mode = true;
        o.with_decoration = false;
        o.no_contraction_on_body = true;
        check(probe(o), false, "NoContraction",
              "NoContraction in FPFastMathDefault entry rejected");
        o = {};
        o.with_decoration = true;
        o.decoration_mask = 0x10u;
        check(probe(o), false, "Fast",
              "Fast decoration in FPFastMathDefault entry rejected");
        o = {};
        o.with_default_mode = true;
        o.with_decoration = false;
        o.signed_zero_inf_nan_preserve_capability = true;
        o.signed_zero_inf_nan_preserve_mode = true;
        check(probe(o), false, "SignedZeroInfNanPreserve",
              "SignedZeroInfNanPreserve with FPFastMathDefault rejected");
        o = {};
        o.with_default_mode = false;
        o.with_decoration = false;
        o.signed_zero_inf_nan_preserve_capability = true;
        o.signed_zero_inf_nan_preserve_mode = true;
        check(probe(o), true, "",
              "SignedZeroInfNanPreserve without default accepted");
        o = {};
        o.with_unreachable_function = true;
        o.unreachable_fast = true;
        o.unreachable_no_contraction = true;
        o.with_decoration = false;
        check(probe(o), true, "",
              "unreachable Fast/NoContraction with default accepted");
    }

    // Multiple FPFastMathDefault Target Types (float16 + float32) and a
    // bool-result comparison instruction decorated with FPFastMathMode.
    {
        Module m;
        m.ins(17, {1});
        m.ins(17, {6029});
        m.ins(17, {9});  // Float16
        m.ins(10, Module::str_words("SPV_KHR_float_controls2"));
        m.ins(14, {0, 1});
        m.entry_point(5, 7, "main");
        m.ins(331, {7, 6028, 4, 6});  // default float32
        m.ins(331, {7, 6028, 5, 6});  // default float16
        m.ins(16, {7, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(22, {4, 32});
        m.ins(22, {5, 16});
        m.ins(20, {8});  // bool
        m.ins(43, {3, 6, 0});
        m.ins(43, {4, 9, 0x3F800000u});
        m.ins(43, {4, 10, 0x40000000u});
        m.ins(71, {11, 40, 0});  // FPFastMathMode on comparison
        m.ins(54, {1, 7, 0, 2});
        m.ins(248, {12});
        m.ins(180, {8, 11, 9, 10});  // OpFOrdEqual
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(13);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("dual default float16/float32 probe: " + r.error)
                        .c_str());
        CHECK(r.ok && r.uses_shader_float_controls2 &&
                  r.uses_shader_float_controls2_extension,
              "dual-default comparison module records float-controls2 "
              "metadata");
    }
}

void test_nonsemantic_info() {
    auto ns_import = [](uint32_t id, const char* name) {
        std::vector<uint32_t> a = {id};
        auto w = Module::str_words(name);
        a.insert(a.end(), w.begin(), w.end());
        return a;
    };
    // NonSemantic.* and OpenCL.DebugInfo.100 sets are ignored at global scope
    // and inside a function, including large opcodes and chained operands.
    {
        Module m;
        m.ins(17, {1});
        m.ins(10, Module::str_words("SPV_KHR_non_semantic_info"));
        m.ins(11, ns_import(10, "NonSemantic.Shader.DebugInfo.100"));
        m.ins(11, ns_import(11, "OpenCL.DebugInfo.100"));
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(12, {1, 3, 10, 1, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(12, {1, 4, 11, 55, 6});
        m.ins(12, {1, 7, 10, 4294967290u, 4});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(12);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("non-semantic OpExtInst ignored: " + r.error).c_str());
    }
    // A dead loaded image (only consumed by dropped non-semantic instructions)
    // must not register a descriptor binding or require a bound image format.
    {
        Module m;
        m.ins(17, {1});
        m.ins(10, Module::str_words("SPV_KHR_non_semantic_info"));
        m.ins(11, ns_import(10, "NonSemantic.Shader.DebugInfo.100"));
        m.ins(14, {0, 1});
        m.entry_point(5, 8, "main");
        m.ins(16, {8, 17, 1, 1, 1});
        m.ins(19, {1});             // OpTypeVoid
        m.ins(22, {3, 32});         // OpTypeFloat f32
        m.ins(25, {4, 3, 1, 0, 0, 0, 2, 4});  // OpTypeImage storage Rgba8 2D
        m.ins(32, {5, 0, 4});       // OpTypePointer UniformConstant image
        m.ins(59, {5, 6, 0});       // OpVariable image
        m.ins(33, {7, 1});          // OpTypeFunction
        m.ins(54, {1, 8, 0, 7});    // OpFunction
        m.ins(248, {9});            // OpLabel
        m.ins(61, {4, 10, 6});      // dead OpLoad image
        m.ins(12, {1, 11, 10, 1});  // dropped non-semantic use
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(12);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("dead image load ignored under non-semantic info: " +
                     r.error).c_str());
        if (r.ok)
            CHECK(r.bindings.empty(),
                  "dead image load registers no descriptor binding");
    }
    // Unknown semantic extended-instruction sets still reject loudly.
    {
        Module m;
        m.ins(17, {1});
        m.ins(11, ns_import(10, "OpenCL.std"));
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(7);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "extended-instruction set"),
              "unsupported semantic extended-instruction set rejected");
    }
    // A semantic instruction consuming a dropped non-semantic result rejects.
    {
        Module m;
        m.ins(17, {1});
        m.ins(10, Module::str_words("SPV_KHR_non_semantic_info"));
        m.ins(11, ns_import(10, "NonSemantic.Shader.DebugInfo.100"));
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});    // OpTypeInt u32
        m.ins(43, {3, 4, 1});     // OpConstant 1
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(12, {1, 7, 10, 1}); // non-semantic result %7 (void)
        m.ins(128, {3, 8, 4, 7}); // OpIAdd uses %7 semantically
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(11);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "non-semantic"),
              "semantic use of non-semantic result rejected loudly");
    }
    // Normal non-semantic OpExtInst still rejects forward references and
    // dangling operand ids; only OpExtInstWithForwardRefsKHR relaxes this.
    {
        Module m;
        m.ins(17, {1});
        m.ins(10, Module::str_words("SPV_KHR_non_semantic_info"));
        m.ins(11, ns_import(10, "NonSemantic.Foo"));
        m.ins(14, {0, 1});
        m.entry_point(5, 5, "main");
        m.ins(16, {5, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(54, {1, 5, 0, 2});
        m.ins(248, {6});
        m.ins(12, {1, 8, 10, 1, 9});
        m.ins(12, {1, 9, 10, 2, 7});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(11);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(error_has(r, "forward reference"),
              "normal non-semantic OpExtInst forward reference rejected");
    }
}

void test_relaxed_extended_instruction() {
    const std::vector<uint8_t> valid_blob =
        aurora_spirv13_test::shader_relaxed_extended_instruction_module();
    aurora::CompileResult valid = compile_bytes(valid_blob);
    CHECK(valid.ok, ("relaxed non-semantic shader accepted: " +
                     valid.error)
                        .c_str());
    if (valid.ok) {
        CHECK(valid.uses_shader_relaxed_extended_instruction,
              "OpExtInstWithForwardRefsKHR records feature metadata");
        CHECK(valid.uses_shader_relaxed_extended_instruction_extension,
              "SPV_KHR_relaxed_extended_instruction extension metadata");
        uint32_t out = 0;
        CHECK(run_compute_word(valid, &out) && out == 7u,
              "relaxed non-semantic shader executes like the baseline (7)");
    }
    {
        const std::vector<uint8_t> baseline_blob =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                false, false, false);
        aurora::CompileResult baseline = compile_bytes(baseline_blob);
        CHECK(baseline.ok, ("relaxed baseline shader: " + baseline.error)
                               .c_str());
        CHECK(!baseline.uses_shader_relaxed_extended_instruction &&
                  !baseline.uses_shader_relaxed_extended_instruction_extension,
              "baseline leaves relaxed metadata clear");
        if (valid.ok && baseline.ok)
            CHECK(valid.code == baseline.code,
                  "relaxed non-semantic instructions preserve AISA words");
    }
    {
        const std::vector<uint8_t> ext_only_blob =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                false, true, true);
        aurora::CompileResult r = compile_bytes(ext_only_blob);
        CHECK(r.ok, ("SPV_KHR_relaxed_extended_instruction declaration-only "
                     "module accepted: " +
                     r.error)
                        .c_str());
        CHECK(r.uses_shader_relaxed_extended_instruction_extension &&
                  !r.uses_shader_relaxed_extended_instruction,
              "extension declaration alone does not require the feature");
    }
    {
        // SPIR-V 1.6 incorporates SPV_KHR_non_semantic_info; the dependency
        // OpExtension is no longer required there.
        const std::vector<uint8_t> v16 =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                true, true, false, aurora_spirv13_test::kVersion16);
        aurora::CompileResult r = compile_bytes(v16);
        CHECK(r.ok, ("SPIR-V 1.6 relaxed non-semantic module accepted: " +
                     r.error)
                        .c_str());
    }
    {
        const std::vector<uint8_t> no_ext =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                true, false, true);
        aurora::CompileResult r = compile_bytes(no_ext);
        CHECK(error_has(r, "SPV_KHR_relaxed_extended_instruction"),
              "OpExtInstWithForwardRefsKHR without OpExtension rejected");
    }
    {
        const std::vector<uint8_t> no_ns =
            aurora_spirv13_test::shader_relaxed_extended_instruction_module(
                true, true, false);
        aurora::CompileResult r = compile_bytes(no_ns);
        CHECK(error_has(r, "SPV_KHR_non_semantic_info"),
              "relaxed extension without SPV_KHR_non_semantic_info rejected");
    }
    auto ns_import = [](uint32_t id, const char* name) {
        std::vector<uint32_t> a = {id};
        auto w = Module::str_words(name);
        a.insert(a.end(), w.begin(), w.end());
        return a;
    };
    auto minimal = [&](int mode) {
        Module m;
        m.ins(17, {1});  // Shader
        m.ins(10, Module::str_words("SPV_KHR_relaxed_extended_instruction"));
        m.ins(10, Module::str_words("SPV_KHR_non_semantic_info"));
        m.ins(11, ns_import(10, mode == 11 ? "GLSL.std.450"
                                           : "NonSemantic.Foo"));
        m.ins(14, {0, 1});
        m.entry_point(5, 13, "main");
        m.ins(16, {13, 17, 1, 1, 1});
        m.ins(19, {1});        // void %1
        m.ins(33, {2, 1});     // fn %2
        m.ins(21, {3, 32, 0}); // uint %3
        m.ins(43, {3, 5, 0});  // uint 0 %5
        m.ins(54, {1, 13, 0, 2});
        m.ins(248, {14});
        switch (mode) {
            case 0:
                m.ins(4433, {1, 15, 10, 1, 17});
                break;
            case 1:  // no forward reference
                m.ins(4433, {1, 15, 10, 1, 5});
                break;
            case 2:  // dangling forward reference
                m.ins(4433, {1, 15, 10, 1, 16});
                break;
            case 3:  // out-of-range operand
                m.ins(4433, {1, 15, 10, 1, 99});
                break;
            case 4:  // malformed (missing literal/operands)
                m.ins(4433, {1, 15, 10});
                break;
            case 5:  // duplicate result id
                m.ins(4433, {1, 1, 10, 1, 17});
                break;
            case 6:  // self reference
                m.ins(4433, {1, 15, 10, 1, 15});
                break;
            case 7:  // result type is not a type
                m.ins(4433, {5, 15, 10, 1, 17});
                break;
            case 8:  // no operands at all
                m.ins(4433, {1, 15, 10, 1});
                break;
            case 9:  // normal OpExtInst forward reference
                m.ins(12, {1, 15, 10, 1, 17});
                break;
            case 10: // normal OpExtInst dangling operand
                m.ins(12, {1, 15, 10, 1, 5, 16});
                break;
            case 11: // semantic extended-instruction set
                m.ins(4433, {3, 15, 10, 4, 17});
                break;
            default:
                break;
        }
        m.ins(128, {3, 17, 5, 5});
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(18);
        return m.w;
    };
    CHECK(compile_words(minimal(0)).ok,
          "minimal relaxed generic non-semantic forward ref accepted");
    {
        auto r = compile_words(minimal(1));
        CHECK(error_has(r, "forward reference"),
              "OpExtInstWithForwardRefsKHR requires a forward reference");
    }
    {
        auto r = compile_words(minimal(2));
        CHECK(error_has(r, "dangling") || error_has(r, "no definition"),
              "dangling forward reference rejected");
    }
    {
        auto r = compile_words(minimal(3));
        CHECK(error_has(r, "bound"),
              "out-of-range forward reference operand rejected");
    }
    {
        auto r = compile_words(minimal(4));
        CHECK(error_has(r, "malformed"),
              "truncated OpExtInstWithForwardRefsKHR rejected");
    }
    {
        auto r = compile_words(minimal(5));
        CHECK(error_has(r, "duplicat"),
              "duplicate OpExtInstWithForwardRefsKHR result id rejected");
    }
    {
        auto r = compile_words(minimal(6));
        CHECK(error_has(r, "own result id"),
              "self-referential forward operand rejected");
    }
    {
        auto r = compile_words(minimal(7));
        CHECK(error_has(r, "result type"),
              "non-type result type rejected");
    }
    {
        auto r = compile_words(minimal(8));
        CHECK(error_has(r, "forward reference") || error_has(r, "malformed"),
              "OpExtInstWithForwardRefsKHR with no operand rejected");
    }
    {
        auto r = compile_words(minimal(9));
        CHECK(error_has(r, "forward reference"),
              "normal OpExtInst forward reference rejected");
    }
    {
        auto r = compile_words(minimal(10));
        CHECK(error_has(r, "dangling") || error_has(r, "no definition"),
              "normal OpExtInst dangling operand rejected");
    }
    {
        auto r = compile_words(minimal(11));
        CHECK(error_has(r, "non-semantic"),
              "OpExtInstWithForwardRefsKHR in semantic set rejected");
    }
}

void test_replicated_composites() {
    // SPV_EXT_replicated_composites: valid constants/spec constants/runtime
    // constructs lower byte-identically to the equivalent ordinary composite
    // spelling, record capability/extension metadata, execute the replicated
    // values and enforce the homogeneous-composite validation matrix.
    const std::vector<uint8_t> pos_blob =
        aurora_spirv13_test::shader_replicated_composites_module(
            true, true, true);
    const std::vector<uint8_t> base_blob =
        aurora_spirv13_test::shader_replicated_composites_module(
            false, false, false);
    aurora::CompileResult pos = compile_bytes(pos_blob);
    aurora::CompileResult base = compile_bytes(base_blob);
    CHECK(pos.ok, ("replicated composite shader accepted: " + pos.error)
                      .c_str());
    CHECK(base.ok, ("ordinary composite baseline accepted: " + base.error)
                       .c_str());
    if (pos.ok && base.ok) {
        CHECK(pos.uses_shader_replicated_composites,
              "ReplicatedCompositesEXT capability metadata recorded");
        CHECK(pos.uses_shader_replicated_composites_extension,
              "SPV_EXT_replicated_composites extension metadata recorded");
        CHECK(!base.uses_shader_replicated_composites &&
                  !base.uses_shader_replicated_composites_extension,
              "baseline leaves replicated-composite metadata clear");
        CHECK(pos.code == base.code,
              "replicated composites lower byte-identically to equivalent "
              "ordinary composite operations");
        uint32_t word = 0;
        CHECK(run_compute_word(pos, &word) && word == 291u,
              "replicated composite compute total (291) executes exactly");
    }
    // Specialization override of the replicated spec-constant Value updates
    // the whole replicated array (12 instead of 60; total 243).
    {
        aurora::CompileOptions over;
        over.spec_constant_u32[1] = 3;
        aurora::CompileResult ov = compile_bytes(pos_blob, over);
        CHECK(ov.ok, ("replicated spec-constant override accepted: " +
                      ov.error)
                         .c_str());
        if (ov.ok) {
            uint32_t word = 0;
            CHECK(run_compute_word(ov, &word) && word == 243u,
                  "replicated spec-constant override updates replication "
                  "value");
        }
    }
    for (uint32_t v : {kVersion10, kVersion13, 0x00010600u}) {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_replicated_composites_module(
                true, true, true, v));
        CHECK(r.ok, ("replicated composites SPIR-V version accepted: " +
                     r.error)
                        .c_str());
        CHECK(r.uses_shader_replicated_composites &&
                  r.uses_shader_replicated_composites_extension,
              "replicated-composite metadata across SPIR-V versions");
    }
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_replicated_composites_module(
                false, false, true));
        CHECK(r.ok, ("SPV_EXT_replicated_composites declaration-only "
                     "accepted: " +
                     r.error)
                        .c_str());
        CHECK(r.uses_shader_replicated_composites_extension &&
                  !r.uses_shader_replicated_composites,
              "extension declaration alone requires only the Vulkan "
              "extension");
    }
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_replicated_composites_module(
                false, true, true));
        CHECK(r.ok, ("ReplicatedCompositesEXT capability declaration "
                     "accepted: " +
                     r.error)
                        .c_str());
        CHECK(r.uses_shader_replicated_composites &&
                  r.uses_shader_replicated_composites_extension,
              "capability declaration requires shaderReplicatedComposites "
              "feature");
    }
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_replicated_composites_module(
                true, true, false));
        CHECK(error_has(r, "SPV_EXT_replicated_composites"),
              "ReplicatedCompositesEXT without extension declaration "
              "rejected");
    }
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_replicated_composites_module(
                true, false, true));
        CHECK(error_has(r, "ReplicatedCompositesEXT") &&
                  error_has(r, "capability"),
              "replicated-composite opcodes without capability rejected");
    }
    // Graphics-stage lowering: the extension has no stage restriction.
    {
        auto valid_probe = [&](std::function<void(Module&)> types) {
            Module m(kVersion13);
            m.ins(17, {1});
            m.ins(17, {6024});
            m.ins(10, Module::str_words("SPV_EXT_replicated_composites"));
            m.ins(14, {0, 1});
            m.entry_point(5, 20, "main");
            m.ins(16, {20, 17, 1, 1, 1});
            m.ins(19, {1});
            m.ins(33, {2, 1});
            m.ins(21, {3, 32, 0});
            m.ins(43, {3, 6, 9});
            types(m);
            m.ins(54, {1, 20, 0, 2});
            m.ins(248, {21});
            m.ins(253, {});
            m.ins(56, {});
            m.set_bound(30);
            return m.w;
        };
        // OpSpecConstantCompositeReplicateEXT accepts a non-spec constant.
        aurora::CompileResult plain_value = compile_words(valid_probe(
            [](Module& m) {
                m.ins(23, {9, 3, 4});        // vec4 uint
                m.ins(4462, {9, 10, 6});     // spec replicate plain constant
            }));
        CHECK(plain_value.ok,
              ("OpSpecConstantCompositeReplicateEXT with plain constant "
               "accepted: " +
               plain_value.error)
                  .c_str());
        // OpConstantCompositeReplicateEXT accepts OpUndef.
        aurora::CompileResult undef_value = compile_words(valid_probe(
            [](Module& m) {
                m.ins(23, {9, 3, 4});
                m.ins(1, {3, 11});           // OpUndef uint
                m.ins(4461, {9, 10, 11});    // constant replicate undef
            }));
        CHECK(undef_value.ok,
              ("OpConstantCompositeReplicateEXT with OpUndef accepted: " +
               undef_value.error)
                  .c_str());
    }
    // Matrix results are legal homogeneous composites: Value is one column
    // vector and is replicated across all columns for constants and runtime
    // constructs.
    {
        Module m(kVersion13);
        m.ins(17, {1});
        m.ins(17, {6024});
        m.ins(10, Module::str_words("SPV_EXT_replicated_composites"));
        m.ins(14, {0, 1});
        m.entry_point(5, 20, "main");
        m.ins(16, {20, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(22, {3, 32});            // float
        m.ins(43, {3, 4, 0x3F800000u});  // 1.0f
        m.ins(23, {5, 3, 2});          // vec2 float
        m.ins(24, {6, 5, 2});          // mat2x2
        m.ins(44, {5, 7, 4, 4});       // column vector
        m.ins(4461, {6, 8, 7});        // matrix constant replicate
        m.ins(54, {1, 20, 0, 2});
        m.ins(248, {21});
        m.ins(4463, {6, 9, 7});        // matrix runtime replicate
        m.ins(81, {3, 10, 8, 0, 1});   // extract replicated const column/row
        m.ins(81, {3, 11, 9, 1, 0});   // extract replicated runtime element
        m.ins(129, {3, 12, 10, 11});   // OpFAdd
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(22);
        aurora::CompileResult r = compile_words(m.w);
        CHECK(r.ok, ("matrix replicated composite lowering accepted: " +
                     r.error)
                        .c_str());
    }
    {
        aurora::CompileResult r = compile_bytes(
            aurora_spirv13_test::shader_replicated_composites_fragment_module());
        CHECK(r.ok, ("replicated composite fragment shader accepted: " +
                     r.error)
                        .c_str());
        if (r.ok) {
            CHECK(r.uses_shader_replicated_composites &&
                      r.uses_shader_replicated_composites_extension,
                  "fragment shader records replicated-composite metadata");
            CHECK(r.graphics.stage == aurora::GraphicsInfo::Fragment,
                  "fragment stage preserved for replicated composite");
        }
    }
    // Negative validation matrix synthesized directly.
    auto probe = [&](std::function<void(Module&)> types,
                     std::function<void(Module&)> body = {},
                     uint32_t bound = 80) {
        Module m(kVersion13);
        m.ins(17, {1});
        m.ins(17, {6024});
        m.ins(10, Module::str_words("SPV_EXT_replicated_composites"));
        m.ins(14, {0, 1});
        m.entry_point(5, 50, "main");
        m.ins(16, {50, 17, 1, 1, 1});
        m.ins(19, {1});
        m.ins(33, {2, 1});
        m.ins(21, {3, 32, 0});
        m.ins(22, {4, 32});
        m.ins(20, {5});
        m.ins(43, {3, 6, 0});
        m.ins(43, {3, 7, 1});
        m.ins(43, {3, 8, 4});
        types(m);
        m.ins(54, {1, 50, 0, 2});
        m.ins(248, {51});
        if (body) body(m);
        m.ins(253, {});
        m.ins(56, {});
        m.set_bound(bound);
        return m.w;
    };
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});   // vec4 uint
            m.ins(43, {3, 10, 1});  // uint 1
            m.ins(4461, {3, 11, 10});  // scalar result
        }));
        CHECK(error_has(r, "homogeneous composite"),
              "constant replicate scalar Result Type rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
            m.ins(43, {4, 10, 0x3F800000u});  // float 1.0
            m.ins(4461, {9, 11, 10});
        }));
        CHECK(error_has(r, "element type"),
              "constant replicate mismatched Value type rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(30, {9, 3, 4});  // heterogeneous struct
            m.ins(43, {3, 10, 2});
            m.ins(4461, {9, 11, 10});
        }));
        CHECK(error_has(r, "homogeneous composite") ||
                  error_has(r, "member type"),
              "constant replicate heterogeneous struct rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(28, {12, 3, 8});  // uint[4]
            m.ins(28, {13, 3, 8});  // distinct identical aggregate type
            m.ins(30, {14, 12, 13});
            m.ins(46, {12, 15});  // OpConstantNull uint[4]
            m.ins(4461, {14, 16, 15});
        }));
        CHECK(error_has(r, "homogeneous composite") ||
                  error_has(r, "member type"),
              "struct members with distinct identical type ids rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
            m.ins(50, {3, 10, 1});  // OpSpecConstantValue
            m.ins(4461, {9, 11, 10});
        }));
        CHECK(error_has(r, "non-specialization"),
              "OpConstantCompositeReplicateEXT with spec-constant Value "
              "rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
            m.ins(4462, {9, 11, 3});  // Value is a type id, not a constant
        }));
        CHECK(error_has(r, "constant") || error_has(r, "OpUndef"),
              "OpSpecConstantCompositeReplicateEXT with non-constant Value "
              "rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
            m.ins(4461, {9, 11, 99});  // outside module bound
        }));
        CHECK(error_has(r, "bound"),
              "replicated constant out-of-range Value rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(30, {9});  // empty struct
            m.ins(43, {3, 10, 5});
            m.ins(4461, {9, 11, 10});
        }));
        CHECK(error_has(r, "empty") || error_has(r, "non-empty"),
              "empty struct replicated composite rejected loudly");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(28, {9, 3, 6});  // uint[0]
            m.ins(43, {3, 10, 5});
            m.ins(4461, {9, 11, 10});
        }));
        CHECK(error_has(r, "constituent") || error_has(r, "length"),
              "zero-length array replicated composite rejected loudly");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
            m.ins(43, {3, 10, 1});
            m.ins(4461, {9, 11});  // malformed: missing Value
        }));
        CHECK(error_has(r, "malformed"),
              "truncated OpConstantCompositeReplicateEXT rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
            m.ins(43, {3, 10, 1});
            m.ins(4461, {9, 11, 10});
            m.ins(4461, {9, 11, 10});  // duplicate result id
        }));
        CHECK(error_has(r, "duplicat"),
              "duplicate replicated constant result id rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
        }, [&](Module& m) {
            m.ins(4463, {3, 52, 6});  // runtime scalar result
        }));
        CHECK(error_has(r, "homogeneous composite"),
              "runtime replicate scalar Result Type rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
        }, [&](Module& m) {
            m.ins(4463, {9, 52, 6});  // vec4 uint from uint value is valid
            m.ins(4463, {9, 53, 3});  // Value is a type id, not a value
        }));
        CHECK(error_has(r, "definition") || error_has(r, "type"),
              "runtime replicate unknown Value rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 4, 4});  // vec4 float
        }, [&](Module& m) {
            m.ins(4463, {9, 52, 6});  // float vector from uint value
        }));
        CHECK(error_has(r, "element type"),
              "runtime replicate mismatched Value type rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(30, {9, 3, 4});
        }, [&](Module& m) {
            m.ins(4463, {9, 52, 6});
        }));
        CHECK(error_has(r, "homogeneous composite") ||
                  error_has(r, "member type"),
              "runtime replicate heterogeneous struct rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
        }, [&](Module& m) {
            m.ins(4463, {9, 52});  // malformed: missing Value
        }));
        CHECK(error_has(r, "malformed"),
              "truncated OpCompositeConstructReplicateEXT rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
            m.ins(4463, {3, 52, 6});  // module scope misuse
        }));
        CHECK(error_has(r, "outside a basic block") ||
                  error_has(r, "function"),
              "module-scope OpCompositeConstructReplicateEXT rejected");
    }
    {
        auto r = compile_words(probe([&](Module& m) {
            m.ins(23, {9, 3, 4});
        }, [&](Module& m) {
            m.ins(4461, {9, 52, 6});  // function-scope constant
        }));
        CHECK(error_has(r, "module scope"),
              "function-scope OpConstantCompositeReplicateEXT rejected");
    }
}

}  // namespace


std::vector<uint32_t> workgroup_explicit_probe(uint32_t mode) {
    // Minimal SPIR-V 1.4 compute module with a Workgroup Block probe.
    // mode: 0 missing Offset, 1 overlapping offsets, 2 array missing
    // ArrayStride, 3 runtime array member, 4 all-or-none mix, 5 multiple
    // Blocks without Aliased, 6 missing Block decoration, 7 8-bit member,
    // 8 16-bit member.
    Module m(kVersion14);
    m.ins(17, {1});
    if (mode == 7) m.ins(17, {39});  // Int8
    if (mode == 8) m.ins(17, {22});  // Int16
    m.ins(17, {4428});
    m.ins(10, Module::str_words("SPV_KHR_workgroup_memory_explicit_layout"));
    m.ins(14, {0, 1});
    if (mode == 4 || mode == 5) {
        m.entry_point(5, 20, "main", {18, 19});
    } else {
        m.entry_point(5, 20, "main", {18});
    }
    m.ins(16, {20, 17, 1, 1, 1});
    const uint32_t member_type = (mode == 7 || mode == 8) ? 4u
                                 : ((mode == 2 || mode == 3) ? 14u : 3u);
    if (mode == 0) {
        m.ins(71, {15, 2});  // Block, deliberately no member Offset.
    } else {
        m.ins(72, {15, 0, 35, 0});
        if (mode != 6) m.ins(71, {15, 2});
        if (mode == 1) m.ins(72, {15, 1, 35, 0});
    }
    if (mode == 2) {
        // array type 14 lacks an ArrayStride decoration on purpose.
    } else if (mode == 3) {
        m.ins(71, {14, 6, 4});  // RuntimeArray ArrayStride 4
    }
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(21, {3, 32, 0});
    m.ins(43, {3, 10, 0});
    m.ins(43, {3, 11, 1});
    m.ins(43, {3, 12, 2});
    if (mode == 7) m.ins(21, {4, 8, 1});
    if (mode == 8) m.ins(21, {4, 16, 1});
    if (mode == 2) m.ins(28, {14, 3, 12});       // uint[2]
    if (mode == 3) m.ins(29, {14, 3});           // runtime uint[]
    if (mode == 1) {
        m.ins(30, {15, member_type, member_type});
    } else {
        m.ins(30, {15, member_type});
    }
    m.ins(32, {16, 4, 15});
    m.ins(32, {17, 4, 3});
    m.ins(59, {16, 18, 4});
    if (mode == 4) m.ins(59, {17, 19, 4});
    if (mode == 5) m.ins(59, {16, 19, 4});
    m.ins(54, {1, 20, 0, 2});
    m.ins(248, {21});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(22);
    return m.w;
}

void test_workgroup_memory_explicit_layout() {
    // Extension/capability dependency and SPIR-V 1.4 minimum.
    {
        MinimalSpec s;
        s.version = kVersion14;
        s.caps = {1};
        s.exts = {"SPV_KHR_workgroup_memory_explicit_layout"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("SPV_KHR_workgroup_memory_explicit_layout extension-only "
                     "accepted: " +
                     r.error)
                        .c_str());
        CHECK(r.uses_workgroup_memory_explicit_layout_extension &&
                  !r.uses_workgroup_memory_explicit_layout &&
                  !r.uses_workgroup_memory_explicit_layout_8bit_access &&
                  !r.uses_workgroup_memory_explicit_layout_16bit_access,
              "extension-only metadata recorded without capabilities");
    }
    {
        MinimalSpec s;
        s.version = kVersion14;
        s.caps = {1, 4428, 4429, 4430};
        s.exts = {"SPV_KHR_workgroup_memory_explicit_layout"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(r.ok, ("workgroup explicit capabilities accepted: " + r.error)
                        .c_str());
        CHECK(r.uses_workgroup_memory_explicit_layout &&
                  r.uses_workgroup_memory_explicit_layout_8bit_access &&
                  r.uses_workgroup_memory_explicit_layout_16bit_access &&
                  r.uses_workgroup_memory_explicit_layout_extension,
              "8/16-bit and base capability metadata recorded");
    }
    {
        MinimalSpec s;
        s.version = kVersion14;
        s.caps = {1, 4428};
        // Missing OpExtension.
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(!r.ok &&
                  r.error.find("SPV_KHR_workgroup_memory_explicit_layout") !=
                      std::string::npos,
              "WorkgroupMemoryExplicitLayoutKHR requires extension");
    }
    {
        MinimalSpec s;
        s.version = kVersion13;
        s.caps = {1, 4428};
        s.exts = {"SPV_KHR_workgroup_memory_explicit_layout"};
        aurora::CompileResult r = compile_words(minimal_module(s));
        CHECK(!r.ok && r.error.find("SPIR-V 1.4") != std::string::npos,
              "SPV_KHR_workgroup_memory_explicit_layout requires SPIR-V 1.4");
    }
    // Positive layout modules and scalar feature gating.
    {
        const std::vector<uint8_t> base =
            aurora_spirv13_test::workgroup_explicit_layout_module();
        aurora::CompileResult r = compile_bytes(base);
        CHECK(r.ok, ("workgroup explicit base module: " + r.error).c_str());
        CHECK(r.ok && r.uses_workgroup_memory_explicit_layout &&
                  r.uses_workgroup_memory_explicit_layout_extension &&
                  !r.uses_workgroup_memory_explicit_layout_scalar_block_layout,
              "base workgroup explicit metadata");
        const std::vector<uint8_t> alias =
            aurora_spirv13_test::workgroup_explicit_layout_alias_module();
        aurora::CompileResult a = compile_bytes(alias);
        CHECK(a.ok, ("workgroup explicit alias module: " + a.error).c_str());
        CHECK(a.ok && a.smem_bytes == 16,
              "aliased Workgroup Blocks share one allocation");
        const std::vector<uint8_t> scalar =
            aurora_spirv13_test::workgroup_explicit_layout_scalar_module();
        aurora::CompileResult so = compile_bytes(scalar);
        CHECK(!so.ok &&
                  so.error.find(
                      "workgroupMemoryExplicitLayoutScalarBlockLayout") !=
                      std::string::npos,
              "scalar workgroup layout requires scalar block feature");
        aurora::CompileOptions opts;
        opts.workgroup_memory_explicit_layout_scalar_block_layout = true;
        aurora::CompileResult sn = compile_bytes(scalar, opts);
        CHECK(sn.ok, ("scalar workgroup layout enabled: " + sn.error)
                         .c_str());
        CHECK(sn.ok &&
                  sn.uses_workgroup_memory_explicit_layout_scalar_block_layout,
              "scalar workgroup metadata recorded");
    }
    // Layout and interface negatives.
    {
        struct Neg {
            uint32_t mode;
            const char* needle;
            const char* name;
        };
        const Neg negs[] = {
            {0, "Offset", "missing member Offset rejected"},
            {1, "overlaps", "overlapping members rejected"},
            {2, "ArrayStride", "missing ArrayStride rejected"},
            {3, "runtime array", "runtime array member rejected"},
            {4, "all or none", "all-or-none Workgroup Block rule enforced"},
            {5, "Aliased", "multiple Blocks require Aliased decoration"},
            {6, "Block decoration",
             "struct explicit layout requires Block decoration"},
            {7, "workgroupMemoryExplicitLayout8BitAccess",
             "8-bit Workgroup Block member rejected"},
            {8, "workgroupMemoryExplicitLayout16BitAccess",
             "16-bit Workgroup Block member rejected"},
        };
        for (const Neg& n : negs) {
            aurora::CompileResult r = compile_words(
                workgroup_explicit_probe(n.mode));
            CHECK(!r.ok, n.name);
            CHECK(error_has(r, n.needle),
                  (std::string(n.name) + ": " + r.error).c_str());
        }
    }
}

int main() {
    test_header();
    test_environment();
    test_type_capabilities();
    test_entry_and_execution_modes();
    test_expect_assume();
    test_workgroup_memory_explicit_layout();
    test_entry_interface();
    test_subgroup_and_copy_logical();
    test_decorations_and_module_scope();
    test_terminate_extension();
    test_float_controls_modes();
    test_float_controls2_modes();
    test_nonsemantic_info();
    test_relaxed_extended_instruction();
    test_replicated_composites();
    if (g_failures) {
        std::fprintf(stderr, "test_spirv13: FAIL (%d failures)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_spirv13: PASS\n");
    return 0;
}
