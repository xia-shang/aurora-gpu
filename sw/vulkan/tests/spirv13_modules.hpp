// Hand-built SPIR-V 1.3/1.4 modules shared by the front-end and RTL tests.
#pragma once

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace aurora_spirv13_test {

constexpr uint32_t kVersion10 = 0x00010000u;
constexpr uint32_t kVersion12 = 0x00010200u;
constexpr uint32_t kVersion13 = 0x00010300u;
constexpr uint32_t kVersion14 = 0x00010400u;

struct Module {
    std::vector<uint32_t> w;

    explicit Module(uint32_t version = kVersion13) {
        w = {0x07230203u, version, 0u, 1u, 0u};
    }
    void ins(uint16_t op, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    }
    void ins(uint16_t op, const std::vector<uint32_t>& args) {
        w.push_back((static_cast<uint32_t>(args.size()) + 1u) << 16 | op);
        w.insert(w.end(), args.begin(), args.end());
    }
    void set_version(uint32_t version) { w[1] = version; }
    void set_bound(uint32_t bound) { w[3] = bound; }
    static std::vector<uint32_t> str_words(const std::string& s) {
        std::vector<uint32_t> out;
        size_t i = 0;
        for (;;) {
            uint32_t v = 0;
            bool done = false;
            for (int b = 0; b < 4; ++b) {
                char c = '\0';
                if (i < s.size()) {
                    c = s[i++];
                } else {
                    done = true;
                }
                v |= static_cast<uint32_t>(static_cast<uint8_t>(c)) << (8 * b);
            }
            out.push_back(v);
            if (done) break;
        }
        return out;
    }
    void entry_point_vec(uint32_t model, uint32_t fn_id,
                         const std::string& name,
                         const std::vector<uint32_t>& iface = {}) {
        std::vector<uint32_t> a = {model, fn_id};
        auto sw = str_words(name);
        a.insert(a.end(), sw.begin(), sw.end());
        a.insert(a.end(), iface.begin(), iface.end());
        ins(15, a);
    }
    void entry_point(uint32_t model, uint32_t fn_id, const std::string& name,
                     std::initializer_list<uint32_t> iface = {}) {
        entry_point_vec(model, fn_id, name,
                        std::vector<uint32_t>(iface.begin(), iface.end()));
    }
    std::vector<uint8_t> bytes() const {
        std::vector<uint8_t> b(w.size() * 4);
        std::memcpy(b.data(), w.data(), b.size());
        return b;
    }
};

// Minimal spec-valid compute shader that copies a constant array through
// OpCopyLogical (SPIR-V 1.4; the result type is a distinct but logically
// matching array type), extracts element 0 and stores it into out.v.
inline std::vector<uint8_t> copy_logical_module() {
    Module m(kVersion14);
    m.ins(17, {1});          // OpCapability Shader
    m.ins(14, {0, 1});       // OpMemoryModel Logical GLSL450
    m.entry_point(5, 13, "main", {11});  // GLCompute
    m.ins(16, {13, 17, 1, 1, 1});        // LocalSize 1 1 1
    m.ins(71, {6, 2});       // %Out Block
    m.ins(72, {6, 0, 35, 0});  // member 0 Offset 0
    m.ins(71, {11, 34, 0});  // %out DescriptorSet 0
    m.ins(71, {11, 33, 0});  // %out Binding 0
    m.ins(19, {1});          // OpTypeVoid %1
    m.ins(33, {2, 1});       // OpTypeFunction %2 %1
    m.ins(21, {3, 32, 0});   // OpTypeInt %3 uint 32
    m.ins(43, {3, 7, 1});    // %7 = uint 1 (array length)
    m.ins(43, {3, 8, 42});   // %8 = uint 42
    m.ins(43, {3, 12, 0});   // %12 = uint 0
    m.ins(28, {4, 3, 7});    // %4 arrA = OpTypeArray uint[1]
    m.ins(28, {5, 3, 7});    // %5 arrB = OpTypeArray uint[1]
    m.ins(30, {6, 3});       // %6 Out = OpTypeStruct uint
    m.ins(32, {9, 12, 6});   // ptr StorageBuffer Out
    m.ins(32, {10, 12, 3});  // ptr StorageBuffer uint
    m.ins(44, {4, 15, 8});   // %15 = OpConstantComposite arrA {42}
    m.ins(59, {9, 11, 12});  // %out = OpVariable ptr StorageBuffer
    m.ins(54, {1, 13, 0, 2});  // OpFunction %void %main None %fn
    m.ins(248, {14});        // OpLabel
    m.ins(400, {5, 16, 15});  // %16 = OpCopyLogical arrB %15
    m.ins(81, {3, 17, 16, 0});  // %17 = OpCompositeExtract uint %16, 0
    m.ins(65, {10, 18, 11, 12});  // %18 = &out.v
    m.ins(62, {18, 17});     // OpStore
    m.ins(253, {});          // OpReturn
    m.ins(56, {});           // OpFunctionEnd
    m.set_bound(19);
    return m.bytes();
}

// Minimal compute shader that stores gl_DeviceIndex (BuiltIn DeviceIndex,
// SPV_KHR_device_group) into out.v[0].  The Aurora device group has device
// index 0.
inline std::vector<uint8_t> device_index_module() {
    Module m(kVersion13);
    m.ins(17, {1});          // OpCapability Shader
    m.ins(17, {4437});       // OpCapability DeviceGroup
    m.ins(10, Module::str_words("SPV_KHR_device_group"));  // OpExtension
    m.ins(14, {0, 1});       // OpMemoryModel Logical GLSL450
    m.entry_point(5, 13, "main", {12});  // GLCompute, interface %dev
    m.ins(16, {13, 17, 1, 1, 1});
    m.ins(71, {9, 6, 4});    // %arr1 ArrayStride 4
    m.ins(71, {10, 2});      // %struct Block
    m.ins(72, {10, 0, 35, 0});  // Offset 0
    m.ins(71, {11, 34, 0});  // %out DescriptorSet 0
    m.ins(71, {11, 33, 0});  // %out Binding 0
    m.ins(71, {12, 11, 4438});  // %dev BuiltIn DeviceIndex
    m.ins(19, {1});          // void
    m.ins(33, {2, 1});       // fn
    m.ins(21, {3, 32, 1});   // int
    m.ins(43, {3, 4, 0});    // int 0
    m.ins(43, {3, 5, 1});    // int 1
    m.ins(28, {9, 3, 5});    // arr1 = OpTypeArray %int %int_1
    m.ins(30, {10, 9});      // struct = OpTypeStruct %arr1
    m.ins(32, {6, 12, 10});  // ptr StorageBuffer struct
    m.ins(32, {7, 12, 3});   // ptr StorageBuffer int
    m.ins(32, {8, 1, 3});    // ptr Input int
    m.ins(59, {6, 11, 12});  // %out
    m.ins(59, {8, 12, 1});   // %dev Input
    m.ins(54, {1, 13, 0, 2});  // OpFunction main
    m.ins(248, {14});        // label
    m.ins(61, {3, 15, 12});  // %loaded = OpLoad %int %dev
    m.ins(65, {7, 16, 11, 4, 4});  // &out.v[0]
    m.ins(62, {16, 15});     // OpStore
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(17);
    return m.bytes();
}

// Minimal valid vertex shader that writes gl_Position.  With declare_int8 the
// module also declares the SPIR-V Int8 capability (legal under shaderInt8 for
// Private/Function arithmetic; no 8-bit interface variable is declared).
inline std::vector<uint8_t> minimal_vertex_module(bool declare_int8 = false) {
    Module m(kVersion13);
    m.ins(17, {1});  // Shader
    if (declare_int8) m.ins(17, {39});  // Int8
    m.ins(14, {0, 1});  // OpMemoryModel Logical GLSL450
    // ids: 1 void, 2 fn, 3 float, 4 v4float, 5 gl_PerVertex, 6 ptr Output
    // gl_PerVertex, 7 ptr Output v4float, 8 int, 9 int 0, 10 float 0,
    // 11 float 1, 12 v4(0,0,0,1), 13 Position var, 14 main, 15 i8, 16 label,
    // 17 chain.
    m.entry_point(0, 14, "main", {13});  // Vertex
    m.ins(72, {5, 0, 11, 0});  // MemberDecorate gl_PerVertex 0 BuiltIn Position
    m.ins(71, {5, 2});         // Decorate gl_PerVertex Block
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(22, {3, 32});
    m.ins(23, {4, 3, 4});
    m.ins(30, {5, 4});
    m.ins(32, {6, 3, 5});
    m.ins(32, {7, 3, 4});
    m.ins(21, {8, 32, 1});
    m.ins(43, {8, 9, 0});
    m.ins(43, {3, 10, 0x00000000u});
    m.ins(43, {3, 11, 0x3F800000u});
    m.ins(44, {4, 12, 10, 10, 10, 11});
    m.ins(59, {6, 13, 3});  // OpVariable %13 %ptr Output %gl_PerVertex
    if (declare_int8) m.ins(21, {15, 8, 1});  // OpTypeInt %15 8 1
    m.ins(54, {1, 14, 0, 2});
    m.ins(248, {16});
    m.ins(65, {7, 17, 13, 9});
    m.ins(62, {17, 12});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(18);
    return m.bytes();
}

// Minimal valid fragment shader with a Location-0 vec4 output and no inputs.
inline std::vector<uint8_t> minimal_fragment_module() {
    Module m(kVersion13);
    m.ins(17, {1});  // Shader
    m.ins(14, {0, 1});
    // ids: 1 void, 2 fn, 3 float, 4 v4float, 5 ptr Output v4float,
    // 6 out var, 7 float 0, 8 float 1, 9 v4(1,0,0,1), 10 main, 11 label.
    m.entry_point(4, 10, "main", {6});  // Fragment
    m.ins(16, {10, 7});  // OriginUpperLeft
    m.ins(71, {6, 30, 0});  // Location 0
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(22, {3, 32});
    m.ins(23, {4, 3, 4});
    m.ins(32, {5, 3, 4});
    m.ins(43, {3, 7, 0x00000000u});
    m.ins(43, {3, 8, 0x3F800000u});
    m.ins(44, {4, 9, 8, 7, 7, 8});
    m.ins(59, {5, 6, 3});
    m.ins(54, {1, 10, 0, 2});
    m.ins(248, {11});
    m.ins(62, {6, 9});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(12);
    return m.bytes();
}

// Graphics module with an 8-bit integer Input/Output variable to exercise
// Vulkan VUID-RuntimeSpirv-None-10980 rejection.  `fragment` selects stage;
// `output` selects Output (true) vs Input; `components` 1..4; shape 0 =
// scalar/vector location variable, 1 = location array, 2 = interface block
// with an 8-bit member, 3 = 8-bit BuiltIn FragCoord input (fragment only).
// `flat` adds the Flat decoration on scalar/vector/array variables.
inline std::vector<uint8_t> graphics_8bit_interface_module(
    bool fragment, bool output, bool is_signed, uint32_t components,
    bool flat = true, int shape = 0, bool declare_int8 = true) {
    Module m(kVersion13);
    m.ins(17, {1});  // Shader
    if (declare_int8) m.ins(17, {39});  // Int8
    m.ins(14, {0, 1});
    // ids: 1 void, 2 fn, 3 float, 4 v4float, 5 gl_PerVertex, 6 ptr Output
    // gl_PerVertex, 7 ptr Output v4float, 8 int32, 9 int 0, 10 int 2,
    // 11 float 0, 12 float 1, 13 v4(0,0,0,1), 14 i8 scalar, 15 i8 vector,
    // 16 array, 17 struct block, 18 ptr to 8-bit var pointee, 19 unused,
    // 20 stage main output var, 21 8-bit interface var, 22 chain temp,
    // 23 label, 24 main.
    m.entry_point_vec(fragment ? 4u : 0u, 24, "main", {20, 21});
    if (fragment) m.ins(16, {24, 7});  // OriginUpperLeft
    // Annotations.
    if (!fragment) {
        m.ins(72, {5, 0, 11, 0});  // gl_PerVertex Position
        m.ins(71, {5, 2});         // Block
    } else {
        m.ins(71, {20, 30, 0});  // color Location 0
    }
    if (shape == 3) {
        m.ins(71, {21, 11, 15});  // BuiltIn FragCoord
    } else if (shape != 2) {
        m.ins(71, {21, 30, output ? 1u : 0u});  // Location 0 or 1
    }
    if (flat && (shape == 0 || shape == 1))
        m.ins(71, {21, 14});  // Flat
    if (shape == 2) {
        m.ins(71, {17, 2});          // Block
        m.ins(72, {17, 0, 30, 0});   // member 0 Location 0
        m.ins(72, {17, 0, 14});      // member 0 Flat
    }
    // Types and constants in SPIR-V layout order.
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(22, {3, 32});
    m.ins(23, {4, 3, 4});
    m.ins(30, {5, 4});
    m.ins(32, {6, 3, 5});
    m.ins(32, {7, 3, 4});
    m.ins(21, {8, 32, 1});
    m.ins(43, {8, 9, 0});
    m.ins(43, {8, 10, 2});
    m.ins(43, {3, 11, 0x00000000u});
    m.ins(43, {3, 12, 0x3F800000u});
    m.ins(44, {4, 13, 12, 11, 11, 12});
    m.ins(21, {14, 8, is_signed ? 1u : 0u});
    uint32_t pointee = 14;
    if (shape == 1) {
        m.ins(28, {16, 14, 10});  // array [2] of i8
        pointee = 16;
    } else if (shape == 2) {
        m.ins(30, {17, 14});  // struct { i8 }
        pointee = 17;
    } else if (components > 1) {
        m.ins(23, {15, 14, components});
        pointee = 15;
    } else if (shape == 3) {
        // BuiltIn FragCoord is always vec4; use the scalar-vs-vector pointee.
        m.ins(23, {15, 14, 4});
        pointee = 15;
    }
    const uint32_t inner_storage = output ? 3u : 1u;
    m.ins(32, {18, inner_storage, pointee});
    // Global variables: stage main output + 8-bit interface variable.
    m.ins(59, {fragment ? 7u : 6u, 20, 3u});
    m.ins(59, {18, 21, inner_storage});
    // Function.
    m.ins(54, {1, 24, 0, 2});
    m.ins(248, {23});
    if (fragment) {
        m.ins(62, {20, 13});
    } else {
        m.ins(65, {7, 22, 20, 9});
        m.ins(62, {22, 13});
    }
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(25);
    return m.bytes();
}

// Minimal wave32 compute shader using SPV_KHR_subgroup_uniform_control_flow
// and the SubgroupUniformControlFlowKHR execution mode.  Each lane loads
// gl_SubgroupLocalInvocationId (0..31), performs a subgroup integer reduction,
// and stores the sum (496 for a 32-lane subgroup) into out.v.  The optional
// flags let tests construct baseline/negative variants (mode without the
// extension declaration, or extension-only without the mode).
inline std::vector<uint8_t> subgroup_uniform_control_flow_module(
    bool with_mode = true, bool with_extension = true) {
    Module m(kVersion13);
    m.ins(17, {1});   // OpCapability Shader
    m.ins(17, {61});  // OpCapability GroupNonUniform
    if (with_extension)
        m.ins(10, Module::str_words("SPV_KHR_subgroup_uniform_control_flow"));
    m.ins(14, {0, 1});  // OpMemoryModel Logical GLSL450
    m.entry_point(5, 13, "main", {11, 12});  // GLCompute, out + lid
    m.ins(16, {13, 17, 32, 1, 1});  // LocalSize 32 1 1
    if (with_mode) m.ins(16, {13, 4421});  // SubgroupUniformControlFlowKHR
    m.ins(71, {6, 2});        // %out_struct Block
    m.ins(72, {6, 0, 35, 0});  // member 0 Offset 0
    m.ins(71, {11, 34, 0});   // %out DescriptorSet 0
    m.ins(71, {11, 33, 0});   // %out Binding 0
    m.ins(71, {12, 11, 41});  // %lid BuiltIn SubgroupLocalInvocationId
    m.ins(19, {1});           // OpTypeVoid %1
    m.ins(33, {2, 1});        // OpTypeFunction %2 %1
    m.ins(21, {3, 32, 0});    // OpTypeInt %3 uint 32
    m.ins(43, {3, 4, 3});     // %4 = uint 3 (Scope Subgroup)
    m.ins(43, {3, 5, 0});     // %5 = uint 0
    m.ins(30, {6, 3});        // OpTypeStruct %6 uint
    m.ins(32, {9, 12, 6});    // ptr StorageBuffer %6
    m.ins(32, {10, 12, 3});   // ptr StorageBuffer uint
    m.ins(32, {7, 1, 3});     // ptr Input uint
    m.ins(59, {9, 11, 12});   // %out = OpVariable ptr StorageBuffer %6
    m.ins(59, {7, 12, 1});    // %lid = OpVariable ptr Input uint
    m.ins(54, {1, 13, 0, 2});  // OpFunction %void %main None %fn
    m.ins(248, {14});         // OpLabel
    m.ins(61, {3, 15, 12});   // %15 = OpLoad uint %lid
    m.ins(349, {3, 16, 4, 0, 15});  // %16 = IAdd Reduce scope Subgroup %15
    m.ins(65, {10, 17, 11, 5});  // %17 = &out.v
    m.ins(62, {17, 16});      // OpStore
    m.ins(253, {});           // OpReturn
    m.ins(56, {});            // OpFunctionEnd
    m.set_bound(18);
    return m.bytes();
}

// Minimal wave32 compute shader using SPV_KHR_maximal_reconvergence and the
// MaximallyReconvergesKHR execution mode.  Lanes diverge on (lid & 1), join at
// the declared selection merge via OpPhi, then perform a subgroup integer
// reduction over the reconverged tangle and store the sum into out.v.
// Even lanes contribute 100+lid and odd lanes 200+lid, so the expected
// reconverged full-warp sum is 496 + 1600 + 3200 = 5296.
inline std::vector<uint8_t> maximal_reconvergence_module(
    bool with_mode = true, bool with_extension = true,
    uint32_t version = kVersion13, uint32_t exec_model = 5,
    bool duplicate_mode = false, bool with_shader_cap = true,
    uint32_t mode_value = 6023,
    std::initializer_list<uint32_t> extra_mode_operands = {}) {
    Module m(version);
    if (with_shader_cap)
        m.ins(17, {1});   // OpCapability Shader
    else
        m.ins(17, {0});   // OpCapability Matrix (no Shader)
    m.ins(17, {61});      // OpCapability GroupNonUniform
    m.ins(17, {63});      // OpCapability GroupNonUniformArithmetic
    if (with_extension)
        m.ins(10, Module::str_words("SPV_KHR_maximal_reconvergence"));
    m.ins(14, {0, 1});    // OpMemoryModel Logical GLSL450
    // SPIR-V 1.3 interface lists only Input/Output variables (the StorageBuffer
    // descriptor variable is not part of the 1.3 interface list).
    m.entry_point(exec_model, 13, "main", {12});
    if (exec_model == 5) m.ins(16, {13, 17, 32, 1, 1});  // LocalSize 32 1 1
    if (with_mode) {
        std::vector<uint32_t> a = {13, mode_value};
        a.insert(a.end(), extra_mode_operands.begin(),
                 extra_mode_operands.end());
        m.ins(16, a);
        if (duplicate_mode) m.ins(16, {13, mode_value});
    }
    m.ins(71, {6, 2});       // %out_struct Block
    m.ins(72, {6, 0, 35, 0});  // member 0 Offset 0
    m.ins(71, {11, 34, 0});  // %out DescriptorSet 0
    m.ins(71, {11, 33, 0});  // %out Binding 0
    m.ins(71, {12, 11, 41});  // %lid BuiltIn SubgroupLocalInvocationId
    m.ins(19, {1});          // OpTypeVoid %1
    m.ins(33, {2, 1});       // OpTypeFunction %2 %1
    m.ins(21, {3, 32, 0});   // OpTypeInt %3 uint 32
    m.ins(20, {8});          // OpTypeBool %8
    m.ins(43, {3, 4, 3});    // %4 = uint 3 (Scope Subgroup)
    m.ins(43, {3, 5, 0});    // %5 = uint 0
    m.ins(43, {3, 16, 1});   // %16 = uint 1
    m.ins(43, {3, 19, 100}); // %19 = uint 100
    m.ins(43, {3, 20, 200}); // %20 = uint 200
    m.ins(30, {6, 3});       // OpTypeStruct %6 uint
    m.ins(32, {9, 12, 6});   // ptr StorageBuffer %6
    m.ins(32, {10, 12, 3});  // ptr StorageBuffer uint
    m.ins(32, {7, 1, 3});    // ptr Input uint
    m.ins(59, {9, 11, 12});  // %out = OpVariable ptr StorageBuffer %6
    m.ins(59, {7, 12, 1});   // %lid = OpVariable ptr Input uint
    m.ins(54, {1, 13, 0, 2});  // OpFunction %void %main None %fn
    m.ins(248, {14});        // %entry = OpLabel
    m.ins(61, {3, 15, 12});  // %15 = OpLoad uint %lid
    m.ins(199, {3, 17, 15, 16});  // %17 = lid & 1
    m.ins(170, {8, 18, 17, 5});   // %18 = (%17 == 0)
    m.ins(247, {21, 0});     // OpSelectionMerge %21 None
    m.ins(250, {18, 22, 23});  // OpBranchConditional %18 %22 %23
    m.ins(248, {22});        // %true = OpLabel
    m.ins(128, {3, 24, 15, 19});  // %24 = lid + 100
    m.ins(249, {21});        // OpBranch %merge
    m.ins(248, {23});        // %false = OpLabel
    m.ins(128, {3, 25, 15, 20});  // %25 = lid + 200
    m.ins(249, {21});        // OpBranch %merge
    m.ins(248, {21});        // %merge = OpLabel
    m.ins(245, {3, 26, 24, 22, 25, 23});  // %26 = OpPhi
    m.ins(349, {3, 27, 4, 0, 26});  // %27 = IAdd Reduce scope Subgroup
    m.ins(65, {10, 28, 11, 5});     // %28 = &out.v
    m.ins(62, {28, 27});     // OpStore
    m.ins(253, {});          // OpReturn
    m.ins(56, {});           // OpFunctionEnd
    m.set_bound(30);
    return m.bytes();
}


// Minimal compute shader using SPV_KHR_expect_assume.  With with_ops the
// shader wraps the integer constant 7 in OpExpectKHR (expected value 9 is
// only a hint) and executes OpAssumeTrueKHR on a Boolean true; the result
// stored to out.v is still 7.  Flags build positive/negative validation
// variants (missing capability/extension or declaration-only modules).
inline std::vector<uint8_t> shader_expect_assume_module(
    bool with_ops = true, bool with_capability = true,
    bool with_extension = true, uint32_t version = kVersion13) {
    Module m(version);
    m.ins(17, {1});   // OpCapability Shader
    if (with_capability) m.ins(17, {5629});  // ExpectAssumeKHR
    if (with_extension)
        m.ins(10, Module::str_words("SPV_KHR_expect_assume"));
    m.ins(14, {0, 1});  // OpMemoryModel Logical GLSL450
    m.entry_point(5, 13, "main", {11});  // GLCompute, out
    m.ins(16, {13, 17, 1, 1, 1});        // LocalSize 1 1 1
    m.ins(71, {8, 2});          // %out_struct Block
    m.ins(72, {8, 0, 35, 0});   // member 0 Offset 0
    m.ins(71, {11, 34, 0});     // DescriptorSet 0
    m.ins(71, {11, 33, 0});     // Binding 0
    m.ins(19, {1});             // void
    m.ins(33, {2, 1});          // fn type
    m.ins(21, {3, 32, 1});      // int
    m.ins(20, {4});             // bool
    m.ins(43, {3, 5, 0});       // int 0
    m.ins(43, {3, 6, 7});       // int 7
    m.ins(43, {3, 7, 9});       // int 9
    m.ins(30, {8, 3});          // struct { int }
    m.ins(32, {9, 12, 8});      // ptr StorageBuffer struct
    m.ins(32, {10, 12, 3});     // ptr StorageBuffer int
    m.ins(41, {4, 12});         // bool true
    m.ins(59, {9, 11, 12});     // out variable
    m.ins(54, {1, 13, 0, 2});   // main
    m.ins(248, {14});           // label
    if (with_ops) {
        m.ins(5631, {3, 15, 6, 7});  // %15 = OpExpectKHR int 7, 9
        m.ins(5630, {12});           // OpAssumeTrueKHR true
    }
    m.ins(65, {10, 16, 11, 5});  // &out.v
    m.ins(62, {16, with_ops ? 15u : 6u});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(17);
    return m.bytes();
}

// Minimal valid vertex shader with dead SPV_KHR_expect_assume hints before
// writing gl_Position.  Used to check graphics-stage lowering and AISA
// invariance; the hints do not affect the output value.
inline std::vector<uint8_t> shader_expect_assume_vertex_module(
    bool with_ops = true, bool with_capability = true,
    bool with_extension = true) {
    Module m(kVersion13);
    m.ins(17, {1});
    if (with_capability) m.ins(17, {5629});
    if (with_extension)
        m.ins(10, Module::str_words("SPV_KHR_expect_assume"));
    m.ins(14, {0, 1});
    m.entry_point(0, 17, "main", {16});
    m.ins(72, {5, 0, 11, 0});  // gl_PerVertex Position
    m.ins(71, {5, 2});         // Block
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(22, {3, 32});
    m.ins(23, {4, 3, 4});
    m.ins(30, {5, 4});
    m.ins(32, {6, 3, 5});
    m.ins(32, {7, 3, 4});
    m.ins(21, {8, 32, 1});
    m.ins(43, {8, 9, 0});
    m.ins(43, {8, 10, 1});
    m.ins(43, {8, 11, 2});
    m.ins(20, {12});
    m.ins(43, {3, 13, 0x00000000u});
    m.ins(43, {3, 14, 0x3F800000u});
    m.ins(44, {4, 15, 13, 13, 13, 14});
    m.ins(41, {12, 20});
    m.ins(59, {6, 16, 3});
    m.ins(54, {1, 17, 0, 2});
    m.ins(248, {18});
    if (with_ops) {
        m.ins(5631, {8, 19, 10, 11});  // OpExpectKHR int 1, 2
        m.ins(5630, {20});             // OpAssumeTrueKHR true
    }
    m.ins(65, {7, 21, 16, 9});
    m.ins(62, {21, 15});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(22);
    return m.bytes();
}


// VK_EXT_image_view_min_lod shared compute probe: five combined usampler2D
// bindings (0..4) each sampled with explicit LOD 0 at (0.5,0.5), writing the
// five uvec4 results to storage buffer binding 5 (five uvec4 members at
// offsets 0,16,32,48,64).  Keeps one RTL dispatch while covering view minLod,
// sampler min/max interaction and baseMipLevel-relative selection.
inline std::vector<uint8_t> image_view_min_lod_sample_module() {
    Module m(kVersion13);
    uint32_t id = 1;
    auto nid = [&]() { return id++; };
    const uint32_t void_t = nid();
    const uint32_t fn_t = nid();
    const uint32_t uint_t = nid();
    const uint32_t float_t = nid();
    const uint32_t v2f_t = nid();
    const uint32_t v4u_t = nid();
    const uint32_t block_t = nid();
    const uint32_t ptr_block_t = nid();
    const uint32_t ptr_v4u_t = nid();
    const uint32_t img_t = nid();
    const uint32_t samp_t = nid();
    const uint32_t ptr_samp_t = nid();
    uint32_t tex[5];
    for (int i = 0; i < 5; ++i) tex[i] = nid();
    const uint32_t out_var = nid();
    const uint32_t c_half = nid();
    const uint32_t c_zero = nid();
    const uint32_t coord = nid();
    uint32_t idx[5];
    for (int i = 0; i < 5; ++i) idx[i] = nid();
    const uint32_t mainf = nid();
    const uint32_t label = nid();

    m.ins(17, {1});  // Shader
    m.ins(14, {0, 1});
    m.entry_point_vec(5, mainf, "main",
                      {tex[0], tex[1], tex[2], tex[3], tex[4], out_var});
    m.ins(16, {mainf, 17, 1, 1, 1});
    m.ins(71, {block_t, 2});  // Block
    for (uint32_t i = 0; i < 5; ++i)
        m.ins(72, {block_t, i, 35, i * 16u});
    for (uint32_t i = 0; i < 5; ++i) {
        m.ins(71, {tex[i], 34, 0});
        m.ins(71, {tex[i], 33, i});
    }
    m.ins(71, {out_var, 34, 0});
    m.ins(71, {out_var, 33, 5});
    m.ins(19, {void_t});
    m.ins(33, {fn_t, void_t});
    m.ins(21, {uint_t, 32, 0});
    m.ins(22, {float_t, 32});
    m.ins(23, {v2f_t, float_t, 2});
    m.ins(23, {v4u_t, uint_t, 4});
    m.ins(30, {block_t, v4u_t, v4u_t, v4u_t, v4u_t, v4u_t});
    m.ins(32, {ptr_block_t, 12, block_t});
    m.ins(32, {ptr_v4u_t, 12, v4u_t});
    m.ins(25, {img_t, uint_t, 1u, 0u, 0u, 0u, 1u, 0u});  // 2D uint sampled
    m.ins(27, {samp_t, img_t});
    m.ins(32, {ptr_samp_t, 0, samp_t});
    m.ins(43, {float_t, c_half, 0x3f000000u});
    m.ins(43, {float_t, c_zero, 0u});
    m.ins(44, {v2f_t, coord, c_half, c_half});
    for (uint32_t i = 0; i < 5; ++i)
        m.ins(43, {uint_t, idx[i], i});
    for (int i = 0; i < 5; ++i)
        m.ins(59, {ptr_samp_t, tex[i], 0});
    m.ins(59, {ptr_block_t, out_var, 12});
    m.ins(54, {void_t, mainf, 0, fn_t});
    m.ins(248, {label});
    for (int i = 0; i < 5; ++i) {
        const uint32_t sampv = nid();
        const uint32_t res = nid();
        const uint32_t ptr = nid();
        m.ins(61, {samp_t, sampv, tex[i]});
        m.ins(88, {v4u_t, res, sampv, coord, 0x2u, c_zero});
        m.ins(65, {ptr_v4u_t, ptr, out_var, idx[i]});
        m.ins(62, {ptr, res});
    }
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(id);
    return m.bytes();
}

}  // namespace aurora_spirv13_test
