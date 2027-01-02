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
constexpr uint32_t kVersion16 = 0x00010600u;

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

// Minimal compute shader using SPV_KHR_relaxed_extended_instruction:
// two ignored non-semantic OpExtInstWithForwardRefsKHR instructions forward-
// reference %later defined later in the entry block.  With with_ops=false the
// shader keeps the identical semantic instruction ids so its AISA stream is
// byte-identical to the relaxed version.  Flags build negative validation
// variants (missing OpExtension, missing SPV_KHR_non_semantic_info).
inline std::vector<uint8_t> shader_relaxed_extended_instruction_module(
    bool with_ops = true, bool with_extension = true,
    bool with_non_semantic_extension = true, uint32_t version = kVersion13) {
    Module m(version);
    m.ins(17, {1});  // OpCapability Shader
    if (with_extension)
        m.ins(10, Module::str_words("SPV_KHR_relaxed_extended_instruction"));
    if (with_non_semantic_extension)
        m.ins(10, Module::str_words("SPV_KHR_non_semantic_info"));
    if (with_ops || with_extension || with_non_semantic_extension) {
        std::vector<uint32_t> imp = {4};
        auto sw = Module::str_words("NonSemantic.Foo");
        imp.insert(imp.end(), sw.begin(), sw.end());
        m.ins(11, imp);  // %4 = OpExtInstImport "NonSemantic.Foo"
    }
    m.ins(14, {0, 1});  // Logical GLSL450
    m.entry_point(5, 13, "main", {11});  // GLCompute, out
    m.ins(16, {13, 17, 1, 1, 1});        // LocalSize 1 1 1
    m.ins(71, {8, 2});          // %out_struct Block
    m.ins(72, {8, 0, 35, 0});   // member 0 Offset 0
    m.ins(71, {11, 34, 0});     // DescriptorSet 0
    m.ins(71, {11, 33, 0});     // Binding 0
    m.ins(19, {1});             // void
    m.ins(33, {2, 1});          // fn type
    m.ins(21, {3, 32, 0});      // uint
    m.ins(43, {3, 5, 0});       // uint 0
    m.ins(43, {3, 6, 7});       // uint 7
    m.ins(30, {8, 3});          // struct { uint }
    m.ins(32, {9, 12, 8});      // ptr StorageBuffer struct
    m.ins(32, {10, 12, 3});     // ptr StorageBuffer uint
    m.ins(59, {9, 11, 12});     // out variable
    m.ins(54, {1, 13, 0, 2});   // main
    m.ins(248, {14});           // label
    if (with_ops) {
        // Both use forward reference %17; second also has a backward operand.
        m.ins(4433, {1, 15, 4, 1, 17});
        m.ins(4433, {1, 16, 4, 2, 5, 17});
    }
    m.ins(128, {3, 17, 6, 5});  // %17 = 7 + 0
    m.ins(65, {10, 18, 11, 5}); // &out.v
    m.ins(62, {18, 17});        // OpStore
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(19);
    return m.bytes();
}

// Compute shader exercising SPV_EXT_replicated_composites on every supported
// composite shape: OpConstantCompositeReplicateEXT (vector), an
// OpSpecConstantCompositeReplicateEXT over an OpTypeArray whose length is an
// OpSpecConstant, and runtime OpCompositeConstructReplicateEXT for a
// homogeneous struct, a vector and a fixed-length array.  Six output words
// hold the total sum (291 at defaults) followed by the five per-form sums
// (168, 15, 60, 28, 20).  With replicated=false the semantic operations use
// the equivalent ordinary OpConstantComposite/OpSpecConstantComposite/
// OpCompositeConstruct spelling while keeping identical result ids, so the
// lowered AISA stream must be byte-identical.  Flags synthesize missing
// capability/extension negative modules.  The spec constants carry SpecId 0
// (%spec_len default 4) and SpecId 1 (%spec15 default 15).
inline std::vector<uint8_t> shader_replicated_composites_module(
    bool replicated = true, bool with_capability = true,
    bool with_extension = true, uint32_t version = kVersion13) {
    Module m(version);
    m.ins(17, {1});  // OpCapability Shader
    if (with_capability) m.ins(17, {6024});  // ReplicatedCompositesEXT
    if (with_extension)
        m.ins(10, Module::str_words("SPV_EXT_replicated_composites"));
    m.ins(14, {0, 1});  // Logical GLSL450
    // SPIR-V <=1.3 entry-point interfaces list only Input/Output variables;
    // SPIR-V 1.4+ requires all statically used global variables.
    if (version >= kVersion14)
        m.entry_point(5, 24, "main", {23});  // GLCompute, out
    else
        m.entry_point(5, 24, "main");
    m.ins(16, {24, 17, 1, 1, 1});  // LocalSize 1 1 1
    m.ins(71, {18, 2});  // %out_struct Block
    for (uint32_t i = 0; i < 6; ++i)
        m.ins(72, {18, i, 35, 4u * i});  // member Offset
    m.ins(71, {23, 34, 0});  // DescriptorSet 0
    m.ins(71, {23, 33, 0});  // Binding 0
    m.ins(71, {14, 1, 0});   // %spec_len SpecId 0
    m.ins(71, {15, 1, 1});   // %spec15 SpecId 1
    m.ins(19, {1});          // void
    m.ins(33, {2, 1});       // fn type
    m.ins(21, {3, 32, 0});   // uint
    m.ins(43, {3, 4, 0});    // u0
    m.ins(43, {3, 5, 1});    // u1
    m.ins(43, {3, 6, 2});    // u2
    m.ins(43, {3, 7, 3});    // u3
    m.ins(43, {3, 8, 4});    // u4
    m.ins(43, {3, 9, 5});    // u5
    m.ins(43, {3, 10, 15});  // u15
    m.ins(43, {3, 11, 42});  // u42
    m.ins(23, {12, 3, 4});   // vec4 uint
    m.ins(30, {13, 3, 3, 3});  // homogeneous struct3
    m.ins(50, {3, 14, 4});   // %spec_len = OpSpecConstant uint 4
    m.ins(50, {3, 15, 15});  // %spec15 = OpSpecConstant uint 15
    m.ins(28, {16, 3, 14});  // arr_spec = uint[spec_len]
    m.ins(28, {17, 3, 8});   // arr_fixed = uint[4]
    m.ins(30, {18, 3, 3, 3, 3, 3, 3});  // out struct { 6 x uint }
    m.ins(32, {19, 12, 18});  // ptr StorageBuffer out_struct
    m.ins(32, {20, 12, 3});   // ptr StorageBuffer uint
    m.ins(59, {19, 23, 12});  // out variable
    if (replicated) {
        m.ins(4461, {12, 21, 11});  // vec4 replicate u42
        m.ins(4462, {16, 22, 15});  // arr_spec replicate spec15
    } else {
        m.ins(44, {12, 21, 11, 11, 11, 11});
        m.ins(51, {16, 22, 15, 15, 15, 15});
    }
    m.ins(54, {1, 24, 0, 2});  // main
    m.ins(248, {25});          // label
    // Const vector replicate: extract 0..3 and sum -> 168.
    m.ins(81, {3, 26, 21, 0});
    m.ins(81, {3, 27, 21, 1});
    m.ins(81, {3, 28, 21, 2});
    m.ins(81, {3, 29, 21, 3});
    m.ins(128, {3, 30, 26, 27});
    m.ins(128, {3, 31, 30, 28});
    m.ins(128, {3, 32, 31, 29});
    m.ins(65, {20, 33, 23, 5});
    m.ins(62, {33, 32});
    // Runtime homogeneous struct replicate of u5: sum -> 15.
    if (replicated)
        m.ins(4463, {13, 34, 9});
    else
        m.ins(80, {13, 34, 9, 9, 9});
    m.ins(81, {3, 35, 34, 0});
    m.ins(81, {3, 36, 34, 1});
    m.ins(81, {3, 37, 34, 2});
    m.ins(128, {3, 38, 35, 36});
    m.ins(128, {3, 39, 38, 37});
    m.ins(65, {20, 40, 23, 6});
    m.ins(62, {40, 39});
    // Spec array replicate (spec length 4): extract 0..3 and sum -> 60.
    m.ins(81, {3, 41, 22, 0});
    m.ins(81, {3, 42, 22, 1});
    m.ins(81, {3, 43, 22, 2});
    m.ins(81, {3, 44, 22, 3});
    m.ins(128, {3, 45, 41, 42});
    m.ins(128, {3, 46, 45, 43});
    m.ins(128, {3, 47, 46, 44});
    m.ins(65, {20, 48, 23, 7});
    m.ins(62, {48, 47});
    // Runtime vector replicate from SSA value 3 + 4 = 7: sum -> 28.
    m.ins(128, {3, 49, 7, 8});
    if (replicated)
        m.ins(4463, {12, 50, 49});
    else
        m.ins(80, {12, 50, 49, 49, 49, 49});
    m.ins(81, {3, 51, 50, 0});
    m.ins(81, {3, 52, 50, 1});
    m.ins(81, {3, 53, 50, 2});
    m.ins(81, {3, 54, 50, 3});
    m.ins(128, {3, 55, 51, 52});
    m.ins(128, {3, 56, 55, 53});
    m.ins(128, {3, 57, 56, 54});
    m.ins(65, {20, 58, 23, 8});
    m.ins(62, {58, 57});
    // Runtime array replicate of u5 over uint[4]: sum -> 20.
    if (replicated)
        m.ins(4463, {17, 59, 9});
    else
        m.ins(80, {17, 59, 9, 9, 9, 9});
    m.ins(81, {3, 60, 59, 0});
    m.ins(81, {3, 61, 59, 1});
    m.ins(81, {3, 62, 59, 2});
    m.ins(81, {3, 63, 59, 3});
    m.ins(128, {3, 64, 60, 61});
    m.ins(128, {3, 65, 64, 62});
    m.ins(128, {3, 66, 65, 63});
    m.ins(65, {20, 67, 23, 9});
    m.ins(62, {67, 66});
    // Total of all five per-form sums -> 291 at defaults.
    m.ins(128, {3, 68, 32, 39});
    m.ins(128, {3, 69, 68, 47});
    m.ins(128, {3, 70, 69, 57});
    m.ins(128, {3, 71, 70, 66});
    m.ins(65, {20, 72, 23, 4});
    m.ins(62, {72, 71});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(73);
    return m.bytes();
}

// Minimal fragment shader using OpCompositeConstructReplicateEXT to write a
// replicated white vec4 to Location 0.
inline std::vector<uint8_t> shader_replicated_composites_fragment_module(
    bool with_capability = true, bool with_extension = true,
    uint32_t version = kVersion13) {
    Module m(version);
    m.ins(17, {1});
    if (with_capability) m.ins(17, {6024});
    if (with_extension)
        m.ins(10, Module::str_words("SPV_EXT_replicated_composites"));
    m.ins(14, {0, 1});
    m.entry_point(4, 8, "main", {7});  // Fragment
    m.ins(16, {8, 7});                 // OriginUpperLeft
    m.ins(71, {7, 30, 0});             // Location 0
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(22, {3, 32});
    m.ins(23, {4, 3, 4});
    m.ins(43, {3, 5, 0x3F800000u});  // 1.0f
    m.ins(32, {6, 3, 4});            // ptr Output vec4
    m.ins(59, {6, 7, 3});            // out variable
    m.ins(54, {1, 8, 0, 2});
    m.ins(248, {9});
    m.ins(4463, {4, 10, 5});  // vec4 replicate 1.0f
    m.ins(62, {7, 10});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(11);
    return m.bytes();
}

// Minimal compute shader using SPV_KHR_float_controls2: loads a float from
// storage-buffer member 1 (zero-initialized by the test harness), computes
// (x + 2.25) * 1.5 with a fast-math decorated add / FPFastMathDefault, and
// converts the result to uint into member 0 (3 for x = 0).  Flags build
// positive/negative variants while keeping semantic instruction ids/bound
// identical so baseline and controlled shaders emit byte-identical AISA.
inline std::vector<uint8_t> shader_float_controls2_module(
    bool with_capability = true, bool with_extension = true,
    bool with_default = true, bool with_decoration = true,
    uint32_t decoration_mask = 0x7000Fu, uint32_t default_mask = 0x7000Fu,
    uint32_t version = kVersion13) {
    Module m(version);
    m.ins(17, {1});  // OpCapability Shader
    if (with_capability) m.ins(17, {6029});  // FloatControls2
    if (with_extension)
        m.ins(10, Module::str_words("SPV_KHR_float_controls2"));
    m.ins(14, {0, 1});  // Logical GLSL450
    m.entry_point(5, 15, "main", {9});  // GLCompute, out
    if (with_default)
        m.ins(331, {15, 6028, 4, 14});  // OpExecutionModeId FPFastMathDefault
    m.ins(16, {15, 17, 1, 1, 1});       // LocalSize 1 1 1
    m.ins(71, {5, 2});                  // Block
    m.ins(72, {5, 0, 35, 0});           // out offset 0
    m.ins(72, {5, 1, 35, 4});           // x offset 4
    m.ins(71, {9, 34, 0});              // DescriptorSet 0
    m.ins(71, {9, 33, 0});              // Binding 0
    if (with_decoration)
        m.ins(71, {19, 40, decoration_mask});  // FPFastMathMode on add
    m.ins(19, {1});                 // void
    m.ins(33, {2, 1});              // fn
    m.ins(21, {3, 32, 0});          // uint
    m.ins(22, {4, 32});             // float
    m.ins(30, {5, 3, 4});           // { uint out; float x; }
    m.ins(32, {6, 12, 5});          // ptr StorageBuffer struct
    m.ins(32, {7, 12, 3});          // ptr StorageBuffer uint
    m.ins(32, {8, 12, 4});          // ptr StorageBuffer float
    m.ins(43, {3, 10, 0});          // uint 0
    m.ins(43, {3, 11, 1});          // uint 1
    m.ins(43, {4, 12, 0x40100000u});  // float 2.25
    m.ins(43, {4, 13, 0x3FC00000u});  // float 1.5
    m.ins(43, {3, 14, default_mask});  // Fast-Math Mode constant
    m.ins(59, {6, 9, 12});          // out variable
    m.ins(54, {1, 15, 0, 2});       // main
    m.ins(248, {16});               // label
    m.ins(65, {8, 17, 9, 11});      // &out.x
    m.ins(61, {4, 18, 17});         // x
    m.ins(129, {4, 19, 18, 12});    // x + 2.25
    m.ins(133, {4, 20, 19, 13});    // * 1.5
    m.ins(109, {3, 21, 20});        // convert FToU -> 3
    m.ins(65, {7, 22, 9, 10});      // &out.out
    m.ins(62, {22, 21});            // store
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(23);
    return m.bytes();
}

// Configurable minimal compute shader probe for SPV_KHR_float_controls2
// validation tests.  The body is %16 = OpFAdd (or OpIAdd when body_opcode is
// 128) over scalar constants; %20 is the entry point and %32/%33 are optional
// unreachable helper instructions.  Fixed ids make decoration/execution-mode
// negatives concise without changing the semantic skeleton.
struct FloatControls2ProbeOptions {
    uint32_t version = kVersion13;
    bool shader_capability = true;
    bool float_controls2_capability = true;
    bool extension = true;
    bool signed_zero_inf_nan_preserve_capability = false;
    bool signed_zero_inf_nan_preserve_mode = false;
    bool float16_capability = false;
    bool with_default_mode = true;
    bool literal_default_mode = false;
    bool duplicate_default_mode = false;
    // 0 float32, 1 vec2 float32, 2 uint32, 3 float16
    uint32_t default_target = 0;
    // 43 OpConstant, 50 OpSpecConstant, 46 OpConstantNull, 0 no definition
    uint32_t mode_opcode = 43;
    // 0 uint32, 1 float32
    uint32_t mode_type = 0;
    uint32_t mode_value = 0;
    bool with_decoration = false;
    uint32_t decoration_mask = 0;
    bool decorate_duplicate = false;
    bool decorate_type = false;
    bool decorate_constant = false;
    bool no_contraction_on_body = false;
    // 129 OpFAdd, 128 OpIAdd
    uint32_t body_opcode = 129;
    bool with_unreachable_function = false;
    bool unreachable_fast = false;
    bool unreachable_no_contraction = false;
};

inline std::vector<uint8_t> shader_float_controls2_probe(
    const FloatControls2ProbeOptions& o = {}) {
    Module m(o.version);
    if (o.shader_capability) m.ins(17, {1});
    if (o.float_controls2_capability) m.ins(17, {6029});
    if (o.signed_zero_inf_nan_preserve_capability) m.ins(17, {4466});
    if (o.float16_capability) m.ins(17, {9});
    if (o.extension)
        m.ins(10, Module::str_words("SPV_KHR_float_controls2"));
    m.ins(14, {0, 1});
    m.entry_point(5, 20, "main");
    const uint32_t target_id = o.default_target == 0   ? 4u
                               : o.default_target == 1 ? 5u
                               : o.default_target == 2 ? 3u
                                                       : 6u;
    if (o.with_default_mode) {
        std::vector<uint32_t> args{20, 6028, target_id, 15};
        if (o.literal_default_mode)
            m.ins(16, args);
        else
            m.ins(331, args);
        if (o.duplicate_default_mode) m.ins(331, args);
    }
    if (o.signed_zero_inf_nan_preserve_mode)
        m.ins(16, {20, 4461, 32});
    m.ins(16, {20, 17, 1, 1, 1});
    const uint32_t deco_target =
        o.decorate_type ? 4u : (o.decorate_constant ? 11u : 16u);
    if (o.with_decoration) {
        m.ins(71, {deco_target, 40, o.decoration_mask});
        if (o.decorate_duplicate)
            m.ins(71, {deco_target, 40, o.decoration_mask});
    }
    if (o.no_contraction_on_body) m.ins(71, {16, 42});
    if (o.with_unreachable_function) {
        if (o.unreachable_fast) m.ins(71, {32, 40, 0x10});
        if (o.unreachable_no_contraction) m.ins(71, {33, 42});
    }
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(21, {3, 32, 0});
    m.ins(22, {4, 32});
    m.ins(23, {5, 4, 2});
    if (o.float16_capability) m.ins(22, {6, 16});
    m.ins(43, {4, 11, 0x3F800000u});  // float 1.0
    m.ins(43, {4, 12, 0x40000000u});  // float 2.0
    m.ins(43, {3, 13, 1});            // uint 1
    m.ins(43, {3, 14, 2});            // uint 2
    if (o.mode_opcode != 0) {
        const uint32_t mode_type_id = o.mode_type == 0 ? 3u : 4u;
        if (o.mode_opcode == 46)
            m.ins(46, {mode_type_id, 15});
        else if (o.mode_opcode == 50)
            m.ins(50, {mode_type_id, 15, o.mode_value});
        else
            m.ins(43, {mode_type_id, 15, o.mode_value});
    }
    m.ins(54, {1, 20, 0, 2});
    m.ins(248, {21});
    if (o.body_opcode == 128)
        m.ins(128, {3, 16, 13, 14});
    else
        m.ins(129, {4, 16, 11, 12});
    m.ins(253, {});
    m.ins(56, {});
    if (o.with_unreachable_function) {
        m.ins(54, {1, 30, 0, 2});
        m.ins(248, {31});
        m.ins(129, {4, 32, 11, 12});
        m.ins(133, {4, 33, 11, 12});
        m.ins(253, {});
        m.ins(56, {});
    }
    m.set_bound(40);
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

// SPV_KHR_workgroup_memory_explicit_layout (SPIR-V 1.4): Workgroup Block with
// explicit Offset/ArrayStride layout.  Writes arr[0]=11 (offset 0), arr[1]=22
// (offset 8, proving ArrayStride 8), x=33 (offset 16) and v=(44,55) (offset
// 24), then reads them back into a StorageBuffer output array of 5 uints.
inline std::vector<uint8_t> workgroup_explicit_layout_module() {
    Module m(kVersion14);
    m.ins(17, {1});     // OpCapability Shader
    m.ins(17, {4428});  // OpCapability WorkgroupMemoryExplicitLayoutKHR
    m.ins(10, Module::str_words("SPV_KHR_workgroup_memory_explicit_layout"));
    m.ins(14, {0, 1});  // Logical GLSL450
    m.entry_point(5, 28, "main", {26, 27});  // GLCompute, wg + out
    m.ins(16, {28, 17, 1, 1, 1});            // LocalSize 1 1 1
    // ids: 1 void, 2 fn, 3 uint, 4 v2uint, 5 wg_arr2, 6 wg struct,
    // 7 out_arr5, 8 out struct, 9 ptr WG wg, 10 ptr WG uint,
    // 11 ptr WG v2uint, 12 ptr SB out, 13 ptr SB uint,
    // 14..19 uint 0..5, 20..24 uint 11,22,33,44,55,
    // 25 v2(44,55), 26 wg var, 27 out var, 28 main, 29 label,
    // 30..33 access chains, 34..39 loads/extract, 40..44 out chains.
    m.ins(71, {5, 6, 8});       // %5 ArrayStride 8
    m.ins(71, {6, 2});          // %6 Block
    m.ins(72, {6, 0, 35, 0});   // member 0 Offset 0
    m.ins(72, {6, 1, 35, 16});  // member 1 Offset 16
    m.ins(72, {6, 2, 35, 24});  // member 2 Offset 24
    m.ins(71, {7, 6, 4});       // %7 ArrayStride 4
    m.ins(71, {8, 2});          // %8 Block
    m.ins(72, {8, 0, 35, 0});   // member 0 Offset 0
    m.ins(71, {27, 34, 0});     // DescriptorSet 0
    m.ins(71, {27, 33, 0});     // Binding 0
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(21, {3, 32, 0});
    m.ins(23, {4, 3, 2});
    m.ins(43, {3, 14, 0});
    m.ins(43, {3, 15, 1});
    m.ins(43, {3, 16, 2});
    m.ins(43, {3, 17, 3});
    m.ins(43, {3, 18, 4});
    m.ins(43, {3, 19, 5});
    m.ins(43, {3, 20, 11});
    m.ins(43, {3, 21, 22});
    m.ins(43, {3, 22, 33});
    m.ins(43, {3, 23, 44});
    m.ins(43, {3, 24, 55});
    m.ins(44, {4, 25, 23, 24});
    m.ins(28, {5, 3, 16});      // %5 = uint[2]
    m.ins(30, {6, 5, 3, 4});    // %6 = { arr[2], uint, v2uint }
    m.ins(28, {7, 3, 19});      // %7 = uint[5]
    m.ins(30, {8, 7});          // %8 = { vals[5] }
    m.ins(32, {9, 4, 6});       // ptr Workgroup wg
    m.ins(32, {10, 4, 3});      // ptr Workgroup uint
    m.ins(32, {11, 4, 4});      // ptr Workgroup v2uint
    m.ins(32, {12, 12, 8});     // ptr StorageBuffer out
    m.ins(32, {13, 12, 3});     // ptr StorageBuffer uint
    m.ins(59, {9, 26, 4});      // %26 = OpVariable Workgroup wg
    m.ins(59, {12, 27, 12});    // %27 = OpVariable StorageBuffer out
    m.ins(54, {1, 28, 0, 2});
    m.ins(248, {29});
    m.ins(65, {10, 30, 26, 14, 14});  // &wg.arr[0]
    m.ins(65, {10, 31, 26, 14, 15});  // &wg.arr[1]
    m.ins(65, {10, 32, 26, 15});      // &wg.x
    m.ins(65, {11, 33, 26, 16});      // &wg.v
    m.ins(62, {30, 20});
    m.ins(62, {31, 21});
    m.ins(62, {32, 22});
    m.ins(62, {33, 25});
    // Read each field and store it immediately to keep live values (and the
    // robust-buffer descriptor guard state) within the AISA register budget.
    m.ins(65, {13, 40, 27, 14, 14});
    m.ins(61, {3, 34, 30});
    m.ins(62, {40, 34});
    m.ins(65, {13, 41, 27, 14, 15});
    m.ins(61, {3, 35, 31});
    m.ins(62, {41, 35});
    m.ins(65, {13, 42, 27, 14, 16});
    m.ins(61, {3, 36, 32});
    m.ins(62, {42, 36});
    m.ins(61, {4, 37, 33});
    m.ins(81, {3, 38, 37, 0});
    m.ins(65, {13, 43, 27, 14, 17});
    m.ins(62, {43, 38});
    m.ins(81, {3, 39, 37, 1});
    m.ins(65, {13, 44, 27, 14, 18});
    m.ins(62, {44, 39});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(45);
    return m.bytes();
}

// SPV_KHR_workgroup_memory_explicit_layout scalar-alignment case: Workgroup
// Block members at Offsets 0 (uint), 4 (vec2), 12 (vec3).  The vec3 at 12
// improperly straddles a 16-byte boundary under relaxed/base alignment and is
// valid only with workgroupMemoryExplicitLayoutScalarBlockLayout.
inline std::vector<uint8_t> workgroup_explicit_layout_scalar_module() {
    Module m(kVersion14);
    m.ins(17, {1});
    m.ins(17, {4428});
    m.ins(10, Module::str_words("SPV_KHR_workgroup_memory_explicit_layout"));
    m.ins(14, {0, 1});
    m.entry_point(5, 32, "main", {30, 31});
    m.ins(16, {32, 17, 1, 1, 1});
    // ids: 1 void,2 fn,3 uint,4 v2uint,5 v3uint,6 wg struct,7 out_arr6,
    // 8 out struct,9 ptr WG wg,10 ptr WG uint,11 ptr WG v2uint,
    // 12 ptr WG v3uint,13 ptr SB out,14 ptr SB uint,
    // 15..21 uint 0..6 (15=0,16=1,17=2,18=3,19=4,20=5,21=6),
    // 22 uint 100, 23..27 uint 44,55,66,77,88,
    // 28 v2(44,55), 29 v3(66,77,88), 30 wg var, 31 out var, 32 main,
    // 33 label.
    m.ins(71, {6, 2});          // %6 Block
    m.ins(72, {6, 0, 35, 0});   // Offset 0
    m.ins(72, {6, 1, 35, 4});   // Offset 4
    m.ins(72, {6, 2, 35, 12});  // Offset 12
    m.ins(71, {7, 6, 4});       // out ArrayStride 4
    m.ins(71, {8, 2});          // out Block
    m.ins(72, {8, 0, 35, 0});
    m.ins(71, {31, 34, 0});
    m.ins(71, {31, 33, 0});
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(21, {3, 32, 0});
    m.ins(23, {4, 3, 2});
    m.ins(23, {5, 3, 3});
    m.ins(43, {3, 15, 0});
    m.ins(43, {3, 16, 1});
    m.ins(43, {3, 17, 2});
    m.ins(43, {3, 18, 3});
    m.ins(43, {3, 19, 4});
    m.ins(43, {3, 20, 5});
    m.ins(43, {3, 21, 6});
    m.ins(43, {3, 22, 100});
    m.ins(43, {3, 23, 44});
    m.ins(43, {3, 24, 55});
    m.ins(43, {3, 25, 66});
    m.ins(43, {3, 26, 77});
    m.ins(43, {3, 27, 88});
    m.ins(44, {4, 28, 23, 24});
    m.ins(44, {5, 29, 25, 26, 27});
    m.ins(30, {6, 3, 4, 5});    // { uint, v2uint, v3uint }
    m.ins(28, {7, 3, 21});      // uint[6]
    m.ins(30, {8, 7});
    m.ins(32, {9, 4, 6});
    m.ins(32, {10, 4, 3});
    m.ins(32, {11, 4, 4});
    m.ins(32, {12, 4, 5});
    m.ins(32, {13, 12, 8});
    m.ins(32, {14, 12, 3});
    m.ins(59, {9, 30, 4});
    m.ins(59, {13, 31, 12});
    m.ins(54, {1, 32, 0, 2});
    m.ins(248, {33});
    // Write through explicit scalar-aligned offsets.
    m.ins(65, {10, 34, 30, 15});  // &wg.a (offset 0)
    m.ins(65, {11, 35, 30, 16});  // &wg.b (offset 4)
    m.ins(65, {12, 36, 30, 17});  // &wg.c (offset 12)
    m.ins(62, {34, 22});          // a = 100
    m.ins(62, {35, 28});          // b = (44,55)
    m.ins(62, {36, 29});          // c = (66,77,88)
    // Stream each loaded component into the output to stay within the AISA
    // register budget under robustBufferAccess guards.
    m.ins(65, {14, 45, 31, 15, 15});
    m.ins(61, {3, 37, 34});
    m.ins(62, {45, 37});
    m.ins(61, {4, 38, 35});
    m.ins(81, {3, 40, 38, 0});
    m.ins(65, {14, 46, 31, 15, 16});
    m.ins(62, {46, 40});
    m.ins(81, {3, 41, 38, 1});
    m.ins(65, {14, 47, 31, 15, 17});
    m.ins(62, {47, 41});
    m.ins(61, {5, 39, 36});
    m.ins(81, {3, 42, 39, 0});
    m.ins(65, {14, 48, 31, 15, 18});
    m.ins(62, {48, 42});
    m.ins(81, {3, 43, 39, 1});
    m.ins(65, {14, 49, 31, 15, 19});
    m.ins(62, {49, 43});
    m.ins(81, {3, 44, 39, 2});
    m.ins(65, {14, 50, 31, 15, 20});
    m.ins(62, {50, 44});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(51);
    return m.bytes();
}

// SPV_KHR_workgroup_memory_explicit_layout aliasing case: two Aliased
// Workgroup Block variables (A array[4] stride 4; B {x@0, y@8}) share the
// same underlying workgroup storage.  Stores through A are observed via B.
inline std::vector<uint8_t> workgroup_explicit_layout_alias_module() {
    Module m(kVersion14);
    m.ins(17, {1});
    m.ins(17, {4428});
    m.ins(10, Module::str_words("SPV_KHR_workgroup_memory_explicit_layout"));
    m.ins(14, {0, 1});
    m.entry_point(5, 26, "main", {23, 24, 25});
    m.ins(16, {26, 17, 1, 1, 1});
    // ids: 1 void,2 fn,3 uint,4 arr4,5 structA,6 structB,7 out_arr2,
    // 8 out struct,9 ptr WG A,10 ptr WG B,11 ptr WG uint,
    // 12 ptr SB out,13 ptr SB uint,
    // 14..17 uint 0..3, 18 uint 4 (lengths), 19..22 uint 10,20,30,40,
    // 23 var A, 24 var B, 25 var out, 26 main, 27 label.
    m.ins(71, {4, 6, 4});       // A.a ArrayStride 4
    m.ins(71, {5, 2});          // structA Block
    m.ins(72, {5, 0, 35, 0});   // member Offset 0
    m.ins(71, {6, 2});          // structB Block
    m.ins(72, {6, 0, 35, 0});   // x Offset 0
    m.ins(72, {6, 1, 35, 8});   // y Offset 8
    m.ins(71, {7, 6, 4});       // out_arr2 ArrayStride 4
    m.ins(71, {8, 2});          // out Block
    m.ins(72, {8, 0, 35, 0});
    m.ins(71, {23, 20});        // var A Aliased
    m.ins(71, {24, 20});        // var B Aliased
    m.ins(71, {25, 34, 0});
    m.ins(71, {25, 33, 0});
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(21, {3, 32, 0});
    m.ins(43, {3, 14, 0});
    m.ins(43, {3, 15, 1});
    m.ins(43, {3, 16, 2});
    m.ins(43, {3, 17, 3});
    m.ins(43, {3, 18, 4});
    m.ins(43, {3, 19, 10});
    m.ins(43, {3, 20, 20});
    m.ins(43, {3, 21, 30});
    m.ins(43, {3, 22, 40});
    m.ins(28, {4, 3, 18});      // uint[4]
    m.ins(30, {5, 4});          // A { uint[4] }
    m.ins(30, {6, 3, 3});       // B { uint, uint }
    m.ins(28, {7, 3, 16});      // uint[2]
    m.ins(30, {8, 7});
    m.ins(32, {9, 4, 5});
    m.ins(32, {10, 4, 6});
    m.ins(32, {11, 4, 3});
    m.ins(32, {12, 12, 8});
    m.ins(32, {13, 12, 3});
    m.ins(59, {9, 23, 4});
    m.ins(59, {10, 24, 4});
    m.ins(59, {12, 25, 12});
    m.ins(54, {1, 26, 0, 2});
    m.ins(248, {27});
    // Write 10,20,30,40 into A.a[0..3].
    m.ins(65, {11, 28, 23, 14, 14});
    m.ins(65, {11, 29, 23, 14, 15});
    m.ins(65, {11, 30, 23, 14, 16});
    m.ins(65, {11, 31, 23, 14, 17});
    m.ins(62, {28, 19});
    m.ins(62, {29, 20});
    m.ins(62, {30, 21});
    m.ins(62, {31, 22});
    // Read B.x (offset 0) and B.y (offset 8).
    m.ins(65, {11, 32, 24, 14});
    m.ins(65, {11, 33, 24, 15});
    m.ins(61, {3, 34, 32});
    m.ins(61, {3, 35, 33});
    m.ins(65, {13, 36, 25, 14, 14});
    m.ins(65, {13, 37, 25, 14, 15});
    m.ins(62, {36, 34});
    m.ins(62, {37, 35});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(38);
    return m.bytes();
}


// Minimal SPIR-V 1.4 compute shader for extension-only / capability-declaration
// gating tests.  No Workgroup variable is declared; optional base/8-bit/16-bit
// WorkgroupMemoryExplicitLayout capabilities and the extension are emitted.
inline std::vector<uint8_t> workgroup_explicit_layout_declaration_module(
    bool with_base, bool with_8bit, bool with_16bit, bool with_extension) {
    Module m(kVersion14);
    m.ins(17, {1});  // Shader
    if (with_base) m.ins(17, {4428});
    if (with_8bit) m.ins(17, {4429});
    if (with_16bit) m.ins(17, {4430});
    if (with_extension)
        m.ins(10, Module::str_words(
                      "SPV_KHR_workgroup_memory_explicit_layout"));
    m.ins(14, {0, 1});
    m.entry_point(5, 9, "main", {8});
    m.ins(16, {9, 17, 1, 1, 1});
    m.ins(71, {5, 2});        // Block
    m.ins(72, {5, 0, 35, 0});  // Offset 0
    m.ins(71, {8, 34, 0});
    m.ins(71, {8, 33, 0});
    m.ins(19, {1});
    m.ins(33, {2, 1});
    m.ins(21, {3, 32, 0});
    m.ins(43, {3, 6, 5});
    m.ins(43, {3, 12, 0});
    m.ins(30, {5, 3});
    m.ins(32, {7, 12, 5});  // ptr StorageBuffer struct
    m.ins(32, {4, 12, 3});  // ptr StorageBuffer uint
    m.ins(59, {7, 8, 12});
    m.ins(54, {1, 9, 0, 2});
    m.ins(248, {10});
    m.ins(65, {4, 11, 8, 12});
    m.ins(62, {11, 6});
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(13);
    return m.bytes();
}


// SPV_EXT_shader_stencil_export test module builder.  Default options produce
// a spec-valid fragment shader writing FragStencilRefEXT (BuiltIn 5014) and a
// constant colour output; fields allow the compiler/ICD negative matrix
// (missing extension/capability/mode/type/storage/stage, duplicates, partial
// writes) to be synthesized inline without new shader files.
struct StencilExportOptions {
    uint32_t ref_value = 0xA5u;
    uint32_t width = 32u;
    bool is_signed = true;
    bool with_color = true;
    bool with_capability = true;
    bool with_extension = true;
    bool with_mode = true;
    bool duplicate_mode = false;
    bool mode_extra_operand = false;
    uint32_t execution_model = 4u;  // Fragment=4, Vertex=0, GLCompute=5
    uint32_t storage_class = 3u;    // Output=3, Input=1
    bool write_ref = true;
    bool duplicate_output = false;
    bool branch_partial_write = false;
    // 0 scalar int, 1 float32 scalar, 2 vec4 int, 3 bool
    int type_kind = 0;
};

inline std::vector<uint8_t> stencil_export_module(
    const StencilExportOptions& o = StencilExportOptions()) {
    Module m(kVersion13);
    uint32_t next = 1;
    const uint32_t idVoid = next++;
    const uint32_t idFn = next++;
    const uint32_t idS = next++;
    const uint32_t idElem = (o.type_kind == 2) ? next++ : 0u;
    const uint32_t idFloat = next++;
    const uint32_t idVec4 = next++;
    const uint32_t idPtrS = next++;
    const uint32_t idPtrC = next++;
    const uint32_t idOutS = next++;
    const uint32_t idOutC = next++;
    const uint32_t idOutS2 = next++;
    const uint32_t idMain = next++;
    const uint32_t idEntry = next++;
    const uint32_t idThen = next++;
    const uint32_t idElse = next++;
    const uint32_t idMerge = next++;
    const uint32_t idRef = next++;
    const uint32_t idF0 = next++;
    const uint32_t idF1 = next++;
    const uint32_t idC4 = next++;
    const uint32_t idBool = next++;
    const uint32_t idTrue = next++;

    m.ins(17, {1});  // OpCapability Shader
    if (o.width == 8) m.ins(17, {39});
    if (o.width == 16) {
        m.ins(17, {22});    // Int16
        m.ins(17, {4436});  // StorageInputOutput16
    }
    if (o.width == 64) m.ins(17, {11});
    if (o.width == 32 && o.type_kind == 0 && o.is_signed)
        {}  // 32-bit signed needs no capability
    if (o.with_capability) m.ins(17, {5013});  // StencilExportEXT
    if (o.with_extension)
        m.ins(10, Module::str_words("SPV_EXT_shader_stencil_export"));
    m.ins(14, {0, 1});  // OpMemoryModel Logical GLSL450
    std::vector<uint32_t> iface;
    iface.reserve(3);
    iface.push_back(idOutS);
    if (o.duplicate_output) iface.push_back(idOutS2);
    if (o.with_color) iface.push_back(idOutC);
    m.entry_point_vec(o.execution_model, idMain, "main", iface);
    if (o.execution_model == 4u)
        m.ins(16, {idMain, 7});  // OriginUpperLeft
    if (o.execution_model == 5u)
        m.ins(16, {idMain, 17, 1, 1, 1});  // LocalSize 1 1 1
    if (o.with_mode) {
        m.ins(16, {idMain, 5027});  // StencilRefReplacingEXT
        if (o.mode_extra_operand) m.ins(16, {idMain, 5027, 0});
        if (o.duplicate_mode) m.ins(16, {idMain, 5027});
    }
    // Annotations / decorations.
    m.ins(71, {idOutS, 11, 5014});  // BuiltIn FragStencilRefEXT
    if (o.duplicate_output) m.ins(71, {idOutS2, 11, 5014});
    if (o.with_color) m.ins(71, {idOutC, 30, 0});  // Location 0
    // Types.
    m.ins(19, {idVoid});
    m.ins(33, {idFn, idVoid});
    if (o.type_kind == 0) {
        m.ins(21, {idS, o.width, o.is_signed ? 1u : 0u});
    } else if (o.type_kind == 1) {
        m.ins(22, {idS, 32});
    } else if (o.type_kind == 2) {
        m.ins(21, {idElem, 32, 1});
        m.ins(23, {idS, idElem, 4});
    } else {
        m.ins(20, {idS});
    }
    m.ins(22, {idFloat, 32});
    m.ins(23, {idVec4, idFloat, 4});
    m.ins(32, {idPtrS, o.storage_class, idS});
    m.ins(32, {idPtrC, 3, idVec4});
    // Constants used for the stencil value and colour output.
    if (o.type_kind == 0) {
        if (o.width == 64) {
            m.ins(43, {idS, idRef,
                       static_cast<uint32_t>(o.ref_value & 0xFFFFFFFFu),
                       static_cast<uint32_t>(0u)});
        } else {
            const uint32_t mask = o.width >= 32
                                      ? 0xFFFFFFFFu
                                      : ((1u << o.width) - 1u);
            m.ins(43, {idS, idRef, o.ref_value & mask});
        }
    } else if (o.type_kind == 1) {
        m.ins(43, {idS, idRef, 0x3F800000u});
    } else if (o.type_kind == 2) {
        m.ins(46, {idS, idRef});
    } else {
        m.ins(41, {idS, idRef});
    }
    m.ins(43, {idFloat, idF0, 0u});
    m.ins(43, {idFloat, idF1, 0x3F800000u});
    m.ins(44, {idVec4, idC4, idF1, idF0, idF0, idF1});
    m.ins(20, {idBool});
    m.ins(41, {idBool, idTrue});
    // Variables.
    m.ins(59, {idPtrS, idOutS, o.storage_class});
    if (o.duplicate_output) m.ins(59, {idPtrS, idOutS2, o.storage_class});
    if (o.with_color) m.ins(59, {idPtrC, idOutC, 3});
    // Function body.
    m.ins(54, {idVoid, idMain, 0, idFn});
    m.ins(248, {idEntry});
    if (o.with_color) m.ins(62, {idOutC, idC4});
    if (o.branch_partial_write) {
        m.ins(247, {idMerge, 0});  // OpSelectionMerge
        m.ins(250, {idTrue, idThen, idElse});
        m.ins(248, {idThen});
        if (o.type_kind == 0 && o.write_ref)
            m.ins(62, {idOutS, idRef});
        m.ins(249, {idMerge});
        m.ins(248, {idElse});
        m.ins(249, {idMerge});
        m.ins(248, {idMerge});
    } else {
        if (o.write_ref && o.type_kind == 0 && o.storage_class == 3u) {
            m.ins(62, {idOutS, idRef});
            if (o.duplicate_output) m.ins(62, {idOutS2, idRef});
        }
    }
    m.ins(253, {});
    m.ins(56, {});
    m.set_bound(next + 1);
    return m.bytes();
}

}  // namespace aurora_spirv13_test
