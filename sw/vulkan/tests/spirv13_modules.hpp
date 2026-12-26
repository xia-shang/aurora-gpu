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

}  // namespace aurora_spirv13_test
