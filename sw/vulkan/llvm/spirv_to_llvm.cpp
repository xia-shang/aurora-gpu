// Minimal SPIR-V compute subset -> textual LLVM IR.
//
// This is the front-end half of the G2 LLVM bring-up path.  It deliberately
// implements only the small subset required by the vecadd/SAXPY demo kernels:
//
//   * GLCompute entry point, LocalSize
//   * scalar 32-bit float / unsigned-or-signed int SSA values
//   * StorageBuffer blocks with runtime arrays (std430, ArrayStride 4)
//   * PushConstant blocks (member offsets from OpMemberDecorate Offset)
//   * BuiltIn GlobalInvocationId / LocalInvocationId component reads
//   * Function-local scalar variables (materialised as LLVM allocas; LLVM
//     mem2reg promotes them, which is the point of running opt)
//   * straight-line arithmetic, comparisons, select-free branches, phi
//
// Anything else is rejected with a diagnostic naming the construct.  The
// fallback (SPIRV-LLVM-Translator) is not bundled; see
// docs/12-llvm-compiler.md for the exact coverage and limitations.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "llvm_backend.hpp"

namespace aurora {
namespace llvm_backend {
namespace {

constexpr uint32_t kSpvMagic = 0x07230203u;

enum SpvOp : uint16_t {
    OpNop = 0,
    OpUndef = 1,
    OpSource = 3,
    OpSourceExtension = 4,
    OpName = 5,
    OpMemberName = 6,
    OpString = 7,
    OpLine = 8,
    OpExtension = 10,
    OpExtInstImport = 11,
    OpExtInst = 12,
    OpMemoryModel = 14,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpCapability = 17,
    OpTypeVoid = 19,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeMatrix = 24,
    OpTypeImage = 25,
    OpTypeSampler = 26,
    OpTypeSampledImage = 27,
    OpTypeArray = 28,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypeOpaque = 31,
    OpTypePointer = 32,
    OpTypeFunction = 33,
    OpConstantTrue = 41,
    OpConstantFalse = 42,
    OpConstant = 43,
    OpConstantComposite = 44,
    OpConstantNull = 46,
    OpSpecConstantTrue = 48,
    OpSpecConstantFalse = 49,
    OpSpecConstant = 50,
    OpSpecConstantComposite = 51,
    OpSpecConstantOp = 52,
    OpFunction = 54,
    OpFunctionParameter = 55,
    OpFunctionEnd = 56,
    OpFunctionCall = 57,
    OpVariable = 59,
    OpLoad = 61,
    OpStore = 62,
    OpAccessChain = 65,
    OpInBoundsAccessChain = 66,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpCompositeExtract = 81,
    OpCopyObject = 83,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpConvertUToF = 112,
    OpBitcast = 124,
    OpSNegate = 126,
    OpFNegate = 127,
    OpIAdd = 128,
    OpFAdd = 129,
    OpISub = 130,
    OpFSub = 131,
    OpIMul = 132,
    OpFMul = 133,
    OpUDiv = 134,
    OpSDiv = 135,
    OpFDiv = 136,
    OpUMod = 137,
    OpSRem = 138,
    OpSMod = 139,
    OpFRem = 140,
    OpLogicalEqual = 164,
    OpLogicalNotEqual = 165,
    OpLogicalOr = 166,
    OpLogicalAnd = 167,
    OpLogicalNot = 168,
    OpSelect = 169,
    OpIEqual = 170,
    OpINotEqual = 171,
    OpUGreaterThan = 172,
    OpSGreaterThan = 173,
    OpUGreaterThanEqual = 174,
    OpSGreaterThanEqual = 175,
    OpULessThan = 176,
    OpSLessThan = 177,
    OpULessThanEqual = 178,
    OpSLessThanEqual = 179,
    OpFOrdEqual = 180,
    OpFOrdNotEqual = 182,
    OpFOrdLessThan = 184,
    OpFOrdGreaterThan = 186,
    OpFOrdLessThanEqual = 188,
    OpFOrdGreaterThanEqual = 190,
    OpShiftRightLogical = 194,
    OpShiftRightArithmetic = 195,
    OpShiftLeftLogical = 196,
    OpBitwiseOr = 197,
    OpBitwiseXor = 198,
    OpBitwiseAnd = 199,
    OpNot = 200,
    OpControlBarrier = 224,
    OpMemoryBarrier = 225,
    OpPhi = 245,
    OpLoopMerge = 246,
    OpSelectionMerge = 247,
    OpLabel = 248,
    OpBranch = 249,
    OpBranchConditional = 250,
    OpSwitch = 251,
    OpKill = 252,
    OpReturn = 253,
    OpReturnValue = 254,
    OpUnreachable = 255,
    OpNoLine = 317,
    OpModuleProcessed = 330,
    OpExecutionModeId = 331,
};

enum SpvDecoration : uint32_t {
    DecBlock = 2,
    DecBufferBlock = 3,
    DecArrayStride = 6,
    DecBuiltIn = 11,
    DecBinding = 33,
    DecDescriptorSet = 34,
    DecOffset = 35,
};

enum SpvBuiltIn : uint32_t {
    BuiltInNumWorkGroups = 24,
    BuiltInWorkgroupId = 26,
    BuiltInLocalInvocationId = 27,
    BuiltInGlobalInvocationId = 28,
};

enum SpvStorage : uint32_t {
    StorageInput = 1,
    StorageUniform = 2,
    StorageWorkgroup = 4,
    StorageFunction = 7,
    StoragePushConstant = 9,
    StorageStorageBuffer = 12,
};

enum ExecutionModel : uint32_t { ExecutionModelGLCompute = 5 };

struct Type {
    enum Kind {
        Void,
        Bool,
        Int,
        Float,
        Vector,
        RuntimeArray,
        Array,
        Struct,
        Pointer,
        Function,
    } kind = Void;
    uint32_t width = 0;
    bool is_signed = false;
    uint32_t elem = 0;    // vector/array/pointer element
    uint32_t count = 0;   // vector width
    std::vector<uint32_t> members;
};

struct Constant {
    uint32_t type = 0;
    std::vector<uint32_t> words;  // literal words or component ids
    bool composite = false;
};

struct Decoration {
    bool has_binding = false, has_set = false, has_builtin = false;
    bool has_stride = false, block = false;
    uint32_t binding = 0, set = 0, builtin = 0, array_stride = 0;
    std::map<uint32_t, uint32_t> member_offsets;
    std::map<uint32_t, uint32_t> member_builtins;
};

struct Variable {
    uint32_t type = 0;     // OpTypePointer id
    uint32_t storage = 0;
    uint32_t initializer = 0;
    std::string name;
};

struct Insn {
    uint16_t op = 0;
    std::vector<uint32_t> args;
};

struct Block {
    uint32_t id = 0;
    std::vector<Insn> insns;
};

struct Function {
    uint32_t id = 0;
    uint32_t return_type = 0;
    std::vector<Block> blocks;
};

// Value in the emitted IR: type spelling + textual operand ("%v12" or a
// literal).
struct Emitted {
    std::string ty;
    std::string text;
    bool integer_constant = false;
    int64_t integer = 0;
};

// A pointer being chased through OpAccessChain.  `llvm` is the current base
// SSA pointer; `const_offset` accumulates struct members/constant indices.
struct Ptr {
    enum class Space { Function, Storage, Push, Input, Workgroup } space =
        Space::Function;
    uint32_t cur_type = 0;  // SPIR-V type currently pointed at
    uint32_t storage = 0;
    std::string llvm;  // alloca or buffer base ("" for Push/Input)
    int64_t const_offset = 0;
    uint32_t builtin = 0;
    uint32_t component = 0;
};

std::string decode_string(const std::vector<uint32_t>& ops, size_t* index) {
    std::string s;
    size_t i = *index;
    bool done = false;
    while (i < ops.size() && !done) {
        uint32_t w = ops[i++];
        for (int b = 0; b < 4; ++b) {
            char c = static_cast<char>((w >> (8 * b)) & 0xFF);
            if (c == '\0') {
                done = true;
                break;
            }
            s.push_back(c);
        }
    }
    *index = i;
    return s;
}

class Frontend {
public:
    Frontend(const uint8_t* data, size_t size, const CompileOptions& options)
        : words_(reinterpret_cast<const uint32_t*>(data)),
          nwords_(size / 4),
          opts_(options) {}

    FrontendResult run() {
        FrontendResult r;
        if (!parse(&r.error)) {
            r.ok = false;
            return r;
        }
        if (!prepare(&r.error)) return r;
        if (!emit(&r.error)) return r;
        r.ok = true;
        r.ir = os_.str();
        r.bindings = bindings_;
        r.local_size[0] = local_size_[0];
        r.local_size[1] = local_size_[1];
        r.local_size[2] = local_size_[2];
        r.entry_name = entry_name_;
        return r;
    }

private:
    // ----- parsing ---------------------------------------------------------
    bool parse(std::string* error) {
        if (!words_ || nwords_ < 5) {
            *error = "SPIR-V blob is too small";
            return false;
        }
        if (words_[0] != kSpvMagic) {
            *error = "bad SPIR-V magic";
            return false;
        }
        size_t i = 5;
        while (i < nwords_) {
            const uint32_t w = words_[i];
            const uint16_t op = static_cast<uint16_t>(w & 0xFFFF);
            const uint16_t wc = static_cast<uint16_t>(w >> 16);
            if (wc == 0 || i + wc > nwords_) {
                *error = "malformed SPIR-V instruction stream";
                return false;
            }
            std::vector<uint32_t> args(words_ + i + 1, words_ + i + wc);
            if (!handle_instruction(op, args, error)) return false;
            i += wc;
        }
        if (in_function_) {
            *error = "SPIR-V function is not terminated";
            return false;
        }
        if (!saw_entry_) {
            *error = "shader has no GLCompute OpEntryPoint";
            return false;
        }
        return true;
    }

    bool handle_instruction(uint16_t op, const std::vector<uint32_t>& a,
                            std::string* error) {
        switch (op) {
            case OpCapability: {
                if (a.empty()) return fail(error, "malformed OpCapability");
                // Only the Shader capability is accepted.  Kernel, image,
                // tensor and other capabilities imply constructs this
                // front-end does not model.
                if (a[0] != 1) {
                    return fail(error,
                                "SPIR-V capability " + std::to_string(a[0]) +
                                    " is not supported by the LLVM bring-up "
                                    "front-end (only Shader)");
                }
                return true;
            }
            case OpMemoryModel:
                return true;
            case OpEntryPoint: {
                if (a.size() < 3) return fail(error, "malformed OpEntryPoint");
                if (a[0] != ExecutionModelGLCompute) {
                    return fail(error,
                                "only GLCompute entry points are supported by "
                                "the LLVM bring-up front-end");
                }
                if (saw_entry_)
                    return fail(error, "multiple OpEntryPoint declarations");
                saw_entry_ = true;
                entry_id_ = a[1];
                size_t pos = 2;
                entry_name_ = decode_string(a, &pos);
                for (size_t k = pos; k < a.size(); ++k)
                    interface_.insert(a[k]);
                return true;
            }
            case OpExecutionMode: {
                if (a.size() < 2) return fail(error, "malformed OpExecutionMode");
                if (a[0] != entry_id_ && entry_id_ != 0) return true;
                if (a[1] != 17 && a[1] != 38) {
                    return fail(error,
                                "unsupported execution mode " +
                                    std::to_string(a[1]));
                }
                if (a.size() < 5)
                    return fail(error, "malformed LocalSize execution mode");
                local_size_[0] = a[2];
                local_size_[1] = a[3];
                local_size_[2] = a[4];
                return true;
            }
            case OpExecutionModeId:
                return fail(error,
                            "OpExecutionModeId (specialization-constant "
                            "LocalSize) is not supported");
            case OpName: {
                if (a.size() >= 2) {
                    size_t pos = 1;
                    names_[a[0]] = decode_string(a, &pos);
                }
                return true;
            }
            case OpMemberName:
            case OpSource:
            case OpSourceExtension:
            case OpString:
            case OpLine:
            case OpNoLine:
            case OpExtension:
            case OpExtInstImport:
            case OpModuleProcessed:
                return true;
            case OpExtInst:
                return fail(error,
                            "GLSL.std.450 extended instructions are not "
                            "supported by the LLVM bring-up front-end");
            case OpTypeVoid:
            case OpTypeBool:
            case OpTypeInt:
            case OpTypeFloat:
            case OpTypeVector:
            case OpTypeRuntimeArray:
            case OpTypeArray:
            case OpTypeStruct:
            case OpTypePointer:
            case OpTypeFunction: {
                if (!handle_type(op, a, error)) return false;
                return true;
            }
            case OpTypeMatrix:
            case OpTypeImage:
            case OpTypeSampler:
            case OpTypeSampledImage:
            case OpTypeOpaque:
                return fail(error, "SPIR-V type is not supported by the LLVM "
                                   "bring-up front-end");
            case OpConstant:
            case OpConstantTrue:
            case OpConstantFalse:
            case OpConstantComposite:
            case OpConstantNull: {
                if (!handle_constant(op, a, error)) return false;
                return true;
            }
            case OpSpecConstant:
            case OpSpecConstantTrue:
            case OpSpecConstantFalse:
            case OpSpecConstantComposite:
            case OpSpecConstantOp:
                return fail(error,
                            "specialization constants are not supported by the "
                            "LLVM bring-up front-end");
            case OpDecorate:
            case OpMemberDecorate:
                return handle_decoration(op, a, error);
            case OpVariable: {
                if (a.size() < 3) return fail(error, "malformed OpVariable");
                Variable v;
                v.type = a[0];
                v.storage = a[2];
                v.initializer = a.size() > 3 ? a[3] : 0;
                v.name = names_.count(a[1]) ? names_[a[1]] : "";
                if (in_function_) {
                    if (v.storage != StorageFunction)
                        return fail(error,
                                    "only Function storage-class variables are "
                                    "allowed inside a function");
                    function_vars_[a[1]] = v;
                } else {
                    variables_[a[1]] = v;
                }
                return true;
            }
            case OpFunction: {
                if (in_function_)
                    return fail(error, "only one function is supported");
                if (a.size() < 4) return fail(error, "malformed OpFunction");
                in_function_ = true;
                fn_.id = a[1];
                fn_.return_type = a[0];
                return true;
            }
            case OpFunctionParameter:
                return fail(error,
                            "function parameters/helper functions are not "
                            "supported by the LLVM bring-up front-end");
            case OpFunctionEnd:
                if (!in_function_)
                    return fail(error, "stray OpFunctionEnd");
                in_function_ = false;
                return true;
            case OpLabel: {
                if (!in_function_ || a.empty())
                    return fail(error, "stray OpLabel");
                Block b;
                b.id = a[0];
                fn_.blocks.push_back(b);
                return true;
            }
            case OpPhi:
            case OpSelect:
            case OpFunctionCall:
                if (!in_function_) return fail(error, "instruction outside function");
                return append(op, a);
            default:
                if (!in_function_) return true;  // ignore unknown module metadata
                return append(op, a), true;
        }
    }

    bool handle_type(uint16_t op, const std::vector<uint32_t>& a,
                     std::string* error) {
        // SPIR-V result-producing instructions put the result id first for
        // OpType*, unlike OpConstant/OpVariable/OpFunction where the result
        // type precedes the id.
        if (a.empty()) return fail(error, "type instruction without result id");
        const uint32_t id = a[0];
        Type t;
        switch (op) {
            case OpTypeVoid:
                t.kind = Type::Void;
                break;
            case OpTypeBool:
                t.kind = Type::Bool;
                break;
            case OpTypeInt:
                if (a.size() < 3) return fail(error, "malformed OpTypeInt");
                t.kind = Type::Int;
                t.width = a[1];
                t.is_signed = a[2] != 0;
                break;
            case OpTypeFloat:
                if (a.size() < 2) return fail(error, "malformed OpTypeFloat");
                t.kind = Type::Float;
                t.width = a[1];
                break;
            case OpTypeVector:
                if (a.size() < 3) return fail(error, "malformed OpTypeVector");
                t.kind = Type::Vector;
                t.elem = a[1];
                t.count = a[2];
                break;
            case OpTypeRuntimeArray:
                if (a.size() < 2)
                    return fail(error, "malformed OpTypeRuntimeArray");
                t.kind = Type::RuntimeArray;
                t.elem = a[1];
                break;
            case OpTypeArray:
                if (a.size() < 3) return fail(error, "malformed OpTypeArray");
                t.kind = Type::Array;
                t.elem = a[1];
                break;
            case OpTypeStruct:
                t.kind = Type::Struct;
                if (a.size() < 2) return fail(error, "malformed OpTypeStruct");
                t.members.assign(a.begin() + 1, a.end());
                break;
            case OpTypePointer:
                if (a.size() < 3) return fail(error, "malformed OpTypePointer");
                t.kind = Type::Pointer;
                t.elem = a[2];   // pointee
                t.width = a[1];  // storage class (unused)
                break;
            case OpTypeFunction:
                t.kind = Type::Function;
                t.elem = a.size() > 1 ? a[1] : 0;
                break;
            default:
                return fail(error, "unknown type opcode");
        }
        types_[id] = t;
        return true;
    }

    bool handle_constant(uint16_t op, const std::vector<uint32_t>& a,
                         std::string* error) {
        if (a.size() < 2) return fail(error, "malformed constant");
        Constant c;
        c.type = a[0];
        c.composite = (op == OpConstantComposite);
        if (op == OpConstantTrue || op == OpConstantFalse) {
            c.words = {op == OpConstantTrue ? 1u : 0u};
        } else if (op == OpConstantNull) {
            c.words = {0u};
        } else {
            c.words.assign(a.begin() + 2, a.end());
        }
        constants_[a[1]] = c;
        return true;
    }

    bool handle_decoration(uint16_t op, const std::vector<uint32_t>& a,
                           std::string* error) {
        if (a.size() < 2) return fail(error, "malformed decoration");
        const uint32_t target = a[0];
        if (op == OpMemberDecorate) {
            if (a.size() < 3) return fail(error, "malformed OpMemberDecorate");
            const uint32_t member = a[1];
            const uint32_t dec = a[2];
            if (dec == DecOffset && a.size() >= 4)
                decorations_[target].member_offsets[member] = a[3];
            else if (dec == DecBuiltIn && a.size() >= 4)
                decorations_[target].member_builtins[member] = a[3];
            return true;
        }
        const uint32_t dec = a[1];
        Decoration& d = decorations_[target];
        switch (dec) {
            case DecBlock:
            case DecBufferBlock:
                d.block = true;
                break;
            case DecArrayStride:
                d.has_stride = true;
                d.array_stride = a.size() >= 3 ? a[2] : 0;
                break;
            case DecBuiltIn:
                d.has_builtin = true;
                d.builtin = a.size() >= 3 ? a[2] : 0;
                break;
            case DecBinding:
                d.has_binding = true;
                d.binding = a.size() >= 3 ? a[2] : 0;
                break;
            case DecDescriptorSet:
                d.has_set = true;
                d.set = a.size() >= 3 ? a[2] : 0;
                break;
            default:
                break;
        }
        return true;
    }

    bool append(uint16_t op, const std::vector<uint32_t>& args) {
        if (fn_.blocks.empty()) {
            // Instructions before the first OpLabel are not valid SPIR-V.
            return false;
        }
        Insn i;
        i.op = op;
        i.args = args;
        fn_.blocks.back().insns.push_back(std::move(i));
        return true;
    }

    // ----- preparation -----------------------------------------------------
    bool prepare(std::string* error) {
        auto rtit = types_.find(fn_.return_type);
        if (rtit == types_.end() || rtit->second.kind != Type::Void)
            return fail(error, "the entry point must return void");
        // Descriptor variables in ascending (set, binding) order.
        struct D { uint32_t set, binding, id; };
        std::vector<D> descs;
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            if (v.storage != StorageStorageBuffer &&
                v.storage != StorageUniform)
                continue;
            auto dit = decorations_.find(kv.first);
            if (dit == decorations_.end() || !dit->second.has_binding ||
                !dit->second.has_set)
                return fail(error, "storage buffer variable '" + v.name +
                                       "' is missing DescriptorSet/Binding");
            if (v.storage == StorageUniform)
                return fail(error,
                            "uniform blocks (Uniform storage class) are not "
                            "supported by the LLVM bring-up front-end; use a "
                            "storage buffer");
            descs.push_back({dit->second.set, dit->second.binding, kv.first});
        }
        std::sort(descs.begin(), descs.end(), [](const D& a, const D& b) {
            if (a.set != b.set) return a.set < b.set;
            return a.binding < b.binding;
        });
        for (size_t i = 0; i < descs.size(); ++i) {
            BindingSlot slot;
            slot.set = descs[i].set;
            slot.binding = descs[i].binding;
            if (!opts_.binding_offsets.empty()) {
                auto it = opts_.binding_offsets.find({slot.set, slot.binding});
                if (it == opts_.binding_offsets.end())
                    return fail(error, "pipeline layout has no slot for "
                                       "descriptor set " +
                                           std::to_string(slot.set) +
                                           " binding " +
                                           std::to_string(slot.binding));
                slot.const_bank_offset = it->second;
            } else {
                slot.const_bank_offset =
                    0x100 + static_cast<uint32_t>(i) * 16;
            }
            if (slot.const_bank_offset < 0x100 ||
                slot.const_bank_offset + 16 > 0x800)
                return fail(error, "descriptor slot offset out of range");
            bindings_.push_back(slot);
            buffer_slots_[descs[i].id] = slot.const_bank_offset;
        }
        // Push constant block (at most one in this subset).
        for (const auto& kv : variables_) {
            if (kv.second.storage != StoragePushConstant) continue;
            if (push_var_ != 0)
                return fail(error, "multiple push-constant blocks");
            push_var_ = kv.first;
        }
        // Input builtins.
        for (const auto& kv : variables_) {
            if (kv.second.storage != StorageInput) continue;
            auto dit = decorations_.find(kv.first);
            if (dit == decorations_.end() || !dit->second.has_builtin)
                return fail(error,
                            "input variable without a BuiltIn decoration is "
                            "not supported");
            input_builtins_[kv.first] = dit->second.builtin;
        }
        if (fn_.id != entry_id_)
            return fail(error,
                        "OpEntryPoint does not name the module's function");
        // Reject storage classes the lowering cannot execute before emitting
        // any IR, so the diagnostic names the variable rather than an opcode.
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const std::string label =
                v.name.empty() ? std::to_string(kv.first) : v.name;
            if (v.storage == StorageWorkgroup)
                return fail(error, "workgroup (shared) memory variable '" +
                                       label +
                                       "' is not supported by the LLVM "
                                       "bring-up front-end");
            if (v.storage != StorageFunction && v.storage != StorageInput &&
                v.storage != StoragePushConstant &&
                v.storage != StorageStorageBuffer)
                return fail(error, "storage class " +
                                       std::to_string(v.storage) +
                                       " of variable '" + label +
                                       "' is not supported by the LLVM "
                                       "bring-up front-end");
        }
        return true;
    }

    // ----- LLVM IR emission ------------------------------------------------
    static std::string llvm_scalar(const Type& t) {
        if (t.kind == Type::Bool) return "i1";
        if (t.kind == Type::Int) {
            if (t.width == 32) return "i32";
            if (t.width == 64) return "i64";
            if (t.width == 8) return "i8";
            if (t.width == 16) return "i16";
            if (t.width == 1) return "i1";
        }
        if (t.kind == Type::Float) {
            if (t.width == 32) return "float";
            if (t.width == 64) return "double";
            if (t.width == 16) return "half";
        }
        return "";
    }

    std::string llvm_type(uint32_t id) {
        auto it = types_.find(id);
        if (it == types_.end()) return "";
        const Type& t = it->second;
        if (t.kind == Type::Pointer) return "ptr";
        if (t.kind == Type::Vector) {
            const std::string e = llvm_scalar(types_.at(t.elem));
            if (e.empty()) return "";
            return "<" + std::to_string(t.count) + " x " + e + ">";
        }
        return llvm_scalar(t);
    }

    static uint32_t align_of(const std::string& ty) {
        if (ty == "i64" || ty == "double") return 8;
        if (ty == "i8" || ty == "i16" || ty == "half") return 2;
        if (ty == "ptr") return 8;
        return 4;
    }

    static uint32_t natural_size(const std::string& ty) {
        if (ty == "i8") return 1;
        if (ty == "i16" || ty == "half") return 2;
        if (ty == "i32" || ty == "float") return 4;
        if (ty == "i64" || ty == "double" || ty == "ptr") return 8;
        return 0;
    }

    bool const_scalar(uint32_t id, uint32_t* out) {
        auto it = constants_.find(id);
        if (it == constants_.end() || it->second.composite ||
            it->second.words.empty())
            return false;
        *out = it->second.words[0];
        return true;
    }

    std::string new_tmp() {
        return "%g" + std::to_string(temp_++);
    }

    std::string emit_alloca(uint32_t var_id, uint32_t type_id,
                            std::string* error) {
        const Type& pt = types_.at(type_id);
        if (pt.kind != Type::Pointer) {
            *error = "function variable is not a pointer";
            return "";
        }
        const std::string ty = llvm_type(pt.elem);
        if (ty.empty() || ty == "ptr") {
            *error = "unsupported function variable type";
            return "";
        }
        const std::string name = "%var" + std::to_string(var_id);
        os_ << "  " << name << " = alloca " << ty << ", align "
            << align_of(ty) << "\n";
        return name;
    }

    void flush_ptr(Ptr* p) {
        if (p->space != Ptr::Space::Function && p->space != Ptr::Space::Storage)
            return;
        if (p->const_offset == 0) return;
        const std::string t = new_tmp();
        os_ << "  " << t << " = getelementptr i8, ptr " << p->llvm
            << ", i64 " << p->const_offset << "\n";
        p->llvm = t;
        p->const_offset = 0;
    }

    bool append_dynamic_index(Ptr* p, uint32_t index_id, uint32_t elem_type,
                              uint32_t stride, std::string* error) {
        // Constant indices never reach here.
        auto vit = values_.find(index_id);
        if (vit == values_.end()) {
            *error = "access chain index has no value";
            return false;
        }
        const std::string ety = llvm_type(elem_type);
        if (ety.empty()) {
            *error = "unsupported array element type in access chain";
            return false;
        }
        flush_ptr(p);
        const std::string idx = vit->second.text;
        if (vit->second.ty != "i32" && vit->second.ty != "i64") {
            *error = "dynamic index must be i32 or i64";
            return false;
        }
        const uint32_t natural = natural_size(ety);
        const std::string t = new_tmp();
        if (natural == stride) {
            os_ << "  " << t << " = getelementptr " << ety << ", ptr " << p->llvm
                << ", " << vit->second.ty << " " << idx << "\n";
        } else {
            const std::string scaled = new_tmp();
            os_ << "  " << scaled << " = mul " << vit->second.ty << " " << idx
                << ", " << stride << "\n";
            os_ << "  " << t << " = getelementptr i8, ptr " << p->llvm << ", "
                << vit->second.ty << " " << scaled << "\n";
        }
        p->llvm = t;
        return true;
    }

    bool access_chain(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed OpAccessChain");
        const uint32_t ptr_id = ins.args[1];
        const uint32_t base = ins.args[2];
        auto pit = ptrs_.find(base);
        if (pit == ptrs_.end())
            return fail(error, "access chain base is not a pointer");
        Ptr p = pit->second;
        for (size_t k = 3; k < ins.args.size(); ++k) {
            const uint32_t idx_id = ins.args[k];
            Type cur = types_.at(p.cur_type);
            if (cur.kind == Type::Struct) {
                uint32_t member = 0;
                if (!const_scalar(idx_id, &member))
                    return fail(error,
                                "struct member index must be a constant");
                if (member >= cur.members.size())
                    return fail(error, "struct member index out of range");
                auto dit = decorations_.find(p.cur_type);
                if (dit != decorations_.end()) {
                    auto oit = dit->second.member_offsets.find(member);
                    if (oit != dit->second.member_offsets.end())
                        p.const_offset += oit->second;
                }
                p.cur_type = cur.members[member];
                continue;
            }
            if (cur.kind == Type::RuntimeArray || cur.kind == Type::Array) {
                auto dit = decorations_.find(p.cur_type);
                uint32_t stride = 0;
                if (dit != decorations_.end() && dit->second.has_stride)
                    stride = dit->second.array_stride;
                if (stride == 0) {
                    const std::string e = llvm_type(cur.elem);
                    stride = natural_size(e);
                }
                if (stride == 0)
                    return fail(error, "array element has unknown stride");
                uint32_t idx = 0;
                if (const_scalar(idx_id, &idx)) {
                    p.const_offset += static_cast<int64_t>(idx) * stride;
                } else {
                    if (!append_dynamic_index(&p, idx_id, cur.elem, stride,
                                              error))
                        return false;
                }
                p.cur_type = cur.elem;
                continue;
            }
            if (cur.kind == Type::Vector) {
                uint32_t idx = 0;
                if (!const_scalar(idx_id, &idx))
                    return fail(error,
                                "dynamic vector component indexing is not "
                                "supported");
                if (idx >= cur.count)
                    return fail(error, "vector component out of range");
                if (p.space == Ptr::Space::Input)
                    p.component = idx;
                else
                    p.const_offset += 4 * idx;
                p.cur_type = cur.elem;
                continue;
            }
            return fail(error,
                        "access chain descends into unsupported type kind " +
                            std::to_string(static_cast<int>(cur.kind)));
        }
        ptrs_[ptr_id] = p;
        return true;
    }

    bool emit_value(uint32_t id, const std::string& ty,
                    const std::string& expr, std::string* error) {
        Emitted e;
        e.ty = ty;
        e.text = "%v" + std::to_string(id);
        values_[id] = e;
        os_ << "  " << e.text << " = " << expr << "\n";
        return true;
    }

    std::string int_literal(uint32_t v) { return std::to_string(v); }

    std::string float_literal(const Type& t, uint32_t bits) {
        if (t.width == 32) {
            float f;
            std::memcpy(&f, &bits, 4);
            char buf[64];
            // Always include an exponent so the literal is lexically a
            // floating-point constant (`0` is an integer literal in LLVM IR).
            std::snprintf(buf, sizeof buf, "%.9e", static_cast<double>(f));
            return buf;
        }
        double d;
        uint64_t wide = 0;
        std::memcpy(&wide, &bits, 4);
        std::memcpy(&d, &wide, 8);
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17e", d);
        return buf;
    }

    bool operand(uint32_t id, Emitted* out, std::string* error) {
        auto vit = values_.find(id);
        if (vit != values_.end()) {
            *out = vit->second;
            return true;
        }
        auto cit = constants_.find(id);
        if (cit == constants_.end())
            return fail(error, "value %" + std::to_string(id) +
                                   " has no definition");
        const Type& t = types_.at(cit->second.type);
        Emitted e;
        if (!cit->second.composite) {
            if (t.kind == Type::Float) {
                e.ty = llvm_scalar(t);
                e.text = float_literal(t, cit->second.words[0]);
            } else if (t.kind == Type::Int || t.kind == Type::Bool) {
                e.ty = llvm_scalar(t);
                e.integer_constant = true;
                e.integer = static_cast<int32_t>(cit->second.words[0]);
                e.text = int_literal(cit->second.words[0]);
            } else {
                return fail(error,
                            "constant of unsupported kind in operand position");
            }
        } else {
            e.ty = llvm_scalar(t);
            if (t.kind == Type::Vector) {
                return fail(error,
                            "vector composite constants are not supported");
            }
            return fail(error, "composite constant is not a scalar");
        }
        *out = e;
        return true;
    }

    bool builtin_call(uint32_t builtin, uint32_t component,
                      std::string* error) {
        const char* name = nullptr;
        switch (builtin) {
            case BuiltInGlobalInvocationId:
                if (component == 0) name = "aurora.global_id_x";
                else if (component == 1) name = "aurora.global_id_y";
                else if (component == 2) name = "aurora.global_id_z";
                break;
            case BuiltInLocalInvocationId:
                if (component == 0) name = "aurora.local_id_x";
                else if (component == 1) name = "aurora.local_id_y";
                else if (component == 2) name = "aurora.local_id_z";
                break;
            case BuiltInWorkgroupId:
                if (component == 0) name = "aurora.workgroup_id_x";
                else if (component == 1) name = "aurora.workgroup_id_y";
                else if (component == 2) name = "aurora.workgroup_id_z";
                break;
            case BuiltInNumWorkGroups:
                if (component == 0) name = "aurora.num_workgroups_x";
                else if (component == 1) name = "aurora.num_workgroups_y";
                else if (component == 2) name = "aurora.num_workgroups_z";
                break;
            default:
                break;
        }
        if (!name)
            return fail(error, "unsupported builtin input " +
                                   std::to_string(builtin) + " component " +
                                   std::to_string(component));
        return true;
    }

    bool load(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed OpLoad");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t ptr_id = ins.args[2];
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end()) return fail(error, "OpLoad from non-pointer");
        Ptr p = pit->second;
        const std::string ty = llvm_type(result_type);
        if (ty.empty()) return fail(error, "OpLoad has an unsupported type");
        if (p.space == Ptr::Space::Push) {
            if (ty == "float")
                return emit_value(result_id, ty,
                                  "call float @aurora.push_f32(i32 " +
                                      std::to_string(p.const_offset) + ")",
                                  error);
            if (ty == "i32")
                return emit_value(result_id, ty,
                                  "call i32 @aurora.push_i32(i32 " +
                                      std::to_string(p.const_offset) + ")",
                                  error);
            return fail(error,
                        "push constants of type " + ty +
                            " are not supported (only i32/float)");
        }
        if (p.space == Ptr::Space::Input) {
            if (ty != "i32")
                return fail(error,
                            "vector builtin loads are not supported; access a "
                            "scalar component");
            if (!builtin_call(p.builtin, p.component, error)) return false;
            const char* name = nullptr;
            switch (p.builtin) {
                case BuiltInGlobalInvocationId:
                    name = p.component == 0   ? "aurora.global_id_x"
                           : p.component == 1 ? "aurora.global_id_y"
                                              : "aurora.global_id_z";
                    break;
                case BuiltInLocalInvocationId:
                    name = p.component == 0   ? "aurora.local_id_x"
                           : p.component == 1 ? "aurora.local_id_y"
                                              : "aurora.local_id_z";
                    break;
                case BuiltInWorkgroupId:
                    name = p.component == 0   ? "aurora.workgroup_id_x"
                           : p.component == 1 ? "aurora.workgroup_id_y"
                                              : "aurora.workgroup_id_z";
                    break;
                case BuiltInNumWorkGroups:
                    name = p.component == 0   ? "aurora.num_workgroups_x"
                           : p.component == 1 ? "aurora.num_workgroups_y"
                                              : "aurora.num_workgroups_z";
                    break;
                default:
                    break;
            }
            return emit_value(result_id, ty,
                              "call i32 @" + std::string(name) + "()", error);
        }
        if (p.space == Ptr::Space::Workgroup)
            return fail(error,
                        "workgroup (shared) memory is not supported by the LLVM "
                        "bring-up front-end");
        flush_ptr(&p);
        std::string expr = "load " + ty + ", ptr " + p.llvm + ", align " +
                           std::to_string(align_of(ty));
        return emit_value(result_id, ty, expr, error);
    }

    bool store(const Insn& ins, std::string* error) {
        if (ins.args.size() < 2) return fail(error, "malformed OpStore");
        const uint32_t ptr_id = ins.args[0];
        const uint32_t value_id = ins.args[1];
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end()) return fail(error, "OpStore to non-pointer");
        Ptr p = pit->second;
        if (p.space == Ptr::Space::Push || p.space == Ptr::Space::Input)
            return fail(error, "cannot store to push constants or inputs");
        if (p.space == Ptr::Space::Workgroup)
            return fail(error,
                        "workgroup (shared) memory is not supported by the LLVM "
                        "bring-up front-end");
        Emitted v;
        if (!operand(value_id, &v, error)) return false;
        flush_ptr(&p);
        os_ << "  store " << v.ty << " " << v.text << ", ptr " << p.llvm
            << ", align " << align_of(v.ty) << "\n";
        return true;
    }

    bool comparison(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed comparison");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        (void)result_type;
        const char* pred = nullptr;
        switch (ins.op) {
            case OpIEqual: pred = "eq"; break;
            case OpINotEqual: pred = "ne"; break;
            case OpUGreaterThan: pred = "ugt"; break;
            case OpSGreaterThan: pred = "sgt"; break;
            case OpUGreaterThanEqual: pred = "uge"; break;
            case OpSGreaterThanEqual: pred = "sge"; break;
            case OpULessThan: pred = "ult"; break;
            case OpSLessThan: pred = "slt"; break;
            case OpULessThanEqual: pred = "ule"; break;
            case OpSLessThanEqual: pred = "sle"; break;
            default: break;
        }
        if (pred)
            return emit_value(result_id, "i1",
                              "icmp " + std::string(pred) + " " + a.ty + " " +
                                  a.text + ", " + b.text,
                              error);
        switch (ins.op) {
            case OpFOrdEqual: pred = "oeq"; break;
            case OpFOrdNotEqual: pred = "one"; break;
            case OpFOrdLessThan: pred = "olt"; break;
            case OpFOrdGreaterThan: pred = "ogt"; break;
            case OpFOrdLessThanEqual: pred = "ole"; break;
            case OpFOrdGreaterThanEqual: pred = "oge"; break;
            default: break;
        }
        if (!pred)
            return fail(error, "unsupported comparison opcode " +
                                   std::to_string(ins.op));
        return emit_value(result_id, "i1",
                          "fcmp " + std::string(pred) + " " + a.ty + " " +
                              a.text + ", " + b.text,
                          error);
    }

    bool binary(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed binary op");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        const std::string ty = llvm_type(result_type);
        if (ty.empty()) return fail(error, "binary op has unsupported type");
        const char* op = nullptr;
        switch (ins.op) {
            case OpIAdd: op = "add"; break;
            case OpISub: op = "sub"; break;
            case OpIMul: op = "mul"; break;
            case OpFAdd: op = "fadd"; break;
            case OpFSub: op = "fsub"; break;
            case OpFMul: op = "fmul"; break;
            case OpFDiv: op = "fdiv"; break;
            case OpUDiv: op = "udiv"; break;
            case OpSDiv: op = "sdiv"; break;
            case OpUMod: op = "urem"; break;
            case OpSRem: op = "srem"; break;
            case OpSMod: op = "srem"; break;
            case OpFRem: op = "frem"; break;
            case OpShiftLeftLogical: op = "shl"; break;
            case OpShiftRightLogical: op = "lshr"; break;
            case OpShiftRightArithmetic: op = "ashr"; break;
            case OpBitwiseAnd: op = "and"; break;
            case OpBitwiseOr: op = "or"; break;
            case OpBitwiseXor: op = "xor"; break;
            default: break;
        }
        if (!op)
            return fail(error,
                        "unsupported arithmetic opcode " +
                            std::to_string(ins.op));
        return emit_value(result_id, ty,
                          std::string(op) + " " + ty + " " + a.text + ", " +
                              b.text,
                          error);
    }

    bool convert(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed conversion");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        const std::string ton = llvm_type(result_type);
        const char* op = nullptr;
        switch (ins.op) {
            case OpConvertFToS:
            case OpConvertFToU:
                op = "fptosi";
                if (ins.op == OpConvertFToU) op = "fptoui";
                break;
            case OpConvertSToF: op = "sitofp"; break;
            case OpConvertUToF: op = "uitofp"; break;
            case OpBitcast: op = "bitcast"; break;
            case OpSNegate:
                return emit_value(result_id, a.ty, "sub " + a.ty + " 0, " +
                                                      a.text,
                                  error);
            case OpFNegate:
                return emit_value(result_id, a.ty, "fneg " + a.ty + " " +
                                                      a.text,
                                  error);
            default:
                return fail(error,
                            "unsupported conversion opcode " +
                                std::to_string(ins.op));
        }
        return emit_value(result_id, ton,
                          std::string(op) + " " + a.ty + " " + a.text + " to " +
                              ton,
                          error);
    }

    bool emit(std::string* error) {
        os_ << "; Aurora LLVM bring-up front-end (G2)\n";
        os_ << "; entry point: " << entry_name_ << "\n";
        os_ << "declare i32 @aurora.global_id_x()\n";
        os_ << "declare i32 @aurora.global_id_y()\n";
        os_ << "declare i32 @aurora.global_id_z()\n";
        os_ << "declare i32 @aurora.local_id_x()\n";
        os_ << "declare i32 @aurora.local_id_y()\n";
        os_ << "declare i32 @aurora.local_id_z()\n";
        os_ << "declare i32 @aurora.workgroup_id_x()\n";
        os_ << "declare i32 @aurora.workgroup_id_y()\n";
        os_ << "declare i32 @aurora.workgroup_id_z()\n";
        os_ << "declare i32 @aurora.num_workgroups_x()\n";
        os_ << "declare i32 @aurora.num_workgroups_y()\n";
        os_ << "declare i32 @aurora.num_workgroups_z()\n";
        os_ << "declare i32 @aurora.push_i32(i32)\n";
        os_ << "declare float @aurora.push_f32(i32)\n";
        os_ << "declare ptr @aurora.buffer(i32)\n\n";
        os_ << "define void @main() {\n";

        bool first = true;
        for (const Block& b : fn_.blocks) {
            os_ << "bb" << b.id << ":\n";
            if (first) {
                // Allocas and descriptor bases live in the entry block so
                // LLVM mem2reg sees a canonical promotable form.
                for (const auto& kv : function_vars_) {
                    const std::string name = emit_alloca(kv.first, kv.second.type,
                                                         error);
                    if (name.empty()) return false;
                    alloca_names_[kv.first] = name;
                }
                if (!initialize_pointers(error)) return false;
                first = false;
            }
            for (const Insn& ins : b.insns) {
                if (!lower_insn(b, ins, error)) return false;
            }
        }
        os_ << "}\n";
        return true;
    }

    bool initialize_pointers(std::string* error) {
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            auto tit = types_.find(v.type);
            if (tit == types_.end() || tit->second.kind != Type::Pointer)
                return fail(error, "variable has a non-pointer type");
            Ptr p;
            p.cur_type = tit->second.elem;
            p.storage = v.storage;
            if (v.storage == StorageStorageBuffer) {
                auto sit = buffer_slots_.find(kv.first);
                if (sit == buffer_slots_.end())
                    return fail(error,
                                "storage buffer has no descriptor slot");
                p.space = Ptr::Space::Storage;
                p.llvm = "%buf" + std::to_string(kv.first);
                os_ << "  " << p.llvm << " = call ptr @aurora.buffer(i32 "
                    << sit->second << ")\n";
            } else if (v.storage == StorageFunction) {
                p.space = Ptr::Space::Function;
                auto ait = alloca_names_.find(kv.first);
                if (ait == alloca_names_.end())
                    return fail(error, "missing alloca for function variable");
                p.llvm = ait->second;
            } else if (v.storage == StorageInput) {
                p.space = Ptr::Space::Input;
                p.builtin = input_builtins_.at(kv.first);
            } else if (v.storage == StoragePushConstant) {
                p.space = Ptr::Space::Push;
            } else {
                return fail(error, "unsupported variable storage class");
            }
            ptrs_[kv.first] = p;
        }
        for (const auto& kv : function_vars_) {
            const Variable& v = kv.second;
            auto tit = types_.find(v.type);
            if (tit == types_.end() || tit->second.kind != Type::Pointer)
                return fail(error, "function variable has a non-pointer type");
            auto ait = alloca_names_.find(kv.first);
            if (ait == alloca_names_.end())
                return fail(error, "missing alloca for function variable");
            Ptr p;
            p.space = Ptr::Space::Function;
            p.cur_type = tit->second.elem;
            p.storage = StorageFunction;
            p.llvm = ait->second;
            ptrs_[kv.first] = p;
        }
        return true;
    }

    bool lower_insn(const Block& block, const Insn& ins, std::string* error) {
        switch (ins.op) {
            case OpVariable: {
                // Function variables were handled by emit()/alloca.
                return true;
            }
            case OpLoad: return load(ins, error);
            case OpStore: return store(ins, error);
            case OpAccessChain:
            case OpInBoundsAccessChain: return access_chain(ins, error);
            case OpCopyObject: {
                if (ins.args.size() < 3) return fail(error, "malformed copy");
                Emitted v;
                if (!operand(ins.args[2], &v, error)) return false;
                const std::string ty = llvm_type(ins.args[0]);
                return emit_value(ins.args[1], ty, "add " + ty + " " + v.text +
                                                      ", 0",
                                  error);
            }
            case OpIAdd:
            case OpISub:
            case OpIMul:
            case OpFAdd:
            case OpFSub:
            case OpFMul:
            case OpFDiv:
            case OpUDiv:
            case OpSDiv:
            case OpUMod:
            case OpSRem:
            case OpSMod:
            case OpFRem:
            case OpShiftLeftLogical:
            case OpShiftRightLogical:
            case OpShiftRightArithmetic:
            case OpBitwiseAnd:
            case OpBitwiseOr:
            case OpBitwiseXor:
                return binary(ins, error);
            case OpIEqual:
            case OpINotEqual:
            case OpUGreaterThan:
            case OpSGreaterThan:
            case OpUGreaterThanEqual:
            case OpSGreaterThanEqual:
            case OpULessThan:
            case OpSLessThan:
            case OpULessThanEqual:
            case OpSLessThanEqual:
            case OpFOrdEqual:
            case OpFOrdNotEqual:
            case OpFOrdLessThan:
            case OpFOrdGreaterThan:
            case OpFOrdLessThanEqual:
            case OpFOrdGreaterThanEqual:
                return comparison(ins, error);
            case OpConvertFToU:
            case OpConvertFToS:
            case OpConvertSToF:
            case OpConvertUToF:
            case OpBitcast:
            case OpSNegate:
            case OpFNegate:
                return convert(ins, error);
            case OpPhi: {
                if (ins.args.size() < 3 || (ins.args.size() - 2) % 2 != 0)
                    return fail(error, "malformed OpPhi");
                const uint32_t result_type = ins.args[0];
                const uint32_t result_id = ins.args[1];
                const std::string ty = llvm_type(result_type);
                if (ty.empty()) return fail(error, "OpPhi has unsupported type");
                std::string line = "%v" + std::to_string(result_id) + " = phi " +
                                   ty;
                for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                    // Phi operands may be defined in a block that appears
                    // later in textual order (loop backedges); LLVM's
                    // assembler accepts those forward references.
                    std::string text;
                    auto vit = values_.find(ins.args[k]);
                    if (vit != values_.end()) {
                        text = vit->second.text;
                    } else if (constants_.count(ins.args[k]) == 0) {
                        text = "%v" + std::to_string(ins.args[k]);
                    } else {
                        Emitted e;
                        if (!operand(ins.args[k], &e, error)) return false;
                        text = e.text;
                    }
                    line += " [ " + text + ", %bb" +
                            std::to_string(ins.args[k + 1]) + " ]";
                    if (k + 3 < ins.args.size()) line += ",";
                }
                Emitted e;
                e.ty = ty;
                e.text = "%v" + std::to_string(result_id);
                values_[result_id] = e;
                os_ << "  " << line << "\n";
                return true;
            }
            case OpSelect: {
                if (ins.args.size() < 5)
                    return fail(error, "malformed OpSelect");
                Emitted c, a, b;
                if (!operand(ins.args[2], &c, error) ||
                    !operand(ins.args[3], &a, error) ||
                    !operand(ins.args[4], &b, error))
                    return false;
                const std::string ty = llvm_type(ins.args[0]);
                return emit_value(ins.args[1], ty,
                                  "select " + c.ty + " " + c.text + ", " + a.ty +
                                      " " + a.text + ", " + b.ty + " " + b.text,
                                  error);
            }
            case OpSelectionMerge:
            case OpLoopMerge:
                return true;  // explicit branches carry the CFG
            case OpBranch: {
                if (ins.args.empty()) return fail(error, "malformed OpBranch");
                os_ << "  br label %bb" << ins.args[0] << "\n";
                return true;
            }
            case OpBranchConditional: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpBranchConditional");
                Emitted c;
                if (!operand(ins.args[0], &c, error)) return false;
                os_ << "  br i1 " << c.text << ", label %bb" << ins.args[1]
                    << ", label %bb" << ins.args[2] << "\n";
                return true;
            }
            case OpReturn:
            case OpReturnValue:
                os_ << "  ret void\n";
                return true;
            case OpUnreachable:
                os_ << "  unreachable\n";
                return true;
            case OpKill:
                return fail(error, "OpKill is only valid in fragment shaders");
            case OpSwitch:
                return fail(error,
                            "OpSwitch is not supported by the LLVM bring-up "
                            "front-end");
            case OpControlBarrier:
            case OpMemoryBarrier:
                return fail(error,
                            "barriers are not supported by the LLVM bring-up "
                            "front-end");
            case OpCompositeExtract:
            case OpFunctionCall:
                return fail(error,
                            "instruction " + std::to_string(ins.op) +
                                " is not supported by the LLVM bring-up "
                                "front-end");
            default:
                return fail(error,
                            "SPIR-V opcode " + std::to_string(ins.op) +
                                " is not supported by the LLVM bring-up "
                                "front-end");
        }
        (void)block;
    }

    static bool fail(std::string* error, const std::string& msg) {
        *error = msg;
        return false;
    }

    // Parsed module.
    const uint32_t* words_ = nullptr;
    size_t nwords_ = 0;
    CompileOptions opts_;
    std::map<uint32_t, Type> types_;
    std::map<uint32_t, Constant> constants_;
    std::map<uint32_t, Decoration> decorations_;
    std::map<uint32_t, Variable> variables_;
    std::map<uint32_t, Variable> function_vars_;
    std::map<uint32_t, std::string> names_;
    std::map<uint32_t, uint32_t> input_builtins_;
    std::map<uint32_t, uint32_t> buffer_slots_;
    std::set<uint32_t> interface_;

    bool in_function_ = false;
    bool saw_entry_ = false;
    uint32_t entry_id_ = 0;
    std::string entry_name_;
    uint32_t local_size_[3] = {1, 1, 1};
    uint32_t push_var_ = 0;
    Function fn_;

    // Emission state.
    std::ostringstream os_;
    std::map<uint32_t, Emitted> values_;
    std::map<uint32_t, Ptr> ptrs_;
    std::map<uint32_t, std::string> alloca_names_;
    std::vector<BindingSlot> bindings_;
    uint32_t temp_ = 0;
};

}  // namespace

FrontendResult spirv_to_llvm(const uint8_t* data, size_t size,
                             const CompileOptions& options) {
    if (size % 4 != 0) {
        FrontendResult r;
        r.error = "SPIR-V blob size is not a multiple of 4";
        return r;
    }
    Frontend f(data, size, options);
    return f.run();
}

}  // namespace llvm_backend
}  // namespace aurora
