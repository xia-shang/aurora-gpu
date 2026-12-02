// SPIR-V 1.x compute subset -> AISA v1 compiler.
//
// The subset is deliberately explicit (see sw/vulkan/README.md): storage
// buffers (std430 arrays of 32-bit scalars/vectors), push constants, workgroup
// shared memory, 32-bit int/float scalar and vector arithmetic, comparisons,
// select, composite construct/extract/shuffle, structured control flow
// translated to label branches, and barriers.  Anything else is rejected with a
// diagnostic naming the SPIR-V instruction/capability.
//
// Output is an AISA word image plus metadata.  The AISA encoder lives in
// src/aisa.cpp, a C++ port of sw/aurora_asm/isa.py.
#include "aurora/compiler.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "aurora/aisa.hpp"
#include "aurora/backend.hpp"

namespace aurora {
namespace {

constexpr uint32_t SPV_MAGIC = 0x07230203u;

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
    OpCopyMemory = 63,
    OpAccessChain = 65,
    OpInBoundsAccessChain = 66,
    OpPtrAccessChain = 67,
    OpArrayLength = 68,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpVectorExtractDynamic = 77,
    OpVectorInsertDynamic = 78,
    OpVectorShuffle = 79,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpCompositeInsert = 82,
    OpCopyObject = 83,
    OpTranspose = 84,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpConvertUToF = 112,
    OpUConvert = 113,
    OpSConvert = 114,
    OpFConvert = 115,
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
    OpFMod = 141,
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
    OpFUnordEqual = 181,
    OpFOrdNotEqual = 182,
    OpFUnordNotEqual = 183,
    OpFOrdLessThan = 184,
    OpFUnordLessThan = 185,
    OpFOrdGreaterThan = 186,
    OpFUnordGreaterThan = 187,
    OpFOrdLessThanEqual = 188,
    OpFUnordLessThanEqual = 189,
    OpFOrdGreaterThanEqual = 190,
    OpFUnordGreaterThanEqual = 191,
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
    // SPV_KHR_integer_dot_product
    OpSDot = 4450,
    OpUDot = 4451,
    OpSUDot = 4452,
    OpSDotAccSat = 4453,
    OpUDotAccSat = 4454,
    OpSUDotAccSat = 4455,
    // SPV_KHR_cooperative_matrix
    OpTypeCooperativeMatrixKHR = 4456,
    OpCooperativeMatrixLoadKHR = 4457,
    OpCooperativeMatrixStoreKHR = 4458,
    OpCooperativeMatrixMulAddKHR = 4459,
    OpCooperativeMatrixLengthKHR = 4460,
};

enum SpvDecoration : uint32_t {
    DecBlock = 2,
    DecBufferBlock = 3,
    DecArrayStride = 6,
    DecBuiltIn = 11,
    DecLocation = 30,
    DecBinding = 33,
    DecDescriptorSet = 34,
    DecOffset = 35,
};

enum SpvBuiltIn : uint32_t {
    BuiltInPosition = 0,
    BuiltInPointSize = 1,
    BuiltInFragCoord = 15,
    BuiltInNumWorkGroups = 24,
    BuiltInWorkgroupId = 26,
    BuiltInLocalInvocationId = 27,
    BuiltInGlobalInvocationId = 28,
    BuiltInSubgroupSize = 36,
    BuiltInVertexIndex = 42,
};

enum SpvStorage : uint32_t {
    StorageUniformConstant = 0,
    StorageInput = 1,
    StorageUniform = 2,
    StorageOutput = 3,
    StorageWorkgroup = 4,
    StorageCrossWorkgroup = 5,
    StoragePrivate = 6,
    StorageFunction = 7,
    StoragePushConstant = 9,
    StorageImage = 11,
    StorageStorageBuffer = 12,
};

constexpr int VALUE_LIMIT = 23;     // R1..R23 persistent SSA values
constexpr int CONST_SCRATCH = 24;   // R24..R27 constant materialisation
constexpr int CONST_SCRATCH_END = 27;
constexpr int IMM_TMP = 28;         // scratch for 32-bit constant synthesis
constexpr int ADDR_PAIR = 30;       // R30/R31 address pair
constexpr int P_BRANCH = 0;
constexpr int P_SELECT = 1;
constexpr int P_CMP = 2;

// ---------------------------------------------------------------------------
// Module model
// ---------------------------------------------------------------------------

struct Insn {
    uint16_t op = 0;
    std::vector<uint32_t> args;
};

struct Type {
    enum Kind {
        Unknown,
        Void,
        Bool,
        Int,
        Float,
        Vector,
        Array,
        RuntimeArray,
        Struct,
        Pointer,
        Function,
        CooperativeMatrix,
        Unsupported,
    } kind = Unknown;
    uint32_t width = 0;
    uint32_t components = 0;
    uint32_t elem = 0;
    uint32_t storage = 0;
    bool is_signed = false;
    std::vector<uint32_t> members;
    bool array_length_known = false;
    uint32_t array_length = 0;
    // SPV_KHR_cooperative_matrix type parameters.  The *_id fields are the
    // SPIR-V constant ids; the resolved values are filled in by
    // validate_module() (constants are declared after types).
    uint32_t coop_component_id = 0;
    uint32_t coop_scope_id = 0;
    uint32_t coop_rows_id = 0;
    uint32_t coop_cols_id = 0;
    uint32_t coop_use_id = 0;
    uint32_t coop_component = 0;
    uint32_t coop_scope = 0;
    uint32_t coop_rows = 0;
    uint32_t coop_cols = 0;
    uint32_t coop_use = 0;
};

struct ConstVal {
    uint32_t type = 0;
    std::vector<uint32_t> words;
    bool is_composite = false;
};

struct Decoration {
    uint32_t descriptor_set = 0xFFFFFFFF;
    uint32_t binding = 0xFFFFFFFF;
    uint32_t builtin = 0xFFFFFFFF;
    uint32_t location = 0xFFFFFFFF;
    bool block = false;
    bool has_array_stride = false;
    uint32_t array_stride = 0;
    std::map<uint32_t, uint32_t> member_offsets;
    std::map<uint32_t, uint32_t> member_builtins;
};

struct VarInfo {
    uint32_t type = 0;
    uint32_t storage = 0;
    uint32_t initializer = 0;
    std::string name;
};

struct Block {
    uint32_t id = 0;
    std::vector<Insn> insns;
};

struct Function {
    uint32_t id = 0;
    uint32_t result_type = 0;
    uint32_t function_type = 0;
    std::vector<uint32_t> params;
    std::vector<Block> blocks;
};

struct EntryPoint {
    uint32_t model = 0;
    uint32_t id = 0;
    std::string name;
    std::vector<uint32_t> interfaces;
    uint32_t local_size[3] = {0, 0, 0};
    bool has_local_size = false;
};

struct Module {
    std::vector<Insn> insns;
    std::map<uint32_t, Type> types;
    std::map<uint32_t, ConstVal> constants;
    std::map<uint32_t, VarInfo> variables;
    std::map<uint32_t, Decoration> decorations;
    std::map<uint32_t, std::string> names;
    std::map<uint32_t, Function> functions;
    EntryPoint entry;
    uint32_t version = 0;
};

bool decode_string(const std::vector<uint32_t>& args, size_t first,
                   std::string* out, size_t* consumed = nullptr) {
    out->clear();
    size_t i = first;
    for (; i < args.size(); ++i) {
        const uint32_t w = args[i];
        for (int b = 0; b < 4; ++b) {
            const char c = static_cast<char>((w >> (8 * b)) & 0xFF);
            if (c == '\0') {
                if (consumed) *consumed = i - first + 1;
                return true;
            }
            out->push_back(c);
        }
    }
    return false;
}

bool parse_module(const uint8_t* data, size_t size, Module* m,
                  std::string* error) {
    if (!data || size < 20 || (size % 4) != 0) {
        *error = "invalid SPIR-V blob (must be at least 20 bytes, 4-byte "
                 "aligned)";
        return false;
    }
    std::vector<uint32_t> words(size / 4);
    std::memcpy(words.data(), data, size);
    if (words[0] != SPV_MAGIC) {
        if (words[0] == 0x03022307)
            *error = "big-endian SPIR-V modules are not supported";
        else
            *error = "not a SPIR-V module (bad magic)";
        return false;
    }
    const uint32_t major = (words[1] >> 16) & 0xFF;
    const uint32_t minor = (words[1] >> 8) & 0xFF;
    if (major != 1 || minor > 6) {
        *error = "unsupported SPIR-V version " + std::to_string(major) + "." +
                 std::to_string(minor) + " (supports 1.0..1.6)";
        return false;
    }
    m->version = words[1];
    if (words[4] != 0) {
        *error = "invalid SPIR-V schema";
        return false;
    }

    // Decode the instruction stream.
    size_t i = 5;
    while (i < words.size()) {
        const uint16_t wc = static_cast<uint16_t>(words[i] >> 16);
        const uint16_t op = static_cast<uint16_t>(words[i] & 0xFFFF);
        if (wc == 0 || i + wc > words.size()) {
            *error = "malformed SPIR-V instruction at word " +
                     std::to_string(i);
            return false;
        }
        Insn ins;
        ins.op = op;
        ins.args.assign(words.begin() + i + 1, words.begin() + i + wc);
        m->insns.push_back(std::move(ins));
        i += wc;
    }

    // Module pass.
    bool in_function = false;
    uint32_t current_function = 0;
    std::map<uint32_t, uint32_t> array_length_ids;
    for (const Insn& ins : m->insns) {
        switch (ins.op) {
            case OpCapability:
                break;
            case OpExtension:
                break;
            case OpExtInstImport:
                break;
            case OpMemoryModel: {
                if (ins.args.size() >= 2) {
                    if (ins.args[0] != 0) {
                        *error = "only Logical addressing is supported";
                        return false;
                    }
                    if (ins.args[1] != 1 && ins.args[1] != 3) {
                        *error = "only GLSL450/Vulkan memory models are "
                                 "supported";
                        return false;
                    }
                }
                break;
            }
            case OpEntryPoint: {
                if (ins.args.size() < 3) {
                    *error = "malformed OpEntryPoint";
                    return false;
                }
                m->entry.model = ins.args[0];
                m->entry.id = ins.args[1];
                size_t consumed = 0;
                if (!decode_string(ins.args, 2, &m->entry.name, &consumed)) {
                    *error = "malformed entry point name";
                    return false;
                }
                m->entry.interfaces.assign(ins.args.begin() + 2 + consumed,
                                           ins.args.end());
                break;
            }
            case OpExecutionMode: {
                if (ins.args.size() >= 4 && ins.args[0] == m->entry.id &&
                    ins.args[1] == 17) {  // LocalSize
                    m->entry.local_size[0] = ins.args[2];
                    m->entry.local_size[1] = ins.args[3];
                    m->entry.local_size[2] = ins.args[4];
                    m->entry.has_local_size = true;
                }
                break;
            }
            case OpExecutionModeId:
                *error = "OpExecutionModeId (specialization-constant workgroup "
                         "size) is not supported";
                return false;
            case OpName: {
                if (ins.args.size() >= 2) {
                    std::string s;
                    decode_string(ins.args, 1, &s);
                    m->names[ins.args[0]] = s;
                }
                break;
            }
            case OpMemberName:
                break;
            case OpDecorate: {
                if (ins.args.size() < 2) {
                    *error = "malformed OpDecorate";
                    return false;
                }
                Decoration& d = m->decorations[ins.args[0]];
                const uint32_t dec = ins.args[1];
                switch (dec) {
                    case DecBlock:
                    case DecBufferBlock:
                        d.block = true;
                        break;
                    case DecBuiltIn:
                        if (ins.args.size() >= 3) d.builtin = ins.args[2];
                        break;
                    case DecArrayStride:
                        if (ins.args.size() >= 3) {
                            d.has_array_stride = true;
                            d.array_stride = ins.args[2];
                        }
                        break;
                    case DecLocation:
                        if (ins.args.size() >= 3) d.location = ins.args[2];
                        break;
                    case DecBinding:
                        if (ins.args.size() >= 3) d.binding = ins.args[2];
                        break;
                    case DecDescriptorSet:
                        if (ins.args.size() >= 3)
                            d.descriptor_set = ins.args[2];
                        break;
                    default:
                        break;
                }
                break;
            }
            case OpMemberDecorate: {
                if (ins.args.size() < 4) {
                    *error = "malformed OpMemberDecorate";
                    return false;
                }
                Decoration& d = m->decorations[ins.args[0]];
                if (ins.args[2] == DecOffset)
                    d.member_offsets[ins.args[1]] = ins.args[3];
                if (ins.args[2] == DecBuiltIn)
                    d.member_builtins[ins.args[1]] = ins.args[3];
                break;
            }
            case OpTypeVoid: {
                Type t;
                t.kind = Type::Void;
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeBool: {
                Type t;
                t.kind = Type::Bool;
                t.width = 32;
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeInt: {
                Type t;
                t.kind = Type::Int;
                t.width = ins.args[1];
                t.is_signed = ins.args[2] != 0;
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeFloat: {
                Type t;
                // 16-bit arithmetic is emulated by converting through the
                // RefBackend's F2F.F16/F2F.F32 instructions; 32-bit is native.
                t.kind = (ins.args[1] == 16 || ins.args[1] == 32)
                             ? Type::Float
                             : Type::Unsupported;
                t.width = ins.args[1];
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeVector: {
                Type t;
                t.kind = Type::Vector;
                t.elem = ins.args[1];
                t.components = ins.args[2];
                t.width = 32;
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeArray: {
                Type t;
                t.kind = Type::Array;
                t.elem = ins.args[1];
                array_length_ids[ins.args[0]] = ins.args[2];
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeRuntimeArray: {
                Type t;
                t.kind = Type::RuntimeArray;
                t.elem = ins.args[1];
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeStruct: {
                Type t;
                t.kind = Type::Struct;
                t.members.assign(ins.args.begin() + 1, ins.args.end());
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypePointer: {
                Type t;
                t.kind = Type::Pointer;
                t.storage = ins.args[1];
                t.elem = ins.args[2];
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeFunction: {
                Type t;
                t.kind = Type::Function;
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeCooperativeMatrixKHR: {
                if (ins.args.size() < 6) {
                    *error = "malformed OpTypeCooperativeMatrixKHR";
                    return false;
                }
                Type t;
                t.kind = Type::CooperativeMatrix;
                t.coop_component_id = ins.args[1];
                t.coop_scope_id = ins.args[2];
                t.coop_rows_id = ins.args[3];
                t.coop_cols_id = ins.args[4];
                t.coop_use_id = ins.args[5];
                t.elem = ins.args[1];
                m->types[ins.args[0]] = t;
                break;
            }
            case OpTypeMatrix:
            case OpTypeImage:
            case OpTypeSampler:
            case OpTypeSampledImage:
            case OpTypeOpaque: {
                Type t;
                t.kind = Type::Unsupported;
                m->types[ins.args[0]] = t;
                break;
            }
            case OpConstant:
            case OpSpecConstant: {
                ConstVal c;
                c.type = ins.args[0];
                const Type* t = m->types.count(c.type) ? &m->types[c.type] : nullptr;
                if (ins.op == OpSpecConstant)
                    *error = "specialization constants are not supported; pass "
                             "values through push constants";
                if (!t || t->kind == Type::Unsupported) return false;
                for (size_t k = 2; k < ins.args.size(); ++k)
                    c.words.push_back(ins.args[k]);
                if (c.words.empty()) c.words.push_back(0);
                m->constants[ins.args[1]] = c;
                break;
            }
            case OpConstantTrue:
            case OpConstantFalse:
            case OpSpecConstantTrue:
            case OpSpecConstantFalse: {
                if (ins.op == OpSpecConstantTrue ||
                    ins.op == OpSpecConstantFalse) {
                    *error = "specialization constants are not supported";
                    return false;
                }
                ConstVal c;
                c.type = ins.args[0];
                c.words.push_back(ins.op == OpConstantTrue ? 1u : 0u);
                m->constants[ins.args[1]] = c;
                break;
            }
            case OpConstantComposite:
            case OpSpecConstantComposite: {
                if (ins.op == OpSpecConstantComposite) {
                    *error = "specialization constants are not supported";
                    return false;
                }
                ConstVal c;
                c.type = ins.args[0];
                c.is_composite = true;
                for (size_t k = 2; k < ins.args.size(); ++k) {
                    auto it = m->constants.find(ins.args[k]);
                    if (it == m->constants.end() || it->second.is_composite) {
                        *error = "unsupported composite constant";
                        return false;
                    }
                    c.words.push_back(it->second.words[0]);
                }
                m->constants[ins.args[1]] = c;
                break;
            }
            case OpConstantNull:
            case OpUndef: {
                ConstVal c;
                c.type = ins.args[0];
                const Type* t =
                    m->types.count(c.type) ? &m->types[c.type] : nullptr;
                const uint32_t n =
                    t && t->kind == Type::Vector
                        ? t->components
                        : (t && (t->kind == Type::Int || t->kind == Type::Float ||
                                 t->kind == Type::Bool)
                               ? 1
                               : 0);
                c.words.assign(n ? n : 1, 0);
                c.is_composite = n > 1;
                m->constants[ins.args[1]] = c;
                break;
            }
            case OpSpecConstantOp:
                *error = "OpSpecConstantOp is not supported";
                return false;
            case OpVariable: {
                if (ins.args.size() < 3) {
                    *error = "malformed OpVariable";
                    return false;
                }
                if (in_function) {
                    if (m->functions[current_function].blocks.empty()) {
                        *error = "function variable before OpLabel";
                        return false;
                    }
                    Block& b = m->functions[current_function].blocks.back();
                    Insn vi;
                    vi.op = OpVariable;
                    vi.args = ins.args;
                    b.insns.push_back(std::move(vi));
                } else {
                    VarInfo v;
                    v.type = ins.args[0];
                    v.storage = ins.args[2];
                    v.initializer = ins.args.size() > 3 ? ins.args[3] : 0;
                    auto nit = m->names.find(ins.args[1]);
                    if (nit != m->names.end()) v.name = nit->second;
                    m->variables[ins.args[1]] = v;
                }
                break;
            }
            case OpFunction: {
                if (ins.args.size() < 4) {
                    *error = "malformed OpFunction";
                    return false;
                }
                Function f;
                f.result_type = ins.args[0];
                f.id = ins.args[1];
                f.function_type = ins.args[3];
                m->functions[f.id] = std::move(f);
                current_function = ins.args[1];
                in_function = true;
                break;
            }
            case OpFunctionParameter: {
                if (in_function)
                    m->functions[current_function].params.push_back(ins.args[1]);
                break;
            }
            case OpFunctionEnd:
                in_function = false;
                current_function = 0;
                break;
            case OpLabel: {
                if (!in_function) {
                    *error = "OpLabel outside a function";
                    return false;
                }
                Block b;
                b.id = ins.args[0];
                m->functions[current_function].blocks.push_back(std::move(b));
                break;
            }
            case OpLine:
            case OpNoLine:
            case OpNop:
            case OpSource:
            case OpSourceExtension:
            case OpString:
            case OpModuleProcessed:
                break;
            default:
                if (in_function) {
                    if (m->functions[current_function].blocks.empty()) {
                        *error = "function instruction before OpLabel";
                        return false;
                    }
                    m->functions[current_function].blocks.back().insns.push_back(
                        ins);
                } else {
                    *error = "unexpected module-level SPIR-V instruction "
                             "(opcode " +
                             std::to_string(ins.op) + ")";
                    return false;
                }
                break;
        }
        if (!error->empty()) return false;
    }

    // Resolve array lengths now that all constants are known.
    for (auto& kv : array_length_ids) {
        auto cit = m->constants.find(kv.second);
        if (cit == m->constants.end() || cit->second.is_composite ||
            cit->second.words.empty()) {
            *error = "array length is not a constant integer";
            return false;
        }
        Type& t = m->types[kv.first];
        t.array_length = cit->second.words[0];
        t.array_length_known = true;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

class Compiler {
public:
    Compiler(Module m, CompileOptions opts)
        : m_(std::move(m)), opts_(std::move(opts)) {}

    CompileResult run();

private:
    bool fail(const std::string& msg) {
        if (result_.error.empty()) result_.error = msg;
        return false;
    }
    CompileResult finish_failure() {
        result_.ok = false;
        if (result_.error.empty()) result_.error = "compilation failed";
        return result_;
    }
    CompileResult fail_and_finish(const std::string& msg) {
        fail(msg);
        return finish_failure();
    }
    void warn(const std::string& msg) { result_.warnings.push_back(msg); }
    bool unsupported(const std::string& what, const Insn& ins) {
        return fail("unsupported SPIR-V construct '" + what + "' (opcode " +
                    std::to_string(ins.op) + "); see sw/vulkan/README.md");
    }

    // ---- types -----------------------------------------------------------
    const Type* type_of(uint32_t id) const {
        auto it = m_.types.find(id);
        return it == m_.types.end() ? nullptr : &it->second;
    }
    bool is_scalar(const Type* t) const {
        return t && (t->kind == Type::Int || t->kind == Type::Float ||
                     t->kind == Type::Bool);
    }
    bool is_32bit_scalar(const Type* t) const {
        if (!t) return false;
        if (t->kind == Type::Bool) return true;
        if (t->kind == Type::Int || t->kind == Type::Float)
            return t->width == 32;
        return false;
    }
    // 8/16/32-bit int or float, or bool (stored in a full 32-bit register).
    bool is_arithmetic_scalar(const Type* t) const {
        if (!t) return false;
        if (t->kind == Type::Bool) return true;
        if (t->kind != Type::Int && t->kind != Type::Float) return false;
        return t->width == 8 || t->width == 16 || t->width == 32;
    }
    const Type* scalar_elem(const Type* t) const {
        if (!t) return nullptr;
        return t->kind == Type::Vector ? type_of(t->elem) : t;
    }
    static uint32_t width_bytes(uint32_t bits) {
        return bits == 8 ? 1u : (bits == 16 ? 2u : 4u);
    }
    // Bytes occupied by one component in a storage buffer (1/2/4).
    uint32_t component_bytes(const Type* t) const {
        const Type* e = scalar_elem(t);
        if (!e || (e->kind != Type::Int && e->kind != Type::Float &&
                   e->kind != Type::Bool))
            return 0;
        return width_bytes(e->width);
    }
    // Bytes occupied by a value in storage (packed 8/16-bit elements).
    uint32_t value_storage_bytes(const Type* t) const {
        return value_components(t) * component_bytes(t);
    }
    uint32_t value_components(const Type* t) const {
        if (!t) return 0;
        if (t->kind == Type::Vector) return t->components;
        if (is_scalar(t)) return 1;
        return 0;
    }
    uint32_t value_bytes(const Type* t) const {
        return value_components(t) * 4;
    }
    uint32_t type_size_bytes(uint32_t type_id) const;
    uint32_t member_offset(uint32_t struct_id, uint32_t member) const;
    uint32_t array_stride(uint32_t type_id) const;
    bool is_descriptor_storage(uint32_t storage) const {
        return storage == StorageStorageBuffer || storage == StorageUniform;
    }
    uint32_t scalar_width(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        return t ? t->width : 0;
    }

    // ---- register allocation --------------------------------------------
    struct Val {
        int reg[4] = {0, 0, 0, 0};
        int count = 0;
        uint32_t type = 0;
        bool uniform = true;
        bool ok = false;
    };
    int alloc(int n);
    void free_regs(int reg, int n);
    bool alloc_val(const Type* t, uint32_t type_id, bool uniform, Val* out);
    bool constant_val(uint32_t id, Val* out);
    void begin_insn() { scratch_ = CONST_SCRATCH; }

    // ---- operands --------------------------------------------------------
    bool resolve(uint32_t id, Val* out);
    bool const_u32(uint32_t id, uint32_t* value) const;
    bool emit_const_into(int dst, uint32_t bits, int pred = -1,
                         bool invert = false);
    bool emit_mov(int dst, const Val& src, int component, int pred = -1,
                  bool invert = false);

    // ---- pointers --------------------------------------------------------
    struct Ptr {
        enum Space {
            None,
            Storage,
            PushConstant,
            Workgroup,
            Function,
            Private,
            Cooperative,
            InputBuiltin,
            // Graphics stages read/write canonical staging records through the
            // graphics constant-bank ABI (see aurora/backend.hpp).
            VertexInput,
            VertexOutput,
            FragmentInput,
            FragmentOutput,
        } space = None;
        uint32_t var_id = 0;
        uint32_t pointee = 0;
        // Byte offset = const_offset + sum(dyn[i].first * dyn[i].second).
        // Dynamic terms are materialised into a scratch register only when the
        // pointer is actually loaded/stored from, which keeps access chains
        // register-free.
        std::vector<std::pair<int, uint32_t>> dyn;
        int64_t const_offset = 0;
        uint32_t builtin = 0;
        int component = 0;
        int function_base = 0;
        int coop_tile = -1;
        bool uniform = true;
    };
    bool access_chain(const Insn& ins, Ptr* out);
    bool apply_index(Ptr* p, uint32_t current_type, uint32_t index_id,
                     uint32_t* next_type);
    bool graphics_address(const Ptr& p, uint32_t base_offset,
                          uint32_t stride, const char* what);
    bool load_ptr(const Ptr& p, uint32_t result_type_id, Val* out,
                  const Insn& ins);
    bool compute_offset(const Ptr& p, int* offset_reg);
    bool store_ptr(const Ptr& p, const Insn& ins, const Val& value);
    bool lower_builtin(const Ptr& p, uint32_t result_type_id, Val* out);

    // ---- lowering --------------------------------------------------------
    bool lower_insn(const Block& block, const Insn& ins);
    bool lower_alu(const Insn& ins, uint8_t op, bool is_float);
    bool lower_compare(const Insn& ins, bool is_float, uint8_t cmp_op,
                       bool unsigned_cmp);
    bool lower_select(const Insn& ins);
    bool lower_ext_inst(const Insn& ins);
    bool lower_load(const Insn& ins);
    bool lower_store(const Insn& ins);
    bool lower_access_chain(const Insn& ins);
    bool lower_composite(const Insn& ins);
    bool lower_convert(const Insn& ins, uint8_t fpop);
    bool lower_fconvert(const Insn& ins);
    bool lower_int_convert(const Insn& ins);
    bool lower_dot(const Insn& ins, bool signed_a, bool signed_b, bool acc,
                   bool saturating);
    // SPV_KHR_cooperative_matrix.  A cooperative matrix value lives in a
    // per-workgroup shared-memory tile (one 32-bit slot per element,
    // row-major); each of the 32 invocations of a subgroup owns
    // rows*cols/32 elements.  Load/store move elements between global memory
    // and the tile; mul-add expands to scalar MACs on the existing AISA ALU.
    const Type* coop_type(uint32_t type_id) const;
    const Type* coop_type_of_value(uint32_t id) const;
    int alloc_coop_tile(const std::string& what);
    bool coop_value_tile(uint32_t id, int* tile);
    void prepare_coop_liveness();
    void apply_coop_frees(size_t index);
    bool lower_coop_load(const Insn& ins);
    bool lower_coop_store(const Insn& ins);
    bool lower_coop_muladd(const Insn& ins);
    bool lower_coop_length(const Insn& ins);
    bool lower_coop_copy(int dst_tile, int src_tile, uint32_t type_id);
    bool lower_coop_fill(int dst_tile, uint32_t type_id, uint32_t scalar_bits);
    bool lower_coop_fill_reg(int dst_tile, uint32_t type_id, int reg);
    bool coop_validate_type(const Type& t, std::string* error) const;
    bool coop_validate_muladd(const Type& a, const Type& b, const Type& c,
                              const Type& r, uint32_t operands,
                              std::string* error);
    // Emits the global address of element (lane + e*32) of a cooperative
    // matrix load/store for the current lane into ADDR_PAIR and returns the
    // per-element immediate offset plus the lane*4 shared-memory base.
    bool coop_element_address(const Ptr& p, const Type& matrix,
                              uint32_t stride, uint32_t layout, bool store,
                              int* base_imm, int* step_imm, int* lane_x4);
    bool normalize_int(int reg, const Type* scalar);
    bool f16_to_f32(int dst, int src);
    bool f32_to_f16(int dst, int src);
    bool lower_branch(const Insn& ins);
    bool lower_phi_copies(uint32_t target_block, int pred, bool invert);
    bool lower_barrier(const Insn& ins);

    // ---- setup -----------------------------------------------------------
    bool validate_module();
    bool auto_assign_bindings();
    bool allocate_bindings();
    bool allocate_shared_memory();
    bool initialize_variable_pointers();
    bool initialize_private_vars();
    bool preallocate_phis();
    bool emit_entry_prologue();
    bool prepare_graphics_stage();
    void mark_cross_block_values();
    void prepare_block_liveness(const Block& block);
    void apply_frees(size_t index);
    void emit_listing();

    Module m_;
    CompileOptions opts_;
    CompileResult result_;
    aisa::Builder b_;
    std::map<uint32_t, Val> values_;
    std::map<uint32_t, Ptr> pointer_values_;
    std::map<uint32_t, bool> var_uniform_;
    std::map<uint32_t, int> function_vars_;
    std::map<uint32_t, int> smem_offsets_;
    std::map<uint32_t, std::vector<Insn>> phi_insns_;
    std::map<uint32_t, int> block_labels_;
    std::map<uint32_t, BindingSlot> slots_;
    std::map<uint32_t, int> coop_vars_;    // variable id -> smem tile offset
    std::map<uint32_t, int> coop_values_;  // SSA id -> smem tile offset
    std::map<uint32_t, uint32_t> coop_value_types_;  // SSA id -> matrix type
    std::map<uint32_t, size_t> coop_last_use_;
    std::map<size_t, std::vector<uint32_t>> coop_free_at_;
    std::vector<int> coop_free_tiles_;
    bool coop_single_block_ = false;
    int value_limit_ = VALUE_LIMIT;
    int max_reg_ = 1;
    uint32_t reg_used_ = 0;  // bits 1..value_limit_
    int scratch_ = CONST_SCRATCH;
    int smem_bytes_ = 0;
    uint32_t currently_lowered_block_ = 0xFFFFFFFF;
    // Graphics stage state.
    bool graphics_ = false;
    uint32_t stage_ = 0;  // SPIR-V ExecutionModel: 0 = Vertex, 4 = Fragment
    bool has_position_ = false;
    uint32_t graphics_in_stride_ = 0;
    uint32_t graphics_out_stride_ = 0;
    uint32_t max_in_location_ = 0;
    uint32_t max_out_location_ = 0;
    std::set<uint32_t> input_locations_;
    std::set<uint32_t> output_locations_;
    int graphics_index_reg_ = 29;  // reserved R29: 1-D global invocation id
    bool emitted_exit_ = false;
    // Block-local liveness (see prepare_block_liveness).
    std::set<uint32_t> block_results_;
    std::set<uint32_t> permanent_;
    std::map<uint32_t, size_t> block_last_use_;
    std::map<size_t, std::vector<uint32_t>> frees_at_;
    size_t current_index_ = 0;
};

uint32_t Compiler::type_size_bytes(uint32_t type_id) const {
    const Type* t = type_of(type_id);
    if (!t) return 0;
    switch (t->kind) {
        case Type::Bool:
        case Type::Int:
        case Type::Float:
            return 4;
        case Type::Vector:
            return 4 * t->components;
        case Type::Array:
            if (!t->array_length_known) return 0;
            return type_size_bytes(t->elem) * t->array_length;
        case Type::Struct: {
            uint32_t end = 0;
            for (size_t i = 0; i < t->members.size(); ++i) {
                const uint32_t off =
                    member_offset(type_id, static_cast<uint32_t>(i));
                end = std::max(end, off + type_size_bytes(t->members[i]));
            }
            return end;
        }
        default:
            return 0;
    }
}

uint32_t Compiler::member_offset(uint32_t struct_id, uint32_t member) const {
    auto it = m_.decorations.find(struct_id);
    if (it == m_.decorations.end()) return 0;
    auto mo = it->second.member_offsets.find(member);
    return mo == it->second.member_offsets.end() ? 0 : mo->second;
}

uint32_t Compiler::array_stride(uint32_t type_id) const {
    auto it = m_.decorations.find(type_id);
    if (it == m_.decorations.end() || !it->second.has_array_stride) return 0;
    return it->second.array_stride;
}

int Compiler::alloc(int n) {
    if (n <= 0 || n > 4) {
        fail("internal: invalid register group size");
        return -1;
    }
    const int align = (n % 2 == 0) ? 2 : 1;
    for (int start = 1; start + n - 1 <= value_limit_; ++start) {
        if (align == 2 && (start & 1)) continue;
        bool free = true;
        for (int k = 0; k < n; ++k)
            if (reg_used_ & (1u << (start + k))) {
                free = false;
                break;
            }
        if (!free) continue;
        for (int k = 0; k < n; ++k) reg_used_ |= (1u << (start + k));
        max_reg_ = std::max(max_reg_, start + n);
        return start;
    }
    fail("register pressure exceeded: no contiguous run of " +
         std::to_string(n) + " free registers among R1..R" +
         std::to_string(value_limit_) +
         "; simplify the shader (split it into simpler kernels)");
    return -1;
}

void Compiler::free_regs(int reg, int n) {
    for (int k = 0; k < n; ++k) reg_used_ &= ~(1u << (reg + k));
}

bool Compiler::alloc_val(const Type* t, uint32_t type_id, bool uniform,
                         Val* out) {
    const uint32_t n = value_components(t);
    if (n == 0 || n > 4)
        return fail("only scalar or 2-4 component vector values are "
                    "supported");
    if (t->kind == Type::Vector) {
        if (!is_arithmetic_scalar(type_of(t->elem)))
            return fail("only 8/16/32-bit int/float or bool vector components "
                        "are supported");
    } else if (!is_arithmetic_scalar(t)) {
        return fail("only 8/16/32-bit int/float or bool scalar/vector values "
                    "are supported");
    }
    const int r = alloc(static_cast<int>(n));
    if (r < 0) return false;
    out->count = static_cast<int>(n);
    out->type = type_id;
    out->uniform = uniform;
    out->ok = true;
    for (uint32_t i = 0; i < n; ++i) out->reg[i] = r + static_cast<int>(i);
    return true;
}

bool Compiler::emit_const_into(int dst, uint32_t bits, int pred, bool invert) {
    auto emit = [&](const aisa::Instr& in) {
        aisa::Instr i = in;
        if (pred >= 0) {
            i.pe = true;
            i.pred = static_cast<uint8_t>(pred);
            i.pi = invert;
        }
        b_.emit(i);
    };
    const int32_t s = static_cast<int32_t>(bits);
    if (s >= -(1 << 17) && s <= ((1 << 17) - 1)) {
        emit(aisa::make_mov_imm(dst, s));
        return true;
    }
    const uint32_t hi = bits >> 14;
    const uint32_t lo = bits & 0x3FFF;
    emit(aisa::make_mov_imm(dst, static_cast<int32_t>(hi)));
    emit(aisa::make_alu_imm(aisa::alu::SHL, dst, dst, 14));
    emit(aisa::make_mov_imm(IMM_TMP, static_cast<int32_t>(lo)));
    emit(aisa::make_alu(aisa::alu::OR, dst, dst, IMM_TMP));
    return true;
}

bool Compiler::constant_val(uint32_t id, Val* out) {
    auto it = m_.constants.find(id);
    if (it == m_.constants.end()) return false;
    const ConstVal& c = it->second;
    const Type* t = type_of(c.type);
    const uint32_t n = value_components(t);
    if (n == 0 || n > 4) return false;
    if (scratch_ + static_cast<int>(n) - 1 > CONST_SCRATCH_END)
        return fail("out of constant scratch registers (too many constant "
                    "operands in one instruction)");
    out->count = static_cast<int>(n);
    out->type = c.type;
    out->uniform = true;
    out->ok = true;
    const size_t words = c.is_composite ? c.words.size() : 1;
    if (words < n) return fail("malformed composite constant");
    const Type* elem = scalar_elem(t);
    for (uint32_t k = 0; k < n; ++k) {
        uint32_t bits = c.is_composite ? c.words[k] : c.words[0];
        // Normalise narrow integer constants to the register representation
        // (sign-extended signed / zero-extended unsigned 32-bit).
        if (elem && elem->kind == Type::Int && elem->width < 32) {
            const uint32_t mask =
                elem->width == 8 ? 0xFFu : 0xFFFFu;
            bits &= mask;
            if (elem->is_signed) {
                const uint32_t sign = elem->width == 8 ? 0x80u : 0x8000u;
                const uint32_t ext = elem->width == 8 ? 0xFFFFFF00u
                                                      : 0xFFFF0000u;
                if (bits & sign) bits |= ext;
            }
        }
        const int r = scratch_++;
        emit_const_into(r, bits);
        out->reg[k] = r;
    }
    return true;
}

bool Compiler::resolve(uint32_t id, Val* out) {
    auto it = values_.find(id);
    if (it != values_.end()) {
        *out = it->second;
        return true;
    }
    if (constant_val(id, out)) return true;
    return fail("use of undefined or unsupported SSA value %" +
                std::to_string(id));
}

bool Compiler::const_u32(uint32_t id, uint32_t* value) const {
    auto c = m_.constants.find(id);
    if (c == m_.constants.end()) return false;
    const Type* t = type_of(c->second.type);
    if (!t || t->kind != Type::Int || t->width != 32) return false;
    if (c->second.is_composite || c->second.words.empty()) return false;
    *value = c->second.words[0];
    return true;
}

bool Compiler::emit_mov(int dst, const Val& src, int component, int pred,
                        bool invert) {
    if (component < 0 || component >= src.count) return false;
    aisa::Instr i = aisa::make_mov(dst, src.reg[component]);
    if (pred >= 0) {
        i.pe = true;
        i.pred = static_cast<uint8_t>(pred);
        i.pi = invert;
    }
    b_.emit(i);
    return true;
}

// ---------------------------------------------------------------------------
// Builtins
// ---------------------------------------------------------------------------

bool Compiler::lower_builtin(const Ptr& p, uint32_t result_type_id, Val* out) {
    const Type* result_type = type_of(result_type_id);
    if (!result_type) return fail("builtin load result type unknown");
    if (p.builtin == BuiltInVertexIndex) {
        Val v;
        if (!alloc_val(result_type, result_type_id, false, &v)) return false;
        b_.emit(aisa::make_mov(v.reg[0], graphics_index_reg_));
        *out = v;
        return true;
    }
    if (p.builtin == BuiltInSubgroupSize) {
        Val v;
        if (!alloc_val(result_type, result_type_id, true, &v)) return false;
        for (int c = 0; c < v.count; ++c) emit_const_into(v.reg[c], 32);
        *out = v;
        return true;
    }
    if (p.component != 0) {
        auto vit = m_.variables.find(p.var_id);
        if (vit == m_.variables.end())
            return fail("internal: builtin variable not found");
        const Type* vt = type_of(vit->second.type);
        const Type* vec = vt ? type_of(vt->elem) : nullptr;
        if (!vec) return fail("builtin variable has a bad type");
        Ptr whole = p;
        whole.component = 0;
        Val full;
        if (!lower_builtin(whole, vt->elem, &full)) return false;
        if (p.component > full.count)
            return fail("builtin component index out of range");
        Val v;
        if (!alloc_val(result_type, result_type_id, false, &v)) return false;
        emit_mov(v.reg[0], full, p.component);
        *out = v;
        return true;
    }

    Val v;
    if (!alloc_val(result_type, result_type_id, false, &v)) return false;
    auto s2r = [&](int dst, uint32_t sr) { b_.emit(aisa::make_s2r(dst, sr)); };
    auto imad3 = [&](int dst, int a, int bb, int c) {
        aisa::Instr i = aisa::make_alu(aisa::alu::IMAD, dst, a, bb);
        i.rc = static_cast<uint8_t>(c);
        b_.emit(i);
    };
    for (int c = 0; c < v.count && c < 3; ++c) {
        const uint32_t cta = aisa::SR_CTAID_X + static_cast<uint32_t>(c);
        const uint32_t ntid = aisa::SR_NTID_X + static_cast<uint32_t>(c);
        const uint32_t tid = aisa::SR_TID_X + static_cast<uint32_t>(c);
        switch (p.builtin) {
            case BuiltInGlobalInvocationId:
                s2r(v.reg[c], tid);
                s2r(CONST_SCRATCH, ntid);
                s2r(CONST_SCRATCH + 1, cta);
                imad3(v.reg[c], CONST_SCRATCH + 1, CONST_SCRATCH, v.reg[c]);
                break;
            case BuiltInLocalInvocationId:
                s2r(v.reg[c], tid);
                break;
            case BuiltInWorkgroupId:
                s2r(v.reg[c], cta);
                break;
            case BuiltInNumWorkGroups:
                s2r(v.reg[c], aisa::SR_NCTAID_X + static_cast<uint32_t>(c));
                break;
            default:
                return fail("unsupported builtin input " +
                            std::to_string(p.builtin));
        }
    }
    v.uniform = p.builtin == BuiltInWorkgroupId ||
                p.builtin == BuiltInNumWorkGroups;
    *out = v;
    return true;
}

// ---------------------------------------------------------------------------
// Access chains
// ---------------------------------------------------------------------------

bool Compiler::apply_index(Ptr* p, uint32_t current_type, uint32_t index_id,
                           uint32_t* next_type) {
    const Type* t = type_of(current_type);
    if (!t) return fail("access chain references an unknown type");

    if (t->kind == Type::Struct) {
        uint32_t idx = 0;
        if (!const_u32(index_id, &idx))
            return fail("struct member index must be a constant");
        if (idx >= t->members.size())
            return fail("struct member index out of range");
        if (p->space == Ptr::VertexOutput) {
            auto dit = m_.decorations.find(current_type);
            const bool is_position =
                dit != m_.decorations.end() &&
                dit->second.member_builtins.count(idx) != 0 &&
                dit->second.member_builtins.at(idx) == BuiltInPosition;
            if (!is_position)
                return fail("vertex output struct member " +
                            std::to_string(idx) +
                            " is not gl_Position; only BuiltIn Position is "
                            "writable in the Aurora graphics subset");
            p->const_offset = 0;
            *next_type = t->members[idx];
            return true;
        }
        p->const_offset += member_offset(current_type, idx);
        *next_type = t->members[idx];
        return true;
    }
    if (t->kind == Type::Array || t->kind == Type::RuntimeArray) {
        uint32_t stride = array_stride(current_type);
        if (stride == 0) {
            // Workgroup/private arrays carry no ArrayStride in SPIR-V (the
            // layout is implementation-defined); use the natural, 16-byte
            // capped alignment of the element.
            if (p->space != Ptr::Workgroup)
                return fail("array type is missing an ArrayStride decoration");
            const uint32_t elem_size = type_size_bytes(t->elem);
            if (elem_size == 0) return fail("unsized workgroup array element");
            const uint32_t align =
                std::min<uint32_t>(16, std::max<uint32_t>(4, elem_size));
            stride = (elem_size + align - 1) / align * align;
        }
        uint32_t idx = 0;
        if (const_u32(index_id, &idx)) {
            p->const_offset += static_cast<int64_t>(idx) * stride;
            *next_type = t->elem;
            return true;
        }
        Val index;
        if (!resolve(index_id, &index)) return false;
        if (index.count != 1)
            return fail("array index must be a scalar integer");
        if (stride > ((1u << 17) - 1))
            return fail("array stride too large for the AISA subset: " +
                        std::to_string(stride));
        p->dyn.emplace_back(index.reg[0], stride);
        p->uniform = p->uniform && index.uniform;
        *next_type = t->elem;
        return true;
    }
    if (t->kind == Type::Vector) {
        uint32_t idx = 0;
        if (!const_u32(index_id, &idx))
            return fail("dynamic vector component indexing is not supported");
        if (idx >= t->components)
            return fail("vector component index out of range");
        if (p->space == Ptr::Function || p->space == Ptr::Private) {
            p->function_base += static_cast<int>(idx);
            p->component += static_cast<int>(idx);
        } else if (p->space == Ptr::InputBuiltin) {
            p->component += static_cast<int>(idx);
        } else {
            // 8/16-bit vector components are packed in storage; 32-bit
            // vectors and register-backed spaces use four bytes.
            const uint32_t bytes =
                (p->space == Ptr::Storage || p->space == Ptr::PushConstant)
                    ? component_bytes(t)
                    : 4u;
            p->const_offset += bytes * static_cast<int64_t>(idx);
        }
        *next_type = t->elem;
        return true;
    }
    if (t->kind == Type::Bool || t->kind == Type::Int || t->kind == Type::Float)
        return fail("cannot index into a scalar type");
    return fail("access chain into an unsupported type");
}

bool Compiler::access_chain(const Insn& ins, Ptr* out) {
    if (ins.args.size() < 4) return fail("malformed OpAccessChain");
    const uint32_t result_type = ins.args[0];
    const uint32_t base_id = ins.args[2];
    const Type* rt = type_of(result_type);
    if (!rt || rt->kind != Type::Pointer)
        return fail("OpAccessChain result is not a pointer");
    auto vit = m_.variables.find(base_id);
    if (vit == m_.variables.end())
        return fail("OpAccessChain base is not a module variable");
    const VarInfo& var = vit->second;
    const Type* var_type = type_of(var.type);
    if (!var_type || var_type->kind != Type::Pointer)
        return fail("variable has a non-pointer type");

    Ptr p;
    p.var_id = base_id;
    p.uniform = true;
    p.pointee = var_type->elem;
    switch (var.storage) {
        case StorageStorageBuffer:
        case StorageUniform:
            p.space = Ptr::Storage;
            break;
        case StoragePushConstant:
            p.space = Ptr::PushConstant;
            break;
        case StorageWorkgroup: {
            p.space = Ptr::Workgroup;
            auto sit = smem_offsets_.find(base_id);
            if (sit == smem_offsets_.end())
                return fail("workgroup variable was not allocated");
            p.const_offset = sit->second;
            break;
        }
        case StorageInput: {
            auto dit = m_.decorations.find(base_id);
            const bool has_dec = dit != m_.decorations.end();
            if (has_dec && dit->second.builtin != 0xFFFFFFFF) {
                p.space = Ptr::InputBuiltin;
                p.builtin = dit->second.builtin;
                break;
            }
            if (!graphics_ || !has_dec ||
                dit->second.location == 0xFFFFFFFF)
                return fail("only builtin compute inputs are supported");
            p.space = stage_ == 0 ? Ptr::VertexInput : Ptr::FragmentInput;
            p.const_offset = stage_ == 0
                                 ? 16 * static_cast<int64_t>(
                                           dit->second.location)
                                 : 16 + 16 * static_cast<int64_t>(
                                              dit->second.location);
            p.uniform = false;
            break;
        }
        case StorageOutput: {
            if (!graphics_)
                return fail("output variables are not supported in compute "
                            "shaders");
            auto dit = m_.decorations.find(base_id);
            if (var_type->elem != 0) {
                const Type* pointee = type_of(var_type->elem);
                if (pointee && pointee->kind == Type::Struct) {
                    p.space = Ptr::VertexOutput;
                    p.const_offset = 0;
                    break;
                }
            }
            if (dit == m_.decorations.end() ||
                dit->second.location == 0xFFFFFFFF)
                return fail("graphics output is missing a Location "
                            "decoration");
            if (stage_ == 0) {
                p.space = Ptr::VertexOutput;
                p.const_offset = 16 + 16 * static_cast<int64_t>(
                                              dit->second.location);
            } else {
                p.space = Ptr::FragmentOutput;
                p.const_offset = 0;
            }
            break;
        }
        default:
            return fail("unsupported variable storage class " +
                        std::to_string(var.storage));
    }

    uint32_t current = var_type->elem;
    for (size_t i = 3; i < ins.args.size(); ++i) {
        uint32_t next = 0;
        if (!apply_index(&p, current, ins.args[i], &next)) return false;
        current = next;
    }
    p.pointee = current;
    *out = p;
    return true;
}

// ---------------------------------------------------------------------------
// Load / store
// ---------------------------------------------------------------------------

bool Compiler::compute_offset(const Ptr& p, int* offset_reg) {
    *offset_reg = -1;
    if (p.dyn.empty()) return true;
    const int r = IMM_TMP;  // R28, clobbered by the immediately following access
    bool first = true;
    for (const auto& term : p.dyn) {
        aisa::Instr im = aisa::make_alu_imm(
            aisa::alu::IMAD, r, term.first, static_cast<int32_t>(term.second));
        im.rc = first ? 0 : static_cast<uint8_t>(r);
        b_.emit(im);
        first = false;
    }
    if (p.const_offset != 0) {
        if (p.const_offset > ((1 << 17) - 1) || p.const_offset < -(1 << 17))
            return fail("constant access offset out of range");
        b_.emit(aisa::make_alu_imm(aisa::alu::IADD, r, r,
                                    static_cast<int32_t>(p.const_offset)));
    }
    *offset_reg = r;
    return true;
}

// Materialises the staging-record address for graphics stages:
//   ADDR_PAIR = base_offset + invocation * stride
// `graphics_index_reg_` (R29) holds the 1-D global invocation id, emitted once
// in the entry prologue.
bool Compiler::graphics_address(const Ptr& p, uint32_t base_offset,
                                uint32_t stride, const char* what) {
    if (!p.dyn.empty())
        return fail(std::string(what) +
                    " does not support dynamic indexing in the Aurora graphics "
                    "subset");
    b_.emit(aisa::make_ldc(ADDR_PAIR, static_cast<int32_t>(base_offset)));
    b_.emit(aisa::make_ldc(ADDR_PAIR + 1,
                           static_cast<int32_t>(base_offset + 4)));
    emit_const_into(CONST_SCRATCH, stride);
    b_.emit(aisa::make_imad_wide(ADDR_PAIR, graphics_index_reg_, CONST_SCRATCH,
                                 ADDR_PAIR));
    return true;
}

bool Compiler::load_ptr(const Ptr& p, uint32_t result_type_id, Val* out,
                        const Insn& ins) {
    const Type* result_type = type_of(result_type_id);
    if (!result_type) return fail("load result type unknown");
    if (p.space == Ptr::InputBuiltin)
        return lower_builtin(p, result_type_id, out);
    const uint32_t n = value_components(result_type);
    if (n == 0 || n > 4)
        return fail("aggregate loads are not supported by the AISA subset");

    const Type* elem = scalar_elem(result_type);
    const uint32_t ebytes = component_bytes(result_type);
    const bool narrow = elem && elem->kind != Type::Bool &&
                        (elem->width == 8 || elem->width == 16);

    if (p.space == Ptr::VertexInput || p.space == Ptr::FragmentInput) {
        if (narrow)
            return fail("8/16-bit graphics stage inputs/outputs are not "
                        "supported (storageInputOutput16 is false)");
        Val v;
        if (!alloc_val(result_type, result_type_id, false, &v)) return false;
        if (!graphics_address(p, abi::GRAPHICS_IN_BASE, graphics_in_stride_,
                              "graphics input"))
            return false;
        const int64_t off = p.const_offset;
        const uint32_t bytes = value_bytes(result_type);
        if (bytes == 4) {
            b_.emit(aisa::make_ldg(v.reg[0], ADDR_PAIR,
                                   static_cast<int32_t>(off), aisa::TYP_U32));
        } else if (bytes == 8) {
            b_.emit(aisa::make_ldg(v.reg[0], ADDR_PAIR,
                                   static_cast<int32_t>(off), aisa::TYP_U64));
        } else if (bytes == 16) {
            b_.emit(aisa::make_ldg(v.reg[0], ADDR_PAIR,
                                   static_cast<int32_t>(off), aisa::TYP_128));
        } else {
            for (uint32_t c = 0; c < n; ++c)
                b_.emit(aisa::make_ldg(v.reg[c], ADDR_PAIR,
                                       static_cast<int32_t>(off + 4 * c),
                                       aisa::TYP_U32));
        }
        *out = v;
        return true;
    }

    const Type* pointee = type_of(p.pointee);
    if (!pointee || value_components(pointee) == 0)
        return fail("load of aggregate memory is not supported (load scalars "
                    "or vectors)");

    if (p.space == Ptr::Function || p.space == Ptr::Private) {
        auto uit = var_uniform_.find(p.var_id);
        const bool uniform = p.uniform && (uit == var_uniform_.end() || uit->second);
        Val v;
        if (!alloc_val(result_type, result_type_id, uniform, &v)) return false;
        for (uint32_t c = 0; c < n; ++c)
            b_.emit(aisa::make_mov(v.reg[c], p.function_base + static_cast<int>(c)));
        *out = v;
        return true;
    }

    if (p.space == Ptr::PushConstant) {
        if (narrow)
            return fail("8/16-bit push constants are not supported "
                        "(storagePushConstant8/16 are false)");
        if (!p.dyn.empty())
            return fail("dynamic indexing into push constants is not supported");
        const int64_t base = abi::PUSH_CONSTANT + p.const_offset;
        if (base < 0 || base + 4 * n > abi::CONST_BANK_BYTES)
            return fail("push constant access out of range");
        Val v;
        if (!alloc_val(result_type, result_type_id, true, &v)) return false;
        for (uint32_t c = 0; c < n; ++c)
            b_.emit(aisa::make_ldc(v.reg[c], static_cast<int32_t>(base + 4 * c)));
        *out = v;
        return true;
    }

    const uint32_t bytes = value_bytes(result_type);
    Val v;
    if (!alloc_val(result_type, result_type_id, false, &v)) return false;
    v.uniform = p.space != Ptr::Storage && p.uniform;

    int offset_reg = -1;
    if (!compute_offset(p, &offset_reg)) return false;

    if (p.space == Ptr::Workgroup) {
        if (narrow)
            return fail("8/16-bit workgroup memory is not supported; use a "
                        "storage buffer or expand to 32-bit values");
        const int64_t base = offset_reg >= 0 ? 0 : p.const_offset;
        if (bytes == 8 || bytes == 16) {
            const uint8_t typ = bytes == 8 ? aisa::TYP_U64 : aisa::TYP_128;
            b_.emit(offset_reg >= 0
                        ? aisa::make_lds(v.reg[0], offset_reg,
                                         static_cast<int32_t>(base), typ)
                        : aisa::make_lds(v.reg[0], 0,
                                         static_cast<int32_t>(base), typ));
        } else {
            for (uint32_t c = 0; c < n; ++c)
                b_.emit(offset_reg >= 0
                            ? aisa::make_lds(v.reg[c], offset_reg,
                                             static_cast<int32_t>(base + 4 * c),
                                             aisa::TYP_U32)
                            : aisa::make_lds(v.reg[c], 0,
                                             static_cast<int32_t>(base + 4 * c),
                                             aisa::TYP_U32));
        }
        *out = v;
        return true;
    }

    // Storage buffer / uniform block.
    auto sit = slots_.find(p.var_id);
    if (sit == slots_.end())
        return fail("storage buffer variable is missing DescriptorSet/Binding "
                    "decorations");
    const uint32_t slot = sit->second.const_bank_offset;
    b_.emit(aisa::make_ldc(ADDR_PAIR, static_cast<int32_t>(slot)));
    b_.emit(aisa::make_ldc(ADDR_PAIR + 1, static_cast<int32_t>(slot + 4)));
    if (offset_reg >= 0) {
        if (opts_.narrow_addresses) {
            // RTL backend: the simulator maps every allocation below 2^32, so
            // a 32-bit add into the address low word cannot carry.  The RTL
            // AISA subset has no IMAD.WIDE.
            b_.emit(aisa::make_alu(aisa::alu::IADD, ADDR_PAIR, offset_reg,
                                   ADDR_PAIR));
        } else {
            emit_const_into(CONST_SCRATCH, 1);
            b_.emit(aisa::make_imad_wide(ADDR_PAIR, offset_reg, CONST_SCRATCH,
                                         ADDR_PAIR));
        }
    }
    const int64_t off = offset_reg >= 0 ? 0 : p.const_offset;
    if (off > ((1 << 17) - 1) || off < -(1 << 17))
        return fail("storage buffer access offset out of range");
    if (narrow) {
        uint8_t typ = aisa::TYP_U16;
        if (elem->kind == Type::Float) {
            typ = aisa::TYP_U16;  // raw fp16 bits, zero-extended
        } else if (elem->width == 8) {
            typ = elem->is_signed ? aisa::TYP_S8 : aisa::TYP_U8;
        } else {
            typ = elem->is_signed ? aisa::TYP_S16 : aisa::TYP_U16;
        }
        for (uint32_t c = 0; c < n; ++c) {
            b_.emit(aisa::make_ldg(
                v.reg[c], ADDR_PAIR,
                static_cast<int32_t>(off + static_cast<int64_t>(c) * ebytes),
                typ));
        }
        *out = v;
        return true;
    }
    if (bytes == 4) {
        b_.emit(aisa::make_ldg(v.reg[0], ADDR_PAIR, static_cast<int32_t>(off),
                               aisa::TYP_U32));
    } else if (bytes == 8) {
        b_.emit(aisa::make_ldg(v.reg[0], ADDR_PAIR, static_cast<int32_t>(off),
                               aisa::TYP_U64));
    } else if (bytes == 16) {
        b_.emit(aisa::make_ldg(v.reg[0], ADDR_PAIR, static_cast<int32_t>(off),
                               aisa::TYP_128));
    } else {
        for (uint32_t c = 0; c < n; ++c)
            b_.emit(aisa::make_ldg(
                v.reg[c], ADDR_PAIR, static_cast<int32_t>(off + 4 * c),
                aisa::TYP_U32));
    }
    (void)ins;
    *out = v;
    return true;
}

bool Compiler::store_ptr(const Ptr& p, const Insn& ins, const Val& value) {
    const uint32_t n = static_cast<uint32_t>(value.count);
    if (p.space == Ptr::Function || p.space == Ptr::Private) {
        for (uint32_t c = 0; c < n; ++c)
            b_.emit(aisa::make_mov(p.function_base + static_cast<int>(c),
                                   value.reg[c]));
        auto uit = var_uniform_.find(p.var_id);
        var_uniform_[p.var_id] =
            (uit == var_uniform_.end() || uit->second) && value.uniform;
        return true;
    }
    if (p.space == Ptr::PushConstant || p.space == Ptr::InputBuiltin)
        return fail("store to a read-only storage class");

    if (p.space == Ptr::VertexOutput || p.space == Ptr::FragmentOutput) {
        if (component_bytes(type_of(value.type)) < 4)
            return fail("8/16-bit graphics stage outputs are not supported "
                        "(storageInputOutput16 is false)");
        const uint32_t bytes = value_bytes(type_of(value.type));
        if (!graphics_address(p, abi::GRAPHICS_OUT_BASE, graphics_out_stride_,
                              "graphics output"))
            return false;
        const int64_t off = p.const_offset;
        if (bytes == 4) {
            b_.emit(aisa::make_stg(ADDR_PAIR, value.reg[0],
                                   static_cast<int32_t>(off), aisa::TYP_U32));
        } else if (bytes == 8) {
            b_.emit(aisa::make_stg(ADDR_PAIR, value.reg[0],
                                   static_cast<int32_t>(off), aisa::TYP_U64));
        } else if (bytes == 16) {
            b_.emit(aisa::make_stg(ADDR_PAIR, value.reg[0],
                                   static_cast<int32_t>(off), aisa::TYP_128));
        } else {
            for (uint32_t c = 0; c < n; ++c)
                b_.emit(aisa::make_stg(ADDR_PAIR, value.reg[c],
                                       static_cast<int32_t>(off + 4 * c),
                                       aisa::TYP_U32));
        }
        return true;
    }

    const Type* value_type = type_of(value.type);
    const Type* elem = scalar_elem(value_type);
    const uint32_t ebytes = component_bytes(value_type);
    const bool narrow = elem && elem->kind != Type::Bool &&
                        (elem->width == 8 || elem->width == 16);
    if (p.space == Ptr::PushConstant && narrow)
        return fail("8/16-bit push constants are not supported "
                    "(storagePushConstant8/16 are false)");
    const uint32_t bytes = value_bytes(value_type);
    int offset_reg = -1;
    if (!compute_offset(p, &offset_reg)) return false;
    const int64_t off = offset_reg >= 0 ? 0 : p.const_offset;
    if (off > ((1 << 17) - 1) || off < -(1 << 17))
        return fail("access offset out of range");

    if (p.space == Ptr::Workgroup) {
        if (narrow)
            return fail("8/16-bit workgroup memory is not supported; use a "
                        "storage buffer or expand to 32-bit values");
        if (bytes == 8 || bytes == 16) {
            const uint8_t typ = bytes == 8 ? aisa::TYP_U64 : aisa::TYP_128;
            b_.emit(offset_reg >= 0
                        ? aisa::make_sts(offset_reg, value.reg[0],
                                         static_cast<int32_t>(off), typ)
                        : aisa::make_sts(0, value.reg[0],
                                         static_cast<int32_t>(off), typ));
        } else {
            for (uint32_t c = 0; c < n; ++c)
                b_.emit(offset_reg >= 0
                            ? aisa::make_sts(offset_reg, value.reg[c],
                                             static_cast<int32_t>(off + 4 * c),
                                             aisa::TYP_U32)
                            : aisa::make_sts(0, value.reg[c],
                                             static_cast<int32_t>(off + 4 * c),
                                             aisa::TYP_U32));
        }
        return true;
    }

    auto sit = slots_.find(p.var_id);
    if (sit == slots_.end())
        return fail("storage buffer variable is missing DescriptorSet/Binding "
                    "decorations");
    const uint32_t slot = sit->second.const_bank_offset;
    b_.emit(aisa::make_ldc(ADDR_PAIR, static_cast<int32_t>(slot)));
    b_.emit(aisa::make_ldc(ADDR_PAIR + 1, static_cast<int32_t>(slot + 4)));
    if (offset_reg >= 0) {
        if (opts_.narrow_addresses) {
            // RTL backend: the simulator maps every allocation below 2^32, so
            // a 32-bit add into the address low word cannot carry.  The RTL
            // AISA subset has no IMAD.WIDE.
            b_.emit(aisa::make_alu(aisa::alu::IADD, ADDR_PAIR, offset_reg,
                                   ADDR_PAIR));
        } else {
            emit_const_into(CONST_SCRATCH, 1);
            b_.emit(aisa::make_imad_wide(ADDR_PAIR, offset_reg, CONST_SCRATCH,
                                         ADDR_PAIR));
        }
    }
    if (narrow) {
        uint8_t typ = aisa::TYP_U16;
        if (elem->kind == Type::Float) {
            typ = aisa::TYP_U16;
        } else if (elem->width == 8) {
            typ = elem->is_signed ? aisa::TYP_S8 : aisa::TYP_U8;
        } else {
            typ = elem->is_signed ? aisa::TYP_S16 : aisa::TYP_U16;
        }
        for (uint32_t c = 0; c < n; ++c) {
            b_.emit(aisa::make_stg(
                ADDR_PAIR, value.reg[c],
                static_cast<int32_t>(off + static_cast<int64_t>(c) * ebytes),
                typ));
        }
        return true;
    }
    if (bytes == 4) {
        b_.emit(aisa::make_stg(ADDR_PAIR, value.reg[0],
                               static_cast<int32_t>(off), aisa::TYP_U32));
    } else if (bytes == 8) {
        b_.emit(aisa::make_stg(ADDR_PAIR, value.reg[0],
                               static_cast<int32_t>(off), aisa::TYP_U64));
    } else if (bytes == 16) {
        b_.emit(aisa::make_stg(ADDR_PAIR, value.reg[0],
                               static_cast<int32_t>(off), aisa::TYP_128));
    } else {
        for (uint32_t c = 0; c < n; ++c)
            b_.emit(aisa::make_stg(ADDR_PAIR, value.reg[c],
                                   static_cast<int32_t>(off + 4 * c),
                                   aisa::TYP_U32));
    }
    (void)ins;
    return true;
}

// ---------------------------------------------------------------------------
// Arithmetic / comparisons / selects
// ---------------------------------------------------------------------------

bool Compiler::lower_alu(const Insn& ins, uint8_t op, bool is_float) {
    if (ins.args.size() < 4) return fail("malformed arithmetic instruction");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const Type* t = type_of(result_type);
    if (!t) return fail("arithmetic result type unknown");
    const uint32_t n = value_components(t);
    if (n == 0) return fail("arithmetic result is not a scalar/vector");
    Val a, bb;
    if (!resolve(ins.args[2], &a)) return false;
    if (!resolve(ins.args[3], &bb)) return false;
    if (a.count != static_cast<int>(n) || bb.count != static_cast<int>(n))
        return fail("arithmetic operand width mismatch");
    Val v;
    if (!alloc_val(t, result_type, a.uniform && bb.uniform, &v)) return false;
    const Type* elem = scalar_elem(t);
    const bool half = is_float && elem && elem->width == 16;
    for (uint32_t c = 0; c < n; ++c) {
        if (half) {
            if (op == aisa::fp::FADD) {
                b_.emit(aisa::make_fp(aisa::fp::FADD_F16, v.reg[c], a.reg[c],
                                      bb.reg[c]));
            } else if (op == aisa::fp::FMUL) {
                b_.emit(aisa::make_fp(aisa::fp::FMUL_F16, v.reg[c], a.reg[c],
                                      bb.reg[c]));
            } else if (op == aisa::fp::FSUB) {
                // No FSUB.F16: flip the sign bit of B and add.
                emit_const_into(IMM_TMP, 0x8000);
                b_.emit(aisa::make_alu(aisa::alu::XOR, v.reg[c], bb.reg[c],
                                        IMM_TMP));
                b_.emit(aisa::make_fp(aisa::fp::FADD_F16, v.reg[c], a.reg[c],
                                      v.reg[c]));
            } else if (op == aisa::fp::FDIV) {
                // No FDIV.F16: widen both halves, divide in fp32 and round.
                f16_to_f32(IMM_TMP, a.reg[c]);
                f16_to_f32(IMM_TMP + 1, bb.reg[c]);
                b_.emit(aisa::make_fp(aisa::fp::FDIV, IMM_TMP, IMM_TMP,
                                      IMM_TMP + 1));
                f32_to_f16(v.reg[c], IMM_TMP);
            } else {
                return fail("float16 arithmetic operation is not in the "
                            "AISA-emulated subset (add/sub/mul/div only)");
            }
            continue;
        }
        const aisa::Instr i =
            is_float ? aisa::make_fp(op, v.reg[c], a.reg[c], bb.reg[c])
                     : aisa::make_alu(op, v.reg[c], a.reg[c], bb.reg[c],
                                      t->is_signed ? aisa::TYP_U32
                                                   : aisa::TYP_S32);
        b_.emit(i);
        if (!is_float && !normalize_int(v.reg[c], elem)) return false;
    }
    values_[result_id] = v;
    return true;
}

bool Compiler::lower_compare(const Insn& ins, bool is_float, uint8_t cmp_op,
                             bool unsigned_cmp) {
    if (ins.args.size() < 4) return fail("malformed comparison");
    const uint32_t result_id = ins.args[1];
    const Type* rt = type_of(ins.args[0]);
    if (!rt || rt->kind != Type::Bool)
        return fail("comparison result must be a scalar bool");
    Val a, bb;
    if (!resolve(ins.args[2], &a)) return false;
    if (!resolve(ins.args[3], &bb)) return false;
    if (a.count != 1 || bb.count != 1)
        return fail("vector comparisons are not supported by the AISA subset; "
                    "compare scalars component-wise");
    Val v;
    if (!alloc_val(rt, ins.args[0], a.uniform && bb.uniform, &v)) return false;
    if (is_float) {
        const Type* elem = scalar_elem(type_of(a.type));
        if (elem && elem->width == 16) {
            f16_to_f32(IMM_TMP, a.reg[0]);
            f16_to_f32(IMM_TMP + 1, bb.reg[0]);
            b_.emit(aisa::make_fsetp(cmp_op, P_CMP, IMM_TMP, IMM_TMP + 1));
        } else {
            b_.emit(aisa::make_fsetp(cmp_op, P_CMP, a.reg[0], bb.reg[0]));
        }
    } else {
        // AISA typ[0] is the unsigned flag (docs/01-isa.md): TYP_S32 = 5
        // has bit 0 set, TYP_U32 = 4 does not.
        b_.emit(aisa::make_alu(cmp_op, P_CMP, a.reg[0], bb.reg[0],
                               unsigned_cmp ? aisa::TYP_S32 : aisa::TYP_U32));
    }
    b_.emit(aisa::make_mov_imm(v.reg[0], 0));
    aisa::Instr one = aisa::make_mov_imm(v.reg[0], 1);
    one.pe = true;
    one.pred = P_CMP;
    b_.emit(one);
    values_[result_id] = v;
    return true;
}

bool Compiler::lower_select(const Insn& ins) {
    if (ins.args.size() < 5) return fail("malformed OpSelect");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const uint32_t cond_id = ins.args[2];
    const Type* t = type_of(result_type);
    if (!t) return fail("select result type unknown");
    Val cond;
    if (!resolve(cond_id, &cond)) return false;
    if (cond.count != 1) return fail("select condition must be scalar");
    Val a, bb;
    if (!resolve(ins.args[3], &a)) return false;
    if (!resolve(ins.args[4], &bb)) return false;
    const uint32_t n = value_components(t);
    if (a.count != static_cast<int>(n) || bb.count != static_cast<int>(n))
        return fail("select operand width mismatch");
    uint32_t cv = 0;
    if (const_u32(cond_id, &cv)) {
        const Val& chosen = cv ? a : bb;
        Val v;
        if (!alloc_val(t, result_type, chosen.uniform, &v)) return false;
        for (uint32_t c = 0; c < n; ++c) emit_mov(v.reg[c], chosen, c);
        values_[result_id] = v;
        return true;
    }
    Val v;
    if (!alloc_val(t, result_type, a.uniform && bb.uniform, &v)) return false;
    b_.emit(aisa::make_alu(aisa::alu::SETP_NE, P_SELECT, cond.reg[0], 0));
    for (uint32_t c = 0; c < n; ++c) {
        emit_mov(v.reg[c], bb, static_cast<int>(c));
        emit_mov(v.reg[c], a, static_cast<int>(c), P_SELECT);
    }
    values_[result_id] = v;
    return true;
}

bool Compiler::lower_ext_inst(const Insn& ins) {
    if (ins.args.size() < 5) return fail("malformed OpExtInst");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const uint32_t set_id = ins.args[2];
    std::string set_name;
    bool found = false;
    for (const Insn& i : m_.insns) {
        if (i.op == OpExtInstImport && !i.args.empty() &&
            i.args[0] == set_id) {
            decode_string(i.args, 1, &set_name);
            found = true;
            break;
        }
    }
    if (!found) return fail("unknown extended instruction set");
    if (set_name != "GLSL.std.450")
        return fail("unsupported extended instruction set '" + set_name + "'");
    const uint32_t ext = ins.args[3];
    const Type* t = type_of(result_type);
    const uint32_t n = value_components(t);
    if (n == 0 || n > 4) return fail("extended instruction result unsupported");
    std::vector<uint32_t> ops(ins.args.begin() + 4, ins.args.end());
    if (ops.empty()) return fail("GLSL.std.450 instruction without operands");

    auto unary = [&](uint8_t op) -> bool {
        Val a;
        if (!resolve(ops[0], &a)) return false;
        if (a.count != static_cast<int>(n))
            return fail("extended instruction width mismatch");
        Val v;
        if (!alloc_val(t, result_type, a.uniform, &v)) return false;
        for (uint32_t c = 0; c < n; ++c)
            b_.emit(aisa::make_fp1(op, v.reg[c], a.reg[c]));
        values_[result_id] = v;
        return true;
    };
    auto binary = [&](uint8_t op) -> bool {
        if (ops.size() < 2) return fail("missing operand");
        Val a, bb;
        if (!resolve(ops[0], &a)) return false;
        if (!resolve(ops[1], &bb)) return false;
        if (a.count != static_cast<int>(n) || bb.count != static_cast<int>(n))
            return fail("extended instruction width mismatch");
        Val v;
        if (!alloc_val(t, result_type, a.uniform && bb.uniform, &v))
            return false;
        for (uint32_t c = 0; c < n; ++c)
            b_.emit(aisa::make_fp(op, v.reg[c], a.reg[c], bb.reg[c]));
        values_[result_id] = v;
        return true;
    };
    switch (ext) {
        case 4:
            return unary(aisa::fp::FABS);
        case 31:
            return unary(aisa::fp::FSQRT);
        case 37:
            return binary(aisa::fp::FMAX);
        case 38:
            return binary(aisa::fp::FMIN);
        case 50: {
            if (ops.size() < 3) return fail("Fma needs three operands");
            Val a, bb, c;
            if (!resolve(ops[0], &a) || !resolve(ops[1], &bb) ||
                !resolve(ops[2], &c))
                return false;
            Val v;
            if (!alloc_val(t, result_type,
                           a.uniform && bb.uniform && c.uniform, &v))
                return false;
            for (uint32_t k = 0; k < n; ++k) {
                aisa::Instr i = aisa::make_fp(aisa::fp::FFMA, v.reg[k],
                                              a.reg[k], bb.reg[k]);
                i.rc = static_cast<uint8_t>(c.reg[k]);
                b_.emit(i);
            }
            values_[result_id] = v;
            return true;
        }
        case 43: {
            if (ops.size() < 3) return fail("FClamp needs three operands");
            Val a, lo, hi;
            if (!resolve(ops[0], &a) || !resolve(ops[1], &lo) ||
                !resolve(ops[2], &hi))
                return false;
            Val v;
            if (!alloc_val(t, result_type, false, &v)) return false;
            for (uint32_t c = 0; c < n; ++c) {
                b_.emit(aisa::make_fp(aisa::fp::FMAX, v.reg[c], a.reg[c],
                                      lo.reg[c]));
                b_.emit(aisa::make_fp(aisa::fp::FMIN, v.reg[c], v.reg[c],
                                      hi.reg[c]));
            }
            values_[result_id] = v;
            return true;
        }
        default:
            return fail("unsupported GLSL.std.450 instruction " +
                        std::to_string(ext) +
                        " (AISA subset: FAbs, Fsqrt, FMax, FMin, Fma, FClamp)");
    }
}

bool Compiler::lower_convert(const Insn& ins, uint8_t fpop) {
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const Type* t = type_of(result_type);
    const uint32_t n = value_components(t);
    if (n == 0 || n > 4) return fail("conversion result type unsupported");
    Val a;
    if (!resolve(ins.args[2], &a)) return false;
    if (a.count != static_cast<int>(n))
        return fail("conversion width mismatch");
    Val v;
    if (!alloc_val(t, result_type, a.uniform, &v)) return false;
    for (uint32_t c = 0; c < n; ++c)
        b_.emit(aisa::make_fp1(fpop, v.reg[c], a.reg[c]));
    values_[result_id] = v;
    return true;
}

bool Compiler::normalize_int(int reg, const Type* scalar) {
    if (!scalar || scalar->kind != Type::Int || scalar->width >= 32) return true;
    const uint32_t bits = scalar->width == 8 ? 8u : 16u;
    const uint32_t shift = 32u - bits;
    emit_const_into(IMM_TMP, shift);
    b_.emit(aisa::make_alu(aisa::alu::SHL, reg, reg, IMM_TMP));
    if (scalar->is_signed) {
        b_.emit(aisa::make_alu(aisa::alu::SAR, reg, reg, IMM_TMP));
    } else {
        emit_const_into(IMM_TMP, bits == 8 ? 0xFFu : 0xFFFFu);
        b_.emit(aisa::make_alu(aisa::alu::AND, reg, reg, IMM_TMP));
    }
    return true;
}

bool Compiler::f16_to_f32(int dst, int src) {
    b_.emit(aisa::make_fp1(aisa::fp::F2F_F32, dst, src));
    return true;
}

bool Compiler::f32_to_f16(int dst, int src) {
    b_.emit(aisa::make_fp1(aisa::fp::F2F_F16, dst, src));
    return true;
}

bool Compiler::lower_fconvert(const Insn& ins) {
    if (ins.args.size() < 3) return fail("malformed OpFConvert");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const Type* rt = type_of(result_type);
    Val a;
    if (!resolve(ins.args[2], &a)) return false;
    const Type* st = type_of(a.type);
    const Type* re = scalar_elem(rt);
    const Type* se = scalar_elem(st);
    if (!re || !se || re->kind != Type::Float || se->kind != Type::Float)
        return fail("OpFConvert operands must be floating point");
    const uint32_t n = value_components(rt);
    if (n == 0 || a.count != static_cast<int>(n))
        return fail("OpFConvert width mismatch");
    Val v;
    if (!alloc_val(rt, result_type, a.uniform, &v)) return false;
    for (uint32_t c = 0; c < n; ++c) {
        if (se->width == 16 && re->width == 32) {
            f16_to_f32(v.reg[c], a.reg[c]);
        } else if (se->width == 32 && re->width == 16) {
            f32_to_f16(v.reg[c], a.reg[c]);
        } else if (se->width == re->width) {
            emit_mov(v.reg[c], a, static_cast<int>(c));
        } else {
            return fail("OpFConvert supports only 16<->32-bit float "
                        "conversions");
        }
    }
    values_[result_id] = v;
    return true;
}

bool Compiler::lower_int_convert(const Insn& ins) {
    if (ins.args.size() < 3) return fail("malformed integer conversion");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const Type* rt = type_of(result_type);
    Val a;
    if (!resolve(ins.args[2], &a)) return false;
    const Type* re = scalar_elem(rt);
    if (!rt || !re || re->kind != Type::Int)
        return fail("integer conversion result must be an integer");
    const uint32_t n = value_components(rt);
    if (n == 0 || a.count != static_cast<int>(n))
        return fail("integer conversion width mismatch");
    Val v;
    if (!alloc_val(rt, result_type, a.uniform, &v)) return false;
    for (uint32_t c = 0; c < n; ++c) {
        emit_mov(v.reg[c], a, static_cast<int>(c));
        if (!normalize_int(v.reg[c], re)) return false;
    }
    values_[result_id] = v;
    return true;
}

bool Compiler::lower_dot(const Insn& ins, bool signed_a, bool signed_b,
                         bool acc, bool saturating) {
    if (ins.args.size() < 4) return fail("malformed integer dot product");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const Type* rt = type_of(result_type);
    if (!rt || rt->kind != Type::Int || rt->width != 32)
        return fail("OpSDot/OpUDot results must be a 32-bit integer");
    Val a, b;
    if (!resolve(ins.args[2], &a)) return false;
    if (!resolve(ins.args[3], &b)) return false;
    Val c;
    if (acc) {
        if (ins.args.size() < 5 || !resolve(ins.args[4], &c))
            return fail("OpSDotAccSat/OpUDotAccSat are missing the "
                        "accumulator operand");
        if (c.count != 1)
            return fail("the dot-product accumulator must be a scalar");
    }
    Val v;
    if (!alloc_val(rt, result_type, a.uniform && b.uniform, &v)) return false;

    const bool packed = a.count == 1 && b.count == 1;
    if (!packed) {
        if (a.count != b.count || a.count < 2 || a.count > 4)
            return fail("integer dot product vector widths must match "
                        "(2..4 components)");
        if (saturating && acc) {
            // Dot fits in 32 bits (<= 4 products of 8-bit values); accumulate
            // the products first, then add C with overflow detection below.
            b_.emit(aisa::make_mov_imm(v.reg[0], 0));
        } else if (acc) {
            emit_mov(v.reg[0], c, 0);
        } else {
            b_.emit(aisa::make_mov_imm(v.reg[0], 0));
        }
        for (int cix = 0; cix < a.count; ++cix) {
            aisa::Instr m = aisa::make_alu(aisa::alu::IMAD, v.reg[0],
                                            a.reg[cix], b.reg[cix]);
            m.rc = static_cast<uint8_t>(v.reg[0]);
            b_.emit(m);
        }
    } else {
        // SPV_KHR_integer_dot_product packed form: four 8-bit lanes per
        // 32-bit operand, selected by PackedVectorFormat4x8Bit (0).
        uint32_t fmt = 0;
        if (acc) {
            if (ins.args.size() >= 6) fmt = ins.args[5];
        } else if (ins.args.size() >= 5) {
            fmt = ins.args[4];
        }
        if (fmt != 0)
            return fail("only PackedVectorFormat4x8Bit integer dot products "
                        "are supported");
        if (saturating && acc) {
            b_.emit(aisa::make_mov_imm(v.reg[0], 0));
        } else if (acc) {
            emit_mov(v.reg[0], c, 0);
        } else {
            b_.emit(aisa::make_mov_imm(v.reg[0], 0));
        }
        for (int k = 0; k < 4; ++k) {
            if (signed_a) {
                emit_const_into(IMM_TMP, static_cast<uint32_t>(24 - 8 * k));
                b_.emit(aisa::make_alu(aisa::alu::SHL, IMM_TMP, a.reg[0],
                                        IMM_TMP));
                emit_const_into(IMM_TMP + 1, 24);
                b_.emit(aisa::make_alu(aisa::alu::SAR, IMM_TMP, IMM_TMP,
                                        IMM_TMP + 1));
            } else {
                emit_const_into(IMM_TMP, static_cast<uint32_t>(8 * k));
                b_.emit(aisa::make_alu(aisa::alu::SHR, IMM_TMP, a.reg[0],
                                        IMM_TMP));
                emit_const_into(IMM_TMP + 1, 0xFFu);
                b_.emit(aisa::make_alu(aisa::alu::AND, IMM_TMP, IMM_TMP,
                                        IMM_TMP + 1));
            }
            if (signed_b) {
                emit_const_into(IMM_TMP + 1, static_cast<uint32_t>(24 - 8 * k));
                b_.emit(aisa::make_alu(aisa::alu::SHL, IMM_TMP + 1, b.reg[0],
                                        IMM_TMP + 1));
                emit_const_into(ADDR_PAIR, 24);
                b_.emit(aisa::make_alu(aisa::alu::SAR, IMM_TMP + 1, IMM_TMP + 1,
                                        ADDR_PAIR));
            } else {
                emit_const_into(IMM_TMP + 1, static_cast<uint32_t>(8 * k));
                b_.emit(aisa::make_alu(aisa::alu::SHR, IMM_TMP + 1, b.reg[0],
                                        IMM_TMP + 1));
                emit_const_into(ADDR_PAIR, 0xFFu);
                b_.emit(aisa::make_alu(aisa::alu::AND, IMM_TMP + 1, IMM_TMP + 1,
                                        ADDR_PAIR));
            }
            aisa::Instr m = aisa::make_alu(aisa::alu::IMAD, v.reg[0], IMM_TMP,
                                            IMM_TMP + 1);
            m.rc = static_cast<uint8_t>(v.reg[0]);
            b_.emit(m);
        }
    }
    if (saturating && acc) {
        // Saturating accumulator: dot fits in 32 bits, so save it, add C and
        // clamp on 32-bit overflow (signed or unsigned, per the result type).
        b_.emit(aisa::make_mov(ADDR_PAIR, v.reg[0]));  // dot
        b_.emit(aisa::make_alu(aisa::alu::IADD, v.reg[0], v.reg[0], c.reg[0]));
        if (rt->is_signed) {
            // ovf = ((dot ^ res) & (c ^ res)) < 0
            b_.emit(aisa::make_alu(aisa::alu::XOR, ADDR_PAIR, v.reg[0],
                                    ADDR_PAIR));
            b_.emit(aisa::make_alu(aisa::alu::XOR, ADDR_PAIR + 1, v.reg[0],
                                    c.reg[0]));
            b_.emit(aisa::make_alu(aisa::alu::AND, ADDR_PAIR, ADDR_PAIR,
                                    ADDR_PAIR + 1));
            b_.emit(aisa::make_alu(aisa::alu::SETP_LT, P_CMP, ADDR_PAIR, 0,
                                    aisa::TYP_U32));
            // emit_const_into must not target IMM_TMP itself (it uses R28 as
            // its own synthesis temporary), so materialise into the address
            // pair, which is free at this point.
            emit_const_into(ADDR_PAIR, 0x7FFFFFFFu);
            emit_const_into(ADDR_PAIR + 1, 0x80000000u);
            // sat = (C < 0) ? INT_MIN : INT_MAX
            b_.emit(aisa::make_alu(aisa::alu::SETP_LT, P_SELECT, c.reg[0], 0,
                                    aisa::TYP_U32));
            aisa::Instr mov = aisa::make_mov(ADDR_PAIR, ADDR_PAIR + 1);
            mov.pe = true;
            mov.pred = P_SELECT;
            b_.emit(mov);
            aisa::Instr clamp = aisa::make_mov(v.reg[0], ADDR_PAIR);
            clamp.pe = true;
            clamp.pred = P_CMP;
            b_.emit(clamp);
        } else {
            // Unsigned: overflow iff res < dot (C >= 0, dot >= 0).
            b_.emit(aisa::make_alu(aisa::alu::SETP_LT, P_CMP, v.reg[0],
                                    ADDR_PAIR, aisa::TYP_S32));
            emit_const_into(ADDR_PAIR, 0xFFFFFFFFu);
            aisa::Instr clamp = aisa::make_mov(v.reg[0], ADDR_PAIR);
            clamp.pe = true;
            clamp.pred = P_CMP;
            b_.emit(clamp);
        }
    }
    values_[result_id] = v;
    return true;
}

// ---------------------------------------------------------------------------
// Load / store / access chain / composite dispatch
// ---------------------------------------------------------------------------

bool Compiler::lower_load(const Insn& ins) {
    if (ins.args.size() < 3) return fail("malformed OpLoad");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const uint32_t ptr_id = ins.args[2];
    if (coop_type(result_type)) {
        auto pv = pointer_values_.find(ptr_id);
        if (pv == pointer_values_.end() || pv->second.space != Ptr::Cooperative)
            return fail("OpLoad of a cooperative matrix must read a "
                        "cooperative matrix variable");
        const int dst = alloc_coop_tile("OpLoad of a cooperative matrix");
        if (dst < 0) return false;
        if (!lower_coop_copy(dst, pv->second.coop_tile, result_type))
            return false;
        coop_values_[result_id] = dst;
        coop_value_types_[result_id] = result_type;
        return true;
    }
    auto pv = pointer_values_.find(ptr_id);
    if (pv == pointer_values_.end())
        return fail("OpLoad operand is not a tracked pointer (only module "
                    "variables and OpAccessChain results are supported)");
    Val v;
    if (!load_ptr(pv->second, result_type, &v, ins)) return false;
    values_[result_id] = v;
    return true;
}

bool Compiler::lower_store(const Insn& ins) {
    if (ins.args.size() < 2) return fail("malformed OpStore");
    const uint32_t ptr_id = ins.args[0];
    auto pv = pointer_values_.find(ptr_id);
    if (pv != pointer_values_.end() && pv->second.space == Ptr::Cooperative) {
        const Type* t = coop_type(pv->second.pointee);
        if (!t) return fail("cooperative matrix variable has a bad pointee");
        const uint32_t value_id = ins.args[1];
        int src_tile = 0;
        if (coop_value_tile(value_id, &src_tile))
            return lower_coop_copy(pv->second.coop_tile, src_tile,
                                   pv->second.pointee);
        auto cit = m_.constants.find(value_id);
        if (cit != m_.constants.end() && coop_type(cit->second.type) &&
            !cit->second.words.empty())
            return lower_coop_fill(pv->second.coop_tile, pv->second.pointee,
                                   cit->second.words[0]);
        return fail("OpStore of a cooperative matrix must store a cooperative "
                    "matrix value or constant");
    }
    if (pv == pointer_values_.end())
        return fail("OpStore pointer is not a tracked pointer");
    Val value;
    if (!resolve(ins.args[1], &value)) return false;
    return store_ptr(pv->second, ins, value);
}

bool Compiler::lower_access_chain(const Insn& ins) {
    if (ins.args.size() < 3) return fail("malformed OpAccessChain");
    Ptr p;
    if (!access_chain(ins, &p)) return false;
    pointer_values_[ins.args[1]] = p;
    return true;
}

bool Compiler::lower_composite(const Insn& ins) {
    switch (ins.op) {
        case OpCompositeConstruct: {
            const uint32_t result_type = ins.args[0];
            const uint32_t result_id = ins.args[1];
            if (coop_type(result_type)) {
                // Cooperative matrix construct with one scalar constituent:
                // every element of the matrix is the scalar splat.
                if (ins.args.size() != 3)
                    return fail("cooperative matrix OpCompositeConstruct "
                                "requires exactly one scalar constituent");
                Val scalar;
                if (!resolve(ins.args[2], &scalar) || scalar.count != 1)
                    return fail("cooperative matrix OpCompositeConstruct "
                                "constituent must be a scalar");
                if (!scalar.uniform)
                    return fail("cooperative matrix OpCompositeConstruct "
                                "constituent must be dynamically uniform");
                const int tile =
                    alloc_coop_tile("cooperative matrix OpCompositeConstruct");
                if (tile < 0) return false;
                if (!lower_coop_fill_reg(tile, result_type, scalar.reg[0]))
                    return false;
                coop_values_[result_id] = tile;
                coop_value_types_[result_id] = result_type;
                return true;
            }
            const Type* t = type_of(result_type);
            const uint32_t n = value_components(t);
            if (n == 0 || n > 4)
                return fail("composite construct result unsupported");
            Val v;
            if (!alloc_val(t, result_type, true, &v)) return false;
            uint32_t pos = 0;
            bool uniform = true;
            for (size_t i = 2; i < ins.args.size(); ++i) {
                Val part;
                if (!resolve(ins.args[i], &part)) return false;
                for (int c = 0; c < part.count && pos < n; ++c, ++pos)
                    emit_mov(v.reg[pos], part, c);
                uniform = uniform && part.uniform;
            }
            if (pos != n) return fail("composite construct arity mismatch");
            v.uniform = uniform;
            values_[result_id] = v;
            return true;
        }
        case OpCompositeExtract: {
            const uint32_t result_type = ins.args[0];
            const uint32_t result_id = ins.args[1];
            const Type* rt = type_of(result_type);
            Val src;
            if (!resolve(ins.args[2], &src)) return false;
            int component = -1;
            for (size_t i = 3; i < ins.args.size(); ++i) {
                if (ins.args[i] >= static_cast<uint32_t>(src.count))
                    return fail("composite extract index out of range");
                component = static_cast<int>(ins.args[i]);
            }
            if (component < 0) return fail("composite extract without index");
            if (value_components(rt) != 1)
                return fail("composite extract of a sub-vector is not "
                            "supported");
            Val v;
            if (!alloc_val(rt, result_type, src.uniform, &v)) return false;
            emit_mov(v.reg[0], src, component);
            values_[result_id] = v;
            return true;
        }
        case OpVectorShuffle: {
            const uint32_t result_type = ins.args[0];
            const uint32_t result_id = ins.args[1];
            const Type* t = type_of(result_type);
            const uint32_t n = value_components(t);
            Val a, bb;
            if (!resolve(ins.args[2], &a)) return false;
            if (!resolve(ins.args[3], &bb)) return false;
            if (ins.args.size() != 4 + n)
                return fail("vector shuffle selector count mismatch");
            Val v;
            if (!alloc_val(t, result_type, a.uniform && bb.uniform, &v))
                return false;
            for (uint32_t c = 0; c < n; ++c) {
                const uint32_t sel = ins.args[4 + c];
                if (sel == 0xFFFFFFFFu)
                    b_.emit(aisa::make_mov(v.reg[c], 0));
                else if (sel < static_cast<uint32_t>(a.count))
                    emit_mov(v.reg[c], a, static_cast<int>(sel));
                else if (sel - a.count < static_cast<uint32_t>(bb.count))
                    emit_mov(v.reg[c], bb, static_cast<int>(sel - a.count));
                else
                    return fail("vector shuffle selector out of range");
            }
            values_[result_id] = v;
            return true;
        }
        case OpCopyObject: {
            const uint32_t result_type = ins.args[0];
            const uint32_t result_id = ins.args[1];
            Val src;
            if (!resolve(ins.args[2], &src)) return false;
            Val v;
            if (!alloc_val(type_of(result_type), result_type, src.uniform, &v))
                return false;
            for (int c = 0; c < src.count; ++c) emit_mov(v.reg[c], src, c);
            values_[result_id] = v;
            return true;
        }
        default:
            return unsupported("composite instruction", ins);
    }
}

// ---------------------------------------------------------------------------
// Control flow
// ---------------------------------------------------------------------------

bool Compiler::lower_phi_copies(uint32_t target_block, int pred, bool invert) {
    auto pit = phi_insns_.find(target_block);
    if (pit == phi_insns_.end()) return true;
    for (const Insn& phi : pit->second) {
        const uint32_t result_type = phi.args[0];
        const uint32_t result_id = phi.args[1];
        const Type* t = type_of(result_type);
        const uint32_t n = value_components(t);
        auto vit = values_.find(result_id);
        if (vit == values_.end())
            return fail("internal error: phi result not preallocated");
        const Val& dst = vit->second;
        uint32_t incoming_id = 0;
        bool found = false;
        for (size_t i = 2; i + 1 < phi.args.size(); i += 2) {
            if (phi.args[i + 1] == currently_lowered_block_) {
                incoming_id = phi.args[i];
                found = true;
                break;
            }
        }
        if (!found)
            return fail("phi in block %" + std::to_string(target_block) +
                        " has no incoming value from block %" +
                        std::to_string(currently_lowered_block_));
        Val src;
        if (!resolve(incoming_id, &src)) return false;
        if (src.count != static_cast<int>(n))
            return fail("phi operand width mismatch");
        for (uint32_t c = 0; c < n; ++c) {
            aisa::Instr mov = aisa::make_mov(dst.reg[c], src.reg[c]);
            if (pred >= 0) {
                mov.pe = true;
                mov.pred = static_cast<uint8_t>(pred);
                mov.pi = invert;
            }
            b_.emit(mov);
        }
    }
    return true;
}

bool Compiler::lower_branch(const Insn& ins) {
    switch (ins.op) {
        case OpBranch: {
            const uint32_t target = ins.args[0];
            if (!block_labels_.count(target))
                return fail("branch to unknown block");
            if (!lower_phi_copies(target, -1, false)) return false;
            b_.bra(block_labels_.at(target));
            return true;
        }
        case OpBranchConditional: {
            if (ins.args.size() < 3) return fail("malformed OpBranchConditional");
            const uint32_t cond_id = ins.args[0];
            const uint32_t t = ins.args[1];
            const uint32_t f = ins.args[2];
            if (!block_labels_.count(t) || !block_labels_.count(f))
                return fail("branch to unknown block");
            uint32_t cv = 0;
            if (const_u32(cond_id, &cv)) {
                const uint32_t target = cv ? t : f;
                if (!lower_phi_copies(target, -1, false)) return false;
                b_.bra(block_labels_.at(target));
                return true;
            }
            Val cond;
            if (!resolve(cond_id, &cond)) return false;
            if (cond.count != 1)
                return fail("branch condition must be a scalar bool");
            if (!cond.uniform) {
                const std::string msg =
                    "control flow depends on per-thread values "
                    "(GlobalInvocationId/LocalInvocationId); AISA v1 requires "
                    "uniform control flow and the backend faults if a warp "
                    "diverges";
                if (opts_.reject_non_uniform_branches) return fail(msg);
                warn(msg);
            }
            b_.emit(aisa::make_alu(aisa::alu::SETP_NE, P_BRANCH, cond.reg[0],
                                   0));
            if (!lower_phi_copies(t, P_BRANCH, false)) return false;
            if (!lower_phi_copies(f, P_BRANCH, true)) return false;
            b_.bra_pred(P_BRANCH, false, block_labels_.at(t));
            b_.bra(block_labels_.at(f));
            return true;
        }
        case OpSwitch:
            return fail("OpSwitch is not supported by the AISA subset");
        case OpReturn:
            b_.emit(aisa::make_exit());
            emitted_exit_ = true;
            return true;
        case OpReturnValue:
            return fail("compute entry points must not return a value");
        case OpUnreachable:
            b_.emit(aisa::make_alu(aisa::alu::NOP, 0, 0, 0));
            emitted_exit_ = true;
            return true;
        case OpKill:
            return fail("OpKill is not valid in compute shaders");
        default:
            return unsupported("branch instruction", ins);
    }
}

bool Compiler::lower_barrier(const Insn& ins) {
    (void)ins;
    // AISA v1: MEMBAR.GPU orders device memory, BAR.SYNC synchronises the
    // workgroup.  Emitting both is conservative and correct for any Vulkan
    // barrier in the supported subset.
    b_.emit(aisa::make_membar(1));
    b_.emit(aisa::make_bar_sync());
    return true;
}

// ---------------------------------------------------------------------------
// SPV_KHR_cooperative_matrix
// ---------------------------------------------------------------------------
//
// The software lowering keeps each cooperative matrix value in a shared-memory
// tile (one 32-bit slot per element, row-major).  The 32 invocations of the
// subgroup own the tile elements round-robin: invocation `lane` owns elements
// lane, lane+32, ...  OpCooperativeMatrixLoadKHR/StoreKHR move those elements
// between global memory and the tile, and OpCooperativeMatrixMulAddKHR expands
// to scalar multiply-accumulates on the existing AISA ALU.  Because a
// workgroup is exactly one subgroup (local_size_x = 32) the lowering is
// warp-synchronous: no extra barriers are needed inside a cooperative
// operation.  Everything below reuses existing AISA instructions (LDS/STS/
// LDG/STG/IMAD/FFMA/F2F), so no new ISA opcode or gem5 golden is required.

const Type* Compiler::coop_type(uint32_t type_id) const {
    const Type* t = type_of(type_id);
    return t && t->kind == Type::CooperativeMatrix ? t : nullptr;
}

const Type* Compiler::coop_type_of_value(uint32_t id) const {
    auto it = coop_value_types_.find(id);
    return it == coop_value_types_.end() ? nullptr : coop_type(it->second);
}

int Compiler::alloc_coop_tile(const std::string& what) {
    if (!coop_free_tiles_.empty()) {
        const int reused = coop_free_tiles_.back();
        coop_free_tiles_.pop_back();
        return reused;
    }
    // One 32-bit slot per element, row-major.  The MMA lowering packs the
    // fragments from these slots; 32 slots per lane is the 16x16 maximum.
    const uint32_t bytes = 16u * 16u * 4u;
    const int base = (smem_bytes_ + 15) & ~15;
    if (static_cast<uint32_t>(base) + bytes > 32u * 1024u) {
        fail("cooperative matrix shared-memory tiles exceed the 32 KiB AISA "
             "v1 limit while lowering " + what +
             "; reduce the number of live cooperative matrix values");
        return -1;
    }
    smem_bytes_ = base + static_cast<int>(bytes);
    return base;
}

// Computes last-use positions for cooperative matrix values so their 1 KiB
// shared-memory tiles can be reused.  Only straight-line (single-block)
// functions are analysed; multi-block kernels keep every tile alive.  This is
// conservative: a tile is never reused while a value could still be read.
void Compiler::prepare_coop_liveness() {
    coop_last_use_.clear();
    coop_free_at_.clear();
    coop_free_tiles_.clear();
    const Function& fn = m_.functions.at(m_.entry.id);
    if (fn.blocks.size() != 1) {
        coop_single_block_ = false;
        return;
    }
    coop_single_block_ = true;
    const Block& block = fn.blocks.front();
    std::map<uint32_t, size_t> def_index;
    for (size_t i = 0; i < block.insns.size(); ++i) {
        const Insn& ins = block.insns[i];
        uint32_t result_id = 0;
        if (ins.op == OpLoad || ins.op == OpCooperativeMatrixLoadKHR ||
            ins.op == OpCooperativeMatrixMulAddKHR ||
            ins.op == OpCompositeConstruct) {
            if (ins.args.size() >= 2 && coop_type(ins.args[0]))
                result_id = ins.args[1];
        }
        if (result_id) def_index[result_id] = i;
    }
    for (auto& kv : def_index) coop_last_use_[kv.first] = kv.second;
    for (size_t i = 0; i < block.insns.size(); ++i)
        for (uint32_t arg : block.insns[i].args) {
            auto it = coop_last_use_.find(arg);
            if (it != coop_last_use_.end()) it->second = i;
        }
    for (const auto& kv : coop_last_use_)
        coop_free_at_[kv.second].push_back(kv.first);
}

void Compiler::apply_coop_frees(size_t index) {
    auto it = coop_free_at_.find(index);
    if (it == coop_free_at_.end()) return;
    for (uint32_t id : it->second) {
        auto vit = coop_values_.find(id);
        if (vit == coop_values_.end()) continue;
        coop_free_tiles_.push_back(vit->second);
        coop_values_.erase(vit);
        coop_value_types_.erase(id);
    }
}

bool Compiler::coop_value_tile(uint32_t id, int* tile) {
    auto it = coop_values_.find(id);
    if (it == coop_values_.end()) return false;
    *tile = it->second;
    return true;
}

bool Compiler::coop_validate_type(const Type& t, std::string* error) const {
    if (t.coop_scope != 3) {  // Subgroup
        *error = "cooperative matrix scope " + std::to_string(t.coop_scope) +
                 " is not supported; the Aurora software lowering supports "
                 "Subgroup scope (3) only";
        return false;
    }
    if (t.coop_use > 2) {
        *error = "cooperative matrix use " + std::to_string(t.coop_use) +
                 " is not supported (expected MatrixA=0, MatrixB=1 or "
                 "MatrixAccumulator=2)";
        return false;
    }
    if (t.coop_rows != 16 || t.coop_cols != 16) {
        *error = "unsupported cooperative matrix shape " +
                 std::to_string(t.coop_rows) + "x" +
                 std::to_string(t.coop_cols) +
                 "; the Aurora subset supports M=N=K=16 (16x16x16) only";
        return false;
    }
    const Type* comp = type_of(t.coop_component);
    if (!comp || (comp->kind != Type::Int && comp->kind != Type::Float)) {
        *error = "cooperative matrix component type must be a scalar integer "
                 "or float";
        return false;
    }
    // A/B carry the 8-bit integer or FP16 input components; the accumulator
    // carries 32-bit integer/float (or FP16) components.
    if (t.coop_use == 0 || t.coop_use == 1) {
        if (comp->kind == Type::Int && comp->width != 8) {
            *error = "unsupported cooperative matrix input component width " +
                     std::to_string(comp->width) +
                     " bits; the Aurora subset supports SINT8/UINT8 (A/B) or "
                     "FLOAT16 (A/B)";
            return false;
        }
        if (comp->kind == Type::Float && comp->width != 16) {
            *error = "unsupported cooperative matrix input component width " +
                     std::to_string(comp->width) +
                     " bits; the Aurora subset supports FLOAT16 components for "
                     "A/B";
            return false;
        }
    } else if (comp->kind == Type::Int && comp->width != 32) {
        *error = "unsupported cooperative matrix accumulator component width " +
                 std::to_string(comp->width) +
                 " bits; the Aurora subset supports SINT32 accumulators";
        return false;
    } else if (comp->kind == Type::Float && comp->width != 16 &&
               comp->width != 32) {
        *error = "unsupported cooperative matrix accumulator component width " +
                 std::to_string(comp->width) +
                 " bits; the Aurora subset supports FLOAT32 accumulators";
        return false;
    }
    return true;
}

bool Compiler::coop_validate_muladd(const Type& a, const Type& b,
                                    const Type& c, const Type& r,
                                    uint32_t operands, std::string* error) {
    // MatrixA is MxK, MatrixB is KxN, the accumulator/result are MxN.
    if (a.coop_use != 0 || b.coop_use != 1 || c.coop_use != 2 ||
        r.coop_use != 2) {
        *error = "OpCooperativeMatrixMulAddKHR requires MatrixA (use 0) for A, "
                 "MatrixB (use 1) for B and MatrixAccumulator (use 2) for C "
                 "and the result";
        return false;
    }
    if (a.coop_scope != b.coop_scope || a.coop_scope != c.coop_scope ||
        a.coop_scope != r.coop_scope) {
        *error = "OpCooperativeMatrixMulAddKHR operands must have the same "
                 "scope";
        return false;
    }
    if (a.coop_rows != c.coop_rows || b.coop_cols != c.coop_cols ||
        a.coop_cols != b.coop_rows) {
        *error = "OpCooperativeMatrixMulAddKHR MxNxK dimensions are "
                 "inconsistent: A is " + std::to_string(a.coop_rows) + "x" +
                 std::to_string(a.coop_cols) + ", B is " +
                 std::to_string(b.coop_rows) + "x" +
                 std::to_string(b.coop_cols) + ", C/Result is " +
                 std::to_string(c.coop_rows) + "x" +
                 std::to_string(c.coop_cols);
        return false;
    }
    if (operands & ~0x1Fu) {
        *error = "OpCooperativeMatrixMulAddKHR has unknown MatrixOperands bits "
                 "0x" + std::to_string(operands);
        return false;
    }
    if (operands & 0x10u) {
        *error = "OpCooperativeMatrixMulAddKHR SaturatingAccumulationKHR is "
                 "not supported (the advertised properties report "
                 "saturatingAccumulation = VK_FALSE)";
        return false;
    }
    const Type* ac = type_of(a.coop_component);
    const Type* bc = type_of(b.coop_component);
    const Type* cc = type_of(c.coop_component);
    const Type* rc = type_of(r.coop_component);
    if (!ac || !bc || !cc || !rc) {
        *error = "OpCooperativeMatrixMulAddKHR has an unknown component type";
        return false;
    }
    const bool ints = ac->kind == Type::Int && bc->kind == Type::Int;
    const bool floats = ac->kind == Type::Float && bc->kind == Type::Float;
    if (!ints && !floats) {
        *error = "OpCooperativeMatrixMulAddKHR A and B component types must "
                 "both be integer or both be floating point";
        return false;
    }
    if (ints) {
        if (ac->width != 8 || bc->width != 8 || cc->kind != Type::Int ||
            rc->kind != Type::Int || cc->width != 32 || rc->width != 32) {
            *error = "unsupported cooperative matrix integer combination: "
                     "supported is A=SINT8, B=SINT8, C=SINT32, Result=SINT32";
            return false;
        }
        // The tile stores sign- or zero-extended 8-bit elements, so the
        // Matrix{A,B}SignedComponentsKHR flags must match the component types.
        const bool a_signed = (operands & 0x1u) != 0;
        const bool b_signed = (operands & 0x2u) != 0;
        if (a_signed != ac->is_signed || b_signed != bc->is_signed) {
            *error = "OpCooperativeMatrixMulAddKHR signedness flags do not "
                     "match the A/B component types";
            return false;
        }
    } else {
        if (ac->width != 16 || bc->width != 16 || cc->kind != Type::Float ||
            rc->kind != Type::Float ||
            (cc->width != 16 && cc->width != 32) ||
            (rc->width != 16 && rc->width != 32)) {
            *error = "unsupported cooperative matrix float combination: "
                     "supported is A=FLOAT16, B=FLOAT16, C=FLOAT32, "
                     "Result=FLOAT32";
            return false;
        }
    }
    return true;
}

// Adds a 32-bit byte offset in `reg` to the 64-bit descriptor address pair.
static void add_to_address_pair(aisa::Builder& b, int reg, bool narrow) {
    if (narrow) {
        b.emit(aisa::make_alu(aisa::alu::IADD, 30, reg, 30));
    } else {
        b.emit(aisa::make_mov_imm(24, 1));
        b.emit(aisa::make_imad_wide(30, reg, 24, 30));
    }
}

// Global-memory element width/sign used to stage one cooperative matrix
// component.  8-bit integers are sign/zero extended into the 32-bit shared
// tile; FP16 is kept as raw 16-bit bits; 32-bit accumulators are full words.
static uint8_t coop_mem_typ(const Type* comp) {
    if (!comp) return aisa::TYP_U8;
    if (comp->kind == Type::Float)
        return comp->width == 16 ? aisa::TYP_U16 : aisa::TYP_U32;
    // Staged INT8 elements are raw bytes; MMA.M16N8K16 sign-interprets the
    // packed fragment bytes, so no sign extension is needed in the tile.
    if (comp->width == 8) return aisa::TYP_U8;
    if (comp->width == 16)
        return comp->is_signed ? aisa::TYP_S16 : aisa::TYP_U16;
    return aisa::TYP_U32;
}

bool Compiler::coop_element_address(const Ptr& p, const Type& matrix,
                                    uint32_t stride, uint32_t layout,
                                    bool store, int* base_imm, int* step_imm,
                                    int* lane_x4) {
    if (p.space != Ptr::Storage)
        return fail("cooperative matrix load/store must point into a storage "
                    "buffer (the Aurora lowering does not support Workgroup "
                    "pointers)");
    if (layout > 1)
        return fail("OpCooperativeMatrixLoadKHR/StoreKHR layout " +
                    std::to_string(layout) +
                    " is not RowMajorKHR(0) or ColumnMajorKHR(1)");
    if (store && stride == 0)
        return fail("OpCooperativeMatrixStoreKHR Stride must be greater than 0");
    const Type* comp = type_of(matrix.coop_component);
    const Type* pointee = type_of(p.pointee);
    if (!comp || !pointee || value_components(pointee) != 1 ||
        (pointee->kind != Type::Int && pointee->kind != Type::Float) ||
        pointee->width != comp->width)
        return fail("cooperative matrix load/store pointer must point to a "
                    "scalar with the same width as the matrix component type");
    const uint32_t ebytes = width_bytes(comp->width);
    const uint64_t stride_bytes = static_cast<uint64_t>(stride) * ebytes;
    const bool row_major = layout == 0;
    // Element (lane + e*32): row = lane/16 + 2e, col = lane%16.
    // RowMajor:  offset = row*stride + col
    // ColumnMajor: offset = col*stride + row
    *step_imm = static_cast<int>(row_major ? 2 * stride_bytes : 2 * ebytes);
    *base_imm = p.dyn.empty() ? static_cast<int>(p.const_offset) : 0;
    // Every emitted per-element immediate must fit the signed 18-bit field.
    const uint32_t per_lane = matrix.coop_rows * matrix.coop_cols / 32;
    const int64_t last = static_cast<int64_t>(*base_imm) +
                         static_cast<int64_t>(per_lane - 1) * *step_imm;
    if (last > (1 << 17) - 1 || last < -(1 << 17) ||
        *step_imm < -(1 << 17) || *step_imm > (1 << 17) - 1)
        return fail("cooperative matrix load/store element offsets exceed the "
                    "AISA 18-bit immediate range; reduce the row stride");

    auto sit = slots_.find(p.var_id);
    if (sit == slots_.end())
        return fail("cooperative matrix pointer is missing a storage buffer "
                    "binding");
    b_.emit(aisa::make_ldc(30, static_cast<int32_t>(
                                     sit->second.const_bank_offset)));
    b_.emit(aisa::make_ldc(31, static_cast<int32_t>(
                                     sit->second.const_bank_offset + 4)));
    if (!p.dyn.empty()) {
        int offset_reg = -1;
        if (!compute_offset(p, &offset_reg)) return false;
        b_.emit(aisa::make_mov(25, offset_reg));
        add_to_address_pair(b_, 25, opts_.narrow_addresses);
    }
    // Per-lane element offset.
    b_.emit(aisa::make_s2r(27, aisa::SR_LANEID));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHR, 25, 27, 4));   // row
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, 26, 27, 15));  // col
    const int64_t row_factor =
        row_major ? static_cast<int64_t>(stride_bytes) : ebytes;
    const int64_t col_factor =
        row_major ? ebytes : static_cast<int64_t>(stride_bytes);
    if (row_factor > (1 << 17) - 1)
        return fail("cooperative matrix row stride exceeds the AISA immediate "
                    "range");
    if (row_factor != 1)
        b_.emit(aisa::make_alu_imm(aisa::alu::IMUL, 25, 25,
                                   static_cast<int32_t>(row_factor)));
    if (col_factor == 2)
        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 26, 26, 1));
    else if (col_factor == 4)
        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 26, 26, 2));
    else if (col_factor != 1) {
        if (col_factor > (1 << 17) - 1)
            return fail("cooperative matrix column stride exceeds the AISA "
                        "immediate range");
        b_.emit(aisa::make_alu_imm(aisa::alu::IMUL, 26, 26,
                                   static_cast<int32_t>(col_factor)));
    }
    b_.emit(aisa::make_alu(aisa::alu::IADD, 25, 25, 26));
    add_to_address_pair(b_, 25, opts_.narrow_addresses);
    // lane*4 is the shared-memory base of this invocation's tile elements.
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 24, 27, 2));
    *lane_x4 = 24;
    return true;
}

bool Compiler::lower_coop_copy(int dst_tile, int src_tile, uint32_t type_id) {
    const Type* t = coop_type(type_id);
    if (!t) return fail("cooperative matrix tile copy of a non-matrix type");
    const uint32_t per_lane = t->coop_rows * t->coop_cols / 32;
    b_.emit(aisa::make_s2r(24, aisa::SR_LANEID));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 24, 24, 2));
    for (uint32_t e = 0; e < per_lane; ++e) {
        b_.emit(aisa::make_lds(25, 24, src_tile + static_cast<int>(e) * 128));
        b_.emit(aisa::make_sts(24, 25, dst_tile + static_cast<int>(e) * 128));
    }
    return true;
}

bool Compiler::lower_coop_fill_reg(int dst_tile, uint32_t type_id, int reg) {
    const Type* t = coop_type(type_id);
    if (!t) return fail("cooperative matrix fill of a non-matrix type");
    const uint32_t per_lane = t->coop_rows * t->coop_cols / 32;
    b_.emit(aisa::make_s2r(24, aisa::SR_LANEID));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 24, 24, 2));
    for (uint32_t e = 0; e < per_lane; ++e)
        b_.emit(aisa::make_sts(24, reg,
                               dst_tile + static_cast<int>(e) * 128));
    return true;
}

bool Compiler::lower_coop_fill(int dst_tile, uint32_t type_id,
                               uint32_t scalar_bits) {
    // Moves the scalar into R25 (special-cased for wide constants) and then
    // broadcasts it to this invocation's tile elements.
    if (!emit_const_into(25, scalar_bits)) return false;
    return lower_coop_fill_reg(dst_tile, type_id, 25);
}

bool Compiler::lower_coop_load(const Insn& ins) {
    if (ins.args.size() < 4) return fail("malformed OpCooperativeMatrixLoadKHR");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const Type* t = coop_type(result_type);
    if (!t) return fail("OpCooperativeMatrixLoadKHR result is not a "
                        "cooperative matrix type");
    uint32_t layout = 0, stride = 0;
    if (!const_u32(ins.args[3], &layout))
        return fail("OpCooperativeMatrixLoadKHR MemoryLayout must be a 32-bit "
                    "integer constant");
    if (ins.args.size() < 5 || !const_u32(ins.args[4], &stride))
        return fail("OpCooperativeMatrixLoadKHR requires a 32-bit integer "
                    "constant Stride");
    if (ins.args.size() > 5 && ins.args[5] != 0)
        return fail("OpCooperativeMatrixLoadKHR memory operands (Volatile, "
                    "MakePointerAvailable, ...) are not supported");
    auto pv = pointer_values_.find(ins.args[2]);
    if (pv == pointer_values_.end())
        return fail("OpCooperativeMatrixLoadKHR pointer is not a tracked "
                    "storage buffer pointer");
    const int tile = alloc_coop_tile("OpCooperativeMatrixLoadKHR");
    if (tile < 0) return false;
    int base_imm = 0, step_imm = 0, lane_x4 = 24;
    if (!coop_element_address(pv->second, *t, stride, layout, false, &base_imm,
                              &step_imm, &lane_x4))
        return false;
    const uint32_t per_lane = t->coop_rows * t->coop_cols / 32;
    const Type* comp = type_of(t->coop_component);
    uint8_t mem_typ = coop_mem_typ(comp);
    for (uint32_t e = 0; e < per_lane; ++e) {
        const int imm = base_imm + static_cast<int>(e) * step_imm;
        b_.emit(aisa::make_ldg(26, 30, imm, mem_typ));
        b_.emit(aisa::make_sts(lane_x4, 26,
                               tile + static_cast<int>(e) * 128));
    }
    coop_values_[result_id] = tile;
    coop_value_types_[result_id] = result_type;
    return true;
}

bool Compiler::lower_coop_store(const Insn& ins) {
    if (ins.args.size() < 3) return fail("malformed OpCooperativeMatrixStoreKHR");
    const uint32_t ptr_id = ins.args[0];
    const uint32_t object_id = ins.args[1];
    uint32_t layout = 0, stride = 0;
    if (!const_u32(ins.args[2], &layout))
        return fail("OpCooperativeMatrixStoreKHR MemoryLayout must be a "
                    "32-bit integer constant");
    if (ins.args.size() < 4 || !const_u32(ins.args[3], &stride))
        return fail("OpCooperativeMatrixStoreKHR requires a 32-bit integer "
                    "constant Stride");
    if (ins.args.size() > 4 && ins.args[4] != 0)
        return fail("OpCooperativeMatrixStoreKHR memory operands are not "
                    "supported");
    auto pv = pointer_values_.find(ptr_id);
    if (pv == pointer_values_.end())
        return fail("OpCooperativeMatrixStoreKHR pointer is not a tracked "
                    "storage buffer pointer");
    const Type* t = coop_type_of_value(object_id);
    int src_tile = 0;
    if (!t || !coop_value_tile(object_id, &src_tile))
        return fail("OpCooperativeMatrixStoreKHR object must be a cooperative "
                    "matrix value produced in this function");
    int base_imm = 0, step_imm = 0, lane_x4 = 24;
    if (!coop_element_address(pv->second, *t, stride, layout, true, &base_imm,
                              &step_imm, &lane_x4))
        return false;
    const uint32_t per_lane = t->coop_rows * t->coop_cols / 32;
    const Type* comp = type_of(t->coop_component);
    uint8_t mem_typ = coop_mem_typ(comp);
    for (uint32_t e = 0; e < per_lane; ++e) {
        const int imm = base_imm + static_cast<int>(e) * step_imm;
        b_.emit(aisa::make_lds(26, lane_x4,
                               src_tile + static_cast<int>(e) * 128));
        b_.emit(aisa::make_stg(30, 26, imm, mem_typ));
    }
    return true;
}

bool Compiler::lower_coop_muladd(const Insn& ins) {
    if (ins.args.size() < 5) return fail("malformed OpCooperativeMatrixMulAddKHR");
    const uint32_t result_type = ins.args[0];
    const uint32_t result_id = ins.args[1];
    const Type* rt = coop_type(result_type);
    const Type* at = coop_type_of_value(ins.args[2]);
    const Type* bt = coop_type_of_value(ins.args[3]);
    const Type* ct = coop_type_of_value(ins.args[4]);
    if (!rt || !at || !bt || !ct)
        return fail("OpCooperativeMatrixMulAddKHR operands must be cooperative "
                    "matrix values produced in this function");
    const uint32_t operands = ins.args.size() > 5 ? ins.args[5] : 0;
    std::string error;
    if (!coop_validate_muladd(*at, *bt, *ct, *rt, operands, &error))
        return fail(error);
    int a_tile = 0, b_tile = 0, c_tile = 0;
    coop_value_tile(ins.args[2], &a_tile);
    coop_value_tile(ins.args[3], &b_tile);
    coop_value_tile(ins.args[4], &c_tile);
    const int result_tile = alloc_coop_tile("OpCooperativeMatrixMulAddKHR");
    if (result_tile < 0) return false;

    const Type* ac = type_of(at->coop_component);
    const Type* cc = type_of(ct->coop_component);
    const bool integer = ac->kind == Type::Int;
    if (!integer && cc->width != 32)
        return fail("MMA.M16N8K16.F16 requires an FP32 cooperative matrix "
                    "accumulator (C/Result FLOAT32)");
    // Fragment register windows: A R16..R23 (reads R16,R17 for INT8 and
    // R16..R19 for FP16), B R20..R23 (reads R20 / R20,R21), C/D R22..R25.
    // R27 = lane, R28/R29 = address scratch.  validate_module() confines SSA
    // values to R1..R15 for cooperative-matrix kernels, so no fragment
    // register can hold a live non-fragment value.
    b_.emit(aisa::make_s2r(27, aisa::SR_LANEID));

    // A fragment: lane l holds row l/2, columns 8*(l%2)..+7 of the 16x16 A
    // tile.  Pack the row-major staging words into the 2 (INT8) or 4 (FP16)
    // MMA fragment registers.
    b_.emit(aisa::make_alu_imm(aisa::alu::SHR, 28, 27, 1));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 28, 28, 6));
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, 29, 27, 1));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 29, 29, 5));
    b_.emit(aisa::make_alu(aisa::alu::IADD, 28, 28, 29));
    if (integer) {
        for (int w = 0; w < 2; ++w) {
            b_.emit(aisa::make_mov_imm(16 + w, 0));
            for (int i = 0; i < 4; ++i) {
                b_.emit(aisa::make_lds(29, 28, a_tile + (w * 4 + i) * 4));
                if (i)
                    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 29, 29, 8 * i));
                b_.emit(aisa::make_alu(aisa::alu::OR, 16 + w, 16 + w, 29));
            }
        }
    } else {
        for (int w = 0; w < 4; ++w) {
            b_.emit(aisa::make_mov_imm(16 + w, 0));
            for (int h = 0; h < 2; ++h) {
                b_.emit(aisa::make_lds(29, 28, a_tile + (w * 2 + h) * 4));
                if (h) b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 29, 29, 16));
                b_.emit(aisa::make_alu(aisa::alu::OR, 16 + w, 16 + w, 29));
            }
        }
    }

    // B fragments and the accumulator: lane l holds row l/2 and the 4-column
    // group 4*(l%2) of each 16x8 N tile.  Two MMA.M16N8K16 instructions cover
    // the 16x16x16 cooperative matrix tile.
    b_.emit(aisa::make_alu_imm(aisa::alu::SHR, 28, 27, 1));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 28, 28, 6));
    b_.emit(aisa::make_alu_imm(aisa::alu::AND, 29, 27, 1));
    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 29, 29, 4));
    b_.emit(aisa::make_alu(aisa::alu::IADD, 28, 28, 29));
    for (int t = 0; t < 2; ++t) {
        if (integer) {
            b_.emit(aisa::make_mov_imm(20, 0));
            for (int i = 0; i < 4; ++i) {
                b_.emit(aisa::make_lds(29, 28, b_tile + t * 32 + i * 4));
                if (i)
                    b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 29, 29, 8 * i));
                b_.emit(aisa::make_alu(aisa::alu::OR, 20, 20, 29));
            }
        } else {
            for (int w = 0; w < 2; ++w) {
                b_.emit(aisa::make_mov_imm(20 + w, 0));
                for (int h = 0; h < 2; ++h) {
                    b_.emit(aisa::make_lds(
                        29, 28, b_tile + t * 32 + (w * 2 + h) * 4));
                    if (h)
                        b_.emit(aisa::make_alu_imm(aisa::alu::SHL, 29, 29, 16));
                    b_.emit(
                        aisa::make_alu(aisa::alu::OR, 20 + w, 20 + w, 29));
                }
            }
        }
        b_.emit(aisa::make_lds(22, 28, c_tile + t * 32, aisa::TYP_128));
        b_.emit(aisa::make_mma(integer ? aisa::mma::M16N8K16
                                       : aisa::mma::M16N8K16_F16,
                               22, 16, 20, 22));
        b_.emit(aisa::make_sts(28, 22, result_tile + t * 32, aisa::TYP_128));
    }
    coop_values_[result_id] = result_tile;
    coop_value_types_[result_id] = result_type;
    return true;
}

bool Compiler::lower_coop_length(const Insn& ins) {
    if (ins.args.size() < 3)
        return fail("malformed OpCooperativeMatrixLengthKHR");
    const Type* t = coop_type(ins.args[2]);
    if (!t) return fail("OpCooperativeMatrixLengthKHR operand is not a "
                        "cooperative matrix type");
    const Type* result_type = type_of(ins.args[0]);
    if (!result_type || result_type->kind != Type::Int ||
        result_type->width != 32 || result_type->is_signed)
        return fail("OpCooperativeMatrixLengthKHR result must be a 32-bit "
                    "unsigned integer");
    Val v;
    if (!alloc_val(result_type, ins.args[0], true, &v)) return false;
    if (!emit_const_into(v.reg[0], t->coop_rows * t->coop_cols / 32))
        return false;
    values_[ins.args[1]] = v;
    return true;
}

// ---------------------------------------------------------------------------
// Instruction dispatch
// ---------------------------------------------------------------------------

bool Compiler::lower_insn(const Block& block, const Insn& ins) {
    currently_lowered_block_ = block.id;
    begin_insn();
    switch (ins.op) {
        case OpNop:
        case OpLine:
        case OpNoLine:
        case OpUndef:
        case OpSelectionMerge:
        case OpLoopMerge:
        case OpPhi:
        case OpVariable:
            return true;
        case OpLoad:
            return lower_load(ins);
        case OpStore:
            return lower_store(ins);
        case OpCooperativeMatrixLoadKHR:
            return lower_coop_load(ins);
        case OpCooperativeMatrixStoreKHR:
            return lower_coop_store(ins);
        case OpCooperativeMatrixMulAddKHR:
            return lower_coop_muladd(ins);
        case OpCooperativeMatrixLengthKHR:
            return lower_coop_length(ins);
        case OpAccessChain:
        case OpInBoundsAccessChain:
            return lower_access_chain(ins);
        case OpBranch:
        case OpBranchConditional:
        case OpSwitch:
        case OpReturn:
        case OpReturnValue:
        case OpUnreachable:
        case OpKill:
            return lower_branch(ins);
        case OpControlBarrier:
        case OpMemoryBarrier:
            return lower_barrier(ins);
        case OpIAdd:
            return lower_alu(ins, aisa::alu::IADD, false);
        case OpISub:
            return lower_alu(ins, aisa::alu::ISUB, false);
        case OpIMul:
            return lower_alu(ins, aisa::alu::IMUL, false);
        case OpFAdd:
            return lower_alu(ins, aisa::fp::FADD, true);
        case OpFSub:
            return lower_alu(ins, aisa::fp::FSUB, true);
        case OpFMul:
            return lower_alu(ins, aisa::fp::FMUL, true);
        case OpFDiv:
            return lower_alu(ins, aisa::fp::FDIV, true);
        case OpUDiv:
        case OpSDiv:
        case OpUMod:
        case OpSRem:
        case OpSMod:
        case OpFRem:
        case OpFMod:
            return fail("integer division and integer/float remainder have no "
                        "AISA v1 instruction; rewrite the shader");
        case OpShiftLeftLogical:
            return lower_alu(ins, aisa::alu::SHL, false);
        case OpShiftRightLogical:
            return lower_alu(ins, aisa::alu::SHR, false);
        case OpShiftRightArithmetic:
            return lower_alu(ins, aisa::alu::SAR, false);
        case OpBitwiseAnd:
            return lower_alu(ins, aisa::alu::AND, false);
        case OpBitwiseOr:
            return lower_alu(ins, aisa::alu::OR, false);
        case OpBitwiseXor:
            return lower_alu(ins, aisa::alu::XOR, false);
        case OpLogicalAnd:
            return lower_alu(ins, aisa::alu::AND, false);
        case OpLogicalOr:
            return lower_alu(ins, aisa::alu::OR, false);
        case OpLogicalNot: {
            Val a;
            if (!resolve(ins.args[2], &a)) return false;
            Val v;
            if (!alloc_val(type_of(ins.args[0]), ins.args[0], a.uniform, &v))
                return false;
            emit_const_into(CONST_SCRATCH, 1);
            b_.emit(aisa::make_alu(aisa::alu::XOR, v.reg[0], a.reg[0],
                                    CONST_SCRATCH));
            values_[ins.args[1]] = v;
            return true;
        }
        case OpLogicalEqual:
        case OpLogicalNotEqual: {
            Val a, bb;
            if (!resolve(ins.args[2], &a) || !resolve(ins.args[3], &bb))
                return false;
            Val v;
            if (!alloc_val(type_of(ins.args[0]), ins.args[0],
                           a.uniform && bb.uniform, &v))
                return false;
            const uint8_t op = ins.op == OpLogicalEqual ? aisa::alu::SETP_EQ
                                                        : aisa::alu::SETP_NE;
            b_.emit(aisa::make_alu(op, P_CMP, a.reg[0], bb.reg[0],
                                    aisa::TYP_U32));
            b_.emit(aisa::make_mov_imm(v.reg[0], 0));
            aisa::Instr one = aisa::make_mov_imm(v.reg[0], 1);
            one.pe = true;
            one.pred = P_CMP;
            b_.emit(one);
            values_[ins.args[1]] = v;
            return true;
        }
        case OpNot:
            return lower_alu(ins, aisa::alu::NOT, false);
        case OpSNegate: {
            Val a;
            if (!resolve(ins.args[2], &a)) return false;
            Val v;
            if (!alloc_val(type_of(ins.args[0]), ins.args[0], a.uniform, &v))
                return false;
            for (int c = 0; c < a.count; ++c)
                b_.emit(aisa::make_alu(aisa::alu::ISUB, v.reg[c], 0, a.reg[c],
                                        aisa::TYP_S32));
            values_[ins.args[1]] = v;
            return true;
        }
        case OpFNegate: {
            Val a;
            if (!resolve(ins.args[2], &a)) return false;
            Val v;
            if (!alloc_val(type_of(ins.args[0]), ins.args[0], a.uniform, &v))
                return false;
            const Type* et = scalar_elem(type_of(a.type));
            if (et && et->width == 16) {
                emit_const_into(IMM_TMP, 0x8000);
                for (int c = 0; c < a.count; ++c)
                    b_.emit(aisa::make_alu(aisa::alu::XOR, v.reg[c],
                                            a.reg[c], IMM_TMP));
            } else {
                for (int c = 0; c < a.count; ++c)
                    b_.emit(aisa::make_fp1(aisa::fp::FNEG, v.reg[c], a.reg[c]));
            }
            values_[ins.args[1]] = v;
            return true;
        }
        case OpIEqual:
            return lower_compare(ins, false, aisa::alu::SETP_EQ, false);
        case OpINotEqual:
            return lower_compare(ins, false, aisa::alu::SETP_NE, false);
        case OpSLessThan:
            return lower_compare(ins, false, aisa::alu::SETP_LT, false);
        case OpSLessThanEqual:
            return lower_compare(ins, false, aisa::alu::SETP_LE, false);
        case OpSGreaterThan:
            return lower_compare(ins, false, aisa::alu::SETP_GT, false);
        case OpSGreaterThanEqual:
            return lower_compare(ins, false, aisa::alu::SETP_GE, false);
        case OpULessThan:
            return lower_compare(ins, false, aisa::alu::SETP_LT, true);
        case OpULessThanEqual:
            return lower_compare(ins, false, aisa::alu::SETP_LE, true);
        case OpUGreaterThan:
            return lower_compare(ins, false, aisa::alu::SETP_GT, true);
        case OpUGreaterThanEqual:
            return lower_compare(ins, false, aisa::alu::SETP_GE, true);
        case OpFOrdEqual:
            return lower_compare(ins, true, aisa::fp::FSETP_EQ, false);
        case OpFUnordNotEqual:
            return lower_compare(ins, true, aisa::fp::FSETP_NE, false);
        case OpFOrdLessThan:
            return lower_compare(ins, true, aisa::fp::FSETP_LT, false);
        case OpFOrdLessThanEqual:
            return lower_compare(ins, true, aisa::fp::FSETP_LE, false);
        case OpFOrdGreaterThan:
            return lower_compare(ins, true, aisa::fp::FSETP_GT, false);
        case OpFOrdGreaterThanEqual:
            return lower_compare(ins, true, aisa::fp::FSETP_GE, false);
        case OpFOrdNotEqual:
        case OpFUnordEqual:
        case OpFUnordLessThan:
        case OpFUnordLessThanEqual:
        case OpFUnordGreaterThan:
        case OpFUnordGreaterThanEqual:
            return fail("this ordered/unordered float comparison has no exact "
                        "AISA v1 mapping; use an ordered comparison");
        case OpSelect:
            return lower_select(ins);
        case OpExtInst:
            return lower_ext_inst(ins);
        case OpCompositeConstruct:
        case OpCompositeExtract:
        case OpVectorShuffle:
        case OpCopyObject:
            return lower_composite(ins);
        case OpCompositeInsert:
        case OpVectorExtractDynamic:
        case OpVectorInsertDynamic:
        case OpTranspose:
            return unsupported("dynamic/composite vector operation", ins);
        case OpConvertFToS:
            return lower_convert(ins, aisa::fp::F2I_S32);
        case OpConvertFToU:
            return lower_convert(ins, aisa::fp::F2I_U32);
        case OpConvertSToF:
            return lower_convert(ins, aisa::fp::I2F_S32);
        case OpConvertUToF:
            return lower_convert(ins, aisa::fp::I2F_U32);
        case OpBitcast: {
            Val a;
            if (!resolve(ins.args[2], &a)) return false;
            const Type* rt = type_of(ins.args[0]);
            if (value_components(rt) != value_components(type_of(a.type)) ||
                component_bytes(rt) != component_bytes(type_of(a.type)))
                return fail("bitcast between different component widths is not "
                            "supported");
            Val v;
            if (!alloc_val(rt, ins.args[0], a.uniform, &v)) return false;
            for (uint32_t c = 0; c < value_components(rt); ++c)
                emit_mov(v.reg[c], a, static_cast<int>(c));
            values_[ins.args[1]] = v;
            return true;
        }
        case OpUConvert:
        case OpSConvert:
            return lower_int_convert(ins);
        case OpFConvert:
            return lower_fconvert(ins);
        case OpSDot:
            return lower_dot(ins, true, true, false, false);
        case OpUDot:
            return lower_dot(ins, false, false, false, false);
        case OpSUDot:
            return lower_dot(ins, true, false, false, false);
        case OpSDotAccSat:
            return lower_dot(ins, true, true, true, true);
        case OpUDotAccSat:
            return lower_dot(ins, false, false, true, true);
        case OpSUDotAccSat:
            return lower_dot(ins, true, false, true, true);
        case OpFunctionCall:
            return fail("function calls are not supported by the AISA subset "
                        "(inline the function)");
        case OpArrayLength:
            return fail("OpArrayLength is not supported (pass the length in a "
                        "push constant)");
        default:
            return unsupported("instruction opcode " +
                                   std::to_string(ins.op),
                               ins);
    }
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

bool Compiler::validate_module() {
    if (m_.entry.id == 0) return fail("module has no entry point");
    if (m_.entry.model == 5) {  // GLCompute
        if (!m_.entry.has_local_size)
            return fail("entry point is missing OpExecutionMode LocalSize");
        const uint64_t total = static_cast<uint64_t>(m_.entry.local_size[0]) *
                               m_.entry.local_size[1] *
                               m_.entry.local_size[2];
        if (total == 0 || total > 128)
            return fail("local workgroup size " + std::to_string(total) +
                        " is outside the AISA v1 limit of 1..128 invocations");
        if (m_.entry.local_size[0] > 128 || m_.entry.local_size[1] > 128 ||
            m_.entry.local_size[2] > 128)
            return fail("local workgroup dimension exceeds 128");
    } else if (m_.entry.model == 0 || m_.entry.model == 4) {  // Vertex/Fragment
        graphics_ = true;
        stage_ = m_.entry.model;
        if (opts_.graphics_block == 0 || opts_.graphics_block > 128)
            return fail("graphics stage launch size " +
                        std::to_string(opts_.graphics_block) +
                        " is outside the AISA v1 limit of 1..128 invocations");
    } else {
        return fail("only GLCompute (5), Vertex (0) and Fragment (4) entry "
                    "points are supported");
    }
    if (!m_.functions.count(m_.entry.id))
        return fail("entry point function not found");
    if (m_.functions.at(m_.entry.id).blocks.empty())
        return fail("entry point has no blocks");

    // Capabilities the AISA subset now lowers: 32-bit Shader (1), Float16
    // (9), Int16 (22), Int8 (39), the 16/8-bit storage capabilities and the
    // SPV_KHR_integer_dot_product group.  Everything else is rejected.
    static const uint32_t kCapabilities[] = {
        0,     // Matrix (unused by this subset, accepted for compatibility)
        1,     // Shader
        9,     // Float16
        22,    // Int16
        39,    // Int8
        4433,  // StorageBuffer16BitAccess
        4434,  // UniformAndStorageBuffer16BitAccess
        4448,  // StorageBuffer8BitAccess
        4449,  // UniformAndStorageBuffer8BitAccess
        6016,  // DotProductInputAll
        6017,  // DotProductInput4x8Bit
        6018,  // DotProductInput4x8BitPacked
        6019,  // DotProduct
        5345,  // VulkanMemoryModel (required by SPV_KHR_cooperative_matrix
               // when the Shader capability is declared in SPIR-V 1.3/1.4)
        5346,  // VulkanMemoryModelDeviceScope
        6022,  // CooperativeMatrixKHR
    };
    for (const Insn& ins : m_.insns) {
        if (ins.op != OpCapability || ins.args.empty()) continue;
        const uint32_t cap = ins.args[0];
        if (std::find(std::begin(kCapabilities), std::end(kCapabilities),
                      cap) == std::end(kCapabilities))
            return fail("SPIR-V capability " + std::to_string(cap) +
                        " is not supported by the AISA Vulkan compute subset");
    }
    static const char* kExtensions[] = {
        "SPV_KHR_shader_float16_int8",
        "SPV_KHR_16bit_storage",
        "SPV_KHR_8bit_storage",
        "SPV_KHR_storage_buffer_storage_class",
        "SPV_KHR_integer_dot_product",
        "SPV_KHR_cooperative_matrix",
        "SPV_KHR_vulkan_memory_model",
    };
    for (const Insn& ins : m_.insns) {
        if (ins.op != OpExtension) continue;
        std::string ext;
        decode_string(ins.args, 0, &ext);
        bool allowed = false;
        for (const char* e : kExtensions)
            if (ext == e) allowed = true;
        if (!allowed)
            return fail("SPIR-V extension '" + ext +
                        "' is not supported by the AISA Vulkan compute subset");
    }
    for (const auto& t : m_.types) {
        if (t.second.kind == Type::Unsupported)
            return fail("module uses an unsupported SPIR-V type (image, "
                        "sampler, matrix, 64-bit float, or opaque type)");
    }
    // Resolve and validate the cooperative matrix type parameters.
    bool uses_coopmat = false;
    for (auto& kv : m_.types) {
        Type& t = kv.second;
        if (t.kind != Type::CooperativeMatrix) continue;
        uses_coopmat = true;
        auto resolve = [&](uint32_t id, uint32_t* value) {
            return const_u32(id, value);
        };
        if (!resolve(t.coop_scope_id, &t.coop_scope) ||
            !resolve(t.coop_rows_id, &t.coop_rows) ||
            !resolve(t.coop_cols_id, &t.coop_cols) ||
            !resolve(t.coop_use_id, &t.coop_use)) {
            return fail("OpTypeCooperativeMatrixKHR scope/rows/columns/use "
                        "must be 32-bit integer constants");
        }
        t.coop_component = t.coop_component_id;
        std::string err;
        if (!coop_validate_type(t, &err)) return fail(err);
    }
    if (uses_coopmat) {
        // MMA fragment register windows live in R16..R25 (see
        // lower_coop_muladd), so SSA values / private variables must stay in
        // R1..R15 for kernels that use cooperative matrices.
        value_limit_ = 15;
        if (graphics_)
            return fail("cooperative matrices are supported in compute "
                        "shaders only");
        // The software lowering distributes one tile across the 32 lanes of a
        // single subgroup; a workgroup of exactly 32 invocations is one
        // subgroup and keeps the lowering warp-synchronous.
        if (m_.entry.local_size[0] != 32 || m_.entry.local_size[1] != 1 ||
            m_.entry.local_size[2] != 1)
            return fail("cooperative matrix lowering requires "
                        "local_size_x = 32 and local_size_y = local_size_z = "
                        "1 (one subgroup per workgroup)");
    }
    // Function parameters would require a calling convention; the entry point
    // must have none.
    for (const auto& f : m_.functions) {
        if (!f.second.params.empty())
            return fail("functions with parameters are not supported");
        if (f.first != m_.entry.id && !f.second.blocks.empty())
            return fail("multiple functions/modules with helper functions are "
                        "not supported (inline all code into main)");
    }
    return true;
}

bool Compiler::auto_assign_bindings() {
    std::vector<std::pair<uint32_t, uint32_t>> keys;
    for (const auto& v : m_.variables) {
        if (!is_descriptor_storage(v.second.storage)) continue;
        auto dit = m_.decorations.find(v.first);
        if (dit == m_.decorations.end()) continue;
        if (dit->second.descriptor_set == 0xFFFFFFFF ||
            dit->second.binding == 0xFFFFFFFF)
            continue;
        keys.push_back({dit->second.descriptor_set, dit->second.binding});
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    if (keys.size() > abi::DESCRIPTOR_MAX_SLOTS)
        return fail("too many descriptor bindings for the constant-bank table "
                    "(max " +
                    std::to_string(abi::DESCRIPTOR_MAX_SLOTS) + ")");
    for (size_t i = 0; i < keys.size(); ++i)
        opts_.binding_offsets[keys[i]] =
            abi::DESCRIPTOR_TABLE +
            static_cast<uint32_t>(i) * abi::DESCRIPTOR_SLOT_BYTES;
    return true;
}

bool Compiler::allocate_bindings() {
    struct BindingVar {
        uint32_t set;
        uint32_t binding;
        uint32_t var;
    };
    std::vector<BindingVar> vars;
    for (const auto& v : m_.variables) {
        if (!is_descriptor_storage(v.second.storage)) continue;
        auto dit = m_.decorations.find(v.first);
        if (dit == m_.decorations.end() ||
            dit->second.descriptor_set == 0xFFFFFFFF ||
            dit->second.binding == 0xFFFFFFFF)
            return fail("storage buffer variable is missing DescriptorSet or "
                        "Binding decoration");
        vars.push_back({dit->second.descriptor_set, dit->second.binding,
                        v.first});
    }
    std::sort(vars.begin(), vars.end(),
              [](const BindingVar& x, const BindingVar& y) {
                  if (x.set != y.set) return x.set < y.set;
                  return x.binding < y.binding;
              });
    for (const auto& v : vars) {
        auto it = opts_.binding_offsets.find({v.set, v.binding});
        if (it == opts_.binding_offsets.end())
            return fail("shader uses descriptor set " + std::to_string(v.set) +
                        " binding " + std::to_string(v.binding) +
                        " but the pipeline layout does not declare it");
        BindingSlot slot;
        slot.set = v.set;
        slot.binding = v.binding;
        slot.const_bank_offset = it->second;
        if (slot.const_bank_offset < abi::DESCRIPTOR_TABLE ||
            slot.const_bank_offset + abi::DESCRIPTOR_SLOT_BYTES >
                abi::PUSH_CONSTANT)
            return fail("descriptor slot offset out of range");
        slots_[v.var] = slot;
        result_.bindings.push_back(slot);
    }
    return true;
}

bool Compiler::allocate_shared_memory() {
    int cursor = 0;
    for (const auto& v : m_.variables) {
        if (v.second.storage != StorageWorkgroup) continue;
        const Type* vt = type_of(v.second.type);
        const uint32_t size =
            vt && vt->kind == Type::Pointer ? type_size_bytes(vt->elem) : 0;
        if (size == 0)
            return fail("workgroup variable has an unsized type");
        const uint32_t align = std::min<uint32_t>(16, std::max<uint32_t>(4, size));
        cursor = static_cast<int>((cursor + align - 1) / align * align);
        smem_offsets_[v.first] = cursor;
        cursor += static_cast<int>(size);
        if (cursor > 32 * 1024)
            return fail("workgroup shared memory exceeds the 32 KiB AISA v1 "
                        "limit");
    }
    smem_bytes_ = cursor;
    return true;
}

bool Compiler::prepare_graphics_stage() {
    auto scalar_ok = [&](const Type* t) {
        if (!t) return false;
        if (t->kind == Type::Vector) t = type_of(t->elem);
        return t && is_32bit_scalar(t) && t->kind != Type::Bool;
    };
    auto components_ok = [&](const Type* t) {
        const uint32_t n = value_components(t);
        return n >= 1 && n <= 4 && scalar_ok(t);
    };
    for (const auto& kv : m_.variables) {
        const VarInfo& var = kv.second;
        const Type* vt = type_of(var.type);
        if (!vt || vt->kind != Type::Pointer)
            return fail("graphics variable has a non-pointer type");
        const Type* pt = type_of(vt->elem);
        if (!pt) return fail("graphics variable has an unknown pointee type");
        auto dit = m_.decorations.find(kv.first);
        const Decoration* dec = dit == m_.decorations.end() ? nullptr : &dit->second;
        if (var.storage == StorageInput) {
            if (dec && dec->builtin != 0xFFFFFFFF) {
                if (dec->builtin == BuiltInVertexIndex) {
                    if (stage_ != 0)
                        return fail("VertexIndex is a vertex-stage builtin");
                } else {
                    return fail("unsupported graphics input builtin " +
                                std::to_string(dec->builtin) +
                                " (only VertexIndex is supported; FragCoord "
                                "requires depth, which the Aurora graphics "
                                "subset does not implement)");
                }
                continue;
            }
            if (!dec || dec->location == 0xFFFFFFFF)
                return fail("graphics input is missing a Location decoration");
            if (!components_ok(pt))
                return fail("graphics input location " +
                            std::to_string(dec->location) +
                            " must be a 32-bit float vector (1-4 components)");
            if (dec->location >= 16)
                return fail("graphics input location " +
                            std::to_string(dec->location) +
                            " is outside the 0..15 attribute subset");
            input_locations_.insert(dec->location);
            max_in_location_ = std::max(max_in_location_, dec->location);
            continue;
        }
        if (var.storage == StorageOutput) {
            if (pt->kind == Type::Struct) {
                if (stage_ != 0)
                    return fail("fragment outputs must be location-decorated "
                                "vectors, not structs");
                auto st = m_.decorations.find(vt->elem);
                const bool has_position_member =
                    st != m_.decorations.end() &&
                    st->second.member_builtins.count(0) != 0 &&
                    st->second.member_builtins.at(0) == BuiltInPosition;
                if (!has_position_member)
                    return fail("vertex output structs must carry gl_Position "
                                "(BuiltIn Position) at member 0");
                if (has_position_)
                    return fail("vertex shader declares multiple gl_Position "
                                "outputs");
                if (pt->members.empty()) return fail("empty vertex output struct");
                const Type* pos = type_of(pt->members[0]);
                if (!pos || pos->kind != Type::Vector || pos->components != 4)
                    return fail("gl_Position must be a vec4");
                has_position_ = true;
                continue;
            }
            if (!dec || dec->location == 0xFFFFFFFF)
                return fail("graphics output is missing a Location decoration");
            if (!components_ok(pt))
                return fail("graphics output location " +
                            std::to_string(dec->location) +
                            " must be a 32-bit float vector (1-4 components)");
            if (stage_ == 4) {
                if (dec->location != 0)
                    return fail("fragment shaders support only output location "
                                "0 in the Aurora graphics subset");
                if (value_components(pt) != 4)
                    return fail("fragment output location 0 must be vec4");
            }
            if (dec->location >= 16)
                return fail("graphics output location " +
                            std::to_string(dec->location) +
                            " is outside the 0..15 varying subset");
            output_locations_.insert(dec->location);
            max_out_location_ = std::max(max_out_location_, dec->location);
            continue;
        }
        if (graphics_ && var.storage != StoragePrivate &&
            var.storage != StorageFunction &&
            var.storage != StoragePushConstant) {
            return fail("graphics shaders cannot use storage class " +
                        std::to_string(var.storage) +
                        "; only Input, Output, PushConstant and "
                        "Private/Function variables are supported");
        }
        if (var.storage == StoragePushConstant) {
            // Record the highest push-constant byte the stage can touch so
            // vkCreateGraphicsPipelines can reject a shader whose block is
            // not covered by the VkPipelineLayout (a real Vulkan error).
            const Type* pointee = type_of(vt->elem);
            const uint32_t bytes =
                pointee ? type_size_bytes(vt->elem) : 0;
            if (bytes == 0)
                return fail("graphics push constant block has an unsized type");
            result_.graphics.push_constant_bytes =
                std::max(result_.graphics.push_constant_bytes, bytes);
        }
    }
    if (stage_ == 0) {
        if (!has_position_)
            return fail("vertex shader must write gl_Position");
        graphics_in_stride_ =
            input_locations_.empty() ? 0 : 16 * (max_in_location_ + 1);
        graphics_out_stride_ =
            16 + 16 * (output_locations_.empty() ? 0 : max_out_location_ + 1);
    } else {
        graphics_in_stride_ =
            16 + 16 * (input_locations_.empty() ? 0 : max_in_location_ + 1);
        graphics_out_stride_ = 16;  // one vec4 colour at location 0
    }
    result_.graphics.stage = stage_ == 0 ? GraphicsInfo::Vertex
                                         : GraphicsInfo::Fragment;
    result_.graphics.input_stride = graphics_in_stride_;
    result_.graphics.output_stride = graphics_out_stride_;
    result_.graphics.input_locations.assign(input_locations_.begin(),
                                            input_locations_.end());
    result_.graphics.output_locations.assign(output_locations_.begin(),
                                             output_locations_.end());
    result_.graphics.has_position = has_position_;
    return true;
}

bool Compiler::initialize_variable_pointers() {
    for (const auto& v : m_.variables) {
        const Type* vt = type_of(v.second.type);
        if (!vt || vt->kind != Type::Pointer)
            return fail("variable has a non-pointer type");
        Ptr p;
        p.var_id = v.first;
        p.pointee = vt->elem;
        p.uniform = true;
        switch (v.second.storage) {
            case StorageStorageBuffer:
            case StorageUniform:
                p.space = Ptr::Storage;
                p.uniform = true;
                break;
            case StoragePushConstant:
                p.space = Ptr::PushConstant;
                break;
            case StorageWorkgroup:
                p.space = Ptr::Workgroup;
                p.const_offset = smem_offsets_.at(v.first);
                break;
            case StorageInput: {
                auto dit = m_.decorations.find(v.first);
                const bool has_dec = dit != m_.decorations.end();
                if (has_dec && dit->second.builtin != 0xFFFFFFFF) {
                    p.space = Ptr::InputBuiltin;
                    p.builtin = dit->second.builtin;
                    p.uniform = false;
                    break;
                }
                if (!graphics_ || !has_dec ||
                    dit->second.location == 0xFFFFFFFF)
                    return fail("non-builtin inputs are not supported");
                p.space = stage_ == 0 ? Ptr::VertexInput : Ptr::FragmentInput;
                p.const_offset = stage_ == 0
                                     ? 16 * static_cast<int64_t>(
                                               dit->second.location)
                                     : 16 + 16 * static_cast<int64_t>(
                                                  dit->second.location);
                p.uniform = false;
                break;
            }
            case StorageOutput: {
                if (!graphics_)
                    return fail("output variables are not supported in compute "
                                "shaders");
                auto dit = m_.decorations.find(v.first);
                const Type* pointee = type_of(vt->elem);
                if (pointee && pointee->kind == Type::Struct) {
                    p.space = Ptr::VertexOutput;
                    p.const_offset = 0;  // gl_Position member 0
                    p.uniform = false;
                    break;
                }
                if (dit == m_.decorations.end() ||
                    dit->second.location == 0xFFFFFFFF)
                    return fail("graphics output is missing a Location "
                                "decoration");
                if (stage_ == 0) {
                    p.space = Ptr::VertexOutput;
                    p.const_offset = 16 + 16 * static_cast<int64_t>(
                                                  dit->second.location);
                } else {
                    p.space = Ptr::FragmentOutput;
                    p.const_offset = 0;  // colour at location 0
                }
                p.uniform = false;
                break;
            }
            case StoragePrivate:
                continue;  // set up as a promoted register variable
            default:
                return fail("unsupported variable storage class " +
                            std::to_string(v.second.storage));
        }
        pointer_values_[v.first] = p;
    }
    return true;
}

bool Compiler::initialize_private_vars() {
    for (const auto& v : m_.variables) {
        if (v.second.storage != StoragePrivate) continue;
        const Type* vt = type_of(v.second.type);
        const Type* t =
            vt && vt->kind == Type::Pointer ? type_of(vt->elem) : nullptr;
        if (t && t->kind == Type::CooperativeMatrix) {
            const int tile = alloc_coop_tile("private cooperative matrix");
            if (tile < 0) return false;
            coop_vars_[v.first] = tile;
            permanent_.insert(v.first);
            Ptr p;
            p.space = Ptr::Cooperative;
            p.var_id = v.first;
            p.pointee = vt->elem;
            p.coop_tile = tile;
            pointer_values_[v.first] = p;
            uint32_t bits = 0;
            if (v.second.initializer) {
                auto cit = m_.constants.find(v.second.initializer);
                if (cit == m_.constants.end() ||
                    !coop_type(cit->second.type) ||
                    cit->second.words.empty())
                    return fail("non-constant private cooperative matrix "
                                "initializer");
                bits = cit->second.words[0];
            }
            if (!lower_coop_fill(tile, vt->elem, bits)) return false;
            continue;
        }
        const uint32_t n = value_components(t);
        if (n == 0 || n > 4)
            return fail("private variables must be 32-bit scalar/vector");
        const int r = alloc(static_cast<int>(n));
        if (r < 0) return false;
        function_vars_[v.first] = r;
        permanent_.insert(v.first);
        var_uniform_[v.first] = true;
        Ptr p;
        p.space = Ptr::Private;
        p.var_id = v.first;
        p.pointee = v.second.type;
        p.function_base = r;
        p.uniform = true;
        pointer_values_[v.first] = p;
        if (v.second.initializer) {
            Val c;
            if (!constant_val(v.second.initializer, &c))
                return fail("non-constant private variable initializer");
            for (uint32_t k = 0; k < n && k < static_cast<uint32_t>(c.count); ++k)
                emit_mov(r + static_cast<int>(k), c, static_cast<int>(k));
        }
    }
    return true;
}

bool Compiler::preallocate_phis() {
    const Function& fn = m_.functions.at(m_.entry.id);
    for (const Block& block : fn.blocks) {
        for (const Insn& ins : block.insns) {
            if (ins.op != OpPhi) continue;
            if (ins.args.size() < 4)
                return fail("malformed OpPhi");
            const uint32_t type_id = ins.args[0];
            const uint32_t result_id = ins.args[1];
            if (coop_type(type_id))
                return fail("OpPhi on cooperative matrix values is not "
                            "supported by the Aurora lowering; unroll the "
                            "loop so the accumulator stays in one variable");
            Val v;
            if (!alloc_val(type_of(type_id), type_id, true, &v)) return false;
            values_[result_id] = v;
            permanent_.insert(result_id);
            phi_insns_[block.id].push_back(ins);
        }
    }
    return true;
}

bool Compiler::emit_entry_prologue() {
    if (graphics_) {
        // 1-D global invocation id for this vertex/fragment: cta*ntid + tid.
        b_.emit(aisa::make_s2r(graphics_index_reg_, aisa::SR_TID_X));
        b_.emit(aisa::make_s2r(IMM_TMP, aisa::SR_NTID_X));
        b_.emit(aisa::make_s2r(CONST_SCRATCH, aisa::SR_CTAID_X));
        aisa::Instr imad =
            aisa::make_alu(aisa::alu::IMAD, graphics_index_reg_,
                           CONST_SCRATCH, IMM_TMP);
        imad.rc = static_cast<uint8_t>(graphics_index_reg_);
        b_.emit(imad);
    }
    const Function& fn = m_.functions.at(m_.entry.id);
    for (const Block& block : fn.blocks) {
        for (const Insn& ins : block.insns) {
            if (ins.op != OpVariable) continue;
            if (ins.args.size() < 3) return fail("malformed OpVariable");
            const uint32_t type_id = ins.args[0];
            const uint32_t var_id = ins.args[1];
            const uint32_t storage = ins.args[2];
            if (storage != StorageFunction) continue;
            const Type* t = type_of(type_id);
            const Type* pt = t && t->kind == Type::Pointer ? type_of(t->elem)
                                                          : nullptr;
            if (!pt) return fail("function variable has a bad type");
            const uint32_t init = ins.args.size() > 3 ? ins.args[3] : 0;
            if (pt->kind == Type::CooperativeMatrix) {
                const int tile =
                    alloc_coop_tile("function cooperative matrix variable");
                if (tile < 0) return false;
                coop_vars_[var_id] = tile;
                permanent_.insert(var_id);
                Ptr p;
                p.space = Ptr::Cooperative;
                p.var_id = var_id;
                p.pointee = t->elem;
                p.coop_tile = tile;
                pointer_values_[var_id] = p;
                uint32_t bits = 0;
                if (init) {
                    auto cit = m_.constants.find(init);
                    if (cit == m_.constants.end() ||
                        !coop_type(cit->second.type) ||
                        cit->second.words.empty())
                        return fail("non-constant cooperative matrix variable "
                                    "initializer");
                    bits = cit->second.words[0];
                }
                if (!lower_coop_fill(tile, t->elem, bits)) return false;
                continue;
            }
            const uint32_t n = value_components(pt);
            if (n == 0 || n > 4)
                return fail("only scalar/vector local variables are supported "
                            "(no local arrays)");
            const int r = alloc(static_cast<int>(n));
            if (r < 0) return false;
            function_vars_[var_id] = r;
            permanent_.insert(var_id);
            var_uniform_[var_id] = true;
            Ptr p;
            p.space = Ptr::Function;
            p.var_id = var_id;
            p.pointee = t->elem;
            p.function_base = r;
            p.uniform = true;
            pointer_values_[var_id] = p;
            if (init) {
                Val c;
                if (!constant_val(init, &c))
                    return fail("non-constant local variable initializer");
                for (uint32_t k = 0; k < n && k < static_cast<uint32_t>(c.count); ++k)
                    emit_mov(r + static_cast<int>(k), c, static_cast<int>(k));
            } else {
                for (uint32_t k = 0; k < n; ++k)
                    b_.emit(aisa::make_mov_imm(r + static_cast<int>(k), 0));
            }
        }
    }
    return true;
}

namespace {
bool produces_result(uint16_t op) {
    switch (op) {
        case OpNop:
        case OpStore:
        case OpCooperativeMatrixStoreKHR:
        case OpBranch:
        case OpBranchConditional:
        case OpSwitch:
        case OpReturn:
        case OpReturnValue:
        case OpUnreachable:
        case OpKill:
        case OpControlBarrier:
        case OpMemoryBarrier:
        case OpSelectionMerge:
        case OpLoopMerge:
        case OpVariable:
            return false;
        default:
            return true;
    }
}
}  // namespace

void Compiler::mark_cross_block_values() {
    // Any SSA value defined in one block and referenced in another must stay in
    // its register for the whole kernel.  Values local to a block can be freed
    // after their last static use (a re-entered block redefines them first).
    std::map<uint32_t, uint32_t> def_block;
    const Function& fn = m_.functions.at(m_.entry.id);
    for (const Block& block : fn.blocks)
        for (const Insn& ins : block.insns) {
            if (!produces_result(ins.op)) continue;
            if (ins.args.size() >= 2 && ins.args[1] != 0)
                def_block[ins.args[1]] = block.id;
        }
    for (const Block& block : fn.blocks)
        for (const Insn& ins : block.insns)
            for (uint32_t arg : ins.args) {
                auto it = def_block.find(arg);
                if (it != def_block.end() && it->second != block.id)
                    permanent_.insert(arg);
            }
}

void Compiler::prepare_block_liveness(const Block& block) {
    block_results_.clear();
    block_last_use_.clear();
    frees_at_.clear();
    current_index_ = 0;
    for (size_t i = 0; i < block.insns.size(); ++i) {
        const Insn& ins = block.insns[i];
        if (!produces_result(ins.op)) continue;
        if (ins.args.size() >= 2 && ins.args[1] != 0)
            block_results_.insert(ins.args[1]);
    }
    auto note = [&](uint32_t id, size_t idx) {
        auto it = block_last_use_.find(id);
        if (it == block_last_use_.end() || idx > it->second)
            block_last_use_[id] = idx;
    };
    for (size_t i = 0; i < block.insns.size(); ++i)
        for (uint32_t arg : block.insns[i].args)
            if (block_results_.count(arg)) note(arg, i);

    // Phi operands are consumed on the predecessor's terminator edge.
    const size_t term = block.insns.empty() ? 0 : block.insns.size() - 1;
    const Function& fn = m_.functions.at(m_.entry.id);
    for (const Block& target : fn.blocks) {
        auto pit = phi_insns_.find(target.id);
        if (pit == phi_insns_.end()) continue;
        for (const Insn& phi : pit->second)
            for (size_t i = 2; i + 1 < phi.args.size(); i += 2)
                if (phi.args[i + 1] == block.id &&
                    block_results_.count(phi.args[i]))
                    note(phi.args[i], term);
    }
    for (uint32_t id : block_results_) {
        if (permanent_.count(id)) continue;
        auto it = block_last_use_.find(id);
        if (it != block_last_use_.end()) frees_at_[it->second + 1].push_back(id);
    }
}

void Compiler::apply_frees(size_t index) {
    auto it = frees_at_.find(index);
    if (it == frees_at_.end()) return;
    for (uint32_t id : it->second) {
        auto vit = values_.find(id);
        if (vit == values_.end()) continue;
        free_regs(vit->second.reg[0], vit->second.count);
        values_.erase(vit);
    }
}

void Compiler::emit_listing() {
    std::ostringstream os;
    for (size_t i = 0; i < result_.code.size(); ++i) {
        const uint64_t pc = i * 8;
        const aisa::Instr ins = aisa::Instr::decode(result_.code[i]);
        char line[256];
        std::snprintf(line, sizeof line, "%04llx  %016llx  %s",
                      static_cast<unsigned long long>(pc),
                      static_cast<unsigned long long>(result_.code[i]),
                      ins.disasm(pc).c_str());
        os << line << "\n";
    }
    result_.listing = os.str();
}

CompileResult Compiler::run() {
    result_.local_size[0] = m_.entry.local_size[0];
    result_.local_size[1] = m_.entry.local_size[1];
    result_.local_size[2] = m_.entry.local_size[2];
    if (!validate_module()) return finish_failure();
    if (graphics_) {
        result_.local_size[0] = opts_.graphics_block;
        result_.local_size[1] = 1;
        result_.local_size[2] = 1;
        if (!prepare_graphics_stage()) return finish_failure();
    }
    if (opts_.binding_offsets.empty()) {
        if (!auto_assign_bindings()) return finish_failure();
    }
    if (!allocate_bindings()) return finish_failure();
    if (!allocate_shared_memory()) return finish_failure();
    if (!initialize_variable_pointers()) return finish_failure();

    const Function& fn = m_.functions.at(m_.entry.id);
    for (const Block& block : fn.blocks) block_labels_[block.id] = b_.label();

    // The entry block starts at byte 0: bind its label before the prologue so
    // that any branch back to it (not valid in structured SPIR-V, but cheap to
    // support) targets the first instruction.
    b_.bind(block_labels_.at(fn.blocks.front().id));
    if (!initialize_private_vars()) return finish_failure();
    if (!preallocate_phis()) return finish_failure();
    prepare_coop_liveness();
    if (!emit_entry_prologue()) return finish_failure();
    mark_cross_block_values();

    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        const Block& block = fn.blocks[bi];
        if (bi != 0) b_.bind(block_labels_.at(block.id));
        prepare_block_liveness(block);
        for (size_t ii = 0; ii < block.insns.size(); ++ii) {
            current_index_ = ii;
            apply_frees(ii);
            const Insn& ins = block.insns[ii];
            if (ins.op == OpVariable) continue;  // prologue
            if (ins.op == OpPhi) continue;       // edge copies
            if (!lower_insn(block, ins)) return finish_failure();
            apply_coop_frees(ii);
        }
        apply_frees(block.insns.size());
    }
    if (!emitted_exit_) b_.emit(aisa::make_exit());

    std::string err;
    if (!b_.finish(&err)) return fail_and_finish("branch layout: " + err);
    result_.code = b_.words();
    result_.entry_pc = {0};
    result_.smem_bytes = static_cast<uint32_t>(smem_bytes_);
    result_.num_gprs = 32;  // full AISA register file is reserved per thread
    emit_listing();
    result_.ok = true;
    return result_;
}

}  // namespace

CompileResult compile_spirv(const uint8_t* data, size_t size,
                            const CompileOptions& options) {
    CompileResult r;
    Module m;
    std::string err;
    if (!parse_module(data, size, &m, &err)) {
        r.error = "invalid SPIR-V: " + err;
        return r;
    }
    Compiler c(std::move(m), options);
    return c.run();
}

}  // namespace aurora
