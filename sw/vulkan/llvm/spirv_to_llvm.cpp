// SPIR-V -> textual LLVM IR front-end for the Aurora AISA backend.
//
// Emits target-independent LLVM IR plus Aurora intrinsics for operations that
// have no portable LLVM representation.  Covers:
//
//   * GLCompute (scalar/vector 32-bit, fp16, int8 storage) with storage
//     buffers, push constants, workgroup memory, barriers and integer dot
//     products (SPV_KHR_integer_dot_product);
//   * vertex/fragment graphics stages with the canonical Aurora staging ABI;
//   * sampled 2D RGBA8 images (combined sampler2D / texture2D) with
//     OpImageSampleImplicitLod, Lod-0 explicit sampling and OpImageFetch,
//     lowered to the class-5 TEX/TLD host texture unit;
//   * VK_KHR_cooperative_matrix load/store/mul-add tiles.
//
// Vectors and 8/16-bit integers are scalarised: one AISA GPR holds one 32-bit
// lane value, so the backend consumes plain scalar SSA.  All module metadata
// (bindings, local size, graphics staging layout, shared-memory size) is
// computed here and returned next to the IR.  Unsupported constructs fail with
// a diagnostic naming the construct; there is no fallback compiler.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "aurora/backend.hpp"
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
    OpSampledImage = 86,
    OpImageSampleImplicitLod = 87,
    OpImageSampleExplicitLod = 88,
    OpImageFetch = 95,
    OpImageRead = 98,
    OpImageWrite = 99,
    OpImage = 100,
    OpImageTexelPointer = 103,
    OpImageQuerySize = 104,
    OpImageQuerySizeLod = 105,
    OpImageQueryLevels = 106,
    OpImageQuerySamples = 107,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpVectorShuffle = 79,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpCopyObject = 83,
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
    OpVectorTimesScalar = 142,
    OpControlBarrier = 224,
    OpMemoryBarrier = 225,
    // Atomics (32-bit integer subset implemented; see atomic()).
    OpAtomicLoad = 227,
    OpAtomicStore = 228,
    OpAtomicExchange = 229,
    OpAtomicCompareExchange = 230,
    OpAtomicCompareExchangeWeak = 231,
    OpAtomicIIncrement = 232,
    OpAtomicIDecrement = 233,
    OpAtomicIAdd = 234,
    OpAtomicISub = 235,
    OpAtomicSMin = 236,
    OpAtomicUMin = 237,
    OpAtomicSMax = 238,
    OpAtomicUMax = 239,
    OpAtomicAnd = 240,
    OpAtomicOr = 241,
    OpAtomicXor = 242,
    OpAtomicFlagTestAndSet = 318,
    OpAtomicFlagClear = 319,
    OpPhi = 245,
    OpLoopMerge = 246,
    OpSelectionMerge = 247,
    OpLabel = 248,
    OpBranch = 249,
    OpBranchConditional = 250,
    OpSwitch = 251,
    OpKill = 252,
    OpReturn = 253,
    OpDemoteToHelperInvocation = 5380,
    OpReturnValue = 254,
    OpUnreachable = 255,
    OpNoLine = 317,
    OpModuleProcessed = 330,
    OpExecutionModeId = 331,
    // SPV_KHR_integer_dot_product.
    OpSDot = 4450,
    OpUDot = 4451,
    OpSUDot = 4452,
    OpSDotAccSat = 4453,
    OpUDotAccSat = 4454,
    OpSUDotAccSat = 4455,
    // VK_KHR_cooperative_matrix.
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
    DecNoPerspective = 13,
    DecFlat = 14,
    DecCentroid = 16,
    DecSample = 17,
    DecLocation = 30,
    DecBinding = 33,
    DecDescriptorSet = 34,
    DecOffset = 35,
};

enum SpvBuiltIn : uint32_t {
    BuiltInPosition = 0,
    BuiltInFragCoord = 15,
    BuiltInFrontFacing = 17,
    BuiltInVertexIndex = 42,
    BuiltInNumWorkGroups = 24,
    BuiltInWorkgroupId = 26,
    BuiltInLocalInvocationId = 27,
    BuiltInGlobalInvocationId = 28,
};

// GLSL.std.450 extended-instruction opcodes used by the supported subset.
enum GlslStd450 : uint32_t {
    GlslTrunc = 3,
    GlslFAbs = 4,
    GlslSAbs = 5,
    GlslFloor = 8,
    GlslCeil = 9,
    GlslFract = 10,
    GlslSqrt = 31,
    GlslFMin = 37,
    GlslUMin = 38,
    GlslSMin = 39,
    GlslFMax = 40,
    GlslUMax = 41,
    GlslSMax = 42,
    GlslFClamp = 43,
    GlslUClamp = 44,
    GlslSClamp = 45,
};

enum SpvStorage : uint32_t {
    StorageUniformConstant = 0,
    StorageInput = 1,
    StorageUniform = 2,
    StorageOutput = 3,
    StorageWorkgroup = 4,
    StoragePrivate = 6,
    StorageFunction = 7,
    StoragePushConstant = 9,
    StorageStorageBuffer = 12,
};

// SPIR-V scope and memory-semantics values (SPIR-V 1.6 §3.27).  The AISA v1
// ATOM/ATOMS word is sequentially consistent at device scope, so it subsumes
// every scope at or below Device and every order bit below.
enum SpvScope : uint32_t {
    ScopeCrossDevice = 0,
    ScopeDevice = 1,
    ScopeWorkgroup = 2,
    ScopeSubgroup = 3,
    ScopeInvocation = 4,
    ScopeQueueFamily = 5,
};

constexpr uint32_t kSemanticsOrderMask = 0x1E;  // Acquire/Release/AcqRel/SC

enum ExecutionModel : uint32_t {
    ExecutionModelVertex = 0,
    ExecutionModelFragment = 4,
    ExecutionModelGLCompute = 5,
};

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
        Coop,
        Image,
        Sampler,
        SampledImage,
    } kind = Void;
    uint32_t width = 0;
    bool is_signed = false;
    uint32_t elem = 0;    // vector/array/pointer element
    uint32_t count = 0;   // vector width
    uint32_t length_id = 0;  // OpTypeArray length constant
    std::vector<uint32_t> members;
    uint32_t coop_component = 0;
    uint32_t coop_scope_id = 0;
    uint32_t coop_rows_id = 0;
    uint32_t coop_cols_id = 0;
    uint32_t coop_use_id = 0;
    uint32_t coop_rows = 0;
    uint32_t coop_cols = 0;
    uint32_t coop_use = 0;
    // OpTypeImage attributes (the sampled-image and storage-image subset).
    uint32_t image_dim = 0;
    uint32_t image_depth = 0;
    uint32_t image_arrayed = 0;
    uint32_t image_ms = 0;
    uint32_t image_sampled = 0;
    uint32_t image_format = 0;
};

struct Constant {
    uint32_t type = 0;
    std::vector<uint32_t> words;
    bool composite = false;
};

struct Decoration {
    bool has_binding = false, has_set = false, has_builtin = false;
    bool has_location = false, has_stride = false, block = false;
    bool has_flat = false, has_noperspective = false, has_centroid = false,
         has_sample = false;
    uint32_t binding = 0, set = 0, builtin = 0, array_stride = 0;
    uint32_t location = 0;
    std::map<uint32_t, uint32_t> member_offsets;
    std::map<uint32_t, uint32_t> member_builtins;
};

struct Variable {
    uint32_t type = 0;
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

// A scalar SSA value, or a scalarised vector (components in `comps`).
struct Emitted {
    std::string ty;
    std::string text;
    bool integer_constant = false;
    int64_t integer = 0;
    bool uniform = true;
    bool coop = false;
    uint32_t coop_tile = 0;
    uint32_t coop_type = 0;
    // Opaque sampled-image handle (a loaded sampler2D / texture2D variable).
    // `tex_desc` is the constant-bank offset of the TEX descriptor the ICD
    // fills; it is emitted as an immediate into the texture intrinsics.
    bool sampled_image = false;
    bool image_only = false;  // OpTypeImage (texelFetch) instead of sampler2D
    uint32_t tex_desc = 0;
    // Opaque storage-image handle (`layout(rgba8) uniform image2D`): the
    // constant-bank byte offset of the storage-image descriptor.
    bool storage_image = false;
    uint32_t storage_desc = 0;
    std::vector<Emitted> comps;

    bool is_vector() const { return !comps.empty(); }
    uint32_t count() const {
        return is_vector() ? static_cast<uint32_t>(comps.size()) : 1;
    }
    const Emitted& comp(uint32_t i) const {
        return is_vector() ? comps[i] : *this;
    }
};

// A pointer being chased through OpAccessChain.  `llvm` is the current base
// SSA pointer; `const_offset` accumulates struct/vector offsets and `dyn`
// accumulates a dynamic byte offset for the cooperative-matrix intrinsics,
// which address memory explicitly instead of through a GEP.
struct Ptr {
    enum class Space {
        Function,
        Storage,
        Push,
        Shared,
        StageIn,
        StageOut,
        InputBuiltin,
        Coop,
        SampledImage,
        StorageImage,
    } space = Space::Function;
    uint32_t cur_type = 0;
    uint32_t storage = 0;
    uint32_t var_id = 0;
    std::string llvm;
    std::string dyn;
    int64_t const_offset = 0;
    uint32_t builtin = 0;
    uint32_t component = 0;
    uint32_t coop_tile = 0;
    uint32_t tex_desc = 0;
    uint32_t storage_desc = 0;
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
        if (!parse(&r.error)) return r;
        if (!prepare(&r.error)) return r;
        if (!emit(&r.error)) return r;
        r.ok = true;
        r.ir = os_.str();
        r.bindings = bindings_;
        r.local_size[0] = local_size_[0];
        r.local_size[1] = local_size_[1];
        r.local_size[2] = local_size_[2];
        r.entry_name = entry_name_;
        r.smem_bytes = smem_bytes_;
        if (graphics_) {
            r.graphics.stage = exec_model_ == ExecutionModelVertex
                                   ? GraphicsInfo::Vertex
                                   : GraphicsInfo::Fragment;
            r.graphics.input_stride = graphics_in_stride_;
            r.graphics.output_stride = graphics_out_stride_;
            r.graphics.input_locations.assign(input_locations_.begin(),
                                              input_locations_.end());
            r.graphics.output_locations.assign(output_locations_.begin(),
                                               output_locations_.end());
            r.graphics.flat_input_locations.assign(
                flat_input_locations_.begin(), flat_input_locations_.end());
            r.graphics.noperspective_input_locations.assign(
                noperspective_input_locations_.begin(),
                noperspective_input_locations_.end());
            r.graphics.has_position = has_position_;
            r.graphics.push_constant_bytes = push_bytes_;
            r.graphics.has_discard = has_discard_;
        }
        return r;
    }

private:
    static bool fail(std::string* error, const std::string& msg) {
        *error = msg;
        return false;
    }

    // ----- parsing ---------------------------------------------------------
    bool parse(std::string* error) {
        if (!words_ || nwords_ < 5) {
            return fail(error, "SPIR-V blob is too small");
        }
        if (words_[0] != kSpvMagic) return fail(error, "bad SPIR-V magic");
        size_t i = 5;
        while (i < nwords_) {
            const uint32_t w = words_[i];
            const uint16_t op = static_cast<uint16_t>(w & 0xFFFF);
            const uint16_t wc = static_cast<uint16_t>(w >> 16);
            if (wc == 0 || i + wc > nwords_)
                return fail(error, "malformed SPIR-V instruction stream");
            std::vector<uint32_t> args(words_ + i + 1, words_ + i + wc);
            if (!handle_instruction(op, args, error)) return false;
            i += wc;
        }
        if (in_function_) return fail(error, "SPIR-V function is not terminated");
        if (!saw_entry_) return fail(error, "shader has no entry point");
        return true;
    }

    bool handle_instruction(uint16_t op, const std::vector<uint32_t>& a,
                            std::string* error) {
        switch (op) {
            case OpCapability: {
                if (a.empty()) return fail(error, "malformed OpCapability");
                if (a[0] == 6)
                    return fail(error,
                                "SPIR-V capability Kernel is not supported by "
                                "the Aurora shader front-end");
                return true;
            }
            case OpMemoryModel:
                return true;
            case OpEntryPoint: {
                if (a.size() < 3) return fail(error, "malformed OpEntryPoint");
                const uint32_t model = a[0];
                if (model != ExecutionModelGLCompute &&
                    model != ExecutionModelVertex &&
                    model != ExecutionModelFragment) {
                    return fail(error,
                                "execution model " + std::to_string(model) +
                                    " is not supported (GLCompute, Vertex and "
                                    "Fragment only)");
                }
                if (saw_entry_)
                    return fail(error, "multiple OpEntryPoint declarations");
                saw_entry_ = true;
                exec_model_ = model;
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
                if (a[1] == 17 || a[1] == 38) {
                    if (a.size() < 5)
                        return fail(error, "malformed LocalSize execution mode");
                    local_size_[0] = a[2];
                    local_size_[1] = a[3];
                    local_size_[2] = a[4];
                    return true;
                }
                if (a[1] == 7 || a[1] == 8) return true;  // OriginUpperLeft
                return fail(error, "unsupported execution mode " +
                                       std::to_string(a[1]));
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
            case OpModuleProcessed:
                return true;
            case OpExtInstImport: {
                if (a.empty()) return fail(error, "malformed OpExtInstImport");
                size_t pos = 1;
                const std::string name = decode_string(a, &pos);
                ext_imports_[a[0]] = name;
                if (name != "GLSL.std.450")
                    return fail(error, "unsupported extended-instruction set '" +
                                           name + "'");
                return true;
            }
            case OpExtInst:
                return append(op, a);
            case OpTypeVoid:
            case OpTypeBool:
            case OpTypeInt:
            case OpTypeFloat:
            case OpTypeVector:
            case OpTypeRuntimeArray:
            case OpTypeArray:
            case OpTypeStruct:
            case OpTypePointer:
            case OpTypeFunction:
            case OpTypeCooperativeMatrixKHR:
                return handle_type(op, a, error);
            case OpTypeMatrix:
                return fail(error,
                            "matrix types are not supported (copy the rows "
                            "as vectors, like the cube demo)");
            case OpTypeImage:
            case OpTypeSampler:
            case OpTypeSampledImage:
                return handle_type(op, a, error);
            case OpTypeOpaque:
                return fail(error,
                            "opaque SPIR-V types are not supported");
            case OpConstant:
            case OpConstantTrue:
            case OpConstantFalse:
            case OpConstantComposite:
            case OpConstantNull:
                return handle_constant(op, a, error);
            case OpSpecConstant:
            case OpSpecConstantTrue:
            case OpSpecConstantFalse:
            case OpSpecConstantComposite:
            case OpSpecConstantOp:
                return fail(error,
                            "specialization constants are not supported");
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
                            "supported");
            case OpFunctionEnd:
                if (!in_function_) return fail(error, "stray OpFunctionEnd");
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
            default:
                if (!in_function_) return true;
                return append(op, a);
        }
    }

    bool append(uint16_t op, const std::vector<uint32_t>& args) {
        if (fn_.blocks.empty()) return false;
        Insn i;
        i.op = op;
        i.args = args;
        fn_.blocks.back().insns.push_back(std::move(i));
        return true;
    }

    bool handle_type(uint16_t op, const std::vector<uint32_t>& a,
                     std::string* error) {
        if (a.empty()) return fail(error, "type instruction without result id");
        const uint32_t id = a[0];
        Type t;
        switch (op) {
            case OpTypeVoid: t.kind = Type::Void; break;
            case OpTypeBool: t.kind = Type::Bool; break;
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
                t.length_id = a[2];
                break;
            case OpTypeStruct:
                t.kind = Type::Struct;
                if (a.size() < 2) return fail(error, "malformed OpTypeStruct");
                t.members.assign(a.begin() + 1, a.end());
                break;
            case OpTypePointer:
                if (a.size() < 3) return fail(error, "malformed OpTypePointer");
                t.kind = Type::Pointer;
                t.width = a[1];
                t.elem = a[2];
                break;
            case OpTypeFunction:
                t.kind = Type::Function;
                t.elem = a.size() > 1 ? a[1] : 0;
                break;
            case OpTypeImage:
                if (a.size() < 7) return fail(error, "malformed OpTypeImage");
                t.kind = Type::Image;
                t.elem = a[1];
                t.image_dim = a[2];
                t.image_depth = a[3];
                t.image_arrayed = a[4];
                t.image_ms = a[5];
                t.image_sampled = a[6];
                t.image_format = a.size() > 7 ? a[7] : 0;
                break;
            case OpTypeSampler:
                t.kind = Type::Sampler;
                break;
            case OpTypeSampledImage:
                if (a.size() < 2)
                    return fail(error, "malformed OpTypeSampledImage");
                t.kind = Type::SampledImage;
                t.elem = a[1];
                break;
            case OpTypeCooperativeMatrixKHR:
                if (a.size() < 6)
                    return fail(error,
                                "malformed OpTypeCooperativeMatrixKHR");
                t.kind = Type::Coop;
                t.coop_component = a[1];
                t.coop_scope_id = a[2];
                t.coop_rows_id = a[3];
                t.coop_cols_id = a[4];
                t.coop_use_id = a[5];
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
            case DecBufferBlock: d.block = true; break;
            case DecArrayStride:
                d.has_stride = true;
                d.array_stride = a.size() >= 3 ? a[2] : 0;
                break;
            case DecBuiltIn:
                d.has_builtin = true;
                d.builtin = a.size() >= 3 ? a[2] : 0;
                break;
            case DecLocation:
                d.has_location = true;
                d.location = a.size() >= 3 ? a[2] : 0;
                break;
            case DecFlat:
                d.has_flat = true;
                break;
            case DecNoPerspective:
                d.has_noperspective = true;
                break;
            case DecCentroid:
                d.has_centroid = true;
                break;
            case DecSample:
                d.has_sample = true;
                break;
            case DecBinding:
                d.has_binding = true;
                d.binding = a.size() >= 3 ? a[2] : 0;
                break;
            case DecDescriptorSet:
                d.has_set = true;
                d.set = a.size() >= 3 ? a[2] : 0;
                break;
            default: break;
        }
        return true;
    }

    // ----- type helpers ----------------------------------------------------
    const Type* type_of(uint32_t id) const {
        auto it = types_.find(id);
        return it == types_.end() ? nullptr : &it->second;
    }
    bool constant_u32(uint32_t id, uint32_t* out) const {
        auto it = constants_.find(id);
        if (it == constants_.end() || it->second.words.empty()) return false;
        *out = it->second.words[0];
        return true;
    }
    uint32_t array_stride(uint32_t type_id) const {
        auto dit = decorations_.find(type_id);
        if (dit != decorations_.end() && dit->second.has_stride &&
            dit->second.array_stride)
            return dit->second.array_stride;
        const Type* t = type_of(type_id);
        if (!t) return 0;
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray)
            return size_bytes(t->elem);
        return 0;
    }
    uint32_t size_bytes(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        if (!t) return 0;
        switch (t->kind) {
            case Type::Bool: return 1;
            case Type::Int:
            case Type::Float: return t->width / 8;
            case Type::Vector: return t->count * size_bytes(t->elem);
            case Type::Array: {
                auto it = array_lengths_.find(type_id);
                const uint32_t n = it == array_lengths_.end() ? 0 : it->second;
                return n * array_stride(type_id);
            }
            case Type::RuntimeArray: return array_stride(type_id);
            case Type::Struct: {
                uint32_t total = 0;
                for (size_t m = 0; m < t->members.size(); ++m) {
                    uint32_t off = 0;
                    auto dit = decorations_.find(type_id);
                    const uint32_t mi = static_cast<uint32_t>(m);
                    if (dit != decorations_.end() &&
                        dit->second.member_offsets.count(mi))
                        off = dit->second.member_offsets.at(mi);
                    else
                        off = total;
                    const uint32_t sz = size_bytes(t->members[m]);
                    const uint32_t align = sz >= 16 ? 16 : (sz == 0 ? 1 : sz);
                    uint32_t next = off + sz;
                    if (m + 1 < t->members.size())
                        next = (next + align - 1) & ~(align - 1);
                    total = std::max(total, next);
                }
                return total;
            }
            case Type::Pointer: return 8;
            default: return 0;
        }
    }

    static std::string llvm_scalar(const Type& t) {
        if (t.kind == Type::Bool) return "i1";
        if (t.kind == Type::Int) {
            switch (t.width) {
                case 8: return "i8";
                case 16: return "i16";
                case 32: return "i32";
                case 64: return "i64";
                default: return "";
            }
        }
        if (t.kind == Type::Float) {
            switch (t.width) {
                case 16: return "half";
                case 32: return "float";
                case 64: return "double";
                default: return "";
            }
        }
        return "";
    }

    // IR type used to carry a SPIR-V scalar.  Sub-word integers are promoted
    // to i32 (AISA has no 8/16-bit ALU); half is carried as raw i16 bits.
    std::string promoted_ty(const Type& t) const {
        if (t.kind == Type::Bool) return "i1";
        if (t.kind == Type::Int && t.width < 32) return "i32";
        if (t.kind == Type::Float && t.width == 16) return "i16";
        return llvm_scalar(t);
    }

    static uint32_t align_of(const std::string& ty) {
        if (ty == "i64" || ty == "double") return 8;
        if (ty == "i8" || ty == "i16") return 2;
        if (ty == "ptr") return 8;
        return 4;
    }

    std::string new_tmp() { return "%g" + std::to_string(temp_++); }
    void emit_line(const std::string& text) { os_ << "  " << text << "\n"; }
    std::string tmp_expr(const std::string& expr) {
        const std::string t = new_tmp();
        os_ << "  " << t << " = " << expr << "\n";
        return t;
    }
    bool emit_temp(const std::string& ty, const std::string& expr,
                   bool uniform, Emitted* out) {
        out->ty = ty;
        out->uniform = uniform;
        out->text = tmp_expr(expr);
        return true;
    }
    bool emit_value(uint32_t id, const std::string& ty,
                    const std::string& expr, bool uniform, Emitted* out) {
        Emitted e;
        e.ty = ty;
        e.uniform = uniform;
        e.text = "%v" + std::to_string(id);
        values_[id] = e;
        if (out) *out = e;
        emit_line(e.text + " = " + expr);
        return true;
    }

    // ----- preparation -----------------------------------------------------
    bool prepare(std::string* error) {
        const Type* rt = type_of(fn_.return_type);
        if (!rt || rt->kind != Type::Void)
            return fail(error, "the entry point must return void");
        if (fn_.id != entry_id_)
            return fail(error, "OpEntryPoint does not name the module's "
                               "function");
        graphics_ = exec_model_ != ExecutionModelGLCompute;
        // Resolve OpTypeArray lengths first (needed by size_bytes).
        for (const auto& kv : types_) {
            if (kv.second.kind != Type::Array) continue;
            uint32_t n = 0;
            if (!constant_u32(kv.second.length_id, &n))
                return fail(error, "OpTypeArray length is not a constant");
            array_lengths_[kv.first] = n;
        }
        if (!resolve_coop_types(error)) return false;
        if (!assign_bindings(error)) return false;

        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer)
                return fail(error, "variable has a non-pointer type");
            const Type* pt = type_of(vt->elem);
            if (!pt) return fail(error, "variable has an unknown pointee type");
            const std::string label =
                v.name.empty() ? std::to_string(kv.first) : v.name;
            const Decoration* dec = nullptr;
            auto dit = decorations_.find(kv.first);
            if (dit != decorations_.end()) dec = &dit->second;
            switch (v.storage) {
                case StorageStorageBuffer:
                    if (graphics_)
                        return fail(error,
                                    "graphics shaders cannot use storage "
                                    "buffers");
                    if (!dec || !dec->has_binding || !dec->has_set)
                        return fail(error,
                                    "storage buffer variable '" + label +
                                        "' is missing DescriptorSet/Binding");
                    break;
                case StorageUniform:
                    return fail(error,
                                "uniform blocks are not supported; use a "
                                "storage buffer");
                case StorageUniformConstant: {
                    if (pt->kind == Type::Sampler)
                        return fail(error,
                                    "separate sampler objects are not "
                                    "supported; declare a combined "
                                    "`sampler2D`");
                    if (pt->kind != Type::SampledImage &&
                        pt->kind != Type::Image)
                        return fail(error, "UniformConstant variable '" +
                                               label +
                                               "' is not a sampled image");
                    if (pt->kind == Type::Image &&
                        pt->image_sampled == 2) {
                        // Storage image (declared in assign_bindings; format
                        // and dimensionality are checked there).
                        if (storage_slots_.find(kv.first) ==
                            storage_slots_.end())
                            return fail(error,
                                        "storage image '" + label +
                                            "' is missing a descriptor slot");
                        break;
                    }
                    if (pt->kind == Type::Image) {
                        if (pt->image_dim != 1 || pt->image_depth != 0 ||
                            pt->image_arrayed != 0 || pt->image_ms != 0 ||
                            pt->image_sampled != 1)
                            return fail(error,
                                        "image '" + label +
                                            "' is outside the sampled 2D "
                                            "RGBA8 subset");
                    } else {
                        const Type* it = type_of(pt->elem);
                        if (!it || it->kind != Type::Image)
                            return fail(error,
                                        "sampled image '" + label +
                                            "' has a bad image type");
                        if (it->image_dim != 1 || it->image_depth != 0 ||
                            it->image_arrayed != 0 || it->image_ms != 0 ||
                            it->image_sampled != 1)
                            return fail(error,
                                        "sampled image '" + label +
                                            "' is outside the sampled 2D "
                                            "RGBA8 subset");
                    }
                    if (texture_slots_.find(kv.first) ==
                        texture_slots_.end())
                        return fail(error, "sampled image '" + label +
                                               "' is missing a descriptor "
                                               "slot");
                    break;
                }
                case StoragePushConstant: {
                    if (push_var_ != 0)
                        return fail(error, "multiple push-constant blocks");
                    push_var_ = kv.first;
                    push_bytes_ = std::max(push_bytes_, size_bytes(vt->elem));
                    break;
                }
                case StorageWorkgroup: {
                    if (graphics_)
                        return fail(error,
                                    "graphics shaders cannot use workgroup "
                                    "memory");
                    const uint32_t bytes = size_bytes(vt->elem);
                    if (bytes == 0)
                        return fail(error, "workgroup variable '" + label +
                                               "' has an unsized type");
                    smem_bytes_ = (smem_bytes_ + 15) & ~15u;
                    workgroup_offsets_[kv.first] = smem_bytes_;
                    smem_bytes_ += bytes;
                    break;
                }
                case StorageInput:
                    if (!prepare_input(kv.first, pt, dec, label, error))
                        return false;
                    break;
                case StorageOutput:
                    if (!graphics_)
                        return fail(error,
                                    "output variables are not valid in compute "
                                    "shaders");
                    if (!prepare_output(kv.first, v, vt->elem, pt, dec, label,
                                        error))
                        return false;
                    break;
                case StoragePrivate:
                case StorageFunction:
                    break;
                default:
                    return fail(error, "storage class " +
                                           std::to_string(v.storage) +
                                           " of variable '" + label +
                                           "' is not supported");
            }
        }
        for (const auto& kv : function_vars_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) return fail(error, "function variable has a bad type");
            if (pt->kind == Type::Vector)
                return fail(error,
                            "vector function variables are not supported");
            if (pt->kind != Type::Coop && size_bytes(vt->elem) == 0)
                return fail(error, "function variable has an unsized type");
        }
        if (graphics_) {
            for (const Block& b : fn_.blocks)
                for (const Insn& ins : b.insns)
                    if (ins.op == OpKill ||
                        ins.op == OpDemoteToHelperInvocation)
                        has_discard_ = true;
            if (!finalize_graphics(error)) return false;
        } else if (local_size_[0] * local_size_[1] * local_size_[2] == 0) {
            return fail(error, "LocalSize must be non-zero");
        }
        if (has_coop_) {
            if (local_size_[0] != 32)
                return fail(error,
                            "cooperative matrix lowering requires "
                            "local_size_x = 32 (one subgroup per workgroup)");
            if (local_size_[1] != 1)
                return fail(error,
                            "cooperative matrix lowering requires "
                            "local_size_y = 1");
        }
        return true;
    }

    bool resolve_coop_types(std::string* error) {
        for (auto& kv : types_) {
            Type& t = kv.second;
            if (t.kind != Type::Coop) continue;
            has_coop_ = true;
            uint32_t scope = 0, rows = 0, cols = 0, use = 0;
            if (!constant_u32(t.coop_scope_id, &scope) ||
                !constant_u32(t.coop_rows_id, &rows) ||
                !constant_u32(t.coop_cols_id, &cols) ||
                !constant_u32(t.coop_use_id, &use))
                return fail(error,
                            "cooperative matrix type has non-constant shape "
                            "operands");
            t.coop_rows = rows;
            t.coop_cols = cols;
            t.coop_use = use;
            if (scope != 3)
                return fail(error,
                            "cooperative matrix Scope must be Subgroup(3)");
            if (rows != 16 || cols != 16)
                return fail(error,
                            "unsupported cooperative matrix shape " +
                                std::to_string(rows) + "x" +
                                std::to_string(cols) +
                                " (the AISA MMA lowering supports 16x16x16)");
            const Type* comp = type_of(t.coop_component);
            if (!comp || (comp->kind != Type::Int && comp->kind != Type::Float))
                return fail(error,
                            "cooperative matrix component type is not scalar");
            if (comp->width != 8 && comp->width != 16 && comp->width != 32)
                return fail(error,
                            "cooperative matrix component width " +
                                std::to_string(comp->width) +
                                " is not supported");
            if (use == 0 || use == 1) {
                if (!((comp->kind == Type::Int && comp->width == 8) ||
                      (comp->kind == Type::Float && comp->width == 16)))
                    return fail(error,
                                "cooperative matrix input component width " +
                                    std::to_string(comp->width) +
                                    " is not supported (INT8 or FP16 only)");
            } else if (use == 2) {
                if (!((comp->kind == Type::Int && comp->width == 32) ||
                      (comp->kind == Type::Float && comp->width == 32)))
                    return fail(error,
                                "cooperative matrix accumulator component "
                                "width " +
                                    std::to_string(comp->width) +
                                    " is not supported (INT32 or FP32 only)");
            } else {
                return fail(error, "unknown cooperative matrix use " +
                                       std::to_string(use));
            }
        }
        return true;
    }

    bool assign_bindings(std::string* error) {
        struct D {
            uint32_t set, binding, id;
            aurora::BindingSlot::Kind kind;
        };
        std::vector<D> descs;
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            aurora::BindingSlot::Kind kind = aurora::BindingSlot::Kind::Buffer;
            if (v.storage == StorageUniformConstant) {
                const Type* vt = type_of(v.type);
                const Type* pt =
                    vt && vt->kind == Type::Pointer ? type_of(vt->elem)
                                                    : nullptr;
                if (!pt)
                    return fail(error, "sampled-image variable has a bad "
                                       "type");
                if (pt->kind == Type::Sampler)
                    return fail(error,
                                "separate sampler objects are not supported; "
                                "declare a combined `sampler2D`");
                if (pt->kind == Type::SampledImage) {
                    kind = aurora::BindingSlot::Kind::SampledImage;
                } else if (pt->kind == Type::Image) {
                    if (pt->image_sampled == 2) {
                        // G5 storage image: one 2D layer, no MS, no array.
                        // The only implemented texel format is RGBA8; the
                        // SPIR-V Unknown format is mapped to RGBA8 because the
                        // ICD only creates RGBA8 storage images.
                        if (pt->image_dim != 1 || pt->image_depth != 0 ||
                            pt->image_arrayed != 0 || pt->image_ms != 0)
                            return fail(
                                error,
                                "storage image '" + v.name +
                                    "' must be a non-arrayed, non-MS 2D image");
                        if (pt->image_format != 0 && pt->image_format != 4)
                            return fail(
                                error,
                                "storage image '" + v.name + "' format " +
                                    std::to_string(pt->image_format) +
                                    " is not supported (declare "
                                    "`layout(rgba8) uniform image2D`; only "
                                    "RGBA8_UNORM is implemented)");
                        const Type* st = type_of(pt->elem);
                        if (!st || st->kind != Type::Float || st->width != 32)
                            return fail(
                                error,
                                "storage image '" + v.name +
                                    "' must have a 32-bit float sampled type "
                                    "(RGBA8 uses `image2D`, not `uimage2D`/"
                                    "`iimage2D`)");
                        kind = aurora::BindingSlot::Kind::StorageImage;
                    } else {
                        kind = aurora::BindingSlot::Kind::SampledImage;
                    }
                } else {
                    return fail(error,
                                "UniformConstant variable is not an image");
                }
            } else if (v.storage != StorageStorageBuffer &&
                       v.storage != StorageUniform) {
                continue;
            }
            auto dit = decorations_.find(kv.first);
            if (dit == decorations_.end() || !dit->second.has_binding ||
                !dit->second.has_set)
                return fail(error, "descriptor variable '" + v.name +
                                       "' is missing DescriptorSet/Binding");
            descs.push_back({dit->second.set, dit->second.binding, kv.first,
                             kind});
        }
        std::sort(descs.begin(), descs.end(), [](const D& a, const D& b) {
            if (a.set != b.set) return a.set < b.set;
            return a.binding < b.binding;
        });
        for (size_t i = 0; i < descs.size(); ++i) {
            BindingSlot slot;
            slot.set = descs[i].set;
            slot.binding = descs[i].binding;
            slot.kind = descs[i].kind;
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
            if (descs[i].kind == aurora::BindingSlot::Kind::SampledImage)
                texture_slots_[descs[i].id] = abi::texture_descriptor_offset(
                    slot.const_bank_offset);
            else if (descs[i].kind ==
                     aurora::BindingSlot::Kind::StorageImage)
                storage_slots_[descs[i].id] =
                    abi::storage_image_descriptor_offset(
                        slot.const_bank_offset);
            else
                buffer_slots_[descs[i].id] = slot.const_bank_offset;
        }
        return true;
    }

    bool check_stage_vector(const Type* pt, const std::string& what,
                            const std::string& label, std::string* error) {
        if (pt->kind == Type::Int || pt->kind == Type::Float) {
            if (pt->width != 32)
                return fail(error, what + " '" + label +
                                       "' must be 32-bit");
            return true;
        }
        if (pt->kind != Type::Vector || pt->count < 1 || pt->count > 4)
            return fail(error, what + " '" + label +
                                   "' must be a scalar or 1-4 component "
                                   "vector");
        const Type* elem = type_of(pt->elem);
        const bool ok_float =
            elem && elem->kind == Type::Float && elem->width == 32;
        const bool ok_int =
            elem && elem->kind == Type::Int && elem->width == 32;
        if (!ok_float && !ok_int)
            return fail(error, what + " '" + label +
                                   "' must have 32-bit float or integer "
                                   "components");
        return true;
    }

    bool stage_is_int(const Type* pt) const {
        if (!pt) return false;
        if (pt->kind == Type::Int) return true;
        if (pt->kind == Type::Vector) {
            const Type* e = type_of(pt->elem);
            return e && e->kind == Type::Int;
        }
        return false;
    }

    bool prepare_input(uint32_t id, const Type* pt, const Decoration* dec,
                       const std::string& label, std::string* error) {
        if (dec && dec->has_builtin) {
            const uint32_t builtin = dec->builtin;
            if (builtin == BuiltInGlobalInvocationId ||
                builtin == BuiltInLocalInvocationId ||
                builtin == BuiltInWorkgroupId ||
                builtin == BuiltInNumWorkGroups) {
                if (graphics_)
                    return fail(error, "compute builtin " +
                                           std::to_string(builtin) +
                                           " used in a graphics stage");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInVertexIndex) {
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                "VertexIndex is a vertex-stage builtin");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInFragCoord ||
                builtin == BuiltInFrontFacing) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "FragCoord/FrontFacing are fragment-stage "
                                "builtins");
                input_builtins_[id] = builtin;
                return true;
            }
            return fail(error, "unsupported input builtin " +
                                   std::to_string(builtin) + " on '" + label +
                                   "'");
        }
        if (!graphics_)
            return fail(error, "input variable '" + label +
                                   "' has no BuiltIn decoration");
        if (!dec || !dec->has_location)
            return fail(error, "graphics input '" + label +
                                   "' is missing a Location decoration");
        if (!check_stage_vector(pt, "graphics input", label, error))
            return false;
        if (dec->location >= 16)
            return fail(error, "graphics input location " +
                                   std::to_string(dec->location) +
                                   " is outside the 0..15 subset");
        if (exec_model_ == ExecutionModelFragment) {
            if (stage_is_int(pt) && !dec->has_flat)
                return fail(error, "integer fragment input '" + label +
                                       "' must use a flat interpolation "
                                       "qualifier");
            if (dec->has_flat)
                flat_input_locations_.insert(dec->location);
            if (dec->has_noperspective)
                noperspective_input_locations_.insert(dec->location);
        }
        input_locations_.insert(dec->location);
        max_in_location_ = std::max(max_in_location_, dec->location);
        return true;
    }

    bool prepare_output(uint32_t id, const Variable& v, uint32_t vt_pointee,
                        const Type* pt, const Decoration* dec,
                        const std::string& label, std::string* error) {
        (void)id;
        (void)v;
        if (pt->kind == Type::Struct) {
            if (exec_model_ != ExecutionModelVertex)
                return fail(error, "fragment outputs must be "
                                   "location-decorated vectors, not structs");
            auto sdit = decorations_.find(vt_pointee);
            const bool has_position =
                sdit != decorations_.end() &&
                sdit->second.member_builtins.count(0) != 0 &&
                sdit->second.member_builtins.at(0) == BuiltInPosition;
            if (!has_position)
                return fail(error, "vertex output structs must carry "
                                   "gl_Position (BuiltIn Position) at member 0");
            if (has_position_)
                return fail(error, "multiple gl_Position outputs");
            has_position_ = true;
            return true;
        }
        if (!dec || !dec->has_location)
            return fail(error, "graphics output '" + label +
                                   "' is missing a Location decoration");
        if (!check_stage_vector(pt, "graphics output", label, error))
            return false;
        if (exec_model_ == ExecutionModelFragment &&
            (dec->location != 0 || pt->count != 4))
            return fail(error, "fragment outputs support only location 0 as a "
                               "vec4 colour");
        if (dec->location >= 16)
            return fail(error, "graphics output location " +
                                   std::to_string(dec->location) +
                                   " is outside the 0..15 subset");
        output_locations_.insert(dec->location);
        max_out_location_ = std::max(max_out_location_, dec->location);
        return true;
    }

    bool finalize_graphics(std::string* error) {
        if (exec_model_ == ExecutionModelVertex) {
            if (!has_position_)
                return fail(error, "vertex shader must write gl_Position");
            graphics_in_stride_ =
                input_locations_.empty() ? 0 : 16 * (max_in_location_ + 1);
            graphics_out_stride_ =
                16 + 16 * (output_locations_.empty() ? 0
                                                    : max_out_location_ + 1);
        } else {
            graphics_in_stride_ =
                32 + 16 * (input_locations_.empty()
                               ? 0
                               : max_in_location_ + 1);
            graphics_out_stride_ = has_discard_ ? 32 : 16;
        }
        local_size_[0] = opts_.graphics_block;
        local_size_[1] = 1;
        local_size_[2] = 1;
        return true;
    }

    // ----- LLVM IR emission ------------------------------------------------
    bool emit(std::string* error) {
        os_ << "; Aurora SPIR-V -> LLVM IR front-end\n";
        os_ << "; entry point: " << entry_name_ << "\n";
        for (const char* decl : {
                 "declare i32 @aurora.global_id_x()",
                 "declare i32 @aurora.global_id_y()",
                 "declare i32 @aurora.global_id_z()",
                 "declare i32 @aurora.local_id_x()",
                 "declare i32 @aurora.local_id_y()",
                 "declare i32 @aurora.local_id_z()",
                 "declare i32 @aurora.workgroup_id_x()",
                 "declare i32 @aurora.workgroup_id_y()",
                 "declare i32 @aurora.workgroup_id_z()",
                 "declare i32 @aurora.num_workgroups_x()",
                 "declare i32 @aurora.num_workgroups_y()",
                 "declare i32 @aurora.num_workgroups_z()",
                 "declare i32 @aurora.vertex_index()",
                 "declare i32 @aurora.push_i32(i32)",
                 "declare float @aurora.push_f32(i32)",
                 "declare ptr @aurora.buffer(i32)",
                 "declare ptr @aurora.shared(i32)",
                 "declare ptr @aurora.stage_in(i32)",
                 "declare ptr @aurora.stage_out(i32)",
                 "declare void @aurora.barrier()",
                 "declare void @aurora.discard()",
                 "declare float @aurora.f16_to_f32(i16)",
                 "declare i16 @aurora.f32_to_f16(float)",
                 "declare i32 @aurora.dot_i8(i32, i32)",
                 "declare i32 @aurora.dot_u8(i32, i32)",
                 "declare i32 @aurora.dot_i8_sat(i32, i32, i32)",
                 "declare i32 @aurora.dot_u8_sat(i32, i32, i32)",
                 "declare i32 @aurora.dot_i8x4(i32, i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.dot_u8x4(i32, i32, i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.coop_fill(i32, i32)",
                 "declare void @aurora.coop_copy(i32, i32)",
                 "declare void @aurora.coop_load(i32, i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.coop_store(i32, i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.coop_muladd(i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_sample(i32, float, float, i32)",
                 "declare float @aurora.texture_fetch(i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load(i32, i32, i32)",
                 "declare void @aurora.storage_image_store(i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_dim(i32, i32)",
                 "declare float @aurora.fabs(float)",
                 "declare float @aurora.fsqrt(float)",
                 "declare float @aurora.fmin(float, float)",
                 "declare float @aurora.fmax(float, float)",
                 "declare float @aurora.ftrunc(float)",
                 "declare float @aurora.ffloor(float)",
                 "declare float @aurora.fceil(float)",
                 "declare float @aurora.ffract(float)",
                 "declare i32 @aurora.iabs(i32)",
                 "declare i32 @aurora.imin(i32, i32)",
                 "declare i32 @aurora.imax(i32, i32)",
                 "declare i32 @aurora.umin(i32, i32)",
                 "declare i32 @aurora.umax(i32, i32)",
                 "declare i32 @aurora.atomic_i32(ptr, i32, i32, i32, i32, i32, i32)",
             }) {
            os_ << decl << "\n";
        }
        os_ << "\n";
        os_ << "define void @main() {\n";
        bool first = true;
        for (const Block& b : fn_.blocks) {
            os_ << "bb" << b.id << ":\n";
            if (first) {
                if (!emit_entry_prologue(error)) return false;
                first = false;
            }
            for (const Insn& ins : b.insns) {
                if (ins.op == OpVariable) continue;
                if (!lower_insn(ins, error)) return false;
                if (produces_result(ins.op) && ins.args.size() > 1)
                    alias_forward_result(ins.args[1]);
            }
        }
        for (const std::string& block : switch_blocks_) os_ << block;
        os_ << "}\n";
        return true;
    }

    bool emit_entry_prologue(std::string* error) {
        for (const auto& kv : function_vars_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) return fail(error, "function variable has a bad type");
            if (pt->kind == Type::Coop) {
                const uint32_t tile = alloc_coop_tile();
                coop_var_tiles_[kv.first] = tile;
                uint32_t bits = 0;
                if (v.initializer) {
                    auto cit = constants_.find(v.initializer);
                    if (cit != constants_.end() && !cit->second.words.empty()) {
                        const uint32_t first = cit->second.words[0];
                        auto sub = constants_.find(first);
                        bits = (cit->second.composite && sub != constants_.end() &&
                                !sub->second.words.empty())
                                   ? sub->second.words[0]
                                   : first;
                    }
                }
                emit_line("call void @aurora.coop_fill(i32 " +
                          std::to_string(tile) + ", i32 " +
                          std::to_string(bits) + ")");
                continue;
            }
            const std::string ty = promoted_ty(*pt);
            if (ty.empty() || ty == "ptr")
                return fail(error, "unsupported function variable type");
            const std::string name = "%var" + std::to_string(kv.first);
            alloca_names_[kv.first] = name;
            os_ << "  " << name << " = alloca " << ty << ", align "
                << align_of(ty) << "\n";
            os_ << "  store " << ty << " " << zero_literal(ty) << ", ptr "
                << name << ", align " << align_of(ty) << "\n";
        }
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) continue;
            Ptr p;
            p.var_id = kv.first;
            p.cur_type = vt->elem;
            p.storage = v.storage;
            switch (v.storage) {
                case StorageStorageBuffer:
                    // The descriptor base is materialised lazily at first use
                    // so long straight-line shaders with many buffers do not
                    // keep every 64-bit descriptor pair live at once.
                    p.space = Ptr::Space::Storage;
                    break;
                case StorageUniformConstant: {
                    // The sampler/image handle is not a memory pointer: it is
                    // the constant-bank offset resolved at OpLoad.  Storage
                    // images use their own descriptor table.
                    auto sit = storage_slots_.find(kv.first);
                    if (sit != storage_slots_.end()) {
                        p.space = Ptr::Space::StorageImage;
                        p.storage_desc = sit->second;
                    } else {
                        p.space = Ptr::Space::SampledImage;
                        p.tex_desc = texture_slots_.at(kv.first);
                    }
                    break;
                }
                case StorageWorkgroup:
                    p.space = Ptr::Space::Shared;
                    p.llvm = tmp_expr(
                        "call ptr @aurora.shared(i32 " +
                        std::to_string(workgroup_offsets_.at(kv.first)) + ")");
                    break;
                case StoragePushConstant:
                    p.space = Ptr::Space::Push;
                    break;
                case StoragePrivate: {
                    p.space = Ptr::Space::Function;
                    const std::string ty = promoted_ty(*pt);
                    if (ty.empty() || ty == "ptr")
                        return fail(error,
                                    "unsupported private variable type");
                    const std::string name =
                        "%priv" + std::to_string(kv.first);
                    alloca_names_[kv.first] = name;
                    os_ << "  " << name << " = alloca " << ty << ", align "
                        << align_of(ty) << "\n";
                    os_ << "  store " << ty << " " << zero_literal(ty)
                        << ", ptr " << name << ", align " << align_of(ty)
                        << "\n";
                    p.llvm = name;
                    break;
                }
                case StorageInput:
                    if (input_builtins_.count(kv.first)) {
                        const uint32_t b = input_builtins_.at(kv.first);
                        if (b == BuiltInFragCoord) {
                            // FragCoord reads the fragment record header:
                            // x/y are integer pixel coordinates at 0/4,
                            // depth and 1/w are floats at 8/12.
                            p.space = Ptr::Space::StageIn;
                            p.builtin = b;
                            p.llvm = tmp_expr(
                                "call ptr @aurora.stage_in(i32 0)");
                        } else {
                            p.space = Ptr::Space::InputBuiltin;
                            p.builtin = b;
                        }
                    } else {
                        p.space = Ptr::Space::StageIn;
                        const Decoration& d = decorations_.at(kv.first);
                        const uint32_t base =
                            exec_model_ == ExecutionModelVertex
                                ? 16 * d.location
                                : 32 + 16 * d.location;
                        p.llvm = tmp_expr("call ptr @aurora.stage_in(i32 " +
                                          std::to_string(base) + ")");
                    }
                    break;
                case StorageOutput: {
                    p.space = Ptr::Space::StageOut;
                    uint32_t base = 0;
                    if (pt->kind != Type::Struct) {
                        const Decoration& d = decorations_.at(kv.first);
                        base = exec_model_ == ExecutionModelVertex
                                   ? 16 + 16 * d.location
                                   : 0;
                    }
                    p.llvm = tmp_expr("call ptr @aurora.stage_out(i32 " +
                                      std::to_string(base) + ")");
                    break;
                }
                default:
                    continue;
            }
            ptrs_[kv.first] = p;
        }
        for (const auto& kv : function_vars_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) return fail(error, "function variable has a bad type");
            Ptr p;
            p.var_id = kv.first;
            p.cur_type = vt->elem;
            if (pt->kind == Type::Coop) {
                p.space = Ptr::Space::Coop;
                p.coop_tile = coop_var_tiles_.at(kv.first);
            } else {
                p.space = Ptr::Space::Function;
                p.llvm = alloca_names_.at(kv.first);
            }
            ptrs_[kv.first] = p;
        }
        return true;
    }

    static std::string zero_literal(const std::string& ty) {
        if (ty == "float") return "0.000000e+00";
        if (ty == "double") return "0.000000e+00";
        return "0";
    }

    static bool produces_result(uint16_t op) {
        switch (op) {
            case OpUndef:
            case OpLoad:
            case OpAccessChain:
            case OpInBoundsAccessChain:
            case OpCopyObject:
            case OpCompositeConstruct:
            case OpCompositeExtract:
            case OpVectorShuffle:
            case OpSelect:
            case OpIAdd: case OpFAdd: case OpISub: case OpFSub:
            case OpIMul: case OpFMul: case OpUDiv: case OpSDiv:
            case OpFDiv: case OpUMod: case OpSRem: case OpSMod:
            case OpFRem: case OpShiftLeftLogical:
            case OpShiftRightLogical: case OpShiftRightArithmetic:
            case OpBitwiseAnd: case OpBitwiseOr: case OpBitwiseXor:
            case OpLogicalAnd: case OpLogicalOr: case OpLogicalNot:
            case OpLogicalEqual: case OpLogicalNotEqual:
            case OpIEqual: case OpINotEqual:
            case OpUGreaterThan: case OpSGreaterThan:
            case OpUGreaterThanEqual: case OpSGreaterThanEqual:
            case OpULessThan: case OpSLessThan:
            case OpULessThanEqual: case OpSLessThanEqual:
            case OpFOrdEqual: case OpFOrdNotEqual: case OpFOrdLessThan:
            case OpFOrdGreaterThan: case OpFOrdLessThanEqual:
            case OpFOrdGreaterThanEqual:
            case OpNot: case OpSNegate: case OpFNegate:
            case OpConvertFToU: case OpConvertFToS:
            case OpConvertSToF: case OpConvertUToF:
            case OpBitcast: case OpFConvert: case OpSConvert: case OpUConvert:
            case OpPhi:
            case OpSDot: case OpUDot: case OpSUDot:
            case OpSDotAccSat: case OpUDotAccSat: case OpSUDotAccSat:
            case OpCooperativeMatrixLoadKHR:
            case OpCooperativeMatrixMulAddKHR:
            case OpCooperativeMatrixLengthKHR:
            case OpImageRead:
            case OpImageQuerySize:
                return true;
            default:
                return false;
        }
    }

    // A phi may textually precede the value defined on its backedge.  When
    // such a value is later emitted under an internal %g name, give it the
    // canonical %v<id> name the phi already references.
    void alias_forward_result(uint32_t id) {
        if (!forward_ids_.count(id)) return;
        auto it = values_.find(id);
        if (it == values_.end()) return;
        Emitted& e = it->second;
        if (e.coop || e.is_vector()) return;
        if (e.text.size() < 2 || e.text[0] != '%' || e.text[1] != 'g') return;
        const std::string alias = "%v" + std::to_string(id);
        if (e.ty == "float")
            emit_line(alias + " = fadd float " + e.text + ", 0.0");
        else if (e.ty == "i16" || e.ty == "i32" || e.ty == "i64")
            emit_line(alias + " = add " + e.ty + " " + e.text + ", 0");
        else
            return;
        e.text = alias;
    }

    uint32_t alloc_coop_tile() {
        // One 32-bit shared slot per matrix element: a 16x16 tile is 1 KiB.
        smem_bytes_ = (smem_bytes_ + 15) & ~15u;
        const uint32_t tile = smem_bytes_;
        smem_bytes_ += 16 * 16 * 4;
        return tile;
    }

    // ----- operands and constants -----------------------------------------
    // Format a float as an LLVM textual constant.  LLVM 18 requires the
    // decimal to round-trip to the exact binary32 value, so print enough
    // digits (%.9e is insufficient for values such as 1/255) and make sure
    // the result reads as a floating constant ("1" would be an integer
    // literal).
    static std::string float_literal_bits(uint32_t bits) {
        float f;
        std::memcpy(&f, &bits, 4);
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17g", static_cast<double>(f));
        std::string s(buf);
        if (s.find('.') == std::string::npos &&
            s.find('e') == std::string::npos &&
            s.find('E') == std::string::npos)
            s += ".0";
        return s;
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
        const Constant& c = cit->second;
        const Type* t = type_of(c.type);
        if (!t) return fail(error, "constant has an unknown type");
        Emitted e;
        if (t->kind == Type::Coop) {
            auto tile_it = coop_const_tiles_.find(id);
            if (tile_it == coop_const_tiles_.end()) {
                const uint32_t tile = alloc_coop_tile();
                uint32_t bits = 0;
                if (!c.words.empty()) {
                    const uint32_t first = c.words[0];
                    auto sub = constants_.find(first);
                    bits = (sub != constants_.end() && !sub->second.words.empty())
                               ? sub->second.words[0]
                               : first;
                }
                emit_line("call void @aurora.coop_fill(i32 " +
                          std::to_string(tile) + ", i32 " +
                          std::to_string(bits) + ")");
                coop_const_tiles_[id] = tile;
                tile_it = coop_const_tiles_.find(id);
            }
            e.coop = true;
            e.coop_tile = tile_it->second;
            e.coop_type = c.type;
            e.uniform = false;
            *out = e;
            return true;
        }
        if (c.composite) {
            if (t->kind == Type::Vector) {
                e.ty = llvm_scalar(*type_of(t->elem));
                for (uint32_t word : c.words) {
                    Emitted ce;
                    if (!operand(word, &ce, error)) return false;
                    e.comps.push_back(ce);
                    e.uniform = e.uniform && ce.uniform;
                }
                if (e.comps.size() != t->count)
                    return fail(error, "vector constant component count "
                                       "mismatch");
                *out = e;
                return true;
            }
            return fail(error, "composite constant is not a vector");
        }
        if (t->kind == Type::Float) {
            if (t->width == 16) {
                e.ty = "i16";
                e.text = std::to_string(c.words[0] & 0xFFFFu);
                e.integer_constant = true;
                e.integer = c.words[0] & 0xFFFFu;
            } else {
                e.ty = llvm_scalar(*t);
                e.text = float_literal_bits(c.words[0]);
            }
            *out = e;
            return true;
        }
        if (t->kind == Type::Int || t->kind == Type::Bool) {
            e.ty = promoted_ty(*t);
            e.integer_constant = true;
            int64_t v = static_cast<int32_t>(c.words[0]);
            if (t->kind == Type::Bool) v = c.words[0] & 1;
            if (t->width == 64 && c.words.size() >= 2) {
                uint64_t wide = c.words[0] |
                                (static_cast<uint64_t>(c.words[1]) << 32);
                int64_t sv; std::memcpy(&sv, &wide, 8); v = sv;
            }
            e.integer = v;
            e.text = std::to_string(v);
            *out = e;
            return true;
        }
        return fail(error, "constant of unsupported kind in operand position");
    }

    // ----- pointer chasing -------------------------------------------------
    void ensure_base(Ptr* p) {
        if (!p->llvm.empty()) return;
        if (p->space == Ptr::Space::Storage) {
            auto it = buffer_slots_.find(p->var_id);
            if (it != buffer_slots_.end())
                p->llvm = tmp_expr("call ptr @aurora.buffer(i32 " +
                                   std::to_string(it->second) + ")");
        }
    }

    void flush_ptr(Ptr* p) {
        if (p->const_offset == 0 || p->llvm.empty()) return;
        const std::string t = new_tmp();
        os_ << "  " << t << " = getelementptr i8, ptr " << p->llvm << ", i64 "
            << p->const_offset << "\n";
        p->llvm = t;
        p->const_offset = 0;
    }

    bool append_dynamic_index(Ptr* p, uint32_t index_id,
                              uint32_t stride, std::string* error) {
        Emitted idx;
        if (!operand(index_id, &idx, error)) return false;
        if (idx.is_vector() || (idx.ty != "i32" && idx.ty != "i64"))
            return fail(error, "dynamic index must be a 32/64-bit integer");
        const std::string scaled =
            stride == 1
                ? idx.text
                : tmp_expr("mul " + idx.ty + " " + idx.text + ", " +
                           std::to_string(stride));
        if (p->dyn.empty()) {
            p->dyn = scaled;
        } else {
            p->dyn = tmp_expr("add " + idx.ty + " " + p->dyn + ", " + scaled);
        }
        flush_ptr(p);
        const std::string t = new_tmp();
        os_ << "  " << t << " = getelementptr i8, ptr " << p->llvm << ", "
            << idx.ty << " " << scaled << "\n";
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
        p.dyn.clear();
        ensure_base(&p);
        for (size_t k = 3; k < ins.args.size(); ++k) {
            const uint32_t idx_id = ins.args[k];
            const Type* cur = type_of(p.cur_type);
            if (!cur) return fail(error, "access chain has unknown type");
            if (cur->kind == Type::Struct) {
                uint32_t member = 0;
                if (!constant_u32(idx_id, &member))
                    return fail(error,
                                "struct access-chain index must be constant");
                uint32_t off = 0;
                auto dit = decorations_.find(p.cur_type);
                if (dit != decorations_.end() &&
                    dit->second.member_offsets.count(member))
                    off = dit->second.member_offsets.at(member);
                else
                    for (uint32_t m = 0; m < member && m < cur->members.size();
                         ++m) {
                        const uint32_t sz = size_bytes(cur->members[m]);
                        const uint32_t align = sz >= 16 || sz == 0 ? 16 : sz;
                        off += sz;
                        off = (off + align - 1) & ~(align - 1);
                    }
                p.const_offset += off;
                p.cur_type = cur->members.at(member);
                continue;
            }
            if (cur->kind == Type::Array || cur->kind == Type::RuntimeArray) {
                const uint32_t stride = array_stride(p.cur_type);
                if (stride == 0)
                    return fail(error, "array element has unknown stride");
                uint32_t idx = 0;
                if (constant_u32(idx_id, &idx))
                    p.const_offset += static_cast<int64_t>(idx) * stride;
                else if (!append_dynamic_index(&p, idx_id, stride, error))
                    return false;
                p.cur_type = cur->elem;
                continue;
            }
            if (cur->kind == Type::Vector) {
                uint32_t idx = 0;
                if (!constant_u32(idx_id, &idx))
                    return fail(error,
                                "dynamic vector component indexing is not "
                                "supported");
                if (idx >= cur->count)
                    return fail(error, "vector component out of range");
                if (p.space == Ptr::Space::InputBuiltin)
                    p.component = idx;
                else
                    p.const_offset +=
                        static_cast<int64_t>(idx) * size_bytes(cur->elem);
                p.cur_type = cur->elem;
                continue;
            }
            return fail(error, "access chain descends into unsupported type");
        }
        ptrs_[ptr_id] = p;
        return true;
    }

    // ----- builtins --------------------------------------------------------
    bool builtin_fn(uint32_t builtin, uint32_t component, std::string* fn,
                    std::string* error) {
        static const char* axis[3] = {"x", "y", "z"};
        if (component > 2)
            return fail(error, "builtin component out of range");
        switch (builtin) {
            case BuiltInGlobalInvocationId:
                *fn = std::string("aurora.global_id_") + axis[component];
                return true;
            case BuiltInLocalInvocationId:
                *fn = std::string("aurora.local_id_") + axis[component];
                return true;
            case BuiltInWorkgroupId:
                *fn = std::string("aurora.workgroup_id_") + axis[component];
                return true;
            case BuiltInNumWorkGroups:
                *fn = std::string("aurora.num_workgroups_") + axis[component];
                return true;
            case BuiltInVertexIndex:
                if (component != 0)
                    return fail(error, "VertexIndex is scalar");
                *fn = "aurora.vertex_index";
                return true;
            default:
                return fail(error, "unsupported builtin " +
                                       std::to_string(builtin));
        }
    }

    // ----- loads and stores ------------------------------------------------
    bool load(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed OpLoad");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t ptr_id = ins.args[2];
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end()) return fail(error, "OpLoad from non-pointer");
        Ptr p = pit->second;
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "OpLoad has an unknown type");
        if (p.space == Ptr::Space::Coop) {
            Emitted e;
            e.coop = true;
            e.coop_tile = p.coop_tile;
            e.coop_type = result_type;
            e.uniform = false;
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::SampledImage) {
            if (rt->kind != Type::SampledImage && rt->kind != Type::Image)
                return fail(error,
                            "OpLoad of a sampled image must produce an image "
                            "type");
            Emitted e;
            e.sampled_image = true;
            e.image_only = rt->kind == Type::Image;
            e.tex_desc = p.tex_desc;
            e.uniform = true;
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::StorageImage) {
            if (rt->kind != Type::Image)
                return fail(error,
                            "OpLoad of a storage image must produce an image "
                            "type");
            Emitted e;
            e.storage_image = true;
            e.storage_desc = p.storage_desc;
            e.uniform = true;
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::Push) {
            if (rt->kind == Type::Vector) {
                Emitted v;
                v.ty = llvm_scalar(*type_of(rt->elem));
                for (uint32_t c = 0; c < rt->count; ++c) {
                    Emitted ce;
                    if (!load_push_scalar(rt->elem,
                                          p.const_offset + 4 * c, &ce, error))
                        return false;
                    v.comps.push_back(ce);
                }
                values_[result_id] = v;
                return true;
            }
            Emitted e;
            if (!load_push_scalar(result_type, p.const_offset, &e, error))
                return false;
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::StageIn &&
            p.builtin == BuiltInFragCoord) {
            auto frag_component = [&](uint32_t c, Emitted* out) -> bool {
                const std::string sp = tmp_expr(
                    "call ptr @aurora.stage_in(i32 " +
                    std::to_string(4 * c) + ")");
                if (c < 2) {
                    const std::string iv =
                        tmp_expr("load i32, ptr " + sp + ", align 4");
                    const std::string fv =
                        tmp_expr("sitofp i32 " + iv + " to float");
                    out->ty = "float";
                    out->uniform = false;
                    out->text = tmp_expr("fadd float " + fv +
                                         ", 5.000000e-01");
                } else {
                    out->ty = "float";
                    out->uniform = false;
                    out->text =
                        tmp_expr("load float, ptr " + sp + ", align 4");
                }
                return true;
            };
            if (rt->kind == Type::Vector) {
                Emitted v;
                v.ty = "float";
                for (uint32_t c = 0; c < rt->count && c < 4; ++c) {
                    Emitted ce;
                    if (!frag_component(c, &ce)) return false;
                    v.comps.push_back(ce);
                }
                values_[result_id] = v;
                return true;
            }
            Emitted e;
            const uint32_t c = static_cast<uint32_t>(p.const_offset / 4);
            if (c > 3) return fail(error, "FragCoord component out of range");
            if (!frag_component(c, &e)) return false;
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::InputBuiltin) {
            if (p.builtin == BuiltInFrontFacing) {
                if (rt->kind != Type::Bool)
                    return fail(error,
                                "FrontFacing must load as a bool");
                const std::string sp =
                    tmp_expr("call ptr @aurora.stage_in(i32 16)");
                const std::string raw =
                    tmp_expr("load i32, ptr " + sp + ", align 4");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr("icmp ne i32 " + raw + ", 0");
                values_[result_id] = e;
                return true;
            }
            if (rt->kind == Type::Vector) {
                if (p.component != 0)
                    return fail(error, "builtin vector component already "
                                       "selected");
                Emitted v;
                v.ty = "i32";
                for (uint32_t c = 0; c < rt->count; ++c) {
                    std::string fn;
                    if (!builtin_fn(p.builtin, c, &fn, error)) return false;
                    Emitted e;
                    if (!emit_temp("i32", "call i32 @" + fn + "()", false, &e))
                        return false;
                    v.comps.push_back(e);
                }
                values_[result_id] = v;
                return true;
            }
            std::string fn;
            if (!builtin_fn(p.builtin, p.component, &fn, error)) return false;
            Emitted e;
            if (!emit_temp("i32", "call i32 @" + fn + "()", false, &e))
                return false;
            values_[result_id] = e;
            return true;
        }
        if (rt->kind == Type::Vector) {
            if (p.space == Ptr::Space::Function)
                return fail(error, "vector function variables are not "
                                   "supported");
            Emitted v;
            v.ty = llvm_scalar(*type_of(rt->elem));
            for (uint32_t c = 0; c < rt->count; ++c) {
                Ptr q = p;
                q.const_offset +=
                    static_cast<int64_t>(c) * size_bytes(rt->elem);
                Emitted ce;
                if (!load_scalar(q, rt->elem, &ce, error)) return false;
                v.comps.push_back(ce);
                v.uniform = v.uniform && ce.uniform;
            }
            values_[result_id] = v;
            return true;
        }
        Emitted e;
        if (!load_scalar(p, result_type, &e, error)) return false;
        values_[result_id] = e;
        return true;
    }

    bool load_push_scalar(uint32_t type_id, int64_t offset, Emitted* out,
                          std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "push constant has an unknown type");
        if (t->kind == Type::Float && t->width == 32)
            return emit_temp("float",
                             "call float @aurora.push_f32(i32 " +
                                 std::to_string(offset) + ")",
                             true, out);
        if (t->kind == Type::Int && t->width == 32)
            return emit_temp("i32",
                             "call i32 @aurora.push_i32(i32 " +
                                 std::to_string(offset) + ")",
                             true, out);
        return fail(error, "push constants must be 32-bit int/float members");
    }

    bool load_scalar(const Ptr& p, uint32_t type_id, Emitted* out,
                     std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "load has an unknown type");
        Ptr q = p;
        ensure_base(&q);
        flush_ptr(&q);
        if (q.llvm.empty())
            return fail(error, "load from a pointer with no base");
        const std::string irty = promoted_ty(*t);
        if (irty.empty()) return fail(error, "unsupported load type");
        const std::string name = new_tmp();
        if (t->kind == Type::Int && t->width < 32) {
            const std::string raw_ty = llvm_scalar(*t);
            os_ << "  " << name << " = load " << raw_ty << ", ptr " << q.llvm
                << ", align " << align_of(raw_ty) << "\n";
            const std::string ext = t->is_signed ? "sext " : "zext ";
            Emitted e;
            e.ty = "i32";
            e.uniform = false;
            e.text = new_tmp();
            os_ << "  " << e.text << " = " << ext << raw_ty << " " << name
                << " to i32\n";
            *out = e;
            return true;
        }
        if (t->kind == Type::Float && t->width == 16) {
            os_ << "  " << name << " = load i16, ptr " << q.llvm
                << ", align 2\n";
        } else {
            os_ << "  " << name << " = load " << irty << ", ptr " << q.llvm
                << ", align " << align_of(irty) << "\n";
        }
        Emitted e;
        e.ty = irty;
        e.uniform = p.space == Ptr::Space::Push;
        e.text = name;
        *out = e;
        return true;
    }

    bool store(const Insn& ins, std::string* error) {
        if (ins.args.size() < 2) return fail(error, "malformed OpStore");
        const uint32_t ptr_id = ins.args[0];
        const uint32_t value_id = ins.args[1];
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end()) return fail(error, "OpStore to non-pointer");
        Ptr p = pit->second;
        Emitted v;
        if (!operand(value_id, &v, error)) return false;
        if (p.space == Ptr::Space::Push || p.space == Ptr::Space::InputBuiltin)
            return fail(error, "store to a read-only storage class");
        if (p.space == Ptr::Space::Coop) {
            if (!v.coop)
                return fail(error,
                            "store of a non-matrix to a matrix variable");
            emit_line("call void @aurora.coop_copy(i32 " +
                      std::to_string(p.coop_tile) + ", i32 " +
                      std::to_string(v.coop_tile) + ")");
            return true;
        }
        if (v.is_vector()) {
            const Type* vt = type_of(p.cur_type);
            if (!vt || vt->kind != Type::Vector)
                return fail(error, "vector value stored to a non-vector");
            if (v.count() != vt->count)
                return fail(error, "vector store width mismatch");
            for (uint32_t c = 0; c < v.count(); ++c) {
                Ptr q = p;
                q.const_offset +=
                    static_cast<int64_t>(c) * size_bytes(vt->elem);
                if (!store_scalar(q, vt->elem, v.comp(c), error)) return false;
            }
            return true;
        }
        return store_scalar(p, p.cur_type, v, error);
    }

    bool store_scalar(const Ptr& p, uint32_t type_id, const Emitted& v,
                      std::string* error) {
        Ptr q = p;
        ensure_base(&q);
        flush_ptr(&q);
        if (q.llvm.empty())
            return fail(error, "store to a pointer with no base");
        const Type* t = type_of(type_id);
        if (t && t->kind == Type::Int && t->width == 8) {
            const std::string tmp =
                tmp_expr("trunc i32 " + v.text + " to i8");
            emit_line("store i8 " + tmp + ", ptr " + q.llvm + ", align 1");
            return true;
        }
        if (t && t->kind == Type::Int && t->width == 16) {
            const std::string tmp =
                tmp_expr("trunc i32 " + v.text + " to i16");
            emit_line("store i16 " + tmp + ", ptr " + q.llvm + ", align 2");
            return true;
        }
        if (t && t->kind == Type::Float && t->width == 16) {
            emit_line("store i16 " + v.text + ", ptr " + q.llvm + ", align 2");
            return true;
        }
        if (v.ty == "i32" || v.ty == "float" || v.ty == "i64") {
            emit_line("store " + v.ty + " " + v.text + ", ptr " + q.llvm +
                      ", align " + std::to_string(align_of(v.ty)));
            return true;
        }
        return fail(error, "unsupported store value type " + v.ty);
    }

    // ----- 32-bit integer atomics ------------------------------------------
    //
    // StorageBuffer and Workgroup pointers are lowered to the AISA v1
    // ATOM/ATOMS word (sequentially consistent at device scope).  Only 32-bit
    // integer atomics are accepted: the RTL implements 32-bit U32/S32 only and
    // faults on every other width, so a 64-bit or floating-point atomic must
    // fail here rather than be scalarised.
    bool atomic(const Insn& ins, std::string* error) {
        const uint16_t op = ins.op;
        bool cas = false;
        uint32_t selector = 0;
        bool is_signed = false;
        switch (op) {
            case OpAtomicIAdd: selector = 0; break;  // atom::ADD
            case OpAtomicISub: selector = 0; break;  // ADD of the negated value
            case OpAtomicSMin: selector = 1; is_signed = true; break;
            case OpAtomicUMin: selector = 1; break;
            case OpAtomicSMax: selector = 2; is_signed = true; break;
            case OpAtomicUMax: selector = 2; break;
            case OpAtomicAnd: selector = 3; break;
            case OpAtomicOr: selector = 4; break;
            case OpAtomicXor: selector = 5; break;
            case OpAtomicExchange: selector = 6; break;
            case OpAtomicCompareExchange: selector = 7; cas = true; break;
            default:
                return fail(error,
                            "SPIR-V atomic opcode " + std::to_string(op) +
                                " is not supported (32-bit OpAtomicIAdd, ISub, "
                                "SMin, UMin, SMax, UMax, And, Or, Xor, "
                                "Exchange and CompareExchange only)");
        }
        const size_t expected = cas ? 8 : 6;
        if (ins.args.size() != expected)
            return fail(error, "malformed atomic instruction (expected " +
                                   std::to_string(expected) + " operands)");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t ptr_id = ins.args[2];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Int)
            return fail(error,
                        "atomic result type must be a 32-bit integer (only "
                        "32-bit integer atomics are supported)");
        if (rt->width != 32)
            return fail(error,
                        std::to_string(rt->width) +
                            "-bit atomics are not supported: the AISA RTL "
                            "implements only 32-bit ATOM/ATOMS (64/16/8-bit "
                            "atomics are rejected, never scalarised)");
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end())
            return fail(error, "atomic operand is not a pointer");
        Ptr p = pit->second;
        if (p.space != Ptr::Space::Storage && p.space != Ptr::Space::Shared)
            return fail(error,
                        "atomics require a StorageBuffer or Workgroup pointer "
                        "(uniform/push-constant/stage pointers are read-only "
                        "or not addressable)");
        const Type* pt = type_of(p.cur_type);
        if (!pt || pt->kind != Type::Int)
            return fail(error,
                        "atomic pointer element must be a 32-bit integer");
        if (pt->width != 32)
            return fail(error,
                        "atomic pointer element width " +
                            std::to_string(pt->width) +
                            " is not supported (32-bit only)");
        if (p.const_offset % 4 != 0)
            return fail(error,
                        "atomic address is not 4-byte aligned (constant offset " +
                            std::to_string(p.const_offset) + ")");
        uint32_t scope = 0;
        if (!constant_u32(ins.args[3], &scope))
            return fail(error, "atomic memory scope must be a constant");
        if (scope != ScopeDevice && scope != ScopeWorkgroup &&
            scope != ScopeSubgroup && scope != ScopeInvocation)
            return fail(error,
                        "atomic scope " + std::to_string(scope) +
                            " is not supported (Device, Workgroup, Subgroup "
                            "and Invocation are subsumed by the device-scope "
                            "AISA atomic; CrossDevice/QueueFamily are not)");
        auto check_semantics = [&](uint32_t id, uint32_t* sem_out) -> bool {
            uint32_t sem = 0;
            if (!constant_u32(id, &sem))
                return fail(error, "atomic memory semantics must be a "
                                   "constant");
            if ((sem & ~kSemanticsOrderMask) != 0)
                return fail(error,
                            "atomic memory semantics " + std::to_string(sem) +
                                " use flags outside Acquire/Release/"
                                "AcquireRelease/SequentiallyConsistent");
            *sem_out = sem;
            return true;
        };
        uint32_t semantics = 0;
        if (!check_semantics(ins.args[4], &semantics)) return false;
        if (cas) {
            uint32_t unequal = 0;
            if (!check_semantics(ins.args[5], &unequal)) return false;
        }
        const uint32_t value_id = ins.args[cas ? 6 : 5];
        Emitted value;
        if (!operand(value_id, &value, error)) return false;
        if (value.is_vector() || value.ty != "i32")
            return fail(error,
                        "atomic operand must be a scalar 32-bit integer");
        std::string value_text = value.text;
        if (op == OpAtomicISub) {
            // No AISA atomic subtract: ADD the two's-complement negation,
            // which is exact modulo 2^32.
            value_text = tmp_expr("sub i32 0, " + value_text);
        }
        std::string compare_text = "0";
        if (cas) {
            Emitted cmp;
            if (!operand(ins.args[7], &cmp, error)) return false;
            if (cmp.is_vector() || cmp.ty != "i32")
                return fail(error,
                            "atomic compare value must be a scalar 32-bit "
                            "integer");
            compare_text = cmp.text;
        }
        Ptr q = p;
        ensure_base(&q);
        flush_ptr(&q);
        if (q.llvm.empty())
            return fail(error, "atomic pointer has no base");
        const std::string typ = is_signed ? "5" : "4";  // TYP_S32 / TYP_U32
        const std::string call =
            "call i32 @aurora.atomic_i32(ptr " + q.llvm + ", i32 " +
            value_text + ", i32 " + compare_text + ", i32 " +
            std::to_string(selector) + ", i32 " + typ + ", i32 " +
            std::to_string(scope) + ", i32 " + std::to_string(semantics) +
            ")";
        Emitted e;
        e.ty = "i32";
        e.uniform = false;
        e.text = tmp_expr(call);
        values_[result_id] = e;
        return true;
    }

    // ----- arithmetic ------------------------------------------------------
    bool binary(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed binary op");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "binary op has an unknown type");
        if (rt->kind == Type::Vector) {
            Emitted out;
            out.ty = llvm_scalar(*type_of(rt->elem));
            out.uniform = a.uniform && b.uniform;
            for (uint32_t c = 0; c < rt->count; ++c) {
                Emitted ce;
                if (!binary_scalar(ins.op, rt->elem, a.comp(c), b.comp(c), &ce,
                                   error))
                    return false;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
        Emitted out;
        if (!binary_scalar(ins.op, result_type, a, b, &out, error)) return false;
        values_[result_id] = out;
        return true;
    }

    bool binary_scalar(uint16_t op, uint32_t type_id, const Emitted& a,
                       const Emitted& b, Emitted* out, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "binary result has an unknown type");
        if (t->kind == Type::Bool)
            return fail(error, "logical operations on bool values are not "
                               "supported (compare and branch instead)");
        if (t->kind == Type::Float && t->width == 16) {
            const std::string fa =
                tmp_expr("call float @aurora.f16_to_f32(i16 " + a.text + ")");
            const std::string fb =
                tmp_expr("call float @aurora.f16_to_f32(i16 " + b.text + ")");
            const char* fop = nullptr;
            switch (op) {
                case OpFAdd: fop = "fadd"; break;
                case OpFSub: fop = "fsub"; break;
                case OpFMul: fop = "fmul"; break;
                case OpFDiv: fop = "fdiv"; break;
                default: break;
            }
            if (!fop)
                return fail(error, "unsupported half arithmetic opcode " +
                                       std::to_string(op));
            const std::string r =
                tmp_expr(std::string(fop) + " float " + fa + ", " + fb);
            Emitted e;
            e.ty = "i16";
            e.text = tmp_expr("call i16 @aurora.f32_to_f16(float " + r + ")");
            e.uniform = a.uniform && b.uniform;
            *out = e;
            return true;
        }
        const char* iop = nullptr;
        const bool is_float = t->kind == Type::Float;
        switch (op) {
            case OpIAdd: iop = "add"; break;
            case OpISub: iop = "sub"; break;
            case OpIMul: iop = "mul"; break;
            case OpFAdd: iop = "fadd"; break;
            case OpFSub: iop = "fsub"; break;
            case OpFMul: iop = "fmul"; break;
            case OpFDiv: iop = "fdiv"; break;
            case OpShiftLeftLogical: iop = "shl"; break;
            case OpShiftRightLogical: iop = "lshr"; break;
            case OpShiftRightArithmetic: iop = "ashr"; break;
            case OpBitwiseAnd: iop = "and"; break;
            case OpBitwiseOr: iop = "or"; break;
            case OpBitwiseXor: iop = "xor"; break;
            case OpUDiv: case OpSDiv:
            case OpUMod: case OpSRem: case OpSMod: case OpFRem:
                return fail(error, "integer division/remainder has no AISA v1 "
                                   "instruction; rewrite the shader");
            default:
                return fail(error, "unsupported arithmetic opcode " +
                                       std::to_string(op));
        }
        if (is_float && t->width != 32)
            return fail(error, "only 32-bit float arithmetic is supported");
        const std::string ty = is_float ? "float" : "i32";
        const std::string text = tmp_expr(
            std::string(iop) + " " + ty + " " + a.text + ", " + b.text);
        Emitted e;
        e.ty = ty;
        e.text = text;
        e.uniform = a.uniform && b.uniform;
        if (!is_float && t->kind == Type::Int && t->width < 32) {
            const uint32_t width = t->width;
            const std::string shift = std::to_string(32 - width);
            const std::string sh = tmp_expr("shl i32 " + text + ", " + shift);
            if (t->is_signed) {
                e.text = tmp_expr("ashr i32 " + sh + ", " + shift);
            } else {
                e.text = tmp_expr("lshr i32 " + sh + ", " +
                                  std::to_string(32 - width));
            }
        }
        *out = e;
        return true;
    }

    bool comparison(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed comparison");
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        const char* pred = nullptr;
        bool is_float = false;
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
            case OpFOrdEqual: pred = "oeq"; is_float = true; break;
            case OpFOrdNotEqual: pred = "one"; is_float = true; break;
            case OpFOrdLessThan: pred = "olt"; is_float = true; break;
            case OpFOrdGreaterThan: pred = "ogt"; is_float = true; break;
            case OpFOrdLessThanEqual: pred = "ole"; is_float = true; break;
            case OpFOrdGreaterThanEqual: pred = "oge"; is_float = true; break;
            default:
                return fail(error, "unsupported comparison opcode " +
                                       std::to_string(ins.op));
        }
        if (a.is_vector() || b.is_vector())
            return fail(error, "vector comparisons are not supported");
        std::string at = a.text, bt = b.text;
        std::string aty = a.ty;
        if (is_float && aty == "i16") {
            at = tmp_expr("call float @aurora.f16_to_f32(i16 " + a.text + ")");
            bt = tmp_expr("call float @aurora.f16_to_f32(i16 " + b.text + ")");
            aty = "float";
        }
        const std::string expr =
            std::string(is_float ? "fcmp " : "icmp ") + pred + " " + aty +
            " " + at + ", " + bt;
        Emitted e;
        e.ty = "i1";
        e.uniform = a.uniform && b.uniform;
        return emit_value(result_id, "i1", expr, e.uniform, &e);
    }

    bool select(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5) return fail(error, "malformed OpSelect");
        Emitted c, a, b;
        if (!operand(ins.args[2], &c, error) ||
            !operand(ins.args[3], &a, error) ||
            !operand(ins.args[4], &b, error))
            return false;
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "select has an unknown type");
        Emitted out;
        if (rt->kind == Type::Vector) {
            out.ty = llvm_scalar(*type_of(rt->elem));
            for (uint32_t k = 0; k < rt->count; ++k) {
                Emitted ce;
                const Emitted& ck = c.is_vector() ? c.comp(k) : c;
                if (!select_scalar(ck, a.comp(k), b.comp(k), &ce, error))
                    return false;
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (!select_scalar(c, a, b, &out, error)) return false;
        values_[result_id] = out;
        return true;
    }

    bool select_scalar(const Emitted& c, const Emitted& a, const Emitted& b,
                       Emitted* out, std::string* error) {
        if (c.ty != "i1") return fail(error, "select condition must be i1");
        if (a.ty == "i16" && b.ty == "i16") {
            const std::string fa =
                tmp_expr("call float @aurora.f16_to_f32(i16 " + a.text + ")");
            const std::string fb =
                tmp_expr("call float @aurora.f16_to_f32(i16 " + b.text + ")");
            const std::string r = tmp_expr("select i1 " + c.text +
                                           ", float " + fa + ", float " + fb);
            out->ty = "i16";
            out->text =
                tmp_expr("call i16 @aurora.f32_to_f16(float " + r + ")");
            return true;
        }
        Emitted e;
        e.ty = a.ty;
        e.text = tmp_expr("select i1 " + c.text + ", " + a.ty + " " + a.text +
                          ", " + b.ty + " " + b.text);
        *out = e;
        return true;
    }

    bool convert(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed conversion");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "conversion result has an unknown type");
        if (rt->kind == Type::Vector) {
            Emitted out;
            out.ty = llvm_scalar(*type_of(rt->elem));
            for (uint32_t k = 0; k < rt->count; ++k) {
                Emitted ce;
                if (!convert_scalar(ins.op, rt->elem, a.comp(k), &ce, error))
                    return false;
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (rt->kind == Type::Coop)
            return fail(error, "cannot convert to a cooperative matrix type");
        Emitted out;
        if (!convert_scalar(ins.op, result_type, a, &out, error)) return false;
        values_[result_id] = out;
        return true;
    }

    bool convert_scalar(uint16_t op, uint32_t type_id, const Emitted& a,
                        Emitted* out, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "conversion result has an unknown type");
        out->uniform = a.uniform;
        switch (op) {
            case OpBitcast: {
                if (t->kind == Type::Float && t->width == 32 && a.ty == "i32") {
                    out->ty = "float";
                    out->text =
                        tmp_expr("bitcast i32 " + a.text + " to float");
                    return true;
                }
                if (t->kind == Type::Int && t->width == 32 &&
                    a.ty == "float") {
                    out->ty = "i32";
                    out->text =
                        tmp_expr("bitcast float " + a.text + " to i32");
                    return true;
                }
                out->ty = a.ty;
                out->text = tmp_expr("add " + a.ty + " " + a.text + ", 0");
                return true;
            }
            case OpSNegate:
                out->ty = "i32";
                out->text = tmp_expr("sub i32 0, " + a.text);
                return true;
            case OpFNegate:
                if (a.ty == "i16") {
                    out->ty = "i16";
                    out->text = tmp_expr("xor i16 " + a.text + ", 32768");
                } else {
                    out->ty = "float";
                    out->text = tmp_expr("fneg float " + a.text);
                }
                return true;
            case OpFConvert:
                if (a.ty == "i16" && t->kind == Type::Float &&
                    t->width == 32) {
                    out->ty = "float";
                    out->text = tmp_expr(
                        "call float @aurora.f16_to_f32(i16 " + a.text + ")");
                    return true;
                }
                if (a.ty == "float" && t->kind == Type::Float &&
                    t->width == 16) {
                    out->ty = "i16";
                    out->text = tmp_expr(
                        "call i16 @aurora.f32_to_f16(float " + a.text + ")");
                    return true;
                }
                if (a.ty == "float") {
                    out->ty = "float";
                    out->text = tmp_expr("fadd float " + a.text + ", 0.0");
                    return true;
                }
                return fail(error, "OpFConvert supports only 16<->32-bit "
                                   "float conversions");
            case OpConvertSToF:
            case OpConvertUToF:
                out->ty = "float";
                out->text = tmp_expr(
                    std::string(op == OpConvertSToF ? "sitofp" : "uitofp") +
                    " i32 " + a.text + " to float");
                return true;
            case OpConvertFToS:
            case OpConvertFToU:
                out->ty = "i32";
                out->text = tmp_expr(
                    std::string(op == OpConvertFToS ? "fptosi" : "fptoui") +
                    " float " + a.text + " to i32");
                return true;
            case OpSConvert:
            case OpUConvert:
                if (t->kind != Type::Int)
                    return fail(error, "SConvert/UConvert result must be "
                                       "integer");
                if (t->width <= 32) {
                    out->ty = "i32";
                    out->text = tmp_expr("add i32 " + a.text + ", 0");
                    return true;
                }
                out->ty = "i64";
                out->text = tmp_expr(
                    std::string(op == OpSConvert ? "sext" : "zext") + " i32 " +
                    a.text + " to i64");
                return true;
            default:
                return fail(error, "unsupported conversion opcode " +
                                       std::to_string(op));
        }
    }

    // ----- composite / dot / cooperative matrix ---------------------------
    bool composite_construct(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed CompositeConstruct");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Vector)
            return fail(error, "OpCompositeConstruct supports vectors only");
        Emitted out;
        out.ty = llvm_scalar(*type_of(rt->elem));
        for (size_t k = 2; k < ins.args.size(); ++k) {
            Emitted c;
            if (!operand(ins.args[k], &c, error)) return false;
            if (c.is_vector())
                for (const Emitted& part : c.comps) out.comps.push_back(part);
            else
                out.comps.push_back(c);
        }
        if (out.comps.size() != rt->count)
            return fail(error, "OpCompositeConstruct component count "
                               "mismatch");
        out.uniform = true;
        for (const Emitted& c : out.comps)
            out.uniform = out.uniform && c.uniform;
        values_[result_id] = out;
        return true;
    }

    bool composite_extract(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpCompositeExtract");
        const uint32_t result_id = ins.args[1];
        Emitted cur;
        if (!operand(ins.args[2], &cur, error)) return false;
        for (size_t k = 3; k < ins.args.size(); ++k) {
            const uint32_t idx = ins.args[k];
            if (!cur.is_vector())
                return fail(error,
                            "OpCompositeExtract path is not a vector");
            if (idx >= cur.comps.size())
                return fail(error, "composite extract index out of range");
            cur = cur.comps[idx];
        }
        values_[result_id] = cur;
        return true;
    }

    bool dot(const Insn& ins, bool signed_a, bool signed_b, bool acc,
             bool saturating, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed dot product");
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        Emitted c;
        if (acc) {
            if (ins.args.size() < 5)
                return fail(error, "saturating dot is missing the "
                                   "accumulator");
            if (!operand(ins.args[4], &c, error)) return false;
        }
        const uint32_t width = a.is_vector() ? a.count() : 0;
        if (width) {
            if (b.count() != width || width < 2 || width > 4)
                return fail(error, "dot-product vector widths must match "
                                   "(2..4 components)");
            if (acc && saturating)
                return fail(error, "saturating vector dot accumulators are "
                                   "not supported");
            std::string text = "call i32 @" +
                               std::string(signed_a ? "aurora.dot_i8x4"
                                                    : "aurora.dot_u8x4") +
                               "(";
            for (uint32_t k = 0; k < 8; ++k) {
                if (k) text += ", ";
                if (k < 4) {
                    text += "i32 " + (k < width ? a.comp(k).text : "0");
                } else {
                    const uint32_t j = k - 4;
                    text += "i32 " + (j < width ? b.comp(j).text : "0");
                }
            }
            text += ")";
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            return emit_value(result_id, "i32", text, false, &out);
        }
        if (signed_a != signed_b)
            return fail(error, "mixed-signedness packed dot products are not "
                               "supported");
        const char* fn = acc ? (signed_a ? "aurora.dot_i8_sat"
                                         : "aurora.dot_u8_sat")
                             : (signed_a ? "aurora.dot_i8" : "aurora.dot_u8");
        std::string text = "call i32 @" + std::string(fn) + "(i32 " + a.text +
                           ", i32 " + b.text;
        if (acc) text += ", i32 " + c.text;
        text += ")";
        Emitted out;
        out.ty = "i32";
        out.uniform = false;
        return emit_value(result_id, "i32", text, false, &out);
    }

    bool coop_length(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpCooperativeMatrixLengthKHR");
        const uint32_t result_id = ins.args[1];
        const Type* t = type_of(ins.args[2]);
        if (!t || t->kind != Type::Coop)
            return fail(error, "cooperative matrix length of a non-matrix");
        Emitted out;
        out.ty = "i32";
        out.integer_constant = true;
        out.integer = t->coop_rows * t->coop_cols / 32;
        out.text = std::to_string(out.integer);
        out.uniform = true;
        values_[result_id] = out;
        return true;
    }

    bool coop_pointer(const Ptr& p, uint32_t comp_width, int64_t* base,
                      std::string* dyn, std::string* slot, uint32_t* ebytes,
                      std::string* error) {
        if (p.space != Ptr::Space::Storage)
            return fail(error, "cooperative matrix load/store must point into "
                               "a storage buffer");
        auto sit = buffer_slots_.find(p.var_id);
        if (sit == buffer_slots_.end())
            return fail(error, "cooperative matrix pointer is missing a "
                               "storage-buffer binding");
        *slot = std::to_string(sit->second);
        *base = p.const_offset;
        *dyn = p.dyn.empty() ? "0" : p.dyn;
        *ebytes = comp_width / 8;
        return true;
    }

    bool coop_load(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpCooperativeMatrixLoadKHR");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* t = type_of(result_type);
        if (!t || t->kind != Type::Coop)
            return fail(error, "OpCooperativeMatrixLoadKHR result is not a "
                               "cooperative matrix type");
        uint32_t layout = 0, stride = 0;
        if (!constant_u32(ins.args[3], &layout))
            return fail(error, "cooperative matrix MemoryLayout must be a "
                               "32-bit constant");
        if (ins.args.size() < 5 || !constant_u32(ins.args[4], &stride))
            return fail(error, "cooperative matrix load requires a constant "
                               "Stride");
        if (ins.args.size() > 5 && ins.args[5] != 0)
            return fail(error, "cooperative matrix memory operands are not "
                               "supported");
        auto pit = ptrs_.find(ins.args[2]);
        if (pit == ptrs_.end())
            return fail(error, "cooperative matrix load pointer is not a "
                               "tracked storage pointer");
        const Type* comp = type_of(t->coop_component);
        int64_t base = 0;
        std::string dyn, slot;
        uint32_t ebytes = 0;
        if (!coop_pointer(pit->second, comp->width, &base, &dyn, &slot,
                          &ebytes, error))
            return false;
        const uint32_t tile = alloc_coop_tile();
        emit_line("call void @aurora.coop_load(i32 " + std::to_string(tile) +
                  ", i32 " + slot + ", i32 " + std::to_string(base) +
                  ", i32 " + dyn + ", i32 " + std::to_string(stride) +
                  ", i32 " + std::to_string(layout) + ", i32 " +
                  std::to_string(ebytes) + ")");
        Emitted e;
        e.coop = true;
        e.coop_tile = tile;
        e.coop_type = result_type;
        values_[result_id] = e;
        return true;
    }

    bool coop_store(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpCooperativeMatrixStoreKHR");
        uint32_t layout = 0, stride = 0;
        if (!constant_u32(ins.args[2], &layout))
            return fail(error, "cooperative matrix MemoryLayout must be a "
                               "32-bit constant");
        if (ins.args.size() < 4 || !constant_u32(ins.args[3], &stride))
            return fail(error, "cooperative matrix store requires a constant "
                               "Stride");
        if (ins.args.size() > 4 && ins.args[4] != 0)
            return fail(error, "cooperative matrix memory operands are not "
                               "supported");
        auto pit = ptrs_.find(ins.args[0]);
        if (pit == ptrs_.end())
            return fail(error, "cooperative matrix store pointer is not a "
                               "tracked storage pointer");
        Emitted obj;
        if (!operand(ins.args[1], &obj, error)) return false;
        if (!obj.coop)
            return fail(error, "cooperative matrix store object is not a "
                               "matrix value");
        const Type* t = type_of(obj.coop_type);
        if (!t) return fail(error, "cooperative matrix store has an unknown "
                                   "type");
        const Type* comp = type_of(t->coop_component);
        int64_t base = 0;
        std::string dyn, slot;
        uint32_t ebytes = 0;
        if (!coop_pointer(pit->second, comp->width, &base, &dyn, &slot,
                          &ebytes, error))
            return false;
        emit_line("call void @aurora.coop_store(i32 " + slot + ", i32 " +
                  std::to_string(base) + ", i32 " + dyn + ", i32 " +
                  std::to_string(stride) + ", i32 " + std::to_string(layout) +
                  ", i32 " + std::to_string(ebytes) + ", i32 " +
                  std::to_string(obj.coop_tile) + ")");
        return true;
    }

    bool coop_muladd(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5)
            return fail(error, "malformed OpCooperativeMatrixMulAddKHR");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted a, b, c;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error) ||
            !operand(ins.args[4], &c, error))
            return false;
        if (!a.coop || !b.coop || !c.coop)
            return fail(error, "cooperative matrix MulAdd operands must be "
                               "matrix values");
        const Type* rt = type_of(result_type);
        const Type* at = type_of(a.coop_type);
        const Type* bt = type_of(b.coop_type);
        const Type* ct = type_of(c.coop_type);
        if (!rt || !at || !bt || !ct || rt->kind != Type::Coop)
            return fail(error, "cooperative matrix MulAdd has unknown types");
        if (at->coop_rows != rt->coop_rows ||
            bt->coop_cols != rt->coop_cols ||
            ct->coop_rows != rt->coop_rows ||
            ct->coop_cols != rt->coop_cols)
            return fail(error, "cooperative matrix MulAdd shape mismatch");
        const Type* ac = type_of(at->coop_component);
        const Type* bc = type_of(bt->coop_component);
        const Type* cc = type_of(ct->coop_component);
        const bool integer = ac && ac->kind == Type::Int;
        if (!integer && (!cc || cc->width != 32))
            return fail(error, "MMA.M16N8K16.F16 requires an FP32 "
                               "accumulator");
        if (integer && (!cc || cc->width != 32))
            return fail(error, "MMA.M16N8K16 requires an INT32 accumulator");
        (void)bc;
        const uint32_t tile = alloc_coop_tile();
        emit_line("call void @aurora.coop_muladd(i32 " +
                  std::to_string(tile) + ", i32 " +
                  std::to_string(a.coop_tile) + ", i32 " +
                  std::to_string(b.coop_tile) + ", i32 " +
                  std::to_string(c.coop_tile) + ", i32 " +
                  std::to_string(integer ? 1 : 0) + ")");
        Emitted e;
        e.coop = true;
        e.coop_tile = tile;
        e.coop_type = result_type;
        values_[result_id] = e;
        return true;
    }

    // ----- sampled images (class-5 TEX/TLD) --------------------------------
    //
    // The front-end keeps the image/sampler opaque: a loaded sampler2D is
    // just the constant-bank offset of the 48-byte TEX descriptor the ICD
    // fills.  Each vec4 component becomes one `aurora.texture_*` intrinsic
    // call, which the AISA emitter lowers to one TEX/TLD instruction.
    bool image_result_type(uint32_t type_id, const char* what,
                           std::string* error) {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Vector || t->count != 4)
            return fail(error, std::string(what) +
                                   " result must be a 4-component vector");
        const Type* e = type_of(t->elem);
        if (!e || e->kind != Type::Float || e->width != 32)
            return fail(error, std::string(what) +
                                   " result must have 32-bit float components");
        return true;
    }

    bool image_sample(const Insn& ins, bool explicit_lod, std::string* error) {
        const char* what =
            explicit_lod ? "OpImageSampleExplicitLod"
                         : "OpImageSampleImplicitLod";
        if (ins.args.size() < 4)
            return fail(error, std::string("malformed ") + what);
        if (!image_result_type(ins.args[0], what, error))
            return false;
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (!image.sampled_image || image.image_only)
            return fail(error,
                        "OpImageSampleImplicitLod requires a loaded combined "
                        "`sampler2D`");
        if (explicit_lod) {
            // Compute shaders have no derivatives, so glslang emits
            // `texture()` as OpImageSampleExplicitLod with `Lod 0`.  Accept
            // exactly that form; mip selection is not implemented.
            if (ins.args.size() < 6 || ins.args[4] != 2) {
                *error = std::string(what) +
                         " requires an explicit Lod operand (no derivatives "
                         "or mipmaps)";
                return false;
            }
            uint32_t lod = 0;
            if (!constant_u32(ins.args[5], &lod) || lod != 0)
                return fail(error,
                            "explicit-LOD sampling is not supported (no "
                            "mipmaps); only Lod 0 is implemented");
        } else if (ins.args.size() > 4) {
            const uint32_t mask = ins.args[4];
            if (mask != 0)
                return fail(error,
                            "OpImageSampleImplicitLod image operands (bias, "
                            "gradients, offsets) are not supported");
        }
        if (!coord.is_vector() || coord.count() < 2)
            return fail(error,
                        "OpImageSampleImplicitLod coordinate must be a vec2");
        Emitted out;
        out.ty = "float";
        out.uniform = false;
        for (uint32_t c = 0; c < 4; ++c) {
            Emitted ce;
            ce.ty = "float";
            ce.uniform = false;
            ce.text = tmp_expr(
                "call float @aurora.texture_sample(i32 " +
                std::to_string(image.tex_desc) + ", float " +
                coord.comp(0).text + ", float " + coord.comp(1).text +
                ", i32 " + std::to_string(c) + ")");
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    bool image_fetch(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed OpImageFetch");
        if (!image_result_type(ins.args[0], "OpImageFetch", error)) return false;
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (!image.sampled_image || !image.image_only)
            return fail(error,
                        "OpImageFetch requires a loaded 2D image "
                        "(`uniform texture2D`)");
        // glslang emits `Lod 0` for texelFetch(..., 0) even though the fetch
        // is unfiltered; accept that exact form and reject anything that
        // would need mip levels, offsets or a sample index.
        if (ins.args.size() > 4) {
            const uint32_t mask = ins.args[4];
            if (mask == 2 && ins.args.size() > 5) {
                uint32_t lod = 0;
                if (!constant_u32(ins.args[5], &lod) || lod != 0)
                    return fail(error,
                                "OpImageFetch supports only Lod 0");
            } else if (mask != 0) {
                return fail(error,
                            "OpImageFetch image operands (lod, offsets) are "
                            "not supported");
            }
        }
        if (!coord.is_vector() || coord.count() < 2)
            return fail(error, "OpImageFetch coordinate must be an ivec2");
        for (uint32_t c = 0; c < 2; ++c)
            if (coord.comp(c).ty != "i32")
                return fail(error,
                            "OpImageFetch coordinate must be 32-bit integer");
        Emitted out;
        out.ty = "float";
        out.uniform = false;
        for (uint32_t c = 0; c < 4; ++c) {
            Emitted ce;
            ce.ty = "float";
            ce.uniform = false;
            ce.text = tmp_expr(
                "call float @aurora.texture_fetch(i32 " +
                std::to_string(image.tex_desc) + ", i32 " +
                coord.comp(0).text + ", i32 " + coord.comp(1).text +
                ", i32 " + std::to_string(c) + ")");
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    // OpImage extracts the image from a combined sampled image; glslang
    // emits it before OpImageFetch for texelFetch(sampler2D, ...).
    bool image_extract(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed OpImage");
        Emitted s;
        if (!operand(ins.args[2], &s, error)) return false;
        if (!s.sampled_image)
            return fail(error, "OpImage operand is not a sampled image");
        Emitted e = s;
        e.image_only = true;
        values_[ins.args[1]] = e;
        return true;
    }

    // ----- storage images (image2D, RGBA8_UNORM) ---------------------------
    //
    // Storage images are lowered entirely to the ordinary AISA global memory
    // path: the storage-image descriptor in the constant bank carries the
    // texel base, width, height and row pitch, and these methods emit address
    // arithmetic plus @aurora.storage_image_{load,store,dim}.  The AISA
    // backend guards the load/store so out-of-range texels read as zero and
    // out-of-range writes are discarded (robust access).  No new instruction
    // class is introduced, so the RTL SimBackend executes the same code.
    bool storage_image_handle(const Emitted& e, const char* what,
                              std::string* error) {
        if (!e.storage_image)
            return fail(error, std::string(what) +
                                   " requires a loaded storage image "
                                   "(`layout(rgba8) uniform image2D`)");
        return true;
    }

    bool storage_image_coord(const Emitted& coord, std::string* error) {
        if (!coord.is_vector() || coord.count() < 2)
            return fail(error, "storage image coordinate must be an ivec2");
        for (uint32_t c = 0; c < 2; ++c) {
            if (coord.comp(c).ty != "i32")
                return fail(error,
                            "storage image coordinate must be 32-bit integer");
            if (!coord.comp(c).integer_constant && coord.comp(c).text.empty())
                return fail(error, "storage image coordinate has no value");
        }
        return true;
    }

    bool image_read_storage(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpImageRead");
        if (!image_result_type(ins.args[0], "OpImageRead", error)) return false;
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (!storage_image_handle(image, "OpImageRead", error)) return false;
        if (ins.args.size() > 4 && ins.args[4] != 0)
            return fail(error,
                        "OpImageRead image operands (Lod, sample, offsets) are "
                        "not supported for storage images");
        if (!storage_image_coord(coord, error)) return false;
        const std::string word = tmp_expr(
            "call i32 @aurora.storage_image_load(i32 " +
            std::to_string(image.storage_desc) + ", i32 " +
            coord.comp(0).text + ", i32 " + coord.comp(1).text + ")");
        const std::string inv255 = float_literal_bits(0x3B808081u);  // 1/255
        Emitted out;
        out.ty = "float";
        out.uniform = false;
        for (uint32_t c = 0; c < 4; ++c) {
            const std::string sh = tmp_expr(
                "lshr i32 " + word + ", " + std::to_string(8 * c));
            const std::string byte =
                tmp_expr("and i32 " + sh + ", 255");
            const std::string f =
                tmp_expr("uitofp i32 " + byte + " to float");
            const std::string unorm =
                tmp_expr("fmul float " + f + ", " + inv255);
            Emitted ce;
            ce.ty = "float";
            ce.uniform = false;
            ce.text = unorm;
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    bool image_write_storage(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpImageWrite");
        Emitted image, coord, texel;
        if (!operand(ins.args[0], &image, error) ||
            !operand(ins.args[1], &coord, error) ||
            !operand(ins.args[2], &texel, error))
            return false;
        if (!storage_image_handle(image, "OpImageWrite", error)) return false;
        if (ins.args.size() > 3 && ins.args[3] != 0)
            return fail(error,
                        "OpImageWrite image operands are not supported for "
                        "storage images");
        if (!storage_image_coord(coord, error)) return false;
        if (!texel.is_vector() || texel.count() != 4)
            return fail(error, "OpImageWrite texel must be a vec4");
        for (uint32_t c = 0; c < 4; ++c)
            if (texel.comp(c).ty != "float")
                return fail(error,
                            "OpImageWrite texel must have 32-bit float "
                            "components");
        // RGBA8_UNORM write: clamp to [0,1], scale by 255 and round to
        // nearest.  NaN maps to zero through the saturating float->uint
        // conversion; the exact NaN payload rules are documented as
        // implementation-defined for this bounded increment.
        const std::string zero = float_literal_bits(0u);
        const std::string one = float_literal_bits(0x3F800000u);
        const std::string scale = float_literal_bits(0x437F0000u);  // 255
        const std::string half = float_literal_bits(0x3F000000u);   // 0.5
        std::string word;
        for (uint32_t c = 0; c < 4; ++c) {
            const std::string lo = tmp_expr(
                "call float @aurora.fmax(float " + texel.comp(c).text +
                ", float " + zero + ")");
            const std::string hi = tmp_expr(
                "call float @aurora.fmin(float " + lo + ", float " + one +
                ")");
            const std::string scaled =
                tmp_expr("fmul float " + hi + ", " + scale);
            const std::string biased =
                tmp_expr("fadd float " + scaled + ", " + half);
            const std::string iv =
                tmp_expr("fptoui float " + biased + " to i32");
            const std::string byte =
                tmp_expr("and i32 " + iv + ", 255");
            std::string channel = byte;
            if (c != 0)
                channel = tmp_expr("shl i32 " + byte + ", " +
                                   std::to_string(8 * c));
            word = word.empty()
                       ? channel
                       : tmp_expr("or i32 " + word + ", " + channel);
        }
        emit_line("call void @aurora.storage_image_store(i32 " +
                  std::to_string(image.storage_desc) + ", i32 " +
                  coord.comp(0).text + ", i32 " + coord.comp(1).text +
                  ", i32 " + word + ")");
        return true;
    }

    bool image_query_size_storage(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpImageQuerySize");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Vector || rt->count != 2)
            return fail(error,
                        "OpImageQuerySize result must be an ivec2");
        const Type* re = type_of(rt->elem);
        if (!re || re->kind != Type::Int || re->width != 32)
            return fail(error,
                        "OpImageQuerySize result must be a 32-bit integer "
                        "vector");
        Emitted image;
        if (!operand(ins.args[2], &image, error)) return false;
        if (!storage_image_handle(image, "OpImageQuerySize", error))
            return false;
        Emitted out;
        out.ty = "i32";
        out.uniform = false;
        for (uint32_t c = 0; c < 2; ++c) {
            Emitted ce;
            ce.ty = "i32";
            ce.uniform = false;
            ce.text = tmp_expr(
                "call i32 @aurora.storage_image_dim(i32 " +
                std::to_string(image.storage_desc) + ", i32 " +
                std::to_string(c) + ")");
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    // OpVectorTimesScalar: GLSL `vec * float`, needed by texture-coordinate
    // expressions such as vUV * 3.0 - 1.0.
    bool vector_times_scalar(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpVectorTimesScalar");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Vector)
            return fail(error,
                        "OpVectorTimesScalar result must be a vector");
        Emitted v, s;
        if (!operand(ins.args[2], &v, error) ||
            !operand(ins.args[3], &s, error))
            return false;
        if (!v.is_vector() || v.count() != rt->count)
            return fail(error,
                        "OpVectorTimesScalar vector width mismatch");
        if (s.is_vector() || s.ty != "float")
            return fail(error,
                        "OpVectorTimesScalar scalar must be a 32-bit float");
        Emitted out;
        out.ty = "float";
        out.uniform = v.uniform && s.uniform;
        for (uint32_t c = 0; c < rt->count; ++c) {
            Emitted ce;
            ce.ty = "float";
            ce.uniform = out.uniform;
            ce.text = tmp_expr("fmul float " + v.comp(c).text + ", " + s.text);
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    // ----- GLSL.std.450 extended instructions ------------------------------
    //
    // Only the operations that map directly onto an AISA instruction (or a
    // two-instruction FP conversion/select sequence) are accepted.  The
    // front-end scalarises vectors exactly like the arithmetic paths.
    bool glsl_scalar(uint32_t op, uint32_t type_id,
                     const std::vector<Emitted>& a, Emitted* out,
                     std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "GLSL ext result has an unknown type");
        auto need = [&](size_t n) -> bool {
            if (a.size() != n)
                return fail(error, "GLSL.std.450 op " + std::to_string(op) +
                                       " expects " + std::to_string(n) +
                                       " operand(s)");
            return true;
        };
        auto float_unary = [&](const char* fn) -> bool {
            if (!need(1)) return false;
            if (a[0].ty != "float")
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs a 32-bit float operand");
            out->ty = "float";
            out->uniform = a[0].uniform;
            out->text = tmp_expr(std::string("call float @aurora.") + fn +
                                 "(float " + a[0].text + ")");
            return true;
        };
        auto float_binary = [&](const char* fn) -> bool {
            if (!need(2)) return false;
            if (a[0].ty != "float" || a[1].ty != "float")
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs 32-bit float operands");
            out->ty = "float";
            out->uniform = a[0].uniform && a[1].uniform;
            out->text = tmp_expr(std::string("call float @aurora.") + fn +
                                 "(float " + a[0].text + ", float " +
                                 a[1].text + ")");
            return true;
        };
        auto int_binary = [&](const char* fn) -> bool {
            if (!need(2)) return false;
            if (a[0].ty != "i32" || a[1].ty != "i32")
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs 32-bit integer operands");
            out->ty = "i32";
            out->uniform = a[0].uniform && a[1].uniform;
            out->text = tmp_expr(std::string("call i32 @aurora.") + fn +
                                 "(i32 " + a[0].text + ", i32 " + a[1].text +
                                 ")");
            return true;
        };
        switch (op) {
            case GlslFAbs:
                return float_unary("fabs");
            case GlslSqrt:
                return float_unary("fsqrt");
            case GlslTrunc:
                return float_unary("ftrunc");
            case GlslFloor:
                return float_unary("ffloor");
            case GlslCeil:
                return float_unary("fceil");
            case GlslFract:
                return float_unary("ffract");
            case GlslSAbs:
                if (!need(1)) return false;
                if (a[0].ty != "i32")
                    return fail(error, "GLSL.std.450 SAbs needs a 32-bit "
                                       "integer operand");
                out->ty = "i32";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("call i32 @aurora.iabs(i32 " +
                                     a[0].text + ")");
                return true;
            case GlslFMin:
                return float_binary("fmin");
            case GlslFMax:
                return float_binary("fmax");
            case GlslSMin:
                return int_binary("imin");
            case GlslSMax:
                return int_binary("imax");
            case GlslUMin:
                return int_binary("umin");
            case GlslUMax:
                return int_binary("umax");
            case GlslFClamp: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "float")
                        return fail(error, "GLSL.std.450 FClamp needs "
                                           "32-bit float operands");
                const std::string lo = tmp_expr(
                    "call float @aurora.fmax(float " + a[0].text + ", float " +
                    a[1].text + ")");
                out->ty = "float";
                out->uniform = a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr(
                    "call float @aurora.fmin(float " + lo + ", float " +
                    a[2].text + ")");
                return true;
            }
            case GlslSClamp:
            case GlslUClamp: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "i32")
                        return fail(error, "GLSL.std.450 integer clamp needs "
                                           "32-bit integer operands");
                const bool sign = op == GlslSClamp;
                const std::string lo = tmp_expr(
                    std::string("call i32 @aurora.") +
                    (sign ? "imax" : "umax") + "(i32 " + a[0].text +
                    ", i32 " + a[1].text + ")");
                out->ty = "i32";
                out->uniform = a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr(
                    std::string("call i32 @aurora.") +
                    (sign ? "imin" : "umin") + "(i32 " + lo + ", i32 " +
                    a[2].text + ")");
                return true;
            }
            default:
                return fail(error, "GLSL.std.450 instruction " +
                                       std::to_string(op) +
                                       " is not supported by the Aurora "
                                       "shader front-end");
        }
    }

    bool glsl_ext_inst(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5)
            return fail(error, "malformed OpExtInst");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t set_id = ins.args[2];
        const uint32_t op = ins.args[3];
        auto sit = ext_imports_.find(set_id);
        if (sit == ext_imports_.end() || sit->second != "GLSL.std.450")
            return fail(error, "OpExtInst references an unknown "
                               "extended-instruction set");
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "OpExtInst has an unknown result type");
        std::vector<Emitted> args;
        for (size_t k = 4; k < ins.args.size(); ++k) {
            Emitted e;
            if (!operand(ins.args[k], &e, error)) return false;
            args.push_back(std::move(e));
        }
        if (rt->kind == Type::Vector) {
            Emitted out;
            out.ty = llvm_scalar(*type_of(rt->elem));
            for (uint32_t c = 0; c < rt->count; ++c) {
                std::vector<Emitted> comps;
                for (const Emitted& e : args) {
                    if (!e.is_vector())
                        return fail(error,
                                    "GLSL.std.450 vector/scalar width mismatch");
                    if (e.count() != rt->count)
                        return fail(error,
                                    "GLSL.std.450 vector width mismatch");
                    comps.push_back(e.comp(c));
                }
                Emitted ce;
                if (!glsl_scalar(op, rt->elem, comps, &ce, error))
                    return false;
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        Emitted out;
        if (!glsl_scalar(op, result_type, args, &out, error)) return false;
        values_[result_id] = out;
        return true;
    }

    bool lower_switch(const Insn& ins, std::string* error) {
        if (ins.args.size() < 2 || (ins.args.size() % 2) != 0)
            return fail(error, "malformed OpSwitch");
        Emitted sel;
        if (!operand(ins.args[0], &sel, error)) return false;
        if (sel.is_vector() || (sel.ty != "i32" && sel.ty != "i64"))
            return fail(error, "OpSwitch selector must be a 32-bit integer");
        if (sel.ty != "i32")
            return fail(error, "OpSwitch on 64-bit selectors is not supported");
        if (sel.text.empty())
            return fail(error, "OpSwitch selector has no value");
        const uint32_t id = switch_counter_++;
        std::string default_lbl = "%bb" + std::to_string(ins.args[1]);
        const size_t cases = (ins.args.size() - 2) / 2;
        emit_line("br label %sw" + std::to_string(id) + "_0");
        for (size_t k = 0; k < cases + 1; ++k) {
            std::string b = "sw" + std::to_string(id) + "_" +
                            std::to_string(k) + ":\n";
            if (k == cases) {
                b += "  br label " + default_lbl + "\n";
                switch_blocks_.push_back(b);
                break;
            }
            const std::string lit = std::to_string(
                static_cast<int32_t>(ins.args[2 + 2 * k]));
            const std::string cmp = "%swc" + std::to_string(id) + "_" +
                                    std::to_string(k);
            b += "  " + cmp + " = icmp eq i32 " + sel.text + ", " + lit +
                 "\n";
            b += "  br i1 " + cmp + ", label %bb" +
                 std::to_string(ins.args[3 + 2 * k]) + ", label %sw" +
                 std::to_string(id) + "_" + std::to_string(k + 1) + "\n";
            switch_blocks_.push_back(b);
        }
        return true;
    }

    // ----- instruction dispatch -------------------------------------------
    bool lower_insn(const Insn& ins, std::string* error) {
        switch (ins.op) {
            case OpVariable:
                return true;  // prologue
            case OpLoad: return load(ins, error);
            case OpStore: return store(ins, error);
            case OpAccessChain:
            case OpInBoundsAccessChain: return access_chain(ins, error);
            case OpCopyObject: {
                if (ins.args.size() < 3) return fail(error, "malformed copy");
                Emitted v;
                if (!operand(ins.args[2], &v, error)) return false;
                values_[ins.args[1]] = v;
                return true;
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
            case OpLogicalAnd:
            case OpLogicalOr:
                return fail(error, "logical arithmetic on bool values is not "
                                   "supported");
            case OpNot: {
                Emitted a;
                if (!operand(ins.args[2], &a, error)) return false;
                Emitted e;
                e.ty = "i32";
                e.text = tmp_expr("xor i32 " + a.text + ", 4294967295");
                values_[ins.args[1]] = e;
                return true;
            }
            case OpLogicalNot:
                return fail(error, "OpLogicalNot is not supported");
            case OpLogicalEqual:
            case OpLogicalNotEqual:
                return fail(error, "logical equality is not supported");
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
            case OpSelect:
                return select(ins, error);
            case OpConvertFToU:
            case OpConvertFToS:
            case OpConvertSToF:
            case OpConvertUToF:
            case OpBitcast:
            case OpSNegate:
            case OpFNegate:
            case OpFConvert:
            case OpSConvert:
            case OpUConvert:
                return convert(ins, error);
            case OpCompositeConstruct:
                return composite_construct(ins, error);
            case OpCompositeExtract:
                return composite_extract(ins, error);
            case OpVectorShuffle:
                return fail(error, "OpVectorShuffle is not supported");
            case OpSDot:
                return dot(ins, true, true, false, false, error);
            case OpUDot:
                return dot(ins, false, false, false, false, error);
            case OpSUDot:
                return dot(ins, true, false, false, false, error);
            case OpSDotAccSat:
                return dot(ins, true, true, true, true, error);
            case OpUDotAccSat:
                return dot(ins, false, false, true, true, error);
            case OpSUDotAccSat:
                return dot(ins, true, false, true, true, error);
            case OpCooperativeMatrixLoadKHR:
                return coop_load(ins, error);
            case OpCooperativeMatrixStoreKHR:
                return coop_store(ins, error);
            case OpCooperativeMatrixMulAddKHR:
                return coop_muladd(ins, error);
            case OpCooperativeMatrixLengthKHR:
                return coop_length(ins, error);
            case OpImageSampleImplicitLod:
                return image_sample(ins, false, error);
            case OpImageSampleExplicitLod:
                return image_sample(ins, true, error);
            case OpImageFetch:
                return image_fetch(ins, error);
            case OpImage:
                return image_extract(ins, error);
            case OpImageRead:
                return image_read_storage(ins, error);
            case OpImageWrite:
                return image_write_storage(ins, error);
            case OpImageQuerySize:
                return image_query_size_storage(ins, error);
            case OpImageTexelPointer:
                return fail(error,
                            "OpImageTexelPointer (atomic operations on a "
                            "storage image) is not supported");
            case OpImageQuerySizeLod:
            case OpImageQueryLevels:
            case OpImageQuerySamples:
                return fail(error,
                            "OpImageQuerySizeLod/QueryLevels/QuerySamples are "
                            "not supported (storage images have one level)");
            case OpVectorTimesScalar:
                return vector_times_scalar(ins, error);
            case OpExtInst:
                return glsl_ext_inst(ins, error);
            case OpSampledImage:
                return fail(error,
                            "separate image/sampler objects are not supported; "
                            "declare a combined `sampler2D`");
            case OpControlBarrier:
            case OpMemoryBarrier:
                emit_line("call void @aurora.barrier()");
                return true;
            case OpAtomicExchange:
            case OpAtomicCompareExchange:
            case OpAtomicIAdd:
            case OpAtomicISub:
            case OpAtomicSMin:
            case OpAtomicUMin:
            case OpAtomicSMax:
            case OpAtomicUMax:
            case OpAtomicAnd:
            case OpAtomicOr:
            case OpAtomicXor:
                return atomic(ins, error);
            case OpAtomicLoad:
            case OpAtomicStore:
            case OpAtomicCompareExchangeWeak:
            case OpAtomicIIncrement:
            case OpAtomicIDecrement:
            case OpAtomicFlagTestAndSet:
            case OpAtomicFlagClear:
                return fail(error,
                            "SPIR-V atomic opcode " +
                                std::to_string(ins.op) +
                                " is not supported (integer RMW atomics "
                                "only: IAdd/ISub/SMin/UMin/SMax/UMax/And/Or/"
                                "Xor/Exchange/CompareExchange)");
            case OpPhi: {
                if (ins.args.size() < 3 || (ins.args.size() - 2) % 2 != 0)
                    return fail(error, "malformed OpPhi");
                const uint32_t result_type = ins.args[0];
                const uint32_t result_id = ins.args[1];
                const Type* t = type_of(result_type);
                if (!t) return fail(error, "OpPhi has an unknown type");
                if (t->kind == Type::Vector)
                    return fail(error, "vector OpPhi is not supported");
                const std::string ty = promoted_ty(*t);
                std::string line = "%v" + std::to_string(result_id) +
                                   " = phi " + ty;
                for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                    std::string text;
                    auto vit = values_.find(ins.args[k]);
                    if (vit != values_.end()) {
                        text = vit->second.text;
                    } else if (constants_.count(ins.args[k]) == 0) {
                        forward_ids_.insert(ins.args[k]);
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
                emit_line(line);
                return true;
            }
            case OpSelectionMerge:
            case OpLoopMerge:
                return true;
            case OpBranch: {
                if (ins.args.empty()) return fail(error, "malformed OpBranch");
                emit_line("br label %bb" + std::to_string(ins.args[0]));
                return true;
            }
            case OpBranchConditional: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpBranchConditional");
                Emitted c;
                if (!operand(ins.args[0], &c, error)) return false;
                // Uniformity is re-analysed on the optimized LLVM IR; the
                // AISA backend keeps uniform branches on the fast path and
                // lowers structured non-uniform branches to BSSY/BSYNC.
                emit_line("br i1 " + c.text + ", label %bb" +
                          std::to_string(ins.args[1]) + ", label %bb" +
                          std::to_string(ins.args[2]));
                return true;
            }
            case OpSwitch:
                return lower_switch(ins, error);
            case OpReturn:
            case OpReturnValue:
                emit_line("ret void");
                return true;
            case OpUnreachable:
                emit_line("unreachable");
                return true;
            case OpKill: {
                if (!graphics_ || exec_model_ != ExecutionModelFragment)
                    return fail(error, "OpKill is only valid in a fragment "
                                       "shader");
                const std::string ptr =
                    tmp_expr("call ptr @aurora.stage_out(i32 16)");
                emit_line("store float 1.000000e+00, ptr " + ptr +
                          ", align 4");
                emit_line("call void @aurora.discard()");
                emit_line("ret void");
                return true;
            }
            case OpDemoteToHelperInvocation: {
                if (!graphics_ || exec_model_ != ExecutionModelFragment)
                    return fail(error, "OpDemoteToHelperInvocation is only "
                                       "valid in a fragment shader");
                const std::string ptr =
                    tmp_expr("call ptr @aurora.stage_out(i32 16)");
                emit_line("store float 1.000000e+00, ptr " + ptr +
                          ", align 4");
                emit_line("call void @aurora.discard()");
                return true;
            }
            case OpNop:
            case OpUndef:
            case OpLine:
            case OpNoLine:
                return true;
            default:
                return fail(error, "SPIR-V opcode " + std::to_string(ins.op) +
                                       " is not supported by the Aurora "
                                       "shader front-end");
        }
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
    std::map<uint32_t, std::string> ext_imports_;
    std::map<uint32_t, uint32_t> buffer_slots_;
    std::map<uint32_t, uint32_t> storage_slots_;
    std::map<uint32_t, uint32_t> texture_slots_;
    std::map<uint32_t, uint32_t> workgroup_offsets_;
    std::map<uint32_t, uint32_t> array_lengths_;
    std::set<uint32_t> interface_;

    bool in_function_ = false;
    bool saw_entry_ = false;
    uint32_t exec_model_ = ExecutionModelGLCompute;
    uint32_t entry_id_ = 0;
    std::string entry_name_;
    uint32_t local_size_[3] = {1, 1, 1};
    uint32_t push_var_ = 0;
    uint32_t push_bytes_ = 0;
    Function fn_;

    bool graphics_ = false;
    bool has_coop_ = false;
    bool has_position_ = false;
    bool has_discard_ = false;
    uint32_t graphics_in_stride_ = 0;
    uint32_t graphics_out_stride_ = 0;
    uint32_t max_in_location_ = 0;
    uint32_t max_out_location_ = 0;
    std::set<uint32_t> input_locations_;
    std::set<uint32_t> output_locations_;
    std::set<uint32_t> flat_input_locations_;
    std::set<uint32_t> noperspective_input_locations_;

    uint32_t smem_bytes_ = 0;
    uint32_t next_coop_tile_ = 0;
    std::map<uint32_t, uint32_t> coop_var_tiles_;
    std::map<uint32_t, uint32_t> coop_const_tiles_;

    std::ostringstream os_;
    std::vector<std::string> switch_blocks_;
    uint32_t switch_counter_ = 0;
    std::map<uint32_t, Emitted> values_;
    std::set<uint32_t> forward_ids_;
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
