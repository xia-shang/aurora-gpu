// SPIR-V -> textual LLVM IR front-end for the Aurora AISA backend.
//
// Emits target-independent LLVM IR plus Aurora intrinsics for operations that
// have no portable LLVM representation.  Covers:
//
//   * GLCompute (scalar/vector 32-bit, fp16, int8 storage) with storage
//     buffers, push constants, workgroup memory, barriers and integer dot
//     products (SPV_KHR_integer_dot_product);
//   * vertex/fragment graphics stages with the canonical Aurora staging ABI;
//   * sampled 2D/array/cube/3D images (combined sampler forms) with
//     OpImageSampleImplicitLod, explicit Lod (constant 0 -> TEX, nonzero/dynamic
//     -> TXL), explicit Grad -> TEX.GRAD, depth compare and OpImageFetch,
//     lowered to the class-5 TEX/TXL/TLD/TEX.GRAD/TEX.CUBE host texture unit;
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
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "aurora/backend.hpp"
#include "llvm_backend.hpp"
#include "spirv_module.hpp"
#include "pointer_values.hpp"
#include "storage16.hpp"
#include "uniform_texel_decode.hpp"
#include "subgroup_ops.hpp"

namespace aurora {
namespace llvm_backend {
namespace {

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
    OpTypeForwardPointer = 39,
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
    OpPtrAccessChain = 67,
    OpArrayLength = 68,
    OpInBoundsPtrAccessChain = 70,
    OpSampledImage = 86,
    OpImageSampleImplicitLod = 87,
    OpImageSampleExplicitLod = 88,
    OpImageSampleDrefImplicitLod = 89,
    OpImageSampleDrefExplicitLod = 90,
    OpImageFetch = 95,
    OpImageRead = 98,
    OpImageWrite = 99,
    OpImage = 100,
    OpImageTexelPointer = 60,
    OpImageQuerySize = 104,
    OpImageQuerySizeLod = 103,
    OpImageQueryLevels = 106,
    OpImageQuerySamples = 107,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpVectorExtractDynamic = 77,
    OpVectorInsertDynamic = 78,
    OpVectorShuffle = 79,
    OpCompositeConstruct = 80,
    OpCompositeExtract = 81,
    OpCopyObject = 83,
    OpTranspose = 84,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpConvertUToF = 112,
    OpUConvert = 113,
    OpSConvert = 114,
    OpFConvert = 115,
    OpConvertPtrToU = 117,
    OpConvertUToPtr = 120,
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
    OpAny = 154,
    OpAll = 155,
    OpIsNan = 156,
    OpIsInf = 157,
    OpIsFinite = 158,
    OpIsNormal = 159,
    OpSignBitSet = 160,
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
    OpIAddCarry = 149,
    OpISubBorrow = 150,
    OpUMulExtended = 151,
    OpSMulExtended = 152,
    OpShiftRightLogical = 194,
    OpShiftRightArithmetic = 195,
    OpShiftLeftLogical = 196,
    OpBitFieldInsert = 201,
    OpBitFieldSExtract = 202,
    OpBitFieldUExtract = 203,
    OpBitReverse = 204,
    OpBitCount = 205,
    OpBitwiseOr = 197,
    OpBitwiseXor = 198,
    OpBitwiseAnd = 199,
    OpNot = 200,
    // G6.2d fragment derivative group (core SPIR-V, not GLSL.std.450).
    OpDPdx = 207,
    OpDPdy = 208,
    OpFwidth = 209,
    OpDPdxFine = 210,
    OpDPdyFine = 211,
    OpFwidthFine = 212,
    OpDPdxCoarse = 213,
    OpDPdyCoarse = 214,
    OpFwidthCoarse = 215,
    OpVectorTimesScalar = 142,
    OpOuterProduct = 147,
    OpMatrixTimesScalar = 143,
    OpVectorTimesMatrix = 144,
    OpMatrixTimesVector = 145,
    OpMatrixTimesMatrix = 146,
    OpDot = 148,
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
    OpTerminateInvocation = 4416,
    OpDemoteToHelperInvocation = 5380,
    OpIsHelperInvocationEXT = 5381,
    OpReturnValue = 254,
    OpUnreachable = 255,
    OpNoLine = 317,
    OpModuleProcessed = 330,
    OpExecutionModeId = 331,
    OpDecorateId = 332,
    OpCopyLogical = 400,
    OpPtrEqual = 401,
    OpPtrNotEqual = 402,
    OpPtrDiff = 403,
    OpDecorateString = 5632,
    OpMemberDecorateString = 5633,
    // SPIR-V subgroup (GroupNonUniform) operations (Vulkan 1.1 core).
    OpGroupNonUniformElect = 333,
    OpGroupNonUniformAll = 334,
    OpGroupNonUniformAny = 335,
    OpGroupNonUniformAllEqual = 336,
    OpGroupNonUniformBroadcast = 337,
    OpGroupNonUniformBroadcastFirst = 338,
    OpGroupNonUniformBallot = 339,
    OpGroupNonUniformInverseBallot = 340,
    OpGroupNonUniformBallotBitExtract = 341,
    OpGroupNonUniformBallotBitCount = 342,
    OpGroupNonUniformBallotFindLSB = 343,
    OpGroupNonUniformBallotFindMSB = 344,
    OpGroupNonUniformShuffle = 345,
    OpGroupNonUniformShuffleXor = 346,
    OpGroupNonUniformShuffleUp = 347,
    OpGroupNonUniformShuffleDown = 348,
    OpGroupNonUniformIAdd = 349,
    OpGroupNonUniformFAdd = 350,
    OpGroupNonUniformIMul = 351,
    OpGroupNonUniformFMul = 352,
    OpGroupNonUniformSMin = 353,
    OpGroupNonUniformUMin = 354,
    OpGroupNonUniformFMin = 355,
    OpGroupNonUniformSMax = 356,
    OpGroupNonUniformUMax = 357,
    OpGroupNonUniformFMax = 358,
    OpGroupNonUniformBitwiseAnd = 359,
    OpGroupNonUniformBitwiseOr = 360,
    OpGroupNonUniformBitwiseXor = 361,
    OpGroupNonUniformLogicalAnd = 362,
    OpGroupNonUniformLogicalOr = 363,
    OpGroupNonUniformLogicalXor = 364,
    OpGroupNonUniformQuadBroadcast = 365,
    OpGroupNonUniformQuadSwap = 366,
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
    DecRelaxedPrecision = 0,
    DecSpecId = 1,
    DecBlock = 2,
    DecBufferBlock = 3,
    DecRowMajor = 4,
    DecColMajor = 5,
    DecArrayStride = 6,
    DecMatrixStride = 7,
    DecBuiltIn = 11,
    DecNoPerspective = 13,
    DecFlat = 14,
    DecCentroid = 16,
    DecSample = 17,
    DecInvariant = 18,
    DecRestrict = 19,
    DecAliased = 20,
    DecVolatile = 21,
    DecCoherent = 23,
    DecNonWritable = 24,
    DecNonReadable = 25,
    DecLocation = 30,
    DecComponent = 31,
    DecIndex = 32,
    DecBinding = 33,
    DecDescriptorSet = 34,
    DecOffset = 35,
    DecNoContraction = 42,
    DecFPRoundingMode = 39,
    DecInputAttachmentIndex = 43,
    DecNoSignedWrap = 4469,
    DecNoUnsignedWrap = 4470,
    DecNonUniform = 5300,
    DecRestrictPointer = 5355,
    DecAliasedPointer = 5356,
};

enum SpvBuiltIn : uint32_t {
    BuiltInPosition = 0,
    BuiltInPointSize = 1,
    BuiltInPrimitiveId = 7,
    BuiltInLayer = 9,
    BuiltInViewportIndex = 10,
    BuiltInFragCoord = 15,
    BuiltInFrontFacing = 17,
    BuiltInFragDepth = 22,
    BuiltInSampleId = 18,
    BuiltInSamplePosition = 19,
    BuiltInSampleMask = 20,
    BuiltInHelperInvocation = 23,
    BuiltInVertexIndex = 42,
    BuiltInInstanceIndex = 43,
    BuiltInBaseVertex = 4424,
    BuiltInBaseInstance = 4425,
    BuiltInDrawIndex = 4426,
    BuiltInDeviceIndex = 4438,
    BuiltInViewIndex = 4440,
    BuiltInNumWorkGroups = 24,
    BuiltInWorkgroupSize = 25,
    BuiltInWorkgroupId = 26,
    BuiltInLocalInvocationId = 27,
    BuiltInGlobalInvocationId = 28,
    BuiltInLocalInvocationIndex = 29,
    BuiltInSubgroupSize = 36,
    BuiltInSubgroupMaxSize = 37,
    BuiltInNumSubgroups = 38,
    BuiltInNumEnqueuedSubgroups = 39,
    BuiltInSubgroupId = 40,
    BuiltInSubgroupLocalInvocationId = 41,
    BuiltInSubgroupEqMask = 4416,
    BuiltInSubgroupGeMask = 4417,
    BuiltInSubgroupGtMask = 4418,
    BuiltInSubgroupLeMask = 4419,
    BuiltInSubgroupLtMask = 4420,
};

// GLSL.std.450 extended-instruction opcodes used by the supported subset.
enum GlslStd450 : uint32_t {
    GlslRound = 1,
    GlslRoundEven = 2,
    GlslTrunc = 3,
    GlslFAbs = 4,
    GlslSAbs = 5,
    GlslFSign = 6,
    GlslSSign = 7,
    GlslFloor = 8,
    GlslCeil = 9,
    GlslFract = 10,
    GlslRadians = 11,
    GlslDegrees = 12,
    GlslExp2 = 29,
    GlslSqrt = 31,
    GlslInverseSqrt = 32,
    GlslDeterminant = 33,
    GlslMatrixInverse = 34,
    GlslFMin = 37,
    GlslUMin = 38,
    GlslSMin = 39,
    GlslFMax = 40,
    GlslUMax = 41,
    GlslSMax = 42,
    GlslFClamp = 43,
    GlslUClamp = 44,
    GlslSClamp = 45,
    GlslFMix = 46,
    GlslStep = 48,
    GlslSmoothStep = 49,
    GlslFma = 50,
    GlslPackSnorm4x8 = 54,
    GlslPackUnorm4x8 = 55,
    GlslPackSnorm2x16 = 56,
    GlslPackUnorm2x16 = 57,
    GlslPackHalf2x16 = 58,
    GlslUnpackSnorm2x16 = 60,
    GlslUnpackUnorm2x16 = 61,
    GlslUnpackHalf2x16 = 62,
    GlslUnpackSnorm4x8 = 63,
    GlslUnpackUnorm4x8 = 64,
    GlslLength = 66,
    GlslDistance = 67,
    GlslCross = 68,
    GlslNormalize = 69,
    GlslFaceForward = 70,
    GlslReflect = 71,
    GlslRefract = 72,
    GlslFindILsb = 73,
    GlslFindSMsb = 74,
    GlslFindUMsb = 75,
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
    StoragePhysicalStorageBuffer = 5349,
};

// Block layout rule selected by the enabled Vulkan features.  Uniform blocks
// default to std140, storage/push blocks to std430; scalarBlockLayout relaxes
// both to scalar alignment (SPIR-V Offset/MatrixStride/ArrayStride must still
// be explicit and aligned to the selected rules).  Vulkan 1.1's relaxed block
// layout (VK_KHR_relaxed_block_layout) aligns vector members to scalar
// alignment while retaining base alignment for arrays/structures/matrices and
// the improper-straddle rule; RelaxedStd140 is the same vector relaxation for
// a Block-decorated Uniform block without uniformBufferStandardLayout.
enum class LayoutRule { Std140, Std430, Scalar, Relaxed, RelaxedStd140 };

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

// SPV_KHR_variable_pointers capabilities (SPIR-V 1.3 Capability operands).
constexpr uint32_t kCapVariablePointersStorageBuffer = 4441;
constexpr uint32_t kCapVariablePointers = 4442;

struct Type {
    enum Kind {
        Void,
        Bool,
        Int,
        Float,
        Vector,
        Matrix,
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
    // OpConstantNull: a null initializer (used by the Workgroup-memory
    // zero-initialization extension).
    bool null_constant = false;
};

struct Decoration {
    bool has_spec_id = false;
    uint32_t spec_id = 0;
    bool has_binding = false, has_set = false, has_builtin = false;
    bool has_location = false, has_stride = false, block = false;
    bool buffer_block = false;
    bool has_flat = false, has_noperspective = false, has_centroid = false,
         has_sample = false;
    bool has_input_attachment_index = false;
    bool has_index = false;
    uint32_t binding = 0, set = 0, builtin = 0, array_stride = 0;
    uint32_t location = 0;
    uint32_t index = 0;
    uint32_t input_attachment_index = 0;
    std::map<uint32_t, uint32_t> member_offsets;
    std::map<uint32_t, uint32_t> member_builtins;
    // MatrixStride for struct members (std430/std140 column stride).
    std::map<uint32_t, uint32_t> member_matrix_strides;
    std::set<uint32_t> member_row_major;
    // MatrixStride on a pointer/array element type (rare but legal).
    bool has_matrix_stride = false;
    uint32_t matrix_stride = 0;
    // FPRoundingMode decoration on an OpFConvert result (0 RTE, 1 RTZ).
    bool has_fp_rounding = false;
    uint32_t fp_rounding = 0;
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
    std::vector<uint32_t> param_types;
    std::vector<uint32_t> param_ids;
    std::map<uint32_t, Variable> vars;
    std::vector<Block> blocks;
};

// A scalar SSA value, or a scalarised vector (components in `comps`).
struct Emitted {
    std::string ty;
    std::string text;
    bool integer_constant = false;
    int64_t integer = 0;
    bool float_constant = false;
    float float_value = 0.0f;
    bool uniform = true;
    bool coop = false;
    uint32_t coop_tile = 0;
    uint32_t coop_type = 0;
    // Opaque sampled-image handle (a loaded sampler2D / texture2D variable).
    // `tex_desc` is the constant-bank offset of the TEX descriptor the ICD
    // fills; it is emitted as an immediate into the texture intrinsics.
    bool sampled_image = false;
    bool image_only = false;  // OpTypeImage (texelFetch) instead of sampler2D
    // Integer sampled-image element type: 32-bit uint (usampler2D) or int
    // (isampler2D).  The result must be uvec4/ivec4, never silently converted
    // to float.
    bool sampled_int = false;
    bool sampled_signed = false;
    bool sampled_arrayed = false;
    bool sampled_cube = false;
    bool sampled_volume = false;
    bool sampled_1d = false;
    // G6.9g.2: fragment subpass input attachment (Dim=SubpassData).
    bool sampled_subpass = false;
    uint32_t input_attachment_index = 0;
    // Bounded Vulkan texel buffer handle (OpTypeImage Dim=Buffer).  Uniform
    // texel buffers are samplerBuffer/usamplerBuffer/isamplerBuffer
    // (OpImageFetch); storage texel buffers are imageBuffer (OpImageRead/
    // Write and R32 image atomics).  Both carry their storage-image descriptor
    // offset/format and synthesize a scalar coordinate into (x, 0).
    bool texel_buffer = false;
    bool uniform_texel = false;
    // Constant-bank byte offset (an immediate) or an LLVM i32 expression for
    // a dynamically selected image-array descriptor.
    std::string tex_desc;
    // Opaque storage-image handle (`layout(rgba8) uniform image2D`): the
    // constant-bank byte offset of the storage-image descriptor.  Array
    // elements select their descriptor fields at runtime through the
    // storage_image_*_array lowering.
    bool storage_image = false;
    uint32_t storage_desc = 0;
    bool storage_array = false;
    uint32_t storage_array_count = 0;
    std::string storage_array_index;
    // OpTypeImage Dim=1D / Arrayed=1 metadata for storage images.  1D images
    // take a scalar x coordinate (y fixed to 0); 1D array images take
    // ivec2(x, layer), mapped to the height/layer-count descriptor.
    bool storage_1d = false;
    bool storage_arrayed = false;
    aurora::BindingSlot::StorageFormat storage_format =
        aurora::BindingSlot::StorageFormat::Rgba8Unorm;
    std::vector<Emitted> comps;
    // Matrix values are scalarised column-major into `comps` with `rows`
    // entries per column.  `matrix` keeps them distinct from vectors: the
    // AISA data path is scalar either way, but matrix operations need shape.
    bool matrix = false;
    uint32_t rows = 0;
    // Flattened array value (OpConstantComposite/OpCopyLogical of an
    // OpTypeArray): `comps` holds the scalar components in element order.
    bool array_value = false;
    uint32_t array_count = 0;
    // Two-field aggregate result of OpIAddCarry/OpISubBorrow/OpUMulExtended/
    // OpSMulExtended.  `comps` holds the two field values (each may be a
    // scalar or a scalarised vector); OpCompositeExtract selects a field.
    bool tuple = false;
    // G6.2d provenance: a float loaded directly from fragment input
    // location `deriv_loc`, component `deriv_comp`.  Propagated through
    // OpCopyObject/OpCompositeExtract/OpVectorShuffle so dFdx(v.xy) works;
    // expressions that combine inputs lose it and derivative lowering fails
    // loudly instead of inventing a gradient.
    int deriv_loc = -1;
    uint32_t deriv_comp = 0;
    // G6.6f: screen-space derivative (d/dx, d/dy) of this scalar as LLVM
    // expression text.  Empty means "unknown" and implicit texture sampling
    // fails loudly.  A direct fragment-input load is resolved lazily from
    // deriv_loc/deriv_comp; flat-qualified fragment inputs (whose derivative
    // is zero / undefined in GLSL) and constants carry the literal zero.
    std::string gx;
    std::string gy;
    // True when the expression reads a flat-qualified fragment input.
    // Implicit texture LOD uses the zero derivative for these (matching the
    // sampled value being constant per primitive); explicit dFdx/dFdy/fwidth
    // still reject loudly because flat inputs have no interpolation plane.
    bool deriv_uses_flat = false;
    static constexpr const char* kZeroGrad = "0.000000e+00";

    bool is_vector() const {
        return !comps.empty() && !matrix && !tuple && !array_value;
    }
    bool is_array() const { return array_value; }
    bool is_matrix() const { return matrix; }
    uint32_t count() const {
        if (is_matrix() || array_value)
            return static_cast<uint32_t>(comps.size());
        return is_vector() ? static_cast<uint32_t>(comps.size()) : 1;
    }
    const Emitted& comp(uint32_t i) const {
        return (is_vector() || is_matrix() || array_value) ? comps[i] : *this;
    }
};

// A pointer being chased through OpAccessChain.  `llvm` is the current base
// SSA pointer; `const_offset` accumulates struct/vector offsets and `dyn`
// accumulates a dynamic byte offset for the cooperative-matrix intrinsics,
// which address memory explicitly instead of through a GEP.
// Scalar-slot backing for a Function/Private variable whose aggregate type
// contains pointer values.  Each pointer leaf owns its canonical component
// slots (StorageBuffer: addr[, base, end]; Workgroup: wg; Physical: addr).
struct PointerAggregateStorage {
    std::vector<std::vector<std::string>> leaves;
    std::vector<uint32_t> storages;
    std::vector<uint32_t> types;
};

struct Ptr {
    enum class Space {
        Function,
        Storage,
        Push,
        InlineUniform,
        Shared,
        StageIn,
        StageOut,
        InputBuiltin,
        Coop,
        SampledImage,
        StorageImage,
        TexelBuffer,
        ImageTexel,
        Physical,
    } space = Space::Function;
    uint32_t cur_type = 0;
    uint32_t storage = 0;
    uint32_t var_id = 0;
    std::string llvm;
    std::string dyn;
    int64_t const_offset = 0;
    // Inline uniform block (Ptr::Space::InlineUniform): constant-bank data
    // offset and layout descriptorCount (byte capacity).
    uint32_t inline_base = 0;
    uint32_t inline_capacity = 0;
    uint32_t builtin = 0;
    // Graphics staging pointer base byte offset; the @aurora.stage_in/out
    // call is emitted lazily at first use so many vertex inputs/outputs do
    // not keep an address pair live across the whole shader.
    uint32_t stage_base = 0;
    // Dynamic index terms into PushConstant memory.  AISA LDC has only an
    // immediate offset, so OpLoad expands a bounded set of candidate constant
    // offsets and selects with the runtime index(es).  Multiple terms (nested
    // dynamic arrays) are combined as a cartesian selection.
    struct PushDynTerm {
        std::string index;
        uint32_t stride = 0;
        uint32_t count = 0;
    };
    std::vector<PushDynTerm> push_dyn;
    // G6.2d: fragment input location when this pointer addresses a varying
    // (not a builtin). -1 for everything else.
    int32_t location = -1;
    uint32_t component = 0;
    uint32_t coop_tile = 0;
    std::string tex_desc;
    uint32_t storage_desc = 0;
    bool storage_array = false;
    uint32_t storage_array_count = 0;
    std::string storage_array_index;
    bool storage_1d = false;
    bool storage_arrayed = false;
    aurora::BindingSlot::StorageFormat storage_format =
        aurora::BindingSlot::StorageFormat::Rgba8Unorm;
    // OpTypeImage Dim=Buffer texel buffer variable: uniform (samplerBuffer)
    // versus storage (imageBuffer).
    bool texel_uniform = false;
    // OpImageTexelPointer result (Image storage class): the coordinate
    // expressions are consumed by the image atomic lowering.
    std::string texel_x;
    std::string texel_y;
    // G5.4 robust-buffer pointer provenance.  `base_llvm` is the original
    // descriptor base pointer and `range_llvm` the descriptor byte range;
    // `offset_expr` accumulates the total i64 byte offset from that base.
    std::string base_llvm;
    std::string range_llvm;
    std::string offset_expr;
    // G2.10: a storage-buffer pointer is 16-byte aligned until a constant or
    // dynamic offset can break that guarantee.  Whole-vector 128-bit lowering
    // is only used while this holds (device allocations are >=16-byte aligned).
    bool aligned16 = true;
    // Matrix stride when this pointer addresses a matrix (set from the struct
    // member's MatrixStride).  Zero means "packed columns" (local storage).
    // For RowMajor members this is the row stride; after selecting a column
    // vector it is still the stride between that vector's components.
    uint32_t matrix_stride = 0;
    bool matrix_row_major = false;
    // A struct member's MatrixStride/RowMajor layout propagates through
    // arrays of matrices until the matrix itself is reached.
    bool pending_matrix_layout = false;
    // Function-storage aggregate lowering: a matrix or vector variable is a
    // list of scalar allocas; `scalar_element` is the flattened element index.
    std::vector<std::string> scalars;
    uint32_t scalar_element = 0;
    // Dynamic vector-component indexing of Function-storage aggregates:
    // the selected per-component alloca is resolved with a select chain.
    bool dynamic_scalar = false;
    std::string dynamic_index;
    uint32_t dynamic_count = 0;
    uint32_t dynamic_base = 0;
    // This pointer came from a vector/matrix helper parameter.  Reads are
    // fine; writes would only update the caller's copy, so they are rejected.
    bool helper_aggregate = false;
    // A descriptor-array storage-buffer variable: the first OpAccessChain
    // index selects one of `descriptor_count` adjacent 16-byte descriptor
    // slots instead of indexing buffer memory.  PhysicalStorageBuffer
    // pointers are carried as inttoptr/ptrtoint around a 64-bit address.
    bool descriptor_array = false;
    uint32_t descriptor_count = 1;
    // Dynamic index into a scalarised Function/Private array (`scalars`).
    // dyn_index is an LLVM i32 expression; element i starts at scalar slot
    // i * dyn_stride.
    std::string dyn_index;
    uint32_t dyn_count = 0;
    uint32_t dyn_stride = 0;
    // Bounded variable-pointer value representation (SPV_KHR_variable_pointers).
    // A pointer-storage variable (Function/Private) whose pointee is another
    // pointer lives in dedicated scalar slots: StorageBuffer pointers carry a
    // 64-bit address plus, when robustBufferAccess is enabled, the [base,end)
    // window; Workgroup pointers carry a 32-bit shared-memory byte offset;
    // PhysicalStorageBuffer pointer slots keep the 64-bit BDA address.
    bool pointer_var = false;
    // A logical pointer value produced as a variable pointer by SPIR-V
    // (OpLoad from a pointer variable, OpSelect/OpPhi/OpFunctionCall,
    // OpPtrAccessChain, or an access chain derived from one).
    bool variable_pointer = false;
    // Function/Private variable whose (possibly nested) aggregate type
    // contains one or more pointer values.  The root Ptr carries the shared
    // slot storage; an access chain to one leaf yields a Ptr with
    // pointer_leaf=true and either a constant leaf index or an index SSA.
    bool pointer_aggregate = false;
    bool pointer_leaf = false;
    std::shared_ptr<PointerAggregateStorage> pa_storage;
    uint32_t pa_leaf_index = 0;
    std::string pa_index_expr;
    uint32_t ptr_storage_class = 0;
    uint32_t ptr_pointee_type = 0;
    std::string pv_addr_slot;
    std::string pv_base_slot;
    std::string pv_end_slot;
    std::string pv_wg_slot;
    // Canonical pointer-value components for an SSA pointer value.  These are
    // filled lazily by materialize_pointer_value() and preserved across
    // access chains (val_addr/val_wg are recomputed for derived pointers while
    // val_base/val_end remain the originating storage-buffer window).
    bool pointer_value_ready = false;
    uint32_t origin_var = 0;  // storage-buffer descriptor origin (0=unknown)
    std::string val_addr;
    std::string val_base;
    std::string val_end;
    std::string val_wg;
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
        : bytes_(data),
          size_(size),
          words_(reinterpret_cast<const uint32_t*>(data)),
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
        r.uses_bda = uses_bda_;
        r.uses_variable_pointers_storage_buffer = uses_vp_sb_;
        r.uses_variable_pointers = uses_vp_;
        r.uses_storage_buffer_16bit_access =
            storage16_.uses_storage_buffer;
        r.uses_uniform_and_storage_buffer_16bit_access =
            storage16_.uses_uniform_storage;
        r.uses_storage_push_constant_16 = storage16_.uses_push_constant;
        r.uses_storage_input_output_16 = storage16_.uses_input_output;
        r.uses_int16_capability = storage16_.int16_cap;
        r.uses_float16_capability = storage16_.float16_cap;

        r.requires_shader_draw_parameters =
            requires_shader_draw_parameters_;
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
            r.graphics.vertex_outputs.reserve(vertex_outputs_.size());
            for (const auto& kv : vertex_outputs_)
                r.graphics.vertex_outputs.push_back(kv.second);
            r.graphics.vertex_inputs.reserve(vertex_inputs_.size());
            for (const auto& kv : vertex_inputs_)
                r.graphics.vertex_inputs.push_back(kv.second);
            r.graphics.fragment_inputs.reserve(fragment_inputs_.size());
            for (const auto& kv : fragment_inputs_)
                r.graphics.fragment_inputs.push_back(kv.second);
            r.graphics.flat_input_locations.assign(
                flat_input_locations_.begin(), flat_input_locations_.end());
            r.graphics.noperspective_input_locations.assign(
                noperspective_input_locations_.begin(),
                noperspective_input_locations_.end());
            r.graphics.centroid_input_locations.assign(
                centroid_input_locations_.begin(),
                centroid_input_locations_.end());
            r.graphics.sample_input_locations.assign(
                sample_input_locations_.begin(),
                sample_input_locations_.end());
            r.graphics.has_derivatives = has_derivatives_;
            r.graphics.derivative_input_locations.assign(
                derivative_locations_.begin(), derivative_locations_.end());
            r.graphics.has_sample_builtins = has_sample_builtins_;
            r.graphics.sample_builtins_offset = sample_builtins_offset_;
            r.graphics.uses_sample_id = uses_sample_id_;
            r.graphics.uses_sample_position = uses_sample_position_;
            r.graphics.uses_sample_mask_in = uses_sample_mask_in_;
            r.graphics.has_primitive_id = uses_primitive_id_;
            r.graphics.primitive_id_offset =
                uses_primitive_id_ ? primitive_id_offset_ : 0u;
            r.graphics.has_sample_mask = has_sample_mask_;
            r.graphics.sample_mask_offset = sample_mask_offset_;
            r.graphics.has_position = has_position_;
            r.graphics.has_point_size = vertex_point_size_output_;
            r.graphics.point_size_offset = vertex_point_size_output_ ? 16u : 0u;
            r.graphics.has_viewport_index = vertex_viewport_index_output_;
            r.graphics.viewport_index_offset =
                vertex_viewport_index_output_ ? viewport_index_offset_ : 0u;
            r.graphics.uses_shader_draw_parameters =
                uses_shader_draw_parameters_;
            r.graphics.has_dual_source = fragment_dual_source_output_;
            r.graphics.dual_source_offset = dual_source_offset_;
            r.graphics.push_constant_bytes = push_bytes_;
            r.graphics.uses_view_index = uses_view_index_;
            r.graphics.has_discard = has_discard_;
            r.graphics.discard_offset = discard_offset_;
            r.graphics.has_frag_depth = has_frag_depth_;
            r.graphics.frag_depth_offset = frag_depth_offset_;
            r.graphics.early_fragment_tests = early_fragment_tests_;
            r.graphics.has_storage_side_effects = has_storage_side_effects_;
        }
        if (push_access_end_ > 0) {
            r.graphics.push_constant_access_offset = push_access_min_;
            r.graphics.push_constant_access_end = push_access_end_;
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
        if (!env_.init(bytes_, size_, error)) return false;
        spv_version_ = env_.version();
        size_t i = 5;
        while (i < nwords_) {
            const uint32_t w = words_[i];
            const uint16_t op = static_cast<uint16_t>(w & 0xFFFF);
            const uint16_t wc = static_cast<uint16_t>(w >> 16);
            if (wc == 0 || i + wc > nwords_)
                return fail(error, "malformed SPIR-V instruction stream");
            std::vector<uint32_t> args(words_ + i + 1, words_ + i + wc);
            if (op == OpDPdx || op == OpDPdy || op == OpFwidth ||
                op == OpDPdxFine || op == OpDPdyFine || op == OpFwidthFine ||
                op == OpDPdxCoarse || op == OpDPdyCoarse ||
                op == OpFwidthCoarse ||
                // G6.6f: implicit texture LOD consumes the fragment
                // derivative area even when the shader never spells out
                // dFdx/dFdy, so reserve it for these ops too.
                op == OpImageSampleImplicitLod ||
                op == OpImageSampleDrefImplicitLod)
                has_derivatives_ = true;
            if (!handle_instruction(op, args, error)) return false;
            i += wc;
        }
        if (in_function_) return fail(error, "SPIR-V function is not terminated");
        if (!saw_entry_) return fail(error, "shader has no entry point");
        if (!env_.finalize(error)) return false;
        if (!validate_entry_point_interface(error)) return false;
        return true;
    }

    bool validate_entry_point_interface(std::string* error) {
        for (uint32_t id : entry_interface_) {
            auto vit = variables_.find(id);
            if (vit != variables_.end()) continue;
            for (const Function& f : functions_)
                if (f.vars.count(id))
                    return fail(error,
                                "OpEntryPoint interface id %" +
                                    std::to_string(id) +
                                    " names a function-scoped variable, not "
                                    "a global OpVariable");
            return fail(error,
                        "OpEntryPoint interface id %" + std::to_string(id) +
                            " is not a declared global OpVariable");
        }
        // Input/Output variables statically referenced by the module's
        // functions must appear in the entry point interface list.
        std::set<uint32_t> used_io;
        std::set<uint32_t> io_vars;
        for (const auto& kv : variables_)
            if (kv.second.storage == StorageInput ||
                kv.second.storage == StorageOutput)
                io_vars.insert(kv.first);
        for (const Function& f : functions_)
            for (const Block& b : f.blocks)
                for (const Insn& ins : b.insns)
                    for (uint32_t arg : ins.args)
                        if (io_vars.count(arg)) used_io.insert(arg);
        for (uint32_t id : used_io)
            if (!entry_interface_seen_.count(id))
                return fail(error,
                            "Input/Output variable %" + std::to_string(id) +
                                " is used by the entry point but not listed "
                                "in the OpEntryPoint interface");
        return true;
    }

    bool handle_instruction(uint16_t op, const std::vector<uint32_t>& a,
                            std::string* error) {
        switch (op) {
            case OpCapability: {
                if (a.size() != 1)
                    return fail(error, "malformed OpCapability");
                if (!env_.add_capability(a[0], error)) return false;
                if (a[0] == 4427) {  // DrawParameters
                    has_draw_parameters_cap_ = true;
                    requires_shader_draw_parameters_ = true;
                }
                if (a[0] == kCapVariablePointersStorageBuffer) {
                    has_vp_sb_cap_ = true;
                    return true;
                }
                if (a[0] == kCapVariablePointers) {
                    // VariablePointers implies VariablePointersStorageBuffer.
                    has_vp_sb_cap_ = true;
                    has_vp_cap_ = true;
                    uses_vp_sb_ = true;
                    uses_vp_ = true;
                    uses_logical_pointer_values_ = true;
                    return true;
                }
                storage16_.handle_capability(a[0]);
                return true;
            }
            case OpMemoryModel:
                if (a.size() != 2)
                    return fail(error, "malformed OpMemoryModel");
                return env_.add_memory_model(a[0], a[1], error);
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
                if (!env_.has_memory_model())
                    return fail(error,
                                "OpEntryPoint appears before OpMemoryModel");
                saw_entry_ = true;
                exec_model_ = model;
                entry_id_ = a[1];
                size_t pos = 2;
                entry_name_ = decode_string(a, &pos);
                if (entry_name_.empty())
                    return fail(error, "OpEntryPoint name must not be empty");
                for (size_t k = pos; k < a.size(); ++k) {
                    if (!entry_interface_seen_.insert(a[k]).second)
                        return fail(error,
                                    "duplicate OpEntryPoint interface id %" +
                                        std::to_string(a[k]));
                    entry_interface_.push_back(a[k]);
                    interface_.insert(a[k]);
                }
                return true;
            }
            case OpExecutionMode: {
                if (a.size() < 2) return fail(error, "malformed OpExecutionMode");
                if (!saw_entry_)
                    return fail(error,
                                "OpExecutionMode appears before OpEntryPoint");
                if (a[0] != entry_id_)
                    return fail(error,
                                "OpExecutionMode targets id %" +
                                    std::to_string(a[0]) +
                                    " which is not the entry point");
                if (a[1] == 38)
                    return fail(error,
                                "LocalSizeId execution mode must be encoded "
                                "with OpExecutionModeId");
                if (a[1] == 17) {
                    if (exec_model_ != ExecutionModelGLCompute)
                        return fail(error,
                                    "LocalSize execution mode is only valid in "
                                    "GLCompute shaders");
                    if (a.size() != 5)
                        return fail(error, "malformed LocalSize execution mode");
                    if (has_local_size_literal_ || has_local_size_id_)
                        return fail(error,
                                    "LocalSize/LocalSizeId execution mode is "
                                    "declared more than once");
                    local_size_[0] = a[2];
                    local_size_[1] = a[3];
                    local_size_[2] = a[4];
                    has_local_size_literal_ = true;
                    return true;
                }
                if (a[1] == 7) {  // OriginUpperLeft
                    if (exec_model_ != ExecutionModelFragment)
                        return fail(error,
                                    "OriginUpperLeft execution mode is only "
                                    "valid in fragment shaders");
                    origin_upper_left_ = true;
                    return true;
                }
                if (a[1] == 8)  // OriginLowerLeft
                    return fail(error,
                                "OriginLowerLeft execution mode is not "
                                "allowed in the Vulkan SPIR-V environment");
                if (a[1] == 9) {  // EarlyFragmentTests
                    // Perform depth bounds/stencil/depth tests and occlusion
                    // sample counting before fragment shading.  The ICD
                    // implements the generic semantics on both backends; any
                    // FragDepth write has no effect on those early tests.
                    if (exec_model_ != ExecutionModelFragment)
                        return fail(error, "EarlyFragmentTests execution mode "
                                           "is only valid in fragment shaders");
                    early_fragment_tests_ = true;
                    return true;
                }
                if (a[1] == 12) {  // DepthReplacing (gl_FragDepth write)
                    if (exec_model_ != ExecutionModelFragment)
                        return fail(error, "DepthReplacing execution mode is "
                                           "only valid in fragment shaders");
                    return true;
                }
                if (a[1] == 14 || a[1] == 15 || a[1] == 16) {
                    // DepthGreater / DepthLess / DepthUnchanged are promises
                    // about FragDepth relative to the interpolated depth.
                    // They are accepted for fragment stages and may be
                    // combined with DepthReplacing; at most one relation is
                    // valid (SPIR-V validation rule).
                    if (exec_model_ != ExecutionModelFragment)
                        return fail(error, "depth relation execution mode " +
                                           std::to_string(a[1]) +
                                           " is only valid in fragment "
                                           "shaders");
                    if (depth_relation_ != 0 && depth_relation_ != a[1])
                        return fail(error,
                                    "conflicting fragment depth relation "
                                    "execution modes");
                    depth_relation_ = a[1];
                    return true;
                }
                return fail(error, "unsupported execution mode " +
                                       std::to_string(a[1]));
            }
            case OpExecutionModeId: {
                if (a.size() < 2)
                    return fail(error, "malformed OpExecutionModeId");
                if (env_.version() < kSpirvVersion12)
                    return fail(error,
                                "OpExecutionModeId requires SPIR-V 1.2 or "
                                "later");
                if (!saw_entry_)
                    return fail(error,
                                "OpExecutionModeId appears before "
                                "OpEntryPoint");
                if (a[0] != entry_id_)
                    return fail(error,
                                "OpExecutionModeId targets id %" +
                                    std::to_string(a[0]) +
                                    " which is not the entry point");
                if (a[1] == 38) {  // LocalSizeId
                    if (exec_model_ != ExecutionModelGLCompute)
                        return fail(error,
                                    "LocalSizeId execution mode is only valid "
                                    "in GLCompute shaders");
                    if (a.size() != 5)
                        return fail(error, "malformed LocalSizeId execution "
                                           "mode");
                    if (has_local_size_literal_ || has_local_size_id_)
                        return fail(error,
                                    "LocalSize/LocalSizeId execution mode is "
                                    "declared more than once");
                    local_size_id_[0] = a[2];
                    local_size_id_[1] = a[3];
                    local_size_id_[2] = a[4];
                    has_local_size_id_ = true;
                    return true;
                }
                return fail(error,
                            "OpExecutionModeId execution mode " +
                                std::to_string(a[1]) +
                                " is not supported (LocalSizeId only)");
            }
            case OpName: {
                if (a.size() >= 2) {
                    size_t pos = 1;
                    names_[a[0]] = decode_string(a, &pos);
                }
                return true;
            }
            case OpExtension: {
                if (a.empty())
                    return fail(error, "malformed OpExtension");
                size_t pos = 0;
                const std::string ext = decode_string(a, &pos);
                if (ext == "SPV_KHR_16bit_storage")
                    has_16bit_storage_extension_ = true;
                if (ext == "SPV_KHR_shader_draw_parameters")
                    requires_shader_draw_parameters_ = true;
                return env_.add_extension(ext, error);
            }
            case OpMemberName:
            case OpSource:
            case OpString:
            case OpLine:
            case OpNoLine:
            case OpModuleProcessed:
                return true;
            case OpSourceExtension: {
                // S5.3 clean-room compiler metadata: a module-level source
                // extension naming the default cache policy for global
                // load/store and texture instructions.  The numeric value is
                // emitted into the instruction sideband by the AISA backend:
                // 0 inherit, 1 default, 2 evict_first, 3 no_allocate; 4..7
                // and unknown/malformed spellings are rejected loudly here.
                size_t pos = 0;
                const std::string ext = decode_string(a, &pos);
                const std::string prefix = "AURORA.cache_policy=";
                if (ext.rfind(prefix, 0) != 0) return true;
                const std::string val = ext.substr(prefix.size());
                uint32_t code = 0;
                bool parsed = false;
                if (val == "inherit") { code = 0; parsed = true; }
                else if (val == "default") { code = 1; parsed = true; }
                else if (val == "evict_first") { code = 2; parsed = true; }
                else if (val == "no_allocate") { code = 3; parsed = true; }
                else if (!val.empty() &&
                         val.find_first_not_of("0123456789") ==
                             std::string::npos &&
                         val.size() <= 2) {
                    code = static_cast<uint32_t>(std::strtoul(val.c_str(),
                                                              nullptr, 10));
                    parsed = true;
                }
                if (!parsed || code >= 4) {
                    return fail(error,
                                "invalid AURORA.cache_policy SPIR-V metadata "
                                "'" + ext + "' (supported: inherit/default/"
                                "evict_first/no_allocate or 0..3; reserved 4..7 "
                                "and malformed values are rejected)");
                }
                if (has_cache_policy_ && cache_policy_ != code) {
                    return fail(error,
                                "conflicting AURORA.cache_policy metadata "
                                "declarations");
                }
                has_cache_policy_ = true;
                cache_policy_ = code;
                return true;
            }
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
            case OpTypeMatrix:
            case OpTypeRuntimeArray:
            case OpTypeArray:
            case OpTypeStruct:
            case OpTypePointer:
            case OpTypeFunction:
            case OpTypeCooperativeMatrixKHR:
                return handle_type(op, a, error);
            case OpTypeImage:
            case OpTypeSampler:
            case OpTypeSampledImage:
                return handle_type(op, a, error);
            case OpTypeOpaque:
                return fail(error,
                            "opaque SPIR-V types are not supported");
            case OpTypeForwardPointer:
                if (a.size() != 2)
                    return fail(error, "malformed OpTypeForwardPointer");
                return true;
            case OpConstant:
            case OpConstantTrue:
            case OpConstantFalse:
            case OpConstantComposite:
            case OpConstantNull:
            case OpSpecConstant:
            case OpSpecConstantTrue:
            case OpSpecConstantFalse:
            case OpSpecConstantComposite:
            case OpSpecConstantOp:
                return handle_constant(op, a, error);
            case OpDecorate:
            case OpMemberDecorate:
                return handle_decoration(op, a, error);
            case OpDecorateId:
                if (a.size() < 3)
                    return fail(error, "malformed OpDecorateId");
                return fail(error,
                            "OpDecorateId decoration " +
                                std::to_string(a[1]) +
                                " is not supported by the Aurora shader "
                                "front-end");
            case OpDecorateString:
            case OpMemberDecorateString:
                return fail(error,
                            "SPIR-V string decorations are not supported by "
                            "the Aurora shader front-end");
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
                    if (!cur_fn_)
                        return fail(error, "function variable outside a "
                                           "function");
                    if (cur_fn_->vars.count(a[1]) ||
                        variables_.count(a[1]))
                        return fail(error,
                                    "duplicate OpVariable result id " +
                                        std::to_string(a[1]));
                    cur_fn_->vars[a[1]] = v;
                } else {
                    if (variables_.count(a[1]))
                        return fail(error,
                                    "duplicate OpVariable result id " +
                                        std::to_string(a[1]));
                    variables_[a[1]] = v;
                }
                return true;
            }
            case OpFunction: {
                if (in_function_)
                    return fail(error, "nested OpFunction is malformed");
                if (a.size() < 4) return fail(error, "malformed OpFunction");
                in_function_ = true;
                Function f;
                f.id = a[1];
                f.return_type = a[0];
                functions_.push_back(std::move(f));
                cur_fn_ = &functions_.back();
                return true;
            }
            case OpFunctionParameter: {
                if (!in_function_ || !cur_fn_ || a.size() < 2)
                    return fail(error, "malformed OpFunctionParameter");
                cur_fn_->param_types.push_back(a[0]);
                cur_fn_->param_ids.push_back(a[1]);
                return true;
            }
            case OpFunctionEnd:
                if (!in_function_) return fail(error, "stray OpFunctionEnd");
                in_function_ = false;
                cur_fn_ = nullptr;
                return true;
            case OpLabel: {
                if (!in_function_ || !cur_fn_ || a.empty())
                    return fail(error, "stray OpLabel");
                Block b;
                b.id = a[0];
                cur_fn_->blocks.push_back(b);
                return true;
            }
            case OpNop:
                return true;
            default:
                if (!in_function_)
                    return fail(error,
                                "SPIR-V opcode " + std::to_string(op) +
                                    " is not supported at module scope");
                if (!cur_fn_ || cur_fn_->blocks.empty())
                    return fail(error,
                                "SPIR-V opcode " + std::to_string(op) +
                                    " appears outside a basic block");
                return append(op, a);
        }
    }

    bool append(uint16_t op, const std::vector<uint32_t>& args) {
        if (!cur_fn_ || cur_fn_->blocks.empty()) return false;
        Insn i;
        i.op = op;
        i.args = args;
        cur_fn_->blocks.back().insns.push_back(std::move(i));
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
                if (a[1] != 8 && a[1] != 16 && a[1] != 32 && a[1] != 64)
                    return fail(error, "unsupported SPIR-V integer width " +
                                           std::to_string(a[1]) +
                                           " (8/16/32/64 bits only)");
                if (a[1] == 8 && !env_.has_capability(CapInt8) &&
                    !env_.has_capability(CapStorageBuffer8BitAccess) &&
                    !env_.has_capability(
                        CapUniformAndStorageBuffer8BitAccess) &&
                    !env_.has_capability(CapStoragePushConstant8))
                    return fail(error,
                                "8-bit integer type requires SPIR-V "
                                "Int8 or an 8-bit storage capability");
                if (a[1] == 16 && !env_.has_capability(CapInt16) &&
                    !env_.has_capability(CapStorageBuffer16BitAccess) &&
                    !env_.has_capability(
                        CapUniformAndStorageBuffer16BitAccess) &&
                    !env_.has_capability(CapStoragePushConstant16) &&
                    !env_.has_capability(CapStorageInputOutput16))
                    return fail(error,
                                "16-bit integer type requires SPIR-V "
                                "Int16 or a 16-bit storage capability");
                if (a[1] == 64 && !env_.has_capability(CapInt64) &&
                    !env_.has_capability(CapInt64Atomics))
                    return fail(error,
                                "64-bit integer type requires SPIR-V "
                                "Int64 capability");
                if (a[2] != 0 && a[2] != 1)
                    return fail(error,
                                "malformed OpTypeInt signedness " +
                                    std::to_string(a[2]));
                t.kind = Type::Int;
                t.width = a[1];
                t.is_signed = a[2] != 0;
                break;
            case OpTypeFloat:
                if (a.size() < 2) return fail(error, "malformed OpTypeFloat");
                if (a[1] == 64)
                    return fail(error,
                                "Float64 (64-bit floating-point) types are "
                                "not supported by the Aurora shader front-end");
                if (a[1] == 16 &&
                    !env_.has_capability(CapFloat16) &&
                    !env_.has_capability(CapFloat16Buffer) &&
                    !env_.has_capability(CapStorageBuffer16BitAccess) &&
                    !env_.has_capability(
                        CapUniformAndStorageBuffer16BitAccess) &&
                    !env_.has_capability(CapStoragePushConstant16) &&
                    !env_.has_capability(CapStorageInputOutput16))
                    return fail(error,
                                "16-bit float type requires SPIR-V Float16 "
                                "or a 16-bit storage capability");
                if (a[1] != 16 && a[1] != 32)
                    return fail(error, "unsupported SPIR-V float width " +
                                           std::to_string(a[1]) +
                                           " (16/32 bits only; Float64 is "
                                           "not supported)");
                t.kind = Type::Float;
                t.width = a[1];
                break;
            case OpTypeVector:
                if (a.size() < 3) return fail(error, "malformed OpTypeVector");
                if (a[2] < 2 || a[2] > 4)
                    return fail(error,
                                "unsupported SPIR-V vector component count " +
                                    std::to_string(a[2]) +
                                    " (2..4 components only)");
                t.kind = Type::Vector;
                t.elem = a[1];
                t.count = a[2];
                break;
            case OpTypeMatrix:
                if (a.size() < 3) return fail(error, "malformed OpTypeMatrix");
                if (a[2] < 2 || a[2] > 4)
                    return fail(error,
                                "unsupported SPIR-V matrix column count " +
                                    std::to_string(a[2]) +
                                    " (2..4 columns only)");
                t.kind = Type::Matrix;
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
                if (a[1] == StoragePhysicalStorageBuffer &&
                    !env_.has_capability(CapPhysicalStorageBufferAddresses))
                    return fail(error,
                                "PhysicalStorageBuffer pointer requires "
                                "SPIR-V PhysicalStorageBufferAddresses "
                                "capability");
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
                if (!env_.has_capability(CapCooperativeMatrixKHR))
                    return fail(error,
                                "OpTypeCooperativeMatrixKHR requires SPIR-V "
                                "CooperativeMatrixKHR capability");
                if (!env_.has_extension("SPV_KHR_cooperative_matrix"))
                    return fail(error,
                                "OpTypeCooperativeMatrixKHR requires the "
                                "SPV_KHR_cooperative_matrix extension");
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

    bool handle_spec_constant_op(const std::vector<uint32_t>& a,
                                 std::string* error) {
        if (a.size() < 4)
            return fail(error, "malformed OpSpecConstantOp");
        const uint32_t result_type = a[0];
        const uint32_t result_id = a[1];
        const uint32_t opcode = a[2];
        const Type* rt = type_of(result_type);
        if (!rt)
            return fail(error,
                        "OpSpecConstantOp result type is unknown (id " +
                            std::to_string(result_type) + ")");
        const bool result_bool = rt->kind == Type::Bool;
        const bool result_int = rt->kind == Type::Int &&
                                (rt->width == 32 || rt->width == 64);
        if (!result_bool && !result_int)
            return fail(error,
                        "OpSpecConstantOp supports scalar 32/64-bit integer "
                        "and boolean result types only");
        auto const_scalar = [&](uint32_t id, uint64_t* value,
                                const Type** ty_out) -> bool {
            auto cit = constants_.find(id);
            if (cit == constants_.end() || cit->second.composite ||
                cit->second.words.empty())
                return false;
            const Constant& c = cit->second;
            const Type* t = type_of(c.type);
            if (!t) return false;
            uint64_t v = 0;
            if (t->kind == Type::Bool) {
                v = c.words[0] & 1u;
            } else if (t->kind == Type::Int &&
                       (t->width == 32 || t->width == 64)) {
                v = c.words[0];
                if (t->width == 64) {
                    if (c.words.size() < 2) return false;
                    v |= static_cast<uint64_t>(c.words[1]) << 32;
                }
                if (t->width == 32) v &= 0xFFFFFFFFull;
            } else {
                return false;
            }
            *value = v;
            if (ty_out) *ty_out = t;
            return true;
        };
        auto operand = [&](size_t idx, uint64_t* value, const Type** ty,
                           uint32_t* width) -> bool {
            if (3 + idx >= a.size())
                return fail(error, "OpSpecConstantOp is missing operand " +
                                       std::to_string(idx));
            const uint32_t id = a[3 + idx];
            if (!const_scalar(id, value, ty))
                return fail(error,
                            "OpSpecConstantOp operand %" + std::to_string(id) +
                                " is not a scalar 32/64-bit integer/boolean "
                                "constant");
            *width = ((*ty)->kind == Type::Bool) ? 1u : (*ty)->width;
            return true;
        };
        auto mask_for = [](uint32_t bits) -> uint64_t {
            return bits == 64 ? ~uint64_t(0)
                              : (bits == 32 ? 0xFFFFFFFFull : 1ull);
        };
        auto sx = [](uint64_t v, uint32_t bits) -> int64_t {
            if (bits == 32)
                return static_cast<int64_t>(static_cast<int32_t>(
                    static_cast<uint32_t>(v)));
            return static_cast<int64_t>(v);
        };
        auto put_result = [&](uint64_t v) {
            Constant c;
            c.type = result_type;
            c.composite = false;
            if (result_bool) {
                c.words = {v ? 1u : 0u};
            } else {
                c.words.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFull));
                if (rt->width == 64)
                    c.words.push_back(static_cast<uint32_t>(v >> 32));
            }
            constants_[result_id] = c;
        };
        const uint32_t rbits = result_bool ? 1u : rt->width;
        uint64_t a0 = 0, a1 = 0, a2 = 0;
        const Type* t0 = nullptr;
        const Type* t1 = nullptr;
        const Type* t2 = nullptr;
        uint32_t w0 = 0, w1 = 0, w2 = 0;
        auto need2 = [&]() -> bool {
            return operand(0, &a0, &t0, &w0) &&
                   operand(1, &a1, &t1, &w1);
        };
        switch (opcode) {
            case OpIAdd:
                if (!need2()) return false;
                put_result((a0 + a1) & mask_for(rbits));
                return true;
            case OpISub:
                if (!need2()) return false;
                put_result((a0 - a1) & mask_for(rbits));
                return true;
            case OpIMul:
                if (!need2()) return false;
                put_result((a0 * a1) & mask_for(rbits));
                return true;
            case OpUDiv:
            case OpUMod: {
                if (!need2()) return false;
                if (a1 == 0)
                    return fail(error,
                                "OpSpecConstantOp division by zero");
                put_result(opcode == OpUDiv ? (a0 / a1) : (a0 % a1));
                return true;
            }
            case OpSDiv:
            case OpSRem:
            case OpSMod: {
                if (!need2()) return false;
                const uint32_t bits = w0 == 64 ? 64u : 32u;
                const int64_t sa = sx(a0, bits);
                const int64_t sb = sx(a1, bits);
                if (sb == 0)
                    return fail(error,
                                "OpSpecConstantOp division by zero");
                const bool min_neg =
                    (bits == 32 &&
                     sa == static_cast<int64_t>(INT32_MIN) && sb == -1) ||
                    (bits == 64 &&
                     sa == std::numeric_limits<int64_t>::min() && sb == -1);
                int64_t r = 0;
                if (opcode == OpSDiv) {
                    r = min_neg ? sa : sa / sb;
                } else if (opcode == OpSRem) {
                    r = min_neg ? 0 : (sa % sb);
                } else {
                    if (min_neg) {
                        r = 0;
                    } else {
                        const int64_t rem = sa % sb;
                        r = rem;
                        if (r != 0 && ((r < 0) != (sb < 0))) r += sb;
                    }
                }
                put_result(static_cast<uint64_t>(r) & mask_for(bits));
                return true;
            }
            case OpSNegate:
                if (!operand(0, &a0, &t0, &w0)) return false;
                put_result((~a0 + 1ull) & mask_for(rbits));
                return true;
            case OpNot:
                if (!operand(0, &a0, &t0, &w0)) return false;
                put_result((~a0) & mask_for(rbits));
                return true;
            case OpBitwiseAnd:
            case OpLogicalAnd:
                if (!need2()) return false;
                put_result((a0 & a1) & mask_for(rbits));
                return true;
            case OpBitwiseOr:
            case OpLogicalOr:
                if (!need2()) return false;
                put_result((a0 | a1) & mask_for(rbits));
                return true;
            case OpBitwiseXor:
                if (!need2()) return false;
                put_result((a0 ^ a1) & mask_for(rbits));
                return true;
            case OpLogicalNot:
                if (!operand(0, &a0, &t0, &w0)) return false;
                put_result((a0 & 1u) ? 0u : 1u);
                return true;
            case OpLogicalEqual:
            case OpLogicalNotEqual:
            case OpIEqual:
            case OpINotEqual:
                if (!need2()) return false;
                if (opcode == OpIEqual || opcode == OpINotEqual) {
                    const uint32_t bits = w0 == 64 ? 64u : 32u;
                    const uint64_t m = mask_for(bits);
                    const bool eq = (a0 & m) == (a1 & m);
                    put_result((opcode == OpIEqual) == eq ? 1u : 0u);
                } else {
                    const bool eq = (a0 & 1u) == (a1 & 1u);
                    put_result((opcode == OpLogicalEqual) == eq ? 1u : 0u);
                }
                return true;
            case OpUGreaterThan:
            case OpUGreaterThanEqual:
            case OpULessThan:
            case OpULessThanEqual:
            case OpSGreaterThan:
            case OpSGreaterThanEqual:
            case OpSLessThan:
            case OpSLessThanEqual: {
                if (!need2()) return false;
                const uint32_t bits = w0 == 64 ? 64u : 32u;
                const uint64_t m = mask_for(bits);
                const uint64_t ua = a0 & m, ub = a1 & m;
                const int64_t sa = sx(a0, bits), sb = sx(a1, bits);
                bool truth = false;
                switch (opcode) {
                    case OpUGreaterThan: truth = ua > ub; break;
                    case OpUGreaterThanEqual: truth = ua >= ub; break;
                    case OpULessThan: truth = ua < ub; break;
                    case OpULessThanEqual: truth = ua <= ub; break;
                    case OpSGreaterThan: truth = sa > sb; break;
                    case OpSGreaterThanEqual: truth = sa >= sb; break;
                    case OpSLessThan: truth = sa < sb; break;
                    default: truth = sa <= sb; break;
                }
                put_result(truth ? 1u : 0u);
                return true;
            }
            case OpShiftLeftLogical:
            case OpShiftRightLogical:
            case OpShiftRightArithmetic: {
                if (!need2()) return false;
                const uint32_t bits = rbits == 64 ? 64u : 32u;
                if (a1 >= bits)
                    return fail(error,
                                "OpSpecConstantOp shift amount " +
                                    std::to_string(a1) +
                                    " is outside the " +
                                    std::to_string(bits) + "-bit width");
                const uint64_t m = mask_for(bits);
                const uint64_t va = a0 & m;
                uint64_t res = 0;
                if (opcode == OpShiftLeftLogical) {
                    res = (va << a1) & m;
                } else if (opcode == OpShiftRightLogical) {
                    res = (va >> a1) & m;
                } else {
                    const int64_t sv = sx(va, bits);
                    res = static_cast<uint64_t>(sv >> a1) & m;
                }
                put_result(res);
                return true;
            }
            case OpSelect: {
                if (!operand(0, &a0, &t0, &w0) ||
                    !operand(1, &a1, &t1, &w1) ||
                    !operand(2, &a2, &t2, &w2))
                    return false;
                put_result((a0 & 1u) ? a1 : a2);
                return true;
            }
            case OpUConvert:
            case OpSConvert:
            case OpBitcast: {
                if (!operand(0, &a0, &t0, &w0)) return false;
                put_result(a0 & mask_for(rbits));
                return true;
            }
            case OpCompositeExtract: {
                if (a.size() < 5)
                    return fail(error,
                                "malformed OpSpecConstantOp CompositeExtract");
                uint32_t cur = a[3];
                for (size_t k = 4; k < a.size(); ++k) {
                    auto cit = constants_.find(cur);
                    if (cit == constants_.end() || !cit->second.composite)
                        return fail(error,
                                    "OpSpecConstantOp CompositeExtract "
                                    "operand is not a composite constant");
                    const uint32_t idx = a[k];
                    if (idx >= cit->second.words.size())
                        return fail(error,
                                    "OpSpecConstantOp CompositeExtract index "
                                    "out of range");
                    cur = cit->second.words[idx];
                }
                uint64_t value = 0;
                const Type* cty = nullptr;
                if (!const_scalar(cur, &value, &cty))
                    return fail(error,
                                "OpSpecConstantOp CompositeExtract result is "
                                "not a scalar 32/64-bit integer/boolean "
                                "constant");
                put_result(value & mask_for(rbits));
                return true;
            }
            default:
                return fail(error,
                            "OpSpecConstantOp opcode " +
                                std::to_string(opcode) +
                                " is not supported (bounded scalar 32/64-bit "
                                "integer/boolean arithmetic, bitwise, shift, "
                                "compare, logical, select and convert ops)");
        }
    }

    bool handle_constant(uint16_t op, const std::vector<uint32_t>& a,
                         std::string* error) {
        if (a.size() < 2) return fail(error, "malformed constant");
        if (op == OpSpecConstantOp) {
            spec_constant_ids_.insert(a[1]);
            spec_op_results_.insert(a[1]);
            // Keep the original operands so a specialization override of an
            // operand can re-fold this operation during prepare().
            spec_op_records_.push_back({a[1], a});
            return handle_spec_constant_op(a, error);
        }
        Constant c;
        c.type = a[0];
        c.composite = (op == OpConstantComposite ||
                       op == OpSpecConstantComposite);
        if (op == OpConstantTrue || op == OpConstantFalse ||
            op == OpSpecConstantTrue || op == OpSpecConstantFalse) {
            c.words = {(op == OpConstantTrue || op == OpSpecConstantTrue) ? 1u
                                                                         : 0u};
        } else if (op == OpConstantNull) {
            c.words = {0u};
            c.null_constant = true;
        } else {
            c.words.assign(a.begin() + 2, a.end());
        }
        const bool is_spec =
            op == OpSpecConstant || op == OpSpecConstantTrue ||
            op == OpSpecConstantFalse || op == OpSpecConstantComposite;
        if (is_spec) {
            spec_constant_ids_.insert(a[1]);
            if (op == OpSpecConstantComposite)
                spec_composite_ids_.insert(a[1]);
        }
        constants_[a[1]] = c;
        return true;
    }

    static bool known_benign_decoration(uint32_t dec) {
        switch (dec) {
            case DecRelaxedPrecision:
            case DecRowMajor:
            case DecColMajor:
            case DecInvariant:
            case DecRestrict:
            case DecAliased:
            case DecVolatile:
            case DecCoherent:
            case DecNonWritable:
            case DecNonReadable:
            case DecNoContraction:
            case DecComponent:
            case DecNonUniform:
            case DecRestrictPointer:
            case DecAliasedPointer:
            case DecNoSignedWrap:
            case DecNoUnsignedWrap:
                return true;
            default:
                return false;
        }
    }

    bool handle_decoration(uint16_t op, const std::vector<uint32_t>& a,
                           std::string* error) {
        if (a.size() < 2) return fail(error, "malformed decoration");
        const uint32_t target = a[0];
        if (op == OpDecorate && a.size() >= 3 && a[1] == DecSpecId) {
            Decoration& d = decorations_[target];
            if (d.has_spec_id)
                return fail(error,
                            "duplicate SpecId decoration on SPIR-V id " +
                                std::to_string(target));
            d.has_spec_id = true;
            d.spec_id = a[2];
            return true;
        }
        if (op == OpMemberDecorate) {
            if (a.size() < 3) return fail(error, "malformed OpMemberDecorate");
            const uint32_t member = a[1];
            const uint32_t dec = a[2];
            if (dec == DecOffset) {
                if (a.size() < 4)
                    return fail(error, "malformed Offset member decoration");
                decorations_[target].member_offsets[member] = a[3];
            } else if (dec == DecBuiltIn) {
                if (a.size() < 4)
                    return fail(error, "malformed BuiltIn member decoration");
                if (decorations_[target].member_builtins.count(member))
                    return fail(error,
                                "duplicate BuiltIn decoration on member " +
                                    std::to_string(member) + " of SPIR-V id " +
                                    std::to_string(target));
                decorations_[target].member_builtins[member] = a[3];
            } else if (dec == DecMatrixStride) {
                if (a.size() < 4)
                    return fail(error,
                                "malformed MatrixStride member decoration");
                decorations_[target].member_matrix_strides[member] = a[3];
            } else if (dec == DecRowMajor) {
                decorations_[target].member_row_major.insert(member);
            } else if (!known_benign_decoration(dec)) {
                return fail(error,
                            "unsupported SPIR-V member decoration " +
                                std::to_string(dec));
            }
            return true;
        }
        const uint32_t dec = a[1];
        Decoration& d = decorations_[target];
        auto need_operand = [&](const char* name) -> bool {
            if (a.size() < 3)
                return fail(error,
                            std::string("malformed ") + name + " decoration");
            return true;
        };
        switch (dec) {
            case DecBlock: d.block = true; break;
            case DecBufferBlock: d.buffer_block = true; break;
            case DecArrayStride:
                if (!need_operand("ArrayStride")) return false;
                d.has_stride = true;
                d.array_stride = a[2];
                break;
            case DecMatrixStride:
                if (!need_operand("MatrixStride")) return false;
                d.has_matrix_stride = true;
                d.matrix_stride = a[2];
                break;
            case DecBuiltIn:
                if (a.size() < 3)
                    return fail(error, "malformed BuiltIn decoration");
                if (d.has_builtin)
                    return fail(error,
                                "duplicate BuiltIn decoration on SPIR-V id " +
                                    std::to_string(target));
                d.has_builtin = true;
                d.builtin = a[2];
                break;
            case DecLocation:
                if (!need_operand("Location")) return false;
                d.has_location = true;
                d.location = a[2];
                break;
            case DecIndex:
                if (!need_operand("Index")) return false;
                d.has_index = true;
                d.index = a[2];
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
                if (!need_operand("Binding")) return false;
                d.has_binding = true;
                d.binding = a[2];
                break;
            case DecDescriptorSet:
                if (!need_operand("DescriptorSet")) return false;
                d.has_set = true;
                d.set = a[2];
                break;
            case DecInputAttachmentIndex:
                if (!need_operand("InputAttachmentIndex")) return false;
                d.has_input_attachment_index = true;
                d.input_attachment_index = a[2];
                break;
            case DecFPRoundingMode:
                if (a.size() < 3)
                    return fail(error, "malformed FPRoundingMode decoration");
                if (d.has_fp_rounding)
                    return fail(error,
                                "duplicate FPRoundingMode decoration on "
                                "SPIR-V id " + std::to_string(target));
                if (a[2] != 0 && a[2] != 1)
                    return fail(error,
                                "FPRoundingMode " + std::to_string(a[2]) +
                                    " is not supported (Vulkan allows only "
                                    "RTE (0) and RTZ (1) for shader modules)");
                d.has_fp_rounding = true;
                d.fp_rounding = a[2];
                break;
            default:
                if (!known_benign_decoration(dec))
                    return fail(error,
                                "unsupported SPIR-V decoration " +
                                    std::to_string(dec));
                break;
        }
        return true;
    }

    // ----- type helpers ----------------------------------------------------
    const Type* type_of(uint32_t id) const {
        auto it = types_.find(id);
        return it == types_.end() ? nullptr : &it->second;
    }
    // Type id of an SSA value or constant, recorded while lowering and
    // parsing.  Used where an instruction's result type does not describe its
    // operand (OpGroupNonUniformAllEqual, whose result is bool).
    uint32_t value_type_id(uint32_t id) const {
        auto vit = value_type_ids_.find(id);
        if (vit != value_type_ids_.end()) return vit->second;
        auto cit = constants_.find(id);
        if (cit != constants_.end()) return cit->second.type;
        return 0;
    }
    // Batch-15 R1: a Uniform storage-class block must point (possibly via
    // descriptor arrays) at a struct carrying the Block decoration.
    bool has_uniform_block_decoration(uint32_t type_id) const {
        uint32_t id = type_id;
        for (int depth = 0; depth < 4; ++depth) {
            auto dit = decorations_.find(id);
            if (dit != decorations_.end() && dit->second.block) return true;
            const Type* t = type_of(id);
            if (!t || (t->kind != Type::Array &&
                       t->kind != Type::RuntimeArray))
                return false;
            id = t->elem;
        }
        return false;
    }
    bool has_buffer_block_decoration(uint32_t type_id) const {
        uint32_t id = type_id;
        for (int depth = 0; depth < 4; ++depth) {
            auto dit = decorations_.find(id);
            if (dit != decorations_.end() && dit->second.buffer_block)
                return true;
            const Type* t = type_of(id);
            if (!t || (t->kind != Type::Array &&
                       t->kind != Type::RuntimeArray))
                return false;
            id = t->elem;
        }
        return false;
    }
    bool constant_u32(uint32_t id, uint32_t* out) const {
        auto it = constants_.find(id);
        if (it == constants_.end() || it->second.words.empty()) return false;
        *out = it->second.words[0];
        return true;
    }
    // Sampled-image component type from an OpTypeImage.  Supported are
    // 32-bit float (sampler2D/sampler2DShadow), 32-bit unsigned (usampler2D)
    // and 32-bit signed (isampler2D).  The sampled type drives both result
    // type validation and the integer TEX/TLD intrinsic selection.
    bool sampled_type_info(const Type* image, bool* is_int, bool* is_signed,
                           const std::string& label,
                           std::string* error) const {
        if (!image || image->kind != Type::Image)
            return fail(error, label + " has no OpTypeImage");
        const Type* st = type_of(image->elem);
        if (!st)
            return fail(error, label + " has an unknown sampled type");
        if (st->kind == Type::Float && st->width == 32) {
            *is_int = false;
            *is_signed = false;
            return true;
        }
        if (st->kind == Type::Int && st->width == 32) {
            *is_int = true;
            *is_signed = st->is_signed;
            return true;
        }
        return fail(error, label +
                               " has an unsupported sampled type (only "
                               "32-bit float/uint/int sampled images are "
                               "supported)");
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
    // Matrix shape helpers.  A matrix type's `elem` is its column vector type
    // and `count` is the number of columns.
    uint32_t matrix_rows(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Matrix) return 0;
        const Type* col = type_of(t->elem);
        return col && col->kind == Type::Vector ? col->count : 0;
    }
    uint32_t matrix_cols(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        return t && t->kind == Type::Matrix ? t->count : 0;
    }
    // Column stride of a matrix in memory.  An explicit MatrixStride/ArrayStride
    // wins; otherwise std430's natural stride is used (vec2 -> 8, vec3/vec4 ->
    // 16).  Local matrices are packed and never use this path.
    uint32_t matrix_stride(uint32_t type_id) const {
        auto dit = decorations_.find(type_id);
        if (dit != decorations_.end()) {
            if (dit->second.has_matrix_stride && dit->second.matrix_stride)
                return dit->second.matrix_stride;
            if (dit->second.has_stride && dit->second.array_stride)
                return dit->second.array_stride;
        }
        const uint32_t rows = matrix_rows(type_id);
        if (rows == 0) return 0;
        return rows <= 2 ? rows * 4 : 16;
    }
    // Find the matrix at the end of a (possibly nested) array type.  SPIR-V
    // puts MatrixStride/RowMajor on the struct member, so array-of-matrix
    // members inherit the same layout.
    uint32_t matrix_leaf_type(uint32_t type_id) const {
        for (int depth = 0; depth < 8; ++depth) {
            const Type* t = type_of(type_id);
            if (!t) return 0;
            if (t->kind == Type::Matrix) return type_id;
            if (t->kind != Type::Array && t->kind != Type::RuntimeArray)
                return 0;
            type_id = t->elem;
        }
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
            case Type::Matrix:
                return matrix_cols(type_id) * matrix_stride(type_id);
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
                    const uint32_t sz = [&] {
                        const Type* mt = type_of(t->members[m]);
                        if (mt && mt->kind == Type::Matrix && dit !=
                            decorations_.end() &&
                            dit->second.member_matrix_strides.count(mi)) {
                            const uint32_t stride =
                                dit->second.member_matrix_strides.at(mi);
                            const bool row_major =
                                dit->second.member_row_major.count(mi) != 0;
                            const uint32_t extent =
                                row_major ? matrix_rows(t->members[m])
                                          : matrix_cols(t->members[m]);
                            return extent * stride;
                        }
                        return size_bytes(t->members[m]);
                    }();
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

    // ----- bounded variable pointers (SPV_KHR_variable_pointers) ----------
    // Logical pointer values are restricted by SPIR-V to StorageBuffer and
    // Workgroup storage classes; PhysicalStorageBuffer pointer values remain
    // on the existing BDA path.  Pointer-valued variables/parameters/phis/
    // selects/loads/stores/access chains are supported in compute shaders
    // only.  The feature bits are recorded for ICD pipeline gating.
    static bool supported_pointer_value_storage(uint32_t storage) {
        return storage == StorageStorageBuffer ||
               storage == StorageWorkgroup ||
               storage == StoragePhysicalStorageBuffer;
    }

    // SPIR-V variable-pointer restrictions (SPIR-V 1.3+ extension rules):
    // a logical variable pointer must not point to an object that is or
    // contains an OpTypeMatrix (including a matrix column/element), and must
    // not point to an array of structures decorated Block/BufferBlock.
    bool type_contains_matrix(uint32_t type_id, int depth = 0) const {
        if (depth > 32) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Matrix) return true;
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                if (type_contains_matrix(m, depth + 1)) return true;
            return false;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray)
            return type_contains_matrix(t->elem, depth + 1);
        return false;
    }

    bool is_block_structure(uint32_t type_id) const {
        auto dit = decorations_.find(type_id);
        if (dit == decorations_.end()) return false;
        return dit->second.block || dit->second.buffer_block;
    }

    bool type_is_array_of_block_structure(uint32_t type_id,
                                          int depth = 0) const {
        if (depth > 32) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Struct) return false;
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray) {
            const Type* elem = type_of(t->elem);
            if (!elem) return false;
            if (elem->kind == Type::Struct)
                return is_block_structure(t->elem);
            if (elem->kind == Type::Array ||
                elem->kind == Type::RuntimeArray)
                return type_is_array_of_block_structure(t->elem, depth + 1);
        }
        return false;
    }

    bool constant_is_null(uint32_t id) const {
        auto cit = constants_.find(id);
        return cit != constants_.end() && cit->second.null_constant;
    }

    bool type_contains_logical_pointer_value(uint32_t type_id,
                                             int depth = 0) const {
        if (depth > 16) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Pointer)
            return t->width == StorageStorageBuffer ||
                   t->width == StorageWorkgroup;
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                if (type_contains_logical_pointer_value(m, depth + 1))
                    return true;
            return false;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray ||
            t->kind == Type::Vector || t->kind == Type::Matrix)
            return type_contains_logical_pointer_value(t->elem, depth + 1);
        return false;
    }

    bool type_contains_pointer_value(uint32_t type_id, int depth = 0) const {
        if (depth > 16) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        if (t->kind == Type::Pointer) return true;
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                if (type_contains_pointer_value(m, depth + 1)) return true;
            return false;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray)
            return type_contains_pointer_value(t->elem, depth + 1);
        if (t->kind == Type::Vector || t->kind == Type::Matrix)
            return type_contains_pointer_value(t->elem, depth + 1);
        return false;
    }

    uint32_t pointer_leaf_count(uint32_t type_id, int depth = 0) const {
        if (depth > 16) return 0;
        const Type* t = type_of(type_id);
        if (!t) return 0;
        if (t->kind == Type::Pointer)
            return supported_pointer_value_storage(t->width) ? 1u : 0u;
        if (t->kind == Type::Struct) {
            uint64_t total = 0;
            for (uint32_t m : t->members) {
                const uint32_t n = pointer_leaf_count(m, depth + 1);
                if (n == 0 && type_contains_pointer_value(m, depth + 1))
                    return 0;  // unsupported nested pointer aggregate shape
                total += n;
                if (total > 4096) return 0;
            }
            return static_cast<uint32_t>(total);
        }
        if (t->kind == Type::Array) {
            const uint32_t elem = pointer_leaf_count(t->elem, depth + 1);
            if (elem == 0 && type_contains_pointer_value(t->elem, depth + 1))
                return 0;
            const uint64_t total = static_cast<uint64_t>(elem) * t->count;
            if (total > 4096) return 0;
            return static_cast<uint32_t>(total);
        }
        if (t->kind == Type::RuntimeArray) return 0;
        return 0;
    }

    void collect_pointer_types(uint32_t type_id,
                               std::vector<uint32_t>* out,
                               int depth = 0) const {
        if (depth > 16 || !out) return;
        const Type* t = type_of(type_id);
        if (!t) return;
        if (t->kind == Type::Pointer) {
            out->push_back(type_id);
            return;
        }
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                collect_pointer_types(m, out, depth + 1);
            return;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray ||
            t->kind == Type::Vector || t->kind == Type::Matrix)
            collect_pointer_types(t->elem, out, depth + 1);
    }

    bool validate_pointer_value_type(uint32_t type_id, const char* what,
                                     std::string* error) {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Pointer)
            return fail(error, std::string(what) +
                                   " requires a pointer type");
        const uint32_t sc = t->width;
        if (!supported_pointer_value_storage(sc))
            return fail(error,
                        std::string(what) + " uses unsupported pointer storage "
                        "class " + std::to_string(sc) +
                        " (only StorageBuffer, Workgroup and "
                        "PhysicalStorageBuffer pointer values are supported)");
        const Type* pointee = type_of(t->elem);
        if (!pointee)
            return fail(error, std::string(what) +
                                   " has an unknown pointee type");
        if (pointee->kind == Type::Pointer)
            return fail(error, std::string(what) +
                                   " cannot be a pointer to a pointer value");
        if (pointee->kind == Type::Matrix)
            return fail(error, std::string(what) +
                                   " pointer to a matrix is not supported");
        if (sc == StorageStorageBuffer || sc == StorageWorkgroup) {
            if (exec_model_ != ExecutionModelGLCompute)
                return fail(error,
                            std::string(what) +
                                " (variable pointers) is supported only in "
                                "GLCompute shaders");
            if (type_contains_matrix(t->elem))
                return fail(error,
                            std::string(what) +
                                " must not point to an object containing an "
                                "OpTypeMatrix");
            if (type_is_array_of_block_structure(t->elem))
                return fail(error,
                            std::string(what) +
                                " must not point to an array of Block/"
                                "BufferBlock structures");
        }
        if (sc == StorageStorageBuffer) {
            if (!has_vp_sb_cap_)
                return fail(error,
                            std::string(what) +
                                " uses a StorageBuffer pointer value but "
                                "OpCapability VariablePointersStorageBuffer or "
                                "VariablePointers is not declared");
            uses_vp_sb_ = true;
            uses_logical_pointer_values_ = true;
        } else if (sc == StorageWorkgroup) {
            if (!has_vp_cap_)
                return fail(error,
                            std::string(what) +
                                " uses a Workgroup pointer value but "
                                "OpCapability VariablePointers is not declared "
                                "(VariablePointersStorageBuffer alone only "
                                "covers StorageBuffer pointers)");
            uses_vp_sb_ = true;
            uses_vp_ = true;
            uses_logical_pointer_values_ = true;
        }
        return true;
    }

    // Check a pointer typed value's storage class when its SPIR-V type id is
    // not directly available (for example an OpAccessChain result).  `storage`
    // is SPIR-V pointer storage class, not the pointee's memory storage.
    bool require_pointer_storage(uint32_t storage, const char* what,
                                 std::string* error) {
        if (storage == StoragePhysicalStorageBuffer) return true;
        if (storage == StorageStorageBuffer) {
            if (!has_vp_sb_cap_)
                return fail(error,
                            std::string(what) +
                                " requires OpCapability "
                                "VariablePointersStorageBuffer or "
                                "VariablePointers");
            if (exec_model_ != ExecutionModelGLCompute)
                return fail(error, std::string(what) +
                                       " is supported only in GLCompute "
                                       "shaders");
            uses_vp_sb_ = true;
            uses_logical_pointer_values_ = true;
            return true;
        }
        if (storage == StorageWorkgroup) {
            if (!has_vp_cap_)
                return fail(error,
                            std::string(what) +
                                " requires OpCapability VariablePointers");
            if (exec_model_ != ExecutionModelGLCompute)
                return fail(error, std::string(what) +
                                       " is supported only in GLCompute "
                                       "shaders");
            uses_vp_sb_ = true;
            uses_vp_ = true;
            uses_logical_pointer_values_ = true;
            return true;
        }
        return fail(error, std::string(what) + " has unsupported pointer "
                               "storage class " +
                               std::to_string(storage));
    }

    bool pointer_constant_null(uint32_t id) const {
        auto cit = constants_.find(id);
        if (cit == constants_.end() || !cit->second.null_constant)
            return false;
        const Type* t = type_of(cit->second.type);
        return t && t->kind == Type::Pointer;
    }

    bool validate_pointer_var_initializer(const Variable& v,
                                          const std::string& label,
                                          std::string* error) {
        if (!v.initializer) return true;
        if (pointer_constant_null(v.initializer)) return true;
        const Type* vt = type_of(v.type);
        if (!vt || vt->kind != Type::Pointer)
            return fail(error, "pointer variable '" + label +
                                   "' has a non-pointer variable type");
        const Type* init_type = nullptr;
        auto cit = constants_.find(v.initializer);
        if (cit != constants_.end()) init_type = type_of(cit->second.type);
        if (cit != constants_.end() && init_type &&
            init_type->kind == Type::Pointer && cit->second.null_constant)
            return true;
        // SPIR-V also permits a global (module-scope) OpVariable as an
        // initializer.  The value of that global must have the pointer type
        // stored into this pointer variable.
        auto vit = variables_.find(v.initializer);
        if (vit != variables_.end()) {
            if (vit->second.type != vt->elem)
                return fail(error,
                            "pointer variable '" + label +
                                "' initializer global variable has a "
                                "mismatched pointer type");
            if (vit->second.storage != StorageStorageBuffer &&
                vit->second.storage != StorageWorkgroup)
                return fail(error,
                            "pointer variable '" + label +
                                "' initializer global must be a StorageBuffer "
                                "or Workgroup variable");
            return validate_pointer_value_type(vt->elem,
                                               "pointer variable initializer",
                                               error);
        }
        return fail(error,
                    "pointer variable '" + label +
                        "' has a non-null initializer; only OpConstantNull or "
                        "a global OpVariable pointer initializer is supported");
    }

    // Validate and describe a helper function's pointer-valued return type.
    // StorageBuffer returns carry the canonical address plus (when robust
    // buffer access is enabled) the [base,end) descriptor window; Workgroup
    // returns carry the shared-memory byte offset; PhysicalStorageBuffer
    // returns carry the 64-bit device address.
    bool pointer_return_abi_for(uint32_t return_type_id,
                                PointerReturnAbi* abi, std::string* error) {
        const Type* rt = type_of(return_type_id);
        if (!rt || rt->kind != Type::Pointer)
            return fail(error,
                        "pointer return type is not a pointer type");
        if (rt->width == StorageFunction)
            return fail(error,
                        "helper function returning a Function-storage "
                        "pointer value is not supported (the pointee would "
                        "not outlive the call)");
        if (!validate_pointer_value_type(return_type_id,
                                         "helper function pointer return",
                                         error))
            return false;
        if (!pointer_return_abi(rt->width, opts_.robust_buffer_access, abi,
                                error))
            return false;
        return true;
    }

    std::string pack_pointer_return_value(const PointerReturnAbi& abi,
                                          const std::string& addr,
                                          const std::string& base,
                                          const std::string& end,
                                          const std::string& wg,
                                          std::string* error) {
        std::vector<std::string> vals;
        for (const std::string& name : abi.field_names) {
            if (name == "addr")
                vals.push_back(addr);
            else if (name == "base")
                vals.push_back(base);
            else if (name == "end")
                vals.push_back(end);
            else if (name == "wg")
                vals.push_back(wg);
            else {
                fail(error, "pointer return ABI has an unknown component");
                return std::string();
            }
        }
        if (vals.size() == 1) return vals[0];
        std::string cur = "undef";
        for (size_t i = 0; i < vals.size(); ++i)
            cur = tmp_expr("insertvalue " + abi.llvm_type + " " + cur + ", " +
                           abi.field_types[i] + " " + vals[i] + ", " +
                           std::to_string(i));
        return cur;
    }

    // Infer which StorageBuffer descriptor variable each logical pointer
    // value originates from.  Values that select/phi pointers from the same
    // descriptor share one robust window, so the window does not need to be
    // carried as extra phi/select state.
    void analyze_pointer_origins() {
        ptr_origin_.clear();
        auto origin = [&](uint32_t id) -> uint32_t {
            auto it = ptr_origin_.find(id);
            return it == ptr_origin_.end() ? 0u : it->second;
        };
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer) continue;
            const Type* pt = type_of(vt->elem);
            if (!pt || pt->kind == Type::Pointer) continue;
            // A descriptor array selects different backing buffers per
            // element; its pointer values carry the selected element's
            // robust window instead of a single descriptor-variable origin.
            if (pt->kind == Type::Array || pt->kind == Type::RuntimeArray)
                continue;
            if (v.storage == StorageStorageBuffer)
                ptr_origin_[kv.first] = kv.first;
        }
        auto pointer_storage = [&](uint32_t type_id) -> uint32_t {
            const Type* t = type_of(type_id);
            return (t && t->kind == Type::Pointer) ? t->width : 0u;
        };
        for (int pass = 0; pass < 64; ++pass) {
            bool changed = false;
            for (const Function& f : functions_) {
                for (const Block& b : f.blocks) {
                    for (const Insn& ins : b.insns) {
                        if (ins.args.empty()) continue;
                        uint32_t result = 0, value = 0;
                        if ((ins.op == OpAccessChain ||
                             ins.op == OpInBoundsAccessChain ||
                             ins.op == OpPtrAccessChain ||
                             ins.op == OpInBoundsPtrAccessChain) &&
                            ins.args.size() >= 3) {
                            if (pointer_storage(ins.args[0]) !=
                                StorageStorageBuffer)
                                continue;
                            result = ins.args[1];
                            value = origin(ins.args[2]);
                        } else if (ins.op == OpCopyObject &&
                                   ins.args.size() >= 3 &&
                                   pointer_storage(ins.args[0]) ==
                                       StorageStorageBuffer) {
                            result = ins.args[1];
                            value = origin(ins.args[2]);
                        } else if (ins.op == OpSelect &&
                                   ins.args.size() >= 5 &&
                                   pointer_storage(ins.args[0]) ==
                                       StorageStorageBuffer) {
                            result = ins.args[1];
                            const uint32_t oa = origin(ins.args[3]);
                            const uint32_t ob = origin(ins.args[4]);
                            value = (oa != 0 && oa == ob) ? oa : 0u;
                        } else if (ins.op == OpPhi && ins.args.size() >= 3 &&
                                   pointer_storage(ins.args[0]) ==
                                       StorageStorageBuffer) {
                            result = ins.args[1];
                            bool first = true;
                            bool same = true;
                            uint32_t seen = 0;
                            for (size_t k = 2; k + 1 < ins.args.size();
                                 k += 2) {
                                const uint32_t in = ins.args[k];
                                if (pointer_constant_null(in)) continue;
                                const uint32_t oi = origin(in);
                                if (first) {
                                    seen = oi;
                                    first = false;
                                } else if (oi != seen) {
                                    same = false;
                                }
                            }
                            value = (same && !first) ? seen : 0u;
                        } else {
                            continue;
                        }
                        if (origin(result) != value) {
                            ptr_origin_[result] = value;
                            changed = true;
                        }
                    }
                }
            }
            if (!changed) break;
        }

    }

    // With only VariablePointersStorageBuffer declared (not full
    // VariablePointers), a variable pointer must select pointers pointing
    // into the same structure/buffer (or OpConstantNull).  Mixed-buffer
    // OpSelect/OpPhi values are rejected loudly rather than silently
    // carrying one arbitrary robust window.
    bool validate_pointer_storage_buffer_scoping(std::string* error) {
        if (has_vp_cap_) return true;
        auto origin_of = [&](uint32_t id) -> uint32_t {
            if (pointer_constant_null(id)) return 0;
            auto it = ptr_origin_.find(id);
            return it == ptr_origin_.end() ? 0u : it->second;
        };
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.args.size() < 3) continue;
                    const Type* rt = nullptr;
                    if (ins.op == OpSelect || ins.op == OpPhi) {
                        rt = type_of(ins.args[0]);
                    } else {
                        continue;
                    }
                    if (!rt || rt->kind != Type::Pointer ||
                        rt->width != StorageStorageBuffer)
                        continue;
                    if (ins.op == OpSelect && ins.args.size() >= 5) {
                        const uint32_t oa = origin_of(ins.args[3]);
                        const uint32_t ob = origin_of(ins.args[4]);
                        if (oa != 0 && ob != 0 && oa != ob)
                            return fail(error,
                                        "OpSelect of StorageBuffer pointer "
                                        "values from different buffers "
                                        "requires OpCapability "
                                        "VariablePointers");
                    } else if (ins.op == OpPhi) {
                        uint32_t seen = 0;
                        for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                            const uint32_t oi = origin_of(ins.args[k]);
                            if (oi == 0) continue;
                            if (seen == 0) seen = oi;
                            else if (seen != oi)
                                return fail(error,
                                            "OpPhi of StorageBuffer pointer "
                                            "values from different buffers "
                                            "requires OpCapability "
                                            "VariablePointers");
                        }
                    }
                }
            }
        }
        return true;
    }

    bool validate_pointer_aggregate_var(const Variable& v,
                                        uint32_t required_storage,
                                        const std::string& label,
                                        std::string* error) {
        if (v.storage != required_storage)
            return fail(error,
                        "pointer aggregate OpVariable '" + label +
                            "' must use Function or Private storage class "
                            "(found storage class " +
                            std::to_string(v.storage) + ")");
        const Type* vt = type_of(v.type);
        if (!vt || vt->kind != Type::Pointer)
            return fail(error, "pointer aggregate variable has a bad type");
        const uint32_t leaves = pointer_leaf_count(vt->elem);
        if (leaves == 0 || leaves > 256)
            return fail(error,
                        "pointer aggregate OpVariable '" + label +
                            "' has an unsupported layout (runtime arrays, "
                            "unsupported pointer storage classes or more "
                            "than 256 pointer leaves)");
        std::vector<uint32_t> ptypes;
        collect_pointer_types(vt->elem, &ptypes);
        for (uint32_t ptid : ptypes)
            if (!validate_pointer_value_type(
                    ptid, "OpVariable pointer aggregate member", error))
                return false;
        if (v.initializer && !constant_is_null(v.initializer))
            return fail(error,
                        "pointer aggregate variable '" + label +
                            "' has a non-null initializer; only "
                            "OpConstantNull is supported");
        return true;
    }

    bool validate_variable_pointers(std::string* error) {
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer) continue;
            const Type* pt = type_of(vt->elem);
            const std::string module_label =
                v.name.empty() ? std::to_string(kv.first) : v.name;
            if (pt && pt->kind != Type::Pointer &&
                type_contains_logical_pointer_value(vt->elem)) {
                if (!validate_pointer_aggregate_var(
                        v, StoragePrivate, module_label, error))
                    return false;
                continue;
            }
            if (!pt || pt->kind != Type::Pointer) continue;
            if (v.storage != StoragePrivate)
                return fail(error,
                            "pointer-valued OpVariable must use Function or "
                            "Private storage class (found storage class " +
                                std::to_string(v.storage) + ")");
            const std::string label = module_label;
            if (!validate_pointer_value_type(vt->elem,
                                             "OpVariable pointer storage",
                                             error))
                return false;
            if (!validate_pointer_var_initializer(v, label, error))
                return false;
        }
        for (const Function& f : functions_) {
            for (const auto& kv : f.vars) {
                const Variable& v = kv.second;
                const Type* vt = type_of(v.type);
                if (!vt || vt->kind != Type::Pointer) continue;
                const Type* pt = type_of(vt->elem);
                const std::string local_label =
                    v.name.empty() ? std::to_string(kv.first) : v.name;
                if (pt && pt->kind != Type::Pointer &&
                    type_contains_logical_pointer_value(vt->elem)) {
                    if (!validate_pointer_aggregate_var(
                            v, StorageFunction, local_label, error))
                        return false;
                    continue;
                }
                if (!pt || pt->kind != Type::Pointer) continue;
                if (v.storage != StorageFunction)
                    return fail(error,
                                "pointer-valued OpVariable inside a function "
                                "must use Function storage class (found " +
                                    std::to_string(v.storage) + ")");
                const std::string label = local_label;
                if (!validate_pointer_value_type(vt->elem,
                                                 "OpVariable pointer storage",
                                                 error))
                    return false;
                if (!validate_pointer_var_initializer(v, label, error))
                    return false;
            }
            const Type* rt = type_of(f.return_type);
            if (rt && rt->kind == Type::Pointer) {
                PointerReturnAbi abi;
                if (!pointer_return_abi_for(f.return_type, &abi, error))
                    return false;
            }
            for (uint32_t ptid : f.param_types) {
                const Type* pt = type_of(ptid);
                if (!pt || pt->kind != Type::Pointer) continue;
                // StorageFunction parameters are the existing pointer-to-local
                // convention; direct StorageBuffer/Workgroup pointer value
                // parameters are bounded variable pointers.
                if (pt->width == StorageFunction ||
                    pt->width == StoragePrivate)
                    continue;
                if (!validate_pointer_value_type(ptid,
                                                 "OpFunctionParameter "
                                                 "pointer value",
                                                 error))
                    return false;
            }
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.args.empty()) continue;
                    if (ins.op == OpPhi || ins.op == OpSelect ||
                        ins.op == OpCopyObject || ins.op == OpLoad ||
                        ins.op == OpFunctionCall) {
                        // For OpStore the result-type slot does not exist; its
                        // pointer value is validated when lowered.
                        const Type* rt = type_of(ins.args[0]);
                        if (rt && rt->kind == Type::Pointer) {
                            const char* what = ins.op == OpPhi
                                                   ? "OpPhi pointer"
                                                   : (ins.op == OpSelect
                                                          ? "OpSelect pointer"
                                                          : (ins.op ==
                                                                     OpCopyObject
                                                                 ? "OpCopyObject "
                                                                   "pointer"
                                                                 : (ins.op ==
                                                                            OpLoad
                                                                     ? "OpLoad "
                                                                       "pointer"
                                                                     : "OpFunctionCall "
                                                                       "pointer")));
                            if (!validate_pointer_value_type(ins.args[0], what,
                                                             error))
                                return false;
                        }
                    }
                }
            }
        }
        return true;
    }

    // ----- block layout validation (scalar / std430 / std140 / relaxed) ---
#include "block_layout_validate.inc"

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

    bool types_logically_match(const Type* a, const Type* b,
                               int depth = 0) const {
        if (depth > 16 || !a || !b) return false;
        if (a == b) return true;
        if (a->kind != b->kind) return false;
        switch (a->kind) {
            case Type::Bool:
            case Type::Void:
            case Type::Sampler:
                return true;
            case Type::Int:
                return a->width == b->width && a->is_signed == b->is_signed;
            case Type::Float:
                return a->width == b->width;
            case Type::Vector:
            case Type::Matrix:
                if (a->count != b->count) return false;
                return types_logically_match(type_of(a->elem), type_of(b->elem),
                                             depth + 1);
            case Type::Array:
                if (a->count != b->count) return false;
                return types_logically_match(type_of(a->elem), type_of(b->elem),
                                             depth + 1);
            case Type::Struct:
                if (a->members.size() != b->members.size()) return false;
                for (size_t i = 0; i < a->members.size(); ++i)
                    if (!types_logically_match(type_of(a->members[i]),
                                               type_of(b->members[i]),
                                               depth + 1))
                        return false;
                return true;
            case Type::Pointer:
                if (a->width != b->width) return false;
                return types_logically_match(type_of(a->elem), type_of(b->elem),
                                             depth + 1);
            default:
                return false;
        }
    }

    bool emitted_matches_type(const Emitted& v, const Type* t) const {
        if (!t) return false;
        if (t->kind == Type::Vector) {
            if (!v.is_vector() || v.count() != t->count) return false;
            const Type* et = type_of(t->elem);
            if (!et || et->kind == Type::Vector || et->kind == Type::Matrix ||
                et->kind == Type::Pointer)
                return false;
            const std::string sty = promoted_ty(*et);
            if (sty.empty()) return false;
            for (const Emitted& c : v.comps)
                if (c.is_vector() || c.is_matrix() || c.ty != sty)
                    return false;
            return true;
        }
        if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            if (!col || col->kind != Type::Vector) return false;
            const Type* et = type_of(col->elem);
            if (!et) return false;
            const std::string sty = promoted_ty(*et);
            if (sty.empty() || !v.is_matrix() || v.rows != col->count)
                return false;
            if (v.comps.size() !=
                static_cast<size_t>(t->count) * col->count)
                return false;
            for (const Emitted& c : v.comps)
                if (c.is_vector() || c.is_matrix() || c.ty != sty)
                    return false;
            return true;
        }
        if (t->kind == Type::Array) {
            if (!v.array_value || v.array_count != t->count) return false;
            const uint32_t expected = value_scalars(t);
            if (expected == 0 || v.comps.size() != expected) return false;
            const Type* st = scalar_of(t);
            if (!st) return false;
            const std::string sty = promoted_ty(*st);
            if (sty.empty()) return false;
            for (const Emitted& c : v.comps)
                if (c.is_vector() || c.is_matrix() || c.ty != sty)
                    return false;
            return true;
        }
        if (t->kind == Type::Bool || t->kind == Type::Int ||
            t->kind == Type::Float) {
            if (v.is_vector() || v.is_matrix()) return false;
            const std::string sty = promoted_ty(*t);
            return !sty.empty() && v.ty == sty;
        }
        return false;
    }

    // IR type used to carry a SPIR-V scalar.  Sub-word integers are promoted
    // to i32 (AISA has no 8/16-bit ALU); half is carried as raw i16 bits.
    std::string promoted_ty(const Type& t) const {
        if (t.kind == Type::Bool) return "i1";
        if (t.kind == Type::Int && t.width < 32) return "i32";
        if (t.kind == Type::Float && t.width == 16) return "i16";
        // Function/private pointer variables hold the 64-bit address; the
        // inttoptr materialisation happens on load (see load()).
        if (t.kind == Type::Pointer) return "i64";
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
    // Emit a helper-invocation state query at the current insertion point.
    // `helper_state_ptr_` is the per-invocation alloca in the entry function,
    // or the hidden pointer argument of an inlined helper function.
    std::string helper_state_query() {
        const std::string h =
            tmp_expr("load i32, ptr " + helper_state_ptr_ + ", align 4");
        return tmp_expr("icmp ne i32 " + h + ", 0");
    }
    // Guard a side-effecting operation so a demoted invocation performs no
    // memory/output side effect (SPV_EXT_demote_to_helper_invocation).  The
    // diamond is ordinary LLVM structured control flow and lowers through
    // AISA BSSY/BSYNC on both the host and RTL backends.
    void helper_guard_begin(std::string* skip_label,
                            std::string* do_label,
                            std::string* merge_label) {
        const std::string is_helper = helper_state_query();
        const uint32_t id = guard_counter_++;
        *skip_label = "hg" + std::to_string(id) + "_skip";
        *do_label = "hg" + std::to_string(id) + "_do";
        *merge_label = "hg" + std::to_string(id) + "_merge";
        emit_line("br i1 " + is_helper + ", label %" + *skip_label +
                  ", label %" + *do_label);
        os_ << *do_label << ":\n";
    }
    void helper_guard_end(const std::string& skip_label,
                          const std::string& merge_label) {
        emit_line("br label %" + merge_label);
        os_ << skip_label << ":\n";
        emit_line("br label %" + merge_label);
        os_ << merge_label << ":\n";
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
        for (const Function& f : functions_) {
            if (f.id != entry_id_) continue;
            if (entry_fn_) return fail(error, "duplicate entry function");
            entry_fn_ = &f;
        }
        if (!entry_fn_)
            return fail(error, "OpEntryPoint does not name the module's "
                               "function");
        if (!opts_.entry_point_name.empty() &&
            opts_.entry_point_name != entry_name_)
            return fail(error,
                        "requested entry point '" + opts_.entry_point_name +
                            "' not found in SPIR-V module (module declares '" +
                            entry_name_ + "')");
        const Type* rt = type_of(entry_fn_->return_type);
        if (!rt || rt->kind != Type::Void)
            return fail(error, "the entry point must return void");
        if (!entry_fn_->param_types.empty())
            return fail(error, "the entry point must not take parameters");
        for (const Function& f : functions_) {
            if (f.id == entry_id_) continue;
            for (const Type* bad : {type_of(f.return_type)})
                if (!bad) return fail(error, "helper function has an unknown "
                                             "return type");
            for (uint32_t ptid : f.param_types)
                if (!type_of(ptid))
                    return fail(error, "helper parameter has an unknown type");
        }
        if (!opts_.spec_constant_u32.empty()) {
            // glslang may emit multiple SPIR-V constants carrying the same
            // SpecId (for example the declared constant and a duplicate used
            // by gl_WorkGroupSize).  The application override applies to all
            // scalar results with that SpecId.
            std::map<uint32_t, std::vector<uint32_t>> spec_id_to_results;
            for (uint32_t id : spec_constant_ids_) {
                auto dit = decorations_.find(id);
                if (dit == decorations_.end() || !dit->second.has_spec_id)
                    continue;
                spec_id_to_results[dit->second.spec_id].push_back(id);
            }
            for (const auto& kv : opts_.spec_constant_u32) {
                auto sit = spec_id_to_results.find(kv.first);
                if (sit == spec_id_to_results.end() ||
                    sit->second.empty())
                    // Vulkan spec: VkSpecializationMapEntry values whose
                    // constantID is not a specialization constant in this
                    // shader module are ignored.
                    continue;
                for (const uint32_t id : sit->second) {
                    if (spec_op_results_.count(id))
                        return fail(error,
                                    "specialization override of an "
                                    "OpSpecConstantOp result (SpecId " +
                                        std::to_string(kv.first) +
                                        ") is not supported");
                    if (spec_composite_ids_.count(id))
                        return fail(error,
                                    "specialization override of composite "
                                    "constant (SpecId " +
                                        std::to_string(kv.first) +
                                        ") is not supported");
                    auto cit = constants_.find(id);
                    if (cit == constants_.end())
                        return fail(error,
                                    "specialization constant id " +
                                        std::to_string(kv.first) +
                                        " has no constant value");
                    const Type* ct = type_of(cit->second.type);
                    if (ct && ct->kind == Type::Int && ct->width == 32) {
                        cit->second.words = {kv.second};
                    } else if (ct && ct->kind == Type::Bool) {
                        cit->second.words = {kv.second ? 1u : 0u};
                    } else {
                        return fail(error,
                                    "specialization override of SpecId " +
                                        std::to_string(kv.first) +
                                        " requires a 32-bit scalar integer or "
                                        "boolean constant");
                    }
                }
            }
            // Re-fold OpSpecConstantOp results whose scalar operands changed
            // (e.g. an array bound DIM*DIM derived from SpecId DIM).  Records
            // are in module order, so operand operations are updated first.
            for (const auto& rec : spec_op_records_) {
                if (!handle_spec_constant_op(rec.second, error)) return false;
            }
        }
        if (has_local_size_id_) {
            for (int k = 0; k < 3; ++k) {
                auto cit = constants_.find(local_size_id_[k]);
                if (cit == constants_.end())
                    return fail(error,
                                "LocalSizeId operand %" +
                                    std::to_string(local_size_id_[k]) +
                                    " is not a constant");
                const Type* ct = type_of(cit->second.type);
                if (!ct || ct->kind != Type::Int || ct->width != 32 ||
                    cit->second.words.empty())
                    return fail(error,
                                "LocalSizeId operand %" +
                                    std::to_string(local_size_id_[k]) +
                                    " must be a 32-bit integer specialization "
                                    "constant");
                local_size_[k] = cit->second.words[0];
            }
        } else {
            // SPIR-V before LocalSizeId represents specialized workgroup sizes
            // with an OpSpecConstantComposite decorated BuiltIn WorkgroupSize.
            // Its (possibly specialized) component values are authoritative.
            for (const auto& kv : decorations_) {
                if (!kv.second.has_builtin ||
                    kv.second.builtin != BuiltInWorkgroupSize)
                    continue;
                has_workgroup_size_builtin_ = true;
                auto cit = constants_.find(kv.first);
                if (cit == constants_.end() || !cit->second.composite ||
                    cit->second.words.size() != 3)
                    return fail(error,
                                "WorkgroupSize built-in must be a "
                                "three-component constant composite");
                for (int k = 0; k < 3; ++k) {
                    auto comp = constants_.find(cit->second.words[k]);
                    if (comp == constants_.end() ||
                        comp->second.words.empty())
                        return fail(error,
                                    "WorkgroupSize component " +
                                        std::to_string(k) +
                                        " has no constant value");
                    const Type* ct = type_of(comp->second.type);
                    if (!ct || ct->kind != Type::Int || ct->width != 32)
                        return fail(error,
                                    "WorkgroupSize component " +
                                        std::to_string(k) +
                                        " must be a 32-bit integer constant");
                    local_size_[k] = comp->second.words[0];
                }
            }
        }
        graphics_ = exec_model_ != ExecutionModelGLCompute;
        if (exec_model_ == ExecutionModelFragment && !origin_upper_left_)
            return fail(error,
                        "fragment shader entry point requires the "
                        "OriginUpperLeft execution mode in the Vulkan "
                        "environment");
        // BuiltIn PrimitiveId is a standalone fragment-stage Input variable.
        // Reject malformed declarations (non-variable targets, output/other
        // storage classes, struct members) before per-variable preparation.
        // The vertex-stage index and Vulkan 1.1 shaderDrawParameters builtins
        // are standalone vertex Input variables and must not appear on
        // outputs or struct members.
        auto vertex_input_builtin_name = [](uint32_t b) -> const char* {
            if (b == BuiltInVertexIndex) return "VertexIndex";
            if (b == BuiltInInstanceIndex) return "InstanceIndex";
            if (b == BuiltInBaseVertex) return "BaseVertex";
            if (b == BuiltInBaseInstance) return "BaseInstance";
            if (b == BuiltInDrawIndex) return "DrawIndex";
            return nullptr;
        };
        for (const auto& kv : decorations_) {
            const Decoration& d = kv.second;
            if (d.has_builtin && d.builtin == BuiltInPrimitiveId) {
                auto vit = variables_.find(kv.first);
                if (vit == variables_.end())
                    return fail(error,
                                "PrimitiveId BuiltIn decoration must target an "
                                "Input variable");
                if (vit->second.storage != StorageInput)
                    return fail(error,
                                "PrimitiveId must be an Input variable "
                                "(only the fragment shader input is "
                                "supported)");
            }
            if (d.has_builtin) {
                const char* name = vertex_input_builtin_name(d.builtin);
                if (name) {
                    auto vit = variables_.find(kv.first);
                    if (vit == variables_.end())
                        return fail(error,
                                    std::string(name) +
                                        " BuiltIn decoration must target an "
                                        "Input variable");
                    if (vit->second.storage != StorageInput)
                        return fail(error,
                                    std::string(name) +
                                        " must be an Input variable "
                                        "(the vertex-stage builtin is an "
                                        "input, not an output)");
                }
            }
            for (const auto& mb : d.member_builtins) {
                if (mb.second == BuiltInPrimitiveId)
                    return fail(error,
                                "PrimitiveId must be a standalone Input "
                                "variable, not a struct member");
                const char* name = vertex_input_builtin_name(mb.second);
                if (name)
                    return fail(error,
                                std::string(name) +
                                    " must be a standalone Input variable, "
                                    "not a struct member");
            }
        }
        // Resolve OpTypeArray lengths first (needed by size_bytes).
        for (const auto& kv : types_) {
            if (kv.second.kind != Type::Array) continue;
            uint32_t n = 0;
            if (!constant_u32(kv.second.length_id, &n))
                return fail(error, "OpTypeArray length is not a constant");
            array_lengths_[kv.first] = n;
            types_[kv.first].count = n;
        }
        if (!resolve_coop_types(error)) return false;
        pointer_phi_operands_.clear();
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.op != OpPhi || ins.args.size() < 3) continue;
                    const Type* pt = type_of(ins.args[0]);
                    if (!pt || pt->kind != Type::Pointer) continue;
                    for (size_t k = 2; k + 1 < ins.args.size(); k += 2)
                        pointer_phi_operands_.insert(ins.args[k]);
                }
            }
        }
        // RowMajor uniform/storage/push/BDA block matrices are lowered with
        // the member's MatrixStride as the row stride.  Validate the bounded
        // shape here so unsupported decorations fail loudly instead of being
        // silently treated as column-major.
        for (const auto& kv : decorations_) {
            if (kv.second.member_row_major.empty()) continue;
            const Type* st = type_of(kv.first);
            if (!st || st->kind != Type::Struct)
                return fail(error,
                            "RowMajor decoration target must be a struct");
            for (uint32_t member : kv.second.member_row_major) {
                if (member >= st->members.size())
                    return fail(error,
                                "RowMajor decoration names a missing struct "
                                "member");
                const uint32_t matrix_id =
                    matrix_leaf_type(st->members[member]);
                if (matrix_id == 0)
                    return fail(error,
                                "RowMajor decoration requires a matrix or "
                                "array-of-matrix struct member");
                auto sit = kv.second.member_matrix_strides.find(member);
                if (sit == kv.second.member_matrix_strides.end() ||
                    sit->second == 0)
                    return fail(error,
                                "RowMajor matrix member is missing a "
                                "MatrixStride decoration");
                const Type* mt = type_of(matrix_id);
                const Type* col = mt ? type_of(mt->elem) : nullptr;
                const uint32_t elem_size =
                    col ? size_bytes(col->elem) : 0;
                if (elem_size == 0 || (sit->second % elem_size) != 0)
                    return fail(error,
                                "RowMajor MatrixStride must be a multiple of "
                                "the matrix element size");
            }
        }
        static_used_ids_.clear();
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks)
                for (const Insn& ins : b.insns)
                    for (uint32_t id : ins.args) static_used_ids_.insert(id);
            for (const auto& kv : f.vars)
                if (kv.second.initializer)
                    static_used_ids_.insert(kv.second.initializer);
        }
        for (const auto& kv : variables_)
            if (kv.second.initializer)
                static_used_ids_.insert(kv.second.initializer);
        // SPIR-V 1.0 glslang emits GLSL `buffer` blocks with the Uniform
        // storage class and a BufferBlock decoration; normalize them to
        // StorageBuffer so writes/atomics are allowed and descriptors are
        // bound as SSBOs.
        for (auto& kv : variables_) {
            Variable& v = kv.second;
            if (v.storage == StorageUniform) {
                const Type* vt = type_of(v.type);
                if (vt && vt->kind == Type::Pointer &&
                    has_buffer_block_decoration(vt->elem))
                    v.storage = StorageStorageBuffer;
            }
        }
        // Vulkan 1.1 16-bit storage: validate SPIR-V 16-bit type/capability
        // requirements and record the device features each storage class
        // requires.  Type declarations need Int16/Float16 or at least one of
        // the four 16-bit storage capabilities; every variable containing a
        // 16-bit scalar must use a storage class allowed by the declared
        // capability (and, later, by the device's enabled features).
        if (storage16_.any_16bit_storage_cap() &&
            !has_16bit_storage_extension_ &&
            (spv_version_ & 0x00FFFFFFu) < 0x00010300u) {
            return fail(error,
                        "SPIR-V 16-bit storage capabilities require "
                        "OpExtension \"SPV_KHR_16bit_storage\" before "
                        "SPIR-V 1.3");
        }
        for (const auto& kv : types_) {
            const Type& t = kv.second;
            if (t.width != 16) continue;
            if (t.kind == Type::Int &&
                !storage16_.allow_int16_type(error))
                return false;
            if (t.kind == Type::Float &&
                !storage16_.allow_float16_type(error))
                return false;
        }
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer) continue;
            const bool has_i16 =
                type_contains_16bit_kind(vt->elem, true, false);
            const bool has_f16 =
                type_contains_16bit_kind(vt->elem, false, true);
            if (!storage16_.validate_variable_storage(
                    v.storage, has_i16, has_f16, kv.first, error))
                return false;
        }
        for (const Function& f : functions_) {
            for (const auto& kv : f.vars) {
                const Variable& v = kv.second;
                const Type* vt = type_of(v.type);
                if (!vt || vt->kind != Type::Pointer) continue;
                const bool has_i16 =
                    type_contains_16bit_kind(vt->elem, true, false);
                const bool has_f16 =
                    type_contains_16bit_kind(vt->elem, false, true);
                if (!storage16_.validate_variable_storage(
                        StorageFunction, has_i16, has_f16, kv.first, error))
                    return false;
            }
        }
        {
            std::set<uint32_t> fconvert_results;
            for (const Function& f : functions_)
                for (const Block& b : f.blocks)
                    for (const Insn& ins : b.insns)
                        if (ins.op == OpFConvert && ins.args.size() >= 2)
                            fconvert_results.insert(ins.args[1]);
            for (const auto& kv : decorations_) {
                if (!kv.second.has_fp_rounding) continue;
                if (!storage16_.any_16bit_storage_cap())
                    return fail(
                        error,
                        "FPRoundingMode decoration requires one of the SPIR-V "
                        "16-bit storage capabilities (StorageBuffer16BitAccess, "
                        "UniformAndStorageBuffer16BitAccess, "
                        "StoragePushConstant16 or StorageInputOutput16)");
                if (!fconvert_results.count(kv.first))
                    return fail(error,
                                "FPRoundingMode decoration can be applied only "
                                "to the result of an OpFConvert instruction "
                                "(id " + std::to_string(kv.first) + ")");
            }
        }
        if (!validate_variable_pointers(error)) return false;
        shared_priv_ids_.clear();
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            if (v.storage != StoragePrivate) continue;
            const Type* vt = type_of(v.type);
            const Type* pt =
                vt && vt->kind == Type::Pointer ? type_of(vt->elem) : nullptr;
            if (!pt) continue;
            if (pt->kind == Type::Pointer || pt->kind == Type::Array ||
                pt->kind == Type::Vector || pt->kind == Type::Matrix ||
                pt->kind == Type::Struct || pt->kind == Type::Coop ||
                pt->kind == Type::RuntimeArray)
                continue;
            shared_priv_ids_.push_back(kv.first);
        }
        analyze_pointer_origins();
        if (!validate_pointer_storage_buffer_scoping(error)) return false;
        if (!validate_block_layouts(error)) return false;
        if (!assign_bindings(error)) return false;

        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const bool descriptor_storage =
                v.storage == StorageStorageBuffer ||
                v.storage == StorageUniform ||
                v.storage == StorageUniformConstant;
            if (descriptor_storage && !static_used_ids_.count(kv.first))
                continue;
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
                    if (!dec || !dec->has_binding || !dec->has_set)
                        return fail(error,
                                    "storage buffer variable '" + label +
                                        "' is missing DescriptorSet/Binding");
                    break;
                case StorageUniform:
                    if (!dec || !dec->has_binding || !dec->has_set)
                        return fail(error,
                                    "uniform block variable '" + label +
                                        "' is missing DescriptorSet/Binding");
                    if (!has_uniform_block_decoration(vt->elem))
                        return fail(error,
                                    "uniform block variable '" + label +
                                        "' must reference a struct with the "
                                        "Block decoration");
                    break;
                case StorageUniformConstant: {
                    if (pt->kind == Type::Sampler)
                        return fail(error,
                                    "separate sampler objects are not "
                                    "supported; declare a combined "
                                    "`sampler2D`");
                    const Type* elem = pt;
                    bool is_array = false;
                    uint32_t array_count = 1;
                    if (pt->kind == Type::RuntimeArray) {
                        is_array = true;
                        auto cit = descriptor_counts_.find(kv.first);
                        array_count =
                            cit == descriptor_counts_.end() ? 0 : cit->second;
                        if (array_count < 2)
                            return fail(error,
                                        "image descriptor array '" + label +
                                            "' must have 2..32 elements");
                        elem = type_of(pt->elem);
                    } else if (pt->kind == Type::Array) {
                        is_array = true;
                        auto lit = array_lengths_.find(vt->elem);
                        if (lit == array_lengths_.end() || lit->second == 0)
                            return fail(error,
                                        "descriptor array '" + label +
                                            "' has an unknown length");
                        array_count = lit->second;
                        if (array_count > 32)
                            return fail(error,
                                        "descriptor array '" + label +
                                            "' has " +
                                            std::to_string(array_count) +
                                            " elements; the maximum is 32");
                        if (array_count < 2)
                            return fail(error,
                                        "image descriptor array '" + label +
                                            "' must have 2..32 elements");
                        elem = type_of(pt->elem);
                    }
                    if (!elem ||
                        (elem->kind != Type::SampledImage &&
                         elem->kind != Type::Image))
                        return fail(error, "UniformConstant variable '" +
                                               label +
                                               "' is not a sampled image");
                    const Type* image =
                        elem->kind == Type::SampledImage
                            ? type_of(elem->elem)
                            : elem;
                    if (!image || image->kind != Type::Image)
                        return fail(error, "UniformConstant variable '" +
                                               label +
                                               "' has a bad image type");
                    if (image->image_dim == 6) {
                        // G6.9g.2 bounded subpass input attachment.
                        if (exec_model_ != ExecutionModelFragment)
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' is only valid in a fragment "
                                            "shader");
                        if (is_array || image->image_depth != 0 ||
                            image->image_arrayed != 0 ||
                            image->image_ms != 0 ||
                            image->image_sampled != 2)
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' must be a non-arrayed, non-MS "
                                            "1x SubpassData OpTypeImage");
                        const Type* st = type_of(image->elem);
                        if (!st || st->kind != Type::Float || st->width != 32)
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' must have a 32-bit float "
                                            "sampled type");
                        if (!dec || !dec->has_input_attachment_index)
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' is missing the "
                                            "InputAttachmentIndex decoration");
                        if (texture_slots_.find(kv.first) ==
                            texture_slots_.end())
                            return fail(error,
                                        "subpass input attachment '" + label +
                                            "' is missing a descriptor slot");
                        break;
                    }
                    if (image->image_dim == 5) {
                        // Bounded texel buffers (samplerBuffer/imageBuffer).
                        if (is_array && elem->kind != Type::Image &&
                            elem->kind != Type::SampledImage)
                            return fail(error,
                                        "texel buffer array '" + label +
                                            "' must have an image element");
                        if (texel_slots_.find(kv.first) == texel_slots_.end())
                            return fail(error,
                                        "texel buffer '" + label +
                                            "' is missing a descriptor slot");
                        break;
                    }
                    if (image->image_sampled == 2) {
                        if (is_array && elem->kind != Type::Image)
                            return fail(error,
                                        "storage image array '" + label +
                                            "' must be an array of "
                                            "OpTypeImage");
                        if (is_array && array_count < 2)
                            return fail(error,
                                        "image descriptor array '" + label +
                                            "' must have 2..32 elements");
                        if (storage_slots_.find(kv.first) ==
                            storage_slots_.end())
                            return fail(error,
                                        "storage image '" + label +
                                            "' is missing a descriptor slot");
                        break;
                    }
                    auto sampled_dim_ok = [](const Type* im) {
                        if (im->image_dim == 2)
                            return im->image_arrayed == 0;  // 3D (no array)
                        return im->image_dim == 0 || im->image_dim == 1 ||
                               im->image_dim == 3;  // 1D (incl. 1D array)
                    };
                    if (!sampled_dim_ok(image) || image->image_depth > 1 ||
                        image->image_arrayed > 1 || image->image_ms != 0 ||
                        image->image_sampled != 1)
                        return fail(error,
                                    "sampled image '" + label +
                                        "' is outside the sampled "
                                        "2D/array/cube/3D subset");
                    if (is_array && array_count < 2)
                        return fail(error,
                                    "image descriptor array '" + label +
                                        "' must have 2..32 elements");
                    bool sampled_int = false, sampled_signed = false;
                    if (!sampled_type_info(image, &sampled_int,
                                           &sampled_signed,
                                           "sampled image '" + label + "'",
                                           error))
                        return false;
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
                    if (v.initializer) {
                        auto cit = constants_.find(v.initializer);
                        if (cit == constants_.end() ||
                            !cit->second.null_constant)
                            return fail(error,
                                        "workgroup variable '" + label +
                                            "' initializer must be the null "
                                            "constant (OpConstantNull); "
                                            "non-zero workgroup initializers "
                                            "are not supported");
                        if (!opts_.shader_zero_initialize_workgroup_memory)
                            return fail(error,
                                        "workgroup variable '" + label +
                                            "' has a null initializer but "
                                            "shaderZeroInitializeWorkgroupMemory "
                                            "is not enabled");
                        workgroup_zero_init_ = true;
                    }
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
        for (const Function& f : functions_) {
            for (const auto& kv : f.vars) {
                const Variable& v = kv.second;
                const Type* vt = type_of(v.type);
                const Type* pt = vt && vt->kind == Type::Pointer
                                     ? type_of(vt->elem)
                                     : nullptr;
                if (!pt)
                    return fail(error, "function variable has a bad type");
                if (pt->kind != Type::Coop && size_bytes(vt->elem) == 0)
                    return fail(error,
                                "function variable has an unsized type");
            }
        }
        bool uses_demote_op = false;
        bool uses_demote_query = false;
        bool uses_terminate_op = false;
        bool uses_dot_product = false;
        bool uses_image_query = false;
        for (const Function& f : functions_) {
            for (const Block& b : f.blocks) {
                for (const Insn& ins : b.insns) {
                    if (ins.op == OpKill || ins.op == OpTerminateInvocation ||
                        ins.op == OpDemoteToHelperInvocation)
                        has_discard_ = true;
                    if (ins.op == OpDemoteToHelperInvocation)
                        uses_demote_op = true;
                    if (ins.op == OpIsHelperInvocationEXT)
                        uses_demote_query = true;
                    if (ins.op == OpTerminateInvocation)
                        uses_terminate_op = true;
                    if (ins.op == OpSDot || ins.op == OpUDot ||
                        ins.op == OpSUDot || ins.op == OpSDotAccSat ||
                        ins.op == OpUDotAccSat || ins.op == OpSUDotAccSat)
                        uses_dot_product = true;
                    if (ins.op == OpImageQuerySize ||
                        ins.op == OpImageQuerySizeLod ||
                        ins.op == OpImageQueryLevels ||
                        ins.op == OpImageQuerySamples)
                        uses_image_query = true;
                }
            }
        }
        if (uses_dot_product && !env_.has_capability(CapDotProduct))
            return fail(error,
                        "integer dot product instructions require SPIR-V "
                        "capability DotProduct");
        if (uses_image_query && !env_.has_capability(CapImageQuery))
            return fail(error,
                        "image query instructions require SPIR-V capability "
                        "ImageQuery");
        if (uses_demote_op || uses_demote_query) {
            if (exec_model_ != ExecutionModelFragment)
                return fail(error,
                            uses_demote_op
                                ? "OpDemoteToHelperInvocation is only valid "
                                  "in a fragment shader"
                                : "OpIsHelperInvocationEXT is only valid in "
                                  "a fragment shader");
            if (env_.version() < kSpirvVersion16 &&
                !env_.has_extension("SPV_EXT_demote_to_helper_invocation") &&
                !env_.has_extension("SPV_KHR_demote_to_helper_invocation"))
                return fail(error,
                            "demote-to-helper-invocation requires the "
                            "SPV_EXT_demote_to_helper_invocation extension");
            if (!opts_.shader_demote_to_helper_invocation)
                return fail(error,
                            "shader uses demote-to-helper-invocation but the "
                            "shaderDemoteToHelperInvocation feature is not "
                            "enabled");
        }
        if (uses_terminate_op) {
            if (exec_model_ != ExecutionModelFragment)
                return fail(error,
                            "OpTerminateInvocation is only valid in a "
                            "fragment shader");
            if (env_.version() < kSpirvVersion16 &&
                !env_.has_extension("SPV_KHR_terminate_invocation"))
                return fail(error,
                            "OpTerminateInvocation requires the "
                            "SPV_KHR_terminate_invocation extension");
            if (!opts_.shader_terminate_invocation)
                return fail(error,
                            "shader uses OpTerminateInvocation but the "
                            "shaderTerminateInvocation feature is not "
                            "enabled");
        }
        may_demote_ = may_demote_ || uses_demote_op;
        uses_helper_state_ =
            uses_helper_state_ || uses_demote_op || uses_demote_query;
        if (graphics_) {
            if (exec_model_ == ExecutionModelVertex &&
                point_size_declared_) {
                // Detect an actual PointSize write (direct store or through a
                // constant OpAccessChain to the PointSize struct member).
                std::set<uint32_t> ps_ptrs;
                ps_ptrs.insert(point_size_var_id_);
                for (const Block& b : entry_fn_->blocks) {
                    for (const Insn& ins : b.insns) {
                        if (ins.op != OpAccessChain &&
                            ins.op != OpInBoundsAccessChain)
                            continue;
                        if (ins.args.size() < 4 ||
                            ps_ptrs.count(ins.args[2]) == 0)
                            continue;
                        uint32_t member = 0;
                        if (point_size_member_idx_ == 0xFFFFFFFFu) {
                            if (constant_u32(ins.args[3], &member) &&
                                member == 0)
                                ps_ptrs.insert(ins.args[1]);
                        } else if (constant_u32(ins.args[3], &member) &&
                                   member == point_size_member_idx_) {
                            ps_ptrs.insert(ins.args[1]);
                        }
                    }
                }
                bool written = false;
                for (const Block& b : entry_fn_->blocks)
                    for (const Insn& ins : b.insns)
                        if (ins.op == OpStore && ins.args.size() >= 2 &&
                            ps_ptrs.count(ins.args[0]) != 0)
                            written = true;
                vertex_point_size_output_ = written;
            }
            if (exec_model_ == ExecutionModelVertex &&
                viewport_index_declared_) {
                // The standalone int32 Output variable must actually be
                // written; a declaration-only interface cannot select a
                // viewport and is rejected instead of silently using slot 0.
                bool written = false;
                for (const Function& f : functions_)
                    for (const Block& b : f.blocks)
                        for (const Insn& ins : b.insns)
                            if (ins.op == OpStore && ins.args.size() >= 2 &&
                                ins.args[0] == viewport_index_var_id_)
                                written = true;
                if (!written)
                    return fail(error,
                                "vertex shader declares gl_ViewportIndex but "
                                "never writes it");
                vertex_viewport_index_output_ = true;
            }
            if (!finalize_graphics(error)) return false;
        } else if (!has_local_size_literal_ && !has_local_size_id_ &&
                   !has_workgroup_size_builtin_) {
            return fail(error,
                        "GLCompute entry point requires LocalSize, "
                        "LocalSizeId or a WorkgroupSize builtin");
        } else if (local_size_[0] * local_size_[1] * local_size_[2] == 0) {
            return fail(error, "LocalSize must be non-zero");
        } else if (!graphics_ &&
                   (local_size_[0] > 128 || local_size_[1] > 128 ||
                    local_size_[2] > 128 ||
                    uint64_t(local_size_[0]) * local_size_[1] *
                            local_size_[2] > 128)) {
            return fail(error, "LocalSize (" +
                                   std::to_string(local_size_[0]) + "x" +
                                   std::to_string(local_size_[1]) + "x" +
                                   std::to_string(local_size_[2]) +
                                   ") exceeds the AISA limits (max 128 per "
                                   "axis and max 128 invocations per "
                                   "workgroup)");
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
            aurora::BindingSlot::SampledType sampled;
            aurora::BindingSlot::StorageFormat storage_format =
                aurora::BindingSlot::StorageFormat::Rgba8Unorm;
            bool sampled_arrayed = false;
            bool sampled_cube = false;
            bool sampled_volume = false;
            bool sampled_1d = false;
            bool sampled_depth = false;
            bool storage_1d = false;
            bool storage_arrayed = false;
            bool image_array = false;
            bool runtime_array = false;
            uint32_t count;
            uint32_t input_attachment_index = 0;
        };
        std::vector<D> descs;
        for (const auto& kv : variables_) {
            const Variable& v = kv.second;
            const bool descriptor_storage =
                v.storage == StorageStorageBuffer ||
                v.storage == StorageUniform ||
                v.storage == StorageUniformConstant;
            if (descriptor_storage && !static_used_ids_.count(kv.first))
                continue;
            aurora::BindingSlot::Kind kind = aurora::BindingSlot::Kind::Buffer;
            aurora::BindingSlot::SampledType sampled =
                aurora::BindingSlot::SampledType::Float;
            aurora::BindingSlot::StorageFormat storage_format =
                aurora::BindingSlot::StorageFormat::Rgba8Unorm;
            bool sampled_arrayed = false;
            bool sampled_cube = false;
            bool sampled_volume = false;
            bool sampled_1d = false;
            bool sampled_depth = false;
            bool storage_1d = false;
            bool storage_arrayed = false;
            bool image_array = false;
            bool runtime_array = false;
            uint32_t count = 1;
            uint32_t input_attachment_index = 0;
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
                const Type* elem = pt;
                if (pt->kind == Type::RuntimeArray) {
                    auto dit0 = decorations_.find(kv.first);
                    if (dit0 == decorations_.end() ||
                        !dit0->second.has_binding || !dit0->second.has_set)
                        return fail(error, "descriptor variable '" +
                                               v.name +
                                               "' is missing "
                                               "DescriptorSet/Binding");
                    auto bit = opts_.binding_counts.find(
                        {dit0->second.set, dit0->second.binding});
                    if (bit == opts_.binding_counts.end())
                        return fail(error,
                                    "runtime image descriptor array '" +
                                        v.name +
                                        "' requires a pipeline layout "
                                        "descriptorCount (set " +
                                        std::to_string(dit0->second.set) +
                                        " binding " +
                                        std::to_string(dit0->second.binding) +
                                        ")");
                    count = bit->second;
                    if (count == 0 || count > 32)
                        return fail(error,
                                    "runtime image descriptor array '" +
                                        v.name + "' layout descriptorCount " +
                                        std::to_string(count) +
                                        " is outside 1..32");
                    if (count < 2)
                        return fail(error,
                                    "image descriptor array '" + v.name +
                                        "' must have 2..32 elements");
                    runtime_array = true;
                    image_array = true;
                    elem = type_of(pt->elem);
                } else if (pt->kind == Type::Array) {
                    auto lit = array_lengths_.find(vt->elem);
                    if (lit == array_lengths_.end() || lit->second == 0)
                        return fail(error,
                                    "descriptor array '" + v.name +
                                        "' has an unknown length");
                    count = lit->second;
                    if (count > 32)
                        return fail(error,
                                    "descriptor array '" + v.name +
                                        "' has " + std::to_string(count) +
                                        " elements; the maximum is 32");
                    if (count < 2)
                        return fail(error,
                                    "image descriptor array '" + v.name +
                                        "' must have 2..32 elements");
                    image_array = true;
                    elem = type_of(pt->elem);
                }
                if (!elem ||
                    (elem->kind != Type::SampledImage &&
                     elem->kind != Type::Image))
                    return fail(error,
                                "UniformConstant variable is not an image");
                const Type* image =
                    elem->kind == Type::SampledImage ? type_of(elem->elem)
                                                     : elem;
                if (!image || image->kind != Type::Image)
                    return fail(error,
                                "UniformConstant variable has a bad image "
                                "type");
                if (image->image_dim == 6) {
                    if (exec_model_ != ExecutionModelFragment)
                        return fail(error,
                                    "subpass input attachment '" + v.name +
                                        "' is only valid in a fragment "
                                        "shader");
                    if (image_array || image->image_depth != 0 ||
                        image->image_arrayed != 0 || image->image_ms != 0 ||
                        image->image_sampled != 2)
                        return fail(error,
                                    "subpass input attachment '" + v.name +
                                        "' must be a non-arrayed, non-MS 1x "
                                        "SubpassData OpTypeImage");
                    const Type* st = type_of(image->elem);
                    if (!st || st->kind != Type::Float || st->width != 32)
                        return fail(error,
                                    "subpass input attachment '" + v.name +
                                        "' must have a 32-bit float sampled "
                                        "type");
                    auto dit_id = decorations_.find(kv.first);
                    if (dit_id == decorations_.end() ||
                        !dit_id->second.has_input_attachment_index)
                        return fail(error,
                                    "subpass input attachment '" + v.name +
                                        "' is missing the "
                                        "InputAttachmentIndex decoration");
                    kind = aurora::BindingSlot::Kind::InputAttachment;
                    input_attachment_index =
                        dit_id->second.input_attachment_index;
                } else if (image->image_dim == 5) {
                    // Bounded Vulkan texel buffers: OpTypeImage Dim=Buffer.
                    // Uniform texel buffers (samplerBuffer/usamplerBuffer/
                    // isamplerBuffer, Sampled=1) lower to OpImageFetch with a
                    // scalar coordinate over the R32 format selected by the
                    // sampled type.  Storage texel buffers (imageBuffer,
                    // Sampled=2) lower to OpImageRead/Write and bounded
                    // R32_UINT/R32_SINT image atomics over the layout(rX)
                    // format.
                    if (image->image_depth != 0 || image->image_arrayed != 0 ||
                        image->image_ms != 0)
                        return fail(error,
                                    "texel buffer '" + v.name +
                                        "' must be a non-arrayed, non-MS, "
                                        "non-depth OpTypeImage Dim=Buffer");
                    const Type* st = type_of(image->elem);
                    if (image->image_sampled == 2) {
                        if (image_array && elem->kind != Type::Image)
                            return fail(error,
                                        "storage texel buffer array '" +
                                            v.name +
                                            "' must be an array of "
                                            "OpTypeImage");
                        bool ok_fmt = false;
                        bool float_fmt = false;
                        bool int_signed = false;
                        switch (image->image_format) {
                            case 33:  // R32ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::R32Uint;
                                ok_fmt = true;
                                break;
                            case 24:  // R32i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::R32Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 3:  // R32f
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::R32Sfloat;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 0:
                            case 4:  // rgba8
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba8Unorm;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 2:  // rgba16f
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba16f;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 5:  // rgba8snorm
                                storage_format = aurora::BindingSlot::
                                    StorageFormat::Rgba8Snorm;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 32:  // rgba8ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba8Uint;
                                ok_fmt = true;
                                break;
                            case 23:  // rgba8i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba8Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 31:  // rgba16ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba16Uint;
                                ok_fmt = true;
                                break;
                            case 22:  // rgba16i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba16Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 35:  // rg32ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rg32Uint;
                                ok_fmt = true;
                                break;
                            case 25:  // rg32i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rg32Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 6:  // rg32f
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rg32Sfloat;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            case 30:  // rgba32ui
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba32Uint;
                                ok_fmt = true;
                                break;
                            case 21:  // rgba32i
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba32Sint;
                                ok_fmt = true;
                                int_signed = true;
                                break;
                            case 1:  // rgba32f
                                storage_format =
                                    aurora::BindingSlot::StorageFormat::Rgba32Sfloat;
                                ok_fmt = true;
                                float_fmt = true;
                                break;
                            default:
                                break;
                        }
                        if (!ok_fmt)
                            return fail(error,
                                        "storage texel buffer '" + v.name +
                                            "' format " +
                                            std::to_string(
                                                image->image_format) +
                                            " is not supported (bounded "
                                            "texel formats: R32_SFLOAT, "
                                            "R32_UINT, R32_SINT, RGBA8_UNORM "
                                            "and RGBA16F)");
                        if (float_fmt) {
                            if (!st || st->kind != Type::Float ||
                                st->width != 32)
                                return fail(error,
                                            "storage texel buffer '" +
                                                v.name +
                                                "' float format requires a "
                                                "32-bit float sampled type");
                        } else {
                            if (!st || st->kind != Type::Int ||
                                st->width != 32 ||
                                st->is_signed != int_signed)
                                return fail(error,
                                            "storage texel buffer '" + v.name +
                                                "' integer format requires a "
                                                "matching 32-bit signed/"
                                                "unsigned sampled type");
                        }
                        kind = aurora::BindingSlot::Kind::StorageTexelBuffer;
                    } else if (image->image_sampled == 1) {
                        if (image_array && elem->kind != Type::SampledImage &&
                            elem->kind != Type::Image)
                            return fail(error,
                                        "uniform texel buffer array '" +
                                            v.name +
                                            "' must be an array of "
                                            "samplerBuffer images");
                        bool is_int = false, is_signed = false;
                        if (!sampled_type_info(
                                image, &is_int, &is_signed,
                                "uniform texel buffer '" + v.name + "'",
                                error))
                            return false;
                        uint32_t expect_fmt = 0;  // Unknown
                        if (!is_int) {
                            storage_format =
                                aurora::BindingSlot::StorageFormat::R32Sfloat;
                            sampled = aurora::BindingSlot::SampledType::Float;
                            expect_fmt = 3;
                        } else if (is_signed) {
                            storage_format =
                                aurora::BindingSlot::StorageFormat::R32Sint;
                            sampled = aurora::BindingSlot::SampledType::Sint;
                            expect_fmt = 24;
                        } else {
                            storage_format =
                                aurora::BindingSlot::StorageFormat::R32Uint;
                            sampled = aurora::BindingSlot::SampledType::Uint;
                            expect_fmt = 33;
                        }
                        if (image->image_format != 0 &&
                            image->image_format != expect_fmt)
                            return fail(error,
                                        "uniform texel buffer '" + v.name +
                                            "' must use R32_SFLOAT/R32_UINT/"
                                            "R32_SINT (samplerBuffer format " +
                                            std::to_string(
                                                image->image_format) +
                                            " is outside the bounded slice)");
                        kind =
                            aurora::BindingSlot::Kind::UniformTexelBuffer;
                    } else {
                        return fail(error,
                                    "texel buffer '" + v.name +
                                        "' must be declared sampled "
                                        "(samplerBuffer) or storage "
                                        "(imageBuffer)");
                    }
                } else if (image->image_sampled == 2) {
                    if (image_array && elem->kind != Type::Image)
                        return fail(error,
                                    "storage image array '" + v.name +
                                        "' must be an array of OpTypeImage");
                    const bool storage_dim_ok =
                        image->image_dim == 1 || image->image_dim == 0;
                    const bool storage_arrayed_ok =
                        image->image_dim == 0 || image->image_arrayed == 0;
                    if (!storage_dim_ok || image->image_depth != 0 ||
                        image->image_ms != 0 || !storage_arrayed_ok)
                        return fail(error,
                                    "storage image '" + v.name +
                                        "' must be a non-MS 1D/1DArray or a "
                                        "non-arrayed 2D image");
                    const Type* st = type_of(image->elem);
                    struct StorageFmtCase {
                        uint32_t image_format;
                        aurora::BindingSlot::StorageFormat fmt;
                        int sampled;  // 0 float, 1 uint, 2 sint
                        const char* spelling;
                    };
                    static const StorageFmtCase kStorageFormats[] = {
                        {33, aurora::BindingSlot::StorageFormat::R32Uint, 1,
                         "layout(r32ui) uniform uimage2D"},
                        {24, aurora::BindingSlot::StorageFormat::R32Sint, 2,
                         "layout(r32i) uniform iimage2D"},
                        {32, aurora::BindingSlot::StorageFormat::Rgba8Uint, 1,
                         "layout(rgba8ui) uniform uimage2D"},
                        {23, aurora::BindingSlot::StorageFormat::Rgba8Sint, 2,
                         "layout(rgba8i) uniform iimage2D"},
                        {2, aurora::BindingSlot::StorageFormat::Rgba16f, 0,
                         "layout(rgba16f) uniform image2D"},
                        {3, aurora::BindingSlot::StorageFormat::R32Sfloat, 0,
                         "layout(r32f) uniform image2D"},
                        {31, aurora::BindingSlot::StorageFormat::Rgba16Uint, 1,
                         "layout(rgba16ui) uniform uimage2D"},
                        {22, aurora::BindingSlot::StorageFormat::Rgba16Sint, 2,
                         "layout(rgba16i) uniform iimage2D"},
                        {0, aurora::BindingSlot::StorageFormat::Rgba8Unorm, 0,
                         "layout(rgba8) uniform image2D"},
                        {4, aurora::BindingSlot::StorageFormat::Rgba8Unorm, 0,
                         "layout(rgba8) uniform image2D"},
                        {39, aurora::BindingSlot::StorageFormat::R8Uint, 1,
                         "layout(r8ui) uniform uimage2D"},
                        {29, aurora::BindingSlot::StorageFormat::R8Sint, 2,
                         "layout(r8i) uniform iimage2D"},
                        {38, aurora::BindingSlot::StorageFormat::R16Uint, 1,
                         "layout(r16ui) uniform uimage2D"},
                        {28, aurora::BindingSlot::StorageFormat::R16Sint, 2,
                         "layout(r16i) uniform iimage2D"},
                        {9, aurora::BindingSlot::StorageFormat::R16Sfloat, 0,
                         "layout(r16f) uniform image2D"},
                        {36, aurora::BindingSlot::StorageFormat::Rg16Uint, 1,
                         "layout(rg16ui) uniform uimage2D"},
                        {26, aurora::BindingSlot::StorageFormat::Rg16Sint, 2,
                         "layout(rg16i) uniform iimage2D"},
                        {7, aurora::BindingSlot::StorageFormat::Rg16Sfloat, 0,
                         "layout(rg16f) uniform image2D"},
                        {5, aurora::BindingSlot::StorageFormat::Rgba8Snorm, 0,
                         "layout(rgba8_snorm) uniform image2D"},
                        {35, aurora::BindingSlot::StorageFormat::Rg32Uint, 1,
                         "layout(rg32ui) uniform uimage2D"},
                        {25, aurora::BindingSlot::StorageFormat::Rg32Sint, 2,
                         "layout(rg32i) uniform iimage2D"},
                        {6, aurora::BindingSlot::StorageFormat::Rg32Sfloat, 0,
                         "layout(rg32f) uniform image2D"},
                        {30, aurora::BindingSlot::StorageFormat::Rgba32Uint, 1,
                         "layout(rgba32ui) uniform uimage2D"},
                        {21, aurora::BindingSlot::StorageFormat::Rgba32Sint, 2,
                         "layout(rgba32i) uniform iimage2D"},
                        {1, aurora::BindingSlot::StorageFormat::Rgba32Sfloat, 0,
                         "layout(rgba32f) uniform image2D"},
                    };
                    const StorageFmtCase* sf = nullptr;
                    for (const StorageFmtCase& fc : kStorageFormats) {
                        if (fc.image_format == image->image_format) {
                            sf = &fc;
                            break;
                        }
                    }
                    if (!sf) {
                        return fail(error,
                                    "storage image '" + v.name + "' format " +
                                        std::to_string(image->image_format) +
                                        " is not supported (supported formats: "
                                        "RGBA8_UNORM/SNORM/UINT/SINT, R32_"
                                        "UINT/SINT/SFLOAT, RGBA16F/UINT/SINT, "
                                        "R8/R16/RG16 UINT/SINT/SFLOAT, RG32_"
                                        "UINT/SINT/SFLOAT and RGBA32_UINT/"
                                        "SINT/SFLOAT)");
                    }
                    if (sf->sampled == 0) {
                        if (!st || st->kind != Type::Float || st->width != 32)
                            return fail(error,
                                        "storage image '" + v.name +
                                            "' format requires a 32-bit "
                                            "float sampled type (" +
                                            sf->spelling + ")");
                    } else {
                        const bool want_signed = sf->sampled == 2;
                        if (!st || st->kind != Type::Int || st->width != 32 ||
                            st->is_signed != want_signed)
                            return fail(error,
                                        "storage image '" + v.name +
                                            "' format requires a 32-bit " +
                                            (want_signed ? "signed"
                                                         : "unsigned") +
                                            " integer sampled type (" +
                                            sf->spelling + ")");
                    }
                    storage_format = sf->fmt;
                    storage_1d = image->image_dim == 0;
                    storage_arrayed = image->image_arrayed != 0;
                    kind = aurora::BindingSlot::Kind::StorageImage;
                } else {
                    kind = aurora::BindingSlot::Kind::SampledImage;
                    bool is_int = false, is_signed = false;
                    if (!sampled_type_info(
                            image, &is_int, &is_signed,
                            "sampled image '" + v.name + "'", error))
                        return false;
                    sampled_arrayed = image->image_arrayed != 0;
                    sampled_cube = image->image_dim == 3;
                    sampled_volume = image->image_dim == 2;
                    sampled_1d = image->image_dim == 0;
                    sampled_depth = image->image_depth != 0;
                    sampled =
                        !is_int
                            ? aurora::BindingSlot::SampledType::Float
                            : (is_signed
                                   ? aurora::BindingSlot::SampledType::Sint
                                   : aurora::BindingSlot::SampledType::Uint);
                }
            } else if (v.storage == StorageStorageBuffer ||
                       v.storage == StorageUniform) {
                const Type* vt = type_of(v.type);
                const Type* pt =
                    vt && vt->kind == Type::Pointer ? type_of(vt->elem)
                                                    : nullptr;
                if (!pt) return fail(error, "descriptor variable has a bad "
                                           "type");
                if (pt->kind == Type::RuntimeArray) {
                    auto dit0 = decorations_.find(kv.first);
                    if (dit0 == decorations_.end() ||
                        !dit0->second.has_binding || !dit0->second.has_set)
                        return fail(error, "descriptor variable '" +
                                               v.name +
                                               "' is missing "
                                               "DescriptorSet/Binding");
                    auto bit = opts_.binding_counts.find(
                        {dit0->second.set, dit0->second.binding});
                    if (bit == opts_.binding_counts.end())
                        return fail(error,
                                    "runtime descriptor array '" + v.name +
                                        "' requires a pipeline layout "
                                        "descriptorCount (set " +
                                        std::to_string(dit0->second.set) +
                                        " binding " +
                                        std::to_string(dit0->second.binding) +
                                        ")");
                    count = bit->second;
                    if (count == 0 || count > 32)
                        return fail(error,
                                    "runtime descriptor array '" + v.name +
                                        "' layout descriptorCount " +
                                        std::to_string(count) +
                                        " is outside 1..32");
                    runtime_array = true;
                } else if (pt->kind == Type::Array) {
                    auto lit = array_lengths_.find(vt->elem);
                    if (lit == array_lengths_.end() || lit->second == 0)
                        return fail(error,
                                    "descriptor array '" + v.name +
                                        "' has an unknown length");
                    count = lit->second;
                    if (count > 32)
                        return fail(error,
                                    "descriptor array '" + v.name +
                                        "' has " + std::to_string(count) +
                                        " elements; the maximum is 32");
                }
            } else if (v.storage != StorageUniform) {
                continue;
            }
            if (v.storage == StorageUniform) {
                kind = aurora::BindingSlot::Kind::UniformBuffer;
            }
            auto dit = decorations_.find(kv.first);
            if (dit == decorations_.end() || !dit->second.has_binding ||
                !dit->second.has_set)
                return fail(error, "descriptor variable '" + v.name +
                                       "' is missing DescriptorSet/Binding");
            if (v.storage == StorageUniform &&
                opts_.inline_uniform_offsets.count(
                    {dit->second.set, dit->second.binding}) != 0) {
                // The layout binding is VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
                // this StorageClass Uniform Block variable is an inline block.
                kind = aurora::BindingSlot::Kind::InlineUniformBlock;
            }
            descs.push_back({dit->second.set, dit->second.binding, kv.first,
                             kind, sampled, storage_format, sampled_arrayed,
                             sampled_cube, sampled_volume, sampled_1d,
                             sampled_depth, storage_1d, storage_arrayed,
                             image_array, runtime_array, count,
                             input_attachment_index});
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
            slot.sampled = descs[i].sampled;
            slot.storage_format = descs[i].storage_format;
            slot.sampled_arrayed = descs[i].sampled_arrayed;
            slot.sampled_cube = descs[i].sampled_cube;
            slot.sampled_volume = descs[i].sampled_volume;
            slot.sampled_1d = descs[i].sampled_1d;
            slot.sampled_depth = descs[i].sampled_depth;
            slot.storage_1d = descs[i].storage_1d;
            slot.storage_arrayed = descs[i].storage_arrayed;
            slot.input_attachment_index =
                descs[i].input_attachment_index;
            slot.count = descs[i].count;
            slot.runtime_array = descs[i].runtime_array;
            const uint32_t extra_null =
                descs[i].image_array ? 1u : 0u;
            const bool inline_kind =
                slot.kind == aurora::BindingSlot::Kind::InlineUniformBlock;
            if (inline_kind) {
                auto oit = opts_.inline_uniform_offsets.find(
                    {slot.set, slot.binding});
                auto sit = opts_.inline_uniform_sizes.find(
                    {slot.set, slot.binding});
                if (oit == opts_.inline_uniform_offsets.end() ||
                    sit == opts_.inline_uniform_sizes.end())
                    return fail(error,
                                "inline uniform block binding is missing "
                                "constant-bank layout metadata");
                const uint32_t capacity = sit->second;
                slot.const_bank_offset = oit->second;
                slot.count = 1;
                auto vit = variables_.find(descs[i].id);
                if (vit == variables_.end())
                    return fail(error,
                                "inline uniform block variable is unknown");
                const Type* ptype = type_of(vit->second.type);
                if (!ptype || ptype->kind != Type::Pointer ||
                    !type_of(ptype->elem))
                    return fail(error,
                                "inline uniform block variable has a bad "
                                "type");
                slot.inline_size = size_bytes(ptype->elem);
                if (slot.inline_size == 0 ||
                    slot.inline_size > capacity)
                    return fail(error,
                                "inline uniform block size " +
                                    std::to_string(slot.inline_size) +
                                    " exceeds layout capacity " +
                                    std::to_string(capacity));
                if (slot.const_bank_offset <
                        aurora::abi::INLINE_UNIFORM_TABLE ||
                    static_cast<uint64_t>(slot.const_bank_offset) + capacity >
                        aurora::abi::CONST_BANK_BYTES)
                    return fail(error,
                                "inline uniform block constant-bank offset "
                                "out of range");
            } else if (!opts_.binding_offsets.empty()) {
                auto it = opts_.binding_offsets.find({slot.set, slot.binding});
                if (it == opts_.binding_offsets.end())
                    return fail(error, "pipeline layout has no slot for "
                                       "descriptor set " +
                                           std::to_string(slot.set) +
                                           " binding " +
                                           std::to_string(slot.binding));
                slot.const_bank_offset = it->second;
            } else {
                // Auto-assignment packs descriptor arrays into consecutive
                // 16-byte slots.  An image array reserves one trailing null
                // descriptor slot so an out-of-range dynamic index selects a
                // valid zero descriptor.
                static constexpr uint32_t kFirst = 0x100;
                uint32_t cursor = kFirst;
                for (size_t k = 0; k < i; ++k)
                    cursor += 16 * (descs[k].count +
                                    (descs[k].image_array ? 1u : 0u));
                slot.const_bank_offset = cursor;
            }
            if (!inline_kind &&
                (slot.const_bank_offset < 0x100 ||
                 slot.const_bank_offset + 16 * (slot.count + extra_null) >
                     0x800))
                return fail(error, "descriptor slot offset out of range");
            const uint32_t slot_index =
                (slot.const_bank_offset - abi::DESCRIPTOR_TABLE) /
                abi::DESCRIPTOR_SLOT_BYTES;
            if (!inline_kind &&
                (descs[i].kind == aurora::BindingSlot::Kind::SampledImage ||
                 descs[i].kind ==
                     aurora::BindingSlot::Kind::InputAttachment) &&
                slot_index + slot.count + extra_null >
                    abi::TEXTURE_DESCRIPTOR_MAX)
                return fail(error,
                            "sampled-image descriptor array exceeds the "
                            "constant-bank TEX table");
            if (!inline_kind &&
                (descs[i].kind == aurora::BindingSlot::Kind::StorageImage ||
                 descs[i].kind ==
                     aurora::BindingSlot::Kind::UniformTexelBuffer ||
                 descs[i].kind ==
                     aurora::BindingSlot::Kind::StorageTexelBuffer) &&
                slot_index + slot.count + extra_null >
                    abi::STORAGE_IMAGE_DESCRIPTOR_MAX)
                return fail(error,
                            "storage-image/texel-buffer descriptor array "
                            "exceeds the constant-bank storage-image table");
            bindings_.push_back(slot);
            if (inline_kind) {
                // Inline uniform block data lives in its own constant-bank
                // table slot; it is not a descriptor-pair slot.
            } else if (descs[i].kind == aurora::BindingSlot::Kind::SampledImage ||
                       descs[i].kind ==
                           aurora::BindingSlot::Kind::InputAttachment)
                texture_slots_[descs[i].id] = abi::texture_descriptor_offset(
                    slot.const_bank_offset);
            else if (descs[i].kind ==
                     aurora::BindingSlot::Kind::StorageImage) {
                storage_slots_[descs[i].id] =
                    abi::storage_image_descriptor_offset(
                        slot.const_bank_offset);
                storage_formats_[descs[i].id] = descs[i].storage_format;
            } else if (descs[i].kind ==
                           aurora::BindingSlot::Kind::UniformTexelBuffer ||
                       descs[i].kind ==
                           aurora::BindingSlot::Kind::StorageTexelBuffer) {
                texel_slots_[descs[i].id] =
                    abi::storage_image_descriptor_offset(
                        slot.const_bank_offset);
                storage_formats_[descs[i].id] = descs[i].storage_format;
                texel_uniform_[descs[i].id] =
                    descs[i].kind ==
                    aurora::BindingSlot::Kind::UniformTexelBuffer;
            } else {
                buffer_slots_[descs[i].id] = slot.const_bank_offset;
                descriptor_counts_[descs[i].id] = descs[i].count;
            }
            descriptor_counts_[descs[i].id] = descs[i].count;
        }
        return true;
    }

    // Recursively detect 16-bit scalar components in a type.  `want_int` and
    // `want_float` select integer/float components; the combined helper is
    // used to reject 16-bit builtins, matrices, arrays and output-block
    // members loudly in the bounded StorageInputOutput16 graphics subset.
    bool type_contains_16bit_kind(uint32_t type_id, bool want_int,
                                  bool want_float,
                                  int depth = 0) const {
        if (depth > 8) return false;
        const Type* t = type_of(type_id);
        if (!t) return false;
        switch (t->kind) {
            case Type::Int:
                return want_int && t->width == 16;
            case Type::Float:
                return want_float && t->width == 16;
            case Type::Vector:
            case Type::Matrix:
                return type_contains_16bit_kind(t->elem, want_int, want_float,
                                                depth + 1);
            case Type::Array:
            case Type::RuntimeArray:
                return type_contains_16bit_kind(t->elem, want_int, want_float,
                                                depth + 1);
            case Type::Struct:
                for (uint32_t m : t->members)
                    if (type_contains_16bit_kind(m, want_int, want_float,
                                                 depth + 1))
                        return true;
                return false;
            default:
                return false;
        }
    }
    bool type_contains_16bit(uint32_t type_id, int depth = 0) const {
        return type_contains_16bit_kind(type_id, true, true, depth);
    }

    // Full arithmetic on 16-bit values requires the Int16/Float16
    // capabilities; the 16-bit storage capabilities without those only allow
    // memory interface loads/stores and width-only conversions.
    bool require_full_16bit_cap(uint32_t type_id, const char* what,
                                std::string* error) const {
        const Type* t = type_of(type_id);
        if (!t) return true;
        if (t->kind == Type::Vector || t->kind == Type::Matrix)
            return require_full_16bit_cap(t->elem, what, error);
        if (t->kind == Type::Int && t->width == 16 &&
            !storage16_.int16_cap) {
            return fail(error, std::string(what) +
                                   " on 16-bit integers requires the Int16 "
                                   "capability");
        }
        if (t->kind == Type::Float && t->width == 16 &&
            !storage16_.float16_cap) {
            return fail(error, std::string(what) +
                                   " on 16-bit floats requires the Float16 "
                                   "capability");
        }
        return true;
    }

    // Parse a location-decorated graphics varying type.  The 32-bit scalar
    // and vec1..4 forms keep the legacy ABI; with allow16 the Vulkan 1.1
    // StorageInputOutput16 scalar/vec2..4 float16/int16/uint16 forms are
    // accepted (requiring the capability).  Matrices, arrays and structs are
    // always rejected, with a specific 16-bit diagnostic when relevant.
    bool classify_stage_varying(const Type* pt, const std::string& what,
                                const std::string& label, bool allow16,
                                const std::string& reject16_msg,
                                StageScalar* scalar, uint32_t* components,
                                std::string* error) {
        if (!pt) return fail(error, what + " '" + label +
                                       "' has an unknown type");
        const Type* elem = nullptr;
        uint32_t comps = 1;
        if (pt->kind == Type::Int || pt->kind == Type::Float) {
            elem = pt;
        } else if (pt->kind == Type::Vector) {
            if (pt->count < 1 || pt->count > 4)
                return fail(error, what + " '" + label +
                                       "' must be a scalar or 1-4 component "
                                       "vector");
            elem = type_of(pt->elem);
            comps = pt->count;
        } else if (pt->kind == Type::Matrix || pt->kind == Type::Array ||
                   pt->kind == Type::RuntimeArray) {
            if (type_contains_16bit(pt->elem) ||
                (pt->kind == Type::Matrix && type_contains_16bit(pt->elem))) {
                return fail(error, what + " '" + label +
                                       "' uses a 16-bit matrix or array, "
                                       "which is not supported by the "
                                       "bounded StorageInputOutput16 subset");
            }
            return fail(error, what + " '" + label +
                                   "' must be a scalar or 1-4 component "
                                   "vector");
        } else {
            return fail(error, what + " '" + label +
                                   "' must be a scalar or 1-4 component "
                                   "vector");
        }
        if (!elem) return fail(error, what + " '" + label +
                                       "' has an unknown component type");
        bool is16 = false;
        if (elem->kind == Type::Float && elem->width == 16) {
            is16 = true;
            *scalar = StageScalar::Float16;
        } else if (elem->kind == Type::Float && elem->width == 32) {
            *scalar = StageScalar::Float32;
        } else if (elem->kind == Type::Int && elem->width == 16) {
            is16 = true;
            *scalar = elem->is_signed ? StageScalar::SInt16
                                      : StageScalar::UInt16;
        } else if (elem->kind == Type::Int && elem->width == 32) {
            *scalar = elem->is_signed ? StageScalar::SInt32
                                      : StageScalar::UInt32;
        } else {
            if (elem->kind == Type::Float || elem->kind == Type::Int)
                return fail(error, what + " '" + label +
                                       "' has unsupported " +
                                       std::to_string(elem->width) +
                                       "-bit components (only 16-bit "
                                       "StorageInputOutput16 and 32-bit "
                                       "float/integer stage I/O are "
                                       "supported)");
            return fail(error, what + " '" + label +
                                   "' must have 32-bit float or integer "
                                   "components");
        }
        if (is16 && !allow16)
            return fail(error, what + " '" + label + "' " + reject16_msg);
        if (is16 && !storage16_.input_output_cap)
            return fail(error, what + " '" + label +
                                   "' uses 16-bit components but the module "
                                   "does not declare the SPIR-V "
                                   "StorageInputOutput16 capability");
        if (components) *components = comps;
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

    bool is_32bit_int(const Type* pt) const {
        return pt && pt->kind == Type::Int && pt->width == 32;
    }

    // gl_SampleMask/gl_SampleMaskIn are declared as a one-element array of
    // 32-bit int in GLSL; accept a scalar as a bounded convenience.
    bool is_sample_mask_type(const Type* pt) const {
        if (!pt) return false;
        if (pt->kind == Type::Array) {
            uint32_t n = 0;
            if (!constant_u32(pt->length_id, &n) || n != 1) return false;
            return is_32bit_int(type_of(pt->elem));
        }
        return is_32bit_int(pt);
    }

    bool prepare_input(uint32_t id, const Type* pt, const Decoration* dec,
                       const std::string& label, std::string* error) {
        if (dec && dec->has_builtin) {
            const uint32_t builtin = dec->builtin;
            // Builtins keep their 32-bit interface types; a 16-bit builtin
            // is outside the bounded StorageInputOutput16 location-varying
            // subset and is rejected loudly.
            const Type* bst = pt ? scalar_of(pt) : nullptr;
            if (bst && (bst->kind == Type::Float || bst->kind == Type::Int) &&
                bst->width == 16) {
                return fail(error, "16-bit builtin input '" + label +
                                       "' is not supported by the bounded "
                                       "StorageInputOutput16 subset");
            }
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
            if (builtin == BuiltInLocalInvocationIndex) {
                if (graphics_)
                    return fail(error, "compute builtin " +
                                           std::to_string(builtin) +
                                           " used in a graphics stage");
                if (!pt || pt->kind != Type::Int || pt->width != 32 ||
                    pt->is_signed)
                    return fail(error, "LocalInvocationIndex must be a "
                                       "32-bit unsigned scalar");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInVertexIndex ||
                builtin == BuiltInInstanceIndex) {
                const char* bname = builtin == BuiltInVertexIndex
                                        ? "VertexIndex"
                                        : "InstanceIndex";
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                std::string(bname) +
                                    " is a vertex-stage builtin (fragment, "
                                    "compute and pre-rasterization stages are "
                                    "unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                std::string(bname) +
                                    " must be a 32-bit scalar integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                std::string(bname) +
                                    " must not carry a Location/Index "
                                    "decoration (a builtin cannot alias a "
                                    "location)");
                if (dec->has_flat || dec->has_noperspective ||
                    dec->has_centroid || dec->has_sample)
                    return fail(error,
                                std::string(bname) +
                                    " must not carry an interpolation "
                                    "qualifier");
                bool& declared = builtin == BuiltInVertexIndex
                                     ? declared_vertex_index_
                                     : declared_instance_index_;
                if (declared)
                    return fail(error,
                                "multiple vertex " + std::string(bname) +
                                    " declarations are not supported");
                declared = true;
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInBaseVertex ||
                builtin == BuiltInBaseInstance ||
                builtin == BuiltInDrawIndex) {
                const char* bname =
                    builtin == BuiltInBaseVertex
                        ? "BaseVertex"
                        : (builtin == BuiltInBaseInstance ? "BaseInstance"
                                                          : "DrawIndex");
                if (!has_draw_parameters_cap_)
                    return fail(error,
                                std::string(bname) +
                                    " requires the SPIR-V DrawParameters "
                                    "capability "
                                    "(SPV_KHR_shader_draw_parameters)");
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                std::string(bname) +
                                    " is a vertex-stage builtin (fragment, "
                                    "compute and pre-rasterization stages are "
                                    "unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                std::string(bname) +
                                    " must be a 32-bit scalar integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                std::string(bname) +
                                    " must not carry a Location/Index "
                                    "decoration (a builtin cannot alias a "
                                    "location)");
                if (dec->has_flat || dec->has_noperspective ||
                    dec->has_centroid || dec->has_sample)
                    return fail(error,
                                std::string(bname) +
                                    " must not carry an interpolation "
                                    "qualifier");
                bool& declared =
                    builtin == BuiltInBaseVertex
                        ? declared_base_vertex_
                        : (builtin == BuiltInBaseInstance
                               ? declared_base_instance_
                               : declared_draw_index_);
                if (declared)
                    return fail(error,
                                "multiple vertex " + std::string(bname) +
                                    " declarations are not supported");
                declared = true;
                input_builtins_[id] = builtin;
                uses_shader_draw_parameters_ = true;
                return true;
            }
            if (builtin == BuiltInPrimitiveId) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "PrimitiveId is a fragment-stage builtin "
                                "(vertex, compute and pre-rasterization "
                                "stages are unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32 ||
                    !pt->is_signed)
                    return fail(error,
                                "PrimitiveId must be a signed 32-bit scalar "
                                "integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                "PrimitiveId must not carry a Location/Index "
                                "decoration (a builtin cannot alias a "
                                "location)");
                if (dec->has_noperspective || dec->has_centroid ||
                    dec->has_sample)
                    return fail(error,
                                "PrimitiveId must not carry an unsupported "
                                "interpolation qualifier");
                if (uses_primitive_id_)
                    return fail(error,
                                "multiple fragment PrimitiveId declarations "
                                "are not supported");
                input_builtins_[id] = builtin;
                uses_primitive_id_ = true;
                return true;
            }
            if (builtin == BuiltInViewIndex) {
                // Core Vulkan 1.1 multiview (SPV_KHR_multiview promoted):
                // ViewIndex is a 32-bit scalar input in pre-rasterization and
                // fragment stages.  Geometry/tessellation stages are rejected
                // earlier as unsupported execution models.
                if (!env_.has_capability(CapMultiView))
                    return fail(error,
                                "ViewIndex requires the SPIR-V MultiView "
                                "capability (SPV_KHR_multiview)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                "ViewIndex must be a scalar 32-bit integer");
                input_builtins_[id] = builtin;
                uses_view_index_ = true;
                return true;
            }
            if (builtin == BuiltInDeviceIndex) {
                // Core Vulkan 1.1 device-group builtin (SPV_KHR_device_group):
                // the Aurora device is always a single-device group, so the
                // device index is the constant 0.
                if (!env_.has_capability(CapDeviceGroup))
                    return fail(error,
                                "DeviceIndex requires the SPIR-V DeviceGroup "
                                "capability (SPV_KHR_device_group)");
                if (!pt || pt->kind != Type::Int || pt->width != 32 ||
                    !pt->is_signed)
                    return fail(error,
                                "DeviceIndex must be a signed 32-bit scalar "
                                "integer");
                if (dec->has_location || dec->has_index)
                    return fail(error,
                                "DeviceIndex must not carry a Location/Index "
                                "decoration");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInViewportIndex) {
                if (exec_model_ == ExecutionModelFragment)
                    return fail(error,
                                "fragment ViewportIndex input is not "
                                "supported by the bounded compiler");
                return fail(error,
                            "ViewportIndex is not a vertex shader input "
                            "(it is an output builtin)");
            }
            if (builtin == BuiltInLayer) {
                // Fragment input Layer is the selected layer of the primitive.
                // The bounded subset has no pre-rasterization Layer output, so
                // the selected layer is the current view index in a multiview
                // pass and 0 otherwise (Vulkan interface rules).
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "Layer output requires the shaderOutputLayer "
                                "feature (not implemented); only the fragment "
                                "Layer input is supported");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                "Layer must be a scalar 32-bit integer");
                input_builtins_[id] = builtin;
                uses_view_index_ = true;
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
            if (builtin == BuiltInHelperInvocation) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "HelperInvocation is a fragment-stage "
                                "builtin");
                if (!pt || pt->kind != Type::Bool)
                    return fail(error,
                                "HelperInvocation must be a boolean scalar");
                input_builtins_[id] = builtin;
                uses_helper_state_ = true;
                return true;
            }
            if (builtin == BuiltInSampleId) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "SampleId is a fragment-stage builtin");
                if (!is_32bit_int(pt))
                    return fail(error, "SampleId must be a 32-bit integer");
                input_builtins_[id] = builtin;
                uses_sample_id_ = true;
                has_sample_builtins_ = true;
                return true;
            }
            if (builtin == BuiltInSamplePosition) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "SamplePosition is a fragment-stage builtin");
                const Type* et = nullptr;
                if (pt->kind == Type::Vector && pt->count == 2)
                    et = type_of(pt->elem);
                else
                    return fail(error,
                                "SamplePosition must be a two-component "
                                "float vector");
                if (!et || et->kind != Type::Float || et->width != 32)
                    return fail(error,
                                "SamplePosition must be a vec2 of 32-bit "
                                "float");
                input_builtins_[id] = builtin;
                uses_sample_position_ = true;
                has_sample_builtins_ = true;
                return true;
            }
            if (builtin == BuiltInSampleMask) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "SampleMaskIn is a fragment-stage builtin");
                if (!is_sample_mask_type(pt))
                    return fail(error,
                                "SampleMaskIn must be a one-element int array "
                                "or 32-bit int");
                input_builtins_[id] = builtin;
                uses_sample_mask_in_ = true;
                has_sample_builtins_ = true;
                return true;
            }
            if (builtin == BuiltInSubgroupSize ||
                builtin == BuiltInSubgroupMaxSize ||
                builtin == BuiltInNumSubgroups ||
                builtin == BuiltInSubgroupId ||
                builtin == BuiltInSubgroupLocalInvocationId) {
                if (graphics_)
                    return fail(error,
                                "subgroup builtin is only supported in "
                                "compute shaders");
                if (!pt || pt->kind != Type::Int || pt->width != 32 ||
                    pt->is_signed)
                    return fail(error,
                                "subgroup builtins must be 32-bit unsigned "
                                "scalars");
                input_builtins_[id] = builtin;
                return true;
            }
            if (builtin == BuiltInSubgroupEqMask ||
                builtin == BuiltInSubgroupGeMask ||
                builtin == BuiltInSubgroupGtMask ||
                builtin == BuiltInSubgroupLeMask ||
                builtin == BuiltInSubgroupLtMask) {
                if (graphics_)
                    return fail(error,
                                "subgroup builtin is only supported in "
                                "compute shaders");
                if (!pt || pt->kind != Type::Vector || pt->count != 4 ||
                    !is_32bit_int(type_of(pt->elem)) ||
                    type_of(pt->elem)->is_signed)
                    return fail(error,
                                "subgroup ballot-mask builtins must be a "
                                "uvec4");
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
        const bool frag_in = exec_model_ == ExecutionModelFragment;
        StageScalar in_scalar = StageScalar::Float32;
        uint32_t in_components = 1;
        if (!classify_stage_varying(
                pt, "graphics input", label, frag_in,
                "uses 16-bit components, but 16-bit vertex shader inputs are "
                "not supported by the bounded StorageInputOutput16 subset",
                &in_scalar, &in_components, error))
            return false;
        if (dec->location >= 16)
            return fail(error, "graphics input location " +
                                   std::to_string(dec->location) +
                                   " is outside the 0..15 subset");
        if (frag_in) {
            if (stage_is_int(pt) && !dec->has_flat)
                return fail(error, "integer fragment input '" + label +
                                       "' must use a flat interpolation "
                                       "qualifier");
            if (dec->has_flat) {
                flat_input_locations_.insert(dec->location);
            } else {
                if (dec->has_centroid && dec->has_sample)
                    return fail(error, "fragment input '" + label +
                                           "' combines Centroid and Sample "
                                           "interpolation decorations");
                if (dec->has_noperspective)
                    noperspective_input_locations_.insert(dec->location);
                if (dec->has_centroid)
                    centroid_input_locations_.insert(dec->location);
                if (dec->has_sample)
                    sample_input_locations_.insert(dec->location);
            }
            StageVarying sv;
            sv.location = dec->location;
            sv.components = in_components;
            sv.scalar = in_scalar;
            fragment_inputs_[dec->location] = sv;
        } else {
            StageVarying sv;
            sv.location = dec->location;
            sv.components = in_components;
            sv.scalar = in_scalar;
            vertex_inputs_[dec->location] = sv;
        }
        input_locations_.insert(dec->location);
        max_in_location_ = std::max(max_in_location_, dec->location);
        return true;
    }

    bool prepare_output(uint32_t id, const Variable& v, uint32_t vt_pointee,
                        const Type* pt, const Decoration* dec,
                        const std::string& label, std::string* error) {
        (void)v;
        if (dec && dec->has_builtin) {
            if (dec->builtin == BuiltInVertexIndex ||
                dec->builtin == BuiltInInstanceIndex ||
                dec->builtin == BuiltInBaseVertex ||
                dec->builtin == BuiltInBaseInstance ||
                dec->builtin == BuiltInDrawIndex) {
                const char* bname =
                    dec->builtin == BuiltInVertexIndex
                        ? "VertexIndex"
                        : (dec->builtin == BuiltInInstanceIndex
                               ? "InstanceIndex"
                               : (dec->builtin == BuiltInBaseVertex
                                      ? "BaseVertex"
                                      : (dec->builtin == BuiltInBaseInstance
                                             ? "BaseInstance"
                                             : "DrawIndex")));
                return fail(error,
                            std::string(bname) +
                                " is a vertex-stage input builtin and "
                                "cannot be an output");
            }
            if (dec->builtin == BuiltInFragDepth) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "FragDepth is a fragment-stage builtin");
                if (!pt || pt->kind != Type::Float || pt->width != 32)
                    return fail(error,
                                "gl_FragDepth must be a 32-bit float scalar");
                if (has_frag_depth_)
                    return fail(error, "multiple gl_FragDepth outputs");
                has_frag_depth_ = true;
                return true;
            }
            if (dec->builtin == BuiltInLayer)
                return fail(error,
                            "Layer output requires the shaderOutputLayer "
                            "feature (VK_EXT_shader_viewport_layer_array), "
                            "which is not advertised");
            if (dec->builtin == BuiltInSampleMask) {
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "SampleMask is a fragment-stage builtin");
                if (!is_sample_mask_type(pt))
                    return fail(error,
                                "SampleMask must be a one-element int array "
                                "or 32-bit int");
                has_sample_mask_ = true;
                return true;
            }
            if (dec->builtin == BuiltInPointSize) {
                if (!pt || pt->kind != Type::Float || pt->width != 32)
                    return fail(error,
                                "gl_PointSize must be a 32-bit float scalar");
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                "PointSize is a vertex-stage builtin");
                point_size_declared_ = true;
                point_size_var_id_ = id;
                point_size_member_idx_ = 0xFFFFFFFFu;
                return true;
            }
            if (dec->builtin == BuiltInViewportIndex) {
                if (exec_model_ != ExecutionModelVertex)
                    return fail(error,
                                "ViewportIndex output is only supported in "
                                "vertex shaders (geometry/tessellation and "
                                "fragment outputs are unsupported)");
                if (!pt || pt->kind != Type::Int || pt->width != 32)
                    return fail(error,
                                "gl_ViewportIndex must be a 32-bit integer "
                                "scalar");
                if (viewport_index_declared_)
                    return fail(error,
                                "multiple gl_ViewportIndex outputs");
                viewport_index_declared_ = true;
                viewport_index_var_id_ = id;
                return true;
            }
            return fail(error, "unsupported output builtin " +
                                   std::to_string(dec->builtin) +
                                   " on '" + label + "'");
        }
        if (pt->kind == Type::Struct) {
            if (exec_model_ != ExecutionModelVertex)
                return fail(error, "fragment outputs must be "
                                   "location-decorated vectors, not structs");
            for (size_t m = 0; m < pt->members.size(); ++m) {
                if (type_contains_16bit(pt->members[m]))
                    return fail(error,
                                "16-bit vertex output block member types on '" +
                                    label + "' are not supported by the "
                                    "bounded StorageInputOutput16 subset");
            }
            auto sdit = decorations_.find(vt_pointee);
            const bool has_position =
                sdit != decorations_.end() &&
                sdit->second.member_builtins.count(0) != 0 &&
                sdit->second.member_builtins.at(0) == BuiltInPosition;
            if (!has_position)
                return fail(error, "vertex output structs must carry "
                                   "gl_Position (BuiltIn Position) at member 0");
            const Type* pos_t =
                pt->members.empty() ? nullptr : type_of(pt->members[0]);
            if (!pos_t || pos_t->kind != Type::Vector || pos_t->count != 4) {
                return fail(error,
                            "gl_Position must be a vec4 of 32-bit floats");
            }
            const Type* pos_e = type_of(pos_t->elem);
            if (!pos_e || pos_e->kind != Type::Float ||
                pos_e->width != 32) {
                return fail(error,
                            "gl_Position must be a vec4 of 32-bit floats");
            }
            if (has_position_)
                return fail(error, "multiple gl_Position outputs");
            has_position_ = true;
            // gl_PerVertex commonly also carries gl_PointSize (member 1,
            // offset 16).  It occupies the dedicated slot at byte 16 and
            // vertex varyings follow at byte 32 only when the shader actually
            // writes PointSize; merely declaring the standard gl_PerVertex
            // block must keep the legacy output layout/stride.
            if (sdit != decorations_.end()) {
                for (const auto& mb : sdit->second.member_builtins) {
                    if (mb.second == BuiltInPointSize) {
                        point_size_declared_ = true;
                        point_size_var_id_ = id;
                        point_size_member_idx_ = mb.first;
                    } else if (mb.second == BuiltInViewportIndex) {
                        return fail(error,
                                    "ViewportIndex must be a standalone "
                                    "Output variable, not an output-struct "
                                    "member");
                    }
                }
            }
            return true;
        }
        if (!dec || !dec->has_location)
            return fail(error, "graphics output '" + label +
                                   "' is missing a Location decoration");
        const bool vert_out = exec_model_ == ExecutionModelVertex;
        StageScalar out_scalar = StageScalar::Float32;
        uint32_t out_components = 1;
        if (!classify_stage_varying(
                pt, "graphics output", label, vert_out,
                "uses 16-bit components, but 16-bit fragment shader outputs "
                "are not supported by the bounded StorageInputOutput16 "
                "subset",
                &out_scalar, &out_components, error))
            return false;
        if (exec_model_ == ExecutionModelFragment &&
            (dec->location > 3 || out_components != 4))
            return fail(error, "fragment outputs support only locations 0..3 "
                               "as vec4 colours");
        const bool dual_index = dec->has_index && dec->index != 0;
        if (dec->has_index) {
            if (exec_model_ != ExecutionModelFragment || dec->index > 1)
                return fail(error,
                            "fragment output Index must be 0 or 1");
            if (dec->index == 1) {
                if (dec->location != 0)
                    return fail(error,
                                "dual-source output Index=1 requires "
                                "Location 0");
                if (fragment_dual_source_output_)
                    return fail(error,
                                "multiple dual-source Index=1 outputs");
                fragment_dual_source_output_ = true;
                output_locations_.insert(dec->location);
                max_out_location_ =
                    std::max(max_out_location_, dec->location);
                return true;
            }
        }
        (void)dual_index;
        if (dec->location >= 16)
            return fail(error, "graphics output location " +
                                   std::to_string(dec->location) +
                                   " is outside the 0..15 subset");
        if (vert_out) {
            StageVarying sv;
            sv.location = dec->location;
            sv.components = out_components;
            sv.scalar = out_scalar;
            vertex_outputs_[dec->location] = sv;
        }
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
            const uint32_t builtin_slots =
                (vertex_point_size_output_ ? 1u : 0u) +
                (vertex_viewport_index_output_ ? 1u : 0u);
            viewport_index_offset_ =
                vertex_viewport_index_output_
                    ? (vertex_point_size_output_ ? 32u : 16u)
                    : 0u;
            const uint32_t varying_base = 16u + 16u * builtin_slots;
            const uint32_t varying_end =
                varying_base +
                16 * (output_locations_.empty() ? 0 : max_out_location_ + 1);
            graphics_out_stride_ = varying_end;
        } else {
            // G6.2e: the RTL/graphics pipeline interpolates at most four
            // non-flat (smooth/noperspective) fragment input locations; flat
            // locations use the provoking-vertex path. Reject 5+ non-flat
            // locations loudly at pipeline creation instead of silently
            // dropping one.
            const size_t nonflat =
                input_locations_.size() - flat_input_locations_.size();
            if (nonflat > 4) {
                return fail(error,
                            "fragment shader has " +
                                std::to_string(nonflat) +
                                " non-flat varying locations; at most four "
                                "are supported");
            }
            const uint32_t locs =
                input_locations_.empty() ? 0 : max_in_location_ + 1;
            deriv_base_ = 32 + 16 * locs;
            const uint32_t after_inputs =
                deriv_base_ + (has_derivatives_ ? 32 * locs : 0);
            uint32_t builtin_cursor = after_inputs;
            if (has_sample_builtins_) {
                sample_builtins_offset_ = builtin_cursor;
                builtin_cursor += 16;
            } else {
                sample_builtins_offset_ = 0;
            }
            if (uses_primitive_id_) {
                primitive_id_offset_ = builtin_cursor;
                builtin_cursor += 16;
            } else {
                primitive_id_offset_ = 0;
            }
            graphics_in_stride_ = builtin_cursor;
            // Colour outputs occupy 16*location; a shader with outputs at
            // locations 0..N-1 uses 16*N bytes.  The discard status word is
            // placed after the last colour slot so it can never alias a
            // secondary render target (legacy single-output shaders keep their
            // byte-16 status word).  A shader-written sample mask gets its own
            // 16-byte slot after that.
            const uint32_t out_count = output_locations_.empty()
                                           ? 1u
                                           : max_out_location_ + 1u;
            graphics_out_stride_ = 16u * out_count;
            dual_source_offset_ = graphics_out_stride_;
            if (fragment_dual_source_output_) graphics_out_stride_ += 16u;
            discard_offset_ = graphics_out_stride_;
            if (has_discard_) graphics_out_stride_ += 16u;
            sample_mask_offset_ = graphics_out_stride_;
            if (has_sample_mask_) graphics_out_stride_ += 16u;
            frag_depth_offset_ = graphics_out_stride_;
            if (has_frag_depth_) graphics_out_stride_ += 16u;
        }
        local_size_[0] = opts_.graphics_block;
        local_size_[1] = 1;
        local_size_[2] = 1;
        return true;
    }

    // ----- LLVM IR emission ------------------------------------------------
    // ----- function signatures (helper functions are inlined by `opt`) ----
    // Scalar members of a vector/matrix signature, or 1 for a scalar and 0
    // for void.  Matrix columns are flattened column-major.
    uint32_t value_scalars(const Type* t) const {
        if (!t) return 0;
        if (t->kind == Type::Vector) return t->count;
        if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            return col && col->kind == Type::Vector
                       ? t->count * col->count
                       : 0;
        }
        if (t->kind == Type::Array) {
            if (t->count == 0) return 0;
            return t->count * value_scalars(type_of(t->elem));
        }
        return t->kind == Type::Void ? 0 : 1;
    }

    const Type* scalar_of(const Type* t) const {
        if (!t) return nullptr;
        if (t->kind == Type::Vector) return type_of(t->elem);
        if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            return col && col->kind == Type::Vector ? type_of(col->elem)
                                                    : nullptr;
        }
        if (t->kind == Type::Array) return scalar_of(type_of(t->elem));
        return t;
    }

    // LLVM type used for a by-value helper-function parameter or return.
    // Scalars keep their promoted type; vectors and matrices become a literal
    // struct of scalars.  AlwaysInliner + instcombine remove the packaging.
    bool signature_type(const Type* t, std::string* out, std::string* error) {
        out->clear();
        if (!t) return fail(error, "signature has an unknown type");
        if (t->kind == Type::Void) {
            *out = "void";
            return true;
        }
        if (t->kind == Type::Pointer) {
            *out = "ptr";
            return true;
        }
        const Type* st = scalar_of(t);
        if (!st) return fail(error, "signature has no scalar element type");
        const std::string sty = promoted_ty(*st);
        if (sty.empty())
            return fail(error, "signature scalar type is not supported");
        const uint32_t n = value_scalars(t);
        if (n == 0)
            return fail(error, "signature type has zero scalar elements");
        if (n == 1) {
            *out = sty;
            return true;
        }
        *out = "{ ";
        for (uint32_t i = 0; i < n; ++i) {
            if (i) *out += ", ";
            *out += sty;
        }
        *out += " }";
        return true;
    }

    bool emit_function(const Function& f, bool entry, std::string* error) {
        values_.clear();
        ptrs_.clear();
        alloca_names_.clear();
        aggregate_slots_.clear();
        call_arg_slots_.clear();
        coop_var_tiles_.clear();
        forward_ids_.clear();
        switch_blocks_.clear();
        block_serial_ = 0;
        uniform_fetch_counter_ = 0;
        desc_base_cache_.clear();
        desc_range_cache_.clear();
        emit_fn_ = &f;

        const Type* ret = type_of(f.return_type);
        std::string ret_ty;
        if (ret && ret->kind == Type::Pointer) {
            PointerReturnAbi abi;
            if (!pointer_return_abi_for(f.return_type, &abi, error))
                return false;
            ret_ty = abi.llvm_type;
        } else if (!signature_type(ret, &ret_ty, error)) {
            return false;
        }

        std::vector<std::string> param_tys;
        for (uint32_t ptid : f.param_types) {
            const Type* pt = type_of(ptid);
            if (pt && pt->kind == Type::Pointer &&
                pt->width != StorageFunction &&
                pt->width != StoragePrivate) {
                param_tys.push_back("");  // expanded pointer-value components
                continue;
            }
            std::string pty;
            if (!signature_type(pt, &pty, error)) return false;
            param_tys.push_back(pty);
        }

        os_ << "define " << (entry ? "" : "internal ") << ret_ty
            << " @" << (entry ? "main" : ("fn" + std::to_string(f.id)))
            << "(";
        bool need_param_comma = false;
        auto param_sep = [&]() {
            if (need_param_comma) os_ << ", ";
            need_param_comma = true;
        };
        for (size_t i = 0; i < f.param_ids.size(); ++i) {
            const uint32_t id = f.param_ids[i];
            const Type* pt = type_of(f.param_types[i]);
            if (pt && pt->kind == Type::Pointer &&
                pt->width != StorageFunction &&
                pt->width != StoragePrivate) {
                const uint32_t sc = pt->width;
                if (sc == StorageStorageBuffer) {
                    param_sep();
                    os_ << "i64 " << pointer_component_name(id, "addr");
                    if (opts_.robust_buffer_access) {
                        param_sep();
                        os_ << "i64 " << pointer_component_name(id, "base");
                        param_sep();
                        os_ << "i64 " << pointer_component_name(id, "end");
                    }
                } else if (sc == StorageWorkgroup) {
                    param_sep();
                    os_ << "i32 " << pointer_component_name(id, "wg");
                } else if (sc == StoragePhysicalStorageBuffer) {
                    param_sep();
                    os_ << "i64 " << pointer_component_name(id, "addr");
                } else {
                    return fail(error,
                                "unsupported helper pointer parameter "
                                "storage class " + std::to_string(sc));
                }
                continue;
            }
            param_sep();
            os_ << param_tys[i] << " %p" << id;
        }
        if (!entry && uses_helper_state_) {
            param_sep();
            os_ << "ptr %helper_state_arg";
        }
        if (!entry) {
            for (uint32_t id : shared_priv_ids_) {
                param_sep();
                os_ << "ptr %privarg" << id;
            }
        }
        os_ << ")" << (entry ? "" : " alwaysinline") << " {\n";

        helper_state_ptr_ =
            uses_helper_state_ ? (entry ? "%helper_state"
                                        : "%helper_state_arg")
                               : "";
        const std::streampos params_begin = os_.tellp();
        if (!bind_parameters(f, param_tys, error)) return false;
        const bool header_code = os_.tellp() != params_begin;
        if (header_code && !f.blocks.empty())
            os_ << "  br label %bb" << f.blocks.front().id << "\n";
        const bool zero_wg = entry && workgroup_zero_init_;
        bool first = true;
        if (entry && graphics_) {
            // A graphics stage runs as a whole-block grid; mask padded
            // invocations so out-of-range lanes cannot execute storage stores
            // or atomics.  Keep the guard in its own entry block so the
            // original SPIR-V block labels remain the predecessors named by
            // lowered LLVM phis.
            os_ << "gfx_entry:\n";
            if (!emit_function_prologue(f, entry, error)) return false;
            if (entry && has_cache_policy_) {
                os_ << "  call void @aurora.cache_policy(i32 "
                    << cache_policy_ << ")\n";
            }
            os_ << "  %gfx_inv = call i32 "
                   "@aurora.graphics_invocation_index()\n";
            os_ << "  %gfx_cnt = call i32 "
                   "@aurora.graphics_invocation_count()\n";
            os_ << "  %gfx_oob = icmp uge i32 %gfx_inv, %gfx_cnt\n";
            os_ << "  br i1 %gfx_oob, label %gfx_exit, label %bb"
                << (f.blocks.empty() ? 0u : f.blocks.front().id) << "\n";
            first = false;
        }
        if (zero_wg) {
            os_ << "wg_entry:\n";
            if (!emit_function_prologue(f, entry, error)) return false;
            if (entry && has_cache_policy_) {
                os_ << "  call void @aurora.cache_policy(i32 "
                    << cache_policy_ << ")\n";
            }
            if (!f.blocks.empty()) {
                if (!emit_workgroup_zero_init(f.blocks.front().id, error))
                    return false;
            }
            first = false;
        }
        for (const Block& b : f.blocks) {
            ++block_serial_;
            os_ << "bb" << b.id << ":\n";
            if (first) {
                if (!emit_function_prologue(f, entry, error)) return false;
                if (entry && has_cache_policy_) {
                    os_ << "  call void @aurora.cache_policy(i32 "
                        << cache_policy_ << ")\n";
                }
                first = false;
            }
            for (const Insn& ins : b.insns) {
                if (ins.op == OpVariable) continue;
                if (!lower_insn(ins, error)) return false;
                if (produces_result(ins.op) && ins.args.size() > 1)
                    if (!alias_forward_result(ins.args[1], error))
                        return false;
            }
        }
        for (const std::string& block : switch_blocks_) os_ << block;
        // Single exit block for graphics entry points: every OpReturn/OpKill
        // branches here so the CFG has one post-dominant exit after all body
        // blocks (the mask-stack region for the invocation guard encloses the
        // whole shader body).
        if (entry && graphics_) os_ << "gfx_exit:\n  ret void\n";
        os_ << "}\n";
        return true;
    }

    // Materialise helper-function parameters as the scalarised SSA values the
    // rest of the front-end uses.
    bool bind_parameters(const Function& f,
                         const std::vector<std::string>& param_tys,
                         std::string* error) {
        for (size_t i = 0; i < f.param_ids.size(); ++i) {
            const uint32_t id = f.param_ids[i];
            value_type_ids_[id] = f.param_types[i];
            const Type* t = type_of(f.param_types[i]);
            if (!t) return fail(error, "helper parameter has a bad type");
            Emitted e;
            const std::string arg = "%p" + std::to_string(id);
            if (param_tys[i] == "void")
                return fail(error, "helper parameter cannot be void");
            if (t->kind == Type::Pointer) {
                const Type* pointee = type_of(t->elem);
                if (!pointee)
                    return fail(error,
                                "helper pointer parameter has an unknown "
                                "pointee type");
                if (t->width != StorageFunction &&
                    t->width != StoragePrivate) {
                    if (!validate_pointer_value_type(
                            f.param_types[i],
                            "OpFunctionParameter pointer value", error))
                        return false;
                    Ptr p;
                    p.cur_type = t->elem;
                    p.pointer_value_ready = true;
                    p.variable_pointer = true;
                    if (t->width == StorageStorageBuffer) {
                        p.space = Ptr::Space::Storage;
                        p.storage = StorageStorageBuffer;
                        p.val_addr = pointer_component_name(id, "addr");
                        if (opts_.robust_buffer_access) {
                            p.val_base =
                                pointer_component_name(id, "base");
                            p.val_end = pointer_component_name(id, "end");
                        }
                    } else if (t->width == StorageWorkgroup) {
                        p.space = Ptr::Space::Shared;
                        p.storage = StorageWorkgroup;
                        p.val_wg = pointer_component_name(id, "wg");
                    } else {
                        p.space = Ptr::Space::Physical;
                        p.storage = StoragePhysicalStorageBuffer;
                        p.val_addr = pointer_component_name(id, "addr");
                        Emitted iv;
                        iv.ty = "i64";
                        iv.text = p.val_addr;
                        values_[id] = iv;
                        uses_bda_ = true;
                    }
                    ptrs_[id] = p;
                    continue;
                }
                Ptr p;
                p.space = Ptr::Space::Function;
                p.llvm = arg;
                p.cur_type = t->elem;
                p.helper_aggregate =
                    pointee->kind == Type::Vector ||
                    pointee->kind == Type::Matrix;
                ptrs_[id] = p;
                continue;
            }
            if (t->kind == Type::Vector || t->kind == Type::Matrix) {
                const Type* st = scalar_of(t);
                e.ty = promoted_ty(*st);
                e.matrix = t->kind == Type::Matrix;
                if (e.matrix) e.rows = matrix_rows(f.param_types[i]);
                for (uint32_t k = 0; k < value_scalars(t); ++k) {
                    Emitted ce;
                    ce.ty = e.ty;
                    ce.text = tmp_expr("extractvalue " + param_tys[i] + " " +
                                       arg + ", " + std::to_string(k));
                    e.comps.push_back(ce);
                }
                e.uniform = false;
            } else {
                e.ty = promoted_ty(*t);
                e.text = arg;
                e.uniform = false;
            }
            values_[id] = e;
        }
        return true;
    }

    bool emit(std::string* error) {
        os_ << "; Aurora SPIR-V -> LLVM IR front-end\n";
        os_ << "; entry point: " << entry_name_ << "\n";
        for (const char* decl : {
                 "declare i32 @aurora.global_id_x() readnone nounwind willreturn",
                 "declare i32 @aurora.global_id_y() readnone nounwind willreturn",
                 "declare i32 @aurora.global_id_z() readnone nounwind willreturn",
                 "declare i32 @aurora.local_id_x() readnone nounwind willreturn",
                 "declare i32 @aurora.local_id_y() readnone nounwind willreturn",
                 "declare i32 @aurora.local_id_z() readnone nounwind willreturn",
                 "declare i32 @aurora.workgroup_id_x() readnone nounwind willreturn",
                 "declare i32 @aurora.workgroup_id_y() readnone nounwind willreturn",
                 "declare i32 @aurora.workgroup_id_z() readnone nounwind willreturn",
                 "declare i32 @aurora.num_workgroups_x() readnone nounwind willreturn",
                 "declare i32 @aurora.num_workgroups_y() readnone nounwind willreturn",
                 "declare i32 @aurora.num_workgroups_z() readnone nounwind willreturn",
                 "declare i32 @aurora.local_index() readnone nounwind willreturn",
                 "declare i32 @aurora.graphics_invocation_index() readnone nounwind willreturn",
                 "declare i32 @aurora.graphics_invocation_count() readnone nounwind willreturn",
                 "declare i32 @aurora.vertex_index() readnone nounwind willreturn",
                 "declare i32 @aurora.instance_index() readnone nounwind willreturn",
                 "declare i32 @aurora.base_vertex() readnone nounwind willreturn",
                 "declare i32 @aurora.base_instance() readnone nounwind willreturn",
                 "declare i32 @aurora.draw_index() readnone nounwind willreturn",
                 "declare i32 @aurora.view_index() readnone nounwind willreturn",
                 "declare i32 @aurora.push_i32(i32)",
                 "declare float @aurora.push_f32(i32)",
                 "declare i32 @aurora.inline_i32(i32)",
                 "declare float @aurora.inline_f32(i32)",
                 "declare ptr @aurora.buffer(i32) readnone nounwind willreturn",
                 "declare ptr @aurora.uniform_buffer(i32) readnone nounwind willreturn",
                 "declare ptr @aurora.buffer_array(i32, i32, i32)",
                 "declare ptr @aurora.uniform_buffer_array(i32, i32, i32)",
                 "declare ptr @aurora.shared(i32) readnone nounwind willreturn",
                 "declare ptr @aurora.shared_ptr(i32)",
                 "declare i32 @aurora.shared_offset(ptr)",
                 "declare ptr @aurora.buffer_ptr(i64)",
                 "declare ptr @aurora.stage_in(i32)",
                 "declare ptr @aurora.stage_out(i32)",
                 "declare void @aurora.barrier()",
                 "declare void @aurora.barrier_scoped(i32, i32)",
                 "declare void @aurora.memory_barrier(i32, i32)",
                 "declare void @aurora.discard()",
                 "declare void @aurora.cache_policy(i32)",
                 "declare float @aurora.f16_to_f32(i16) readnone nounwind willreturn",
                 "declare i16 @aurora.f32_to_f16(float) readnone nounwind willreturn",
                 "declare i16 @aurora.f32_to_f16_rtz(float) readnone nounwind willreturn",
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
                 "declare float @aurora.texture_sample_array"
                 "(i32, float, float, float, i32)",
                 "declare float @aurora.texture_sample_3d"
                 "(i32, float, float, float, i32)",
                 "declare float @aurora.texture_sample_cube"
                 "(i32, float, float, float, i32)",
                 "declare float @aurora.texture_sample_cube_array"
                 "(i32, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_grad"
                 "(i32, float, float, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_grad_array"
                 "(i32, float, float, float, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_grad_3d"
                 "(i32, float, float, float, float, float, float, float, float, "
                 "float, i32)",
                 "declare float @aurora.texture_sample_grad_cube"
                 "(i32, float, float, float, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_grad_cube_array"
                 "(i32, float, float, float, float, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_dref"
                 "(i32, float, float, float)",
                 "declare float @aurora.texture_sample_dref_array"
                 "(i32, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_3d"
                 "(i32, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_cube"
                 "(i32, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_cube_array"
                 "(i32, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad"
                 "(i32, float, float, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad_array"
                 "(i32, float, float, float, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad_3d"
                 "(i32, float, float, float, float, float, float, float, float, "
                 "float, float)",
                 "declare float @aurora.texture_sample_dref_grad_cube"
                 "(i32, float, float, float, float, float, float, float, float)",
                 "declare float @aurora.texture_sample_dref_grad_cube_array"
                 "(i32, float, float, float, float, float, float, float, float, "
                 "float)",
                 "declare float @aurora.texture_sample_lod"
                 "(i32, float, float, float, i32)",
                 "declare float @aurora.texture_sample_lod_array"
                 "(i32, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_lod_3d"
                 "(i32, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_lod_cube"
                 "(i32, float, float, float, float, i32)",
                 "declare float @aurora.texture_sample_lod_cube_array"
                 "(i32, float, float, float, float, float, i32)",
                 "declare i32 @aurora.texture_width(i32)",
                 "declare i32 @aurora.texture_height(i32)",
                 "declare i32 @aurora.texture_mip_count(i32)",
                 "declare float @aurora.texture_fetch(i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_array"
                 "(i32, i32, i32, i32, i32)",
                 "declare float @aurora.texture_fetch_3d"
                 "(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_sample_i32"
                 "(i32, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32_array"
                 "(i32, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32_3d"
                 "(i32, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32_cube"
                 "(i32, float, float, float, i32)",
                 "declare i32 @aurora.texture_sample_i32_cube_array"
                 "(i32, float, float, float, float, i32)",
                 "declare i32 @aurora.texture_fetch_i32(i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_i32_array"
                 "(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.texture_fetch_i32_3d"
                 "(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load(i32, i32, i32)",
                 "declare void @aurora.storage_image_store(i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_dim(i32, i32)",
                 "declare i32 @aurora.storage_image_format(i32)",
                 "declare i32 @aurora.storage_image_format_array(i32, i32, i32)",
                 "declare i32 @aurora.storage_image_meta(i32)",
                 "declare i32 @aurora.storage_image_meta_array(i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_array(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_dim_array(i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_u32(i32, i32, i32)",
                 "declare void @aurora.storage_image_store_u32(i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_u32_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_u32_array(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_b8(i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_b8(i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_b8_array(i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_b8_array(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_b16(i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_b16(i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_b16_array(i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_b16_array(i32, i32, i32, i32, i32, i32)",
                 "declare i64 @aurora.storage_image_load_rgba16f(i32, i32, i32)",
                 "declare i64 @aurora.storage_image_load_rgba16f_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_rgba16f(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_rgba16f_array(i32, i32, i32, i32, i32, i32, i32)",
                 "declare i64 @aurora.storage_image_load_pair(i32, i32, i32)",
                 "declare i64 @aurora.storage_image_load_pair_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_pair(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_pair_array(i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w0(i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w1(i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w2(i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w3(i32, i32, i32)",
                 "declare void @aurora.storage_image_store_quad_lo(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_quad_hi(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w0_array(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w1_array(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w2_array(i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_load_quad_w3_array(i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_quad_lo_array(i32, i32, i32, i32, i32, i32, i32)",
                 "declare void @aurora.storage_image_store_quad_hi_array(i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_atomic(i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_atomic_array(i32, i32, i32, i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_atomic_s32(i32, i32, i32, i32, i32, i32)",
                 "declare i32 @aurora.storage_image_atomic_s32_array(i32, i32, i32, i32, i32, i32, i32, i32)",
                 "declare i64 @aurora.buffer_range(i32)",
                 "declare i64 @aurora.buffer_array_range(i32, i32, i32)",
                 "declare ptr @aurora.null_load_ptr()",
                 "declare ptr @aurora.null_store_ptr()",
                 "declare float @aurora.fabs(float) readnone nounwind willreturn",
                 "declare float @aurora.fsqrt(float) readnone nounwind willreturn",
                 "declare float @aurora.ffma(float, float, float) readnone nounwind willreturn",
                 "declare float @aurora.fmin(float, float) readnone nounwind willreturn",
                 "declare float @aurora.fmax(float, float) readnone nounwind willreturn",
                 "declare float @aurora.ftrunc(float) readnone nounwind willreturn",
                 "declare float @aurora.ffloor(float) readnone nounwind willreturn",
                 "declare float @aurora.fceil(float) readnone nounwind willreturn",
                 "declare float @aurora.ffract(float) readnone nounwind willreturn",
                 "declare i32 @aurora.iabs(i32) readnone nounwind willreturn",
                 "declare i32 @aurora.imin(i32, i32) readnone nounwind willreturn",
                 "declare i32 @aurora.imax(i32, i32) readnone nounwind willreturn",
                 "declare i32 @aurora.umin(i32, i32) readnone nounwind willreturn",
                 "declare i32 @aurora.umax(i32, i32) readnone nounwind willreturn",
                 "declare i32 @aurora.atomic_i32(ptr, i32, i32, i32, i32, i32, i32)",
                 "declare i64 @aurora.atomic_i64(ptr, i64, i64, i32, i32, i32, i32, i32)",
                 "declare i1 @aurora.subgroup_elect()",
                 "declare i1 @aurora.subgroup_all(i32)",
                 "declare i1 @aurora.subgroup_any(i32)",
                 "declare i1 @aurora.subgroup_all_equal(i32, i32)",
                 "declare i32 @aurora.subgroup_ballot(i32)",
                 "declare i32 @aurora.subgroup_shfl(i32, i32, i32)",
                 "declare i32 @aurora.subgroup_broadcast_first(i32)",
                 "declare i32 @aurora.subgroup_reduce(i32, i32, i32)",
                 "declare i64 @aurora.subgroup_reduce64(i64, i32, i32)",
                 "declare i1 @aurora.subgroup_all_equal64(i64)",
                 "declare i32 @aurora.subgroup_local_id() readnone nounwind willreturn",
                 "declare i32 @aurora.subgroup_id() readnone nounwind willreturn",
                 "declare i32 @aurora.num_subgroups() readnone nounwind willreturn",
                 "declare i32 @aurora.popc(i32) readnone nounwind willreturn",
                 "declare i32 @aurora.clz(i32) readnone nounwind willreturn",
                 "declare i32 @aurora.brev(i32) readnone nounwind willreturn",
                 "declare i32 @aurora.ctz(i32) readnone nounwind willreturn",
             }) {
            os_ << decl << "\n";
        }
        os_ << "\n";
        // Helper functions first (in any order; calls may be forward).
        for (const Function& f : functions_) {
            if (f.id == entry_id_) continue;
            if (!emit_function(f, false, error)) return false;
            os_ << "\n";
        }
        for (const Function& f : functions_) {
            if (f.id != entry_id_) continue;
            if (!emit_function(f, true, error)) return false;
        }
        return true;
    }

    // Emit the workgroup-memory zero-initialization prologue required by
    // shaderZeroInitializeWorkgroupMemory for Workgroup variables carrying an
    // OpConstantNull initializer.  Every invocation walks disjoint 4-byte
    // words (with a bounded tail for sub-word-sized allocations), then the
    // whole workgroup synchronizes at a barrier before user code starts.  The
    // stores/barrier execute through the ordinary AISA LDS/STS path on both
    // RefBackend and the RTL SimBackend.
    bool emit_workgroup_zero_init(uint32_t first_bb_id, std::string* error) {
        (void)error;
        const std::string first_bb = "bb" + std::to_string(first_bb_id);
        const uint32_t total_bytes = smem_bytes_;
        if (total_bytes == 0) {
            emit_line("br label %" + first_bb);
            return true;
        }
        const uint32_t word_count = total_bytes / 4;
        const uint32_t tail = total_bytes % 4;
        const uint32_t local_total =
            local_size_[0] * local_size_[1] * local_size_[2];
        std::string lane = tmp_expr("call i32 @aurora.local_index()");
        if (word_count > 0 && local_total > 0) {
            const uint32_t iters =
                (word_count + local_total - 1) / local_total;
            emit_line("br label %wg_init_loop");
            os_ << "wg_init_loop:\n";
            os_ << "  %wg_iter = phi i32 [ 0, %wg_entry ], "
                   "[ %wg_iter_next, %wg_init_loop ]\n";
            const std::string base = tmp_expr(
                "mul i32 %wg_iter, " + std::to_string(local_total));
            const std::string idx0 =
                tmp_expr("add i32 " + base + ", " + lane);
            const std::string oob = tmp_expr(
                "icmp uge i32 " + idx0 + ", " + std::to_string(word_count));
            const std::string last = tmp_expr(
                "sub i32 " + std::to_string(word_count) + ", 1");
            const std::string idx =
                tmp_expr("select i1 " + oob + ", i32 " + last + ", i32 " +
                         idx0);
            const std::string off = tmp_expr("shl i32 " + idx + ", 2");
            const std::string basep =
                tmp_expr("call ptr @aurora.shared(i32 0)");
            const std::string p = tmp_expr(
                "getelementptr i8, ptr " + basep + ", i32 " + off);
            emit_line("store i32 0, ptr " + p + ", align 4");
            os_ << "  %wg_iter_next = add i32 %wg_iter, 1\n";
            const std::string more = tmp_expr(
                "icmp ult i32 %wg_iter_next, " + std::to_string(iters));
            emit_line("br i1 " + more + ", label %wg_init_loop, label "
                      "%wg_init_done");
            os_ << "wg_init_done:\n";
        }
        if (tail > 0) {
            const std::string is0 =
                tmp_expr("icmp eq i32 " + lane + ", 0");
            emit_line("br i1 " + is0 + ", label %wg_tail, label %wg_tail_done");
            os_ << "wg_tail:\n";
            const uint32_t off = word_count * 4;
            const std::string p = tmp_expr(
                "call ptr @aurora.shared(i32 " + std::to_string(off) + ")");
            if (tail >= 2) {
                emit_line("store i16 0, ptr " + p + ", align 2");
                if (tail == 3) {
                    const std::string p2 = tmp_expr(
                        "getelementptr i8, ptr " + p + ", i32 2");
                    emit_line("store i8 0, ptr " + p2 + ", align 1");
                }
            } else {
                emit_line("store i8 0, ptr " + p + ", align 1");
            }
            emit_line("br label %wg_tail_done");
            os_ << "wg_tail_done:\n";
        }
        emit_line("call void @aurora.barrier()");
        emit_line("br label %" + first_bb);
        return true;
    }

    // Flatten a constant aggregate (private/function array or vector) into
    // scalar Emitted values for scalarised slot initialization.
    bool flatten_constant_scalars(uint32_t id, std::vector<Emitted>* out,
                                  std::string* error) {
        auto cit = constants_.find(id);
        if (cit == constants_.end())
            return fail(error, "aggregate initializer is not a constant");
        const Constant& c = cit->second;
        const Type* t = type_of(c.type);
        if (!t) return fail(error, "aggregate initializer has unknown type");
        if (t->kind == Type::Array) {
            if (c.composite) {
                for (uint32_t w : c.words)
                    if (!flatten_constant_scalars(w, out, error)) return false;
                return true;
            }
            const uint32_t n = value_scalars(t);
            const Type* st = scalar_of(t);
            const std::string sty = st ? promoted_ty(*st) : "";
            if (sty.empty() || sty == "ptr")
                return fail(error, "unsupported private array element type");
            for (uint32_t k = 0; k < n; ++k) {
                Emitted e;
                e.ty = sty;
                e.text = zero_literal(sty);
                e.uniform = true;
                out->push_back(e);
            }
            return true;
        }
        Emitted e;
        if (!operand(id, &e, error)) return false;
        if (e.matrix || e.is_vector()) {
            for (uint32_t k = 0; k < e.count(); ++k) out->push_back(e.comp(k));
        } else {
            out->push_back(e);
        }
        return true;
    }

    bool init_scalar_slots(const std::vector<std::string>& slots,
                           const std::string& sty, uint32_t initializer,
                           std::string* error) {
        if (!initializer) return true;
        std::vector<Emitted> vals;
        if (!flatten_constant_scalars(initializer, &vals, error)) return false;
        if (vals.size() != slots.size())
            return fail(error, "aggregate initializer size does not match "
                               "its scalar slots");
        for (size_t k = 0; k < slots.size(); ++k) {
            if (vals[k].ty != sty)
                return fail(error, "aggregate initializer element type "
                                   "mismatch");
            emit_line("store " + sty + " " + vals[k].text + ", ptr " +
                      slots[k] + ", align " + std::to_string(align_of(sty)));
        }
        return true;
    }

    // Function-storage prologue.  Scalars use a single alloca; vectors and
    // matrices become one alloca per scalar element so mem2reg can promote
    // them (LLVM's mem2reg does not promote aggregate allocas).
    bool emit_function_prologue(const Function& f, bool entry,
                                std::string* error) {
        if (entry && uses_helper_state_) {
            os_ << "  %helper_state = alloca i32, align 4\n";
            os_ << "  store i32 0, ptr %helper_state, align 4\n";
        }
        // Hoist the scalarized aggregate staging allocas for helper-call
        // pointer arguments into the function entry block so SROA/mem2reg can
        // promote them after always-inline expansion.
        for (const Block& b : f.blocks) {
            for (const Insn& ins : b.insns) {
                if (ins.op != OpFunctionCall || ins.args.size() < 3) continue;
                const Function* callee = nullptr;
                for (const Function& cf : functions_)
                    if (cf.id == ins.args[2]) callee = &cf;
                if (!callee) continue;
                if (callee->param_types.size() + 3 != ins.args.size())
                    continue;
                for (size_t i = 0; i < callee->param_types.size(); ++i) {
                    const Type* pt = type_of(callee->param_types[i]);
                    if (!pt || pt->kind != Type::Pointer) continue;
                    const Type* pointee = type_of(pt->elem);
                    if (!pointee || (pointee->kind != Type::Vector &&
                                     pointee->kind != Type::Matrix))
                        continue;
                    const bool mat = pointee->kind == Type::Matrix;
                    const Type* et = mat ? type_of(type_of(pointee->elem)->elem)
                                         : type_of(pointee->elem);
                    if (!et) continue;
                    std::string elem_ty = llvm_scalar(*et);
                    if (elem_ty.empty()) continue;
                    const uint32_t rows =
                        mat ? matrix_rows(pt->elem) : 0;
                    const uint32_t cols =
                        mat ? matrix_cols(pt->elem) : 0;
                    const uint32_t stride =
                        mat ? (matrix_stride(pt->elem)
                                   ? matrix_stride(pt->elem)
                                   : 4 * rows)
                            : 4;
                    const uint32_t words =
                        mat ? cols * (stride / 4) : pointee->count;
                    if (words == 0) continue;
                    const std::string slot =
                        "%callslot" + std::to_string(ins.args[1]) + "_" +
                        std::to_string(i);
                    call_arg_slots_[{ins.args[1], static_cast<uint32_t>(i)}] =
                        slot;
                    os_ << "  " << slot << " = alloca [" << words << " x "
                        << elem_ty << "], align 16\n";
                }
            }
        }
        for (const auto& kv : f.vars) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) return fail(error, "function variable has a bad type");
            if (pt->kind == Type::Pointer) {
                Ptr p;
                p.var_id = kv.first;
                p.cur_type = vt->elem;
                p.storage = v.storage;
                if (!setup_pointer_var(pt, "%var" + std::to_string(kv.first),
                                       &p, error))
                    return false;
                ptrs_[kv.first] = p;
                continue;
            }
            if (type_contains_logical_pointer_value(vt->elem)) {
                Ptr p;
                p.var_id = kv.first;
                p.storage = v.storage;
                if (!setup_pointer_aggregate_var(
                        vt->elem, "%var" + std::to_string(kv.first), &p,
                        error))
                    return false;
                ptrs_[kv.first] = p;
                continue;
            }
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
            if (pt->kind == Type::Vector || pt->kind == Type::Matrix ||
                pt->kind == Type::Array) {
                const Type* st = scalar_of(pt);
                const std::string sty = st ? promoted_ty(*st) : "";
                if (sty.empty() || sty == "ptr")
                    return fail(error, "unsupported aggregate variable type");
                const uint32_t n = value_scalars(pt);
                if (n == 0 || n > 4096)
                    return fail(error, "unsupported aggregate variable size");
                std::vector<std::string> slots;
                slots.reserve(n);
                for (uint32_t k = 0; k < n; ++k) {
                    const std::string name =
                        "%var" + std::to_string(kv.first) + "_" +
                        std::to_string(k);
                    slots.push_back(name);
                    os_ << "  " << name << " = alloca " << sty << ", align "
                        << align_of(sty) << "\n";
                    os_ << "  store " << sty << " " << zero_literal(sty)
                        << ", ptr " << name << ", align " << align_of(sty)
                        << "\n";
                }
                if (!init_scalar_slots(slots, sty, v.initializer, error))
                    return false;
                aggregate_slots_[kv.first] = std::move(slots);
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
            const bool descriptor_storage =
                v.storage == StorageStorageBuffer ||
                v.storage == StorageUniform ||
                v.storage == StorageUniformConstant;
            if (descriptor_storage && !static_used_ids_.count(kv.first))
                continue;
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
                case StorageUniform: {
                    // The descriptor base is materialised lazily at first use
                    // so long straight-line shaders with many buffers do not
                    // keep every 64-bit descriptor pair live at once.
                    // Uniform blocks use the same {base,size} slot with a
                    // read-only Ptr::storage marker (StorageUniform).
                    // Vulkan 1.3 inline uniform blocks are identified by the
                    // pipeline-layout map (descriptor type is not encoded in
                    // SPIR-V): their constant-bank data offset comes from the
                    // layout and loads lower to LDC instead of a descriptor
                    // pair + LDG.
                    auto decit = decorations_.find(kv.first);
                    const bool is_inline =
                        v.storage == StorageUniform && decit != decorations_.end() &&
                        decit->second.has_set && decit->second.has_binding &&
                        opts_.inline_uniform_offsets.count(
                            {decit->second.set, decit->second.binding}) != 0;
                    if (is_inline) {
                        const std::pair<uint32_t, uint32_t> key = {
                            decit->second.set, decit->second.binding};
                        const uint32_t base =
                            opts_.inline_uniform_offsets.at(key);
                        auto sit = opts_.inline_uniform_sizes.find(key);
                        if (sit == opts_.inline_uniform_sizes.end())
                            return fail(error,
                                        "inline uniform block variable '" +
                                            std::to_string(kv.first) +
                                            "' has no layout byte capacity");
                        const uint32_t cap = sit->second;
                        const uint32_t block_bytes = size_bytes(vt->elem);
                        if (block_bytes == 0 || cap == 0 ||
                            (cap % 4) != 0)
                            return fail(error,
                                        "inline uniform block variable '" +
                                            std::to_string(kv.first) +
                                            "' has invalid layout capacity " +
                                            std::to_string(cap) + " bytes");
                        if (block_bytes > cap)
                            return fail(error,
                                        "inline uniform block variable '" +
                                            std::to_string(kv.first) +
                                            "' is " +
                                            std::to_string(block_bytes) +
                                            " bytes but the pipeline layout "
                                            "descriptorCount is " +
                                            std::to_string(cap) + " bytes");
                        if (base < aurora::abi::INLINE_UNIFORM_TABLE ||
                            static_cast<uint64_t>(base) + cap >
                                aurora::abi::CONST_BANK_BYTES)
                            return fail(error,
                                        "inline uniform block constant-bank "
                                        "range is outside the inline table");
                        p.space = Ptr::Space::InlineUniform;
                        p.storage = StorageUniform;
                        p.inline_base = base;
                        p.inline_capacity = cap;
                        break;
                    }
                    p.space = Ptr::Space::Storage;
                    auto cit = descriptor_counts_.find(kv.first);
                    const uint32_t count =
                        cit == descriptor_counts_.end() ? 1 : cit->second;
                    const Type* at = type_of(p.cur_type);
                    const bool is_array =
                        at && (at->kind == Type::Array ||
                               at->kind == Type::RuntimeArray);
                    if (count > 1 || is_array) {
                        if (!is_array)
                            return fail(error,
                                        "descriptor array metadata does not "
                                        "match the variable type");
                        p.descriptor_array = true;
                        p.descriptor_count = count;
                    }
                    break;
                }
                case StorageUniformConstant: {
                    // The sampler/image handle is not a memory pointer: it is
                    // the constant-bank offset resolved at OpLoad.  Storage
                    // images use their own descriptor table.
                    auto sit = storage_slots_.find(kv.first);
                    auto tit = texel_slots_.find(kv.first);
                    if (tit != texel_slots_.end()) {
                        p.space = Ptr::Space::TexelBuffer;
                        p.storage_desc = tit->second;
                        p.storage_format = storage_formats_[kv.first];
                        p.texel_uniform = texel_uniform_[kv.first];
                    } else if (sit != storage_slots_.end()) {
                        p.space = Ptr::Space::StorageImage;
                        p.storage_desc = sit->second;
                        p.storage_format = storage_formats_[kv.first];
                        const Type* img_t = nullptr;
                        if (pt->kind == Type::Image) {
                            img_t = pt;
                        } else if (pt->kind == Type::Array ||
                                   pt->kind == Type::RuntimeArray) {
                            const Type* e = type_of(pt->elem);
                            if (e && e->kind == Type::Image) img_t = e;
                        }
                        if (img_t) {
                            p.storage_1d = img_t->image_dim == 0;
                            p.storage_arrayed = img_t->image_arrayed != 0;
                        }
                    } else {
                        p.space = Ptr::Space::SampledImage;
                        p.tex_desc =
                            std::to_string(texture_slots_.at(kv.first));
                    }
                    auto cit = descriptor_counts_.find(kv.first);
                    const uint32_t count =
                        cit == descriptor_counts_.end() ? 1 : cit->second;
                    const Type* at = type_of(p.cur_type);
                    const bool is_array =
                        at && (at->kind == Type::Array ||
                               at->kind == Type::RuntimeArray);
                    if (count > 1 || is_array) {
                        if (!is_array)
                            return fail(error,
                                        "image descriptor array metadata "
                                        "does not match the variable type");
                        p.descriptor_array = true;
                        p.descriptor_count = count;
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
                    if (!entry &&
                        std::find(shared_priv_ids_.begin(),
                                  shared_priv_ids_.end(),
                                  kv.first) != shared_priv_ids_.end()) {
                        p.llvm = "%privarg" + std::to_string(kv.first);
                        p.storage = StoragePrivate;
                        break;
                    }
                    if (pt->kind == Type::Pointer) {
                        if (!setup_pointer_var(
                                pt, "%priv" + std::to_string(kv.first), &p,
                                error))
                            return false;
                        break;
                    }
                    if (type_contains_logical_pointer_value(vt->elem)) {
                        if (!setup_pointer_aggregate_var(
                                vt->elem, "%priv" + std::to_string(kv.first),
                                &p, error))
                            return false;
                        break;
                    }
                    if (pt->kind == Type::Array ||
                        pt->kind == Type::Vector ||
                        pt->kind == Type::Matrix) {
                        const Type* st = scalar_of(pt);
                        const std::string sty =
                            st ? promoted_ty(*st) : "";
                        if (sty.empty() || sty == "ptr")
                            return fail(error,
                                        "unsupported private variable type");
                        const uint32_t n = value_scalars(pt);
                        if (pt->kind == Type::Array && (n == 0 || n > 4096))
                            return fail(error,
                                        "unsupported private array size");
                        std::vector<std::string> slots;
                        slots.reserve(n);
                        for (uint32_t k = 0; k < n; ++k) {
                            const std::string name =
                                "%priv" + std::to_string(kv.first) + "_" +
                                std::to_string(k);
                            slots.push_back(name);
                            os_ << "  " << name << " = alloca " << sty
                                << ", align " << align_of(sty) << "\n";
                            os_ << "  store " << sty << " "
                                << zero_literal(sty) << ", ptr " << name
                                << ", align " << align_of(sty) << "\n";
                        }
                        if (!init_scalar_slots(slots, sty, v.initializer,
                                               error))
                            return false;
                        aggregate_slots_[kv.first] = std::move(slots);
                        p.scalars = aggregate_slots_[kv.first];
                        break;
                    }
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
                        p.location = static_cast<int32_t>(d.location);
                        p.stage_base = base;
                    }
                    break;
                case StorageOutput: {
                    p.space = Ptr::Space::StageOut;
                    uint32_t base = 0;
                    auto odit = decorations_.find(kv.first);
                    if (odit != decorations_.end() &&
                        odit->second.has_builtin &&
                        odit->second.builtin == BuiltInSampleMask) {
                        p.builtin = BuiltInSampleMask;
                        base = sample_mask_offset_;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInPointSize) {
                        p.builtin = BuiltInPointSize;
                        base = 16u;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInViewportIndex) {
                        p.builtin = BuiltInViewportIndex;
                        base = viewport_index_offset_;
                    } else if (odit != decorations_.end() &&
                               odit->second.has_builtin &&
                               odit->second.builtin == BuiltInFragDepth) {
                        p.builtin = BuiltInFragDepth;
                        base = frag_depth_offset_;
                    } else if (pt->kind != Type::Struct) {
                        const Decoration& d = decorations_.at(kv.first);
                        if (exec_model_ == ExecutionModelVertex) {
                            base = 16u +
                                   (vertex_point_size_output_ ? 16u : 0u) +
                                   (vertex_viewport_index_output_ ? 16u : 0u) +
                                   16 * d.location;
                        } else if (d.has_index && d.index == 1) {
                            base = dual_source_offset_;
                        } else {
                            base = 16 * d.location;
                        }
                    }
                    p.stage_base = base;
                    break;
                }
                default:
                    continue;
            }
            ptrs_[kv.first] = p;
        }
        if (entry && graphics_ && has_sample_mask_) {
            const std::string sp = tmp_expr(
                "call ptr @aurora.stage_out(i32 " +
                std::to_string(sample_mask_offset_) + ")");
            emit_line("store i32 -1, ptr " + sp + ", align 4");
        }
        for (const auto& kv : f.vars) {
            const Variable& v = kv.second;
            const Type* vt = type_of(v.type);
            const Type* pt = vt && vt->kind == Type::Pointer
                                 ? type_of(vt->elem)
                                 : nullptr;
            if (!pt) return fail(error, "function variable has a bad type");
            if (pt->kind == Type::Pointer) continue;  // set up above
            if (ptrs_.count(kv.first)) continue;  // pointer aggregate set up above
            Ptr p;
            p.var_id = kv.first;
            p.cur_type = vt->elem;
            if (pt->kind == Type::Coop) {
                p.space = Ptr::Space::Coop;
                p.coop_tile = coop_var_tiles_.at(kv.first);
            } else if (pt->kind == Type::Vector ||
                       pt->kind == Type::Matrix ||
                       pt->kind == Type::Array) {
                p.space = Ptr::Space::Function;
                p.scalars = aggregate_slots_.at(kv.first);
            } else {
                p.space = Ptr::Space::Function;
                p.llvm = alloca_names_.at(kv.first);
            }
            ptrs_[kv.first] = p;
        }
        // Pointer phi operands from module-level descriptor variables are
        // materialised once in the entry prologue so the phi itself only
        // emits SSA phi instructions.
        for (uint32_t id : pointer_phi_operands_) {
            auto pit = ptrs_.find(id);
            if (pit == ptrs_.end() || pit->second.pointer_var) continue;
            if (pit->second.pointer_value_ready) continue;
            if (pit->second.space != Ptr::Space::Storage &&
                pit->second.space != Ptr::Space::Shared)
                continue;
            if (!materialize_pointer_value(id, &pit->second, error))
                return false;
        }
        // Pointer-valued variables with a non-null initializer (a module
        // scope OpVariable) are stored after every global descriptor pointer
        // slot has been materialised.
        auto init_pointer_var = [&](uint32_t id, const Variable& v) -> bool {
            if (!v.initializer || pointer_constant_null(v.initializer))
                return true;
            const Type* vt = type_of(v.type);
            if (!vt || vt->kind != Type::Pointer) return true;
            auto pit = ptrs_.find(id);
            if (pit == ptrs_.end() || !pit->second.pointer_var) return true;
            std::string addr, base, end, wg;
            if (!pointer_value_components(v.initializer, vt->elem, &addr,
                                          &base, &end, &wg, error))
                return false;
            return store_pointer_var_slots(pit->second, addr, base, end, wg,
                                           error);
        };
        for (const auto& kv : f.vars)
            if (!init_pointer_var(kv.first, kv.second)) return false;
        for (const auto& kv : variables_)
            if (!init_pointer_var(kv.first, kv.second)) return false;
        return true;
    }

    static std::string zero_literal(const std::string& ty) {
        if (ty == "float") return "0.000000e+00";
        if (ty == "double") return "0.000000e+00";
        if (ty == "i1") return "false";
        return "0";
    }

    static bool produces_result(uint16_t op) {
        switch (op) {
            case OpUndef:
            case OpLoad:
            case OpAccessChain:
            case OpInBoundsAccessChain:
            case OpCopyObject:
            case OpCopyLogical:
            case OpCompositeConstruct:
            case OpCompositeExtract:
            case OpVectorShuffle:
            case OpVectorExtractDynamic:
            case OpVectorInsertDynamic:
            case OpTranspose:
            case OpOuterProduct:
            case OpMatrixTimesScalar:
            case OpMatrixTimesVector:
            case OpVectorTimesMatrix:
            case OpMatrixTimesMatrix:
            case OpDot:
            case OpFunctionCall:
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
            case OpFOrdEqual: case OpFUnordEqual:
            case OpFOrdNotEqual: case OpFUnordNotEqual:
            case OpFOrdLessThan: case OpFUnordLessThan:
            case OpFOrdGreaterThan: case OpFUnordGreaterThan:
            case OpFOrdLessThanEqual: case OpFUnordLessThanEqual:
            case OpFOrdGreaterThanEqual: case OpFUnordGreaterThanEqual:
            case OpIsNan: case OpIsInf: case OpIsFinite:
            case OpIsNormal: case OpSignBitSet:
            case OpFMod:
            case OpNot: case OpSNegate: case OpFNegate:
            case OpBitFieldInsert: case OpBitFieldSExtract:
            case OpBitFieldUExtract: case OpBitReverse: case OpBitCount:
            case OpIAddCarry: case OpISubBorrow:
            case OpUMulExtended: case OpSMulExtended:
            case OpDPdx: case OpDPdy: case OpFwidth:
            case OpDPdxFine: case OpDPdyFine: case OpFwidthFine:
            case OpDPdxCoarse: case OpDPdyCoarse: case OpFwidthCoarse:
            case OpConvertFToU: case OpConvertFToS:
            case OpConvertSToF: case OpConvertUToF:
            case OpBitcast: case OpFConvert: case OpSConvert: case OpUConvert:
            case OpConvertUToPtr: case OpConvertPtrToU:
            case OpPhi:
            case OpIsHelperInvocationEXT:
            case OpSDot: case OpUDot: case OpSUDot:
            case OpSDotAccSat: case OpUDotAccSat: case OpSUDotAccSat:
            case OpCooperativeMatrixLoadKHR:
            case OpCooperativeMatrixMulAddKHR:
            case OpCooperativeMatrixLengthKHR:
            case OpImageRead:
            case OpImageQuerySize:
            case OpImageQuerySizeLod:
            case OpImageQueryLevels:
            case OpImageSampleDrefImplicitLod:
            case OpImageSampleDrefExplicitLod:
            case OpGroupNonUniformElect:
            case OpGroupNonUniformAll:
            case OpGroupNonUniformAny:
            case OpGroupNonUniformAllEqual:
            case OpGroupNonUniformBroadcast:
            case OpGroupNonUniformBroadcastFirst:
            case OpGroupNonUniformBallot:
            case OpGroupNonUniformInverseBallot:
            case OpGroupNonUniformBallotBitExtract:
            case OpGroupNonUniformBallotBitCount:
            case OpGroupNonUniformBallotFindLSB:
            case OpGroupNonUniformBallotFindMSB:
            case OpGroupNonUniformShuffle:
            case OpGroupNonUniformShuffleXor:
            case OpGroupNonUniformShuffleUp:
            case OpGroupNonUniformShuffleDown:
            case OpGroupNonUniformIAdd:
            case OpGroupNonUniformFAdd:
            case OpGroupNonUniformIMul:
            case OpGroupNonUniformFMul:
            case OpGroupNonUniformSMin:
            case OpGroupNonUniformUMin:
            case OpGroupNonUniformFMin:
            case OpGroupNonUniformSMax:
            case OpGroupNonUniformUMax:
            case OpGroupNonUniformFMax:
            case OpGroupNonUniformBitwiseAnd:
            case OpGroupNonUniformBitwiseOr:
            case OpGroupNonUniformBitwiseXor:
            case OpGroupNonUniformLogicalAnd:
            case OpGroupNonUniformLogicalOr:
            case OpGroupNonUniformLogicalXor:
            case OpGroupNonUniformQuadBroadcast:
            case OpGroupNonUniformQuadSwap:
                return true;
            default:
                return false;
        }
    }

    // A phi may textually precede the value defined on its backedge.  When
    // such a value is later emitted under an internal %g name, give it the
    // canonical %v<id> name the phi already references.
    bool alias_forward_result(uint32_t id, std::string* error) {
        if (!forward_ids_.count(id)) return true;
        auto pit = ptrs_.find(id);
        if (pit != ptrs_.end() && !pit->second.pointer_var &&
            pit->second.space != Ptr::Space::Physical) {
            Ptr& p = pit->second;
            if (!p.pointer_value_ready) {
                if (!materialize_pointer_value(id, &p, error)) return false;
            }
            auto alias_field = [&](std::string& field, const char* suffix,
                                   const char* ty) {
                if (field.empty()) return;
                const std::string alias =
                    pointer_component_name(id, suffix);
                if (field == alias) return;
                if (field[0] == '%') {
                    emit_line(alias + " = add " + ty + " " + field + ", 0");
                    field = alias;
                }
            };
            if (p.space == Ptr::Space::Storage) {
                alias_field(p.val_addr, "addr", "i64");
                if (opts_.robust_buffer_access) {
                    alias_field(p.val_base, "base", "i64");
                    alias_field(p.val_end, "end", "i64");
                }
            } else if (p.space == Ptr::Space::Shared) {
                alias_field(p.val_wg, "wg", "i32");
            }
        }
        auto it = values_.find(id);
        if (it == values_.end()) return true;
        Emitted& e = it->second;
        if (e.coop || e.is_vector()) return true;
        if (e.text.size() < 2 || e.text[0] != '%' || e.text[1] != 'g')
            return true;
        const std::string alias = "%v" + std::to_string(id);
        if (e.ty == "float")
            emit_line(alias + " = fadd float " + e.text + ", 0.0");
        else if (e.ty == "i16" || e.ty == "i32" || e.ty == "i64")
            emit_line(alias + " = add " + e.ty + " " + e.text + ", 0");
        else
            return true;
        e.text = alias;
        return true;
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
                                   " has no definition (in opcode " +
                                   std::to_string(current_op_) + ")");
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
        // OpConstantNull for an aggregate is stored as a single zero word;
        // materialise it as a zero scalarised vector/matrix.
        if (!c.composite && t->kind == Type::Vector &&
            c.words.size() == 1 && c.words[0] == 0) {
            const Type* et = type_of(t->elem);
            if (!et) return fail(error, "vector null constant has an unknown "
                                         "element type");
            e.ty = llvm_scalar(*et);
            for (uint32_t k = 0; k < t->count; ++k) {
                Emitted ce;
                ce.ty = e.ty;
                ce.text = zero_literal(e.ty);
                ce.uniform = true;
                e.comps.push_back(ce);
            }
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
            if (t->kind == Type::Matrix) {
                const Type* col = type_of(t->elem);
                if (!col || col->kind != Type::Vector)
                    return fail(error, "matrix constant has a bad column type");
                e.matrix = true;
                e.rows = col->count;
                e.ty = llvm_scalar(*type_of(col->elem));
                for (uint32_t word : c.words) {
                    Emitted ce;
                    if (!operand(word, &ce, error)) return false;
                    if (!ce.is_vector() || ce.count() != e.rows)
                        return fail(error,
                                    "matrix constant column width mismatch");
                    for (const Emitted& part : ce.comps)
                        e.comps.push_back(part);
                    e.uniform = e.uniform && ce.uniform;
                }
                if (e.comps.size() != t->count * e.rows)
                    return fail(error, "matrix constant column count "
                                       "mismatch");
                *out = e;
                return true;
            }
            if (t->kind == Type::Array) {
                if (c.words.size() != t->count)
                    return fail(error, "array constant element count "
                                       "mismatch");
                const Type* st = scalar_of(t);
                if (!st) return fail(error, "array constant has no scalar "
                                             "element type");
                const std::string sty = promoted_ty(*st);
                if (sty.empty())
                    return fail(error, "array constant has an unsupported "
                                       "element type");
                e.array_value = true;
                e.array_count = t->count;
                e.ty = sty;
                e.uniform = true;
                std::function<bool(const Emitted&)> flatten =
                    [&](const Emitted& part) -> bool {
                    if (part.array_value) {
                        for (const Emitted& c2 : part.comps)
                            if (!flatten(c2)) return false;
                        return true;
                    }
                    if (part.is_vector() || part.is_matrix()) {
                        for (const Emitted& c2 : part.comps)
                            if (!flatten(c2)) return false;
                        return true;
                    }
                    if (part.ty != sty || part.is_vector() ||
                        part.is_matrix())
                        return fail(error, "array constant element type "
                                           "mismatch");
                    e.comps.push_back(part);
                    e.uniform = e.uniform && part.uniform;
                    return true;
                };
                for (uint32_t word : c.words) {
                    Emitted ce;
                    if (!operand(word, &ce, error)) return false;
                    if (!flatten(ce)) return false;
                }
                if (e.comps.size() != value_scalars(t))
                    return fail(error, "array constant flattened size "
                                       "mismatch");
                *out = e;
                return true;
            }
            return fail(error, "composite constant is not a vector, matrix "
                               "or array");
        }
        if (t->kind == Type::Matrix) {
            // OpConstantNull on a matrix.
            const Type* col = type_of(t->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "matrix constant has a bad column type");
            e.matrix = true;
            e.rows = col->count;
            e.ty = llvm_scalar(*type_of(col->elem));
            for (uint32_t k = 0; k < t->count * e.rows; ++k) {
                Emitted ce;
                ce.ty = e.ty;
                ce.text = zero_literal(e.ty);
                if (e.ty == "float") {
                    ce.gx = Emitted::kZeroGrad;
                    ce.gy = Emitted::kZeroGrad;
                }
                e.comps.push_back(ce);
            }
            *out = e;
            return true;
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
                std::memcpy(&e.float_value, &c.words[0], 4);
                e.float_constant = true;
                e.gx = Emitted::kZeroGrad;
                e.gy = Emitted::kZeroGrad;
            }
            *out = e;
            return true;
        }
        if (t->kind == Type::Int || t->kind == Type::Bool) {
            e.ty = promoted_ty(*t);
            e.integer_constant = true;
            int64_t v = static_cast<int32_t>(c.words[0]);
            if (t->kind == Type::Bool) v = c.words[0] & 1;
            if (t->kind == Type::Int && t->width < 32) {
                const uint32_t mask = (1u << t->width) - 1u;
                const uint32_t bits = c.words[0] & mask;
                if (t->is_signed && (bits & (1u << (t->width - 1))))
                    v = static_cast<int32_t>(bits | ~mask);
                else
                    v = bits;
            }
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
        if (p->pointer_value_ready) {
            if (p->space == Ptr::Space::Storage && !p->val_addr.empty()) {
                p->llvm = tmp_expr("call ptr @aurora.buffer_ptr(i64 " +
                                   p->val_addr + ")");
                if (opts_.robust_buffer_access && !p->val_base.empty() &&
                    !p->val_end.empty()) {
                    p->base_llvm = p->val_base;
                    if (p->range_llvm.empty())
                        p->range_llvm = tmp_expr(
                            "sub i64 " + p->val_end + ", " + p->val_base);
                    if (p->offset_expr.empty())
                        p->offset_expr = tmp_expr(
                            "sub i64 " + p->val_addr + ", " + p->val_base);
                }
                return;
            }
            if (p->space == Ptr::Space::Shared && !p->val_wg.empty()) {
                p->llvm = tmp_expr("call ptr @aurora.shared_ptr(i32 " +
                                   p->val_wg + ")");
                return;
            }
            if (p->space == Ptr::Space::Physical && !p->val_addr.empty()) {
                p->llvm = tmp_expr("inttoptr i64 " + p->val_addr + " to ptr");
                return;
            }
        }
        if (p->space == Ptr::Space::StageIn ||
            p->space == Ptr::Space::StageOut) {
            p->llvm = tmp_expr(
                std::string("call ptr @aurora.") +
                (p->space == Ptr::Space::StageIn ? "stage_in" : "stage_out") +
                "(i32 " + std::to_string(p->stage_base) + ")");
            return;
        }
        if (p->space == Ptr::Space::Storage) {
            auto it = buffer_slots_.find(p->var_id);
            if (it != buffer_slots_.end()) {
                const bool cacheable =
                    uses_logical_pointer_values_ && !p->descriptor_array &&
                    p->var_id != 0 && p->storage == StorageStorageBuffer;
                const auto key = std::make_pair(p->var_id, block_serial_);
                if (cacheable && desc_base_cache_.count(key)) {
                    p->llvm = desc_base_cache_.at(key);
                    p->base_llvm = p->llvm;
                    if (opts_.robust_buffer_access) {
                        p->range_llvm = desc_range_cache_.at(key);
                        if (p->offset_expr.empty()) p->offset_expr = "0";
                    }
                    return;
                }
                const char* fn = p->storage == StorageUniform
                                     ? "aurora.uniform_buffer"
                                     : "aurora.buffer";
                p->llvm = tmp_expr(std::string("call ptr @") + fn + "(i32 " +
                                   std::to_string(it->second) + ")");
                p->base_llvm = p->llvm;
                if (opts_.robust_buffer_access) {
                    p->range_llvm = tmp_expr(
                        "call i64 @aurora.buffer_range(i32 " +
                        std::to_string(it->second) + ")");
                    if (p->offset_expr.empty()) p->offset_expr = "0";
                }
                if (cacheable) {
                    desc_base_cache_[key] = p->llvm;
                    if (opts_.robust_buffer_access)
                        desc_range_cache_[key] = p->range_llvm;
                }
            }
        }
    }

    void flush_ptr(Ptr* p) {
        if (p->const_offset == 0 || p->llvm.empty()) return;
        if (opts_.robust_buffer_access && !p->base_llvm.empty()) {
            const std::string cur =
                p->offset_expr.empty() ? "0" : p->offset_expr;
            p->offset_expr = tmp_expr(
                "add i64 " + cur + ", " + std::to_string(p->const_offset));
        }
        const std::string t = new_tmp();
        os_ << "  " << t << " = getelementptr i8, ptr " << p->llvm << ", i64 "
            << p->const_offset << "\n";
        p->llvm = t;
        p->const_offset = 0;
    }

    bool append_dynamic_index(Ptr* p, uint32_t index_id,
                              uint32_t stride, std::string* error) {
        // Inline uniform block data lives in the constant bank and is read
        // through immediate-offset LDC (AISA LDC has no register-offset
        // form), so only compile-time constant indices are executable.
        if (p->space == Ptr::Space::InlineUniform)
            return fail(error,
                        "dynamic indexing into an inline uniform block is "
                        "not supported (AISA LDC requires constant offsets; "
                        "use constant member/element indices)");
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
        if (opts_.robust_buffer_access && !p->base_llvm.empty()) {
            const std::string wide =
                idx.ty == "i64"
                    ? idx.text
                    : tmp_expr("sext i32 " + idx.text + " to i64");
            const std::string term =
                stride == 1
                    ? wide
                    : tmp_expr("mul i64 " + wide + ", " +
                               std::to_string(stride));
            const std::string cur =
                p->offset_expr.empty() ? "0" : p->offset_expr;
            p->offset_expr =
                tmp_expr("add i64 " + cur + ", " + term);
        }
        flush_ptr(p);
        const std::string t = new_tmp();
        os_ << "  " << t << " = getelementptr i8, ptr " << p->llvm << ", "
            << idx.ty << " " << scaled << "\n";
        p->llvm = t;
        return true;
    }

    bool append_pointer_leaf_types(uint32_t type_id,
                                   std::vector<uint32_t>* types, int depth,
                                   std::string* error) const {
        if (depth > 16 || !types)
            return fail(error,
                        "pointer aggregate nesting is too deep or invalid");
        const Type* t = type_of(type_id);
        if (!t)
            return fail(error, "pointer aggregate has an unknown member type");
        if (t->kind == Type::Pointer) {
            if (!supported_pointer_value_storage(t->width))
                return fail(error,
                            "pointer aggregate member uses unsupported "
                            "storage class " +
                                std::to_string(t->width));
            types->push_back(type_id);
            return true;
        }
        if (t->kind == Type::Struct) {
            for (uint32_t m : t->members)
                if (!append_pointer_leaf_types(m, types, depth + 1, error))
                    return false;
            return true;
        }
        if (t->kind == Type::Array) {
            if (t->count == 0 || t->count > 256)
                return fail(error,
                            "pointer aggregate array length is unsupported");
            for (uint32_t i = 0; i < t->count; ++i)
                if (!append_pointer_leaf_types(t->elem, types, depth + 1,
                                               error))
                    return false;
            return true;
        }
        if (type_contains_pointer_value(type_id, depth))
            return fail(error,
                        "pointer aggregate contains an unsupported runtime "
                        "array or member shape");
        return true;
    }

    // Allocate one scalar alloca per canonical pointer component for every
    // pointer leaf of a Function/Private aggregate variable.  Loads of a
    // dynamically indexed leaf select among these scalar slots (so `opt`
    // promotes every alloca to SSA and no raw alloca reaches the AISA
    // backend); stores update the selected leaf with predicated selects.
    bool setup_pointer_aggregate_var(uint32_t aggregate_type_id,
                                     const std::string& base, Ptr* p,
                                     std::string* error) {
        std::vector<uint32_t> leaf_types;
        if (!append_pointer_leaf_types(aggregate_type_id, &leaf_types, 0,
                                       error))
            return false;
        if (leaf_types.empty())
            return fail(error,
                        "pointer aggregate has no pointer-valued members");
        if (leaf_types.size() > 256)
            return fail(error,
                        "pointer aggregate has " +
                            std::to_string(leaf_types.size()) +
                            " pointer leaves; the maximum is 256");
        auto storage = std::make_shared<PointerAggregateStorage>();
        for (size_t k = 0; k < leaf_types.size(); ++k) {
            const Type* lt = type_of(leaf_types[k]);
            if (!lt || lt->kind != Type::Pointer)
                return fail(error,
                            "pointer aggregate leaf has a non-pointer type");
            const uint32_t sc = lt->width;
            std::vector<std::string> slots;
            auto alloc_slot = [&](const char* suffix, const char* ty,
                                  uint32_t align) {
                const std::string name =
                    base + "_pa" + std::to_string(k) + "_" + suffix;
                os_ << "  " << name << " = alloca " << ty << ", align "
                    << align << "\n";
                os_ << "  store " << ty << " " << zero_literal(ty)
                    << ", ptr " << name << ", align " << align << "\n";
                slots.push_back(name);
            };
            if (sc == StorageStorageBuffer) {
                alloc_slot("addr", "i64", 8);
                if (opts_.robust_buffer_access) {
                    alloc_slot("base", "i64", 8);
                    alloc_slot("end", "i64", 8);
                }
            } else if (sc == StorageWorkgroup) {
                alloc_slot("wg", "i32", 4);
            } else if (sc == StoragePhysicalStorageBuffer) {
                alloc_slot("addr", "i64", 8);
            } else {
                return fail(error,
                            "pointer aggregate member uses unsupported "
                            "storage class " +
                                std::to_string(sc));
            }
            storage->leaves.push_back(std::move(slots));
            storage->storages.push_back(sc);
            storage->types.push_back(leaf_types[k]);
        }
        p->pointer_aggregate = true;
        p->pa_storage = storage;
        p->cur_type = aggregate_type_id;
        p->space = Ptr::Space::Function;
        return true;
    }

    bool push_dynamic_term(Ptr* p, uint32_t index_id, uint32_t stride,
                           uint32_t count, std::string* error) {
        if (count == 0 || stride == 0)
            return fail(error,
                        "dynamic push-constant indexing has an unknown "
                        "element count/stride");
        Emitted idx;
        if (!operand(index_id, &idx, error)) return false;
        if (idx.is_vector() || (idx.ty != "i32" && idx.ty != "i64"))
            return fail(error,
                        "dynamic push-constant index must be a 32/64-bit "
                        "integer");
        Ptr::PushDynTerm term;
        term.index =
            idx.ty == "i64"
                ? tmp_expr("trunc i64 " + idx.text + " to i32")
                : idx.text;
        term.stride = stride;
        term.count = count;
        p->push_dyn.push_back(term);
        return true;
    }

    // Allocate the scalar LLVM slots backing a Function/Private pointer
    // storage variable whose pointee is a bounded variable-pointer type.
    bool setup_pointer_var(const Type* pv, const std::string& base,
                           Ptr* p, std::string* error) {
        if (!pv || pv->kind != Type::Pointer)
            return fail(error, "pointer variable has a non-pointer type");
        const uint32_t sc = pv->width;
        p->pointer_var = true;
        p->ptr_storage_class = sc;
        p->ptr_pointee_type = pv->elem;
        auto alloc_slot = [&](const std::string& slot,
                              const std::string& ty, uint32_t align) {
            os_ << "  " << slot << " = alloca " << ty << ", align " << align
                << "\n";
            emit_line("store " + ty + " " + zero_literal(ty) + ", ptr " +
                      slot + ", align " + std::to_string(align));
        };
        if (sc == StorageStorageBuffer) {
            p->pv_addr_slot = base + "_addr";
            alloc_slot(p->pv_addr_slot, "i64", 8);
            if (opts_.robust_buffer_access) {
                p->pv_base_slot = base + "_base";
                p->pv_end_slot = base + "_end";
                alloc_slot(p->pv_base_slot, "i64", 8);
                alloc_slot(p->pv_end_slot, "i64", 8);
            }
            return true;
        }
        if (sc == StorageWorkgroup) {
            p->pv_wg_slot = base + "_wg";
            alloc_slot(p->pv_wg_slot, "i32", 4);
            return true;
        }
        if (sc == StoragePhysicalStorageBuffer) {
            p->pv_addr_slot = base + "_addr";
            alloc_slot(p->pv_addr_slot, "i64", 8);
            return true;
        }
        return fail(error,
                    "pointer variable storage class " +
                        std::to_string(sc) +
                        " is not supported (only StorageBuffer, Workgroup and "
                        "PhysicalStorageBuffer pointer values are supported)");
    }

    // Store canonical pointer-value components into the scalar slots backing
    // a Function/Private pointer variable.
    bool store_pointer_var_slots(const Ptr& p, const std::string& addr,
                                 const std::string& base,
                                 const std::string& end,
                                 const std::string& wg, std::string* error) {
        if (p.ptr_storage_class == StorageStorageBuffer) {
            if (p.pv_addr_slot.empty())
                return fail(error,
                            "StorageBuffer pointer variable has no address "
                            "slot");
            emit_line("store i64 " + addr + ", ptr " + p.pv_addr_slot +
                      ", align 8");
            if (opts_.robust_buffer_access) {
                if (p.pv_base_slot.empty() || p.pv_end_slot.empty())
                    return fail(error,
                                "StorageBuffer pointer variable is missing "
                                "its robust range slots");
                emit_line("store i64 " + base + ", ptr " + p.pv_base_slot +
                          ", align 8");
                emit_line("store i64 " + end + ", ptr " + p.pv_end_slot +
                          ", align 8");
            }
            return true;
        }
        if (p.ptr_storage_class == StorageWorkgroup) {
            if (p.pv_wg_slot.empty())
                return fail(error,
                            "Workgroup pointer variable has no offset slot");
            emit_line("store i32 " + wg + ", ptr " + p.pv_wg_slot +
                      ", align 4");
            return true;
        }
        if (p.ptr_storage_class == StoragePhysicalStorageBuffer) {
            if (p.pv_addr_slot.empty())
                return fail(error,
                            "PhysicalStorageBuffer pointer variable has no "
                            "address slot");
            emit_line("store i64 " + addr + ", ptr " + p.pv_addr_slot +
                      ", align 8");
            return true;
        }
        return fail(error, "pointer variable storage class " +
                               std::to_string(p.ptr_storage_class) +
                               " is not supported");
    }

    bool pointer_leaf_needs(const Ptr& p, size_t* need,
                            std::string* error) const {
        if (p.ptr_storage_class == StorageStorageBuffer)
            *need = opts_.robust_buffer_access ? 3u : 1u;
        else if (p.ptr_storage_class == StorageWorkgroup ||
                 p.ptr_storage_class == StoragePhysicalStorageBuffer)
            *need = 1u;
        else
            return fail(error, "pointer leaf uses unsupported storage class " +
                                   std::to_string(p.ptr_storage_class));
        if (!p.pa_storage)
            return fail(error, "pointer leaf has no aggregate slot storage");
        return true;
    }

    bool load_pointer_leaf_components(const Ptr& p, std::string* addr,
                                      std::string* base, std::string* end,
                                      std::string* wg, std::string* error) {
        addr->clear(); base->clear(); end->clear(); wg->clear();
        size_t need = 0;
        if (!pointer_leaf_needs(p, &need, error)) return false;
        const auto& st = *p.pa_storage;
        const bool wg_leaf = p.ptr_storage_class == StorageWorkgroup;
        const char* ty = wg_leaf ? "i32" : "i64";
        const uint32_t align = wg_leaf ? 4u : 8u;
        std::vector<std::string> comps(need);
        if (p.pa_index_expr.empty()) {
            if (p.pa_leaf_index >= st.leaves.size())
                return fail(error, "pointer leaf index is out of range");
            if (st.storages[p.pa_leaf_index] != p.ptr_storage_class)
                return fail(error,
                            "pointer leaf storage class does not match the "
                            "aggregate storage slot");
            if (st.leaves[p.pa_leaf_index].size() < need)
                return fail(error,
                            "pointer leaf is missing canonical component "
                            "slots");
            for (size_t ci = 0; ci < need; ++ci)
                comps[ci] = tmp_expr(
                    std::string("load ") + ty + ", ptr " +
                    st.leaves[p.pa_leaf_index][ci] + ", align " +
                    std::to_string(align));
        } else {
            for (size_t ci = 0; ci < need; ++ci) {
                std::string acc = "0";
                bool any = false;
                for (size_t k = 0; k < st.leaves.size(); ++k) {
                    if (st.storages[k] != p.ptr_storage_class) continue;
                    if (st.leaves[k].size() < need) continue;
                    any = true;
                    const std::string val = tmp_expr(
                        std::string("load ") + ty + ", ptr " +
                        st.leaves[k][ci] + ", align " +
                        std::to_string(align));
                    const std::string cond = tmp_expr(
                        "icmp eq i64 " + p.pa_index_expr + ", " +
                        std::to_string(k));
                    acc = tmp_expr(std::string("select i1 ") + cond + ", " +
                                   ty + " " + val + ", " + ty + " " + acc);
                }
                if (!any)
                    return fail(error,
                                "pointer aggregate has no leaf of the "
                                "required storage class");
                comps[ci] = acc;
            }
        }
        if (p.ptr_storage_class == StorageStorageBuffer) {
            *addr = comps[0];
            if (opts_.robust_buffer_access) {
                *base = comps[1];
                *end = comps[2];
            }
        } else if (p.ptr_storage_class == StorageWorkgroup) {
            *wg = comps[0];
        } else {
            *addr = comps[0];
        }
        return true;
    }

    bool store_pointer_leaf_components(const Ptr& p, const std::string& addr,
                                       const std::string& base,
                                       const std::string& end,
                                       const std::string& wg,
                                       std::string* error) {
        size_t need = 0;
        if (!pointer_leaf_needs(p, &need, error)) return false;
        const auto& st = *p.pa_storage;
        const bool wg_leaf = p.ptr_storage_class == StorageWorkgroup;
        const char* ty = wg_leaf ? "i32" : "i64";
        const uint32_t align = wg_leaf ? 4u : 8u;
        std::vector<std::string> vals;
        if (p.ptr_storage_class == StorageStorageBuffer) {
            vals.push_back(addr);
            if (opts_.robust_buffer_access) {
                vals.push_back(base);
                vals.push_back(end);
            }
        } else if (p.ptr_storage_class == StorageWorkgroup) {
            vals.push_back(wg);
        } else {
            vals.push_back(addr);
        }
        if (vals.size() != need)
            return fail(error, "pointer leaf store is missing components");
        auto store_one = [&](size_t k) -> bool {
            if (k >= st.leaves.size() ||
                st.storages[k] != p.ptr_storage_class ||
                st.leaves[k].size() < need)
                return fail(error,
                            "pointer leaf aggregate slot is malformed");
            for (size_t ci = 0; ci < need; ++ci)
                emit_line(std::string("store ") + ty + " " + vals[ci] +
                          ", ptr " + st.leaves[k][ci] + ", align " +
                          std::to_string(align));
            return true;
        };
        if (p.pa_index_expr.empty())
            return store_one(p.pa_leaf_index);
        for (size_t k = 0; k < st.leaves.size(); ++k) {
            if (st.storages[k] != p.ptr_storage_class) continue;
            if (st.leaves[k].size() < need) continue;
            const std::string cond = tmp_expr(
                "icmp eq i64 " + p.pa_index_expr + ", " + std::to_string(k));
            for (size_t ci = 0; ci < need; ++ci) {
                const std::string oldv = tmp_expr(
                    std::string("load ") + ty + ", ptr " +
                    st.leaves[k][ci] + ", align " +
                    std::to_string(align));
                const std::string nv = tmp_expr(
                    std::string("select i1 ") + cond + ", " + ty + " " +
                    vals[ci] + ", " + ty + " " + oldv);
                emit_line(std::string("store ") + ty + " " + nv +
                          ", ptr " + st.leaves[k][ci] + ", align " +
                          std::to_string(align));
            }
        }
        return true;
    }

    // Materialise the canonical scalar value representation of an SSA pointer
    // value.  StorageBuffer pointers carry a 64-bit address and (under robust
    // buffer access) the [base,end) descriptor window; Workgroup pointers carry
    // a 32-bit shared-memory offset; PhysicalStorageBuffer pointers carry the
    // 64-bit BDA address.
    bool materialize_pointer_address(Ptr* p, std::string* error) {
        if (p->space == Ptr::Space::Physical) {
            if (p->val_addr.empty()) {
                ensure_base(p);
                flush_ptr(p);
                if (p->llvm.empty())
                    return fail(error,
                                "PhysicalStorageBuffer pointer value has no "
                                "address");
                p->val_addr =
                    tmp_expr("ptrtoint ptr " + p->llvm + " to i64");
            }
            p->pointer_value_ready = true;
            return true;
        }
        if (p->space == Ptr::Space::Storage) {
            if (p->storage != StorageStorageBuffer)
                return fail(error,
                            "variable pointer value must reference a "
                            "StorageBuffer block (uniform blocks are not "
                            "supported as pointer values)");
            if (p->val_addr.empty()) {
                ensure_base(p);
                flush_ptr(p);
                if (p->llvm.empty())
                    return fail(error,
                                "StorageBuffer pointer value has no base "
                                "address");
                p->val_addr = tmp_expr("ptrtoint ptr " + p->llvm + " to i64");
            }
            p->pointer_value_ready = true;
            return true;
        }
        if (p->space == Ptr::Space::Shared) {
            if (p->val_wg.empty()) {
                ensure_base(p);
                if (p->llvm.empty())
                    return fail(error, "Workgroup pointer value has no base");
                flush_ptr(p);
                p->val_wg = tmp_expr(
                    "call i32 @aurora.shared_offset(ptr " + p->llvm + ")");
            } else if (p->const_offset != 0) {
                p->val_wg =
                    p->const_offset == 0
                        ? p->val_wg
                        : tmp_expr("add i32 " + p->val_wg + ", " +
                                   std::to_string(p->const_offset));
                p->const_offset = 0;
            }
            p->pointer_value_ready = true;
            return true;
        }
        return fail(error,
                    "pointer value uses an unsupported storage class (only "
                    "StorageBuffer, Workgroup and PhysicalStorageBuffer pointer "
                    "values are supported)");
    }

    bool materialize_pointer_value(uint32_t id, Ptr* p, std::string* error) {
        (void)id;
        if (!materialize_pointer_address(p, error)) return false;
        if (p->space == Ptr::Space::Storage &&
            opts_.robust_buffer_access && p->val_base.empty()) {
            if (p->origin_var != 0) {
                auto sit = buffer_slots_.find(p->origin_var);
                if (sit == buffer_slots_.end())
                    return fail(error,
                                "StorageBuffer pointer origin has no "
                                "descriptor slot");
                const std::string basep = tmp_expr(
                    "call ptr @aurora.buffer(i32 " +
                    std::to_string(sit->second) + ")");
                p->val_base =
                    tmp_expr("ptrtoint ptr " + basep + " to i64");
                const std::string range = tmp_expr(
                    "call i64 @aurora.buffer_range(i32 " +
                    std::to_string(sit->second) + ")");
                p->val_end = tmp_expr("add i64 " + p->val_base + ", " + range);
            } else {
                if (p->base_llvm.empty() || p->range_llvm.empty())
                    return fail(error,
                                "StorageBuffer pointer value has no robust "
                                "descriptor range metadata");
                p->val_base =
                    tmp_expr("ptrtoint ptr " + p->base_llvm + " to i64");
                p->val_end = tmp_expr("add i64 " + p->val_base + ", " +
                                      p->range_llvm);
            }
        }
        return true;
    }

    bool pointer_value_components(uint32_t id, uint32_t ptr_type_id,
                                  std::string* addr, std::string* base,
                                  std::string* end, std::string* wg,
                                  std::string* error) {
        addr->clear();
        base->clear();
        end->clear();
        wg->clear();
        const Type* pt = type_of(ptr_type_id);
        if (!pt || pt->kind != Type::Pointer)
            return fail(error, "pointer value has a non-pointer type");
        const uint32_t sc = pt->width;
        if (!supported_pointer_value_storage(sc))
            return fail(error,
                        "pointer value uses unsupported pointer storage class " +
                            std::to_string(sc));
        if (pointer_constant_null(id)) {
            if (sc == StorageWorkgroup) {
                *wg = "0";
            } else {
                *addr = "0";
                if (sc == StorageStorageBuffer &&
                    opts_.robust_buffer_access) {
                    *base = "0";
                    *end = "0";
                }
            }
            return true;
        }
        auto pit = ptrs_.find(id);
        if (pit == ptrs_.end()) {
            auto vit = values_.find(id);
            if (sc == StoragePhysicalStorageBuffer && vit != values_.end() &&
                vit->second.ty == "i64" && !vit->second.is_vector()) {
                *addr = vit->second.text;
                return true;
            }
            return fail(error,
                        "pointer value %" + std::to_string(id) +
                            " has no pointer definition");
        }
        Ptr p = pit->second;
        if (!materialize_pointer_value(id, &p, error)) return false;
        ptrs_[id] = p;
        if (sc == StorageStorageBuffer) {
            if (p.space != Ptr::Space::Storage ||
                p.storage != StorageStorageBuffer)
                return fail(error,
                            "StorageBuffer pointer value has a mismatched "
                            "memory storage class");
            *addr = p.val_addr;
            if (opts_.robust_buffer_access) {
                *base = p.val_base;
                *end = p.val_end;
                if (base->empty() || end->empty())
                    return fail(error,
                                "StorageBuffer pointer value is missing its "
                                "robust range window");
            }
            return true;
        }
        if (sc == StorageWorkgroup) {
            if (p.space != Ptr::Space::Shared)
                return fail(error,
                            "Workgroup pointer value has a mismatched storage "
                            "class");
            *wg = p.val_wg;
            if (wg->empty())
                return fail(error,
                            "Workgroup pointer value has no shared offset");
            return true;
        }
        if (sc == StoragePhysicalStorageBuffer) {
            if (p.space != Ptr::Space::Physical)
                return fail(error,
                            "PhysicalStorageBuffer pointer value has a "
                            "mismatched storage class");
            *addr = p.val_addr;
            if (addr->empty())
                return fail(error,
                            "PhysicalStorageBuffer pointer value has no "
                            "address");
            uses_bda_ = true;
            return true;
        }
        return fail(error, "unsupported pointer value storage class");
    }

    bool pointer_address_component(uint32_t id, uint32_t ptr_type_id,
                                   std::string* addr, std::string* error) {
        const Type* pt = type_of(ptr_type_id);
        if (!pt || pt->kind != Type::Pointer)
            return fail(error, "pointer value has a non-pointer type");
        if (pointer_constant_null(id)) {
            *addr = "0";
            return true;
        }
        auto pit = ptrs_.find(id);
        if (pit == ptrs_.end())
            return fail(error,
                        "pointer value %" + std::to_string(id) +
                            " has no pointer definition");
        Ptr p = pit->second;
        if (!materialize_pointer_address(&p, error)) return false;
        ptrs_[id] = p;
        if (pt->width == StoragePhysicalStorageBuffer) {
            if (p.space != Ptr::Space::Physical)
                return fail(error, "PhysicalStorageBuffer pointer value has a "
                                   "mismatched storage class");
            uses_bda_ = true;
        } else if (pt->width == StorageStorageBuffer) {
            if (p.space != Ptr::Space::Storage ||
                p.storage != StorageStorageBuffer)
                return fail(error, "StorageBuffer pointer value has a "
                                   "mismatched storage class");
        } else {
            return fail(error, "pointer address component is only supported "
                               "for StorageBuffer/PhysicalStorageBuffer");
        }
        *addr = p.val_addr;
        if (addr->empty())
            return fail(error, "pointer value has no address");
        return true;
    }

    bool pointer_from_components(uint32_t ptr_type_id, const std::string& addr,
                                 const std::string& base,
                                 const std::string& end,
                                 const std::string& wg, Ptr* out,
                                 std::string* error) {
        const Type* pt = type_of(ptr_type_id);
        if (!pt || pt->kind != Type::Pointer)
            return fail(error, "pointer result has a non-pointer type");
        const uint32_t sc = pt->width;
        Ptr p;
        p.cur_type = pt->elem;
        p.pointer_value_ready = true;
        p.variable_pointer =
            sc == StorageStorageBuffer || sc == StorageWorkgroup;
        if (sc == StorageStorageBuffer) {
            if (addr.empty())
                return fail(error,
                            "StorageBuffer pointer value has no address");
            p.space = Ptr::Space::Storage;
            p.storage = StorageStorageBuffer;
            p.val_addr = addr;
            if (opts_.robust_buffer_access) {
                if (base.empty() || end.empty())
                    return fail(error,
                                "StorageBuffer pointer value is missing its "
                                "robust range window");
                p.val_base = base;
                p.val_end = end;
            }
            *out = p;
            return true;
        }
        if (sc == StorageWorkgroup) {
            if (wg.empty())
                return fail(error,
                            "Workgroup pointer value has no shared offset");
            p.space = Ptr::Space::Shared;
            p.storage = StorageWorkgroup;
            p.val_wg = wg;
            *out = p;
            return true;
        }
        if (sc == StoragePhysicalStorageBuffer) {
            if (addr.empty())
                return fail(error,
                            "PhysicalStorageBuffer pointer value has no "
                            "address");
            p.space = Ptr::Space::Physical;
            p.storage = StoragePhysicalStorageBuffer;
            p.val_addr = addr;
            uses_bda_ = true;
            *out = p;
            return true;
        }
        return fail(error,
                    "pointer value storage class " + std::to_string(sc) +
                        " is not supported");
    }

    std::string pointer_component_name(uint32_t id, const char* suffix) {
        return "%pv" + std::to_string(id) + "_" + suffix;
    }

    std::string pointer_component_type(uint32_t ptr_type_id,
                                       const char* suffix) {
        const Type* pt = type_of(ptr_type_id);
        if (pt && pt->kind == Type::Pointer &&
            pt->width == StorageWorkgroup && std::string(suffix) == "wg")
            return "i32";
        return "i64";
    }

    bool pointer_operand_i64(uint32_t id, std::string* out,
                             Ptr* space_out, std::string* error) {
        if (pointer_constant_null(id)) {
            auto cit = constants_.find(id);
            const Type* ct = cit == constants_.end()
                                 ? nullptr
                                 : type_of(cit->second.type);
            if (!ct || ct->kind != Type::Pointer)
                return fail(error, "null pointer constant has a bad type");
            if (ct->width == StorageStorageBuffer) {
                if (!require_pointer_storage(StorageStorageBuffer,
                                             "StorageBuffer pointer operand",
                                             error))
                    return false;
            } else if (ct->width == StorageWorkgroup) {
                if (!require_pointer_storage(StorageWorkgroup,
                                             "Workgroup pointer operand",
                                             error))
                    return false;
            } else if (ct->width != StoragePhysicalStorageBuffer) {
                return fail(error,
                            "null pointer operand has unsupported storage "
                            "class " + std::to_string(ct->width));
            }
            if (space_out) {
                Ptr p;
                p.cur_type = ct->elem;
                p.storage = ct->width;
                if (ct->width == StorageWorkgroup) p.space = Ptr::Space::Shared;
                else if (ct->width == StorageStorageBuffer)
                    p.space = Ptr::Space::Storage;
                else p.space = Ptr::Space::Physical;
                *space_out = p;
            }
            *out = "0";
            return true;
        }
        auto pit = ptrs_.find(id);
        if (pit == ptrs_.end())
            return fail(error, "pointer operand %" + std::to_string(id) +
                                   " has no pointer definition");
        Ptr p = pit->second;
        if (!materialize_pointer_value(id, &p, error)) return false;
        ptrs_[id] = p;
        if (p.space == Ptr::Space::Shared) {
            if (p.storage != StorageWorkgroup) {
                // Ptr::Space::Shared is used only for Workgroup memory.
            }
            if (!require_pointer_storage(StorageWorkgroup,
                                         "Workgroup pointer comparison",
                                         error))
                return false;
            if (p.val_wg.empty())
                return fail(error,
                            "Workgroup pointer operand has no shared offset");
            *out = tmp_expr("zext i32 " + p.val_wg + " to i64");
        } else if (p.space == Ptr::Space::Storage) {
            if (p.storage != StorageStorageBuffer)
                return fail(error,
                            "logical pointer operand must reference a "
                            "StorageBuffer block");
            if (!require_pointer_storage(StorageStorageBuffer,
                                         "StorageBuffer pointer comparison",
                                         error))
                return false;
            if (p.val_addr.empty())
                return fail(error, "StorageBuffer pointer operand has no "
                                   "address");
            *out = p.val_addr;
        } else if (p.space == Ptr::Space::Physical) {
            if (p.val_addr.empty())
                return fail(error, "PhysicalStorageBuffer pointer operand has "
                                   "no address");
            *out = p.val_addr;
        } else {
            return fail(error, "pointer operand %" + std::to_string(id) +
                                   " has an unsupported storage class");
        }
        if (space_out) *space_out = p;
        return true;
    }

    bool array_length(const Insn& ins, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed OpArrayLength");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t ptr_id = ins.args[2];
        const uint32_t member = ins.args[3];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Int || rt->is_signed ||
            (rt->width != 32 && rt->width != 64))
            return fail(error,
                        "OpArrayLength result must be a 32- or 64-bit "
                        "unsigned integer");
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end())
            return fail(error, "OpArrayLength structure is not a pointer");
        Ptr p = pit->second;
        if (p.variable_pointer)
            return fail(error,
                        "OpArrayLength must not take a variable pointer");
        if (p.space != Ptr::Space::Storage ||
            p.storage != StorageStorageBuffer)
            return fail(error,
                        "OpArrayLength requires a StorageBuffer block pointer");
        if (p.descriptor_array)
            return fail(error,
                        "OpArrayLength on a descriptor-array storage buffer is "
                        "not supported");
        if (!p.dyn.empty())
            return fail(error,
                        "OpArrayLength on a dynamically indexed block pointer "
                        "is not supported");
        const Type* st = type_of(p.cur_type);
        if (!st || st->kind != Type::Struct)
            return fail(error,
                        "OpArrayLength structure pointer does not point to a "
                        "struct");
        if (member >= st->members.size())
            return fail(error, "OpArrayLength member index out of range");
        const uint32_t member_type = st->members[member];
        const Type* mt = type_of(member_type);
        if (!mt || mt->kind != Type::RuntimeArray)
            return fail(error,
                        "OpArrayLength member is not a runtime array");
        const uint32_t stride = array_stride(member_type);
        if (stride == 0)
            return fail(error, "OpArrayLength runtime array has unknown "
                               "ArrayStride");
        uint32_t member_off = 0;
        auto dit = decorations_.find(p.cur_type);
        if (dit != decorations_.end() &&
            dit->second.member_offsets.count(member)) {
            member_off = dit->second.member_offsets.at(member);
        } else {
            for (uint32_t m = 0; m < member && m < st->members.size(); ++m) {
                const uint32_t sz = size_bytes(st->members[m]);
                const uint32_t align = sz >= 16 || sz == 0 ? 16 : sz;
                member_off += sz;
                member_off = (member_off + align - 1) & ~(align - 1);
            }
        }
        if (p.const_offset < 0 ||
            p.const_offset > static_cast<int64_t>(0x7FFFFFFF))
            return fail(error, "OpArrayLength base offset out of range");
        const int64_t base_off =
            p.const_offset + static_cast<int64_t>(member_off);
        auto sit = buffer_slots_.find(p.var_id);
        if (sit == buffer_slots_.end())
            return fail(error,
                        "OpArrayLength variable has no descriptor slot");
        const std::string range = tmp_expr(
            "call i64 @aurora.buffer_range(i32 " +
            std::to_string(sit->second) + ")");
        const std::string fits = tmp_expr(
            "icmp uge i64 " + range + ", " + std::to_string(base_off));
        const std::string avail = tmp_expr(
            "sub i64 " + range + ", " + std::to_string(base_off));
        const std::string clamped = tmp_expr(
            "select i1 " + fits + ", i64 " + avail + ", i64 0");
        const std::string len64 =
            stride == 1 ? clamped
                        : tmp_expr("udiv i64 " + clamped + ", " +
                                   std::to_string(stride));
        Emitted e;
        e.ty = rt->width == 64 ? "i64" : "i32";
        e.uniform = false;
        e.text = rt->width == 64
                     ? len64
                     : tmp_expr("trunc i64 " + len64 + " to i32");
        values_[result_id] = e;
        return true;
    }

    // Access-chain indexing into a Function/Private variable of aggregate
    // type containing pointer values.  Constant indexes resolve to one leaf
    // slot; dynamic array indexes produce a leaf index SSA consumed by the
    // pointer-leaf load/store select chains.
    bool pointer_aggregate_access_chain(const Insn& ins, const Ptr& root,
                                        std::string* error) {
        const uint32_t ptr_id = ins.args[1];
        if (ins.args.size() < 4)
            return fail(error,
                        "OpAccessChain on a pointer-aggregate variable "
                        "requires an aggregate index");
        uint32_t cur_type_id = root.cur_type;
        uint64_t const_leaf = 0;
        std::string dyn_expr;
        for (size_t k = 3; k < ins.args.size(); ++k) {
            const Type* cur = type_of(cur_type_id);
            if (!cur)
                return fail(error,
                            "pointer aggregate access chain has an unknown "
                            "type");
            if (cur->kind == Type::Struct) {
                uint32_t member = 0;
                if (!constant_u32(ins.args[k], &member) ||
                    member >= cur->members.size())
                    return fail(error,
                                "pointer aggregate struct index must be a "
                                "constant in range");
                for (uint32_t m = 0; m < member; ++m) {
                    const uint32_t n = pointer_leaf_count(cur->members[m]);
                    if (n == 0 &&
                        type_contains_pointer_value(cur->members[m]))
                        return fail(error,
                                    "pointer aggregate contains an "
                                    "unsupported member shape");
                    const_leaf += n;
                }
                cur_type_id = cur->members[member];
                continue;
            }
            if (cur->kind == Type::Array) {
                const uint32_t elems = pointer_leaf_count(cur->elem);
                if (elems == 0)
                    return fail(error,
                                "pointer aggregate access chain descends "
                                "into an array element with no pointer "
                                "leaves");
                Emitted idx;
                if (!operand(ins.args[k], &idx, error)) return false;
                if (idx.is_vector() ||
                    (idx.ty != "i32" && idx.ty != "i64"))
                    return fail(error,
                                "pointer aggregate array index must be a "
                                "32/64-bit integer");
                if (idx.integer_constant) {
                    if (idx.integer < 0 ||
                        static_cast<uint64_t>(idx.integer) >= cur->count)
                        return fail(error,
                                    "pointer aggregate array index out of "
                                    "range");
                    const_leaf += static_cast<uint64_t>(idx.integer) * elems;
                } else {
                    const std::string idx64 =
                        idx.ty == "i64"
                            ? idx.text
                            : tmp_expr("sext i32 " + idx.text + " to i64");
                    const std::string term =
                        elems == 1
                            ? idx64
                            : tmp_expr("mul i64 " + idx64 + ", " +
                                       std::to_string(elems));
                    dyn_expr = dyn_expr.empty()
                                   ? term
                                   : tmp_expr("add i64 " + dyn_expr + ", " +
                                              term);
                }
                cur_type_id = cur->elem;
                continue;
            }
            if (cur->kind == Type::RuntimeArray)
                return fail(error,
                            "pointer aggregate runtime-array indexing is not "
                            "supported");
            return fail(error,
                        "pointer aggregate access chain descends into a "
                        "non-pointer member type");
        }
        const Type* leaf = type_of(cur_type_id);
        const uint32_t result_type = ins.args[0];
        const Type* rt = type_of(result_type);
        if (!leaf || leaf->kind != Type::Pointer || !rt ||
            rt->kind != Type::Pointer)
            return fail(error,
                        "pointer aggregate access chain does not address a "
                        "pointer-valued leaf");
        if (rt->width != root.storage)
            return fail(error,
                        "pointer aggregate OpAccessChain result storage "
                        "class does not match the variable storage class");
        // The result of OpAccessChain is a pointer (in the variable's
        // Function/Private storage class) to the stored pointer type.
        if (type_of(rt->elem) != leaf)
            return fail(error,
                        "pointer aggregate OpAccessChain result pointee "
                        "type does not match the aggregate leaf");
        if (!validate_pointer_value_type(cur_type_id,
                                         "OpAccessChain pointer leaf", error))
            return false;
        Ptr np;
        np.cur_type = cur_type_id;
        np.ptr_storage_class = leaf->width;
        np.ptr_pointee_type = leaf->elem;
        np.space = Ptr::Space::Function;
        np.pointer_leaf = true;
        np.pa_storage = root.pa_storage;
        if (dyn_expr.empty()) {
            if (const_leaf >= root.pa_storage->leaves.size())
                return fail(error,
                            "pointer aggregate constant leaf index is out of "
                            "range");
            np.pa_leaf_index = static_cast<uint32_t>(const_leaf);
        } else {
            np.pa_index_expr =
                const_leaf == 0
                    ? dyn_expr
                    : tmp_expr("add i64 " + dyn_expr + ", " +
                               std::to_string(const_leaf));
        }
        ptrs_[ptr_id] = np;
        return true;
    }

    bool access_chain(const Insn& ins, std::string* error,
                      bool ptr_chain = false) {
        if (ins.args.size() < (ptr_chain ? 4u : 3u))
            return fail(error, ptr_chain ? "malformed OpPtrAccessChain"
                                         : "malformed OpAccessChain");
        const uint32_t ptr_id = ins.args[1];
        const uint32_t base = ins.args[2];
        auto pit = ptrs_.find(base);
        if (pit == ptrs_.end())
            return fail(error, "access chain base is not a pointer");
        Ptr p = pit->second;
        if (p.pointer_aggregate) {
            if (ptr_chain)
                return fail(error,
                            "OpPtrAccessChain on a pointer-aggregate "
                            "variable is not supported");
            return pointer_aggregate_access_chain(ins, p, error);
        }
        if (p.pointer_leaf) {
            if (ins.args.size() == 3) {
                ptrs_[ptr_id] = p;
                return true;
            }
            return fail(error,
                        "OpAccessChain cannot address a pointer-valued leaf "
                        "directly; load the pointer value first");
        }
        if (p.pointer_var) {
            if (ins.args.size() == 3) {
                ptrs_[ptr_id] = p;
                return true;
            }
            return fail(error,
                        "OpAccessChain cannot address a pointer-valued "
                        "variable directly; load the pointer value first");
        }
        if (ptr_chain) {
            if (p.space == Ptr::Space::Storage &&
                p.storage == StorageStorageBuffer) {
                if (!require_pointer_storage(StorageStorageBuffer,
                                             "OpPtrAccessChain", error))
                    return false;
                p.variable_pointer = true;
            } else if (p.space == Ptr::Space::Shared) {
                if (!require_pointer_storage(StorageWorkgroup,
                                             "OpPtrAccessChain", error))
                    return false;
                p.variable_pointer = true;
            }
        }
        p.dyn.clear();
        // Materialise the base before clearing the derived canonical
        // components; logical pointer values reconstruct their LLVM pointer
        // lazily from the canonical address/shared offset.
        ensure_base(&p);
        p.val_addr.clear();
        p.val_wg.clear();
        size_t first_index = 3;
        if (ptr_chain) {
            // OpPtrAccessChain adds Element * sizeof(Pointee) before the
            // normal access-chain indexes (generic BDA pointer arithmetic).
            const Type* cur0 = type_of(p.cur_type);
            if (!cur0)
                return fail(error, "PtrAccessChain base has unknown type");
            const uint32_t stride = size_bytes(p.cur_type);
            if (stride == 0)
                return fail(error,
                            "PtrAccessChain element has unknown size");
            uint32_t elem = 0;
            if (constant_u32(ins.args[3], &elem)) {
                p.const_offset += static_cast<int64_t>(elem) * stride;
            } else {
                if ((stride % 16) != 0) p.aligned16 = false;
                if (!append_dynamic_index(&p, ins.args[3], stride, error))
                    return false;
            }
            first_index = 4;
        }
        for (size_t k = first_index; k < ins.args.size(); ++k) {
            const uint32_t idx_id = ins.args[k];
            const Type* cur = type_of(p.cur_type);
            if (!cur) return fail(error, "access chain has unknown type");
            if (p.descriptor_array &&
                (cur->kind == Type::Array ||
                 cur->kind == Type::RuntimeArray)) {
                Emitted idx;
                if (!operand(idx_id, &idx, error)) return false;
                if (idx.is_vector() || (idx.ty != "i32" && idx.ty != "i64"))
                    return fail(error,
                                "descriptor array index must be a 32/64-bit "
                                "integer");
                if (p.space == Ptr::Space::SampledImage) {
                    auto tit = texture_slots_.find(p.var_id);
                    if (tit == texture_slots_.end())
                        return fail(error,
                                    "sampled-image descriptor array has no "
                                    "constant-bank slot");
                    const uint32_t base_off = tit->second;
                    const uint32_t null_off =
                        base_off + p.descriptor_count *
                                       aurora::abi::TEXTURE_DESCRIPTOR_BYTES;
                    std::string idx32 = idx.text;
                    std::string ok;
                    if (idx.ty == "i64") {
                        ok = tmp_expr("icmp ult i64 " + idx.text + ", " +
                                      std::to_string(p.descriptor_count));
                        idx32 = tmp_expr("trunc i64 " + idx.text + " to i32");
                    } else {
                        ok = tmp_expr("icmp ult i32 " + idx.text + ", " +
                                      std::to_string(p.descriptor_count));
                    }
                    const std::string scaled = tmp_expr(
                        "mul i32 " + idx32 + ", " +
                        std::to_string(aurora::abi::TEXTURE_DESCRIPTOR_BYTES));
                    const std::string off = tmp_expr(
                        "add i32 " + scaled + ", " +
                        std::to_string(base_off));
                    p.tex_desc = tmp_expr(
                        "select i1 " + ok + ", i32 " + off + ", i32 " +
                        std::to_string(null_off));
                    p.descriptor_array = false;
                    p.cur_type = cur->elem;
                    continue;
                }
                if (p.space == Ptr::Space::StorageImage ||
                    p.space == Ptr::Space::TexelBuffer) {
                    std::string idx32 = idx.text;
                    if (idx.ty == "i64")
                        idx32 = tmp_expr("trunc i64 " + idx.text +
                                         " to i32");
                    p.storage_array = true;
                    p.storage_array_count = p.descriptor_count;
                    p.storage_array_index = idx32;
                    p.descriptor_array = false;
                    p.cur_type = cur->elem;
                    continue;
                }
                // Storage-buffer descriptor array: the first index selects a
                // constant-bank slot, not buffer memory.  AISA LDC has an
                // immediate offset, so lower the selection to the
                // @aurora.buffer_array intrinsic (LDC + SETP + predicated
                // MOV over the bounded array).
                auto sit = buffer_slots_.find(p.var_id);
                if (sit == buffer_slots_.end())
                    return fail(error,
                                "descriptor array has no constant-bank slot");
                const char* array_fn = p.storage == StorageUniform
                                           ? "aurora.uniform_buffer_array"
                                           : "aurora.buffer_array";
                p.llvm = tmp_expr(
                    std::string("call ptr @") + array_fn + "(i32 " +
                    std::to_string(sit->second) + ", " + idx.ty + " " +
                    idx.text + ", i32 " +
                    std::to_string(p.descriptor_count) + ")");
                if (opts_.robust_buffer_access) {
                    p.base_llvm = p.llvm;
                    p.range_llvm = tmp_expr(
                        "call i64 @aurora.buffer_array_range(i32 " +
                        std::to_string(sit->second) + ", " + idx.ty + " " +
                        idx.text + ", i32 " +
                        std::to_string(p.descriptor_count) + ")");
                    p.offset_expr = "0";
                }
                p.descriptor_array = false;
                p.cur_type = cur->elem;
                continue;
            }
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
                p.matrix_stride = 0;
                p.matrix_row_major = false;
                p.pending_matrix_layout = false;
                const uint32_t matrix_id =
                    matrix_leaf_type(p.cur_type);
                if (matrix_id != 0) {
                    const bool configured =
                        dit != decorations_.end() &&
                        (dit->second.member_matrix_strides.count(member) ||
                         dit->second.member_row_major.count(member));
                    if (configured) {
                        if (dit->second.member_matrix_strides.count(member))
                            p.matrix_stride =
                                dit->second.member_matrix_strides.at(member);
                        else
                            p.matrix_stride = matrix_stride(matrix_id);
                        p.matrix_row_major =
                            dit->second.member_row_major.count(member) != 0;
                        p.pending_matrix_layout = true;
                    } else {
                        p.matrix_stride = matrix_stride(matrix_id);
                    }
                }
                continue;
            }
            if (cur->kind == Type::Array || cur->kind == Type::RuntimeArray) {
                if ((p.space == Ptr::Space::InputBuiltin ||
                     p.space == Ptr::Space::StageOut) &&
                    p.builtin == BuiltInSampleMask) {
                    uint32_t idx = 0;
                    if (!constant_u32(idx_id, &idx) || idx != 0)
                        return fail(error,
                                    "gl_SampleMask/gl_SampleMaskIn supports "
                                    "only element 0");
                    p.cur_type = cur->elem;
                    continue;
                }
                if (!p.scalars.empty()) {
                    const Type* et = type_of(cur->elem);
                    const uint32_t elem_scalars = value_scalars(et);
                    if (elem_scalars == 0)
                        return fail(error,
                                    "array element has unknown scalar size");
                    uint32_t idx = 0;
                    if (constant_u32(idx_id, &idx)) {
                        if (cur->count != 0 && idx >= cur->count)
                            return fail(error, "array index out of range");
                        p.scalar_element += idx * elem_scalars;
                    } else {
                        if (!p.dyn_index.empty())
                            return fail(error,
                                        "nested dynamic private array "
                                        "indexing is not supported");
                        Emitted ie;
                        if (!operand(idx_id, &ie, error)) return false;
                        if (ie.ty == "i64") {
                            ie.text = tmp_expr("trunc i64 " + ie.text +
                                               " to i32");
                            ie.ty = "i32";
                        }
                        if (ie.ty != "i32")
                            return fail(error,
                                        "private array index must be 32-bit");
                        if (cur->count == 0)
                            return fail(error,
                                        "private runtime array cannot be "
                                        "indexed");
                        p.dyn_index = ie.text;
                        p.dyn_count = cur->count;
                        p.dyn_stride = elem_scalars;
                    }
                    p.cur_type = cur->elem;
                    continue;
                }
                const uint32_t stride = array_stride(p.cur_type);
                if (stride == 0)
                    return fail(error, "array element has unknown stride");
                uint32_t idx = 0;
                if (constant_u32(idx_id, &idx))
                    p.const_offset += static_cast<int64_t>(idx) * stride;
                else if (p.space == Ptr::Space::Push) {
                    if (!push_dynamic_term(&p, idx_id, stride, cur->count,
                                           error))
                        return false;
                } else {
                    if ((stride % 16) != 0) p.aligned16 = false;
                    if (!append_dynamic_index(&p, idx_id, stride, error))
                        return false;
                }
                p.cur_type = cur->elem;
                const Type* et = type_of(p.cur_type);
                if (et && et->kind == Type::Matrix) {
                    if (!p.pending_matrix_layout) {
                        p.matrix_stride = matrix_stride(p.cur_type);
                        p.matrix_row_major = false;
                    }
                } else if (!et ||
                           (et->kind != Type::Array &&
                            et->kind != Type::RuntimeArray)) {
                    p.matrix_stride = 0;
                    p.matrix_row_major = false;
                    p.pending_matrix_layout = false;
                }
                continue;
            }
            if (cur->kind == Type::Matrix) {
                const uint32_t rows = matrix_rows(p.cur_type);
                const bool row_major = p.matrix_row_major;
                const uint32_t stride = p.matrix_stride
                                            ? p.matrix_stride
                                            : matrix_stride(p.cur_type);
                if (stride == 0)
                    return fail(error, "matrix column stride is unknown");
                const Type* colvec = type_of(cur->elem);
                const uint32_t elem_size =
                    colvec ? size_bytes(colvec->elem) : 0;
                if (elem_size == 0)
                    return fail(error,
                                "matrix column element has unknown size");
                // A RowMajor matrix stores contiguous rows, so selecting a
                // column advances by one scalar while the vector components
                // remain MatrixStride apart.
                const uint32_t column_stride =
                    row_major ? elem_size : stride;
                uint32_t idx = 0;
                if (!constant_u32(idx_id, &idx)) {
                    if (!p.scalars.empty())
                        return fail(error,
                                    "dynamic matrix column indexing of a "
                                    "function variable is not supported");
                    if (p.space == Ptr::Space::Push) {
                        if (!push_dynamic_term(&p, idx_id, column_stride,
                                               cur->count, error))
                            return false;
                    } else if (!append_dynamic_index(&p, idx_id, column_stride,
                                                     error)) {
                        return false;
                    }
                } else {
                    if (idx >= cur->count)
                        return fail(error, "matrix column out of range");
                    if (!p.scalars.empty())
                        p.scalar_element += idx * rows;
                    else
                        p.const_offset +=
                            static_cast<int64_t>(idx) * column_stride;
                }
                p.cur_type = cur->elem;
                p.matrix_stride = stride;
                p.matrix_row_major = row_major;
                p.pending_matrix_layout = false;
                continue;
            }
            if (cur->kind == Type::Vector) {
                uint32_t idx = 0;
                if (!constant_u32(idx_id, &idx)) {
                    if (!p.scalars.empty()) {
                        if (p.dynamic_scalar)
                            return fail(error,
                                        "nested dynamic vector component "
                                        "indexing is not supported");
                        if (p.space != Ptr::Space::Function)
                            return fail(error,
                                        "dynamic vector component indexing "
                                        "of an aggregate is only supported "
                                        "for Function storage");
                        Emitted ie;
                        if (!operand(idx_id, &ie, error)) return false;
                        if (ie.is_vector() ||
                            (ie.ty != "i32" && ie.ty != "i64"))
                            return fail(error,
                                        "vector component index must be a "
                                        "32/64-bit integer");
                        p.dynamic_scalar = true;
                        p.dynamic_index =
                            ie.ty == "i64"
                                ? tmp_expr("trunc i64 " + ie.text +
                                           " to i32")
                                : ie.text;
                        p.dynamic_count = cur->count;
                        p.dynamic_base = p.scalar_element;
                        p.cur_type = cur->elem;
                        continue;
                    }
                    if (p.space == Ptr::Space::InputBuiltin ||
                        p.space == Ptr::Space::Coop ||
                        p.space == Ptr::Space::SampledImage ||
                        p.space == Ptr::Space::StorageImage)
                        return fail(error,
                                    "dynamic vector component indexing is "
                                    "not supported for this storage class");
                    const uint32_t comp_stride =
                        (p.matrix_row_major && p.matrix_stride != 0)
                            ? p.matrix_stride
                            : size_bytes(cur->elem);
                    if (comp_stride == 0)
                        return fail(error,
                                    "vector component type has unknown size");
                    if (p.space == Ptr::Space::Push) {
                        if (!push_dynamic_term(&p, idx_id, comp_stride,
                                               cur->count, error))
                            return false;
                    } else {
                        if ((comp_stride % 16) != 0) p.aligned16 = false;
                        if (!append_dynamic_index(&p, idx_id, comp_stride,
                                                  error))
                            return false;
                    }
                    p.cur_type = cur->elem;
                    p.matrix_row_major = false;
                    p.pending_matrix_layout = false;
                    continue;
                }
                if (p.dynamic_scalar)
                    return fail(error,
                                "constant vector component indexing after a "
                                "dynamic component is not supported");                if (idx >= cur->count)
                    return fail(error, "vector component out of range");
                if (p.space == Ptr::Space::InputBuiltin)
                    p.component = idx;
                else if (!p.scalars.empty())
                    p.scalar_element += idx;
                else {
                    const uint32_t comp_stride =
                        (p.matrix_row_major && p.matrix_stride != 0)
                            ? p.matrix_stride
                            : size_bytes(cur->elem);
                    p.const_offset +=
                        static_cast<int64_t>(idx) * comp_stride;
                }
                p.cur_type = cur->elem;
                p.matrix_row_major = false;
                p.pending_matrix_layout = false;
                continue;
            }
            return fail(error, "access chain descends into unsupported type");
        }
        if (p.space == Ptr::Space::Physical &&
            pointer_phi_operands_.count(ptr_id)) {
            flush_ptr(&p);
            Emitted e;
            e.ty = "i64";
            e.uniform = false;
            e.text = tmp_expr("ptrtoint ptr " + p.llvm + " to i64");
            values_[ptr_id] = e;
            uses_bda_ = true;
            p.val_addr = e.text;
            p.pointer_value_ready = true;
        } else if (pointer_phi_operands_.count(ptr_id) &&
                   (p.space == Ptr::Space::Storage ||
                    p.space == Ptr::Space::Shared)) {
            if (!materialize_pointer_value(ptr_id, &p, error)) return false;
        }
        if (uses_logical_pointer_values_) {
            auto oit = ptr_origin_.find(ptr_id);
            p.origin_var = oit == ptr_origin_.end() ? 0u : oit->second;
        }
        if (p.variable_pointer) {
            if (!validate_pointer_value_type(
                    ins.args[0],
                    ptr_chain ? "OpPtrAccessChain pointer"
                              : "OpAccessChain pointer",
                    error))
                return false;
            const Type* rt = type_of(ins.args[0]);
            if (rt) p.storage = rt->width;
        }
        ptrs_[ptr_id] = p;
        return true;
    }

    // Generic PhysicalStorageBuffer pointer arithmetic and pointer-graph
    // operations (S6.3).  OpPtrAccessChain adds Element * sizeof(T) to the
    // 64-bit address before applying any remaining access-chain indices.
    bool ptr_access_chain(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpPtrAccessChain");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t base_id = ins.args[2];
        auto pit = ptrs_.find(base_id);
        if (pit == ptrs_.end())
            return fail(error, "OpPtrAccessChain base is not a pointer");
        Ptr p = pit->second;
        if (p.space != Ptr::Space::Physical)
            return fail(error,
                        "OpPtrAccessChain is supported only for "
                        "PhysicalStorageBuffer pointers");
        ensure_base(&p);
        flush_ptr(&p);
        if (p.llvm.empty())
            return fail(error, "OpPtrAccessChain base has no address");
        const uint32_t stride = size_bytes(p.cur_type);
        if (stride == 0)
            return fail(error, "OpPtrAccessChain base element has unknown size");
        Emitted idx;
        if (!operand(ins.args[3], &idx, error)) return false;
        if (idx.is_vector() || (idx.ty != "i32" && idx.ty != "i64"))
            return fail(error,
                        "OpPtrAccessChain element must be a scalar 32/64-bit "
                        "integer");
        if (idx.integer_constant) {
            p.const_offset += idx.integer * static_cast<int64_t>(stride);
        } else {
            const std::string idx64 =
                idx.ty == "i64" ? idx.text
                                : tmp_expr("sext i32 " + idx.text + " to i64");
            const std::string off =
                stride == 1 ? idx64
                            : tmp_expr("mul i64 " + idx64 + ", " +
                                       std::to_string(stride));
            p.llvm = tmp_expr("getelementptr i8, ptr " + p.llvm + ", i64 " +
                              off);
            p.const_offset = 0;
            p.aligned16 = p.aligned16 && (stride % 16 == 0);
        }
        Ptr out = p;
        if (ins.args.size() > 4) {
            uint32_t synth = 0x70000000u;
            while (ptrs_.count(synth)) ++synth;
            ptrs_[synth] = p;
            Insn tmp;
            tmp.op = OpAccessChain;
            tmp.args.push_back(result_type);
            tmp.args.push_back(result_id);
            tmp.args.push_back(synth);
            for (size_t k = 4; k < ins.args.size(); ++k)
                tmp.args.push_back(ins.args[k]);
            const bool ok = access_chain(tmp, error);
            ptrs_.erase(synth);
            if (!ok) return false;
            out = ptrs_[result_id];
        } else {
            if (pointer_phi_operands_.count(result_id)) {
                flush_ptr(&out);
                Emitted e;
                e.ty = "i64";
                e.uniform = false;
                e.text = tmp_expr("ptrtoint ptr " + out.llvm + " to i64");
                values_[result_id] = e;
                uses_bda_ = true;
            }
            ptrs_[result_id] = out;
        }
        uses_bda_ = true;
        return true;
    }

    bool pointer_address_text(uint32_t id, std::string* addr, Ptr* out,
                              std::string* error) {
        auto pit = ptrs_.find(id);
        if (pit == ptrs_.end())
            return fail(error, "operand is not a pointer");
        Ptr p = pit->second;
        if (p.space != Ptr::Space::Physical)
            return fail(error,
                        "pointer comparison/difference is supported only for "
                        "PhysicalStorageBuffer pointers");
        ensure_base(&p);
        flush_ptr(&p);
        if (p.llvm.empty())
            return fail(error, "pointer operand has no address");
        *addr = tmp_expr("ptrtoint ptr " + p.llvm + " to i64");
        if (out) *out = p;
        uses_bda_ = true;
        return true;
    }

    bool ptr_compare(const Insn& ins, bool equal, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed OpPtrEqual/OpPtrNotEqual");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Bool)
            return fail(error, "pointer comparison result must be bool");
        std::string a, b;
        if (!pointer_address_text(ins.args[2], &a, nullptr, error) ||
            !pointer_address_text(ins.args[3], &b, nullptr, error))
            return false;
        Emitted e;
        e.ty = "i1";
        e.uniform = false;
        e.text = tmp_expr(std::string("icmp ") + (equal ? "eq" : "ne") +
                          " i64 " + a + ", " + b);
        values_[result_id] = e;
        return true;
    }

    bool ptr_diff(const Insn& ins, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed OpPtrDiff");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Int ||
            (rt->width != 32 && rt->width != 64))
            return fail(error,
                        "OpPtrDiff result must be a 32- or 64-bit integer");
        std::string a, b;
        Ptr pa;
        if (!pointer_address_text(ins.args[2], &a, &pa, error) ||
            !pointer_address_text(ins.args[3], &b, nullptr, error))
            return false;
        const uint32_t stride = size_bytes(pa.cur_type);
        if (stride == 0)
            return fail(error, "OpPtrDiff base element has unknown size");
        std::string diff = tmp_expr("sub i64 " + a + ", " + b);
        if (stride != 1)
            diff = tmp_expr("sdiv i64 " + diff + ", " +
                            std::to_string(stride));
        Emitted e;
        e.uniform = false;
        if (rt->width == 32) {
            e.ty = "i32";
            e.text = tmp_expr("trunc i64 " + diff + " to i32");
        } else {
            e.ty = "i64";
            e.text = diff;
        }
        values_[result_id] = e;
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
            case BuiltInLocalInvocationIndex:
                if (component != 0)
                    return fail(error, "LocalInvocationIndex is scalar");
                *fn = "aurora.local_index";
                return true;
            case BuiltInVertexIndex:
                if (component != 0)
                    return fail(error, "VertexIndex is scalar");
                *fn = "aurora.vertex_index";
                return true;
            case BuiltInInstanceIndex:
                if (component != 0)
                    return fail(error, "InstanceIndex is scalar");
                *fn = "aurora.instance_index";
                return true;
            case BuiltInBaseVertex:
                if (component != 0)
                    return fail(error, "BaseVertex is scalar");
                *fn = "aurora.base_vertex";
                return true;
            case BuiltInBaseInstance:
                if (component != 0)
                    return fail(error, "BaseInstance is scalar");
                *fn = "aurora.base_instance";
                return true;
            case BuiltInDrawIndex:
                if (component != 0)
                    return fail(error, "DrawIndex is scalar");
                *fn = "aurora.draw_index";
                return true;
            case BuiltInViewIndex:
            case BuiltInLayer:
                if (component != 0)
                    return fail(error, "ViewIndex/Layer is scalar");
                // Fragment Layer input equals the selected attachment layer,
                // which is the view index in a multiview subpass and 0 when
                // multiview is disabled.
                *fn = "aurora.view_index";
                return true;
            default:
                return fail(error, "unsupported builtin " +
                                       std::to_string(builtin));
        }
    }

    // ----- loads and stores ------------------------------------------------
    // Load one scalar from a Function-storage aggregate slot (an alloca that
    // mem2reg will promote).
    bool load_slot(const Ptr& p, uint32_t flat, uint32_t type_id,
                   Emitted* out, std::string* error) {
        if (!p.dyn_index.empty()) {
            if (p.dyn_count == 0 || p.dyn_stride == 0 ||
                flat >= p.dyn_stride)
                return fail(error,
                            "dynamic function aggregate load is out of range");
            const Type* t = type_of(type_id);
            const std::string sty = t ? promoted_ty(*t) : "";
            if (sty.empty() || sty == "ptr")
                return fail(error,
                            "dynamic aggregate element type is unsupported");
            Emitted acc;
            acc.ty = sty;
            acc.text = zero_literal(sty);
            acc.uniform = false;
            for (uint32_t i = 0; i < p.dyn_count; ++i) {
                const size_t slot = i * p.dyn_stride + flat;
                if (slot >= p.scalars.size())
                    return fail(error,
                                "dynamic function aggregate slot out of range");
                Emitted ce;
                if (t && t->kind == Type::Int && t->width < 32) {
                    const std::string tmp = new_tmp();
                    os_ << "  " << tmp << " = load i32, ptr "
                        << p.scalars[slot] << ", align 4\n";
                    ce.ty = "i32";
                    ce.text = tmp;
                } else {
                    Ptr q;
                    q.space = Ptr::Space::Function;
                    q.llvm = p.scalars[slot];
                    q.cur_type = type_id;
                    if (!load_scalar(q, type_id, &ce, error)) return false;
                }
                if (ce.ty != sty)
                    return fail(error,
                                "dynamic aggregate element type mismatch");
                const std::string eq = tmp_expr(
                    "icmp eq i32 " + p.dyn_index + ", " +
                    std::to_string(i));
                acc.text = tmp_expr("select i1 " + eq + ", " + ce.ty + " " +
                                    ce.text + ", " + acc.ty + " " + acc.text);
            }
            *out = acc;
            return true;
        }
        if (flat >= p.scalars.size())
            return fail(error, "function aggregate load is out of range");
        const Type* t = type_of(type_id);
        if (t && t->kind == Type::Int && t->width < 32) {
            // Sub-word integers are promoted to i32 in Function storage.
            const std::string tmp = new_tmp();
            os_ << "  " << tmp << " = load i32, ptr " << p.scalars[flat]
                << ", align 4\n";
            out->ty = "i32";
            out->text = tmp;
            out->uniform = false;
            return true;
        }
        Ptr q;
        q.space = Ptr::Space::Function;
        q.llvm = p.scalars[flat];
        q.cur_type = type_id;
        return load_scalar(q, type_id, out, error);
    }

    bool store_slot(const Ptr& p, uint32_t flat, uint32_t type_id,
                    const Emitted& v, std::string* error) {
        if (!p.dyn_index.empty())
            return fail(error,
                        "dynamic-index stores to function/private arrays are "
                        "not supported");
        if (flat >= p.scalars.size())
            return fail(error, "function aggregate store is out of range");
        const Type* t = type_of(type_id);
        if (t && t->kind == Type::Int && t->width < 32) {
            emit_line("store i32 " + v.text + ", ptr " + p.scalars[flat] +
                      ", align 4");
            return true;
        }
        Ptr q;
        q.space = Ptr::Space::Function;
        q.llvm = p.scalars[flat];
        q.cur_type = type_id;
        return store_scalar(q, type_id, v, error);
    }

    bool load_matrix(const Ptr& p, uint32_t type_id, Emitted* out,
                     std::string* error) {
        const Type* t = type_of(type_id);
        const uint32_t rows = matrix_rows(type_id);
        const uint32_t cols = matrix_cols(type_id);
        const Type* col = t ? type_of(t->elem) : nullptr;
        if (!t || !col || col->kind != Type::Vector || rows == 0 || cols == 0)
            return fail(error, "OpLoad has a malformed matrix type");
        const uint32_t scalar_id = col->elem;
        const Type* st = type_of(scalar_id);
        if (!st) return fail(error, "matrix element type is unknown");
        Emitted e;
        e.matrix = true;
        e.rows = rows;
        e.ty = llvm_scalar(*st);
        e.uniform = p.space == Ptr::Space::Push ||
                    p.space == Ptr::Space::InlineUniform;
        const uint32_t stride =
            p.matrix_stride ? p.matrix_stride : matrix_stride(type_id);
        if (stride == 0) return fail(error, "matrix column stride is unknown");
        const uint32_t elem_size = size_bytes(scalar_id);
        const bool row_major = p.matrix_row_major;
        for (uint32_t c = 0; c < cols; ++c) {
            for (uint32_t r = 0; r < rows; ++r) {
                const int64_t off =
                    row_major
                        ? static_cast<int64_t>(r) * stride +
                              static_cast<int64_t>(c) * elem_size
                        : static_cast<int64_t>(c) * stride +
                              static_cast<int64_t>(r) * elem_size;
                Emitted ce;
                if (!p.scalars.empty()) {
                    if (!load_slot(p, c * rows + r, scalar_id, &ce, error))
                        return false;
                } else if (p.space == Ptr::Space::Push) {
                    if (!load_push_scalar(scalar_id, p.const_offset + off,
                                          &ce, error))
                        return false;
                } else if (p.space == Ptr::Space::InlineUniform) {
                    if (!load_inline_scalar(scalar_id, p,
                                            p.const_offset + off, &ce, error))
                        return false;
                } else {
                    Ptr q = p;
                    q.const_offset += off;
                    if (!load_scalar(q, scalar_id, &ce, error)) return false;
                    e.uniform = e.uniform && ce.uniform;
                }
                e.comps.push_back(ce);
            }
        }
        *out = e;
        return true;
    }

    // ----- PhysicalStorageBuffer (VK_KHR_buffer_device_address) ----------
    // OpConvertUToPtr turns a 64-bit device address into a shader pointer.
    // The LLVM IR carries that as inttoptr -> opaque ptr; the AISA backend
    // represents a global pointer as the (lo,hi) address pair, so the full
    // 64-bit address survives into LDG/STG and IMAD.WIDE address arithmetic.
    // GL_EXT_buffer_reference_uvec2 represents a physical pointer as its two
    // 32-bit words (x = low, y = high) through OpBitcast / OpConvert*.
    bool is_uvec2_type(const Type* t) const {
        if (!t || t->kind != Type::Vector || t->count != 2) return false;
        const Type* e = type_of(t->elem);
        return e && e->kind == Type::Int && e->width == 32;
    }

    bool convert_u_to_ptr(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpConvertUToPtr");
        const uint32_t result_type = ins.args[0];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Pointer)
            return fail(error,
                        "OpConvertUToPtr result must be a pointer type");
        if (rt->width != StoragePhysicalStorageBuffer)
            return fail(error,
                        "OpConvertUToPtr requires the "
                        "PhysicalStorageBuffer storage class");
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        std::string addr;
        bool uniform = a.uniform;
        if (a.ty == "i64" && !a.is_vector()) {
            addr = a.text;
        } else if (a.is_vector() && a.count() == 2 &&
                   a.comp(0).ty == "i32" && a.comp(1).ty == "i32") {
            const std::string lo =
                tmp_expr("zext i32 " + a.comp(0).text + " to i64");
            const std::string hi =
                tmp_expr("zext i32 " + a.comp(1).text + " to i64");
            const std::string sh = tmp_expr("shl i64 " + hi + ", 32");
            addr = tmp_expr("or i64 " + lo + ", " + sh);
            uniform = a.comp(0).uniform && a.comp(1).uniform;
        } else {
            return fail(error,
                        "OpConvertUToPtr address must be a 64-bit integer "
                        "or uvec2");
        }
        Ptr p;
        p.space = Ptr::Space::Physical;
        p.storage = StoragePhysicalStorageBuffer;
        p.cur_type = rt->elem;
        p.val_addr = addr;
        p.pointer_value_ready = true;
        p.llvm = tmp_expr("inttoptr i64 " + addr + " to ptr");
        ptrs_[ins.args[1]] = p;
        uses_bda_ = true;
        // Also expose the integer form so a Function-storage pointer variable
        // can be written without a second conversion.
        Emitted e;
        e.ty = "i64";
        e.uniform = uniform;
        e.text = addr;
        values_[ins.args[1]] = e;
        return true;
    }

    bool convert_ptr_to_u(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpConvertPtrToU");
        const Type* rt = type_of(ins.args[0]);
        const bool to_i64 =
            rt && rt->kind == Type::Int && rt->width == 64;
        const bool to_uvec2 = is_uvec2_type(rt);
        if (!to_i64 && !to_uvec2)
            return fail(error,
                        "OpConvertPtrToU result must be a 64-bit integer or "
                        "uvec2");
        auto pit = ptrs_.find(ins.args[2]);
        if (pit == ptrs_.end())
            return fail(error,
                        "OpConvertPtrToU operand is not a pointer");
        Ptr p = pit->second;
        if (p.space != Ptr::Space::Physical)
            return fail(error,
                        "OpConvertPtrToU/OpBitcast of a logical pointer value "
                        "is not supported (only PhysicalStorageBuffer "
                        "pointers may round-trip through integer addresses)");
        ensure_base(&p);
        flush_ptr(&p);
        if (p.llvm.empty())
            return fail(error, "OpConvertPtrToU pointer has no address");
        const std::string wide =
            tmp_expr("ptrtoint ptr " + p.llvm + " to i64");
        if (to_i64) {
            Emitted e;
            e.ty = "i64";
            e.uniform = false;
            e.text = wide;
            values_[ins.args[1]] = e;
            return true;
        }
        Emitted e;
        e.ty = "i32";
        e.uniform = false;
        Emitted lo, hi;
        lo.ty = "i32";
        lo.uniform = false;
        lo.text = tmp_expr("trunc i64 " + wide + " to i32");
        hi.ty = "i32";
        hi.uniform = false;
        const std::string shifted = tmp_expr("lshr i64 " + wide + ", 32");
        hi.text = tmp_expr("trunc i64 " + shifted + " to i32");
        e.comps.push_back(lo);
        e.comps.push_back(hi);
        values_[ins.args[1]] = e;
        return true;
    }

    // ----- subgroup helpers -------------------------------------------------
    static bool is_subgroup_mask_builtin(uint32_t b) {
        return b == BuiltInSubgroupEqMask || b == BuiltInSubgroupGeMask ||
               b == BuiltInSubgroupGtMask || b == BuiltInSubgroupLeMask ||
               b == BuiltInSubgroupLtMask;
    }

    // Wave32 subgroup local invocation id (0..31).  Explicitly masking the
    // raw lane-id intrinsic lets LLVM prove the range for shifts and switches
    // (e.g. gl_SubgroupInvocationID / 32 is always 0).
    std::string subgroup_local_id_expr() {
        const std::string raw =
            tmp_expr("call i32 @aurora.subgroup_local_id()");
        return tmp_expr("and i32 " + raw + ", 31");
    }

    bool subgroup_mask_component(uint32_t builtin, uint32_t comp,
                                 Emitted* out, std::string* error) {
        Emitted e;
        e.ty = "i32";
        e.uniform = false;
        if (comp != 0) {
            e.integer_constant = true;
            e.integer = 0;
            e.text = "0";
            *out = e;
            return true;
        }
        const std::string lane =
            subgroup_local_id_expr();
        auto mask_lt = [&]() -> std::string {
            const std::string shifted =
                tmp_expr("shl i32 1, " + lane);
            return tmp_expr("sub i32 " + shifted + ", 1");
        };
        auto mask_le = [&]() -> std::string {
            const std::string allones = tmp_expr("sub i32 0, 1");
            const std::string plus1 =
                tmp_expr("add i32 " + lane + ", 1");
            const std::string shamt =
                tmp_expr("and i32 " + plus1 + ", 31");
            const std::string shifted =
                tmp_expr("shl i32 1, " + shamt);
            const std::string le = tmp_expr("sub i32 " + shifted + ", 1");
            const std::string is31 =
                tmp_expr("icmp eq i32 " + lane + ", 31");
            return tmp_expr("select i1 " + is31 + ", i32 " + allones +
                            ", i32 " + le);
        };
        switch (builtin) {
            case BuiltInSubgroupEqMask:
                e.text = tmp_expr("shl i32 1, " + lane);
                break;
            case BuiltInSubgroupLtMask:
                e.text = mask_lt();
                break;
            case BuiltInSubgroupLeMask:
                e.text = mask_le();
                break;
            case BuiltInSubgroupGtMask: {
                const std::string le = mask_le();
                const std::string plus1 = tmp_expr("add i32 " + le + ", 1");
                e.text = tmp_expr("sub i32 0, " + plus1);
                break;
            }
            case BuiltInSubgroupGeMask: {
                const std::string shifted = tmp_expr("shl i32 1, " + lane);
                e.text = tmp_expr("sub i32 0, " + shifted);
                break;
            }
            default:
                return fail(error, "not a subgroup mask builtin");
        }
        *out = e;
        return true;
    }

    bool subgroup_bool_bits(const Emitted& v, Emitted* out,
                            std::string* error) {
        if (v.is_vector() || v.is_matrix() || v.ty != "i1")
            return fail(error, "subgroup vote/ballot operand must be bool");
        out->ty = "i32";
        out->uniform = v.uniform;
        if (v.integer_constant) {
            out->integer_constant = true;
            out->integer = v.integer ? 1 : 0;
            out->text = out->integer ? "1" : "0";
            return true;
        }
        out->text =
            tmp_expr("select i1 " + v.text + ", i32 1, i32 0");
        return true;
    }

    bool subgroup_value_bits_typed(const Emitted& v, const Type* t,
                                   Emitted* out, std::string* error) {
        if (t && t->kind == Type::Int && t->width < 32) {
            if (v.is_vector() || v.is_matrix())
                return fail(error, "subgroup scalar operand required");
            if (v.ty != "i32" && v.ty != "i8" && v.ty != "i16")
                return fail(error, "unsupported subgroup integer operand '" +
                                       v.ty + "'");
            std::string text = v.text;
            if (v.ty != "i32")
                text = tmp_expr("zext " + v.ty + " " + text + " to i32");
            if (t->is_signed) {
                const int sh = 32 - static_cast<int>(t->width);
                text = tmp_expr("shl i32 " + text + ", " +
                                std::to_string(sh));
                text = tmp_expr("ashr i32 " + text + ", " +
                                std::to_string(sh));
            } else {
                const uint32_t mask = (1u << t->width) - 1u;
                text = tmp_expr("and i32 " + text + ", " +
                                std::to_string(mask));
            }
            out->ty = "i32";
            out->uniform = v.uniform;
            out->text = text;
            return true;
        }
        return subgroup_value_bits(v, out, error);
    }

    bool subgroup_value_bits(const Emitted& v, Emitted* out,
                             std::string* error) {
        if (v.is_vector() || v.is_matrix())
            return fail(error, "subgroup scalar operand required (vectors "
                               "are lowered component-wise)");
        if (v.ty == "i1") return subgroup_bool_bits(v, out, error);
        if (v.ty == "i32") {
            *out = v;
            return true;
        }
        if (v.ty == "i8" || v.ty == "i16") {
            out->ty = "i32";
            out->uniform = v.uniform;
            out->text = tmp_expr("zext " + v.ty + " " + v.text + " to i32");
            return true;
        }
        if (v.ty == "float") {
            out->ty = "i32";
            out->uniform = v.uniform;
            out->text = tmp_expr("bitcast float " + v.text + " to i32");
            return true;
        }
        if (v.ty == "i64" || v.ty == "double")
            return fail(error, "64-bit floating-point subgroup operations are "
                               "not supported (Float64 is not advertised)");
        return fail(error, "unsupported subgroup scalar type '" + v.ty + "'");
    }

    bool subgroup_bits_to_type(const Emitted& bits, const Type* rt,
                               Emitted* out, std::string* error) {
        if (!rt) return fail(error, "subgroup result type is unknown");
        out->uniform = bits.uniform;
        if (rt->kind == Type::Bool) {
            if (bits.integer_constant) {
                out->ty = "i1";
                out->integer_constant = true;
                out->integer = bits.integer != 0 ? 1 : 0;
                out->text = out->integer ? "1" : "0";
                return true;
            }
            out->ty = "i1";
            out->text = tmp_expr("icmp ne i32 " + bits.text + ", 0");
            return true;
        }
        if (rt->kind == Type::Int) {
            if (rt->width == 32) {
                out->ty = "i32";
                out->text = bits.text;
                out->integer_constant = bits.integer_constant;
                out->integer = bits.integer;
                return true;
            }
            if (rt->width == 8 || rt->width == 16) {
                const std::string raw_ty = rt->width == 8 ? "i8" : "i16";
                const std::string tr = tmp_expr(
                    "trunc i32 " + bits.text + " to " + raw_ty);
                out->ty = "i32";
                out->text = tmp_expr(
                    std::string(rt->is_signed ? "sext " : "zext ") + raw_ty +
                    " " + tr + " to i32");
                return true;
            }
            if (rt->width == 64 && bits.ty == "i64") {
                out->ty = "i64";
                out->text = bits.text;
                return true;
            }
            return fail(error, "subgroup integer results must be 8/16/32/64-bit");
        }
        if (rt->kind == Type::Float) {
            if (rt->width == 16) {
                // Half values are carried as raw i16 bit patterns.
                out->ty = "i16";
                out->text = tmp_expr("trunc i32 " + bits.text + " to i16");
                return true;
            }
            if (rt->width != 32)
                return fail(error,
                            "subgroup float results must be 16 or 32-bit "
                            "(Float64 is not advertised)");
            out->ty = "float";
            out->text = tmp_expr("bitcast i32 " + bits.text + " to float");
            return true;
        }
        return fail(error, "unsupported subgroup result type");
    }

    static bool subgroup_is_i64(const Type* t) {
        return t && t->kind == Type::Int && t->width == 64;
    }
    static bool subgroup_is_f16(const Type* t) {
        return t && t->kind == Type::Float && t->width == 16;
    }

    // Subgroup half conversion uses the exact integer-ALU binary16<->binary32
    // expansion shared with graphics stage I/O instead of the legacy
    // @aurora.f16_to_f32/@aurora.f32_to_f16 intrinsics (F2F.F32/F2F.F16),
    // which the RTL FPU does not implement.  This keeps compute subgroup
    // float16 operations executable on both RefBackend and RTL.
    std::string subgroup_f16_to_f32(const std::string& i16_text) {
        const std::string h32 =
            tmp_expr("zext i16 " + i16_text + " to i32");
        const std::string bits = storage_f16_to_f32_bits(h32);
        return tmp_expr("bitcast i32 " + bits + " to float");
    }
    std::string subgroup_f32_to_f16(const std::string& f32_text) {
        const std::string bits =
            tmp_expr("bitcast float " + f32_text + " to i32");
        const std::string h32 = storage_f32_to_f16_bits(bits);
        return tmp_expr("trunc i32 " + h32 + " to i16");
    }

    // Split an i64 SSA value into its two 32-bit halves, run the existing
    // 32-bit subgroup shuffle primitive on each half, and reassemble.
    bool subgroup_shuffle_i64(const Emitted& value, const std::string& amount,
                              int mode, Emitted* out, std::string* error) {
        if (value.ty != "i64" || value.is_vector() || value.is_matrix())
            return fail(error, "64-bit subgroup shuffle operand must be i64");
        const std::string lo = tmp_expr("trunc i64 " + value.text + " to i32");
        const std::string hi_sh = tmp_expr("lshr i64 " + value.text + ", 32");
        const std::string hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
        const std::string slo = tmp_expr(
            "call i32 @aurora.subgroup_shfl(i32 " + lo + ", i32 " + amount +
            ", i32 " + std::to_string(mode) + ")");
        const std::string shi = tmp_expr(
            "call i32 @aurora.subgroup_shfl(i32 " + hi + ", i32 " + amount +
            ", i32 " + std::to_string(mode) + ")");
        const std::string lo64 = tmp_expr("zext i32 " + slo + " to i64");
        const std::string hi64 = tmp_expr("zext i32 " + shi + " to i64");
        const std::string hi_shl = tmp_expr("shl i64 " + hi64 + ", 32");
        out->ty = "i64";
        out->uniform = false;
        out->text = tmp_expr("or i64 " + lo64 + ", " + hi_shl);
        return true;
    }

    bool subgroup_broadcast_first_i64(const Emitted& value, Emitted* out,
                                      std::string* error) {
        if (value.ty != "i64" || value.is_vector() || value.is_matrix())
            return fail(error, "64-bit subgroup broadcast operand must be i64");
        const std::string lo = tmp_expr("trunc i64 " + value.text + " to i32");
        const std::string hi_sh = tmp_expr("lshr i64 " + value.text + ", 32");
        const std::string hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
        const std::string slo = tmp_expr(
            "call i32 @aurora.subgroup_broadcast_first(i32 " + lo + ")");
        const std::string shi = tmp_expr(
            "call i32 @aurora.subgroup_broadcast_first(i32 " + hi + ")");
        const std::string lo64 = tmp_expr("zext i32 " + slo + " to i64");
        const std::string hi64 = tmp_expr("zext i32 " + shi + " to i64");
        const std::string hi_shl = tmp_expr("shl i64 " + hi64 + ", 32");
        out->ty = "i64";
        out->uniform = false;
        out->text = tmp_expr("or i64 " + lo64 + ", " + hi_shl);
        return true;
    }

    bool subgroup_scalar_i32(const Emitted& v, const char* what,
                             std::string* text, std::string* error) {
        if (v.is_vector() || v.is_matrix())
            return fail(error, std::string(what) +
                                   " must be a scalar 32-bit integer");
        if (v.ty == "i32") {
            *text = v.text;
            return true;
        }
        if (v.ty == "i8" || v.ty == "i16") {
            *text = tmp_expr("zext " + v.ty + " " + v.text + " to i32");
            return true;
        }
        return fail(error, std::string(what) +
                               " must be a 32-bit integer (got '" + v.ty +
                               "')");
    }

    bool subgroup_shuffle_scalar(const Type* rt, const Emitted& value,
                                 const std::string& amount, int mode,
                                 Emitted* out, std::string* error) {
        if (subgroup_is_i64(rt))
            return subgroup_shuffle_i64(value, amount, mode, out, error);
        Emitted vb;
        if (!subgroup_value_bits_typed(value, rt, &vb, error)) return false;
        Emitted bits;
        bits.ty = "i32";
        bits.uniform = false;
        bits.text = tmp_expr("call i32 @aurora.subgroup_shfl(i32 " +
                             vb.text + ", i32 " + amount + ", i32 " +
                             std::to_string(mode) + ")");
        return subgroup_bits_to_type(bits, rt, out, error);
    }

    bool subgroup_broadcast_first_scalar(const Type* rt, const Emitted& value,
                                         Emitted* out, std::string* error) {
        if (subgroup_is_i64(rt))
            return subgroup_broadcast_first_i64(value, out, error);
        Emitted vb;
        if (!subgroup_value_bits_typed(value, rt, &vb, error)) return false;
        Emitted bits;
        bits.ty = "i32";
        bits.uniform = false;
        bits.text = tmp_expr("call i32 @aurora.subgroup_broadcast_first(i32 " +
                             vb.text + ")");
        return subgroup_bits_to_type(bits, rt, out, error);
    }

    bool subgroup_reduce_scalar(uint16_t op, const Type* elem_rt,
                                const Emitted& value, int group,
                                Emitted* out, std::string* error) {
        namespace sgo = subgroup_ops;
        int opcode = -1;
        bool logical = false, is_float = false;
        switch (op) {
            case OpGroupNonUniformIAdd: opcode = sgo::kAdd; break;
            case OpGroupNonUniformIMul: opcode = sgo::kMul; break;
            case OpGroupNonUniformSMin: opcode = sgo::kSMin; break;
            case OpGroupNonUniformSMax: opcode = sgo::kSMax; break;
            case OpGroupNonUniformUMin: opcode = sgo::kUMin; break;
            case OpGroupNonUniformUMax: opcode = sgo::kUMax; break;
            case OpGroupNonUniformBitwiseAnd: opcode = sgo::kBitwiseAnd; break;
            case OpGroupNonUniformBitwiseOr: opcode = sgo::kBitwiseOr; break;
            case OpGroupNonUniformBitwiseXor: opcode = sgo::kBitwiseXor; break;
            case OpGroupNonUniformFAdd:
                opcode = sgo::kFAdd;
                is_float = true;
                break;
            case OpGroupNonUniformFMul:
                opcode = sgo::kFMul;
                is_float = true;
                break;
            case OpGroupNonUniformFMin:
                opcode = sgo::kFMin;
                is_float = true;
                break;
            case OpGroupNonUniformFMax:
                opcode = sgo::kFMax;
                is_float = true;
                break;
            case OpGroupNonUniformLogicalAnd:
                opcode = sgo::kBitwiseAnd;
                logical = true;
                break;
            case OpGroupNonUniformLogicalOr:
                opcode = sgo::kBitwiseOr;
                logical = true;
                break;
            case OpGroupNonUniformLogicalXor:
                opcode = sgo::kBitwiseXor;
                logical = true;
                break;
            default:
                return fail(error, "unsupported subgroup reduction opcode");
        }
        if (!elem_rt) return fail(error, "subgroup reduction has no type");
        if (logical) {
            if (elem_rt->kind != Type::Bool)
                return fail(error, "logical subgroup reduction requires a "
                                   "bool result");
            if (value.ty != "i1" || value.is_vector())
                return fail(error, "logical subgroup reduction operand must "
                                   "be scalar bool");
        } else if (is_float) {
            if (elem_rt->kind != Type::Float ||
                (elem_rt->width != 16 && elem_rt->width != 32))
                return fail(error, "floating-point subgroup reductions "
                                   "require 16 or 32-bit float (Float64 is "
                                   "not advertised)");
            if (elem_rt->width == 32 &&
                (value.ty != "float" || value.is_vector()))
                return fail(error, "floating-point subgroup reduction "
                                   "operand must be scalar float");
            if (elem_rt->width == 16 &&
                (value.ty != "i16" || value.is_vector()))
                return fail(error, "16-bit floating-point subgroup reduction "
                                   "operand must be scalar float16");
        } else if (elem_rt->kind == Type::Int && elem_rt->width == 64) {
            if (value.ty != "i64" || value.is_vector())
                return fail(error, "64-bit subgroup reduction operand must "
                                   "be scalar i64");
            Emitted bits;
            bits.ty = "i64";
            bits.uniform = false;
            bits.text = tmp_expr(
                "call i64 @aurora.subgroup_reduce64(i64 " + value.text +
                ", i32 " + std::to_string(opcode) + ", i32 " +
                std::to_string(group) + ")");
            out->ty = "i64";
            out->uniform = bits.uniform;
            out->text = bits.text;
            return true;
        } else {
            if (elem_rt->kind != Type::Int ||
                (elem_rt->width != 8 && elem_rt->width != 16 &&
                 elem_rt->width != 32))
                return fail(error, "integer subgroup reductions are "
                                   "supported for 8/16/32/64-bit integers");
        }
        if (!logical && !is_float && group != 0 &&
            elem_rt->kind == Type::Int &&
            (elem_rt->width == 8 || elem_rt->width == 16) &&
            (opcode == sgo::kSMin || opcode == sgo::kSMax)) {
            const bool is_min = opcode == sgo::kSMin;
            if (elem_rt->width == 8)
                opcode = is_min ? sgo::kSMin8 : sgo::kSMax8;
            else
                opcode = is_min ? sgo::kSMin16 : sgo::kSMax16;
        }
        if (is_float && elem_rt->width == 16) {
            // Half values are raw i16 bits: widen to f32 for the shared
            // 32-bit float reduction path, then round back to half.  Use the
            // integer-ALU conversion (no F2F.F16/F2F.F32) so compute
            // subgroups execute identically on RTL, which has no FP16
            // conversion unit.
            const std::string f32 = subgroup_f16_to_f32(value.text);
            const std::string bits32 =
                tmp_expr("bitcast float " + f32 + " to i32");
            const std::string resbits = tmp_expr(
                "call i32 @aurora.subgroup_reduce(i32 " + bits32 +
                ", i32 " + std::to_string(opcode) + ", i32 " +
                std::to_string(group) + ")");
            const std::string rf =
                tmp_expr("bitcast i32 " + resbits + " to float");
            out->ty = "i16";
            out->uniform = false;
            out->text = subgroup_f32_to_f16(rf);
            return true;
        }
        Emitted vb;
        if (!subgroup_value_bits_typed(value, elem_rt, &vb, error))
            return false;
        Emitted bits;
        bits.ty = "i32";
        bits.uniform = false;
        bits.text = tmp_expr("call i32 @aurora.subgroup_reduce(i32 " +
                             vb.text + ", i32 " + std::to_string(opcode) +
                             ", i32 " + std::to_string(group) + ")");
        return subgroup_bits_to_type(bits, elem_rt, out, error);
    }

    bool subgroup_insn(const Insn& ins, std::string* error) {
        if (graphics_)
            return fail(error,
                        "SPIR-V subgroup operations are only supported in "
                        "compute shaders (the subgroup mapping is one 32-lane "
                        "wave per subgroup)");
        if (ins.args.size() < 3)
            return fail(error, "malformed subgroup operation");
        const uint16_t op = ins.op;
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "subgroup operation has an unknown type");
        uint32_t scope = 0;
        if (!constant_u32(ins.args[2], &scope))
            return fail(error, "subgroup operation scope must be a constant");
        if (scope != ScopeSubgroup)
            return fail(error,
                        "subgroup operation scope " + std::to_string(scope) +
                            " is not supported (Scope must be Subgroup(3))");
        if (env_.version() < kSpirvVersion13)
            return fail(error,
                        "GroupNonUniform operations require SPIR-V 1.3 or "
                        "later (Vulkan 1.1 subgroup environment)");
        if (!env_.has_capability(CapGroupNonUniform))
            return fail(error,
                        "subgroup operation requires SPIR-V capability "
                        "GroupNonUniform");

        auto need_args = [&](size_t n) -> bool {
            if (ins.args.size() != n)
                return fail(error, "malformed subgroup operation (opcode " +
                                       std::to_string(op) + ", expected " +
                                       std::to_string(n) + " operands)");
            return true;
        };

        switch (op) {
            case OpGroupNonUniformElect: {
                if (!need_args(3)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformElect result must "
                                       "be bool");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr("call i1 @aurora.subgroup_elect()");
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformAll:
            case OpGroupNonUniformAny: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformAll/Any result must "
                                       "be bool");
                Emitted v;
                if (!operand(ins.args[3], &v, error)) return false;
                Emitted bits;
                if (!subgroup_bool_bits(v, &bits, error)) return false;
                const char* fn = op == OpGroupNonUniformAll
                                     ? "@aurora.subgroup_all"
                                     : "@aurora.subgroup_any";
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr(std::string("call i1 ") + fn + "(i32 " +
                                  bits.text + ")");
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformAllEqual: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformAllEqual result must "
                                       "be bool");
                Emitted v;
                if (!operand(ins.args[3], &v, error)) return false;
                // The result is bool; recover the operand's declared type to
                // distinguish float16 from int16 and to select the 64-bit
                // integer equality path.
                const Type* vt = type_of(value_type_id(ins.args[3]));
                const Type* et = vt;
                if (vt && vt->kind == Type::Vector)
                    et = type_of(vt->elem);
                auto scalar_equal = [&](const Emitted& c, Emitted* out) -> bool {
                    if (subgroup_is_i64(et) ||
                        (et == nullptr && c.ty == "i64")) {
                        if (c.ty != "i64" || c.is_vector())
                            return fail(error, "64-bit subgroup allEqual "
                                               "operand must be i64");
                        Emitted e;
                        e.ty = "i1";
                        e.uniform = false;
                        e.text = tmp_expr(
                            "call i1 @aurora.subgroup_all_equal64(i64 " +
                            c.text + ")");
                        *out = e;
                        return true;
                    }
                    Emitted bits;
                    if (subgroup_is_f16(et)) {
                        if (c.ty != "i16" || c.is_vector())
                            return fail(error, "float16 subgroup allEqual "
                                               "operand must be float16");
                        const std::string f = subgroup_f16_to_f32(c.text);
                        bits.ty = "i32";
                        bits.uniform = false;
                        bits.text =
                            tmp_expr("bitcast float " + f + " to i32");
                        Emitted e;
                        e.ty = "i1";
                        e.uniform = false;
                        e.text = tmp_expr(
                            "call i1 @aurora.subgroup_all_equal(i32 " +
                            bits.text + ", i32 1)");
                        *out = e;
                        return true;
                    }
                    if (!subgroup_value_bits(c, &bits, error)) return false;
                    const int is_float = c.ty == "float" ? 1 : 0;
                    Emitted e;
                    e.ty = "i1";
                    e.uniform = false;
                    e.text = tmp_expr("call i1 @aurora.subgroup_all_equal(i32 " +
                                      bits.text + ", i32 " +
                                      std::to_string(is_float) + ")");
                    *out = e;
                    return true;
                };
                if (v.is_vector()) {
                    if (v.comps.empty())
                        return fail(error, "empty vector in subgroup allEqual");
                    Emitted acc;
                    // Reuse identical component evaluations (splat vectors and
                    // constants) so a 4-component AllEqual does not duplicate
                    // four identical lane-vote sequences and inflate GPR
                    // pressure.
                    std::map<std::string, Emitted> equal_cache;
                    for (size_t k = 0; k < v.comps.size(); ++k) {
                        const std::string key =
                            v.comps[k].ty + ":" + v.comps[k].text;
                        auto kit = equal_cache.find(key);
                        Emitted part;
                        if (kit != equal_cache.end()) {
                            part = kit->second;
                        } else {
                            if (!scalar_equal(v.comps[k], &part)) return false;
                            equal_cache.emplace(key, part);
                        }
                        if (k == 0) {
                            acc = part;
                        } else {
                            Emitted comb;
                            comb.ty = "i1";
                            comb.uniform = false;
                            comb.text = tmp_expr(
                                "and i1 " + acc.text + ", " + part.text);
                            acc = comb;
                        }
                    }
                    values_[result_id] = acc;
                    return true;
                }
                Emitted e;
                if (!scalar_equal(v, &e)) return false;
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBallot: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Vector || rt->count != 4)
                    return fail(error, "OpGroupNonUniformBallot result must "
                                       "be a four-component uint vector");
                const Type* et = type_of(rt->elem);
                if (!et || et->kind != Type::Int || et->width != 32)
                    return fail(error, "OpGroupNonUniformBallot result "
                                       "component must be 32-bit integer");
                Emitted v;
                if (!operand(ins.args[3], &v, error)) return false;
                Emitted bits;
                if (!subgroup_bool_bits(v, &bits, error)) return false;
                Emitted out;
                out.ty = "i32";
                out.uniform = false;
                Emitted c0;
                c0.ty = "i32";
                c0.uniform = false;
                c0.text = tmp_expr("call i32 @aurora.subgroup_ballot(i32 " +
                                   bits.text + ")");
                out.comps.push_back(c0);
                for (int c = 1; c < 4; ++c) {
                    Emitted z;
                    z.ty = "i32";
                    z.uniform = true;
                    z.integer_constant = true;
                    z.integer = 0;
                    z.text = "0";
                    out.comps.push_back(z);
                }
                values_[result_id] = out;
                return true;
            }
            case OpGroupNonUniformInverseBallot: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformInverseBallot result "
                                       "must be bool");
                Emitted b;
                if (!operand(ins.args[3], &b, error)) return false;
                if (!b.is_vector() || b.count() != 4)
                    return fail(error, "OpGroupNonUniformInverseBallot "
                                       "operand must be a four-component "
                                       "uint vector");
                const std::string lane =
                    subgroup_local_id_expr();
                const std::string shifted =
                    tmp_expr("lshr i32 " + b.comp(0).text + ", " + lane);
                const std::string bit = tmp_expr("and i32 " + shifted + ", 1");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr("icmp ne i32 " + bit + ", 0");
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBallotBitExtract: {
                if (!need_args(5)) return false;
                if (rt->kind != Type::Bool)
                    return fail(error, "OpGroupNonUniformBallotBitExtract "
                                       "result must be bool");
                Emitted b, idx;
                if (!operand(ins.args[3], &b, error) ||
                    !operand(ins.args[4], &idx, error))
                    return false;
                if (!b.is_vector() || b.count() != 4)
                    return fail(error, "OpGroupNonUniformBallotBitExtract "
                                       "ballot operand must be a uvec4");
                std::string itext;
                if (!subgroup_scalar_i32(idx, "BallotBitExtract index", &itext,
                                         error))
                    return false;
                // Wave32: one subgroup is covered by component 0; the upper
                // three words of a valid ballot are zero.  Masking the index
                // to 5 bits leaves out-of-range indices undefined per SPIR-V.
                const std::string sh = tmp_expr("and i32 " + itext + ", 31");
                const std::string shifted = tmp_expr(
                    "lshr i32 " + b.comp(0).text + ", " + sh);
                const std::string bit =
                    tmp_expr("and i32 " + shifted + ", 1");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = tmp_expr("icmp ne i32 " + bit + ", 0");
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBallotBitCount: {
                if (!need_args(5)) return false;
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error, "OpGroupNonUniformBallotBitCount "
                                       "result must be 32-bit integer");
                const uint32_t group = ins.args[3];
                if (group > 2)
                    return fail(error,
                                "OpGroupNonUniformBallotBitCount group "
                                "operation " +
                                    std::to_string(group) +
                                    " is not supported (Reduce, InclusiveScan "
                                    "and ExclusiveScan only)");
                Emitted b;
                if (!operand(ins.args[4], &b, error)) return false;
                if (!b.is_vector() || b.count() != 4)
                    return fail(error, "OpGroupNonUniformBallotBitCount "
                                       "ballot operand must be a uvec4");
                auto popc = [&](const std::string& x) -> std::string {
                    return tmp_expr("call i32 @aurora.popc(i32 " + x + ")");
                };
                std::string result;
                if (group == 0) {
                    // Wave32 subgroup: only the 32 bits of component 0 are
                    // inside the subgroup; upper ballot words are zero.
                    result = popc(b.comp(0).text);
                } else {
                    const std::string lane =
                        subgroup_local_id_expr();
                    std::string mask;
                    if (group == 2) {
                        const std::string shifted =
                            tmp_expr("shl i32 1, " + lane);
                        mask = tmp_expr("sub i32 " + shifted + ", 1");
                    } else {
                        const std::string allones = tmp_expr("sub i32 0, 1");
                        const std::string plus1 =
                            tmp_expr("add i32 " + lane + ", 1");
                        const std::string shamt =
                            tmp_expr("and i32 " + plus1 + ", 31");
                        const std::string shifted =
                            tmp_expr("shl i32 1, " + shamt);
                        const std::string le =
                            tmp_expr("sub i32 " + shifted + ", 1");
                        const std::string is31 =
                            tmp_expr("icmp eq i32 " + lane + ", 31");
                        mask = tmp_expr("select i1 " + is31 + ", i32 " +
                                        allones + ", i32 " + le);
                    }
                    const std::string masked =
                        tmp_expr("and i32 " + b.comp(0).text + ", " + mask);
                    result = popc(masked);
                }
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = result;
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBallotFindLSB:
            case OpGroupNonUniformBallotFindMSB: {
                if (!need_args(4)) return false;
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error, "OpGroupNonUniformBallotFindLSB/MSB "
                                       "result must be 32-bit integer");
                Emitted b;
                if (!operand(ins.args[3], &b, error)) return false;
                if (!b.is_vector() || b.count() != 4)
                    return fail(error, "OpGroupNonUniformBallotFindLSB/MSB "
                                       "ballot operand must be a uvec4");
                std::string res;
                const std::string b0 = b.comp(0).text;
                if (op == OpGroupNonUniformBallotFindLSB) {
                    // ctz(0) is 32 in AISA; map only that out-of-range value
                    // to the SPIR-V-required -1 without a lane-varying select.
                    const std::string c = tmp_expr(
                        "call i32 @aurora.ctz(i32 " + b0 + ")");
                    const std::string low =
                        tmp_expr("and i32 " + c + ", 31");
                    const std::string hi =
                        tmp_expr("lshr i32 " + c + ", 5");
                    res = tmp_expr("sub i32 " + low + ", " + hi);
                } else {
                    // clz(0) is 32, so 31 - clz(0) is the required -1.
                    const std::string clz = tmp_expr(
                        "call i32 @aurora.clz(i32 " + b0 + ")");
                    res = tmp_expr("sub i32 31, " + clz);
                }
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = res;
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformBroadcast:
            case OpGroupNonUniformBroadcastFirst:
            case OpGroupNonUniformShuffle:
            case OpGroupNonUniformShuffleXor:
            case OpGroupNonUniformShuffleUp:
            case OpGroupNonUniformShuffleDown:
            case OpGroupNonUniformQuadBroadcast:
            case OpGroupNonUniformQuadSwap: {
                const bool first = op == OpGroupNonUniformBroadcastFirst;
                if (!need_args(first ? 4 : 5)) return false;
                Emitted value;
                if (!operand(ins.args[3], &value, error)) return false;
                int mode = 0;
                std::string amount;
                if (op == OpGroupNonUniformShuffleXor ||
                    op == OpGroupNonUniformQuadSwap)
                    mode = 1;
                else if (op == OpGroupNonUniformShuffleUp)
                    mode = 2;
                else if (op == OpGroupNonUniformShuffleDown)
                    mode = 3;
                if (op == OpGroupNonUniformQuadSwap) {
                    uint32_t dir = 0;
                    if (!constant_u32(ins.args[4], &dir))
                        return fail(error, "OpGroupNonUniformQuadSwap "
                                           "Direction must be a constant 0..2");
                    if (dir > 2)
                        return fail(error, "OpGroupNonUniformQuadSwap "
                                           "Direction " +
                                               std::to_string(dir) +
                                               " is not supported (0..2)");
                    // Horizontal = XOR 1, vertical = XOR 2, diagonal = XOR 3.
                    amount = std::to_string(dir == 0 ? 1u : dir == 1 ? 2u : 3u);
                } else if (op == OpGroupNonUniformQuadBroadcast) {
                    Emitted id;
                    if (!operand(ins.args[4], &id, error)) return false;
                    std::string itext;
                    if (!subgroup_scalar_i32(id, "QuadBroadcast index", &itext,
                                             error))
                        return false;
                    const std::string lane =
                        subgroup_local_id_expr();
                    const std::string hi = tmp_expr("lshr i32 " + lane + ", 2");
                    const std::string base =
                        tmp_expr("shl i32 " + hi + ", 2");
                    const std::string qid =
                        tmp_expr("and i32 " + itext + ", 3");
                    amount = tmp_expr("or i32 " + base + ", " + qid);
                } else if (!first && op != OpGroupNonUniformBroadcastFirst) {
                    Emitted amt;
                    if (!operand(ins.args[4], &amt, error)) return false;
                    if (!subgroup_scalar_i32(amt,
                                             op == OpGroupNonUniformBroadcast
                                                 ? "Broadcast id"
                                                 : "Shuffle source index",
                                             &amount, error))
                        return false;
                }
                if (rt->kind == Type::Vector) {
                    if (!value.is_vector() || value.count() != rt->count)
                        return fail(error, "subgroup vector shuffle/broadcast "
                                           "operand width mismatch");
                    const Type* et = type_of(rt->elem);
                    Emitted out;
                    out.ty = llvm_scalar(*et);
                    out.uniform = false;
                    for (uint32_t c = 0; c < rt->count; ++c) {
                        Emitted ce;
                        if (op == OpGroupNonUniformBroadcastFirst) {
                            if (!subgroup_broadcast_first_scalar(
                                    et, value.comp(c), &ce, error))
                                return false;
                        } else {
                            if (!subgroup_shuffle_scalar(
                                    et, value.comp(c), amount, mode, &ce,
                                    error))
                                return false;
                        }
                        out.comps.push_back(ce);
                    }
                    values_[result_id] = out;
                    return true;
                }
                Emitted e;
                if (op == OpGroupNonUniformBroadcastFirst) {
                    if (!subgroup_broadcast_first_scalar(rt, value, &e, error))
                        return false;
                } else {
                    if (!subgroup_shuffle_scalar(rt, value, amount, mode, &e,
                                                 error))
                        return false;
                }
                values_[result_id] = e;
                return true;
            }
            case OpGroupNonUniformIAdd:
            case OpGroupNonUniformFAdd:
            case OpGroupNonUniformIMul:
            case OpGroupNonUniformFMul:
            case OpGroupNonUniformSMin:
            case OpGroupNonUniformUMin:
            case OpGroupNonUniformFMin:
            case OpGroupNonUniformSMax:
            case OpGroupNonUniformUMax:
            case OpGroupNonUniformFMax:
            case OpGroupNonUniformBitwiseAnd:
            case OpGroupNonUniformBitwiseOr:
            case OpGroupNonUniformBitwiseXor:
            case OpGroupNonUniformLogicalAnd:
            case OpGroupNonUniformLogicalOr:
            case OpGroupNonUniformLogicalXor: {
                if (ins.args.size() < 5)
                    return fail(error, "malformed subgroup reduction");
                const uint32_t group = ins.args[3];
                if (group > 2)
                    return fail(error,
                                "subgroup reduction group operation " +
                                    std::to_string(group) +
                                    " is not supported (Reduce, "
                                    "InclusiveScan and ExclusiveScan only)");
                if (ins.args.size() != 5)
                    return fail(error,
                                "clustered/extra-operand subgroup reductions "
                                "are not supported");
                Emitted value;
                if (!operand(ins.args[4], &value, error)) return false;
                if (rt->kind == Type::Vector) {
                    if (!value.is_vector() || value.count() != rt->count)
                        return fail(error, "subgroup vector reduction operand "
                                           "width mismatch");
                    const Type* et = type_of(rt->elem);
                    Emitted out;
                    out.ty = llvm_scalar(*et);
                    out.uniform = false;
                    for (uint32_t c = 0; c < rt->count; ++c) {
                        Emitted ce;
                        if (!subgroup_reduce_scalar(op, et, value.comp(c),
                                                    static_cast<int>(group),
                                                    &ce, error))
                            return false;
                        out.comps.push_back(ce);
                    }
                    values_[result_id] = out;
                    return true;
                }
                Emitted e;
                if (!subgroup_reduce_scalar(op, rt, value,
                                            static_cast<int>(group), &e,
                                            error))
                    return false;
                values_[result_id] = e;
                return true;
            }
            default:
                return fail(error, "unsupported subgroup operation opcode " +
                                       std::to_string(op));
        }
    }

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
        if (p.pointer_aggregate)
            return fail(error,
                        "loading a whole pointer-containing aggregate "
                        "variable is not supported; index its pointer leaves");
        if (rt->kind == Type::Pointer) {
            if (!validate_pointer_value_type(result_type,
                                             "OpLoad pointer value", error))
                return false;
            if (p.pointer_leaf) {
                const Type* lpt = type_of(result_type);
                if (!lpt || lpt->kind != Type::Pointer ||
                    p.ptr_storage_class != lpt->width ||
                    p.ptr_pointee_type != lpt->elem)
                    return fail(error,
                                "OpLoad pointer type does not match the "
                                "pointer aggregate leaf type");
                std::string addr, base, end, wg;
                if (!load_pointer_leaf_components(
                        p, &addr, &base, &end, &wg, error))
                    return false;
                Ptr np;
                if (!pointer_from_components(result_type, addr, base, end, wg,
                                              &np, error))
                    return false;
                ptrs_[result_id] = np;
                if (lpt->width == StoragePhysicalStorageBuffer) {
                    Emitted e;
                    e.ty = "i64";
                    e.uniform = false;
                    e.text = addr;
                    values_[result_id] = e;
                }
                return true;
            }
            if (p.pointer_var) {
                const Type* pv = type_of(p.cur_type);
                if (!pv || pv->kind != Type::Pointer)
                    return fail(error,
                                "pointer variable has a non-pointer pointee "
                                "type");
                if (pv->width != rt->width || pv->elem != rt->elem)
                    return fail(error,
                                "OpLoad pointer type does not match the "
                                "pointer variable element type");
                Ptr np;
                if (rt->width == StorageStorageBuffer) {
                    if (p.pv_addr_slot.empty())
                        return fail(error,
                                    "StorageBuffer pointer variable has no "
                                    "address slot");
                    std::string addr = tmp_expr(
                        "load i64, ptr " + p.pv_addr_slot + ", align 8");
                    std::string base, end;
                    if (opts_.robust_buffer_access) {
                        if (p.pv_base_slot.empty() || p.pv_end_slot.empty())
                            return fail(error,
                                        "StorageBuffer pointer variable is "
                                        "missing its robust range slots");
                        base = tmp_expr("load i64, ptr " + p.pv_base_slot +
                                        ", align 8");
                        end = tmp_expr("load i64, ptr " + p.pv_end_slot +
                                       ", align 8");
                    }
                    if (!pointer_from_components(result_type, addr, base, end,
                                                 "", &np, error))
                        return false;
                } else if (rt->width == StorageWorkgroup) {
                    if (p.pv_wg_slot.empty())
                        return fail(error,
                                    "Workgroup pointer variable has no "
                                    "offset slot");
                    const std::string wg = tmp_expr(
                        "load i32, ptr " + p.pv_wg_slot + ", align 4");
                    if (!pointer_from_components(result_type, "", "", "", wg,
                                                 &np, error))
                        return false;
                } else if (rt->width == StoragePhysicalStorageBuffer) {
                    if (p.pv_addr_slot.empty())
                        return fail(error,
                                    "PhysicalStorageBuffer pointer variable "
                                    "has no address slot");
                    const std::string addr = tmp_expr(
                        "load i64, ptr " + p.pv_addr_slot + ", align 8");
                    if (!pointer_from_components(result_type, addr, "", "", "",
                                                 &np, error))
                        return false;
                    Emitted e;
                    e.ty = "i64";
                    e.uniform = false;
                    e.text = addr;
                    values_[result_id] = e;
                } else {
                    return fail(error,
                                "pointer variable storage class " +
                                    std::to_string(rt->width) +
                                    " is not supported");
                }
                ptrs_[result_id] = np;
                return true;
            }
            // Load a PhysicalStorageBuffer pointer value from memory (for
            // example the next-node address in a linked list).  The address is
            // a 64-bit integer in memory; the shader pointer is the same pair.
            // Logical pointer values are only supported through pointer
            // variables (Function/Private pointer storage), not memory.
            if (rt->width != StoragePhysicalStorageBuffer)
                return fail(error,
                            "loading a logical pointer value from non-variable "
                            "memory is not supported");
            if (!p.scalars.empty())
                return fail(error,
                            "pointer loads from aggregate slots are not "
                            "supported");
            Ptr q = p;
            ensure_base(&q);
            flush_ptr(&q);
            if (q.llvm.empty())
                return fail(error, "pointer load from a pointer with no base");
            Emitted e;
            e.ty = "i64";
            e.uniform = false;
            e.text = tmp_expr("load i64, ptr " + q.llvm + ", align 8");
            Ptr np;
            np.space = Ptr::Space::Physical;
            np.storage = StoragePhysicalStorageBuffer;
            np.cur_type = rt->elem;
            np.val_addr = e.text;
            np.pointer_value_ready = true;
            np.llvm = tmp_expr("inttoptr i64 " + e.text + " to ptr");
            ptrs_[result_id] = np;
            uses_bda_ = true;
            values_[result_id] = e;
            return true;
        }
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
            const Type* img = rt->kind == Type::Image
                                  ? rt
                                  : type_of(rt->elem);
            bool sampled_int = false, sampled_signed = false;
            if (!sampled_type_info(img, &sampled_int, &sampled_signed,
                                   "OpLoad of a sampled image", error))
                return false;
            Emitted e;
            e.sampled_image = true;
            e.image_only = rt->kind == Type::Image;
            e.sampled_int = sampled_int;
            e.sampled_signed = sampled_signed;
            e.sampled_arrayed = img && img->image_arrayed != 0;
            e.sampled_cube = img && img->image_dim == 3;
            e.sampled_volume = img && img->image_dim == 2;
            e.sampled_1d = img && img->image_dim == 0;
            e.sampled_subpass = img && img->image_dim == 6;
            e.tex_desc = p.tex_desc;
            e.uniform = true;
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::TexelBuffer) {
            Emitted e;
            if (p.texel_uniform) {
                if (rt->kind != Type::SampledImage && rt->kind != Type::Image)
                    return fail(error,
                                "OpLoad of a uniform texel buffer must "
                                "produce an image/sampled-image type");
                const Type* img =
                    rt->kind == Type::Image ? rt : type_of(rt->elem);
                bool sampled_int = false, sampled_signed = false;
                if (!sampled_type_info(img, &sampled_int, &sampled_signed,
                                       "OpLoad of a uniform texel buffer",
                                       error))
                    return false;
                e.sampled_image = true;
                e.image_only = true;
                e.sampled_int = sampled_int;
                e.sampled_signed = sampled_signed;
                e.sampled_arrayed = false;
                e.sampled_cube = false;
                e.sampled_volume = false;
                e.sampled_subpass = false;
            } else {
                if (rt->kind != Type::Image)
                    return fail(error,
                                "OpLoad of a storage texel buffer must "
                                "produce an image type");
            }
            e.storage_image = true;
            e.texel_buffer = true;
            e.uniform_texel = p.texel_uniform;
            e.storage_1d = false;
            e.storage_arrayed = false;
            e.storage_desc = p.storage_desc;
            e.storage_array = p.storage_array;
            e.storage_array_count = p.storage_array_count;
            e.storage_array_index = p.storage_array_index;
            e.storage_format = p.storage_format;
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
            e.storage_1d = rt->image_dim == 0;
            e.storage_arrayed = rt->image_arrayed != 0;
            e.storage_desc = p.storage_desc;
            e.storage_array = p.storage_array;
            e.storage_array_count = p.storage_array_count;
            e.storage_array_index = p.storage_array_index;
            e.storage_format = p.storage_format;
            e.uniform = true;
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::Push) {
            if (p.push_dyn.empty()) {
                Emitted e;
                if (!load_push_value(p, result_type, p.const_offset, &e,
                                     error))
                    return false;
                values_[result_id] = e;
                return true;
            }
            // AISA LDC has only an immediate offset.  Expand the bounded
            // cartesian product of dynamic index terms into constant-offset
            // loads and select the result with the runtime index(es).
            size_t combos = 1;
            for (const Ptr::PushDynTerm& term : p.push_dyn) {
                if (term.count == 0 || term.count > 4096 ||
                    combos > 4096 / term.count)
                    return fail(error,
                                "dynamic push-constant index expansion "
                                "exceeds 4096 candidates");
                combos *= term.count;
            }
            Emitted acc;
            bool have_acc = false;
            for (size_t linear = 0; linear < combos; ++linear) {
                size_t rem = linear;
                int64_t extra = 0;
                std::string cond;
                bool baseline = true;
                for (const Ptr::PushDynTerm& term : p.push_dyn) {
                    const uint32_t k =
                        static_cast<uint32_t>(rem % term.count);
                    rem /= term.count;
                    extra += static_cast<int64_t>(k) * term.stride;
                    if (k != 0) baseline = false;
                    const std::string eq = tmp_expr(
                        "icmp eq i32 " + term.index + ", " +
                        std::to_string(k));
                    cond = cond.empty()
                               ? eq
                               : tmp_expr("and i1 " + cond + ", " + eq);
                }
                Emitted cand;
                if (!load_push_value(p, result_type,
                                     p.const_offset + extra, &cand, error))
                    return false;
                if (baseline) {
                    acc = cand;
                    have_acc = true;
                } else {
                    Emitted sel;
                    if (!select_emitted_value(cond, cand, acc, &sel, error))
                        return false;
                    acc = sel;
                }
            }
            if (!have_acc)
                return fail(error,
                            "dynamic push-constant load produced no values");
            values_[result_id] = acc;
            return true;
        }
        if (p.space == Ptr::Space::InlineUniform) {
            // Vulkan 1.3 inline uniform block: data is already in the kernel
            // constant bank; constant-indexed reads lower to LDC.
            if (!p.dyn.empty())
                return fail(error,
                            "dynamic indexing into an inline uniform block "
                            "is not supported");
            if (rt->kind == Type::Matrix) {
                Emitted e;
                if (!load_matrix(p, result_type, &e, error)) return false;
                values_[result_id] = e;
                return true;
            }
            if (rt->kind == Type::Vector) {
                Emitted v;
                v.ty = llvm_scalar(*type_of(rt->elem));
                const int64_t stride =
                    static_cast<int64_t>(size_bytes(rt->elem));
                if (stride <= 0)
                    return fail(error,
                                "inline uniform block vector element has "
                                "an unknown size");
                for (uint32_t c = 0; c < rt->count; ++c) {
                    Emitted ce;
                    if (!load_inline_scalar(rt->elem, p,
                                            p.const_offset + stride * c, &ce,
                                            error))
                        return false;
                    v.comps.push_back(ce);
                }
                values_[result_id] = v;
                return true;
            }
            Emitted e;
            if (!load_inline_scalar(result_type, p, p.const_offset, &e,
                                    error))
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
            if (p.builtin == BuiltInDeviceIndex) {
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error,
                                "DeviceIndex must load as a 32-bit integer");
                // Single-physical-device group: the index is always device 0.
                Emitted e;
                e.ty = "i32";
                e.uniform = true;
                e.integer_constant = true;
                e.integer = 0;
                e.text = "0";
                values_[result_id] = e;
                return true;
            }
            if (p.builtin == BuiltInHelperInvocation) {
                if (rt->kind != Type::Bool)
                    return fail(error,
                                "HelperInvocation must load as a boolean");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = helper_state_query();
                values_[result_id] = e;
                return true;
            }
            if (p.builtin == BuiltInSubgroupSize ||
                p.builtin == BuiltInSubgroupMaxSize ||
                p.builtin == BuiltInNumSubgroups) {
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error, "subgroup builtin must load as i32");
                if (p.builtin == BuiltInNumSubgroups) {
                    Emitted e;
                    if (!emit_temp("i32", "call i32 @aurora.num_subgroups()",
                                   true, &e))
                        return false;
                    values_[result_id] = e;
                    return true;
                }
                Emitted e;
                e.ty = "i32";
                e.uniform = true;
                e.integer_constant = true;
                e.integer = 32;
                e.text = "32";
                values_[result_id] = e;
                return true;
            }
            if (p.builtin == BuiltInSubgroupId ||
                p.builtin == BuiltInSubgroupLocalInvocationId) {
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error, "subgroup builtin must load as i32");
                if (p.builtin == BuiltInSubgroupLocalInvocationId) {
                    Emitted e;
                    e.ty = "i32";
                    e.uniform = false;
                    e.text = subgroup_local_id_expr();
                    values_[result_id] = e;
                    return true;
                }
                Emitted e;
                if (!emit_temp("i32",
                               "call i32 @aurora.subgroup_id()", false,
                               &e))
                    return false;
                values_[result_id] = e;
                return true;
            }
            if (is_subgroup_mask_builtin(p.builtin)) {
                if (rt->kind == Type::Vector) {
                    if (rt->count != 4)
                        return fail(error, "subgroup mask builtin must load "
                                           "as uvec4");
                    Emitted out;
                    out.ty = "i32";
                    out.uniform = false;
                    for (uint32_t c = 0; c < 4; ++c) {
                        Emitted ce;
                        if (!subgroup_mask_component(p.builtin, c, &ce, error))
                            return false;
                        out.comps.push_back(ce);
                    }
                    values_[result_id] = out;
                    return true;
                }
                if (rt->kind == Type::Int && rt->width == 32) {
                    Emitted e;
                    if (!subgroup_mask_component(p.builtin, p.component, &e,
                                                 error))
                        return false;
                    values_[result_id] = e;
                    return true;
                }
                return fail(error, "subgroup mask builtin must load as uvec4");
            }
            if (p.builtin == BuiltInDeviceIndex) {
                if (rt->kind != Type::Int || rt->width != 32 ||
                    !rt->is_signed)
                    return fail(error,
                                "DeviceIndex must load as a signed 32-bit "
                                "integer");
                if (p.component != 0)
                    return fail(error, "DeviceIndex is a scalar builtin");
                Emitted e;
                e.ty = "i32";
                e.uniform = true;
                e.integer_constant = true;
                e.integer = 0;
                e.text = "0";
                values_[result_id] = e;
                return true;
            }
            if (p.builtin == BuiltInVertexIndex ||
                p.builtin == BuiltInInstanceIndex ||
                p.builtin == BuiltInBaseVertex ||
                p.builtin == BuiltInBaseInstance ||
                p.builtin == BuiltInDrawIndex) {
                const char* bname =
                    p.builtin == BuiltInVertexIndex
                        ? "VertexIndex"
                        : (p.builtin == BuiltInInstanceIndex
                               ? "InstanceIndex"
                               : (p.builtin == BuiltInBaseVertex
                                      ? "BaseVertex"
                                      : (p.builtin == BuiltInBaseInstance
                                             ? "BaseInstance"
                                             : "DrawIndex")));
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error,
                                std::string(bname) +
                                    " must load as a 32-bit integer");
                if (p.component != 0)
                    return fail(error,
                                std::string(bname) + " is a scalar builtin");
                std::string fn;
                if (!builtin_fn(p.builtin, 0, &fn, error)) return false;
                Emitted e;
                if (!emit_temp("i32", "call i32 @" + fn + "()", false, &e))
                    return false;
                values_[result_id] = e;
                return true;
            }
            if (p.builtin == BuiltInPrimitiveId) {
                if (rt->kind != Type::Int || rt->width != 32 ||
                    !rt->is_signed)
                    return fail(error,
                                "PrimitiveId must load as a signed 32-bit "
                                "integer");
                if (p.component != 0)
                    return fail(error, "PrimitiveId is a scalar builtin");
                const std::string sp = tmp_expr(
                    "call ptr @aurora.stage_in(i32 " +
                    std::to_string(primitive_id_offset_) + ")");
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = tmp_expr("load i32, ptr " + sp + ", align 4");
                values_[result_id] = e;
                return true;
            }
            if (p.builtin == BuiltInSampleId) {
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error, "SampleId must load as i32");
                const std::string sp = tmp_expr(
                    "call ptr @aurora.stage_in(i32 " +
                    std::to_string(sample_builtins_offset_) + ")");
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = tmp_expr("load i32, ptr " + sp + ", align 4");
                values_[result_id] = e;
                return true;
            }
            if (p.builtin == BuiltInSamplePosition) {
                auto pos_component = [&](uint32_t c, Emitted* out) -> bool {
                    if (c > 1)
                        return fail(error,
                                    "SamplePosition component out of range");
                    const std::string sp = tmp_expr(
                        "call ptr @aurora.stage_in(i32 " +
                        std::to_string(sample_builtins_offset_ + 4 + 4 * c) +
                        ")");
                    out->ty = "float";
                    out->uniform = false;
                    out->text = tmp_expr("load float, ptr " + sp +
                                         ", align 4");
                    return true;
                };
                if (rt->kind == Type::Vector) {
                    if (rt->count != 2)
                        return fail(error,
                                    "SamplePosition must be a two-component "
                                    "vector");
                    Emitted v;
                    v.ty = "float";
                    v.uniform = false;
                    for (uint32_t c = 0; c < rt->count; ++c) {
                        Emitted ce;
                        if (!pos_component(c, &ce)) return false;
                        v.comps.push_back(ce);
                    }
                    values_[result_id] = v;
                    return true;
                }
                Emitted e;
                if (!pos_component(p.component, &e)) return false;
                values_[result_id] = e;
                return true;
            }
            if (p.builtin == BuiltInSampleMask) {
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error,
                                "SampleMaskIn must load as a 32-bit int");
                const std::string sp = tmp_expr(
                    "call ptr @aurora.stage_in(i32 " +
                    std::to_string(sample_builtins_offset_ + 12) + ")");
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = tmp_expr("load i32, ptr " + sp + ", align 4");
                values_[result_id] = e;
                return true;
            }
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
        if (rt->kind == Type::Vector &&
            (p.space == Ptr::Space::Storage ||
             p.space == Ptr::Space::Physical) &&
            !p.matrix_row_major &&
            !opts_.robust_buffer_access2) {
            const Type* et = type_of(rt->elem);
            const bool i32 = et && et->kind == Type::Int && et->width == 32;
            const bool f32 = et && et->kind == Type::Float && et->width == 32;
            // Scalar/std430 layouts can place a vec4 at any 4-byte-aligned
            // offset.  The 128-bit LDG.128 lowering requires natural 16-byte
            // alignment; fall through to the per-component scalar path when
            // the pointer is not 16-byte aligned (the generic vector path
            // below loads each component at its exact byte offset).
            if (rt->count == 4 && (i32 || f32) &&
                !opts_.robust_buffer_access2 && p.const_offset % 16 == 0 &&
                p.aligned16) {
                Ptr q = p;
                ensure_base(&q);
                flush_ptr(&q);
                if (q.llvm.empty())
                    return fail(error,
                                "128-bit vector load from a pointer with no "
                                "base");
                std::string load_ptr;
                std::string guard_ok;
                if (!robust_guard_ptr(q, 16, false, &load_ptr, &guard_ok))
                    return false;
                const std::string vty = f32 ? "<4 x float>" : "<4 x i32>";
                const std::string vec = tmp_expr(
                    "load " + vty + ", ptr " + load_ptr + ", align 16");
                Emitted v;
                v.ty = llvm_scalar(*et);
                v.uniform = false;
                v.gx = Emitted::kZeroGrad;
                v.gy = Emitted::kZeroGrad;
                for (uint32_t c = 0; c < 4; ++c) {
                    Emitted ce;
                    ce.ty = v.ty;
                    ce.uniform = false;
                    ce.text = tmp_expr("extractelement " + vty + " " + vec +
                                       ", i64 " + std::to_string(c));
                    v.comps.push_back(ce);
                }
                values_[result_id] = v;
                return true;
            }
        }
        if (rt->kind == Type::Matrix) {
            Emitted e;
            if (!load_matrix(p, result_type, &e, error)) return false;
            values_[result_id] = e;
            return true;
        }
        if (rt->kind == Type::Vector) {
            Emitted v;
            v.ty = llvm_scalar(*type_of(rt->elem));
            if (!p.scalars.empty()) {
                for (uint32_t c = 0; c < rt->count; ++c) {
                    Emitted ce;
                    if (!load_slot(p, p.scalar_element + c, rt->elem, &ce,
                                   error))
                        return false;
                    v.comps.push_back(ce);
                }
                values_[result_id] = v;
                return true;
            }
            const uint32_t comp_stride =
                (p.matrix_row_major && p.matrix_stride != 0)
                    ? p.matrix_stride
                    : size_bytes(rt->elem);
            for (uint32_t c = 0; c < rt->count; ++c) {
                Ptr q = p;
                q.const_offset += static_cast<int64_t>(c) * comp_stride;
                Emitted ce;
                if (!load_scalar(q, rt->elem, &ce, error)) return false;
                v.comps.push_back(ce);
                v.uniform = v.uniform && ce.uniform;
            }
            values_[result_id] = v;
            return true;
        }
        if (!p.scalars.empty()) {
            if (p.dynamic_scalar) {
                if (p.dynamic_count == 0 ||
                    p.dynamic_base + p.dynamic_count > p.scalars.size())
                    return fail(error,
                                "dynamic vector load range is out of bounds");
                Emitted cur;
                if (!load_slot(p, p.dynamic_base, result_type, &cur, error))
                    return false;
                for (uint32_t k = 1; k < p.dynamic_count; ++k) {
                    Emitted part;
                    if (!load_slot(p, p.dynamic_base + k, result_type, &part,
                                   error))
                        return false;
                    const std::string eq = tmp_expr(
                        "icmp eq i32 " + p.dynamic_index + ", " +
                        std::to_string(k));
                    Emitted sel;
                    sel.ty = cur.ty;
                    sel.uniform = false;
                    sel.text = tmp_expr("select i1 " + eq + ", " + part.ty +
                                        " " + part.text + ", " + cur.ty +
                                        " " + cur.text);
                    cur = sel;
                }
                values_[result_id] = cur;
                return true;
            }
            Emitted e;
            if (!load_slot(p, p.scalar_element, result_type, &e, error))
                return false;
            values_[result_id] = e;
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
        if (t->kind == Type::Float && t->width == 32) {
            note_push_access(offset, 4);
            return emit_temp("float",
                             "call float @aurora.push_f32(i32 " +
                                 std::to_string(offset) + ")",
                             true, out);
        }
        if (t->kind == Type::Int && t->width == 32) {
            note_push_access(offset, 4);
            return emit_temp("i32",
                             "call i32 @aurora.push_i32(i32 " +
                                 std::to_string(offset) + ")",
                             true, out);
        }
        if ((t->kind == Type::Int && (t->width == 8 || t->width == 16)) ||
            (t->kind == Type::Float && t->width == 16)) {
            // Batch-15 R3: 8/16-bit storage push constants.  The push constant
            // bank is addressed in aligned 32-bit words; narrow members are
            // extracted from their containing word by exact shift/truncation
            // (integers normalize back to sign/zero-extended i32, binary16
            // stays raw i16 bits matching the rest of the compiler).
            if (offset < 0)
                return fail(error, "push constant offset is negative");
            const int64_t aligned = offset & ~int64_t(3);
            note_push_access(aligned, 4);
            const uint32_t shift =
                static_cast<uint32_t>((offset & 3) * 8);
            const std::string word = tmp_expr(
                "call i32 @aurora.push_i32(i32 " +
                std::to_string(aligned) + ")");
            const std::string shifted =
                shift == 0 ? word
                           : tmp_expr("lshr i32 " + word + ", " +
                                      std::to_string(shift));
            if (t->kind == Type::Float) {
                out->ty = "i16";
                out->uniform = true;
                out->text = tmp_expr("trunc i32 " + shifted + " to i16");
                return true;
            }
            const std::string raw_ty = t->width == 8 ? "i8" : "i16";
            const std::string narrow =
                tmp_expr("trunc i32 " + shifted + " to " + raw_ty);
            const std::string ext = t->is_signed ? "sext " : "zext ";
            out->ty = "i32";
            out->uniform = true;
            out->text = tmp_expr(ext + raw_ty + " " + narrow + " to i32");
            return true;
        }
        if (t->kind == Type::Int && t->width == 64) {
            note_push_access(offset, 8);
            const std::string lo = tmp_expr(
                "call i32 @aurora.push_i32(i32 " +
                std::to_string(offset) + ")");
            const std::string hi = tmp_expr(
                "call i32 @aurora.push_i32(i32 " +
                std::to_string(offset + 4) + ")");
            const std::string lo64 = tmp_expr("zext i32 " + lo + " to i64");
            const std::string hi64 = tmp_expr("zext i32 " + hi + " to i64");
            const std::string hshift = tmp_expr("shl i64 " + hi64 + ", 32");
            out->ty = "i64";
            out->uniform = true;
            out->text = tmp_expr("or i64 " + lo64 + ", " + hshift);
            return true;
        }
        return fail(error, "push constants must be 8/16/32/64-bit int or "
                           "16/32-bit float members");
    }

    bool select_emitted_value(const std::string& cond, const Emitted& a,
                              const Emitted& b, Emitted* out,
                              std::string* error) {
        if (a.ty != b.ty || a.matrix != b.matrix ||
            a.is_vector() != b.is_vector())
            return fail(error,
                        "push-constant dynamic select type mismatch");
        if (a.is_matrix() || a.is_vector()) {
            if (a.comps.size() != b.comps.size() || a.rows != b.rows)
                return fail(error,
                            "push-constant dynamic select shape mismatch");
            Emitted r = b;
            r.comps.clear();
            r.uniform = a.uniform && b.uniform;
            for (size_t k = 0; k < b.comps.size(); ++k) {
                Emitted ce;
                if (!select_emitted_value(cond, a.comp(k), b.comp(k), &ce,
                                          error))
                    return false;
                r.comps.push_back(ce);
            }
            *out = r;
            return true;
        }
        Emitted r = b;
        r.uniform = a.uniform && b.uniform;
        r.text = tmp_expr("select i1 " + cond + ", " + a.ty + " " + a.text +
                          ", " + b.ty + " " + b.text);
        *out = r;
        return true;
    }

    // Load a scalar/vector/matrix from a PushConstant pointer at a constant
    // byte offset.  Used both by direct loads and by the bounded expansion of
    // dynamically indexed push constants (AISA LDC offsets are immediate).
    bool load_push_value(const Ptr& p, uint32_t type_id, int64_t offset,
                         Emitted* out, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "push constant has an unknown type");
        if (t->kind == Type::Matrix) {
            Ptr q = p;
            q.const_offset = offset;
            return load_matrix(q, type_id, out, error);
        }
        if (t->kind == Type::Vector) {
            const Type* et = type_of(t->elem);
            if (!et)
                return fail(error,
                            "push-constant vector element has an unknown "
                            "type");
            Emitted v;
            v.ty = llvm_scalar(*et);
            v.uniform = true;
            const uint32_t comp_stride =
                (p.matrix_row_major && p.matrix_stride != 0)
                    ? p.matrix_stride
                    : size_bytes(t->elem);
            if (comp_stride == 0)
                return fail(error,
                            "push-constant vector element has an unknown "
                            "size");
            for (uint32_t c = 0; c < t->count; ++c) {
                Emitted ce;
                if (!load_push_scalar(t->elem,
                                      offset + static_cast<int64_t>(c) *
                                                   comp_stride,
                                      &ce, error))
                    return false;
                v.comps.push_back(ce);
                v.uniform = v.uniform && ce.uniform;
            }
            *out = v;
            return true;
        }
        return load_push_scalar(type_id, offset, out, error);
    }

    // Load a scalar from a Vulkan inline uniform block's constant-bank data.
    // `off` is relative to the block start; the block capacity is the
    // layout's descriptorCount in bytes.  Only constant-indexed reads are
    // possible because AISA LDC carries an immediate constant-bank offset.
    bool load_inline_scalar(uint32_t type_id, const Ptr& p, int64_t off,
                            Emitted* out, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "inline uniform block member has an "
                                   "unknown type");
        uint32_t need = 0;
        if (t->kind == Type::Bool) {
            need = 4;
        } else if (t->kind == Type::Int || t->kind == Type::Float) {
            if (t->width != 8 && t->width != 16 && t->width != 32 &&
                t->width != 64)
                return fail(error,
                            "inline uniform block members must be 8/16/32/"
                            "64-bit int or 16/32-bit float");
            need = t->width / 8;
        } else {
            return fail(error,
                        "inline uniform block load of a non-scalar member");
        }
        if (off < 0 ||
            static_cast<uint64_t>(off) + need > p.inline_capacity)
            return fail(error,
                        "inline uniform block access at byte offset " +
                            std::to_string(off) + " (+" +
                            std::to_string(need) +
                            ") exceeds the layout descriptorCount " +
                            std::to_string(p.inline_capacity) + " bytes");
        const uint64_t abs = static_cast<uint64_t>(p.inline_base) +
                             static_cast<uint64_t>(off);
        if (t->kind == Type::Int && t->width == 32) {
            if ((off & 3) != 0)
                return fail(error,
                            "inline uniform block 32-bit member is not "
                            "4-byte aligned");
            return emit_temp("i32",
                             "call i32 @aurora.inline_i32(i32 " +
                                 std::to_string(abs) + ")",
                             true, out);
        }
        if (t->kind == Type::Float && t->width == 32) {
            if ((off & 3) != 0)
                return fail(error,
                            "inline uniform block 32-bit float member is not "
                            "4-byte aligned");
            return emit_temp("float",
                             "call float @aurora.inline_f32(i32 " +
                                 std::to_string(abs) + ")",
                             true, out);
        }
        if (t->kind == Type::Bool) {
            if ((off & 3) != 0)
                return fail(error,
                            "inline uniform block bool member is not "
                            "4-byte aligned");
            const std::string word = tmp_expr(
                "call i32 @aurora.inline_i32(i32 " +
                std::to_string(abs) + ")");
            out->ty = "i1";
            out->uniform = true;
            out->text = tmp_expr("icmp ne i32 " + word + ", 0");
            return true;
        }
        if (t->kind == Type::Int && t->width == 64) {
            if ((off & 7) != 0)
                return fail(error,
                            "inline uniform block 64-bit member is not "
                            "8-byte aligned");
            const std::string lo = tmp_expr(
                "call i32 @aurora.inline_i32(i32 " +
                std::to_string(abs) + ")");
            const std::string hi = tmp_expr(
                "call i32 @aurora.inline_i32(i32 " +
                std::to_string(abs + 4) + ")");
            const std::string lo64 = tmp_expr("zext i32 " + lo + " to i64");
            const std::string hi64 = tmp_expr("zext i32 " + hi + " to i64");
            const std::string hshift = tmp_expr("shl i64 " + hi64 + ", 32");
            out->ty = "i64";
            out->uniform = true;
            out->text = tmp_expr("or i64 " + lo64 + ", " + hshift);
            return true;
        }
        // 8/16-bit integers and binary16 floats are extracted from the
        // containing aligned 32-bit constant-bank word.
        const uint64_t word_abs = abs & ~uint64_t{3};
        const uint32_t shift = static_cast<uint32_t>((abs & 3) * 8);
        if (word_abs + 4 > p.inline_base + p.inline_capacity)
            return fail(error,
                        "inline uniform block narrow member crosses the "
                        "binding capacity");
        const std::string word = tmp_expr(
            "call i32 @aurora.inline_i32(i32 " +
            std::to_string(word_abs) + ")");
        const std::string shifted =
            shift == 0 ? word
                       : tmp_expr("lshr i32 " + word + ", " +
                                  std::to_string(shift));
        if (t->kind == Type::Float && t->width == 16) {
            out->ty = "i16";
            out->uniform = true;
            out->text = tmp_expr("trunc i32 " + shifted + " to i16");
            return true;
        }
        const std::string raw_ty = t->width == 8 ? "i8" : "i16";
        const std::string narrow =
            tmp_expr("trunc i32 " + shifted + " to " + raw_ty);
        const std::string ext = t->is_signed ? "sext " : "zext ";
        out->ty = "i32";
        out->uniform = true;
        out->text = tmp_expr(ext + raw_ty + " " + narrow + " to i32");
        return true;
    }

    // G5.4 robust buffer access: select a valid scratch pointer when the
    // descriptor-relative byte range [offset, offset + size) is outside the
    // descriptor range (or the descriptor is null).  Loads select the
    // zero-filled load scratch; stores/atomics select the discard scratch.
    bool robust_guard_ptr(const Ptr& q, uint32_t size, bool store,
                          std::string* out_ptr, std::string* out_ok) {
        *out_ptr = q.llvm;
        out_ok->clear();
        if (!opts_.robust_buffer_access ||
            q.space != Ptr::Space::Storage)
            return true;
        std::string off, range;
        if (q.origin_var != 0) {
            auto sit = buffer_slots_.find(q.origin_var);
            if (sit == buffer_slots_.end()) return true;
            const std::string basep = tmp_expr(
                "call ptr @aurora.buffer(i32 " +
                std::to_string(sit->second) + ")");
            const std::string base64 =
                tmp_expr("ptrtoint ptr " + basep + " to i64");
            const std::string addr = q.val_addr.empty()
                                         ? tmp_expr("ptrtoint ptr " + q.llvm +
                                                    " to i64")
                                         : q.val_addr;
            off = tmp_expr("sub i64 " + addr + ", " + base64);
            range = tmp_expr("call i64 @aurora.buffer_range(i32 " +
                             std::to_string(sit->second) + ")");
        } else {
            if (q.base_llvm.empty() || q.range_llvm.empty()) return true;
            off = q.offset_expr.empty() ? "0" : q.offset_expr;
            range = q.range_llvm;
        }
        const std::string in_range =
            tmp_expr("icmp ule i64 " + off + ", " + range);
        const std::string rem =
            tmp_expr("sub i64 " + range + ", " + off);
        const std::string fits =
            tmp_expr("icmp uge i64 " + rem + ", " + std::to_string(size));
        const std::string ok = tmp_expr("and i1 " + in_range + ", " + fits);
        const std::string safe = tmp_expr(
            std::string("call ptr ") +
            (store ? "@aurora.null_store_ptr()" : "@aurora.null_load_ptr()"));
        *out_ptr = tmp_expr("select i1 " + ok + ", ptr " + q.llvm +
                            ", ptr " + safe);
        *out_ok = ok;
        return true;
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
        std::string load_ptr;
        std::string guard_ok;
        if (!robust_guard_ptr(q, static_cast<uint32_t>(size_bytes(type_id)),
                              false, &load_ptr, &guard_ok))
            return false;
        const std::string name = new_tmp();
        if (t->kind == Type::Int && t->width < 32) {
            const std::string raw_ty = llvm_scalar(*t);
            os_ << "  " << name << " = load " << raw_ty << ", ptr " << load_ptr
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
            os_ << "  " << name << " = load i16, ptr " << load_ptr
                << ", align 2\n";
        } else {
            os_ << "  " << name << " = load " << irty << ", ptr " << load_ptr
                << ", align " << align_of(irty) << "\n";
        }
        Emitted e;
        e.ty = irty;
        e.uniform = p.space == Ptr::Space::Push;
        e.text = name;
        // G6.2d: remember the fragment input location/component of a direct
        // float load.  Vector loads arrive here per component with
        // const_offset = 4*component; scalar component access chains do too.
        const Type* dt = type_of(type_id);
        if (q.space == Ptr::Space::StageIn && p.location >= 0 &&
            dt && dt->kind == Type::Float && dt->width == 32 &&
            p.const_offset >= 0 && p.const_offset < 16 &&
            (p.const_offset % 4) == 0) {
            e.deriv_loc = p.location;
            e.deriv_comp = static_cast<uint32_t>(p.const_offset / 4);
            if (flat_input_locations_.count(p.location)) {
                // Flat fragment inputs are constant per primitive: their
                // interpolated derivative is zero for implicit-LOD sampling.
                // Keep deriv_uses_flat so explicit dFdx/dFdy/fwidth still
                // reject loudly.
                e.deriv_uses_flat = true;
                e.gx = Emitted::kZeroGrad;
                e.gy = Emitted::kZeroGrad;
            }
        }
        if (q.space == Ptr::Space::Function && dt && dt->kind == Type::Float &&
            dt->width == 32 && !q.llvm.empty()) {
            auto it = slot_deriv_.find(q.llvm);
            if (it != slot_deriv_.end() && it->second.valid) {
                const SlotDeriv& m = it->second;
                if (m.zero) {
                    e.gx = Emitted::kZeroGrad;
                    e.gy = Emitted::kZeroGrad;
                    e.deriv_uses_flat = m.flat;
                    e.deriv_loc = -1;
                } else if (m.loc >= 0) {
                    e.deriv_loc = m.loc;
                    e.deriv_comp = m.comp;
                    e.deriv_uses_flat = m.flat;
                }
            }
        }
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
        if (p.pointer_aggregate)
            return fail(error,
                        "storing a whole pointer-containing aggregate "
                        "variable is not supported; index its pointer leaves");
        if (p.pointer_leaf) {
            const Type* lpt = type_of(p.cur_type);
            if (!lpt || lpt->kind != Type::Pointer)
                return fail(error,
                            "pointer aggregate leaf has a non-pointer type");
            if (!validate_pointer_value_type(
                    p.cur_type, "OpStore pointer aggregate leaf", error))
                return false;
            std::string addr, base, end, wg;
            if (!pointer_value_components(value_id, p.cur_type, &addr, &base,
                                          &end, &wg, error))
                return false;
            return store_pointer_leaf_components(p, addr, base, end, wg,
                                                 error);
        }
        if (p.pointer_var) {
            const Type* st = type_of(p.cur_type);
            if (!st || st->kind != Type::Pointer)
                return fail(error,
                            "pointer variable has a non-pointer element type");
            if (!validate_pointer_value_type(p.cur_type,
                                             "OpStore pointer value", error))
                return false;
            std::string addr, base, end, wg;
            if (!pointer_value_components(value_id, p.cur_type, &addr, &base,
                                          &end, &wg, error))
                return false;
            return store_pointer_var_slots(p, addr, base, end, wg, error);
        }
        const Type* whole_st = type_of(p.cur_type);
        if (whole_st && whole_st->kind == Type::Array &&
            !p.scalars.empty() && p.dyn_index.empty() &&
            p.scalar_element == 0) {
            std::vector<Emitted> vals;
            if (constants_.count(value_id) != 0) {
                if (!flatten_constant_scalars(value_id, &vals, error))
                    return false;
            } else {
                Emitted av;
                if (!operand(value_id, &av, error)) return false;
                if (!av.is_array())
                    return fail(error,
                                "non-constant whole-array store is not "
                                "supported");
                vals = av.comps;
            }
            if (vals.size() != p.scalars.size())
                return fail(error,
                            "whole-array store initializer size mismatch");
            const Type* est = scalar_of(whole_st);
            const std::string sty = est ? promoted_ty(*est) : "";
            if (sty.empty() || sty == "ptr")
                return fail(error,
                            "unsupported private/function array element type");
            for (size_t k = 0; k < vals.size(); ++k) {
                if (vals[k].ty != sty)
                    return fail(error,
                                "whole-array store initializer type mismatch");
                emit_line("store " + sty + " " + vals[k].text + ", ptr " +
                          p.scalars[k] + ", align " +
                          std::to_string(align_of(sty)));
            }
            return true;
        }
        {
            const Type* pst = type_of(p.cur_type);
            if (pst && pst->kind == Type::Pointer) {
                if (pst->width != StoragePhysicalStorageBuffer)
                    return fail(error,
                                "storing a logical pointer value in memory is "
                                "not supported (use a Function/Private pointer "
                                "variable or PhysicalStorageBuffer)");
                if (!validate_pointer_value_type(
                        p.cur_type, "OpStore pointer value", error))
                    return false;
                std::string addr, base, end, wg;
                if (!pointer_value_components(value_id, p.cur_type, &addr,
                                              &base, &end, &wg, error))
                    return false;
                Ptr q = p;
                ensure_base(&q);
                flush_ptr(&q);
                if (q.llvm.empty())
                    return fail(error,
                                "pointer store to a pointer with no base");
                emit_line("store i64 " + addr + ", ptr " + q.llvm +
                          ", align 8");
                return true;
            }
        }
        Emitted v;
        if (!operand(value_id, &v, error)) return false;
        if (p.space == Ptr::Space::Storage ||
            p.space == Ptr::Space::Physical)
            has_storage_side_effects_ = true;
        if (p.space == Ptr::Space::Push ||
            p.space == Ptr::Space::InputBuiltin ||
            p.space == Ptr::Space::InlineUniform)
            return fail(error, "store to a read-only storage class");
        if (p.space == Ptr::Space::Storage &&
            p.storage == StorageUniform)
            return fail(error,
                        "store to a uniform block is not allowed (uniform "
                        "blocks are read-only; use a storage buffer)");
        if (p.helper_aggregate)
            return fail(error,
                        "writes to vector/matrix helper parameters are not "
                        "supported (the caller's aggregate is passed as a "
                        "read-in copy; use out scalars or a buffer pointer)");
        if (p.space == Ptr::Space::Coop) {
            if (!v.coop)
                return fail(error,
                            "store of a non-matrix to a matrix variable");
            emit_line("call void @aurora.coop_copy(i32 " +
                      std::to_string(p.coop_tile) + ", i32 " +
                      std::to_string(v.coop_tile) + ")");
            return true;
        }
        if (v.is_matrix()) {
            const Type* vt = type_of(p.cur_type);
            if (!vt || vt->kind != Type::Matrix)
                return fail(error, "matrix value stored to a non-matrix");
            const uint32_t rows = matrix_rows(p.cur_type);
            const uint32_t cols = matrix_cols(p.cur_type);
            if (v.rows != rows || v.comps.size() != rows * cols)
                return fail(error, "matrix store shape mismatch");
            const Type* ct = type_of(vt->elem);
            if (!ct) return fail(error, "matrix store has a bad column type");
            const uint32_t stride =
                p.matrix_stride ? p.matrix_stride : matrix_stride(p.cur_type);
            if (stride == 0)
                return fail(error, "matrix column stride is unknown");
            const uint32_t elem_size = size_bytes(ct->elem);
            const bool row_major = p.matrix_row_major;
            for (uint32_t c = 0; c < cols; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const int64_t off =
                        row_major
                            ? static_cast<int64_t>(r) * stride +
                                  static_cast<int64_t>(c) * elem_size
                            : static_cast<int64_t>(c) * stride +
                                  static_cast<int64_t>(r) * elem_size;
                    if (!p.scalars.empty()) {
                        if (!store_slot(p, c * rows + r, ct->elem,
                                        v.comp(c * rows + r), error))
                            return false;
                    } else {
                        Ptr q = p;
                        q.const_offset = p.const_offset + off;
                        if (!store_scalar(q, ct->elem,
                                          v.comp(c * rows + r), error))
                            return false;
                    }
                }
            }
            return true;
        }
        if (v.is_vector()) {
            const Type* vt = type_of(p.cur_type);
            if (!vt || vt->kind != Type::Vector)
                return fail(error, "vector value stored to a non-vector");
            if (v.count() != vt->count)
                return fail(error, "vector store width mismatch");
            if ((p.space == Ptr::Space::Storage ||
                 p.space == Ptr::Space::Physical) && vt->count == 4 &&
                !p.matrix_row_major && !opts_.robust_buffer_access2) {
                const Type* et = type_of(vt->elem);
                const bool i32 = et && et->kind == Type::Int &&
                                 et->width == 32;
                const bool f32 = et && et->kind == Type::Float &&
                                 et->width == 32;
                if ((i32 || f32) && !opts_.robust_buffer_access2 &&
                    p.const_offset % 16 == 0 && p.aligned16) {
                    Ptr q = p;
                    ensure_base(&q);
                    flush_ptr(&q);
                    if (q.llvm.empty())
                        return fail(error,
                                    "128-bit vector store to a pointer with no "
                                    "base");
                    std::string store_ptr;
                    std::string guard_ok;
                    if (!robust_guard_ptr(q, 16, true, &store_ptr, &guard_ok))
                        return false;
                    const std::string vty =
                        f32 ? "<4 x float>" : "<4 x i32>";
                    const std::string elem_ty = llvm_scalar(*et);
                    std::string cur = "zeroinitializer";
                    for (uint32_t c = 0; c < 4; ++c) {
                        if (v.comp(c).ty != elem_ty)
                            return fail(error,
                                        "128-bit vector store element type "
                                        "mismatch");
                        cur = tmp_expr("insertelement " + vty + " " + cur +
                                       ", " + elem_ty + " " +
                                       v.comp(c).text + ", i64 " +
                                       std::to_string(c));
                    }
                    emit_line("store " + vty + " " + cur + ", ptr " +
                              store_ptr + ", align 16");
                    return true;
                }
            }
            if (!p.scalars.empty()) {
                for (uint32_t c = 0; c < v.count(); ++c)
                    if (!store_slot(p, p.scalar_element + c, vt->elem,
                                    v.comp(c), error))
                        return false;
                return true;
            }
            const uint32_t comp_stride =
                (p.matrix_row_major && p.matrix_stride != 0)
                    ? p.matrix_stride
                    : size_bytes(vt->elem);
            for (uint32_t c = 0; c < v.count(); ++c) {
                Ptr q = p;
                q.const_offset += static_cast<int64_t>(c) * comp_stride;
                if (!store_scalar(q, vt->elem, v.comp(c), error)) return false;
            }
            return true;
        }
        if (!p.scalars.empty()) {
            if (p.dynamic_scalar) {
                if (p.dynamic_count == 0 ||
                    p.dynamic_base + p.dynamic_count > p.scalars.size())
                    return fail(error,
                                "dynamic vector store range is out of bounds");
                for (uint32_t k = 0; k < p.dynamic_count; ++k) {
                    Emitted old;
                    if (!load_slot(p, p.dynamic_base + k, p.cur_type, &old,
                                   error))
                        return false;
                    const std::string eq = tmp_expr(
                        "icmp eq i32 " + p.dynamic_index + ", " +
                        std::to_string(k));
                    Emitted sel;
                    sel.ty = old.ty;
                    sel.uniform = false;
                    sel.text = tmp_expr("select i1 " + eq + ", " + v.ty +
                                        " " + v.text + ", " + old.ty + " " +
                                        old.text);
                    if (!store_slot(p, p.dynamic_base + k, p.cur_type, sel,
                                    error))
                        return false;
                }
                return true;
            }
            return store_slot(p, p.scalar_element, p.cur_type, v, error);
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
        std::string store_ptr;
        std::string guard_ok;
        if (!robust_guard_ptr(q, static_cast<uint32_t>(size_bytes(type_id)),
                              true, &store_ptr, &guard_ok))
            return false;
        if (t && t->kind == Type::Bool) {
            std::string lit = v.text;
            if (v.integer_constant) lit = v.integer ? "true" : "false";
            if (v.ty != "i1")
                return fail(error, "bool store from non-i1 value");
            emit_line("store i1 " + lit + ", ptr " + store_ptr + ", align 1");
            return true;
        }
        if (t && t->kind == Type::Int && t->width == 8) {
            const std::string tmp =
                tmp_expr("trunc i32 " + v.text + " to i8");
            emit_line("store i8 " + tmp + ", ptr " + store_ptr + ", align 1");
            return true;
        }
        if (t && t->kind == Type::Int && t->width == 16) {
            const std::string tmp =
                tmp_expr("trunc i32 " + v.text + " to i16");
            emit_line("store i16 " + tmp + ", ptr " + store_ptr + ", align 2");
            return true;
        }
        if (t && t->kind == Type::Float && t->width == 16) {
            emit_line("store i16 " + v.text + ", ptr " + store_ptr +
                      ", align 2");
            return true;
        }
        if (v.ty == "i32" || v.ty == "float" || v.ty == "i64") {
            emit_line("store " + v.ty + " " + v.text + ", ptr " + store_ptr +
                      ", align " + std::to_string(align_of(v.ty)));
            if (q.space == Ptr::Space::Function && v.ty == "float" &&
                !q.llvm.empty()) {
                SlotDeriv m;
                m.flat = v.deriv_uses_flat;
                if (v.gx == Emitted::kZeroGrad && v.gy == Emitted::kZeroGrad) {
                    m.valid = true;
                    m.zero = true;
                } else if (v.deriv_loc >= 0 && v.gx.empty()) {
                    m.valid = true;
                    m.loc = v.deriv_loc;
                    m.comp = v.deriv_comp;
                }
                slot_deriv_[q.llvm] = m;
            }
            return true;
        }
        return fail(error, "unsupported store value type " + v.ty);
    }

    // ----- memory barriers / ordering -------------------------------------
    // SPIR-V memory-barrier scopes map onto the AISA MEMBAR scope bits and the
    // acquire/release/acquire-release/SC order bits.  The default RTL profile
    // conservatively lowers every legal MEMBAR scope to its GPU handshake;
    // the opt-in weak-memory profile implements the local CTA ordering point
    // and real per-order fence bits (docs/03 §3.4b).  Volatile/MakeAvailable/
    // MakeVisible and QueueFamily scopes are rejected loudly.
    bool barrier_scope(uint32_t scope, uint32_t* aisa_scope,
                       std::string* error) {
        switch (scope) {
            case ScopeCrossDevice: *aisa_scope = 2; return true;  // SYS
            case ScopeDevice: *aisa_scope = 1; return true;       // GPU
            case ScopeWorkgroup:
            case ScopeSubgroup:
            case ScopeInvocation: *aisa_scope = 0; return true;   // CTA
            default:
                return fail(error,
                            "memory barrier scope " +
                                std::to_string(scope) +
                                " is not supported (CrossDevice, Device, "
                                "Workgroup, Subgroup and Invocation only; "
                                "QueueFamily and unknown scopes are "
                                "rejected)");
        }
    }

    bool barrier_semantics(uint32_t sem, uint32_t* order,
                           bool* emit_fence, std::string* error) {
        const uint32_t allowed_classes =
            0x40u | 0x80u | 0x100u | 0x200u | 0x400u | 0x800u | 0x1000u;
        if ((sem & ~(kSemanticsOrderMask | allowed_classes)) != 0)
            return fail(error,
                        "memory-barrier semantics " + std::to_string(sem) +
                            " use unsupported flags (Volatile/MakeAvailable/"
                            "MakeVisible are not supported)");
        const uint32_t ord = sem & kSemanticsOrderMask;
        if (ord != 0 && (ord & (ord - 1)) != 0)
            return fail(error,
                        "memory-barrier semantics " + std::to_string(sem) +
                            " set more than one of Acquire/Release/"
                            "AcquireRelease/SequentiallyConsistent");
        if (ord == 0) {
            *order = 1;  // RELAXED / no ordering point
            *emit_fence = false;
            return true;
        }
        *emit_fence = true;
        if (ord == 0x2u) *order = 2;  // ACQ
        else if (ord == 0x4u) *order = 3;  // REL
        else *order = 0;  // ACQ_REL (AcquireRelease or SequentiallyConsistent)
        return true;
    }

    bool barrier_insn(const Insn& ins, std::string* error) {
        if (ins.op == OpMemoryBarrier) {
            if (ins.args.size() < 2)
                return fail(error, "malformed OpMemoryBarrier");
            uint32_t scope = 0, sem = 0, aisa_scope = 0, order = 0;
            bool emit_fence = false;
            if (!constant_u32(ins.args[0], &scope) ||
                !constant_u32(ins.args[1], &sem))
                return fail(error,
                            "OpMemoryBarrier scope/semantics must be "
                            "constants");
            if (!barrier_scope(scope, &aisa_scope, error)) return false;
            if (!barrier_semantics(sem, &order, &emit_fence, error))
                return false;
            if (emit_fence) {
                emit_line("call void @aurora.memory_barrier(i32 " +
                          std::to_string(aisa_scope) + ", i32 " +
                          std::to_string(order) + ")");
            }
            return true;
        }
        // OpControlBarrier: execution scope, memory scope, memory semantics.
        if (ins.args.size() < 3)
            return fail(error, "malformed OpControlBarrier");
        uint32_t exec_scope = 0, mem_scope = 0, sem = 0;
        if (!constant_u32(ins.args[0], &exec_scope) ||
            !constant_u32(ins.args[1], &mem_scope) ||
            !constant_u32(ins.args[2], &sem))
            return fail(error,
                        "OpControlBarrier scope/semantics must be constants");
        if (exec_scope != ScopeWorkgroup && exec_scope != ScopeSubgroup)
            return fail(error,
                        "OpControlBarrier execution scope " +
                            std::to_string(exec_scope) +
                            " is not supported (Workgroup and Subgroup are "
                            "the bounded compute control-barrier scopes)");
        uint32_t aisa_scope = 0, order = 0;
        bool emit_fence = false;
        if (!barrier_scope(mem_scope, &aisa_scope, error)) return false;
        if (!barrier_semantics(sem, &order, &emit_fence, error)) return false;
        if (emit_fence) {
            emit_line("call void @aurora.memory_barrier(i32 " +
                      std::to_string(aisa_scope) + ", i32 " +
                      std::to_string(order) + ")");
        }
        // A wave32 subgroup is one lockstep warp on both backends, so a
        // subgroup execution barrier needs no cross-warp rendezvous; the
        // memory ordering above is still emitted.  Workgroup scope uses the
        // real workgroup barrier.
        if (exec_scope == ScopeWorkgroup)
            emit_line("call void @aurora.barrier()");
        return true;
    }

    // ----- integer atomics -------------------------------------------------
    //
    // StorageBuffer and Workgroup pointers are lowered to the AISA
    // ATOM/ATOMS words (sequentially consistent at device scope).  All eight
    // integer selectors are supported for 32-bit and 64-bit widths; the
    // 64-bit forms pass a signedness flag for MIN/MAX so `.S64`/unsigned
    // semantics match the reference emulator and RTL.  Bounded
    // PhysicalStorageBuffer atomics use the same words with the compiler
    // range/alignment guard.  AtomicLoad/Store lower to aligned guarded
    // loads/stores with acquire/release/SC semantics validated; sub-word, FP
    // and 16-byte atomics remain rejected loudly.
    bool atomic_extra(const Insn& ins, std::string* error) {
        const uint16_t op = ins.op;
        if (op == OpAtomicCompareExchangeWeak) return atomic(ins, error);
        if (op == OpAtomicFlagTestAndSet || op == OpAtomicFlagClear)
            return fail(error,
                        "SPIR-V atomic flag opcode " + std::to_string(op) +
                            " is not supported (integer RMW, Load and Store "
                            "atomics are implemented)");
        auto check_order = [&](uint32_t sem, bool is_load,
                               std::string* err) -> bool {
            if ((sem & ~kSemanticsOrderMask) != 0)
                return fail(err,
                            "atomic memory semantics " +
                                std::to_string(sem) +
                                " use flags outside Acquire/Release/"
                                "AcquireRelease/SequentiallyConsistent");
            const uint32_t ord = sem & kSemanticsOrderMask;
            if (ord != 0 && (ord & (ord - 1)) != 0)
                return fail(err,
                            "atomic memory semantics " +
                                std::to_string(sem) +
                                " set more than one ordering flag");
            if (is_load && (ord == 0x4u || ord == 0x8u))
                return fail(err,
                            "atomic load semantics cannot include Release "
                            "or AcquireRelease");
            if (!is_load && (ord == 0x2u || ord == 0x8u))
                return fail(err,
                            "atomic store semantics cannot include Acquire "
                            "or AcquireRelease");
            return true;
        };
        auto check_scope = [&](uint32_t scope, std::string* err) -> bool {
            if (scope != ScopeDevice && scope != ScopeWorkgroup &&
                scope != ScopeSubgroup && scope != ScopeInvocation)
                return fail(err,
                            "atomic scope " + std::to_string(scope) +
                                " is not supported (Device, Workgroup, "
                                "Subgroup and Invocation are subsumed by the "
                                "device-scope AISA access; CrossDevice/"
                                "QueueFamily are not)");
            return true;
        };
        if (op == OpAtomicLoad) {
            if (ins.args.size() != 5)
                return fail(error, "malformed OpAtomicLoad");
            const uint32_t result_type = ins.args[0];
            const uint32_t result_id = ins.args[1];
            const uint32_t ptr_id = ins.args[2];
            const Type* rt = type_of(result_type);
            if (!rt || rt->kind != Type::Int ||
                (rt->width != 32 && rt->width != 64))
                return fail(error,
                            "OpAtomicLoad result must be a 32/64-bit "
                            "integer");
            auto pit = ptrs_.find(ptr_id);
            if (pit == ptrs_.end())
                return fail(error, "OpAtomicLoad pointer is not defined");
            Ptr p = pit->second;
            uint32_t scope = 0, sem = 0;
            if (!constant_u32(ins.args[3], &scope) ||
                !constant_u32(ins.args[4], &sem))
                return fail(error,
                            "OpAtomicLoad scope/semantics must be constants");
            if (!check_scope(scope, error) ||
                !check_order(sem, true, error))
                return false;
            if (p.space == Ptr::Space::ImageTexel) {
                const bool is_r32u =
                    p.storage_format ==
                    aurora::BindingSlot::StorageFormat::R32Uint;
                const bool is_r32s =
                    p.storage_format ==
                    aurora::BindingSlot::StorageFormat::R32Sint;
                if ((!is_r32u && !is_r32s) || rt->width != 32 ||
                    rt->is_signed != is_r32s)
                    return fail(error,
                                "OpAtomicLoad on a storage image requires an "
                                "R32_UINT/R32_SINT image matching the result "
                                "signedness");
                const std::string call =
                    p.storage_array
                        ? "call i32 @aurora.storage_image_load_u32_array(i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              std::to_string(p.storage_array_count) +
                              ", i32 " + p.storage_array_index + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ")"
                        : "call i32 @aurora.storage_image_load_u32(i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ")";
                Emitted e;
                e.ty = "i32";
                e.uniform = false;
                e.text = tmp_expr(call);
                values_[result_id] = e;
                return true;
            }
            if (p.space == Ptr::Space::Storage &&
                p.storage == StorageUniform)
                return fail(error,
                            "OpAtomicLoad on a uniform block is not allowed "
                            "(uniform blocks are read-only)");
            if (p.space == Ptr::Space::InlineUniform)
                return fail(error,
                            "OpAtomicLoad on an inline uniform block is not "
                            "allowed (uniform blocks are read-only)");
            if (p.space != Ptr::Space::Storage &&
                p.space != Ptr::Space::Shared &&
                p.space != Ptr::Space::Physical)
                return fail(error,
                            "OpAtomicLoad requires a StorageBuffer, "
                            "Workgroup or PhysicalStorageBuffer pointer");
            const Type* pt = type_of(p.cur_type);
            if (!pt || pt->kind != Type::Int || pt->width != rt->width)
                return fail(error,
                            "OpAtomicLoad pointer element width does not "
                            "match the result width");
            if (p.const_offset % static_cast<int64_t>(rt->width / 8) != 0)
                return fail(error,
                            "OpAtomicLoad address is not naturally aligned");
            Insn ld;
            ld.op = OpLoad;
            ld.args = {result_type, result_id, ptr_id};
            return load(ld, error);
        }
        if (op == OpAtomicStore) {
            if (ins.args.size() != 4)
                return fail(error, "malformed OpAtomicStore");
            const uint32_t ptr_id = ins.args[0];
            auto pit = ptrs_.find(ptr_id);
            if (pit == ptrs_.end())
                return fail(error, "OpAtomicStore pointer is not defined");
            Ptr p = pit->second;
            uint32_t scope = 0, sem = 0;
            if (!constant_u32(ins.args[1], &scope) ||
                !constant_u32(ins.args[2], &sem))
                return fail(error,
                            "OpAtomicStore scope/semantics must be constants");
            if (!check_scope(scope, error) ||
                !check_order(sem, false, error))
                return false;
            const uint32_t value_id = ins.args[3];
            Emitted value;
            if (!operand(value_id, &value, error)) return false;
            if (p.space == Ptr::Space::ImageTexel) {
                const bool is_r32u =
                    p.storage_format ==
                    aurora::BindingSlot::StorageFormat::R32Uint;
                const bool is_r32s =
                    p.storage_format ==
                    aurora::BindingSlot::StorageFormat::R32Sint;
                if ((!is_r32u && !is_r32s) || value.ty != "i32" ||
                    value.is_vector())
                    return fail(error,
                                "OpAtomicStore on a storage image requires "
                                "an R32_UINT/R32_SINT image and scalar i32 "
                                "value");
                emit_line(
                    p.storage_array
                        ? "call void @aurora.storage_image_store_u32_array("
                          "i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              std::to_string(p.storage_array_count) +
                              ", i32 " + p.storage_array_index + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                              value.text + ")"
                        : "call void @aurora.storage_image_store_u32(i32 " +
                              std::to_string(p.storage_desc) + ", i32 " +
                              p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                              value.text + ")");
                return true;
            }
            if (p.space == Ptr::Space::Storage &&
                p.storage == StorageUniform)
                return fail(error,
                            "OpAtomicStore on a uniform block is not allowed "
                            "(uniform blocks are read-only)");
            if (p.space == Ptr::Space::InlineUniform)
                return fail(error,
                            "OpAtomicStore on an inline uniform block is not "
                            "allowed (uniform blocks are read-only)");
            if (p.space != Ptr::Space::Storage &&
                p.space != Ptr::Space::Shared &&
                p.space != Ptr::Space::Physical)
                return fail(error,
                            "OpAtomicStore requires a StorageBuffer, "
                            "Workgroup or PhysicalStorageBuffer pointer");
            const Type* pt = type_of(p.cur_type);
            if (!pt || pt->kind != Type::Int ||
                (value.ty != "i32" && value.ty != "i64") ||
                pt->width != (value.ty == "i64" ? 64u : 32u))
                return fail(error,
                            "OpAtomicStore value width does not match the "
                            "pointer element");
            if (p.const_offset %
                    static_cast<int64_t>(value.ty == "i64" ? 8 : 4) != 0)
                return fail(error,
                            "OpAtomicStore address is not naturally aligned");
            Insn st;
            st.op = OpStore;
            st.args = {ptr_id, value_id};
            return store(st, error);
        }
        return atomic(ins, error);
    }

    bool atomic(const Insn& ins, std::string* error) {
        const uint16_t op = ins.op;
        bool cas = false;
        uint32_t selector = 0;
        bool is_signed = false;
        const bool is_incdec =
            op == OpAtomicIIncrement || op == OpAtomicIDecrement;
        switch (op) {
            case OpAtomicIAdd: selector = 0; break;  // atom::ADD
            case OpAtomicISub: selector = 0; break;  // ADD of the negated value
            case OpAtomicIIncrement: selector = 0; break;
            case OpAtomicIDecrement: selector = 0; break;
            case OpAtomicSMin: selector = 1; is_signed = true; break;
            case OpAtomicUMin: selector = 1; break;
            case OpAtomicSMax: selector = 2; is_signed = true; break;
            case OpAtomicUMax: selector = 2; break;
            case OpAtomicAnd: selector = 3; break;
            case OpAtomicOr: selector = 4; break;
            case OpAtomicXor: selector = 5; break;
            case OpAtomicExchange: selector = 6; break;
            case OpAtomicCompareExchange:
            case OpAtomicCompareExchangeWeak: selector = 7; cas = true; break;
            default:
                return fail(error,
                            "SPIR-V atomic opcode " + std::to_string(op) +
                                " is not supported (integer RMW atomics: "
                                "IAdd/ISub/Increment/Decrement/SMin/UMin/"
                                "SMax/UMax/And/Or/Xor/Exchange/CompareExchange"
                                " only)");
        }
        const size_t expected = cas ? 8 : (is_incdec ? 5 : 6);
        if (ins.args.size() != expected)
            return fail(error, "malformed atomic instruction (expected " +
                                   std::to_string(expected) + " operands)");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t ptr_id = ins.args[2];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Int)
            return fail(error,
                        "atomic result type must be a 32- or 64-bit integer");
        if (rt->width != 32 && rt->width != 64)
            return fail(error,
                        std::to_string(rt->width) +
                            "-bit atomics are not supported: the AISA RTL "
                            "implements 32-bit ATOM/ATOMS and the bounded "
                            "64-bit global atomic subset (other widths are "
                            "rejected, never scalarised)");
        const uint32_t width = rt->width;
        if (width == 64 &&
            op != OpAtomicIAdd && op != OpAtomicISub &&
            op != OpAtomicIIncrement && op != OpAtomicIDecrement &&
            op != OpAtomicSMin && op != OpAtomicUMin &&
            op != OpAtomicSMax && op != OpAtomicUMax &&
            op != OpAtomicAnd && op != OpAtomicOr && op != OpAtomicXor &&
            op != OpAtomicExchange && op != OpAtomicCompareExchange &&
            op != OpAtomicCompareExchangeWeak)
            return fail(error,
                        "64-bit SPIR-V atomic opcode " + std::to_string(op) +
                            " is not supported (integer RMW atomics only)");
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end())
            return fail(error, "atomic operand is not a pointer");
        Ptr p = pit->second;
        if (p.space == Ptr::Space::ImageTexel ||
            p.space == Ptr::Space::Storage ||
            p.space == Ptr::Space::Physical)
            has_storage_side_effects_ = true;
        if (p.space == Ptr::Space::ImageTexel) {
            const bool is_r32u =
                p.storage_format ==
                aurora::BindingSlot::StorageFormat::R32Uint;
            const bool is_r32s =
                p.storage_format ==
                aurora::BindingSlot::StorageFormat::R32Sint;
            if ((!is_r32u && !is_r32s) || rt->kind != Type::Int ||
                rt->width != 32 || rt->is_signed != is_r32s)
                return fail(error,
                            "storage-image atomics are bounded to R32_UINT "
                            "uimage2D (unsigned result) and R32_SINT "
                            "iimage2D (signed result); result signedness "
                            "must match the image format");
            if (op != OpAtomicIAdd && op != OpAtomicISub &&
                op != OpAtomicIIncrement && op != OpAtomicIDecrement &&
                op != OpAtomicSMin && op != OpAtomicUMin &&
                op != OpAtomicSMax && op != OpAtomicUMax &&
                op != OpAtomicAnd && op != OpAtomicOr &&
                op != OpAtomicXor && op != OpAtomicExchange &&
                op != OpAtomicCompareExchange &&
                op != OpAtomicCompareExchangeWeak)
                return fail(error,
                            "SPIR-V atomic opcode " +
                                std::to_string(op) +
                                " is not supported on R32 integer storage "
                                "images (integer RMW atomics only)");
            if (is_r32u && (op == OpAtomicSMin || op == OpAtomicSMax))
                return fail(error,
                            "signed image atomic opcode " +
                                std::to_string(op) +
                                " requires an R32_SINT iimage2D");
            if (is_r32s && (op == OpAtomicUMin || op == OpAtomicUMax))
                return fail(error,
                            "unsigned image atomic opcode " +
                                std::to_string(op) +
                                " requires an R32_UINT uimage2D");
            uint32_t scope = 0;
            if (!constant_u32(ins.args[3], &scope))
                return fail(error, "atomic memory scope must be a constant");
            if (scope != ScopeDevice && scope != ScopeWorkgroup &&
                scope != ScopeSubgroup && scope != ScopeInvocation)
                return fail(error,
                            "atomic scope " + std::to_string(scope) +
                                " is not supported (Device, Workgroup, "
                                "Subgroup and Invocation are subsumed by the "
                                "device-scope AISA atomic; CrossDevice/"
                                "QueueFamily are not)");
            auto check_semantics = [&](uint32_t id,
                                       uint32_t* sem_out) -> bool {
                uint32_t sem = 0;
                if (!constant_u32(id, &sem))
                    return fail(error,
                                "atomic memory semantics must be a constant");
                if ((sem & ~kSemanticsOrderMask) != 0)
                    return fail(error,
                                "atomic memory semantics " +
                                    std::to_string(sem) +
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
            std::string value_text = "1";
            if (is_incdec) {
                if (op == OpAtomicIDecrement) value_text = "-1";
            } else {
                Emitted value;
                if (!operand(ins.args[cas ? 6 : 5], &value, error))
                    return false;
                if (value.is_vector() || value.ty != "i32")
                    return fail(error,
                                "R32 integer image atomic operand must be a "
                                "scalar 32-bit integer");
                value_text = value.text;
            }
            if (op == OpAtomicISub) {
                value_text =
                    tmp_expr("sub i32 0, " + value_text);
            }
            std::string compare_text = "0";
            if (cas) {
                Emitted cmp;
                if (!operand(ins.args[7], &cmp, error)) return false;
                if (cmp.is_vector() || cmp.ty != "i32")
                    return fail(error,
                                "R32 integer image atomic compare value must "
                                "be a scalar 32-bit integer");
                compare_text = cmp.text;
            }
            const std::string ityp = is_r32s ? "5" : "4";
            const std::string call =
                p.storage_array
                    ? "call i32 @aurora.storage_image_atomic_array(i32 " +
                          std::to_string(p.storage_desc) + ", i32 " +
                          std::to_string(p.storage_array_count) + ", i32 " +
                          p.storage_array_index + ", i32 " + p.texel_x +
                          ", i32 " + p.texel_y + ", i32 " + value_text +
                          ", i32 " + compare_text + ", i32 " +
                          std::to_string(selector) + ", i32 " + ityp + ")"
                    : "call i32 @aurora.storage_image_atomic(i32 " +
                          std::to_string(p.storage_desc) + ", i32 " +
                          p.texel_x + ", i32 " + p.texel_y + ", i32 " +
                          value_text + ", i32 " + compare_text + ", i32 " +
                          std::to_string(selector) + ", i32 " + ityp + ")";
            Emitted e;
            e.ty = "i32";
            e.uniform = false;
            e.text = tmp_expr(call);
            values_[result_id] = e;
            return true;
        }
        if (p.space == Ptr::Space::Storage &&
            p.storage == StorageUniform)
            return fail(error,
                        "atomics on a uniform block are not allowed (uniform "
                        "blocks are read-only)");
        if (p.space == Ptr::Space::InlineUniform)
            return fail(error,
                        "atomics on an inline uniform block are not allowed "
                        "(uniform blocks are read-only)");
        if (p.space != Ptr::Space::Storage && p.space != Ptr::Space::Shared &&
            p.space != Ptr::Space::Physical)
            return fail(error,
                        "atomics require a StorageBuffer, Workgroup or "
                        "PhysicalStorageBuffer pointer (uniform/push-constant/"
                        "stage pointers are read-only or not addressable)");
        const Type* pt = type_of(p.cur_type);
        if (!pt || pt->kind != Type::Int)
            return fail(error,
                        "atomic pointer element must be an integer");
        if (pt->width != width)
            return fail(error,
                        "atomic pointer element width " +
                            std::to_string(pt->width) +
                            " does not match the result width " +
                            std::to_string(width));
        if (p.const_offset % static_cast<int64_t>(width / 8) != 0)
            return fail(error,
                        "atomic address is not " + std::to_string(width / 8) +
                            "-byte aligned (constant offset " +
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
        const std::string ity = width == 64 ? "i64" : "i32";
        std::string value_text = "1";
        if (is_incdec) {
            if (op == OpAtomicIDecrement) value_text = "-1";
        } else {
            const uint32_t value_id = ins.args[cas ? 6 : 5];
            Emitted value;
            if (!operand(value_id, &value, error)) return false;
            if (value.is_vector() || value.ty != ity)
                return fail(error,
                            "atomic operand must be a scalar " +
                                std::to_string(width) + "-bit integer");
            value_text = value.text;
            if (op == OpAtomicISub) {
                // No AISA atomic subtract: ADD the two's-complement negation,
                // which is exact modulo 2^32 / 2^64.
                value_text = tmp_expr("sub " + ity + " 0, " + value_text);
            }
        }
        std::string compare_text = width == 64 ? "0" : "0";
        if (width == 64 && !cas) compare_text = "0";
        if (cas) {
            Emitted cmp;
            if (!operand(ins.args[7], &cmp, error)) return false;
            if (cmp.is_vector() || cmp.ty != ity)
                return fail(error,
                            "atomic compare value must be a scalar " +
                                std::to_string(width) + "-bit integer");
            compare_text = cmp.text;
        }
        Ptr q = p;
        ensure_base(&q);
        flush_ptr(&q);
        if (q.llvm.empty())
            return fail(error, "atomic pointer has no base");
        std::string atomic_ptr;
        std::string atomic_ok;
        if (!robust_guard_ptr(q, width / 8, true, &atomic_ptr, &atomic_ok))
            return false;
        const std::string typ = width == 64 ? "6" :
            (is_signed ? "5" : "4");  // TYP_U64 / TYP_S32 / TYP_U32
        const std::string fn = width == 64 ? "@aurora.atomic_i64"
                                           : "@aurora.atomic_i32";
        const std::string signed_arg =
            width == 64 ? ", i32 " + std::to_string(is_signed ? 1 : 0) : "";
        const std::string call =
            "call " + ity + " " + fn + "(ptr " + atomic_ptr + ", " + ity +
            " " + value_text + ", " + ity + " " + compare_text + ", i32 " +
            std::to_string(selector) + ", i32 " + typ + ", i32 " +
            std::to_string(scope) + ", i32 " + std::to_string(semantics) +
            signed_arg + ")";
        std::string result = tmp_expr(call);
        if (!atomic_ok.empty()) {
            result = tmp_expr("select i1 " + atomic_ok + ", " + ity + " " +
                              result + ", " + ity + " 0");
        }
        Emitted e;
        e.ty = ity;
        e.uniform = false;
        e.text = result;
        values_[result_id] = e;
        return true;
    }

    // ----- 64-bit bitfield / bit-manipulation / extended arithmetic --------
    bool bitfield_insn(const Insn& ins, std::string* error) {
        const bool insert = ins.op == OpBitFieldInsert;
        const size_t need = insert ? 6u : 5u;
        if (ins.args.size() != need)
            return fail(error, "malformed bitfield operation");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "bitfield op has an unknown type");
        Emitted base, insval, off, cnt;
        if (!operand(ins.args[2], &base, error)) return false;
        size_t pos = 3;
        if (insert) {
            if (!operand(ins.args[pos++], &insval, error)) return false;
        }
        if (!operand(ins.args[pos++], &off, error)) return false;
        if (!operand(ins.args[pos++], &cnt, error)) return false;

        const bool is_vec = rt->kind == Type::Vector;
        const uint32_t ncomp = is_vec ? rt->count : 1;
        if (!is_vec && rt->kind != Type::Int)
            return fail(error, "bitfield op result must be scalar or vector "
                               "integer");
        const uint32_t etid = is_vec ? rt->elem : result_type;
        const Type* et = type_of(etid);
        if (!et || et->kind != Type::Int ||
            (et->width != 32 && et->width != 64))
            return fail(error, "bitfield ops support only 32/64-bit integer "
                               "components");
        const uint32_t width = et->width;
        const std::string ty = width == 64 ? "i64" : "i32";
        if (base.ty != ty)
            return fail(error, "bitfield base operand does not match the "
                               "result width");
        if (insert && insval.ty != ty)
            return fail(error, "bitfield insert operand does not match the "
                               "base width");

        auto shape_of = [&](const Emitted& v, bool require_match,
                            const char* what) -> bool {
            if (require_match) {
                if (is_vec) {
                    if (!v.is_vector() || v.count() != ncomp) {
                        fail(error, std::string("bitfield ") + what +
                                       " must match the result vector shape");
                        return false;
                    }
                } else if (v.is_vector()) {
                    fail(error, std::string("bitfield ") + what +
                                   " must be scalar");
                    return false;
                }
            } else if (v.is_vector() && (!is_vec || v.count() != ncomp)) {
                fail(error, std::string("bitfield ") + what +
                               " vector shape mismatch");
                return false;
            }
            return true;
        };
        if (!shape_of(base, true, "base")) return false;
        if (insert && !shape_of(insval, true, "insert")) return false;
        if (!shape_of(off, false, "offset")) return false;
        if (!shape_of(cnt, false, "count")) return false;

        auto scalar_op = [&](const Emitted& x, const Emitted& iv,
                             const Emitted& o_in, const Emitted& c_in,
                             Emitted* out) -> bool {
            auto to_base = [&](const Emitted& v, Emitted* res) -> bool {
                if (v.is_vector())
                    return fail(error, "bitfield offset/count must be scalar "
                                       "or match the result components");
                if (v.ty == ty) {
                    *res = v;
                    return true;
                }
                if (v.ty == "i32" && ty == "i64") {
                    res->ty = "i64";
                    res->text = tmp_expr("zext i32 " + v.text + " to i64");
                    return true;
                }
                if (v.ty == "i64" && ty == "i32") {
                    res->ty = "i32";
                    res->text = tmp_expr("trunc i64 " + v.text + " to i32");
                    return true;
                }
                return fail(error, "bitfield offset/count must be integer");
            };
            Emitted o, c;
            if (!to_base(o_in, &o) || !to_base(c_in, &c)) return false;
            const std::string one = tmp_expr("add " + ty + " 0, 1");
            const std::string cm = tmp_expr("and " + ty + " " + c.text +
                                            ", " + std::to_string(width - 1));
            const std::string one_sh = tmp_expr("shl " + ty + " " + one +
                                                ", " + cm);
            const std::string sh_m1 = tmp_expr("sub " + ty + " " + one_sh +
                                               ", 1");
            const std::string ge_w = tmp_expr(
                "icmp uge " + ty + " " + c.text + ", " +
                std::to_string(width));
            const std::string mask = tmp_expr(
                "select i1 " + ge_w + ", " + ty + " -1, " + ty + " " +
                sh_m1);
            const std::string is_zero = tmp_expr(
                "icmp eq " + ty + " " + c.text + ", 0");
            const std::string om = tmp_expr(
                "and " + ty + " " + o.text + ", " +
                std::to_string(width - 1));
            const std::string shifted = tmp_expr(
                "lshr " + ty + " " + x.text + ", " + om);
            const std::string masked = tmp_expr(
                "and " + ty + " " + shifted + ", " + mask);
            std::string res;
            if (ins.op == OpBitFieldUExtract) {
                res = tmp_expr("select i1 " + is_zero + ", " + ty + " 0, " +
                               ty + " " + masked);
            } else if (ins.op == OpBitFieldSExtract) {
                const std::string cm1_raw = tmp_expr(
                    "sub " + ty + " " + c.text + ", 1");
                const std::string cm1 = tmp_expr(
                    "and " + ty + " " + cm1_raw + ", " +
                    std::to_string(width - 1));
                const std::string bit = tmp_expr(
                    "lshr " + ty + " " + masked + ", " + cm1);
                const std::string sbit = tmp_expr(
                    "and " + ty + " " + bit + ", 1");
                const std::string sgn = tmp_expr(
                    "sub " + ty + " 0, " + sbit);
                const std::string nmask = tmp_expr(
                    "xor " + ty + " " + mask + ", -1");
                const std::string extbits = tmp_expr(
                    "and " + ty + " " + sgn + ", " + nmask);
                const std::string ext = tmp_expr(
                    "or " + ty + " " + masked + ", " + extbits);
                res = tmp_expr("select i1 " + is_zero + ", " + ty + " 0, " +
                               ty + " " + ext);
            } else {
                const std::string insm = tmp_expr(
                    "and " + ty + " " + iv.text + ", " + mask);
                const std::string shifted_ins = tmp_expr(
                    "shl " + ty + " " + insm + ", " + om);
                const std::string field = tmp_expr(
                    "shl " + ty + " " + mask + ", " + om);
                const std::string nfield = tmp_expr(
                    "xor " + ty + " " + field + ", -1");
                const std::string cleared = tmp_expr(
                    "and " + ty + " " + x.text + ", " + nfield);
                const std::string merged = tmp_expr(
                    "or " + ty + " " + cleared + ", " + shifted_ins);
                res = tmp_expr("select i1 " + is_zero + ", " + ty + " " +
                               x.text + ", " + ty + " " + merged);
            }
            out->ty = ty;
            out->text = res;
            out->uniform = x.uniform && o.uniform && c.uniform &&
                           (!insert || iv.uniform);
            return true;
        };

        auto pick = [&](const Emitted& v, uint32_t c, Emitted* dst) -> bool {
            if (!v.is_vector()) {
                *dst = v;
                return true;
            }
            if (c >= static_cast<uint32_t>(v.comps.size()))
                return fail(error, "bitfield component out of range");
            *dst = v.comp(c);
            return true;
        };
        if (!is_vec) {
            Emitted dummy;
            dummy.ty = ty;
            dummy.text = "0";
            Emitted out;
            if (!scalar_op(base, insert ? insval : dummy, off, cnt, &out))
                return false;
            values_[result_id] = out;
            return true;
        }
        Emitted out;
        out.ty = ty;
        out.uniform = base.uniform && off.uniform && cnt.uniform &&
                      (!insert || insval.uniform);
        for (uint32_t c = 0; c < ncomp; ++c) {
            Emitted bx, ix, ox, cx, ce;
            if (!pick(base, c, &bx) ||
                (insert && !pick(insval, c, &ix)) ||
                !pick(off, c, &ox) || !pick(cnt, c, &cx))
                return false;
            if (insert) {
                if (!scalar_op(bx, ix, ox, cx, &ce)) return false;
            } else {
                Emitted dummy;
                dummy.ty = ty;
                dummy.text = "0";
                if (!scalar_op(bx, dummy, ox, cx, &ce)) return false;
            }
            out.comps.push_back(ce);
            out.uniform = out.uniform && ce.uniform;
        }
        values_[result_id] = out;
        return true;
    }

    bool bit_ops(const Insn& ins, std::string* error) {
        if (ins.args.size() != 3)
            return fail(error, "malformed bit operation");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "bit operation has an unknown type");
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        const bool is_vec = rt->kind == Type::Vector;
        const uint32_t ncomp = is_vec ? rt->count : 1;
        const uint32_t etid = is_vec ? rt->elem : result_type;
        const Type* et = type_of(etid);
        if (!et || et->kind != Type::Int ||
            (et->width != 32 && et->width != 64))
            return fail(error, "bit operations support only 32/64-bit "
                               "integer components");
        const uint32_t rwidth = et->width;
        const std::string rty = rwidth == 64 ? "i64" : "i32";
        if (is_vec) {
            if (!a.is_vector() || a.count() != ncomp)
                return fail(error, "bit operation vector shape mismatch");
        } else if (a.is_vector()) {
            return fail(error, "bit operation operand must be scalar");
        }
        if (a.ty != "i32" && a.ty != "i64")
            return fail(error, "bit operations require 32/64-bit integer "
                               "operands");
        const bool awide = a.ty == "i64";

        auto scalar_op = [&](const Emitted& x, Emitted* out) -> bool {
            if (ins.op == OpBitReverse) {
                if (awide != (rwidth == 64))
                    return fail(error, "OpBitReverse operand and result widths "
                                       "must match");
                if (!awide) {
                    out->ty = "i32";
                    out->text = tmp_expr("call i32 @aurora.brev(i32 " +
                                         x.text + ")");
                } else {
                    const std::string lo = tmp_expr(
                        "trunc i64 " + x.text + " to i32");
                    const std::string hi_sh = tmp_expr(
                        "lshr i64 " + x.text + ", 32");
                    const std::string hi = tmp_expr(
                        "trunc i64 " + hi_sh + " to i32");
                    const std::string rlo = tmp_expr(
                        "call i32 @aurora.brev(i32 " + hi + ")");
                    const std::string rhi = tmp_expr(
                        "call i32 @aurora.brev(i32 " + lo + ")");
                    const std::string lo64 = tmp_expr(
                        "zext i32 " + rlo + " to i64");
                    const std::string hi64 = tmp_expr(
                        "zext i32 " + rhi + " to i64");
                    const std::string hi_shl = tmp_expr(
                        "shl i64 " + hi64 + ", 32");
                    out->ty = "i64";
                    out->text = tmp_expr("or i64 " + lo64 + ", " + hi_shl);
                }
                out->uniform = x.uniform;
                return true;
            }
            // OpBitCount: popcount across the 32-bit halves, then widen or
            // truncate to the declared result width.
            std::string count;
            if (!awide) {
                count = tmp_expr("call i32 @aurora.popc(i32 " + x.text +
                                 ")");
            } else {
                const std::string lo = tmp_expr(
                    "trunc i64 " + x.text + " to i32");
                const std::string hi_sh = tmp_expr(
                    "lshr i64 " + x.text + ", 32");
                const std::string hi = tmp_expr(
                    "trunc i64 " + hi_sh + " to i32");
                const std::string p0 = tmp_expr(
                    "call i32 @aurora.popc(i32 " + lo + ")");
                const std::string p1 = tmp_expr(
                    "call i32 @aurora.popc(i32 " + hi + ")");
                count = tmp_expr("add i32 " + p0 + ", " + p1);
            }
            out->ty = rty;
            out->uniform = x.uniform;
            if (rwidth == 64)
                out->text = tmp_expr("zext i32 " + count + " to i64");
            else
                out->text = count;
            return true;
        };

        if (!is_vec) {
            Emitted out;
            if (!scalar_op(a, &out)) return false;
            values_[result_id] = out;
            return true;
        }
        Emitted out;
        out.ty = rty;
        out.uniform = a.uniform;
        for (uint32_t c = 0; c < ncomp; ++c) {
            Emitted ce;
            if (!scalar_op(a.comp(c), &ce)) return false;
            out.comps.push_back(ce);
            out.uniform = out.uniform && ce.uniform;
        }
        values_[result_id] = out;
        return true;
    }

    bool extended_arith(const Insn& ins, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed extended integer arithmetic op");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Struct || rt->members.size() != 2)
            return fail(error,
                        "extended integer arithmetic result must be a "
                        "two-member struct");
        auto shape = [&](uint32_t tid, uint32_t* width, uint32_t* count) -> bool {
            const Type* t = type_of(tid);
            if (!t) return false;
            if (t->kind == Type::Int) {
                *width = t->width;
                *count = 1;
                return true;
            }
            if (t->kind == Type::Vector) {
                const Type* e = type_of(t->elem);
                if (!e || e->kind != Type::Int) return false;
                *width = e->width;
                *count = t->count;
                return true;
            }
            return false;
        };
        uint32_t w0 = 0, c0 = 0, w1 = 0, c1 = 0;
        if (!shape(rt->members[0], &w0, &c0) ||
            !shape(rt->members[1], &w1, &c1) || w0 != w1 || c0 != c1 ||
            (w0 != 32 && w0 != 64))
            return fail(error,
                        "extended integer arithmetic requires matching "
                        "32/64-bit integer struct members");
        const uint32_t width = w0;
        const uint32_t ncomp = c0;
        const std::string ty = width == 64 ? "i64" : "i32";
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        if (ncomp == 1) {
            if (a.is_vector() || b.is_vector() || a.ty != ty || b.ty != ty)
                return fail(error, "extended integer arithmetic operands must "
                                   "be scalar integers of the result width");
        } else {
            if (!a.is_vector() || !b.is_vector() || a.count() != ncomp ||
                b.count() != ncomp || a.ty != ty || b.ty != ty)
                return fail(error, "extended integer arithmetic vector "
                                   "operands must match the result shape");
        }

        auto scalar_op = [&](const Emitted& x, const Emitted& y,
                             Emitted* low_out, Emitted* high_out) -> bool {
            if (ins.op == OpIAddCarry || ins.op == OpISubBorrow) {
                const bool add = ins.op == OpIAddCarry;
                const std::string first = tmp_expr(
                    std::string(add ? "add " : "sub ") + ty + " " +
                    x.text + ", " + y.text);
                const std::string pred = add
                    ? tmp_expr("icmp ult " + ty + " " + first + ", " +
                               x.text)
                    : tmp_expr("icmp ult " + ty + " " + x.text + ", " +
                               y.text);
                const std::string flag = tmp_expr(
                    "select i1 " + pred + ", " + ty + " 1, " + ty + " 0");
                low_out->ty = ty;
                low_out->text = first;
                low_out->uniform = x.uniform && y.uniform;
                high_out->ty = ty;
                high_out->text = flag;
                high_out->uniform = x.uniform && y.uniform;
                return true;
            }
            const bool is_signed = ins.op == OpSMulExtended;
            if (width == 32) {
                std::string wa, wb;
                if (is_signed) {
                    wa = tmp_expr("sext i32 " + x.text + " to i64");
                    wb = tmp_expr("sext i32 " + y.text + " to i64");
                } else {
                    wa = tmp_expr("zext i32 " + x.text + " to i64");
                    wb = tmp_expr("zext i32 " + y.text + " to i64");
                }
                const std::string prod =
                    tmp_expr("mul i64 " + wa + ", " + wb);
                const std::string lo =
                    tmp_expr("trunc i64 " + prod + " to i32");
                const std::string hi_sh =
                    tmp_expr("lshr i64 " + prod + ", 32");
                const std::string hi =
                    tmp_expr("trunc i64 " + hi_sh + " to i32");
                low_out->ty = "i32";
                low_out->text = lo;
                low_out->uniform = x.uniform && y.uniform;
                high_out->ty = "i32";
                high_out->text = hi;
                high_out->uniform = x.uniform && y.uniform;
                return true;
            }
            // 64x64 -> 128 partial-product decomposition with the existing
            // 64-bit MUL64 low-product, shifts and adds.
            std::string corr;
            if (is_signed) {
                const std::string sa =
                    tmp_expr("icmp slt i64 " + x.text + ", 0");
                const std::string sb =
                    tmp_expr("icmp slt i64 " + y.text + ", 0");
                const std::string ta = tmp_expr(
                    "select i1 " + sa + ", i64 " + y.text + ", i64 0");
                const std::string tb = tmp_expr(
                    "select i1 " + sb + ", i64 " + x.text + ", i64 0");
                corr = tmp_expr("add i64 " + ta + ", " + tb);
            }
            const std::string alo32 =
                tmp_expr("trunc i64 " + x.text + " to i32");
            const std::string ahi_sh =
                tmp_expr("lshr i64 " + x.text + ", 32");
            const std::string ahi32 =
                tmp_expr("trunc i64 " + ahi_sh + " to i32");
            const std::string blo32 =
                tmp_expr("trunc i64 " + y.text + " to i32");
            const std::string bhi_sh =
                tmp_expr("lshr i64 " + y.text + ", 32");
            const std::string bhi32 =
                tmp_expr("trunc i64 " + bhi_sh + " to i32");
            const std::string alo =
                tmp_expr("zext i32 " + alo32 + " to i64");
            const std::string ahi =
                tmp_expr("zext i32 " + ahi32 + " to i64");
            const std::string blo =
                tmp_expr("zext i32 " + blo32 + " to i64");
            const std::string bhi =
                tmp_expr("zext i32 " + bhi32 + " to i64");
            const std::string p01 =
                tmp_expr("mul i64 " + alo + ", " + bhi);
            const std::string p10 =
                tmp_expr("mul i64 " + ahi + ", " + blo);
            const std::string p00 =
                tmp_expr("mul i64 " + alo + ", " + blo);
            const std::string p11 =
                tmp_expr("mul i64 " + ahi + ", " + bhi);
            const std::string mid = tmp_expr("add i64 " + p01 + ", " + p10);
            const std::string mid_carry_p =
                tmp_expr("icmp ult i64 " + mid + ", " + p01);
            const std::string mid_carry = tmp_expr(
                "select i1 " + mid_carry_p + ", i64 1, i64 0");
            const std::string mid_carry_sh =
                tmp_expr("shl i64 " + mid_carry + ", 32");
            const std::string mid_shl = tmp_expr("shl i64 " + mid + ", 32");
            const std::string lo = tmp_expr("add i64 " + p00 + ", " +
                                            mid_shl);
            const std::string lo_carry_p =
                tmp_expr("icmp ult i64 " + lo + ", " + p00);
            const std::string lo_carry = tmp_expr(
                "select i1 " + lo_carry_p + ", i64 1, i64 0");
            const std::string mid_hi = tmp_expr("lshr i64 " + mid + ", 32");
            const std::string hi_tmp = tmp_expr("add i64 " + p11 + ", " +
                                                mid_hi);
            const std::string hi_adj = tmp_expr("add i64 " + hi_tmp + ", " +
                                                mid_carry_sh);
            const std::string hi = tmp_expr("add i64 " + hi_adj + ", " +
                                            lo_carry);
            std::string hi_final = hi;
            if (is_signed)
                hi_final = tmp_expr("sub i64 " + hi + ", " + corr);
            low_out->ty = "i64";
            low_out->text = lo;
            low_out->uniform = x.uniform && y.uniform;
            high_out->ty = "i64";
            high_out->text = hi_final;
            high_out->uniform = x.uniform && y.uniform;
            return true;
        };

        if (ncomp == 1) {
            Emitted f0, f1;
            if (!scalar_op(a, b, &f0, &f1)) return false;
            Emitted tup;
            tup.tuple = true;
            tup.ty = ty;
            tup.uniform = a.uniform && b.uniform;
            tup.comps.push_back(f0);
            tup.comps.push_back(f1);
            values_[result_id] = tup;
            return true;
        }
        Emitted f0, f1;
        f0.ty = ty;
        f1.ty = ty;
        f0.uniform = f1.uniform = a.uniform && b.uniform;
        for (uint32_t c = 0; c < ncomp; ++c) {
            Emitted lo, hi;
            if (!scalar_op(a.comp(c), b.comp(c), &lo, &hi)) return false;
            f0.comps.push_back(lo);
            f1.comps.push_back(hi);
            f0.uniform = f0.uniform && lo.uniform;
            f1.uniform = f1.uniform && hi.uniform;
        }
        Emitted tup;
        tup.tuple = true;
        tup.ty = ty;
        tup.uniform = f0.uniform && f1.uniform;
        tup.comps.push_back(f0);
        tup.comps.push_back(f1);
        values_[result_id] = tup;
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
        if (rt->kind == Type::Matrix) {
            const Type* col = type_of(rt->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "matrix arithmetic has a bad column type");
            if (!a.is_matrix() || !b.is_matrix() ||
                a.comps.size() != rt->count * col->count ||
                b.comps.size() != a.comps.size())
                return fail(error, "matrix arithmetic shape mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = col->count;
            out.ty = llvm_scalar(*type_of(col->elem));
            out.uniform = a.uniform && b.uniform;
            for (size_t c = 0; c < a.comps.size(); ++c) {
                Emitted ce;
                if (!binary_scalar(ins.op, col->elem, a.comps[c], b.comps[c],
                                   &ce, error))
                    return false;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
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

    // Resolve the d/dx or d/dy gradient text of a scalar value.  A direct
    // fragment-input load is turned into a derivative-area load (and marks the
    // location for the pipeline metadata); propagated expressions are used
    // as-is.  False means the value has no known gradient.
    bool value_derivative(const Emitted& e, bool ddy, std::string* out,
                          std::string* error) {
        if (!e.gx.empty()) {
            *out = ddy ? e.gy : e.gx;
            return true;
        }
        if (e.deriv_loc >= 0) {
            Emitted d;
            if (!derivative_load(static_cast<uint32_t>(e.deriv_loc),
                                 e.deriv_comp, ddy, &d, error))
                return false;
            *out = d.text;
            return true;
        }
        return false;
    }

    bool binary_scalar(uint16_t op, uint32_t type_id, const Emitted& a,
                       const Emitted& b, Emitted* out, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "binary result has an unknown type");
        if (!require_full_16bit_cap(type_id, "binary operation", error))
            return false;
        if (t->kind == Type::Bool)
            return fail(error, "logical operations on bool values are not "
                               "supported (compare and branch instead)");
        if (t->kind == Type::Float && t->width == 16) {
            const std::string fa = f16_to_f32_value(a.text);
            const std::string fb = f16_to_f32_value(b.text);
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
            e.text = f32_to_f16_value(r);
            e.uniform = a.uniform && b.uniform;
            *out = e;
            return true;
        }
        const char* iop = nullptr;
        const bool is_float = t->kind == Type::Float;
        const bool is_i64 = !is_float && t->kind == Type::Int &&
                            t->width == 64;
        if (is_i64) {
            switch (op) {
                case OpIAdd: iop = "add"; break;
                case OpISub: iop = "sub"; break;
                case OpIMul: iop = "mul"; break;
                case OpUDiv: iop = "udiv"; break;
                case OpSDiv: iop = "sdiv"; break;
                case OpUMod: iop = "urem"; break;
                case OpSRem: iop = "srem"; break;
                case OpSMod: iop = "smod"; break;
                case OpShiftLeftLogical: iop = "shl"; break;
                case OpShiftRightLogical: iop = "lshr"; break;
                case OpShiftRightArithmetic: iop = "ashr"; break;
                case OpBitwiseAnd: iop = "and"; break;
                case OpBitwiseOr: iop = "or"; break;
                case OpBitwiseXor: iop = "xor"; break;
                default:
                    return fail(error,
                                "unsupported 64-bit integer arithmetic "
                                "opcode " + std::to_string(op) +
                                " (add/sub/mul/div/rem, bitwise and shifts "
                                "only)");
            }
        } else {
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
                case OpUDiv: case OpSDiv: case OpUMod: case OpSRem:
                case OpSMod: {
                    const bool signed_op =
                        op == OpSDiv || op == OpSRem || op == OpSMod;
                    const char* ext = signed_op ? "sext" : "zext";
                    const std::string a64 = tmp_expr(
                        std::string(ext) + " i32 " + a.text + " to i64");
                    const std::string b64 = tmp_expr(
                        std::string(ext) + " i32 " + b.text + " to i64");
                    const bool quotient = op == OpUDiv || op == OpSDiv;
                    const char* iop64 = quotient
                        ? (signed_op ? "sdiv" : "udiv")
                        : (signed_op ? "srem" : "urem");
                    const std::string r64 = tmp_expr(
                        std::string(iop64) + " i64 " + a64 + ", " + b64);
                    if (op == OpSMod) {
                        // AISA REM64 truncates toward zero (sign of dividend,
                        // like C OpSRem).  OpSMod has the sign of the divisor,
                        // so adjust a non-zero remainder when the operand
                        // signs differ (mirrors the 64-bit OpSMod path above).
                        const std::string sx = tmp_expr(
                            "xor i64 " + a64 + ", " + b64);
                        const std::string diff = tmp_expr(
                            "icmp slt i64 " + sx + ", 0");
                        const std::string nz = tmp_expr(
                            "icmp ne i64 " + r64 + ", 0");
                        const std::string addend = tmp_expr(
                            "select i1 " + diff + ", i64 " + b64 +
                            ", i64 0");
                        const std::string adj = tmp_expr(
                            "add i64 " + r64 + ", " + addend);
                        const std::string res = tmp_expr(
                            "select i1 " + nz + ", i64 " + adj +
                            ", i64 " + r64);
                        std::string text =
                            tmp_expr("trunc i64 " + res + " to i32");
                        if (t->kind == Type::Int && t->width < 32) {
                            const uint32_t width = t->width;
                            const std::string shift =
                                std::to_string(32 - width);
                            const std::string sh =
                                tmp_expr("shl i32 " + text + ", " + shift);
                            if (t->is_signed)
                                text = tmp_expr("ashr i32 " + sh + ", " +
                                                shift);
                            else
                                text = tmp_expr("lshr i32 " + sh + ", " +
                                                shift);
                        }
                        Emitted e;
                        e.ty = "i32";
                        e.uniform = a.uniform && b.uniform;
                        e.text = text;
                        *out = e;
                        return true;
                    }
                    const std::string r32 =
                        tmp_expr("trunc i64 " + r64 + " to i32");
                    Emitted e;
                    e.ty = "i32";
                    e.uniform = a.uniform && b.uniform;
                    e.text = r32;
                    *out = e;
                    return true;
                }
                case OpFRem:
                case OpFMod: {
                    if (t->width != 32)
                        return fail(error, "float remainder/modulo supports "
                                           "only 32-bit floats");
                    if (a.ty != "float" || b.ty != "float")
                        return fail(error, "float remainder/modulo requires "
                                           "32-bit float operands");
                    // No dedicated fmod instruction in AISA v1: lower
                    // x - y*trunc(x/y) (OpFRem) or x - y*floor(x/y)
                    // (OpFMod) through the existing FP divide/truncate/floor.
                    const std::string q =
                        tmp_expr("fdiv float " + a.text + ", " + b.text);
                    const std::string qi = tmp_expr(
                        std::string("call float @aurora.") +
                        (op == OpFRem ? "ftrunc" : "ffloor") + "(float " + q +
                        ")");
                    const std::string prod =
                        tmp_expr("fmul float " + b.text + ", " + qi);
                    out->ty = "float";
                    out->uniform = a.uniform && b.uniform;
                    out->text =
                        tmp_expr("fsub float " + a.text + ", " + prod);
                    return true;
                }
                default:
                    return fail(error, "unsupported arithmetic opcode " +
                                           std::to_string(op));
            }
        }
        if (is_float && t->width != 32)
            return fail(error, "only 32-bit float arithmetic is supported");
        const std::string ty = is_float ? "float" : (is_i64 ? "i64" : "i32");
        std::string atext = a.text;
        std::string btext = b.text;
        if (is_i64) {
            const bool shift = op == OpShiftLeftLogical ||
                               op == OpShiftRightLogical ||
                               op == OpShiftRightArithmetic;
            if (a.ty != "i64")
                return fail(error,
                            "64-bit integer opcode " + std::to_string(op) +
                            " has a non-64-bit base operand");
            if (b.ty == "i32") {
                if (!shift)
                    return fail(error,
                                "64-bit integer operands must both be 64-bit");
                btext = tmp_expr("zext i32 " + b.text + " to i64");
            } else if (b.ty != "i64") {
                return fail(error,
                            "64-bit integer opcode " + std::to_string(op) +
                            " has a non-integer shift/right operand");
            }
        }
        if (is_i64 && op == OpSMod) {
            // AISA REM64 truncates toward zero (sign of dividend, like C
            // OpSRem).  OpSMod has the sign of the divisor, so adjust a
            // non-zero remainder when the operand signs differ.
            const std::string r = tmp_expr("srem i64 " + atext + ", " + btext);
            const std::string sx = tmp_expr("xor i64 " + atext + ", " + btext);
            const std::string diff = tmp_expr("icmp slt i64 " + sx + ", 0");
            const std::string nz = tmp_expr("icmp ne i64 " + r + ", 0");
            const std::string addend =
                tmp_expr("select i1 " + diff + ", i64 " + btext + ", i64 0");
            const std::string adj = tmp_expr("add i64 " + r + ", " + addend);
            const std::string res =
                tmp_expr("select i1 " + nz + ", i64 " + adj + ", i64 " + r);
            Emitted e;
            e.ty = "i64";
            e.text = res;
            e.uniform = a.uniform && b.uniform;
            *out = e;
            return true;
        }
        if (is_float && t->width == 32 && op == OpFDiv &&
            b.float_constant && b.float_value != 0.0f &&
            b.float_value == b.float_value) {
            // The bounded AISA FPU has no FDIV unit.  Fold division by a
            // nonzero finite literal into multiplication by its pre-rounded
            // reciprocal; this keeps RTL shader paths free of unsupported
            // FDIV while staying within SPIR-V's FP division tolerance.
            uint32_t rb = 0;
            const float inv = 1.0f / b.float_value;
            std::memcpy(&rb, &inv, 4);
            Emitted e;
            e.ty = "float";
            e.text = tmp_expr("fmul float " + a.text + ", " +
                              float_literal_bits(rb));
            e.uniform = a.uniform && b.uniform;
            *out = e;
            return true;
        }
        const std::string text = tmp_expr(
            std::string(iop) + " " + ty + " " + atext + ", " + btext);
        Emitted e;
        e.ty = ty;
        e.text = text;
        e.uniform = a.uniform && b.uniform;
        if (is_float && (op == OpFAdd || op == OpFSub || op == OpFMul)) {
            e.deriv_uses_flat = a.deriv_uses_flat || b.deriv_uses_flat;
            std::string ax, ay, bx, by;
            if (value_derivative(a, false, &ax, error) &&
                value_derivative(a, true, &ay, error) &&
                value_derivative(b, false, &bx, error) &&
                value_derivative(b, true, &by, error)) {
                if (op == OpFMul) {
                    // Product rule: d(a*b) = da*b + a*db.  `opt` folds the
                    // constant half of the usual coordinate scaling.
                    const std::string gx0 =
                        tmp_expr("fmul float " + ax + ", " + b.text);
                    const std::string gx1 =
                        tmp_expr("fmul float " + a.text + ", " + bx);
                    const std::string gy0 =
                        tmp_expr("fmul float " + ay + ", " + b.text);
                    const std::string gy1 =
                        tmp_expr("fmul float " + a.text + ", " + by);
                    e.gx = tmp_expr("fadd float " + gx0 + ", " + gx1);
                    e.gy = tmp_expr("fadd float " + gy0 + ", " + gy1);
                } else {
                    const char* gop = op == OpFAdd ? "fadd" : "fsub";
                    e.gx = tmp_expr(std::string(gop) + " float " + ax + ", " +
                                    bx);
                    e.gy = tmp_expr(std::string(gop) + " float " + ay + ", " +
                                    by);
                }
            }
            // Otherwise the gradient stays unknown; an implicit texture
            // sample that depends on this value fails loudly.
        }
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
        // Ordered/unordered IEEE predicates lowered through the ordered AISA
        // FSETP forms (plus boolean inversion) so NaN behaves per SPIR-V:
        // `ueq` = false only when strictly less or greater; `une` = !(oeq);
        // `one` = strictly less or greater; unordered <,<=,>,>= are negations
        // of the complementary ordered relation.
        bool invert = false;
        bool ordered_ne = false;
        bool unordered_eq = false;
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
            case OpFOrdNotEqual: is_float = true; ordered_ne = true; break;
            case OpFOrdLessThan: pred = "olt"; is_float = true; break;
            case OpFOrdGreaterThan: pred = "ogt"; is_float = true; break;
            case OpFOrdLessThanEqual: pred = "ole"; is_float = true; break;
            case OpFOrdGreaterThanEqual: pred = "oge"; is_float = true; break;
            case OpFUnordEqual: is_float = true; unordered_eq = true; break;
            case OpFUnordNotEqual:
                pred = "oeq"; is_float = true; invert = true; break;
            case OpFUnordLessThan:
                pred = "oge"; is_float = true; invert = true; break;
            case OpFUnordGreaterThan:
                pred = "ole"; is_float = true; invert = true; break;
            case OpFUnordLessThanEqual:
                pred = "ogt"; is_float = true; invert = true; break;
            case OpFUnordGreaterThanEqual:
                pred = "olt"; is_float = true; invert = true; break;
            default:
                return fail(error, "unsupported comparison opcode " +
                                       std::to_string(ins.op));
        }
        auto scalar_compare = [&](const Emitted& ca, const Emitted& cb,
                                  Emitted* out) -> bool {
            if (is_float && (ca.ty == "i16" || cb.ty == "i16") &&
                !storage16_.float16_cap)
                return fail(error,
                            "comparison on 16-bit floats requires the Float16 "
                            "capability");
            if (ca.ty == "i64" || cb.ty == "i64") {
                if (ca.ty != "i64" || cb.ty != "i64" || is_float)
                    return fail(error,
                                "64-bit integer comparisons require both "
                                "operands to be 64-bit integers");
            }
            std::string at = ca.text, bt = cb.text;
            std::string aty = ca.ty;
            if (is_float && aty == "i16") {
                at = f16_to_f32_value(ca.text);
                bt = f16_to_f32_value(cb.text);
                aty = "float";
            }
            std::string expr;
            if (ordered_ne) {
                const std::string lt = tmp_expr(
                    "fcmp olt " + aty + " " + at + ", " + bt);
                const std::string gt = tmp_expr(
                    "fcmp ogt " + aty + " " + at + ", " + bt);
                expr = tmp_expr("or i1 " + lt + ", " + gt);
            } else if (unordered_eq) {
                const std::string lt = tmp_expr(
                    "fcmp olt " + aty + " " + at + ", " + bt);
                const std::string gt = tmp_expr(
                    "fcmp ogt " + aty + " " + at + ", " + bt);
                const std::string any = tmp_expr("or i1 " + lt + ", " + gt);
                expr = tmp_expr("xor i1 " + any + ", true");
            } else {
                const std::string raw =
                    std::string(is_float ? "fcmp " : "icmp ") + pred + " " +
                    aty + " " + at + ", " + bt;
                const std::string r = tmp_expr(raw);
                expr = invert ? tmp_expr("xor i1 " + r + ", true") : r;
            }
            Emitted e;
            e.ty = "i1";
            e.uniform = ca.uniform && cb.uniform;
            e.text = expr;
            *out = e;
            return true;
        };
        if (a.is_vector() || b.is_vector()) {
            if (!a.is_vector() || !b.is_vector() || a.count() != b.count())
                return fail(error,
                            "vector comparison requires equal vector sizes");
            Emitted out;
            out.ty = "i1";
            out.uniform = a.uniform && b.uniform;
            for (uint32_t c = 0; c < a.count(); ++c) {
                Emitted ce;
                if (!scalar_compare(a.comp(c), b.comp(c), &ce))
                    return false;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
        Emitted e;
        if (!scalar_compare(a, b, &e)) return false;
        values_[result_id] = e;
        return true;
    }

    bool float_class_insn(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpIsNan/OpIsInf");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "OpIsNan/OpIsInf has an unknown type");
        Emitted v;
        if (!operand(ins.args[2], &v, error)) return false;
        if ((v.ty == "i16" || (v.is_vector() && v.comp(0).ty == "i16")) &&
            !storage16_.float16_cap)
            return fail(error, "16-bit float classification requires the "
                               "Float16 capability");
        auto scalar = [&](const Emitted& in, Emitted* out) -> bool {
            if (in.ty != "float" && in.ty != "i16")
                return fail(error, "OpIsNan/OpIsInf needs 32-bit float "
                                   "operands");
            std::string f = in.text;
            if (in.ty == "i16")
                f = f16_to_f32_value(in.text);
            // IEEE-754 binary32 classification from the exponent/mantissa
            // fields (avoids a magnitude mask that LLVM folds into FP fabs).
            const std::string bits =
                tmp_expr("bitcast float " + f + " to i32");
            const std::string exp = tmp_expr(
                "and i32 " +
                tmp_expr("lshr i32 " + bits + ", 23") + ", 255");
            const std::string mant =
                tmp_expr("and i32 " + bits + ", 8388607");
            out->ty = "i1";
            out->uniform = in.uniform;
            if (ins.op == OpIsNan) {
                const std::string ff =
                    tmp_expr("icmp eq i32 " + exp + ", 255");
                const std::string nz =
                    tmp_expr("icmp ne i32 " + mant + ", 0");
                out->text = tmp_expr("and i1 " + ff + ", " + nz);
            } else if (ins.op == OpIsInf) {
                const std::string ff =
                    tmp_expr("icmp eq i32 " + exp + ", 255");
                const std::string z =
                    tmp_expr("icmp eq i32 " + mant + ", 0");
                out->text = tmp_expr("and i1 " + ff + ", " + z);
            } else if (ins.op == OpIsFinite) {
                out->text = tmp_expr("icmp ne i32 " + exp + ", 255");
            } else if (ins.op == OpIsNormal) {
                const std::string nz =
                    tmp_expr("icmp ne i32 " + exp + ", 0");
                const std::string ni =
                    tmp_expr("icmp ne i32 " + exp + ", 255");
                out->text = tmp_expr("and i1 " + nz + ", " + ni);
            } else {
                out->text = tmp_expr("icmp slt i32 " + bits + ", 0");
            }
            return true;
        };
        if (rt->kind == Type::Vector) {
            if (!v.is_vector() || v.count() != rt->count)
                return fail(error, "OpIsNan/OpIsInf vector width mismatch");
            Emitted out;
            out.ty = "i1";
            out.uniform = v.uniform;
            for (uint32_t c = 0; c < rt->count; ++c) {
                Emitted ce;
                if (!scalar(v.comp(c), &ce)) return false;
                out.comps.push_back(ce);
                out.uniform = out.uniform && ce.uniform;
            }
            values_[result_id] = out;
            return true;
        }
        if (rt->kind != Type::Bool)
            return fail(error, "OpIsNan/OpIsInf result must be bool");
        Emitted out;
        if (!scalar(v, &out)) return false;
        values_[result_id] = out;
        return true;
    }

    bool select(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5) return fail(error, "malformed OpSelect");
        Emitted c, a, b;
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "select has an unknown type");
        if (!require_full_16bit_cap(result_type, "OpSelect", error))
            return false;
        if (!operand(ins.args[2], &c, error)) return false;
        Emitted out;
        if (rt->kind == Type::Pointer) {
            if (!validate_pointer_value_type(result_type,
                                             "OpSelect pointer", error))
                return false;
            if (c.ty != "i1" || c.is_vector())
                return fail(error,
                            "pointer select condition must be a scalar bool");
            std::string a_addr, a_base, a_end, a_wg;
            std::string b_addr, b_base, b_end, b_wg;
            const uint32_t sc = rt->width;
            if (sc == StorageStorageBuffer) {
                auto oit = ptr_origin_.find(result_id);
                const uint32_t rorigin =
                    oit == ptr_origin_.end() ? 0u : oit->second;
                if (opts_.robust_buffer_access && rorigin != 0) {
                    std::string ai, bi;
                    if (!pointer_address_component(ins.args[3], result_type,
                                                   &ai, error) ||
                        !pointer_address_component(ins.args[4], result_type,
                                                   &bi, error))
                        return false;
                    const std::string addr = tmp_expr(
                        "select i1 " + c.text + ", i64 " + ai + ", i64 " + bi);
                    Ptr np;
                    np.space = Ptr::Space::Storage;
                    np.storage = StorageStorageBuffer;
                    np.cur_type = rt->elem;
                    np.pointer_value_ready = true;
                    np.variable_pointer = true;
                    np.origin_var = rorigin;
                    np.val_addr = addr;
                    ptrs_[result_id] = np;
                    return true;
                }
            }
            if (!pointer_value_components(ins.args[3], result_type, &a_addr,
                                          &a_base, &a_end, &a_wg, error) ||
                !pointer_value_components(ins.args[4], result_type, &b_addr,
                                          &b_base, &b_end, &b_wg, error))
                return false;
            if (sc == StorageStorageBuffer) {
                auto oit = ptr_origin_.find(result_id);
                const uint32_t rorigin =
                    oit == ptr_origin_.end() ? 0u : oit->second;
                const std::string addr = tmp_expr(
                    "select i1 " + c.text + ", i64 " + a_addr + ", i64 " +
                    b_addr);
                std::string base, end;
                if (opts_.robust_buffer_access) {
                    if (a_base == b_base) {
                        base = a_base;
                    } else {
                        base = tmp_expr("select i1 " + c.text + ", i64 " +
                                        a_base + ", i64 " + b_base);
                    }
                    if (a_end == b_end) {
                        end = a_end;
                    } else {
                        end = tmp_expr("select i1 " + c.text + ", i64 " +
                                       a_end + ", i64 " + b_end);
                    }
                }
                Ptr np;
                if (!pointer_from_components(result_type, addr, base, end, "",
                                             &np, error))
                    return false;
                np.origin_var = rorigin;
                ptrs_[result_id] = np;
                return true;
            }
            if (sc == StorageWorkgroup) {
                const std::string wg = tmp_expr(
                    "select i1 " + c.text + ", i32 " + a_wg + ", i32 " + b_wg);
                Ptr np;
                if (!pointer_from_components(result_type, "", "", "", wg, &np,
                                             error))
                    return false;
                ptrs_[result_id] = np;
                return true;
            }
            // PhysicalStorageBuffer: preserve the existing raw 64-bit select.
            const std::string text = tmp_expr(
                "select i1 " + c.text + ", i64 " + a_addr + ", i64 " + b_addr);
            Ptr np;
            if (!pointer_from_components(result_type, text, "", "", "", &np,
                                         error))
                return false;
            ptrs_[result_id] = np;
            Emitted iv;
            iv.ty = "i64";
            iv.text = text;
            values_[result_id] = iv;
            return true;
        }
        if (!operand(ins.args[3], &a, error) ||
            !operand(ins.args[4], &b, error))
            return false;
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
            // Raw i16 includes both int16 and binary16 values; OpSelect
            // returns one operand unchanged (no FP conversion, no NaN
            // canonicalisation).  Keeping it integer avoids the RTL-
            // unsupported F2F.F32/F2F.F16 path in compute subgroup shaders.
            out->ty = "i16";
            out->text = tmp_expr("select i1 " + c.text + ", i16 " + a.text +
                                 ", i16 " + b.text);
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
        bool round_to_zero = false;
        auto rdit = decorations_.find(result_id);
        if (rdit != decorations_.end() && rdit->second.has_fp_rounding)
            round_to_zero = rdit->second.fp_rounding != 0;
        if (rt->kind == Type::Vector) {
            Emitted out;
            out.ty = llvm_scalar(*type_of(rt->elem));
            for (uint32_t k = 0; k < rt->count; ++k) {
                Emitted ce;
                if (!convert_scalar(ins.op, rt->elem, a.comp(k),
                                    round_to_zero, &ce, error))
                    return false;
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (rt->kind == Type::Coop)
            return fail(error, "cannot convert to a cooperative matrix type");
        Emitted out;
        if (!convert_scalar(ins.op, result_type, a, round_to_zero, &out,
                            error))
            return false;
        values_[result_id] = out;
        return true;
    }

    // Exact 64-bit integer <-> binary32 conversions emitted as integer
    // bit-manipulation sequences.  This keeps the operation portable across
    // the RefBackend and the RTL SimBackend without relying on the unimplemented
    // F2I64/I2F64 FP words; integer->float rounds to nearest even and
    // float->integer truncates toward zero with the same saturating bounds as
    // the 32-bit conversions (NaN -> 0).
    bool emit_i64_to_f32(const Emitted& a, bool is_signed, Emitted* out,
                         std::string* error) {
        if (a.ty != "i64")
            return fail(error, "64-bit integer to float conversion needs an "
                               "i64 operand");
        std::string mag = a.text;
        std::string sign_pred;
        if (is_signed) {
            sign_pred =
                tmp_expr("icmp slt i64 " + a.text + ", 0");
            const std::string neg = tmp_expr("sub i64 0, " + a.text);
            mag = tmp_expr("select i1 " + sign_pred + ", i64 " + neg +
                           ", i64 " + a.text);
        }
        const std::string lo = tmp_expr("trunc i64 " + mag + " to i32");
        const std::string hi_sh = tmp_expr("lshr i64 " + mag + ", 32");
        const std::string hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
        const std::string clz_lo =
            tmp_expr("call i32 @aurora.clz(i32 " + lo + ")");
        const std::string clz_hi =
            tmp_expr("call i32 @aurora.clz(i32 " + hi + ")");
        const std::string hi_zero = tmp_expr("icmp eq i32 " + hi + ", 0");
        const std::string p_hi = tmp_expr("sub i32 63, " + clz_hi);
        const std::string p_lo = tmp_expr("sub i32 31, " + clz_lo);
        const std::string p = tmp_expr("select i1 " + hi_zero + ", i32 " +
                                       p_lo + ", i32 " + p_hi);
        const std::string is_small =
            tmp_expr("icmp sle i32 " + p + ", 23");

        const std::string one64 = tmp_expr("add i64 0, 1");
        const std::string sh_i = tmp_expr("sub i32 " + p + ", 23");
        const std::string sh_m = tmp_expr("and i32 " + sh_i + ", 63");
        const std::string sh64 = tmp_expr("zext i32 " + sh_m + " to i64");
        const std::string keep = tmp_expr("lshr i64 " + mag + ", " + sh64);
        const std::string one_sh = tmp_expr("shl i64 " + one64 + ", " + sh64);
        const std::string rem_mask = tmp_expr("sub i64 " + one_sh + ", 1");
        const std::string rem = tmp_expr("and i64 " + mag + ", " + rem_mask);
        const std::string sh_m1_i = tmp_expr("sub i64 " + sh64 + ", 1");
        const std::string sh_m1 = tmp_expr("and i64 " + sh_m1_i + ", 63");
        const std::string half = tmp_expr("shl i64 " + one64 + ", " + sh_m1);
        const std::string rm_gt = tmp_expr("icmp ugt i64 " + rem + ", " +
                                           half);
        const std::string rm_eq = tmp_expr("icmp eq i64 " + rem + ", " +
                                           half);
        const std::string odd = tmp_expr("and i64 " + keep + ", 1");
        const std::string tie = tmp_expr("select i1 " + rm_eq + ", i64 " +
                                         odd + ", i64 0");
        const std::string inc = tmp_expr("select i1 " + rm_gt +
                                         ", i64 1, i64 " + tie);
        const std::string keep_r = tmp_expr("add i64 " + keep + ", " + inc);
        const std::string carry =
            tmp_expr("icmp uge i64 " + keep_r + ", 16777216");
        const std::string keep_f = tmp_expr("select i1 " + carry +
                                            ", i64 8388608, i64 " + keep_r);
        const std::string p_plus = tmp_expr("add i32 " + p + ", 1");
        const std::string p_adj = tmp_expr("select i1 " + carry + ", i32 " +
                                           p_plus + ", i32 " + p);
        const std::string exp_h_i = tmp_expr("add i32 " + p_adj + ", 127");
        const std::string exp_h = tmp_expr("shl i32 " + exp_h_i + ", 23");
        const std::string mant_h64 =
            tmp_expr("and i64 " + keep_f + ", 8388607");
        const std::string mant_h =
            tmp_expr("trunc i64 " + mant_h64 + " to i32");
        const std::string bits_h =
            tmp_expr("or i32 " + exp_h + ", " + mant_h);

        const std::string left_i = tmp_expr("sub i32 23, " + p);
        const std::string left_m = tmp_expr("and i32 " + left_i + ", 63");
        const std::string left64 = tmp_expr("zext i32 " + left_m + " to i64");
        const std::string mag_l = tmp_expr("shl i64 " + mag + ", " + left64);
        const std::string mant_l64 =
            tmp_expr("and i64 " + mag_l + ", 8388607");
        const std::string mant_l =
            tmp_expr("trunc i64 " + mant_l64 + " to i32");
        const std::string exp_l_i = tmp_expr("add i32 " + p + ", 127");
        const std::string exp_l = tmp_expr("shl i32 " + exp_l_i + ", 23");
        const std::string bits_l =
            tmp_expr("or i32 " + exp_l + ", " + mant_l);
        std::string bits = tmp_expr("select i1 " + is_small + ", i32 " +
                                    bits_l + ", i32 " + bits_h);
        if (is_signed) {
            const std::string sgn = tmp_expr("select i1 " + sign_pred +
                                             ", i32 -2147483648, i32 0");
            bits = tmp_expr("or i32 " + bits + ", " + sgn);
        }
        const std::string mag_zero =
            tmp_expr("icmp eq i64 " + mag + ", 0");
        const std::string bits_z = tmp_expr("select i1 " + mag_zero +
                                            ", i32 0, i32 " + bits);
        out->ty = "float";
        out->uniform = a.uniform;
        out->text = tmp_expr("bitcast i32 " + bits_z + " to float");
        return true;
    }

    bool emit_f32_to_i64(const Emitted& a, bool is_signed, Emitted* out,
                         std::string* error) {
        if (a.ty != "float")
            return fail(error, "float to 64-bit integer conversion needs a "
                               "32-bit float operand");
        const std::string bits =
            tmp_expr("bitcast float " + a.text + " to i32");
        const std::string sign = tmp_expr("lshr i32 " + bits + ", 31");
        const std::string sign_neg =
            tmp_expr("icmp ne i32 " + sign + ", 0");
        const std::string absb =
            tmp_expr("and i32 " + bits + ", 2147483647");
        const std::string exp = tmp_expr("lshr i32 " + absb + ", 23");
        const std::string frac = tmp_expr("and i32 " + absb + ", 8388607");
        const std::string is_ff = tmp_expr("icmp eq i32 " + exp + ", 255");
        const std::string frac_nz = tmp_expr("icmp ne i32 " + frac + ", 0");
        const std::string e_raw = tmp_expr("sub i32 " + exp + ", 127");
        const std::string e_neg = tmp_expr("icmp slt i32 " + e_raw + ", 0");
        const std::string e_pos =
            tmp_expr("select i1 " + e_neg + ", i32 0, i32 " + e_raw);
        const std::string mant = tmp_expr("or i32 " + frac + ", 8388608");
        const std::string mant64 = tmp_expr("zext i32 " + mant + " to i64");
        const std::string e_ge23 =
            tmp_expr("icmp sge i32 " + e_pos + ", 23");
        const std::string lsh_i = tmp_expr("sub i32 " + e_pos + ", 23");
        const std::string lsh_m = tmp_expr("and i32 " + lsh_i + ", 63");
        const std::string lsh = tmp_expr("zext i32 " + lsh_m + " to i64");
        const std::string rsh_i = tmp_expr("sub i32 23, " + e_pos);
        const std::string rsh_m = tmp_expr("and i32 " + rsh_i + ", 63");
        const std::string rsh = tmp_expr("zext i32 " + rsh_m + " to i64");
        const std::string mag_l =
            tmp_expr("shl i64 " + mant64 + ", " + lsh);
        const std::string mag_r =
            tmp_expr("lshr i64 " + mant64 + ", " + rsh);
        const std::string mag = tmp_expr("select i1 " + e_ge23 + ", i64 " +
                                         mag_l + ", i64 " + mag_r);

        std::string finite;
        std::string inf_val;
        if (is_signed) {
            const std::string neg_mag = tmp_expr("sub i64 0, " + mag);
            const std::string norm =
                tmp_expr("select i1 " + sign_neg + ", i64 " + neg_mag +
                         ", i64 " + mag);
            const std::string zero =
                tmp_expr("select i1 " + e_neg + ", i64 0, i64 " + norm);
            const std::string e_big =
                tmp_expr("icmp sge i32 " + e_pos + ", 63");
            const std::string sat = tmp_expr(
                "select i1 " + sign_neg +
                ", i64 -9223372036854775808, i64 9223372036854775807");
            finite = tmp_expr("select i1 " + e_big + ", i64 " + sat +
                              ", i64 " + zero);
            inf_val = sat;
        } else {
            const std::string sat =
                tmp_expr("select i1 " + sign_neg + ", i64 0, i64 -1");
            const std::string small =
                tmp_expr("select i1 " + e_neg + ", i64 0, i64 " + mag);
            const std::string finite_neg =
                tmp_expr("select i1 " + sign_neg + ", i64 0, i64 " + small);
            const std::string e_big =
                tmp_expr("icmp sge i32 " + e_pos + ", 64");
            finite = tmp_expr("select i1 " + e_big + ", i64 " + sat +
                              ", i64 " + finite_neg);
            inf_val = sat;
        }
        const std::string ff_val =
            tmp_expr("select i1 " + frac_nz + ", i64 0, i64 " + inf_val);
        out->ty = "i64";
        out->uniform = a.uniform;
        out->text = tmp_expr("select i1 " + is_ff + ", i64 " + ff_val +
                             ", i64 " + finite);
        return true;
    }

    bool convert_scalar(uint16_t op, uint32_t type_id, const Emitted& a,
                        bool round_to_zero, Emitted* out,
                        std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "conversion result has an unknown type");
        if (a.ty == "double" || (t->kind == Type::Float && t->width == 64))
            return fail(error, "64-bit floating point (Float64) is not "
                               "supported by the Aurora shader subset");
        if (op == OpSNegate || op == OpFNegate) {
            if (!require_full_16bit_cap(type_id, "unary negation", error))
                return false;
        }
        out->uniform = a.uniform;
        switch (op) {
            case OpBitcast: {
                if ((t->kind == Type::Float && t->width == 64) ||
                    a.ty == "double")
                    return fail(error, "64-bit floating point (Float64) is "
                                       "not supported by the Aurora shader "
                                       "subset");
                // 16-bit bitcasts: integer SSA values are promoted to i32
                // (signedness normalized), float16 is carried as raw i16.
                if (t->kind == Type::Float && t->width == 16) {
                    if (a.ty == "i16") {
                        out->ty = "i16";
                        out->text = tmp_expr("add i16 " + a.text + ", 0");
                        return true;
                    }
                    if (a.ty == "i32") {
                        out->ty = "i16";
                        out->text = tmp_expr("trunc i32 " + a.text +
                                             " to i16");
                        return true;
                    }
                    return fail(error,
                                "OpBitcast to a 16-bit float requires a "
                                "16-bit integer or 16-bit float operand");
                }
                if (t->kind == Type::Int && t->width == 16) {
                    if (a.ty != "i16" && a.ty != "i32")
                        return fail(error,
                                    "OpBitcast to a 16-bit integer requires a "
                                    "16-bit integer or 16-bit float operand");
                    const std::string raw =
                        a.ty == "i16"
                            ? a.text
                            : tmp_expr("trunc i32 " + a.text + " to i16");
                    out->ty = "i32";
                    out->text = tmp_expr(
                        std::string(t->is_signed ? "sext i16 " : "zext i16 ") +
                        raw + " to i32");
                    return true;
                }
                if (t->kind == Type::Float && t->width == 32 &&
                    a.ty == "i32") {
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
                if ((t->kind == Type::Int && t->width == 64 &&
                     a.ty != "i64") ||
                    (t->kind == Type::Float && t->width == 32 &&
                     a.ty != "float" && a.ty != "i32"))
                    return fail(error, "OpBitcast operand and result widths "
                                       "do not match");
                out->ty = a.ty;
                out->text = tmp_expr("add " + a.ty + " " + a.text + ", 0");
                return true;
            }
            case OpSNegate:
                if (a.ty == "i64") {
                    out->ty = "i64";
                    out->text = tmp_expr("sub i64 0, " + a.text);
                    return true;
                }
                {
                    const std::string neg =
                        tmp_expr("sub i32 0, " + a.text);
                    out->ty = "i32";
                    if (t->kind == Type::Int && t->width < 32) {
                        const uint32_t w = t->width;
                        const std::string raw = tmp_expr(
                            "trunc i32 " + neg + " to i" +
                            std::to_string(w));
                        out->text = tmp_expr(
                            (t->is_signed ? "sext i" : "zext i") +
                            std::to_string(w) + " " + raw + " to i32");
                    } else {
                        out->text = neg;
                    }
                    return true;
                }
            case OpFNegate:
                if (a.ty == "i16") {
                    out->ty = "i16";
                    out->text = tmp_expr("xor i16 " + a.text + ", 32768");
                } else {
                    out->ty = "float";
                    out->text = tmp_expr("fneg float " + a.text);
                    out->deriv_uses_flat = a.deriv_uses_flat;
                    std::string ax, ay;
                    if (value_derivative(a, false, &ax, error) &&
                        value_derivative(a, true, &ay, error)) {
                        out->gx = tmp_expr("fneg float " + ax);
                        out->gy = tmp_expr("fneg float " + ay);
                    }
                }
                return true;
            case OpFConvert:
                if (a.ty == "i16" && t->kind == Type::Float &&
                    t->width == 32) {
                    out->ty = "float";
                    out->text = f16_to_f32_value(a.text);
                    return true;
                }
                if (a.ty == "float" && t->kind == Type::Float &&
                    t->width == 16) {
                    out->ty = "i16";
                    out->text = f32_to_f16_value(a.text, round_to_zero);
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
                if (t->kind != Type::Float ||
                    (t->width != 32 && t->width != 16))
                    return fail(error, "OpConvertSToF/UToF supports only a "
                                       "16/32-bit float result");
                if (a.ty == "double")
                    return fail(error, "64-bit floating point (Float64) is "
                                       "not supported by the Aurora shader "
                                       "subset");
                {
                    const bool sgn = op == OpConvertSToF;
                    std::string f32;
                    if (a.ty == "i64") {
                        Emitted mid;
                        if (!emit_i64_to_f32(a, sgn, &mid, error))
                            return false;
                        f32 = mid.text;
                    } else {
                        f32 = tmp_expr(std::string(sgn ? "sitofp" : "uitofp") +
                                       " " + a.ty + " " + a.text +
                                       " to float");
                    }
                    if (t->width == 16) {
                        out->ty = "i16";
                        out->text = f32_to_f16_value(f32, round_to_zero);
                    } else {
                        out->ty = "float";
                        out->text = f32;
                    }
                }
                return true;
            case OpConvertFToS:
            case OpConvertFToU: {
                if (t->kind != Type::Int)
                    return fail(error, "OpConvertFToS/FToU result must be "
                                       "integer");
                if (a.ty == "double")
                    return fail(error, "64-bit floating point (Float64) is "
                                       "not supported by the Aurora shader "
                                       "subset");
                if (a.ty == "i16") {
                    // half values are carried as raw i16 bits; widen to f32
                    // before the integer conversion.
                    Emitted f;
                    f.ty = "float";
                    f.uniform = a.uniform;
                    f.text = f16_to_f32_value(a.text);
                    return convert_scalar(op, type_id, f, round_to_zero, out,
                                          error);
                }
                if (t->width == 64)
                    return emit_f32_to_i64(
                        a, op == OpConvertFToS, out, error);
                out->ty = "i32";
                const std::string converted = tmp_expr(
                    std::string(op == OpConvertFToS ? "fptosi" : "fptoui") +
                    " " + a.ty + " " + a.text + " to i32");
                if (t->width < 32) {
                    const std::string raw =
                        tmp_expr("trunc i32 " + converted + " to i" +
                                 std::to_string(t->width));
                    out->text = tmp_expr(
                        std::string(op == OpConvertFToS ? "sext i" : "zext i") +
                        std::to_string(t->width) + " " + raw + " to i32");
                } else {
                    out->text = converted;
                }
                return true;
            }
            case OpSConvert:
            case OpUConvert:
                if (t->kind != Type::Int ||
                    (t->width != 8 && t->width != 16 && t->width != 32 &&
                     t->width != 64))
                    return fail(error, "SConvert/UConvert result must be an "
                                       "8/16/32/64-bit integer");
                if (t->width <= 32) {
                    out->ty = "i32";
                    std::string base;
                    if (a.ty == "i64") {
                        base = tmp_expr("trunc i64 " + a.text +
                                        " to i32");
                    } else if (a.ty == "i32") {
                        base = a.text;
                    } else if (a.ty == "i16" || a.ty == "i8") {
                        base = tmp_expr("zext " + a.ty + " " + a.text +
                                        " to i32");
                    } else {
                        return fail(error, "SConvert/UConvert unsupported "
                                           "source type " + a.ty);
                    }
                    if (t->width < 32) {
                        const std::string raw = tmp_expr(
                            "trunc i32 " + base + " to i" +
                            std::to_string(t->width));
                        const bool sign =
                            op == OpSConvert || t->is_signed;
                        out->text = tmp_expr(
                            (sign ? "sext i" : "zext i") +
                            std::to_string(t->width) + " " + raw +
                            " to i32");
                    } else {
                        out->text = tmp_expr("add i32 " + base + ", 0");
                    }
                    return true;
                }
                out->ty = "i64";
                if (a.ty == "i64") {
                    out->text = tmp_expr("add i64 " + a.text + ", 0");
                } else if (a.ty == "i32" || a.ty == "i16" || a.ty == "i8") {
                    out->text = tmp_expr(
                        std::string(op == OpSConvert ? "sext" : "zext") +
                        " " + a.ty + " " + a.text + " to i64");
                } else {
                    return fail(error, "SConvert/UConvert unsupported source "
                                       "type " + a.ty);
                }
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
        if (!rt ||
            (rt->kind != Type::Vector && rt->kind != Type::Matrix &&
             rt->kind != Type::Array))
            return fail(error,
                        "OpCompositeConstruct supports vectors, matrices and "
                        "arrays");
        Emitted out;
        if (rt->kind == Type::Matrix) {
            const Type* col = type_of(rt->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "matrix constructor has a bad column type");
            out.matrix = true;
            out.rows = col->count;
            out.ty = llvm_scalar(*type_of(col->elem));
        } else if (rt->kind == Type::Array) {
            if (rt->count == 0)
                return fail(error, "array constructor has unknown length");
            const Type* st = scalar_of(rt);
            if (!st) return fail(error, "array constructor has no scalar type");
            out.array_value = true;
            out.array_count = rt->count;
            out.ty = promoted_ty(*st);
        } else {
            out.ty = llvm_scalar(*type_of(rt->elem));
        }
        for (size_t k = 2; k < ins.args.size(); ++k) {
            Emitted c;
            if (!operand(ins.args[k], &c, error)) return false;
            if (c.is_vector() || c.is_matrix() || c.is_array())
                for (const Emitted& part : c.comps) out.comps.push_back(part);
            else
                out.comps.push_back(c);
        }
        const uint32_t expect =
            rt->kind == Type::Matrix
                ? rt->count * out.rows
                : (rt->kind == Type::Array ? value_scalars(rt) : rt->count);
        if (out.comps.size() != expect)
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
            if (cur.tuple) {
                if (idx >= 2)
                    return fail(error, "aggregate extract index out of range");
                cur = cur.comps[idx];
                continue;
            }
            if (cur.is_matrix()) {
                if (idx >= cur.comps.size() / cur.rows)
                    return fail(error, "matrix extract column out of range");
                Emitted col;
                col.ty = cur.ty;
                col.uniform = cur.uniform;
                const uint32_t rows = cur.rows;
                for (uint32_t r = 0; r < rows; ++r) {
                    col.comps.push_back(cur.comps[idx * rows + r]);
                    col.uniform = col.uniform && col.comps.back().uniform;
                }
                cur = col;
                continue;
            }
            if (cur.is_array()) {
                if (idx >= cur.array_count)
                    return fail(error, "array extract index out of range");
                const Type* rt = type_of(ins.args[0]);
                const uint32_t part = rt ? value_scalars(rt) : 0;
                if (part == 0 ||
                    (static_cast<size_t>(idx) + 1) * part > cur.comps.size())
                    return fail(error, "array extract result type mismatch");
                if (part == 1 && rt->kind != Type::Array) {
                    cur = cur.comps[idx];
                } else {
                    Emitted sub;
                    sub.ty = cur.ty;
                    sub.uniform = cur.uniform;
                    sub.array_value = rt->kind == Type::Array;
                    sub.array_count = rt->kind == Type::Array ? rt->count : 0;
                    for (uint32_t j = 0; j < part; ++j) {
                        const Emitted& c = cur.comps[idx * part + j];
                        sub.comps.push_back(c);
                        sub.uniform = sub.uniform && c.uniform;
                    }
                    cur = sub;
                }
                continue;
            }
            if (!cur.is_vector())
                return fail(error,
                            "OpCompositeExtract path is not a vector/matrix");
            if (idx >= cur.comps.size())
                return fail(error, "composite extract index out of range");
            cur = cur.comps[idx];
        }
        values_[result_id] = cur;
        return true;
    }

    // OpVectorShuffle with constant component selectors.  glslang emits this
    // for swizzles such as `.xyz` and for vector construction from mixed
    // sources; a 0xFFFFFFFF selector is an undefined component and becomes
    // zero (the shader must not branch on it).
    // OpVectorExtractDynamic / OpVectorInsertDynamic: scalarised vectors use
    // a select chain over the components; an out-of-range index leaves the
    // original vector (SPIR-V leaves this undefined).
    bool vector_dynamic_index(const Insn& ins, std::string* error) {
        const bool insert = ins.op == OpVectorInsertDynamic;
        if (ins.args.size() < (insert ? 5u : 4u))
            return fail(error, "malformed dynamic vector instruction");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "dynamic vector has an unknown type");
        Emitted vec, idx;
        if (!operand(ins.args[2], &vec, error) ||
            !operand(ins.args[insert ? 4 : 3], &idx, error))
            return false;
        if (!vec.is_vector())
            return fail(error, "dynamic vector operand is not a vector");
        if (idx.is_vector() || (idx.ty != "i32" && idx.ty != "i64"))
            return fail(error, "dynamic vector index must be 32/64-bit "
                               "integer");
        const std::string i32 =
            idx.ty == "i64"
                ? tmp_expr("trunc i64 " + idx.text + " to i32")
                : idx.text;
        if (!insert) {
            Emitted cur = vec.comp(0);
            for (uint32_t k = 1; k < vec.count(); ++k) {
                const std::string eq =
                    tmp_expr("icmp eq i32 " + i32 + ", " +
                             std::to_string(k));
                Emitted sel;
                sel.ty = cur.ty;
                sel.uniform = vec.uniform && idx.uniform;
                sel.text = tmp_expr(
                    "select i1 " + eq + ", " + vec.comp(k).ty + " " +
                    vec.comp(k).text + ", " + cur.ty + " " + cur.text);
                cur = sel;
            }
            values_[result_id] = cur;
            return true;
        }
        if (rt->kind != Type::Vector || rt->count != vec.count())
            return fail(error, "dynamic vector insert result width mismatch");
        Emitted comp;
        if (!operand(ins.args[3], &comp, error)) return false;
        if (comp.is_vector() || comp.ty != vec.comp(0).ty)
            return fail(error, "dynamic vector insert component type "
                               "mismatch");
        Emitted out;
        out.ty = vec.ty;
        out.uniform = vec.uniform && comp.uniform && idx.uniform;
        for (uint32_t k = 0; k < vec.count(); ++k) {
            const std::string eq =
                tmp_expr("icmp eq i32 " + i32 + ", " + std::to_string(k));
            Emitted ce;
            ce.ty = vec.comp(k).ty;
            ce.uniform = out.uniform;
            ce.text = tmp_expr(
                "select i1 " + eq + ", " + comp.ty + " " + comp.text +
                ", " + vec.comp(k).ty + " " + vec.comp(k).text);
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    bool vector_shuffle(const Insn& ins, std::string* error) {
        if (ins.args.size() < 5)
            return fail(error, "malformed OpVectorShuffle");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Vector)
            return fail(error, "OpVectorShuffle result must be a vector");
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        if (!a.is_vector() || !b.is_vector())
            return fail(error, "OpVectorShuffle operands must be vectors");
        Emitted out;
        out.ty = llvm_scalar(*type_of(rt->elem));
        out.uniform = a.uniform && b.uniform;
        for (size_t k = 4; k < ins.args.size(); ++k) {
            const uint32_t sel = ins.args[k];
            if (sel == 0xFFFFFFFFu) {
                Emitted zero;
                zero.ty = out.ty;
                zero.text = zero_literal(out.ty);
                out.comps.push_back(zero);
                continue;
            }
            const Emitted* src = nullptr;
            uint32_t idx = 0;
            if (sel < a.comps.size()) {
                src = &a;
                idx = sel;
            } else if (sel - a.comps.size() < b.comps.size()) {
                src = &b;
                idx = sel - static_cast<uint32_t>(a.comps.size());
            } else {
                return fail(error, "OpVectorShuffle selector out of range");
            }
            out.comps.push_back(src->comps[idx]);
        }
        if (out.comps.size() != rt->count)
            return fail(error, "OpVectorShuffle component count mismatch");
        values_[result_id] = out;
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
    // Sampled-image result type must match the OpTypeImage sampled type
    // exactly: vec4 for sampler2D, uvec4 for usampler2D, ivec4 for
    // isampler2D.  Integer texels are never converted to float.
    bool sampled_result_type(uint32_t type_id, bool is_int, bool is_signed,
                             const char* what, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Vector || t->count != 4)
            return fail(error, std::string(what) +
                                   " result must be a 4-component vector");
        const Type* e = type_of(t->elem);
        if (!is_int) {
            if (!e || e->kind != Type::Float || e->width != 32)
                return fail(error, std::string(what) +
                                       " result must be vec4 for a float "
                                       "sampled image");
            return true;
        }
        const char* want = is_signed ? "ivec4" : "uvec4";
        if (!e || e->kind != Type::Int || e->width != 32 ||
            e->is_signed != is_signed)
            return fail(error, std::string(what) + " result must be " + want +
                                   " for an integer sampled image (integer "
                                   "texels are not converted to float)");
        return true;
    }

    bool image_sample(const Insn& ins, bool explicit_lod, std::string* error) {
        const char* what =
            explicit_lod ? "OpImageSampleExplicitLod"
                         : "OpImageSampleImplicitLod";
        if (ins.args.size() < 4)
            return fail(error, std::string("malformed ") + what);
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (!image.sampled_image || image.image_only)
            return fail(error,
                        "OpImageSampleExplicitLod/ImplicitLod requires a "
                        "loaded combined `sampler2D`/`usampler2D`/`isampler2D`");
        if (!sampled_result_type(ins.args[0], image.sampled_int,
                                 image.sampled_signed, what, error))
            return false;
        const bool arrayed = image.sampled_arrayed;
        const bool cube = image.sampled_cube;
        const bool volume = image.sampled_volume;
        const bool one_d = image.sampled_1d;
        const uint32_t coord_min =
            one_d ? (arrayed ? 2u : 1u)
                  : (volume ? 3u : ((cube ? 3u : 2u) + (arrayed ? 1u : 0u)));
        const bool coord_shape_ok =
            coord_min == 1u ? (!coord.is_vector() || coord.count() >= 1u)
                            : (coord.is_vector() && coord.count() >= coord_min);
        if (!coord_shape_ok)
            return fail(error,
                        std::string(what) + " coordinate must be a " +
                            (one_d ? (arrayed ? "vec2 (u, layer)"
                                              : "scalar float (u)")
                                    : (volume ? "vec3 (u, v, w)"
                                              : (cube ? (arrayed
                                                             ? "vec4 (x, y, z, layer)"
                                                             : "vec3 (x, y, z)")
                                                      : (arrayed
                                                             ? "vec3 (u, v, layer)"
                                                             : "vec2")))));
        for (uint32_t k = 0; k < coord_min; ++k)
            if (coord.comp(k).ty != "float")
                return fail(error, std::string(what) +
                                       " coordinate components must be "
                                       "32-bit float");
        // G6.6r: explicit-LOD sampling accepts Lod (any finite float for
        // colour/Dref -> TXL; the historical constant +0.0 -> TEX) and Grad
        // (explicit screen-space gradients -> TEX.GRAD) operands.
        bool use_txl = false;
        bool use_explicit_grad = false;
        uint32_t lod_id = 0, gradx_id = 0, grady_id = 0;
        if (explicit_lod) {
            if (ins.args.size() < 6)
                return fail(error, std::string(what) +
                                       " requires an explicit Lod or Grad "
                                       "image operand");
            const uint32_t mask = ins.args[4];
            if (mask == 2u) {
                lod_id = ins.args[5];
                if (ins.args.size() > 6)
                    return fail(error, std::string(what) +
                                           " has trailing operands after Lod");
            } else if (mask == 4u) {
                if (ins.args.size() < 7)
                    return fail(error, std::string(what) +
                                           " Grad requires two derivative "
                                           "operands");
                use_explicit_grad = true;
                gradx_id = ins.args[5];
                grady_id = ins.args[6];
                if (ins.args.size() > 7)
                    return fail(error, std::string(what) +
                                           " has trailing operands after Grad");
            } else {
                return fail(error,
                            std::string(what) +
                                " supports only Lod or Grad image operands");
            }
        } else if (ins.args.size() > 4 && ins.args[4] != 0) {
            return fail(error,
                        "OpImageSampleImplicitLod image operands (bias, "
                        "gradients, offsets) are not supported");
        }
        Emitted lod_val;
        Emitted gradx, grady;
        if (explicit_lod && !use_explicit_grad) {
            if (!operand(lod_id, &lod_val, error)) return false;
            if (lod_val.is_vector() || lod_val.ty != "float")
                return fail(error, std::string(what) +
                                       " Lod operand must be a 32-bit float "
                                       "scalar");
            uint32_t bits = 0;
            if (!constant_u32(lod_id, &bits) || bits != 0u) use_txl = true;
        }
        if (use_explicit_grad) {
            if (!operand(gradx_id, &gradx, error) ||
                !operand(grady_id, &grady, error))
                return false;
            const uint32_t need =
                one_d ? 1u : ((volume || cube) ? 3u : 2u);
            const bool grad_shape_ok =
                need == 1u
                    ? ((!gradx.is_vector() || gradx.count() >= 1u) &&
                       (!grady.is_vector() || grady.count() >= 1u))
                    : (gradx.is_vector() && grady.is_vector() &&
                       gradx.count() >= need && grady.count() >= need);
            if (!grad_shape_ok)
                return fail(error, std::string(what) + " Grad operands must be " +
                                       (need == 3u ? "vec3 derivatives"
                                                   : (need == 1u
                                                          ? "scalar 1D derivatives"
                                                          : "vec2 derivatives")));
            for (uint32_t k = 0; k < need; ++k) {
                if (gradx.comp(k).ty != "float" ||
                    grady.comp(k).ty != "float")
                    return fail(error, std::string(what) +
                                           " Grad components must be 32-bit "
                                           "float");
            }
        }
        // Integer formats have no filtering or mip LODs: implicit-LOD
        // sampling (TEX.GRAD) and nonzero/dynamic explicit LOD are rejected
        // loudly instead of silently returning floats or picking a mip level.
        if (image.sampled_int && !explicit_lod)
            return fail(error,
                        "implicit-LOD sampling of integer sampled images is "
                        "not supported (use texelFetch or explicit Lod 0 with "
                        "nearest filtering)");
        if (image.sampled_int && (use_explicit_grad || use_txl))
            return fail(error,
                        "integer sampled images support only explicit Lod 0 "
                        "with nearest filtering (no Grad/nonzero TXL)");
        // G6.6f: implicit LOD is computed on the TMU from the UV gradients.
        // They come from the fragment derivative staging area, so the sampled
        // coordinate must trace back to a smooth/noperspective fragment input
        // (directly or through add/sub/mul/negate and vector composition).
        // G6.6k: cube implicit sampling uses the bounded TMU contract over the
        // derivatives of the x/y direction components (z derivatives are not
        // part of the bounded AISA operand block).
        std::string gxu, gxv, gyu, gyv;
        std::string gxw = "0.000000e+00", gyw = "0.000000e+00";
        if (use_explicit_grad) {
            gxu = gradx.comp(0).text;
            gyu = grady.comp(0).text;
            if (one_d) {
                gxv = "0.000000e+00";
                gyv = "0.000000e+00";
            } else {
                gxv = gradx.comp(1).text;
                gyv = grady.comp(1).text;
            }
            if (volume) {
                gxw = gradx.comp(2).text;
                gyw = grady.comp(2).text;
            }
        } else if (!explicit_lod) {
            const bool ok_grad =
                one_d
                    ? (value_derivative(coord.comp(0), false, &gxu, error) &&
                       value_derivative(coord.comp(0), true, &gyu, error))
                    : (value_derivative(coord.comp(0), false, &gxu, error) &&
                       value_derivative(coord.comp(1), false, &gxv, error) &&
                       value_derivative(coord.comp(0), true, &gyu, error) &&
                       value_derivative(coord.comp(1), true, &gyv, error));
            if (one_d) {
                gxv = "0.000000e+00";
                gyv = "0.000000e+00";
            }
            if (!ok_grad)
                return fail(error,
                            "OpImageSampleImplicitLod needs the fragment UV "
                            "derivatives, but the sampled coordinate is not a "
                            "direct smooth/noperspective fragment input (or a "
                            "linear expression of one); rewrite it as "
                            "textureGrad/textureLod or sample the varying "
                            "itself");
            if (volume) {
                std::string ex, ey, derr;
                if (value_derivative(coord.comp(2), false, &ex, &derr) &&
                    value_derivative(coord.comp(2), true, &ey, &derr)) {
                    gxw = ex;
                    gyw = ey;
                }
            }
        }
        Emitted out;
        const bool int_result = image.sampled_int;
        out.ty = int_result ? "i32" : "float";
        out.uniform = false;
        const std::string desc = image.tex_desc;
        const std::string cx = coord.comp(0).text;
        const std::string cy =
            one_d ? std::string("0.000000e+00") : coord.comp(1).text;
        const std::string cz =
            (cube || volume) ? coord.comp(2).text : std::string();
        const std::string layer =
            arrayed ? coord.comp(one_d ? 1u : (cube ? 3u : 2u)).text
                    : std::string();
        const std::string lod = use_txl ? lod_val.text : std::string();
        const bool lod0_form = explicit_lod && !use_explicit_grad;
        for (uint32_t c = 0; c < 4; ++c) {
            Emitted ce;
            ce.ty = out.ty;
            ce.uniform = false;
            const std::string ci = std::to_string(c);
            if (int_result) {
                if (volume) {
                    ce.text = tmp_expr(
                        "call i32 @aurora.texture_sample_i32_3d(i32 " +
                        desc + ", float " + cx + ", float " + cy + ", float " +
                        cz + ", i32 " + ci + ")");
                } else if (cube) {
                    ce.text = tmp_expr(
                        arrayed
                            ? "call i32 @aurora.texture_sample_i32_cube_array"
                              "(i32 " + desc + ", float " + cx + ", float " +
                                  cy + ", float " + cz + ", float " + layer +
                                  ", i32 " + ci + ")"
                            : "call i32 @aurora.texture_sample_i32_cube"
                              "(i32 " + desc + ", float " + cx + ", float " +
                                  cy + ", float " + cz + ", i32 " + ci + ")");
                } else {
                    ce.text = tmp_expr(
                        arrayed
                            ? "call i32 @aurora.texture_sample_i32_array(i32 " +
                                  desc + ", float " + cx + ", float " + cy +
                                  ", float " + layer + ", i32 " + ci + ")"
                            : "call i32 @aurora.texture_sample_i32(i32 " +
                                  desc + ", float " + cx + ", float " + cy +
                                  ", i32 " + ci + ")");
                }
            } else if (use_txl) {
                if (volume) {
                    ce.text = tmp_expr(
                        "call float @aurora.texture_sample_lod_3d(i32 " +
                        desc + ", float " + cx + ", float " + cy + ", float " +
                        cz + ", float " + lod + ", i32 " + ci + ")");
                } else if (cube) {
                    ce.text = tmp_expr(
                        arrayed
                            ? "call float "
                              "@aurora.texture_sample_lod_cube_array(i32 " +
                                  desc + ", float " + cx + ", float " + cy +
                                  ", float " + cz + ", float " + layer +
                                  ", float " + lod + ", i32 " + ci + ")"
                            : "call float @aurora.texture_sample_lod_cube("
                              "i32 " + desc + ", float " + cx + ", float " +
                                  cy + ", float " + cz + ", float " + lod +
                                  ", i32 " + ci + ")");
                } else if (arrayed) {
                    ce.text = tmp_expr(
                        "call float @aurora.texture_sample_lod_array(i32 " +
                        desc + ", float " + cx + ", float " + cy + ", float " +
                        layer + ", float " + lod + ", i32 " + ci + ")");
                } else {
                    ce.text = tmp_expr(
                        "call float @aurora.texture_sample_lod(i32 " + desc +
                        ", float " + cx + ", float " + cy + ", float " + lod +
                        ", i32 " + ci + ")");
                }
            } else if (volume) {
                ce.text = tmp_expr(
                    lod0_form
                        ? "call float @aurora.texture_sample_3d(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", i32 " + ci + ")"
                        : "call float @aurora.texture_sample_grad_3d(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + gxu +
                              ", float " + gxv + ", float " + gyu +
                              ", float " + gyv + ", float " + gxw +
                              ", float " + gyw + ", i32 " + ci + ")");
            } else if (cube) {
                ce.text = tmp_expr(
                    lod0_form
                        ? (arrayed
                               ? "call float @aurora.texture_sample_cube_array"
                                 "(i32 " + desc + ", float " + cx +
                                     ", float " + cy + ", float " + cz +
                                     ", float " + layer + ", i32 " + ci + ")"
                               : "call float @aurora.texture_sample_cube"
                                 "(i32 " + desc + ", float " + cx +
                                     ", float " + cy + ", float " + cz +
                                     ", i32 " + ci + ")")
                        : (arrayed
                               ? "call float "
                                 "@aurora.texture_sample_grad_cube_array(i32 " +
                                     desc + ", float " + cx + ", float " + cy +
                                     ", float " + cz + ", float " + layer +
                                     ", float " + gxu + ", float " + gxv +
                                     ", float " + gyu + ", float " + gyv +
                                     ", i32 " + ci + ")"
                               : "call float "
                                 "@aurora.texture_sample_grad_cube(i32 " +
                                     desc + ", float " + cx + ", float " + cy +
                                     ", float " + cz + ", float " + gxu +
                                     ", float " + gxv + ", float " + gyu +
                                     ", float " + gyv + ", i32 " + ci + ")"));
            } else if (arrayed) {
                ce.text = tmp_expr(
                    lod0_form
                        ? "call float @aurora.texture_sample_array(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + layer + ", i32 " + ci + ")"
                        : "call float @aurora.texture_sample_grad_array(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + layer + ", float " + gxu +
                              ", float " + gxv + ", float " + gyu +
                              ", float " + gyv + ", i32 " + ci + ")");
            } else {
                ce.text = tmp_expr(
                    lod0_form
                        ? "call float @aurora.texture_sample(i32 " + desc +
                              ", float " + cx + ", float " + cy + ", i32 " +
                              ci + ")"
                        : "call float @aurora.texture_sample_grad(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + gxu + ", float " + gxv +
                              ", float " + gyu + ", float " + gyv +
                              ", i32 " + ci + ")");
            }
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    bool image_sample_dref(const Insn& ins, bool explicit_lod,
                           std::string* error) {
        const char* what = explicit_lod ? "OpImageSampleDrefExplicitLod"
                                        : "OpImageSampleDrefImplicitLod";
        if (ins.args.size() < 5)
            return fail(error, std::string("malformed ") + what);
        const Type* rt = type_of(ins.args[0]);
        if (!rt || rt->kind != Type::Float || rt->width != 32)
            return fail(error, std::string(what) +
                                   " result must be a 32-bit float scalar");
        const uint32_t result_id = ins.args[1];
        Emitted image, coord, dref;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error) ||
            !operand(ins.args[4], &dref, error))
            return false;
        if (!image.sampled_image || image.image_only)
            return fail(error, std::string(what) +
                                   " requires a loaded combined "
                                   "`sampler2DShadow`");
        if (image.sampled_int)
            return fail(error, std::string(what) +
                                   " requires a float sampled image "
                                   "(sampler2DShadow)");
        const bool arrayed = image.sampled_arrayed;
        const bool cube = image.sampled_cube;
        const bool volume = image.sampled_volume;
        const bool one_d = image.sampled_1d;
        const uint32_t coord_min =
            one_d ? (arrayed ? 2u : 1u)
                  : (volume ? 3u : ((cube ? 3u : 2u) + (arrayed ? 1u : 0u)));
        const bool coord_shape_ok =
            coord_min == 1u ? (!coord.is_vector() || coord.count() >= 1u)
                            : (coord.is_vector() && coord.count() >= coord_min);
        if (!coord_shape_ok)
            return fail(error, std::string(what) +
                                   " coordinate must be a " +
                                   (one_d ? (arrayed
                                                 ? "vec3 (u, layer, ref)"
                                                 : "scalar float (u)")
                                           : (volume ? "vec3 (u, v, w)"
                                                     : (cube ? (arrayed
                                                                    ? "vec4 (x, y, z, layer)"
                                                                    : "vec3 (x, y, z)")
                                                              : (arrayed
                                                                     ? "vec3/vec4 (u, v, layer...)"
                                                                     : "vec2")))));
        for (uint32_t k = 0; k < coord_min; ++k)
            if (coord.comp(k).ty != "float")
                return fail(error, std::string(what) +
                                       " coordinate components must be "
                                       "32-bit float");
        if (dref.ty != "float")
            return fail(error, std::string(what) +
                                   " reference must be a float");
        bool use_explicit_grad = false;
        uint32_t lod_id = 0, gradx_id = 0, grady_id = 0;
        if (explicit_lod) {
            if (ins.args.size() < 7)
                return fail(error, std::string(what) +
                                       " requires an explicit Lod or Grad "
                                       "image operand");
            const uint32_t mask = ins.args[5];
            if (mask == 2u) {
                lod_id = ins.args[6];
                if (ins.args.size() > 7)
                    return fail(error, std::string(what) +
                                           " has trailing operands after Lod");
            } else if (mask == 4u) {
                use_explicit_grad = true;
                gradx_id = ins.args[6];
                if (ins.args.size() < 8)
                    return fail(error, std::string(what) +
                                           " Grad requires two derivative "
                                           "operands");
                grady_id = ins.args[7];
                if (ins.args.size() > 8)
                    return fail(error, std::string(what) +
                                           " has trailing operands after Grad");
            } else {
                return fail(error,
                            std::string(what) +
                                " supports only Lod or Grad image operands");
            }
        } else if (ins.args.size() > 5) {
            if (ins.args[5] != 0)
                return fail(error,
                            std::string(what) +
                                " image operands (bias/gradients/offsets) "
                                "are not supported");
        }
        Emitted gradx, grady;
        if (explicit_lod && !use_explicit_grad) {
            uint32_t bits = 0;
            if (!constant_u32(lod_id, &bits) || bits != 0u)
                return fail(error,
                            "explicit-LOD Dref sampling supports only Lod 0 "
                            "(use textureGrad or implicit LOD for depth "
                            "compare; compare+TXL is rejected loudly)");
        }
        if (use_explicit_grad) {
            if (!operand(gradx_id, &gradx, error) ||
                !operand(grady_id, &grady, error))
                return false;
            const uint32_t need =
                one_d ? 1u : ((volume || cube) ? 3u : 2u);
            const bool grad_shape_ok =
                need == 1u
                    ? ((!gradx.is_vector() || gradx.count() >= 1u) &&
                       (!grady.is_vector() || grady.count() >= 1u))
                    : (gradx.is_vector() && grady.is_vector() &&
                       gradx.count() >= need && grady.count() >= need);
            if (!grad_shape_ok)
                return fail(error, std::string(what) + " Grad operands must be " +
                                       (need == 3u ? "vec3 derivatives"
                                                   : (need == 1u
                                                          ? "scalar 1D derivatives"
                                                          : "vec2 derivatives")));
            for (uint32_t k = 0; k < need; ++k) {
                if (gradx.comp(k).ty != "float" ||
                    grady.comp(k).ty != "float")
                    return fail(error, std::string(what) +
                                           " Grad components must be 32-bit "
                                           "float");
            }
        }
        std::string gxu, gxv, gyu, gyv;
        std::string gxw = "0.000000e+00", gyw = "0.000000e+00";
        if (use_explicit_grad) {
            gxu = gradx.comp(0).text;
            gyu = grady.comp(0).text;
            if (one_d) {
                gxv = "0.000000e+00";
                gyv = "0.000000e+00";
            } else {
                gxv = gradx.comp(1).text;
                gyv = grady.comp(1).text;
            }
            if (volume) {
                gxw = gradx.comp(2).text;
                gyw = grady.comp(2).text;
            }
        } else if (!explicit_lod) {
            const bool ok_grad =
                one_d
                    ? (value_derivative(coord.comp(0), false, &gxu, error) &&
                       value_derivative(coord.comp(0), true, &gyu, error))
                    : (value_derivative(coord.comp(0), false, &gxu, error) &&
                       value_derivative(coord.comp(1), false, &gxv, error) &&
                       value_derivative(coord.comp(0), true, &gyu, error) &&
                       value_derivative(coord.comp(1), true, &gyv, error));
            if (one_d) {
                gxv = "0.000000e+00";
                gyv = "0.000000e+00";
            }
            if (!ok_grad)
                return fail(error,
                            std::string(what) +
                                " needs the fragment UV derivatives, but the "
                                "sampled coordinate is not a direct "
                                "smooth/noperspective fragment input (or a "
                                "linear expression of one)");
            if (volume) {
                std::string ex, ey, derr;
                if (value_derivative(coord.comp(2), false, &ex, &derr) &&
                    value_derivative(coord.comp(2), true, &ey, &derr)) {
                    gxw = ex;
                    gyw = ey;
                }
            }
        }
        Emitted out;
        out.ty = "float";
        out.uniform = false;
        const std::string desc = image.tex_desc;
        const std::string cx = coord.comp(0).text;
        const std::string cy =
            one_d ? std::string("0.000000e+00") : coord.comp(1).text;
        const std::string cz =
            (cube || volume) ? coord.comp(2).text : std::string();
        const std::string layer =
            arrayed ? coord.comp(one_d ? 1u : (cube ? 3u : 2u)).text
                    : std::string();
        if (!use_explicit_grad && explicit_lod) {
            if (volume) {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_3d(i32 " + desc +
                    ", float " + cx + ", float " + cy + ", float " + cz +
                    ", float " + dref.text + ")");
            } else if (cube) {
                out.text = tmp_expr(
                    arrayed
                        ? "call float @aurora.texture_sample_dref_cube_array("
                          "i32 " + desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + layer +
                              ", float " + dref.text + ")"
                        : "call float @aurora.texture_sample_dref_cube("
                          "i32 " + desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + dref.text + ")");
            } else {
                out.text = tmp_expr(
                    arrayed
                        ? "call float @aurora.texture_sample_dref_array(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + layer + ", float " + dref.text + ")"
                        : "call float @aurora.texture_sample_dref(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + dref.text + ")");
            }
        } else {
            if (volume) {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_grad_3d(i32 " +
                    desc + ", float " + cx + ", float " + cy + ", float " +
                    cz + ", float " + gxu + ", float " + gxv + ", float " +
                    gyu + ", float " + gyv + ", float " + gxw + ", float " +
                    gyw + ", float " + dref.text + ")");
            } else if (cube) {
                out.text = tmp_expr(
                    arrayed
                        ? "call float "
                          "@aurora.texture_sample_dref_grad_cube_array(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + layer +
                              ", float " + gxu + ", float " + gxv +
                              ", float " + gyu + ", float " + gyv +
                              ", float " + dref.text + ")"
                        : "call float "
                          "@aurora.texture_sample_dref_grad_cube(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + gxu +
                              ", float " + gxv + ", float " + gyu +
                              ", float " + gyv + ", float " + dref.text + ")");
            } else if (arrayed) {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_grad_array("
                    "i32 " + desc + ", float " + cx + ", float " + cy +
                    ", float " + layer + ", float " + gxu + ", float " + gxv +
                    ", float " + gyu + ", float " + gyv + ", float " +
                    dref.text + ")");
            } else {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_grad(i32 " + desc +
                    ", float " + cx + ", float " + cy + ", float " + gxu +
                    ", float " + gxv + ", float " + gyu + ", float " + gyv +
                    ", float " + dref.text + ")");
            }
        }
        values_[result_id] = out;
        return true;
    }

    bool image_fetch(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed OpImageFetch");
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (image.texel_buffer) {
            if (!image.uniform_texel)
                return fail(error,
                            "OpImageFetch requires a uniform texel buffer "
                            "(samplerBuffer); storage texel buffers use "
                            "OpImageRead/OpImageWrite");
            if (!sampled_result_type(ins.args[0], image.sampled_int,
                                     image.sampled_signed, "OpImageFetch",
                                     error))
                return false;
            if (ins.args.size() > 4) {
                const uint32_t mask = ins.args[4];
                if (mask == 2 && ins.args.size() > 5) {
                    uint32_t lod = 0;
                    if (!constant_u32(ins.args[5], &lod) || lod != 0)
                        return fail(error,
                                    "OpImageFetch supports only Lod 0 for "
                                    "texel buffers");
                } else if (mask != 0) {
                    return fail(error,
                                "OpImageFetch texel buffer image operands are "
                                "not supported (Lod 0 only)");
                }
            }
            if (coord.is_vector() || coord.ty != "i32")
                return fail(error,
                            "OpImageFetch texel buffer coordinate must be a "
                            "scalar 32-bit integer");
            const std::string y = coord.text;
            const std::string fmt_id = tmp_expr(
                image.storage_array
                    ? "call i32 @aurora.storage_image_meta_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ")"
                    : "call i32 @aurora.storage_image_meta(i32 " +
                          std::to_string(image.storage_desc) + ")");
            UniformTexelDecodeIO io;
            io.tmp = [this](const std::string& expr) {
                return tmp_expr(expr);
            };
            io.emit = [this](const std::string& line) { emit_line(line); };
            io.raw = [this](const std::string& text) { os_ << text; };
            io.f16_to_f32_bits = [this](const std::string& bits) {
                return storage_f16_to_f32_bits(bits);
            };
            io.load = [&](const char* fn, int signed_flag) -> std::string {
                std::string fname = std::string("@aurora.") + fn;
                std::string args;
                if (image.storage_array) {
                    fname += "_array";
                    args = "i32 " + std::to_string(image.storage_desc) +
                           ", i32 " +
                           std::to_string(image.storage_array_count) +
                           ", i32 " + image.storage_array_index +
                           ", i32 0, i32 " + y;
                } else {
                    args = "i32 " + std::to_string(image.storage_desc) +
                           ", i32 0, i32 " + y;
                }
                const bool is_b =
                    std::strstr(fn, "load_b8") != nullptr ||
                    std::strstr(fn, "load_b16") != nullptr;
                if (is_b)
                    args += ", i32 " + std::to_string(signed_flag);
                const bool is_pair = std::strstr(fn, "load_pair") != nullptr;
                return tmp_expr(std::string(is_pair ? "call i64 " : "call i32 ") +
                                fname + "(" + args + ")");
            };
            const std::string tag =
                "uf" + std::to_string(uniform_fetch_counter_++);
            const auto decoded = emit_uniform_texel_fetch(
                io, image.sampled_int, image.sampled_signed, fmt_id, tag);
            Emitted out;
            out.ty = image.sampled_int ? "i32" : "float";
            out.uniform = false;
            for (uint32_t c = 0; c < 4; ++c) {
                Emitted ce;
                ce.ty = out.ty;
                ce.uniform = false;
                ce.text = decoded[c];
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (!image.sampled_image || !image.image_only)
            return fail(error,
                        "OpImageFetch requires a loaded image "
                        "(`texture2D`/`texture3D`/`utexture2D`/...)");
        if (image.sampled_cube)
            return fail(error,
                        "OpImageFetch is not supported for cube images "
                        "(cube maps have no texelFetch; use textureLod)");
        if (image.sampled_volume && image.sampled_arrayed)
            return fail(error,
                        "3D array images are not supported (sampler3D is "
                        "non-arrayed)");
        if (!sampled_result_type(ins.args[0], image.sampled_int,
                                 image.sampled_signed, "OpImageFetch", error))
            return false;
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
        const bool arrayed = image.sampled_arrayed;
        const bool volume = image.sampled_volume;
        const bool one_d = image.sampled_1d;
        const uint32_t coord_min =
            one_d ? (arrayed ? 2u : 1u)
                  : (volume ? 3u : (arrayed ? 3u : 2u));
        const bool coord_shape_ok =
            one_d && coord_min == 1u
                ? (!coord.is_vector() || coord.count() >= 1u)
                : (coord.is_vector() && coord.count() >= coord_min);
        if (!coord_shape_ok)
            return fail(error,
                        one_d ? (arrayed
                                     ? "OpImageFetch coordinate must be an ivec2"
                                     : "OpImageFetch coordinate must be an int")
                              : (coord_min == 3u
                                     ? "OpImageFetch coordinate must be an ivec3"
                                     : "OpImageFetch coordinate must be an ivec2"));
        for (uint32_t c = 0; c < coord_min; ++c)
            if (coord.comp(c).ty != "i32")
                return fail(error,
                            "OpImageFetch coordinate must be 32-bit integer");
        const std::string cx = coord.comp(0).text;
        const std::string cy = one_d ? std::string("0") : coord.comp(1).text;
        const std::string cz =
            volume ? coord.comp(2).text : std::string("0");
        const std::string layer =
            arrayed ? coord.comp(one_d ? 1u : 2u).text : std::string();
        Emitted out;
        const bool int_result = image.sampled_int;
        out.ty = int_result ? "i32" : "float";
        out.uniform = false;
        for (uint32_t c = 0; c < 4; ++c) {
            Emitted ce;
            ce.ty = out.ty;
            ce.uniform = false;
            if (int_result) {
                ce.text = tmp_expr(
                    volume
                        ? "call i32 @aurora.texture_fetch_i32_3d(i32 " +
                              image.tex_desc + ", i32 " + cx + ", i32 " +
                              cy + ", i32 " + cz + ", i32 " +
                              std::to_string(c) + ")"
                        : (arrayed
                               ? "call i32 @aurora.texture_fetch_i32_array(i32 " +
                                     image.tex_desc + ", i32 " + cx +
                                     ", i32 " + cy + ", i32 " + layer +
                                     ", i32 " + std::to_string(c) + ")"
                               : "call i32 @aurora.texture_fetch_i32(i32 " +
                                     image.tex_desc + ", i32 " + cx +
                                     ", i32 " + cy + ", i32 " +
                                     std::to_string(c) + ")"));
            } else {
                ce.text = tmp_expr(
                    volume
                        ? "call float @aurora.texture_fetch_3d(i32 " +
                              image.tex_desc + ", i32 " + cx + ", i32 " +
                              cy + ", i32 " + cz + ", i32 " +
                              std::to_string(c) + ")"
                        : (arrayed
                               ? "call float @aurora.texture_fetch_array(i32 " +
                                     image.tex_desc + ", i32 " + cx +
                                     ", i32 " + cy + ", i32 " + layer +
                                     ", i32 " + std::to_string(c) + ")"
                               : "call float @aurora.texture_fetch(i32 " +
                                     image.tex_desc + ", i32 " + cx +
                                     ", i32 " + cy + ", i32 " +
                                     std::to_string(c) + ")"));
            }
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
                                   " requires a loaded 1D/1DArray/2D storage "
                                   "image (`layout(rgba8)`/`layout(rgba16f)`/"
                                   "`layout(r32ui)`/`layout(r32i)` "
                                   "image*/uimage*/iimage*)");
        return true;
    }

    bool storage_image_coord(const Emitted& coord, bool texel_buffer,
                             bool one_d, bool arrayed, Emitted* out,
                             std::string* error) {
        if (texel_buffer || (one_d && !arrayed)) {
            if (coord.is_vector() || coord.ty != "i32" ||
                ((!coord.integer_constant && coord.text.empty()) &&
                 coord.comps.empty()))
                return fail(error, texel_buffer
                                       ? "storage texel buffer coordinate must "
                                         "be a scalar 32-bit integer"
                                       : "storage 1D image coordinate must be "
                                         "a scalar 32-bit integer");
            Emitted c;
            c.ty = "i32";
            c.uniform = coord.uniform;
            Emitted x = coord;
            Emitted y;
            y.ty = "i32";
            y.uniform = coord.uniform;
            y.integer_constant = true;
            y.integer = 0;
            y.text = "0";
            // Texel buffers use descriptor width=1, height=texelCount,
            // rowPitch=texelBytes, so the scalar texel index is the y
            // coordinate and x is 0.  1D storage images keep index as x.
            if (texel_buffer) {
                c.comps.push_back(y);
                c.comps.push_back(x);
            } else {
                c.comps.push_back(x);
                c.comps.push_back(y);
            }
            *out = c;
            return true;
        }
        if (!coord.is_vector() || coord.count() < 2 ||
            (one_d && arrayed && coord.count() != 2))
            return fail(error,
                        one_d ? "storage 1D array image coordinate must be an "
                                "ivec2 (x, layer)"
                              : "storage image coordinate must be an ivec2");
        for (uint32_t c = 0; c < 2; ++c) {
            if (coord.comp(c).ty != "i32")
                return fail(error,
                            "storage image coordinate must be 32-bit integer");
            if (!coord.comp(c).integer_constant && coord.comp(c).text.empty())
                return fail(error, "storage image coordinate has no value");
        }
        *out = coord;
        return true;
    }

    // Exact IEEE binary16 <-> binary32 conversions through integer ALU
    // operations (no F2F.F16/F2F.F32 instruction: the RTL build has no FP16
    // conversion unit, so conversions must execute the same integer words on
    // both backends).  Implemented in storage16.cpp.
    std::string storage_f16_to_f32_bits(const std::string& h) {
        return llvm_backend::f16_to_f32_bits_ir(
            h, [this](const std::string& expr) { return tmp_expr(expr); });
    }
    std::string storage_f32_to_f16_bits(const std::string& fbits,
                                        bool round_to_zero = false) {
        return llvm_backend::f32_to_f16_bits_ir(
            fbits, round_to_zero,
            [this](const std::string& expr) { return tmp_expr(expr); });
    }

    // f16<->f32 conversion value helpers.  Compute shaders keep the legacy
    // @aurora.f16_to_f32 / @aurora.f32_to_f16 intrinsics (which lower to the
    // F2F.F16/F2F.F32 instruction pair), while graphics shaders expand the
    // exact same round-to-nearest-even conversion as integer ALU operations
    // (the RTL build has no FP16 conversion unit), so real RTL vertex and
    // fragment shaders execute 16-bit stage I/O exactly like RefBackend.
    std::string f16_to_f32_value(const std::string& i16_text) {
        return tmp_expr("call float @aurora.f16_to_f32(i16 " + i16_text +
                        ")");
    }
    std::string f32_to_f16_value(const std::string& f32_text,
                                 bool round_to_zero = false) {
        return tmp_expr(std::string(round_to_zero
                                        ? "call i16 @aurora.f32_to_f16_rtz"
                                          "(float "
                                        : "call i16 @aurora.f32_to_f16"
                                          "(float ") +
                        f32_text + ")");
    }

    bool storage_r32_int_result_type(uint32_t type_id, bool is_signed,
                                     const char* what, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Vector || t->count != 4)
            return fail(error, std::string(what) + " R32 result must be an " +
                                   (is_signed ? "ivec4" : "uvec4"));
        const Type* e = type_of(t->elem);
        if (!e || e->kind != Type::Int || e->width != 32 ||
            e->is_signed != is_signed)
            return fail(error, std::string(what) + " R32 result must have " +
                                   (is_signed ? "signed" : "unsigned") +
                                   " 32-bit integer components (" +
                                   (is_signed ? "ivec4" : "uvec4") + ")");
        return true;
    }

    bool storage_rgba8_int_result_type(uint32_t type_id, bool is_signed,
                                       const char* what,
                                       std::string* error) {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Vector || t->count != 4)
            return fail(error, std::string(what) + " RGBA8 result must be an " +
                                   (is_signed ? "ivec4" : "uvec4"));
        const Type* e = type_of(t->elem);
        if (!e || e->kind != Type::Int || e->width != 32 ||
            e->is_signed != is_signed)
            return fail(error, std::string(what) + " RGBA8 result must have " +
                                   (is_signed ? "signed" : "unsigned") +
                                   " 32-bit integer components (" +
                                   (is_signed ? "ivec4" : "uvec4") + ")");
        return true;
    }

    bool storage_narrow_int_result_type(uint32_t type_id, bool is_signed,
                                        const char* what, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t || t->kind != Type::Vector || t->count != 4)
            return fail(error, std::string(what) +
                                   " result must be a 4-component integer "
                                   "vector (uvec4/ivec4)");
        const Type* e = type_of(t->elem);
        if (!e || e->kind != Type::Int || e->width != 32 ||
            e->is_signed != is_signed)
            return fail(error, std::string(what) +
                                   " result must have " +
                                   (is_signed ? "signed" : "unsigned") +
                                   " 32-bit integer components (" +
                                   (is_signed ? "ivec4" : "uvec4") + ")");
        return true;
    }

    bool image_read_storage(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpImageRead");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (image.sampled_image && image.sampled_subpass) {
            if (!image_result_type(result_type, "OpImageRead", error))
                return false;
            // G6.9g.2: subpassLoad() reads the input attachment at the current
            // fragment's pixel coordinate.  glslang emits an ignored (0,0)
            // coordinate; use the fragment record header x/y through TLD so
            // the read returns the exact stored texel (1x RGBA8_UNORM).
            if (ins.args.size() > 4 && ins.args[4] != 0)
                return fail(error,
                            "OpImageRead image operands are not supported for "
                            "subpass input attachments");
            const std::string xptr =
                tmp_expr("call ptr @aurora.stage_in(i32 0)");
            const std::string x =
                tmp_expr("load i32, ptr " + xptr + ", align 4");
            const std::string yptr =
                tmp_expr("call ptr @aurora.stage_in(i32 4)");
            const std::string y =
                tmp_expr("load i32, ptr " + yptr + ", align 4");
            Emitted out;
            out.ty = "float";
            out.uniform = false;
            for (uint32_t c = 0; c < 4; ++c) {
                Emitted ce;
                ce.ty = "float";
                ce.uniform = false;
                ce.text = tmp_expr(
                    "call float @aurora.texture_fetch(i32 " +
                    image.tex_desc + ", i32 " + x + ", i32 " + y +
                    ", i32 " + std::to_string(c) + ")");
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (!storage_image_handle(image, "OpImageRead", error)) return false;
        if (image.texel_buffer && image.uniform_texel)
            return fail(error,
                        "OpImageRead requires a storage texel buffer "
                        "(imageBuffer); uniform texel buffers use "
                        "OpImageFetch");
        if (ins.args.size() > 4 && ins.args[4] != 0)
            return fail(error,
                        "OpImageRead image operands (Lod, sample, offsets) are "
                        "not supported for storage images");
        {
            Emitted tc;
            if (!storage_image_coord(coord, image.texel_buffer,
                                     image.storage_1d, image.storage_arrayed,
                                     &tc, error))
                return false;
            coord = tc;
        }
        const auto fmt = image.storage_format;
        const auto storage_load_u32_word = [&]() -> std::string {
            return tmp_expr(
                image.storage_array
                    ? "call i32 @aurora.storage_image_load_u32_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ")"
                    : "call i32 @aurora.storage_image_load_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ")");
        };
        if (fmt == aurora::BindingSlot::StorageFormat::Rgba8Snorm) {
            if (!image_result_type(result_type, "OpImageRead", error))
                return false;
            const std::string word = storage_load_u32_word();
            const std::string inv127 = float_literal_bits(0x3c010204u);
            Emitted out;
            out.ty = "float";
            out.uniform = false;
            for (uint32_t c = 0; c < 4; ++c) {
                const std::string sh = tmp_expr(
                    "lshr i32 " + word + ", " + std::to_string(8 * c));
                const std::string byte = tmp_expr("and i32 " + sh + ", 255");
                const std::string b8 =
                    tmp_expr("trunc i32 " + byte + " to i8");
                const std::string s32 =
                    tmp_expr("sext i8 " + b8 + " to i32");
                const std::string lowcmp = tmp_expr(
                    "icmp slt i32 " + s32 + ", -127");
                const std::string clamped = tmp_expr(
                    "select i1 " + lowcmp + ", i32 -127, i32 " + s32);
                const std::string f =
                    tmp_expr("sitofp i32 " + clamped + " to float");
                Emitted ce;
                ce.ty = "float";
                ce.uniform = false;
                ce.text = tmp_expr("fmul float " + f + ", " + inv127);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        const bool is_rg32 =
            fmt == aurora::BindingSlot::StorageFormat::Rg32Uint ||
            fmt == aurora::BindingSlot::StorageFormat::Rg32Sint ||
            fmt == aurora::BindingSlot::StorageFormat::Rg32Sfloat;
        if (is_rg32) {
            const bool is_f32 =
                fmt == aurora::BindingSlot::StorageFormat::Rg32Sfloat;
            const bool is_signed =
                fmt == aurora::BindingSlot::StorageFormat::Rg32Sint;
            if (is_f32) {
                if (!image_result_type(result_type, "OpImageRead", error))
                    return false;
            } else if (!storage_r32_int_result_type(
                           result_type, is_signed, "OpImageRead", error)) {
                return false;
            }
            const std::string pair = tmp_expr(
                image.storage_array
                    ? "call i64 @aurora.storage_image_load_pair_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ")"
                    : "call i64 @aurora.storage_image_load_pair(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ")");
            const std::string lo = tmp_expr("trunc i64 " + pair + " to i32");
            const std::string hi_shift =
                tmp_expr("lshr i64 " + pair + ", 32");
            const std::string hi =
                tmp_expr("trunc i64 " + hi_shift + " to i32");
            Emitted out;
            out.ty = is_f32 ? "float" : "i32";
            out.uniform = false;
            for (uint32_t c = 0; c < 4; ++c) {
                Emitted ce;
                ce.ty = out.ty;
                ce.uniform = false;
                if (c == 0) {
                    ce.text = is_f32
                                  ? tmp_expr("bitcast i32 " + lo +
                                             " to float")
                                  : lo;
                } else if (c == 1) {
                    ce.text = is_f32
                                  ? tmp_expr("bitcast i32 " + hi +
                                             " to float")
                                  : hi;
                } else if (is_f32) {
                    ce.text = c == 3 ? float_literal_bits(0x3F800000u)
                                     : float_literal_bits(0u);
                } else {
                    ce.integer_constant = true;
                    ce.integer = c == 3 ? 1 : 0;
                    ce.text = c == 3 ? "1" : "0";
                }
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        const bool is_rgba32 =
            fmt == aurora::BindingSlot::StorageFormat::Rgba32Uint ||
            fmt == aurora::BindingSlot::StorageFormat::Rgba32Sint ||
            fmt == aurora::BindingSlot::StorageFormat::Rgba32Sfloat;
        if (is_rgba32) {
            const bool is_f32 =
                fmt == aurora::BindingSlot::StorageFormat::Rgba32Sfloat;
            const bool is_signed =
                fmt == aurora::BindingSlot::StorageFormat::Rgba32Sint;
            if (is_f32) {
                if (!image_result_type(result_type, "OpImageRead", error))
                    return false;
            } else if (!storage_r32_int_result_type(
                           result_type, is_signed, "OpImageRead", error)) {
                return false;
            }
            auto load_quad_word = [&](const char* fn_base) {
                return tmp_expr(
                    image.storage_array
                        ? std::string("call i32 @aurora.") + fn_base +
                              "_array(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              std::to_string(image.storage_array_count) +
                              ", i32 " + image.storage_array_index + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ")"
                        : std::string("call i32 @aurora.") + fn_base +
                              "(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ")");
            };
            const std::string words[4] = {
                load_quad_word("storage_image_load_quad_w0"),
                load_quad_word("storage_image_load_quad_w1"),
                load_quad_word("storage_image_load_quad_w2"),
                load_quad_word("storage_image_load_quad_w3")};
            Emitted out;
            out.ty = is_f32 ? "float" : "i32";
            out.uniform = false;
            for (uint32_t c = 0; c < 4; ++c) {
                Emitted ce;
                ce.ty = out.ty;
                ce.uniform = false;
                ce.text = is_f32
                              ? tmp_expr("bitcast i32 " + words[c] +
                                         " to float")
                              : words[c];
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        const bool r32_int =
            fmt == aurora::BindingSlot::StorageFormat::R32Uint ||
            fmt == aurora::BindingSlot::StorageFormat::R32Sint;
        const bool rgba8_int =
            fmt == aurora::BindingSlot::StorageFormat::Rgba8Uint ||
            fmt == aurora::BindingSlot::StorageFormat::Rgba8Sint;
        const bool r32_float =
            fmt == aurora::BindingSlot::StorageFormat::R32Sfloat;
        if (r32_int || rgba8_int || r32_float) {
            const bool is_signed =
                fmt == aurora::BindingSlot::StorageFormat::R32Sint ||
                fmt == aurora::BindingSlot::StorageFormat::Rgba8Sint;
            if (r32_float) {
                if (!image_result_type(result_type, "OpImageRead", error))
                    return false;
            } else if (!storage_r32_int_result_type(result_type, is_signed,
                                                    "OpImageRead", error)) {
                return false;
            }
            const std::string word = tmp_expr(
                image.storage_array
                    ? "call i32 @aurora.storage_image_load_u32_array(i32 " +
                          std::to_string(image.storage_desc) +
                          ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ")"
                    : "call i32 @aurora.storage_image_load_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ")");
            Emitted out;
            out.ty = r32_float ? "float" : "i32";
            out.uniform = false;
            if (r32_float) {
                const std::string f =
                    tmp_expr("bitcast i32 " + word + " to float");
                for (uint32_t c = 0; c < 4; ++c) {
                    Emitted ce;
                    ce.ty = "float";
                    ce.uniform = false;
                    if (c == 0) {
                        ce.text = f;
                    } else {
                        ce.text = c == 3 ? float_literal_bits(0x3F800000u)
                                         : float_literal_bits(0u);
                    }
                    out.comps.push_back(ce);
                }
            } else if (r32_int) {
                // R32 integer texel decode: (R, G, B, A) = (word, 0, 0, 1).
                for (uint32_t c = 0; c < 4; ++c) {
                    Emitted ce;
                    ce.ty = "i32";
                    ce.uniform = false;
                    if (c == 0) {
                        ce.text = word;
                    } else {
                        ce.integer_constant = true;
                        ce.integer = c == 3 ? 1 : 0;
                        ce.text = c == 3 ? "1" : "0";
                    }
                    out.comps.push_back(ce);
                }
            } else {
                // RGBA8_UINT/RGBA8_SINT packed per-channel 8-bit words.
                for (uint32_t c = 0; c < 4; ++c) {
                    const std::string sh = tmp_expr(
                        "lshr i32 " + word + ", " + std::to_string(8 * c));
                    const std::string byte =
                        c == 0 ? tmp_expr("and i32 " + word + ", 255")
                               : tmp_expr("and i32 " + sh + ", 255");
                    Emitted ce;
                    ce.ty = "i32";
                    ce.uniform = false;
                    if (is_signed) {
                        const std::string b8 =
                            tmp_expr("trunc i32 " + byte + " to i8");
                        ce.text = tmp_expr("sext i8 " + b8 + " to i32");
                    } else {
                        ce.text = byte;
                    }
                    out.comps.push_back(ce);
                }
            }
            values_[result_id] = out;
            return true;
        }
        if (image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba16f ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba16Uint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba16Sint) {
            const bool is_f16 =
                image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba16f;
            const bool is_signed =
                image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba16Sint;
            if (is_f16) {
                if (!image_result_type(result_type, "OpImageRead", error))
                    return false;
            } else if (!storage_r32_int_result_type(
                           result_type, is_signed, "OpImageRead", error)) {
                return false;
            }
            // Packed 16-bit RGBA texels are two little-endian words:
            // word0 = R|G<<16, word1 = B|A<<16.  The backend loads both
            // 32-bit halves under the same out-of-range predicate and returns
            // them as an i64.
            const std::string fn =
                is_f16 ? "@aurora.storage_image_load_rgba16f"
                       : "@aurora.storage_image_load_pair";
            const std::string pair = tmp_expr(
                image.storage_array
                    ? "call i64 " + fn + "_array(i32 " +
                          std::to_string(image.storage_desc) +
                          ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ")"
                    : "call i64 " + fn + "(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ")");
            const std::string lo = tmp_expr("trunc i64 " + pair + " to i32");
            const std::string hi_shift =
                tmp_expr("lshr i64 " + pair + ", 32");
            const std::string hi =
                tmp_expr("trunc i64 " + hi_shift + " to i32");
            Emitted out;
            out.ty = is_f16 ? "float" : "i32";
            out.uniform = false;
            for (uint32_t c = 0; c < 4; ++c) {
                std::string half_bits;
                if (c == 0)
                    half_bits = tmp_expr("and i32 " + lo + ", 65535");
                else if (c == 1)
                    half_bits = tmp_expr("lshr i32 " + lo + ", 16");
                else if (c == 2)
                    half_bits = tmp_expr("and i32 " + hi + ", 65535");
                else
                    half_bits = tmp_expr("lshr i32 " + hi + ", 16");
                Emitted ce;
                ce.ty = out.ty;
                ce.uniform = false;
                if (is_f16) {
                    const std::string fbits =
                        storage_f16_to_f32_bits(half_bits);
                    ce.text = tmp_expr("bitcast i32 " + fbits + " to float");
                } else if (is_signed) {
                    const std::string b16 =
                        tmp_expr("trunc i32 " + half_bits + " to i16");
                    ce.text = tmp_expr("sext i16 " + b16 + " to i32");
                } else {
                    ce.text = half_bits;
                }
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        // Batch-15 R2: scalar/2-component 8/16-bit storage formats.
        {
            const bool is_r8 =
                fmt == aurora::BindingSlot::StorageFormat::R8Uint ||
                fmt == aurora::BindingSlot::StorageFormat::R8Sint;
            const bool is_r16 =
                fmt == aurora::BindingSlot::StorageFormat::R16Uint ||
                fmt == aurora::BindingSlot::StorageFormat::R16Sint;
            const bool is_rg16 =
                fmt == aurora::BindingSlot::StorageFormat::Rg16Uint ||
                fmt == aurora::BindingSlot::StorageFormat::Rg16Sint;
            const bool is_r16f =
                fmt == aurora::BindingSlot::StorageFormat::R16Sfloat;
            const bool is_rg16f =
                fmt == aurora::BindingSlot::StorageFormat::Rg16Sfloat;
            if (is_r8 || is_r16 || is_rg16 || is_r16f || is_rg16f) {
                const bool is_float = is_r16f || is_rg16f;
                const bool is_signed =
                    fmt == aurora::BindingSlot::StorageFormat::R8Sint ||
                    fmt == aurora::BindingSlot::StorageFormat::R16Sint ||
                    fmt == aurora::BindingSlot::StorageFormat::Rg16Sint;
                const bool has_g = is_rg16 || is_rg16f;
                if (is_float) {
                    if (!image_result_type(result_type, "OpImageRead", error))
                        return false;
                } else if (!storage_narrow_int_result_type(
                               result_type, is_signed, "OpImageRead", error)) {
                    return false;
                }
                std::string raw;
                if (is_r8 || is_r16 || is_r16f) {
                    const char* fn = is_r8
                                         ? "@aurora.storage_image_load_b8"
                                         : "@aurora.storage_image_load_b16";
                    const std::string sflag =
                        (!is_float && is_signed) ? "1" : "0";
                    raw = tmp_expr(
                        image.storage_array
                            ? std::string("call i32 ") + fn +
                                  "_array(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " +
                                  std::to_string(image.storage_array_count) +
                                  ", i32 " + image.storage_array_index +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + sflag + ")"
                            : std::string("call i32 ") + fn + "(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + sflag + ")");
                } else {
                    raw = tmp_expr(
                        image.storage_array
                            ? "call i32 @aurora.storage_image_load_u32_array(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " +
                                  std::to_string(image.storage_array_count) +
                                  ", i32 " + image.storage_array_index +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ")"
                            : "call i32 @aurora.storage_image_load_u32(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ")");
                }
                Emitted out;
                out.ty = is_float ? "float" : "i32";
                out.uniform = false;
                if (is_float) {
                    std::string rbits, gbits;
                    if (is_r16f) {
                        rbits = storage_f16_to_f32_bits(raw);
                    } else {
                        const std::string h0 =
                            tmp_expr("and i32 " + raw + ", 65535");
                        const std::string h1 =
                            tmp_expr("lshr i32 " + raw + ", 16");
                        rbits = storage_f16_to_f32_bits(h0);
                        gbits = storage_f16_to_f32_bits(h1);
                    }
                    for (uint32_t c = 0; c < 4; ++c) {
                        Emitted ce;
                        ce.ty = "float";
                        ce.uniform = false;
                        if (c == 0)
                            ce.text =
                                tmp_expr("bitcast i32 " + rbits + " to float");
                        else if (c == 1 && has_g)
                            ce.text =
                                tmp_expr("bitcast i32 " + gbits + " to float");
                        else
                            ce.text = c == 3
                                          ? float_literal_bits(0x3F800000u)
                                          : float_literal_bits(0u);
                        out.comps.push_back(ce);
                    }
                } else {
                    std::string c0, c1;
                    if (is_rg16) {
                        const std::string lo =
                            tmp_expr("and i32 " + raw + ", 65535");
                        const std::string hi =
                            tmp_expr("lshr i32 " + raw + ", 16");
                        if (is_signed) {
                            const std::string lo16 =
                                tmp_expr("trunc i32 " + lo + " to i16");
                            const std::string hi16 =
                                tmp_expr("trunc i32 " + hi + " to i16");
                            c0 = tmp_expr("sext i16 " + lo16 + " to i32");
                            c1 = tmp_expr("sext i16 " + hi16 + " to i32");
                        } else {
                            c0 = lo;
                            c1 = hi;
                        }
                    } else {
                        c0 = raw;
                        c1 = "0";
                    }
                    for (uint32_t c = 0; c < 4; ++c) {
                        Emitted ce;
                        ce.ty = "i32";
                        ce.uniform = false;
                        if (c == 0) {
                            ce.text = c0;
                        } else if (c == 1 && has_g) {
                            ce.text = c1;
                        } else {
                            ce.integer_constant = true;
                            ce.integer = c == 3 ? 1 : 0;
                            ce.text = c == 3 ? "1" : "0";
                        }
                        out.comps.push_back(ce);
                    }
                }
                values_[result_id] = out;
                return true;
            }
        }
        if (!image_result_type(result_type, "OpImageRead", error))
            return false;
        const std::string word = tmp_expr(
            image.storage_array
                ? "call i32 @aurora.storage_image_load_array(i32 " +
                      std::to_string(image.storage_desc) +
                      ", i32 " + std::to_string(image.storage_array_count) +
                      ", i32 " + image.storage_array_index + ", i32 " +
                      coord.comp(0).text + ", i32 " + coord.comp(1).text + ")"
                : "call i32 @aurora.storage_image_load(i32 " +
                      std::to_string(image.storage_desc) + ", i32 " +
                      coord.comp(0).text + ", i32 " + coord.comp(1).text +
                      ")");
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

    bool image_texel_pointer(const Insn& ins, std::string* error) {
        if (ins.args.size() != 5)
            return fail(error, "malformed OpImageTexelPointer");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt || rt->kind != Type::Pointer || rt->width != 11)
            return fail(error,
                        "OpImageTexelPointer result must be an Image "
                        "storage-class pointer");
        const Type* et = type_of(rt->elem);
        if (!et || et->kind != Type::Int || et->width != 32)
            return fail(error,
                        "OpImageTexelPointer result must point to a 32-bit "
                        "integer texel (floating-point RGBA8/RGBA16F/R32F "
                        "and 64-bit image atomics are not supported; image "
                        "atomics are bounded to R32_UINT and R32_SINT)");
        auto pit = ptrs_.find(ins.args[2]);
        const bool texel_buffer =
            pit != ptrs_.end() &&
            pit->second.space == Ptr::Space::TexelBuffer;
        if (pit == ptrs_.end() ||
            (pit->second.space != Ptr::Space::StorageImage &&
             !texel_buffer))
            return fail(error,
                        "OpImageTexelPointer requires a storage-image or "
                        "storage texel buffer variable");
        Ptr p = pit->second;
        if (texel_buffer && p.texel_uniform)
            return fail(error,
                        "OpImageTexelPointer/atomic operations require a "
                        "storage texel buffer (imageBuffer), not a uniform "
                        "samplerBuffer");
        const bool is_r32u =
            p.storage_format ==
            aurora::BindingSlot::StorageFormat::R32Uint;
        const bool is_r32s =
            p.storage_format ==
            aurora::BindingSlot::StorageFormat::R32Sint;
        if ((!is_r32u && !is_r32s) ||
            (is_r32u && et->is_signed) || (is_r32s && !et->is_signed))
            return fail(error,
                        "OpImageTexelPointer/atomic operations require an "
                        "R32_UINT `uimage2D` or R32_SINT `iimage2D` matching "
                        "the sampled integer signedness; other storage-image "
                        "formats and signedness mixtures do not support "
                        "image atomics");
        Emitted coord;
        if (!operand(ins.args[3], &coord, error)) return false;
        {
            Emitted tc;
            if (!storage_image_coord(coord, texel_buffer, p.storage_1d,
                                     p.storage_arrayed, &tc, error))
                return false;
            coord = tc;
        }
        uint32_t sample = 0;
        if (!constant_u32(ins.args[4], &sample) || sample != 0)
            return fail(error,
                        "OpImageTexelPointer sample must be constant 0 for "
                        "single-sampled storage images/texel buffers");
        Ptr q = p;
        q.space = Ptr::Space::ImageTexel;
        q.cur_type = rt->elem;
        q.texel_x = coord.comp(0).text;
        q.texel_y = coord.comp(1).text;
        ptrs_[result_id] = q;
        return true;
    }

    bool image_write_storage(const Insn& ins, std::string* error) {
        has_storage_side_effects_ = true;
        if (ins.args.size() < 3)
            return fail(error, "malformed OpImageWrite");
        Emitted image, coord, texel;
        if (!operand(ins.args[0], &image, error) ||
            !operand(ins.args[1], &coord, error) ||
            !operand(ins.args[2], &texel, error))
            return false;
        if (!storage_image_handle(image, "OpImageWrite", error)) return false;
        if (image.texel_buffer && image.uniform_texel)
            return fail(error,
                        "OpImageWrite requires a storage texel buffer "
                        "(imageBuffer); uniform texel buffers are read-only");
        if (ins.args.size() > 3) {
            const uint32_t mask = ins.args[3];
            constexpr uint32_t kSignExtend = 0x1000u;
            constexpr uint32_t kZeroExtend = 0x2000u;
            const bool no_conversion =
                mask == 0 || mask == kSignExtend || mask == kZeroExtend;
            if (!no_conversion || (mask != 0 && ins.args.size() != 4))
                return fail(error,
                            "OpImageWrite image operands are not supported "
                            "for storage images (only SignExtend/ZeroExtend "
                            "no-op flags on 32-bit texels)");
        }
        {
            Emitted tc;
            if (!storage_image_coord(coord, image.texel_buffer,
                                     image.storage_1d, image.storage_arrayed,
                                     &tc, error))
                return false;
            coord = tc;
        }
        auto store_u32_word = [&](const std::string& word) {
            emit_line(
                image.storage_array
                    ? "call void @aurora.storage_image_store_u32_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + word + ")"
                    : "call void @aurora.storage_image_store_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + word + ")");
        };
        if (image.storage_format ==
            aurora::BindingSlot::StorageFormat::Rgba8Snorm) {
            if (!texel.is_vector() || texel.count() != 4)
                return fail(error,
                            "OpImageWrite RGBA8_SNORM texel must be a "
                            "4-component float vector");
            for (uint32_t c = 0; c < 4; ++c)
                if (texel.comp(c).ty != "float")
                    return fail(error,
                                "OpImageWrite RGBA8_SNORM texel must have "
                                "32-bit float components");
            const std::string f1 = float_literal_bits(0x3F800000u);
            const std::string fm1 = float_literal_bits(0xBF800000u);
            const std::string f127 = float_literal_bits(0x42FE0000u);
            const std::string fpos = float_literal_bits(0x3F000000u);
            const std::string fneg = float_literal_bits(0xBF000000u);
            std::string packed;
            for (uint32_t c = 0; c < 4; ++c) {
                const std::string x = texel.comp(c).text;
                const std::string hi_cmp = tmp_expr(
                    "fcmp ogt float " + x + ", " + f1);
                const std::string x1 = tmp_expr(
                    "select i1 " + hi_cmp + ", float " + f1 +
                    ", float " + x);
                const std::string lo_cmp = tmp_expr(
                    "fcmp olt float " + x1 + ", " + fm1);
                const std::string x2 = tmp_expr(
                    "select i1 " + lo_cmp + ", float " + fm1 +
                    ", float " + x1);
                const std::string scaled = tmp_expr(
                    "fmul float " + x2 + ", " + f127);
                const std::string neg = tmp_expr(
                    "fcmp olt float " + scaled + ", 0.0");
                const std::string adj = tmp_expr(
                    "select i1 " + neg + ", float " + fneg + ", float " +
                    fpos);
                const std::string rounded = tmp_expr(
                    "fadd float " + scaled + ", " + adj);
                const std::string iv = tmp_expr(
                    "fptosi float " + rounded + " to i32");
                const std::string low = tmp_expr(
                    "and i32 " + iv + ", 255");
                if (c == 0) {
                    packed = low;
                } else {
                    const std::string sh = tmp_expr(
                        "shl i32 " + low + ", " +
                        std::to_string(8 * c));
                    packed = tmp_expr("or i32 " + packed + ", " + sh);
                }
            }
            store_u32_word(packed);
            return true;
        }
        const bool is_rg32 =
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rg32Uint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rg32Sint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rg32Sfloat;
        const bool is_rgba32 =
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba32Uint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba32Sint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba32Sfloat;
        if (is_rg32 || is_rgba32) {
            const bool is_f32 =
                image.storage_format ==
                    aurora::BindingSlot::StorageFormat::Rg32Sfloat ||
                image.storage_format ==
                    aurora::BindingSlot::StorageFormat::Rgba32Sfloat;
            if (!texel.is_vector() || texel.count() != 4)
                return fail(error,
                            "OpImageWrite wide storage texel must be a "
                            "4-component vector");
            for (uint32_t c = 0; c < 4; ++c)
                if (texel.comp(c).ty != (is_f32 ? "float" : "i32"))
                    return fail(error,
                                std::string("OpImageWrite wide storage texel "
                                            "must have 32-bit ") +
                                    (is_f32 ? "float" : "integer") +
                                    " components");
            const std::string w[4] = {
                is_f32 ? tmp_expr("bitcast float " + texel.comp(0).text +
                                  " to i32")
                       : texel.comp(0).text,
                is_f32 ? tmp_expr("bitcast float " + texel.comp(1).text +
                                  " to i32")
                       : texel.comp(1).text,
                is_f32 ? tmp_expr("bitcast float " + texel.comp(2).text +
                                  " to i32")
                       : texel.comp(2).text,
                is_f32 ? tmp_expr("bitcast float " + texel.comp(3).text +
                                  " to i32")
                       : texel.comp(3).text};
            if (is_rg32) {
                emit_line(
                    image.storage_array
                        ? "call void @aurora.storage_image_store_pair_array(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              std::to_string(image.storage_array_count) +
                              ", i32 " + image.storage_array_index + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + w[0] + ", i32 " +
                              w[1] + ")"
                        : "call void @aurora.storage_image_store_pair(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + w[0] + ", i32 " +
                              w[1] + ")");
                return true;
            }
            auto emit_quad_store = [&](const char* fn_base, const std::string& a,
                                       const std::string& b) {
                emit_line(
                    image.storage_array
                        ? std::string("call void @aurora.") + fn_base +
                              "_array(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              std::to_string(image.storage_array_count) +
                              ", i32 " + image.storage_array_index + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + a + ", i32 " +
                              b + ")"
                        : std::string("call void @aurora.") + fn_base +
                              "(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + a + ", i32 " +
                              b + ")");
            };
            emit_quad_store("storage_image_store_quad_lo", w[0], w[1]);
            emit_quad_store("storage_image_store_quad_hi", w[2], w[3]);
            return true;
        }
        if (image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba8Uint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba8Sint) {
            const bool is_signed =
                image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba8Sint;
            if (!texel.is_vector() || texel.count() != 4)
                return fail(error,
                            "OpImageWrite RGBA8 integer texel must be a "
                            "4-component 32-bit integer vector");
            for (uint32_t c = 0; c < 4; ++c)
                if (texel.comp(c).ty != "i32")
                    return fail(error,
                                "OpImageWrite RGBA8 integer texel must have "
                                "32-bit integer components");
            std::string packed;
            for (uint32_t c = 0; c < 4; ++c) {
                std::string clamped = texel.comp(c).text;
                if (is_signed) {
                    const std::string hi = tmp_expr(
                        "icmp sgt i32 " + clamped + ", 127");
                    const std::string hi_s = tmp_expr(
                        "select i1 " + hi + ", i32 127, i32 " + clamped);
                    const std::string lo = tmp_expr(
                        "icmp slt i32 " + hi_s + ", -128");
                    clamped = tmp_expr(
                        "select i1 " + lo + ", i32 -128, i32 " + hi_s);
                } else {
                    const std::string hi = tmp_expr(
                        "icmp ugt i32 " + clamped + ", 255");
                    clamped = tmp_expr(
                        "select i1 " + hi + ", i32 255, i32 " + clamped);
                }
                const std::string low = tmp_expr(
                    "and i32 " + clamped + ", 255");
                if (c == 0) {
                    packed = low;
                } else {
                    const std::string sh = tmp_expr(
                        "shl i32 " + low + ", " +
                        std::to_string(8 * c));
                    packed = tmp_expr(
                        "or i32 " + packed + ", " + sh);
                }
            }
            emit_line(
                image.storage_array
                    ? "call void @aurora.storage_image_store_u32_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + packed + ")"
                    : "call void @aurora.storage_image_store_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + packed + ")");
            return true;
        }
        if (image.storage_format ==
                aurora::BindingSlot::StorageFormat::R32Uint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::R32Sint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba8Uint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba8Sint) {
            if (!texel.is_vector() || texel.count() != 4)
                return fail(error,
                            "OpImageWrite packed/R32 integer texel must be a "
                            "4-component 32-bit integer vector");
            for (uint32_t c = 0; c < 4; ++c)
                if (texel.comp(c).ty != "i32")
                    return fail(error,
                                "OpImageWrite packed/R32 integer texel must "
                                "have 32-bit integer components");
            std::string word = texel.comp(0).text;
            if (image.storage_format ==
                    aurora::BindingSlot::StorageFormat::Rgba8Uint ||
                image.storage_format ==
                    aurora::BindingSlot::StorageFormat::Rgba8Sint) {
                word.clear();
                for (uint32_t c = 0; c < 4; ++c) {
                    const std::string byte = tmp_expr(
                        "and i32 " + texel.comp(c).text + ", 255");
                    std::string ch = byte;
                    if (c != 0)
                        ch = tmp_expr("shl i32 " + byte + ", " +
                                      std::to_string(8 * c));
                    word = word.empty()
                               ? ch
                               : tmp_expr("or i32 " + word + ", " + ch);
                }
            }
            emit_line(
                image.storage_array
                    ? "call void @aurora.storage_image_store_u32_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + word + ")"
                    : "call void @aurora.storage_image_store_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + word + ")");
            return true;
        }
        {
            const auto wfmt = image.storage_format;
            const bool wr8 =
                wfmt == aurora::BindingSlot::StorageFormat::R8Uint ||
                wfmt == aurora::BindingSlot::StorageFormat::R8Sint;
            const bool wr16 =
                wfmt == aurora::BindingSlot::StorageFormat::R16Uint ||
                wfmt == aurora::BindingSlot::StorageFormat::R16Sint;
            const bool wrg16 =
                wfmt == aurora::BindingSlot::StorageFormat::Rg16Uint ||
                wfmt == aurora::BindingSlot::StorageFormat::Rg16Sint;
            if (wr8 || wr16 || wrg16) {
                if (!texel.is_vector() || texel.count() != 4)
                    return fail(error,
                                "OpImageWrite narrow integer texel must be a "
                                "4-component 32-bit integer vector");
                for (uint32_t c = 0; c < 4; ++c)
                    if (texel.comp(c).ty != "i32")
                        return fail(error,
                                    "OpImageWrite narrow integer texel must "
                                    "have 32-bit integer components");
                const bool is_signed =
                    wfmt == aurora::BindingSlot::StorageFormat::R8Sint ||
                    wfmt == aurora::BindingSlot::StorageFormat::R16Sint ||
                    wfmt == aurora::BindingSlot::StorageFormat::Rg16Sint;
                const uint32_t bits = wr8 ? 8u : 16u;
                auto clamp_to = [&](const std::string& v) -> std::string {
                    if (is_signed) {
                        const int64_t hi = (int64_t(1) << (bits - 1)) - 1;
                        const int64_t lo = -(int64_t(1) << (bits - 1));
                        const std::string gt = tmp_expr(
                            "icmp sgt i32 " + v + ", " + std::to_string(hi));
                        const std::string a = tmp_expr(
                            "select i1 " + gt + ", i32 " + std::to_string(hi) +
                            ", i32 " + v);
                        const std::string lt = tmp_expr(
                            "icmp slt i32 " + a + ", " + std::to_string(lo));
                        return tmp_expr("select i1 " + lt + ", i32 " +
                                        std::to_string(lo) + ", i32 " + a);
                    }
                    const uint32_t hi = (1u << bits) - 1u;
                    const std::string gt = tmp_expr(
                        "icmp ugt i32 " + v + ", " + std::to_string(hi));
                    return tmp_expr("select i1 " + gt + ", i32 " +
                                    std::to_string(hi) + ", i32 " + v);
                };
                const std::string v0 = clamp_to(texel.comp(0).text);
                if (wrg16) {
                    const std::string v1 = clamp_to(texel.comp(1).text);
                    const std::string lo =
                        tmp_expr("and i32 " + v0 + ", 65535");
                    const std::string hi0 =
                        tmp_expr("and i32 " + v1 + ", 65535");
                    const std::string hi =
                        tmp_expr("shl i32 " + hi0 + ", 16");
                    const std::string word =
                        tmp_expr("or i32 " + lo + ", " + hi);
                    emit_line(
                        image.storage_array
                            ? "call void @aurora.storage_image_store_u32_array(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " +
                                  std::to_string(image.storage_array_count) +
                                  ", i32 " + image.storage_array_index +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + word + ")"
                            : "call void @aurora.storage_image_store_u32(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + word + ")");
                } else {
                    const char* fn =
                        wr8 ? "@aurora.storage_image_store_b8"
                            : "@aurora.storage_image_store_b16";
                    emit_line(
                        image.storage_array
                            ? std::string("call void ") + fn +
                                  "_array(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " +
                                  std::to_string(image.storage_array_count) +
                                  ", i32 " + image.storage_array_index +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + v0 + ")"
                            : std::string("call void ") + fn + "(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + v0 + ")");
                }
                return true;
            }
        }
        if (!texel.is_vector() || texel.count() != 4)
            return fail(error, "OpImageWrite texel must be a vec4");
        if (image.storage_format ==
                aurora::BindingSlot::StorageFormat::R32Sfloat ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba16Uint ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rgba16Sint) {
            const bool is_f32 =
                image.storage_format ==
                aurora::BindingSlot::StorageFormat::R32Sfloat;
            if (is_f32) {
                for (uint32_t c = 0; c < 4; ++c)
                    if (texel.comp(c).ty != "float")
                        return fail(error,
                                    "OpImageWrite R32_SFLOAT texel must have "
                                    "32-bit float components");
                const std::string word = tmp_expr(
                    "bitcast float " + texel.comp(0).text + " to i32");
                emit_line(
                    image.storage_array
                        ? "call void "
                          "@aurora.storage_image_store_u32_array(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              std::to_string(image.storage_array_count) +
                              ", i32 " + image.storage_array_index +
                              ", i32 " + coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + word + ")"
                        : "call void @aurora.storage_image_store_u32(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + word + ")");
                return true;
            }
            for (uint32_t c = 0; c < 4; ++c)
                if (texel.comp(c).ty != "i32")
                    return fail(error,
                                "OpImageWrite RGBA16_UINT/SINT texel must "
                                "have 32-bit integer components");
            std::string half[4];
            for (uint32_t c = 0; c < 4; ++c)
                half[c] = tmp_expr(
                    "and i32 " + texel.comp(c).text + ", 65535");
            const std::string g_shift =
                tmp_expr("shl i32 " + half[1] + ", 16");
            const std::string lo =
                tmp_expr("or i32 " + half[0] + ", " + g_shift);
            const std::string a_shift =
                tmp_expr("shl i32 " + half[3] + ", 16");
            const std::string hi =
                tmp_expr("or i32 " + half[2] + ", " + a_shift);
            emit_line(
                image.storage_array
                    ? "call void "
                      "@aurora.storage_image_store_pair_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + lo + ", i32 " + hi +
                          ")"
                    : "call void @aurora.storage_image_store_pair(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + lo + ", i32 " + hi +
                          ")");
            return true;
        }
        for (uint32_t c = 0; c < 4; ++c)
            if (texel.comp(c).ty != "float")
                return fail(error,
                            "OpImageWrite texel must have 32-bit float "
                            "components");
        if (image.storage_format ==
            aurora::BindingSlot::StorageFormat::Rgba16f) {
            // Convert each channel f32 -> binary16 (RNE, canonical NaN) and
            // pack R|G<<16 (low word), B|A<<16 (high word).
            std::string half[4];
            for (uint32_t c = 0; c < 4; ++c) {
                const std::string fbits = tmp_expr(
                    "bitcast float " + texel.comp(c).text + " to i32");
                half[c] = storage_f32_to_f16_bits(fbits);
            }
            const std::string r = tmp_expr(
                "and i32 " + half[0] + ", 65535");
            const std::string g_shift = tmp_expr(
                "shl i32 " + half[1] + ", 16");
            const std::string lo = tmp_expr(
                "or i32 " + r + ", " + g_shift);
            const std::string b = tmp_expr(
                "and i32 " + half[2] + ", 65535");
            const std::string a_shift = tmp_expr(
                "shl i32 " + half[3] + ", 16");
            const std::string hi = tmp_expr(
                "or i32 " + b + ", " + a_shift);
            emit_line(
                image.storage_array
                    ? "call void @aurora.storage_image_store_rgba16f_array("
                      "i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + lo + ", i32 " + hi +
                          ")"
                    : "call void @aurora.storage_image_store_rgba16f(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + lo + ", i32 " + hi +
                          ")");
            return true;
        }
        if (image.storage_format ==
                aurora::BindingSlot::StorageFormat::R16Sfloat ||
            image.storage_format ==
                aurora::BindingSlot::StorageFormat::Rg16Sfloat) {
            if (!texel.is_vector() || texel.count() != 4)
                return fail(error,
                            "OpImageWrite half-float texel must be a "
                            "4-component float vector");
            for (uint32_t c = 0; c < 4; ++c)
                if (texel.comp(c).ty != "float")
                    return fail(error,
                                "OpImageWrite half-float texel must have "
                                "32-bit float components");
            const std::string fbits = tmp_expr(
                "bitcast float " + texel.comp(0).text + " to i32");
            const std::string h0 =
                tmp_expr("and i32 " +
                         storage_f32_to_f16_bits(fbits) + ", 65535");
            if (image.storage_format ==
                aurora::BindingSlot::StorageFormat::R16Sfloat) {
                emit_line(
                    image.storage_array
                        ? "call void @aurora.storage_image_store_b16_array(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              std::to_string(image.storage_array_count) +
                              ", i32 " + image.storage_array_index + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + h0 + ")"
                        : "call void @aurora.storage_image_store_b16(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + h0 + ")");
            } else {
                const std::string fbits1 = tmp_expr(
                    "bitcast float " + texel.comp(1).text + " to i32");
                const std::string h1_0 =
                    tmp_expr("and i32 " +
                             storage_f32_to_f16_bits(fbits1) + ", 65535");
                const std::string h1 =
                    tmp_expr("shl i32 " + h1_0 + ", 16");
                const std::string word =
                    tmp_expr("or i32 " + h0 + ", " + h1);
                emit_line(
                    image.storage_array
                        ? "call void @aurora.storage_image_store_u32_array(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              std::to_string(image.storage_array_count) +
                              ", i32 " + image.storage_array_index + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + word + ")"
                        : "call void @aurora.storage_image_store_u32(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + word + ")");
            }
            return true;
        }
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
        emit_line(
            image.storage_array
                ? "call void @aurora.storage_image_store_array(i32 " +
                      std::to_string(image.storage_desc) + ", i32 " +
                      std::to_string(image.storage_array_count) + ", i32 " +
                      image.storage_array_index + ", i32 " +
                      coord.comp(0).text + ", i32 " + coord.comp(1).text +
                      ", i32 " + word + ")"
                : "call void @aurora.storage_image_store(i32 " +
                      std::to_string(image.storage_desc) + ", i32 " +
                      coord.comp(0).text + ", i32 " + coord.comp(1).text +
                      ", i32 " + word + ")");
        return true;
    }

    // OpImageQuerySizeLod / OpImageQueryLevels on a combined sampled image.
    // The descriptor carries the runtime dimensions in the constant bank; the
    // backend lowers the width/height/mip-count intrinsics to immediate-offset
    // LDC reads from the bound descriptor slot (static binding indices only).
    bool image_query_sampled(const Insn& ins, bool levels,
                             std::string* error) {
        const char* what = levels ? "OpImageQueryLevels" : "OpImageQuerySizeLod";
        if (ins.args.size() < 3)
            return fail(error, std::string("malformed ") + what);
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted image;
        if (!operand(ins.args[2], &image, error)) return false;
        if (!image.sampled_image)
            return fail(error, std::string(what) +
                                   " requires a loaded combined image sampler "
                                   "(sampler2D and friends)");
        if (image.tex_desc.empty())
            return fail(error, std::string(what) +
                                   " sampled image has no descriptor slot");
        const Type* rt = type_of(result_type);
        if (levels) {
            if (!rt || rt->kind != Type::Int || rt->width != 32)
                return fail(error, "OpImageQueryLevels result must be a "
                                    "32-bit integer scalar");
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            out.text = tmp_expr("call i32 @aurora.texture_mip_count(i32 " +
                                image.tex_desc + ")");
            values_[result_id] = out;
            return true;
        }
        if (!rt || rt->kind != Type::Vector || rt->count != 2)
            return fail(error,
                        "OpImageQuerySizeLod result must be an ivec2/uvec2");
        const Type* re = type_of(rt->elem);
        if (!re || re->kind != Type::Int || re->width != 32)
            return fail(error,
                        "OpImageQuerySizeLod result components must be 32-bit "
                        "integers");
        Emitted out;
        out.ty = "i32";
        out.uniform = false;
        const char* fields[2] = {"@aurora.texture_width",
                                 "@aurora.texture_height"};
        for (uint32_t c = 0; c < 2; ++c) {
            Emitted ce;
            ce.ty = "i32";
            ce.uniform = false;
            ce.text = tmp_expr(std::string("call i32 ") + fields[c] +
                               "(i32 " + image.tex_desc + ")");
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    bool image_query_size_storage(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpImageQuerySize");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        Emitted image;
        if (!operand(ins.args[2], &image, error)) return false;
        if (image.texel_buffer) {
            if (!rt || rt->kind != Type::Int || rt->width != 32)
                return fail(error,
                            "OpImageQuerySize texel buffer result must be a "
                            "scalar 32-bit integer");
            if (!storage_image_handle(image, "OpImageQuerySize", error))
                return false;
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            out.text = tmp_expr(
                image.storage_array
                    ? "call i32 @aurora.storage_image_dim_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 1)"
                    : "call i32 @aurora.storage_image_dim(i32 " +
                          std::to_string(image.storage_desc) + ", i32 1)");
            values_[result_id] = out;
            return true;
        }
        if (image.storage_1d && !image.storage_arrayed) {
            if (!rt || rt->kind != Type::Int || rt->width != 32)
                return fail(error,
                            "OpImageQuerySize for a 1D storage image must be "
                            "a scalar 32-bit integer");
            if (!storage_image_handle(image, "OpImageQuerySize", error))
                return false;
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            out.text = tmp_expr(
                image.storage_array
                    ? "call i32 @aurora.storage_image_dim_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 0)"
                    : "call i32 @aurora.storage_image_dim(i32 " +
                          std::to_string(image.storage_desc) + ", i32 0)");
            values_[result_id] = out;
            return true;
        }
        if (!rt || rt->kind != Type::Vector || rt->count != 2)
            return fail(error,
                        "OpImageQuerySize result must be an ivec2");
        const Type* re = type_of(rt->elem);
        if (!re || re->kind != Type::Int || re->width != 32)
            return fail(error,
                        "OpImageQuerySize result must be a 32-bit integer "
                        "vector");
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
                image.storage_array
                    ? "call i32 @aurora.storage_image_dim_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          std::to_string(c) + ")"
                    : "call i32 @aurora.storage_image_dim(i32 " +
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
            ce.deriv_uses_flat =
                v.comp(c).deriv_uses_flat || s.deriv_uses_flat;
            std::string vx, vy, sx, sy;
            if (value_derivative(v.comp(c), false, &vx, error) &&
                value_derivative(v.comp(c), true, &vy, error) &&
                value_derivative(s, false, &sx, error) &&
                value_derivative(s, true, &sy, error)) {
                const std::string gx0 =
                    tmp_expr("fmul float " + vx + ", " + s.text);
                const std::string gx1 =
                    tmp_expr("fmul float " + v.comp(c).text + ", " + sx);
                const std::string gy0 =
                    tmp_expr("fmul float " + vy + ", " + s.text);
                const std::string gy1 =
                    tmp_expr("fmul float " + v.comp(c).text + ", " + sy);
                ce.gx = tmp_expr("fadd float " + gx0 + ", " + gx1);
                ce.gy = tmp_expr("fadd float " + gy0 + ", " + gy1);
            }
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    // ----- matrix arithmetic ----------------------------------------------
    // SPIR-V matrices are column-major: `comps[c*rows + r]` is column c,
    // row r.  All operations scalarise to fmul/fadd SSA; the AISA backend
    // then sees plain float arithmetic (no matrix instruction exists).
    bool matrix_math(const Insn& ins, std::string* error) {
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "matrix op has an unknown result type");
        Emitted a, b;
        if (!operand(ins.args[2], &a, error)) return false;
        if (ins.op != OpTranspose)
            if (!operand(ins.args[3], &b, error)) return false;

        auto fmul = [&](const Emitted& x, const Emitted& y) {
            return tmp_expr("fmul float " + x.text + ", " + y.text);
        };
        auto sum_terms = [&](std::vector<std::string> terms) {
            std::string acc = terms.front();
            for (size_t i = 1; i < terms.size(); ++i)
                acc = tmp_expr("fadd float " + acc + ", " + terms[i]);
            return acc;
        };

        if (ins.op == OpTranspose) {
            const uint32_t rows = a.rows;
            const uint32_t cols = a.is_matrix()
                                      ? static_cast<uint32_t>(a.comps.size()) /
                                            (rows ? rows : 1)
                                      : 0;
            if (!a.is_matrix() || rows == 0 || cols == 0)
                return fail(error, "OpTranspose operand is not a matrix");
            if (matrix_rows(result_type) != cols ||
                matrix_cols(result_type) != rows)
                return fail(error, "OpTranspose result shape mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = cols;  // transposed rows = original columns
            out.ty = a.ty;
            out.uniform = a.uniform;
            for (uint32_t j = 0; j < rows; ++j)
                for (uint32_t i = 0; i < cols; ++i)
                    out.comps.push_back(a.comps[i * rows + j]);
            values_[result_id] = out;
            return true;
        }

        if (ins.op == OpOuterProduct) {
            if (rt->kind != Type::Matrix || !a.is_vector() ||
                !b.is_vector())
                return fail(error,
                            "OpOuterProduct needs two vectors and a matrix "
                            "result");
            const uint32_t rows = a.count();
            const uint32_t cols = b.count();
            if (matrix_rows(result_type) != rows ||
                matrix_cols(result_type) != cols)
                return fail(error, "OpOuterProduct shape mismatch");
            if (a.ty != "float" || b.ty != "float")
                return fail(error, "OpOuterProduct needs 32-bit float "
                                   "vectors");
            Emitted out;
            out.matrix = true;
            out.rows = rows;
            out.ty = "float";
            out.uniform = a.uniform && b.uniform;
            for (uint32_t c = 0; c < cols; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    Emitted ce;
                    ce.ty = "float";
                    ce.uniform = out.uniform;
                    ce.text = fmul(a.comp(r), b.comp(c));
                    out.comps.push_back(ce);
                }
            }
            values_[result_id] = out;
            return true;
        }

        if (ins.op == OpMatrixTimesScalar) {
            if (!a.is_matrix() || rt->kind != Type::Matrix)
                return fail(error,
                            "OpMatrixTimesScalar needs matrix operands");
            if (matrix_rows(result_type) != a.rows ||
                matrix_cols(result_type) * a.rows != a.comps.size())
                return fail(error, "OpMatrixTimesScalar shape mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = a.rows;
            out.ty = a.ty;
            out.uniform = a.uniform;
            for (const Emitted& c : a.comps) {
                Emitted ce;
                ce.ty = "float";
                ce.uniform = a.uniform;
                ce.text = fmul(c, b);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }

        if (ins.op == OpMatrixTimesVector ||
            ins.op == OpVectorTimesMatrix) {
            if (rt->kind != Type::Vector)
                return fail(error, "matrix*vector result must be a vector");
            const bool vec_left = ins.op == OpVectorTimesMatrix;
            if (vec_left ? (!a.is_vector() || !b.is_matrix())
                         : (!a.is_matrix() || !b.is_vector()))
                return fail(error, "matrix*vector operand shape mismatch");
            const Emitted& v = vec_left ? a : b;
            const Emitted& m = vec_left ? b : a;
            const uint32_t mrows = m.rows;
            const uint32_t mcols = m.comps.size() / (mrows ? mrows : 1);
            Emitted out;
            out.ty = "float";
            out.uniform = a.uniform && b.uniform;
            if (!vec_left) {
                if (v.count() != mcols || rt->count != mrows)
                    return fail(error, "matrix*vector shape mismatch");
                for (uint32_t r = 0; r < mrows; ++r) {
                    std::vector<std::string> terms;
                    for (uint32_t c = 0; c < mcols; ++c)
                        terms.push_back(
                            fmul(m.comps[c * mrows + r], v.comps[c]));
                    Emitted ce;
                    ce.ty = "float";
                    ce.uniform = out.uniform;
                    ce.text = sum_terms(std::move(terms));
                    out.comps.push_back(ce);
                }
            } else {
                if (v.count() != mrows || rt->count != mcols)
                    return fail(error, "vector*matrix shape mismatch");
                for (uint32_t c = 0; c < mcols; ++c) {
                    std::vector<std::string> terms;
                    for (uint32_t r = 0; r < mrows; ++r)
                        terms.push_back(
                            fmul(v.comps[r], m.comps[c * mrows + r]));
                    Emitted ce;
                    ce.ty = "float";
                    ce.uniform = out.uniform;
                    ce.text = sum_terms(std::move(terms));
                    out.comps.push_back(ce);
                }
            }
            values_[result_id] = out;
            return true;
        }

        if (ins.op == OpMatrixTimesMatrix) {
            if (rt->kind != Type::Matrix || !a.is_matrix() || !b.is_matrix())
                return fail(error, "OpMatrixTimesMatrix needs matrix operands");
            const uint32_t arows = a.rows;
            const uint32_t acols =
                a.comps.size() / (arows ? arows : 1);
            const uint32_t brows = b.rows;
            const uint32_t bcols =
                b.comps.size() / (brows ? brows : 1);
            if (acols != brows)
                return fail(error, "OpMatrixTimesMatrix inner shape mismatch");
            if (matrix_rows(result_type) != arows ||
                matrix_cols(result_type) != bcols)
                return fail(error,
                            "OpMatrixTimesMatrix result shape mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = arows;
            out.ty = a.ty;
            out.uniform = a.uniform && b.uniform;
            for (uint32_t c = 0; c < bcols; ++c) {
                for (uint32_t r = 0; r < arows; ++r) {
                    std::vector<std::string> terms;
                    for (uint32_t k = 0; k < acols; ++k)
                        terms.push_back(fmul(a.comps[k * arows + r],
                                             b.comps[c * brows + k]));
                    Emitted ce;
                    ce.ty = "float";
                    ce.uniform = out.uniform;
                    ce.text = sum_terms(std::move(terms));
                    out.comps.push_back(ce);
                }
            }
            values_[result_id] = out;
            return true;
        }
        return fail(error, "unsupported matrix opcode");
    }

    // OpDot: GLSL `dot()` inside helper functions and shader bodies.
    bool dot_product(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed OpDot");
        const uint32_t result_id = ins.args[1];
        Emitted a, b;
        if (!operand(ins.args[2], &a, error) ||
            !operand(ins.args[3], &b, error))
            return false;
        if (!a.is_vector() || !b.is_vector() ||
            a.comps.size() != b.comps.size())
            return fail(error, "OpDot operand shape mismatch");
        if (a.comps.empty()) return fail(error, "OpDot of a zero-width vector");
        std::string acc = tmp_expr("fmul float " + a.comps[0].text + ", " +
                                   b.comps[0].text);
        for (size_t i = 1; i < a.comps.size(); ++i) {
            const std::string term = tmp_expr(
                "fmul float " + a.comps[i].text + ", " + b.comps[i].text);
            acc = tmp_expr("fadd float " + acc + ", " + term);
        }
        Emitted e;
        e.ty = "float";
        e.uniform = a.uniform && b.uniform;
        e.text = acc;
        values_[result_id] = e;
        return true;
    }

    // Materialise the pointer components returned by an inlined helper.
    // The call's LLVM return value is unpacked according to the canonical
    // pointer-return ABI in pointer_values.hpp.
    bool bind_pointer_return_value(uint32_t result_type_id, uint32_t result_id,
                                   const std::string& value_name,
                                   std::string* error) {
        PointerReturnAbi abi;
        if (!pointer_return_abi_for(result_type_id, &abi, error))
            return false;
        const Type* pt = type_of(result_type_id);
        if (!pt || pt->kind != Type::Pointer)
            return fail(error, "pointer return has a non-pointer type");
        Ptr p;
        p.cur_type = pt->elem;
        p.storage = pt->width;
        p.pointer_value_ready = true;
        p.variable_pointer = true;
        if (pt->width == StorageStorageBuffer) {
            p.space = Ptr::Space::Storage;
            if (opts_.robust_buffer_access) {
                p.val_addr = tmp_expr("extractvalue " + abi.llvm_type + " " +
                                      value_name + ", 0");
                p.val_base = tmp_expr("extractvalue " + abi.llvm_type + " " +
                                      value_name + ", 1");
                p.val_end = tmp_expr("extractvalue " + abi.llvm_type + " " +
                                     value_name + ", 2");
            } else {
                p.val_addr = value_name;
            }
        } else if (pt->width == StorageWorkgroup) {
            p.space = Ptr::Space::Shared;
            p.val_wg = value_name;
        } else if (pt->width == StoragePhysicalStorageBuffer) {
            p.space = Ptr::Space::Physical;
            p.val_addr = value_name;
            p.llvm = tmp_expr("inttoptr i64 " + value_name + " to ptr");
            uses_bda_ = true;
            Emitted iv;
            iv.ty = "i64";
            iv.uniform = false;
            iv.text = value_name;
            values_[result_id] = iv;
        } else {
            return fail(error, "pointer return storage class " +
                                   std::to_string(pt->width) +
                                   " is not supported");
        }
        auto oit = ptr_origin_.find(result_id);
        p.origin_var = oit == ptr_origin_.end() ? 0u : oit->second;
        ptrs_[result_id] = p;
        return true;
    }

    // OpFunctionCall.  The callee stays a real LLVM function here; `opt`'s
    // AlwaysInliner expands every helper into @main before the AISA backend,
    // which has no call/return instruction.  Vectors and matrices cross the
    // signature as scalar structs.
    bool function_call(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpFunctionCall");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const uint32_t callee_id = ins.args[2];
        const Function* callee = nullptr;
        for (const Function& f : functions_)
            if (f.id == callee_id) callee = &f;
        if (!callee)
            return fail(error, "OpFunctionCall names an unknown function");
        if (callee->id == entry_id_)
            return fail(error,
                        "recursive/cross-entry OpFunctionCall is not "
                        "supported");
        if (result_type != callee->return_type)
            return fail(error,
                        "OpFunctionCall result type does not match the callee");
        if (callee->param_ids.size() != ins.args.size() - 3)
            return fail(error, "OpFunctionCall argument count mismatch");

        const Type* ret = type_of(callee->return_type);
        std::string ret_sig;
        PointerReturnAbi ret_abi;
        const bool ret_is_pointer = ret && ret->kind == Type::Pointer;
        if (ret_is_pointer) {
            if (!pointer_return_abi_for(callee->return_type, &ret_abi, error))
                return false;
            ret_sig = ret_abi.llvm_type;
        } else if (!signature_type(ret, &ret_sig, error)) {
            return false;
        }

        std::string call = "call " + ret_sig + " @fn" +
                           std::to_string(callee->id) + "(";
        bool need_arg_comma = false;
        auto append_arg = [&](const std::string& typed_text) {
            if (need_arg_comma) call += ", ";
            call += typed_text;
            need_arg_comma = true;
        };
        for (size_t i = 0; i < callee->param_ids.size(); ++i) {
            const uint32_t ptid = callee->param_types[i];
            const Type* pt = type_of(ptid);
            if (pt && pt->kind == Type::Pointer &&
                pt->width != StorageFunction &&
                pt->width != StoragePrivate) {
                if (!validate_pointer_value_type(
                        ptid, "OpFunctionCall pointer argument", error))
                    return false;
                std::string addr, base, end, wg;
                if (!pointer_value_components(ins.args[3 + i], ptid, &addr,
                                              &base, &end, &wg, error))
                    return false;
                if (pt->width == StorageStorageBuffer) {
                    append_arg("i64 " + addr);
                    if (opts_.robust_buffer_access) {
                        append_arg("i64 " + base);
                        append_arg("i64 " + end);
                    }
                } else if (pt->width == StorageWorkgroup) {
                    append_arg("i32 " + wg);
                } else if (pt->width == StoragePhysicalStorageBuffer) {
                    append_arg("i64 " + addr);
                } else {
                    return fail(error,
                                "unsupported helper pointer parameter "
                                "storage class " +
                                    std::to_string(pt->width));
                }
                continue;
            }
            std::string sig;
            if (!signature_type(pt, &sig, error)) return false;
            Emitted arg;
            std::string text;
            if (pt && pt->kind == Type::Pointer) {
                if (!pointer_argument(ins.args[3 + i], pt, ins.args[1],
                                      static_cast<uint32_t>(i), &text, error))
                    return false;
            } else {
                if (!operand(ins.args[3 + i], &arg, error)) return false;
                if (!pack_value(pt, arg, &text, error)) return false;
            }
            append_arg(sig + " " + text);
        }
        if (uses_helper_state_)
            append_arg("ptr " + helper_state_ptr_);
        for (uint32_t id : shared_priv_ids_) {
            auto pit = ptrs_.find(id);
            if (pit == ptrs_.end() || pit->second.llvm.empty())
                return fail(error,
                            "shared Private variable '" +
                                std::to_string(id) +
                                "' has no storage pointer");
            append_arg("ptr " + pit->second.llvm);
        }
        call += ")";
        if (ret->kind == Type::Void) {
            emit_line(call);
            return true;
        }
        const std::string res = tmp_expr(call);
        if (ret_is_pointer)
            return bind_pointer_return_value(result_type, result_id, res,
                                             error);
        Emitted out;
        if (ret->kind == Type::Vector || ret->kind == Type::Matrix) {
            const Type* st = scalar_of(ret);
            out.ty = promoted_ty(*st);
            out.matrix = ret->kind == Type::Matrix;
            if (out.matrix) out.rows = matrix_rows(callee->return_type);
            out.uniform = false;
            for (uint32_t k = 0; k < value_scalars(ret); ++k) {
                Emitted ce;
                ce.ty = out.ty;
                ce.text = tmp_expr("extractvalue " + ret_sig + " " + res +
                                   ", " + std::to_string(k));
                out.comps.push_back(ce);
            }
        } else {
            out.ty = promoted_ty(*ret);
            out.text = res;
            out.uniform = false;
        }
        values_[result_id] = out;
        return true;
    }

    // Pointer argument to an LLVM helper.  glslang passes function parameters
    // as pointers into Function storage.  Scalars already have one alloca;
    // vectors/matrices are stored scalar-wise, so they are packed into a
    // fresh contiguous alloca that SROA removes after inlining.
    bool pointer_argument(uint32_t ptr_id, const Type* ptr_type,
                          uint32_t call_id, uint32_t arg_index,
                          std::string* out, std::string* error) {
        if (!ptr_type || ptr_type->kind != Type::Pointer)
            return fail(error, "helper pointer argument has a bad type");
        auto pit = ptrs_.find(ptr_id);
        if (pit == ptrs_.end())
            return fail(error, "helper pointer argument is not a pointer");
        Ptr p = pit->second;
        if (p.space != Ptr::Space::Function)
            return fail(error, "helper pointer argument must be Function "
                               "storage");
        if (p.scalars.empty() && p.llvm.empty())
            return fail(error, "helper pointer argument has no address");
        if (p.scalars.empty()) {
            Ptr q = p;
            flush_ptr(&q);
            *out = q.llvm;
            return true;
        }
        const uint32_t pointee = ptr_type->elem;
        const Type* t = type_of(pointee);
        if (!t || (t->kind != Type::Vector && t->kind != Type::Matrix))
            return fail(error, "unsupported aggregate helper argument");
        // Load the aggregate through the normal load path (it emits loads
        // from the per-element allocas).
        const uint32_t saved = temp_value_id_;
        Insn li;
        li.op = OpLoad;
        li.args = {pointee, saved, ptr_id};
        if (!load(li, error)) return false;
        Emitted v;
        auto vit = values_.find(saved);
        if (vit == values_.end())
            return fail(error, "aggregate helper argument load failed");
        v = vit->second;
        values_.erase(saved);

        const bool mat = t->kind == Type::Matrix;
        const uint32_t rows = mat ? matrix_rows(pointee) : 0;
        const uint32_t cols = mat ? matrix_cols(pointee) : 0;
        const uint32_t stride =
            mat ? (matrix_stride(pointee) ? matrix_stride(pointee) : 4 * rows)
                : 4;
        const uint32_t words =
            mat ? cols * (stride / 4) : static_cast<uint32_t>(v.comps.size());
        const std::string elem_ty = v.ty.empty() ? "float" : v.ty;
        const Type* st = scalar_of(t);
        const uint32_t elem_bytes =
            st && st->kind == Type::Bool
                ? 1u
                : (st && (st->kind == Type::Int || st->kind == Type::Float) &&
                           st->width >= 8
                       ? st->width / 8u
                       : 4u);
        std::string slot;
        auto sit = call_arg_slots_.find({call_id, arg_index});
        if (sit != call_arg_slots_.end()) {
            slot = sit->second;
        } else {
            slot = new_tmp();
            os_ << "  " << slot << " = alloca [" << words << " x "
                << elem_ty << "], align 16\n";
        }        for (uint32_t k = 0; k < v.comps.size(); ++k) {
            const uint32_t word =
                mat ? (k / rows) * (stride / 4) + (k % rows) : k;
            const std::string at = new_tmp();
            os_ << "  " << at << " = getelementptr i8, ptr " << slot
                << ", i64 " << (mat ? word * 4u : word * elem_bytes)
                << "\n";
            os_ << "  store " << elem_ty << " " << v.comps[k].text
                << ", ptr " << at << ", align 4\n";
        }
        *out = slot;
        return true;
    }

    // Package a scalarised Emitted value into the LLVM type used by a helper
    // signature (scalar passthrough, or an insertvalue struct).
    bool pack_value(const Type* t, const Emitted& v, std::string* text,
                    std::string* error) {
        std::string sig;
        if (!signature_type(t, &sig, error)) return false;
        if (t->kind != Type::Vector && t->kind != Type::Matrix) {
            *text = v.text;
            return true;
        }
        const uint32_t n = value_scalars(t);
        if (v.comps.size() != n)
            return fail(error, "helper call argument shape mismatch");
        std::string cur = "undef";
        for (uint32_t k = 0; k < n; ++k)
            cur = tmp_expr("insertvalue " + sig + " " + cur + ", " +
                           v.comps[k].ty + " " + v.comps[k].text + ", " +
                           std::to_string(k));
        *text = cur;
        return true;
    }

    // Vector-wide and matrix GLSL.std.450 operations (length/distance/cross/
    // normalize/faceforward/reflect/refract and square-matrix determinant/
    // inverse).  These need whole-operand access rather than the componentwise
    // scalariser used for ordinary unary/binary extended instructions.
    bool glsl_vector_op(uint32_t op, uint32_t result_type,
                        const std::vector<Emitted>& args, uint32_t result_id,
                        std::string* error) {
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "GLSL.std.450 op has an unknown type");
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        auto fbin = [&](const char* name, const std::string& x,
                        const std::string& y) {
            return tmp_expr(std::string(name) + " float " + x + ", " + y);
        };
        auto require_vec = [&](const Emitted& e, uint32_t n) -> bool {
            if (!e.is_vector() || e.count() != n)
                return fail(error, "GLSL.std.450 vector operand width "
                                   "mismatch");
            for (const Emitted& c : e.comps)
                if (c.ty != "float")
                    return fail(error, "GLSL.std.450 vector operand must be "
                                       "32-bit float");
            return true;
        };
        auto dot_of = [&](const Emitted& a, const Emitted& b,
                          std::string* out) -> bool {
            if (a.count() != b.count() || a.count() == 0)
                return fail(error, "GLSL.std.450 dot operand width mismatch");
            for (uint32_t i = 0; i < a.count(); ++i)
                if (a.comp(i).ty != "float" || b.comp(i).ty != "float")
                    return fail(error, "GLSL.std.450 dot needs 32-bit float "
                                       "operands");
            std::string acc =
                fbin("fmul", a.comp(0).text, b.comp(0).text);
            for (uint32_t i = 1; i < a.count(); ++i) {
                const std::string term =
                    fbin("fmul", a.comp(i).text, b.comp(i).text);
                acc = fbin("fadd", acc, term);
            }
            *out = acc;
            return true;
        };

        if (op == GlslDeterminant || op == GlslMatrixInverse) {
            if (args.size() != 1)
                return fail(error, "GLSL.std.450 matrix op expects one "
                                   "operand");
            const Emitted& m = args[0];
            if (!m.is_matrix())
                return fail(error, "GLSL.std.450 determinant/inverse needs a "
                                   "matrix operand");
            const uint32_t rows = m.rows;
            if (rows == 0 || rows > 4 || m.comps.size() != rows * rows)
                return fail(error, "GLSL.std.450 determinant/inverse supports "
                                   "square 1x1..4x4 matrices only");
            std::vector<std::string> ent(rows * rows);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t c = 0; c < rows; ++c)
                    ent[r * rows + c] = m.comps[c * rows + r].text;
            std::function<std::string(int, const std::vector<std::string>&)>
                det = [&](int n, const std::vector<std::string>& e) {
                    if (n == 1) return e[0];
                    if (n == 2)
                        return fbin("fsub", fbin("fmul", e[0], e[3]),
                                    fbin("fmul", e[1], e[2]));
                    std::string acc;
                    for (int c = 0; c < n; ++c) {
                        std::vector<std::string> sub;
                        for (int r = 1; r < n; ++r)
                            for (int cc = 0; cc < n; ++cc)
                                if (cc != c) sub.push_back(e[r * n + cc]);
                        const std::string term =
                            fbin("fmul", e[c], det(n - 1, sub));
                        if (c == 0) acc = term;
                        else if (c & 1) acc = fbin("fsub", acc, term);
                        else acc = fbin("fadd", acc, term);
                    }
                    return acc;
                };
            const std::string d = det(static_cast<int>(rows), ent);
            if (op == GlslDeterminant) {
                if (rt->kind != Type::Float || rt->width != 32)
                    return fail(error, "GLSL.std.450 Determinant result must "
                                       "be a 32-bit float");
                Emitted out;
                out.ty = "float";
                out.uniform = m.uniform;
                out.text = d;
                values_[result_id] = out;
                return true;
            }
            if (rt->kind != Type::Matrix ||
                matrix_rows(result_type) != rows ||
                matrix_cols(result_type) != rows)
                return fail(error, "GLSL.std.450 MatrixInverse result shape "
                                   "mismatch");
            Emitted out;
            out.matrix = true;
            out.rows = rows;
            out.ty = "float";
            out.uniform = m.uniform;
            const std::string invdet = fbin("fdiv", flit(1.0f), d);
            for (uint32_t c = 0; c < rows; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    std::string cof;
                    if (rows == 1) {
                        cof = flit(1.0f);
                    } else {
                        std::vector<std::string> sub;
                        for (uint32_t rr = 0; rr < rows; ++rr) {
                            if (rr == c) continue;
                            for (uint32_t cc = 0; cc < rows; ++cc)
                                if (cc != r)
                                    sub.push_back(ent[rr * rows + cc]);
                        }
                        cof = det(static_cast<int>(rows - 1), sub);
                    }
                    if ((r + c) & 1u)
                        cof = fbin("fsub", flit(0.0f), cof);
                    Emitted ce;
                    ce.ty = "float";
                    ce.uniform = out.uniform;
                    ce.text = fbin("fmul", cof, invdet);
                    out.comps.push_back(ce);
                }
            }
            values_[result_id] = out;
            return true;
        }

        if (op == GlslLength) {
            if (args.size() != 1)
                return fail(error, "GLSL.std.450 Length expects one operand");
            if (rt->kind != Type::Float || rt->width != 32)
                return fail(error, "GLSL.std.450 Length result must be float");
            Emitted out;
            out.ty = "float";
            out.uniform = args[0].uniform;
            if (args[0].is_vector()) {
                if (!require_vec(args[0], args[0].count())) return false;
                std::string dot;
                if (!dot_of(args[0], args[0], &dot)) return false;
                out.text =
                    tmp_expr("call float @aurora.fsqrt(float " + dot + ")");
            } else {
                if (args[0].ty != "float")
                    return fail(error, "GLSL.std.450 Length needs a float "
                                       "operand");
                out.text =
                    tmp_expr("call float @aurora.fabs(float " +
                             args[0].text + ")");
            }
            values_[result_id] = out;
            return true;
        }
        if (op == GlslDistance) {
            if (args.size() != 2)
                return fail(error, "GLSL.std.450 Distance expects two "
                                   "operands");
            if (rt->kind != Type::Float || rt->width != 32)
                return fail(error, "GLSL.std.450 Distance result must be "
                                   "float");
            const bool vec = args[0].is_vector() || args[1].is_vector();
            std::string sum;
            const uint32_t count = vec ? args[0].count() : 1u;
            if (vec && (!require_vec(args[0], count) ||
                        !require_vec(args[1], count)))
                return false;
            if (!vec && (args[0].ty != "float" || args[1].ty != "float"))
                return fail(error, "GLSL.std.450 Distance needs float "
                                   "operands");
            for (uint32_t i = 0; i < count; ++i) {
                const std::string a0 =
                    vec ? args[0].comp(i).text : args[0].text;
                const std::string b0 =
                    vec ? args[1].comp(i).text : args[1].text;
                const std::string d = fbin("fsub", a0, b0);
                const std::string sq = fbin("fmul", d, d);
                sum = i == 0 ? sq : fbin("fadd", sum, sq);
            }
            Emitted out;
            out.ty = "float";
            out.uniform = args[0].uniform && args[1].uniform;
            out.text =
                tmp_expr("call float @aurora.fsqrt(float " + sum + ")");
            values_[result_id] = out;
            return true;
        }
        if (op == GlslCross) {
            if (args.size() != 2)
                return fail(error, "GLSL.std.450 Cross expects two operands");
            if (rt->kind != Type::Vector || rt->count != 3)
                return fail(error, "GLSL.std.450 Cross result must be vec3");
            if (!require_vec(args[0], 3) || !require_vec(args[1], 3))
                return false;
            const Emitted& a = args[0];
            const Emitted& b = args[1];
            Emitted out;
            out.ty = "float";
            out.uniform = a.uniform && b.uniform;
            const uint32_t idx[3][2][2] = {
                {{1, 2}, {2, 1}}, {{2, 0}, {0, 2}}, {{0, 1}, {1, 0}}};
            for (int k = 0; k < 3; ++k) {
                const std::string p0 = fbin(
                    "fmul", a.comp(idx[k][0][0]).text,
                    b.comp(idx[k][0][1]).text);
                const std::string p1 = fbin(
                    "fmul", a.comp(idx[k][1][0]).text,
                    b.comp(idx[k][1][1]).text);
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = fbin("fsub", p0, p1);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (op == GlslNormalize) {
            if (args.size() != 1)
                return fail(error, "GLSL.std.450 Normalize expects one "
                                   "operand");
            if (rt->kind != Type::Vector)
                return fail(error, "GLSL.std.450 Normalize result must be a "
                                   "vector");
            if (!require_vec(args[0], rt->count)) return false;
            std::string dot;
            if (!dot_of(args[0], args[0], &dot)) return false;
            const std::string len =
                tmp_expr("call float @aurora.fsqrt(float " + dot + ")");
            Emitted out;
            out.ty = "float";
            out.uniform = args[0].uniform;
            for (uint32_t i = 0; i < rt->count; ++i) {
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = fbin("fdiv", args[0].comp(i).text, len);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (op == GlslFaceForward) {
            if (args.size() != 3)
                return fail(error, "GLSL.std.450 FaceForward expects three "
                                   "operands");
            if (rt->kind != Type::Vector)
                return fail(error, "GLSL.std.450 FaceForward result must be "
                                   "a vector");
            if (!require_vec(args[0], rt->count) ||
                !require_vec(args[1], rt->count) ||
                !require_vec(args[2], rt->count))
                return false;
            std::string dot;
            if (!dot_of(args[2], args[1], &dot)) return false;
            const std::string neg = tmp_expr(
                "fcmp olt float " + dot + ", " + flit(0.0f));
            Emitted out;
            out.ty = "float";
            out.uniform =
                args[0].uniform && args[1].uniform && args[2].uniform;
            for (uint32_t i = 0; i < rt->count; ++i) {
                const std::string n = args[0].comp(i).text;
                const std::string nn = fbin("fsub", flit(0.0f), n);
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = tmp_expr("select i1 " + neg + ", float " + n +
                                   ", float " + nn);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (op == GlslReflect) {
            if (args.size() != 2)
                return fail(error, "GLSL.std.450 Reflect expects two "
                                   "operands");
            if (rt->kind != Type::Vector)
                return fail(error, "GLSL.std.450 Reflect result must be a "
                                   "vector");
            if (!require_vec(args[0], rt->count) ||
                !require_vec(args[1], rt->count))
                return false;
            std::string dot;
            if (!dot_of(args[1], args[0], &dot)) return false;
            const std::string two = fbin("fmul", flit(2.0f), dot);
            Emitted out;
            out.ty = "float";
            out.uniform = args[0].uniform && args[1].uniform;
            for (uint32_t i = 0; i < rt->count; ++i) {
                const std::string p =
                    fbin("fmul", two, args[1].comp(i).text);
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = fbin("fsub", args[0].comp(i).text, p);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        if (op == GlslRefract) {
            if (args.size() != 3)
                return fail(error, "GLSL.std.450 Refract expects three "
                                   "operands");
            if (rt->kind != Type::Vector)
                return fail(error, "GLSL.std.450 Refract result must be a "
                                   "vector");
            if (!require_vec(args[0], rt->count) ||
                !require_vec(args[1], rt->count))
                return false;
            if (args[2].ty != "float" || args[2].is_vector())
                return fail(error, "GLSL.std.450 Refract eta must be a float");
            const std::string eta = args[2].text;
            std::string dot;
            if (!dot_of(args[1], args[0], &dot)) return false;
            const std::string eta2 = fbin("fmul", eta, eta);
            const std::string dot2 = fbin("fmul", dot, dot);
            const std::string omd = fbin("fsub", flit(1.0f), dot2);
            const std::string k =
                fbin("fsub", flit(1.0f), fbin("fmul", eta2, omd));
            const std::string under =
                tmp_expr("fcmp olt float " + k + ", " + flit(0.0f));
            const std::string sk =
                tmp_expr("call float @aurora.fsqrt(float " + k + ")");
            const std::string coef =
                fbin("fadd", fbin("fmul", eta, dot), sk);
            Emitted out;
            out.ty = "float";
            out.uniform = args[0].uniform && args[1].uniform &&
                          args[2].uniform;
            for (uint32_t i = 0; i < rt->count; ++i) {
                const std::string ei =
                    fbin("fmul", eta, args[0].comp(i).text);
                const std::string cn =
                    fbin("fmul", coef, args[1].comp(i).text);
                const std::string val = fbin("fsub", ei, cn);
                Emitted ce;
                ce.ty = "float";
                ce.uniform = out.uniform;
                ce.text = tmp_expr("select i1 " + under + ", float " +
                                   flit(0.0f) + ", float " + val);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }
        return fail(error, "GLSL.std.450 op " + std::to_string(op) +
                               " is not a vector/matrix operation");
    }

    // Bounded GLSL.std.450 pack/unpack family (2x16 and 4x8 snorm/unorm,
    // plus half2x16).  Every step lowers to existing AISA integer/FP
    // operations and the existing f16 conversion intrinsics.
    bool glsl_pack_unpack(uint32_t op, uint32_t result_type,
                          const std::vector<Emitted>& args, uint32_t result_id,
                          std::string* error) {
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "GLSL.std.450 pack/unpack has an unknown "
                                   "result type");
        if (args.size() != 1)
            return fail(error, "GLSL.std.450 pack/unpack expects one operand");
        const Emitted& a = args[0];
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const bool packing = op == GlslPackSnorm4x8 ||
                             op == GlslPackUnorm4x8 ||
                             op == GlslPackSnorm2x16 ||
                             op == GlslPackUnorm2x16 ||
                             op == GlslPackHalf2x16;
        if (packing) {
            if (rt->kind != Type::Int || rt->width != 32)
                return fail(error, "GLSL.std.450 pack result must be a "
                                   "32-bit integer");
            const bool half = op == GlslPackHalf2x16;
            const bool lanes16 = op == GlslPackSnorm2x16 ||
                                 op == GlslPackUnorm2x16 || half;
            const bool snorm = op == GlslPackSnorm4x8 ||
                               op == GlslPackSnorm2x16;
            const uint32_t count = lanes16 ? 2u : 4u;
            if (!a.is_vector() || a.count() != count)
                return fail(error, "GLSL.std.450 pack operand width does not "
                                   "match the instruction");
            for (uint32_t c = 0; c < count; ++c)
                if (a.comp(c).ty != "float")
                    return fail(error, "GLSL.std.450 pack needs 32-bit float "
                                       "components");
            const uint32_t width = lanes16 ? 16u : 8u;
            const uint32_t mask = (1u << width) - 1u;
            const float scale = snorm ? (lanes16 ? 32767.0f : 127.0f)
                                      : (lanes16 ? 65535.0f : 255.0f);
            std::string acc;
            for (uint32_t c = 0; c < count; ++c) {
                std::string part;
                if (half) {
                    const std::string h = f32_to_f16_value(a.comp(c).text);
                    part = tmp_expr("zext i16 " + h + " to i32");
                } else {
                    std::string x = a.comp(c).text;
                    if (snorm) {
                        x = tmp_expr("call float @aurora.fmax(float " + x +
                                     ", float " + flit(-1.0f) + ")");
                        x = tmp_expr("call float @aurora.fmin(float " + x +
                                     ", float " + flit(1.0f) + ")");
                    } else {
                        x = tmp_expr("call float @aurora.fmax(float " + x +
                                     ", float " + flit(0.0f) + ")");
                        x = tmp_expr("call float @aurora.fmin(float " + x +
                                     ", float " + flit(1.0f) + ")");
                    }
                    const std::string scaled = tmp_expr(
                        "fmul float " + x + ", " + flit(scale));
                    std::string rounded;
                    if (snorm) {
                        const std::string neg = tmp_expr(
                            "fcmp olt float " + scaled + ", " +
                            flit(0.0f));
                        const std::string adj = tmp_expr(
                            "select i1 " + neg + ", float " + flit(-0.5f) +
                            ", float " + flit(0.5f));
                        const std::string adjv =
                            tmp_expr("fadd float " + scaled + ", " + adj);
                        rounded =
                            tmp_expr("fptosi float " + adjv + " to i32");
                    } else {
                        const std::string adjv =
                            tmp_expr("fadd float " + scaled + ", " +
                                     flit(0.5f));
                        rounded =
                            tmp_expr("fptoui float " + adjv + " to i32");
                    }
                    part = tmp_expr("and i32 " + rounded + ", " +
                                    std::to_string(mask));
                }
                if (c > 0)
                    part = tmp_expr("shl i32 " + part + ", " +
                                    std::to_string(width * c));
                acc = c == 0 ? part
                             : tmp_expr("or i32 " + acc + ", " + part);
            }
            Emitted out;
            out.ty = "i32";
            out.uniform = a.uniform;
            out.text = acc;
            values_[result_id] = out;
            return true;
        }
        const bool unpacking = op == GlslUnpackSnorm2x16 ||
                               op == GlslUnpackUnorm2x16 ||
                               op == GlslUnpackHalf2x16 ||
                               op == GlslUnpackSnorm4x8 ||
                               op == GlslUnpackUnorm4x8;
        if (!unpacking)
            return fail(error, "GLSL.std.450 pack/unpack opcode " +
                                   std::to_string(op) + " is not supported");
        if (a.ty != "i32" || a.is_vector())
            return fail(error, "GLSL.std.450 unpack operand must be a scalar "
                               "32-bit integer");
        if (rt->kind != Type::Vector)
            return fail(error, "GLSL.std.450 unpack result must be a vector");
        const Type* et = type_of(rt->elem);
        if (!et || et->kind != Type::Float || et->width != 32)
            return fail(error, "GLSL.std.450 unpack result must be a 32-bit "
                               "float vector");
        const bool half = op == GlslUnpackHalf2x16;
        const bool lanes16 = op == GlslUnpackSnorm2x16 ||
                             op == GlslUnpackUnorm2x16 || half;
        const bool snorm = op == GlslUnpackSnorm2x16 ||
                           op == GlslUnpackSnorm4x8;
        const uint32_t count = lanes16 ? 2u : 4u;
        if (rt->count != count)
            return fail(error, "GLSL.std.450 unpack result width does not "
                               "match the instruction");
        const uint32_t width = lanes16 ? 16u : 8u;
        const uint32_t mask = (1u << width) - 1u;
        const float scale = snorm ? (lanes16 ? 32767.0f : 127.0f)
                                  : (lanes16 ? 65535.0f : 255.0f);
        Emitted out;
        out.ty = "float";
        out.uniform = a.uniform;
        for (uint32_t c = 0; c < count; ++c) {
            std::string raw = a.text;
            if (width * c > 0)
                raw = tmp_expr("lshr i32 " + a.text + ", " +
                               std::to_string(width * c));
            if (width < 32)
                raw = tmp_expr("and i32 " + raw + ", " +
                               std::to_string(mask));
            std::string f;
            if (half) {
                const std::string h =
                    tmp_expr("trunc i32 " + raw + " to i16");
                f = f16_to_f32_value(h);
            } else if (snorm) {
                const std::string sh = std::to_string(32 - width);
                const std::string sx = tmp_expr(
                    "ashr i32 " + tmp_expr("shl i32 " + raw + ", " + sh) +
                    ", " + sh);
                const std::string ff =
                    tmp_expr("sitofp i32 " + sx + " to float");
                // Scale by the pre-rounded reciprocal rather than emitting
                // FDIV, which the bounded AISA FPU does not implement.
                std::string v = tmp_expr("fmul float " + ff + ", " +
                                         flit(1.0f / scale));
                v = tmp_expr("call float @aurora.fmax(float " + v +
                             ", float " + flit(-1.0f) + ")");
                f = tmp_expr("call float @aurora.fmin(float " + v +
                             ", float " + flit(1.0f) + ")");
            } else {
                const std::string ff =
                    tmp_expr("uitofp i32 " + raw + " to float");
                f = tmp_expr("fmul float " + ff + ", " +
                             flit(1.0f / scale));
            }
            Emitted ce;
            ce.ty = "float";
            ce.uniform = a.uniform;
            ce.text = f;
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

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
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const bool half_result =
            t->kind == Type::Float && t->width == 16;
        auto float_unary = [&](const char* fn) -> bool {
            if (!need(1)) return false;
            if (a[0].ty != "float") {
                if (a[0].ty == "i16" && half_result) {
                    const std::string f = f16_to_f32_value(a[0].text);
                    const std::string r = tmp_expr(
                        std::string("call float @aurora.") + fn +
                        "(float " + f + ")");
                    out->ty = "i16";
                    out->uniform = a[0].uniform;
                    out->text = f32_to_f16_value(r);
                    return true;
                }
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs a 32-bit float operand");
            }
            out->ty = "float";
            out->uniform = a[0].uniform;
            out->text = tmp_expr(std::string("call float @aurora.") + fn +
                                 "(float " + a[0].text + ")");
            return true;
        };
        auto float_binary = [&](const char* fn) -> bool {
            if (!need(2)) return false;
            const bool x16 = a[0].ty == "i16" && a[1].ty == "i16" &&
                             half_result;
            if (a[0].ty != "float" && !x16)
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs 32-bit float operands");
            if (a[1].ty != "float" && !x16)
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs 32-bit float operands");
            const std::string x =
                x16 ? f16_to_f32_value(a[0].text) : a[0].text;
            const std::string y =
                x16 ? f16_to_f32_value(a[1].text) : a[1].text;
            const std::string r = tmp_expr(
                std::string("call float @aurora.") + fn + "(float " + x +
                ", float " + y + ")");
            out->ty = x16 ? "i16" : "float";
            out->uniform = a[0].uniform && a[1].uniform;
            out->text = x16 ? f32_to_f16_value(r) : r;
            return true;
        };
        auto int_binary = [&](const char* fn) -> bool {
            if (!need(2)) return false;
            if (a[0].ty == "i64" || a[1].ty == "i64") {
                if (a[0].ty != "i64" || a[1].ty != "i64")
                    return fail(error, std::string("GLSL.std.450 ") + fn +
                                           " needs matching integer widths");
                const bool is_min =
                    std::strcmp(fn, "imin") == 0 ||
                    std::strcmp(fn, "umin") == 0;
                const bool is_signed =
                    std::strcmp(fn, "imin") == 0 ||
                    std::strcmp(fn, "imax") == 0;
                const std::string pred = is_min
                    ? (is_signed ? "slt" : "ult")
                    : (is_signed ? "sgt" : "ugt");
                const std::string c = tmp_expr(
                    "icmp " + pred + " i64 " + a[0].text + ", " +
                    a[1].text);
                out->ty = "i64";
                out->uniform = a[0].uniform && a[1].uniform;
                out->text = tmp_expr(
                    "select i1 " + c + ", i64 " + a[0].text + ", i64 " +
                    a[1].text);
                return true;
            }
            if (a[0].ty != "i32" || a[1].ty != "i32")
                return fail(error, std::string("GLSL.std.450 ") + fn +
                                       " needs 32/64-bit integer operands");
            out->ty = "i32";
            out->uniform = a[0].uniform && a[1].uniform;
            out->text = tmp_expr(std::string("call i32 @aurora.") + fn +
                                 "(i32 " + a[0].text + ", i32 " + a[1].text +
                                 ")");
            return true;
        };
        auto find_bit = [&](uint32_t which) -> bool {
            if (!need(1)) return false;
            const Emitted& v = a[0];
            if (v.ty != "i32" && v.ty != "i64")
                return fail(error, "GLSL.std.450 FindILsb/FindSMsb/FindUMsb "
                                   "needs a 32/64-bit integer operand");
            if (t->kind != Type::Int || (t->width != 32 && t->width != 64))
                return fail(error, "GLSL.std.450 Find* result must be a "
                                   "32/64-bit integer");
            const bool wide = v.ty == "i64";
            std::string lo = v.text;
            std::string hi;
            if (wide) {
                const std::string hi_sh =
                    tmp_expr("lshr i64 " + v.text + ", 32");
                lo = tmp_expr("trunc i64 " + v.text + " to i32");
                hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
            }
            std::string idx;
            if (which == GlslFindILsb) {
                if (!wide) {
                    const std::string nz =
                        tmp_expr("icmp ne i32 " + v.text + ", 0");
                    const std::string ctz =
                        tmp_expr("call i32 @aurora.ctz(i32 " + v.text +
                                 ")");
                    idx = tmp_expr("select i1 " + nz + ", i32 " + ctz +
                                   ", i32 -1");
                } else {
                    const std::string lo_nz =
                        tmp_expr("icmp ne i32 " + lo + ", 0");
                    const std::string hi_nz =
                        tmp_expr("icmp ne i32 " + hi + ", 0");
                    const std::string lo_ctz =
                        tmp_expr("call i32 @aurora.ctz(i32 " + lo + ")");
                    const std::string hi_ctz =
                        tmp_expr("call i32 @aurora.ctz(i32 " + hi + ")");
                    const std::string hi_pos =
                        tmp_expr("add i32 " + hi_ctz + ", 32");
                    const std::string pick_hi = tmp_expr(
                        "select i1 " + hi_nz + ", i32 " + hi_pos +
                        ", i32 -1");
                    idx = tmp_expr("select i1 " + lo_nz + ", i32 " +
                                   lo_ctz + ", i32 " + pick_hi);
                }
            } else {
                std::string src = v.text;
                if (which == GlslFindSMsb) {
                    const std::string neg =
                        tmp_expr("icmp slt " + v.ty + " " + v.text + ", 0");
                    const std::string inv = tmp_expr(
                        "xor " + v.ty + " " + v.text + ", -1");
                    src = tmp_expr("select i1 " + neg + ", " + v.ty + " " +
                                   inv + ", " + v.ty + " " + v.text);
                    if (wide) {
                        const std::string hi_sh =
                            tmp_expr("lshr i64 " + src + ", 32");
                        lo = tmp_expr("trunc i64 " + src + " to i32");
                        hi = tmp_expr("trunc i64 " + hi_sh + " to i32");
                    }
                }
                if (!wide) {
                    const std::string nz =
                        tmp_expr("icmp ne i32 " + src + ", 0");
                    const std::string clz =
                        tmp_expr("call i32 @aurora.clz(i32 " + src + ")");
                    const std::string msb =
                        tmp_expr("sub i32 31, " + clz);
                    idx = tmp_expr("select i1 " + nz + ", i32 " + msb +
                                   ", i32 -1");
                } else {
                    const std::string lo_nz =
                        tmp_expr("icmp ne i32 " + lo + ", 0");
                    const std::string hi_nz =
                        tmp_expr("icmp ne i32 " + hi + ", 0");
                    const std::string clz_lo =
                        tmp_expr("call i32 @aurora.clz(i32 " + lo + ")");
                    const std::string clz_hi =
                        tmp_expr("call i32 @aurora.clz(i32 " + hi + ")");
                    const std::string msb_lo =
                        tmp_expr("sub i32 31, " + clz_lo);
                    const std::string msb_hi =
                        tmp_expr("sub i32 63, " + clz_hi);
                    const std::string pick_lo = tmp_expr(
                        "select i1 " + lo_nz + ", i32 " + msb_lo +
                        ", i32 -1");
                    idx = tmp_expr("select i1 " + hi_nz + ", i32 " +
                                   msb_hi + ", i32 " + pick_lo);
                }
            }
            out->ty = t->width == 64 ? "i64" : "i32";
            out->uniform = v.uniform;
            if (t->width == 64)
                out->text = tmp_expr("sext i32 " + idx + " to i64");
            else
                out->text = idx;
            return true;
        };
        switch (op) {
            case GlslFAbs:
                return float_unary("fabs");
            case GlslRound: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Round needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string neg = tmp_expr(
                    "fcmp olt float " + x + ", " + flit(0.0f));
                const std::string adj = tmp_expr(
                    "select i1 " + neg + ", float " + flit(-0.5f) +
                    ", float " + flit(0.5f));
                const std::string shifted =
                    tmp_expr("fadd float " + x + ", " + adj);
                const std::string fl = tmp_expr(
                    "call float @aurora.ffloor(float " + shifted + ")");
                const std::string ce = tmp_expr(
                    "call float @aurora.fceil(float " + shifted + ")");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("select i1 " + neg + ", float " + ce +
                                     ", float " + fl);
                return true;
            }
            case GlslRoundEven: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 RoundEven needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                const std::string fl = tmp_expr(
                    "call float @aurora.ffloor(float " + x + ")");
                const std::string frac = tmp_expr("fsub float " + x + ", " +
                                                  fl);
                const std::string gt = tmp_expr(
                    "fcmp ogt float " + frac + ", " + flit(0.5f));
                const std::string eq = tmp_expr(
                    "fcmp oeq float " + frac + ", " + flit(0.5f));
                const std::string ni =
                    tmp_expr("fptosi float " + fl + " to i32");
                const std::string odd = tmp_expr(
                    "icmp ne i32 " + tmp_expr("and i32 " + ni + ", 1") +
                    ", 0");
                const std::string tie =
                    tmp_expr("and i1 " + eq + ", " + odd);
                const std::string bump =
                    tmp_expr("or i1 " + gt + ", " + tie);
                const std::string inc =
                    tmp_expr("fadd float " + fl + ", " + flit(1.0f));
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("select i1 " + bump + ", float " + inc +
                                     ", float " + fl);
                return true;
            }
            case GlslRadians:
            case GlslDegrees: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Radians/Degrees needs a "
                                       "32-bit float operand");
                const float pi = 3.14159265358979323846f;
                const float k = op == GlslRadians ? pi / 180.0f
                                                  : 180.0f / pi;
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("fmul float " + a[0].text + ", " +
                                     flit(k));
                return true;
            }
            case GlslInverseSqrt: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 InverseSqrt needs a "
                                       "32-bit float operand");
                const std::string sq = tmp_expr(
                    "call float @aurora.fsqrt(float " + a[0].text + ")");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("fdiv float " + flit(1.0f) + ", " + sq);
                return true;
            }
            case GlslFSign: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 FSign needs a 32-bit "
                                       "float operand");
                const std::string gt = tmp_expr(
                    "fcmp ogt float " + a[0].text + ", " + flit(0.0f));
                const std::string lt = tmp_expr(
                    "fcmp olt float " + a[0].text + ", " + flit(0.0f));
                const std::string one =
                    tmp_expr("select i1 " + gt + ", float " + flit(1.0f) +
                             ", float " + flit(0.0f));
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text =
                    tmp_expr("select i1 " + lt + ", float " + flit(-1.0f) +
                             ", float " + one);
                return true;
            }
            case GlslFMix: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "float")
                        return fail(error, "GLSL.std.450 FMix needs 32-bit "
                                           "float operands");
                const std::string inv = tmp_expr(
                    "fsub float " + flit(1.0f) + ", " + a[2].text);
                const std::string p0 =
                    tmp_expr("fmul float " + a[0].text + ", " + inv);
                const std::string p1 =
                    tmp_expr("fmul float " + a[1].text + ", " + a[2].text);
                out->ty = "float";
                out->uniform = a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr("fadd float " + p0 + ", " + p1);
                return true;
            }
            case GlslStep: {
                if (!need(2)) return false;
                if (a[0].ty != "float" || a[1].ty != "float")
                    return fail(error, "GLSL.std.450 Step needs 32-bit float "
                                       "operands");
                const std::string ge = tmp_expr(
                    "fcmp oge float " + a[1].text + ", " + a[0].text);
                out->ty = "float";
                out->uniform = a[0].uniform && a[1].uniform;
                out->text = tmp_expr("select i1 " + ge + ", float " +
                                     flit(1.0f) + ", float " + flit(0.0f));
                return true;
            }
            case GlslSmoothStep: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "float")
                        return fail(error, "GLSL.std.450 SmoothStep needs "
                                           "32-bit float operands");
                const std::string span =
                    tmp_expr("fsub float " + a[1].text + ", " + a[0].text);
                const std::string dx =
                    tmp_expr("fsub float " + a[2].text + ", " + a[0].text);
                const std::string q = tmp_expr("fdiv float " + dx + ", " +
                                               span);
                const std::string lo = tmp_expr(
                    "call float @aurora.fmax(float " + q + ", float " +
                    flit(0.0f) + ")");
                const std::string t = tmp_expr(
                    "call float @aurora.fmin(float " + lo + ", float " +
                    flit(1.0f) + ")");
                const std::string t2 = tmp_expr("fmul float " + t + ", " + t);
                const std::string two_t =
                    tmp_expr("fmul float " + flit(2.0f) + ", " + t);
                const std::string c = tmp_expr(
                    "fsub float " + flit(3.0f) + ", " + two_t);
                out->ty = "float";
                out->uniform =
                    a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr("fmul float " + t2 + ", " + c);
                return true;
            }
            case GlslFma: {
                if (!need(3)) return false;
                for (const Emitted& e : a)
                    if (e.ty != "float")
                        return fail(error, "GLSL.std.450 Fma needs 32-bit "
                                           "float operands");
                out->ty = "float";
                out->uniform =
                    a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = tmp_expr(
                    "call float @aurora.ffma(float " + a[0].text +
                    ", float " + a[1].text + ", float " + a[2].text + ")");
                return true;
            }
            case GlslExp2: {
                if (!need(1)) return false;
                if (a[0].ty != "float")
                    return fail(error, "GLSL.std.450 Exp2 needs a 32-bit "
                                       "float operand");
                const std::string x = a[0].text;
                // Range reduction x = n + t, n = floor(x), t in [0,1).
                // 2^t uses a degree-5 minimax/Taylor polynomial around 1
                // (max relative error ~1e-5 on [0,1]); 2^n is built directly
                // from the IEEE-754 exponent field, so integer exponents are
                // exact.
                const std::string n = tmp_expr(
                    "call float @aurora.ffloor(float " + x + ")");
                const std::string t =
                    tmp_expr("fsub float " + x + ", " + n);
                std::string poly = flit(0.00133335581f);
                for (float c : {0.00961812911f, 0.05550410866f,
                                0.24022650696f, 0.69314718056f}) {
                    const std::string prod =
                        tmp_expr("fmul float " + t + ", " + poly);
                    poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
                }
                {
                    const std::string prod =
                        tmp_expr("fmul float " + t + ", " + poly);
                    poly = tmp_expr("fadd float " + flit(1.0f) + ", " +
                                    prod);
                }
                const std::string nc = tmp_expr(
                    "call float @aurora.fmin(float " +
                    tmp_expr("call float @aurora.fmax(float " + n +
                             ", float " + flit(-126.0f) + ")") +
                    ", float " + flit(127.0f) + ")");
                const std::string ni =
                    tmp_expr("fptosi float " + nc + " to i32");
                const std::string bits = tmp_expr(
                    "shl i32 " + tmp_expr("add i32 " + ni + ", 127") +
                    ", 23");
                const std::string pow2n =
                    tmp_expr("bitcast i32 " + bits + " to float");
                out->ty = "float";
                out->uniform = a[0].uniform;
                out->text = tmp_expr("fmul float " + poly + ", " + pow2n);
                return true;
            }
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
            case GlslSSign:
                if (!need(1)) return false;
                if (a[0].ty != "i32" && a[0].ty != "i64")
                    return fail(error, "GLSL.std.450 SSign needs a 32/64-bit "
                                       "integer operand");
                {
                    const std::string ty = a[0].ty;
                    const std::string neg = tmp_expr(
                        "icmp slt " + ty + " " + a[0].text + ", 0");
                    const std::string pos = tmp_expr(
                        "icmp sgt " + ty + " " + a[0].text + ", 0");
                    const std::string nz = tmp_expr(
                        "select i1 " + neg + ", " + ty + " -1, " + ty +
                        " 0");
                    out->ty = ty;
                    out->uniform = a[0].uniform;
                    out->text = tmp_expr(
                        "select i1 " + pos + ", " + ty + " 1, " + ty + " " +
                        nz);
                    return true;
                }
            case GlslSAbs:
                if (!need(1)) return false;
                if (a[0].ty == "i64") {
                    const std::string neg =
                        tmp_expr("sub i64 0, " + a[0].text);
                    const std::string lt =
                        tmp_expr("icmp slt i64 " + a[0].text + ", 0");
                    out->ty = "i64";
                    out->uniform = a[0].uniform;
                    out->text = tmp_expr(
                        "select i1 " + lt + ", i64 " + neg + ", i64 " +
                        a[0].text);
                    return true;
                }
                if (a[0].ty != "i32")
                    return fail(error, "GLSL.std.450 SAbs needs a 32/64-bit "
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
                const bool half_clamp = half_result && a[0].ty == "i16" &&
                                        a[1].ty == "i16" && a[2].ty == "i16";
                for (const Emitted& e : a)
                    if (e.ty != "float" && !half_clamp)
                        return fail(error, "GLSL.std.450 FClamp needs "
                                           "32-bit float operands");
                auto to_f32 = [&](const Emitted& e) {
                    return half_clamp ? f16_to_f32_value(e.text) : e.text;
                };
                const std::string lo = tmp_expr(
                    "call float @aurora.fmax(float " + to_f32(a[0]) +
                    ", float " + to_f32(a[1]) + ")");
                const std::string r = tmp_expr(
                    "call float @aurora.fmin(float " + lo + ", float " +
                    to_f32(a[2]) + ")");
                out->ty = half_clamp ? "i16" : "float";
                out->uniform = a[0].uniform && a[1].uniform && a[2].uniform;
                out->text = half_clamp ? f32_to_f16_value(r) : r;
                return true;
            }
            case GlslSClamp:
            case GlslUClamp: {
                if (!need(3)) return false;
                if (a[0].ty == "i64" || a[1].ty == "i64" || a[2].ty == "i64") {
                    for (const Emitted& e : a)
                        if (e.ty != "i64")
                            return fail(error, "GLSL.std.450 i64 clamp needs "
                                               "matching 64-bit integer "
                                               "operands");
                    const bool sign = op == GlslSClamp;
                    const std::string hi_pred = tmp_expr(
                        std::string("icmp ") + (sign ? "sgt" : "ugt") +
                        " i64 " + a[0].text + ", " + a[1].text);
                    const std::string lo = tmp_expr(
                        "select i1 " + hi_pred + ", i64 " + a[0].text +
                        ", i64 " + a[1].text);
                    const std::string lo_pred = tmp_expr(
                        std::string("icmp ") + (sign ? "slt" : "ult") +
                        " i64 " + lo + ", " + a[2].text);
                    out->ty = "i64";
                    out->uniform =
                        a[0].uniform && a[1].uniform && a[2].uniform;
                    out->text = tmp_expr(
                        "select i1 " + lo_pred + ", i64 " + lo + ", i64 " +
                        a[2].text);
                    return true;
                }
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
            case GlslFindILsb:
            case GlslFindSMsb:
            case GlslFindUMsb:
                return find_bit(op);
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
        if (op == GlslLength || op == GlslDistance || op == GlslCross ||
            op == GlslNormalize || op == GlslFaceForward ||
            op == GlslReflect || op == GlslRefract ||
            op == GlslDeterminant || op == GlslMatrixInverse)
            return glsl_vector_op(op, result_type, args, result_id, error);
        if (op == GlslPackSnorm4x8 || op == GlslPackUnorm4x8 ||
            op == GlslPackSnorm2x16 || op == GlslPackUnorm2x16 ||
            op == GlslPackHalf2x16 || op == GlslUnpackSnorm2x16 ||
            op == GlslUnpackUnorm2x16 || op == GlslUnpackHalf2x16 ||
            op == GlslUnpackSnorm4x8 || op == GlslUnpackUnorm4x8)
            return glsl_pack_unpack(op, result_type, args, result_id, error);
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

    // ----- G6.2d fragment derivatives --------------------------------------
    // OpDPdx/OpDPdy/OpFwidth (and the Fine/Coarse forms) read the ddx/ddy
    // staging words the rasterizer writes for each interpolated varying. The
    // operand must be a direct fragment-input value (a load, possibly of a
    // vector component); anything else fails loudly instead of silently
    // producing a fabricated gradient. Flat inputs are rejected because this
    // increment has no interpolated gradient for them.
    bool derivative_load(uint32_t loc, uint32_t comp, bool ddy, Emitted* out,
                         std::string* error) {
        if (!graphics_ || exec_model_ != ExecutionModelFragment)
            return fail(error,
                        "dFdx/dFdy/fwidth are only valid in a fragment "
                        "shader");
        if (flat_input_locations_.count(loc))
            return fail(error,
                        "dFdx/dFdy/fwidth of flat-qualified fragment input "
                        "location " +
                            std::to_string(loc) +
                            " is not supported (flat inputs have no "
                            "interpolated gradient)");
        // G6.5i: centroid-qualified inputs carry a derivative of their
        // unqualified interpolation plane, so they are accepted here.
        derivative_locations_.insert(loc);
        if (comp > 3)
            return fail(error, "derivative component is outside the vec4");
        const uint32_t off =
            deriv_base_ + 32u * loc + (ddy ? 16u : 0u) + 4u * comp;
        const std::string sp = tmp_expr(
            "call ptr @aurora.stage_in(i32 " + std::to_string(off) + ")");
        Emitted e;
        e.ty = "float";
        e.uniform = false;
        e.text = tmp_expr("load float, ptr " + sp + ", align 4");
        *out = e;
        return true;
    }

    bool derivative_insn(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed derivative");
        if (!graphics_ || exec_model_ != ExecutionModelFragment)
            return fail(error,
                        "dFdx/dFdy/fwidth are only valid in a fragment "
                        "shader");
        const Type* rt = type_of(ins.args[0]);
        if (!rt) return fail(error, "derivative has an unknown result type");
        Emitted a;
        if (!operand(ins.args[2], &a, error)) return false;
        const bool fwidth = ins.op == OpFwidth || ins.op == OpFwidthFine ||
                            ins.op == OpFwidthCoarse;
        const bool ddy = ins.op == OpDPdy || ins.op == OpDPdyFine ||
                         ins.op == OpDPdyCoarse;
        auto scalar = [&](const Emitted& c, Emitted* out) -> bool {
            if (c.ty == "i16")
                return fail(error,
                            "dFdx/dFdy/fwidth of 16-bit fragment inputs is "
                            "not supported by the bounded "
                            "StorageInputOutput16 subset");
            if (c.ty != "float")
                return fail(error,
                            "dFdx/dFdy/fwidth operands must be 32-bit floats");
            if (c.deriv_uses_flat)
                return fail(error,
                            "dFdx/dFdy/fwidth of a flat-qualified fragment "
                            "input is not supported (flat inputs have no "
                            "interpolated gradient)");
            std::string gx, gy;
            if (!fwidth) {
                const bool ok = value_derivative(c, ddy, &gx, error);
                if (!ok) {
                    if (error->empty())
                        return fail(error,
                                    "dFdx/dFdy/fwidth of an expression that is "
                                    "not a direct fragment input (or a linear "
                                    "expression of one) is not supported by "
                                    "the Aurora front-end");
                    return false;
                }
                out->ty = "float";
                out->uniform = false;
                out->text = gx;
                return true;
            }
            if (!value_derivative(c, false, &gx, error) ||
                !value_derivative(c, true, &gy, error)) {
                if (error->empty())
                    return fail(error,
                                "fwidth of an expression with no known "
                                "fragment-input gradient is not supported by "
                                "the Aurora front-end");
                return false;
            }
            out->ty = "float";
            out->uniform = false;
            const std::string absx =
                tmp_expr("call float @aurora.fabs(float " + gx + ")");
            const std::string absy =
                tmp_expr("call float @aurora.fabs(float " + gy + ")");
            out->text = tmp_expr("fadd float " + absx + ", " + absy);
            return true;
        };
        if (rt->kind == Type::Vector) {
            if (!a.is_vector() || a.count() != rt->count)
                return fail(error, "derivative vector width mismatch");
            Emitted out;
            out.ty = llvm_scalar(*type_of(rt->elem));
            for (uint32_t c = 0; c < rt->count; ++c) {
                Emitted ce;
                if (!scalar(a.comp(c), &ce)) return false;
                out.comps.push_back(ce);
            }
            values_[ins.args[1]] = out;
            return true;
        }
        Emitted out;
        if (!scalar(a, &out)) return false;
        values_[ins.args[1]] = out;
        return true;
    }

    // ----- pointer comparisons / differences ------------------------------
    bool pointer_compare(const Insn& ins, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed pointer comparison/difference");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        if (!rt) return fail(error, "pointer operation has unknown result type");
        std::string a, b;
        Ptr pa, pb;
        if (!pointer_operand_i64(ins.args[2], &a, &pa, error) ||
            !pointer_operand_i64(ins.args[3], &b, &pb, error))
            return false;
        if (ins.op == 401 || ins.op == 402) {
            if (rt->kind != Type::Bool)
                return fail(error,
                            "OpPtrEqual/OpPtrNotEqual result must be bool");
            const char* pred = ins.op == 401 ? "eq" : "ne";
            Emitted e;
            e.ty = "i1";
            e.uniform = false;
            e.text = tmp_expr("icmp " + std::string(pred) + " i64 " + a +
                              ", " + b);
            values_[result_id] = e;
            return true;
        }
        // OpPtrDiff: element-granularity signed difference, independent of
        // the signedness of the result type (SPIR-V 1.4 OpPtrDiff: the result
        // is the low N bits of the signed element count).
        if (rt->kind != Type::Int || (rt->width != 32 && rt->width != 64))
            return fail(error,
                        "OpPtrDiff result must be a 32/64-bit integer");
        const uint32_t size = size_bytes(pa.cur_type);
        if (size == 0)
            return fail(error,
                        "OpPtrDiff pointee type has unknown size");
        std::string val = tmp_expr("sub i64 " + a + ", " + b);
        if (size > 1)
            val = tmp_expr("sdiv i64 " + val + ", " +
                           std::to_string(size));
        Emitted e;
        e.ty = rt->width == 64 ? "i64" : "i32";
        if (rt->width == 32)
            val = tmp_expr("trunc i64 " + val + " to i32");
        e.text = val;
        e.uniform = false;
        values_[result_id] = e;
        return true;
    }

    // ----- instruction dispatch -------------------------------------------
    // Demoted helper invocations must not have memory side effects (stores,
    // atomics and image writes).  Wrap only the externally visible effects;
    // private/function locals and stage output staging remain available so
    // control flow and the ROP discard-status word keep working.
    bool guarded_store(const Insn& ins, std::string* error) {
        bool side_effect = false;
        if (may_demote_ && !ins.args.empty()) {
            auto pit = ptrs_.find(ins.args[0]);
            if (pit != ptrs_.end()) {
                const Ptr::Space sp = pit->second.space;
                side_effect = sp == Ptr::Space::Storage ||
                              sp == Ptr::Space::Physical ||
                              sp == Ptr::Space::Shared;
            }
        }
        if (!side_effect) return store(ins, error);
        std::string skip, dblk, merge;
        helper_guard_begin(&skip, &dblk, &merge);
        (void)dblk;
        if (!store(ins, error)) return false;
        helper_guard_end(skip, merge);
        return true;
    }
    bool guarded_image_write(const Insn& ins, std::string* error) {
        if (!may_demote_) return image_write_storage(ins, error);
        std::string skip, dblk, merge;
        helper_guard_begin(&skip, &dblk, &merge);
        (void)dblk;
        if (!image_write_storage(ins, error)) return false;
        helper_guard_end(skip, merge);
        return true;
    }
    bool guarded_atomic(const Insn& ins, bool via_extra, std::string* error) {
        if (!may_demote_ || ins.op == OpAtomicLoad) {
            return via_extra ? atomic_extra(ins, error)
                             : atomic(ins, error);
        }
        const bool has_result =
            ins.op != OpAtomicStore && ins.op != OpAtomicFlagClear;
        std::string skip, dblk, merge;
        helper_guard_begin(&skip, &dblk, &merge);
        if (!(via_extra ? atomic_extra(ins, error) : atomic(ins, error)))
            return false;
        if (!has_result) {
            helper_guard_end(skip, merge);
            return true;
        }
        if (ins.args.size() < 2)
            return fail(error, "guarded atomic has no result id");
        auto vit = values_.find(ins.args[1]);
        if (vit == values_.end())
            return fail(error, "guarded atomic did not produce its result");
        const std::string ty = vit->second.ty;
        const std::string old = vit->second.text;
        emit_line("br label %" + merge);
        os_ << skip << ":\n";
        emit_line("br label %" + merge);
        os_ << merge << ":\n";
        const std::string phi = tmp_expr(
            "phi " + ty + " [ " + old + ", %" + dblk + " ], [ 0, %" + skip +
            " ]");
        vit->second.text = phi;
        vit->second.uniform = false;
        vit->second.integer_constant = false;
        return true;
    }

    bool lower_insn(const Insn& ins, std::string* error) {
        current_op_ = ins.op;
        if (produces_result(ins.op) && ins.args.size() >= 2)
            value_type_ids_[ins.args[1]] = ins.args[0];
        switch (ins.op) {
            case OpDPdx:
            case OpDPdy:
            case OpFwidth:
            case OpDPdxFine:
            case OpDPdyFine:
            case OpFwidthFine:
            case OpDPdxCoarse:
            case OpDPdyCoarse:
            case OpFwidthCoarse:
                return derivative_insn(ins, error);
            case OpVariable:
                return true;  // prologue
            case OpConvertUToPtr:
                return convert_u_to_ptr(ins, error);
            case OpConvertPtrToU:
                return convert_ptr_to_u(ins, error);
            case OpBitcast: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpBitcast");
                const Type* rt = type_of(ins.args[0]);
                if (rt && rt->kind == Type::Pointer)
                    return convert_u_to_ptr(ins, error);
                if (ptrs_.count(ins.args[2]))
                    return convert_ptr_to_u(ins, error);
                return convert(ins, error);
            }
            case OpLoad: return load(ins, error);
            case OpStore: return guarded_store(ins, error);
            case OpAccessChain:
            case OpInBoundsAccessChain: return access_chain(ins, error, false);
            case OpArrayLength: return array_length(ins, error);
            case OpPtrAccessChain:
            case OpInBoundsPtrAccessChain:
                return access_chain(ins, error, true);
            case OpPtrEqual:
            case OpPtrNotEqual:
            case OpPtrDiff:
                return pointer_compare(ins, error);
            case OpCopyLogical: {
                if (ins.args.size() != 3)
                    return fail(error, "malformed OpCopyLogical");
                if (env_.version() < kSpirvVersion14)
                    return fail(error,
                                "OpCopyLogical requires SPIR-V 1.4 or later");
                const Type* crt = type_of(ins.args[0]);
                if (!crt)
                    return fail(error,
                                "OpCopyLogical result type is unknown (id " +
                                    std::to_string(ins.args[0]) + ")");
                if (crt->kind == Type::Pointer)
                    return fail(error,
                                "OpCopyLogical does not support pointer "
                                "results");
                auto ocit = constants_.find(ins.args[2]);
                if (ocit != constants_.end()) {
                    const Type* ot = type_of(ocit->second.type);
                    if (!types_logically_match(crt, ot))
                        return fail(error,
                                    "OpCopyLogical result type does not "
                                    "logically match its operand type");
                }
                Emitted v;
                if (!operand(ins.args[2], &v, error)) return false;
                if (!emitted_matches_type(v, crt))
                    return fail(error,
                                "OpCopyLogical result type does not logically "
                                "match its operand type");
                values_[ins.args[1]] = v;
                return true;
            }
            case OpCopyObject: {
                if (ins.args.size() < 3) return fail(error, "malformed copy");
                const Type* crt = type_of(ins.args[0]);
                if (crt && crt->kind == Type::Pointer) {
                    if (!validate_pointer_value_type(
                            ins.args[0], "OpCopyObject pointer", error))
                        return false;
                    const uint32_t src = ins.args[2];
                    Ptr np;
                    if (pointer_constant_null(src)) {
                        if (crt->width == StorageStorageBuffer) {
                            if (!pointer_from_components(
                                    ins.args[0], "0",
                                    opts_.robust_buffer_access ? "0" : "",
                                    opts_.robust_buffer_access ? "0" : "",
                                    "", &np, error))
                                return false;
                        } else if (crt->width == StorageWorkgroup) {
                            if (!pointer_from_components(ins.args[0], "", "",
                                                         "", "0", &np, error))
                                return false;
                        } else {
                            if (!pointer_from_components(ins.args[0], "0", "",
                                                         "", "", &np, error))
                                return false;
                        }
                    } else {
                        auto spit = ptrs_.find(src);
                        if (spit == ptrs_.end())
                            return fail(error,
                                        "pointer OpCopyObject operand has no "
                                        "pointer definition");
                        np = spit->second;
                        if (!np.pointer_value_ready) {
                            Ptr sp = np;
                            if (!materialize_pointer_value(src, &sp, error))
                                return false;
                            ptrs_[src] = sp;
                            np = sp;
                        }
                        if (crt->width == StorageStorageBuffer ||
                            crt->width == StorageWorkgroup)
                            np.variable_pointer = true;
                        np.cur_type = crt->elem;
                    }
                    auto oit = ptr_origin_.find(ins.args[1]);
                    np.origin_var = oit == ptr_origin_.end() ? 0u : oit->second;
                    ptrs_[ins.args[1]] = np;
                    auto vit = values_.find(src);
                    if (vit != values_.end())
                        values_[ins.args[1]] = vit->second;
                    return true;
                }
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
            case OpFMod:
            case OpShiftLeftLogical:
            case OpShiftRightLogical:
            case OpShiftRightArithmetic:
            case OpBitwiseAnd:
            case OpBitwiseOr:
            case OpBitwiseXor:
                return binary(ins, error);
            case OpAll:
            case OpAny: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpAll/OpAny");
                Emitted v;
                if (!operand(ins.args[2], &v, error)) return false;
                if (!v.is_vector())
                    return fail(error, "OpAll/OpAny requires a bool vector");
                const char* lop = ins.op == OpAll ? "and" : "or";
                std::string acc = v.comp(0).text;
                for (uint32_t c = 1; c < v.count(); ++c)
                    acc = tmp_expr(std::string(lop) + " i1 " + acc + ", " +
                                   v.comp(c).text);
                Emitted e;
                e.ty = "i1";
                e.uniform = v.uniform;
                e.text = acc;
                values_[ins.args[1]] = e;
                return true;
            }
            case OpLogicalAnd:
            case OpLogicalOr:
            case OpLogicalEqual:
            case OpLogicalNotEqual: {
                if (ins.args.size() < 4)
                    return fail(error, "malformed logical binary op");
                Emitted a, b;
                if (!operand(ins.args[2], &a, error) ||
                    !operand(ins.args[3], &b, error))
                    return false;
                auto emit_bool_bin = [&](const Emitted& ca, const Emitted& cb,
                                         Emitted* out) -> bool {
                    std::string expr;
                    if (ins.op == OpLogicalAnd)
                        expr = "and i1 " + ca.text + ", " + cb.text;
                    else if (ins.op == OpLogicalOr)
                        expr = "or i1 " + ca.text + ", " + cb.text;
                    else
                        expr = std::string("icmp ") +
                               (ins.op == OpLogicalEqual ? "eq" : "ne") +
                               " i1 " + ca.text + ", " + cb.text;
                    out->ty = "i1";
                    out->uniform = ca.uniform && cb.uniform;
                    out->text = tmp_expr(expr);
                    return true;
                };
                Emitted out;
                if (a.is_vector() || b.is_vector()) {
                    if (!a.is_vector() || !b.is_vector() ||
                        a.count() != b.count())
                        return fail(error,
                                    "logical vector operands need equal size");
                    out.ty = "i1";
                    out.uniform = a.uniform && b.uniform;
                    for (uint32_t c = 0; c < a.count(); ++c) {
                        Emitted ce;
                        if (!emit_bool_bin(a.comp(c), b.comp(c), &ce))
                            return false;
                        out.comps.push_back(ce);
                        out.uniform = out.uniform && ce.uniform;
                    }
                } else if (!emit_bool_bin(a, b, &out)) {
                    return false;
                }
                values_[ins.args[1]] = out;
                return true;
            }
            case OpBitFieldInsert:
            case OpBitFieldSExtract:
            case OpBitFieldUExtract:
                return bitfield_insn(ins, error);
            case OpBitReverse:
            case OpBitCount:
                return bit_ops(ins, error);
            case OpIAddCarry:
            case OpISubBorrow:
            case OpUMulExtended:
            case OpSMulExtended:
                return extended_arith(ins, error);
            case OpNot: {
                Emitted a;
                if (!operand(ins.args[2], &a, error)) return false;
                const Type* rt = type_of(ins.args[0]);
                Emitted e;
                e.uniform = a.uniform;
                if (a.ty == "i64") {
                    e.ty = "i64";
                    e.text = tmp_expr("xor i64 " + a.text + ", -1");
                } else {
                    e.ty = "i32";
                    std::string raw =
                        tmp_expr("xor i32 " + a.text + ", 4294967295");
                    if (rt && rt->kind == Type::Int && rt->width < 32) {
                        const std::string tr = tmp_expr(
                            "trunc i32 " + raw + " to i" +
                            std::to_string(rt->width));
                        raw = tmp_expr(
                            (rt->is_signed ? "sext i" : "zext i") +
                            std::to_string(rt->width) + " " + tr +
                            " to i32");
                    }
                    e.text = raw;
                }
                values_[ins.args[1]] = e;
                return true;
            }
            case OpLogicalNot: {
                if (ins.args.size() < 3)
                    return fail(error, "malformed OpLogicalNot");
                Emitted a;
                if (!operand(ins.args[2], &a, error)) return false;
                if (a.is_vector()) {
                    Emitted out;
                    out.ty = "i1";
                    out.uniform = a.uniform;
                    for (uint32_t c = 0; c < a.count(); ++c) {
                        Emitted ce;
                        ce.ty = "i1";
                        ce.uniform = a.comp(c).uniform;
                        ce.text = tmp_expr("xor i1 " + a.comp(c).text +
                                           ", true");
                        out.comps.push_back(ce);
                    }
                    values_[ins.args[1]] = out;
                    return true;
                }
                Emitted e;
                e.ty = "i1";
                e.uniform = a.uniform;
                e.text = tmp_expr("xor i1 " + a.text + ", true");
                values_[ins.args[1]] = e;
                return true;
            }
            case OpIsNan:
            case OpIsInf:
            case OpIsFinite:
            case OpIsNormal:
            case OpSignBitSet:
                return float_class_insn(ins, error);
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
            case OpFUnordEqual:
            case OpFOrdNotEqual:
            case OpFUnordNotEqual:
            case OpFOrdLessThan:
            case OpFUnordLessThan:
            case OpFOrdGreaterThan:
            case OpFUnordGreaterThan:
            case OpFOrdLessThanEqual:
            case OpFUnordLessThanEqual:
            case OpFOrdGreaterThanEqual:
            case OpFUnordGreaterThanEqual:
                return comparison(ins, error);
            case OpSelect:
                return select(ins, error);
            case OpConvertFToU:
            case OpConvertFToS:
            case OpConvertSToF:
            case OpConvertUToF:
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
                return vector_shuffle(ins, error);
            case OpVectorExtractDynamic:
            case OpVectorInsertDynamic:
                return vector_dynamic_index(ins, error);
            case OpTranspose:
            case OpOuterProduct:
            case OpMatrixTimesScalar:
            case OpMatrixTimesVector:
            case OpVectorTimesMatrix:
            case OpMatrixTimesMatrix:
                return matrix_math(ins, error);
            case OpDot:
                return dot_product(ins, error);
            case OpFunctionCall:
                return function_call(ins, error);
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
            case OpImageSampleDrefImplicitLod:
                return image_sample_dref(ins, false, error);
            case OpImageSampleDrefExplicitLod:
                return image_sample_dref(ins, true, error);
            case OpImageFetch:
                return image_fetch(ins, error);
            case OpImage:
                return image_extract(ins, error);
            case OpImageRead:
                return image_read_storage(ins, error);
            case OpImageWrite:
                return guarded_image_write(ins, error);
            case OpImageQuerySize:
                return image_query_size_storage(ins, error);
            case OpImageTexelPointer:
                return image_texel_pointer(ins, error);
            case OpImageQuerySizeLod:
                return image_query_sampled(ins, false, error);
            case OpImageQueryLevels:
                return image_query_sampled(ins, true, error);
            case OpImageQuerySamples:
                return fail(error,
                            "OpImageQuerySamples is not supported (all "
                            "bounded sampled images are single-sampled)");
            case OpVectorTimesScalar:
                return vector_times_scalar(ins, error);
            case OpExtInst:
                return glsl_ext_inst(ins, error);
            case OpSampledImage:
                return fail(error,
                            "separate image/sampler objects are not supported; "
                            "declare a combined `sampler2D`");
            case OpGroupNonUniformElect:
            case OpGroupNonUniformAll:
            case OpGroupNonUniformAny:
            case OpGroupNonUniformAllEqual:
            case OpGroupNonUniformBroadcast:
            case OpGroupNonUniformBroadcastFirst:
            case OpGroupNonUniformBallot:
            case OpGroupNonUniformInverseBallot:
            case OpGroupNonUniformBallotBitExtract:
            case OpGroupNonUniformBallotBitCount:
            case OpGroupNonUniformBallotFindLSB:
            case OpGroupNonUniformBallotFindMSB:
            case OpGroupNonUniformShuffle:
            case OpGroupNonUniformShuffleXor:
            case OpGroupNonUniformShuffleUp:
            case OpGroupNonUniformShuffleDown:
            case OpGroupNonUniformIAdd:
            case OpGroupNonUniformFAdd:
            case OpGroupNonUniformIMul:
            case OpGroupNonUniformFMul:
            case OpGroupNonUniformSMin:
            case OpGroupNonUniformUMin:
            case OpGroupNonUniformFMin:
            case OpGroupNonUniformSMax:
            case OpGroupNonUniformUMax:
            case OpGroupNonUniformFMax:
            case OpGroupNonUniformBitwiseAnd:
            case OpGroupNonUniformBitwiseOr:
            case OpGroupNonUniformBitwiseXor:
            case OpGroupNonUniformLogicalAnd:
            case OpGroupNonUniformLogicalOr:
            case OpGroupNonUniformLogicalXor:
            case OpGroupNonUniformQuadBroadcast:
            case OpGroupNonUniformQuadSwap:
                return subgroup_insn(ins, error);
            case OpControlBarrier:
            case OpMemoryBarrier:
                return barrier_insn(ins, error);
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
                return guarded_atomic(ins, false, error);
            case OpAtomicLoad:
            case OpAtomicStore:
            case OpAtomicCompareExchangeWeak:
            case OpAtomicIIncrement:
            case OpAtomicIDecrement:
            case OpAtomicFlagTestAndSet:
            case OpAtomicFlagClear:
                return guarded_atomic(ins, true, error);
            case OpPhi: {
                if (ins.args.size() < 3 || (ins.args.size() - 2) % 2 != 0)
                    return fail(error, "malformed OpPhi");
                const uint32_t result_type = ins.args[0];
                const uint32_t result_id = ins.args[1];
                const Type* t = type_of(result_type);
                if (!t) return fail(error, "OpPhi has an unknown type");
                if (t->kind == Type::Vector)
                    return fail(error, "vector OpPhi is not supported");
                if (t->kind == Type::Pointer &&
                    t->width != StoragePhysicalStorageBuffer) {
                    if (!validate_pointer_value_type(result_type,
                                                     "OpPhi pointer", error))
                        return false;
                    const uint32_t sc = t->width;
                    std::vector<std::string> suffixes;
                    std::vector<std::string> tys;
                    uint32_t phi_origin = 0;
                    {
                        auto oit = ptr_origin_.find(result_id);
                        if (oit != ptr_origin_.end()) phi_origin = oit->second;
                    }
                    const bool shared_window =
                        sc == StorageStorageBuffer &&
                        opts_.robust_buffer_access && phi_origin != 0;
                    if (sc == StorageStorageBuffer) {
                        suffixes.push_back("addr");
                        tys.push_back("i64");
                        if (opts_.robust_buffer_access && !shared_window) {
                            suffixes.push_back("base");
                            tys.push_back("i64");
                            suffixes.push_back("end");
                            tys.push_back("i64");
                        }
                    } else if (sc == StorageWorkgroup) {
                        suffixes.push_back("wg");
                        tys.push_back("i32");
                    } else {
                        return fail(error,
                                    "pointer OpPhi has unsupported storage "
                                    "class " + std::to_string(sc));
                    }
                    const size_t ncomp = suffixes.size();
                    std::vector<std::string> lines(ncomp);
                    for (size_t ci = 0; ci < ncomp; ++ci) {
                        lines[ci] = pointer_component_name(result_id,
                                                           suffixes[ci].c_str()) +
                                    " = phi " + tys[ci];
                    }
                    for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                        const uint32_t operand_id = ins.args[k];
                        std::vector<std::string> vals(ncomp);
                        if (pointer_constant_null(operand_id)) {
                            for (size_t ci = 0; ci < ncomp; ++ci)
                                vals[ci] = "0";
                        } else {
                            auto pit = ptrs_.find(operand_id);
                            if (pit != ptrs_.end()) {
                                Ptr op = pit->second;
                                if (shared_window) {
                                    if (!materialize_pointer_address(&op,
                                                                     error))
                                        return false;
                                    ptrs_[operand_id] = op;
                                } else if (!op.pointer_value_ready) {
                                    if (!materialize_pointer_value(
                                            operand_id, &op, error))
                                        return false;
                                    ptrs_[operand_id] = op;
                                }
                                if (sc == StorageStorageBuffer) {
                                    if (op.space != Ptr::Space::Storage ||
                                        op.storage != StorageStorageBuffer)
                                        return fail(error,
                                                    "pointer OpPhi incoming "
                                                    "value has a mismatched "
                                                    "storage class");
                                    if (shared_window &&
                                        op.val_addr.empty()) {
                                        if (!materialize_pointer_address(
                                                &op, error))
                                            return false;
                                        ptrs_[operand_id] = op;
                                    }
                                    vals[0] = op.val_addr;
                                    if (ncomp > 1) {
                                        vals[1] = op.val_base;
                                        vals[2] = op.val_end;
                                    }
                                    if (vals[0].empty() ||
                                        (ncomp > 1 &&
                                         (vals[1].empty() ||
                                          vals[2].empty())))
                                        return fail(error,
                                                    "pointer OpPhi incoming "
                                                    "StorageBuffer value is "
                                                    "missing canonical "
                                                    "components");
                                } else {
                                    if (op.space != Ptr::Space::Shared)
                                        return fail(error,
                                                    "pointer OpPhi incoming "
                                                    "value has a mismatched "
                                                    "storage class");
                                    vals[0] = op.val_wg;
                                    if (vals[0].empty())
                                        return fail(error,
                                                    "pointer OpPhi incoming "
                                                    "Workgroup value has no "
                                                    "offset");
                                }
                            } else if (constants_.count(operand_id) == 0) {
                                forward_ids_.insert(operand_id);
                                for (size_t ci = 0; ci < ncomp; ++ci)
                                    vals[ci] = pointer_component_name(
                                        operand_id, suffixes[ci].c_str());
                            } else {
                                return fail(error,
                                            "pointer OpPhi constant must be "
                                            "OpConstantNull or a pointer "
                                            "value");
                            }
                        }
                        for (size_t ci = 0; ci < ncomp; ++ci) {
                            lines[ci] += " [ " + vals[ci] + ", %bb" +
                                         std::to_string(ins.args[k + 1]) +
                                         " ]";
                            if (k + 3 < ins.args.size()) lines[ci] += ",";
                        }
                    }
                    for (size_t ci = 0; ci < ncomp; ++ci)
                        emit_line(lines[ci]);
                    Ptr np;
                    np.cur_type = t->elem;
                    np.pointer_value_ready = true;
                    np.variable_pointer = true;
                    np.origin_var = phi_origin;
                    if (sc == StorageStorageBuffer) {
                        np.space = Ptr::Space::Storage;
                        np.storage = StorageStorageBuffer;
                        np.val_addr = pointer_component_name(result_id, "addr");
                        if (ncomp > 1) {
                            np.val_base =
                                pointer_component_name(result_id, "base");
                            np.val_end =
                                pointer_component_name(result_id, "end");
                        }
                    } else {
                        np.space = Ptr::Space::Shared;
                        np.storage = StorageWorkgroup;
                        np.val_wg = pointer_component_name(result_id, "wg");
                    }
                    ptrs_[result_id] = np;
                    return true;
                }
                if (t->kind == Type::Pointer) {
                    if (t->width != StoragePhysicalStorageBuffer)
                        return fail(error,
                                    "pointer OpPhi is supported only for "
                                    "PhysicalStorageBuffer pointers");
                    std::string line = "%v" + std::to_string(result_id) +
                                       " = phi i64";
                    for (size_t k = 2; k + 1 < ins.args.size(); k += 2) {
                        std::string text;
                        const uint32_t operand_id = ins.args[k];
                        auto pit = ptrs_.find(operand_id);
                        if (pit != ptrs_.end()) {
                            Ptr p = pit->second;
                            ensure_base(&p);
                            flush_ptr(&p);
                            if (p.llvm.empty())
                                return fail(error,
                                            "pointer OpPhi incoming value has "
                                            "no base address");
                            text = tmp_expr(
                                "ptrtoint ptr " + p.llvm + " to i64");
                        } else if (values_.count(operand_id)) {
                            text = values_[operand_id].text;
                        } else if (constants_.count(operand_id) == 0) {
                            forward_ids_.insert(operand_id);
                            text = "%v" + std::to_string(operand_id);
                        } else {
                            Emitted pe;
                            if (!operand(operand_id, &pe, error))
                                return false;
                            if (pe.ty != "i64")
                                return fail(error,
                                            "pointer OpPhi constant must be "
                                            "a 64-bit null/address");
                            text = pe.text;
                        }
                        line += " [ " + text + ", %bb" +
                                std::to_string(ins.args[k + 1]) + " ]";
                        if (k + 3 < ins.args.size()) line += ",";
                    }
                    emit_line(line);
                    Emitted e;
                    e.ty = "i64";
                    e.text = "%v" + std::to_string(result_id);
                    values_[result_id] = e;
                    Ptr np;
                    np.space = Ptr::Space::Physical;
                    np.cur_type = t->elem;
                    np.llvm = tmp_expr(
                        "inttoptr i64 " + e.text + " to ptr");
                    ptrs_[result_id] = np;
                    uses_bda_ = true;
                    return true;
                }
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
                if (t->kind == Type::Pointer) {
                    if (t->width != StoragePhysicalStorageBuffer)
                        return fail(error,
                                    "pointer OpPhi supports only the "
                                    "PhysicalStorageBuffer storage class");
                    Ptr np;
                    np.space = Ptr::Space::Physical;
                    np.cur_type = t->elem;
                    np.llvm = tmp_expr("inttoptr i64 " + e.text +
                                       " to ptr");
                    ptrs_[result_id] = np;
                    uses_bda_ = true;
                }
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
                if (graphics_ && emit_fn_ == entry_fn_)
                    emit_line("br label %gfx_exit");
                else
                    emit_line("ret void");
                return true;
            case OpReturnValue: {
                if (ins.args.empty())
                    return fail(error, "malformed OpReturnValue");
                const Function* cur = emit_fn_;
                if (!cur)
                    return fail(error, "OpReturnValue outside a function");
                const Type* rt = type_of(cur->return_type);
                if (!rt || rt->kind == Type::Void)
                    return fail(error, "OpReturnValue in a void function");
                if (rt->kind == Type::Pointer) {
                    PointerReturnAbi abi;
                    if (!pointer_return_abi_for(cur->return_type, &abi,
                                                error))
                        return false;
                    std::string addr, base, end, wg;
                    if (!pointer_value_components(ins.args[0],
                                                  cur->return_type, &addr,
                                                  &base, &end, &wg, error))
                        return false;
                    if (rt->width == StorageStorageBuffer &&
                        opts_.robust_buffer_access &&
                        (base.empty() || end.empty()))
                        return fail(error,
                                    "StorageBuffer pointer return is missing "
                                    "its robust range window");
                    const std::string packed = pack_pointer_return_value(
                        abi, addr, base, end, wg, error);
                    if (packed.empty()) return false;
                    emit_line("ret " + abi.llvm_type + " " + packed);
                    return true;
                }
                Emitted v;
                if (!operand(ins.args[0], &v, error)) return false;
                std::string text;
                if (!pack_value(rt, v, &text, error)) return false;
                std::string sig;
                if (!signature_type(rt, &sig, error)) return false;
                emit_line("ret " + sig + " " + text);
                return true;
            }
            case OpUnreachable:
                emit_line("unreachable");
                return true;
            case OpKill:
            case OpTerminateInvocation: {
                if (!graphics_ || exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                ins.op == OpKill
                                    ? "OpKill is only valid in a fragment "
                                      "shader"
                                    : "OpTerminateInvocation is only valid "
                                      "in a fragment shader");
                const std::string ptr =
                    tmp_expr("call ptr @aurora.stage_out(i32 " +
                             std::to_string(discard_offset_) + ")");
                emit_line("store i32 1, ptr " + ptr + ", align 4");
                emit_line("call void @aurora.discard()");
                if (graphics_ && emit_fn_ == entry_fn_)
                    emit_line("br label %gfx_exit");
                else
                    emit_line("ret void");
                return true;
            }
            case OpDemoteToHelperInvocation: {
                if (!graphics_ || exec_model_ != ExecutionModelFragment)
                    return fail(error, "OpDemoteToHelperInvocation is only "
                                       "valid in a fragment shader");
                if (!opts_.shader_demote_to_helper_invocation)
                    return fail(error,
                                "OpDemoteToHelperInvocation requires the "
                                "shaderDemoteToHelperInvocation feature");
                // Mark the fragment for ROP discard (outputs written by a
                // demoted invocation are not visible) and latch the helper
                // state; execution continues so derivatives/group operations
                // still observe the invocation.
                const std::string ptr =
                    tmp_expr("call ptr @aurora.stage_out(i32 " +
                             std::to_string(discard_offset_) + ")");
                emit_line("store i32 1, ptr " + ptr + ", align 4");
                emit_line("store i32 1, ptr " + helper_state_ptr_ +
                          ", align 4");
                return true;
            }
            case OpIsHelperInvocationEXT: {
                if (ins.args.size() != 2)
                    return fail(error,
                                "malformed OpIsHelperInvocationEXT");
                if (exec_model_ != ExecutionModelFragment)
                    return fail(error,
                                "OpIsHelperInvocationEXT is only valid in a "
                                "fragment shader");
                const Type* rt = type_of(ins.args[0]);
                if (!rt || rt->kind != Type::Bool)
                    return fail(error,
                                "OpIsHelperInvocationEXT result must be bool");
                Emitted e;
                e.ty = "i1";
                e.uniform = false;
                e.text = helper_state_query();
                values_[ins.args[1]] = e;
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
    const uint8_t* bytes_ = nullptr;
    size_t size_ = 0;
    const uint32_t* words_ = nullptr;
    size_t nwords_ = 0;
    CompileOptions opts_;
    SpirvEnvironment env_;
    std::map<uint32_t, Type> types_;
    std::map<uint32_t, Constant> constants_;
    std::map<uint32_t, Decoration> decorations_;
    bool uses_bda_ = false;
    bool has_vp_sb_cap_ = false;
    bool has_vp_cap_ = false;
    bool uses_vp_sb_ = false;
    bool uses_vp_ = false;
    bool uses_logical_pointer_values_ = false;
    std::map<uint32_t, Variable> variables_;
    std::map<uint32_t, std::string> names_;
    std::map<uint32_t, uint32_t> input_builtins_;
    std::map<uint32_t, std::string> ext_imports_;
    std::map<uint32_t, uint32_t> buffer_slots_;
    std::map<uint32_t, uint32_t> descriptor_counts_;
    std::map<uint32_t, uint32_t> storage_slots_;
    std::map<uint32_t, aurora::BindingSlot::StorageFormat> storage_formats_;
    std::map<uint32_t, uint32_t> texel_slots_;
    std::map<uint32_t, bool> texel_uniform_;
    std::map<uint32_t, uint32_t> texture_slots_;
    std::map<uint32_t, uint32_t> workgroup_offsets_;
    std::map<uint32_t, uint32_t> array_lengths_;
    std::set<uint32_t> interface_;
    std::vector<uint32_t> entry_interface_;
    std::set<uint32_t> entry_interface_seen_;
    // Descriptor variables statically referenced by any function body.  Only
    // statically used resources require a pipeline-layout binding (SPIR-V
    // modules may declare unused uniform/sampler variables).
    std::set<uint32_t> static_used_ids_;

    bool in_function_ = false;
    bool saw_entry_ = false;
    uint32_t exec_model_ = ExecutionModelGLCompute;
    uint32_t entry_id_ = 0;
    std::string entry_name_;
    uint32_t local_size_[3] = {1, 1, 1};
    uint32_t local_size_id_[3] = {0, 0, 0};
    bool has_local_size_id_ = false;
    bool has_local_size_literal_ = false;
    bool has_workgroup_size_builtin_ = false;
    bool origin_upper_left_ = false;
    std::set<uint32_t> spec_constant_ids_;
    std::set<uint32_t> spec_composite_ids_;
    std::set<uint32_t> spec_op_results_;
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> spec_op_records_;
    // Result-type id of every SSA value produced by a lowered instruction,
    // used where the SPIR-V operation's result type does not identify its
    // operand type (for example OpGroupNonUniformAllEqual).
    std::map<uint32_t, uint32_t> value_type_ids_;
    uint32_t push_var_ = 0;
    uint32_t push_bytes_ = 0;
    uint32_t push_access_min_ = UINT32_MAX;
    uint32_t push_access_end_ = 0;

    void note_push_access(int64_t offset, uint32_t bytes) {
        if (offset < 0) return;
        const uint32_t begin = static_cast<uint32_t>(offset);
        push_access_min_ = std::min(push_access_min_, begin);
        push_access_end_ = std::max(push_access_end_, begin + bytes);
    }
    std::vector<Function> functions_;
    Function* cur_fn_ = nullptr;
    const Function* entry_fn_ = nullptr;
    const Function* emit_fn_ = nullptr;

    bool graphics_ = false;
    bool has_coop_ = false;
    bool has_position_ = false;
    bool point_size_declared_ = false;
    uint32_t point_size_var_id_ = 0;
    uint32_t point_size_member_idx_ = 0;
    bool fragment_dual_source_output_ = false;
    uint32_t dual_source_offset_ = 0;
    bool has_discard_ = false;
    bool uses_helper_state_ = false;
    bool may_demote_ = false;
    // Module-scope Private scalar variables shared with helper functions via
    // hidden pointer parameters (LLVM helpers are inlined after verification).
    std::vector<uint32_t> shared_priv_ids_;
    bool workgroup_zero_init_ = false;
    std::string helper_state_ptr_;
    uint32_t guard_counter_ = 0;
    uint32_t uniform_fetch_counter_ = 0;
    // Entry-block allocas for scalarized vector/matrix helper-call pointer
    // arguments, keyed by (OpFunctionCall result id, argument index).
    std::map<std::pair<uint32_t, uint32_t>, std::string> call_arg_slots_;
    bool has_derivatives_ = false;
    bool has_sample_builtins_ = false;
    bool uses_sample_id_ = false;
    bool uses_sample_position_ = false;
    bool uses_sample_mask_in_ = false;
    bool uses_primitive_id_ = false;
    bool has_sample_mask_ = false;
    bool has_frag_depth_ = false;
    bool early_fragment_tests_ = false;
    bool has_storage_side_effects_ = false;
    uint32_t depth_relation_ = 0;
    bool uses_view_index_ = false;
    bool has_draw_parameters_cap_ = false;
    bool has_device_group_cap_ = false;
    bool uses_shader_draw_parameters_ = false;
    uint32_t spv_version_ = 0;
    bool has_16bit_storage_extension_ = false;
    bool requires_shader_draw_parameters_ = false;
    bool declared_vertex_index_ = false;
    bool declared_instance_index_ = false;
    bool declared_base_vertex_ = false;
    bool declared_base_instance_ = false;
    bool declared_draw_index_ = false;
    bool has_cache_policy_ = false;
    uint32_t cache_policy_ = 0;
    uint32_t sample_builtins_offset_ = 0;
    uint32_t primitive_id_offset_ = 0;
    uint32_t sample_mask_offset_ = 0;
    uint32_t frag_depth_offset_ = 0;
    uint32_t deriv_base_ = 0;
    uint32_t graphics_in_stride_ = 0;
    uint32_t graphics_out_stride_ = 0;
    bool vertex_point_size_output_ = false;
    bool viewport_index_declared_ = false;
    uint32_t viewport_index_var_id_ = 0;
    bool vertex_viewport_index_output_ = false;
    uint32_t viewport_index_offset_ = 0;
    uint32_t discard_offset_ = 16;
    uint32_t max_in_location_ = 0;
    uint32_t max_out_location_ = 0;
    std::set<uint32_t> input_locations_;
    std::set<uint32_t> output_locations_;
    std::set<uint32_t> flat_input_locations_;
    std::set<uint32_t> noperspective_input_locations_;
    std::set<uint32_t> centroid_input_locations_;
    std::set<uint32_t> sample_input_locations_;
    // Derivative provenance saved across function-local scalar slots: a local
    // copy of a direct smooth fragment input keeps its location/component; a
    // local copy of a flat input or constant keeps the zero gradient.  More
    // complex expression gradients are not spilled (loads fall back to a loud
    // implicit-LOD rejection instead of reusing a non-dominating SSA name).
    struct SlotDeriv {
        bool valid = false;
        int loc = -1;
        uint32_t comp = 0;
        bool flat = false;
        bool zero = false;
    };
    std::map<std::string, SlotDeriv> slot_deriv_;

    std::set<uint32_t> derivative_locations_;
    llvm_backend::Storage16State storage16_;
    std::map<uint32_t, StageVarying> vertex_outputs_;
    std::map<uint32_t, StageVarying> vertex_inputs_;
    std::map<uint32_t, StageVarying> fragment_inputs_;

    uint32_t smem_bytes_ = 0;
    uint32_t next_coop_tile_ = 0;
    std::map<uint32_t, uint32_t> coop_var_tiles_;
    std::map<uint32_t, uint32_t> coop_const_tiles_;

    std::ostringstream os_;
    std::vector<std::string> switch_blocks_;
    uint32_t switch_counter_ = 0;
    uint16_t current_op_ = 0;
    // Synthetic SPIR-V id used to re-enter the OpLoad lowering for helper
    // pointer arguments; never a real module id.
    static constexpr uint32_t temp_value_id_ = 0xFFFFFFF0u;
    std::map<uint32_t, Emitted> values_;
    std::set<uint32_t> forward_ids_;
    std::set<uint32_t> pointer_phi_operands_;
    std::map<uint32_t, Ptr> ptrs_;
    std::map<uint32_t, std::string> alloca_names_;
    std::map<uint32_t, std::vector<std::string>> aggregate_slots_;
    std::vector<BindingSlot> bindings_;
    uint32_t temp_ = 0;
    // Per-block descriptor materialisation cache for variable-pointer
    // shaders: multiple access chains from the same storage buffer share one
    // base/range SSA value so pointer values from the same descriptor carry
    // identical robust windows.
    uint32_t block_serial_ = 0;
    std::map<uint32_t, uint32_t> ptr_origin_;
    std::map<std::pair<uint32_t, uint32_t>, std::string> desc_base_cache_;
    std::map<std::pair<uint32_t, uint32_t>, std::string> desc_range_cache_;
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
