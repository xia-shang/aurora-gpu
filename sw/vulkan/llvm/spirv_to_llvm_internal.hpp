// Internal SPIR-V front-end declarations shared by the split modules.
// (split from sw/vulkan/llvm/spirv_to_llvm.cpp; see that file for the entry point.)
#pragma once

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
namespace spirv_detail {

enum SpvOp : uint16_t {
    OpNop = 0,
    OpUndef = 1,
    OpSourceContinued = 2,
    OpSource = 3,
    OpSourceExtension = 4,
    OpName = 5,
    OpMemberName = 6,
    OpString = 7,
    OpLine = 8,
    OpExtension = 10,
    OpExtInstImport = 11,
    OpExtInst = 12,
    // SPV_KHR_relaxed_extended_instruction.
    OpExtInstWithForwardRefsKHR = 4433,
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
    OpCopyMemory = 63,
    OpCopyMemorySized = 64,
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
    OpImageSampleProjImplicitLod = 91,
    OpImageSampleProjExplicitLod = 92,
    OpImageSampleProjDrefImplicitLod = 93,
    OpImageSampleProjDrefExplicitLod = 94,
    OpImageFetch = 95,
    OpImageGather = 96,
    OpImageDrefGather = 97,
    OpImageRead = 98,
    OpImageWrite = 99,
    OpImage = 100,
    OpImageTexelPointer = 60,
    OpImageQuerySize = 104,
    OpImageQuerySizeLod = 103,
    OpImageQueryLod = 105,
    OpImageQueryLevels = 106,
    OpImageQuerySamples = 107,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpDecorationGroup = 73,
    OpGroupDecorate = 74,
    OpGroupMemberDecorate = 75,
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
    OpQuantizeToF16 = 116,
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
    OpAtomicFMinEXT = 5614,
    OpAtomicFMaxEXT = 5615,
    OpAtomicFAddEXT = 6035,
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
    // SPV_KHR_subgroup_rotate.
    OpGroupNonUniformRotateKHR = 4431,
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
    // SPV_KHR_expect_assume.
    OpAssumeTrueKHR = 5630,
    OpExpectKHR = 5631,
    // SPV_EXT_replicated_composites.
    OpConstantCompositeReplicateEXT = 4461,
    OpSpecConstantCompositeReplicateEXT = 4462,
    OpCompositeConstructReplicateEXT = 4463,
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
    DecFPRoundingMode = 39,
    DecFPFastMathMode = 40,
    DecNoContraction = 42,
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
    BuiltInClipDistance = 3,
    BuiltInCullDistance = 4,
    BuiltInPrimitiveId = 7,
    BuiltInLayer = 9,
    BuiltInViewportIndex = 10,
    BuiltInPointCoord = 16,
    BuiltInFragCoord = 15,
    BuiltInFrontFacing = 17,
    BuiltInFragDepth = 22,
    BuiltInFragStencilRefEXT = 5014,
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
    GlslSin = 13,
    GlslCos = 14,
    GlslTan = 15,
    GlslAsin = 16,
    GlslAcos = 17,
    GlslAtan = 18,
    GlslSinh = 19,
    GlslCosh = 20,
    GlslTanh = 21,
    GlslAsinh = 22,
    GlslAcosh = 23,
    GlslAtanh = 24,
    GlslAtan2 = 25,
    GlslPow = 26,
    GlslExp = 27,
    GlslLog = 28,
    GlslExp2 = 29,
    GlslLog2 = 30,
    GlslSqrt = 31,
    GlslInverseSqrt = 32,
    GlslDeterminant = 33,
    GlslMatrixInverse = 34,
    GlslModf = 35,
    GlslModfStruct = 36,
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
    GlslFrexp = 51,
    GlslFrexpStruct = 52,
    GlslLdexp = 53,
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
    GlslInterpolateAtCentroid = 76,
    GlslInterpolateAtSample = 77,
    GlslInterpolateAtOffset = 78,
    GlslNMin = 79,
    GlslNMax = 80,
    GlslNClamp = 81,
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

enum ExecutionMode : uint32_t {
    ExecutionModeSubgroupUniformControlFlowKHR = 4421,
    ExecutionModeStencilRefReplacingEXT = 5027,
    ExecutionModeMaximallyReconvergesKHR = 6023,
    ExecutionModeFPFastMathDefault = 6028,
};

// SPV_KHR_float_controls2 FP Fast Math Mode bitmask (SPIR-V 3.15).
constexpr uint32_t kFpFastMathNotNaN = 0x1u;
constexpr uint32_t kFpFastMathNotInf = 0x2u;
constexpr uint32_t kFpFastMathNSZ = 0x4u;
constexpr uint32_t kFpFastMathAllowRecip = 0x8u;
constexpr uint32_t kFpFastMathFast = 0x10u;
constexpr uint32_t kFpFastMathAllowContract = 0x10000u;
constexpr uint32_t kFpFastMathAllowReassoc = 0x20000u;
constexpr uint32_t kFpFastMathAllowTransform = 0x40000u;
constexpr uint32_t kFpFastMathKnownMask =
    kFpFastMathNotNaN | kFpFastMathNotInf | kFpFastMathNSZ |
    kFpFastMathAllowRecip | kFpFastMathFast | kFpFastMathAllowContract |
    kFpFastMathAllowReassoc | kFpFastMathAllowTransform;

enum ExecutionModel : uint32_t {
    ExecutionModelVertex = 0,
    ExecutionModelFragment = 4,
    ExecutionModelGLCompute = 5,
};

// SPV_KHR_variable_pointers capabilities (SPIR-V 1.3 Capability operands).
constexpr uint32_t kCapVariablePointersStorageBuffer = 4441;
constexpr uint32_t kCapVariablePointers = 4442;
constexpr uint32_t kCapImageGatherExtended = 25;
constexpr uint32_t kCapMinLod = 42;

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
    // SPV_EXT_replicated_composites: words holds the single Value operand,
    // which is replicated across all top-level constituents of the
    // homogeneous composite Result Type.
    bool replicated = false;
};

struct Decoration {
    bool has_spec_id = false;
    uint32_t spec_id = 0;
    bool has_binding = false, has_set = false, has_builtin = false;
    bool has_location = false, has_stride = false, block = false;
    bool buffer_block = false;
    bool aliased = false;
    bool has_flat = false, has_noperspective = false, has_centroid = false,
         has_sample = false;
    bool has_input_attachment_index = false;
    bool has_index = false;
    bool has_component = false;
    uint32_t binding = 0, set = 0, builtin = 0, array_stride = 0;
    uint32_t location = 0;
    uint32_t component = 0;
    uint32_t index = 0;
    uint32_t input_attachment_index = 0;
    std::map<uint32_t, uint32_t> member_offsets;
    std::map<uint32_t, uint32_t> member_builtins;
    // Interface-block member decorations (multiple_interpolation / enhanced
    // layouts): each member carries its own Location/Index and interpolation
    // qualifiers.
    std::map<uint32_t, uint32_t> member_locations;
    std::map<uint32_t, uint32_t> member_indices;
    std::set<uint32_t> member_flat;
    std::set<uint32_t> member_noperspective;
    std::set<uint32_t> member_centroid;
    std::set<uint32_t> member_sample;
    // MatrixStride for struct members (std430/std140 column stride).
    std::map<uint32_t, uint32_t> member_matrix_strides;
    std::set<uint32_t> member_row_major;
    // MatrixStride on a pointer/array element type (rare but legal).
    bool has_matrix_stride = false;
    uint32_t matrix_stride = 0;
    // FPRoundingMode decoration on an OpFConvert result (0 RTE, 1 RTZ).
    bool has_fp_rounding = false;
    uint32_t fp_rounding = 0;
    // SPV_KHR_float_controls2 FPFastMathMode decoration and NoContraction.
    bool has_fp_fast_math_mode = false;
    uint32_t fp_fast_math_mode = 0;
    bool has_no_contraction = false;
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
struct ImageOperandInfo {
    bool has_bias = false;
    uint32_t bias_id = 0;
    bool has_lod = false;
    uint32_t lod_id = 0;
    bool has_grad = false;
    uint32_t gradx_id = 0;
    uint32_t grady_id = 0;
    bool has_offset = false;
    bool offset_const = false;
    uint32_t offset_id = 0;
    bool has_min_lod = false;
    uint32_t minlod_id = 0;
};

struct ImageOffsetDescInfo {
    std::string flags;
    std::string mips;
    std::string bias_q44;
    std::string bias_level;
    std::string min_bits;
    std::string max_bits;
};

struct ImageOffsetLevels {
    std::string a_i;
    std::string b_i;
    std::string weight_f;
};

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
    // Bounded separate image/sampler objects.  `sampler` marks a loaded
    // OpTypeSampler handle carrying its descriptor set/binding identity.
    // `separate_image` marks an OpTypeImage variable loaded directly (not an
    // OpTypeImage extracted from a combined sampler).  `source_image_tex_desc`
    // lets OpImage extraction recover the image-only TEX descriptor from an
    // OpSampledImage result whose tex_desc is the merged pair descriptor.
    bool sampler = false;
    bool separate_image = false;
    uint32_t binding_set = 0;
    uint32_t binding_binding = 0;
    std::string source_image_tex_desc;
    // Integer sampled-image element type: 32-bit uint (usampler2D) or int
    // (isampler2D).  The result must be uvec4/ivec4, never silently converted
    // to float.
    bool sampled_int = false;
    bool sampled_signed = false;
    bool sampled_arrayed = false;
    bool sampled_cube = false;
    bool sampled_volume = false;
    bool sampled_1d = false;
    // Depth/shadow sampled image (OpTypeImage Depth=1) and rectangular
    // sampled image (Dim=Rect).  Gather rejects depth for OpImageGather and
    // requires it for OpImageDrefGather; Rect is outside the bounded 2D/2D-
    // array gather subset.
    bool sampled_depth = false;
    bool sampled_rect = false;
    // Multisampled 2D sampled image (sampler2DMS/isampler2DMS/usampler2DMS;
    // OpTypeImage MS=1, non-arrayed 2D).  OpImageFetch carries an explicit
    // Sample operand lowered to the TLD ra+7 sample-index slot.
    bool sampled_ms = false;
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
    bool storage_3d = false;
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
    // Flattened structure value (OpLoad/OpConstantComposite/
    // OpCompositeConstruct of an OpTypeStruct).  `comps` holds the scalar
    // leaves in declaration order; `aggregate_type` records the SPIR-V type
    // id when the value came from an aggregate.
    bool struct_value = false;
    uint32_t aggregate_type = 0;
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
        return !comps.empty() && !matrix && !tuple && !array_value &&
               !struct_value;
    }
    bool is_array() const { return array_value; }
    bool is_struct() const { return struct_value; }
    bool is_matrix() const { return matrix; }
    bool is_aggregate() const { return array_value || struct_value; }
    uint32_t count() const {
        if (is_matrix() || array_value || struct_value)
            return static_cast<uint32_t>(comps.size());
        return is_vector() ? static_cast<uint32_t>(comps.size()) : 1;
    }
    const Emitted& comp(uint32_t i) const {
        return (is_vector() || is_matrix() || array_value || struct_value)
                   ? comps[i]
                   : *this;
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
    bool storage_3d = false;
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
    // Byte alignment tracks whether dynamic indexing preserves 4-byte
    // alignment for paired 16-bit stores.
    bool aligned4 = true;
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
    // OpSelect between two StorageBuffer descriptor-array variables: the
    // selected descriptor array is resolved at the next descriptor index.
    bool descriptor_array_select = false;
    std::string descriptor_select_cond;
    uint32_t descriptor_slot_a = 0;
    uint32_t descriptor_slot_b = 0;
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

inline std::string decode_string(const std::vector<uint32_t>& ops, size_t* index) {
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
    Frontend(const uint8_t* data, size_t size, const CompileOptions& options);

    FrontendResult run();

private:
    static bool fail(std::string* error, const std::string& msg);

    // ----- parsing ---------------------------------------------------------
    bool parse(std::string* error);

    bool validate_entry_point_interface(std::string* error);

    bool validate_maximal_reconvergence(std::string* error);

    bool validate_float_controls2(std::string* error);
    bool validate_fp_fast_math_mask(uint32_t mask, bool is_default,
                                    std::string* error) const;
    bool fp_type_widths(uint32_t type_id, std::set<uint32_t>* widths,
                        int depth = 0) const;
    bool fp_fast_math_target_widths(uint32_t target, bool* found,
                                    std::set<uint32_t>* widths) const;
    static bool signed_zero_inf_nan_preserve_supported(uint32_t width) {
        // Mirrors VkPhysicalDeviceFloatControlsProperties in this ICD:
        // signed zero/Inf/NaN preservation is advertised for 16/32-bit only.
        return width == 16u || width == 32u;
    }

    bool handle_instruction(uint16_t op, const std::vector<uint32_t>& a,
                            std::string* error);

    bool append(uint16_t op, const std::vector<uint32_t>& args);

    bool handle_type(uint16_t op, const std::vector<uint32_t>& a,
                     std::string* error);

    bool handle_spec_constant_op(const std::vector<uint32_t>& a,
                                 std::string* error);

    bool handle_constant(uint16_t op, const std::vector<uint32_t>& a,
                         std::string* error);

    // SPV_EXT_replicated_composites: module-scope constant records validated
    // in prepare() after array lengths resolve, plus every result id of the
    // three extension instructions (used to reject duplicate definitions).
    struct ReplicatedConstantRecord {
        uint16_t op = 0;
        uint32_t result_type = 0;
        uint32_t result_id = 0;
        uint32_t value_id = 0;
        uint32_t word_index = 0;
    };
    std::vector<ReplicatedConstantRecord> replicated_constant_records_;
    std::set<uint32_t> replicated_result_ids_;

    static bool known_benign_decoration(uint32_t dec);

    bool handle_decoration(uint16_t op, const std::vector<uint32_t>& a,
                           std::string* error);

    // ----- type helpers ----------------------------------------------------
    const Type* type_of(uint32_t id) const;
    // Type id of an SSA value or constant, recorded while lowering and
    // parsing.  Used where an instruction's result type does not describe its
    // operand (OpGroupNonUniformAllEqual, whose result is bool).
    uint32_t value_type_id(uint32_t id) const;
    // Batch-15 R1: a Uniform storage-class block must point (possibly via
    // descriptor arrays) at a struct carrying the Block decoration.
    bool has_uniform_block_decoration(uint32_t type_id) const;
    bool has_buffer_block_decoration(uint32_t type_id) const;
    bool constant_u32(uint32_t id, uint32_t* out) const;
    // Sampled-image component type from an OpTypeImage.  Supported are
    // 32-bit float (sampler2D/sampler2DShadow), 32-bit unsigned (usampler2D)
    // and 32-bit signed (isampler2D).  The sampled type drives both result
    // type validation and the integer TEX/TLD intrinsic selection.
    bool sampled_type_info(const Type* image, bool* is_int, bool* is_signed,
                           const std::string& label,
                           std::string* error) const;
    uint32_t array_stride(uint32_t type_id) const;
    // Byte offset of a structure member (member Offset decoration or the
    // default std430-like layout used by the front-end).
    uint32_t struct_member_offset(uint32_t struct_type_id,
                                  uint32_t member) const;
    // Signed integer constant value of an access-chain / ptr-access-chain
    // index when the operand is a compile-time constant.
    bool constant_index_i64(uint32_t id, int64_t* out) const;
    // Matrix shape helpers.  A matrix type's `elem` is its column vector type
    // and `count` is the number of columns.
    uint32_t matrix_rows(uint32_t type_id) const;
    uint32_t matrix_cols(uint32_t type_id) const;
    // Column stride of a matrix in memory.  An explicit MatrixStride/ArrayStride
    // wins; otherwise std430's natural stride is used (vec2 -> 8, vec3/vec4 ->
    // 16).  Local matrices are packed and never use this path.
    uint32_t matrix_stride(uint32_t type_id) const;
    // Find the matrix at the end of a (possibly nested) array type.  SPIR-V
    // puts MatrixStride/RowMajor on the struct member, so array-of-matrix
    // members inherit the same layout.
    uint32_t matrix_leaf_type(uint32_t type_id) const;
    uint32_t size_bytes(uint32_t type_id) const;

    // ----- bounded variable pointers (SPV_KHR_variable_pointers) ----------
    // Logical pointer values are restricted by SPIR-V to StorageBuffer and
    // Workgroup storage classes; PhysicalStorageBuffer pointer values remain
    // on the existing BDA path.  Pointer-valued variables/parameters/phis/
    // selects/loads/stores/access chains are supported in compute shaders
    // only.  The feature bits are recorded for ICD pipeline gating.
    static bool supported_pointer_value_storage(uint32_t storage);

    // SPIR-V variable-pointer restrictions (SPIR-V 1.3+ extension rules):
    // a logical variable pointer must not point to an object that is or
    // contains an OpTypeMatrix (including a matrix column/element), and must
    // not point to an array of structures decorated Block/BufferBlock.
    bool type_contains_matrix(uint32_t type_id, int depth = 0) const;

    bool is_block_structure(uint32_t type_id) const;

    bool type_is_array_of_block_structure(uint32_t type_id,
                                          int depth = 0) const;

    bool constant_is_null(uint32_t id) const;

    bool type_contains_logical_pointer_value(uint32_t type_id,
                                             int depth = 0) const;

    bool type_contains_pointer_value(uint32_t type_id, int depth = 0) const;

    uint32_t pointer_leaf_count(uint32_t type_id, int depth = 0) const;

    void collect_pointer_types(uint32_t type_id,
                               std::vector<uint32_t>* out,
                               int depth = 0) const;

    bool validate_pointer_value_type(uint32_t type_id, const char* what,
                                     std::string* error);

    // Check a pointer typed value's storage class when its SPIR-V type id is
    // not directly available (for example an OpAccessChain result).  `storage`
    // is SPIR-V pointer storage class, not the pointee's memory storage.
    bool require_pointer_storage(uint32_t storage, const char* what,
                                 std::string* error);

    bool pointer_constant_null(uint32_t id) const;

    bool validate_pointer_var_initializer(const Variable& v,
                                          const std::string& label,
                                          std::string* error);

    // Validate and describe a helper function's pointer-valued return type.
    // StorageBuffer returns carry the canonical address plus (when robust
    // buffer access is enabled) the [base,end) descriptor window; Workgroup
    // returns carry the shared-memory byte offset; PhysicalStorageBuffer
    // returns carry the 64-bit device address.
    bool pointer_return_abi_for(uint32_t return_type_id,
                                PointerReturnAbi* abi, std::string* error);

    std::string pack_pointer_return_value(const PointerReturnAbi& abi,
                                          const std::string& addr,
                                          const std::string& base,
                                          const std::string& end,
                                          const std::string& wg,
                                          std::string* error);

    // Infer which StorageBuffer descriptor variable each logical pointer
    // value originates from.  Values that select/phi pointers from the same
    // descriptor share one robust window, so the window does not need to be
    // carried as extra phi/select state.
    void analyze_pointer_origins();

    // With only VariablePointersStorageBuffer declared (not full
    // VariablePointers), a variable pointer must select pointers pointing
    // into the same structure/buffer (or OpConstantNull).  Mixed-buffer
    // OpSelect/OpPhi values are rejected loudly rather than silently
    // carrying one arbitrary robust window.
    bool validate_pointer_storage_buffer_scoping(std::string* error);

    bool validate_pointer_aggregate_var(const Variable& v,
                                        uint32_t required_storage,
                                        const std::string& label,
                                        std::string* error);

    bool validate_variable_pointers(std::string* error);

    // ----- block layout validation (scalar / std430 / std140 / relaxed) ---
#include "block_layout_validate.inc"

    static std::string llvm_scalar(const Type& t);

    bool types_logically_match(const Type* a, const Type* b,
                               int depth = 0) const;

    bool emitted_matches_type(const Emitted& v, const Type* t) const;

    // IR type used to carry a SPIR-V scalar.  Sub-word integers are promoted
    // to i32 (AISA has no 8/16-bit ALU); half is carried as raw i16 bits.
    std::string promoted_ty(const Type& t) const;

    static uint32_t align_of(const std::string& ty);

    std::string new_tmp();
    void emit_line(const std::string& text);
    std::string tmp_expr(const std::string& expr);
    // Per-SPIR-V-instruction CSE for pure scalar/address expressions.  LLVM
    // early-cse cannot be run globally here: it merges identical address
    // calculations across statements and extends pointer live ranges past the
    // AISA 23-GPR SSA budget.  Reusing duplicates only within one lowering
    // operation collapses matrix store/load address chains without changing
    // cross-statement liveness.
    bool expr_cache_enabled_ = false;
    uint64_t expr_cache_clock_ = 0;
    // expression text -> (SSA temp, emission clock)
    std::map<std::string, std::pair<std::string, uint64_t>> expr_cache_;
    // Portable binary32 log2 in pure LLVM IR float/integer ops (bit
    // exponent extraction + minimax/Taylor polynomial on the mantissa).
    // Used by GLSL.std.450 Log2 and OpImageQueryLod.
    std::string emit_float_log2(const std::string& x);
    // Bounded 32-bit float exp2 (range-reduced IEEE exponent + polynomial).
    std::string exp2_expr(const std::string& x);
    // Extended GLSL.std.450 binary32 math helpers evaluated in portable LLVM
    // IR.  All results are ordinary float expressions using only AISA FPU,
    // integer, and comparison operations.
    std::string emit_float_exp2_safe(const std::string& x);
    std::string emit_float_exp(const std::string& x);
    std::string emit_float_log(const std::string& x);
    std::string emit_float_sincos(const std::string& x, bool cosine);
    std::string emit_float_atan(const std::string& x);
    std::string emit_float_atan2(const std::string& y, const std::string& x);
    void emit_modf_f32(const std::string& x, std::string* frac,
                       std::string* intpart);
    void emit_frexp_f32(const std::string& x, std::string* sig,
                        std::string* exp_i32);
    std::string emit_ldexp_f32(const std::string& x,
                               const std::string& exp_i32);
    // Emit a helper-invocation state query at the current insertion point.
    // `helper_state_ptr_` is the per-invocation alloca in the entry function,
    // or the hidden pointer argument of an inlined helper function.
    std::string helper_state_query();
    // Guard a side-effecting operation so a demoted invocation performs no
    // memory/output side effect (SPV_EXT_demote_to_helper_invocation).  The
    // diamond is ordinary LLVM structured control flow and lowers through
    // AISA BSSY/BSYNC on both the host and RTL backends.
    void helper_guard_begin(std::string* skip_label,
                            std::string* do_label,
                            std::string* merge_label);
    void helper_guard_end(const std::string& skip_label,
                          const std::string& merge_label);

    bool emit_temp(const std::string& ty, const std::string& expr,
                   bool uniform, Emitted* out);
    bool emit_value(uint32_t id, const std::string& ty,
                    const std::string& expr, bool uniform, Emitted* out);

    // ----- preparation -----------------------------------------------------
    bool prepare(std::string* error);

    bool resolve_coop_types(std::string* error);

    bool assign_bindings(std::string* error);

    // Recursively detect 16-bit scalar components in a type.  `want_int` and
    // `want_float` select integer/float components; the combined helper is
    // used to reject 16-bit builtins, matrices, arrays and output-block
    // members loudly in the bounded StorageInputOutput16 graphics subset.
    bool type_contains_16bit_kind(uint32_t type_id, bool want_int,
                                  bool want_float,
                                  int depth = 0) const;
    bool type_contains_16bit(uint32_t type_id, int depth = 0) const;

    // Recursively detect an 8-bit integer scalar anywhere in a type.  Vulkan
    // VUID-RuntimeSpirv-None-10980 forbids objects containing 8-bit integer
    // elements in the Input and Output storage classes, so any such stage
    // interface variable is rejected before per-kind stage registration.
    bool type_contains_8bit(uint32_t type_id, int depth = 0) const;

    // Full arithmetic on 16-bit values requires the Int16/Float16
    // capabilities; the 16-bit storage capabilities without those only allow
    // memory interface loads/stores and width-only conversions.
    bool require_full_16bit_cap(uint32_t type_id, const char* what,
                                std::string* error) const;

    // Parse a location-decorated graphics varying type.  The 32-bit scalar
    // and vec1..4 forms keep the legacy ABI; with allow16 the Vulkan 1.1
    // StorageInputOutput16 scalar/vec2..4 float16/int16/uint16 forms are
    // accepted (requiring the capability).  Matrices, arrays and structs are
    // always rejected, with a specific 16-bit diagnostic when relevant.
    bool classify_stage_varying(const Type* pt, const std::string& what,
                                const std::string& label, bool allow16,
                                const std::string& reject16_msg,
                                StageScalar* scalar, uint32_t* components,
                                std::string* error);

    bool stage_is_int(const Type* pt) const;

    bool is_32bit_int(const Type* pt) const;

    // gl_SampleMask/gl_SampleMaskIn are declared as a one-element array of
    // 32-bit int in GLSL; accept a scalar as a bounded convenience.
    bool is_sample_mask_type(const Type* pt) const;

    // Validate a BuiltIn ClipDistance/CullDistance output declaration (an
    // array of 1..8 32-bit floats) and record its variable/member identity.
    bool register_clip_cull_output(bool is_clip, uint32_t id, bool is_member,
                                   uint32_t member_idx, const Type* pt,
                                   const std::string& label,
                                   std::string* error);

    // True when any OpStore in the module targets the standalone builtin
    // variable or a pointer derived from its struct member.
    bool builtin_output_written(bool is_member, uint32_t var_id,
                                uint32_t member_idx) const;

    bool prepare_input(uint32_t id, uint32_t type_id, const Type* pt,
                       const Decoration* dec, const std::string& label,
                       std::string* error);

    bool prepare_output(uint32_t id, const Variable& v, uint32_t vt_pointee,
                        const Type* pt, const Decoration* dec,
                        const std::string& label, std::string* error);

    // Register one location-varying (recursively expanding a location array
    // of scalar/vector elements).  Used by standalone variables and interface
    // block members.
    bool register_stage_input_varying(uint32_t location, const Type* pt,
                                      bool flat, bool noperspective,
                                      bool centroid, bool sample,
                                      const std::string& label,
                                      std::string* error);
    bool register_stage_output_varying(uint32_t location, const Type* pt,
                                       bool has_index, uint32_t index,
                                       const std::string& label,
                                       std::string* error,
                                       bool has_component = false,
                                       uint32_t component = 0);

    bool finalize_graphics(std::string* error);

    // ----- LLVM IR emission ------------------------------------------------
    // ----- function signatures (helper functions are inlined by `opt`) ----
    // Scalar members of a vector/matrix signature, or 1 for a scalar and 0
    // for void.  Matrix columns are flattened column-major.
    uint32_t value_scalars(const Type* t) const;
    // True for aggregate types that are structurally present but have no
    // scalar leaves (an empty struct, or arrays/structs composed only of
    // empty structs).  Such values are legal SPIR-V zero-sized aggregates.
    bool is_empty_aggregate_type(uint32_t type_id) const;

    const Type* scalar_of(const Type* t) const;

    // Flatten a (possibly nested) aggregate SPIR-V type into its leaf scalar
    // type ids in declaration order, and flatten an aggregate Emitted value
    // into matching scalar components.  Used by struct/array composite ops
    // and whole-aggregate Function/Private slot allocation.
    bool leaf_scalar_types(uint32_t type_id, std::vector<uint32_t>* out,
                           std::string* error) const;
    bool flatten_emitted_scalars(const Emitted& v,
                                 std::vector<Emitted>* out,
                                 std::string* error) const;
    // Validate the SPV_EXT_replicated_composites Result Type / Value type
    // relationship: Result Type must be a non-empty homogeneous composite
    // (Vector, Matrix, Array or Struct whose top-level constituents all have
    // exactly the same type id as Value) and the expansion must remain within
    // the bounded 4096 scalar-component compiler limit.
    bool replicated_composite_constituents(uint32_t result_type_id,
                                           uint32_t value_type_id,
                                           uint32_t* constituents,
                                           const char* what,
                                           std::string* error) const;
    // Validate every parsed replicated-composite constant after array lengths
    // are resolved (operand bounds, definition order, constant class, value
    // type identity, duplicate result ids).
    bool validate_replicated_composites(std::string* error);
    bool build_aggregate_view(uint32_t type_id,
                              const std::vector<Emitted>& flat, size_t offset,
                              bool uniform, Emitted* out,
                              std::string* error) const;
    bool materialize_zero_value(uint32_t type_id, Emitted* out,
                                std::string* error);

    // LLVM type used for a by-value helper-function parameter or return.
    // Scalars keep their promoted type; vectors and matrices become a literal
    // struct of scalars.  AlwaysInliner + instcombine remove the packaging.
    bool signature_type(const Type* t, std::string* out, std::string* error);

    bool emit_function(const Function& f, bool entry, std::string* error);

    // Materialise helper-function parameters as the scalarised SSA values the
    // rest of the front-end uses.
    bool bind_parameters(const Function& f,
                         const std::vector<std::string>& param_tys,
                         std::string* error);

    bool emit(std::string* error);

    // Emit the workgroup-memory zero-initialization prologue required by
    // shaderZeroInitializeWorkgroupMemory for Workgroup variables carrying an
    // OpConstantNull initializer.  Every invocation walks disjoint 4-byte
    // words (with a bounded tail for sub-word-sized allocations), then the
    // whole workgroup synchronizes at a barrier before user code starts.  The
    // stores/barrier execute through the ordinary AISA LDS/STS path on both
    // RefBackend and the RTL SimBackend.
    bool emit_workgroup_zero_init(uint32_t first_bb_id, std::string* error);

    // Flatten a constant aggregate (private/function array or vector) into
    // scalar Emitted values for scalarised slot initialization.
    bool flatten_constant_scalars(uint32_t id, std::vector<Emitted>* out,
                                  std::string* error);

    bool init_scalar_slots(const std::vector<std::string>& slots,
                           const std::vector<std::string>& slot_tys,
                           uint32_t initializer, std::string* error);

    // Function-storage prologue.  Scalars use a single alloca; vectors and
    // matrices become one alloca per scalar element so mem2reg can promote
    // them (LLVM's mem2reg does not promote aggregate allocas).
    bool emit_function_prologue(const Function& f, bool entry,
                                std::string* error);

    static std::string zero_literal(const std::string& ty);

    static bool produces_result(uint16_t op);

    // A phi may textually precede the value defined on its backedge.  When
    // such a value is later emitted under an internal %g name, give it the
    // canonical %v<id> name the phi already references.
    bool alias_forward_result(uint32_t id, std::string* error);

    uint32_t alloc_coop_tile();

    // ----- operands and constants -----------------------------------------
    // Format a float as an LLVM textual constant.  LLVM 18 requires the
    // decimal to round-trip to the exact binary32 value, so print enough
    // digits (%.9e is insufficient for values such as 1/255) and make sure
    // the result reads as a floating constant ("1" would be an integer
    // literal).
    static std::string float_literal_bits(uint32_t bits);

    bool operand(uint32_t id, Emitted* out, std::string* error);

    // ----- pointer chasing -------------------------------------------------
    void ensure_base(Ptr* p);

    void flush_ptr(Ptr* p);

    bool append_dynamic_index(Ptr* p, uint32_t index_id,
                              uint32_t stride, std::string* error);

    bool append_pointer_leaf_types(uint32_t type_id,
                                   std::vector<uint32_t>* types, int depth,
                                   std::string* error) const;

    // Allocate one scalar alloca per canonical pointer component for every
    // pointer leaf of a Function/Private aggregate variable.  Loads of a
    // dynamically indexed leaf select among these scalar slots (so `opt`
    // promotes every alloca to SSA and no raw alloca reaches the AISA
    // backend); stores update the selected leaf with predicated selects.
    bool setup_pointer_aggregate_var(uint32_t aggregate_type_id,
                                     const std::string& base, Ptr* p,
                                     std::string* error);

    bool push_dynamic_term(Ptr* p, uint32_t index_id, uint32_t stride,
                           uint32_t count, std::string* error);

    // Allocate the scalar LLVM slots backing a Function/Private pointer
    // storage variable whose pointee is a bounded variable-pointer type.
    bool setup_pointer_var(const Type* pv, const std::string& base,
                           Ptr* p, std::string* error);

    // Store canonical pointer-value components into the scalar slots backing
    // a Function/Private pointer variable.
    bool store_pointer_var_slots(const Ptr& p, const std::string& addr,
                                 const std::string& base,
                                 const std::string& end,
                                 const std::string& wg, std::string* error);

    bool pointer_leaf_needs(const Ptr& p, size_t* need,
                            std::string* error) const;

    bool load_pointer_leaf_components(const Ptr& p, std::string* addr,
                                      std::string* base, std::string* end,
                                      std::string* wg, std::string* error);

    bool store_pointer_leaf_components(const Ptr& p, const std::string& addr,
                                       const std::string& base,
                                       const std::string& end,
                                       const std::string& wg,
                                       std::string* error);

    // Materialise the canonical scalar value representation of an SSA pointer
    // value.  StorageBuffer pointers carry a 64-bit address and (under robust
    // buffer access) the [base,end) descriptor window; Workgroup pointers carry
    // a 32-bit shared-memory offset; PhysicalStorageBuffer pointers carry the
    // 64-bit BDA address.
    bool materialize_pointer_address(Ptr* p, std::string* error);

    bool materialize_pointer_value(uint32_t id, Ptr* p, std::string* error);

    bool pointer_value_components(uint32_t id, uint32_t ptr_type_id,
                                  std::string* addr, std::string* base,
                                  std::string* end, std::string* wg,
                                  std::string* error);

    bool pointer_address_component(uint32_t id, uint32_t ptr_type_id,
                                   std::string* addr, std::string* error);

    bool pointer_from_components(uint32_t ptr_type_id, const std::string& addr,
                                 const std::string& base,
                                 const std::string& end,
                                 const std::string& wg, Ptr* out,
                                 std::string* error);

    std::string pointer_component_name(uint32_t id, const char* suffix);

    std::string pointer_component_type(uint32_t ptr_type_id,
                                       const char* suffix);

    bool pointer_operand_i64(uint32_t id, std::string* out,
                             Ptr* space_out, std::string* error);

    bool array_length(const Insn& ins, std::string* error);

    // Access-chain indexing into a Function/Private variable of aggregate
    // type containing pointer values.  Constant indexes resolve to one leaf
    // slot; dynamic array indexes produce a leaf index SSA consumed by the
    // pointer-leaf load/store select chains.
    bool pointer_aggregate_access_chain(const Insn& ins, const Ptr& root,
                                        std::string* error);

    bool access_chain(const Insn& ins, std::string* error,
                      bool ptr_chain = false);

    // Generic PhysicalStorageBuffer pointer arithmetic and pointer-graph
    // operations (S6.3).  OpPtrAccessChain adds Element * sizeof(T) to the
    // 64-bit address before applying any remaining access-chain indices.
    bool ptr_access_chain(const Insn& ins, std::string* error);

    bool pointer_address_text(uint32_t id, std::string* addr, Ptr* out,
                              std::string* error);

    bool ptr_compare(const Insn& ins, bool equal, std::string* error);

    bool ptr_diff(const Insn& ins, std::string* error);

    // ----- builtins --------------------------------------------------------
    bool builtin_fn(uint32_t builtin, uint32_t component, std::string* fn,
                    std::string* error);

    // ----- loads and stores ------------------------------------------------
    // Load one scalar from a Function-storage aggregate slot (an alloca that
    // mem2reg will promote).
    bool load_slot(const Ptr& p, uint32_t flat, uint32_t type_id,
                   Emitted* out, std::string* error);

    bool store_slot(const Ptr& p, uint32_t flat, uint32_t type_id,
                    const Emitted& v, std::string* error);

    bool load_matrix(const Ptr& p, uint32_t type_id, Emitted* out,
                     std::string* error);
    // Typed aggregate load/store used by whole-struct loads, OpCopyMemory and
    // flattened struct constants.  Scalar/vector/matrix/array/struct values
    // are decomposed into scalar components at their memory offsets.
    bool load_typed_value(const Ptr& p, uint32_t type_id, Emitted* out,
                          std::string* error);
    bool store_typed_value(const Ptr& p, uint32_t type_id, const Emitted& v,
                           size_t* comp_index, std::string* error);
    bool copy_memory(const Insn& ins, std::string* error);

    // Aggregate-value helpers shared by OpLoad/OpStore/OpCopyMemory and
    // graphics output initialization.  Array/struct values are flattened to
    // scalar Emitted components in declaration order; each component retains
    // its own promoted LLVM type.
    void append_flat_scalar_types(uint32_t type_id,
                                  std::vector<uint32_t>* out) const;
    bool validate_emitted_comps(uint32_t type_id,
                                const std::vector<Emitted>& comps,
                                std::string* error) const;
    bool build_aggregate_emitted(uint32_t type_id,
                                 const std::vector<Emitted>& comps,
                                 Emitted* out, std::string* error) const;
    void flatten_emitted_comps(const Emitted& v,
                               std::vector<Emitted>* out) const;
    bool flatten_emitted_for_type(const Emitted& v, uint32_t type_id,
                                  std::vector<Emitted>* out,
                                  std::string* error) const;
    bool load_ptr_value(const Ptr& p, uint32_t type_id, Emitted* out,
                        std::string* error);
    bool store_ptr_value(const Ptr& p, uint32_t type_id, const Emitted& v,
                         std::string* error);
    bool descend_aggregate_member(const Ptr& p, uint32_t struct_type_id,
                                  uint32_t member, Ptr* out,
                                  std::string* error) const;
    Ptr descend_aggregate_array(const Ptr& p, uint32_t array_type_id,
                                uint32_t index, std::string* error) const;
    uint32_t location_span(uint32_t type_id) const;

    // ----- PhysicalStorageBuffer (VK_KHR_buffer_device_address) ----------
    // OpConvertUToPtr turns a 64-bit device address into a shader pointer.
    // The LLVM IR carries that as inttoptr -> opaque ptr; the AISA backend
    // represents a global pointer as the (lo,hi) address pair, so the full
    // 64-bit address survives into LDG/STG and IMAD.WIDE address arithmetic.
    // GL_EXT_buffer_reference_uvec2 represents a physical pointer as its two
    // 32-bit words (x = low, y = high) through OpBitcast / OpConvert*.
    bool is_uvec2_type(const Type* t) const;

    bool convert_u_to_ptr(const Insn& ins, std::string* error);

    bool convert_ptr_to_u(const Insn& ins, std::string* error);

    // ----- subgroup helpers -------------------------------------------------
    static bool is_subgroup_mask_builtin(uint32_t b);

    // Wave32 subgroup local invocation id (0..31).  Explicitly masking the
    // raw lane-id intrinsic lets LLVM prove the range for shifts and switches
    // (e.g. gl_SubgroupInvocationID / 32 is always 0).
    std::string subgroup_local_id_expr();

    bool subgroup_mask_component(uint32_t builtin, uint32_t comp,
                                 Emitted* out, std::string* error);

    bool subgroup_bool_bits(const Emitted& v, Emitted* out,
                            std::string* error);

    bool subgroup_value_bits_typed(const Emitted& v, const Type* t,
                                   Emitted* out, std::string* error);

    bool subgroup_value_bits(const Emitted& v, Emitted* out,
                             std::string* error);

    bool subgroup_bits_to_type(const Emitted& bits, const Type* rt,
                               Emitted* out, std::string* error);

    static bool subgroup_is_i64(const Type* t);
    static bool subgroup_is_f16(const Type* t);

    // Subgroup half conversion uses the exact integer-ALU binary16<->binary32
    // expansion shared with graphics stage I/O instead of the legacy
    // @aurora.f16_to_f32/@aurora.f32_to_f16 intrinsics (F2F.F32/F2F.F16),
    // which the RTL FPU does not implement.  This keeps compute subgroup
    // float16 operations executable on both RefBackend and RTL.
    std::string subgroup_f16_to_f32(const std::string& i16_text);
    std::string subgroup_f32_to_f16(const std::string& f32_text);

    // Split an i64 SSA value into its two 32-bit halves, run the existing
    // 32-bit subgroup shuffle primitive on each half, and reassemble.
    bool subgroup_shuffle_i64(const Emitted& value, const std::string& amount,
                              int mode, Emitted* out, std::string* error);

    bool subgroup_broadcast_first_i64(const Emitted& value, Emitted* out,
                                      std::string* error);

    bool subgroup_scalar_i32(const Emitted& v, const char* what,
                             std::string* text, std::string* error);

    bool subgroup_shuffle_scalar(const Type* rt, const Emitted& value,
                                 const std::string& amount, int mode,
                                 Emitted* out, std::string* error);

    bool subgroup_broadcast_first_scalar(const Type* rt, const Emitted& value,
                                         Emitted* out, std::string* error);

    bool subgroup_reduce_scalar(uint16_t op, const Type* elem_rt,
                                const Emitted& value, int group,
                                Emitted* out, std::string* error);

    bool subgroup_insn(const Insn& ins, std::string* error);

    bool load(const Insn& ins, std::string* error);

    bool load_push_scalar(uint32_t type_id, int64_t offset, Emitted* out,
                          std::string* error);

    bool select_emitted_value(const std::string& cond, const Emitted& a,
                              const Emitted& b, Emitted* out,
                              std::string* error);

    // Load a scalar/vector/matrix from a PushConstant pointer at a constant
    // byte offset.  Used both by direct loads and by the bounded expansion of
    // dynamically indexed push constants (AISA LDC offsets are immediate).
    bool load_push_value(const Ptr& p, uint32_t type_id, int64_t offset,
                         Emitted* out, std::string* error);

    // Load a scalar from a Vulkan inline uniform block's constant-bank data.
    // `off` is relative to the block start; the block capacity is the
    // layout's descriptorCount in bytes.  Only constant-indexed reads are
    // possible because AISA LDC carries an immediate constant-bank offset.
    bool load_inline_scalar(uint32_t type_id, const Ptr& p, int64_t off,
                            Emitted* out, std::string* error);

    // Effective robust-buffer policy for a SPIR-V buffer storage class.
    // StorageUniform selects the uniform-buffer policy under
    // VK_EXT_pipeline_robustness overrides; all other buffer classes use the
    // storage-buffer policy (or the legacy device-wide flags when no
    // per-pipeline override is active).
    bool robust_buffer_access_for(uint32_t storage) const;
    bool robust_buffer_access2_for(uint32_t storage) const;

    // G5.4 robust buffer access: select a valid scratch pointer when the
    // descriptor-relative byte range [offset, offset + size) is outside the
    // descriptor range (or the descriptor is null).  Loads select the
    // zero-filled load scratch; stores/atomics select the discard scratch.
    bool robust_guard_ptr(const Ptr& q, uint32_t size, bool store,
                          std::string* out_ptr, std::string* out_ok);

    bool load_scalar(const Ptr& p, uint32_t type_id, Emitted* out,
                     std::string* error);

    bool store(const Insn& ins, std::string* error);

    bool store_scalar(const Ptr& p, uint32_t type_id, const Emitted& v,
                      std::string* error);
    bool store_packed_half_pair(const Ptr& p, const Emitted& lo,
                                const Emitted& hi, std::string* error);

    bool store_aggregate_flat(const Ptr& p, uint32_t type_id,
                              const std::vector<Emitted>& flat, size_t* pos,
                              uint32_t matrix_stride, bool matrix_row_major,
                              std::string* error);

    bool load_aggregate_flat(const Ptr& p, uint32_t type_id,
                             uint32_t matrix_stride, bool matrix_row_major,
                             std::vector<Emitted>* out, std::string* error);

    // ----- memory barriers / ordering -------------------------------------
    // SPIR-V memory-barrier scopes map onto the AISA MEMBAR scope bits and the
    // acquire/release/acquire-release/SC order bits.  The default RTL profile
    // conservatively lowers every legal MEMBAR scope to its GPU handshake;
    // the opt-in weak-memory profile implements the local CTA ordering point
    // and real per-order fence bits (docs/03 §3.4b).  Volatile/MakeAvailable/
    // MakeVisible and QueueFamily scopes are rejected loudly.
    bool barrier_scope(uint32_t scope, uint32_t* aisa_scope,
                       std::string* error);

    bool barrier_semantics(uint32_t sem, uint32_t* order,
                           bool* emit_fence, std::string* error);

    bool barrier_insn(const Insn& ins, std::string* error);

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
    bool atomic_extra(const Insn& ins, std::string* error);

    bool atomic(const Insn& ins, std::string* error);

    // Scalar float32 atomics (VK_EXT_shader_atomic_float / float2):
    // OpAtomicFAddEXT / FMinEXT / FMaxEXT lower through a 32-bit integer
    // CAS loop helper using the existing @aurora.atomic_i32 ATOM path;
    // float OpAtomicExchange maps to selector EXCH and float load/store map
    // to the existing guarded load/store paths.  Only scalar binary32 on
    // storage buffer, Workgroup and R32_SFLOAT image/buffer texels is
    // accepted; float16/float64/vector/sparse forms fail loudly.
    bool atomic_float(const Insn& ins, std::string* error);
    void note_float32_atomic_use(uint16_t op, const Ptr& p);
    std::string make_fatomic_image_helper(uint16_t op, const Ptr& p);

    // ----- 64-bit bitfield / bit-manipulation / extended arithmetic --------
    bool bitfield_insn(const Insn& ins, std::string* error);

    bool bit_ops(const Insn& ins, std::string* error);

    bool extended_arith(const Insn& ins, std::string* error);

    // ----- arithmetic ------------------------------------------------------
    bool binary(const Insn& ins, std::string* error);

    // Resolve the d/dx or d/dy gradient text of a scalar value.  A direct
    // fragment-input load is turned into a derivative-area load (and marks the
    // location for the pipeline metadata); propagated expressions are used
    // as-is.  False means the value has no known gradient.
    bool value_derivative(const Emitted& e, bool ddy, std::string* out,
                          std::string* error);

    bool binary_scalar(uint16_t op, uint32_t type_id, const Emitted& a,
                       const Emitted& b, Emitted* out, std::string* error);

    bool comparison(const Insn& ins, std::string* error);

    bool float_class_insn(const Insn& ins, std::string* error);

    bool select(const Insn& ins, std::string* error);

    bool select_scalar(const Emitted& c, const Emitted& a, const Emitted& b,
                       Emitted* out, std::string* error);

    bool convert(const Insn& ins, std::string* error);

    bool bitcast_insn(const Insn& ins, std::string* error);

    // Exact 64-bit integer <-> binary32 conversions emitted as integer
    // bit-manipulation sequences.  This keeps the operation portable across
    // the RefBackend and the RTL SimBackend without relying on the unimplemented
    // F2I64/I2F64 FP words; integer->float rounds to nearest even and
    // float->integer truncates toward zero with the same saturating bounds as
    // the 32-bit conversions (NaN -> 0).
    bool emit_i64_to_f32(const Emitted& a, bool is_signed, Emitted* out,
                         std::string* error);

    bool emit_f32_to_i64(const Emitted& a, bool is_signed, Emitted* out,
                         std::string* error);

    bool convert_scalar(uint16_t op, uint32_t type_id, const Type* src_t,
                        const Emitted& a, bool round_to_zero, Emitted* out,
                        std::string* error, uint32_t source_type_id = 0);

    // ----- composite / dot / cooperative matrix ---------------------------
    bool composite_construct(const Insn& ins, std::string* error);
    bool composite_construct_replicate(const Insn& ins,
                                       std::string* error);

    bool composite_extract(const Insn& ins, std::string* error);
    bool composite_insert(const Insn& ins, std::string* error);

    // OpVectorShuffle with constant component selectors.  glslang emits this
    // for swizzles such as `.xyz` and for vector construction from mixed
    // sources; a 0xFFFFFFFF selector is an undefined component and becomes
    // zero (the shader must not branch on it).
    // OpVectorExtractDynamic / OpVectorInsertDynamic: scalarised vectors use
    // a select chain over the components; an out-of-range index leaves the
    // original vector (SPIR-V leaves this undefined).
    bool vector_dynamic_index(const Insn& ins, std::string* error);

    bool vector_shuffle(const Insn& ins, std::string* error);

    bool dot(const Insn& ins, bool signed_a, bool signed_b, bool acc,
             bool saturating, std::string* error);

    bool coop_length(const Insn& ins, std::string* error);

    bool coop_pointer(const Ptr& p, uint32_t comp_width, int64_t* base,
                      std::string* dyn, std::string* slot, uint32_t* ebytes,
                      std::string* error);

    bool coop_load(const Insn& ins, std::string* error);

    bool coop_store(const Insn& ins, std::string* error);

    bool coop_muladd(const Insn& ins, std::string* error);

    // ----- sampled images (class-5 TEX/TLD) --------------------------------
    //
    // The front-end keeps the image/sampler opaque: a loaded sampler2D is
    // just the constant-bank offset of the 48-byte TEX descriptor the ICD
    // fills.  Each vec4 component becomes one `aurora.texture_*` intrinsic
    // call, which the AISA emitter lowers to one TEX/TLD instruction.
    bool image_result_type(uint32_t type_id, const char* what,
                           std::string* error);
    // Sampled-image result type must match the OpTypeImage sampled type
    // exactly: vec4 for sampler2D, uvec4 for usampler2D, ivec4 for
    // isampler2D.  Integer texels are never converted to float.
    bool sampled_result_type(uint32_t type_id, bool is_int, bool is_signed,
                             const char* what, std::string* error);

    bool image_sample(const Insn& ins, bool explicit_lod, std::string* error);

    bool image_sample_dref(const Insn& ins, bool explicit_lod,
                           std::string* error);

    // Bounded OpImageGather / OpImageDrefGather lowering.  Four TLD fetches
    // with compiler-side linear-footprint coordinate math, address wrapping,
    // border synthesis, view swizzle and (for DrefGather) descriptor compare
    // op selection.  Supports 2D and 2D-array sampled images only.
    bool image_gather(const Insn& ins, bool dref, std::string* error);

    // Offset/projection helpers shared by the sampled-image lowering.  The
    // front-end emits only portable LLVM IR / existing @aurora.texture_*
    // intrinsics: the reciprocal keeps projected coordinates and offset
    // normalization free of the RTL-absent FDIV instruction.
    std::string emit_soft_recip(const std::string& x, int iterations = 3);
    bool parse_image_sample_operands(const Insn& ins, size_t mask_pos,
                                     bool explicit_lod, const char* what,
                                     ImageOperandInfo* info,
                                     std::string* error);
    bool validate_image_offset_operand(uint32_t offset_id, uint32_t need_comps,
                                       const char* what,
                                       std::vector<Emitted>* comps,
                                       bool* is_signed, bool* all_zero,
                                       std::string* error);
    bool image_offset_desc_info(const std::string& desc,
                                ImageOffsetDescInfo* out, std::string* error);
    bool image_offset_levels(const ImageOffsetDescInfo& di,
                             const std::string& lq_i, ImageOffsetLevels* out,
                             std::string* error);
    std::string offset_level_dim(const std::string& base_i,
                                 const std::string& level_i);
    std::string offset_normalized_component(const Emitted& c, bool is_signed,
                                            const std::string& dim_i);
    bool projected_derivative(const Emitted& num, const Emitted& q,
                              const std::string& invq, bool ddy,
                              const char* what, std::string* out,
                              std::string* error);
    // Project raw 3D direction-space screen derivatives onto the selected
    // cube face's normalized (s,t) coordinates using the same face table and
    // major-axis tie rules as the TMU contract.  Results are in the order
    // (ds/dx, dt/dx, ds/dy, dt/dy) so the existing TEX.GRAD/TEX.CUBE
    // derivative slots and width/height LOD scaling apply unchanged.
    void cube_face_gradients(const Emitted& coord,
                             const std::string& gxx,
                             const std::string& gxy,
                             const std::string& gxz,
                             const std::string& gyx,
                             const std::string& gyy,
                             const std::string& gyz,
                             std::string* dsdx, std::string* dtdx,
                             std::string* dsdy, std::string* dtdy);
    std::string clamp_sampled_layer(const std::string& layer,
                                    const std::string& desc, bool cube);

    bool image_fetch(const Insn& ins, std::string* error);

    // OpImage extracts the image from a combined sampled image; glslang
    // emits it before OpImageFetch for texelFetch(sampler2D, ...).
    bool image_extract(const Insn& ins, std::string* error);

    // Bounded separate image/sampler support: OpSampledImage combines a
    // loaded single-binding OpTypeImage (separately bound SAMPLED_IMAGE) with
    // a loaded single-binding OpTypeSampler (SAMPLER) into a merged TEX
    // descriptor slot allocated from unused constant-bank TEX table indices.
    bool sampled_image_combine(const Insn& ins, std::string* error);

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
                              std::string* error);

    bool storage_image_coord(const Emitted& coord, bool texel_buffer,
                             bool one_d, bool arrayed, bool three_d,
                             Emitted* out, std::string* error);

    // Exact IEEE binary16 <-> binary32 conversions through integer ALU
    // operations (no F2F.F16/F2F.F32 instruction: the RTL build has no FP16
    // conversion unit, so conversions must execute the same integer words on
    // both backends).  Implemented in storage16.cpp.
    std::string storage_f16_to_f32_bits(const std::string& h);
    std::string storage_f32_to_f16_bits(const std::string& fbits,
                                        bool round_to_zero = false);

    // f16<->f32 conversion value helpers.  Compute shaders keep the legacy
    // @aurora.f16_to_f32 / @aurora.f32_to_f16 intrinsics (which lower to the
    // F2F.F16/F2F.F32 instruction pair), while graphics shaders expand the
    // exact same round-to-nearest-even conversion as integer ALU operations
    // (the RTL build has no FP16 conversion unit), so real RTL vertex and
    // fragment shaders execute 16-bit stage I/O exactly like RefBackend.
    std::string f16_to_f32_value(const std::string& i16_text);
    std::string f32_to_f16_value(const std::string& f32_text,
                                 bool round_to_zero = false);

    bool storage_r32_int_result_type(uint32_t type_id, bool is_signed,
                                     const char* what, std::string* error);

    bool storage_rgba8_int_result_type(uint32_t type_id, bool is_signed,
                                       const char* what,
                                       std::string* error);

    bool storage_narrow_int_result_type(uint32_t type_id, bool is_signed,
                                        const char* what, std::string* error);

    bool image_read_storage(const Insn& ins, std::string* error);

    bool image_texel_pointer(const Insn& ins, std::string* error);

    bool image_write_storage(const Insn& ins, std::string* error);

    // OpImageQuerySizeLod / OpImageQueryLevels on a combined sampled image.
    // The descriptor carries the runtime dimensions in the constant bank; the
    // backend lowers the width/height/mip-count intrinsics to immediate-offset
    // LDC reads from the bound descriptor slot (static binding indices only).
    bool image_query_sampled(const Insn& ins, bool levels,
                             std::string* error);

    // OpImageQueryLod: fragment-only (supported subset) implicit LOD query.
    // Returns vec2(clamped accessed mip level, unclamped LOD) using the
    // fragment-input derivatives and the descriptor's sampler clamp/bias.
    bool image_query_lod(const Insn& ins, std::string* error);

    // OpImageQuerySamples: storage images are 1x; sampled 1x images are
    // statically 1 and sampler2DMS loads the sample count from the high 16
    // bits of the TEX descriptor MIP_COUNT word.
    bool image_query_samples(const Insn& ins, std::string* error);

    bool image_query_size_storage(const Insn& ins, std::string* error);

    // OpVectorTimesScalar: GLSL `vec * float`, needed by texture-coordinate
    // expressions such as vUV * 3.0 - 1.0.
    bool vector_times_scalar(const Insn& ins, std::string* error);

    // ----- matrix arithmetic ----------------------------------------------
    // SPIR-V matrices are column-major: `comps[c*rows + r]` is column c,
    // row r.  All operations scalarise to fmul/fadd SSA; the AISA backend
    // then sees plain float arithmetic (no matrix instruction exists).
    bool matrix_math(const Insn& ins, std::string* error);

    // OpDot: GLSL `dot()` inside helper functions and shader bodies.
    bool dot_product(const Insn& ins, std::string* error);

    // Materialise the pointer components returned by an inlined helper.
    // The call's LLVM return value is unpacked according to the canonical
    // pointer-return ABI in pointer_values.hpp.
    bool bind_pointer_return_value(uint32_t result_type_id, uint32_t result_id,
                                   const std::string& value_name,
                                   std::string* error);

    // OpFunctionCall.  The callee stays a real LLVM function here; `opt`'s
    // AlwaysInliner expands every helper into @main before the AISA backend,
    // which has no call/return instruction.  Vectors and matrices cross the
    // signature as scalar structs.
    bool function_call(const Insn& ins, std::string* error);

    // Pointer argument to an LLVM helper.  glslang passes function parameters
    // as pointers into Function storage.  Scalars already have one alloca;
    // vectors/matrices are stored scalar-wise, so they are packed into a
    // fresh contiguous alloca that SROA removes after inlining.
    bool pointer_argument(uint32_t ptr_id, const Type* ptr_type,
                          uint32_t call_id, uint32_t arg_index,
                          std::string* out, std::string* error);

    // Package a scalarised Emitted value into the LLVM type used by a helper
    // signature (scalar passthrough, or an insertvalue struct).
    bool pack_value(const Type* t, const Emitted& v, std::string* text,
                    std::string* error);

    // Vector-wide and matrix GLSL.std.450 operations (length/distance/cross/
    // normalize/faceforward/reflect/refract and square-matrix determinant/
    // inverse).  These need whole-operand access rather than the componentwise
    // scalariser used for ordinary unary/binary extended instructions.
    bool glsl_vector_op(uint32_t op, uint32_t result_type,
                        const std::vector<Emitted>& args, uint32_t result_id,
                        std::string* error);

    // Bounded GLSL.std.450 pack/unpack family (2x16 and 4x8 snorm/unorm,
    // plus half2x16).  Every step lowers to existing AISA integer/FP
    // operations and the existing f16 conversion intrinsics.
    bool glsl_pack_unpack(uint32_t op, uint32_t result_type,
                          const std::vector<Emitted>& args, uint32_t result_id,
                          std::string* error);

    bool glsl_scalar(uint32_t op, uint32_t type_id,
                     const std::vector<Emitted>& a, Emitted* out,
                     std::string* error, const Type* type_override = nullptr);

    bool glsl_ext_inst(const Insn& ins, std::string* error);

    // InterpolateAtOffset / InterpolateAtSample / InterpolateAtCentroid:
    // evaluates a float interpolant at an explicit fragment-local position
    // from the anchor value and the rasterizer derivative plane.
    bool interpolation_ext_inst(const Insn& ins, uint32_t op,
                                uint32_t result_type, uint32_t result_id,
                                std::string* error);

    bool lower_switch(const Insn& ins, std::string* error);

    // ----- G6.2d fragment derivatives --------------------------------------
    // OpDPdx/OpDPdy/OpFwidth (and the Fine/Coarse forms) read the ddx/ddy
    // staging words the rasterizer writes for each interpolated varying. The
    // operand must be a direct fragment-input value (a load, possibly of a
    // vector component); anything else fails loudly instead of silently
    // producing a fabricated gradient. Flat inputs are rejected because this
    // increment has no interpolated gradient for them.
    bool derivative_load(uint32_t loc, uint32_t comp, bool ddy, Emitted* out,
                         std::string* error);

    bool derivative_insn(const Insn& ins, std::string* error);

    // ----- pointer comparisons / differences ------------------------------
    bool pointer_compare(const Insn& ins, std::string* error);

    // ----- instruction dispatch -------------------------------------------
    // Demoted helper invocations must not have memory side effects (stores,
    // atomics and image writes).  Wrap only the externally visible effects;
    // private/function locals and stage output staging remain available so
    // control flow and the ROP discard-status word keep working.
    bool guarded_store(const Insn& ins, std::string* error);
    bool guarded_image_write(const Insn& ins, std::string* error);
    bool guarded_atomic(const Insn& ins, bool via_extra, std::string* error);

    bool lower_insn(const Insn& ins, std::string* error);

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
    // SPIR-V 1.0 decoration groups are expanded after parsing: raw module
    // decoration records in order, plus the set of OpDecorationGroup ids.
    struct RawDecoration {
        uint16_t op = 0;
        std::vector<uint32_t> args;
    };
    std::vector<RawDecoration> raw_decorations_;
    std::set<uint32_t> decoration_groups_;
    std::map<uint32_t, std::vector<RawDecoration>> group_decorations_;
    bool apply_decorations(std::string* error);
    bool uses_bda_ = false;
    bool uses_int64_buffer_atomics_ = false;
    bool uses_int64_shared_atomics_ = false;
    bool uses_vulkan_memory_model_ = false;
    bool has_vp_sb_cap_ = false;
    bool has_vp_cap_ = false;
    bool uses_vp_sb_ = false;
    bool uses_vp_ = false;
    bool uses_logical_pointer_values_ = false;
    std::map<uint32_t, Variable> variables_;
    std::map<uint32_t, std::string> names_;
    std::map<uint32_t, uint32_t> input_builtins_;
    std::map<uint32_t, std::string> ext_imports_;
    // Result ids of ignored non-semantic OpExtInst instructions.  They
    // have no semantic value; using one in a semantic instruction is rejected.
    std::set<uint32_t> non_semantic_result_ids_;
    // Parsed non-semantic extended instructions (OpExtInst and
    // OpExtInstWithForwardRefsKHR), dropped from the semantic IR but validated
    // after module parsing so forward references can be resolved against all
    // result ids in the module.
    struct NonSemanticExtInstRecord {
        uint32_t word_index = 0;
        uint32_t result_type = 0;
        uint32_t result_id = 0;
        uint32_t set_id = 0;
        uint32_t ext_opcode = 0;
        std::vector<uint32_t> operands;
        bool forward_refs = false;
    };
    std::vector<NonSemanticExtInstRecord> non_semantic_records_;
    // Result id -> word index of its first defining instruction; duplicate ids
    // are recorded separately so non-semantic validation can reject them.
    std::map<uint32_t, uint32_t> defined_at_;
    std::set<uint32_t> duplicate_defined_ids_;
    uint32_t current_word_index_ = 0;
    bool validate_non_semantic_ext_insts(std::string* error);
    std::map<uint32_t, uint32_t> buffer_slots_;
    std::map<uint32_t, uint32_t> descriptor_counts_;
    std::map<uint32_t, uint32_t> storage_slots_;
    std::map<uint32_t, aurora::BindingSlot::StorageFormat> storage_formats_;
    std::map<uint32_t, uint32_t> texel_slots_;
    std::map<uint32_t, bool> texel_uniform_;
    std::map<uint32_t, uint32_t> texture_slots_;
    // Bounded separate sampler binding: (set, binding) and descriptor slot
    // keyed by the sparingly-used UniformConstant sampler variable id.
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> sampler_slots_;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> descriptor_binding_keys_;
    // TEX descriptor table slot indices already occupied by this shader's
    // sampled-image/input-attachment bindings or reserved by the pipeline
    // layout.  Merged OpSampledImage descriptors allocate free indices only.
    uint32_t pair_reserved_tex_slots_ = 0;
    std::map<std::pair<uint64_t, uint64_t>, uint32_t> pair_tex_slots_;
    std::vector<aurora::SampledImagePair> sampled_image_pairs_;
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
    struct EntryPointSpec {
        uint32_t model = 0;
        uint32_t function_id = 0;
        std::string name;
        std::vector<uint32_t> interface_ids;
    };
    struct ExecutionModeSpec {
        uint32_t target = 0;
        uint32_t mode = 0;
        bool is_id = false;
        std::vector<uint32_t> operands;
    };
    std::vector<EntryPointSpec> entry_points_;
    std::map<uint32_t, size_t> entry_point_by_function_;
    std::set<uint32_t> entry_point_function_ids_;
    std::vector<ExecutionModeSpec> execution_modes_;
    bool select_entry_point(std::string* error);
    bool apply_execution_mode(const ExecutionModeSpec& mode,
                              std::string* error);
    void collect_reachable_functions(uint32_t entry_id,
                                     std::set<uint32_t>* out) const;
    std::set<uint32_t> active_variable_ids_;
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

    void note_push_access(int64_t offset, uint32_t bytes);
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
    bool clip_distance_declared_ = false;
    bool clip_distance_is_member_ = false;
    uint32_t clip_distance_var_id_ = 0;
    uint32_t clip_distance_member_idx_ = 0;
    uint32_t clip_distance_count_ = 0;
    bool cull_distance_declared_ = false;
    bool cull_distance_is_member_ = false;
    uint32_t cull_distance_var_id_ = 0;
    uint32_t cull_distance_member_idx_ = 0;
    uint32_t cull_distance_count_ = 0;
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
    // Hidden return-buffer alloca per aggregate-returning OpFunctionCall.
    std::map<uint32_t, std::string> call_ret_slots_;
    bool has_derivatives_ = false;
    bool has_sample_builtins_ = false;
    bool has_point_coord_ = false;
    uint32_t point_coord_offset_ = 0;
    bool uses_interpolate_at_ = false;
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
    bool uses_layer_input_ = false;
    uint32_t layer_input_offset_ = 0;
    bool has_draw_parameters_cap_ = false;
    bool has_device_group_cap_ = false;
    bool uses_shader_draw_parameters_ = false;
    uint32_t spv_version_ = 0;
    bool has_16bit_storage_extension_ = false;
    bool requires_shader_draw_parameters_ = false;
    bool uses_subgroup_rotate_ = false;
    bool uses_subgroup_rotate_clustered_ = false;
    bool uses_subgroup_uniform_control_flow_ = false;
    bool uses_maximal_reconvergence_ = false;
    bool uses_shader_expect_assume_ = false;
    bool uses_shader_expect_assume_extension_ = false;
    bool uses_shader_relaxed_extended_instruction_ = false;
    bool uses_shader_relaxed_extended_instruction_extension_ = false;
    bool uses_non_semantic_info_ = false;
    bool uses_shader_replicated_composites_ = false;
    bool uses_shader_replicated_composites_extension_ = false;
    bool uses_shader_float_controls2_ = false;
    bool uses_shader_float_controls2_extension_ = false;
    // SPV_EXT_shader_stencil_export (VK_EXT_shader_stencil_export).
    bool uses_shader_stencil_export_ = false;
    bool uses_shader_stencil_export_extension_ = false;
    bool stencil_ref_replacing_ = false;
    bool stencil_ref_declared_ = false;
    uint32_t stencil_ref_var_id_ = 0;
    bool has_stencil_ref_ = false;
    uint32_t stencil_ref_offset_ = 0;
    bool uses_fp_fast_math_default_ = false;
    bool uses_signed_zero_inf_nan_preserve_ = false;
    std::set<uint32_t> fp_fast_math_default_types_;
    // Parse-time value id -> result type id map for all constants, variables,
    // parameters and function instructions.  Used to validate FPFastMathMode
    // target/width rules before lowering.
    std::map<uint32_t, uint32_t> parsed_value_types_;
    bool uses_workgroup_memory_explicit_layout_ = false;
    bool uses_workgroup_memory_explicit_layout_extension_ = false;
    bool uses_workgroup_memory_explicit_layout_8bit_access_ = false;
    bool uses_workgroup_memory_explicit_layout_16bit_access_ = false;
    bool uses_workgroup_memory_explicit_layout_scalar_block_layout_ = false;
    bool uses_image_gather_extended_ = false;
    bool uses_clip_distance_ = false;
    bool uses_cull_distance_ = false;
    bool uses_float32_buffer_atomics_ = false;
    bool uses_float32_buffer_atomic_add_ = false;
    bool uses_float32_buffer_atomic_minmax_ = false;
    bool uses_float32_shared_atomics_ = false;
    bool uses_float32_shared_atomic_add_ = false;
    bool uses_float32_shared_atomic_minmax_ = false;
    bool uses_float32_image_atomics_ = false;
    bool uses_float32_image_atomic_add_ = false;
    bool uses_float32_image_atomic_minmax_ = false;
    uint32_t float_atomic_counter_ = 0;
    std::string deferred_functions_;
    bool uses_min_lod_ = false;
    // Core imageCubeArray feature gating: the module declares the SPIR-V
    // ImageCubeArray/SampledCubeArray capability or samples a cube-array
    // view.  Pipeline creation requires imageCubeArray enabled.
    bool uses_image_cube_array_ = false;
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
    bool layer_declared_ = false;
    uint32_t layer_var_id_ = 0;
    bool vertex_layer_output_ = false;
    uint32_t layer_offset_ = 0;
    bool has_clip_distance_ = false;
    uint32_t clip_distance_offset_ = 0;
    bool has_cull_distance_ = false;
    uint32_t cull_distance_offset_ = 0;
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
    std::vector<StageVarying> fragment_outputs_;
    std::map<uint32_t, StageScalar> fragment_output_location_scalar_;
    std::map<uint64_t, uint32_t> fragment_output_component_masks_;
    // Base location of each location-decorated stage variable (including
    // interface blocks and location arrays), keyed by variable result id.
    std::map<uint32_t, uint32_t> stage_var_base_loc_;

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

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
