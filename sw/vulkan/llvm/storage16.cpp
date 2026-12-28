// Vulkan 1.1 16-bit storage capability validation and binary16 conversion IR.
#include "storage16.hpp"

#include <cctype>
#include <set>
#include <sstream>

namespace aurora {
namespace llvm_backend {

namespace {

// SPIR-V capability ids (unified1 grammar).
constexpr uint32_t kCapFloat16 = 9;
constexpr uint32_t kCapInt16 = 22;
constexpr uint32_t kCapStorageBuffer16 = 4433;        // StorageUniformBufferBlock16
constexpr uint32_t kCapStorageUniform16 = 4434;       // StorageUniform16
constexpr uint32_t kCapStoragePushConstant16 = 4435;
constexpr uint32_t kCapStorageInputOutput16 = 4436;

// SPIR-V storage classes.
constexpr uint32_t kStorageInput = 1;
constexpr uint32_t kStorageUniform = 2;
constexpr uint32_t kStorageOutput = 3;
constexpr uint32_t kStorageWorkgroup = 4;
constexpr uint32_t kStoragePrivate = 6;
constexpr uint32_t kStorageFunction = 7;
constexpr uint32_t kStoragePushConstant = 9;
constexpr uint32_t kStorageStorageBuffer = 12;
constexpr uint32_t kStoragePhysicalStorageBuffer = 5349;

const char* storage_class_name(uint32_t sc) {
    switch (sc) {
        case kStorageInput: return "Input";
        case kStorageUniform: return "Uniform";
        case kStorageOutput: return "Output";
        case kStorageWorkgroup: return "Workgroup";
        case kStoragePrivate: return "Private";
        case kStorageFunction: return "Function";
        case kStoragePushConstant: return "PushConstant";
        case kStorageStorageBuffer: return "StorageBuffer";
        case kStoragePhysicalStorageBuffer: return "PhysicalStorageBuffer";
        default: return "unknown";
    }
}

}  // namespace

bool Storage16State::handle_capability(uint32_t cap) {
    switch (cap) {
        case kCapFloat16:
            float16_cap = true;
            return true;
        case kCapInt16:
            int16_cap = true;
            return true;
        case kCapStorageBuffer16:
            storage_buffer_cap = true;
            uses_storage_buffer = true;
            return true;
        case kCapStorageUniform16:
            uniform_storage_cap = true;
            uses_uniform_storage = true;
            return true;
        case kCapStoragePushConstant16:
            push_constant_cap = true;
            uses_push_constant = true;
            return true;
        case kCapStorageInputOutput16:
            input_output_cap = true;
            uses_input_output = true;
            return true;
        default:
            return false;
    }
}

bool Storage16State::any_16bit_storage_cap() const {
    return storage_buffer_cap || uniform_storage_cap || push_constant_cap ||
           input_output_cap;
}

bool Storage16State::allows_16bit_type() const {
    return int16_cap || float16_cap || any_16bit_storage_cap();
}

bool Storage16State::allow_int16_type(std::string* error) const {
    if (allows_16bit_type()) return true;
    *error = "Using a 16-bit integer type requires the Int16 capability or a "
             "16-bit storage capability (StorageBuffer16BitAccess, "
             "UniformAndStorageBuffer16BitAccess, StoragePushConstant16 or "
             "StorageInputOutput16)";
    return false;
}

bool Storage16State::allow_float16_type(std::string* error) const {
    if (allows_16bit_type()) return true;
    *error = "Using a 16-bit float type requires the Float16 capability or a "
             "16-bit storage capability (StorageBuffer16BitAccess, "
             "UniformAndStorageBuffer16BitAccess, StoragePushConstant16 or "
             "StorageInputOutput16)";
    return false;
}

bool Storage16State::validate_variable_storage(uint32_t storage_class,
                                               bool has_int16,
                                               bool has_float16,
                                               uint32_t /*line_var_id*/,
                                               std::string* error) {
    if (!has_int16 && !has_float16) return true;
    const char* sc = storage_class_name(storage_class);
    const bool any16 = has_int16 || has_float16;
    const char* kind = has_int16 && has_float16
                           ? "16-bit integer/float elements"
                           : (has_int16 ? "16-bit integer elements"
                                        : "16-bit float elements");
    // UniformAndStorageBuffer16BitAccess statically implies
    // StorageBuffer16BitAccess in SPIR-V, so either capability allows
    // StorageBuffer variables at compile time.  SPIR-V also permits 16-bit
    // types in any storage class when the full arithmetic capability for the
    // type (Int16 / Float16) is declared; the device feature gate for the
    // storage class is still recorded separately below.
    const bool implied_storage_buffer_cap =
        storage_buffer_cap || uniform_storage_cap;
    const bool full_cap_ok =
        (!has_int16 || int16_cap) && (!has_float16 || float16_cap);
    switch (storage_class) {
        case kStorageStorageBuffer:
        case kStoragePhysicalStorageBuffer:
            if (!implied_storage_buffer_cap && !full_cap_ok) {
                *error = std::string("16-bit elements in the ") + sc +
                         " storage class require the "
                         "StorageBuffer16BitAccess capability";
                return false;
            }
            uses_storage_buffer = true;
            return true;
        case kStorageUniform:
            if (!uniform_storage_cap && !full_cap_ok) {
                *error = "16-bit elements in the Uniform Block storage class "
                         "require the UniformAndStorageBuffer16BitAccess "
                         "capability";
                return false;
            }
            uses_uniform_storage = true;
            return true;
        case kStoragePushConstant:
            if (!push_constant_cap && !full_cap_ok) {
                *error = std::string(kind) +
                         " in the PushConstant storage class require the "
                         "StoragePushConstant16 capability";
                return false;
            }
            uses_push_constant = true;
            return true;
        case kStorageInput:
        case kStorageOutput:
            if (!input_output_cap && !full_cap_ok) {
                *error = std::string(kind) + " in the " + sc +
                         " storage class require the StorageInputOutput16 "
                         "capability";
                return false;
            }
            uses_input_output = true;
            return true;
        case kStoragePrivate:
        case kStorageFunction:
        case kStorageWorkgroup:
            // Without the full arithmetic capability, SPIR-V restricts
            // limited-use 16-bit types to the interface storage classes.
            if (has_int16 && !int16_cap) {
                *error = std::string("16-bit integer elements in the ") + sc +
                         " storage class require the Int16 capability";
                return false;
            }
            if (has_float16 && !float16_cap) {
                *error = std::string("16-bit float elements in the ") + sc +
                         " storage class require the Float16 capability";
                return false;
            }
            return true;
        default:
            if (!any16) return true;
            *error = std::string(kind) + " are not supported in the " + sc +
                     " storage class";
            return false;
    }
}

std::string f16_to_f32_bits_ir(
    const std::string& h,
    const std::function<std::string(const std::string&)>& tmp) {
    // Ordered to keep the SSA live set small (the AISA backend has a 23-GPR
    // SSA budget and the expansion runs after LLVM's register-friendly opt).
    const std::string sign_h = tmp("and i32 " + h + ", 32768");
    const std::string sign = tmp("shl i32 " + sign_h + ", 16");

    // Subnormal normalisation path (mantissa only).
    const std::string mant = tmp("and i32 " + h + ", 1023");
    const std::string lz = tmp("call i32 @aurora.clz(i32 " + mant + ")");
    const std::string sub_exp = tmp("sub i32 134, " + lz);
    const std::string sub_shift = tmp("sub i32 " + lz + ", 8");
    const std::string sub_shifted = tmp("shl i32 " + mant + ", " + sub_shift);
    const std::string sub_mant =
        tmp("and i32 " + sub_shifted + ", 8380416");
    // Normal mantissa path from the same mantissa before it dies.
    const std::string norm_mant = tmp("shl i32 " + mant + ", 13");

    const std::string exp_shift = tmp("lshr i32 " + h + ", 10");
    const std::string exp = tmp("and i32 " + exp_shift + ", 31");
    const std::string is_exp_zero = tmp("icmp eq i32 " + exp + ", 0");
    const std::string is_exp_spec = tmp("icmp eq i32 " + exp + ", 31");
    const std::string norm_exp = tmp("add i32 " + exp + ", 112");

    const std::string mant_field =
        tmp("select i1 " + is_exp_zero + ", i32 " + sub_mant + ", i32 " +
            norm_mant);
    const std::string exp_field0 =
        tmp("select i1 " + is_exp_zero + ", i32 " + sub_exp + ", i32 " +
            norm_exp);
    const std::string exp_field =
        tmp("select i1 " + is_exp_spec + ", i32 255, i32 " + exp_field0);
    const std::string exp_bits = tmp("shl i32 " + exp_field + ", 23");
    const std::string body = tmp("or i32 " + exp_bits + ", " + mant_field);
    const std::string bits = tmp("or i32 " + sign + ", " + body);

    // Recompute the exponent/mantissa fields from `h` for the signed-zero
    // test so neither value has to stay live across the whole conversion.
    const std::string mant2 = tmp("and i32 " + h + ", 1023");
    const std::string mant_zero = tmp("icmp eq i32 " + mant2 + ", 0");
    const std::string exp2_shift = tmp("lshr i32 " + h + ", 10");
    const std::string exp2 = tmp("and i32 " + exp2_shift + ", 31");
    const std::string exp_zero2 = tmp("icmp eq i32 " + exp2 + ", 0");
    const std::string is_signed_zero =
        tmp("and i1 " + exp_zero2 + ", " + mant_zero);
    return tmp("select i1 " + is_signed_zero + ", i32 " + sign + ", i32 " +
               bits);
}

std::string f32_to_f16_bits_ir(
    const std::string& fbits, bool round_to_zero,
    const std::function<std::string(const std::string&)>& tmp) {
    const std::string sign_shift = tmp("lshr i32 " + fbits + ", 16");
    const std::string sign16 = tmp("and i32 " + sign_shift + ", 32768");
    const std::string exp_shift = tmp("lshr i32 " + fbits + ", 23");
    const std::string exp = tmp("and i32 " + exp_shift + ", 255");
    const std::string mant = tmp("and i32 " + fbits + ", 8388607");
    const std::string e = tmp("sub i32 " + exp + ", 112");

    // Normal path.
    const std::string e_shift = tmp("shl i32 " + e + ", 10");
    const std::string mant_hi = tmp("lshr i32 " + mant + ", 13");
    const std::string half_norm0 = tmp("or i32 " + e_shift + ", " + mant_hi);
    std::string norm_inc = "0";
    if (!round_to_zero) {
        const std::string norm_rem = tmp("and i32 " + mant + ", 8191");
        const std::string norm_gt =
            tmp("icmp ugt i32 " + norm_rem + ", 4096");
        const std::string norm_eq =
            tmp("icmp eq i32 " + norm_rem + ", 4096");
        const std::string norm_lsb = tmp("and i32 " + half_norm0 + ", 1");
        const std::string norm_odd = tmp("icmp ne i32 " + norm_lsb + ", 0");
        const std::string norm_tie =
            tmp("and i1 " + norm_eq + ", " + norm_odd);
        const std::string norm_round =
            tmp("or i1 " + norm_gt + ", " + norm_tie);
        norm_inc = tmp("select i1 " + norm_round + ", i32 1, i32 0");
    }
    const std::string half_norm =
        tmp("add i32 " + half_norm0 + ", " + norm_inc);

    // Subnormal/underflow path (clamped shift 4..24).
    const std::string sh_raw = tmp("sub i32 14, " + e);
    const std::string sh_lt4 = tmp("icmp slt i32 " + sh_raw + ", 4");
    const std::string sh_lo =
        tmp("select i1 " + sh_lt4 + ", i32 4, i32 " + sh_raw);
    const std::string sh_gt24 = tmp("icmp sgt i32 " + sh_lo + ", 24");
    const std::string sh =
        tmp("select i1 " + sh_gt24 + ", i32 24, i32 " + sh_lo);
    const std::string mant_s = tmp("or i32 " + mant + ", 8388608");
    const std::string half_sub = tmp("lshr i32 " + mant_s + ", " + sh);
    std::string sub_inc = "0";
    if (!round_to_zero) {
        const std::string mask_shift = tmp("shl i32 1, " + sh);
        const std::string mask = tmp("sub i32 " + mask_shift + ", 1");
        const std::string rem = tmp("and i32 " + mant_s + ", " + mask);
        const std::string sh_m1 = tmp("sub i32 " + sh + ", 1");
        const std::string halfway = tmp("shl i32 1, " + sh_m1);
        const std::string sub_gt = tmp("icmp ugt i32 " + rem + ", " + halfway);
        const std::string sub_eq = tmp("icmp eq i32 " + rem + ", " + halfway);
        const std::string sub_lsb = tmp("and i32 " + half_sub + ", 1");
        const std::string sub_odd = tmp("icmp ne i32 " + sub_lsb + ", 0");
        const std::string sub_tie =
            tmp("and i1 " + sub_eq + ", " + sub_odd);
        const std::string sub_round =
            tmp("or i1 " + sub_gt + ", " + sub_tie);
        sub_inc = tmp("select i1 " + sub_round + ", i32 1, i32 0");
    }
    const std::string half_sub_r =
        tmp("add i32 " + half_sub + ", " + sub_inc);
    const std::string e_le0 = tmp("icmp sle i32 " + e + ", 0");
    const std::string e_lt_m10 = tmp("icmp slt i32 " + e + ", -10");
    const std::string e_ge31 = tmp("icmp sge i32 " + e + ", 31");
    const std::string sub_bits =
        tmp("select i1 " + e_lt_m10 + ", i32 0, i32 " + half_sub_r);
    const std::string finite_bits =
        tmp("select i1 " + e_le0 + ", i32 " + sub_bits + ", i32 " +
            half_norm);
    const std::string finite = tmp("or i32 " + sign16 + ", " + finite_bits);
    // IEEE round-towards-zero carries finite overflow to the largest finite
    // magnitude instead of infinity.
    const std::string inf_bits = tmp("or i32 " + sign16 + ", 31744");
    const std::string overflow_bits =
        round_to_zero ? tmp("or i32 " + sign16 + ", 31743") : inf_bits;
    const std::string overflow =
        tmp("select i1 " + e_ge31 + ", i32 " + overflow_bits + ", i32 " +
            finite);
    // Recompute exponent/mantissa for the Inf/NaN path from fbits to keep
    // the live set compact.
    const std::string exp2_shift = tmp("lshr i32 " + fbits + ", 23");
    const std::string exp2 = tmp("and i32 " + exp2_shift + ", 255");
    const std::string exp_ff = tmp("icmp eq i32 " + exp2 + ", 255");
    const std::string mant2 = tmp("and i32 " + fbits + ", 8388607");
    const std::string mant_nz = tmp("icmp ne i32 " + mant2 + ", 0");
    const std::string nan_bit = tmp("select i1 " + mant_nz + ", i32 512, i32 0");
    const std::string spec_body = tmp("or i32 " + inf_bits + ", " + nan_bit);
    const std::string special =
        tmp("select i1 " + exp_ff + ", i32 " + spec_body + ", i32 " +
            overflow);
    return tmp("and i32 " + special + ", 65535");
}

std::string expand_storage16_intrinsics(const std::string& ir,
                                         std::string* error) {
    std::set<std::string> names;
    for (size_t i = 0; i < ir.size(); ++i) {
        if (ir[i] != '%') continue;
        size_t j = i + 1;
        while (j < ir.size() &&
               (std::isalnum(static_cast<unsigned char>(ir[j])) ||
                ir[j] == '_' || ir[j] == '.' || ir[j] == '$' ||
                ir[j] == '-'))
            ++j;
        if (j > i + 1) names.insert(ir.substr(i, j - i));
    }
    size_t counter = 0;
    std::ostringstream out;
    auto fresh = [&]() {
        std::string n;
        do {
            n = "%af16_" + std::to_string(counter++);
        } while (names.count(n));
        names.insert(n);
        return n;
    };
    auto trim = [](std::string v) {
        const size_t a = v.find_first_not_of(" \t\r");
        if (a == std::string::npos) return std::string();
        const size_t b = v.find_last_not_of(" \t\r");
        return v.substr(a, b - a + 1);
    };
    auto emit_expr = [&](const std::string& expr) {
        const std::string t = fresh();
        out << "  " << t << " = " << expr << "\n";
        return t;
    };
    std::istringstream in(ir);
    std::string line;
    while (std::getline(in, line)) {
        const bool is_call = line.find("call ") != std::string::npos;
        if (!is_call) {
            out << line << "\n";
            continue;
        }
        const size_t p_f16 = line.find("@aurora.f16_to_f32(");
        const size_t p_f32 = line.find("@aurora.f32_to_f16(");
        const size_t p_rtz = line.find("@aurora.f32_to_f16_rtz(");
        if (p_f16 == std::string::npos && p_f32 == std::string::npos &&
            p_rtz == std::string::npos) {
            out << line << "\n";
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            *error = "16-bit conversion call without result assignment: " +
                     line;
            return std::string();
        }
        const std::string lhs = trim(line.substr(0, eq));
        if (lhs.empty() || lhs[0] != '%') {
            *error = "malformed 16-bit conversion call result: " + line;
            return std::string();
        }
        if (p_f16 != std::string::npos) {
            const size_t arg_start = line.find("i16 ", p_f16);
            const size_t close = line.find(')', p_f16);
            if (arg_start == std::string::npos || close == std::string::npos ||
                arg_start + 4 > close) {
                *error = "malformed @aurora.f16_to_f32 call: " + line;
                return std::string();
            }
            const std::string arg =
                trim(line.substr(arg_start + 4, close - arg_start - 4));
            const std::string h32 = emit_expr("zext i16 " + arg + " to i32");
            const std::string bits = f16_to_f32_bits_ir(h32, emit_expr);
            out << "  " << lhs << " = bitcast i32 " << bits << " to float\n";
        } else {
            const size_t at = p_f32 != std::string::npos ? p_f32 : p_rtz;
            const bool rtz = p_rtz != std::string::npos && p_f32 == std::string::npos;
            const size_t arg_start = line.find("float ", at);
            const size_t close = line.find(')', at);
            if (arg_start == std::string::npos || close == std::string::npos ||
                arg_start + 6 > close) {
                *error = "malformed @aurora.f32_to_f16 call: " + line;
                return std::string();
            }
            const std::string arg =
                trim(line.substr(arg_start + 6, close - arg_start - 6));
            const std::string fbits =
                emit_expr("bitcast float " + arg + " to i32");
            const std::string h32 =
                f32_to_f16_bits_ir(fbits, rtz, emit_expr);
            out << "  " << lhs << " = trunc i32 " << h32 << " to i16\n";
        }
    }
    return out.str();
}

}  // namespace llvm_backend
}  // namespace aurora
