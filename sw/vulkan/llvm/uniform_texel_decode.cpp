// Metadata-driven branchless uniform texel buffer decode.
//
// The ICD writes compact format metadata into the texel-buffer descriptor
// FLAGS word (component bit widths, numeric type and B/R swap).  The shader
// reads it through @aurora.storage_image_meta, reconstructs up to four raw
// component bitfields from the guarded raw word loads, and converts them
// branchlessly.  The LLVM backend guards each LDG by rowPitch, which is the
// texel stride for texel buffers, so speculative word loads are safe.
#include "uniform_texel_decode.hpp"

#include <cstdint>
#include <string>

namespace aurora {
namespace llvm_backend {
namespace {

std::string flit_const(float v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", static_cast<double>(v));
    std::string s(buf);
    if (s.find('.') == std::string::npos &&
        s.find('e') == std::string::npos &&
        s.find('E') == std::string::npos)
        s += ".0";
    return s;
}

struct Builder {
    const UniformTexelDecodeIO& io;
    bool int_result = false;
    bool int_signed = false;

    std::string z() const { return int_result ? "0" : "0.000000e+00"; }
    std::string o() const { return int_result ? "1" : "1.0"; }

    std::string lshr(const std::string& v, uint32_t shift) {
        if (shift == 0) return v;
        return io.tmp("lshr i32 " + v + ", " + std::to_string(shift));
    }
    std::string andc(const std::string& v, uint32_t mask) {
        return io.tmp("and i32 " + v + ", " + std::to_string(mask));
    }
    std::string field(const std::string& v, uint32_t shift, uint32_t mask) {
        return andc(lshr(v, shift), mask);
    }
    std::string add(const std::string& a, const std::string& b) {
        return io.tmp("add i32 " + a + ", " + b);
    }
    std::string sub(const std::string& a, const std::string& b) {
        return io.tmp("sub i32 " + a + ", " + b);
    }
    std::string shl(const std::string& a, const std::string& b) {
        return io.tmp("shl i32 " + a + ", " + b);
    }
    std::string lshr_var(const std::string& a, const std::string& b) {
        return io.tmp("lshr i32 " + a + ", " + b);
    }
    std::string ashr_var(const std::string& a, const std::string& b) {
        return io.tmp("ashr i32 " + a + ", " + b);
    }
    std::string sel_i(bool cond_is_lt, const std::string& cond_a,
                      const std::string& cond_b, const std::string& tval,
                      const std::string& fval) {
        const char* pred = cond_is_lt ? "icmp slt" : "icmp eq";
        const std::string c =
            io.tmp(std::string(pred) + " i32 " + cond_a + ", " + cond_b);
        return io.tmp("select i1 " + c + ", i32 " + tval + ", i32 " + fval);
    }
    std::string sel_if(const std::string& cond, const std::string& ty,
                       const std::string& tval, const std::string& fval) {
        return io.tmp("select i1 " + cond + ", " + ty + " " + tval + ", " +
                      ty + " " + fval);
    }
    std::string mask_for_width(const std::string& width) {
        const std::string one = io.tmp("shl i32 1, " + width);
        const std::string sub1 = io.tmp("sub i32 " + one + ", 1");
        const std::string is32 = io.tmp("icmp eq i32 " + width + ", 32");
        return io.tmp("select i1 " + is32 + ", i32 -1, i32 " + sub1);
    }
    std::string extract(const std::array<std::string, 4>& w,
                        const std::string& off, const std::string& mask,
                        int max_word) {
        if (max_word == 0) return io.tmp("and i32 " + w[0] + ", " + mask);
        const std::string shift = andc(off, 31);
        std::string word;
        if (max_word == 1) {
            const std::string p0 = io.tmp("icmp ult i32 " + off + ", 32");
            word = io.tmp("select i1 " + p0 + ", i32 " + w[0] + ", i32 " +
                          w[1]);
        } else if (max_word == 2) {
            const std::string p0 = io.tmp("icmp ult i32 " + off + ", 32");
            const std::string p1 = io.tmp("icmp ult i32 " + off + ", 64");
            const std::string lo = io.tmp(
                "select i1 " + p0 + ", i32 " + w[0] + ", i32 " + w[1]);
            word = io.tmp("select i1 " + p1 + ", i32 " + lo + ", i32 " +
                          w[2]);
        } else {
            const std::string idx = lshr_var(off, "5");
            const std::string p0 = io.tmp("icmp eq i32 " + idx + ", 0");
            const std::string p2 = io.tmp("icmp eq i32 " + idx + ", 2");
            const std::string plo = io.tmp("icmp ult i32 " + idx + ", 2");
            const std::string lo = io.tmp(
                "select i1 " + p0 + ", i32 " + w[0] + ", i32 " + w[1]);
            const std::string hi = io.tmp(
                "select i1 " + p2 + ", i32 " + w[2] + ", i32 " + w[3]);
            word = io.tmp("select i1 " + plo + ", i32 " + lo + ", i32 " +
                          hi);
        }
        const std::string shifted = lshr_var(word, shift);
        return io.tmp("and i32 " + shifted + ", " + mask);
    }

    std::string sign_extend(const std::string& raw, const std::string& width) {
        const std::string isnz = io.tmp("icmp eq i32 " + width + ", 0");
        const std::string n32 = sub("32", width);
        const std::string sh =
            io.tmp("select i1 " + isnz + ", i32 0, i32 " + n32);
        const std::string up = shl(raw, sh);
        return ashr_var(up, sh);
    }

    std::string f16_to_float(const std::string& raw) {
        // Exact binary16 -> binary32 with AISA integer/float ALU only (the
        // RTL FPU has no F2F.F16/F32 unit).  Normal/inf/NaN share one bit
        // construction (only the exponent field differs); subnormals are
        // mant * 2^-24 with the sign bit OR-ed in.
        const std::string signh = andc(raw, 32768);
        const std::string sign = io.tmp("shl i32 " + signh + ", 16");
        const std::string exp = andc(lshr(raw, 10), 31);
        const std::string mant = andc(raw, 1023);
        const std::string is31 = io.tmp("icmp eq i32 " + exp + ", 31");
        const std::string eff = add(exp, "112");
        const std::string ef =
            io.tmp("select i1 " + is31 + ", i32 255, i32 " + eff);
        const std::string epart = io.tmp("shl i32 " + ef + ", 23");
        const std::string mpart = io.tmp("shl i32 " + mant + ", 13");
        const std::string bits0 =
            io.tmp("or i32 " + io.tmp("or i32 " + sign + ", " + epart) +
                   ", " + mpart);
        const std::string normf = io.tmp("bitcast i32 " + bits0 + " to float");
        const std::string uf = io.tmp("uitofp i32 " + mant + " to float");
        const std::string subraw =
            io.tmp("fmul float " + uf + ", 5.9604644775390625e-08");
        const std::string subbits =
            io.tmp("bitcast float " + subraw + " to i32");
        const std::string subbits2 =
            io.tmp("or i32 " + subbits + ", " + sign);
        const std::string subf = io.tmp("bitcast i32 " + subbits2 +
                                        " to float");
        const std::string is0 = io.tmp("icmp eq i32 " + exp + ", 0");
        return io.tmp("select i1 " + is0 + ", float " + subf + ", float " +
                      normf);
    }

    std::string unorm_to_flt(const std::string& raw, const std::string& mask,
                             const std::string& width) {
        (void)mask;
        // The uniform texel table only has UNORM widths 8 (R/RG/RGBA/BGRA8),
        // 10 and 2 (A2B10G10R10).  Select the reciprocal constant rather than
        // using FDIV, which the RTL FPU does not implement.
        const std::string f = io.tmp("uitofp i32 " + raw + " to float");
        const std::string p8 = io.tmp("icmp eq i32 " + width + ", 8");
        const std::string p10 = io.tmp("icmp eq i32 " + width + ", 10");
        const std::string p2 = io.tmp("icmp eq i32 " + width + ", 2");
        std::string scale = io.tmp(
            "select i1 " + p2 + ", float " + flit_const(1.0f / 3.0f) +
            ", float 0.000000e+00");
        scale = io.tmp("select i1 " + p10 + ", float " + flit_const(1.0f / 1023.0f) +
                       ", float " + scale);
        scale = io.tmp("select i1 " + p8 + ", float " + flit_const(1.0f / 255.0f) +
                       ", float " + scale);
        return io.tmp("fmul float " + f + ", " + scale);
    }

    std::string snorm_to_flt(const std::string& raw, const std::string& mask,
                             const std::string& width) {
        (void)mask;
        // Mandatory uniform texel SNORM formats are 8-bit; use the constant
        // 1/127 reciprocal instead of RTL-unsupported FDIV.
        const std::string s = sign_extend(raw, width);
        const std::string negmax = io.tmp("sub i32 0, 127");
        const std::string lt =
            io.tmp("icmp slt i32 " + s + ", " + negmax);
        const std::string cl =
            io.tmp("select i1 " + lt + ", i32 " + negmax + ", i32 " + s);
        const std::string f = io.tmp("sitofp i32 " + cl + " to float");
        return io.tmp("fmul float " + f + ", " + flit_const(1.0f / 127.0f));
    }

    std::string sfloat_to_flt(const std::string& raw,
                              const std::string& width) {
        const std::string half = f16_to_float(raw);
        const std::string full = io.tmp("bitcast i32 " + raw + " to float");
        const std::string is16 = io.tmp("icmp eq i32 " + width + ", 16");
        const std::string sel =
            io.tmp("select i1 " + is16 + ", float " + half + ", float " + full);
        const std::string zero_w = io.tmp("icmp eq i32 " + width + ", 0");
        return io.tmp("select i1 " + zero_w + ", float 0.000000e+00, float " +
                      sel);
    }

    std::string ufloat_to_flt(const std::string& raw,
                              const std::string& mask,
                              const std::string& width) {
        // width is 11 or 10 (or 0 for an absent component).
        const std::string width_safe = sel_i(true, width, "5", "5", width);
        const std::string exp_shift = sub(width_safe, "5");
        const std::string exp = io.tmp("and i32 " +
                                       lshr_var(raw, exp_shift) + ", 31");
        const std::string mant_mask = lshr_var(mask, "5");
        const std::string mant = io.tmp("and i32 " + raw + ", " + mant_mask);
        const std::string efield = add(exp, "112");
        const std::string epart = io.tmp("shl i32 " + efield + ", 23");
        const std::string frac_shift = sub("28", width_safe);
        const std::string mpart = io.tmp("shl i32 " + mant + ", " + frac_shift);
        const std::string nbits = io.tmp("or i32 " + epart + ", " + mpart);
        const std::string normal = io.tmp("bitcast i32 " + nbits + " to float");
        const std::string mnz = io.tmp("icmp ne i32 " + mant + ", 0");
        const std::string nanextra =
            io.tmp("select i1 " + mnz + ", i32 4194304, i32 0");
        const std::string sbits =
            io.tmp("or i32 2139095040, " + nanextra);
        const std::string special = io.tmp("bitcast i32 " + sbits + " to float");
        const std::string is31 = io.tmp("icmp eq i32 " + exp + ", 31");
        const std::string sel31 =
            io.tmp("select i1 " + is31 + ", float " + special + ", float " +
                   normal);
        const std::string subexp = sub("118", width_safe);
        const std::string sbitscale = io.tmp("shl i32 " + subexp + ", 23");
        const std::string scale = io.tmp("bitcast i32 " + sbitscale + " to float");
        const std::string mf = io.tmp("uitofp i32 " + mant + " to float");
        const std::string subv = io.tmp("fmul float " + mf + ", " + scale);
        const std::string is0 = io.tmp("icmp eq i32 " + exp + ", 0");
        const std::string val =
            io.tmp("select i1 " + is0 + ", float " + subv + ", float " + sel31);
        const std::string zero_w = io.tmp("icmp eq i32 " + width + ", 0");
        return io.tmp("select i1 " + zero_w + ", float 0.000000e+00, float " +
                      val);
    }

    std::string float_component(const std::array<std::string, 4>& w,
                                const std::string& meta, int c,
                                std::string* off_inout) {
        const std::string width = field(meta, static_cast<uint32_t>(6 * c), 63);
        const std::string off = *off_inout;
        const std::string mask = mask_for_width(width);
        const std::string raw = extract(w, off, mask, c);
        *off_inout = add(off, width);
        const std::string type = field(meta, 24, 15);
        const std::string un = unorm_to_flt(raw, mask, width);
        const std::string sn = snorm_to_flt(raw, mask, width);
        const std::string sf = sfloat_to_flt(raw, width);
        const std::string uf = ufloat_to_flt(raw, mask, width);
        const std::string p0 = io.tmp("icmp eq i32 " + type + ", 0");
        const std::string p1 = io.tmp("icmp eq i32 " + type + ", 1");
        const std::string p4 = io.tmp("icmp eq i32 " + type + ", 4");
        const std::string p5 = io.tmp("icmp eq i32 " + type + ", 5");
        const std::string t5 = io.tmp("select i1 " + p5 + ", float " + uf +
                                     ", float 0.000000e+00");
        const std::string t4 = io.tmp("select i1 " + p4 + ", float " + sf +
                                     ", float " + t5);
        const std::string t1 = io.tmp("select i1 " + p1 + ", float " + sn +
                                     ", float " + t4);
        std::string val = io.tmp("select i1 " + p0 + ", float " + un +
                                 ", float " + t1);
        if (c == 3) {
            const std::string zw = io.tmp("icmp eq i32 " + width + ", 0");
            val = io.tmp("select i1 " + zw + ", float 1.0, float " + val);
        }
        return val;
    }

    std::string int_component(const std::array<std::string, 4>& w,
                              const std::string& meta, int c,
                              std::string* off_inout) {
        const std::string width = field(meta, static_cast<uint32_t>(6 * c), 63);
        const std::string off = *off_inout;
        const std::string mask = mask_for_width(width);
        const std::string raw = extract(w, off, mask, c);
        *off_inout = add(off, width);
        std::string val = int_signed ? sign_extend(raw, width) : raw;
        if (c == 3) {
            const std::string zw = io.tmp("icmp eq i32 " + width + ", 0");
            val = io.tmp("select i1 " + zw + ", i32 1, i32 " + val);
        }
        return val;
    }
};

}  // namespace

std::array<std::string, 4> emit_uniform_texel_fetch(
    const UniformTexelDecodeIO& io, bool int_result, bool int_signed,
    const std::string& meta_id, const std::string& tag) {
    (void)tag;
    Builder b{io, int_result, int_signed};
    // Load the raw words once; the LLVM backend predicate-guards each load by
    // rowPitch (the texel stride).  w0 also combines the narrow loads.
    const std::string b8 = io.load("storage_image_load_b8", 0);
    const std::string b16 = io.load("storage_image_load_b16", 0);
    const std::string u32 = io.load("storage_image_load_u32", 0);
    auto or2 = [&](const std::string& a, const std::string& c) {
        return io.tmp("or i32 " + a + ", " + c);
    };
    std::array<std::string, 4> words{or2(or2(b8, b16), u32), "0", "0", "0"};
    std::array<std::string, 4> res;
    std::string off = "0";
    for (int c = 0; c < 4; ++c) {
        if (c == 1) words[1] = io.load("storage_image_load_quad_w1", 0);
        if (c == 2) words[2] = io.load("storage_image_load_quad_w2", 0);
        if (c == 3) words[3] = io.load("storage_image_load_quad_w3", 0);
        if (int_result)
            res[c] = b.int_component(words, meta_id, c, &off);
        else
            res[c] = b.float_component(words, meta_id, c, &off);
    }
    const std::string swap = b.field(meta_id, 28, 1);
    if (!int_result) {
        const std::string sw = io.tmp("icmp ne i32 " + swap + ", 0");
        const std::string r0 =
            io.tmp("select i1 " + sw + ", float " + res[2] + ", float " +
                   res[0]);
        const std::string r2 =
            io.tmp("select i1 " + sw + ", float " + res[0] + ", float " +
                   res[2]);
        res[0] = r0;
        res[2] = r2;
    }
    return res;
}

}  // namespace llvm_backend
}  // namespace aurora
