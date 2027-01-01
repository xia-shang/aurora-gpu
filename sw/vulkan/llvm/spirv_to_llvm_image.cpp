// Sampled and storage image lowering and image query helpers.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

#include <cmath>

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    // Bounded 32-bit float 2^x used to fold an implicit-LOD Bias operand
    // into the explicit screen-space gradients: scaling both derivatives by
    // 2^bias shifts the TMU's log2(derivative) LOD by bias without changing
    // the filter footprint ratio (anisotropy).  Same range-reduced IEEE
    // exponent + degree-5 polynomial contract as GLSL.std.450 Exp2.
    std::string Frontend::exp2_expr(const std::string& x) {
        auto flit = [&](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string n = tmp_expr(
            "call float @aurora.ffloor(float " + x + ")");
        const std::string t = tmp_expr("fsub float " + x + ", " + n);
        std::string poly = flit(0.00133335581f);
        for (float c : {0.00961812911f, 0.05550410866f, 0.24022650696f,
                        0.69314718056f}) {
            const std::string prod =
                tmp_expr("fmul float " + t + ", " + poly);
            poly = tmp_expr("fadd float " + flit(c) + ", " + prod);
        }
        {
            const std::string prod =
                tmp_expr("fmul float " + t + ", " + poly);
            poly = tmp_expr("fadd float " + flit(1.0f) + ", " + prod);
        }
        const std::string nc = tmp_expr(
            "call float @aurora.fmin(float " +
            tmp_expr("call float @aurora.fmax(float " + n + ", float " +
                     flit(-126.0f) + ")") +
            ", float " + flit(127.0f) + ")");
        const std::string ni =
            tmp_expr("fptosi float " + nc + " to i32");
        const std::string bits = tmp_expr(
            "shl i32 " + tmp_expr("add i32 " + ni + ", 127") + ", 23");
        const std::string pow2n =
            tmp_expr("bitcast i32 " + bits + " to float");
        return tmp_expr("fmul float " + poly + ", " + pow2n);
    }

    // Portable binary32 reciprocal for projected coordinates and normalized
    // texel offsets.  The RTL FPU does not implement FDIV/FRCP, so a seeded
    // bit-hack reciprocal is refined with three Newton-Raphson steps using
    // only FMUL/FSUB (normal finite inputs; projection undefined for q=0).
    std::string Frontend::emit_soft_recip(const std::string& x, int iterations) {
        const std::string bits =
            tmp_expr("bitcast float " + x + " to i32");
        std::string y = tmp_expr(
            "bitcast i32 " +
            tmp_expr("sub i32 2129859011, " + bits) + " to float");
        for (int i = 0; i < iterations; ++i) {
            const std::string by = tmp_expr("fmul float " + x + ", " + y);
            const std::string two_minus =
                tmp_expr("fsub float 2.000000e+00, " + by);
            y = tmp_expr("fmul float " + y + ", " + two_minus);
        }
        return y;
    }

    // Project raw cube direction derivatives (d/dx, d/dy) onto the selected
    // face's normalized (s,t) coordinates.  This matches the public cube
    // table and major-axis tie rule used by the TMU while keeping the
    // TEX.GRAD/TEX.CUBE derivative slots in face-coordinate units.
    void Frontend::cube_face_gradients(
        const Emitted& coord,
        const std::string& gxx, const std::string& gxy,
        const std::string& gxz, const std::string& gyx,
        const std::string& gyy, const std::string& gyz,
        std::string* dsdx, std::string* dtdx,
        std::string* dsdy, std::string* dtdy) {
        auto flit = [&](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        const std::string x = coord.comp(0).text;
        const std::string y = coord.comp(1).text;
        const std::string z = coord.comp(2).text;
        auto fabsv = [&](const std::string& v) {
            return tmp_expr("call float @aurora.fabs(float " + v + ")");
        };
        auto fnegv = [&](const std::string& v) {
            return tmp_expr("fneg float " + v);
        };
        const std::string ax = fabsv(x);
        const std::string ay = fabsv(y);
        const std::string az = fabsv(z);
        const std::string ge_xy = tmp_expr("fcmp oge float " + ax + ", " + ay);
        const std::string ge_xz = tmp_expr("fcmp oge float " + ax + ", " + az);
        const std::string ge_yz = tmp_expr("fcmp oge float " + ay + ", " + az);
        const std::string major_x =
            tmp_expr("and i1 " + ge_xy + ", " + ge_xz);
        const std::string major_y = tmp_expr(
            "and i1 " + tmp_expr("xor i1 " + major_x + ", true") + ", " +
            ge_yz);
        const std::string nx =
            tmp_expr("fcmp olt float " + x + ", 0.000000e+00");
        const std::string ny =
            tmp_expr("fcmp olt float " + y + ", 0.000000e+00");
        const std::string nz =
            tmp_expr("fcmp olt float " + z + ", 0.000000e+00");
        const std::string ma = tmp_expr(
            "select i1 " + major_x + ", float " + ax + ", float " +
            tmp_expr("select i1 " + major_y + ", float " + ay +
                     ", float " + az));
        const std::string inv = emit_soft_recip(ma, 2);
        const std::string half_inv = tmp_expr(
            "fmul float " + inv + ", " + flit(0.5f));
        auto sel = [&](const std::string& cond, const std::string& a,
                       const std::string& b) {
            return tmp_expr("select i1 " + cond + ", float " + a +
                            ", float " + b);
        };
        const std::string negx = fnegv(x);
        const std::string negy = fnegv(y);
        const std::string negz = fnegv(z);
        // Faces: +X: sc=-z tc=-y; -X: sc=+z tc=-y; +Y: sc=x tc=+z;
        // -Y: sc=x tc=-z; +Z: sc=+x tc=-y; -Z: sc=-x tc=-y.
        const std::string sc_x = sel(nx, z, negz);
        const std::string sc_z = sel(nz, negx, x);
        const std::string sc = sel(
            major_x, sc_x,
            tmp_expr("select i1 " + major_y + ", float " + x + ", float " +
                     sc_z));
        const std::string tc_y = sel(ny, negz, z);
        const std::string tc = sel(
            major_y, tc_y,
            tmp_expr("select i1 " + major_x + ", float " + negy +
                     ", float " + negy));
        auto axis = [&](const std::string& gx, const std::string& gy,
                        const std::string& gz)
            -> std::pair<std::string, std::string> {
            const std::string ngx = fnegv(gx);
            const std::string ngy = fnegv(gy);
            const std::string ngz = fnegv(gz);
            const std::string dma_x = sel(nx, ngx, gx);
            const std::string dma_y = sel(ny, ngy, gy);
            const std::string dma_z = sel(nz, ngz, gz);
            const std::string dma = sel(
                major_x, dma_x,
                tmp_expr("select i1 " + major_y + ", float " + dma_y +
                         ", float " + dma_z));
            const std::string dsc_x = sel(nx, gz, ngz);
            const std::string dsc_z = sel(nz, ngx, gx);
            const std::string dsc = sel(
                major_x, dsc_x,
                tmp_expr("select i1 " + major_y + ", float " + gx +
                         ", float " + dsc_z));
            const std::string dtc_y = sel(ny, ngz, gz);
            const std::string dtc = sel(
                major_y, dtc_y,
                tmp_expr("select i1 " + major_x + ", float " + ngy +
                         ", float " + ngy));
            const std::string dma_ma =
                tmp_expr("fmul float " + dma + ", " + inv);
            const std::string du = tmp_expr(
                "fmul float " +
                tmp_expr("fsub float " + dsc + ", " +
                         tmp_expr("fmul float " + sc + ", " + dma_ma)) +
                ", " + half_inv);
            const std::string dv = tmp_expr(
                "fmul float " +
                tmp_expr("fsub float " + dtc + ", " +
                         tmp_expr("fmul float " + tc + ", " + dma_ma)) +
                ", " + half_inv);
            return {du, dv};
        };
        const auto dxp = axis(gxx, gxy, gxz);
        const auto dyp = axis(gyx, gyy, gyz);
        *dsdx = dxp.first;
        *dtdx = dxp.second;
        *dsdy = dyp.first;
        *dtdy = dyp.second;
    }

    // Parse the SPIR-V Image Operands mask and its operands in bit order.
    // ConstOffsets/Sample and the memory-model texel qualifiers stay loud
    // rejections; Bias/Lod/Grad/ConstOffset/Offset/MinLod are accepted.
    bool Frontend::parse_image_sample_operands(const Insn& ins, size_t mask_pos,
                                     bool explicit_lod, const char* what,
                                     ImageOperandInfo* info,
                                     std::string* error) {
        *info = ImageOperandInfo{};
        const std::string prefix = std::string(what) + " ";
        if (ins.args.size() <= mask_pos) {
            if (explicit_lod)
                return fail(error, prefix +
                                       "requires an explicit Lod or Grad image "
                                       "operand");
            return true;
        }
        const uint32_t mask = ins.args[mask_pos];
        size_t idx = mask_pos + 1;
        if (mask == 0) {
            if (explicit_lod)
                return fail(error, prefix +
                                       "requires an explicit Lod or Grad image "
                                       "operand");
            if (idx != ins.args.size())
                return fail(error, prefix + "has trailing operands after a "
                                              "zero image-operands mask");
            return true;
        }
        constexpr uint32_t kKnown =
            0x1u | 0x2u | 0x4u | 0x8u | 0x10u | 0x20u | 0x40u | 0x80u;
        if (mask & ~kKnown)
            return fail(error, prefix + "unsupported image operands mask 0x" +
                                   [&] {
                                       char buf[16];
                                       std::snprintf(buf, sizeof buf, "%x",
                                                     mask & ~kKnown);
                                       return std::string(buf);
                                   }() +
                                   " (only Bias/Lod/Grad/ConstOffset/Offset/"
                                   "MinLod are supported)");
        auto need_one = [&](const char* name, uint32_t* out) -> bool {
            if (idx >= ins.args.size()) {
                fail(error, prefix + name + " operand is missing");
                return false;
            }
            *out = ins.args[idx++];
            return true;
        };
        if (mask & 0x1u) {
            if (explicit_lod)
                return fail(error, prefix +
                                       "Bias is only valid with implicit-LOD "
                                       "sampling");
            if (!need_one("Bias", &info->bias_id)) return false;
            info->has_bias = true;
        }
        if (mask & 0x2u) {
            if (!explicit_lod)
                return fail(error, prefix +
                                       "Lod is only valid with explicit-LOD "
                                       "sampling");
            if (!need_one("Lod", &info->lod_id)) return false;
            info->has_lod = true;
        }
        if (mask & 0x4u) {
            if (!explicit_lod)
                return fail(error, prefix +
                                       "Grad is only valid with explicit-LOD "
                                       "sampling");
            if (!need_one("Grad dx", &info->gradx_id) ||
                !need_one("Grad dy", &info->grady_id))
                return false;
            info->has_grad = true;
        }
        if (mask & 0x8u) {
            if (!need_one("ConstOffset", &info->offset_id)) return false;
            info->has_offset = true;
            info->offset_const = true;
        }
        if (mask & 0x10u) {
            if (info->has_offset)
                return fail(error, prefix +
                                       "must specify at most one of ConstOffset "
                                       "and Offset");
            if (!need_one("Offset", &info->offset_id)) return false;
            info->has_offset = true;
            info->offset_const = false;
        }
        if (mask & 0x20u)
            return fail(error, prefix +
                                   "ConstOffsets (array of gather offsets) is "
                                   "not supported");
        if (mask & 0x40u)
            return fail(error, prefix +
                                   "Sample image operand is not valid for "
                                   "sampling instructions");
        if (mask & 0x80u) {
            if (!need_one("MinLod", &info->minlod_id)) return false;
            info->has_min_lod = true;
            uses_min_lod_ = true;
        }
        if (idx != ins.args.size())
            return fail(error, prefix + "has trailing operands after image "
                                          "operands");
        if (explicit_lod) {
            if (info->has_lod && info->has_grad)
                return fail(error, prefix +
                                       "cannot specify both Lod and Grad image "
                                       "operands");
            if (!info->has_lod && !info->has_grad)
                return fail(error, prefix +
                                       "requires an explicit Lod or Grad image "
                                       "operand");
        }
        return true;
    }

    // Validate an Offset/ConstOffset operand: 32-bit integer scalar/vector
    // whose component count equals the coordinate dimensions excluding any
    // array layer or projective q component.
    bool Frontend::validate_image_offset_operand(uint32_t offset_id,
                                       uint32_t need_comps,
                                       const char* what,
                                       std::vector<Emitted>* comps,
                                       bool* is_signed, bool* all_zero,
                                       std::string* error) {
        const uint32_t tid = value_type_id(offset_id);
        const Type* t = tid ? type_of(tid) : nullptr;
        if (!t)
            return fail(error, std::string(what) +
                                   " Offset operand has an unknown type");
        const Type* et = t;
        uint32_t count = 1;
        if (t->kind == Type::Vector) {
            count = t->count;
            et = type_of(t->elem);
        } else if (t->kind != Type::Int) {
            return fail(error, std::string(what) +
                                   " Offset must be a 32-bit integer scalar or "
                                   "vector");
        }
        if (!et || et->kind != Type::Int || et->width != 32)
            return fail(error, std::string(what) +
                                   " Offset must have 32-bit integer "
                                   "components");
        if (count != need_comps)
            return fail(error, std::string(what) + " Offset must have " +
                                   std::to_string(need_comps) +
                                   " component(s) for this image shape (got " +
                                   std::to_string(count) + ")");
        Emitted off;
        if (!operand(offset_id, &off, error)) return false;
        if (count == 1) {
            if (off.is_vector())
                return fail(error, std::string(what) +
                                       " Offset scalar was scalarised with an "
                                       "unexpected vector shape");
            if (off.ty != "i32")
                return fail(error, std::string(what) +
                                       " Offset components must be 32-bit "
                                       "integers");
            Emitted c = off;
            c.ty = "i32";
            comps->push_back(c);
        } else {
            if (!off.is_vector() || off.count() != count)
                return fail(error, std::string(what) +
                                       " Offset vector component count does "
                                       "not match its type");
            for (uint32_t k = 0; k < count; ++k) {
                if (off.comp(k).ty != "i32")
                    return fail(error, std::string(what) +
                                           " Offset components must be 32-bit "
                                           "integers");
                Emitted c = off.comp(k);
                c.ty = "i32";
                comps->push_back(c);
            }
        }
        bool zero = true;
        for (const Emitted& c : *comps) {
            const bool cz = (c.integer_constant && c.integer == 0) ||
                            c.text == "0";
            if (!cz) {
                zero = false;
                break;
            }
        }
        *is_signed = et->is_signed;
        *all_zero = zero;
        return true;
    }

    bool Frontend::image_offset_desc_info(const std::string& desc,
                                ImageOffsetDescInfo* out, std::string* error) {
        if (desc.empty())
            return fail(error,
                        "sampled image has no texture descriptor slot");
        out->flags =
            tmp_expr("call i32 @aurora.texture_flags(i32 " + desc + ")");
        out->mips =
            tmp_expr("call i32 @aurora.texture_mip_count(i32 " + desc + ")");
        out->bias_q44 = tmp_expr(
            "ashr i32 " +
            tmp_expr("shl i32 " + out->flags + ", 16") + ", 24");
        out->bias_level = tmp_expr(
            "fmul float " +
            tmp_expr("sitofp i32 " + out->bias_q44 + " to float") + ", " +
            float_literal_bits(0x3d800000u));  // 0.0625 = 1/16
        out->min_bits = tmp_expr(
            "and i32 " +
            tmp_expr("lshr i32 " + out->flags + ", 19") + ", 15");
        out->max_bits = tmp_expr(
            "and i32 " +
            tmp_expr("lshr i32 " + out->flags + ", 23") + ", 15");
        return true;
    }

    bool Frontend::image_offset_levels(const ImageOffsetDescInfo& di,
                             const std::string& lq_i,
                             ImageOffsetLevels* out, std::string* error) {
        (void)error;
        auto min_i32 = [&](const std::string& a, const std::string& b) {
            const std::string cmp = tmp_expr("icmp slt i32 " + a + ", " + b);
            return tmp_expr("select i1 " + cmp + ", i32 " + a + ", i32 " +
                            b);
        };
        const std::string max_mip_q16 = tmp_expr(
            "shl i32 " + tmp_expr("sub i32 " + di.mips + ", 1") + ", 16");
        const std::string min_q16 =
            min_i32(tmp_expr("shl i32 " + di.min_bits + ", 16"), max_mip_q16);
        const std::string max_q16 =
            min_i32(tmp_expr("shl i32 " + di.max_bits + ", 16"), max_mip_q16);
        std::string lq = lq_i;
        {
            const std::string cmp = tmp_expr("icmp slt i32 " + lq + ", " + min_q16);
            lq = tmp_expr("select i1 " + cmp + ", i32 " + min_q16 + ", i32 " +
                          lq);
        }
        {
            const std::string cmp = tmp_expr("icmp slt i32 " + max_q16 + ", " + lq);
            lq = tmp_expr("select i1 " + cmp + ", i32 " + max_q16 + ", i32 " +
                          lq);
        }
        const std::string tri_flag = tmp_expr(
            "icmp ne i32 " +
            tmp_expr("and i32 " + di.flags + ", 2") + ", 0");
        const std::string mips_gt1 =
            tmp_expr("icmp sgt i32 " + di.mips + ", 1");
        const std::string tri =
            tmp_expr("and i1 " + tri_flag + ", " + mips_gt1);
        const std::string a_tri =
            tmp_expr("lshr i32 " + lq + ", 16");
        const std::string w_q16 =
            tmp_expr("and i32 " + lq + ", 65535");
        const std::string b_raw = tmp_expr("add i32 " + a_tri + ", 1");
        const std::string b_ge =
            tmp_expr("icmp sge i32 " + b_raw + ", " + di.mips);
        const std::string b_tri = tmp_expr(
            "select i1 " + b_ge + ", i32 " +
            tmp_expr("sub i32 " + di.mips + ", 1") + ", i32 " + b_raw);
        const std::string same_ab =
            tmp_expr("icmp eq i32 " + a_tri + ", " + b_tri);
        const std::string w_tri = tmp_expr(
            "select i1 " + same_ab + ", i32 0, i32 " + w_q16);
        const std::string mip_nearest = tmp_expr(
            "lshr i32 " + tmp_expr("add i32 " + lq + ", 32768") + ", 16");
        const std::string mip_ge = tmp_expr(
            "icmp sge i32 " + mip_nearest + ", " + di.mips);
        const std::string mip = tmp_expr(
            "select i1 " + mip_ge + ", i32 " +
            tmp_expr("sub i32 " + di.mips + ", 1") + ", i32 " +
            mip_nearest);
        out->a_i = tmp_expr(
            "select i1 " + tri + ", i32 " + a_tri + ", i32 " + mip);
        out->b_i = tmp_expr(
            "select i1 " + tri + ", i32 " + b_tri + ", i32 " + mip);
        const std::string w_final = tmp_expr(
            "select i1 " + tri + ", i32 " + w_tri + ", i32 0");
        out->weight_f = tmp_expr(
            "fmul float " +
            tmp_expr("uitofp i32 " + w_final + " to float") + ", " +
            float_literal_bits(0x37800000u));  // 1/65536
        return true;
    }

    std::string Frontend::offset_level_dim(const std::string& base_i,
                                  const std::string& level_i) {
        std::string lv = level_i;
        {
            const std::string neg =
                tmp_expr("icmp slt i32 " + lv + ", 0");
            lv = tmp_expr("select i1 " + neg + ", i32 0, i32 " + lv);
        }
        {
            const std::string big =
                tmp_expr("icmp sgt i32 " + lv + ", 30");
            lv = tmp_expr("select i1 " + big + ", i32 30, i32 " + lv);
        }
        const std::string shifted =
            tmp_expr("lshr i32 " + base_i + ", " + lv);
        const std::string is_zero =
            tmp_expr("icmp eq i32 " + shifted + ", 0");
        return tmp_expr("select i1 " + is_zero + ", i32 1, i32 " + shifted);
    }

    std::string Frontend::offset_normalized_component(const Emitted& c,
                                             bool is_signed,
                                             const std::string& dim_i) {
        std::string off_f;
        if (c.integer_constant) {
            const int64_t v =
                is_signed ? c.integer
                          : static_cast<int64_t>(static_cast<uint32_t>(
                                c.integer));
            const float f = static_cast<float>(v);
            uint32_t bits = 0;
            std::memcpy(&bits, &f, 4);
            off_f = float_literal_bits(bits);
        } else {
            off_f = tmp_expr(std::string(is_signed ? "sitofp i32 "
                                                    : "uitofp i32 ") +
                             c.text + " to float");
        }
        const std::string dim_f =
            tmp_expr("uitofp i32 " + dim_i + " to float");
        const std::string inv = emit_soft_recip(dim_f, 2);
        return tmp_expr("fmul float " + off_f + ", " + inv);
    }

    bool Frontend::projected_derivative(const Emitted& num, const Emitted& q,
                              const std::string& invq, bool ddy,
                              const char* what, std::string* out,
                              std::string* error) {
        std::string dn;
        if (!value_derivative(num, ddy, &dn, error)) return false;
        if (q.float_constant) {
            *out = tmp_expr("fmul float " + dn + ", " + invq);
            return true;
        }
        std::string dq;
        if (!value_derivative(q, ddy, &dq, error)) {
            if (q.uniform) {
                if (error) error->clear();
                dq = "0.000000e+00";
            } else {
                return fail(error,
                            std::string(what) +
                                " needs the fragment derivatives of the "
                                "projective q component, but it is not a "
                                "direct smooth/noperspective fragment input "
                                "(or a linear expression of one)");
            }
        }
        if (dq == "0.000000e+00") {
            *out = tmp_expr("fmul float " + dn + ", " + invq);
            return true;
        }
        const std::string t0 = tmp_expr("fmul float " + dn + ", " + q.text);
        const std::string t1 =
            tmp_expr("fmul float " + num.text + ", " + dq);
        const std::string numf = tmp_expr("fsub float " + t0 + ", " + t1);
        const std::string t2 =
            tmp_expr("fmul float " + numf + ", " + invq);
        *out = tmp_expr("fmul float " + t2 + ", " + invq);
        return true;
    }

    // Vulkan clamps a normalized array layer/cube-array index coordinate to the
    // valid layer range before rounding (the RefBackend/RTL TMU instead fault
    // on out-of-range layer coordinates).  Clamping in the shader keeps the
    // existing TMU contract unchanged on both backends.
    std::string Frontend::clamp_sampled_layer(const std::string& layer,
                                              const std::string& desc,
                                              bool cube) {
        const std::string layers = tmp_expr(
            "call i32 @aurora.texture_layers(i32 " + desc + ")");
        std::string max_i;
        if (cube)
            max_i = tmp_expr("sub i32 " +
                             tmp_expr("sdiv i32 " + layers + ", 6") + ", 1");
        else
            max_i = tmp_expr("sub i32 " + layers + ", 1");
        const std::string max_ok = tmp_expr(
            "select i1 " +
            tmp_expr("icmp sgt i32 " + max_i + ", 0") + ", i32 " + max_i +
            ", i32 0");
        const std::string max_f =
            tmp_expr("sitofp i32 " + max_ok + " to float");
        std::string c = tmp_expr(
            "call float @aurora.fmax(float " + layer +
            ", float 0.000000e+00)");
        c = tmp_expr("call float @aurora.fmin(float " + c + ", float " +
                     max_f + ")");
        return c;
    }

    bool Frontend::image_result_type(uint32_t type_id, const char* what,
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
    bool Frontend::sampled_result_type(uint32_t type_id, bool is_int, bool is_signed,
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

    bool Frontend::image_sample(const Insn& ins, bool explicit_lod, std::string* error) {
        const bool projected =
            ins.op == OpImageSampleProjImplicitLod ||
            ins.op == OpImageSampleProjExplicitLod;
        const char* what =
            projected
                ? (explicit_lod ? "OpImageSampleProjExplicitLod"
                                : "OpImageSampleProjImplicitLod")
                : (explicit_lod ? "OpImageSampleExplicitLod"
                                : "OpImageSampleImplicitLod");
        if (ins.args.size() < 4)
            return fail(error, std::string("malformed ") + what);
        const uint32_t result_id = ins.args[1];
        Emitted image, source_coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &source_coord, error))
            return false;
        if (!image.sampled_image || image.image_only)
            return fail(error,
                        "OpImageSampleExplicitLod/ImplicitLod requires a "
                        "loaded combined `sampler2D`/`usampler2D`/`isampler2D`");
        if (image.sampled_ms)
            return fail(error,
                        std::string(what) +
                            " is not supported for multisampled sampled "
                            "images (sampler2DMS supports only OpImageFetch "
                            "with an explicit Sample operand)");
        if (!sampled_result_type(ins.args[0], image.sampled_int,
                                 image.sampled_signed, what, error))
            return false;
        const bool arrayed = image.sampled_arrayed;
        const bool cube = image.sampled_cube;
        const bool volume = image.sampled_volume;
        const bool one_d = image.sampled_1d;
        if (projected && (arrayed || cube))
            return fail(error, std::string(what) +
                                   " is only defined for non-arrayed 1D/2D/3D "
                                   "images (Arrayed/Cube projection is not "
                                   "valid SPIR-V)");
        const uint32_t coord_min =
            projected
                ? (one_d ? 1u : (volume ? 3u : 2u))
                : (one_d ? (arrayed ? 2u : 1u)
                         : (volume ? 3u
                                   : ((cube ? 3u : 2u) + (arrayed ? 1u : 0u))));
        const uint32_t coord_need =
            projected ? coord_min + 1u : coord_min;
        const bool coord_shape_ok =
            projected
                ? (source_coord.is_vector() &&
                   source_coord.count() >= coord_need)
                : (coord_min == 1u
                       ? (!source_coord.is_vector() ||
                          source_coord.count() >= 1u)
                       : (source_coord.is_vector() &&
                          source_coord.count() >= coord_min));
        if (!coord_shape_ok)
            return fail(error,
                        std::string(what) + " coordinate must be a " +
                            (projected ? "vector with (u[, v] [, w], q) "
                                         "components"
                                       : (one_d ? (arrayed ? "vec2 (u, layer)"
                                                           : "scalar float (u)")
                                                 : (volume ? "vec3 (u, v, w)"
                                                           : (cube ? (arrayed
                                                                          ? "vec4 (x, y, z, layer)"
                                                                          : "vec3 (x, y, z)")
                                                                   : (arrayed
                                                                          ? "vec3 (u, v, layer)"
                                                                          : "vec2"))))));
        for (uint32_t k = 0; k < coord_need; ++k)
            if (source_coord.comp(k).ty != "float")
                return fail(error, std::string(what) +
                                       " coordinate components must be "
                                       "32-bit float");

        ImageOperandInfo opinfo;
        if (!parse_image_sample_operands(ins, 4, explicit_lod, what, &opinfo,
                                         error))
            return false;
        bool use_explicit_grad = opinfo.has_grad;
        bool use_txl = false;

        // Projected coordinates contain (u[, v] [, w], q): divide only the
        // consumed coordinate components by q; unused trailing components
        // (if any) are ignored.  q for arrayed/cube is rejected above.
        Emitted coord = source_coord;
        Emitted proj_q;
        std::string proj_invq;
        if (projected) {
            proj_q = source_coord.comp(coord_min);
            if (proj_q.float_constant && proj_q.float_value != 0.0f &&
                std::isfinite(proj_q.float_value)) {
                const float inv = 1.0f / proj_q.float_value;
                uint32_t bits = 0;
                std::memcpy(&bits, &inv, 4);
                proj_invq = float_literal_bits(bits);
            } else {
                proj_invq = emit_soft_recip(proj_q.text);
            }
            Emitted pc;
            pc.ty = "float";
            pc.uniform = source_coord.uniform;
            for (uint32_t k = 0; k < coord_min; ++k) {
                Emitted ce;
                ce.ty = "float";
                ce.uniform = source_coord.comp(k).uniform;
                ce.text = tmp_expr("fmul float " + source_coord.comp(k).text +
                                   ", " + proj_invq);
                pc.comps.push_back(ce);
            }
            coord = pc;
        }

        Emitted lod_val;
        Emitted gradx, grady;
        if (explicit_lod && !use_explicit_grad) {
            if (!operand(opinfo.lod_id, &lod_val, error)) return false;
            if (lod_val.is_vector() || lod_val.ty != "float")
                return fail(error, std::string(what) +
                                       " Lod operand must be a 32-bit float "
                                       "scalar");
            uint32_t bits = 0;
            if (!constant_u32(opinfo.lod_id, &bits) || bits != 0u)
                use_txl = true;
        }
        if (use_explicit_grad) {
            if (!operand(opinfo.gradx_id, &gradx, error) ||
                !operand(opinfo.grady_id, &grady, error))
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
        // Integer sampled images stay nearest-filtered per Vulkan, but a
        // multi-mip integer image selects the nearest mip level for explicit
        // Lod, explicit Grad and implicit LOD.  Fragment implicit sampling
        // uses the fragment derivative staging area; stages without
        // derivatives (vertex) evaluate implicit LOD at level 0.
        const bool fragment_derivatives =
            graphics_ && exec_model_ == ExecutionModelFragment;

        std::vector<Emitted> off_comps;
        bool off_signed = false;
        bool off_all_zero = true;
        bool has_offset = false;
        if (opinfo.has_offset) {
            if (cube)
                return fail(error,
                            std::string(what) +
                                " ConstOffset/Offset is not valid for Cube "
                                "images");
            const uint32_t need_off =
                one_d ? 1u : (volume ? 3u : 2u);
            if (!validate_image_offset_operand(opinfo.offset_id, need_off,
                                               what, &off_comps, &off_signed,
                                               &off_all_zero, error))
                return false;
            has_offset = !off_all_zero;
        }

        // G6.6f: implicit LOD is computed on the TMU from the UV gradients.
        // They come from the fragment derivative staging area, so the sampled
        // coordinate must trace back to a smooth/noperspective fragment input
        // (directly or through add/sub/mul/negate and vector composition).
        // Projected implicit sampling additionally applies the quotient rule
        // for values involving q.
        std::string gxu = "0.000000e+00", gxv = "0.000000e+00";
        std::string gyu = "0.000000e+00", gyv = "0.000000e+00";
        std::string gxz = "0.000000e+00", gyz = "0.000000e+00";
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
            if (volume || cube) {
                gxz = gradx.comp(2).text;
                gyz = grady.comp(2).text;
            }
            if (volume) {
                gxw = gradx.comp(2).text;
                gyw = grady.comp(2).text;
            }
        } else if (!explicit_lod &&
                   (!image.sampled_int || fragment_derivatives)) {
            bool ok_grad = false;
            if (projected) {
                ok_grad =
                    one_d
                        ? (projected_derivative(source_coord.comp(0), proj_q,
                                                proj_invq, false, what, &gxu,
                                                error) &&
                           projected_derivative(source_coord.comp(0), proj_q,
                                                proj_invq, true, what, &gyu,
                                                error))
                        : (projected_derivative(source_coord.comp(0), proj_q,
                                                proj_invq, false, what, &gxu,
                                                error) &&
                           projected_derivative(source_coord.comp(1), proj_q,
                                                proj_invq, false, what, &gxv,
                                                error) &&
                           projected_derivative(source_coord.comp(0), proj_q,
                                                proj_invq, true, what, &gyu,
                                                error) &&
                           projected_derivative(source_coord.comp(1), proj_q,
                                                proj_invq, true, what, &gyv,
                                                error));
            } else {
                ok_grad =
                    one_d
                        ? (value_derivative(coord.comp(0), false, &gxu, error) &&
                           value_derivative(coord.comp(0), true, &gyu, error))
                        : (value_derivative(coord.comp(0), false, &gxu, error) &&
                           value_derivative(coord.comp(1), false, &gxv, error) &&
                           value_derivative(coord.comp(0), true, &gyu, error) &&
                           value_derivative(coord.comp(1), true, &gyv, error));
            }
            if (one_d) {
                gxv = "0.000000e+00";
                gyv = "0.000000e+00";
            }
            if (volume) {
                std::string ex, ey, derr;
                if (projected) {
                    if (projected_derivative(source_coord.comp(2), proj_q,
                                             proj_invq, false, what, &ex,
                                             &derr) &&
                        projected_derivative(source_coord.comp(2), proj_q,
                                             proj_invq, true, what, &ey,
                                             &derr)) {
                        gxw = ex;
                        gyw = ey;
                    }
                } else if (value_derivative(coord.comp(2), false, &ex, &derr) &&
                           value_derivative(coord.comp(2), true, &ey, &derr)) {
                    gxw = ex;
                    gyw = ey;
                }
            }
            if (cube) {
                std::string ex, ey;
                if (value_derivative(coord.comp(2), false, &ex, error) &&
                    value_derivative(coord.comp(2), true, &ey, error)) {
                    gxz = ex;
                    gyz = ey;
                } else if (!(coord.comp(2).uniform ||
                             coord.comp(2).float_constant)) {
                    ok_grad = false;
                }
            }
            if (!ok_grad)
                return fail(error,
                            std::string(what) +
                                " needs the fragment UV derivatives, but the "
                                "sampled coordinate is not a direct "
                                "smooth/noperspective fragment input (or a "
                                "linear expression of one)");
        }
        if (cube && (use_explicit_grad ||
                     (!explicit_lod &&
                      (!image.sampled_int || fragment_derivatives)))) {
            std::string sx, tx, sy, ty;
            cube_face_gradients(coord, gxu, gxv, gxz, gyu, gyv, gyz,
                                &sx, &tx, &sy, &ty);
            gxu = sx;
            gxv = tx;
            gyu = sy;
            gyv = ty;
        }
        std::string bias_arg = "0.000000e+00";
        if (opinfo.has_bias) {
            Emitted bias_val;
            if (!operand(opinfo.bias_id, &bias_val, error)) return false;
            if (bias_val.is_vector() || bias_val.ty != "float")
                return fail(error,
                            std::string(what) +
                                " Bias operand must be a 32-bit float scalar");
            bias_arg = bias_val.text;
        }
        std::string min_lod_arg = "0.000000e+00";
        if (opinfo.has_min_lod) {
            Emitted min_lod_val;
            if (!operand(opinfo.minlod_id, &min_lod_val, error)) return false;
            if (min_lod_val.is_vector() || min_lod_val.ty != "float")
                return fail(error,
                            std::string(what) +
                                " MinLod operand must be a 32-bit float "
                                "scalar");
            min_lod_arg = min_lod_val.text;
        }
        const bool has_min_lod = opinfo.has_min_lod;

        Emitted out;
        const bool int_result = image.sampled_int;
        out.ty = int_result ? "i32" : "float";
        out.uniform = false;
        const std::string desc = image.tex_desc;
        std::string cx = coord.comp(0).text;
        std::string cy =
            one_d ? std::string("0.000000e+00") : coord.comp(1).text;
        std::string cz =
            (cube || volume) ? coord.comp(2).text : std::string();
        const std::string layer =
            arrayed
                ? clamp_sampled_layer(
                      coord.comp(one_d ? 1u : (cube ? 3u : 2u)).text, desc,
                      cube)
                : std::string();
        const std::string lod = use_txl ? lod_val.text : std::string();
        const bool lod0_form = explicit_lod && !use_explicit_grad;

        auto flit = [&](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        auto fmul = [&](const std::string& a, const std::string& b) {
            return tmp_expr("fmul float " + a + ", " + b);
        };
        auto fadd = [&](const std::string& a, const std::string& b) {
            return tmp_expr("fadd float " + a + ", " + b);
        };

        // Level-0 sampling (constant Lod 0, or an implicit sample in a stage
        // without derivatives) uses the base mip dimensions, which are
        // exactly the selected-level dimensions, so a normalized texel offset
        // is exact.  Fragment implicit integer sampling and any MinLod
        // operand go through the mip-selecting path below.
        const bool implicit_level0 =
            !explicit_lod && int_result && !fragment_derivatives;
        const bool simple_level0 =
            has_offset &&
            (implicit_level0 ||
             (!use_explicit_grad && explicit_lod && !use_txl &&
              !has_min_lod));
        if (has_offset && simple_level0) {
            const std::string width_i = tmp_expr(
                "call i32 @aurora.texture_width(i32 " + desc + ")");
            const std::string height_i = tmp_expr(
                "call i32 @aurora.texture_height(i32 " + desc + ")");
            const std::string offx = offset_normalized_component(
                off_comps[0], off_signed, width_i);
            cx = fadd(cx, offx);
            if (!one_d) {
                const std::string offy = offset_normalized_component(
                    off_comps[1], off_signed, height_i);
                cy = fadd(cy, offy);
            }
            if (volume) {
                const std::string depth_i = tmp_expr(
                    "call i32 @aurora.texture_depth(i32 " + desc + ")");
                const std::string offz = offset_normalized_component(
                    off_comps[2], off_signed, depth_i);
                cz = fadd(cz, offz);
            }
        }

        // Mip-dependent sampling with a texel offset or shaderResourceMinLod:
        // compute the selected mip level(s) and normalize any offset in each
        // selected level's dimensions, then issue one existing
        // TEX/TEX.GRAD/TXL sample per selected level and blend in the shader.
        // This keeps offsets and MinLod exact across mipmapped/trilinear
        // lookups on both RefBackend and RTL.
        if ((has_offset || has_min_lod) && !simple_level0) {
            ImageOffsetDescInfo di;
            if (!image_offset_desc_info(desc, &di, error)) return false;
            const std::string width_i = tmp_expr(
                "call i32 @aurora.texture_width(i32 " + desc + ")");
            const std::string height_i = tmp_expr(
                "call i32 @aurora.texture_height(i32 " + desc + ")");
            const std::string depth_i =
                volume ? tmp_expr(
                             "call i32 @aurora.texture_depth(i32 " + desc +
                             ")")
                       : std::string();
            const std::string width_f = tmp_expr(
                "uitofp i32 " + width_i + " to float");
            const std::string height_f = tmp_expr(
                "uitofp i32 " + height_i + " to float");
            ImageOffsetLevels lv;
            std::string rho = "0.000000e+00";
            std::string orig_mag;
            const bool grad_path = !explicit_lod || use_explicit_grad;
            if (!grad_path) {
                const std::string lraw = lod_val.text;
                const std::string lbits =
                    tmp_expr("bitcast float " + lraw + " to i32");
                const std::string labs =
                    tmp_expr("and i32 " + lbits + ", 2147483647");
                const std::string lfinite =
                    tmp_expr("icmp ult i32 " + labs + ", 2139095040");
                const std::string lfix = tmp_expr(
                    "select i1 " + lfinite + ", float " + lraw +
                    ", float 0.000000e+00");
                orig_mag = tmp_expr(
                    "fcmp ole float " + lfix + ", 0.000000e+00");
                std::string lcl = lfix;
                if (has_min_lod)
                    lcl = tmp_expr(
                        "call float @aurora.fmax(float " + lcl +
                        ", float " + min_lod_arg + ")");
                lcl = tmp_expr(
                    "call float @aurora.fmax(float " + lcl +
                    ", float 0.000000e+00)");
                lcl = tmp_expr(
                    "call float @aurora.fmin(float " + lcl +
                    ", float 32.000000e+00)");
                const std::string lmul =
                    fmul(lcl, flit(65536.0f));
                const std::string lfl =
                    tmp_expr("call float @aurora.ffloor(float " + lmul + ")");
                const std::string lq0 =
                    tmp_expr("fptosi float " + lfl + " to i32");
                const std::string bias_q16 =
                    tmp_expr("shl i32 " + di.bias_q44 + ", 12");
                const std::string lq_i =
                    tmp_expr("add i32 " + lq0 + ", " + bias_q16);
                if (!image_offset_levels(di, lq_i, &lv, error)) return false;
            } else {
                auto fabs = [&](const std::string& x) {
                    const std::string ax = tmp_expr(
                        "call float @aurora.fabs(float " + x + ")");
                    return tmp_expr(
                        "call float @aurora.fmin(float " + ax +
                        ", float 64.000000e+00)");
                };
                auto fmax2 = [&](const std::string& a, const std::string& b) {
                    return tmp_expr("call float @aurora.fmax(float " + a +
                                    ", float " + b + ")");
                };
                const std::string rux = fmul(fabs(gxu), width_f);
                const std::string ruy = fmul(fabs(gyu), width_f);
                if (one_d) {
                    rho = fmax2(rux, ruy);
                } else {
                    const std::string rvx = fmul(fabs(gxv), height_f);
                    const std::string rvy = fmul(fabs(gyv), height_f);
                    if (has_min_lod) {
                        // Match the explicit-LOD reference contract: Euclidean
                        // derivative magnitude per screen axis (2D, plus W on
                        // volume descriptors) instead of the TMU L-infinity
                        // approximation, because this path selects the mip in
                        // shader arithmetic.
                        const std::string dx2 =
                            fadd(fmul(rux, rux), fmul(rvx, rvx));
                        const std::string dy2 =
                            fadd(fmul(ruy, ruy), fmul(rvy, rvy));
                        std::string dx2f = dx2;
                        std::string dy2f = dy2;
                        if (volume) {
                            const std::string depth_f = tmp_expr(
                                "uitofp i32 " + depth_i + " to float");
                            const std::string rwx =
                                fmul(fabs(gxw), depth_f);
                            const std::string rwy =
                                fmul(fabs(gyw), depth_f);
                            dx2f = fadd(dx2f, fmul(rwx, rwx));
                            dy2f = fadd(dy2f, fmul(rwy, rwy));
                        }
                        const std::string dxm = tmp_expr(
                            "call float @aurora.fsqrt(float " + dx2f +
                            ")");
                        const std::string dym = tmp_expr(
                            "call float @aurora.fsqrt(float " + dy2f +
                            ")");
                        rho = fmax2(dxm, dym);
                    } else {
                        rho = fmax2(fmax2(rux, rvx), fmax2(ruy, rvy));
                        if (volume) {
                            const std::string depth_f = tmp_expr(
                                "uitofp i32 " + depth_i + " to float");
                            const std::string rwx =
                                fmul(fabs(gxw), depth_f);
                            const std::string rwy =
                                fmul(fabs(gyw), depth_f);
                            rho = fmax2(rho, fmax2(rwx, rwy));
                        }
                    }
                }
                orig_mag = tmp_expr(
                    "fcmp ole float " + rho + ", " + flit(1.0f));
                std::string lod_raw = tmp_expr(
                    "call float @aurora.fmax(float " +
                    emit_float_log2(rho) + ", float -128.000000e+00)");
                std::string lod_f = fadd(lod_raw, di.bias_level);
                lod_f = fadd(lod_f, bias_arg);
                if (has_min_lod)
                    lod_f = tmp_expr(
                        "call float @aurora.fmax(float " + lod_f +
                        ", float " + min_lod_arg + ")");
                const std::string lmul = fmul(lod_f, flit(65536.0f));
                const std::string lfl =
                    tmp_expr("call float @aurora.ffloor(float " + lmul + ")");
                const std::string lq0 =
                    tmp_expr("fptosi float " + lfl + " to i32");
                if (!image_offset_levels(di, lq0, &lv, error)) return false;
            }
            auto level_coord = [&](const std::string& k_i, std::string* xo,
                                   std::string* yo, std::string* zo) {
                *xo = cx;
                *yo = cy;
                *zo = cz;
                if (!has_offset) return;
                const std::string lw_i =
                    offset_level_dim(width_i, k_i);
                const std::string offx = offset_normalized_component(
                    off_comps[0], off_signed, lw_i);
                *xo = fadd(cx, offx);
                if (one_d) {
                    *yo = cy;
                } else {
                    const std::string lh_i =
                        offset_level_dim(height_i, k_i);
                    const std::string offy = offset_normalized_component(
                        off_comps[1], off_signed, lh_i);
                    *yo = fadd(cy, offy);
                }
                if (volume) {
                    const std::string ld_i =
                        offset_level_dim(depth_i, k_i);
                    const std::string offz = offset_normalized_component(
                        off_comps[2], off_signed, ld_i);
                    *zo = fadd(cz, offz);
                }
            };
            auto target_lod = [&](const std::string& k_i) {
                const std::string kf =
                    tmp_expr("sitofp i32 " + k_i + " to float");
                const std::string base = tmp_expr(
                    "fsub float " + kf + ", " + di.bias_level);
                const std::string k_is0 =
                    tmp_expr("icmp eq i32 " + k_i + ", 0");
                const std::string mag0 =
                    tmp_expr("and i1 " + k_is0 + ", " + orig_mag);
                const std::string tuned = tmp_expr(
                    "select i1 " + mag0 + ", float " + flit(-0.0005f) +
                    ", float " + flit(0.0002f));
                return tmp_expr("fadd float " + base + ", " + tuned);
            };
            const std::string txl_ret = int_result ? "i32" : "float";
            auto emit_txl = [&](const std::string& x, const std::string& y,
                                const std::string& z,
                                const std::string& lod_use,
                                const std::string& ci) {
                if (volume)
                    return tmp_expr(
                        "call " + txl_ret +
                        (int_result ? " @aurora.texture_sample_lod_i32_3d(i32 "
                                    : " @aurora.texture_sample_lod_3d(i32 ") +
                        desc + ", float " + x + ", float " + y +
                        ", float " + z + ", float " + lod_use +
                        ", i32 " + ci + ")");
                if (cube)
                    return tmp_expr(
                        arrayed
                            ? "call " + txl_ret +
                                  (int_result
                                       ? " @aurora.texture_sample_lod_i32_cube_array(i32 "
                                       : " @aurora.texture_sample_lod_cube_array(i32 ") +
                                  desc + ", float " + x + ", float " + y +
                                  ", float " + z + ", float " + layer +
                                  ", float " + lod_use + ", i32 " + ci + ")"
                            : "call " + txl_ret +
                                  (int_result
                                       ? " @aurora.texture_sample_lod_i32_cube("
                                       : " @aurora.texture_sample_lod_cube(") +
                                  "i32 " + desc + ", float " + x + ", float " +
                                  y + ", float " + z + ", float " + lod_use +
                                  ", i32 " + ci + ")");
                if (arrayed)
                    return tmp_expr(
                        "call " + txl_ret +
                        (int_result
                             ? " @aurora.texture_sample_lod_i32_array(i32 "
                             : " @aurora.texture_sample_lod_array(i32 ") +
                        desc + ", float " + x + ", float " + y +
                        ", float " + layer + ", float " + lod_use +
                        ", i32 " + ci + ")");
                return tmp_expr(
                    "call " + txl_ret +
                    (int_result ? " @aurora.texture_sample_lod_i32(i32 "
                                : " @aurora.texture_sample_lod(i32 ") +
                    desc + ", float " + x + ", float " + y + ", float " +
                    lod_use + ", i32 " + ci + ")");
            };
            // Emit each selected mip level in its own phase so only one
            // level's coordinate/lod live set overlaps the other.  Integer
            // formats use nearest mipmapMode (no trilinear flag) so only the
            // single selected level is fetched and returned as raw i32 words.
            if (int_result) {
                std::string xa, ya, za;
                level_coord(lv.a_i, &xa, &ya, &za);
                const std::string lod_a = target_lod(lv.a_i);
                for (uint32_t c = 0; c < 4; ++c) {
                    Emitted ce;
                    ce.ty = "i32";
                    ce.uniform = false;
                    ce.text = emit_txl(xa, ya, za, lod_a,
                                       std::to_string(c));
                    out.comps.push_back(ce);
                }
                values_[result_id] = out;
                return true;
            }
            std::string xa, ya, za;
            level_coord(lv.a_i, &xa, &ya, &za);
            const std::string lod_a = target_lod(lv.a_i);
            std::vector<std::string> va_vals;
            for (uint32_t c = 0; c < 4; ++c)
                va_vals.push_back(emit_txl(
                    xa, ya, za, lod_a, std::to_string(c)));
            std::string xb, yb, zb;
            level_coord(lv.b_i, &xb, &yb, &zb);
            const std::string lod_b = target_lod(lv.b_i);
            for (uint32_t c = 0; c < 4; ++c) {
                const std::string vb = emit_txl(
                    xb, yb, zb, lod_b, std::to_string(c));
                const std::string diff =
                    tmp_expr("fsub float " + vb + ", " + va_vals[c]);
                const std::string scal = fmul(lv.weight_f, diff);
                Emitted ce;
                ce.ty = "float";
                ce.uniform = false;
                ce.text = fadd(va_vals[c], scal);
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
        }

        for (uint32_t c = 0; c < 4; ++c) {
            Emitted ce;
            ce.ty = out.ty;
            ce.uniform = false;
            const std::string ci = std::to_string(c);
            if (int_result) {
                const bool grad_form =
                    use_explicit_grad ||
                    (!explicit_lod && fragment_derivatives);
                if (use_txl) {
                    if (volume) {
                        ce.text = tmp_expr(
                            "call i32 @aurora.texture_sample_lod_i32_3d(i32 " +
                            desc + ", float " + cx + ", float " + cy +
                            ", float " + cz + ", float " + lod + ", i32 " +
                            ci + ")");
                    } else if (cube) {
                        ce.text = tmp_expr(
                            arrayed
                                ? "call i32 "
                                  "@aurora.texture_sample_lod_i32_cube_array("
                                  "i32 " + desc + ", float " + cx +
                                      ", float " + cy + ", float " + cz +
                                      ", float " + layer + ", float " + lod +
                                      ", i32 " + ci + ")"
                                : "call i32 @aurora.texture_sample_lod_i32_cube("
                                  "i32 " + desc + ", float " + cx +
                                      ", float " + cy + ", float " + cz +
                                      ", float " + lod + ", i32 " + ci + ")");
                    } else if (arrayed) {
                        ce.text = tmp_expr(
                            "call i32 @aurora.texture_sample_lod_i32_array("
                            "i32 " + desc + ", float " + cx + ", float " +
                            cy + ", float " + layer + ", float " + lod +
                            ", i32 " + ci + ")");
                    } else {
                        ce.text = tmp_expr(
                            "call i32 @aurora.texture_sample_lod_i32(i32 " +
                            desc + ", float " + cx + ", float " + cy +
                            ", float " + lod + ", i32 " + ci + ")");
                    }
                } else if (grad_form) {
                    if (volume) {
                        ce.text = tmp_expr(
                            "call i32 @aurora.texture_sample_grad_i32_3d(i32 " +
                            desc + ", float " + cx + ", float " + cy +
                            ", float " + cz + ", float " + gxu +
                            ", float " + gxv + ", float " + gyu +
                            ", float " + gyv + ", float " + gxw +
                            ", float " + gyw + ", i32 " + ci + ", float " +
                            bias_arg + ")");
                    } else if (cube) {
                        ce.text = tmp_expr(
                            arrayed
                                ? "call i32 "
                                  "@aurora.texture_sample_grad_i32_cube_array("
                                  "i32 " + desc + ", float " + cx +
                                      ", float " + cy + ", float " + cz +
                                      ", float " + layer + ", float " + gxu +
                                      ", float " + gxv + ", float " + gyu +
                                      ", float " + gyv + ", i32 " + ci +
                                      ", float " + bias_arg + ")"
                                : "call i32 "
                                  "@aurora.texture_sample_grad_i32_cube(i32 " +
                                  desc + ", float " + cx + ", float " + cy +
                                  ", float " + cz + ", float " + gxu +
                                  ", float " + gxv + ", float " + gyu +
                                  ", float " + gyv + ", i32 " + ci +
                                  ", float " + bias_arg + ")");
                    } else if (arrayed) {
                        ce.text = tmp_expr(
                            "call i32 @aurora.texture_sample_grad_i32_array("
                            "i32 " + desc + ", float " + cx + ", float " +
                            cy + ", float " + layer + ", float " + gxu +
                            ", float " + gxv + ", float " + gyu +
                            ", float " + gyv + ", i32 " + ci + ", float " +
                            bias_arg + ")");
                    } else {
                        ce.text = tmp_expr(
                            "call i32 @aurora.texture_sample_grad_i32(i32 " +
                            desc + ", float " + cx + ", float " + cy +
                            ", float " + gxu + ", float " + gxv +
                            ", float " + gyu + ", float " + gyv +
                            ", i32 " + ci + ", float " + bias_arg + ")");
                    }
                } else if (volume) {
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
                              ", float " + gyw + ", i32 " + ci + ", float " +
                              bias_arg + ")");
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
                                     ", i32 " + ci + ", float " + bias_arg + ")"
                               : "call float "
                                 "@aurora.texture_sample_grad_cube(i32 " +
                                     desc + ", float " + cx + ", float " + cy +
                                     ", float " + cz + ", float " + gxu +
                                     ", float " + gxv + ", float " + gyu +
                                     ", float " + gyv + ", i32 " + ci +
                                     ", float " + bias_arg + ")"));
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
                              ", float " + gyv + ", i32 " + ci + ", float " +
                              bias_arg + ")");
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
                              ", i32 " + ci + ", float " + bias_arg + ")");
            }
            out.comps.push_back(ce);
        }
        values_[result_id] = out;
        return true;
    }

    bool Frontend::image_sample_dref(const Insn& ins, bool explicit_lod,
                           std::string* error) {
        const bool projected =
            ins.op == OpImageSampleProjDrefImplicitLod ||
            ins.op == OpImageSampleProjDrefExplicitLod;
        const char* what =
            projected
                ? (explicit_lod ? "OpImageSampleProjDrefExplicitLod"
                                : "OpImageSampleProjDrefImplicitLod")
                : (explicit_lod ? "OpImageSampleDrefExplicitLod"
                                : "OpImageSampleDrefImplicitLod");
        if (ins.args.size() < 5)
            return fail(error, std::string("malformed ") + what);
        const Type* rt = type_of(ins.args[0]);
        if (!rt || rt->kind != Type::Float || rt->width != 32)
            return fail(error, std::string(what) +
                                   " result must be a 32-bit float scalar");
        const uint32_t result_id = ins.args[1];
        Emitted image, source_coord, dref;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &source_coord, error) ||
            !operand(ins.args[4], &dref, error))
            return false;
        if (!image.sampled_image || image.image_only)
            return fail(error, std::string(what) +
                                   " requires a loaded combined "
                                   "`sampler2DShadow`");
        if (image.sampled_ms)
            return fail(error, std::string(what) +
                                   " is not supported for multisampled "
                                   "sampled images (multisampled depth "
                                   "sampling is not implemented)");
        if (image.sampled_int)
            return fail(error, std::string(what) +
                                   " requires a float sampled image "
                                   "(sampler2DShadow)");
        const bool arrayed = image.sampled_arrayed;
        const bool cube = image.sampled_cube;
        const bool volume = image.sampled_volume;
        const bool one_d = image.sampled_1d;
        if (projected && (arrayed || cube))
            return fail(error, std::string(what) +
                                   " is only defined for non-arrayed 1D/2D/3D "
                                   "images (Arrayed/Cube projection is not "
                                   "valid SPIR-V)");
        const uint32_t coord_min =
            projected
                ? (one_d ? 1u : (volume ? 3u : 2u))
                : (one_d ? (arrayed ? 2u : 1u)
                         : (volume ? 3u
                                   : ((cube ? 3u : 2u) + (arrayed ? 1u : 0u))));
        const uint32_t coord_need =
            projected ? coord_min + 1u : coord_min;
        const bool coord_shape_ok =
            projected
                ? (source_coord.is_vector() &&
                   source_coord.count() >= coord_need)
                : (coord_min == 1u
                       ? (!source_coord.is_vector() ||
                          source_coord.count() >= 1u)
                       : (source_coord.is_vector() &&
                          source_coord.count() >= coord_min));
        if (!coord_shape_ok)
            return fail(error, std::string(what) +
                                   " coordinate must be a " +
                                   (projected ? "vector with (u[, v] [, w], q) components"
                                              : (one_d ? (arrayed
                                                              ? "vec3 (u, layer, ref)"
                                                              : "scalar float (u)")
                                                        : (volume ? "vec3 (u, v, w)"
                                                                  : (cube ? (arrayed
                                                                                 ? "vec4 (x, y, z, layer)"
                                                                                 : "vec3 (x, y, z)")
                                                                           : (arrayed
                                                                                  ? "vec3/vec4 (u, v, layer...)"
                                                                                  : "vec2"))))));
        for (uint32_t k = 0; k < coord_need; ++k)
            if (source_coord.comp(k).ty != "float")
                return fail(error, std::string(what) +
                                       " coordinate components must be "
                                       "32-bit float");
        if (dref.ty != "float")
            return fail(error, std::string(what) +
                                   " reference must be a float");

        ImageOperandInfo opinfo;
        if (!parse_image_sample_operands(ins, 5, explicit_lod, what, &opinfo,
                                         error))
            return false;
        bool use_explicit_grad = opinfo.has_grad;

        Emitted coord = source_coord;
        Emitted proj_q;
        std::string proj_invq;
        std::string dref_text = dref.text;
        if (projected) {
            proj_q = source_coord.comp(coord_min);
            if (proj_q.float_constant && proj_q.float_value != 0.0f &&
                std::isfinite(proj_q.float_value)) {
                const float inv = 1.0f / proj_q.float_value;
                uint32_t bits = 0;
                std::memcpy(&bits, &inv, 4);
                proj_invq = float_literal_bits(bits);
            } else {
                proj_invq = emit_soft_recip(proj_q.text);
            }
            Emitted pc;
            pc.ty = "float";
            pc.uniform = source_coord.uniform;
            for (uint32_t k = 0; k < coord_min; ++k) {
                Emitted ce;
                ce.ty = "float";
                ce.uniform = source_coord.comp(k).uniform;
                ce.text = tmp_expr("fmul float " + source_coord.comp(k).text +
                                   ", " + proj_invq);
                pc.comps.push_back(ce);
            }
            coord = pc;
            dref_text = tmp_expr("fmul float " + dref.text + ", " +
                                 proj_invq);
        }

        Emitted gradx, grady;
        Emitted lod_val;
        bool use_txl_dref = false;
        if (explicit_lod && !use_explicit_grad) {
            if (!operand(opinfo.lod_id, &lod_val, error)) return false;
            if (lod_val.is_vector() || lod_val.ty != "float")
                return fail(error,
                            std::string(what) +
                                " Lod operand must be a 32-bit float scalar");
            uint32_t bits = 0;
            if (!constant_u32(opinfo.lod_id, &bits) || bits != 0u) {
                use_txl_dref = true;
                // Nonzero/dynamic explicit Lod Dref sampling uses native
                // compare TXL for the bounded non-cube forms (reference in
                // ra+3, explicit Lod in ra+2).  Cube/cube-array and the
                // offset/MinLod-lowered forms keep the bounded compare
                // TEX.GRAD / TEX.CUBE synthesized-LOD footprint below.
            }
        }
        if (use_explicit_grad) {
            if (!operand(opinfo.gradx_id, &gradx, error) ||
                !operand(opinfo.grady_id, &grady, error))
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

        std::vector<Emitted> off_comps;
        bool off_signed = false;
        bool off_all_zero = true;
        bool has_offset = false;
        if (opinfo.has_offset) {
            if (cube)
                return fail(error,
                            std::string(what) +
                                " ConstOffset/Offset is not valid for Cube "
                                "images");
            const uint32_t need_off =
                one_d ? 1u : (volume ? 3u : 2u);
            if (!validate_image_offset_operand(opinfo.offset_id, need_off,
                                               what, &off_comps, &off_signed,
                                               &off_all_zero, error))
                return false;
            has_offset = !off_all_zero;
        }

        std::string gxu = "0.000000e+00", gxv = "0.000000e+00";
        std::string gyu = "0.000000e+00", gyv = "0.000000e+00";
        std::string gxz = "0.000000e+00", gyz = "0.000000e+00";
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
            if (volume || cube) {
                gxz = gradx.comp(2).text;
                gyz = grady.comp(2).text;
            }
            if (volume) {
                gxw = gradx.comp(2).text;
                gyw = grady.comp(2).text;
            }
        } else if (!explicit_lod) {
            bool ok_grad = false;
            if (projected) {
                ok_grad =
                    one_d
                        ? (projected_derivative(source_coord.comp(0), proj_q,
                                                proj_invq, false, what, &gxu,
                                                error) &&
                           projected_derivative(source_coord.comp(0), proj_q,
                                                proj_invq, true, what, &gyu,
                                                error))
                        : (projected_derivative(source_coord.comp(0), proj_q,
                                                proj_invq, false, what, &gxu,
                                                error) &&
                           projected_derivative(source_coord.comp(1), proj_q,
                                                proj_invq, false, what, &gxv,
                                                error) &&
                           projected_derivative(source_coord.comp(0), proj_q,
                                                proj_invq, true, what, &gyu,
                                                error) &&
                           projected_derivative(source_coord.comp(1), proj_q,
                                                proj_invq, true, what, &gyv,
                                                error));
            } else {
                ok_grad =
                    one_d
                        ? (value_derivative(coord.comp(0), false, &gxu, error) &&
                           value_derivative(coord.comp(0), true, &gyu, error))
                        : (value_derivative(coord.comp(0), false, &gxu, error) &&
                           value_derivative(coord.comp(1), false, &gxv, error) &&
                           value_derivative(coord.comp(0), true, &gyu, error) &&
                           value_derivative(coord.comp(1), true, &gyv, error));
            }
            if (one_d) {
                gxv = "0.000000e+00";
                gyv = "0.000000e+00";
            }
            if (volume) {
                std::string ex, ey, derr;
                if (projected) {
                    if (projected_derivative(source_coord.comp(2), proj_q,
                                             proj_invq, false, what, &ex,
                                             &derr) &&
                        projected_derivative(source_coord.comp(2), proj_q,
                                             proj_invq, true, what, &ey,
                                             &derr)) {
                        gxw = ex;
                        gyw = ey;
                    }
                } else if (value_derivative(coord.comp(2), false, &ex, &derr) &&
                           value_derivative(coord.comp(2), true, &ey, &derr)) {
                    gxw = ex;
                    gyw = ey;
                }
            }
            if (cube) {
                std::string ex, ey;
                if (value_derivative(coord.comp(2), false, &ex, error) &&
                    value_derivative(coord.comp(2), true, &ey, error)) {
                    gxz = ex;
                    gyz = ey;
                } else if (!(coord.comp(2).uniform ||
                             coord.comp(2).float_constant)) {
                    ok_grad = false;
                }
            }
            if (!ok_grad)
                return fail(error,
                            std::string(what) +
                                " needs the fragment UV derivatives, but the "
                                "sampled coordinate is not a direct "
                                "smooth/noperspective fragment input (or a "
                                "linear expression of one)");
        }
        if (cube && (use_explicit_grad || !explicit_lod)) {
            std::string sx, tx, sy, ty;
            cube_face_gradients(coord, gxu, gxv, gxz, gyu, gyv, gyz,
                                &sx, &tx, &sy, &ty);
            gxu = sx;
            gxv = tx;
            gyu = sy;
            gyv = ty;
        }
        std::string bias_arg = "0.000000e+00";
        if (opinfo.has_bias) {
            Emitted bias_val;
            if (!operand(opinfo.bias_id, &bias_val, error)) return false;
            if (bias_val.is_vector() || bias_val.ty != "float")
                return fail(error,
                            std::string(what) +
                                " Bias operand must be a 32-bit float scalar");
            bias_arg = bias_val.text;
        }
        std::string min_lod_arg = "0.000000e+00";
        if (opinfo.has_min_lod) {
            Emitted min_lod_val;
            if (!operand(opinfo.minlod_id, &min_lod_val, error)) return false;
            if (min_lod_val.is_vector() || min_lod_val.ty != "float")
                return fail(error,
                            std::string(what) +
                                " MinLod operand must be a 32-bit float "
                                "scalar");
            min_lod_arg = min_lod_val.text;
        }
        const bool has_min_lod = opinfo.has_min_lod;
        // Native compare TXL is defined for the non-cube explicit-Lod forms
        // without Offset/MinLod (those need per-level coordinate clamping or
        // shader-side LOD folding and stay on the synthesized compare path).
        const bool native_txl_dref =
            use_txl_dref && !cube && !has_offset && !has_min_lod;
        const bool synth_txl_dref = use_txl_dref && !native_txl_dref;
        Emitted out;
        out.ty = "float";
        out.uniform = false;
        const std::string desc = image.tex_desc;
        std::string cx = coord.comp(0).text;
        std::string cy =
            one_d ? std::string("0.000000e+00") : coord.comp(1).text;
        std::string cz =
            (cube || volume) ? coord.comp(2).text : std::string();
        const std::string layer =
            arrayed
                ? clamp_sampled_layer(
                      coord.comp(one_d ? 1u : (cube ? 3u : 2u)).text, desc,
                      cube)
                : std::string();

        auto flit = [&](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        auto fmul = [&](const std::string& a, const std::string& b) {
            return tmp_expr("fmul float " + a + ", " + b);
        };
        auto fadd = [&](const std::string& a, const std::string& b) {
            return tmp_expr("fadd float " + a + ", " + b);
        };

        const bool simple_level0 =
            has_offset && explicit_lod && !use_explicit_grad &&
            !use_txl_dref && !has_min_lod;
        if (has_offset && simple_level0) {
            const std::string width_i = tmp_expr(
                "call i32 @aurora.texture_width(i32 " + desc + ")");
            const std::string height_i = tmp_expr(
                "call i32 @aurora.texture_height(i32 " + desc + ")");
            const std::string offx = offset_normalized_component(
                off_comps[0], off_signed, width_i);
            cx = fadd(cx, offx);
            if (!one_d) {
                const std::string offy = offset_normalized_component(
                    off_comps[1], off_signed, height_i);
                cy = fadd(cy, offy);
            }
            if (volume) {
                const std::string depth_i = tmp_expr(
                    "call i32 @aurora.texture_depth(i32 " + desc + ")");
                const std::string offz = offset_normalized_component(
                    off_comps[2], off_signed, depth_i);
                cz = fadd(cz, offz);
            }
        }

        if ((has_offset || has_min_lod || synth_txl_dref) &&
            !simple_level0) {
            ImageOffsetDescInfo di;
            if (!image_offset_desc_info(desc, &di, error)) return false;
            const std::string width_i = tmp_expr(
                "call i32 @aurora.texture_width(i32 " + desc + ")");
            const std::string height_i = tmp_expr(
                "call i32 @aurora.texture_height(i32 " + desc + ")");
            const std::string depth_i =
                volume ? tmp_expr(
                             "call i32 @aurora.texture_depth(i32 " + desc +
                             ")")
                       : std::string();
            const std::string width_f = tmp_expr(
                "uitofp i32 " + width_i + " to float");
            const std::string height_f = tmp_expr(
                "uitofp i32 " + height_i + " to float");
            std::string rho = "0.000000e+00";
            std::string orig_mag;
            const bool grad_path = !explicit_lod || use_explicit_grad;
            ImageOffsetLevels lv;
            if (!grad_path) {
                const std::string lraw = lod_val.text;
                const std::string lbits =
                    tmp_expr("bitcast float " + lraw + " to i32");
                const std::string labs =
                    tmp_expr("and i32 " + lbits + ", 2147483647");
                const std::string lfinite =
                    tmp_expr("icmp ult i32 " + labs + ", 2139095040");
                const std::string lfix = tmp_expr(
                    "select i1 " + lfinite + ", float " + lraw +
                    ", float 0.000000e+00");
                orig_mag = tmp_expr(
                    "fcmp ole float " + lfix + ", 0.000000e+00");
                std::string lcl = lfix;
                if (has_min_lod)
                    lcl = tmp_expr(
                        "call float @aurora.fmax(float " + lcl +
                        ", float " + min_lod_arg + ")");
                lcl = tmp_expr(
                    "call float @aurora.fmax(float " + lcl +
                    ", float 0.000000e+00)");
                lcl = tmp_expr(
                    "call float @aurora.fmin(float " + lcl +
                    ", float 32.000000e+00)");
                const std::string lmul = fmul(lcl, flit(65536.0f));
                const std::string lfl =
                    tmp_expr("call float @aurora.ffloor(float " + lmul + ")");
                const std::string lq0 =
                    tmp_expr("fptosi float " + lfl + " to i32");
                const std::string bias_q16 =
                    tmp_expr("shl i32 " + di.bias_q44 + ", 12");
                const std::string lq_i =
                    tmp_expr("add i32 " + lq0 + ", " + bias_q16);
                if (!image_offset_levels(di, lq_i, &lv, error)) return false;
            } else {
                auto fabs = [&](const std::string& x) {
                    const std::string ax =
                        tmp_expr("call float @aurora.fabs(float " + x + ")");
                    return tmp_expr(
                        "call float @aurora.fmin(float " + ax +
                        ", float 64.000000e+00)");
                };
                auto fmax2 = [&](const std::string& a, const std::string& b) {
                    return tmp_expr("call float @aurora.fmax(float " + a +
                                    ", float " + b + ")");
                };
                const std::string rux = fmul(fabs(gxu), width_f);
                const std::string ruy = fmul(fabs(gyu), width_f);
                if (one_d) {
                    rho = fmax2(rux, ruy);
                } else {
                    const std::string rvx = fmul(fabs(gxv), height_f);
                    const std::string rvy = fmul(fabs(gyv), height_f);
                    if (has_min_lod) {
                        // Match the explicit-LOD reference contract: Euclidean
                        // derivative magnitude per screen axis (2D, plus W on
                        // volume descriptors) instead of the TMU L-infinity
                        // approximation, because this path selects the mip in
                        // shader arithmetic.
                        const std::string dx2 =
                            fadd(fmul(rux, rux), fmul(rvx, rvx));
                        const std::string dy2 =
                            fadd(fmul(ruy, ruy), fmul(rvy, rvy));
                        std::string dx2f = dx2;
                        std::string dy2f = dy2;
                        if (volume) {
                            const std::string depth_f = tmp_expr(
                                "uitofp i32 " + depth_i + " to float");
                            const std::string rwx =
                                fmul(fabs(gxw), depth_f);
                            const std::string rwy =
                                fmul(fabs(gyw), depth_f);
                            dx2f = fadd(dx2f, fmul(rwx, rwx));
                            dy2f = fadd(dy2f, fmul(rwy, rwy));
                        }
                        const std::string dxm = tmp_expr(
                            "call float @aurora.fsqrt(float " + dx2f +
                            ")");
                        const std::string dym = tmp_expr(
                            "call float @aurora.fsqrt(float " + dy2f +
                            ")");
                        rho = fmax2(dxm, dym);
                    } else {
                        rho = fmax2(fmax2(rux, rvx), fmax2(ruy, rvy));
                        if (volume) {
                            const std::string depth_f = tmp_expr(
                                "uitofp i32 " + depth_i + " to float");
                            const std::string rwx =
                                fmul(fabs(gxw), depth_f);
                            const std::string rwy =
                                fmul(fabs(gyw), depth_f);
                            rho = fmax2(rho, fmax2(rwx, rwy));
                        }
                    }
                }
                orig_mag = tmp_expr(
                    "fcmp ole float " + rho + ", " + flit(1.0f));
                std::string lod_raw = tmp_expr(
                    "call float @aurora.fmax(float " +
                    emit_float_log2(rho) + ", float -128.000000e+00)");
                std::string lod_f = fadd(lod_raw, di.bias_level);
                lod_f = fadd(lod_f, bias_arg);
                if (has_min_lod)
                    lod_f = tmp_expr(
                        "call float @aurora.fmax(float " + lod_f +
                        ", float " + min_lod_arg + ")");
                const std::string lmul = fmul(lod_f, flit(65536.0f));
                const std::string lfl =
                    tmp_expr("call float @aurora.ffloor(float " + lmul + ")");
                const std::string lq0 =
                    tmp_expr("fptosi float " + lfl + " to i32");
                if (!image_offset_levels(di, lq0, &lv, error)) return false;
            }
            auto level_coord = [&](const std::string& k_i, std::string* xo,
                                   std::string* yo, std::string* zo) {
                *xo = cx;
                *yo = cy;
                *zo = cz;
                if (!has_offset) return;
                const std::string lw_i = offset_level_dim(width_i, k_i);
                const std::string offx = offset_normalized_component(
                    off_comps[0], off_signed, lw_i);
                *xo = fadd(cx, offx);
                if (one_d) {
                    *yo = cy;
                } else {
                    const std::string lh_i =
                        offset_level_dim(height_i, k_i);
                    const std::string offy = offset_normalized_component(
                        off_comps[1], off_signed, lh_i);
                    *yo = fadd(cy, offy);
                }
                if (volume) {
                    const std::string ld_i =
                        offset_level_dim(depth_i, k_i);
                    const std::string offz = offset_normalized_component(
                        off_comps[2], off_signed, ld_i);
                    *zo = fadd(cz, offz);
                }
            };
            auto target_lod = [&](const std::string& k_i) {
                const std::string kf =
                    tmp_expr("sitofp i32 " + k_i + " to float");
                const std::string base = tmp_expr(
                    "fsub float " + kf + ", " + di.bias_level);
                const std::string k_is0 =
                    tmp_expr("icmp eq i32 " + k_i + ", 0");
                const std::string mag0 =
                    tmp_expr("and i1 " + k_is0 + ", " + orig_mag);
                const std::string tuned = tmp_expr(
                    "select i1 " + mag0 + ", float " + flit(-0.0005f) +
                    ", float " + flit(0.0002f));
                return tmp_expr("fadd float " + base + ", " + tuned);
            };
            auto emit_dref_level = [&](const std::string& k_i,
                                       const std::string& x,
                                       const std::string& y,
                                       const std::string& z) {
                const std::string tlod = target_lod(k_i);
                const std::string target_rho = exp2_expr(tlod);
                std::string sx, sy, tx, ty;
                std::string sw = "0.000000e+00";
                std::string tw = "0.000000e+00";
                if (grad_path) {
                    const std::string inv_rho = emit_soft_recip(rho, 2);
                    const std::string raw_scale = fmul(target_rho, inv_rho);
                    const std::string rho_zero = tmp_expr(
                        "fcmp oeq float " + rho + ", " + flit(0.0f));
                    const std::string scale = tmp_expr(
                        "select i1 " + rho_zero + ", float " + flit(1.0f) +
                        ", float " + raw_scale);
                    sx = fmul(gxu, scale);
                    sy = one_d ? std::string("0.000000e+00")
                               : fmul(gxv, scale);
                    tx = fmul(gyu, scale);
                    ty = one_d ? std::string("0.000000e+00")
                               : fmul(gyv, scale);
                    if (volume) {
                        sw = fmul(gxw, scale);
                        tw = fmul(gyw, scale);
                    }
                } else {
                    const std::string inv_width =
                        emit_soft_recip(width_f, 2);
                    const std::string inv_height =
                        emit_soft_recip(height_f, 2);
                    sx = fmul(target_rho, inv_width);
                    sy = "0.000000e+00";
                    tx = "0.000000e+00";
                    ty = one_d ? std::string("0.000000e+00")
                               : fmul(target_rho, inv_height);
                }
                if (volume)
                    return tmp_expr(
                        "call float @aurora.texture_sample_dref_grad_3d(i32 " +
                        desc + ", float " + x + ", float " + y +
                        ", float " + z + ", float " + sx + ", float " + sy +
                        ", float " + tx + ", float " + ty + ", float " + sw +
                        ", float " + tw + ", float " + dref_text +
                        ", float 0.000000e+00)");
                if (cube)
                    return tmp_expr(
                        arrayed
                            ? "call float "
                              "@aurora.texture_sample_dref_grad_cube_array("
                              "i32 " + desc + ", float " + x + ", float " +
                                  y + ", float " + z + ", float " + layer +
                                  ", float " + sx + ", float " + sy +
                                  ", float " + tx + ", float " + ty +
                                  ", float " + dref_text +
                                  ", float 0.000000e+00)"
                            : "call float "
                              "@aurora.texture_sample_dref_grad_cube(i32 " +
                                  desc + ", float " + x + ", float " + y +
                                  ", float " + z + ", float " + sx +
                                  ", float " + sy + ", float " + tx +
                                  ", float " + ty + ", float " + dref_text +
                                  ", float 0.000000e+00)");
                if (arrayed)
                    return tmp_expr(
                        "call float @aurora.texture_sample_dref_grad_array("
                        "i32 " + desc + ", float " + x + ", float " + y +
                        ", float " + layer + ", float " + sx + ", float " +
                        sy + ", float " + tx + ", float " + ty +
                        ", float " + dref_text + ", float 0.000000e+00)");
                return tmp_expr(
                    "call float @aurora.texture_sample_dref_grad(i32 " +
                    desc + ", float " + x + ", float " + y + ", float " + sx +
                    ", float " + sy + ", float " + tx + ", float " + ty +
                    ", float " + dref_text + ", float 0.000000e+00)");
            };
            std::string xa, ya, za;
            level_coord(lv.a_i, &xa, &ya, &za);
            const std::string va = emit_dref_level(lv.a_i, xa, ya, za);
            std::string xb, yb, zb;
            level_coord(lv.b_i, &xb, &yb, &zb);
            const std::string vb = emit_dref_level(lv.b_i, xb, yb, zb);
            const std::string diff =
                tmp_expr("fsub float " + vb + ", " + va);
            const std::string scal = fmul(lv.weight_f, diff);
            out.text = fadd(va, scal);
            values_[result_id] = out;
            return true;
        }

        if (!use_explicit_grad && explicit_lod) {
            if (native_txl_dref) {
                if (volume) {
                    out.text = tmp_expr(
                        "call float @aurora.texture_sample_dref_lod_3d(i32 " +
                        desc + ", float " + cx + ", float " + cy +
                        ", float " + cz + ", float " + lod_val.text +
                        ", float " + dref_text + ")");
                } else if (arrayed) {
                    out.text = tmp_expr(
                        "call float @aurora.texture_sample_dref_lod_array("
                        "i32 " + desc + ", float " + cx + ", float " + cy +
                        ", float " + layer + ", float " + lod_val.text +
                        ", float " + dref_text + ")");
                } else {
                    out.text = tmp_expr(
                        "call float @aurora.texture_sample_dref_lod(i32 " +
                        desc + ", float " + cx + ", float " + cy +
                        ", float " + lod_val.text + ", float " + dref_text +
                        ")");
                }
            } else if (volume) {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_3d(i32 " + desc +
                    ", float " + cx + ", float " + cy + ", float " + cz +
                    ", float " + dref_text + ")");
            } else if (cube) {
                out.text = tmp_expr(
                    arrayed
                        ? "call float @aurora.texture_sample_dref_cube_array("
                          "i32 " + desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + layer +
                              ", float " + dref_text + ")"
                        : "call float @aurora.texture_sample_dref_cube("
                          "i32 " + desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + dref_text + ")");
            } else {
                out.text = tmp_expr(
                    arrayed
                        ? "call float @aurora.texture_sample_dref_array(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + layer + ", float " + dref_text + ")"
                        : "call float @aurora.texture_sample_dref(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + dref_text + ")");
            }
        } else {
            if (volume) {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_grad_3d(i32 " +
                    desc + ", float " + cx + ", float " + cy + ", float " +
                    cz + ", float " + gxu + ", float " + gxv + ", float " +
                    gyu + ", float " + gyv + ", float " + gxw + ", float " +
                    gyw + ", float " + dref_text + ", float " + bias_arg +
                    ")");
            } else if (cube) {
                out.text = tmp_expr(
                    arrayed
                        ? "call float "
                          "@aurora.texture_sample_dref_grad_cube_array(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + layer +
                              ", float " + gxu + ", float " + gxv +
                              ", float " + gyu + ", float " + gyv +
                              ", float " + dref_text + ", float " + bias_arg +
                              ")"
                        : "call float "
                          "@aurora.texture_sample_dref_grad_cube(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + gxu +
                              ", float " + gxv + ", float " + gyu +
                              ", float " + gyv + ", float " + dref_text +
                              ", float " + bias_arg + ")");
            } else if (arrayed) {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_grad_array("
                    "i32 " + desc + ", float " + cx + ", float " + cy +
                    ", float " + layer + ", float " + gxu + ", float " + gxv +
                    ", float " + gyu + ", float " + gyv + ", float " +
                    dref_text + ", float " + bias_arg + ")");
            } else {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_grad(i32 " + desc +
                    ", float " + cx + ", float " + cy + ", float " + gxu +
                    ", float " + gxv + ", float " + gyu + ", float " + gyv +
                    ", float " + dref_text + ", float " + bias_arg + ")");
            }
        }
        values_[result_id] = out;
        return true;
    }

    // Bounded OpImageGather / OpImageDrefGather lowering.  Four TLD fetches
    // with compiler-side linear-footprint coordinate math, address wrapping,
    // border synthesis, view component swizzle and (for DrefGather) the
    // descriptor compare op.  The 48-byte TEX descriptor and AISA TEX/TLD
    // encoding are unchanged; DrefGather relies on the bounded B1 raw-depth
    // TLD path for compare-enabled R8/R16/D16/D32 descriptors and evaluates
    // the D32 IEEE or UNORM quantised reference compare in shader arithmetic.
    bool Frontend::image_gather(const Insn& ins, bool dref, std::string* error) {
        const char* what = dref ? "OpImageDrefGather" : "OpImageGather";
        if (ins.args.size() < 5)
            return fail(error, std::string("malformed ") + what);
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (!image.sampled_image || image.image_only || image.texel_buffer ||
            image.storage_image || image.sampled_subpass)
            return fail(error, std::string(what) +
                                   " requires a loaded combined sampled image "
                                   "(OpTypeSampledImage, Sampled=1)");
        if (image.sampled_volume)
            return fail(error, std::string(what) +
                                   " 3D image gather is not supported by the "
                                   "bounded subset");
        if (image.sampled_1d)
            return fail(error, std::string(what) +
                                   " 1D/1D-array image gather is not supported "
                                   "by the bounded subset");
        if (image.sampled_rect)
            return fail(error, std::string(what) +
                                   " rectangular (Dim=Rect) image gather is "
                                   "not supported by the bounded subset");
        if (image.sampled_ms)
            return fail(error, std::string(what) +
                                   " multisampled image gather is not "
                                   "supported by the bounded subset");
        if (dref) {
            if (!image.sampled_depth)
                return fail(error,
                            "OpImageDrefGather requires a depth/shadow sampled "
                            "image (OpTypeImage Depth=1)");
            if (image.sampled_int)
                return fail(error,
                            "OpImageDrefGather requires a float shadow "
                            "sampled image");
            if (!sampled_result_type(ins.args[0], false, false, what, error))
                return false;
        } else {
            if (image.sampled_depth)
                return fail(error,
                            "OpImageGather cannot sample a depth/shadow image "
                            "(use OpImageDrefGather)");
            if (!sampled_result_type(ins.args[0], image.sampled_int,
                                     image.sampled_signed, what, error))
                return false;
        }
        if (image.tex_desc.empty())
            return fail(error, std::string(what) +
                                   " sampled image has no descriptor slot");
        const bool immediate_desc = [](const std::string& d) {
            if (d.empty()) return false;
            for (char c : d)
                if (c < '0' || c > '9') return false;
            return true;
        }(image.tex_desc);
        if (!immediate_desc)
            return fail(error, std::string(what) +
                                   " requires a statically bound sampled-image "
                                   "descriptor slot (dynamic sampled-image "
                                   "arrays are not supported)");
        for (aurora::BindingSlot& b : bindings_) {
            if (b.set == image.binding_set &&
                b.binding == image.binding_binding &&
                b.kind == aurora::BindingSlot::Kind::SampledImage)
                b.uses_image_gather = true;
        }

        const bool cube = image.sampled_cube;
        const bool arrayed = image.sampled_arrayed;
        const uint32_t coord_need =
            cube ? (arrayed ? 4u : 3u) : (arrayed ? 3u : 2u);
        if (!coord.is_vector() || coord.count() < coord_need)
            return fail(error,
                        std::string(what) + " coordinate must be " +
                            (cube ? (arrayed ? "vec4 (x, y, z, layer)"
                                             : "vec3 (x, y, z)")
                                  : (arrayed ? "vec3 (u, v, layer)"
                                             : "vec2 (u, v)")));
        for (uint32_t k = 0; k < coord_need; ++k)
            if (coord.comp(k).ty != "float")
                return fail(error, std::string(what) +
                                       " coordinate components must be "
                                       "32-bit float");

        uint32_t component = 0;
        Emitted dref_val;
        if (dref) {
            if (!operand(ins.args[4], &dref_val, error)) return false;
            if (dref_val.is_vector() || dref_val.ty != "float")
                return fail(error,
                            "OpImageDrefGather Dref operand must be a 32-bit "
                            "float scalar");
        } else {
            const uint32_t comp_id = ins.args[4];
            const Type* ct = type_of(value_type_id(comp_id));
            if (!ct || ct->kind != Type::Int || ct->width != 32)
                return fail(error,
                            "OpImageGather Component operand must be a 32-bit "
                            "integer scalar");
            uint32_t raw = 0;
            if (!constant_u32(comp_id, &raw))
                return fail(error,
                            "OpImageGather Component operand must be a "
                            "constant instruction in 0..3 (VUID-04664)");
            if (raw > 3)
                return fail(error,
                            "OpImageGather Component operand must be in 0..3");
            component = raw;
        }

        // ImageOperands mask: gather supports only ConstOffset (0x8),
        // Offset (0x10) and ConstOffsets (0x20), mutually exclusive.
        enum class OffsetKind { None, ConstOffset, Offset, ConstOffsets };
        OffsetKind off_kind = OffsetKind::None;
        uint32_t off_id = 0;
        if (ins.args.size() > 5) {
            const uint32_t mask = ins.args[5];
            size_t idx = 6;
            if (mask == 0) {
                if (idx != ins.args.size())
                    return fail(error, std::string(what) +
                                           " has trailing operands after a "
                                           "zero image-operands mask");
            } else {
                constexpr uint32_t kOffsetBits = 0x8u | 0x10u | 0x20u;
                if (mask & ~kOffsetBits)
                    return fail(error,
                                std::string(what) +
                                    " image operands mask 0x" +
                                    [&] {
                                        char buf[16];
                                        std::snprintf(buf, sizeof buf, "%x",
                                                      mask & ~kOffsetBits);
                                        return std::string(buf);
                                    }() +
                                    " is not supported on gather (only "
                                    "ConstOffset/Offset/ConstOffsets are "
                                    "accepted; Bias/Lod/Grad/Sample/MinLod "
                                    "and memory-model operands are rejected)");
                const uint32_t bits = mask & kOffsetBits;
                if (bits != 0x8u && bits != 0x10u && bits != 0x20u)
                    return fail(error,
                                std::string(what) +
                                    " must specify at most one of ConstOffset, "
                                    "Offset and ConstOffsets");
                if (idx >= ins.args.size())
                    return fail(error,
                                std::string(what) +
                                    " offset image operand is missing");
                off_id = ins.args[idx++];
                if (idx != ins.args.size())
                    return fail(error, std::string(what) +
                                           " has trailing operands after the "
                                           "offset operand");
                off_kind = bits == 0x8u   ? OffsetKind::ConstOffset
                           : bits == 0x10u ? OffsetKind::Offset
                                           : OffsetKind::ConstOffsets;
            }
        }
        if (cube && off_kind != OffsetKind::None)
            return fail(error,
                        std::string(what) +
                            " ConstOffset/Offset/ConstOffsets are not valid "
                            "for Cube/CubeArray images");
        if (off_kind == OffsetKind::Offset ||
            off_kind == OffsetKind::ConstOffsets) {
            if (!env_.has_capability(kCapImageGatherExtended))
                return fail(error,
                            std::string(what) +
                                " Offset/ConstOffsets requires SPIR-V "
                                "capability ImageGatherExtended");
            uses_image_gather_extended_ = true;
        }

        auto check_range = [&](int64_t v) -> bool {
            if (v < -32 || v > 31)
                return fail(error,
                            std::string(what) + " offset " +
                                std::to_string(v) +
                                " is outside the device texel gather offset "
                                "range [-32, 31] (minTexelGatherOffset/"
                                "maxTexelGatherOffset)");
            return true;
        };
        auto is_zero_comp = [](const Emitted& c) {
            return (c.integer_constant && c.integer == 0) || c.text == "0";
        };

        int32_t tap_dx[4] = {0, 1, 1, 0};
        int32_t tap_dy[4] = {1, 1, 0, 0};
        std::string base_dx, base_dy;  // single-offset delta (literal or SSA)
        if (off_kind == OffsetKind::ConstOffset) {
            if (constants_.find(off_id) == constants_.end())
                return fail(error,
                            std::string(what) +
                                " ConstOffset must be a constant ivec2");
            if (!constant_is_null(off_id)) {
                std::vector<Emitted> oc;
                bool osigned = false, ozero = true;
                if (!validate_image_offset_operand(off_id, 2, what, &oc,
                                                   &osigned, &ozero, error))
                    return false;
                for (uint32_t k = 0; k < 2; ++k) {
                    if (!oc[k].integer_constant)
                        return fail(error,
                                    std::string(what) +
                                        " ConstOffset must be a constant "
                                        "ivec2");
                    const int64_t v =
                        osigned ? static_cast<int32_t>(oc[k].integer)
                                : static_cast<int64_t>(
                                      static_cast<uint32_t>(oc[k].integer));
                    if (!check_range(v)) return false;
                    if (k == 0 && v != 0) base_dx = std::to_string(v);
                    if (k == 1 && v != 0) base_dy = std::to_string(v);
                }
            }
        } else if (off_kind == OffsetKind::Offset) {
            std::vector<Emitted> oc;
            bool osigned = false, ozero = true;
            if (!validate_image_offset_operand(off_id, 2, what, &oc, &osigned,
                                               &ozero, error))
                return false;
            if (!ozero) {
                for (uint32_t k = 0; k < 2; ++k) {
                    if (oc[k].integer_constant) {
                        const int64_t v =
                            osigned ? static_cast<int32_t>(oc[k].integer)
                                    : static_cast<int64_t>(
                                          static_cast<uint32_t>(
                                              oc[k].integer));
                        if (!check_range(v)) return false;
                        if (k == 0 && v != 0) base_dx = std::to_string(v);
                        if (k == 1 && v != 0) base_dy = std::to_string(v);
                    } else if (k == 0 && !is_zero_comp(oc[k])) {
                        base_dx = oc[k].text;
                    } else if (k == 1 && !is_zero_comp(oc[k])) {
                        base_dy = oc[k].text;
                    }
                }
            }
        } else if (off_kind == OffsetKind::ConstOffsets) {
            for (uint32_t k = 0; k < 4; ++k) {
                tap_dx[k] = 0;
                tap_dy[k] = 0;
            }
            const Type* ot = type_of(value_type_id(off_id));
            if (!ot || ot->kind != Type::Array)
                return fail(error,
                            std::string(what) +
                                " ConstOffsets must be a constant array of "
                                "four ivec2 values");
            uint32_t alen = 0;
            if (!constant_u32(ot->length_id, &alen) || alen != 4)
                return fail(error,
                            std::string(what) +
                                " ConstOffsets array must have four elements");
            const Type* oe = type_of(ot->elem);
            const Type* os = oe && oe->kind == Type::Vector
                                 ? type_of(oe->elem)
                                 : nullptr;
            if (!oe || oe->kind != Type::Vector || oe->count != 2 || !os ||
                os->kind != Type::Int || os->width != 32)
                return fail(error,
                            std::string(what) +
                                " ConstOffsets must be array<4 x ivec2>");
            if (constants_.find(off_id) == constants_.end())
                return fail(error,
                            std::string(what) +
                                " ConstOffsets must be a constant array<4 x "
                                "ivec2>");
            if (!constant_is_null(off_id)) {
                Emitted off;
                if (!operand(off_id, &off, error)) return false;
                if (!off.is_array() || off.comps.size() != 8)
                    return fail(error,
                                std::string(what) +
                                    " ConstOffsets constant has an unexpected "
                                    "shape");
                for (uint32_t k = 0; k < 8; ++k) {
                    if (!off.comps[k].integer_constant)
                        return fail(error,
                                    std::string(what) +
                                        " ConstOffsets must contain only "
                                        "constant integer values");
                    const int64_t v =
                        os->is_signed
                            ? static_cast<int32_t>(off.comps[k].integer)
                            : static_cast<int64_t>(
                                  static_cast<uint32_t>(
                                      off.comps[k].integer));
                    if (!check_range(v)) return false;
                    if ((k & 1u) == 0)
                        tap_dx[k / 2] = static_cast<int32_t>(v);
                    else
                        tap_dy[k / 2] = static_cast<int32_t>(v);
                }
            }
        }

        const std::string desc = image.tex_desc;
        const bool int_result = image.sampled_int;
        const std::string ty = int_result ? "i32" : "float";
        const std::string one_lit = int_result ? "1" : "1.000000e+00";
        const std::string zero_lit = int_result ? "0" : "0.000000e+00";

        std::string dref_maxv, dref_ref_cmp;
        if (dref) {
            const std::string ref = dref_val.text;
            const std::string dref_format = tmp_expr(
                "call i32 @aurora.texture_format(i32 " + desc + ")");
            const std::string is_f32 = tmp_expr(
                "icmp eq i32 " + dref_format + ", 15");
            const std::string is_r8 = tmp_expr(
                "icmp eq i32 " + dref_format + ", 12");
            dref_maxv = tmp_expr(
                "select i1 " + is_r8 + ", i32 255, i32 65535");
            // Exact clamp01(ref) * 65536 floor in shader arithmetic, then the
            // shared round-half-up UNORM reference quantisation
            // (q * maxv + 32768) >> 16 used by the backends and RTL TMU.
            // NaN and negative values clamp to 0; +inf and >=1 clamp to 1.
            const std::string pos = tmp_expr(
                "fcmp ogt float " + ref + ", 0.000000e+00");
            const std::string ge1 = tmp_expr(
                "fcmp oge float " + ref + ", 1.000000e+00");
            const std::string ref_le1 = tmp_expr(
                "select i1 " + ge1 + ", float 1.000000e+00, float " + ref);
            const std::string ref_clamped = tmp_expr(
                "select i1 " + pos + ", float " + ref_le1 +
                ", float 0.000000e+00");
            const std::string ref_scaled = tmp_expr(
                "fmul float " + ref_clamped + ", " +
                float_literal_bits(0x47800000u));
            const std::string ref_floor = tmp_expr(
                "call float @aurora.ffloor(float " + ref_scaled + ")");
            const std::string ref_q16 = tmp_expr(
                "fptosi float " + ref_floor + " to i32");
            const std::string prod = tmp_expr(
                "mul i32 " + ref_q16 + ", " + dref_maxv);
            const std::string rounded = tmp_expr(
                "add i32 " + prod + ", 32768");
            const std::string refi = tmp_expr(
                "lshr i32 " + rounded + ", 16");
            const std::string ref_unorm = tmp_expr(
                "sitofp i32 " + refi + " to float");
            // D32 compares the float reference against the raw depth float;
            // UNORM compares exact small integers (<=65535, exact in F32)
            // after reference quantisation.  Keeping both paths in the F32
            // compare domain halves the per-tap SSA liveness.
            dref_ref_cmp = tmp_expr(
                "select i1 " + is_f32 + ", float " + ref +
                ", float " + ref_unorm);
        }
        auto apply_dref_result_swizzle = [&](Emitted& out) {
            if (!dref) return;
            // Non-identity depth view swizzle: the raw-depth TLD path bypasses
            // the descriptor swizzle, so apply the scalar shadow-result
            // contract after the four tap compares (R=ZERO -> 0, R=ONE -> 1;
            // channel selects and IDENTITY preserve the compare result).
            const std::string addr_u = tmp_expr(
                "call i32 @aurora.texture_address_u(i32 " + desc + ")");
            const std::string swz = tmp_expr(
                "and i32 " + tmp_expr("lshr i32 " + addr_u + ", 16") +
                ", 4095");
            const std::string code0 = tmp_expr(
                "and i32 " + swz + ", 7");
            const std::string zero = tmp_expr(
                "icmp eq i32 " + code0 + ", 1");
            const std::string one = tmp_expr(
                "icmp eq i32 " + code0 + ", 2");
            for (uint32_t c = 0; c < out.comps.size(); ++c) {
                const std::string v1 = tmp_expr(
                    "select i1 " + one +
                    ", float 1.000000e+00, float " + out.comps[c].text);
                out.comps[c].text = tmp_expr(
                    "select i1 " + zero +
                    ", float 0.000000e+00, float " + v1);
            }
        };
        auto dref_compare = [&](const std::string& depth,
                                const std::string& depth_word,
                                const std::string& op) -> std::string {
            // IEEE ordered comparisons match the RefBackend/RTL cmp_float
            // contract with ref = left operand (NOTEQUAL is unordered-or-
            // unequal via !ordered_eq).  UNORM values are exact integers in
            // F32, so the same ordered comparisons reproduce cmp_int.
            const std::string fmt = tmp_expr(
                "call i32 @aurora.texture_format(i32 " + desc + ")");
            const std::string is_f32 = tmp_expr(
                "icmp eq i32 " + fmt + ", 15");
            const std::string depth_unorm = tmp_expr(
                "uitofp i32 " + depth_word + " to float");
            const std::string d = tmp_expr(
                "select i1 " + is_f32 + ", float " + depth +
                ", float " + depth_unorm);
            const std::string lt =
                tmp_expr("fcmp olt float " + dref_ref_cmp + ", " + d);
            const std::string eq =
                tmp_expr("fcmp oeq float " + dref_ref_cmp + ", " + d);
            const std::string gt =
                tmp_expr("fcmp ogt float " + dref_ref_cmp + ", " + d);
            auto pick = [&](const std::string& cur, int k,
                            const std::string& cond) {
                const std::string is = tmp_expr(
                    "icmp eq i32 " + op + ", " + std::to_string(k));
                return tmp_expr(
                    "select i1 " + is + ", i1 " + cond + ", i1 " + cur);
            };
            std::string pass = pick("false", 7, "true");
            {
                const std::string ge =
                    tmp_expr("or i1 " + gt + ", " + eq);
                pass = pick(pass, 6, ge);
            }
            {
                const std::string ne =
                    tmp_expr("xor i1 " + eq + ", true");
                pass = pick(pass, 5, ne);
            }
            pass = pick(pass, 4, gt);
            {
                const std::string le =
                    tmp_expr("or i1 " + lt + ", " + eq);
                pass = pick(pass, 3, le);
            }
            pass = pick(pass, 2, eq);
            pass = pick(pass, 1, lt);
            return tmp_expr(
                "select i1 " + pass + ", float 1.000000e+00, float "
                "0.000000e+00");
        };

        if (cube) {
            // Cube/CubeArray gather: the TMU maps the direction to the
            // face-local linear-gather footprint and maps each of the four
            // taps seamlessly across cube faces.  The AISA TLD cube encoding
            // carries direction x/y/z (ra+0/1/6), the tap selector 0..3 in
            // ra+2 (R = +Y, G = +X+Y, B = +X, A = base texel), the signed
            // cube-array index in ra+7, and the descriptor offset in ra+3.
            std::string cube_index;
            std::string max_cube;
            if (arrayed) {
                const std::string layers = tmp_expr(
                    "call i32 @aurora.texture_layers(i32 " + desc + ")");
                const std::string ccount =
                    tmp_expr("sdiv i32 " + layers + ", 6");
                const std::string max0 =
                    tmp_expr("sub i32 " + ccount + ", 1");
                max_cube = tmp_expr(
                    "select i1 " + tmp_expr("icmp sgt i32 " + max0 +
                                            ", 0") +
                    ", i32 " + max0 + ", i32 0");
                const std::string lf = tmp_expr(
                    "fadd float " + coord.comp(3).text +
                    ", 0.500000e+00");
                const std::string lfl =
                    tmp_expr("call float @aurora.ffloor(float " + lf + ")");
                const std::string li =
                    tmp_expr("fptosi float " + lfl + " to i32");
                const std::string lc0 = tmp_expr(
                    "select i1 " + tmp_expr("icmp slt i32 " + li +
                                            ", 0") +
                    ", i32 0, i32 " + li);
                cube_index = tmp_expr(
                    "select i1 " + tmp_expr("icmp sgt i32 " + lc0 +
                                            ", " + max_cube) +
                    ", i32 " + max_cube + ", i32 " + lc0);
            }
            std::string cmp_op;
            if (dref) {
                const std::string flags = tmp_expr(
                    "call i32 @aurora.texture_flags(i32 " + desc + ")");
                cmp_op = tmp_expr(
                    "and i32 " + tmp_expr("lshr i32 " + flags + ", 16") +
                    ", 7");
            }
            const std::string x = coord.comp(0).text;
            const std::string y = coord.comp(1).text;
            const std::string z = coord.comp(2).text;
            Emitted out;
            out.ty = ty;
            out.uniform = false;
            for (uint32_t tap = 0; tap < 4; ++tap) {
                const uint32_t tld_comp = dref ? 0u : component;
                std::string call = int_result
                    ? (arrayed
                           ? "call i32 @aurora.texture_fetch_i32_cube_array("
                           : "call i32 @aurora.texture_fetch_i32_cube(")
                    : (arrayed
                           ? "call float @aurora.texture_fetch_cube_array("
                           : "call float @aurora.texture_fetch_cube(");
                call += "i32 " + desc + ", float " + x + ", float " + y +
                        ", float " + z;
                if (arrayed) call += ", i32 " + cube_index;
                call += ", i32 " + std::to_string(tap) + ", i32 " +
                        std::to_string(tld_comp) + ")";
                const std::string tld = tmp_expr(call);
                std::string val;
                if (dref) {
                    const std::string tld_word = tmp_expr(
                        "bitcast float " + tld + " to i32");
                    val = dref_compare(tld, tld_word, cmp_op);
                } else {
                    val = tld;
                }
                Emitted ce;
                ce.ty = ty;
                ce.uniform = false;
                ce.text = val;
                out.comps.push_back(ce);
            }
            apply_dref_result_swizzle(out);
            values_[result_id] = out;
            return true;
        }

        // Normalized (s, t) -> unnormalized linear gather footprint:
        //   i0 = floor(s * W - 0.5), j0 = floor(t * H - 0.5)
        const std::string width0 =
            tmp_expr("call i32 @aurora.texture_width(i32 " + desc + ")");
        const std::string height0 =
            tmp_expr("call i32 @aurora.texture_height(i32 " + desc + ")");
        const std::string wf =
            tmp_expr("sitofp i32 " + width0 + " to float");
        const std::string hf =
            tmp_expr("sitofp i32 " + height0 + " to float");
        const std::string ux =
            tmp_expr("fmul float " + coord.comp(0).text + ", " + wf);
        const std::string uy =
            tmp_expr("fmul float " + coord.comp(1).text + ", " + hf);
        const std::string fxm = tmp_expr("fsub float " + ux + ", 0.500000e+00");
        const std::string fym = tmp_expr("fsub float " + uy + ", 0.500000e+00");
        const std::string flx =
            tmp_expr("call float @aurora.ffloor(float " + fxm + ")");
        const std::string fly =
            tmp_expr("call float @aurora.ffloor(float " + fym + ")");
        std::string baseX = tmp_expr("fptosi float " + flx + " to i32");
        std::string baseY = tmp_expr("fptosi float " + fly + " to i32");
        if (!base_dx.empty())
            baseX = tmp_expr("add i32 " + baseX + ", " + base_dx);
        if (!base_dy.empty())
            baseY = tmp_expr("add i32 " + baseY + ", " + base_dy);

        std::string layer;
        if (arrayed) {
            const std::string layers =
                tmp_expr("call i32 @aurora.texture_layers(i32 " + desc + ")");
            const std::string maxl =
                tmp_expr("sub i32 " + layers + ", 1");
            const std::string maxl_ok = tmp_expr(
                "select i1 " +
                tmp_expr("icmp sgt i32 " + maxl + ", 0") + ", i32 " + maxl +
                ", i32 0");
            const std::string lf = tmp_expr(
                "fadd float " + coord.comp(2).text + ", 0.500000e+00");
            const std::string lfl =
                tmp_expr("call float @aurora.ffloor(float " + lf + ")");
            const std::string li =
                tmp_expr("fptosi float " + lfl + " to i32");
            const std::string lc0 = tmp_expr(
                "select i1 " + tmp_expr("icmp slt i32 " + li + ", 0") +
                ", i32 0, i32 " + li);
            layer = tmp_expr(
                "select i1 " +
                tmp_expr("icmp sgt i32 " + lc0 + ", " + maxl_ok) + ", i32 " +
                maxl_ok + ", i32 " + lc0);
        }

        // Descriptor flags: border colour mode (bits 2..3) and, for
        // DrefGather, the compare op (bits 16..18).
        const std::string flags =
            tmp_expr("call i32 @aurora.texture_flags(i32 " + desc + ")");
        const std::string border_mode = tmp_expr(
            "and i32 " + tmp_expr("lshr i32 " + flags + ", 2") + ", 3");
        std::string cmp_op;
        if (dref)
            cmp_op = tmp_expr(
                "and i32 " + tmp_expr("lshr i32 " + flags + ", 16") + ", 7");

        std::string border_val;
        std::string border_raw;
        if (dref) {
            const std::string is_white = tmp_expr(
                "icmp eq i32 " + border_mode + ", 2");
            const std::string fmt = tmp_expr(
                "call i32 @aurora.texture_format(i32 " + desc + ")");
            const std::string is_f32 = tmp_expr(
                "icmp eq i32 " + fmt + ", 15");
            const std::string white_raw = tmp_expr(
                "select i1 " + is_f32 +
                ", i32 1065353216, i32 " + dref_maxv);
            border_raw = tmp_expr(
                "select i1 " + is_white + ", i32 " + white_raw +
                ", i32 0");
        } else {
            // Synthesize the border texel in the sampled type, apply the
            // VkImageView component swizzle for the requested Component, then
            // keep only the selected component.
            const std::string addr_u = tmp_expr(
                "call i32 @aurora.texture_address_u(i32 " + desc + ")");
            const std::string swz = tmp_expr(
                "and i32 " + tmp_expr("lshr i32 " + addr_u + ", 16") +
                ", 4095");
            const std::string code = tmp_expr(
                "and i32 " +
                tmp_expr("lshr i32 " + swz + ", " +
                         std::to_string(3u * component)) +
                ", 7");
            const std::string is_white = tmp_expr(
                "icmp eq i32 " + border_mode + ", 2");
            const std::string alpha_on = tmp_expr(
                "icmp ne i32 " + border_mode + ", 0");
            const std::string val_rgb = tmp_expr(
                "select i1 " + is_white + ", " + ty + " " + one_lit + ", " +
                ty + " " + zero_lit);
            const std::string val_a = tmp_expr(
                "select i1 " + alpha_on + ", " + ty + " " + one_lit + ", " +
                ty + " " + zero_lit);
            std::string is_a;
            if (component == 3) {
                is_a = tmp_expr(
                    "or i1 " + tmp_expr("icmp eq i32 " + code + ", 0") + ", " +
                    tmp_expr("icmp eq i32 " + code + ", 6"));
            } else {
                is_a = tmp_expr("icmp eq i32 " + code + ", 6");
            }
            border_val = tmp_expr(
                "select i1 " + is_a + ", " + ty + " " + val_a + ", " + ty +
                " " + val_rgb);
            const std::string code_zero =
                tmp_expr("icmp eq i32 " + code + ", 1");
            border_val = tmp_expr(
                "select i1 " + code_zero + ", " + ty + " " + zero_lit + ", " +
                ty + " " + border_val);
            const std::string code_one =
                tmp_expr("icmp eq i32 " + code + ", 2");
            border_val = tmp_expr(
                "select i1 " + code_one + ", " + ty + " " + one_lit + ", " +
                ty + " " + border_val);
        }

        // Wrap one tap axis with the descriptor address mode.  Re-querying
        // the dimension and computing the modulo before the clamp/mirror
        // values keeps peak SSA pressure below the 23-GPR budget.  Returns the
        // wrapped index in [0, dim-1] and sets *border to (mode==3 &&
        // raw out of range).
        auto wrap_axis = [&](const std::string& base, int32_t delta,
                             const std::string& addr_expr,
                             const std::string& dim_expr,
                             const char* dim_fn, std::string* border)
            -> std::string {
            auto add_const = [&](const std::string& v, int32_t d) {
                if (d == 0) return v;
                return tmp_expr("add i32 " + v + ", " + std::to_string(d));
            };
            const std::string mode =
                tmp_expr("and i32 " + addr_expr + ", 255");
            const std::string dbl =
                tmp_expr("add i32 " + dim_expr + ", " + dim_expr);
            const std::string is_mir =
                tmp_expr("icmp eq i32 " + mode + ", 2");
            const std::string period = tmp_expr(
                "select i1 " + is_mir + ", i32 " + dbl + ", i32 " + dim_expr);
            const std::string raw1 = add_const(base, delta);
            const std::string rem =
                tmp_expr("srem i32 " + raw1 + ", " + period);
            const std::string dim2 = tmp_expr(
                std::string("call i32 ") + dim_fn + "(i32 " + desc + ")");
            const std::string neg =
                tmp_expr("icmp slt i32 " + rem + ", 0");
            const std::string rem_add =
                tmp_expr("add i32 " + rem + ", " + period);
            const std::string r = tmp_expr(
                "select i1 " + neg + ", i32 " + rem_add + ", i32 " + rem);
            const std::string twod =
                tmp_expr("add i32 " + dim2 + ", " + dim2);
            const std::string twodm1 =
                tmp_expr("sub i32 " + twod + ", 1");
            const std::string rev =
                tmp_expr("sub i32 " + twodm1 + ", " + r);
            const std::string rlt =
                tmp_expr("icmp slt i32 " + r + ", " + dim2);
            const std::string mir = tmp_expr(
                "select i1 " + rlt + ", i32 " + r + ", i32 " + rev);
            const std::string raw = add_const(base, delta);
            const std::string dimm1 =
                tmp_expr("sub i32 " + dim2 + ", 1");
            const std::string cl0 = tmp_expr(
                "select i1 " + tmp_expr("icmp slt i32 " + raw + ", 0") +
                ", i32 0, i32 " + raw);
            const std::string cl1 = tmp_expr(
                "select i1 " +
                tmp_expr("icmp sgt i32 " + cl0 + ", " + dimm1) + ", i32 " +
                dimm1 + ", i32 " + cl0);
            const std::string negraw =
                tmp_expr("sub i32 -1, " + raw);
            const std::string mc_raw = tmp_expr(
                "select i1 " + tmp_expr("icmp slt i32 " + raw + ", 0") +
                ", i32 " + negraw + ", i32 " + raw);
            const std::string mc0 = tmp_expr(
                "select i1 " + tmp_expr("icmp slt i32 " + mc_raw + ", 0") +
                ", i32 0, i32 " + mc_raw);
            const std::string mc1 = tmp_expr(
                "select i1 " +
                tmp_expr("icmp sgt i32 " + mc0 + ", " + dimm1) + ", i32 " +
                dimm1 + ", i32 " + mc0);
            std::string sel = cl1;
            sel = tmp_expr(
                "select i1 " + tmp_expr("icmp eq i32 " + mode + ", 4") +
                ", i32 " + mc1 + ", i32 " + sel);
            sel = tmp_expr(
                "select i1 " + tmp_expr("icmp eq i32 " + mode + ", 2") +
                ", i32 " + mir + ", i32 " + sel);
            sel = tmp_expr(
                "select i1 " + tmp_expr("icmp eq i32 " + mode + ", 1") +
                ", i32 " + r + ", i32 " + sel);
            const std::string outlo =
                tmp_expr("icmp slt i32 " + raw + ", 0");
            const std::string outhi =
                tmp_expr("icmp sge i32 " + raw + ", " + dim2);
            const std::string out =
                tmp_expr("or i1 " + outlo + ", " + outhi);
            const std::string bmode =
                tmp_expr("icmp eq i32 " + mode + ", 3");
            *border = tmp_expr("and i1 " + out + ", " + bmode);
            return sel;
        };

        Emitted out;
        out.ty = ty;
        out.uniform = false;
        for (uint32_t tap = 0; tap < 4; ++tap) {
            const std::string addr_u = tmp_expr(
                "call i32 @aurora.texture_address_u(i32 " + desc + ")");
            const std::string dim_w = tmp_expr(
                "call i32 @aurora.texture_width(i32 " + desc + ")");
            std::string border_x;
            const std::string ix = wrap_axis(
                baseX, tap_dx[tap], addr_u, dim_w, "@aurora.texture_width",
                &border_x);
            const std::string addr_v = tmp_expr(
                "call i32 @aurora.texture_address_v(i32 " + desc + ")");
            const std::string dim_h = tmp_expr(
                "call i32 @aurora.texture_height(i32 " + desc + ")");
            std::string border_y;
            const std::string iy = wrap_axis(
                baseY, tap_dy[tap], addr_v, dim_h, "@aurora.texture_height",
                &border_y);
            const std::string tap_border =
                tmp_expr("or i1 " + border_x + ", " + border_y);
            const uint32_t tld_comp = dref ? 0u : component;
            const std::string tld = tmp_expr(
                int_result
                    ? (arrayed
                           ? "call i32 @aurora.texture_fetch_i32_array(i32 " +
                                 desc + ", i32 " + ix + ", i32 " + iy +
                                 ", i32 " + layer + ", i32 " +
                                 std::to_string(tld_comp) + ")"
                           : "call i32 @aurora.texture_fetch_i32(i32 " +
                                 desc + ", i32 " + ix + ", i32 " + iy +
                                 ", i32 " + std::to_string(tld_comp) + ")")
                    : (arrayed
                           ? "call float @aurora.texture_fetch_array(i32 " +
                                 desc + ", i32 " + ix + ", i32 " + iy +
                                 ", i32 " + layer + ", i32 " +
                                 std::to_string(tld_comp) + ")"
                           : "call float @aurora.texture_fetch(i32 " + desc +
                                 ", i32 " + ix + ", i32 " + iy + ", i32 " +
                                 std::to_string(tld_comp) + ")"));
            std::string val;
            if (dref) {
                const std::string tld_word = tmp_expr(
                    "bitcast float " + tld + " to i32");
                const std::string raw_word = tmp_expr(
                    "select i1 " + tap_border + ", i32 " + border_raw +
                    ", i32 " + tld_word);
                const std::string depth = tmp_expr(
                    "bitcast i32 " + raw_word + " to float");
                val = dref_compare(depth, raw_word, cmp_op);
            } else {
                val = tmp_expr(
                    "select i1 " + tap_border + ", " + ty + " " + border_val +
                    ", " + ty + " " + tld);
            }
            Emitted ce;
            ce.ty = ty;
            ce.uniform = false;
            ce.text = val;
            out.comps.push_back(ce);
        }
        apply_dref_result_swizzle(out);
        values_[result_id] = out;
        return true;
    }

    bool Frontend::image_fetch(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4) return fail(error, "malformed OpImageFetch");
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        bool has_lod = false;
        uint32_t fetch_lod_id = 0;
        bool has_sample = false;
        uint32_t fetch_sample_id = 0;
        bool has_offset = false;
        uint32_t fetch_offset_id = 0;
        if (ins.args.size() > 4) {
            const uint32_t mask = ins.args[4];
            size_t idx = 5;
            if (mask == 0) {
                if (idx != ins.args.size())
                    return fail(error,
                                "OpImageFetch has trailing operands after a "
                                "zero image-operands mask");
            } else {
                constexpr uint32_t kKnown =
                    0x2u | 0x8u | 0x10u | 0x40u;
                if (mask & ~kKnown)
                    return fail(error,
                                "OpImageFetch image operands mask has "
                                "unsupported bits: only Lod(0)/ConstOffset/"
                                "Offset/Sample are accepted");
                auto need_one = [&](const char* name, uint32_t* out) -> bool {
                    if (idx >= ins.args.size()) {
                        fail(error, std::string("OpImageFetch ") + name +
                                        " operand is missing");
                        return false;
                    }
                    *out = ins.args[idx++];
                    return true;
                };
                if (mask & 0x2u) {
                    if (!need_one("Lod", &fetch_lod_id)) return false;
                    has_lod = true;
                }
                if (mask & 0x8u) {
                    if (!need_one("ConstOffset", &fetch_offset_id))
                        return false;
                    has_offset = true;
                }
                if (mask & 0x10u) {
                    if (has_offset)
                        return fail(error,
                                    "OpImageFetch must specify at most one "
                                    "of ConstOffset and Offset");
                    if (!need_one("Offset", &fetch_offset_id)) return false;
                    has_offset = true;
                }
                if (mask & 0x40u) {
                    if (!need_one("Sample", &fetch_sample_id)) return false;
                    has_sample = true;
                }
                if (idx != ins.args.size())
                    return fail(error,
                                "OpImageFetch has trailing operands after "
                                "image operands");
            }
        }
        // OpImageFetch Lod: constant zero keeps the legacy TLD (mip 0)
        // encoding exactly.  Nonzero constants and dynamic integer Lod operands
        // lower to the additive TLD explicit-Lod intrinsic (imm18 bit 5 + GPR
        // index); out-of-range levels fault loudly in the TMU/RefBackend.
        bool fetch_lod_nonzero = false;
        std::string fetch_lod_text;
        if (has_lod) {
            Emitted lod_val;
            if (!operand(fetch_lod_id, &lod_val, error)) return false;
            if (lod_val.is_vector() || lod_val.ty != "i32")
                return fail(error,
                            "OpImageFetch Lod operand must be a 32-bit "
                            "integer scalar");
            uint32_t lod_bits = 0;
            if (constant_u32(fetch_lod_id, &lod_bits)) {
                if (lod_bits != 0u) {
                    fetch_lod_nonzero = true;
                    fetch_lod_text = lod_val.text;
                }
            } else {
                fetch_lod_nonzero = true;
                fetch_lod_text = lod_val.text;
            }
        }
        if (image.texel_buffer) {
            if (fetch_lod_nonzero)
                return fail(error,
                            "OpImageFetch Lod is not supported for uniform "
                            "texel buffers (single level)");
            if (!image.uniform_texel)
                return fail(error,
                            "OpImageFetch requires a uniform texel buffer "
                            "(samplerBuffer); storage texel buffers use "
                            "OpImageRead/OpImageWrite");
            if (has_sample)
                return fail(error,
                            "OpImageFetch Sample operand requires a "
                            "multisampled sampled image");
            if (!sampled_result_type(ins.args[0], image.sampled_int,
                                     image.sampled_signed, "OpImageFetch",
                                     error))
                return false;
            if (coord.is_vector() || coord.ty != "i32")
                return fail(error,
                            "OpImageFetch texel buffer coordinate must be a "
                            "scalar 32-bit integer");
            std::string y = coord.text;
            if (has_offset) {
                std::vector<Emitted> oc;
                bool osigned = false, ozero = true;
                if (!validate_image_offset_operand(
                        fetch_offset_id, 1, "OpImageFetch", &oc, &osigned,
                        &ozero, error))
                    return false;
                if (!ozero)
                    y = tmp_expr("add i32 " + y + ", " + oc[0].text);
            }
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
        if (image.sampled_volume && image.sampled_arrayed)
            return fail(error,
                        "3D array images are not supported (sampler3D is "
                        "non-arrayed)");
        if (image.sampled_ms &&
            (image.sampled_arrayed || image.sampled_cube ||
             image.sampled_volume || image.sampled_1d))
            return fail(error,
                        "multisampled sampled images are bounded to a "
                        "non-arrayed 2D sampler2DMS/sampler2DMS integer "
                        "image");
        if (!sampled_result_type(ins.args[0], image.sampled_int,
                                 image.sampled_signed, "OpImageFetch", error))
            return false;
        for (aurora::BindingSlot& b : bindings_) {
            if (b.set == image.binding_set &&
                b.binding == image.binding_binding &&
                b.kind == aurora::BindingSlot::Kind::SampledImage)
                b.uses_image_fetch = true;
        }
        std::string ms_sample;
        if (image.sampled_ms) {
            if (fetch_lod_nonzero)
                return fail(error,
                            "OpImageFetch Lod is not supported for "
                            "multisampled images (single level)");
            // OpImageFetch on a multisampled image must supply an explicit
            // Sample image operand.
            if (!has_sample)
                return fail(error,
                            "multisampled OpImageFetch requires exactly one "
                            "Sample image operand (texelFetch(sampler2DMS, "
                            "coord, sample))");
            Emitted sample;
            if (!operand(fetch_sample_id, &sample, error)) return false;
            if (sample.is_vector() || sample.ty != "i32")
                return fail(error,
                            "OpImageFetch Sample operand must be a 32-bit "
                            "integer scalar");
            ms_sample = sample.text;
        } else if (has_sample) {
            return fail(error,
                        "OpImageFetch Sample operand requires a multisampled "
                        "sampled image");
        }
        if (image.sampled_cube) {
            // Bounded cube/cube-array integer texel fetch.  SPIR-V's
            // OpImageFetch prohibits Dim=Cube, so this project defines a
            // clean bounded extension: an integer ivec3 coordinate
            // (layer, u, v) where layer is the flattened face-layer index in
            // the cube image's layer-major layout (0..5 for Cube, 0..6*N-1
            // for CubeArray; trailing vector components, if any, are
            // ignored).  It lowers through the existing class-5 TLD opcode
            // with selector 4 in ra+2, u/v in ra+0/1, the flattened layer in
            // ra+6, descriptor in ra+3 and optional explicit integer Lod via
            // imm18 bit 5 + GPR.  Cube fetch offsets remain loudly rejected.
            if (has_offset)
                return fail(error,
                            "OpImageFetch ConstOffset/Offset is not supported "
                            "for cube/cube-array images (cube fetch has no "
                            "offsets)");
            if (!coord.is_vector() || coord.count() < 3u)
                return fail(error,
                            "OpImageFetch cube/cube-array coordinate must be "
                            "an ivec3 (layer, u, v)");
            for (uint32_t c = 0; c < 3u; ++c)
                if (coord.comp(c).ty != "i32")
                    return fail(error,
                                "OpImageFetch cube coordinate must be 32-bit "
                                "integer");
            const std::string layer = coord.comp(0).text;
            const std::string cu = coord.comp(1).text;
            const std::string cv = coord.comp(2).text;
            Emitted out;
            const bool int_result = image.sampled_int;
            out.ty = int_result ? "i32" : "float";
            out.uniform = false;
            for (uint32_t c = 0; c < 4; ++c) {
                Emitted ce;
                ce.ty = out.ty;
                ce.uniform = false;
                const std::string ci = std::to_string(c);
                if (fetch_lod_nonzero) {
                    const std::string fn =
                        int_result
                            ? "@aurora.texture_fetch_cube_texel_lod_i32"
                            : "@aurora.texture_fetch_cube_texel_lod";
                    ce.text = tmp_expr(
                        "call " + out.ty + " " + fn + "(i32 " +
                        image.tex_desc + ", i32 " + cu + ", i32 " + cv +
                        ", i32 " + layer + ", i32 " + fetch_lod_text +
                        ", i32 " + ci + ")");
                } else {
                    const std::string fn =
                        int_result ? "@aurora.texture_fetch_cube_texel_i32"
                                   : "@aurora.texture_fetch_cube_texel";
                    ce.text = tmp_expr(
                        "call " + out.ty + " " + fn + "(i32 " +
                        image.tex_desc + ", i32 " + cu + ", i32 " + cv +
                        ", i32 " + layer + ", i32 " + ci + ")");
                }
                out.comps.push_back(ce);
            }
            values_[result_id] = out;
            return true;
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
        std::string cx = coord.comp(0).text;
        std::string cy = one_d ? std::string("0") : coord.comp(1).text;
        std::string cz = volume ? coord.comp(2).text : std::string("0");
        const std::string layer =
            arrayed ? coord.comp(one_d ? 1u : 2u).text : std::string();
        if (has_offset) {
            const uint32_t need_off =
                one_d ? 1u : (volume ? 3u : 2u);
            std::vector<Emitted> oc;
            bool osigned = false, ozero = true;
            if (!validate_image_offset_operand(fetch_offset_id, need_off,
                                               "OpImageFetch", &oc, &osigned,
                                               &ozero, error))
                return false;
            if (!ozero) {
                cx = tmp_expr("add i32 " + cx + ", " + oc[0].text);
                if (!one_d)
                    cy = tmp_expr("add i32 " + cy + ", " + oc[1].text);
                if (volume)
                    cz = tmp_expr("add i32 " + cz + ", " + oc[2].text);
            }
        }
        Emitted out;
        const bool int_result = image.sampled_int;
        out.ty = int_result ? "i32" : "float";
        out.uniform = false;
        for (uint32_t c = 0; c < 4; ++c) {
            Emitted ce;
            ce.ty = out.ty;
            ce.uniform = false;
            if (image.sampled_ms) {
                ce.text = tmp_expr(
                    int_result
                        ? "call i32 @aurora.texture_fetch_i32_ms(i32 " +
                              image.tex_desc + ", i32 " + cx + ", i32 " +
                              cy + ", i32 " + ms_sample + ", i32 " +
                              std::to_string(c) + ")"
                        : "call float @aurora.texture_fetch_ms(i32 " +
                              image.tex_desc + ", i32 " + cx + ", i32 " +
                              cy + ", i32 " + ms_sample + ", i32 " +
                              std::to_string(c) + ")");
            } else if (fetch_lod_nonzero) {
                const std::string ret = int_result ? "i32" : "float";
                const std::string fn =
                    volume
                        ? (int_result
                               ? "@aurora.texture_fetch_lod_i32_3d"
                               : "@aurora.texture_fetch_lod_3d")
                        : (arrayed
                               ? (int_result
                                      ? "@aurora.texture_fetch_lod_i32_array"
                                      : "@aurora.texture_fetch_lod_array")
                               : (int_result
                                      ? "@aurora.texture_fetch_lod_i32"
                                      : "@aurora.texture_fetch_lod"));
                ce.text = tmp_expr(
                    "call " + ret + " " + fn + "(i32 " + image.tex_desc +
                    ", i32 " + cx + ", i32 " + cy +
                    (volume ? (", i32 " + cz)
                            : (arrayed ? (", i32 " + layer) : std::string())) +
                    ", i32 " + fetch_lod_text + ", i32 " +
                    std::to_string(c) + ")");
            } else if (int_result) {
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
    bool Frontend::image_extract(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3) return fail(error, "malformed OpImage");
        Emitted s;
        if (!operand(ins.args[2], &s, error)) return false;
        if (!s.sampled_image)
            return fail(error, "OpImage operand is not a sampled image");
        Emitted e = s;
        e.image_only = true;
        if (!s.source_image_tex_desc.empty()) {
            // Separate image/sampler OpSampledImage result: OpImage strips the
            // sampler pairing and yields the image binding's own descriptor
            // for texelFetch/query operations.
            e.tex_desc = s.source_image_tex_desc;
            e.source_image_tex_desc.clear();
            e.separate_image = true;
        }
        values_[ins.args[1]] = e;
        return true;
    }

    // Bounded separate image/sampler support: SPIR-V OpSampledImage pairs an
    // Image operand (loaded OpTypeImage UniformConstant, bound as
    // VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) with a separate Sampler operand
    // (loaded OpTypeSampler, bound as VK_DESCRIPTOR_TYPE_SAMPLER).  Each
    // unique (image, sampler) binding pair gets a dedicated constant-bank TEX
    // descriptor slot that the ICD fills by merging the bound image geometry
    // and sampler state at dispatch.  No new ISA/TMU word is introduced.
    bool Frontend::sampled_image_combine(const Insn& ins, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed OpSampledImage");
        Emitted image, sampler;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &sampler, error))
            return false;
        if (!image.sampled_image || !image.image_only ||
            !image.separate_image || image.texel_buffer ||
            image.storage_image || image.sampled_subpass)
            return fail(error,
                        "OpSampledImage requires a separate sampled texture "
                        "operand (a loaded OpTypeImage variable bound as "
                        "SAMPLED_IMAGE); combined image samplers sample the "
                        "loaded OpTypeSampledImage directly");
        if (!sampler.sampler)
            return fail(error,
                        "OpSampledImage sampler operand is not a loaded "
                        "separate OpTypeSampler variable");
        const Type* result_type = type_of(ins.args[0]);
        const Type* result_image =
            result_type && result_type->kind == Type::SampledImage &&
                    result_type->elem
                ? type_of(result_type->elem)
                : nullptr;
        if (!result_type || result_type->kind != Type::SampledImage ||
            !result_image || result_image->kind != Type::Image)
            return fail(error,
                        "OpSampledImage result must have OpTypeSampledImage "
                        "over an OpTypeImage");
        bool tex_static = !image.tex_desc.empty();
        if (tex_static) {
            for (char ch : image.tex_desc)
                if (ch < '0' || ch > '9') {
                    tex_static = false;
                    break;
                }
        }
        if (!tex_static)
            return fail(error,
                        "separate sampler OpSampledImage requires a "
                        "non-arrayed static sampled texture binding (separate "
                        "image descriptor arrays are not supported)");
        const uint32_t image_set = image.binding_set;
        const uint32_t image_binding = image.binding_binding;
        const uint32_t sampler_set = sampler.binding_set;
        const uint32_t sampler_binding = sampler.binding_binding;
        const aurora::BindingSlot* image_slot = nullptr;
        const aurora::BindingSlot* sampler_slot = nullptr;
        for (const aurora::BindingSlot& b : bindings_) {
            if (b.set == image_set && b.binding == image_binding &&
                b.kind == aurora::BindingSlot::Kind::SampledImage)
                image_slot = &b;
            if (b.set == sampler_set && b.binding == sampler_binding &&
                b.kind == aurora::BindingSlot::Kind::Sampler)
                sampler_slot = &b;
        }
        if (!image_slot || !image_slot->separate_image)
            return fail(error,
                        "OpSampledImage image operand has no separate "
                        "SAMPLED_IMAGE binding metadata");
        if (!sampler_slot)
            return fail(error,
                        "OpSampledImage sampler operand has no SAMPLER "
                        "binding metadata");
        if (image_slot->count != 1 || image_slot->runtime_array ||
            sampler_slot->count != 1 || sampler_slot->runtime_array)
            return fail(error,
                        "separate sample/image descriptor arrays are not "
                        "supported by OpSampledImage (single descriptor "
                        "bindings only)");
        const std::pair<uint64_t, uint64_t> key = {
            (static_cast<uint64_t>(image_set) << 32) | image_binding,
            (static_cast<uint64_t>(sampler_set) << 32) | sampler_binding};
        uint32_t tex_offset = 0;
        auto pit = pair_tex_slots_.find(key);
        if (pit != pair_tex_slots_.end()) {
            tex_offset = pit->second;
        } else {
            uint32_t slot = UINT32_MAX;
            for (uint32_t i = 0; i < aurora::abi::TEXTURE_DESCRIPTOR_MAX;
                 ++i) {
                if ((pair_reserved_tex_slots_ & (1u << i)) == 0) {
                    slot = i;
                    break;
                }
            }
            if (slot == UINT32_MAX)
                return fail(error,
                            "separate image/sampler pairing requires an "
                            "unused TEX descriptor slot (all " +
                                std::to_string(
                                    aurora::abi::TEXTURE_DESCRIPTOR_MAX) +
                                " slots are occupied); reduce separate "
                                "image/sampler bindings or use combined "
                                "image samplers");
            pair_reserved_tex_slots_ |= 1u << slot;
            tex_offset = aurora::abi::texture_descriptor_offset(
                aurora::abi::DESCRIPTOR_TABLE +
                slot * aurora::abi::DESCRIPTOR_SLOT_BYTES);
            pair_tex_slots_[key] = tex_offset;
            aurora::SampledImagePair pair;
            pair.image_set = image_set;
            pair.image_binding = image_binding;
            pair.sampler_set = sampler_set;
            pair.sampler_binding = sampler_binding;
            pair.tex_descriptor_offset = tex_offset;
            sampled_image_pairs_.push_back(pair);
        }
        Emitted out = image;
        out.image_only = false;
        out.separate_image = false;
        out.sampler = false;
        out.source_image_tex_desc = image.tex_desc;
        out.tex_desc = std::to_string(tex_offset);
        out.uniform = true;
        values_[ins.args[1]] = out;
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
    bool Frontend::storage_image_handle(const Emitted& e, const char* what,
                              std::string* error) {
        if (!e.storage_image)
            return fail(error, std::string(what) +
                                   " requires a loaded 1D/1DArray/2D/3D "
                                   "storage image (`layout(rgba8)`/"
                                   "`layout(rgba16f)`/`layout(r32ui)`/"
                                   "`layout(r32i)` image*/uimage*/iimage*)");
        return true;
    }

    bool Frontend::storage_image_coord(const Emitted& coord, bool texel_buffer,
                             bool one_d, bool arrayed, bool three_d,
                             Emitted* out, std::string* error) {
        if (three_d) {
            if (!coord.is_vector() || coord.count() != 3)
                return fail(error,
                            "storage 3D image coordinate must be an ivec3");
            for (uint32_t c = 0; c < 3; ++c) {
                if (coord.comp(c).ty != "i32")
                    return fail(error,
                                "storage 3D image coordinate components must "
                                "be 32-bit integers");
                if (!coord.comp(c).integer_constant &&
                    coord.comp(c).text.empty())
                    return fail(error,
                                "storage 3D image coordinate has no value");
            }
            *out = coord;
            return true;
        }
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
    std::string Frontend::storage_f16_to_f32_bits(const std::string& h) {
        return llvm_backend::f16_to_f32_bits_ir(
            h, [this](const std::string& expr) { return tmp_expr(expr); });
    }
    std::string Frontend::storage_f32_to_f16_bits(const std::string& fbits,
                                        bool round_to_zero) {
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
    std::string Frontend::f16_to_f32_value(const std::string& i16_text) {
        return tmp_expr("call float @aurora.f16_to_f32(i16 " + i16_text +
                        ")");
    }
    std::string Frontend::f32_to_f16_value(const std::string& f32_text,
                                 bool round_to_zero) {
        return tmp_expr(std::string(round_to_zero
                                        ? "call i16 @aurora.f32_to_f16_rtz"
                                          "(float "
                                        : "call i16 @aurora.f32_to_f16"
                                          "(float ") +
                        f32_text + ")");
    }

    bool Frontend::storage_r32_int_result_type(uint32_t type_id, bool is_signed,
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

    bool Frontend::storage_rgba8_int_result_type(uint32_t type_id, bool is_signed,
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

    bool Frontend::storage_narrow_int_result_type(uint32_t type_id, bool is_signed,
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

    bool Frontend::image_read_storage(const Insn& ins, std::string* error) {
        if (ins.args.size() < 4)
            return fail(error, "malformed OpImageRead");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (image.sampled_image && image.sampled_subpass) {
            if (!sampled_result_type(result_type, image.sampled_int,
                                     image.sampled_signed, "OpImageRead",
                                     error))
                return false;
            // G6.9g.2: subpassLoad() reads the input attachment at the current
            // fragment's pixel coordinate.  glslang emits an ignored (0,0)
            // coordinate; use the fragment record header x/y through TLD so
            // the read returns the exact stored texel.
            if (ins.args.size() > 4) {
                const uint32_t mask = ins.args[4];
                constexpr uint32_t kSignExtend = 0x1000u;
                constexpr uint32_t kZeroExtend = 0x2000u;
                const bool mask_ok =
                    mask == 0 || mask == kSignExtend || mask == kZeroExtend;
                if (!mask_ok || ins.args.size() > 5)
                    return fail(error,
                                "OpImageRead image operands are not supported "
                                "for subpass input attachments");
            }
            const std::string xptr =
                tmp_expr("call ptr @aurora.stage_in(i32 0)");
            const std::string x =
                tmp_expr("load i32, ptr " + xptr + ", align 4");
            const std::string yptr =
                tmp_expr("call ptr @aurora.stage_in(i32 4)");
            const std::string y =
                tmp_expr("load i32, ptr " + yptr + ", align 4");
            Emitted out;
            const bool int_result = image.sampled_int;
            out.ty = int_result ? "i32" : "float";
            out.uniform = false;
            for (uint32_t c = 0; c < 4; ++c) {
                Emitted ce;
                ce.ty = out.ty;
                ce.uniform = false;
                ce.text = tmp_expr(
                    int_result
                        ? "call i32 @aurora.texture_fetch_i32(i32 " +
                              image.tex_desc + ", i32 " + x + ", i32 " + y +
                              ", i32 " + std::to_string(c) + ")"
                        : "call float @aurora.texture_fetch(i32 " +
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
        bool read_has_offset = false;
        uint32_t read_offset_id = 0;
        if (ins.args.size() > 4) {
            const uint32_t mask = ins.args[4];
            constexpr uint32_t kConstOffset = 0x8u;
            constexpr uint32_t kOffset = 0x10u;
            constexpr uint32_t kSignExtend = 0x1000u;
            constexpr uint32_t kZeroExtend = 0x2000u;
            constexpr uint32_t kKnown =
                kConstOffset | kOffset | kSignExtend | kZeroExtend;
            if (mask & ~kKnown)
                return fail(error,
                            "OpImageRead image operands are not supported "
                            "(only ConstOffset/Offset and SignExtend/"
                            "ZeroExtend are accepted for storage images)");
            if ((mask & kSignExtend) && (mask & kZeroExtend))
                return fail(error,
                            "OpImageRead cannot specify both SignExtend and "
                            "ZeroExtend");
            size_t idx = 5;
            if (mask & kConstOffset) {
                if (idx >= ins.args.size())
                    return fail(error,
                                "OpImageRead ConstOffset operand is missing");
                read_offset_id = ins.args[idx++];
                read_has_offset = true;
            }
            if (mask & kOffset) {
                if (read_has_offset)
                    return fail(error,
                                "OpImageRead must specify at most one of "
                                "ConstOffset and Offset");
                if (idx >= ins.args.size())
                    return fail(error,
                                "OpImageRead Offset operand is missing");
                read_offset_id = ins.args[idx++];
                read_has_offset = true;
            }
            if (idx != ins.args.size())
                return fail(error,
                            "OpImageRead has trailing operands after image "
                            "operands");
        }
        {
            Emitted tc;
            if (!storage_image_coord(coord, image.texel_buffer,
                                     image.storage_1d, image.storage_arrayed,
                                     image.storage_3d, &tc, error))
                return false;
            coord = tc;
        }
        if (read_has_offset) {
            const uint32_t need_off =
                (image.texel_buffer || image.storage_1d)
                    ? 1u
                    : (image.storage_3d ? 3u : 2u);
            std::vector<Emitted> oc;
            bool osigned = false, ozero = true;
            if (!validate_image_offset_operand(read_offset_id, need_off,
                                               "OpImageRead", &oc, &osigned,
                                               &ozero, error))
                return false;
            if (!ozero) {
                auto add_coord = [&](uint32_t idx, const std::string& off) {
                    coord.comps[idx].text = tmp_expr(
                        "add i32 " + coord.comp(idx).text + ", " + off);
                };
                if (image.texel_buffer)
                    add_coord(1u, oc[0].text);
                else if (image.storage_1d)
                    add_coord(0u, oc[0].text);
                else if (image.storage_3d) {
                    add_coord(0u, oc[0].text);
                    add_coord(1u, oc[1].text);
                    add_coord(2u, oc[2].text);
                } else {
                    add_coord(0u, oc[0].text);
                    add_coord(1u, oc[1].text);
                }
            }
        }
        const std::string z_tail =
            image.storage_3d ? ", i32 " + coord.comp(2).text : "";
        const auto fmt = image.storage_format;
        const auto storage_load_u32_word = [&]() -> std::string {
            return tmp_expr(
                image.storage_array
                    ? "call i32 @aurora.storage_image_load_u32_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + z_tail +")"
                    : "call i32 @aurora.storage_image_load_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + z_tail +")");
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
                          coord.comp(1).text + z_tail +")"
                    : "call i64 @aurora.storage_image_load_pair(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + z_tail +")");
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
                              coord.comp(1).text + z_tail +")"
                        : std::string("call i32 @aurora.") + fn_base +
                              "(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + z_tail +")");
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
                          coord.comp(1).text + z_tail +")"
                    : "call i32 @aurora.storage_image_load_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + z_tail +")");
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
                          coord.comp(1).text + z_tail +")"
                    : "call i64 " + fn + "(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + z_tail +")");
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
                                  coord.comp(1).text + ", i32 " + sflag + z_tail +")"
                            : std::string("call i32 ") + fn + "(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + sflag + z_tail +")");
                } else {
                    raw = tmp_expr(
                        image.storage_array
                            ? "call i32 @aurora.storage_image_load_u32_array(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " +
                                  std::to_string(image.storage_array_count) +
                                  ", i32 " + image.storage_array_index +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + z_tail +")"
                            : "call i32 @aurora.storage_image_load_u32(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + z_tail +")");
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
                      coord.comp(0).text + ", i32 " + coord.comp(1).text + z_tail +")"
                : "call i32 @aurora.storage_image_load(i32 " +
                      std::to_string(image.storage_desc) + ", i32 " +
                      coord.comp(0).text + ", i32 " + coord.comp(1).text +
                      z_tail +")");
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

    bool Frontend::image_texel_pointer(const Insn& ins, std::string* error) {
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
        if (!et || !((et->kind == Type::Int && et->width == 32) ||
                     (et->kind == Type::Float && et->width == 32)))
            return fail(error,
                        "OpImageTexelPointer/atomic operations require a "
                        "32-bit scalar integer or float32 texel; "
                        "floating-point float16/float64/vector and 64-bit "
                        "image atomics are not supported and image atomics "
                        "are bounded to scalar R32_UINT/R32_SINT/R32_SFLOAT");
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
        if (p.storage_3d)
            return fail(error,
                        "OpImageTexelPointer/atomics on 3D storage images are "
                        "not supported (image atomics are bounded to 1D/2D "
                        "R32 formats)");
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
        const bool is_r32f =
            p.storage_format ==
            aurora::BindingSlot::StorageFormat::R32Sfloat;
        const bool fmt_ok =
            (et->kind == Type::Int && et->width == 32 &&
             ((is_r32u && !et->is_signed) || (is_r32s && et->is_signed))) ||
            (et->kind == Type::Float && et->width == 32 && is_r32f);
        if (!fmt_ok)
            return fail(error,
                        "OpImageTexelPointer/atomic operations require "
                        "R32_UINT `uimage2D`, R32_SINT `iimage2D` or "
                        "R32_SFLOAT `image2D` matching the sampled scalar "
                        "type; other storage-image formats (including "
                        "RGBA8/RGBA16F), float16/float64/vector forms and "
                        "signedness mixtures are not supported (image "
                        "atomics are bounded to scalar R32 formats)");
        Emitted coord;
        if (!operand(ins.args[3], &coord, error)) return false;
        {
            Emitted tc;
            if (!storage_image_coord(coord, texel_buffer, p.storage_1d,
                                     p.storage_arrayed, p.storage_3d, &tc,
                                     error))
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

    bool Frontend::image_write_storage(const Insn& ins, std::string* error) {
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
        bool write_has_offset = false;
        uint32_t write_offset_id = 0;
        if (ins.args.size() > 3) {
            const uint32_t mask = ins.args[3];
            constexpr uint32_t kConstOffset = 0x8u;
            constexpr uint32_t kOffset = 0x10u;
            constexpr uint32_t kSignExtend = 0x1000u;
            constexpr uint32_t kZeroExtend = 0x2000u;
            constexpr uint32_t kKnown =
                kConstOffset | kOffset | kSignExtend | kZeroExtend;
            if (mask & ~kKnown)
                return fail(error,
                            "OpImageWrite image operands are not supported "
                            "(only ConstOffset/Offset and SignExtend/"
                            "ZeroExtend are accepted for storage images)");
            if ((mask & kSignExtend) && (mask & kZeroExtend))
                return fail(error,
                            "OpImageWrite cannot specify both SignExtend and "
                            "ZeroExtend");
            size_t idx = 4;
            if (mask & kConstOffset) {
                if (idx >= ins.args.size())
                    return fail(error,
                                "OpImageWrite ConstOffset operand is missing");
                write_offset_id = ins.args[idx++];
                write_has_offset = true;
            }
            if (mask & kOffset) {
                if (write_has_offset)
                    return fail(error,
                                "OpImageWrite must specify at most one of "
                                "ConstOffset and Offset");
                if (idx >= ins.args.size())
                    return fail(error,
                                "OpImageWrite Offset operand is missing");
                write_offset_id = ins.args[idx++];
                write_has_offset = true;
            }
            if (idx != ins.args.size())
                return fail(error,
                            "OpImageWrite has trailing operands after image "
                            "operands");
        }
        {
            Emitted tc;
            if (!storage_image_coord(coord, image.texel_buffer,
                                     image.storage_1d, image.storage_arrayed,
                                     image.storage_3d, &tc, error))
                return false;
            coord = tc;
        }
        if (write_has_offset) {
            const uint32_t need_off =
                (image.texel_buffer || image.storage_1d)
                    ? 1u
                    : (image.storage_3d ? 3u : 2u);
            std::vector<Emitted> oc;
            bool osigned = false, ozero = true;
            if (!validate_image_offset_operand(write_offset_id, need_off,
                                               "OpImageWrite", &oc, &osigned,
                                               &ozero, error))
                return false;
            if (!ozero) {
                auto add_coord = [&](uint32_t idx, const std::string& off) {
                    coord.comps[idx].text = tmp_expr(
                        "add i32 " + coord.comp(idx).text + ", " + off);
                };
                if (image.texel_buffer)
                    add_coord(1u, oc[0].text);
                else if (image.storage_1d)
                    add_coord(0u, oc[0].text);
                else if (image.storage_3d) {
                    add_coord(0u, oc[0].text);
                    add_coord(1u, oc[1].text);
                    add_coord(2u, oc[2].text);
                } else {
                    add_coord(0u, oc[0].text);
                    add_coord(1u, oc[1].text);
                }
            }
        }
        const std::string z_tail =
            image.storage_3d ? ", i32 " + coord.comp(2).text : "";
        auto store_u32_word = [&](const std::string& word) {
            emit_line(
                image.storage_array
                    ? "call void @aurora.storage_image_store_u32_array(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          std::to_string(image.storage_array_count) +
                          ", i32 " + image.storage_array_index + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + word + z_tail +")"
                    : "call void @aurora.storage_image_store_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + word + z_tail +")");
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
                              w[1] + z_tail +")"
                        : "call void @aurora.storage_image_store_pair(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + w[0] + ", i32 " +
                              w[1] + z_tail +")");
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
                              b + z_tail +")"
                        : std::string("call void @aurora.") + fn_base +
                              "(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + a + ", i32 " +
                              b + z_tail +")");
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
                          coord.comp(1).text + ", i32 " + packed + z_tail +")"
                    : "call void @aurora.storage_image_store_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + packed + z_tail +")");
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
                          coord.comp(1).text + ", i32 " + word + z_tail +")"
                    : "call void @aurora.storage_image_store_u32(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + word + z_tail +")");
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
                                  coord.comp(1).text + ", i32 " + word + z_tail +")"
                            : "call void @aurora.storage_image_store_u32(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + word + z_tail +")");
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
                                  coord.comp(1).text + ", i32 " + v0 + z_tail +")"
                            : std::string("call void ") + fn + "(i32 " +
                                  std::to_string(image.storage_desc) +
                                  ", i32 " + coord.comp(0).text + ", i32 " +
                                  coord.comp(1).text + ", i32 " + v0 + z_tail +")");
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
                              coord.comp(1).text + ", i32 " + word + z_tail +")"
                        : "call void @aurora.storage_image_store_u32(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + word + z_tail +")");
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
                          z_tail +")"
                    : "call void @aurora.storage_image_store_pair(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + lo + ", i32 " + hi +
                          z_tail +")");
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
                          z_tail +")"
                    : "call void @aurora.storage_image_store_rgba16f(i32 " +
                          std::to_string(image.storage_desc) + ", i32 " +
                          coord.comp(0).text + ", i32 " +
                          coord.comp(1).text + ", i32 " + lo + ", i32 " + hi +
                          z_tail +")");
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
                              coord.comp(1).text + ", i32 " + h0 + z_tail +")"
                        : "call void @aurora.storage_image_store_b16(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + h0 + z_tail +")");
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
                              coord.comp(1).text + ", i32 " + word + z_tail +")"
                        : "call void @aurora.storage_image_store_u32(i32 " +
                              std::to_string(image.storage_desc) + ", i32 " +
                              coord.comp(0).text + ", i32 " +
                              coord.comp(1).text + ", i32 " + word + z_tail +")");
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
                      ", i32 " + word + z_tail +")"
                : "call void @aurora.storage_image_store(i32 " +
                      std::to_string(image.storage_desc) + ", i32 " +
                      coord.comp(0).text + ", i32 " + coord.comp(1).text +
                      ", i32 " + word + z_tail +")");
        return true;
    }

    // OpImageQuerySizeLod / OpImageQueryLevels on a combined sampled image.
    // The descriptor carries the runtime dimensions in the constant bank; the
    // backend lowers the width/height/mip-count/layer/depth intrinsics to
    // immediate-offset LDC reads from the bound descriptor slot (static
    // binding indices only).
    bool Frontend::image_query_sampled(const Insn& ins, bool levels,
                             std::string* error) {
        const char* what = levels ? "OpImageQueryLevels" : "OpImageQuerySizeLod";
        if (levels) {
            if (ins.args.size() != 3)
                return fail(error, "malformed OpImageQueryLevels");
        } else if (ins.args.size() != 4) {
            return fail(error, "malformed OpImageQuerySizeLod");
        }
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        Emitted image;
        if (!operand(ins.args[2], &image, error)) return false;
        if (levels && image.storage_image && !image.texel_buffer) {
            const Type* rt = type_of(result_type);
            if (!rt || rt->kind != Type::Int || rt->width != 32)
                return fail(error,
                            "OpImageQueryLevels result must be a 32-bit "
                            "integer scalar");
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            out.text = "1";
            values_[result_id] = out;
            return true;
        }
        if (!image.sampled_image || !image.image_only || image.texel_buffer ||
            image.storage_image || image.sampled_subpass)
            return fail(error, std::string(what) +
                                   " requires an Image operand extracted from "
                                   "a combined sampled image (OpImage)");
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
        if (!rt)
            return fail(error, "OpImageQuerySizeLod result has an unknown "
                               "type");
        const bool one_d = image.sampled_1d;
        const bool volume = image.sampled_volume;
        const bool arrayed = image.sampled_arrayed;
        uint32_t expected = 2;
        if (one_d)
            expected = arrayed ? 2u : 1u;
        else if (volume)
            expected = 3u;
        else
            expected = arrayed ? 3u : 2u;  // 2D or cube
        if (expected == 1) {
            if (rt->kind != Type::Int || rt->width != 32)
                return fail(error,
                            "OpImageQuerySizeLod for a 1D image must produce "
                            "a 32-bit integer scalar");
        } else {
            if (rt->kind != Type::Vector || rt->count != expected)
                return fail(error,
                            "OpImageQuerySizeLod result must have " +
                                std::to_string(expected) +
                                " integer components for this image shape");
            const Type* re = type_of(rt->elem);
            if (!re || re->kind != Type::Int || re->width != 32)
                return fail(error,
                            "OpImageQuerySizeLod result components must be "
                            "32-bit integers");
        }
        Emitted lod;
        if (!operand(ins.args[3], &lod, error)) return false;
        if (lod.is_vector() || lod.ty != "i32")
            return fail(error,
                        "OpImageQuerySizeLod Level of Detail must be a "
                        "32-bit integer scalar");
        // Clamp the shift count to [0, 31] so negative/huge LOD values are
        // deterministic and never produce an LLVM out-of-range shift.
        const std::string lodv = lod.text;
        const std::string nonneg = tmp_expr(
            "select i1 " +
            tmp_expr("icmp slt i32 " + lodv + ", 0") +
            ", i32 0, i32 " + lodv);
        const std::string shift = tmp_expr(
            "select i1 " +
            tmp_expr("icmp sgt i32 " + nonneg + ", 31") +
            ", i32 31, i32 " + nonneg);
        auto shift_max1 = [&](const std::string& dim) {
            const std::string shifted =
                tmp_expr("lshr i32 " + dim + ", " + shift);
            const std::string gt1 =
                tmp_expr("icmp ugt i32 " + shifted + ", 1");
            return tmp_expr("select i1 " + gt1 + ", i32 " + shifted +
                            ", i32 1");
        };
        const std::string w = shift_max1(tmp_expr(
            "call i32 @aurora.texture_width(i32 " + image.tex_desc + ")"));
        std::vector<std::string> comps;
        comps.push_back(w);
        if (!one_d) {
            comps.push_back(shift_max1(tmp_expr(
                "call i32 @aurora.texture_height(i32 " + image.tex_desc +
                ")")));
            if (volume)
                comps.push_back(shift_max1(tmp_expr(
                    "call i32 @aurora.texture_depth(i32 " + image.tex_desc +
                    ")")));
            else if (arrayed) {
                std::string layers = tmp_expr(
                    "call i32 @aurora.texture_layers(i32 " + image.tex_desc +
                    ")");
                if (image.sampled_cube)
                    layers = tmp_expr("udiv i32 " + layers + ", 6");
                comps.push_back(layers);
            }
        } else if (arrayed) {
            comps.push_back(tmp_expr(
                "call i32 @aurora.texture_layers(i32 " + image.tex_desc +
                ")"));
        }
        if (comps.size() != expected)
            return fail(error,
                        "OpImageQuerySizeLod image shape/component mismatch");
        Emitted out;
        out.ty = "i32";
        out.uniform = false;
        if (expected == 1) {
            out.text = comps[0];
        } else {
            for (const std::string& c : comps) {
                Emitted ce;
                ce.ty = "i32";
                ce.uniform = false;
                ce.text = c;
                out.comps.push_back(ce);
            }
        }
        values_[result_id] = out;
        return true;
    }

    // OpImageQueryLod: vec2(accessed mip level, unclamped LOD).  The level
    // computation follows the Vulkan/GLSL textureQueryLod contract:
    //   lambda' = log2(rho) + mipLodBias
    //   x = ComputeAccessedLod(lambda') clamped to [minLod, maxLod], [0,
    //       maxAccessibleLevel], and rounded per the sampler mipmap mode
    //   y = lambda' (after bias, before clamps)
    // The descriptor's anisotropic-sampler flag (TEXTURE_FLAGS bits 4..5,
    // encoding maxAnisotropy 2/4/8) selects the shared TMU/RefBackend bounded
    // footprint contract: rho is the minor-axis length of the 2x2 derivative
    // covariance of the texel-scaled U/V gradients for anisotropic samplers
    // and the historical L-infinity footprint when the code is 0 (1x).  For
    // 3D volumes the anisotropic footprint is min(minor_uv, max(|dw/dx|*depth,
    // |dw/dy|*depth)) when the W length is nonzero, matching
    // texture_aniso_volume(); the sampler limit only selects the TMU tap
    // budget, not this LOD.  The ellipse needs a square root of the smaller
    // eigenvalue; a bit-seeded Newton reciprocal-sqrt uses only FMUL/FSUB,
    // integer shifts/subtracts and selects, so the lowering stays on the
    // bounded AISA FPU/ALU subset implemented by RTL (no FDIV/FSQRT).  A zero
    // anisotropic minor length maps to the shared -128-level saturation
    // before bias/clamps.  1D/1DArray/2D/2DArray/3D/Cube/CubeArray and their
    // depth (shadow) variants are supported: cube directions project raw d/dx
    // and d/dy onto the selected face's (s,t) coordinates with the same TMU
    // table used by explicit/implicit cube sampling, and 3D includes W
    // gradients.  The coordinate has one component per spatial dimension
    // (array layers and the shadow reference are not part of OpImageQueryLod).
    // Integer sampled images remain bounded by the existing one-mip
    // descriptor contract (multi-mip integer images reject at image creation
    // before this lowering runs, and ICD integer samplers reject anisotropy).
    bool Frontend::image_query_lod(const Insn& ins, std::string* error) {
        if (ins.args.size() != 4)
            return fail(error, "malformed OpImageQueryLod");
        const Type* rt = type_of(ins.args[0]);
        if (!rt || rt->kind != Type::Vector || rt->count != 2)
            return fail(error, "OpImageQueryLod result must be a 2-component "
                               "float vector");
        const Type* re = type_of(rt->elem);
        if (!re || re->kind != Type::Float || re->width != 32)
            return fail(error, "OpImageQueryLod result must have 32-bit "
                               "float components");
        if (!graphics_ || exec_model_ != ExecutionModelFragment)
            return fail(error, "OpImageQueryLod is only supported in fragment "
                               "shaders (compute derivative-group modes are "
                               "not supported)");
        Emitted image, coord;
        if (!operand(ins.args[2], &image, error) ||
            !operand(ins.args[3], &coord, error))
            return false;
        if (!image.sampled_image || image.image_only || image.texel_buffer ||
            image.storage_image || image.sampled_subpass)
            return fail(error,
                        "OpImageQueryLod requires a Sampled Image operand "
                        "(loaded combined sampler2D and friends)");
        if (image.tex_desc.empty())
            return fail(error,
                        "OpImageQueryLod sampled image has no descriptor "
                        "slot");
        if (image.sampled_ms)
            return fail(error,
                        "OpImageQueryLod is not valid for multisampled sampled "
                        "images");
        const bool one_d = image.sampled_1d;
        const bool volume = image.sampled_volume;
        const bool cube = image.sampled_cube;
        // OpImageQueryLod coordinates contain only the spatial components:
        // float for 1D/1DArray, vec2 for 2D/2DArray, vec3 for 3D/Cube/
        // CubeArray (GLSL textureQueryLod has no array-layer or dref operand).
        const uint32_t coord_comps = one_d ? 1u : (volume || cube ? 3u : 2u);
        if (coord.is_vector()) {
            if (coord.count() < coord_comps)
                return fail(error,
                            "OpImageQueryLod coordinate has too few "
                            "components for the sampled image shape");
            for (uint32_t c = 0; c < coord_comps; ++c)
                if (coord.comp(c).ty != "float")
                    return fail(error,
                                "OpImageQueryLod coordinate components must "
                                "be 32-bit floats");
        } else {
            if (coord_comps != 1 || coord.ty != "float")
                return fail(error,
                            "OpImageQueryLod coordinate must be a 32-bit "
                            "float vector for this image shape");
        }
        for (uint32_t c = 0; c < coord_comps; ++c)
            if (coord.comp(c).deriv_uses_flat)
                return fail(error,
                            "OpImageQueryLod of a flat-qualified fragment "
                            "input is not supported (flat inputs have no "
                            "interpolated derivative gradient)");
        std::string dux = "0.000000e+00", duy = "0.000000e+00";
        std::string dvx = "0.000000e+00", dvy = "0.000000e+00";
        std::string dwx = "0.000000e+00", dwy = "0.000000e+00";
        bool grad_ok = true;
        if (cube) {
            std::string gxx, gxy, gxz, gyx, gyy, gyz;
            grad_ok = value_derivative(coord.comp(0), false, &gxx, error) &&
                      value_derivative(coord.comp(0), true, &gyx, error) &&
                      value_derivative(coord.comp(1), false, &gxy, error) &&
                      value_derivative(coord.comp(1), true, &gyy, error) &&
                      value_derivative(coord.comp(2), false, &gxz, error) &&
                      value_derivative(coord.comp(2), true, &gyz, error);
            if (grad_ok)
                cube_face_gradients(coord, gxx, gxy, gxz, gyx, gyy, gyz,
                                    &dux, &dvx, &duy, &dvy);
        } else {
            grad_ok = value_derivative(coord.comp(0), false, &dux, error) &&
                      value_derivative(coord.comp(0), true, &duy, error);
            if (grad_ok && !one_d) {
                grad_ok =
                    value_derivative(coord.comp(1), false, &dvx, error) &&
                    value_derivative(coord.comp(1), true, &dvy, error);
            }
            if (grad_ok && volume) {
                grad_ok =
                    value_derivative(coord.comp(2), false, &dwx, error) &&
                    value_derivative(coord.comp(2), true, &dwy, error);
            }
        }
        if (!grad_ok) {
            if (error->empty())
                return fail(error,
                            "OpImageQueryLod needs the fragment coordinate "
                            "derivatives, but the coordinate is not a direct "
                            "smooth/noperspective fragment input (or a linear "
                            "expression of one)");
            return false;
        }
        auto flit = [](float v) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            return float_literal_bits(b);
        };
        auto fmul = [&](const std::string& a, const std::string& b) {
            return tmp_expr("fmul float " + a + ", " + b);
        };
        auto fadd = [&](const std::string& a, const std::string& b) {
            return tmp_expr("fadd float " + a + ", " + b);
        };
        auto fsub = [&](const std::string& a, const std::string& b) {
            return tmp_expr("fsub float " + a + ", " + b);
        };
        const std::string desc = image.tex_desc;
        const std::string width_i = tmp_expr(
            "call i32 @aurora.texture_width(i32 " + desc + ")");
        const std::string height_i = tmp_expr(
            "call i32 @aurora.texture_height(i32 " + desc + ")");
        const std::string width_f = tmp_expr(
            "sitofp i32 " + width_i + " to float");
        const std::string height_f = tmp_expr(
            "sitofp i32 " + height_i + " to float");
        auto fabsv = [&](const std::string& v) {
            return tmp_expr("call float @aurora.fabs(float " + v + ")");
        };
        auto fmax2 = [&](const std::string& a, const std::string& b) {
            return tmp_expr("call float @aurora.fmax(float " + a +
                            ", float " + b + ")");
        };
        // Bounded binary32 reciprocal square root on the RTL-visible FPU/ALU
        // subset: bit-seeded rsqrt refined by three Newton steps
        // (r *= 1.5 - 0.5*x*r*r).  Non-positive inputs select 0, avoiding the
        // degenerate 0 result of the Newton chain.
        auto soft_rsqrt = [&](const std::string& x) {
            const std::string pos =
                tmp_expr("fcmp ogt float " + x + ", " + flit(0.0f));
            const std::string xs = tmp_expr(
                "select i1 " + pos + ", float " + x + ", float " +
                flit(1.0f));
            const std::string bits =
                tmp_expr("bitcast float " + xs + " to i32");
            const std::string half = tmp_expr("lshr i32 " + bits + ", 1");
            const std::string seed = tmp_expr("sub i32 1597463007, " + half);
            std::string r = tmp_expr("bitcast i32 " + seed + " to float");
            const std::string xh = fmul(xs, flit(0.5f));
            for (int it = 0; it < 3; ++it) {
                const std::string rr = fmul(r, r);
                const std::string xrr = fmul(xh, rr);
                r = fmul(r, fsub(flit(1.5f), xrr));
            }
            return tmp_expr("select i1 " + pos + ", float " + r +
                            ", float " + flit(0.0f));
        };
        auto soft_sqrt = [&](const std::string& x) {
            return fmul(x, soft_rsqrt(x));
        };
        std::string depth_f;
        if (volume) {
            const std::string depth_i = tmp_expr(
                "call i32 @aurora.texture_depth(i32 " + desc + ")");
            depth_f = tmp_expr(
                "sitofp i32 " + depth_i + " to float");
        }
        const std::string da = fmul(dux, width_f);
        const std::string db = fmul(dvx, height_f);
        const std::string dc = fmul(duy, width_f);
        const std::string dd = fmul(dvy, height_f);
        std::string de = "0.000000e+00", df = "0.000000e+00";
        std::string rho = fmax2(
            fmax2(fabsv(da), fabsv(dc)),
            fmax2(fabsv(db), fabsv(dd)));
        if (volume) {
            de = fmul(dwx, depth_f);
            df = fmul(dwy, depth_f);
            rho = fmax2(rho, fmax2(fabsv(de), fabsv(df)));
        }
        const std::string rho_iso = rho;
        // Signed derivative covariance and minor eigenvalue, matching the
        // shared texture_aniso_ellipse/texture_aniso_volume contract.
        const std::string xx = fadd(fmul(da, da), fmul(dc, dc));
        const std::string yy = fadd(fmul(db, db), fmul(dd, dd));
        const std::string xy = fadd(fmul(da, db), fmul(dc, dd));
        const std::string trace = fadd(xx, yy);
        const std::string dxy = fabsv(fsub(xx, yy));
        const std::string disc_sq =
            fadd(fmul(dxy, dxy), fmul(fmul(xy, flit(4.0f)), xy));
        // det(C) = (a*d - b*c)^2, so the minor eigenvalue length is
        // |a*d - b*c| / sqrt(lambda_max).  This avoids the catastrophic
        // cancellation of (trace - disc)/2 for rank-1 footprints, where the
        // shared contract gives an exact zero minor length.
        const std::string cross = fsub(fmul(da, dd), fmul(db, dc));
        const std::string disc = soft_sqrt(disc_sq);
        const std::string lam_max = fmul(fadd(trace, disc), flit(0.5f));
        const std::string minor =
            fmul(fabsv(cross), soft_rsqrt(lam_max));
        std::string aniso_rho = minor;
        if (volume) {
            const std::string wlen = fmax2(fabsv(de), fabsv(df));
            const std::string wnz =
                tmp_expr("fcmp ogt float " + wlen + ", " + flit(0.0f));
            const std::string wlt =
                tmp_expr("fcmp olt float " + wlen + ", " + minor);
            const std::string usew = tmp_expr("and i1 " + wnz + ", " + wlt);
            aniso_rho = tmp_expr("select i1 " + usew + ", float " + wlen +
                                 ", float " + minor);
        }
        const std::string flags = tmp_expr(
            "call i32 @aurora.texture_flags(i32 " + desc + ")");
        // Bits 4..5 hold the sampler anisotropy exponent (0=1x, 1=2x,
        // 2=4x, 3=8x).  Any nonzero code selects the minor-axis footprint.
        const std::string aniso_bits = tmp_expr(
            "and i32 " + tmp_expr("lshr i32 " + flags + ", 4") + ", 3");
        const std::string aniso_on =
            tmp_expr("icmp ne i32 " + aniso_bits + ", 0");
        const std::string rho_sel = tmp_expr(
            "select i1 " + aniso_on + ", float " + aniso_rho +
            ", float " + rho_iso);
        std::string lod_raw = emit_float_log2(rho_sel);
        // The shared Q16 LOD contract saturates a zero anisotropic footprint
        // (rank-1/zero derivative) to -128 levels instead of -inf; keep the
        // historical isotropic log2(0) result untouched.
        const std::string aniso_zero =
            tmp_expr("fcmp ole float " + aniso_rho + ", " + flit(0.0f));
        const std::string floor_aniso =
            tmp_expr("and i1 " + aniso_on + ", " + aniso_zero);
        lod_raw = tmp_expr(
            "select i1 " + floor_aniso + ", float " + flit(-128.0f) +
            ", float " + lod_raw);
        // Signed Q4.4 mipLodBias in bits 8..15.
        const std::string bias_s = tmp_expr(
            "ashr i32 " + tmp_expr("shl i32 " + flags + ", 16") + ", 24");
        const std::string bias_f = tmp_expr(
            "fmul float " + tmp_expr("sitofp i32 " + bias_s + " to float") +
            ", " + flit(0.0625f));
        const std::string lod = tmp_expr(
            "fadd float " + lod_raw + ", " + bias_f);
        const std::string min_bits = tmp_expr(
            "and i32 " + tmp_expr("lshr i32 " + flags + ", 19") + ", 15");
        const std::string max_bits = tmp_expr(
            "and i32 " + tmp_expr("lshr i32 " + flags + ", 23") + ", 15");
        const std::string min_f = tmp_expr(
            "sitofp i32 " + min_bits + " to float");
        const std::string max_f = tmp_expr(
            "sitofp i32 " + max_bits + " to float");
        const std::string mip_count = tmp_expr(
            "call i32 @aurora.texture_mip_count(i32 " + desc + ")");
        const std::string max_level_i =
            tmp_expr("sub i32 " + mip_count + ", 1");
        const std::string max_level_f = tmp_expr(
            "sitofp i32 " + max_level_i + " to float");
        std::string clamped = tmp_expr(
            "call float @aurora.fmax(float " + lod + ", float " + min_f +
            ")");
        clamped = tmp_expr(
            "call float @aurora.fmin(float " + clamped + ", float " + max_f +
            ")");
        clamped = tmp_expr(
            "call float @aurora.fmax(float " + clamped + ", float " +
            flit(0.0f) + ")");
        clamped = tmp_expr(
            "call float @aurora.fmin(float " + clamped + ", float " +
            max_level_f + ")");
        const std::string tri_bit = tmp_expr(
            "and i32 " + flags + ", 2");
        const std::string tri = tmp_expr(
            "icmp ne i32 " + tri_bit + ", 0");
        const std::string nearest = tmp_expr(
            "fsub float " +
            tmp_expr("call float @aurora.fceil(float " +
                     tmp_expr("fadd float " + clamped + ", " + flit(0.5f)) +
                     ")") +
            ", " + flit(1.0f));
        const std::string accessed = tmp_expr(
            "select i1 " + tri + ", float " + clamped + ", float " + nearest);
        Emitted out;
        out.ty = "float";
        out.uniform = false;
        Emitted cx;
        cx.ty = "float";
        cx.uniform = false;
        cx.text = accessed;
        Emitted cy;
        cy.ty = "float";
        cy.uniform = false;
        cy.text = lod;
        out.comps.push_back(cx);
        out.comps.push_back(cy);
        values_[ins.args[1]] = out;
        return true;
    }

    bool Frontend::image_query_samples(const Insn& ins, std::string* error) {
        if (ins.args.size() != 3)
            return fail(error, "malformed OpImageQuerySamples");
        const Type* rt = type_of(ins.args[0]);
        if (!rt || rt->kind != Type::Int || rt->width != 32)
            return fail(error, "OpImageQuerySamples result must be a 32-bit "
                               "integer scalar");
        Emitted image;
        if (!operand(ins.args[2], &image, error)) return false;
        if (image.storage_image && !image.sampled_image) {
            if (image.storage_1d || image.texel_buffer)
                return fail(error,
                            "OpImageQuerySamples requires a 2D image");
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            out.text = "1";
            values_[ins.args[1]] = out;
            return true;
        }
        if (!image.sampled_image || !image.image_only || image.texel_buffer ||
            image.sampled_subpass)
            return fail(error,
                        "OpImageQuerySamples requires an Image operand "
                        "extracted from a 2D sampled image");
        if (image.sampled_1d || image.sampled_cube || image.sampled_volume ||
            image.sampled_arrayed)
            return fail(error, "OpImageQuerySamples requires a 2D image");
        if (image.tex_desc.empty())
            return fail(error,
                        "OpImageQuerySamples sampled image has no descriptor "
                        "slot");
        Emitted out;
        out.ty = "i32";
        out.uniform = false;
        out.text = image.sampled_ms
                       ? tmp_expr("call i32 @aurora.texture_sample_count(i32 " +
                                  image.tex_desc + ")")
                       : "1";
        values_[ins.args[1]] = out;
        return true;
    }

    bool Frontend::image_query_size_storage(const Insn& ins, std::string* error) {
        if (ins.args.size() < 3)
            return fail(error, "malformed OpImageQuerySize");
        const uint32_t result_type = ins.args[0];
        const uint32_t result_id = ins.args[1];
        const Type* rt = type_of(result_type);
        Emitted image;
        if (!operand(ins.args[2], &image, error)) return false;
        if (image.sampled_image && !image.storage_image &&
            !image.texel_buffer) {
            if (!image.image_only)
                return fail(error,
                            "OpImageQuerySize requires an Image operand "
                            "(use OpImage to extract the image)");
            if (image.sampled_subpass)
                return fail(error,
                            "OpImageQuerySize is not valid for SubpassData "
                            "images");
            if (image.tex_desc.empty())
                return fail(error,
                            "OpImageQuerySize sampled image has no "
                            "descriptor slot");
            const bool one_d = image.sampled_1d;
            const bool volume = image.sampled_volume;
            const bool arrayed = image.sampled_arrayed;
            uint32_t expected = 2;
            if (one_d)
                expected = arrayed ? 2u : 1u;
            else if (volume)
                expected = 3u;
            else
                expected = arrayed ? 3u : 2u;
            if (!rt)
                return fail(error,
                            "OpImageQuerySize result has an unknown type");
            if (expected == 1) {
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error,
                                "OpImageQuerySize for a 1D sampled image "
                                "must produce a 32-bit integer scalar");
            } else {
                if (rt->kind != Type::Vector || rt->count != expected)
                    return fail(error,
                                "OpImageQuerySize result must have " +
                                    std::to_string(expected) +
                                    " integer components for this image "
                                    "shape");
                const Type* re = type_of(rt->elem);
                if (!re || re->kind != Type::Int || re->width != 32)
                    return fail(error,
                                "OpImageQuerySize result components must be "
                                "32-bit integers");
            }
            std::vector<std::string> comps;
            comps.push_back(tmp_expr(
                "call i32 @aurora.texture_width(i32 " + image.tex_desc +
                ")"));
            if (!one_d) {
                comps.push_back(tmp_expr(
                    "call i32 @aurora.texture_height(i32 " + image.tex_desc +
                    ")"));
                if (volume)
                    comps.push_back(tmp_expr(
                        "call i32 @aurora.texture_depth(i32 " +
                        image.tex_desc + ")"));
                else if (arrayed) {
                    std::string layers = tmp_expr(
                        "call i32 @aurora.texture_layers(i32 " +
                        image.tex_desc + ")");
                    if (image.sampled_cube)
                        layers = tmp_expr("udiv i32 " + layers + ", 6");
                    comps.push_back(layers);
                }
            } else if (arrayed) {
                comps.push_back(tmp_expr(
                    "call i32 @aurora.texture_layers(i32 " +
                    image.tex_desc + ")"));
            }
            if (comps.size() != expected)
                return fail(error,
                            "OpImageQuerySize image shape/component "
                            "mismatch");
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            if (expected == 1) {
                out.text = comps[0];
            } else {
                for (const std::string& c : comps) {
                    Emitted ce;
                    ce.ty = "i32";
                    ce.uniform = false;
                    ce.text = c;
                    out.comps.push_back(ce);
                }
            }
            values_[result_id] = out;
            return true;
        }
        if (image.storage_3d) {
            if (!rt || rt->kind != Type::Vector || rt->count != 3)
                return fail(error,
                            "OpImageQuerySize for a 3D storage image must "
                            "produce an ivec3/uvec3");
            const Type* re = type_of(rt->elem);
            if (!re || re->kind != Type::Int || re->width != 32)
                return fail(error,
                            "OpImageQuerySize 3D storage image result "
                            "components must be 32-bit integers");
            if (!storage_image_handle(image, "OpImageQuerySize", error))
                return false;
            Emitted out;
            out.ty = "i32";
            out.uniform = false;
            for (uint32_t c = 0; c < 3; ++c) {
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

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
