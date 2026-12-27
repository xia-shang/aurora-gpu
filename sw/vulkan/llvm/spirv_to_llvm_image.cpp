// Sampled and storage image lowering and image query helpers.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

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
        bool has_bias = false;
        uint32_t lod_id = 0, gradx_id = 0, grady_id = 0, bias_id = 0;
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
            const uint32_t mask = ins.args[4];
            size_t operand_index = 5;
            // Image operand order follows the SPIR-V ImageOperands bit order:
            // Bias (0x1), Lod (0x2), Grad (0x4), ConstOffset (0x8),
            // Offset (0x10), ConstOffsets (0x20), Sample (0x40), MinLod
            // (0x80).
            if (mask & 0x1u) {
                if (operand_index >= ins.args.size())
                    return fail(error,
                                "OpImageSampleImplicitLod Bias operand is "
                                "missing");
                bias_id = ins.args[operand_index++];
                has_bias = true;
            }
            if (mask != 0x1u) {
                std::string unsupported;
                if (mask & ~0x1u)
                    unsupported = " (unsupported operands: Grad/offset/"
                                  "MinLod/Sample)";
                return fail(error,
                            "OpImageSampleImplicitLod image operands" +
                                unsupported + " are not supported");
            }
            if (operand_index != ins.args.size())
                return fail(error,
                            "OpImageSampleImplicitLod has trailing operands "
                            "after Bias");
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
        // Integer formats have no filtering or mip LODs: implicit-LOD and
        // explicit Lod 0 both lower to the single-level integer TEX opcode
        // (the descriptor layer enforces nearest filtering and mipLevels=1);
        // Grad and nonzero/dynamic explicit Lod are still rejected loudly
        // instead of silently returning floats or picking a mip level.
        if (image.sampled_int && (use_explicit_grad || use_txl))
            return fail(error,
                        "integer sampled images support only Lod 0 "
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
        } else if (!explicit_lod && !image.sampled_int) {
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
        std::string bias_arg = "0.000000e+00";
        if (has_bias) {
            Emitted bias_val;
            if (!operand(bias_id, &bias_val, error)) return false;
            if (bias_val.is_vector() || bias_val.ty != "float")
                return fail(error,
                            "OpImageSampleImplicitLod Bias operand must be a "
                            "32-bit float scalar");
            bias_arg = bias_val.text;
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
        bool has_bias = false;
        uint32_t lod_id = 0, gradx_id = 0, grady_id = 0, bias_id = 0;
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
        } else if (ins.args.size() > 5 && ins.args[5] != 0) {
            const uint32_t mask = ins.args[5];
            size_t operand_index = 6;
            if (mask & 0x1u) {
                if (operand_index >= ins.args.size())
                    return fail(error,
                                std::string(what) +
                                    " Bias operand is missing");
                bias_id = ins.args[operand_index++];
                has_bias = true;
            }
            if (mask != 0x1u || operand_index != ins.args.size())
                return fail(error,
                            std::string(what) +
                                " image operands (gradients/offsets/MinLod) "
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
        std::string bias_arg = "0.000000e+00";
        if (has_bias) {
            Emitted bias_val;
            if (!operand(bias_id, &bias_val, error)) return false;
            if (bias_val.is_vector() || bias_val.ty != "float")
                return fail(error,
                            std::string(what) +
                                " Bias operand must be a 32-bit float scalar");
            bias_arg = bias_val.text;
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
                    gyw + ", float " + dref.text + ", float " + bias_arg +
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
                              ", float " + dref.text + ", float " + bias_arg +
                              ")"
                        : "call float "
                          "@aurora.texture_sample_dref_grad_cube(i32 " +
                              desc + ", float " + cx + ", float " + cy +
                              ", float " + cz + ", float " + gxu +
                              ", float " + gxv + ", float " + gyu +
                              ", float " + gyv + ", float " + dref.text +
                              ", float " + bias_arg + ")");
            } else if (arrayed) {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_grad_array("
                    "i32 " + desc + ", float " + cx + ", float " + cy +
                    ", float " + layer + ", float " + gxu + ", float " + gxv +
                    ", float " + gyu + ", float " + gyv + ", float " +
                    dref.text + ", float " + bias_arg + ")");
            } else {
                out.text = tmp_expr(
                    "call float @aurora.texture_sample_dref_grad(i32 " + desc +
                    ", float " + cx + ", float " + cy + ", float " + gxu +
                    ", float " + gxv + ", float " + gyu + ", float " + gyv +
                    ", float " + dref.text + ", float " + bias_arg + ")");
            }
        }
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
        std::string ms_sample;
        if (image.sampled_ms) {
            // OpImageFetch on a multisampled image must supply an explicit
            // Sample image operand and no Lod/offset operands.
            if (ins.args.size() != 6 || ins.args[4] != 0x40u)
                return fail(error,
                            "multisampled OpImageFetch requires exactly one "
                            "Sample image operand (texelFetch(sampler2DMS, "
                            "coord, sample))");
            Emitted sample;
            if (!operand(ins.args[5], &sample, error)) return false;
            if (sample.is_vector() || sample.ty != "i32")
                return fail(error,
                            "OpImageFetch Sample operand must be a 32-bit "
                            "integer scalar");
            ms_sample = sample.text;
        } else if (ins.args.size() > 4) {
            // glslang emits `Lod 0` for texelFetch(..., 0) even though the
            // fetch is unfiltered; accept that exact form and reject anything
            // that would need mip levels, offsets or a sample index.
            const uint32_t mask = ins.args[4];
            if (mask == 2 && ins.args.size() > 5) {
                uint32_t lod = 0;
                if (!constant_u32(ins.args[5], &lod) || lod != 0)
                    return fail(error,
                                "OpImageFetch supports only Lod 0");
            } else if (mask != 0) {
                return fail(error,
                            "OpImageFetch image operands (lod, offsets) are "
                            "not supported (Sample requires sampler2DMS)");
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
    bool Frontend::storage_image_handle(const Emitted& e, const char* what,
                              std::string* error) {
        if (!e.storage_image)
            return fail(error, std::string(what) +
                                   " requires a loaded 1D/1DArray/2D storage "
                                   "image (`layout(rgba8)`/`layout(rgba16f)`/"
                                   "`layout(r32ui)`/`layout(r32i)` "
                                   "image*/uimage*/iimage*)");
        return true;
    }

    bool Frontend::storage_image_coord(const Emitted& coord, bool texel_buffer,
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
        if (ins.args.size() > 4) {
            const uint32_t mask = ins.args[4];
            constexpr uint32_t kSignExtend = 0x1000u;
            constexpr uint32_t kZeroExtend = 0x2000u;
            const bool extension_only =
                mask == 0 || mask == kSignExtend || mask == kZeroExtend;
            if (!extension_only)
                return fail(error,
                            "OpImageRead image operands (Lod, sample, offsets) "
                            "are not supported for storage images (only "
                            "SignExtend/ZeroExtend are accepted)");
        }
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
    // rho is the isotropic texel-space derivative magnitude max of the
    // fragment-input screen-space gradients.  Cube face projection is not
    // part of this bounded subset and is rejected loudly.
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
        if (image.sampled_cube)
            return fail(error,
                        "OpImageQueryLod for cube/cube-array sampled images "
                        "is not supported by the bounded subset");
        const bool one_d = image.sampled_1d;
        const bool volume = image.sampled_volume;
        const bool arrayed = image.sampled_arrayed;
        const uint32_t coord_min =
            one_d ? (arrayed ? 2u : 1u)
                  : (volume ? (arrayed ? 4u : 3u) : (arrayed ? 3u : 2u));
        if (coord.is_vector()) {
            if (coord.count() < coord_min)
                return fail(error,
                            "OpImageQueryLod coordinate has too few "
                            "components for the sampled image shape");
            for (uint32_t c = 0; c < coord_min; ++c)
                if (coord.comp(c).ty != "float")
                    return fail(error,
                                "OpImageQueryLod coordinate components must "
                                "be 32-bit floats");
        } else {
            if (coord_min != 1 || coord.ty != "float")
                return fail(error,
                            "OpImageQueryLod coordinate must be a 32-bit "
                            "float vector for this image shape");
        }
        bool coord_flat = coord.is_vector() ? coord.comp(0).deriv_uses_flat
                                            : coord.deriv_uses_flat;
        if (coord.is_vector() && coord_min > 1)
            coord_flat = coord_flat || coord.comp(1).deriv_uses_flat;
        if (coord_flat)
            return fail(error,
                        "OpImageQueryLod of a flat-qualified fragment input "
                        "is not supported (flat inputs have no interpolated "
                        "derivative gradient)");
        std::string dux, duy, dvx = "0.000000e+00", dvy = "0.000000e+00";
        std::string dwx = "0.000000e+00", dwy = "0.000000e+00";
        bool grad_ok = value_derivative(coord.comp(0), false, &dux, error) &&
                       value_derivative(coord.comp(0), true, &duy, error);
        if (grad_ok && !one_d) {
            grad_ok = value_derivative(coord.comp(1), false, &dvx, error) &&
                      value_derivative(coord.comp(1), true, &dvy, error);
        }
        if (grad_ok && volume) {
            grad_ok = value_derivative(coord.comp(2), false, &dwx, error) &&
                      value_derivative(coord.comp(2), true, &dwy, error);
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
        const std::string desc = image.tex_desc;
        const std::string width_i = tmp_expr(
            "call i32 @aurora.texture_width(i32 " + desc + ")");
        const std::string height_i = tmp_expr(
            "call i32 @aurora.texture_height(i32 " + desc + ")");
        const std::string width_f = tmp_expr(
            "sitofp i32 " + width_i + " to float");
        const std::string height_f = tmp_expr(
            "sitofp i32 " + height_i + " to float");
        const std::string sux = fmul(dux, width_f);
        const std::string svx = fmul(dvx, height_f);
        std::string sumx = fadd(fmul(sux, sux), fmul(svx, svx));
        const std::string suy = fmul(duy, width_f);
        const std::string svy = fmul(dvy, height_f);
        std::string sumy = fadd(fmul(suy, suy), fmul(svy, svy));
        if (volume) {
            const std::string depth_i = tmp_expr(
                "call i32 @aurora.texture_depth(i32 " + desc + ")");
            const std::string depth_f = tmp_expr(
                "sitofp i32 " + depth_i + " to float");
            const std::string szx = fmul(dwx, depth_f);
            const std::string szy = fmul(dwy, depth_f);
            sumx = fadd(sumx, fmul(szx, szx));
            sumy = fadd(sumy, fmul(szy, szy));
        }
        const std::string rho_x = tmp_expr(
            "call float @aurora.fsqrt(float " + sumx + ")");
        const std::string rho_y = tmp_expr(
            "call float @aurora.fsqrt(float " + sumy + ")");
        const std::string rho = tmp_expr(
            "call float @aurora.fmax(float " + rho_x + ", float " + rho_y +
            ")");
        const std::string lod_raw = emit_float_log2(rho);
        const std::string flags = tmp_expr(
            "call i32 @aurora.texture_flags(i32 " + desc + ")");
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
