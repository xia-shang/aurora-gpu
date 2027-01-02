// Pointer/access-chain materialisation and address-space conversions.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include "spirv_to_llvm_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    bool Frontend::operand(uint32_t id, Emitted* out, std::string* error) {
        if (non_semantic_result_ids_.count(id) != 0)
            return fail(error,
                        "SPIR-V semantic instruction uses the result of a "
                        "non-semantic OpExtInst (id " +
                            std::to_string(id) + ")");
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
        // OpConstantNull/OpUndef for an aggregate is stored as a single zero
        // word; materialize it as a zero scalarised vector/matrix/array/struct.
        if (c.null_constant && !c.composite && t->kind != Type::Pointer &&
            t->kind != Type::Coop &&
            (t->kind == Type::Array || t->kind == Type::Struct)) {
            if (!materialize_zero_value(c.type, &e, error)) return false;
            *out = e;
            return true;
        }
        if (!c.composite && t->kind == Type::Vector &&
            c.words.size() == 1 && c.words[0] == 0) {
            const Type* et = type_of(t->elem);
            if (!et) return fail(error, "vector null constant has an unknown "
                                         "element type");
            e.ty = promoted_ty(*et);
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
            std::vector<uint32_t> expanded_words;
            const std::vector<uint32_t>* words_ptr = &c.words;
            if (c.replicated) {
                if (c.words.size() != 1)
                    return fail(error,
                                "replicated composite constant has a "
                                "malformed Value operand");
                auto vit = constants_.find(c.words[0]);
                if (vit == constants_.end())
                    return fail(error,
                                "replicated composite constant Value %" +
                                    std::to_string(c.words[0]) +
                                    " is not a constant or OpUndef");
                uint32_t count = 0;
                if (!replicated_composite_constituents(
                        c.type, vit->second.type, &count,
                        "Replicated composite constant", error))
                    return false;
                expanded_words.assign(count, c.words[0]);
                words_ptr = &expanded_words;
            }
            const std::vector<uint32_t>& words = *words_ptr;
            if (t->kind == Type::Struct) {
                if (words.size() != t->members.size())
                    return fail(error, "struct constant member count "
                                       "mismatch");
                e.struct_value = true;
                e.uniform = true;
                std::function<bool(const Emitted&)> flatten =
                    [&](const Emitted& part) -> bool {
                    if (part.struct_value || part.array_value ||
                        part.is_vector() || part.is_matrix()) {
                        for (const Emitted& c2 : part.comps)
                            if (!flatten(c2)) return false;
                        return true;
                    }
                    if (part.ty.empty() || part.ty == "ptr" ||
                        part.is_vector() || part.is_matrix())
                        return fail(error, "struct constant element type is "
                                           "not a supported scalar");
                    e.comps.push_back(part);
                    e.uniform = e.uniform && part.uniform;
                    return true;
                };
                for (uint32_t word : words) {
                    Emitted ce;
                    if (!operand(word, &ce, error)) return false;
                    if (!flatten(ce)) return false;
                }
                if (e.comps.empty()) {
                    if (!is_empty_aggregate_type(c.type))
                        return fail(error,
                                    "empty struct constants are not "
                                    "supported");
                    e.aggregate_type = c.type;
                    e.ty = "";
                    *out = e;
                    return true;
                }
                e.ty = e.comps[0].ty;
                e.aggregate_type = c.type;
                *out = e;
                return true;
            }
            if (t->kind == Type::Vector) {
                e.ty = promoted_ty(*type_of(t->elem));
                for (uint32_t word : words) {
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
                e.ty = promoted_ty(*type_of(col->elem));
                for (uint32_t word : words) {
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
                if (words.size() != t->count)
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
                for (uint32_t word : words) {
                    Emitted ce;
                    if (!operand(word, &ce, error)) return false;
                    if (!flatten_emitted_scalars(ce, &e.comps, error))
                        return false;
                }
                if (e.comps.size() != value_scalars(t))
                    return fail(error, "array constant flattened size "
                                       "mismatch");
                for (const Emitted& part : e.comps)
                    e.uniform = e.uniform && part.uniform;
                *out = e;
                return true;
            }
            if (t->kind == Type::Struct) {
                e.struct_value = true;
                e.uniform = true;
                for (uint32_t word : words) {
                    Emitted ce;
                    if (!operand(word, &ce, error)) return false;
                    if (!flatten_emitted_scalars(ce, &e.comps, error))
                        return false;
                }
                if (e.comps.size() != value_scalars(t))
                    return fail(error, "struct constant flattened size "
                                       "mismatch");
                if (!e.comps.empty()) e.ty = e.comps.front().ty;
                for (const Emitted& part : e.comps)
                    e.uniform = e.uniform && part.uniform;
                *out = e;
                return true;
            }
            return fail(error, "composite constant is not a vector, matrix, "
                               "array or struct");
        }
        if (t->kind == Type::Matrix) {
            // OpConstantNull on a matrix.
            const Type* col = type_of(t->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "matrix constant has a bad column type");
            e.matrix = true;
            e.rows = col->count;
            e.ty = promoted_ty(*type_of(col->elem));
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
                e.ty = promoted_ty(*t);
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
    void Frontend::ensure_base(Ptr* p) {
        if (!p->llvm.empty()) return;
        if (p->pointer_value_ready) {
            if (p->space == Ptr::Space::Storage && !p->val_addr.empty()) {
                p->llvm = tmp_expr("call ptr @aurora.buffer_ptr(i64 " +
                                   p->val_addr + ")");
                if (robust_buffer_access_for(p->storage) && !p->val_base.empty() &&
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
                    if (robust_buffer_access_for(p->storage)) {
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
                if (robust_buffer_access_for(p->storage)) {
                    p->range_llvm = tmp_expr(
                        "call i64 @aurora.buffer_range(i32 " +
                        std::to_string(it->second) + ")");
                    if (p->offset_expr.empty()) p->offset_expr = "0";
                }
                if (cacheable) {
                    desc_base_cache_[key] = p->llvm;
                    if (robust_buffer_access_for(p->storage))
                        desc_range_cache_[key] = p->range_llvm;
                }
            }
        }
    }

    void Frontend::flush_ptr(Ptr* p) {
        if (p->const_offset == 0 || p->llvm.empty()) return;
        if (robust_buffer_access_for(p->storage) && !p->base_llvm.empty()) {
            const std::string cur =
                p->offset_expr.empty() ? "0" : p->offset_expr;
            p->offset_expr = tmp_expr(
                "add i64 " + cur + ", " + std::to_string(p->const_offset));
        }
        const std::string t = tmp_expr(
            "getelementptr i8, ptr " + p->llvm + ", i64 " +
            std::to_string(p->const_offset));
        p->llvm = t;
        p->const_offset = 0;
    }

    bool Frontend::append_dynamic_index(Ptr* p, uint32_t index_id,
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
        if ((stride % 4) != 0) p->aligned4 = false;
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
        if (robust_buffer_access_for(p->storage) && !p->base_llvm.empty()) {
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
        const std::string t = tmp_expr(
            "getelementptr i8, ptr " + p->llvm + ", " + idx.ty + " " +
            scaled);
        p->llvm = t;
        return true;
    }

    bool Frontend::append_pointer_leaf_types(uint32_t type_id,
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
    bool Frontend::setup_pointer_aggregate_var(uint32_t aggregate_type_id,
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
                // Workgroup offset 0 is a valid non-null pointer; represent
                // the null pointer value with the all-ones sentinel.
                const std::string slot = slots.back();
                os_ << "  store i32 -1, ptr " << slot << ", align 4\n";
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

    bool Frontend::push_dynamic_term(Ptr* p, uint32_t index_id, uint32_t stride,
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
    bool Frontend::setup_pointer_var(const Type* pv, const std::string& base,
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
            // Workgroup offset 0 is a valid pointer; initialize the slot to
            // the null-pointer sentinel rather than zero.
            emit_line("store i32 -1, ptr " + p->pv_wg_slot + ", align 4");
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
    bool Frontend::store_pointer_var_slots(const Ptr& p, const std::string& addr,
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

    bool Frontend::pointer_leaf_needs(const Ptr& p, size_t* need,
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

    bool Frontend::load_pointer_leaf_components(const Ptr& p, std::string* addr,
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
                std::string acc =
                    (p.ptr_storage_class == StorageWorkgroup) ? "-1" : "0";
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

    bool Frontend::store_pointer_leaf_components(const Ptr& p, const std::string& addr,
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
    bool Frontend::materialize_pointer_address(Ptr* p, std::string* error) {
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

    bool Frontend::materialize_pointer_value(uint32_t id, Ptr* p, std::string* error) {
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

    bool Frontend::pointer_value_components(uint32_t id, uint32_t ptr_type_id,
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
                // Workgroup shared offset 0 is a valid pointer, so null uses
                // the all-ones sentinel.
                *wg = "-1";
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

    bool Frontend::pointer_address_component(uint32_t id, uint32_t ptr_type_id,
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

    bool Frontend::pointer_from_components(uint32_t ptr_type_id, const std::string& addr,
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

    std::string Frontend::pointer_component_name(uint32_t id, const char* suffix) {
        return "%pv" + std::to_string(id) + "_" + suffix;
    }

    std::string Frontend::pointer_component_type(uint32_t ptr_type_id,
                                       const char* suffix) {
        const Type* pt = type_of(ptr_type_id);
        if (pt && pt->kind == Type::Pointer &&
            pt->width == StorageWorkgroup && std::string(suffix) == "wg")
            return "i32";
        return "i64";
    }

    bool Frontend::pointer_operand_i64(uint32_t id, std::string* out,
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
            if (ct->width == StorageWorkgroup) *out = "4294967295";
            else *out = "0";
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

    bool Frontend::array_length(const Insn& ins, std::string* error) {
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
    bool Frontend::pointer_aggregate_access_chain(const Insn& ins, const Ptr& root,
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

    bool Frontend::access_chain(const Insn& ins, std::string* error,
                      bool ptr_chain) {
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
            int64_t signed_elem = 0;
            if (constant_index_i64(ins.args[3], &signed_elem)) {
                p.const_offset += signed_elem * static_cast<int64_t>(stride);
            } else if (constant_u32(ins.args[3], &elem)) {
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
                if (p.descriptor_array_select) {
                    const char* array_fn = "aurora.buffer_array";
                    const std::string pa = tmp_expr(
                        std::string("call ptr @") + array_fn + "(i32 " +
                        std::to_string(p.descriptor_slot_a) + ", " + idx.ty +
                        " " + idx.text + ", i32 " +
                        std::to_string(p.descriptor_count) + ")");
                    const std::string pb = tmp_expr(
                        std::string("call ptr @") + array_fn + "(i32 " +
                        std::to_string(p.descriptor_slot_b) + ", " + idx.ty +
                        " " + idx.text + ", i32 " +
                        std::to_string(p.descriptor_count) + ")");
                    p.llvm = tmp_expr("select i1 " +
                                      p.descriptor_select_cond + ", ptr " +
                                      pa + ", ptr " + pb);
                    if (robust_buffer_access_for(p.storage)) {
                        const std::string ra = tmp_expr(
                            "call i64 @aurora.buffer_array_range(i32 " +
                            std::to_string(p.descriptor_slot_a) + ", " +
                            idx.ty + " " + idx.text + ", i32 " +
                            std::to_string(p.descriptor_count) + ")");
                        const std::string rb = tmp_expr(
                            "call i64 @aurora.buffer_array_range(i32 " +
                            std::to_string(p.descriptor_slot_b) + ", " +
                            idx.ty + " " + idx.text + ", i32 " +
                            std::to_string(p.descriptor_count) + ")");
                        p.base_llvm = p.llvm;
                        p.range_llvm = tmp_expr(
                            "select i1 " + p.descriptor_select_cond +
                            ", i64 " + ra + ", i64 " + rb);
                        p.offset_expr = "0";
                    }
                    p.descriptor_array = false;
                    p.descriptor_array_select = false;
                    p.descriptor_select_cond.clear();
                    p.cur_type = cur->elem;
                    continue;
                }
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
                if (robust_buffer_access_for(p.storage)) {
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
                if (!constant_u32(idx_id, &member) || member >= cur->members.size())
                    return fail(error,
                                "struct access-chain index must be constant");
                if (!p.scalars.empty()) {
                    uint32_t scalar_off = 0;
                    for (uint32_t m = 0; m < member; ++m)
                        scalar_off += value_scalars(type_of(cur->members[m]));
                    p.scalar_element += scalar_off;
                    p.cur_type = cur->members.at(member);
                    p.matrix_stride = 0;
                    p.matrix_row_major = false;
                    p.pending_matrix_layout = false;
                    continue;
                }
                if (p.space == Ptr::Space::StageOut) {
                    auto bdit = decorations_.find(p.cur_type);
                    if (bdit != decorations_.end()) {
                        auto mbit = bdit->second.member_builtins.find(member);
                        if (mbit != bdit->second.member_builtins.end()) {
                            const uint32_t b = mbit->second;
                            if (b == BuiltInPosition) {
                                p.builtin = b;
                                p.cur_type = cur->members.at(member);
                                p.matrix_stride = 0;
                                p.matrix_row_major = false;
                                p.pending_matrix_layout = false;
                                continue;
                            }
                            if (b == BuiltInPointSize) {
                                p.builtin = b;
                                p.const_offset += 16;
                                p.cur_type = cur->members.at(member);
                                p.matrix_stride = 0;
                                p.matrix_row_major = false;
                                p.pending_matrix_layout = false;
                                continue;
                            }
                            if (b == BuiltInClipDistance ||
                                b == BuiltInCullDistance) {
                                p.builtin = b;
                                p.const_offset +=
                                    static_cast<int64_t>(
                                        b == BuiltInClipDistance
                                            ? clip_distance_offset_
                                            : cull_distance_offset_);
                                p.cur_type = cur->members.at(member);
                                p.matrix_stride = 0;
                                p.matrix_row_major = false;
                                p.pending_matrix_layout = false;
                                continue;
                            }
                        }
                    }
                }
                if (p.space == Ptr::Space::StageIn ||
                    p.space == Ptr::Space::StageOut) {
                    auto sdit = decorations_.find(p.cur_type);
                    if (sdit != decorations_.end() &&
                        !sdit->second.member_locations.empty()) {
                        auto mlit =
                            sdit->second.member_locations.find(member);
                        if (mlit == sdit->second.member_locations.end())
                            return fail(error,
                                        "interface block member " +
                                            std::to_string(member) +
                                            " has no Location decoration");
                        const int64_t base_loc =
                            p.location >= 0 ? p.location : 0;
                        const int64_t off =
                            16 * (static_cast<int64_t>(mlit->second) -
                                  base_loc);
                        p.const_offset += off;
                        flush_ptr(&p);
                        p.location = static_cast<int32_t>(mlit->second);
                    } else {
                        // Interface blocks without per-member Location
                        // decorations assign consecutive location slots to
                        // the members in declaration order.  The staging
                        // layout is location-based (16 bytes per slot), not
                        // the memory Offset layout.
                        uint32_t span_before = 0;
                        for (uint32_t m = 0; m < member; ++m)
                            span_before += location_span(cur->members[m]);
                        p.const_offset +=
                            static_cast<int64_t>(span_before) * 16;
                        if (p.location >= 0)
                            p.location += static_cast<int32_t>(span_before);
                    }
                    p.cur_type = cur->members.at(member);
                    p.matrix_stride = 0;
                    p.matrix_row_major = false;
                    p.pending_matrix_layout = false;
                    continue;
                }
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
                if (p.space == Ptr::Space::StageOut &&
                    (p.builtin == BuiltInClipDistance ||
                     p.builtin == BuiltInCullDistance)) {
                    // BuiltIn ClipDistance/CullDistance are packed 32-bit
                    // float arrays (4-byte element stride), not 16-byte
                    // location slots.
                    uint32_t idx = 0;
                    if (constant_u32(idx_id, &idx)) {
                        if (cur->count != 0 && idx >= cur->count)
                            return fail(error, "array index out of range");
                        p.const_offset += static_cast<int64_t>(idx) * 4;
                        flush_ptr(&p);
                    } else {
                        if (!append_dynamic_index(&p, idx_id, 4, error))
                            return false;
                    }
                    p.cur_type = cur->elem;
                    p.matrix_stride = 0;
                    p.matrix_row_major = false;
                    p.pending_matrix_layout = false;
                    continue;
                }
                if (p.space == Ptr::Space::StageIn ||
                    p.space == Ptr::Space::StageOut) {
                    // Location arrays occupy one 16-byte slot per element
                    // regardless of the element's scalar/vector size.
                    uint32_t idx = 0;
                    if (constant_u32(idx_id, &idx)) {
                        if (cur->count != 0 && idx >= cur->count)
                            return fail(error, "array index out of range");
                        p.const_offset += static_cast<int64_t>(idx) * 16;
                        flush_ptr(&p);
                        if (p.location >= 0) p.location += idx;
                    } else {
                        if (!append_dynamic_index(&p, idx_id, 16, error))
                            return false;
                        p.location = -1;
                    }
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
                const bool stage_io = p.space == Ptr::Space::StageIn ||
                                      p.space == Ptr::Space::StageOut;
                const bool row_major = stage_io ? false : p.matrix_row_major;
                const uint32_t stride =
                    stage_io ? 16u
                             : (p.matrix_stride
                                    ? p.matrix_stride
                                    : matrix_stride(p.cur_type));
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
                    else {
                        p.const_offset +=
                            static_cast<int64_t>(idx) * column_stride;
                        if (stage_io && p.location >= 0)
                            p.location += static_cast<int32_t>(idx);
                    }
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
                    uint32_t comp_stride =
                        (p.matrix_row_major && p.matrix_stride != 0)
                            ? p.matrix_stride
                            : size_bytes(cur->elem);
                    if (p.space == Ptr::Space::StageOut &&
                        exec_model_ == ExecutionModelFragment) {
                        const Type* cet = type_of(cur->elem);
                        if (cet &&
                            ((cet->kind == Type::Int && cet->width == 16) ||
                             (cet->kind == Type::Float &&
                              cet->width == 16)))
                            comp_stride = 4;
                    }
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
                    uint32_t comp_stride =
                        (p.matrix_row_major && p.matrix_stride != 0)
                            ? p.matrix_stride
                            : size_bytes(cur->elem);
                    if (p.space == Ptr::Space::StageOut &&
                        exec_model_ == ExecutionModelFragment) {
                        const Type* cet = type_of(cur->elem);
                        if (cet &&
                            ((cet->kind == Type::Int && cet->width == 16) ||
                             (cet->kind == Type::Float &&
                              cet->width == 16)))
                            comp_stride = 4;
                    }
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
    bool Frontend::ptr_access_chain(const Insn& ins, std::string* error) {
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
            p.aligned4 = p.aligned4 && (stride % 4 == 0);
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

    bool Frontend::pointer_address_text(uint32_t id, std::string* addr, Ptr* out,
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

    bool Frontend::ptr_compare(const Insn& ins, bool equal, std::string* error) {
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

    bool Frontend::ptr_diff(const Insn& ins, std::string* error) {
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
    bool Frontend::builtin_fn(uint32_t builtin, uint32_t component, std::string* fn,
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
    bool Frontend::load_slot(const Ptr& p, uint32_t flat, uint32_t type_id,
                   Emitted* out, std::string* error) {
        if (!p.dyn_index.empty()) {
            if (p.dyn_count == 0 || p.dyn_stride == 0)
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

    bool Frontend::store_slot(const Ptr& p, uint32_t flat, uint32_t type_id,
                    const Emitted& v, std::string* error) {
        if (!p.dyn_index.empty()) {
            if (p.dyn_count == 0 || p.dyn_stride == 0)
                return fail(error,
                            "dynamic function aggregate store is out of "
                            "range");
            Ptr q = p;
            q.dyn_index.clear();
            q.dyn_count = 0;
            q.dyn_stride = 0;
            q.scalar_element = 0;
            for (uint32_t i = 0; i < p.dyn_count; ++i) {
                const size_t slot =
                    static_cast<size_t>(i) * p.dyn_stride + flat;
                if (slot >= p.scalars.size())
                    return fail(error,
                                "dynamic function aggregate slot out of "
                                "range");
                Emitted old;
                if (!load_slot(q, static_cast<uint32_t>(slot), type_id, &old,
                               error))
                    return false;
                const std::string eq = tmp_expr(
                    "icmp eq i32 " + p.dyn_index + ", " +
                    std::to_string(i));
                Emitted sel;
                sel.ty = old.ty;
                sel.uniform = false;
                sel.text = tmp_expr("select i1 " + eq + ", " + v.ty + " " +
                                    v.text + ", " + old.ty + " " + old.text);
                if (!store_slot(q, static_cast<uint32_t>(slot), type_id, sel,
                                error))
                    return false;
            }
            return true;
        }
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

    bool Frontend::load_matrix(const Ptr& p, uint32_t type_id, Emitted* out,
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
        e.ty = promoted_ty(*st);
        e.uniform = p.space == Ptr::Space::Push ||
                    p.space == Ptr::Space::InlineUniform;
        const bool stage_io = p.space == Ptr::Space::StageIn ||
                              p.space == Ptr::Space::StageOut;
        const uint32_t stride =
            stage_io ? 16u
                     : (p.matrix_stride ? p.matrix_stride
                                        : matrix_stride(type_id));
        if (stride == 0) return fail(error, "matrix column stride is unknown");
        const uint32_t elem_size = size_bytes(scalar_id);
        const bool row_major = stage_io ? false : p.matrix_row_major;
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
                    if (!load_slot(p, p.scalar_element + c * rows + r,
                                   scalar_id, &ce, error))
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
    bool Frontend::is_uvec2_type(const Type* t) const {
        if (!t || t->kind != Type::Vector || t->count != 2) return false;
        const Type* e = type_of(t->elem);
        return e && e->kind == Type::Int && e->width == 32;
    }

    bool Frontend::convert_u_to_ptr(const Insn& ins, std::string* error) {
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

    bool Frontend::convert_ptr_to_u(const Insn& ins, std::string* error) {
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

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
