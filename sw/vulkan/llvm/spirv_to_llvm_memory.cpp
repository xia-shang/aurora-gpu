// Load/store, robust guards and barrier lowering.
// (split from the single-file SPIR-V front-end; shared declarations live in
// spirv_to_llvm_internal.hpp.)
#include <algorithm>
#include "spirv_to_llvm_internal.hpp"

namespace aurora {
namespace llvm_backend {
namespace spirv_detail {

    void Frontend::append_flat_scalar_types(uint32_t type_id,
                                        std::vector<uint32_t>* out) const {
        if (!out || !type_of(type_id)) return;
        if (out->size() > 4096) return;
        const Type* t = type_of(type_id);
        switch (t->kind) {
            case Type::Vector:
                for (uint32_t c = 0; c < t->count && out->size() <= 4096; ++c)
                    out->push_back(t->elem);
                break;
            case Type::Matrix: {
                const Type* col = type_of(t->elem);
                if (!col || col->kind != Type::Vector) break;
                for (uint32_t c = 0; c < t->count && out->size() <= 4096; ++c)
                    for (uint32_t r = 0;
                         r < col->count && out->size() <= 4096; ++r)
                        out->push_back(col->elem);
                break;
            }
            case Type::Array:
                for (uint32_t i = 0; i < t->count && out->size() <= 4096; ++i)
                    append_flat_scalar_types(t->elem, out);
                break;
            case Type::Struct:
                for (uint32_t m : t->members)
                    if (out->size() <= 4096)
                        append_flat_scalar_types(m, out);
                break;
            default:
                out->push_back(type_id);
                break;
        }
    }

    bool Frontend::validate_emitted_comps(uint32_t type_id,
                                          const std::vector<Emitted>& comps,
                                          std::string* error) const {
        std::vector<uint32_t> flat;
        append_flat_scalar_types(type_id, &flat);
        if (flat.empty()) {
            if (is_empty_aggregate_type(type_id)) {
                if (!comps.empty())
                    return fail(error,
                                "empty aggregate value has scalar "
                                "components");
                return true;
            }
            return fail(error,
                        "aggregate type " + std::to_string(type_id) +
                            " has no scalar components");
        }
        if (comps.size() != flat.size())
            return fail(error,
                        "aggregate value has " + std::to_string(comps.size()) +
                            " scalar components but type " +
                            std::to_string(type_id) + " requires " +
                            std::to_string(flat.size()));
        for (size_t k = 0; k < comps.size(); ++k) {
            const Emitted& c = comps[k];
            if (!c.comps.empty() || c.matrix || c.array_value ||
                c.struct_value || c.tuple || c.coop || c.sampled_image ||
                c.storage_image || c.texel_buffer)
                return fail(error,
                            "aggregate scalar component " +
                                std::to_string(k) +
                                " is not a scalar value");
            const Type* st = type_of(flat[k]);
            const std::string sty = st ? promoted_ty(*st) : "";
            if (sty.empty() || sty == "ptr")
                return fail(error,
                            "aggregate scalar component type is not "
                            "supported");
            if (c.ty != sty)
                return fail(error,
                            "aggregate scalar component " +
                                std::to_string(k) + " has type " + c.ty +
                                ", expected " + sty);
        }
        return true;
    }

    bool Frontend::build_aggregate_emitted(uint32_t type_id,
                                           const std::vector<Emitted>& comps,
                                           Emitted* out,
                                           std::string* error) const {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "aggregate has an unknown type");
        if (!validate_emitted_comps(type_id, comps, error)) return false;
        if (t->kind == Type::Bool || t->kind == Type::Int ||
            t->kind == Type::Float) {
            if (comps.size() != 1)
                return fail(error, "scalar value has multiple components");
            *out = comps[0];
            return true;
        }
        Emitted e;
        e.comps = comps;
        e.uniform = true;
        for (const Emitted& c : comps) e.uniform = e.uniform && c.uniform;
        if (t->kind == Type::Vector) {
            const Type* et = type_of(t->elem);
            e.ty = et ? promoted_ty(*et) : "";
        } else if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            const Type* st = col ? type_of(col->elem) : nullptr;
            e.matrix = true;
            e.rows = col && col->kind == Type::Vector ? col->count : 0;
            e.ty = st ? promoted_ty(*st) : "";
        } else if (t->kind == Type::Array) {
            e.array_value = true;
            e.array_count = t->count;
            e.aggregate_type = type_id;
            e.ty = comps.empty() ? "" : comps[0].ty;
        } else if (t->kind == Type::Struct) {
            e.struct_value = true;
            e.aggregate_type = type_id;
            e.ty = comps.empty() ? "" : comps[0].ty;
        } else {
            return fail(error, "aggregate type is not assignable");
        }
        *out = e;
        return true;
    }

    void Frontend::flatten_emitted_comps(const Emitted& v,
                                         std::vector<Emitted>* out) const {
        if (!out) return;
        if (v.is_vector() || v.is_matrix() || v.is_array() ||
            v.is_struct()) {
            for (const Emitted& c : v.comps) out->push_back(c);
            return;
        }
        out->push_back(v);
    }

    bool Frontend::flatten_emitted_for_type(const Emitted& v,
                                            uint32_t type_id,
                                            std::vector<Emitted>* out,
                                            std::string* error) const {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "value type is unknown");
        out->clear();
        if (t->kind == Type::Vector) {
            if (!v.is_vector())
                return fail(error, "value is not a vector of the expected type");
            flatten_emitted_comps(v, out);
        } else if (t->kind == Type::Matrix) {
            if (!v.is_matrix())
                return fail(error, "value is not a matrix of the expected type");
            flatten_emitted_comps(v, out);
        } else if (t->kind == Type::Array) {
            if (!v.is_array())
                return fail(error, "value is not an array of the expected type");
            flatten_emitted_comps(v, out);
        } else if (t->kind == Type::Struct) {
            if (!v.is_struct())
                return fail(error,
                            "value is not a struct of the expected type");
            flatten_emitted_comps(v, out);
        } else if (v.is_vector() || v.is_matrix() || v.is_array() ||
                   v.is_struct() || v.tuple) {
            return fail(error, "aggregate value used where a scalar is "
                               "required");
        } else {
            out->push_back(v);
        }
        return validate_emitted_comps(type_id, *out, error);
    }

    uint32_t Frontend::location_span(uint32_t type_id) const {
        const Type* t = type_of(type_id);
        if (!t) return 0;
        switch (t->kind) {
            case Type::Array: {
                if (t->count == 0 || t->count > 64) return 0;
                const uint32_t s = location_span(t->elem);
                if (s == 0 || s > 64 / t->count) return 0;
                return t->count * s;
            }
            case Type::Matrix:
                return t->count;
            case Type::Struct: {
                uint32_t total = 0;
                for (uint32_t m : t->members) {
                    const uint32_t s = location_span(m);
                    if (s == 0 || total > 64 - s) return 0;
                    total += s;
                }
                return total;
            }
            case Type::Vector:
            case Type::Bool:
            case Type::Int:
            case Type::Float:
                return 1;
            default:
                return 0;
        }
    }

    Ptr Frontend::descend_aggregate_array(const Ptr& p,
                                          uint32_t array_type_id,
                                          uint32_t index,
                                          std::string* error) const {
        (void)error;
        Ptr q = p;
        const Type* at = type_of(array_type_id);
        if (!at) return q;
        const Type* et = type_of(at->elem);
        if (!q.scalars.empty()) {
            const uint32_t elem_scalars = et ? value_scalars(et) : 0;
            q.scalar_element += index * elem_scalars;
        } else if (q.space == Ptr::Space::StageOut &&
                   (q.builtin == BuiltInClipDistance ||
                    q.builtin == BuiltInCullDistance)) {
            q.const_offset += static_cast<int64_t>(index) * 4;
        } else if (q.space == Ptr::Space::StageIn ||
                   q.space == Ptr::Space::StageOut) {
            q.const_offset += static_cast<int64_t>(index) * 16;
            if (q.location >= 0)
                q.location += static_cast<int32_t>(index);
        } else {
            const uint32_t stride = array_stride(array_type_id);
            q.const_offset += static_cast<int64_t>(index) *
                              static_cast<int64_t>(stride);
            if (stride != 0 && (stride % 16) != 0) q.aligned16 = false;
            if (stride != 0 && (stride % 4) != 0) q.aligned4 = false;
        }
        q.cur_type = at->elem;
        if (et && et->kind == Type::Matrix) {
            if (!q.pending_matrix_layout) {
                q.matrix_stride =
                    (q.space == Ptr::Space::StageIn ||
                     q.space == Ptr::Space::StageOut)
                        ? 16u
                        : matrix_stride(at->elem);
                q.matrix_row_major = false;
            }
        } else if (!et || (et->kind != Type::Array &&
                           et->kind != Type::RuntimeArray)) {
            q.matrix_stride = 0;
            q.matrix_row_major = false;
            q.pending_matrix_layout = false;
        }
        return q;
    }

    bool Frontend::descend_aggregate_member(const Ptr& p,
                                            uint32_t struct_type_id,
                                            uint32_t member, Ptr* out,
                                            std::string* error) const {
        const Type* st = type_of(struct_type_id);
        if (!st || st->kind != Type::Struct)
            return fail(error, "aggregate member parent is not a struct");
        if (member >= st->members.size())
            return fail(error, "aggregate struct member out of range");
        const uint32_t member_type = st->members[member];
        Ptr q = p;
        if (!q.scalars.empty()) {
            uint32_t flat = 0;
            for (uint32_t m = 0; m < member; ++m) {
                const Type* mt = type_of(st->members[m]);
                flat += mt ? value_scalars(mt) : 0;
            }
            q.scalar_element += flat;
        } else if (q.space == Ptr::Space::StageIn ||
                   q.space == Ptr::Space::StageOut) {
            if (q.space == Ptr::Space::StageOut) {
                auto bdit = decorations_.find(struct_type_id);
                if (bdit != decorations_.end()) {
                    auto mbit = bdit->second.member_builtins.find(member);
                    if (mbit != bdit->second.member_builtins.end()) {
                        const uint32_t b = mbit->second;
                        if (b == BuiltInPosition) {
                            q.builtin = b;
                            q.cur_type = member_type;
                            q.matrix_stride = 0;
                            q.matrix_row_major = false;
                            q.pending_matrix_layout = false;
                            *out = q;
                            return true;
                        }
                        if (b == BuiltInPointSize) {
                            q.builtin = b;
                            q.const_offset += 16;
                            q.cur_type = member_type;
                            q.matrix_stride = 0;
                            q.matrix_row_major = false;
                            q.pending_matrix_layout = false;
                            *out = q;
                            return true;
                        }
                        if (b == BuiltInClipDistance ||
                            b == BuiltInCullDistance) {
                            q.builtin = b;
                            q.const_offset += static_cast<int64_t>(
                                b == BuiltInClipDistance
                                    ? clip_distance_offset_
                                    : cull_distance_offset_);
                            q.cur_type = member_type;
                            q.matrix_stride = 0;
                            q.matrix_row_major = false;
                            q.pending_matrix_layout = false;
                            *out = q;
                            return true;
                        }
                    }
                }
            }
            auto sdit = decorations_.find(struct_type_id);
            if (sdit != decorations_.end() &&
                !sdit->second.member_locations.empty()) {
                auto mlit = sdit->second.member_locations.find(member);
                if (mlit == sdit->second.member_locations.end())
                    return fail(error,
                                "interface block member " +
                                    std::to_string(member) +
                                    " has no Location decoration");
                const int64_t base_loc = q.location >= 0 ? q.location : 0;
                q.const_offset +=
                    16 * (static_cast<int64_t>(mlit->second) - base_loc);
                q.location = static_cast<int32_t>(mlit->second);
            } else {
                uint32_t span_before = 0;
                for (uint32_t m = 0; m < member; ++m)
                    span_before += location_span(st->members[m]);
                q.const_offset += static_cast<int64_t>(span_before) * 16;
                if (q.location >= 0)
                    q.location += static_cast<int32_t>(span_before);
            }
        } else {
            uint32_t off = 0;
            auto dit = decorations_.find(struct_type_id);
            if (dit != decorations_.end() &&
                dit->second.member_offsets.count(member)) {
                off = dit->second.member_offsets.at(member);
            } else {
                for (uint32_t m = 0; m < member; ++m) {
                    const uint32_t sz = size_bytes(st->members[m]);
                    const uint32_t align = sz >= 16 || sz == 0 ? 16 : sz;
                    off += sz;
                    off = (off + align - 1) & ~(align - 1);
                }
            }
            q.const_offset += static_cast<int64_t>(off);
        }
        q.cur_type = member_type;
        q.matrix_stride = 0;
        q.matrix_row_major = false;
        q.pending_matrix_layout = false;
        const uint32_t mid = matrix_leaf_type(member_type);
        if (mid != 0) {
            if (q.space == Ptr::Space::StageIn ||
                q.space == Ptr::Space::StageOut) {
                q.matrix_stride = 16;
                q.matrix_row_major = false;
                q.pending_matrix_layout = true;
            } else {
                auto dit = decorations_.find(struct_type_id);
                const bool configured =
                    dit != decorations_.end() &&
                    (dit->second.member_matrix_strides.count(member) ||
                     dit->second.member_row_major.count(member));
                if (configured) {
                    if (dit->second.member_matrix_strides.count(member))
                        q.matrix_stride =
                            dit->second.member_matrix_strides.at(member);
                    else
                        q.matrix_stride = matrix_stride(mid);
                    q.matrix_row_major =
                        dit->second.member_row_major.count(member) != 0;
                    q.pending_matrix_layout = true;
                } else {
                    q.matrix_stride = matrix_stride(mid);
                }
            }
        }
        *out = q;
        return true;
    }

    bool Frontend::load_ptr_value(const Ptr& p, uint32_t type_id,
                                  Emitted* out, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "load value has an unknown type");
        if (p.dynamic_scalar || !p.dyn_index.empty())
            return fail(error,
                        "dynamic aggregate pointer load is not supported");
        if ((t->kind == Type::Array || t->kind == Type::Struct) &&
            !p.scalars.empty()) {
            std::vector<uint32_t> flat;
            append_flat_scalar_types(type_id, &flat);
            if (flat.empty())
                return fail(error, "aggregate type has no scalar leaves");
            std::vector<Emitted> comps;
            comps.reserve(flat.size());
            for (size_t k = 0; k < flat.size(); ++k) {
                Emitted ce;
                if (!load_slot(p, p.scalar_element +
                                      static_cast<uint32_t>(k),
                               flat[k], &ce, error))
                    return false;
                comps.push_back(ce);
            }
            return build_aggregate_emitted(type_id, comps, out, error);
        }
        if (t->kind == Type::Array) {
            std::vector<Emitted> comps;
            for (uint32_t i = 0; i < t->count; ++i) {
                const Ptr q =
                    descend_aggregate_array(p, type_id, i, error);
                Emitted e;
                if (!load_ptr_value(q, t->elem, &e, error)) return false;
                flatten_emitted_comps(e, &comps);
            }
            return build_aggregate_emitted(type_id, comps, out, error);
        }
        if (t->kind == Type::Struct) {
            std::vector<Emitted> comps;
            for (size_t m = 0; m < t->members.size(); ++m) {
                Ptr q;
                if (!descend_aggregate_member(
                        p, type_id, static_cast<uint32_t>(m), &q, error))
                    return false;
                Emitted e;
                if (!load_ptr_value(q, t->members[m], &e, error))
                    return false;
                flatten_emitted_comps(e, &comps);
            }
            return build_aggregate_emitted(type_id, comps, out, error);
        }
        if (t->kind == Type::Matrix) {
            Ptr q = p;
            if (q.matrix_stride == 0 && q.space != Ptr::Space::StageIn &&
                q.space != Ptr::Space::StageOut)
                q.matrix_stride = matrix_stride(type_id);
            return load_matrix(q, type_id, out, error);
        }
        if (t->kind == Type::Vector) {
            std::vector<Emitted> comps;
            if (!p.scalars.empty()) {
                for (uint32_t c = 0; c < t->count; ++c) {
                    Emitted ce;
                    if (!load_slot(p, p.scalar_element + c, t->elem, &ce,
                                   error))
                        return false;
                    comps.push_back(ce);
                }
            } else {
                const uint32_t comp_stride =
                    (p.matrix_row_major && p.matrix_stride != 0)
                        ? p.matrix_stride
                        : size_bytes(t->elem);
                for (uint32_t c = 0; c < t->count; ++c) {
                    Ptr q = p;
                    q.const_offset +=
                        static_cast<int64_t>(c) * comp_stride;
                    Emitted ce;
                    if (!load_scalar(q, t->elem, &ce, error)) return false;
                    comps.push_back(ce);
                }
            }
            return build_aggregate_emitted(type_id, comps, out, error);
        }
        if (t->kind == Type::Bool || t->kind == Type::Int ||
            t->kind == Type::Float) {
            if (p.space == Ptr::Space::Push && p.scalars.empty())
                return load_push_scalar(type_id, p.const_offset, out, error);
            if (p.space == Ptr::Space::InlineUniform && p.scalars.empty())
                return load_inline_scalar(type_id, p, p.const_offset, out,
                                          error);
            if (!p.scalars.empty())
                return load_slot(p, p.scalar_element, type_id, out, error);
            return load_scalar(p, type_id, out, error);
        }
        return fail(error,
                    "aggregate load of this type is not supported");
    }

    bool Frontend::store_ptr_value(const Ptr& p, uint32_t type_id,
                                   const Emitted& v, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "store value has an unknown type");
        std::vector<Emitted> flat;
        if (!flatten_emitted_for_type(v, type_id, &flat, error))
            return false;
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
        if (p.space == Ptr::Space::Function && p.helper_aggregate &&
            p.scalars.empty())
            return fail(error,
                        "writes to vector/matrix helper parameters are not "
                        "supported (the caller's aggregate is passed as a "
                        "read-in copy; use out scalars or a buffer pointer)");
        if (!p.scalars.empty()) {
            if (p.dynamic_scalar || !p.dyn_index.empty())
                return fail(error,
                            "dynamic scalarized aggregate store is not "
                            "supported by this path");
            std::vector<uint32_t> stypes;
            append_flat_scalar_types(type_id, &stypes);
            if (stypes.size() != flat.size())
                return fail(error, "aggregate store slot count mismatch");
            for (size_t k = 0; k < flat.size(); ++k)
                if (!store_slot(p, p.scalar_element +
                                       static_cast<uint32_t>(k),
                                stypes[k], flat[k], error))
                    return false;
            return true;
        }
        if (t->kind == Type::Bool || t->kind == Type::Int ||
            t->kind == Type::Float)
            return store_scalar(p, type_id, flat[0], error);
        if (t->kind == Type::Vector) {
            const uint32_t comp_stride =
                (p.matrix_row_major && p.matrix_stride != 0)
                    ? p.matrix_stride
                    : size_bytes(t->elem);
            if (comp_stride == 0)
                return fail(error,
                            "vector element type has unknown size");
            for (uint32_t c = 0; c < t->count; ++c) {
                Ptr q = p;
                q.const_offset += static_cast<int64_t>(c) * comp_stride;
                q.cur_type = t->elem;
                if (!store_scalar(q, t->elem, flat[c], error)) return false;
            }
            return true;
        }
        if (t->kind == Type::Matrix) {
            const Type* col = type_of(t->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "matrix has a bad column type");
            const uint32_t rows = col->count;
            const uint32_t cols = t->count;
            const uint32_t scalar_id = col->elem;
            const uint32_t elem_size = size_bytes(scalar_id);
            const uint32_t stride =
                p.matrix_stride
                    ? p.matrix_stride
                    : ((p.space == Ptr::Space::StageIn ||
                        p.space == Ptr::Space::StageOut)
                           ? 16u
                           : matrix_stride(type_id));
            if (stride == 0 || elem_size == 0)
                return fail(error, "matrix layout stride is unknown");
            for (uint32_t c = 0; c < cols; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const int64_t off =
                        p.matrix_row_major
                            ? static_cast<int64_t>(r) * stride +
                                  static_cast<int64_t>(c) * elem_size
                            : static_cast<int64_t>(c) * stride +
                                  static_cast<int64_t>(r) * elem_size;
                    Ptr q = p;
                    q.const_offset += off;
                    q.cur_type = scalar_id;
                    if (!store_scalar(q, scalar_id, flat[c * rows + r],
                                      error))
                        return false;
                }
            }
            return true;
        }
        if (t->kind == Type::Array) {
            const Type* et = type_of(t->elem);
            const uint32_t part = et ? value_scalars(et) : 0;
            if (part == 0 && is_empty_aggregate_type(t->elem)) {
                if (!flat.empty())
                    return fail(error,
                                "empty array store has scalar components");
                return true;
            }
            if (part == 0 || flat.size() != static_cast<size_t>(t->count) *
                                               part)
                return fail(error,
                            "array store scalar count does not match type");
            for (uint32_t i = 0; i < t->count; ++i) {
                const Ptr q =
                    descend_aggregate_array(p, type_id, i, error);
                std::vector<Emitted> slice(
                    flat.begin() + static_cast<size_t>(i) * part,
                    flat.begin() + static_cast<size_t>(i + 1) * part);
                Emitted sub;
                if (!build_aggregate_emitted(t->elem, slice, &sub, error))
                    return false;
                if (!store_ptr_value(q, t->elem, sub, error)) return false;
            }
            return true;
        }
        if (t->kind == Type::Struct) {
            uint32_t offset = 0;
            for (size_t m = 0; m < t->members.size(); ++m) {
                const Type* mt = type_of(t->members[m]);
                const uint32_t count = mt ? value_scalars(mt) : 0;
                if (count == 0) {
                    if (is_empty_aggregate_type(t->members[m])) continue;
                    return fail(error,
                                "struct store scalar count does not match "
                                "type");
                }
                if (offset + count > flat.size())
                    return fail(error,
                                "struct store scalar count does not match "
                                "type");
                Ptr q;
                if (!descend_aggregate_member(
                        p, type_id, static_cast<uint32_t>(m), &q, error))
                    return false;
                std::vector<Emitted> slice(flat.begin() + offset,
                                           flat.begin() + offset + count);
                Emitted sub;
                if (!build_aggregate_emitted(t->members[m], slice, &sub,
                                             error))
                    return false;
                if (!store_ptr_value(q, t->members[m], sub, error))
                    return false;
                offset += count;
            }
            if (offset != flat.size())
                return fail(error,
                            "struct store scalar count does not match type");
            return true;
        }
        return fail(error,
                    "aggregate store of this type is not supported");
    }

    bool Frontend::load_typed_value(const Ptr& p, uint32_t type_id,
                                    Emitted* out, std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "load has an unknown type");
        if (t->kind == Type::Struct) {
            Emitted e;
            e.struct_value = true;
            e.uniform = p.space == Ptr::Space::Push ||
                        p.space == Ptr::Space::InlineUniform;
            for (uint32_t m = 0; m < t->members.size(); ++m) {
                const uint32_t mtid = t->members[m];
                Ptr q = p;
                q.cur_type = mtid;
                q.const_offset += static_cast<int64_t>(
                    struct_member_offset(type_id, m));
                Emitted ce;
                if (!load_typed_value(q, mtid, &ce, error)) return false;
                if (ce.struct_value || ce.array_value || ce.is_vector() ||
                    ce.is_matrix()) {
                    for (const Emitted& c2 : ce.comps) {
                        e.comps.push_back(c2);
                        e.uniform = e.uniform && c2.uniform;
                    }
                } else {
                    e.comps.push_back(ce);
                    e.uniform = e.uniform && ce.uniform;
                }
            }
            if (e.comps.empty()) {
                if (!is_empty_aggregate_type(type_id))
                    return fail(error,
                                "empty struct loads are not supported");
                e.aggregate_type = type_id;
                e.ty = "";
                *out = e;
                return true;
            }
            e.ty = e.comps[0].ty;
            *out = e;
            return true;
        }
        if (t->kind == Type::Matrix)
            return load_matrix(p, type_id, out, error);
        if (t->kind == Type::Vector) {
            Emitted v;
            v.ty = llvm_scalar(*type_of(t->elem));
            if (!p.scalars.empty()) {
                for (uint32_t c = 0; c < t->count; ++c) {
                    Emitted ce;
                    if (!load_slot(p, p.scalar_element + c, t->elem, &ce,
                                   error))
                        return false;
                    v.comps.push_back(ce);
                }
                *out = v;
                return true;
            }
            const uint32_t comp_stride =
                (p.matrix_row_major && p.matrix_stride != 0)
                    ? p.matrix_stride
                    : size_bytes(t->elem);
            if (comp_stride == 0)
                return fail(error, "struct vector member has unknown stride");
            for (uint32_t c = 0; c < t->count; ++c) {
                Ptr q = p;
                q.cur_type = t->elem;
                q.const_offset += static_cast<int64_t>(c) * comp_stride;
                Emitted ce;
                if (!load_typed_value(q, t->elem, &ce, error)) return false;
                v.comps.push_back(ce);
                v.uniform = v.uniform && ce.uniform;
            }
            *out = v;
            return true;
        }
        if (t->kind == Type::Array) {
            if (t->count == 0)
                return fail(error, "zero-length array load is unsupported");
            const uint32_t stride = array_stride(type_id);
            if (stride == 0)
                return fail(error, "array element has unknown stride");
            Emitted a;
            a.array_value = true;
            a.array_count = t->count;
            const Type* st = scalar_of(t);
            a.ty = st ? promoted_ty(*st) : "";
            if (a.ty.empty())
                return fail(error, "array element type is unsupported");
            for (uint32_t i = 0; i < t->count; ++i) {
                Ptr q = p;
                q.cur_type = t->elem;
                q.const_offset += static_cast<int64_t>(i) * stride;
                Emitted ce;
                if (!load_typed_value(q, t->elem, &ce, error)) return false;
                if (ce.struct_value || ce.array_value || ce.is_vector() ||
                    ce.is_matrix()) {
                    for (const Emitted& c2 : ce.comps)
                        a.comps.push_back(c2);
                } else {
                    a.comps.push_back(ce);
                }
            }
            *out = a;
            return true;
        }
        if (t->kind == Type::Pointer)
            return fail(error,
                        "loading a pointer value from aggregate memory is not "
                        "supported");
        if (!p.scalars.empty()) {
            Ptr q = p;
            q.cur_type = type_id;
            return load_slot(q, p.scalar_element, type_id, out, error);
        }
        Ptr q = p;
        q.cur_type = type_id;
        return load_scalar(q, type_id, out, error);
    }

    bool Frontend::store_typed_value(const Ptr& p, uint32_t type_id,
                                     const Emitted& v, size_t* comp_index,
                                     std::string* error) {
        const Type* root = type_of(type_id);
        if (!root) return fail(error, "store has an unknown type");
        if (!v.struct_value)
            return fail(error, "structured store value type mismatch");
        if (!comp_index)
            return fail(error, "structured store has no component index");
        std::function<bool(const Ptr&, uint32_t, size_t*)> store_flat =
            [&](const Ptr& q, uint32_t tid, size_t* idx) -> bool {
            const Type* t = type_of(tid);
            if (!t) return fail(error, "store member has an unknown type");
            if (t->kind == Type::Struct) {
                for (uint32_t m = 0; m < t->members.size(); ++m) {
                    Ptr qm = q;
                    qm.cur_type = t->members[m];
                    qm.const_offset += static_cast<int64_t>(
                        struct_member_offset(tid, m));
                    if (!store_flat(qm, t->members[m], idx)) return false;
                }
                return true;
            }
            if (t->kind == Type::Vector) {
                if (!q.scalars.empty()) {
                    for (uint32_t c = 0; c < t->count; ++c) {
                        if (*idx >= v.comps.size())
                            return fail(error,
                                        "structured store value is missing "
                                        "components");
                        Ptr qc = q;
                        qc.cur_type = t->elem;
                        if (!store_slot(qc, q.scalar_element + c, t->elem,
                                        v.comps[*idx], error))
                            return false;
                        ++*idx;
                    }
                    return true;
                }
                const uint32_t comp_stride =
                    (q.matrix_row_major && q.matrix_stride != 0)
                        ? q.matrix_stride
                        : size_bytes(t->elem);
                if (comp_stride == 0)
                    return fail(error,
                                "structured vector member has unknown stride");
                for (uint32_t c = 0; c < t->count; ++c) {
                    if (*idx >= v.comps.size())
                        return fail(error,
                                    "structured store value is missing "
                                    "components");
                    Ptr qc = q;
                    qc.cur_type = t->elem;
                    qc.const_offset += static_cast<int64_t>(c) * comp_stride;
                    if (!store_scalar(qc, t->elem, v.comps[*idx], error))
                        return false;
                    ++*idx;
                }
                return true;
            }
            if (t->kind == Type::Matrix) {
                const Type* col = type_of(t->elem);
                if (!col || col->kind != Type::Vector)
                    return fail(error, "matrix member has a bad column type");
                const uint32_t rows = col->count;
                const uint32_t cols = t->count;
                const uint32_t stride =
                    q.matrix_stride ? q.matrix_stride : matrix_stride(tid);
                const uint32_t elem_size = size_bytes(col->elem);
                if (stride == 0 || elem_size == 0)
                    return fail(error,
                                "matrix member has unknown layout");
                const bool row_major = q.matrix_row_major;
                for (uint32_t c = 0; c < cols; ++c) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        if (*idx >= v.comps.size())
                            return fail(error,
                                        "structured store value is missing "
                                        "matrix components");
                        const int64_t off =
                            row_major
                                ? static_cast<int64_t>(r) * stride +
                                      static_cast<int64_t>(c) * elem_size
                                : static_cast<int64_t>(c) * stride +
                                      static_cast<int64_t>(r) * elem_size;
                        Ptr qc = q;
                        qc.cur_type = col->elem;
                        qc.const_offset += off;
                        if (!store_scalar(qc, col->elem, v.comps[*idx],
                                          error))
                            return false;
                        ++*idx;
                    }
                }
                return true;
            }
            if (t->kind == Type::Array) {
                if (t->count == 0)
                    return fail(error,
                                "zero-length array store is unsupported");
                const uint32_t stride = array_stride(tid);
                if (stride == 0)
                    return fail(error,
                                "array member has unknown element stride");
                for (uint32_t i = 0; i < t->count; ++i) {
                    Ptr qe = q;
                    qe.cur_type = t->elem;
                    qe.const_offset += static_cast<int64_t>(i) * stride;
                    if (!store_flat(qe, t->elem, idx)) return false;
                }
                return true;
            }
            if (t->kind == Type::Pointer)
                return fail(error,
                            "storing a pointer value into aggregate memory is "
                            "not supported");
            if (*idx >= v.comps.size())
                return fail(error,
                            "structured store value is missing components");
            Ptr qs = q;
            qs.cur_type = tid;
            if (!q.scalars.empty()) {
                if (!store_slot(qs, q.scalar_element, tid, v.comps[*idx],
                                error))
                    return false;
            } else if (!store_scalar(qs, tid, v.comps[*idx], error)) {
                return false;
            }
            ++*idx;
            return true;
        };
        return store_flat(p, type_id, comp_index);
    }

    bool Frontend::copy_memory(const Insn& ins, std::string* error) {
        if (ins.args.size() < 2)
            return fail(error, "malformed OpCopyMemory");
        // Parse the optional target and source MemoryAccess operands.  The
        // bounded core subset supports the memory-class cache/alignment hints
        // (Volatile, Aligned with its literal, Nontemporal); stronger Vulkan
        // memory-model flags are rejected loudly.
        {
            constexpr uint32_t kAccessVolatile = 0x1u;
            constexpr uint32_t kAccessAligned = 0x2u;
            constexpr uint32_t kAccessNontemporal = 0x4u;
            const uint32_t supported =
                kAccessVolatile | kAccessAligned | kAccessNontemporal;
            size_t pos = 2;
            for (int operand = 0; pos < ins.args.size(); ++operand) {
                if (operand >= 2)
                    return fail(error,
                                "OpCopyMemory has more than two memory "
                                "access operands");
                const uint32_t mask = ins.args[pos++];
                if (mask & ~supported)
                    return fail(error,
                                "OpCopyMemory memory access uses unsupported "
                                "flags (only Volatile, Aligned and "
                                "Nontemporal are supported)");
                if (mask & kAccessAligned) {
                    if (pos >= ins.args.size())
                        return fail(error,
                                    "OpCopyMemory Aligned operand is missing "
                                    "its alignment literal");
                    const uint32_t alignment = ins.args[pos++];
                    if (alignment == 0 || (alignment & (alignment - 1u)))
                        return fail(error,
                                    "OpCopyMemory alignment literal must be "
                                    "a non-zero power of two");
                }
            }
        }
        const uint32_t target_id = ins.args[0];
        const uint32_t source_id = ins.args[1];
        auto tit = ptrs_.find(target_id);
        if (tit == ptrs_.end())
            return fail(error, "OpCopyMemory target is not a pointer");
        auto sit = ptrs_.find(source_id);
        if (sit == ptrs_.end())
            return fail(error, "OpCopyMemory source is not a pointer");
        const Ptr& target = tit->second;
        const Ptr& source = sit->second;
        if (target.pointer_var || target.pointer_leaf ||
            target.pointer_aggregate || source.pointer_var ||
            source.pointer_leaf || source.pointer_aggregate)
            return fail(error,
                        "OpCopyMemory of pointer-valued storage is not "
                        "supported");
        const Type* tt = type_of(target.cur_type);
        const Type* st = type_of(source.cur_type);
        if (!tt || !st || !types_logically_match(tt, st))
            return fail(error,
                        "OpCopyMemory source and target pointee types do not "
                        "match");
        if (tt->kind == Type::Pointer)
            return fail(error,
                        "OpCopyMemory of pointer values is not supported");
        std::function<bool(Ptr, uint32_t, Ptr, uint32_t)> copy_typed =
            [&](Ptr tgt, uint32_t ttid, Ptr src, uint32_t stid) -> bool {
            const Type* tt = type_of(ttid);
            const Type* st = type_of(stid);
            if (!tt || !st || !types_logically_match(tt, st))
                return fail(error,
                            "OpCopyMemory source and target pointee types do "
                            "not match");
            if (tt->kind == Type::Struct) {
                if (tt->members.size() != st->members.size())
                    return fail(error,
                                "OpCopyMemory struct member count mismatch");
                for (size_t m = 0; m < tt->members.size(); ++m) {
                    Ptr tq, sq;
                    if (!descend_aggregate_member(
                            tgt, ttid, static_cast<uint32_t>(m), &tq, error) ||
                        !descend_aggregate_member(
                            src, stid, static_cast<uint32_t>(m), &sq, error))
                        return false;
                    if (!copy_typed(tq, tt->members[m], sq, st->members[m]))
                        return false;
                }
                return true;
            }
            if (tt->kind == Type::Array) {
                if (tt->count != st->count)
                    return fail(error,
                                "OpCopyMemory array length mismatch");
                for (uint32_t i = 0; i < tt->count; ++i) {
                    const Ptr tq =
                        descend_aggregate_array(tgt, ttid, i, error);
                    const Ptr sq =
                        descend_aggregate_array(src, stid, i, error);
                    if (!copy_typed(tq, tt->elem, sq, st->elem))
                        return false;
                }
                return true;
            }
            if (tt->kind == Type::Matrix) {
                const uint32_t trows = matrix_rows(ttid);
                const uint32_t scols = matrix_cols(stid);
                if (scols == 0 || matrix_cols(ttid) != scols)
                    return fail(error,
                                "OpCopyMemory matrix shape mismatch");
                for (uint32_t c = 0; c < scols; ++c) {
                    Ptr tq = tgt, sq = src;
                    const uint32_t tstride =
                        tgt.matrix_stride ? tgt.matrix_stride
                                          : matrix_stride(ttid);
                    const uint32_t sstride =
                        src.matrix_stride ? src.matrix_stride
                                          : matrix_stride(stid);
                    if (tstride == 0 || sstride == 0)
                        return fail(error,
                                    "OpCopyMemory matrix stride is unknown");
                    tq.cur_type = tt->elem;
                    sq.cur_type = st->elem;
                    if (tq.matrix_row_major) {
                        const Type* cole = type_of(
                            type_of(tt->elem) ? type_of(tt->elem)->elem : 0);
                        (void)cole;
                        return fail(error,
                                    "OpCopyMemory of row-major matrices is "
                                    "not supported");
                    }
                    tq.const_offset += static_cast<int64_t>(c) * tstride;
                    sq.const_offset += static_cast<int64_t>(c) * sstride;
                    if (!copy_typed(tq, tt->elem, sq, st->elem)) return false;
                }
                (void)trows;
                return true;
            }
            Emitted v;
            if (!load_ptr_value(src, stid, &v, error)) return false;
            return store_ptr_value(tgt, ttid, v, error);
        };
        return copy_typed(target, target.cur_type, source, source.cur_type);
    }

    bool Frontend::load(const Insn& ins, std::string* error) {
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
            if (rt->width != StoragePhysicalStorageBuffer)
                return fail(error,
                            "loading a logical pointer value from non-variable "
                            "memory is not supported");
            if (p.space == Ptr::Space::Push ||
                p.space == Ptr::Space::InlineUniform) {
                auto read_addr_at = [&](int64_t off, Emitted* out_addr) -> bool {
                    if (off < 0)
                        return fail(error,
                                    "pointer address offset is negative");
                    if (p.space == Ptr::Space::Push) {
                        note_push_access(off, 8);
                        const std::string lo = tmp_expr(
                            "call i32 @aurora.push_i32(i32 " +
                            std::to_string(off) + ")");
                        const std::string hi = tmp_expr(
                            "call i32 @aurora.push_i32(i32 " +
                            std::to_string(off + 4) + ")");
                        const std::string lo64 =
                            tmp_expr("zext i32 " + lo + " to i64");
                        const std::string hi64 =
                            tmp_expr("zext i32 " + hi + " to i64");
                        const std::string sh =
                            tmp_expr("shl i64 " + hi64 + ", 32");
                        out_addr->ty = "i64";
                        out_addr->uniform = true;
                        out_addr->text =
                            tmp_expr("or i64 " + lo64 + ", " + sh);
                        return true;
                    }
                    if (!p.dyn.empty())
                        return fail(error,
                                    "dynamic indexing into an inline uniform "
                                    "block is not supported");
                    if ((off & 7) != 0)
                        return fail(error,
                                    "inline uniform block 64-bit pointer is "
                                    "not 8-byte aligned");
                    if (static_cast<uint64_t>(off) + 8 >
                        p.inline_capacity)
                        return fail(error,
                                    "inline uniform block pointer access "
                                    "exceeds the layout descriptorCount");
                    const uint64_t abs =
                        static_cast<uint64_t>(p.inline_base) +
                        static_cast<uint64_t>(off);
                    const std::string lo = tmp_expr(
                        "call i32 @aurora.inline_i32(i32 " +
                        std::to_string(abs) + ")");
                    const std::string hi = tmp_expr(
                        "call i32 @aurora.inline_i32(i32 " +
                        std::to_string(abs + 4) + ")");
                    const std::string lo64 =
                        tmp_expr("zext i32 " + lo + " to i64");
                    const std::string hi64 =
                        tmp_expr("zext i32 " + hi + " to i64");
                    const std::string sh =
                        tmp_expr("shl i64 " + hi64 + ", 32");
                    out_addr->ty = "i64";
                    out_addr->uniform = true;
                    out_addr->text =
                        tmp_expr("or i64 " + lo64 + ", " + sh);
                    return true;
                };
                Emitted addr;
                if (p.space == Ptr::Space::Push && !p.push_dyn.empty()) {
                    size_t combos = 1;
                    for (const Ptr::PushDynTerm& term : p.push_dyn) {
                        if (term.count == 0 || term.count > 4096 ||
                            combos > 4096 / term.count)
                            return fail(error,
                                        "dynamic push-constant index "
                                        "expansion exceeds 4096 candidates");
                        combos *= term.count;
                    }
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
                                       : tmp_expr("and i1 " + cond + ", " +
                                                  eq);
                        }
                        Emitted cand;
                        if (!read_addr_at(p.const_offset + extra, &cand))
                            return false;
                        if (baseline) {
                            addr = cand;
                            have_acc = true;
                        } else {
                            Emitted sel;
                            if (!select_emitted_value(cond, cand, addr, &sel,
                                                      error))
                                return false;
                            addr = sel;
                        }
                    }
                    if (!have_acc)
                        return fail(error,
                                    "dynamic push-constant pointer load "
                                    "produced no values");
                } else {
                    if (!read_addr_at(p.const_offset, &addr)) return false;
                }
                Ptr np;
                np.space = Ptr::Space::Physical;
                np.storage = StoragePhysicalStorageBuffer;
                np.cur_type = rt->elem;
                np.val_addr = addr.text;
                np.pointer_value_ready = true;
                np.llvm = tmp_expr("inttoptr i64 " + addr.text + " to ptr");
                ptrs_[result_id] = np;
                uses_bda_ = true;
                values_[result_id] = addr;
                return true;
            }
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
            auto bkit = descriptor_binding_keys_.find(p.var_id);
            if (rt->kind == Type::Sampler) {
                auto smit = sampler_slots_.find(p.var_id);
                if (smit == sampler_slots_.end() ||
                    bkit == descriptor_binding_keys_.end())
                    return fail(error,
                                "OpLoad of a separate sampler variable has no "
                                "sampler binding metadata");
                Emitted e;
                e.sampler = true;
                e.binding_set = smit->second.first;
                e.binding_binding = smit->second.second;
                e.uniform = true;
                values_[result_id] = e;
                return true;
            }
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
            e.separate_image = rt->kind == Type::Image;
            if (bkit != descriptor_binding_keys_.end()) {
                e.binding_set = bkit->second.first;
                e.binding_binding = bkit->second.second;
            }
            e.sampled_int = sampled_int;
            e.sampled_signed = sampled_signed;
            e.sampled_arrayed = img && img->image_arrayed != 0;
            e.sampled_cube = img && img->image_dim == 3;
            e.sampled_volume = img && img->image_dim == 2;
            e.sampled_1d = img && img->image_dim == 0;
            e.sampled_ms = img && img->image_ms != 0;
            e.sampled_subpass = img && img->image_dim == 6;
            e.sampled_depth = img && img->image_depth != 0;
            e.sampled_rect = img && img->image_dim == 4;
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
            e.storage_3d = false;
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
            e.storage_3d = rt->image_dim == 2;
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
                v.ty = promoted_ty(*type_of(rt->elem));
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
                out->ty = "float";
                out->uniform = false;
                if (c < 2) {
                    const std::string iv =
                        tmp_expr("load i32, ptr " + sp + ", align 4");
                    const std::string fv =
                        tmp_expr("sitofp i32 " + iv + " to float");
                    out->text = tmp_expr("fadd float " + fv +
                                         ", 5.000000e-01");
                } else {
                    out->text =
                        tmp_expr("load float, ptr " + sp + ", align 4");
                }
                // gl_FragCoord is a per-pixel builtin, not an interpolated
                // varying; within the bounded TMU contract its screen-space
                // derivative is zero (same as helper-less single-fragment
                // quads), so implicit sampling uses LOD 0 plus explicit bias.
                out->gx = float_literal_bits(0u);
                out->gy = float_literal_bits(0u);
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
            if (p.builtin == BuiltInLayer) {
                if (rt->kind != Type::Int || rt->width != 32)
                    return fail(error,
                                "Layer must load as a 32-bit integer");
                if (p.component != 0)
                    return fail(error, "Layer is a scalar builtin");
                if (layer_input_offset_ == 0)
                    return fail(error,
                                "fragment Layer staging block is missing");
                const std::string sp = tmp_expr(
                    "call ptr @aurora.stage_in(i32 " +
                    std::to_string(layer_input_offset_) + ")");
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
            if (p.builtin == BuiltInPointCoord) {
                auto point_component = [&](uint32_t c, Emitted* out) -> bool {
                    if (c > 1)
                        return fail(error,
                                    "PointCoord component out of range");
                    if (point_coord_offset_ == 0)
                        return fail(error,
                                    "PointCoord staging block is missing");
                    const std::string sp = tmp_expr(
                        "call ptr @aurora.stage_in(i32 " +
                        std::to_string(point_coord_offset_ + 4 * c) + ")");
                    out->ty = "float";
                    out->uniform = false;
                    out->text = tmp_expr("load float, ptr " + sp +
                                         ", align 4");
                    return true;
                };
                if (rt->kind == Type::Vector) {
                    if (rt->count != 2)
                        return fail(error,
                                    "PointCoord must be a two-component "
                                    "vector");
                    Emitted v;
                    v.ty = "float";
                    v.uniform = false;
                    for (uint32_t c = 0; c < rt->count; ++c) {
                        Emitted ce;
                        if (!point_component(c, &ce)) return false;
                        v.comps.push_back(ce);
                    }
                    values_[result_id] = v;
                    return true;
                }
                Emitted e;
                if (!point_component(p.component, &e)) return false;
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
            !robust_buffer_access2_for(p.storage)) {
            const Type* et = type_of(rt->elem);
            const bool i32 = et && et->kind == Type::Int && et->width == 32;
            const bool f32 = et && et->kind == Type::Float && et->width == 32;
            // Scalar/std430 layouts can place a vec4 at any 4-byte-aligned
            // offset.  The 128-bit LDG.128 lowering requires natural 16-byte
            // alignment; fall through to the per-component scalar path when
            // the pointer is not 16-byte aligned (the generic vector path
            // below loads each component at its exact byte offset).
            if (rt->count == 4 && (i32 || f32) &&
                !robust_buffer_access2_for(p.storage) &&
                p.const_offset % 16 == 0 && p.aligned16) {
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
                v.ty = promoted_ty(*et);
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
        if (rt->kind == Type::Array || rt->kind == Type::Struct) {
            Emitted e;
            if (!load_ptr_value(p, result_type, &e, error)) return false;
            values_[result_id] = e;
            return true;
        }
        if (rt->kind == Type::Vector) {
            Emitted v;
            v.ty = promoted_ty(*type_of(rt->elem));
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
        if (rt->kind == Type::Array || rt->kind == Type::Struct) {
            std::vector<uint32_t> leaf_ids;
            if (!leaf_scalar_types(result_type, &leaf_ids, error))
                return false;
            std::vector<Emitted> flat;
            if (!p.scalars.empty()) {
                if (p.dynamic_scalar ||
                    p.scalar_element + leaf_ids.size() > p.scalars.size())
                    return fail(error,
                                "aggregate slot load range is out of bounds");
                for (size_t k = 0; k < leaf_ids.size(); ++k) {
                    Emitted ce;
                    if (!load_slot(p, p.scalar_element + k, leaf_ids[k], &ce,
                                   error))
                        return false;
                    flat.push_back(ce);
                }
            } else {
                if (!load_aggregate_flat(p, result_type, p.matrix_stride,
                                         p.matrix_row_major, &flat, error))
                    return false;
            }
            Emitted e;
            const bool uniform = p.space == Ptr::Space::Push ||
                                 p.space == Ptr::Space::InlineUniform;
            if (!build_aggregate_view(result_type, flat, 0, uniform, &e,
                                      error))
                return false;
            values_[result_id] = e;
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

    bool Frontend::load_push_scalar(uint32_t type_id, int64_t offset, Emitted* out,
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

    bool Frontend::select_emitted_value(const std::string& cond, const Emitted& a,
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
    bool Frontend::load_push_value(const Ptr& p, uint32_t type_id, int64_t offset,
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
            v.ty = promoted_ty(*et);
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
    bool Frontend::load_inline_scalar(uint32_t type_id, const Ptr& p, int64_t off,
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

    bool Frontend::robust_buffer_access_for(uint32_t storage) const {
        if (opts_.pipeline_robustness_override)
            return storage == StorageUniform
                       ? opts_.robust_uniform_buffer_access
                       : opts_.robust_storage_buffer_access;
        return opts_.robust_buffer_access;
    }

    bool Frontend::robust_buffer_access2_for(uint32_t storage) const {
        if (opts_.pipeline_robustness_override)
            return storage == StorageUniform
                       ? opts_.robust_uniform_buffer_access2
                       : opts_.robust_storage_buffer_access2;
        return opts_.robust_buffer_access2;
    }

    // G5.4 robust buffer access: select a valid scratch pointer when the
    // descriptor-relative byte range [offset, offset + size) is outside the
    // descriptor range (or the descriptor is null).  Loads select the
    // zero-filled load scratch; stores/atomics select the discard scratch.
    bool Frontend::robust_guard_ptr(const Ptr& q, uint32_t size, bool store,
                          std::string* out_ptr, std::string* out_ok) {
        *out_ptr = q.llvm;
        out_ok->clear();
        if (!robust_buffer_access_for(q.storage) ||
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

    bool Frontend::load_scalar(const Ptr& p, uint32_t type_id, Emitted* out,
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

    bool Frontend::store(const Insn& ins, std::string* error) {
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
        if (whole_st && (whole_st->kind == Type::Array ||
                         whole_st->kind == Type::Struct)) {
            Emitted v;
            if (!operand(value_id, &v, error)) return false;
            return store_ptr_value(p, p.cur_type, v, error);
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
        if (v.struct_value) {
            const Type* vt = type_of(p.cur_type);
            if (!vt || vt->kind != Type::Struct)
                return fail(error, "struct value stored to a non-struct");
            if (!p.scalars.empty())
                return fail(error,
                            "storing a whole struct to a Function/Private "
                            "variable is not supported");
            size_t idx = 0;
            if (!store_typed_value(p, p.cur_type, v, &idx, error))
                return false;
            if (idx != v.comps.size())
                return fail(error, "struct store value size mismatch");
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
            const bool stage_io = p.space == Ptr::Space::StageIn ||
                                  p.space == Ptr::Space::StageOut;
            const uint32_t stride =
                stage_io ? 16u
                         : (p.matrix_stride ? p.matrix_stride
                                            : matrix_stride(p.cur_type));
            if (stride == 0)
                return fail(error, "matrix column stride is unknown");
            const uint32_t elem_size = size_bytes(ct->elem);
            const bool row_major = stage_io ? false : p.matrix_row_major;
            const Type* elem_type = type_of(ct->elem);
            const bool elem_half =
                elem_type &&
                ((elem_type->kind == Type::Float &&
                  elem_type->width == 16) ||
                 (elem_type->kind == Type::Int && elem_type->width == 16));
            const bool pack_half =
                p.scalars.empty() && p.space == Ptr::Space::Storage &&
                elem_size == 2 && elem_half && p.aligned4 &&
                !robust_buffer_access_for(p.storage) &&
                !robust_buffer_access2_for(p.storage);
            if (pack_half) {
                bool values_ok = true;
                for (uint32_t c = 0; c < cols && values_ok; ++c)
                    for (uint32_t r = 0; r < rows; ++r) {
                        const Emitted& e = v.comp(c * rows + r);
                        if (e.ty != "i16" && e.ty != "i32") {
                            values_ok = false;
                            break;
                        }
                    }
                if (values_ok) {
                    struct HalfStore {
                        int64_t off;
                        const Emitted* val;
                    };
                    std::vector<HalfStore> order;
                    order.reserve(static_cast<size_t>(rows) * cols);
                    for (uint32_t c = 0; c < cols; ++c)
                        for (uint32_t r = 0; r < rows; ++r) {
                            const int64_t off =
                                row_major
                                    ? static_cast<int64_t>(r) * stride +
                                          static_cast<int64_t>(c) * elem_size
                                    : static_cast<int64_t>(c) * stride +
                                          static_cast<int64_t>(r) * elem_size;
                            order.push_back(
                                {off, &v.comp(c * rows + r)});
                        }
                    std::sort(order.begin(), order.end(),
                              [](const HalfStore& a, const HalfStore& b) {
                                  return a.off < b.off;
                              });
                    for (size_t i = 0; i < order.size();) {
                        const HalfStore& a = order[i];
                        if (i + 1 < order.size() &&
                            order[i + 1].off == a.off + 2 &&
                            ((p.const_offset + a.off) % 4) == 0) {
                            Ptr q = p;
                            q.const_offset = p.const_offset + a.off;
                            if (!store_packed_half_pair(
                                    q, *a.val, *order[i + 1].val, error))
                                return false;
                            i += 2;
                        } else {
                            Ptr q = p;
                            q.const_offset = p.const_offset + a.off;
                            if (!store_scalar(q, ct->elem, *a.val, error))
                                return false;
                            ++i;
                        }
                    }
                    return true;
                }
            }
            for (uint32_t c = 0; c < cols; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const int64_t off =
                        row_major
                            ? static_cast<int64_t>(r) * stride +
                                  static_cast<int64_t>(c) * elem_size
                            : static_cast<int64_t>(c) * stride +
                                  static_cast<int64_t>(r) * elem_size;
                    if (!p.scalars.empty()) {
                        if (!store_slot(p, p.scalar_element + c * rows + r,
                                        ct->elem, v.comp(c * rows + r),
                                        error))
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
                !p.matrix_row_major &&
                !robust_buffer_access2_for(p.storage)) {
                const Type* et = type_of(vt->elem);
                const bool i32 = et && et->kind == Type::Int &&
                                 et->width == 32;
                const bool f32 = et && et->kind == Type::Float &&
                                 et->width == 32;
                if ((i32 || f32) && !robust_buffer_access2_for(p.storage) &&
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
            uint32_t comp_stride =
                (p.matrix_row_major && p.matrix_stride != 0)
                    ? p.matrix_stride
                    : size_bytes(vt->elem);
            // Fragment shader outputs are staged in the canonical 4x32-bit
            // per-location colour record.  16-bit outputs are converted to
            // their 32-bit float/integer value and occupy 4 bytes per
            // component, matching the ROP colour source layout while keeping
            // vertex/fragment varying records packed at 2 bytes per half.
            if (p.space == Ptr::Space::StageOut &&
                exec_model_ == ExecutionModelFragment) {
                const Type* et = type_of(vt->elem);
                if (et &&
                    ((et->kind == Type::Int && et->width == 16) ||
                     (et->kind == Type::Float && et->width == 16)))
                    comp_stride = 4;
            }
            const Type* elem_t = type_of(vt->elem);
            const bool elem_half =
                elem_t &&
                ((elem_t->kind == Type::Float && elem_t->width == 16) ||
                 (elem_t->kind == Type::Int && elem_t->width == 16));
            if (p.scalars.empty() && p.space == Ptr::Space::Storage &&
                comp_stride == 2 && elem_half && p.aligned4 &&
                !robust_buffer_access_for(p.storage) &&
                !robust_buffer_access2_for(p.storage) &&
                (v.count() % 2) == 0) {
                bool values_ok = true;
                for (uint32_t c = 0; c < v.count(); ++c)
                    if (v.comp(c).ty != "i16" && v.comp(c).ty != "i32") {
                        values_ok = false;
                        break;
                    }
                if (values_ok) {
                    for (uint32_t c = 0; c < v.count(); c += 2) {
                        const int64_t off0 =
                            static_cast<int64_t>(c) * comp_stride;
                        if (((p.const_offset + off0) % 4) == 0) {
                            Ptr q = p;
                            q.const_offset = p.const_offset + off0;
                            if (!store_packed_half_pair(
                                    q, v.comp(c), v.comp(c + 1), error))
                                return false;
                        } else {
                            Ptr q0 = p;
                            q0.const_offset = p.const_offset + off0;
                            if (!store_scalar(q0, vt->elem, v.comp(c), error))
                                return false;
                            Ptr q1 = p;
                            q1.const_offset =
                                p.const_offset + off0 + comp_stride;
                            if (!store_scalar(q1, vt->elem, v.comp(c + 1),
                                              error))
                                return false;
                        }
                    }
                    return true;
                }
            }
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

    bool Frontend::store_packed_half_pair(const Ptr& p, const Emitted& lo,
                                          const Emitted& hi,
                                          std::string* error) {
        Ptr q = p;
        ensure_base(&q);
        flush_ptr(&q);
        if (q.llvm.empty())
            return fail(error, "packed half store to a pointer with no base");
        std::string store_ptr;
        std::string guard_ok;
        if (!robust_guard_ptr(q, 4, true, &store_ptr, &guard_ok))
            return false;
        auto narrow = [&](const Emitted& e) -> std::string {
            if (e.ty == "i16") return e.text;
            return tmp_expr("trunc i32 " + e.text + " to i16");
        };
        const std::string lo16 = narrow(lo);
        const std::string hi16 = narrow(hi);
        const std::string lo32 = tmp_expr("zext i16 " + lo16 + " to i32");
        const std::string hi32 = tmp_expr("zext i16 " + hi16 + " to i32");
        const std::string hi_sh = tmp_expr("shl i32 " + hi32 + ", 16");
        const std::string pair = tmp_expr("or i32 " + lo32 + ", " + hi_sh);
        emit_line("store i32 " + pair + ", ptr " + store_ptr + ", align 4");
        return true;
    }

    bool Frontend::store_scalar(const Ptr& p, uint32_t type_id, const Emitted& v,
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
        if (q.space == Ptr::Space::StageOut &&
            q.builtin == BuiltInFragStencilRefEXT) {
            // SPV_EXT_shader_stencil_export allows an arbitrary-sized integer
            // scalar; only the least-significant stencil-attachment bits are
            // later used, so stage a 32-bit word containing the low bits.
            std::string word = v.text;
            if (v.ty == "i64")
                word = tmp_expr("trunc i64 " + v.text + " to i32");
            else if (v.ty == "i16" || v.ty == "i8")
                word = tmp_expr("zext " + v.ty + " " + v.text + " to i32");
            else if (v.ty != "i32")
                return fail(error,
                            "FragStencilRefEXT store requires a scalar "
                            "integer value");
            emit_line("store i32 " + word + ", ptr " + store_ptr +
                      ", align 4");
            return true;
        }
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
        if (t && (t->kind == Type::Int || t->kind == Type::Float) &&
            t->width == 16 && q.space == Ptr::Space::StageOut &&
            exec_model_ == ExecutionModelFragment) {
            // Fragment shader outputs are converted to the attachment
            // pipeline's 32-bit source representation in the colour slot.
            if (t->kind == Type::Float) {
                const std::string f = f16_to_f32_value(v.text);
                emit_line("store float " + f + ", ptr " + store_ptr +
                          ", align 4");
            } else {
                emit_line("store i32 " + v.text + ", ptr " + store_ptr +
                          ", align 4");
            }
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

    bool Frontend::store_aggregate_flat(const Ptr& p, uint32_t type_id,
                                        const std::vector<Emitted>& flat,
                                        size_t* pos, uint32_t matrix_stride_in,
                                        bool matrix_row_major,
                                        std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "aggregate store has an unknown type");
        if (t->kind == Type::Bool || t->kind == Type::Int ||
            t->kind == Type::Float) {
            if (*pos >= flat.size())
                return fail(error, "aggregate store has too few scalar "
                                   "components");
            if (!store_scalar(p, type_id, flat[*pos], error)) return false;
            ++*pos;
            return true;
        }
        if (t->kind == Type::Vector) {
            const uint32_t stride = size_bytes(t->elem);
            if (stride == 0)
                return fail(error, "aggregate vector element has unknown "
                                   "size");
            for (uint32_t c = 0; c < t->count; ++c) {
                if (*pos >= flat.size())
                    return fail(error, "aggregate store has too few scalar "
                                       "components");
                Ptr q = p;
                q.const_offset += static_cast<int64_t>(c) * stride;
                if (!store_scalar(q, t->elem, flat[*pos], error))
                    return false;
                ++*pos;
            }
            return true;
        }
        if (t->kind == Type::Matrix) {
            const uint32_t rows = matrix_rows(type_id);
            const uint32_t stride =
                matrix_stride_in ? matrix_stride_in : matrix_stride(type_id);
            if (rows == 0 || t->count == 0 || stride == 0)
                return fail(error, "aggregate matrix layout is unknown");
            const Type* col = type_of(t->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "aggregate matrix has a bad column type");
            const uint32_t elem_size = size_bytes(col->elem);
            for (uint32_t c = 0; c < t->count; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    if (*pos >= flat.size())
                        return fail(error, "aggregate store has too few "
                                           "scalar components");
                    const int64_t off =
                        matrix_row_major
                            ? static_cast<int64_t>(r) * stride +
                                  static_cast<int64_t>(c) * elem_size
                            : static_cast<int64_t>(c) * stride +
                                  static_cast<int64_t>(r) * elem_size;
                    Ptr q = p;
                    q.const_offset += off;
                    if (!store_scalar(q, col->elem, flat[*pos], error))
                        return false;
                    ++*pos;
                }
            }
            return true;
        }
        if (t->kind == Type::Array || t->kind == Type::RuntimeArray) {
            const uint32_t stride = array_stride(type_id);
            if (stride == 0 || (t->kind == Type::Array && t->count == 0))
                return fail(error, "aggregate array layout is unknown");
            const uint32_t n =
                t->kind == Type::Array ? t->count : 0;
            if (n == 0)
                return fail(error, "runtime array cannot be stored by value");
            for (uint32_t i = 0; i < n; ++i) {
                Ptr q = p;
                q.const_offset += static_cast<int64_t>(i) * stride;
                if (!store_aggregate_flat(q, t->elem, flat, pos,
                                          matrix_stride_in,
                                          matrix_row_major, error))
                    return false;
            }
            return true;
        }
        if (t->kind == Type::Struct) {
            const auto dit = decorations_.find(type_id);
            for (uint32_t m = 0; m < t->members.size(); ++m) {
                uint32_t off = 0;
                if (dit != decorations_.end() &&
                    dit->second.member_offsets.count(m))
                    off = dit->second.member_offsets.at(m);
                else
                    for (uint32_t pv = 0; pv < m; ++pv) {
                        const uint32_t sz = size_bytes(t->members[pv]);
                        const uint32_t align = sz >= 16 || sz == 0 ? 16 : sz;
                        off += sz;
                        off = (off + align - 1) & ~(align - 1);
                    }
                Ptr q = p;
                q.const_offset += off;
                uint32_t child_stride = matrix_stride_in;
                bool child_row_major = matrix_row_major;
                const uint32_t leaf = matrix_leaf_type(t->members[m]);
                if (leaf != 0) {
                    if (dit != decorations_.end() &&
                        dit->second.member_matrix_strides.count(m))
                        child_stride =
                            dit->second.member_matrix_strides.at(m);
                    else
                        child_stride = matrix_stride(leaf);
                    child_row_major =
                        dit != decorations_.end() &&
                        dit->second.member_row_major.count(m) != 0;
                }
                if (!store_aggregate_flat(q, t->members[m], flat, pos,
                                          child_stride, child_row_major,
                                          error))
                    return false;
            }
            return true;
        }
        return fail(error, "aggregate store type is not supported");
    }

    bool Frontend::load_aggregate_flat(const Ptr& p, uint32_t type_id,
                                       uint32_t matrix_stride_in,
                                       bool matrix_row_major,
                                       std::vector<Emitted>* out,
                                       std::string* error) {
        const Type* t = type_of(type_id);
        if (!t) return fail(error, "aggregate load has an unknown type");
        if (t->kind == Type::Bool || t->kind == Type::Int ||
            t->kind == Type::Float) {
            Emitted e;
            if (!load_scalar(p, type_id, &e, error)) return false;
            out->push_back(e);
            return true;
        }
        if (t->kind == Type::Vector) {
            const uint32_t stride = size_bytes(t->elem);
            if (stride == 0)
                return fail(error, "aggregate vector element has unknown "
                                   "size");
            for (uint32_t c = 0; c < t->count; ++c) {
                Ptr q = p;
                q.const_offset += static_cast<int64_t>(c) * stride;
                Emitted e;
                if (!load_scalar(q, t->elem, &e, error)) return false;
                out->push_back(e);
            }
            return true;
        }
        if (t->kind == Type::Matrix) {
            const uint32_t rows = matrix_rows(type_id);
            const uint32_t stride =
                matrix_stride_in ? matrix_stride_in : matrix_stride(type_id);
            if (rows == 0 || t->count == 0 || stride == 0)
                return fail(error, "aggregate matrix layout is unknown");
            const Type* col = type_of(t->elem);
            if (!col || col->kind != Type::Vector)
                return fail(error, "aggregate matrix has a bad column type");
            const uint32_t elem_size = size_bytes(col->elem);
            for (uint32_t c = 0; c < t->count; ++c) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const int64_t off =
                        matrix_row_major
                            ? static_cast<int64_t>(r) * stride +
                                  static_cast<int64_t>(c) * elem_size
                            : static_cast<int64_t>(c) * stride +
                                  static_cast<int64_t>(r) * elem_size;
                    Ptr q = p;
                    q.const_offset += off;
                    Emitted e;
                    if (!load_scalar(q, col->elem, &e, error)) return false;
                    out->push_back(e);
                }
            }
            return true;
        }
        if (t->kind == Type::Array) {
            const uint32_t stride = array_stride(type_id);
            if (stride == 0 || t->count == 0)
                return fail(error, "aggregate array layout is unknown");
            for (uint32_t i = 0; i < t->count; ++i) {
                Ptr q = p;
                q.const_offset += static_cast<int64_t>(i) * stride;
                if (!load_aggregate_flat(q, t->elem, matrix_stride_in,
                                         matrix_row_major, out, error))
                    return false;
            }
            return true;
        }
        if (t->kind == Type::Struct) {
            const auto dit = decorations_.find(type_id);
            for (uint32_t m = 0; m < t->members.size(); ++m) {
                uint32_t off = 0;
                if (dit != decorations_.end() &&
                    dit->second.member_offsets.count(m))
                    off = dit->second.member_offsets.at(m);
                else
                    for (uint32_t pv = 0; pv < m; ++pv) {
                        const uint32_t sz = size_bytes(t->members[pv]);
                        const uint32_t align = sz >= 16 || sz == 0 ? 16 : sz;
                        off += sz;
                        off = (off + align - 1) & ~(align - 1);
                    }
                Ptr q = p;
                q.const_offset += off;
                uint32_t child_stride = matrix_stride_in;
                bool child_row_major = matrix_row_major;
                const uint32_t leaf = matrix_leaf_type(t->members[m]);
                if (leaf != 0) {
                    if (dit != decorations_.end() &&
                        dit->second.member_matrix_strides.count(m))
                        child_stride =
                            dit->second.member_matrix_strides.at(m);
                    else
                        child_stride = matrix_stride(leaf);
                    child_row_major =
                        dit != decorations_.end() &&
                        dit->second.member_row_major.count(m) != 0;
                }
                if (!load_aggregate_flat(q, t->members[m], child_stride,
                                         child_row_major, out, error))
                    return false;
            }
            return true;
        }
        return fail(error, "aggregate load type is not supported");
    }

    // ----- memory barriers / ordering -------------------------------------
    // SPIR-V memory-barrier scopes map onto the AISA MEMBAR scope bits and the
    // acquire/release/acquire-release/SC order bits.  The default RTL profile
    // conservatively lowers every legal MEMBAR scope to its GPU handshake;
    // the opt-in weak-memory profile implements the local CTA ordering point
    // and real per-order fence bits (docs/03 §3.4b).  Volatile/MakeAvailable/
    // MakeVisible and QueueFamily scopes are rejected loudly.
    bool Frontend::barrier_scope(uint32_t scope, uint32_t* aisa_scope,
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

    bool Frontend::barrier_semantics(uint32_t sem, uint32_t* order,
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

    bool Frontend::barrier_insn(const Insn& ins, std::string* error) {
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

}  // namespace spirv_detail
}  // namespace llvm_backend
}  // namespace aurora
