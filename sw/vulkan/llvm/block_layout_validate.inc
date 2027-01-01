// Vulkan shader block layout validation (std140 / std430 / scalar /
// relaxed).  Included inside the compiler class after the SPIR-V Type and
// Decoration helpers are available.  The rules follow the Vulkan "Offset and
// Stride Assignment" section (including VK_KHR_relaxed_block_layout's scalar
// vector alignment, improper-straddle rejection and tail-padding rule) and
// SPIR-V explicit layout validation rules.

static uint32_t layout_round_up(uint32_t v, uint32_t a) {
    if (a == 0) return v;
    return ((v + a - 1) / a) * a;
}

static uint32_t layout_scalar_size(const Type* t) {
    if (!t) return 0;
    // SPIR-V booleans in interface blocks occupy a 32-bit scalar slot.
    if (t->kind == Type::Bool) return 4;
    if (t->kind == Type::Int || t->kind == Type::Float)
        return t->width / 8;
    return 0;
}

static bool layout_is_relaxed(LayoutRule rule) {
    return rule == LayoutRule::Relaxed ||
           rule == LayoutRule::RelaxedStd140;
}

static bool layout_is_block_rule(LayoutRule rule) {
    return rule == LayoutRule::Std140 ||
           rule == LayoutRule::RelaxedStd140;
}

static uint32_t layout_vector_base_align(uint32_t count, uint32_t comp) {
    if (comp == 0) return 0;
    if (count == 2) return 2 * comp;
    if (count == 3 || count == 4) return 4 * comp;
    return count * comp;
}

// Scalar alignment (recursive definition from the Vulkan spec).
uint32_t layout_scalar_align_of(uint32_t type_id) const {
    const Type* t = type_of(type_id);
    if (!t) return 0;
    switch (t->kind) {
        case Type::Bool: return 4;
        case Type::Int:
        case Type::Float: return t->width / 8;
        case Type::Vector:
        case Type::Matrix:
        case Type::Array:
        case Type::RuntimeArray:
            return layout_scalar_align_of(t->elem);
        case Type::Struct: {
            uint32_t m = 0;
            for (uint32_t member : t->members)
                m = std::max(m, layout_scalar_align_of(member));
            return m ? m : 1;
        }
        case Type::Pointer: return 8;
        default: return 1;
    }
}

// Standard base alignment (std430-like) of a type.  Relaxed block layout does
// not relax the base alignment of arrays, matrices or nested structures; only
// direct vector members use scalar alignment (see layout_member_align).
uint32_t layout_base_align_of(uint32_t type_id, bool row_major) const {
    const Type* t = type_of(type_id);
    if (!t) return 0;
    switch (t->kind) {
        case Type::Bool: return 4;
        case Type::Int:
        case Type::Float: return t->width / 8;
        case Type::Vector: {
            const Type* e = type_of(t->elem);
            return layout_vector_base_align(t->count,
                                            layout_scalar_size(e));
        }
        case Type::Matrix: {
            const uint32_t rows = matrix_rows(type_id);
            const uint32_t cols = matrix_cols(type_id);
            const uint32_t n = row_major ? cols : rows;
            const Type* col = type_of(t->elem);
            const Type* comp = col ? type_of(col->elem) : nullptr;
            return layout_vector_base_align(n, layout_scalar_size(comp));
        }
        case Type::Array:
        case Type::RuntimeArray:
            return layout_base_align_of(t->elem, row_major);
        case Type::Struct: {
            uint32_t max_align = 0;
            auto dit = decorations_.find(type_id);
            for (size_t m = 0; m < t->members.size(); ++m) {
                const bool rm =
                    dit != decorations_.end() &&
                    dit->second.member_row_major.count(
                        static_cast<uint32_t>(m)) != 0;
                max_align = std::max(
                    max_align,
                    layout_base_align_of(t->members[m], rm));
            }
            return max_align ? max_align : 1;
        }
        case Type::Pointer: return 8;
        default: return 1;
    }
}

// Extended alignment (std140) of a type.
uint32_t layout_extended_align_of(uint32_t type_id, bool row_major) const {
    const Type* t = type_of(type_id);
    if (!t) return 0;
    switch (t->kind) {
        case Type::Array:
        case Type::RuntimeArray:
            return layout_round_up(
                layout_extended_align_of(t->elem, row_major), 16);
        case Type::Struct: {
            uint32_t max_align = 0;
            auto dit = decorations_.find(type_id);
            for (size_t m = 0; m < t->members.size(); ++m) {
                const bool rm =
                    dit != decorations_.end() &&
                    dit->second.member_row_major.count(
                        static_cast<uint32_t>(m)) != 0;
                max_align = std::max(
                    max_align,
                    layout_extended_align_of(t->members[m], rm));
            }
            return layout_round_up(max_align ? max_align : 1, 16);
        }
        case Type::Matrix: {
            const uint32_t rows = matrix_rows(type_id);
            const uint32_t cols = matrix_cols(type_id);
            const uint32_t n = row_major ? cols : rows;
            const Type* col = type_of(t->elem);
            const Type* comp = col ? type_of(col->elem) : nullptr;
            return layout_round_up(
                layout_vector_base_align(n, layout_scalar_size(comp)), 16);
        }
        default:
            return layout_base_align_of(type_id, row_major);
    }
}

// Alignment required for a member of type `type_id` under the selected rule.
// The precedence is the Vulkan first-matching-rule order:
//   scalar feature -> every type uses scalar alignment;
//   relaxed feature -> direct vector members use scalar alignment;
//   std140 / UBSL-off uniform block -> extended alignment;
//   otherwise -> base alignment.
uint32_t layout_member_align(uint32_t type_id, LayoutRule rule,
                             bool row_major) const {
    if (rule == LayoutRule::Scalar)
        return layout_scalar_align_of(type_id);
    const Type* t = type_of(type_id);
    if (layout_is_relaxed(rule) && t && t->kind == Type::Vector) {
        const Type* e = type_of(t->elem);
        return layout_scalar_size(e);
    }
    if (layout_is_block_rule(rule))
        return layout_extended_align_of(type_id, row_major);
    return layout_base_align_of(type_id, row_major);
}

// Size used by the layout rules (does not include trailing structure/array
// padding; those are governed by the tail-padding rule).
uint32_t layout_type_size(uint32_t type_id, bool row_major,
                          uint32_t matrix_stride_override) const {
    const Type* t = type_of(type_id);
    if (!t) return 0;
    switch (t->kind) {
        case Type::Bool: return 4;
        case Type::Int:
        case Type::Float: return t->width / 8;
        case Type::Vector:
            return t->count * layout_scalar_size(type_of(t->elem));
        case Type::Matrix: {
            const uint32_t rows = matrix_rows(type_id);
            const uint32_t cols = matrix_cols(type_id);
            const uint32_t stride =
                matrix_stride_override ? matrix_stride_override
                                       : matrix_stride(type_id);
            const Type* col = type_of(t->elem);
            const Type* comp = col ? type_of(col->elem) : nullptr;
            const uint32_t comp_size = layout_scalar_size(comp);
            if (cols == 0 || rows == 0 || stride == 0) return 0;
            if (row_major)
                return (rows - 1) * stride + cols * comp_size;
            return cols * stride;
        }
        case Type::Array: {
            const Type* elem = type_of(t->elem);
            if (!elem) return 0;
            auto lit = array_lengths_.find(type_id);
            const uint32_t n = lit == array_lengths_.end() ? 0 : lit->second;
            if (n == 0) return 0;
            const uint32_t stride = array_stride(type_id);
            return (n - 1) * stride +
                   layout_type_size(t->elem, row_major,
                                    matrix_stride_override);
        }
        case Type::RuntimeArray:
            return 0;
        case Type::Struct: {
            auto dit = decorations_.find(type_id);
            uint32_t end = 0;
            for (size_t m = 0; m < t->members.size(); ++m) {
                const uint32_t mi = static_cast<uint32_t>(m);
                const uint32_t member_type = t->members[m];
                const bool rm =
                    dit != decorations_.end() &&
                    dit->second.member_row_major.count(mi) != 0;
                uint32_t off = 0;
                if (dit != decorations_.end() &&
                    dit->second.member_offsets.count(mi))
                    off = dit->second.member_offsets.at(mi);
                uint32_t mstride = 0;
                if (dit != decorations_.end() &&
                    dit->second.member_matrix_strides.count(mi))
                    mstride = dit->second.member_matrix_strides.at(mi);
                const uint32_t sz =
                    layout_type_size(member_type, rm, mstride);
                end = std::max(end, off + sz);
            }
            return end;
        }
        case Type::Pointer: return 8;
        default: return 0;
    }
}

bool layout_error(LayoutRule rule, uint32_t storage,
                  const std::string& label, const std::string& detail,
                  std::string* error) const {
    const char* rule_name =
        rule == LayoutRule::Std140
            ? "std140"
            : (rule == LayoutRule::Std430
                   ? "std430"
                   : ((rule == LayoutRule::Scalar)
                          ? "scalar"
                          : ((rule == LayoutRule::Relaxed)
                                 ? "relaxed"
                                 : "relaxed-std140")));
    std::string hint;
    if (storage == StorageWorkgroup) {
        hint = " (enable workgroupMemoryExplicitLayoutScalarBlockLayout "
               "for scalar-aligned Workgroup blocks)";
    } else if (storage == StorageUniform &&
        (rule == LayoutRule::Std140 ||
         rule == LayoutRule::RelaxedStd140)) {
        hint = " (enable uniformBufferStandardLayout for std430 uniform "
               "blocks, scalarBlockLayout for scalar layout or "
               "relaxedBlockLayout / VK_KHR_relaxed_block_layout for "
               "relaxed block layout)";
    } else if (rule == LayoutRule::Std430 ||
               rule == LayoutRule::Relaxed) {
        hint = " (enable scalarBlockLayout for scalar layout or "
               "relaxedBlockLayout / VK_KHR_relaxed_block_layout for "
               "relaxed block layout)";
    }
    return fail(error, "block '" + label + "' " + detail +
                           " violates the enabled " + rule_name +
                           " layout rules" + hint);
}

// Recursively validate array/runtime-array element structure and strides.
// For arrays of structures the element checker is run at every relevant
// 16-byte phase so nested vector straddle violations are caught even when the
// array stride is not a multiple of 16.
bool validate_array_layout(uint32_t type_id, LayoutRule rule, bool row_major,
                           uint32_t storage, const std::string& label,
                           uint64_t base_offset, uint32_t depth,
                           std::string* error,
                           uint32_t matrix_stride_override = 0) const {
    if (depth > 64)
        return fail(error, "block '" + label +
                               "' has excessively nested array/struct types");
    const Type* t = type_of(type_id);
    if (!t || (t->kind != Type::Array && t->kind != Type::RuntimeArray))
        return fail(error, "block '" + label +
                               "' array layout target is not an array");
    auto dit = decorations_.find(type_id);
    if (dit == decorations_.end() || !dit->second.has_stride)
        return fail(error, "block '" + label + "' array element type " +
                               std::to_string(type_id) +
                               " is missing an ArrayStride decoration");
    const uint32_t stride = dit->second.array_stride;
    const uint32_t req = layout_member_align(type_id, rule, row_major);
    if (stride == 0 || req == 0 || (stride % req) != 0)
        return layout_error(rule, storage, label,
                            "ArrayStride " + std::to_string(stride) +
                                " is not aligned to " +
                                std::to_string(req),
                            error);
    const uint32_t elem_size =
        layout_type_size(t->elem, row_major, matrix_stride_override);
    if (elem_size != 0 && stride < elem_size)
        return layout_error(rule, storage, label,
                            "ArrayStride " + std::to_string(stride) +
                                " is smaller than element size " +
                                std::to_string(elem_size),
                            error);
    const Type* elem = type_of(t->elem);
    if (!elem) return fail(error, "block '" + label +
                                       "' array has an unknown element type");
    if (elem->kind == Type::Struct) {
        uint32_t count = 16;
        if (t->kind == Type::Array) {
            auto lit = array_lengths_.find(type_id);
            const uint32_t n =
                lit == array_lengths_.end() ? 0 : lit->second;
            count = std::min<uint32_t>(n ? n : 1u, 16u);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t elem_off = base_offset +
                                      static_cast<uint64_t>(i) * stride;
            if (!validate_block_struct(t->elem, rule, storage, label,
                                       elem_off, depth + 1, error))
                return false;
            if (t->kind == Type::Array && i > 0 &&
                (elem_off % 16) == 0)
                break;
        }
        return true;
    }
    if (elem->kind == Type::Array || elem->kind == Type::RuntimeArray) {
        uint32_t count = 16;
        if (t->kind == Type::Array) {
            auto lit = array_lengths_.find(type_id);
            const uint32_t n =
                lit == array_lengths_.end() ? 0 : lit->second;
            count = std::min<uint32_t>(n ? n : 1u, 16u);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t elem_off = base_offset +
                                      static_cast<uint64_t>(i) * stride;
            if (!validate_array_layout(t->elem, rule, row_major, storage,
                                       label, elem_off, depth + 1, error,
                                       matrix_stride_override))
                return false;
            if (t->kind == Type::Array && i > 0 &&
                (elem_off % 16) == 0)
                break;
        }
        return true;
    }
    // Array of matrices is validated at the struct-member matrix check
    // (MatrixStride lives on the member) or, for nested structs, when the
    // containing struct is validated.
    return true;
}

bool validate_block_struct(uint32_t type_id, LayoutRule rule,
                           uint32_t storage, const std::string& label,
                           uint64_t base_offset, uint32_t depth,
                           std::string* error) const {
    if (depth > 64)
        return fail(error, "block '" + label +
                               "' has excessively nested structure types");
    const Type* t = type_of(type_id);
    if (!t || t->kind != Type::Struct)
        return fail(error, "block layout target is not a struct");
    auto dit = decorations_.find(type_id);
    struct MemberInfo {
        uint32_t index = 0;
        uint32_t type = 0;
        uint32_t size = 0;
        uint32_t align = 0;
        uint32_t matrix_stride = 0;
        uint64_t abs_offset = 0;
        bool row_major = false;
        bool gap_composite = false;
        bool is_matrix = false;
    };
    std::vector<MemberInfo> members;
    members.reserve(t->members.size());
    for (size_t m = 0; m < t->members.size(); ++m) {
        const uint32_t mi = static_cast<uint32_t>(m);
        const bool row_major =
            dit != decorations_.end() &&
            dit->second.member_row_major.count(mi) != 0;
        const uint32_t member_type = t->members[m];
        const Type* mt = type_of(member_type);
        if (!mt)
            return fail(error, "block '" + label + "' member " +
                                   std::to_string(mi) +
                                   " has an unknown type");
        if (mt->kind == Type::RuntimeArray &&
            mi != t->members.size() - 1)
            return fail(error, "block '" + label + "' member " +
                                   std::to_string(mi) +
                                   " is a runtime array but is not the last "
                                   "member of the structure");
        if (dit == decorations_.end() ||
            !dit->second.member_offsets.count(mi))
            return fail(error, "block '" + label + "' member " +
                                   std::to_string(mi) +
                                   " is missing an Offset decoration");
        const uint32_t off = dit->second.member_offsets.at(mi);
        const uint32_t align =
            layout_member_align(member_type, rule, row_major);
        if (align == 0 || (off % align) != 0)
            return layout_error(rule, storage, label,
                                "member " + std::to_string(mi) +
                                    " Offset " + std::to_string(off) +
                                    " is not aligned to " +
                                    std::to_string(align),
                                error);
        const uint64_t abs_off =
            base_offset + static_cast<uint64_t>(off);
        if (layout_is_relaxed(rule) && mt->kind == Type::Vector) {
            const Type* et = type_of(mt->elem);
            const uint32_t comp = layout_scalar_size(et);
            const uint64_t bytes =
                static_cast<uint64_t>(mt->count) * comp;
            bool straddles = false;
            if (bytes <= 16 && bytes != 0) {
                const uint64_t last = abs_off + bytes - 1;
                straddles = (abs_off / 16) != (last / 16);
            } else if (bytes > 16) {
                straddles = (abs_off % 16) != 0;
            }
            if (straddles)
                return layout_error(
                    rule, storage, label,
                    "member " + std::to_string(mi) + " Offset " +
                        std::to_string(off) + " makes a " +
                        std::to_string(mt->count) +
                        "-component vector improperly straddle a 16-byte "
                        "boundary",
                    error);
        }
        const uint32_t matrix_id = matrix_leaf_type(member_type);
        uint32_t mstride = 0;
        if (matrix_id != 0) {
            if (dit == decorations_.end() ||
                !dit->second.member_matrix_strides.count(mi))
                return fail(error, "block '" + label + "' member " +
                                       std::to_string(mi) +
                                       " is a matrix but has no "
                                       "MatrixStride decoration");
            mstride = dit->second.member_matrix_strides.at(mi);
            const Type* mat_t = type_of(matrix_id);
            const Type* col = mat_t ? type_of(mat_t->elem) : nullptr;
            const Type* st = col ? type_of(col->elem) : nullptr;
            const uint32_t comp =
                st && (st->kind == Type::Int || st->kind == Type::Float)
                    ? st->width / 8
                    : 0;
            const uint32_t rows = matrix_rows(matrix_id);
            const uint32_t cols = matrix_cols(matrix_id);
            const uint32_t n = row_major ? cols : rows;
            const uint32_t req =
                layout_member_align(matrix_id, rule, row_major);
            const uint32_t min_bytes = n * comp;
            if (comp == 0 || mstride == 0 || req == 0 ||
                (mstride % req) != 0 || mstride < min_bytes)
                return layout_error(rule, storage, label,
                                    "member " + std::to_string(mi) +
                                        " MatrixStride " +
                                        std::to_string(mstride) +
                                        " is not valid for a " +
                                        std::to_string(n) +
                                        "-component vector",
                                    error);
        } else if (dit != decorations_.end() &&
                   dit->second.member_matrix_strides.count(mi)) {
            return fail(error, "block '" + label + "' member " +
                                   std::to_string(mi) +
                                   " has MatrixStride but is not a matrix");
        }
        const uint32_t size =
            layout_type_size(member_type, row_major, mstride);
        MemberInfo info;
        info.index = mi;
        info.type = member_type;
        info.size = size;
        info.align = align;
        info.matrix_stride = mstride;
        info.abs_offset = abs_off;
        info.row_major = row_major;
        info.gap_composite = mt->kind == Type::Struct ||
                             mt->kind == Type::Array ||
                             mt->kind == Type::RuntimeArray ||
                             mt->kind == Type::Matrix;
        info.is_matrix = matrix_id != 0;
        members.push_back(info);
    }
    for (const MemberInfo& mi : members) {
        const Type* mt = type_of(mi.type);
        if (!mt) continue;
        if (mt->kind == Type::Struct) {
            if (!validate_block_struct(
                    mi.type, rule, storage,
                    label + "." + std::to_string(mi.index), mi.abs_offset,
                    depth + 1, error))
                return false;
        } else if (mt->kind == Type::Array ||
                   mt->kind == Type::RuntimeArray) {
            if (!validate_array_layout(
                    mi.type, rule, mi.row_major, storage,
                    label + "." + std::to_string(mi.index), mi.abs_offset,
                    depth + 1, error, mi.matrix_stride))
                return false;
        }
    }
    // Ignore declaration order: compare in offset order for overlap and the
    // tail-padding rule.
    std::vector<MemberInfo> ordered = members;
    std::sort(ordered.begin(), ordered.end(),
              [](const MemberInfo& a, const MemberInfo& b) {
                  return a.abs_offset < b.abs_offset;
              });
    uint64_t max_end = 0;
    for (size_t i = 0; i < ordered.size(); ++i) {
        const MemberInfo& cur = ordered[i];
        if (i > 0 && cur.abs_offset < max_end) {
            uint32_t prev_index = 0;
            for (size_t j = 0; j < i; ++j)
                if (ordered[j].abs_offset + ordered[j].size == max_end)
                    prev_index = ordered[j].index;
            return layout_error(
                rule, storage, label,
                "member " + std::to_string(cur.index) + " Offset " +
                    std::to_string(cur.abs_offset - base_offset) +
                    " overlaps the end of member " +
                    std::to_string(prev_index) + " ending at " +
                    std::to_string(max_end - base_offset),
                error);
        }
        for (size_t j = 0; j < i; ++j) {
            const MemberInfo& prev = ordered[j];
            if (!prev.gap_composite || rule == LayoutRule::Scalar ||
                prev.align == 0 || prev.size == 0)
                continue;
            const uint64_t prev_end = prev.abs_offset + prev.size;
            const uint64_t boundary =
                static_cast<uint64_t>(layout_round_up(
                    static_cast<uint32_t>(prev_end), prev.align));
            if (cur.abs_offset >= prev_end &&
                cur.abs_offset < boundary) {
                return layout_error(
                    rule, storage, label,
                    "member " + std::to_string(cur.index) + " Offset " +
                        std::to_string(cur.abs_offset - base_offset) +
                        " lies in the tail padding of member " +
                        std::to_string(prev.index) + " ending at " +
                        std::to_string(prev_end - base_offset) +
                        " before aligned offset " +
                        std::to_string(boundary - base_offset),
                    error);
            }
        }
        max_end = std::max(max_end, cur.abs_offset + cur.size);
    }
    return true;
}


bool workgroup_explicit_layout_active() const {
    return env_.has_capability(CapWorkgroupMemoryExplicitLayoutKHR) ||
           env_.has_capability(
               CapWorkgroupMemoryExplicitLayout8BitAccessKHR) ||
           env_.has_capability(
               CapWorkgroupMemoryExplicitLayout16BitAccessKHR);
}

bool is_explicit_workgroup_block_type(uint32_t type_id) const {
    const Type* t = type_of(type_id);
    if (!t || t->kind != Type::Struct) return false;
    auto dit = decorations_.find(type_id);
    return dit != decorations_.end() && dit->second.block;
}

bool type_has_explicit_layout_decorations(uint32_t type_id,
                                          int depth = 0) const {
    if (depth > 32) return false;
    auto dit = decorations_.find(type_id);
    if (dit != decorations_.end()) {
        if (!dit->second.member_offsets.empty() ||
            !dit->second.member_matrix_strides.empty() ||
            !dit->second.member_row_major.empty() ||
            dit->second.has_stride ||
            dit->second.has_matrix_stride)
            return true;
    }
    const Type* t = type_of(type_id);
    if (!t) return false;
    if (t->kind == Type::Struct) {
        for (uint32_t m : t->members)
            if (type_has_explicit_layout_decorations(m, depth + 1))
                return true;
    } else if (t->kind == Type::Array ||
               t->kind == Type::RuntimeArray ||
               t->kind == Type::Vector || t->kind == Type::Matrix) {
        return type_has_explicit_layout_decorations(t->elem, depth + 1);
    }
    return false;
}

bool validate_workgroup_explicit_member_type(uint32_t type_id,
                                             const std::string& label,
                                             int depth,
                                             std::string* error) const {
    if (depth > 64)
        return fail(error, "workgroup block '" + label +
                               "' has excessively nested types");
    const Type* t = type_of(type_id);
    if (!t)
        return fail(error, "workgroup block '" + label +
                               "' has an unknown member type");
    switch (t->kind) {
        case Type::Bool:
            return fail(error,
                        "workgroup block '" + label +
                            "' contains a Boolean member; implicitly laid "
                            "out Boolean storage is not allowed in an "
                            "explicitly laid out Workgroup Block");
        case Type::Int:
            if (t->width == 8)
                return fail(error,
                            "workgroup block '" + label +
                                "' contains an 8-bit integer member but "
                                "workgroupMemoryExplicitLayout8BitAccess is "
                                "not supported");
            if (t->width == 16)
                return fail(error,
                            "workgroup block '" + label +
                                "' contains a 16-bit integer member but "
                                "workgroupMemoryExplicitLayout16BitAccess is "
                                "not supported");
            if (t->width != 32 && t->width != 64)
                return fail(error,
                            "workgroup block '" + label +
                                "' contains an unsupported " +
                                std::to_string(t->width) +
                                "-bit integer member");
            return true;
        case Type::Float:
            if (t->width == 16)
                return fail(error,
                            "workgroup block '" + label +
                                "' contains a 16-bit float member but "
                                "workgroupMemoryExplicitLayout16BitAccess is "
                                "not supported");
            if (t->width != 32)
                return fail(error,
                            "workgroup block '" + label +
                                "' contains an unsupported " +
                                std::to_string(t->width) +
                                "-bit float member");
            return true;
        case Type::Vector:
        case Type::Matrix:
            return validate_workgroup_explicit_member_type(
                t->elem, label, depth + 1, error);
        case Type::Array: {
            auto lit = array_lengths_.find(type_id);
            if (lit == array_lengths_.end() || lit->second == 0)
                return fail(error,
                            "workgroup block '" + label +
                                "' contains an array with unknown or zero "
                                "length");
            return validate_workgroup_explicit_member_type(
                t->elem, label, depth + 1, error);
        }
        case Type::RuntimeArray:
            return fail(error,
                        "workgroup block '" + label +
                            "' contains a runtime array; explicitly laid "
                            "out Workgroup runtime arrays are not supported");
        case Type::Struct:
            for (uint32_t m : t->members)
                if (!validate_workgroup_explicit_member_type(
                        m, label, depth + 1, error))
                    return false;
            return true;
        default:
            return fail(error,
                        "workgroup block '" + label +
                            "' contains a member type that is not supported "
                            "in explicitly laid out Workgroup memory");
    }
}

bool validate_workgroup_block_layout(uint32_t type_id,
                                     const std::string& label,
                                     bool* needs_scalar,
                                     std::string* error) const {
    if (needs_scalar) *needs_scalar = false;
    if (!validate_workgroup_explicit_member_type(type_id, label, 0, error))
        return false;
    const LayoutRule base_rule = opts_.relaxed_block_layout
                                     ? LayoutRule::Relaxed
                                     : LayoutRule::Std430;
    std::string base_error;
    if (validate_block_struct(type_id, base_rule, StorageWorkgroup, label,
                              0, 0, &base_error))
        return true;
    std::string scalar_error;
    const bool scalar_ok = validate_block_struct(
        type_id, LayoutRule::Scalar, StorageWorkgroup, label, 0, 0,
        &scalar_error);
    if (!scalar_ok) {
        if (opts_.workgroup_memory_explicit_layout_scalar_block_layout)
            return fail(error, scalar_error);
        return fail(error, base_error);
    }
    if (needs_scalar) *needs_scalar = true;
    if (!opts_.workgroup_memory_explicit_layout_scalar_block_layout) {
        return fail(error,
                    base_error +
                        " (this Workgroup block layout requires scalar "
                        "alignment; enable "
                        "workgroupMemoryExplicitLayoutScalarBlockLayout)");
    }
    return true;
}

bool validate_workgroup_explicit_layout(std::string* error) {
    if (!workgroup_explicit_layout_active()) return true;

    // SPV_KHR_workgroup_memory_explicit_layout entry point interface rules:
    // for each entry point, either all or none of the Workgroup storage-class
    // variables point to Block-decorated structs, and multiple Block variables
    // must all carry the Aliased decoration.
    for (const EntryPointSpec& ep : entry_points_) {
        bool any_block = false;
        bool any_nonblock = false;
        std::vector<uint32_t> blocks;
        for (uint32_t id : ep.interface_ids) {
            auto vit = variables_.find(id);
            if (vit == variables_.end()) continue;
            if (vit->second.storage != StorageWorkgroup) continue;
            const Type* vt = type_of(vit->second.type);
            if (!vt || vt->kind != Type::Pointer) continue;
            uint32_t pt_id = vt->elem;
            const Type* pt = type_of(pt_id);
            // Unwrap arrays only to diagnose unsupported arrays of Blocks.
            uint32_t unwrapped = pt_id;
            const Type* uw = pt;
            int guard = 0;
            while (uw && (uw->kind == Type::Array ||
                          uw->kind == Type::RuntimeArray ||
                          uw->kind == Type::Vector ||
                          uw->kind == Type::Matrix) &&
                   guard++ < 8) {
                unwrapped = uw->elem;
                uw = type_of(unwrapped);
            }
            if (uw && uw->kind == Type::Struct &&
                is_explicit_workgroup_block_type(unwrapped) &&
                !is_explicit_workgroup_block_type(pt_id))
                return fail(error,
                            "workgroup variable %" + std::to_string(id) +
                                " points to an array/aggregate of a "
                                "Block-decorated struct; explicitly laid out "
                                "Workgroup variables must point directly to a "
                                "Block-decorated struct");
            const bool is_block = is_explicit_workgroup_block_type(pt_id);
            if (is_block) {
                any_block = true;
                blocks.push_back(id);
            } else {
                any_nonblock = true;
                if (pt && type_has_explicit_layout_decorations(pt_id))
                    return fail(error,
                                "workgroup variable %" +
                                    std::to_string(id) +
                                    " has explicit layout decorations but its "
                                    "struct type is missing the Block "
                                    "decoration required by "
                                    "WorkgroupMemoryExplicitLayoutKHR");
            }
        }
        if (any_block && any_nonblock)
            return fail(error,
                        "WorkgroupMemoryExplicitLayoutKHR requires either "
                        "all or none of the entry point interface Workgroup "
                        "variables to point to Block-decorated structs");
        if (blocks.size() > 1) {
            for (uint32_t id : blocks) {
                auto dit = decorations_.find(id);
                if (dit == decorations_.end() || !dit->second.aliased)
                    return fail(error,
                                "entry point has multiple Workgroup Block "
                                "variables but variable %" +
                                    std::to_string(id) +
                                    " is not decorated with Aliased");
            }
        }
    }

    // Validate every Workgroup Block type used by a Workgroup variable, even
    // if an entry point omits it from the 1.4-style interface list.
    for (const auto& kv : variables_) {
        const Variable& v = kv.second;
        if (v.storage != StorageWorkgroup) continue;
        const Type* vt = type_of(v.type);
        if (!vt || vt->kind != Type::Pointer) continue;
        const Type* pt = type_of(vt->elem);
        const std::string label =
            v.name.empty() ? std::to_string(kv.first) : v.name;
        if (pt && pt->kind == Type::Struct &&
            is_explicit_workgroup_block_type(vt->elem)) {
            bool needs_scalar = false;
            if (!validate_workgroup_block_layout(
                    vt->elem, label, &needs_scalar, error))
                return false;
            if (needs_scalar)
                uses_workgroup_memory_explicit_layout_scalar_block_layout_ =
                    true;
        } else if (pt && type_has_explicit_layout_decorations(vt->elem)) {
            return fail(error,
                        "workgroup variable '" + label +
                            "' uses explicit layout decorations but its "
                            "struct type is missing the Block decoration");
        }
    }
    return true;
}

bool validate_block_layouts(std::string* error) {
    for (const auto& kv : variables_) {
        const Variable& v = kv.second;
        const uint32_t storage = v.storage;
        if (storage != StorageUniform &&
            storage != StorageStorageBuffer &&
            storage != StoragePushConstant)
            continue;
        const Type* vt = type_of(v.type);
        if (!vt || vt->kind != Type::Pointer) continue;
        uint32_t pt_id = vt->elem;
        const Type* pt = type_of(pt_id);
        // A descriptor array is an array of block resources; its layout is
        // the binding array, not an in-memory std140/std430 array, so unwrap
        // it without requiring an ArrayStride.
        int guard = 0;
        while (pt && (pt->kind == Type::Array ||
                      pt->kind == Type::RuntimeArray) &&
               guard++ < 8) {
            pt_id = pt->elem;
            pt = type_of(pt_id);
        }
        if (!pt || pt->kind != Type::Struct) continue;
        LayoutRule rule = LayoutRule::Std430;
        if (opts_.scalar_block_layout) {
            rule = LayoutRule::Scalar;
        } else if (opts_.relaxed_block_layout) {
            rule = (storage == StorageUniform &&
                    !opts_.uniform_buffer_standard_layout)
                       ? LayoutRule::RelaxedStd140
                       : LayoutRule::Relaxed;
        } else if (storage == StorageUniform &&
                   !opts_.uniform_buffer_standard_layout) {
            rule = LayoutRule::Std140;
        }
        const std::string label =
            v.name.empty() ? std::to_string(kv.first) : v.name;
        if (!validate_block_struct(pt_id, rule, storage, label, 0, 0,
                                   error))
            return false;
    }
    if (!validate_workgroup_explicit_layout(error)) return false;
    return true;
}
