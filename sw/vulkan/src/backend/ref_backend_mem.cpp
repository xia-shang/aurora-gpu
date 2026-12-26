// RefBackend MMA and MEM instruction execution.
// (split from sw/vulkan/src/backend/ref_backend.cpp; see ref_backend_internal.hpp.)
#include "ref_backend_internal.hpp"

namespace aurora {

// ---------------------------------------------------------------------------
// MEM
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_mma(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    uint32_t a_regs = 0, b_regs = 0;
    if (op == aisa::mma::M16N8K16) {
        a_regs = 2;  // A 16x16 int8 = 2 words per lane
        b_regs = 1;  // B 16x8  int8 = 1 word per lane
    } else if (op == aisa::mma::M16N8K16_F16) {
        a_regs = 4;  // A 16x16 f16 = 4 words per lane
        b_regs = 2;  // B 16x8  f16 = 2 words per lane
    } else {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "MMA opcode " + std::to_string(op) +
                         " is not supported (only MMA.M16N8K16 and "
                         "MMA.M16N8K16.F16)");
    }
    // The fragments are warp-wide; the whole warp must be live even though
    // the predicate mask only selects which lanes write their D registers.
    const uint64_t fullmask = w.lanes >= 64 ? ~0ull : 0xFFFFFFFFull;
    if (w.active != fullmask || w.lanes != 32)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "MMA needs a full 32-lane warp");
    if (i.ra_uni || i.rb_uni || i.rd_uni)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "MMA fragment bases must be per-lane GPRs");
    if (i.ra + 8 > 32 || i.rb + 4 > 32 || i.rc + 4 > 32 || i.rd + 4 > 32)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "MMA register block out of range");

    auto s8 = [](uint32_t word, uint32_t byte) -> int32_t {
        return static_cast<int8_t>(static_cast<uint8_t>(
            (word >> (8 * byte)) & 0xFFu));
    };
    for (uint32_t r = 0; r < 16; ++r) {
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t lane = 2 * r + j / 4;
            const uint32_t wj = j % 4;
            uint32_t result = 0;
            if (op == aisa::mma::M16N8K16) {
                int32_t acc =
                    static_cast<int32_t>(w.r[i.rc + wj][lane]);
                for (uint32_t k = 0; k < 16; ++k) {
                    const uint32_t av = s8(
                        w.r[i.ra + ((k % 8) / 4)][2 * r + k / 8], k % 4);
                    const uint32_t bv =
                        s8(w.r[i.rb][2 * k + j / 4], j % 4);
                    acc += static_cast<int32_t>(av) *
                           static_cast<int32_t>(bv);
                }
                result = static_cast<uint32_t>(acc);
            } else {
                float acc = as_float(w.r[i.rc + wj][lane]);
                for (uint32_t k = 0; k < 16; ++k) {
                    const uint32_t aw =
                        w.r[i.ra + ((k % 8) / 2)][2 * r + k / 8];
                    const uint32_t a_bits = (aw >> (16 * (k % 2))) & 0xFFFFu;
                    const uint32_t bw =
                        w.r[i.rb + ((j % 4) / 2)][2 * k + j / 4];
                    const uint32_t b_bits =
                        (bw >> (16 * (j % 2))) & 0xFFFFu;
                    const float product =
                        as_float(f16_to_f32_bits(
                            static_cast<uint16_t>(a_bits))) *
                        as_float(f16_to_f32_bits(
                            static_cast<uint16_t>(b_bits)));
                    acc = as_float(as_bits(acc + product));
                }
                result = as_bits(acc);
            }
            if (mask & (1ull << lane)) w.r[i.rd + wj][lane] = result;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// MEM
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_mem(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    const size_t width = mem_width(i.typ);
    if (width == 0)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "bad memory width: " + i.disasm(pc));

    auto reg_get = [&](uint32_t lane, int idx, bool uni) -> uint32_t {
        if (uni)
            return (idx >= 0 && idx < aisa::NUM_UNIFORM_REGS) ? w.ur[idx]
                                                               : 0u;
        if (idx < 0 || idx >= static_cast<int>(w.gprs)) return 0u;
        return idx == 0 ? 0u : w.r[idx][lane];
    };
    auto reg_set = [&](uint32_t lane, int idx, bool uni, uint32_t v) {
        if (uni) {
            if (idx > 0 && idx < aisa::NUM_UNIFORM_REGS) w.ur[idx] = v;
            return;
        }
        if (idx > 0 && idx < static_cast<int>(w.gprs)) w.r[idx][lane] = v;
    };
    auto pair_base_ok = [&](int idx, bool uni) {
        if ((idx & 1) != 0) return false;
        return uni ? idx <= 14 : idx <= 30;
    };
    // G2.10: even-base four-register GPR/UR window (docs/01 §6).  A 128-bit
    // load destination is a per-lane GPR window; a store may use GPR or UR.
    auto quad_window_ok = [&](int idx, bool uni) {
        if ((idx & 1) != 0) return false;
        return uni ? idx <= 12 : idx <= 28;
    };
    auto load_window_ok = [&]() {
        if (width == 8) return !i.rd_uni && (i.rd & 1) == 0 && i.rd <= 30;
        if (width == 16) return !i.rd_uni && quad_window_ok(i.rd, false);
        return !i.rd_uni || i.rd <= 15;
    };
    auto store_window_ok = [&]() {
        if (width == 8) return pair_base_ok(i.rb, i.rb_uni);
        if (width == 16) return quad_window_ok(i.rb, i.rb_uni);
        return !i.rb_uni || i.rb <= 15;
    };

    // Wide global accesses prevalidate every active lane (base pair, window
    // and natural alignment) before any lane writes a register or memory, so
    // a later misaligned lane cannot partially commit an earlier aligned one.
    if ((op == aisa::mem::LDG || op == aisa::mem::LD ||
         op == aisa::mem::STG || op == aisa::mem::ST) &&
        width >= 8) {
        const bool store = op == aisa::mem::STG || op == aisa::mem::ST;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            if (!pair_base_ok(i.ra, i.ra_uni))
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "global address pair must be an aligned even "
                             "pair in range");
            if (store ? !store_window_ok() : !load_window_ok())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "wide load/store window is invalid");
            const uint64_t base =
                (static_cast<uint64_t>(reg_get(lane, i.ra + 1, i.ra_uni))
                 << 32) |
                reg_get(lane, i.ra, i.ra_uni);
            const uint64_t addr =
                base + static_cast<uint64_t>(i.simm18());
            if (width != 0 && addr % width != 0)
                return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                             std::string("misaligned ") +
                                 (store ? "store" : "load") + " at " +
                                 to_hex(addr) + " width " +
                                 std::to_string(width));
        }
    }

    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(mask & (1ull << lane))) continue;
        switch (op) {
            case aisa::mem::LDG:
            case aisa::mem::LD: {
                if (!pair_base_ok(i.ra, i.ra_uni))
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "global address pair must be an "
                                       "aligned even pair in range");
                if (!load_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide load destination window is "
                                       "invalid");
                const uint64_t base =
                    (static_cast<uint64_t>(reg_get(lane, i.ra + 1, i.ra_uni))
                     << 32) |
                    reg_get(lane, i.ra, i.ra_uni);
                const uint64_t addr = base + static_cast<uint64_t>(i.simm18());
                uint32_t value[4] = {0, 0, 0, 0};
                if (!read_mem(ctx, w, pc, i, lane, addr, width, value))
                    return false;
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                const bool rd_uni = width <= 4 && i.rd_uni;
                for (size_t n = 0; n < nwords; ++n)
                    reg_set(lane, i.rd + static_cast<int>(n), rd_uni,
                            value[n]);
                break;
            }
            case aisa::mem::STG:
            case aisa::mem::ST: {
                if (!pair_base_ok(i.ra, i.ra_uni))
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "global address pair must be an "
                                       "aligned even pair in range");
                if (!store_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide store source window is invalid");
                const uint64_t base =
                    (static_cast<uint64_t>(reg_get(lane, i.ra + 1, i.ra_uni))
                     << 32) |
                    reg_get(lane, i.ra, i.ra_uni);
                const uint64_t addr = base + static_cast<uint64_t>(i.simm18());
                uint32_t value[4] = {0, 0, 0, 0};
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                for (size_t n = 0; n < nwords; ++n) {
                    const bool uni = i.rb_uni;
                    value[n] = reg_get(lane, i.rb + static_cast<int>(n), uni);
                }
                if (!write_mem(ctx, w, pc, i, lane, addr, width, value))
                    return false;
                break;
            }
            case aisa::mem::LDS:
            case aisa::mem::LDS64: {
                if (width == 16)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "128-bit shared-memory loads are not "
                                 "supported (bounded global path only)");
                if (!load_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide shared load destination is "
                                       "invalid");
                const uint64_t addr =
                    static_cast<uint64_t>(reg_get(lane, i.ra, i.ra_uni)) +
                    static_cast<uint64_t>(i.simm18());
                if (addr + width > ctx.smem.size())
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "shared load out of range");
                if (addr % width != 0)
                    return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                                 "misaligned shared load");
                uint32_t value[4] = {0, 0, 0, 0};
                std::memcpy(value, ctx.smem.data() + addr, width);
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                const bool rd_uni = width <= 4 && i.rd_uni;
                for (size_t n = 0; n < nwords; ++n)
                    reg_set(lane, i.rd + static_cast<int>(n), rd_uni,
                            value[n]);
                break;
            }
            case aisa::mem::STS:
            case aisa::mem::STS64: {
                if (width == 16)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "128-bit shared-memory stores are not "
                                 "supported (bounded global path only)");
                if (!store_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide shared store source is invalid");
                const uint64_t addr =
                    static_cast<uint64_t>(reg_get(lane, i.ra, i.ra_uni)) +
                    static_cast<uint64_t>(i.simm18());
                if (addr + width > ctx.smem.size())
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "shared store out of range");
                if (addr % width != 0)
                    return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                                 "misaligned shared store");
                uint32_t value[4] = {0, 0, 0, 0};
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                for (size_t n = 0; n < nwords; ++n) {
                    const bool uni =
                        width == 8
                            ? i.rb_uni
                            : (width <= 4 ? i.rb_uni : false);
                    value[n] = reg_get(lane, i.rb + static_cast<int>(n), uni);
                }
                std::memcpy(ctx.smem.data() + addr, value, width);
                break;
            }
            case aisa::mem::RED:
            case aisa::mem::ATOM:
            case aisa::mem::ATOMS: {
                // 32-bit U32/S32 atomics and 64-bit atomics cover all eight
                // selectors for global ATOM/RED and shared ATOMS.  The selector
                // shares imm18[2:0], so the byte-offset bits must be zero.
                if (width != 4 && width != 8)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "atomic width typ=" +
                                     std::to_string(i.typ) +
                                     " is not supported (32/64-bit only)");
                if ((i.imm18 >> 3) != 0)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "atomic immediate byte offset must be zero");
                const bool shared = op == aisa::mem::ATOMS;
                const bool wide = width == 8;
                const bool has_rd = op != aisa::mem::RED;
                const uint8_t sel = static_cast<uint8_t>(i.imm18 & 7);
                if (wide) {
                    if (i.sat && sel != aisa::atom::MIN &&
                        sel != aisa::atom::MAX)
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "64-bit atomic signed modifier is defined "
                                     "only for MIN/MAX");
                    if (has_rd &&
                        (i.rd_uni || (i.rd & 1) != 0 || i.rd > 30))
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "64-bit atomic destination must be an "
                                     "aligned even GPR pair");
                    if (!pair_base_ok(i.rb, i.rb_uni))
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "64-bit atomic operand must be an aligned "
                                     "even pair in range");
                    if (sel == aisa::atom::CAS &&
                        !pair_base_ok(i.rc, false))
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "64-bit CAS compare value must be an "
                                     "aligned even pair in range");
                }
                uint64_t addr = 0;
                if (shared) {
                    addr = reg_get(lane, i.ra, i.ra_uni);
                } else {
                    if (!pair_base_ok(i.ra, i.ra_uni))
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "global atomic address pair must be an "
                                     "aligned even pair in range");
                    addr =
                        (static_cast<uint64_t>(
                             reg_get(lane, i.ra + 1, i.ra_uni))
                         << 32) |
                        reg_get(lane, i.ra, i.ra_uni);
                }
                if (wide) {
                    uint64_t old = 0;
                    if (shared) {
                        if (addr + 8 > ctx.smem.size())
                            return fault(ctx, w, pc, FaultCode::PageFault,
                                         lane, "shared atomic out of range");
                        if (addr % 8 != 0)
                            return fault(ctx, w, pc,
                                         FaultCode::MisalignedAccess, lane,
                                         "misaligned shared atomic");
                        std::memcpy(&old, ctx.smem.data() + addr, 8);
                    } else {
                        uint32_t value[4] = {0, 0, 0, 0};
                        if (!read_mem(ctx, w, pc, i, lane, addr, 8, value))
                            return false;
                        old = static_cast<uint64_t>(value[0]) |
                              (static_cast<uint64_t>(value[1]) << 32);
                    }
                    const uint64_t operand =
                        static_cast<uint64_t>(
                            reg_get(lane, i.rb, i.rb_uni)) |
                        (static_cast<uint64_t>(
                             reg_get(lane, i.rb + 1, i.rb_uni))
                         << 32);
                    const uint64_t compare =
                        static_cast<uint64_t>(
                            reg_get(lane, i.rc, false)) |
                        (static_cast<uint64_t>(
                             reg_get(lane, i.rc + 1, false))
                         << 32);
                    const bool is_signed = i.sat;
                    uint64_t next = old;
                    switch (sel) {
                        case aisa::atom::ADD:
                            next = old + operand;
                            break;
                        case aisa::atom::MIN:
                            next = is_signed
                                       ? static_cast<uint64_t>(std::min(
                                             static_cast<int64_t>(old),
                                             static_cast<int64_t>(operand)))
                                       : std::min(old, operand);
                            break;
                        case aisa::atom::MAX:
                            next = is_signed
                                       ? static_cast<uint64_t>(std::max(
                                             static_cast<int64_t>(old),
                                             static_cast<int64_t>(operand)))
                                       : std::max(old, operand);
                            break;
                        case aisa::atom::AND:
                            next = old & operand;
                            break;
                        case aisa::atom::OR:
                            next = old | operand;
                            break;
                        case aisa::atom::XOR:
                            next = old ^ operand;
                            break;
                        case aisa::atom::EXCH:
                            next = operand;
                            break;
                        case aisa::atom::CAS:
                            next = old == compare ? operand : old;
                            break;
                        default:
                            return fault(ctx, w, pc,
                                         FaultCode::IllegalInstruction, lane,
                                         "unsupported 64-bit atomic selector");
                    }
                    if (shared) {
                        std::memcpy(ctx.smem.data() + addr, &next, 8);
                    } else {
                        const uint32_t nv[4] = {
                            static_cast<uint32_t>(next),
                            static_cast<uint32_t>(next >> 32), 0, 0};
                        if (!write_mem(ctx, w, pc, i, lane, addr, 8, nv))
                            return false;
                    }
                    if (has_rd) {
                        reg_set(lane, i.rd, false,
                                static_cast<uint32_t>(old));
                        reg_set(lane, i.rd + 1, false,
                                static_cast<uint32_t>(old >> 32));
                    }
                    break;
                }
                uint32_t old = 0;
                if (shared) {
                    if (addr + 4 > ctx.smem.size())
                        return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                     "shared atomic out of range");
                    if ((addr % 4) != 0)
                        return fault(ctx, w, pc,
                                     FaultCode::MisalignedAccess, lane,
                                     "misaligned shared atomic");
                    std::memcpy(&old, ctx.smem.data() + addr, 4);
                } else {
                    uint32_t value[4] = {0, 0, 0, 0};
                    if (!read_mem(ctx, w, pc, i, lane, addr, 4, value))
                        return false;
                    old = value[0];
                }
                const uint32_t operand = reg_get(lane, i.rb, i.rb_uni);
                const uint32_t compare = reg_get(lane, i.rc, false);
                const bool is_signed = i.typ == aisa::TYP_S32;
                uint32_t next = old;
                switch (sel) {
                    case aisa::atom::ADD:
                        next = old + operand;
                        break;
                    case aisa::atom::MIN:
                        next = is_signed
                                   ? static_cast<uint32_t>(
                                         std::min(static_cast<int32_t>(old),
                                                  static_cast<int32_t>(operand)))
                                   : std::min(old, operand);
                        break;
                    case aisa::atom::MAX:
                        next = is_signed
                                   ? static_cast<uint32_t>(
                                         std::max(static_cast<int32_t>(old),
                                                  static_cast<int32_t>(operand)))
                                   : std::max(old, operand);
                        break;
                    case aisa::atom::AND:
                        next = old & operand;
                        break;
                    case aisa::atom::OR:
                        next = old | operand;
                        break;
                    case aisa::atom::XOR:
                        next = old ^ operand;
                        break;
                    case aisa::atom::EXCH:
                        next = operand;
                        break;
                    case aisa::atom::CAS:
                        next = old == compare ? operand : old;
                        break;
                    default:
                        return fault(ctx, w, pc,
                                     FaultCode::IllegalInstruction, lane,
                                     "unknown atomic selector " +
                                         std::to_string(sel));
                }
                if (shared) {
                    std::memcpy(ctx.smem.data() + addr, &next, 4);
                } else {
                    const uint32_t value[4] = {next, 0, 0, 0};
                    if (!write_mem(ctx, w, pc, i, lane, addr, 4, value))
                        return false;
                }
                if (has_rd) reg_set(lane, i.rd, i.rd_uni, old);
                break;
            }
            case aisa::mem::LDC: {
                if (width == 16)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane,
                                 "128-bit constant-bank loads are not "
                                 "supported (bounded global path only)");
                if (!load_window_ok())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction,
                                 lane, "wide constant load destination is "
                                       "invalid");
                const int64_t off = i.simm18();
                if (off < 0 || static_cast<uint64_t>(off) + width >
                                   ctx.kernel->constants.size())
                    return fault(ctx, w, pc, FaultCode::PageFault, lane,
                                 "constant bank load out of range at " +
                                     std::to_string(off));
                if (width > 4 && static_cast<uint64_t>(off) % width != 0)
                    return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                                 "misaligned constant load");
                uint32_t value[4] = {0, 0, 0, 0};
                std::memcpy(value, ctx.kernel->constants.data() + off, width);
                const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
                const bool rd_uni = width <= 4 && i.rd_uni;
                for (size_t n = 0; n < nwords; ++n)
                    reg_set(lane, i.rd + static_cast<int>(n), rd_uni,
                            value[n]);
                break;
            }
            default:
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "unsupported MEM opcode " + std::to_string(op) +
                                 ": " + i.disasm(pc));
        }
    }
    return true;
}


}  // namespace aurora
