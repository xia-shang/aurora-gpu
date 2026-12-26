// RefBackend core interpreter, ALU/FP/CTRL/MISC/SYS dispatch, and factory.
// (split from sw/vulkan/src/backend/ref_backend.cpp; see ref_backend_internal.hpp.)
#include "ref_backend_internal.hpp"

namespace aurora {

// ---------------------------------------------------------------------------
// Dispatch plumbing
// ---------------------------------------------------------------------------

DispatchResult DispatchResult::success(uint64_t instructions,
                                       uint32_t workgroups) {
    DispatchResult r;
    r.ok = true;
    r.instructions = instructions;
    r.workgroups = workgroups;
    return r;
}

DispatchResult DispatchResult::failure(const Fault& f) {
    DispatchResult r;
    r.ok = false;
    r.fault = f;
    return r;
}

DispatchResult AuroraBackend::rasterize(const RasterJob&, Memory&) {
    Fault f;
    f.code = FaultCode::IllegalInstruction;
    f.message =
        std::string(name()) +
        " does not drive the RTL rasterizer; graphics runs through the host "
        "software rasterizer on this backend";
    return DispatchResult::failure(f);
}

DispatchResult AuroraBackend::shade(const ShadeJob&, Memory&) {
    Fault f;
    f.code = FaultCode::IllegalInstruction;
    f.message =
        std::string(name()) +
        " does not drive the RTL fragment shader; graphics runs through the "
        "host software rasterizer on this backend";
    return DispatchResult::failure(f);
}

DispatchResult AuroraBackend::rop(const RopJob&, Memory&) {
    Fault f;
    f.code = FaultCode::IllegalInstruction;
    f.message =
        std::string(name()) +
        " does not drive the RTL ROP; graphics runs through the host software "
        "rasterizer on this backend";
    return DispatchResult::failure(f);
}

const char* fault_name(FaultCode code) {
    switch (code) {
        case FaultCode::None:
            return "NONE";
        case FaultCode::IllegalInstruction:
            return "ILLEGAL_INSTRUCTION";
        case FaultCode::MisalignedAccess:
            return "MISALIGNED_ACCESS";
        case FaultCode::PageFault:
            return "PAGE_FAULT";
        case FaultCode::DivergentBranch:
            return "DIVERGENT_BRANCH";
        case FaultCode::BarrierDeadlock:
            return "BARRIER_DEADLOCK";
        case FaultCode::Trap:
            return "TRAP";
        case FaultCode::WatchdogTimeout:
            return "WATCHDOG_TIMEOUT";
        case FaultCode::ProtectedMemory:
            return "PROTECTED_MEMORY";
    }
    return "UNKNOWN";
}

bool RefBackendImpl::fault(Ctx& ctx, const Warp& w, uint32_t pc,
                           FaultCode code, uint32_t lane,
                           const std::string& message) {
    if (ctx.fault.code != FaultCode::None) return false;
    ctx.fault.code = code;
    ctx.fault.pc = pc;
    ctx.fault.workgroup = ctx.workgroup;
    ctx.fault.warp = w.warp_index;
    ctx.fault.lane = lane;
    ctx.fault.instruction = pc / 8;
    ctx.fault.message = message;
    return false;
}

uint32_t RefBackendImpl::special_reg(const Ctx& ctx, const Warp& w,
                                     uint32_t sr, uint32_t lane) const {
    const uint32_t tid = w.warp_index * w.lanes + lane;
    const uint32_t bx = ctx.block[0] ? ctx.block[0] : 1;
    const uint32_t by = ctx.block[1] ? ctx.block[1] : 1;
    switch (sr) {
        case aisa::SR_LANEID:
            return lane;
        case aisa::SR_WARPGID:
            return w.warp_index;
        case aisa::SR_TID_X:
            return tid % bx;
        case aisa::SR_TID_Y:
            return (tid / bx) % by;
        case aisa::SR_TID_Z:
            return tid / (bx * by);
        case aisa::SR_CTAID_X:
            return ctx.workgroup % ctx.grid[0];
        case aisa::SR_CTAID_Y:
            return (ctx.workgroup / ctx.grid[0]) % ctx.grid[1];
        case aisa::SR_CTAID_Z:
            return ctx.workgroup / (ctx.grid[0] * ctx.grid[1]);
        case aisa::SR_NTID_X:
            return ctx.block[0];
        case aisa::SR_NTID_Y:
            return ctx.block[1];
        case aisa::SR_NTID_Z:
            return ctx.block[2];
        case aisa::SR_NCTAID_X:
            return ctx.grid[0];
        case aisa::SR_NCTAID_Y:
            return ctx.grid[1];
        case aisa::SR_NCTAID_Z:
            return ctx.grid[2];
        case aisa::SR_GRIDID:
            return ctx.workgroup;
        case aisa::SR_CLOCK_LO:
            return static_cast<uint32_t>(ctx.instructions);
        case aisa::SR_CLOCK_HI:
            return static_cast<uint32_t>(ctx.instructions >> 32);
        case aisa::SR_LANEMASK:
            return w.active;
        case aisa::SR_VMCNT:
            return static_cast<uint32_t>(ctx.instructions);
        default:
            return 0;  // unset special registers read 0 (documented)
    }
}

bool RefBackendImpl::read_mem(Ctx& ctx, const Warp& w, uint32_t pc,
                              const aisa::Instr& i, uint32_t lane,
                              uint64_t addr, size_t width, uint32_t* out) {
    if (width != 0 && addr % width != 0) {
        return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                     "misaligned load at " + to_hex(addr) + " width " +
                         std::to_string(width));
    }
    uint8_t buf[16] = {0};
    std::string err;
    if (!ctx.memory->check_protected_access(
            addr, width, false, ctx.protected_operation, &err)) {
        return fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
    }
    if (!ctx.memory->read(addr, buf, width, &err)) {
        return fault(ctx, w, pc, FaultCode::PageFault, lane, err);
    }
    if (width == 1) {
        out[0] = mem_signed(i.typ)
                     ? static_cast<uint32_t>(static_cast<int32_t>(
                           static_cast<int8_t>(buf[0])))
                     : buf[0];
    } else if (width == 2) {
        uint16_t v = 0;
        std::memcpy(&v, buf, 2);
        out[0] = mem_signed(i.typ)
                     ? static_cast<uint32_t>(
                           static_cast<int32_t>(static_cast<int16_t>(v)))
                     : v;
    } else if (width == 4) {
        uint32_t v = 0;
        std::memcpy(&v, buf, 4);
        out[0] = v;
    } else if (width == 8) {
        std::memcpy(out, buf, 8);
    } else {
        std::memcpy(out, buf, 16);
    }
    return true;
}

bool RefBackendImpl::write_mem(Ctx& ctx, const Warp& w, uint32_t pc,
                               const aisa::Instr& i, uint32_t lane,
                               uint64_t addr, size_t width,
                               const uint32_t* value) {
    if (width != 0 && addr % width != 0) {
        return fault(ctx, w, pc, FaultCode::MisalignedAccess, lane,
                     "misaligned store at " + to_hex(addr) + " width " +
                         std::to_string(width));
    }
    uint8_t buf[16] = {0};
    const size_t nwords = width <= 4 ? 1 : (width == 8 ? 2 : 4);
    for (size_t n = 0; n < nwords; ++n) std::memcpy(buf + 4 * n, &value[n], 4);
    std::string err;
    if (!ctx.memory->check_protected_access(
            addr, width, true, ctx.protected_operation, &err)) {
        return fault(ctx, w, pc, FaultCode::ProtectedMemory, lane, err);
    }
    if (!ctx.memory->write(addr, buf, width, &err)) {
        return fault(ctx, w, pc, FaultCode::PageFault, lane, err);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Workgroup execution
// ---------------------------------------------------------------------------

bool RefBackendImpl::run_workgroup(Ctx& ctx, uint32_t wg_index) {
    ctx.workgroup = wg_index;
    ctx.lanes = ctx.kernel->lanes == 64 ? 64u : 32u;
    const uint32_t full_gprs = ctx.kernel->num_gprs <= 32 ? 32u :
        (ctx.kernel->num_gprs <= 64 ? 64u : 128u);
    ctx.gprs = full_gprs;
    ctx.num_warps = (ctx.total_threads + ctx.lanes - 1) / ctx.lanes;
    ctx.smem.assign(ctx.kernel->smem_bytes ? ctx.kernel->smem_bytes : 32768, 0);

    std::vector<Warp> warps(ctx.num_warps);
    uint32_t live = 0;
    for (uint32_t wi = 0; wi < ctx.num_warps; ++wi) {
        Warp& w = warps[wi];
        w.warp_index = wi;
        w.lanes = ctx.lanes;
        w.gprs = ctx.gprs;
        w.pc = static_cast<int>(ctx.kernel->entry_pc / 8);
        const uint64_t fullmask = w.lanes >= 64 ? ~0ull : 0xFFFFFFFFull;
        for (uint32_t p = 0; p < aisa::NUM_PREDICATES; ++p)
            w.p[p] = fullmask;  // all predicates start true
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            const uint32_t tid = wi * w.lanes + lane;
            if (tid < ctx.total_threads) w.active |= (1ull << lane);
        }
        if (w.active) ++live;
    }

    uint32_t barrier_arrived = 0;
    uint32_t rr = 0;
    const size_t code_size = ctx.kernel->code.size();

    while (live > 0) {
        if (live > 0 && barrier_arrived == live) {
            for (auto& w : warps)
                if (w.active) w.at_barrier = false;
            barrier_arrived = 0;
        }
        bool progressed = false;
        for (uint32_t n = 0; n < ctx.num_warps; ++n) {
            const uint32_t wi = (rr + n) % ctx.num_warps;
            Warp& w = warps[wi];
            if (w.active == 0 || w.at_barrier) continue;
            if (w.pc < 0 || static_cast<size_t>(w.pc) >= code_size) {
                return fault(ctx, w, static_cast<uint32_t>(w.pc * 8),
                             FaultCode::IllegalInstruction, 0,
                             "PC out of range");
            }
            const uint32_t pc = static_cast<uint32_t>(w.pc * 8);
            ++ctx.instructions;
            if (ctx.instructions > ctx.kernel->max_instructions)
                return fault(ctx, w, pc, FaultCode::WatchdogTimeout, 0,
                             "instruction budget exceeded");
            if (!execute(ctx, w)) return false;
            progressed = true;
            rr = (wi + 1) % ctx.num_warps;
            if (w.active == 0) {
                --live;
                if (w.at_barrier) {
                    w.at_barrier = false;
                    --barrier_arrived;
                }
            } else if (w.at_barrier) {
                ++barrier_arrived;
            }
            break;
        }
        if (!progressed) {
            if (live == 0) break;
            if (barrier_arrived == live) continue;  // released at loop top
            return fault(ctx, warps[0], 0, FaultCode::BarrierDeadlock, 0,
                         "workgroup deadlocked: no warp can make progress");
        }
    }
    return true;
}

bool RefBackendImpl::execute(Ctx& ctx, Warp& w) {
    const uint32_t index = static_cast<uint32_t>(w.pc);
    const uint32_t pc = index * 8;
    const uint64_t raw_word = ctx.kernel->code[index];
    if (((raw_word >> 60) & 0xF) == 7 && ((raw_word >> 54) & 0x3F) == 0x3F) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "v2-L 128-bit instruction is unsupported by RefBackend");
    }
    const aisa::Instr instr = aisa::Instr::decode(raw_word);
    uint64_t mask = w.active;
    if (instr.pe) {
        const uint64_t fullmask = w.lanes >= 64 ? ~0ull : 0xFFFFFFFFull;
        const uint64_t pm = w.p[instr.pred] ^ (instr.pi ? fullmask : 0ull);
        mask &= pm;
    }
    w.pc += 1;

    switch (instr.cls) {
        case aisa::CLS_ALU:
            return step_alu(ctx, w, instr, mask, pc);
        case aisa::CLS_FP:
            return step_fp(ctx, w, instr, mask, pc);
        case aisa::CLS_MMA:
            return step_mma(ctx, w, instr, mask, pc);
        case aisa::CLS_MEM:
            return step_mem(ctx, w, instr, mask, pc);
        case aisa::CLS_TEX:
            return step_tex(ctx, w, instr, mask, pc);
        case aisa::CLS_CTRL:
            return step_ctrl(ctx, w, instr, mask, pc);
        case aisa::CLS_MISC:
            return step_misc(ctx, w, instr, mask, pc);
        case aisa::CLS_SYS:
            return step_sys(ctx, w, instr, mask, pc);
        default:
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "unsupported instruction class " +
                             std::to_string(instr.cls) + ": " +
                             instr.disasm(pc));
    }
}

// ---------------------------------------------------------------------------
// ALU
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_alu(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    const bool imm = i.imm_form();
    const bool uns = (i.typ & 1) != 0;
    auto src_b = [&](uint32_t lane) -> uint32_t {
        return imm ? static_cast<uint32_t>(i.simm18()) : w.r[i.rb][lane];
    };
    auto src_a = [&](uint32_t lane) -> uint32_t { return w.r[i.ra][lane]; };

    if (op >= aisa::alu::SETP_EQ && op <= aisa::alu::SETP_GE) {
        uint64_t result = 0;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(w.active & (1ull << lane))) continue;
            const uint32_t a = src_a(lane), b = src_b(lane);
            bool c = false;
            switch (op) {
                case aisa::alu::SETP_EQ:
                    c = a == b;
                    break;
                case aisa::alu::SETP_NE:
                    c = a != b;
                    break;
                case aisa::alu::SETP_LT:
                    c = uns ? (a < b)
                            : (static_cast<int32_t>(a) <
                               static_cast<int32_t>(b));
                    break;
                case aisa::alu::SETP_LE:
                    c = uns ? (a <= b)
                            : (static_cast<int32_t>(a) <=
                               static_cast<int32_t>(b));
                    break;
                case aisa::alu::SETP_GT:
                    c = uns ? (a > b)
                            : (static_cast<int32_t>(a) >
                               static_cast<int32_t>(b));
                    break;
                case aisa::alu::SETP_GE:
                    c = uns ? (a >= b)
                            : (static_cast<int32_t>(a) >=
                               static_cast<int32_t>(b));
                    break;
            }
            if (c) result |= (1ull << lane);
        }
        const uint64_t keep = w.p[i.rd] & ~w.active;
        w.p[i.rd] = keep | (result & w.active);
        return true;
    }

    if (op == aisa::alu::IMAD_WIDE) {
        if ((i.rd & 1) || (i.rc & 1))
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "IMAD.WIDE requires even register pairs");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const int64_t a = static_cast<int32_t>(src_a(lane));
            const int64_t b = static_cast<int32_t>(src_b(lane));
            const uint64_t c =
                (static_cast<uint64_t>(w.r[i.rc + 1][lane]) << 32) |
                w.r[i.rc][lane];
            const uint64_t res = static_cast<uint64_t>(a * b) + c;
            w.r[i.rd][lane] = static_cast<uint32_t>(res);
            w.r[i.rd + 1][lane] = static_cast<uint32_t>(res >> 32);
        }
        return true;
    }

    if (op == aisa::alu::IADD64 || op == aisa::alu::ISUB64) {
        if ((i.rd & 1) || (i.ra & 1) || (i.rb & 1))
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "64-bit ALU requires even register pairs");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a =
                (static_cast<uint64_t>(w.r[i.ra + 1][lane]) << 32) |
                w.r[i.ra][lane];
            const uint64_t b =
                (static_cast<uint64_t>(w.r[i.rb + 1][lane]) << 32) |
                w.r[i.rb][lane];
            const uint64_t res = op == aisa::alu::IADD64 ? a + b : a - b;
            w.r[i.rd][lane] = static_cast<uint32_t>(res);
            w.r[i.rd + 1][lane] = static_cast<uint32_t>(res >> 32);
        }
        return true;
    }

    if (op == aisa::alu::SETP_EQ64) {
        if ((i.ra & 1) || (i.rb & 1))
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "SETP.EQ64 requires even register pairs");
        uint64_t result = 0;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(w.active & (1ull << lane))) continue;
            const bool eq = w.r[i.ra][lane] == w.r[i.rb][lane] &&
                            w.r[i.ra + 1][lane] == w.r[i.rb + 1][lane];
            if (eq) result |= (1ull << lane);
        }
        w.p[i.rd] = (w.p[i.rd] & ~w.active) | (result & w.active);
        return true;
    }

    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(mask & (1ull << lane))) continue;
        const uint32_t a = src_a(lane), b = src_b(lane);
        uint32_t res = 0;
        switch (op) {
            case aisa::alu::IADD:
                res = a + b;
                break;
            case aisa::alu::ISUB:
                res = a - b;
                break;
            case aisa::alu::IMUL:
                res = a * b;
                break;
            case aisa::alu::IMAD:
                res = a * b + w.r[i.rc][lane];
                break;
            case aisa::alu::AND:
                res = a & b;
                break;
            case aisa::alu::OR:
                res = a | b;
                break;
            case aisa::alu::XOR:
                res = a ^ b;
                break;
            case aisa::alu::SHL:
                res = a << (b & 31);
                break;
            case aisa::alu::SHR:
                res = a >> (b & 31);
                break;
            case aisa::alu::SAR:
                res = static_cast<uint32_t>(static_cast<int32_t>(a) >>
                                            (b & 31));
                break;
            case aisa::alu::MIN:
                res = uns ? std::min(a, b)
                          : static_cast<uint32_t>(
                                std::min(static_cast<int32_t>(a),
                                         static_cast<int32_t>(b)));
                break;
            case aisa::alu::MAX:
                res = uns ? std::max(a, b)
                          : static_cast<uint32_t>(
                                std::max(static_cast<int32_t>(a),
                                         static_cast<int32_t>(b)));
                break;
            case aisa::alu::IABS: {
                const int32_t v = static_cast<int32_t>(a);
                res = v == std::numeric_limits<int32_t>::lowest()
                          ? static_cast<uint32_t>(v)
                          : static_cast<uint32_t>(v < 0 ? -v : v);
                break;
            }
            case aisa::alu::POPC:
                res = static_cast<uint32_t>(__builtin_popcount(a));
                break;
            case aisa::alu::CLZ:
                res = a == 0 ? 32u
                             : static_cast<uint32_t>(__builtin_clz(a));
                break;
            case aisa::alu::BREV: {
                res = 0;
                for (int bbit = 0; bbit < 32; ++bbit)
                    if (a & (1u << bbit)) res |= 1u << (31 - bbit);
                break;
            }
            case aisa::alu::NOT:
                res = ~a;
                break;
            case aisa::alu::BMSK:
                res = (a & 31) == 0 ? 0 : ((1u << (a & 31)) - 1);
                break;
            case aisa::alu::NOP:
                return true;
            default:
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "unsupported ALU opcode " + std::to_string(op) +
                                 ": " + i.disasm(pc));
        }
        w.r[i.rd][lane] = res;
    }
    return true;
}

// ---------------------------------------------------------------------------
// FP
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_fp(Ctx& ctx, Warp& w, const aisa::Instr& i,
                             uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    const bool predicate_writer =
        op >= aisa::fp::FSETP_LT && op <= aisa::fp::FSETP_GE;
    const bool sel = op == aisa::fp::FSEL;

    auto a_bits = [&](uint32_t lane) {
        return apply_fp_mods(w.r[i.ra][lane], i.abs_a, i.neg_a);
    };
    auto b_bits = [&](uint32_t lane) {
        return apply_fp_mods(w.r[i.rb][lane], i.abs_b, i.neg_b);
    };

    if (predicate_writer) {
        uint64_t result = 0;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(w.active & (1ull << lane))) continue;
            const float a = as_float(a_bits(lane));
            const float b = as_float(b_bits(lane));
            bool c = false;
            switch (op) {
                case aisa::fp::FSETP_LT:
                    c = a < b;
                    break;
                case aisa::fp::FSETP_LE:
                    c = a <= b;
                    break;
                case aisa::fp::FSETP_GT:
                    c = a > b;
                    break;
                case aisa::fp::FSETP_EQ:
                    c = a == b;
                    break;
                case aisa::fp::FSETP_NE:
                    c = !(a == b);
                    break;
                case aisa::fp::FSETP_GE:
                    c = a >= b;
                    break;
            }
            if (c) result |= (1ull << lane);
        }
        w.p[i.rd] = (w.p[i.rd] & ~w.active) | (result & w.active);
        return true;
    }

    if (sel) {
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const bool take_a = ((w.p[i.pred] >> lane) & 1) != 0;
            w.r[i.rd][lane] = take_a ? w.r[i.ra][lane] : w.r[i.rb][lane];
        }
        return true;
    }

    for (uint32_t lane = 0; lane < w.lanes; ++lane) {
        if (!(mask & (1ull << lane))) continue;
        const float a = as_float(a_bits(lane));
        const float b = as_float(b_bits(lane));
        uint32_t res = 0;
        switch (op) {
            case aisa::fp::FADD:
                res = as_bits(a + b);
                break;
            case aisa::fp::FSUB:
                res = as_bits(a - b);
                break;
            case aisa::fp::FMUL:
                res = as_bits(a * b);
                break;
            case aisa::fp::FFMA:
                res = as_bits(std::fma(a, b, as_float(w.r[i.rc][lane])));
                break;
            case aisa::fp::FMIN:
                if (std::isnan(a))
                    res = as_bits(b);
                else if (std::isnan(b))
                    res = as_bits(a);
                else if (a == b)
                    res = as_bits(std::signbit(a) ? a : b);
                else
                    res = as_bits(std::min(a, b));
                break;
            case aisa::fp::FMAX:
                if (std::isnan(a))
                    res = as_bits(b);
                else if (std::isnan(b))
                    res = as_bits(a);
                else if (a == b)
                    res = as_bits(std::signbit(a) ? b : a);
                else
                    res = as_bits(std::max(a, b));
                break;
            case aisa::fp::FDIV:
                res = as_bits(a / b);
                break;
            case aisa::fp::FSQRT:
                res = as_bits(std::sqrt(a));
                break;
            case aisa::fp::FRCP:
                res = as_bits(1.0f / a);
                break;
            case aisa::fp::FRSQ:
                res = as_bits(1.0f / std::sqrt(a));
                break;
            case aisa::fp::FABS:
                res = as_bits(a) & 0x7FFFFFFFu;
                break;
            case aisa::fp::FNEG:
                res = as_bits(a) ^ 0x80000000u;
                break;
            case aisa::fp::F2F_F16:
                res = f32_to_f16_bits(a);
                break;
            case aisa::fp::F2F_F32:
                res = f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.ra][lane] & 0xFFFFu));
                break;
            case aisa::fp::FADD_F16: {
                const float ha = as_float(f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.ra][lane] & 0xFFFFu)));
                const float hb = as_float(f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.rb][lane] & 0xFFFFu)));
                res = f32_to_f16_bits(ha + hb);
                break;
            }
            case aisa::fp::FMUL_F16: {
                const float ha = as_float(f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.ra][lane] & 0xFFFFu)));
                const float hb = as_float(f16_to_f32_bits(
                    static_cast<uint16_t>(w.r[i.rb][lane] & 0xFFFFu)));
                res = f32_to_f16_bits(ha * hb);
                break;
            }
            case aisa::fp::F2I_S32:
                res = static_cast<uint32_t>(sat_s32(a));
                break;
            case aisa::fp::F2I_U32:
                res = sat_u32(a);
                break;
            case aisa::fp::I2F_S32:
                res = as_bits(static_cast<float>(
                    static_cast<int32_t>(w.r[i.ra][lane])));
                break;
            case aisa::fp::I2F_U32:
                res = as_bits(static_cast<float>(w.r[i.ra][lane]));
                break;
            default:
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, lane,
                             "unsupported FP opcode " + std::to_string(op) +
                                 ": " + i.disasm(pc));
        }
        w.r[i.rd][lane] = res;
    }
    return true;
}


// ---------------------------------------------------------------------------
// CTRL
// ---------------------------------------------------------------------------

bool RefBackendImpl::add_waiters(Ctx& ctx, Warp& w, uint64_t lanes,
                                 uint32_t pc) {
    if (w.mask_stack.empty())
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "region boundary without an open mask-stack entry");
    MaskEntry& entry = w.mask_stack.back();
    if (entry.wait & lanes)
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                     "a lane reached the region boundary more than once");
    entry.wait |= lanes;
    return true;
}

bool RefBackendImpl::path_done(Ctx& ctx, Warp& w) {
    while (true) {
        if (w.mask_stack.empty()) {
            w.active = 0;
            return true;
        }
        MaskEntry& entry = w.mask_stack.back();
        while (!entry.pending.empty()) {
            auto cont = entry.pending.back();
            entry.pending.pop_back();
            const uint32_t m = cont.first & ~w.exited;
            if (m) {
                w.active = m;
                w.pc = cont.second;
                return true;
            }
        }
        const uint64_t reconv = entry.saved & ~w.exited;
        if (reconv & ~entry.wait)
            return fault(ctx, w, static_cast<uint32_t>(entry.reconv * 8),
                         FaultCode::IllegalInstruction, 0,
                         "unbalanced mask stack: lanes of the region never "
                         "reached its BSYNC");
        const int target = entry.reconv + 1;
        w.mask_stack.pop_back();
        w.active = reconv;
        if (!reconv) continue;
        if (target < 0 ||
            static_cast<size_t>(target) >= ctx.kernel->code.size())
            return fault(ctx, w, static_cast<uint32_t>(target * 8),
                         FaultCode::IllegalInstruction, 0,
                         "reconvergence target out of range");
        w.pc = target;
        return true;
    }
}

bool RefBackendImpl::step_ctrl(Ctx& ctx, Warp& w, const aisa::Instr& i,
                               uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    switch (op) {
        case aisa::ctrl::BRA:
        case aisa::ctrl::BRA_P: {
            // Honour PE: a BRA.P word with PE=0 (legacy/raw encoding) is an
            // unconditional branch, matching the reference emulator.  Builder-
            // emitted BRA.P always sets PE=1; ignore PI in the PE=0 case.
            const uint64_t take =
                (op == aisa::ctrl::BRA || !i.pe)
                    ? (mask & w.active)
                    : ((w.p[i.pred] ^ (i.pi ? (w.lanes >= 64 ? ~0ull : 0xFFFFFFFFull) : 0ull)) & w.active);
            if (take == w.active) {
                const int32_t target = w.pc + i.simm18();
                if (target < 0 ||
                    static_cast<size_t>(target) >= ctx.kernel->code.size())
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "branch target out of range");
                w.pc = target;
                return true;
            }
            if (take == 0) return true;  // fall through
            if (w.mask_stack.empty())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "divergent branch without an enclosing "
                             "BSSY/BSYNC region");
            MaskEntry& entry = w.mask_stack.back();
            entry.pending.push_back({w.active & ~take, w.pc});
            w.active = take;
            const int32_t target = w.pc + i.simm18();
            if (target < 0 ||
                static_cast<size_t>(target) >= ctx.kernel->code.size())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "branch target out of range");
            w.pc = target;
            return true;
        }
        case aisa::ctrl::EXIT:
        case aisa::ctrl::KILL: {
            if (op == aisa::ctrl::EXIT) {
                for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                    if (!(mask & (1ull << lane))) continue;
                    const uint32_t code = i.rd ? w.r[i.rd][lane] : 0;
                    if (w.exit_code == 0) w.exit_code = code;
                }
            }
            w.exited |= mask;
            w.active &= ~mask;
            if (w.active == 0) return path_done(ctx, w);
            return true;
        }
        case aisa::ctrl::BSSY: {
            if (i.pe)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSSY must be executed by the whole warp");
            if (w.mask_stack.size() >= kMaxMaskStackDepth)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "mask-stack overflow: depth 8 exceeded at BSSY");
            const int target = w.pc + i.simm18();
            if (target < 0 ||
                static_cast<size_t>(target) >= ctx.kernel->code.size())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSSY target out of range");
            const aisa::Instr t = aisa::Instr::decode(
                ctx.kernel->code[static_cast<size_t>(target)]);
            if (t.cls != aisa::CLS_CTRL || t.op_base() != aisa::ctrl::BSYNC)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSSY target is not a BSYNC instruction");
            MaskEntry entry;
            entry.reconv = target;
            entry.saved = w.active;
            w.mask_stack.push_back(entry);
            return true;
        }
        case aisa::ctrl::BSYNC: {
            if (i.pe)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSYNC must be executed by the whole warp");
            if (w.mask_stack.empty())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "mask-stack underflow: BSYNC without a BSSY");
            if (w.mask_stack.back().reconv != w.pc - 1)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BSYNC does not match the innermost region's "
                             "reconvergence target");
            if (!add_waiters(ctx, w, w.active, pc)) return false;
            w.active = 0;
            return path_done(ctx, w);
        }
        case aisa::ctrl::PBREAK: {
            if (w.mask_stack.empty())
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "PBREAK outside a BSSY/BSYNC region");
            if (mask == 0) return true;
            if (!add_waiters(ctx, w, mask, pc)) return false;
            w.active &= ~mask;
            if (w.active == 0) return path_done(ctx, w);
            return true;
        }
        case aisa::ctrl::BAR_SYNC:
            for (const MaskEntry& entry : w.mask_stack)
                if (entry.wait || !entry.pending.empty())
                    return fault(ctx, w, pc, FaultCode::BarrierDeadlock, 0,
                                 "BAR.SYNC reached by a divergent warp; "
                                 "reconverge at BSYNC first");
            w.at_barrier = true;
            return true;
        case aisa::ctrl::BAR_ARRIVE:
            return true;
        case aisa::ctrl::MEMBAR:
            return true;  // single-threaded interpreter: always consistent
        case aisa::ctrl::NOP:
        case aisa::ctrl::YIELD:
            return true;
        case aisa::ctrl::TRAP:
            return fault(ctx, w, pc, FaultCode::Trap, 0, "TRAP instruction");
        default:
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "unsupported CTRL opcode " + std::to_string(op) +
                             ": " + i.disasm(pc));
    }
}

// ---------------------------------------------------------------------------
// MISC
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_misc(Ctx& ctx, Warp& w, const aisa::Instr& i,
                               uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    switch (op) {
        case aisa::misc::MOV: {
            if (i.imm_form()) {
                for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                    if (!(mask & (1ull << lane))) continue;
                    w.r[i.rd][lane] = static_cast<uint32_t>(i.simm18());
                }
            } else {
                for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                    if (!(mask & (1ull << lane))) continue;
                    w.r[i.rd][lane] =
                        i.ra_uni ? w.ur[i.ra] : w.r[i.ra][lane];
                }
            }
            return true;
        }
        case aisa::misc::MOV_U:
            w.ur[i.rd] = i.imm_form() ? static_cast<uint32_t>(i.simm18())
                                      : w.ur[i.ra];
            return true;
        case aisa::misc::R2P: {
            const uint64_t keep = ~mask;
            uint64_t bits = w.p[i.rd] & keep;
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                if (w.r[i.ra][lane] & 1u) bits |= (1ull << lane);
            }
            w.p[i.rd] = bits;
            return true;
        }
        case aisa::misc::P2R:
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                w.r[i.rd][lane] =
                    (w.p[i.pred] >> lane) & 1u;
            }
            return true;
        case aisa::misc::S2UR:
            w.ur[i.rd] = special_reg(ctx, w, i.imm18, 0);
            return true;
        case aisa::misc::S2R:
        case aisa::misc::S2R64: {
            const uint32_t sr = i.imm18;
            if (op == aisa::misc::S2R64) {
                if ((i.rd & 1) != 0)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "S2R.64 destination must be an even pair");
                for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                    if (!(mask & (1ull << lane))) continue;
                    const uint64_t v = sr == aisa::SR_CLOCK_LO
                                           ? ctx.instructions
                                           : special_reg(ctx, w, sr, lane);
                    w.r[i.rd][lane] = static_cast<uint32_t>(v);
                    w.r[i.rd + 1][lane] = static_cast<uint32_t>(v >> 32);
                }
                return true;
            }
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                w.r[i.rd][lane] = special_reg(ctx, w, sr, lane);
            }
            return true;
        }
        case aisa::misc::VOTE_ALL:
        case aisa::misc::VOTE_ANY:
        case aisa::misc::VOTE_BALLOT: {
            // Warp-wide votes operate on the current active/path mask.  VOTE
            // writes predicate/register results for active lanes and leaves
            // inactive lanes untouched (matching the reference emulator).
            uint64_t ballot = 0;
            bool all_true = true, any_true = false;
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(w.active & (1ull << lane))) continue;
                const bool bit = ((w.p[i.pred] >> lane) & 1u) != 0;
                if (bit) {
                    ballot |= (1ull << lane);
                    any_true = true;
                } else {
                    all_true = false;
                }
            }
            if (op == aisa::misc::VOTE_BALLOT) {
                if (i.rd != 0) {
                    for (uint32_t lane = 0; lane < w.lanes; ++lane)
                        if (w.active & (1ull << lane))
                            w.r[i.rd][lane] = ballot;
                }
            } else {
                const bool res = op == aisa::misc::VOTE_ALL ? all_true
                                                            : any_true;
                const uint64_t keep = w.p[i.rd] & ~w.active;
                w.p[i.rd] = keep | (res ? w.active : 0ull);
            }
            return true;
        }
        case aisa::misc::SHFL_IDX:
        case aisa::misc::SHFL_UP:
        case aisa::misc::SHFL_DOWN:
        case aisa::misc::SHFL_XOR: {
            if (i.ra_uni && i.ra > 15)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "SHFL uniform register out of range");
            if (!i.imm_form() && i.rb_uni && i.rb > 15)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "SHFL uniform register out of range");
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                const uint32_t own = i.ra_uni ? w.ur[i.ra]
                                              : w.r[i.ra][lane];
                const uint32_t amount =
                    (i.imm_form()
                         ? static_cast<uint32_t>(i.simm18())
                         : (i.rb_uni ? w.ur[i.rb] : w.r[i.rb][lane])) &
                    (w.lanes - 1u);
                int src = static_cast<int>(lane);
                if (op == aisa::misc::SHFL_IDX)
                    src = static_cast<int>(amount);
                else if (op == aisa::misc::SHFL_UP)
                    src = static_cast<int>(lane) - static_cast<int>(amount);
                else if (op == aisa::misc::SHFL_DOWN)
                    src = static_cast<int>(lane) + static_cast<int>(amount);
                else
                    src = static_cast<int>(lane ^ amount);
                uint32_t value = own;
                if (src >= 0 && src < static_cast<int>(w.lanes) &&
                    (w.active & (1ull << static_cast<uint32_t>(src)))) {
                    value = i.ra_uni ? w.ur[i.ra]
                                     : w.r[i.ra][static_cast<uint32_t>(src)];
                }
                if (i.rd != 0) w.r[i.rd][lane] = value;
            }
            return true;
        }
        case aisa::misc::BALLOT_SYNC: {
            if (i.imm_form() || i.pe || i.sat || i.typ || i.abs_a ||
                i.neg_a || i.abs_b || i.neg_b || i.rd_uni || i.imm18)
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "BALLOT.SYNC reserved field or operand is "
                             "non-zero");
            for (const MaskEntry& e : w.mask_stack)
                if (!e.pending.empty() || e.wait != 0)
                    return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                                 "BALLOT.SYNC requires convergent execution; "
                                 "the warp is diverged (reconverge at BSYNC "
                                 "first)");
            uint64_t ballot = 0;
            for (uint32_t lane = 0; lane < w.lanes; ++lane)
                if ((w.active & (1ull << lane)) &&
                    ((w.p[i.pred] >> lane) & 1u))
                    ballot |= (1ull << lane);
            if (i.rd != 0)
                for (uint32_t lane = 0; lane < w.lanes; ++lane)
                    if (w.active & (1ull << lane))
                        w.r[i.rd][lane] = ballot;
            return true;
        }
        case aisa::misc::MATCH_ANY: {
            if (i.imm_form() || i.pe || i.sat || i.typ || i.abs_a ||
                i.neg_a || i.abs_b || i.neg_b || i.rd_uni || i.imm18 ||
                (i.ra_uni && i.ra > 15))
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "MATCH.ANY reserved field or operand is "
                             "non-zero");
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(w.active & (1ull << lane))) continue;
                const uint32_t mine = i.ra_uni ? w.ur[i.ra]
                                               : w.r[i.ra][lane];
                uint64_t group = 0;
                for (uint32_t other = 0; other < w.lanes; ++other) {
                    if (!(w.active & (1ull << other))) continue;
                    const uint32_t theirs = i.ra_uni
                                                ? w.ur[i.ra]
                                                : w.r[i.ra][other];
                    if (theirs == mine) group |= (1ull << other);
                }
                if (i.rd != 0) w.r[i.rd][lane] = group;
            }
            return true;
        }
        case aisa::misc::REDUX: {
            if (i.imm_form() || i.pe || i.sat || i.typ || i.abs_a ||
                i.neg_a || i.abs_b || i.neg_b || !i.rd_uni || i.rd > 15 ||
                (i.imm18 >> 3) != 0 || (i.imm18 & 7u) > 5 ||
                (i.ra_uni && i.ra > 15))
                return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                             "REDUX reserved field or selector is invalid");
            const uint8_t sel = static_cast<uint8_t>(i.imm18 & 7u);
            std::vector<uint32_t> values;
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(w.active & (1ull << lane))) continue;
                values.push_back(i.ra_uni ? w.ur[i.ra] : w.r[i.ra][lane]);
            }
            uint32_t result = 0;
            if (!values.empty()) {
                if (sel == aisa::redux::ADD) {
                    for (uint32_t v : values) result += v;
                } else if (sel == aisa::redux::MIN) {
                    int32_t best = static_cast<int32_t>(values[0]);
                    for (uint32_t v : values)
                        best = std::min(best, static_cast<int32_t>(v));
                    result = static_cast<uint32_t>(best);
                } else if (sel == aisa::redux::MAX) {
                    int32_t best = static_cast<int32_t>(values[0]);
                    for (uint32_t v : values)
                        best = std::max(best, static_cast<int32_t>(v));
                    result = static_cast<uint32_t>(best);
                } else if (sel == aisa::redux::AND) {
                    result = ~0u;
                    for (uint32_t v : values) result &= v;
                } else if (sel == aisa::redux::OR) {
                    result = 0;
                    for (uint32_t v : values) result |= v;
                } else {
                    result = 0;
                    for (uint32_t v : values) result ^= v;
                }
            }
            if (i.rd != 0) w.ur[i.rd] = result;
            return true;
        }
        default:
            return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0,
                         "unsupported MISC opcode " + std::to_string(op) +
                             ": " + i.disasm(pc));
    }
}

// ---------------------------------------------------------------------------
// Class-7 (SYS) AISA v2-C 64-bit integer ALU slice (docs/16 §9.9)
// ---------------------------------------------------------------------------

bool RefBackendImpl::step_sys(Ctx& ctx, Warp& w, const aisa::Instr& i,
                              uint64_t mask, uint32_t pc) {
    const uint8_t op = i.op_base();
    auto illegal = [&](const char* what) {
        return fault(ctx, w, pc, FaultCode::IllegalInstruction, 0, what);
    };
    auto read_reg = [&](uint32_t lane, int idx, bool uni) -> uint32_t {
        if (uni) return (idx >= 0 && idx < aisa::NUM_UNIFORM_REGS)
                            ? w.ur[idx]
                            : 0u;
        if (idx < 0 || idx >= static_cast<int>(w.gprs)) return 0u;
        return idx == 0 ? 0u : w.r[idx][lane];
    };
    auto write_reg = [&](uint32_t lane, int idx, bool uni, uint32_t v) {
        if (uni) {
            if (idx > 0 && idx < aisa::NUM_UNIFORM_REGS) w.ur[idx] = v;
            return;
        }
        if (idx > 0 && idx < static_cast<int>(w.gprs)) w.r[idx][lane] = v;
    };
    auto read_pair = [&](uint32_t lane, int idx, bool uni) -> uint64_t {
        const uint32_t lo = read_reg(lane, idx, uni);
        const uint32_t hi = read_reg(lane, idx + 1, uni);
        return (static_cast<uint64_t>(hi) << 32) | lo;
    };
    auto write_pair = [&](uint32_t lane, int idx, uint64_t v) {
        write_reg(lane, idx, false, static_cast<uint32_t>(v));
        write_reg(lane, idx + 1, false, static_cast<uint32_t>(v >> 32));
    };
    auto pair_ok = [&](int idx, bool uni) {
        if ((idx & 1) != 0) return false;
        if (uni) return idx <= 14;
        return idx <= 30;
    };
    auto scalar_ok = [&](int idx, bool uni) { return !uni || idx <= 15; };

    auto divrem64 = [](uint64_t a, uint64_t b, bool is_signed,
                       uint64_t* q, uint64_t* r) {
        if (!is_signed) {
            if (b == 0) {
                *q = ~uint64_t{0};
                *r = a;
            } else {
                *q = a / b;
                *r = a % b;
            }
            return;
        }
        const int64_t sa = static_cast<int64_t>(a);
        const int64_t sb = static_cast<int64_t>(b);
        constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
        if (sb == 0) {
            *q = ~uint64_t{0};
            *r = a;
        } else if (sa == kMin && sb == -1) {
            *q = static_cast<uint64_t>(kMin);
            *r = 0;
        } else {
            *q = static_cast<uint64_t>(sa / sb);
            *r = static_cast<uint64_t>(sa % sb);
        }
    };

    const bool imm_form = i.imm_form();
    if (imm_form && !(op >= aisa::sys::AND64 && op <= aisa::sys::SAR64))
        return illegal("class-7 immediate-form bit is reserved");
    if (op != aisa::sys::LEA64 && op != aisa::sys::WIDE64 &&
        !(op >= aisa::sys::AND64 && op <= aisa::sys::MOV64))
        return illegal("unsupported SYS opcode in RefBackend");

    if (op == aisa::sys::LEA64) {
        if (i.rd_uni || i.sat || i.typ != 0 || i.abs_a || i.neg_a ||
            i.abs_b || i.neg_b || !pair_ok(i.rd, false) ||
            !pair_ok(i.ra, i.ra_uni) || !scalar_ok(i.rb, i.rb_uni))
            return illegal("reserved LEA.64 field or register pair");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t base = read_pair(lane, i.ra, i.ra_uni);
            const uint32_t index = read_reg(lane, i.rb, i.rb_uni);
            write_pair(lane, i.rd, base + index);
        }
        return true;
    }

    if (i.rd_uni || i.sat || i.abs_a || i.neg_a || i.abs_b || i.neg_b)
        return illegal("reserved SYS 64-bit ALU field is non-zero");

    if (op == aisa::sys::WIDE64) {
        if (imm_form) return illegal("WIDE64 immediate-form bit is reserved");
        if (i.typ > 1) return illegal("WIDE64 typ[2:1] is reserved");
        const uint8_t kind = static_cast<uint8_t>(i.rc & 0x0F);
        const bool imm_sel = (i.rc & aisa::sys::WIDE_IMM_BIT) != 0;
        if (kind > aisa::sys::WIDE_MAX)
            return illegal("WIDE64 selector is reserved");
        if (imm_sel) {
            if (i.rb != 0 || i.rb_uni)
                return illegal("WIDE64 immediate form requires rb = 0");
        } else {
            if (i.imm18 != 0)
                return illegal("reserved WIDE64 imm18 field is non-zero");
            if (!pair_ok(i.rb, i.rb_uni))
                return illegal("WIDE64 rb register pair is invalid");
        }
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni))
            return illegal("WIDE64 register pair is invalid");
        const bool uns = (i.typ & 1) != 0;
        const uint64_t imm_b =
            static_cast<uint64_t>(static_cast<int64_t>(i.simm18()));
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
            const uint64_t b =
                imm_sel ? imm_b : read_pair(lane, i.rb, i.rb_uni);
            uint64_t v = 0;
            if (kind == aisa::sys::WIDE_MUL) {
                v = a * b;
            } else if (kind == aisa::sys::WIDE_DIV) {
                uint64_t q = 0, r = 0;
                divrem64(a, b, !uns, &q, &r);
                v = q;
            } else if (kind == aisa::sys::WIDE_REM) {
                uint64_t q = 0, r = 0;
                divrem64(a, b, !uns, &q, &r);
                v = r;
            } else if (kind == aisa::sys::WIDE_MIN) {
                if (uns) v = a <= b ? a : b;
                else v = static_cast<int64_t>(a) <= static_cast<int64_t>(b) ? a : b;
            } else {
                if (uns) v = a >= b ? a : b;
                else v = static_cast<int64_t>(a) >= static_cast<int64_t>(b) ? a : b;
            }
            write_pair(lane, i.rd, v);
        }
        return true;
    }

    if (i.rc != 0)
        return illegal("reserved SYS 64-bit ALU rc field is non-zero");
    const uint8_t sel = static_cast<uint8_t>(i.imm18 & 7);
    const bool is_and_or_xor = op == aisa::sys::AND64 ||
                               op == aisa::sys::OR64 ||
                               op == aisa::sys::XOR64;
    const bool is_shift = op == aisa::sys::SHL64 ||
                          op == aisa::sys::SHR64 ||
                          op == aisa::sys::SAR64;
    if (op == aisa::sys::SETP64 || op == aisa::sys::EXT64) {
        if (i.imm18 >> 3)
            return illegal("reserved SYS 64-bit ALU selector field");
    } else if ((is_and_or_xor || is_shift) && imm_form) {
        // imm18 is the signed immediate payload.
    } else if (i.imm18 != 0) {
        return illegal("reserved SYS 64-bit ALU imm18 field is non-zero");
    }

    if (op == aisa::sys::SETP64) {
        if (i.typ > 1) return illegal("SETP64 typ[2:1] is reserved");
        if (sel >= 5) return illegal("SETP64 selector is reserved");
        if (i.rd >= 8) return illegal("predicate destination P0..P7 only");
        if (!pair_ok(i.ra, i.ra_uni) || !pair_ok(i.rb, i.rb_uni))
            return illegal("SETP64 requires aligned even register pairs");
        const bool uns = (i.typ & 1) != 0;
        uint64_t result = 0;
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
            const uint64_t b = read_pair(lane, i.rb, i.rb_uni);
            bool c = false;
            if (sel == aisa::sys::CMP_NE) c = a != b;
            else if (uns) {
                c = sel == aisa::sys::CMP_LT ? a < b
                  : sel == aisa::sys::CMP_LE ? a <= b
                  : sel == aisa::sys::CMP_GT ? a > b : a >= b;
            } else {
                const int64_t sa = static_cast<int64_t>(a);
                const int64_t sb = static_cast<int64_t>(b);
                c = sel == aisa::sys::CMP_LT ? sa < sb
                  : sel == aisa::sys::CMP_LE ? sa <= sb
                  : sel == aisa::sys::CMP_GT ? sa > sb : sa >= sb;
            }
            if (c) result |= (1ull << lane);
        }
        w.p[i.rd] = (w.p[i.rd] & ~mask) | (result & mask);
        return true;
    }

    if (i.typ != 0) return illegal("reserved SYS 64-bit ALU typ field");

    if (op == aisa::sys::EXT64) {
        if (sel > 3) return illegal("EXT64 selector is reserved");
        if (i.rb != 0 || i.rb_uni)
            return illegal("reserved SYS 64-bit ALU rb field is non-zero");
        if (!pair_ok(i.rd, false))
            return illegal("EXT64 destination register pair is invalid");
        if (sel <= aisa::sys::EXT_ZEXT) {
            if (!scalar_ok(i.ra, i.ra_uni))
                return illegal("EXT64 register operand is invalid");
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                const uint32_t source = read_reg(lane, i.ra, i.ra_uni);
                const uint64_t value = sel == aisa::sys::EXT_SEXT
                                           ? static_cast<uint64_t>(static_cast<
                                                 int64_t>(static_cast<int32_t>(
                                                 source)))
                                           : static_cast<uint64_t>(source);
                write_pair(lane, i.rd, value);
            }
        } else {
            if (!pair_ok(i.ra, i.ra_uni))
                return illegal("EXT64 source register pair is invalid");
            for (uint32_t lane = 0; lane < w.lanes; ++lane) {
                if (!(mask & (1ull << lane))) continue;
                const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
                const uint64_t value =
                    sel == aisa::sys::EXT_NEG ? (uint64_t{0} - a) : ~a;
                write_pair(lane, i.rd, value);
            }
        }
        return true;
    }

    if (op == aisa::sys::MOV64) {
        if (i.rb != 0 || i.rb_uni)
            return illegal("reserved SYS 64-bit ALU rb field is non-zero");
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni))
            return illegal("MOV64 register pair is invalid");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            write_pair(lane, i.rd, read_pair(lane, i.ra, i.ra_uni));
        }
        return true;
    }

    if (op == aisa::sys::SEL64) {
        if (i.pe || i.pi)
            return illegal("SEL64 cannot be predicated with PE/PI");
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni) ||
            !pair_ok(i.rb, i.rb_uni))
            return illegal("SEL64 register pair is invalid");
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const bool take_a = ((w.p[i.pred] >> lane) & 1) != 0;
            write_pair(lane, i.rd,
                       read_pair(lane, take_a ? i.ra : i.rb,
                                 take_a ? i.ra_uni : i.rb_uni));
        }
        return true;
    }

    if (is_and_or_xor) {
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni))
            return illegal("ALU64 register pair is invalid");
        if (imm_form) {
            if (i.rb != 0 || i.rb_uni)
                return illegal("ALU64 immediate form requires rb = 0");
        } else if (!pair_ok(i.rb, i.rb_uni)) {
            return illegal("ALU64 register pair is invalid");
        }
        const uint64_t imm64 =
            static_cast<uint64_t>(static_cast<int64_t>(i.simm18()));
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
            const uint64_t b =
                imm_form ? imm64 : read_pair(lane, i.rb, i.rb_uni);
            const uint64_t v = op == aisa::sys::AND64 ? (a & b)
                              : op == aisa::sys::OR64 ? (a | b) : (a ^ b);
            write_pair(lane, i.rd, v);
        }
        return true;
    }

    if (is_shift) {
        if (!pair_ok(i.rd, false) || !pair_ok(i.ra, i.ra_uni))
            return illegal("ALU64 shift register operand is invalid");
        if (imm_form) {
            if (i.rb != 0 || i.rb_uni)
                return illegal("ALU64 immediate shift requires rb = 0");
        } else if (!scalar_ok(i.rb, i.rb_uni)) {
            return illegal("ALU64 shift register operand is invalid");
        }
        for (uint32_t lane = 0; lane < w.lanes; ++lane) {
            if (!(mask & (1ull << lane))) continue;
            const uint64_t a = read_pair(lane, i.ra, i.ra_uni);
            const uint32_t sh =
                (imm_form ? (i.imm18 & 63u)
                          : read_reg(lane, i.rb, i.rb_uni)) & 63u;
            uint64_t v = 0;
            if (op == aisa::sys::SHL64) v = a << sh;
            else if (op == aisa::sys::SHR64) v = a >> sh;
            else v = static_cast<uint64_t>(static_cast<int64_t>(a) >> sh);
            write_pair(lane, i.rd, v);
        }
        return true;
    }
    return illegal("unsupported SYS 64-bit ALU opcode");
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

DispatchResult RefBackendImpl::dispatch(const Kernel& kernel, Memory& memory) {
    if (kernel.code.empty()) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "kernel has no code";
        return DispatchResult::failure(f);
    }
    if (kernel.entry_pc % 8 != 0) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "kernel entry_pc is not 8-byte aligned";
        return DispatchResult::failure(f);
    }
    if (kernel.constants.empty()) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "kernel constant bank is empty";
        return DispatchResult::failure(f);
    }
    Kernel k = kernel;
    if (k.num_gprs == 0 || k.num_gprs > kMaxGprs)
        k.num_gprs = 32u;
    if (k.num_gprs > 32 && k.num_gprs <= 64) k.num_gprs = 64u;
    else if (k.num_gprs > 64) k.num_gprs = 128u;
    if (k.lanes != 32 && k.lanes != 64) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "invalid kernel lane count (expected 32 or 64)";
        return DispatchResult::failure(f);
    }
    if (k.lanes == 64 && k.num_gprs < 64) k.num_gprs = 64u;
    if (k.smem_bytes > 32u * 1024u) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "shared memory request exceeds the 32 KiB AISA v1 limit";
        return DispatchResult::failure(f);
    }

    Ctx ctx;
    ctx.kernel = &k;
    ctx.memory = &memory;
    ctx.protected_operation = k.protected_operation;
    for (int n = 0; n < 3; ++n) {
        ctx.grid[n] = k.launch.grid[n];
        ctx.block[n] = k.launch.block[n];
        if (ctx.grid[n] == 0 || ctx.grid[n] > kAisaMaxWorkgroupCountAxis) {
            Fault f;
            f.code = FaultCode::IllegalInstruction;
            f.message = "grid axis " + std::to_string(n) + " = " +
                        std::to_string(ctx.grid[n]) + " outside the AISA range 1.." +
                        std::to_string(kAisaMaxWorkgroupCountAxis);
            return DispatchResult::failure(f);
        }
        if (ctx.block[n] == 0 || ctx.block[n] > kAisaMaxWorkgroupSizeAxis) {
            Fault f;
            f.code = FaultCode::IllegalInstruction;
            f.message = "workgroup axis " + std::to_string(n) + " = " +
                        std::to_string(ctx.block[n]) + " outside the AISA range 1.." +
                        std::to_string(kAisaMaxWorkgroupSizeAxis);
            return DispatchResult::failure(f);
        }
    }
    const uint64_t total =
        static_cast<uint64_t>(ctx.block[0]) * ctx.block[1] * ctx.block[2];
    if (total == 0 || total > kAisaMaxWorkgroupInvocations) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message =
            "workgroup size " + std::to_string(total) +
            " outside the AISA v1 range 1..128";
        return DispatchResult::failure(f);
    }
    ctx.total_threads = static_cast<uint32_t>(total);

    const uint64_t workgroups =
        static_cast<uint64_t>(ctx.grid[0]) * ctx.grid[1] * ctx.grid[2];
    if (workgroups > kAisaMaxTotalWorkgroups) {
        Fault f;
        f.code = FaultCode::IllegalInstruction;
        f.message = "total workgroup count overflows the 32-bit workgroup index";
        return DispatchResult::failure(f);
    }
    for (uint64_t wg = 0; wg < workgroups; ++wg) {
        if (!run_workgroup(ctx, static_cast<uint32_t>(wg)))
            return DispatchResult::failure(ctx.fault);
    }
    if (!ctx.fault.ok()) return DispatchResult::failure(ctx.fault);
    return DispatchResult::success(ctx.instructions,
                                   static_cast<uint32_t>(workgroups));
}

bool AuroraBackend::write_timestamp(Memory& memory, uint64_t dest,
                                    std::string* error) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const uint64_t ticks =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    if (!memory.write(dest, &ticks, sizeof ticks, error)) return false;
    return true;
}

bool AuroraBackend::query_begin(Memory& memory, uint64_t result_addr,
                                std::string* error) {
    const uint64_t zero = 0;
    return memory.write(result_addr, &zero, sizeof zero, error);
}

bool AuroraBackend::query_end(Memory&, uint64_t, std::string*) {
    return true;
}

bool AuroraBackend::pipeline_stats_begin(Memory& memory, uint64_t result_addr,
                                         uint32_t words, std::string* error) {
    for (uint32_t i = 0; i < words; ++i) {
        const uint64_t zero = 0;
        if (!memory.write(result_addr + static_cast<uint64_t>(i) * 8ull,
                          &zero, sizeof zero, error))
            return false;
    }
    return true;
}

bool AuroraBackend::conditional_begin(Memory& memory, uint64_t predicate_addr,
                                      bool invert, bool* run,
                                      std::string* error) {
    uint32_t word = 0;
    if (!memory.read(predicate_addr, &word, sizeof word, error)) return false;
    *run = ((word != 0) != invert);
    return true;
}

bool AuroraBackend::conditional_end(Memory&, std::string*) { return true; }

bool AuroraBackend::signal_timeline(uint64_t value, std::string* error) {
    // The reference backend retires submissions synchronously on the host and
    // has no device-side fence engine to acknowledge.  The ICD publishes the
    // value to the host counter immediately after this returns.
    (void)value;
    (void)error;
    return true;
}

std::unique_ptr<AuroraBackend> make_ref_backend() {
    return std::unique_ptr<AuroraBackend>(new RefBackendImpl());
}

}  // namespace aurora
