/*
 * AISA v1 functional interpreter.  Semantics follow the Python reference
 * simulator (sw/aurora_asm/emu.py) instruction by instruction; the timing is
 * a simple analytical model used by the gem5 device.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dev/aurora/aurora_isa.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>

namespace aurora
{

namespace
{

constexpr uint32_t MASK32 = 0xFFFFFFFFu;
constexpr uint64_t MASK64 = ~0ull;

inline uint32_t
popcount32(uint32_t v)
{
    return __builtin_popcount(v);
}

inline int32_t
s32(uint32_t v)
{
    return static_cast<int32_t>(v);
}

inline int64_t
sext(uint64_t value, unsigned bits)
{
    const uint64_t sign = 1ull << (bits - 1);
    const uint64_t mask = (1ull << bits) - 1;
    value &= mask;
    return static_cast<int64_t>((value ^ sign) - sign);
}

inline void
lanes(uint32_t mask, const std::function<void(int)> &fn)
{
    while (mask) {
        const int lane = __builtin_ctz(mask);
        fn(lane);
        mask &= ~(1u << lane);
    }
}

inline float
f32(uint32_t bits)
{
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline uint32_t
f32bits(float v)
{
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline bool
isNan(float v)
{
    return std::isnan(v);
}

inline uint32_t
fminBits(uint32_t aBits, uint32_t bBits)
{
    const float a = f32(aBits), b = f32(bBits);
    if (isNan(a))
        return bBits;
    if (isNan(b))
        return aBits;
    if (a == 0.0f && b == 0.0f)
        return (aBits >> 31) ? aBits : bBits;
    return a < b ? aBits : bBits;
}

inline uint32_t
fmaxBits(uint32_t aBits, uint32_t bBits)
{
    const float a = f32(aBits), b = f32(bBits);
    if (isNan(a))
        return bBits;
    if (isNan(b))
        return aBits;
    if (a == 0.0f && b == 0.0f)
        return (aBits >> 31) ? bBits : aBits;
    return a > b ? aBits : bBits;
}

inline uint32_t
satF32Bits(uint32_t bits)
{
    float value = f32(bits);
    if (std::isnan(value))
        value = 0.0f;
    value = std::min(1.0f, std::max(0.0f, value));
    return f32bits(value);
}

inline uint32_t
floBits(uint32_t value)
{
    if (value == 0)
        return MASK32;
    return 31u - static_cast<uint32_t>(__builtin_clz(value));
}

/** IEEE-754 binary16 to binary32, exact (every half is a float32 value).
  *
  * NaN is canonicalised to the positive quiet NaN, matching the Python
  * reference emulator's ``struct.pack('<f', ...)`` behaviour.
  */
inline uint32_t
halfToFloatBits(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x3ffu;
    if (exp == 0) {
        if (frac == 0)
            return sign;
        // Subnormal half: normalise into a normal float32.  The value is
        // frac * 2^-24 = 1.<...> * 2^(p-24) where p is frac's top bit.
        const uint32_t p = 31u - static_cast<uint32_t>(__builtin_clz(frac));
        const uint32_t fexp = p + 103u;
        const uint32_t mant = (frac - (1u << p)) << (23u - p);
        return sign | (fexp << 23) | (mant & 0x7fffffu);
    }
    if (exp == 31) {
        if (frac == 0)
            return sign | 0x7f800000u;
        return 0x7fc00000u;
    }
    return sign | ((exp + 112u) << 23) | (frac << 13);
}

/** Round value / 2^shift to nearest, ties to even. */
inline uint64_t
rneShift(uint64_t value, int shift)
{
    if (shift <= 0)
        return value << -shift;
    const uint64_t divisor = 1ull << shift;
    uint64_t quotient = value / divisor;
    const uint64_t remainder = value % divisor;
    const uint64_t half = divisor >> 1;
    if (remainder > half || (remainder == half && (quotient & 1)))
        quotient++;
    return quotient;
}

/** A narrow binary format (binary16, bfloat16 or FP8).
  *
  * ``nanFraction`` is the canonical quiet-NaN payload (fraction bits only) and
  * ``maxFinite`` is used by formats without an infinity (E4M3).  Rounding is
  * RNE; overflow is saturating for E4M3 and goes to infinity otherwise.
  */
struct NarrowFormat
{
    unsigned ebits;
    unsigned mbits;
    int bias;
    bool hasInf;
    uint32_t nanFraction;
    uint32_t maxFinite;
};

constexpr NarrowFormat kF16{5, 10, 15, true, 0x200, 0x7bff};
constexpr NarrowFormat kBF16{8, 7, 127, true, 0x40, 0x7f7f};
constexpr NarrowFormat kE4M3{4, 3, 7, false, 0x7, 0x7e};
constexpr NarrowFormat kE5M2{5, 2, 15, true, 0x2, 0x7b};
constexpr NarrowFormat kTF32{8, 10, 127, true, 0x200, 0x3fbff};

inline uint32_t
f32ToNarrowBits(uint32_t bits, const NarrowFormat &fmt)
{
    const unsigned width = fmt.ebits + fmt.mbits;
    const uint32_t sign = (bits >> 31) & 1u;
    const uint32_t signBit = sign << width;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t man = bits & 0x7fffffu;
    const uint32_t expMask = (1u << fmt.ebits) - 1u;

    if (exp == 0xffu) {
        if (man)
            return signBit | (expMask << fmt.mbits) | fmt.nanFraction;
        if (fmt.hasInf)
            return signBit | (expMask << fmt.mbits);
        return signBit | fmt.maxFinite;
    }

    uint64_t significand;
    int lsbExp;
    if (exp) {
        significand = (1ull << 23) | man;
        lsbExp = static_cast<int>(exp) - 127 - 23;
    } else {
        significand = man;
        lsbExp = -126 - 23;
    }
    if (significand == 0)
        return signBit;

    int exponent = lsbExp + 63 - __builtin_clzll(significand);
    const int emin = 1 - fmt.bias;
    const int emax = fmt.hasInf ? static_cast<int>(expMask) - 1 - fmt.bias
                                : static_cast<int>(expMask) - fmt.bias;
    const int targetLsb = std::max(exponent, emin) -
                          static_cast<int>(fmt.mbits);
    uint64_t mantissa = rneShift(significand, targetLsb - lsbExp);

    if (mantissa >= (1ull << (fmt.mbits + 1))) {
        mantissa >>= 1;
        exponent++;
    }
    if (exponent > emax) {
        if (fmt.hasInf)
            return signBit | (expMask << fmt.mbits);
        return signBit | fmt.maxFinite;
    }

    uint32_t expField;
    uint32_t mantField;
    if (exponent < emin) {
        expField = 0;
        mantField = static_cast<uint32_t>(mantissa);
        if (mantField >= (1u << fmt.mbits)) {
            expField = 1;
            mantField = 0;
        }
    } else {
        expField = static_cast<uint32_t>(exponent + fmt.bias);
        mantField = static_cast<uint32_t>(mantissa) -
                    (1u << fmt.mbits);
    }
    uint32_t code = (expField << fmt.mbits) | mantField;
    if (!fmt.hasInf && expField == expMask &&
        mantField == (1u << fmt.mbits) - 1u)
        code = fmt.maxFinite;
    return signBit | code;
}

inline uint32_t
narrowToF32Bits(uint32_t code, const NarrowFormat &fmt)
{
    const unsigned width = fmt.ebits + fmt.mbits;
    const uint32_t sign = (code >> width) & 1u;
    const uint32_t signBit = sign << 31;
    const uint32_t expMask = (1u << fmt.ebits) - 1u;
    const uint32_t expField = (code >> fmt.mbits) & expMask;
    const uint32_t man = code & ((1u << fmt.mbits) - 1u);

    if (expField == expMask) {
        if (!fmt.hasInf) {
            if (man == (1u << fmt.mbits) - 1u)
                return signBit | 0x7fc00000u;
        } else if (man) {
            return signBit | 0x7fc00000u;
        } else {
            return signBit | 0x7f800000u;
        }
    }
    if (expField == 0) {
        if (man == 0)
            return signBit;
        const unsigned msb = 31u - static_cast<unsigned>(__builtin_clz(man));
        const int exponent = 1 - fmt.bias - static_cast<int>(fmt.mbits) +
                             static_cast<int>(msb);
        if (exponent >= -126) {
            return signBit | (static_cast<uint32_t>(exponent + 127) << 23) |
                   ((man << (23 - msb)) & 0x7fffffu);
        }
        // bfloat16 subnormals reach below binary32's minimum normal.
        const uint32_t scaled = man << (23 - msb);
        return signBit | (scaled >> (-(126 + exponent)));
    }
    return signBit |
           (static_cast<uint32_t>(expField - fmt.bias + 127) << 23) |
           (man << (23 - fmt.mbits));
}

/** Round binary32 to a TF32 container (RNE, low 13 mantissa bits zero). */
inline uint32_t
f32ToTf32Bits(uint32_t bits)
{
    return f32ToNarrowBits(bits, kTF32) << 13;
}

/** Interpret a TF32 container as binary32 (low 13 bits ignored). */
inline uint32_t
tf32ToF32Bits(uint32_t bits)
{
    const uint32_t value = bits & 0xffffe000u;
    if ((value & 0x7f800000u) == 0x7f800000u) {
        const uint32_t sign = value & 0x80000000u;
        if (value & 0x007fe000u)
            return sign | 0x7fc00000u;
        return sign | 0x7f800000u;
    }
    return value;
}

/** Exactly widen bfloat16 to binary32. */
inline uint32_t
bf16ToF32Bits(uint32_t bits)
{
    return narrowToF32Bits(bits & 0xffffu, kBF16);
}

/** Sign-extend a 32-bit source and saturate it to ``bits``. */
inline uint32_t
satIntBits(int32_t value, unsigned bits, bool signedDst)
{
    const int32_t lo = signedDst ? -(1 << (bits - 1)) : 0;
    const int32_t hi = signedDst ? (1 << (bits - 1)) - 1
                                 : (1 << bits) - 1;
    const uint32_t mask = (1u << bits) - 1u;
    if (value < lo)
        return static_cast<uint32_t>(lo) & mask;
    if (value > hi)
        return static_cast<uint32_t>(hi) & mask;
    return static_cast<uint32_t>(value) & mask;
}

/** Pack eight signed int8 byte lanes into eight saturated int4 nibbles. */
inline uint32_t
packInt4(uint64_t value, bool signedDst)
{
    uint32_t result = 0;
    for (unsigned n = 0; n < 8; n++) {
        const int32_t byte = static_cast<int8_t>((value >> (8 * n)) & 0xffu);
        result |= satIntBits(byte, 4, signedDst) << (4 * n);
    }
    return result;
}

/** Expand eight int4 nibbles into int8 byte lanes of a 64-bit value. */
inline uint64_t
unpackInt4(uint32_t value, bool signedDst)
{
    uint64_t result = 0;
    for (unsigned n = 0; n < 8; n++) {
        const uint32_t nibble = (value >> (4 * n)) & 0xfu;
        uint32_t byte;
        if (signedDst) {
            const int32_t signedNibble = (nibble & 0x8u)
                                             ? static_cast<int32_t>(nibble) - 16
                                             : static_cast<int32_t>(nibble);
            byte = static_cast<uint32_t>(signedNibble) & 0xffu;
        } else {
            byte = nibble;
        }
        result |= static_cast<uint64_t>(byte) << (8 * n);
    }
    return result;
}

} // namespace

const char *
faultName(FaultCode code)
{
    switch (code) {
      case FaultCode::NONE: return "NONE";
      case FaultCode::ILLEGAL_INSTRUCTION: return "ILLEGAL_INSTRUCTION";
      case FaultCode::MISALIGNED_ACCESS: return "MISALIGNED_ACCESS";
      case FaultCode::PAGE_FAULT: return "PAGE_FAULT";
      case FaultCode::DIVERGENT_BRANCH: return "DIVERGENT_BRANCH";
      case FaultCode::BARRIER_DEADLOCK: return "BARRIER_DEADLOCK";
      case FaultCode::TRAP: return "TRAP";
      case FaultCode::WATCHDOG_TIMEOUT: return "WATCHDOG_TIMEOUT";
    }
    return "UNKNOWN";
}

std::string
Fault::str() const
{
    std::ostringstream os;
    os << faultName(code) << ": " << message;
    if (workgroup >= 0)
        os << " [wg=" << workgroup;
    if (warp >= 0)
        os << " warp=" << warp;
    if (lane >= 0)
        os << " lane=" << lane;
    if (pc)
        os << " pc=0x" << std::hex << pc << std::dec;
    if (workgroup >= 0)
        os << "]";
    return os.str();
}

uint64_t
LaunchConfig::totalWorkgroups() const
{
    return static_cast<uint64_t>(grid[0]) * grid[1] * grid[2];
}

uint32_t
LaunchConfig::totalThreads() const
{
    return block[0] * block[1] * block[2];
}

std::string
KernelStats::summary() const
{
    std::ostringstream os;
    if (!ok)
        os << "fault " << fault.str() << "; ";
    os << workgroups << " workgroup(s), " << threads << " thread(s), "
       << instructions << " warp inst(s), " << laneInstructions
       << " lane inst(s), " << cycles << " modeled cycle(s), "
       << memReads << " read(s)/" << memReadBytes << " B, "
       << memWrites << " write(s)/" << memWriteBytes << " B";
    return os.str();
}

Kernel::Kernel(GuestMem &mem, const LaunchConfig &config,
               const KernelOptions &options)
    : mem(mem), cfg(config), opt(options)
{
    if (cfg.smemBytes == 0)
        cfg.smemBytes = opt.smemBytes;
    stats.threads = cfg.totalWorkgroups() * cfg.totalThreads();
    if (opt.timing != TimingMode::Functional) {
        if (opt.timingInstCost == 0)
            opt.timingInstCost = 1;
        if (opt.timingL1LineBytes < 32)
            opt.timingL1LineBytes = 32;
        if (opt.timingL1Lines)
            l1.assign(opt.timingL1Lines, L1Line{});
        curGlobalLines.reserve(256);
        curGlobalAccesses.reserve(256);
        curSharedLines.reserve(256);
        codeLineCache.reserve(256);
        if (opt.timingILines) {
            icacheTags.assign(
                static_cast<size_t>(opt.numCus) * opt.timingILines, ~0ull);
            icacheValid.assign(
                static_cast<size_t>(opt.numCus) * opt.timingILines, 0);
        }
        curSharedBanks.assign(opt.timingSharedBanks ? opt.timingSharedBanks
                                                    : 32, 0);
        curSharedSeen.reserve(64);
    }
    if (opt.timing == TimingMode::Queued) {
        const uint32_t assoc = std::max<uint32_t>(1, opt.timingL2Assoc);
        const uint32_t lines = std::max<uint32_t>(assoc, opt.timingL2Lines);
        const uint32_t sets = std::max<uint32_t>(1, lines / assoc);
        l2.assign(static_cast<size_t>(sets) * assoc, L1Line{});
        l2NextWay.assign(sets, 0);
        memPipes.resize(std::max<uint32_t>(1, opt.numCus));
    }
}

uint64_t
Kernel::constByte(uint32_t offset)
{
    if (offset < 0x0c)
        return (cfg.grid[offset / 4] >> (8 * (offset % 4))) & 0xff;
    if (offset < 0x18)
        return (cfg.block[(offset - 0x0c) / 4] >> (8 * ((offset - 0x0c) % 4)))
               & 0xff;
    if (offset < 0x20) {
        const uint32_t shift = 8 * (offset - 0x18);
        return (shift < 32) ? ((cfg.argsAddr >> shift) & 0xff) : 0;
    }
    if (offset < 0x24)
        return (cfg.smemBytes >> (8 * (offset - 0x20))) & 0xff;
    if (cfg.constAddr != 0 && offset < cfg.constSize) {
        uint8_t byte = 0;
        if (mem.read(cfg.constAddr + offset, 1, &byte))
            return byte;
    }
    return 0;
}

uint64_t
Kernel::constLoad(uint64_t offset, unsigned size)
{
    if (offset + size > opt.constBytes)
        fault(FaultCode::PAGE_FAULT, "constant load outside the bank");
    uint64_t value = 0;
    for (unsigned i = 0; i < size; i++)
        value |= constByte(static_cast<uint32_t>(offset + i)) << (8 * i);
    return value;
}

bool
Kernel::guestRead(uint64_t addr, unsigned size, uint8_t *out)
{
    if (!mem.read(addr, size, out))
        return false;
    if (mem.lastAccessTicks() > lastAccessTicks)
        lastAccessTicks = mem.lastAccessTicks();
    stats.memReads++;
    stats.memReadBytes += size;
    if (!inCodeFetch)
        noteGlobalAccess(addr, size);
    return true;
}

bool
Kernel::guestWrite(uint64_t addr, unsigned size, const uint8_t *in)
{
    if (!mem.write(addr, size, in))
        return false;
    if (mem.lastAccessTicks() > lastAccessTicks)
        lastAccessTicks = mem.lastAccessTicks();
    stats.memWrites++;
    stats.memWriteBytes += size;
    if (!inCodeFetch)
        noteGlobalAccess(addr, size);
    return true;
}

void
Kernel::noteGlobalAccess(uint64_t addr, unsigned size)
{
    if (opt.timing == TimingMode::Functional)
        return;
    if (size == 0)
        return;
    const uint64_t lineBytes = opt.timingL1LineBytes;
    const uint64_t first = addr / lineBytes;
    const uint64_t last = (addr + size - 1) / lineBytes;
    for (uint64_t line = first; line <= last; line++) {
        if (std::find(curGlobalLines.begin(), curGlobalLines.end(), line) ==
            curGlobalLines.end())
            curGlobalLines.push_back(line);
    }
    curGlobalAccesses.emplace_back(addr, size);
    const uint32_t words = (size + 3) / 4;
    curGlobalWords += words;
    if (curStore) {
        curGlobalStoreWords += words;
        if (curWideStore)
            curGlobalWideStoreWords += words;
    }
}

void
Kernel::noteSharedAccess(uint64_t addr, unsigned size)
{
    if (opt.timing == TimingMode::Functional)
        return;
    if (size == 0)
        return;
    const uint64_t lineBytes = opt.timingL1LineBytes;
    const uint64_t first = addr / lineBytes;
    const uint64_t last = (addr + size - 1) / lineBytes;
    for (uint64_t line = first; line <= last; line++) {
        if (std::find(curSharedLines.begin(), curSharedLines.end(), line) ==
            curSharedLines.end())
            curSharedLines.push_back(line);
    }
    curSharedWords += (size + 3) / 4;

    // Warp-level bank probe (matches hw/src/main/scala/aurora/SmemBank.scala):
    // a repeated load address is broadcast once, stores are serialised, and a
    // 64/128-bit lane access touches two/four consecutive word banks.
    if (opt.timingSharedBanks == 0)
        return;
    const uint64_t banks = opt.timingSharedBanks;
    for (uint64_t off = 0; off < size; off += 4) {
        const uint64_t wordAddr = addr + off;
        if (!curStore) {
            if (std::find(curSharedSeen.begin(), curSharedSeen.end(),
                          wordAddr) != curSharedSeen.end())
                continue;
            curSharedSeen.push_back(wordAddr);
        }
        const uint64_t bank = (wordAddr >> 2) % banks;
        curSharedBanks[bank]++;
    }
}

void
Kernel::noteInstructionFetch(uint32_t cu, uint32_t pc)
{
    uint32_t cost = opt.timingFetchCost;
    stats.codeFetches++;

    if (opt.timingILines && opt.timingILineBytes) {
        const uint32_t lines = opt.timingILines;
        const uint64_t addr =
            static_cast<uint64_t>(cfg.codeAddr) + pc;
        const uint64_t line = addr / opt.timingILineBytes;
        const uint32_t idx = static_cast<uint32_t>(line % lines);
        const uint64_t tag = line / lines;
        const size_t slot = static_cast<size_t>(cu) * lines + idx;
        if (icacheValid[slot] && icacheTags[slot] == tag) {
            stats.icacheHits++;
        } else {
            icacheValid[slot] = 1;
            icacheTags[slot] = tag;
            stats.icacheMisses++;
            cost += opt.timingIcMissCost;
        }
    } else {
        stats.icacheMisses++;
    }

    curFetchCost = cost;
    stats.fetchCycles += cost;
}

uint64_t
Kernel::loadLE(uint64_t addr, unsigned size, bool signExtend)
{
    uint8_t buf[16] = {0};
    if (!guestRead(addr, size, buf))
        fault(FaultCode::PAGE_FAULT, "load outside device memory");
    uint64_t value = 0;
    for (unsigned i = 0; i < size; i++)
        value |= static_cast<uint64_t>(buf[i]) << (8 * i);
    if (signExtend && size < 8)
        return static_cast<uint64_t>(sext(value, size * 8));
    return value;
}

void
Kernel::storeLE(uint64_t addr, unsigned size, uint64_t value)
{
    uint8_t buf[16];
    for (unsigned i = 0; i < size; i++)
        buf[i] = (value >> (8 * i)) & 0xff;
    if (!guestWrite(addr, size, buf))
        fault(FaultCode::PAGE_FAULT, "store outside device memory");
}

void
Kernel::checkGlobal(uint64_t addr, unsigned size, const char *what)
{
    if (size && (addr & (size - 1)))
        fault(FaultCode::MISALIGNED_ACCESS,
              std::string(what) + " is misaligned");
    if (!mem.contains(addr, size))
        fault(FaultCode::PAGE_FAULT,
              std::string(what) + " outside device memory");
}

void
Kernel::checkShared(uint32_t addr, unsigned size, const char *what)
{
    if (size && (addr & (size - 1)))
        fault(FaultCode::MISALIGNED_ACCESS,
              std::string(what) + " is misaligned");
    if (static_cast<uint64_t>(addr) + size > shared.size())
        fault(FaultCode::PAGE_FAULT,
              std::string(what) + " outside shared memory");
}

uint64_t
Kernel::fetchWord(uint32_t pc)
{
    if (pc & 7)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "misaligned PC");
    const uint32_t codeLimit = cfg.codeSize ? cfg.codeSize : (1u << 20);
    if (pc + 8 > codeLimit)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "PC outside the loaded program");
    auto it = codeCache.find(pc);
    if (it != codeCache.end())
        return it->second;
    uint8_t buf[8];
    inCodeFetch = true;
    if (!guestRead(cfg.codeAddr + pc, 8, buf))
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "instruction fetch outside device memory");
    inCodeFetch = false;
    if (opt.timing != TimingMode::Functional) {
        const uint64_t line = (cfg.codeAddr + pc) / opt.timingL1LineBytes;
        if (std::find(codeLineCache.begin(), codeLineCache.end(), line) ==
            codeLineCache.end()) {
            codeLineCache.push_back(line);
            stats.codeLines++;
        }
    }
    uint64_t word = 0;
    for (int i = 0; i < 8; i++)
        word |= static_cast<uint64_t>(buf[i]) << (8 * i);
    codeCache[pc] = word;
    return word;
}

Kernel::Inst
Kernel::decode(uint64_t word)
{
    Inst inst;
    inst.cls = (word >> 60) & 0xf;
    inst.op = (word >> 54) & 0x3f;
    inst.pe = (word >> 53) & 1;
    inst.pi = (word >> 52) & 1;
    inst.pred = (word >> 49) & 7;
    inst.rdUni = (word >> 48) & 1;
    inst.rd = (word >> 43) & 0x1f;
    inst.raUni = (word >> 42) & 1;
    inst.ra = (word >> 37) & 0x1f;
    inst.rbUni = (word >> 36) & 1;
    inst.rb = (word >> 31) & 0x1f;
    inst.rc = (word >> 26) & 0x1f;
    inst.imm18 = (word >> 8) & 0x3ffff;
    inst.typ = (word >> 5) & 7;
    inst.sat = (word >> 4) & 1;
    inst.absA = (word >> 3) & 1;
    inst.negA = (word >> 2) & 1;
    inst.absB = (word >> 1) & 1;
    inst.negB = (word >> 0) & 1;
    return inst;
}

int64_t
Kernel::Inst::simm18() const
{
    return sext(imm18, 18);
}

int64_t
Kernel::LongInst::simm32() const
{
    return sext(imm32, 32);
}

bool
Kernel::isLongWord(uint64_t lo)
{
    return ((lo >> 60) & 0xf) == kV2LClassEscape &&
           ((lo >> 54) & 0x3f) == kV2LMarker;
}

Kernel::LongInst
Kernel::decodeLong(uint64_t lo, uint64_t hi)
{
    if ((lo & 0xf) != 0)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "v2-L reserved lo[3:0] field is non-zero");
    if ((hi & 0xff) != 0)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "v2-L reserved hi[7:0] field is non-zero");
    LongInst inst;
    inst.vcls = (lo >> 50) & 0xf;
    inst.vop = (lo >> 44) & 0x3f;
    inst.rd = (lo >> 36) & 0xff;
    inst.ra = (lo >> 28) & 0xff;
    inst.rb = (lo >> 20) & 0xff;
    inst.rc = (lo >> 12) & 0xff;
    inst.typ = (lo >> 4) & 0xff;
    inst.imm32 = (hi >> 32) & 0xffffffff;
    inst.pe = (hi >> 31) & 1;
    inst.pi = (hi >> 30) & 1;
    inst.pred = (hi >> 27) & 7;
    inst.scope = (hi >> 24) & 7;
    inst.round = (hi >> 21) & 7;
    inst.cacheop = (hi >> 18) & 7;
    inst.flags = (hi >> 16) & 3;
    inst.absneg = (hi >> 12) & 0xf;
    inst.aux = (hi >> 8) & 0xf;
    return inst;
}

void
Kernel::fault(FaultCode code, const std::string &msg, int lane)
{
    Fault f;
    f.code = code;
    f.message = msg;
    f.workgroup = static_cast<int>(wg);
    f.warp = curWarp;
    f.lane = lane >= 0 ? lane : curLane;
    f.pc = curPc;
    f.word = curWord;
    stats.ok = false;
    stats.fault = f;
    throw f;
}

uint32_t
Kernel::readReg(int lane, uint32_t index, bool uniform)
{
    if (uniform) {
        if (index >= kMaxUniform)
            fault(FaultCode::ILLEGAL_INSTRUCTION, "uniform register out of range",
                  lane);
        return warp().ur[index];
    }
    if (index >= kMaxRegs)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "GPR out of range", lane);
    if (index == 0)
        return 0;
    return warp().gpr[lane][index];
}

void
Kernel::writeReg(int lane, uint32_t index, uint32_t value, bool uniform)
{
    value &= MASK32;
    if (uniform) {
        if (index >= kMaxUniform)
            fault(FaultCode::ILLEGAL_INSTRUCTION, "uniform register out of range",
                  lane);
        if (index != 0)
            warp().ur[index] = value;
        return;
    }
    if (index >= kMaxRegs)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "GPR out of range", lane);
    if (index != 0)
        warp().gpr[lane][index] = value;
}

uint64_t
Kernel::readPair(int lane, uint32_t index, bool uniform)
{
    if (index & 1)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "register pair base is odd", lane);
    if (index + 1 >= kMaxRegs)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "register pair out of range",
              lane);
    const uint64_t lo = readReg(lane, index, uniform);
    const uint64_t hi = readReg(lane, index + 1, uniform);
    return (hi << 32) | lo;
}

void
Kernel::writePair(int lane, uint32_t index, uint64_t value, bool uniform)
{
    if (index & 1 || index + 1 >= kMaxRegs)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "invalid register pair base",
              lane);
    writeReg(lane, index, value & MASK32, uniform);
    writeReg(lane, index + 1, value >> 32, uniform);
}

bool
Kernel::getPred(int lane, uint32_t index)
{
    return warp().pred[lane] & (1u << index);
}

void
Kernel::setPred(int lane, uint32_t index, bool value)
{
    if (index >= kMaxPreds)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "predicate out of range", lane);
    if (value)
        warp().pred[lane] |= (1u << index);
    else
        warp().pred[lane] &= ~(1u << index);
}

bool
Kernel::isPredWriter(const Inst &inst) const
{
    const uint8_t op = inst.opBase();
    if (inst.cls == 0)
        return (op >= 10 && op <= 15) || op == 28;
    if (inst.cls == 1)
        return (op >= 14 && op <= 19) || op == 28;
    if (inst.cls == 4)
        return op == 3 || op == 4 || op == 5 || op == 11;
    return false;
}

bool
Kernel::isUniform(const Inst &inst) const
{
    return inst.rdUni || inst.raUni || inst.rbUni;
}

uint32_t
Kernel::execMask(const Inst &inst, bool predWriter)
{
    Warp &w = warp();
    if (!inst.pe || predWriter)
        return w.mask;
    const uint32_t bit = 1u << inst.pred;
    uint32_t mask = 0;
    uint32_t active = w.mask;
    while (active) {
        const int lane = __builtin_ctz(active);
        active &= ~(1u << lane);
        if ((bool)(w.pred[lane] & bit) ^ inst.pi)
            mask |= 1u << lane;
    }
    return mask;
}

uint64_t
Kernel::clock64() const
{
    return opt.clockBase + steps;
}

uint32_t
Kernel::special(int lane, uint32_t sr)
{
    Warp &w = warp();
    const uint32_t bx = cfg.block[0], by = cfg.block[1], bz = cfg.block[2];
    const uint32_t gx = cfg.grid[0], gy = cfg.grid[1], gz = cfg.grid[2];
    const uint32_t tid = w.laneBase + lane;
    switch (sr) {
      case 0: return tid & 31;
      case 1: return w.warpId;
      case 2: return tid % bx;
      case 3: return (tid / bx) % by;
      case 4: return tid / (bx * by);
      case 5: return wg % gx;
      case 6: return (wg / gx) % gy;
      case 7: return wg / (gx * gy);
      case 8: return bx;
      case 9: return by;
      case 10: return bz;
      case 11: return gx;
      case 12: return gy;
      case 13: return gz;
      case 14: return clock64() & MASK32;
      case 15: return (clock64() >> 32) & MASK32;
      case 16: return wg;
      case 17: case 18: case 19: case 20: case 21: case 22: return 0;
      case 23: return 0;
      case 24: return w.mask;
      case 25: return w.vmcnt & MASK32;
      case 26: return kIsaVersion;              // %isa_version
      case 27: return kIsaFeatures;             // %isa_features
      case 28:                                  // %warps_per_cta
        return static_cast<uint32_t>((cfg.totalThreads() + 31) / 32);
      default:
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "special register " + std::to_string(sr) + " does not exist",
              lane);
    }
    return 0;
}

void
Kernel::resetWorkgroup(uint32_t wgId)
{
    wg = wgId;
    const uint32_t nthreads = cfg.totalThreads();
    const uint32_t nwarps = (nthreads + 31) / 32;
    warps.clear();
    warps.resize(nwarps);
    for (uint32_t i = 0; i < nwarps; i++) {
        Warp &w = warps[i];
        w.warpId = i;
        w.laneBase = i * 32;
        w.nlanes = std::min<uint32_t>(32, nthreads - w.laneBase);
        w.mask = w.nlanes == 32 ? 0xffffffffu : ((1u << w.nlanes) - 1);
        w.pc = cfg.entry;
        w.done = false;
        w.waiting = false;
        w.vmcnt = 0;
        for (auto &g : w.gpr)
            g.fill(0);
        w.pred.fill(0xff);
        w.ur.fill(0);
        w.maskDepth = 0;
        w.exitedMask = 0;
        for (auto &region : w.maskStack) {
            region.reconvPc = 0;
            region.savedMask = 0;
            region.waitMask = 0;
            region.pending.clear();
        }
    }
    shared.assign(cfg.smemBytes, 0);
    arrived.clear();
    waiting.clear();
    warpCycles.assign(nwarps, 0);
    wgInsts = 0;
    wgBarriers = 0;
    if (opt.timing == TimingMode::Queued) {
        // The interpreter executes one workgroup at a time; per-warp cycle
        // paths restart at zero for each workgroup, so the per-CU completion
        // queue is drained at the same boundary.  The L2 tags persist across
        // workgroups (as in hardware), but no cross-workgroup overlap is
        // claimed by this analytical model.
        for (MemPipe &p : memPipes)
            p.l1MshrStall = p.l2MshrStall = p.queueStall = 0;
    }
    for (L1Line &line : l1)
        line = L1Line{};
    curWarp = -1;
    curLane = -1;
    curPc = 0;
    curWord = 0;
}

void
Kernel::releaseBarrier()
{
    if (waiting.empty())
        return;
    uint32_t live = 0;
    for (const Warp &w : warps) {
        if (!w.done)
            live |= 1u << w.warpId;
    }
    uint32_t arrivedMask = 0;
    for (const auto &[warpId, _] : arrived)
        arrivedMask |= 1u << warpId;
    if (live != 0 && (live & ~arrivedMask) == 0) {
        for (const auto &[warpId, resumePc] : waiting) {
            warps[warpId].pc = resumePc;
            warps[warpId].waiting = false;
        }
        waiting.clear();
        arrived.clear();
    }
}

void
Kernel::jumpTo(Warp &w, uint32_t target)
{
    const uint32_t codeLimit = cfg.codeSize ? cfg.codeSize : (1u << 20);
    if (target + 8 > codeLimit)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "branch target outside program");
    if (target & 7)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "branch target is misaligned");
    w.pc = target;
}

void
Kernel::runWorkgroup(uint32_t wgId)
{
    resetWorkgroup(wgId);
    const uint32_t cu = static_cast<uint32_t>(wgId % opt.numCus);
    uint64_t wgCycles = 0;

    while (true) {
        bool progressed = false;
        for (Warp &w : warps) {
            if (w.done || w.waiting)
                continue;
            if (steps >= opt.maxSteps)
                fault(FaultCode::WATCHDOG_TIMEOUT, "max steps exceeded");
            curWarp = static_cast<int>(w.warpId);
            uint32_t mask = 0;
            const uint32_t cost = step(w, mask);
            if (opt.timing == TimingMode::Functional)
                wgCycles += cost;
            else
                warpCycles[w.warpId] += cost;
            wgInsts++;
            steps++;
            progressed = true;
            releaseBarrier();
        }
        bool allDone = true;
        for (const Warp &w : warps)
            allDone = allDone && w.done;
        if (allDone)
            break;
        if (!progressed)
            fault(FaultCode::BARRIER_DEADLOCK,
                  "all warps are blocked at a barrier");
    }
    if (opt.timing != TimingMode::Functional) {
        uint64_t maxWarp = 0;
        for (uint64_t cycles : warpCycles)
            maxWarp = std::max(maxWarp, cycles);
        const uint64_t issueCycles = wgInsts * opt.timingIssueSlotCost;
        wgCycles = std::max(maxWarp, issueCycles);
    }
    cuCycles[cu] += wgCycles;
    stats.workgroups++;
}

KernelStats
Kernel::run()
{
    try {
        stats.ok = true;
        const uint64_t total = cfg.totalWorkgroups();
        const uint32_t threads = cfg.totalThreads();
        if (total == 0 || total > 65535)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "workgroup count is outside 1..65535");
        if (threads == 0 || threads > 128)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "threads per workgroup is outside 1..128");

        for (uint64_t i = 0; i < total; i++) {
            runWorkgroup(static_cast<uint32_t>(i));
            if (!stats.ok)
                break;
        }
        if (stats.ok) {
            stats.cycles = 0;
            stats.busyCycles = 0;
            for (uint32_t i = 0; i < opt.numCus && i < cuCycles.size(); i++) {
                stats.cycles = std::max(stats.cycles, cuCycles[i]);
                stats.busyCycles += cuCycles[i];
            }
            if (opt.timing != TimingMode::Functional) {
                stats.launchCycles = opt.timingLaunchOverhead;
                stats.cycles += stats.launchCycles;
            }
            stats.instructions = steps;
        }
    } catch (const Fault &f) {
        stats.ok = false;
        stats.fault = f;
    }
    return stats;
}

uint32_t
Kernel::step(Warp &w, uint32_t &maskOut)
{
    curGlobalLines.clear();
    curGlobalAccesses.clear();
    curSharedLines.clear();
    curGlobalWords = 0;
    curGlobalStoreWords = 0;
    curGlobalWideStoreWords = 0;
    curSharedWords = 0;
    std::fill(curSharedBanks.begin(), curSharedBanks.end(), 0);
    curSharedSeen.clear();
    curStore = false;
    curWideStore = false;
    curBarrier = false;
    curAtomic = false;
    curMemElemSize = 4;
    lastAccessTicks = 0;
    curFetchCost = 0;
    if (opt.timing != TimingMode::Functional)
        noteInstructionFetch(wg % opt.numCus, w.pc);

    const uint32_t pcBefore = w.pc;
    const uint64_t word = fetchWord(w.pc);
    curWord = static_cast<uint32_t>(word);
    curPc = w.pc;
    if (isLongWord(word)) {
        if (w.pc & 15)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "v2-L instruction is not 16-byte aligned");
        const uint64_t hi = fetchWord(w.pc + 8);
        const LongInst linst = decodeLong(word, hi);
        const uint32_t mask = execMaskLong(linst);
        maskOut = mask;
        w.pc += 16;
        w.vmcnt++;
        stats.laneInstructions += popcount32(mask);
        if (opt.timing != TimingMode::Functional && linst.vcls == kV2LClassMem) {
            curStore = (linst.vop == 1);
            curWideStore = false;
            curAtomic = false;
            // v2-L memory instructions are treated as wide: the request model
            // must not coalesce their per-word accesses into line requests.
            curMemElemSize = 16;
        }
        const uint32_t execCost = execLong(w, linst, mask);
        if (opt.timing == TimingMode::Functional)
            return execCost;
        const uint8_t cls = (linst.vcls == kV2LClassMem) ? 2
                            : (linst.vcls == kV2LClassAlu ||
                               linst.vcls == kV2LClassVector) ? 0
                                                             : 4;
        return calibratedInstructionCost(cls);
    }
    const Inst inst = decode(word);
    const bool predWriter = isPredWriter(inst);
    const uint32_t mask = execMask(inst, predWriter);
    maskOut = mask;
    w.pc += 8;
    w.vmcnt++;
    stats.laneInstructions += popcount32(mask);

    if (opt.timing != TimingMode::Functional && inst.cls == 2) {
        const uint8_t op = inst.opBase();
        curStore = op == 1 || op == 3 || op == 5 || op == 10 || op == 11 ||
                   op == 12 || op == 15 || op == 19;
        curWideStore = curStore && (inst.typ & 7) == 7;
        curAtomic = op == 10 || op == 11 || op == 12;
        static constexpr unsigned kElemBytes[8] = {1, 1, 2, 2, 4, 4, 8, 16};
        curMemElemSize = kElemBytes[inst.typ & 7];
    }
    if (opt.timing != TimingMode::Functional && inst.cls == 3 &&
        inst.opBase() == 4)
        curBarrier = true;

    uint32_t execCost = opt.issueCost;
    switch (inst.cls) {
      case 0: execCost += execAlu(w, inst, mask) - opt.issueCost; break;
      case 1: execCost += execFp(w, inst, mask) - opt.issueCost; break;
      case 2: execCost += execMem(w, inst, mask) - opt.issueCost; break;
      case 3: execCost += execCtrl(w, inst, mask, pcBefore) - opt.issueCost;
              break;
      case 4: execCost += execMisc(w, inst, mask) - opt.issueCost; break;
      case 6: execCost += execMma(w, inst, mask) - opt.issueCost; break;
      case 7: execCost += execSys(w, inst, mask) - opt.issueCost; break;
      default:
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "instruction class " + std::to_string(inst.cls) +
              " is not supported");
    }
    if (opt.timing == TimingMode::Functional)
        return execCost;
    return calibratedInstructionCost(inst.cls);
}

bool
Kernel::l1Lookup(uint64_t line, bool store)
{
    if (l1.empty())
        return false;
    // Write-through, no write-allocate: a store always pays the memory path
    // and does not make the line resident (docs/13-real-gpu-roadmap.md, L1).
    if (store && !opt.timingL1WriteAllocate) {
        // The RTL L1D invalidates a resident line on a write hit (and on an
        // atomic hit) even though the store itself still goes to memory.
        // Model that only for the v2 request model so the v1 coefficients
        // keep their recorded behaviour.
        if (opt.timingGlobalRequestModel) {
            const uint64_t index = line % l1.size();
            const uint64_t tag = line / l1.size();
            L1Line &entry = l1[index];
            if (entry.valid && entry.tag == tag)
                entry.valid = false;
        }
        return false;
    }
    const uint64_t index = line % l1.size();
    const uint64_t tag = line / l1.size();
    L1Line &entry = l1[index];
    if (entry.valid && entry.tag == tag)
        return true;
    entry.valid = true;
    entry.tag = tag;
    return false;
}

bool
Kernel::l2Lookup(uint64_t line, bool store)
{
    if (l2.empty())
        return false;
    const uint32_t assoc = std::max<uint32_t>(1, opt.timingL2Assoc);
    const uint32_t sets = std::max<uint32_t>(1, opt.timingL2Lines / assoc);
    const uint32_t set = static_cast<uint32_t>(line % sets);
    const uint64_t tag = line / sets;
    L1Line *base = &l2[static_cast<size_t>(set) * assoc];
    for (uint32_t way = 0; way < assoc; way++) {
        if (base[way].valid && base[way].tag == tag)
            return true;
    }
    // Write-through stores that do not allocate still consult the tags but do
    // not evict a resident line (the RTL L2 allocates on line fill).
    if (store && !opt.timingL2WriteAllocate)
        return false;
    uint32_t victim = assoc;
    for (uint32_t way = 0; way < assoc; way++) {
        if (!base[way].valid) {
            victim = way;
            break;
        }
    }
    if (victim == assoc) {
        victim = l2NextWay[set] % assoc;
        l2NextWay[set] = (l2NextWay[set] + 1) % assoc;
    }
    base[victim].valid = true;
    base[victim].tag = tag;
    return false;
}

uint32_t
Kernel::queuedMemCost()
{
    uint32_t cost = 0;

    if (!curGlobalLines.empty()) {
        stats.globalMemInsts++;
        if (curAtomic) {
            stats.globalAtomicInsts++;
            cost += opt.timingGlobalAtomicCost;
        }
        if (curStore)
            stats.globalStoreLines += curGlobalLines.size();
        else
            stats.globalLoadLines += curGlobalLines.size();

        const uint32_t cu = opt.numCus ? (wg % opt.numCus) : 0;
        MemPipe &pipe = memPipes[std::min<size_t>(cu, memPipes.size() - 1)];

        // Analytical pipeline: the first outstanding request exposes the stage
        // latency (L1 hit, L2 hit or DRAM); the remaining lines stream at the
        // configured line-fill/DRAM bandwidth.  The effective concurrency is
        // bounded by the DRAM channels, both MSHR files and the request queue, so
        // a small MSHR file or queue depth directly lengthens the warp stall.
        uint64_t pipeline = 0;
        uint64_t misses = 0;
        for (uint64_t line : curGlobalLines) {
            stats.globalLineOps++;
            const bool store = curStore;
            if (l1Lookup(line, store)) {
                stats.l1Hits++;
                stats.globalLineHits++;
                pipeline = std::max<uint64_t>(pipeline, opt.timingL1HitLatency);
                continue;
            }
            stats.l1Misses++;
            stats.globalLineMisses++;
            misses++;
            if (l2Lookup(line, store)) {
                stats.l2Hits++;
                pipeline = std::max<uint64_t>(pipeline, opt.timingL2HitLatency);
            } else {
                stats.l2Misses++;
                stats.dramRequests++;
                pipeline = std::max<uint64_t>(pipeline, opt.timingDramLatency);
            }
        }

        const uint64_t lineBytes = std::max<uint32_t>(1, opt.timingL2LineBytes);
        const uint64_t bandwidth = std::max<uint32_t>(1, opt.timingDramBandwidth);
        const uint64_t channels = std::max<uint32_t>(1, opt.timingDramConcurrency);
        const uint64_t mshrLimit = std::max<uint32_t>(
            1, std::min(opt.timingL1Mshrs, opt.timingL2Mshrs));
        const uint64_t queueLimit = std::max<uint32_t>(1, opt.timingQueueDepth);
        const uint64_t effective =
            std::min<uint64_t>(channels, std::min(mshrLimit, queueLimit));
        auto transferCycles = [&](uint64_t lines, uint64_t conc) {
            if (lines == 0)
                return uint64_t{0};
            return (lines * lineBytes + bandwidth * conc - 1) /
                   (bandwidth * conc);
        };
        const uint64_t streamed = transferCycles(misses, effective);
        const uint64_t ideal = transferCycles(misses, channels);
        const uint64_t limited = streamed > ideal ? streamed - ideal : 0;
        if (limited) {
            if (mshrLimit <= queueLimit)
                pipe.l2MshrStall += limited;
            else
                pipe.queueStall += limited;
        }
        stats.dramBusyCycles += streamed;

        const uint64_t stall = pipeline + streamed;
        stats.scoreboardStallCycles += stall;
        stats.l1MshrStallCycles += pipe.l1MshrStall;
        stats.l2MshrStallCycles += pipe.l2MshrStall;
        stats.queueStallCycles += pipe.queueStall;
        pipe.l1MshrStall = pipe.l2MshrStall = pipe.queueStall = 0;

        // The calibrated non-memory overheads still apply (wide-store word cost,
        // per-word global traffic), but the fitted per-instruction and per-line
        // memory adders are deliberately not used in this mode.
        cost += stall;
        cost += opt.timingGlobalWordCost * curGlobalWords;
        cost += (curGlobalWords * opt.timingGlobalWordMilli + 999) / 1000;
        cost += opt.timingWideStoreWordCost * curGlobalWideStoreWords;
        cost += (curGlobalWideStoreWords * opt.timingWideStoreWordMilli + 999) /
                1000;

        stats.globalLaneWords += curGlobalWords;
        stats.globalStoreLaneWords += curGlobalStoreWords;
        stats.globalWideStoreLaneWords += curGlobalWideStoreWords;
    }

    if (!curSharedLines.empty()) {
        // Shared memory is not part of the L1/L2 hierarchy: keep the measured
        // per-line/per-word RTL terms used by v2.  The bank probe stays
        // observational (its coefficient is zero in the current RTL).
        stats.sharedMemInsts++;
        stats.sharedLineOps += curSharedLines.size();
        stats.sharedLaneWords += curSharedWords;
        cost += opt.timingSharedLineCost *
                static_cast<uint32_t>(curSharedLines.size());
        cost += opt.timingSharedWordCost * curSharedWords;
        cost += (curSharedWords * opt.timingSharedWordMilli + 999) / 1000;

        uint32_t bankCycles = 0;
        for (uint32_t demand : curSharedBanks)
            bankCycles = std::max(bankCycles, demand);
        const uint32_t conflicts = bankCycles ? bankCycles - 1 : 0;
        stats.sharedBankCycles += bankCycles;
        stats.sharedBankConflicts += conflicts;
        cost += (conflicts * opt.timingSharedBankMilli + 999) / 1000;
    }

    stats.memoryStallCycles += cost;
    return cost;
}

uint32_t
Kernel::calibratedMemCost()
{
    if (opt.timing == TimingMode::Queued)
        return queuedMemCost();

    uint32_t cost = 0;

    if (!curGlobalLines.empty()) {
        stats.globalMemInsts++;
        if (curAtomic) {
            stats.globalAtomicInsts++;
            cost += opt.timingGlobalAtomicCost;
        }
        if (curStore)
            stats.globalStoreLines += curGlobalLines.size();
        else
            stats.globalLoadLines += curGlobalLines.size();

        auto chargeRequest = [&](uint64_t line) {
            stats.globalRequests++;
            stats.globalLineOps++;
            uint32_t requestCost = opt.timingGlobalMemCost;
            if (curStore) {
                stats.globalStoreRequests++;
                requestCost += opt.timingGlobalStoreCost;
            }
            if (l1Lookup(line, curStore)) {
                stats.globalRequestHits++;
                stats.globalLineHits++;
                requestCost += opt.timingGlobalHitCost;
            } else {
                stats.globalRequestMisses++;
                stats.globalLineMisses++;
                uint32_t miss = opt.timingGlobalMissCost;
                if (miss == 0) {
                    const uint64_t ticks = lastAccessTicks;
                    miss = static_cast<uint32_t>(
                        (ticks + opt.cycleTicks - 1) / opt.cycleTicks);
                    if (miss == 0)
                        miss = 30;
                    stats.gem5MissCycles += miss;
                }
                requestCost += miss;
            }
            cost += requestCost;
        };

        if (opt.timingGlobalRequestModel) {
            // Reproduce the RTL L1 request stream: 32-bit accesses are
            // coalesced into one request per 64-byte line (a group of at
            // least two aligned lanes with unique store words); everything
            // else is one request per 4-byte lane word.
            const size_t n = curGlobalAccesses.size();
            std::vector<bool> served;
            if (curMemElemSize == 4 && !curAtomic)
                served.assign(n, false);
            for (size_t i = 0; i < n; i++) {
                const auto [addr, size] = curGlobalAccesses[i];
                if (!served.empty()) {
                    if (served[i])
                        continue;
                    const uint64_t line = addr >> 6;
                    std::vector<size_t> group;
                    bool aligned = true;
                    bool dupWord = false;
                    for (size_t j = i; j < n; j++) {
                        if (served[j] ||
                            (curGlobalAccesses[j].first >> 6) != line)
                            continue;
                        group.push_back(j);
                        if (curGlobalAccesses[j].first & 3)
                            aligned = false;
                        if (curStore && j != i) {
                            for (size_t k : group) {
                                if (k < j &&
                                    (curGlobalAccesses[k].first >> 2) ==
                                        (curGlobalAccesses[j].first >> 2))
                                    dupWord = true;
                            }
                        }
                    }
                    if (group.size() >= 2 && aligned &&
                        (!curStore || !dupWord)) {
                        chargeRequest(line);
                        for (size_t j : group)
                            served[j] = true;
                        continue;
                    }
                    served[i] = true;
                    chargeRequest(addr >> 6);
                    continue;
                }
                const uint32_t words = std::max<uint32_t>(
                    1, (size + 3) / 4);
                for (uint32_t w = 0; w < words; w++)
                    chargeRequest((addr + 4ull * w) >> 6);
            }
        } else {
            cost += opt.timingGlobalMemCost;
            for (uint64_t line : curGlobalLines) {
                stats.globalLineOps++;
                if (l1Lookup(line, curStore)) {
                    stats.globalLineHits++;
                    cost += opt.timingGlobalHitCost;
                } else {
                    stats.globalLineMisses++;
                    uint32_t miss = opt.timingGlobalMissCost;
                    if (miss == 0) {
                        const uint64_t ticks = lastAccessTicks;
                        miss = static_cast<uint32_t>(
                            (ticks + opt.cycleTicks - 1) / opt.cycleTicks);
                        if (miss == 0)
                            miss = 30;
                        stats.gem5MissCycles += miss;
                    }
                    cost += miss;
                }
            }
        }
        stats.globalLaneWords += curGlobalWords;
        stats.globalStoreLaneWords += curGlobalStoreWords;
        stats.globalWideStoreLaneWords += curGlobalWideStoreWords;
        cost += opt.timingGlobalWordCost * curGlobalWords;
        cost += (curGlobalWords * opt.timingGlobalWordMilli + 999) / 1000;
        cost += opt.timingWideStoreWordCost * curGlobalWideStoreWords;
        cost += (curGlobalWideStoreWords * opt.timingWideStoreWordMilli +
                 999) / 1000;
    }

    if (!curSharedLines.empty()) {
        stats.sharedMemInsts++;
        stats.sharedLineOps += curSharedLines.size();
        stats.sharedLaneWords += curSharedWords;
        cost += opt.timingSharedLineCost *
                static_cast<uint32_t>(curSharedLines.size());
        cost += opt.timingSharedWordCost * curSharedWords;
        cost += (curSharedWords * opt.timingSharedWordMilli + 999) / 1000;

        // Bank-aware term: charge the extra cycles a future banked array would
        // need for this warp pattern.  The v1 scalar RTL port serialises every
        // lane word and the probe is observational, so the calibrated
        // coefficient stays at zero (docs/10-gem5.md §5.4).
        uint32_t bankCycles = 0;
        for (uint32_t demand : curSharedBanks)
            bankCycles = std::max(bankCycles, demand);
        const uint32_t conflicts = bankCycles ? bankCycles - 1 : 0;
        stats.sharedBankCycles += bankCycles;
        stats.sharedBankConflicts += conflicts;
        cost += (conflicts * opt.timingSharedBankMilli + 999) / 1000;
    }

    stats.memoryStallCycles += cost;
    return cost;
}

uint32_t
Kernel::calibratedInstructionCost(uint8_t cls)
{
    uint32_t cost = opt.timingInstCost;
    cost += curFetchCost;
    switch (cls) {
      case 0:
        stats.aluInsts++;
        break;
      case 1:
        stats.fpInsts++;
        break;
      case 2:
        stats.lsuInsts++;
        cost += calibratedMemCost();
        break;
      case 3:
        stats.ctrlInsts++;
        cost += opt.timingCtrlCost;
        if (curBarrier) {
            stats.barrierOps++;
            cost += opt.timingBarrierCost;
        }
        break;
      case 4:
        stats.miscInsts++;
        break;
      case 6:
        stats.mmaInsts++;
        cost += opt.timingMmaCost;
        break;
      default:
        stats.miscInsts++;
        break;
    }
    return cost;
}

// ---------------------------------------------------------------- ALU
uint32_t
Kernel::execAlu(Warp &w, const Inst &inst, uint32_t mask)
{
    const uint8_t op = inst.opBase();
    const bool imm = inst.immForm();
    if (op == 31)
        return opt.issueCost;

    auto compare = [&](uint32_t a, uint32_t b, uint8_t opcode) -> bool {
        if (opcode == 10) return a == b;
        if (opcode == 14) return a != b;
        const bool uns = inst.typ & 1;
        const int64_t sa = uns ? static_cast<int64_t>(a) : s32(a);
        const int64_t sb = uns ? static_cast<int64_t>(b) : s32(b);
        switch (opcode) {
          case 11: return sa < sb;
          case 12: return sa <= sb;
          case 13: return sa > sb;
          case 15: return sa >= sb;
        }
        return false;
    };

    if ((op >= 10 && op <= 15) || op == 28) {
        lanes(mask, [&](int lane) {
            bool result;
            if (op == 28) {
                const uint64_t a = readPair(lane, inst.ra, inst.raUni);
                const uint64_t b = readPair(lane, inst.rb, inst.rbUni);
                result = a == b;
            } else {
                const uint32_t a = readReg(lane, inst.ra, inst.raUni);
                const uint32_t b = imm ? (inst.simm18() & MASK32)
                                       : readReg(lane, inst.rb, inst.rbUni);
                result = compare(a, b, op);
            }
            setPred(lane, inst.rd, result);
        });
        return opt.issueCost;
    }

    uint32_t cost = opt.issueCost;
    lanes(mask, [&](int lane) {
        const uint32_t a = readReg(lane, inst.ra, inst.raUni);
        const uint32_t b = imm ? (inst.simm18() & MASK32)
                               : readReg(lane, inst.rb, inst.rbUni);
        const uint32_t c = readReg(lane, inst.rc, false);
        switch (op) {
          case 0: writeReg(lane, inst.rd, a + b); break;
          case 1: writeReg(lane, inst.rd, a - b); break;
          case 2: writeReg(lane, inst.rd, a * b); break;
          case 3: writeReg(lane, inst.rd, a * b + c); break;
          case 4: writeReg(lane, inst.rd, a & b); break;
          case 5: writeReg(lane, inst.rd, a | b); break;
          case 6: writeReg(lane, inst.rd, a ^ b); break;
          case 7: writeReg(lane, inst.rd, a << (b & 31)); break;
          case 8: writeReg(lane, inst.rd, a >> (b & 31)); break;
          case 9:
            writeReg(lane, inst.rd,
                     static_cast<uint32_t>(s32(a) >> (b & 31)));
            break;
          case 16: case 17: {
            const bool uns = inst.typ & 1;
            const int64_t sa = uns ? static_cast<int64_t>(a) : s32(a);
            const int64_t sb = uns ? static_cast<int64_t>(b) : s32(b);
            const int64_t chosen = (op == 16) ? std::min(sa, sb)
                                              : std::max(sa, sb);
            writeReg(lane, inst.rd, static_cast<uint32_t>(chosen));
            break;
          }
          case 18:
            if (a & 0x80000000u)
                writeReg(lane, inst.rd,
                         a == 0x80000000u ? 0x7fffffffu : (0u - a));
            else
                writeReg(lane, inst.rd, a);
            break;
          case 19: writeReg(lane, inst.rd, popcount32(a)); break;
          case 20:
            writeReg(lane, inst.rd,
                     a == 0 ? 32u : static_cast<uint32_t>(__builtin_clz(a)));
            break;
          case 21: {
            uint32_t v = a;
            uint32_t r = 0;
            for (int i = 0; i < 32; i++) {
                r = (r << 1) | (v & 1);
                v >>= 1;
            }
            writeReg(lane, inst.rd, r);
            break;
          }
          case 22:
            switch (inst.typ) {
              case 0: writeReg(lane, inst.rd, a & 0xff); break;
              case 1: writeReg(lane, inst.rd,
                               static_cast<uint32_t>(sext(a, 8))); break;
              case 2: writeReg(lane, inst.rd, a & 0xffff); break;
              case 3: writeReg(lane, inst.rd,
                               static_cast<uint32_t>(sext(a, 16))); break;
              default: writeReg(lane, inst.rd, a); break;
            }
            break;
          case 23: {
            const uint32_t shift = c & 31;
            const uint64_t concat = (static_cast<uint64_t>(a) << 32) | b;
            writeReg(lane, inst.rd,
                     static_cast<uint32_t>(concat >> shift));
            break;
          }
          case 24: {
            const uint32_t lut = inst.imm18 & 0xff;
            uint32_t out = 0;
            for (int i = 0; i < 32; i++) {
                const uint32_t index = (((a >> i) & 1) << 2) |
                                       (((b >> i) & 1) << 1) |
                                       ((c >> i) & 1);
                out |= ((lut >> index) & 1) << i;
            }
            writeReg(lane, inst.rd, out);
            break;
          }
          case 25: {
            const uint64_t product =
                static_cast<uint64_t>(sext(a, 32)) *
                    static_cast<uint64_t>(sext(b, 32)) +
                readPair(lane, inst.rc, false);
            writePair(lane, inst.rd, product);
            break;
          }
          case 26:
          case 27: {
            const uint64_t ra = readPair(lane, inst.ra, inst.raUni);
            const uint64_t rb = readPair(lane, inst.rb, inst.rbUni);
            writePair(lane, inst.rd, op == 26 ? ra + rb : ra - rb);
            break;
          }
          case 29: writeReg(lane, inst.rd, ~a); break;
          case 30: {
            const uint32_t count = a & 31;
            writeReg(lane, inst.rd,
                     count == 0 ? 0u : ((1u << count) - 1));
            break;
          }
          default:
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "ALU opcode " + std::to_string(op) + " is reserved", lane);
        }
    });
    return cost;
}

// ---------------------------------------------------------------- FP
uint32_t
Kernel::execFp(Warp &w, const Inst &inst, uint32_t mask)
{
    const uint8_t op = inst.opBase();
    auto source = [&](int lane, const char *role) -> uint32_t {
        const bool uniform = std::strcmp(role, "ra") == 0 ? inst.raUni
                                                          : inst.rbUni;
        const uint32_t reg = std::strcmp(role, "ra") == 0 ? inst.ra : inst.rb;
        uint32_t bits = readReg(lane, reg, uniform);
        if (std::strcmp(role, "ra") == 0) {
            if (inst.absA) bits &= 0x7fffffffu;
            if (inst.negA) bits ^= 0x80000000u;
        } else {
            if (inst.absB) bits &= 0x7fffffffu;
            if (inst.negB) bits ^= 0x80000000u;
        }
        return bits;
    };

    if (op >= 14 && op <= 19) {
        lanes(mask, [&](int lane) {
            const float a = f32(source(lane, "ra"));
            const float b = f32(source(lane, "rb"));
            bool result = false;
            if (op == 18)
                result = std::isnan(a) || std::isnan(b) || a != b;
            else if (!std::isnan(a) && !std::isnan(b)) {
                switch (op) {
                  case 14: result = a < b; break;
                  case 15: result = a <= b; break;
                  case 16: result = a > b; break;
                  case 17: result = a == b; break;
                  case 19: result = a >= b; break;
                }
            }
            setPred(lane, inst.rd, result);
        });
        return opt.issueCost;
    }
    if (op == 28) {
        lanes(mask, [&](int lane) {
            const float a = f32(source(lane, "ra"));
            setPred(lane, 7, !(std::isnan(a) || std::isinf(a)));
        });
        return opt.issueCost;
    }
    if (op == 22) {
        lanes(mask, [&](int lane) {
            const bool sel = getPred(lane, inst.pred);
            writeReg(lane, inst.rd,
                     sel ? source(lane, "ra") : source(lane, "rb"));
        });
        return opt.issueCost;
    }

    uint32_t cost = opt.issueCost + opt.fpCost;
    lanes(mask, [&](int lane) {
        const uint32_t aBits = source(lane, "ra");
        const uint32_t bBits = source(lane, "rb");
        const float a = f32(aBits);
        const float b = f32(bBits);
        uint32_t result = 0;
        bool pairResult = false;
        uint64_t pair = 0;
        switch (op) {
          case 0: result = f32bits(static_cast<float>(
                      static_cast<double>(a) + static_cast<double>(b))); break;
          case 1: result = f32bits(static_cast<float>(
                      static_cast<double>(a) - static_cast<double>(b))); break;
          case 2: result = f32bits(static_cast<float>(
                      static_cast<double>(a) * static_cast<double>(b))); break;
          case 3: {
            const float c = f32(readReg(lane, inst.rc, false));
            result = f32bits(static_cast<float>(
                std::fma(static_cast<double>(a), static_cast<double>(b),
                         static_cast<double>(c))));
            break;
          }
          case 4: result = fminBits(aBits, bBits); break;
          case 5: result = fmaxBits(aBits, bBits); break;
          case 6: {
            if (std::isnan(a) || std::isnan(b))
                result = 0x7fc00000u;
            else if (b == 0.0f) {
                if (a == 0.0f)
                    result = 0x7fc00000u;
                else {
                    const bool neg = std::signbit(a) != std::signbit(b);
                    result = neg ? 0xff800000u : 0x7f800000u;
                }
            } else if (std::isinf(a) && std::isinf(b))
                result = 0x7fc00000u;
            else
                result = f32bits(a / b);
            break;
          }
          case 7:
            if (std::isnan(a) || a < 0.0f)
                result = 0x7fc00000u;
            else
                result = f32bits(std::sqrt(a));
            break;
          case 8: {
            const float v = a;
            const int64_t lo = std::numeric_limits<int32_t>::min();
            const int64_t hi = std::numeric_limits<int32_t>::max();
            int64_t t;
            if (std::isnan(v)) t = 0;
            else if (std::isinf(v)) t = v < 0 ? lo : hi;
            else t = static_cast<int64_t>(std::trunc(static_cast<double>(v)));
            t = std::clamp(t, lo, hi);
            result = static_cast<uint32_t>(t);
            break;
          }
          case 9: {
            const float v = a;
            const uint64_t hi = std::numeric_limits<uint32_t>::max();
            uint64_t t;
            if (std::isnan(v)) t = 0;
            else if (std::isinf(v)) t = v < 0 ? 0 : hi;
            else t = static_cast<uint64_t>(
                std::trunc(static_cast<double>(v)));
            t = std::min(t, hi);
            result = static_cast<uint32_t>(t);
            break;
          }
          case 10: result = f32bits(static_cast<float>(sext(aBits, 32))); break;
          case 11: result = f32bits(static_cast<float>(aBits)); break;
          case 12: result = f32ToNarrowBits(aBits, kF16) & 0xffffu; break;
          case 13: result = narrowToF32Bits(aBits & 0xffffu, kF16); break;
          case 20:
            if (std::isnan(a) || a == 0.0f)
                result = 0x7fc00000u;
            else
                result = f32bits(1.0f / a);
            break;
          case 21:
            if (std::isnan(a) || a < 0.0f)
                result = 0x7fc00000u;
            else
                result = f32bits(1.0f / std::sqrt(a));
            break;
          case 23: result = aBits & 0x7fffffffu; break;
          case 24: result = (aBits ^ 0x80000000u) & MASK32; break;
          case 25: result = f32ToNarrowBits(aBits, kBF16) & 0xffffu; break;
          case 26: {
            const float v = a;
            const int64_t lo = std::numeric_limits<int64_t>::min();
            const int64_t hi = std::numeric_limits<int64_t>::max();
            double d;
            if (std::isnan(v)) d = 0;
            else if (std::isinf(v)) d = v < 0 ? -1.0 : 1.0;
            else d = std::trunc(static_cast<double>(v));
            int64_t t;
            if (std::isinf(v))
                t = v < 0 ? lo : hi;
            else {
                const long double ld = static_cast<long double>(d);
                if (ld <= static_cast<long double>(lo)) t = lo;
                else if (ld >= static_cast<long double>(hi)) t = hi;
                else t = static_cast<int64_t>(d);
            }
            pair = static_cast<uint64_t>(t);
            pairResult = true;
            break;
          }
          case 27:
            result = f32bits(static_cast<float>(
                sext(readPair(lane, inst.ra, inst.raUni), 64)));
            break;
          case 29: result = floBits(aBits); break;
          case 30:
          case 31: {
            float ha = f32(narrowToF32Bits(aBits & 0xffffu, kF16));
            float hb = f32(narrowToF32Bits(bBits & 0xffffu, kF16));
            if (inst.absA) ha = std::fabs(ha);
            if (inst.negA) ha = -ha;
            if (inst.absB) hb = std::fabs(hb);
            if (inst.negB) hb = -hb;
            const float half = op == 30 ? ha + hb : ha * hb;
            result = f32ToNarrowBits(f32bits(half), kF16) & 0xffffu;
            break;
          }
          default:
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "FP opcode " + std::to_string(op) + " is reserved", lane);
        }
        if (pairResult) {
            writePair(lane, inst.rd, pair);
            return;
        }
        if (inst.sat && (op == 0 || op == 1 || op == 2 || op == 3 ||
                         op == 4 || op == 5 || op == 6 || op == 7 ||
                         op == 10 || op == 11 || op == 13 || op == 20 ||
                         op == 21 || op == 23 || op == 24 || op == 27 ||
                         op == 29))
            result = satF32Bits(result);
        writeReg(lane, inst.rd, result);
    });
    return cost;
}

// ---------------------------------------------------------------- MEM
namespace
{
constexpr unsigned kMemBytes[8] = {1, 1, 2, 2, 4, 4, 8, 16};
constexpr bool kMemSigned[8] = {false, true, false, true,
                                false, true, false, false};
} // namespace

uint32_t
Kernel::execMem(Warp &w, const Inst &inst, uint32_t mask)
{
    const uint8_t op = inst.opBase();
    const unsigned size = kMemBytes[inst.typ & 7];
    const bool signExtend = kMemSigned[inst.typ & 7];

    auto globalAddr = [&](int lane) -> uint64_t {
        const uint64_t base = readPair(lane, inst.ra, inst.raUni);
        return (base + static_cast<uint64_t>(inst.simm18())) & MASK64;
    };
    auto sharedAddr = [&](int lane) -> uint32_t {
        return readReg(lane, inst.ra, inst.raUni) + inst.simm18();
    };

    // Shared memory is a separate 32-bit-offset space in AISA (docs/01-isa.md
    // §6, docs/16-aisa-v2.md §5.2); it must not alias guest physical memory.
    auto loadShared = [&](uint64_t addr, unsigned n,
                          bool signExtend_) -> uint64_t {
        noteSharedAccess(addr, n);
        uint64_t value = 0;
        for (unsigned i = 0; i < n; i++)
            value |= static_cast<uint64_t>(shared[addr + i]) << (8 * i);
        if (signExtend_ && n < 8)
            value = static_cast<uint64_t>(sext(value, n * 8));
        return value;
    };
    auto storeShared = [&](uint64_t addr, unsigned n, uint64_t value) {
        noteSharedAccess(addr, n);
        for (unsigned i = 0; i < n; i++)
            shared[addr + i] = static_cast<uint8_t>(value >> (8 * i));
    };

    auto loadToRegs = [&](int lane, uint64_t addr, bool shared) {
        if (shared)
            checkShared(static_cast<uint32_t>(addr), size, "shared load");
        else
            checkGlobal(addr, size, "load");
        if (size == 16) {
            if (inst.rd + 3 > 31)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "128-bit load destination out of range", lane);
            for (unsigned i = 0; i < 4; i++) {
                const uint32_t word = static_cast<uint32_t>(
                    shared ? loadShared(addr + 4 * i, 4, false)
                           : loadLE(addr + 4 * i, 4, false));
                writeReg(lane, inst.rd + i, word);
            }
            return;
        }
        if (size == 8) {
            const uint64_t raw = shared ? loadShared(addr, 8, false)
                                        : loadLE(addr, 8, false);
            writePair(lane, inst.rd, raw);
            return;
        }
        writeReg(lane, inst.rd,
                 static_cast<uint32_t>(
                     shared ? loadShared(addr, size, signExtend)
                            : loadLE(addr, size, signExtend)));
    };

    auto storeFromRegs = [&](int lane, uint64_t addr, bool shared) {
        if (shared)
            checkShared(static_cast<uint32_t>(addr), size, "shared store");
        else
            checkGlobal(addr, size, "store");
        if (size == 16) {
            if (inst.rb + 3 > 31)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "128-bit store source out of range", lane);
            const uint64_t lo =
                static_cast<uint64_t>(readReg(lane, inst.rb, false)) |
                (static_cast<uint64_t>(readReg(lane, inst.rb + 1, false))
                 << 32);
            const uint64_t hi =
                static_cast<uint64_t>(readReg(lane, inst.rb + 2, false)) |
                (static_cast<uint64_t>(readReg(lane, inst.rb + 3, false))
                 << 32);
            if (shared) {
                storeShared(addr, 8, lo);
                storeShared(addr + 8, 8, hi);
            } else {
                storeLE(addr, 8, lo);
                storeLE(addr + 8, 8, hi);
            }
            return;
        }
        uint64_t raw = 0;
        if (size == 8) {
            raw = readPair(lane, inst.rb, inst.rbUni);
        } else {
            raw = readReg(lane, inst.rb, inst.rbUni);
        }
        if (shared)
            storeShared(addr, size, raw);
        else
            storeLE(addr, size, raw);
    };

    switch (op) {
      case 0: case 2: case 13:   // LDG / LD / LDG.128
        lanes(mask, [&](int lane) { loadToRegs(lane, globalAddr(lane), false); });
        return opt.issueCost + opt.memCost;
      case 1: case 3: case 15:   // STG / ST / STG.128
        lanes(mask, [&](int lane) {
            storeFromRegs(lane, globalAddr(lane), false);
        });
        return opt.issueCost + opt.memCost;
      case 4: case 18:           // LDS / LDS.64
        lanes(mask, [&](int lane) {
            loadToRegs(lane, sharedAddr(lane), true);
        });
        return opt.issueCost + opt.smemCost;
      case 5: case 19:           // STS / STS.64
        lanes(mask, [&](int lane) {
            storeFromRegs(lane, sharedAddr(lane), true);
        });
        return opt.issueCost + opt.smemCost;
      case 6: {                  // LDC
        lanes(mask, [&](int lane) {
            const uint64_t addr = inst.imm18;
            if (size == 16) {
                if (inst.rd + 3 > 31)
                    fault(FaultCode::ILLEGAL_INSTRUCTION,
                          "128-bit constant load destination out of range",
                          lane);
                for (unsigned i = 0; i < 4; i++)
                    writeReg(lane, inst.rd + i,
                             constLoad(addr + 4 * i, 4));
            } else if (size == 8) {
                writePair(lane, inst.rd,
                          constLoad(addr, 8));
            } else {
                const uint64_t raw = constLoad(addr, size);
                writeReg(lane, inst.rd,
                         signExtend ? static_cast<uint32_t>(
                                          sext(raw, size * 8))
                                    : static_cast<uint32_t>(raw));
            }
        });
        return opt.issueCost + opt.memCost;
      }
      case 7:                    // LDGSTS: async copy not modeled
      case 14:                   // LDSM
      case 16:                   // LDL
      case 17:                   // STL
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "memory opcode " + std::to_string(op) +
              " is not modeled by the gem5 interpreter");
      case 8:                    // PREFETCH
      case 9:                    // CCTL
        return opt.issueCost;
      case 10: case 11: case 12: { // RED / ATOM / ATOMS
        const uint32_t selector = inst.imm18 & 7;
        if (inst.imm18 >> 3)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "atomic immediate byte offset must be zero");
        if (size == 16)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "128-bit atomics are not modeled");
        const bool sharedAtomic = (op == 12);
        lanes(mask, [&](int lane) {
            const uint64_t addr = sharedAtomic
                ? readReg(lane, inst.ra, inst.raUni)
                : readPair(lane, inst.ra, inst.raUni);
            if (sharedAtomic)
                checkShared(static_cast<uint32_t>(addr), size,
                            "shared atomic");
            else
                checkGlobal(addr, size, "atomic");
            const uint64_t oldValue = sharedAtomic
                ? loadShared(addr, size, false)
                : loadLE(addr, size, false);
            uint64_t operand, compare;
            if (size == 8) {
                operand = readPair(lane, inst.rb, inst.rbUni);
                compare = readPair(lane, inst.rc, false);
            } else {
                const uint64_t m = (1ull << (8 * size)) - 1;
                operand = readReg(lane, inst.rb, inst.rbUni) & m;
                compare = readReg(lane, inst.rc, false) & m;
            }
            // ``1ull << 64`` is undefined; size 8 keeps the full word.
            const uint64_t m =
                size == 8 ? ~0ull : (1ull << (8 * size)) - 1;
            uint64_t newValue = oldValue;
            switch (selector) {
              case 0: newValue = (oldValue + operand) & m; break;
              case 1: case 2: {
                const bool sgn = inst.typ == 1 || inst.typ == 3 ||
                                 inst.typ == 5;
                const int64_t a = sgn ? sext(oldValue, 8 * size)
                                      : static_cast<int64_t>(oldValue);
                const int64_t b = sgn ? sext(operand, 8 * size)
                                      : static_cast<int64_t>(operand);
                const int64_t chosen = selector == 1 ? std::min(a, b)
                                                     : std::max(a, b);
                newValue = static_cast<uint64_t>(chosen) & m;
                break;
              }
              case 3: newValue = oldValue & operand; break;
              case 4: newValue = oldValue | operand; break;
              case 5: newValue = oldValue ^ operand; break;
              case 6: newValue = operand; break;
              case 7: newValue = (oldValue == compare) ? operand : oldValue; break;
            }
            if (sharedAtomic)
                storeShared(addr, size, newValue);
            else
                storeLE(addr, size, newValue);
            if (op == 11 || op == 12) {
                if (size == 8)
                    writePair(lane, inst.rd, oldValue);
                else
                    writeReg(lane, inst.rd,
                             static_cast<uint32_t>(oldValue));
            }
        });
        return opt.issueCost + (op == 12 ? opt.smemCost : opt.memCost);
      }
      default:
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "MEM opcode " + std::to_string(op) + " is not supported");
    }
}

// ---------------------------------------------------------------- MMA
//
// Warp-level matrix multiply-accumulate (AISA class 6).  The per-lane
// fragment ABI is shared with sw/aurora_asm/mma.py and the RTL MMAUnit
// (docs/mma.md):
//
//   op 0  MMA.M16N8K16       A 16x16 int8,  B 16x8 int8,  C/D 16x8 int32
//   op 1  MMA.M16N8K16.F16   A 16x16 f16,   B 16x8 f16,   C/D 16x8 f32
//
// A/B/C/D are per-lane register *blocks* starting at ra/rb/rc/rd; K=16
// consumes four A words and two B words for FP16.  The dot product is
// accumulated in binary32 in k order, exactly like the reference emulator
// (each FP16xFP16 product is exact in binary32, so mul-then-add reproduces
// the emulator's binary64 intermediate followed by a binary32 round).
uint32_t
Kernel::execMma(Warp &w, const Inst &inst, uint32_t mask)
{
    // Per-lane ABI register blocks (docs/mma.md): A reserves 8, B 4, C/D 4.
    constexpr uint32_t kABlock = 8, kD = 4;
    constexpr uint32_t kM = 16, kN = 8, kK = 16;
    const uint8_t op = inst.opBase();

    if (op != 0 && op != 1)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "MMA opcode " + std::to_string(op) +
              " is not supported (only MMA.M16N8K16 and .F16)");
    if (w.nlanes != 32)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "MMA needs a full 32-lane warp (this warp has " +
              std::to_string(w.nlanes) + " lanes)");
    if (inst.raUni || inst.rbUni || inst.rdUni)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "MMA fragment bases must be per-lane GPRs");
    if (inst.ra + kABlock > 32 || inst.rb + kD > 32 || inst.rc + kD > 32 ||
        inst.rd + kD > 32)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "MMA register block out of range (A R" +
              std::to_string(inst.ra) + "..R" +
              std::to_string(inst.ra + kABlock - 1) + ", B R" +
              std::to_string(inst.rb) + "..R" +
              std::to_string(inst.rb + kD - 1) + ", C R" +
              std::to_string(inst.rc) + "..R" +
              std::to_string(inst.rc + kD - 1) + ", D R" +
              std::to_string(inst.rd) + "..R" +
              std::to_string(inst.rd + kD - 1) + ")");

    auto aWord = [&](int lane, uint32_t k) -> uint32_t {
        return w.gpr[lane][inst.ra + (k % 8) / 2];
    };
    auto bWord = [&](int lane, uint32_t j) -> uint32_t {
        return w.gpr[lane][inst.rb + (j % 4) / 2];
    };

    // lane holding A[row][k]: 2*row + k/8; B[k][j]: 2*k + j/4.
    auto aLane = [](uint32_t row, uint32_t k) { return 2 * row + k / 8; };
    auto bLane = [](uint32_t k, uint32_t j) { return 2 * k + j / 4; };

    for (uint32_t r = 0; r < kM; r++) {
        for (uint32_t j = 0; j < kN; j++) {
            const uint32_t dLane = 2 * r + j / 4;
            const uint32_t dWord = j % 4;
            uint32_t d = 0;
            if (op == 0) {
                uint32_t acc = w.gpr[dLane][inst.rc + dWord];
                for (uint32_t k = 0; k < kK; k++) {
                    const uint32_t aw = w.gpr[aLane(r, k)][inst.ra +
                                                          (k % 8) / 4];
                    const uint32_t bw = w.gpr[bLane(k, j)][inst.rb];
                    const int32_t a = static_cast<int8_t>(
                        (aw >> (8 * (k % 4))) & 0xff);
                    const int32_t b = static_cast<int8_t>(
                        (bw >> (8 * (j % 4))) & 0xff);
                    acc += static_cast<uint32_t>(a * b);
                }
                d = acc;
            } else {
                float acc = f32(w.gpr[dLane][inst.rc + dWord]);
                for (uint32_t k = 0; k < kK; k++) {
                    const uint16_t ah = static_cast<uint16_t>(
                        aWord(aLane(r, k), k) >> (16 * (k % 2)));
                    const uint16_t bh = static_cast<uint16_t>(
                        bWord(bLane(k, j), j) >> (16 * (j % 2)));
                    const float a = f32(halfToFloatBits(ah));
                    const float b = f32(halfToFloatBits(bh));
                    acc = static_cast<float>(static_cast<double>(acc) +
                                             static_cast<double>(a) *
                                                 static_cast<double>(b));
                }
                d = f32bits(acc);
            }
            // The reference emulator writes only the lanes selected by the
            // predicate mask (the fragments are always read warp-wide).
            if ((mask & (1u << dLane)) && (inst.rd + dWord) != 0)
                w.gpr[dLane][inst.rd + dWord] = d;
        }
    }
    return opt.issueCost;
}

// ---------------------------------------------------------------- SYS (v2)
//
// G1.4 scoped-memory forms (class-7 op 16..20).  The v2-C word carries the
// ordering metadata in the fields that the numeric slice reserves:
//
//   sat         reserved, must be zero
//   absA/negA   scope[1:0] (CTA/GPU/SYS)
//   absB/negB   order[1:0] (RELAXED/ACQ/REL/ACQ_REL)
//
// ``typ`` remains the v1 width/signedness code and ``imm18`` the v1 offset or
// atomic selector, so the memory operation itself is exactly the v1
// semantics.  This model is sequentially consistent: scope/order are decoded
// and validated but add no observable ordering (docs/16-aisa-v2.md §5.4).
uint32_t
Kernel::execScopedMem(Warp &w, const Inst &inst, uint32_t mask)
{
    const uint8_t op = inst.opBase();
    const uint8_t scope = (inst.absA ? 2 : 0) | (inst.negA ? 1 : 0);
    const uint8_t order = (inst.absB ? 2 : 0) | (inst.negB ? 1 : 0);
    if (inst.sat)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "scoped memory instruction has the reserved sat bit set");
    if (scope > 2)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "memory scope " + std::to_string(scope) +
              " is not CTA/GPU/SYS");
    if (op == 16 || op == 17) {
        if (op == 16 && order != 0 && order != 1)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "LDG order must be RELAXED or ACQ");
        if (op == 17 && order != 0 && order != 2)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "STG order must be RELAXED or REL");
        if (inst.rdUni || inst.rc != 0)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "scoped load/store reserved field is non-zero");
        if (op == 17 && inst.rd != 0)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "scoped store has a non-zero rd field");
    } else {
        if (inst.imm18 >> 3)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "atomic immediate byte offset must be zero");
        const unsigned size = kMemBytes[inst.typ & 7];
        if (size == 16)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "128-bit atomics are not modeled");
        if ((op == 18 || op == 20) && inst.rdUni)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "scoped atomic destination must be a GPR");
        if (op == 19 && (inst.rd != 0 || inst.rdUni))
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "scoped RED has no destination register");
    }

    Inst mapped = inst;
    switch (op) {
      case 16: mapped.op = 0; break;   // LDG
      case 17: mapped.op = 1; break;   // STG
      case 18: mapped.op = 11; break;  // ATOM
      case 19: mapped.op = 10; break;  // RED
      case 20: mapped.op = 12; break;  // ATOMS
      default: break;
    }
    return execMem(w, mapped, mask);
}

uint32_t
Kernel::execSys(Warp &w, const Inst &inst, uint32_t mask)
{
    const uint8_t op = inst.opBase();
    if (inst.immForm())
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "class-7 immediate-form bit is reserved");
    if (op >= 16 && op <= 20)
        return execScopedMem(w, inst, mask);
    if (inst.rdUni || inst.sat || inst.typ || inst.absA || inst.negA ||
        inst.absB || inst.negB)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "reserved SYS instruction field is non-zero");
    if (op <= 1) {
        const NarrowFormat &fmt = op == 0 ? kE4M3 : kE5M2;
        lanes(mask, [&](int lane) {
            const uint32_t value = readReg(lane, inst.ra, inst.raUni);
            writeReg(lane, inst.rd, f32ToNarrowBits(value, fmt));
        });
        return opt.issueCost;
    }
    if (op <= 3) {
        const NarrowFormat &fmt = op == 2 ? kE4M3 : kE5M2;
        lanes(mask, [&](int lane) {
            const uint32_t value = readReg(lane, inst.ra, inst.raUni);
            writeReg(lane, inst.rd, narrowToF32Bits(value & 0xffu, fmt));
        });
        return opt.issueCost;
    }
    if (op == 4) { // LEA.64
        lanes(mask, [&](int lane) {
            const uint64_t base = readPair(lane, inst.ra, inst.raUni);
            const uint32_t index = readReg(lane, inst.rb, inst.rbUni);
            writePair(lane, inst.rd, base + index);
        });
        return opt.issueCost;
    }
    if (op == 5) { // F2F.TF32
        lanes(mask, [&](int lane) {
            writeReg(lane, inst.rd,
                    f32ToTf32Bits(readReg(lane, inst.ra, inst.raUni)));
        });
        return opt.issueCost;
    }
    if (op == 6) { // TF322F
        lanes(mask, [&](int lane) {
            writeReg(lane, inst.rd,
                    tf32ToF32Bits(readReg(lane, inst.ra, inst.raUni)));
        });
        return opt.issueCost;
    }
    if (op == 7) { // BF162F
        lanes(mask, [&](int lane) {
            writeReg(lane, inst.rd,
                    bf16ToF32Bits(readReg(lane, inst.ra, inst.raUni)));
        });
        return opt.issueCost;
    }
    if (op >= 8 && op <= 11) { // I2I.S8 / U8 / S4 / U4
        const unsigned bits = (op <= 9) ? 8 : 4;
        const bool signedDst = (op == 8 || op == 10);
        lanes(mask, [&](int lane) {
            const uint32_t value = readReg(lane, inst.ra, inst.raUni);
            writeReg(lane, inst.rd,
                    satIntBits(static_cast<int32_t>(value), bits, signedDst));
        });
        return opt.issueCost;
    }
    if (op == 12 || op == 13) { // PACK.S4 / PACK.U4
        const bool signedDst = (op == 12);
        lanes(mask, [&](int lane) {
            const uint64_t value = readPair(lane, inst.ra, inst.raUni);
            writeReg(lane, inst.rd, packInt4(value, signedDst));
        });
        return opt.issueCost;
    }
    if (op == 14 || op == 15) { // UNPACK.S4 / UNPACK.U4
        const bool signedDst = (op == 14);
        lanes(mask, [&](int lane) {
            const uint32_t value = readReg(lane, inst.ra, inst.raUni);
            writePair(lane, inst.rd, unpackInt4(value, signedDst));
        });
        return opt.issueCost;
    }
    fault(FaultCode::ILLEGAL_INSTRUCTION,
          "SYS opcode " + std::to_string(op) +
          " is not defined in AISA v2.0");
}

// ---------------------------------------------------------------- v2-L
uint32_t
Kernel::execMaskLong(const LongInst &inst)
{
    Warp &w = warp();
    if (!inst.pe)
        return w.mask;
    const uint32_t bit = 1u << inst.pred;
    uint32_t mask = 0;
    uint32_t active = w.mask;
    while (active) {
        const int lane = __builtin_ctz(active);
        active &= ~(1u << lane);
        if ((bool)(w.pred[lane] & bit) ^ inst.pi)
            mask |= 1u << lane;
    }
    return mask;
}

void
Kernel::checkLongReserved(const LongInst &inst)
{
    if (inst.round || inst.cacheop || inst.aux || inst.absneg)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "reserved v2-L field is non-zero (round/cacheop/aux/absneg)");
    if (inst.rd >= kMaxRegs || inst.ra >= kMaxRegs || inst.rb >= kMaxRegs ||
        inst.rc >= kMaxRegs)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "v2-L register field is outside R0..R63");
    if (inst.vcls != kV2LClassAlu && inst.vcls != kV2LClassMem &&
        inst.vcls != kV2LClassVector)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "v2-L class " + std::to_string(inst.vcls) +
              " is not implemented");
}

void
Kernel::readVec(int lane, uint32_t index, uint64_t &lo, uint64_t &hi)
{
    if ((index & 3) || index > kMaxRegs - 4)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "vector base R" + std::to_string(index) +
              " is not an aligned 4-register group (V0..V15)", lane);
    lo = static_cast<uint64_t>(readReg(lane, index, false)) |
         (static_cast<uint64_t>(readReg(lane, index + 1, false)) << 32);
    hi = static_cast<uint64_t>(readReg(lane, index + 2, false)) |
         (static_cast<uint64_t>(readReg(lane, index + 3, false)) << 32);
}

void
Kernel::writeVec(int lane, uint32_t index, uint64_t lo, uint64_t hi)
{
    if ((index & 3) || index > kMaxRegs - 4)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "vector base R" + std::to_string(index) +
              " is not an aligned 4-register group (V0..V15)", lane);
    writeReg(lane, index, static_cast<uint32_t>(lo));
    writeReg(lane, index + 1, static_cast<uint32_t>(lo >> 32));
    writeReg(lane, index + 2, static_cast<uint32_t>(hi));
    writeReg(lane, index + 3, static_cast<uint32_t>(hi >> 32));
}

uint64_t
Kernel::longAddress(int lane, const LongInst &inst)
{
    const uint64_t base = readPair(lane, inst.ra, false);
    return base + static_cast<uint64_t>(inst.simm32());
}

uint32_t
Kernel::execLong(Warp &w, const LongInst &inst, uint32_t mask)
{
    checkLongReserved(inst);
    const uint8_t op = inst.vop;

    if (inst.vcls == kV2LClassAlu) {
        if (inst.scope || inst.flags)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "reserved v2-L ALU scope/flags field is non-zero");
        if (inst.typ != 0)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "v2-L ALU type " + std::to_string(inst.typ) +
                  " is not implemented; the reference slice defines .S32 (0)");
        if (op <= 2) {
            if (inst.rc)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "reserved v2-L ALU rc field is non-zero");
            lanes(mask, [&](int lane) {
                const uint32_t a = readReg(lane, inst.ra, false);
                const uint32_t b = readReg(lane, inst.rb, false);
                const uint32_t value = (op == 0) ? (a + b)
                                      : (op == 1) ? (a - b) : (a * b);
                writeReg(lane, inst.rd, value);
            });
            return opt.issueCost;
        }
        if (op == 3) { // MOV.S32 Rd, imm32
            if (inst.ra || inst.rb || inst.rc)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "reserved v2-L MOV field is non-zero");
            lanes(mask, [&](int lane) {
                writeReg(lane, inst.rd, inst.imm32);
            });
            return opt.issueCost;
        }
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "v2-L ALU opcode " + std::to_string(op) + " is not defined");
    }

    if (inst.vcls == kV2LClassVector) {
        if (inst.scope || inst.flags)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "reserved v2-L vector scope/flags field is non-zero");
        if (inst.rc)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "reserved v2-L vector rc field is non-zero");
        if (op == 0) { // VMOV.128
            if (inst.typ != kTyp128)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "VMOV.128 needs type .128 (7)");
            lanes(mask, [&](int lane) {
                uint64_t lo, hi;
                readVec(lane, inst.ra, lo, hi);
                writeVec(lane, inst.rd, lo, hi);
            });
            return opt.issueCost;
        }
        if (op == 1 || op == 2) { // VADD/VSUB.S32x4
            if (inst.typ != 0)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "VADD/VSUB.S32x4 needs type .S32x4 (0)");
            lanes(mask, [&](int lane) {
                uint64_t alo, ahi, blo, bhi;
                readVec(lane, inst.ra, alo, ahi);
                readVec(lane, inst.rb, blo, bhi);
                const uint32_t a[4] = {
                    static_cast<uint32_t>(alo),
                    static_cast<uint32_t>(alo >> 32),
                    static_cast<uint32_t>(ahi),
                    static_cast<uint32_t>(ahi >> 32)};
                const uint32_t b[4] = {
                    static_cast<uint32_t>(blo),
                    static_cast<uint32_t>(blo >> 32),
                    static_cast<uint32_t>(bhi),
                    static_cast<uint32_t>(bhi >> 32)};
                uint32_t r[4];
                for (int i = 0; i < 4; i++)
                    r[i] = (op == 1) ? (a[i] + b[i]) : (a[i] - b[i]);
                writeVec(lane, inst.rd,
                         static_cast<uint64_t>(r[0]) |
                             (static_cast<uint64_t>(r[1]) << 32),
                         static_cast<uint64_t>(r[2]) |
                             (static_cast<uint64_t>(r[3]) << 32));
            });
            return opt.issueCost;
        }
        if (op >= 3 && op <= 5) { // VAND/VOR/VXOR.128
            if (inst.typ != kTyp128)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "VAND/VOR/VXOR.128 needs type .128 (7)");
            lanes(mask, [&](int lane) {
                uint64_t alo, ahi, blo, bhi;
                readVec(lane, inst.ra, alo, ahi);
                readVec(lane, inst.rb, blo, bhi);
                uint64_t rlo, rhi;
                if (op == 3) {
                    rlo = alo & blo;
                    rhi = ahi & bhi;
                } else if (op == 4) {
                    rlo = alo | blo;
                    rhi = ahi | bhi;
                } else {
                    rlo = alo ^ blo;
                    rhi = ahi ^ bhi;
                }
                writeVec(lane, inst.rd, rlo, rhi);
            });
            return opt.issueCost;
        }
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "v2-L vector opcode " + std::to_string(op) + " is not defined");
    }

    if (inst.vcls == kV2LClassMem) {
        if (inst.typ != kTyp128)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "v2-L memory type " + std::to_string(inst.typ) +
                  " is not implemented; the reference slice defines .128 (7)");
        if (inst.scope > 2)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "v2-L memory scope " + std::to_string(inst.scope) +
                  " is not CTA/GPU/SYS");
        if (op == 0) { // VLD.128
            if (inst.flags != 0 && inst.flags != 1)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "VLD.128 order must be RELAXED or ACQ");
            if (inst.rb || inst.rc)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "reserved VLD.128 rb/rc field is non-zero");
            lanes(mask, [&](int lane) {
                const uint64_t addr = longAddress(lane, inst);
                checkGlobal(addr, 16, "v2-L 128-bit load");
                const uint64_t lo = loadLE(addr, 8, false);
                const uint64_t hi = loadLE(addr + 8, 8, false);
                writeVec(lane, inst.rd, lo, hi);
            });
            return opt.issueCost + opt.memCost;
        }
        if (op == 1) { // VST.128
            if (inst.flags != 0 && inst.flags != 2)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "VST.128 order must be RELAXED or REL");
            if (inst.rd || inst.rc)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "reserved VST.128 rd/rc field is non-zero");
            lanes(mask, [&](int lane) {
                const uint64_t addr = longAddress(lane, inst);
                checkGlobal(addr, 16, "v2-L 128-bit store");
                uint64_t lo, hi;
                readVec(lane, inst.rb, lo, hi);
                storeLE(addr, 8, lo);
                storeLE(addr + 8, 8, hi);
            });
            return opt.issueCost + opt.memCost;
        }
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "v2-L MEM opcode " + std::to_string(op) + " is not defined");
    }

    fault(FaultCode::ILLEGAL_INSTRUCTION,
          "v2-L class " + std::to_string(inst.vcls) + " is not implemented");
}

// ---------------------------------------------------------------- CTRL
uint32_t
Kernel::execCtrl(Warp &w, const Inst &inst, uint32_t mask, uint32_t pcBefore)
{
    const uint8_t op = inst.opBase();
    switch (op) {
      case 0: case 1: case 2: {
        uint32_t target;
        if (op == 2)
            target = inst.imm18 * 8;
        else
            target = pcBefore + 8 + static_cast<uint32_t>(inst.simm18() * 8);
        if (mask == 0)
            return opt.issueCost;
        if (mask == w.mask) {
            jumpTo(w, target);
            return opt.issueCost + opt.branchCost;
        }
        // Non-uniform predicate: v2 divergence.  The taken lanes jump; the
        // fall-through mask resumes when this path reaches the region BSYNC.
        if (op == 2)
            fault(FaultCode::DIVERGENT_BRANCH,
                  "JMP target is only defined for a convergent warp");
        if (w.maskDepth == 0)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "divergent branch without an enclosing BSSY region");
        MaskRegion &region = w.maskStack[w.maskDepth - 1];
        region.pending.emplace_back(w.mask & ~mask, w.pc);
        w.mask = mask;
        jumpTo(w, target);
        return opt.issueCost + opt.branchCost;
      }
      case 3: {                  // EXIT
        lanes(mask, [&](int lane) {
            const uint32_t code = readReg(lane, inst.rd, false);
            if (code != 0) {
                if (exitCode == 0)
                    exitCode = code;
            }
        });
        w.mask &= ~mask;
        w.exitedMask |= mask;
        if (w.mask == 0)
            pathDone(w);
        return opt.issueCost;
      }
      case 4:                    // BAR.SYNC
        for (uint32_t i = 0; i < w.maskDepth; i++) {
            const MaskRegion &region = w.maskStack[i];
            if (!region.pending.empty() || region.waitMask != 0)
                fault(FaultCode::BARRIER_DEADLOCK,
                      "BAR.SYNC reached by a divergent warp; reconverge first");
        }
        arrived[w.warpId] = 1;
        waiting[w.warpId] = w.pc;
        w.waiting = true;
        return opt.issueCost + opt.barrierCost;
      case 5:                    // BAR.ARRIVE
        arrived[w.warpId] = 1;
        return opt.issueCost;
      case 6: {                  // MEMBAR / FENCE
        // v2 encoding: imm18[2:0] = scope, imm18[4:3] = order, imm18[17:5]
        // reserved.  v1 words (imm18 0/1/2) are ACQ_REL at their scope.  The
        // model is sequentially consistent, so a legal fence adds no
        // observable ordering (docs/16-aisa-v2.md §5.4).
        if ((inst.imm18 >> 5) || inst.typ || inst.sat || inst.absA ||
            inst.negA || inst.absB || inst.negB)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "MEMBAR reserved field is non-zero");
        if ((inst.imm18 & 7) > 2)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "MEMBAR scope " + std::to_string(inst.imm18 & 7) +
                  " is not CTA/GPU/SYS");
        return opt.issueCost;
      }
      case 8:                    // YIELD
      case 13:                   // NOP
        return opt.issueCost;
      case 7:                    // TRAP
      case 12:                   // BREAK
        fault(FaultCode::TRAP, "trap instruction executed");
      case 9:                    // KILL
        w.mask &= ~mask;
        w.exitedMask |= mask;
        if (w.mask == 0)
            pathDone(w);
        return opt.issueCost;
      case 10: {                 // BSSY: push a reconvergence region
        if (inst.pe)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "BSSY must be executed by the whole warp");
        if (w.maskDepth >= kMaxMaskDepth)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "mask-stack overflow: depth 8 exceeded at BSSY");
        const uint32_t target =
            pcBefore + 8 + static_cast<uint32_t>(inst.simm18() * 8);
        checkRegionTarget(target);
        MaskRegion &region = w.maskStack[w.maskDepth++];
        region.reconvPc = target;
        region.savedMask = w.mask;
        region.waitMask = 0;
        region.pending.clear();
        return opt.issueCost;
      }
      case 11: {                 // BSYNC: arrive at the region target
        if (inst.pe)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "BSYNC must be executed by the whole warp");
        if (w.maskDepth == 0)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "mask-stack underflow: BSYNC without a BSSY");
        const MaskRegion &region = w.maskStack[w.maskDepth - 1];
        if (region.reconvPc != pcBefore)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "BSYNC does not match the innermost region target");
        addWaiters(w, w.mask);
        w.mask = 0;
        pathDone(w);
        return opt.issueCost;
      }
      case 14: {                 // JMP.IND
        if (mask != 0 && mask != w.mask)
            fault(FaultCode::DIVERGENT_BRANCH,
                  "JMP.IND predicate is not warp-uniform");
        if (mask == 0)
            return opt.issueCost;
        uint32_t target = 0;
        bool first = true;
        lanes(mask, [&](int lane) {
            const uint32_t candidate = readReg(lane, inst.ra, inst.raUni);
            if (first) {
                target = candidate;
                first = false;
            } else if (candidate != target) {
                fault(FaultCode::DIVERGENT_BRANCH,
                      "JMP.IND target is not warp-uniform");
            }
        });
        jumpTo(w, target);
        return opt.issueCost + opt.branchCost;
      }
      case 16: {                 // PBREAK: guarded lanes leave the region
        if (w.maskDepth == 0)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "PBREAK outside a BSSY/BSYNC region");
        if (mask == 0)
            return opt.issueCost;
        addWaiters(w, mask);
        w.mask &= ~mask;
        if (w.mask == 0)
            pathDone(w);
        return opt.issueCost;
      }
      default:
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "CTRL opcode " + std::to_string(op) + " is not supported");
    }
}

void
Kernel::checkRegionTarget(uint32_t target)
{
    const uint32_t codeLimit = cfg.codeSize ? cfg.codeSize : (1u << 20);
    if (target + 8 > codeLimit)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "BSSY target outside the program");
    if (target & 7)
        fault(FaultCode::ILLEGAL_INSTRUCTION, "BSSY target is misaligned");
    const Inst targetInst = decode(fetchWord(target));
    if (targetInst.cls != 3 || targetInst.opBase() != 11)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "BSSY target is not a BSYNC instruction");
}

void
Kernel::addWaiters(Warp &w, uint32_t lanes)
{
    MaskRegion &region = w.maskStack[w.maskDepth - 1];
    if (region.waitMask & lanes)
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "a lane reached the region boundary more than once");
    region.waitMask |= lanes;
}

void
Kernel::pathDone(Warp &w)
{
    while (true) {
        if (w.maskDepth == 0) {
            w.mask = 0;
            w.done = true;
            return;
        }
        MaskRegion &region = w.maskStack[w.maskDepth - 1];
        while (!region.pending.empty()) {
            const auto continuation = region.pending.back();
            region.pending.pop_back();
            const uint32_t contMask = continuation.first & ~w.exitedMask;
            if (contMask) {
                w.mask = contMask;
                w.pc = continuation.second;
                return;
            }
        }
        const uint32_t reconv = region.savedMask & ~w.exitedMask;
        if (reconv & ~region.waitMask)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "unbalanced mask stack: lanes never reached the region "
                  "BSYNC");
        w.maskDepth--;
        w.mask = reconv;
        if (reconv) {
            const uint32_t codeLimit =
                cfg.codeSize ? cfg.codeSize : (1u << 20);
            const uint32_t target = region.reconvPc + 8;
            if (target + 8 > codeLimit)
                fault(FaultCode::ILLEGAL_INSTRUCTION,
                      "reconvergence target outside the program");
            w.pc = target;
            return;
        }
    }
}

void
Kernel::requireConvergent(Warp &w, const char *mnemonic)
{
    for (uint32_t i = 0; i < w.maskDepth; i++) {
        const MaskRegion &region = w.maskStack[i];
        if (!region.pending.empty() || region.waitMask != 0)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  std::string(mnemonic) +
                  " requires convergent execution; the warp is diverged "
                  "(reconverge at BSYNC first)");
    }
}

// ---------------------------------------------------------------- MISC
uint32_t
Kernel::execMisc(Warp &w, const Inst &inst, uint32_t mask)
{
    const uint8_t op = inst.opBase();
    const bool imm = inst.immForm();
    switch (op) {
      case 0: {                  // MOV
        if (inst.rdUni)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "MOV with a uniform destination; use MOV.U");
        lanes(mask, [&](int lane) {
            const uint32_t value = imm ? inst.imm18
                                       : readReg(lane, inst.ra, inst.raUni);
            writeReg(lane, inst.rd, value);
        });
        return opt.issueCost;
      }
      case 1: {                  // S2R
        lanes(mask, [&](int lane) {
            writeReg(lane, inst.rd, special(lane, inst.imm18));
        });
        return opt.issueCost;
      }
      case 2: {                  // S2UR
        const uint32_t value = special(0, inst.imm18);
        writeReg(0, inst.rd, value, true);
        return opt.issueCost;
      }
      case 3: case 4: case 5: {  // VOTE.ALL / ANY / BALLOT
        uint32_t values = 0;
        uint32_t active = w.mask;
        while (active) {
            const int lane = __builtin_ctz(active);
            active &= ~(1u << lane);
            if (getPred(lane, inst.pred))
                values |= 1u << lane;
        }
        if (op == 3) {
            const bool result = values == w.mask;
            lanes(w.mask, [&](int lane) { setPred(lane, inst.rd, result); });
        } else if (op == 4) {
            const bool result = values != 0;
            lanes(w.mask, [&](int lane) { setPred(lane, inst.rd, result); });
        } else {
            lanes(w.mask, [&](int lane) {
                writeReg(lane, inst.rd, values);
            });
        }
        return opt.issueCost;
      }
      case 6: case 7: case 8: case 9: { // SHFL
        lanes(mask, [&](int lane) {
            const uint32_t own = readReg(lane, inst.ra, inst.raUni);
            const uint32_t amount =
                imm ? (inst.imm18 & 31)
                    : (readReg(lane, inst.rb, inst.rbUni) & 31);
            int src = lane;
            switch (op) {
              case 6: src = amount; break;
              case 7: src = lane - amount; break;
              case 8: src = lane + amount; break;
              case 9: src = lane ^ amount; break;
            }
            uint32_t value = own;
            if (src >= 0 && src < 32 && (w.mask & (1u << src)))
                value = readReg(src, inst.ra, inst.raUni);
            writeReg(lane, inst.rd, value);
        });
        return opt.issueCost;
      }
      case 10: {                 // PRMT
        lanes(mask, [&](int lane) {
            const uint32_t a = readReg(lane, inst.ra, inst.raUni);
            const uint32_t b = readReg(lane, inst.rb, inst.rbUni);
            const uint32_t c = readReg(lane, inst.rc, false);
            const uint8_t source[8] = {
                static_cast<uint8_t>(a), static_cast<uint8_t>(a >> 8),
                static_cast<uint8_t>(a >> 16), static_cast<uint8_t>(a >> 24),
                static_cast<uint8_t>(b), static_cast<uint8_t>(b >> 8),
                static_cast<uint8_t>(b >> 16), static_cast<uint8_t>(b >> 24)};
            uint32_t out = 0;
            for (int i = 0; i < 4; i++) {
                const uint32_t selector = (c >> (4 * i)) & 0xf;
                uint8_t byte = source[selector & 7];
                if (selector & 8)
                    byte = (byte & 0x80) ? 0xff : 0x00;
                out |= static_cast<uint32_t>(byte) << (8 * i);
            }
            writeReg(lane, inst.rd, out);
        });
        return opt.issueCost;
      }
      case 11: {                 // R2P
        lanes(mask, [&](int lane) {
            const uint32_t value =
                readReg(lane, inst.ra, inst.raUni) & 1;
            setPred(lane, inst.rd, value != 0);
        });
        return opt.issueCost;
      }
      case 12: {                 // P2R
        lanes(mask, [&](int lane) {
            writeReg(lane, inst.rd, getPred(lane, inst.pred) ? 1 : 0);
        });
        return opt.issueCost;
      }
      case 13: {                 // CS2R
        if (inst.imm18 == 0)
            lanes(mask, [&](int lane) { writeReg(lane, inst.rd, 0); });
        else if (inst.imm18 == 1)
            lanes(mask, [&](int lane) {
                writeReg(lane, inst.rd, clock64() & MASK32);
            });
        else
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "CS2R selector is reserved");
        return opt.issueCost;
      }
      case 14: {                 // MOV.U
        const uint32_t value = imm ? inst.imm18
                                   : readReg(0, inst.ra, inst.raUni);
        writeReg(0, inst.rd, value, true);
        return opt.issueCost;
      }
      case 15: {                 // S2R.64
        if (inst.rd & 1)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "S2R.64 destination must be an even register pair");
        lanes(mask, [&](int lane) {
            uint64_t value;
            if (inst.imm18 == 14 || inst.imm18 == 15)
                value = clock64();
            else
                value = static_cast<uint64_t>(special(lane, inst.imm18)) |
                        (static_cast<uint64_t>(special(lane, inst.imm18 + 1))
                         << 32);
            writePair(lane, inst.rd, value);
        });
        return opt.issueCost;
      }
      case 18: {                 // BALLOT.SYNC (v2 subgroup op)
        if (inst.immForm())
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "BALLOT.SYNC has no immediate form");
        if (inst.pe)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "BALLOT.SYNC is warp-wide and cannot be predicated");
        if (inst.rdUni)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "BALLOT.SYNC destination must be a GPR");
        if (inst.imm18)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "BALLOT.SYNC reserved imm18 field is non-zero");
        if (inst.sat || inst.typ || inst.absA || inst.negA || inst.absB ||
            inst.negB)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "BALLOT.SYNC reserved field is non-zero");
        requireConvergent(w, "BALLOT.SYNC");
        uint32_t ballot = 0;
        lanes(mask, [&](int lane) {
            if (getPred(lane, inst.pred))
                ballot |= 1u << lane;
        });
        lanes(mask, [&](int lane) {
            writeReg(lane, inst.rd, ballot);
        });
        return opt.issueCost;
      }
      case 19: {                 // MATCH.ANY (v2 subgroup op)
        if (inst.immForm())
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "MATCH.ANY has no immediate form");
        if (inst.pe)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "MATCH.ANY is warp-wide and cannot be predicated");
        if (inst.rdUni)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "MATCH.ANY destination must be a GPR");
        if (inst.imm18)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "MATCH.ANY reserved imm18 field is non-zero");
        if (inst.sat || inst.typ || inst.absA || inst.negA || inst.absB ||
            inst.negB)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "MATCH.ANY reserved field is non-zero");
        lanes(mask, [&](int lane) {
            const uint32_t own = readReg(lane, inst.ra, inst.raUni);
            uint32_t ballot = 0;
            lanes(mask, [&](int other) {
                if (readReg(other, inst.ra, inst.raUni) == own)
                    ballot |= 1u << other;
            });
            writeReg(lane, inst.rd, ballot);
        });
        return opt.issueCost;
      }
      case 22: {                 // REDUX.<selector> (v2 subgroup op)
        if (inst.immForm())
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "REDUX has no immediate form");
        if (inst.pe)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "REDUX is warp-wide and cannot be predicated");
        if (!inst.rdUni)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "REDUX destination must be a uniform register");
        if (inst.imm18 >> 3)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "REDUX reserved imm18 field is non-zero");
        if (inst.sat || inst.typ || inst.absA || inst.negA || inst.absB ||
            inst.negB)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "REDUX reserved field is non-zero");
        const uint32_t selector = inst.imm18 & 7;
        if (selector > 5)
            fault(FaultCode::ILLEGAL_INSTRUCTION,
                  "REDUX selector " + std::to_string(selector) +
                  " is not defined");
        uint32_t result = 0;
        bool initialised = false;
        lanes(mask, [&](int lane) {
            const uint32_t value = readReg(lane, inst.ra, inst.raUni);
            if (!initialised) {
                result = value;
                initialised = true;
                return;
            }
            switch (selector) {
              case 0: result += value; break;                    // ADD
              case 1:                                            // MIN (s32)
                if (static_cast<int32_t>(value) <
                    static_cast<int32_t>(result))
                    result = value;
                break;
              case 2:                                            // MAX (s32)
                if (static_cast<int32_t>(value) >
                    static_cast<int32_t>(result))
                    result = value;
                break;
              case 3: result &= value; break;                    // AND
              case 4: result |= value; break;                    // OR
              default: result ^= value; break;                   // XOR
            }
        });
        writeReg(0, inst.rd, result, true);
        return opt.issueCost;
      }
      case 17: {                 // FLO (MISC alias)
        lanes(mask, [&](int lane) {
            writeReg(lane, inst.rd,
                     floBits(readReg(lane, inst.ra, inst.raUni)));
        });
        return opt.issueCost;
      }
      case 16: case 20: case 21:
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "MISC opcode " + std::to_string(op) +
              " is reserved/unsupported");
      default:
        fault(FaultCode::ILLEGAL_INSTRUCTION,
              "MISC opcode " + std::to_string(op) + " is not implemented");
    }
}

} // namespace aurora
